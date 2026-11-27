# okc: problem=muse_moe_w4a16
"""Routed experts, NVFP4 W4A16, as four CUDA kernels (load_inline) chained with programmatic
dependent launch (each kernel's prologue overlaps the previous kernel's tail):

1. route: one block sorts this GPU's (token, expert) pairs by local expert (offsets, pair -> token,
   (token, slot) -> pair) and zeroes the per-pair sums of squares and two item-queue counters.
2. gate/up GEMM and 3. down GEMM: persistent grids take (active expert, rows, <= BT tokens) items
   from an atomic counter (above one token; round-robin at bs 1), items with two 8-token mma groups
   before one-group items so the cheap ones fill the tail. Weights are repacked in prepare() into 9 KB units (64 rows x 256 k: E2M1 codes laid
   out as each lane's mma.m16n8k16 A fragments, then their E4M3 block scales). One producer warp
   streams units and the tokens' activations into a shared-memory ring with TMA bulk copies and
   mbarriers; consumer warps (1 or 2 16-row tiles each) turn codes into BF16 in registers (shift and
   mask, times the E4M3 scale with a BF16 multiply), run mma.sync with the tokens as the 8-wide side,
   FP32 accumulate. The gate/up epilogue writes silu(gate) * up as BF16; the down epilogue applies the
   global scale and (1 + w), writes y and accumulates each pair's sum of squares. The down kernel
   TMA-prefetches its first weight stages (weights only) before griddepcontrol.wait, and reads inter
   only after that wait, i.e. after the whole gate/up grid has finished. No kernel reads another
   kernel's output before its griddepcontrol.wait unless that kernel finished before this one launched
   (route, two launches back).
   061-068: from 2 to 64 tokens the two GEMMs run as ONE persistent kernel (cfg 15): each block's
   producer takes gate/up items from queue 0 until it is empty, then down items from queue 1 into the
   same ring (each down item still waits for its expert's gate/up tiles), so a block goes on to down
   work without a second launch, prologue or ring refill. Block b's first gate/up item is item b (the
   queue serves the rest): before the PDL wait on route, every thread counts its share of topk_ids (an
   input) per local expert, the producer derives item b from those counts (route's offsets are their
   prefix) and issues the item's first weight stage; its x rows (route's pair order) follow after the
   wait. The post-route decode is checked against it. 016: that kernel's launch bounds ask for 2
   blocks per SM, its shared-memory occupancy, instead of 4, which had capped it at 80 registers.
4. finalize: out[t] = sum over t's local slots of weight * rsqrt(mean(y^2) + eps) * y (zeros for
   tokens with no local expert). 012: one round trip after the down kernel ends. At bs 1 the
   direct path's finisher takes the local slots from topk_ids before the PDL wait instead of reading
   gate/up's slot map after it; above bs 1 (FIN3) warp 0's sum-of-squares loads and every slot's y
   loads are issued together after the wait and the slot-map barrier moves before it.
013 (f & FCLAIM, the fused kernel): the fused grid no longer has to be co-resident (serving: kernels on
   other streams may hold SMs). Block b claims its static item (a bit in a per-call mask the route
   kernel zeroes) after the PDL wait, and starts the item before the claim's result is back. A down
   producer that waits long on an expert's counter claims and runs that expert's static items nobody
   has claimed yet (their owner blocks are not running), then the down item. An owner that lost its
   item to such a sweep learns it when it issues the item's last stage; its consumers then compute
   the item but store nothing and do not count it.
014: post_norm_w stays the BF16 tensor it arrives as; the down epilogues form 1 + w in FP32 from it.

Weights stay NVFP4 (4-bit codes + E4M3 block scales + FP32 global scale), only re-laid out.
"""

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
    post_norm_w: torch.Tensor  # bfloat16 [H]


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


CUDA_SRC = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n#include <stdint.h>\n#include <string>\n#include <cstdio>\n#include <type_traits>\n\n#define DEV __device__ __forceinline__\n\nnamespace mk {\n\nconstexpr int KD = 4096;          // reduction dim of both GEMMs\nconstexpr int CHUNKS = KD / 64;   // 64-k chunks\nconstexpr int BK = 256;           // k per pipeline stage\nconstexpr int CPS = BK / 64;      // chunks per stage\nconstexpr int KST = KD / BK;      // stages per item\nconstexpr int XROW = BK + 8;      // padded bf16 row of the token tile (528 B, conflict-free)\nconstexpr int MAXE = 256;\nconstexpr int NOUT = 4096;        // width of both GEMM outputs\nconstexpr int MAXK = 16;          // max top_k\nconstexpr int KCNT = 1024;        // bs-1 down K-split: tile counters (and partial slots)\n\nstruct GemmParams {\n  const uint4* wq;            // [E][RT][CHUNKS][32] uint4\n  const uint2* wsf;           // [E][RT][KST][32] uint2\n  const float* gs;            // [E] global scale * 2^7\n  const __nv_bfloat16* act;   // MODE1: x [M][KD]; MODE2: inter [P][KD]\n  const int* offsets;         // [nexp + 1]\n  const int* pair_token;      // [P]\n  const int* pair_of;         // [M * topk]\n  const float* topw;          // [M * topk]\n  __nv_bfloat16* inter;       // MODE1 out [P][NOUT]\n  float* y;                   // MODE2 [P][NOUT]\n  float* ss;                  // MODE2 [P]\n  int* tok_cnt;               // MODE2 [M]\n  const int* tok_need;        // MODE2 [M]\n  __nv_bfloat16* out;         // MODE2 [M][NOUT]\n  const __nv_bfloat16* normw; // MODE2 [NOUT], post_norm_w as given (BF16); the epilogue forms 1 + w in FP32\n  int RT;                     // 16-row tiles per expert\n  int nexp;\n  int e0;\n  int topk;\n  int fastsf;\n  int fuse_final;\n  int dyn;                    // 1: items from an atomic queue, heavy (2 token groups) first\n  int* qctr;                  // [2] queue counters (gate/up, down), zeroed by the route kernel\n  int sorted;                 // queue order: experts by descending token count, all blocks of one (e, rb) adjacent\n  int l2h;                    // queue producer: L2 eviction hints\n  const int* ids;             // [M * topk] topk_ids (input), read by the bs-1 gate/up prefetch\n  int M;\n  int ksplit;                 // MODE2 static, bs 1: 1 = split K in two when the half items fit in one wave\n  float* ypart;               // [KCNT][2][128] partial sums of the two K halves\n  int* kcnt;                  // [KCNT] per-tile arrival counters, zeroed by the route kernel\n  int* gdone;                 // 047 (queue path): [nexp] gate/up (16-row tile x token) products stored per\n                              // expert, zeroed by the route kernel; null = down waits for all of gate/up\n  int rt1;                    // gate/up 16-row tiles per expert (an expert is done at rt1 * T)\n  int pub1;                   // 056: BT-32 gate/up publishes once per item (named barrier + one fence)\n  int xs;                     // 026: inter stage-major, [KST][npair][XROW] (two-kernel queue path, SU 1 down)\n  int npair;                  // 026: pairs (M * topk), the stage pitch of a stage-major inter\n  const uint4* wq2;           // 061 (MODE 3, gate/up and down in one persistent kernel): down weight units\n  const float* gs2;           // 061: down global scales * 2^7\n  int RT2;                    // 061: down 16-row tiles per expert\n  unsigned* claimw;           // 013: [gridDim / 32] claimed static gate/up items, zeroed by the route kernel\n  int clm;                    // 013: 1 = claim static items, sweep orphans\n};\n\nDEV void cp_async16(void* smem, const void* gmem) {\n  unsigned s = (unsigned)__cvta_generic_to_shared(smem);\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(s), "l"(gmem) : "memory");\n}\nDEV void cp_async_commit() { asm volatile("cp.async.commit_group;\\n" ::: "memory"); }\ntemplate <int N> DEV void cp_async_wait() { asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory"); }\n\nDEV void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n\nDEV uint32_t bmul2(uint32_t a, uint32_t b) {\n  uint32_t d;\n  asm("fma.rn.bf16x2 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));\n  return d;\n}\n\n// two E4M3 scales (low byte: rows g, high byte: rows g+8) -> {S,S} bf16x2 pairs, S = scale * 2^119.\nDEV void make_scales(uint32_t two, bool fast, uint32_t& slo, uint32_t& shi) {\n  if (fast) {  // every scale is a normal E4M3 number (checked in prepare)\n    const uint32_t t0 = __byte_perm(two, 0u, 0x4040), t1 = __byte_perm(two, 0u, 0x4141);\n    slo = ((t0 & 0x007F007Fu) << 4) + 0x77807780u;\n    shi = ((t1 & 0x007F007Fu) << 4) + 0x77807780u;\n  } else {\n    uint32_t h2;\n    unsigned short t = (unsigned short)(two & 0xFFFFu);\n    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\\n" : "=r"(h2) : "h"(t));\n    __half2 hh = *reinterpret_cast<__half2*>(&h2);\n    float2 f = __half22float2(hh);\n    const float k = __int_as_float((119 + 127) << 23);\n    __nv_bfloat16 a = __float2bfloat16_rn(f.x * k);\n    __nv_bfloat16 b = __float2bfloat16_rn(f.y * k);\n    __nv_bfloat162 A = __halves2bfloat162(a, a), B = __halves2bfloat162(b, b);\n    slo = *reinterpret_cast<uint32_t*>(&A);\n    shi = *reinterpret_cast<uint32_t*>(&B);\n  }\n}\n\n// one repacked word (8 E2M1 codes) -> the 4 A-fragment registers of one m16n8k16 step.\n// Codes become bf16 subnormals (value * 2^-126); the scale carries 2^119, the epilogue 2^7.\n// 8 integer ops, 6 on the INT pipe: r1 and r2 share one rotate (M has no bits 0-2, so\n// (rotl(w, 10) << 3) & M == rotl(w, 13) & M, and the << 3 goes to IMAD.SHL); the last spreads its\n// 8 source bits by 2, 7 and 12 in one 32-bit IMAD (the three copies never overlap, so no carries reach M).\nDEV void dequant(uint32_t w, uint32_t slo, uint32_t shi, uint32_t* a) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t v = __funnelshift_l(w, w, 10);\n  const uint32_t r0 = w & M;\n  const uint32_t r1 = v & M;\n  const uint32_t r2 = (v << 3) & M;\n  const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & M;\n  a[0] = bmul2(r0, slo);\n  a[1] = bmul2(r1, shi);\n  a[2] = bmul2(r2, slo);\n  a[3] = bmul2(r3, shi);\n}\n\n// FAST scales, 2 per chunk in one register: the lane\'s two E4M3 bytes (rows g, rows g+8) of the\n// chunk become bf16 {S_g, S_g8}, S = scale * 2^119 (sign 0 and a normal exponent, checked in\n// prepare(), so b * 16 + 0x7780 is S\'s bit pattern): one PRMT + one IMAD per chunk, and each\n// HMUL2 broadcasts the half it needs (ptxas folds the {h, h} pack into the operand\'s .H0_H0 / .H1_H1).\nDEV uint32_t make_scale2(uint32_t src, int odd) {\n  return __byte_perm(src, 0u, odd ? 0x4342 : 0x4140) * 16u + 0x77807780u;\n}\nDEV uint32_t bmul2_lo(uint32_t a, uint32_t s) {\n  uint32_t d;\n  asm("{\\n .reg .b16 l, h;\\n .reg .b32 t;\\n mov.b32 {l, h}, %2;\\n mov.b32 t, {l, l};\\n fma.rn.bf16x2 %0, %1, t, %3;\\n}\\n"\n      : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));\n  return d;\n}\nDEV uint32_t bmul2_hi(uint32_t a, uint32_t s) {\n  uint32_t d;\n  asm("{\\n .reg .b16 l, h;\\n .reg .b32 t;\\n mov.b32 {l, h}, %2;\\n mov.b32 t, {h, h};\\n fma.rn.bf16x2 %0, %1, t, %3;\\n}\\n"\n      : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));\n  return d;\n}\nDEV void dequant_s2(uint32_t w, uint32_t s2, uint32_t* a) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t v = __funnelshift_l(w, w, 10);\n  const uint32_t r0 = w & M;\n  const uint32_t r1 = v & M;\n  const uint32_t r2 = (v << 3) & M;\n  const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & M;\n  a[0] = bmul2_lo(r0, s2);\n  a[1] = bmul2_hi(r1, s2);\n  a[2] = bmul2_lo(r2, s2);\n  a[3] = bmul2_hi(r3, s2);\n}\n// The same registers with r2 from its own rotate (7 INT-pipe + 1 IMAD, no r1 -> r2 dependency): the fused\n// bs 2-64 kernel streams at 2 warps per SMSP and is latency-bound, not INT-bound like the verify consumers.\nDEV void dequant_s2_r13(uint32_t w, uint32_t s2, uint32_t* a) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t r0 = w & M;\n  const uint32_t r1 = __funnelshift_l(w, w, 10) & M;\n  const uint32_t r2 = __funnelshift_l(w, w, 13) & M;\n  const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & M;\n  a[0] = bmul2_lo(r0, s2);\n  a[1] = bmul2_hi(r1, s2);\n  a[2] = bmul2_lo(r2, s2);\n  a[3] = bmul2_hi(r3, s2);\n}\n\nDEV void pdl_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\nDEV int ld_acquire_gpu(const int* a) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(a) : "memory");\n  return v;\n}\nDEV unsigned ld_relaxed_gpu_u32(const unsigned* a) {\n  unsigned v;\n  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(a) : "memory");\n  return v;\n}\n\nDEV unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }\nDEV void mbar_init(uint64_t* bar, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(smem_u32(bar)), "r"(count) : "memory");\n}\nDEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");\n}\nDEV void mbar_arrive(uint64_t* bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(smem_u32(bar)) : "memory");\n}\nDEV void mbar_wait(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n }\\n"\n      :: "r"(smem_u32(bar)), "r"(parity) : "memory");\n}\nDEV void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n}\n\n// L2 eviction hints for the queue producer (037): weights read by one token block only go evict-first,\n// so they do not push out the activations (re-read by every row block) or a heavy expert\'s weights\n// (re-read by its other token blocks), which go evict-last / normal.\nDEV uint64_t l2_evict_first() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(q)); return q; }\nDEV uint64_t l2_evict_last() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\\n" : "=l"(q)); return q; }\nDEV void tma_load_h(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"\n               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");\n}\n\nconstexpr int UNIT = 9216;        // bytes per (64-row group, 256-k) unit: 8 KB codes + 1 KB scales\nconstexpr int UNIT4 = UNIT / 16;  // in uint4\n// cu-moe-mid-008 (fused kernel, FAST == 2): the same unit with its scales as 5-bit offsets from a\n// per-tile base, 8 KB codes + two 352 B row halves (tiles 0-1, 2-3). Half h: 64 words, lane\n// l = (tile & 1) * 32 + lane holds its chunk-0..2 pairs (rows g | g+8 << 16) at bits 0 / 5 / 10;\n// 22 words hold the chunk-3 pairs of lanes 3w..3w+2 at bits 0 / 5 / 10; then one word per tile,\n// 0x77807780 + base * 0x00100010, so pair * 16 + that word is make_scale2\'s bf16x2 exactly.\nconstexpr int U5B = 8896;\nconstexpr int S5H = 352;\n\ntemplate <int NW, int BT, int NS, int SU, int FU = 0>\nstruct __align__(16) SmemT {\n  uint4 wb[NS][NW / 4][SU][UNIT4];\n  __nv_bfloat16 x[NS][BT][SU * BK + 8];\n  uint64_t full[NS];\n  uint64_t empty[NS];\n  uint64_t pubf[2];           // 050: consumer warps -> publisher warp, an item\'s tiles are stored\n  uint64_t pube[2];           // publisher -> consumers, the slot\'s (expert, count) has been read\n  int pub_e[2], pub_n[2];\n  int off[MAXE + 1];\n  int iend[MAXE];\n  int iend2[MAXE];\n  int4 qit[NS];               // item of the stage in each slot (e, rb, t0, nt); e < 0 ends the block\n  int drop0;                  // 013: a sweep ran this block\'s static item; its consumers store nothing\n  unsigned char perm[64];     // queue position -> local expert (sorted order, <= 64 local experts)\n  int iendB[FU ? MAXE : 1];   // 061: down items prefix per expert (fused kernel only)\n  float hred[FU ? 2 : 1][FU ? 2 : 1][FU ? 128 : 1];  // 005: half items, partial tiles of warps 2-3 (2 buffers)\n};\n\nstruct Item { int e, rb, t0, nt; };\n\ntemplate <int BT>\nDEV Item decode_item(int item, const int* iend, const int* off, int nexp, int RB) {\n  int lo = 0, hi = nexp - 1;\n  while (lo < hi) { int mid = (lo + hi) >> 1; if (iend[mid] > item) hi = mid; else lo = mid + 1; }\n  const int e = lo;\n  const int base = e ? iend[e - 1] : 0;\n  const int r = item - base;\n  const int T = off[e + 1] - off[e];\n  const int ntb = (T + BT - 1) / BT;\n  Item it;\n  it.e = e;\n  it.rb = r / ntb;\n  const int tb = r - it.rb * ntb;\n  it.t0 = off[e] + tb * BT;\n  it.nt = min(BT, T - tb * BT);\n  return it;\n}\n\n// dyn order: first every (expert, row block, token block) item whose token block has more than 8\n// tokens (2 mma groups at BT 16; at BT 8 every item), expert-major; then each expert\'s light last\n// token block. iend = prefix of heavy items per expert, iend2 = prefix of light items.\ntemplate <int BT>\nDEV int heavy_blocks(int T) {\n  if (T <= 0) return 0;\n  const int ntb = (T + BT - 1) / BT;\n  const int tail = T - (ntb - 1) * BT;\n  return (BT <= 8 || tail > 8) ? ntb : ntb - 1;\n}\n\n// 023 (fused kernel, f & 131072, <= 32 local experts): an expert with more than 8 tokens is cut into\n// 16-token blocks. Such an item\'s ring slots each hold half a K-stage (SU / 2 units, 512 k) of its 64\n// rows and the x of all its tokens, so each weight word is dequantized once for both 8-token mma\n// groups: one pass over the expert\'s weights instead of two BT-8 passes.\ntemplate <int BT>\nDEV int fbt(bool hot, int T) { return (hot && T > 8) ? 16 : BT; }\n// 024: and such an item covers two row blocks (128 rows): each ring slot holds units 2 ks, 2 ks + 1 of\n// row blocks rb and rb + 1, the full 36 KB of weights of a one-group slot, plus 16 tokens\' x at 512 k\nDEV int frm(bool hot, int T) { return (hot && T > 8) ? 2 : 1; }\n// 039: token blocks and row-block groups of an expert by shifts only (bt 8 or 16, fr 1 or 2); a runtime\n// division by bt or fr on the start path cost ~1.5 us per call (cu-moe-mid 026t)\ntemplate <int BT>\nDEV int fnb(bool hot, int T) { return (hot && T > 8) ? ((T + 15) >> 4) : ((T + BT - 1) / BT); }\nDEV int fhr(bool hot, int T, int R) { return (hot && T > 8) ? (R >> 1) : R; }\n\ntemplate <int BT>\nDEV Item decode_any(int id, bool dyn, const int* iend, const int* iend2, const int* off, int nexp, int RB, const unsigned char* perm, bool srt) {\n  if (!dyn) return decode_item<BT>(id, iend, off, nexp, RB);\n  const int totH = iend[nexp - 1];\n  const bool heavy = id < totH;\n  const int* ie = heavy ? iend : iend2;\n  const int r0 = heavy ? id : id - totH;\n  int lo = 0, hi = nexp - 1;\n  while (lo < hi) { int mid = (lo + hi) >> 1; if (ie[mid] > r0) hi = mid; else lo = mid + 1; }\n  const int e = srt ? perm[lo] : lo;\n  const int r = r0 - (lo ? ie[lo - 1] : 0);\n  const int T = off[e + 1] - off[e];\n  const int ntb = (T + BT - 1) / BT;\n  const int nhb = srt ? ntb : heavy_blocks<BT>(T);\n  Item it;\n  it.e = e;\n  int tb;\n  if (heavy) { it.rb = r / nhb; tb = r - it.rb * nhb; }\n  else { it.rb = r; tb = ntb - 1; }\n  it.t0 = off[e] + tb * BT;\n  it.nt = min(BT, T - tb * BT);\n  return it;\n}\n\ntemplate <int NC> struct MinB { static constexpr int v = NC <= 2 ? 8 : ((16 / NC) > 0 ? (16 / NC) : 1); };\n\n// big token blocks keep NG x RPW accumulator sets: allow ~128+ registers\ntemplate <int NC, int BT> struct MinBB { static constexpr int v = (BT > 16 && NC <= 4) ? 2 : MinB<NC>::v; };\n// 016: the fused kernel\'s ring (113 KB) already limits it to 2 blocks per SM; asking for MinBB\'s 4\n// capped it at 80 registers, below what its gate/up + down paths need\ntemplate <int MODE, int NC, int BT> struct MinBM { static constexpr int v = MODE == 3 ? 2 : MinBB<NC, BT>::v; };\n\n// 025: a hot item\'s consumer side (024\'s slot loop and epilogue: 2 NKS slots, each 2 units of row\n// blocks rb and rb + 1 at 512 k plus 16 tokens\' x; (row block hr, token group tg) on chain 2 hr + tg).\n// 039: force-inlined after the consumer loop (025 called it out of line; 024 inlined it at item start,\n// ahead of the light body). Returns slot | phase << 8 | drop << 9.\ntemplate <int NW, int BT, int NS, int SU>\n__device__ __forceinline__ uint32_t hot_consume(int slot, uint32_t phase, int e, int rb, int t0, int nt, int cph, int first,\n                                             float gsc, __nv_bfloat16* inter, float* y, float* ss,\n                                             const __nv_bfloat16* normw) {\n  using S = SmemT<NW, BT, NS, SU, 1>;\n  extern __shared__ __align__(16) unsigned char smem_raw[];\n  S& sm = *reinterpret_cast<S*>(smem_raw);\n  constexpr int UQ = U5B / 16;\n  constexpr int SUH = SU / 2;\n  constexpr int NKS = KST / SU;\n  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;\n  const int g = lane >> 2, q = lane & 3;\n  const int s5li = (warp & 1) * 32 + lane;\n  const int s5cw = s5li / 3, s5cs = 5 * (s5li - 3 * s5cw);\n  float acc[4][4];\n#pragma unroll\n  for (int a = 0; a < 4; ++a) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;\n  for (int hks = 0;;) {\n#pragma unroll 1\n    for (int u = 0; u < SUH; ++u) {\n      uint32_t s5a[2], s5c[2], s5d[2];\n#pragma unroll\n      for (int hr = 0; hr < 2; ++hr) {\n        const uint32_t* sb = reinterpret_cast<const uint32_t*>(&sm.wb[slot][0][0][0] + (hr * SUH + u) * UQ + 512) + (warp >> 1) * (S5H / 4);\n        s5a[hr] = sb[s5li];\n        s5c[hr] = sb[64 + s5cw] >> s5cs;\n        s5d[hr] = sb[86 + (warp & 1)];\n      }\n#pragma unroll 1\n      for (int cc = 0; cc < CPS; ++cc) {\n        uint32_t b[2][8];\n#pragma unroll\n        for (int tg = 0; tg < 2; ++tg) {\n          const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][g][tg * SUH * BK + u * BK + cc * 64 + q * 16]);\n          const uint4 v0 = xp[0], v1 = xp[1];\n          b[tg][0] = v0.x; b[tg][1] = v0.y; b[tg][2] = v0.z; b[tg][3] = v0.w;\n          b[tg][4] = v1.x; b[tg][5] = v1.y; b[tg][6] = v1.z; b[tg][7] = v1.w;\n        }\n        uint4 wv[2];\n        uint32_t s2[2];\n#pragma unroll\n        for (int hr = 0; hr < 2; ++hr) {\n          wv[hr] = (&sm.wb[slot][0][0][0] + (hr * SUH + u) * UQ)[(warp * 4 + cc) * 32 + lane];\n          s2[hr] = ((cc == 3 ? s5c[hr] : (s5a[hr] >> (5 * cc))) & 0x001F001Fu) * 16u + s5d[hr];\n        }\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n#pragma unroll\n          for (int hr = 0; hr < 2; ++hr) {\n            const uint32_t w = j == 0 ? wv[hr].x : j == 1 ? wv[hr].y : j == 2 ? wv[hr].z : wv[hr].w;\n            uint32_t a[4];\n            dequant_s2_r13(w, s2[hr], a);\n#pragma unroll\n            for (int tg = 0; tg < 2; ++tg) mma_bf16(acc[2 * hr + tg], a, b[tg][2 * j], b[tg][2 * j + 1]);\n          }\n        }\n      }\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(&sm.empty[slot]);\n    if (++slot == NS) { slot = 0; phase ^= 1u; }\n    if (++hks == 2 * NKS) break;\n    mbar_wait(&sm.full[slot], phase);\n  }\n  // 013: drop0 was set before the static item\'s last stage arrived, so it is read after that wait\n  const bool drop = first && sm.drop0 != 0;\n  if (!cph) {\n#pragma unroll\n    for (int hr = 0; hr < 2; ++hr) {\n      const int col = ((rb + hr) * NW + warp) * 8 + g;\n#pragma unroll\n      for (int h = 0; h < 2; ++h)\n#pragma unroll\n        for (int i = 0; i < 2; ++i) {\n          const int tok = h * 8 + 2 * q + i;\n          if (tok < nt && !drop) {\n            const float gt = acc[2 * hr + h][i] * gsc, up = acc[2 * hr + h][2 + i] * gsc;\n            const float v = gt / (1.f + __expf(-gt)) * up;\n            inter[(size_t)(t0 + tok) * NOUT + col] = __float2bfloat16_rn(v);\n          }\n        }\n    }\n  } else {\n    float wr[2][2];\n#pragma unroll\n    for (int hr = 0; hr < 2; ++hr) {\n      const int n0 = ((rb + hr) * NW + warp) * 16 + g;\n      wr[hr][0] = (1.f + __bfloat162float(normw[n0])) * gsc;\n      wr[hr][1] = (1.f + __bfloat162float(normw[n0 + 8])) * gsc;\n    }\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n#pragma unroll\n      for (int i = 0; i < 2; ++i) {\n        const int tok = h * 8 + 2 * q + i;\n        const bool v = tok < nt;\n        float part = 0.f;\n#pragma unroll\n        for (int hr = 0; hr < 2; ++hr) {\n          const int n0 = ((rb + hr) * NW + warp) * 16 + g;\n          const float y0 = acc[2 * hr + h][i] * wr[hr][0], y1 = acc[2 * hr + h][2 + i] * wr[hr][1];\n          if (v) {\n            const size_t base = (size_t)(t0 + tok) * NOUT;\n            y[base + n0] = y0;\n            y[base + n0 + 8] = y1;\n          }\n          part += v ? y0 * y0 + y1 * y1 : 0.f;\n        }\n        part += __shfl_xor_sync(0xffffffffu, part, 4);\n        part += __shfl_xor_sync(0xffffffffu, part, 8);\n        part += __shfl_xor_sync(0xffffffffu, part, 16);\n        if (g == 0 && v) atomicAdd(&ss[t0 + tok], part);\n      }\n  }\n  return (uint32_t)slot | (phase << 8) | (drop ? 512u : 0u);\n}\n\n// Warp-specialized: warps 0..NW-1 consume (one 16-row tile each), warp NW produces (TMA).\n// wq: units [E][RT/4][KST][UNIT bytes]\n// RPW: 16-row tiles per consumer warp (the token fragments are loaded once per warp and reused).\n// DYN (compile time): items from the atomic queue, passed to the consumers through smem (bs > 1);\n// otherwise the static round-robin of 023, where producer and consumers decode items themselves\n// and no queue or smem item path exists in the kernel (bs 1).\n// 050: the queue gate/up kernel has one more warp, which publishes finished items to the per-expert\n// counters (the fence there would otherwise stall an issue-bound consumer warp for microseconds)\n// 052: only for BT <= 16 (decode); a BT-32 block keeps 160 threads (115 regs, 3 blocks per SM) and its\n// consumer warps publish themselves (047), which is cheaper there than a spilling 192-thread block\ntemplate <int MODE, bool DYN, int BT> struct PubW { static constexpr int v = ((MODE == 1 || MODE == 3) && DYN && BT <= 16) ? 1 : 0; };\n\ntemplate <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN>\n__global__ void __launch_bounds__((NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, MinBM<MODE, NW / RPW, BT>::v) gemm_kernel(GemmParams p) {\n  static_assert(NW % 4 == 0 && BT <= 64 && KST % SU == 0 && NW % RPW == 0, "config");\n  // 061: MODE 3 = gate/up and down in one persistent kernel (queue path, BT 8): each block takes gate/up\n  // items from queue 0 until it is empty, then down items from queue 1 in the same shared-memory ring,\n  // so a block goes on to down work without a second launch, prologue or ring refill. Down items wait\n  // (acquire) for their expert\'s gate/up tiles as in 047. No deadlock: the grid is resident (one block\n  // per occupancy slot), every gate/up item is taken before any down item, and gate/up items never wait.\n  // 013 (clm & 1): residency is not needed. Queue items go only to running blocks, and a static item\n  // whose owner has not started is claimed and run by a producer waiting on that item\'s expert.\n  constexpr bool FUSED = MODE == 3;\n  static_assert(!FUSED || (DYN && BT <= 8 && RPW == 1), "fused config");\n  // 005 (fused, f & 4194304): the down queue\'s last L items (L = gridDim.x x (1 + (f >> 23 & 3)) / 2)\n  // run as two 32-row half items each (tiles 0-1 / 2-3 of the 64-row group), so the final wave is\n  // half as long. Each ring slot of a half item carries TWO K-stages of its 32 rows (stage 2j in tile\n  // positions 0-1 of every unit, 2j+1 in positions 2-3; x rows of 2j at 0-3, of 2j+1 at 4-7), so a\n  // block keeps 36 KB per slot in flight (064 put one K-stage per slot, halving that, and lost) and\n  // each warp reads the same tile position and does the same work per slot as in a whole item. Warps\n  // 2-3 hold the odd stages\' partial tiles and hand them to warps 0-1 through smem at the item\'s end.\n  // Only items of <= 4 tokens fit (8 x rows per slot); a bigger one runs whole, its second half skips.\n  constexpr bool HK2 = FUSED && NW == 4 && BT == 8;\n  constexpr bool S5 = FUSED && FAST >= 2;\n  // 025: hot items are compiled only into the FAST == 3 instance (5-bit units), which the host runs\n  // above bs 8; at bs <= 8 no expert has more than 8 tokens and FAST == 2 is P49\'s code\n  constexpr bool HOTC = S5 && FAST == 3;\n  static_assert(!S5 || (NW == 4 && RPW == 1), "s5 config");\n  constexpr int UB = S5 ? U5B : UNIT;    // bytes per unit, global and (S5: packed) in the ring slot\n  constexpr int UQ = UB / 16;            // smem unit pitch in uint4 (S5 slots hold SU packed units)\n  constexpr int NCW = NW / RPW;          // consumer warps\n  using S = SmemT<NW, BT, NS, SU, (FUSED ? 1 : 0)>;\n  extern __shared__ __align__(16) unsigned char smem_raw[];\n  S& sm = *reinterpret_cast<S*>(smem_raw);\n  constexpr int PUB = PubW<MODE, DYN, BT>::v;\n  constexpr int NT = (NCW + 1 + PUB) * 32;\n  constexpr int NG = BT / 8;\n  constexpr int NACC = NG > 2 ? 1 : (NG * RPW == 1 ? 4 : 2);\n  constexpr int NKS = KST / SU;          // stages per item\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int nexp = p.nexp;\n  const int RB = p.RT / NW;\n  const int RG = p.RT / 4;\n  const bool hot = HOTC && (p.fuse_final & 131072) && !(p.fuse_final & 1048576) && nexp <= 32;  // 023\n\n  if (tid == NCW * 32) {  // producer lane 0, so the bs-1 prefetch below can use them at once\n    for (int i = 0; i < NS; ++i) { mbar_init(&sm.full[i], 1); mbar_init(&sm.empty[i], NCW); }\n    if (PUB) for (int i = 0; i < 2; ++i) { mbar_init(&sm.pubf[i], NCW); mbar_init(&sm.pube[i], 1); }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  // bs 1, gate/up (static order): the token\'s local experts come straight from topk_ids (an input),\n  // in the route kernel\'s order (ascending local expert, one pair each), and x is row 0, so the\n  // producer issues its first item\'s first stages (weights and x) before waiting for the route\n  // kernel. The item it derives is the one decode_item gives from the route kernel\'s offsets.\n  // ASSUMPTION: x (hidden_states) and topk_ids are complete before the MoE call starts (true here: they\n  // are inputs). Inside a layer where x is written by this kernel\'s PDL predecessor (e.g. a pre-expert\n  // RMSNorm that triggers dependents at entry), issue only the weight TMAs before the wait and the x\n  // TMAs after it, or the early x copy reads stale data.\n  int pf = 0;\n  if constexpr (MODE == 1 && !DYN) {\n    if (p.M == 1 && warp == NCW) {\n      const unsigned FULL = 0xffffffffu;\n      int le = -1;\n      if (lane < p.topk) { const int v = __ldg(p.ids + lane) - p.e0; if (v >= 0 && v < nexp) le = v; }\n      bool first = le >= 0;\n      for (int j = 0; j < p.topk; ++j) { const int o = __shfl_sync(FULL, le, j); if (j < lane && o == le) first = false; }\n      int below = 0, cnt = 0, dist_below = 0;\n      for (int j = 0; j < p.topk; ++j) {\n        const int o = __shfl_sync(FULL, le, j);\n        const bool f = __shfl_sync(FULL, first, j);\n        if (le >= 0 && o >= 0) {\n          if (o == le) ++cnt;\n          if (o < le) { ++below; if (f) ++dist_below; }\n        }\n      }\n      const int nact = __popc(__ballot_sync(FULL, first));\n      const bool big = __ballot_sync(FULL, cnt > BT) != 0u;\n      const int item = (int)blockIdx.x;\n      if (!big && item < nact * RB) {\n        const int k = item / RB, rb = item - k * RB;\n        const unsigned m = __ballot_sync(FULL, first && dist_below == k);\n        const int src = __ffs(m) - 1;\n        const int e = __shfl_sync(FULL, le, src);\n        const int nt = __shfl_sync(FULL, cnt, src);\n        const unsigned char* wsrc =\n            reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + e) * RG + (size_t)rb * (NW / 4)) * KST * UNIT;\n        pf = NS < NKS ? NS : NKS;\n        if (lane == 0) {\n          for (int k2 = 0; k2 < pf; ++k2) {\n            uint64_t* bar = &sm.full[k2];\n            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4)\n              tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + k2 * SU) * UNIT, SU * UNIT, bar);\n            for (int r = 0; r < nt; ++r) tma_load(&sm.x[k2][r][0], p.act + k2 * SU * BK, SU * BK * 2, bar);\n          }\n        }\n      }\n    }\n  }\n  // 067 (fused, f & 262144): block b\'s first gate/up item is item b. Its expert and row block follow\n  // from the per-expert counts of topk_ids (an input; the route kernel\'s offsets are their prefix), so\n  // the producer issues the item\'s first NS weight stages before the wait on the route kernel; x rows\n  // (the route\'s pair order) are loaded after the wait into the same stages.\n  int pf3 = 0, pe3 = 0, prb3 = 0, pt03 = 0, pnt3 = 0, ph3 = 0;  // 025: ph3 = the static item is hot\n  if constexpr (FUSED) {\n    if (p.fuse_final & 262144) {  // uniform: every thread counts its share of topk_ids\n      for (int e = tid; e < nexp; e += NT) sm.iend2[e] = 0;  // scratch until the prologue below\n      __syncthreads();\n      const int MK = p.M * p.topk;\n      for (int i = tid; i < MK; i += NT) {\n        const int v = __ldg(p.ids + i) - p.e0;\n        if (v >= 0 && v < nexp) atomicAdd(&sm.iend2[v], 1);\n      }\n      __syncthreads();\n    }\n    if ((p.fuse_final & 262144) && warp == NCW) {\n      const unsigned FULL = 0xffffffffu;\n      const int per = (nexp + 31) >> 5, base = lane * per;\n      int sI = 0, sT = 0;\n      for (int k = 0; k < per; ++k) {\n        const int e = base + k;\n        if (e < nexp) { const int T = sm.iend2[e]; sI += fhr(hot, T, RB) * fnb<BT>(hot, T); sT += T; }\n      }\n      int iI = sI, iT = sT;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int a = __shfl_up_sync(FULL, iI, d), b2 = __shfl_up_sync(FULL, iT, d);\n        if (lane >= d) { iI += a; iT += b2; }\n      }\n      const int tot0p = __shfl_sync(FULL, iI, 31);\n      const int b = (int)blockIdx.x;\n      if (b < tot0p) {\n        const unsigned m = __ballot_sync(FULL, iI - sI <= b && b < iI);\n        const int src = __ffs(m) - 1;\n        int fe = 0, frb = 0, ft0 = 0, fnt = 0, fh = 0;\n        if (lane == src) {\n          int r = iI - sI, t = iT - sT;\n          for (int k = 0; k < per; ++k) {\n            const int e = base + k;\n            if (e >= nexp) break;\n            const int T = sm.iend2[e], bt = fbt<BT>(hot, T), fr = frm(hot, T);\n            const int ntb = fnb<BT>(hot, T), ni = fhr(hot, T, RB) * ntb;\n            if (b < r + ni) {\n              const int loc = b - r;\n              const int rp = loc / ntb, tb = loc - rp * ntb;\n              fe = e; frb = rp * fr; ft0 = t + tb * bt; fnt = min(bt, T - tb * bt); fh = fr - 1;\n              break;\n            }\n            r += ni; t += T;\n          }\n        }\n        pe3 = __shfl_sync(FULL, fe, src); prb3 = __shfl_sync(FULL, frb, src);\n        pt03 = __shfl_sync(FULL, ft0, src); pnt3 = __shfl_sync(FULL, fnt, src);\n        ph3 = __shfl_sync(FULL, fh, src);\n        pf3 = (p.fuse_final & 524288) ? 1 : (NS < NKS ? NS : NKS);\n        if (lane == 0) {\n          const unsigned char* wsrc =\n              reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + pe3) * RG + (size_t)prb3 * (NW / 4)) * KST * UB;\n          sm.qit[0] = make_int4(pe3 | (ph3 << 19), prb3, pt03, pnt3);  // before the arrive below (release)\n          const int nu = (p.fuse_final & 1048576) ? SU / 2 : SU;  // units of each prefetched stage sent now\n          if (ph3) {  // 024: a 128-row x 16-token item, slot = 2 units of row blocks rb and rb + 1\n            constexpr int SUH = SU / 2;\n            for (int k2 = 0; k2 < pf3; ++k2) {\n              uint64_t* bar = &sm.full[k2];\n              mbar_expect_tx(bar, (uint32_t)(SU * UB + pnt3 * SUH * BK * 2));\n              tma_load(&sm.wb[k2][0][0][0], wsrc + (size_t)(k2 * SUH) * UB, SUH * UB, bar);\n              tma_load(&sm.wb[k2][0][0][0] + SUH * UQ, wsrc + (size_t)(KST + k2 * SUH) * UB, SUH * UB, bar);\n            }\n          } else {\n            for (int k2 = 0; k2 < pf3; ++k2) {\n              uint64_t* bar = &sm.full[k2];\n              mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + pnt3 * SU * BK * 2));\n#pragma unroll\n              for (int w4 = 0; w4 < NW / 4; ++w4)\n                tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + k2 * SU) * UB, nu * UB, bar);\n            }\n          }\n        }\n        __syncwarp();\n      }\n    }\n  }\n  // Programmatic dependent launch: gate/up waits here for the route kernel. Down reads only the\n  // route kernel\'s offsets before its wait (route completed before gate/up passed this wait and\n  // triggered down\'s launch), prefetches its first weight stages, and waits before it reads inter.\n  if (MODE != 2) pdl_wait();\n  pdl_trigger();\n  // 013: block b claims its static item (the route kernel zeroed the mask). The old mask word is\n  // first needed when the item\'s last stage is issued (NS < NKS: that stage goes out after this).\n  unsigned cold = 0;\n  if constexpr (FUSED) {\n    static_assert(!FUSED || NS < KST / SU, "013: the static item\'s last stage must follow the claim");\n    if (pf3 && (p.clm & 1) && lane == 0)  // pf3: producer warp with a static item\n      cold = atomicOr(p.claimw + (blockIdx.x >> 5), 1u << (blockIdx.x & 31));\n    if (tid == 0) sm.drop0 = 0;\n  }\n  // 062 (fused, f & 8192): the producer takes its first gate/up item now, so the queue round trip\n  // overlaps the offsets load (the route kernel zeroed the counter and completed before the wait above)\n  int qid0 = 0;\n  if (FUSED && (p.fuse_final & 8192) && !(p.fuse_final & 262144) && warp == NCW && lane == 0) qid0 = atomicAdd(p.qctr, 1);\n  for (int i = tid; i <= nexp; i += NT) sm.off[i] = __ldcg(p.offsets + i);\n  __syncthreads();\n  // sorted (queue only, <= 64 local experts): experts in descending token count (longest first, so the\n  // small experts\' cheap items fill the tail), and every token block of one (expert, row block) adjacent\n  // in the queue, so they run together and share the weight reads in L2. Otherwise heavy-first order.\n  const bool srt = DYN && p.sorted && nexp <= 64;\n  if (warp == 0) {\n    const int per = (nexp + 31) >> 5;\n    const int base = lane * per;\n    int sum = 0;\n    constexpr bool dyn = DYN;\n    int sum2 = 0, sum3 = 0;  // sum3 (024): down items, two row blocks per hot item\n    const int RBD = p.RT2 / NW;\n    if (srt) {\n      for (int k = 0; k < per; ++k) {\n        const int e = base + k;\n        if (e < nexp) {\n          const int T = sm.off[e + 1] - sm.off[e];\n          int rank = 0;\n          for (int e2 = 0; e2 < nexp; ++e2) {\n            const int T2 = sm.off[e2 + 1] - sm.off[e2];\n            rank += (T2 > T) || (T2 == T && e2 < e);\n          }\n          sm.perm[rank] = (unsigned char)e;\n        }\n      }\n      __syncwarp();\n    }\n    for (int k = 0; k < per; ++k) {\n      const int pos = base + k;\n      if (pos < nexp) {\n        const int e = srt ? sm.perm[pos] : pos;\n        const int T = sm.off[e + 1] - sm.off[e], rbe = fhr(hot, T, RB);\n        const int nb = T > 0 ? fnb<BT>(hot, T) : 0, nh = (dyn && !srt && !hot) ? heavy_blocks<BT>(T) : nb;\n        sum += rbe * nh; sum2 += rbe * (nb - nh); sum3 += fhr(hot, T, RBD) * nb;\n      }\n    }\n    int inc = sum, inc2 = sum2, inc3 = sum3;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(0xffffffffu, inc, d), v2 = __shfl_up_sync(0xffffffffu, inc2, d);\n      const int v3 = __shfl_up_sync(0xffffffffu, inc3, d);\n      if (lane >= d) { inc += v; inc2 += v2; inc3 += v3; }\n    }\n    int run = inc - sum, run2 = inc2 - sum2, run3 = inc3 - sum3;\n    for (int k = 0; k < per; ++k) {\n      const int pos = base + k;\n      if (pos < nexp) {\n        const int e = srt ? sm.perm[pos] : pos;\n        const int T = sm.off[e + 1] - sm.off[e], rbe = fhr(hot, T, RB);\n        const int nb = T > 0 ? fnb<BT>(hot, T) : 0, nh = (dyn && !srt && !hot) ? heavy_blocks<BT>(T) : nb;\n        run += rbe * nh; run2 += rbe * (nb - nh); run3 += fhr(hot, T, RBD) * nb;\n        sm.iend[pos] = run; sm.iend2[pos] = run2;\n        if constexpr (FUSED) sm.iendB[pos] = run3;  // BT 8: every token block heavy\n      }\n    }\n    if constexpr (HK2) {\n      // 006 (f & 33554432, <= 32 local experts, lane = expert): the down queue ends with experts of\n      // <= 4 tokens, whose items can be halved. Walking from the last expert back until those light\n      // experts\' items cover the half region (c = the largest e with that many light items in\n      // [e, nexp)), the heavy experts met on the way move to just before the light ones; experts\n      // below c keep index order, so the down queue still starts on the experts gate/up finished first.\n      if ((p.fuse_final & (4194304 | 33554432)) == (4194304 | 33554432) && nexp <= 32) {\n        const unsigned FULL = 0xffffffffu;\n        const int RB2 = p.RT2 / NW;\n        const int e = lane;\n        const int T = e < nexp ? sm.off[e + 1] - sm.off[e] : 0;\n        const bool lt = T <= 4;\n        int suf = (T > 0 && lt) ? RB2 : 0;\n#pragma unroll\n        for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_down_sync(FULL, suf, d); if (lane + d < 32) suf += v; }\n        int totb = fnb<BT>(hot, T) * fhr(hot, T, RB2);  // 024: down items\n#pragma unroll\n        for (int d = 16; d; d >>= 1) totb += __shfl_xor_sync(FULL, totb, d);\n        const int L = min(totb, ((int)gridDim.x * (1 + ((p.fuse_final >> 23) & 3))) >> 1);\n        const unsigned okm = __ballot_sync(FULL, e < nexp && L > 0 && suf >= L);\n        const int c = okm ? 31 - __clz(okm) : 32;\n        const unsigned hm = __ballot_sync(FULL, e < nexp && e >= c && !lt);\n        const unsigned lm = __ballot_sync(FULL, e < nexp && e >= c && lt);\n        const unsigned below = (1u << lane) - 1u;\n        int pos = e;\n        if (e < nexp && e >= c) pos = lt ? c + __popc(hm) + __popc(lm & below) : c + __popc(hm & below);\n        if (e < nexp) sm.perm[pos] = (unsigned char)e;\n        __syncwarp();\n        const int ep = e < nexp ? sm.perm[e] : 0;\n        const int Tp = sm.off[ep + 1] - sm.off[ep];\n        int inc = e < nexp ? fnb<BT>(hot, Tp) * fhr(hot, Tp, RB2) : 0;\n#pragma unroll\n        for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(FULL, inc, d); if (lane >= d) inc += v; }\n        if (e < nexp) sm.iendB[e] = inc;\n      }\n    }\n    if constexpr (MODE == 2 && DYN) {\n      // 007: down items of experts with 1..16 tokens (the sorted queue\'s suffix), for the half-item tail\n      int c16 = 0;\n      for (int k = 0; k < per; ++k) {\n        const int e = base + k;\n        if (e < nexp) { const int T = sm.off[e + 1] - sm.off[e]; c16 += (T >= 1 && T <= 16) ? 1 : 0; }\n      }\n      c16 = __reduce_add_sync(0xffffffffu, c16);\n      if (lane == 0) sm.iendB[0] = RB * c16;\n    }\n  }\n  __syncthreads();\n  constexpr bool dyn = DYN;\n  // 039: bs-1 down (static order): when twice the items still fit in one wave (2 local experts: 256\n  // half items on 264 blocks), each (expert, row block) item is split into two K halves. Each half\n  // stores its partial tile; the second to arrive (per-tile counter) adds the other\'s partial and\n  // runs the usual epilogue (y, sum of squares), so finalize is unchanged. fp32 a + b == b + a, so\n  // the result does not depend on which half arrives second.\n  constexpr bool KSP = MODE == 2 && !DYN && NG == 1 && (NKS % 2) == 0;\n  const int total0 = sm.iend[nexp - 1] + sm.iend2[nexp - 1];\n  const int ksh = (KSP && p.ksplit && 2 * total0 <= (int)gridDim.x && total0 * NW <= KCNT) ? 1 : 0;\n  const int nks = NKS >> ksh;            // stages per (half) item\n  const int total = total0 << ksh;\n  // 007 (verify down, sorted queue, f & 8388608 | 16777216): the queue\'s last hsplit items (all of\n  // experts with <= 16 tokens) run as two 64-row half items each. A half item\'s slot holds two\n  // K-stages of its 64 rows (unit 0 = stage 2j, unit 1 = stage 2j + 1, x rows of 2j at 0.., of 2j + 1\n  // at 16..), so a block keeps the same bytes in flight and the item takes half the slots; consumer\n  // warp w takes row tile w of both stages and adds the two partial tiles in registers at the end.\n  // f & 65536 sizes that region at half a grid, so each block of the last wave gets one half item.\n  constexpr bool HALF = MODE == 2 && DYN && NW == 8 && RPW == 2 && SU == 1 && BT >= 32 && (KST % 2) == 0;\n  int hsplit = 0;\n  if constexpr (HALF) {\n    if (srt && (p.fuse_final & (8388608 | 16777216)))\n      hsplit = min(sm.iendB[0], (p.fuse_final & 16777216) ? total : min(total, (int)gridDim.x >> ((p.fuse_final >> 16) & 1)));\n  }\n  const int hbase = total - hsplit;  // queue ids from hbase on: two half items per item\n  const int totalq = total + hsplit;\n  if (!FUSED && (int)blockIdx.x >= totalq) return;\n  const int nmy = (total - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;\n  const int nst = nmy * nks;  // stages of this block (static path only)\n\n  if (PUB && warp == NCW + 1) {\n    // ---------------- publisher (050) ----------------\n    // Waits for all consumer warps\' arrivals on an item (each arrive releases the warp\'s inter stores\n    // at CTA scope), then fences at GPU scope (cumulative over what it observed) and adds the item\'s\n    // tile x token count to its expert\'s counter.\n    if (p.gdone && lane == 0) {\n      for (int k = 0;; ++k) {\n        const int sl = k & 1;\n        mbar_wait(&sm.pubf[sl], (uint32_t)((k >> 1) & 1));\n        const int e = sm.pub_e[sl], n = sm.pub_n[sl];\n        if (e < 0) break;\n        asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");\n        atomicAdd(p.gdone + e, n);\n        mbar_arrive(&sm.pube[sl]);\n      }\n    }\n    return;\n  }\n\n  if (!DYN && warp == NCW) {\n    // ---------------- producer, static round-robin (023) ----------------\n    int ks = 0, slot = 0, li = 0, nt = 0, kb = 0;\n    const unsigned char* wsrc = nullptr;\n    const __nv_bfloat16* xsrc = nullptr;\n    const int pre = (MODE == 2) ? (nst < NS ? nst : NS) : pf;  // MODE 1: stages prefetched above\n    if (MODE == 2) {\n      // weights of the first `pre` stages, before the wait for gate/up (inter not read yet)\n      for (int s = 0; s < pre; ++s) {\n        if (ks == 0) {\n          const int id = (int)blockIdx.x + li * (int)gridDim.x;\n          const Item it = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);\n          wsrc = reinterpret_cast<const unsigned char*>(p.wq) +\n                 ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;\n          nt = it.nt;\n          kb = (id & ksh) * nks;\n        }\n        if (lane == 0) {\n          uint64_t* bar = &sm.full[slot];\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4)\n            tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + (kb + ks) * SU) * UNIT, SU * UNIT, bar);\n        }\n        if (++ks == nks) { ks = 0; ++li; }\n        if (++slot == NS) slot = 0;\n      }\n      pdl_wait();\n      ks = 0; slot = 0; li = 0;\n    }\n    for (int s = 0; s < nst; ++s) {\n      if (ks == 0) {\n        const int id = (int)blockIdx.x + li * (int)gridDim.x;\n        const Item it = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);\n        wsrc = reinterpret_cast<const unsigned char*>(p.wq) +\n               ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;\n        nt = it.nt;\n        kb = (id & ksh) * nks;\n        int row = 0;\n        if (lane < it.nt) row = (MODE == 1) ? p.pair_token[it.t0 + lane] : (it.t0 + lane);\n        xsrc = p.act + (size_t)row * KD;\n      }\n      if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n      uint64_t* bar = &sm.full[slot];\n      if (lane == 0 && s >= pre) {\n        mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n        for (int w4 = 0; w4 < NW / 4; ++w4)\n          tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + (kb + ks) * SU) * UNIT, SU * UNIT, bar);\n      }\n      if (lane < nt && (MODE == 2 || s >= pre)) tma_load(&sm.x[slot][lane][0], xsrc + (kb + ks) * SU * BK, SU * BK * 2, bar);\n      if (++ks == nks) { ks = 0; ++li; }\n      if (++slot == NS) slot = 0;\n    }\n    return;\n  }\n\n  if (FUSED && warp == NCW) {\n    // ---------------- producer, fused (061): gate/up queue, then down queue ----------------\n    const unsigned FULL = 0xffffffffu;\n    const int RB2 = p.RT2 / NW, RG2 = p.RT2 / 4;\n    const int tot0 = total, tot1 = sm.iendB[nexp - 1];\n    const int L = (HK2 && (p.fuse_final & 4194304)) ? min(tot1, ((int)gridDim.x * (1 + ((p.fuse_final >> 23) & 3))) >> 1) : 0;\n    const int tot1h = tot1 + L;\n    const bool ordB = HK2 && (p.fuse_final & (4194304 | 33554432)) == (4194304 | 33554432) && nexp <= 32;  // 006: down order in sm.perm\n    int slot = 0, s = 0, ph = 0;\n    const bool pre = (p.fuse_final & 262144) != 0;  // 067: first gate/up item static, queue 0 from gridDim.x\n    auto take = [&](int qi) -> int {\n      int v = 0;\n      if (lane == 0) v = atomicAdd(p.qctr + qi, 1);\n      v = __shfl_sync(FULL, v, 0);\n      return (pre && qi == 0) ? v + (int)gridDim.x : v;\n    };\n    // 013: static items [0, nst0) are claimed by their owners after the wait. One still unclaimed while\n    // a producer waits on that item\'s expert belongs to a block that is not running, so the producer\n    // claims and runs it: no down item waits on a block that may never be scheduled.\n    const bool clm = pre && (p.clm & 1) != 0;\n    const int nst0 = min((int)gridDim.x, tot0);\n    // claims one unclaimed static item of [lo, hi) and returns it, or -1; one mask word per lane, so\n    // one L2 round trip when every item is claimed (gridDim <= 1024, checked on the host)\n    auto sweep = [&](int lo, int hi) -> int {\n      if (lo >= hi) return -1;\n      const int w = (lo >> 5) + lane;\n      unsigned want = 0;\n      if (w * 32 < hi) {\n        const int b0 = max(lo - w * 32, 0), b1 = min(hi - w * 32, 32);\n        const unsigned rng = (b1 == 32 ? 0xffffffffu : (1u << b1) - 1u) & ~((1u << b0) - 1u);\n        want = ~ld_relaxed_gpu_u32(p.claimw + w) & rng;\n      }\n      for (unsigned m = __ballot_sync(FULL, want != 0u); m; m &= m - 1) {\n        const int src = __ffs(m) - 1;\n        int got = -1;\n        if (lane == src) {\n          while (want) {\n            const int bp = 31 - __clz(want);\n            const unsigned old = atomicOr(p.claimw + w, 1u << bp);\n            if (!(old & (1u << bp))) { got = w * 32 + bp; break; }\n            want &= ~old;\n          }\n        }\n        got = __shfl_sync(FULL, got, src);\n        if (got >= 0) return got;\n      }\n      return -1;\n    };\n    // cx-moe-098 (QDEC 1): lane e reads expert e\'s queue range, a ballot finds the owner of queue id q.\n    // At BT 8 every item is heavy, so this is decode_any\'s item exactly; > 32 experts keep decode_any.\n    auto lookup = [&](int q, int phase) -> Item {\n      if (nexp > 32) {\n        return phase ? decode_any<BT>(q, true, sm.iendB, sm.iend2, sm.off, nexp, RB2, sm.perm, ordB)\n                     : decode_any<BT>(q, true, sm.iend, sm.iend2, sm.off, nexp, RB, sm.perm, false);\n      }\n      int e = 0, o = 0, t = 0, lo = 0, hi = 0;\n      if (lane < nexp) {\n        const int* ends = phase ? sm.iendB : sm.iend;\n        e = (phase && ordB) ? (int)sm.perm[lane] : lane;\n        o = sm.off[e]; t = sm.off[e + 1] - o;\n        lo = lane ? ends[lane - 1] : 0; hi = ends[lane];\n      }\n      const unsigned hits = __ballot_sync(FULL, lane < nexp && lo <= q && q < hi);\n      const int owner = __ffs(hits) - 1;\n      e = __shfl_sync(FULL, e, owner); o = __shfl_sync(FULL, o, owner);\n      t = __shfl_sync(FULL, t, owner); lo = __shfl_sync(FULL, lo, owner);\n      const int bt = fbt<BT>(hot, t);\n      const int ntb = fnb<BT>(hot, t);\n      const int r = q - lo, rp = r / ntb, tb = r - rp * ntb;\n      return Item{e, rp * frm(hot, t), o + tb * bt, min(bt, t - tb * bt)};\n    };\n    int resume = -1;  // 013: the down item displaced by a swept static item, run after it\n    int id = pre ? (int)blockIdx.x : ((p.fuse_final & 8192) ? __shfl_sync(FULL, qid0, 0) : take(0));\n    if (id >= tot0) { ph = 1; id = take(1); }\n    int e_ready = -1;\n    while (id < (ph ? tot1h : tot0)) {\n      int hid = id, hfl = 0;  // 005: hfl 1 / 2 = first / second half (rows 0-31 / 32-63) of item hid\n      if (HK2 && ph && id >= tot1 - L) { const int h = id - (tot1 - L); hid = tot1 - L + (h >> 1); hfl = 1 + (h & 1); }\n      const Item it = lookup(ph ? hid : id, ph);\n      // 025: an item of an expert with > 8 tokens is a 128-row hot item whatever its own token count\n      // (024 tested nt > 8, so a last token block of 1-8 tokens ran as a 64-row item)\n      const bool hi = hot && (sm.off[it.e + 1] - sm.off[it.e]) > 8;\n      if (HK2 && hfl && (it.nt > 4 || hi)) {  // two stages of x for > 4 tokens do not fit a slot: run it whole once\n        if (hfl == 2) { id = take(1); continue; }\n        hfl = 0;\n      }\n      const unsigned char* wsrc = ph\n          ? reinterpret_cast<const unsigned char*>(p.wq2) + ((size_t)(p.e0 + it.e) * RG2 + (size_t)it.rb * (NW / 4)) * KST * UB\n          : reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UB;\n      if (ph && it.e != e_ready) {\n        // the expert\'s inter rows: all its gate/up tiles stored (counted by the publisher warps)\n        const int need = p.rt1 * (sm.off[it.e + 1] - sm.off[it.e]);\n        const int* gp = p.gdone + it.e;\n        const int slo = it.e ? sm.iend[it.e - 1] : 0, shi = min(sm.iend[it.e], nst0);  // 013: its static items\n        int spins = 0, sw = -1;\n        while (!__all_sync(FULL, ld_acquire_gpu(gp) >= need)) {\n          __nanosleep(64);\n          if (++spins > (1 << 24)) __trap();  // cannot happen (see above); fail loudly instead of hanging\n          if (clm && slo < shi && (spins & 15) == 0 && (sw = sweep(slo, shi)) >= 0) break;\n        }\n        if (sw >= 0) { resume = id; id = sw; ph = 0; continue; }  // 013: run the orphan first\n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n        e_ready = it.e;\n      }\n      int row = 0;\n      // 005: in a half item lanes 0-3 copy stage 2j\'s x rows, lanes 4-7 stage 2j+1\'s (token lane & 3)\n      const int xt = hfl ? (lane & 3) : lane;\n      const bool xl = hfl ? (lane < 8 && xt < it.nt) : (lane < it.nt);\n      if (xl) row = ph ? (it.t0 + xt) : p.pair_token[it.t0 + lane];\n      const __nv_bfloat16* xsrc = (ph ? (const __nv_bfloat16*)p.inter : p.act) + (size_t)row * KD;\n      const int nt = it.nt;\n      const int nki = hfl ? NKS / 2 : NKS;  // ring slots of this item\n      int nxt = 0, nph = ph;\n      if (pf3 && s == 0 && (ph || it.e != pe3 || it.rb != prb3 || it.t0 != pt03 || it.nt != pnt3)) __trap();  // 067: cannot happen\n      if (HK2 && hfl) {\n        const int hb = hfl - 1;\n        for (int ks = 0; ks < nki; ++ks) {\n          if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n          uint64_t* bar = &sm.full[slot];\n          if (lane == 0) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16) | (hfl << 17), it.rb, it.t0, it.nt);\n            mbar_expect_tx(bar, (uint32_t)(SU * UB + 2 * nt * SU * BK * 2));\n          }\n          __syncwarp();\n          if (lane < 4 * SU) {  // lane = (stage kk, unit u, codes 4 KB | scales 512 B) of the half\'s two tiles\n            const int kk = lane / (2 * SU), u = (lane >> 1) % SU;\n            const unsigned char* us = wsrc + (size_t)((2 * ks + kk) * SU + u) * UB;\n            if constexpr (S5) {\n              uint4* ud = &sm.wb[slot][0][0][0] + u * UQ;\n              if (lane & 1) tma_load(ud + 512 + kk * (S5H / 16), us + 8192 + hb * S5H, S5H, bar);\n              else tma_load(ud + kk * 256, us + hb * 4096, 4096, bar);\n            } else {\n              if (lane & 1) tma_load(&sm.wb[slot][0][u][512 + kk * 32], us + 8192 + hb * 512, 512, bar);\n              else tma_load(&sm.wb[slot][0][u][kk * 256], us + hb * 4096, 4096, bar);\n            }\n          }\n          if (xl) tma_load(&sm.x[slot][lane][0], xsrc + (2 * ks + (lane >> 2)) * SU * BK, SU * BK * 2, bar);\n          if (ks == nki - 1) nxt = take(1);\n          ++s;\n          if (++slot == NS) slot = 0;\n        }\n        id = nxt;\n        continue;\n      }\n      if (HK2 && hi) {\n        // 023: a 16-token item, 2 NKS slots of 512 k each; token 8 h + r of the item goes to x row r,\n        // columns from 512 h. 024: the slot\'s units 0-1 are row block rb\'s, units 2-3 row block rb + 1\'s\n        constexpr int SUH = SU / 2;\n        for (int ks = 0; ks < 2 * NKS; ++ks) {\n          if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n          uint64_t* bar = &sm.full[slot];\n          if (clm && pf3 && s == ks && ks == 2 * NKS - 1 && lane == 0 && ((cold >> (blockIdx.x & 31)) & 1u)) sm.drop0 = 1;\n          if (lane == 0 && s >= pf3) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16) | (1 << 19), it.rb, it.t0, it.nt);\n            mbar_expect_tx(bar, (uint32_t)(SU * UB + nt * SUH * BK * 2));\n            tma_load(&sm.wb[slot][0][0][0], wsrc + (size_t)(ks * SUH) * UB, SUH * UB, bar);\n            tma_load(&sm.wb[slot][0][0][0] + SUH * UQ, wsrc + (size_t)(KST + ks * SUH) * UB, SUH * UB, bar);\n          }\n          if (lane < nt) tma_load(&sm.x[slot][lane & 7][(lane >> 3) * SUH * BK], xsrc + ks * SUH * BK, SUH * BK * 2, bar);\n          if (ks == 2 * NKS - 1) {\n            if (resume >= 0) {\n              const int sw = sweep(0, nst0);\n              if (sw >= 0) nxt = sw;\n              else { nxt = resume; nph = 1; resume = -1; }\n            } else {\n              nxt = take(ph);\n              if (!ph && nxt >= tot0) { nph = 1; nxt = take(1); }\n            }\n          }\n          ++s;\n          if (++slot == NS) slot = 0;\n        }\n        id = nxt; ph = nph;\n        continue;\n      }\n      for (int ks = 0; ks < NKS; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n        uint64_t* bar = &sm.full[slot];\n        if (clm && pf3 && s == NKS - 1 && lane == 0 && ((cold >> (blockIdx.x & 31)) & 1u)) {\n          // 013: a sweep ran the static item; set before this stage\'s arrival below (pf3 < NKS), so the\n          // consumers see it when they reach the item\'s epilogue\n          sm.drop0 = 1;\n        }\n        if (lane == 0 && s < pf3 && (p.fuse_final & 1048576)) {  // 068: the rest of a half-prefetched stage\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4)\n            tma_load(&sm.wb[slot][w4][0][0] + (SU / 2) * UQ, wsrc + ((size_t)w4 * KST + ks * SU + SU / 2) * UB, (SU - SU / 2) * UB, bar);\n        }\n        if (lane == 0 && s >= pf3) {  // 067: the first pf3 stages\' weights went out before the route wait\n          if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16), it.rb, it.t0, it.nt);\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4)\n            tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar);\n        }\n        if (lane < nt) tma_load(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar);\n        if (ks == NKS - 1) {\n          if (resume >= 0) {\n            // 013: after a swept static item, any other orphan, then the down item it displaced\n            const int sw = sweep(0, nst0);\n            if (sw >= 0) nxt = sw;\n            else { nxt = resume; nph = 1; resume = -1; }\n          } else {\n            nxt = take(ph);\n            if (!ph && nxt >= tot0) { nph = 1; nxt = take(1); }\n          }\n        }\n        ++s;\n        if (++slot == NS) slot = 0;\n      }\n      id = nxt; ph = nph;\n    }\n    if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n    if (lane == 0) { sm.qit[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&sm.full[slot]); }\n    return;\n  }\n\n  if (!FUSED && DYN && warp == NCW) {\n    // ---------------- producer ----------------\n    int slot = 0, s = 0, li = 0;\n    auto next_id = [&]() -> int {\n      if (!dyn) return (int)blockIdx.x + (li++) * (int)gridDim.x;\n      int v = 0;\n      if (lane == 0) v = atomicAdd(p.qctr + (MODE - 1), 1);\n      return __shfl_sync(0xffffffffu, v, 0);\n    };\n    int id = next_id();\n    Item it = {0, 0, 0, 0};\n    const unsigned char* wsrc = nullptr;\n    const bool l2h = p.l2h != 0;\n    const uint64_t pol_first = l2_evict_first(), pol_last = l2_evict_last();\n    bool wfirst = false;  // this item\'s weights are read by one token block only\n    int hh = 0;           // 007: 0 = whole item, 1 / 2 = row half 0 / 1 (two K-stages per slot)\n    // cu-moe-prof-039 (sorted queue; gate/up f & 2^27, down f & 2^21): queue ids alternate between the\n    // two ends of the whole-item region (even ids from the heaviest expert, odd from the lightest), so\n    // consumer-bound heavy items and DRAM-bound light items run side by side instead of in two phases.\n    // Down\'s half items stay last. Each end keeps an (expert, row block)\'s token blocks adjacent.\n    // Gate/up with f & 2^17: its last grid of items (half a grid with f & 2^15) stays in sorted order,\n    // the lightest last, as down\'s half region keeps down\'s tail light.\n    const bool two_e = dyn && srt && ((MODE == 1 && (p.fuse_final & 134217728)) || (MODE == 2 && (p.fuse_final & 2097152)));\n    const int nwhole = HALF ? hbase : totalq - ((MODE == 1 && (p.fuse_final & 131072))\n        ? min(totalq, (int)gridDim.x >> ((p.fuse_final >> 15) & 1)) : 0);\n    auto set_item = [&]() {\n      int bid = id;\n      hh = 0;\n      if (HALF && id >= hbase) { const int k = id - hbase; bid = hbase + (k >> 1); hh = 1 + (k & 1); }\n      else if (two_e && id < nwhole) bid = (id & 1) ? nwhole - 1 - (id >> 1) : (id >> 1);\n      it = decode_any<BT>(bid, dyn, sm.iend, sm.iend2, sm.off, nexp, RB, sm.perm, srt);\n      wsrc = reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;\n      if (hh) wsrc += (size_t)(hh - 1) * KST * UNIT;\n      wfirst = l2h && (sm.off[it.e + 1] - sm.off[it.e]) <= BT;\n    };\n    if (id < totalq) set_item();\n    int pre = 0;\n    // 027 (FAST == 7): a stage-major inter puts a token block\'s rows of one K-stage in nt contiguous XROW\n    // rows (the smem row pitch), so one bulk copy per stage replaces nt row copies\n    constexpr bool xs1 = MODE == 2 && FAST == 7;\n    static_assert(FAST != 7 || SU == 1, "stage-major inter needs SU 1");\n    if (MODE == 2) {\n      // weights of the first item\'s first stages, before the wait for gate/up (inter not read yet)\n      if (id < totalq && !hh) {\n        pre = NS < NKS ? NS : NKS;\n        if (lane == 0) {\n          sm.qit[0] = make_int4(it.e, it.rb, it.t0, it.nt);\n          for (int k = 0; k < pre; ++k) {\n            uint64_t* bar = &sm.full[k];\n            if constexpr (xs1) mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT) + (uint32_t)it.nt * (uint32_t)(XROW * 2));\n            else mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + it.nt * SU * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4) {\n              if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar, pol_first);\n              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar);\n            }\n          }\n        }\n      }\n      // inter is gate/up\'s output: read only after the whole gate/up grid has finished\n      pdl_wait();\n    }\n    while (id < totalq) {\n      int row = 0, row2 = 0;\n      if (lane < it.nt) row = (MODE == 1) ? p.pair_token[it.t0 + lane] : (it.t0 + lane);\n      if (BT > 32 && lane + 32 < it.nt) row2 = (MODE == 1) ? p.pair_token[it.t0 + lane + 32] : (it.t0 + lane + 32);\n      const __nv_bfloat16* xsrc = p.act + (size_t)row * KD;\n      const __nv_bfloat16* xsrc2 = p.act + (size_t)row2 * KD;\n      const int nt = it.nt;\n      int nxt = totalq;\n      const int nsl = hh ? NKS / 2 : NKS;  // slots of this item\n      for (int ks = 0; ks < nsl; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n        uint64_t* bar = &sm.full[slot];\n        if (HALF && hh) {\n          // 007 half item: unit 0 = K-stage 2 ks, unit 1 = K-stage 2 ks + 1 of the half\'s 64 rows\n          if (lane == 0) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (hh << 16), it.rb, it.t0, it.nt);\n            if constexpr (xs1) mbar_expect_tx(bar, (uint32_t)(2 * UNIT) + 2u * (uint32_t)nt * (uint32_t)(XROW * 2));\n            else mbar_expect_tx(bar, (uint32_t)(2 * UNIT + 2 * nt * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < 2; ++w4) {\n              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * UNIT, UNIT, bar, pol_first);\n              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * UNIT, UNIT, bar);\n            }\n            if constexpr (xs1) {\n#pragma unroll\n              for (int h2 = 0; h2 < 2; ++h2) {\n                const __nv_bfloat16* xb = p.act + ((size_t)(2 * ks + h2) * p.npair + it.t0) * XROW;\n                if (l2h) tma_load_h(&sm.x[slot][16 * h2][0], xb, (uint32_t)nt * (uint32_t)(XROW * 2), bar, pol_last);\n                else tma_load(&sm.x[slot][16 * h2][0], xb, (uint32_t)nt * (uint32_t)(XROW * 2), bar);\n              }\n            }\n          }\n          if constexpr (!xs1) {\n            if (lane < nt) {\n#pragma unroll\n              for (int h2 = 0; h2 < 2; ++h2) {\n                if (l2h) tma_load_h(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * ks + h2) * BK, BK * 2, bar, pol_last);\n                else tma_load(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * ks + h2) * BK, BK * 2, bar);\n              }\n            }\n          }\n        } else {\n        if (lane == 0 && s >= pre) {\n          if (ks == 0) sm.qit[slot] = make_int4(it.e, it.rb, it.t0, it.nt);\n          if constexpr (xs1) mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT) + (uint32_t)nt * (uint32_t)(XROW * 2));\n          else mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar);\n          }\n        }\n        if constexpr (xs1) {\n          if (lane == 0) {\n            const __nv_bfloat16* xb = p.act + ((size_t)ks * p.npair + it.t0) * XROW;\n            if (l2h) tma_load_h(&sm.x[slot][0][0], xb, (uint32_t)nt * (uint32_t)(XROW * 2), bar, pol_last);\n            else tma_load(&sm.x[slot][0][0], xb, (uint32_t)nt * (uint32_t)(XROW * 2), bar);\n          }\n        } else {\n          if (lane < nt) {\n            if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar, pol_last);\n            else tma_load(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar);\n          }\n        }\n        if (BT > 32 && lane + 32 < nt) tma_load(&sm.x[slot][lane + 32][0], xsrc2 + ks * SU * BK, SU * BK * 2, bar);\n        }\n        if (ks == nsl - 1) nxt = next_id();\n        ++s;\n        if (++slot == NS) slot = 0;\n      }\n      id = nxt;\n      if (id < totalq) set_item();\n    }\n    // end of work: the consumers stop at an item id of -1\n    if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n    if (lane == 0) { sm.qit[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&sm.full[slot]); }\n    return;\n  }\n\n  // ---------------- consumers ----------------\n  const int g = lane >> 2, q = lane & 3;\n  const int s5li = (warp & 1) * 32 + lane;  // S5: this lane\'s word in its tile\'s row half\n  const int s5cw = s5li / 3, s5cs = 5 * (s5li - 3 * s5cw);\n  float acc[RPW][NACC][NG][4];\n  Item cur = {0, 0, 0, 0};\n  int cph = 0;  // 061: 1 = the current item is a down item (fused kernel)\n  int hk = 0, xg = g;  // 005: half item (1 / 2) | partial-tile buffer << 2; this lane\'s x row\n  int chh = 0;  // 007: 1 / 2 = the current item is row half 0 / 1 (two K-stages per slot)\n  int slot = 0, ks = 0, li = 0, kpart = 0, citem = 0;\n  uint32_t phase = 0;\n  int pk = 0;  // 050: items handed to the publisher\n  auto hand_off = [&](int e, int n) {\n    const int sl = pk & 1;\n    if (warp == 0) {\n      if (pk >= 2) mbar_wait(&sm.pube[sl], (uint32_t)(((pk >> 1) - 1) & 1));\n      if (lane == 0) { sm.pub_e[sl] = e; sm.pub_n[sl] = n; }\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(&sm.pubf[sl]);\n    ++pk;\n  };\n  int hotq = 0;  // 039: the light loop stopped at a hot item\nconsumer_top:\n  for (int s = 0;; ++s) {\n    if constexpr (DYN) mbar_wait(&sm.full[slot], phase);\n    else if (s >= nst) break;\n    if (ks == 0) {\n      if constexpr (DYN) {\n        const int4 v = sm.qit[slot];  // ordered after the full-barrier wait (memory clobber)\n        if (v.x < 0) {\n          if constexpr (PUB) { if (p.gdone) hand_off(-1, 0); }\n          break;\n        }\n        cur.e = v.x & 0xFFFF; cur.rb = v.y; cur.t0 = v.z; cur.nt = v.w;\n        cph = FUSED ? ((v.x >> 16) & 1) : 0;\n        chh = HALF ? (v.x >> 16) : 0;\n        if constexpr (HK2) {\n          hk = (hk & 4) | ((v.x >> 17) & 3);\n          xg = (hk & 3) ? ((warp >> 1) * 4 + (g & 3)) : g;\n        }\n        if constexpr (HOTC) {\n          // 039: a hot item leaves the light loop; its body follows the loop in program order, so the\n          // light loop\'s code sits where it does without hot items (code ahead of it costs ~0.3 us/KB)\n          if ((v.x >> 19) & 1) { hotq = 1; break; }\n        }\n      } else {\n        const int id = (int)blockIdx.x + li * (int)gridDim.x;\n        cur = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);\n        kpart = id & ksh;\n        citem = id >> ksh;\n      }\n#pragma unroll\n      for (int r = 0; r < RPW; ++r)\n#pragma unroll\n        for (int a = 0; a < NACC; ++a)\n#pragma unroll\n          for (int tg = 0; tg < NG; ++tg) { acc[r][a][tg][0] = acc[r][a][tg][1] = acc[r][a][tg][2] = acc[r][a][tg][3] = 0.f; }\n    }\n    const int ng = (cur.nt + 7) >> 3;\n    if constexpr (!DYN) mbar_wait(&sm.full[slot], phase);\n    // NGA token groups, fixed at compile time: a runtime `tg < ng` test around mma.sync costs a\n    // WARPSYNC per mma, so the stage body is instantiated for 1 and for NG active groups.\n    auto stage = [&](auto ngc) {\n      constexpr int NGA = decltype(ngc)::value;\n#pragma unroll\n      for (int u = 0; u < SU; ++u) {\n        uint2 sv[RPW];\n        uint32_t s5a = 0, s5c = 0, s5d = 0;\n        if constexpr (S5) {\n          const uint32_t* sb = reinterpret_cast<const uint32_t*>(&sm.wb[slot][0][0][0] + u * UQ + 512) + (warp >> 1) * (S5H / 4);\n          s5a = sb[s5li];\n          s5c = sb[64 + s5cw] >> s5cs;\n          s5d = sb[86 + (warp & 1)];\n        } else {\n#pragma unroll\n          for (int r = 0; r < RPW; ++r) {\n            const int ti = warp * RPW + r;\n            sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][ti >> 2][u][0] + 512)[(ti & 3) * 32 + lane];\n          }\n        }\n#pragma unroll\n        for (int cc = 0; cc < CPS; ++cc) {\n          uint32_t b[NGA][8];\n#pragma unroll\n          for (int tg = 0; tg < NGA; ++tg) {\n            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][tg * 8 + (HK2 ? xg : g)][u * BK + cc * 64 + q * 16]);\n            const uint4 v0 = xp[0], v1 = xp[1];\n            b[tg][0] = v0.x; b[tg][1] = v0.y; b[tg][2] = v0.z; b[tg][3] = v0.w;\n            b[tg][4] = v1.x; b[tg][5] = v1.y; b[tg][6] = v1.z; b[tg][7] = v1.w;\n          }\n#pragma unroll\n          for (int r = 0; r < RPW; ++r) {\n            const int ti = warp * RPW + r;\n            const uint4 wv = (&sm.wb[slot][ti >> 2][0][0] + u * UQ)[((ti & 3) * 4 + cc) * 32 + lane];\n            uint32_t slo = 0, shi = 0, s2 = 0;\n            if constexpr (S5) s2 = ((cc == 3 ? s5c : (s5a >> (5 * cc))) & 0x001F001Fu) * 16u + s5d;\n            else if constexpr (FAST) s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);\n            else make_scales(((cc < 2) ? sv[r].x : sv[r].y) >> ((cc & 1) * 16), false, slo, shi);\n            const uint32_t wj[4] = {wv.x, wv.y, wv.z, wv.w};\n#pragma unroll\n            for (int j = 0; j < 4; ++j) {\n              uint32_t a[4];\n              if constexpr (FUSED && FAST) dequant_s2_r13(wj[j], s2, a);\n              else if constexpr (FAST) dequant_s2(wj[j], s2, a);\n              else dequant(wj[j], slo, shi, a);\n#pragma unroll\n              for (int tg = 0; tg < NGA; ++tg) mma_bf16(acc[r][j % NACC][tg], a, b[tg][2 * j], b[tg][2 * j + 1]);\n            }\n          }\n        }\n      }\n    };\n    // NG > 2: each word is dequantized once per stage (RPW row tiles per warp) and feeds every active\n    // token group; B fragments are loaded per group. Active groups rounded up to 1, 2, 4, 6 or 8\n    // (padded groups multiply stale x rows; their columns are never stored). 036: 3 groups too.\n    // 011 (spc true): with <= 2 active groups, the odd-j mmas go to the unused accumulators of group\n    // tg + 2, so each (row tile, group) runs two dependent mma chains instead of one (no new registers;\n    // the epilogue folds them).\n    auto stage_big = [&](auto ngc, auto spc) {\n      constexpr int NGA = decltype(ngc)::value;\n      constexpr int AO = (decltype(spc)::value && NGA <= 2 && NG >= 4) ? 2 : 0;\n#pragma unroll\n      for (int u = 0; u < SU; ++u) {\n        uint2 sv[RPW];\n#pragma unroll\n        for (int r = 0; r < RPW; ++r) {\n          const int ti = warp * RPW + r;\n          sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][ti >> 2][u][0] + 512)[(ti & 3) * 32 + lane];\n        }\n#pragma unroll\n        for (int cc = 0; cc < CPS; ++cc) {\n          uint32_t a[RPW][4][4];\n#pragma unroll\n          for (int r = 0; r < RPW; ++r) {\n            const int ti = warp * RPW + r;\n            const uint4 wv = (&sm.wb[slot][ti >> 2][u][0])[((ti & 3) * 4 + cc) * 32 + lane];\n            const uint32_t s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);\n            dequant_s2(wv.x, s2, a[r][0]);\n            dequant_s2(wv.y, s2, a[r][1]);\n            dequant_s2(wv.z, s2, a[r][2]);\n            dequant_s2(wv.w, s2, a[r][3]);\n          }\n#pragma unroll\n          for (int tg = 0; tg < NGA; ++tg) {\n            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][tg * 8 + g][u * BK + cc * 64 + q * 16]);\n            const uint4 v0 = xp[0], v1 = xp[1];\n#pragma unroll\n            for (int r = 0; r < RPW; ++r) {\n              mma_bf16(acc[r][0][tg], a[r][0], v0.x, v0.y);\n              mma_bf16(acc[r][0][tg + AO], a[r][1], v0.z, v0.w);\n              mma_bf16(acc[r][0][tg], a[r][2], v1.x, v1.y);\n              mma_bf16(acc[r][0][tg + AO], a[r][3], v1.z, v1.w);\n            }\n          }\n        }\n      }\n    };\n    // 007 half item (<= 16 tokens): slot unit r holds K-stage 2j + r of the half\'s 64 rows; this warp\n    // takes row tile `warp` of both, accumulator set r per stage (summed at the epilogue), x rows\n    // of stage 2j + r at 16 r..\n    auto stage_half = [&](auto ngc, auto spc) {\n      constexpr int NGA = decltype(ngc)::value;\n      constexpr int AO = (decltype(spc)::value && NGA <= 2 && NG >= 4) ? 2 : 0;  // 011\n      uint2 sv[2];\n#pragma unroll\n      for (int r = 0; r < 2; ++r) sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][r][0][0] + 512)[warp * 32 + lane];\n#pragma unroll\n      for (int cc = 0; cc < CPS; ++cc) {\n        uint32_t a[2][4][4];\n#pragma unroll\n        for (int r = 0; r < 2; ++r) {\n          const uint4 wv = (&sm.wb[slot][r][0][0])[(warp * 4 + cc) * 32 + lane];\n          const uint32_t s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);\n          dequant_s2(wv.x, s2, a[r][0]);\n          dequant_s2(wv.y, s2, a[r][1]);\n          dequant_s2(wv.z, s2, a[r][2]);\n          dequant_s2(wv.w, s2, a[r][3]);\n        }\n#pragma unroll\n        for (int tg = 0; tg < NGA; ++tg) {\n#pragma unroll\n          for (int r = 0; r < 2; ++r) {\n            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][16 * r + tg * 8 + g][cc * 64 + q * 16]);\n            const uint4 v0 = xp[0], v1 = xp[1];\n            mma_bf16(acc[r][0][tg], a[r][0], v0.x, v0.y);\n            mma_bf16(acc[r][0][tg + AO], a[r][1], v0.z, v0.w);\n            mma_bf16(acc[r][0][tg], a[r][2], v1.x, v1.y);\n            mma_bf16(acc[r][0][tg + AO], a[r][3], v1.z, v1.w);\n          }\n        }\n      }\n    };\n    auto run_stage = [&](auto spc) {\n    if constexpr (HALF && FAST) {\n      // 045: never-run code ahead of a hot loop costs time (cu-moe-mid [1381]), so the half items\' bodies\n      // (at most one item per block, in the last wave) come after the whole items\' bodies in program order\n      static_assert(NG == 4 || NG == 6 || NG == 8, "big NG");\n      if (!chh) {\n        if (ng <= 1) stage_big(std::integral_constant<int, 1>{}, spc);\n        else if (ng <= 2) stage_big(std::integral_constant<int, 2>{}, spc);\n        else if (ng <= 3) stage_big(std::integral_constant<int, 3>{}, spc);  // 036: 17-24 tokens, no padded group\n        else if (NG == 4 || ng <= 4) stage_big(std::integral_constant<int, (NG < 4 ? NG : 4)>{}, spc);\n        else if (NG == 6 || ng <= 6) stage_big(std::integral_constant<int, (NG < 6 ? NG : 6)>{}, spc);\n        else stage_big(std::integral_constant<int, NG>{}, spc);\n      } else if (ng <= 1) stage_half(std::integral_constant<int, 1>{}, spc);\n      else stage_half(std::integral_constant<int, 2>{}, spc);\n    } else {\n    bool hdone = false;\n    if (hdone) {\n    } else if constexpr (NG == 1) stage(std::integral_constant<int, 1>{});\n    else if constexpr (NG == 2) {\n      if (ng >= 2) stage(std::integral_constant<int, 2>{});\n      else stage(std::integral_constant<int, 1>{});\n    } else {\n      static_assert(!FAST || NG == 4 || NG == 6 || NG == 8, "big NG");\n      if constexpr (FAST) {\n        if (ng <= 1) stage_big(std::integral_constant<int, 1>{}, spc);\n        else if (ng <= 2) stage_big(std::integral_constant<int, 2>{}, spc);\n        else if (ng <= 3) stage_big(std::integral_constant<int, 3>{}, spc);  // 036: 17-24 tokens, no padded group\n        else if (NG == 4 || ng <= 4) stage_big(std::integral_constant<int, (NG < 4 ? NG : 4)>{}, spc);\n        else if (NG == 6 || ng <= 6) stage_big(std::integral_constant<int, (NG < 6 ? NG : 6)>{}, spc);\n        else stage_big(std::integral_constant<int, NG>{}, spc);\n      }\n    }\n    }\n    };\n    // 011: two accumulator chains for items of <= 16 tokens (BT 32 configs only). Every pick of a BT-32\n    // config sets f & 268435456, so only the two-chain stage bodies are compiled into those kernels\n    // (cu-moe-prof-024: the one-chain bodies never ran, and unrolled code that never runs still costs)\n    if constexpr (NG >= 4) run_stage(std::true_type{});\n    else run_stage(std::false_type{});\n    __syncwarp();\n    if (lane == 0) mbar_arrive(&sm.empty[slot]);\n    if (++slot == NS) { slot = 0; phase ^= 1u; }\n    if (++ks == (((HK2 && (hk & 3)) || (HALF && chh)) ? NKS / 2 : nks)) {\n      ks = 0;\n      ++li;\n      // ---- epilogue for item cur (this warp\'s RPW x 16 rows) ----\n      // 013: the block\'s first item is its static item; drop0 was set before its last stage\'s arrival\n      const bool drop = FUSED && li == 1 && sm.drop0 != 0;\n      const float gsc = (FUSED && cph) ? p.gs2[p.e0 + cur.e] : p.gs[p.e0 + cur.e];\n      if constexpr (NG >= 4) {\n        // 011: fold the second chain of <= 2-group items (zeros when the split is off)\n        if (ng <= 2) {\n#pragma unroll\n          for (int r2 = 0; r2 < RPW; ++r2)\n#pragma unroll\n            for (int tg = 0; tg < 2; ++tg)\n#pragma unroll\n              for (int i = 0; i < 4; ++i) acc[r2][0][tg][i] += acc[r2][0][tg + 2][i];\n        }\n      }\n#pragma unroll\n      for (int rr = 0; rr < RPW; ++rr) {\n      int ti = warp * RPW + rr;\n      if constexpr (HALF) {\n        // 007 half item: one row tile per warp, its two K-stage partials summed here\n        if (chh) {\n          if (rr > 0) continue;\n          ti = (chh - 1) * 4 + warp;\n#pragma unroll\n          for (int tg = 0; tg < NG; ++tg)\n#pragma unroll\n            for (int r = 0; r < 4; ++r) acc[0][0][tg][r] += acc[RPW - 1][0][tg][r];\n        }\n      }\n#pragma unroll\n      for (int a = 1; a < NACC; ++a)\n#pragma unroll\n        for (int tg = 0; tg < NG; ++tg)\n#pragma unroll\n          for (int r = 0; r < 4; ++r) acc[rr][0][tg][r] += acc[rr][a][tg][r];\n      if constexpr (HK2) {\n        if (hk & 3) {\n          // 005: warps 2-3 summed the odd K-stages of the tiles of warps 0-1\n          float* cb = &sm.hred[(hk >> 2) & 1][warp & 1][0];\n          hk ^= 4;\n          if (warp >= 2) {\n#pragma unroll\n            for (int r = 0; r < 4; ++r) cb[r * 32 + lane] = acc[rr][0][0][r];\n          }\n          asm volatile("bar.sync 2, %0;\\n" :: "r"(NCW * 32) : "memory");\n          if (warp >= 2) continue;\n#pragma unroll\n          for (int r = 0; r < 4; ++r) acc[rr][0][0][r] += cb[r * 32 + lane];\n          ti = ((hk & 3) - 1) * 2 + (warp & 1);\n        }\n      }\n      if (MODE == 1 || (FUSED && !cph)) {\n        const int col = (cur.rb * NW + ti) * 8 + g;\n#pragma unroll\n        for (int tg = 0; tg < NG; ++tg) {\n          if (tg < ng) {\n#pragma unroll\n            for (int i = 0; i < 2; ++i) {\n              const int tok = tg * 8 + 2 * q + i;\n              if (tok < cur.nt && !drop) {\n                const float gt = acc[rr][0][tg][i] * gsc, up = acc[rr][0][tg][2 + i] * gsc;\n                const float v = gt / (1.f + __expf(-gt)) * up;\n                if constexpr (MODE == 1 && FAST == 7) p.inter[((size_t)(col >> 8) * p.npair + cur.t0 + tok) * XROW + (col & 255)] = __float2bfloat16_rn(v);\n                else p.inter[(size_t)(cur.t0 + tok) * NOUT + col] = __float2bfloat16_rn(v);\n              }\n            }\n          }\n        }\n      } else {\n        if (KSP && ksh) {\n          // K halves: store this half\'s tile, count arrivals; the second adds the first\'s tile\n          float* pb = p.ypart + (size_t)(citem * NW + ti) * 256;\n#pragma unroll\n          for (int r = 0; r < 4; ++r) pb[kpart * 128 + r * 32 + lane] = acc[rr][0][0][r];\n          __threadfence();\n          __syncwarp();\n          int old = 0;\n          if (lane == 0) old = atomicAdd(p.kcnt + citem * NW + ti, 1);\n          old = __shfl_sync(0xffffffffu, old, 0);\n          if (old == 0) continue;  // the other half finishes this tile\n          __threadfence();\n#pragma unroll\n          for (int r = 0; r < 4; ++r) acc[rr][0][0][r] += __ldcg(pb + (kpart ^ 1) * 128 + r * 32 + lane);\n        }\n        const int n0 = (cur.rb * NW + ti) * 16 + g, n1 = n0 + 8;\n        const float w0 = (1.f + __bfloat162float(p.normw[n0])) * gsc, w1 = (1.f + __bfloat162float(p.normw[n1])) * gsc;\n#pragma unroll\n        for (int tg = 0; tg < NG; ++tg) {\n          if (tg < ng) {\n#pragma unroll\n            for (int i = 0; i < 2; ++i) {\n              const int tok = tg * 8 + 2 * q + i;\n              const bool v = tok < cur.nt;\n              const float y0 = acc[rr][0][tg][i] * w0, y1 = acc[rr][0][tg][2 + i] * w1;\n              if (v) {\n                const size_t base = (size_t)(cur.t0 + tok) * NOUT;\n                p.y[base + n0] = y0;\n                p.y[base + n1] = y1;\n              }\n              float part = v ? y0 * y0 + y1 * y1 : 0.f;\n              part += __shfl_xor_sync(0xffffffffu, part, 4);\n              part += __shfl_xor_sync(0xffffffffu, part, 8);\n              part += __shfl_xor_sync(0xffffffffu, part, 16);\n              if (g == 0 && v) atomicAdd(&p.ss[cur.t0 + tok], part);\n            }\n          }\n        }\n      }\n      }  // rr\n      if constexpr (PUB) {\n        // 047: this warp\'s RPW tiles x nt tokens of inter are stored; 050: the publisher warp counts\n        // the item (NW tiles x nt) once all consumer warps have arrived\n        if (p.gdone && !(FUSED && cph) && !drop) hand_off(cur.e, NW * cur.nt);\n      }\n    }\n  }\n  if constexpr (HOTC) {\n    if (hotq) {\n      // 025: a hot item\'s slot loop and epilogue (its first slot\'s full barrier was waited above)\n      hotq = 0;\n      const float gsc = cph ? p.gs2[p.e0 + cur.e] : p.gs[p.e0 + cur.e];\n      const uint32_t hr = hot_consume<NW, BT, NS, SU>(slot, phase, cur.e, cur.rb, cur.t0, cur.nt, cph, li == 0 ? 1 : 0,\n                                                      gsc, p.inter, p.y, p.ss, p.normw);\n      slot = (int)(hr & 255u);\n      phase = (hr >> 8) & 1u;\n      ++li;\n      if constexpr (PUB) {\n        if (p.gdone && !cph && !(hr & 512u)) hand_off(cur.e, 2 * NW * cur.nt);\n      }\n      goto consumer_top;\n    }\n  }\n}\n\n// grid (M, NOUT / 1024), 256 threads, one float4 column group per thread. pair_of and topw (route\'s\n// outputs and an input) are read before the PDL wait; then every slot\'s y loads are issued together\n// with the ss loads, so the block costs about two L2 round trips after the down kernel ends.\n__global__ void finalize_kernel(const float* __restrict__ y, const float* __restrict__ ss,\n                                const int* __restrict__ pair_of, const float* __restrict__ topw,\n                                __nv_bfloat16* __restrict__ out, int topk) {\n  const int t = blockIdx.x;\n  const int c4 = blockIdx.y * blockDim.x + threadIdx.x;  // float4 index in the row\n  __shared__ float coef[MAXK];\n  __shared__ int pp[MAXK];\n  int pidx = -1;\n  float tw = 0.f;\n  if ((int)threadIdx.x < topk) {\n    pidx = __ldcg(pair_of + t * topk + threadIdx.x);\n    tw = topw[t * topk + threadIdx.x];\n    pp[threadIdx.x] = pidx;\n  }\n  pdl_wait();\n  __syncthreads();\n  if ((int)threadIdx.x < topk) coef[threadIdx.x] = pidx >= 0 ? tw * rsqrtf(__ldcg(ss + pidx) * (1.f / NOUT) + 1e-8f) : 0.f;\n  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n  for (int s0 = 0; s0 < topk; s0 += 8) {\n    float4 v[8];\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      const int pi = (s0 + i < topk) ? pp[s0 + i] : -1;\n      v[i] = pi >= 0 ? __ldcs(reinterpret_cast<const float4*>(y + (size_t)pi * NOUT) + c4) : make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    if (s0 == 0) __syncthreads();  // coef\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      const float cf = (s0 + i < topk) ? coef[s0 + i] : 0.f;\n      a.x += cf * v[i].x; a.y += cf * v[i].y; a.z += cf * v[i].z; a.w += cf * v[i].w;\n    }\n  }\n  __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);\n  uint2 st;\n  st.x = *reinterpret_cast<uint32_t*>(&lo);\n  st.y = *reinterpret_cast<uint32_t*>(&hi);\n  reinterpret_cast<uint2*>(out + (size_t)t * NOUT)[c4] = st;\n}\n\n// 012 (f & FIN2): the same grid, but every thread reads its token\'s pair ids and weights before the\n// PDL wait and, after it, issues all its slots\' ss and y loads at once and forms the coefficients\n// itself, so nothing after the wait waits on another load or on a block barrier.\ntemplate <int MKK>\n__global__ void finalize2_kernel(const float* __restrict__ y, const float* __restrict__ ss,\n                                 const int* __restrict__ pair_of, const float* __restrict__ topw,\n                                 __nv_bfloat16* __restrict__ out, int topk) {\n  const int t = blockIdx.x;\n  const int c4 = blockIdx.y * blockDim.x + threadIdx.x;\n  int pi[MKK];\n  float w[MKK];\n#pragma unroll\n  for (int s = 0; s < MKK; ++s) {\n    pi[s] = -1; w[s] = 0.f;\n    if (s < topk) { pi[s] = __ldcg(pair_of + t * topk + s); w[s] = __ldg(topw + t * topk + s); }\n  }\n  pdl_wait();\n  float q[MKK];\n  float4 v[MKK];\n#pragma unroll\n  for (int s = 0; s < MKK; ++s) {\n    q[s] = 0.f; v[s] = make_float4(0.f, 0.f, 0.f, 0.f);\n    if (pi[s] >= 0) {\n      q[s] = __ldcg(ss + pi[s]);\n      v[s] = __ldcs(reinterpret_cast<const float4*>(y + (size_t)pi[s] * NOUT) + c4);\n    }\n  }\n  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int s = 0; s < MKK; ++s) {\n    const float cf = pi[s] >= 0 ? w[s] * rsqrtf(q[s] * (1.f / NOUT) + 1e-8f) : 0.f;\n    a.x += cf * v[s].x; a.y += cf * v[s].y; a.z += cf * v[s].z; a.w += cf * v[s].w;\n  }\n  __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);\n  uint2 st;\n  st.x = *reinterpret_cast<uint32_t*>(&lo);\n  st.y = *reinterpret_cast<uint32_t*>(&hi);\n  reinterpret_cast<uint2*>(out + (size_t)t * NOUT)[c4] = st;\n}\n\n// 012 (f & FIN3): finalize_kernel with the slot map\'s barrier before the PDL wait and every slot\'s\n// y load issued before warp 0 forms the coefficients (its ss loads go out first and are consumed\n// only once the y loads are in flight): one round trip after the wait, one ss load per slot per block.\ntemplate <int MKK>\n__global__ void finalize3_kernel(const float* __restrict__ y, const float* __restrict__ ss,\n                                 const int* __restrict__ pair_of, const float* __restrict__ topw,\n                                 __nv_bfloat16* __restrict__ out, int topk) {\n  const int t = blockIdx.x;\n  const int c4 = blockIdx.y * blockDim.x + threadIdx.x;\n  __shared__ float coef[MAXK];\n  __shared__ int pp[MAXK];\n  int pidx = -1;\n  float tw = 0.f;\n  if ((int)threadIdx.x < topk) {\n    pidx = __ldcg(pair_of + t * topk + threadIdx.x);\n    tw = topw[t * topk + threadIdx.x];\n  }\n  if ((int)threadIdx.x < MAXK) pp[threadIdx.x] = pidx;\n  __syncthreads();\n  pdl_wait();\n  const float sv = pidx >= 0 ? __ldcg(ss + pidx) : 0.f;\n  float4 v[MKK];\n#pragma unroll\n  for (int i = 0; i < MKK; ++i) {\n    const int pi = pp[i];\n    v[i] = pi >= 0 ? __ldcs(reinterpret_cast<const float4*>(y + (size_t)pi * NOUT) + c4) : make_float4(0.f, 0.f, 0.f, 0.f);\n  }\n  if ((int)threadIdx.x < topk) coef[threadIdx.x] = pidx >= 0 ? tw * rsqrtf(sv * (1.f / NOUT) + 1e-8f) : 0.f;\n  __syncthreads();\n  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int i = 0; i < MKK; ++i) {\n    const float cf = i < topk ? coef[i] : 0.f;\n    a.x += cf * v[i].x; a.y += cf * v[i].y; a.z += cf * v[i].z; a.w += cf * v[i].w;\n  }\n  __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);\n  uint2 st;\n  st.x = *reinterpret_cast<uint32_t*>(&lo);\n  st.y = *reinterpret_cast<uint32_t*>(&hi);\n  reinterpret_cast<uint2*>(out + (size_t)t * NOUT)[c4] = st;\n}\n\n__global__ void route_kernel(const int* __restrict__ ids, int M, int topk, int lo, int nexp,\n                             int* __restrict__ offsets, int* __restrict__ pair_token,\n                             int* __restrict__ pair_of, float* __restrict__ ss,\n                             int* __restrict__ tok_cnt, int* __restrict__ tok_need,\n                             __nv_bfloat16* __restrict__ out, int* __restrict__ qctr, int* __restrict__ kcnt,\n                             int* __restrict__ gdone, unsigned* __restrict__ claimw, int nclw) {\n  extern __shared__ int s_rank[];\n  pdl_trigger();\n  if (threadIdx.x < 2) qctr[threadIdx.x] = 0;\n  if (kcnt) for (int i = threadIdx.x; i < KCNT; i += blockDim.x) kcnt[i] = 0;\n  if (gdone) for (int i = threadIdx.x; i < nexp; i += blockDim.x) gdone[i] = 0;\n  for (int i = threadIdx.x; i < nclw; i += blockDim.x) claimw[i] = 0u;\n  __shared__ int s_cnt[MAXE];\n  __shared__ int s_off[MAXE + 1];\n  const int tid = threadIdx.x;\n  const int MK = M * topk;\n  for (int e = tid; e < nexp; e += blockDim.x) s_cnt[e] = 0;\n  __syncthreads();\n  for (int i = tid; i < MK; i += blockDim.x) {\n    const int e = ids[i] - lo;\n    int r = -1;\n    if (e >= 0 && e < nexp) r = atomicAdd(&s_cnt[e], 1);\n    s_rank[i] = r;\n  }\n  __syncthreads();\n  if (tid < 32) {\n    const int per = (nexp + 31) >> 5;\n    const int base = tid * per;\n    int sum = 0;\n    for (int k = 0; k < per; ++k) { const int e = base + k; if (e < nexp) sum += s_cnt[e]; }\n    int inc = sum;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, d); if (tid >= d) inc += v; }\n    int run = inc - sum;\n    for (int k = 0; k < per; ++k) { const int e = base + k; if (e < nexp) { s_off[e] = run; run += s_cnt[e]; } }\n    if (tid == 31) s_off[nexp] = inc;\n  }\n  __syncthreads();\n  for (int e = tid; e <= nexp; e += blockDim.x) offsets[e] = s_off[e];\n  for (int i = tid; i < MK; i += blockDim.x) {\n    const int r = s_rank[i];\n    int pidx = -1;\n    if (r >= 0) { pidx = s_off[ids[i] - lo] + r; pair_token[pidx] = i / topk; }\n    pair_of[i] = pidx;\n  }\n  const int P = s_off[nexp];\n  for (int i = tid; i < P; i += blockDim.x) ss[i] = 0.f;\n  // (finalize writes every token\'s row, zeros for tokens with no local expert)\n}\n\nstatic int g_sms = 0;\nstatic int g_pdl = 1;\n\ntemplate <typename... KArgs, typename... Args>\nstatic void launch(void (*kern)(KArgs...), dim3 grid, int block, size_t smem, cudaStream_t st, bool pdl, Args... args) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = grid;\n  cfg.blockDim = dim3(block);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = st;\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = (pdl && g_pdl) ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...));\n}\n\ntemplate <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN>\nstruct Launcher {\n  static int occ;\n  static void init() {\n    if (occ) return;\n    auto k = gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN>;\n    const int sz = (int)sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>);\n    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);\n    int o = 0;\n    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, (NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, sz);\n    occ = o > 0 ? o : 1;\n  }\n  static void run(const GemmParams& p, int gm, cudaStream_t st) {\n    init();\n    const int per = (gm > 0 && gm < occ) ? gm : occ;\n    launch(gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN>, g_sms * per, (NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>), st, true, p);\n  }\n  static std::string info() {\n    init();\n    cudaFuncAttributes a;\n    cudaFuncGetAttributes(&a, gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN>);\n    char buf[256];\n    snprintf(buf, sizeof(buf), "mode %d nw %d rpw %d bt %d ns %d su %d dyn %d: regs %d local %d smem %d occ %d\\n", MODE, NW, RPW, BT, NS, SU, (int)DYN,\n             a.numRegs, (int)a.localSizeBytes, (int)sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>), occ);\n    return std::string(buf);\n  }\n};\ntemplate <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN> int Launcher<MODE, NW, RPW, BT, NS, SU, FAST, DYN>::occ = 0;\n\n// queue (DYN) configs and static round-robin configs\n#define MK_CFGS(X, MODE)       \\\n  X(MODE, 1, 8, 2, 16, 2, 1)   \\\n  X(MODE, 15, 4, 1, 8, 2, 4)   \\\n  X(MODE, 34, 8, 2, 32, 2, 1)\n#define MK_CFGS_S(X, MODE)     \\\n  X(MODE, 1, 8, 2, 16, 2, 1)   \\\n  X(MODE, 15, 4, 1, 8, 2, 4)\n\n#define MK_CASE_RUN(MODE, IDX, NW, RPW, BT, NS, SU) case IDX: Launcher<MODE, NW, RPW, BT, NS, SU, true, true>::run(p, gm, st); break;\n#define MK_CASE_INFO(MODE, IDX, NW, RPW, BT, NS, SU) s += Launcher<MODE, NW, RPW, BT, NS, SU, true, true>::info();\n#define MK_CASE_RUN_S(MODE, IDX, NW, RPW, BT, NS, SU) case IDX: Launcher<MODE, NW, RPW, BT, NS, SU, true, false>::run(p, gm, st); break;\n#define MK_CASE_INFO_S(MODE, IDX, NW, RPW, BT, NS, SU) s += Launcher<MODE, NW, RPW, BT, NS, SU, true, false>::info();\n\nstatic void dispatch(int mode, int cfg, const GemmParams& p, int gm, cudaStream_t st) {\n  if (!p.fastsf) {  // scales with zero/subnormal exponents: exact cvt path, one generic static config\n    if (mode == 1) Launcher<1, 4, 1, 8, 4, 1, false, false>::run(p, gm, st);\n    else Launcher<2, 4, 1, 8, 4, 1, false, false>::run(p, gm, st);\n    return;\n  }\n  if (mode == 3) {  // 061: fused gate/up + down (cfg 15 shape)\n    if (p.fastsf == 2) Launcher<3, 4, 1, 8, 2, 4, 2, true>::run(p, gm, st);\n    else Launcher<3, 4, 1, 8, 2, 4, true, true>::run(p, gm, st);\n    return;\n  }\n  if (p.dyn) {\n    if (p.xs) {  // 027: stage-major inter, cfg 34 for both GEMMs (FAST == 7 builds; 3 is 039-hotr\'s fused hot instance)\n      TORCH_CHECK(cfg == 34, "stage-major inter needs cfg 34");\n      if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, 7, true>::run(p, gm, st);\n      else Launcher<2, 8, 2, 32, 2, 1, 7, true>::run(p, gm, st);\n      return;\n    }\n    if (mode == 1) {\n      switch (cfg) { MK_CFGS(MK_CASE_RUN, 1) default: TORCH_CHECK(false, "bad cfg"); }\n    } else {\n      switch (cfg) { MK_CFGS(MK_CASE_RUN, 2) default: TORCH_CHECK(false, "bad cfg"); }\n    }\n  } else {\n    if (mode == 1) {\n      switch (cfg) { MK_CFGS_S(MK_CASE_RUN_S, 1) default: TORCH_CHECK(false, "bad cfg"); }\n    } else {\n      switch (cfg) { MK_CFGS_S(MK_CASE_RUN_S, 2) default: TORCH_CHECK(false, "bad cfg"); }\n    }\n  }\n}\n\nstatic std::string info_all() {\n  std::string s;\n  MK_CFGS(MK_CASE_INFO, 1)\n  MK_CFGS_S(MK_CASE_INFO_S, 1)\n  MK_CFGS(MK_CASE_INFO, 2)\n  s += Launcher<3, 4, 1, 8, 2, 4, true, true>::info();\n  s += Launcher<3, 4, 1, 8, 2, 4, 2, true>::info();\n  MK_CFGS_S(MK_CASE_INFO_S, 2)\n  s += "XS " + Launcher<1, 8, 2, 32, 2, 1, 7, true>::info();\n  s += "XS " + Launcher<2, 8, 2, 32, 2, 1, 7, true>::info();\n  return s;\n}\n\n}  // namespace mk\n\nstd::string init_all() {\n  int dev = 0;\n  cudaGetDevice(&dev);\n  cudaDeviceGetAttribute(&mk::g_sms, cudaDevAttrMultiProcessorCount, dev);\n  cudaFuncSetAttribute(mk::route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);\n  return mk::info_all();\n}\n\ntorch::Tensor forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,\n                      torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,\n                      torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,\n                      int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,\n                      int64_t fastsf, int64_t fuse) {\n  const int M = (int)x.size(0);\n  const int topk = (int)ids.size(1);\n  const int MK = M * topk;\n  TORCH_CHECK(nexp >= 1 && nexp <= mk::MAXE, "local_count out of range");\n  TORCH_CHECK(topk <= mk::MAXK, "top_k too large");\n  TORCH_CHECK(MK * 4 <= 160 * 1024, "too many tokens for route kernel");\n  auto st = at::cuda::getCurrentCUDAStream();\n  // 039: bs 1 (fuse & 8): the down GEMM may split K in two (decided on the device from the routing)\n  const int ksplit = (M == 1 && (fuse & 8)) ? 1 : 0;\n  // 047 / 061: above bs 1 (fuse & 128) per-expert gate/up counters let down items start in gate/up\'s\n  // tail, but only inside the fused bs 2-64 kernel (fuse & 16384, cfg 15): between two kernels the\n  // down kernel waits (griddepcontrol.wait) for the whole gate/up grid before it reads inter\n  const int ovl = (M > 1 && (fuse & 2) && (fuse & 128)) ? 1 : 0;\n  const bool fused = ovl && (fuse & 16384) && fastsf && cfg1 == 15 && cfg2 == 15 && !(fuse & 4) && !(fuse & 64);\n  // 013 (fuse & 67108864): one claim bit per block of the fused grid for the static first items; the\n  // one-pass sweep covers 1024 blocks, so a bigger grid falls back to 062\'s queue-only start\n  int nclw = 0;\n  if (fused && (fuse & 262144) && (fuse & 67108864)) {\n    using L3 = mk::Launcher<3, 4, 1, 8, 2, 4, true, true>;\n    L3::init();\n    const int grid3 = mk::g_sms * ((gm1 > 0 && gm1 < L3::occ) ? (int)gm1 : L3::occ);\n    if (grid3 <= 1024) nclw = (grid3 + 31) / 32;\n    else fuse &= ~(int64_t)(262144 | 524288 | 67108864);\n  } else {\n    fuse &= ~(int64_t)67108864;\n  }\n  TORCH_CHECK(fastsf < 2 || fused, "5-bit scale units are read only by the fused kernel");\n  auto ibuf = torch::empty({nexp + 1 + 2 * (int64_t)MK + 2 * (int64_t)M + 2 + (ksplit ? mk::KCNT : 0) + (fused ? nexp : 0) + nclw}, x.options().dtype(torch::kInt32));\n  int* offsets = ibuf.data_ptr<int>();\n  int* pair_token = offsets + nexp + 1;\n  int* pair_of = pair_token + MK;\n  int* tok_cnt = pair_of + MK;\n  int* tok_need = tok_cnt + M;\n  int* qctr = tok_need + M;\n  int* kcnt = ksplit ? qctr + 2 : nullptr;\n  int* gdone = fused ? qctr + 2 + (ksplit ? mk::KCNT : 0) : nullptr;\n  unsigned* claimw = reinterpret_cast<unsigned*>(qctr + 2 + (ksplit ? mk::KCNT : 0) + (fused ? nexp : 0));\n  auto ypart = torch::empty({(int64_t)(ksplit ? mk::KCNT * 256 : 1)}, x.options().dtype(torch::kFloat32));\n  // 027 (fuse bit 32): inter stage-major on the two-kernel queue path when both GEMMs run cfg 34\n  const int xs = (((fuse >> 32) & 1) && !fused && fastsf == 1 && (fuse & 2) && cfg1 == 34 && cfg2 == 34) ? 1 : 0;\n  auto inter = xs ? torch::empty({(int64_t)mk::KST * MK * mk::XROW}, x.options())\n                  : torch::empty({(int64_t)MK, mk::NOUT}, x.options());\n  auto y = torch::empty({(int64_t)MK, mk::NOUT}, x.options().dtype(torch::kFloat32));\n  auto ss = torch::empty({(int64_t)MK}, x.options().dtype(torch::kFloat32));\n  auto out = torch::empty({M, mk::NOUT}, x.options());\n  __nv_bfloat16* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n\n  mk::g_pdl = fuse >= 0 ? 1 : 0;  // fuse < 0: plain launches (A/B)\n  mk::launch(mk::route_kernel, 1, 1024, MK * sizeof(int), st, false, ids.data_ptr<int>(), M, topk, (int)e0, (int)nexp,\n             offsets, pair_token, pair_of, ss.data_ptr<float>(), tok_cnt, tok_need, outp, qctr, kcnt, gdone, claimw, nclw);\n  mk::GemmParams p1;\n  memset(&p1, 0, sizeof(p1));\n  p1.wq = reinterpret_cast<const uint4*>(w13q.data_ptr());\n  p1.wsf = reinterpret_cast<const uint2*>(w13sf.data_ptr());\n  p1.gs = gs13.data_ptr<float>();\n  p1.act = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n  p1.offsets = offsets;\n  p1.pair_token = pair_token;\n  p1.pair_of = pair_of;\n  p1.topw = topw.data_ptr<float>();\n  p1.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());\n  p1.xs = xs; p1.npair = MK;\n  p1.RT = 2 * mk::NOUT / 16;\n  p1.nexp = (int)nexp; p1.e0 = (int)e0; p1.topk = topk; p1.fastsf = (int)fastsf; p1.fuse_final = (int)(fuse & (8192 | 32768 | 65536 | 131072 | 262144 | 524288 | 1048576 | 2097152 | 4194304 | 8388608 | 16777216 | 33554432 | 134217728 | 268435456));\n  p1.dyn = (fuse & 2) ? 1 : 0; p1.qctr = qctr;\n  p1.ids = ids.data_ptr<int>(); p1.M = M; p1.sorted = (fuse & 4) ? 1 : 0; p1.l2h = (fuse & 64) ? 1 : 0;\n  p1.gdone = gdone; p1.rt1 = p1.RT;\n  p1.claimw = claimw; p1.clm = nclw ? 1 : 0;  // 013: claims (fuse & 67108864)\n  // 061 (fuse & 16384): bs 2-64 queue path with cfg 15 for both GEMMs runs them as one persistent kernel\n  if (!fused) mk::dispatch(1, (int)cfg1, p1, (int)gm1, st);\n\n  mk::GemmParams p2 = p1;\n  p2.wq = reinterpret_cast<const uint4*>(w2q.data_ptr());\n  p2.wsf = reinterpret_cast<const uint2*>(w2sf.data_ptr());\n  p2.gs = gs2.data_ptr<float>();\n  p2.act = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());\n  p2.inter = nullptr;\n  p2.y = y.data_ptr<float>();\n  p2.ss = ss.data_ptr<float>();\n  p2.tok_cnt = tok_cnt;\n  p2.tok_need = tok_need;\n  p2.out = outp;\n  TORCH_CHECK(normw.scalar_type() == torch::kBFloat16 && normw.is_contiguous(), "post_norm_w must be contiguous BF16");\n  p2.normw = reinterpret_cast<const __nv_bfloat16*>(normw.data_ptr());\n  p2.RT = mk::NOUT / 16;\n  p2.ksplit = ksplit; p2.ypart = ypart.data_ptr<float>(); p2.kcnt = kcnt;\n  if (fused) {\n    mk::GemmParams p3 = p1;  // gate/up fields, plus the down weights and the down epilogue\'s outputs\n    p3.wq2 = p2.wq; p3.gs2 = p2.gs; p3.RT2 = p2.RT;\n    p3.y = p2.y; p3.ss = p2.ss; p3.normw = p2.normw; p3.out = p2.out;\n    mk::dispatch(3, 15, p3, (int)gm1, st);\n  } else {\n    mk::dispatch(2, (int)cfg2, p2, (int)gm2, st);\n  }\n  const dim3 fgrid(M, mk::NOUT / 1024);\n  if ((fuse & 1073741824) && topk <= 8)\n    mk::launch(mk::finalize3_kernel<8>, fgrid, 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n  else if (fuse & 1073741824)\n    mk::launch(mk::finalize3_kernel<mk::MAXK>, fgrid, 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n  else if ((fuse & 536870912) && topk <= 8)\n    mk::launch(mk::finalize2_kernel<8>, fgrid, 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n  else if (fuse & 536870912)\n    mk::launch(mk::finalize2_kernel<mk::MAXK>, fgrid, 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n  else\n    mk::launch(mk::finalize_kernel, fgrid, 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n  return out;\n}\n'

CPP_SRC = r"""
#include <torch/extension.h>
std::string init_all();
torch::Tensor forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,
                      torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,
                      torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,
                      int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,
                      int64_t fastsf, int64_t fuse);
"""

# Bit positions (c0, c1, c2, sign) of each A-fragment element in a repacked 32-bit word, keyed by
# (h, l): h = 0 for rows g, 1 for rows g + 8; l = k offset 0..3 within the thread's 4-k group.
# dequant(), dequant_s2() and the direct path's dq() recover them as r0 = w & M, r1 = rotl(w, 10) & M,
# r2 = (rotl(w, 10) << 3) & M (= rotl(w, 13) & M), r3 = ((w & 0x001B001B) * 0x1084) & M, M = 0x81C081C0.
_POS = {(0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31),
        (1, 0): (28, 29, 30, 5), (1, 1): (12, 13, 14, 21),
        (0, 2): (25, 26, 27, 2), (0, 3): (9, 10, 11, 18),
        (1, 2): (4, 0, 1, 3), (1, 3): (20, 16, 17, 19)}


def _repack(wq: torch.Tensor, sf: torch.Tensor, gate_up: bool):
    """wq uint8 [E, N, K/2], sf e4m3 [E, N, K/16] -> uint8 units [E, N/64, K/256, 9216]: per
    64-row group and 256-k slice, 8 KB of codes laid out as each lane's mma A fragments
    ([tile][chunk][lane][4 words]) then 1 KB of its E4M3 scales ([tile][lane][8]). Pure
    re-layout of the NVFP4 data."""
    E, N, KH = wq.shape
    K = KH * 2
    RT, RG = N // 16, N // 64
    dev = wq.device
    if gate_up:
        half = N // 2
        rt = torch.arange(N // 16, device=dev).view(-1, 1)
        g = torch.arange(8, device=dev).view(1, -1)
        rows = torch.cat([8 * rt + g, half + 8 * rt + g], dim=1).reshape(-1)
    else:
        rows = None
    units = []
    for e in range(E):
        w = wq[e] if rows is None else wq[e][rows]
        s = sf[e] if rows is None else sf[e][rows]
        w = w.to(torch.int32)
        codes = torch.stack((w & 15, w >> 4), dim=-1).reshape(N, K)
        C = codes.view(RT, 2, 8, K // 64, 4, 4, 4)  # rt, h, g, c, q, j, l
        W = torch.zeros((RT, 8, K // 64, 4, 4), dtype=torch.int64, device=dev)  # rt, g, c, q, j
        for (h, l), pos in _POS.items():
            cv = C[:, h, :, :, :, :, l].to(torch.int64)
            for b in range(4):
                W |= ((cv >> b) & 1) << pos[b]
        W = W.permute(0, 2, 1, 3, 4)  # rt, c, g, q, j
        W = torch.where(W >= 2 ** 31, W - 2 ** 32, W).to(torch.int32).contiguous()
        Wv = W.view(RG, 4, K // 256, 4, 32, 4).permute(0, 2, 1, 3, 4, 5).contiguous()
        Wv = Wv.view(torch.uint8).reshape(RG, K // 256, 8192)
        sb = s.view(torch.uint8).view(RT, 2, 8, K // 256, 4, 4)  # rt, h, g, st, cc, q
        S = sb.permute(0, 3, 2, 5, 4, 1).contiguous()  # rt, st, g, q, cc, h
        Sv = S.view(RG, 4, K // 256, 32, 8).permute(0, 2, 1, 3, 4).reshape(RG, K // 256, 1024)
        units.append(torch.cat([Wv, Sv], dim=-1).contiguous())
    return torch.stack(units)


U5B, S5H = 8896, 352


def _repack5(units: torch.Tensor):
    """9216 B units [E, RG, KST, 9216] -> 8896 B units (the fused kernel's 5-bit scale layout, see
    U5B in CUDA_SRC) and, per expert, whether every scale fits 5 bits above its 16-row tile's
    minimum (lossless). Experts that don't fit get clamped offsets and must not be used."""
    E = units.shape[0]
    out = torch.empty((*units.shape[:-1], U5B), dtype=torch.uint8, device=units.device)
    ok = []
    for e in range(E):
        u = units[e].reshape(-1, UNIT_B)
        n = u.shape[0]
        sc = u[:, 8192:].reshape(n, 2, 2, 32, 4, 2).to(torch.int32)  # unit, half, tile, lane, cc, row g | g+8
        base = sc.amin(dim=(3, 4, 5))  # [n, 2, 2]
        off = sc - base[:, :, :, None, None, None]
        ok.append(bool((off <= 31).all()))
        off = off.clamp(0, 31).reshape(n, 2, 64, 4, 2)
        pair = off[..., 0] | (off[..., 1] << 16)  # [n, 2, 64, 4]
        A = pair[..., 0] | (pair[..., 1] << 5) | (pair[..., 2] << 10)
        p3 = torch.nn.functional.pad(pair[..., 3], (0, 2)).view(n, 2, 22, 3)
        C = p3[..., 0] | (p3[..., 1] << 5) | (p3[..., 2] << 10)
        ad = (0x77807780 + base.to(torch.int64) * 0x00100010) & 0xFFFFFFFF
        ad = torch.where(ad >= 2 ** 31, ad - 2 ** 32, ad).to(torch.int32)  # [n, 2, 2]
        sec = torch.cat([A, C, ad], dim=-1).contiguous()  # [n, 2, 88] words = 2 x 352 B
        o = out[e].view(n, U5B)
        o[:, :8192] = u[:, :8192]
        o[:, 8192:] = sec.view(torch.uint8).reshape(n, 2 * S5H)
    return out, ok


UNIT_B = 9216


def _build():
    return load_inline(
        name="mk_moe_w4a16_c071stk",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        functions=["init_all", "forward"],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def _all_normal(sf: torch.Tensor) -> bool:
    """True when every E4M3 scale has a nonzero exponent field and is not NaN, so the
    kernel's shift-and-add E4M3 -> BF16 conversion is exact."""
    b = sf.view(torch.uint8)
    e = (b >> 3) & 0xF
    return bool(((e != 0) & ((b & 0x7F) != 0x7F) & ((b & 0x80) == 0)).all())


def _prepare_parent(weights: Weights):
    mod = _build()
    info = mod.init_all()
    print(f"[mk] {info}", flush=True)
    w13q = _repack(weights["w13"], weights["w13_sf"], gate_up=True)
    w2q = _repack(weights["w2"], weights["w2_sf"], gate_up=False)
    w13sf, w2sf = w13q, w2q  # scales live inside the units
    fast = _all_normal(weights["w13_sf"]) and _all_normal(weights["w2_sf"])
    w13q5, ok13 = _repack5(w13q)
    w2q5, ok2 = _repack5(w2q)
    ok5 = [a and b for a, b in zip(ok13, ok2)]
    torch.cuda.synchronize()
    print(f"[mk] fast scales {fast}, 5-bit scale units lossless for {sum(ok5)}/{len(ok5)} experts", flush=True)
    return {
        "mod": mod, "fast": int(fast),
        "w13q": w13q, "w13sf": w13sf, "gs13": (weights["w13_gs"].float() * 128.0).contiguous(),
        "w2q": w2q, "w2sf": w2sf, "gs2": (weights["w2_gs"].float() * 128.0).contiguous(),
        "normw": weights["post_norm_w"].contiguous(),  # BF16 as given; kernels form 1 + w in FP32
        "w13q5": w13q5, "w2q5": w2q5, "ok5": ok5,
    }


HK2 = 1 << 22      # 005: half items with two K-stages per slot in the fused down queue's last wave
HK2_L1 = 1 << 23   # region of L = 1 grid (bits 23-24: L = grid x (1 + v) / 2; 0 = half a grid)
HKO = 1 << 25     # 006: the down queue ends with experts of <= 4 tokens (heavy ones met on the way move before them)
FIN2 = 1 << 29    # 012: finalize2_kernel (all of a thread's ss and y loads in one round trip after the PDL wait)
FIN3 = 1 << 30    # 012: finalize3_kernel (one ss load per slot per block, issued with the y loads)
FCLAIM = 1 << 26  # 013: static items claimed, orphans swept by producers waiting on their expert


# cfg index -> (NW 16-row tiles per item, RPW tiles per consumer warp, BT, NS, SU): 0 (4,1,8,4,1)
# 1 (8,2,16,2,1) 4 (8,1,16,4,1) 9 (4,1,8,4,2) 10 (8,2,16,2,2) 15 (4,1,8,2,4) 34 (8,2,32,2,1)
def _pick(bs: int):
    # local sweeps (005-019): BT 8 through bs 64; above, 2 row tiles per consumer warp (8,2,16,2,1)
    # halves the token-fragment shared-memory traffic per weight. 022 sweep: through bs 64 two
    # 4-unit stages (4,1,8,2,4) beat four 2-unit stages (4,1,8,4,2) at the same smem: fewer
    # barrier round trips and more independent work per stage.
    # 024: above one token, blocks take items from an atomic queue, heaviest (2 token groups) first,
    # so the cheap items fill the tail (f = 2); at bs 1 the static round-robin of 023, compiled
    # without the queue's smem item path (026: that path cost d1 ~3% on the judge, 023 vs 024/025).
    # 032: above bs 64, 32-token blocks with 2 row tiles per consumer warp (8,2,32,2,1): heavy experts
    # (T > 100 is common at bs 256) take half the passes over their weights. Over 10 judge-like
    # routings per bs (fresh heavy-tailed draws, not the fixed scored seeds) it beat (8,2,16,2,1) by
    # 3% at bs 128 and 9% at bs 256.
    # 034: above bs 64 the queue runs experts by descending token count with all token blocks of one
    # (expert, row block) adjacent (f & 4; multi-seed -0.8% at bs 128 and 256, slightly worse in decode).
    # 039: at bs 1 the down GEMM splits K in two when the half items fit in one wave (f & 8): with 2
    # local experts its 128 items leave half of the 264 blocks idle. The second half to finish a tile
    # adds the first's partial (033 summed the parts in a one-block finalize, which ate the gain).
    # 047: down items wait for their own expert's gate/up tiles (per-expert counters, f & 128), so they
    # fill gate/up's tail; only inside the fused bs 2-64 kernel (counters across two kernels would read
    # gate/up's output before the down kernel's griddepcontrol.wait).
    # 012: FIN2 (every thread loads every slot's ss, pair id and weight) is 0.6-1.4 us SLOWER than
    # finalize_kernel at bs 8-256 (sweep #1217, 3/3 pairs per shape): 64x the L2 requests per block
    # on a few hot lines. FIN3 keeps one load per slot per block and only reorders the y loads:
    # -0.27/-0.06/-0.03/-0.45/-0.36 us at bs 16/32/8/128/256 (sweep #1236, 3/3 pairs at 128 and 256).
    dyn = (2 | 128 | FIN3) if bs > 1 else (8 | FIN3)
    if bs <= 64:
        # 061: above bs 1, gate/up and down run as one persistent kernel (f & 16384)
        # 062: the fused producer takes its first item before the offsets load (f & 8192)
        # 067: each block's first gate/up item is static and its first weight stage goes out before
        # the route kernel's wait (f & 262144; one stage, f & 524288: two stages from every block at
        # once, a 19 MB burst, slowed bs >= 16 back to 062's time)
        # 005: the down queue's last half grid of items as 32-row half items, two K-stages per ring
        # slot (f & HK2; region size in grids = (1 + (f >> 23 & 3)) / 2). Sweep #814 (same module, us,
        # 068 mean of 3 / 0.5 / 1 / 1.5 / 2 grids): bs 8 68.2 / 66.8 / 67.5 / 67.5 / 68.0, bs 16 79.9 /
        # 78.7 / 79.8 / 80.0 / 80.4, bs 32 145.2 / 144.1 / 144.2 / 143.7 / 144.2. Half a grid gives every
        # block one half item in the last wave; more halves only add per-item cost.
        # 006: the half region goes to experts of <= 4 tokens (f & HKO), so it can be halved on any routing
        # 013: the static items are claimed and orphans swept (f & FCLAIM), so the grid need not be resident
        return 15, 15, 0, 0, dyn | ((16384 | 8192 | 262144 | 524288 | HK2 | HKO | FCLAIM) if bs > 1 else 0)
    # 037: L2 eviction hints in the queue producer (f & 64)
    # 007: the down queue's last wave of light items (experts with <= 16 tokens) as 64-row half items
    # (f & 8388608; f & 16777216 = every light expert's items)
    # 011: items of <= 16 tokens run two accumulator chains per (row tile, group) (f & 268435456)
    # 009: two kernels here, so no per-expert counters (no f & 128): down waits for all of gate/up
    # 027 (cu-moe-tail H05, cu-moe-prof 022 DQ): 007's half region covers half a grid (f & DQ), one
    # half item per block in the last wave, as 005 found for the fused kernel's down tail
    # cu-moe-prof-039: both queues take their items from the two ends of the sorted order, so heavy
    # (consumer-bound) and light (DRAM-bound) items share each wave; down keeps its half region last
    # (f & TWOE2) and gate/up its last half grid of items in sorted order (f & TWOE | TWOET | TWOEH).
    # Same-module sweeps, mean us of 4 palindromic rows per arm: down only, P63 -> TWOE2 (#3603) bs 128
    # 168.14 -> 167.58, bs 256 218.06 -> 215.20; then gate/up (#3612) 167.76 -> 166.02 and 214.46 ->
    # 211.94. Gate/up from both ends without the sorted tail (#3584): 168.49 and 219.31 vs P63's
    # 168.54 and 218.54, its tail then ends mid-list instead of on the lightest experts.
    # cu-moe-dequant-027 (f & XS): gate/up stores inter stage-major ([16][pairs][264] bf16), so the down
    # producer fetches a token block's K-stage with one bulk copy instead of one copy per token row; both
    # kernels run separate FAST == 7 builds, so the other configs' kernels compile as before
    return 34, 34, 0, 0, 2 | 4 | 64 | HALF1 | ACC2 | FIN3 | DQ | TWOE | TWOE2 | TWOET | TWOEH | XS


# 1 << 17 is also 023's hot bit, read only by the FIX 3 fused kernel (its flags are ff60, never TWOE*),
# so TWOET only means something in the verify queue above bs 64.
TWOE, TWOE2, TWOET, TWOEH = 1 << 27, 1 << 21, 1 << 17, 1 << 15


HALF1, HALFALL, ACC2 = 8388608, 16777216, 268435456
DQ = 1 << 16
XS = 1 << 32


def _run(data, state, c1, c2, g1, g2, fuse):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"]
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    ids = ids.contiguous()
    tw = data["topk_weights"].float().contiguous()
    w13q, w2q, fast = state["w13q"], state["w2q"], state["fast"]
    # cu-moe-mid-008: the fused bs 2-64 kernel (forward's `fused` condition) reads the 5-bit scale
    # units when every local expert's scales fit them; everything else keeps the 9216 B units
    lo, n = cfg["local_start"], cfg["local_count"]
    fused = (fast and x.shape[0] > 1 and fuse >= 0 and (fuse & 2) and (fuse & 128) and (fuse & 16384)
             and c1 == 15 and c2 == 15 and not (fuse & 4) and not (fuse & 64))
    if fused and all(state["ok5"][lo:lo + n]):
        w13q, w2q, fast = state["w13q5"], state["w2q5"], 2
    return state["mod"].forward(x, ids, tw, w13q, w13q, state["gs13"],
                                w2q, w2q, state["gs2"], state["normw"],
                                lo, n, c1, c2, g1, g2, fast, fuse)



def _parent_kernel(data: Inputs, state) -> torch.Tensor:
    c1, c2, g1, g2, fuse = _pick(data["config"]["bs"])
    return _run(data, state, c1, c2, g1, g2, fuse)


# Session24: immutable packed weights may be loaded before the down PDL wait.
# EP counts preloaded 256-K units per warp; all activation reads stay after wait.
# Based on 042 / b23fe7b5464e082f; parent CUDA/C++ remain byte-identical.
# Session23: direct-register BF16 activation fragments on the PF3 T1 path.
# XM0 stages the full activation row in shared; XM1 loads fragments from global
# as consumed; XM2 loads one complete activation stage before its first MMA.
# PF0 with U4 is the matched fully unrolled control for PF3 weight preloading.
# All arithmetic, K coverage, routing, precision, and parent fallback are unchanged.
SIMT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string>
namespace simt {
constexpr int K = 4096, UNIT = 9216;
__device__ __forceinline__ void trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ uint32_t mullo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{ .reg .b16 l,h; .reg .b32 t; mov.b32 {l,h}, %2; mov.b32 t,{l,l}; fma.rn.bf16x2 %0,%1,t,%3; }"
    : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u)); return d;
}
__device__ __forceinline__ uint32_t mulhi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{ .reg .b16 l,h; .reg .b32 t; mov.b32 {l,h}, %2; mov.b32 t,{h,h}; fma.rn.bf16x2 %0,%1,t,%3; }"
    : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u)); return d;
}
__device__ __forceinline__ void dq(uint32_t w, uint32_t s, uint32_t* a) {
  const uint32_t m=0x81c081c0u;
  a[0]=mullo(w&m,s);
  const uint32_t v=__funnelshift_l(w,w,10);
  a[1]=mulhi(v&m,s);
  a[2]=mullo((v<<3)&m,s);
  a[3]=mulhi(((w&0x001b001bu)*0x1084u)&m,s);
}
__device__ __forceinline__ float dot2(float c, uint32_t a, float x, float y) {
  c=fmaf(__uint_as_float(a<<16),x,c);
  return fmaf(__uint_as_float(a&0xffff0000u),y,c);
}
__device__ __forceinline__ void mma(float* c,const uint32_t* a,uint32_t b0,uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

struct WStage { uint2 sf; uint4 w[4]; };
__device__ __forceinline__ WStage load_stage(const uint8_t* unit, int rt, int lane) {
  WStage v;
  const uint8_t* sf=unit+8192+((rt%4)*32+lane)*8;
  asm volatile("ld.global.v2.u32 {%0,%1},[%2];" : "=r"(v.sf.x),"=r"(v.sf.y) : "l"(sf) : "memory");
#pragma unroll
  for(int cc=0;cc<4;++cc) {
    const uint8_t* wp=unit+(((rt%4)*4+cc)*32+lane)*16;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];"
      : "=r"(v.w[cc].x),"=r"(v.w[cc].y),"=r"(v.w[cc].z),"=r"(v.w[cc].w)
      : "l"(wp) : "memory");
  }
  return v;
}
// Prefetch each 128-byte packed-weight line once per warp. The hint retains no
// data in registers; ordinary loads after the PDL wait still provide every value.
__device__ __forceinline__ void prefetch_stage(const uint8_t* unit,int rt,int lane) {
  if((lane&15)==0) {
    const uint8_t* sf=unit+8192+((rt%4)*32+lane)*8;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(sf) : "memory");
  }
  if((lane&7)==0) {
#pragma unroll
    for(int cc=0;cc<4;++cc) {
      const uint8_t* wp=unit+(((rt%4)*4+cc)*32+lane)*16;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(wp) : "memory");
    }
  }
}
template<int XM=0>
__device__ __forceinline__ void consume_stage(const WStage& v, const __nv_bfloat16* sx,
                                             int st,int q,float (&tc)[4][4]) {
  uint2 bx[4][4];
  if constexpr(XM==2) {
#pragma unroll
    for(int cc=0;cc<4;++cc) {
#pragma unroll
      for(int j=0;j<4;++j) {
        const __nv_bfloat16* xp=sx+st*256+cc*64+q*16+j*4;
        asm volatile("ld.global.v2.u32 {%0,%1},[%2];"
          : "=r"(bx[cc][j].x),"=r"(bx[cc][j].y) : "l"(xp) : "memory");
      }
    }
  }
#pragma unroll
  for(int cc=0;cc<4;++cc) {
    uint32_t words[4]={v.w[cc].x,v.w[cc].y,v.w[cc].z,v.w[cc].w};
    uint32_t src=cc<2?v.sf.x:v.sf.y;
    uint32_t s=__byte_perm(src,0u,(cc&1)?0x4342:0x4140)*16u+0x77807780u;
#pragma unroll
    for(int j=0;j<4;++j) {
      uint32_t a[4];dq(words[j],s,a);
      int k=st*256+cc*64+q*16+j*4;
      uint2 b;
      if constexpr(XM==2) b=bx[cc][j];
      else b=*reinterpret_cast<const uint2*>(sx+k);
      mma(tc[j],a,b.x,b.y);
    }
  }
}

// A warp owns a 256-K stage collectively: each lane loads two BF16x4 vectors.
// Across 32 lanes this is exactly 256 values. Shuffles broadcast each fragment
// to the eight replicated tensor columns, with no change to its BF16 bits.
struct XStage { uint2 lo, hi; };
__device__ __forceinline__ XStage load_xstage(const __nv_bfloat16* x,int st,int lane) {
  int q=lane&3,g=lane>>2;
  const __nv_bfloat16* xp=x+st*256+(g>>2)*64+q*16+(g&3)*4;
  XStage b;
  asm volatile("ld.global.v2.u32 {%0,%1},[%2];" : "=r"(b.lo.x),"=r"(b.lo.y) : "l"(xp) : "memory");
  asm volatile("ld.global.v2.u32 {%0,%1},[%2];" : "=r"(b.hi.x),"=r"(b.hi.y) : "l"(xp+128) : "memory");
  return b;
}
__device__ __forceinline__ void consume_coop(const WStage& v,const XStage& b,int q,float (&tc)[4][4]) {
#pragma unroll
  for(int cc=0;cc<4;++cc) {
    uint32_t words[4]={v.w[cc].x,v.w[cc].y,v.w[cc].z,v.w[cc].w};
    uint32_t src=cc<2?v.sf.x:v.sf.y;
    uint32_t s=__byte_perm(src,0u,(cc&1)?0x4342:0x4140)*16u+0x77807780u;
    uint2 mine=cc<2?b.lo:b.hi;
#pragma unroll
    for(int j=0;j<4;++j) {
      uint32_t a[4];dq(words[j],s,a);
      int source=((cc&1)*4+j)*4+q;
      uint32_t b0=__shfl_sync(0xffffffffu,mine.x,source);
      uint32_t b1=__shfl_sync(0xffffffffu,mine.y,source);
      mma(tc[j],a,b0,b1);
    }
  }
}

struct Params {
  const uint8_t* w;
  const float* gs;
  const __nv_bfloat16* x;
  const int* ids;
  const __nv_bfloat16* nw;  // post_norm_w as given (BF16); 1 + w formed in FP32
  __nv_bfloat16* inter;
  float* y;
  float* ss;
  int* po;
  int e0, ne, topk;
};
// Each warp owns 16 rows (8 gate/up pairs) and a K slice. Four lanes reduce each row.
// NW/KS independent row tiles per CTA. Unit order and dequant match 068 exactly.
template<int MODE, int NW, int KS, int UNROLL, bool TC=false, int PF=0, int XM=0, int EP=0>
__global__ __launch_bounds__(NW*32) void gemv(Params p) {
  constexpr int TILES=NW/KS;
  __shared__ __nv_bfloat16 sx[XM==0?K:1];
  __shared__ float part[TILES][KS][16];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  int slot=blockIdx.y, e=p.ids[slot], local=e-p.e0;
  if constexpr(MODE==1) {
    if(blockIdx.x==0 && tid==0) { p.po[slot]=(local>=0 && local<p.ne)?slot:-1; p.ss[slot]=0.f; }
  }
  trigger();
  if constexpr(MODE==2 && EP==0) wait();
  if(local<0 || local>=p.ne) {
    if constexpr(MODE==2 && EP!=0) wait();
    return;
  }
  const int tile=warp/KS, shard=warp%KS;
  const int rt=blockIdx.x*TILES+tile;
  constexpr int RG=MODE==1?128:64;
  const uint8_t* wbase=p.w+((size_t)e*RG+rt/4)*16*UNIT;
  const __nv_bfloat16* x=p.x+(MODE==1?0:slot*K);
  static_assert(EP>=-16/KS && EP<=16/KS && (EP==0 || (MODE==2 && PF==3)));
  WStage early[EP>0?16/KS:1];
  if constexpr(EP!=0) {
    if constexpr(EP>0) {
#pragma unroll
      for(int i=0;i<EP;++i) early[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
    } else {
#pragma unroll
      for(int i=0;i<-EP;++i) prefetch_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
    }
    wait();
  }
  if constexpr(XM==0) {
    for(int i=tid*8;i<K;i+=NW*32*8)
      *reinterpret_cast<uint4*>(sx+i)=*reinterpret_cast<const uint4*>(x+i);
    __syncthreads();
  }
  const __nv_bfloat16* ax=XM==0?sx:x;
  float c0[4]={0,0,0,0}, c1[4]={0,0,0,0};
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
  if constexpr(PF==0) {
#pragma unroll UNROLL
  for(int st=shard;st<16;st+=KS) {
    const uint8_t* unit=wbase+st*UNIT;
    const uint2 sf=*reinterpret_cast<const uint2*>(unit+8192+((rt%4)*32+lane)*8);
#pragma unroll
    for(int cc=0;cc<4;++cc) {
      const uint4 w=*reinterpret_cast<const uint4*>(unit+(((rt%4)*4+cc)*32+lane)*16);
      uint32_t words[4]={w.x,w.y,w.z,w.w};
      uint32_t src=cc<2?sf.x:sf.y;
      uint32_t s=__byte_perm(src,0u,(cc&1)?0x4342:0x4140)*16u+0x77807780u;
#pragma unroll
      for(int j=0;j<4;++j) {
        uint32_t a[4]; dq(words[j],s,a);
        int k=st*256+cc*64+q*16+j*4;
        if constexpr(TC) {
          uint2 b=*reinterpret_cast<const uint2*>(sx+k);
          mma(tc[j],a,b.x,b.y);
        } else {
        float2 x01=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sx+k));
        float2 x23=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sx+k+2));
        c0[j]=dot2(c0[j],a[0],x01.x,x01.y);
        c0[j]=dot2(c0[j],a[2],x23.x,x23.y);
        c1[j]=dot2(c1[j],a[1],x01.x,x01.y);
        c1[j]=dot2(c1[j],a[3],x23.x,x23.y);
        }
      }
    }
  }
  } else if constexpr(PF==1) {
#pragma unroll 1
    for(int st=shard;st<16;st+=KS) {
      WStage a=load_stage(wbase+st*UNIT,rt,lane);
      consume_stage<XM>(a,ax,st,q,tc);
    }
  } else if constexpr(PF==2) {
    WStage a=load_stage(wbase+shard*UNIT,rt,lane);
#pragma unroll 1
    for(int st=shard;st<16;st+=2*KS) {
      WStage b=load_stage(wbase+(st+KS)*UNIT,rt,lane);
      consume_stage<XM>(a,ax,st,q,tc);
      if(st+2*KS<16) a=load_stage(wbase+(st+2*KS)*UNIT,rt,lane);
      consume_stage<XM>(b,ax,st+KS,q,tc);
    }
  } else if constexpr(XM>=3) {
    XStage xs[16/KS];
    if constexpr(XM==3) {
#pragma unroll
      for(int i=0;i<16/KS;++i) xs[i]=load_xstage(x,shard+i*KS,lane);
    }
    WStage stages[16/KS];
#pragma unroll
    for(int i=0;i<16/KS;++i) {
      if constexpr(EP>0) { if(i<EP) stages[i]=early[i]; else stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane); }
      else stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
    }
    if constexpr(XM==4) {
#pragma unroll
      for(int i=0;i<16/KS;++i) xs[i]=load_xstage(x,shard+i*KS,lane);
    }
#pragma unroll
    for(int i=0;i<16/KS;++i) {
      if constexpr(XM==5) xs[i]=load_xstage(x,shard+i*KS,lane);
      consume_coop(stages[i],xs[i],q,tc);
    }
  } else {
    WStage stages[16/KS];
#pragma unroll
    for(int i=0;i<16/KS;++i) {
      if constexpr(EP>0) { if(i<EP) stages[i]=early[i]; else stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane); }
      else stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
    }
#pragma unroll
    for(int i=0;i<16/KS;++i) consume_stage<XM>(stages[i],ax,shard+i*KS,q,tc);
  }
  float v0=0,v1=0;
  if constexpr(TC) {
#pragma unroll
    for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  } else {
    v0=(c0[0]+c0[1])+(c0[2]+c0[3]); v1=(c1[0]+c1[1])+(c1[2]+c1[3]);
  v0+=__shfl_xor_sync(0xffffffffu,v0,1); v1+=__shfl_xor_sync(0xffffffffu,v1,1);
  v0+=__shfl_xor_sync(0xffffffffu,v0,2); v1+=__shfl_xor_sync(0xffffffffu,v1,2);
  }
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if constexpr(MODE==1) {
    if(tid<TILES*8) {
      int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
      for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
      float scale=p.gs[e]; gate*=scale;up*=scale;
      p.inter[slot*K+(blockIdx.x*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
    }
  } else {
    float sum=0;
    if(tid<TILES*16) {
      int ti=tid/16,r=tid%16,n=(blockIdx.x*TILES+ti)*16+r; float v=0;
#pragma unroll
      for(int s=0;s<KS;++s) v+=part[ti][s][r];
      v*=p.gs[e]*(1.f+__bfloat162float(p.nw[n]));p.y[slot*K+n]=v;sum=v*v;
    }
#pragma unroll
    for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(lane==0 && warp*32<TILES*16) atomicAdd(p.ss+slot,sum);
  }
}
// cu-moe-prof-007: the gate/up GEMV of cfg 5315 (8 warps, 2 row tiles, 4 K shards of 4 stages,
// cooperative x) with D of a warp's 4 weight stages in registers at a time (stage i + D is loaded once
// stage i is consumed) and MINB blocks per SM in the launch bounds. Same units, dequant, mma order and
// epilogue as 5315.
template<int D,int MINB>
__global__ __launch_bounds__(256,MINB) void gemv4(Params p) {
  constexpr int KS=4, TILES=2, NST=4;
  __shared__ float part[TILES][KS][16];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const int slot=blockIdx.y, rb=blockIdx.x;
  int e=p.ids[slot], local=e-p.e0;
  if(rb==0 && tid==0) { p.po[slot]=(local>=0 && local<p.ne)?slot:-1; p.ss[slot]=0.f; }
  trigger();
  if(local<0 || local>=p.ne) return;
  const int tile=warp/KS, shard=warp%KS;
  const int rt=rb*TILES+tile;
  const uint8_t* wbase=p.w+((size_t)e*128+rt/4)*16*UNIT;
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
  WStage stg[D];
#pragma unroll
  for(int i=0;i<D;++i) stg[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
#pragma unroll
  for(int i=0;i<NST;++i) {
    XStage xs=load_xstage(p.x,shard+i*KS,lane);
    consume_coop(stg[i%D],xs,q,tc);
    if(i+D<NST) stg[i%D]=load_stage(wbase+(shard+(i+D)*KS)*UNIT,rt,lane);
  }
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if(tid<TILES*8) {
    int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
    for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
    float scale=p.gs[e]; gate*=scale;up*=scale;
    p.inter[slot*K+(rb*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
  }
}
// 008: the down GEMV of cfg 50315 (8 warps, 2 row tiles, 4 K shards of 4 stages, one unit per shard
// L2-prefetched before the PDL wait, x staged in shared memory after it, all 4 stages in registers)
// with launch bounds (256, MINB). Same units, dequant, mma order and epilogue as 50315.
// A non-local CTA exits without griddepcontrol.wait, so it does not hold an SM slot until gate/up
// completes; CTA (0, 0) always waits, so the grid (and finish, which waits on it) still completes
// after gate/up even with no local slot.
template<int MINB>
__global__ __launch_bounds__(256,MINB) void gemv4d(Params p) {
  constexpr int KS=4, TILES=2, NST=4;
  __shared__ __nv_bfloat16 sx[K];
  __shared__ float part[TILES][KS][16];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const int slot=blockIdx.y, rb=blockIdx.x;
  int e=p.ids[slot], local=e-p.e0;
  trigger();
  if(local<0 || local>=p.ne) {
    if(blockIdx.x==0 && blockIdx.y==0) wait();
    return;
  }
  const int tile=warp/KS, shard=warp%KS;
  const int rt=rb*TILES+tile;
  const uint8_t* wbase=p.w+((size_t)e*64+rt/4)*16*UNIT;
  prefetch_stage(wbase+shard*UNIT,rt,lane);
  wait();
  const __nv_bfloat16* x=p.x+slot*K;
  for(int i=tid*8;i<K;i+=256*8)
    *reinterpret_cast<uint4*>(sx+i)=*reinterpret_cast<const uint4*>(x+i);
  __syncthreads();
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
  WStage stages[NST];
#pragma unroll
  for(int i=0;i<NST;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
#pragma unroll
  for(int i=0;i<NST;++i) consume_stage<0>(stages[i],sx,shard+i*KS,q,tc);
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  float sum=0;
  if(tid<TILES*16) {
    int ti=tid/16,r=tid%16,n=(rb*TILES+ti)*16+r; float v=0;
#pragma unroll
    for(int s=0;s<KS;++s) v+=part[ti][s][r];
    v*=p.gs[e]*(1.f+__bfloat162float(p.nw[n]));p.y[slot*K+n]=v;sum=v*v;
  }
#pragma unroll
  for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
  if(lane==0 && warp*32<TILES*16) atomicAdd(p.ss+slot,sum);
}
// cu-moe-prof-012: gemv4 with each stage's x loaded one stage ahead, so a stage's x round trip
// overlaps the previous stage's consume; 4 more live registers, no fence.
template<int D,int MINB>
__global__ __launch_bounds__(256,MINB) void gemv4n(Params p) {
  constexpr int KS=4, TILES=2, NST=4;
  __shared__ float part[TILES][KS][16];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const int slot=blockIdx.y, rb=blockIdx.x;
  int e=p.ids[slot], local=e-p.e0;
  if(rb==0 && tid==0) { p.po[slot]=(local>=0 && local<p.ne)?slot:-1; p.ss[slot]=0.f; }
  trigger();
  if(local<0 || local>=p.ne) return;
  const int tile=warp/KS, shard=warp%KS;
  const int rt=rb*TILES+tile;
  const uint8_t* wbase=p.w+((size_t)e*128+rt/4)*16*UNIT;
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
  WStage stg[D];
#pragma unroll
  for(int i=0;i<D;++i) stg[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
  XStage xs=load_xstage(p.x,shard,lane);
#pragma unroll
  for(int i=0;i<NST;++i) {
    XStage xn=xs;
    if(i+1<NST) xn=load_xstage(p.x,shard+(i+1)*KS,lane);
    consume_coop(stg[i%D],xs,q,tc);
    if(i+D<NST) stg[i%D]=load_stage(wbase+(shard+(i+D)*KS)*UNIT,rt,lane);
    xs=xn;
  }
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if(tid<TILES*8) {
    int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
    for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
    float scale=p.gs[e]; gate*=scale;up*=scale;
    p.inter[slot*K+(rb*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
  }
}
// 013: gemv4d with stage 0's weight registers requested right after the PDL wait, before the shared
// x copy and its barrier (stages 1-3 after it, as in gemv4d), so the first DRAM request does not wait
// for the x round trip. Same units, dequant, mma order and epilogue as gemv4d.
template<int MINB>
__global__ __launch_bounds__(256,MINB) void gemv4j(Params p) {
  constexpr int KS=4, TILES=2, NST=4;
  __shared__ __nv_bfloat16 sx[K];
  __shared__ float part[TILES][KS][16];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const int slot=blockIdx.y, rb=blockIdx.x;
  int e=p.ids[slot], local=e-p.e0;
  trigger();
  if(local<0 || local>=p.ne) {
    if(blockIdx.x==0 && blockIdx.y==0) wait();
    return;
  }
  const int tile=warp/KS, shard=warp%KS;
  const int rt=rb*TILES+tile;
  const uint8_t* wbase=p.w+((size_t)e*64+rt/4)*16*UNIT;
  prefetch_stage(wbase+shard*UNIT,rt,lane);
  wait();
  WStage stages[NST];
  stages[0]=load_stage(wbase+shard*UNIT,rt,lane);
  const __nv_bfloat16* x=p.x+slot*K;
  for(int i=tid*8;i<K;i+=256*8)
    *reinterpret_cast<uint4*>(sx+i)=*reinterpret_cast<const uint4*>(x+i);
  __syncthreads();
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
#pragma unroll
  for(int i=1;i<NST;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
#pragma unroll
  for(int i=0;i<NST;++i) consume_stage<0>(stages[i],sx,shard+i*KS,q,tc);
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  float sum=0;
  if(tid<TILES*16) {
    int ti=tid/16,r=tid%16,n=(rb*TILES+ti)*16+r; float v=0;
#pragma unroll
    for(int s=0;s<KS;++s) v+=part[ti][s][r];
    v*=p.gs[e]*(1.f+__bfloat162float(p.nw[n]));p.y[slot*K+n]=v;sum=v*v;
  }
#pragma unroll
  for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
  if(lane==0 && warp*32<TILES*16) atomicAdd(p.ss+slot,sum);
}
// 017: gemv4j with x (inter) brought to shared memory by one TMA bulk copy on an mbarrier instead of a
// register copy and __syncthreads. The mbarrier is initialized before the PDL wait; after it (x is
// gate/up's output) one thread arms it and issues the copy, NPRE weight stages are requested, every
// warp waits on the barrier's first phase, then the other stages. At the 80-register cap NPRE 1 is
// spill-free; holding 3 or 4 stages across the wait spills. Same units, dequant, mma order and
// epilogue as gemv4j.
template<int MINB,int NPRE>
__global__ __launch_bounds__(256,MINB) void gemv4t(Params p) {
  constexpr int KS=4, TILES=2, NST=4;
  __shared__ __align__(128) __nv_bfloat16 sx[K];
  __shared__ float part[TILES][KS][16];
  __shared__ __align__(8) unsigned long long xbar;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const int slot=blockIdx.y, rb=blockIdx.x;
  int e=p.ids[slot], local=e-p.e0;
  trigger();
  if(local<0 || local>=p.ne) {
    if(blockIdx.x==0 && blockIdx.y==0) wait();
    return;
  }
  const int tile=warp/KS, shard=warp%KS;
  const int rt=rb*TILES+tile;
  const uint8_t* wbase=p.w+((size_t)e*64+rt/4)*16*UNIT;
  const uint32_t bar=(uint32_t)__cvta_generic_to_shared(&xbar);
  if(tid==0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  prefetch_stage(wbase+shard*UNIT,rt,lane);
  __syncthreads();
  wait();
  if(tid==0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(K*2) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :: "r"((uint32_t)__cvta_generic_to_shared(sx)), "l"(p.x+(size_t)slot*K), "r"(K*2), "r"(bar) : "memory");
  }
  WStage stages[NST];
#pragma unroll
  for(int i=0;i<NPRE;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
  uint32_t xok=0;
  do {
    asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], 0; selp.u32 %0,1,0,P; }"
      : "=r"(xok) : "r"(bar) : "memory");
  } while(!xok);
#pragma unroll
  for(int i=NPRE;i<NST;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
#pragma unroll
  for(int i=0;i<NST;++i) consume_stage<0>(stages[i],sx,shard+i*KS,q,tc);
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  float sum=0;
  if(tid<TILES*16) {
    int ti=tid/16,r=tid%16,n=(rb*TILES+ti)*16+r; float v=0;
#pragma unroll
    for(int s=0;s<KS;++s) v+=part[ti][s][r];
    v*=p.gs[e]*(1.f+__bfloat162float(p.nw[n]));p.y[slot*K+n]=v;sum=v*v;
  }
#pragma unroll
  for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
  if(lane==0 && warp*32<TILES*16) atomicAdd(p.ss+slot,sum);
}
// Existing four-way finalizer, copied here to keep the parent CUDA module immutable.
__global__ void finish(const float* y,const float* ss,const int* po,const float* tw,
                       __nv_bfloat16* out,int topk) {
  __shared__ float coef[16];__shared__ int pairs[16];
  int tid=threadIdx.x,c4=blockIdx.x*256+tid;
  wait();
  if(tid<topk) {int pi=po[tid];pairs[tid]=pi;coef[tid]=pi>=0?tw[tid]*rsqrtf(ss[pi]/K+1e-8f):0;}
  __syncthreads();
  float4 acc=make_float4(0,0,0,0);
  for(int s=0;s<topk;++s) {
    int pi=pairs[s];float4 v=pi>=0?__ldcs(reinterpret_cast<const float4*>(y+pi*K)+c4):make_float4(0,0,0,0);
    float c=coef[s]; acc.x+=c*v.x;acc.y+=c*v.y;acc.z+=c*v.z;acc.w+=c*v.w;
  }
  __nv_bfloat162 a=__floats2bfloat162_rn(acc.x,acc.y),b=__floats2bfloat162_rn(acc.z,acc.w);
  uint2 v={*reinterpret_cast<uint32_t*>(&a),*reinterpret_cast<uint32_t*>(&b)};
  reinterpret_cast<uint2*>(out)[c4]=v;
}
// 012: finish reads po (gate/up's output) after its wait, then ss[po], a barrier, then y: three or
// four L2 round trips after the down grid. Here each slot's local flag and weight come from topk_ids
// and topk_weights (inputs) before the wait, and every thread issues its ss and y loads together
// after it, so the output costs one round trip. Same coefficients and summation order as finish.
template<int MK>
__global__ void finish2(const float* y,const float* ss,const int* ids,const float* tw,
                        __nv_bfloat16* out,int topk,int e0,int ne) {
  const int c4=blockIdx.x*256+threadIdx.x;
  unsigned lm=0u;float w[MK];
#pragma unroll
  for(int s=0;s<MK;++s) {
    w[s]=0.f;
    if(s<topk) {const int l=__ldg(ids+s)-e0;if(l>=0 && l<ne) {lm|=1u<<s;w[s]=__ldg(tw+s);}}
  }
  wait();
  float q[MK];float4 v[MK];
#pragma unroll
  for(int s=0;s<MK;++s) {
    q[s]=0.f;v[s]=make_float4(0,0,0,0);
    if((lm>>s)&1u) {q[s]=__ldcg(ss+s);v[s]=__ldcs(reinterpret_cast<const float4*>(y+(size_t)s*K)+c4);}
  }
  float4 acc=make_float4(0,0,0,0);
#pragma unroll
  for(int s=0;s<MK;++s) {
    const float c=((lm>>s)&1u)?w[s]*rsqrtf(q[s]/K+1e-8f):0.f;
    acc.x+=c*v[s].x;acc.y+=c*v[s].y;acc.z+=c*v[s].z;acc.w+=c*v[s].w;
  }
  __nv_bfloat162 a=__floats2bfloat162_rn(acc.x,acc.y),b=__floats2bfloat162_rn(acc.z,acc.w);
  uint2 o={*reinterpret_cast<uint32_t*>(&a),*reinterpret_cast<uint32_t*>(&b)};
  reinterpret_cast<uint2*>(out)[c4]=o;
}
template<typename... KArgs,typename... Args>
void launch(void(*fn)(KArgs...),dim3 grid,int block,cudaStream_t st,bool pdl,Args... args) {
  cudaLaunchConfig_t c={};c.gridDim=grid;c.blockDim=dim3(block);c.stream=st;
  cudaLaunchAttribute a[1];a[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed=1;c.attrs=a;c.numAttrs=pdl?1:0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c,fn,static_cast<KArgs>(args)...));
}
// gate/up (MODE 1) never calls griddepcontrol.wait, so it is an ordinary launch: it starts only after
// the stream's earlier work (which wrote x and topk_ids) has finished
template<int MODE,int NW,int KS,int U,bool TC=false,int PF=0,int XM=0,int EP=0> void run(Params p,cudaStream_t st) {
  launch(gemv<MODE,NW,KS,U,TC,PF,XM,EP>,dim3((MODE==1?512:256)/(NW/KS),p.topk),NW*32,st,MODE==2,p);
}
template<int MODE> void dispatch(Params p,cudaStream_t st,int cfg) {
  if constexpr(MODE==2) {
    switch(cfg) {
      case 50315:run<MODE,8,4,1,true,3,0,-1>(p,st);return;
      case 60315:run<MODE,8,4,1,true,3,0,-2>(p,st);return;
      case 80315:run<MODE,8,4,1,true,3,0,-4>(p,st);return;
      case 10315:run<MODE,8,4,1,true,3,0,1>(p,st);return;
      case 20315:run<MODE,8,4,1,true,3,0,2>(p,st);return;
      case 40315:run<MODE,8,4,1,true,3,0,4>(p,st);return;
      case 40312:run<MODE,4,4,1,true,3,0,4>(p,st);return;
      case 20316:run<MODE,8,8,1,true,3,0,2>(p,st);return;
      case 45315:run<MODE,8,4,1,true,3,5,4>(p,st);return;
      case 8013:launch(gemv4d<3>,dim3(128,p.topk),256,st,true,p);return;
      case 8413:launch(gemv4j<3>,dim3(128,p.topk),256,st,true,p);return;
      case 8601:launch(gemv4t<3,1>,dim3(128,p.topk),256,st,true,p);return;
    }
  } else {
    switch(cfg) {
      case 7043:launch(gemv4<4,3>,dim3(256,p.topk),256,st,false,p);return;
      case 7443:launch(gemv4n<4,3>,dim3(256,p.topk),256,st,false,p);return;
    }
  }
  switch(cfg) {
    case 15:run<MODE,8,4,1,true,0,0>(p,st);break;
    case 415:run<MODE,8,4,4,true,0,0>(p,st);break;
    case 312:run<MODE,4,4,1,true,3,0>(p,st);break;
    case 315:run<MODE,8,4,1,true,3,0>(p,st);break;
    case 316:run<MODE,8,8,1,true,3,0>(p,st);break;
    case 1312:run<MODE,4,4,1,true,3,1>(p,st);break;
    case 1315:run<MODE,8,4,1,true,3,1>(p,st);break;
    case 1316:run<MODE,8,8,1,true,3,1>(p,st);break;
    case 2312:run<MODE,4,4,1,true,3,2>(p,st);break;
    case 2315:run<MODE,8,4,1,true,3,2>(p,st);break;
    case 2316:run<MODE,8,8,1,true,3,2>(p,st);break;
    case 3312:run<MODE,4,4,1,true,3,3>(p,st);break;
    case 3315:run<MODE,8,4,1,true,3,3>(p,st);break;
    case 3316:run<MODE,8,8,1,true,3,3>(p,st);break;
    case 4312:run<MODE,4,4,1,true,3,4>(p,st);break;
    case 4315:run<MODE,8,4,1,true,3,4>(p,st);break;
    case 4316:run<MODE,8,8,1,true,3,4>(p,st);break;
    case 5315:run<MODE,8,4,1,true,3,5>(p,st);break;
    default:TORCH_CHECK(false,"bad direct pipeline cfg");
  }
}
template<int MODE,int NW,int KS,int U,bool TC=false,int PF=0,int XM=0,int EP=0> std::string info() {
  cudaFuncAttributes a;C10_CUDA_CHECK(cudaFuncGetAttributes(&a,gemv<MODE,NW,KS,U,TC,PF,XM,EP>));int occ=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,gemv<MODE,NW,KS,U,TC,PF,XM,EP>,NW*32,0));
  char b[200];snprintf(b,sizeof(b),"direct ep%d xm%d pf%d tc%d mode%d nw%d ks%d u%d regs%d local%zu smem%zu occ%d\n",EP,XM,PF,(int)TC,MODE,NW,KS,U,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,occ);return b;
}
template<typename F> std::string info_fn(const char* name,F fn) {
  cudaFuncAttributes a;C10_CUDA_CHECK(cudaFuncGetAttributes(&a,fn));int occ=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,256,0));
  char b[200];snprintf(b,sizeof(b),"%s regs%d local%zu smem%zu occ%d\n",name,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,occ);return b;
}
}
std::string simt_info(){return simt::info<1,8,4,1,true,3,0>()+simt::info<1,8,4,1,true,3,5>()+
  simt::info<2,8,4,1,true,3,0>()+simt::info<2,8,4,1,true,3,0,1>()+simt::info<2,8,4,1,true,3,0,2>()+
  simt::info<2,8,4,1,true,3,0,4>()+simt::info<2,4,4,1,true,3,0,4>()+
  simt::info<2,8,8,1,true,3,0,2>()+simt::info<2,8,4,1,true,3,5,4>()+simt::info<2,8,4,1,true,3,0,-1>()+simt::info<2,8,4,1,true,3,0,-2>()+simt::info<2,8,4,1,true,3,0,-4>()+
  simt::info_fn("gemv4 7043",simt::gemv4<4,3>)+simt::info_fn("gemv4d 8013",simt::gemv4d<3>)+
  simt::info_fn("gemv4j 8413",simt::gemv4j<3>)+simt::info_fn("gemv4n 7443",simt::gemv4n<4,3>)+
  simt::info_fn("gemv4t 8601",simt::gemv4t<3,1>);}
torch::Tensor simt_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,
  torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor nw,
  int64_t e0,int64_t ne,int64_t c1,int64_t c2,int64_t fin) {
  int topk=ids.size(1);TORCH_CHECK(x.size(0)==1 && topk<=16,"SIMT T1 domain");
  TORCH_CHECK(nw.scalar_type()==torch::kBFloat16 && nw.is_contiguous(),"post_norm_w must be contiguous BF16");
  auto inter=torch::empty({topk,4096},x.options());auto y=torch::empty({topk,4096},x.options().dtype(torch::kFloat32));
  auto ss=torch::empty({topk},x.options().dtype(torch::kFloat32));auto po=torch::empty({topk},ids.options());
  auto out=torch::empty_like(x);auto st=at::cuda::getCurrentCUDAStream();
  simt::Params p={w13.data_ptr<uint8_t>(),gs13.data_ptr<float>(),reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
    ids.data_ptr<int>(),reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),y.data_ptr<float>(),ss.data_ptr<float>(),po.data_ptr<int>(),(int)e0,(int)ne,topk};
  simt::dispatch<1>(p,st,c1);
  p.w=w2.data_ptr<uint8_t>();p.gs=gs2.data_ptr<float>();p.x=reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  simt::dispatch<2>(p,st,c2);
  if(fin==1 && topk<=8) simt::launch(simt::finish2<8>,4,256,st,true,(const float*)y.data_ptr<float>(),(const float*)ss.data_ptr<float>(),(const int*)ids.data_ptr<int>(),(const float*)tw.data_ptr<float>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),topk,(int)e0,(int)ne);
  else if(fin==1) simt::launch(simt::finish2<16>,4,256,st,true,(const float*)y.data_ptr<float>(),(const float*)ss.data_ptr<float>(),(const int*)ids.data_ptr<int>(),(const float*)tw.data_ptr<float>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),topk,(int)e0,(int)ne);
  else simt::launch(simt::finish,4,256,st,true,(const float*)y.data_ptr<float>(),(const float*)ss.data_ptr<float>(),(const int*)po.data_ptr<int>(),(const float*)tw.data_ptr<float>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),topk);
  return out;
}
"""
SIMT_CPP = r"""
#include <torch/extension.h>
std::string simt_info();
torch::Tensor simt_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,
  torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor nw,
  int64_t e0,int64_t ne,int64_t c1,int64_t c2,int64_t fin);
"""

def prepare(weights):
    state = _prepare_parent(weights)
    state['simt'] = load_inline(name='mk_moe_simt_t037bfix', cpp_sources=SIMT_CPP,
        cuda_sources=SIMT_SRC, functions=['simt_info', 'simt_forward'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
    print(state['simt'].simt_info(), flush=True)
    return state


def _simt(data, state, c1, c2, fin=1):
    cfg = data['config']
    if data['hidden_states'].shape[0] != 1 or not state['fast']:
        return _parent_kernel(data, state)
    return state['simt'].simt_forward(data['hidden_states'].contiguous(),
        data['topk_ids'].to(torch.int32).contiguous(), data['topk_weights'].float().contiguous(),
        state['w13q'], state['gs13'], state['w2q'], state['gs2'], state['normw'],
        cfg['local_start'], cfg['local_count'], c1, c2, fin)


# Selected from #583: cooperative GU5315 plus one-unit L2 hint before down wait.
# Ordinary packed-weight loads and all activation reads remain after that wait.
# cu-moe-tail-007: above bs 1 the parent path is 068 + cu-moe-tail-006 (bs 2-64: the fused down
# queue's last half grid as 32-row half items, light-last order) + cc-moe-007/011 (bs > 64: the
# verify down queue's light last wave as 64-row half items, two mma chains for <= 16-token items).
# cu-moe-tail-009 = 007 without timing code in prepare() and without reads of another kernel's output
# before griddepcontrol.wait: above bs 64 the down kernel waits for all of gate/up (no per-expert
# counters across kernels), and the T1 direct path's first kernel is an ordinary launch.
# cu-moe-tail-012: both finalizers issue all their loads in one round trip after the PDL wait
# (T1 finish2, fin = 1; finalize3_kernel above bs 1, f & FIN3; finalize2_kernel, f & FIN2, lost).
# cu-moe-tail-013: cu-moe-tail-004's claim fallback (deferred owner claim, sweeps only by producers
# waiting on an expert) in the fused bs 2-64 kernel, so its grid need not be co-resident.
# cu-moe-tail-014: post_norm_w is kept as the BF16 tensor it arrives as (P36's review: prepare() stored
# 1 + w as FP32); both down epilogues (mk and the direct path) form 1 + w in FP32 from it.
# cu-moe-prof-007: T1 gate/up on gemv4<4,3> (cfg 7043, 5315's pipeline with launch bounds 256 x 3).
# cu-moe-prof-008/009: T1 down on gemv4d<3> (cfg 8013, 50315's pipeline with launch bounds 256 x 3),
# whose non-local CTAs exit without the PDL wait instead of holding an SM slot until gate/up ends.
# cu-moe-mid-012: cu-moe-mid-008's 5-bit scale units (8896 B) in the fused bs 2-64 kernel on top of this.
# cu-moe-mid-016: the fused kernel's launch bounds ask for 2 blocks per SM (its smem occupancy), not 4.
# cu-moe-prof-013: T1 down on gemv4j<3> (cfg 8413): stage 0's weights are requested right after the
# PDL wait, before the shared x copy and barrier.
# cu-moe-prof-014: and T1 gate/up on gemv4n<4,3> (cfg 7443, cu-moe-prof-012): each stage's x is
# loaded one stage ahead.
# cu-moe-prof-017: T1 down on gemv4t<3,1> (cfg 8601): x (inter) by one TMA bulk copy on an mbarrier
# instead of the register copy and __syncthreads; stage 0 before the x wait, stages 1-3 after it.
# cx-moe-098 (QDEC 1): the fused producer finds an item's expert with one lane per expert and a
# ballot instead of decode_any's serial search over the queue prefixes.
# cu-moe-mid-039 (024/025 on P63): above bs 8 the fused kernel runs a FIX 3 instance (FIX 2's constant
# flags + HOT16, FAST 3) in which every item of an expert with more than 8 tokens is a 128-row x 16-token
# item: one dequant per weight word for both 8-token mma groups, 36 KB ring slots as before. The hot
# consumer body is force-inlined after the light consumer loop in program order, and the item geometry
# uses shifts only; bs <= 8 keeps P63's FIX 2 instance.
# cu-moe-dequant-016b: the 8-op code-bit layout (r1 = rotl 10, r2 = rotl 13, r3 by one IMAD spread).
# cu-moe-prof-024: the BT-32 kernels compile only the two-chain (ACC2) stage bodies their pick runs.
# cu-moe-tail-027 / cu-moe-prof-022 (DQ only): the verify down half region covers half a grid.
# cu-moe-dequant-019: the fused bs 2-64 kernel keeps 016b's 7 + 1 extraction split (dequant_s2_r13).
# cx-moe-142: FIX2, the fused kernel's flags as compile-time constants (appended below).
# cu-moe-tail-045: the verify down kernel's half-item stage bodies come after its whole-item bodies
# in program order (code ahead of a hot loop costs time, cu-moe-mid [1381]); outputs bit-identical.
def kernel_fn(data, state):
    return _simt(data, state, 7443, 8601, 1)


# cx-moe 142's guarded FIX2 scheduling (cx-moe 138): above one token and up to 64, the fused kernel runs
# from a second build of CUDA_SRC whose fuse / sorted / l2h / clm flags are compile-time constants, used
# only when the runtime flags equal them; every other case runs the module above.
_BASE_PREPARE = prepare
_BASE_KERNEL = kernel_fn


def _flags_source():
    src = CUDA_SRC.replace('namespace mk {', 'namespace stack60 {').replace('mk::', 'stack60::')
    src = src.replace('init_all', 'flags_info').replace('torch::Tensor forward(', 'torch::Tensor flags_forward(')
    decl = 'template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN>'
    assert src.count(decl) == 3
    src = src.replace(decl, decl[:-1] + ', int FIX = 0>', 2)
    src = src.replace(decl + ' int Launcher<MODE, NW, RPW, BT, NS, SU, FAST, DYN>::occ',
        decl[:-1] + ', int FIX> int Launcher<MODE, NW, RPW, BT, NS, SU, FAST, DYN, FIX>::occ')
    src = src.replace('gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN>',
        'gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN, FIX>')
    a = src.index('__global__ void __launch_bounds__')
    b = src.index('\n// grid (M, NOUT / 1024)', a)
    body = src[a:b]
    assert body.count('p.fuse_final') > 10
    body = body.replace('p.fuse_final', 'ff60')
    needle = '  constexpr bool FUSED = MODE == 3;'
    body = body.replace(needle, needle + '\n  const int ff60 = FIX ? (8192 | 262144 | 524288 | 4194304 | 33554432 | (FIX == 3 ? 131072 : 0)) : p.fuse_final;')
    body = body.replace('p.sorted', '(FIX >= 2 ? 0 : p.sorted)')
    body = body.replace('p.l2h', '(FIX >= 2 ? 0 : p.l2h)')
    body = body.replace('p.clm', '(FIX >= 2 ? 1 : p.clm)')
    src = src[:a] + body + src[b:]
    old = '    if (p.fastsf == 2) Launcher<3, 4, 1, 8, 2, 4, 2, true>::run(p, gm, st);\n    else Launcher<3, 4, 1, 8, 2, 4, true, true>::run(p, gm, st);'
    new = r"""    if (cfg == 315 && p.fastsf == 3 && p.sorted == 0 && p.l2h == 0 && p.clm == 1 &&
        p.fuse_final == (8192 | 262144 | 524288 | 4194304 | 33554432)) {
      Launcher<3,4,1,8,2,4,3,true,3>::run(p,gm,st);
    } else if (cfg == 215 && p.sorted == 0 && p.l2h == 0 && p.clm == 1 &&
        p.fuse_final == (8192 | 262144 | 524288 | 4194304 | 33554432)) {
      if (p.fastsf == 2) Launcher<3,4,1,8,2,4,2,true,2>::run(p,gm,st);
      else Launcher<3,4,1,8,2,4,1,true,2>::run(p,gm,st);
    } else if (cfg == 115 && p.fuse_final == (8192 | 262144 | 524288 | 4194304 | 33554432)) {
      if (p.fastsf == 2) Launcher<3,4,1,8,2,4,2,true,1>::run(p,gm,st);
      else Launcher<3,4,1,8,2,4,1,true,1>::run(p,gm,st);
    } else {
""" + old + '\n    }'
    assert src.count(old) == 1
    src = src.replace(old, new)
    src = src.replace('cfg1 == 15 && cfg2 == 15', '(cfg1 == 15 || cfg1 == 115 || cfg1 == 215 || cfg1 == 315) && cfg2 == 15')
    src = src.replace('stack60::dispatch(3, 15, p3,', 'stack60::dispatch(3, (int)cfg1, p3,')
    needle = '  s += Launcher<3, 4, 1, 8, 2, 4, 2, true>::info();'
    assert src.count(needle) == 1
    src = src.replace(needle, needle + '\n' + '\n'.join(
        f'  s += "FIX{i} F{f} " + Launcher<3,4,1,8,2,4,{f},true,{i}>::info();' for i in (1,2) for f in (1,2))
        + '\n  s += "FIX3 F3 " + Launcher<3,4,1,8,2,4,3,true,3>::info();')
    return src


FLAGS_SRC = _flags_source()
FLAGS_CPP = CPP_SRC.replace('init_all', 'flags_info').replace('torch::Tensor forward(', 'torch::Tensor flags_forward(')


def prepare(weights):
    state = _BASE_PREPARE(weights)
    state['stack60'] = load_inline(name='mk_moe_c071stack60', cpp_sources=FLAGS_CPP,
        cuda_sources=FLAGS_SRC, functions=['flags_info', 'flags_forward'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
    print(state['stack60'].flags_info(), flush=True)
    return state


def _flags_run(data, state, mode, hot=True):
    if mode < 0 or not (1 < data['hidden_states'].shape[0] <= 64) or not state['fast']:
        return _BASE_KERNEL(data, state)
    cfg = data['config']; lo, n = cfg['local_start'], cfg['local_count']
    _, c2, g1, g2, fuse = _pick(cfg['bs'])
    w13, w2, fast = state['w13q'], state['w2q'], state['fast']
    cf = 15 + 100 * mode
    if all(state['ok5'][lo:lo+n]):
        w13, w2, fast = state['w13q5'], state['w2q5'], 2
        if mode == 2 and hot and data['hidden_states'].shape[0] > 8:
            cf, fast = 315, 3
    return state['stack60'].flags_forward(data['hidden_states'].contiguous(),
        data['topk_ids'].to(torch.int32).contiguous(), data['topk_weights'].float().contiguous(),
        w13, w13, state['gs13'], w2, w2, state['gs2'], state['normw'],
        lo, n, cf, c2, g1, g2, fast, fuse)


def kernel_fn(data, state):
    return _flags_run(data, state, 2)


# ---- cu-moe-prof-038: the route kernel's topk_ids loads in one round trip, in both P63 modules.
# P63's route_kernel walks the M x topk pair ids in trips of blockDim (1024): the ids load comes after the
# counter zeroing and a block barrier, each trip's load waits behind the previous trip's shared-memory
# atomic, and the scatter pass reads the ids again. Route's completion is on the critical path 1:1 at every
# bs >= 8 (cu-moe-mid [1120]). route_kernel1<RV> issues all RV of a thread's ids loads first, before the
# zeroing, and keeps the ids and their ranks in registers for the scatter (no s_rank, no ids re-read).
# Pair order inside an expert stays the shared-memory atomic order, as in P63. MK > 4096 keeps route_kernel.
ROUTE1_CU = r"""
template <int RV>
__global__ void route_kernel1(const int* __restrict__ ids, int M, int topk, int lo, int nexp,
                              int* __restrict__ offsets, int* __restrict__ pair_token,
                              int* __restrict__ pair_of, float* __restrict__ ss,
                              int* __restrict__ tok_cnt, int* __restrict__ tok_need,
                              __nv_bfloat16* __restrict__ out, int* __restrict__ qctr, int* __restrict__ kcnt,
                              int* __restrict__ gdone, unsigned* __restrict__ claimw, int nclw) {
  pdl_trigger();
  const int tid = threadIdx.x;
  const int MK = M * topk;
  int ev[RV];
#pragma unroll
  for (int j = 0; j < RV; ++j) {
    const int i = tid + j * (int)blockDim.x;
    ev[j] = i < MK ? __ldg(ids + i) - lo : -1;
  }
  if (tid < 2) qctr[tid] = 0;
  if (kcnt) for (int i = tid; i < KCNT; i += blockDim.x) kcnt[i] = 0;
  if (gdone) for (int i = tid; i < nexp; i += blockDim.x) gdone[i] = 0;
  for (int i = tid; i < nclw; i += blockDim.x) claimw[i] = 0u;
  __shared__ int s_cnt[MAXE];
  __shared__ int s_off[MAXE + 1];
  for (int e = tid; e < nexp; e += blockDim.x) s_cnt[e] = 0;
  __syncthreads();
  int rk[RV];
#pragma unroll
  for (int j = 0; j < RV; ++j) {
    rk[j] = -1;
    if (ev[j] >= 0 && ev[j] < nexp) rk[j] = atomicAdd(&s_cnt[ev[j]], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int per = (nexp + 31) >> 5;
    const int base = tid * per;
    int sum = 0;
    for (int k = 0; k < per; ++k) { const int e = base + k; if (e < nexp) sum += s_cnt[e]; }
    int inc = sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, d); if (tid >= d) inc += v; }
    int run = inc - sum;
    for (int k = 0; k < per; ++k) { const int e = base + k; if (e < nexp) { s_off[e] = run; run += s_cnt[e]; } }
    if (tid == 31) s_off[nexp] = inc;
  }
  __syncthreads();
  for (int e = tid; e <= nexp; e += blockDim.x) offsets[e] = s_off[e];
#pragma unroll
  for (int j = 0; j < RV; ++j) {
    const int i = tid + j * (int)blockDim.x;
    if (i < MK) {
      int pidx = -1;
      if (rk[j] >= 0) { pidx = s_off[ev[j]] + rk[j]; pair_token[pidx] = i / topk; }
      pair_of[i] = pidx;
    }
  }
  const int P = s_off[nexp];
  for (int i = tid; i < P; i += blockDim.x) ss[i] = 0.f;
}

"""


def _rt1_cuda(src, switch):
    anchor = 'static int g_sms = 0;'
    assert src.count(anchor) == 1
    src = src.replace(anchor, ROUTE1_CU + anchor)
    cond = '(MK <= 4096)'
    if switch:
        top = '  const int M = (int)x.size(0);\n  const int topk = (int)ids.size(1);\n  const int MK = M * topk;\n'
        assert src.count(top) == 1
        src = src.replace(top, '  const bool rt1 = cfg1 >= 1000;\n  if (rt1) cfg1 -= 1000;\n' + top)
        cond = '(rt1 && MK <= 4096)'
    old = 'mk::launch(mk::route_kernel, 1, 1024, MK * sizeof(int), st, false,'
    assert src.count(old) == 1
    return src.replace(old, f'mk::launch({cond} ? (MK <= 1024 ? &mk::route_kernel1<1> : MK <= 2048 ? '
                       f'&mk::route_kernel1<2> : &mk::route_kernel1<4>) : &mk::route_kernel, 1, 1024, '
                       f'{cond} ? (size_t)0 : MK * sizeof(int), st, false,')


CUDA_SRC = _rt1_cuda(CUDA_SRC, False)
FLAGS_SRC = _flags_source()
assert FLAGS_SRC.count('stack60::route_kernel1<4>') == 1 and 'mk::' not in FLAGS_SRC.replace('stack60::', '')


def _build():
    return load_inline(name="mk_moe_w4a16_c071rt", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                       functions=["init_all", "forward"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)


def prepare(weights):
    state = _BASE_PREPARE(weights)
    state['stack60'] = load_inline(name='mk_moe_c071rt_stack', cpp_sources=FLAGS_CPP,
        cuda_sources=FLAGS_SRC, functions=['flags_info', 'flags_forward'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
    print(state['stack60'].flags_info(), flush=True)
    return state


# ---- cc-moe-074b: above 64 tokens the BT-32 gate/up epilogue's SwiGLU divides with FP32 __fdividef
# (cx-moe P62's rule): MUFU.RCP + FMUL instead of IEEE division's Newton steps and FCHK slow path. Only
# the MODE 1 instance changes; the fused bs 2-64 kernel (MODE 3), 039-hotr's hot body and the T1 path
# keep the IEEE division. Same-process sweep #3663 (4 palindromic rows per arm, 074 = all five sites
# vs 071): verify 16 167.75 -> 167.35 us, verify 32 215.03 -> 214.0, but decode 32 +1.0, verify 1 +0.45,
# decode 16 +0.2 in the fused kernel, decode 1 a tie. The math stays FP32 and inter stays BF16.
_GU_IEEE = 'const float v = gt / (1.f + __expf(-gt)) * up;\n                if constexpr (MODE == 1 && FAST == 7) p.inter['
_GU_FDIV = ('const float v = (MODE == 1 ? __fdividef(gt, 1.f + __expf(-gt)) : gt / (1.f + __expf(-gt))) * up;'
            '\n                if constexpr (MODE == 1 && FAST == 7) p.inter[')
assert CUDA_SRC.count(_GU_IEEE) == 1
CUDA_SRC = CUDA_SRC.replace(_GU_IEEE, _GU_FDIV)
FLAGS_SRC = _flags_source()
assert FLAGS_SRC.count('__fdividef') == 1 and FLAGS_SRC.count('stack60::route_kernel1<4>') == 1


def _build():
    return load_inline(name="mk_moe_w4a16_c076", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                       functions=["init_all", "forward"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)


def prepare(weights):
    state = _BASE_PREPARE(weights)
    state['stack60'] = load_inline(name='mk_moe_c076_stack', cpp_sources=FLAGS_CPP,
        cuda_sources=FLAGS_SRC, functions=['flags_info', 'flags_forward'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
    print(state['stack60'].flags_info(), flush=True)
    return state



# cc-moe-169: stack of two disjoint gains on P81 (14a07e6e). The block below is cx-moe P87 (41df9690)
# unchanged: exact six-bit scale records on the bs-1 direct T1 path. The block after it is cx-port
# 01181cf1 unchanged (129a pair18 + NP4 norm partials) on the bs > 64 cfg-34 verify path; its parent
# prepare/kernel_fn are P87's, so bs <= 64 runs P87 and bs 1 runs its T1 path.
# Session200: exact lane-major 48-bit scale records for direct T1.
# Only positive-normal scale bytes with prefix 0x40 are eligible. Other weights
# run the original P81 path, including nearby shapes and wide-scale experts.
_S200_PREPARE = prepare
_S200_KERNEL = kernel_fn


def _s200_source(kind):
    assert kind in (0,1,2,3)
    tag=f'lane200_{kind}'
    src=SIMT_SRC.replace('namespace simt {',f'namespace {tag} {{').replace('simt::',tag+'::')
    src=src.replace('simt_info',tag+'_info').replace('simt_forward',tag+'_forward')
    old=r'''
  const uint8_t* sf=unit+8192+((rt%4)*32+lane)*8;
  asm volatile("ld.global.v2.u32 {%0,%1},[%2];" : "=r"(v.sf.x),"=r"(v.sf.y) : "l"(sf) : "memory");
'''
    if kind==1:
        new=r'''
  const uint8_t* sf=unit+8192+((rt%4)*32+lane)*8;
  asm volatile("ld.global.u32 %0,[%1];" : "=r"(v.sf.x) : "l"(sf) : "memory");
  asm volatile("ld.global.u32 %0,[%1];" : "=r"(v.sf.y) : "l"(sf+4) : "memory");
'''
        assert src.count(old)==1
        src=src.replace(old,new)
    if kind>=2:
        src=src.replace('constexpr int K = 4096, UNIT = 9216;', 'constexpr int K = 4096, UNIT = 8960;')
        new=r'''
  const int off=((rt%4)*32+lane)*6;
  const uint8_t* sf=unit+8192+(off&~3);
  uint32_t a,b;
  asm volatile("ld.global.u32 %0,[%1];" : "=r"(a) : "l"(sf) : "memory");
  asm volatile("ld.global.u32 %0,[%1];" : "=r"(b) : "l"(sf+4) : "memory");
  const int shift=(off&3)*8;
  v.sf=make_uint2(__funnelshift_r(a,b,shift),b>>shift);
'''
        assert src.count(old)==1
        src=src.replace(old,new)
        old=r'''
    uint32_t src=cc<2?v.sf.x:v.sf.y;
    uint32_t s=__byte_perm(src,0u,(cc&1)?0x4342:0x4140)*16u+0x77807780u;'''
        new=r'''
    const uint32_t pair=cc==0?v.sf.x:cc==1?(v.sf.x>>12):cc==2?__funnelshift_r(v.sf.x,v.sf.y,24):(v.sf.y>>4);
    const uint32_t suffix=(pair&63u)|((pair&0xfc0u)<<10);
    const uint32_t s=suffix*16u+0x7b807b80u;'''
        assert src.count(old)==2
        src=src.replace(old,new)
        old='    const uint8_t* sf=unit+8192+((rt%4)*32+lane)*8;'
        new='    const uint8_t* sf=unit+8192+(rt%4)*192+(lane>>4)*128;'
        assert src.count(old)==1
        src=src.replace(old,new)
        if kind==3:
            # Same records: turn them back into the original byte layout at load.
            # This tests load-time expansion rather than a different codec.
            old='  v.sf=make_uint2(__funnelshift_r(a,b,shift),b>>shift);'
            new=r'''
  const uint32_t low=__funnelshift_r(a,b,shift), high=b>>shift;
  uint32_t x=0,y=0;
#pragma unroll
  for(int j=0;j<4;++j) x|=(((low>>(6*j))&63u)|64u)<<(8*j);
#pragma unroll
  for(int j=0;j<4;++j) y|=((__funnelshift_r(low,high,24+6*j)&63u)|64u)<<(8*j);
  v.sf=make_uint2(x,y);'''
            # The upper three bytes require shifts beyond 31; split explicitly.
            new=new.replace('(__funnelshift_r(low,high,24+6*j)&63u)', '((j<2?__funnelshift_r(low,high,24+6*j):(high>>(6*j-8)))&63u)')
            assert src.count(old)==1
            src=src.replace(old,new)
            compressed=r'''
    const uint32_t pair=cc==0?v.sf.x:cc==1?(v.sf.x>>12):cc==2?__funnelshift_r(v.sf.x,v.sf.y,24):(v.sf.y>>4);
    const uint32_t suffix=(pair&63u)|((pair&0xfc0u)<<10);
    const uint32_t s=suffix*16u+0x7b807b80u;'''
            original=r'''
    uint32_t src=cc<2?v.sf.x:v.sf.y;
    uint32_t s=__byte_perm(src,0u,(cc&1)?0x4342:0x4140)*16u+0x77807780u;'''
            assert src.count(compressed)==2
            src=src.replace(compressed,original)
    return src,tag


def _s200_pack(units):
    E=units.shape[0]
    out=torch.empty((*units.shape[:-1],8960),dtype=torch.uint8,device=units.device)
    ok=[]
    for e in range(E):
        u=units[e].reshape(-1,9216)
        s=u[:,8192:].reshape(-1,128,8).to(torch.int64)
        ok.append(bool(((s>=64)&(s<127)).all()))
        bits=torch.zeros_like(s[:,:,0])
        for j in range(8): bits|=(s[:,:,j]&63)<<(6*j)
        o=out[e].reshape(-1,8960)
        o[:,:8192]=u[:,:8192]
        o[:,8192:]=torch.stack([(bits>>(8*j)).to(torch.uint8) for j in range(6)],dim=-1).reshape(-1,768)
    return out,ok


def _s200_prepare(weights,kinds=(2,)):
    state=_S200_PREPARE(weights)
    mods={}
    for kind in kinds:
        src,tag=_s200_source(kind)
        cpp=SIMT_CPP.replace('simt_info',tag+'_info').replace('simt_forward',tag+'_forward')
        mod=load_inline(name='mk_moe_c1332_'+tag,cpp_sources=cpp,cuda_sources=src,
            functions=[tag+'_info',tag+'_forward'],extra_cuda_cflags=['-O3','-std=c++20'],verbose=False)
        print('s200 '+tag+'\n'+getattr(mod,tag+'_info')(),flush=True)
        mods[kind]=(mod,tag+'_forward')
    state['lane200']=mods
    if any(k>=2 for k in kinds):
        state['w13q6'],a=_s200_pack(state['w13q'])
        state['w2q6'],b=_s200_pack(state['w2q'])
        state['ok6']=[x and y for x,y in zip(a,b)]
        print('s200 exact six-bit experts '+str(sum(state['ok6']))+'/'+str(len(a)),flush=True)
    return state


def prepare(weights):
    return _s200_prepare(weights,(2,))


def _s200_run(data,state,kind=2):
    cfg=data['config'];lo,n=cfg['local_start'],cfg['local_count']
    if kind<0 or data['hidden_states'].shape[0]!=1 or not state['fast'] or (kind>=2 and not all(state['ok6'][lo:lo+n])):
        return _S200_KERNEL(data,state)
    mod,fn=state['lane200'][kind]
    return getattr(mod,fn)(data['hidden_states'].contiguous(),
        data['topk_ids'].to(torch.int32).contiguous(),data['topk_weights'].float().contiguous(),
        state['w13q6'] if kind>=2 else state['w13q'],state['gs13'],
        state['w2q6'] if kind>=2 else state['w2q'],state['gs2'],state['normw'],
        lo,n,7443,8601,1)


def kernel_fn(data,state):
    return _s200_run(data,state,2)


# cx-port s33: publish one FP32 partial per original 16-column tile;
# existing finalizer warps reduce these instead of down using atomicAdd.
_NP_PARENT_PREPARE = prepare
_NP_PARENT_KERNEL = kernel_fn
_NP_MODE = 1

def _np_source(src):
    def rep(a,b,n=1):
        nonlocal src
        assert src.count(a)==n,(a[:100],src.count(a),n)
        src=src.replace(a,b)
    decl='template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN>'
    assert src.count(decl)==3
    src=src.replace(decl,decl[:-1]+', int NP = 0>',2)
    rep(decl+' int Launcher<MODE, NW, RPW, BT, NS, SU, FAST, DYN>::occ',
        decl[:-1]+', int NP> int Launcher<MODE, NW, RPW, BT, NS, SU, FAST, DYN, NP>::occ')
    rep('gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN>',
        'gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN, NP>',3)
    anchor='// grid (M, NOUT / 1024), 256 threads'
    helper=r"""
template <int NP>
DEV size_t norm_index(int pair, int tile, int npair) {
  if constexpr (NP == 2) return (size_t)tile * npair + pair;
  else if constexpr (NP == 3) return ((size_t)(pair >> 3) * (NOUT / 16) + tile) * 8 + (pair & 7);
  else return (size_t)pair * (NOUT / 16) + tile;
}
"""
    # Visible to both down and finalize; no parameter-layout change.
    rep('struct Item { int e, rb, t0, nt; };',helper+'\nstruct Item { int e, rb, t0, nt; };')
    old='              if (g == 0 && v) atomicAdd(&p.ss[cur.t0 + tok], part);'
    new="""              if (g == 0 && v) {
                if constexpr (NP && MODE == 2 && FAST == 7)
                  p.ss[norm_index<NP>(cur.t0 + tok, cur.rb * NW + ti, p.npair)] = part;
                else atomicAdd(&p.ss[cur.t0 + tok], part);
              }"""
    rep(old,new)
    # Separate finalizer, admitted for top_k <= 8 only. ss/y reads follow the full down wait.
    pos=src.index('__global__ void route_kernel(')
    fin=r"""
template <int NP>
__global__ void finalize_np(const float* __restrict__ y, const float* __restrict__ ss,
    const int* __restrict__ pair_of, const float* __restrict__ topw,
    __nv_bfloat16* __restrict__ out, int topk, int npair) {
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c4 = blockIdx.y * blockDim.x + tid;
  __shared__ int pp[8];
  __shared__ float coef[8];
  if (tid < 8) pp[tid] = tid < topk ? __ldcg(pair_of + t * topk + tid) : -1;
  __syncthreads();
  const int pi = pp[warp];
  const float tw = warp < topk ? topw[t * topk + warp] : 0.f;
  pdl_wait();
  float partial[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    partial[j] = pi >= 0 ? __ldcg(ss + norm_index<NP>(pi, j * 32 + lane, npair)) : 0.f;
  float4 v[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int ps = pp[s];
    v[s] = ps >= 0 ? __ldcs(reinterpret_cast<const float4*>(y + (size_t)ps * NOUT) + c4)
                    : make_float4(0.f,0.f,0.f,0.f);
  }
  float sv = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) sv += partial[j];
#pragma unroll
  for (int d = 16; d; d >>= 1) sv += __shfl_down_sync(0xffffffffu,sv,d);
  if (lane == 0) coef[warp] = pi >= 0 ? tw * rsqrtf(sv * (1.f/NOUT) + 1e-8f) : 0.f;
  __syncthreads();
  float4 a = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float cf = coef[s];
    a.x += cf*v[s].x; a.y += cf*v[s].y; a.z += cf*v[s].z; a.w += cf*v[s].w;
  }
  __nv_bfloat162 lo=__floats2bfloat162_rn(a.x,a.y),hi=__floats2bfloat162_rn(a.z,a.w);
  reinterpret_cast<uint2*>(out+(size_t)t*NOUT)[c4] = make_uint2(
      *reinterpret_cast<uint32_t*>(&lo),*reinterpret_cast<uint32_t*>(&hi));
}

"""
    src=src[:pos]+fin+src[pos:]
    rep('TORCH_CHECK(cfg == 34, "stage-major inter needs cfg 34");',
        'TORCH_CHECK(cfg == 34 || (mode == 2 && (cfg == 1034 || cfg == 2034 || cfg == 3034)), "stage-major inter needs cfg 34");')
    rep('      else Launcher<2, 8, 2, 32, 2, 1, 7, true>::run(p, gm, st);',
        """      else {
        if (cfg == 1034) Launcher<2,8,2,32,2,1,7,true,1>::run(p,gm,st);
        else if (cfg == 2034) Launcher<2,8,2,32,2,1,7,true,2>::run(p,gm,st);
        else if (cfg == 3034) Launcher<2,8,2,32,2,1,7,true,3>::run(p,gm,st);
        else Launcher<2,8,2,32,2,1,7,true>::run(p,gm,st);
      }""")
    anchor='  s += "XS " + Launcher<2, 8, 2, 32, 2, 1, 7, true>::info();'
    rep(anchor,anchor+'\n'+'\n'.join(
        f'  s += "NP{i} " + Launcher<2,8,2,32,2,1,7,true,{i}>::info();' for i in (1,2,3)))
    rep('  const int M = (int)x.size(0);\n  const int topk = (int)ids.size(1);',
        '  const int np = (int)(cfg2 / 1000); cfg2 %= 1000;\n'
        '  const int M = (int)x.size(0);\n  const int topk = (int)ids.size(1);')
    rep('  auto ss = torch::empty({(int64_t)MK}, x.options().dtype(torch::kFloat32));',
        '  auto ss = torch::empty({np ? (int64_t)((MK + 7) / 8) * 8 * (mk::NOUT / 16) : (int64_t)MK}, x.options().dtype(torch::kFloat32));')
    rep('    mk::dispatch(2, (int)cfg2, p2,','    mk::dispatch(2, (int)(cfg2 + 1000 * np), p2,')
    anchor='  if ((fuse & 1073741824) && topk <= 8)'
    host="""  if (np) {
    TORCH_CHECK(topk <= 8 && xs, "norm partials require fast stage-major path, topk <= 8");
    if (np == 1) mk::launch(mk::finalize_np<1>, fgrid, 256, 0, st, true,
        (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(), pair_of,
        (const float*)topw.data_ptr<float>(), outp, topk, MK);
    else if (np == 2) mk::launch(mk::finalize_np<2>, fgrid, 256, 0, st, true,
        (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(), pair_of,
        (const float*)topw.data_ptr<float>(), outp, topk, MK);
    else mk::launch(mk::finalize_np<3>, fgrid, 256, 0, st, true,
        (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(), pair_of,
        (const float*)topw.data_ptr<float>(), outp, topk, MK);
  } else"""
    rep(anchor,host+' '+anchor.lstrip())
    assert 'elseif' not in src
    return src.replace('namespace mk {','namespace cxnp33 {').replace('mk::','cxnp33::').replace('init_all','np_info').replace('torch::Tensor forward(','torch::Tensor np_forward(')

_NP_SRC = _np_source(CUDA_SRC)
_NP_CPP = CPP_SRC.replace('init_all','np_info').replace('torch::Tensor forward(','torch::Tensor np_forward(')

def prepare(weights):
    state = _NP_PARENT_PREPARE(weights)
    state['cxnp33'] = load_inline(name='mk_cxp_normpartial33b', cpp_sources=_NP_CPP,
        cuda_sources=_NP_SRC, functions=['np_info','np_forward'],
        extra_cuda_cflags=['-O3','-std=c++20'], verbose=False)
    print('\n'.join(s for s in state['cxnp33'].np_info().splitlines() if s.startswith(('NP','XS'))),flush=True)
    return state

def _np_run(data,state,mode):
    cfg=data['config']; bs=cfg['bs']
    if bs <= 64 or not state['fast'] or cfg['top_k'] > 8:
        return _NP_PARENT_KERNEL(data,state)
    c1,c2,g1,g2,fuse=_pick(bs)
    if c1 != 34 or c2 != 34 or not (fuse & XS):
        return _NP_PARENT_KERNEL(data,state)
    w1,w2=state['w13q'],state['w2q']
    return state['cxnp33'].np_forward(data['hidden_states'].contiguous(),
        data['topk_ids'].to(torch.int32).contiguous(), data['topk_weights'].float().contiguous(),
        w1,w1,state['gs13'],w2,w2,state['gs2'],state['normw'],
        cfg['local_start'],cfg['local_count'],c1,c2+1000*mode,g1,g2,state['fast'],fuse)

def kernel_fn(data,state):
    return _np_run(data,state,_NP_MODE)


# Same norm-partial protocol: mode4 pairs the contiguous gather as two float4
# loads per lane, instead of eight scalar loads. FP32 summation remains FP32.
_NP_SCALAR_SOURCE = _np_source

def _np_source(src):
    src=_NP_SCALAR_SOURCE(src)
    def rep(a,b,n=1):
        nonlocal src
        assert src.count(a)==n,(a[:100],src.count(a),n)
        src=src.replace(a,b)
    old="""  float partial[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    partial[j] = pi >= 0 ? __ldcg(ss + norm_index<NP>(pi, j * 32 + lane, npair)) : 0.f;"""
    new="""  float partial[8];
  if constexpr (NP == 4) {
    const float4 p0 = pi >= 0 ? __ldcg(reinterpret_cast<const float4*>(ss + (size_t)pi * (NOUT / 16)) + lane)
                              : make_float4(0.f,0.f,0.f,0.f);
    const float4 p1 = pi >= 0 ? __ldcg(reinterpret_cast<const float4*>(ss + (size_t)pi * (NOUT / 16)) + 32 + lane)
                              : make_float4(0.f,0.f,0.f,0.f);
    partial[0]=p0.x;partial[1]=p0.y;partial[2]=p0.z;partial[3]=p0.w;
    partial[4]=p1.x;partial[5]=p1.y;partial[6]=p1.z;partial[7]=p1.w;
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      partial[j] = pi >= 0 ? __ldcg(ss + norm_index<NP>(pi, j * 32 + lane, npair)) : 0.f;
  }"""
    rep(old,new)
    rep('cfg == 2034 || cfg == 3034','cfg == 2034 || cfg == 3034 || cfg == 4034')
    anchor='        if (cfg == 1034) Launcher<2,8,2,32,2,1,7,true,1>::run(p,gm,st);'
    rep(anchor,'        if (cfg == 4034) Launcher<2,8,2,32,2,1,7,true,4>::run(p,gm,st);\n'+anchor.replace('        if','        else if'))
    anchor='  s += "NP3 " + Launcher<2,8,2,32,2,1,7,true,3>::info();'
    rep(anchor,anchor+'\n  s += "NP4 " + Launcher<2,8,2,32,2,1,7,true,4>::info();')
    anchor="""    else cxnp33::launch(cxnp33::finalize_np<3>, fgrid, 256, 0, st, true,
        (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(), pair_of,
        (const float*)topw.data_ptr<float>(), outp, topk, MK);"""
    rep(anchor,anchor.replace('    else cxnp','    else if (np == 3) cxnp')+'\n'+anchor.replace('finalize_np<3>','finalize_np<4>'))
    return src

_NP_SRC=_np_source(CUDA_SRC)
_NP_MODE=4

def prepare(weights):
    state = _NP_PARENT_PREPARE(weights)
    state['cxnp33'] = load_inline(name='mk_cxp_normpartial33c', cpp_sources=_NP_CPP,
        cuda_sources=_NP_SRC, functions=['np_info','np_forward'],
        extra_cuda_cflags=['-O3','-std=c++20'], verbose=False)
    print('\n'.join(s for s in state['cxnp33'].np_info().splitlines() if s.startswith(('NP','XS'))),flush=True)
    return state

# Session68: compose verified-local copy and norm protocols; not a confirmed layer port.
_CP68_PAIR_PATCHES = [('  int clm;                    // 013: 1 = claim static items, sweep orphans\n};', '  int clm;                    // 013: 1 = claim static items, sweep orphans\n  int pair;                   // 129a (FAST == 7 only): units of each 128-row block ordered [KST][2]\n};'), ("    bool wfirst = false;  // this item's weights are read by one token block only\n", "    bool wfirst = false;  // this item's weights are read by one token block only\n    const bool pr = FAST == 7 && NW == 8 && SU == 1 && p.pair != 0;\n"), ('      if (hh) wsrc += (size_t)(hh - 1) * KST * UNIT;', '      if (hh) wsrc += (size_t)(hh - 1) * (pr ? 1 : KST) * UNIT;'), ('#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4) {\n              if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar, pol_first);\n              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar);\n            }', 'if (pr) {\n              if (wfirst) tma_load_h(&sm.wb[k][0][0][0], wsrc + (size_t)k * (NW / 4) * UNIT, (NW / 4) * UNIT, bar, pol_first);\n              else tma_load(&sm.wb[k][0][0][0], wsrc + (size_t)k * (NW / 4) * UNIT, (NW / 4) * UNIT, bar);\n            } else {\n#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4) {\n              if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar, pol_first);\n              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar);\n            }\n            }'), ('              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * UNIT, UNIT, bar, pol_first);\n              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * UNIT, UNIT, bar);', '              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * (pr ? 2 : 1) * UNIT, UNIT, bar, pol_first);\n              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * (pr ? 2 : 1) * UNIT, UNIT, bar);'), ('#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar);\n          }', 'if (pr) {\n            if (wfirst) tma_load_h(&sm.wb[slot][0][0][0], wsrc + (size_t)ks * (NW / 4) * UNIT, (NW / 4) * UNIT, bar, pol_first);\n            else tma_load(&sm.wb[slot][0][0][0], wsrc + (size_t)ks * (NW / 4) * UNIT, (NW / 4) * UNIT, bar);\n          } else {\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar);\n          }\n          }'), ('  p1.xs = xs; p1.npair = MK;\n', '  p1.xs = xs; p1.npair = MK;\n  p1.pair = ((fuse >> 33) & 1) ? 1 : 0;  // 129a: the host passes [KST][2]-ordered units\n  TORCH_CHECK(!p1.pair || xs, "[KST][2] units are read only by the stage-major cfg-34 path");\n')]
_CP68_NATIVE_PREPARE = _NP_PARENT_PREPARE
_CP68_NATIVE_KERNEL = _NP_PARENT_KERNEL
_CP68_MODE = 3

def _cp68_source(src):
    for old,new in _CP68_PAIR_PATCHES:
        assert src.count(old)==1,old[:80]
        src=src.replace(old,new)
    return _np_source(src).replace('namespace cxnp33 {','namespace cp68 {').replace('cxnp33::','cp68::')

_CP68_SRC=_cp68_source(CUDA_SRC)

def _cp68_pair_units(units):
    E,RG,KST,U=units.shape
    return units.view(E,RG//2,2,KST,U).transpose(2,3).contiguous().view(E,RG,KST,U)

def prepare(weights):
    state=_CP68_NATIVE_PREPARE(weights)
    state['cp68']=load_inline(name='mk_cxp_pairnorm68a',cpp_sources=_NP_CPP,cuda_sources=_CP68_SRC,
        functions=['np_info','np_forward'],extra_cuda_cflags=['-O3','-std=c++20'],verbose=False)
    state['cp68w1']=_cp68_pair_units(state['w13q'])
    state['cp68w2']=_cp68_pair_units(state['w2q'])
    print('CP68_RESOURCES',state['cp68'].np_info(),flush=True)
    return state

def _cp68_run(data,state,mode):
    cfg=data['config'];bs=cfg['bs']
    if mode<0 or bs<=64 or not state['fast'] or cfg['top_k']>8:
        return _CP68_NATIVE_KERNEL(data,state)
    c1,c2,g1,g2,fuse=_pick(bs)
    if c1!=34 or c2!=34 or not (fuse&XS):
        return _CP68_NATIVE_KERNEL(data,state)
    pair=bool(mode&1);norm=bool(mode&2)
    w1,w2=(state['cp68w1'],state['cp68w2']) if pair else (state['w13q'],state['w2q'])
    return state['cp68'].np_forward(data['hidden_states'].contiguous(),
        data['topk_ids'].to(torch.int32).contiguous(),data['topk_weights'].float().contiguous(),
        w1,w1,state['gs13'],w2,w2,state['gs2'],state['normw'],
        cfg['local_start'],cfg['local_count'],c1,c2+4000*norm,g1,g2,state['fast'],fuse|((1<<33) if pair else 0))

def kernel_fn(data,state):
    return _cp68_run(data,state,_CP68_MODE)

# C2 component port, retaining a GPU fence in EVERY producer lane.
# Modes: 0 = same-source full-wait control, 1 = publish/reset/full wait,
# 2 = publish/reset/one-shot acquire with miss fallback and final join.
_CH_PARENT_PREPARE = prepare
_CH_PARENT_KERNEL = kernel_fn
_CH_MODE = 2

def _ch_replace(src, old, new, count=1):
    assert src.count(old) == count, (old[:100], src.count(old), count)
    return src.replace(old, new)

def _ch_source():
    src = _CP68_SRC
    edits = [
        ('  int pair;                   // 129a (FAST == 7 only): units of each 128-row block ordered [KST][2]\n',
         '  int pair;                   // 129a (FAST == 7 only): units of each 128-row block ordered [KST][2]\n'
         '  int hmode;                  // C2: 1 publication/fullwait; 2 acquired readiness\n', 1),
        ('  if (!FUSED && (int)blockIdx.x >= totalq) return;\n',
         '  if (!FUSED && (int)blockIdx.x >= totalq) {\n'
         '    if (MODE == 2 && p.hmode) pdl_wait();\n'
         '    return;\n'
         '  }\n', 1),
        ('      }  // rr\n      if constexpr (PUB) {\n',
         '      }  // rr\n'
         '      if constexpr (MODE == 1 && FAST == 7) {\n'
         '        if (p.hmode) {\n'
         '          // Every lane fences its ordinary BF16 stores, then all lanes publish.\n'
         '          __threadfence();\n'
         '          __syncwarp(0xffffffffu);\n'
         '          if (lane == 0) {\n'
         '            unsigned prior;\n'
         '            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\\n"\n'
         '              : "=r"(prior) : "l"(p.gdone + cur.e), "r"((unsigned)(RPW * cur.nt)) : "memory");\n'
         '          }\n'
         '        }\n'
         '      }\n'
         '      if constexpr (PUB) {\n', 1),
        ('    __nv_bfloat16* __restrict__ out, int topk, int npair) {\n',
         '    __nv_bfloat16* __restrict__ out, int topk, int npair, int* hclear, int nexp) {\n', 1),
        ('  const int topk = (int)ids.size(1);\n  const int MK = M * topk;\n',
         '  const int topk = (int)ids.size(1);\n  const int MK = M * topk;\n'
         '  const int hmode = (int)((fuse >> 34) & 3);\n'
         '  TORCH_CHECK(hmode <= 2, "invalid component handoff mode");\n'
         '  TORCH_CHECK(!hmode || (M > 64 && M <= 256 && topk <= 8 && fastsf == 1 &&\n'
         '      cfg1 == 34 && cfg2 == 34 && np == 4 && (fuse & 2) &&\n'
         '      ((fuse >> 32) & 1) && ((fuse >> 33) & 1) && !(fuse & 16384)),\n'
         '      "component handoff requires CP68 NP4 verify path");\n', 1),
        ('(fused ? nexp : 0)', '((fused || hmode) ? nexp : 0)', 2),
        ('  int* gdone = fused ? qctr + 2 + (ksplit ? cp68::KCNT : 0) : nullptr;\n',
         '  int* gdone = (fused || hmode) ? qctr + 2 + (ksplit ? cp68::KCNT : 0) : nullptr;\n', 1),
        ('  p1.gdone = gdone; p1.rt1 = p1.RT;\n',
         '  p1.gdone = gdone; p1.rt1 = p1.RT; p1.hmode = hmode;\n', 1),
        ('(const float*)topw.data_ptr<float>(), outp, topk, MK);\n',
         '(const float*)topw.data_ptr<float>(), outp, topk, MK, hmode ? gdone : nullptr, (int)nexp);\n', 4),
    ]
    for old, new, count in edits:
        src = _ch_replace(src, old, new, count)
    start = src.index('  if (!FUSED && DYN && warp == NCW) {')
    end = src.index('  // ---------------- consumers ----------------', start)
    body = src[start:end]
    producer_edits = [
        ('    int pre = 0;\n', '    int pre = 0;\n    bool joined = false;\n    int e_ready = -1;\n', 1),
        ('      // inter is gate/up\'s output: read only after the whole gate/up grid has finished\n      pdl_wait();\n',
         '      if (p.hmode != 2) { pdl_wait(); joined = true; }\n', 1),
        ('    while (id < totalq) {\n',
         '    while (id < totalq) {\n'
         '      if (MODE == 2 && p.hmode == 2 && !joined && it.e != e_ready) {\n'
         '        const int need = p.rt1 * (sm.off[it.e + 1] - sm.off[it.e]);\n'
         '        const int done = ld_acquire_gpu(p.gdone + it.e);\n'
         '        if (!__all_sync(0xffffffffu, done >= need)) {\n'
         '          pdl_wait(); joined = true;\n'
         '        } else {\n'
         '          // Every possible TMA issuer acquires and orders the async proxy.\n'
         '          asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n'
         '          e_ready = it.e;\n'
         '        }\n'
         '      }\n', 1),
        ('    // end of work: the consumers stop at an item id of -1\n',
         '    // An all-ready or empty producer still joins before releasing its sentinel.\n'
         '    if (MODE == 2 && p.hmode == 2 && !joined) pdl_wait();\n'
         '    // end of work: the consumers stop at an item id of -1\n', 1),
    ]
    for old, new, count in producer_edits:
        body = _ch_replace(body, old, new, count)
    src = src[:start] + body + src[end:]
    start = src.index('__global__ void finalize_np(')
    end = src.index('__global__ void route_kernel(', start)
    final = src[start:end]
    final = _ch_replace(final, '  pdl_wait();\n',
        '  pdl_wait();\n'
        '  // Down has joined GU on every path; no publisher or reader remains.\n'
        '  if (hclear && blockIdx.x == 0 && blockIdx.y == 0)\n'
        '    for (int e = tid; e < nexp; e += blockDim.x) hclear[e] = 0;\n')
    src = src[:start] + final + src[end:]
    return src.replace('namespace cp68 {', 'namespace cxch1 {').replace('cp68::', 'cxch1::')

def prepare(weights):
    state = _CH_PARENT_PREPARE(weights)
    state['chmod'] = load_inline(name='mk_cx_component_fenced_handoff_v1', cpp_sources=_NP_CPP,
        cuda_sources=_ch_source(), functions=['np_info', 'np_forward'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
    print('COMPONENT_HANDOFF', state['chmod'].np_info(), flush=True)
    return state

def _ch_run(data, state, mode=2):
    cfg = data['config']; m = cfg['bs']
    if mode < 0 or not 64 < m <= 256 or state['fast'] != 1 or cfg['top_k'] > 8:
        return _CH_PARENT_KERNEL(data, state)
    c1, c2, g1, g2, fuse = _pick(m)
    if c1 != 34 or c2 != 34 or not fuse & XS:
        return _CH_PARENT_KERNEL(data, state)
    w1, w2 = state['cp68w1'], state['cp68w2']
    return state['chmod'].np_forward(data['hidden_states'].contiguous(),
        data['topk_ids'].to(torch.int32).contiguous(), data['topk_weights'].float().contiguous(),
        w1, w1, state['gs13'], w2, w2, state['gs2'], state['normw'],
        cfg['local_start'], cfg['local_count'], c1, c2 + 4000, g1, g2, state['fast'],
        fuse | (1 << 33) | (mode << 34))

def kernel_fn(data, state):
    return _ch_run(data, state, _CH_MODE)

# C14 adds mode3; frozen modes0/1/2 retain their original behavior.
_CH14_FENCED_SOURCE = _ch_source
_CH_MODE = 3
_CH14_EDITS = [
    ('hmode <= 2', 'hmode <= 3', 1),
    ('p.hmode != 2', 'p.hmode < 2', 1),
    ('p.hmode == 2', 'p.hmode >= 2', 2),
    ('          __threadfence();\n          __syncwarp(0xffffffffu);\n',
     '          if (p.hmode != 3) __threadfence();\n          __syncwarp(0xffffffffu);\n', 1),
]
def _ch_source():
    src = _CH14_FENCED_SOURCE()
    for old,new,count in _CH14_EDITS:
        src = _ch_replace(src,old,new,count)
    return src.replace('namespace cxch1 {','namespace cxch14 {').replace('cxch1::','cxch14::')
def prepare(weights):
    state = _CH_PARENT_PREPARE(weights)
    state['chmod'] = load_inline(name='mk_cx_component_handoff_c14_v1', cpp_sources=_NP_CPP,
        cuda_sources=_ch_source(), functions=['np_info','np_forward'],
        extra_cuda_cflags=['-O3','-std=c++20'], verbose=False)
    print('COMPONENT_HANDOFF_C14',state['chmod'].np_info(),flush=True)
    return state

# C15: only the unused-return publication RMW loses its acquire semantics.
# All readers still acquire; fallback/full joins and the final reset are unchanged.
_CH15_ACQREL_SOURCE = _ch_source
def _ch_source():
    src = _CH15_ACQREL_SOURCE()
    src = _ch_replace(src, 'atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;',
                           'atom.release.gpu.global.add.u32 %0, [%1], %2;')
    return src.replace('namespace cxch14 {', 'namespace cxch15 {').replace('cxch14::', 'cxch15::')

def prepare(weights):
    state = _CH_PARENT_PREPARE(weights)
    state['chmod'] = load_inline(name='mk_cx_component_handoff_c15_v1', cpp_sources=_NP_CPP,
        cuda_sources=_ch_source(), functions=['np_info', 'np_forward'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
    print('COMPONENT_HANDOFF_C15', state['chmod'].np_info(), flush=True)
    return state

# C14/C15: the named barrier covers all storing consumer warps; one release
# publishes their complete item. No producer warp participates in this barrier.
_CHCTA_WARP_SOURCE = _ch_source
_CHCTA_OLD = r"""          if (p.hmode != 3) __threadfence();
          __syncwarp(0xffffffffu);
          if (lane == 0) {
            unsigned prior;
            asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;\n"
              : "=r"(prior) : "l"(p.gdone + cur.e), "r"((unsigned)(RPW * cur.nt)) : "memory");
          }
"""
_CHCTA_NEW = r"""          if (p.hmode != 3) __threadfence();
          asm volatile("bar.sync 1, %0;\n" :: "r"(NCW * 32) : "memory");
          if (warp == 0 && lane == 0) {
            unsigned prior;
            asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;\n"
              : "=r"(prior) : "l"(p.gdone + cur.e), "r"((unsigned)(NW * cur.nt)) : "memory");
          }
"""
def _ch_source():
    src=_ch_replace(_CHCTA_WARP_SOURCE(),_CHCTA_OLD,_CHCTA_NEW)
    return src.replace('namespace cxch15 {','namespace cxchcta {').replace('cxch15::','cxchcta::')

def prepare(weights):
    state=_CH_PARENT_PREPARE(weights)
    state['chmod']=load_inline(name='mk_cx_component_h8174_v1',cpp_sources=_NP_CPP,
        cuda_sources=_ch_source(),functions=['np_info','np_forward'],
        extra_cuda_cflags=['-O3','-std=c++20'],verbose=False)
    print('COMPONENT_HANDOFF_CTA',state['chmod'].np_info(),flush=True)
    return state

# Compile unchanged modules concurrently within prepare. The normal prepare
# chain then loads the exact same cached modules and performs the weight packs.
import threading as _chp_threading
_CHP_PARENT_PREPARE = prepare

def _chp_specs():
    src, tag = _s200_source(2)
    cpp = SIMT_CPP.replace('simt_info', tag+'_info').replace('simt_forward', tag+'_forward')
    return (
        dict(name='mk_moe_w4a16_c076', cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
             functions=['init_all', 'forward']),
        dict(name='mk_moe_simt_t037bfix', cpp_sources=SIMT_CPP, cuda_sources=SIMT_SRC,
             functions=['simt_info', 'simt_forward']),
        dict(name='mk_moe_c076_stack', cpp_sources=FLAGS_CPP, cuda_sources=FLAGS_SRC,
             functions=['flags_info', 'flags_forward']),
        dict(name='mk_moe_c1332_'+tag, cpp_sources=cpp, cuda_sources=src,
             functions=[tag+'_info', tag+'_forward']),
        dict(name='mk_cxp_pairnorm68a', cpp_sources=_NP_CPP, cuda_sources=_CP68_SRC,
             functions=['np_info', 'np_forward']),
        dict(name='mk_cx_component_h8174_v1', cpp_sources=_NP_CPP, cuda_sources=_ch_source(),
             functions=['np_info', 'np_forward']),
    )

def prepare(weights):
    specs = _chp_specs()
    errors = [None] * len(specs)
    def build(index):
        try:
            load_inline(**specs[index], extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
        except Exception as error:
            errors[index] = error
    threads = [_chp_threading.Thread(target=build, args=(index,)) for index in range(len(specs))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for error in errors:
        if error is not None:
            raise error
    return _CHP_PARENT_PREPARE(weights)

# T83: current CTA handoff plus guarded compile-time verify policy fields.
# Runtime routes, expert counts, RT, publication, acquire and full joins stay dynamic.
_CV_PARENT_SOURCE = _ch_source
_CV_POLICY = HALF1 | ACC2 | DQ | TWOE | TWOE2 | TWOET | TWOEH

def _ch_source():
    import re
    src = _CV_PARENT_SOURCE()
    def replace(old, new, count=1):
        nonlocal src
        assert src.count(old) == count, (old[:80], src.count(old), count)
        src = src.replace(old, new)
    decl = 'template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, int NP = 0>'
    replace(decl, decl[:-1] + ', bool VC = false>', 2)
    args = 'MODE, NW, RPW, BT, NS, SU, FAST, DYN, NP'
    replace('gemm_kernel<' + args + '>', 'gemm_kernel<' + args + ', VC>', 3)
    occ = 'template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, int NP> int Launcher<' + args + '>::occ = 0;'
    replace(occ, occ.replace('int NP>', 'int NP, bool VC>').replace(args + '>', args + ', VC>'))
    start = src.index('__global__ void __launch_bounds__')
    end = src.index('\n// grid (M, NOUT / 1024)', start)
    body = src[start:end]
    fields = [('p.fuse_final', 'vc_flags'), ('p.sorted', 'vc_sorted'),
              ('p.l2h', 'vc_l2h'), ('p.pair', 'vc_pair')]
    for old, new in fields:
        body, count = re.subn(re.escape(old) + r'\b', new, body)
        assert count > 0, old
    anchor = '  constexpr bool FUSED = MODE == 3;\n'
    constants = f'''  static_assert(!VC || (FAST == 7 && (MODE == 1 || MODE == 2)), "verify policy");
  const int vc_flags = VC ? {_CV_POLICY} : p.fuse_final;
  const int vc_sorted = VC ? 1 : p.sorted;
  const int vc_l2h = VC ? 1 : p.l2h;
  const int vc_pair = VC ? 1 : p.pair;
'''
    assert body.count(anchor) == 1
    body = body.replace(anchor, anchor + constants)
    src = src[:start] + body + src[end:]
    dispatch = 'static void dispatch(int mode, int cfg, const GemmParams& p, int gm, cudaStream_t st) {\n'
    guard = f'''static bool vc_admit(int mode, int cfg, const GemmParams& p) {{
  return ((mode == 1 && cfg == 34) || (mode == 2 && cfg == 4034)) &&
         p.dyn && p.xs && p.fastsf == 1 && p.M > 64 && p.M <= 256 &&
         p.fuse_final == {_CV_POLICY} && p.sorted == 1 && p.l2h == 1 && p.pair == 1;
}}

'''
    replace(dispatch, guard + dispatch)
    anchor = '      if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, 7, true>::run(p, gm, st);\n'
    bound = '''      if (vc_admit(mode, cfg, p)) {
        if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, 7, true, 0, true>::run(p, gm, st);
        else Launcher<2, 8, 2, 32, 2, 1, 7, true, 4, true>::run(p, gm, st);
        return;
      }
'''
    replace(anchor, bound + anchor)
    info = '''  s += "VC GU " + Launcher<1, 8, 2, 32, 2, 1, 7, true, 0, true>::info();
  s += "VC D " + Launcher<2, 8, 2, 32, 2, 1, 7, true, 4, true>::info();
'''
    replace('  return s;\n}\n', info + '  return s;\n}\n')
    return src.replace('namespace cxchcta {', 'namespace cxcc83 {').replace('cxchcta::', 'cxcc83::')

# Frozen S306 native MoE; no layer pipeline or input state is imported.
_CM98_CUDA = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n#include <stdint.h>\n#include <string>\n#include <cstdio>\n#include <type_traits>\n\n#define DEV __device__ __forceinline__\n\nnamespace cxcm98 {\n\nconstexpr int KD = 4096;           \nconstexpr int CHUNKS = KD / 64;    \nconstexpr int BK = 256;            \nconstexpr int CPS = BK / 64;       \nconstexpr int KST = KD / BK;       \nconstexpr int XROW = BK + 8;       \nconstexpr int MAXE = 256;\nconstexpr int NOUT = 4096;         \nconstexpr int MAXK = 16;           \nconstexpr int KCNT = 1024;         \n\nstruct GemmParams {\n  const uint4* wq;             \n  const uint2* wsf;            \n  const float* gs;             \n  const __nv_bfloat16* act;    \n  const int* offsets;          \n  const int* pair_token;       \n  const int* pair_of;          \n  const float* topw;           \n  __nv_bfloat16* inter;        \n  float* y;                    \n  float* ss;                   \n  int* tok_cnt;                \n  const int* tok_need;         \n  __nv_bfloat16* out;          \n  const __nv_bfloat16* normw;  \n  int RT;                      \n  int nexp;\n  int e0;\n  int topk;\n  int fastsf;\n  int fuse_final;\n  int dyn;                     \n  int* qctr;                   \n  int sorted;                 // queue order: experts by descending token count, all blocks of one (e, rb) adjacent\n  int l2h;                     \n  const int* ids;              \n  int M;\n  int ksplit;                  \n  float* ypart;                \n  int* kcnt;                   \n  int* gdone;                  \n                               \n  int rt1;                     \n  int pub1;                    \n  const uint4* wq2;            \n  const float* gs2;            \n  int RT2;                     \n  int norm_shards;             \n   \n   \n  const float* xss;\n  float xeps;\n  int wpair;\n  int hk2;\n  int krot;\n  int hintm;\n  int smi;\n  int xst;                     \n};\nconstexpr int PNF_MAXP = 256;   \nconstexpr int PNF_MAXM = 64;\n\nDEV void cp_async16(void* smem, const void* gmem) {\n  unsigned s = (unsigned)__cvta_generic_to_shared(smem);\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(s), "l"(gmem) : "memory");\n}\nDEV void cp_async_commit() { asm volatile("cp.async.commit_group;\\n" ::: "memory"); }\ntemplate <int N> DEV void cp_async_wait() { asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory"); }\n\nDEV void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n\nDEV uint32_t bmul2(uint32_t a, uint32_t b) {\n  uint32_t d;\n  asm("fma.rn.bf16x2 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));\n  return d;\n}\n\n \nDEV void make_scales(uint32_t two, bool fast, uint32_t& slo, uint32_t& shi) {\n  if (fast) {   \n    const uint32_t t0 = __byte_perm(two, 0u, 0x4040), t1 = __byte_perm(two, 0u, 0x4141);\n    slo = ((t0 & 0x007F007Fu) << 4) + 0x77807780u;\n    shi = ((t1 & 0x007F007Fu) << 4) + 0x77807780u;\n  } else {\n    uint32_t h2;\n    unsigned short t = (unsigned short)(two & 0xFFFFu);\n    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\\n" : "=r"(h2) : "h"(t));\n    __half2 hh = *reinterpret_cast<__half2*>(&h2);\n    float2 f = __half22float2(hh);\n    const float k = __int_as_float((119 + 127) << 23);\n    __nv_bfloat16 a = __float2bfloat16_rn(f.x * k);\n    __nv_bfloat16 b = __float2bfloat16_rn(f.y * k);\n    __nv_bfloat162 A = __halves2bfloat162(a, a), B = __halves2bfloat162(b, b);\n    slo = *reinterpret_cast<uint32_t*>(&A);\n    shi = *reinterpret_cast<uint32_t*>(&B);\n  }\n}\n\n \n \n \n \n \n \nDEV void dequant(uint32_t w, uint32_t slo, uint32_t shi, uint32_t* a) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t v = __funnelshift_l(w, w, 10);\n  const uint32_t r0 = w & M;\n  const uint32_t r1 = v & M;\n  const uint32_t r2 = (v << 3) & M;\n  const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & M;\n  a[0] = bmul2(r0, slo);\n  a[1] = bmul2(r1, shi);\n  a[2] = bmul2(r2, slo);\n  a[3] = bmul2(r3, shi);\n}\n\n \n \n \n \nDEV uint32_t make_scale2(uint32_t src, int odd) {\n  return __byte_perm(src, 0u, odd ? 0x4342 : 0x4140) * 16u + 0x77807780u;\n}\nDEV uint32_t bmul2_lo(uint32_t a, uint32_t s) {\n  uint32_t d;\n  asm("{\\n .reg .b16 l, h;\\n .reg .b32 t;\\n mov.b32 {l, h}, %2;\\n mov.b32 t, {l, l};\\n fma.rn.bf16x2 %0, %1, t, %3;\\n}\\n"\n      : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));\n  return d;\n}\nDEV uint32_t bmul2_hi(uint32_t a, uint32_t s) {\n  uint32_t d;\n  asm("{\\n .reg .b16 l, h;\\n .reg .b32 t;\\n mov.b32 {l, h}, %2;\\n mov.b32 t, {h, h};\\n fma.rn.bf16x2 %0, %1, t, %3;\\n}\\n"\n      : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));\n  return d;\n}\nDEV void dequant_s2(uint32_t w, uint32_t s2, uint32_t* a) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t v = __funnelshift_l(w, w, 10);\n  const uint32_t r0 = w & M;\n  const uint32_t r1 = v & M;\n  const uint32_t r2 = (v << 3) & M;\n  const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & M;\n  a[0] = bmul2_lo(r0, s2);\n  a[1] = bmul2_hi(r1, s2);\n  a[2] = bmul2_lo(r2, s2);\n  a[3] = bmul2_hi(r3, s2);\n}\n\nDEV void pdl_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\nDEV int ld_acquire_gpu(const int* a) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(a) : "memory");\n  return v;\n}\n\nDEV unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }\nDEV void mbar_init(uint64_t* bar, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(smem_u32(bar)), "r"(count) : "memory");\n}\nDEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");\n}\nDEV void mbar_arrive(uint64_t* bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(smem_u32(bar)) : "memory");\n}\nDEV void mbar_wait0(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n }\\n"\n      :: "r"(smem_u32(bar)), "r"(parity) : "memory");\n}\nDEV void mbar_wait_hint(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAITH_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\\n @!p bra WAITH_%=;\\n }\\n"\n      :: "r"(smem_u32(bar)), "r"(parity), "r"(1000000u) : "memory");\n}\nconstexpr bool hintw = false;\n#define mbar_wait(b, ph) (hintw ? mbar_wait_hint((b), (ph)) : mbar_wait0((b), (ph)))\nDEV void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n}\n\n \n \n \nDEV uint64_t l2_evict_first() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(q)); return q; }\nDEV uint64_t l2_evict_last() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\\n" : "=l"(q)); return q; }\nDEV void tma_load_h(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"\n               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");\n}\n\nconstexpr int UNIT = 9216;         \nconstexpr int UNIT4 = UNIT / 16;   \n \n \n \n \n \nconstexpr int U5B = 8896;\nconstexpr int S5H = 352;\n\ntemplate <int NW, int BT, int NS, int SU, int FU = 0>\nstruct __align__(16) SmemT {\n  uint4 wb[NS][NW / 4][SU][UNIT4];\n  __nv_bfloat16 x[NS][BT][SU * BK + 8];\n  uint64_t full[NS];\n  uint64_t empty[NS];\n  uint64_t pubf[2];            \n  uint64_t pube[2];            \n  int pub_e[2], pub_n[2];\n  int off[(FU ? 64 : MAXE) + 1];\n  int iend[FU ? 64 : MAXE];\n  int iend2[FU ? 64 : MAXE];\n  int4 qit[NS];                \n  unsigned char perm[64];     // queue position -> local expert (sorted order, <= 64 local experts)\n  int iendB[FU ? 64 : 1];    \n   \n  float rp[(FU && BT <= 16) ? PNF_MAXP : 1];\n  float rt[(FU && BT <= 16) ? PNF_MAXM : 1];\n  uint64_t rready;\n  // half items: partial tiles of warps 2-3, 2 buffers; only in the HK2 kernels, so the other fused\n  // kernels keep their smem size (and blocks per SM)\n  static constexpr bool HKR = FU && NW == 4 && BT <= 16;\n  float hred[HKR ? 2 : 1][HKR ? 2 : 1][HKR ? 128 : 1];\n};\n\nstruct Item { int e, rb, t0, nt; };\n\ntemplate <int BT>\nDEV Item decode_item(int item, const int* iend, const int* off, int nexp, int RB) {\n  int lo = 0, hi = nexp - 1;\n  while (lo < hi) { int mid = (lo + hi) >> 1; if (iend[mid] > item) hi = mid; else lo = mid + 1; }\n  const int e = lo;\n  const int base = e ? iend[e - 1] : 0;\n  const int r = item - base;\n  const int T = off[e + 1] - off[e];\n  const int ntb = (T + BT - 1) / BT;\n  Item it;\n  it.e = e;\n  it.rb = r / ntb;\n  const int tb = r - it.rb * ntb;\n  it.t0 = off[e] + tb * BT;\n  it.nt = min(BT, T - tb * BT);\n  return it;\n}\n\n \n \n \ntemplate <int BT>\nDEV int heavy_blocks(int T) {\n  if (T <= 0) return 0;\n  const int ntb = (T + BT - 1) / BT;\n  const int tail = T - (ntb - 1) * BT;\n  return (BT <= 8 || tail > 8) ? ntb : ntb - 1;\n}\n\ntemplate <int BT>\nDEV Item decode_any(int id, bool dyn, const int* iend, const int* iend2, const int* off, int nexp, int RB, const unsigned char* perm, bool srt) {\n  if (!dyn) return decode_item<BT>(id, iend, off, nexp, RB);\n  const int totH = iend[nexp - 1];\n  const bool heavy = id < totH;\n  const int* ie = heavy ? iend : iend2;\n  const int r0 = heavy ? id : id - totH;\n  int lo = 0, hi = nexp - 1;\n  while (lo < hi) { int mid = (lo + hi) >> 1; if (ie[mid] > r0) hi = mid; else lo = mid + 1; }\n  const int e = srt ? perm[lo] : lo;\n  const int r = r0 - (lo ? ie[lo - 1] : 0);\n  const int T = off[e + 1] - off[e];\n  const int ntb = (T + BT - 1) / BT;\n  const int nhb = srt ? ntb : heavy_blocks<BT>(T);\n  Item it;\n  it.e = e;\n  int tb;\n  if (heavy) { it.rb = r / nhb; tb = r - it.rb * nhb; }\n  else { it.rb = r; tb = ntb - 1; }\n  it.t0 = off[e] + tb * BT;\n  it.nt = min(BT, T - tb * BT);\n  return it;\n}\n\ntemplate <int NC> struct MinB { static constexpr int v = NC <= 2 ? 8 : ((16 / NC) > 0 ? (16 / NC) : 1); };\n\n \ntemplate <int NC, int BT> struct MinBB { static constexpr int v = (BT > 16 && NC <= 4) ? 2 : MinB<NC>::v; };\n \n \ntemplate <int MODE, int NC, int BT> struct MinBM { static constexpr int v = MODE == 3 ? 2 : MinBB<NC, BT>::v; };\n\n \n \n \n \n \n \n \n \n \n \ntemplate <int MODE, bool DYN, int BT> struct PubW { static constexpr int v = ((MODE == 1 || MODE == 3) && DYN && BT <= 16) ? 1 : 0; };\n\ntemplate <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F = false, bool FDIV = false>\n__global__ void __launch_bounds__((NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, MinBM<MODE, NW / RPW, BT>::v) gemm_kernel(GemmParams p) {\n  static_assert(NW % 4 == 0 && BT <= 64 && KST % SU == 0 && NW % RPW == 0, "config");\n   \n   \n   \n   \n   \n   \n   \n  constexpr bool FUSED = MODE == 3;\n  static_assert(!FUSED || (DYN && ((BT <= 8 && RPW == 1) || (BT == 16 && RPW == 1) || (BT == 32 && RPW == 2))), "fused config");\n  constexpr bool S5 = FUSED && FAST == 2;\n  // cu-moe-tail 005 HK2: the down queue\'s last half grid of items run as 32-row half items, two K-stages\n  // per ring slot (stage 2j in tile positions 0-1, 2j+1 in 2-3; x rows [0, HB) / [HB, BT)), so only\n  // items of <= HB tokens; warps 2-3 hand their partial tiles to warps 0-1 through hred\n  constexpr bool HK2 = FUSED && NW == 4 && RPW == 1 && (BT == 8 || BT == 16);\n  constexpr int HB = BT / 2;\n  static_assert(!S5 || (NW == 4 && RPW == 1 && (BT == 8 || BT == 16)), "s5 config");\n  constexpr int UB = S5 ? U5B : UNIT;     \n  constexpr int UQ = UB / 16;\n  const bool wpr = SU == 1 && (NW % 8) == 0 && UB == UNIT && p.wpair != 0;             \n  constexpr int NCW = NW / RPW;           \n  using S = SmemT<NW, BT, NS, SU, (FUSED ? 1 : 0)>;\n  extern __shared__ __align__(16) unsigned char smem_raw[];\n  S& sm = *reinterpret_cast<S*>(smem_raw);\n  constexpr int PUB = PubW<MODE, DYN, BT>::v;\n  constexpr int NT = (NCW + 1 + PUB) * 32;\n  constexpr int NG = BT / 8;\n  constexpr int NACC = NG > 2 ? 1 : (NG * RPW == 1 ? 4 : 2);\n  constexpr int NKS = KST / SU;           \n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const bool hintw = (p.hintm >> (warp < NCW ? 2 : (warp == NCW ? 1 : 0))) & 1;\n  const int nexp = p.nexp;\n  const int RB = p.RT / NW;\n  const int RG = p.RT / 4;\n\n  if (tid == NCW * 32) {   \n    for (int i = 0; i < NS; ++i) { mbar_init(&sm.full[i], 1); mbar_init(&sm.empty[i], NCW); }\n    if (PUB) for (int i = 0; i < 2; ++i) { mbar_init(&sm.pubf[i], NCW); mbar_init(&sm.pube[i], 1); }\n    mbar_init(&sm.rready, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  // bs 1, gate/up (static order): the token\'s local experts come straight from topk_ids (an input),\n   \n   \n   \n   \n   \n   \n   \n  int pf = 0, pf_nt = 0;   \n  if constexpr (MODE == 1 && !DYN) {\n    if (p.M == 1 && warp == NCW) {\n      const unsigned FULL = 0xffffffffu;\n      int le = -1;\n      if (lane < p.topk) { const int v = __ldg(p.ids + lane) - p.e0; if (v >= 0 && v < nexp) le = v; }\n      bool first = le >= 0;\n      for (int j = 0; j < p.topk; ++j) { const int o = __shfl_sync(FULL, le, j); if (j < lane && o == le) first = false; }\n      int below = 0, cnt = 0, dist_below = 0;\n      for (int j = 0; j < p.topk; ++j) {\n        const int o = __shfl_sync(FULL, le, j);\n        const bool f = __shfl_sync(FULL, first, j);\n        if (le >= 0 && o >= 0) {\n          if (o == le) ++cnt;\n          if (o < le) { ++below; if (f) ++dist_below; }\n        }\n      }\n      const int nact = __popc(__ballot_sync(FULL, first));\n      const bool big = __ballot_sync(FULL, cnt > BT) != 0u;\n      const int item = (int)blockIdx.x;\n      if (!big && item < nact * RB) {\n        const int k = item / RB, rb = item - k * RB;\n        const unsigned m = __ballot_sync(FULL, first && dist_below == k);\n        const int src = __ffs(m) - 1;\n        const int e = __shfl_sync(FULL, le, src);\n        const int nt = __shfl_sync(FULL, cnt, src);\n        const unsigned char* wsrc =\n            reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + e) * RG + (size_t)rb * (NW / 4)) * KST * UNIT;\n        pf = NS < NKS ? NS : NKS;\n        pf_nt = nt;\n        if (lane == 0) {\n          for (int k2 = 0; k2 < pf; ++k2) {\n            uint64_t* bar = &sm.full[k2];\n            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4)\n              tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + k2 * SU) * UNIT, SU * UNIT, bar);\n          }\n        }\n      }\n    }\n  }\n   \n   \n   \n   \n  int pf3 = 0, pe3 = 0, prb3 = 0, pt03 = 0, pnt3 = 0;\n  if constexpr (FUSED) {\n    if (p.fuse_final & 262144) {   \n      for (int e = tid; e < nexp; e += NT) sm.iend2[e] = 0;   \n      __syncthreads();\n      const int MK = p.M * p.topk;\n      for (int i = tid; i < MK; i += NT) {\n        const int v = __ldg(p.ids + i) - p.e0;\n        if (v >= 0 && v < nexp) atomicAdd(&sm.iend2[v], 1);\n      }\n      __syncthreads();\n    }\n    if ((p.fuse_final & 262144) && warp == NCW) {\n      const unsigned FULL = 0xffffffffu;\n      const int per = (nexp + 31) >> 5, base = lane * per;\n      int sI = 0, sT = 0;\n      for (int k = 0; k < per; ++k) {\n        const int e = base + k;\n        if (e < nexp) { const int T = sm.iend2[e]; sI += RB * ((T + BT - 1) / BT); sT += T; }\n      }\n      int iI = sI, iT = sT;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int a = __shfl_up_sync(FULL, iI, d), b2 = __shfl_up_sync(FULL, iT, d);\n        if (lane >= d) { iI += a; iT += b2; }\n      }\n      const int tot0p = __shfl_sync(FULL, iI, 31);\n      const int b = (int)blockIdx.x;\n      if (b < tot0p) {\n        const unsigned m = __ballot_sync(FULL, iI - sI <= b && b < iI);\n        const int src = __ffs(m) - 1;\n        int fe = 0, frb = 0, ft0 = 0, fnt = 0;\n        if (lane == src) {\n          int r = iI - sI, t = iT - sT;\n          for (int k = 0; k < per; ++k) {\n            const int e = base + k;\n            if (e >= nexp) break;\n            const int T = sm.iend2[e];\n            const int ntb = (T + BT - 1) / BT, ni = RB * ntb;\n            if (b < r + ni) {\n              const int loc = b - r;\n              const int rb = loc / ntb, tb = loc - rb * ntb;\n              fe = e; frb = rb; ft0 = t + tb * BT; fnt = min(BT, T - tb * BT);\n              break;\n            }\n            r += ni; t += T;\n          }\n        }\n        pe3 = __shfl_sync(FULL, fe, src); prb3 = __shfl_sync(FULL, frb, src);\n        pt03 = __shfl_sync(FULL, ft0, src); pnt3 = __shfl_sync(FULL, fnt, src);\n        pf3 = (p.fuse_final & 524288) ? 1 : (NS < NKS ? NS : NKS);\n        if (lane == 0) {\n          const unsigned char* wsrc =\n              reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + pe3) * RG + (size_t)prb3 * (NW / 4)) * KST * UB;\n          sm.qit[0] = make_int4(pe3, prb3, pt03, pnt3);   \n          const int nu = (p.fuse_final & 1048576) ? SU / 2 : SU;   \n          const int kr3 = p.krot == 1 ? prb3 : (p.krot == 2 ? prb3 + 3 * (pt03 / BT) : 0);\n          for (int k2 = 0; k2 < pf3; ++k2) {\n            const int kq = (k2 + kr3) & (NKS - 1);\n            uint64_t* bar = &sm.full[k2];\n            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + pnt3 * SU * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4)\n              { if (wpr && nu == SU) { if (!(w4 & 1)) tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UB, 2 * UB, bar); }\n                else tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UB, nu * UB, bar); }\n          }\n        }\n        __syncwarp();\n      }\n    }\n  }\n   \n   \n   \n  if (MODE != 2) pdl_wait();\n  pdl_trigger();\n  if constexpr (MODE == 1 && !DYN) {\n     \n     \n    if (pf > 0 && warp == NCW && lane == 0)\n      for (int k2 = 0; k2 < pf; ++k2)\n        for (int r = 0; r < pf_nt; ++r) tma_load(&sm.x[k2][r][0], p.act + k2 * SU * BK, SU * BK * 2, &sm.full[k2]);\n  }\n   \n   \n  int qid0 = 0;\n  if (FUSED && (p.fuse_final & 8192) && !(p.fuse_final & 262144) && warp == NCW && lane == 0) qid0 = atomicAdd(p.qctr, 1);\n  for (int i = tid; i <= nexp; i += NT) sm.off[i] = __ldcg(p.offsets + i);\n  __syncthreads();\n  // sorted (queue only, <= 64 local experts): experts in descending token count (longest first, so the\n  // small experts\' cheap items fill the tail), and every token block of one (expert, row block) adjacent\n   \n  const bool srt = DYN && p.sorted && nexp <= 64;\n  if (warp == 0) {\n    const int per = (nexp + 31) >> 5;\n    const int base = lane * per;\n    int sum = 0;\n    constexpr bool dyn = DYN;\n    int sum2 = 0;\n    if (srt) {\n      for (int k = 0; k < per; ++k) {\n        const int e = base + k;\n        if (e < nexp) {\n          const int T = sm.off[e + 1] - sm.off[e];\n          int rank = 0;\n          for (int e2 = 0; e2 < nexp; ++e2) {\n            const int T2 = sm.off[e2 + 1] - sm.off[e2];\n            rank += (T2 > T) || (T2 == T && e2 < e);\n          }\n          sm.perm[rank] = (unsigned char)e;\n        }\n      }\n      __syncwarp();\n    }\n    for (int k = 0; k < per; ++k) {\n      const int pos = base + k;\n      if (pos < nexp) {\n        const int e = srt ? sm.perm[pos] : pos;\n        const int T = sm.off[e + 1] - sm.off[e];\n        const int nb = T > 0 ? (T + BT - 1) / BT : 0, nh = (dyn && !srt && !(MODE == 3 && BT == 16)) ? heavy_blocks<BT>(T) : nb;\n        sum += RB * nh; sum2 += RB * (nb - nh);\n      }\n    }\n    int inc = sum, inc2 = sum2;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(0xffffffffu, inc, d), v2 = __shfl_up_sync(0xffffffffu, inc2, d);\n      if (lane >= d) { inc += v; inc2 += v2; }\n    }\n    int run = inc - sum, run2 = inc2 - sum2;\n    for (int k = 0; k < per; ++k) {\n      const int pos = base + k;\n      if (pos < nexp) {\n        const int e = srt ? sm.perm[pos] : pos;\n        const int T = sm.off[e + 1] - sm.off[e];\n        const int nb = T > 0 ? (T + BT - 1) / BT : 0, nh = (dyn && !srt && !(MODE == 3 && BT == 16)) ? heavy_blocks<BT>(T) : nb;\n        run += RB * nh; run2 += RB * (nb - nh);\n        sm.iend[pos] = run; sm.iend2[pos] = run2;\n        if constexpr (FUSED) sm.iendB[pos] = (run / RB) * (p.RT2 / NW);   \n      }\n    }\n    if constexpr (MODE == 2 && DYN) {\n      // cc-moe-007: down items of experts with 1..16 tokens (the sorted queue\'s suffix), for the half-item tail\n      int c16 = 0;\n      for (int k = 0; k < per; ++k) {\n        const int e = base + k;\n        if (e < nexp) { const int T = sm.off[e + 1] - sm.off[e]; c16 += (T >= 1 && T <= 16) ? 1 : 0; }\n      }\n      c16 = __reduce_add_sync(0xffffffffu, c16);\n      if (lane == 0) sm.iendB[0] = RB * c16;\n    }\n  }\n  __syncthreads();\n  constexpr bool dyn = DYN;\n  // 039: bs-1 down (static order): when twice the items still fit in one wave (2 local experts: 256\n   \n   \n   \n   \n  constexpr bool KSP = MODE == 2 && !DYN && NG == 1 && (NKS % 2) == 0;\n  const int total0 = sm.iend[nexp - 1] + sm.iend2[nexp - 1];\n  const int ksh = (KSP && p.ksplit && 2 * total0 <= (int)gridDim.x && total0 * NW <= KCNT) ? 1 : 0;\n  const int nks = NKS >> ksh;             \n  const int total = total0 << ksh;\n   \n  // experts with <= 16 tokens) run as two 64-row half items each. A half item\'s slot holds two\n   \n   \n   \n  constexpr bool HALF = MODE == 2 && DYN && FAST && NW == 8 && RPW == 2 && SU == 1 && BT >= 32 && (KST % 2) == 0;\n  int hsplit = 0;\n  if constexpr (HALF) {\n    if (srt && (p.fuse_final & (8388608 | 16777216)))\n      hsplit = min(sm.iendB[0], (p.fuse_final & 16777216) ? total : min(total, (int)gridDim.x));\n  }\n  const int hbase = total - hsplit;   \n  const int totalq = total + hsplit;\n  if (!FUSED && (int)blockIdx.x >= totalq) {\n     \n    if (MODE == 2) pdl_wait();\n    return;\n  }\n  const int nmy = (total - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;\n  const int nst = nmy * nks;   \n\n  if (PUB && warp == NCW + 1) {\n    if constexpr (FUSED && BT <= 16) {\n      if (p.xss) {\n         \n         \n        const int P = sm.off[nexp];\n        int tk[PNF_MAXP / 32];\n#pragma unroll\n        for (int j = 0; j < PNF_MAXP / 32; ++j) { const int i = lane + 32 * j; tk[j] = i < P ? __ldcg(p.pair_token + i) : 0; }\n#pragma unroll\n        for (int j = 0; j < PNF_MAXM / 32; ++j) {\n          const int t = lane + 32 * j;\n          if (t < p.M) sm.rt[t] = rsqrtf(__ldcg(p.xss + (size_t)t * p.xst) * (1.f / (float)KD) + p.xeps);\n        }\n        __syncwarp();\n#pragma unroll\n        for (int j = 0; j < PNF_MAXP / 32; ++j) { const int i = lane + 32 * j; if (i < P) sm.rp[i] = sm.rt[tk[j]]; }\n        __syncwarp();\n        if (lane == 0) mbar_arrive(&sm.rready);\n      }\n    }\n     \n     \n     \n     \n    if (p.gdone && lane == 0) {\n      for (int k = 0;; ++k) {\n        const int sl = k & 1;\n        mbar_wait(&sm.pubf[sl], (uint32_t)((k >> 1) & 1));\n        const int e = sm.pub_e[sl], n = sm.pub_n[sl];\n        if (e < 0) break;\n        asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");\n        atomicAdd(p.gdone + e, n);\n        mbar_arrive(&sm.pube[sl]);\n      }\n    }\n    return;\n  }\n\n  if (!DYN && warp == NCW) {\n     \n    int ks = 0, slot = 0, li = 0, nt = 0, kb = 0;\n    const unsigned char* wsrc = nullptr;\n    const __nv_bfloat16* xsrc = nullptr;\n    const int pre = (MODE == 2) ? (nst < NS ? nst : NS) : pf;   \n    if (MODE == 2) {\n       \n      for (int s = 0; s < pre; ++s) {\n        if (ks == 0) {\n          const int id = (int)blockIdx.x + li * (int)gridDim.x;\n          const Item it = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);\n          wsrc = reinterpret_cast<const unsigned char*>(p.wq) +\n                 ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;\n          nt = it.nt;\n          kb = (id & ksh) * nks;\n        }\n        if (lane == 0) {\n          uint64_t* bar = &sm.full[slot];\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4)\n            tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + (kb + ks) * SU) * UNIT, SU * UNIT, bar);\n        }\n        if (++ks == nks) { ks = 0; ++li; }\n        if (++slot == NS) slot = 0;\n      }\n      pdl_wait();\n      ks = 0; slot = 0; li = 0;\n    }\n    for (int s = 0; s < nst; ++s) {\n      if (ks == 0) {\n        const int id = (int)blockIdx.x + li * (int)gridDim.x;\n        const Item it = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);\n        wsrc = reinterpret_cast<const unsigned char*>(p.wq) +\n               ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;\n        nt = it.nt;\n        kb = (id & ksh) * nks;\n        int row = 0;\n        if (lane < it.nt) row = (MODE == 1) ? p.pair_token[it.t0 + lane] : (it.t0 + lane);\n        xsrc = p.act + (size_t)row * KD;\n      }\n      if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n      uint64_t* bar = &sm.full[slot];\n      if (lane == 0 && s >= pre) {\n        mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n        for (int w4 = 0; w4 < NW / 4; ++w4)\n          tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + (kb + ks) * SU) * UNIT, SU * UNIT, bar);\n      }\n      if (lane < nt && (MODE == 2 || s >= pre)) tma_load(&sm.x[slot][lane][0], xsrc + (kb + ks) * SU * BK, SU * BK * 2, bar);\n      if (++ks == nks) { ks = 0; ++li; }\n      if (++slot == NS) slot = 0;\n    }\n    return;\n  }\n\n  if (FUSED && warp == NCW) {\n     \n    const unsigned FULL = 0xffffffffu;\n    const int RB2 = p.RT2 / NW, RG2 = p.RT2 / 4;\n    const int tot0 = total, tot1 = sm.iendB[nexp - 1];\n    const int L = (HK2 && p.hk2) ? min(tot1, (int)gridDim.x >> 1) : 0;\n    const int tot1h = tot1 + L;\n    int slot = 0, s = 0, ph = 0;\n    const bool pre = (p.fuse_final & 262144) != 0;   \n     \n     \n    const bool l2h = BT == 32 && p.l2h != 0;\n    uint64_t pol_first = 0, pol_last = 0;\n    if constexpr (BT == 32) { pol_first = l2_evict_first(); pol_last = l2_evict_last(); }\n    auto take = [&](int qi) -> int {\n      int v = 0;\n      if (lane == 0) v = atomicAdd(p.qctr + qi, 1);\n      v = __shfl_sync(FULL, v, 0);\n      return (pre && qi == 0) ? v + (int)gridDim.x : v;\n    };\n     \n     \n    // exactly; more than 32 experts, or light items (BT 32 unsorted), keep decode_any.\n    const bool qb = nexp <= 32 && (BT <= 16 || srt);  // 058: fused BT 16 queues every block as heavy\n    auto lookup = [&](int q, int phase) -> Item {\n      if (!qb) {\n        return phase ? decode_any<BT>(q, true, sm.iendB, sm.iend2, sm.off, nexp, RB2, sm.perm, srt)\n                     : decode_any<BT>(q, true, sm.iend, sm.iend2, sm.off, nexp, RB, sm.perm, srt);\n      }\n      int e = 0, o = 0, t = 0, lo = 0, hi = 0;\n      if (lane < nexp) {\n        const int* ends = phase ? sm.iendB : sm.iend;\n        e = srt ? (int)sm.perm[lane] : lane;\n        o = sm.off[e]; t = sm.off[e + 1] - o;\n        lo = lane ? ends[lane - 1] : 0; hi = ends[lane];\n      }\n      const unsigned hits = __ballot_sync(FULL, lane < nexp && lo <= q && q < hi);\n      const int owner = __ffs(hits) - 1;\n      e = __shfl_sync(FULL, e, owner); o = __shfl_sync(FULL, o, owner);\n      t = __shfl_sync(FULL, t, owner); lo = __shfl_sync(FULL, lo, owner);\n      const int ntb = (t + BT - 1) / BT;\n      const int r = q - lo, rb = r / ntb, tb = r - rb * ntb;\n      return Item{e, rb, o + tb * BT, min(BT, t - tb * BT)};\n    };\n    int id = pre ? (int)blockIdx.x : ((p.fuse_final & 8192) ? __shfl_sync(FULL, qid0, 0) : take(0));\n    if (id >= tot0) { ph = 1; id = take(1); }\n    int e_ready = -1;\n    while (id < (ph ? tot1h : tot0)) {\n      int hid = id, hfl = 0;  // hfl 1 / 2 = rows 0-31 / 32-63 of down item hid\n      if (HK2 && ph && id >= tot1 - L) { const int h = id - (tot1 - L); hid = tot1 - L + (h >> 1); hfl = 1 + (h & 1); }\n      const Item it = lookup(ph ? hid : id, ph);\n      if (HK2 && hfl && it.nt > HB) {  // two stages of x for > HB tokens do not fit a slot: run it whole once\n        if (hfl == 2) { id = take(1); continue; }\n        hfl = 0;\n      }\n      const bool wfirst = l2h && (sm.off[it.e + 1] - sm.off[it.e]) <= BT;\n      const unsigned char* wsrc = ph\n          ? reinterpret_cast<const unsigned char*>(p.wq2) + ((size_t)(p.e0 + it.e) * RG2 + (size_t)it.rb * (NW / 4)) * KST * UB\n          : reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UB;\n      if (ph && it.e != e_ready) {\n         \n        const int need = p.rt1 * (sm.off[it.e + 1] - sm.off[it.e]);\n        const int* gp = p.gdone + it.e;\n        int spins = 0;\n        while (ld_acquire_gpu(gp) < need) {\n          __nanosleep(64);\n          if (++spins > (1 << 24)) __trap();   \n        }\n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n        e_ready = it.e;\n      }\n      int row = 0;\n      const int xt = hfl ? (lane & (HB - 1)) : lane;\n      const bool xl = hfl ? (lane < BT && xt < it.nt) : (lane < it.nt);\n      if (xl) row = ph ? (it.t0 + xt) : p.pair_token[it.t0 + lane];\n      const __nv_bfloat16* xsrc = (ph ? (const __nv_bfloat16*)p.inter : p.act) + (size_t)row * KD;\n      const int nt = it.nt;\n      // cc-moe 203: items of one token block start at different K stages, so the CTAs sharing its x rows\n      // don\'t all read the same lines at once (same stages summed, in another order)\n      const int kr = p.krot == 1 ? it.rb : (p.krot == 2 ? it.rb + 3 * (it.t0 / BT) : 0);\n      int nxt = 0, nph = ph;\n      if (pf3 && s == 0 && (ph || it.e != pe3 || it.rb != prb3 || it.t0 != pt03 || it.nt != pnt3)) __trap();   \n      if (HK2 && hfl) {\n        const int hb = hfl - 1;\n        for (int ks = 0; ks < NKS / 2; ++ks) {\n          if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n          const int kp = (ks + kr) & (NKS / 2 - 1);\n          uint64_t* bar = &sm.full[slot];\n          if (lane == 0) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16) | (hfl << 17), it.rb, it.t0, it.nt);\n            mbar_expect_tx(bar, (uint32_t)(SU * UB + 2 * nt * (p.smi ? SU * BK + 8 : SU * BK) * 2));\n          }\n          __syncwarp();\n          if (lane < 4 * SU) {  // lane = (stage kk, unit u, codes | scales) of the half\'s two tiles\n            const int kk = lane / (2 * SU), u = (lane >> 1) % SU;\n            const unsigned char* us = wsrc + (size_t)((2 * kp + kk) * SU + u) * UB;\n            if constexpr (S5) {\n              uint4* ud = &sm.wb[slot][0][0][0] + u * UQ;\n              if (lane & 1) tma_load(ud + 512 + kk * (S5H / 16), us + 8192 + hb * S5H, S5H, bar);\n              else tma_load(ud + kk * 256, us + hb * 4096, 4096, bar);\n            } else {\n              if (lane & 1) tma_load(&sm.wb[slot][0][u][512 + kk * 32], us + 8192 + hb * 512, 512, bar);\n              else tma_load(&sm.wb[slot][0][u][kk * 256], us + hb * 4096, 4096, bar);\n            }\n          }\n          if (p.smi) {\n            if (lane == 0 || lane == HB) tma_load(&sm.x[slot][lane][0], p.inter + ((size_t)(2 * kp + lane / HB) * (p.M * p.topk) + it.t0) * (SU * BK + 8), nt * (SU * BK + 8) * 2, bar);\n          } else if (xl) tma_load(&sm.x[slot][lane][0], xsrc + (2 * kp + lane / HB) * SU * BK, SU * BK * 2, bar);\n          if (ks == NKS / 2 - 1) nxt = take(1);\n          ++s;\n          if (++slot == NS) slot = 0;\n        }\n        id = nxt;\n        continue;\n      }\n      for (int ks = 0; ks < NKS; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n        const int kq = (ks + kr) & (NKS - 1);\n        uint64_t* bar = &sm.full[slot];\n        if (lane == 0 && s < pf3 && (p.fuse_final & 1048576)) {   \n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4)\n            { if (wpr) { if (!(w4 & 1)) tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UB, 2 * UB, bar); }\n              else tma_load(&sm.wb[slot][w4][0][0] + (SU / 2) * UQ, wsrc + ((size_t)w4 * KST + kq * SU + SU / 2) * UB, (SU - SU / 2) * UB, bar); }\n        }\n        if (lane == 0 && s >= pf3) {   \n          if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16), it.rb, it.t0, it.nt);\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * ((ph && p.smi) ? SU * BK + 8 : SU * BK) * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wpr) {\n              if (!(w4 & 1)) {\n                if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UB, 2 * UB, bar, pol_first);\n                else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UB, 2 * UB, bar);\n              }\n            }\n            else if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UB, SU * UB, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UB, SU * UB, bar);\n          }\n        }\n        if (ph && p.smi) {\n          if (lane == 0) tma_load(&sm.x[slot][0][0], p.inter + ((size_t)(kq) * (p.M * p.topk) + it.t0) * (SU * BK + 8), nt * (SU * BK + 8) * 2, bar);\n        } else if (lane < nt) {\n          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);\n          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);\n        }\n        if (ks == NKS - 1) {\n          nxt = take(ph);\n          if (!ph && nxt >= tot0) { nph = 1; nxt = take(1); }\n        }\n        ++s;\n        if (++slot == NS) slot = 0;\n      }\n      id = nxt; ph = nph;\n    }\n    if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n    if (lane == 0) { sm.qit[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&sm.full[slot]); }\n    return;\n  }\n\n  if (!FUSED && DYN && warp == NCW) {\n    // ---------------- producer ----------------\n    int slot = 0, s = 0, li = 0;\n    auto next_id = [&]() -> int {\n      if (!dyn) return (int)blockIdx.x + (li++) * (int)gridDim.x;\n      int v = 0;\n      if (lane == 0) v = atomicAdd(p.qctr + (MODE - 1), 1);\n      return __shfl_sync(0xffffffffu, v, 0);\n    };\n    int id = next_id();\n    Item it = {0, 0, 0, 0};\n    const unsigned char* wsrc = nullptr;\n    const bool l2h = p.l2h != 0;\n    const uint64_t pol_first = l2_evict_first(), pol_last = l2_evict_last();\n    bool wfirst = false;   \n    int hh = 0;           // cc-moe-007: 0 = whole item, 1 / 2 = row half 0 / 1 (two K-stages per slot)\n    // cc-layer-098 (MoE lane 039-v2e): with the sorted queue, gate/up (f & 2^27) and down (f & 2^21) map\n    // queue ids onto both ends of the whole-item region; gate/up with f & 2^17 keeps its last grid of\n    // items (half a grid with f & 2^15) in sorted order.\n    const bool two_e = dyn && srt && ((MODE == 1 && (p.fuse_final & 134217728)) || (MODE == 2 && (p.fuse_final & 2097152)));\n    const int nwhole = HALF ? hbase : totalq - ((MODE == 1 && (p.fuse_final & 131072))\n        ? min(totalq, (int)gridDim.x >> ((p.fuse_final >> 15) & 1)) : 0);\n    auto set_item = [&]() {\n      int bid = id;\n      hh = 0;\n      if (HALF && id >= hbase) { const int k = id - hbase; bid = hbase + (k >> 1); hh = 1 + (k & 1); }\n      else if (two_e && id < nwhole) bid = (id & 1) ? nwhole - 1 - (id >> 1) : (id >> 1);\n      it = decode_any<BT>(bid, dyn, sm.iend, sm.iend2, sm.off, nexp, RB, sm.perm, srt);\n      wsrc = reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;\n      if (hh) wsrc += (size_t)(hh - 1) * (wpr ? 1 : KST) * UNIT;\n      wfirst = l2h && (sm.off[it.e + 1] - sm.off[it.e]) <= BT;\n    };\n    if (id < totalq) set_item();\n    int pre = 0;\n    if (MODE == 2) {\n       \n      if (id < totalq && !hh) {\n        pre = NS < NKS ? NS : NKS;\n        if (lane == 0) {\n          sm.qit[0] = make_int4(it.e, it.rb, it.t0, it.nt);\n          const int krp = p.krot == 1 ? it.rb : (p.krot == 2 ? it.rb + 3 * (it.t0 / BT) : 0);\n          for (int k = 0; k < pre; ++k) {\n            const int kq = (k + krp) & (NKS - 1);\n            uint64_t* bar = &sm.full[k];\n            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + it.nt * SU * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4) {\n              if (wpr) {\n                if (!(w4 & 1)) {\n                  if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UNIT, 2 * UNIT, bar, pol_first);\n                  else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UNIT, 2 * UNIT, bar);\n                }\n              }\n              else if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UNIT, SU * UNIT, bar, pol_first);\n              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UNIT, SU * UNIT, bar);\n            }\n          }\n        }\n      }\n      // down reads gate/up\'s inter only after gate/up has fully finished (forward() / experts() pass\n       \n      pdl_wait();\n    }\n    int e_ready = -1;\n    while (id < totalq) {\n      if (MODE == 2 && p.gdone && it.e != e_ready) {\n        const int need = p.rt1 * (sm.off[it.e + 1] - sm.off[it.e]);\n        const int* gp = p.gdone + it.e;\n        while (ld_acquire_gpu(gp) < need) __nanosleep(64);\n         \n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n        e_ready = it.e;   \n      }\n      int row = 0, row2 = 0;\n      if (lane < it.nt) row = (MODE == 1) ? p.pair_token[it.t0 + lane] : (it.t0 + lane);\n      if (BT > 32 && lane + 32 < it.nt) row2 = (MODE == 1) ? p.pair_token[it.t0 + lane + 32] : (it.t0 + lane + 32);\n      const __nv_bfloat16* xsrc = p.act + (size_t)row * KD;\n      const __nv_bfloat16* xsrc2 = p.act + (size_t)row2 * KD;\n      const int nt = it.nt;\n      int nxt = totalq;\n      const int nsl = hh ? NKS / 2 : NKS;   \n      const int kr = p.krot == 1 ? it.rb : (p.krot == 2 ? it.rb + 3 * (it.t0 / BT) : 0);\n      for (int ks = 0; ks < nsl; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n        const int kq = (ks + kr) & (NKS - 1), kp = (ks + kr) & (NKS / 2 - 1);\n        uint64_t* bar = &sm.full[slot];\n        if (HALF && hh) {\n           \n          if (lane == 0) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (hh << 16), it.rb, it.t0, it.nt);\n            mbar_expect_tx(bar, (uint32_t)(2 * UNIT + 2 * nt * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < 2; ++w4) {\n              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * kp + w4) * (wpr ? 2 : 1) * UNIT, UNIT, bar, pol_first);\n              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * kp + w4) * (wpr ? 2 : 1) * UNIT, UNIT, bar);\n            }\n          }\n          if (lane < nt) {\n#pragma unroll\n            for (int h2 = 0; h2 < 2; ++h2) {\n              if (l2h) tma_load_h(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * kp + h2) * BK, BK * 2, bar, pol_last);\n              else tma_load(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * kp + h2) * BK, BK * 2, bar);\n            }\n          }\n        } else {\n        if (lane == 0 && s >= pre) {\n          if (ks == 0) sm.qit[slot] = make_int4(it.e, it.rb, it.t0, it.nt);\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wpr) {\n              if (!(w4 & 1)) {\n                if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UNIT, 2 * UNIT, bar, pol_first);\n                else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UNIT, 2 * UNIT, bar);\n              }\n            }\n            else if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UNIT, SU * UNIT, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UNIT, SU * UNIT, bar);\n          }\n        }\n        if (lane < nt) {\n          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);\n          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);\n        }\n        if (BT > 32 && lane + 32 < nt) tma_load(&sm.x[slot][lane + 32][0], xsrc2 + kq * SU * BK, SU * BK * 2, bar);\n        }\n        if (ks == nsl - 1) nxt = next_id();\n        ++s;\n        if (++slot == NS) slot = 0;\n      }\n      id = nxt;\n      if (id < totalq) set_item();\n    }\n     \n    if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n    if (lane == 0) { sm.qit[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&sm.full[slot]); }\n    return;\n  }\n\n  // ---------------- consumers ----------------\n  const int g = lane >> 2, q = lane & 3;\n  const int s5li = (warp & 1) * 32 + lane;   \n  const int s5cw = s5li / 3, s5cs = 5 * (s5li - 3 * s5cw);\n  float acc[RPW][NACC][NG][4];\n  Item cur = {0, 0, 0, 0};\n  int cph = 0;   \n  int hk = 0, xg = g;  // HK2: half item (1 / 2) | partial-tile buffer << 2; this lane\'s x row\n  int chh = 0;   \n  int slot = 0, ks = 0, li = 0, kpart = 0, citem = 0;\n  uint32_t phase = 0;\n  bool rrdy = false;   \n  int pk = 0;   \n  auto hand_off = [&](int e, int n) {\n    const int sl = pk & 1;\n    if (warp == 0) {\n      if (pk >= 2) mbar_wait(&sm.pube[sl], (uint32_t)(((pk >> 1) - 1) & 1));\n      if (lane == 0) { sm.pub_e[sl] = e; sm.pub_n[sl] = n; }\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(&sm.pubf[sl]);\n    ++pk;\n  };\n  for (int s = 0;; ++s) {\n    if constexpr (DYN) mbar_wait(&sm.full[slot], phase);\n    else if (s >= nst) break;\n    if (ks == 0) {\n      if constexpr (DYN) {\n        const int4 v = sm.qit[slot];   \n        if (v.x < 0) {\n          if constexpr (PUB) { if (p.gdone) hand_off(-1, 0); }\n          break;\n        }\n        cur.e = v.x & 0xFFFF; cur.rb = v.y; cur.t0 = v.z; cur.nt = v.w;\n        cph = FUSED ? ((v.x >> 16) & 1) : 0;\n        chh = HALF ? (v.x >> 16) : 0;\n        if constexpr (HK2) {\n          hk = (hk & 4) | ((v.x >> 17) & 3);\n          xg = (hk & 3) ? ((warp >> 1) * HB + (g & (HB - 1))) : g;\n        }\n      } else {\n        const int id = (int)blockIdx.x + li * (int)gridDim.x;\n        cur = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);\n        kpart = id & ksh;\n        citem = id >> ksh;\n      }\n#pragma unroll\n      for (int r = 0; r < RPW; ++r)\n#pragma unroll\n        for (int a = 0; a < NACC; ++a)\n#pragma unroll\n          for (int tg = 0; tg < NG; ++tg) { acc[r][a][tg][0] = acc[r][a][tg][1] = acc[r][a][tg][2] = acc[r][a][tg][3] = 0.f; }\n    }\n    const int ng = (cur.nt + 7) >> 3;\n    if constexpr (!DYN) mbar_wait(&sm.full[slot], phase);\n     \n     \n    auto stage = [&](auto ngc) {\n      constexpr int NGA = decltype(ngc)::value;\n#pragma unroll\n      for (int u = 0; u < SU; ++u) {\n        uint2 sv[RPW];\n        uint32_t s5a = 0, s5c = 0, s5d = 0;\n        if constexpr (S5) {\n          const uint32_t* sb = reinterpret_cast<const uint32_t*>(&sm.wb[slot][0][0][0] + u * UQ + 512) + (warp >> 1) * (S5H / 4);\n          s5a = sb[s5li];\n          s5c = sb[64 + s5cw] >> s5cs;\n          s5d = sb[86 + (warp & 1)];\n        } else {\n#pragma unroll\n          for (int r = 0; r < RPW; ++r) {\n            const int ti = warp * RPW + r;\n            sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][ti >> 2][u][0] + 512)[(ti & 3) * 32 + lane];\n          }\n        }\n#pragma unroll\n        for (int cc = 0; cc < CPS; ++cc) {\n          uint32_t b[NGA][8];\n#pragma unroll\n          for (int tg = 0; tg < NGA; ++tg) {\n            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][tg * 8 + (HK2 ? xg : g)][u * BK + cc * 64 + q * 16]);\n            const uint4 v0 = xp[0], v1 = xp[1];\n            b[tg][0] = v0.x; b[tg][1] = v0.y; b[tg][2] = v0.z; b[tg][3] = v0.w;\n            b[tg][4] = v1.x; b[tg][5] = v1.y; b[tg][6] = v1.z; b[tg][7] = v1.w;\n          }\n#pragma unroll\n          for (int r = 0; r < RPW; ++r) {\n            const int ti = warp * RPW + r;\n            const uint4 wv = (&sm.wb[slot][ti >> 2][0][0] + u * UQ)[((ti & 3) * 4 + cc) * 32 + lane];\n            uint32_t slo = 0, shi = 0, s2 = 0;\n            if constexpr (S5) s2 = ((cc == 3 ? s5c : (s5a >> (5 * cc))) & 0x001F001Fu) * 16u + s5d;\n            else if constexpr (FAST) s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);\n            else make_scales(((cc < 2) ? sv[r].x : sv[r].y) >> ((cc & 1) * 16), false, slo, shi);\n            const uint32_t wj[4] = {wv.x, wv.y, wv.z, wv.w};\n#pragma unroll\n            for (int j = 0; j < 4; ++j) {\n              uint32_t a[4];\n              if constexpr (FAST) dequant_s2(wj[j], s2, a);\n              else dequant(wj[j], slo, shi, a);\n#pragma unroll\n              for (int tg = 0; tg < NGA; ++tg) mma_bf16(acc[r][j % NACC][tg], a, b[tg][2 * j], b[tg][2 * j + 1]);\n            }\n          }\n        }\n      }\n    };\n     \n     \n     \n     \n     \n     \n    auto stage_big = [&](auto ngc, auto spc) {\n      constexpr int NGA = decltype(ngc)::value;\n      constexpr int AO = (decltype(spc)::value && NGA <= 2 && NG >= 4) ? 2 : 0;\n#pragma unroll\n      for (int u = 0; u < SU; ++u) {\n        uint2 sv[RPW];\n#pragma unroll\n        for (int r = 0; r < RPW; ++r) {\n          const int ti = warp * RPW + r;\n          sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][ti >> 2][u][0] + 512)[(ti & 3) * 32 + lane];\n        }\n#pragma unroll\n        for (int cc = 0; cc < CPS; ++cc) {\n          uint32_t a[RPW][4][4];\n#pragma unroll\n          for (int r = 0; r < RPW; ++r) {\n            const int ti = warp * RPW + r;\n            const uint4 wv = (&sm.wb[slot][ti >> 2][u][0])[((ti & 3) * 4 + cc) * 32 + lane];\n            const uint32_t s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);\n            dequant_s2(wv.x, s2, a[r][0]);\n            dequant_s2(wv.y, s2, a[r][1]);\n            dequant_s2(wv.z, s2, a[r][2]);\n            dequant_s2(wv.w, s2, a[r][3]);\n          }\n#pragma unroll\n          for (int tg = 0; tg < NGA; ++tg) {\n            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][tg * 8 + (HK2 ? xg : g)][u * BK + cc * 64 + q * 16]);\n            const uint4 v0 = xp[0], v1 = xp[1];\n#pragma unroll\n            for (int r = 0; r < RPW; ++r) {\n              mma_bf16(acc[r][0][tg], a[r][0], v0.x, v0.y);\n              mma_bf16(acc[r][0][tg + AO], a[r][1], v0.z, v0.w);\n              mma_bf16(acc[r][0][tg], a[r][2], v1.x, v1.y);\n              mma_bf16(acc[r][0][tg + AO], a[r][3], v1.z, v1.w);\n            }\n          }\n        }\n      }\n    };\n     \n     \n     \n    auto stage_half = [&](auto ngc, auto spc) {\n      constexpr int NGA = decltype(ngc)::value;\n      constexpr int AO = (decltype(spc)::value && NGA <= 2 && NG >= 4) ? 2 : 0;   \n      uint2 sv[2];\n#pragma unroll\n      for (int r = 0; r < 2; ++r) sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][r][0][0] + 512)[warp * 32 + lane];\n#pragma unroll\n      for (int cc = 0; cc < CPS; ++cc) {\n        uint32_t a[2][4][4];\n#pragma unroll\n        for (int r = 0; r < 2; ++r) {\n          const uint4 wv = (&sm.wb[slot][r][0][0])[(warp * 4 + cc) * 32 + lane];\n          const uint32_t s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);\n          dequant_s2(wv.x, s2, a[r][0]);\n          dequant_s2(wv.y, s2, a[r][1]);\n          dequant_s2(wv.z, s2, a[r][2]);\n          dequant_s2(wv.w, s2, a[r][3]);\n        }\n#pragma unroll\n        for (int tg = 0; tg < NGA; ++tg) {\n#pragma unroll\n          for (int r = 0; r < 2; ++r) {\n            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][16 * r + tg * 8 + g][cc * 64 + q * 16]);\n            const uint4 v0 = xp[0], v1 = xp[1];\n            mma_bf16(acc[r][0][tg], a[r][0], v0.x, v0.y);\n            mma_bf16(acc[r][0][tg + AO], a[r][1], v0.z, v0.w);\n            mma_bf16(acc[r][0][tg], a[r][2], v1.x, v1.y);\n            mma_bf16(acc[r][0][tg + AO], a[r][3], v1.z, v1.w);\n          }\n        }\n      }\n    };\n    auto run_stage = [&](auto spc) {\n    bool hdone = false;\n    if constexpr (HALF) {\n      if (chh) {\n        if (ng <= 1) stage_half(std::integral_constant<int, 1>{}, spc);\n        else stage_half(std::integral_constant<int, 2>{}, spc);\n        hdone = true;\n      }\n    }\n    if (hdone) {\n    } else if constexpr (NG == 1) stage(std::integral_constant<int, 1>{});\n    else if constexpr (NG == 2) {\n      if (ng >= 2) stage(std::integral_constant<int, 2>{});\n      else stage(std::integral_constant<int, 1>{});\n    } else {\n      static_assert(!FAST || NG == 4 || NG == 6 || NG == 8, "big NG");\n      if constexpr (FAST) {\n        if (ng <= 1) stage_big(std::integral_constant<int, 1>{}, spc);\n        else if (ng <= 2) stage_big(std::integral_constant<int, 2>{}, spc);\n        else if (ng <= 3) stage_big(std::integral_constant<int, 3>{}, spc);   \n        else if (NG == 4 || ng <= 4) stage_big(std::integral_constant<int, (NG < 4 ? NG : 4)>{}, spc);\n        else if (NG == 6 || ng <= 6) stage_big(std::integral_constant<int, (NG < 6 ? NG : 6)>{}, spc);\n        else stage_big(std::integral_constant<int, NG>{}, spc);\n      }\n    }\n    };\n     \n    if constexpr (NG >= 4) {\n      if constexpr (ACC2F) run_stage(std::true_type{});\n      else if (p.fuse_final & 268435456) run_stage(std::true_type{});\n      else run_stage(std::false_type{});\n    } else {\n      run_stage(std::false_type{});\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(&sm.empty[slot]);\n    if (++slot == NS) { slot = 0; phase ^= 1u; }\n    if (++ks == ((chh || (HK2 && (hk & 3))) ? (nks >> 1) : nks)) {\n      ks = 0;\n      ++li;\n       \n      const float gsc = (FUSED && cph) ? p.gs2[p.e0 + cur.e] : p.gs[p.e0 + cur.e];\n      if constexpr (NG >= 4) {\n         \n        if (ng <= 2) {\n#pragma unroll\n          for (int r2 = 0; r2 < RPW; ++r2)\n#pragma unroll\n            for (int tg = 0; tg < 2; ++tg)\n#pragma unroll\n              for (int i = 0; i < 4; ++i) acc[r2][0][tg][i] += acc[r2][0][tg + 2][i];\n        }\n      }\n#pragma unroll\n      for (int rr = 0; rr < RPW; ++rr) {\n      int ti = warp * RPW + rr;\n      if constexpr (HALF) {\n         \n        if (chh) {\n          if (rr > 0) continue;\n          ti = (chh - 1) * 4 + warp;\n#pragma unroll\n          for (int tg = 0; tg < NG; ++tg)\n#pragma unroll\n            for (int r = 0; r < 4; ++r) acc[0][0][tg][r] += acc[RPW - 1][0][tg][r];\n        }\n      }\n#pragma unroll\n      for (int a = 1; a < NACC; ++a)\n#pragma unroll\n        for (int tg = 0; tg < NG; ++tg)\n#pragma unroll\n          for (int r = 0; r < 4; ++r) acc[rr][0][tg][r] += acc[rr][a][tg][r];\n      if constexpr (HK2) {\n        if (hk & 3) {\n          // warps 2-3 summed the odd K-stages of the tiles of warps 0-1\n          float* cb = &sm.hred[(hk >> 2) & 1][warp & 1][0];\n          hk ^= 4;\n          if (warp >= 2) {\n#pragma unroll\n            for (int r = 0; r < 4; ++r) cb[r * 32 + lane] = acc[rr][0][0][r];\n          }\n          asm volatile("bar.sync 2, %0;\\n" :: "r"(NCW * 32) : "memory");\n          if (warp >= 2) continue;\n#pragma unroll\n          for (int r = 0; r < 4; ++r) acc[rr][0][0][r] += cb[r * 32 + lane];\n          ti = ((hk & 3) - 1) * 2 + (warp & 1);\n        }\n      }\n      if (MODE == 1 || (FUSED && !cph)) {\n        const int col = (cur.rb * NW + ti) * 8 + g;\n        const bool pnf = FUSED && BT <= 16 && p.xss != nullptr;\n        if (pnf && !rrdy) { mbar_wait(&sm.rready, 0); rrdy = true; }\n#pragma unroll\n        for (int tg = 0; tg < NG; ++tg) {\n          if (tg < ng) {\n#pragma unroll\n            for (int i = 0; i < 2; ++i) {\n              const int tok = tg * 8 + 2 * q + i;\n              if (tok < cur.nt) {\n                const float sc = pnf ? gsc * sm.rp[cur.t0 + tok] : gsc;\n                const float gt = acc[rr][0][tg][i] * sc, up = acc[rr][0][tg][2 + i] * sc;\n                const float v = (FDIV ? __fdividef(gt, 1.f + __expf(-gt)) : gt / (1.f + __expf(-gt))) * up;\n                if (FUSED && p.smi)  // cc-moe 206: [stage][pair][SU * BK + 8], the down ring\'s x rows\n                  p.inter[((size_t)(col / (SU * BK)) * (p.M * p.topk) + cur.t0 + tok) * (SU * BK + 8) + col % (SU * BK)] = __float2bfloat16_rn(v);\n                else p.inter[(size_t)(cur.t0 + tok) * NOUT + col] = __float2bfloat16_rn(v);\n              }\n            }\n          }\n        }\n      } else {\n        if (KSP && ksh) {\n           \n          float* pb = p.ypart + (size_t)(citem * NW + ti) * 256;\n#pragma unroll\n          for (int r = 0; r < 4; ++r) pb[kpart * 128 + r * 32 + lane] = acc[rr][0][0][r];\n          __threadfence();\n          __syncwarp();\n          int old = 0;\n          if (lane == 0) old = atomicAdd(p.kcnt + citem * NW + ti, 1);\n          old = __shfl_sync(0xffffffffu, old, 0);\n          if (old == 0) continue;   \n          __threadfence();\n#pragma unroll\n          for (int r = 0; r < 4; ++r) acc[rr][0][0][r] += __ldcg(pb + (kpart ^ 1) * 128 + r * 32 + lane);\n        }\n        const int n0 = (cur.rb * NW + ti) * 16 + g, n1 = n0 + 8;\n        const float w0 = (1.f + __bfloat162float(p.normw[n0])) * gsc, w1 = (1.f + __bfloat162float(p.normw[n1])) * gsc;\n#pragma unroll\n        for (int tg = 0; tg < NG; ++tg) {\n          if (tg < ng) {\n#pragma unroll\n            for (int i = 0; i < 2; ++i) {\n              const int tok = tg * 8 + 2 * q + i;\n              const bool v = tok < cur.nt;\n              const float y0 = acc[rr][0][tg][i] * w0, y1 = acc[rr][0][tg][2 + i] * w1;\n              if (v) {\n                const size_t base = (size_t)(cur.t0 + tok) * NOUT;\n                p.y[base + n0] = y0;\n                p.y[base + n1] = y1;\n              }\n              float part = v ? y0 * y0 + y1 * y1 : 0.f;\n              part += __shfl_xor_sync(0xffffffffu, part, 4);\n              part += __shfl_xor_sync(0xffffffffu, part, 8);\n              part += __shfl_xor_sync(0xffffffffu, part, 16);\n              if (g == 0 && v) {\n                 \n                 \n                const int tile = cur.rb * NW + ti;\n                atomicAdd(p.ss + (size_t)(cur.t0 + tok) * p.norm_shards + (tile & (p.norm_shards - 1)), part);\n              }\n            }\n          }\n        }\n      }\n      }   \n      if constexpr (PUB) {\n         \n         \n        if (p.gdone && !(FUSED && cph)) hand_off(cur.e, NW * cur.nt);\n      } else if constexpr ((MODE == 1 || FUSED) && DYN) {\n         \n         \n        if (p.gdone && !(FUSED && cph)) {\n          if (p.pub1) {\n             \n             \n            asm volatile("bar.sync 1, %0;\\n" :: "r"(NCW * 32) : "memory");\n            if (warp == 0 && lane == 0) {\n              __threadfence();\n              atomicAdd(p.gdone + cur.e, NW * cur.nt);\n            }\n          } else {\n            __threadfence();\n            __syncwarp();\n            if (lane == 0) atomicAdd(p.gdone + cur.e, RPW * cur.nt);\n          }\n        }\n      }\n    }\n  }\n}\n\n \n \n \n \ntemplate <int NSUM>\n__global__ void finalize_kernel(const float* __restrict__ y, const float* __restrict__ ss,\n                                const int* __restrict__ pair_of, const float* __restrict__ topw,\n                                __nv_bfloat16* __restrict__ out, int topk) {\n  const int t = blockIdx.x;\n  const int c4 = blockIdx.y * blockDim.x + threadIdx.x;   \n  __shared__ float coef[MAXK];\n  __shared__ int pp[MAXK];\n  constexpr int GROUP = NSUM < 32 ? NSUM : 32;\n  constexpr int GROUPS = 256 / GROUP;\n  constexpr int SLOTS = (MAXK + GROUPS - 1) / GROUPS;\n  const int rank = threadIdx.x & (GROUP - 1);\n  const int group = threadIdx.x / GROUP;\n  int pi_norm[SLOTS];\n  float tw_norm[SLOTS];\n#pragma unroll\n  for (int i = 0; i < SLOTS; ++i) {\n    const int slot = group + i * GROUPS;\n    pi_norm[i] = slot < topk ? __ldcg(pair_of + t * topk + slot) : -1;\n    tw_norm[i] = slot < topk ? topw[t * topk + slot] : 0.f;\n    if (slot < topk && rank == 0) pp[slot] = pi_norm[i];\n  }\n  const bool fte = (gridDim.x >= 2 && gridDim.x <= 8) || (gridDim.x >= 17 && gridDim.x <= 32);  // gridDim.x = tokens\n  if (fte) pdl_trigger();  // the unpooler pre-issues weights during our wait, then waits for us\n  pdl_wait();\n  if (!fte) pdl_trigger();\n  __syncthreads();\n#pragma unroll\n  for (int i = 0; i < SLOTS; ++i) {\n    const int pi = pi_norm[i], slot = group + i * GROUPS;\n    float norm = 0.f;\n#pragma unroll\n    for (int j = 0; j < NSUM; j += GROUP)\n      norm += pi >= 0 ? __ldcg(ss + (size_t)pi * NSUM + j + rank) : 0.f;\n#pragma unroll\n    for (int d = GROUP / 2; d > 0; d >>= 1)\n      norm += __shfl_down_sync(0xffffffffu, norm, d, GROUP);\n    if (slot < topk && rank == 0)\n      coef[slot] = pi >= 0 ? tw_norm[i] * rsqrtf(norm * (1.f / NOUT) + 1e-8f) : 0.f;\n  }\n  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n  for (int s0 = 0; s0 < topk; s0 += 8) {\n    float4 v[8];\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      const int pi = (s0 + i < topk) ? pp[s0 + i] : -1;\n      v[i] = pi >= 0 ? __ldcs(reinterpret_cast<const float4*>(y + (size_t)pi * NOUT) + c4) : make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    if (s0 == 0) __syncthreads();   \n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      const float cf = (s0 + i < topk) ? coef[s0 + i] : 0.f;\n      a.x += cf * v[i].x; a.y += cf * v[i].y; a.z += cf * v[i].z; a.w += cf * v[i].w;\n    }\n  }\n  __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);\n  uint2 st;\n  st.x = *reinterpret_cast<uint32_t*>(&lo);\n  st.y = *reinterpret_cast<uint32_t*>(&hi);\n  reinterpret_cast<uint2*>(out + (size_t)t * NOUT)[c4] = st;\n}\n\n__global__ void route_kernel(const int* __restrict__ ids, int M, int topk, int lo, int nexp,\n                             int* __restrict__ offsets, int* __restrict__ pair_token,\n                             int* __restrict__ pair_of, float* __restrict__ ss,\n                             int* __restrict__ tok_cnt, int* __restrict__ tok_need,\n                             __nv_bfloat16* __restrict__ out, int* __restrict__ qctr, int* __restrict__ kcnt,\n                             int* __restrict__ gdone, int norm_shards) {\n  extern __shared__ int s_rank[];\n   \n   \n   \n  pdl_wait();\n  pdl_trigger();\n  if (threadIdx.x < 2) qctr[threadIdx.x] = 0;\n  if (kcnt) for (int i = threadIdx.x; i < KCNT; i += blockDim.x) kcnt[i] = 0;\n  if (gdone) for (int i = threadIdx.x; i < nexp; i += blockDim.x) gdone[i] = 0;\n  __shared__ int s_cnt[MAXE];\n  __shared__ int s_off[MAXE + 1];\n  const int tid = threadIdx.x;\n  const int MK = M * topk;\n  for (int e = tid; e < nexp; e += blockDim.x) s_cnt[e] = 0;\n  __syncthreads();\n  for (int i = tid; i < MK; i += blockDim.x) {\n    const int e = ids[i] - lo;\n    int r = -1;\n    if (e >= 0 && e < nexp) r = atomicAdd(&s_cnt[e], 1);\n    s_rank[i] = r;\n  }\n  __syncthreads();\n  if (tid < 32) {\n    const int per = (nexp + 31) >> 5;\n    const int base = tid * per;\n    int sum = 0;\n    for (int k = 0; k < per; ++k) { const int e = base + k; if (e < nexp) sum += s_cnt[e]; }\n    int inc = sum;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, d); if (tid >= d) inc += v; }\n    int run = inc - sum;\n    for (int k = 0; k < per; ++k) { const int e = base + k; if (e < nexp) { s_off[e] = run; run += s_cnt[e]; } }\n    if (tid == 31) s_off[nexp] = inc;\n  }\n  __syncthreads();\n  for (int e = tid; e <= nexp; e += blockDim.x) offsets[e] = s_off[e];\n  for (int i = tid; i < MK; i += blockDim.x) {\n    const int r = s_rank[i];\n    int pidx = -1;\n    if (r >= 0) { pidx = s_off[ids[i] - lo] + r; pair_token[pidx] = i / topk; }\n    pair_of[i] = pidx;\n  }\n  const int P = s_off[nexp];\n  for (int i = tid; i < P * norm_shards; i += blockDim.x) ss[i] = 0.f;\n   \n}\n\nstatic int g_sms = 0;\nstatic int g_pdl = 1;\nstatic const float* g_xss = nullptr;  // cu-layer-epi-018: set by experts_pnf for one experts() call\nstatic float g_xeps = 0.f;\nstatic int g_xst = 1;\n\ntemplate <typename... KArgs, typename... Args>\nstatic void launch(void (*kern)(KArgs...), dim3 grid, int block, size_t smem, cudaStream_t st, bool pdl, Args... args) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = grid;\n  cfg.blockDim = dim3(block);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = st;\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = (pdl && g_pdl) ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...));\n}\n\ntemplate <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F = false, bool FDIV = false>\nstruct Launcher {\n  static int occ;\n  static void init() {\n    if (occ) return;\n    auto k = gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV>;\n    const int sz = (int)sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>);\n    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);\n    int o = 0;\n    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, (NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, sz);\n    occ = o > 0 ? o : 1;\n  }\n  static void run(const GemmParams& p, int gm, cudaStream_t st) {\n    init();\n    const int per = (gm > 0 && gm < occ) ? gm : occ;\n    launch(gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV>, g_sms * per, (NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>), st, true, p);\n  }\n  static std::string info() {\n    init();\n    cudaFuncAttributes a;\n    cudaFuncGetAttributes(&a, gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV>);\n    char buf[256];\n    snprintf(buf, sizeof(buf), "mode %d nw %d rpw %d bt %d ns %d su %d dyn %d: regs %d local %d smem %d occ %d\\n", MODE, NW, RPW, BT, NS, SU, (int)DYN,\n             a.numRegs, (int)a.localSizeBytes, (int)sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>), occ);\n    return std::string(buf);\n  }\n};\ntemplate <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F, bool FDIV> int Launcher<MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV>::occ = 0;\n\n \n#define MK_CFGS(X, MODE)       \\\n  X(MODE, 1, 8, 2, 16, 2, 1)   \\\n  X(MODE, 15, 4, 1, 8, 2, 4)   \\\n  X(MODE, 34, 8, 2, 32, 2, 1)\n#define MK_CFGS_S(X, MODE)     \\\n  X(MODE, 1, 8, 2, 16, 2, 1)   \\\n  X(MODE, 15, 4, 1, 8, 2, 4)\n\n#define MK_CASE_RUN(MODE, IDX, NW, RPW, BT, NS, SU) case IDX: Launcher<MODE, NW, RPW, BT, NS, SU, true, true>::run(p, gm, st); break;\n#define MK_CASE_INFO(MODE, IDX, NW, RPW, BT, NS, SU) s += Launcher<MODE, NW, RPW, BT, NS, SU, true, true>::info();\n#define MK_CASE_RUN_S(MODE, IDX, NW, RPW, BT, NS, SU) case IDX: Launcher<MODE, NW, RPW, BT, NS, SU, true, false>::run(p, gm, st); break;\n#define MK_CASE_INFO_S(MODE, IDX, NW, RPW, BT, NS, SU) s += Launcher<MODE, NW, RPW, BT, NS, SU, true, false>::info();\n\nstatic void dispatch(int mode, int cfg, const GemmParams& p, int gm, cudaStream_t st) {\n  TORCH_CHECK(!p.xss || (mode == 3 && (cfg == 15 || cfg == 16 || cfg == 17) && p.fastsf && p.M <= PNF_MAXM && p.M * p.topk <= PNF_MAXP),\n              "the pooler-side pre-expert norm needs the fused bs 2-64 kernel");\n  if (!p.fastsf) {   \n    if (mode == 1) Launcher<1, 4, 1, 8, 4, 1, false, false>::run(p, gm, st);\n    else Launcher<2, 4, 1, 8, 4, 1, false, false>::run(p, gm, st);\n    return;\n  }\n  if (mode == 3) {   \n    TORCH_CHECK(p.nexp <= 64, "the fused kernels keep <= 64 local experts in smem");\n    if (cfg == 44) Launcher<3, 8, 2, 32, 2, 1, true, true, true>::run(p, gm, st);\n    else if (cfg == 50) Launcher<3, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);   \n    else if (cfg == 51) Launcher<3, 16, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);   \n    else if (cfg == 46) Launcher<3, 16, 2, 32, 2, 1, true, true, true>::run(p, gm, st);   \n    else if (cfg == 16 || cfg == 17) {  // cu-layer-prof-058: cfg 15 at BT 16, 2-unit stages (16: 3 slots, 17: 2)\n      TORCH_CHECK(p.nexp <= 32, "the fused BT-16 producer finds items by ballot (<= 32 local experts)");\n      if (cfg == 16) { if (p.fastsf == 2) Launcher<3, 4, 1, 16, 3, 2, 2, true>::run(p, gm, st); else Launcher<3, 4, 1, 16, 3, 2, true, true>::run(p, gm, st); }\n      else { if (p.fastsf == 2) Launcher<3, 4, 1, 16, 2, 2, 2, true>::run(p, gm, st); else Launcher<3, 4, 1, 16, 2, 2, true, true>::run(p, gm, st); }\n    }\n    else if (p.fastsf == 2) Launcher<3, 4, 1, 8, 2, 4, 2, true>::run(p, gm, st);  // P35: 5-bit scale units\n    else Launcher<3, 4, 1, 8, 2, 4, true, true>::run(p, gm, st);\n    return;\n  }\n  if (p.dyn && cfg == 50) {   \n    if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);\n    else Launcher<2, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);\n  } else if (p.dyn && cfg == 44) {   \n    if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, true, true, true>::run(p, gm, st);\n    else Launcher<2, 8, 2, 32, 2, 1, true, true, true>::run(p, gm, st);\n  } else if (p.dyn && cfg == 52) {   \n    Launcher<1, 16, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);\n  } else if (p.dyn && cfg == 47) {   \n    Launcher<1, 16, 2, 32, 2, 1, true, true, true>::run(p, gm, st);\n  } else if (p.dyn) {\n    if (mode == 1) {\n      switch (cfg) { MK_CFGS(MK_CASE_RUN, 1) default: TORCH_CHECK(false, "bad cfg"); }\n    } else {\n      switch (cfg) { MK_CFGS(MK_CASE_RUN, 2) default: TORCH_CHECK(false, "bad cfg"); }\n    }\n  } else {\n    if (mode == 1) {\n      switch (cfg) { MK_CFGS_S(MK_CASE_RUN_S, 1) default: TORCH_CHECK(false, "bad cfg"); }\n    } else {\n      switch (cfg) { MK_CFGS_S(MK_CASE_RUN_S, 2) default: TORCH_CHECK(false, "bad cfg"); }\n    }\n  }\n}\n\nstatic std::string info_all() {\n  std::string s;\n  MK_CFGS(MK_CASE_INFO, 1)\n  MK_CFGS_S(MK_CASE_INFO_S, 1)\n  MK_CFGS(MK_CASE_INFO, 2)\n  s += Launcher<3, 4, 1, 8, 2, 4, true, true>::info();\n  s += "s5 " + Launcher<3, 4, 1, 8, 2, 4, 2, true>::info();\n  s += "fused16 " + Launcher<3, 4, 1, 16, 3, 2, true, true>::info();\n  s += "fused16s5 " + Launcher<3, 4, 1, 16, 3, 2, 2, true>::info();\n  s += "fused17 " + Launcher<3, 4, 1, 16, 2, 2, true, true>::info();\n  s += "fused17s5 " + Launcher<3, 4, 1, 16, 2, 2, 2, true>::info();\n  MK_CFGS_S(MK_CASE_INFO_S, 2)\n  s += "cfg44 " + Launcher<1, 8, 2, 32, 2, 1, true, true, true>::info();\n  s += "cfg44 " + Launcher<2, 8, 2, 32, 2, 1, true, true, true>::info();\n  s += "fused44 " + Launcher<3, 8, 2, 32, 2, 1, true, true, true>::info();\n  s += "fused46 " + Launcher<3, 16, 2, 32, 2, 1, true, true, true>::info();\n  s += "cfg47 " + Launcher<1, 16, 2, 32, 2, 1, true, true, true>::info();\n  s += "cfg50 " + Launcher<1, 8, 2, 32, 2, 1, true, true, true, true>::info();\n  s += "cfg50 " + Launcher<2, 8, 2, 32, 2, 1, true, true, true, true>::info();\n  s += "fused50 " + Launcher<3, 8, 2, 32, 2, 1, true, true, true, true>::info();\n  s += "fused51 " + Launcher<3, 16, 2, 32, 2, 1, true, true, true, true>::info();\n  s += "cfg52 " + Launcher<1, 16, 2, 32, 2, 1, true, true, true, true>::info();\n  return s;\n}\n\n}   \n\nstd::string init_all() {\n  int dev = 0;\n  cudaGetDevice(&dev);\n  cudaDeviceGetAttribute(&cxcm98::g_sms, cudaDevAttrMultiProcessorCount, dev);\n  cudaFuncSetAttribute(cxcm98::route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);\n  return cxcm98::info_all();\n}\n\ntorch::Tensor forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,\n                      torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,\n                      torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,\n                      int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,\n                      int64_t fastsf, int64_t fuse) {\n  const int M = (int)x.size(0);\n  const int topk = (int)ids.size(1);\n  const int MK = M * topk;\n  TORCH_CHECK(nexp >= 1 && nexp <= cxcm98::MAXE, "local_count out of range");\n  TORCH_CHECK(topk <= cxcm98::MAXK, "top_k too large");\n  TORCH_CHECK(MK * 4 <= 160 * 1024, "too many tokens for route kernel");\n  auto st = at::cuda::getCurrentCUDAStream();\n   \n  const int ksplit = (M == 1 && (fuse & 8)) ? 1 : 0;\n   \n  const int ovl = (M > 1 && (fuse & 2) && (fuse & 128)) ? 1 : 0;\n  auto ibuf = torch::empty({nexp + 1 + 2 * (int64_t)MK + 2 * (int64_t)M + 2 + (ksplit ? cxcm98::KCNT : 0) + (ovl ? nexp : 0)}, x.options().dtype(torch::kInt32));\n  int* offsets = ibuf.data_ptr<int>();\n  int* pair_token = offsets + nexp + 1;\n  int* pair_of = pair_token + MK;\n  int* tok_cnt = pair_of + MK;\n  int* tok_need = tok_cnt + M;\n  int* qctr = tok_need + M;\n  int* kcnt = ksplit ? qctr + 2 : nullptr;\n  int* gdone = ovl ? qctr + 2 + (ksplit ? cxcm98::KCNT : 0) : nullptr;\n  auto ypart = torch::empty({(int64_t)(ksplit ? cxcm98::KCNT * 256 : 1)}, x.options().dtype(torch::kFloat32));\n  auto inter = torch::empty({(int64_t)MK, ((fuse >> 50) & 1) ? 4160 : cxcm98::NOUT}, x.options());  // 4160 >= (KD / (SU * BK)) * (SU * BK + 8)\n  auto y = torch::empty({(int64_t)MK, cxcm98::NOUT}, x.options().dtype(torch::kFloat32));\n  auto ss = torch::empty({(int64_t)MK}, x.options().dtype(torch::kFloat32));\n  auto out = torch::empty({M, cxcm98::NOUT}, x.options());\n  __nv_bfloat16* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n\n  cxcm98::g_pdl = fuse >= 0 ? 1 : 0;   \n  cxcm98::launch(cxcm98::route_kernel, 1, 1024, MK * sizeof(int), st, false, ids.data_ptr<int>(), M, topk, (int)e0, (int)nexp,\n             offsets, pair_token, pair_of, ss.data_ptr<float>(), tok_cnt, tok_need, outp, qctr, kcnt, gdone, 1);\n  cxcm98::GemmParams p1;\n  memset(&p1, 0, sizeof(p1));\n  p1.norm_shards = 1;\n  p1.wq = reinterpret_cast<const uint4*>(w13q.data_ptr());\n  p1.wsf = reinterpret_cast<const uint2*>(w13sf.data_ptr());\n  p1.gs = gs13.data_ptr<float>();\n  p1.act = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n  p1.offsets = offsets;\n  p1.pair_token = pair_token;\n  p1.pair_of = pair_of;\n  p1.topw = topw.data_ptr<float>();\n  p1.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());\n  p1.RT = 2 * cxcm98::NOUT / 16;\n  p1.nexp = (int)nexp; p1.e0 = (int)e0; p1.topk = topk; p1.fastsf = (int)fastsf; p1.fuse_final = (int)(fuse & (8192 | 32768 | 131072 | 262144 | 524288 | 1048576 | 2097152 | 8388608 | 16777216 | 134217728 | 268435456));\n  p1.dyn = (fuse & 2) ? 1 : 0; p1.qctr = qctr;\n  p1.ids = ids.data_ptr<int>(); p1.M = M; p1.sorted = (fuse & 4) ? 1 : 0; p1.l2h = (fuse & 64) ? 1 : 0;\n  p1.gdone = gdone; p1.rt1 = p1.RT; p1.pub1 = (fuse & 2048) ? 1 : 0;\n  p1.wpair = (int)((fuse >> 40) & 1);\n  p1.krot = (int)((fuse >> 45) & 3);\n  p1.hintm = (int)((fuse >> 52) & 7);\n  p1.smi = (int)((fuse >> 50) & 1);\n  p1.hk2 = (int)((fuse >> 41) & 1);\n   \n  const bool nw16 = (cfg1 == 46 || cfg1 == 51) && (cfg2 == 46 || cfg2 == 51);   \n  if (cfg1 == 46) cfg1 = 44;\n  if (cfg1 == 51) cfg1 = 50;\n  if (cfg2 == 46) cfg2 = 44;\n  if (cfg2 == 51) cfg2 = 50;\n   \n  const bool fused15 = ovl && (fuse & 16384) && fastsf && (cfg1 == 15 || cfg1 == 16 || cfg1 == 17) && cfg2 == cfg1 && !(fuse & 4) && !(fuse & 64);\n   \n   \n  const bool fused44 = ovl && (fuse & 536870912) && fastsf && ((cfg1 == 44 && cfg2 == 44) || (cfg1 == 50 && cfg2 == 50)) && (fuse & 4) && nexp <= 64;\n  const bool fused = fused15 || fused44;\n  if (!fused15) p1.smi = 0;\n  TORCH_CHECK(fastsf != 2 || fused15, "5-bit scale units are read only by the fused bs 2-64 kernel");\n   \n   \n  if (!fused) p1.gdone = nullptr;\n  if (!fused) cxcm98::dispatch(1, (int)cfg1, p1, (int)gm1, st);\n\n  cxcm98::GemmParams p2 = p1;\n  p2.wq = reinterpret_cast<const uint4*>(w2q.data_ptr());\n  p2.wsf = reinterpret_cast<const uint2*>(w2sf.data_ptr());\n  p2.gs = gs2.data_ptr<float>();\n  p2.act = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());\n  p2.inter = nullptr;\n  p2.y = y.data_ptr<float>();\n  p2.ss = ss.data_ptr<float>();\n  p2.tok_cnt = tok_cnt;\n  p2.tok_need = tok_need;\n  p2.out = outp;\n  p2.normw = reinterpret_cast<const __nv_bfloat16*>(normw.data_ptr());\n  p2.RT = cxcm98::NOUT / 16;\n  p2.ksplit = ksplit; p2.ypart = ypart.data_ptr<float>(); p2.kcnt = kcnt;\n  if (fused) {\n    cxcm98::GemmParams p3 = p1;   \n    p3.wq2 = p2.wq; p3.gs2 = p2.gs; p3.RT2 = p2.RT;\n    p3.y = p2.y; p3.ss = p2.ss; p3.normw = p2.normw; p3.out = p2.out;\n    cxcm98::dispatch(3, fused44 ? (nw16 ? (cfg1 == 50 ? 51 : 46) : (int)cfg1) : (int)cfg1, p3, (int)gm1, st);\n  } else {\n    cxcm98::dispatch(2, (int)cfg2, p2, (int)gm2, st);\n  }\n  cxcm98::launch(cxcm98::finalize_kernel<1>, dim3(M, cxcm98::NOUT / 1024), 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n             (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n  return out;\n}\n\n \n \n// experts() then runs the two GEMMs and finalize on the buffers route() filled. The caller\n \n \nvoid route(torch::Tensor ids, torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,\n           int64_t e0, int64_t nexp, int64_t fuse) {\n  const int M = (int)ids.size(0);\n  const int topk = (int)ids.size(1);\n  const int MK = M * topk;\n  TORCH_CHECK(nexp >= 1 && nexp <= cxcm98::MAXE, "local_count out of range");\n  TORCH_CHECK(topk <= cxcm98::MAXK, "top_k too large");\n  TORCH_CHECK(MK * 4 <= 160 * 1024, "too many tokens for route kernel");\n   \n  const int ksplit = (M == 1 && (fuse & 8)) ? 1 : 0;\n  const int ovl = (M > 1 && (fuse & 2) && (fuse & 128)) ? 1 : 0;\n  const int nsh = (fuse >= 0 && (fuse & 33554432)) ? 16 : 1;   \n  TORCH_CHECK(ibuf.numel() >= nexp + 1 + 2 * (int64_t)MK + 2 * (int64_t)M + 2 + (ksplit ? cxcm98::KCNT : 0) + (ovl ? nexp : 0)\n              && ss.numel() >= (int64_t)MK * nsh, "route buffers");\n  auto st = at::cuda::getCurrentCUDAStream();\n  int* offsets = ibuf.data_ptr<int>();\n  int* pair_token = offsets + nexp + 1;\n  int* pair_of = pair_token + MK;\n  int* tok_cnt = pair_of + MK;\n  int* tok_need = tok_cnt + M;\n  int* qctr = tok_need + M;\n  int* kcnt = ksplit ? qctr + 2 : nullptr;\n  int* gdone = ovl ? qctr + 2 + (ksplit ? cxcm98::KCNT : 0) : nullptr;\n  cxcm98::g_pdl = 1;\n  cxcm98::launch(cxcm98::route_kernel, 1, 1024, MK * sizeof(int), st, true, ids.data_ptr<int>(), M, topk, (int)e0, (int)nexp,\n             offsets, pair_token, pair_of, ss.data_ptr<float>(), tok_cnt, tok_need,\n             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), qctr, kcnt, gdone, nsh);\n}\n\nvoid experts(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,\n             torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,\n             torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,\n             torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,\n             int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,\n             int64_t fastsf, int64_t fuse) {\n  const int M = (int)x.size(0);\n  const int topk = (int)ids.size(1);\n  const int MK = M * topk;\n  auto st = at::cuda::getCurrentCUDAStream();\n  int* offsets = ibuf.data_ptr<int>();\n  int* pair_token = offsets + nexp + 1;\n  int* pair_of = pair_token + MK;\n  int* tok_cnt = pair_of + MK;\n  int* tok_need = tok_cnt + M;\n  int* qctr = tok_need + M;\n  const int ksplit = (M == 1 && (fuse & 8)) ? 1 : 0;\n  const int ovl = (M > 1 && (fuse & 2) && (fuse & 128)) ? 1 : 0;\n  int* kcnt = ksplit ? qctr + 2 : nullptr;\n  int* gdone = ovl ? qctr + 2 + (ksplit ? cxcm98::KCNT : 0) : nullptr;\n  auto ypart = torch::empty({(int64_t)(ksplit ? cxcm98::KCNT * 256 : 1)}, x.options().dtype(torch::kFloat32));\n  auto inter = torch::empty({(int64_t)MK, ((fuse >> 50) & 1) ? 4160 : cxcm98::NOUT}, x.options());  // 4160 >= (KD / (SU * BK)) * (SU * BK + 8)\n  auto y = torch::empty({(int64_t)MK, cxcm98::NOUT}, x.options().dtype(torch::kFloat32));\n  __nv_bfloat16* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  cxcm98::g_pdl = fuse >= 0 ? 1 : 0;\n  const int nsh = (fuse >= 0 && (fuse & 33554432)) ? 16 : 1;   \n  TORCH_CHECK(ss.numel() >= (int64_t)MK * nsh, "ss buffer");\n  cxcm98::GemmParams p1;\n  memset(&p1, 0, sizeof(p1));\n  p1.xss = cxcm98::g_xss; p1.xeps = cxcm98::g_xeps; p1.xst = cxcm98::g_xst;   \n  p1.norm_shards = nsh;\n  p1.wq = reinterpret_cast<const uint4*>(w13q.data_ptr());\n  p1.wsf = reinterpret_cast<const uint2*>(w13sf.data_ptr());\n  p1.gs = gs13.data_ptr<float>();\n  p1.act = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n  p1.offsets = offsets;\n  p1.pair_token = pair_token;\n  p1.pair_of = pair_of;\n  p1.topw = topw.data_ptr<float>();\n  p1.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());\n  p1.RT = 2 * cxcm98::NOUT / 16;\n  p1.nexp = (int)nexp; p1.e0 = (int)e0; p1.topk = topk; p1.fastsf = (int)fastsf; p1.fuse_final = (int)(fuse & (8192 | 32768 | 131072 | 262144 | 524288 | 1048576 | 2097152 | 8388608 | 16777216 | 134217728 | 268435456));\n  p1.dyn = (fuse & 2) ? 1 : 0; p1.qctr = qctr;\n  p1.ids = ids.data_ptr<int>(); p1.M = M; p1.sorted = (fuse & 4) ? 1 : 0; p1.l2h = (fuse & 64) ? 1 : 0;\n  p1.gdone = gdone; p1.rt1 = p1.RT; p1.pub1 = (fuse & 2048) ? 1 : 0;\n  p1.wpair = (int)((fuse >> 40) & 1);\n  p1.krot = (int)((fuse >> 45) & 3);\n  p1.hintm = (int)((fuse >> 52) & 7);\n  p1.smi = (int)((fuse >> 50) & 1);\n  p1.hk2 = (int)((fuse >> 41) & 1);\n   \n  const bool nw16 = (cfg1 == 46 || cfg1 == 51) && (cfg2 == 46 || cfg2 == 51);   \n  if (cfg1 == 46) cfg1 = 44;\n  if (cfg1 == 51) cfg1 = 50;\n  if (cfg2 == 46) cfg2 = 44;\n  if (cfg2 == 51) cfg2 = 50;\n   \n  const bool fused15 = ovl && (fuse & 16384) && fastsf && (cfg1 == 15 || cfg1 == 16 || cfg1 == 17) && cfg2 == cfg1 && !(fuse & 4) && !(fuse & 64);\n   \n   \n  const bool fused44 = ovl && (fuse & 536870912) && fastsf && ((cfg1 == 44 && cfg2 == 44) || (cfg1 == 50 && cfg2 == 50)) && (fuse & 4) && nexp <= 64;\n  const bool fused = fused15 || fused44;\n  if (!fused15) p1.smi = 0;\n  TORCH_CHECK(fastsf != 2 || fused15, "5-bit scale units are read only by the fused bs 2-64 kernel");\n   \n   \n  if (!fused) p1.gdone = nullptr;\n  if (!fused) cxcm98::dispatch(1, (int)cfg1, p1, (int)gm1, st);\n  cxcm98::GemmParams p2 = p1;\n  p2.wq = reinterpret_cast<const uint4*>(w2q.data_ptr());\n  p2.wsf = reinterpret_cast<const uint2*>(w2sf.data_ptr());\n  p2.gs = gs2.data_ptr<float>();\n  p2.act = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());\n  p2.inter = nullptr;\n  p2.y = y.data_ptr<float>();\n  p2.ss = ss.data_ptr<float>();\n  p2.tok_cnt = tok_cnt;\n  p2.tok_need = tok_need;\n  p2.out = outp;\n  p2.normw = reinterpret_cast<const __nv_bfloat16*>(normw.data_ptr());\n  p2.RT = cxcm98::NOUT / 16;\n  p2.ksplit = ksplit; p2.ypart = ypart.data_ptr<float>(); p2.kcnt = kcnt;\n  if (fused) {\n    cxcm98::GemmParams p3 = p1;   \n    p3.wq2 = p2.wq; p3.gs2 = p2.gs; p3.RT2 = p2.RT;\n    p3.y = p2.y; p3.ss = p2.ss; p3.normw = p2.normw; p3.out = p2.out;\n    cxcm98::dispatch(3, fused44 ? (nw16 ? (cfg1 == 50 ? 51 : 46) : (int)cfg1) : (int)cfg1, p3, (int)gm1, st);   \n  } else {\n    cxcm98::dispatch(2, (int)cfg2, p2, (int)gm2, st);\n  }\n  if (nsh == 16)\n    cxcm98::launch(cxcm98::finalize_kernel<16>, dim3(M, cxcm98::NOUT / 1024), 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n  else\n    cxcm98::launch(cxcm98::finalize_kernel<1>, dim3(M, cxcm98::NOUT / 1024), 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n}\n\n// cu-layer-epi-018: experts() with x = the pooler\'s p * (1 + w) and xss [M] = each token\'s sum of p^2\nvoid experts_pnf(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,\n                 torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,\n                 torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,\n                 torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,\n                 int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,\n                 int64_t fastsf, int64_t fuse, torch::Tensor xss, double eps, int64_t xst) {\n  TORCH_CHECK(xss.scalar_type() == torch::kFloat32 && xst >= 1 && xss.numel() >= (x.size(0) - 1) * xst + 1, "xss");\n  cxcm98::g_xss = xss.data_ptr<float>();\n  cxcm98::g_xeps = (float)eps;\n  cxcm98::g_xst = (int)xst;\n  try {\n    experts(x, ids, topw, w13q, w13sf, gs13, w2q, w2sf, gs2, normw, ibuf, ss, out, e0, nexp, cfg1, cfg2, gm1, gm2,\n            fastsf, fuse);\n  } catch (...) {\n    cxcm98::g_xss = nullptr;\n    throw;\n  }\n  cxcm98::g_xss = nullptr;\n}\n'
_CM98_CPP = '\n#include <torch/extension.h>\nstd::string init_all();\ntorch::Tensor forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,\n                      torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,\n                      torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,\n                      int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,\n                      int64_t fastsf, int64_t fuse);\nvoid route(torch::Tensor ids, torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,\n           int64_t e0, int64_t nexp, int64_t fuse);\nvoid experts(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,\n             torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,\n             torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,\n             torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,\n             int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,\n             int64_t fastsf, int64_t fuse);\nvoid experts_pnf(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,\n                 torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,\n                 torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,\n                 torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,\n                 int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,\n                 int64_t fastsf, int64_t fuse, torch::Tensor xss, double eps, int64_t xst);\n'

# T98: reuse the layer's shipped small-token MoE on identical NVFP4 packets.
# _CM98_CUDA/_CM98_CPP contain frozen S306 sources, namespace-only changed.
_CM98_PARENT_PREPARE = prepare
_CM98_PARENT_KERNEL = kernel_fn

def _cm98_build():
    return load_inline(name='cx_component_layer_small_s306_v1',
                       cpp_sources=_CM98_CPP, cuda_sources=_CM98_CUDA,
                       functions=['init_all', 'route', 'experts'],
                       extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

def prepare(weights):
    built, errors = [None], [None]
    def build():
        try:
            built[0] = _cm98_build()
        except Exception as error:
            errors[0] = error
    thread = _chp_threading.Thread(target=build)
    thread.start()
    try:
        state = _CM98_PARENT_PREPARE(weights)
    finally:
        thread.join()
    if errors[0] is not None:
        raise errors[0]
    built[0].init_all()
    state['cm98'] = built[0]
    return state

def _cm98_pick(tokens, full=False):
    # Exactly the two S306 policies over their whole 2..64-token domain.
    fuse = 2 | 128 | 16384 | 8192 | 262144 | 524288 | 33554432 | (1 << 45) | (7 << 52)
    if tokens <= 16:
        fuse |= 1 << 41
    if 9 <= tokens <= 16:
        fuse |= 1 << 50
    cfg = 15 if tokens <= 8 else 17 if full or 17 <= tokens <= 32 else 16
    gm = 3 if cfg == 17 else 0
    return cfg, cfg, gm, gm, fuse

def _cm98_admit(data, state):
    config = data['config']
    m, n, lo = config['bs'], config['local_count'], config['local_start']
    x, ids = data['hidden_states'], data['topk_ids']
    return (1 < m <= 64 and x.shape == (m, 4096) and x.dtype == torch.bfloat16
            and ids.shape == (m, config['top_k']) and 1 <= config['top_k'] <= 16
            and state['fast'] == 1 and 1 <= n <= 32 and lo >= 0
            and lo + n <= len(state['ok5']) and all(state['ok5'][lo:lo+n]))

def _cm98_run(data, state, full=False):
    if not _cm98_admit(data, state):
        return _CM98_PARENT_KERNEL(data, state)
    config = data['config']
    m, topk = config['bs'], config['top_k']
    lo, n = config['local_start'], config['local_count']
    x = data['hidden_states'].contiguous()
    ids = data['topk_ids'].to(torch.int32).contiguous()
    topw = data['topk_weights'].float().contiguous()
    c1, c2, g1, g2, fuse = _cm98_pick(m, full)
    # Same fresh buffers and 16 norm shards as the layer's plain experts path.
    # The input is already the component's BF16 activation; no extra norm.
    ibuf = torch.empty((n + 1 + 2*m*topk + 2*m + 2 + n,), dtype=torch.int32, device=x.device)
    ss = torch.empty((m*topk*16,), dtype=torch.float32, device=x.device)
    out = torch.empty((m,4096), dtype=torch.bfloat16, device=x.device)
    mod = state['cm98']
    mod.route(ids, ibuf, ss, out, lo, n, fuse)
    mod.experts(x, ids, topw, state['w13q5'], state['w13q5'], state['gs13'],
                state['w2q5'], state['w2q5'], state['gs2'], state['normw'],
                ibuf, ss, out, lo, n, c1, c2, g1, g2, 2, fuse)
    return out

def kernel_fn(data, state):
    return _cm98_run(data, state)

# T98 sweep7484: only the pre-existing 9..16-token SMI/HK2 class advances.
# Other token classes retain P126, including its original 2..8/17..64 paths.
def kernel_fn(data, state):
    if 9 <= data['config']['bs'] <= 16:
        return _cm98_run(data, state, True)
    return _CM98_PARENT_KERNEL(data, state)

# T174: the reviewed layer h8 tail rule, on the component's own kernel.
_H8174_PARENT_SOURCE = _ch_source
_H8174_EDITS = (
    ('c16 += (T >= 1 && T <= 16) ? 1 : 0;',
     'c16 += (T >= 1 && T <= 8) ? 1 : 0;'),
    ('      } else if (ng <= 1) stage_half(std::integral_constant<int, 1>{}, spc);\n'
     '      else stage_half(std::integral_constant<int, 2>{}, spc);\n',
     '      } else stage_half(std::integral_constant<int, 1>{}, spc);\n'),
)


def _ch_source():
    src = _H8174_PARENT_SOURCE()
    for old, new in _H8174_EDITS:
        assert src.count(old) == 1
        src = src.replace(old, new)
    return src.replace('namespace cxcc83 {', 'namespace cxh8174 {').replace('cxcc83::', 'cxh8174::')


# T218: adapted WGS MoE portions from vjeux/okc-2026,
# commit f35a41ee, distributed under Apache-2.0. Full license follows.
# Changes: isolated WGS build, per-call scratch initialization, padding writes,
# async-proxy fence, native operand scale, and P136 host integration.
#                                  Apache License
#                            Version 2.0, January 2004
#                         http://www.apache.org/licenses/
# 
#    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
# 
#    1. Definitions.
# 
#       "License" shall mean the terms and conditions for use, reproduction,
#       and distribution as defined by Sections 1 through 9 of this document.
# 
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
# 
#       "Legal Entity" shall mean the union of the acting entity and all
#       other entities that control, are controlled by, or are under common
#       control with that entity. For the purposes of this definition,
#       "control" means (i) the power, direct or indirect, to cause the
#       direction or management of such entity, whether by contract or
#       otherwise, or (ii) ownership of fifty percent (50%) or more of the
#       outstanding shares, or (iii) beneficial ownership of such entity.
# 
#       "You" (or "Your") shall mean an individual or Legal Entity
#       exercising permissions granted by this License.
# 
#       "Source" form shall mean the preferred form for making modifications,
#       including but not limited to software source code, documentation
#       source, and configuration files.
# 
#       "Object" form shall mean any form resulting from mechanical
#       transformation or translation of a Source form, including but
#       not limited to compiled object code, generated documentation,
#       and conversions to other media types.
# 
#       "Work" shall mean the work of authorship, whether in Source or
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       (an example is provided in the Appendix below).
# 
#       "Derivative Works" shall mean any work, whether in Source or Object
#       form, that is based on (or derived from) the Work and for which the
#       editorial revisions, annotations, elaborations, or other modifications
#       represent, as a whole, an original work of authorship. For the purposes
#       of this License, Derivative Works shall not include works that remain
#       separable from, or merely link (or bind by name) to the interfaces of,
#       the Work and Derivative Works thereof.
# 
#       "Contribution" shall mean any work of authorship, including
#       the original version of the Work and any modifications or additions
#       to that Work or Derivative Works thereof, that is intentionally
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       or by an individual or Legal Entity authorized to submit on behalf of
#       the copyright owner. For the purposes of this definition, "submitted"
#       means any form of electronic, verbal, or written communication sent
#       to the Licensor or its representatives, including but not limited to
#       communication on electronic mailing lists, source code control systems,
#       and issue tracking systems that are managed by, or on behalf of, the
#       Licensor for the purpose of discussing and improving the Work, but
#       excluding communication that is conspicuously marked or otherwise
#       designated in writing by the copyright owner as "Not a Contribution."
# 
#       "Contributor" shall mean Licensor and any individual or Legal Entity
#       on behalf of whom a Contribution has been received by Licensor and
#       subsequently incorporated within the Work.
# 
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#       Work and such Derivative Works in Source or Object form.
# 
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       (except as stated in this section) patent license to make, have made,
#       use, offer to sell, sell, import, and otherwise transfer the Work,
#       where such license applies only to those patent claims licensable
#       by such Contributor that are necessarily infringed by their
#       Contribution(s) alone or by combination of their Contribution(s)
#       with the Work to which such Contribution(s) was submitted. If You
#       institute patent litigation against any entity (including a
#       cross-claim or counterclaim in a lawsuit) alleging that the Work
#       or a Contribution incorporated within the Work constitutes direct
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#       as of the date such litigation is filed.
# 
#    4. Redistribution. You may reproduce and distribute copies of the
#       Work or Derivative Works thereof in any medium, with or without
#       modifications, and in Source or Object form, provided that You
#       meet the following conditions:
# 
#       (a) You must give any other recipients of the Work or
#           Derivative Works a copy of this License; and
# 
#       (b) You must cause any modified files to carry prominent notices
#           stating that You changed the files; and
# 
#       (c) You must retain, in the Source form of any Derivative Works
#           that You distribute, all copyright, patent, trademark, and
#           attribution notices from the Source form of the Work,
#           excluding those notices that do not pertain to any part of
#           the Derivative Works; and
# 
#       (d) If the Work includes a "NOTICE" text file as part of its
#           distribution, then any Derivative Works that You distribute must
#           include a readable copy of the attribution notices contained
#           within such NOTICE file, excluding those notices that do not
#           pertain to any part of the Derivative Works, in at least one
#           of the following places: within a NOTICE text file distributed
#           as part of the Derivative Works; within the Source form or
#           documentation, if provided along with the Derivative Works; or,
#           within a display generated by the Derivative Works, if and
#           wherever such third-party notices normally appear. The contents
#           of the NOTICE file are for informational purposes only and
#           do not modify the License. You may add Your own attribution
#           notices within Derivative Works that You distribute, alongside
#           or as an addendum to the NOTICE text from the Work, provided
#           that such additional attribution notices cannot be construed
#           as modifying the License.
# 
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       for use, reproduction, or distribution of Your modifications, or
#       for any such Derivative Works as a whole, provided Your use,
#       reproduction, and distribution of the Work otherwise complies with
#       the conditions stated in this License.
# 
#    5. Submission of Contributions. Unless You explicitly state otherwise,
#       any Contribution intentionally submitted for inclusion in the Work
#       by You to the Licensor shall be under the terms and conditions of
#       this License, without any additional terms or conditions.
#       Notwithstanding the above, nothing herein shall supersede or modify
#       the terms of any separate license agreement you may have executed
#       with Licensor regarding such Contributions.
# 
#    6. Trademarks. This License does not grant permission to use the trade
#       names, trademarks, service marks, or product names of the Licensor,
#       except as required for reasonable and customary use in describing the
#       origin of the Work and reproducing the content of the NOTICE file.
# 
#    7. Disclaimer of Warranty. Unless required by applicable law or
#       agreed to in writing, Licensor provides the Work (and each
#       Contributor provides its Contributions) on an "AS IS" BASIS,
#       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#       implied, including, without limitation, any warranties or conditions
#       of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#       PARTICULAR PURPOSE. You are solely responsible for determining the
#       appropriateness of using or redistributing the Work and assume any
#       risks associated with Your exercise of permissions under this License.
# 
#    8. Limitation of Liability. In no event and under no legal theory,
#       whether in tort (including negligence), contract, or otherwise,
#       unless required by applicable law (such as deliberate and grossly
#       negligent acts) or agreed to in writing, shall any Contributor be
#       liable to You for damages, including any direct, indirect, special,
#       incidental, or consequential damages of any character arising as a
#       result of this License or out of the use or inability to use the
#       Work (including but not limited to damages for loss of goodwill,
#       work stoppage, computer failure or malfunction, or any and all
#       other commercial damages or losses), even if such Contributor
#       has been advised of the possibility of such damages.
# 
#    9. Accepting Warranty or Additional Liability. While redistributing
#       the Work or Derivative Works thereof, You may choose to offer,
#       and charge a fee for, acceptance of support, warranty, indemnity,
#       or other liability obligations and/or rights consistent with this
#       License. However, in accepting such obligations, You may act only
#       on Your own behalf and on Your sole responsibility, not on behalf
#       of any other Contributor, and only if You agree to indemnify,
#       defend, and hold each Contributor harmless for any liability
#       incurred by, or claims asserted against, such Contributor by reason
#       of your accepting any such warranty or additional liability.
# 
#    END OF TERMS AND CONDITIONS
# 
#    APPENDIX: How to apply the Apache License to your work.
# 
#       To apply the Apache License to your work, attach the following
#       boilerplate notice, with the fields enclosed by brackets "[]"
#       replaced with your own identifying information. (Don't include
#       the brackets!)  The text should be enclosed in the appropriate
#       comment syntax for the file format. We also recommend that a
#       file or class name and description of purpose be included on the
#       same "printed page" as the copyright notice for easier
#       identification within third-party archives.
# 
#    Copyright [yyyy] [name of copyright owner]
# 
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
# 
#        http://www.apache.org/licenses/LICENSE-2.0
# 
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

# KPERM3 portions Copyright 2026 alygg77, commit 6cae49a639ee,
# from alygg77/okc-muse-spark-kernels, Apache-2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# SC6 portions Copyright 2026 team keell0renz (Bohdan Agarkov), commit
# 890809cee421500b00126d084e81b338ef9181ab, Apache-2.0.
# Both build on vjeux/okc-2026 f35a41e (Apache-2.0), credited above.
# Changes: only exact weight/activation layout and lossless scale encoding;
# retain T218 precision, per-call scratch, padding, joins and schedule.

# WPR range scan: cc-mega adaptation of the credited keell0renz source.
_WGS218_SOURCE = '#ifndef CXWGS_KZ\n#define CXWGS_KZ 0\n#endif\n#define CXWGS_DQ8 1\n#ifndef CXWGS_KPERM\n#define CXWGS_KPERM 1\n#endif\n#ifndef CXWGS_SC6\n#define CXWGS_SC6 1\n#endif\nstatic_assert(!CXWGS_SC6 || CXWGS_KPERM, "SC6 requires the KPERM3 scale layout");\n\n// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.\n#include <cuda_bf16.h>\n#include <type_traits>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#define OKC_DEBUG 0\n#define OKC_USE_TMA 1\n#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores\n#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0\'s barrier inits\n#define OKC_WGSFINSS 1  // WGS: the final pass forms each route\'s sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_FINCOL\n#define OKC_FINCOL 1\n#endif\n#define OKC_WGMIN 9\n#define OKC_XPRE 1\n#define FAST1_ARCH 1\n#ifndef OKC_FAST1\n#define OKC_FAST1 3\n#endif\n#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)\n#ifndef OKC_CPFF\n#define OKC_CPFF 1\n#endif\n#ifndef OKC_FCOSTBB\n#define OKC_FCOSTBB OKC_FCOSTB\n#endif\n#define OKC_FCOSTSB OKC_FCOST\n#define OKC_DYN 1\n#ifndef OKC_DYNK\n#define OKC_DYNK 4\n#endif\n#define OKC_TDYN 0\n#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)\n#define OKC_FT_T 64\n#ifndef OKC_SPLIT\n#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)\n#endif\n#ifndef OKC_TINY\n#define OKC_TINY 0\n#endif\n#ifndef OKC_NW\n#define OKC_NW 8\n#endif\n#ifndef OKC_EARLYN\n#define OKC_EARLYN 1\n#endif\n#define OKC_BIGM 64\n#define OKC_XPF 0\n#ifndef OKC_CPF\n#define OKC_CPF 1\n#endif\n#define OKC_FATSTATIC 1\n#define OKC_FCOST 40\n#ifndef OKC_FCOSTB\n#define OKC_FCOSTB 40\n#endif\n#ifndef OKC_WS\n#define OKC_WS 0  // tiny build: one extra helper warp issues the ring\'s TMA copies and runs every skinny epilogue\n#endif\n#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped\n#ifndef OKC_WGS\n#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp\n#endif\n#define SILU_DIV(a, b) __fdividef((a), (b))\n#ifndef OKC_UWARP\n#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers\n#endif\n#if OKC_UWARP\n#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)\n#else\n#define WARP_IDX(t) ((t) >> 5)\n#endif\n#ifndef OKC_PRMTSC\n#define OKC_PRMTSC 0\n#endif\n#ifndef OKC_FINPF\n#define OKC_FINPF 0   // skinny builds: final item\'s topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)\n#endif\n#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp\n#define OKC_NOLOAD 0\n\nnamespace cxwgs461 {\n\n#ifndef OKC_L2H\n#define OKC_L2H 1\n#endif\n#if OKC_L2H\n// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in\n// the same call (evict last). Hints only: the math and the memory traffic\'s results are unchanged.\n#define L2H_SUFFIX ".L2::cache_hint"\n#define L2H_OPERAND ", %4"\n#define L2H_ARG , "l"(0x12F0000000000000ull)\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {\n  *a = v;\n}\n__device__ __forceinline__ void st_keep_f32(float* a, float v) {\n  *a = v;\n}\n#else\n#define L2H_SUFFIX ""\n#define L2H_OPERAND ""\n#define L2H_ARG\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }\n__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }\n#endif\n\nconstexpr int HD = 4096, ID = 4096;\nconstexpr int NW = OKC_NW, NT = NW * 32;\nconstexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)\nconstexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n#if OKC_WS || OKC_WGS\n// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)\n#define CTA_SYNC() asm volatile("bar.sync 1, %0;\\n" ::"n"(NT) : "memory")\n#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")\n#else\n#define CTA_SYNC() __syncthreads()\n#endif\nconstexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)\n#define OKC_SKT 8\nconstexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)\nconstexpr int RED_W = OKC_SKT > 8 ? 8 : 4;\nstatic_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");\nconstexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)\nconstexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks\nconstexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;\nconstexpr int RB_A_LOG = 9, RB_B_LOG = 8;\nstatic_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");\nconstexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A\n// dynamic tail: the last pool units of a phase\'s skinny work are claimed at run time (OKC_DYNK per CTA)\n__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }\nstatic_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");\nstatic_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)\nconstexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;\nconstexpr int XP_SK = HD + 8;   // skinny x row pitch (bf16)\nconstexpr int KS = 256;         // fat: K per x stage (4 chunks)\nconstexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)\nconstexpr int NST = 3;          // fat x stages\nconstexpr float TWO62 = 128.0f;  // port: native /128 decoded operand scale\n\nstruct Params {\n  const uint4* wA; const uint4* sA; const float* gsA;\n  const uint4* wB; const uint4* sB; const float* gsB;\n  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here\n  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)\n  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)\n  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)\n  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]\n  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]\n  int* xready;                           // WGS: per job, rows of xA written\n  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n#if CXWGS_KZ\n  float* fixb;                           // kept: split-unit partials, counts, doneAs (all zero between calls)\n#endif\n  uint32_t zero;  // always 0 (opaque to the compiler)\n  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;\n  int M, lo, nloc;\n  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit\n  int* doneA;      // [JMAX]\n  __nv_bfloat16* inter;  // [EMAX, ID]\n  float* ybuf;     // [EMAX, HD]\n  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1\n  float* ss1;      // [EMAX]\n  __nv_bfloat16* out;\n  unsigned long long* dbg;\n};\n\nstruct Smem {\n  uint32_t lut[256];\n#if !OKC_WGS\n  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums\n#else\n  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)\n#endif\n#if OKC_WS\n  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free\n  int wsr[4];                          // WS: this CTA\'s phase A and phase B unit ranges\n#endif\n#if OKC_WGS\n  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty\n  int wglast[4];      // WGS: this warpgroup completed a split unit\n  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job\n  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job\n  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)\n  uint32_t wtot;      // WGS: phase-A total cost\n  uint32_t wtotB;     // WGS: phase-B total cost\n#else\n  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)\n#endif\n#if OKC_WGS\n  int wgr[4];         // WGS: this CTA\'s phase A and phase B unit ranges\n#endif\n  int seq, fseq, preissued, preissuedB;\n  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue\'s job -> expert map)\n  void* xbuf_ptr;\n  int cnt[64], off[64];\n  int wc[NW][32];\n  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];\n  int njF, njS, unit;\n  int gen;          // the grid barrier\'s generation at launch start (+1 per launch): picks this launch\'s ss copy\n  float* ssp;       // this launch\'s ss copy\n  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)\n  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)\n  int unit_next, unit_next2;\n  signed char eid[EMAX];\n  short ent[EMAX];   // sorted entries (token*8+slot) by expert\n  short pos[EMAX];   // entry -> pair position, -1 if not local\n};\n\n// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide\n// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up\n__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {\n  const int p = a * c;\n  int q = __float2int_rz((float)p * rG);\n  if (q * G > p) --q;\n  else if ((q + 1) * G <= p) ++q;\n  return q;\n}\n__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)\n__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,\n                                         uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {\n  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);\n  int sz = valid ? 16 : 0;\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" ::"r"(s), "l"(gmem), "r"(sz));\n}\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\\n" ::); }\ntemplate <int N>\n__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\\n" ::"n"(N)); }\n#define DBG(k) do {} while (0)\nextern __shared__ __align__(16) unsigned char smem_raw[];\n__device__ __forceinline__ float* ss_cur();  // this launch\'s ss copy (defined after Smem users)\n__device__ __forceinline__ int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p));\n  return v;\n}\n\n// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).\n// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,\n// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.\n__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  constexpr uint32_t M = 0x81C081C0u;\n  r0 = q & M;\n#if CXWGS_DQ8\n  {  // P136 dequant_s2: r1 = rotl 10, r2 = rotl 13 (written as rotl 10 << 3: bits 0..2 are not in M), r3 = carry-free gather\n    const uint32_t v = __funnelshift_l(q, q, 10);\n    r1 = v & M;\n    r2 = (v << 3) & M;\n    r3 = ((q & 0x001B001Bu) * 0x1084u) & M;\n    return;\n  }\n#endif\n  r1 = __funnelshift_r(q, q, 6) & M;\n  r2 = __funnelshift_r(q, q, 10) & M;\n  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:\n  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)\n  r1 = (q * 16u) & M;\n  r2 = __funnelshift_l(q, q, 10) & M;\n  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);\n  return;\n  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe\n  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates\n  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);\n}\n\n\n// ---------------------------------------------------------------- routing prologue (every CTA, identical result)\n__device__ void early_issue(const Params& p, Smem& S);\n__device__ void route(const Params& p, Smem& S) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const int E = p.M * 8;\n  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;\n  const int i0 = warp * CH, i1 = min(E, i0 + CH);\n  constexpr int ROUNDS = (EMAX + NT - 1) / NT;\n  int ids[ROUNDS], ranks[ROUNDS];\n  S.wc[warp][lane] = 0;\n  // Every warp owns exactly the same contiguous input range as native route.\n  // Keep its inputs in registers; the two histogram/entry passes reuse them.\n#pragma unroll\n  for (int k = 0; k < ROUNDS; ++k) {\n    const int i = i0 + 32 * k + lane;\n    const int raw = i < i1 ? __ldg(p.topk_ids + i) - p.lo : -1;\n    ids[k] = raw >= 0 && raw < p.nloc ? raw : -1;\n  }\n  __syncwarp();  // the whole warp\'s histogram has been initialized\n#pragma unroll\n  for (int k = 0; k < ROUNDS; ++k) {\n    if (i0 + 32 * k < i1) {  // warp-uniform; inactive groups have no entries\n      const int e = ids[k];\n      const unsigned peers = __match_any_sync(0xffffffffu, e);\n      // The old count is the number of this expert\'s entries in earlier groups.\n      // All readers finish before the group\'s leader updates that count.\n      const int prior = e >= 0 ? S.wc[warp][e] : 0;\n      ranks[k] = prior + __popc(peers & ((1u << lane) - 1u));\n      __syncwarp();\n      if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] = prior + __popc(peers);\n      __syncwarp();\n    }\n  }\n  CTA_SYNC();  // publish all warp counts to the unchanged expert-prefix warp\n  if (warp == 0) {\n    int c[NW];\n    int tot = 0;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }\n    int incl = tot;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }\n    int off = incl - tot;\n    S.cnt[lane] = tot;\n    S.off[lane] = off;\n    int o2 = off;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }\n    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each\n#if OKC_SPLIT\n    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");\n    const int nfj = 0;\n    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights\n#else\n    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;\n    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;\n#endif\n    int fi = nfj, si = nsj;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);\n      if (lane >= d) { fi += v1; si += v2; }\n    }\n    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);\n    int fj = fi - nfj, sj = nfTot + si - nsj;\n    for (int q = 0; q < nfj; ++q) {\n      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);\n    }\n#if OKC_SPLIT\n    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }\n#else\n    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }\n#endif\n    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }\n    __syncwarp();\n#if !OKC_WGS  // (the WGS build has no fat queue)\n    // fat queue order: largest n-tile count first (LPT), stable by job index\n    int pos = 0;\n    for (int key = FT_T / 8; key >= 1; --key) {\n      for (int f0 = 0; f0 < nfTot; f0 += 32) {\n        const int f = f0 + lane;\n        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;\n        const unsigned bal = __ballot_sync(0xffffffffu, m);\n        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;\n        pos += __popc(bal);\n      }\n    }\n#endif\n  }\n  CTA_SYNC();\n  early_issue(p, S);\n#pragma unroll\n  for (int k = 0; k < ROUNDS; ++k) {\n    const int i = i0 + 32 * k + lane;\n    const int e = ids[k];\n    if (e >= 0) {\n      const int q = S.wc[warp][e] + ranks[k];\n      S.ent[q] = (short)i;\n      S.pos[i] = (short)q;\n    } else if (i < i1) {\n      S.pos[i] = -1;\n    }\n  }\n  CTA_SYNC();  // every entry and position is final before any gather reads it\n}\n\n\n\n// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)\n// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile\n__device__ __forceinline__ float probe_q(float v) {\n  return v;\n}\n__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    if (tk < ntok) {\n      float gt = r[h] * gsc, up = r[2 + h] * gsc;\n      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));\n    }\n  }\n}\n// returns per-token partial sum of squares (2 values) for this lane\'s two tokens\n__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,\n                                      float* sq) {\n  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;\n    sq[h] = v0 * v0 + v1 * v1;\n    if (tk < ntok) {\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);\n    }\n  }\n}\n__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);\n  }\n  if (g == 0) {\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);\n  }\n}\n\n// ---------------------------------------------------------------- the persistent kernel\n\n\n// ---------------------------------------------------------------- skinny path: shared-memory weight ring\n// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.\n// Units of the CTA\'s range stream through OKC_NS smem slots (TMA bulk copies on sm_90, cp.async elsewhere).\n// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.\nconstexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;\n\n\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n#if OKC_PRMTSC\n// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the\n// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes\n// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.\n#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)\n// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the\n// ALU pipe, which the FP4 decode saturates\n#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)\n#endif\n__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(count));\n}\n__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"\n      ::"r"(smem_u32(bar)), "r"(parity) : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n  const size_t blk = (size_t)S.jE[j] * rbs + rb;\n  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,\n                                            uint4 (&x)[2 * NCH]) {\n  const int g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], st = S.jS[j];\n  {\n    const int r = g;\n    if (r < cnt) {\n      const __nv_bfloat16* row;\n      if (PB) row = p.inter + (size_t)(st + r) * ID;\n      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);\n#pragma unroll\n      for (int c = 0; c < NCH; ++c) {\n        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);\n        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);\n      }\n    } else {\n#pragma unroll\n      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);\n    }\n  }\n}\n\nconstexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16\ntemplate <bool PB>\n__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,\n                                             __nv_bfloat16* x1s) {\n  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4\n  const int cnt = S.jC[j], st = S.jS[j];\n  for (int i = lane; i < 8 * 64; i += 32) {\n    const int r = i >> 6, c = i & 63;\n    uint4 v = make_uint4(0, 0, 0, 0);\n    if (8 + r < cnt) {\n      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;\n      v = PB ? __ldcg(src) : __ldg(src);\n    }\n    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;\n  }\n  __syncwarp();\n}\n\n#if SKDYN\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows\n  const int rsh = PB ? RB_B_LOG : RB_A_LOG;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight\n  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;\n  bool exh = poolBase >= nSall;\n  int* pctr = p.ctr + (PB ? 1 : 0);\n  auto take = [&]() -> int {\n    if (snext < v1) return snext++;\n    if (exh) return -1;\n    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);\n    const int v = poolBase + cl;\n    if (v >= nSall) { exh = true; pend = -2; return -1; }\n    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill\n    if (!PB) {\n      const int jj = njF + (v >> rsh);\n      S.dync[jj] += 1;\n      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);\n    }\n    return v;\n  };\n  auto refill = [&](int sl) {\n    const int v = take();\n    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }\n    else if (cpf && preB < nB) {\n      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);\n      S.uslot[sl] = BFLAG | (v0B + preB);\n      ++preB;\n    } else {\n      S.uslot[sl] = -1;\n    }\n  };\n  if (tid == 0)\n    for (int i = pre; i < OKC_NS; ++i) {\n      const int sl = (seq0 + i) % OKC_NS;\n      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) {\n    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);\n    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);\n    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n  }\n  int nproc = 0;\n  for (int i = 0;; ++i) {\n    int v;\n    if (i < nU) {\n      v = v0 + i;  // static units: no slot lookup\n    } else {\n      v = S.uslot[(seq0 + i) % OKC_NS];\n      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B\'s prefetched units follow)\n      v &= ~BFLAG;\n    }\n    const int j = njF + (v >> rsh), rb = v & (rbs - 1);\n    float nwn0 = 0.f, nwn1 = 0.f;\n    int vn = -1;\n    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];\n    if (PB && tid < 128 && vn >= 0) {\n      const int rbq = (vn & ~BFLAG) & (rbs - 1);\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n#if OKC_NW == 16\n    // a warp covers half of an 8-warp K slice: its 4 chunks\' scale bytes are 8 of the slice lane\'s 16\n    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);\n    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);\n#else\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n#endif\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (tid == 0) {\n      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n    ++nproc;\n  }\n  seq = seq0 + nproc;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      if (nU > 0) {\n        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);\n        for (int jj = jf; jj <= jl; ++jj) {\n          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n          atomicAdd(p.doneA + jj, b - a);\n        }\n      }\n      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units\n        const int k = S.dync[jj];\n        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#else\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  if (nU <= 0) return;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  for (int i = pre; i < OKC_NS; ++i) {\n    const int sl = (seq0 + i) % OKC_NS;\n    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }\n  }\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    float nwn0 = 0.f, nwn1 = 0.f;\n    if (PB && tid < 128 && i + 1 < nU) {\n      const int rbq = (v + 1) % rbs;\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) {\n#pragma unroll\n      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i + OKC_NS - nU < nB) {\n      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);\n      ++preB;\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n  }\n  seq = seq0 + nU;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;\n      for (int jj = jf; jj <= jl; ++jj) {\n        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n        atomicAdd(p.doneA + jj, b - a);\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#endif\n\n// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens\n// ---------------------------------------------------------------- fat unit through the smem ring\n// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x\n// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile\n// for the stage is staged by cp.async into two buffers that live in slots 3..4.\nconstexpr int NSF = OKC_NSF;\ntemplate <bool PB>\n__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {\n  const int nub = PB ? UB_B : UB_A;\n  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;\n  if (threadIdx.x == 0) {\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n  }\n}\n\n// ---------------------------------------------------------------- fat units: one continuous stream per CTA\n// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps\n// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit\'s weights).\n// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem\n__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);\n}\n__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N>\n__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory"); }\ntemplate <int NTT> struct WG;\ntemplate <> struct WG<1> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<2> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<3> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<4> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<5> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<6> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<7> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<8> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\n\n// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from\n// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {\n  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads\n  // k block cc at byte offset 32 st\n  const int g = lane >> 2;\n  const uint32_t xb = smem_u32(xs);\n  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired\n  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const int sb = cc & 1;\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);\n    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact\n      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2\n      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)\n      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);\n      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);\n#define FMG0(r) bmul2((r), sg0)\n#define FMG80(r) bmul2((r), sg80)\n#define FMG1(r) bmul2((r), sg1)\n#define FMG81(r) bmul2((r), sg81)\n      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;\n      dq4((&w0.x)[st], r0, r1, r2, r3);\n      dq4((&w1.x)[st], q0, q1, q2, q3);\n      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);\n      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);\n      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);\n      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);\n#undef FMG0\n#undef FMG80\n#undef FMG1\n#undef FMG81\n    }\n    wg_fence();\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);\n      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);\n      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);\n    }\n    wg_commit();\n    if (cc >= 1) {\n      wg_wait<1>();  // the previous chunk\'s group retired: its register set may be rewritten\n#pragma unroll\n      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];\n    }\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];\n  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f\n}\n\n// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {\n  const int g = lane >> 2, t = lane & 3;\n  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);\n#if OKC_NW == 8\n  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);\n#endif\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n#if OKC_NW == 8\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n#endif\n#if OKC_PRMTSC\n    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);\n#if OKC_NW == 8\n    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);\n#endif\n#else\n    const int sh = (cc & 1) * 16;\n    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;\n    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;\n    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];\n    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];\n#endif\n    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;\n#pragma unroll\n    for (int sp = 0; sp < 2; ++sp) {\n      uint32_t a0[2][4], a1[2][4];\n      (void)a1;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int s2 = 2 * sp + h;\n        uint32_t r0, r1, r2, r3;\n        dq4((&w0.x)[s2], r0, r1, r2, r3);\n        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);\n#if OKC_NW == 8\n        dq4((&w1.x)[s2], r0, r1, r2, r3);\n        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);\n#endif\n      }\n#pragma unroll\n      for (int nt = 0; nt < NTT; ++nt) {\n        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);\n        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);\n#endif\n        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);\n#endif\n      }\n    }\n  }\n}\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const int g = lane >> 2, t = lane & 3;\n  int* ctr = p.ctr + (PB ? 1 : 0);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n  uint64_t* fb = S.bars + 5;\n  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);\n  constexpr int NKS = HD / KS;  // 16\n  int u = blockIdx.x;\n  (void)ctr;\n  if (u >= nF) return;\n  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)\n  (void)ubs;\n  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };\n  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete\n    if (PB) {\n      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }\n      CTA_SYNC();\n    }\n  };\n  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };\n  auto stage_x = [&](int j, int ks, int xsl) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int ntl = (cnt + 7) >> 3;\n    const int nrow = ntl * 8;\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n    const int per = nrow * (KS / 8);\n    if (is_nat(j)) {\n      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)\n      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);\n      for (int i = tid; i < per; i += NT) {\n        const int r = i >> 5, ch = i & 31;\n        const bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;\n        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);\n      }\n    } else {\n      for (int i = tid; i < per; i += NT) {\n        int r = i / (KS / 8), c = i - r * (KS / 8);\n        bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;\n        cp_async16(xs + r * XP_FT + c * 8, src, v);\n      }\n    }\n    cp_commit();\n  };\n  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)\n  const __nv_bfloat16* xsrc[8];\n  uint32_t xdst[8];\n  uint32_t xval = 0;\n  int xn = 0;\n  auto prep_x = [&](int j) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);\n    xval = 0;\n    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      const int i = tid + k * NT;\n      const int r = i >> 5, c = i & 31;\n      const bool v = i < per && r < cnt;\n      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;\n      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;\n      xdst[k] = r * XP_FT + c * 8;\n      if (v) xval |= 1u << k;\n    }\n  };\n  auto stage_xp = [&](int ks, int xsl) {\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n#pragma unroll\n    for (int k = 0; k < 8; ++k)\n      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);\n    cp_commit();\n  };\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  int f = S.fseq;  // ring position of the current unit\'s k-stage 0\n  int xq = 0;      // x stage parity counter\n  int j, ub;\n  job_of(u, j, ub);\n#pragma unroll\n  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));\n  wait_A(j);\n  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);\n  while (true) {\n    const int un = u + gridDim.x;\n    int jn = 0, ubn = 0;\n    if (un < nF) job_of(un, jn, ubn);\n    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];\n    const int ntile = (cnt + 7) >> 3;\n    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)\n    const bool nat = is_nat(j);\n    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;\n    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];\n#pragma unroll\n    for (int i = 0; i < FT_T / 8; ++i)\n#pragma unroll\n      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }\n    for (int ks = 0; ks < NKS; ++ks) {\n      if (OKC_XPRE) {\n        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }\n        else cp_commit();\n      } else {\n        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }\n        else cp_commit();\n      }\n      cp_wait<1>();\n      const int q = f + ks, sl = q % NSF;\n      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));\n      if (nat) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // cp.async x writes -> wgmma reads\n      CTA_SYNC();  // x stage visible to every warp\n      const unsigned char* slot = ring + sl * UNIT_BYTES;\n      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);\n      if (nat) {\n        switch (ntc) {\n          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n        }\n      } else {\n        switch (ntc) {\n          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;\n          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;\n        }\n      }\n      CTA_SYNC();  // slot sl and the x stage consumed\n      ++xq;\n      // refill: the stage NSF ahead, in this unit or the next one\n      const int kn = ks + NSF;\n      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);\n      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));\n    }\n    // epilogue of unit u (registers -> global)\n    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;\n    if (!PB) {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);\n#if OKC_NW == 8\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);\n#endif\n        }\n      __threadfence();\n      CTA_SYNC();\n      if (tid == 0) atomicAdd(p.doneA + j, 1);\n    } else {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          float sq0[2], sq1[2];\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);\n#if OKC_NW == 8\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);\n          sq0[0] += sq1[0]; sq0[1] += sq1[1];\n#else\n          (void)sq1;\n#endif\n          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);\n        }\n    }\n    f += NKS;\n    if (un >= nF) break;\n    u = un; j = jn; ub = ubn;\n  }\n  cp_wait<0>();\n  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  if (tid == 0) S.fseq = f;\n  CTA_SYNC();\n}\n\ntemplate <bool PB>\n__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  fat_stream<PB, false>(p, S, xbuf, nF, ubs);\n}\n\n\n\n// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)\n__device__ void early_issue(const Params& p, Smem& S) {\n#if FAST1_ON || OKC_WGS\n  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring\n#endif\n  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region\n    if (threadIdx.x == 0) S.preissued = 0;\n    return;\n  }\n  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);\n  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in\n  // skinny_ring issues the rest after routing, so every CTA\'s first unit is served ahead of the second ones\n  const int n = min(OKC_EARLYN, v1 - v0);\n  if (threadIdx.x == NT - 32) {\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }\n    S.preissued = n > 0 ? n : 0;\n  }\n}\n\n// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost\n#if OKC_WS\n// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)\n// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper\n// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit\'s\n// epilogue, so no CTA-wide barrier sits in the per-unit loop.\n// the last WSBLK units keep their partial buffers until the compute warps\' own epilogues: WSBLK > WSNR deadlocks the\n// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)\nstatic_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");\n#define OKC_WSRF 0\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);\ntemplate <bool PB>\n__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  const int seq0 = seq;\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  float lgs = 0.f;                             // the last phase-B unit\'s epilogue constants (warp 0)\n  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs;\n    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {\n      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);\n      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);\n      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);\n    }\n    if (j != curj) {\n      curj = j;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n    }\n    const int q = seq0 + i;\n    const int sl = q % OKC_NS;\n    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t r0, r1, r2, r3;\n        dq4(ww[st], r0, r1, r2, r3);\n        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    // WSB: the compute warps keep the base loop\'s CTA barrier per unit (slot consumed + partials visible), thread 0\n    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop\n    const int bb = q % NRB;\n    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer\'s previous unit\n    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();\n    if (tid == 0) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n    }\n  }\n  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA\'s last units: epilogues here, not behind the helper\'s queue\n    const int ul = nU - 1 - warp;\n    const int q = seq0 + ul, bb = q % NRB;\n    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;\n    const int gg = lane >> 2, tt = lane & 3;\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    const int n0 = rb * 16 + gg;\n    const float gsc = lgs * TWO62;\n    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = 2 * tt + h;\n      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n      float sq = v0f * v0f + v1f * v1f;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n      }\n      sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n    }\n  }\n  seq = seq0 + nU;\n}\n\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {\n  const int sl = q % OKC_NS;\n  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);\n  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);\n}\n\n__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {\n  const int lane = threadIdx.x & 31;\n  WS_JOIN();  // routing tables and this CTA\'s ranges are ready\n  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\n  const int nA = a1 - a0, N = nA + (b1 - b0);\n  const int njF = S.njF;\n  if (lane == 0)\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;\n  for (int q = 0; q < Nh; ++q) {\n    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q\'s slot once every compute warp released it\n      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));\n      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);\n    }\n    const bool PB = q >= nA;\n    const int v = PB ? b0 + (q - nA) : a0 + q;\n    const int rbs = PB ? RB_B : RB_A;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    const int bb = q % NRB;\n    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again\n    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    if (!PB) {\n      const float gsc = p.gsA[ce] * TWO62;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        if (tk < cnt) {\n          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      }\n      if (q == nA - 1) {  // this CTA\'s phase A is done: credit its units to the jobs\' counters\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) {\n          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;\n          for (int jj = jf; jj <= jl; ++jj) {\n            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);\n            atomicAdd(p.doneA + jj, b - a);\n          }\n        }\n      }\n    } else {\n      const float gsc = p.gsB[ce] * TWO62;\n      const int n0 = rb * 16 + gg;\n      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n  }\n  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n#endif\n\ntemplate <bool BIG, bool PB>\n__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {\n  const float rG = __fdividef(1.f, (float)G);\n  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;\n  auto fcost = [](long long k) -> long long {\n    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B\'s skinny units are slower, so its ratio is lower)\n    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);\n    return k > 0 ? (long long)fc * k : 0;\n  };\n  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level\n  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;\n  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;\n  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };\n  const long long WG = W(G);\n  if (nF > 0 && WG > 0) {\n    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))\n    const float sc = __fdividef((float)nS, (float)WG);\n    auto split = [&](int x) -> int {\n      if (x >= G) return nS;\n      const int v = __float2int_rz((float)W(x) * sc);\n      return v < nS ? v : nS;\n    };\n    v0 = split(c); v1 = split(c + 1);\n  } else {\n    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);\n  }\n}\n\n#if OKC_WGS\n// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)\n// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,\n// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales\n// [grp][warp][g][h][j]; the stage\'s x slice (the job\'s token rows, rounded up to 8, x 256 K as wgmma B core matrices\n// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16\n// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).\n// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a\n// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.\n#define OKC_WGSNX 3                             // x ring slots\nconstexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)\nconstexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage\'s last wgmma retired)\nconstexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job\nconstexpr int WGS_PIECE = 8192 + (CXWGS_SC6 ? 768 : 1024);\nconstexpr int WGS_GBYTES = 4 * WGS_PIECE;                 // one warpgroup\'s weights in a stage\nconstexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K\nconstexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices\nstatic_assert(BX_E + WGS_NX <= 24, "WGS barriers");\nconstexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)\nconstexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]\nconstexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs\n__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {\n#if CXWGS_KZ\n  return p.fixb + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;\n#else\n  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;\n#endif\n}\n__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {\n#if CXWGS_KZ\n  return reinterpret_cast<int*>(p.fixb + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;\n#else\n  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;\n#endif\n}\n// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at\n// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each\n#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)\n#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\nconstexpr unsigned long long wgs_pack8(const int (&c)[8]) {\n  unsigned long long r = 0;\n  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);\n  return r;\n}\nconstexpr int WGS_CA[8] = {OKC_WGSA};\nconstexpr int WGS_CB[8] = {OKC_WGSB};\nconstexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);\nstatic_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");\n// wgs_ranges warp-parallel scan and unit costs: adapted from keell0renz/muse-open-kernel-challenge 890809ce, Apache-2.0 (per Eric [7297]).\n#ifndef CXWGS_WPR\n#define CXWGS_WPR 0\n#endif\n#ifndef CXWGS_U\n#define CXWGS_U 0\n#endif\n#ifndef CXWGS_UB\n#define CXWGS_UB 0\n#endif\n__device__ __forceinline__ uint32_t wgs_unitc(int pb) { return pb ? CXWGS_UB : CXWGS_U; }\n__device__ __forceinline__ int wgs_cost(int pb, int cnt) {\n  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);\n}\n#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)\n#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time\n#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather\n#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B\n#define OKC_WGSFCI 2\n#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)\n__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {\n  (void)tag;\n  mbar_wait(bar, parity);\n}\ntemplate <int NTT> struct WGSMMA;\ntemplate <> struct WGSMMA<1> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<2> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<3> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<4> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<5> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<6> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<7> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<8> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\n// two producer warps: the weights warp streams every stage\'s 36 KB through the weight ring (TMA, lane 0), the x warp\n// gathers every stage\'s x slice into the x ring (cp.async) and, in phase B, first waits for the job\'s phase-A units;\n// so the weights run ahead by the whole ring even while x waits\n// Phase A runs a CTA\'s trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit\'s\n// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase\n// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the\n// order (its first stages wait for phase A\'s units in order).\n__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {\n  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range\'s last stage\n  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;\n}\n__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((threadIdx.x & 31) != 0) return;\n  int ws = 0, n = 0;\n  uint32_t wph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job\n    const unsigned char* base = pb ? p.wBs : p.wAs;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);\n      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);\n      uint64_t* bar = S.bars + BW_F + ws;\n      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_GBYTES;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(WGS_GBYTES) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GBYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }\n    }\n  }\n}\n// x producer: one bulk copy per stage (lane 0): the job\'s x slice for the stage is contiguous in xA (phase A, written\n// by every CTA\'s gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B\nconstexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound\n__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {\n  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the\n  // stage ranges while the consumers gather phase A\'s x\n  asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");\n#if CXWGS_WPR\n  wgs_ranges(p, S);  // all 32 lanes\n#else\n  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n#endif\n  __syncwarp();\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((threadIdx.x & 31) != 0) return;\n  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  uint32_t xph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;\n    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;\n    int curj = -1, npad = 8;\n    const __nv_bfloat16* jb = xsrc;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl;\n      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);\n      if (j != curj) {\n        curj = j;\n        npad = ((S.jC[j] + 7) >> 3) << 3;\n        jb = xsrc + (size_t)S.jrow[j] * HD;\n        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered\n      }\n      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them\n      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\n      asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n      uint64_t* bar = S.bars + BX_F + xs;\n      const uint32_t bytes = (uint32_t)npad * 512u;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\n    }\n  }\n}\n// phase A\'s x gather (all consumer threads of every CTA, once, at the start): this CTA\'s share of the jobs\' padded rows\n// copied into xA\'s per-stage wgmma layout, then counted into xready (padding rows are counted, not written)\n__device__ void wgs_gather(const Params& p, Smem& S) {\n  const int tid = threadIdx.x, nj = S.njF + S.njS;\n  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  // Every job starts on an eight-row boundary. Assign whole row pairs.\n  const int q0 = 2 * muldiv_g(R / 2, blockIdx.x, gridDim.x, rG), q1 = 2 * muldiv_g(R / 2, blockIdx.x + 1, gridDim.x, rG);\n  int j = 0;\n  // all of a batch\'s row loads first, then the stores: one x row at a time was one dependent HBM round trip per row\n  // (the next row\'s load could not move above the previous row\'s store: they may alias), 1.3-7 us at bs256\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\n  constexpr int GB = OKC_GATHB;\n  static_assert(GB > 0 && GB % 2 == 0, "paired gather batches");\n  for (int qb = q0; qb < q1; qb += GB) {\n    uint4 v[GB];\n    uint4* d[GB];\n#pragma unroll\n    for (int k = 0; k < GB; ++k) {\n      // Lane bit 2 owns the row; k bit 0 owns that feature bit.\n      // Each store fills one half of a sector with its paired lane.\n      const int q = qb + (k & ~1) + ((tid >> 2) & 1);\n      const int f = (tid & ~4) | ((k & 1) << 2);\n      d[k] = nullptr;\n      if (q < q1) {\n        while (S.jrow[j + 1] <= q) ++j;\n        const int r = q - S.jrow[j], cnt = S.jC[j];\n        const int ntt = (cnt + 7) >> 3;\n        d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((f >> 5) * ntt + (r >> 3)) * 32 + (f & 31)) * 8 + (r & 7));\n        v[k] = make_uint4(0, 0, 0, 0);\n        if (r < cnt) {\n#if CXWGS_KPERM\n          // KPERM3, alygg77: the four source pairs match the permuted W.\n          const int G = f & 31;\n          const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x +\n              (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (f >> 5) * 256)\n              + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));\n          v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));\n#else\n          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + f);\n#endif\n        }\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < GB; ++k)\n      if (d[k]) *d[k] = v[k];\n  }\n  CTA_SYNC();\n  if (tid == 0) {  // count this CTA\'s rows per job (release: the CTA\'s stores are ordered before by the barrier)\n    int jj = 0;\n    for (int q = q0; q < q1;) {\n      while (S.jrow[jj + 1] <= q) ++jj;\n      const int e = min(q1, S.jrow[jj + 1]);\n      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");\n      q = e;\n    }\n  }\n}\n// Work left from the previous segment, done after the next segment\'s first wgmma group (so the stores and atomics it\n// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split\n// unit\'s share and, if that completes the unit, read the summed partials back and run its epilogue.\nstruct WgsPend { int kind, u, slot, nst; };\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {\n  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];\n  if (!PB) {\n    // SwiGLU straight into xB (phase B\'s per-stage wgmma B layout) instead of row-major inter\n    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;\n    const float gsc = p.gsA[e] * TWO62;\n    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = nt * 8 + 2 * t + h;\n      float v = 0.f;\n      if (tk < cnt) {\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n        v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n      }\n      st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\n                   __float2bfloat16(probe_q(v)));\n    }\n  } else {\n    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)\n    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;\n    const float gsc = p.gsB[e] * TWO62;\n    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = tok0 + h;\n      if (tk < cnt) {\n        // C35: round each complete down sum times its gain exactly once.\n        // Eight feature lanes cover one aligned 32-byte sector per token.\n        const __nv_bfloat162 pair = __floats2bfloat162_rn(d4[h] * w0, d4[2 + h] * w1);\n        const size_t dst = (size_t)(jst + tk) * HD + r16 * 16 + 2 * g;\n        *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + dst) =\n            *reinterpret_cast<const uint32_t*>(&pair);\n      }\n    }\n  }\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {\n  if (pd.kind == 0) return;\n  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);\n  if constexpr (!PB) {\n    if (pd.kind == 1) {\n      // A complete unit is CTA-uniform: every consumer WG has the same unit,\n      // full 16-stage segment and kind1. Publish all four groups after one\n      // collective barrier. Split-unit finishers retain their per-WG path.\n      CTA_SYNC();\n      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n"\n                                ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(4) : "memory");\n      pd.kind = 0;\n      return;\n    }\n  }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;\n  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase\n  if constexpr (DF) {\n  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the\n  // unit\'s last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA\'s end). The others just\n  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts\n  if (pd.kind == 2) {\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(pd.nst) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  pd.kind = 0;\n  } else {\n  if (wt == 0) {\n    int old;\n    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");\n    S.wglast[wg] = old + pd.nst == 16;\n  }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  const bool last = S.wglast[wg];\n  pd.kind = 0;\n  if (!last) return;\n  }\n  asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");\n  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;\n  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\n  // two n-tiles\' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load\n  // waits behind the previous tile\'s stores (they may alias), ntt serialized L2 round trips under full HBM load\n  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\n    float4 v[2];\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) {\n        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);\n        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};\n        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);\n      }\n  }\n  if (wt == 0) *fc = 0;\n  if (!PB) {\n    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n  }\n}\n// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)\ntemplate <bool PB, int NTT>\n__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,\n                                        int& seq, WgsPend& pd) {\n  const int tid = threadIdx.x, lane = tid & 31;\n  const int warp = WARP_IDX(tid);\n  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const uint32_t k16c = (CXWGS_SC6 ? 4u : 16u) + p.zero;  // opaque 16: the scale decode\'s multiply stays an IMAD (FMA pipe)\n  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);\n  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)\n  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas\n  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time\n  constexpr int GS = OKC_WGSGS;\n  uint32_t af[2][GS][4];\n  int prev = -1;  // x slot the last committed group may still read\n  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot\'s offset (the address field cannot\n  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)\n  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);\n  const unsigned char* pc0 = ring + wg * WGS_PIECE;\n  auto stage = [&](auto first) {\n    constexpr bool FIRST = decltype(first)::value;\n    const int ws = seq % WGS_NS, xs = seq % WGS_NX;\n    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\n    const unsigned char* pc = pc0 + ws * UNIT_BYTES;\n    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));\n    // codes and scales one 4-step group at a time (fewer live registers)\n    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);\n#if CXWGS_SC6\n    // keell0renz SC6, with the native /128 operand scale restored.\n    uint32_t sgs[4];\n    {\n      const int tt = wp * 32 + lane;\n      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);\n      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));\n      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;\n      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;\n      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;\n      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x7B807B80u;\n      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x7B807B80u;\n      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x7B807B80u;\n      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x7B807B80u;\n    }\n#elif CXWGS_KPERM\n    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);\n#else\n    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);\n#endif\n#pragma unroll\n    for (int lg = 0; lg < 4; ++lg) {\n      const uint4 cwg = cwn;\n#if !CXWGS_SC6\n#if CXWGS_KPERM\n      const uint2 scg = scs;\n#else\n      const uint2 scg = scn;\n#endif\n#endif\n      if (lg < 3) {\n        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);\n#if !CXWGS_KPERM\n        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);\n#endif\n      } else if (lane == 0) {\n        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free\n      }\n#pragma unroll\n      for (int h = 0; h < 4 / GS; ++h) {\n        const int ci = lg * (4 / GS) + h;  // commit group index in the stage\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          const int js = h * GS + jj;      // k16 step within the 4-step load group\n          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;\n          uint32_t r0, r1, r2, r3;\n          dq4(q, r0, r1, r2, r3);\n          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows\' scales in\n          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer\n#if CXWGS_SC6\n          const uint32_t sgp = sgs[js];\n#else\n          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\n          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x77807780u;\n#endif\n          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);\n          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);\n        }\n        wg_fence();\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          if (FIRST && ci == 0 && jj == 0)\n            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);\n          else\n            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],\n                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));\n        }\n        wg_commit();\n        wg_wait<1>();\n        if (ci == 0) {\n          if (prev >= 0) {  // the previous stage\'s last group just retired: its x slot is free\n            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n            prev = -1;\n          }\n        }\n        // the previous segment\'s deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG\'s\n        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)\n        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);\n      }\n    }\n    prev = xs;\n    ++seq;\n  };\n  stage(std::true_type{});\n#pragma unroll 1\n  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});\n  wg_wait<0>();\n  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }\n  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)\n    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt)\n      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),\n                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");\n    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,\n    // phase B the one holding stage 0\n    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\n    return;\n  }\n  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;\n#pragma unroll\n  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\n  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {\n  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)\n  constexpr int UBL = PB ? 4 : 5;\n  WgsPend pd{0, 0, 0, 0};\n#pragma unroll 1\n  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {\n    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)\n      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);\n      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;\n    }\n    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));\n    // a unit split between CTAs: its fixup slot is the CTA holding its first stage\n    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));\n    const int ntt = (S.jC[u >> UBL] + 7) >> 3;\n    switch (ntt) {\n      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n    }\n    gs += s1 - s0;\n  }\n  wgs_flush<PB>(p, S, pd);\n}\n// cost-weighted stage ranges: per-stage cost by the job\'s n-tiles, a prefix per job and phase (S.wcp, S.wcpB)\n// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run\n// from a cold instruction cache at the start of every launch\n__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {\n  uint32_t acc = 0, accB = 0;\n  for (int j = 0; j < nj; ++j) {\n    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;\n    acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + CXWGS_U) << 5;\n    accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + CXWGS_UB) << 4;\n  }\n  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;\n  S.wtot = acc; S.wtotB = accB;\n}\n// stage at cost position x (phase pb), the stage whose cost interval holds x\n__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n  const int* pre = pb ? S.wcpB : S.wcp;\n  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x\n  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }\n  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);\n#if CXWGS_U || CXWGS_UB\n  const uint32_t U = wgs_unitc(pb), cu = 16u * cs + U;\n  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;\n  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);  // the unit cost sits before its stage 0\n  return (lo << (9 - pb)) + (int)(un * 16u + st);\n#else\n  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);\n#endif\n}\n__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {\n  if (nj == 0) { g0 = 0; g1 = 0; return; }\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);\n  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);\n}\n// this CTA\'s stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same\n__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n  const int nj = S.njF + S.njS;\n#if CXWGS_WPR\n  const int lane = threadIdx.x & 31, G = gridDim.x, c = blockIdx.x;\n  uint32_t carryA = 0, carryB = 0;\n  for (int j0 = 0; j0 < nj; j0 += 32) {\n    const int j = j0 + lane;\n    uint32_t ia = 0, ib = 0;\n    if (j < nj) {\n      ia = ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + CXWGS_U) << 5;\n      ib = ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + CXWGS_UB) << 4;\n    }\n    uint32_t sa = ia, sb = ib;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d), vb = __shfl_up_sync(0xffffffffu, sb, d);\n      if (lane >= d) { sa += va; sb += vb; }\n    }\n    if (j < nj) { S.wcp[j] = (int)(carryA + sa - ia); S.wcpB[j] = (int)(carryB + sb - ib); }\n    carryA += __shfl_sync(0xffffffffu, sa, 31);\n    carryB += __shfl_sync(0xffffffffu, sb, 31);\n  }\n  if (lane == 0) { S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB; }\n  __syncwarp();\n  // lane = 2 pb + k on lanes 0..3 (the other lanes search too and store nothing)\n  const int l4 = lane & 3, pbl = l4 >> 1, kk = l4 & 1;\n  const uint32_t tot = pbl ? carryB : carryA;\n  int res = 0;\n  if (nj != 0) {  // no jobs: every range is empty\n    if (kk == 1 && c == G - 1) res = nj << (9 - pbl);\n    else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);\n  }\n  if (lane < 4) S.wgr[lane] = res;\n  __syncwarp();\n#else\n  wgs_prefix(S, nj);\n  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);\n  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);\n#endif\n}\n// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)\n__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  const int j = s >> (9 - pb);\n#if CXWGS_U || CXWGS_UB\n  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), U = wgs_unitc(pb);\n  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;\n#else\n  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);\n#endif\n  // largest c with floor(tot * c / G) < xe\n  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);\n  if (c > G - 1) c = G - 1;\n  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;\n  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;\n  return c;\n}\n#endif\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {\n  const int njF = S.njF, njS = S.njS;\n  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;\n  const int nS = njS * rbs, nF = njF * ubs;\n  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost\n#if OKC_TINY\n  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units\n#else\n  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }\n#endif\n  const int G = gridDim.x, c = blockIdx.x;\n  int v0, v1;\n  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool\n  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);\n  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A\'s last ring\n  // refills already fetch those units (same split function as phase B uses)\n  int cB0 = 0, cBn = 0;\n  bool cpf = false;\n  if (!PB) {\n    const int nFB = njF * UB_B;\n    if (c >= nFB) {\n      int b1;\n      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);\n      cBn = b1 - cB0;\n      cpf = OKC_CPFF || njF == 0;\n    }\n  }\n#if OKC_WS\n  (void)cpf; (void)cBn;\n  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);\n#else\n  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,\n                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);\n#endif\n}\n\n// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register\n// cap: spills)\n__device__ __forceinline__ float* ss_cur() {\n#if OKC_WGS\n  unsigned long long v;\n  asm volatile("ld.volatile.shared.u64 %0, [%1];\\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));\n  return reinterpret_cast<float*>(v);\n#else\n  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist\n#endif\n}\ntemplate <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {\n  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\n  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);\n  const int tid = threadIdx.x;\n  DBG(0);\n  // programmatic dependent launch: everything below reads the previous kernel\'s outputs (routing, x) or writes\n  // scratch, so wait for it here; without the launch attribute this returns at once\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#if OKC_WS\n  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\n#endif\n#if OKC_WGS\n  if (tid >= NT) {\n    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    return;\n  }\n#endif\n#if FAST1_ON\n  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA\'s first units follow\n  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path\n  if (tid >= NT - 32) {\n    const int ln = tid & 31;\n#if OKC_SPLIT\n    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)\n    S.fcnt[ln] = 0;\n    __syncwarp();\n    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {\n      const int i = i0 + ln;\n      int e = -1;\n      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }\n      const unsigned peers = __match_any_sync(0xffffffffu, e);\n      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));\n    }\n    __syncwarp();\n    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }\n    const int njob = __shfl_sync(0xffffffffu, jincl, 31);\n    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);\n    const float rG1 = __fdividef(1.f, (float)gridDim.x);\n    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);\n    const int n1 = min(OKC_FAST1, v11 - v01);\n    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];\n#pragma unroll\n    for (int i = 0; i < OKC_FAST1; ++i) {\n      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)\n      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;\n    }\n#elif OKC_F1EARLY\n    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the\n    // barriers while they are in flight (the inits used to wait behind the cold loads)\n    uint32_t m = 0;\n    const int E8 = p.M * 8;\n    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;\n    if (ln == 0) {\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)\n      const int e = __ldg(p.topk_ids + i) - p.lo;\n      if (e >= 0 && e < p.nloc) m |= 1u << e;\n    }\n    m = __reduce_or_sync(0xffffffffu, m);\n#endif\n    if (ln == 0) {\n#if OKC_SPLIT || !OKC_F1EARLY\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#endif\n#if OKC_SPLIT\n      const int v0 = v01, n = n1;\n#else\n      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)\n      const float rG = __fdividef(1.f, (float)gridDim.x);\n      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n      const int n = min(OKC_FAST1, v1 - v0);\n#endif\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n#if OKC_SPLIT\n#pragma unroll\n      for (int i = 0; i < OKC_FAST1; ++i) {\n        if (i >= n) break;\n        const int v = v0 + i;\n        const int e = fex[i];\n#else\n      for (int i = 0; i < n; ++i) {\n        const int v = v0 + i;\n        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);\n#endif\n        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;\n        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");\n      }\n      S.preissued = n > 0 ? n : 0;\n    }\n  }\n#endif\n  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later\n  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)\n    asm volatile("prefetch.global.L2 [%0];\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));\n  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)\n    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;\n    uint32_t b;\n    if (ex == 15 && mt == 7) {\n      b = 0xFFFFu;\n    } else {\n      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);\n      v *= 0x1p64f;\n      b = __float_as_uint(sgn ? -v : v) >> 16;\n    }\n    S.lut[i] = b | (b << 16);\n  }\n  if (tid == 0) {\n#if !FAST1_ON\n#if OKC_WGS\n    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),\n    // partial buffer free (the epilogue warpgroup)\n    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n#else\n    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n#endif\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    S.preissued = 0;\n#endif\n    S.seq = 0;\n    S.fseq = 0;\n    S.preissuedB = 0;\n    S.xbuf_ptr = xbuf;\n    // the generation can only change at this launch\'s grid barrier, which every CTA reaches after this point\n#if CXWGS_KZ\n    S.gen = 0;\n    S.ssp = p.ss;  // not read in this build (OKC_WGSFINSS)\n#else\n    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)\n    S.gen = gen;\n    S.ssp = (gen & 1) ? p.ss1 : p.ss;\n#endif\n  }\n#if SKDYN\n  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;\n#endif\n  route(p, S);\n  {  // for wgs_final (this CTA\'s tokens\' 8 route positions; p.ss is call-local and otherwise unused here)\n    const int tkp = blockIdx.x + (tid >> 3) * gridDim.x;\n    if (tkp < p.M) reinterpret_cast<short*>(p.ss)[tkp * 8 + (tid & 7)] = S.pos[tkp * 8 + (tid & 7)];\n  }\n#if OKC_WGS && OKC_WGSPR\n  __threadfence_block();\n  asm volatile("bar.arrive 7, %0;\\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges\n#endif\n  DBG(1);\n#if !CXWGS_KZ\n  {  // the previous launch\'s ss copy and barrier counter are the next launch\'s: zero them now (this CTA\'s share)\n    float* other = (S.gen & 1) ? p.ss : p.ss1;\n    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;\n    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;\n  }\n#endif\n#if OKC_WS\n  if (tid == 0) {  // this CTA\'s unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)\n    const int G = gridDim.x, c = blockIdx.x;\n    const float rG = __fdividef(1.f, (float)G);\n    const int nA = S.njS * RB_A, nB = S.njS * RB_B;\n    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);\n    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);\n  }\n  WS_JOIN();\n#endif\n#if OKC_WGS\n  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)\n    const int nj = S.njF + S.njS;\n    int carry = 0;\n    for (int j0 = 0; j0 < nj; j0 += 32) {\n      const int j = j0 + tid;\n      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;\n      int incl = v;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }\n      if (j < nj) S.jrow[j] = carry + incl - v;\n      carry += __shfl_sync(0xffffffffu, incl, 31);\n    }\n    if (tid == 0) S.jrow[nj] = carry;\n  }\n  CTA_SYNC();\n  // phase A\'s x into xA (this CTA\'s share of the rows), before the producers start: its x reads do not queue behind\n  // every CTA\'s first weight stages\n  wgs_gather(p, S);\n  DBG(7);\n  WS_JOIN();\n  DBG(6);\n  {\n    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n    int seq = 0;\n    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);\n    DBG(2);\n    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);\n    DBG(3);\n  }\n#else\n  run_phase<false, BIG>(p, S, xbuf);\n  DBG(2);\n  run_phase<true, BIG>(p, S, xbuf);\n  DBG(3);\n#endif\n#if OKC_WS\n  WS_JOIN();  // the helper\'s last epilogue stores are visible\n#endif\n  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\n  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered\n}\n\n// the final pass: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]; item = one token\'s whole row (thread = 8 columns)\n__global__ void __launch_bounds__(NT, 1) wgs_final(Params p) {\n  __shared__ float red[(NW + 1) * 8];\n  __shared__ int qs[8];\n  static_assert(HD == NT * 8, "8 columns per thread");\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");  // the next kernel may land now; it waits for this grid before it reads anything\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");  // the whole MoE grid is done and its stores are visible\n  {\n    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;\n    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters\n    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;\n    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;\n    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;\n  }\n  const short* posg = reinterpret_cast<const short*>(p.ss);\n  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n    float wv = 0.f;\n    if (tid < 8) {\n      const int q = posg[tk * 8 + tid];\n      qs[tid] = q;\n      if (q >= 0) wv = p.topk_w[tk * 8 + tid];\n    }\n    CTA_SYNC();\n    float ps[8];\n    uint4 ys[8];\n#pragma unroll\n    for (int sl = 0; sl < 8; ++sl) {\n      ps[sl] = 0.f;\n      const int q = qs[sl];\n      if (q >= 0) {\n        const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)q * HD) + tid);\n        ys[sl] = raw;\n        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x)), f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));\n        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z)), f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));\n        ps[sl] = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;\n      }\n    }\n#pragma unroll\n    for (int sl = 0; sl < 8; ++sl)\n      if (qs[sl] >= 0) {  // uniform over the CTA (one token)\n#pragma unroll\n        for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);\n      }\n    if (lane == 0) {\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];\n    }\n    CTA_SYNC();\n    if (tid < 8) {\n      float tsum = 0.f;\n      for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];\n      red[NW * 8 + tid] = qs[tid] >= 0 ? wv * rsqrtf(tsum * (1.f / HD) + 1e-8f) : 0.f;  // this route\'s r\n    }\n    CTA_SYNC();\n    float acc[8];\n#pragma unroll\n    for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n    for (int sl = 0; sl < 8; ++sl) {\n      if (qs[sl] >= 0) {\n        const float r = red[NW * 8 + sl];\n        const uint4 raw = ys[sl];\n        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x)), f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));\n        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z)), f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));\n        acc[0] += r * f0.x; acc[1] += r * f0.y; acc[2] += r * f1.x; acc[3] += r * f1.y;\n        acc[4] += r * f2.x; acc[5] += r * f2.y; acc[6] += r * f3.x; acc[7] += r * f3.y;\n      }\n    }\n    uint4 o;\n    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n      ow[i] = *reinterpret_cast<uint32_t*>(&v);\n    }\n    // Undo [g0,g8,g1,g9,...] after the single final BF16 rounding.\n    // Adjacent threads own the two halves of one natural 16-column group.\n    const uint32_t lo0 = (o.x & 0xffffu) | (o.y << 16);\n    const uint32_t lo1 = (o.z & 0xffffu) | (o.w << 16);\n    const uint32_t hi0 = (o.x >> 16) | (o.y & 0xffff0000u);\n    const uint32_t hi1 = (o.z >> 16) | (o.w & 0xffff0000u);\n    const bool odd = tid & 1;\n    const uint32_t other0 = __shfl_xor_sync(0xffffffffu, odd ? lo0 : hi0, 1);\n    const uint32_t other1 = __shfl_xor_sync(0xffffffffu, odd ? lo1 : hi1, 1);\n    const uint4 natural = odd ? make_uint4(other0, other1, hi0, hi1)\n                             : make_uint4(lo0, lo1, other0, other1);\n    *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = natural;\n    CTA_SYNC();  // red and qs are reused by the next token\n  }\n}\n\n\n}  // namespace okc\n\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <c10/cuda/CUDAException.h>\n\n// Every launch starts with fresh storage. Only flags, counters and atomic\n// fixup destinations need initialization; every data read is dominated by\n// this call\'s producer (including the padding rows).\n__global__ void wgs218_init(cxwgs461::Params p) {\n  const int i = blockIdx.x * blockDim.x + threadIdx.x;\n  const int step = gridDim.x * blockDim.x;\n  for (int k = i; k < 8 + 1024 + cxwgs461::EMAX; k += step) p.ctr[k] = 0;\n  for (int k = i; k < cxwgs461::EMAX; k += step) p.ss[k] = 0.f;\n  float* fix = p.ybuf + (size_t)cxwgs461::EMAX * cxwgs461::HD;\n  for (size_t k = i; k < cxwgs461::WGS_FIXF; k += step) fix[k] = 0.f;\n}\n\nstatic size_t wgs218_smem() {\n  return ((sizeof(cxwgs461::Smem) + 127) / 128) * 128 +\n         (size_t)cxwgs461::WGS_NS * cxwgs461::UNIT_BYTES +\n         (size_t)cxwgs461::WGS_NX * cxwgs461::WGS_XS;\n}\n\nint64_t wgs218_setup(torch::Tensor weight) {\n  c10::cuda::CUDAGuard guard(weight.device());\n  const size_t sm = wgs218_smem();\n  C10_CUDA_CHECK(cudaFuncSetAttribute(cxwgs461::moe_fused<true>,\n                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));\n  int resident = 0;\n  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(\n      &resident, cxwgs461::moe_fused<true>, cxwgs461::NTL, sm));\n  const auto* prop = at::cuda::getDeviceProperties(weight.get_device());\n  TORCH_CHECK(resident >= 1, "WGS grid must be resident for its barrier");\n  // One CTA per SM, as in the source algorithm; leave the other resources\n  // available to the next programmatic dependent kernel.\n  TORCH_CHECK(prop->multiProcessorCount < cxwgs461::WGS_SLOTS, "WGS fixup slots");\n  return prop->multiProcessorCount;\n}\n\nvoid wgs218_run(torch::Tensor wa, torch::Tensor wb, torch::Tensor ga, torch::Tensor gb,\n               torch::Tensor norm, torch::Tensor x, torch::Tensor ids,\n               torch::Tensor tw, torch::Tensor out, torch::Tensor ib,\n               torch::Tensor fb, torch::Tensor xb, torch::Tensor kb, int64_t grid, bool initialized, int64_t local_start, int64_t local_count) {\n  c10::cuda::CUDAGuard guard(x.device());\n  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous() &&\n              x.dim() == 2 && x.size(1) == 4096 && x.size(0) <= 384, "WGS x");\n  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() &&\n              ids.dim() == 2 && ids.size(0) == x.size(0) && ids.size(1) == 8 &&\n              ((uintptr_t)ids.data_ptr() & 15) == 0, "WGS ids");\n  TORCH_CHECK(tw.scalar_type() == torch::kFloat32 && tw.is_contiguous() &&\n              tw.sizes() == ids.sizes(), "WGS route weights");\n  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() &&\n              out.sizes() == x.sizes(), "WGS output");\n  TORCH_CHECK(ib.numel() >= 8 + 1024 + cxwgs461::EMAX &&\n#if CXWGS_KZ\n              fb.numel() >= cxwgs461::EMAX + (size_t)cxwgs461::EMAX * 4096 && kb.scalar_type() == torch::kFloat32 && kb.numel() >= cxwgs461::WGS_FIXF &&\n#else\n              fb.numel() >= cxwgs461::EMAX + (size_t)cxwgs461::EMAX * 4096 + cxwgs461::WGS_FIXF &&\n#endif\n              xb.numel() >= ((size_t)cxwgs461::EMAX + 2 * (size_t)cxwgs461::WGS_XROWS) * 4096,\n              "WGS scratch extents");\n  cxwgs461::Params p = {};\n  p.wAs = (const unsigned char*)wa.data_ptr(); p.wBs = (const unsigned char*)wb.data_ptr();\n  p.gsA = (const float*)ga.data_ptr(); p.gsB = (const float*)gb.data_ptr();\n  p.normw = (const __nv_bfloat16*)norm.data_ptr();\n  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr();\n  p.topk_w = (const float*)tw.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();\n  TORCH_CHECK(local_start >= 0 && local_count >= 1 && local_count <= 32, "WGS local expert range");\n  p.M = x.size(0); p.lo = (int)local_start; p.nloc = (int)local_count;\n  p.ctr = (int*)ib.data_ptr(); p.doneA = p.ctr + 8;\n  p.ss = (float*)fb.data_ptr(); p.ss1 = reinterpret_cast<float*>(p.ctr + 8 + 1024);\n  p.ybuf = p.ss + cxwgs461::EMAX;\n  p.inter = (__nv_bfloat16*)xb.data_ptr();\n  p.xA = p.inter + (size_t)cxwgs461::EMAX * 4096;\n  p.xB = p.xA + (size_t)cxwgs461::WGS_XROWS * 4096;\n  p.xready = p.ctr + 8 + 512;\n#if CXWGS_KZ\n  p.fixb = (float*)kb.data_ptr();\n  p.doneAs = reinterpret_cast<int*>(p.fixb + (size_t)2 * cxwgs461::WGS_SLOTS * 4 * cxwgs461::WGS_FIXW) + 2 * cxwgs461::WGS_SLOTS * 4;\n#else\n  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)cxwgs461::EMAX * 4096 +\n       (size_t)2 * cxwgs461::WGS_SLOTS * 4 * cxwgs461::WGS_FIXW) +\n       2 * cxwgs461::WGS_SLOTS * 4;\n#endif\n  cudaStream_t stream = at::cuda::getCurrentCUDAStream();\n  // An ordinary launch completes every preceding dependency. The following\n  // persistent launch reads only this initialization and this call\'s inputs.\n#if !CXWGS_KZ\n  if (!initialized) wgs218_init<<<(int)grid, 256, 0, stream>>>(p);\n#endif\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(cxwgs461::NTL);\n  cfg.dynamicSmemBytes = wgs218_smem(); cfg.stream = stream;\n  cudaLaunchAttribute attr = {};\n  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr.val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = &attr; cfg.numAttrs = 1;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cxwgs461::moe_fused<true>, p));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n  cudaLaunchConfig_t cfg2 = {};\n  cfg2.gridDim = dim3((unsigned)(x.size(0) > grid ? 2 * grid : grid)); cfg2.blockDim = dim3(cxwgs461::NT); cfg2.stream = stream;\n  cfg2.attrs = &attr; cfg2.numAttrs = 1;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, cxwgs461::wgs_final, p));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n// Scratch is fresh for this call. The caller records an event after this\n// launch, and the expert stream waits for it before consuming any byte.\nvoid wgs218_initialize(torch::Tensor ib, torch::Tensor fb, int64_t grid) {\n  c10::cuda::CUDAGuard guard(ib.device());\n  TORCH_CHECK(ib.scalar_type() == torch::kInt32 && fb.scalar_type() == torch::kFloat32 &&\n              ib.is_contiguous() && fb.is_contiguous() && ib.device() == fb.device() &&\n              ib.numel() >= 8 + 1024 + cxwgs461::EMAX &&\n              fb.numel() >= cxwgs461::EMAX + (size_t)cxwgs461::EMAX * 4096 + cxwgs461::WGS_FIXF,\n              "WGS initialization scratch");\n  cxwgs461::Params p = {};\n  p.ctr = (int*)ib.data_ptr(); p.ss = (float*)fb.data_ptr();\n  p.ybuf = p.ss + cxwgs461::EMAX;\n  cudaStream_t stream = at::cuda::getCurrentCUDAStream();\n  wgs218_init<<<(int)grid, 256, 0, stream>>>(p);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n'

def _wgs218_stored_pos():
    gather = {6: 4, 7: 0, 8: 1, 15: 3}   # output bit of a half -> source bit of that half
    pos = {}
    for R in range(4):
        for up in range(2):
            for b, o0 in {0: 6, 1: 7, 2: 8, 3: 15}.items():
                o = o0 + 16 * up
                pos[(R, up, b)] = {0: o, 1: (o + 22) % 32, 2: (o + 19) % 32, 3: gather[o0] + 16 * up}[R]
    assert sorted(pos.values()) == list(range(32))
    return pos

def _wgs218_pack_codes_nat(codes, rows):
    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)  # [R, K]
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _WGS218_POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)

def _wgs218_wgs_copy(codes, sf, rows, layout=0):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = _wgs218_pack_codes_nat(_wgs218_kperm_codes(codes) if layout else codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, grp, j
    order = (0, 5, 1, 2, 4, 6, 7, 3) if layout else (0, 5, 1, 6, 2, 4, 7, 3)
    s = s.permute(*order).contiguous().view(nub, 16, 4, 1024)
    if layout == 2:
        s = _wgs218_sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)

_WGS218_POS = _wgs218_stored_pos()

def _wgs218_kperm_src():
    """KPERM3: stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane
    t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all
    four load groups are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k

def _wgs218_kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _wgs218_kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()

def _wgs218_kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _wgs218_kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _wgs218_kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)

def _wgs218_sc6_wgs(s):
    """SC6 WGS piece scales: [..., 1024] bytes (thread t = 8 bytes s0..s7 = [j][h]) -> [..., 768]: plane W (t * 4 B: bytes 4 v_n | piece_n,
    n = 0..3) then plane H (t * 2 B: bytes 4 v_(4+n) | piece_(4+n)); v6 = pieces 0..2, v7 = pieces 3..5 (see harness/make_sc6.py)."""
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()

_WGS218_ON = True

_WGS218_BUILD_LAYOUTS = (3,)

_WGS218_CPP = '\n#include <torch/extension.h>\nint64_t wgs218_setup(torch::Tensor weight);\nvoid wgs218_run(torch::Tensor wa, torch::Tensor wb, torch::Tensor ga, torch::Tensor gb,\n               torch::Tensor norm, torch::Tensor x, torch::Tensor ids,\n               torch::Tensor tw, torch::Tensor out, torch::Tensor ib,\n               torch::Tensor fb, torch::Tensor xb, torch::Tensor kb, int64_t grid, bool initialized, int64_t local_start, int64_t local_count);\n'

def _wgs218_build(layout):
    return load_inline(
        name='cx_moe_fci461_m' + str(layout), cpp_sources=_WGS218_CPP,
        cuda_sources=_WGS218_SOURCE, functions=['wgs218_setup', 'wgs218_run'],
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a',
            '-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1',
            '-DOKC_PRMTSC=1', '-DOKC_DQ7=1', '-DOKC_NS=3', '-DOKC_FNST=4',
            '-DOKC_NSF=3', '-Xptxas=-v',
            '-DCXWGS_KPERM=' + str(int(layout > 0)), '-DCXWGS_SC6=' + str(int(layout >= 2)),
            '-DCXWGS_WPR=' + str(int(layout == 3)), '-DCXWGS_U=160', '-DCXWGS_UB=140', '-DCXWGS_KZ=1'], verbose=False)

_WGS218_PARENT_PREPARE = prepare

def prepare(weights):
    ne = weights['w13'].shape[0]
    good = (ne > 0 and tuple(weights['w13'].shape) == (ne, 8192, 2048) and
            tuple(weights['w2'].shape) == (ne, 4096, 2048) and
            tuple(weights['w13_sf'].shape) == (ne, 8192, 256) and
            tuple(weights['w2_sf'].shape) == (ne, 4096, 256))
    sc6 = good
    if good:
        for name in ('w13_sf', 'w2_sf'):
            b = weights[name].contiguous().view(torch.uint8)
            good = good and bool(((b >= 0x08) & (b <= 0x7e)).all())
            sc6 = sc6 and bool(((b >= 0x40) & (b <= 0x7e)).all())
    layouts = tuple(k for k in _WGS218_BUILD_LAYOUTS if k < 2 or sc6)
    if not good or not layouts:
        return _WGS218_PARENT_PREPARE(weights)
    built = {}
    def build(layout):
        try:
            built[layout] = _wgs218_build(layout)
        except BaseException as error:
            built[layout] = error
    import threading
    workers = [threading.Thread(target=build, args=(layout,)) for layout in layouts]
    started = []
    packs = {}
    try:
        for worker in workers:
            worker.start()
            started.append(worker)
        state = _WGS218_PARENT_PREPARE(weights)
        dev = weights['w13'].device
        rb = torch.arange(4096 // 8, device=dev)
        g = torch.arange(8, device=dev)
        ra = torch.stack((8 * rb[:, None] + g[None, :],
                          4096 + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
        rb = torch.arange(4096, device=dev)
        for layout in layouts:
            # WPR only changes the work-range construction, so reuse exactly
            # the same immutable SC6 weights when both controls are prepared.
            if layout == 3 and 2 in packs:
                packs[layout] = packs[2]
                continue
            packing = min(layout, 2)
            rows = _wgs218_kperm_rows(ra) if layout else ra
            wa = torch.cat([_wgs218_wgs_copy(weights['w13'][e].view(torch.uint8), weights['w13_sf'][e], rows, packing)
                            for e in range(ne)])
            wb = torch.cat([_wgs218_wgs_copy(weights['w2'][e].view(torch.uint8), weights['w2_sf'][e], rb, packing)
                            for e in range(ne)])
            packs[layout] = (wa, wb)
    finally:
        for worker in started:
            worker.join()
    variants = {}
    for layout in layouts:
        module = built[layout]
        if isinstance(module, BaseException):
            raise module
        wa, wb = packs[layout]
        variants[layout] = {'module': module, 'grid': module.wgs218_setup(wa),
                           'layout': layout,
                           'weights': (wa, wb, weights['w13_gs'].float().contiguous(),
                                       weights['w2_gs'].float().contiguous(),
                                       weights['post_norm_w'].contiguous())}
    # C31: these allocations hold only exact +0 between invocations.
    # Device finalizers clear every written fix word, count and flag.
    for variant in variants.values():
        variant['ib'] = torch.zeros(8 + 1024 + 384 * 8, dtype=torch.int32, device=dev)
        variant['kb'] = torch.zeros(2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16,
                                    dtype=torch.float32, device=dev)
    state['wgs239_experts'] = ne
    state['wgs218_variants'] = variants
    state['wgs218'] = variants[max(layouts)]
    return state

_WGS239_PARENT_KERNEL = kernel_fn

def _wgs239_admit(data, state):
    c = data['config']
    x, ids, tw = data['hidden_states'], data['topk_ids'], data['topk_weights']
    m, lo, n = c['bs'], c['local_start'], c['local_count']
    return (_WGS218_ON and 'wgs218' in state and 65 <= m <= 256
            and c['d_hidden'] == c['d_expert'] == 4096 and c['top_k'] == 8
            and 0 <= lo and 1 <= n <= 32 and lo+n <= state['wgs239_experts']
            and tuple(x.shape) == (m, 4096) and x.dtype == torch.bfloat16
            and tuple(ids.shape) == tuple(tw.shape) == (m, 8)
            and ids.dtype == torch.int32 and tw.dtype == torch.float32
            and ids.data_ptr() % 16 == 0
            and all(t.is_cuda and t.is_contiguous() and t.device == x.device
                    for t in (x, ids, tw))
            and x.device == state['wgs218']['weights'][0].device)


def kernel_fn(data, state):
    if not _wgs239_admit(data, state):
        return _WGS239_PARENT_KERNEL(data, state)
    c = data['config']
    x, ids, tw = data['hidden_states'], data['topk_ids'], data['topk_weights']
    lo, n = c['local_start'], c['local_count']
    p = state['wgs218']
    wa, wb, ga, gb, norm = p['weights']
    experts = state['wgs239_experts']
    # Only immutable weight views are sliced; routing stays on the GPU.
    wa = wa.view(experts, -1)[lo:lo+n].reshape(-1)
    wb = wb.view(experts, -1)[lo:lo+n].reshape(-1)
    ga, gb = ga[lo:lo+n], gb[lo:lo+n]
    emax = 384 * 8
    xrows = emax + 8 * (32 + emax // 64 + 8)
    fb = torch.empty(emax + emax * 4096, dtype=torch.float32, device=x.device)
    xb = torch.empty((emax + 2 * xrows) * 4096, dtype=torch.bfloat16, device=x.device)
    out = torch.empty_like(x)
    p['module'].wgs218_run(wa, wb, ga, gb, norm, x, ids, tw, out,
                           p['ib'], fb, xb, p['kb'], p['grid'], True, lo, n)
    return out
