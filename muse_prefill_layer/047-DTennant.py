# okc: problem=muse_prefill_layer
"""Muse Spark decoder layer at prefill shapes, as one H200 runs it under TP8/EP8 (SGLang's
MuseSpark1xDecoderLayer.forward), with custom kernels.

  qkv_gate GEMM (cuBLAS / cuBLASLt)
  qkv_prep (CUDA): QK-norm, RoPE, q -> FP8 (unscaled, as FA3), k/v -> FP8 cache; zeroes the expert counters.
    T <= 4096: aprep = qkv_prep + kv_image in one launch (the image CTAs compute the new keys' k/v rows themselves);
    16K: qprep, then kv_image; full layers with 2048 < T <= 4096: qprep, and fa_fwdb builds its own image
  attention (CUDA): fa_fwd / fa_fwdp / fa_fwdb (FP8 wgmma flash attention with FA3's numerics: FP32-accumulated S,
    FP32 softmax with exp2, P cast to e4m3 only for the PV MMA, FP32-accumulated O; fused output norm * sigmoid(gate))
  o GEMM; attn_bound (CUDA): post-attention norm + residual + pre-FFN norm
  pooler + router hi|lo GEMM; rs_f / rs8p_b (CUDA): routing + pre-expert norm + scatter
  experts (CUDA): moe_msk / moe_gemm BT=64 / moe_fused / moe_gemm BT=256 (W4A16 NVFP4 x BF16)
  gather (Triton): post-expert norm weighted sum; unpooler GEMM
  ffn_bound (CUDA): post-FFN norm + residual + next layer's pre-attention norm
All-reduces are the identity; the T <= 8 all-gather is a zero pad of the unpooler's slice."""

import ctypes as _ct
import glob
import os
from typing import TypedDict

import cupy as cp
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L new tokens per sequence (causal inside the block); 200-16384 here
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases, 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in every judged case
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule (unused here)
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
D_EXPERT = 4096
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
ROUTER_MULT = 0.1767766952966369
ROUTE_EPS = 1e-15
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
FP8 = torch.float8_e4m3fn

# ---- routes by token count T; every branch is on shapes only (CUDA-graph safe)
SLICED_UNPOOL_MAX_TOKENS = 8     # T <= 8: unpooler on this GPU's 1/8 slice, zero-padded (as SGLang)
UNPOOL_SLICE = HIDDEN // 8
FUSED_MAX = 4096                 # T <= 4096: MoE "fused" path (moe_fused for big experts); above: "chain" path
FUSED_ROUTER_MAX_TOKENS = 8192   # T <= 8192: pooler + router hi|lo in one FP32-out GEMM; above: two GEMMs
TH_TINY = 32                     # fused path: experts with <= TH_TINY tokens go to moe_msk
TH_FUSED = 64                    # fused path: experts above this go to moe_fused, the rest to the small kernels
TH_BIG = 64                      # chain path: experts above this go to moe_gemm BT=256, the rest to the small kernels

# ---- kernel configs
BIG = dict(bt=256, st=4, ctas=1, regp=40, regc=232)     # moe_gemm, big experts on the chain path
SMALL = dict(bt=64, st=7, ctas=2, regp=24, regc=104)    # moe_gemm, small experts (2 CTAs per SM; ptxas caps it at 80 regs)
FUSED_BT, FUSED_ST = 256, 4                              # moe_fused
MSK_KSB, MSK_ST, MSK_NTM, MSK_CPS = 4, 3, 4, 2  # moe_msk (4 consumer warps x 32 rows): k-blocks/stage, stages, 8-token tiles, CTAs/SM
FA_NC, FA_ST = 3, 4              # attention: consumer warpgroups (8 query rows each), 256-key stages
APREP_MAX = 4096                 # aprep (qkv_prep + kv_image in one launch) up to here, except on the fa_fwdb path; 16K: qprep + kv_image
QP_TPC = 4                        # qprep: tokens (warps) per CTA
BND_NT, BND_MINB = 512, 2        # boundary kernels: threads per row, min blocks per SM
# cuBLASLt heuristic algo index (of the first 8) per (T, GEMM); each is verified bit-identical to torch in prepare()
LT_PICKS = {753: {"o": 4}, 16384: {"qkv_gate": 7, "o": 6, "pooler": 5, "unpooler": 7}, 3012: {"qkv_gate": 1, "o": 0, "poolrt": 2, "unpooler": 1}}

# NVFP4 -> BF16 dequant constants (see pack_matrix): scale bf16 = sf * 2^SCALE_Y; code bf16 = c * 2^-126
SCALE_Y = 119
SCALE_CEXP = 230                 # bf16 bits of a scale = (byte << 4) + (SCALE_CEXP << 7)
GMUL = 2.0 ** (126 - SCALE_Y)    # folded into the per-expert global scale
# FA3 numerics: the normalized query is cast to FP8 E4M3 unscaled; sm_scale * qk_scale_factor (in log2 units) is applied
# to the FP32 scores in the softmax
FA_SC = 0.125 * 5.4730064863875 * 1.4426950408889634


# =====================================================================================================
# CUDA sources (NVRTC via cupy). Shared header first, then one block per module.
# =====================================================================================================
BASE_SRC = r"""
#include <cuda_bf16.h>
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define STR_(x) #x
#define XSTR(x) STR_(x)

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u64* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_s2g(void* dst, u32 src, u32 bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template<int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// empty asm: pins a register's value ordering against wgmma (the compiler can't see the async accumulator use)
__device__ __forceinline__ void fence_r(u32& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void fence_f(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
"""

# W4A16 helpers shared by the three MoE kernels: in-register E2M1 -> BF16 dequant, wgmma with the weights as
# the register A operand (64 weight rows x N tokens), activation tiles X[ks][token][64] 128B-swizzled in smem.
MOE_COMMON_SRC = r"""
__device__ __forceinline__ void stsm_x4_t(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// SiLU via one MUFU.TANH: g * sigmoid(g) = h + h * tanh(h), h = g / 2
// SiLU as SGLang's silu_and_mul: g / (1 + e^-g) (ex2-based expf and a fast division: FP32-accurate to a few ulp)
__device__ __forceinline__ float tsilu(float g) { return __fdividef(g, 1.f + __expf(-g)); }
__device__ __forceinline__ u32 pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<u32*>(&v);
}
__device__ __forceinline__ u64 make_desc(u32 addr) {
  return (u64)((addr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 lds16(u32 a) { u32 s; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(s) : "r"(a) : "memory"); return s; }
// bf16x2 {lo, lo} / {hi, hi}: ptxas folds these into HMUL2's .H0_H0 / .H1_H1 operand swizzle (no instruction)
__device__ __forceinline__ u32 lo2(u32 y) { u32 d; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}" : "=r"(d) : "r"(y)); return d; }
__device__ __forceinline__ u32 hi2(u32 y) { u32 d; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}" : "=r"(d) : "r"(y)); return d; }
// this thread's scale pair (offset from the block's codes) for m-tile mt: rows g and g + 8, one byte each
__device__ __forceinline__ u32 sc_off(int mt, int lane) { return 4096u + (u32)(mt * 32 + lane) * 2u; }
// scale pair w -> bf16x2 y = (row g scale | row g+8 scale << 16), bits = (byte << 4) + (SCALE_CEXP << 7); s0 / s1 = its broadcasts
#define SC_C0 (((u32)SCALE_CEXP << 7) * 0x10001u)
__device__ __forceinline__ void sc_dec(u32 w, u32& s0, u32& s1) {
  const u32 y = prmt(w, 0u, 0x4140u) * 16u + SC_C0;
  s0 = lo2(y); s1 = hi2(y);
}
// 8 E2M1 codes -> 4 bf16x2 = code * 2^-126. The stored word is GF(2)-linear in the code bits (pack_matrix + _lin_words),
// so each register is one shifted/rotated copy (or q ^ (q >> 8)) under the mask: 8 ops per word
__device__ __forceinline__ void dq8(u32 qw, u32& r0, u32& r1, u32& r2, u32& r3) {
  const u32 M = 0x81C081C0u;
  r0 = (qw << 2) & M;
  r1 = (qw << 6) & M;
  r2 = (qw ^ (qw >> 8)) & M;
  r3 = __funnelshift_r(qw, qw, 4) & M;
}
// one 64-row x 16-k A fragment set (4 words) for wgmma: dequant, times the scale pair
__device__ __forceinline__ void dq_frag(const uint4& q, u32 s0, u32 s1, u32* A) {
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 qw = (j == 0) ? q.x : (j == 1) ? q.y : (j == 2) ? q.z : q.w;
    u32 r0, r1, r2, r3;
    dq8(qw, r0, r1, r2, r3);
    A[4 * j + 0] = hmul2(r0, s0);
    A[4 * j + 1] = hmul2(r1, s1);
    A[4 * j + 2] = hmul2(r2, s0);
    A[4 * j + 3] = hmul2(r3, s1);
  }
}

WGMMA_FNS

template<int N> __device__ __forceinline__ void wgmma(float* d, const u32* a, u64 desc) {
  WGMMA_DISPATCH
}

// stage = X tile (BT tokens x 64 k, 128 B rows) | W codes (4096 B) | W scales (512 B), 1 KB aligned
#define KSTEPS 64
#define WBLK 4608
#define X_BYTES (BT * 128)
#define W_OFF X_BYTES
#define STAGE (((X_BYTES + WBLK) + 1023) / 1024 * 1024)
#define UBYTES (KSTEPS * WBLK)

#define RING_UNR (KSTEPS % (2 * ST) == 0)
// k-step with a compile-time ring slot (RING_UNR): woff = this thread's code offset (lw * 16)
template<int N>
__device__ __forceinline__ void kstepc(float* acc, u32* Acur, u32* Aprev, u32 sbase, u64 dbase, u64* full, u64* empty, const int slot,
                                       u32 ph, bool has_prev, u32 woff, u32 soff, int lane) {
  mbar_wait(&full[slot], ph);
  const u32 sa = sbase + slot * STAGE;
  uint4 q;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(sa + W_OFF + woff) : "memory");
  u32 s0, s1;
  sc_dec(lds16(sa + W_OFF + soff), s0, s1);
  dq_frag(q, s0, s1, Acur);
  wg_fence();
  const u64 d0 = dbase + (u64)(slot * (STAGE >> 4));
  #pragma unroll
  for (int j = 0; j < 4; ++j) wgmma<N>(acc, Acur + 4 * j, d0 + 2 * j);
  wg_commit();
  wg_wait<1>();
  #pragma unroll
  for (int i = 0; i < 16; ++i) fence_r(Aprev[i]);
  if (has_prev && lane == 0) mbar_arrive(&empty[(slot + ST - 1) % ST]);
}

// Per-CTA expert table: experts sorted by count (desc); each split into nt token tiles of `base` rows
// (balanced, multiple of 8, <= BT); pre = prefix sum of tiles. Work unit u = tile G = u / R, row tile rt = u % R.
struct Tables { int ord[32]; int cnt[32]; int base[32]; int pre[33]; float gs[32]; };

__device__ __forceinline__ int decode(const Tables& tb, int u, int R, int& e, int& row0, int& rows, int& rt) {
  const int G = u / R;
  rt = u - G * R;
  int k = 0;
  #pragma unroll 1
  while (tb.pre[k + 1] <= G) ++k;
  e = tb.ord[k];
  row0 = (G - tb.pre[k]) * tb.base[k];
  rows = min(tb.base[k], tb.cnt[k] - row0);
  return k;
}
"""

# Grouped wgmma GEMMs (moe_gemm, moe_fused): 1 producer warp (bulk copies) + 2 consumer warpgroups (64 weight rows
# each, N = the tile's tokens rounded up to 8); 384 threads. Mode 1: w13 (8192 rows -> SiLU(gate) * up, 4096 features
# out), mode 2: w2 (4096 rows out).
MOE_WG_SRC = r"""
// k-step with a runtime ring slot (for an ST that does not divide KSTEPS / 2): shared addresses as u32, the slot's
// stage / barrier / descriptor offsets derived from it (warp-uniform: ptxas keeps them in uniform registers)
__device__ __forceinline__ void mbar_wait_a(u32 a, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(a), "r"(parity) : "memory");
}
template<int N>
__device__ __forceinline__ void kstep(float* acc, u32* Acur, u32* Aprev, u32 sbase, u32 fbase, u64 dbase, u32& slot, u32& ph,
                                      u32& prev_slot, bool has_prev, u32 woff, u32 soff, int lane) {
  mbar_wait_a(fbase + slot * 8, ph);
  const u32 sa = sbase + slot * STAGE;
  uint4 q;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(sa + W_OFF + woff) : "memory");
  u32 s0, s1;
  sc_dec(lds16(sa + W_OFF + soff), s0, s1);
  dq_frag(q, s0, s1, Acur);
  wg_fence();
  const u64 d0 = dbase + (u64)(slot * (STAGE >> 4));
  #pragma unroll
  for (int j = 0; j < 4; ++j) wgmma<N>(acc, Acur + 4 * j, d0 + 2 * j);
  wg_commit();
  // keep one wgmma group in flight: the previous step's A registers and stage are free after wait<1>
  wg_wait<1>();
  #pragma unroll
  for (int i = 0; i < 16; ++i) fence_r(Aprev[i]);
  if (has_prev && lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(fbase + (ST + prev_slot) * 8) : "memory");
  prev_slot = slot;
  if (++slot == ST) { slot = 0; ph ^= 1u; }
}

#if FUSED
// the w13 tile counter bump (release) once this CTA's pending intermediate store has completed
__device__ __forceinline__ void flush_pend(int*& pend) {
  if (pend) {
    bulk_wait0();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(pend) : "memory");
    pend = nullptr;
  }
}
#endif

// one unit: 64 k-steps (A0 / A1 alternate, one wgmma group in flight), then the epilogue into stage_out and one
// bulk store per 64-feature slab
template<int N>
__device__ __forceinline__ void consume(int mode, u8* smem, u64* full, u64* empty, u32& it, int wg, int v, int lane, int tid,
                                        float gs, u8* outp, size_t out_stride, int rows, u8* stage_out, int* sig, int*& pend) {
  float acc[N / 2];
  #pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  u32 A0[16], A1[16];
  const u32 woff = (u32)((wg * 4 + v) * 32 + lane) * 16;
  const u32 soff = sc_off(wg * 4 + v, lane);
#if RING_UNR
  {
    const u32 sbase = smem_u32(smem);
    const u64 dbase = make_desc(sbase);
    u32 ph = 0u;
    #pragma unroll
    for (int j = 0; j < ST; j += 2) {
      kstepc<N>(acc, A0, A1, sbase, dbase, full, empty, j, ph, j > 0, woff, soff, lane);
      kstepc<N>(acc, A1, A0, sbase, dbase, full, empty, j + 1, ph, true, woff, soff, lane);
    }
    #pragma unroll 1
    for (int r = 1; r < KSTEPS / ST; ++r) {
      ph ^= 1u;
      #pragma unroll
      for (int j = 0; j < ST; j += 2) {
        kstepc<N>(acc, A0, A1, sbase, dbase, full, empty, j, ph, true, woff, soff, lane);
        kstepc<N>(acc, A1, A0, sbase, dbase, full, empty, j + 1, ph, true, woff, soff, lane);
      }
    }
  }
  const u32 prev_slot = ST - 1;
#else
  u32 prev_slot = 0, slot = it & 0xffffu, ph = it >> 16;
  const u32 sbase = smem_u32(smem), fbase = smem_u32(full);
  const u64 dbase = make_desc(sbase);
  kstep<N>(acc, A0, A1, sbase, fbase, dbase, slot, ph, prev_slot, false, woff, soff, lane);
  kstep<N>(acc, A1, A0, sbase, fbase, dbase, slot, ph, prev_slot, true, woff, soff, lane);
  #pragma unroll 1
  for (int ks = 2; ks < KSTEPS; ks += 2) {
    kstep<N>(acc, A0, A1, sbase, fbase, dbase, slot, ph, prev_slot, true, woff, soff, lane);
    kstep<N>(acc, A1, A0, sbase, fbase, dbase, slot, ph, prev_slot, true, woff, soff, lane);
  }
  it = slot | (ph << 16);
#endif
  wg_wait<0>();
  #pragma unroll
  for (int i = 0; i < N / 2; ++i) fence_f(acc[i]);
  #pragma unroll
  for (int i = 0; i < 16; ++i) fence_r(A1[i]);
  if (lane == 0) mbar_arrive(&empty[prev_slot]);

  if (mode == 1) {
    // gate/up rows are interleaved by pack order, so each thread holds (g0, g1, u0, u1) quads
#if FUSED
    if (tid == 0) { flush_pend(pend); bulk_wait_read0(); }
#else
    if (tid == 0) bulk_wait_read0();
#endif
    named_bar(1, 256);
    const u32 so = smem_u32(stage_out);
    const int chunk = wg * 4 + v;
    #pragma unroll
    for (int i = 0; i < N / 8; i += 4) {
      u32 r[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int b = (i + q) * 4;
        if (b < N / 2) {
          const float g0 = acc[b] * gs, g1 = acc[b + 1] * gs, u0 = acc[b + 2] * gs, u1 = acc[b + 3] * gs;
          r[q] = pack_bf16(tsilu(g0) * u0, tsilu(g1) * u1);
        } else r[q] = 0u;
      }
      const int tok = (i + (lane >> 3)) * 8 + (lane & 7);
      stsm_x4_t(so + tok * 128 + ((chunk ^ (tok & 7)) << 4), r[0], r[1], r[2], r[3]);
    }
    fence_async_smem();
    named_bar(1, 256);
#if FUSED
    // the tile counter is bumped once the store has completed: at this CTA's next mode-1 epilogue, before its
    // first mode-2 unit, or at exit (flush_pend)
    if (tid == 0) { bulk_s2g(outp, so, rows * 128); bulk_commit(); pend = sig; }
#else
    if (tid == 0) { bulk_s2g(outp, so, rows * 128); bulk_commit(); }
#endif
  } else {
    if (v == 0 && lane == 0) bulk_wait_read0();
    named_bar(2 + wg, 128);
    const u32 so = smem_u32(stage_out + wg * X_BYTES);
    #pragma unroll
    for (int i = 0; i < N / 8; i += 2) {
      const int b = i * 4;
      const u32 r0 = pack_bf16(acc[b] * gs, acc[b + 1] * gs);
      const u32 r1 = pack_bf16(acc[b + 2] * gs, acc[b + 3] * gs);
      const u32 r2 = b + 4 < N / 2 ? pack_bf16(acc[b + 4] * gs, acc[b + 5] * gs) : 0u;
      const u32 r3 = b + 4 < N / 2 ? pack_bf16(acc[b + 6] * gs, acc[b + 7] * gs) : 0u;
      const int qq = lane >> 3;
      const int tok = (i + (qq >> 1)) * 8 + (lane & 7);
      const int chunk = 2 * v + (qq & 1);
      stsm_x4_t(so + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
    }
    fence_async_smem();
    named_bar(2 + wg, 128);
    if (v == 0 && lane == 0) { bulk_s2g(outp + wg * out_stride, so, rows * 128); bulk_commit(); }
  }
}

// warp 0: the expert table of the experts with cmin < count <= cmax (gs1 -> tb.gs, gs2 -> s_gs2 if given)
__device__ __forceinline__ void build_tables(Tables& tb, const int* counts, const float* gs1, const float* gs2, float* s_gs2,
                                             int cmin, int cmax, int lane) {
  int c = counts[lane];
  if (c <= cmin || c > cmax) c = 0;
  int rank = 0;
  #pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int cj = __shfl_sync(0xffffffffu, c, j);
    rank += (cj > c) || (cj == c && j < lane);
  }
  tb.ord[rank] = lane;
  tb.cnt[rank] = c;
  tb.gs[rank] = gs1[lane] * GMUL;
  if (gs2) s_gs2[rank] = gs2[lane] * GMUL;
  __syncwarp();
  const int ck = tb.cnt[lane];
  int base = 0, nt = 0;
  if (ck > 0) {
    const int n0 = (ck + BT - 1) / BT;
    base = min(BT, ((ck + n0 - 1) / n0 + 7) / 8 * 8);
    nt = (ck + base - 1) / base;
  }
  tb.base[lane] = base;
  int xs = nt;
  #pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, xs, o); if (lane >= o) xs += y; }
  tb.pre[lane + 1] = xs;
  if (lane == 0) tb.pre[0] = 0;
}

// producer: the 64 stages of one unit (X tile rows of this token tile + the weight block of row tile rt)
__device__ __forceinline__ void produce(u8* smem, u64* full, u64* empty, u32& it, const u8* xb, const u8* wb, int Tp, u32 nv) {
  #pragma unroll 1
  for (int ks = 0; ks < KSTEPS; ++ks, ++it) {
    const u32 slot = it % ST;
    mbar_wait(&empty[slot], ((it / ST) & 1) ^ 1);
    mbar_expect_tx(&full[slot], nv * 128 + WBLK);
    const u32 sa = smem_u32(smem + slot * STAGE);
    bulk_g2s(sa, xb + (size_t)ks * Tp * 128, nv * 128, &full[slot]);
    bulk_g2s(sa + W_OFF, wb + (size_t)ks * WBLK, WBLK, &full[slot]);
  }
}
"""

# Experts whose count is in (cmin, cmax], one GEMM (MODE) per launch
MOE_GEMM_SRC = r"""
template<int MODE>
__global__ void __launch_bounds__(384, CTAS)
moe_gemm(const u8* __restrict__ wq, const float* __restrict__ gscale, const u8* __restrict__ xin, u8* __restrict__ out,
         const int* __restrict__ counts, int Tp, int cmin, int cmax)
{
  constexpr int R = MODE == 1 ? 64 : 32;   // 128-row weight tiles per expert
  extern __shared__ __align__(1024) u8 smem_raw[];
  u8* smem = (u8*)(((size_t)smem_raw + 1023) & ~(size_t)1023);
  u8* stage_out = smem + ST * STAGE;
  u64* full = (u64*)(stage_out + (MODE == 1 ? X_BYTES : 2 * X_BYTES));
  u64* empty = full + ST;
  __shared__ Tables tb;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wg = warp >> 2, v = warp & 3;
  if (warp == 0) build_tables(tb, counts, gscale, nullptr, nullptr, cmin, cmax, lane);
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = tb.pre[32] * R;
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 " XSTR(REGP) ";\n");
    if (v == 0 && lane == 0) {
      u32 it = 0;
      for (int u = blockIdx.x; u < total; u += gridDim.x) {
        int e, row0, rows, rt;
        decode(tb, u, R, e, row0, rows, rt);
        produce(smem, full, empty, it, xin + ((size_t)e * KSTEPS * Tp + row0) * 128, wq + (size_t)(e * R + rt) * UBYTES, Tp,
                (u32)((rows + 7) / 8 * 8));
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 " XSTR(REGC) ";\n");
  u32 it = 0;
  int *sig = nullptr, *pend = nullptr;
  for (int u = blockIdx.x; u < total; u += gridDim.x) {
    int e, row0, rows, rt;
    const float gs = tb.gs[decode(tb, u, R, e, row0, rows, rt)];
    const int nv = (rows + 7) / 8;
    const size_t tile = (size_t)Tp * 128;
    u8* outp = out + ((size_t)(e * KSTEPS + (MODE == 1 ? rt : 2 * rt)) * Tp + row0) * 128;
    switch (nv) {
      CONSUME_CASES
    }
  }
  if (tid == 0 || (MODE == 2 && tid == 128)) bulk_wait0();
}
"""

# Both GEMMs in one persistent launch (fused path, experts with > cmin tokens): units [0, 64 * tiles) are w13,
# then [64 * tiles, 96 * tiles) w2. A w2 unit's producer waits (acquire) until the 64 w13 units of its token
# tile have stored their intermediate; the counters live in ctr[8 + tile] and the last CTA out resets them.
MOE_FUSED_SRC = r"""
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}

__global__ void __launch_bounds__(384, 1)
moe_fused(const u8* __restrict__ wq1, const float* __restrict__ gs1, const u8* __restrict__ wq2, const float* __restrict__ gs2,
          const u8* __restrict__ xin, u8* __restrict__ act, u8* __restrict__ yout, const int* __restrict__ counts,
          int* __restrict__ ctr, int Tp, int cmin)
{
  extern __shared__ __align__(1024) u8 smem_raw[];
  u8* smem = (u8*)(((size_t)smem_raw + 1023) & ~(size_t)1023);
  u8* stage_out = smem + ST * STAGE;
  u64* full = (u64*)(stage_out + 2 * X_BYTES);
  u64* empty = full + ST;
  __shared__ Tables tb;
  __shared__ float s_gs2[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wg = warp >> 2, v = warp & 3;
  if (warp == 0) build_tables(tb, counts, gs1, gs2, s_gs2, cmin, 1 << 30, lane);
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int ntile = tb.pre[32];
  const int total1 = ntile * 64, total = ntile * 96;
  int* tcnt = ctr + 8;
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (v == 0 && lane == 0) {
      u32 it = 0;
      for (int u = blockIdx.x; u < total; u += gridDim.x) {
        const int mode = u < total1 ? 1 : 2;
        const int R = mode == 1 ? 64 : 32;
        const int uu = mode == 1 ? u : u - total1;
        int e, row0, rows, rt;
        decode(tb, uu, R, e, row0, rows, rt);
        if (mode == 2) {
          const int* c = tcnt + uu / R;
          while (ld_acquire(c) < 64) __nanosleep(64);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        produce(smem, full, empty, it, (mode == 1 ? xin : act) + ((size_t)e * KSTEPS * Tp + row0) * 128,
                (mode == 1 ? wq1 : wq2) + (size_t)(e * R + rt) * UBYTES, Tp, (u32)((rows + 7) / 8 * 8));
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  u32 it = 0;
  int* pend = nullptr;
  const size_t tile = (size_t)Tp * 128;
  for (int u = blockIdx.x; u < total; u += gridDim.x) {
    const int mode = u < total1 ? 1 : 2;
    const int R = mode == 1 ? 64 : 32;
    const int uu = mode == 1 ? u : u - total1;
    int e, row0, rows, rt;
    const int k = decode(tb, uu, R, e, row0, rows, rt);
    const float gs = mode == 1 ? tb.gs[k] : s_gs2[k];
    const int nv = (rows + 7) / 8;
    u8* outp = (mode == 1 ? act : yout) + ((size_t)(e * KSTEPS + (mode == 1 ? rt : 2 * rt)) * Tp + row0) * 128;
    int* sig = tcnt + uu / R;
    if (mode == 2 && tid == 0) flush_pend(pend);
    switch (nv) {
      CONSUME_CASES
    }
  }
  if (tid == 0) flush_pend(pend);
  if (tid == 0 || tid == 128) bulk_wait0();
  // the last CTA out resets the tile counters for the next launch
  named_bar(1, 256);
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&ctr[0], 1) == (int)gridDim.x - 1) {
      for (int i = 0; i < ntile; ++i) tcnt[i] = 0;
      ctr[0] = 0;
      __threadfence();
    }
  }
}
"""

# moe_msk: one GEMM (MODE 1 / 2, like moe_gemm) for experts with <= 32 tokens, mma.sync m16n8k16 instead of wgmma.
# One work unit = (expert, 128-row weight tile) with all of the expert's tokens (<= 8 * MSK_NTM): 4 consumer warps
# (32 weight rows each: two m16 tiles) + 1 producer warp, MSK_KSB k-blocks of 64 per stage, NT 8-token n-tiles.
MOE_MSK_SRC = r"""
#define MSK_XB (MSK_NTM * 8 * 128)
#define MSK_WB (MSK_KSB * WBLK)
#define MSK_STAGE ((MSK_WB + MSK_KSB * MSK_XB + 127) / 128 * 128)
#define MSK_NS (64 / MSK_KSB)
#define MSK_OB 4096

__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 q; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(a) : "memory"); return q;
}

template<int NT, int MODE>
__device__ __forceinline__ void msk_unit(u32 sbase, u64* full, u64* empty, u32& slot, u32& ph, u8* stage_out, u8* outp, size_t xstride,
                                         int rows, float gs, int warp, int lane, int tid) {
  float acc[2][NT][4];
  #pragma unroll
  for (int m = 0; m < 2; ++m)
    #pragma unroll
    for (int n = 0; n < NT; ++n)
      #pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;
  // stage W: [kbi][WBLK]; this warp's m-tiles M0 = 2 * warp and M0 + 1
  const int M0 = 2 * warp;
  const u32 woff = (u32)(M0 * 512 + lane * 16);
  const u32 soA = sc_off(M0, lane), soB = sc_off(M0 + 1, lane);
  const int lt = lane & 7, lq = lane >> 3;
  #pragma unroll 1
  for (int s = 0; s < MSK_NS; ++s) {
    mbar_wait(&full[slot], ph);
    const u32 sa = sbase + slot * MSK_STAGE;
    #pragma unroll
    for (int kbi = 0; kbi < MSK_KSB; ++kbi) {
      const u32 wa = sa + kbi * WBLK;
      const uint4 q0 = lds128(wa + woff), q1 = lds128(wa + woff + 512);
      const u32 sc0 = lds16(wa + soA), sc1 = lds16(wa + soB);
      u32 s00, s01, s10, s11;
      sc_dec(sc0, s00, s01);
      sc_dec(sc1, s10, s11);
      const u32 xa = sa + MSK_WB + kbi * MSK_XB;
      #pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        u32 b[NT][4];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
          const int tok = n * 8 + lt;
          ldsm_x4(xa + tok * 128 + (((4 * jp + lq) ^ lt) << 4), b[n][0], b[n][1], b[n][2], b[n][3]);
        }
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * jp + jj;
          const u32 w0 = (j == 0) ? q0.x : (j == 1) ? q0.y : (j == 2) ? q0.z : q0.w;
          const u32 w1 = (j == 0) ? q1.x : (j == 1) ? q1.y : (j == 2) ? q1.z : q1.w;
          u32 r0, r1, r2, r3, t0, t1, t2, t3;
          dq8(w0, r0, r1, r2, r3);
          dq8(w1, t0, t1, t2, t3);
          const u32 a0 = hmul2(r0, s00), a1 = hmul2(r1, s01), a2 = hmul2(r2, s00), a3 = hmul2(r3, s01);
          const u32 c0 = hmul2(t0, s10), c1 = hmul2(t1, s11), c2 = hmul2(t2, s10), c3 = hmul2(t3, s11);
          #pragma unroll
          for (int n = 0; n < NT; ++n) {
            mma16816(acc[0][n], a0, a1, a2, a3, b[n][2 * jj], b[n][2 * jj + 1]);
            mma16816(acc[1][n], c0, c1, c2, c3, b[n][2 * jj], b[n][2 * jj + 1]);
          }
        }
      }
    }
    mbar_arrive(&empty[slot]);   // every consumer thread (count 128): no warp sync needed
    if (++slot == MSK_ST) { slot = 0; ph ^= 1u; }
  }
  // epilogue: stage_out = [kb][32 tok][128 B] (mode 1: 1 kb, mode 2: 2 kbs), 32 tokens per pass
  const u32 so = smem_u32(stage_out);
  #pragma unroll
  for (int h = 0; h < (NT + 3) / 4; ++h) {
    if (tid == 0) bulk_wait_read0();
    named_bar(1, 128);
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int M = M0 + m;
      if (MODE == 1) {
        u32 r[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          if (4 * h + q < NT) {
            const float* a = acc[m][4 * h + q];
            r[q] = pack_bf16(tsilu(a[0] * gs) * (a[2] * gs), tsilu(a[1] * gs) * (a[3] * gs));
          } else r[q] = 0u;
        }
        const int tok = lq * 8 + lt;
        stsm_x4_t(so + tok * 128 + ((M ^ lt) << 4), r[0], r[1], r[2], r[3]);
      } else {
        const u32 ob = so + (M >> 2) * MSK_OB;
        const int v = M & 3;
        #pragma unroll
        for (int i = 4 * h; i < NT && i < 4 * h + 4; i += 2) {
          const float* a = acc[m][i];
          const u32 r0 = pack_bf16(a[0] * gs, a[1] * gs), r1 = pack_bf16(a[2] * gs, a[3] * gs);
          u32 r2 = 0u, r3 = 0u;
          if (i + 1 < NT) { const float* b2 = acc[m][i + 1]; r2 = pack_bf16(b2[0] * gs, b2[1] * gs); r3 = pack_bf16(b2[2] * gs, b2[3] * gs); }
          const int tok = (i - 4 * h + (lq >> 1)) * 8 + lt;
          const int chunk = 2 * v + (lq & 1);
          stsm_x4_t(ob + tok * 128 + ((chunk ^ lt) << 4), r0, r1, r2, r3);
        }
      }
    }
    fence_async_smem();
    named_bar(1, 128);
    if (tid == 0) {
      const int rr = min(32, rows - 32 * h);
      #pragma unroll
      for (int k = 0; k < MODE; ++k) bulk_s2g(outp + k * xstride + (size_t)h * 32 * 128, so + k * MSK_OB, rr * 128);
      bulk_commit();
    }
  }
}

template<int MODE>
__global__ void __launch_bounds__(160, MSK_CPS)
moe_msk(const u8* __restrict__ wq, const float* __restrict__ gscale, const u8* __restrict__ xin, u8* __restrict__ out,
        const int* __restrict__ counts, int Tp, int cmin, int cmax)
{
  constexpr int R = MODE == 1 ? 64 : 32;   // 128-row weight tiles per expert
  extern __shared__ __align__(128) u8 smem_raw[];
  u8* smem = smem_raw;
  u8* stage_out = smem + MSK_ST * MSK_STAGE;
  u64* full = (u64*)(stage_out + MODE * MSK_OB);
  u64* empty = full + MSK_ST;
  __shared__ int s_ord[32], s_cnt[32];
  __shared__ float s_gs[32];
  __shared__ int s_ne;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (warp == 0) {
    int c = counts[lane];
    if (c <= cmin || c > cmax) c = 0;
    int rank = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j);
      rank += (cj > c) || (cj == c && j < lane);
    }
    s_ord[rank] = lane;
    s_cnt[rank] = c;
    s_gs[rank] = gscale[lane] * GMUL;
    const unsigned bal = __ballot_sync(0xffffffffu, c > 0);
    if (lane == 0) s_ne = __popc(bal);
  }
  if (tid == 0) {
    for (int s = 0; s < MSK_ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 128); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = s_ne * R;
  const size_t xstride = (size_t)Tp * 128;
  if (warp == 4) {
    if (lane == 0) {
      u32 slot = 0, ph = 1;
      for (int u = blockIdx.x; u < total; u += gridDim.x) {
        const int G = u / R, rt = u - G * R;
        const int e = s_ord[G], rows = s_cnt[G];
        const u32 nv = (u32)((rows + 7) & ~7);
        const u8* xb = xin + (size_t)e * 64 * xstride;
        const u8* wb = wq + (size_t)(e * R + rt) * (64 * WBLK);
        #pragma unroll 1
        for (int s = 0; s < MSK_NS; ++s) {
          mbar_wait(&empty[slot], ph);
          mbar_expect_tx(&full[slot], MSK_WB + MSK_KSB * nv * 128);
          const u32 sa = smem_u32(smem + slot * MSK_STAGE);
          bulk_g2s(sa, wb + (size_t)s * MSK_KSB * WBLK, MSK_KSB * WBLK, &full[slot]);
          #pragma unroll
          for (int k = 0; k < MSK_KSB; ++k)
            bulk_g2s(sa + MSK_WB + k * MSK_XB, xb + (size_t)(s * MSK_KSB + k) * xstride, nv * 128, &full[slot]);
          if (++slot == MSK_ST) { slot = 0; ph ^= 1u; }
        }
      }
    }
    return;
  }
  const u32 sbase = smem_u32(smem);
  u32 slot = 0, ph = 0;
  for (int u = blockIdx.x; u < total; u += gridDim.x) {
    const int G = u / R, rt = u - G * R;
    const int e = s_ord[G], rows = s_cnt[G];
    const float gs = s_gs[G];
    u8* outp = out + ((size_t)(e * 64 + MODE * rt) * Tp) * 128;
    const int n8 = (rows + 7) >> 3;
    MSK_CASES
  }
  if (tid == 0) bulk_wait0();
}
"""

# Attention. kv_image builds per (request, kv head, 128-key tile) a 16 KB image:
# K tile (64 B rows, 64B-swizzled) | V^T tile (128 B rows, 128B-swizzled), zero past the request's keys.
# fa_fwd: one CTA per (row tile of 8 * NC query rows x 8 heads of one kv head, key split); NC consumer
# warpgroups (one per 8 query rows -> 64 GQA rows) + 1 producer warpgroup streaming 256-key stages.
# fa_fwdp: the same as a persistent kernel (132 CTAs looping over units), used on sliding layers with no split.
FA_SRC = r"""
#include <cuda_fp16.h>
#define INFINITY __int_as_float(0x7f800000)
// sigmoid(g) = 1 / (1 + e^-g) (FP32-accurate to a few ulp)
__device__ __forceinline__ float tsig(float g) { return __fdividef(1.f, 1.f + __expf(-g)); }

#define DH64 (32u | (2u << 30))    /* descriptor hi word: K-major, 64B swizzle, SBO 512 */
#define DH128 (64u | (1u << 30))   /* K-major, 128B swizzle, SBO 1024 */
__device__ __forceinline__ u64 mkd(u32 lo, u32 hi) { u64 d; asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(hi)); return d; }
// FA3 numerics: S (f32, 64x128) = Q K^T with FP32 accumulation; softmax in FP32 with exp2 (ex2.approx.f32, as FA3);
// P cast to e4m3 only as the PV operand; O (f32, 64x64) += P V with FP32 accumulation; row sums of the FP32 P.
__device__ __forceinline__ void wg_qk(float* d, u64 da, u64 db, int acc) {
  QK_ASM
}
__device__ __forceinline__ void wg_pv(float* d, const u32* a, u64 db) {
  PV_ASM
}
__device__ __forceinline__ float ex2a(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
/* 4 FP32 values -> 4 e4m3 bytes (a in the lowest byte), round to nearest even, saturating (as FA3's cast) */
__device__ __forceinline__ u32 f8x4(float a, float b, float c, float d) {
  u32 r;
  asm("{\n .reg .b16 l, h;\n cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n mov.b32 %0, {l, h};\n}"
      : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}

extern "C" __global__ void kv_image(const u8* __restrict__ kc, const u8* __restrict__ vc, const int* __restrict__ page_table,
                                   int pt_stride, const int* __restrict__ seqlens, u8* __restrict__ img, int NT, int ps, int L, int win)
{
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory");

  __shared__ __align__(16) u8 vs[128][144];
  const int b = blockIdx.y, jt = blockIdx.x, i = threadIdx.x;
  const int S = seqlens[b];
  const int j = (win ? max(0, S - L - (win - 1)) >> 7 : 0) + jt;
  if (j * 128 >= S + 128) return;   // one zero tile past the end (odd last 256-key step)
  const int key = j * 128 + i;
  uint4 kr[8], vr[8];
  if (key < S) {
    const long long row = (long long)page_table[(long long)b * pt_stride + key / ps] * ps + key % ps;
    const uint4* kp = reinterpret_cast<const uint4*>(kc + row * 128);
    const uint4* vp = reinterpret_cast<const uint4*>(vc + row * 128);
    #pragma unroll
    for (int c = 0; c < 8; ++c) { kr[c] = kp[c]; vr[c] = vp[c]; }
  } else {
    #pragma unroll
    for (int c = 0; c < 8; ++c) { kr[c] = make_uint4(0, 0, 0, 0); vr[c] = kr[c]; }
  }
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int h = c >> 2, cc = c & 3;
    u8* dst = img + ((size_t)(b * 2 + h) * NT + jt) * 16384 + i * 64 + ((cc ^ ((i >> 1) & 3)) << 4);
    *reinterpret_cast<uint4*>(dst) = kr[c];
    *reinterpret_cast<uint4*>(&vs[i][c * 16]) = vr[c];
  }
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int idx = q * 128 + i;
    const int n4 = idx & 15, cc = (idx >> 4) & 7, h = idx >> 7;
    u32 o[4][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k0 = 16 * cc + 2 * t;
      const int col = h * 64 + 4 * n4;
      const u32 w0 = *reinterpret_cast<const u32*>(&vs[k0][col]), w1 = *reinterpret_cast<const u32*>(&vs[k0 + 1][col]);
      const u32 w2 = *reinterpret_cast<const u32*>(&vs[k0 + 8][col]), w3 = *reinterpret_cast<const u32*>(&vs[k0 + 9][col]);
      const u32 a = __byte_perm(w0, w1, 0x5140), bb = __byte_perm(w2, w3, 0x5140);
      const u32 c = __byte_perm(w0, w1, 0x7362), d = __byte_perm(w2, w3, 0x7362);
      o[0][t] = __byte_perm(a, bb, 0x5410); o[1][t] = __byte_perm(a, bb, 0x7632);
      o[2][t] = __byte_perm(c, d, 0x5410); o[3][t] = __byte_perm(c, d, 0x7632);
    }
    #pragma unroll
    for (int dd = 0; dd < 4; ++dd) {
      const int n = 4 * n4 + dd;
      u8* dst = img + ((size_t)(b * 2 + h) * NT + jt) * 16384 + 8192 + n * 128 + ((cc ^ (n & 7)) << 4);
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[dd][0], o[dd][1], o[dd][2], o[dd][3]);
    }
  }
}

#ifndef PD
#define PD 0
#endif
#define QT (8 * NC)
#define CREG 160
#define SST 16384      /* one 128-key image: K (8 KB, 64B swizzle) | V^T (8 KB, 128B swizzle) */
#define SST2 (2 * SST) /* a stage: two consecutive images (one 32 KB bulk copy) */

// S = Q K^T for one 128-key image (head dim 64: two k32 steps), FP32 accumulator
__device__ __forceinline__ void issue_qk(float* S, u32 qaddr, u32 st) {
  wg_fence();
  const u32 ql = ((qaddr & 0x3FFFF) >> 4) | 0x10000u, kl = ((st & 0x3FFFF) >> 4) | 0x10000u;
  wg_qk(S, mkd(ql, DH64), mkd(kl, DH64), 0);
  wg_qk(S, mkd(ql + 2, DH64), mkd(kl + 2, DH64), 1);
  wg_commit();
}
// O += P V for one 128-key image (four k32 steps), FP32 accumulator
__device__ __forceinline__ void issue_pv(float* o, const u32* P, u32 st) {
  #pragma unroll
  for (int i = 0; i < 32; ++i) fence_f(o[i]);
  wg_fence();
  const u32 vl = (((st + 8192) & 0x3FFFF) >> 4) | 0x10000u;
  #pragma unroll
  for (int s = 0; s < 4; ++s) wg_pv(o, P + 4 * s, mkd(vl + 2 * s, DH128));
  wg_commit();
}

/* FA3's online softmax over one image, in FP32. Thread element i (0..63): row g (+8 if (i >> 1) & 1), key column
   8 (i >> 2) + 2t + (i & 1). m = running row max of the raw scores; P = 2^(S sc - (m sc - 8)) with exp2 =
   ex2.approx.f32 (FA3's FP8 max offset 8: P <= 256); l = l * 2^((m_old - m) sc) + sum(P) (the FP32 P, as FA3);
   al = pending O rescale (applied before the next PV). Masked keys (outside [lo, hi] relative to column 2t) are -inf. */
template<bool MASK, bool FP = false>
__device__ __forceinline__ void softmax_img(float* S, float& al0, float& al1, float& m0, float& m1, float& l0, float& l1, float sc,
                                            int lo0, int hi0, int lo1, int hi1, u32* Pf = nullptr) {
  if (MASK) {
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int off = 8 * (i >> 2) + (i & 1);
      const bool r1 = (i >> 1) & 1;
      if (off < (r1 ? lo1 : lo0) || off > (r1 ? hi1 : hi0)) S[i] = -INFINITY;
    }
  }
  float a0 = fmaxf(S[0], S[1]), a1 = fmaxf(S[2], S[3]), c0 = fmaxf(S[4], S[5]), c1 = fmaxf(S[6], S[7]);
  #pragma unroll
  for (int i = 8; i < 64; i += 8) {
    a0 = fmaxf(a0, fmaxf(S[i], S[i + 1])); a1 = fmaxf(a1, fmaxf(S[i + 2], S[i + 3]));
    c0 = fmaxf(c0, fmaxf(S[i + 4], S[i + 5])); c1 = fmaxf(c1, fmaxf(S[i + 6], S[i + 7]));
  }
  float x0 = fmaxf(a0, c0), x1 = fmaxf(a1, c1);
  x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
  x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
  if (x0 > m0) { al0 = ex2a((m0 - x0) * sc); m0 = x0; }
  if (x1 > m1) { al1 = ex2a((m1 - x1) * sc); m1 = x1; }
  const float b0 = fmaf(m0, sc, -8.f), b1 = fmaf(m1, sc, -8.f);
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  #pragma unroll
  for (int i = 0; i < 64; i += 4) {
    S[i] = ex2a(fmaf(S[i], sc, -b0)); S[i + 1] = ex2a(fmaf(S[i + 1], sc, -b0));
    S[i + 2] = ex2a(fmaf(S[i + 2], sc, -b1)); S[i + 3] = ex2a(fmaf(S[i + 3], sc, -b1));
    if (i == 0) { s0 = S[0]; s1 = S[1]; s2 = S[2]; s3 = S[3]; } else { s0 += S[i]; s1 += S[i + 1]; s2 += S[i + 2]; s3 += S[i + 3]; }
    if (FP && (i & 4)) {   // fused pack of the register pair (i - 4, i) (layout as pack_p)
      const float* x = S + (i - 4);
      Pf[(i - 4) >> 2] = f8x4(x[0], x[1], x[4], x[5]);
      Pf[((i - 4) >> 2) + 1] = f8x4(x[2], x[3], x[6], x[7]);
    }
  }
  l0 = fmaf(l0, al0, s0 + s1); l1 = fmaf(l1, al1, s2 + s3);
}
/* P (e4m3, the PV A operand: k32 chunk s = keys 32s..32s+31 in registers P[4s..4s+3]) from the FP32 probabilities */
__device__ __forceinline__ void pack_p(const float* S, u32* P) {
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float* x = S + 16 * s;
    P[4 * s + 0] = f8x4(x[0], x[1], x[4], x[5]);
    P[4 * s + 1] = f8x4(x[2], x[3], x[6], x[7]);
    P[4 * s + 2] = f8x4(x[8], x[9], x[12], x[13]);
    P[4 * s + 3] = f8x4(x[10], x[11], x[14], x[15]);
  }
}
__device__ __forceinline__ void rescale_o(float* o, float al0, float al1) {
  if (al0 != 1.f || al1 != 1.f) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) o[i] *= ((i >> 1) & 1) ? al1 : al0;
  }
}

/* unit u -> row tile rt (reversed: the longest causal rows go first), key split s, request b, kv head h, and
   its range of whole 256-key stages [j0, j0 + 2n) (in 128-key tiles); kend: keys at or past it are masked */
#define FA_UNIT \
  const int rt = nrt - 1 - u % nrt; \
  const int s = (u / nrt) % ns, bh = u / (nrt * ns), b = bh >> 1, h = bh & 1; \
  const int Sb = cache_seqlens[b], seq = Sb - L; \
  const int q0 = rt * QT; \
  const int qlast = min(L, q0 + QT) - 1; \
  const int kmax = seq + qlast + 1; \
  const int jb = win ? max(0, seq - (win - 1)) >> 7 : 0; \
  const int jlo = win ? max(0, seq + q0 - (win - 1)) >> 7 : 0; \
  const int ntiles = ((kmax + 127) >> 7) - jlo; \
  const int nst = (ntiles + 1) >> 1; \
  const int st0 = (int)((long long)s * nst / ns), st1 = (int)((long long)(s + 1) * nst / ns); \
  const int j0 = jlo + 2 * st0; \
  const int n = st1 - st0; \
  const int kend = min(128 * (jlo + 2 * st1), kmax); \
  const u8* kvsrc = img + ((long long)(b * 2 + h) * NT - jb) * 16384; \
  const int lo_from = win ? seq + qlast - (win - 1) : -(1 << 30); \
  const int wm = win ? win - 1 : (1 << 30);

/* smem: Q (4 KB per consumer WG) | ST stages of 2 images | barriers */
#define FA_SETUP \
  extern __shared__ u8 smem_raw[]; \
  u8* smem = (u8*)(((size_t)smem_raw + 1023) & ~(size_t)1023); \
  u8* qs = smem; \
  u8* kv = smem + NC * 4096; \
  u64* full = (u64*)(kv + ST * SST2); \
  u64* empty = full + ST; \
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, wi = (tid >> 5) & 3;

#define FA_INIT \
  if (tid == 0) { \
    for (int i = 0; i < ST; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], NC); } \
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); \
  } \
  __syncthreads();

/* this WG's 8 query rows x 8 heads (64 GQA rows) of FP8 Q into smem (64B swizzle), then per-thread row limits */
#define FA_LOAD_Q \
  { \
    u8* qw = qs + wg * 4096; \
    _Pragma("unroll") \
    for (int x = 0; x < 2; ++x) { \
      const int idx = x * 128 + tw, R = idx >> 2, c = idx & 3; \
      const int qi = q0 + 8 * wg + (R >> 3); \
      uint4 v = make_uint4(0, 0, 0, 0); \
      if (qi < L) v = *reinterpret_cast<const uint4*>(q8 + ((size_t)(b * L + qi) * 16 + 8 * h + (R & 7)) * 64 + c * 16); \
      *reinterpret_cast<uint4*>(qw + R * 64 + ((c ^ ((R >> 1) & 3)) << 4)) = v; \
    } \
    fence_async_smem(); \
    named_bar(1 + wg, 128); \
  } \
  const u32 qaddr = __shfl_sync(0xffffffffu, smem_u32(qs + wg * 4096), 0); \
  const int g = lane >> 2, t = lane & 3; \
  const int R0 = 16 * wi + g; \
  const int lim0 = seq + q0 + 8 * wg + (R0 >> 3), lim1 = seq + q0 + 8 * wg + ((R0 + 8) >> 3); \
  const int mask_from = seq + q0 - 127;

/* no split: O / l, RMSNorm over the head's 64 dims (spread over the quad), times sigmoid(gate), bf16 */
#define FA_FINALIZE \
    _Pragma("unroll") \
    for (int hr = 0; hr < 2; ++hr) { \
      const int R = R0 + 8 * hr; \
      const int qi = q0 + 8 * wg + (R >> 3); \
      const float inv = 1.f / (hr ? l1 : l0); \
      float ss = 0.f; \
      _Pragma("unroll") \
      for (int i = 0; i < 32; i += 4) { const float a = o[i + 2 * hr] * inv, c = o[i + 2 * hr + 1] * inv; ss += a * a + c * c; } \
      ss += __shfl_xor_sync(0xffffffffu, ss, 1); \
      ss += __shfl_xor_sync(0xffffffffu, ss, 2); \
      const float r = rsqrtf(ss / 64.f + 1e-5f) * inv; \
      if (qi < L) { \
        const size_t tok = (size_t)(b * L + qi); \
        const int hd = 8 * h + (R & 7); \
        const __nv_bfloat16* gp = gate + tok * gstride + hd * 64; \
        __nv_bfloat16* op = out + tok * 1024 + hd * 64; \
        _Pragma("unroll") \
        for (int i = 0; i < 32; i += 4) { \
          const int col = (i >> 2) * 8 + 2 * t; \
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gp + col); \
          const float g0 = __bfloat162float(gv.x), g1 = __bfloat162float(gv.y); \
          const float y0 = o[i + 2 * hr] * r * tsig(g0), y1 = o[i + 2 * hr + 1] * r * tsig(g1); \
          *reinterpret_cast<__nv_bfloat162*>(op + col) = __floats2bfloat162_rn(y0, y1); \
        } \
      } \
    }

/* split: unnormalized O and (m, l) per row to opart / ml for the combine kernel (m in the log2 units of P: m sc - 8) */
#define FA_STORE_PARTIAL \
  _Pragma("unroll") \
  for (int hr = 0; hr < 2; ++hr) { \
    const int R = R0 + 8 * hr; \
    const int qi = q0 + 8 * wg + (R >> 3); \
    if (qi < L) { \
      const size_t prow = (size_t)s * T16 + (size_t)(b * L + qi) * 16 + 8 * h + (R & 7); \
      float* op = opart + prow * 64; \
      _Pragma("unroll") \
      for (int i = 0; i < 32; i += 4) { \
        const int col = (i >> 2) * 8 + 2 * t; \
        *reinterpret_cast<float2*>(op + col) = make_float2(o[i + 2 * hr], o[i + 2 * hr + 1]); \
      } \
      const float mm = hr ? m1 : m0; \
      if (t == 0) *reinterpret_cast<float2*>(ml + prow * 2) = make_float2(mm < -1.0e38f ? -INFINITY : mm * slf - 8.f, hr ? l1 : l0); \
    } \
  }

/* the consumer loop over this unit's images (128 keys each; stage GC + k / 2 of the ring): QK of image k (in turn)
   overlaps PV of image k - 1; a stage is released right after the PV of its second image completes (the last one
   after the loop). An odd last image past kend (the zero tile) is skipped. */
#define FA_SOFTMAX(k) \
      _Pragma("unroll") \
      for (int i = 0; i < 64; ++i) fence_f(S[i]); \
      { \
        const int kbase = 128 * (j0 + (k)), c = kbase + 2 * t; \
        if (kbase > mask_from || kbase < lo_from || kbase + 128 > kend) { \
          const int lo0 = lim0 - wm - c, hi0 = min(lim0, kend - 1) - c, lo1 = lim1 - wm - c, hi1 = min(lim1, kend - 1) - c; \
          softmax_img<true>(S, al0, al1, m0, m1, l0, l1, slf, lo0, hi0, lo1, hi1); \
        } else { \
          softmax_img<false>(S, al0, al1, m0, m1, l0, l1, slf, 0, 0, 0, 0); \
        } \
      }
#define IMG_ADDR(k) smem_u32(kv + ((gc0 + ((k) >> 1)) % ST) * SST2 + ((k) & 1) * SST)

/* the consumer loop over this unit's images (128 keys each; stage GC + k / 2 of the ring): QK of image k and PV of
   image k - 1 are issued together; softmax(k) runs once QK(k) is done (PV(k - 1) still in flight); P(k) is packed once
   PV(k - 1) completes, and a stage is released right after the PV of its second image (the last one after the loop).
   An odd last image past kend (the zero tile) is skipped. Image 0 is peeled (no wgmma in a branch). The warpgroups run
   unsynchronized (no issue-order ring: with FP32 softmax it only added waits). */
#if PD
#define FA_SOFTMAX_P(k, PC) \
      _Pragma("unroll") \
      for (int i = 0; i < 64; ++i) fence_f(S[i]); \
      { \
        const int kbase = 128 * (j0 + (k)), c = kbase + 2 * t; \
        if (kbase > mask_from || kbase < lo_from || kbase + 128 > kend) { \
          const int lo0 = lim0 - wm - c, hi0 = min(lim0, kend - 1) - c, lo1 = lim1 - wm - c, hi1 = min(lim1, kend - 1) - c; \
          softmax_img<true, true>(S, al0, al1, m0, m1, l0, l1, slf, lo0, hi0, lo1, hi1, PC); \
        } else { \
          softmax_img<false, true>(S, al0, al1, m0, m1, l0, l1, slf, 0, 0, 0, 0, PC); \
        } \
      }
/* PD: two P register sets. Step k: QK(k) issued; wait<1> retires PV(k - 2) (O and P(k - 2) free); O rescale; PV(k - 1)
   issued; wait<1> retires QK(k); softmax(k) writes e4m3 P(k) straight into the free set (no pack phase, no PV wait
   before it). Every stage's two images are processed (an odd last one is the fully masked zero tile). */
#define FA_STEP(k, PP, PC) \
    { \
      if (!((k) & 1)) { const u32 gs = gc0 + ((k) >> 1); mbar_wait(&full[gs % ST], (gs / ST) & 1); } \
      issue_qk(S, qaddr, IMG_ADDR(k)); \
      wg_wait<1>(); \
      _Pragma("unroll") \
      for (int i = 0; i < 32; ++i) fence_f(o[i]); \
      _Pragma("unroll") \
      for (int i = 0; i < 16; ++i) fence_r(PC[i]); \
      if (((k) & 1) && (k) >= 3 && tw == 0) mbar_arrive(&empty[(gc0 + (((k) - 2) >> 1)) % ST]); \
      rescale_o(o, al0, al1); \
      issue_pv(o, PP, IMG_ADDR((k) - 1)); \
      al0 = 1.f; al1 = 1.f; \
      wg_wait<1>(); \
      FA_SOFTMAX_P(k, PC) \
    }
#define FA_LOOP(GC) \
  float o[32]; \
  _Pragma("unroll") \
  for (int i = 0; i < 32; ++i) o[i] = 0.f; \
  float m0 = -3.0e38f, m1 = -3.0e38f, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f; \
  float S[64]; u32 P0[16], P1[16]; \
  const u32 gc0 = (GC); \
  if (n > 0) { \
    mbar_wait(&full[gc0 % ST], (gc0 / ST) & 1); \
    issue_qk(S, qaddr, IMG_ADDR(0)); \
    wg_wait<0>(); \
    FA_SOFTMAX_P(0, P0) \
    _Pragma("unroll 1") \
    for (int k = 1; k < 2 * n - 1; k += 2) { \
      FA_STEP(k, P0, P1) \
      FA_STEP(k + 1, P1, P0) \
    } \
    FA_STEP(2 * n - 1, P0, P1) \
    wg_wait<0>(); \
    _Pragma("unroll") \
    for (int i = 0; i < 32; ++i) fence_f(o[i]); \
    _Pragma("unroll") \
    for (int i = 0; i < 16; ++i) fence_r(P0[i]); \
    rescale_o(o, al0, al1); \
    issue_pv(o, P1, IMG_ADDR(2 * n - 1)); \
    wg_wait<0>(); \
    _Pragma("unroll") \
    for (int i = 0; i < 32; ++i) fence_f(o[i]); \
    _Pragma("unroll") \
    for (int i = 0; i < 16; ++i) fence_r(P1[i]); \
    if (tw == 0) mbar_arrive(&empty[(gc0 + n - 1) % ST]); \
  } \
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 1); \
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#else
#define FA_LOOP(GC) \
  float o[32]; \
  _Pragma("unroll") \
  for (int i = 0; i < 32; ++i) o[i] = 0.f; \
  float m0 = -3.0e38f, m1 = -3.0e38f, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f; \
  float S[64]; u32 P[16]; \
  const u32 gc0 = (GC); \
  if (n > 0) { \
    const int nimg = min(2 * n, (kend - 128 * j0 + 127) >> 7); \
    mbar_wait(&full[gc0 % ST], (gc0 / ST) & 1); \
    issue_qk(S, qaddr, IMG_ADDR(0)); \
    wg_wait<0>(); \
    FA_SOFTMAX(0) \
    pack_p(S, P); \
    _Pragma("unroll 2") \
    for (int k = 1; k < nimg; ++k) { \
      if (!(k & 1)) { const u32 gs = gc0 + (k >> 1); mbar_wait(&full[gs % ST], (gs / ST) & 1); } \
      issue_qk(S, qaddr, IMG_ADDR(k)); \
      rescale_o(o, al0, al1); \
      issue_pv(o, P, IMG_ADDR(k - 1)); \
      al0 = 1.f; al1 = 1.f; \
      wg_wait<1>(); \
      FA_SOFTMAX(k) \
      wg_wait<0>(); \
      _Pragma("unroll") \
      for (int i = 0; i < 32; ++i) fence_f(o[i]); \
      _Pragma("unroll") \
      for (int i = 0; i < 16; ++i) fence_r(P[i]); \
      if (!(k & 1) && tw == 0) mbar_arrive(&empty[(gc0 + ((k - 1) >> 1)) % ST]); \
      pack_p(S, P); \
    } \
    rescale_o(o, al0, al1); \
    issue_pv(o, P, IMG_ADDR(nimg - 1)); \
    wg_wait<0>(); \
    _Pragma("unroll") \
    for (int i = 0; i < 32; ++i) fence_f(o[i]); \
    _Pragma("unroll") \
    for (int i = 0; i < 16; ++i) fence_r(P[i]); \
    if (tw == 0) mbar_arrive(&empty[(gc0 + ((nimg - 1) >> 1)) % ST]); \
  } \
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 1); \
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

#endif

#define FA_CONSUME \
  asm volatile("setmaxnreg.inc.sync.aligned.u32 " XSTR(CREG) ";\n"); \
  const int tw = tid & 127; \
  FA_LOAD_Q \
  FA_LOOP(0)

#define FA_ARGS const u8* __restrict__ q8, const u8* __restrict__ img, const int* __restrict__ cache_seqlens, \
       float* __restrict__ opart, float* __restrict__ ml, const __nv_bfloat16* __restrict__ gate, int gstride, \
       __nv_bfloat16* __restrict__ out, int B, int L, int NT, int nrt, int ns, int T16, \
       float slf, u32 sl2, int win

extern "C" __global__ void __launch_bounds__(128 * (NC + 1), 1)
fa_fwd(FA_ARGS)
{
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory");

  FA_SETUP
  const int u = blockIdx.x;
  FA_UNIT
  FA_INIT
  if (wg == NC) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (tid == NC * 128) {
      for (int it = 0; it < n; ++it) {
        const u32 slot = it % ST;
        mbar_wait(&empty[slot], ((it / ST) & 1) ^ 1);
        mbar_expect_tx(&full[slot], SST2);
        bulk_g2s(smem_u32(kv + slot * SST2), kvsrc + (size_t)(j0 + 2 * it) * 16384, SST2, &full[slot]);
      }
    }
    return;
  }
  FA_CONSUME
  if (ns == 1) {
    FA_FINALIZE
    return;
  }
  FA_STORE_PARTIAL
}

__device__ __forceinline__ int fb_ld_acq(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void cp16(u32 dst, const void* src, u32 n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
/* build image tile jt (absolute key tile j) of request b with the 96 builder threads (bt = 0..95); layout as kv_image.
   K rows are copied global -> global (swizzled), V rows go through smem (cp.async) and are transposed into V^T 16 B
   vectors stored straight to global; then every builder fences and bt 0 releases the flag. */
__device__ __forceinline__ void fb_build(const u8* __restrict__ kc, const u8* __restrict__ vc, const int* __restrict__ page_table, int pt_stride,
                                         int ps, int S, int b, int j, int jt, int NT, u8* __restrict__ img, u8* vsm, int* flag, int rd, int bt, int* done) {
  u8* t0 = img + ((size_t)(b * 2) * NT + jt) * 16384;
  #pragma unroll 1
  for (int r = bt; r < 128; r += 96) {
    const int key = j * 128 + r;
    const bool ok = key < S;
    const long long row = ok ? (long long)page_table[(long long)b * pt_stride + key / ps] * ps + key % ps : 0;
    const uint4* kp = reinterpret_cast<const uint4*>(kc + row * 128);
    const u8* vp = vc + row * 128;
    const u32 n = ok ? 16u : 0u;
    const u32 sv = smem_u32(vsm) + r * 144;
    #pragma unroll
    for (int c = 0; c < 8; ++c) cp16(sv + 16 * c, vp + 16 * c, n);
    asm volatile("cp.async.commit_group;" ::: "memory");
    #pragma unroll
    for (int c = 0; c < 8; c += 2) {
      const uint4 x0 = ok ? kp[c] : make_uint4(0, 0, 0, 0), x1 = ok ? kp[c + 1] : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(t0 + (c >> 2) * (NT * 16384) + r * 64 + (((c & 3) ^ ((r >> 1) & 3)) << 4)) = x0;
      *reinterpret_cast<uint4*>(t0 + ((c + 1) >> 2) * (NT * 16384) + r * 64 + ((((c + 1) & 3) ^ ((r >> 1) & 3)) << 4)) = x1;
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  named_bar(14, 96);
  #pragma unroll 1
  for (int idx = bt; idx < 256; idx += 96) {
    const int n4 = idx & 15, cc = (idx >> 4) & 7, h = idx >> 7;
    const int col = h * 64 + 4 * n4;
    u8* dst = t0 + h * (NT * 16384) + 8192 + ((cc ^ ((4 * n4) & 7)) << 4) + 4 * n4 * 128;
    #pragma unroll 1
    for (int d2 = 0; d2 < 4; d2 += 2) {
      const u32 s0 = 0x0040u + (u32)d2 * 0x0011u, s1 = s0 + 0x0011u;
      u32 o0[4], o1[4];
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int k0 = 16 * cc + 2 * t;
        const u32 w0 = *reinterpret_cast<const u32*>(vsm + k0 * 144 + col), w1 = *reinterpret_cast<const u32*>(vsm + (k0 + 1) * 144 + col);
        const u32 w2 = *reinterpret_cast<const u32*>(vsm + (k0 + 8) * 144 + col), w3 = *reinterpret_cast<const u32*>(vsm + (k0 + 9) * 144 + col);
        o0[t] = __byte_perm(__byte_perm(w0, w1, s0), __byte_perm(w2, w3, s0), 0x5410u);
        o1[t] = __byte_perm(__byte_perm(w0, w1, s1), __byte_perm(w2, w3, s1), 0x5410u);
      }
      // dims nn = 4 n4 + d2 (+1): chunk position cc ^ (nn & 7)
      const int nn0 = 4 * n4 + d2;
      *reinterpret_cast<uint4*>(t0 + h * (NT * 16384) + 8192 + nn0 * 128 + ((cc ^ (nn0 & 7)) << 4)) = make_uint4(o0[0], o0[1], o0[2], o0[3]);
      *reinterpret_cast<uint4*>(t0 + h * (NT * 16384) + 8192 + (nn0 + 1) * 128 + ((cc ^ ((nn0 + 1) & 7)) << 4)) = make_uint4(o1[0], o1[1], o1[2], o1[3]);
    }
    (void)dst;
  }
  __threadfence();
  named_bar(14, 96);
  if (bt == 0) {
    asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flag), "r"(rd) : "memory");
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done) : "memory");
  }
  named_bar(14, 96);    // vsm is reused by the next build
}

#define FB_BMAX 1024
#undef CREG
#define CREG 160
extern "C" __global__ void __launch_bounds__(128 * (NC + 1), 1)
fa_fwdb(FA_ARGS, const u8* __restrict__ kc, const u8* __restrict__ vc, const int* __restrict__ page_table, int pt_stride, int ps,
        int* __restrict__ flags, int* __restrict__ ctl)
{
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory");

  FA_SETUP
  // unit order interleaved by (request, kv head): every wave holds CTAs of every request
  const int nbh = B * 2;
  const int u = (blockIdx.x % nbh) * (nrt * ns) + blockIdx.x / nbh;
  FA_UNIT
  FA_INIT
  if (wg == NC) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n");
    const int ep = ctl[0];
    const int RD = ep + 1;
    int* fl = flags + (long long)b * NT - jb;     // indexed by the absolute key tile
    const int pw = (tid >> 5) & 3;
    if (pw == 0) {
      if (lane == 0) {
        const int jend = j0 + 2 * n;
        const int ntot = ((Sb + 127) >> 7) - jb + 1;
        int rdy = j0;                             // tiles [j0, rdy) are known ready
        #pragma unroll 1
        for (int it = 0; it < n; ++it) {
          const int a = j0 + 2 * it;
          #pragma unroll 1
          while (a + 2 > rdy) {
            // the whole request's image built (later waves): one check, then no more polling
            if (*(volatile int*)&ctl[2 + FB_BMAX + b] >= ntot) {
              rdy = jend;
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              asm volatile("fence.proxy.async.global;" ::: "memory");
              break;
            }
            int f[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) f[q] = (rdy + q < jend) ? *(volatile int*)(fl + rdy + q) : 0;
            int adv = 0; bool stop = false;
            #pragma unroll
            for (int q = 0; q < 8; ++q) { if (!stop && f[q] == RD) ++adv; else stop = true; }
            rdy += adv;
            if (adv) {
              // relaxed reads + acq_rel fence = acquire of the builders' releases; then order them before the TMA reads
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              asm volatile("fence.proxy.async.global;" ::: "memory");
            } else {
              __nanosleep(128);
            }
          }
          const u32 slot = it % ST;
          mbar_wait(&empty[slot], ((it / ST) & 1) ^ 1);
          mbar_expect_tx(&full[slot], SST2);
          bulk_g2s(smem_u32(kv + slot * SST2), kvsrc + (size_t)a * 16384, SST2, &full[slot]);
        }
      }
      return;
    }
    // builders: request b's tiles [jb, jlast], handed out interleaved over the ns split ranges
    const int bt = tid - NC * 128 - 32;
    u8* vsm = smem + NC * 4096 + ST * SST2 + 1024;
    volatile int* bc = (volatile int*)(vsm + 128 * 144);
    const int jlast = (Sb + 127) >> 7;
    const int nst0 = ((((seq + min(L, QT) + 127) >> 7) - jb) + 1) >> 1;
    const int span = jlast + 1 - jb;    // idx space: ns x (largest region)
    #pragma unroll 1
    while (true) {
      if (bt == 0) bc[0] = atomicAdd(&ctl[2 + b], 1);
      named_bar(14, 96);
      const int idx = bc[0];
      named_bar(14, 96);
      if (idx >= ns * span) break;
      const int rs = idx % ns;
      const int j = jb + 2 * (int)((long long)rs * nst0 / ns) + idx / ns;
      const int jn = rs + 1 < ns ? jb + 2 * (int)((long long)(rs + 1) * nst0 / ns) : jlast + 1;
      if (j >= jn) continue;
      fb_build(kc, vc, page_table, pt_stride, ps, Sb, b, j, j - jb, NT, (u8*)img, vsm, fl + j, RD, bt, &ctl[2 + FB_BMAX + b]);
    }
    return;
  }
  FA_CONSUME
  if (ns == 1) {
    FA_FINALIZE
  } else {
    FA_STORE_PARTIAL
  }
  // the last CTA out zeroes the request counters and bumps the epoch (this launch's flags become stale)
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&ctl[1], 1) == (int)gridDim.x - 1) {
      for (int i = 0; i < B; ++i) { ctl[2 + i] = 0; ctl[2 + FB_BMAX + i] = 0; }
      ctl[1] = 0;
      __threadfence();
      atomicAdd(&ctl[0], 1);
    }
  }
}


#undef CREG
#define CREG 160
extern "C" __global__ void __launch_bounds__(128 * (NC + 1), 1)
fa_fwdp(FA_ARGS)
{
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory");

  FA_SETUP
  const int U = nrt * B * 2 * ns;
  FA_INIT
  if (wg == NC) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (tid == NC * 128) {
      u32 it = 0;
      for (int u = blockIdx.x; u < U; u += gridDim.x) {
        FA_UNIT
        for (int i = 0; i < n; ++i, ++it) {
          const u32 slot = it % ST;
          mbar_wait(&empty[slot], ((it / ST) & 1) ^ 1);
          mbar_expect_tx(&full[slot], SST2);
          bulk_g2s(smem_u32(kv + slot * SST2), kvsrc + (size_t)(j0 + 2 * i) * 16384, SST2, &full[slot]);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 " XSTR(CREG) ";\n");
  const int tw = tid & 127;
  u32 gc = 0;   // stages consumed by this CTA so far (ring position across units)
  for (int u = blockIdx.x; u < U; u += gridDim.x) {
    FA_UNIT
    FA_LOAD_Q
    FA_LOOP(gc)
    gc += n;
    if (ns == 1) {
      FA_FINALIZE
      continue;
    }
    FA_STORE_PARTIAL
  }
}


/* ---- stream-K FA (fa_fwdk) ----
   Work space: unit u (order as fa_fwd: bh-major, row tiles longest first) occupies skc0 + skq * len(u) work units
   (a per-unit overhead, then skq per 256-key stage). CTA c owns work [P(c), P(c + 1)), P(c) = c W / G; position x maps to
   stage s(x) = clamp(ceil((x - Aw - skc0) / skq), 0, len). The CTA owning stage 0 of a unit (the merger) processes
   its head piece last in its range; the other pieces are first segments of later CTAs: they store their partial
   (slot = CTA) and arrive on the unit's counter; the merger waits for them and merges online in CTA order. */
__device__ __forceinline__ int fa_ulen(int u, const int* __restrict__ sl, int L, int nrt, int win) {
  const int rt = nrt - 1 - u % nrt, b = (u / nrt) >> 1;
  const int seq = sl[b] - L, q0 = rt * QT, qlast = min(L, q0 + QT) - 1, kmax = seq + qlast + 1;
  const int jlo = win ? max(0, seq + q0 - (win - 1)) >> 7 : 0;
  return ((((kmax + 127) >> 7) - jlo) + 1) >> 1;
}
__device__ __forceinline__ int sk_st(long long x, long long o, int q, int len) {   // stage index of work position x
  const long long d = x - o;
  return d <= 0 ? 0 : (int)min((long long)len, (d + q - 1) / q);
}
#define SK_CTA(x) ((int)((((long long)(x) + 1) * G - 1) / W))   /* max c with P(c) <= x */
#define FA_SEG \
  const int rt = nrt - 1 - u % nrt; \
  const int bh = u / nrt, b = bh >> 1, h = bh & 1; \
  const int Sb = cache_seqlens[b], seq = Sb - L; \
  const int q0 = rt * QT; \
  const int qlast = min(L, q0 + QT) - 1; \
  const int kmax = seq + qlast + 1; \
  const int jb = win ? max(0, seq - (win - 1)) >> 7 : 0; \
  const int jlo = win ? max(0, seq + q0 - (win - 1)) >> 7 : 0; \
  const int j0 = jlo + 2 * st0; \
  const int n = st1 - st0; \
  const int kend = min(128 * (jlo + 2 * st1), kmax); \
  const u8* kvsrc = img + ((long long)(b * 2 + h) * NT - jb) * 16384; \
  const int lo_from = win ? seq + qlast - (win - 1) : -(1 << 30); \
  const int wm = win ? win - 1 : (1 << 30); \
  (void)Sb;
/* walk this CTA's units: segment [st0, st1) of unit u (len stages) whose work starts at Aw; BODY runs if nonempty */
#define SK_WALK(BODY) \
  { \
    int u = u0; long long Aw = a0; \
    while (Aw < P1 && u < U) { \
      const int len = fa_ulen(u, cache_seqlens, L, nrt, win); \
      const long long o0 = Aw + skc0; \
      const int st0 = sk_st(P0, o0, skq, len), st1 = sk_st(P1, o0, skq, len); \
      if (st1 > st0) { BODY } \
      Aw = o0 + (long long)skq * len; ++u; \
    } \
  }
#define FA_SK_PIECE \
  if (st0 == 0 && st1 == len) { \
    FA_FINALIZE \
  } else if (st0 > 0) { \
    /* a later piece: partial to slot c, then arrive */ \
    float4* pp = reinterpret_cast<float4*>(opart) + ((size_t)((int)blockIdx.x * NC + wg) * 9) * 128 + tw; \
    _Pragma("unroll") \
    for (int j = 0; j < 8; ++j) __stcg(pp + j * 128, make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3])); \
    __stcg(pp + 8 * 128, make_float4(m0 < -1.0e38f ? -INFINITY : m0 * slf - 8.f, m1 < -1.0e38f ? -INFINITY : m1 * slf - 8.f, l0, l1)); \
    named_bar(1 + wg, 128); \
    if (tw == 0) asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(kcnt + u * NC + wg) : "memory"); \
  } else { \
    /* the head piece (merger): wait for the later pieces, merge them online in CTA order, finalize */ \
    const int cs = SK_CTA(o0), ce = SK_CTA(o0 + (long long)skq * (len - 1)); \
    if (tw == 0) { \
      int v; \
      do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(kcnt + u * NC + wg) : "memory"); } while (v != ce - cs); \
      kcnt[u * NC + wg] = 0; \
    } \
    named_bar(1 + wg, 128); \
    float M0 = m0 < -1.0e38f ? -INFINITY : m0 * slf - 8.f, M1 = m1 < -1.0e38f ? -INFINITY : m1 * slf - 8.f; \
    _Pragma("unroll 1") \
    for (int c2 = cs + 1; c2 <= ce; ++c2) { \
      const float4* q = reinterpret_cast<const float4*>(opart) + ((size_t)(c2 * NC + wg) * 9) * 128 + tw; \
      float4 y[8]; \
      _Pragma("unroll") \
      for (int j = 0; j < 8; ++j) y[j] = __ldcg(q + j * 128); \
      const float4 x = __ldcg(q + 8 * 128); \
      const float N0 = fmaxf(M0, x.x), N1 = fmaxf(M1, x.y); \
      const float a0_ = ex2a(M0 - N0), a1_ = ex2a(M1 - N1), w0 = ex2a(x.x - N0), w1 = ex2a(x.y - N1); \
      l0 = fmaf(l0, a0_, w0 * x.z); l1 = fmaf(l1, a1_, w1 * x.w); \
      _Pragma("unroll") \
      for (int j = 0; j < 8; ++j) { \
        o[4 * j] = fmaf(o[4 * j], a0_, w0 * y[j].x); o[4 * j + 1] = fmaf(o[4 * j + 1], a0_, w0 * y[j].y); \
        o[4 * j + 2] = fmaf(o[4 * j + 2], a1_, w1 * y[j].z); o[4 * j + 3] = fmaf(o[4 * j + 3], a1_, w1 * y[j].w); \
      } \
      M0 = N0; M1 = N1; \
    } \
    FA_FINALIZE \
  }

extern "C" __global__ void __launch_bounds__(128 * (NC + 1), 1)
fa_fwdk(FA_ARGS, int* __restrict__ kcnt, int skq, int skc0)
{
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  FA_SETUP
  __shared__ long long sk_ws[4 * (NC + 1)], sk_a0;
  __shared__ int sk_u0;
  const int U = nrt * B * 2;
  // the schedule reads only cache_seqlens (an input): computed before the grid dependency wait
  long long W, P0, P1;
  int G;
  {
    const int nth = 128 * (NC + 1);
    const int ua = (int)((long long)tid * U / nth), ub = (int)((long long)(tid + 1) * U / nth);
    long long cs = 0;
    for (int x = ua; x < ub; ++x) cs += skc0 + (long long)skq * fa_ulen(x, cache_seqlens, L, nrt, win);
    long long v = cs;
    _Pragma("unroll")
    for (int o = 1; o < 32; o <<= 1) { const long long y = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += y; }
    const int warp = tid >> 5;
    if (lane == 31) sk_ws[warp] = v;
    if (tid == 0) { sk_u0 = U; sk_a0 = 0; }
    __syncthreads();
    long long wpre = 0, tot = 0;
    _Pragma("unroll")
    for (int w = 0; w < 4 * (NC + 1); ++w) { const long long x = sk_ws[w]; wpre += w < warp ? x : 0; tot += x; }
    W = tot;
    G = (int)min((long long)gridDim.x, max(1LL, W / skq));
    const int c = blockIdx.x;
    P0 = (long long)c * W / G; P1 = (long long)(c + 1) * W / G;
    const long long excl = wpre + v - cs;
    if (c < G && cs > 0 && excl <= P0 && P0 < excl + cs) {
      long long a = excl; int x = ua;
      while (true) { const long long l = skc0 + (long long)skq * fa_ulen(x, cache_seqlens, L, nrt, win); if (P0 < a + l) break; a += l; ++x; }
      sk_u0 = x; sk_a0 = a;
    }
  }
  if ((int)blockIdx.x >= G) return;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  FA_INIT
  const int u0 = sk_u0;
  const long long a0 = sk_a0;
  if (wg == NC) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (tid == NC * 128) {
      u32 it = 0;
      SK_WALK(
        FA_SEG
        for (int i = 0; i < n; ++i, ++it) {
          const u32 slot = it % ST;
          mbar_wait(&empty[slot], ((it / ST) & 1) ^ 1);
          mbar_expect_tx(&full[slot], SST2);
          bulk_g2s(smem_u32(kv + slot * SST2), kvsrc + (size_t)(j0 + 2 * i) * 16384, SST2, &full[slot]);
        }
      )
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 " XSTR(CREG) ";\n");
  const int tw = tid & 127;
  u32 gc = 0;
  SK_WALK(
    FA_SEG
    FA_LOAD_Q
    FA_LOOP(gc)
    gc += n;
    FA_SK_PIECE
  )
}

"""

# Routing + pre-expert norm + scatter, one kernel (256 threads, PDL). Router logits: FP32 rows, hi at [0, 256) and
# lo at [lo_off, lo_off + 256) (summed). One warp routes a token: sigmoid, biased top-8 by an order-preserving key
# (ties -> lower id), renormalized weights. Each local pair gets its slab row: a shared-memory rank per CTA plus ONE
# global atomic per expert per CTA (cnt must be zero on entry: qkv_prep zeroes it). The pooler row is normalized,
# times (1 + w), and stored as BF16 to every local expert's row in the MoE activation layout
# X[e][ks][Tp][64] (k permuted inside each 64-k quad to match the weight pack, 128B-swizzled rows).
#   rs_f:    FP32 pooler rows (T <= 8192, the fused pooler|router GEMM), 2 tokens per CTA
#   rs8p_b:  BF16 pooler rows (T > 8192), 8 tokens per CTA, next row prefetched
RS_SRC = r"""
#include <cuda_bf16.h>
typedef unsigned int u32;
__device__ __forceinline__ float2 ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ld2(const __nv_bfloat16* p) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}
__device__ __forceinline__ u32 pk2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *reinterpret_cast<u32*>(&v);
}
__device__ __forceinline__ void gbar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
// order-preserving float -> u32 (larger float -> larger key)
__device__ __forceinline__ u32 okey(float f) { const u32 u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

/* load token t's pooler row: thread gt holds features of chunks c = gt + 128 j (8 values each, k-permuted) */
#define RS_LOAD_ROW(V, t) \
      const TP* prow = pooled + (size_t)(t) * stride_p; \
      _Pragma("unroll") \
      for (int j = 0; j < 4; ++j) { \
        const int c = gt + 128 * j, ks = c >> 3, pc = c & 7; \
        const int f0 = ks * 64 + 4 * (pc >> 1) + 2 * (pc & 1); \
        _Pragma("unroll") \
        for (int q = 0; q < 4; ++q) { const float2 x = ld2(prow + f0 + 16 * q); V[j][2 * q] = x.x; V[j][2 * q + 1] = x.y; } \
      }

/* route token t (this warp): ids / weights out, and the local pairs' slots into s_loc[SL] / s_rank[SL].
   Keys: order-preserving u32 of (sigmoid + bias) with the low 3 bits replaced by 7 - j (unique within a lane; only two keys
   of one lane within 8 ulps can swap order). Each lane sorts its 8 keys (19 compare-exchanges), then 8 rounds of one warp
   max: the lowest lane holding it (ties -> lower id) pops its head; lane k keeps round k's expert id. */
#define RS_CE(a, b) { const u32 hi_ = max(key[a], key[b]), lo_ = min(key[a], key[b]); key[a] = hi_; key[b] = lo_; }
#define RS_ROUTE(SL) \
      const int ls = *ls_ptr; \
      const float* row = logits + (size_t)t * stride_l + lane * 8; \
      float4 a0 = *reinterpret_cast<const float4*>(row), a1 = *reinterpret_cast<const float4*>(row + 4); \
      if (lo_off) { \
        const float4 b0 = *reinterpret_cast<const float4*>(row + lo_off), b1 = *reinterpret_cast<const float4*>(row + lo_off + 4); \
        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w; a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w; \
      } \
      const float lg[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}; \
      const float4 c0 = __ldg(reinterpret_cast<const float4*>(bias + lane * 8)), c1 = __ldg(reinterpret_cast<const float4*>(bias + lane * 8 + 4)); \
      const float bs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w}; \
      float s[8]; \
      u32 key[8]; \
      _Pragma("unroll") \
      for (int j = 0; j < 8; ++j) { s[j] = 1.f / (1.f + __expf(-(lg[j] * mult))); key[j] = (okey(s[j] + bs[j]) & 0xFFFFFFF8u) | (u32)(7 - j); } \
      RS_CE(0, 1) RS_CE(2, 3) RS_CE(4, 5) RS_CE(6, 7) \
      RS_CE(0, 2) RS_CE(1, 3) RS_CE(4, 6) RS_CE(5, 7) \
      RS_CE(1, 2) RS_CE(5, 6) \
      RS_CE(0, 4) RS_CE(1, 5) RS_CE(2, 6) RS_CE(3, 7) \
      RS_CE(2, 4) RS_CE(3, 5) \
      RS_CE(1, 2) RS_CE(3, 4) RS_CE(5, 6) \
      u32 mykey = 0u; \
      _Pragma("unroll") \
      for (int k = 0; k < 8; ++k) { \
        const u32 mk = __reduce_max_sync(0xffffffffu, key[0]); \
        const int wl = __ffs(__ballot_sync(0xffffffffu, key[0] == mk)) - 1; \
        if (lane == k) mykey = (u32)(wl * 8 + 7 - (int)(mk & 7u)); \
        const bool pop = lane == wl; \
        _Pragma("unroll") \
        for (int j = 0; j < 7; ++j) key[j] = pop ? key[j + 1] : key[j]; \
        key[7] = pop ? 0u : key[7]; \
      } \
      const int myid = (int)mykey; \
      float myw = 0.f; \
      _Pragma("unroll") \
      for (int j = 0; j < 8; ++j) { const float v_ = __shfl_sync(0xffffffffu, s[j], (myid >> 3) & 31); if ((myid & 7) == j) myw = v_; } \
      float tot = lane < 8 ? myw : 0.f; \
      _Pragma("unroll") \
      for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o); \
      tot = __shfl_sync(0xffffffffu, tot, 0); \
      if (lane < 8) { \
        ids_out[t * 8 + lane] = myid; \
        w_out[t * 8 + lane] = myw / (tot + reps); \
        const int loc = (myid - ls + 256) & 255; \
        if (loc < 32) { s_loc[SL][lane] = loc; s_rank[SL][lane] = atomicAdd(&s_cnt[loc], 1); } \
        else s_loc[SL][lane] = -1; \
      }

/* normalized row (rsqrt r) times (1 + w), packed to bf16 */
#define RS_PACK \
  uint4 o[4]; \
  _Pragma("unroll") \
  for (int j = 0; j < 4; ++j) { \
    const int c = gt + 128 * j, ks = c >> 3, pc = c & 7; \
    const int f0 = ks * 64 + 4 * (pc >> 1) + 2 * (pc & 1); \
    float w[8]; \
    _Pragma("unroll") \
    for (int q = 0; q < 4; ++q) { const float2 ww = ld2(pw + f0 + 16 * q); w[2 * q] = ww.x; w[2 * q + 1] = ww.y; } \
    o[j].x = pk2(v[j][0] * r * w[0], v[j][1] * r * w[1]); \
    o[j].y = pk2(v[j][2] * r * w[2], v[j][3] * r * w[3]); \
    o[j].z = pk2(v[j][4] * r * w[4], v[j][5] * r * w[5]); \
    o[j].w = pk2(v[j][6] * r * w[6], v[j][7] * r * w[7]); \
  }

/* store the packed row to each of token slot SL's local experts */
#define RS_STORE(SL) \
  _Pragma("unroll 1") \
  for (int k = 0; k < 8; ++k) { \
    const int loc = s_loc[SL][k]; \
    if (loc < 0) continue; \
    const int rr = s_base[loc] + s_rank[SL][k]; \
    _Pragma("unroll") \
    for (int j = 0; j < 4; ++j) { \
      const int c = gt + 128 * j, ks = c >> 3, pc = c & 7; \
      *reinterpret_cast<uint4*>(xbuf + (((size_t)(loc * 64 + ks) * Tp + rr) * 64 + ((pc ^ (rr & 7)) * 8))) = o[j]; \
    } \
  }

#define RS_PARAMS \
    const float* __restrict__ logits, int stride_l, int lo_off, const float* __restrict__ bias, const int* __restrict__ ls_ptr, \
    int* __restrict__ ids_out, float* __restrict__ w_out, int* __restrict__ cnt, int* __restrict__ dst_out, \
    const TP* __restrict__ pooled, int stride_p, const float* __restrict__ pw, __nv_bfloat16* __restrict__ xbuf, \
    int T, int Tp, float mult, float reps, float neps

// 2 tokens per CTA: one 128-thread group per token (its first warp routes it)
template<typename TP>
__device__ __forceinline__ void route_scatter(RS_PARAMS)
{
  __shared__ int s_cnt[32], s_base[32];
  __shared__ int s_loc[2][8], s_rank[2][8];
  __shared__ float s_red[2][4];
  const int tid = threadIdx.x, lane = tid & 31;
  const int g = tid >> 7, gt = tid & 127;
  const int t = blockIdx.x * 2 + g;
  const bool live = t < T;
  if (tid < 32) s_cnt[tid] = 0;
  // loads of this group's pooler row (in flight during the routing)
  float v[4][8];
  if (live) {
    RS_LOAD_ROW(v, t)
  } else {
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      #pragma unroll
      for (int q = 0; q < 8; ++q) v[j][q] = 0.f;
  }
  __syncthreads();
  if (gt < 32) {
    if (live) {
      RS_ROUTE(g)
    } else if (lane < 8) s_loc[g][lane] = -1;
  }
  // RMSNorm of the row
  float ss = 0.f;
  #pragma unroll
  for (int j = 0; j < 4; ++j)
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += v[j][q] * v[j][q];
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) s_red[g][(tid >> 5) & 3] = ss;
  gbar(1 + g);
  const float r = rsqrtf((s_red[g][0] + s_red[g][1] + s_red[g][2] + s_red[g][3]) * (1.f / 4096.f) + neps);
  RS_PACK
  __syncthreads();
  if (tid < 32) { const int c = s_cnt[tid]; s_base[tid] = c ? atomicAdd(&cnt[tid], c) : 0; }
  __syncthreads();
  if (tid < 16) {
    const int gg = tid >> 3, k = tid & 7, tt = blockIdx.x * 2 + gg;
    if (tt < T) {
      const int loc = s_loc[gg][k];
      dst_out[(size_t)tt * 8 + k] = loc >= 0 ? loc * 64 * Tp + s_base[loc] + s_rank[gg][k] : -1;
    }
  }
  if (!live) return;
  RS_STORE(g)
}

// 8 tokens per CTA: every warp routes one token; then each 128-thread group normalizes and stores 4 tokens
// (loading the next one while it works on this one)
template<typename TP>
__device__ __forceinline__ void route_scatter8p(RS_PARAMS)
{
  __shared__ int s_cnt[32], s_base[32];
  __shared__ int s_loc[8][8], s_rank[8][8];
  __shared__ float s_red[2][4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = tid >> 7, gt = tid & 127;
  const int t0 = blockIdx.x * 8;
  if (tid < 32) s_cnt[tid] = 0;
  float v[4][8];
  float vn[4][8];
  auto load_row = [&](int t) {
    if (t < T) {
      RS_LOAD_ROW(v, t)
    } else {
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int q = 0; q < 8; ++q) v[j][q] = 0.f;
    }
  };
  auto load_next = [&](int t) {
    if (t < T) {
      RS_LOAD_ROW(vn, t)
    }
  };
  load_row(t0 + g);
  __syncthreads();
  {
    const int t = t0 + warp;
    if (t < T) {
      RS_ROUTE(warp)
    } else if (lane < 8) s_loc[warp][lane] = -1;
  }
  __syncthreads();
  if (tid < 32) { const int c = s_cnt[tid]; s_base[tid] = c ? atomicAdd(&cnt[tid], c) : 0; }
  __syncthreads();
  if (tid < 64) {
    const int i = tid >> 3, k = tid & 7, tt = t0 + i;
    if (tt < T) {
      const int loc = s_loc[i][k];
      dst_out[(size_t)tt * 8 + k] = loc >= 0 ? loc * 64 * Tp + s_base[loc] + s_rank[i][k] : -1;
    }
  }
  #pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int i = g + 2 * m, t = t0 + i;
    if (t >= T) break;
    if (m > 0) {
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int q = 0; q < 8; ++q) v[j][q] = vn[j][q];
    }
    if (m < 3) load_next(t + 2);
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += v[j][q] * v[j][q];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) s_red[g][(tid >> 5) & 3] = ss;
    gbar(1 + g);
    const float r = rsqrtf((s_red[g][0] + s_red[g][1] + s_red[g][2] + s_red[g][3]) * (1.f / 4096.f) + neps);
    gbar(1 + g);
    RS_PACK
    RS_STORE(i)
  }
}

#define RS_ARGS const float* logits, int stride_l, int lo_off, const float* bias, const int* ls_ptr, int* ids_out, float* w_out, \
    int* cnt, int* dst_out, const TPT* pooled, int stride_p, const float* pw, __nv_bfloat16* xbuf, int T, int Tp, float mult, float reps, float neps
#define RS_CALL logits, stride_l, lo_off, bias, ls_ptr, ids_out, w_out, cnt, dst_out, pooled, stride_p, pw, xbuf, T, Tp, mult, reps, neps
#define TPT float
extern "C" __global__ void __launch_bounds__(256) rs_f(RS_ARGS) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory"); route_scatter<float>(RS_CALL); }
#undef TPT
#define TPT __nv_bfloat16
extern "C" __global__ void __launch_bounds__(256) rs8p_b(RS_ARGS) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory"); route_scatter8p<__nv_bfloat16>(RS_CALL); }
"""

# Residual boundaries, one row (8192 channels) per CTA (PDL). stream1 = al1 * s + be1 * rmsnorm(a) is never stored:
# attn_bound writes the FFN input h = rmsnorm(stream1) * (1 + w) and the row scale r1; ffn_bound recomputes stream1
# from (s, a, r1) with the same expression, then s2 = al2 * stream1 + be2 * rmsnorm(f * (1 + w)) and the next
# layer's input rmsnorm(s2) * (1 + w).
BND_SRC = r"""
#include <cuda_bf16.h>
typedef unsigned int u32;
#define G (8192 / (4 * NT))

__device__ __forceinline__ float block_sum(float v, float* red) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = l < NT / 32 ? red[l] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  return t;
}
__device__ __forceinline__ void ld_bf4(const __nv_bfloat16* p, float* x) {
  const uint2 bv = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&bv);
  const float2 f0 = __bfloat1622float2(h[0]), f1 = __bfloat1622float2(h[1]);
  x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
}
__device__ __forceinline__ uint2 pk_bf4(float a, float b, float c, float d) {
  __nv_bfloat162 o0 = __floats2bfloat162_rn(a, b), o1 = __floats2bfloat162_rn(c, d);
  uint2 ov; ov.x = *reinterpret_cast<u32*>(&o0); ov.y = *reinterpret_cast<u32*>(&o1); return ov;
}
// s1 = al1 * s + be1 * a * r1, the same expression in both kernels
__device__ __forceinline__ float s1f(float al, float s, float be, float a, float r1) { return al * s + (be * a) * r1; }

extern "C" __global__ void __launch_bounds__(NT, MINB)
attn_bound(const __nv_bfloat16* __restrict__ abr, const float* __restrict__ stream, const float* __restrict__ al1,
           const float* __restrict__ be1, const float* __restrict__ wpre, __nv_bfloat16* __restrict__ hout,
           float* __restrict__ ra, float eps_post, float eps_pre)
{
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory");

  __shared__ float red1[32], red2[32];
  const int tid = threadIdx.x;
  const size_t row = (size_t)blockIdx.x * 8192;
  float x[4 * G], s[4 * G];
  #pragma unroll
  for (int g = 0; g < G; ++g) {
    const int c = 4 * (g * NT + tid);
    const float4 sv = *reinterpret_cast<const float4*>(stream + row + c);
    ld_bf4(abr + row + c, x + 4 * g);
    s[4 * g] = sv.x; s[4 * g + 1] = sv.y; s[4 * g + 2] = sv.z; s[4 * g + 3] = sv.w;
  }
  float ss = 0.f;
  #pragma unroll
  for (int i = 0; i < 4 * G; ++i) ss += x[i] * x[i];
  const float r1 = rsqrtf(block_sum(ss, red1) * (1.f / 8192.f) + eps_post);
  float ss2 = 0.f;
  #pragma unroll
  for (int g = 0; g < G; ++g) {
    const int c = 4 * (g * NT + tid);
    const float4 al = __ldg(reinterpret_cast<const float4*>(al1 + c)), be = __ldg(reinterpret_cast<const float4*>(be1 + c));
    s[4 * g] = s1f(al.x, s[4 * g], be.x, x[4 * g], r1);
    s[4 * g + 1] = s1f(al.y, s[4 * g + 1], be.y, x[4 * g + 1], r1);
    s[4 * g + 2] = s1f(al.z, s[4 * g + 2], be.z, x[4 * g + 2], r1);
    s[4 * g + 3] = s1f(al.w, s[4 * g + 3], be.w, x[4 * g + 3], r1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) ss2 += s[4 * g + i] * s[4 * g + i];
  }
  const float r2 = rsqrtf(block_sum(ss2, red2) * (1.f / 8192.f) + eps_pre);
  #pragma unroll
  for (int g = 0; g < G; ++g) {
    const int c = 4 * (g * NT + tid);
    const float4 w = __ldg(reinterpret_cast<const float4*>(wpre + c));
    *reinterpret_cast<uint2*>(hout + row + c) = pk_bf4(s[4 * g] * r2 * w.x, s[4 * g + 1] * r2 * w.y,
                                                         s[4 * g + 2] * r2 * w.z, s[4 * g + 3] * r2 * w.w);
  }
  if (tid == 0) ra[blockIdx.x] = r1;
}

extern "C" __global__ void __launch_bounds__(NT, MINB)
ffn_bound(const __nv_bfloat16* __restrict__ fbr, const __nv_bfloat16* __restrict__ abr, const float* __restrict__ ra,
          const float* __restrict__ stream, const float* __restrict__ al1, const float* __restrict__ be1,
          const float* __restrict__ wpost, const float* __restrict__ al2, const float* __restrict__ be2,
          const float* __restrict__ wnext, float* __restrict__ sout, __nv_bfloat16* __restrict__ nout,
          float eps_post, float eps_pre)
{
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory");

  __shared__ float red1[32], red2[32];
  const int tid = threadIdx.x;
  const size_t row = (size_t)blockIdx.x * 8192;
  const float r1 = ra[blockIdx.x];
  float x[4 * G], s[4 * G];
  #pragma unroll
  for (int g = 0; g < G; ++g) {
    const int c = 4 * (g * NT + tid);
    const float4 sv = __ldcs(reinterpret_cast<const float4*>(stream + row + c));
    float av[4];
    ld_bf4(abr + row + c, av);
    ld_bf4(fbr + row + c, x + 4 * g);
    const float4 al = __ldg(reinterpret_cast<const float4*>(al1 + c)), be = __ldg(reinterpret_cast<const float4*>(be1 + c));
    s[4 * g] = s1f(al.x, sv.x, be.x, av[0], r1);
    s[4 * g + 1] = s1f(al.y, sv.y, be.y, av[1], r1);
    s[4 * g + 2] = s1f(al.z, sv.z, be.z, av[2], r1);
    s[4 * g + 3] = s1f(al.w, sv.w, be.w, av[3], r1);
  }
  float ss = 0.f;
  #pragma unroll
  for (int g = 0; g < G; ++g) {
    const int c = 4 * (g * NT + tid);
    const float4 p = __ldg(reinterpret_cast<const float4*>(wpost + c));
    x[4 * g] *= p.x; x[4 * g + 1] *= p.y; x[4 * g + 2] *= p.z; x[4 * g + 3] *= p.w;
    #pragma unroll
    for (int i = 0; i < 4; ++i) ss += x[4 * g + i] * x[4 * g + i];
  }
  const float rf = rsqrtf(block_sum(ss, red1) * (1.f / 8192.f) + eps_post);
  float ss2 = 0.f;
  #pragma unroll
  for (int g = 0; g < G; ++g) {
    const int c = 4 * (g * NT + tid);
    const float4 al = __ldg(reinterpret_cast<const float4*>(al2 + c)), be = __ldg(reinterpret_cast<const float4*>(be2 + c));
    s[4 * g] = al.x * s[4 * g] + be.x * x[4 * g] * rf;
    s[4 * g + 1] = al.y * s[4 * g + 1] + be.y * x[4 * g + 1] * rf;
    s[4 * g + 2] = al.z * s[4 * g + 2] + be.z * x[4 * g + 2] * rf;
    s[4 * g + 3] = al.w * s[4 * g + 3] + be.w * x[4 * g + 3] * rf;
    __stcs(reinterpret_cast<float4*>(sout + row + c), make_float4(s[4 * g], s[4 * g + 1], s[4 * g + 2], s[4 * g + 3]));
    #pragma unroll
    for (int i = 0; i < 4; ++i) ss2 += s[4 * g + i] * s[4 * g + i];
  }
  const float r2 = rsqrtf(block_sum(ss2, red2) * (1.f / 8192.f) + eps_pre);
  #pragma unroll
  for (int g = 0; g < G; ++g) {
    const int c = 4 * (g * NT + tid);
    const float4 w = __ldg(reinterpret_cast<const float4*>(wnext + c));
    __stcs(reinterpret_cast<uint2*>(nout + row + c), pk_bf4(s[4 * g] * r2 * w.x, s[4 * g + 1] * r2 * w.y,
                                                           s[4 * g + 2] * r2 * w.z, s[4 * g + 3] * r2 * w.w));
  }
}
"""


PREP_SRC = r"""
#include <cuda_bf16.h>
typedef unsigned int u32;
typedef unsigned char u8;
#define AW 16   /* aprep: warps per CTA */
#define AB 4    /* aprep: new keys per batch */
__device__ __forceinline__ unsigned short f8x2(float lo, float hi) {
  unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
// One (token, head) row of 64, 8 columns per lane (g = lane % 8; 8 lanes per row, called by the whole warp):
// kind 0 = q (QK-norm, RoPE, * qsc), 1 = k (QK-norm, RoPE), 2 = v (raw); -> 8 FP8 bytes.
template <int ROPE>
__device__ __forceinline__ uint2 prow(const uint4& raw, int kind, const float* c, const float* s, float eps, float qsc) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float x[8];
  #pragma unroll
  for (int j = 0; j < 4; ++j) { const float2 f = __bfloat1622float2(h[j]); x[2 * j] = f.x; x[2 * j + 1] = f.y; }
  float y[8];
  float ss = 0.f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) ss = fmaf(x[j], x[j], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
  #pragma unroll
  for (int j = 0; j < 8; ++j) y[j] = x[j] * rs;
  if (ROPE) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = y[2 * j], b = y[2 * j + 1];
      y[2 * j] = fmaf(a, c[j], -(b * s[j]));
      y[2 * j + 1] = fmaf(a, s[j], b * c[j]);
    }
  }
  if (kind == 0) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) y[j] *= qsc;
  } else if (kind == 2) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = x[j];
  }
  uint2 o;
  o.x = (u32)f8x2(y[0], y[1]) | ((u32)f8x2(y[2], y[3]) << 16);
  o.y = (u32)f8x2(y[4], y[5]) | ((u32)f8x2(y[6], y[7]) << 16);
  return o;
}
template <int ROPE>
__device__ __forceinline__ void rope_cs(const long long* __restrict__ pos, const float* __restrict__ cs, int t, int g, float* c, float* s) {
  if (ROPE) {
    const long long p = pos[t];
    const float4 cv = __ldg(reinterpret_cast<const float4*>(cs + p * 64 + g * 4));
    const float4 sv = __ldg(reinterpret_cast<const float4*>(cs + p * 64 + 32 + g * 4));
    c[0] = cv.x; c[1] = cv.y; c[2] = cv.z; c[3] = cv.w; s[0] = sv.x; s[1] = sv.y; s[2] = sv.z; s[3] = sv.w;
  }
}
// qkv_prep: one warp per token; lane = (row-in-iteration r = lane / 8, column group g = lane % 8). Rows (heads) 0..15 q,
// 16, 17 k, 18, 19 v: 5 iterations of 4 rows (NQI = 4: q only, k / v are left to aprep's image CTAs).
template <int ROPE, int NQI>
__device__ __forceinline__ void qprep_body(const __nv_bfloat16* __restrict__ qkv, int sq, u8* __restrict__ q8,
    u8* __restrict__ kc, u8* __restrict__ vc, const long long* __restrict__ loc, const long long* __restrict__ pos,
    const float* __restrict__ cs, int* __restrict__ cnt, float eps, float qsc, int T, int bid)
{
  if (bid == 0 && threadIdx.x < 32) cnt[threadIdx.x] = 0;
  const int lane = threadIdx.x & 31, r = lane >> 3, g = lane & 7;
  const int t = bid * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (t >= T) return;
  const __nv_bfloat16* src = qkv + (long long)t * sq + g * 8;
  uint4 raw[NQI];
  #pragma unroll
  for (int i = 0; i < NQI; ++i) raw[i] = __ldg(reinterpret_cast<const uint4*>(src + (4 * i + r) * 64));
  float c[4], s[4];
  rope_cs<ROPE>(pos, cs, t, g, c, s);
  #pragma unroll
  for (int i = 0; i < NQI; ++i) {
    const uint2 o = prow<ROPE>(raw[i], i < 4 ? 0 : (r < 2 ? 1 : 2), c, s, eps, qsc);
    if (i < 4) {
      *reinterpret_cast<uint2*>(q8 + ((long long)t * 16 + 4 * i + r) * 64 + g * 8) = o;
    } else {
      *reinterpret_cast<uint2*>((r < 2 ? kc : vc) + loc[t] * 128 + (r & 1) * 64 + g * 8) = o;
    }
  }
}
#define QP_ARGS const __nv_bfloat16* qkv, int sq, u8* q8, u8* kc, u8* vc, const long long* loc, const long long* pos, const float* cs, \
    int* cnt, float eps, float qsc, int T
#define QP_CALL qkv, sq, q8, kc, vc, loc, pos, cs, cnt, eps, qsc, T
extern "C" __global__ void __launch_bounds__(128) qprep_r(QP_ARGS)
{ asm volatile("griddepcontrol.wait;" ::: "memory"); qprep_body<1, 5>(QP_CALL, blockIdx.x); }
extern "C" __global__ void __launch_bounds__(128) qprep_n(QP_ARGS)
{ asm volatile("griddepcontrol.wait;" ::: "memory"); qprep_body<0, 5>(QP_CALL, blockIdx.x); }

// aprep = qkv_prep + kv_image in one launch: blocks [0, B * NT) build the attention image (layout as kv_image) of
// tile jt = bid % NT of request b = bid / NT: old keys from the cache, the new keys' k / v rows computed here from qkv
// (and stored to the cache too); blocks [B * NT, ...) do the q rows, 4 tokens each.
template <int ROPE>
__device__ __forceinline__ void aprep_body(QP_ARGS, const int* __restrict__ page_table, int pt_stride, const int* __restrict__ seqlens,
                                           u8* __restrict__ img, int NT, int ps, int L, int win, int nA)
{
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); asm volatile("griddepcontrol.wait;" ::: "memory");
  if ((int)blockIdx.x >= nA) { qprep_body<ROPE, 4>(QP_CALL, (int)blockIdx.x - nA); return; }
  __shared__ __align__(16) u8 vs[128][144];
  const int b = blockIdx.x / NT, jt = blockIdx.x - b * NT, i = threadIdx.x;
  const int S = seqlens[b], So = S - L;
  const int j = (win ? max(0, So - (win - 1)) >> 7 : 0) + jt;
  if (j * 128 >= S + 128) return;   // one zero tile past the end (odd last 256-key step)
  u8* timg = img + ((size_t)(b * 2) * NT + jt) * 16384;   // head h adds h * NT * 16384
  {
    const int kk = i >> 2, c0 = 2 * (i & 3);           // key kk of the tile, chunks c0, c0 + 1 (head c0 >> 2)
    const int key = j * 128 + kk;
    if (key < So || key >= S) {
      uint4 kr[2], vr[2];
      if (key < So) {
        const long long row = (long long)page_table[(long long)b * pt_stride + key / ps] * ps + key % ps;
        const uint4* kp = reinterpret_cast<const uint4*>(kc + row * 128);
        const uint4* vp = reinterpret_cast<const uint4*>(vc + row * 128);
        #pragma unroll
        for (int c = 0; c < 2; ++c) { kr[c] = kp[c0 + c]; vr[c] = vp[c0 + c]; }
      } else {
        #pragma unroll
        for (int c = 0; c < 2; ++c) { kr[c] = make_uint4(0, 0, 0, 0); vr[c] = kr[c]; }
      }
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int h = (c0 + c) >> 2, cc = (c0 + c) & 3;
        *reinterpret_cast<uint4*>(timg + (size_t)h * NT * 16384 + kk * 64 + ((cc ^ ((kk >> 1) & 3)) << 4)) = kr[c];
        *reinterpret_cast<uint4*>(&vs[kk][(c0 + c) * 16]) = vr[c];
      }
    }
  }
  // new keys of this tile, one warp per key (the qkv_prep row math): k rows -> cache + image, v rows -> cache + vs
  const int klo = max(j * 128, So) - j * 128, khi = min(j * 128 + 128, S) - j * 128;
  const int lane = i & 31, r = lane >> 3, g = lane & 7, w = i >> 5;
  if (klo + w < khi) {
    // this warp's keys ik = klo + w + AW m (m < 128 / AW): lane m holds key m's cache row and position
    long long myloc = 0, mypos = 0;
    if (lane < 128 / AW) {
      const int ik = klo + w + AW * lane;
      if (ik < khi) { const int t = b * L + (j * 128 + ik - So); myloc = loc[t]; if (ROPE) mypos = pos[t]; }
    }
    #pragma unroll 1
    for (int m0 = 0; m0 < 128 / AW && klo + w + AW * m0 < khi; m0 += AB) {
      uint4 raw[AB];
      float c[AB][4], s[AB][4];
      #pragma unroll
      for (int q = 0; q < AB; ++q) {
        const int ik = klo + w + AW * (m0 + q);
        const long long p = __shfl_sync(0xffffffffu, mypos, m0 + q);
        if (ik < khi) {
          const int t = b * L + (j * 128 + ik - So);
          raw[q] = __ldg(reinterpret_cast<const uint4*>(qkv + (long long)t * sq + (16 + r) * 64 + g * 8));
          if (ROPE) {
            const float4 cv = __ldg(reinterpret_cast<const float4*>(cs + p * 64 + g * 4));
            const float4 sv = __ldg(reinterpret_cast<const float4*>(cs + p * 64 + 32 + g * 4));
            c[q][0] = cv.x; c[q][1] = cv.y; c[q][2] = cv.z; c[q][3] = cv.w; s[q][0] = sv.x; s[q][1] = sv.y; s[q][2] = sv.z; s[q][3] = sv.w;
          }
        }
      }
      #pragma unroll
      for (int q = 0; q < AB; ++q) {
        const int ik = klo + w + AW * (m0 + q);
        const long long l = __shfl_sync(0xffffffffu, myloc, m0 + q);
        if (ik < khi) {
          const uint2 o = prow<ROPE>(raw[q], r < 2 ? 1 : 2, c[q], s[q], eps, qsc);
          *reinterpret_cast<uint2*>((r < 2 ? kc : vc) + l * 128 + (r & 1) * 64 + g * 8) = o;
          if (r < 2) *reinterpret_cast<uint2*>(timg + (size_t)r * NT * 16384 + ik * 64 + (((g >> 1) ^ ((ik >> 1) & 3)) << 4) + (g & 1) * 8) = o;
          else *reinterpret_cast<uint2*>(&vs[ik][(r - 2) * 64 + g * 8]) = o;
        }
      }
    }
  }
  __syncthreads();
  if (i < 256) {
    const int idx = i;
    const int n4 = idx & 15, cc = (idx >> 4) & 7, h = idx >> 7;
    u32 o[4][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k0 = 16 * cc + 2 * t;
      const int col = h * 64 + 4 * n4;
      const u32 w0 = *reinterpret_cast<const u32*>(&vs[k0][col]), w1 = *reinterpret_cast<const u32*>(&vs[k0 + 1][col]);
      const u32 w2 = *reinterpret_cast<const u32*>(&vs[k0 + 8][col]), w3 = *reinterpret_cast<const u32*>(&vs[k0 + 9][col]);
      const u32 a = __byte_perm(w0, w1, 0x5140), bb = __byte_perm(w2, w3, 0x5140);
      const u32 c = __byte_perm(w0, w1, 0x7362), d = __byte_perm(w2, w3, 0x7362);
      o[0][t] = __byte_perm(a, bb, 0x5410); o[1][t] = __byte_perm(a, bb, 0x7632);
      o[2][t] = __byte_perm(c, d, 0x5410); o[3][t] = __byte_perm(c, d, 0x7632);
    }
    #pragma unroll
    for (int dd = 0; dd < 4; ++dd) {
      const int n = 4 * n4 + dd;
      u8* dst = timg + (size_t)h * NT * 16384 + 8192 + n * 128 + ((cc ^ (n & 7)) << 4);
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[dd][0], o[dd][1], o[dd][2], o[dd][3]);
    }
  }
}
#define AP_ARGS QP_ARGS, const int* page_table, int pt_stride, const int* seqlens, u8* img, int NT, int ps, int L, int win, int nA
#define AP_CALL QP_CALL, page_table, pt_stride, seqlens, img, NT, ps, L, win, nA
extern "C" __global__ void __launch_bounds__(32 * AW) aprep_r(AP_ARGS) { aprep_body<1>(AP_CALL); }
extern "C" __global__ void __launch_bounds__(32 * AW) aprep_n(AP_ARGS) { aprep_body<0>(AP_CALL); }
"""


# =====================================================================================================
# Building the CUDA modules (cupy NVRTC; no load_inline, no __device__ globals: per-launch state is in buffers
# that prepare() puts in `state`, so two imports of this file never share anything on the device)
# =====================================================================================================
_NVRTC = ("-std=c++17", "--gpu-architecture=sm_90a", "-default-device")


def _wgmma_src(n):
    """wgmma m64nNk16 bf16 with the A operand in registers (4 x u32) and B (the token tile) from smem."""
    nr = n // 2
    outs = ",".join(f"%{i}" for i in range(nr))
    asm = ("{\\n.reg .pred p;\\nsetp.ne.b32 p, %" + str(nr + 4) + ", 0;\\n"
           f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, "
           f"{{%{nr},%{nr+1},%{nr+2},%{nr+3}}}, %{nr+5}, p, 1, 1, 0;\\n}}\\n")
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, int sd) {{\n"
            f'  asm volatile("{asm}" : {cons} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(sd), "l"(desc));\n}}\n')


def _moe_src(body, bt, st, mode, defs=""):
    """MoE module source: one consume<N> instance per token-tile width N = 8, 16, ..., bt (`mode`: its C++ expression)."""
    ns = range(8, bt + 1, 8)
    fns = "".join(_wgmma_src(n) for n in ns)
    disp = "\n  ".join(f"if constexpr (N == {n}) wgmma_n{n}(d, a[0], a[1], a[2], a[3], desc, 1);" for n in ns)
    call = f"consume<{{n}}>({mode}, smem, full, empty, it, wg, v, lane, tid, gs, outp, tile, rows, stage_out, sig, pend)"
    cases = "\n      ".join(f"case {n // 8}: {call.format(n=n)}; break;" for n in ns)
    common = MOE_COMMON_SRC.replace("WGMMA_FNS", fns).replace("WGMMA_DISPATCH", disp)
    return (f"#define SCALE_CEXP {SCALE_CEXP}\n#define GMUL {GMUL:.1f}f\n#define BT {bt}\n#define ST {st}\n" + defs + BASE_SRC + common
            + body.replace("CONSUME_CASES", cases))


def _gemm_smem(c, mode):
    stage = (c["bt"] * 128 + 4608 + 1023) // 1024 * 1024
    return 1024 + c["st"] * stage + mode * c["bt"] * 128 + 2 * c["st"] * 8 + 64


def _msk_smem(mode):
    stage = (MSK_KSB * 4608 + MSK_KSB * MSK_NTM * 1024 + 127) // 128 * 128
    return MSK_ST * stage + mode * 4096 + 2 * MSK_ST * 8


FUSED_SMEM = _gemm_smem(dict(bt=FUSED_BT, st=FUSED_ST), 2)
FA_SMEM = 1024 + FA_NC * 4096 + FA_ST * 32768 + 2 * FA_ST * 8 + 64
FA_SMEM_B = 1024 + FA_NC * 4096 + FA_ST * 32768 + 1024 + 128 * 144 + 64
FB_TMIN = 2048
SK_CAP = 1 << 18                 # fa_fwdk: unit x WG counters (U * FA_NC <= SK_CAP)
SK_GRID = 0
SK_Q, SK_C0 = 8, 16
SK_SEL = 3
FB_NTMIN = 1 << 30                   # fa_fwdb only from 256 key tiles (32K keys) per request; shorter: aprep's image
FB_CAP, FB_BMAX = 1 << 20, 1024   # fa_fwdb: ready flags (requests x image tiles); ctl = [epoch, CTAs out, per-request counters]


def build_kernels():
    """All CUDA kernels: {name: (cupy function, dynamic smem)}."""
    K = {}

    def fn(mod, name, key=None, smem=0):
        f = mod.get_function(name)
        if smem:
            f.max_dynamic_shared_size_bytes = smem
        K[key or name] = (f, smem)
    for name, c in (("big", BIG), ("small", SMALL)):
        defs = f"#define FUSED 0\n#define CTAS {c['ctas']}\n#define REGP {c['regp']}\n#define REGC {c['regc']}\n"
        mod = cp.RawModule(code=_moe_src(MOE_WG_SRC + MOE_GEMM_SRC, c["bt"], c["st"], "MODE", defs), options=_NVRTC,
                           name_expressions=["moe_gemm<1>", "moe_gemm<2>"])
        for mode in (1, 2):
            fn(mod, f"moe_gemm<{mode}>", f"moe_gemm_{name}{mode}", _gemm_smem(c, mode))
    # moe_msk gets its own module: compiled together with the small moe_gemm, that kernel's SASS changes
    cases = "\n    else ".join(f"if (n8 <= {k}) msk_unit<{k}, MODE>(sbase, full, empty, slot, ph, stage_out, outp, xstride, rows, gs, warp, lane, tid);"
                               for k in range(1, MSK_NTM + 1))
    msk = (f"#define MSK_KSB {MSK_KSB}\n#define MSK_ST {MSK_ST}\n#define MSK_NTM {MSK_NTM}\n#define MSK_CPS {MSK_CPS}\n"
           + MOE_MSK_SRC.replace("MSK_CASES", cases))
    mod = cp.RawModule(code=_moe_src(msk, SMALL["bt"], SMALL["st"], ""), options=_NVRTC, name_expressions=["moe_msk<1>", "moe_msk<2>"])
    for mode in (1, 2):
        fn(mod, f"moe_msk<{mode}>", f"moe_msk{mode}", _msk_smem(mode))
    mod = cp.RawModule(code=_moe_src(MOE_WG_SRC + MOE_FUSED_SRC, FUSED_BT, FUSED_ST, "mode", "#define FUSED 1\n"), options=_NVRTC,
                       name_expressions=["moe_fused"])
    fn(mod, "moe_fused", smem=FUSED_SMEM)

    regs = lambda n: ",".join(f"%{i}" for i in range(n))
    f64 = ",".join(f'"+f"(d[{i}])' for i in range(64))
    f32 = ",".join(f'"+f"(d[{i}])' for i in range(32))
    qk = ('asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\n"\n'
          '"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {' + regs(64) + '}, %64, %65, p, 1, 1;\\n}\\n"\n'
          f': {f64} : "l"(da), "l"(db), "r"(acc));')
    pv = ('asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {' + regs(32) +
          '}, {%32,%33,%34,%35}, %36, 1, 1, 1;\\n"\n'
          f': {f32} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));')
    src = f"#define NC {FA_NC}\n#define ST {FA_ST}\n#define IL 0\n#define UA 0\n#define T64 0\n" + BASE_SRC + FA_SRC.replace("QK_ASM", qk).replace("PV_ASM", pv)
    mod = cp.RawModule(code=src, options=_NVRTC)
    fn(mod, "kv_image")
    fn(mod, "fa_fwd", smem=FA_SMEM)
    fn(mod, "fa_fwdp", smem=FA_SMEM)
    fn(mod, "fa_fwdb", smem=FA_SMEM_B)
    fn(mod, "fa_fwdk", smem=FA_SMEM)
    mod = cp.RawModule(code=RS_SRC, options=_NVRTC[:2])
    fn(mod, "rs_f"); fn(mod, "rs8p_b")
    mod = cp.RawModule(code=f"#define NT {BND_NT}\n#define MINB {BND_MINB}\n" + BND_SRC, options=_NVRTC[:2])
    fn(mod, "attn_bound"); fn(mod, "ffn_bound")
    mod = cp.RawModule(code=PREP_SRC, options=_NVRTC[:2])
    for n in ("qprep_r", "qprep_n", "aprep_r", "aprep_n"):
        fn(mod, n)
    return K


# ---- launches: cuLaunchKernelEx; pdl=True adds programmatic stream serialization: such kernels start with
# griddepcontrol.launch_dependents + wait, so the next kernel's CTAs launch (and run their prologue) while this
# one drains, but every kernel still waits for its predecessor to complete before touching memory.
class _LaunchAttr(_ct.Structure):
    _fields_ = [("id", _ct.c_int), ("pad", _ct.c_int), ("val", _ct.c_int * 16)]


class _LaunchCfg(_ct.Structure):
    _fields_ = [("gx", _ct.c_uint), ("gy", _ct.c_uint), ("gz", _ct.c_uint), ("bx", _ct.c_uint), ("by", _ct.c_uint), ("bz", _ct.c_uint),
                ("smem", _ct.c_uint), ("stream", _ct.c_void_p), ("attrs", _ct.POINTER(_LaunchAttr)), ("nattrs", _ct.c_uint)]


_CUDA = _ct.CDLL("libcuda.so.1")
_PDL = _LaunchAttr(id=6)          # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1
_PDL.val[0] = 1
_CT = {np.uint64: _ct.c_uint64, np.int32: _ct.c_int32, np.uint32: _ct.c_uint32, np.float32: _ct.c_float}


def _p(t):
    return np.uint64(t.data_ptr())


def launch(k, grid, block, args, stream=None, pdl=False):
    """k = (cupy function, dynamic smem); args: numpy scalars (pointers as np.uint64)"""
    f, smem = k
    s = (stream or torch.cuda.current_stream()).cuda_stream
    grid = tuple(grid) + (1,) * (3 - len(grid))
    cfg = _LaunchCfg(*grid, block, 1, 1, smem, s, _ct.pointer(_PDL) if pdl else None, int(pdl))
    cargs = [_CT[type(a)](a) for a in args]
    params = (_ct.c_void_p * len(cargs))(*[_ct.addressof(a) for a in cargs])
    r = _CUDA.cuLaunchKernelEx(_ct.byref(cfg), _ct.c_void_p(f.kernel.ptr), params, None)
    if r != 0:
        raise RuntimeError(f"cuLaunchKernelEx {r}")


# =====================================================================================================
# Dense GEMMs: cuBLASLt (ctypes) with a fixed heuristic algo for the LT_PICKS shapes, else SGLang's dispatch
# =====================================================================================================
class _LtAlgo(_ct.Structure):
    _fields_ = [("data", _ct.c_uint64 * 8)]


class _LtHeur(_ct.Structure):
    _fields_ = [("algo", _LtAlgo), ("workspaceSize", _ct.c_size_t), ("state", _ct.c_int), ("wavesCount", _ct.c_float),
                ("reserved", _ct.c_int * 4)]


_LTLIB = None


def _ltlib():
    global _LTLIB
    if _LTLIB is None:
        cands = glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cu13", "lib", "libcublasLt.so.13")) + ["libcublasLt.so.13"]
        L = _ct.CDLL(cands[0])
        h = _ct.c_void_p()
        assert L.cublasLtCreate(_ct.byref(h)) == 0
        L._h = h
        _LTLIB = L
    return _LTLIB


class LtGemm:
    """row-major D[M, N] (bf16 or fp32) = A[M, K] @ W[N, K]^T with heuristic algo number `pick` (of the first 8)."""
    def __init__(self, M, N, K, pick, ws, out_dtype=torch.bfloat16):
        L = _ltlib()
        self.M, self.N, self.ws, self.od = M, N, ws, out_dtype
        dt = 0 if out_dtype == torch.float32 else 14     # CUDA_R_32F / CUDA_R_16BF

        def ok(r):
            if r != 0:
                raise RuntimeError(f"cublasLt {r}")
        self.desc = _ct.c_void_p()
        ok(L.cublasLtMatmulDescCreate(_ct.byref(self.desc), 68, 0))   # CUBLAS_COMPUTE_32F, CUDA_R_32F scale
        ta, tb = _ct.c_int(1), _ct.c_int(0)
        ok(L.cublasLtMatmulDescSetAttribute(self.desc, 3, _ct.byref(ta), 4))   # TRANSA = T
        ok(L.cublasLtMatmulDescSetAttribute(self.desc, 4, _ct.byref(tb), 4))   # TRANSB = N
        self.la, self.lb, self.lc = _ct.c_void_p(), _ct.c_void_p(), _ct.c_void_p()
        ok(L.cublasLtMatrixLayoutCreate(_ct.byref(self.la), 14, _ct.c_uint64(K), _ct.c_uint64(N), _ct.c_int64(K)))
        ok(L.cublasLtMatrixLayoutCreate(_ct.byref(self.lb), 14, _ct.c_uint64(K), _ct.c_uint64(M), _ct.c_int64(K)))
        ok(L.cublasLtMatrixLayoutCreate(_ct.byref(self.lc), dt, _ct.c_uint64(N), _ct.c_uint64(M), _ct.c_int64(N)))
        pref = _ct.c_void_p()
        ok(L.cublasLtMatmulPreferenceCreate(_ct.byref(pref)))
        wsb = _ct.c_uint64(ws.numel())
        ok(L.cublasLtMatmulPreferenceSetAttribute(pref, 1, _ct.byref(wsb), 8))
        res = (_LtHeur * 8)()
        n = _ct.c_int()
        ok(L.cublasLtMatmulAlgoGetHeuristic(L._h, self.desc, self.la, self.lb, self.lc, self.lc, pref, 8, res, _ct.byref(n)))
        self.heur = [res[i] for i in range(n.value) if res[i].state == 0][pick]
        self.alpha, self.beta = _ct.c_float(1.0), _ct.c_float(0.0)

    def __call__(self, a, w):
        L = _LTLIB
        out = torch.empty((self.M, self.N), dtype=self.od, device=a.device)
        r = L.cublasLtMatmul(L._h, self.desc, _ct.byref(self.alpha), _ct.c_void_p(w.data_ptr()), self.la,
                             _ct.c_void_p(a.data_ptr()), self.lb, _ct.byref(self.beta), _ct.c_void_p(out.data_ptr()), self.lc,
                             _ct.c_void_p(out.data_ptr()), self.lc, _ct.byref(self.heur.algo), _ct.c_void_p(self.ws.data_ptr()),
                             _ct.c_size_t(self.ws.numel()), _ct.c_void_p(torch.cuda.current_stream().cuda_stream))
        assert r == 0, r
        return out


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def lt_prepare(dense, device):
    """{(name, M): LtGemm} for LT_PICKS, each verified bit-identical to torch on a random input; failures are dropped
    (those GEMMs then use _gemm / torch.mm)."""
    lt = {}
    try:
        # a 0-byte workspace: the heuristic then returns the same tiles as "ssched" variants, which need no workspace
        # Memset node before each GEMM (3-4 per layer at T = 3012 / 16384, each a ~4 us gap in the graph); bit-identical
        ws = torch.empty(256, dtype=torch.uint8, device=device)[:0]
        for M, pk in LT_PICKS.items():
            for name, pick in pk.items():
                try:
                    w = dense[name]
                    od = torch.float32 if name == "poolrt" else torch.bfloat16
                    g = LtGemm(M, w.shape[0], w.shape[1], pick, ws, od)
                    a = torch.randn((M, w.shape[1]), device=device).to(torch.bfloat16)
                    ref_ = torch.mm(a, w.t(), out_dtype=torch.float32) if od == torch.float32 else _gemm(a, w)
                    if torch.equal(g(a, w), ref_):
                        lt[(name, M)] = g
                    del a, ref_
                except Exception:
                    pass
    except Exception:
        lt.clear()
    torch.cuda.synchronize()
    return lt


def _dense(state, name, x):
    """BF16 out GEMM x @ W^T for qkv_gate / o / pooler / unpooler."""
    w = state["dense"][name]
    g = state["lt"].get((name, x.shape[0]))
    if g is not None and x.is_contiguous() and w.is_contiguous():
        return g(x, w)
    return _gemm(x, w)


# =====================================================================================================
# Expert weight pack (lossless): per expert and matrix, [row tile rt (128 rows)][k-step ks (64 k)] blocks of
# 4608 B = codes [8 m-tiles][32 lanes][16 B] (each lane's wgmma A fragment, bits arranged for dq8) followed by
# scales [8][32][2 B] (E4M3 magnitude re-encoded as a bf16 exponent/mantissa byte, sign folded into the codes).
# =====================================================================================================
def _bit_map():
    """(rh, c, h, b) -> source bit in the packed 32-bit word (inverse of dq8)."""
    rots = {0: (-6, -6), 1: (-3, -3), 2: (0, -4), 3: (7, -5)}
    out = {}
    for rh in range(2):
        for c in range(2):
            for h in range(2):
                R = rh + 2 * c
                for b in range(4):
                    p = 16 * h + (6, 7, 8, 15)[b]
                    r = rots[R][1] if b == 3 else rots[R][0]
                    out[(rh, c, h, b)] = (p + r) % 32
    assert sorted(out.values()) == list(range(32))
    return out


_LIN_ROWS = [8, 16, 32, 67108864, 1, 2, 4, 142608512, 524544, 4096, 8192, 16384, 32768, 512, 68, 142608384, 524288, 1048576, 2097152, 1024, 65536, 131072, 262144, 142606336, 16777216, 268435456, 536870912, 1073741824, 2147483648, 33554432, 4456448, 134217728]


def _lin_words(word):
    """int32 code words q -> p = T q over GF(2) (bit i of p = parity(q & _LIN_ROWS[i])): the dq8 layout."""
    q = word.view(torch.int32)
    p = torch.zeros_like(q)
    for i, m in enumerate(_LIN_ROWS):
        x = q & (m - (1 << 32) if m >= 1 << 31 else m)
        x = x ^ (x >> 16); x = x ^ (x >> 8); x = x ^ (x >> 4); x = x ^ (x >> 2); x = x ^ (x >> 1)
        p |= (x & 1) << i if i < 31 else -(x & 1) * (1 << 31)
    return p


def pack_matrix(w, sf):
    """w uint8 [N, K/2], sf e4m3 [N, K/16] -> codes uint8 [N/128 rt][K/64 ks][8 mt][32 lanes][16 B],
    scales uint8 [rt][ks][8][32][2]."""
    bit_map = _bit_map()
    N = w.shape[0]
    K = w.shape[1] * 2
    codes = torch.empty((N, K), dtype=torch.int32, device=w.device)
    wi = w.to(torch.int32)
    codes[:, 0::2] = wi & 15
    codes[:, 1::2] = wi >> 4
    sb = sf.view(torch.uint8).to(torch.int32)
    neg = (sb & 0x80) != 0
    sabs = sb & 0x7F
    zero = sabs == 0
    assert not bool((sabs == 0x7F).any()), "NaN scale"
    cb = codes.view(N, K // 16, 16)
    cb ^= (neg.to(torch.int32) * 8).unsqueeze(-1)          # negative scale -> flip the codes' sign bits
    cb.masked_fill_(zero.unsqueeze(-1), 0)
    sval = sabs.to(torch.uint8).view(torch.float8_e4m3fn).float() * (2.0 ** SCALE_Y)
    bits = sval.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    assert bool(((bits & 15) == 0).all())
    byte = (bits - SCALE_CEXP * 128) >> 4
    byte = torch.where(zero, torch.zeros_like(byte), byte)
    assert int(byte.min()) >= 0 and int(byte.max()) <= 255
    # k = ks*64 + t4*16 + j*4 + c*2 + h ; row = mt*16 + rh*8 + g
    t = codes.view(N // 16, 2, 8, K // 64, 4, 4, 2, 2)    # mt rh g ks t4 j c h
    t = t.permute(0, 3, 2, 4, 5, 1, 6, 7)                  # mt ks g t4 j rh c h
    word = torch.zeros(t.shape[:5], dtype=torch.int64, device=w.device)
    for (rh, c, h, b), src in bit_map.items():
        word |= ((t[..., rh, c, h] >> b) & 1).to(torch.int64) << src
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)   # [mt][ks][g][t4][j]
    word = _lin_words(word.view(N // 128, 8, K // 64, 32, 4).permute(0, 2, 1, 3, 4).contiguous())
    s = byte.view(N // 16, 2, 8, K // 64, 4).permute(0, 3, 2, 4, 1)              # mt ks g t4 rh
    s = s.reshape(N // 128, 8, K // 64, 32, 2).permute(0, 2, 1, 3, 4).contiguous().to(torch.uint8)
    return word.view(torch.uint8).view(-1), s.view(-1)


def w13_row_order(d_expert=D_EXPERT):
    """Packed w13 row -> original row: row tile rt, WG w, warp v, half h (gate/up), g. Gate and up rows of the same
    feature land in one thread's accumulators (SiLU(gate) * up in the epilogue), features k-permuted per 64-quad
    to match the activation layout the next GEMM reads."""
    p = torch.arange(64)
    j, c = p // 16, p % 16
    perm = 16 * ((c % 8) // 2) + 4 * j + c % 2 + 2 * (c // 8)   # logical k position -> feature in a 64-k quad
    idx = torch.arange(2 * d_expert)
    rt, rem = idx // 128, idx % 128
    w, v, h, g = rem // 64, (rem // 16) % 4, (rem // 8) % 2, rem % 8
    feat = rt * 64 + perm[w * 32 + v * 8 + g]
    return h * d_expert + feat


def pack_bank(weights):
    """Expert pack: per expert, the w13 blocks (rows in w13_row_order) and the w2 blocks, codes + scales interleaved."""
    order = w13_row_order().to(weights["w13"].device)
    q13, q2 = [], []
    for e in range(LOCAL_EXPERTS):
        for lst, w, sf in ((q13, weights["w13"][e][order], weights["w13_sf"][e][order]), (q2, weights["w2"][e], weights["w2_sf"][e])):
            a, b = pack_matrix(w, sf)
            lst.append(torch.cat([a.view(-1, 4096), b.view(-1, 512)], 1).view(-1))
            del a, b
    return {"q13": torch.stack(q13).contiguous(), "q2": torch.stack(q2).contiguous(),
            "gs13": weights["w13_gs"][:LOCAL_EXPERTS].float().contiguous(), "gs2": weights["w2_gs"][:LOCAL_EXPERTS].float().contiguous()}


# =====================================================================================================
# Triton kernels
# =====================================================================================================
@triton.jit
def _fa_combine_kernel(opart, ml, gate_ptr, stride_g, out_ptr, T16, NS: tl.constexpr, eps):
    """Merge the NS key splits of fa_fwd (log2-domain m, l), then the output norm * sigmoid(gate)."""
    t = tl.program_id(0)
    hd = tl.arange(0, 16)[:, None]
    d = tl.arange(0, 64)[None, :]
    row = t * 16 + hd
    M = tl.full([16, 1], -float("inf"), tl.float32)
    for s in tl.static_range(NS):
        M = tl.maximum(M, tl.load(ml + (s * T16 + row) * 2))
    acc = tl.zeros([16, 64], tl.float32)
    lsum = tl.zeros([16, 1], tl.float32)
    for s in tl.static_range(NS):
        m = tl.load(ml + (s * T16 + row) * 2)
        l = tl.load(ml + (s * T16 + row) * 2 + 1)
        w = tl.exp2(m - M)
        lsum += w * l
        acc += w * tl.load(opart + (s * T16 + row).to(tl.int64) * 64 + d)
    x = acc / lsum
    x = x * tl.rsqrt(tl.sum(x * x, axis=1)[:, None] / 64 + eps)
    gt = tl.load(gate_ptr + t.to(tl.int64) * stride_g + hd * 64 + d).to(tl.float32)
    y = x * tl.sigmoid(gt)
    tl.store(out_ptr + t.to(tl.int64) * 1024 + hd * 64 + d, y.to(tl.bfloat16))


@triton.jit
def _gather_y_kernel(y_ptr, dst_ptr, tw_ptr, w_ptr, out_ptr, T, Tp, eps, D: tl.constexpr, TOPK: tl.constexpr):
    """Post-expert norm ((1 + w) first, then RMSNorm) of each local expert's output (y[e][ft][Tp][64],
    rows 128B-swizzled), weighted and summed."""
    t = tl.program_id(0)
    ch = tl.arange(0, D // 8)[:, None]
    pe = tl.arange(0, 8)[None, :]
    ft = ch // 8
    c8 = ch % 8
    f = ch * 8 + pe
    w = tl.load(w_ptr + f).to(tl.float32)
    acc = tl.zeros([D // 8, 8], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        d = tl.load(dst_ptr + t * TOPK + k)
        if d >= 0:
            off = (d.to(tl.int64) + ft * Tp) * 64 + ((c8 ^ (d & 7)) * 8) + pe
            yv = tl.load(y_ptr + off).to(tl.float32) * w
            inv = tl.rsqrt(tl.sum(tl.sum(yv * yv, axis=1), axis=0) / D + eps)
            acc += yv * (inv * tl.load(tw_ptr + t * TOPK + k))
    tl.store(out_ptr + t.to(tl.int64) * D + f, acc.to(tl.bfloat16))


# =====================================================================================================
# Stages
# =====================================================================================================
def _fa_splits(B, L, win, nsm=132, target=4):
    """Key splits per (row tile, kv head) unit for fa_fwd (> 1 adds the combine kernel)."""
    nrt = (L + 8 * FA_NC - 1) // (8 * FA_NC)
    units = B * 2 * nrt
    if win:   # ~17 key tiles per row tile: few splits, short combine (t1s: 2, t4s / 16K: 1)
        return max(1, min(4, round(160 / units)))
    if units >= nsm * target:
        return 1
    if units >= nsm and units / (-(-units // nsm) * nsm) >= 0.93:
        return 1      # already fills its waves (t4f: 256 units): no split, no combine
    # smallest split count >= 2 whose CTA count fills its last wave (wave quantization dominates here)
    for ns in range(2, 17):
        u = units * ns
        if u / (-(-u // nsm) * nsm) >= 0.93:
            return ns
    return max(1, min(16, round(nsm * target / units)))   # > 16 splits: Triton hangs compiling the combine


def _img_tiles(page_table, ps, L, win):
    """key tiles per request image: the whole table (full layers) or the window + block (+ one zero tile)"""
    return (page_table.shape[1] * ps + 127) // 128 + 1 if not win else (L + win - 1 + 127) // 128 + 2


def _fb_build(B, L, NT, win):
    """fa_fwdb (in-FA image build) for full layers with FB_TMIN < T <= 4096 and long contexts (>= FB_NTMIN key tiles)"""
    return not win and FB_TMIN < B * L <= 4096 and NT >= FB_NTMIN and B * NT <= FB_CAP and B <= FB_BMAX


def qkv_prep(K, qkv, data, cfg, cnt, cos_sin, B, L, NT, fb):
    """q -> FP8 (QK-norm, RoPE; unscaled, as FA3), new k / v -> FP8 cache; zeroes cnt. Returns (q8, image or None):
    T <= APREP_MAX without fa_fwdb, aprep also builds the attention image (the image CTAs compute the new keys)."""
    T, dev, pt = B * L, qkv.device, data["page_table"]
    q8 = torch.empty((T, 16, 64), dtype=FP8, device=dev)
    rope = "r" if cfg["rope_theta"] else "n"
    args = (_p(qkv), np.int32(qkv.stride(0)), _p(q8), _p(data["k_cache"]), _p(data["v_cache"]), _p(data["cache_loc"]),
            _p(data["positions"]), _p(cos_sin), _p(cnt), np.float32(RMS_EPS), np.float32(1.0), np.int32(T))
    if T > APREP_MAX or fb:
        launch(K["qprep_" + rope], ((T + QP_TPC - 1) // QP_TPC,), 32 * QP_TPC, args, pdl=True)
        return q8, None
    img = torch.empty((B, 2, NT, 16384), dtype=torch.uint8, device=dev)
    launch(K["aprep_" + rope], (B * NT + (T + 15) // 16,), 512,
           args + (_p(pt), np.int32(pt.stride(0)), _p(data["cache_seqlens"]), _p(img), np.int32(NT), np.int32(cfg["page_size"]),
                   np.int32(L), np.int32(cfg["window"]), np.int32(B * NT)), pdl=True)
    return q8, img


def attention(K, q8, data, gate, B, L, ps, win, NT, fb, img, kcnt=None, nsm=132):
    """q8 [T, 16, 64] FP8 (unscaled), paged FP8 caches -> bf16 [T, 1024] = rmsnorm(attn) * sigmoid(gate).
    img: aprep's image, else kv_image builds it (or fa_fwdb, when fb holds its flags)."""
    pt, seqlens = data["page_table"], data["cache_seqlens"]
    dev, T = q8.device, B * L
    if img is None:
        img = torch.empty((B, 2, NT, 16384), dtype=torch.uint8, device=dev)
        if fb is None:
            launch(K["kv_image"], (NT, B), 128, (_p(data["k_cache"]), _p(data["v_cache"]), _p(pt), np.int32(pt.stride(0)), _p(seqlens),
                                                 _p(img), np.int32(NT), np.int32(ps), np.int32(L), np.int32(win)), pdl=True)
    nrt = (L + 8 * FA_NC - 1) // (8 * FA_NC)
    U = nrt * B * 2
    if fb is None and kcnt is not None and U * FA_NC <= SK_CAP and SK_SEL != (2 if win else 1) and not (SK_SEL == 3 and win and T <= 4096):
        # stream-K: equal stage shares per CTA, in-kernel merge of split units (no combine kernel)
        G = SK_GRID or nsm
        opart = torch.empty((G * FA_NC * 9 * 128 * 4,), dtype=torch.float32, device=dev)
        out = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
        launch(K["fa_fwdk"], (G,), 128 * (FA_NC + 1),
               (_p(q8), _p(img), _p(seqlens), _p(opart), _p(opart), _p(gate), np.int32(gate.stride(0)), _p(out),
                np.int32(B), np.int32(L), np.int32(NT), np.int32(nrt), np.int32(1), np.int32(T * 16),
                np.float32(FA_SC), np.uint32(0), np.int32(win), _p(kcnt), np.int32(SK_Q), np.int32(SK_C0)), pdl=True)
        return out
    ns = _fa_splits(B, L, win)
    if ns > 1:
        opart = torch.empty((ns, T * 16, 64), dtype=torch.float32, device=dev)
        ml = torch.empty((ns, T * 16, 2), dtype=torch.float32, device=dev)
    else:
        opart = ml = q8   # unused
    out = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
    grid = nrt * B * 2 * ns
    # slf = softmax scale in log2 units (applied to the FP32 scores, as FA3), sl2 unused
    fa_args = (_p(q8), _p(img), _p(seqlens), _p(opart), _p(ml), _p(gate), np.int32(gate.stride(0)), _p(out),
               np.int32(B), np.int32(L), np.int32(NT), np.int32(nrt), np.int32(ns), np.int32(T * 16),
               np.float32(FA_SC), np.uint32(0), np.int32(win))
    if fb is not None:
        launch(K["fa_fwdb"], (grid,), 128 * (FA_NC + 1), fa_args + (_p(data["k_cache"]), _p(data["v_cache"]), _p(pt), np.int32(pt.stride(0)),
                                                                   np.int32(ps), _p(fb[0]), _p(fb[1])), pdl=True)
    elif win and ns == 1:
        launch(K["fa_fwdp"], (min(grid, 132),), 128 * (FA_NC + 1), fa_args, pdl=True)
    else:
        launch(K["fa_fwd"], (grid,), 128 * (FA_NC + 1), fa_args, pdl=True)
    if ns > 1:
        _fa_combine_kernel[(T,)](opart, ml, gate, gate.stride(0), out, T * 16, NS=ns, eps=1e-5, num_warps=4)
    return out


def route(state, ffn_input, local_start, cnt):
    """Pooler + router GEMM(s), then routing + pre-expert norm + scatter into the MoE activation layout."""
    K, T, dev = state["k"], ffn_input.shape[0], ffn_input.device
    ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    topk_w = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
    dst = torch.empty((T * TOP_K,), dtype=torch.int32, device=dev)   # each local pair's slab row e * 64 * Tp + rank, else -1
    pr = state["pooler_router"]
    if T <= FUSED_ROUTER_MAX_TOKENS:
        # one [T, 4608] FP32-out GEMM: pooler | router hi | router lo (the norm then reads the FP32 pooler output)
        g = state["lt"].get(("poolrt", T))
        out = g(ffn_input, pr) if g is not None else torch.mm(ffn_input, pr.t(), out_dtype=torch.float32)
        pooled, logits, f, per_cta = out[:, :D_EXPERT], out[:, D_EXPERT:], K["rs_f"], 2
    else:
        pooled = _dense(state, "pooler", ffn_input)
        logits = torch.mm(ffn_input, pr[D_EXPERT:].t(), out_dtype=torch.float32)
        f, per_cta = K["rs8p_b"], 8
    Tp = (T + 64 + 7) // 8 * 8   # slab rows per expert: >= T, + 64 so a tile's rounded-up bulk loads stay in the slab
    xbuf = torch.empty((LOCAL_EXPERTS, 64, Tp, 64), dtype=torch.bfloat16, device=dev)
    launch(f, ((T + per_cta - 1) // per_cta,), 256,
           (_p(logits), np.int32(logits.stride(0)), np.int32(N_EXPERTS), _p(state["router_bias"]), _p(local_start), _p(ids), _p(topk_w),
            _p(cnt), _p(dst), _p(pooled), np.int32(pooled.stride(0)), _p(state["pre_expert_w32"]), _p(xbuf), np.int32(T), np.int32(Tp),
            np.float32(ROUTER_MULT), np.float32(ROUTE_EPS), np.float32(RMS_EPS)), pdl=True)
    return ids, topk_w, dst, xbuf, Tp


def moe(state, xbuf, cnt, T, Tp):
    """Both expert GEMMs (SiLU(gate) * up fused into the first one's epilogue) on xbuf [32][64][Tp][64]; each
    kernel takes the experts whose token count is in its (lo, hi] range. Returns y in the same layout."""
    K, bank, nsm = state["k"], state["bank"], state["nsm"]
    act = torch.empty_like(xbuf)
    cur, side = torch.cuda.current_stream(), state["side"]
    side.wait_stream(cur)

    def gemm(name, grid, mode, xin, xout, lo, hi, stream):
        q, gs = (bank["q13"], bank["gs13"]) if mode == 1 else (bank["q2"], bank["gs2"])
        launch(K[f"{name}{mode}"], (grid,), 160 if name == "moe_msk" else 384,
               (_p(q), _p(gs), _p(xin), _p(xout), _p(cnt), np.int32(Tp), np.int32(lo), np.int32(hi)), stream)
    if T <= FUSED_MAX:
        # side: moe_msk G1, G2 (<= 32 tokens); side_hi (higher priority, so its CTAs get SMs first as moe_fused's
        # tail frees them): BT=64 G1, G2 (33..64); this stream: moe_fused for the rest
        y = torch.empty_like(xbuf)
        side_hi = state["side_hi"]
        side_hi.wait_stream(cur)
        for mode, xin, xout in ((1, xbuf, act), (2, act, y)):
            gemm("moe_msk", nsm * MSK_CPS, mode, xin, xout, 0, TH_TINY, side)
            gemm("moe_gemm_small", nsm * SMALL["ctas"], mode, xin, xout, TH_TINY, TH_FUSED, side_hi)
        launch(K["moe_fused"], (nsm,), 384,
               (_p(bank["q13"]), _p(bank["gs13"]), _p(bank["q2"]), _p(bank["gs2"]), _p(xbuf), _p(act), _p(y), _p(cnt),
                _p(state["fused_ctr"]), np.int32(Tp), np.int32(TH_FUSED)))
        cur.wait_stream(side)
        cur.wait_stream(side_hi)
        return y
    # chain path: small experts' G1, G2 on the side stream, big experts' G1, G2 (BT=256) here. y reuses xbuf:
    # each expert's G2 only overwrites its own slab rows, which only its own G1 read.
    for mode, xin, xout in ((1, xbuf, act), (2, act, xbuf)):
        gemm("moe_gemm_small", nsm * SMALL["ctas"], mode, xin, xout, 0, TH_BIG, side)
    for mode, xin, xout in ((1, xbuf, act), (2, act, xbuf)):
        gemm("moe_gemm_big", nsm * BIG["ctas"], mode, xin, xout, TH_BIG, 1 << 30, cur)
    cur.wait_stream(side)
    return xbuf


# =====================================================================================================
def prepare(weights):
    """One stored copy per weight:
      qkv_gate, o, unpooler: the input BF16 tensors (aliased)
      pooler + router: ONE BF16 [pooler; router_hi; router_lo] (4608 x 8192), the router as a hi + lo pair
      experts: the W4A16 pack (codes + re-encoded scales interleaved; each 32-bit code word stored as a GF(2)-linear
        bijection of its 8 E2M1 codes (_lin_words), same bits and size, so dq8 is 8 ops); global scales FP32 (input)
      norms FP32 (1 + w), residual gates FP32 (alpha, beta), post-expert norm BF16 (1 + w), router bias FP32."""
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    pr = torch.cat([weights["pooler"], hi, lo], 0).contiguous()
    del hi, lo
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it (a constant table, not a weight)
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)

    def gate_coeffs(gate):   # MuseSpark1xNormPreservingResidualConnection, temperature 0.3
        w = gate.float() / 0.3
        beta = torch.sigmoid(w)
        alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
        return alpha.contiguous(), beta.contiguous()
    al1, be1 = gate_coeffs(weights["attn_residual_gate"])
    al2, be2 = gate_coeffs(weights["ffn_residual_gate"])
    one = lambda n: (1.0 + weights[n].float()).contiguous()
    state = {
        "dense": {"qkv_gate": weights["qkv_gate"].contiguous(), "o": weights["o"].contiguous(),
                  "pooler": pr[:D_EXPERT], "unpooler": weights["unpooler"].contiguous(), "poolrt": pr},
        "pooler_router": pr,
        "router_bias": weights["router_bias"].float().contiguous(),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "post_expert_w": (weights["post_expert_norm"] + 1.0).to(torch.bfloat16).contiguous(),   # == SGLang's
        "pre_expert_w32": (weights["pre_expert_norm"] + 1.0).float().contiguous(),
        "bank": pack_bank(weights),
        "fused_ctr": torch.zeros(1024, dtype=torch.int32, device=device),
        "kcnt": torch.zeros(SK_CAP, dtype=torch.int32, device=device),   # fa_fwdk: per (unit, consumer WG) piece counters   # moe_fused: CTA counter + tile counters
        "fb": (torch.zeros(FB_CAP, dtype=torch.int32, device=device), torch.zeros(2 + 2 * FB_BMAX, dtype=torch.int32, device=device)),
        "nsm": torch.cuda.get_device_properties(device).multi_processor_count,
        "side": torch.cuda.Stream(device, priority=0),
        "side_hi": torch.cuda.Stream(device, priority=-1),
        "bnd": (al1, be1, one("pre_ffn_norm"), one("post_ffn_norm"), al2, be2, one("next_pre_attn_norm")),
        "k": build_kernels(),
    }
    del freqs
    state["lt"] = lt_prepare(state["dense"], device)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    win, ps = cfg["window"], cfg["page_size"]
    # every judged case: kv_scale 1, 16 q / 2 kv heads of 64, int64 positions / cache_loc
    assert cfg["kv_scale"] == 1.0 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
    K, bnd, dev = state["k"], state["bnd"], data["stream"].device

    # attention
    qkv = _dense(state, "qkv_gate", data["attn_input"])
    gate = qkv[:, 16 * 64 + 2 * 2 * 64:]
    cnt = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)   # expert token counts (zeroed by qkv_prep)
    NT = _img_tiles(data["page_table"], ps, L, win)
    fb = state["fb"] if _fb_build(B, L, NT, win) else None
    q8, img = qkv_prep(K, qkv, data, cfg, cnt, state["cos_sin"], B, L, NT, fb)
    o = attention(K, q8, data, gate, B, L, ps, win, NT, fb, img, state["kcnt"], state["nsm"])
    attn_output = _dense(state, "o", o)   # all-reduce: identity

    # post-attention boundary: h = rmsnorm(stream1) * (1 + w) and the row scale r1 (stream1 is recomputed later)
    ffn_input = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    attn_rs = torch.empty((T,), dtype=torch.float32, device=dev)
    launch(K["attn_bound"], (T,), BND_NT, (_p(attn_output), _p(data["stream"]), _p(bnd[0]), _p(bnd[1]), _p(bnd[2]), _p(ffn_input),
                                          _p(attn_rs), np.float32(POST_NORM_EPS), np.float32(RMS_EPS)), pdl=True)
    # router, experts, gather
    ids, topk_w, dst, xbuf, Tp = route(state, ffn_input, data["local_start"], cnt)
    y = moe(state, xbuf, cnt, T, Tp)
    expert_output = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _gather_y_kernel[(T,)](y, dst, topk_w, state["post_expert_w"], expert_output, T, Tp, POST_NORM_EPS,
                           D=D_EXPERT, TOPK=TOP_K, num_warps=8)   # all-reduce: identity
    if T <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, state["dense"]["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))   # all-gather: identity
    else:
        ffn_output = _dense(state, "unpooler", expert_output)

    # post-FFN boundary, with the next layer's pre-attention norm
    stream = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    nxt = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    launch(K["ffn_bound"], (T,), BND_NT, (_p(ffn_output), _p(attn_output), _p(attn_rs), _p(data["stream"]), _p(bnd[0]), _p(bnd[1]),
                                         _p(bnd[3]), _p(bnd[4]), _p(bnd[5]), _p(bnd[6]), _p(stream), _p(nxt),
                                         np.float32(POST_NORM_EPS), np.float32(RMS_EPS)), pdl=True)
    return nxt, stream, ids
