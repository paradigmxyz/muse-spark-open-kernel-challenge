# okc: problem=muse_attention_decode
"""SGLang's attention for Muse Spark Open on H200 (FA3 backend, FP8 E4M3 KV cache), at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f: the kernels between the QKV and output projections
(MuseSpark1xAttention.gated_attention), in order:

  FusedQKNorm (Triton)                 per-head RMSNorm of q and k from the fused projection
                                       output, with interleaved RoPE fused in on sliding layers
  set_kv_buffer                        k and v cast to E4M3 (divided by the cache scales when
                                       set), stored at the step's cache rows (store_cache)
  q.to(float8_e4m3fn)                  as prepare_paged_mha_query does for an FP8 cache
  flash_attn_with_kvcache (FA3)        paged, causal, window (2047, 0) on sliding layers,
                                       5.473/8 softmax scale
  rms_norm_gate (JIT CUDA)             per-head RMSNorm x sigmoid(gate)

Differs from SGLang: the step's positions, cache rows, FA3 lengths and FA3 scheduler metadata
come in with the inputs (SGLang builds them once per step for all layers).

Lean verify-1 sliding merge (our own design, no published source): in the batch-1 WG kernel each owned output row
is merged by one warp, two dims per lane, with no block barrier (LM 1), routed to verify 1 sliding only.

L2 policies on the split-K full-layer paths (our own design, no published source): tcv_attn and tcsw_sk_decode gather
K/V under an evict_first policy and store their partials evict_last, and the merge grids read the partials
evict_first, so the partials stay in L2 for the merge instead of going through DRAM.

Verify merge grid at batch 19 to 64 on page-1 full layers (our own measurement, no published source): one-warp
_vmerge programs of 4 heads instead of 8-warp programs of 16, which shortens the merge tail after tcv_attn.

Lean tcv_attn producer gather (our own implementation; the issue-bound diagnosis follows lee101's verify-step
ablations, openkernels docs/ideas.md): one page-table entry per lane, rows moved by immediate-lane shuffles, every
copy a full 16 bytes (rows past a segment repeat its last key, which the consumers mask), the row offset as one
IMAD.WIDE on a 32-bit row index, and the stage ring walked by rotating counters, cutting the producer loop from
362 to 246 SASS instructions per tile.

Split query build on the verify sliding ring (evo_g1_1, our own implementation; the shared cos/sin table follows the
rotary-embedding cos/sin cache in SGLang and vLLM, and the DSMEM st.async broadcast follows NVIDIA's Hopper cluster
programming guide): each rank builds 1/(C - 1) of the 128 query rows from one cos/sin value per (token, dim pair) and
pushes each E4M3 row into every rank's query tile by st.async on a q_ready mbarrier, the last rank builds only the new
key and value rows, and the producers start their tile loop right after issuing tile 0 instead of waiting for the
whole CTA's query build.

Verify-sliding ring partial push (our own measurement, no published source): each consumer thread of the split-query
ring kernel sends its f16 o / l rows straight to the owning rank as 16-byte st.async messages after a 4 x 4 transpose
inside its quad, instead of staging them and sending one bulk copy per owner; the handoff was bound by the message
count, and the cluster wait to records-in gap was 1.4 us."""

from typing import TypedDict

import os
import re
from concurrent.futures import ThreadPoolExecutor

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import _get_build_directory, load
from sgl_kernel.flash_attn import flash_attn_with_kvcache

from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate


class Config(TypedDict):
    batch: int            # B
    q_len: int            # L: 1 for decode, 8 for a speculative verify block (causal inside it)
    num_q_heads: int      # Hq: 16 per GPU under TP8
    num_kv_heads: int     # Hkv: 2; each serves Hq / Hkv query heads
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers; 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)


class Inputs(TypedDict):
    qkv: torch.Tensor          # bfloat16 [B, L, (2*Hq + 2*Hkv)*64], 2304 under tp8: q (Hq*64), keys (Hkv*64),
                               # values (Hkv*64), the output gate's logits (Hq*64)
    positions: torch.Tensor    # int64 [B*L], each new token's position
    cache_loc: torch.Tensor    # int64 [B*L], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 [], value = e4m3 * v_scale
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    config: Config


RMS_EPS = 1e-5
# Numerics pieces, one compile-time flag each (1 on, 0 off), defined in every CUDA unit:
# NS_VT: verify 16 and 32 full, tcv's linear E4M3 byte rescales past 2^8.75 instead of 2^8.5.
# NS_DLINB: decode 16 and 32 sliding, flat_slide's P as the f16 linear 2^x.
# STK_TBL: verify 16 and 32 full, tcv's uniform share prefix computed in registers instead of loaded.
# STK_E32: decode 32 sliding, flat_slide's PV on E4M3 m16n8k32 with P at 2^8 (NS_DLINB then batch 16 only).
# STK_DFR: decode 16 full, the attend grid as the graph root with the order word read early.
# STK_VM: verify 32 full, _vmerge as 512 programs of 8 heads and 4 warps.
NUMSTACK = {"NS_VT": 1, "NS_DLINB": 0,
            "STK_TBL": 1, "STK_E32": 0, "STK_DFR": 0, "STK_VM": 1}
FP8 = torch.float8_e4m3fn
_NORMS = {}
_ROPE = {}
ROPE_POSITIONS = 1 << 21


def _qk_norm(hq, hkv, d):
    key = (hq, hkv, d)
    if key not in _NORMS:
        _NORMS[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=RMS_EPS)
    return _NORMS[key]


def _cos_sin(theta, d, device):
    """[2^21, d] float32 cos | sin, as SGLang's RotaryEmbedding builds it, cached per theta."""
    cache = _ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


# Pasteable tile engine. Signatures:
#   void page_load(int pages[2], const int* pt, int tbase, int end, int P, int lane)      producer warp
#   template <int PW> void tile_load(uint8_t* st, const uint8_t* K, const uint8_t* V, const int pages[2], int lane,
#                  int pw, int tbase, int P, uint64_t* full)   producer warp pw of PW; st is a 16 KB stage, K at 0, V at 8192;
#                  full counts 32 * PW arrivals
#   void qk(float s[32], uint32_t q_lo, uint32_t k_lo)          S[64 rows, 64 keys] for one KV head (async)
#   void v_to_f16(uint32_t vt, uint32_t vst, int h, int t)       fp8 V half of a stage -> f16 [64 keys][64 d]
#   template <bool EXP> void softmax_f16x2(float s[32], uint32_t p[16], float nb[2], float has[2], float l[2],
#                      float o[32], float sl, bool force, bool mask, int tbase, int lim0, int lim1, int lane)
#   void pv(float o[32], const uint32_t p[16], uint32_t v_lo)    O += P V (async)
#   void write_partial(const float o[32], const float nb[2], const float l[2], float vscale, float* OP, float* LSE,
#                      int64_t rowbase, int L, int h, int warp, int lane)
# q_lo, k_lo, v_lo are desc_lo(shared address); shared addresses are 32-bit (__cvta_generic_to_shared).
# Tiles are 1024-byte aligned, rows 128 bytes, 16-byte chunk c of row r at r*128 + ((c ^ (r & 7)) << 4).
TILE_ENGINE = r"""
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
// cp.async writes come through the generic proxy; wgmma reads through the async proxy.
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// wgmma smem descriptor for a 128B-swizzled tile: start address >> 4 in the low word (LBO 1), and
// SBO 1024 bytes with 128B swizzle in the high word. Byte offsets inside a tile add offset >> 4 to the low word.
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void wgmma_e4m3(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, %32, %33, p, 1, 1;\n}\n"
               : QCONS : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_f16_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

// Producer warp: lane holds the page-table entries of keys tbase + lane and tbase + 32 + lane (-1 past end).
// Nothing consumes the loaded values here, so the loads stay in flight until tile_load two tiles later.
__device__ __forceinline__ void page_load(int* pages, const int* pt, int tbase, int end, int P, int lane) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int tk = tbase + lane + 32 * j;
    pages[j] = -1;
    if (tk < end) pages[j] = __ldg(pt + tk / P);
  }
}
// Gathers one 64-key tile of whole 128-byte K and V rows (both KV heads) into stage st, K at 0 and V at 8192.
template <int PW>
__device__ __forceinline__ void tile_load(uint8_t* st, const uint8_t* K, const uint8_t* V, const int* pages, int lane,
                                          int pw, int tbase, int P, uint64_t* full) {
  const int c = lane & 7;
  int rows[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) rows[j] = pages[j] >= 0 ? pages[j] * P + (tbase + lane + 32 * j) % P : -1;
#pragma unroll
  for (int jj = 0; jj < 16 / PW; ++jj) {
    const int j = jj * PW + pw;
    int r = (lane >> 3) + 4 * j;
    int row = __shfl_sync(0xffffffff, (j >> 3) ? rows[1] : rows[0], r & 31);
    bool ok = row >= 0;
    int64_t off = ok ? (int64_t)row * 128 + c * 16 : 0;
    uint32_t dst = smem_u32(st + r * 128 + ((c ^ (r & 7)) << 4));
    // src-size 0 zero-fills rows past end, so garbage never reaches PV as NaN * 0.
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(K + off), "r"(ok ? 16 : 0) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst + 8192), "l"(V + off), "r"(ok ? 16 : 0) : "memory");
  }
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(full)) : "memory");
}

// Consumer-issued gather (no producer warps): thread t of 256 copies rows t / 8 and t / 8 + 32 at chunk t % 8
// of K and V; pages holds their page-table entries (-1 past end), loaded one tile earlier.
__device__ __forceinline__ void page_load_256(int* pages, const int* pt, int tbase, int end, int P, int t) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int tk = tbase + (t >> 3) + 32 * j;
    pages[j] = -1;
    if (tk < end) pages[j] = __ldg(pt + tk / P);
  }
}
__device__ __forceinline__ void tile_load_256(uint32_t st, const uint8_t* K, const uint8_t* V, const int* pages, int t,
                                              int tbase, int P, uint64_t* full) {
  const int c = t & 7;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int r = (t >> 3) + 32 * j;
    bool ok = pages[j] >= 0;
    int64_t off = ok ? ((int64_t)pages[j] * P + (tbase + r) % P) * 128 + c * 16 : 0;
    uint32_t dst = st + r * 128 + ((c ^ (r & 7)) << 4);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(K + off), "r"(ok ? 16 : 0) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst + 8192), "l"(V + off), "r"(ok ? 16 : 0) : "memory");
  }
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(full)) : "memory");
}

// S = Q K^T for one KV head: q_lo and k_lo are descriptor low words of Q and the K stage at byte h * 64.
__device__ __forceinline__ void qk(float* s, uint32_t q_lo, uint32_t k_lo) {
  wg_fence();
  wgmma_e4m3(s, desc(q_lo), desc(k_lo), 0);
  wgmma_e4m3(s, desc(q_lo + 2), desc(k_lo + 2), 1);
  wg_commit();
}

// Converts head h's 64 fp8 V columns of the stage at vst into a 128B-swizzled f16 tile [64 keys][64 d] at vt
// (shared addresses). Thread t of 128 converts rows t & 63 at 16-byte chunks t >> 6 and 2 + (t >> 6).
__device__ __forceinline__ void v_to_f16(uint32_t vt, uint32_t vst, int h, int t) {
  const int r = t & 63, sw = r & 7;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int ci = (t >> 6) + 2 * k;
    uint32_t x0, x1, x2, x3;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                 : "r"(vst + r * 128 + (((4 * h + ci) ^ sw) << 4)));
    uint32_t y[8];
    asm("{\n.reg .b16 a, b, c, d, e, f, g, h;\n"
        "mov.b32 {a, b}, %8;\nmov.b32 {c, d}, %9;\nmov.b32 {e, f}, %10;\nmov.b32 {g, h}, %11;\n"
        "cvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\ncvt.rn.f16x2.e4m3x2 %2, c;\ncvt.rn.f16x2.e4m3x2 %3, d;\n"
        "cvt.rn.f16x2.e4m3x2 %4, e;\ncvt.rn.f16x2.e4m3x2 %5, f;\ncvt.rn.f16x2.e4m3x2 %6, g;\ncvt.rn.f16x2.e4m3x2 %7, h;\n}"
        : "=r"(y[0]), "=r"(y[1]), "=r"(y[2]), "=r"(y[3]), "=r"(y[4]), "=r"(y[5]), "=r"(y[6]), "=r"(y[7])
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3));
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci) ^ sw) << 4)),
                 "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci + 1) ^ sw) << 4)),
                 "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
  }
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
template <bool EXP>
__device__ __forceinline__ uint32_t ex2_f16x2(uint32_t x) {
  if (!EXP) return x;
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ float2 sum_f16x2(uint32_t x) {
  return __half22float2(*reinterpret_cast<__half2*>(&x));
}
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

template <bool EXP>
__device__ __forceinline__ void exp_pack(const float* x, uint32_t* p, uint32_t* hs) {
  hs[0] = hs[1] = 0;
#pragma unroll
  for (int g = 0; g < 8; ++g)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      float a = x[4 * g + 2 * k], b = x[4 * g + 2 * k + 1];
      p[2 * g + k] = EXP ? pack_f16x2(exp2f(a), exp2f(b)) : pack_f16x2(a, b);
      hs[k] = hadd2(hs[k], p[2 * g + k]);
    }
}

// s is an m64n64 accumulator: s[4g + 2k + e] is row warp*16 + lane/4 + 8k, column 8g + 2(lane%4) + e.
// p[2g + k] packs that pair as f16x2, which is the wgmma A fragment for PV (k-step kk = p[4kk..4kk+3]).
// Each row keeps a reference nb = -m * sl (log2 units, set from the row's first visible keys, has = 1 after).
// P = 2^(s * sl + nb) is computed first; only when a row's tile max exceeds the reference by more than 8, or
// on forced tiles (the first, and masked ones), the warp takes the slow path that moves the reference to the
// row max and rescales O and l. P therefore stays at most 256 in f16.
template <bool EXP = true>
__device__ __forceinline__ void softmax_f16x2(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
                                              float sl, bool force, bool mask, int tbase, int lim0, int lim1, int lane) {
  if (mask) {
    const int c0 = tbase + 2 * (lane & 3);
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        int tk = c0 + 8 * g + e;
        if (tk > lim0) s[4 * g + e] = -CUDART_INF_F;
        if (tk > lim1) s[4 * g + 2 + e] = -CUDART_INF_F;
      }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
    float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
    float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
    float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
    mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
  }
  uint32_t hs[2];
  exp_pack<EXP>(s, p, hs);
  if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
    float alpha[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -CUDART_INF_F;
      const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
      alpha[k] = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
      l[k] *= alpha[k];
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d;
        o[4 * g + 2 * k] *= alpha[k]; o[4 * g + 2 * k + 1] *= alpha[k];
      }
    }
    exp_pack<EXP>(s, p, hs);
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float2 f = sum_f16x2(hs[k]);
    l[k] += f.x + f.y;
  }
}

// v_lo is the descriptor low word of a 128B-swizzled f16 tile [64 keys][64 d], used as wgmma B MN-major (trans-b).
__device__ __forceinline__ void pv(float* o, const uint32_t* p, uint32_t v_lo) {
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
  wg_commit();
}

// Row r of the tile is block token r / 8 and query head h * 8 + r % 8; rowbase = (b * NSPLIT + s) * L * 16.
// Each partial is o = acc / l * v_scale and lse = m * sl + log2(l) = log2(l) - nb; a row with l = 0 gets
// o = 0 and lse = -inf.
__device__ __forceinline__ void write_partial(const float* o, const float* nb, const float* l, float vscale, float* OP,
                                              float* LSE, int64_t rowbase, int L, int h, int warp, int lane) {
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float lk = l[k];
    lk += __shfl_xor_sync(0xffffffff, lk, 1);
    lk += __shfl_xor_sync(0xffffffff, lk, 2);
    int j = 2 * warp + k;
    if (j >= L) continue;
    int64_t row = rowbase + j * 16 + h * 8 + (lane >> 2);
    float inv = lk > 0.f ? vscale / lk : 0.f;
    float* dst = OP + row * 64 + 2 * (lane & 3);
#pragma unroll
    for (int g = 0; g < 8; ++g)
      *reinterpret_cast<float2*>(dst + 8 * g) = make_float2(o[4 * g + 2 * k] * inv, o[4 * g + 2 * k + 1] * inv);
    if ((lane & 3) == 0) LSE[row] = lk > 0.f ? log2f(lk) - nb[k] : -CUDART_INF_F;
  }
}
"""


# Swap-AB decode block (L = 1), pasteable after TILE_ENGINE. Keys run along the wgmma's M = 64, the 8 query rows of
# one KV head along N = 8, so no MMA work is padding. Signatures:
#   void qk_swapab(float s[4], uint32_t k_lo, uint32_t q_lo)     S^T[64 keys, 8 rows] (async); k_lo is the K stage at
#                  byte h * 64, q_lo the 8-row Q tile at byte h * 64 (both K-major, 128B swizzle)
#   template <bool EXP> bool softmax_swapab(const float s[4], float p[4], float nb[2], float l[2], float o[4], float sl,
#                  bool force, int lim, int tbase, uint32_t pt, float* red, int h, int warp, int lane)
#                  P = 2^(s * sl + nb) in f32, P^T stored, fenced and published to the warpgroup; returns the vote
#   void store_pt(uint32_t pt, const float p[4], int warp, int lane)  P^T as f16 [8 rows][64 keys], K-major 128B swizzle
#   void pv_swapab(float o[4], uint32_t v_lo, uint32_t pt_lo)    O^T[64 d, 8 rows] += V^T P^T (async)
#   void write_partial_swapab(const float o[4], const float nb[2], const float l[2], float vscale, float* OP, float* LSE,
#                  int64_t rowbase, float* red, int h, int warp, int lane)
# Accumulators: s[2k + e] and o[2k + e] are M index warp*16 + lane/4 + 8k (key or d) and query row 2(lane%4) + e.
TC_DECODE_BLOCK = r"""
__device__ __forceinline__ void wgmma_e4m3_n8(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(acc));
}
// A (V^T) is MN-major: imm-trans-a 1, which f16 allows and e4m3 does not.
__device__ __forceinline__ void wgmma_f16_n8_ss(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(1));
}
// Warpgroup OR-vote that is also a barrier for the warpgroup's 128 threads.
__device__ __forceinline__ bool bar_red_or(int id, bool v) {
  uint32_t r;
  asm volatile("{\n.reg .pred pi, po;\nsetp.ne.b32 pi, %1, 0;\nbarrier.cta.red.or.pred po, %2, 128, pi;\n"
               "selp.b32 %0, 1, 0, po;\n}\n" : "=r"(r) : "r"((int)v), "r"(id) : "memory");
  return r != 0;
}

__device__ __forceinline__ void qk_swapab(float* s, uint32_t k_lo, uint32_t q_lo) {
  wg_fence();
  wgmma_e4m3_n8(s, desc(k_lo), desc(q_lo), 0);
  wgmma_e4m3_n8(s, desc(k_lo + 2), desc(q_lo + 2), 1);
  wg_commit();
}

// Element (row c, key k) of P^T sits at c * 128 + (((k >> 3) ^ c) << 4) + (k & 7) * 2.
__device__ __forceinline__ void store_pt(uint32_t pt, const float* p, int warp, int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = warp * 16 + (lane >> 2) + 8 * (i >> 1), c = 2 * (lane & 3) + (i & 1);
    asm volatile("st.shared.b16 [%0], %1;" :: "r"(pt + c * 128 + (((k >> 3) ^ c) << 4) + (k & 7) * 2),
                 "h"(__half_as_ushort(__float2half_rn(p[i]))) : "memory");
  }
}

// P^T as E4M3 [8 rows][64 key slots], K-major 128B swizzle (bytes 0..63 of each row). Slot 16 q + 4 t + i of the
// e4m3 B operand holds physical key 16 q + 2 t + (i & 1) + 8 (i >> 1), the order vt_frag gives the A fragment.
__device__ __forceinline__ void store_pt8(uint32_t pt, const float* p, int warp, int lane) {
  const int g = lane >> 2, s = 16 * warp + 4 * (g >> 1) + (g & 1);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint32_t two = __nv_cvt_float2_to_fp8x2(make_float2(p[2 * k], p[2 * k + 1]), __NV_SATFINITE, __NV_E4M3);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int c = 2 * (lane & 3) + e, sl = s + 2 * k;
      asm volatile("st.shared.u8 [%0], %1;" :: "r"(pt + c * 128 + (((sl >> 4) ^ c) << 4) + (sl & 15)),
                   "r"((two >> (8 * e)) & 0xff) : "memory");
    }
  }
}

// Each query row keeps a reference nb (log2 units, identical in all 128 threads of the warpgroup). P is computed
// against it first; only when some P would exceed 2^8, or on forced tiles (the first), the warpgroup moves the
// reference to the row max (F8: to 2^PSHIFT below it, so E4M3 keeps small P) and rescales O and l. P stays at
// most 256 (E4M3 max 448).
constexpr float PSHIFT = 6.f;
template <bool EXP, bool F8 = false>
__device__ __forceinline__ bool softmax_swapab(const float* s, float* p, float* nb, float* l, float* o, float sl,
                                               bool force, int lim, int tbase, uint32_t pt, float* red, int h,
                                               int warp, int lane) {
  float x[4];
  bool big = force;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = fmaf(s[i], sl, nb[i & 1]);
    if (tbase + warp * 16 + (lane >> 2) + 8 * (i >> 1) > lim) x[i] = -CUDART_INF_F;
    big |= x[i] > 8.f;
    p[i] = EXP ? exp2f(x[i]) : x[i];
  }
  if (F8) store_pt8(pt, p, warp, lane); else store_pt(pt, p, warp, lane);
  fence_async();
  const bool slow = bar_red_or(1 + h, big);
  if (slow) {
    float mx[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      mx[e] = fmaxf(x[e], x[2 + e]);
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 4));
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 8));
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 16));
    }
    if (lane < 4) *reinterpret_cast<float2*>(red + warp * 8 + 2 * lane) = make_float2(mx[0], mx[1]);
    named_sync(1 + h, 128);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int c = 2 * (lane & 3) + e;
      float m = fmaxf(fmaxf(red[c], red[8 + c]), fmaxf(red[16 + c], red[24 + c]));
      const float sh = F8 ? PSHIFT : 0.f;
      const float d = force ? m - sh : (m > 8.f ? m - sh : 0.f);
      const float alpha = exp2f(-d);
      nb[e] -= d;
      l[e] *= alpha;
      o[e] *= alpha; o[2 + e] *= alpha;
      x[e] -= d; x[2 + e] -= d;
      p[e] = EXP ? exp2f(x[e]) : x[e];
      p[2 + e] = EXP ? exp2f(x[2 + e]) : x[2 + e];
    }
    if (F8) store_pt8(pt, p, warp, lane); else store_pt(pt, p, warp, lane);
    fence_async();
    named_sync(1 + h, 128);
  }
  l[0] += p[0] + p[2];
  l[1] += p[1] + p[3];
  return slow;
}

// v_lo: f16 V tile [64 keys][64 d] (128B swizzle) read as MN-major A, 16 keys = 2048 bytes per k-step;
// pt_lo: P^T [8 rows][64 keys] f16, K-major B, 32 bytes per k-step.
__device__ __forceinline__ void pv_swapab(float* o, uint32_t v_lo, uint32_t pt_lo) {
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wgmma_f16_n8_ss(o, desc(v_lo + kk * 128), desc(pt_lo + kk * 2));
  wg_commit();
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// A fragments of V^T (M = 64 d of head h, K = 64 keys as two k32 steps) straight from the raw V rows at vst
// (64 keys x 128 B, 128B swizzle). Warp w covers chunk w of the head: M slot 16 w + g is d = 16 w + 2 g and slot
// 16 w + g + 8 is d = 16 w + 2 g + 1. ldmatrix.trans on b16 pairs gives (key 2t, key 2t + 1) of d pair g; prmt splits
// the pairs into d rows, so k slots 4t..4t+3 of each 16-key group hold keys 2t, 2t + 1, 2t + 8, 2t + 9.
__device__ __forceinline__ void vt_frag(uint32_t* a, uint32_t vst, int h, int warp, int lane) {
  const int ri = lane & 7;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int key = 32 * kk + lane;
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vst + key * 128 + (((4 * h + warp) ^ ri) << 4)));
    a[4 * kk] = prmt(r0, r1, 0x6420);
    a[4 * kk + 1] = prmt(r0, r1, 0x7531);
    a[4 * kk + 2] = prmt(r2, r3, 0x6420);
    a[4 * kk + 3] = prmt(r2, r3, 0x7531);
  }
}
__device__ __forceinline__ void wgmma_e4m3_n8_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// O^T[64 d, 8 rows] += V^T P^T with P^T E4M3 (store_pt8) at pt_lo, 32 bytes per k-step.
__device__ __forceinline__ void pv_swapab8(float* o, const uint32_t* a, uint32_t pt_lo) {
  wg_fence();
  wgmma_e4m3_n8_rs(o, a, desc(pt_lo));
  wgmma_e4m3_n8_rs(o, a + 4, desc(pt_lo + 2));
  wg_commit();
}

// Output row (b, split, query head h * 8 + c) gets o = acc / l * v_scale and lse = log2(l) - nb.
// Every split of a decode step holds at least one key, so l > 0.
template <int HINT = 0>
__device__ __forceinline__ void write_partial_swapab(const float* o, const float* nb, const float* l, float vscale,
                                                     float* OP, float* LSE, int64_t rowbase, float* red, int h,
                                                     int warp, int lane, bool f8 = false, uint64_t pol = 0) {
  float ls[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    ls[e] = l[e];
    ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 4);
    ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 8);
    ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 16);
  }
  if (lane < 4) *reinterpret_cast<float2*>(red + warp * 8 + 2 * lane) = make_float2(ls[0], ls[1]);
  named_sync(1 + h, 128);
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int c = 2 * (lane & 3) + e;
    const float lt = red[c] + red[8 + c] + red[16 + c] + red[24 + c];
    const int64_t row = rowbase + h * 8 + c;
    const float inv = vscale / lt;
    if (f8) {
      st_f32x2<HINT>(OP + row * 64 + warp * 16 + 2 * (lane >> 2), o[e] * inv, o[2 + e] * inv, pol);
    } else {
      const int d = warp * 16 + (lane >> 2);
      OP[row * 64 + d] = o[e] * inv;
      OP[row * 64 + d + 8] = o[2 + e] * inv;
    }
    if (warp == 0 && lane < 4) st_f32<HINT>(LSE + row, log2f(lt) - nb[e], pol);
  }
}
"""

# L2 eviction-policy helpers for the split-K kernels (HINT 1: K/V gather evict_first, partial stores evict_last;
# HINT 2 adds evict_first on the page-table loads). HINT 0 compiles to the plain loads and stores.
HINT_ENGINE = r"""
__device__ __forceinline__ uint64_t policy_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t policy_last() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
template <int HINT>
__device__ __forceinline__ void st_f32(float* a, float x, uint64_t pol) {
  if (HINT) asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(a), "f"(x), "l"(pol) : "memory");
  else *a = x;
}
template <int HINT>
__device__ __forceinline__ void st_f32x2(float* a, float x, float y, uint64_t pol) {
  if (HINT) asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(a), "f"(x), "f"(y), "l"(pol) : "memory");
  else *reinterpret_cast<float2*>(a) = make_float2(x, y);
}
template <int HINT>
__device__ __forceinline__ void page_load_h(int* pages, const int* pt, int tbase, int end, int P, int lane, uint64_t pol) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int tk = tbase + lane + 32 * j;
    pages[j] = -1;
    if (tk < end) {
      if (HINT >= 2) asm("ld.global.nc.L2::cache_hint.s32 %0, [%1], %2;" : "=r"(pages[j]) : "l"(pt + tk / P), "l"(pol));
      else pages[j] = __ldg(pt + tk / P);
    }
  }
}
// tile_load with the K and V copies under L2 policy pol when HINT is set.
template <int PW, int HINT>
__device__ __forceinline__ void tile_load_h(uint8_t* st, const uint8_t* K, const uint8_t* V, const int* pages, int lane,
                                            int pw, int tbase, int P, uint64_t* full, uint64_t pol) {
  const int c = lane & 7;
  int rows[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) rows[j] = pages[j] >= 0 ? pages[j] * P + (tbase + lane + 32 * j) % P : -1;
#pragma unroll
  for (int jj = 0; jj < 16 / PW; ++jj) {
    const int j = jj * PW + pw;
    int r = (lane >> 3) + 4 * j;
    int row = __shfl_sync(0xffffffff, (j >> 3) ? rows[1] : rows[0], r & 31);
    bool ok = row >= 0;
    int64_t off = ok ? (int64_t)row * 128 + c * 16 : 0;
    uint32_t dst = smem_u32(st + r * 128 + ((c ^ (r & 7)) << 4));
    if (HINT) {
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(dst), "l"(K + off), "r"(ok ? 16 : 0), "l"(pol) : "memory");
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(dst + 8192), "l"(V + off), "r"(ok ? 16 : 0), "l"(pol) : "memory");
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(K + off), "r"(ok ? 16 : 0) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst + 8192), "l"(V + off), "r"(ok ? 16 : 0) : "memory");
    }
  }
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(full)) : "memory");
}
"""

# TC_VERIFY_TILE: the E4M3 verify tile shared by tcv_attn (VKERNEL) and full_cluster_kernel's TCL8 block: descriptor,
# permute and pack helpers, the m64n72 RS wgmma with the ones column, PV from a V^T address or desc_il low word, the
# exact-f32 softmax_fp8 (ex2.approx, E4M3 P, lazy rescale) and elect_one. TC_DECODE_BLOCK is its decode sibling.
TC_VERIFY_TILE = r"""// A rescale puts the row max at P = 2^RESC_TO; a tile rescales when its max passes 2^RESC_AT (E4M3 max 448).
constexpr float RESC_TO = 0.f, RESC_AT = 8.f;
// The piecewise-linear 2^x clamps keys under 2^-7 to zero, so its reference sits higher: the row max at 2^4,
#if NS_VT
// a rescale when a tile max passes 2^8.75 (byte 0x7E, the E4M3 max 448).
constexpr float LIN_TO_ = 4.0f, LIN_AT_ = 8.75f;
#else
// a rescale when a tile max passes 2^8.5.
constexpr float LIN_TO_ = 4.0f, LIN_AT_ = 8.5f;
#endif
// True when either f16 half of v is greater than the same half of t.
__device__ __forceinline__ bool hgt_any(uint32_t v, uint32_t t) {
  uint32_t r;
  asm("{\n.reg .pred a, b;\nsetp.gt.f16x2 a|b, %1, %2;\nor.pred a, a, b;\nselp.u32 %0, 1, 0, a;\n}" : "=r"(r) : "r"(v), "r"(t));
  return r != 0;
}
// Interleaved (no swizzle) K-major descriptor: LBO 128 B between core matrices along K, SBO 512 B along N.
__device__ __forceinline__ uint64_t desc_il(uint32_t addr) {
  return (uint64_t(32u) << 32) | ((addr & 0x3FFFF) >> 4) | (8u << 16);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3)
       | (__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3) << 16);
}

__device__ __forceinline__ void wgmma_e4m3_n72_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {OREGS}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
               : OCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void pv_fp8(float* o, const uint32_t* p, uint32_t vt) {
  wg_fence();
  wgmma_e4m3_n72_rs(o, p, desc_il(vt));
  wgmma_e4m3_n72_rs(o, p + 4, desc_il(vt + 256));
  wg_commit();
}

// pv_fp8 from the V^T tile's desc_il low word (shared addresses stay below 2^18, so the low word is additive).
__device__ __forceinline__ void pv_fp8_lo(float* o, const uint32_t* p, uint32_t v_lo) {
  wg_fence();
  wgmma_e4m3_n72_rs(o, p, (uint64_t(32u) << 32) | v_lo);
  wgmma_e4m3_n72_rs(o, p + 4, (uint64_t(32u) << 32) | (v_lo + 16));
  wg_commit();
}
__device__ __forceinline__ bool elect_one() {
  uint32_t e;
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(e));
  return e != 0;
}

// FP32 scores: QK accumulates in f32, and after the wait each score pair is rounded to the f16 tile the softmax reads,
// s16[2 g + k] = (s[4 g + 2 k], s[4 g + 2 k + 1]) of the f32 layout. An RMS-normalized E4M3 query against any E4M3 key
// row scores under 3.1e4 (Cauchy-Schwarz), inside the f16 range at k_scale 1.
__device__ __forceinline__ uint32_t sc_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void qk16(uint32_t* s, uint32_t q_lo, uint32_t k_lo) {
  float f[32];
  wg_fence();
  wgmma_e4m3(f, desc(q_lo), desc(k_lo), 0);
  wgmma_e4m3(f, desc(q_lo + 2), desc(k_lo + 2), 1);
  wg_commit();
  wg_wait<0>();
#pragma unroll
  for (int g = 0; g < 8; ++g)
#pragma unroll
    for (int k = 0; k < 2; ++k) s[2 * g + k] = sc_f16x2(f[4 * g + 2 * k], f[4 * g + 2 * k + 1]);
}
__device__ __forceinline__ uint32_t h2pack(float x) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hsub2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hex2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ float hmax_lohi(uint32_t v) {
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
  return fmaxf(f.x, f.y);
}
// Two f16 pairs (a: keys 2t, 2t + 1; b: keys 2t + 8, 2t + 9 of a 16-key group) to one E4M3 A-fragment word.
__device__ __forceinline__ uint32_t e4m3x4_h(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\nmov.b32 %0, {lo, hi};\n}" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// softmax_fp8 on the f16 tile: scale and reference in one HFMA2 (the scale comes before the subtraction, so a
// score never leaves the f16 range), the row max as HMNMX2, ex2.approx.f16x2, and P packed from the f16 pairs.
// The row reference nb is kept f16-exact, so the rescale factor 2^-de matches the shift later tiles see; the row
// sum stays in the FP32 ones column of the PV.
template <bool LIN = false>
__device__ __forceinline__ void softmax_f16(uint32_t* s, uint32_t* p, float* nb, float* has, float* o,
                                            uint32_t sl2, bool force, bool mask, int tbase, int hi, int lo0, int lo1, int lq,
                                            uint32_t* c2) {
  if (mask) {
    const int c0 = tbase + lq;
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int tk = c0 + 8 * g, lo = k ? lo1 : lo0;
        uint32_t v = s[2 * g + k];
        if (tk > hi || tk <= lo) v = (v & 0xFFFF0000u) | 0xFC00u;
        if (tk + 1 > hi || tk + 1 <= lo) v = (v & 0xFFFFu) | 0xFC000000u;
        s[2 * g + k] = v;
      }
  }
  if constexpr (LIN) {
  // E4M3 byte of the piecewise-linear 2^x of x = s sl + nb (exponent and three mantissa bits are 8 x + 56) as the low
  // byte of the f16 y = s 8 sl + 8 nb + 1592, whose ulp is 1 on [1024, 2048); keys under 2^-7 clamp to 1536 (code 0).
  // The bytes come first and the vote reads them: a y over 1662 would be 0x7F, so the reference moves. Here sl2 is
  // 8 sl and c2 carries 8 nb + 1592 of each row; nb is not kept in this form.
  const uint32_t a8 = sl2;
  uint32_t y[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) y[j] = hfma2(s[j], a8, c2[j & 1]);
  const uint32_t ya = hmax2(hmax2(hmax2(y[0], y[1]), hmax2(y[2], y[3])), hmax2(hmax2(y[4], y[5]), hmax2(y[6], y[7])));
  const uint32_t yb = hmax2(hmax2(hmax2(y[8], y[9]), hmax2(y[10], y[11])), hmax2(hmax2(y[12], y[13]), hmax2(y[14], y[15])));
  if (__any_sync(0xffffffff, force || hgt_any(hmax2(ya, yb), 0x667E667Eu))) {
    const float slf = __low2float(*reinterpret_cast<const __half2*>(&a8)) * 0.125f;
    float mx[2], nbk[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      nbk[k] = (__low2float(*reinterpret_cast<const __half2*>(&c2[k])) - 1592.f) * 0.125f;
      const uint32_t a = hmax2(hmax2(s[k], s[2 + k]), hmax2(s[4 + k], s[6 + k]));
      const uint32_t b = hmax2(hmax2(s[8 + k], s[10 + k]), hmax2(s[12 + k], s[14 + k]));
      mx[k] = fmaf(hmax_lohi(hmax2(a, b)), slf, nbk[k]);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -CUDART_INF_F;
      const float d = (has[k] != 0.f ? mx[k] > LIN_AT_ : vis) ? mx[k] - LIN_TO_ : 0.f;
      // nb moves only to values with 8 nb + 1592 exact in f16, so c2 carries the row reference exactly.
      c2[k] = h2pack(fmaf(8.f, nbk[k] - d, 1592.f));
      const float alpha = exp2f((__low2float(*reinterpret_cast<const __half2*>(&c2[k])) - 1592.f) * 0.125f - nbk[k]);
      if (vis) has[k] = 1.f;
#pragma unroll
      for (int g = 0; g < 9; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) y[j] = hfma2(s[j], a8, c2[j & 1]);
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) s[j] = hmax2(y[j], 0x66006600u);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const uint32_t* x = s + 8 * kk;
    p[4 * kk] = prmt(x[0], x[2], 0x6420);
    p[4 * kk + 1] = prmt(x[1], x[3], 0x6420);
    p[4 * kk + 2] = prmt(x[4], x[6], 0x6420);
    p[4 * kk + 3] = prmt(x[5], x[7], 0x6420);
  }
  } else {
  const uint32_t nb2[2] = {h2pack(nb[0]), h2pack(nb[1])};
#pragma unroll
  for (int j = 0; j < 16; ++j) s[j] = hfma2(s[j], sl2, nb2[j & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint32_t a = hmax2(hmax2(s[k], s[2 + k]), hmax2(s[4 + k], s[6 + k]));
    const uint32_t b = hmax2(hmax2(s[8 + k], s[10 + k]), hmax2(s[12 + k], s[14 + k]));
    mx[k] = hmax_lohi(hmax2(a, b));
  }
  if (__any_sync(0xffffffff, force || mx[0] > RESC_AT || mx[1] > RESC_AT)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -CUDART_INF_F;
      const float d = (has[k] != 0.f ? mx[k] > RESC_AT : vis) ? mx[k] - RESC_TO : 0.f;
      const float nbn = __half2float(__float2half_rn(nb[k] - d));
      const float de = nb[k] - nbn;
      const float alpha = exp2f(-de);
      if (vis) has[k] = 1.f;
      nb[k] = nbn;
      const uint32_t d2 = h2pack(de);
#pragma unroll
      for (int g = 0; g < 8; ++g) s[2 * g + k] = hsub2(s[2 * g + k], d2);
#pragma unroll
      for (int g = 0; g < 9; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) s[j] = hex2(s[j]);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const uint32_t* x = s + 8 * kk;
    p[4 * kk] = e4m3x4_h(x[0], x[2]);
    p[4 * kk + 1] = e4m3x4_h(x[1], x[3]);
    p[4 * kk + 2] = e4m3x4_h(x[4], x[6]);
    p[4 * kk + 3] = e4m3x4_h(x[5], x[7]);
  }
  }
}

// s is the m64n64 QK accumulator (s[4g + 2k + e]: row warp*16 + lane/4 + 8k, key 8g + 2(lane%4) + e). Keys
// tk > hi or tk <= lo[k] are masked. Each row keeps a reference nb = -m * sl (log2 units); P = 2^(s * sl + nb).
// The reference moves to the row max on forced tiles and whenever a row's tile max exceeds it by more than 8,
// so P stays at most 256 and the exponentials are taken once. P is packed to E4M3 in the A-fragment order; l is
// o[32 + 2k] and is rescaled with O.
__device__ __forceinline__ void softmax_fp8(float* s, uint32_t* p, float* nb, float* has, float* o,
                                            float sl, bool force, bool mask, int tbase, int hi, int lo0, int lo1, int lq) {
  if (mask) {
    const int c0 = tbase + lq;
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        int tk = c0 + 8 * g + e;
        if (tk > hi || tk <= lo0) s[4 * g + e] = -CUDART_INF_F;
        if (tk > hi || tk <= lo1) s[4 * g + 2 + e] = -CUDART_INF_F;
      }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
    float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
    float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
    float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
    mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
  }
  if (__any_sync(0xffffffff, force || mx[0] > RESC_AT || mx[1] > RESC_AT)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -CUDART_INF_F;
      const float d = (has[k] != 0.f ? mx[k] > RESC_AT : vis) ? mx[k] - RESC_TO : 0.f;
      const float alpha = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
#pragma unroll
      for (int g = 0; g < 8; ++g) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
#pragma unroll
      for (int g = 0; g < 9; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
    }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = exp2f(s[i]);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const float* x = s + 16 * kk;
    p[4 * kk] = e4m3x4(x[0], x[1], x[4], x[5]);
    p[4 * kk + 1] = e4m3x4(x[2], x[3], x[6], x[7]);
    p[4 * kk + 2] = e4m3x4(x[8], x[9], x[12], x[13]);
    p[4 * kk + 3] = e4m3x4(x[10], x[11], x[14], x[15]);
  }
}

"""

VKERNEL = r"""
// PDL launch flag, set once from the Python PDL constant.
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// Stage: K rows 8 KB (128B swizzle) | V rows 8 KB (128B swizzle) | V^T 2 x 4.5 KB (per KV head, 9 x 4 core
// matrices of 8 d-rows x 16 keys, keys in the wgmma A-fragment order). Rows 64..71 of each V^T hold E4M3 1.0, written
// once, so PV as m64n72 accumulates O in columns 0..63 and the row sum of the e4m3 P it used in columns 64..71.
constexpr int VT_BYTES = 4608;
constexpr int STAGE_BYTES = 16384 + 2 * VT_BYTES;
constexpr int MAXSEG = 64;

template <int STAGES>
constexpr int vsmem_bytes() { return STAGES * STAGE_BYTES + 8192 + 3 * STAGES * 8 + 7 * (MAXSEG + 1) * 4 + 16 + 1024; }

template <int THREADS, int MINB>
constexpr int max_regs() { return (65536 / (MINB * THREADS) / 8 * 8) > 248 ? 248 : (65536 / (MINB * THREADS) / 8 * 8); }

__device__ __forceinline__ int warp_incl_scan(int x, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int y = __shfl_up_sync(0xffffffff, x, o);
    if (lane >= o) x += y;
  }
  return x;
}

TC_VERIFY_TILE_BLOCK
__device__ __forceinline__ void wgmma_e4m3_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// Producer warp pw transposes KV head (pw & 1) of the raw V rows at vs (64 keys x 128 B, 128B swizzle) into the
// core-matrix tile at vt: row d holds keys in the order the e4m3 A fragment of P expects (logical slot 4t + i of each
// 16-key group is physical key 2t + (i & 1) + 8 (i >> 1)). ldmatrix.trans on b16 pairs gives (key, key + 1) per d
// pair; prmt splits the pairs into d rows.
// Own implementation: each producer transposes its gathered 32 rows for both KV heads.
__device__ __forceinline__ void v_transpose_owned(uint32_t vs, uint32_t vt, int pw, int lane, uint32_t ready0) {
 const int mi=lane>>3, ri=lane&7, t=lane&3, j=lane>>2;
 const uint32_t srcbase=vs+4096*pw+128*(8*(mi&1)+ri);
 const uint32_t dstbase=vt+256*pw+512*(j>>2)+32*(j&3)+4*t;
 {
 const uint32_t src=srcbase+(((0+(mi>>1))^ri)<<4);
 uint32_t r0[4],r1[4];
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
 asm volatile("st.shared.b32 [%0 + 0], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 16], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 1024], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 1040], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 128], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 144], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 1152], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 1168], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
 }
 {
 const uint32_t src=srcbase+(((2+(mi>>1))^ri)<<4);
 uint32_t r0[4],r1[4];
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
 asm volatile("st.shared.b32 [%0 + 2048], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 2064], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 3072], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 3088], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 2176], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 2192], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 3200], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 3216], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
 }
 fence_async();
 asm volatile("bar.arrive %0, 192;"::"r"(ready0):"memory");
 {
 const uint32_t src=srcbase+(((4+(mi>>1))^ri)<<4);
 uint32_t r0[4],r1[4];
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
 asm volatile("st.shared.b32 [%0 + 4608], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 4624], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 5632], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 5648], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 4736], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 4752], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 5760], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 5776], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
 }
 {
 const uint32_t src=srcbase+(((6+(mi>>1))^ri)<<4);
 uint32_t r0[4],r1[4];
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
 asm volatile("st.shared.b32 [%0 + 6656], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 6672], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 7680], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 7696], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 6784], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 6800], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 7808], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 7824], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
 }
}
// EARLY V^T (SW32 K-major): head H, key group kg = 2 kh + g, row d at H * VT_BYTES + 2304 kh + 32 d with the 16-byte
// chunk g ^ ((d >> 2) & 1). Producer warp pw writes k32 half kh = pw. Lane (j, t) reads with ldmatrix.trans the keys
// of slot half u (slots 8u..8u+7: keys 4u + {0,1,2,3,8,9,10,11} of each 16-key group) for d pair j of chunk 4H + t,
// u = U ^ (t & 1); PRMT gives the two 4-slot words of rows 2j and 2j + 1, stored 8 bytes at a time.
template <int H>
__device__ __forceinline__ void v_tw(uint32_t vs, uint32_t vt, int pw, int lane) {
  const int m = lane >> 3, tt = (lane >> 1) & 3, b = lane & 1, t = lane & 3, j = lane >> 2;
  uint32_t src[2], dst[2][2];
#pragma unroll
  for (int U = 0; U < 2; ++U) {
    const int kr = 4 * (U ^ (tt & 1)) + 2 * (m & 1) + 8 * (m >> 1) + b;
    src[U] = vs + 128 * (32 * pw + kr) + (((4 * H + tt) ^ (kr & 7)) << 4);
  }
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int d = 16 * t + 2 * j + (((t >> 1) & 1) ^ s);
    const uint32_t base = vt + H * VT_BYTES + 2304 * pw + 32 * d + (((j >> 1) & 1) << 4);
#pragma unroll
    for (int U = 0; U < 2; ++U) dst[s][U] = base + 8 * (U ^ (t & 1));
  }
  const uint32_t sel0 = (t & 2) ? 0x7531u : 0x6420u, sel1 = sel0 ^ 0x1111u;
  uint32_t r[2][2][4];
#pragma unroll
  for (int g = 0; g < 2; ++g)
#pragma unroll
    for (int U = 0; U < 2; ++U)
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(r[g][U][0]), "=r"(r[g][U][1]), "=r"(r[g][U][2]), "=r"(r[g][U][3]) : "r"(src[U] + 2048 * g));
#pragma unroll
  for (int g = 0; g < 2; ++g)
#pragma unroll
    for (int U = 0; U < 2; ++U)
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const uint32_t sel = s ? sel1 : sel0;
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(dst[s][U] ^ (16 * g)), "r"(prmt(r[g][U][0], r[g][U][2], sel)),
                     "r"(prmt(r[g][U][1], r[g][U][3], sel)) : "memory");
      }
}
// PV from the SW32 V^T low word: SBO 256 B, the second k32 half 2304 B on.
__device__ __forceinline__ void pv_sw32_lo(float* o, const uint32_t* p, uint32_t v_lo) {
  wg_fence();
  wgmma_e4m3_n72_rs(o, p, (uint64_t(16u | (3u << 30)) << 32) | v_lo);
  wgmma_e4m3_n72_rs(o, p + 4, (uint64_t(16u | (3u << 30)) << 32) | (v_lo + 144));
  wg_commit();
}
__device__ __forceinline__ void v_transpose_head0(uint32_t vs, uint32_t vt, int pw, int lane, uint32_t ready0) {
 const int mi=lane>>3, ri=lane&7, t=lane&3, j=lane>>2;
 const uint32_t srcbase=vs+4096*pw+128*(8*(mi&1)+ri);
 const uint32_t dstbase=vt+256*pw+512*(j>>2)+32*(j&3)+4*t;
 {
 const uint32_t src=srcbase+(((0+(mi>>1))^ri)<<4);
 uint32_t r0[4],r1[4];
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
 asm volatile("st.shared.b32 [%0 + 0], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 16], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 1024], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 1040], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 128], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 144], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 1152], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 1168], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
 }
 {
 const uint32_t src=srcbase+(((2+(mi>>1))^ri)<<4);
 uint32_t r0[4],r1[4];
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
 asm volatile("st.shared.b32 [%0 + 2048], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 2064], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 3072], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 3088], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 2176], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 2192], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 3200], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 3216], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
 }
 fence_async();
 asm volatile("bar.arrive %0, 192;"::"r"(ready0):"memory");
}
__device__ __forceinline__ void v_transpose_head1(uint32_t vs, uint32_t vt, int pw, int lane, uint32_t ready0) {
 const int mi=lane>>3, ri=lane&7, t=lane&3, j=lane>>2;
 const uint32_t srcbase=vs+4096*pw+128*(8*(mi&1)+ri);
 const uint32_t dstbase=vt+256*pw+512*(j>>2)+32*(j&3)+4*t;
 {
 const uint32_t src=srcbase+(((4+(mi>>1))^ri)<<4);
 uint32_t r0[4],r1[4];
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
 asm volatile("st.shared.b32 [%0 + 4608], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 4624], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 5632], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 5648], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 4736], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 4752], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 5760], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 5776], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
 }
 {
 const uint32_t src=srcbase+(((6+(mi>>1))^ri)<<4);
 uint32_t r0[4],r1[4];
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
 asm volatile("st.shared.b32 [%0 + 6656], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 6672], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 7680], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 7696], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 6784], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 6800], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
 asm volatile("st.shared.b32 [%0 + 7808], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
 asm volatile("st.shared.b32 [%0 + 7824], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
 }
}
__device__ __forceinline__ void v_transpose_ahead(uint32_t vs, uint32_t vt, int h, int lane) {
  const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
  const int key0=8*(mi&1)+ri;
  const uint32_t src0=vs+128*key0+(((4*h+(mi>>1))^ri)<<4);
  const uint32_t src2=vs+128*key0+(((4*h+2+(mi>>1))^ri)<<4);
  const uint32_t dstbase=vt+512*(j>>2)+32*(j&3)+4*t;
  {
    uint32_t r0[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src0));
    uint32_t r1[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src0));
    asm volatile("st.shared.b32 [%0 + 0], %1;" :: "r"(dstbase), "r"(prmt(r0[0], r0[1], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 16], %1;" :: "r"(dstbase), "r"(prmt(r0[0], r0[1], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 1024], %1;" :: "r"(dstbase), "r"(prmt(r0[2], r0[3], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 1040], %1;" :: "r"(dstbase), "r"(prmt(r0[2], r0[3], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 128], %1;" :: "r"(dstbase), "r"(prmt(r1[0], r1[1], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 144], %1;" :: "r"(dstbase), "r"(prmt(r1[0], r1[1], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 1152], %1;" :: "r"(dstbase), "r"(prmt(r1[2], r1[3], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 1168], %1;" :: "r"(dstbase), "r"(prmt(r1[2], r1[3], 0x7531)) : "memory");
  }
  {
    uint32_t r0[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 4096];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src0));
    uint32_t r1[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 6144];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src0));
    asm volatile("st.shared.b32 [%0 + 256], %1;" :: "r"(dstbase), "r"(prmt(r0[0], r0[1], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 272], %1;" :: "r"(dstbase), "r"(prmt(r0[0], r0[1], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 1280], %1;" :: "r"(dstbase), "r"(prmt(r0[2], r0[3], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 1296], %1;" :: "r"(dstbase), "r"(prmt(r0[2], r0[3], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 384], %1;" :: "r"(dstbase), "r"(prmt(r1[0], r1[1], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 400], %1;" :: "r"(dstbase), "r"(prmt(r1[0], r1[1], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 1408], %1;" :: "r"(dstbase), "r"(prmt(r1[2], r1[3], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 1424], %1;" :: "r"(dstbase), "r"(prmt(r1[2], r1[3], 0x7531)) : "memory");
  }
  {
    uint32_t r0[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src2));
    uint32_t r1[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src2));
    asm volatile("st.shared.b32 [%0 + 2048], %1;" :: "r"(dstbase), "r"(prmt(r0[0], r0[1], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 2064], %1;" :: "r"(dstbase), "r"(prmt(r0[0], r0[1], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 3072], %1;" :: "r"(dstbase), "r"(prmt(r0[2], r0[3], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 3088], %1;" :: "r"(dstbase), "r"(prmt(r0[2], r0[3], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 2176], %1;" :: "r"(dstbase), "r"(prmt(r1[0], r1[1], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 2192], %1;" :: "r"(dstbase), "r"(prmt(r1[0], r1[1], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 3200], %1;" :: "r"(dstbase), "r"(prmt(r1[2], r1[3], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 3216], %1;" :: "r"(dstbase), "r"(prmt(r1[2], r1[3], 0x7531)) : "memory");
  }
  {
    uint32_t r0[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 4096];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src2));
    uint32_t r1[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 6144];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src2));
    asm volatile("st.shared.b32 [%0 + 2304], %1;" :: "r"(dstbase), "r"(prmt(r0[0], r0[1], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 2320], %1;" :: "r"(dstbase), "r"(prmt(r0[0], r0[1], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 3328], %1;" :: "r"(dstbase), "r"(prmt(r0[2], r0[3], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 3344], %1;" :: "r"(dstbase), "r"(prmt(r0[2], r0[3], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 2432], %1;" :: "r"(dstbase), "r"(prmt(r1[0], r1[1], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 2448], %1;" :: "r"(dstbase), "r"(prmt(r1[0], r1[1], 0x7531)) : "memory");
    asm volatile("st.shared.b32 [%0 + 3456], %1;" :: "r"(dstbase), "r"(prmt(r1[2], r1[3], 0x6420)) : "memory");
    asm volatile("st.shared.b32 [%0 + 3472], %1;" :: "r"(dstbase), "r"(prmt(r1[2], r1[3], 0x7531)) : "memory");
  }
}

__device__ __forceinline__ void v_transpose(uint32_t vs, uint32_t vt, int h, int lane) {
  const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
#pragma unroll
  for (int c = 0; c < 4; c += 2)
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int key = 16 * g + 8 * (mi & 1) + ri, chunk = c + (mi >> 1);
      const uint32_t src = vs + key * 128 + (((4 * h + chunk) ^ (key & 7)) << 4);
      uint32_t r0, r1, r2, r3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                   : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src));
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const uint32_t a = cc ? r2 : r0, b = cc ? r3 : r1;
        const int d = 16 * (c + cc) + 2 * j;
        const uint32_t dst = vt + (((d >> 3) * 4 + g) << 7) + ((d & 7) << 4) + 4 * t;
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst), "r"(prmt(a, b, 0x6420)) : "memory");
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + 16), "r"(prmt(a, b, 0x7531)) : "memory");
      }
    }
}

// As write_partial, with l = o[32 + 2k] already summed over the row by the ones columns.
template <int HINT>
__device__ __forceinline__ void write_partial_ones(const float* o, const float* nb, float vscale, float* OP, float* LSE,
                                                   int64_t rowbase, int L, int h, int warp, int lane, uint64_t pol) {
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const float lk = o[32 + 2 * k];
    int j = 2 * warp + k;
    if (j >= L) continue;
    int64_t row = rowbase + j * 16 + h * 8 + (lane >> 2);
    float inv = lk > 0.f ? vscale / lk : 0.f;
    float* dst = OP + row * 64 + 2 * (lane & 3);
#pragma unroll
    for (int g = 0; g < 8; ++g)
      st_f32x2<HINT>(dst + 8 * g, o[4 * g + 2 * k] * inv, o[4 * g + 2 * k + 1] * inv, pol);
    if ((lane & 3) == 0) st_f32<HINT>(LSE + row, lk > 0.f ? log2f(lk) - nb[k] : -CUDART_INF_F, pol);
  }
}

// Producer gather of one 64-key tile into the stage whose K rows start at st. Lane copies 16-byte chunk c = lane >> 2
// of tile rows R = 32 pw + (lane & 3) + 4 jj (jj = 0..7) for K (at st) and V (at st + 8192). row is the cache row of
// key 32 pw + lane of the tile; lane (lane & 3) + 4 jj's row arrives by an immediate-lane shuffle with segment mask 3.
// R & 7 = (lane & 3) + 4 (jj & 1), so the 128B-swizzled destination is d0 + 512 jj with bit 6 flipped on odd jj,
// d0 = st + 4096 pw + 128 (lane & 3) + ((c ^ (lane & 3)) << 4). kl / vl are K / V + 16 c; rowb is the row size
// (128), a kernel argument so the row offset is one IMAD.WIDE, and pol the L2 policy word, also an argument so it
// stays in a uniform register.
// Own K-first producer publication: keep the same stage bytes and consumer accesses.
template<int HINT>
__device__ __forceinline__ void tile_gather_early(uint32_t d0,const uint8_t* kl,const uint8_t* vl,int row,uint32_t full,uint32_t vfull,uint64_t pol,uint32_t rowb){
  uint32_t rows[8];
#pragma unroll
  for(int j=0;j<8;++j)asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x31f, 0xffffffff;":"=r"(rows[j]):"r"(row),"r"(4*j));
#pragma unroll
  for(int kv=0;kv<2;++kv){
#pragma unroll
    for(int j=0;j<8;++j){
      const uint8_t* ptr;
      asm volatile("mad.wide.u32 %0, %1, %2, %3;":"=l"(ptr):"r"(rows[j]),"r"(rowb),"l"(kv?vl:kl));
      const uint32_t dst=((j&1)?d0^64u:d0)+512*j+8192*kv;
      if(HINT)asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"::"r"(dst),"l"(ptr),"l"(pol):"memory");
      else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(ptr):"memory");
    }
    if(kv==0)asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(full):"memory"); else asm volatile("cp.async.commit_group;":::"memory");
  }
}
template <int HINT>
__device__ __forceinline__ void tile_gather_ahead(uint32_t d0, const uint8_t* kl, const uint8_t* vl, int row, uint32_t full,
                                            uint64_t pol, uint32_t rowb) {
  // Prepare two row addresses before issuing their copies; preserve the parent's warp-wide LDGSTS.
#pragma unroll
  for (int group = 0; group < 4; ++group) {
    const uint8_t* kptr[2];
    const uint8_t* vptr[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t r;
      asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x31f, 0xffffffff;" : "=r"(r) : "r"(row), "r"(4 * (2 * group + j)));
      asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(kptr[j]) : "r"(r), "r"(rowb), "l"(kl));
      asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(vptr[j]) : "r"(r), "r"(rowb), "l"(vl));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int jj = 2 * group + j;
      const uint8_t* ks = kptr[j];
      const uint8_t* vs = vptr[j];
    const uint32_t dst = ((jj & 1) ? d0 ^ 64u : d0) + 512 * jj;
    if (HINT) {
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(ks), "l"(pol) : "memory");
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst + 8192), "l"(vs), "l"(pol) : "memory");
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(ks) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + 8192), "l"(vs) : "memory");
    }
  }
  }
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full) : "memory");
}
template <int HINT>
__device__ __forceinline__ void tile_gather(uint32_t d0, const uint8_t* kl, const uint8_t* vl, int row, uint32_t full,
                                            uint64_t pol, uint32_t rowb) {
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    uint32_t r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x31f, 0xffffffff;" : "=r"(r) : "r"(row), "r"(4 * jj));
    const uint8_t* ks;
    const uint8_t* vs;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ks) : "r"(r), "r"(rowb), "l"(kl));
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(vs) : "r"(r), "r"(rowb), "l"(vl));
    const uint32_t dst = ((jj & 1) ? d0 ^ 64u : d0) + 512 * jj;
    if (HINT) {
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(ks), "l"(pol) : "memory");
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst + 8192), "l"(vs), "l"(pol) : "memory");
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(ks) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + 8192), "l"(vs) : "memory");
    }
  }
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full) : "memory");
}
// Only bit 0 of parity is the phase parity (ptxas shifts it to bit 31; checked in the SASS).
__device__ __forceinline__ void mbar_wait_a(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive_a(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}

// Verify blocks (L = 8) over the cached keys only: on full layers every cached key of a request, on sliding layers
// (WIN) the last win - 1 cached keys, with each block token j seeing keys from seq + j - win + 1. On full layers,
// owning producer warps attend the 8 new keys. Each consumer warpgroup builds its E4M3 queries (RMSNorm of bf16 q heads, interleaved
// RoPE at seq + j on sliding layers; the 5.473 factor stays in qk_scale) straight from qkv. Stream-K: CTA g owns keys
// [g w, (g + 1) w) of the requests' concatenated ranges, w = 64-aligned ceil(total / G), and writes partial row
// g + b for each request segment b it touches. Partial rows are [8 tokens][16 heads] of (o, lse in log2 units).
__device__ __forceinline__ float2 e4m3_round2(float a, float b) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3), __NV_E4M3);
  return __half22float2(__half2(h));
}
__device__ __forceinline__ float ex2f(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Own implementation: reserve stage 3's raw K area for BF16 new-key inputs until its first gather.
// Q is 2048 B; each of eight source tokens contributes 512 B of contiguous K/V, for 6144 B total.
__device__ __forceinline__ void producer_stage_qkv(uint32_t scratch_s, const __nv_bfloat16* QKV, int bj, int pt = threadIdx.x - 256) {
  const uint8_t* qkv_bytes = reinterpret_cast<const uint8_t*>(QKV);
#pragma unroll
  for (int chunk = pt; chunk < 384; chunk += 64) {
    const int off = 16 * chunk;
    const uint8_t* src;
    if (off < 2048) src = qkv_bytes + (int64_t)bj * 4608 + off;
    else {
      const int kv = off - 2048;
      src = qkv_bytes + ((int64_t)(bj >> 3) * 8 + (kv >> 9)) * 4608 + 2048 + (kv & 511);
    }
    // Lossless 128-byte XOR swizzle separates the eight source-key rows across shared-memory banks.
    const int swizzle_row = off < 2048 ? ((off >> 7) & 7) : (((off - 2048) >> 9) & 7);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(scratch_s + (off ^ (swizzle_row << 4))), "l"(src) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ uint4 producer_shared4(uint32_t addr, int row) {
  uint4 u;
  // The scratch base is 1024-byte aligned, so the producer's 16-byte chunk XOR applies to the full address.
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "r"(addr ^ (row << 4)) : "memory");
  return u;
}
// Keep the complete compact new-key arm out of the hot producer loop. Each producer retains one KV head's
// losslessly packed E4M3 K/V while attending all four query-head pairs from the staged BF16 inputs.
// Own implementation: g111's register-fragment assembly with duplicate query rows, exact E4M3-to-FP16 operands,
// FP32 MMA scores and scalar FP32 probabilities/PV. Four lanes normalize each of the eight Q/K rows in parallel.
__device__ __forceinline__ void producer_staged_newkey_v(
    uint32_t scratch_s, uint8_t* __restrict__ K, uint8_t* __restrict__ V, float ks, float vscale, long long cl,
    float* __restrict__ OP, float* __restrict__ LSE, float qk_scale, float eps, int batch, int h, int bj) {
  constexpr int L = 8;
  const int lane = threadIdx.x & 31, G = gridDim.x;
  const int g = lane >> 2, t = lane & 3;
  const float sl = qk_scale * ks * 1.4426950408889634f;
  const int b = bj >> 3, j = bj & 7;
  // Read all raw K/V before either producer compacts K into the source region.
  const uint32_t kr = scratch_s + 2048 + g * 512 + h * 128 + t * 32;
  const uint32_t vr = kr + 256;
  uint4 uk[2], uv[2];
  float sk = 0.f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    uk[c] = producer_shared4(kr + 16 * c, g);
    uv[c] = producer_shared4(vr + 16 * c, g);
    const __nv_bfloat162* x = reinterpret_cast<const __nv_bfloat162*>(&uk[c]);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 k = __bfloat1622float2(x[e]);
      sk += k.x * k.x + k.y * k.y;
    }
  }
  sk += __shfl_xor_sync(0xffffffff, sk, 1);
  sk += __shfl_xor_sync(0xffffffff, sk, 2);
  const float ik = rsqrtf(sk / 64.f + eps), iv = 1.f / vscale;
  uint32_t k8[4], v8[4];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const __nv_bfloat162* hk = reinterpret_cast<const __nv_bfloat162*>(&uk[c]);
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv[c]);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float2 ka = __bfloat1622float2(hk[2 * e]), kb = __bfloat1622float2(hk[2 * e + 1]);
      const float2 va = __bfloat1622float2(hv[2 * e]), vb = __bfloat1622float2(hv[2 * e + 1]);
      k8[2 * c + e] = e4m3x4(ka.x * ik / ks, ka.y * ik / ks, kb.x * ik / ks, kb.y * ik / ks);
      v8[2 * c + e] = e4m3x4(va.x * iv, va.y * iv, vb.x * iv, vb.y * iv);
    }
  }
  named_sync(3, 64);
  if (g == j) {
    *reinterpret_cast<uint4*>(K + cl * 128 + h * 64 + t * 16) = make_uint4(k8[0], k8[1], k8[2], k8[3]);
    *reinterpret_cast<uint4*>(V + cl * 128 + h * 64 + t * 16) = make_uint4(v8[0], v8[1], v8[2], v8[3]);
  }
  const uint32_t pv_s = scratch_s + 6144 + h * 1024;
  const uint32_t vp = (pv_s + g * 128 + t * 16) ^ (g << 4);
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "r"(vp), "r"(v8[0]), "r"(v8[1]), "r"(v8[2]), "r"(v8[3]) : "memory");
  uint32_t kh16[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((uint16_t)(k8[e >> 1] >> (16 * (e & 1))), __NV_E4M3);
    kh16[e] = (uint32_t)kh.x | ((uint32_t)kh.y << 16);
  }
  const uint32_t kc_s = scratch_s + 2048 + h * 1024;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t addr = (kc_s + g * 128 + t * 32 + c * 16) ^ (g << 4);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(kh16[4*c]), "r"(kh16[4*c+1]), "r"(kh16[4*c+2]), "r"(kh16[4*c+3])
                 : "memory");
  }
  // Q's BF16 input and exact FP16 expansion occupy the same swizzled positions, overwritten after local loads.
  const uint32_t qc_s = scratch_s + h * 1024;
  const uint32_t qr = qc_s + g * 128 + t * 32;
  uint4 uq[2];
  float sq = 0.f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    uq[c] = producer_shared4(qr + 16 * c, g);
    const __nv_bfloat162* x = reinterpret_cast<const __nv_bfloat162*>(&uq[c]);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 q = __bfloat1622float2(x[e]);
      sq += q.x * q.x + q.y * q.y;
    }
  }
  sq += __shfl_xor_sync(0xffffffff, sq, 1);
  sq += __shfl_xor_sync(0xffffffff, sq, 2);
  const float iq = rsqrtf(sq / 64.f + eps);
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const __nv_bfloat162* x = reinterpret_cast<const __nv_bfloat162*>(&uq[c]);
    uint32_t qh16[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 q = __bfloat1622float2(x[e]);
      const __half2_raw qh = __nv_cvt_fp8x2_to_halfraw2(
          __nv_cvt_float2_to_fp8x2(make_float2(q.x * iq, q.y * iq), __NV_SATFINITE, __NV_E4M3), __NV_E4M3);
      qh16[e] = (uint32_t)qh.x | ((uint32_t)qh.y << 16);
    }
    const uint32_t addr = (qr + c * 16) ^ (g << 4);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(qh16[0]), "r"(qh16[1]), "r"(qh16[2]), "r"(qh16[3]) : "memory");
  }
  __syncwarp();
  // The own g111 QK fragments permute each 16-wide K slice as 4t+[0,1], then4t+[2,3].
  // Duplicate rows8..15 so A={qlo,qlo,qhi,qhi}; B={klo,khi}. Results0/1 are head g, keys2t/2t+1.
  float sc0 = 0.f, sc1 = 0.f, sc2 = 0.f, sc3 = 0.f;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const int off = g * 128 + kc * 32 + t * 8;
    const uint32_t qa = (qc_s + off) ^ (g << 4), ka = (kc_s + off) ^ (g << 4);
    uint32_t qlo, qhi, klo, khi;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(qlo), "=r"(qhi) : "r"(qa) : "memory");
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(klo), "=r"(khi) : "r"(ka) : "memory");
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
        : "+f"(sc0), "+f"(sc1), "+f"(sc2), "+f"(sc3) : "r"(qlo), "r"(qhi), "r"(klo), "r"(khi));
  }
  const float s0 = 2 * t <= j ? sc0 * sl : -CUDART_INF_F;
  const float s1 = 2 * t + 1 <= j ? sc1 * sl : -CUDART_INF_F;
  float mx = fmaxf(s0, s1);
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
  const float pr0 = ex2f(s0 - mx), pr1 = ex2f(s1 - mx);
  float den = pr0 + pr1;
  den += __shfl_xor_sync(0xffffffff, den, 1);
  den += __shfl_xor_sync(0xffffffff, den, 2);
#pragma unroll 1
  for (int hp = 0; hp < 4; ++hp) {
    const int hq = (lane >> 4) + 2 * hp;
    const float den_h = __shfl_sync(0xffffffff, den, 4 * hq);
    const float mx_h = __shfl_sync(0xffffffff, mx, 4 * hq);
    const float inv = vscale / den_h;
    const int dim = 4 * (lane & 15);
    float ox = 0.f, oy = 0.f, oz = 0.f, ow = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float pk = __shfl_sync(0xffffffff, (k & 1) ? pr1 : pr0, 4 * hq + (k >> 1));
      const uint32_t addr = (pv_s + k * 128 + dim) ^ (k << 4);
      uint32_t packed;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packed) : "r"(addr) : "memory");
      const __half2_raw va = __nv_cvt_fp8x2_to_halfraw2((uint16_t)packed, __NV_E4M3);
      const __half2_raw vb = __nv_cvt_fp8x2_to_halfraw2((uint16_t)(packed >> 16), __NV_E4M3);
      const float2 a = __half22float2(__half2(va)), b2 = __half22float2(__half2(vb));
      ox += pk * a.x; oy += pk * a.y; oz += pk * b2.x; ow += pk * b2.y;
    }
    const int64_t row = ((int64_t)(G + batch + b) * L + j) * 16 + h * 8 + hq;
    *reinterpret_cast<float4*>(OP + row * 64 + dim) = make_float4(ox * inv, oy * inv, oz * inv, ow * inv);
    if ((lane & 15) == 0) LSE[row] = mx_h + log2f(den_h);
  }
}
__device__ __forceinline__ void producer_staged_newkey(
    uint32_t scratch_s, uint8_t* __restrict__ K, uint8_t* __restrict__ V,
    const float* __restrict__ KS, const float* __restrict__ VS, float* __restrict__ OP,
    float* __restrict__ LSE, const long long* __restrict__ CL,
    float qk_scale, float eps, int batch, int h, int bj) {
  const float ks = KS[0], vscale = VS[0];
  const long long cl = __ldg(CL + bj);
  producer_staged_newkey_v(scratch_s, K, V, ks, vscale, cl, OP, LSE, qk_scale, eps, batch, h, bj);
}

template <int STAGES, int MINB, int PW, int LAG, bool P1, bool WIN, int HINT, bool EARLY=false, bool LIN=false>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((max_regs<256 + 32 * PW, MINB>())) tcv_attn(
    const __nv_bfloat16* __restrict__ QKV, uint8_t* __restrict__ K, uint8_t* __restrict__ V,
    const int* __restrict__ PT, const int* __restrict__ SEQ, const float* __restrict__ KS, const float* __restrict__ VS,
    const float* __restrict__ INV, float* __restrict__ OP, float* __restrict__ LSE,
    float qk_scale, float eps, int pt_stride, int batch, int page, int win, long long kpol, int rowb, const int* __restrict__ TBL,
    const long long* __restrict__ CL, int chg) {
  constexpr int L = 8;
  const int P = P1 ? 1 : page;
  // The scales load at entry, so no consumer waits on a cold scale read before its qkv reads.
  float ks_e, vs_e;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(ks_e) : "l"(KS));
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(vs_e) : "l"(VS));
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint8_t* ring = smem;
  uint8_t* qtile = smem + STAGES * STAGE_BYTES;
  uint64_t* full = reinterpret_cast<uint64_t*>(qtile + 8192);
  uint64_t* ready = full + STAGES;
  uint64_t* empty = ready + STAGES;
  int* seg_b = reinterpret_cast<int*>(empty + STAGES);
  int* seg_lo = seg_b + MAXSEG + 1;
  int* seg_hi = seg_lo + MAXSEG + 1;
  int* seg_t0 = seg_hi + MAXSEG + 1;
  int* seg_row = seg_t0 + MAXSEG + 1;
  int* seg_len = seg_row + MAXSEG + 1;
  int* seg_n = seg_len + MAXSEG + 1;
  uint64_t* vfull=reinterpret_cast<uint64_t*>(seg_n+2);
  uint64_t* jobdone = vfull + STAGES * PW;
  if (threadIdx.x >= 256) {
    if constexpr (EARLY && !WIN) if (blockIdx.x < batch * L) {
      // The owner's job reads token blockIdx's Q row and its request's eight K/V rows; warm them in L2 now so the
      // job's staging after griddepcontrol.wait is an L2 hit (a predecessor's later write still lands in L2).
      const int pt = threadIdx.x - 256;
      const uint8_t* qb = reinterpret_cast<const uint8_t*>(QKV);
      const uint8_t* a = pt < 16 ? qb + (int64_t)blockIdx.x * 4608 + 128 * pt
                                 : qb + ((int64_t)(blockIdx.x >> 3) * 8 + ((pt - 16) >> 2)) * 4608 + 2048 + 128 * ((pt - 16) & 3);
      if (pt < 48) asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    }
    // Blind L2 prefetch of a blockIdx slice of the page table before the segment scan, so the index loads of the
    // head tiles hit L2 instead of a cold DRAM read behind the seq_lens read.
    const int64_t n = (int64_t)batch * pt_stride, per = (n + gridDim.x - 1) / gridDim.x;
    const int64_t s0 = (int64_t)blockIdx.x * per, s1 = min(n, s0 + per);
    const uintptr_t a1 = reinterpret_cast<uintptr_t>(PT + s1);
    for (uintptr_t a = (reinterpret_cast<uintptr_t>(PT + s0) & ~uintptr_t(127)) + 128 * (threadIdx.x - 256); a < a1; a += 128 * 32 * PW)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
  }

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const int G = gridDim.x, g = blockIdx.x;
    const int l0 = lane < batch ? SEQ[lane] : 0, l1 = lane + 32 < batch ? SEQ[lane + 32] : 0;
    const int n0 = WIN ? min(l0, win - 1) : l0, n1 = WIN ? min(l1, win - 1) : l1;
    int i0 = warp_incl_scan(n0, lane);
    const int t0 = __shfl_sync(0xffffffff, i0, 31);
    int i1 = warp_incl_scan(n1, lane) + t0;
    // On large full-layer calls the split runs over a virtual key space in which every request is preceded by chg
    // empty keys, so a CTA whose range crosses a request boundary gathers fewer keys to pay for its consumers'
    // segment restart and the owner's new-key work; the merge mirrors the same arithmetic.
    const int raw_total = __shfl_sync(0xffffffff, i1, 31);
    const int padk = (!WIN && raw_total >= 16 * G * 64) ? chg : 0;
    const int total = raw_total + padk * batch;
    // The static split follows TBL, a prefix table of per-CTA key shares in 1/65536 (measured per CTA index: the
    // CTA dispatched first to an SM outruns the second while both run). Below two tiles per CTA it is uniform.
    const int T = (total + 63) >> 6;
    int lo, hi;
    if (T < 2 * G) {
      const int w = max(((total + G - 1) / G + 63) / 64 * 64, 64);
      lo = g * w; hi = min(lo + w, total);
    } else {
#if STK_TBL
      const int p0 = (131072 * g + G) / (2 * G), p1 = (131072 * (g + 1) + G) / (2 * G);
      lo = min((int)(((long long)T * p0) >> 16) << 6, total);
      hi = min((int)(((long long)T * p1) >> 16) << 6, total);
#else
      lo = min((int)(((long long)T * TBL[g]) >> 16) << 6, total);
      hi = min((int)(((long long)T * TBL[g + 1]) >> 16) << 6, total);
#endif
    }
    const int b0 = i0 - n0 + padk * lane, b1 = i1 - n1 + padk * (lane + 32);
    int s0 = max(lo, b0) - b0, e0 = min(hi, b0 + n0) - b0;
    int s1 = max(lo, b1) - b1, e1 = min(hi, b1 + n1) - b1;
    const bool v0 = e0 > s0, v1 = e1 > s1;
    const unsigned m0 = __ballot_sync(0xffffffff, v0), m1 = __ballot_sync(0xffffffff, v1);
    const unsigned lt = (1u << lane) - 1;
    int k0 = __popc(m0 & lt), k1 = __popc(m0) + __popc(m1 & lt);
    int c0 = v0 ? (e0 - s0 + 63) >> 6 : 0, c1 = v1 ? (e1 - s1 + 63) >> 6 : 0;
    int x0 = warp_incl_scan(c0, lane);
    const int tt0 = __shfl_sync(0xffffffff, x0, 31);
    int x1 = warp_incl_scan(c1, lane) + tt0;
    if (v0) { seg_b[k0] = lane; seg_lo[k0] = s0 + l0 - n0; seg_hi[k0] = e0 + l0 - n0; seg_t0[k0] = x0 - c0; seg_row[k0] = g + lane; seg_len[k0] = l0; }
    if (v1) { seg_b[k1] = lane + 32; seg_lo[k1] = s1 + l1 - n1; seg_hi[k1] = e1 + l1 - n1; seg_t0[k1] = x1 - c1; seg_row[k1] = g + lane + 32; seg_len[k1] = l1; }
    if (lane == 31) {
      const int ns = __popc(m0) + __popc(m1);
      seg_t0[ns] = x1;
      seg_n[0] = ns;
    }
    if (lane == 0)
      for (int i = 0; i < STAGES; ++i) { mbar_init(&full[i], 32 * PW); mbar_init(&ready[i], PW); mbar_init(&empty[i], 2);  }
    if (lane == 0) mbar_init(jobdone, 2);
  }
  __syncthreads();
  const int nseg = seg_n[0];
  if (nseg == 0) {
    if constexpr (!WIN) {
      static_assert(STAGES == 4, "new-key scratch reserves the fourth stage");
      if (threadIdx.x >= 256 && blockIdx.x < batch * L) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        const uint32_t scratch_s = smem_u32(ring) + 3 * STAGE_BYTES;
        for (int bj = blockIdx.x; bj < batch * L; bj += gridDim.x) {
          producer_stage_qkv(scratch_s, QKV, bj);
          asm volatile("cp.async.wait_group 0;" ::: "memory");
          named_sync(3, 64);
          producer_staged_newkey(scratch_s, K, V, KS, VS, OP, LSE, CL, qk_scale, eps, batch,
                                (threadIdx.x - 256) >> 5, bj);
          named_sync(3, 64);
        }
      }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int ntiles = seg_t0[nseg];

  if (threadIdx.x >= 256) {
    // Warps 8.. are the producers; warpgroups 0 and 1 are the consumers, one per KV head. The producers read
    // only cached rows, never this step's cache_loc rows, so they never wait on the prologue grid.
    static_assert(PW == 2, "the producer gather covers 32 rows per warp");
    const int lane = threadIdx.x & 31, pw = (threadIdx.x - 256) >> 5;
    const uint32_t ring_s = smem_u32(ring), bar_s = smem_u32(full);
    const uint32_t vb_s=smem_u32(vfull)+8*STAGES*pw;
    const int q = lane & 3, c = lane >> 2;
    const uint8_t* kl = K + 16 * c;
    const uint8_t* vl = V + 16 * c;
    const uint32_t d0 = ring_s + 4096 * pw + 128 * q + ((c ^ q) << 4);
    // fetch(f) is called for f = 0, 1, 2, ...: tile f starts at key tb of segment kc. Its keys past the segment's
    // last cached key hi repeat key hi, which the consumers mask.
    int kc = -1, nxt = 0, tb = 0, hi = 0;
    const int* ptb = PT;
    auto fetch = [&](int f, int& lo) {
      int pg = 0;
      lo = 0;
      if (f < ntiles) {
        tb += 64;
        if (f == nxt) {
          ++kc;
          nxt = seg_t0[kc + 1];
          tb = seg_lo[kc];
          hi = seg_hi[kc] - 1;
          ptb = PT + (int64_t)seg_b[kc] * pt_stride;
        }
        const int tk = min(tb + 32 * pw + lane, hi);
        pg = __ldg(ptb + tk / P);
        lo = tk % P;
      }
      return pg;
    };
    // Page-table entries are loaded two tiles ahead; the loop stays rolled so the producer code is fetched once.
    int la, lb, lc;
    int pa = fetch(0, la);
    int pb = fetch(1, lb);
    uint32_t ls = 0, lph = 0, ts = 0, tph = 0;
    const bool owns_newkey = !WIN && blockIdx.x < batch * L;
    const int initial_published = owns_newkey && !EARLY ? min(ntiles, 3) : 0;
    if constexpr (!WIN) {
      static_assert(STAGES == 4, "new-key scratch reserves the fourth stage");
      if (owns_newkey && !EARLY) {
        const uint32_t scratch_s = ring_s + 3 * STAGE_BYTES;
        // Issue three cached stages while the first token's BF16 Q/K/V lands in the reserved fourth stage.
#pragma unroll 1
        for (int i = 0; i < initial_published; ++i) {
          const int pc = fetch(i + 2, lc);
          mbar_wait_a(bar_s + 16 * STAGES + 8 * ls, lph ^ 1);
          if constexpr (EARLY) tile_gather_early<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, vb_s+8*ls, (uint64_t)kpol, rowb); else if constexpr(P1 && !WIN) tile_gather_ahead<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, (uint64_t)kpol, rowb); else tile_gather<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, (uint64_t)kpol, rowb);
          pa = pb; la = lb;
          pb = pc; lb = lc;
          if (++ls == STAGES) { ls = 0; lph ^= 1; }
          if (i == 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
            producer_stage_qkv(scratch_s, QKV, blockIdx.x);
          }
        }
        // Publish every issued stage before doing new-key arithmetic. Consumers keep their original mainloop.
#pragma unroll 1
        for (int i = 0; i < initial_published; ++i) {
          if constexpr(EARLY) {
            if(i==0) {
              if(initial_published==3) asm volatile("cp.async.wait_group 3;":::"memory");
              else if(initial_published==2) asm volatile("cp.async.wait_group 2;":::"memory");
              else asm volatile("cp.async.wait_group 1;":::"memory");
            } else if(i==1 && initial_published==3) asm volatile("cp.async.wait_group 1;":::"memory");
            else asm volatile("cp.async.wait_group 0;":::"memory");
          } else mbar_wait_a((EARLY ? vb_s : bar_s) + 8 * ts, tph);
          const uint32_t vs = ring_s + ts * STAGE_BYTES + 8192;
          if constexpr(EARLY) v_transpose_owned(vs, vs + 8192, pw, lane, 4+ts); else v_transpose(vs, vs + 8192 + pw * VT_BYTES, pw, lane);
          fence_async();
          if constexpr(EARLY)asm volatile("bar.arrive %0, 192;"::"r"(8+ts):"memory");
          else { __syncwarp(); if(lane==0)mbar_arrive_a(bar_s+8*STAGES+8*ts); }
          if (++ts == STAGES) { ts = 0; tph ^= 1; }
        }
        for (int bj = blockIdx.x; bj < batch * L; bj += gridDim.x) {
          if (bj != blockIdx.x) producer_stage_qkv(scratch_s, QKV, bj);
          asm volatile("cp.async.wait_group 0;" ::: "memory");
          named_sync(3, 64);
          producer_staged_newkey(scratch_s, K, V, KS, VS, OP, LSE, CL, qk_scale, eps, batch, pw, bj);
          named_sync(3, 64);
        }
      }
    }
    // The steady loop is the parent's gather/transpose loop. Its first transposes were eagerly published above.
    const int transpose_begin = LAG + initial_published;
#pragma unroll 1
    for (int i = initial_published; i < ntiles + LAG; ++i) {
      if constexpr(EARLY) if(i>=transpose_begin) {
        // Stage 3's V^T area is the owners' new-key scratch until the consumers' prologue job is done.
        if (owns_newkey && i == transpose_begin + 3) mbar_wait_a(smem_u32(jobdone), 0);
        // Groups committed so far end at tile min(i - 1, ntiles - 1); tile i - LAG must have landed.
        const int pend = min(LAG - 1, ntiles - 1 - i + LAG);
        if (pend >= 2) asm volatile("cp.async.wait_group 2;":::"memory");
        else if (pend == 1) asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        const uint32_t vs=ring_s+ts*STAGE_BYTES+8192;
        v_tw<0>(vs, vs + 8192, pw, lane);
        fence_async();
        asm volatile("bar.arrive %0, 192;"::"r"(4+ts):"memory");
      }
      if (i < ntiles) {
        const int pc = fetch(i + 2, lc);
        mbar_wait_a(bar_s + 16 * STAGES + 8 * ls, lph ^ 1);
        if constexpr (EARLY) tile_gather_early<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, vb_s+8*ls, (uint64_t)kpol, rowb); else if constexpr(P1 && !WIN) tile_gather_ahead<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, (uint64_t)kpol, rowb); else tile_gather<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, (uint64_t)kpol, rowb);
        pa = pb; la = lb;
        pb = pc; lb = lc;
        if (++ls == STAGES) { ls = 0; lph ^= 1; }
        // These branches keep ptxas from copying the page entry just loaded between this tile's K and V copies, where
        // every V copy would wait on that load (9 percent of verify full).
        if (i == 0) asm volatile("" ::: "memory");
        if (i == ntiles - 1) asm volatile("" ::: "memory");
      }
      if (i >= transpose_begin) {
        // Producer warp pw transposes KV head pw of tile i - LAG once it has landed.
        if constexpr(!EARLY)mbar_wait_a(bar_s + 8 * ts, tph);
        const uint32_t vs = ring_s + ts * STAGE_BYTES + 8192;
        if constexpr(EARLY) v_tw<1>(vs, vs + 8192, pw, lane); else v_transpose(vs, vs + 8192 + pw * VT_BYTES, pw, lane);
        fence_async();
        if constexpr(EARLY)asm volatile("bar.arrive %0, 192;"::"r"(8+ts):"memory");
        else { __syncwarp(); if(lane==0)mbar_arrive_a(bar_s+8*STAGES+8*ts); }
        if (++ts == STAGES) { ts = 0; tph ^= 1; }
      }
    }
    // Own schedule: the cached stream runs without a new-key interruption. The next ring slot has the oldest
    // lifetime; wait for its consumer release before reusing its raw K area as lossless BF16 scratch.
  } else {
    // h and warp come from lane-0 shuffles so ptxas treats them as warp-uniform and keeps the descriptors and
    // barrier addresses built from them in uniform registers.
    const int h = __shfl_sync(0xffffffff, threadIdx.x >> 7, 0), t = threadIdx.x & 127;
    const int warp = __shfl_sync(0xffffffff, t >> 5, 0), lane = t & 31, lq = 2 * (lane & 3);
    const float vscale = vs_e;
    const uint32_t ring_s = smem_u32(ring), bar_s = smem_u32(full);
    const uint32_t q_lo = desc_lo(smem_u32(qtile) + h * 64), k_lo = desc_lo(ring_s + h * 64);
    const uint32_t v_lo = (((ring_s + 16384 + h * VT_BYTES) & 0x3FFFF) >> 4) | ((EARLY ? 1u : 8u) << 16);
#pragma unroll 1
    for (int x = 0; x < STAGES; ++x)
      if (!(EARLY && !WIN && x == 3 && h == 0 && blockIdx.x < batch * L)) asm volatile("st.shared.b32 [%0], %1;" :: "r"(ring_s + x * STAGE_BYTES + 16384 + h * VT_BYTES + (EARLY ? 2048 + 4 * t + (t >= 64 ? 2048 : 0) : 4096 + 4 * t)),
                   "r"(0x38383838u) : "memory");
    float o[36], nb[2], has[2];
    uint32_t s16[16], p[8], c2[2];
    int i = 0;
    // PDL: producers read only cached rows; consumers wait for the previous kernel before reading qkv, and the
    // merge grid, which reads qkv before its own wait, may launch only from here on.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if constexpr(EARLY && !WIN) if (warp == 0 && blockIdx.x < batch * L) {
      // The owner's new-key job on warp 0 of both consumer warpgroups (64 threads, named barrier 3), while the first
      // tiles are in flight; the producers reach this scratch only at the transposes of tile 3.
      const uint32_t scratch_s = ring_s + 3 * STAGE_BYTES + 16384;
      // cache_loc is read after griddepcontrol.wait, like qkv, and before the staging, so its trip overlaps it.
      long long cl;
      asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(cl) : "l"(CL + blockIdx.x));
      producer_stage_qkv(scratch_s, QKV, blockIdx.x, h * 32 + lane);
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      named_sync(3, 64);
      producer_staged_newkey_v(scratch_s, K, V, ks_e, vs_e, cl, OP, LSE, qk_scale, eps, batch, h, blockIdx.x);
      named_sync(3, 64);
      // The job overwrote head 0's ones column of stage 3 (the 64 x 8-byte block after its 4096-byte V^T); restore it.
      asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(ring_s + 3 * STAGE_BYTES + 16384 + 2048 + 2304 * (2 * h + (lane >> 4)) + 16 * (lane & 15)), "r"(0x38383838u) : "memory");
      fence_async();
      if (lane == 0) mbar_arrive_a(smem_u32(jobdone));
    }
    const uint32_t sl2 = h2pack((LIN ? 8.f : 1.f) * qk_scale * ks_e * 1.4426950408889634f);
    const int nsu = __shfl_sync(0xffffffff, nseg, 0);
    for (int k = 0; k < nsu; ++k) {
      const int b = seg_b[k], lo = __shfl_sync(0xffffffff, seg_lo[k], 0), hi = __shfl_sync(0xffffffff, seg_hi[k], 0);
      const int n = __shfl_sync(0xffffffff, seg_len[k], 0);
      // In an owner CTA's first segment warp 0 is in the new-key job, so warp 1 also builds warp 0's rows.
      const bool qo = EARLY && !WIN && k == 0 && blockIdx.x < batch * L;
      for (int u = qo && warp == 0; u < 1 + (qo && warp == 1); ++u) {
        // Thread t normalizes half (t & 1) of row r = t >> 1: block token r >> 3, query head 8 h + (r & 7).
        const int tq = t - 32 * u, r = tq >> 1, half = tq & 1;
        const uint4* src = reinterpret_cast<const uint4*>(QKV + ((int64_t)b * L + (r >> 3)) * 2304 + (h * 8 + (r & 7)) * 64 + half * 32);
        float f[32];
        float ss = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 u = src[c];
          const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float2 x = __bfloat1622float2(hv[e]);
            f[8 * c + 2 * e] = x.x;
            f[8 * c + 2 * e + 1] = x.y;
            ss += x.x * x.x + x.y * x.y;
          }
        }
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        const float inv = rsqrtf(ss / 64.f + eps);
#pragma unroll
        for (int e = 0; e < 32; ++e) f[e] *= inv;
        if (WIN) {
          const float pos = (float)(n + (r >> 3));
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction
            // keeps the fast sin/cos accurate at positions near 1e5 radians.
            const float ang = pos * __ldg(INV + half * 16 + j);
            const float kk = rintf(ang * 0.15915494309189535f);
            const float red = fmaf(kk, 1.7484555314695172e-7f, fmaf(-kk, 6.2831854820251465f, ang));
            const float sn = __sinf(red), cs = __cosf(red);
            const float ev = f[2 * j], od = f[2 * j + 1];
            f[2 * j] = ev * cs - od * sn;
            f[2 * j + 1] = ev * sn + od * cs;
          }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          uint32_t w[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float* x = f + 16 * c + 4 * e;
            w[e] = e4m3x4(x[0], x[1], x[2], x[3]);
          }
          const int ci = 2 * half + c;
          *reinterpret_cast<uint4*>(qtile + r * 128 + (((4 * h + ci) ^ (r & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
        }
      }
      fence_async();
      named_sync(1 + h, 128);
#pragma unroll
      for (int e = 0; e < 16; ++e) s16[e] = 0u;
#pragma unroll
      for (int e = 0; e < 36; ++e) o[e] = 0.f;
      nb[0] = nb[1] = has[0] = has[1] = 0.f;
      c2[0] = c2[1] = 0x66386638u;
      // Block token j = 2 warp + k sees cached keys tk with tk >= n + j - win + 1: lower limit lo_k = n - win + j.
      const int lo0 = WIN ? n - win + 2 * warp : -1, lo1 = WIN ? n - win + 2 * warp + 1 : -1;
      // Tiles i0 .. iend - 1 of this segment; tile i starts at key lo + 64 (i - i0), uses stage i % STAGES with
      // phase (i / STAGES) & 1, and is masked from mlim on (partial last tile) and through wlim (window start).
      const uint32_t uq = __shfl_sync(0xffffffff, q_lo, 0), uk = __shfl_sync(0xffffffff, k_lo, 0);
      const uint32_t uv = __shfl_sync(0xffffffff, v_lo, 0), ub = __shfl_sync(0xffffffff, bar_s, 0);
      const int i0 = __shfl_sync(0xffffffff, i, 0), iend = __shfl_sync(0xffffffff, seg_t0[k + 1], 0);
      const int mlim = __shfl_sync(0xffffffff, (hi - lo) & 63 ? iend - 1 : iend, 0);
      const int wd = n - win + 7 - lo, wlim = wd < 0 ? i0 - 1 : i0 + wd / 64;
      // The stage walks by a rotating uniform offset and parity instead of a division per tile, and the empty
      // arrive is one predicated instruction on the warpgroup's first lane.
      uint32_t stage = __shfl_sync(0xffffffff, (uint32_t)i0 % STAGES, 0);
      uint32_t phase = __shfl_sync(0xffffffff, ((uint32_t)i0 / STAGES) & 1u, 0);
      uint32_t so = stage * (STAGE_BYTES >> 4);
      const bool arr = t == 0;
      for (i = i0; i < iend; ++i) {
        const uint32_t bar = ub + 8 * stage;
        mbar_wait_a(bar, phase);
        qk16(s16, uq, uk + so);
        wg_wait<0>();
        const bool mask = i >= mlim || (WIN && i <= wlim);
        softmax_f16<LIN>(s16, p, nb, has, o, sl2, i == i0 || mask, mask, lo + 64 * (i - i0), hi - 1, lo0, lo1, lq, c2);
        if constexpr(EARLY)asm volatile("bar.sync %0, 192;"::"r"(4+4*h+stage):"memory"); else mbar_wait_a(bar + 8 * STAGES, phase);
        if constexpr(EARLY) pv_sw32_lo(o, p, uv + so); else pv_fp8_lo(o, p, uv + so);
        wg_wait<0>();
        if (arr) mbar_arrive_a(bar + 16 * STAGES);
        so += STAGE_BYTES >> 4;
        if (++stage == STAGES) { stage = 0; so = 0; phase ^= 1u; }
      }
      if constexpr (LIN)
        for (int k = 0; k < 2; ++k) nb[k] = (__low2float(*reinterpret_cast<const __half2*>(&c2[k])) - 1592.f) * 0.125f;
      write_partial_ones<HINT>(o, nb, vscale, OP, LSE, (int64_t)seg_row[k] * L * 16, L, h, warp, lane, policy_last());
      // The next segment overwrites this warpgroup's Q half only after all its warps are done with it.
      named_sync(1 + h, 128);
    }
    // Keeping h live to the consumer's end holds its neighbours out of spill slots in the tile loop.
    asm volatile("" :: "r"(h));
  }
}

template <int STAGES, int MINB, int PW, int LAG, bool P1, bool WIN, int HINT>
void vlaunch(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor seq, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor inv, torch::Tensor op, torch::Tensor lse, double qk_scale, double eps,
             int64_t gx, int64_t page, int64_t win, int64_t pol, torch::Tensor tbl, torch::Tensor cl, int64_t chg) {
  constexpr int SMEM = vsmem_bytes<STAGES>();
  // Every page-1 full launch takes the linear E4M3 byte (LIN); EARLY (batch 8 and above) adds its V^T layout.
  auto kern = tcv_attn<STAGES, MINB, PW, LAG, P1, WIN, HINT, false, P1 && !WIN>;
  if constexpr(P1 && !WIN) if(seq.size(0)>=8)kern=tcv_attn<STAGES,MINB,PW,LAG,P1,WIN,HINT,true,true>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)gx);
  cfg.blockDim = dim3(256 + 32 * PW);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = g_pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern,
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()), k.data_ptr<uint8_t>(), v.data_ptr<uint8_t>(),
      pt.data_ptr<int>(), seq.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), inv.data_ptr<float>(),
      op.data_ptr<float>(), lse.data_ptr<float>(), (float)qk_scale,
      (float)eps, (int)pt.stride(0), (int)seq.size(0), (int)page, (int)win, (long long)pol, 128, tbl.data_ptr<int>(),
      reinterpret_cast<const long long*>(cl.data_ptr<int64_t>()), (int)chg);
}

#define VARGS qkv, k, v, pt, seq, ks, vs, inv, op, lse, qk_scale, eps, gx, page, win, pol, tbl, cl, chg
template <int STAGES, int MINB, int PW, int LAG, int HINT>
void vdispatch(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor seq, torch::Tensor ks,
               torch::Tensor vs, torch::Tensor inv, torch::Tensor op, torch::Tensor lse, double qk_scale, double eps,
               int64_t gx, int64_t page, int64_t win, int64_t pol, torch::Tensor tbl, torch::Tensor cl, int64_t chg) {
  if (win && page == 1) vlaunch<STAGES, MINB, PW, LAG, true, true, HINT>(VARGS);
  else if (win) vlaunch<STAGES, MINB, PW, LAG, false, true, HINT>(VARGS);
  else if (page == 1) vlaunch<STAGES, MINB, PW, LAG, true, false, HINT>(VARGS);
  else vlaunch<STAGES, MINB, PW, LAG, false, false, HINT>(VARGS);
}

__global__ void l2_policy_probe(long long* out) { *out = (long long)policy_first(); }
int64_t tcv_l2_policy() {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  long long* d = nullptr;
  long long h = 0;
  cudaMalloc(&d, sizeof(long long));
  l2_policy_probe<<<1, 1, 0, stream>>>(d);
  cudaMemcpyAsync(&h, d, sizeof(long long), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  cudaFree(d);
  return h;
}

template <int STAGES, int MINB, int PW, int LAG>
int64_t vresidency() {
  constexpr int SMEM = vsmem_bytes<STAGES>();
  auto kern = tcv_attn<STAGES, MINB, PW, LAG, true, false, 0>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  int n = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, 256 + 32 * PW, SMEM);
  return n;
}
""".replace("TC_VERIFY_TILE_BLOCK", TC_VERIFY_TILE)


# Hopper tensor-core verify path (hq 16, hkv 2, d 64, L 8, batch <= 64, any page size, routed here on full layers)
# in two launches: tcv_attn streams cached keys and uses producer warps for new-key attention/cache stores,
# then _vmerge combines FP32 partials with the gated norm; programmatic dependent launch is optional.
VVARIANT = (4, 2, 2, 3)  # STAGES, CTAs per SM, producer warps, transpose lag
VHINTS = (1,)  # L2 policy arms compiled into the extension (2 measured no better than 1)
VHINT = 1

# Verify full batches merged by vmerge_fixed: (query heads per CTA, dynamic shared bytes requested only to cap
# merge CTAs per SM at two). Batch 32 stays on _vmerge, which the CUDA merge only tied there.
VMC = {16: (8, 102400)}
VMERGE_CUDA = r"""
// Verify merge in dmerge_fixed's form: one CTA per (block token, HB query heads), one warp per head, the two half-warps
// folding alternate partial rows (lane & 15 holds four dims) and meeting through one xor-16 exchange. Before the PDL
// wait it reads only the gate and seq_lens and recomputes tcv_attn's split (STK_TBL formula) in registers.
__device__ __forceinline__ int vmc_scan(int x, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(0xffffffff, x, off);
    if (lane >= off) x += y;
  }
  return x;
}

// tcv_attn's STK_TBL bound of CTA i, ((T * round(65536 i / G)) >> 16) << 6.
__device__ __forceinline__ int vmc_lo(int i, int T, int G) {
  return (int)(((long long)T * ((131072 * i + G) / (2 * G))) >> 16) << 6;
}

// The last CTA whose bound is at most x: a float estimate, then exact steps. GC is G when it is known at compile
// time (the H200's 264-CTA grid), so the division becomes a multiply.
template <int GC>
__device__ __forceinline__ int vmc_cta(int x, int T, int Gr) {
  const int G = GC ? GC : Gr;
  int g = min(G - 1, max(0, __float2int_rz((float)x * ((float)G / (64.f * (float)T)))));
  while (g + 1 < G && vmc_lo(g + 1, T, G) <= x) ++g;
  while (g > 0 && vmc_lo(g, T, G) > x) --g;
  return g;
}

template <int SC, int HB, int GC>
__global__ __launch_bounds__(32 * HB) void vmerge_fixed(
    const float* __restrict__ OP, const float* __restrict__ LSE, const int* __restrict__ SEQ,
    const __nv_bfloat16* __restrict__ QKV, __nv_bfloat16* __restrict__ OUT, float eps, int G, int batch, int chg) {
  constexpr int NP = SC / 2;
  const int bj = blockIdx.x, b = bj >> 3, j = bj & 7;
  const int lane = threadIdx.x & 31, h = blockIdx.y * HB + (threadIdx.x >> 5);
  const int grp = lane >> 4, dim = (lane & 15) * 4;
  const uint2 graw = *reinterpret_cast<const uint2*>(QKV + (int64_t)bj * 2304 + 1280 + h * 64 + dim);
  const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
  const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
  constexpr float lg2e = 1.4426950408889634f;
  float4 gw = make_float4(1.f / (1.f + exp2f(-g01.x * lg2e)), 1.f / (1.f + exp2f(-g01.y * lg2e)),
                          1.f / (1.f + exp2f(-g23.x * lg2e)), 1.f / (1.f + exp2f(-g23.y * lg2e)));
  const int n0 = lane < batch ? SEQ[lane] : 0, n1 = lane + 32 < batch ? SEQ[lane + 32] : 0;
  const int i0 = vmc_scan(n0, lane);
  const int i1 = vmc_scan(n1, lane) + __shfl_sync(0xffffffff, i0, 31);
  const int raw_total = __shfl_sync(0xffffffff, i1, 31);
  const int padk = raw_total >= 16 * G * 64 ? chg : 0;
  const int total = raw_total + padk * batch;
  const int ib0 = __shfl_sync(0xffffffff, i0, b & 31), ib1 = __shfl_sync(0xffffffff, i1, b & 31);
  const int nb0 = __shfl_sync(0xffffffff, n0, b & 31), nb1 = __shfl_sync(0xffffffff, n1, b & 31);
  const int cb = b < 32 ? nb0 : nb1;
  const int excl = (b < 32 ? ib0 : ib1) - cb + padk * b;
  const int last = excl + cb - 1;
  const int T = (total + 63) >> 6;
  int g0, g1;
  if (T < 2 * G) {
    const int w = max(((total + G - 1) / G + 63) / 64 * 64, 64);
    g0 = excl / w;
    g1 = last / w;
  } else {
    g0 = vmc_cta<GC>(excl, T, G);
    g1 = vmc_cta<GC>(last, T, G);
  }
  const int rr = g0 + b;
  const int cnt = cb > 0 ? g1 - g0 + 1 : 0;
  asm volatile("griddepcontrol.wait;" : "+f"(gw.x), "+f"(gw.y), "+f"(gw.z), "+f"(gw.w) : : "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // Rows 0 .. cnt - 1 are the cached-key partials of CTAs g0 .. g1; row cnt is the new-key record at G + batch + b.
  float m = -CUDART_INF_F, l = 0.f;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int start = 0; start <= cnt; start += SC) {
    float pl[NP];
    float4 po[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int r = start + grp + 2 * p;
      const int64_t id = ((int64_t)(r < cnt ? rr + r : G + batch + b) * 8 + j) * 16 + h;
      pl[p] = -CUDART_INF_F;
      po[p] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (r <= cnt) {
        pl[p] = __ldcs(LSE + id);
        po[p] = __ldcs(reinterpret_cast<const float4*>(OP + id * 64 + dim));
      }
    }
    float nm = m;
#pragma unroll
    for (int p = 0; p < NP; ++p) nm = fmaxf(nm, pl[p]);
    const float base = nm == -CUDART_INF_F ? 0.f : nm;
    const float a = exp2f(m - base);
    o = make_float4(o.x * a, o.y * a, o.z * a, o.w * a);
    l *= a;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const float w = exp2f(pl[p] - base);
      o.x = fmaf(w, po[p].x, o.x);
      o.y = fmaf(w, po[p].y, o.y);
      o.z = fmaf(w, po[p].z, o.z);
      o.w = fmaf(w, po[p].w, o.w);
      l += w;
    }
    m = nm;
  }
  const float om = __shfl_xor_sync(0xffffffff, m, 16), ol = __shfl_xor_sync(0xffffffff, l, 16);
  const float4 oo = make_float4(__shfl_xor_sync(0xffffffff, o.x, 16), __shfl_xor_sync(0xffffffff, o.y, 16),
                                __shfl_xor_sync(0xffffffff, o.z, 16), __shfl_xor_sync(0xffffffff, o.w, 16));
  const float nm = fmaxf(m, om);
  const float a = exp2f(m - nm), c = exp2f(om - nm);
  const float inv_l = 1.f / (l * a + ol * c);
  o = make_float4((o.x * a + oo.x * c) * inv_l, (o.y * a + oo.y * c) * inv_l,
                  (o.z * a + oo.z * c) * inv_l, (o.w * a + oo.w * c) * inv_l);
  float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
  const float inv = rsqrtf(ss * (1.f / 64.f) + eps);
  if (grp == 0) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(o.x * inv * gw.x, o.y * inv * gw.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(o.z * inv * gw.z, o.w * inv * gw.w);
    *reinterpret_cast<uint2*>(OUT + (int64_t)bj * 1024 + h * 64 + dim) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
  }
}

void vmerge_run(torch::Tensor op, torch::Tensor lse, torch::Tensor seq, torch::Tensor qkv, torch::Tensor out,
                double eps, int64_t G, int64_t chg, int64_t sc, int64_t hb, int64_t smem) {
  const int batch = (int)seq.size(0);
#define VMC_K(GC) (sc <= 12 ? (hb == 16 ? vmerge_fixed<12, 16, GC> : vmerge_fixed<12, 8, GC>) \
                          : (hb == 16 ? vmerge_fixed<20, 16, GC> : vmerge_fixed<20, 8, GC>))
  auto kern = G == 264 ? VMC_K(264) : VMC_K(0);
#undef VMC_K
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(batch * 8, 16 / hb);
  cfg.blockDim = dim3(32 * hb);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, op.data_ptr<float>(), lse.data_ptr<float>(), seq.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      (float)eps, (int)G, batch, (int)chg);
}
"""


def _v_module():
    regs = "{" + ", ".join(f"%{i}" for i in range(32)) + "}"
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(32))
    engine = TILE_ENGINE.replace("{QREGS}", regs).replace("QCONS", cons)
    oregs = "{" + ", ".join(f"%{i}" for i in range(36)) + "}"
    ocons = ", ".join(f'"+f"(d[{i}])' for i in range(36))
    kernel = VKERNEL.replace("{QREGS}", regs).replace("QCONS", cons).replace("{OREGS}", oregs).replace("OCONS", ocons)
    sig = ("(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor seq, "
           "torch::Tensor ks, torch::Tensor vs, torch::Tensor inv, torch::Tensor op, torch::Tensor lse, "
           "double qk_scale, double eps, int64_t gx, int64_t page, int64_t win, int64_t hint, int64_t pol, "
           "torch::Tensor tbl, torch::Tensor cl, int64_t chg)")
    args = ", ".join(map(str, VVARIANT))
    return _unit(
        name="o50f2_attention_tcv_chg",
        cpp_sources=f"void tcv_attn{sig};\nint64_t tcv_residency();\nint64_t tcv_l2_policy();\nvoid set_pdl(bool on);\n"
                    "void vmerge_run(torch::Tensor op, torch::Tensor lse, torch::Tensor seq, torch::Tensor qkv, torch::Tensor out, double eps, int64_t G, int64_t chg, int64_t sc, int64_t hb, int64_t smem);",
        cuda_sources=engine + HINT_ENGINE + kernel + f"void tcv_attn{sig} {{ "
                     + " else ".join(f"if (hint == {x}) vdispatch<{args}, {x}>(qkv, k, v, pt, seq, ks, vs, inv, op, lse, "
                                     "qk_scale, eps, gx, page, win, pol, tbl, cl, chg);" for x in VHINTS) + " }\n"
                     f"int64_t tcv_residency() {{ return vresidency<{args}>(); }}" + VMERGE_CUDA,
        functions=["tcv_attn", "tcv_residency", "tcv_l2_policy", "set_pdl", "vmerge_run"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    )


_V_G = {}
# Per-CTA key shares of the stream-K split, measured per CTA index (the CTA dispatched first to an SM outruns the
# second while both run); None is the uniform split. _v_table turns them into a prefix table in 1/65536.
# Separate H200 batch-16/32 tables, retuned after producer new-key MMA using per-replay SM end times.
V_CHG = 256  # virtual keys charged to each request start on large full calls
V_SHARES = None  # uniform stream-K split once the request-start charge carries the boundary cost
V_SHARES32 = None
_V_T = {}


def _v_table(device, g, batch=16):
    shares = V_SHARES if batch <= 24 else V_SHARES32
    key = (device, g, id(shares))
    if key not in _V_T:
        sh = torch.tensor(shares, dtype=torch.float64) if shares is not None and len(shares) == g else torch.ones(g, dtype=torch.float64)
        pre = torch.cat([torch.zeros(1, dtype=torch.float64), sh.cumsum(0) / sh.sum()])
        _V_T[key] = (pre * 65536).round().to(torch.int32).to(device)
    return _V_T[key]


def _v_grid(device):
    if device not in _V_G:
        _V_G[device] = torch.cuda.get_device_properties(device).multi_processor_count * _V.tcv_residency()
    return _V_G[device]


def _merge_heads(cnt):
    return 16 if cnt <= 16 else 4 if cnt <= 64 else 1


@triton.jit
def _vmerge(o_part, lse_part, seq_lens, qkv, cache_loc, k_cache, v_cache, k_scale_ptr, v_scale_ptr, cos_sin, out,
            sl0, eps, G, tbl, BATCH: tl.constexpr, BP: tl.constexpr, WIN: tl.constexpr, SC: tl.constexpr, H: tl.constexpr,
            HINT: tl.constexpr, CHG: tl.constexpr):
    # Program (block token bj = 8 b + j, head block hb of H query heads). The new keys were attended by tcv_attn,
    # which stored their partial at row G + BATCH + b; before the wait the program reads only the gate and the table.
    bj = tl.program_id(0)
    hb = tl.program_id(1)
    b = bj // 8
    j = bj % 8
    d = tl.arange(0, 64)
    hh = hb * H + tl.arange(0, H)
    row = qkv + bj.to(tl.int64) * 2304
    gate = tl.load(row + 1280 + hh[:, None] * 64 + d[None, :]).to(tl.float32)
    idx = tl.arange(0, BP)
    nn = tl.load(seq_lens + idx, mask=idx < BATCH, other=0)
    if WIN:
        nn = tl.minimum(nn, WIN - 1)
    raw_total = tl.sum(nn, 0)
    padk = tl.where((WIN == 0) & (raw_total >= 16 * G * 64), CHG, 0)
    total = raw_total + padk * BATCH
    excl = tl.sum(tl.where(idx < b, nn, 0), 0) + padk * b
    cb = tl.sum(tl.where(idx == b, nn, 0), 0)
    T = tl.cdiv(total, 64)
    w = tl.maximum(tl.cdiv(tl.cdiv(total, G), 64) * 64, 64)
    last = excl + cb - 1
    gi = tl.arange(0, 512)
    pre = tl.load(tbl + gi, mask=gi < G, other=0).to(tl.int64)
    bnd = ((T.to(tl.int64) * pre) >> 16) * 64
    bnd = tl.where(gi < G, bnd, 1 << 40)
    g0 = tl.where(T < 2 * G, excl // w, tl.sum((bnd <= excl).to(tl.int32), 0) - 1)
    g1 = tl.where(T < 2 * G, last // w, tl.sum((bnd <= last).to(tl.int32), 0) - 1)
    rr = g0 + b
    cnt = tl.where(cb > 0, g1 - g0 + 1, 0)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    # Technique: fixed-count upfront partial loads, lee101/openkernels docs/ideas.md (https://github.com/lee101/openkernels/blob/master/docs/ideas.md); own implementation.
    # Own implementation: reduce the new-key record alongside cached partials in the first packet.
    # Both records already contain FP32 normalized outputs and log2 LSE; precision is unchanged.
    sc = tl.arange(0, SC)
    valid = sc <= cnt
    source = tl.where(sc < cnt, rr + sc, G + BATCH + b)
    prow = (source * 8 + j)[:, None] * 16 + hh[None, :]
    # The partials are dead after this read.
    if HINT:
        lse = tl.load(lse_part + prow, mask=valid[:, None], other=float("-inf"), eviction_policy="evict_first")
        part = tl.load(o_part + prow.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=valid[:, None, None],
                       other=0.0, eviction_policy="evict_first")
    else:
        lse = tl.load(lse_part + prow, mask=valid[:, None], other=float("-inf"))
        part = tl.load(o_part + prow.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=valid[:, None, None],
                       other=0.0)
    mx = tl.max(lse, 0)
    wt = tl.math.exp2(lse - mx[None, :])
    o = tl.sum(wt[:, :, None] * part, 0)
    den = tl.sum(wt, 0)
    for c0 in range(SC, cnt + 1, SC):
        sc = c0 + tl.arange(0, SC)
        valid = sc <= cnt
        source = tl.where(sc < cnt, rr + sc, G + BATCH + b)
        prow = (source * 8 + j)[:, None] * 16 + hh[None, :]
        # The partials are dead after this read.
        if HINT:
            lse = tl.load(lse_part + prow, mask=valid[:, None], other=float("-inf"), eviction_policy="evict_first")
            part = tl.load(o_part + prow.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=valid[:, None, None],
                           other=0.0, eviction_policy="evict_first")
        else:
            lse = tl.load(lse_part + prow, mask=valid[:, None], other=float("-inf"))
            part = tl.load(o_part + prow.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=valid[:, None, None],
                           other=0.0)
        m_new = tl.maximum(mx, tl.max(lse, 0))
        alpha = tl.math.exp2(mx - m_new)
        wt = tl.math.exp2(lse - m_new[None, :])
        o = o * alpha[:, None] + tl.sum(wt[:, :, None] * part, 0)
        den = den * alpha + tl.sum(wt, 0)
        mx = m_new
    o = o / den[:, None]
    y = o * tl.math.rsqrt(tl.sum(o * o, 1) / 64 + eps)[:, None] * tl.sigmoid(gate)
    tl.store(out + bj.to(tl.int64) * 1024 + hh[:, None] * 64 + d[None, :], y.to(tl.bfloat16))


def _verify(data, cfg):
    batch, page, win = cfg["batch"], cfg["page_size"], cfg["window"]
    tokens = batch * 8
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    pt = data["page_table"]
    # Above one wave, two full waves, capped at _vmerge's 512-entry share table; every CTA under tokens stores its
    # new key, so the grid never falls below tokens.
    g = _v_grid(device) if tokens <= _v_grid(device) else max(tokens, min(2 * _v_grid(device), 512))
    tbl = _v_table(device, g, batch)
    rows = g + 2 * batch
    op = torch.empty((rows, 8, 16, 64), dtype=torch.float32, device=device)
    lse = torch.empty((rows, 8, 16), dtype=torch.float32, device=device)
    k_cache, v_cache = data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    theta = cfg["rope_theta"]
    inv = _inv_freq(theta, device) if win else data["k_scale"]
    _V.tcv_attn(qkv, k_cache, v_cache, pt, data["seq_lens"], data["k_scale"], data["v_scale"], inv, op, lse,
                qk_scale, RMS_EPS, g, page, win, VHINT, _V_POL, tbl, data["cache_loc"], V_CHG)
    out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=device)
    cnt = g // batch + 2
    hpb = _merge_heads(cnt)
    sc = min(512, triton.next_power_of_2(cnt))
    nw = max(2, min(8, sc * hpb // 32))
    if (page, win) == (1, 0) and cnt <= 16:
        # One-warp programs of 4 heads (168 registers, 12 per SM) pack the post-tcv merge into the SMs tcv frees
        # first; 16-head 8-warp programs left the pre-wait new-key work in the tail (6.2 against 3.6 us at batch 32).
        hpb, nw = (8, 4) if NUMSTACK["STK_VM"] else (4, 1)
    if (page, win) == (1, 0) and 16 < cnt <= 32:
        hpb, nw = 8, 4
    if (page, win) == (1, 0) and batch in VMC:
        hb, smem = VMC[batch]
        _V.vmerge_run(op, lse, data["seq_lens"], qkv, out, RMS_EPS, g, V_CHG, cnt, hb, smem)
        return out.view(batch, 8, 1024)
    cos_sin = _cos_sin(theta, 64, device) if win else data["k_scale"]
    _vmerge[(tokens, 16 // hpb)](op, lse, data["seq_lens"], qkv, data["cache_loc"], k_cache, v_cache, data["k_scale"],
                                 data["v_scale"], cos_sin, out, qk_scale * LOG2E, RMS_EPS, g, tbl,
                                 BATCH=batch, BP=triton.next_power_of_2(batch), WIN=win, SC=sc, H=hpb, HINT=VHINT > 0,
                                 CHG=V_CHG, num_warps=nw, launch_pdl=True)
    return out.view(batch, 8, 1024)


LOG2E = 1.4426950408889634
QKV_WIDTH = tl.constexpr(2304)
# (batch class, q_len class) -> (CHUNK cached keys per program, BN keys per tile, num_stages, num_warps,
# merge num_warps) for the fused sliding kernels; None keeps FA3, which measured faster on verify 32 (0.94).
SLIDE_CONFIGS = {
    (1, 1): (32, 32, 1, 8, 2),
    (16, 1): (128, 64, 1, 4, 1),
    (32, 1): (256, 64, 1, 4, 1),
    (1, 8): (32, 32, 1, 8, 2),
    (16, 8): (256, 64, 1, 8, 1),
    (32, 8): None,
}
SLIDE_PDL = True
SLIDE_F8 = True


@triton.jit
def _rope(x, xp, cos_sin, pos, dd, rr, ok):
    """Interleaved (GPT-J) RoPE of rows x scaled by rr; xp holds each element's pair partner."""
    cs = cos_sin + pos.to(tl.int64)[:, None] * 64 + (dd // 2)[None, :]
    cos = tl.load(cs, mask=ok, other=0.0)
    sin = tl.load(cs + 32, mask=ok, other=0.0)
    sign = tl.where(dd % 2 == 0, -1.0, 1.0)[None, :]
    return (x * cos + sign * xp * sin) * rr


@triton.jit
def _update(q, k, v, mask, m, l, acc, scale, F8: tl.constexpr):
    if F8:
        s = tl.dot(q, tl.trans(k)) * scale
    else:
        s = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16))) * scale
    s = tl.where(mask, s, float("-inf"))
    m_new = tl.maximum(m, tl.max(s, 1))
    alpha = tl.exp2(m - m_new)
    p = tl.exp2(s - m_new[:, None])
    l = l * alpha + tl.sum(p, 1)
    if F8:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), v)
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
    return m_new, l, acc


@triton.jit
def _queries(qkv, cos_sin, b, seq, eps, L: tl.constexpr, M: tl.constexpr, ROPE: tl.constexpr = True):
    # Block-diagonal queries: row r = token j * 16 + head; columns 64 * (head // 8) .. + 64 hold the head's
    # query, the rest zero, so one dot against whole 128-byte key rows serves both KV heads.
    r = tl.arange(0, M)
    j = r // 16
    head = r % 16
    row_ok = j < L
    c = tl.arange(0, 128)
    dd = c % 64
    blk = ((c // 64)[None, :] == (head // 8)[:, None]) & row_ok[:, None]
    src = qkv + (b * L + j).to(tl.int64)[:, None] * QKV_WIDTH + head[:, None] * 64
    x = tl.load(src + dd[None, :], mask=blk, other=0.0).to(tl.float32)
    rr = tl.rsqrt(tl.sum(x * x, 1) / 64 + eps)[:, None]
    if not ROPE:
        return (x * rr).to(tl.float8e4nv)
    xp = tl.load(src + (dd ^ 1)[None, :], mask=blk, other=0.0).to(tl.float32)
    # Positions are seq_lens + j, as the reference ropes them. Queries are rounded to FP8 E4M3 after
    # the norm and RoPE; the 5.473 factor lives in the softmax scale.
    return _rope(x, xp, cos_sin, seq + j, dd, rr, blk).to(tl.float8e4nv)


@triton.jit
def _write(m, l, acc, v_scale, o_part, lse_part, base, L: tl.constexpr, M: tl.constexpr):
    r = tl.arange(0, M)
    head = r % 16
    row_ok = r // 16 < L
    c = tl.arange(0, 128)
    blk = ((c // 64)[None, :] == (head // 8)[:, None]) & row_ok[:, None]
    live = l > 0
    lse = tl.where(live, m + tl.log2(tl.where(live, l, 1.0)), float("-inf"))
    o = acc * (v_scale / tl.where(live, l, 1.0))[:, None]
    idx = base + r
    tl.store(lse_part + idx, lse, mask=row_ok)
    tl.store(o_part + idx.to(tl.int64)[:, None] * 64 + (c % 64)[None, :], o, mask=blk)


@triton.jit
def _attend_write(qkv, cos_sin, b, seq, k, v, mask, eps, scale, v_scale, o_part, lse_part, base,
                  L: tl.constexpr, M: tl.constexpr, F8: tl.constexpr, ROPE: tl.constexpr = True):
    q = _queries(qkv, cos_sin, b, seq, eps, L, M, ROPE)
    m, l, acc = _update(q, k, v, mask, tl.full([M], -1e30, tl.float32), tl.zeros([M], tl.float32),
                        tl.zeros([M, 128], tl.float32), scale, F8)
    _write(m, l, acc, v_scale, o_part, lse_part, base, L, M)


@triton.jit
def _slide_attend(qkv, seq_lens, page_table, pt_stride, cos_sin, k_cache, v_cache, cache_loc,
                  k_scale_ptr, v_scale_ptr, o_part, lse_part, qk_scale, eps,
                  L: tl.constexpr, M: tl.constexpr, P: tl.constexpr, CHUNK: tl.constexpr,
                  NSPLIT: tl.constexpr, WINDOW: tl.constexpr, PDL: tl.constexpr, BN: tl.constexpr,
                  STAGES: tl.constexpr, F8: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    seq = tl.load(seq_lens + b)
    k_scale = tl.load(k_scale_ptr)
    v_scale = tl.load(v_scale_ptr)
    scale = qk_scale * k_scale
    base = (b * (NSPLIT + 1) + s) * L * 16
    c = tl.arange(0, 128)
    j = tl.arange(0, M) // 16
    if (s < NSPLIT) and (BN == CHUNK):
        # Cached keys of the union window [max(0, seq - WINDOW + 1), seq), CHUNK per program, as whole
        # 128-byte rows covering both KV heads; token j sees only t > seq + j - WINDOW.
        t = tl.maximum(seq - (WINDOW - 1), 0) + s * CHUNK + tl.arange(0, CHUNK)
        t_ok = t < seq
        page = tl.load(page_table + b * pt_stride + t // P, mask=t_ok, other=0)
        row = (page.to(tl.int64) * P + t % P) * 128
        k = tl.load(k_cache + row[:, None] + c[None, :], mask=t_ok[:, None], other=0.0)
        v = tl.load(v_cache + row[:, None] + c[None, :], mask=t_ok[:, None], other=0.0)
        mask = t_ok[None, :] & (t[None, :] > seq + j[:, None] - WINDOW)
        _attend_write(qkv, cos_sin, b, seq, k, v, mask, eps, scale, v_scale, o_part, lse_part, base, L, M, F8)
    elif s < NSPLIT:
        # Batched shapes: CHUNK keys in BN-key tiles, software-pipelined by hand: tile i + 1's rows are in
        # flight during tile i's math and tile i + 2's page indices one step earlier.
        t0 = tl.maximum(seq - (WINDOW - 1), 0) + s * CHUNK
        end = tl.minimum(seq, t0 + CHUNK)
        t = t0 + tl.arange(0, BN)
        page = tl.load(page_table + b * pt_stride + t // P, mask=t < end, other=0)
        row = (page.to(tl.int64) * P + t % P) * 128
        k = tl.load(k_cache + row[:, None] + c[None, :], mask=(t < end)[:, None], other=0.0)
        v = tl.load(v_cache + row[:, None] + c[None, :], mask=(t < end)[:, None], other=0.0)
        tn = t + BN
        page = tl.load(page_table + b * pt_stride + tn // P, mask=tn < end, other=0)
        q = _queries(qkv, cos_sin, b, seq, eps, L, M)
        m = tl.full([M], -1e30, tl.float32)
        l = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, 128], tl.float32)
        for it in tl.range(0, CHUNK // BN, num_stages=1):
            kc = k
            vc = v
            tc = t
            row = (page.to(tl.int64) * P + tn % P) * 128
            k = tl.load(k_cache + row[:, None] + c[None, :], mask=(tn < end)[:, None], other=0.0)
            v = tl.load(v_cache + row[:, None] + c[None, :], mask=(tn < end)[:, None], other=0.0)
            t = tn
            tn = tn + BN
            page = tl.load(page_table + b * pt_stride + tn // P, mask=tn < end, other=0)
            mask = (tc < end)[None, :] & (tc[None, :] > seq + j[:, None] - WINDOW)
            m, l, acc = _update(q, kc, vc, mask, m, l, acc, scale, F8)
        _write(m, l, acc, v_scale, o_part, lse_part, base, L, M)
    else:
        # The block's own keys: normalize, rope, quantize, store, and attend exactly what was stored.
        jn = tl.arange(0, 16)
        n_ok = jn < L
        ok2 = n_ok[:, None]
        nrow = qkv + (b * L + jn).to(tl.int64)[:, None] * QKV_WIDTH + 1024
        x = tl.load(nrow + c[None, :], mask=ok2, other=0.0).to(tl.float32)
        xp = tl.load(nrow + (c ^ 1)[None, :], mask=ok2, other=0.0).to(tl.float32)
        xv = tl.load(nrow + 128 + c[None, :], mask=ok2, other=0.0).to(tl.float32)
        loc = tl.load(cache_loc + b * L + jn, mask=n_ok, other=0).to(tl.int64) * 128
        sq = x * x
        first = (c < 64)[None, :]
        ss = tl.where(first, tl.sum(tl.where(first, sq, 0.0), 1)[:, None], tl.sum(tl.where(first, 0.0, sq), 1)[:, None])
        nk = (_rope(x, xp, cos_sin, seq + jn, c % 64, tl.rsqrt(ss / 64 + eps), ok2) / k_scale).to(tl.float8e4nv)
        nv = (xv / v_scale).to(tl.float8e4nv)
        dst = loc[:, None] + c[None, :]
        tl.store(k_cache + dst, nk, mask=ok2)
        tl.store(v_cache + dst, nv, mask=ok2)
        nmask = n_ok[None, :] & (jn[None, :] <= j[:, None])
        _attend_write(qkv, cos_sin, b, seq, nk, nv, nmask, eps, scale, v_scale, o_part, lse_part, base, L, M, False)


@triton.jit
def _slide_merge(o_part, lse_part, qkv, out, eps, L: tl.constexpr, NS1: tl.constexpr, NSP: tl.constexpr,
                 PDL: tl.constexpr):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    b = tok // L
    j = tok % L
    d = tl.arange(0, 64)
    gate = tl.load(qkv + tok.to(tl.int64) * QKV_WIDTH + 1280 + head * 64 + d).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    sp = tl.arange(0, NSP)
    ok = sp < NS1
    idx = ((b * NS1 + sp) * L + j) * 16 + head
    lse = tl.load(lse_part + idx, mask=ok, other=float("-inf"))
    o = tl.load(o_part + idx.to(tl.int64)[:, None] * 64 + d[None, :], mask=ok[:, None], other=0.0)
    w = tl.exp2(lse - tl.max(lse, 0))
    a = tl.sum(w[:, None] * o, 0) / tl.sum(w, 0)
    y = a * tl.rsqrt(tl.sum(a * a, 0) / 64 + eps) * tl.sigmoid(gate)
    tl.store(out + tok.to(tl.int64) * 1024 + head * 64 + d, y.to(tl.bfloat16))


def _slide_config(batch, length):
    return SLIDE_CONFIGS[(1 if batch < 8 else 16 if batch < 24 else 32, 1 if length == 1 else 8)]


def _slide(data, cfg):
    batch, length = cfg["batch"], cfg["q_len"]
    chunk, bn, stages, warps, merge_warps = _slide_config(batch, length)
    window = cfg["window"]
    nsplit = triton.cdiv(window - 1, chunk)
    qkv = data["qkv"]
    device = qkv.device
    o_part = torch.empty((batch, nsplit + 1, length, 16, 64), dtype=torch.float32, device=device)
    lse_part = torch.empty((batch, nsplit + 1, length, 16), dtype=torch.float32, device=device)
    page_table = data["page_table"]
    _slide_attend[(batch, nsplit + 1)](
        qkv, data["seq_lens"], page_table, page_table.stride(0), _cos_sin(cfg["rope_theta"], 64, device),
        data["k_cache"], data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], o_part, lse_part,
        cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS,
        L=length, M=16 * length, P=cfg["page_size"], CHUNK=chunk, NSPLIT=nsplit, WINDOW=window,
        PDL=SLIDE_PDL, BN=bn, STAGES=stages, F8=SLIDE_F8, num_warps=warps)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=device)
    _slide_merge[(batch * length, 16)](
        o_part, lse_part, qkv, out, RMS_EPS, L=length, NS1=nsplit + 1, NSP=triton.next_power_of_2(nsplit + 1),
        PDL=SLIDE_PDL, num_warps=merge_warps, launch_pdl=SLIDE_PDL)
    return out


# (CHUNK cached keys per program, BN keys per tile, num_warps, merge num_warps, num_stages, SC merge splits per
# unrolled block) for the fused full-layer decode kernels at batch < 8. Verify blocks stay on FA3: this route
# measured 54 us block-diagonal and 35 us with one query tile per KV head there, against FA3's 36.
FULL_SMALL_CONFIG = (256, 64, 4, 8, 3, 512)


@triton.jit
def _full_small_attend(qkv, seq_lens, page_table, pt_stride, k_cache, v_cache, cache_loc,
                       k_scale_ptr, v_scale_ptr, o_part, lse_part, qk_scale, eps,
                       L: tl.constexpr, M: tl.constexpr, P: tl.constexpr, CHUNK: tl.constexpr,
                       NSPLIT: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr, NPT: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1)
    tl.extra.cuda.gdc_launch_dependents()
    t0 = s * CHUNK
    # The first tile's page indices and rows are masked by the page table alone (unused entries are -1), so
    # their loads do not wait on the seq load; rows at or past seq are zeroed and masked once seq arrives.
    t = t0 + tl.arange(0, BN)
    c = tl.arange(0, 128)
    page = tl.load(page_table + b * pt_stride + t // P, mask=t < NPT * P, other=-1)
    row = (page.to(tl.int64) * P + t % P) * 128
    k = tl.load(k_cache + row[:, None] + c[None, :], mask=(page >= 0)[:, None], other=0.0)
    v = tl.load(v_cache + row[:, None] + c[None, :], mask=(page >= 0)[:, None], other=0.0)
    seq = tl.load(seq_lens + b)
    if (s < NSPLIT) and (t0 >= seq):
        return
    k_scale = tl.load(k_scale_ptr)
    v_scale = tl.load(v_scale_ptr)
    scale = qk_scale * k_scale
    base = (b * (NSPLIT + 1) + s) * L * 16
    j = tl.arange(0, M) // 16
    if s < NSPLIT:
        # Cached keys [t0, min(seq, t0 + CHUNK)), all visible to every block token, as whole 128-byte rows
        # covering both KV heads, in BN-key tiles.
        end = tl.minimum(seq, t0 + CHUNK)
        q = _queries(qkv, qkv, b, seq, eps, L, M, False)
        m = tl.full([M], -1e30, tl.float32)
        l = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, 128], tl.float32)
        v = tl.where((t < end)[:, None], v, tl.zeros_like(v))
        m, l, acc = _update(q, k, v, (t < end)[None, :], m, l, acc, scale, True)
        for blk in tl.range(t0 + BN, end, BN, num_stages=STAGES):
            t = blk + tl.arange(0, BN)
            page = tl.load(page_table + b * pt_stride + t // P, mask=t < end, other=0)
            row = (page.to(tl.int64) * P + t % P) * 128
            k = tl.load(k_cache + row[:, None] + c[None, :], mask=(t < end)[:, None], other=0.0)
            v = tl.load(v_cache + row[:, None] + c[None, :], mask=(t < end)[:, None], other=0.0)
            m, l, acc = _update(q, k, v, (t < end)[None, :], m, l, acc, scale, True)
        _write(m, l, acc, v_scale, o_part, lse_part, base, L, M)
    else:
        # The block's own keys: normalize, quantize, store, and attend exactly what was stored. No other
        # program reads these rows from the cache, so the store has no ordering hazard.
        jn = tl.arange(0, 16)
        n_ok = jn < L
        ok2 = n_ok[:, None]
        nrow = qkv + (b * L + jn).to(tl.int64)[:, None] * QKV_WIDTH + 1024
        x = tl.load(nrow + c[None, :], mask=ok2, other=0.0).to(tl.float32)
        xv = tl.load(nrow + 128 + c[None, :], mask=ok2, other=0.0).to(tl.float32)
        loc = tl.load(cache_loc + b * L + jn, mask=n_ok, other=0).to(tl.int64) * 128
        sq = x * x
        first = (c < 64)[None, :]
        ss = tl.where(first, tl.sum(tl.where(first, sq, 0.0), 1)[:, None], tl.sum(tl.where(first, 0.0, sq), 1)[:, None])
        nk = (x * tl.rsqrt(ss / 64 + eps) / k_scale).to(tl.float8e4nv)
        nv = (xv / v_scale).to(tl.float8e4nv)
        dst = loc[:, None] + c[None, :]
        tl.store(k_cache + dst, nk, mask=ok2)
        tl.store(v_cache + dst, nv, mask=ok2)
        nmask = n_ok[None, :] & (jn[None, :] <= j[:, None])
        _attend_write(qkv, qkv, b, seq, nk, nv, nmask, eps, scale, v_scale, o_part, lse_part, base, L, M, False,
                      False)


@triton.jit
def _full_small_merge(o_part, lse_part, seq_lens, qkv, out, eps, L: tl.constexpr, NSPLIT: tl.constexpr,
                      CHUNK: tl.constexpr, SB: tl.constexpr, SC: tl.constexpr):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    b = tok // L
    j = tok % L
    d = tl.arange(0, 64)
    gate = tl.load(qkv + tok.to(tl.int64) * QKV_WIDTH + 1280 + head * 64 + d).to(tl.float32)
    seq = tl.load(seq_lens + b)
    ns = tl.cdiv(seq, CHUNK)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    # Slots 0 .. ns - 1 hold the cached-key splits, slot NSPLIT the block's own keys.
    sp = tl.arange(0, SB)
    lse = tl.load(lse_part + ((b * (NSPLIT + 1) + sp) * L + j) * 16 + head, mask=sp < ns, other=float("-inf"))
    nrow = ((b * (NSPLIT + 1) + NSPLIT) * L + j).to(tl.int64) * 16 + head
    lse_n = tl.load(lse_part + nrow)
    mx = tl.maximum(tl.max(lse, 0), lse_n)
    wn = tl.exp2(lse_n - mx)
    den = tl.sum(tl.exp2(lse - mx), 0) + wn
    o = wn * tl.load(o_part + nrow * 64 + d)
    for c0 in tl.static_range(0, NSPLIT, SC):
        sc = c0 + tl.arange(0, SC)
        valid = sc < ns
        row = ((b * (NSPLIT + 1) + sc) * L + j).to(tl.int64) * 16 + head
        w = tl.exp2(tl.load(lse_part + row, mask=valid, other=float("-inf")) - mx)
        part = tl.load(o_part + row[:, None] * 64 + d[None, :], mask=valid[:, None], other=0.0)
        o += tl.sum(w[:, None] * part, 0)
    a = o / den
    y = a * tl.rsqrt(tl.sum(a * a, 0) / 64 + eps) * tl.sigmoid(gate)
    tl.store(out + tok.to(tl.int64) * 1024 + head * 64 + d, y.to(tl.bfloat16))


def _full_small(data, cfg):
    batch, length = cfg["batch"], cfg["q_len"]
    chunk, bn, warps, merge_warps, stages, sc = FULL_SMALL_CONFIG
    page_table = data["page_table"]
    nsplit = triton.cdiv(page_table.shape[1] * cfg["page_size"], chunk)
    qkv = data["qkv"]
    device = qkv.device
    o_part = torch.empty((batch, nsplit + 1, length, 16, 64), dtype=torch.float32, device=device)
    lse_part = torch.empty((batch, nsplit + 1, length, 16), dtype=torch.float32, device=device)
    _full_small_attend[(batch, nsplit + 1)](
        qkv, data["seq_lens"], page_table, page_table.stride(0), data["k_cache"], data["v_cache"],
        data["cache_loc"], data["k_scale"], data["v_scale"], o_part, lse_part,
        cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS,
        L=length, M=16 * length, P=cfg["page_size"], CHUNK=chunk, NSPLIT=nsplit, BN=bn,
        STAGES=stages, NPT=page_table.shape[1], num_warps=warps)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=device)
    _full_small_merge[(batch * length, 16)](
        o_part, lse_part, data["seq_lens"], qkv, out, RMS_EPS, L=length, NSPLIT=nsplit, CHUNK=chunk,
        SB=triton.next_power_of_2(nsplit + 1), SC=sc, num_warps=merge_warps, launch_pdl=True)
    return out



# One CUDA kernel per decode step on page-1 sliding layers with the 2,048 window: a request is a thread-block
# cluster of C CTAs, each streaming a slice of the window through a cp.async ring, merged through distributed
# shared memory.
CLUSTER_SRC = r"""
// PDL launch flag, set once from the Python PDL constant.
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
// Cluster scheduling policy preference (0 default, 1 spread, 2 load balancing), set from the Python routing table
// before each cluster launch.
static int g_cpol = 0;
void set_cpol(int64_t p) { g_cpol = (int)p; }
__host__ inline void add_cpol(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
    if (g_cpol == 0) return;
    attr[cfg.numAttrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attr[cfg.numAttrs].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)g_cpol;
    cfg.numAttrs += 1;
}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

// Own namespace: template statics are process-unique symbols, so a twin module loaded beside this one must not
// share them.
namespace g111 {

__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Two E4M3 bytes (low byte first) to f16x2 (low half first); exact.
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t pair) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xffffu), __NV_E4M3);
    return (uint32_t)h.x | ((uint32_t)h.y << 16);
}

__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
    return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

// 128-byte rows in shared memory, 16-byte chunks XOR-swizzled by row so ldmatrix and cp.async are conflict-free.
__device__ __forceinline__ int swz(int row, int byte) {
    return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15);
}

__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

__device__ __forceinline__ void push4(uint32_t raddr, float4 v, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 ::"r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

__device__ __forceinline__ void push2(uint32_t raddr, float a, float b, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                 ::"r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}

template <int L, int C>
struct Shape {
    static constexpr int W = 2048;
    static constexpr int ROWS = L * 16;                    // query rows: token * 16 + head
    static constexpr int PER = (W - 1 + L + C - 1) / C;    // most keys one rank attends
    static constexpr int NROW = (PER + 31) / 32 * 32;
    static constexpr int RPR = ROWS / C;                   // output rows each rank merges
    static constexpr int RECV = RPR * C;                   // (row, source rank) records each rank receives
    // Shared memory: K rows, V rows (fp8, swizzled), fp8 queries, received partials (o, then (m, l)), decode
    // slice maxima and sums, mbarrier.
    static constexpr int OFF_V = NROW * 128;
    static constexpr int OFF_Q = 2 * NROW * 128;
    static constexpr int OFF_RO = OFF_Q + ROWS * 64;
    static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
    static constexpr int OFF_MX = OFF_RML + RECV * 8;
    static constexpr int OFF_BAR = OFF_MX + 2 * 4 * 16 * 4;
    static constexpr int SMEM = OFF_BAR + 16;
};

template <int L, int C>
__global__ void __launch_bounds__(256, 1) slide_cluster_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = Shape<L, C>;
    constexpr int W = S::W, ROWS = S::ROWS, RPR = S::RPR;
    constexpr int NIT = (S::PER + 31) / 32;
    constexpr int JOBS = ROWS + 4 * L;
    constexpr int JIT = (JOBS + 31) / 32;
    constexpr int GIT = (RPR + 15) / 16;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ks = smem;
    uint8_t* Vs = smem + S::OFF_V;
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
    float* Sl = Mx + 64;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    const int b = blockIdx.x / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;

    // Prologue: the page-table chain starts first; every other load is independent of it.
    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - 1);
    const int per = (ncached + L + C - 1) / C;
    const int lo = min(rank * per, ncached);
    const int hi = last ? ncached : min((rank + 1) * per, ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? L : 0);
    const int* pt = page_table + (int64_t)b * pts + c0;
    int pg[NIT];
#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int row = (tid >> 3) + 32 * it;
        pg[it] = row < n_c ? __ldg(pt + row) : 0;
    }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int njobs = last ? JOBS : ROWS;
    uint4 raw[JIT];
    int64_t loc[JIT];
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        int tok, col;
        if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
        else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
        else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < njobs) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }
    uint2 graw[GIT];
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const int R = rank + C * slot;
        graw[it] = make_uint2(0, 0);
        if (slot < RPR)
            graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
    }

    // Each rank receives RECV (row, source) records of 64 floats plus (m, l) through st.async on its mbarrier.
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RECV * 264));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int row = (tid >> 3) + 32 * it;
        if (row < n_c) {
            const int64_t src = (int64_t)pg[it] * 128 + part * 16;
            const uint32_t off = row * 128 + ((part ^ (row & 7)) << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
        }
    }
    asm volatile("cp.async.commit_group;\n" ::);

    // Padding rows of the last key tile are zeroed so masked keys never multiply a NaN byte.
    for (int i = tid; i < (((n + 31) & ~31) - n) * 8; i += 256) {
        const int row = n + (i >> 3);
        *reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
    }

    // Per-head rmsnorm, interleaved RoPE at seq + token, E4M3 rounding: queries to Qs; on the last rank the new
    // keys and values to the cache and to this rank's key rows. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= ROWS + 2 * L;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job >= njobs) continue;
        int tok;
        if (job < ROWS) tok = job >> 4;
        else if (!is_v) tok = (job - ROWS) >> 1;
        else tok = (job - ROWS - 2 * L) >> 1;
        float mul = vinv;
        if (!is_v) {
            const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
            const float pos = (float)(seq + tok);
            const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction
                // keeps the fast sin/cos accurate at positions near 1e5 radians.
                const float ang = pos * iv[i];
                const float k = rintf(ang * 0.15915494309189535f);
                const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                const float s = __sinf(red), c = __cosf(red);
                const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                x[2 * i] = e * c - o * s;
                x[2 * i + 1] = e * s + o * c;
            }
            mul = job < ROWS ? 1.0f : kinv;
        }
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        if (job < ROWS) {
            *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
        } else {
            const int h = (job - ROWS) & 1;
            uint8_t* cache = is_v ? vc : kc;
            uint8_t* rows = is_v ? Vs : Ks;
            *reinterpret_cast<uint2*>(cache + loc[it] * 128 + h * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(rows + swz(n_c + tok, h * 64 + part * 8)) = q8;
        }
    }
    __syncthreads();

    // Warp roles. Decode: KV head h, key tiles s, s + 4, ... (four key slices per head, merged in shared memory).
    // Verify: KV head h, query m-tile mt (tokens 2mt and 2mt + 1, eight heads each) over every key tile.
    // Both products run as m16n8k16 f16 MMAs with exact E4M3 -> f16 operands and FP32 accumulation. QK's k
    // index is permuted so a k-step's B fragment is one ldmatrix register: virtual k 2t + e <-> dim 4t + e and
    // 2t + 8 + e <-> dim 4t + 2 + e within each 16-dim chunk. PV's V^T fragments come from ldmatrix.trans
    // on byte pairs, so n-tile (c, par) holds dims 16c + 2n + par.
    constexpr int SL = L == 1 ? 4 : 1;
    const int h = warp & 1;
    const int s = L == 1 ? warp >> 1 : 0;
    const int mt = L == 1 ? 0 : warp >> 1;
    const float scale = qk_scale * ksc;
    const int R0 = L == 1 ? h * 8 + g : (2 * mt) * 16 + h * 8 + g;
    const int R1 = R0 + 16;
    uint32_t qf[4][4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(Qs + (L == 1 ? R0 : R1) * 64);
#pragma unroll
        for (int kc = 0; kc < 4; kc++) {
            const uint32_t w0 = q0[kc * 4 + t], w1 = L == 1 ? 0u : q1[kc * 4 + t];
            qf[kc][0] = e4m3x2_to_h2(w0);
            qf[kc][1] = e4m3x2_to_h2(w1);
            qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
            qf[kc][3] = e4m3x2_to_h2(w1 >> 16);
        }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t koff = sbase + lr * 128 + (((h * 4 + li) ^ lr) << 4);
    const uint32_t voff = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + (li >> 1)) ^ lr) << 4);
    const uint32_t voff2 = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][2][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int par = 0; par < 2; par++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[c][par][e] = 0.f;
    // Keys at positions c0 + idx in steps of 32; a step needs masks only at the window's edges or the rank's end.
    // m is kept in scaled log2 units; the scale is folded into the exponent's FMA.
    const int jmax = L - 1;
    const int nstep = (n + 31) >> 5;
    auto step = [&](const int kr, auto masked) {
        uint32_t kq[4][4], vq[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) ldsm4(kq[nt], koff + (kr + nt * 8) * 128);
        ldsm4t(vq[0], voff + kr * 128);
        ldsm4t(vq[1], voff2 + kr * 128);
        ldsm4t(vq[2], voff + (kr + 16) * 128);
        ldsm4t(vq[3], voff2 + (kr + 16) * 128);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) sc[nt][e] = 0.f;
#pragma unroll
            for (int kc = 0; kc < 4; kc++)
                mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
        }
        constexpr int HALVES = L == 1 ? 1 : 2;
#pragma unroll
        for (int half = 0; half < HALVES; half++) {
            const int p = seq + (L == 1 ? 0 : 2 * mt + half);
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float v = sc[nt][half * 2 + e];
                    if constexpr (decltype(masked)::value) {
                        const int idx = kr + nt * 8 + 2 * t + e;
                        const int kpos = c0 + idx;
                        v = (idx < n && kpos <= p && kpos > p - W) ? v : -INFINITY;
                        sc[nt][half * 2 + e] = v;
                    }
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(m[half], mx * scale);
            const float alpha = exp2f(m[half] - mnew);
            m[half] = mnew;
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float pe = exp2f(fmaf(sc[nt][half * 2 + e], scale, -mnew));
                    sc[nt][half * 2 + e] = pe;
                    sum += pe;
                }
            l[half] = l[half] * alpha + sum;
#pragma unroll
            for (int c = 0; c < 4; c++)
#pragma unroll
                for (int par = 0; par < 2; par++) {
                    o[c][par][half * 2] *= alpha;
                    o[c][par][half * 2 + 1] *= alpha;
                }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), L == 1 ? 0u : pack_h2(sc[2 * ks][2], sc[2 * ks][3]),
                                    pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]),
                                    L == 1 ? 0u : pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3])};
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
                for (int par = 0; par < 2; par++) {
                    const uint32_t sel = par ? 0x31u : 0x20u;
                    mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
                }
            }
        }
    };
    for (int tt = s; tt < nstep; tt += SL) {
        const int kr = tt * 32;
        if (kr + 32 <= n && c0 + kr > seq + jmax - W && c0 + kr + 31 <= seq) step(kr, std::false_type{});
        else step(kr, std::true_type{});
    }
#pragma unroll
    for (int half = 0; half < 2; half++) {
        l[half] += __shfl_xor_sync(0xffffffffu, l[half], 1);
        l[half] += __shfl_xor_sync(0xffffffffu, l[half], 2);
    }

    // Partials go to the rank that owns each row: row R to rank R % C, record (R / C) * C + this rank.
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (L == 1) {
        // Four key slices per head share a max; their rescaled sums meet in shared memory (over the K rows).
        float* Sb = reinterpret_cast<float*>(Ks);
        if (t == 0) Mx[s * 16 + R0] = m[0];
        __syncthreads();
        const float M = fmaxf(fmaxf(Mx[R0], Mx[16 + R0]), fmaxf(Mx[32 + R0], Mx[48 + R0]));
        const float f = exp2f(m[0] - M);
#pragma unroll
        for (int c = 0; c < 4; c++)
            *reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + 16 * c + 4 * t) =
                make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
        if (t == 0) Sl[s * 16 + R0] = l[0] * f;
        __syncthreads();
        const int R = tid >> 4, q = tid & 15;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + 4 * q);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        const int owner = R % C, rec = (R / C) * C + rank;
        const uint32_t rbar = mapa(bar, owner);
        push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
        if (q == 0) {
            const float Mr = fmaxf(fmaxf(Mx[R], Mx[16 + R]), fmaxf(Mx[32 + R], Mx[48 + R]));
            push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, Sl[R] + Sl[16 + R] + Sl[32 + R] + Sl[48 + R], rbar);
        }
    } else {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const int R = half ? R1 : R0;
            const int owner = R % C, rec = (R / C) * C + rank;
            const uint32_t rbar = mapa(bar, owner);
            const uint32_t ro = mapa(sbase + S::OFF_RO + (rec * 64 + 4 * t) * 4, owner);
#pragma unroll
            for (int c = 0; c < 4; c++)
                push4(ro + 64 * c, make_float4(o[c][0][half * 2], o[c][1][half * 2], o[c][0][half * 2 + 1],
                                               o[c][1][half * 2 + 1]), rbar);
            if (t == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), m[half], l[half], rbar);
        }
    }

    // Wait for every record addressed to this rank, then merge, rmsnorm and gate. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const bool valid = slot < RPR;
        const int sv = valid ? slot : 0;
        const int R = rank + C * sv;
        float2 ml[C];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < C; c++) {
            ml[c] = Rml[sv * C + c];
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; c++) {
            const float w = exp2f(ml[c].x - M);
            ls += w * ml[c].y;
            const float4 v = *reinterpret_cast<const float4*>(Ro + (sv * C + c) * 64 + 4 * qd);
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
        if (valid) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
        }
    }
}

template <int L, int C>
void launch_slide(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                  void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                  int batch, cudaStream_t stream) {
    constexpr int SMEM = Shape<L, C>::SMEM;
    auto kern = slide_cluster_kernel<L, C>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                         (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_cluster launch failed: ") + cudaGetErrorString(err));
    }
}

#define INST(L, C) template void launch_slide<L, C>(const void*, const int*, const int*, int, const float*, void*, void*, \
    const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);

// Decode (L = 1): a request is a cluster of C CTAs, each attending a slice of the 2,047 cached window keys, with
// K/V rows streamed through a ring of ST stages of 4 * TR rows (one TR-row tile per slice warp and head) by
// cp.async, ST - 1 stages ahead. The last rank also attends the new key, from registers.
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
    uint32_t r;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
    return r;
}

template <int C, int TR, int ST, int NS>
struct StreamShape {
    static constexpr int W = 2048;
    static constexpr int ROWS = 16;
    static constexpr int PER = (W + C - 1) / C;
    static constexpr int SR = NS * TR;
    static constexpr int NST = (PER + SR - 1) / SR;
    static constexpr int SLOTS = (ROWS + C - 1) / C;  // most rows one rank merges
    static constexpr int RECV = SLOTS * NS * C;  // each row's partials from NS slice warps on each of C ranks
    // ST > NST keeps the whole slice resident: every stage is issued before the loop.
    static constexpr int RING = (ST < NST ? ST : NST) * SR * 128;
    static constexpr int OFF_V = RING;
    static constexpr int OFF_Q = 2 * RING;
    static constexpr int OFF_N = OFF_Q + ROWS * 64;
    static constexpr int OFF_RO = OFF_N + 256;
    static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
    static constexpr int OFF_PART = OFF_RML + RECV * 8;
    static constexpr int OFF_BAR = OFF_PART + SLOTS * C * 16 * 20;
    static constexpr int SMEM = OFF_BAR + 16;
};

// PAD: dynamic shared memory requested at launch (the kernel ignores the excess); above half of the SM's 228 KB it
// forces one CTA per SM. VT 1: page-1 verify blocks split by token, cluster r attends block token r % 8 of request
// r / 8 as its own decode request; the last rank attends block keys 0..j as ring rows n_c.. written from qkv.
template <int C, int TR, int ST, int MINB, int PAD, int NS, int VT>
__global__ void __launch_bounds__(64 * NS, MINB) slide_stream_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = StreamShape<C, TR, ST, NS>;
    // PR rows per pass of the 8-lane row groups.
    constexpr int PR = 8 * NS;
    constexpr int W = S::W, ROWS = S::ROWS, SR = S::SR, NST = S::NST, RPT = SR / PR;
    constexpr int NT = TR / 8, KS = TR / 16;
    constexpr int JOBS = VT ? ROWS + 32 : ROWS + 4;
    // Block rows are written once before the loop, so no ring slot may be reused.
    static_assert(VT == 0 || ST >= NST);
    constexpr int JIT = (JOBS + PR - 1) / PR;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    // r: the qkv, cache_loc and output row; b: the request; jt: the block token.
    const int r = blockIdx.x / C;
    const int b = VT ? r >> 3 : r;
    const int jt = VT ? r & 7 : 0;
    const int nblk = jt + 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;

    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - nblk);
    const int per = (ncached + nblk + C - 1) / C;
    const int lo = min(rank * per, ncached);
    const int hi = last ? ncached : min((rank + 1) * per, ncached);
    const int n_c = hi - lo;
    const int n_t = n_c + (VT && last ? nblk : 0);
    const int c0 = seq - ncached + lo;
    const int* pt = page_table + (int64_t)b * pts + c0;
    // Every page-table entry of the slice is loaded up front, raw; stage i's cp.async consumes pg[i].
    int pg[NST][RPT];
#pragma unroll
    for (int i = 0; i < NST; i++)
#pragma unroll
        for (int u = 0; u < RPT; u++) {
            const int row = i * SR + (tid >> 3) + PR * u;
            pg[i][u] = row < n_c ? __ldg(pt + row) : 0;
        }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int njobs = last ? (VT ? ROWS + 4 * nblk : JOBS) : ROWS;
    uint4 raw[JIT];
    int64_t loc[JIT];
    // PDL: the code above reads only the page table, seq_lens, the scales and cached rows; qkv comes from the
    // previous kernel, so every thread waits for it here and dependents may launch from here on.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + PR * it;
        int col, row = r;
        if (job < ROWS) col = job * 64;
        else if (VT) {
            const int kj = job - ROWS, sub = kj & 3;
            row = b * 8 + (kj >> 2);
            col = sub < 2 ? 1024 + sub * 64 : 1152 + (sub - 2) * 64;
        } else if (job < ROWS + 2) col = 1024 + (job - ROWS) * 64;
        else col = 1152 + (job - ROWS - 2) * 64;
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < njobs) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)row * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + r);
        }
    }
    // Merge layout: rank r owns rows r + C * slot. When C divides 16, 16 lanes per (row slot, source group) and the
    // group-0 lanes finish the row; otherwise lanes 16 * slot + qd finish slot's row.
    constexpr bool EVEN = ROWS % C == 0;
    const int owned = (ROWS - 1 - rank) / C + 1;
    const int mslot = EVEN ? (tid >> 4) / C : tid >> 4, mgrp = EVEN ? (tid >> 4) % C : 0, qd = tid & 15;
    const int mrow = rank + C * mslot;
    uint2 graw = make_uint2(0, 0);
    if (tid < 256 && mgrp == 0 && mslot < owned) graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)r * 2304 + 1280 + mrow * 64) + qd);

    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(owned * NS * C * 264));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    // Stage i fills ring slot i % ST; rows past the slice are zero-filled so masked keys never multiply a NaN byte.
    auto issue = [&](const int i) {
#pragma unroll
        for (int u = 0; u < RPT; u++) {
            const int lr = (tid >> 3) + PR * u;
            const int nb = i * SR + lr < n_c ? 16 : 0;
            // Block rows are stored directly; no zero-fill may land on them.
            if (VT && i * SR + lr >= n_c && i * SR + lr < n_t) continue;
            const int64_t src = (int64_t)pg[i][u] * 128 + part * 16;
            const uint32_t off = ((i % ST) * SR + lr) * 128 + ((part ^ (lr & 7)) << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
        }
    };
#pragma unroll
    for (int i = 0; i < ST - 1; i++) {
        if (i < NST && i * SR < n_t) issue(i);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    // Per-head rmsnorm, interleaved RoPE at seq, E4M3 rounding: queries to Qs; on the last rank the new key and
    // value to the cache and to the new-row area. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + PR * it;
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const int kj = job - ROWS;
        const bool is_v = VT ? job >= ROWS && (kj & 3) >= 2 : job >= ROWS + 2;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job >= njobs) continue;
        float mul = vinv;
        if (!is_v) {
            const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
            const float pos = (float)(seq + (job < ROWS ? jt : (VT ? kj >> 2 : 0)));
            const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction
                // keeps the fast sin/cos accurate at positions near 1e5 radians.
                const float ang = pos * iv[i];
                const float k = rintf(ang * 0.15915494309189535f);
                const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                const float s = __sinf(red), c = __cosf(red);
                const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                x[2 * i] = e * c - o * s;
                x[2 * i + 1] = e * s + o * c;
            }
            mul = job < ROWS ? 1.0f : kinv;
        }
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        if (job < ROWS) {
            *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
        } else if (VT) {
            // Every cluster rounds block rows 0..jt the same way; only token jt's row is stored.
            const int h = kj & 1, i = kj >> 2, rr = n_c + i;
            if (i == jt) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc[it] * 128 + h * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((h * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
                                      (part & 1) * 8) = q8;
        } else {
            const int h = (job - ROWS) & 1;
            *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc[it] * 128 + h * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(smem + S::OFF_N + (is_v ? 128 : 0) + h * 64 + part * 8) = q8;
        }
    }
    __syncthreads();

    // Warp (h, s): KV head h, tile s of every stage, all eight query heads 8h + n of the group. Swap-AB m16n8k16
    // f16 MMAs on exact E4M3 -> f16 operands with FP32 accumulation: S^T = K Q^T (keys on M, query heads on N)
    // and O^T = V^T P^T (dims on M). QK's k index is permuted so one ldmatrix register gives a k-step's pair of
    // fragments (virtual k 2t + e <-> dim 4t + e, 2t + 8 + e <-> dim 4t + 2 + e per 16-dim chunk). V^T comes
    // from ldmatrix.trans on byte pairs, so M row g of chunk c is dim 16c + 2g and row g + 8 is dim 16c + 2g + 1;
    // P^T's B fragments are the transposed score fragments (movmatrix). Lane (g, t) holds queries 2t + j, with
    // o[c][j] at dim 16c + 2g and o[c][2 + j] at dim 16c + 2g + 1.
    const int h = warp & 1;
    const int s = warp >> 1;
    const float scale = qk_scale * ksc;
    float sig[4];
    {
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        sig[0] = 1.0f / (1.0f + __expf(-g0.x));
        sig[1] = 1.0f / (1.0f + __expf(-g0.y));
        sig[2] = 1.0f / (1.0f + __expf(-g1.x));
        sig[3] = 1.0f / (1.0f + __expf(-g1.y));
    }
    uint32_t qb[4][2];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + (h * 8 + g) * 64);
#pragma unroll
        for (int kq = 0; kq < 4; kq++) {
            const uint32_t w0 = q0[kq * 4 + t];
            qb[kq][0] = e4m3x2_to_h2(w0);
            qb[kq][1] = e4m3x2_to_h2(w0 >> 16);
        }
    }
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t xoff = ((li & 1) * 8 + lr) * 128;
    const uint32_t koff0 = sbase + xoff + (((h * 4 + (li >> 1)) ^ lr) << 4);
    const uint32_t koff1 = sbase + xoff + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[c][e] = 0.f;
    // m is kept in scaled log2 units; the scale is folded into the exponent's FMA. Cached keys need a mask only
    // past the slice's end.
    auto step = [&](const int rb, const int kr, auto masked) {
        constexpr int NU = TR / 16;
        float sc[NU][4];
#pragma unroll
        for (int u = 0; u < NU; u++) {
            uint32_t ka[2][4];
            ldsm4(ka[0], koff0 + (rb + 16 * u) * 128);
            ldsm4(ka[1], koff1 + (rb + 16 * u) * 128);
#pragma unroll
            for (int e = 0; e < 4; e++) sc[u][e] = 0.f;
#pragma unroll
            for (int kq = 0; kq < 4; kq++) {
                const uint32_t* r = ka[kq >> 1] + 2 * (kq & 1);
                const uint32_t a[4] = {e4m3x2_to_h2(r[0]), e4m3x2_to_h2(r[1]), e4m3x2_to_h2(r[0] >> 16), e4m3x2_to_h2(r[1] >> 16)};
                mma_f16(sc[u], a, qb[kq][0], qb[kq][1]);
            }
            if constexpr (decltype(masked)::value) {
                const bool ok0 = kr + 16 * u + g < n_t, ok1 = kr + 16 * u + 8 + g < n_t;
                sc[u][0] = ok0 ? sc[u][0] : -INFINITY;
                sc[u][1] = ok0 ? sc[u][1] : -INFINITY;
                sc[u][2] = ok1 ? sc[u][2] : -INFINITY;
                sc[u][3] = ok1 ? sc[u][3] : -INFINITY;
            }
        }
        float alpha[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float mx = -INFINITY;
#pragma unroll
            for (int u = 0; u < NU; u++) mx = fmaxf(mx, fmaxf(sc[u][j], sc[u][2 + j]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const float mnew = fmaxf(m[j], mx * scale);
            alpha[j] = exp2f(m[j] - mnew);
            m[j] = mnew;
            float sum = 0.f;
#pragma unroll
            for (int u = 0; u < NU; u++) {
                sc[u][j] = exp2f(fmaf(sc[u][j], scale, -mnew));
                sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, -mnew));
                sum += sc[u][j] + sc[u][2 + j];
            }
            l[j] = l[j] * alpha[j] + sum;
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            o[c][0] *= alpha[0];
            o[c][1] *= alpha[1];
            o[c][2] *= alpha[0];
            o[c][3] *= alpha[1];
        }
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const uint32_t b0 = movtrans(pack_h2(sc[u][0], sc[u][1])), b1 = movtrans(pack_h2(sc[u][2], sc[u][3]));
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                uint32_t va[4];
                ldsm4t(va, (jj ? koff1 : koff0) + S::OFF_V + (rb + 16 * u) * 128);
#pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    const uint32_t lo8 = va[2 * cc], hi8 = va[2 * cc + 1];
                    const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
                                           e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
                    mma_f16(o[2 * jj + cc], a, b0, b1);
                }
            }
        }
    };
#pragma unroll
    for (int i = 0; i < NST; i++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2) : "memory");
        __syncthreads();
        if (i + ST - 1 < NST && (i + ST - 1) * SR < n_t) issue(i + ST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const int kr = i * SR + s * TR;
        const int rb = (i % ST) * SR + s * TR;
        if (kr + TR <= n_t) step(rb, kr, std::false_type{});
        else if (kr < n_t) step(rb, kr, std::true_type{});
    }
    if (!VT && last && s == 0) {
        // The new key: each query's score from its eight lanes, then one online-softmax update.
        const uint8_t* kn = smem + S::OFF_N + h * 64;
        const uint8_t* vn = kn + 128;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const uint8_t* qr = Qs + (h * 8 + 2 * t + j) * 64;
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t qh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(qr + 16 * c + 2 * g));
                const uint32_t kh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(kn + 16 * c + 2 * g));
                const float2 qf2 = __half22float2(*reinterpret_cast<const __half2*>(&qh));
                const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kh));
                dot = fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y, dot));
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            const float mnew = fmaxf(m[j], dot * scale);
            const float alpha = exp2f(m[j] - mnew);
            const float p = exp2f(fmaf(dot, scale, -mnew));
            m[j] = mnew;
            l[j] = l[j] * alpha + (g == 0 ? p : 0.f);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t vh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(vn + 16 * c + 2 * g));
                const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
                o[c][j] = fmaf(o[c][j], alpha, p * vf.x);
                o[c][2 + j] = fmaf(o[c][2 + j], alpha, p * vf.y);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 4);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 8);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 16);
    }

    // Each warp's partials go straight to the rank owning the row: row R to rank R % C, record
    // (R / C) * 4C + 4 * this rank + s.
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int R = h * 8 + 2 * t + j;
        const int owner = R % C, rec = (R / C) * NS * C + NS * rank + s;
        const uint32_t rbar = mapa(bar, owner);
        const uint32_t ro = mapa(sbase + S::OFF_RO + rec * 256 + 8 * g, owner);
#pragma unroll
        for (int c = 0; c < 4; c++) push2(ro + 64 * c, o[c][j], o[c][2 + j], rbar);
        if (g == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), m[j], l[j], rbar);
    }

    // Wait for every record addressed to this rank. Row slot mslot's 4C records: lanes share the max, group mgrp
    // sums its four, and the group-0 lanes add the C group partials, rmsnorm and gate.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    auto finish = [&](float4 acc, float ls) {
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 1);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 2);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 4);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
        *reinterpret_cast<uint2*>(out + (int64_t)r * 1024 + mrow * 64 + qd * 4) = pk;
    };
    // (slot, group) pair p: lanes share the slot's max over its 4C records, then sum the group's four.
    auto gather = [&](const int ps, const int pg, float& ls, float4& acc) {
        const int base = ps * NS * C;
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < (NS * C + 15) / 16; k++)
            if (qd + 16 * k < NS * C) M = fmaxf(M, Rml[base + qd + 16 * k].x);
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
        ls = 0.f;
        acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < NS; k++) {
            const int rec = base + NS * pg + k;
            const float2 ml = Rml[rec];
            const float w = exp2f(ml.x - M);
            ls += w * ml.y;
            const float4 v = *reinterpret_cast<const float4*>(Ro + rec * 64 + 4 * qd);
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
    };
    constexpr int NP = S::SLOTS * C;
    float4* mpart = reinterpret_cast<float4*>(smem + S::OFF_PART);
    float* mlpart = reinterpret_cast<float*>(smem + S::OFF_PART + NP * 16 * 16);
    // The first 256 threads merge: 16 (slot, group) pairs of 16 lanes.
    if constexpr (EVEN) {
        float ls;
        float4 acc;
        if (tid < 256) {
            gather(mslot, mgrp, ls, acc);
            mpart[tid] = acc;
            mlpart[tid] = ls;
        }
        __syncthreads();
        if (tid < 256 && mgrp == 0) {
#pragma unroll
            for (int k = 1; k < C; k++) {
                const float4 v = mpart[tid + 16 * k];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                ls += mlpart[tid + 16 * k];
            }
            finish(acc, ls);
        }
    } else {
#pragma unroll
        for (int it = 0; it < (NP + 15) / 16; it++) {
            const int p = (tid >> 4) + 16 * it;
            const bool ok = tid < 256 && p < NP && p / C < owned;
            float ls;
            float4 acc;
            gather(ok ? p / C : 0, ok ? p % C : 0, ls, acc);
            if (ok) {
                mpart[p * 16 + qd] = acc;
                mlpart[p * 16 + qd] = ls;
            }
        }
        __syncthreads();
        if (tid < 256 && mslot < owned) {
            float ls = 0.f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k = 0; k < C; k++) {
                const float4 v = mpart[(mslot * C + k) * 16 + qd];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                ls += mlpart[(mslot * C + k) * 16 + qd];
            }
            finish(acc, ls);
        }
    }
}

template <int C, int TR, int ST, int MINB, int PAD, int NS, int VT>
cudaLaunchConfig_t stream_config(int batch, cudaStream_t stream, cudaLaunchAttribute* attr) {
    constexpr int SMEM = StreamShape<C, TR, ST, NS>::SMEM > PAD ? StreamShape<C, TR, ST, NS>::SMEM : PAD;
    auto kern = slide_stream_kernel<C, TR, ST, MINB, PAD, NS, VT>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(64 * NS, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

template <int C, int TR, int ST, int MINB, int PAD, int NS, int VT>
void launch_stream(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                   void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                   int batch, cudaStream_t stream) {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = stream_config<C, TR, ST, MINB, PAD, NS, VT>(VT ? batch * 8 : batch, stream, attr);
    if (g_pdl) {
        attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs += 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, slide_stream_kernel<C, TR, ST, MINB, PAD, NS, VT>, (const __nv_bfloat16*)qkv, seq_lens,
                                         page_table, pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp,
                                         (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_stream launch failed: ") + cudaGetErrorString(err));
    }
}

template <int C, int TR, int ST, int MINB, int PAD, int NS, int VT>
int stream_clusters() {
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = stream_config<C, TR, ST, MINB, PAD, NS, VT>(64, nullptr, attr);
    int n = 0;
    cudaOccupancyMaxActiveClusters(&n, slide_stream_kernel<C, TR, ST, MINB, PAD, NS, VT>, &cfg);
    return n;
}

// Batch-1 decode split by KV head: cluster kh of C CTAs attends query heads 8kh .. 8kh + 7 over the 64-byte head-kh
// half of each cached K and V row, each CTA a 1/C slice of the window with every stage issued up front. Warps
// s < NW attend TR-row tiles of each NW * TR-row stage; warp NWR - 1 also attends the new key on the last rank (an
// otherwise idle warp when NW < 8). Slice warps push one record per local row R to rank R * (C / 8), and the new-key
// warp of the last rank one more.
template <int C, int NW, int TR>
struct HeadShape {
    static constexpr int W = 2048;
    static constexpr int PER = (W + C - 1) / C;
    static constexpr int SR = NW * TR;
    static constexpr int NST = (PER + SR - 1) / SR;
    static constexpr int NWR = NW < 8 ? NW + 1 : 8;
    static constexpr int NREC = NW * C + (NW < 8 ? 1 : 0);
    static constexpr int RING = NST * SR * 128;
    static constexpr int OFF_V = RING;
    static constexpr int OFF_Q = 2 * RING;
    static constexpr int OFF_N = OFF_Q + 16 * 64;
    static constexpr int OFF_RO = OFF_N + 256;
    static constexpr int OFF_RML = OFF_RO + NREC * 64 * 4;
    static constexpr int OFF_PART = (OFF_RML + NREC * 8 + 15) / 16 * 16;
    static constexpr int OFF_BAR = OFF_PART + 256 * 20;
    static constexpr int SMEM = OFF_BAR + 16;
};

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

template <int C, int NW, int TR>
__global__ void __launch_bounds__(256, 1) slide_head_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = HeadShape<C, NW, TR>;
    constexpr int W = S::W, SR = S::SR, NST = S::NST, RPT = SR / 64, NWR = S::NWR, NREC = S::NREC, OWN = C / 8;
    static_assert(C % 8 == 0 && SR % 64 == 0 && NST <= 4, "head split shape");
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    const int kh = (blockIdx.x / C) & 1;
    const int b = blockIdx.x / (2 * C);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;

    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - 1);
    const int per = (ncached + 1 + C - 1) / C;
    const int lo = min(rank * per, ncached);
    const int hi = last ? ncached : min((rank + 1) * per, ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int* pt = page_table + (int64_t)b * pts + c0;
    // Four lanes per row, one 16-byte chunk of the head's 64 bytes each.
    int pg[NST][RPT];
#pragma unroll
    for (int i = 0; i < NST; i++)
#pragma unroll
        for (int u = 0; u < RPT; u++) {
            const int row = i * SR + (tid >> 2) + 64 * u;
            pg[i][u] = row < n_c ? __ldg(pt + row) : 0;
        }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    // Jobs: 8 query rows, then (last rank) head kh's new key and value; eight lanes per row.
    const int job = tid >> 3;
    const int njobs = last ? 10 : 8;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    uint4 raw = make_uint4(0, 0, 0, 0);
    int64_t loc = 0;
    if (job < njobs) {
        const int col = job < 8 ? (8 * kh + job) * 64 : (job == 8 ? 1024 : 1152) + kh * 64;
        raw = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)b * 2304 + col) + part);
        if (job >= 8) loc = __ldg(cache_loc + b);
    }
    const bool owner = rank % OWN == 0;
    const int mrow = 8 * kh + rank / OWN;
    const int mgrp = tid >> 4, qd = tid & 15;
    uint2 graw = make_uint2(0, 0);
    if (owner && mgrp == 0) graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)b * 2304 + 1280 + mrow * 64) + qd);

    if (tid == 0 && owner) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(NREC * 264));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    // Rows past the slice are zero-filled so masked keys never multiply a NaN byte.
#pragma unroll
    for (int i = 0; i < NST; i++) {
        if (i * SR < n_c) {
#pragma unroll
            for (int u = 0; u < RPT; u++) {
                const int row = i * SR + (tid >> 2) + 64 * u;
                const int ch = tid & 3;
                const int nb = row < n_c ? 16 : 0;
                const int64_t src = (int64_t)pg[i][u] * 128 + kh * 64 + ch * 16;
                const uint32_t off = row * 128 + (((kh * 4 + ch) ^ (row & 7)) << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }

    // Rmsnorm, interleaved RoPE at seq and E4M3 rounding: queries to Qs; on the last rank head kh's new key and
    // value to the cache and to the new-row area.
    {
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job == 9;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job < njobs) {
            float mul = 1.0f / vsc;
            if (!is_v) {
                const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
                const float pos = (float)seq;
                const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite
                    // reduction keeps the fast sin/cos accurate at positions near 1e5 radians.
                    const float ang = pos * iv[i];
                    const float k = rintf(ang * 0.15915494309189535f);
                    const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                    const float s = __sinf(red), c = __cosf(red);
                    const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                    x[2 * i] = e * c - o * s;
                    x[2 * i + 1] = e * s + o * c;
                }
                mul = job < 8 ? 1.0f : 1.0f / ksc;
            }
            uint2 q8;
            q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
            q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
            if (job < 8) {
                *reinterpret_cast<uint2*>(Qs + (8 * kh + job) * 64 + part * 8) = q8;
            } else {
                *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc * 128 + kh * 64 + part * 8) = q8;
                *reinterpret_cast<uint2*>(smem + S::OFF_N + (is_v ? 128 : 0) + kh * 64 + part * 8) = q8;
            }
        }
    }
    __syncthreads();

    // Warp s: tile s of every stage, the eight query heads of KV head h, as in slide_stream_kernel.
    const int h = kh;
    const int s = warp;
    const float scale = qk_scale * ksc;
    float sig[4];
    {
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        sig[0] = 1.0f / (1.0f + __expf(-g0.x));
        sig[1] = 1.0f / (1.0f + __expf(-g0.y));
        sig[2] = 1.0f / (1.0f + __expf(-g1.x));
        sig[3] = 1.0f / (1.0f + __expf(-g1.y));
    }
    uint32_t qb[4][2];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + (h * 8 + g) * 64);
#pragma unroll
        for (int kq = 0; kq < 4; kq++) {
            const uint32_t w0 = q0[kq * 4 + t];
            qb[kq][0] = e4m3x2_to_h2(w0);
            qb[kq][1] = e4m3x2_to_h2(w0 >> 16);
        }
    }
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t xoff = ((li & 1) * 8 + lr) * 128;
    const uint32_t koff0 = sbase + xoff + (((h * 4 + (li >> 1)) ^ lr) << 4);
    const uint32_t koff1 = sbase + xoff + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[c][e] = 0.f;
    auto step = [&](const int kr, auto masked) {
        constexpr int NU = TR / 16;
        float sc[NU][4];
#pragma unroll
        for (int u = 0; u < NU; u++) {
            uint32_t ka[2][4];
            ldsm4(ka[0], koff0 + (kr + 16 * u) * 128);
            ldsm4(ka[1], koff1 + (kr + 16 * u) * 128);
#pragma unroll
            for (int e = 0; e < 4; e++) sc[u][e] = 0.f;
#pragma unroll
            for (int kq = 0; kq < 4; kq++) {
                const uint32_t* r = ka[kq >> 1] + 2 * (kq & 1);
                const uint32_t a[4] = {e4m3x2_to_h2(r[0]), e4m3x2_to_h2(r[1]), e4m3x2_to_h2(r[0] >> 16), e4m3x2_to_h2(r[1] >> 16)};
                mma_f16(sc[u], a, qb[kq][0], qb[kq][1]);
            }
            if constexpr (decltype(masked)::value) {
                const bool ok0 = kr + 16 * u + g < n_c, ok1 = kr + 16 * u + 8 + g < n_c;
                sc[u][0] = ok0 ? sc[u][0] : -INFINITY;
                sc[u][1] = ok0 ? sc[u][1] : -INFINITY;
                sc[u][2] = ok1 ? sc[u][2] : -INFINITY;
                sc[u][3] = ok1 ? sc[u][3] : -INFINITY;
            }
        }
        float alpha[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float mx = -INFINITY;
#pragma unroll
            for (int u = 0; u < NU; u++) mx = fmaxf(mx, fmaxf(sc[u][j], sc[u][2 + j]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const float mnew = fmaxf(m[j], mx * scale);
            alpha[j] = exp2f(m[j] - mnew);
            m[j] = mnew;
            float sum = 0.f;
#pragma unroll
            for (int u = 0; u < NU; u++) {
                sc[u][j] = exp2f(fmaf(sc[u][j], scale, -mnew));
                sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, -mnew));
                sum += sc[u][j] + sc[u][2 + j];
            }
            l[j] = l[j] * alpha[j] + sum;
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            o[c][0] *= alpha[0];
            o[c][1] *= alpha[1];
            o[c][2] *= alpha[0];
            o[c][3] *= alpha[1];
        }
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const uint32_t b0 = movtrans(pack_h2(sc[u][0], sc[u][1])), b1 = movtrans(pack_h2(sc[u][2], sc[u][3]));
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                uint32_t va[4];
                ldsm4t(va, (jj ? koff1 : koff0) + S::OFF_V + (kr + 16 * u) * 128);
#pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    const uint32_t lo8 = va[2 * cc], hi8 = va[2 * cc + 1];
                    const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
                                           e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
                    mma_f16(o[2 * jj + cc], a, b0, b1);
                }
            }
        }
    };
#pragma unroll
    for (int i = 0; i < NST; i++) {
        if constexpr (NST == 1) cp_wait<0>();
        else if (NST - 1 - i >= 3) cp_wait<3>();
        else if (NST - 1 - i == 2) cp_wait<2>();
        else if (NST - 1 - i == 1) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();
        const int kr = i * SR + s * TR;
        if (s < NW) {
            if (kr + TR <= n_c) step(kr, std::false_type{});
            else if (kr < n_c) step(kr, std::true_type{});
        }
    }
    if (last && s == NWR - 1) {
        // The new key: each query's score from its eight lanes, then one online-softmax update.
        const uint8_t* kn = smem + S::OFF_N + h * 64;
        const uint8_t* vn = kn + 128;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const uint8_t* qr = Qs + (h * 8 + 2 * t + j) * 64;
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t qh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(qr + 16 * c + 2 * g));
                const uint32_t kh2 = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(kn + 16 * c + 2 * g));
                const float2 qf2 = __half22float2(*reinterpret_cast<const __half2*>(&qh));
                const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kh2));
                dot = fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y, dot));
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            const float mnew = fmaxf(m[j], dot * scale);
            const float alpha = exp2f(m[j] - mnew);
            const float p = exp2f(fmaf(dot, scale, -mnew));
            m[j] = mnew;
            l[j] = l[j] * alpha + (g == 0 ? p : 0.f);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t vh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(vn + 16 * c + 2 * g));
                const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
                o[c][j] = fmaf(o[c][j], alpha, p * vf.x);
                o[c][2 + j] = fmaf(o[c][2 + j], alpha, p * vf.y);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 4);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 8);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 16);
    }

    // Local row R = 2t + j goes to rank R * OWN as record rank * NW + s (the new key's as record NW * C).
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (s < NW || (NW < 8 && last && s == NW)) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int own = (2 * t + j) * OWN, rec = s < NW ? rank * NW + s : NW * C;
            const uint32_t rbar = mapa(bar, own);
            const uint32_t ro = mapa(sbase + S::OFF_RO + rec * 256 + 8 * g, own);
#pragma unroll
            for (int c = 0; c < 4; c++) push2(ro + 64 * c, o[c][j], o[c][2 + j], rbar);
            if (g == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, own), m[j], l[j], rbar);
        }
    }
    if (!owner) {
        return;
    }

    // The owner's NREC records: lanes share the max, group mgrp sums records mgrp + 16k, and the group-0 lanes
    // add the 16 group partials, rmsnorm and gate.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    constexpr int NK = (NREC + 15) / 16;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < NK; k++)
        if (qd + 16 * k < NREC) M = fmaxf(M, Rml[qd + 16 * k].x);
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
    float ls = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < NK; k++) {
        const int rec = mgrp + 16 * k;
        if (rec < NREC) {
            const float2 ml = Rml[rec];
            const float w = exp2f(ml.x - M);
            ls += w * ml.y;
            const float4 v = *reinterpret_cast<const float4*>(Ro + rec * 64 + 4 * qd);
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
    }
    float4* gpart = reinterpret_cast<float4*>(smem + S::OFF_PART);
    float* lpart = reinterpret_cast<float*>(smem + S::OFF_PART + 256 * 16);
    gpart[tid] = acc;
    lpart[tid] = ls;
    __syncthreads();
    if (mgrp == 0) {
#pragma unroll
        for (int k = 1; k < 16; k++) {
            const float4 v = gpart[tid + 16 * k];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            ls += lpart[tid + 16 * k];
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
        *reinterpret_cast<uint2*>(out + (int64_t)b * 1024 + mrow * 64 + qd * 4) = pk;
    }
}

template <int C, int NW, int TR>
void launch_head(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                 void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                 int batch, cudaStream_t stream) {
    constexpr int SMEM = HeadShape<C, NW, TR>::SMEM;
    auto kern = slide_head_kernel<C, NW, TR>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * 2 * C, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (g_pdl) {
        attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                         (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_head launch failed: ") + cudaGetErrorString(err));
    }
}

// Batch-1 verify split by token and KV head: cluster r of C CTAs attends query heads 8h .. 8h + 7 (h = r % 2) of
// block token jt = (r / 2) % 8 of request r / 16 over the 64-byte head-h half of each cached K and V row, each CTA a
// 1/C slice of the jt's window with every stage issued up front, as slide_head_kernel does for decode. The last rank
// attends block keys 0..jt as ring rows n_c.. written from qkv and stores only head h's half of row jt, so the 16
// clusters write each new row once. Slice warps push one record per local row R to rank R % C, slot R / C.
template <int C, int NW, int TR>
struct HeadVtShape {
    static constexpr int W = 2048;
    static constexpr int PER = (W + C - 1) / C;
    static constexpr int SR = NW * TR;
    static constexpr int NST = (PER + SR - 1) / SR;
    static constexpr int SLOTS = (8 + C - 1) / C;
    static constexpr int NREC = NW * C;
    static constexpr int RING = NST * SR * 128;
    static constexpr int OFF_V = RING;
    static constexpr int OFF_Q = 2 * RING;
    static constexpr int OFF_RO = OFF_Q + 16 * 64;
    static constexpr int OFF_RML = OFF_RO + SLOTS * NREC * 64 * 4;
    static constexpr int OFF_PART = (OFF_RML + SLOTS * NREC * 8 + 15) / 16 * 16;
    static constexpr int OFF_BAR = OFF_PART + 128 * 20;
    static constexpr int SMEM = OFF_BAR + 16;
};

template <int C, int NW, int TR, int MINB>
__global__ void __launch_bounds__(256, MINB) slide_headvt_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = HeadVtShape<C, NW, TR>;
    constexpr int W = S::W, SR = S::SR, NST = S::NST, RPT = SR / 64, NREC = S::NREC, SLOTS = S::SLOTS, GPS = 16 / SLOTS;
    static_assert(SR % 64 == 0 && NST <= 4 && SLOTS <= 2, "head split shape");
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    // cl: the cluster; row: the qkv, cache_loc and output row; jt: the block token.
    const int cl = blockIdx.x / C;
    const int kh = cl & 1;
    const int row = cl >> 1;
    const int b = cl >> 4;
    const int jt = row & 7;
    const int nblk = jt + 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;

    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - nblk);
    const int per = (ncached + nblk + C - 1) / C;
    const int lo = min(rank * per, ncached);
    const int hi = last ? ncached : min((rank + 1) * per, ncached);
    const int n_c = hi - lo;
    const int n_t = n_c + (last ? nblk : 0);
    const int c0 = seq - ncached + lo;
    const int* pt = page_table + (int64_t)b * pts + c0;
    // Four lanes per row, one 16-byte chunk of the head's 64 bytes each.
    int pg[NST][RPT];
#pragma unroll
    for (int i = 0; i < NST; i++)
#pragma unroll
        for (int u = 0; u < RPT; u++) {
            const int kr = i * SR + (tid >> 2) + 64 * u;
            pg[i][u] = kr < n_c ? __ldg(pt + kr) : 0;
        }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    // Jobs: 8 query rows, then (last rank) block token i's head-kh key (job 8 + 2i) and value (9 + 2i) for i <= jt;
    // eight lanes per row.
    const int job = tid >> 3;
    const int njobs = last ? 8 + 2 * nblk : 8;
    const int bi = (job - 8) >> 1;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    uint4 raw = make_uint4(0, 0, 0, 0);
    int64_t loc = 0;
    if (job < njobs) {
        const int col = job < 8 ? (8 * kh + job) * 64 : ((job & 1) ? 1152 : 1024) + kh * 64;
        const int qrow = job < 8 ? row : b * 8 + bi;
        raw = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)qrow * 2304 + col) + part);
        if (job >= 8) loc = __ldg(cache_loc + row);
    }
    const int owned = rank < 8 ? (7 - rank) / C + 1 : 0;
    const bool owner = owned > 0;
    const int mgrp = tid >> 4, qd = tid & 15;
    const int mslot = mgrp / GPS, sg = mgrp % GPS;
    const int mrow = 8 * kh + rank + C * mslot;
    uint2 graw = make_uint2(0, 0);
    if (sg == 0 && mslot < owned) graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)row * 2304 + 1280 + mrow * 64) + qd);

    if (tid == 0 && owner) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(owned * NREC * 264));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    // Rows past the slice are zero-filled so masked keys never multiply a NaN byte; block rows are stored directly
    // and no zero-fill may land on them.
#pragma unroll
    for (int i = 0; i < NST; i++) {
        if (i * SR < n_t) {
#pragma unroll
            for (int u = 0; u < RPT; u++) {
                const int kr = i * SR + (tid >> 2) + 64 * u;
                const int ch = tid & 3;
                const int nb = kr < n_c ? 16 : 0;
                if (kr >= n_c && kr < n_t) continue;
                const int64_t src = (int64_t)pg[i][u] * 128 + kh * 64 + ch * 16;
                const uint32_t off = kr * 128 + (((kh * 4 + ch) ^ (kr & 7)) << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }

    // Rmsnorm, interleaved RoPE at seq + token and E4M3 rounding: queries to Qs; on the last rank the block rows
    // to the ring.
    {
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= 8 && (job & 1);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job < njobs) {
            float mul = 1.0f / vsc;
            if (!is_v) {
                const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
                const float pos = (float)(seq + (job < 8 ? jt : bi));
                const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite
                    // reduction keeps the fast sin/cos accurate at positions near 1e5 radians.
                    const float ang = pos * iv[i];
                    const float k = rintf(ang * 0.15915494309189535f);
                    const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                    const float s = __sinf(red), c = __cosf(red);
                    const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                    x[2 * i] = e * c - o * s;
                    x[2 * i + 1] = e * s + o * c;
                }
                mul = job < 8 ? 1.0f : 1.0f / ksc;
            }
            uint2 q8;
            q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
            q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
            if (job < 8) {
                *reinterpret_cast<uint2*>(Qs + (8 * kh + job) * 64 + part * 8) = q8;
            } else {
                // Every cluster rounds block rows 0..jt the same way; only token jt's head-kh half is stored.
                const int rr = n_c + bi;
                if (bi == jt) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc * 128 + kh * 64 + part * 8) = q8;
                *reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((kh * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
                                          (part & 1) * 8) = q8;
            }
        }
    }
    __syncthreads();

    // Warp s: tile s of every stage, the eight query heads of KV head h, as in slide_stream_kernel.
    const int h = kh;
    const int s = warp;
    const float scale = qk_scale * ksc;
    float sig[4];
    {
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        sig[0] = 1.0f / (1.0f + __expf(-g0.x));
        sig[1] = 1.0f / (1.0f + __expf(-g0.y));
        sig[2] = 1.0f / (1.0f + __expf(-g1.x));
        sig[3] = 1.0f / (1.0f + __expf(-g1.y));
    }
    uint32_t qb[4][2];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + (h * 8 + g) * 64);
#pragma unroll
        for (int kq = 0; kq < 4; kq++) {
            const uint32_t w0 = q0[kq * 4 + t];
            qb[kq][0] = e4m3x2_to_h2(w0);
            qb[kq][1] = e4m3x2_to_h2(w0 >> 16);
        }
    }
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t xoff = ((li & 1) * 8 + lr) * 128;
    const uint32_t koff0 = sbase + xoff + (((h * 4 + (li >> 1)) ^ lr) << 4);
    const uint32_t koff1 = sbase + xoff + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[c][e] = 0.f;
    auto step = [&](const int kr, auto masked) {
        constexpr int NU = TR / 16;
        float sc[NU][4];
#pragma unroll
        for (int u = 0; u < NU; u++) {
            uint32_t ka[2][4];
            ldsm4(ka[0], koff0 + (kr + 16 * u) * 128);
            ldsm4(ka[1], koff1 + (kr + 16 * u) * 128);
#pragma unroll
            for (int e = 0; e < 4; e++) sc[u][e] = 0.f;
#pragma unroll
            for (int kq = 0; kq < 4; kq++) {
                const uint32_t* r = ka[kq >> 1] + 2 * (kq & 1);
                const uint32_t a[4] = {e4m3x2_to_h2(r[0]), e4m3x2_to_h2(r[1]), e4m3x2_to_h2(r[0] >> 16), e4m3x2_to_h2(r[1] >> 16)};
                mma_f16(sc[u], a, qb[kq][0], qb[kq][1]);
            }
            if constexpr (decltype(masked)::value) {
                const bool ok0 = kr + 16 * u + g < n_t, ok1 = kr + 16 * u + 8 + g < n_t;
                sc[u][0] = ok0 ? sc[u][0] : -INFINITY;
                sc[u][1] = ok0 ? sc[u][1] : -INFINITY;
                sc[u][2] = ok1 ? sc[u][2] : -INFINITY;
                sc[u][3] = ok1 ? sc[u][3] : -INFINITY;
            }
        }
        float alpha[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float mx = -INFINITY;
#pragma unroll
            for (int u = 0; u < NU; u++) mx = fmaxf(mx, fmaxf(sc[u][j], sc[u][2 + j]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const float mnew = fmaxf(m[j], mx * scale);
            alpha[j] = exp2f(m[j] - mnew);
            m[j] = mnew;
            float sum = 0.f;
#pragma unroll
            for (int u = 0; u < NU; u++) {
                sc[u][j] = exp2f(fmaf(sc[u][j], scale, -mnew));
                sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, -mnew));
                sum += sc[u][j] + sc[u][2 + j];
            }
            l[j] = l[j] * alpha[j] + sum;
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            o[c][0] *= alpha[0];
            o[c][1] *= alpha[1];
            o[c][2] *= alpha[0];
            o[c][3] *= alpha[1];
        }
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const uint32_t b0 = movtrans(pack_h2(sc[u][0], sc[u][1])), b1 = movtrans(pack_h2(sc[u][2], sc[u][3]));
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                uint32_t va[4];
                ldsm4t(va, (jj ? koff1 : koff0) + S::OFF_V + (kr + 16 * u) * 128);
#pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    const uint32_t lo8 = va[2 * cc], hi8 = va[2 * cc + 1];
                    const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
                                           e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
                    mma_f16(o[2 * jj + cc], a, b0, b1);
                }
            }
        }
    };
#pragma unroll
    for (int i = 0; i < NST; i++) {
        if constexpr (NST == 1) cp_wait<0>();
        else if (NST - 1 - i >= 3) cp_wait<3>();
        else if (NST - 1 - i == 2) cp_wait<2>();
        else if (NST - 1 - i == 1) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();
        const int kr = i * SR + s * TR;
        if (s < NW) {
            if (kr + TR <= n_t) step(kr, std::false_type{});
            else if (kr < n_t) step(kr, std::true_type{});
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 4);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 8);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 16);
    }

    // Local row R = 2t + j goes to rank R % C as record (R / C) * NREC + rank * NW + s.
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (s < NW) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int R = 2 * t + j;
            const int own = R % C;
            const int rec = (R / C) * NREC + rank * NW + s;
            const uint32_t rbar = mapa(bar, own);
            const uint32_t ro = mapa(sbase + S::OFF_RO + rec * 256 + 8 * g, own);
#pragma unroll
            for (int c = 0; c < 4; c++) push2(ro + 64 * c, o[c][j], o[c][2 + j], rbar);
            if (g == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, own), m[j], l[j], rbar);
        }
    }
    if (!owner) {
        return;
    }

    // Each owned slot's NREC records: the slot's lanes share the max and group sg of the slot's GPS groups sums
    // records sg + GPS k. Groups 2w and 2w + 1 are the halves of warp w and fold by shuffle; each half of the slot's
    // first warp sums half of the slot's WPS warp partials, the halves fold again, and the sg-0 lanes rmsnorm and gate.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int sv = mslot < owned ? mslot : 0;
    const float2* Rs = Rml + sv * NREC;
    const float* Os = Ro + sv * NREC * 64;
    constexpr int NK = (NREC + 15) / 16, NG = (NREC + GPS - 1) / GPS;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < NK; k++)
        if (qd + 16 * k < NREC) M = fmaxf(M, Rs[qd + 16 * k].x);
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
    float ls = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < NG; k++) {
        const int rec = sg + GPS * k;
        if (rec < NREC) {
            const float2 ml = Rs[rec];
            const float w = exp2f(ml.x - M);
            ls += w * ml.y;
            const float4 v = *reinterpret_cast<const float4*>(Os + rec * 64 + 4 * qd);
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
    }
    float4* gpart = reinterpret_cast<float4*>(smem + S::OFF_PART);
    float* lpart = reinterpret_cast<float*>(smem + S::OFF_PART + 128 * 16);
    constexpr int WPS = 8 / SLOTS, HW = WPS / 2;
    auto fold = [&]() {
        acc.x += __shfl_xor_sync(0xffffffffu, acc.x, 16);
        acc.y += __shfl_xor_sync(0xffffffffu, acc.y, 16);
        acc.z += __shfl_xor_sync(0xffffffffu, acc.z, 16);
        acc.w += __shfl_xor_sync(0xffffffffu, acc.w, 16);
        ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    };
    fold();
    if (lane < 16) {
        gpart[warp * 16 + qd] = acc;
        lpart[warp * 16 + qd] = ls;
    }
    __syncthreads();
    if (warp % WPS == 0 && mslot < owned) {
        const int w0 = warp + (lane >> 4) * HW;
        acc = gpart[w0 * 16 + qd];
        ls = lpart[w0 * 16 + qd];
#pragma unroll
        for (int k = 1; k < HW; k++) {
            const float4 v = gpart[(w0 + k) * 16 + qd];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            ls += lpart[(w0 + k) * 16 + qd];
        }
        fold();
    }
    if (sg == 0 && mslot < owned) {
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
        *reinterpret_cast<uint2*>(out + (int64_t)row * 1024 + mrow * 64 + qd * 4) = pk;
    }
}

// PAD: dynamic shared memory requested at launch (the kernel ignores the excess); above half of the SM's 228 KB it
// forces one CTA per SM.
template <int C, int NW, int TR, int MINB, int PAD>
cudaLaunchConfig_t headvt_config(int batch, cudaStream_t stream, cudaLaunchAttribute* attr) {
    constexpr int SMEM = HeadVtShape<C, NW, TR>::SMEM > PAD ? HeadVtShape<C, NW, TR>::SMEM : PAD;
    auto kern = slide_headvt_kernel<C, NW, TR, MINB>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * 16 * C, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

template <int C, int NW, int TR, int MINB, int PAD>
int headvt_clusters() {
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = headvt_config<C, NW, TR, MINB, PAD>(1, nullptr, attr);
    int n = 0;
    cudaOccupancyMaxActiveClusters(&n, slide_headvt_kernel<C, NW, TR, MINB>, &cfg);
    return n;
}

template <int C, int NW, int TR, int MINB, int PAD>
void launch_headvt(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                 void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                 int batch, cudaStream_t stream) {
    auto kern = slide_headvt_kernel<C, NW, TR, MINB>;
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = headvt_config<C, NW, TR, MINB, PAD>(batch, stream, attr);
    if (g_pdl) {
        attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                         (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_headvt launch failed: ") + cudaGetErrorString(err));
    }
}


// Swap-AB E4M3 warpgroup tile (TC_DECODE_BLOCK's qk_swapab, store_pt8, vt_frag and pv_swapab8) for the batch-1
// head-split sliding kernels: S^T [64 keys, 8 rows] as m64n8k32 e4m3 from the ring's K rows at byte h * 64 and a
// K-major 128B-swizzle Q tile, P^T as E4M3, and V^T A fragments straight from LDSM.T + PRMT for an RS e4m3 PV.
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void wgmma_e4m3_n8(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_e4m3_n8_rs(float* d, const uint32_t* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
// P^T as E4M3 [8 rows][64 key slots], K-major 128B swizzle (bytes 0..63 of each row), as TC_DECODE_BLOCK's store_pt8
// lays it out but with one 32-bit store per thread: lanes g and g ^ 1 hold slots 4j + {0, 2} and 4j + {1, 3} of rows
// 2t and 2t + 1; after one exchange the even lane stores row 2t's four slots and the odd lane row 2t + 1's.
__device__ __forceinline__ void store_pt8w(uint32_t pt, const float* p, int warp, int lane) {
    const int g = lane >> 2;
    const uint32_t x = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p[0], p[1]), __NV_SATFINITE, __NV_E4M3) |
                       ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p[2], p[3]), __NV_SATFINITE, __NV_E4M3) << 16);
    const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 4);
    const uint32_t w = (g & 1) ? prmt(y, x, 0x7351) : prmt(x, y, 0x6240);
    const int c = 2 * (lane & 3) + (g & 1), sb = 16 * warp + 4 * (g >> 1);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(pt + c * 128 + (((sb >> 4) ^ c) << 4) + (sb & 15)), "r"(w) : "memory");
}
// A fragments of V^T (M = 64 d of head h, K = 64 keys as two k32 steps) from the raw V rows at vst (64 keys x 128 B,
// 128B swizzle): M slot 16 w + g is d = 16 w + 2 g and slot 16 w + g + 8 is d = 16 w + 2 g + 1.
__device__ __forceinline__ void vt_frag(uint32_t* a, uint32_t vst, int h, int warp, int lane) {
    const int ri = lane & 7;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        const int key = 32 * kk + lane;
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vst + key * 128 + (((4 * h + warp) ^ ri) << 4)));
        a[4 * kk] = prmt(r0, r1, 0x6420);
        a[4 * kk + 1] = prmt(r0, r1, 0x7531);
        a[4 * kk + 2] = prmt(r2, r3, 0x6420);
        a[4 * kk + 3] = prmt(r2, r3, 0x7531);
    }
}
constexpr float PSHIFT = 6.f;
// Piecewise-linear 2^x as E4M3 bytes: y = sat((x + 7) / 16), then one f16x2 FMA y * 128 + 1536 leaves rne(8 (x + 7))
// in the low byte of each half, which read as E4M3 is 2^floor(x) (1 + frac x) on the 1/8 grid (0 below x = -7).
// a = sl / 16 and c = (7 - ref) / 16 per row; lh sums the bytes as f16 bits (byte << 7 is P / 256) for rows (0, 1).
__device__ __forceinline__ uint32_t lin_e4m3x4(const float* s, float a, float c0, float c1, uint32_t& lh) {
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; i++) asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(y[i]) : "f"(s[i]), "f"(a), "f"(i & 1 ? c1 : c0));
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h0) : "f"(y[1]), "f"(y[0]));
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h1) : "f"(y[3]), "f"(y[2]));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(h0) : "r"(h0), "r"(0x58005800u), "r"(0x66006600u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(h1) : "r"(h1), "r"(0x58005800u), "r"(0x66006600u));
    asm("add.rn.f16x2 %0, %0, %1;" : "+r"(lh) : "r"((h0 << 7) & 0x7F807F80u));
    asm("add.rn.f16x2 %0, %0, %1;" : "+r"(lh) : "r"((h1 << 7) & 0x7F807F80u));
    return prmt(h0, h1, 0x6420);
}
__device__ __forceinline__ void lin_l(uint32_t lh, float& l0, float& l1) {
    asm("{\n.reg .f16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}" : "=f"(l0), "=f"(l1) : "r"(lh));
    l0 *= 256.f;
    l1 *= 256.f;
}
// 2^d for an integral d <= 0 (0 below -126), from the exponent bits.
__device__ __forceinline__ float pow2i(float d) {
    const float t = fmaxf(d, -127.f) + 12582912.f;
    return __int_as_float((__float_as_int(t) << 23) + (127 << 23));
}
// FP32 scores: the QK accumulates in f32 and each pair is rounded after the wait to the f16 tile the softmax reads,
// register r holding elements (2r, 2r + 1) of the f32 layout. The first k-step writes the accumulator without reading
// it (scale-d 0), so no ordinary instruction defines a wgmma register inside the consumer branch (a zero fill there
// makes ptxas serialize every wgmma, C7520).
__device__ __forceinline__ void wgmma_e4m3_n16_f(float* d, uint64_t da, uint64_t db, int acc) {
    if (acc == 0)
        asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 0, 1, 1;\n"
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
                     : "l"(da), "l"(db));
    else
        asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1;\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                     : "l"(da), "l"(db));
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t h2of(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ float2 f2ofh(uint32_t v) {
    float2 r;
    asm("{\n.reg .f16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}" : "=f"(r.x), "=f"(r.y) : "r"(v));
    return r;
}
// The piecewise-linear E4M3 bytes of two f16 score pairs (h0: keys g, h1: keys g + 8; each pair rows 0, 1): one HFMA2
// v = s * f16(8 sl) + (1592 - 8 ref) = 1536 + 8 (x + 7), exact in f16 for an integral ref, whose low byte is the
// E4M3 code; the max with 1536 zeroes x < -7 and the -inf masks. lh sums the bytes as f16 bits (P / 256).
__device__ __forceinline__ uint32_t lin_h4(uint32_t h0, uint32_t h1, uint32_t a2, uint32_t c2, uint32_t& lh) {
    h0 = hmax2u(hfma2u(h0, a2, c2), 0x66006600u);
    h1 = hmax2u(hfma2u(h1, a2, c2), 0x66006600u);
    asm("add.rn.f16x2 %0, %0, %1;" : "+r"(lh) : "r"((h0 << 7) & 0x7F807F80u));
    asm("add.rn.f16x2 %0, %0, %1;" : "+r"(lh) : "r"((h1 << 7) & 0x7F807F80u));
    return prmt(h0, h1, 0x6420);
}
// lin_h4 without the row sums, for kernels whose output reaches only the gated RMS norm.
__device__ __forceinline__ uint32_t lin_h4n(uint32_t h0, uint32_t h1, uint32_t a2, uint32_t c2) {
    h0 = hmax2u(hfma2u(h0, a2, c2), 0x66006600u);
    h1 = hmax2u(hfma2u(h1, a2, c2), 0x66006600u);
    return prmt(h0, h1, 0x6420);
}
// store_pt8w's layout for a word already holding the four E4M3 bytes of p[0..3].
// vt_frag with lane L addressing key (L & 16) + ((L >> 1) & 3) + 4 ((L >> 3) & 1) + 8 (L & 1), so k slot 4t + i of
// each 16-key group holds key t + 8 (i & 1) + 4 (i >> 1); V rows swizzled chunk ^ (row & 7) ^ ((row >> 1) & 4).
__device__ __forceinline__ void vt_frag_pb(uint32_t* a, uint32_t vst, int h, int warp, int lane) {
  const int kl = (lane & 16) | ((lane >> 1) & 3) | ((lane & 8) >> 1) | ((lane & 1) << 3);
  const int ri = (kl & 7) ^ ((kl >> 1) & 4);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vst + (32 * kk + kl) * 128 + (((4 * h + warp) ^ ri) << 4)));
    a[4 * kk] = prmt(r0, r1, 0x6420);
    a[4 * kk + 1] = prmt(r0, r1, 0x7531);
    a[4 * kk + 2] = prmt(r2, r3, 0x6420);
    a[4 * kk + 3] = prmt(r2, r3, 0x7531);
  }
}
// The linear E4M3 bytes of keys g and g + 8 (h0, h1; rows 2t, 2t + 1 in each) stored in vt_frag_pb's slot order:
// slots s and s + 1 of the warp's 16-key group, s = 4 (g & 3) + 2 (g >> 2), one u16 per query row, no lane exchange.
__device__ __forceinline__ void store_pt8p(uint32_t pt, uint32_t h0, uint32_t h1, uint32_t a2, uint32_t c2, int warp, int lane) {
    h0 = hmax2u(hfma2u(h0, a2, c2), 0x66006600u);
    h1 = hmax2u(hfma2u(h1, a2, c2), 0x66006600u);
    const int g = lane >> 2, n = 2 * (lane & 3), sl = 4 * (g & 3) + 2 * (g >> 2);
    asm volatile("st.shared.u16 [%0], %1;" :: "r"(pt + n * 128 + ((warp ^ n) << 4) + sl), "h"((unsigned short)prmt(h0, h1, 0x40)) : "memory");
    asm volatile("st.shared.u16 [%0], %1;" :: "r"(pt + (n + 1) * 128 + ((warp ^ (n + 1)) << 4) + sl), "h"((unsigned short)prmt(h0, h1, 0x62)) : "memory");
}
__device__ __forceinline__ void store_pt8x(uint32_t pt, uint32_t x, int warp, int lane) {
    const int g = lane >> 2;
    const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 4);
    const uint32_t w = (g & 1) ? prmt(y, x, 0x7351) : prmt(x, y, 0x6240);
    const int c = 2 * (lane & 3) + (g & 1), sb = 16 * warp + 4 * (g >> 1);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(pt + c * 128 + (((sb >> 4) ^ c) << 4) + (sb & 15)), "r"(w) : "memory");
}



// Flat request slices and last-arriver reduction: our own implementation, preserving the parent's numerical path.
// DSMEM waits stay within guaranteed-progress CUDA clusters; inter-cluster reduction uses last-arriver tickets.
template <int C, int NS, int TR, int RC=1, bool ALIAS=false, bool LOCAL=false, bool TWOBUF=false, bool WHOLE=false>
struct FlatShape {
    static constexpr int PN=LOCAL?1:NS;
    static constexpr int W = 2048, ROWS = 16, SR = NS * TR;
    static constexpr int PER = (W + C - 1) / C;
    static constexpr int NST = (PER + SR - 1) / SR;
    static constexpr int KV_ST = (TWOBUF && !WHOLE) ? 1 : NST;
    static constexpr int OFF_V = KV_ST * SR * 128;
    static constexpr int OFF_Q = 2 * OFF_V;
    static constexpr int OFF_N = OFF_Q + 1024;
    static constexpr int OFF_RO = ALIAS ? 0 : OFF_N + 256;
    static constexpr int RS_F = (ALIAS || TWOBUF) ? 64 : 68;
    static constexpr int OFF_RML = ALIAS ? OFF_N + 256 : OFF_RO + RC * PN * 16 * RS_F * 4;
    static constexpr int OFF_BAR = OFF_RML + (ALIAS ? 1 : RC) * PN * 16 * 8;
    static constexpr int SMEM = OFF_BAR + 16;
};

// Raw ldmatrix QK layout reuses our own full-decode implementation recorded at candidates.md:363-364.
__device__ __forceinline__ void e72_mma_fp8(float* acc,const uint32_t* key,uint32_t qlo,uint32_t qhi) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(key[0]), "r"(key[1]), "r"(key[2]), "r"(key[3]), "r"(qlo), "r"(qhi));
}
// Piecewise-linear 2^x for the flat decode slices, as f16 P: for x = s scale - m <= 0 the f16 bits of the linear 2^x
// are 1024 (x + 15) (exponent and ten mantissa bits), taken as the low half of the f32 1.5 * 2^23 + 16384 sat((x + 15)
// / 16); keys under 2^-15 and masked keys get +0. No MUFU and no cvt; the row sums add the f16 values themselves.
__device__ __forceinline__ uint32_t dlin_bits(float s, float a, float c) {
    float y, z;
    asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(s), "f"(a), "f"(c));
    asm("fma.rn.f32 %0, %1, 16384.0, 0f4B400000;" : "=f"(z) : "f"(y));
    return __float_as_uint(z);
}
// P words of one tile into sc[u][0] (keys g) and sc[u][2] (keys g + 8) as (query 2t, query 2t + 1) f16 pairs, and
// their row sums.
template <int NU>
__device__ __forceinline__ float2 dlin_tile(float sc[][4], float scale, const float* mn) {
    const float a = scale * 0.0625f, c[2] = {(15.f - mn[0]) * 0.0625f, (15.f - mn[1]) * 0.0625f};
    __half2 hs = __float2half2_rn(0.f);
#pragma unroll
    for (int u = 0; u < NU; u++) {
        const uint32_t w0 = __byte_perm(dlin_bits(sc[u][0], a, c[0]), dlin_bits(sc[u][1], a, c[1]), 0x5410);
        const uint32_t w1 = __byte_perm(dlin_bits(sc[u][2], a, c[0]), dlin_bits(sc[u][3], a, c[1]), 0x5410);
        hs = __hadd2(hs, __hadd2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&w1)));
        sc[u][0] = __uint_as_float(w0);
        sc[u][2] = __uint_as_float(w1);
    }
    return __half22float2(hs);
}
__device__ __forceinline__ uint32_t h2x2_to_e4m3x4(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\nmov.b32 %0, {lo, hi};\n}"
        : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// TAIL 1048576: PV on E4M3 m16n8k32 MMAs with P at 2^PS8 above the running max.
// TAIL: 65536 lands the final V base addresses and 131072 the DSMEM publication destinations before the final V
// wait; 262144 runs the first tile's normalization with both query columns interleaved and the exact zero-state
// update where no new-key contribution precedes it.
template <int C, int NS, int TR, int MINB, int MERGEMODE, int TAIL=0>
__global__ void __launch_bounds__(64 * NS, MINB) flat_slide_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale, float* __restrict__ parts, float2* __restrict__ mls, unsigned* __restrict__ tickets) {
    constexpr int CL=(MERGEMODE&32768)?C:(MERGEMODE&512)?4:(MERGEMODE&256)?2:1, GC=C/CL;
    using S = FlatShape<C, NS, TR, (MERGEMODE&1024)?CL:1, (MERGEMODE&524288)!=0, (MERGEMODE&16777216)!=0, ((MERGEMODE&32768)!=0 && !(MERGEMODE&524288) && (MERGEMODE&1048576)!=0), (C==16 && NS==1 && (MINB==7 || MINB==8))>;
    constexpr bool TWO_BUF=(MERGEMODE&32768)!=0 && !(MERGEMODE&524288) && (MERGEMODE&1048576)!=0;
    constexpr bool WHOLE=C==16 && NS==1 && (MINB==7 || MINB==8);
    constexpr bool FAST_ADDR=(MERGEMODE&32768)!=0 && (MERGEMODE&256)!=0;
    constexpr bool EARLY_K1=TWO_BUF && !WHOLE && (MERGEMODE&33554432)!=0;
    constexpr bool EARLY_V1=TWO_BUF && !WHOLE && (MERGEMODE&8388608)!=0;
    constexpr bool CONTIG_32=TWO_BUF && (MERGEMODE&128)!=0;
    constexpr bool DIST_Q=TWO_BUF && (MERGEMODE&67108864)!=0;
    constexpr bool EARLY_GATE=TWO_BUF && (MERGEMODE&65536)!=0;
    constexpr bool TREE_MERGE=(MERGEMODE<0);
    constexpr bool PV8=(TAIL&1048576)!=0;
    constexpr float PS8=PV8?8.f:0.f;
    constexpr bool DLB=NS_DLINB && !PV8;
    constexpr bool WIDE_FOLD=C==16 && NS==1 && (MINB==6 || MINB==7 || MINB==8);
    constexpr bool LOCAL_FOLD=(MERGEMODE&16777216)!=0;
    // The direct-owner cluster merge feeds the gated RMS norm alone, which cancels the softmax denominator: no row
    // sums are reduced or sent, and the merge folds vsc into eps.
    constexpr bool NOL=(MERGEMODE&32768)!=0 && !(MERGEMODE&262144) && !LOCAL_FOLD;
    constexpr int PN=LOCAL_FOLD?1:NS;
    static_assert(!LOCAL_FOLD || ((MERGEMODE&32768) && NS==4 && C==8
                  && !(MERGEMODE&(524288|1024))), "local fold requires direct C8 NS4 without alias or leader");
    static_assert(!LOCAL_FOLD || S::OFF_V>=NS*16*(68*4+8),
                  "consumed K storage must hold local O and m/l scratch");
    constexpr bool RO_ALIAS=(MERGEMODE&524288)!=0;
    constexpr int RS=(RO_ALIAS||TWO_BUF)?64:68;
    constexpr bool RO_PAD=RO_ALIAS && (MERGEMODE&1048576)!=0;
    static_assert(!RO_PAD || RO_ALIAS,"padded split records require first-stage aliasing");
    static_assert(!RO_PAD || S::SR*128>=NS*16*34*4,"each first stage must hold padded half-records");
    static_assert(!RO_ALIAS || ((MERGEMODE&32768) && (MERGEMODE&2048) && !(MERGEMODE&1024)
                  && NS==4 && (TR==32 || TR==64)), "alias requires direct NS4/TR32-or64 K/V pipeline");
    static_assert(!RO_ALIAS || S::SR*128>=NS*16*64*4,
                  "the first K stage must hold every received O record");
    constexpr int VT = 0, ST = S::NST + 1;
    constexpr bool PIPEKV = (MERGEMODE & 2048) != 0;
    constexpr bool STAGGER=(!WHOLE || MINB==8) && (MERGEMODE&536870912)!=0;
    constexpr bool PV_PUSH=(MERGEMODE&32768) && (MERGEMODE&32);
    static_assert(!PV_PUSH || (((C==8 && NS==2)||(C==16 && NS==1)) && TR==64 && S::NST==2 && PIPEKV
                  && !RO_ALIAS && !LOCAL_FOLD && !(MERGEMODE&1024)),
                  "PV fragment push requires direct C8 NS2 TR64 nonaliased two-stage PIPEKV");
    static_assert(!(MERGEMODE&16) || STAGGER,"first-K query overlap requires stagger");
    constexpr bool LOOKAHEAD=!TWO_BUF && (MERGEMODE&8388608)!=0;
    static_assert(!STAGGER || (PIPEKV && S::NST==2 && !LOOKAHEAD), "stagger uses two interleaved K/V stages");
    static_assert(!LOOKAHEAD || (PIPEKV && S::NST==2 && !RO_ALIAS), "two-tile lookahead needs two nonaliased stages");
    static_assert(!PIPEKV || S::NST <= 4, "K/V pipeline needs at most eight async groups");
    // PR rows per pass of the 8-lane row groups.
    constexpr int PR = 8 * NS;
    constexpr int W = S::W, ROWS = S::ROWS, SR = S::SR, NST = S::NST, RPT = SR / PR;
    constexpr int NT = TR / 8, KS = TR / 16;
    constexpr int JOBS = VT ? ROWS + 32 : ROWS + 4;
    // Block rows are written once before the loop, so no ring slot may be reused.
    static_assert(VT == 0 || ST >= NST);
    constexpr int JIT = (JOBS + PR - 1) / PR;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    auto ro_offset = [&](const int rec,const int dim) {
        if constexpr(RO_PAD) return (dim>=32?S::OFF_V:0)+(rec*34+(dim&31))*4;
        else return S::OFF_RO+(rec*RS+dim)*4;
    };
    auto ro_ptr = [&](const int rec,const int dim) {
        return reinterpret_cast<float*>(smem+ro_offset(rec,dim));
    };
    auto ro_shared = [&](const int rec,const int dim) {
        return sbase+ro_offset(rec,dim);
    };
    auto ro_load2 = [&](const int rec,const int dim) {
        if constexpr(RO_PAD) {
            float2 v;
            asm volatile("ld.shared.v2.f32 {%0,%1},[%2];"
                         :"=f"(v.x),"=f"(v.y):"r"(ro_shared(rec,dim)));
            return v;
        } else return *reinterpret_cast<const float2*>(Ro+rec*RS+dim);
    };
    auto ro_load4 = [&](const int rec,const int dim) {
        if constexpr(RO_PAD) {
            // A 34-float record stride guarantees eight-byte, not sixteen-byte, alignment.
            const float2 lo=ro_load2(rec,dim),hi=ro_load2(rec,dim+2);
            return make_float4(lo.x,lo.y,hi.x,hi.y);
        } else return *reinterpret_cast<const float4*>(Ro+rec*RS+dim);
    };



    const int rank = (MERGEMODE & 8) ? blockIdx.y : blockIdx.x % C;
    // r: the qkv, cache_loc and output row; b: the request; jt: the block token.
    const int r = (MERGEMODE & 8) ? blockIdx.x : blockIdx.x / C;
    const int b = VT ? r >> 3 : r;
    const int jt = VT ? r & 7 : 0;
    const int nblk = jt + 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;
    const int cr=rank%CL;

    if constexpr ((MERGEMODE & 64) && !(MERGEMODE & 32768)) if(tid==0) asm volatile("prefetch.global.L2 [%0];"::"l"(tickets+b*((!(MERGEMODE&32768)&&(MERGEMODE&2))?32:1)):"memory");
    float ksc,vsc;
    float4 inv;
    const int njobs = last ? (VT ? ROWS + 4 * nblk : JOBS) : ROWS;
    uint4 raw[JIT];
    int64_t loc[JIT];
    constexpr int GATE_ROUNDS = 16 / (4 * NS);
    uint2 gate_raw[GATE_ROUNDS];
    constexpr int WF_OWN=16/CL, WF_ROUNDS=(WF_OWN+2*NS-1)/(2*NS);
    uint32_t warp_gate[WF_ROUNDS];
    float iv_lane = 0.f;
    uint32_t q_raw32 = 0, k_raw32 = 0, v_raw32 = 0;
    uint32_t wide_k[2], wide_v[2];
    int64_t loc0 = 0;
    auto load_inputs = [&]() {
        ksc=__ldg(ksp);vsc=__ldg(vsp);
        if constexpr (DIST_Q) {
            iv_lane = __ldg(inv_freq + lane);
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            if constexpr(C==16 && NS==1) {
                if(warp==0) q_raw32=__ldg(reinterpret_cast<const uint32_t*>(qkv+(int64_t)r*2304+cr*64)+lane);
                else if(last) {
#pragma unroll
                    for(int kh=0;kh<2;kh++) {
                        wide_k[kh]=__ldg(reinterpret_cast<const uint32_t*>(qkv+(int64_t)r*2304+1024+kh*64)+lane);
                        wide_v[kh]=__ldg(reinterpret_cast<const uint32_t*>(qkv+(int64_t)r*2304+1152+kh*64)+lane);
                    }
                    loc0=__ldg(cache_loc+r);
                }
                if(tid<16) gate_raw[0]=__ldg(reinterpret_cast<const uint2*>(qkv+(int64_t)b*2304+1280+cr*64)+(tid&15));
            } else {
            if (warp < 2) {
                q_raw32 = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)r * 2304 + (2 * cr + warp) * 64) + lane);
            } else if (last) {
                const int kh = warp - 2;
                k_raw32 = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)r * 2304 + 1024 + kh * 64) + lane);
                v_raw32 = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)r * 2304 + 1152 + kh * 64) + lane);
                loc0 = __ldg(cache_loc + r);
            }
            if (tid < 32) {
                const int R = (tid >> 4) * CL + cr, qd = tid & 15;
                gate_raw[0] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)b * 2304 + 1280 + R * 64) + qd);
            }
            }
            return;
        }
        inv=__ldg(reinterpret_cast<const float4*>(inv_freq) + part);
        // QKV is produced by the previous kernel; retain the PDL wait immediately before its loads.
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll
        for (int it = 0; it < JIT; it++) {
            const int job = (tid >> 3) + PR * it;
            int col, row = r;
            if (job < ROWS) col = job * 64;
            else if (VT) {
                const int kj = job - ROWS, sub = kj & 3;
                row = b * 8 + (kj >> 2);
                col = sub < 2 ? 1024 + sub * 64 : 1152 + (sub - 2) * 64;
            } else if (job < ROWS + 2) col = 1024 + (job - ROWS) * 64;
            else col = 1152 + (job - ROWS - 2) * 64;
            raw[it] = make_uint4(0, 0, 0, 0);
            loc[it] = 0;
            if (job < njobs) {
                raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)row * 2304 + col) + part);
                if (job >= ROWS) loc[it] = __ldg(cache_loc + r);
            }
        }

        static_assert(!(MERGEMODE&262144) || ((MERGEMODE&32768) && !(MERGEMODE&1024)),
                      "warp fold requires distributed direct DSMEM ownership");
        if constexpr(MERGEMODE&262144) {
    #pragma unroll
            for(int wi=0;wi<WF_ROUNDS;wi++) {
                const int ws=(tid>>5)+wi*(2*NS),wr=ws*CL+cr;
                if(ws<WF_OWN)
                    warp_gate[wi]=__ldg(reinterpret_cast<const uint32_t*>(
                        qkv+(int64_t)b*2304+1280+wr*64)+lane);
            }
        }
    #pragma unroll
        for (int it=0;it<GATE_ROUNDS;it++) {
            const int R=(MERGEMODE&32768)?((tid>>4)+it*(4*NS))*CL+cr:(tid>>4)+it*(4*NS),qd=tid&15;
            if(R<16) gate_raw[it]=__ldg(reinterpret_cast<const uint2*>(qkv+(int64_t)b*2304+1280+R*64)+qd);
        }
    };
    int seq = __ldg(seq_lens + b);
    if constexpr(MERGEMODE&4194304) {
        load_inputs();
        // Raw seq and QKV misses can overlap; consume seq only after the input loads are issued.
        asm volatile("" : "+r"(seq) :: "memory");
    }
    const int ncached = min(seq, W - nblk);
    const int per = (ncached + nblk + C - 1) / C;
    const int lo = min(rank * per, ncached);
    const int hi = last ? ncached : min((rank + 1) * per, ncached);
    const int n_c = hi - lo;
    const int n_t = n_c + (VT && last ? nblk : 0);
    const int c0 = seq - ncached + lo;
    const int* pt = page_table + (int64_t)b * pts + c0;
    // Every page-table entry of the slice is loaded up front, raw; stage i's cp.async consumes pg[i].
    int pg[NST][RPT], pg_warp[NST][(RPT+7)/8];
    if constexpr(MERGEMODE&2097152) {
        static_assert((MERGEMODE&131072), "cooperative pages use pair-warp rows");
        if constexpr(FAST_ADDR) {
#pragma unroll
            for(int i=0;i<NST;i++) {
                const int row=CONTIG_32 ? (i*SR + 32*warp + 4*part + (lane>>3)) : (i*SR+(tid>>6)*TR+((tid&63)>>3)+8*part);
                pg_warp[i][0]=(row<n_c)?__ldg(pt+row):0;
            }
        } else {
#pragma unroll
        for(int i=0;i<NST;i++) {
#pragma unroll
            for(int j=0;j<(RPT+7)/8;j++) {
                const int row=i*SR+(warp>>1)*TR+(warp&1)*4+(lane&3)+8*(lane>>2)+64*j;
                pg_warp[i][j]=(lane+32*j<4*RPT && row<n_c)?__ldg(pt+row):0;
            }
        }
        }
    } else {
#pragma unroll
    for (int i = 0; i < NST; i++)
#pragma unroll
        for (int u = 0; u < RPT; u++) {
            const int row = i * SR + ((MERGEMODE&131072)?(tid>>6)*TR+((tid&63)>>3)+8*u:(tid>>3)+PR*u);
            pg[i][u] = row < n_c ? __ldg(pt + row) : 0;
        }

    }
    if constexpr(!(MERGEMODE&4194304)) load_inputs();

    if constexpr(CL>1) {
        const uint32_t bar=sbase+S::OFF_BAR;
        if(tid==0) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar));
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(16*PN*264*((MERGEMODE&1024)?CL:1)));
            if constexpr(DIST_Q) {
                const uint32_t qbar=sbase+S::OFF_BAR+8;
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(qbar));
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 1024;"::"r"(qbar));
            }
            asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
        }
        if constexpr(!RO_ALIAS) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
    }
    // Independent K and V groups let a warp score K while the V rows are still flying.
    constexpr bool HELD_SRC = !TWO_BUF && (MERGEMODE&128)!=0;
    static_assert(!HELD_SRC || (PIPEKV && !LOOKAHEAD),
                  "held addresses require matching K-then-V stage issues");
    int64_t held_src[HELD_SRC?NST:1][RPT];
    auto issue_kv = [&](const int i, auto values) {
        if constexpr (FAST_ADDR && CONTIG_32) {
            const int sub = lane >> 3;
            const int lr_base = 32 * warp + sub;
            const uint8_t* base_ptr = (decltype(values)::value ? vc : kc) + part * 16;
            const uint32_t sb_common = sbase + ((TWO_BUF && !WHOLE) ? 0 : i * SR * 128) + (decltype(values)::value ? S::OFF_V : 0) + lr_base * 128;
            const uint32_t sb0 = sb_common + ((part ^ sub) << 4);
            const uint32_t sb1 = sb_common + ((part ^ sub ^ 4) << 4);
            const int rem = n_c - (i * SR + lr_base);
#pragma unroll
            for (int u = 0; u < RPT; u++) {
                const int nb = (4 * u < rem) ? 16 : 0;
                const int page = __shfl_sync(0xffffffffu, pg_warp[i][0], u, 8);
                const uint8_t* gptr;
                asm("mad.wide.s32 %0, %1, 128, %2;" : "=l"(gptr) : "r"(page), "l"(base_ptr));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(((u & 1) ? sb1 : sb0) + u * 512), "l"(gptr), "r"(nb));
            }
        } else if constexpr (FAST_ADDR) {
            const int lr_base = (MERGEMODE&131072) ? ((tid>>6)*TR+((tid&63)>>3)) : (tid>>3);
            const uint8_t* base_ptr = (decltype(values)::value ? vc : kc) + part * 16;
            const uint32_t sb_stage = sbase + ((TWO_BUF && !WHOLE) ? 0 : i * SR * 128) + (decltype(values)::value ? S::OFF_V : 0) + lr_base * 128 + ((part ^ (lr_base & 7)) << 4);
#pragma unroll
            for (int u = 0; u < RPT; u++) {
                const int lr = lr_base + 8 * u;
                const int nb = i * SR + lr < n_c ? 16 : 0;
                const int page = __shfl_sync(0xffffffffu, pg_warp[i][0], u, 8);
                const uint8_t* gptr;
                asm("mad.wide.s32 %0, %1, 128, %2;" : "=l"(gptr) : "r"(page), "l"(base_ptr));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sb_stage + u * 1024), "l"(gptr), "r"(nb));
            }
        } else {
#pragma unroll
        for (int u = 0; u < RPT; u++) {
            const int lr = (MERGEMODE&131072)?(tid>>6)*TR+((tid&63)>>3)+8*u:(tid>>3)+PR*u;
            const int nb = i * SR + lr < n_c ? 16 : 0;
            int64_t src;
            if constexpr(HELD_SRC && decltype(values)::value) {
                src=held_src[i][u];
            } else {
                src=(int64_t)((MERGEMODE&2097152)?__shfl_sync(0xffffffffu,pg_warp[i][u/8],4*(u%8)+(lane>>3)):pg[i][u]) * 128 + part * 16;
                if constexpr(HELD_SRC) held_src[i][u]=src;
            }
            const uint32_t off = (((TWO_BUF && !WHOLE) ? 0 : i * SR) + lr) * 128 + ((part ^ (lr & 7)) << 4);
            if constexpr(decltype(values)::value)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
            else
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
        }
        }
    };
    // Stage i fills ring slot i % ST; rows past the slice are zero-filled so masked keys never multiply a NaN byte.
    auto issue = [&](const int i) {
#pragma unroll
        for (int u = 0; u < RPT; u++) {
            const int lr = (MERGEMODE&131072)?(tid>>6)*TR+((tid&63)>>3)+8*u:(tid>>3)+PR*u;
            const int nb = i * SR + lr < n_c ? 16 : 0;
            // Block rows are stored directly; no zero-fill may land on them.
            if (VT && i * SR + lr >= n_c && i * SR + lr < n_t) continue;
            const int64_t src = (int64_t)((MERGEMODE&2097152)?__shfl_sync(0xffffffffu,pg_warp[i][u/8],4*(u%8)+(lane>>3)):pg[i][u]) * 128 + part * 16;
            const uint32_t off = ((i % ST) * SR + lr) * 128 + ((part ^ (lr & 7)) << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
        }
    };
#pragma unroll
    for (int i = 0; i < (PIPEKV ? 0 : ST - 1); i++) {
        if (i < NST && i * SR < n_t) issue(i);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    if constexpr(LOOKAHEAD) {
#pragma unroll
        for(int i=0;i<NST;i++) {
            if(i*SR<n_t) issue_kv(i,std::false_type{});
            asm volatile("cp.async.commit_group;":::"memory");
        }
#pragma unroll
        for(int i=0;i<NST;i++) {
            if(i*SR<n_t) issue_kv(i,std::true_type{});
            asm volatile("cp.async.commit_group;":::"memory");
        }
    } else if constexpr(PIPEKV) {
#pragma unroll
        for(int i=0;i<(STAGGER?1:NST);i++) {
            if(i*SR<n_t) issue_kv(i,std::false_type{});
            asm volatile("cp.async.commit_group;\n":::"memory");
    if constexpr(!(MERGEMODE&16)) {
            if(i*SR<n_t) issue_kv(i,std::true_type{});
            asm volatile("cp.async.commit_group;\n":::"memory");
    }
        }
    }

    // Per-head rmsnorm, interleaved RoPE at seq, E4M3 rounding: queries to Qs; on the last rank the new key and
    // value to the cache and to the new-row area. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
    if constexpr (DIST_Q) {
        if constexpr(C==16 && NS==1) {
            auto rounded = [&](uint32_t raw, float mul) {
                const float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
                float ss=f.x*f.x+f.y*f.y;
#pragma unroll
                for(int d=1;d<32;d*=2) ss+=__shfl_xor_sync(0xffffffffu,ss,d);
                const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f), ang=(float)seq*iv_lane;
                const float turns=rintf(ang*0.15915494309189535f);
                const float red=fmaf(turns,1.7484555314695172e-7f,fmaf(-turns,6.2831854820251465f,ang));
                const float sn=__sinf(red),cs=__cosf(red),e=f.x*rn,o=f.y*rn;
                const uint32_t q2=f2_to_e4m3x2((e*cs-o*sn)*mul,(e*sn+o*cs)*mul);
                const uint32_t q4=q2|(__shfl_down_sync(0xffffffffu,q2,1)<<16);
                return make_uint2(__shfl_sync(0xffffffffu,q4,4*part),__shfl_sync(0xffffffffu,q4,4*part+2));
            };
            uint2 qr=make_uint2(0,0);
            if(warp==0) qr=rounded(q_raw32,1.f);
            if(warp==1 && last) {
#pragma unroll
                for(int kh=0;kh<2;kh++) {
                    const uint2 kr=rounded(wide_k[kh],kinv);
                    const float2 vf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wide_v[kh]));
                    const uint32_t v2=f2_to_e4m3x2(vf.x*vinv,vf.y*vinv);
                    const uint32_t v4=v2|(__shfl_down_sync(0xffffffffu,v2,1)<<16);
                    const uint2 vr=make_uint2(__shfl_sync(0xffffffffu,v4,4*part),__shfl_sync(0xffffffffu,v4,4*part+2));
                    if(lane<8) {
                        *reinterpret_cast<uint2*>(kc+loc0*128+kh*64+part*8)=kr;
                        *reinterpret_cast<uint2*>(vc+loc0*128+kh*64+part*8)=vr;
                        *reinterpret_cast<uint2*>(smem+S::OFF_N+kh*64+part*8)=kr;
                        *reinterpret_cast<uint2*>(smem+S::OFF_N+128+kh*64+part*8)=vr;
                    }
                }
            }
            asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
            const uint32_t qbar=sbase+S::OFF_BAR+8;
            if(warp==0) {
                const uint32_t qoff=sbase+S::OFF_Q+cr*64+part*8;
                const int sub=lane>>3;
#pragma unroll
                for(int rr=0;rr<4;rr++) push2(mapa(qoff,4*sub+rr),__uint_as_float(qr.x),__uint_as_float(qr.y),mapa(qbar,4*sub+rr));
            }
            if constexpr((MERGEMODE&1073741824)!=0) {
                if(0<n_t) issue_kv(0,std::true_type{});
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            asm volatile("{.reg .pred p; WIDEQ_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0; @!p bra WIDEQ_%=;}"::"r"(qbar):"memory");
            if(last) __syncthreads();
        } else {
        uint32_t q_lo = 0, q_hi = 0;
        if (warp < 2 || last) {
            const uint32_t raw_w = (warp < 2) ? q_raw32 : k_raw32;
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_w));
            float ss = f.x * f.x + f.y * f.y;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) ss += __shfl_xor_sync(0xffffffffu, ss, d);
            const float r_norm = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
            const float ang = (float)seq * iv_lane;
            const float k_rot = rintf(ang * 0.15915494309189535f);
            const float red = fmaf(k_rot, 1.7484555314695172e-7f, fmaf(-k_rot, 6.2831854820251465f, ang));
            const float sn = __sinf(red), cs = __cosf(red);
            const float e = f.x * r_norm, o_val = f.y * r_norm;
            const float mul = (warp < 2) ? 1.0f : kinv;
            const uint32_t q2 = f2_to_e4m3x2((e * cs - o_val * sn) * mul, (e * sn + o_val * cs) * mul);
            const uint32_t q4 = q2 | (__shfl_down_sync(0xffffffffu, q2, 1) << 16);
            q_lo = __shfl_sync(0xffffffffu, q4, 4 * part);
            q_hi = __shfl_sync(0xffffffffu, q4, 4 * part + 2);
            if (warp >= 2) {
                const int kh = warp - 2;
                if (lane < 8) {
                    const uint2 k8 = make_uint2(q_lo, q_hi);
                    *reinterpret_cast<uint2*>(kc + loc0 * 128 + kh * 64 + part * 8) = k8;
                    *reinterpret_cast<uint2*>(smem + S::OFF_N + kh * 64 + part * 8) = k8;
                }
                const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw32));
                const uint32_t v2 = f2_to_e4m3x2(vf.x * vinv, vf.y * vinv);
                const uint32_t v4 = v2 | (__shfl_down_sync(0xffffffffu, v2, 1) << 16);
                const uint32_t v_lo = __shfl_sync(0xffffffffu, v4, 4 * part);
                const uint32_t v_hi = __shfl_sync(0xffffffffu, v4, 4 * part + 2);
                if (lane < 8) {
                    const uint2 v8 = make_uint2(v_lo, v_hi);
                    *reinterpret_cast<uint2*>(vc + loc0 * 128 + kh * 64 + part * 8) = v8;
                    *reinterpret_cast<uint2*>(smem + S::OFF_N + 128 + kh * 64 + part * 8) = v8;
                }
            }
        }
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (warp < 2) {
            const int q_head = 2 * cr + warp;
            const uint32_t q_off = sbase + S::OFF_Q + q_head * 64 + part * 8;
            const uint32_t qbar = sbase + S::OFF_BAR + 8;
            const int sub = lane >> 3;
            push2(mapa(q_off, 2 * sub),     __uint_as_float(q_lo), __uint_as_float(q_hi), mapa(qbar, 2 * sub));
            push2(mapa(q_off, 2 * sub + 1), __uint_as_float(q_lo), __uint_as_float(q_hi), mapa(qbar, 2 * sub + 1));
        }
        if constexpr ((MERGEMODE & 1073741824) != 0) {
            if (0 < n_t) issue_kv(0, std::true_type{});
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        {
            const uint32_t qbar = sbase + S::OFF_BAR + 8;
            asm volatile("{.reg .pred p; QWAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0; @!p bra QWAIT_%=;}" :: "r"(qbar) : "memory");
        }
        if (last) __syncthreads();
        }
    } else {
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + PR * it;
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const int kj = job - ROWS;
        const bool is_v = VT ? job >= ROWS && (kj & 3) >= 2 : job >= ROWS + 2;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job >= njobs) continue;
        float mul = vinv;
        if (!is_v) {
            const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
            const float pos = (float)(seq + (job < ROWS ? jt : (VT ? kj >> 2 : 0)));
            const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction
                // keeps the fast sin/cos accurate at positions near 1e5 radians.
                const float ang = pos * iv[i];
                const float k = rintf(ang * 0.15915494309189535f);
                const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                const float s = __sinf(red), c = __cosf(red);
                const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                x[2 * i] = e * c - o * s;
                x[2 * i + 1] = e * s + o * c;
            }
            mul = job < ROWS ? 1.0f : kinv;
        }
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        if (job < ROWS) {
            *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
        } else if (VT) {
            // Every cluster rounds block rows 0..jt the same way; only token jt's row is stored.
            const int h = kj & 1, i = kj >> 2, rr = n_c + i;
            if (i == jt) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc[it] * 128 + h * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((h * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
                                      (part & 1) * 8) = q8;
        } else {
            const int h = (job - ROWS) & 1;
            *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc[it] * 128 + h * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(smem + S::OFF_N + (is_v ? 128 : 0) + h * 64 + part * 8) = q8;
        }
    }
    __syncthreads();
    }

    if constexpr(!(MERGEMODE&1073741824)) {
    if constexpr(STAGGER) {
        if constexpr(MERGEMODE&16) {
            if(0<n_t) issue_kv(0,std::true_type{});
            asm volatile("cp.async.commit_group;":::"memory");
        }
        if constexpr(!(MERGEMODE&512)) {
            if(SR<n_t) issue_kv(1,std::false_type{});
            asm volatile("cp.async.commit_group;":::"memory");
        }
        if constexpr(!(MERGEMODE&(256|512))) {
            if(SR<n_t) issue_kv(1,std::true_type{});
            asm volatile("cp.async.commit_group;":::"memory");
        }
    }
    }
    // Warp (h, s): KV head h, tile s of every stage, all eight query heads 8h + n of the group. Swap-AB m16n8k16
    // f16 MMAs on exact E4M3 -> f16 operands with FP32 accumulation: S^T = K Q^T (keys on M, query heads on N)
    // and O^T = V^T P^T (dims on M). QK's k index is permuted so one ldmatrix register gives a k-step's pair of
    // fragments (virtual k 2t + e <-> dim 4t + e, 2t + 8 + e <-> dim 4t + 2 + e per 16-dim chunk). V^T comes
    // from ldmatrix.trans on byte pairs, so M row g of chunk c is dim 16c + 2g and row g + 8 is dim 16c + 2g + 1;
    // P^T's B fragments are the transposed score fragments (movmatrix). Lane (g, t) holds queries 2t + j, with
    // o[c][j] at dim 16c + 2g and o[c][2 + j] at dim 16c + 2g + 1.
    const int h = warp & 1;
    const int s = warp >> 1;
    const float scale = qk_scale * ksc;
    uint32_t qb[4][2];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + (h * 8 + g) * 64);
#pragma unroll
        for (int kq = 0; kq < 4; kq++) {
            const uint32_t w0 = q0[kq * 4 + t];
            if constexpr(MERGEMODE&134217728) {
                qb[kq>>1][kq&1]=w0;
            } else {
            qb[kq][0] = e4m3x2_to_h2(w0);
            qb[kq][1] = e4m3x2_to_h2(w0 >> 16);
            }
        }
    }
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t xoff = ((li & 1) * 8 + lr) * 128;
    const uint32_t koff0 = sbase + xoff + (((h * 4 + (li >> 1)) ^ lr) << 4);
    const uint32_t koff1 = sbase + xoff + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[c][e] = 0.f;
    // m is kept in scaled log2 units; the scale is folded into the exponent's FMA. Cached keys need a mask only
    // past the slice's end.
    constexpr int NU = TR / 16;
    constexpr bool SPLIT_K1=!WHOLE && (MERGEMODE&32768) && (MERGEMODE&8192);
    constexpr bool MID_K1=!WHOLE && (MERGEMODE&32768) && (MERGEMODE&16384);
    static_assert(!SPLIT_K1 || (((C==8 && NS==2)||(C==16 && NS==1)) && TR==64 && NU==4 && NST==2
                  && PIPEKV && STAGGER && (MERGEMODE&512) && (MERGEMODE&16)
                  && (MERGEMODE&131072) && !(MERGEMODE&(1024|4096|524288|16777216)) && !LOOKAHEAD),
                  "split K1 requires direct C8 NS2 TR64 pair-warp deferred K1/V1 first-K pipeline");
    static_assert(!MID_K1 || SPLIT_K1,
                  "mid-score K1 requires direct 8192 and deferred-K1 mode 512");
    auto tile_sync = [&]() {
        if constexpr(MERGEMODE&131072) {
            if constexpr(TWO_BUF || FAST_ADDR) {
                if (tid < 64) asm volatile("bar.sync 1, 64;":::"memory");
                else asm volatile("bar.sync 2, 64;":::"memory");
            } else {
                asm volatile("bar.sync %0, 64;"::"r"(1+(tid>>6)):"memory");
            }
        } else __syncthreads();
    };
    float sc[NU][4];
    uint32_t tail_vbase[2], tail_pro[2], tail_pbar[2];
    auto raw_score = [&](float sc[][4], const int rb, const int kr, auto masked) {
        constexpr bool PRELOAD_K = !TWO_BUF && (MERGEMODE&33554432)!=0;
        uint32_t ktiles[PRELOAD_K?NU:1][2][4];
        if constexpr(PRELOAD_K) {
#pragma unroll
            for(int u=0;u<NU;u++) {
                ldsm4(ktiles[u][0],koff0+(rb+16*u)*128);
                ldsm4(ktiles[u][1],koff1+(rb+16*u)*128);
            }
        }

#pragma unroll
        for (int u = 0; u < NU; u++) {
            auto& ka=ktiles[PRELOAD_K?u:0];
            if constexpr(!PRELOAD_K) {
                ldsm4(ka[0], koff0 + (rb + 16 * u) * 128);
                ldsm4(ka[1], koff1 + (rb + 16 * u) * 128);
            }
            if constexpr (EARLY_K1) {
                if (u == NU - 1 && kr < SR) {
                    tile_sync();
                    if (SR < n_t) issue_kv(1, std::false_type{});
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            }
#pragma unroll
            for (int e = 0; e < 4; e++) sc[u][e] = 0.f;
            if constexpr(MERGEMODE&134217728) {
                e72_mma_fp8(sc[u],ka[0],qb[0][0],qb[0][1]);
                e72_mma_fp8(sc[u],ka[1],qb[1][0],qb[1][1]);
            } else {
#pragma unroll
            for (int kq = 0; kq < 4; kq++) {
                const uint32_t* r = ka[kq >> 1] + 2 * (kq & 1);
                const uint32_t a[4] = {e4m3x2_to_h2(r[0]), e4m3x2_to_h2(r[1]), e4m3x2_to_h2(r[0] >> 16), e4m3x2_to_h2(r[1] >> 16)};
                mma_f16(sc[u], a, qb[kq][0], qb[kq][1]);
            }
            }
            if constexpr (decltype(masked)::value) {
                const bool ok0 = kr + 16 * u + g < n_t, ok1 = kr + 16 * u + 8 + g < n_t;
                sc[u][0] = ok0 ? sc[u][0] : -INFINITY;
                sc[u][1] = ok0 ? sc[u][1] : -INFINITY;
                sc[u][2] = ok1 ? sc[u][2] : -INFINITY;
                sc[u][3] = ok1 ? sc[u][3] : -INFINITY;
            }
            if constexpr(MID_K1 && !TWO_BUF) {
                if(u==1 && rb<SR) {
                    if(SR<n_t) issue_kv(1,std::false_type{});
                    asm volatile("cp.async.commit_group;":::"memory");
                }
            }
        }
    };
    auto normalize_columns = [&](float sc[][4], const bool zero) {
        float mx[2] = {-INFINITY, -INFINITY}, alpha[2], mn[2], sum[2] = {0.f, 0.f};
#pragma unroll
        for (int u = 0; u < NU; u++)
#pragma unroll
            for (int j = 0; j < 2; j++) mx[j] = fmaxf(mx[j], fmaxf(sc[u][j], sc[u][2 + j]));
#pragma unroll
        for (int d = 4; d <= 16; d *= 2)
#pragma unroll
            for (int j = 0; j < 2; j++) mx[j] = fmaxf(mx[j], __shfl_xor_sync(0xffffffffu, mx[j], d));
#pragma unroll
        for (int j = 0; j < 2; j++) {
            mn[j] = fmaxf(zero ? -1e30f : m[j], mx[j] * scale);
            if (!zero) alpha[j] = exp2f(m[j] - mn[j]);
            m[j] = mn[j];
        }
        if constexpr (DLB) {
            const float2 ps = dlin_tile<NU>(sc, scale, mn);
            sum[0] = ps.x; sum[1] = ps.y;
        } else {
#pragma unroll
        for (int u = 0; u < NU; u++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                sc[u][j] = exp2f(fmaf(sc[u][j], scale, (PV8 ? PS8 - mn[j] : -mn[j])));
                sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, (PV8 ? PS8 - mn[j] : -mn[j])));
                sum[j] += sc[u][j] + sc[u][2 + j];
            }
        }
#pragma unroll
        for (int j = 0; j < 2; j++) l[j] = zero ? sum[j] : l[j] * alpha[j] + sum[j];
        if (!zero) {
#pragma unroll
            for (int c = 0; c < 4; c++) {
                o[c][0] *= alpha[0]; o[c][1] *= alpha[1];
                o[c][2] *= alpha[0]; o[c][3] *= alpha[1];
            }
        }
    };
    auto normalize = [&](float sc[][4]) {
        float alpha[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float mx = -INFINITY;
#pragma unroll
            for (int u = 0; u < NU; u++) mx = fmaxf(mx, fmaxf(sc[u][j], sc[u][2 + j]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const float mnew = fmaxf(m[j], mx * scale);
            alpha[j] = exp2f(m[j] - mnew);
            m[j] = mnew;
            if constexpr (!DLB) {
            float sum = 0.f;
#pragma unroll
            for (int u = 0; u < NU; u++) {
                sc[u][j] = exp2f(fmaf(sc[u][j], scale, (PV8 ? PS8 - mnew : -mnew)));
                sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, (PV8 ? PS8 - mnew : -mnew)));
                sum += sc[u][j] + sc[u][2 + j];
            }
            l[j] = l[j] * alpha[j] + sum;
            }
        }
        if constexpr (DLB) {
            const float2 ps = dlin_tile<NU>(sc, scale, m);
            l[0] = l[0] * alpha[0] + ps.x;
            l[1] = l[1] * alpha[1] + ps.y;
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            o[c][0] *= alpha[0];
            o[c][1] *= alpha[1];
            o[c][2] *= alpha[0];
            o[c][3] *= alpha[1];
        }
    };
    auto value_buffer = [&](float sc[][4], const int rb, auto final_tag) {
        constexpr bool FINAL_PATH=!(MERGEMODE&2) || decltype(final_tag)::value;
        uint32_t pv_ro[2],pv_bar[2];
        if constexpr(PV_PUSH && FINAL_PATH && (MERGEMODE&4)) {
            if((MERGEMODE&2) || rb>=SR) {
#pragma unroll
                for(int j=0;j<2;j++) {
                    const int R=h*8+2*t+j,owner=R%CL,rec=(R/CL)*(NS*CL)+cr*NS+s;
                    if constexpr(TAIL&131072) {
                        pv_ro[j]=tail_pro[j];pv_bar[j]=tail_pbar[j];
                    } else {
                        pv_ro[j]=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4,owner);
                        pv_bar[j]=mapa(sbase+S::OFF_BAR,owner);
                    }
                }
            }
        }
        constexpr bool PRELOAD_V = !TWO_BUF && (MERGEMODE&67108864)!=0;
        uint32_t vtiles[PRELOAD_V?NU:1][PRELOAD_V?2:1][4];
        if constexpr(PRELOAD_V) {
#pragma unroll
            for(int u=0;u<NU;u++) {
#pragma unroll
                for(int jj=0;jj<2;jj++) ldsm4t(vtiles[u][jj],(jj?koff1:koff0)+S::OFF_V+(rb+16*u)*128);
            }
        }

        if constexpr(PV8) {
            static_assert(NU%2==0 && !EARLY_V1 && !PRELOAD_V, "E4M3 PV pairs two 16-key steps on the plain V path");
            // k slots 4t + e of step pair (u0, u1) hold keys 2t, 2t + 1, 8 + 2t, 9 + 2t of u0 (slots 16 + 4t + e: u1),
            // the order of movtrans's B pairs and of the 0x6420 / 0x7531 permutes of the ldmatrix.trans V words.
#pragma unroll
            for (int up = 0; up < NU; up += 2) {
                uint32_t pb[2];
#pragma unroll
                for (int k = 0; k < 2; k++)
                    pb[k] = h2x2_to_e4m3x4(movtrans(pack_h2(sc[up + k][0], sc[up + k][1])),
                                           movtrans(pack_h2(sc[up + k][2], sc[up + k][3])));
#pragma unroll
                for (int jj = 0; jj < 2; jj++) {
                    uint32_t va[2][4];
#pragma unroll
                    for (int k = 0; k < 2; k++)
                        ldsm4t(va[k], ((TAIL&65536) && FINAL_PATH) ? tail_vbase[jj]+16*(up+k)*128 : (jj ? koff1 : koff0) + S::OFF_V + (rb + 16 * (up + k)) * 128);
#pragma unroll
                    for (int cc = 0; cc < 2; cc++) {
                        const uint32_t a[4] = {__byte_perm(va[0][2 * cc], va[0][2 * cc + 1], 0x6420u),
                                               __byte_perm(va[0][2 * cc], va[0][2 * cc + 1], 0x7531u),
                                               __byte_perm(va[1][2 * cc], va[1][2 * cc + 1], 0x6420u),
                                               __byte_perm(va[1][2 * cc], va[1][2 * cc + 1], 0x7531u)};
                        e72_mma_fp8(o[2 * jj + cc], a, pb[0], pb[1]);
                        if constexpr(PV_PUSH && FINAL_PATH) {
                            if(((MERGEMODE&2) || rb>=SR) && up==NU-2) {
                                const int oc=2*jj+cc;
#pragma unroll
                                for(int j=0;j<2;j++) {
                                    if constexpr(MERGEMODE&4) {
                                        push2(pv_ro[j]+oc*64,o[oc][j],o[oc][2+j],pv_bar[j]);
                                    } else {
                                    const int R=h*8+2*t+j,owner=R%CL,rec=(R/CL)*(NS*CL)+cr*NS+s;
                                    const uint32_t ro=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4+oc*64,owner);
                                    const uint32_t rbar=mapa(sbase+S::OFF_BAR,owner);
                                    push2(ro,o[oc][j],o[oc][2+j],rbar);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const uint32_t b0 = DLB ? movtrans(__float_as_uint(sc[u][0])) : movtrans(pack_h2(sc[u][0], sc[u][1]));
            const uint32_t b1 = DLB ? movtrans(__float_as_uint(sc[u][2])) : movtrans(pack_h2(sc[u][2], sc[u][3]));
            if constexpr (EARLY_V1 && !FINAL_PATH) {
                if (u == NU - 1) {
                    uint32_t va_last[2][4];
                    ldsm4t(va_last[0], koff0 + S::OFF_V + (rb + 16 * u) * 128);
                    ldsm4t(va_last[1], koff1 + S::OFF_V + (rb + 16 * u) * 128);
                    tile_sync();
                    if (SR < n_t) issue_kv(1, std::true_type{});
                    asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
                    for (int jj = 0; jj < 2; jj++) {
#pragma unroll
                        for (int cc = 0; cc < 2; cc++) {
                            const uint32_t lo8 = va_last[jj][2 * cc], hi8 = va_last[jj][2 * cc + 1];
                            const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
                                                   e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
                            mma_f16(o[2 * jj + cc], a, b0, b1);
                        }
                    }
                    continue;
                }
            }
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                auto& va=vtiles[PRELOAD_V?u:0][PRELOAD_V?jj:0];
                if constexpr(!PRELOAD_V) ldsm4t(va, ((TAIL&65536) && FINAL_PATH) ? tail_vbase[jj]+16*u*128 : (jj ? koff1 : koff0) + S::OFF_V + (rb + 16 * u) * 128);
#pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    const uint32_t lo8 = va[2 * cc], hi8 = va[2 * cc + 1];
                    const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
                                           e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
                    mma_f16(o[2 * jj + cc], a, b0, b1);
                    if constexpr(PV_PUSH && FINAL_PATH) {
                        if(((MERGEMODE&2) || rb>=SR) && u==NU-1) {
                            const int oc=2*jj+cc;
#pragma unroll
                            for(int j=0;j<2;j++) {
                                if constexpr(MERGEMODE&4) {
                                    push2(pv_ro[j]+oc*64,o[oc][j],o[oc][2+j],pv_bar[j]);
                                } else {
                                const int R=h*8+2*t+j,owner=R%CL,rec=(R/CL)*(NS*CL)+cr*NS+s;
                                const uint32_t ro=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4+oc*64,owner);
                                const uint32_t rbar=mapa(sbase+S::OFF_BAR,owner);
                                push2(ro,o[oc][j],o[oc][2+j],rbar);
                                }
                            }
                        }
                    }
                }
            }
        }
        }
    };
    auto score = [&](const int rb, const int kr, auto masked) {
        raw_score(sc,rb,kr,masked); normalize(sc);
    };
    auto value = [&](const int rb) { value_buffer(sc,rb,std::false_type{}); };
    auto value_final = [&](const int rb) { value_buffer(sc,rb,std::true_type{}); };
    auto step = [&](const int rb, const int kr, auto masked) {
        score(rb,kr,masked);
        value(rb);
    };
    if (!VT && last && s == 0) {
        // The new key: each query's score from its eight lanes, then one online-softmax update.
        const uint8_t* kn = smem + S::OFF_N + h * 64;
        const uint8_t* vn = kn + 128;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const uint8_t* qr = Qs + (h * 8 + 2 * t + j) * 64;
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t qh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(qr + 16 * c + 2 * g));
                const uint32_t kh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(kn + 16 * c + 2 * g));
                const float2 qf2 = __half22float2(*reinterpret_cast<const __half2*>(&qh));
                const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kh));
                dot = fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y, dot));
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            const float mnew = fmaxf(m[j], dot * scale);
            const float alpha = exp2f(m[j] - mnew);
            const float p = exp2f(fmaf(dot, scale, (PV8 ? PS8 - mnew : -mnew)));
            m[j] = mnew;
            l[j] = l[j] * alpha + (g == 0 ? p : 0.f);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t vh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(vn + 16 * c + 2 * g));
                const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
                o[c][j] = fmaf(o[c][j], alpha, p * vf.x);
                o[c][2 + j] = fmaf(o[c][2 + j], alpha, p * vf.y);
            }
        }
    }
    if constexpr((MERGEMODE&1073741824) && !DIST_Q) {
    if constexpr(STAGGER) {
        if constexpr(MERGEMODE&16) {
            if(0<n_t) issue_kv(0,std::true_type{});
            asm volatile("cp.async.commit_group;":::"memory");
        }
        if constexpr(!(MERGEMODE&512)) {
            if(SR<n_t) issue_kv(1,std::false_type{});
            asm volatile("cp.async.commit_group;":::"memory");
        }
        if constexpr(!(MERGEMODE&(256|512))) {
            if(SR<n_t) issue_kv(1,std::true_type{});
            asm volatile("cp.async.commit_group;":::"memory");
        }
    }
    }
    // Every thread waits once, even when its cached tiles are empty.
    if constexpr(PV_PUSH && !DIST_Q) asm volatile("barrier.cluster.wait.aligned;":::"memory");
    if constexpr(LOOKAHEAD) {
        float hold0[NU][4],hold1[NU][4];
        const int kr0=s*TR,kr1=SR+s*TR;
        asm volatile("cp.async.wait_group 3;":::"memory");tile_sync();
        if(kr0+TR<=n_t) raw_score(hold0,kr0,kr0,std::false_type{});
        else if(kr0<n_t) raw_score(hold0,kr0,kr0,std::true_type{});
        if(kr0<n_t) normalize(hold0);
        asm volatile("cp.async.wait_group 2;":::"memory");tile_sync();
        if(kr1+TR<=n_t) raw_score(hold1,kr1,kr1,std::false_type{});
        else if(kr1<n_t) raw_score(hold1,kr1,kr1,std::true_type{});
        asm volatile("cp.async.wait_group 1;":::"memory");tile_sync();
        if(kr0<n_t) value_buffer(hold0,kr0,std::false_type{});
        if(kr1<n_t) normalize(hold1);
        asm volatile("cp.async.wait_group 0;":::"memory");tile_sync();
        if(kr1<n_t) value_buffer(hold1,kr1,std::false_type{});
    } else if constexpr(PIPEKV) {
        // Integral-constant stages keep every PTX wait count an immediate.
        auto pipeline_stage = [&](auto stage_index) {
            constexpr int i=decltype(stage_index)::value;
            if constexpr(i<NST) {
                constexpr int prior_groups=WHOLE?((MINB==8 && i==0)?1:2*(NST-i)-1):(i==0 && (MERGEMODE&512))?1:(i==0 && (MERGEMODE&256))?2:2*(NST-i)-1;
                asm volatile("cp.async.wait_group %0;\n"::"n"(prior_groups):"memory");
                tile_sync();
                if constexpr(WHOLE && MINB==8 && i==0) {
                    if(SR<n_t) issue_kv(1,std::false_type{});
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                const int kr=i*SR+s*TR;
                const int rb=(TWO_BUF&&!WHOLE)?(s*TR):kr;
                if constexpr(i==0 && TWO_BUF && !WHOLE) {
                    if(kr+TR<=n_t) raw_score(sc,rb,kr,std::false_type{});
                    else if(kr<n_t) raw_score(sc,rb,kr,std::true_type{});
                    else if constexpr(EARLY_K1) asm volatile("cp.async.commit_group;":::"memory");
                    if constexpr(MID_K1 && !EARLY_K1) {
                        tile_sync();
                        if(SR<n_t) issue_kv(1,std::false_type{});
                        asm volatile("cp.async.commit_group;":::"memory");
                    }
                    if(kr<n_t) {
                        // Only the last CTA's warp 0 folds the new key in before its first tile.
                        if constexpr(TAIL&262144) normalize_columns(sc, !last || s != 0);
                        else normalize(sc);
                    }
                    if constexpr(!MID_K1 && !EARLY_K1) {
                        tile_sync();
                        if(SR<n_t) issue_kv(1,std::false_type{});
                        asm volatile("cp.async.commit_group;":::"memory");
                    }
                } else if constexpr(i==0 && SPLIT_K1) {
                    if(kr+TR<=n_t) raw_score(sc,kr,kr,std::false_type{});
                    else if(kr<n_t) raw_score(sc,kr,kr,std::true_type{});
                    if constexpr(!MID_K1) {
                        if(SR<n_t) issue_kv(1,std::false_type{});
                        asm volatile("cp.async.commit_group;":::"memory");
                    } else {
                        // An empty first tile skips raw_score but still needs its K1 group.
                        if(kr>=n_t) asm volatile("cp.async.commit_group;":::"memory");
                    }
                    if(kr<n_t) normalize(sc);
                } else {
                    if(kr+TR<=n_t) score(rb,kr,std::false_type{});
                    else if(kr<n_t) score(rb,kr,std::true_type{});
                }
                if constexpr(i==0 && (MERGEMODE&(256|512)) && !TWO_BUF) {
                    static_assert(WHOLE || (NST==2 && STAGGER && (MERGEMODE&16)),"deferred copies need two first-K stages");
                    if constexpr((MERGEMODE&512) && !SPLIT_K1) {
                        if(SR<n_t) issue_kv(1,std::false_type{});
                        asm volatile("cp.async.commit_group;":::"memory");
                    }
                    if(SR<n_t) issue_kv(1,std::true_type{});
                    asm volatile("cp.async.commit_group;":::"memory");
                }
                if constexpr((TAIL&65536) && i==NST-1) {
                    if(kr<n_t) {
                        const int vb=(TWO_BUF&&!WHOLE)?(s*TR):kr;
                        asm volatile("mov.b32 %0,%2; mov.b32 %1,%3;"
                            : "=r"(tail_vbase[0]), "=r"(tail_vbase[1])
                            : "r"(koff0+S::OFF_V+vb*128), "r"(koff1+S::OFF_V+vb*128));
                    }
                }
                if constexpr((TAIL&131072) && PV_PUSH && (MERGEMODE&4) && i==NST-1) {
                    // The unchanged DSMEM destinations, computed while the final V is in flight; publication stays after
                    // the FP32 MMA.
                    if(kr<n_t) {
#pragma unroll
                        for(int j=0;j<2;j++) {
                            const int R=h*8+2*t+j,owner=R%CL,rec=(R/CL)*(NS*CL)+cr*NS+s;
                            tail_pro[j]=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4,owner);
                            tail_pbar[j]=mapa(sbase+S::OFF_BAR,owner);
                            asm volatile("" : "+r"(tail_pro[j]), "+r"(tail_pbar[j]));
                        }
                    }
                }
                // All warps participate: the final tile may be empty for one warp.
                constexpr int v_prior=WHOLE?((MINB==8 && i==0)?1:2*(NST-i)-2):(TWO_BUF && !WHOLE && i==0)?1:2*(NST-i)-2;
                asm volatile("cp.async.wait_group %0;\n"::"n"(v_prior):"memory");
                tile_sync();
                if constexpr(WHOLE && MINB==8 && i==0) {
                    if(SR<n_t) issue_kv(1,std::true_type{});
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                // Retain the value-call stamp anchor while specializing the selected stage.
                auto value = [&](const int row) {
                    const int rbuf=(TWO_BUF&&!WHOLE)?(s*TR):row;
                    if constexpr(PV_PUSH && (MERGEMODE&2) && i==1) value_final(rbuf);
                    else value_buffer(sc,rbuf,std::false_type{});
                };
                if(kr<n_t) value(kr);
                if constexpr(TWO_BUF && !WHOLE && i==0) {
                    if constexpr(EARLY_V1) {
                        if(kr>=n_t) asm volatile("cp.async.commit_group;":::"memory");
                    } else {
                        tile_sync();
                        if(SR<n_t) issue_kv(1,std::true_type{});
                        asm volatile("cp.async.commit_group;":::"memory");
                    }
                }
                // Every thread has finished its first-stage K uses before cluster arrival.
                // Remote partial stores start only after the existing cluster wait below.
                if constexpr(RO_ALIAS && i==0)
                    asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
            }
        };
        pipeline_stage(std::integral_constant<int,0>{});
        pipeline_stage(std::integral_constant<int,1>{});
        pipeline_stage(std::integral_constant<int,2>{});
        pipeline_stage(std::integral_constant<int,3>{});
    } else {
if constexpr(MERGEMODE&16384) {
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2) : "memory");
        tile_sync();
        if (i + ST - 1 < NST && (i + ST - 1) * SR < n_t) issue(i + ST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const int kr = i * SR + s * TR;
        const int rb = (i % ST) * SR + s * TR;
        if (kr + TR <= n_t) step(rb, kr, std::false_type{});
        else if (kr < n_t) step(rb, kr, std::true_type{});
    }
} else {
#pragma unroll
    for (int i = 0; i < NST; i++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2) : "memory");
        tile_sync();
        if (i + ST - 1 < NST && (i + ST - 1) * SR < n_t) issue(i + ST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const int kr = i * SR + s * TR;
        const int rb = (i % ST) * SR + s * TR;
        if (kr + TR <= n_t) step(rb, kr, std::false_type{});
        else if (kr < n_t) step(rb, kr, std::true_type{});
    }
}
    }
    if constexpr (!NOL) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 4);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 8);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 16);
    }
    }


    // Fold the NS warp slices across this cluster, one global record per cluster and head.
    constexpr int ROUNDS=16/(4*NS);
    const int qd=tid&15;
    if constexpr(CL>1) {

        const uint32_t bar=sbase+S::OFF_BAR;
        if constexpr(!PV_PUSH) asm volatile("barrier.cluster.wait.aligned;":::"memory");
        if constexpr(LOCAL_FOLD) {
            // All warp slices have finished every K read before K storage becomes local scratch.
            __syncthreads();
            float* local_o=reinterpret_cast<float*>(smem);
            float2* local_ml=reinterpret_cast<float2*>(smem+NS*16*68*4);
#pragma unroll
            for(int j=0;j<2;j++) {
                const int R=h*8+2*t+j,rec=s*16+R;
#pragma unroll
                for(int c=0;c<4;c++)
                    *reinterpret_cast<float2*>(local_o+rec*68+c*16+2*g)=make_float2(o[c][j],o[c][2+j]);
                if(g==0) local_ml[rec]=make_float2(m[j],l[j]);
            }
            __syncthreads();
            // NS4 has sixteen half-warps: one half-warp folds and publishes each query head.
            const int R=tid>>4,ld=tid&15;
            float2 ml[NS];float4 v[NS];float M=-1e30f;
#pragma unroll
            for(int u=0;u<NS;u++) {
                ml[u]=local_ml[u*16+R];
                v[u]=*reinterpret_cast<const float4*>(local_o+(u*16+R)*68+ld*4);
                M=fmaxf(M,ml[u].x);
            }
            float L=0.f;float4 O=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
            for(int u=0;u<NS;u++) {
                const float w=exp2f(ml[u].x-M);L+=w*ml[u].y;
                O.x+=w*v[u].x;O.y+=w*v[u].y;O.z+=w*v[u].z;O.w+=w*v[u].w;
            }
            const int owner=R%CL,rec=(R/CL)*CL+cr;
            const uint32_t rb=mapa(bar,owner);
            const uint32_t ro=mapa(ro_shared(rec,ld*4),owner);
            push2(ro,O.x,O.y,rb);
            push2(ro+8,O.z,O.w,rb);
            if(ld==0) push2(mapa(sbase+S::OFF_RML+rec*8,owner),M,L,rb);
        } else {
#pragma unroll
        for(int j=0;j<2;j++) {
            const int R=h*8+2*t+j,owner=(MERGEMODE&1024)?0:R%CL,rec=((MERGEMODE&1024)?R:R/CL)*(NS*CL)+cr*NS+s;
            const uint32_t rb=mapa(bar,owner);
            // value() ran the final PV subtile iff this pair's second tile exists.
            // Otherwise publish its zero, scalar-token or first-stage O normally.
            if(!(PV_PUSH && SR+s*TR<n_t)) {
            if constexpr(RO_PAD) {
#pragma unroll
                for(int c=0;c<4;c++)
                    push2(mapa(ro_shared(rec,16*c+2*g),owner),o[c][j],o[c][2+j],rb);
            } else {
                const uint32_t ro=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4,owner);
#pragma unroll
                for(int c=0;c<4;c++) push2(ro+c*64,o[c][j],o[c][2+j],rb);
            }
            }
            if(g==0) push2(mapa(sbase+S::OFF_RML+rec*8,owner),m[j],NOL?0.f:l[j],rb);
        }
        }
        if constexpr(MERGEMODE&268435456) {
            static_assert((MERGEMODE&32768) && !(MERGEMODE&1024), "retirement is direct-owner only");
            // Every sender has issued its payload. Owner warps keep this CTA alive until
            // every inbound transaction completes; no cluster collective remains afterward.
            constexpr int owners=(16/CL)*((MERGEMODE&262144)?32:16);
            if(tid>=owners) return;
        }

        if constexpr(MERGEMODE&1024) if(cr!=0) return;
        float early_sig[4];
        if constexpr(EARLY_GATE) {
            if(tid<32) {
                const uint2 graw = gate_raw[0];
                const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
                const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
                early_sig[0] = 1.f/(1.f+__expf(-g0.x));
                early_sig[1] = 1.f/(1.f+__expf(-g0.y));
                early_sig[2] = 1.f/(1.f+__expf(-g1.x));
                early_sig[3] = 1.f/(1.f+__expf(-g1.y));
                asm volatile("" : "+f"(early_sig[0]), "+f"(early_sig[1]), "+f"(early_sig[2]), "+f"(early_sig[3]));
            }
        }
        asm volatile("{.reg .pred p; E72WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0; @!p bra E72WAIT_%=;}"::"r"(bar):"memory");
        constexpr int OWNED=(MERGEMODE&1024)?16:16/CL;
        if constexpr(MERGEMODE&262144) {
            constexpr int NR=PN*CL, MC=(NR+31)/32, VC=NR<4?NR:4;
            static_assert(NR%VC==0,"whole record issue groups");
#pragma unroll
            for(int wi=0;wi<WF_ROUNDS;wi++) {
                const int slot=(tid>>5)+wi*(2*NS),R=slot*CL+cr;
                if(slot<OWNED) {
                    float2 ml[MC];float ws[MC];float M=-1e30f;
#pragma unroll
                    for(int i=0;i<MC;i++) {
                        const int c=lane+32*i;
                        ml[i]=c<NR?Rml[slot*NR+c]:make_float2(-1e30f,0.f);
                        M=fmaxf(M,ml[i].x);
                    }
#pragma unroll
                    for(int d=1;d<32;d*=2)
                        M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,d));
                    float L=0.f;
#pragma unroll
                    for(int i=0;i<MC;i++) {
                        ws[i]=exp2f(ml[i].x-M);
                        L+=ws[i]*ml[i].y;
                    }
#pragma unroll
                    for(int d=1;d<32;d*=2)
                        L+=__shfl_xor_sync(0xffffffffu,L,d);
                    float ox=0.f,oy=0.f;
#pragma unroll
                    for(int c0=0;c0<NR;c0+=VC) {
                        float2 v[VC];
#pragma unroll
                        for(int c=0;c<VC;c++)
                            v[c]=ro_load2(slot*NR+c0+c,lane*2);
#pragma unroll
                        for(int c=0;c<VC;c++) {
                            const float w=__shfl_sync(0xffffffffu,ws[(c0+c)/32],(c0+c)%32);
                            ox+=w*v[c].x;oy+=w*v[c].y;
                        }
                    }
                    const uint32_t raw=warp_gate[wi];
                    const float2 gate=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
                    const float gx=1.f/(1.f+__expf(-gate.x)),gy=1.f/(1.f+__expf(-gate.y));
                    const float sa=vsc/L,ax=ox*sa,ay=oy*sa;
                    float ss=ax*ax+ay*ay;
#pragma unroll
                    for(int d=1;d<32;d*=2)
                        ss+=__shfl_xor_sync(0xffffffffu,ss,d);
                    const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
                    const __nv_bfloat162 result=__floats2bfloat162_rn(ax*rn*gx,ay*rn*gy);
                    *reinterpret_cast<__nv_bfloat162*>(out+(int64_t)b*1024+R*64+lane*2)=result;
                }
            }
        } else {
#pragma unroll
        for(int it=0;it<(OWNED+4*NS-1)/(4*NS);it++) {
            const int slot=(WIDE_FOLD?(tid>>5):(tid>>4))+it*(4*NS),R=(MERGEMODE&1024)?slot:slot*CL+cr;
            if(slot<OWNED) {
                float L;float4 O;float M=-1e30f;
                if constexpr(!TWO_BUF && (MERGEMODE&65536)) {

                constexpr int NR=PN*CL, MC=(NR+15)/16, VC=NR<4?NR:4;
                const unsigned mask=0x0000ffffu<<(lane&16);
                float2 ml[MC];float ws[MC];
#pragma unroll
                for(int i=0;i<MC;i++) {
                    int c=qd+16*i;
                    ml[i]=c<NR?Rml[slot*NR+c]:make_float2(-1e30f,0.f);
                    M=fmaxf(M,ml[i].x);
                }
#pragma unroll
                for(int d=1;d<16;d*=2) M=fmaxf(M,__shfl_xor_sync(mask,M,d));
                L=0.f;
#pragma unroll
                for(int i=0;i<MC;i++) { ws[i]=exp2f(ml[i].x-M);L+=ws[i]*ml[i].y; }
#pragma unroll
                for(int d=1;d<16;d*=2) L+=__shfl_xor_sync(mask,L,d);
                O=make_float4(0,0,0,0);
#pragma unroll
                for(int c0=0;c0<NR;c0+=VC) {
                    float4 v[VC];
#pragma unroll
                    for(int c=0;c<VC;c++) v[c]=ro_load4(slot*NR+c0+c,qd*4);
#pragma unroll
                    for(int c=0;c<VC;c++) {
                        const float w=__shfl_sync(mask,ws[(c0+c)/16],(c0+c)%16,16);
                        O.x+=w*v[c].x;O.y+=w*v[c].y;O.z+=w*v[c].z;O.w+=w*v[c].w;
                    }
                }
                } else {
                if constexpr(TREE_MERGE && (MERGEMODE&32768)) {
                    static_assert(PN*CL==16, "tree merge requires sixteen direct records");
                    if constexpr(WIDE_FOLD) {
                        float2 ml[8]; float4 v[8];
#pragma unroll
                        for(int c=0;c<8;c++) {
                            const int rec=slot*16+8*(lane>>4)+c;
                            ml[c]=Rml[rec];v[c]=ro_load4(rec,qd*4);
                        }
                        float m0=fmaxf(ml[0].x,ml[1].x),m1=fmaxf(ml[2].x,ml[3].x);
                        float m2=fmaxf(ml[4].x,ml[5].x),m3=fmaxf(ml[6].x,ml[7].x);
                        M=fmaxf(fmaxf(m0,m1),fmaxf(m2,m3));
                        M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,16));
                        float ls[2]={0.f,0.f};
                        float4 os[2]={make_float4(0.f,0.f,0.f,0.f),make_float4(0.f,0.f,0.f,0.f)};
#pragma unroll
                        for(int c=0;c<8;c++) {
                            const float w=exp2f(ml[c].x-M); const int ch=c&1;
                            ls[ch]+=w*ml[c].y;
                            os[ch].x+=w*v[c].x;os[ch].y+=w*v[c].y;os[ch].z+=w*v[c].z;os[ch].w+=w*v[c].w;
                        }
                        L=ls[0]+ls[1];
                        O=make_float4(os[0].x+os[1].x,os[0].y+os[1].y,os[0].z+os[1].z,os[0].w+os[1].w);
                        L+=__shfl_xor_sync(0xffffffffu,L,16);
                        O.x+=__shfl_xor_sync(0xffffffffu,O.x,16);O.y+=__shfl_xor_sync(0xffffffffu,O.y,16);
                        O.z+=__shfl_xor_sync(0xffffffffu,O.z,16);O.w+=__shfl_xor_sync(0xffffffffu,O.w,16);
                    } else {

                    float2 ml[PN*CL];float4 v[PN*CL];
#pragma unroll
                    for(int c=0;c<PN*CL;c++) {
                        const int rec=slot*(PN*CL)+c;
                        ml[c]=Rml[rec];v[c]=ro_load4(rec,qd*4);
                    }
                    const float merge_max_0_0=fmaxf(ml[0].x,ml[1].x);
                    const float merge_max_0_1=fmaxf(ml[2].x,ml[3].x);
                    const float merge_max_0_2=fmaxf(ml[4].x,ml[5].x);
                    const float merge_max_0_3=fmaxf(ml[6].x,ml[7].x);
                    const float merge_max_0_4=fmaxf(ml[8].x,ml[9].x);
                    const float merge_max_0_5=fmaxf(ml[10].x,ml[11].x);
                    const float merge_max_0_6=fmaxf(ml[12].x,ml[13].x);
                    const float merge_max_0_7=fmaxf(ml[14].x,ml[15].x);
                    const float merge_max_1_0=fmaxf(merge_max_0_0,merge_max_0_1);
                    const float merge_max_1_1=fmaxf(merge_max_0_2,merge_max_0_3);
                    const float merge_max_1_2=fmaxf(merge_max_0_4,merge_max_0_5);
                    const float merge_max_1_3=fmaxf(merge_max_0_6,merge_max_0_7);
                    const float merge_max_2_0=fmaxf(merge_max_1_0,merge_max_1_1);
                    const float merge_max_2_1=fmaxf(merge_max_1_2,merge_max_1_3);
                    const float merge_max_3_0=fmaxf(merge_max_2_0,merge_max_2_1);
                    M=fmaxf(-1e30f,merge_max_3_0);
                    float merge_l[2]={0.f,0.f};
                    float4 merge_o[2]={make_float4(0.f,0.f,0.f,0.f),make_float4(0.f,0.f,0.f,0.f)};
#pragma unroll
                    for(int c=0;c<PN*CL;c++) {
                        const float w=exp2f(ml[c].x-M);
                        const int chain=c%2;
                        merge_l[chain]+=w*ml[c].y;
                        merge_o[chain].x+=w*v[c].x;merge_o[chain].y+=w*v[c].y;
                        merge_o[chain].z+=w*v[c].z;merge_o[chain].w+=w*v[c].w;
                    }
                    L=merge_l[0]+merge_l[1];
                    O.x=merge_o[0].x+merge_o[1].x;
                    O.y=merge_o[0].y+merge_o[1].y;
                    O.z=merge_o[0].z+merge_o[1].z;
                    O.w=merge_o[0].w+merge_o[1].w;
                    }
                } else {
                float2 ml[PN*CL];float4 v[PN*CL];
#pragma unroll
                for(int c=0;c<PN*CL;c++) {
                    const int rec=slot*(PN*CL)+c;
                    ml[c]=Rml[rec];v[c]=ro_load4(rec,qd*4);M=fmaxf(M,ml[c].x);
                }
                L=0.f;O=make_float4(0,0,0,0);
#pragma unroll
                for(int c=0;c<PN*CL;c++) {
                    const float w=exp2f(ml[c].x-M);L+=w*ml[c].y;
                    O.x+=w*v[c].x;O.y+=w*v[c].y;O.z+=w*v[c].z;O.w+=w*v[c].w;
                }
                }
                }
                if constexpr(WIDE_FOLD) if(lane>=16) return;
                if constexpr(MERGEMODE&32768) {
        float sig[4];
        if constexpr(EARLY_GATE) {
            sig[0]=early_sig[0]; sig[1]=early_sig[1]; sig[2]=early_sig[2]; sig[3]=early_sig[3];
        } else {
            const uint2 graw = gate_raw[it];
            const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
            const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
            sig[0]=1.f/(1.f+__expf(-g0.x)); sig[1]=1.f/(1.f+__expf(-g0.y));
            sig[2]=1.f/(1.f+__expf(-g1.x)); sig[3]=1.f/(1.f+__expf(-g1.y));
        }
        // NOL: a = O in raw V units with vsc moved into eps, exact; the dropped sum is at least 1 (the running max
        // keys at 2^0), so eps acts no more than in the reference.
        const float sa = NOL ? 1.f : vsc / L;
        const float epsv = NOL ? (PV8 ? 0.65536f : 1e-5f) / (vsc * vsc) : 1e-5f;
        const float a[4] = {O.x * sa, O.y * sa, O.z * sa, O.w * sa};
        float ss = a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3];
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 1);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 2);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 4);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + epsv);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
        *reinterpret_cast<uint2*>(out + (int64_t)b * 1024 + R * 64 + qd * 4) = pk;
                } else {
                const int rec=(b*16+R)*GC+rank/CL;
                *reinterpret_cast<float4*>(parts+rec*64+qd*4)=O;
                if(qd==0) mls[rec]=make_float2(M,L);
                }
            }
        }
        }
    } else {
    // Fold the NS warp slices locally; global records are only one (O,m,l) per CTA and head.
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int R = h * 8 + 2 * t + j, rec = s * 16 + R;
#pragma unroll
        for (int c = 0; c < 4; c++)
            *reinterpret_cast<float2*>(ro_ptr(rec,c*16+2*g)) = make_float2(o[c][j], o[c][j + 2]);
        if (g == 0) Rml[rec] = make_float2(m[j], l[j]);
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < ROUNDS; it++) {
        const int R = (tid >> 4) + it * (4 * NS);
        float2 ml[NS];
        float4 v[NS];
        float M = -1e30f;
#pragma unroll
        for (int s = 0; s < NS; s++) {
            ml[s] = Rml[s * 16 + R];
            v[s] = ro_load4(s*16+R,qd*4);
            M = fmaxf(M, ml[s].x);
        }
        float L = 0.f;
        float4 O = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
        for (int s = 0; s < NS; s++) {
            const float w = exp2f(ml[s].x - M);
            L += w * ml[s].y;
            O.x += w*v[s].x; O.y += w*v[s].y; O.z += w*v[s].z; O.w += w*v[s].w;
        }
        const int rec = (b * 16 + R) * C + rank;
        *reinterpret_cast<float4*>(parts + rec * 64 + qd * 4) = O;
        if (qd == 0) mls[rec] = make_float2(M,L);
    }
    }

    // The ordinary same-stream epilogue launch observes the completed producer grid.
    // No inter-CTA polling or ticket publication is needed on this route.
    if constexpr(MERGEMODE & 4096) return;

    if constexpr(MERGEMODE&32768) return;
    // CTA synchronization followed by one cluster release ticket publishes all owner records.
    if constexpr(CL>1 && !(MERGEMODE&1024)) {
        __syncthreads();
        asm volatile("barrier.cluster.arrive.aligned;":::"memory");
        asm volatile("barrier.cluster.wait.aligned;":::"memory");
        if(cr!=0) return;
    }
    __syncthreads();
    unsigned* winner=reinterpret_cast<unsigned*>(smem+S::OFF_BAR+8);
    if(tid==0) {
        unsigned old;
        asm volatile("atom.release.gpu.global.add.u32 %0,[%1],1;":"=r"(old):"l"(tickets+b*((MERGEMODE&2)?32:1)):"memory");
        if(old==GC-1) asm volatile("fence.acq_rel.gpu;":::"memory");
        *winner=old==GC-1;
    }
    __syncthreads();
    if (!*winner) return;
    // All partials are visible after the acquire. Each half warp owns one output row.
    constexpr int PREFML=(MERGEMODE&5)?(GC+15)/16:GC;
    float4 allv[(MERGEMODE&8192)?ROUNDS:1][GC];
    float2 allml[(MERGEMODE&8192)?ROUNDS:1][PREFML];
    if constexpr(MERGEMODE&8192) {
        // Independent output-head rounds share one global issue batch. The volatile
        // PTX loads keep the full O batch ahead of the m/l-dependent arithmetic.
#pragma unroll
        for(int ri=0;ri<ROUNDS;ri++) {
            const int rb=(b*16+(tid>>4)+ri*(4*NS))*GC;
#pragma unroll
            for(int c=0;c<GC;c++) {
                float4 v;
                asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
                    :"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w)
                    :"l"(parts+(rb+c)*64+qd*4):"memory");
                allv[ri][c]=v;
            }
        }
#pragma unroll
        for(int ri=0;ri<ROUNDS;ri++) {
            const int rb=(b*16+(tid>>4)+ri*(4*NS))*GC;
#pragma unroll
            for(int c=0;c<PREFML;c++) {
                const int mc=(MERGEMODE&5)?qd+16*c:c;
                float2 v=make_float2(-1e30f,0.f);
                if(mc<GC)
                    asm volatile("ld.global.v2.f32 {%0,%1},[%2];"
                        :"=f"(v.x),"=f"(v.y):"l"(mls+rb+mc):"memory");
                allml[ri][c]=v;
            }
        }
    }
#pragma unroll
    for (int it = 0; it < ROUNDS; it++) {
        const int R = (tid >> 4) + it * (4 * NS);
        const int base = (b * 16 + R) * GC;
        float L; float4 O;
        if constexpr ((MERGEMODE & 5) == 0) {
        float2 ml[GC];
        float M = -1e30f;
#pragma unroll
        for (int c = 0; c < GC; c++) {
            ml[c] = (MERGEMODE&8192)?allml[it][c]:mls[base + c];
            M = fmaxf(M, ml[c].x);
        }
        L = 0.f;
        O = make_float4(0.f,0.f,0.f,0.f);
        // Fixed four-record groups issue their independent loads before consuming any of them.
#pragma unroll
        for (int c0 = 0; c0 < GC; c0 += 4) {
            float4 v[4];
#pragma unroll
            for (int c = 0; c < 4; c++)
                v[c] = (MERGEMODE&8192)?allv[it][c0+c]:*reinterpret_cast<const float4*>(parts + (base + c0 + c) * 64 + qd * 4);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const float w = exp2f(ml[c0 + c].x - M);
                L += w * ml[c0 + c].y;
                O.x += w*v[c].x; O.y += w*v[c].y; O.z += w*v[c].z; O.w += w*v[c].w;
            }
        }
        } else {

        constexpr int MC = (GC+15)/16;
        float2 ml[MC];
        float w[MC];
        constexpr int VC = (MERGEMODE & 4) ? 4 : GC;
        float4 v[VC];
        // The full fixed-size record set is independent; all loads precede its arithmetic.
#pragma unroll
        for (int c=0;c<((MERGEMODE & 4)?0:GC);c++) v[c]=(MERGEMODE&8192)?allv[it][c]:*reinterpret_cast<const float4*>(parts+(base+c)*64+qd*4);
        float M=-1e30f;
#pragma unroll
        for (int i=0;i<MC;i++) {
            ml[i]=(MERGEMODE&8192)?allml[it][i]:(qd+16*i<GC?mls[base+qd+16*i]:make_float2(-1e30f,0.f));
            M=fmaxf(M,ml[i].x);
        }
        M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,1));
        M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,2));
        M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,4));
        M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,8));
        L=0.f;
#pragma unroll
        for (int i=0;i<MC;i++) { w[i]=exp2f(ml[i].x-M);L+=w[i]*ml[i].y; }
        L+=__shfl_xor_sync(0xffffffffu,L,1);
        L+=__shfl_xor_sync(0xffffffffu,L,2);
        L+=__shfl_xor_sync(0xffffffffu,L,4);
        L+=__shfl_xor_sync(0xffffffffu,L,8);
        O=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
        for (int c0=0;c0<GC;c0+=VC) {
            if constexpr (MERGEMODE & 4) {
#pragma unroll
                for(int c=0;c<VC;c++) v[c]=(MERGEMODE&8192)?allv[it][c0+c]:*reinterpret_cast<const float4*>(parts+(base+c0+c)*64+qd*4);
            }
#pragma unroll
            for (int c=0;c<VC;c++) {
                float wc=__shfl_sync(0xffffffffu,w[(c0+c)/16],(c0+c)%16,16);
                O.x+=wc*v[c].x; O.y+=wc*v[c].y; O.z+=wc*v[c].z; O.w+=wc*v[c].w;
            }
        }
        }
        const uint2 graw = gate_raw[it];
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float sig[4] = {1.f/(1.f+__expf(-g0.x)),1.f/(1.f+__expf(-g0.y)),1.f/(1.f+__expf(-g1.x)),1.f/(1.f+__expf(-g1.y))};
        // NOL: a = O in raw V units with vsc moved into eps, exact; the dropped sum is at least 1 (the running max
        // keys at 2^0), so eps acts no more than in the reference.
        const float sa = NOL ? 1.f : vsc / L;
        const float epsv = NOL ? (PV8 ? 0.65536f : 1e-5f) / (vsc * vsc) : 1e-5f;
        const float a[4] = {O.x * sa, O.y * sa, O.z * sa, O.w * sa};
        float ss = a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3];
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 1);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 2);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 4);
        ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + epsv);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
        *reinterpret_cast<uint2*>(out + (int64_t)b * 1024 + R * 64 + qd * 4) = pk;
    }
    __syncthreads();
    if(tid==0) tickets[b*((MERGEMODE&2)?32:1)]=0;
}

// One warp owns a (request, query-head) row, two output dimensions per lane.
// This is our own FP32 log-sum-exp merge; ordinary stream order publishes producer stores.
template<int GC>
__global__ void __launch_bounds__(32) flat_merge_epilogue(
    const float* __restrict__ parts, const float2* __restrict__ mls,
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out) {
    const int b=blockIdx.x/16, head=blockIdx.x%16, lane=threadIdx.x;
    const int base=(b*16+head)*GC;
    static_assert(GC<=32,"one record per lane maximum");
    float2 records[GC];
#pragma unroll
    for(int c=0;c<GC;c++)
        records[c]=*reinterpret_cast<const float2*>(parts+(base+c)*64+lane*2);
    const float2 ml=lane<GC?mls[base+lane]:make_float2(-1e30f,0.f);
    float M=ml.x;
#pragma unroll
    for(int d=1;d<32;d*=2) M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,d));
    const float w=lane<GC?exp2f(ml.x-M):0.f;
    float L=w*ml.y;
#pragma unroll
    for(int d=1;d<32;d*=2) L+=__shfl_xor_sync(0xffffffffu,L,d);
    float ox=0.f,oy=0.f;
#pragma unroll
    for(int c=0;c<GC;c++) {
        const float wc=__shfl_sync(0xffffffffu,w,c);
        ox+=wc*records[c].x;
        oy+=wc*records[c].y;
    }
    const float sa=__ldg(vsp)/L;
    const float ax=ox*sa,ay=oy*sa;
    float ss=ax*ax+ay*ay;
#pragma unroll
    for(int d=1;d<32;d*=2) ss+=__shfl_xor_sync(0xffffffffu,ss,d);
    const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
    const uint32_t raw=__ldg(reinterpret_cast<const uint32_t*>(qkv+(int64_t)b*2304+1280+head*64)+lane);
    const float2 gate=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
    const float gx=1.f/(1.f+__expf(-gate.x)),gy=1.f/(1.f+__expf(-gate.y));
    const __nv_bfloat162 result=__floats2bfloat162_rn(ax*rn*gx,ay*rn*gy);
    *reinterpret_cast<__nv_bfloat162*>(out+(int64_t)b*1024+head*64+lane*2)=result;
}

template <int C, int NS, int TR, int MINB, int MERGEMODE, int TAIL=0>
void launch_flat(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                 void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                 int batch, cudaStream_t stream, float* parts, float2* mls, unsigned* tickets) {
    auto kern = flat_slide_kernel<C,NS,TR,MINB,MERGEMODE,TAIL>;
    constexpr int SMEM = FlatShape<C,NS,TR,(MERGEMODE&1024)?((MERGEMODE&512)?4:2):1, (MERGEMODE&524288)!=0, (MERGEMODE&16777216)!=0, ((MERGEMODE&32768)!=0 && !(MERGEMODE&524288) && (MERGEMODE&1048576)!=0), (C==16 && NS==1 && (MINB==7 || MINB==8))>::SMEM;
    static bool configured = false;
    if (!configured) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); if constexpr(MERGEMODE&32768) cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1); configured = true; }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = (MERGEMODE & 8) ? dim3(batch,C,1) : dim3(batch*C,1,1); cfg.blockDim = dim3(64*NS,1,1);
    cfg.dynamicSmemBytes = SMEM; cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    if (g_pdl) { attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed=1; cfg.attrs=attr; cfg.numAttrs=1; }


    if constexpr(MERGEMODE&(256|512|32768)) {
        constexpr int CL=(MERGEMODE&32768)?C:(MERGEMODE&512)?4:2;
        attr[cfg.numAttrs].id=cudaLaunchAttributeClusterDimension;
        attr[cfg.numAttrs].val.clusterDim={CL,1,1};cfg.attrs=attr;cfg.numAttrs++;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg,kern,(const __nv_bfloat16*)qkv,seq_lens,page_table,pts,inv_freq,
        (uint8_t*)kc,(uint8_t*)vc,cache_loc,ksp,vsp,(__nv_bfloat16*)out,qk_scale,parts,mls,tickets);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    if constexpr(MERGEMODE & 4096) {
        constexpr int CL=(MERGEMODE&32768)?C:(MERGEMODE&512)?4:(MERGEMODE&256)?2:1;
        // A normal stream-ordered launch waits for the full producer grid, including DSMEM senders.
        flat_merge_epilogue<C/CL><<<batch*16,32,0,stream>>>(
            parts,mls,(const __nv_bfloat16*)qkv,vsp,(__nv_bfloat16*)out);
        err=cudaGetLastError();
        if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }
}

template <int C, int NS, int TR, int MINB, int MERGEMODE, int TAIL=0>
int flat_resources(int what) {
    auto kern = flat_slide_kernel<C,NS,TR,MINB,MERGEMODE,TAIL>;
    constexpr int SM = FlatShape<C,NS,TR,(MERGEMODE&1024)?((MERGEMODE&512)?4:2):1, (MERGEMODE&524288)!=0, (MERGEMODE&16777216)!=0, ((MERGEMODE&32768)!=0 && !(MERGEMODE&524288) && (MERGEMODE&1048576)!=0), (C==16 && NS==1 && (MINB==7 || MINB==8))>::SMEM;
    cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SM);
    cudaFuncAttributes a; cudaFuncGetAttributes(&a,kern);
    int n=0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,kern,64*NS,SM);
    return what==0 ? n : what==1 ? a.numRegs : what==2 ? SM : a.localSizeBytes;
}

void flat_run(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
              void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
              int batch, cudaStream_t stream, float* parts, void* mls, unsigned* tickets) {
    switch(idx) {
case 0: launch_flat<16,1,64,8,-1364006025>(qkv,seq_lens,page_table,pts,inv_freq,kc,vc,cache_loc,ksp,vsp,out,qk_scale,batch,stream,parts,(float2*)mls,tickets); break;
case 1: launch_flat<8,2,64,3,-1405949065,458752|STK_E32*1048576>(qkv,seq_lens,page_table,pts,inv_freq,kc,vc,cache_loc,ksp,vsp,out,qk_scale,batch,stream,parts,(float2*)mls,tickets); break;
    }
}
int flat_occupancy(int idx,int what) { switch(idx) {
case 0: return flat_resources<16,1,64,8,-1364006025>(what);
case 1: return flat_resources<8,2,64,3,-1405949065,458752|STK_E32*1048576>(what);
} return 0; }
// Batch-1 head-split sliding kernel on the warpgroup tile, L 1 (decode) or 8 (verify): cluster r of C CTAs attends
// query heads 8h .. 8h + 7 (h = r % 2) of row r / 2 (block token jt = row % L of request row / L) over the 64-byte
// head-h half of each cached K and V row, each CTA a 1/C slice of the window gathered whole. The last rank attends
// block keys 0..jt (decode: the new key) as ring rows n_c.. written from qkv and stores only head h's half of row jt.
// Warps 0-3 run one pass over the slice's T tiles: every QK, one softmax against the slice max (E4M3 P at
// 2^PSHIFT below it), every PV; one record per local row R goes to rank R % C, slot R / C. Warps 4-7 only help
// the prologue and the merge.
template <int L, int C>
struct WgShape {
    static constexpr int W = 2048;
    static constexpr int PER = (W + C - 1) / C;
    static constexpr int T = (PER + 63) / 64;
    static constexpr int SLOTS = (8 + C - 1) / C;
    static constexpr int NREC = C;
    static constexpr int RING = T * 64 * 128;
    static constexpr int OFF_V = RING;
    static constexpr int OFF_Q = 2 * RING;
    static constexpr int OFF_PT = OFF_Q + 1024;
    static constexpr int OFF_RED = OFF_PT + T * 1024;
    static constexpr int OFF_RO = OFF_RED + 256;
    static constexpr int OFF_RML = OFF_RO + SLOTS * NREC * 64 * 4;
    static constexpr int OFF_PART = (OFF_RML + SLOTS * NREC * 8 + 15) / 16 * 16;
    static constexpr int OFF_BAR = OFF_PART + 128 * 20;
    // 1024 bytes of slack align the ring, Q and P^T tiles for the 128B swizzle.
    static constexpr int SMEM = OFF_BAR + 16 + 1024;
};

template <int L, int C, int MINB, int LM>
__global__ void __launch_bounds__(256, MINB) slide_wg_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = WgShape<L, C>;
    constexpr int W = S::W, T = S::T, NREC = S::NREC, SLOTS = S::SLOTS, GPS = 16 / SLOTS;
    constexpr int LMB = LM & 3;
    constexpr bool LATE_L = (LM & 4) != 0;
    // LMB 3 merges unnormalized slices: the gated RMS norm cancels the row's softmax denominator.
    constexpr bool NOL = LMB == 3;
    static_assert(SLOTS <= 2 && T <= 8, "wg shape");
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = smem_raw;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    float* red = reinterpret_cast<float*>(smem + S::OFF_RED);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    const int cl = blockIdx.x / C;
    const int kh = cl & 1;
    const int row = cl >> 1;
    const int b = row / L;
    const int jt = row % L;
    const int nblk = jt + 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;

    const int seq = __ldg(seq_lens + b);
    // Technique: lee101/openkernels docs/ideas.md, speculative page-table fetch; own checked-fallback implementation.
    const int guess = max(0, pts - L);
    const int gcached = min(guess, W - nblk);
    const int gper = (gcached + nblk + C - 1) / C;
    const int glo = min(rank * gper, gcached);
    const int ghi = last ? gcached : min((rank + 1) * gper, gcached);
    const int gn = ghi - glo;
    const int* gpt = page_table + (int64_t)b * pts + guess - gcached + glo;
    int pg[T];
#pragma unroll
    for (int u = 0; u < T; u++) {
        const int kr = (tid >> 2) + 64 * u;
        pg[u] = kr < gn ? __ldg(gpt + kr) : 0;
    }
    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int job = tid >> 3;
    const int njobs = last ? 8 + 2 * nblk : 8;
    const int bi = (job - 8) >> 1;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    uint4 raw = make_uint4(0, 0, 0, 0);
    int64_t loc = 0;
    // The query and new rows land in the P^T area, first written after the QK, and are read after the K and V copies
    // issue, so their unpack cannot be scheduled ahead of the copies.
    static_assert((8 + 2 * L) * 8 * 16 <= T * 1024, "query rows fit the P^T area");
    if (job < njobs) {
        const int col = job < 8 ? (8 * kh + job) * 64 : ((job & 1) ? 1152 : 1024) + kh * 64;
        const int qrow = job < 8 ? row : b * L + bi;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_PT + tid * 16),
                     "l"(reinterpret_cast<const uint4*>(qkv + (int64_t)qrow * 2304 + col) + part) : "memory");
        if (job >= 8) loc = __ldg(cache_loc + row);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    const int owned = rank < 8 ? (7 - rank) / C + 1 : 0;
    const bool owner = owned > 0;
    const int mgrp = tid >> 4, qd = tid & 15;
    const int mslot = LMB ? warp : mgrp / GPS, sg = LMB ? 0 : mgrp % GPS;
    const int mrow = 8 * kh + rank + C * mslot;
    uint2 graw = make_uint2(0, 0);
    if (LMB) {
        if (warp < owned) graw.x = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)row * 2304 + 1280 + mrow * 64) + lane);
    } else if (sg == 0 && mslot < owned) {
        graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)row * 2304 + 1280 + mrow * 64) + qd);
    }

    // Touch the output line at entry so its address translation overlaps the row gathers instead of the final store.
    if (tid == 0 && owner)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (int64_t)row * 1024 + (8 * kh + rank) * 64));
    if (tid == 0 && owner) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(owned * NREC * 264));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    const uint32_t off_base = sbase + (tid >> 2) * 128 + (((kh * 4 + (tid & 3)) ^ ((tid >> 2) & 7)) << 4);
    const uint8_t* kc_ch = kc + kh * 64 + (tid & 3) * 16;
    const uint8_t* vc_ch = vc + kh * 64 + (tid & 3) * 16;

    // Independent QKV/gate loads and cluster setup overlap the sequence-to-page-table chain.
    int n_c = gn;
    if (seq != guess) {
        const int ncached = min(seq, W - nblk);
        const int per = (ncached + nblk + C - 1) / C;
        const int lo = min(rank * per, ncached);
        const int hi = last ? ncached : min((rank + 1) * per, ncached);
        n_c = hi - lo;
        const int c0 = seq - ncached + lo;
        const int* pt = page_table + (int64_t)b * pts + c0;
#pragma unroll
        for (int u = 0; u < T; u++) {
            const int kr = (tid >> 2) + 64 * u;
            pg[u] = kr < n_c ? __ldg(pt + kr) : 0;
        }
    }
    const int n_t = n_c + (last ? nblk : 0);

    int64_t src_arr[T];
    int nb_arr[T];
#pragma unroll
    for (int u = 0; u < T; u++) {
        const int kr = (tid >> 2) + 64 * u;
        nb_arr[u] = kr < n_c ? 16 : 0;
        src_arr[u] = (int64_t)pg[u] << 7;
        if (kr >= n_c && kr < n_t) continue;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(off_base + u * 8192), "l"(kc_ch + src_arr[u]), "r"(nb_arr[u]));
    }
    asm volatile("cp.async.commit_group;\n" ::);
#pragma unroll
    for (int u = 0; u < T; u++) {
        const int kr = (tid >> 2) + 64 * u;
        if (kr >= n_c && kr < n_t) continue;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(off_base + S::OFF_V + u * 8192), "l"(vc_ch + src_arr[u]), "r"(nb_arr[u]));
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    if (job < njobs) raw = *reinterpret_cast<const uint4*>(smem + S::OFF_PT + tid * 16);

    {
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= 8 && (job & 1);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job < njobs) {
            float mul = 1.0f / vsc;
            if (!is_v) {
                const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
                const float pos = (float)(seq + (job < 8 ? jt : bi));
                const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float ang = pos * iv[i];
                    const float k = rintf(ang * 0.15915494309189535f);
                    const float rd = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                    const float s = __sinf(rd), c = __cosf(rd);
                    const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                    x[2 * i] = e * c - o * s;
                    x[2 * i + 1] = e * s + o * c;
                }
                mul = job < 8 ? 1.0f : 1.0f / ksc;
            }
            uint2 q8;
            q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
            q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
            if (job < 8) {
                *reinterpret_cast<uint2*>(Qs + job * 128 + (((kh * 4 + (part >> 1)) ^ job) << 4) + (part & 1) * 8) = q8;
            } else {
                const int rr = n_c + bi;
                if (bi == jt) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc * 128 + kh * 64 + part * 8) = q8;
                *reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((kh * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
                                          (part & 1) * 8) = q8;
            }
        }
    }
    cp_wait<1>();
    fence_async();
    __syncthreads();

    const int h = kh;
    float o[4] = {0.f, 0.f, 0.f, 0.f}, mrec[2], lt[2];
    uint32_t rbar0 = 0, rbar1 = 0, ro_addr0 = 0, ro_addr1 = 0;
    const float sl = qk_scale * ksc;
    const uint32_t ptb = sbase + S::OFF_PT;
    float s[T][4];
    if (warp < 4) {
        const uint32_t k_lo = desc_lo(sbase + h * 64), q_lo = desc_lo(sbase + S::OFF_Q + h * 64);
#pragma unroll
        for (int u = 0; u < T; u++)
#pragma unroll
            for (int e = 0; e < 4; e++) s[u][e] = 0.f;
        wg_fence();
#pragma unroll
        for (int u = 0; u < T; u++) {
            wgmma_e4m3_n8(s[u], desc(k_lo + u * 512), desc(q_lo), 0);
            wgmma_e4m3_n8(s[u], desc(k_lo + u * 512 + 2), desc(q_lo + 2), 1);
        }
        wg_commit();
        wg_wait<0>();
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int u = 0; u < T; u++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int key = u * 64 + warp * 16 + g + 8 * (i >> 1);
                s[u][i] = key < n_t ? s[u][i] : -INFINITY;
                mx[i & 1] = fmaxf(mx[i & 1], s[u][i]);
            }
#pragma unroll
        for (int e = 0; e < 2; e++) {
            mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 4));
            mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 8));
            mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 16));
        }
        if (lane < 4) *reinterpret_cast<float2*>(red + warp * 8 + 2 * lane) = make_float2(mx[0], mx[1]);
    }
    cp_wait<0>();
    __syncthreads();

    if (warp < 4) {
        uint32_t a[T][8];
#pragma unroll
        for (int u = 0; u < T; u++) vt_frag(a[u], sbase + S::OFF_V + u * 8192, h, warp, lane);
        float ref[2], l[2] = {0.f, 0.f};
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int c = 2 * t + e;
            const float m = fmaxf(fmaxf(red[c], red[8 + c]), fmaxf(red[16 + c], red[24 + c]));
            ref[e] = m == -INFINITY ? 0.f : m * sl - PSHIFT;
            mrec[e] = m == -INFINITY ? -1e30f : ref[e];
        }
#pragma unroll
        for (int u = 0; u < T; u++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                s[u][i] = exp2f(fmaf(s[u][i], sl, -ref[i & 1]));
                if constexpr (!NOL) l[i & 1] += s[u][i];
            }
            store_pt8w(ptb + u * 1024, s[u], warp, lane);
        }
        auto stage_l = [&]() {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                l[e] += __shfl_xor_sync(0xffffffffu, l[e], 4);
                l[e] += __shfl_xor_sync(0xffffffffu, l[e], 8);
                l[e] += __shfl_xor_sync(0xffffffffu, l[e], 16);
            }
            if (lane < 4) *reinterpret_cast<float2*>(red + 32 + warp * 8 + 2 * lane) = make_float2(l[0], l[1]);
        };
        if constexpr (!LATE_L && !NOL) stage_l();
        fence_async();
        named_sync(1, 128);
        const uint32_t pt_lo = desc_lo(ptb);
        wg_fence();
#pragma unroll
        for (int u = 0; u < T; u++) {
            wgmma_e4m3_n8_rs(o, a[u], desc(pt_lo + u * 64));
            wgmma_e4m3_n8_rs(o, a[u] + 4, desc(pt_lo + u * 64 + 2));
        }
        wg_commit();
        if constexpr (LATE_L && !NOL) {
            stage_l();
            named_sync(2, 128);
        }
        {
            const int R0 = 2 * t, own0 = R0 % C, rec0 = (R0 / C) * NREC + rank;
            const uint32_t ro_local = sbase + S::OFF_RO + rec0 * 256 + (warp * 16 + 2 * g) * 4;
            rbar0 = mapa(bar, own0);
            ro_addr0 = mapa(ro_local, own0);
            rbar1 = mapa(bar, (R0 + 1) % C);
            const int rec1 = ((R0 + 1) / C) * NREC + rank;
            ro_addr1 = mapa(sbase + S::OFF_RO + rec1 * 256 + (warp * 16 + 2 * g) * 4, (R0 + 1) % C);
        }
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int c = 2 * t + e;
            lt[e] = NOL ? 0.f : red[32 + c] + red[40 + c] + red[48 + c] + red[56 + c];
        }
        asm volatile("" : "+r"(ro_addr0), "+r"(ro_addr1), "+r"(rbar0), "+r"(rbar1));
        wg_wait<0>();
    }

    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (warp < 4) {
        push2(ro_addr0, o[0], o[2], rbar0);
        push2(ro_addr1, o[1], o[3], rbar1);
        if (warp == 0 && g == 0) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int R = 2 * t + e;
                const int own = R % C;
                const int rec = (R / C) * NREC + rank;
                push2(mapa(sbase + S::OFF_RML + rec * 8, own), mrec[e], lt[e], e ? rbar1 : rbar0);
            }
        }
    }
    if (!owner) {
        return;
    }

    if (LMB && warp >= owned) return;
    float sig[4];
    {
        asm volatile("" : "+r"(graw.x), "+r"(graw.y));
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gv[0]);
        sig[0] = 1.0f / (1.0f + __expf(-g0.x));
        sig[1] = 1.0f / (1.0f + __expf(-g0.y));
        if constexpr (LMB == 0) {
            const float2 g1 = __bfloat1622float2(gv[1]);
            sig[2] = 1.0f / (1.0f + __expf(-g1.x));
            sig[3] = 1.0f / (1.0f + __expf(-g1.y));
        }
    }
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    if constexpr (LMB == 3) {
        static_assert((NREC & (NREC - 1)) == 0 && NREC >= 4 && NREC <= 32, "LM 3 keeps one record per lane");
        const float2* Rs = Rml + warp * NREC;
        const float* Os = Ro + warp * NREC * 64 + 2 * lane;
        float2 ml[NREC], v[NREC];
#pragma unroll
        for (int k = 0; k < NREC; k++) ml[k] = Rs[k];
#pragma unroll
        for (int k = 0; k < NREC; k++) v[k] = *reinterpret_cast<const float2*>(Os + k * 64);
        const float m_own = Rs[lane & (NREC - 1)].x;
        float mq[4] = {ml[0].x, ml[1].x, ml[2].x, ml[3].x};
#pragma unroll
        for (int k = 4; k < NREC; k++) mq[k & 3] = fmaxf(mq[k & 3], ml[k].x);
        const float w_own = exp2f(m_own - fmaxf(fmaxf(mq[0], mq[1]), fmaxf(mq[2], mq[3])));
        const float epsv = 1e-5f / (vsc * vsc);
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int k = 0; k < NREC; k++) {
            const float w = __shfl_sync(0xffffffffu, w_own, k);
            a0 += w * v[k].x;
            a1 += w * v[k].y;
        }
        float ss = a0 * a0 + a1 * a1;
#pragma unroll
        for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + epsv);
        *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)row * 1024 + mrow * 64 + 2 * lane) =
            __floats2bfloat162_rn(a0 * rn * sig[0], a1 * rn * sig[1]);
        return;
    }
    if constexpr (LMB == 2) {
        const float2* Rs = Rml + warp * NREC;
        const float* Os = Ro + warp * NREC * 64 + 2 * lane;
        float2 ml_own = (lane < NREC) ? Rs[lane] : make_float2(-INFINITY, 0.f);
        float M = ml_own.x;
        constexpr int R_SHFL = NREC <= 8 ? 8 : 16;
#pragma unroll
        for (int x = 1; x < R_SHFL; x <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, x));
        const float w_own = (lane < NREC) ? exp2f(ml_own.x - M) : 0.f;
        const float wl_own = w_own * ml_own.y;
        // Sum the denominator once across record lanes instead of broadcasting every term.
        float ls = wl_own;
#pragma unroll
        for (int x = 1; x < R_SHFL; x <<= 1) ls += __shfl_xor_sync(0xffffffffu, ls, x);
        ls = __shfl_sync(0xffffffffu, ls, 0);
        const float sa = vsc / ls;
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int k = 0; k < NREC; k++) {
            const float2 v = *reinterpret_cast<const float2*>(Os + k * 64);
            const float w = __shfl_sync(0xffffffffu, w_own, k);
            a0 += w * v.x;
            a1 += w * v.y;
        }
        a0 *= sa;
        a1 *= sa;
        float ss = a0 * a0 + a1 * a1;
#pragma unroll
        for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)row * 1024 + mrow * 64 + 2 * lane) =
            __floats2bfloat162_rn(a0 * rn * sig[0], a1 * rn * sig[1]);
        return;
    }
    if constexpr (LMB == 1) {
        const float2* Rs = Rml + warp * NREC;
        const float* Os = Ro + warp * NREC * 64 + 2 * lane;
        float2 ml[NREC], v[NREC];
#pragma unroll
        for (int k = 0; k < NREC; k++) {
            ml[k] = Rs[k];
            v[k] = *reinterpret_cast<const float2*>(Os + k * 64);
        }
        float M = ml[0].x;
#pragma unroll
        for (int k = 1; k < NREC; k++) M = fmaxf(M, ml[k].x);
        float ls = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int k = 0; k < NREC; k++) {
            const float w = exp2f(ml[k].x - M);
            ls += w * ml[k].y;
            a0 += w * v[k].x;
            a1 += w * v[k].y;
        }
        const float sa = vsc / ls;
        a0 *= sa;
        a1 *= sa;
        float ss = a0 * a0 + a1 * a1;
#pragma unroll
        for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)row * 1024 + mrow * 64 + 2 * lane) =
            __floats2bfloat162_rn(a0 * rn * sig[0], a1 * rn * sig[1]);
        return;
    }
    const int sv = mslot < owned ? mslot : 0;
    const float2* Rs = Rml + sv * NREC;
    const float* Os = Ro + sv * NREC * 64;
    constexpr int NK = (NREC + 15) / 16, NG = (NREC + GPS - 1) / GPS;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < NK; k++)
        if (qd + 16 * k < NREC) M = fmaxf(M, Rs[qd + 16 * k].x);
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
    float ls = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < NG; k++) {
        const int rec = sg + GPS * k;
        if (rec < NREC) {
            const float2 ml = Rs[rec];
            const float w = exp2f(ml.x - M);
            ls += w * ml.y;
            const float4 v = *reinterpret_cast<const float4*>(Os + rec * 64 + 4 * qd);
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
    }
    float4* gpart = reinterpret_cast<float4*>(smem + S::OFF_PART);
    float* lpart = reinterpret_cast<float*>(smem + S::OFF_PART + 128 * 16);
    constexpr int WPS = 8 / SLOTS, HW = WPS / 2;
    auto fold = [&]() {
        acc.x += __shfl_xor_sync(0xffffffffu, acc.x, 16);
        acc.y += __shfl_xor_sync(0xffffffffu, acc.y, 16);
        acc.z += __shfl_xor_sync(0xffffffffu, acc.z, 16);
        acc.w += __shfl_xor_sync(0xffffffffu, acc.w, 16);
        ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    };
    fold();
    if (lane < 16) {
        gpart[warp * 16 + qd] = acc;
        lpart[warp * 16 + qd] = ls;
    }
    __syncthreads();
    if (warp % WPS == 0 && mslot < owned) {
        const int w0 = warp + (lane >> 4) * HW;
        acc = gpart[w0 * 16 + qd];
        ls = lpart[w0 * 16 + qd];
#pragma unroll
        for (int k = 1; k < HW; k++) {
            const float4 v = gpart[(w0 + k) * 16 + qd];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            ls += lpart[(w0 + k) * 16 + qd];
        }
        fold();
    }
    if (sg == 0 && mslot < owned) {
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
        ss += __shfl_xor_sync(0x0000ffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
        *reinterpret_cast<uint2*>(out + (int64_t)row * 1024 + mrow * 64 + qd * 4) = pk;
    }
}

__device__ __forceinline__ void wgmma_e4m3_n16(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_e4m3_n16_rs(float* d, const uint32_t* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <int L, int C>
struct WgMtok2Shape {
    static constexpr int W = 2048;
    static constexpr int MAX_KEYS = W + 1;
    static constexpr int PER = (MAX_KEYS + C - 1) / C;
    static constexpr int T = (PER + 63) / 64;
    static constexpr int QROWS = 16;
    static constexpr int SLOTS = (QROWS + C - 1) / C;
    static constexpr int NREC = C;
    static constexpr int RING = T * 64 * 128;
    static constexpr int OFF_V = RING;
    static constexpr int OFF_Q = 2 * RING;
    static constexpr int OFF_PT = OFF_Q + 2 * 1024;
    static constexpr int OFF_RED = OFF_PT + 2 * T * 1024;
    static constexpr int OFF_RO = (OFF_RED + 512 + 15) / 16 * 16;
    static constexpr int OFF_RML = OFF_RO + SLOTS * NREC * 64 * 4;
    static constexpr int OFF_BAR = (OFF_RML + SLOTS * NREC * 8 + 15) / 16 * 16;
    static constexpr int SMEM = OFF_BAR + 16 + 1024;
};

template <int L, int C, int MINB, int LM>
__global__ void __launch_bounds__(256, MINB) slide_wg_mtok2_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = WgMtok2Shape<L, C>;
    constexpr int W = S::W, T = S::T, NREC = S::NREC, SLOTS = S::SLOTS, QROWS = S::QROWS;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = smem_raw;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    float* red = reinterpret_cast<float*>(smem + S::OFF_RED);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    const int cl = blockIdx.x / C;
    const int kh = cl & 1;
    const int tg = cl >> 1;
    const int NG_CL = L / 2;
    const int b = tg / NG_CL;
    const int jt0 = (tg % NG_CL) * 2;
    const int row0 = b * L + jt0;
    const int nblk = jt0 + 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;
    const int owned = rank < QROWS ? (QROWS - 1 - rank) / C + 1 : 0;
    const bool owner = owned > 0;

    const int seq = __ldg(seq_lens + b);
    // Technique: lee101/openkernels docs/ideas.md, speculative page-table fetch; own checked-fallback implementation.
    const int guess = max(0, pts - L);
    const int gcached = min(guess, W - 1 - jt0);
    constexpr int per = T * 64;
    const int glo = min(rank * per, gcached);
    const int ghi = last ? gcached : min((rank + 1) * per, gcached);
    const int gn = ghi - glo;
    int c0 = guess - gcached + glo;
    const int* gpt = page_table + (int64_t)b * pts + c0;
    int pg[T];
#pragma unroll
    for (int u = 0; u < T; u++) {
        const int kr = (tid >> 2) + 64 * u;
        pg[u] = kr < gn ? __ldg(gpt + kr) : 0;
    }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int job = tid >> 3;
    const int njobs = last ? QROWS + 2 * nblk : QROWS;
    const int bi = (job - QROWS) >> 1;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    uint4 raw = make_uint4(0, 0, 0, 0);
    int64_t loc = 0;
    if (job < njobs) {
        const int q_tok = job >> 3, q_h = job & 7;
        const int col = job < QROWS ? (8 * kh + q_h) * 64 : ((job & 1) ? 1152 : 1024) + kh * 64;
        const int qrow = job < QROWS ? (row0 + q_tok) : (b * L + bi);
        raw = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)qrow * 2304 + col) + part);
        if (job >= QROWS && bi >= jt0) loc = __ldg(cache_loc + b * L + bi);
    }

    const int mslot = warp;
    const int m_qrow = rank + C * mslot;
    const int m_tok = m_qrow >> 3;
    const int m_head = 8 * kh + (m_qrow & 7);
    uint32_t graw_x = 0;
    if (warp < owned) {
        graw_x = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)(row0 + m_tok) * 2304 + 1280 + m_head * 64) + lane);
    }

    // Touch the output line at entry so its address translation overlaps the row gathers instead of the final store.
    if (tid == 0 && owner)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (int64_t)(row0 + (rank >> 3)) * 1024 + (8 * kh + (rank & 7)) * 64));
    if (tid == 0 && owner) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(owned * NREC * 264));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    const uint32_t off_base = sbase + (tid >> 2) * 128 + (((kh * 4 + (tid & 3)) ^ ((tid >> 2) & 7)) << 4);
    const uint32_t off_v = sbase + S::OFF_V + (tid >> 2) * 128 + (((kh * 4 + (tid & 3)) ^ ((tid >> 2) & 7) ^ ((tid >> 3) & 4)) << 4);
    const uint8_t* kc_ch = kc + kh * 64 + (tid & 3) * 16;
    const uint8_t* vc_ch = vc + kh * 64 + (tid & 3) * 16;

    int n_c = gn;
    if (seq != guess) {
        const int ncached = min(seq, W - 1 - jt0);
        const int lo = min(rank * per, ncached);
        const int hi = last ? ncached : min((rank + 1) * per, ncached);
        n_c = hi - lo;
        c0 = seq - ncached + lo;
        const int* pt = page_table + (int64_t)b * pts + c0;
#pragma unroll
        for (int u = 0; u < T; u++) {
            const int kr = (tid >> 2) + 64 * u;
            pg[u] = kr < n_c ? __ldg(pt + kr) : 0;
        }
    }
    const int n_t = n_c + (last ? nblk : 0);

    int64_t src_arr[T];
    int nb_arr[T];
#pragma unroll
    for (int u = 0; u < T; u++) {
        const int kr = (tid >> 2) + 64 * u;
        nb_arr[u] = kr < n_c ? 16 : 0;
        src_arr[u] = (int64_t)pg[u] << 7;
        if (kr >= n_c && kr < n_t) continue;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(off_base + u * 8192), "l"(kc_ch + src_arr[u]), "r"(nb_arr[u]));
    }
    asm volatile("cp.async.commit_group;\n" ::);
    // Never taken; ptxas does not move the query's unpack above a branch that holds a fence.
    if (seq < 0) asm volatile("membar.cta;" ::: "memory");

    {
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= QROWS && (job & 1);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job < njobs) {
            float mul = 1.0f / vsc;
            if (!is_v) {
                const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
                const float pos = (float)(seq + (job < QROWS ? (jt0 + (job >> 3)) : bi));
                const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float ang = pos * iv[i];
                    const float k = rintf(ang * 0.15915494309189535f);
                    const float rd = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                    const float s = __sinf(rd), c = __cosf(rd);
                    const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                    x[2 * i] = e * c - o * s;
                    x[2 * i + 1] = e * s + o * c;
                }
                mul = job < QROWS ? 1.0f : 1.0f / ksc;
            }
            uint2 q8;
            q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
            q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
            if (job < QROWS) {
                *reinterpret_cast<uint2*>(Qs + job * 128 + (((kh * 4 + (part >> 1)) ^ (job & 7)) << 4) + (part & 1) * 8) = q8;
            } else {
                const int rr = n_c + bi;
                if (bi >= jt0) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc * 128 + kh * 64 + part * 8) = q8;
                *reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 +
                                          (((kh * 4 + (part >> 1)) ^ (rr & 7) ^ (is_v ? (rr >> 1) & 4 : 0)) << 4) +
                                          (part & 1) * 8) = q8;
            }
        }
    }
#pragma unroll
    for (int u = 0; u < T; u++) {
        const int kr = (tid >> 2) + 64 * u;
        if (kr >= n_c && kr < n_t) continue;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(off_v + u * 8192), "l"(vc_ch + src_arr[u]), "r"(nb_arr[u]));
    }
    asm volatile("cp.async.commit_group;\n" ::);
    cp_wait<1>();
    fence_async();
    __syncthreads();

    const int h = kh;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mrec[2][2];
    const float sl = qk_scale * ksc;
    const uint32_t ptb = sbase + S::OFF_PT;
    uint32_t s[T][4];
    if (warp < 4) {
        const uint32_t k_lo = desc_lo(sbase + h * 64), q_lo = desc_lo(sbase + S::OFF_Q + h * 64);
        float sf[T][8];
        wg_fence();
#pragma unroll
        for (int u = 0; u < T; u++) {
            wgmma_e4m3_n16_f(sf[u], desc(k_lo + u * 512), desc(q_lo), 0);
            wgmma_e4m3_n16_f(sf[u], desc(k_lo + u * 512 + 2), desc(q_lo + 2), 1);
        }
        wg_commit();
        wg_wait<0>();
#pragma unroll
        for (int u = 0; u < T; u++)
#pragma unroll
            for (int r = 0; r < 4; r++)
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(s[u][r]) : "f"(sf[u][2 * r + 1]), "f"(sf[u][2 * r]));

        const int klo0 = max(0, seq + jt0 - (W - 1) - c0);
        const int khi0 = min(n_t, seq + jt0 + 1 - c0);
        const int klo1 = max(0, seq + jt0 + 1 - (W - 1) - c0);
        const int khi1 = min(n_t, seq + jt0 + 2 - c0);
        const unsigned klen0 = (unsigned)max(0, khi0 - klo0);
        const unsigned klen1 = (unsigned)max(0, khi1 - klo1);

        // Own implementation: positive scale commutes with max; fuse it into the FP32 exponent argument.
        uint32_t hm[2] = {0xFC00FC00u, 0xFC00FC00u};
#pragma unroll
        for (int u = 0; u < T; u++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int key = u * 64 + warp * 16 + g + 8 * r;
                s[u][r] = ((unsigned)(key - klo0) < klen0) ? s[u][r] : 0xFC00FC00u;
                hm[0] = hmax2u(hm[0], s[u][r]);
                s[u][2 + r] = ((unsigned)(key - klo1) < klen1) ? s[u][2 + r] : 0xFC00FC00u;
                hm[1] = hmax2u(hm[1], s[u][2 + r]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            hm[j] = hmax2u(hm[j], __shfl_xor_sync(0xffffffffu, hm[j], 4));
            hm[j] = hmax2u(hm[j], __shfl_xor_sync(0xffffffffu, hm[j], 8));
            hm[j] = hmax2u(hm[j], __shfl_xor_sync(0xffffffffu, hm[j], 16));
        }
        if (lane < 4) {
            reinterpret_cast<uint32_t*>(red)[lane * 4 + warp] = hm[0];
            reinterpret_cast<uint32_t*>(red)[16 + lane * 4 + warp] = hm[1];
        }
    }
    cp_wait<0>();
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    __syncthreads();
    if (warp >= 4) {
        return;
    }

    if (warp < 4) {
        uint32_t a[T][8];
#pragma unroll
        for (int u = 0; u < T; u++) vt_frag_pb(a[u], sbase + S::OFF_V + u * 8192, h, warp, lane);
        {
            // No row sums: the gated RMS norm cancels the softmax denominator, and the merge weights come from the
            // slice references alone. The reference is rh - 1543 with rh = 1536 + rn(m sl) in f16, so c2 = 13936 - 8 rh.
            const uint32_t sl2 = h2of(sl, sl), a2 = h2of(8.f * sl, 8.f * sl);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const uint4 r4 = *reinterpret_cast<const uint4*>(red + 16 * j + 4 * t);
                const uint32_t rh = hfma2u(hmax2u(hmax2u(r4.x, r4.y), hmax2u(r4.z, r4.w)), sl2, 0x66006600u);
                const uint32_t c2 = hfma2u(rh, 0xC800C800u, 0x72CE72CEu);
#pragma unroll
                for (int u = 0; u < T; u++)
                    store_pt8p(ptb + u * 2048 + j * 1024, s[u][2 * j], s[u][2 * j + 1], a2, c2, warp, lane);
                const float2 rf = f2ofh(rh);
                mrec[j][0] = rf.x == -INFINITY ? -1e30f : rf.x - 1543.f;
                mrec[j][1] = rf.y == -INFINITY ? -1e30f : rf.y - 1543.f;
            }
        }
        fence_async();
        named_sync(1, 128);
        const uint32_t pt_lo = desc_lo(ptb);
        wg_fence();
#pragma unroll
        for (int u = 0; u < T; u++) {
            wgmma_e4m3_n16_rs(o, a[u], desc(pt_lo + u * 128));
            wgmma_e4m3_n16_rs(o, a[u] + 4, desc(pt_lo + u * 128 + 2));
        }
        wg_commit();
        if (warp == 0 && g == 0) {
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int R = 8 * j + 2 * t + e;
                    const int own = R % C;
                    const int rec = (R / C) * NREC + rank;
                    push2(mapa(sbase + S::OFF_RML + rec * 8, own), mrec[j][e], 0.f, mapa(bar, own));
                }
        }
        wg_wait<0>();
    }

    if (warp < 4) {
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int R = 8 * j + 2 * t + e;
                const int own = R % C;
                const int rec = (R / C) * NREC + rank;
                const uint32_t rbar = mapa(bar, own);
                push2(mapa(sbase + S::OFF_RO + rec * 256 + (warp * 16 + 2 * g) * 4, own), o[4 * j + e], o[4 * j + 2 + e], rbar);
            }
    }
    if (!owner) {
        return;
    }
    if (warp >= owned) return;

    float sig0, sig1;
    {
        asm volatile("" : "+r"(graw_x));
        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&graw_x);
        const float2 g0 = __bfloat1622float2(gv);
        sig0 = 1.0f / (1.0f + __expf(-g0.x));
        sig1 = 1.0f / (1.0f + __expf(-g0.y));
    }

    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");

    const float2* Rs = Rml + warp * NREC;
    const float* Os = Ro + warp * NREC * 64 + 2 * lane;
    float2 ml[NREC], v[NREC];
#pragma unroll
    for (int k = 0; k < NREC; k++) {
        ml[k] = Rs[k];
    }
#pragma unroll
    for (int k = 0; k < NREC; k++) {
        v[k] = *reinterpret_cast<const float2*>(Os + k * 64);
    }
    float M = ml[0].x;
#pragma unroll
    for (int k = 1; k < NREC; k++) M = fmaxf(M, ml[k].x);
    // a = sum w o in raw V units, with vsc moved into eps: a rsqrt(|a|^2 / 64 + eps / vsc^2) equals
    // (vsc a) rsqrt(|vsc a|^2 / 64 + eps), and the dropped denominator is at least 2^6, so eps acts no more than in
    // the reference.
    const float epsv = 1e-5f / (vsc * vsc);
    float w[NREC];
#pragma unroll
    for (int k = 0; k < NREC; k++) w[k] = pow2i(ml[k].x - M);
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int k = 0; k < NREC; k++) {
        a0 += w[k] * v[k].x;
        a1 += w[k] * v[k].y;
    }
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
    const float rn = rsqrtf(ss * (1.0f / 64.0f) + epsv);
    *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)(row0 + m_tok) * 1024 + m_head * 64 + 2 * lane) =
        __floats2bfloat162_rn(a0 * rn * sig0, a1 * rn * sig1);
}

template <int L, int C, int MINB, int PAD, int LM>
cudaLaunchConfig_t wg_config(int batch, cudaStream_t stream, cudaLaunchAttribute* attr) {
    constexpr int RAW_SMEM = (L == 8) ? WgMtok2Shape<L, C>::SMEM : WgShape<L, C>::SMEM;
    constexpr int SMEM = RAW_SMEM > PAD ? RAW_SMEM : PAD;
    static bool configured = false;
    if (!configured) {
        if constexpr (L == 8) {
            auto kern = slide_wg_mtok2_kernel<L, C, MINB, LM>;
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        } else {
            auto kern = slide_wg_kernel<L, C, MINB, LM>;
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        }
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    constexpr int G_CL = (L == 8) ? (L / 2) : L;
    cfg.gridDim = dim3(batch * G_CL * 2 * C, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    add_cpol(cfg, attr);
    return cfg;
}

template <int L, int C, int MINB, int PAD, int LM>
int wg_clusters() {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = wg_config<L, C, MINB, PAD, LM>(1, nullptr, attr);
    int n = 0;
    if constexpr (L == 8) {
        cudaOccupancyMaxActiveClusters(&n, slide_wg_mtok2_kernel<L, C, MINB, LM>, &cfg);
    } else {
        cudaOccupancyMaxActiveClusters(&n, slide_wg_kernel<L, C, MINB, LM>, &cfg);
    }
    return n;
}

template <int L, int C, int MINB, int PAD, int LM>
void launch_wg(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
               void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
               int batch, cudaStream_t stream) {
    cudaLaunchAttribute attr[3];
    cudaLaunchConfig_t cfg = wg_config<L, C, MINB, PAD, LM>(batch, stream, attr);
    if (g_pdl) {
        attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs += 1;
    }
    cudaError_t err;
    if constexpr (L == 8) {
        auto kern = slide_wg_mtok2_kernel<L, C, MINB, LM>;
        err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                 (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    } else {
        auto kern = slide_wg_kernel<L, C, MINB, LM>;
        err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                 (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    }
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_wg launch failed: ") + cudaGetErrorString(err));
    }
}

}  // namespace g111
using namespace g111;

void slide_head(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
                void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
                float qk_scale, int batch, cudaStream_t stream) {
    switch (idx) {
@@HEAD_CASES@@
    }
}

void slide_stream(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
                  void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
                  float qk_scale, int batch, cudaStream_t stream) {
    switch (idx) {
@@STREAM_CASES@@
    }
}

int stream_max_clusters(int idx) {
    switch (idx) {
@@CLUSTER_CASES@@
    }
    return 0;
}

void slide_headvt(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
                  void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
                  float qk_scale, int batch, cudaStream_t stream) {
    switch (idx) {
@@HVT_CASES@@
    }
}

int headvt_max_clusters(int idx) {
    switch (idx) {
@@HVT_CLUSTER_CASES@@
    }
    return 0;
}

void slide_wg(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
              void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
              float qk_scale, int batch, cudaStream_t stream) {
    switch (idx) {
@@WG_CASES@@
    }
}

int wg_max_clusters(int idx) {
    switch (idx) {
@@WG_CLUSTER_CASES@@
    }
    return 0;
}
"""

STREAM_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

void slide_stream(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
                  void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
                  float qk_scale, int batch, cudaStream_t stream);

void slide_decode(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
                  torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
                  torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t idx) {
    slide_stream((int)idx, qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
                 inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(),
                 k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale,
                 (int)seq_lens.size(0), at::cuda::getCurrentCUDAStream());
}

int stream_max_clusters(int idx);
int64_t stream_occupancy(int64_t idx) { return stream_max_clusters((int)idx); }
int headvt_max_clusters(int idx);
int64_t headvt_occupancy(int64_t idx) { return headvt_max_clusters((int)idx); }

void slide_headvt(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
                  void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
                  float qk_scale, int batch, cudaStream_t stream);

void slide_verify_head(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
                       torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
                       torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t idx) {
    slide_headvt((int)idx, qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
                 inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(),
                 k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale,
                 (int)seq_lens.size(0), at::cuda::getCurrentCUDAStream());
}

void slide_head(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
                void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
                float qk_scale, int batch, cudaStream_t stream);

void slide_wg(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
              void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
              float qk_scale, int batch, cudaStream_t stream);
int wg_max_clusters(int idx);
int64_t wg_occupancy(int64_t idx) { return wg_max_clusters((int)idx); }

void slide_wg_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
                  torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
                  torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t idx) {
    slide_wg((int)idx, qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
             inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(),
             k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale,
             (int)seq_lens.size(0), at::cuda::getCurrentCUDAStream());
}

void slide_decode_head(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
                       torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
                       torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t idx) {
    slide_head((int)idx, qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
               inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(),
               k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale,
               (int)seq_lens.size(0), at::cuda::getCurrentCUDAStream());
}
"""

# Decode sliding configs (cluster C, tile rows TR, ring stages ST, min CTAs per SM, launch smem pad, slice warps per
# head NS), each compiled; STREAM_ROUTE maps a batch to its config index (batch 1 to index 0, other batches to index 1
# unless routed). Batches 16 and 32 run one CTA per SM (the pad is above half the SM's shared memory) on 96 SMs in one
# wave: 10.2 us at batch 32 (C 3) and 7.9 us at batch 16 (C 6), against 10.8 and 8.1 at C 8 with 2 to 3 CTAs per SM.
PAD1 = 120 * 1024
STREAM_CONFIGS = [(16, 32, 2, 2, 0, 4, 0), (8, 16, 3, 4, 0, 4, 0), (6, 32, 3, 1, PAD1, 4, 0), (3, 32, 3, 1, PAD1, 4, 0)]
STREAM_ROUTE = {16: 2, 32: 3}
# Verify 1 sliding splits the block by token (last field VT 1): 8 clusters of C 8 at one CTA per SM, each rank's
# whole slice in one 64-row tile per warp (5.7 to 5.9 us against 6.5 to 6.9 for the head-split verify kernel).
VT_CONFIGS = [(8, 64, 2, 1, PAD1, 4, 1)]
VT_BASE = len(STREAM_CONFIGS)
STREAM_CONFIGS = STREAM_CONFIGS + VT_CONFIGS
VT_IDX = 0
# Batch-1 decode sliding head-split configs (cluster C per KV head, slice warps NW, tile rows TR), each compiled;
# HEAD_IDX is routed (4.4 us).
HEAD_CONFIGS = [(16, 2, 64)]
HEAD_IDX = 0
# Verify 1 sliding split by token and KV head: 16 clusters of C, one per (block token, KV head), configs (cluster C,
# slice warps NW, tile rows TR, min CTAs per SM, launch smem pad), each compiled; VERIFY1_HEAD routes HVT_IDX in
# place of the VT 1 stream config.
HVT_CONFIGS = [(8, 4, 64, 2, 0)]
HVT_IDX = 0
VERIFY1_HEAD = True
# Batch-1 head-split sliding on the swap-AB E4M3 warpgroup tile: configs (L, cluster C, min CTAs per SM, launch smem
# pad, lean merge LM: on verify 1 only, 1.06x there, a tie on decode 1; on the decode kernel LM & 3 == 3 takes the
# record max in every lane and shuffles each record's weight once, and LM bit 4 stages the row sums after the PV
# issue), each compiled; WG_VERIFY1 / WG_DECODE1 route a config index in place of the HVT / HEAD kernel when not None.
WG_CONFIGS = [(8, 9, 1, PAD1, 1), (1, 16, 1, 0, 7)]
WG_VERIFY1 = 0
WG_DECODE1 = 1
# Cluster scheduling policy preference per WG config index (0 default, 1 spread, 2 load balancing).
WG_POL = {0: 0, 1: 0}


# The stream configs the 16 tests, 4 edge shapes and 12 scored shapes reach (prepcut_trace.py); only these
# compile.
STREAM_BUILT = (1, 2, 3)


def _stream_cases(fmt):
    return "\n".join(fmt.format(i, *c) for i, c in enumerate(STREAM_CONFIGS) if i in STREAM_BUILT)


STREAM_CPP += r"""
namespace g111 {
void flat_run(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
              void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
              int batch, cudaStream_t stream, float* parts, void* mls, unsigned* tickets);
int flat_occupancy(int idx, int what);
}
void flat_decode(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
                 torch::Tensor kc, torch::Tensor vc, torch::Tensor cache_loc, torch::Tensor ksp, torch::Tensor vsp,
                 torch::Tensor out, double qk_scale, int64_t idx, torch::Tensor parts, torch::Tensor mls, torch::Tensor tickets) {
    g111::flat_run((int)idx,qkv.data_ptr(),seq_lens.data_ptr<int>(),page_table.data_ptr<int>(),(int)page_table.stride(0),
        inv_freq.data_ptr<float>(),kc.data_ptr(),vc.data_ptr(),cache_loc.data_ptr<int64_t>(),ksp.data_ptr<float>(),
        vsp.data_ptr<float>(),out.data_ptr(),(float)qk_scale,(int)qkv.size(0),at::cuda::getCurrentCUDAStream(),
        parts.data_ptr<float>(),mls.data_ptr(),(unsigned*)tickets.data_ptr());
}
int flat_occupancy(int64_t idx, int64_t what) { return g111::flat_occupancy((int)idx,(int)what); }
"""


def _stream_module():
    cpp = STREAM_CPP + "\nvoid set_pdl(bool on);\nvoid set_cpol(int64_t p);\n"
    return _unit(
        name="o50f2_attention_stream_v48",
        cpp_sources=[cpp],
        cuda_sources=[CLUSTER_SRC.replace("@@HEAD_CASES@@", "\n".join(
            f"        case {i}: launch_head<{c}, {nw}, {tr}>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, cache_loc, "
            "ksp, vsp, out, qk_scale, batch, stream); break;" for i, (c, nw, tr) in enumerate(HEAD_CONFIGS[:0]))).replace(
            "@@STREAM_CASES@@", _stream_cases(
            "        case {0}: launch_stream<{1}, {2}, {3}, {4}, {5}, {6}, {7}>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, cache_loc, "
            "ksp, vsp, out, qk_scale, batch, stream); break;")).replace("@@CLUSTER_CASES@@", _stream_cases(
            "        case {0}: return stream_clusters<{1}, {2}, {3}, {4}, {5}, {6}, {7}>();")).replace(
            "@@HVT_CASES@@", "\n".join(
            f"        case {i}: launch_headvt<{', '.join(map(str, c))}>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, "
            "cache_loc, ksp, vsp, out, qk_scale, batch, stream); break;" for i, c in enumerate(HVT_CONFIGS[:0]))).replace(
            "@@HVT_CLUSTER_CASES@@", "\n".join(
            f"        case {i}: return headvt_clusters<{', '.join(map(str, c))}>();" for i, c in enumerate(HVT_CONFIGS[:0]))).replace(
            "@@WG_CASES@@", "\n".join(
            f"        case {i}: launch_wg<{', '.join(map(str, c))}>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, "
            "cache_loc, ksp, vsp, out, qk_scale, batch, stream); break;" for i, c in enumerate(WG_CONFIGS))).replace(
            "@@WG_CLUSTER_CASES@@", "\n".join(
            f"        case {i}: return wg_clusters<{', '.join(map(str, c))}>();" for i, c in enumerate(WG_CONFIGS)))],
        functions=["flat_decode", "flat_occupancy", "slide_decode", "slide_decode_head", "slide_verify_head", "stream_occupancy", "headvt_occupancy",
                   "slide_wg_run", "wg_occupancy", "set_pdl", "set_cpol"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    )

_INV_FREQ = {}


def _inv_freq(theta, device):
    """RoPE inverse frequencies as the reference builds them; a constant per theta."""
    inv = _INV_FREQ.get(theta)
    if inv is None:
        inv = _INV_FREQ[theta] = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
    return inv


# Storage only: no input-derived values survive a call. Each request's last CTA resets its ticket.
# Keyed on device and shape alone and created before any timed call: a CUDA graph captured on a fresh input dict
# would otherwise allocate and zero a workspace keyed on the input inside the graph and pay for it on every replay.
_FLAT_WORK = {}


def _flat_work(device, batch, c):
    key = (device.index, batch, c)
    work = _FLAT_WORK.get(key)
    if work is None:
        work = (torch.empty((batch,16,c,64),device=device,dtype=torch.float32),
                torch.empty((batch,16,c,2),device=device,dtype=torch.float32),
                torch.zeros((batch,32),device=device,dtype=torch.int32))
        _FLAT_WORK[key] = work
    return work
FLAT_CONFIGS = [(16, 1, 64, 8, -1364006025), (8, 2, 64, 3, -1405949065)]
FLAT_ROUTE = {16: 0, 32: 1}


def _flat_decode(data, cfg):
    qkv = data["qkv"]
    batch = cfg["batch"]
    idx = FLAT_ROUTE[batch]
    c = FLAT_CONFIGS[idx][0]
    work = _flat_work(qkv.device, batch, c)
    out = torch.empty((batch,1,1024),dtype=torch.bfloat16,device=qkv.device)
    _STREAM.flat_decode(qkv,data["seq_lens"],data["page_table"],_inv_freq(cfg["rope_theta"],qkv.device),
        data["k_cache"],data["v_cache"],data["cache_loc"],data["k_scale"],data["v_scale"],out,
        cfg["sm_scale"]*cfg["qk_scale_factor"]*LOG2E,idx,*work)
    return out


def _slide_decode(data, cfg):
    batch = cfg["batch"]
    if batch in FLAT_ROUTE:
        return _flat_decode(data, cfg)
    qkv = data["qkv"]
    out = torch.empty((batch, 1, 1024), dtype=torch.bfloat16, device=qkv.device)
    launch, idx = (_STREAM.slide_decode_head, HEAD_IDX) if batch == 1 else (_STREAM.slide_decode, STREAM_ROUTE.get(batch, 1))
    if batch == 1 and WG_DECODE1 is not None:
        launch, idx = _STREAM.slide_wg_run, WG_DECODE1
        _STREAM.set_cpol(WG_POL[idx])
    launch(qkv, data["seq_lens"], data["page_table"], _inv_freq(cfg["rope_theta"], qkv.device), data["k_cache"],
           data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], out,
           cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, idx)
    return out


# One CUDA kernel per verify block on page-1 sliding layers with the 2,048 window: a request is a thread-block
# cluster of C CTAs whose two wgmma warpgroups (one per KV head) attend a slice of the union window, merged through
# distributed shared memory. Above batch 1, K/V stream through a 2-stage cp.async ring and row ownership works for
# any C, so C 7 places all 32 verify clusters in one wave. At batch 1 each request splits by KV head across two
# clusters of 16, with both warpgroups of a CTA on one head at opposite tile parity. Producer warps load the pages
# ahead, issue the rows and transpose V for an E4M3 PV wgmma, with mbarriers in place of per-tile warpgroup
# barriers. Measured 6.3 / 12.4 / 15.7 us at verify 1 / 16 / 32.
# Flat ring configurations built, as (slices C, stages ST, initial issue depth PRE, producer warps PW, CTAs per SM RES).
VFLAT_BUILD = [(8, 4, 4, 2, 1), (8, 2, 2, 2, 2)]

VSLIDE_SRC = r"""
// PDL launch flag, set once from the Python PDL constant.
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
// Cluster scheduling policy preference for the ring launch (0 default, 1 spread, 2 load balancing);
// Luo et al., arXiv 2501.12084, section 7.2.
static int g_ring_policy = 0;
void set_ring_policy(int64_t p) { g_ring_policy = (int)p; }
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace g61pw {

__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Two E4M3 bytes (low byte first) to f16x2 (low half first); exact.
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t pair) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xffffu), __NV_E4M3);
    return (uint32_t)h.x | ((uint32_t)h.y << 16);
}

__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
    return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

// 128-byte rows in shared memory, 16-byte chunks XOR-swizzled by row so ldmatrix and cp.async are conflict-free.
__device__ __forceinline__ int swz(int row, int byte) {
    return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15);
}

__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

__device__ __forceinline__ void push4(uint32_t raddr, float4 v, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 ::"r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

__device__ __forceinline__ void push2(uint32_t raddr, float a, float b, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                 ::"r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}

// Tile engine from evo_g1_0_tc-wgmma-ws-block.py (TILE_ENGINE): descriptors, wgmma, V convert, f16x2 softmax.
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void wgmma_e4m3(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, %32, %33, p, 1, 1;\n}\n"
               : QCONS : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_f16_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_e4m3_n16(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void qk16(float* s, uint32_t q_lo, uint32_t k_lo) {
  wg_fence();
  wgmma_e4m3_n16(s, desc(q_lo), desc(k_lo), 0);
  wgmma_e4m3_n16(s, desc(q_lo + 2), desc(k_lo + 2), 1);
  wg_commit();
}
__device__ __forceinline__ void qk(float* s, uint32_t q_lo, uint32_t k_lo) {
  wg_fence();
  wgmma_e4m3(s, desc(q_lo), desc(k_lo), 0);
  wgmma_e4m3(s, desc(q_lo + 2), desc(k_lo + 2), 1);
  wg_commit();
}
// ROWS 16: threads 0-63 convert rows t & 15 at chunk t >> 4.
template <int ROWS>
__device__ __forceinline__ void v_to_f16(uint32_t vt, uint32_t vst, int h, int t) {
  const int r = t & (ROWS - 1), sw = r & 7;
  if (ROWS == 16 && t >= 64) return;
#pragma unroll
  for (int k = 0; k < (ROWS == 64 ? 2 : 1); ++k) {
    const int ci = ROWS == 64 ? (t >> 6) + 2 * k : t >> 4;
    uint32_t x0, x1, x2, x3;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                 : "r"(vst + r * 128 + (((4 * h + ci) ^ sw) << 4)));
    uint32_t y[8];
    asm("{\n.reg .b16 a, b, c, d, e, f, g, h;\n"
        "mov.b32 {a, b}, %8;\nmov.b32 {c, d}, %9;\nmov.b32 {e, f}, %10;\nmov.b32 {g, h}, %11;\n"
        "cvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\ncvt.rn.f16x2.e4m3x2 %2, c;\ncvt.rn.f16x2.e4m3x2 %3, d;\n"
        "cvt.rn.f16x2.e4m3x2 %4, e;\ncvt.rn.f16x2.e4m3x2 %5, f;\ncvt.rn.f16x2.e4m3x2 %6, g;\ncvt.rn.f16x2.e4m3x2 %7, h;\n}"
        : "=r"(y[0]), "=r"(y[1]), "=r"(y[2]), "=r"(y[3]), "=r"(y[4]), "=r"(y[5]), "=r"(y[6]), "=r"(y[7])
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3));
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci) ^ sw) << 4)),
                 "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci + 1) ^ sw) << 4)),
                 "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
  }
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float2 sum_f16x2(uint32_t x) {
  return __half22float2(*reinterpret_cast<__half2*>(&x));
}
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
template <int G>
__device__ __forceinline__ void exp_pack(const float* x, uint32_t* p, uint32_t* hs) {
  hs[0] = hs[1] = 0;
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      p[2 * g + k] = pack_f16x2(exp2f(x[4 * g + 2 * k]), exp2f(x[4 * g + 2 * k + 1]));
      hs[k] = hadd2(hs[k], p[2 * g + k]);
    }
}
// s is an m64n64 accumulator: s[4g + 2k + e] is row warp*16 + lane/4 + 8k, column 8g + 2(lane%4) + e.
// P = 2^(s * sl + nb) against a per-row reference nb; a row moves its reference to its max (rescaling o and l)
// only when the tile max exceeds it by more than 8 or the tile is forced, so P stays at most 256 in f16.
// The row max is reduced before the exponentials so each runs once (MUFU is the tile's bottleneck).
template <int G>
__device__ __forceinline__ void softmax_f16x2(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
                                              float sl, bool force) {
#pragma unroll
  for (int i = 0; i < 4 * G; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    mx[k] = fmaxf(s[2 * k], s[2 * k + 1]);
#pragma unroll
    for (int g = 1; g < G; ++g) mx[k] = fmaxf(mx[k], fmaxf(s[4 * g + 2 * k], s[4 * g + 2 * k + 1]));
    mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
    mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
  }
  if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool vis = mx[k] != -INFINITY;
      const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
      const float alpha = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
      l[k] *= alpha;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        if (g < G) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
        o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
      }
    }
  }
  uint32_t hs[2];
  exp_pack<G>(s, p, hs);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float2 f = sum_f16x2(hs[k]);
    l[k] += f.x + f.y;
  }
}
// v_lo: descriptor low word of a 128B-swizzled f16 tile [64 keys][64 d], wgmma B MN-major (trans-b).
__device__ __forceinline__ void pv(float* o, const uint32_t* p, uint32_t v_lo) {
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
  wg_commit();
}

// E4M3 PV (from fable_verify_fp8.py). V^T is a 64 d x 64 key E4M3 tile of 8 x 16-byte core matrices, matrix
// (d / 8) * 4 + key / 16 at 128 B each: K-major, no swizzle, LBO 128 B along keys, SBO 512 B along d.
__device__ __forceinline__ uint64_t desc_il(uint32_t addr) {
  return (uint64_t(32u) << 32) | ((addr & 0x3FFFF) >> 4) | (8u << 16);
}
__device__ __forceinline__ void wgmma_e4m3_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3)
       | (__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3) << 16);
}
// One warp transposes key group kg (keys 16 kg .. 16 kg + 15) of KV head h's half of the raw V rows at vs (128-byte
// rows, 16-byte chunks XOR-swizzled by row) into V^T at vt, keys in the order the e4m3 A fragment of P expects
// (logical slot 4t + i of a 16-key group is key 2t + (i & 1) + 8 (i >> 1)). ldmatrix.trans on b16 pairs gives
// (key, key + 1) per d pair; prmt splits the pairs into d rows.
__device__ __forceinline__ void v_transpose(uint32_t vs, uint32_t vt, int h, int kg, int lane) {
  const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
#pragma unroll
  for (int c = 0; c < 4; c += 2) {
    const int key = 16 * kg + 8 * (mi & 1) + ri, chunk = c + (mi >> 1);
    const uint32_t src = vs + key * 128 + (((4 * h + chunk) ^ (key & 7)) << 4);
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src));
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const uint32_t a = cc ? r2 : r0, b = cc ? r3 : r1;
      const int d = 16 * (c + cc) + 2 * j;
      const uint32_t dst = vt + (((d >> 3) * 4 + kg) << 7) + ((d & 7) << 4) + 4 * t;
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst), "r"(prmt(a, b, 0x6420)) : "memory");
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + 16), "r"(prmt(a, b, 0x7531)) : "memory");
    }
  }
}
// Warp w of a warpgroup fills key group w of V^T; on the n16 remainder tile warp 0 transposes keys 0-15 and warp 1
// zeroes keys 16-31, which the single k32 step multiplies by P = 0 (stale bytes could be E4M3 NaN).
template <bool WIDE>
__device__ __forceinline__ void v_fill(uint32_t vs, uint32_t vt, int h, int w, int lane) {
  if (WIDE || w == 0) v_transpose(vs, vt, h, w, lane);
  else if (w == 1) {
    const uint32_t dst = vt + (((lane >> 2) * 4 + 1) << 7) + (lane & 3) * 32;
    asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(dst), "r"(0u) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(dst + 16), "r"(0u) : "memory");
  }
}
// The f16x2 softmax's lazy reference (P at most 2^8), with P packed to E4M3 in the A-fragment order and l summing
// the f32 values; the row max is reduced across the quad only when a lane votes to move its reference.
template <int G>
__device__ __forceinline__ void softmax_fp8(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
                                            float sl, bool force) {
#pragma unroll
  for (int i = 0; i < 4 * G; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    mx[k] = fmaxf(s[2 * k], s[2 * k + 1]);
#pragma unroll
    for (int g = 1; g < G; ++g) mx[k] = fmaxf(mx[k], fmaxf(s[4 * g + 2 * k], s[4 * g + 2 * k + 1]));
  }
  if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -INFINITY;
      const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
      const float alpha = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
      l[k] *= alpha;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        if (g < G) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
        o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4 * G; ++i) s[i] = exp2f(s[i]);
#pragma unroll
  for (int g = 0; g < G; ++g) {
    l[0] += s[4 * g] + s[4 * g + 1];
    l[1] += s[4 * g + 2] + s[4 * g + 3];
  }
#pragma unroll
  for (int kk = 0; kk < (G + 3) / 4; ++kk) {
    const float* x = s + 16 * kk;
    p[4 * kk] = e4m3x4(x[0], x[1], x[4], x[5]);
    p[4 * kk + 1] = e4m3x4(x[2], x[3], x[6], x[7]);
    p[4 * kk + 2] = G > 2 ? e4m3x4(x[8], x[9], x[12], x[13]) : 0u;
    p[4 * kk + 3] = G > 2 ? e4m3x4(x[10], x[11], x[14], x[15]) : 0u;
  }
}
template <bool WIDE>
__device__ __forceinline__ void pv_fp8(float* o, const uint32_t* p, uint32_t vt) {
  wg_fence();
  wgmma_e4m3_rs(o, p, desc_il(vt));
  if (WIDE) wgmma_e4m3_rs(o, p + 4, desc_il(vt + 256));
  wg_commit();
}

template <int L, int C>
struct Shape {
    static constexpr int W = 2048;
    static constexpr int ROWS = L * 16;                    // query rows: token * 16 + head
    // L 8: each rank's cached keys are whole 64-key tiles (PERT); the last rank adds the new keys, and a remainder
    // of up to 16 keys runs as an n16 tile, so a rank holds at most PERT + 16 key rows.
    static constexpr int PERT = ((W - 1 + C - 1) / C + 63) / 64 * 64;
    static constexpr int PER = L == 1 ? (W - 1 + L + C - 1) / C : PERT + 16;  // most keys one rank attends
    static constexpr int NROW = L == 1 ? (PER + 31) / 32 * 32 : PER;
    static constexpr int NG = (NROW + 63) / 64;            // L 8: cp.async groups, one per 64 key rows
    static constexpr int RPR = ROWS / C;                   // output rows each rank merges
    static constexpr int RECV = RPR * C;                   // (row, source rank) records each rank receives
    // Shared memory: K rows, V rows (fp8, swizzled), fp8 queries, received partials (o, then (m, l)), decode
    // slice maxima and sums, mbarrier.
    static constexpr int OFF_V = NROW * 128;
    static constexpr int OFF_Q = 2 * NROW * 128;
    static constexpr int OFF_RO = OFF_Q + ROWS * 64;
    static constexpr int OFF_RML = OFF_RO + RECV * 64 * (L == 1 ? 4 : 2);  // L 8 records: o / l as f16
    static constexpr int OFF_MX = OFF_RML + RECV * 8;
    static constexpr int OFF_BAR = OFF_MX + 2 * 4 * 16 * 4;
    static constexpr int OFF_VH = (OFF_BAR + 16 + 1023) / 1024 * 1024;  // L 8: per-head f16 V tile
    static constexpr int SMEM = L == 1 ? OFF_BAR + 16 : OFF_VH + 2 * 8192;
};

template <int L, int C>
__global__ void __launch_bounds__(256, L == 1 ? 1 : 2) g5w_slide_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = Shape<L, C>;
    constexpr int W = S::W, ROWS = S::ROWS, RPR = S::RPR;
    constexpr int NIT = (S::PER + 31) / 32;
    constexpr int JOBS = ROWS + 4 * L;
    constexpr int JIT = (JOBS + 31) / 32;
    constexpr int GIT = (RPR + 15) / 16;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ks = smem;
    uint8_t* Vs = smem + S::OFF_V;
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
    float* Sl = Mx + 64;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    const int b = blockIdx.x / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;

    // Prologue: the page-table chain starts first; every other load is independent of it.
    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - 1);
    const int per = L == 1 ? (ncached + L + C - 1) / C : S::PERT;
    const int lo = min(rank * per, ncached);
    const int hi = last ? ncached : min((rank + 1) * per, ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? L : 0);
    const int* pt = page_table + (int64_t)b * pts + c0;
    int pg[NIT];
#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int row = L == 1 ? (tid >> 3) + 32 * it : ((tid & 127) >> 2) + 32 * it;
        pg[it] = row < n_c ? __ldg(pt + row) : 0;
    }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int njobs = last ? JOBS : ROWS;
    uint4 raw[JIT];
    int64_t loc[JIT];
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        int tok, col;
        if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
        else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
        else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < njobs) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }
    uint2 graw[GIT];
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const int R = rank + C * slot;
        graw[it] = make_uint2(0, 0);
        if (slot < RPR)
            graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
    }

    // Each rank receives RECV (row, source) records of 64 floats plus (m, l) through st.async on its mbarrier.
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RECV * (L == 1 ? 264 : 136)));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    if constexpr (L == 1) {
#pragma unroll
        for (int it = 0; it < NIT; it++) {
            const int row = (tid >> 3) + 32 * it;
            if (row < n_c) {
                const int64_t src = (int64_t)pg[it] * 128 + part * 16;
                const uint32_t off = row * 128 + ((part ^ (row & 7)) << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    } else {
        // Warpgroup h gathers KV head h's 64 bytes of each K and V row, one commit group per 64-key tile.
        const int chunk = 4 * (tid >> 7) + (tid & 3);
#pragma unroll
        for (int it = 0; it < 2 * S::NG; it++) {
            const int row = ((tid & 127) >> 2) + 32 * it;
            if (it < NIT && row < n_c) {
                const int64_t src = (int64_t)pg[it < NIT ? it : 0] * 128 + chunk * 16;
                const uint32_t off = row * 128 + ((chunk ^ (row & 7)) << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
            }
            if (it & 1) asm volatile("cp.async.commit_group;\n" ::);
        }
    }

    // Padding rows of the last key tile are zeroed so masked keys never multiply a NaN byte.
    const int pend = L == 1 ? (n + 31) & ~31 : (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
    for (int i = tid; i < (pend - n) * 8; i += 256) {
        const int row = n + (i >> 3);
        *reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
    }

    // Per-head rmsnorm, interleaved RoPE at seq + token, E4M3 rounding: queries to Qs; on the last rank the new
    // keys and values to the cache and to this rank's key rows. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= ROWS + 2 * L;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job >= njobs) continue;
        int tok;
        if (job < ROWS) tok = job >> 4;
        else if (!is_v) tok = (job - ROWS) >> 1;
        else tok = (job - ROWS - 2 * L) >> 1;
        float mul = vinv;
        if (!is_v) {
            const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
            const float pos = (float)(seq + tok);
            const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction
                // keeps the fast sin/cos accurate at positions near 1e5 radians.
                const float ang = pos * iv[i];
                const float k = rintf(ang * 0.15915494309189535f);
                const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                const float s = __sinf(red), c = __cosf(red);
                const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                x[2 * i] = e * c - o * s;
                x[2 * i + 1] = e * s + o * c;
            }
            mul = job < ROWS ? 1.0f : kinv;
        }
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        if (job < ROWS) {
            // L 8: a 128B-swizzled [64 rows][128 B] tile, row token * 8 + head % 8, KV head h at byte h * 64.
            if constexpr (L == 1) *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
            else *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
        } else {
            const int h = (job - ROWS) & 1;
            uint8_t* cache = is_v ? vc : kc;
            uint8_t* rows = is_v ? Vs : Ks;
            *reinterpret_cast<uint2*>(cache + loc[it] * 128 + h * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(rows + swz(n_c + tok, h * 64 + part * 8)) = q8;
        }
    }
    // Generic-proxy writes (queries, new rows, padding) become visible to wgmma's async proxy.
    if constexpr (L == 8) fence_async();
    __syncthreads();

    if constexpr (L == 1) {
        // Warp roles. Decode: KV head h, key tiles s, s + 4, ... (four key slices per head, merged in shared memory).
        // Verify: KV head h, query m-tile mt (tokens 2mt and 2mt + 1, eight heads each) over every key tile.
        // Both products run as m16n8k16 f16 MMAs with exact E4M3 -> f16 operands and FP32 accumulation. QK's k
        // index is permuted so a k-step's B fragment is one ldmatrix register: virtual k 2t + e <-> dim 4t + e and
        // 2t + 8 + e <-> dim 4t + 2 + e within each 16-dim chunk. PV's V^T fragments come from ldmatrix.trans
        // on byte pairs, so n-tile (c, par) holds dims 16c + 2n + par.
        constexpr int SL = L == 1 ? 4 : 1;
        const int h = warp & 1;
        const int s = L == 1 ? warp >> 1 : 0;
        const int mt = L == 1 ? 0 : warp >> 1;
        const float scale = qk_scale * ksc;
        const int R0 = L == 1 ? h * 8 + g : (2 * mt) * 16 + h * 8 + g;
        const int R1 = R0 + 16;
        uint32_t qf[4][4];
        {
            const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
            const uint32_t* q1 = reinterpret_cast<const uint32_t*>(Qs + (L == 1 ? R0 : R1) * 64);
#pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                const uint32_t w0 = q0[kc * 4 + t], w1 = L == 1 ? 0u : q1[kc * 4 + t];
                qf[kc][0] = e4m3x2_to_h2(w0);
                qf[kc][1] = e4m3x2_to_h2(w1);
                qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
                qf[kc][3] = e4m3x2_to_h2(w1 >> 16);
            }
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
        __syncthreads();
        const int lr = lane & 7, li = lane >> 3;
        const uint32_t koff = sbase + lr * 128 + (((h * 4 + li) ^ lr) << 4);
        const uint32_t voff = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + (li >> 1)) ^ lr) << 4);
        const uint32_t voff2 = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
        float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][2][4];
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int par = 0; par < 2; par++)
#pragma unroll
                for (int e = 0; e < 4; e++) o[c][par][e] = 0.f;
        // Keys at positions c0 + idx in steps of 32; a step needs masks only at the window's edges or the rank's end.
        // m is kept in scaled log2 units; the scale is folded into the exponent's FMA.
        const int jmax = L - 1;
        const int nstep = (n + 31) >> 5;
        auto step = [&](const int kr, auto masked) {
            uint32_t kq[4][4], vq[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) ldsm4(kq[nt], koff + (kr + nt * 8) * 128);
            ldsm4t(vq[0], voff + kr * 128);
            ldsm4t(vq[1], voff2 + kr * 128);
            ldsm4t(vq[2], voff + (kr + 16) * 128);
            ldsm4t(vq[3], voff2 + (kr + 16) * 128);
            float sc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
#pragma unroll
                for (int e = 0; e < 4; e++) sc[nt][e] = 0.f;
#pragma unroll
                for (int kc = 0; kc < 4; kc++)
                    mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
            }
            constexpr int HALVES = L == 1 ? 1 : 2;
#pragma unroll
            for (int half = 0; half < HALVES; half++) {
                const int p = seq + (L == 1 ? 0 : 2 * mt + half);
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        float v = sc[nt][half * 2 + e];
                        if constexpr (decltype(masked)::value) {
                            const int idx = kr + nt * 8 + 2 * t + e;
                            const int kpos = c0 + idx;
                            v = (idx < n && kpos <= p && kpos > p - W) ? v : -INFINITY;
                            sc[nt][half * 2 + e] = v;
                        }
                        mx = fmaxf(mx, v);
                    }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float mnew = fmaxf(m[half], mx * scale);
                const float alpha = exp2f(m[half] - mnew);
                m[half] = mnew;
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const float pe = exp2f(fmaf(sc[nt][half * 2 + e], scale, -mnew));
                        sc[nt][half * 2 + e] = pe;
                        sum += pe;
                    }
                l[half] = l[half] * alpha + sum;
#pragma unroll
                for (int c = 0; c < 4; c++)
#pragma unroll
                    for (int par = 0; par < 2; par++) {
                        o[c][par][half * 2] *= alpha;
                        o[c][par][half * 2 + 1] *= alpha;
                    }
            }
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), L == 1 ? 0u : pack_h2(sc[2 * ks][2], sc[2 * ks][3]),
                                        pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]),
                                        L == 1 ? 0u : pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3])};
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
                    for (int par = 0; par < 2; par++) {
                        const uint32_t sel = par ? 0x31u : 0x20u;
                        mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
                    }
                }
            }
        };
        for (int tt = s; tt < nstep; tt += SL) {
            const int kr = tt * 32;
            if (kr + 32 <= n && c0 + kr > seq + jmax - W && c0 + kr + 31 <= seq) step(kr, std::false_type{});
            else step(kr, std::true_type{});
        }
#pragma unroll
        for (int half = 0; half < 2; half++) {
            l[half] += __shfl_xor_sync(0xffffffffu, l[half], 1);
            l[half] += __shfl_xor_sync(0xffffffffu, l[half], 2);
        }

        // Partials go to the rank that owns each row: row R to rank R % C, record (R / C) * C + this rank.
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (L == 1) {
            // Four key slices per head share a max; their rescaled sums meet in shared memory (over the K rows).
            float* Sb = reinterpret_cast<float*>(Ks);
            if (t == 0) Mx[s * 16 + R0] = m[0];
            __syncthreads();
            const float M = fmaxf(fmaxf(Mx[R0], Mx[16 + R0]), fmaxf(Mx[32 + R0], Mx[48 + R0]));
            const float f = exp2f(m[0] - M);
#pragma unroll
            for (int c = 0; c < 4; c++)
                *reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + 16 * c + 4 * t) =
                    make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
            if (t == 0) Sl[s * 16 + R0] = l[0] * f;
            __syncthreads();
            const int R = tid >> 4, q = tid & 15;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int sl = 0; sl < 4; sl++) {
                const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + 4 * q);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
            }
            const int owner = R % C, rec = (R / C) * C + rank;
            const uint32_t rbar = mapa(bar, owner);
            push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
            if (q == 0) {
                const float Mr = fmaxf(fmaxf(Mx[R], Mx[16 + R]), fmaxf(Mx[32 + R], Mx[48 + R]));
                push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, Sl[R] + Sl[16 + R] + Sl[32 + R] + Sl[48 + R], rbar);
            }
        }
    } else {
        // Warpgroup h runs KV head h over this rank's slice in 64-key tiles: S = Q K^T as two e4m3 wgmmas
        // (Q row r is token r / 8, query head 8h + r % 8), the f16x2 lazy-rescale softmax, V converted to an f16
        // tile, then O += P V as four f16 wgmmas with P from registers. Tile i is its own cp.async group.
        constexpr int NG = S::NG;
        const int h = tid >> 7, tw = tid & 127, w = tw >> 5;
        const float sl = qk_scale * ksc;
        const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
        const uint32_t vt = sbase + S::OFF_VH + h * 8192, v_lo = desc_lo(vt);
        float o[32], sacc[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
        uint32_t p[16];
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
        // A runtime loop: under a cold L2 every straight-line instruction is fetched from HBM, so an unrolled
        // tile loop costs about a microsecond per tile in instruction misses.
        auto tile = [&](const int i, auto masked, auto wide) {
            constexpr bool WIDE = decltype(wide)::value;
            constexpr int G = WIDE ? 8 : 2;
            [&]<int... K>(std::integer_sequence<int, K...>) { ((NG - 1 - i == K ? cp_wait<K>() : void()), ...); }(
                std::make_integer_sequence<int, NG>{});
            fence_async();
            named_sync(1 + h, 128);
            if constexpr (WIDE) qk(sacc, q_lo, k_lo + i * 512);
            else qk16(sacc, q_lo, k_lo + i * 512);
            v_to_f16<WIDE ? 64 : 16>(vt, sbase + S::OFF_V + i * 8192, h, tw);
            fence_async();
            named_sync(1 + h, 128);
            wg_wait<0>();
            const int kr = 64 * i;
            if constexpr (decltype(masked)::value) {
#pragma unroll
                for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
                    for (int k = 0; k < 2; ++k)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
                            if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
                        }
            }
            softmax_f16x2<G>(sacc, p, nb, has, l, o, sl, i == 0 || decltype(masked)::value);
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < G / 2; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
            wg_commit();
            wg_wait<0>();
        };
        // Masks only at the window's lower edge (rank 0), the causal new keys and the slice tail.
        const int nfull = n >> 6, rem = n & 63;
        for (int i = 0; i < nfull; ++i) {
            const int kr = 64 * i;
            if (c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq) tile(i, std::false_type{}, std::true_type{});
            else tile(i, std::true_type{}, std::true_type{});
        }
        if (rem > 16) tile(nfull, std::true_type{}, std::true_type{});
        else if (rem > 0) tile(nfull, std::true_type{}, std::false_type{});

        // Partials: o / l as f16 and (m, l), m = -nb in scaled log2 units. Rows are staged by owner rank (R % C)
        // and slot (R / C) in both f16 V tiles and the query tile, free once both warpgroups are done, so each
        // owner gets one bulk copy of its o rows and one of its (m, l) pairs; L 8 records are [source][slot].
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float lk = l[k];
            lk += __shfl_xor_sync(0xffffffffu, lk, 1);
            lk += __shfl_xor_sync(0xffffffffu, lk, 2);
            const float inv = lk > 0.f ? 1.f / lk : 0.f;
            const int R = (2 * w + k) * 16 + h * 8 + g;
            const int row = (R % C) * RPR + R / C;
#pragma unroll
            for (int g8 = 0; g8 < 8; ++g8)
                *reinterpret_cast<uint32_t*>(smem + S::OFF_VH + row * 128 + (8 * g8 + 2 * t) * 2) =
                    pack_f16x2(o[4 * g8 + 2 * k] * inv, o[4 * g8 + 2 * k + 1] * inv);
            if (t == 0) *reinterpret_cast<float2*>(Qs + row * 8) = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
        }
        fence_async();
        __syncthreads();
        for (int ow = warp; lane == 0 && ow < C; ow += 8) {
            const uint32_t rbar = mapa(bar, ow);
            asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         ::"r"(mapa(sbase + S::OFF_RO + rank * RPR * 128, ow)), "r"(sbase + S::OFF_VH + ow * RPR * 128),
                         "n"(RPR * 128), "r"(rbar) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         ::"r"(mapa(sbase + S::OFF_RML + rank * RPR * 8, ow)), "r"(sbase + S::OFF_Q + ow * RPR * 8),
                         "n"(RPR * 8), "r"(rbar) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
    }

    // Wait for every record addressed to this rank, then merge, rmsnorm and gate. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const bool valid = slot < RPR;
        const int sv = valid ? slot : 0;
        const int R = rank + C * sv;
        float2 ml[C];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < C; c++) {
            ml[c] = Rml[L == 1 ? sv * C + c : c * RPR + sv];
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; c++) {
            float w = exp2f(ml[c].x - M);
            ls += w * ml[c].y;
            float4 v;
            if constexpr (L == 1) {
                v = *reinterpret_cast<const float4*>(Ro + (sv * C + c) * 64 + 4 * qd);
            } else {
                const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * RPR + sv) * 64 + 4 * qd) * 2);
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                v = make_float4(a.x, a.y, b2.x, b2.y);
                w *= ml[c].y;
            }
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
        if (valid) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
        }
    }
    if constexpr (L == 8) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

template <int L, int C>
void g5w_launch_slide(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                  void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                  int batch, cudaStream_t stream) {
    constexpr int SMEM = Shape<L, C>::SMEM;
    auto kern = g5w_slide_kernel<L, C>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                         (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_cluster launch failed: ") + cudaGetErrorString(err));
    }
}

template <int L, int C>
int g5w_occupancy_slide() {
    auto kern = g5w_slide_kernel<L, C>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Shape<L, C>::SMEM);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(C * 32, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = Shape<L, C>::SMEM;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int num = 0;
    cudaOccupancyMaxActiveClusters(&num, kern, &cfg);
    return num;
}


// Gen 5 ring kernel (no producer warps), kept for the route where it wins.

// Verify (L 8) ring kernel: a request is a cluster of C CTAs (any C up to 16). The union window's 64-key tiles are
// sliced whole across ranks; each rank streams its K/V tiles through a ring of ST cp.async stages (64 rows of both
// heads' 128-byte K and V, 16 KB per stage), so shared memory no longer scales with the slice. Row R of the 128
// output rows (token * 16 + head) is merged by rank R % C at slot R / C.
template <int C, int ST>
struct Ring8 {
    static constexpr int W = 2048, L = 8, ROWS = 128;
    static constexpr int TMAX = (W - 1 + L + 63) / 64;     // 33 union tiles at a full window
    static constexpr int MAXT = (TMAX + C - 1) / C;        // most tiles one rank holds
    static constexpr int NIT = 2 * MAXT;                   // page entries per thread: two rows per tile
    static constexpr int SL = (ROWS + C - 1) / C;          // most rows one rank merges
    static constexpr int RQ = ROWS / C, RRM = ROWS % C;    // rank r merges RQ + (r < RRM) rows
    static constexpr int OFF_Q = ST * 16384;
    static constexpr int OFF_VH = OFF_Q + 8192;            // per-head f16 V tile; o staging after the loop
    static constexpr int OFF_RO = OFF_VH + 16384;          // records [source][slot], 64 f16
    static constexpr int OFF_RML = OFF_RO + C * SL * 128;  // records [source][slot], (m, l) padded to 16 B
    static constexpr int OFF_NEW = OFF_RML + C * SL * 16;  // the last rank's new K rows, then V rows (unswizzled)
    static constexpr int OFF_BAR = OFF_NEW + 2048;
    static constexpr int SMEM = OFF_BAR + 16;
};

template <int C, int ST>
__global__ void __launch_bounds__(256, 2) g6o_r_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = Ring8<C, ST>;
    constexpr int L = 8, W = S::W, ROWS = S::ROWS, SL = S::SL, NIT = S::NIT;
    constexpr int JOBS = ROWS + 4 * L;
    constexpr int JIT = (JOBS + 31) / 32;
    constexpr int GIT = (SL + 15) / 16;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* Qs = smem + S::OFF_Q;
    uint8_t* Nw = smem + S::OFF_NEW;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    const int b = blockIdx.x / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;
    const int h = tid >> 7, tw = tid & 127, w = tw >> 5;
    // Warpgroup h moves KV head h's 64 bytes of each K and V row: thread rows prow and prow + 32 of a tile.
    const int prow = tw >> 2, chunk = 4 * h + (tw & 3);

    // Prologue: the page-table chain starts first; every other load is independent of it.
    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - 1);
    const int T = (ncached + L + 63) >> 6;
    const int lo = min(64 * (rank * T / C), ncached);
    const int hi = last ? ncached : min(64 * ((rank + 1) * T / C), ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? L : 0);
    const int cnt = S::RQ + (rank < S::RRM ? 1 : 0);
    const int* pt = page_table + (int64_t)b * pts + c0;
    int pg[NIT];
#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int row = prow + 32 * it;
        pg[it] = row < n_c ? __ldg(pt + row) : 0;
    }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int njobs = last ? JOBS : ROWS;
    uint4 raw[JIT];
    int64_t loc[JIT];
    // PDL: the code above reads only the page table, seq_lens, the scales and cached rows; qkv comes from the
    // previous kernel, so every thread waits for it here and dependents may launch from here on.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        int tok, col;
        if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
        else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
        else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < njobs) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }
    uint2 graw[GIT];
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const int R = rank + C * slot;
        graw[it] = make_uint2(0, 0);
        if (slot < cnt)
            graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
    }

    // Each rank receives cnt * C records of 128 B of o plus 16 B of (m, l) by bulk copy on its mbarrier.
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(cnt * C * 144));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    // Tile i fills stage i % ST: cached rows by cp.async, the new keys from Nw and the padding rows of the last
    // tile as zeros (so masked keys never multiply a NaN byte) by generic stores.
    const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
    auto fill_async = [&](const int tile, const int stage, const int p0, const int p1) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int row = prow + 32 * k, gr = 64 * tile + row;
            if (gr < n_c) {
                const int64_t src = (int64_t)(k ? p1 : p0) * 128 + chunk * 16;
                const uint32_t off = sbase + stage * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(off), "l"(kc + src));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(off + 8192), "l"(vc + src));
            }
        }
    };
    auto fill_sync = [&](const int tile, const int stage) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int row = prow + 32 * k, gr = 64 * tile + row;
            if (gr >= n_c && gr < pend) {
                uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (gr < n) {
                    kv = *reinterpret_cast<const uint4*>(Nw + (gr - n_c) * 128 + chunk * 16);
                    vv = *reinterpret_cast<const uint4*>(Nw + 1024 + (gr - n_c) * 128 + chunk * 16);
                }
                uint8_t* dst = smem + stage * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
                *reinterpret_cast<uint4*>(dst) = kv;
                *reinterpret_cast<uint4*>(dst + 8192) = vv;
            }
        }
    };
    // Tile 0 alone is issued here and tiles 1 .. ST - 1 once it has landed, so the launch burst is one tile.
    fill_async(0, 0, pg[0], pg[1]);
    asm volatile("cp.async.commit_group;\n" ::);

    // Per-head rmsnorm, interleaved RoPE at seq + token, E4M3 rounding: queries to Qs; on the last rank the new
    // keys and values to the cache and to Nw. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= ROWS + 2 * L;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job >= njobs) continue;
        int tok;
        if (job < ROWS) tok = job >> 4;
        else if (!is_v) tok = (job - ROWS) >> 1;
        else tok = (job - ROWS - 2 * L) >> 1;
        float mul = vinv;
        if (!is_v) {
            const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
            const float pos = (float)(seq + tok);
            const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction
                // keeps the fast sin/cos accurate at positions near 1e5 radians.
                const float ang = pos * iv[i];
                const float k = rintf(ang * 0.15915494309189535f);
                const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                const float s = __sinf(red), c = __cosf(red);
                const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                x[2 * i] = e * c - o * s;
                x[2 * i + 1] = e * s + o * c;
            }
            mul = job < ROWS ? 1.0f : kinv;
        }
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        if (job < ROWS) {
            // A 128B-swizzled [64 rows][128 B] tile, row token * 8 + head % 8, KV head h at byte h * 64.
            *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
        } else {
            const int hh = (job - ROWS) & 1;
            uint8_t* cache = is_v ? vc : kc;
            *reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(Nw + (is_v ? 1024 : 0) + tok * 128 + hh * 64 + part * 8) = q8;
        }
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < ST; s++) fill_sync(s, s);
    // Generic-proxy writes (queries, new rows, padding) become visible to wgmma's async proxy.
    fence_async();
    __syncthreads();

    // Warpgroup h runs KV head h over this rank's tiles: S = Q K^T as two e4m3 wgmmas (Q row r is token r / 8,
    // query head 8h + r % 8), the f16x2 lazy-rescale softmax, V converted to an f16 tile, then O += P V as four f16
    // wgmmas with P from registers. Tile i is cp.async group i; one group is committed per tile, so tile i has
    // landed once at most ST - 1 groups are pending.
    const float sl = qk_scale * ksc;
    const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
    const uint32_t vt = sbase + S::OFF_VH + h * 4096;
    float o[32], sacc[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
    uint32_t p[8];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    // A runtime loop: under a cold L2 every straight-line instruction is fetched from HBM, so an unrolled
    // tile loop costs about a microsecond per tile in instruction misses.
    auto tile = [&](const int i, auto masked, auto wide) {
        constexpr bool WIDE = decltype(wide)::value;
        constexpr int G = WIDE ? 8 : 2;
        const int s = i % ST;
        if (i == 0) cp_wait<0>();
        else cp_wait<ST - 1>();
        fence_async();
        named_sync(1 + h, 128);
        if (i == 0) {
#pragma unroll
            for (int s1 = 1; s1 < ST; s1++) {
                fill_async(s1, s1, pg[2 * s1 < NIT ? 2 * s1 : 0], pg[2 * s1 + 1 < NIT ? 2 * s1 + 1 : 0]);
                asm volatile("cp.async.commit_group;\n" ::);
            }
        }
        if constexpr (WIDE) qk(sacc, q_lo, k_lo + s * 1024);
        else qk16(sacc, q_lo, k_lo + s * 1024);
        v_fill<WIDE>(sbase + s * 16384 + 8192, vt, h, w, lane);
        wg_wait<0>();
        fence_async();
        named_sync(1 + h, 128);
        // Stage s is free in this warpgroup's half: refill it with tile i + ST, whose pages are pg[2ST] and
        // pg[2ST + 1] after i shifts.
        fill_async(i + ST, s, 2 * ST < NIT ? pg[2 * ST < NIT ? 2 * ST : 0] : 0, 2 * ST + 1 < NIT ? pg[2 * ST + 1 < NIT ? 2 * ST + 1 : 0] : 0);
        fill_sync(i + ST, s);
        asm volatile("cp.async.commit_group;\n" ::);
#pragma unroll
        for (int j = 0; j + 2 < NIT; j++) pg[j] = pg[j + 2];
        const int kr = 64 * i;
        if constexpr (decltype(masked)::value) {
#pragma unroll
            for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
                for (int k = 0; k < 2; ++k)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
                        if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
                    }
        }
        softmax_fp8<G>(sacc, p, nb, has, l, o, sl, i == 0 || decltype(masked)::value);
        pv_fp8<WIDE>(o, p, vt);
        wg_wait<0>();
    };
    // Masks only at the window's lower edge, the causal new keys and the slice tail.
    const int nfull = n >> 6, rem = n & 63;
    for (int i = 0; i < nfull; ++i) {
        const int kr = 64 * i;
        if (c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq) tile(i, std::false_type{}, std::true_type{});
        else tile(i, std::true_type{}, std::true_type{});
    }
    if (rem > 16) tile(nfull, std::true_type{}, std::true_type{});
    else if (rem > 0) tile(nfull, std::true_type{}, std::false_type{});

    // Partials: o / l as f16 and (m, l), m = -nb in scaled log2 units, staged in owner order (row R at
    // pre(R % C) + R / C, pre(r) = r * RQ + min(r, RRM)) in the f16 V tiles and the query tile, free once both
    // warpgroups are done, so each owner gets one bulk copy of its o rows and one of its (m, l) records.
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float lk = l[k];
        lk += __shfl_xor_sync(0xffffffffu, lk, 1);
        lk += __shfl_xor_sync(0xffffffffu, lk, 2);
        const float il = lk > 0.f ? 1.f / lk : 0.f;
        const int R = (2 * w + k) * 16 + h * 8 + g;
        const int ow = R % C;
        const int row = ow * S::RQ + min(ow, S::RRM) + R / C;
#pragma unroll
        for (int g8 = 0; g8 < 8; ++g8)
            *reinterpret_cast<uint32_t*>(smem + S::OFF_VH + row * 128 + (8 * g8 + 2 * t) * 2) =
                pack_f16x2(o[4 * g8 + 2 * k] * il, o[4 * g8 + 2 * k + 1] * il);
        if (t == 0) *reinterpret_cast<float4*>(Qs + row * 16) = make_float4(lk > 0.f ? -nb[k] : -1e30f, lk, 0.f, 0.f);
    }
    fence_async();
    __syncthreads();
    for (int ow = warp; lane == 0 && ow < C; ow += 8) {
        const uint32_t rbar = mapa(bar, ow);
        const int pre = ow * S::RQ + min(ow, S::RRM), oc = S::RQ + (ow < S::RRM ? 1 : 0);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(mapa(sbase + S::OFF_RO + rank * SL * 128, ow)), "r"(sbase + S::OFF_VH + pre * 128),
                     "r"(oc * 128), "r"(rbar) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(mapa(sbase + S::OFF_RML + rank * SL * 16, ow)), "r"(sbase + S::OFF_Q + pre * 16),
                     "r"(oc * 16), "r"(rbar) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    // Wait for every record addressed to this rank, then merge, rmsnorm and gate. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const bool valid = slot < cnt;
        const int sv = valid ? slot : 0;
        const int R = rank + C * sv;
        float2 ml[C];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < C; c++) {
            ml[c] = *reinterpret_cast<const float2*>(smem + S::OFF_RML + (c * SL + sv) * 16);
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; c++) {
            const float wl = exp2f(ml[c].x - M) * ml[c].y;
            ls += wl;
            const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * SL + sv) * 64 + 4 * qd) * 2);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
        if (valid) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
        }
    }
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

template <int C, int ST>
static cudaLaunchConfig_t g6o_rconfig(int batch, cudaLaunchAttribute* attr) {
    static bool configured = false;
    if (!configured) {
        auto kern = g6o_r_kernel<C, ST>;
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring8<C, ST>::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = Ring8<C, ST>::SMEM;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

template <int C, int ST>
void g6o_rlaunch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                int batch, cudaStream_t stream) {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = g6o_rconfig<C, ST>(batch, attr);
    cfg.stream = stream;
    if (g_pdl) {
        attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs += 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, g6o_r_kernel<C, ST>, (const __nv_bfloat16*)qkv, seq_lens, page_table,
                                         pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp,
                                         (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_ring launch failed: ") + cudaGetErrorString(err));
    }
}

template <int C, int ST>
int g6o_roccupancy() {
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = g6o_rconfig<C, ST>(32, attr);
    int num = 0;
    cudaOccupancyMaxActiveClusters(&num, g6o_r_kernel<C, ST>, &cfg);
    return num;
}

#define G5_RING_CONFIGS(X)
#define RING_INST(C, ST) template void g6o_rlaunch<C, ST>(const void*, const int*, const int*, int, const float*, \
    void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t); \
    template int g6o_roccupancy<C, ST>();
G5_RING_CONFIGS(RING_INST)

__device__ __forceinline__ void bar_init(uint32_t a, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// The barrier's pending count drops once every cp.async this thread issued before it has landed.
__device__ __forceinline__ void bar_cp_arrive(uint32_t a) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const uint8_t* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
// Keys 16-31 of a V^T tile are zeroed for the n16 remainder tile, whose single k32 step multiplies them by P = 0
// (stale bytes could be E4M3 NaN).
__device__ __forceinline__ void vt_zero_hi(uint32_t vt, int lane) {
    const uint32_t dst = vt + (((lane >> 2) * 4 + 1) << 7) + (lane & 3) * 32;
    asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(dst), "r"(0u) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(dst + 16), "r"(0u) : "memory");
}
template <int THREADS, int MINB>
constexpr int g6_regs() { return (65536 / (MINB * THREADS) / 8 * 8) > 248 ? 248 : (65536 / (MINB * THREADS) / 8 * 8); }

// Verify blocks split by KV head across two clusters: cluster (b, h) of C CTAs serves request b, KV head h only,
// with the rank's whole slice resident. PW producer warps after the two consumer warpgroups issue every tile's
// cp.async at once (tile order), then per tile wait for it to land, transpose V into that tile's V^T and arrive on
// full[i]; consumer warpgroup par runs tiles of parity par (g3t's exact pair merge). Rows R = token * 8 + head % 8
// are merged by rank R % C.
template <int C>
struct ShapeH6 {
    using B = Shape<8, C>;
    static constexpr int W = 2048, ROWS = 64;
    static constexpr int PERT = B::PERT, NROW = B::NROW, NG = B::NG;
    static constexpr int RPR = (ROWS + C - 1) / C;
    static constexpr int RECV = RPR * C;
    static constexpr int OFF_V = NROW * 128;
    static constexpr int OFF_Q = 2 * NROW * 128;
    static constexpr int OFF_RO = OFF_Q + 8192;
    static constexpr int OFF_RML = OFF_RO + RECV * 128;
    static constexpr int OFF_BAR = OFF_RML + RECV * 8;                       // merge, full[NG], landed[NG][2]
    static constexpr int OFF_VT = (OFF_BAR + 8 + 24 * NG + 1023) / 1024 * 1024;  // V^T per tile; o staging
    static constexpr int OFF_X = OFF_VT + (NG * 4096 > 16384 ? NG * 4096 : 16384);  // 128 x (o[32], l[2], m[2])
    static constexpr int SMEM = OFF_X + 36 * 128 * 4;
    static_assert(RECV * 128 <= 16384, "staged o rows fit the V^T area");
};

template <int C, int PW>
__global__ void __launch_bounds__(256 + 32 * PW, 1) g6h_slide_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    constexpr int L = 8;
    using S = ShapeH6<C>;
    constexpr int W = S::W, ROWS = S::ROWS, RPR = S::RPR, NG = S::NG;
    constexpr int JOBS = ROWS + 2 * L;
    constexpr int JIT = (JOBS + 31) / 32;
    constexpr int RW = 64 / PW;  // rows of each tile one producer warp moves
    static_assert(RPR <= 16, "one merge row per 16 lanes");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* Ks = smem;
    uint8_t* Vs = smem + S::OFF_V;
    uint8_t* Qs = smem + S::OFF_Q;
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;
    const uint32_t full = bar + 8, landed = full + 8 * NG;  // full[i] at + 8 i, landed[i][pw] at + 16 i + 8 pw

    const int rank = blockIdx.x % C;
    const int h = (blockIdx.x / C) & 1;
    const int b = blockIdx.x / (2 * C);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const int par = tid >> 7, tw = tid & 127, w = tw >> 5;
    const bool producer = warp >= 8;
    const int pw = warp - 8;
    const bool last = rank == C - 1;

    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - 1);
    const int lo = min(rank * S::PERT, ncached);
    const int hi = last ? ncached : min((rank + 1) * S::PERT, ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? L : 0);
    const int ntile = (n + 63) >> 6;
    const int* pt = page_table + (int64_t)b * pts + c0;

    if (producer) {
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < NG; i++) bar_init(landed + 16 * i + 8 * pw, 32);
            if (pw == 0) {
#pragma unroll
                for (int i = 0; i < NG; i++) bar_init(full + 8 * i, PW);
            }
        }
        __syncwarp();
        // Warp pw moves rows RW pw + lane / 4 + 8 j of every tile, head h's chunk 4 h + lane % 4.
        int pg[NG][2 / PW];
#pragma unroll
        for (int i = 0; i < NG; i++)
#pragma unroll
            for (int k = 0; k < 2 / PW; k++) {
                const int gr = 64 * i + RW * pw + lane + 32 * k;
                pg[i][k] = gr < n_c ? __ldg(pt + gr) : 0;
            }
        const int chunk = 4 * h + (lane & 3);
#pragma unroll
        for (int i = 0; i < NG; i++) {
            if (i < ntile) {
#pragma unroll
                for (int j = 0; j < RW / 8; j++) {
                    const int r = (lane >> 2) + 8 * j, row = 64 * i + RW * pw + r;
                    const int page = __shfl_sync(0xffffffffu, pg[i][j >> 2], r & 31);
                    if (row < n_c) {
                        const int64_t src = (int64_t)page * 128 + chunk * 16;
                        const uint32_t off = sbase + row * 128 + ((chunk ^ (row & 7)) << 4);
                        cp16(off, kc + src);
                        cp16(off + S::OFF_V, vc + src);
                    }
                }
                bar_cp_arrive(landed + 16 * i + 8 * pw);
            }
        }
    }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int njobs = producer ? 0 : last ? JOBS : ROWS;
    // Jobs: query row tok * 8 + i (query head 8h + i), then the new key and value of each token for head h.
    uint4 raw[JIT];
    int64_t loc[JIT];
    // PDL: the code above reads only the page table, seq_lens, the scales and cached rows; qkv comes from the
    // previous kernel, so every thread waits for it here and dependents may launch from here on.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        int tok, col;
        if (job < ROWS) { tok = job >> 3; col = (8 * h + (job & 7)) * 64; }
        else if (job < ROWS + L) { tok = job - ROWS; col = 1024 + h * 64; }
        else { tok = job - ROWS - L; col = 1152 + h * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < njobs) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }
    const int gslot = tid >> 4;
    const int gR = rank + C * gslot;
    const bool gvalid = gslot < RPR && gR < ROWS;
    uint2 graw = make_uint2(0, 0);
    if (gvalid)
        graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + (gR >> 3)) * 2304 + 1280 +
                                                    (8 * h + (gR & 7)) * 64) + (tid & 15));

    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RECV * 136));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    if (!producer) {
        // Padding rows of the last key tile are zeroed so masked keys never multiply a NaN byte.
        const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
        for (int i = tid; i < (pend - n) * 8; i += 256) {
            const int row = n + (i >> 3);
            *reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
        }

        const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
        for (int it = 0; it < JIT; it++) {
            const int job = (tid >> 3) + 32 * it;
            float x[8];
            const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __bfloat1622float2(hv[i]);
                x[2 * i] = f.x;
                x[2 * i + 1] = f.y;
            }
            const bool is_v = job >= ROWS + L;
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) ss += x[i] * x[i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            if (job >= njobs) continue;
            const int tok = job < ROWS ? job >> 3 : is_v ? job - ROWS - L : job - ROWS;
            float mul = vinv;
            if (!is_v) {
                const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
                const float pos = (float)(seq + tok);
                const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float ang = pos * iv[i];
                    const float k = rintf(ang * 0.15915494309189535f);
                    const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                    const float s = __sinf(red), c = __cosf(red);
                    const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                    x[2 * i] = e * c - o * s;
                    x[2 * i + 1] = e * s + o * c;
                }
                mul = job < ROWS ? 1.0f : kinv;
            }
            uint2 q8;
            q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
            q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
            if (job < ROWS) {
                *reinterpret_cast<uint2*>(Qs + swz(job, h * 64 + part * 8)) = q8;
            } else {
                uint8_t* cache = is_v ? vc : kc;
                uint8_t* rows = is_v ? Vs : Ks;
                *reinterpret_cast<uint2*>(cache + loc[it] * 128 + h * 64 + part * 8) = q8;
                *reinterpret_cast<uint2*>(rows + swz(n_c + tok, h * 64 + part * 8)) = q8;
            }
        }
        fence_async();
    }
    __syncthreads();

    const float sl = qk_scale * ksc;
    float o[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
    if (producer) {
        // Warp pw transposes key groups (4 / PW) pw .. of each tile: its own rows plus the new and padding rows the
        // consumers wrote before the barrier.
        for (int i = 0; i < ntile; i++) {
            bar_wait(landed + 16 * i + 8 * pw, 0);
            const uint32_t vs = sbase + S::OFF_V + i * 8192, vt = sbase + S::OFF_VT + i * 4096;
            if (n - 64 * i > 16) {
#pragma unroll
                for (int kk = 0; kk < 4 / PW; kk++) v_transpose(vs, vt, h, (4 / PW) * pw + kk, lane);
            } else {
                if (pw == 0) v_transpose(vs, vt, h, 0, lane);
                if (pw == PW - 1) vt_zero_hi(vt, lane);
            }
            fence_async();
            __syncwarp();
            if (lane == 0) bar_arrive(full + 8 * i);
        }
    } else {
        const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
        const uint32_t vt0 = sbase + S::OFF_VT;
        float sacc[32];
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
        auto tile = [&](const int i, auto masked, auto wide) {
            constexpr bool WIDE = decltype(wide)::value;
            constexpr int G = WIDE ? 8 : 2;
            bar_wait(full + 8 * i, 0);
            if constexpr (WIDE) qk(sacc, q_lo, k_lo + i * 512);
            else qk16(sacc, q_lo, k_lo + i * 512);
            wg_wait<0>();
            const int kr = 64 * i;
            if constexpr (decltype(masked)::value) {
#pragma unroll
                for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
                    for (int k = 0; k < 2; ++k)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
                            if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
                        }
            }
            softmax_fp8<G>(sacc, p, nb, has, l, o, sl, i < 2 || decltype(masked)::value);
            pv_fp8<WIDE>(o, p, vt0 + i * 4096);
            wg_wait<0>();
        };
        // A runtime loop (cold-L2 instruction fetches make an unrolled tile loop cost about a microsecond per tile).
        const int nfull = n >> 6, rem = n & 63;
        for (int i = par; i < nfull; i += 2) {
            const int kr = 64 * i;
            if (c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq) tile(i, std::false_type{}, std::true_type{});
            else tile(i, std::true_type{}, std::true_type{});
        }
        if ((nfull & 1) == par) {
            if (rem > 16) tile(nfull, std::true_type{}, std::true_type{});
            else if (rem > 0) tile(nfull, std::true_type{}, std::false_type{});
        }

        // Pair merge: thread tw of both warpgroups holds the same accumulator elements, so the odd one's (o, l, m)
        // rescale onto max(m_even, m_odd); m is -inf for rows with no visible key.
        float* X = reinterpret_cast<float*>(smem + S::OFF_X) + tw;
        if (par) {
#pragma unroll
            for (int i = 0; i < 32; ++i) X[i * 128] = o[i];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                X[(32 + k) * 128] = l[k];
                X[(34 + k) * 128] = has[k] != 0.f ? -nb[k] : -INFINITY;
            }
            asm volatile("bar.arrive 3, 256;" ::: "memory");
        } else {
            named_sync(3, 256);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float me = has[k] != 0.f ? -nb[k] : -INFINITY, mo = X[(34 + k) * 128];
                float M = fmaxf(me, mo);
                M = M == -INFINITY ? 0.f : M;
                const float ae = exp2f(me - M), ao = exp2f(mo - M);
                l[k] = l[k] * ae + X[(32 + k) * 128] * ao;
                nb[k] = -M;
#pragma unroll
                for (int g8 = 0; g8 < 8; ++g8) {
                    o[4 * g8 + 2 * k] = o[4 * g8 + 2 * k] * ae + X[(4 * g8 + 2 * k) * 128] * ao;
                    o[4 * g8 + 2 * k + 1] = o[4 * g8 + 2 * k + 1] * ae + X[(4 * g8 + 2 * k + 1) * 128] * ao;
                }
            }
        }
    }

    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    __syncthreads();
    if (par == 0) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float lk = l[k];
            lk += __shfl_xor_sync(0xffffffffu, lk, 1);
            lk += __shfl_xor_sync(0xffffffffu, lk, 2);
            const float iv = lk > 0.f ? 1.f / lk : 0.f;
            const int R = (2 * w + k) * 8 + g;
            const int row = (R % C) * RPR + R / C;
#pragma unroll
            for (int g8 = 0; g8 < 8; ++g8)
                *reinterpret_cast<uint32_t*>(smem + S::OFF_VT + row * 128 + (8 * g8 + 2 * t) * 2) =
                    pack_f16x2(o[4 * g8 + 2 * k] * iv, o[4 * g8 + 2 * k + 1] * iv);
            if (t == 0) *reinterpret_cast<float2*>(Qs + row * 8) = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
        }
    }
    fence_async();
    __syncthreads();
    if (producer) return;
    for (int ow = warp; lane == 0 && ow < C; ow += 8) {
        const uint32_t rbar = mapa(bar, ow);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(mapa(sbase + S::OFF_RO + rank * RPR * 128, ow)), "r"(sbase + S::OFF_VT + ow * RPR * 128),
                     "n"(RPR * 128), "r"(rbar) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(mapa(sbase + S::OFF_RML + rank * RPR * 8, ow)), "r"(sbase + S::OFF_Q + ow * RPR * 8),
                     "n"(RPR * 8), "r"(rbar) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    {
        const int qd = tid & 15;
        const int sv = gvalid ? gslot : 0;
        float2 ml[C];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < C; c++) {
            ml[c] = Rml[c * RPR + sv];
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; c++) {
            const float wc = exp2f(ml[c].x - M) * ml[c].y;
            ls += wc;
            const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * RPR + sv) * 64 + 4 * qd) * 2);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            acc.x += wc * a.x; acc.y += wc * a.y; acc.z += wc * b2.x; acc.w += wc * b2.y;
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
        if (gvalid) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out + (int64_t)(b * L + (gR >> 3)) * 1024 + (8 * h + (gR & 7)) * 64 + qd * 4) = pk;
        }
    }
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

template <int C, int PW>
void g6h_launch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                int batch, cudaStream_t stream) {
    auto kern = g6h_slide_kernel<C, PW>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, ShapeH6<C>::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * 2 * C, 1, 1);
    cfg.blockDim = dim3(256 + 32 * PW, 1, 1);
    cfg.dynamicSmemBytes = ShapeH6<C>::SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (g_pdl) {
        attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs += 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                         (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_headsplit launch failed: ") + cudaGetErrorString(err));
    }
}

// Verify (L 8) ring kernel: a request is a cluster of C CTAs. The union window's 64-key tiles are sliced whole
// across ranks; PW producer warps after the two consumer warpgroups stream each rank's tiles through ST stages
// (64 rows of both heads' 128-byte K and V, 16 KB each) and transpose each tile's V into one of two per-head V^T
// buffers. Per (stage, KV head) mbarriers: landed (cp.async done), full (K and V^T ready), kfree (QK done, the
// stage may be refilled); per (V^T buffer, head): vfree (PV done). Row R of the 128 output rows (token * 16 + head)
// is merged by rank R % C at slot R / C.
template <int C, int ST>
struct Ring6 {
    static constexpr int W = 2048, L = 8, ROWS = 128;
    static constexpr int TMAX = (W - 1 + L + 63) / 64;     // 33 union tiles at a full window
    static constexpr int SL = (ROWS + C - 1) / C;          // most rows one rank merges
    static constexpr int RQ = ROWS / C, RRM = ROWS % C;    // rank r merges RQ + (r < RRM) rows
    static constexpr int OFF_Q = ST * 16384;
    static constexpr int OFF_VT = OFF_Q + 8192;            // V^T [2 buffers][2 heads] 4 KB; o staging after the loop
    static constexpr int OFF_RO = OFF_VT + 16384;          // records [source][slot], 64 f16
    static constexpr int OFF_RML = OFF_RO + C * SL * 128;  // records [source][slot], (m, l) padded to 16 B
    static constexpr int OFF_NEW = OFF_RML + C * SL * 16;  // the last rank's new K rows, then V rows (unswizzled)
    static constexpr int OFF_BAR = OFF_NEW + 2048;         // merge, then full / kfree / landed [ST][2], vfree [2][2]
    static constexpr int SMEM = OFF_BAR + 8 + 16 * (3 * ST + 2);
};

template <int C, int ST, int PW>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((g6_regs<256 + 32 * PW, (PW > 2 ? 1 : 2)>())) g6r_slide8_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = Ring6<C, ST>;
    constexpr int L = 8, W = S::W, ROWS = S::ROWS, SL = S::SL;
    constexpr int JOBS = ROWS + 4 * L;
    constexpr int JIT = (JOBS + 31) / 32;
    constexpr int GIT = (SL + 15) / 16;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* Qs = smem + S::OFF_Q;
    uint8_t* Nw = smem + S::OFF_NEW;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;
    // (stage s, head h) at + 16 s + 8 h; vfree (buffer v, head h) at + 16 v + 8 h.
    const uint32_t full = bar + 8, kfree = full + 16 * ST, landed = kfree + 16 * ST, vfree = landed + 16 * ST;

    const int rank = blockIdx.x % C;
    const int b = blockIdx.x / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;
    const bool producer = warp >= 8;
    const int pw = warp - 8;

    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - 1);
    const int T = (ncached + L + 63) >> 6;
    const int lo = min(64 * (rank * T / C), ncached);
    const int hi = last ? ncached : min(64 * ((rank + 1) * T / C), ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? L : 0);
    const int ntile = (n + 63) >> 6;
    const int cnt = S::RQ + (rank < S::RRM ? 1 : 0);
    const int* pt = page_table + (int64_t)b * pts + c0;

    // Producer warp pw serves KV heads pw + PW hh (PW <= 2) or head pw % 2 with NS = PW / 2 warps per head, warp
    // sub = pw / 2 owning rows (lane / 4) + 8 j for j in its 8 / NS block and the matching key groups: chunk
    // 4 h + lane % 4 of K and V. A warp fills and transposes only rows it loaded. Pages run PA tiles ahead (pg[2 k + m]: tile i + k, row lane + 32 m, i the next tile to issue); each issue
    // shifts them down two entries and loads tile i + PA's.
    constexpr int PA = 4, NIT = 2 * PA;
    constexpr int NS = PW > 2 ? PW / 2 : 1, HH = PW > 2 ? 1 : 2 / PW, JN = 8 / NS, KN = 4 / NS;
    const int sub = PW > 2 ? pw >> 1 : 0;
    auto head = [&](const int hh) { return PW > 2 ? (pw & 1) : pw + PW * hh; };
    int pg[NIT];
    auto page = [&](const int i, const int m) {
        const int gr = 64 * i + lane + 32 * m;
        return gr < n_c ? __ldg(pt + gr) : 0;
    };
    auto issue = [&](const int i) {
        const int s = i % ST;
#pragma unroll
        for (int hh = 0; hh < HH; hh++) {
            const int h = head(hh);
            if (i >= ST) bar_wait(kfree + 16 * s + 8 * h, (i / ST - 1) & 1);
            const int chunk = 4 * h + (lane & 3);
#pragma unroll
            for (int jx = 0; jx < JN; jx++) {
                const int j = JN * sub + jx;
                const int row = (lane >> 2) + 8 * j;
                const int page = __shfl_sync(0xffffffffu, pg[j >> 2], row & 31);
                if (64 * i + row < n_c) {
                    const int64_t src = (int64_t)page * 128 + chunk * 16;
                    const uint32_t off = sbase + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
                    cp16(off, kc + src);
                    cp16(off + 8192, vc + src);
                }
            }
            bar_cp_arrive(landed + 16 * s + 8 * h);
        }
#pragma unroll
        for (int k = 0; k + 2 < NIT; k++) pg[k] = pg[k + 2];
        pg[NIT - 2] = page(i + PA, 0);
        pg[NIT - 1] = page(i + PA, 1);
    };
    // Tile j once landed: the new keys from Nw and zero padding rows up to pend (so masked keys never multiply a
    // NaN byte) by generic stores, V transposed into V^T buffer j % 2, then full.
    const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
    auto process = [&](const int j) {
        const int s = j % ST, v = j & 1;
        const uint32_t vs = sbase + s * 16384 + 8192;
#pragma unroll
        for (int hh = 0; hh < HH; hh++) {
            const int h = head(hh);
            bar_wait(landed + 16 * s + 8 * h, (j / ST) & 1);
            if (j >= 2) bar_wait(vfree + 16 * v + 8 * h, ((j >> 1) - 1) & 1);
            if (64 * j + 64 > n_c) {
                const int chunk = 4 * h + (lane & 3);
#pragma unroll
                for (int jx = 0; jx < JN; jx++) {
                    const int row = (lane >> 2) + 8 * (JN * sub + jx), gr = 64 * j + row;
                    if (gr >= n_c && gr < pend) {
                        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                        if (gr < n) {
                            kv = *reinterpret_cast<const uint4*>(Nw + (gr - n_c) * 128 + chunk * 16);
                            vv = *reinterpret_cast<const uint4*>(Nw + 1024 + (gr - n_c) * 128 + chunk * 16);
                        }
                        uint8_t* dst = smem + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
                        *reinterpret_cast<uint4*>(dst) = kv;
                        *reinterpret_cast<uint4*>(dst + 8192) = vv;
                    }
                }
                __syncwarp();
            }
            const uint32_t vt = sbase + S::OFF_VT + v * 8192 + h * 4096;
            if (n - 64 * j > 16) {
#pragma unroll
                for (int kk = 0; kk < KN; kk++) v_transpose(vs, vt, h, KN * sub + kk, lane);
            } else if (sub == 0) {
                v_transpose(vs, vt, h, 0, lane);
                vt_zero_hi(vt, lane);
            }
            fence_async();
            __syncwarp();
            if (lane == 0) bar_arrive(full + 16 * s + 8 * h);
        }
    };

    if (producer) {
        if (lane == 0) {
#pragma unroll
            for (int hh = 0; hh < HH; hh++)
#pragma unroll
                for (int s = 0; s < ST; s++)
                    if (sub == 0) bar_init(landed + 16 * s + 8 * head(hh), 32 * NS);
            if (pw == 0) {
#pragma unroll
                for (int s = 0; s < ST; s++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        bar_init(full + 16 * s + 8 * h, NS);
                        bar_init(kfree + 16 * s + 8 * h, 4);
                    }
#pragma unroll
                for (int x = 0; x < 4; x++) bar_init(vfree + 8 * x, 4);
            }
        }
        __syncwarp();
        // Every producer warp's barriers are initialized before any warp arrives on its head's.
        if constexpr (NS > 1) asm volatile("bar.sync 1, %0;\n" ::"n"(32 * PW) : "memory");
#pragma unroll
        for (int k = 0; k < NIT; k++) pg[k] = page(k >> 1, k & 1);
        if (ntile > 0) issue(0);
    }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int njobs = producer ? 0 : last ? JOBS : ROWS;
    uint4 raw[JIT];
    int64_t loc[JIT];
    // PDL: the code above reads only the page table, seq_lens, the scales and cached rows; qkv comes from the
    // previous kernel, so every thread waits for it here and dependents may launch from here on.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        int tok, col;
        if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
        else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
        else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < njobs) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }
    uint2 graw[GIT];
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const int R = rank + C * slot;
        graw[it] = make_uint2(0, 0);
        if (!producer && slot < cnt)
            graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
    }

    // Each rank receives cnt * C records of 128 B of o plus 16 B of (m, l) by bulk copy on its mbarrier.
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(cnt * C * 144));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    if (!producer) {
        // Per-head rmsnorm, interleaved RoPE at seq + token, E4M3 rounding: queries to Qs; on the last rank the new
        // keys and values to the cache and to Nw. Eight lanes per 64-wide row.
        const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
        for (int it = 0; it < JIT; it++) {
            const int job = (tid >> 3) + 32 * it;
            float x[8];
            const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __bfloat1622float2(hv[i]);
                x[2 * i] = f.x;
                x[2 * i + 1] = f.y;
            }
            const bool is_v = job >= ROWS + 2 * L;
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) ss += x[i] * x[i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            if (job >= njobs) continue;
            int tok;
            if (job < ROWS) tok = job >> 4;
            else if (!is_v) tok = (job - ROWS) >> 1;
            else tok = (job - ROWS - 2 * L) >> 1;
            float mul = vinv;
            if (!is_v) {
                const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
                const float pos = (float)(seq + tok);
                const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite
                    // reduction keeps the fast sin/cos accurate at positions near 1e5 radians.
                    const float ang = pos * iv[i];
                    const float k = rintf(ang * 0.15915494309189535f);
                    const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                    const float s = __sinf(red), c = __cosf(red);
                    const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                    x[2 * i] = e * c - o * s;
                    x[2 * i + 1] = e * s + o * c;
                }
                mul = job < ROWS ? 1.0f : kinv;
            }
            uint2 q8;
            q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
            q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
            if (job < ROWS) {
                // A 128B-swizzled [64 rows][128 B] tile, row token * 8 + head % 8, KV head h at byte h * 64.
                *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
            } else {
                const int hh = (job - ROWS) & 1;
                uint8_t* cache = is_v ? vc : kc;
                *reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8;
                *reinterpret_cast<uint2*>(Nw + (is_v ? 1024 : 0) + tok * 128 + hh * 64 + part * 8) = q8;
            }
        }
        // Generic-proxy query writes become visible to wgmma's async proxy.
        fence_async();
    }
    __syncthreads();

    float o[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
    if (producer) {
        // Tile 0 lands alone before tiles 1 and 2 are issued, so the launch burst is one tile; after tile k is
        // transposed, tile k + 2 is issued once QK has left its stage. One call site each keeps the cold code short.
        for (int k = 0; k < ntile; ++k) {
            process(k);
#pragma unroll 1
            for (int x = k == 0 ? 1 : k + 2; x <= k + 2 && x < ntile; ++x) issue(x);
        }
    } else {
        // Warpgroup h runs KV head h over this rank's tiles: S = Q K^T as two e4m3 wgmmas (Q row r is token r / 8,
        // query head 8h + r % 8), the lazy-rescale softmax with P packed to E4M3, then O += P V^T as e4m3 wgmmas.
        const int h = tid >> 7, tw = tid & 127, w = tw >> 5;
        const float sl = qk_scale * ksc;
        const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
        const uint32_t vt = sbase + S::OFF_VT + h * 4096;
        float sacc[32];
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
        // A runtime loop: under a cold L2 every straight-line instruction is fetched from HBM, so an unrolled
        // tile loop costs about a microsecond per tile in instruction misses.
        auto tile = [&](const int i, auto masked, auto wide) {
            constexpr bool WIDE = decltype(wide)::value;
            constexpr int G = WIDE ? 8 : 2;
            const int s = i % ST;
            bar_wait(full + 16 * s + 8 * h, (i / ST) & 1);
            if constexpr (WIDE) qk(sacc, q_lo, k_lo + s * 1024);
            else qk16(sacc, q_lo, k_lo + s * 1024);
            wg_wait<0>();
            if (lane == 0) bar_arrive(kfree + 16 * s + 8 * h);
            const int kr = 64 * i;
            if constexpr (decltype(masked)::value) {
#pragma unroll
                for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
                    for (int k = 0; k < 2; ++k)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
                            if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
                        }
            }
            softmax_fp8<G>(sacc, p, nb, has, l, o, sl, i == 0 || decltype(masked)::value);
            pv_fp8<WIDE>(o, p, vt + (i & 1) * 8192);
            wg_wait<0>();
            if (lane == 0) bar_arrive(vfree + 16 * (i & 1) + 8 * h);
        };
        // Masks only at the window's lower edge, the causal new keys and the slice tail.
        const int nfull = n >> 6, rem = n & 63;
        for (int i = 0; i < nfull; ++i) {
            const int kr = 64 * i;
            if (c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq) tile(i, std::false_type{}, std::true_type{});
            else tile(i, std::true_type{}, std::true_type{});
        }
        if (rem > 16) tile(nfull, std::true_type{}, std::true_type{});
        else if (rem > 0) tile(nfull, std::true_type{}, std::false_type{});
    }

    // Partials: o / l as f16 and (m, l), m = -nb in scaled log2 units, staged in owner order (row R at
    // pre(R % C) + R / C, pre(r) = r * RQ + min(r, RRM)) in the V^T area and the query tile, free once every warp
    // is done, so each owner gets one bulk copy of its o rows and one of its (m, l) records.
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    __syncthreads();
    if (!producer) {
        const int h = tid >> 7, w = (tid & 127) >> 5;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float lk = l[k];
            lk += __shfl_xor_sync(0xffffffffu, lk, 1);
            lk += __shfl_xor_sync(0xffffffffu, lk, 2);
            const float il = lk > 0.f ? 1.f / lk : 0.f;
            const int R = (2 * w + k) * 16 + h * 8 + g;
            const int ow = R % C;
            const int row = ow * S::RQ + min(ow, S::RRM) + R / C;
#pragma unroll
            for (int g8 = 0; g8 < 8; ++g8)
                *reinterpret_cast<uint32_t*>(smem + S::OFF_VT + row * 128 + (8 * g8 + 2 * t) * 2) =
                    pack_f16x2(o[4 * g8 + 2 * k] * il, o[4 * g8 + 2 * k + 1] * il);
            if (t == 0) *reinterpret_cast<float4*>(Qs + row * 16) = make_float4(lk > 0.f ? -nb[k] : -1e30f, lk, 0.f, 0.f);
        }
    }
    fence_async();
    __syncthreads();
    if (producer) return;
    for (int ow = warp; lane == 0 && ow < C; ow += 8) {
        const uint32_t rbar = mapa(bar, ow);
        const int pre = ow * S::RQ + min(ow, S::RRM), oc = S::RQ + (ow < S::RRM ? 1 : 0);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(mapa(sbase + S::OFF_RO + rank * SL * 128, ow)), "r"(sbase + S::OFF_VT + pre * 128),
                     "r"(oc * 128), "r"(rbar) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(mapa(sbase + S::OFF_RML + rank * SL * 16, ow)), "r"(sbase + S::OFF_Q + pre * 16),
                     "r"(oc * 16), "r"(rbar) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    // Wait for every record addressed to this rank, then merge, rmsnorm and gate. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const bool valid = slot < cnt;
        const int sv = valid ? slot : 0;
        const int R = rank + C * sv;
        float2 ml[C];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < C; c++) {
            ml[c] = *reinterpret_cast<const float2*>(smem + S::OFF_RML + (c * SL + sv) * 16);
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; c++) {
            const float wl = exp2f(ml[c].x - M) * ml[c].y;
            ls += wl;
            const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * SL + sv) * 64 + 4 * qd) * 2);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
        if (valid) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
        }
    }
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

template <int C, int ST, int PW>
static cudaLaunchConfig_t g6r_config(int batch, cudaLaunchAttribute* attr) {
    static bool configured = false;
    if (!configured) {
        auto kern = g6r_slide8_kernel<C, ST, PW>;
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring6<C, ST>::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(256 + 32 * PW, 1, 1);
    cfg.dynamicSmemBytes = Ring6<C, ST>::SMEM;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

template <int C, int ST, int PW>
void g6r_launch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                int batch, cudaStream_t stream) {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = g6r_config<C, ST, PW>(batch, attr);
    cfg.stream = stream;
    if (g_pdl) {
        attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs += 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, g6r_slide8_kernel<C, ST, PW>, (const __nv_bfloat16*)qkv, seq_lens,
                                         page_table, pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp,
                                         (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_ring launch failed: ") + cudaGetErrorString(err));
    }
}

template <int C, int ST, int PW>
int g6r_occupancy() {
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = g6r_config<C, ST, PW>(32, attr);
    int num = 0;
    cudaOccupancyMaxActiveClusters(&num, g6r_slide8_kernel<C, ST, PW>, &cfg);
    return num;
}

// Split query build (evo_g1_1): rank r < C - 1 builds query rows R = r + (C - 1) k from one cos/sin table per
// (token, dim pair) and pushes each 64-byte E4M3 row into every rank's Qs by st.async on that rank's q_ready; the last
// rank builds only the new K/V rows, signalled to its producers on nw_ready. Producers run their tile loop right after
// issue(0), with no CTA-wide barrier between them and the query build.
__device__ __forceinline__ void st_async2(uint32_t raddr, uint32_t a, uint32_t b, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                 ::"r"(raddr), "r"(a), "r"(b), "r"(rbar) : "memory");
}

__device__ __forceinline__ bool g1q_elect() {
    uint32_t e;
    asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(e));
    return e != 0;
}
template <bool WIDE>
__device__ __forceinline__ void g1q_pv_lo(float* o, const uint32_t* p, uint32_t vl) {
    wg_fence();
    wgmma_e4m3_rs(o, p, (uint64_t(32u) << 32) | vl);
    if constexpr (WIDE) wgmma_e4m3_rs(o, p + 4, (uint64_t(32u) << 32) | (vl + 16));
    wg_commit();
}

__device__ __forceinline__ const uint8_t* g1q_row_ptr(const uint8_t* base, uint32_t row) {
    uint64_t p;
    asm("mad.wide.u32 %0, %1, 128, %2;" : "=l"(p) : "r"(row), "l"(base));
    return reinterpret_cast<const uint8_t*>(p);
}


// A 32-key final tile keeps the parent's FP32 score accumulation and exact softmax.
__device__ __forceinline__ void g1q_tail_wgmma_n32(float* d, uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
                 "%16, %17, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                   "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
                   "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void g1q_tail_qk32(float* s, uint32_t q_lo, uint32_t k_lo) {
    wg_fence();
    g1q_tail_wgmma_n32(s, desc(q_lo), desc(k_lo), 0);
    g1q_tail_wgmma_n32(s, desc(q_lo + 2), desc(k_lo + 2), 1);
    wg_commit();
}

template <int C, int ST, int PW, bool PAIRED_TAIL = false>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((g6_regs<256 + 32 * PW, (PW > 2 ? 1 : 2)>())) g1q_slide8_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = Ring6<C, ST>;
    constexpr int L = 8, W = S::W, ROWS = S::ROWS, SL = S::SL;
    constexpr int QIT = 1;
    constexpr int GIT = (SL + 15) / 16;
    // Split each adjacent pair's existing whole-tile range evenly at a 32-key boundary.
    // The last rank retains its original slice and new-key tail.
    auto split_boundary = [](const int j, const int tiles) {
        int boundary = 64 * (j * tiles / C);
        if constexpr (PAIRED_TAIL) {
            if ((j & 1) && j < C - 1)
                boundary = 32 * (((j - 1) * tiles / C) + ((j + 1) * tiles / C));
        }
        return boundary;
    };
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* Qs = smem + S::OFF_Q;
    uint8_t* Nw = smem + S::OFF_NEW;
    // The record area takes remote records only after the cluster phase every rank arrives on after its query build,
    // so it holds the cos/sin table until then: [token][dim pair] (cos, sin).
    float2* rope = reinterpret_cast<float2*>(smem + S::OFF_RO);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;
    const uint32_t full = bar + 8, kfree = full + 16 * ST, landed = kfree + 16 * ST, vfree = landed + 16 * ST;
    const uint32_t q_ready = vfree + 32, nw_ready = q_ready + 8;

    const int rank = blockIdx.x % C;
    const int b = blockIdx.x / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;
    const bool producer = warp >= 8;
    const int pw = warp - 8;

    const int seq = __ldg(seq_lens + b);
    const int cnt = S::RQ + (rank < S::RRM ? 1 : 0);
    // Ranks 0 .. C - 2 build query rows R = rank + (C - 1) k, the last rank only the 32 new key and value rows, so
    // every rank builds at most 32 rows in one pass.
    constexpr int QB = ROWS / (C - 1), QBR = ROWS % (C - 1);
    static_assert(QB + (QBR > 0) <= 32 && 4 * L <= 32, "one build pass");
    const int nq = last ? 0 : QB + (rank < QBR ? 1 : 0);
    constexpr int NS = PW > 2 ? PW / 2 : 1, HH = PW > 2 ? 1 : 2 / PW, JN = 8 / NS, KN = 4 / NS;
    // No CTA-wide barrier at entry. Producer lanes initialize the tile barriers and publish them by named barrier 2,
    // which the consumers pass only before their first tile; thread 0 initializes the merge, q_ready and nw_ready
    // barriers, publishes them to the cluster (fence plus the first cluster phase, which every consumer passes before
    // its first remote store) and to the producers by named barrier 3, which they pass after issue(0). Each rank
    // receives cnt * C records of 128 B of o plus 16 B of (m, l) by bulk copy on bar, and all 128 query rows of 64 B
    // by st.async on q_ready.
    if (tid == 0) {
        bar_init(bar, 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(cnt * C * 144));
        bar_init(q_ready, 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(q_ready), "r"(ROWS * 64));
        bar_init(nw_ready, 256);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (producer && lane == 0) {
        const int sub = PW > 2 ? pw >> 1 : 0;
#pragma unroll
        for (int hh = 0; hh < HH; hh++)
#pragma unroll
            for (int s = 0; s < ST; s++)
                if (sub == 0) bar_init(landed + 16 * s + 8 * (PW > 2 ? (pw & 1) : pw + PW * hh), 32 * NS);
        if (pw == 0) {
#pragma unroll
            for (int s = 0; s < ST; s++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    bar_init(full + 16 * s + 8 * h, NS);
                    bar_init(kfree + 16 * s + 8 * h, 4);
                }
#pragma unroll
            for (int x = 0; x < 4; x++) bar_init(vfree + 8 * x, 4);
        }
    }
    __syncwarp();
    if (producer) {
        // Every producer warp's barriers are initialized before any warp arrives on its head's.
        if constexpr (NS > 1) asm volatile("bar.sync 1, %0;\n" ::"n"(32 * PW) : "memory");
        asm volatile("bar.arrive 2, %0;\n" ::"n"(256 + 32 * PW) : "memory");
    } else {
        asm volatile("bar.arrive 3, %0;\n" ::"n"(256 + 32 * PW) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");

    const int ncached = min(seq, W - 1);
    const int T = (ncached + L + 63) >> 6;
    const int lo = min(split_boundary(rank, T), ncached);
    const int hi = last ? ncached : min(split_boundary(rank + 1, T), ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? L : 0);
    const int ntile = (n + 63) >> 6;
    const int* pt = page_table + (int64_t)b * pts + c0;

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    float o[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
    uint2 graw[GIT];
    if (producer) {
        constexpr int PA = 4, NIT = 2 * PA;
        const int sub = PW > 2 ? pw >> 1 : 0;
        auto head = [&](const int hh) { return PW > 2 ? (pw & 1) : pw + PW * hh; };

        uint32_t issue_stage = 0, issue_phase = 0, process_stage = 0, process_phase = 0;
        const int ph = __shfl_sync(0xffffffffu, head(0), 0);
        const uint32_t pf = __shfl_sync(0xffffffffu, full + 8 * ph, 0);
        const uint32_t pk = __shfl_sync(0xffffffffu, kfree + 8 * ph, 0);
        const uint32_t pl = __shfl_sync(0xffffffffu, landed + 8 * ph, 0);
        const uint32_t pv = __shfl_sync(0xffffffffu, vfree + 8 * ph, 0);
        const uint32_t pvt = __shfl_sync(0xffffffffu, sbase + S::OFF_VT + 4096 * ph, 0);
        const int chunk0 = 4 * ph + (lane & 3);
        const int row0 = (lane >> 2) + 8 * JN * sub;
        const uint32_t gather0 = sbase + row0 * 128 + ((chunk0 ^ (row0 & 7)) << 4);
        const uint8_t* kbase = kc + chunk0 * 16;
        const uint8_t* vbase = vc + chunk0 * 16;
        int pg[NIT];
        auto page = [&](const int i, const int m) {
            const int gr = 64 * i + lane + 32 * m;
            return gr < n_c ? __ldg(pt + gr) : 0;
        };
        auto issue = [&](const int i) {
            const uint32_t s = issue_stage;
#pragma unroll
            for (int hh = 0; hh < HH; hh++) {
                const int h = head(hh);
                if (i >= ST) bar_wait(pk + 16 * s, issue_phase ^ 1);
                const int chunk = 4 * h + (lane & 3);
#pragma unroll
                for (int jx = 0; jx < JN; jx++) {
                    const int j = JN * sub + jx;
                    const int row = (lane >> 2) + 8 * j;
                    const int page = __shfl_sync(0xffffffffu, pg[j >> 2], row & 31);
                    if (64 * i + row < n_c) {
                        const uint32_t off = gather0 + s * 16384 + jx * 1024;
                        cp16(off, g1q_row_ptr(kbase, page));
                        cp16(off + 8192, g1q_row_ptr(vbase, page));
                    }
                }
                bar_cp_arrive(pl + 16 * s);
            }
#pragma unroll
            for (int k = 0; k + 2 < NIT; k++) pg[k] = pg[k + 2];
            pg[NIT - 2] = page(i + PA, 0);
            pg[NIT - 1] = page(i + PA, 1);
            if (++issue_stage == ST) { issue_stage = 0; issue_phase ^= 1; }
        };
        const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 :
                         PAIRED_TAIL && (n & 63) <= 32 ? (n & ~63) + 32 : (n + 63) & ~63;
        auto process = [&](const int j) {
            const uint32_t s = process_stage, v = j & 1;
            const uint32_t vs = sbase + s * 16384 + 8192;
#pragma unroll
            for (int hh = 0; hh < HH; hh++) {
                const int h = head(hh);
                bar_wait(pl + 16 * s, process_phase);
                if (j >= 2) bar_wait(pv + 16 * v, ((j >> 1) - 1) & 1);
                if (64 * j + 64 > n_c) {
                    if (last) bar_wait(nw_ready, 0);
                    const int chunk = 4 * h + (lane & 3);
#pragma unroll
                    for (int jx = 0; jx < JN; jx++) {
                        const int row = (lane >> 2) + 8 * (JN * sub + jx), gr = 64 * j + row;
                        if (gr >= n_c && gr < pend) {
                            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                            if (gr < n) {
                                kv = *reinterpret_cast<const uint4*>(Nw + (gr - n_c) * 128 + chunk * 16);
                                vv = *reinterpret_cast<const uint4*>(Nw + 1024 + (gr - n_c) * 128 + chunk * 16);
                            }
                            uint8_t* dst = smem + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
                            *reinterpret_cast<uint4*>(dst) = kv;
                            *reinterpret_cast<uint4*>(dst + 8192) = vv;
                        }
                    }
                    __syncwarp();
                }
                const uint32_t vt = pvt + v * 8192;
                if (n - 64 * j > (PAIRED_TAIL ? 32 : 16)) {
#pragma unroll
                    for (int kk = 0; kk < KN; kk++) v_transpose(vs, vt, h, KN * sub + kk, lane);
                } else if (sub == 0) {
                    v_transpose(vs, vt, h, 0, lane);
                    if (PAIRED_TAIL && n - 64 * j > 16) v_transpose(vs, vt, h, 1, lane);
                    else vt_zero_hi(vt, lane);
                }
                fence_async();
                __syncwarp();
                if (lane == 0) bar_arrive(pf + 16 * s);
            }
            if (++process_stage == ST) { process_stage = 0; process_phase ^= 1; }
        };
#pragma unroll
        for (int k = 0; k < NIT; k++) pg[k] = page(k >> 1, k & 1);
        if (ntile > 0) issue(0);
        asm volatile("bar.sync 3, %0;\n" ::"n"(256 + 32 * PW) : "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        for (int k = 0; k < ntile; ++k) {
            process(k);
#pragma unroll 1
            for (int x = k == 0 ? 1 : k + 2; x <= k + 2 && x < ntile; ++x) issue(x);
        }
    } else {
        const int njobs = last ? 4 * L : nq;
        uint4 raw[QIT];
        int64_t loc[QIT];
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        // Job j < nq is query row R = rank + (C - 1) j (token R / 16, query head R % 16); the last rank's 16 jobs are
        // the new keys (token, KV head) and the 16 after them the new values.
#pragma unroll
        for (int it = 0; it < QIT; it++) {
            const int j = (tid >> 3) + 32 * it;
            int tok, col;
            if (j < nq) { const int R = rank + (C - 1) * j; tok = R >> 4; col = (R & 15) * 64; }
            else if (j < nq + 2 * L) { tok = (j - nq) >> 1; col = 1024 + ((j - nq) & 1) * 64; }
            else { tok = (j - nq - 2 * L) >> 1; col = 1152 + ((j - nq - 2 * L) & 1) * 64; }
            raw[it] = make_uint4(0, 0, 0, 0);
            loc[it] = 0;
            if (j < njobs) {
                raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
                if (j >= nq) loc[it] = __ldg(cache_loc + b * L + tok);
            }
        }
#pragma unroll
        for (int it = 0; it < GIT; it++) {
            const int slot = (tid >> 4) + 16 * it;
            const int R = rank + C * slot;
            graw[it] = make_uint2(0, 0);
            if (slot < cnt)
                graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
        }
        {
            // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction keeps
            // the fast sin/cos accurate at positions near 1e5 radians.
            const float ang = (float)(seq + (tid >> 5)) * __ldg(inv_freq + (tid & 31));
            const float k = rintf(ang * 0.15915494309189535f);
            const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
            rope[tid] = make_float2(__cosf(red), __sinf(red));
        }
        asm volatile("bar.sync 4, 256;\n" ::: "memory");
        const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
        uint2 q8[QIT];
#pragma unroll
        for (int it = 0; it < QIT; it++) {
            const int j = (tid >> 3) + 32 * it;
            float x[8];
            const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __bfloat1622float2(hv[i]);
                x[2 * i] = f.x;
                x[2 * i + 1] = f.y;
            }
            const bool is_v = j >= nq + 2 * L;
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) ss += x[i] * x[i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            int tok;
            if (j < nq) tok = (rank + (C - 1) * j) >> 4;
            else if (!is_v) tok = (j - nq) >> 1;
            else tok = (j - nq - 2 * L) >> 1;
            float mul = vinv;
            if (!is_v) {
                const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
                const float4 cs0 = reinterpret_cast<const float4*>(rope)[tok * 16 + 2 * part];
                const float4 cs1 = reinterpret_cast<const float4*>(rope)[tok * 16 + 2 * part + 1];
                const float cv[4] = {cs0.x, cs0.z, cs1.x, cs1.z}, sv[4] = {cs0.y, cs0.w, cs1.y, cs1.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                    x[2 * i] = e * cv[i] - o * sv[i];
                    x[2 * i + 1] = e * sv[i] + o * cv[i];
                }
                mul = j < nq ? 1.0f : kinv;
            }
            q8[it].x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
            q8[it].y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        }
        // Every rank's barriers are initialized before the first remote store.
        asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#pragma unroll
        for (int it = 0; it < QIT; it++) {
            const int j = (tid >> 3) + 32 * it;
            if (j >= njobs) continue;
            if (j < nq) {
                // A 128B-swizzled [64 rows][128 B] tile, row token * 8 + head % 8, KV head h at byte h * 64.
                const int R = rank + (C - 1) * j;
                const uint32_t dst = sbase + S::OFF_Q + swz((R >> 4) * 8 + (R & 7), ((R >> 3) & 1) * 64 + part * 8);
#pragma unroll
                for (int r = 0; r < C; r++) st_async2(mapa(dst, r), q8[it].x, q8[it].y, mapa(q_ready, r));
            } else {
                const bool is_v = j >= nq + 2 * L;
                const int kj = is_v ? j - nq - 2 * L : j - nq, tok = kj >> 1, hh = kj & 1;
                uint8_t* cache = is_v ? vc : kc;
                *reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8[it];
                *reinterpret_cast<uint2*>(Nw + (is_v ? 1024 : 0) + tok * 128 + hh * 64 + part * 8) = q8[it];
            }
        }
        if (last) bar_arrive(nw_ready);
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
        asm volatile(
            "{\n.reg .pred p;\nWAITQ_%=:\n"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
            "@!p bra WAITQ_%=;\n}\n" ::"r"(q_ready) : "memory");
        fence_async();
        asm volatile("bar.sync 2, %0;\n" ::"n"(256 + 32 * PW) : "memory");

        // Warpgroup h runs KV head h over this rank's tiles: S = Q K^T as two e4m3 wgmmas (Q row r is token r / 8,
        // query head 8h + r % 8), the lazy-rescale softmax with P packed to E4M3, then O += P V^T as e4m3 wgmmas.
        // Hoisted warp-uniform descriptor and barrier bases keep the tile loop in uniform registers.
        // The consumer diet follows lee101's verify-step instruction-count analysis; implementation is our own.
        const int w = (tid & 127) >> 5;
        const int h = __shfl_sync(0xffffffffu, tid >> 7, 0);
        const float sl = qk_scale * ksc;
        const uint32_t uq = __shfl_sync(0xffffffffu, desc_lo(sbase + S::OFF_Q + h * 64), 0);
        const uint32_t uk = __shfl_sync(0xffffffffu, desc_lo(sbase + h * 64), 0);
        const uint32_t uv = __shfl_sync(0xffffffffu, (((sbase + S::OFF_VT + h * 4096) & 0x3ffffu) >> 4) | (8u << 16), 0);
        const uint32_t ub = __shfl_sync(0xffffffffu, full + 8 * h, 0);
        const uint32_t uf = __shfl_sync(0xffffffffu, kfree + 8 * h, 0);
        const uint32_t vf = __shfl_sync(0xffffffffu, vfree + 8 * h, 0);
        const int un = __shfl_sync(0xffffffffu, n, 0);
        const int uc0 = __shfl_sync(0xffffffffu, c0, 0), us = __shfl_sync(0xffffffffu, seq, 0);
        const int lo0 = seq + 2 * w - W + 1 - c0, lo1 = lo0 + 1;
        const int hi0 = min(n - 1, seq + 2 * w - c0), hi1 = min(n - 1, seq + 2 * w + 1 - c0);
        float sacc[32];
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
        uint32_t stage = 0, phase = 0;
        // One wide body handles masked and interior tiles; stage and parity rotate without division.
        auto tile = [&](const int i, bool masked, auto width) {
            constexpr int WIDTH = decltype(width)::value;
            constexpr bool WIDE = WIDTH == 64;
            constexpr int G = WIDTH / 8;
            const uint32_t sb = 16 * stage;
            bar_wait(ub + sb, phase);
            if constexpr (WIDE) qk(sacc, uq, uk + stage * 1024);
            else if constexpr (WIDTH == 32) g1q_tail_qk32(sacc, uq, uk + stage * 1024);
            else qk16(sacc, uq, uk + stage * 1024);
            wg_wait<0>();
            if (g1q_elect()) bar_arrive(uf + sb);
            if (masked) {
                const int key = 64 * i + 2 * t;
#pragma unroll
                for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int idx = key + 8 * g8 + e;
                        if (idx < lo0 || idx > hi0) sacc[4 * g8 + e] = -INFINITY;
                        if (idx < lo1 || idx > hi1) sacc[4 * g8 + 2 + e] = -INFINITY;
                    }
            }
            softmax_fp8<G>(sacc, p, nb, has, l, o, sl, i == 0 || masked);
            g1q_pv_lo<WIDE>(o, p, uv + (i & 1) * 512);
            wg_wait<0>();
            if (g1q_elect()) bar_arrive(vf + 16 * (i & 1));
            if (++stage == ST) { stage = 0; phase ^= 1; }
        };
        const int nfull = un >> 6, rem = un & 63;
        for (int i = 0; i < nfull; ++i) {
            const int kr = 64 * i;
            const bool masked = uc0 + kr <= us + (L - 1) - W || uc0 + kr + 63 > us;
            tile(i, masked, std::integral_constant<int, 64>{});
        }
        if constexpr (PAIRED_TAIL) {
            if (rem > 32) tile(nfull, true, std::integral_constant<int, 64>{});
            else if (rem > 16) {
                const int kr = 64 * nfull;
                const bool masked = rem != 32 || uc0 + kr <= us + (L - 1) - W || uc0 + kr + 31 > us;
                tile(nfull, masked, std::integral_constant<int, 32>{});
            }
            else if (rem > 0) tile(nfull, true, std::integral_constant<int, 16>{});
        } else {
            if (rem > 16) tile(nfull, true, std::integral_constant<int, 64>{});
            else if (rem > 0) tile(nfull, true, std::integral_constant<int, 16>{});
        }
    }

    // Partials: o / l as f16 and (m, l), m = -nb in scaled log2 units, sent by each consumer thread straight to the
    // owning rank by st.async (row R to rank R % C, record slot rank * SL + R / C). Lane t of a quad holds word t of
    // each 16-byte block of its row, so a 4 x 4 transpose inside the quad gives it blocks t and t + 4 whole, each one
    // message: the handoff is bound by the message count. The cluster wait only orders the owners' mbarrier inits.
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (producer) return;
    {
        const int h = tid >> 7, w = (tid & 127) >> 5;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float lk = l[k];
            lk += __shfl_xor_sync(0xffffffffu, lk, 1);
            lk += __shfl_xor_sync(0xffffffffu, lk, 2);
            const float il = lk > 0.f ? 1.f / lk : 0.f;
            const int R = (2 * w + k) * 16 + h * 8 + g;
            const int ow = R % C, rec = rank * SL + R / C;
            const uint32_t rbar = mapa(bar, ow);
            const uint32_t ro = mapa(sbase + S::OFF_RO + rec * 128, ow);
            uint32_t a[8];
#pragma unroll
            for (int g8 = 0; g8 < 8; ++g8) a[g8] = pack_f16x2(o[4 * g8 + 2 * k] * il, o[4 * g8 + 2 * k + 1] * il);
#pragma unroll
            for (int gg = 0; gg < 8; gg += 4) {
#pragma unroll
                for (int s0 = 0; s0 < 4; s0 += 2) {
                    const uint32_t x = (t & 1) ? a[gg + s0] : a[gg + s0 + 1];
                    const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 1);
                    if (t & 1) a[gg + s0] = y; else a[gg + s0 + 1] = y;
                }
#pragma unroll
                for (int s0 = 0; s0 < 2; ++s0) {
                    const uint32_t x = (t & 2) ? a[gg + s0] : a[gg + s0 + 2];
                    const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 2);
                    if (t & 2) a[gg + s0] = y; else a[gg + s0 + 2] = y;
                }
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                             ::"r"(ro + 16 * (gg + t)), "r"(a[gg]), "r"(a[gg + 1]), "r"(a[gg + 2]), "r"(a[gg + 3]),
                             "r"(rbar) : "memory");
            }
            if (t == 0)
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                             ::"r"(mapa(sbase + S::OFF_RML + rec * 16, ow)), "f"(lk > 0.f ? -nb[k] : -1e30f), "f"(lk),
                             "f"(0.f), "f"(0.f), "r"(rbar) : "memory");
        }
    }

    // Wait for every record addressed to this rank, then merge, rmsnorm and gate. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const bool valid = slot < cnt;
        const int sv = valid ? slot : 0;
        const int R = rank + C * sv;
        float2 ml[C];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < C; c++) {
            ml[c] = *reinterpret_cast<const float2*>(smem + S::OFF_RML + (c * SL + sv) * 16);
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; c++) {
            const float wl = exp2f(ml[c].x - M) * ml[c].y;
            ls += wl;
            const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * SL + sv) * 64 + 4 * qd) * 2);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
        if (valid) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
        }
    }
}

template <int C, int ST, int PW, bool PAIRED_TAIL = false>
static cudaLaunchConfig_t g1q_config(int batch, cudaLaunchAttribute* attr) {
    static bool configured = false;
    if (!configured) {
        auto kern = g1q_slide8_kernel<C, ST, PW, PAIRED_TAIL>;
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring6<C, ST>::SMEM + 16);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(256 + 32 * PW, 1, 1);
    cfg.dynamicSmemBytes = Ring6<C, ST>::SMEM + 16;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (g_ring_policy != 0) {
        attr[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
        attr[1].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)g_ring_policy;
        cfg.numAttrs = 2;
    }
    return cfg;
}

template <int C, int ST, int PW, bool PAIRED_TAIL>
void g1q_launch_impl(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                int batch, cudaStream_t stream) {
    cudaLaunchAttribute attr[3];
    cudaLaunchConfig_t cfg = g1q_config<C, ST, PW, PAIRED_TAIL>(batch, attr);
    cfg.stream = stream;
    if (g_pdl) {
        attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs += 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, g1q_slide8_kernel<C, ST, PW, PAIRED_TAIL>, (const __nv_bfloat16*)qkv, seq_lens,
                                         page_table, pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp,
                                         (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_ring launch failed: ") + cudaGetErrorString(err));
    }
}

template <int C, int ST, int PW>
void g1q_launch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                int batch, cudaStream_t stream) {
    if constexpr (C == 12 && ST == 2 && PW == 2) {
        if (batch == 16) {
            g1q_launch_impl<C, ST, PW, true>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, cache_loc, ksp, vsp,
                                           out, qk_scale, batch, stream);
            return;
        }
    }
    g1q_launch_impl<C, ST, PW, false>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, cache_loc, ksp, vsp,
                                    out, qk_scale, batch, stream);
}

template <int C, int ST, int PW>
int g1q_occupancy() {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = g1q_config<C, ST, PW>(32, attr);
    int num = 0;
    cudaOccupancyMaxActiveClusters(&num, g1q_slide8_kernel<C, ST, PW>, &cfg);
    return num;
}

// Original OKC implementation: flat sliced verify attention with a cooperative warp-sliced merge.
// O07-02 continuation: n8 E4M3 QK for tails of at most eight valid keys.
// Only C8/ST4's n8 tail elides identity rescaling after both row references exist.
// Only C8/ST4 publishes native-order FP16 partials and transposes FP32 values after the merge.
// No valid keys or arithmetic precision are changed; all other routes keep the continuation parent.
__device__ __forceinline__ void flat_mma_n72(float* d,uint64_t da,uint64_t db,int acc) {
 asm volatile("{.reg .pred p; setp.ne.b32 p,%38,0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},%36,%37,p,1,1;}"
 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]) : "l"(da),"l"(db),"r"(acc));
}
template <int G>
__device__ __forceinline__ void flat_softmax8(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
                                            float sl, bool force) {
#pragma unroll
  for (int i = 0; i < 4 * G; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    mx[k] = fmaxf(s[2 * k], s[2 * k + 1]);
#pragma unroll
    for (int g = 1; g < G; ++g) mx[k] = fmaxf(mx[k], fmaxf(s[4 * g + 2 * k], s[4 * g + 2 * k + 1]));
  }
  if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -INFINITY;
      const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
      const float alpha = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
      l[k] *= alpha;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        if (g < G) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
        o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4 * G; ++i) s[i] = exp2f(s[i]);
#pragma unroll
  for (int g = 0; g < G; ++g) {
    l[0] += s[4 * g] + s[4 * g + 1];
    l[1] += s[4 * g + 2] + s[4 * g + 3];
  }
#pragma unroll
  for (int kk = 0; kk < (G + 3) / 4; ++kk) {
    const float* x = s + 16 * kk;
    p[4 * kk] = e4m3x4(x[0], x[1], G > 1 ? x[4] : 0.f, G > 1 ? x[5] : 0.f);
    p[4 * kk + 1] = e4m3x4(x[2], x[3], G > 1 ? x[6] : 0.f, G > 1 ? x[7] : 0.f);
    p[4 * kk + 2] = G > 2 ? e4m3x4(x[8], x[9], x[12], x[13]) : 0u;
    p[4 * kk + 3] = G > 2 ? e4m3x4(x[10], x[11], x[14], x[15]) : 0u;
  }
}
__device__ __forceinline__ void flat_mma_n8(float* d,uint64_t da,uint64_t db,int acc) {
 asm volatile("{.reg .pred p; setp.ne.b32 p,%6,0; wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3},%4,%5,p,1,1;}"
 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) : "l"(da),"l"(db),"r"(acc));
}
__device__ __forceinline__ void flat_qk8(float* d,uint32_t q,uint32_t k) {
 wg_fence();flat_mma_n8(d,desc(q),desc(k),0);flat_mma_n8(d,desc(q+2),desc(k+2),1);wg_commit();
}
// O07-02: only C8/ST2 skips forced identity rescaling after both row references exist.
// Our own specialization: the mx > 8 threshold, FP32 arithmetic and E4M3 rounding are unchanged.
// A two-bit initialized-row mask replaces two floating booleans; C8/ST4 keeps the parent helper.
template <int G>
__device__ __forceinline__ void flat_softmax_identity(float* s, uint32_t* p, float* nb, unsigned& has, float* l, float* o,
                                            float sl, bool force) {
#pragma unroll
  for (int i = 0; i < 4 * G; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    mx[k] = fmaxf(s[2 * k], s[2 * k + 1]);
#pragma unroll
    for (int g = 1; g < G; ++g) mx[k] = fmaxf(mx[k], fmaxf(s[4 * g + 2 * k], s[4 * g + 2 * k + 1]));
  }
  if (__any_sync(0xffffffff, (force && has != 3u) || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -INFINITY;
      const float d = (has & (1u << k)) != 0u ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
      const float alpha = exp2f(-d);
      if (vis) has |= 1u << k;
      nb[k] -= d;
      l[k] *= alpha;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        if (g < G) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
        o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4 * G; ++i) s[i] = exp2f(s[i]);
#pragma unroll
  for (int g = 0; g < G; ++g) {
    l[0] += s[4 * g] + s[4 * g + 1];
    l[1] += s[4 * g + 2] + s[4 * g + 3];
  }
#pragma unroll
  for (int kk = 0; kk < (G + 3) / 4; ++kk) {
    const float* x = s + 16 * kk;
    p[4 * kk] = e4m3x4(x[0], x[1], G > 1 ? x[4] : 0.f, G > 1 ? x[5] : 0.f);
    p[4 * kk + 1] = e4m3x4(x[2], x[3], G > 1 ? x[6] : 0.f, G > 1 ? x[7] : 0.f);
    p[4 * kk + 2] = G > 2 ? e4m3x4(x[8], x[9], x[12], x[13]) : 0u;
    p[4 * kk + 3] = G > 2 ? e4m3x4(x[10], x[11], x[14], x[15]) : 0u;
  }
}
// Piecewise-linear 2^x for the flat verify slices, with P as E4M3. The E4M3 byte of the linear 2^x of
// x = s sl + nb is 8 x + 56 (exponent and three mantissa bits) on [-7, 8.75], taken as the low byte of the f32
// 1.5 * 2^23 + 128 sat((x + 7) / 16); keys at or under x = -6.9375 and masked keys get code 0. The reference puts the row
// max at 2^2.125, on byte 73, so code 0 lies at 2^-9.06 of it, and moves when a tile passes 2^8.75 (byte 0x7E, 448).
constexpr float FLIN_TO = 2.125f, FLIN_AT = 8.75f;
__device__ __forceinline__ void wgmma_p_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ uint32_t flin_byte(float s, float a, float c) {
  float y, z;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(s), "f"(a), "f"(c));
  asm("fma.rn.f32 %0, %1, 128.0, 0f4B400000;" : "=f"(z) : "f"(y));
  return __float_as_uint(z);
}
__device__ __forceinline__ uint32_t flin_pack(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return prmt(prmt(a, b, 0x0040), prmt(c, d, 0x0040), 0x5410);
}
// The A fragments of P from s in the order softmax_fp8 packs them.
template <int G>
__device__ __forceinline__ void flin_bytes(const float* s, uint32_t* p, const float* nb, float sl) {
  const float a = sl * 0.0625f, c[2] = {(nb[0] + 7.f) * 0.0625f, (nb[1] + 7.f) * 0.0625f};
  uint32_t b[4 * G];
#pragma unroll
  for (int i = 0; i < 4 * G; ++i) b[i] = flin_byte(s[i], a, c[(i >> 1) & 1]);
#pragma unroll
  for (int kk = 0; kk < (G + 3) / 4; ++kk) {
    const uint32_t* x = b + 16 * kk;
    if constexpr (G == 1) {
      p[0] = prmt(x[0], x[1], 0x0040) & 0xFFFFu;
      p[1] = prmt(x[2], x[3], 0x0040) & 0xFFFFu;
    } else {
      p[4 * kk] = flin_pack(x[0], x[1], x[4], x[5]);
      p[4 * kk + 1] = flin_pack(x[2], x[3], x[6], x[7]);
    }
    if constexpr (G > 2) {
      p[4 * kk + 2] = flin_pack(x[8], x[9], x[12], x[13]);
      p[4 * kk + 3] = flin_pack(x[10], x[11], x[14], x[15]);
    } else {
      p[4 * kk + 2] = 0u;
      p[4 * kk + 3] = 0u;
    }
  }
}
// Rows whose max passes FLIN_AT (or, on a forced tile, rows not yet seen) move their reference to put the max at
// FLIN_TO, rescaling o and the row sums.
template <int G>
__device__ __forceinline__ void flin_rescale(float* mx, float* nb, unsigned& has, float* o, float* lacc) {
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
    mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
    const bool vis = mx[k] != -INFINITY;
    const float d = ((has & (1u << k)) != 0u ? mx[k] > FLIN_AT : vis) ? mx[k] - FLIN_TO : 0.f;
    const float alpha = exp2f(-d);
    if (vis) has |= 1u << k;
    nb[k] -= d;
    lacc[2 * k] *= alpha; lacc[2 * k + 1] *= alpha;
#pragma unroll
    for (int g = 0; g < 8; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
  }
}
template <int G>
__device__ __forceinline__ void flin_rowmax(const float* s, float* mx, const float* nb, float sl) {
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    mx[k] = fmaxf(s[2 * k], s[2 * k + 1]);
#pragma unroll
    for (int g = 1; g < G; ++g) mx[k] = fmaxf(mx[k], fmaxf(s[4 * g + 2 * k], s[4 * g + 2 * k + 1]));
    mx[k] = fmaf(mx[k], sl, nb[k]);
  }
}
// SAT false: the vote is on the row max of the raw scores. SAT true: the bytes are made first and a lane votes when one
// reaches 0x7F (x >= 8.8125, the E4M3 NaN code; bytes are at most 0x80, so adding 1 per byte never carries), then the
// max is reduced and the bytes remade only on a rescale.
template <int G, bool SAT>
__device__ __forceinline__ void flat_softmax_lin(const float* s, uint32_t* p, float* nb, unsigned& has, float* o,
                                                 float* lacc, float sl, bool force) {
  float mx[2];
  if constexpr (SAT) {
    flin_bytes<G>(s, p, nb, sl);
    uint32_t over = 0u;
#pragma unroll
    for (int j = 0; j < 4 * ((G + 3) / 4); ++j) over |= (p[j] + 0x01010101u) & ~0x7F7F7F7Fu;
    if (__any_sync(0xffffffff, (force && has != 3u) || over != 0u)) {
      flin_rowmax<G>(s, mx, nb, sl);
      flin_rescale<G>(mx, nb, has, o, lacc);
      flin_bytes<G>(s, p, nb, sl);
    }
  } else {
    flin_rowmax<G>(s, mx, nb, sl);
    if (__any_sync(0xffffffff, (force && has != 3u) || mx[0] > FLIN_AT || mx[1] > FLIN_AT))
      flin_rescale<G>(mx, nb, has, o, lacc);
    flin_bytes<G>(s, p, nb, sl);
  }
}
__device__ __forceinline__ void flat_ones_rs(float* d, const uint32_t* a, uint32_t ones) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_il(ones)), "r"(1));
}
// O += P V^T, and the row sums of P accumulate exactly in lacc (every column of an all-ones E4M3 B).
// ONES false drops the row sums (the gated RMS norm cancels them; the partial write takes l from max|O|).
template <bool WIDE, bool ONES>
__device__ __forceinline__ void flat_pv_lin(float* o, float* lacc, const uint32_t* p, uint32_t vt, uint32_t ones) {
  wg_fence();
  wgmma_p_rs(o, p, desc_il(vt));
  if (WIDE) wgmma_p_rs(o, p + 4, desc_il(vt + 256));
  if (ONES) flat_ones_rs(lacc, p, ones);
  if (WIDE && ONES) flat_ones_rs(lacc, p + 4, ones);
  wg_commit();
}
// The parent E4M3 tile engine and precision are retained.
// G91 continuation 2: complete128-byte-row gather per producer warp, shared landing barrier;
// retained complete prefill, four stages at B16 and two at B32; FP32 arithmetic unchanged.
template <int ST>
struct Flat46 {
    static constexpr int OFF_Q = ST * 16384;
    static constexpr int OFF_VT = OFF_Q + 8192;
    static constexpr int OFF_NVT = OFF_VT + 16384;
    static constexpr int OFF_NEW = OFF_NVT + ((ST == 2 || ST == 4) ? 8192 : 0);
    static constexpr int OFF_ROPE = OFF_NEW + 2048;
    static constexpr int OFF_BAR = OFF_ROPE + 2048;
    static constexpr int OFF_ONE = (OFF_BAR + 48 * ST + 48 + 127) / 128 * 128;
    static constexpr int SMEM = OFF_ONE + 256;
};

__device__ __forceinline__ void flat_v_transpose(uint32_t vs, uint32_t vt, int h, int kg, int lane) {
    const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
    const int key = 16 * kg + 8 * (mi & 1) + ri;
    const int chunk0 = mi >> 1, chunk1 = 2 + (mi >> 1);
    const uint32_t src0 = vs + key * 128 + (((4 * h + chunk0) ^ (key & 7)) << 4);
    const uint32_t src1 = vs + key * 128 + (((4 * h + chunk1) ^ (key & 7)) << 4);
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%8];\n"
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%4, %5, %6, %7}, [%9];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "r"(src0), "r"(src1));
    const uint32_t dbase = vt + (((j >> 2) * 4 + kg) << 7) + ((j & 3) << 5) + 4 * t;
    asm volatile("st.shared.b32 [%0], %1;\n"
                 "st.shared.b32 [%0+16], %2;\n"
                 "st.shared.b32 [%0+1024], %3;\n"
                 "st.shared.b32 [%0+1040], %4;\n"
                 "st.shared.b32 [%0+2048], %5;\n"
                 "st.shared.b32 [%0+2064], %6;\n"
                 "st.shared.b32 [%0+3072], %7;\n"
                 "st.shared.b32 [%0+3088], %8;\n"
                 :: "r"(dbase),
                    "r"(prmt(r0, r1, 0x6420)), "r"(prmt(r0, r1, 0x7531)),
                    "r"(prmt(r2, r3, 0x6420)), "r"(prmt(r2, r3, 0x7531)),
                    "r"(prmt(r4, r5, 0x6420)), "r"(prmt(r4, r5, 0x7531)),
                    "r"(prmt(r6, r7, 0x6420)), "r"(prmt(r6, r7, 0x7531))
                 : "memory");
}
__device__ __forceinline__ void flat_new_v_transpose(uint32_t vs, uint32_t vt, int h, int kg, int lane) {
    const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
    const int logical = 8 * (mi & 1) + ri;
    const int key = logical < 7 ? logical + 1 : 0;
    const int chunk0 = mi >> 1, chunk1 = 2 + (mi >> 1);
    const uint32_t src0 = vs + key * 128 + ((4 * h + chunk0) << 4);
    const uint32_t src1 = vs + key * 128 + ((4 * h + chunk1) << 4);
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%8];\n"
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%4, %5, %6, %7}, [%9];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "r"(src0), "r"(src1));
    const uint32_t dbase = vt + (((j >> 2) * 4 + kg) << 7) + ((j & 3) << 5) + 4 * t;
    asm volatile("st.shared.b32 [%0], %1;\n"
                 "st.shared.b32 [%0+16], %2;\n"
                 "st.shared.b32 [%0+1024], %3;\n"
                 "st.shared.b32 [%0+1040], %4;\n"
                 "st.shared.b32 [%0+2048], %5;\n"
                 "st.shared.b32 [%0+2064], %6;\n"
                 "st.shared.b32 [%0+3072], %7;\n"
                 "st.shared.b32 [%0+3088], %8;\n"
                 :: "r"(dbase),
                    "r"(prmt(r0, r1, 0x6420)), "r"(prmt(r0, r1, 0x7531)),
                    "r"(prmt(r2, r3, 0x6420)), "r"(prmt(r2, r3, 0x7531)),
                    "r"(prmt(r4, r5, 0x6420)), "r"(prmt(r4, r5, 0x7531)),
                    "r"(prmt(r6, r7, 0x6420)), "r"(prmt(r6, r7, 0x7531))
                 : "memory");
}

template <int C, int ST, int PW>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((ST == 4 ? 128 : g6_regs<256 + 32 * PW, 2>())) flat_slide8_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale, uint8_t* __restrict__ partial_o,
    float2* __restrict__ partial_ml, int* __restrict__ tickets) {
    static_assert(ST >= 2, "the parent producer schedule requires two stages");
    static_assert(PW == 2, "full-row producers use two warps");
    using S = Flat46<ST>;
    constexpr int L = 8, W = 2048, ROWS = 128, QIT = 5;
    constexpr int NS = PW > 2 ? PW / 2 : 1, HH = PW > 2 ? 1 : 2 / PW, JN = 8 / NS, KN = 4 / NS;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* Qs = smem + S::OFF_Q;
    uint8_t* Nw = smem + S::OFF_NEW;
    float2* rope = reinterpret_cast<float2*>(smem + S::OFF_ROPE);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t full = sbase + S::OFF_BAR, kfree = full + 16 * ST, landed = kfree + 16 * ST;
    const uint32_t vfree = landed + 16 * ST, nw_ready = vfree + 32;
    int* winner = reinterpret_cast<int*>(smem + S::OFF_BAR + 48 * ST + 40);
    // kready (stage, head), <8,2,2> only: the tile's K has landed and is fenced, so QK may start before the V transpose.
    constexpr bool KH = C == 8 && ST == 2;
    static_assert(!KH || S::OFF_BAR + 64 * ST + 48 <= S::OFF_ONE);
    const uint32_t kready = full + 48 * ST + 48;
    const int rank = blockIdx.x % C, b = blockIdx.x / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1, producer = warp >= 8;
    const int pw = warp - 8;
    const int seq = __ldg(seq_lens + b);
    if (tid == 0) bar_init(nw_ready, 256);
    if (!producer) {
        asm volatile("bar.arrive 3, %0;\n" ::"n"(256 + 32 * PW) : "memory");
    }
    const int ncached = min(seq, W - 1);
    // Original boundary compaction: first-window slots evicted by query j are
    // replaced by its j admitted new keys. Both operands are scored; no key is skipped.
    const bool compact = (ST == 2 || ST == 4) && C == 8 && ncached == W - 1;
    const bool make_new = last || (compact && rank == 0);
    const int T = (ncached + (compact ? 1 : L) + 63) >> 6;
    const int base_lo = 64 * (rank * T / C);
    const int base_hi = 64 * ((rank + 1) * T / C);
    const int shift_lo = (ST == 2 && C == 8 && !compact && rank == C - 1) ? max(0, ncached + L - base_lo - 256) : 0;
    const int shift_hi = (ST == 2 && C == 8 && !compact && rank == C - 2) ? max(0, ncached + L - base_hi - 256) : 0;
    const int lo = min(base_lo + shift_lo, ncached);
    const int hi = last ? ncached : min(base_hi + shift_hi, ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? (compact ? 1 : L) : 0);
    const int ntile = (n + 63) >> 6;
    const int* pt = page_table + (int64_t)b * pts + c0;
    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    constexpr bool SAT = ST == 4;
    // The ST 2 instance (verify 16 and 32) keeps no row sums: the gated RMS norm cancels the softmax denominator.
    constexpr bool ONES = ST != 2;
    float o[32], nb[2] = {0.f, 0.f}, lacc[4] = {0.f, 0.f, 0.f, 0.f}; unsigned initialized = 0u;
    if (producer) {
        constexpr int PA = ST == 2 ? 1 : 4, NIT = PA;
        const int sub = PW > 2 ? pw >> 1 : 0;
        auto head = [&](const int hh) { return PW > 2 ? (pw & 1) : pw + PW * hh; };
        uint64_t krow, vdelta;
        uint32_t shared_base;
        if constexpr (ST == 2) {
            asm volatile("mov.u64 %0, %2; mov.u64 %1, %3;" : "=l"(krow), "=l"(vdelta) :
                "l"((uint64_t)kc + (lane & 7) * 16), "l"((uint64_t)vc - (uint64_t)kc));
            asm volatile("mov.u32 %0, %1;" : "=r"(shared_base) : "r"(sbase));
        }
        int pg[NIT];
        auto page = [&](const int i, const int m) {
            const int gr = 64 * i + 32 * pw + lane;
            if constexpr (ST == 2) return n_c > 0 ? __ldg(pt + min(gr, n_c - 1)) : 0;
            else return gr < n_c ? __ldg(pt + gr) : 0;
        };
        auto issue_copies = [&](const int i, const int s) {
            if (ST != 2 || 64 * i < n_c) {
                const int chunk = lane & 7;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int row = 32 * pw + (lane >> 3) + 4 * j;
                    const int page_id = __shfl_sync(0xffffffffu, pg[0], row & 31);
                    if constexpr (ST == 2) {
                        const uint32_t off = shared_base + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
                        asm volatile("{ .reg .u64 ks, vs;\n"
                            "mad.wide.u32 ks, %3, 128, %1;\n"
                            "add.u64 vs, ks, %2;\n"
                            "cp.async.cg.shared.global [%0], [ks], 16;\n"
                            "cp.async.cg.shared.global [%4], [vs], 16; }" ::
                            "r"(off), "l"(krow), "l"(vdelta), "r"(page_id), "r"(off + 8192) : "memory");
                    } else {
                        if (64 * i + row < n_c) {
                            const int64_t src = (int64_t)page_id * 128 + chunk * 16;
                            const uint32_t off = sbase + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
                            cp16(off, kc + src);
                            cp16(off + 8192, vc + src);
                        }
                    }
                }
            }
        };
        auto issue = [&](const int i) {
            const int s = i % ST;
            if (i >= ST) {
                bar_wait(kfree + 16 * s, (i / ST - 1) & 1);
                bar_wait(kfree + 16 * s + 8, (i / ST - 1) & 1);
            }
            issue_copies(i, s);
            bar_cp_arrive(landed + 16 * s);
#pragma unroll
            for (int k = 0; k + 1 < NIT; ++k) pg[k] = pg[k + 1];
            pg[NIT - 1] = page(i + PA, 0);
        };
        const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
        auto process = [&](const int j) {
            const int s = j % ST, v = j & 1;
            const uint32_t vs = sbase + s * 16384 + 8192;
#pragma unroll
            for (int hh = 0; hh < HH; hh++) {
                const int h = head(hh);
                bar_wait(landed + 16 * s, (j / ST) & 1);
                if (j >= 2) bar_wait(vfree + 16 * v + 8 * h, ((j >> 1) - 1) & 1);
                if (64 * j + 64 > n_c) {
                    if (last) bar_wait(nw_ready, 0);
                    const int chunk = 4 * h + (lane & 3);
#pragma unroll
                    for (int jx = 0; jx < JN; jx++) {
                        const int row = (lane >> 2) + 8 * (JN * sub + jx), gr = 64 * j + row;
                        if (gr >= n_c && gr < pend) {
                            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                            if (gr < n) {
                                kv = *reinterpret_cast<const uint4*>(Nw + (gr - n_c) * 128 + chunk * 16);
                                vv = *reinterpret_cast<const uint4*>(Nw + 1024 + (gr - n_c) * 128 + chunk * 16);
                            }
                            uint8_t* dst = smem + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
                            *reinterpret_cast<uint4*>(dst) = kv;
                            *reinterpret_cast<uint4*>(dst + 8192) = vv;
                        }
                    }
                    __syncwarp();
                }
                if constexpr (KH) {
                    fence_async();
                    __syncwarp();
                    if (lane == 0) bar_arrive(kready + 16 * s + 8 * h);
                }
                const uint32_t vt = sbase + S::OFF_VT + v * 8192 + h * 4096;
                if (n - 64 * j > 16) {
#pragma unroll
                    for (int kk = 0; kk < KN; kk++) flat_v_transpose(vs, vt, h, KN * sub + kk, lane);
                } else if (sub == 0) {
                    flat_v_transpose(vs, vt, h, 0, lane);
                    vt_zero_hi(vt, lane);
                }
                if constexpr ((ST == 2 || ST == 4) && C == 8) {
                    if (compact && rank == 0 && j == 0) {
                        bar_wait(nw_ready, 0);
                        const int row = lane >> 2, chunk = 4 * h + (lane & 3);
                        uint4 nk = make_uint4(0,0,0,0);
                        if (row < 7) {
                            nk = *reinterpret_cast<const uint4*>(Nw + (row + 1) * 128 + chunk * 16);
                        }
                        const int off = row * 128 + ((chunk ^ (row & 7)) << 4);
                        *reinterpret_cast<uint4*>(smem + 8192 + off) = nk;
                        __syncwarp();
                        const uint32_t nvbase = sbase + S::OFF_NVT + h * 4096;
                        flat_new_v_transpose(sbase + S::OFF_NEW + 1024, nvbase, h, 0, lane);
                        vt_zero_hi(nvbase, lane);
                    }
                }
                fence_async();
                __syncwarp();
                if constexpr (KH) {
                    if (lane == 0) {
                        bar_arrive(full + 16 * s + 8 * h);
                        // QK may finish before this transpose, so kfree also waits for it before the stage refills.
                        bar_arrive(kfree + 16 * s + 8 * h);
                    }
                } else {
                    if (lane == 0) bar_arrive(full + 16 * s + 8 * h);
                }
            }
        };
#pragma unroll
        for (int k = 0; k < NIT; k++) pg[k] = page(k, 0);
        if (ntile > 0) issue_copies(0, 0);
        if (pw == 0 && lane == 0) {
#pragma unroll
            for (int s = 0; s < ST; s++) {
                bar_init(landed + 16 * s, 64);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    bar_init(full + 16 * s + 8 * h, NS);
                    if constexpr (KH) {
                        bar_init(kready + 16 * s + 8 * h, NS);
                        bar_init(kfree + 16 * s + 8 * h, 4 + NS);
                    } else {
                        bar_init(kfree + 16 * s + 8 * h, 4);
                    }
                }
            }
#pragma unroll
            for (int x = 0; x < 4; x++) bar_init(vfree + 8 * x, 4);
        }
        __syncwarp();
        asm volatile("bar.sync 1, 64;" ::: "memory");
        asm volatile("bar.arrive 2, %0;\n" ::"n"(256 + 32 * PW) : "memory");
        if (ntile > 0) {
            bar_cp_arrive(landed);
#pragma unroll
            for (int k = 0; k + 1 < NIT; ++k) pg[k] = pg[k + 1];
            pg[NIT - 1] = page(PA, 0);
        }
        if constexpr(ST==2) { if(ntile>1) issue(1); }
        else {
#pragma unroll 1
            for(int qi=1;qi<ST && qi<ntile;++qi) issue(qi);
        }
        asm volatile("bar.sync 3, %0;\n" ::"n"(256 + 32 * PW) : "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        for (int k = 0; k < ntile; ++k) {
            process(k);
#pragma unroll 1
            for (int x = k + ST; x <= k + ST && x < ntile; ++x) issue(x);
        }
    } else {
        // Every flat slice needs the same queries; the parent per-(token, pair) RoPE table and arithmetic
        // are duplicated locally. Only the final slice constructs and writes the new K/V rows.
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        // Issue all four query-row loads before the table/build work, retaining their raw BF16 bits.
        uint4 raw_q[QIT];
        int64_t new_loc=0;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int job = (tid >> 3) + 32 * it;
            raw_q[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + (job >> 4)) * 2304
                                                            + (job & 15) * 64) + part);
        }
        if (make_new) {
            const int j = tid >> 3;
            const int tok = (j & 15) >> 1;
            const int col = (j < 16 ? 1024 : 1152) + (j & 1) * 64;
            raw_q[4] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            new_loc=__ldg(cache_loc+b*L+tok);
        }
        {
            const float ang = (float)(seq + (tid >> 5)) * __ldg(inv_freq + (tid & 31));
            const float k = rintf(ang * 0.15915494309189535f);
            const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
            rope[tid] = make_float2(__cosf(red), __sinf(red));
        }
        asm volatile("bar.sync 4, 256;\n" ::: "memory");
        const int njobs = make_new ? ROWS + 4 * L : ROWS;
        const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
        for (int it = 0; it < QIT; it++) {
            const int job = (tid >> 3) + 32 * it;
            if (job >= njobs) continue;
            int tok;
            if (job < ROWS) tok = job >> 4;
            else if (job < ROWS + 2 * L) tok = (job - ROWS) >> 1;
            else tok = (job - ROWS - 2 * L) >> 1;
            float x[8];
            const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw_q[it]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __bfloat1622float2(hv[i]);
                x[2 * i] = f.x;
                x[2 * i + 1] = f.y;
            }
            const bool is_v = job >= ROWS + 2 * L;
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) ss += x[i] * x[i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            float mul = vinv;
            if (!is_v) {
                const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
                const float4 cs0 = reinterpret_cast<const float4*>(rope)[tok * 16 + 2 * part];
                const float4 cs1 = reinterpret_cast<const float4*>(rope)[tok * 16 + 2 * part + 1];
                const float cv[4] = {cs0.x, cs0.z, cs1.x, cs1.z}, sv[4] = {cs0.y, cs0.w, cs1.y, cs1.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                    x[2 * i] = e * cv[i] - o * sv[i];
                    x[2 * i + 1] = e * sv[i] + o * cv[i];
                }
                mul = job < ROWS ? 1.0f : kinv;
            }
            uint2 q8;
            q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
            q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
            if (job < ROWS) {
                *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
            } else {
                const int hh = (job - ROWS) & 1;
                const int64_t loc = new_loc;
                uint8_t* cache = is_v ? vc : kc;
                if (!compact || (last ? tok == 0 : tok > 0))
                    *reinterpret_cast<uint2*>(cache + loc * 128 + hh * 64 + part * 8) = q8;
                *reinterpret_cast<uint2*>(Nw + (is_v ? 1024 : 0) + tok * 128 + hh * 64 + part * 8) = q8;
            }
        }
        if (make_new) bar_arrive(nw_ready);
        if (tid < 64) reinterpret_cast<uint32_t*>(smem + S::OFF_ONE)[tid] = 0x38383838u;
        fence_async();
        asm volatile("bar.sync 2, %0;\n" ::"n"(256 + 32 * PW) : "memory");

        // Warpgroup h runs KV head h over this rank's tiles: S = Q K^T as two e4m3 wgmmas (Q row r is token r / 8,
        // query head 8h + r % 8), the lazy-rescale softmax with P packed to E4M3, then O += P V^T as e4m3 wgmmas.
        const int h = tid >> 7, tw = tid & 127, w = tw >> 5;
        const float sl = qk_scale * ksc;
        const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
        float sacc[32];
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
        // A runtime loop: under a cold L2 every straight-line instruction is fetched from HBM, so an unrolled
        // tile loop costs about a microsecond per tile in instruction misses.
        auto tile = [&](const int i, const bool masked, auto width) {
            constexpr int N = decltype(width)::value;
            constexpr bool WIDE = N == 64;
            constexpr int G = N / 8;
            const int s = i % ST;
            bar_wait((KH ? kready : full) + 16 * s + 8 * h, (i / ST) & 1);
            if constexpr (WIDE) qk(sacc, q_lo, k_lo + s * 1024);
            else if constexpr(N==16) qk16(sacc, q_lo, k_lo + s * 1024);
            else flat_qk8(sacc,q_lo,k_lo+s*1024);
            wg_wait<0>();
            if (lane == 0) bar_arrive(kfree + 16 * s + 8 * h);
            const int kr = 64 * i;
            if (masked) {
#pragma unroll
                for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
                    for (int k = 0; k < 2; ++k)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
                            if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
                        }
            }
            flat_softmax_lin<G, SAT>(sacc, p, nb, initialized, o, lacc, sl, i == 0 || masked);
            if constexpr (KH) bar_wait(full + 16 * s + 8 * h, (i / ST) & 1);
            flat_pv_lin<WIDE, ONES>(o, lacc, p, sbase + S::OFF_VT + h * 4096 + (i & 1) * 8192, sbase + S::OFF_ONE);
            wg_wait<0>();
            if (lane == 0) bar_arrive(vfree + 16 * (i & 1) + 8 * h);
        };
        // Only the first slice's first step uses compact boundary operands;
        // keep the regular four-tile loop's register frame and instruction stream intact.
        if constexpr ((ST == 2 || ST == 4) && C == 8) {
            if (compact && rank == 0) {
                bar_wait(full+8*h,0);
                float sf[36]; uint32_t pp[8],np[4]={};
                wg_fence();
                flat_mma_n72(sf,desc(q_lo),desc(k_lo),0);
                flat_mma_n72(sf,desc(q_lo+2),desc(k_lo+2),1);
                wg_commit(); wg_wait<0>();
                if(lane==0) bar_arrive(kfree+8*h);
#pragma unroll
                for(int k=0;k<2;++k)
#pragma unroll
                    for(int e=0;e<2;++e)
                        if(2*t+e<2*w+k) sf[2*k+e]=sf[32+2*k+e];
                flat_softmax_lin<8, SAT>(sf,pp,nb,initialized,o,lacc,sl,true);
#pragma unroll
                for(int k=0;k<2;++k) {
                    const uint32_t mask=(2*t<2*w+k?255u:0u)|(2*t+1<2*w+k?65280u:0u);
                    np[k]=pp[k]&mask;pp[k]&=~mask;
                }
                const uint32_t vt=sbase+S::OFF_VT+h*4096;
                wg_fence();
                wgmma_p_rs(o,pp,desc_il(vt));
                wgmma_p_rs(o,pp+4,desc_il(vt+256));
                wgmma_p_rs(o,np,desc_il(sbase+S::OFF_NVT+h*4096));
                if constexpr (ONES) {
                    flat_ones_rs(lacc,pp,sbase+S::OFF_ONE);
                    flat_ones_rs(lacc,pp+4,sbase+S::OFF_ONE);
                    flat_ones_rs(lacc,np,sbase+S::OFF_ONE);
                }
                wg_commit();wg_wait<0>();
                if(lane==0) bar_arrive(vfree+8*h);
            }
        }
        const int nfull = n >> 6, rem = n & 63;
        for (int i = compact && rank == 0 ? 1 : 0; i < nfull; ++i) {
            const int kr = 64 * i;
            // One wide-tile call site retains exact dynamic masking on the two boundaries.
            const bool masked = !(c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq);
            tile(i, masked, std::integral_constant<int,64>{});
        }
        if (rem > 16) tile(nfull, true, std::integral_constant<int,64>{});
        else if (rem > 8) tile(nfull, true, std::integral_constant<int,16>{});
        else if(rem > 0) tile(nfull, true, std::integral_constant<int,8>{});
    }

    // Prefetch this CTA's previous epoch while consumers pack their partials.
    // Only tid 256 owns this flag, and ordered kernel generations preserve its value.
    uint32_t* flags = reinterpret_cast<uint32_t*>(tickets) + (int64_t)b * C * 8; // D61_FLAG_PAD
    unsigned epoch = 0;
    if (tid == 256) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n"
                     : "=r"(epoch) : "l"(flags + rank * 8) : "memory");
    }
    // Each CTA writes exactly the parent's normalized-f16 partial and f32 (m,l), now into global scratch.
    if (!producer) {
        const int h = tid >> 7, w = (tid & 127) >> 5;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            // ONES: every column of the ones product holds the row's full sum, so no quad reduction. Otherwise l is
            // the row's largest |O| over 448: |O| <= 448 x the row sum, so l stays at most the true sum and eps acts
            // no more than in the reference, and the f16 partial stays in [-448, 448].
            float lk;
            if constexpr (ONES) {
                lk = lacc[2 * k];
            } else {
                float ao = 0.f;
#pragma unroll
                for (int g8 = 0; g8 < 8; ++g8) ao = fmaxf(ao, fmaxf(fabsf(o[4 * g8 + 2 * k]), fabsf(o[4 * g8 + 2 * k + 1])));
                ao = fmaxf(ao, __shfl_xor_sync(0xffffffffu, ao, 1));
                ao = fmaxf(ao, __shfl_xor_sync(0xffffffffu, ao, 2));
                lk = (initialized >> k) & 1u ? fmaxf(ao, 1e-30f) * (1.f / 448.f) : 0.f;
            }
            const float il = lk > 0.f ? 1.f / lk : 0.f;
            const int R = (2 * w + k) * 16 + h * 8 + g;
            const int64_t rec = ((int64_t)b * C + rank) * ROWS + R;
            // Native accumulator order: each lane publishes its own two16-byte vectors without a transpose.
            uint32_t a[8];
#pragma unroll
            for (int g8 = 0; g8 < 8; ++g8)
                a[g8] = pack_f16x2(o[4 * g8 + 2 * k] * il, o[4 * g8 + 2 * k + 1] * il);
#pragma unroll
            for (int gg = 0; gg < 8; gg += 4) {
                if constexpr(C != 8) {
#pragma unroll
                for (int s0 = 0; s0 < 4; s0 += 2) {
                    const uint32_t x = (t & 1) ? a[gg + s0] : a[gg + s0 + 1];
                    const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 1);
                    if (t & 1) a[gg + s0] = y; else a[gg + s0 + 1] = y;
                }
#pragma unroll
                for (int s0 = 0; s0 < 2; ++s0) {
                    const uint32_t x = (t & 2) ? a[gg + s0] : a[gg + s0 + 2];
                    const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 2);
                    if (t & 2) a[gg + s0] = y; else a[gg + s0 + 2] = y;
                }
                }
                *reinterpret_cast<uint4*>(partial_o + rec * 128 + 16 * (gg + t)) =
                    make_uint4(a[gg], a[gg + 1], a[gg + 2], a[gg + 3]);
            }
            if (t == 0) partial_ml[rec] = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
        }
    }
    // D61_COOP: guaranteed-progress cooperative launch, per-request release/acquire rendezvous.
    // Technique: fixed-count upfront vector loads, https://github.com/lee101/openkernels/blob/master/docs/ideas.md; independently implemented.
    // F16 leaf records are unchanged. Four lane groups split C and fold FP32 accumulators by shuffle.
    // One zero-initialized uint32 flag per CTA, in a workspace private to this
    // input dictionary and slice count. Every CTA advances only its own flag.
    static_assert(C > 0 && C <= 32, "one producer warp polls all request slices");
    // Publication barrier -> release store -> per-lane acquire loads -> CTA barrier
    // gives cumulative GPU visibility of every thread's ordinary partial stores.
    constexpr int RP = (ROWS + C - 1) / C, NR = RP > 8 ? 2 : 1, CG = C == 8 ? 1 : (4 / NR), CP = (C + CG - 1) / CG;
    static_assert(RP <= 8 * NR, "gate overlap expects one row round per consumer");
    const int qd = lane & 7, cg = C == 8 ? 0 : ((lane % (32 / NR)) >> 3);
    const int qd16 = lane & 15;
    const int d0_native = ((qd16 & 12) << 2) + ((qd16 & 3) << 1);
    const int rec_off_native = 16 * (((qd16 & 8) >> 1) | (qd16 & 3)) + 8 * ((qd16 >> 2) & 1);
    const int wr = warp * NR + lane / (32 / NR);
    const int gate_row = rank * RP + wr;
    float gate[C == 8 ? 4 : 8];
    // D61_PUBLISHED
    __syncthreads();
    // The first producer warp publishes its CTA epoch and polls all request flags
    // while consumers prepare gates. Cooperative launch guarantees waiting CTA progress.
    if (warp == 8) {
        if (lane == 0) {
            epoch += 1u;
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
                         :: "l"(flags + rank * 8), "r"(epoch) : "memory");
        }
        epoch = __shfl_sync(0xffffffffu, epoch, 0);
        constexpr unsigned wanted = 0xffffffffu >> (32 - C);
        while (true) {
            unsigned seen = 0;
            if (lane < C) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                             : "=r"(seen) : "l"(flags + lane * 8) : "memory");
            }
            const unsigned ready = __ballot_sync(0xffffffffu, seen == epoch);
            if ((ready & wanted) == wanted) break;
        }
    } else if (!producer && cg == 0 && gate_row < ROWS && wr < RP) {
        if constexpr (C == 8) {
            const __nv_bfloat16* gptr = qkv + (int64_t)(b * L + gate_row / 16) * 2304 + 1280 + (gate_row % 16) * 64 + d0_native;
            const uint2 gr = make_uint2(__ldg(reinterpret_cast<const uint32_t*>(gptr)),
                                        __ldg(reinterpret_cast<const uint32_t*>(gptr + 8)));
            const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&gr);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 gs = __bfloat1622float2(gv[i]);
                gate[2 * i] = 1.f / (1.f + __expf(-gs.x));
                gate[2 * i + 1] = 1.f / (1.f + __expf(-gs.y));
            }
            asm volatile("" : "+f"(gate[0]), "+f"(gate[1]), "+f"(gate[2]), "+f"(gate[3]) :: "memory");
        } else {
            const uint4 gr = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + gate_row / 16) * 2304
                                                                + 1280 + (gate_row % 16) * 64) + qd);
            const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&gr);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 gs = __bfloat1622float2(gv[i]);
                gate[2 * i] = 1.f / (1.f + __expf(-gs.x));
                gate[2 * i + 1] = 1.f / (1.f + __expf(-gs.y));
            }
            asm volatile("" : "+f"(gate[0]), "+f"(gate[1]), "+f"(gate[2]), "+f"(gate[3]),
                              "+f"(gate[4]), "+f"(gate[5]), "+f"(gate[6]), "+f"(gate[7]) :: "memory");
        }
        // D61_COOP_GATE_READY
    }
    __syncthreads();
    // D61_COOP_READY
    if (!producer) {
#pragma unroll 1
        for (int r0 = 0; r0 < RP; r0 += 8 * NR) {
            const int R = rank * RP + r0 + wr;
            const bool row_valid = R < ROWS && r0 + wr < RP;
            const unsigned row_mask = __ballot_sync(0xffffffffu, row_valid);
            if (row_valid) {
                if constexpr (C == 8) {
                    float2 ml[8];
                    uint2 raw[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const int64_t rec = ((int64_t)b * 8 + c) * ROWS + R;
                        ml[c] = partial_ml[rec];
                        raw[c] = *reinterpret_cast<const uint2*>(partial_o + rec * 128 + rec_off_native);
                    }
                    __syncwarp(row_mask);
                    // D61_COOP_LOADED
                    float M = fmaxf(fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x)),
                                    fmaxf(fmaxf(ml[4].x, ml[5].x), fmaxf(ml[6].x, ml[7].x)));
                    float ls = 0.f, a[4] = {};
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float w = exp2f(ml[c].x - M) * ml[c].y;
                        ls += w;
                        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&raw[c].x));
                        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&raw[c].y));
                        a[0] += w * v0.x; a[1] += w * v0.y;
                        a[2] += w * v1.x; a[3] += w * v1.y;
                    }
                    // D61_COOP_REDUCED
                    float ss = (a[0] * a[0] + a[1] * a[1]) + (a[2] * a[2] + a[3] * a[3]);
#pragma unroll
                    for (int d = 1; d < 16; d *= 2) ss += __shfl_xor_sync(row_mask, ss, d);
                    const float rn = vsc * rsqrtf(ss * (vsc * vsc * (1.f / 64.f)) + 1e-5f * ls * ls);
                    __nv_bfloat16* dst = out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + d0_native;
                    const __nv_bfloat162 y0 = __floats2bfloat162_rn(a[0] * rn * gate[0], a[1] * rn * gate[1]);
                    const __nv_bfloat162 y1 = __floats2bfloat162_rn(a[2] * rn * gate[2], a[3] * rn * gate[3]);
                    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&y0);
                    *reinterpret_cast<uint32_t*>(dst + 8) = *reinterpret_cast<const uint32_t*>(&y1);
                    // D61_COOP_WRITTEN
                } else {
                    float2 ml[CP];
                    uint4 raw[CP];
#pragma unroll
                    for (int i = 0; i < CP; ++i) {
                        const int c = cg + CG * i;
                        const int64_t rec = ((int64_t)b * C + c) * ROWS + R;
                        ml[i] = c < C ? partial_ml[rec] : make_float2(-1e30f,0.f);
                        raw[i] = c < C ? *reinterpret_cast<const uint4*>(partial_o + rec * 128 + qd * 16)
                                       : make_uint4(0u,0u,0u,0u);
                    }
                    __syncwarp(row_mask);
                    // D61_COOP_LOADED
                    float M = -1e30f;
#pragma unroll
                    for (int i = 0; i < CP; ++i) M=fmaxf(M,ml[i].x);
                    M=fmaxf(M,__shfl_xor_sync(row_mask,M,8));
                    if constexpr(CG==4) M=fmaxf(M,__shfl_xor_sync(row_mask,M,16));
                    float ls=0.f,a[8]={};
#pragma unroll
                    for (int i=0;i<CP;++i) {
                        const float w=exp2f(ml[i].x-M)*ml[i].y;
                        ls+=w;
                        const uint32_t u[4]={raw[i].x,raw[i].y,raw[i].z,raw[i].w};
#pragma unroll
                        for(int j=0;j<4;++j) {
                            const float2 v=__half22float2(*reinterpret_cast<const __half2*>(&u[j]));
                            a[2*j]+=w*v.x; a[2*j+1]+=w*v.y;
                        }
                    }
                    ls+=__shfl_xor_sync(row_mask,ls,8);
                    if constexpr(CG==4) ls+=__shfl_xor_sync(row_mask,ls,16);
#pragma unroll
                    for(int j=0;j<8;++j) {
                        a[j]+=__shfl_xor_sync(row_mask,a[j],8);
                        if constexpr(CG==4) a[j]+=__shfl_xor_sync(row_mask,a[j],16);
                    }
                    // D61_COOP_REDUCED
                    float ss=(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]+a[3]*a[3])
                            +(a[4]*a[4]+a[5]*a[5]+a[6]*a[6]+a[7]*a[7]);
#pragma unroll
                    for(int d=1;d<8;d*=2) ss+=__shfl_xor_sync(row_mask,ss,d);
                    const float rn=vsc*rsqrtf(ss*(vsc*vsc*(1.f/64.f))+1e-5f*ls*ls);
                    if(cg==0) {
                        uint32_t pk[4];
#pragma unroll
                        for(int i=0;i<4;++i) {
                            const __nv_bfloat162 y=__floats2bfloat162_rn(a[2*i]*rn*gate[2*i],
                                                                      a[2*i+1]*rn*gate[2*i+1]);
                            pk[i]=*reinterpret_cast<const uint32_t*>(&y);
                        }
                        *reinterpret_cast<uint4*>(out+(int64_t)(b*L+R/16)*1024+(R%16)*64+qd*8)=
                            make_uint4(pk[0],pk[1],pk[2],pk[3]);
                    }
                    // D61_COOP_WRITTEN
                }
            }
        }
    }
    // D61_COOP_DONE
    // No final CTA barrier is needed: ordered kernel completion protects every
    // prior-generation read before the next epoch. Equality handles uint32 wrap.
    // D61_COOP_DONE marks this thread's completion, not completion of all CTA rows.


}

template <int C, int ST, int PW>
static cudaLaunchConfig_t flat_config(int batch, cudaLaunchAttribute* attr) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(flat_slide8_kernel<C, ST, PW>, cudaFuncAttributeMaxDynamicSharedMemorySize, Flat46<ST>::SMEM);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(256 + 32 * PW, 1, 1);
    cfg.dynamicSmemBytes = Flat46<ST>::SMEM;
    cfg.attrs = attr;
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    cfg.numAttrs = 1;
    return cfg;
}

template <int C, int ST, int PW>
void flat_launch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                 void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                 int batch, cudaStream_t stream, void* partialO, void* partialML, int* ticket) {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = flat_config<C, ST, PW>(batch, attr);
    cfg.stream = stream;
    if (g_pdl) {
        attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, flat_slide8_kernel<C, ST, PW>, (const __nv_bfloat16*)qkv, seq_lens,
        page_table, pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale,
        (uint8_t*)partialO, (float2*)partialML, ticket);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("flat_slide8 launch failed: ") + cudaGetErrorString(err));
    }
}

template <int C, int ST, int PW>
int flat_occupancy() {
    cudaLaunchAttribute attr[2];
    (void)flat_config<C, ST, PW>(32, attr);
    int num = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num, flat_slide8_kernel<C, ST, PW>, 256 + 32 * PW, Flat46<ST>::SMEM);
    return num;
}

template void flat_launch<8, 2, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<8, 2, 2>();
template void flat_launch<12, 2, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<12, 2, 2>();
template void flat_launch<16, 2, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<16, 2, 2>();
template void flat_launch<24, 2, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<24, 2, 2>();
template void flat_launch<8, 4, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<8, 4, 2>();
G6_RING_INSTANCES
G6_HEAD_INSTANCES
}  // namespace g61pw
"""
# Built configs: ring (cluster C, stages ST, producer warps PW) and head split (C, PW).
RING_BUILD = [(6, 2, 2), (7, 2, 2), (8, 2, 2), (10, 2, 2), (12, 2, 2), (6, 6, 4)]
HEAD_BUILD = []
# Gen 5 ring kernel without producer warps (PW 0), (C, ST).
G5_RING = []
_RING_DECL = ("namespace g61pw {\n"
              "template <int C, int ST, int PW> void g6r_launch(const void*, const int*, const int*, int, const float*, "
              "void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);\n"
              "template <int C, int ST, int PW> int g6r_occupancy();\n"
              "template <int C, int ST, int PW> void g1q_launch(const void*, const int*, const int*, int, const float*, "
              "void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);\n"
              "template <int C, int ST, int PW> int g1q_occupancy();\n"
              "template <int C, int PW> void g6h_launch(const void*, const int*, const int*, int, const float*, void*, "
              "void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);\n"
              "template <int C, int ST> void g6o_rlaunch(const void*, const int*, const int*, int, const float*, "
              "void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);\n"
              "template <int C, int ST> int g6o_roccupancy();\n"
              "}  // namespace g61pw\nusing namespace g61pw;\n"
              )
_ARGS = "const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t"
VSLIDE_SRC = (VSLIDE_SRC.replace("{QREGS}", "{" + ", ".join(f"%{i}" for i in range(32)) + "}")
              .replace("QCONS", ", ".join(f'"+f"(d[{i}])' for i in range(32)))
              .replace("G6_RING_INSTANCES\n", "".join(
                  f"template void g6r_launch<{c}, {s}, {p}>({_ARGS}); template int g6r_occupancy<{c}, {s}, {p}>();\n"
                  f"template void g1q_launch<{c}, {s}, {p}>({_ARGS}); template int g1q_occupancy<{c}, {s}, {p}>();\n"
                  for c, s, p in RING_BUILD))
              .replace("G6_HEAD_INSTANCES\n", "".join(
                  f"template void g6h_launch<{c}, {p}>({_ARGS});\n" for c, p in HEAD_BUILD)))

VSLIDE_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
""" + _RING_DECL + r"""
int64_t ring_occupancy(int64_t cluster, int64_t stages, int64_t pw) {
""" + "".join(f"    if (cluster == {c} && stages == {st} && pw == 0) return g6o_roccupancy<{c}, {st}>();\n"
              for c, st in G5_RING) + "".join(f"    if (cluster == {c} && stages == {s} && pw == {p}) return g1q_occupancy<{c}, {s}, {p}>();\n"
              for c, s, p in RING_BUILD) + r"""    throw std::runtime_error("ring config not built");
}

void slide_verify(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
                  torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
                  torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t cluster, int64_t stages,
                  int64_t pw, int64_t split) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int batch = seq_lens.size(0);
#define ARGS qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0), \
        inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(), \
        k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale, batch, stream
""" + "".join(f"    if (cluster == {c} && stages == {st} && pw == 0) return g6o_rlaunch<{c}, {st}>(ARGS);\n"
              for c, st in G5_RING) + "".join(f"    if (stages < 0 && cluster == {c} && pw == {p}) return g6h_launch<{c}, {p}>(ARGS);\n"
              for c, p in HEAD_BUILD) + "".join(
    f"    if (split && cluster == {c} && stages == {s} && pw == {p}) return g1q_launch<{c}, {s}, {p}>(ARGS);\n"
    f"    if (cluster == {c} && stages == {s} && pw == {p}) return g6r_launch<{c}, {s}, {p}>(ARGS);\n"
    for c, s, p in RING_BUILD) + r"""    throw std::runtime_error("slide config not built");
}
"""


# Flat-grid ticket claim: our own implementation, preserving the parent's E4M3 tile and normalized partial format.
VSLIDE_CPP += r"""
namespace g61pw {
template <int C, int ST, int PW> void flat_launch(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*);
template <int C, int ST, int PW> int flat_occupancy();
}
int64_t flat_residency(int64_t slices) {
    if (slices == 8) return g61pw::flat_occupancy<8, 2, 2>();
    if (slices == 12) return g61pw::flat_occupancy<12, 2, 2>();
    if (slices == 16) return g61pw::flat_occupancy<16, 2, 2>();
    if (slices == 24) return g61pw::flat_occupancy<24, 2, 2>();
    throw std::runtime_error("flat config not built");
}
void flat_verify(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
                  torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
                  torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t slices,
                  torch::Tensor partial_o, torch::Tensor partial_ml, torch::Tensor tickets) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int batch = seq_lens.size(0);
#define F46ARGS qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0), \
        inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(), \
        k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale, batch, stream, \
        partial_o.data_ptr(), partial_ml.data_ptr(), tickets.data_ptr<int>()
    if (slices == 8) return g61pw::flat_launch<8, 2, 2>(F46ARGS);
    if (slices == 12) return g61pw::flat_launch<12, 2, 2>(F46ARGS);
    if (slices == 16) return g61pw::flat_launch<16, 2, 2>(F46ARGS);
    if (slices == 24) return g61pw::flat_launch<24, 2, 2>(F46ARGS);
#undef F46ARGS
    throw std::runtime_error("flat config not built");
}
"""

def _vslide_module():
    return _unit(
        name="o50f2_attention_vslide_v48",
        cpp_sources=[VSLIDE_CPP + "\nvoid set_pdl(bool on);\nvoid set_ring_policy(int64_t p);\n"],
        cuda_sources=[VSLIDE_SRC],
        functions=["slide_verify", "ring_occupancy", "flat_verify", "flat_residency", "set_pdl", "set_ring_policy"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    )

RING_C = (6, 7, 8, 10, 12)
RING_ST, RING_PW = 2, 2
# Ring configs (cluster C, stages ST, producer warps PW) per batch above 1, measured at 16 and 32. Batch 16 at C 6
# already runs 1 CTA/SM, so PW 4 (two producer warps per KV head, 384 threads) fits there and splits the transpose,
# and the free shared memory holds 6 stages; at 32 PW 4 would take two waves. Other batches take the C with the fewest
# tiles per rank among those that place every request's cluster in one wave (2 CTAs/SM).
# Batch 16 moved to C 12 (16 clusters of 12 CTAs, 3 tiles per rank) with the load-balancing placement hint, which
# holds 17 clusters against 16 under the default policy; measured 1.07 to 1.09x against (6, 6, 4) in one extension.
RING_CFG = {16: (12, 2, 2), 32: (7, 2, 2)}
# Cluster scheduling policy preference per batch (0 default, 1 spread, 2 load balancing).
RING_POLICY = {16: 2, 32: 0}
# Ring launches take the split query build (g1q_slide8_kernel) when set.
VQSPLIT = 1
# Head-split config (cluster C, producer warps PW) at batch 1.
HEAD_CFG = (16, 2)


def _ring_cfg(batch):
    if batch not in RING_CFG:
        fits = [c for c in RING_C if _VSLIDE.ring_occupancy(c, RING_ST, RING_PW) >= batch]
        RING_CFG[batch] = (min(fits, key=lambda c: (-(-33 // c), c)), RING_ST, RING_PW) if fits else None
    return RING_CFG[batch]



# Scratch keyed on device and shape, created before any timed call (see _FLAT_WORK); the strong references also
# retain captured graph pointers.
VFLAT_CONFIGS = {16: 8, 32: 8}
_VFLAT_WORK = {}


def _vflat_work(device, batch, q_len, slices):
    key = (str(device), batch, q_len, slices)
    if key not in _VFLAT_WORK:
        _VFLAT_WORK[key] = (torch.empty((batch, slices, 128, 64), dtype=torch.float16, device=device),
                            torch.empty((batch, slices, 128, 2), dtype=torch.float32, device=device),
                            torch.zeros((batch, slices, 8), dtype=torch.int32, device=device))
    return _VFLAT_WORK[key]


def _flat_verify(data, cfg, out, slices):
    device, batch = data["qkv"].device, cfg["batch"]
    po, ml, tickets = _vflat_work(device, batch, cfg["q_len"], slices)
    _VSLIDE.flat_verify(data["qkv"], data["seq_lens"], data["page_table"], _inv_freq(cfg["rope_theta"], out.device),
                        data["k_cache"], data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], out,
                        cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, slices, po, ml, tickets)
    return out


def _flat_chunks(data, cfg, out):
    """Batches that no ring places in one wave: the flat kernel per near-equal chunk of at most one wave."""
    device, batch = out.device, cfg["batch"]
    wave = torch.cuda.get_device_properties(device).multi_processor_count * _VSLIDE.flat_residency(8) // 8
    n = -(-batch // wave)
    po, ml, tickets = _vflat_work(device, batch, cfg["q_len"], 8)
    inv = _inv_freq(cfg["rope_theta"], device)
    qkv, loc, scale = data["qkv"], data["cache_loc"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    for i in range(n):
        b0, b1 = batch * i // n, batch * (i + 1) // n
        _VSLIDE.flat_verify(qkv[b0:b1], data["seq_lens"][b0:b1], data["page_table"][b0:b1], inv, data["k_cache"],
                            data["v_cache"], loc[8 * b0:8 * b1], data["k_scale"], data["v_scale"], out[b0:b1], scale,
                            8, po[b0:b1], ml[b0:b1], tickets[b0:b1])
    return out


def _slide_verify(data, cfg):
    batch, length = cfg["batch"], cfg["q_len"]
    qkv = data["qkv"]
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=qkv.device)
    if batch == 1:
        launch, idx = (_STREAM.slide_verify_head, HVT_IDX) if VERIFY1_HEAD else (_STREAM.slide_decode, VT_BASE + VT_IDX)
        if WG_VERIFY1 is not None:
            launch, idx = _STREAM.slide_wg_run, WG_VERIFY1
        launch(qkv, data["seq_lens"], data["page_table"], _inv_freq(cfg["rope_theta"], qkv.device), data["k_cache"],
               data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], out,
               cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, idx)
        return out
    if batch in VFLAT_CONFIGS:
        return _flat_verify(data, cfg, out, VFLAT_CONFIGS[batch])
    if _ring_cfg(batch) is None:
        return _flat_chunks(data, cfg, out)
    c, stages, pw = _ring_cfg(batch)
    _VSLIDE.set_ring_policy(RING_POLICY.get(batch, 0))
    _VSLIDE.slide_verify(qkv, data["seq_lens"], data["page_table"], _inv_freq(cfg["rope_theta"], qkv.device),
                         data["k_cache"], data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], out,
                         cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, c, stages, pw, VQSPLIT)
    return out


# Full layers below batch 8 on page-1 caches: G CTAs in clusters of C each hold a whole slice of at most NMAX
# cached-plus-new keys in shared memory, issue it at once as whole 128-byte rows, merge inside the cluster, and a
# PDL-chained Triton merge applies the gated norm. G comes from shapes alone so the page-table loads start beside
# seq_lens. Measured 11.7 us on decode 1 full; verify 1 full runs the E4M3-PV tile block with a QK and transpose
# lookahead and an owner-staged bulk merge push at 18.2 us.
FULLC_SRC = r"""
// PDL launch flag, set once from the Python PDL constant.
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
// Cluster scheduling policy preference (0 default, 1 spread, 2 load balancing), set from the Python routing table
// before each cluster launch.
static int g_cpol = 0;
void set_cpol(int64_t p) { g_cpol = (int)p; }
__host__ inline void add_cpol(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
    if (g_cpol == 0) return;
    attr[cfg.numAttrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attr[cfg.numAttrs].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)g_cpol;
    cfg.numAttrs += 1;
}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <math_constants.h>

namespace g101f {

__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Two E4M3 bytes (low byte first) to f16x2 (low half first); exact.
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t pair) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xffffu), __NV_E4M3);
    return (uint32_t)h.x | ((uint32_t)h.y << 16);
}

__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
    return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

// 128-byte rows in shared memory, 16-byte chunks XOR-swizzled by row so ldmatrix and cp.async are conflict-free.
__device__ __forceinline__ int swz(int row, int byte) {
    return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15);
}

__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

__device__ __forceinline__ void push4(uint32_t raddr, float4 v, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 ::"r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

__device__ __forceinline__ void push2(uint32_t raddr, float a, float b, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                 ::"r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}

template <int L, int C>
struct Shape {
    static constexpr int W = 2048;
    static constexpr int ROWS = L * 16;                    // query rows: token * 16 + head
    static constexpr int PER = (W - 1 + L + C - 1) / C;    // most keys one rank attends
    static constexpr int NROW = (PER + 31) / 32 * 32;
    static constexpr int RPR = ROWS / C;                   // output rows each rank merges
    static constexpr int RECV = RPR * C;                   // (row, source rank) records each rank receives
    // Shared memory: K rows, V rows (fp8, swizzled), fp8 queries, received partials (o, then (m, l)), decode
    // slice maxima and sums, mbarrier.
    static constexpr int OFF_V = NROW * 128;
    static constexpr int OFF_Q = 2 * NROW * 128;
    static constexpr int OFF_RO = OFF_Q + ROWS * 64;
    static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
    static constexpr int OFF_MX = OFF_RML + RECV * 8;
    static constexpr int OFF_BAR = OFF_MX + 2 * 4 * 16 * 4;
    static constexpr int SMEM = OFF_BAR + 16;
};

template <int L, int C>
__global__ void __launch_bounds__(256, 1) slide_cluster_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = Shape<L, C>;
    constexpr int W = S::W, ROWS = S::ROWS, RPR = S::RPR;
    constexpr int NIT = (S::PER + 31) / 32;
    constexpr int JOBS = ROWS + 4 * L;
    constexpr int JIT = (JOBS + 31) / 32;
    constexpr int GIT = (RPR + 15) / 16;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ks = smem;
    uint8_t* Vs = smem + S::OFF_V;
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
    float* Sl = Mx + 64;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    const int b = blockIdx.x / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;

    // Prologue: the page-table chain starts first; every other load is independent of it.
    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - 1);
    const int per = (ncached + L + C - 1) / C;
    const int lo = min(rank * per, ncached);
    const int hi = last ? ncached : min((rank + 1) * per, ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? L : 0);
    const int* pt = page_table + (int64_t)b * pts + c0;
    int pg[NIT];
#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int row = (tid >> 3) + 32 * it;
        pg[it] = row < n_c ? __ldg(pt + row) : 0;
    }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int njobs = last ? JOBS : ROWS;
    uint4 raw[JIT];
    int64_t loc[JIT];
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        int tok, col;
        if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
        else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
        else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < njobs) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }
    uint2 graw[GIT];
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const int R = rank + C * slot;
        graw[it] = make_uint2(0, 0);
        if (slot < RPR)
            graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
    }

    // Each rank receives RECV (row, source) records of 64 floats plus (m, l) through st.async on its mbarrier.
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RECV * 264));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int row = (tid >> 3) + 32 * it;
        if (row < n_c) {
            const int64_t src = (int64_t)pg[it] * 128 + part * 16;
            const uint32_t off = row * 128 + ((part ^ (row & 7)) << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
        }
    }
    asm volatile("cp.async.commit_group;\n" ::);

    // Padding rows of the last key tile are zeroed so masked keys never multiply a NaN byte.
    for (int i = tid; i < (((n + 31) & ~31) - n) * 8; i += 256) {
        const int row = n + (i >> 3);
        *reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
    }

    // Per-head rmsnorm, interleaved RoPE at seq + token, E4M3 rounding: queries to Qs; on the last rank the new
    // keys and values to the cache and to this rank's key rows. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= ROWS + 2 * L;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job >= njobs) continue;
        int tok;
        if (job < ROWS) tok = job >> 4;
        else if (!is_v) tok = (job - ROWS) >> 1;
        else tok = (job - ROWS - 2 * L) >> 1;
        float mul = vinv;
        if (!is_v) {
            const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
            const float pos = (float)(seq + tok);
            const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction
                // keeps the fast sin/cos accurate at positions near 1e5 radians.
                const float ang = pos * iv[i];
                const float k = rintf(ang * 0.15915494309189535f);
                const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                const float s = __sinf(red), c = __cosf(red);
                const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                x[2 * i] = e * c - o * s;
                x[2 * i + 1] = e * s + o * c;
            }
            mul = job < ROWS ? 1.0f : kinv;
        }
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        if (job < ROWS) {
            *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
        } else {
            const int h = (job - ROWS) & 1;
            uint8_t* cache = is_v ? vc : kc;
            uint8_t* rows = is_v ? Vs : Ks;
            *reinterpret_cast<uint2*>(cache + loc[it] * 128 + h * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(rows + swz(n_c + tok, h * 64 + part * 8)) = q8;
        }
    }
    __syncthreads();

    // Warp roles. Decode: KV head h, key tiles s, s + 4, ... (four key slices per head, merged in shared memory).
    // Verify: KV head h, query m-tile mt (tokens 2mt and 2mt + 1, eight heads each) over every key tile.
    // Both products run as m16n8k16 f16 MMAs with exact E4M3 -> f16 operands and FP32 accumulation. QK's k
    // index is permuted so a k-step's B fragment is one ldmatrix register: virtual k 2t + e <-> dim 4t + e and
    // 2t + 8 + e <-> dim 4t + 2 + e within each 16-dim chunk. PV's V^T fragments come from ldmatrix.trans
    // on byte pairs, so n-tile (c, par) holds dims 16c + 2n + par.
    constexpr int SL = L == 1 ? 4 : 1;
    const int h = warp & 1;
    const int s = L == 1 ? warp >> 1 : 0;
    const int mt = L == 1 ? 0 : warp >> 1;
    const float scale = qk_scale * ksc;
    const int R0 = L == 1 ? h * 8 + g : (2 * mt) * 16 + h * 8 + g;
    const int R1 = R0 + 16;
    uint32_t qf[4][4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(Qs + (L == 1 ? R0 : R1) * 64);
#pragma unroll
        for (int kc = 0; kc < 4; kc++) {
            const uint32_t w0 = q0[kc * 4 + t], w1 = L == 1 ? 0u : q1[kc * 4 + t];
            qf[kc][0] = e4m3x2_to_h2(w0);
            qf[kc][1] = e4m3x2_to_h2(w1);
            qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
            qf[kc][3] = e4m3x2_to_h2(w1 >> 16);
        }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t koff = sbase + lr * 128 + (((h * 4 + li) ^ lr) << 4);
    const uint32_t voff = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + (li >> 1)) ^ lr) << 4);
    const uint32_t voff2 = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][2][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int par = 0; par < 2; par++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[c][par][e] = 0.f;
    // Keys at positions c0 + idx in steps of 32; a step needs masks only at the window's edges or the rank's end.
    // m is kept in scaled log2 units; the scale is folded into the exponent's FMA.
    const int jmax = L - 1;
    const int nstep = (n + 31) >> 5;
    auto step = [&](const int kr, auto masked) {
        uint32_t kq[4][4], vq[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) ldsm4(kq[nt], koff + (kr + nt * 8) * 128);
        ldsm4t(vq[0], voff + kr * 128);
        ldsm4t(vq[1], voff2 + kr * 128);
        ldsm4t(vq[2], voff + (kr + 16) * 128);
        ldsm4t(vq[3], voff2 + (kr + 16) * 128);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) sc[nt][e] = 0.f;
#pragma unroll
            for (int kc = 0; kc < 4; kc++)
                mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
        }
        constexpr int HALVES = L == 1 ? 1 : 2;
#pragma unroll
        for (int half = 0; half < HALVES; half++) {
            const int p = seq + (L == 1 ? 0 : 2 * mt + half);
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float v = sc[nt][half * 2 + e];
                    if constexpr (decltype(masked)::value) {
                        const int idx = kr + nt * 8 + 2 * t + e;
                        const int kpos = c0 + idx;
                        v = (idx < n && kpos <= p && kpos > p - W) ? v : -INFINITY;
                        sc[nt][half * 2 + e] = v;
                    }
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(m[half], mx * scale);
            const float alpha = exp2f(m[half] - mnew);
            m[half] = mnew;
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float pe = exp2f(fmaf(sc[nt][half * 2 + e], scale, -mnew));
                    sc[nt][half * 2 + e] = pe;
                    sum += pe;
                }
            l[half] = l[half] * alpha + sum;
#pragma unroll
            for (int c = 0; c < 4; c++)
#pragma unroll
                for (int par = 0; par < 2; par++) {
                    o[c][par][half * 2] *= alpha;
                    o[c][par][half * 2 + 1] *= alpha;
                }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), L == 1 ? 0u : pack_h2(sc[2 * ks][2], sc[2 * ks][3]),
                                    pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]),
                                    L == 1 ? 0u : pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3])};
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
                for (int par = 0; par < 2; par++) {
                    const uint32_t sel = par ? 0x31u : 0x20u;
                    mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
                }
            }
        }
    };
    for (int tt = s; tt < nstep; tt += SL) {
        const int kr = tt * 32;
        if (kr + 32 <= n && c0 + kr > seq + jmax - W && c0 + kr + 31 <= seq) step(kr, std::false_type{});
        else step(kr, std::true_type{});
    }
#pragma unroll
    for (int half = 0; half < 2; half++) {
        l[half] += __shfl_xor_sync(0xffffffffu, l[half], 1);
        l[half] += __shfl_xor_sync(0xffffffffu, l[half], 2);
    }

    // Partials go to the rank that owns each row: row R to rank R % C, record (R / C) * C + this rank.
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (L == 1) {
        // Four key slices per head share a max; their rescaled sums meet in shared memory (over the K rows).
        float* Sb = reinterpret_cast<float*>(Ks);
        if (t == 0) Mx[s * 16 + R0] = m[0];
        __syncthreads();
        const float M = fmaxf(fmaxf(Mx[R0], Mx[16 + R0]), fmaxf(Mx[32 + R0], Mx[48 + R0]));
        const float f = exp2f(m[0] - M);
#pragma unroll
        for (int c = 0; c < 4; c++)
            *reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + 16 * c + 4 * t) =
                make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
        if (t == 0) Sl[s * 16 + R0] = l[0] * f;
        __syncthreads();
        const int R = tid >> 4, q = tid & 15;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + 4 * q);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        const int owner = R % C, rec = (R / C) * C + rank;
        const uint32_t rbar = mapa(bar, owner);
        push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
        if (q == 0) {
            const float Mr = fmaxf(fmaxf(Mx[R], Mx[16 + R]), fmaxf(Mx[32 + R], Mx[48 + R]));
            push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, Sl[R] + Sl[16 + R] + Sl[32 + R] + Sl[48 + R], rbar);
        }
    } else {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const int R = half ? R1 : R0;
            const int owner = R % C, rec = (R / C) * C + rank;
            const uint32_t rbar = mapa(bar, owner);
            const uint32_t ro = mapa(sbase + S::OFF_RO + (rec * 64 + 4 * t) * 4, owner);
#pragma unroll
            for (int c = 0; c < 4; c++)
                push4(ro + 64 * c, make_float4(o[c][0][half * 2], o[c][1][half * 2], o[c][0][half * 2 + 1],
                                               o[c][1][half * 2 + 1]), rbar);
            if (t == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), m[half], l[half], rbar);
        }
    }

    // Wait for every record addressed to this rank, then merge, rmsnorm and gate. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const bool valid = slot < RPR;
        const int sv = valid ? slot : 0;
        const int R = rank + C * sv;
        float2 ml[C];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < C; c++) {
            ml[c] = Rml[sv * C + c];
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; c++) {
            const float w = exp2f(ml[c].x - M);
            ls += w * ml[c].y;
            const float4 v = *reinterpret_cast<const float4*>(Ro + (sv * C + c) * 64 + 4 * qd);
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
        if (valid) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
        }
    }
}

template <int L, int C>
void launch_slide(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                  void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                  int batch, cudaStream_t stream) {
    constexpr int SMEM = Shape<L, C>::SMEM;
    auto kern = slide_cluster_kernel<L, C>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                         (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_cluster launch failed: ") + cudaGetErrorString(err));
    }
}

#define INST(L, C) template void launch_slide<L, C>(const void*, const int*, const int*, int, const float*, void*, void*, \
    const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);

// Full layers at small batch: request b is G CTAs (G / C clusters of C), CTA g holding its whole slice of cached
// keys in shared memory, issued at once. Each cluster merges its ranks through st.async into one unnormalized
// partial per query row; a PDL-chained Triton launch merges the G / C partials and applies the gated norm.
// Tile engine for L 8 from evo_g2_0_sliding-verify-wgmma-cluster.py: descriptors, wgmma, V convert, f16x2 softmax.
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void wgmma_e4m3(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, %32, %33, p, 1, 1;\n}\n"
               : QCONS : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_f16_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void qk(float* s, uint32_t q_lo, uint32_t k_lo) {
  wg_fence();
  wgmma_e4m3(s, desc(q_lo), desc(k_lo), 0);
  wgmma_e4m3(s, desc(q_lo + 2), desc(k_lo + 2), 1);
  wg_commit();
}
__device__ __forceinline__ void v_to_f16(uint32_t vt, uint32_t vst, int h, int t) {
  const int r = t & 63, sw = r & 7;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int ci = (t >> 6) + 2 * k;
    uint32_t x0, x1, x2, x3;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                 : "r"(vst + r * 128 + (((4 * h + ci) ^ sw) << 4)));
    uint32_t y[8];
    asm("{\n.reg .b16 a, b, c, d, e, f, g, h;\n"
        "mov.b32 {a, b}, %8;\nmov.b32 {c, d}, %9;\nmov.b32 {e, f}, %10;\nmov.b32 {g, h}, %11;\n"
        "cvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\ncvt.rn.f16x2.e4m3x2 %2, c;\ncvt.rn.f16x2.e4m3x2 %3, d;\n"
        "cvt.rn.f16x2.e4m3x2 %4, e;\ncvt.rn.f16x2.e4m3x2 %5, f;\ncvt.rn.f16x2.e4m3x2 %6, g;\ncvt.rn.f16x2.e4m3x2 %7, h;\n}"
        : "=r"(y[0]), "=r"(y[1]), "=r"(y[2]), "=r"(y[3]), "=r"(y[4]), "=r"(y[5]), "=r"(y[6]), "=r"(y[7])
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3));
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci) ^ sw) << 4)),
                 "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci + 1) ^ sw) << 4)),
                 "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
  }
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float2 sum_f16x2(uint32_t x) {
  return __half22float2(*reinterpret_cast<__half2*>(&x));
}
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void exp_pack(const float* x, uint32_t* p, uint32_t* hs) {
  hs[0] = hs[1] = 0;
#pragma unroll
  for (int g = 0; g < 8; ++g)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      p[2 * g + k] = pack_f16x2(exp2f(x[4 * g + 2 * k]), exp2f(x[4 * g + 2 * k + 1]));
      hs[k] = hadd2(hs[k], p[2 * g + k]);
    }
}
// s is an m64n64 accumulator: s[4g + 2k + e] is row warp*16 + lane/4 + 8k, column 8g + 2(lane%4) + e.
// P = 2^(s * sl + nb) against a per-row reference nb; a row moves its reference to its max (rescaling o and l)
// only when the tile max exceeds it by more than 8 or the tile is forced, so P stays at most 256 in f16.
__device__ __forceinline__ void softmax_f16x2(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
                                              float sl, bool force) {
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
    float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
    float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
    float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
    mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
    mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
    mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
  }
  if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool vis = mx[k] != -INFINITY;
      const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
      const float alpha = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
      l[k] *= alpha;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d;
        o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
      }
    }
  }
  uint32_t hs[2];
  exp_pack(s, p, hs);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float2 f = sum_f16x2(hs[k]);
    l[k] += f.x + f.y;
  }
}
// v_lo: descriptor low word of a 128B-swizzled f16 tile [64 keys][64 d], wgmma B MN-major (trans-b).
__device__ __forceinline__ void pv(float* o, const uint32_t* p, uint32_t v_lo) {
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
  wg_commit();
}

TCL8_BLOCK


template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
struct FShape {
    static constexpr bool M63_DIRECT_GLOBAL = L == 8 && C == 2 && NMAX == 640 && LOOP == 4 && (PUSH == 1 || PUSH == 3);
    static constexpr int ROWS = L * 16;                    // query rows: token * 16 + head
    static constexpr int TILE = L == 1 ? 32 : 64;          // keys per step: mma.sync 32, wgmma 64
    static constexpr int NROW = NMAX;                      // at most NMAX - L cached keys plus L new ones
    static constexpr int NS = L == 1 && (LA == 3 || LA == 4 || (LA == 5 || LA == 6)) ? 5 : 4;
    static constexpr int NTH = L == 1 ? NS * 64 : 512;         // L 8: two warpgroups per KV head, alternate tiles
    static constexpr int MINB = L == 1 && NMAX <= 384 ? 2 : 1;  // CTAs per SM
    static constexpr int SRC = C;                          // records per row at its owner
    static constexpr int RECV = ROWS;
    // L 8 per-warpgroup V tiles: LOOP 0 one f16 tile, else two E4M3 V^T tiles (TCL8).
    static constexpr int VH = L == 1 ? 0 : LOOP == 0 ? 4 * 8192 : 4 * 2 * TCL8_VT;
    // When the separate receive buffers would not fit, they sit over the K rows behind a cluster barrier.
    static constexpr bool OVL = 2 * NROW * 128 + ROWS * 64 + 544 + RECV * 264 + 1024 + VH > (MINB == 2 ? 113 : 226) * 1024;
    static constexpr int OFF_V = NROW * 128;
    static constexpr int OFF_Q = 2 * NROW * 128;
    static constexpr int OFF_MX = OFF_Q + ROWS * 64;
    static constexpr int OFF_BAR = OFF_MX + 2 * NS * 16 * 4;
    static constexpr int OFF_RO = OVL ? 0 : OFF_BAR + 16;
    static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
    static constexpr int END = OVL ? OFF_BAR + 16 : OFF_RML + RECV * 8;
    static constexpr int OFF_VH = (END + 1023) / 1024 * 1024;
    // LA 0: every tile issued in the prologue. 1 <= LA < 100: tiles k < LA issued in the prologue and tile k + LA
    // when tile k is awaited, from page-table entries kept in shared memory at OFF_PG. LA > 100: tiles k < LA - 100
    // in the prologue, the rest in one burst after the prologue barrier.
    static constexpr bool TRICKLE = L == 8 && LA > 0 && LA < 100;
    static constexpr int NT0 = L == 8 && LA > 0 ? (LA < 100 ? LA : LA - 100) : 1 << 20;
    static constexpr int OFF_PG = OFF_VH + VH;
    static constexpr int RAW_BYTES = L == 1 && (LA == 5 || LA == 6) ? NS * 16 * 64 * 4 : 0;
    static constexpr int SMEM = RAW_BYTES + OFF_PG + (L == 1 ? NROW * 4 : 0) + (TRICKLE ? 128 * ((NROW / 64 + 1) / 2) * 4 : 0);
    // L 8: the two warpgroups per head stage their partials [2][128 rows][68] and (m, l) over K and V after compute.
    static constexpr int OFF_ST = 72 * 1024;
    static_assert(L == 1 || (OFF_ST + 2 * 128 * 68 * 4 + 2 * 128 * 8 <= OFF_Q && (!OVL || OFF_RML + RECV * 8 <= OFF_ST)),
                  "staging overlaps");
    static_assert(!OVL || OFF_RML + RECV * 8 <= OFF_V, "receive buffers exceed the K rows");
    // PUSH: each rank receives [source][slot] records of 64 f16 (o / l) at OFF_RO and (m, l) at OFF_BML by bulk copy;
    // warpgroup pair slice 1 hands its registers to slice 0 through OFF_X, and slice 0 stages the combined rows by
    // owner in the V tiles.
    static constexpr int OFF_BML = OFF_RO + ROWS * 128;
    static constexpr int OFF_X = OFF_ST;
    static_assert(LA != 6 || (L == 1 && C == 2), "local bypass requires decode C2");
    static constexpr int RBYTES = L == 1 && LA == 6 ? (RECV / 2) * 264 : L == 8 && PUSH ? ROWS * 136 : RECV * 264;
    static_assert(L == 1 || !PUSH || (OFF_BML + ROWS * 8 <= OFF_X && OFF_X + 256 * 36 * 4 <= OFF_Q && ROWS * 136 <= VH),
                  "bulk push buffers overlap");
    static_assert(SMEM <= 232448, "shared memory");
    // L 8: cluster partials as normalized f16 for the CUDA merge.
    static constexpr bool H16 = L == 8;
};

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA, int FIXED_G = 0>
__global__ void __launch_bounds__(FShape<L, C, NMAX, LOOP, PUSH, LA>::NTH, FShape<L, C, NMAX, LOOP, PUSH, LA>::MINB) full_cluster_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int64_t* __restrict__ cache_loc,
    const float* __restrict__ ksp, const float* __restrict__ vsp, float* __restrict__ po, float2* __restrict__ pml,
    float qk_scale, int runtime_G, int P) {
    const int G = FIXED_G ? FIXED_G : runtime_G;
    using S = FShape<L, C, NMAX, LOOP, PUSH, LA>;
    constexpr int ROWS = S::ROWS, RPR = ROWS / C, NROW = S::NROW, TILE = S::TILE, NTH = S::NTH, SRC = S::SRC;
    constexpr int JOBS = ROWS + 4 * L;
    constexpr int JIT = (JOBS + NTH / 8 - 1) / (NTH / 8);
    constexpr int GIT = (RPR + NTH / 16 - 1) / (NTH / 16);
    // Tiles per streaming unit: L 1 a warp takes every fourth 32-key tile, L 8 a warpgroup every second 64-key tile.
    constexpr int NTU = L == 1 ? (NROW / 32 + S::NS - 1) / S::NS : (NROW / 64 + 1) / 2;
    constexpr int PGU = 4 * NTU;                           // L 1: 4 rows per lane per tile; L 8: 2 per thread per tile
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* Ks = smem;
    uint8_t* Vs = smem + S::OFF_V;
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
    float* Sl = Mx + S::NS * 16;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int b = FIXED_G ? 0 : blockIdx.x / G, gi = blockIdx.x - b * G;
    const int rank = gi % C, cl = gi / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    // Compute unit: L 1 warp (h, s) = (warp & 1, warp >> 1); L 8 warpgroup (h, s) = (wg & 1, wg >> 1). The two
    // heads' units of slice s (a warp pair or a warpgroup pair) stream that slice's whole 128-byte rows.
    const int h = L == 1 ? warp & 1 : (tid >> 7) & 1;
    const int s = L == 1 ? warp >> 1 : tid >> 8;
    const int pt8 = L == 1 ? tid & 63 : tid & 255;
    // L 8: each warpgroup streams its own head's 64-byte halves of its slice's rows (4 chunks of 16 B per row,
    // two rows per thread per tile), so a tile's landing is the warpgroup's own business.
    const int lr8 = L == 1 ? (pt8 >> 3) : (tid & 127) >> 2;

    // CTA gi holds cached keys [gi * P, gi * P + P), P from shapes only, so the page-table loads need no seq_lens:
    // seq_lens and the page table, then every K and V row of the slice, are two dependent round trips.
    const int c0 = gi * P;
    const int* pt = page_table + (int64_t)b * pts + c0;
    const int pmax = min(P, pts - c0);
    int pg[PGU];
#pragma unroll
    for (int k = 0; k < NTU; k++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int row = L == 1 ? 32 * (s + S::NS * k) + (pt8 >> 3) + 8 * e : 64 * (s + 2 * k) + lr8 + 32 * (e & 1);
            pg[4 * k + e] = (L == 1 || e < 2) && row < pmax ? __ldg(pt + row) : 0;
        }
    const int seq = __ldg(seq_lens + b);

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    uint4 raw[JIT];
    int64_t loc[JIT];
    // PDL: the code above reads only the page table, seq_lens, the scales and cached rows; qkv comes from the
    // previous kernel, so every thread waits for it here and dependents may launch from here on.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + NTH / 8 * it;
        int tok, col;
        if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
        else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
        else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < JOBS) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }

    if constexpr (!S::M63_DIRECT_GLOBAL) {
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RBYTES));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    }

    // The new keys go to the CTA whose slice ends at seq (the last one when seq = G * P).
    const int n_c = max(0, min(P, seq - c0));
    const bool last = FIXED_G == 132 ? (seq >= c0 && (seq < c0 + P || gi == G - 1)) : gi == min(seq / P, G - 1);
    const int n = n_c + (last ? L : 0);
    // One commit group per tile.
    const int chunk = L == 1 ? pt8 & 7 : 4 * h + (tid & 3);
    auto issue8 = [&](const int k, const int p0, const int p1) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int row = 64 * (s + 2 * k) + lr8 + 32 * e;
            if (row < n_c) {
                const int64_t src = (int64_t)(e ? p1 : p0) * 128 + chunk * 16;
                const uint32_t off = row * 128 + ((chunk ^ (row & 7)) << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
            }
        }
    };
    if constexpr (L == 8 && LA > 0) {
#pragma unroll
        for (int k = 0; k < NTU && k < S::NT0; k++) {
            issue8(k, pg[4 * k], pg[4 * k + 1]);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        if constexpr (S::TRICKLE) {
            int* PG = reinterpret_cast<int*>(smem + S::OFF_PG);
            if (chunk == 0) {
#pragma unroll
                for (int k = S::NT0; k < NTU; k++) {
                    PG[64 * (s + 2 * k) + lr8] = pg[4 * k];
                    PG[64 * (s + 2 * k) + lr8 + 32] = pg[4 * k + 1];
                }
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < NTU; k++) {
            if constexpr (L == 1) { if (k >= 1) continue; }
#pragma unroll
            for (int e = 0; e < (L == 1 ? 4 : 2); e++) {
                const int row = L == 1 ? 32 * (s + S::NS * k) + (pt8 >> 3) + 8 * e : 64 * (s + 2 * k) + lr8 + 32 * e;
                if (row < n_c) {
                    const int64_t src = (int64_t)pg[4 * k + e] * 128 + chunk * 16;
                    const uint32_t off = row * 128 + ((chunk ^ (row & 7)) << 4);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        }
    }

    if constexpr (L == 1) {
        if (chunk == 0) {
            int* PG = reinterpret_cast<int*>(smem + S::OFF_PG);
#pragma unroll
            for (int k = 1; k < NTU; ++k)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = 32 * (s + S::NS * k) + (pt8 >> 3) + 8 * e;
                    if (row < NROW) PG[row] = pg[4*k+e];
                }
        }
    }
    // Padding rows of the last key tile are zeroed so masked keys never multiply a NaN byte.
    for (int i = tid; i < (((n + TILE - 1) & ~(TILE - 1)) - n) * 8; i += NTH) {
        const int row = n + (i >> 3);
        *reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
    }

    // Per-head rmsnorm and E4M3 rounding: queries to Qs; on the CTA holding seq the new keys and values to the
    // cache and to this CTA's key rows, which no other CTA reads. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
    const int njobs = last ? JOBS : ROWS;
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + NTH / 8 * it;
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= ROWS + 2 * L;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job >= njobs) continue;
        int tok;
        if (job < ROWS) tok = job >> 4;
        else if (!is_v) tok = (job - ROWS) >> 1;
        else tok = (job - ROWS - 2 * L) >> 1;
        const float mul = is_v ? vinv : rsqrtf(ss * (1.0f / 64.0f) + 1e-5f) * (job < ROWS ? 1.0f : kinv);
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        if (job < ROWS) {
            // L 8: a 128B-swizzled [64 rows][128 B] tile, row token * 8 + head % 8, KV head h at byte h * 64.
            if constexpr (L == 1) *reinterpret_cast<uint2*>(Qs + job * 64 + ((part * 8) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((job & 7) << 3) : 0))) = q8;
            else *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
        } else {
            const int hh = (job - ROWS) & 1;
            uint8_t* cache = is_v ? vc : kc;
            uint8_t* rows = is_v ? Vs : Ks;
            *reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(rows + swz(n_c + tok, hh * 64 + part * 8)) = q8;
        }
    }
    if constexpr (L == 8 && LOOP != 0) {
        // Rows 64..71 of both V^T tiles of each warpgroup hold E4M3 1.0: PV's columns 64..71 sum each row of P.
        const uint32_t vt = sbase + S::OFF_VH + (tid >> 7) * 2 * TCL8_VT + 4096 + 4 * (tid & 127);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(vt), "r"(0x38383838u) : "memory");
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(vt + TCL8_VT), "r"(0x38383838u) : "memory");
    }
    if constexpr (L == 8) fence_async();
    __syncthreads();
    if constexpr (L == 8 && LA > 100) {
#pragma unroll
        for (int k = S::NT0; k < NTU; k++) {
            issue8(k, pg[4 * k], pg[4 * k + 1]);
            asm volatile("cp.async.commit_group;\n" ::);
        }
    }

    if constexpr (L == 1) {
        // Warp (h, s): KV head h over its own tiles s, s + 4, ...; m16n8k16 f16 MMAs on exact E4M3 -> f16
        // operands with the start file's permuted QK k index and ldmatrix.trans V^T fragments.
        // LOOP 2: E4M3 m16n8k32 MMAs. A query word and a K ldmatrix word hold the same four dims in the same byte
        // order, so query words kc = 2 kb, 2 kb + 1 are the A operand of k block kb as they are stored. P is
        // E4M3(2^(x - m)) against a lazy row reference m, and its k slots 4t + j / 16 + 4t + j are keys 2t, 2t + 1,
        // 8 + 2t, 9 + 2t (+ 16), which the V operands follow.
        constexpr bool F8 = LOOP == 2;
        constexpr float D1_T = 8.75f;
        const float scale = qk_scale * ksc;
        const int R0 = h * 8 + g;
        uint32_t qf[4][4];
        uint32_t qa[2][4];
        {
            const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
#pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                // Inverse of the exact 8-byte query-chunk XOR permutation.
                const uint32_t w0 = q0[(kc * 4 + t) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((R0 & 7) << 1) : 0)];
                if constexpr (F8) {
                    qa[kc >> 1][(kc & 1) * 2] = w0;
                    qa[kc >> 1][(kc & 1) * 2 + 1] = 0u;
                } else {
                    qf[kc][0] = e4m3x2_to_h2(w0);
                    qf[kc][1] = 0u;
                    qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
                    qf[kc][3] = 0u;
                }
            }
        }
        const int lr = lane & 7, li = lane >> 3;
        const uint32_t koff = sbase + lr * 128 + (((h * 4 + li) ^ lr) << 4);
        const uint32_t voff = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + (li >> 1)) ^ lr) << 4);
        const uint32_t voff2 = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
        float m = -1e30f, l = 0.f, o[4][2][4];
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int par = 0; par < 2; par++)
#pragma unroll
                for (int e = 0; e < 4; e++) o[c][par][e] = 0.f;
        auto step = [&](const int kr, auto masked) {
            uint32_t kq[4][4], vq[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) ldsm4(kq[nt], koff + (kr + nt * 8) * 128);
            ldsm4t(vq[0], voff + kr * 128);
            ldsm4t(vq[1], voff2 + kr * 128);
            ldsm4t(vq[2], voff + (kr + 16) * 128);
            ldsm4t(vq[3], voff2 + (kr + 16) * 128);
            float sc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
#pragma unroll
                for (int e = 0; e < 4; e++) sc[nt][e] = 0.f;
                if constexpr (F8) {
                    mma_e4m3(sc[nt], qa[0], kq[nt][0], kq[nt][1]);
                    mma_e4m3(sc[nt], qa[1], kq[nt][2], kq[nt][3]);
                } else {
#pragma unroll
                    for (int kc = 0; kc < 4; kc++)
                        mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
                }
            }
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float v = sc[nt][e];
                    if constexpr (decltype(masked)::value) {
                        v = kr + nt * 8 + 2 * t + e < n ? v : -INFINITY;
                        sc[nt][e] = v;
                    }
                    mx = fmaxf(mx, v);
                }
            if constexpr (F8) {
                // The warp moves m only when one of its scores passes m + D1_T, so P stays at most 2^D1_T, under
                // E4M3's 448, and m is one of the row's scores, so the byte's 2^-9 floor sits at or under 2^-9 of the
                // running max. The gated RMS norm cancels any per-row scale, so l is 0.25 per lane from the first move.
                if (__any_sync(0xffffffffu, mx * scale > m + D1_T)) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float mnew = fmaxf(m, mx * scale);
                    const float alpha = exp2f(m - mnew);
                    m = mnew;
                    l = 0.25f;
#pragma unroll
                    for (int c = 0; c < 4; c++)
#pragma unroll
                        for (int par = 0; par < 2; par++) {
                            o[c][par][0] *= alpha;
                            o[c][par][1] *= alpha;
                        }
                }
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
#pragma unroll
                    for (int e = 0; e < 2; e++) sc[nt][e] = exp2f(fmaf(sc[nt][e], scale, -m));
            } else {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(m, mx * scale);
            const float alpha = exp2f(m - mnew);
            m = mnew;
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float pe = exp2f(fmaf(sc[nt][e], scale, -mnew));
                    sc[nt][e] = pe;
                    sum += pe;
                }
            l = l * alpha + sum;
#pragma unroll
            for (int c = 0; c < 4; c++)
#pragma unroll
                for (int par = 0; par < 2; par++) {
                    o[c][par][0] *= alpha;
                    o[c][par][1] *= alpha;
                }
            }
            if constexpr (F8) {
                const uint32_t pa[4] = {f2_to_e4m3x2(sc[0][0], sc[0][1]) | (f2_to_e4m3x2(sc[1][0], sc[1][1]) << 16), 0u,
                                        f2_to_e4m3x2(sc[2][0], sc[2][1]) | (f2_to_e4m3x2(sc[3][0], sc[3][1]) << 16), 0u};
#pragma unroll
                for (int c = 0; c < 4; c++)
#pragma unroll
                    for (int par = 0; par < 2; par++) {
                        const uint32_t sel = par ? 0x7531u : 0x6420u;
                        const uint32_t* v0 = vq[c >> 1];
                        const uint32_t* v1 = vq[2 + (c >> 1)];
                        mma_e4m3(o[c][par], pa, __byte_perm(v0[(c & 1) * 2], v0[(c & 1) * 2 + 1], sel),
                                 __byte_perm(v1[(c & 1) * 2], v1[(c & 1) * 2 + 1], sel));
                    }
            } else {
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), 0u,
                                        pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]), 0u};
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
                    for (int par = 0; par < 2; par++) {
                        const uint32_t sel = par ? 0x31u : 0x20u;
                        mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
                    }
                }
            }
            }
        };
        if constexpr (LA == 1 || LA == 3 || LA == 4 || (LA == 5 || LA == 6)) {

        // Own running-address gather: pin uniform slice state and cache bases once.
        const uint32_t su = __shfl_sync(~0u, (uint32_t)s, 0);
        const uint32_t nu = __shfl_sync(~0u, (uint32_t)n, 0);
        int irow = 32 * (s + S::NS) + (pt8 >> 3);
        uint32_t idst = sbase + irow * 128 + ((chunk ^ (irow & 7)) << 4);
        uint32_t ipg = sbase + S::OFF_PG + irow * 4;
        const uint8_t *kcc, *vcc;
        asm volatile("mov.b64 %0, %1;" : "=l"(kcc) : "l"(kc + chunk * 16));
        asm volatile("mov.b64 %0, %1;" : "=l"(vcc) : "l"(vc + chunk * 16));
#pragma unroll 1
        for (uint32_t k = 0; k < NTU; k++) {
            const uint32_t kr = 32 * (su + S::NS * k);
            if (kr >= nu) break;
            if (k + 1 < NTU) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (irow + 8 * e < n_c) {
                        int pg0;
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg0) : "r"(ipg + 32 * e));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(idst + 1024 * e), "l"(kcc + (int64_t)pg0 * 128));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(idst + S::OFF_V + 1024 * e), "l"(vcc + (int64_t)pg0 * 128));
                    }
                }
            }
            irow += S::NS * 32; idst += S::NS * 4096; ipg += S::NS * 128;
            asm volatile("cp.async.commit_group;");
            cp_wait<1>();
            named_sync(1 + s, 64);
            if (kr + 32 <= nu) step(kr, std::false_type{});
            else step(kr, std::true_type{});
        }
        } else {
#pragma unroll 1
        for (int k = 0; k < NTU; k++) {
            const int kr = 32 * (s + S::NS * k);
            if (kr >= n) break;
            const int kn = k + 1;
            if (kn < NTU) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = 32 * (s + S::NS * kn) + (pt8 >> 3) + 8 * e;
                    if (row < n_c) {
                        const int64_t src = (int64_t)reinterpret_cast<const int*>(smem + S::OFF_PG)[row] * 128 + chunk * 16;
                        const uint32_t off = row * 128 + ((chunk ^ (row & 7)) << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + off), "l"(kc + src));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + S::OFF_V + off), "l"(vc + src));
                    }
                }
            }
            asm volatile("cp.async.commit_group;");
            cp_wait<1>();
            named_sync(1 + s, 64);
            if (kr + 32 <= n) step(kr, std::false_type{});
            else step(kr, std::true_type{});
        }
        }
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);


        if constexpr ((LA == 5 || LA == 6)) {
            // Stage unscaled FP32 partials into a disjoint scratch region so a
            // fast slice never overwrites K/V still consumed by another slice.
            // The owner folds maxima and values after one CTA barrier.
            float* Sb = reinterpret_cast<float*>(smem + S::SMEM - S::RAW_BYTES);
            if (t == 0) { Mx[s * 16 + R0] = m; Sl[s * 16 + R0] = l; }
#pragma unroll
            for (int c = 0; c < 4; ++c)
                *reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + ((16 * c + 4 * t) ^ ((R0 & 1) << 4))) =
                    make_float4(o[c][0][0], o[c][1][0], o[c][0][1], o[c][1][1]);
            __syncthreads();
            asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
            if (tid < 256) {
                const int R = tid >> 4, q = tid & 15;
                float mm[S::NS], ll[S::NS];
                float4 vals[S::NS];
#pragma unroll
                for (int z = 0; z < S::NS; ++z) {
                    mm[z] = Mx[z * 16 + R]; ll[z] = Sl[z * 16 + R];
                    vals[z] = *reinterpret_cast<const float4*>(Sb + (z * 16 + R) * 64 + ((4 * q) ^ ((R & 1) << 4)));
                }
                float M = -INFINITY;
#pragma unroll
                for (int z = 0; z < S::NS; ++z) M = fmaxf(M, mm[z]);
                float4 acc = make_float4(0.f,0.f,0.f,0.f);
                float den = 0.f;
#pragma unroll
                for (int z = 0; z < S::NS; ++z) {
                    const float w = exp2f(mm[z] - M);
                    den += w * ll[z];
                    acc.x += w * vals[z].x; acc.y += w * vals[z].y;
                    acc.z += w * vals[z].z; acc.w += w * vals[z].w;
                }
                const int owner = R % C, rec = (R / C) * SRC + rank;
                const uint32_t rbar = mapa(bar, owner);
                if constexpr (LA == 6) {
                    // Publish peer rows before any owner lane waits: each warp
                    // contains both ownership groups, so reconvergence is required.
                    if (owner != rank) {
                        push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), acc, rbar);
                        if (q == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), M, den, rbar);
                    }
                    __syncwarp();
                    if (owner == rank) {
                        asm volatile("{ .reg .pred p; LOCAL_WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra LOCAL_WAIT_%=; }" :: "r"(bar) : "memory");
                        const int peer_rec = (R / C) * SRC + (1 - rank);
                        const float2 ml = Rml[peer_rec];
                        const float4 v = *reinterpret_cast<const float4*>(Ro + peer_rec * 64 + 4 * q);
                        const float common = fmaxf(M, ml.x);
                        const float own_w = exp2f(M-common), peer_w = exp2f(ml.x-common);
                        acc.x = own_w*acc.x + peer_w*v.x; acc.y = own_w*acc.y + peer_w*v.y;
                        acc.z = own_w*acc.z + peer_w*v.z; acc.w = own_w*acc.w + peer_w*v.w;
                        const int64_t row = ((int64_t)b * (G / C) + cl) * ROWS + R;
                        *reinterpret_cast<float4*>(po + row * 64 + 4 * q) = acc;
                        if (q == 0) pml[row] = make_float2(common, own_w*den + peer_w*ml.y);
                    }
                } else {
                    push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), acc, rbar);
                    if (q == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), M, den, rbar);
                }
            }
            if constexpr (LA == 6) return;
        } else {
        // Four key slices per head share a max; their rescaled sums meet in shared memory (over the K rows).
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        // Conflict-free partial staging technique: lee101/openkernels docs/ideas.md; own decode XOR map.
        float* Sb = reinterpret_cast<float*>(Ks);
        if (t == 0) Mx[s * 16 + R0] = m;
        __syncthreads();
        float M = -INFINITY;
#pragma unroll
        for (int si = 0; si < S::NS; ++si) M = fmaxf(M, Mx[si * 16 + R0]);
        const float f = exp2f(m - M);
#pragma unroll
        for (int c = 0; c < 4; c++)
            *reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + ((16 * c + 4 * t) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((R0 & 1) << 4) : 0))) =
                make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
        if (t == 0) Sl[s * 16 + R0] = l * f;
        __syncthreads();
        if (tid < 256) {
        const int R = tid >> 4, q = tid & 15;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < S::NS; sl++) {
            const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + ((4 * q) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((R & 1) << 4) : 0)));
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        const int owner = R % C, rec = (R / C) * SRC + rank;
        const uint32_t rbar = mapa(bar, owner);
        push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
        if (q == 0) {
            float Mr = -INFINITY, ltotal = 0.f;
#pragma unroll
            for (int si = 0; si < S::NS; ++si) { Mr = fmaxf(Mr, Mx[si * 16 + R]); ltotal += Sl[si * 16 + R]; }
            push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, ltotal, rbar);
        }
        }
        }
    } else {
        // Warpgroup (h, s) runs KV head h over tiles s, s + 2, ... in 64-key tiles: S = Q K^T as two e4m3 wgmmas
        // (Q row r is token r / 8, query head 8h + r % 8). LOOP 0: the f16x2 lazy-rescale softmax, V converted to the
        // warpgroup's f16 tile, then O += P V as four f16 wgmmas with P from registers. LOOP 1 + PIPE: the TCL8
        // E4M3 block (P and V^T in E4M3, row sums from the ones columns).
        const int wg = tid >> 7, w = (tid >> 5) & 3;
        const float sl = qk_scale * ksc;
        const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
        // Tile k of this warpgroup has landed once at most NTU - 1 - k of its slice's commit groups are pending.
        auto land = [&](const int k) {
            if constexpr (S::TRICKLE) {
                // Issue tile k + LA (an empty group past the slice), so exactly LA groups are newer than tile k's.
                const int kn = k + LA;
                if (kn < NTU) {
                    const int* PG = reinterpret_cast<const int*>(smem + S::OFF_PG);
                    const int r0 = 64 * (s + 2 * kn) + lr8;
                    issue8(kn, r0 < n_c ? PG[r0] : 0, r0 + 32 < n_c ? PG[r0 + 32] : 0);
                }
                asm volatile("cp.async.commit_group;\n" ::);
                cp_wait<LA>();
            } else {
                [&]<int... K>(std::integer_sequence<int, K...>) { ((NTU - 1 - k == K ? cp_wait<K>() : void()), ...); }(
                    std::make_integer_sequence<int, NTU>{});
            }
            fence_async();
            named_sync(7 + wg, 128);
        };
        float o[LOOP == 0 ? 32 : 36], nb[2] = {0.f, 0.f}, lsum[2];
        int ntiles = 0;
        if constexpr (LOOP == 0) {
            const uint32_t vt = sbase + S::OFF_VH + wg * 8192, v_lo = desc_lo(vt);
            float sacc[32], has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
            uint32_t p[16];
#pragma unroll
            for (int i = 0; i < 32; ++i) o[i] = 0.f;
            auto tile = [&](const int i, auto masked, const bool first) {
                qk(sacc, q_lo, k_lo + i * 512);
                v_to_f16(vt, sbase + S::OFF_V + i * 8192, h, tid & 127);
                fence_async();
                named_sync(3 + wg, 128);
                wg_wait<0>();
                const int kr = 64 * i;
                if constexpr (decltype(masked)::value) {
#pragma unroll
                    for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
                        for (int k = 0; k < 2; ++k)
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int idx = kr + 8 * g8 + 2 * t + e;
                                if (!(idx < n && c0 + idx <= seq + 2 * w + k)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
                            }
                }
                softmax_f16x2(sacc, p, nb, has, l, o, sl, first || decltype(masked)::value);
                pv(o, p, v_lo);
                wg_wait<0>();
            };
#pragma unroll 1
            for (int k = 0; k < NTU; ++k) {
                const int i = s + 2 * k, kr = 64 * i;
                if (kr >= n) break;
                land(k);
                if (kr + 64 <= n && c0 + kr + 63 <= seq) tile(i, std::false_type{}, k == 0);
                else tile(i, std::true_type{}, k == 0);
                ntiles++;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                float lk = l[k];
                lk += __shfl_xor_sync(0xffffffffu, lk, 1);
                lk += __shfl_xor_sync(0xffffffffu, lk, 2);
                lsum[k] = lk;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 36; ++i) o[i] = 0.f;
            const int ntl = (n + 63) >> 6;
            ntiles = ntl > s ? (ntl - s + 1) >> 1 : 0;
            auto mask = [&](float* sc, const int k) {
                const int kr = 64 * (s + 2 * k);
                const bool mk = !(kr + 64 <= n && c0 + kr + 63 <= seq);
                if (mk) {
#pragma unroll
                    for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
                        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int idx = kr + 8 * g8 + 2 * t + e;
                                if (!(idx < n && c0 + idx <= seq + 2 * w + kk)) sc[4 * g8 + 2 * kk + e] = -INFINITY;
                            }
                }
                return mk;
            };
            auto kd = [&](const int k) { return k_lo + (s + 2 * k) * 512; };
            auto vr = [&](const int k) { return sbase + S::OFF_V + (s + 2 * k) * 8192; };
            if constexpr (LOOP == 4) {
                // PIPE 2 with the uniform-register diet: slice, head and warp come from lane-0 shuffles so ptxas keeps
                // the descriptors, barrier ids and landing addresses in uniform registers; the loop runs on the tile
                // index with running addresses, and tiles k >= kmask are the masked ones.
                static_assert(S::TRICKLE, "LOOP 4 is the trickle-issue loop");
                const uint32_t su = __shfl_sync(~0u, s, 0), hu = __shfl_sync(~0u, h, 0), wu = __shfl_sync(~0u, w, 0);
                const uint32_t sb = __shfl_sync(~0u, sbase, 0), unt = __shfl_sync(~0u, ntiles, 0);
                const int kmask = __shfl_sync(~0u, max(0, ((min(n, seq - c0 + 1) >> 6) - (int)su + 1) >> 1), 0);
                const uint32_t uq = desc_lo(sb + S::OFF_Q + hu * 64), vtb = sb + S::OFF_VH + (2 * su + hu) * 2 * TCL8_VT;
                const uint32_t ul = ((vtb & 0x3FFFF) >> 4) | (8u << 16), wbar = 3 + 2 * su + hu, lbar = 7 + 2 * su + hu;
                uint32_t uk = desc_lo(sb + hu * 64) + su * 512;
                // Transpose of tile k by warp w (16-key group w): the c = 2 source chunk is the c = 0 one with byte
                // bit 5 flipped (the V rows are 1024-aligned and 4h + chunk has bit 1 clear).
                const int mi = lane >> 3, j = lane >> 2, key = 16 * wu + 8 * (mi & 1) + (lane & 7);
                uint32_t vsrc = sb + S::OFF_V + su * 8192 + key * 128 + (((4 * hu + (mi >> 1)) ^ (lane & 7)) << 4);
                const uint32_t doff = vtb + (((4 * (j >> 2) + wu) << 7) | (((2 * j) & 7) << 4) | (4 * t));
                auto vtr = [&](const uint32_t dst) {
#pragma unroll
                    for (int c = 0; c < 4; c += 2) {
                        uint32_t r0, r1, r2, r3;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(c ? vsrc ^ 32u : vsrc));
                        asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + c * 1024), "r"(prmt(r0, r1, 0x6420)) : "memory");
                        asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + c * 1024 + 16), "r"(prmt(r0, r1, 0x7531)) : "memory");
                        asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + c * 1024 + 1024), "r"(prmt(r2, r3, 0x6420)) : "memory");
                        asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + c * 1024 + 1040), "r"(prmt(r2, r3, 0x7531)) : "memory");
                    }
                };
                // Trickle issue: landing tile k issues tile k + LA, rows irow and irow + 32 of the slice (this head's
                // half of each row).
                int irow = 64 * (int)su + lr8 + 128 * LA;
                uint32_t idst = sb + irow * 128 + ((chunk ^ (lr8 & 7)) << 4), ipg = sb + S::OFF_PG + irow * 4;
                // The chunk's K and V row pointers, pinned so ptxas does not rebuild them from %tid in the loop.
                const uint8_t *kcc, *vcc;
                asm volatile("mov.b64 %0, %1;" : "=l"(kcc) : "l"(kc + chunk * 16));
                asm volatile("mov.b64 %0, %1;" : "=l"(vcc) : "l"(vc + chunk * 16));
                auto land_u = [&](const uint32_t kn) {
                    if (kn < NTU) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            if (irow + 32 * e < n_c) {
                                int pg0;
                                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg0) : "r"(ipg + 128 * e));
                                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(idst + 4096 * e), "l"(kcc + (int64_t)pg0 * 128));
                                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(idst + 4096 * e + S::OFF_V), "l"(vcc + (int64_t)pg0 * 128));
                            }
                        }
                    }
                    irow += 128;
                    idst += 16384;
                    ipg += 512;
                    asm volatile("cp.async.commit_group;\n" ::);
                    cp_wait<LA>();
                    fence_async();
                    named_sync(lbar, 128);
                };
                if (unt != 0) {
                    float s0[32], has[2] = {0.f, 0.f};
                    uint32_t p[8];
                    land_u(LA);
                    qk(s0, uq, uk);
                    vtr(doff);
                    wg_wait<0>();
#pragma unroll 1
                    for (uint32_t k = 0; k < unt; ++k) {
                        const bool m = (int)k >= kmask;
                        if (m) {
                            const int kr = 64 * ((int)su + 2 * (int)k);
#pragma unroll
                            for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
                                for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                                    for (int e = 0; e < 2; ++e) {
                                        const int idx = kr + 8 * g8 + 2 * t + e;
                                        if (!(idx < n && c0 + idx <= seq + 2 * (int)wu + kk)) s0[4 * g8 + 2 * kk + e] = -INFINITY;
                                    }
                        }
                        softmax_fp8(s0, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
                        fence_async();
                        named_sync(wbar, 128);
                        pv_fp8_lo(o, p, ul + (k & 1) * (TCL8_VT >> 4));
                        if (k + 1 < unt) {
                            land_u(k + 1 + LA);
                            uk += 1024;
                            vsrc += 16384;
                            qk(s0, uq, uk);
                            vtr(doff + ((k + 1) & 1) * TCL8_VT);
                        }
                        wg_wait<0>();
                    }
                }
            } else {
                tcl8_run<LOOP - 1>(ntiles, land, mask, kd, vr, q_lo, sbase + S::OFF_VH + wg * 2 * TCL8_VT, h, w, lane, 3 + wg,
                                   sl, o, nb);
            }
            lsum[0] = o[32];
            lsum[1] = o[34];
        }

        // Partials (m, l, o) in the merge's units: m = -nb is the row's reference in scaled log2 units.
        if constexpr (!PUSH) {
            // Each warpgroup stages its rows; the pair's two partials combine as 512 threads push float4s to the owners.
            __syncthreads();
            float* St = reinterpret_cast<float*>(smem + S::OFF_ST);
            float2* Sml = reinterpret_cast<float2*>(smem + S::OFF_ST + 2 * 128 * 68 * 4);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float lk = lsum[k];
                const int R = (2 * w + k) * 16 + h * 8 + g;
                float* row = St + (s * 128 + R) * 68 + 2 * t;
#pragma unroll
                for (int g8 = 0; g8 < 8; ++g8) *reinterpret_cast<float2*>(row + 8 * g8) = make_float2(o[4 * g8 + 2 * k], o[4 * g8 + 2 * k + 1]);
                if (t == 0) Sml[s * 128 + R] = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
            }
            fence_async();
            __syncthreads();
            asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
            if constexpr (S::OVL) {
                // Every rank is done reading its K rows before any rank pushes over them.
                asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int R = (tid >> 4) + 32 * it, qd = tid & 15;
                const float2 a0 = Sml[R], a1 = Sml[128 + R];
                const float M = fmaxf(a0.x, a1.x), f0 = exp2f(a0.x - M), f1 = exp2f(a1.x - M);
                const float4 o0 = *reinterpret_cast<const float4*>(St + R * 68 + 4 * qd);
                const float4 o1 = *reinterpret_cast<const float4*>(St + (128 + R) * 68 + 4 * qd);
                const int owner = R % C, rec = (R / C) * SRC + rank;
                const uint32_t rbar = mapa(bar, owner);
                push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * qd) * 4, owner),
                      make_float4(o0.x * f0 + o1.x * f1, o0.y * f0 + o1.y * f1, o0.z * f0 + o1.z * f1, o0.w * f0 + o1.w * f1), rbar);
                if (qd == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), M, a0.y * f0 + a1.y * f1, rbar);
            }
        } else if constexpr (PUSH == 3) {
            // Each slice keeps one token parity and stages only the other's FP32
            // accumulators. Its own completed V-transpose pair is exactly 9 KiB,
            // disjoint from every other warpgroup's live tensor operands.
            static_assert(2*TCL8_VT == 9*128*8);
            float2* X = reinterpret_cast<float2*>(smem + S::OFF_VH + wg*2*TCL8_VT);
            const int u = tid & 127;
            named_sync(3 + wg, 128);
            if (s == 0) {
#pragma unroll
                for (int j=0;j<8;++j) X[128*j+u]=make_float2(o[4*j+2],o[4*j+3]);
                X[128*8+u]=make_float2(lsum[1]>0.f ? -nb[1] : -1e30f,lsum[1]);
            } else {
#pragma unroll
                for (int j=0;j<8;++j) X[128*j+u]=make_float2(o[4*j],o[4*j+1]);
                X[128*8+u]=make_float2(lsum[0]>0.f ? -nb[0] : -1e30f,lsum[0]);
            }
            named_sync(12+h,256);
            // Each head's two warpgroups meet on a counted CTA barrier. No CTA
            // waits for another CTA, and no scratch overlaps a live WG buffer.
            const float2* Y = reinterpret_cast<const float2*>(smem+S::OFF_VH+(wg^2)*2*TCL8_VT);
            float2 peer[9];
#pragma unroll
            for(int j=0;j<9;++j) peer[j]=Y[128*j+u];
            auto publish = [&](auto owned) {
                constexpr int K = decltype(owned)::value;
                const float own_m=lsum[K]>0.f ? -nb[K] : -1e30f;
                const float m0=K==0 ? own_m : peer[8].x;
                const float m1=K==0 ? peer[8].x : own_m;
                const float l0=K==0 ? lsum[K] : peer[8].y;
                const float l1=K==0 ? peer[8].y : lsum[K];
                const float M=fmaxf(m0,m1);
                float f0=exp2f(m0-M),f1=exp2f(m1-M);
                const float lc=l0*f0+l1*f1;
                const float inv=lc>0.f ? 1.f/lc : 0.f;
                f0*=inv;f1*=inv;
                uint32_t packed[8];
#pragma unroll
                for(int j=0;j<8;++j) {
                    const float x0=K==0 ? o[4*j+2*K] : peer[j].x;
                    const float y0=K==0 ? o[4*j+2*K+1] : peer[j].y;
                    const float x1=K==0 ? peer[j].x : o[4*j+2*K];
                    const float y1=K==0 ? peer[j].y : o[4*j+2*K+1];
                    packed[j]=pack_f16x2(x0*f0+x1*f1,y0*f0+y1*f1);
                }
                const int R=(2*w+K)*16+h*8+g;
                const int64_t global_row=((int64_t)b*G+gi)*ROWS+R;
#pragma unroll
                for(int base=0;base<8;base+=4) {
                    if(G!=128) {
#pragma unroll
                        for(int j=0;j<4;j+=2) {
                            const uint32_t v=(t&1)?packed[base+j]:packed[base+j+1];
                            const uint32_t other=__shfl_xor_sync(0xffffffffu,v,1);
                            if(t&1)packed[base+j]=other;else packed[base+j+1]=other;
                        }
#pragma unroll
                        for(int j=0;j<2;++j) {
                            const uint32_t v=(t&2)?packed[base+j]:packed[base+j+2];
                            const uint32_t other=__shfl_xor_sync(0xffffffffu,v,2);
                            if(t&2)packed[base+j]=other;else packed[base+j+2]=other;
                        }
                    }
                    uint8_t* dst=reinterpret_cast<uint8_t*>(po)+global_row*256+16*(base+t);
                    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst),
                        "r"(packed[base]),"r"(packed[base+1]),"r"(packed[base+2]),"r"(packed[base+3]):"memory");
                }
                if(t==0)pml[global_row]=make_float2(M,lc);
            };
            if(s==0)publish(std::integral_constant<int,0>{});
            else publish(std::integral_constant<int,1>{});
        } else {
            // The pair's slice-1 warpgroups hand o, m and l to the slice-0 thread holding the same rows and columns,
            // which combines them and stages o / l as f16 and (m, l) by owner rank (R % C) and slot (R / C) in the V
            // tiles; each owner then gets one bulk copy of its o rows and one of its (m, l) pairs. The receive
            // buffers sit over the K rows, so this rank arrives on the cluster barrier as soon as its loops are done
            // and every rank waits on it before pushing.
            __syncthreads();
            if constexpr (!S::M63_DIRECT_GLOBAL)
                asm volatile("barrier.cluster.wait.aligned;\nbarrier.cluster.arrive.release.aligned;\n" ::: "memory");
            float4* X = reinterpret_cast<float4*>(smem + S::OFF_X) + (tid & 255);
            if (s == 1) {
#pragma unroll
                for (int j = 0; j < 8; ++j) X[256 * j] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
                X[256 * 8] = make_float4(lsum[0] > 0.f ? -nb[0] : -1e30f, lsum[0], lsum[1] > 0.f ? -nb[1] : -1e30f, lsum[1]);
            }
            __syncthreads();
            if constexpr (C == 2 && NMAX == 640 && LOOP == 4 && PUSH == 1) {
                // Our direct global publication reuses the normalized pack from candidates.md:1672.
                // Preserve the X handoff and pair normalization, then write each CTA's normalized FP16
                // rows directly in 16-byte vectors. C2 launch placement and resource allocation stay fixed.
                uint32_t packed[2][8];
                float row_max[2], row_sum[2];
                if (s == 0) {
                    const float4 ml1 = X[256 * 8];
                    const float m1[2] = {ml1.x, ml1.z}, l1[2] = {ml1.y, ml1.w};
                    float f0[2], f1[2];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const float m0 = lsum[k] > 0.f ? -nb[k] : -1e30f;
                        const float M = fmaxf(m0, m1[k]);
                        f0[k] = exp2f(m0 - M);
                        f1[k] = exp2f(m1[k] - M);
                        const float lc = lsum[k] * f0[k] + l1[k] * f1[k];
                        const float inv = lc > 0.f ? 1.f / lc : 0.f;
                        f0[k] *= inv;
                        f1[k] *= inv;
                        row_max[k] = M;
                        row_sum[k] = lc;
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 x = X[256 * j];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const float a = k ? x.z : x.x, b1 = k ? x.w : x.y;
                            packed[k][j] = pack_f16x2(o[4 * j + 2 * k] * f0[k] + a * f1[k],
                                                     o[4 * j + 2 * k + 1] * f0[k] + b1 * f1[k]);
                        }
                    }
                }
                if (s == 0) {
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int R = (2 * w + k) * 16 + h * 8 + g;
                        const int64_t global_row = ((int64_t)b * G + gi) * ROWS + R;
#pragma unroll
                        for (int base = 0; base < 8; base += 4) {
                            // Our native packed-word layout removes the quad transpose only
                            // when the fixed-128 merge can restore pair order at output.
                            if (G != 128) {
                                // Transpose the quad's four packed words from each of four dimension blocks.
#pragma unroll
                                for (int j = 0; j < 4; j += 2) {
                                    const uint32_t v = (t & 1) ? packed[k][base + j] : packed[k][base + j + 1];
                                    const uint32_t other = __shfl_xor_sync(0xffffffffu, v, 1);
                                    if (t & 1) packed[k][base + j] = other;
                                    else packed[k][base + j + 1] = other;
                                }
#pragma unroll
                                for (int j = 0; j < 2; ++j) {
                                    const uint32_t v = (t & 2) ? packed[k][base + j] : packed[k][base + j + 2];
                                    const uint32_t other = __shfl_xor_sync(0xffffffffu, v, 2);
                                    if (t & 2) packed[k][base + j] = other;
                                    else packed[k][base + j + 2] = other;
                                }
                            }
                            uint8_t* dst = reinterpret_cast<uint8_t*>(po) + global_row * 256 + 16 * (base + t);
                            asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
                                :: "l"(dst), "r"(packed[k][base]), "r"(packed[k][base + 1]),
                                   "r"(packed[k][base + 2]), "r"(packed[k][base + 3]) : "memory");
                        }
                        if (t == 0) pml[global_row] = make_float2(row_max[k], row_sum[k]);
                    }
                }
            } else {
            // Conflict-free C2 staging: lee101/openkernels docs/ideas.md; independently derived XOR layout.
            if (s == 0) {
                const float4 ml1 = X[256 * 8];
                const float m1[2] = {ml1.x, ml1.z}, l1[2] = {ml1.y, ml1.w};
                float f0[2], f1[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float m0 = lsum[k] > 0.f ? -nb[k] : -1e30f;
                    const float M = fmaxf(m0, m1[k]);
                    f0[k] = exp2f(m0 - M);
                    f1[k] = exp2f(m1[k] - M);
                    const float lc = lsum[k] * f0[k] + l1[k] * f1[k];
                    const float inv = lc > 0.f ? 1.f / lc : 0.f;
                    f0[k] *= inv;
                    f1[k] *= inv;
                    const int R = (2 * w + k) * 16 + h * 8 + g;
                    if (t == 0) reinterpret_cast<float2*>(smem + S::OFF_VH + ROWS * 128)[(R % C) * RPR + R / C] = make_float2(M, lc);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 x = X[256 * j];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int R = (2 * w + k) * 16 + h * 8 + g;
                        const float a = k ? x.z : x.x, b1 = k ? x.w : x.y;
                        *reinterpret_cast<uint32_t*>(smem + S::OFF_VH + ((R % C) * RPR + R / C) * 128 + (((8 * j + 2 * t) * 2) ^ (C == 2 ? ((R & 7) << 4) : 0))) =
                            pack_f16x2(o[4 * j + 2 * k] * f0[k] + a * f1[k], o[4 * j + 2 * k + 1] * f0[k] + b1 * f1[k]);
                    }
                }
            }
            fence_async();
            __syncthreads();
            asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
            if (lane == 0 && warp < C) {
                const uint32_t rbar = mapa(bar, warp);
                asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                             ::"r"(mapa(sbase + S::OFF_RO + rank * RPR * 128, warp)), "r"(sbase + S::OFF_VH + warp * RPR * 128),
                             "n"(RPR * 128), "r"(rbar) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                             ::"r"(mapa(sbase + S::OFF_BML + rank * RPR * 8, warp)), "r"(sbase + S::OFF_VH + ROWS * 128 + warp * RPR * 8),
                             "n"(RPR * 8), "r"(rbar) : "memory");
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            }
        }
        if constexpr (S::M63_DIRECT_GLOBAL) {
            // M63_GLOBAL_PARTIALS
            return;
        }
    }

    // Wait for every record addressed to this rank, then write the cluster's unnormalized partial: o and (m, l)
    // against the cluster's row max. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
    const int64_t pbase = ((int64_t)b * (G / C) + cl) * ROWS;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + NTH / 16 * it;
        if (slot >= RPR) continue;
        const int R = rank + C * slot;
        float2 ml[SRC];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < SRC; c++) {
            if constexpr (L == 8 && PUSH) ml[c] = reinterpret_cast<const float2*>(smem + S::OFF_BML)[c * RPR + slot];
            else ml[c] = Rml[slot * SRC + c];
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < SRC; c++) {
            const float w = exp2f(ml[c].x - M);
            ls += w * ml[c].y;
            if constexpr (L == 8 && PUSH) {
                // Records [source][slot]: o / l as 64 f16, then (m, l).
                const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + (c * RPR + slot) * 128 + ((8 * qd) ^ (C == 2 ? ((R & 7) << 4) : 0)));
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                const float wl = w * ml[c].y;
                acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
            } else {
                const float4 v = *reinterpret_cast<const float4*>(Ro + (slot * SRC + c) * 64 + 4 * qd);
                acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
            }
        }
        if constexpr (S::H16) {
            // o / l as 64 f16 in the first 128 bytes of the row's 256-byte slot.
            const float r = ls > 0.f ? 1.f / ls : 0.f;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(po) + (pbase + R) * 256 + 8 * qd) =
                make_uint2(pack_f16x2(acc.x * r, acc.y * r), pack_f16x2(acc.z * r, acc.w * r));
        } else {
            *reinterpret_cast<float4*>(po + (pbase + R) * 64 + 4 * qd) = acc;
        }
        if (qd == 0) pml[pbase + R] = make_float2(M, ls);
    }
    if constexpr (L == 8 && PUSH) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA, int FIXED_G = 0>
cudaLaunchConfig_t full_config(int grid, cudaLaunchAttribute* attr) {
    using S = FShape<L, C, NMAX, LOOP, PUSH, LA>;
    auto kern = full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA, FIXED_G>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(S::NTH, 1, 1);
    cfg.dynamicSmemBytes = S::SMEM;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    add_cpol(cfg, attr);
    return cfg;
}

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA, int FIXED_G>
void launch_full_impl(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
                 const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
                 int batch, int G, int P, cudaStream_t stream) {
    cudaLaunchAttribute attr[3];
    cudaLaunchConfig_t cfg = full_config<L, C, NMAX, LOOP, PUSH, LA, FIXED_G>(batch * G, attr);
    cfg.stream = stream;
    if (g_pdl) {
        attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs += 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA, FIXED_G>, (const __nv_bfloat16*)qkv, seq_lens,
                                         page_table, pts, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, po,
                                         (float2*)pml, qk_scale, G, P);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("full_cluster launch failed: ") + cudaGetErrorString(err));
    }
}

// Shape-guarded indexing specialization; runtime seq_lens still masks every key.
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
void launch_full(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
                 const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
                 int batch, int G, int P, cudaStream_t stream) {
#define O16_FULL(FG) launch_full_impl<L,C,NMAX,LOOP,PUSH,LA,FG>(qkv,seq_lens,page_table,pts,kc,vc,cache_loc,ksp,vsp,po,pml,qk_scale,batch,G,P,stream)
    if constexpr (L == 1 && C == 2 && NMAX == 608 && LA == 6) {
        if (batch == 1 && G == 132) { O16_FULL(132); return; }
    }
    if constexpr (L == 8 && C == 2 && NMAX == 640 && PUSH == 3) {
        if (batch == 1 && G == 128) { O16_FULL(128); return; }
    }
    O16_FULL(0);
#undef O16_FULL
}

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
int occupancy_full() {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = full_config<L, C, NMAX, LOOP, PUSH, LA>(C * 64, attr);
    int num = 0;
    cudaOccupancyMaxActiveClusters(&num, full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA>, &cfg);
    return num;
}

// Final merge of NCL f16 cluster partials o / l per output row (token * 16 + head): NG groups of 16 threads each fold
// every NG-th partial against their own max with four d values per thread, then 16 threads combine the groups and
// apply the gated rmsnorm.
template <int NG, int PER>
__global__ void __launch_bounds__(NG * 16) full_merge_kernel(const uint8_t* __restrict__ po, const float2* __restrict__ pml,
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, float eps,
    int L, int ncl) {
    __shared__ float So[NG][64];
    __shared__ float2 Sml[NG];
    const int tok = blockIdx.x >> 4, head = blockIdx.x & 15, b = tok / L, j = tok - b * L;
    const int tid = threadIdx.x, q = tid & 15, pg = tid >> 4;
    const uint2 graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)tok * 2304 + 1280 + head * 64) + q);
    const float vs = __ldg(vsp);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // Missing partials carry m = -1e30 and l = 0, so an empty group stays finite.
    float M = -1e30f, ls = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c0 = 0; c0 < ncl; c0 += NG * PER) {
        float2 ml[PER];
        uint2 o[PER];
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int c = c0 + pg + NG * i;
            const int64_t r = ((int64_t)(b * ncl + c) * L + j) * 16 + head;
            ml[i] = c < ncl ? pml[r] : make_float2(-1e30f, 0.f);
            o[i] = c < ncl ? *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q) : make_uint2(0u, 0u);
        }
        float Mn = M;
#pragma unroll
        for (int i = 0; i < PER; i++) Mn = fmaxf(Mn, ml[i].x);
        const float sc = exp2f(M - Mn);
        M = Mn;
        ls *= sc;
        a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const float w = exp2f(ml[i].x - M) * ml[i].y;
            ls += w;
            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&o[i].x));
            const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&o[i].y));
            a.x += w * x.x; a.y += w * x.y; a.z += w * y.x; a.w += w * y.y;
        }
    }
    *reinterpret_cast<float4*>(&So[pg][4 * q]) = a;
    if (q == 0) Sml[pg] = make_float2(M, ls);
    __syncthreads();
    if (tid >= 16) return;
    float Mx = -1e30f;
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) Mx = fmaxf(Mx, Sml[g2].x);
    float lt = 0.f;
    float4 at = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) {
        const float w = exp2f(Sml[g2].x - Mx);
        lt += w * Sml[g2].y;
        const float4 v = *reinterpret_cast<const float4*>(&So[g2][4 * q]);
        at.x += w * v.x; at.y += w * v.y; at.z += w * v.z; at.w += w * v.w;
    }
    const float f = vs / lt;
    at.x *= f; at.y *= f; at.z *= f; at.w *= f;
    float ss = at.x * at.x + at.y * at.y + at.z * at.z + at.w * at.w;
#pragma unroll
    for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffu, ss, k);
    const float rn = rsqrtf(ss * (1.0f / 64.0f) + eps);
    const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    auto sg = [](float x) { return 1.f / (1.f + __expf(-x)); };
    __nv_bfloat162 y01 = __floats2bfloat162_rn(at.x * rn * sg(g01.x), at.y * rn * sg(g01.y));
    __nv_bfloat162 y23 = __floats2bfloat162_rn(at.z * rn * sg(g23.x), at.w * rn * sg(g23.y));
    uint2 yo;
    yo.x = *reinterpret_cast<uint32_t*>(&y01);
    yo.y = *reinterpret_cast<uint32_t*>(&y23);
    *(reinterpret_cast<uint2*>(out + (int64_t)tok * 1024 + head * 64) + q) = yo;
}

// Upfront fixed-count partial loads: lee101/openkernels docs/ideas.md; this merge is independently implemented.
template <int NG, int PER>
__global__ void __launch_bounds__(NG * 16) full_merge_terminal128_kernel(const uint8_t* __restrict__ po, const float2* __restrict__ pml,
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, float eps,
    int runtime_L, int runtime_ncl) {
    constexpr int L=8,ncl=128;
    __shared__ float So[NG][64];
    __shared__ float2 Sml[NG];
    const int tok = blockIdx.x >> 4, head = blockIdx.x & 15, b = tok / L, j = tok - b * L;
    const int tid = threadIdx.x, q = tid & 15, pg = (tid >> 4) & 15;
    // Word u holds semantic pair p(u): swap the low two-bit groups, preserving
    // bit 4. All partial loads and FP32 folds keep this common permutation.
    const int u = tid & 31;
    const int output_pair = (u & 16) | ((u & 3) << 2) | ((u >> 2) & 3);
    const uint32_t graw = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)tok * 2304 + 1280 + head * 64) + output_pair);
    const float vs = __ldg(vsp);
    // Compute independent gate arithmetic while the attention grid completes.
    float2 gate_sig = make_float2(0.f, 0.f);
    if (tid < 32) {
        const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
        gate_sig.x = 1.f / (1.f + __expf(-gate.x));
        gate_sig.y = 1.f / (1.f + __expf(-gate.y));
    }
    asm volatile("" :: "f"(gate_sig.x), "f"(gate_sig.y) : "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // The dispatcher selects this kernel only for batch1/L8/ncl128. Each of the
    // sixteen explicitly bounded groups read eight valid partials, with no
    // runtime chunk loop, masked loads, or rescaling of zero accumulators.
    static_assert(NG == 16, "this static-128 merge requires sixteen source groups");
    float2 ml[8];
    uint2 o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = pg + 16 * i;
        const int64_t r = ((int64_t)(b * 128 + c) * 8 + j) * 16 + head;
        ml[i] = pml[r];
        o[i] = *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q);
    }
    // Fixed reference 0: m_i is a scaled score in log2 units bounded by about 72, so 2^m_i l_i and its sums over 128
    // records stay inside FP32. C is a signed zero that depends on every record word, so ptxas issues all sixteen
    // loads before the first exponential instead of reusing record registers between them.
    uint32_t z = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) z = (z | __float_as_uint(ml[i].x) | o[i].x) & 0x80000000u;
    const float C = __uint_as_float(z);
    float ls = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float weight = exp2f(ml[i].x - C) * ml[i].y;
        ls += weight;
        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&o[i].x));
        const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&o[i].y));
        a.x += weight * x.x; a.y += weight * x.y;
        a.z += weight * y.x; a.w += weight * y.y;
    }
    *reinterpret_cast<float4*>(&So[pg][4 * q]) = a;
    if (q == 0) Sml[pg] = make_float2(0.f, ls);
    __syncthreads();
    // Our full-warp terminal fold assigns two dimensions per lane; the
    // sixteen source groups fold directly here after one CTA barrier.
    if (tid >= 32) return;
    float lt = 0.f;
    float2 at = make_float2(0.f, 0.f);
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) {
        lt += Sml[g2].y;
        const float2 v = *reinterpret_cast<const float2*>(&So[g2][2 * tid]);
        at.x += v.x; at.y += v.y;
    }
    const float f = vs / lt;
    at.x *= f; at.y *= f;
    float ss = at.x * at.x + at.y * at.y;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rn = rsqrtf(ss * (1.0f / 64.0f) + eps);
    const __nv_bfloat162 value = __floats2bfloat162_rn(at.x * rn * gate_sig.x, at.y * rn * gate_sig.y);
    *(reinterpret_cast<uint32_t*>(out + (int64_t)tok * 1024 + head * 64) + output_pair) =
        *reinterpret_cast<const uint32_t*>(&value);
}

template <int NG, int PER>
void launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, float eps, int L,
                  int ncl, int tokens, bool hog, cudaStream_t stream) {
    auto kern = L == 8 && ncl == 128 && tokens == 8 ? full_merge_terminal128_kernel<16, PER> : full_merge_kernel<NG, PER>;
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(tokens * 16, 1, 1);
    cfg.blockDim = dim3(L == 8 && ncl == 128 && tokens == 8 ? 256 : NG * 16, 1, 1);
    cfg.stream = stream;
    // Always a programmatic dependent of the cluster kernel, like the Triton merge's launch_pdl: it launches once
    // every cluster CTA has passed griddepcontrol.launch_dependents and waits for their writes in griddepcontrol.wait.
    cfg.attrs = attr;
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 1;

    // HOG: the merge blocks claim 120 KB of shared memory, so the early PDL launch cannot stack them on the SMs left
    // idle by the cluster grid; each takes an SM of its own as the cluster CTAs exit.
    if (hog) {
        static bool configured[2] = {false, false};
        const int which = L == 8 && ncl == 128 && tokens == 8;
        if (!configured[which]) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024);
            configured[which] = true;
        }
        cfg.dynamicSmemBytes = 120 * 1024;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)po, (const float2*)pml,
                                         (const __nv_bfloat16*)qkv, vsp, (__nv_bfloat16*)out, eps, L, ncl);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("full_merge launch failed: ") + cudaGetErrorString(err));
    }
}

// Fixed-count upfront partial loads: lee101/openkernels docs/ideas.md; independently specialized from our own merge.
template <int L, int NCL, int NTH>
__global__ void __launch_bounds__(NTH) m85_final_merge(const float* __restrict__ pof, const float2* __restrict__ pml,
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out) {
    constexpr int NG = NTH / 16, PER = (NCL + NG - 1) / NG, ncl = NCL;
    constexpr float eps = 1e-5f;
    const uint8_t* po = reinterpret_cast<const uint8_t*>(pof);
    __shared__ float So[NG][64];
    __shared__ float2 Sml[NG];
    const int tok = blockIdx.x >> 4, head = blockIdx.x & 15, b = tok / L, j = tok - b * L;
    const int tid = threadIdx.x, q = tid & 15, pg = tid >> 4;
    const uint2 graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)tok * 2304 + 1280 + head * 64) + q);
    const float vs = __ldg(vsp);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // Missing partials carry m = -1e30 and l = 0, so an empty group stays finite.
    float M = -1e30f, ls = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c0 = 0; c0 < ncl; c0 += NG * PER) {
        float2 ml[PER];
        uint2 o[PER];
        float4 fo[PER];
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int c = c0 + pg + NG * i;
            const int64_t r = ((int64_t)(b * ncl + c) * L + j) * 16 + head;
            ml[i] = c < ncl ? pml[r] : make_float2(-1e30f, 0.f);
            if constexpr (L == 8) o[i] = c < ncl ? *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q) : make_uint2(0u, 0u);
            else fo[i] = c < ncl ? *reinterpret_cast<const float4*>(po + r * 256 + 16 * q) : make_float4(0.f,0.f,0.f,0.f);
        }
        float Mn = M;
#pragma unroll
        for (int i = 0; i < PER; i++) Mn = fmaxf(Mn, ml[i].x);
        const float sc = exp2f(M - Mn);
        M = Mn;
        ls *= sc;
        a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const float w = exp2f(ml[i].x - M);
            ls += w * ml[i].y;
            if constexpr (L == 8) {
                const float wl = w * ml[i].y;
                const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&o[i].x));
                const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&o[i].y));
                a.x += wl * x.x; a.y += wl * x.y; a.z += wl * y.x; a.w += wl * y.y;
            } else {
                a.x += w * fo[i].x; a.y += w * fo[i].y; a.z += w * fo[i].z; a.w += w * fo[i].w;
            }
        }
    }
    *reinterpret_cast<float4*>(&So[pg][4 * q]) = a;
    if (q == 0) Sml[pg] = make_float2(M, ls);
    __syncthreads();
    if (tid >= 16) return;
    float Mx = -1e30f;
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) Mx = fmaxf(Mx, Sml[g2].x);
    float lt = 0.f;
    float4 at = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) {
        const float w = exp2f(Sml[g2].x - Mx);
        lt += w * Sml[g2].y;
        const float4 v = *reinterpret_cast<const float4*>(&So[g2][4 * q]);
        at.x += w * v.x; at.y += w * v.y; at.z += w * v.z; at.w += w * v.w;
    }
    const float f = vs / lt;
    at.x *= f; at.y *= f; at.z *= f; at.w *= f;
    float ss = at.x * at.x + at.y * at.y + at.z * at.z + at.w * at.w;
#pragma unroll
    for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffu, ss, k);
    const float rn = rsqrtf(ss * (1.0f / 64.0f) + eps);
    const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    auto sg = [](float x) { return 1.f / (1.f + __expf(-x)); };
    __nv_bfloat162 y01 = __floats2bfloat162_rn(at.x * rn * sg(g01.x), at.y * rn * sg(g01.y));
    __nv_bfloat162 y23 = __floats2bfloat162_rn(at.z * rn * sg(g23.x), at.w * rn * sg(g23.y));
    uint2 yo;
    yo.x = *reinterpret_cast<uint32_t*>(&y01);
    yo.y = *reinterpret_cast<uint32_t*>(&y23);
    *(reinterpret_cast<uint2*>(out + (int64_t)tok * 1024 + head * 64) + q) = yo;
}

// Sixteen 16-thread groups each fold four or five partials whose loads are all issued before any arithmetic, then one
// barrier and a 32-lane terminal fold.
template <>
__global__ __launch_bounds__(256) void m85_final_merge<1,66,32>(const float* __restrict__ po,
    const float2* __restrict__ pml, const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out) {
    const int tid=threadIdx.x, q=tid&15, pg=tid>>4, R=blockIdx.x;
    __shared__ float values[16][64];
    __shared__ float2 meta[16];
    const int d=tid&31;
    const uint32_t raw=__ldg(reinterpret_cast<const uint32_t*>(qkv+1280+R*64)+d);
    const float vs=__ldg(vsp);
    float2 gates=make_float2(0.f,0.f);
    if(tid<32) {
        float2 g=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
        gates.x=1.f/(1.f+exp2f(-g.x*1.4426950408889634f));
        gates.y=1.f/(1.f+exp2f(-g.y*1.4426950408889634f));
    }
    asm volatile(""::"f"(gates.x),"f"(gates.y):"memory");
    asm volatile("griddepcontrol.wait;":::"memory");
    asm volatile("griddepcontrol.launch_dependents;":::"memory");
    float2 ml[5]; float4 v[5];
#pragma unroll
    for(int i=0;i<5;++i) {
        const int c=pg+16*i;
        ml[i]=c<66?pml[c*16+R]:make_float2(-1e30f,0.f);
        v[i]=c<66?*reinterpret_cast<const float4*>(po+(c*16+R)*64+4*q):make_float4(0.f,0.f,0.f,0.f);
    }
    float m=-1e30f;
#pragma unroll
    for(int i=0;i<5;++i)m=fmaxf(m,ml[i].x);
    float l=0.f;float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
    for(int i=0;i<5;++i) {
        const float w=exp2f(ml[i].x-m);
        l+=w*ml[i].y;
        a.x+=w*v[i].x;a.y+=w*v[i].y;a.z+=w*v[i].z;a.w+=w*v[i].w;
    }
    *reinterpret_cast<float4*>(&values[pg][4*q])=a;
    if(q==0)meta[pg]=make_float2(m,l);
    __syncthreads();
    if(tid>=32)return;
    float M=-1e30f;
#pragma unroll
    for(int g=0;g<16;++g)M=fmaxf(M,meta[g].x);
    float den=0.f;float2 b=make_float2(0.f,0.f);
#pragma unroll
    for(int g=0;g<16;++g) {
        const float w=exp2f(meta[g].x-M);
        const float2 x=*reinterpret_cast<const float2*>(&values[g][2*tid]);
        den+=w*meta[g].y;b.x+=w*x.x;b.y+=w*x.y;
    }
    float ss=b.x*b.x+b.y*b.y;
#pragma unroll
    for(int k=1;k<32;k<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,k);
    const float inv_scale=den/vs;
    const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f*(inv_scale*inv_scale));
    const __nv_bfloat162 y=__floats2bfloat162_rn(b.x*rn*gates.x,b.y*rn*gates.y);
    *reinterpret_cast<uint32_t*>(out+R*64+2*tid)=*reinterpret_cast<const uint32_t*>(&y);
}

template <int L, int NCL, int NTH>
void m85_launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, cudaStream_t stream) {
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(L * 16, 1, 1);
    cfg.blockDim = dim3(L == 1 && NCL == 66 ? 256 : NTH, 1, 1);
    cfg.stream = stream;
    cfg.attrs = attr;
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 1;
    if constexpr (true) {
        static bool configured = false;
        if (!configured) {
            cudaFuncSetAttribute(m85_final_merge<L, NCL, NTH>, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024);
            configured = true;
        }
        cfg.dynamicSmemBytes = 120 * 1024;
    }
    const cudaError_t err = cudaLaunchKernelEx(&cfg, m85_final_merge<L, NCL, NTH>, po,
        reinterpret_cast<const float2*>(pml), reinterpret_cast<const __nv_bfloat16*>(qkv), vsp,
        reinterpret_cast<__nv_bfloat16*>(out));
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("m66 merge launch failed: ") + cudaGetErrorString(err));
    }
}
template void m85_launch_merge<1,66,32>(const float*, const float*, const void*, const float*, void*, cudaStream_t);
template void m85_launch_merge<8,64,128>(const float*, const float*, const void*, const float*, void*, cudaStream_t);

#define MINST(NG, PER) template void launch_merge<NG, PER>(const float*, const float*, const void*, const float*, void*, \
    float, int, int, int, bool, cudaStream_t);
MINST(8, 9)

#define FINST(L, C, N, LP, PU, LA) template void launch_full<L, C, N, LP, PU, LA>(const void*, const int*, const int*, int, \
    void*, void*, const int64_t*, const float*, const float*, float*, float*, float, int, int, int, cudaStream_t); \
    template int occupancy_full<L, C, N, LP, PU, LA>();
FINSTANCES

}  // namespace g101f
"""
# TCL8: the E4M3 PV block for 64-key wgmma tiles (one warpgroup per KV head and tile), pasted into FULLC_SRC after
# its descriptor, wgmma, qk and barrier helpers. Its V^T, softmax and PV are v17's tcv_attn ones; the transpose is
# split across the warpgroup's four warps and the tile driver can run QK and the transpose a tile ahead.
TCL8_SRC = r"""
// V^T tiles are 9 x 4 core matrices of 8 d-rows x 16 keys, keys in the e4m3 A-fragment order of P. Rows 64..71
// hold E4M3 1.0, written once, so PV as m64n72 accumulates O in columns 0..63 and the row sum of the e4m3 P it
// used in columns 64..71.
constexpr int TCL8_VT = 4608;


TC_VERIFY_TILE_BLOCK
// Warp w transposes 16-key group w of KV head h of the raw V rows at vs (64 keys x 128 B, 128B swizzle) into the
// V^T tile at vt: row d holds keys in the order the e4m3 A fragment of P expects (logical slot 4t + i of each 16-key
// group is physical key 2t + (i & 1) + 8 (i >> 1)). ldmatrix.trans on b16 pairs gives (key, key + 1) per d pair;
// prmt splits the pairs into d rows.
__device__ __forceinline__ void vt_e4m3_warp(uint32_t vs, uint32_t vt, int h, int w, int lane) {
  const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
  const int key = 16 * w + 8 * (mi & 1) + ri;
#pragma unroll
  for (int c = 0; c < 4; c += 2) {
    const int chunk = c + (mi >> 1);
    const uint32_t src = vs + key * 128 + (((4 * h + chunk) ^ (key & 7)) << 4);
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src));
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const uint32_t a = cc ? r2 : r0, b = cc ? r3 : r1;
      const int d = 16 * (c + cc) + 2 * j;
      const uint32_t dst = vt + (((d >> 3) * 4 + w) << 7) + ((d & 7) << 4) + 4 * t;
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst), "r"(prmt(a, b, 0x6420)) : "memory");
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + 16), "r"(prmt(a, b, 0x7531)) : "memory");
    }
  }
}

// One warpgroup (warp w, KV head h) over nt 64-key tiles: tile k's K at descriptor low word kd(k), its raw V rows
// (64 keys x 128 B, 128B swizzle) at shared address vr(k), V^T double-buffered at vt and vt + TCL8_VT; wbar is the
// warpgroup's named barrier. land(k)
// waits for tile k's rows and syncs everyone who loaded them (it must order the transpose of tile k after every
// warp's PV of tile k - 2); mask(s, k) masks tile k's scores in place and returns whether it masked. O (36 floats,
// l = o[32 + 2k]) and nb carry across calls.
// PIPE 0: every step in order. PIPE 1: QK(k + 1) and the V(k + 1) transpose are issued before softmax(k), with two
// S buffers (the loop is unrolled by exactly 2 so they stay statically indexed), and waited on with PV(k). PIPE 2:
// QK(k + 1) and the transpose are issued right after PV(k) and both are waited on together.
template <int PIPE, class Land, class Mask, class KD, class VR>
__device__ __forceinline__ void tcl8_run(const int nt, Land land, Mask mask, KD kd, VR vr, const uint32_t q_lo,
                                         const uint32_t vt, const int h, const int w, const int lane, const int wbar,
                                         const float sl, float* o, float* nb) {
  float has[2] = {0.f, 0.f};
  uint32_t p[8];
  if (nt == 0) return;
  if constexpr (PIPE == 0) {
    float s0[32];
#pragma unroll 1
    for (int k = 0; k < nt; ++k) {
      land(k);
      qk(s0, q_lo, kd(k));
      vt_e4m3_warp(vr(k), vt, h, w, lane);
      fence_async();
      named_sync(wbar, 128);
      wg_wait<0>();
      const bool m = mask(s0, k);
      softmax_fp8(s0, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
      pv_fp8(o, p, vt);
      wg_wait<0>();
    }
  } else if constexpr (PIPE == 1) {
    float s0[32], s1[32];
    land(0);
    qk(s0, q_lo, kd(0));
    vt_e4m3_warp(vr(0), vt, h, w, lane);
    wg_wait<0>();
    // Waits stay unconditional: a wait on only one side of the next-tile branch makes ptxas serialize every wgmma.
    auto step = [&](const int k, float* sc, float* sn, const uint32_t vc, const uint32_t vn) {
      if (k + 1 < nt) {
        land(k + 1);
        qk(sn, q_lo, kd(k + 1));
        vt_e4m3_warp(vr(k + 1), vn, h, w, lane);
      }
      const bool m = mask(sc, k);
      softmax_fp8(sc, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
      fence_async();
      named_sync(wbar, 128);
      pv_fp8(o, p, vc);
      wg_wait<0>();
    };
#pragma unroll 1
    for (int k = 0; k < nt; k += 2) {
      step(k, s0, s1, vt, vt + TCL8_VT);
      if (k + 1 < nt) step(k + 1, s1, s0, vt + TCL8_VT, vt);
    }
  } else {
    float s0[32];
    land(0);
    qk(s0, q_lo, kd(0));
    vt_e4m3_warp(vr(0), vt, h, w, lane);
    wg_wait<0>();
#pragma unroll 1
    for (int k = 0; k < nt; ++k) {
      const bool m = mask(s0, k);
      softmax_fp8(s0, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
      fence_async();
      named_sync(wbar, 128);
      pv_fp8(o, p, vt + (k & 1) * TCL8_VT);
      if (k + 1 < nt) {
        land(k + 1);
        qk(s0, q_lo, kd(k + 1));
        vt_e4m3_warp(vr(k + 1), vt + ((k + 1) & 1) * TCL8_VT, h, w, lane);
      }
      wg_wait<0>();
    }
  }
}
""".replace("TC_VERIFY_TILE_BLOCK", TC_VERIFY_TILE)

# (q_len, C, NMAX) of the full-layer kernel; NMAX is chosen so G fits the measured cluster residency. L 8 adds
# (LOOP, PUSH): LOOP 0 the f16 tile loop, 1 + PIPE the TCL8 block, 4 PIPE 2 with the uniform-register diet; PUSH 0 per-thread st.async of f32 partials,
# 1 owner-staged f16 records by bulk copy. L 1: C 2 at NMAX 608 runs one CTA per SM, 66 clusters of 2 on all 132 SMs
# (the cap), 607 keys each, 1.05x over C 16 at NMAX 384 (224 CTAs two per SM on 112 SMs) paired in one extension;
# C 8 at 672 (120 SMs) gave 1.04x, and the cluster scheduling policy preference moved no cap by more than one cluster.
FULL_CFG = {1: (2, 608, 0, 0, 0), 8: (8, 704, 4, 1, 1)}
# Batch-1 decode full: LOOP 2 runs the L 1 step on E4M3 m16n8k32 MMAs (LOOP 0 is the f16 step).
FULL_D1_LOOP = 2
# Cluster scheduling policy preference per full q_len (0 default, 1 spread, 2 load balancing); FULL_V1_POL for batch-1 verify.
FULL_POL = {1: 0, 8: 0}
FULL_V1_POL = 0
# Batch-1 verify: (C, NMAX, LOOP, PUSH, LA, G minimum, merge warps). C 2 clusters place 64 at one CTA per SM, so
# G 128 leaves each CTA at most 625 cached keys, 10 tiles, 5 per warpgroup slice.
FULL_V1 = (2, 640, 4, 3, 1, 128, 208)
# Final merge per q_len: Triton num_warps, or 100 * (1 + hog) + NG for the f16 CUDA merge of NG 16-thread groups.
FULL_MERGE = {1: 1, 8: 208}
# LA of the verify instances built (FShape): 0 all tiles up front, 1..5 trickle, 101..105 burst after the prologue.
FULL_LA = [1]

FULLC_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace g101f {
template <int L, int NCL, int NTH>
void m85_launch_merge(const float*, const float*, const void*, const float*, void*, cudaStream_t);
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
void launch_full(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
                 const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
                 int batch, int G, int P, cudaStream_t stream);
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
int occupancy_full();
template <int NG, int PER>
void launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, float eps, int L,
                  int ncl, int tokens, bool hog, cudaStream_t stream);
}

void full_cluster(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache,
                  torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor po, torch::Tensor pml, double qk_scale, int64_t q_len, int64_t cluster, int64_t nmax,
                  int64_t loop, int64_t push, int64_t la, int64_t G, int64_t P) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int batch = seq_lens.size(0);
#define FCALL(L, C, N, LP, PU, LA) if (q_len == L && cluster == C && nmax == N && loop == LP && push == PU && la == LA) { \
        g101f::launch_full<L, C, N, LP, PU, LA>(qkv.data_ptr(), \
        seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0), k_cache.data_ptr(), \
        v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), \
        po.data_ptr<float>(), pml.data_ptr<float>(), (float)qk_scale, batch, (int)G, (int)P, stream); return; }
    FCALLS
    throw std::runtime_error("no full_cluster instance");
}

void full_merge(torch::Tensor po, torch::Tensor pml, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out,
                double eps, int64_t q_len, int64_t ncl, int64_t ng2) {
    const int64_t ng = ng2 % 100;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int tokens = out.size(0) * out.size(1);
    if (ng2 == 400) {
        if (q_len == 1 && ncl == 66) g101f::m85_launch_merge<1,66,32>(po.data_ptr<float>(), pml.data_ptr<float>(), qkv.data_ptr(), v_scale.data_ptr<float>(), out.data_ptr(), stream);
        else if (q_len == 8 && ncl == 64) g101f::m85_launch_merge<8,64,128>(po.data_ptr<float>(), pml.data_ptr<float>(), qkv.data_ptr(), v_scale.data_ptr<float>(), out.data_ptr(), stream);
        else throw std::runtime_error("unexpected m66 merge shape");
        return;
    }
#define MCALL(NG, PER) if (ng == NG) { g101f::launch_merge<NG, PER>(po.data_ptr<float>(), \
        pml.data_ptr<float>(), qkv.data_ptr(), v_scale.data_ptr<float>(), out.data_ptr(), (float)eps, (int)q_len, \
        (int)ncl, tokens, ng2 >= 200, stream); return; }
    MCALL(8, 9)
    throw std::runtime_error("no full_merge instance");
}

int64_t full_occupancy(int64_t q_len, int64_t cluster, int64_t nmax, int64_t loop, int64_t push, int64_t la) {
#define OCALL(L, C, N, LP, PU, LA) if (q_len == L && cluster == C && nmax == N && loop == LP && push == PU && la == LA) \
        return g101f::occupancy_full<L, C, N, LP, PU, LA>();
    OCALLS
    throw std::runtime_error("no full_cluster instance");
}
"""

def _fullc_module():
    insts = [(1,) + FULL_CFG[1], (1, 2, 608, 0, 0, 6), (1, 2, 608, FULL_D1_LOOP, 0, 6)] + [(8, 8, 704, 4, 1, la) for la in FULL_LA] + [(8,) + FULL_V1[:5]]
    src = (FULLC_SRC.replace("TCL8_BLOCK", TCL8_SRC)
           .replace("FINSTANCES", " ".join(f"FINST{i}" for i in insts))
           .replace("{QREGS}", "{" + ", ".join(f"%{i}" for i in range(32)) + "}")
           .replace("QCONS", ", ".join(f'"+f"(d[{i}])' for i in range(32)))
           .replace("{OREGS}", "{" + ", ".join(f"%{i}" for i in range(36)) + "}")
           .replace("OCONS", ", ".join(f'"+f"(d[{i}])' for i in range(36))))
    cpp = (FULLC_CPP.replace("FCALLS", " ".join(f"FCALL{i}" for i in insts))
           .replace("OCALLS", " ".join(f"OCALL{i}" for i in insts)) + "\nvoid set_pdl(bool on);\nvoid set_cpol(int64_t p);\n")
    return _unit(
        name="o50f2_attention_fullc_v48",
        cpp_sources=[cpp],
        cuda_sources=[src],
        functions=["full_cluster", "full_merge", "full_occupancy", "set_pdl", "set_cpol"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    )


@triton.jit
def _full_merge(po, pml, qkv, v_scale_ptr, out, eps, L: tl.constexpr, NCL: tl.constexpr, NCP: tl.constexpr):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    b = tok // L
    j = tok % L
    d = tl.arange(0, 64)
    gate = tl.load(qkv + tok.to(tl.int64) * QKV_WIDTH + 1280 + head * 64 + d).to(tl.float32)
    v_scale = tl.load(v_scale_ptr)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    c = tl.arange(0, NCP)
    ok = c < NCL
    row = (b * NCL + c) * (L * 16) + j * 16 + head
    m = tl.load(pml + row * 2, mask=ok, other=float("-inf"))
    l = tl.load(pml + row * 2 + 1, mask=ok, other=0.0)
    o = tl.load(po + row.to(tl.int64)[:, None] * 64 + d[None, :], mask=ok[:, None], other=0.0)
    w = tl.exp2(m - tl.max(m, 0))
    a = tl.sum(w[:, None] * o, 0) * (v_scale / tl.sum(w * l, 0))
    y = a * tl.rsqrt(tl.sum(a * a, 0) / 64 + eps) * tl.sigmoid(gate)
    tl.store(out + tok.to(tl.int64) * 1024 + head * 64 + d, y.to(tl.bfloat16))


def _full_grid(pts, length, c, nmax):
    return c * triton.cdiv(triton.cdiv(pts, nmax - length), c)



def _full_base(data, cfg):
    batch, length = cfg["batch"], cfg["q_len"]
    c, nmax, lp, pu, la, gmin, mw = FULL_V1 if length == 8 and batch == 1 else FULL_CFG[length] + (0, FULL_MERGE[length])
    if batch == 1 and length == 1:
        la, lp = 6, FULL_D1_LOOP
    qkv, page_table = data["qkv"], data["page_table"]
    device = qkv.device
    grid = max(gmin, _full_grid(page_table.shape[1], length, c, nmax))
    direct_global = (batch == 1 and length == 8
                     and (c, nmax, lp) == (2, 640, 4) and pu in (1, 3))
    ncl = grid if direct_global else grid // c
    _FULLC.set_cpol(FULL_V1_POL if length == 8 and batch == 1 else FULL_POL[length])
    po = torch.empty((batch, ncl, length * 16, 64), dtype=torch.float32, device=device)
    pml = torch.empty((batch, ncl, length * 16, 2), dtype=torch.float32, device=device)
    _FULLC.full_cluster(qkv, data["seq_lens"], page_table, data["k_cache"], data["v_cache"], data["cache_loc"],
                        data["k_scale"], data["v_scale"], po, pml, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
                        length, c, nmax, lp, pu, la, grid, triton.cdiv(page_table.shape[1] - length, grid))
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=device)
    if batch == 1 and ncl == (66 if length == 1 else 64):
        mw = 400
    if mw > 100:
        _FULLC.full_merge(po, pml, qkv, data["v_scale"], out, RMS_EPS, length, ncl, mw)
    else:
        _full_merge[(batch * length, 16)](po, pml, qkv, data["v_scale"], out, RMS_EPS, L=length, NCL=ncl,
                                          NCP=triton.next_power_of_2(ncl), num_warps=mw, launch_pdl=True)
    return out


DKERNEL = r"""
template<int PW,int HINT,bool CLAMP=false>
__device__ __forceinline__ void o24_page_direct(int* pages,const int* pt,int tb,int end,int lane,int pw,uint64_t pol) {
#pragma unroll
 for(int jj=0;jj<16/PW;++jj) {
   const int raw_tk=tb+(lane>>3)+16*pw+4*jj;
   const int tk=CLAMP?min(raw_tk,end-1):raw_tk;
   pages[jj]=-1;
   if(CLAMP || tk<end) {
     if constexpr(HINT>=2) asm("ld.global.nc.L2::cache_hint.s32 %0,[%1],%2;":"=r"(pages[jj]):"l"(pt+tk),"l"(pol));
     else pages[jj]=__ldg(pt+tk);
   }
 }
}
template<int PW,int HINT,bool CLAMP=false>
__device__ __forceinline__ void o24_tile_direct(uint32_t st,const uint8_t* K,const uint8_t* V,const int* pages,int lane,int pw,uint32_t full,uint64_t pol) {
 const uint64_t kb=reinterpret_cast<uint64_t>(K)+(lane&7)*16;
 const uint64_t delta=reinterpret_cast<uint64_t>(V)-reinterpret_cast<uint64_t>(K);
 const int r0=(lane>>3)+16*pw;
 const uint32_t dst0=st+r0*128+(((lane&7)^(r0&7))<<4);
#pragma unroll
 for(int jj=0;jj<16/PW;++jj) {
   const bool ok=CLAMP || pages[jj]>=0;
   const uint32_t row=uint32_t(CLAMP?pages[jj]:max(pages[jj],0));
   uint64_t kp,vp;
   asm("mad.wide.u32 %0,%1,128,%2;":"=l"(kp):"r"(row),"l"(kb));
   asm("add.u64 %0,%1,%2;":"=l"(vp):"l"(kp),"l"(delta));
   const int r=r0+4*jj;
   const uint32_t dst=st+r*128+(((lane&7)^(r&7))<<4);
   if constexpr(HINT) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"::"r"(dst),"l"(kp),"r"(ok?16:0),"l"(pol):"memory");
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"::"r"(dst+8192),"l"(vp),"r"(ok?16:0),"l"(pol):"memory");
   } else {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(dst),"l"(kp),"r"(ok?16:0):"memory");
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(dst+8192),"l"(vp),"r"(ok?16:0):"memory");
   }
 }
 asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(full):"memory");
}

#include <type_traits>
template <int HINT = 0>
__device__ __forceinline__ void o24_write_partial(const float* o, const float* nb, float vscale, float* OP, float* LSE,
                                                     int64_t rowbase, int h, int warp, int lane, uint64_t pol = 0) {
  // Every qk read of this segment's Q tile is ordered before the next segment rewrites it.
  named_sync(1 + h, 128);
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int64_t row = rowbase + h * 8 + 2 * (lane & 3) + e;
    st_f32x2<HINT>(OP + row * 64 + warp * 16 + 2 * (lane >> 2), o[e] * vscale, o[2 + e] * vscale, pol);
    if (warp == 0 && lane < 4) st_f32<HINT>(LSE + row, -nb[e], pol);
  }
}

// P is the E4M3 satfinite byte of 2^x with x = s sl + nb, so every key is multiplied and the format's underflow is the
// only zero. A segment's first tile puts its row max at 2^O24_PLACE; the reference moves when a byte reaches 0x7E (448).
// The partial is the sum over the segment against that reference, with lse = -nb, so the merge's weights are exact and
// its per-head division is a scale that the gated RMS norm removes.
constexpr float O24_PLACE = 2.f;
template <bool MASK>
__device__ __forceinline__ uint32_t o24_e4_word(const float* s, const float* nb, float sl, int lim, int key) {
  float p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float x = fmaf(s[i], sl, nb[i & 1]);
    if (MASK && key + 8 * (i >> 1) > lim) x = -CUDART_INF_F;
    p[i] = exp2f(x);
  }
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p[0], p[1]), __NV_SATFINITE, __NV_E4M3) |
         ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p[2], p[3]), __NV_SATFINITE, __NV_E4M3) << 16);
}
__device__ __forceinline__ void o24_store_pt(uint32_t pt, uint32_t x, int warp, int lane) {
  const int g = lane >> 2;
  const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 4);
  uint32_t w;
  if (g & 1) asm("prmt.b32 %0, %1, %2, 0x7351;" : "=r"(w) : "r"(y), "r"(x));
  else asm("prmt.b32 %0, %1, %2, 0x6240;" : "=r"(w) : "r"(x), "r"(y));
  const int c = 2 * (lane & 3) + (g & 1), sb = 16 * warp + 4 * (g >> 1);
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(pt + c * 128 + (((sb >> 4) ^ c) << 4) + (sb & 15)), "r"(w) : "memory");
}

template <bool FIRST, bool MASK>
__device__ __forceinline__ bool o24_softmax(const float* s, float* nb, float* o, float sl, int lim, int tbase,
                                               uint32_t pt, uint32_t red, int h, int warp, int lane) {
  const int key = tbase + warp * 16 + (lane >> 2);
  uint32_t w = 0u;
  if constexpr (!FIRST) {
    w = o24_e4_word<MASK>(s, nb, sl, lim, key);
    o24_store_pt(pt, w, warp, lane);
    fence_async();
  }
  // P is never negative, so adding 2 flags 0x7E and 0x7F without a carry between bytes.
  const bool slow = bar_red_or(1 + h, FIRST || ((w + 0x02020202u) & ~0x7F7F7F7Fu) != 0u);
  if (slow) {
    float mx[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float x0 = fmaf(s[e], sl, nb[e]), x1 = fmaf(s[2 + e], sl, nb[e]);
      if (MASK && key > lim) x0 = -CUDART_INF_F;
      if (MASK && key + 8 > lim) x1 = -CUDART_INF_F;
      mx[e] = fmaxf(x0, x1);
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 4));
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 8));
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 16));
    }
    if (lane < 4) asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(red + (warp*8+2*lane)*4), "f"(mx[0]), "f"(mx[1]) : "memory");
    named_sync(1 + h, 128);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int c = 2 * (lane & 3) + e;
      float v0,v1,v2,v3;
      asm volatile("ld.shared.f32 %0,[%4]; ld.shared.f32 %1,[%4+32]; ld.shared.f32 %2,[%4+64]; ld.shared.f32 %3,[%4+96];" : "=f"(v0),"=f"(v1),"=f"(v2),"=f"(v3) : "r"(red+c*4) : "memory");
      const float m = fmaxf(fmaxf(v0,v1),fmaxf(v2,v3));
      const float d = FIRST || m > 8.75f ? m - O24_PLACE : 0.f;
      nb[e] -= d;
      if constexpr (!FIRST) {
        const float alpha = exp2f(-d);
        o[e] *= alpha; o[2 + e] *= alpha;
      }
    }
    o24_store_pt(pt, o24_e4_word<MASK>(s, nb, sl, lim, key), warp, lane);
    fence_async();
    named_sync(1 + h, 128);
  }
  return slow;
}


__device__ __forceinline__ void o24_qk(float* s,uint64_t kd,uint64_t qd) {
 wg_fence();wgmma_e4m3_n8(s,kd,qd,0);wgmma_e4m3_n8(s,kd+2,qd+2,1);wg_commit();
}
__device__ __forceinline__ void o24_pv(float* o,const uint32_t* a,uint64_t pd) {
 wg_fence();wgmma_e4m3_n8_rs(o,a,pd);wgmma_e4m3_n8_rs(o,a+4,pd+2);wg_commit();
}

// PDL launch flag, set once from the Python PDL constant.
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

constexpr int STAGE_BYTES = 16384;
constexpr int MAXSEG = 64;

// F8 drops the 32 KB f16 V buffer; at 2 CTAs/SM it pads to 233472 / 3 so that a third CTA cannot co-reside.
template <int STAGES, bool F8, int MINB>
constexpr int dsmem_bytes() {
  constexpr int n = STAGES * STAGE_BYTES + 1024 + (F8 ? 0 : 4 * 8192) + 4 * 1024 + 256 + 2 * STAGES * 8 +
                    6 * (MAXSEG + 1) * 4 + 1024;
  return MINB == 2 && n < 233472 / 3 ? 233472 / 3 : n;
}

template <int THREADS, int MINB>
constexpr int max_regs() { return (65536 / (MINB * THREADS) / 8 * 8) > 248 ? 248 : (65536 / (MINB * THREADS) / 8 * 8); }

__device__ __forceinline__ int warp_incl_scan(int x, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int y = __shfl_up_sync(0xffffffff, x, o);
    if (lane >= o) x += y;
  }
  return x;
}

#if STK_DFR
// Batch 16 page 1 runs attend, order, merge: the attend grid is the root and each order CTA i releases attend CTAs 2i and
// 2i + 1 through word i at the head boundary. The merge's griddepcontrol.wait still covers the attend through the order grid.
constexpr int DFR_POLLS = 256;
__device__ int dfr_word[512 * 16];
#endif
// Full-layer decode (L = 1) over the cached keys only (seq_lens), stream-K over the requests' concatenation: CTA g
// owns keys [g w, (g + 1) w), w = 64-aligned ceil(total / G), and writes partial row g + b ([16 heads] of o and lse
// in log2 units) for each request segment b it touches. Swap-AB m64n8 tiles as in tcsw_decode_attn; each consumer
// warpgroup builds its 8-row E4M3 Q tile (RMSNorm of the bf16 q heads; the 5.473 factor stays in qk_scale) from
// qkv per segment. The merge grid attends and stores the new key.
template <bool F8, int STAGES, int MINB, int PW, int DIAG, bool P1, int HINT, bool CLAMP=false>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((P1 ? 72 : max_regs<256 + 32 * PW, MINB>())) tcsw_sk_decode(
    const __nv_bfloat16* __restrict__ QKV, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
    const int* __restrict__ PT, const int* __restrict__ ORIGINAL_PT, const int* __restrict__ SEQ, const float* __restrict__ KS, const float* __restrict__ VS,
    float* __restrict__ OP, float* __restrict__ LSE, float qk_scale, float eps, int pt_stride, int batch, int page, int range_pad) {
  const int P = P1 ? 1 : page;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint8_t* ring = smem;
  uint8_t* qtile = smem + STAGES * STAGE_BYTES;
  uint8_t* vbuf = qtile + 1024;
  uint8_t* ptbuf = vbuf + (F8 ? 0 : 4 * 8192);
  float* redbuf = reinterpret_cast<float*>(ptbuf + 4 * 1024);
  uint64_t* full = reinterpret_cast<uint64_t*>(redbuf + 64);
  uint64_t* empty = full + STAGES;
  int* seg_b = reinterpret_cast<int*>(empty + STAGES);
  int* seg_lo = seg_b + MAXSEG + 1;
  int* seg_hi = seg_lo + MAXSEG + 1;
  int* seg_t0 = seg_hi + MAXSEG + 1;
  int* seg_row = seg_t0 + MAXSEG + 1;
  int* seg_n = seg_row + MAXSEG + 1;
#if STK_DFR
  if (P1 && batch == 16) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // The even CTA clears its order CTA's word before the order grid may launch.
    if (threadIdx.x == 0) {
      if (!(blockIdx.x & 1)) { dfr_word[(blockIdx.x >> 1) * 16] = 0; __threadfence(); }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
  }
#endif
  if (threadIdx.x >= 256 && batch <= 16) {
    // Blind L2 prefetch of a blockIdx slice of the page table before the segment scan, so the index loads of the
    // head tiles hit L2 instead of a cold DRAM read behind the seq_lens read. At batch 32 the 11 MB table and the
    // order node's own row prefetch contend in L2 and the prefetch loses.
    const int64_t n = (int64_t)batch * pt_stride, per = (n + gridDim.x - 1) / gridDim.x;
    const int64_t s0 = (int64_t)blockIdx.x * per, s1 = min(n, s0 + per);
    const uintptr_t a1 = reinterpret_cast<uintptr_t>(ORIGINAL_PT + s1);
    for (uintptr_t a = (reinterpret_cast<uintptr_t>(ORIGINAL_PT + s0) & ~uintptr_t(127)) + 128 * (threadIdx.x - 256); a < a1; a += 128 * 32 * PW)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
  }

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const int G = gridDim.x, g = blockIdx.x;
    int n0 = lane < batch ? SEQ[lane] : 0, n1 = lane + 32 < batch ? SEQ[lane + 32] : 0;
    const int p0 = n0 + (lane < batch ? range_pad : 0), p1 = n1 + (lane + 32 < batch ? range_pad : 0);
    int i0 = warp_incl_scan(p0, lane);
    const int t0 = __shfl_sync(0xffffffff, i0, 31);
    int i1 = warp_incl_scan(p1, lane) + t0;
    const int total = __shfl_sync(0xffffffff, i1, 31);
    const int w = max(((total + G - 1) / G + 63) / 64 * 64, 64);
    const int lo = g * w, hi = min(lo + w, total);
    int s0 = max(lo, i0 - p0) - (i0 - p0), e0 = min(hi, i0 - p0 + n0) - (i0 - p0);
    int s1 = max(lo, i1 - p1) - (i1 - p1), e1 = min(hi, i1 - p1 + n1) - (i1 - p1);
    const bool v0 = e0 > s0, v1 = e1 > s1;
    const unsigned m0 = __ballot_sync(0xffffffff, v0), m1 = __ballot_sync(0xffffffff, v1);
    const unsigned lt = (1u << lane) - 1;
    int k0 = __popc(m0 & lt), k1 = __popc(m0) + __popc(m1 & lt);
    int c0 = v0 ? (e0 - s0 + 63) >> 6 : 0, c1 = v1 ? (e1 - s1 + 63) >> 6 : 0;
    int x0 = warp_incl_scan(c0, lane);
    const int tt0 = __shfl_sync(0xffffffff, x0, 31);
    int x1 = warp_incl_scan(c1, lane) + tt0;
    if (v0) { seg_b[k0] = lane; seg_lo[k0] = s0; seg_hi[k0] = e0; seg_t0[k0] = x0 - c0; seg_row[k0] = g + lane; }
    if (v1) { seg_b[k1] = lane + 32; seg_lo[k1] = s1; seg_hi[k1] = e1; seg_t0[k1] = x1 - c1; seg_row[k1] = g + lane + 32; }
    if (lane == 31) {
      const int ns = __popc(m0) + __popc(m1);
      seg_t0[ns] = x1;
      seg_n[0] = ns;
#if STK_DFR
      seg_n[1] = 0;
#endif
    }
    if (lane == 0)
      for (int i = 0; i < STAGES; ++i) { mbar_init(&full[i], 32 * PW); mbar_init(&empty[i], F8 ? 8 : 2); }
  }
  __syncthreads();
  const int nseg = seg_n[0];
  if (nseg == 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int ntiles = seg_t0[nseg];

  if (threadIdx.x >= 256) {
    // Producers read only cached rows, never this step's cache_loc rows, which the merge grid stores.
    const int lane = threadIdx.x & 31, pw = (threadIdx.x - 256) >> 5;
    const uint64_t pol = policy_first();
    int kc = 0;
    const int ptt = threadIdx.x - 256;
    auto pf_span = [&](const int* p0, int n) {
      const uintptr_t a1 = reinterpret_cast<uintptr_t>(p0 + n);
      for (uintptr_t a = (reinterpret_cast<uintptr_t>(p0) & ~uintptr_t(127)) + 128 * ptt; a < a1; a += 128 * 32 * PW)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    };
#if STK_DFR
    // The word's load is issued a few tiles before the boundary and its register read only there, so its round trip
    // overlaps natural tiles instead of stalling the warp.
    int early_n = 0;
    const int early_i = P1 && batch == 16 ? (30 - 2) / 3 * 3 : -1;
#endif
    auto run_phase = [&](int begin, int stop, const int* table) {
    auto fetch = [&](int i, int* pages, int& tb) {
      if (i >= stop) {
        if constexpr(P1 && PW==4) {
#pragma unroll
          for(int j=0;j<4;++j) pages[j]=-1;
        } else pages[0]=pages[1]=-1;
        tb = 0;
        return;
      }
      while (i >= seg_t0[kc + 1]) ++kc;
      tb = seg_lo[kc] + 64 * (i - seg_t0[kc]);
      if constexpr(P1 && PW==4) o24_page_direct<PW,HINT,CLAMP>(pages,table+(int64_t)seg_b[kc]*pt_stride,tb,seg_hi[kc],lane,pw,pol);
      else page_load_h<HINT>(pages, table + (int64_t)seg_b[kc] * pt_stride, tb, seg_hi[kc], P, lane, pol);
    };
    auto produce = [&](int i, const int* pages, int tb) {
      mbar_wait(&empty[i % STAGES], ((i / STAGES) & 1) ^ 1);
      if (DIAG == 2 && i >= STAGES) mbar_arrive(&full[i % STAGES]);
      else if constexpr(P1 && PW==4) o24_tile_direct<PW,HINT,CLAMP>(smem_u32(ring)+(i%STAGES)*STAGE_BYTES,K,V,pages,lane,pw,smem_u32(&full[i%STAGES]),pol);
      else tile_load_h<PW, HINT>(ring + (i % STAGES) * STAGE_BYTES, K, V, pages, lane, pw, tb, P, &full[i % STAGES], pol);
    };
    int ra[P1&&PW==4?4:2], rb[P1&&PW==4?4:2], rc[P1&&PW==4?4:2], ta, tb, tc;
    fetch(begin, ra, ta);
    fetch(begin + 1, rb, tb);
    for (int i = begin; i < stop; i += 3) {
#if STK_DFR
      if (i == early_i && pw == 0 && lane == 0) asm volatile("ld.relaxed.gpu.global.s32 %0,[%1];" : "=r"(early_n) : "l"(&dfr_word[(blockIdx.x >> 1) * 16]));
#endif
      fetch(i + 2, rc, tc);
      produce(i, ra, ta);
      if (i + 1 >= stop) break;
      fetch(i + 3, ra, ta);
      produce(i + 1, rb, tb);
      if (i + 2 >= stop) break;
      fetch(i + 4, rb, tb);
      produce(i + 2, rc, tc);
    }
    };
    if (P1 && (batch == 16 || batch == 32)) {
#if STK_DFR
      const int head = min(ntiles, batch==16 ? 30 : 22);
#else
      const int head = min(ntiles, batch==16 ? 24 : 22);
#endif
      run_phase(0, head, ORIGINAL_PT);
#if STK_DFR
      const int* rest = PT;
      if (batch == 16) {
        // Warp 0 polls a bounded number of times and publishes the CTA's table. The sorted table permutes rows only inside this
        // CTA's range, so a CTA that gives up (a blocking launch starts the order grid after this one ends) reads the rest in
        // natural order; all four warps must take the same table.
        if (lane == 0) {
          volatile int* choice = seg_n + 1;
          if (pw == 0) {
            int n = early_n;
            for (int q = 0; q < DFR_POLLS && n == 0; ++q)
              asm volatile("ld.relaxed.gpu.global.s32 %0,[%1];" : "=r"(n) : "l"(&dfr_word[(blockIdx.x >> 1) * 16]) : "memory");
            *choice = n ? 1 : 2;
          } else while (*choice == 0) {}
        }
        __syncwarp();
        if (*(volatile int*)(seg_n + 1) != 1) rest = ORIGINAL_PT;
      } else {
        asm volatile("griddepcontrol.wait;" ::: "memory");
      }
#else
      asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
      for (int k = 0; k < (batch <= 16 ? nseg : 0); ++k) {
        if (seg_t0[k + 1] <= head) continue;
        const int lo = seg_lo[k] + 64 * max(0, head - seg_t0[k]);
#if STK_DFR
        pf_span(rest + (int64_t)seg_b[k] * pt_stride + lo, seg_hi[k] - lo);
#else
        pf_span(PT + (int64_t)seg_b[k] * pt_stride + lo, seg_hi[k] - lo);
#endif
      }
#if STK_DFR
      run_phase(head, ntiles, rest);
#else
      run_phase(head, ntiles, PT);
#endif
    } else {
      run_phase(0, ntiles, PT);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }
  const int h = __shfl_sync(0xffffffff, threadIdx.x >> 7, 0), t = threadIdx.x & 127, warp = t >> 5, lane = t & 31;
  const float sl = qk_scale * KS[0] * 1.4426950408889634f;
  const float vscale = VS[0];
  float o[4], sacc[4] = {0.f, 0.f, 0.f, 0.f}, p[4], nb[2], l[2];
  float* red = redbuf + 32 * h;
  const uint32_t ring_s = smem_u32(ring), vt0 = smem_u32(vbuf) + h * 16384, pt0 = smem_u32(ptbuf) + h * 2048;
  const uint32_t q_lo = desc_lo(smem_u32(qtile) + h * 64), k_lo = desc_lo(ring_s + h * 64);
  // Thread t normalizes 4 elements (t & 15) of Q row r = t >> 4, query head 8 h + r.
  const int qr = t >> 4, qc = t & 15;
  using o24_index = typename std::conditional<P1,unsigned,int>::type;
  o24_index i = 0;
  const uint64_t qd=desc(q_lo),kd=desc(k_lo),pd=desc(desc_lo(pt0));
  const uint32_t red_s=smem_u32(red);
  // PDL: producers read only cached rows; consumers wait for the previous kernel before reading qkv, and the
  // merge grid, which reads qkv before its own wait, may launch only from here on.
  if (!(P1 && (batch == 16 || batch == 32))) asm volatile("griddepcontrol.wait;" ::: "memory");
#if STK_DFR
  if (!(P1 && batch == 16)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  for (int k = 0; k < nseg; ++k) {
    const int b=__shfl_sync(0xffffffff,seg_b[k],0),lo=__shfl_sync(0xffffffff,seg_lo[k],0),hi=__shfl_sync(0xffffffff,seg_hi[k],0),nt=__shfl_sync(0xffffffff,seg_t0[k+1]-seg_t0[k],0);
    {
      const uint2 u = *reinterpret_cast<const uint2*>(QKV + (int64_t)b * 2304 + (h * 8 + qr) * 64 + qc * 4);
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      float ss = a.x * a.x + a.y * a.y + c.x * c.x + c.y * c.y;
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      ss += __shfl_xor_sync(0xffffffff, ss, 8);
      const float inv = rsqrtf(ss / 64.f + eps);
      const uint32_t lo2 = __nv_cvt_float2_to_fp8x2(make_float2(a.x * inv, a.y * inv), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi2 = __nv_cvt_float2_to_fp8x2(make_float2(c.x * inv, c.y * inv), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(qtile + qr * 128 + (((4 * h + (qc >> 2)) ^ qr) << 4) + (qc & 3) * 4) = lo2 | (hi2 << 16);
    }
    fence_async();
    named_sync(1 + h, 128);
    o[0] = o[1] = o[2] = o[3] = 0.f;
    nb[0] = nb[1] = l[0] = l[1] = 0.f;
    auto step=[&]<bool FIRST,bool MASK>(int tt) {
      const int stage = __shfl_sync(0xffffffff, i % STAGES, 0);
      mbar_wait(&full[stage], (i / STAGES) & 1);
      if (DIAG == 1) {
        __syncwarp();
        if (F8 ? lane == 0 : t == 0) mbar_arrive(&empty[stage]);
        ++i; return;
      }
      // cp.async publishes ring rows through the full mbarrier; Q was fenced at segment entry.
      const uint32_t ptb = P1 && F8 ? pt0 : pt0 + (i & 1) * 1024;
      if constexpr(P1 && F8) o24_qk(sacc,kd+stage*(STAGE_BYTES>>4),qd);
      else qk_swapab(sacc, k_lo + stage * (STAGE_BYTES >> 4), q_lo);
      if constexpr (F8) {
        uint32_t a[8];
        vt_frag(a, ring_s + stage * STAGE_BYTES + 8192, h, warp, lane);
        wg_wait<0>();
        // The qk wait and the fragments consumed by prmt end this warp's reads of the stage.
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[stage]);
        if constexpr(P1) {
          o24_softmax<FIRST,MASK>(sacc,nb,o,sl,hi-1,lo+64*tt,ptb,red_s,h,warp,lane);
          o24_pv(o,a,pd);
        } else {
          softmax_swapab<true,true>(sacc,p,nb,l,o,sl,tt==0,hi-1,lo+64*tt,ptb,red,h,warp,lane);
          pv_swapab8(o,a,desc_lo(ptb));
        }
        wg_wait<0>();
      } else {
        const uint32_t vt = vt0 + (i & 1) * 8192;
        v_to_f16(vt, ring_s + stage * STAGE_BYTES + 8192, h, t);
        wg_wait<0>();
        softmax_swapab<true>(sacc, p, nb, l, o, sl, tt == 0, hi - 1, lo + 64 * tt, ptb, red, h, warp, lane);
        if (t == 0) mbar_arrive(&empty[stage]);
        pv_swapab(o, desc_lo(vt), desc_lo(ptb));
        wg_wait<0>();
      }
      ++i;
    };
    if constexpr(P1 && F8) {
      step.template operator()<true,true>(0);
      for(int tt=1;tt<nt-1;++tt) step.template operator()<false,false>(tt);
      if(nt>1) step.template operator()<false,true>(nt-1);
    } else {
    for (int tt = 0; tt < nt; ++tt, ++i) {
      const int stage = i % STAGES;
      mbar_wait(&full[stage], (i / STAGES) & 1);
      if (DIAG == 1) {
        __syncwarp();
        if (F8 ? lane == 0 : t == 0) mbar_arrive(&empty[stage]);
        continue;
      }
      fence_async();
      const uint32_t ptb = P1 && F8 ? pt0 : pt0 + (i & 1) * 1024;
      if constexpr(P1 && F8) o24_qk(sacc,kd+stage*(STAGE_BYTES>>4),qd);
      else qk_swapab(sacc, k_lo + stage * (STAGE_BYTES >> 4), q_lo);
      if constexpr (F8) {
        uint32_t a[8];
        vt_frag(a, ring_s + stage * STAGE_BYTES + 8192, h, warp, lane);
        wg_wait<0>();
        // The qk wait and the fragments consumed by prmt end this warp's reads of the stage.
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[stage]);
        if constexpr(P1) {
          o24_softmax<false,true>(sacc,nb,o,sl,hi-1,lo+64*tt,ptb,red_s,h,warp,lane);
          o24_pv(o,a,pd);
        } else {
          softmax_swapab<true,true>(sacc,p,nb,l,o,sl,tt==0,hi-1,lo+64*tt,ptb,red,h,warp,lane);
          pv_swapab8(o,a,desc_lo(ptb));
        }
        wg_wait<0>();
      } else {
        const uint32_t vt = vt0 + (i & 1) * 8192;
        v_to_f16(vt, ring_s + stage * STAGE_BYTES + 8192, h, t);
        wg_wait<0>();
        softmax_swapab<true>(sacc, p, nb, l, o, sl, tt == 0, hi - 1, lo + 64 * tt, ptb, red, h, warp, lane);
        if (t == 0) mbar_arrive(&empty[stage]);
        pv_swapab(o, desc_lo(vt), desc_lo(ptb));
        wg_wait<0>();
      }
    }
    }
    // Its internal barrier also orders every qk read of this segment's Q tile before the next segment rewrites it.
    if constexpr(P1 && F8) o24_write_partial<HINT>(o, nb, vscale, OP, LSE, (int64_t)seg_row[k] * 16, h, warp, lane, policy_last());
    else write_partial_swapab<HINT>(o, nb, l, vscale, OP, LSE, (int64_t)seg_row[k] * 16, red, h, warp, lane, F8, policy_last());
  }
}

template <bool F8, int STAGES, int MINB, int PW, int DIAG, bool P1, int HINT>
void dlaunch(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor original_pt, torch::Tensor seq, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor op, torch::Tensor lse, double qk_scale, double eps, int64_t grid,
             int64_t page, int64_t range_pad) {
  constexpr int SMEM = dsmem_bytes<STAGES, F8, MINB>();
  auto kern = seq.size(0)==16 ? tcsw_sk_decode<F8, STAGES, MINB, PW, DIAG, P1, HINT, true> : tcsw_sk_decode<F8, STAGES, MINB, PW, DIAG, P1, HINT, false>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  if(P1 && (seq.size(0)==16 || seq.size(0)==32)) cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(256 + 32 * PW);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (g_pdl || (P1 && (seq.size(0) == 16 || seq.size(0) == 32))) ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern,
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()), k.data_ptr<uint8_t>(), v.data_ptr<uint8_t>(),
      pt.data_ptr<int>(), original_pt.data_ptr<int>(), seq.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), op.data_ptr<float>(),
      lse.data_ptr<float>(), (float)qk_scale, (float)eps, (int)pt.stride(0), (int)seq.size(0), (int)page, (int)range_pad);
}

template <bool F8, int STAGES, int MINB, int PW, int DIAG>
int64_t dresidency() {
  constexpr int SMEM = dsmem_bytes<STAGES, F8, MINB>();
  auto kern = tcsw_sk_decode<F8, STAGES, MINB, PW, DIAG, true, 0>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  int n = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, 256 + 32 * PW, SMEM);
  return n;
}
"""


# Stream-K swap-AB decode path for full layers (hq 16, hkv 2, d 64, L 1, batch 8 to 64, any page size) in two
# launches: tcsw_sk_decode over the cached keys, then _dmerge (PDL), which stores and attends the new key and
# merges with the gated norm. DVARIANT: (E4M3 PV, STAGES, CTAs per SM, producer warps, DIAG); DIAG 1 is
# gather-only and 2 compute-only (both wrong outputs, for measurement).
DVARIANTS = [(1, 4, 2, 4, 0)]
DVARIANT = (1, 4, 2, 4, 0)
DECODE_SK_MIN_BATCH = 8
DHINTS = (1,)  # L2 policy arms compiled into the extension (2 measured no better than 1)
DHINT = 1


# Request-boundary virtual padding pays for an extra segment prologue without changing any KV bytes.
DECODE_RANGE_PAD = 256
DECODE_FIXED_MERGE = True
DECODE_MERGE_GROUPS = {16: 2, 32: 4}

DMERGE_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// Technique: lee101 openkernels docs/ideas.md fixed-count preload merge; independently implemented here.
// Append to DKERNEL; the existing unit adapter supplies torch::Tensor and the current CUDA stream.

__device__ __forceinline__ float dm7_ex2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float dm7_sum16(float x) {
  const unsigned active = __activemask();
#pragma unroll
  for (int k = 8; k; k >>= 1) x += __shfl_xor_sync(active, x, k, 16);
  return x;
}

__device__ __forceinline__ float4 dm7_bf4(const __nv_bfloat16* p) {
  uint2 raw = *reinterpret_cast<const uint2*>(p);
  float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint32_t dm7_pack8(float4 x) {
  uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x.x, x.y), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x.z, x.w), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ float4 dm7_unpack8(uint32_t x) {
  __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)x, __NV_E4M3);
  __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x >> 16), __NV_E4M3);
  return make_float4(__half2float(__ushort_as_half(lo.x)), __half2float(__ushort_as_half(lo.y)),
                    __half2float(__ushort_as_half(hi.x)), __half2float(__ushort_as_half(hi.y)));
}

__device__ __forceinline__ float4 dm7_scale4(float4 x, float a) {
  return make_float4(x.x * a, x.y * a, x.z * a, x.w * a);
}

__device__ __forceinline__ float4 dm7_load4(const float* p) {
  float4 x;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "l"(p) : "memory");
  return x;
}

__device__ __forceinline__ float dm7_load1(const float* p) {
  float x;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(x) : "l"(p) : "memory");
  return x;
}

// Folds N records at once: one max, then N independent exp2 weights, so the dependent chain is one ex2 deep
// instead of N. Empty records carry -inf; if every input is empty the base is 0 and every weight is 0.
template <int N>
__device__ __forceinline__ void dm7_fold_n(const float* pm, const float* pl, const float4* po,
                                          float& m, float& l, float4& o) {
  float nm = m;
#pragma unroll
  for (int p = 0; p < N; ++p) nm = fmaxf(nm, pm[p]);
  const float base = nm == -CUDART_INF_F ? 0.f : nm;
  const float a = dm7_ex2(m - base);
  o = dm7_scale4(o, a);
  l *= a;
#pragma unroll
  for (int p = 0; p < N; ++p) {
    const float w = dm7_ex2(pm[p] - base);
    o.x = fmaf(w, po[p].x, o.x);
    o.y = fmaf(w, po[p].y, o.y);
    o.z = fmaf(w, po[p].z, o.z);
    o.w = fmaf(w, po[p].w, o.w);
    l = fmaf(w, pl[p], l);
  }
  m = nm;
}

// The merge grid launches beside two 72-register attend CTAs per SM, which leave 10240 registers: 4 four-group CTAs
// per SM (all 512 at batch 32) fit only at 40 registers.
template<int BATCH, int SC, int GROUPS>
__global__ __launch_bounds__(16 * GROUPS) __maxnreg__(GROUPS == 4 ? 40 : 255) void dmerge_fixed(
    const float* __restrict__ OP, const float* __restrict__ LSE, const int* __restrict__ SEQ,
    const __nv_bfloat16* __restrict__ QKV, const int64_t* __restrict__ LOC,
    uint8_t* __restrict__ K, uint8_t* __restrict__ V, const float* __restrict__ KS,
    const float* __restrict__ VS, __nv_bfloat16* __restrict__ OUT,
    float sl0, float eps, int grid, int range_pad) {
  constexpr int NP = SC / GROUPS;
  const int b = blockIdx.x, h = blockIdx.y;
  const int group = threadIdx.x >> 4, lane = threadIdx.x & 15, dim = lane * 4;
  __shared__ float4 group_o[GROUPS][16];
  __shared__ float2 group_ml[GROUPS];

  // This prologue reads qkv only, so it can overlap the stream-K grid under PDL.
  const __nv_bfloat16* row = QKV + (int64_t)b * 2304;
  const float ks = KS[0], vs = VS[0];
  float4 q = dm7_bf4(row + h * 64 + dim);
  float4 k = dm7_bf4(row + 1024 + (h / 8) * 64 + dim);
  float4 v = dm7_bf4(row + 1152 + (h / 8) * 64 + dim);
  const float4 gate = dm7_bf4(row + 1280 + h * 64 + dim);
  constexpr float lg2e = 1.4426950408889634f;
  float4 gate_weight = make_float4(1.f / (1.f + dm7_ex2(-gate.x * lg2e)),
                                   1.f / (1.f + dm7_ex2(-gate.y * lg2e)),
                                   1.f / (1.f + dm7_ex2(-gate.z * lg2e)),
                                   1.f / (1.f + dm7_ex2(-gate.w * lg2e)));
  const float qss = dm7_sum16(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w);
  const float kss = dm7_sum16(k.x*k.x + k.y*k.y + k.z*k.z + k.w*k.w);
  q = dm7_unpack8(dm7_pack8(dm7_scale4(q, rsqrtf(qss * (1.f/64.f) + eps))));
  const uint32_t kb = dm7_pack8(dm7_scale4(k, rsqrtf(kss * (1.f/64.f) + eps) / ks));
  const uint32_t vb = dm7_pack8(dm7_scale4(v, 1.f / vs));
  k = dm7_unpack8(kb);
  v = dm7_scale4(dm7_unpack8(vb), vs);
  if (group == 0 && h % 8 == 0) {
    const int64_t at = LOC[b] * 128 + (h / 8) * 64 + dim;
    *reinterpret_cast<uint32_t*>(K + at) = kb;
    *reinterpret_cast<uint32_t*>(V + at) = vb;
  }
  float m = dm7_sum16(q.x*k.x + q.y*k.y + q.z*k.z + q.w*k.w) * (sl0 * ks);
  float l = group == 0 ? 1.f : 0.f;
  float4 o = group == 0 ? v : make_float4(0.f, 0.f, 0.f, 0.f);
  if (group != 0) m = -CUDART_INF_F;

  const unsigned active = __activemask();
  int total, excl;
  if constexpr (GROUPS == 1) {
    // The half-warp specialization scans two chunks to cover batch 32 safely.
    int inc0 = SEQ[lane] + range_pad;
    int inc1 = BATCH == 32 ? SEQ[lane + 16] + range_pad : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int z0 = __shfl_up_sync(active, inc0, off, 16);
      const int z1 = __shfl_up_sync(active, inc1, off, 16);
      if (lane >= off) { inc0 += z0; inc1 += z1; }
    }
    const int total0 = __shfl_sync(active, inc0, 15, 16);
    total = total0 + __shfl_sync(active, inc1, 15, 16);
    excl = b == 0 ? 0 : b < 16 ? __shfl_sync(active, inc0, b - 1, 16)
           : b == 16 ? total0 : total0 + __shfl_sync(active, inc1, b - 17, 16);
  } else {
    // Preserve the original full-warp scan for the two- and four-group kernels.
    const int wl = threadIdx.x & 31;
    int inc = wl < BATCH ? SEQ[wl] + range_pad : 0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int z = __shfl_up_sync(active, inc, off);
      if (wl >= off) inc += z;
    }
    total = __shfl_sync(active, inc, 31);
    excl = b == 0 ? 0 : __shfl_sync(active, inc, b - 1);
  }
  const int n = SEQ[b];
  const int width = max((((total + grid - 1) / grid + 63) / 64) * 64, 64);
  const int r0 = excl / width + b;
  const int cnt = n > 0 ? (excl + n - 1) / width - excl / width + 1 : 0;

  // Read/write operands keep the independent gate arithmetic before the PDL wait in compiler dataflow.
  asm volatile("griddepcontrol.wait;"
               : "+f"(gate_weight.x), "+f"(gate_weight.y), "+f"(gate_weight.z), "+f"(gate_weight.w)
               : : "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // Scored shapes take one fixed packet. A longer single request may need additional packets.
  for (int start = 0; start < cnt; start += SC) {
    float4 partial[NP];
    float partial_lse[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int split = start + group + p * GROUPS;
      const int row_id = (r0 + split) * 16 + h;
      partial_lse[p] = -CUDART_INF_F;
      partial[p] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (split < cnt) {
        partial_lse[p] = dm7_load1(LSE + row_id);
        partial[p] = dm7_load4(OP + (int64_t)row_id * 64 + dim);
      }
    }
    // The complete packet is issued before its first arithmetic dependency.
    __syncwarp(active);
    float unit[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) unit[p] = 1.f;
    dm7_fold_n<NP>(partial_lse, unit, partial, m, l, o);
  }

  if constexpr (GROUPS > 1) {
    // Consecutive lanes stage consecutive float4s: each 128-byte transaction is conflict-free.
    group_o[group][lane] = o;
    if (lane == 0) group_ml[group] = make_float2(m, l);
    if constexpr (GROUPS == 2) __syncwarp(active);
    else __syncthreads();
  }
  if (group == 0) {
    if constexpr (GROUPS > 1) {
      // All records are resident before the final group fold.
      float4 po[GROUPS - 1];
      float gm[GROUPS - 1], gl[GROUPS - 1];
#pragma unroll
      for (int g = 1; g < GROUPS; ++g) { po[g - 1] = group_o[g][lane]; gm[g - 1] = group_ml[g].x; gl[g - 1] = group_ml[g].y; }
      dm7_fold_n<GROUPS - 1>(gm, gl, po, m, l, o);
    }
    o = dm7_scale4(o, 1.f / l);
    const float ss = dm7_sum16(o.x*o.x + o.y*o.y + o.z*o.z + o.w*o.w);
    const float inv = rsqrtf(ss * (1.f/64.f) + eps);
    const float4 y = make_float4(o.x * inv * gate_weight.x, o.y * inv * gate_weight.y,
                                o.z * inv * gate_weight.z, o.w * inv * gate_weight.w);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(y.x, y.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(y.z, y.w);
    const uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    *reinterpret_cast<uint2*>(OUT + (int64_t)b * 1024 + h * 64 + dim) = packed;
  }
}

void dmerge_run(torch::Tensor op, torch::Tensor lse, torch::Tensor seq, torch::Tensor qkv,
                torch::Tensor loc, torch::Tensor k, torch::Tensor v, torch::Tensor ks,
                torch::Tensor vs, torch::Tensor out, double sl0, double eps, int64_t grid,
                int64_t range_pad, int64_t groups) {
  const int batch = (int)seq.size(0);
  TORCH_CHECK(batch == 16 || batch == 32, "dmerge_fixed only supports batch 16 and 32");
  TORCH_CHECK(groups == 1 || groups == 2 || groups == 4, "dmerge_fixed supports 1, 2, or 4 groups");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(batch, 16);
  cfg.blockDim = dim3(16 * groups);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
#define DM7_LAUNCH(B, G) cudaLaunchKernelEx(&cfg, dmerge_fixed<B, B == 16 ? 20 : 12, G>, \
      op.data_ptr<float>(), lse.data_ptr<float>(), seq.data_ptr<int>(), \
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), loc.data_ptr<int64_t>(), k.data_ptr<uint8_t>(), \
      v.data_ptr<uint8_t>(), ks.data_ptr<float>(), vs.data_ptr<float>(), \
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)sl0, (float)eps, (int)grid, (int)range_pad)
  if (batch == 16) {
    if (groups == 1) DM7_LAUNCH(16, 1);
    else if (groups == 2) DM7_LAUNCH(16, 2);
    else DM7_LAUNCH(16, 4);
  } else {
    if (groups == 1) DM7_LAUNCH(32, 1);
    else if (groups == 2) DM7_LAUNCH(32, 2);
    else DM7_LAUNCH(32, 4);
  }
#undef DM7_LAUNCH
}
"""


DORDER_SRC = r"""
// One returned atomic rank per key and warp-private bucket counts; our own implementation.
// EARLY: both parts' segment tables at entry and an L2 prefetch of every row the node sorts, so the row loads are
// in flight before the attend's natural prefix saturates DRAM. A row slice is rarely 16-byte aligned, and the
// synchronous fallback costs one queued DRAM trip per 4 rows per thread; instead each slice lands at the shared
// offset that matches its global alignment, so the body moves by 16-byte cp.async and 16-byte stores (the attend's
// producers keep the SM's load/store queue full, so instruction count, not bytes, is the cost). The sort counts with
// unreturned atomics and scatters by returned ones into a sorted buffer; the next segment's rows load while this
// one's sorted rows store.
template<int ITEMS, int BITS, int HEAD, bool EARLY>
__global__ __launch_bounds__(256,8) void dorder_kernel(const int* __restrict__ src, const int* __restrict__ seq,
    int* __restrict__ dst, int src_stride, int dst_stride, int batch, int range_pad, int shift) {
  extern __shared__ __align__(16) unsigned char sort_raw[];
  unsigned* scratch = reinterpret_cast<unsigned*>(sort_raw);
  __shared__ int hist[8][32];
  __shared__ int sbs[2][64], slos[2][64], shis[2][64], nss[2];
  const int t=threadIdx.x, lane=t&31;
#if STK_DFR
  if constexpr(EARLY) asm volatile("griddepcontrol.wait;" ::: "memory");
#else
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  auto segments = [&](int part) {
    int* sb=sbs[part]; int* slo=slos[part]; int* shi=shis[part];
    const int g=2*blockIdx.x+part, G=2*gridDim.x;
    const int n0=lane<batch?seq[lane]:0, n1=lane+32<batch?seq[lane+32]:0;
    const int p0=n0+(lane<batch?range_pad:0), p1=n1+(lane+32<batch?range_pad:0);
    const int i0=warp_incl_scan(p0,lane);
    const int i1=warp_incl_scan(p1,lane)+__shfl_sync(0xffffffff,i0,31);
    const int total=__shfl_sync(0xffffffff,i1,31);
    const int w=max(((total+G-1)/G+63)/64*64,64), lo=g*w, hi=min(lo+w,total);
    const int x0=i0-p0, x1=i1-p1;
    const int s0=max(lo,x0)-x0, e0=min(hi,x0+n0)-x0;
    const int s1=max(lo,x1)-x1, e1=min(hi,x1+n1)-x1;
    const unsigned m0=__ballot_sync(0xffffffff,e0>s0),m1=__ballot_sync(0xffffffff,e1>s1);
    const unsigned lt=(1u<<lane)-1;
    const int k0=__popc(m0&lt),k1=__popc(m0)+__popc(m1&lt);
    if(e0>s0) {sb[k0]=lane;slo[k0]=s0;shi[k0]=e0;}
    if(e1>s1) {sb[k1]=lane+32;slo[k1]=s1;shi[k1]=e1;}
    if(lane==0)nss[part]=__popc(m0)+__popc(m1);
  };
  if constexpr(EARLY) {
    constexpr int CAP=256*ITEMS;
    unsigned* sorted=scratch+CAP+4;
    const int w=t>>5;
    if(t<64) segments(w);
    __syncthreads();
    if(t<2) {
      int head_tiles=HEAD;
      for(int k=0;k<nss[t];++k) {
        const int whole=shis[t][k]-slos[t][k];
        slos[t][k]+=min(whole,head_tiles*64);
        head_tiles=max(0,head_tiles-(whole+63)/64);
      }
    }
    __syncthreads();
    const int nj=nss[0]+nss[1];
    auto item=[&](int j,int& b,int& lo,int& n) {
      const int p=j<nss[0]?0:1, k=p?j-nss[0]:j;
      b=sbs[p][k]; lo=slos[p][k]; n=shis[p][k]-lo;
    };
    auto load=[&](int j) {
      int b,lo,n; item(j,b,lo,n);
      if(n>CAP) return;
      const int* in=src+(int64_t)b*src_stride+lo;
      const int a=((uintptr_t)in>>2)&3, h=min(n,(4-a)&3), nb=(n-h)>>2, tl=h+4*nb;
      const unsigned* sk=scratch+a;
      if(t<h) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(sk+t)),"l"(in+t):"memory");
      for(int q=t;q<nb;q+=256)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(sk+h+4*q)),"l"(in+h+4*q):"memory");
      if(t<n-tl) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(sk+tl+t)),"l"(in+tl+t):"memory");
      asm volatile("cp.async.commit_group;":::"memory");
    };
    if(nj>0) load(0);
    for(int j=1;j<nj;++j) {
      int b,lo,n; item(j,b,lo,n);
      const int* in=src+(int64_t)b*src_stride+lo;
      const uintptr_t first=(uintptr_t)in&~uintptr_t(127), last=(uintptr_t)(in+max(n,1)-1)&~uintptr_t(127);
      if(n>0) for(uintptr_t a=first+128*t;a<=last;a+=128*256) asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    }
    for(int j=0;j<nj;++j) {
      int b,lo,n; item(j,b,lo,n);
      int* out=dst+(int64_t)b*dst_stride+lo;
      const unsigned* sk=scratch+(((uintptr_t)(src+(int64_t)b*src_stride+lo)>>2)&3);
      const int ao=((uintptr_t)out>>2)&3, ho=min(n,(4-ao)&3), nbo=(n-ho)>>2, tlo=ho+4*nbo;
      unsigned* so=sorted+ao;
      if(n==0 || n>CAP) {
        if(n>CAP) { const int* in=src+(int64_t)b*src_stride+lo; for(int i=t;i<n;i+=256)out[i]=in[i]; }
        if(j+1<nj) load(j+1);
        continue;
      }
      hist[w][lane]=0;
      asm volatile("cp.async.wait_all;":::"memory");
      __syncthreads();
      for(int i0=t;i0<n;i0+=2048) {
#pragma unroll
        for(int u=0;u<8;++u)if(i0+256*u<n)atomicAdd(&hist[w][sk[i0+256*u]>>shift],1);
      }
      __syncthreads();
      if(t<32) {
        int counts[8],total=0;
#pragma unroll
        for(int v=0;v<8;++v){counts[v]=hist[v][lane];total+=counts[v];}
        int base=warp_incl_scan(total,lane)-total;
#pragma unroll
        for(int v=0;v<8;++v){hist[v][lane]=base;base+=counts[v];}
      }
      __syncthreads();
      for(int i0=t;i0<n;i0+=2048) {
        unsigned key[8]; int pos[8];
#pragma unroll
        for(int u=0;u<8;++u)key[u]=i0+256*u<n?sk[i0+256*u]:0;
#pragma unroll
        for(int u=0;u<8;++u)if(i0+256*u<n)pos[u]=atomicAdd(&hist[w][key[u]>>shift],1);
#pragma unroll
        for(int u=0;u<8;++u)if(i0+256*u<n)so[pos[u]]=key[u];
      }
      __syncthreads();
      if(j+1<nj) load(j+1);
      if(t<ho) out[t]=(int)so[t];
#pragma unroll 4
      for(int q=t;q<nbo;q+=256) *reinterpret_cast<uint4*>(out+ho+4*q)=*reinterpret_cast<const uint4*>(so+ho+4*q);
      if(t<n-tlo) out[tlo+t]=(int)so[tlo+t];
      __syncthreads();
    }
    return;
  }
  for(int part=0;part<2;++part) {
  if(t<32) segments(part);
  __syncthreads();
  const int* sb=sbs[part]; const int* slo=slos[part]; const int* shi=shis[part]; const int ns=nss[part];
  int head_tiles = HEAD;
  for(int k=0;k<ns;++k) {
    const int whole = shi[k]-slo[k], in_head = min(whole, head_tiles*64);
    head_tiles = max(0, head_tiles-(whole+63)/64);
    const int lo=slo[k]+in_head, n=whole-in_head, b=sb[k];
    if(n==0)continue;
    const int* in=src+(int64_t)b*src_stride+lo;
    int* out=dst+(int64_t)b*dst_stride+lo;
    constexpr int CAP=256*ITEMS;
    if(n>CAP) {
      for(int i=t;i<n;i+=256)out[i]=in[i];
    } else {
      uint16_t* ranks=reinterpret_cast<uint16_t*>(scratch+CAP);
      uint16_t* inverse=ranks+CAP;
      hist[t>>5][lane]=0;
      for(int i=4*t;i<CAP;i+=1024) {
        if(i+4<=n && ((uintptr_t)(in+i)&15)==0) {
          unsigned addr=__cvta_generic_to_shared(scratch+i);
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr),"l"(in+i):"memory");
        } else {
#pragma unroll
          for(int e=0;e<4;++e)scratch[i+e]=i+e<n?(unsigned)in[i+e]:0;
        }
      }
      asm volatile("cp.async.commit_group;\ncp.async.wait_all;":::"memory");
      __syncthreads();
      for(int i=t;i<n;i+=1024) {
        unsigned key[4];int ticket[4];
#pragma unroll
        for(int j=0;j<4;++j)key[j]=i+256*j<n?scratch[i+256*j]:0;
#pragma unroll
        for(int j=0;j<4;++j)if(i+256*j<n)ticket[j]=atomicAdd(&hist[t>>5][key[j]>>shift],1);
#pragma unroll
        for(int j=0;j<4;++j)if(i+256*j<n)ranks[i+256*j]=(uint16_t)ticket[j];
      }
      __syncthreads();
      if(t<32) {
        int counts[8],total=0;
#pragma unroll
        for(int w=0;w<8;++w){counts[w]=hist[w][lane];total+=counts[w];}
        int base=warp_incl_scan(total,lane)-total;
#pragma unroll
        for(int w=0;w<8;++w){hist[w][lane]=base;base+=counts[w];}
      }
      __syncthreads();
      for(int i=t;i<n;i+=1024) {
        unsigned pos[4];
#pragma unroll
        for(int j=0;j<4;++j)if(i+256*j<n)pos[j]=hist[t>>5][scratch[i+256*j]>>shift]+ranks[i+256*j];
#pragma unroll
        for(int j=0;j<4;++j)if(i+256*j<n)inverse[pos[j]]=(uint16_t)(i+256*j);
      }
      __syncthreads();
      for(int i=t;i<n;i+=1024) {
        unsigned value[4];
#pragma unroll
        for(int j=0;j<4;++j)if(i+256*j<n)value[j]=scratch[inverse[i+256*j]];
#pragma unroll
        for(int j=0;j<4;++j)if(i+256*j<n)out[i+256*j]=(int)value[j];
      }
    }
    __syncthreads();
  }
  __syncthreads();
  }
#if STK_DFR
  // Every thread's stores are visible before this CTA's word reads 1.
  if constexpr(!EARLY) {
  __threadfence();
  __syncthreads();
  if(t==0) asm volatile("st.release.gpu.global.s32 [%0],%1;" :: "l"(&dfr_word[blockIdx.x * 16]),"r"(1) : "memory");
  }
#endif
}
template<int ITEMS,int BITS,int HEAD,bool EARLY>
void dorder_launch(torch::Tensor pt,torch::Tensor seq,torch::Tensor ordered,int grid,int pad,int shift) {
  auto kern=dorder_kernel<ITEMS,BITS,HEAD,EARLY>;
  constexpr int SMEM=256*ITEMS*8+(EARLY?32:0);
  cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);
  cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(grid/2);cfg.blockDim=dim3(256);
  cfg.dynamicSmemBytes=SMEM;
  cfg.stream=at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;
  cudaLaunchKernelEx(&cfg,kern,pt.data_ptr<int>(),seq.data_ptr<int>(),ordered.data_ptr<int>(),
      (int)pt.stride(0),(int)ordered.stride(0),(int)seq.size(0),pad,shift);
}
void dorder_run(torch::Tensor pt,torch::Tensor seq,torch::Tensor ordered,int64_t grid,int64_t pad,int64_t shift) {
#if STK_DFR
  if(seq.size(0)==16)dorder_launch<16,6,30,false>(pt,seq,ordered,(int)grid,(int)pad,(int)shift);
#else
  if(seq.size(0)==16)dorder_launch<16,6,24,false>(pt,seq,ordered,(int)grid,(int)pad,(int)shift);
#endif
  // At most 8960 sorted rows per segment: the node shares each SM with two attend CTAs (70 KB dynamic + 2.5 KB static fits)
  else dorder_launch<35,6,22,true>(pt,seq,ordered,(int)grid,(int)pad,(int)shift);
}
"""




def _d_module():
    regs = "{" + ", ".join(f"%{i}" for i in range(32)) + "}"
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(32))
    engine = TILE_ENGINE.replace("{QREGS}", regs).replace("QCONS", cons)
    sig = ("(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor original_pt, torch::Tensor seq, "
           "torch::Tensor ks, torch::Tensor vs, torch::Tensor op, torch::Tensor lse, double qk_scale, double eps, "
           "int64_t grid, int64_t page, int64_t hint, int64_t range_pad)")
    defs, names = [], ["dmerge_run", "dorder_run"]
    decls = ["void dmerge_run(torch::Tensor op, torch::Tensor lse, torch::Tensor seq, torch::Tensor qkv, "
             "torch::Tensor loc, torch::Tensor k, torch::Tensor v, torch::Tensor ks, torch::Tensor vs, "
             "torch::Tensor out, double sl0, double eps, int64_t grid, int64_t range_pad, int64_t groups);"]
    for var in DVARIANTS:
        tag = "_".join(map(str, var))
        args = ", ".join(["true" if var[0] else "false"] + [str(x) for x in var[1:]])
        body = " else ".join(f"if (page {c} 1 && hint == {x}) dlaunch<{args}, {p1}, {x}>(qkv, k, v, pt, original_pt, seq, ks, vs, op, "
                             "lse, qk_scale, eps, grid, page, range_pad);" for x in DHINTS for c, p1 in (("==", "true"), ("!=", "false")))
        defs.append(f"void tcsk_{tag}{sig} {{ {body} }}\nint64_t tcsk_res_{tag}() {{ return dresidency<{args}>(); }}")
        decls.append(f"void tcsk_{tag}{sig};\nint64_t tcsk_res_{tag}();")
        names += [f"tcsk_{tag}", f"tcsk_res_{tag}"]
    return _unit(
        name="o50f2_attention_tcsk_v48",
        cpp_sources="\n".join(decls + ["void set_pdl(bool on);", "void dorder_run(torch::Tensor pt, torch::Tensor seq, torch::Tensor ordered, int64_t grid, int64_t pad, int64_t shift);"]),
        cuda_sources=engine + HINT_ENGINE + TC_DECODE_BLOCK + DKERNEL + DORDER_SRC + DMERGE_SRC + "\n".join(defs),
        functions=names + ["set_pdl"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    )


_D_G = {}


def _d_grid(device, var):
    key = (device, var)
    if key not in _D_G:
        res = getattr(_D, "tcsk_res_" + "_".join(map(str, var)))()
        _D_G[key] = torch.cuda.get_device_properties(device).multi_processor_count * res
    return _D_G[key]


@triton.jit
def _dmerge(o_part, lse_part, seq_lens, qkv, cache_loc, k_cache, v_cache, k_scale_ptr, v_scale_ptr, out, sl0, eps,
            G, BATCH: tl.constexpr, BP: tl.constexpr, SC: tl.constexpr, HINT: tl.constexpr, PAD: tl.constexpr = 0):
    # Program (request b, query head h). Before the wait it reads only qkv: it attends the new key of KV head hk
    # (E4M3 q and the E4M3 key and value it stores), and program h = 8 hk stores that key and value.
    b = tl.program_id(0)
    h = tl.program_id(1)
    hk = h // 8
    d = tl.arange(0, 64)
    ks = tl.load(k_scale_ptr)
    vs = tl.load(v_scale_ptr)
    row_q = qkv + b.to(tl.int64) * 2304
    gate = tl.load(row_q + 1280 + h * 64 + d).to(tl.float32)
    x = tl.load(row_q + h * 64 + d).to(tl.float32)
    q = (x * tl.rsqrt(tl.sum(x * x, 0) / 64 + eps)).to(tl.float8e4nv).to(tl.float32)
    kx = tl.load(row_q + 1024 + hk * 64 + d).to(tl.float32)
    k8 = (kx * tl.rsqrt(tl.sum(kx * kx, 0) / 64 + eps) / ks).to(tl.float8e4nv)
    v8 = (tl.load(row_q + 1152 + hk * 64 + d).to(tl.float32) / vs).to(tl.float8e4nv)
    own = (d * 0 + h % 8) == 0
    loc = tl.load(cache_loc + b) * 128 + hk * 64 + d
    tl.store(k_cache + loc, k8.to(tl.uint8, bitcast=True), mask=own)
    tl.store(v_cache + loc, v8.to(tl.uint8, bitcast=True), mask=own)
    mx = tl.sum(q * k8.to(tl.float32), 0) * (sl0 * ks)
    den = mx * 0 + 1.0
    o = v8.to(tl.float32) * vs
    n = tl.load(seq_lens + b)
    idx = tl.arange(0, BP)
    nn = tl.load(seq_lens + idx, mask=idx < BATCH, other=0)
    nn += tl.where(idx < BATCH, PAD, 0)
    total = tl.sum(nn, 0)
    excl = tl.sum(tl.where(idx < b, nn, 0), 0)
    w = tl.maximum(tl.cdiv(tl.cdiv(total, G), 64) * 64, 64)
    r0 = excl // w + b
    cnt = tl.where(n > 0, (excl + n - 1) // w - excl // w + 1, 0)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    for c0 in range(0, cnt, SC):
        sc = c0 + tl.arange(0, SC)
        valid = sc < cnt
        row = (r0 + sc) * 16 + h
        if HINT:
            lse = tl.load(lse_part + row, mask=valid, other=float("-inf"), eviction_policy="evict_first")
            part = tl.load(o_part + row.to(tl.int64)[:, None] * 64 + d[None, :], mask=valid[:, None], other=0.0,
                           eviction_policy="evict_first")
        else:
            lse = tl.load(lse_part + row, mask=valid, other=float("-inf"))
            part = tl.load(o_part + row.to(tl.int64)[:, None] * 64 + d[None, :], mask=valid[:, None], other=0.0)
        m_new = tl.maximum(mx, tl.max(lse, 0))
        alpha = tl.math.exp2(mx - m_new)
        wt = tl.math.exp2(lse - m_new)
        o = o * alpha + tl.sum(wt[:, None] * part, 0)
        den = den * alpha + tl.sum(wt, 0)
        mx = m_new
    o = o / den
    y = o * tl.math.rsqrt(tl.sum(o * o, 0) / 64 + eps) * tl.sigmoid(gate)
    tl.store(out + b.to(tl.int64) * 1024 + h * 64 + d, y.to(tl.bfloat16))


def _decode_sk(data, cfg):
    batch, page = cfg["batch"], cfg["page_size"]
    qkv = data["qkv"].view(batch, -1)
    device = qkv.device
    g = _d_grid(device, DVARIANT)
    pad = DECODE_RANGE_PAD if batch in (16, 32) else 0
    op = torch.empty((g + batch, 16, 64), dtype=torch.float32, device=device)
    lse = torch.empty((g + batch, 16), dtype=torch.float32, device=device)
    k_cache, v_cache = data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    pt = data["page_table"]
    if page == 1 and batch in (16, 32):
        ordered = torch.empty_like(pt)
        shift = max(0, (data["k_cache"].shape[0] - 1).bit_length() - 5)
        if batch == 32 or not NUMSTACK["STK_DFR"]:
            _D.dorder_run(pt, data["seq_lens"], ordered, g, pad, shift)
    else:
        ordered = pt
    getattr(_D, "tcsk_" + "_".join(map(str, DVARIANT)))(
        qkv, k_cache, v_cache, ordered, data["page_table"], data["seq_lens"], data["k_scale"], data["v_scale"], op, lse,
        qk_scale, RMS_EPS, g, page, DHINT, pad)
    if page == 1 and batch == 16 and NUMSTACK["STK_DFR"]:
        _D.dorder_run(pt, data["seq_lens"], ordered, g, pad, shift)
    out = torch.empty((batch, 1024), dtype=torch.bfloat16, device=device)
    if DECODE_FIXED_MERGE and batch in (16, 32):
        _D.dmerge_run(op, lse, data["seq_lens"], qkv, data["cache_loc"], k_cache, v_cache,
                      data["k_scale"], data["v_scale"], out, qk_scale * LOG2E, RMS_EPS, g, pad,
                      DECODE_MERGE_GROUPS[batch] if isinstance(DECODE_MERGE_GROUPS, dict) else DECODE_MERGE_GROUPS)
        return out.view(batch, 1, 1024)
    sc = min(512, triton.next_power_of_2(g // batch + 2))
    _dmerge[(batch, 16)](op, lse, data["seq_lens"], qkv, data["cache_loc"], k_cache, v_cache, data["k_scale"],
                         data["v_scale"], out, qk_scale * LOG2E, RMS_EPS, g, BATCH=batch,
                         BP=triton.next_power_of_2(batch), SC=sc, HINT=DHINT > 0, PAD=pad, num_warps=max(2, min(8, sc // 32)),
                         launch_pdl=True)
    return out.view(batch, 1, 1024)


# Extension builds. Every kernel family registers one unit (its load_inline arguments); all units then compile as at
# most two extensions, split by --use_fast_math, the one nvcc flag that cannot vary per file. Each unit's CUDA
# source is its own translation unit in its own namespace and includes no torch header, and each extension has one
# pybind translation unit with the full torch headers. Parsing torch/extension.h costs about 20 s of one core per
# translation unit, so the layer's 19 extensions spent most of their compile time on it.
_UNITS = []
_UNITS_BUILD = []
# Kernel sources that take torch tensors see this pointer view instead of torch's headers; the pybind translation
# unit converts each tensor argument and supplies the current stream.
_TENSOR_VIEW = """#include <cstdint>
#include <stdexcept>
#include <cuda_runtime.h>
#ifndef TENSOR_VIEW_H
#define TENSOR_VIEW_H
struct TView {
  void* p;
  int64_t n, d, sz[8], st[8];
  void* data_ptr() const { return p; }
  template <class T> T* data_ptr() const { return static_cast<T*>(p); }
  int64_t numel() const { return n; }
  int64_t dim() const { return d; }
  int64_t size(int64_t i) const { return sz[i < 0 ? i + d : i]; }
  int64_t stride(int64_t i) const { return st[i < 0 ? i + d : i]; }
};
cudaStream_t cur_stream();
const cudaDeviceProp* dev_props();
#endif
"""
_TENSOR_KERNEL = """namespace torch { using Tensor = TView; }
namespace at { struct BFloat16; namespace cuda {
inline cudaStream_t getCurrentCUDAStream() { return cur_stream(); }
inline const cudaDeviceProp* getCurrentDeviceProperties() { return dev_props(); }
} }
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw std::runtime_error("check failed: " #cond); } while (0)
"""
_TENSOR_BIND = """inline TView tview(const at::Tensor& t) {
  TView v;
  v.p = t.data_ptr();
  v.n = t.numel();
  v.d = t.dim();
  for (int64_t i = 0; i < v.d; ++i) { v.sz[i] = t.size(i); v.st[i] = t.stride(i); }
  return v;
}
cudaStream_t cur_stream() { return at::cuda::getCurrentCUDAStream(); }
const cudaDeviceProp* dev_props() { return at::cuda::getCurrentDeviceProperties(); }
"""


class _UnitFn:
    """One extension function; a call waits for prepare()'s build."""

    def __init__(self, unit, fn):
        self.unit, self.fn, self.f = unit, fn, None

    def __call__(self, *args, **kwargs):
        if self.f is None:
            _UNITS_BUILD[0].result()
            self.f = getattr(self.unit["ext"], self.unit["tag"] + "__" + self.fn)
        return self.f(*args, **kwargs)


class _UnitModule:
    def __init__(self, unit):
        self._unit = unit

    def __getattr__(self, fn):
        if fn.startswith("__"):
            raise AttributeError(fn)
        return _UnitFn(self._unit, fn)


def _unit(name, cpp_sources, cuda_sources=None, functions=(), extra_cflags=None, extra_cuda_cflags=None,
          extra_ldflags=None, with_cuda=None, verbose=False):
    name = "o50f2_" + name
    flags = list(extra_cuda_cflags or []) + [f"-D{k}={v}" for k, v in NUMSTACK.items()]
    unit = {"tag": name, "cpp": cpp_sources if isinstance(cpp_sources, str) else "\n".join(cpp_sources),
            "cuda": cuda_sources if isinstance(cuda_sources, str) or cuda_sources is None else "\n".join(cuda_sources),
            "functions": list(functions), "defines": [f[2:].replace("=", " ", 1) for f in flags if f.startswith("-D")],
            "fast": "--use_fast_math" in flags, "ldflags": list(extra_ldflags or [])}
    _UNITS.append(unit)
    return _UnitModule(unit)


def _split_includes(text):
    includes, body = [], []
    for line in text.split("\n"):
        (includes if line.lstrip().startswith("#include") else body).append(line)
    return includes, "\n".join(body)


def _tensor_api(unit):
    return unit["cuda"] is not None and "torch::Tensor" in unit["cuda"]


def _unit_cuda(unit):
    includes, body = _split_includes(unit["cuda"])
    keep = [i for i in dict.fromkeys(includes) if "torch/" not in i and "ATen/" not in i]
    return ("\n".join(f"#define {d}" for d in unit["defines"]) + "\n#include <cuda.h>\n#include <cuda_runtime.h>\n"
            + "\n".join(keep) + "\n" + (_TENSOR_VIEW + _TENSOR_KERNEL if _tensor_api(unit) else "")
            + f"namespace {unit['tag']} {{\n{body}\n}}  // namespace {unit['tag']}\n")


def _adapters(decls):
    """Each declaration of a function taking torch tensors becomes the kernel source's TView overload plus a
    torch-signature adapter that converts its tensor arguments; also returns each adapter's function pointer type,
    which picks it out of the overload pair for pybind."""
    out, sigs = [], {}
    for ret, fn, params in re.findall(r"([\w:]+)\s+(\w+)\s*\(([^)]*)\)\s*;", decls):
        plist = [p.strip() for p in params.split(",") if p.strip()]
        if "torch::Tensor" not in params:
            out.append(f"{ret} {fn}({params});")
            continue
        args = ", ".join(f"tview({p.split()[-1]})" if p.split()[0] == "torch::Tensor" else p.split()[-1] for p in plist)
        out.append(f"{ret} {fn}({params.replace('torch::Tensor', 'TView')});\n"
                   f"{ret} {fn}({params}) {{ return {fn}({args}); }}")
        sigs[fn] = f"{ret} (*)({', '.join(p.rsplit(None, 1)[0] for p in plist)})"
    return "\n".join(out), sigs


def _unit_write(path, text):
    if os.path.exists(path):
        with open(path) as f:
            if f.read() == text:
                return
    with open(path, "w") as f:
        f.write(text)


def _build_group(name, units, fast):
    build_dir = _get_build_directory(name, False)
    sources, includes, sections, defs = [], [], [], []
    for unit in units:
        if unit["cuda"] is not None:
            path = os.path.join(build_dir, f"{unit['tag']}.cu")
            _unit_write(path, _unit_cuda(unit))
            sources.append(path)
        inc, body = _split_includes(unit["cpp"])
        includes += [i for i in inc if "torch/extension.h" not in i]
        sigs = {}
        if _tensor_api(unit):
            body, sigs = _adapters(body)
        sections.append("\n".join(f"#define {d}" for d in unit["defines"]) + f"\nnamespace {unit['tag']} {{\n{body}\n}}\n"
                        + "\n".join(f"#undef {d.split()[0]}" for d in unit["defines"]))
        defs += [f'm.def("{unit["tag"]}__{fn}", torch::wrap_pybind_function('
                 + (f'static_cast<{sigs[fn]}>(&{unit["tag"]}::{fn})' if fn in sigs else f'{unit["tag"]}::{fn}') + f'), "{fn}");'
                 for fn in unit["functions"]]
    binding = ("#include <torch/csrc/utils/pybind.h>\n#include <torch/csrc/Exceptions.h>\n#include <ATen/cuda/CUDAContext.h>\nnamespace torch { using Tensor = at::Tensor; }\n" + "\n".join(dict.fromkeys(includes))
               + "\n" + _TENSOR_VIEW + _TENSOR_BIND + "\n".join(sections)
               + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + "\n".join(defs) + "\n}\n")
    path = os.path.join(build_dir, "binding.cpp")
    _unit_write(path, binding)
    ext = load(name=name, sources=[path] + sources, extra_cflags=["-O0", "-std=c++20"],
               extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
               + (["--use_fast_math"] if fast else []),
               extra_ldflags=sorted({f for u in units for f in u["ldflags"]}), build_directory=build_dir)
    for unit in units:
        unit["ext"] = ext


def _build_units():
    groups = [(f"o50f2_attention_v48_{tag}", [u for u in _UNITS if u["fast"] == fast], fast)
              for tag, fast in (("fast", True), ("precise", False))]
    groups = [g for g in groups if g[1]]
    with ThreadPoolExecutor(len(groups)) as pool:
        for f in [pool.submit(_build_group, *g) for g in groups]:
            f.result()


HEAD_FULLC_SRC = r"""
// PDL launch flag, set once from the Python PDL constant.
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
// Cluster scheduling policy preference (0 default, 1 spread, 2 load balancing), set from the Python routing table
// before each cluster launch.
static int g_cpol = 0;
void set_cpol(int64_t p) { g_cpol = (int)p; }
__host__ inline void add_cpol(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
    if (g_cpol == 0) return;
    attr[cfg.numAttrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attr[cfg.numAttrs].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)g_cpol;
    cfg.numAttrs += 1;
}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <math_constants.h>

namespace g101f {

__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Two E4M3 bytes (low byte first) to f16x2 (low half first); exact.
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t pair) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xffffu), __NV_E4M3);
    return (uint32_t)h.x | ((uint32_t)h.y << 16);
}

__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
    return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

// 128-byte rows in shared memory, 16-byte chunks XOR-swizzled by row so ldmatrix and cp.async are conflict-free.
__device__ __forceinline__ int swz(int row, int byte) {
    return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15);
}

__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

__device__ __forceinline__ void push4(uint32_t raddr, float4 v, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 ::"r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

__device__ __forceinline__ void push2(uint32_t raddr, float a, float b, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                 ::"r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}

template <int L, int C>
struct Shape {
    static constexpr int W = 2048;
    static constexpr int ROWS = L * 16;                    // query rows: token * 16 + head
    static constexpr int PER = (W - 1 + L + C - 1) / C;    // most keys one rank attends
    static constexpr int NROW = (PER + 31) / 32 * 32;
    static constexpr int RPR = ROWS / C;                   // output rows each rank merges
    static constexpr int RECV = RPR * C;                   // (row, source rank) records each rank receives
    // Shared memory: K rows, V rows (fp8, swizzled), fp8 queries, received partials (o, then (m, l)), decode
    // slice maxima and sums, mbarrier.
    static constexpr int OFF_V = NROW * 128;
    static constexpr int OFF_Q = 2 * NROW * 128;
    static constexpr int OFF_RO = OFF_Q + ROWS * 64;
    static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
    static constexpr int OFF_MX = OFF_RML + RECV * 8;
    static constexpr int OFF_BAR = OFF_MX + 2 * 4 * 16 * 4;
    static constexpr int SMEM = OFF_BAR + 16;
};

template <int L, int C>
__global__ void __launch_bounds__(256, 1) slide_cluster_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, float qk_scale) {
    using S = Shape<L, C>;
    constexpr int W = S::W, ROWS = S::ROWS, RPR = S::RPR;
    constexpr int NIT = (S::PER + 31) / 32;
    constexpr int JOBS = ROWS + 4 * L;
    constexpr int JIT = (JOBS + 31) / 32;
    constexpr int GIT = (RPR + 15) / 16;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ks = smem;
    uint8_t* Vs = smem + S::OFF_V;
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
    float* Sl = Mx + 64;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int rank = blockIdx.x % C;
    const int b = blockIdx.x / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    const bool last = rank == C - 1;

    // Prologue: the page-table chain starts first; every other load is independent of it.
    const int seq = __ldg(seq_lens + b);
    const int ncached = min(seq, W - 1);
    const int per = (ncached + L + C - 1) / C;
    const int lo = min(rank * per, ncached);
    const int hi = last ? ncached : min((rank + 1) * per, ncached);
    const int n_c = hi - lo;
    const int c0 = seq - ncached + lo;
    const int n = n_c + (last ? L : 0);
    const int* pt = page_table + (int64_t)b * pts + c0;
    int pg[NIT];
#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int row = (tid >> 3) + 32 * it;
        pg[it] = row < n_c ? __ldg(pt + row) : 0;
    }

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
    const int njobs = last ? JOBS : ROWS;
    uint4 raw[JIT];
    int64_t loc[JIT];
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        int tok, col;
        if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
        else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
        else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < njobs) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
            if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }
    uint2 graw[GIT];
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const int R = rank + C * slot;
        graw[it] = make_uint2(0, 0);
        if (slot < RPR)
            graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
    }

    // Each rank receives RECV (row, source) records of 64 floats plus (m, l) through st.async on its mbarrier.
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RECV * 264));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int row = (tid >> 3) + 32 * it;
        if (row < n_c) {
            const int64_t src = (int64_t)pg[it] * 128 + part * 16;
            const uint32_t off = row * 128 + ((part ^ (row & 7)) << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
        }
    }
    asm volatile("cp.async.commit_group;\n" ::);

    // Padding rows of the last key tile are zeroed so masked keys never multiply a NaN byte.
    for (int i = tid; i < (((n + 31) & ~31) - n) * 8; i += 256) {
        const int row = n + (i >> 3);
        *reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
    }

    // Per-head rmsnorm, interleaved RoPE at seq + token, E4M3 rounding: queries to Qs; on the last rank the new
    // keys and values to the cache and to this rank's key rows. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = (tid >> 3) + 32 * it;
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        const bool is_v = job >= ROWS + 2 * L;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (job >= njobs) continue;
        int tok;
        if (job < ROWS) tok = job >> 4;
        else if (!is_v) tok = (job - ROWS) >> 1;
        else tok = (job - ROWS - 2 * L) >> 1;
        float mul = vinv;
        if (!is_v) {
            const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
            const float pos = (float)(seq + tok);
            const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // The angle is rounded to fp32 exactly as the reference forms it; two-constant Cody-Waite reduction
                // keeps the fast sin/cos accurate at positions near 1e5 radians.
                const float ang = pos * iv[i];
                const float k = rintf(ang * 0.15915494309189535f);
                const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
                const float s = __sinf(red), c = __cosf(red);
                const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
                x[2 * i] = e * c - o * s;
                x[2 * i + 1] = e * s + o * c;
            }
            mul = job < ROWS ? 1.0f : kinv;
        }
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        if (job < ROWS) {
            *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
        } else {
            const int h = (job - ROWS) & 1;
            uint8_t* cache = is_v ? vc : kc;
            uint8_t* rows = is_v ? Vs : Ks;
            *reinterpret_cast<uint2*>(cache + loc[it] * 128 + h * 64 + part * 8) = q8;
            *reinterpret_cast<uint2*>(rows + swz(n_c + tok, h * 64 + part * 8)) = q8;
        }
    }
    __syncthreads();

    // Warp roles. Decode: KV head h, key tiles s, s + 4, ... (four key slices per head, merged in shared memory).
    // Verify: KV head h, query m-tile mt (tokens 2mt and 2mt + 1, eight heads each) over every key tile.
    // Both products run as m16n8k16 f16 MMAs with exact E4M3 -> f16 operands and FP32 accumulation. QK's k
    // index is permuted so a k-step's B fragment is one ldmatrix register: virtual k 2t + e <-> dim 4t + e and
    // 2t + 8 + e <-> dim 4t + 2 + e within each 16-dim chunk. PV's V^T fragments come from ldmatrix.trans
    // on byte pairs, so n-tile (c, par) holds dims 16c + 2n + par.
    constexpr int SL = L == 1 ? 4 : 1;
    const int h = warp & 1;
    const int s = L == 1 ? warp >> 1 : 0;
    const int mt = L == 1 ? 0 : warp >> 1;
    const float scale = qk_scale * ksc;
    const int R0 = L == 1 ? h * 8 + g : (2 * mt) * 16 + h * 8 + g;
    const int R1 = R0 + 16;
    uint32_t qf[4][4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(Qs + (L == 1 ? R0 : R1) * 64);
#pragma unroll
        for (int kc = 0; kc < 4; kc++) {
            const uint32_t w0 = q0[kc * 4 + t], w1 = L == 1 ? 0u : q1[kc * 4 + t];
            qf[kc][0] = e4m3x2_to_h2(w0);
            qf[kc][1] = e4m3x2_to_h2(w1);
            qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
            qf[kc][3] = e4m3x2_to_h2(w1 >> 16);
        }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t koff = sbase + lr * 128 + (((h * 4 + li) ^ lr) << 4);
    const uint32_t voff = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + (li >> 1)) ^ lr) << 4);
    const uint32_t voff2 = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][2][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int par = 0; par < 2; par++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[c][par][e] = 0.f;
    // Keys at positions c0 + idx in steps of 32; a step needs masks only at the window's edges or the rank's end.
    // m is kept in scaled log2 units; the scale is folded into the exponent's FMA.
    const int jmax = L - 1;
    const int nstep = (n + 31) >> 5;
    auto step = [&](const int kr, auto masked) {
        uint32_t kq[4][4], vq[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) ldsm4(kq[nt], koff + (kr + nt * 8) * 128);
        ldsm4t(vq[0], voff + kr * 128);
        ldsm4t(vq[1], voff2 + kr * 128);
        ldsm4t(vq[2], voff + (kr + 16) * 128);
        ldsm4t(vq[3], voff2 + (kr + 16) * 128);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) sc[nt][e] = 0.f;
#pragma unroll
            for (int kc = 0; kc < 4; kc++)
                mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
        }
        constexpr int HALVES = L == 1 ? 1 : 2;
#pragma unroll
        for (int half = 0; half < HALVES; half++) {
            const int p = seq + (L == 1 ? 0 : 2 * mt + half);
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float v = sc[nt][half * 2 + e];
                    if constexpr (decltype(masked)::value) {
                        const int idx = kr + nt * 8 + 2 * t + e;
                        const int kpos = c0 + idx;
                        v = (idx < n && kpos <= p && kpos > p - W) ? v : -INFINITY;
                        sc[nt][half * 2 + e] = v;
                    }
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(m[half], mx * scale);
            const float alpha = exp2f(m[half] - mnew);
            m[half] = mnew;
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float pe = exp2f(fmaf(sc[nt][half * 2 + e], scale, -mnew));
                    sc[nt][half * 2 + e] = pe;
                    sum += pe;
                }
            l[half] = l[half] * alpha + sum;
#pragma unroll
            for (int c = 0; c < 4; c++)
#pragma unroll
                for (int par = 0; par < 2; par++) {
                    o[c][par][half * 2] *= alpha;
                    o[c][par][half * 2 + 1] *= alpha;
                }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), L == 1 ? 0u : pack_h2(sc[2 * ks][2], sc[2 * ks][3]),
                                    pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]),
                                    L == 1 ? 0u : pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3])};
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
                for (int par = 0; par < 2; par++) {
                    const uint32_t sel = par ? 0x31u : 0x20u;
                    mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
                }
            }
        }
    };
    for (int tt = s; tt < nstep; tt += SL) {
        const int kr = tt * 32;
        if (kr + 32 <= n && c0 + kr > seq + jmax - W && c0 + kr + 31 <= seq) step(kr, std::false_type{});
        else step(kr, std::true_type{});
    }
#pragma unroll
    for (int half = 0; half < 2; half++) {
        l[half] += __shfl_xor_sync(0xffffffffu, l[half], 1);
        l[half] += __shfl_xor_sync(0xffffffffu, l[half], 2);
    }

    // Partials go to the rank that owns each row: row R to rank R % C, record (R / C) * C + this rank.
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (L == 1) {
        // Four key slices per head share a max; their rescaled sums meet in shared memory (over the K rows).
        float* Sb = reinterpret_cast<float*>(Ks);
        if (t == 0) Mx[s * 16 + R0] = m[0];
        __syncthreads();
        const float M = fmaxf(fmaxf(Mx[R0], Mx[16 + R0]), fmaxf(Mx[32 + R0], Mx[48 + R0]));
        const float f = exp2f(m[0] - M);
#pragma unroll
        for (int c = 0; c < 4; c++)
            *reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + 16 * c + 4 * t) =
                make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
        if (t == 0) Sl[s * 16 + R0] = l[0] * f;
        __syncthreads();
        const int R = tid >> 4, q = tid & 15;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + 4 * q);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        const int owner = R % C, rec = (R / C) * C + rank;
        const uint32_t rbar = mapa(bar, owner);
        push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
        if (q == 0) {
            const float Mr = fmaxf(fmaxf(Mx[R], Mx[16 + R]), fmaxf(Mx[32 + R], Mx[48 + R]));
            push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, Sl[R] + Sl[16 + R] + Sl[32 + R] + Sl[48 + R], rbar);
        }
    } else {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const int R = half ? R1 : R0;
            const int owner = R % C, rec = (R / C) * C + rank;
            const uint32_t rbar = mapa(bar, owner);
            const uint32_t ro = mapa(sbase + S::OFF_RO + (rec * 64 + 4 * t) * 4, owner);
#pragma unroll
            for (int c = 0; c < 4; c++)
                push4(ro + 64 * c, make_float4(o[c][0][half * 2], o[c][1][half * 2], o[c][0][half * 2 + 1],
                                               o[c][1][half * 2 + 1]), rbar);
            if (t == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), m[half], l[half], rbar);
        }
    }

    // Wait for every record addressed to this rank, then merge, rmsnorm and gate. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + 16 * it;
        const bool valid = slot < RPR;
        const int sv = valid ? slot : 0;
        const int R = rank + C * sv;
        float2 ml[C];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < C; c++) {
            ml[c] = Rml[sv * C + c];
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; c++) {
            const float w = exp2f(ml[c].x - M);
            ls += w * ml[c].y;
            const float4 v = *reinterpret_cast<const float4*>(Ro + (sv * C + c) * 64 + 4 * qd);
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
        const float sa = vsc / ls;
        const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
        float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
        const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
        const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
        if (valid) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
        }
    }
}

template <int L, int C>
void launch_slide(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
                  void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
                  int batch, cudaStream_t stream) {
    constexpr int SMEM = Shape<L, C>::SMEM;
    auto kern = slide_cluster_kernel<L, C>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * C, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
                                         (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("slide_cluster launch failed: ") + cudaGetErrorString(err));
    }
}

#define INST(L, C) template void launch_slide<L, C>(const void*, const int*, const int*, int, const float*, void*, void*, \
    const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);

// Full layers at small batch: request b is G CTAs (G / C clusters of C), CTA g holding its whole slice of cached
// keys in shared memory, issued at once. Each cluster merges its ranks through st.async into one unnormalized
// partial per query row; a PDL-chained Triton launch merges the G / C partials and applies the gated norm.
// Tile engine for L 8 from evo_g2_0_sliding-verify-wgmma-cluster.py: descriptors, wgmma, V convert, f16x2 softmax.
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void wgmma_e4m3(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, %32, %33, p, 1, 1;\n}\n"
               : QCONS : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_f16_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void qk(float* s, uint32_t q_lo, uint32_t k_lo) {
  wg_fence();
  wgmma_e4m3(s, desc(q_lo), desc(k_lo), 0);
  wgmma_e4m3(s, desc(q_lo + 2), desc(k_lo + 2), 1);
  wg_commit();
}
__device__ __forceinline__ void v_to_f16(uint32_t vt, uint32_t vst, int h, int t) {
  const int r = t & 63, sw = r & 7;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int ci = (t >> 6) + 2 * k;
    uint32_t x0, x1, x2, x3;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                 : "r"(vst + r * 128 + (((4 * h + ci) ^ sw) << 4)));
    uint32_t y[8];
    asm("{\n.reg .b16 a, b, c, d, e, f, g, h;\n"
        "mov.b32 {a, b}, %8;\nmov.b32 {c, d}, %9;\nmov.b32 {e, f}, %10;\nmov.b32 {g, h}, %11;\n"
        "cvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\ncvt.rn.f16x2.e4m3x2 %2, c;\ncvt.rn.f16x2.e4m3x2 %3, d;\n"
        "cvt.rn.f16x2.e4m3x2 %4, e;\ncvt.rn.f16x2.e4m3x2 %5, f;\ncvt.rn.f16x2.e4m3x2 %6, g;\ncvt.rn.f16x2.e4m3x2 %7, h;\n}"
        : "=r"(y[0]), "=r"(y[1]), "=r"(y[2]), "=r"(y[3]), "=r"(y[4]), "=r"(y[5]), "=r"(y[6]), "=r"(y[7])
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3));
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci) ^ sw) << 4)),
                 "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci + 1) ^ sw) << 4)),
                 "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
  }
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float2 sum_f16x2(uint32_t x) {
  return __half22float2(*reinterpret_cast<__half2*>(&x));
}
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void exp_pack(const float* x, uint32_t* p, uint32_t* hs) {
  hs[0] = hs[1] = 0;
#pragma unroll
  for (int g = 0; g < 8; ++g)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      p[2 * g + k] = pack_f16x2(exp2f(x[4 * g + 2 * k]), exp2f(x[4 * g + 2 * k + 1]));
      hs[k] = hadd2(hs[k], p[2 * g + k]);
    }
}
// s is an m64n64 accumulator: s[4g + 2k + e] is row warp*16 + lane/4 + 8k, column 8g + 2(lane%4) + e.
// P = 2^(s * sl + nb) against a per-row reference nb; a row moves its reference to its max (rescaling o and l)
// only when the tile max exceeds it by more than 8 or the tile is forced, so P stays at most 256 in f16.
__device__ __forceinline__ void softmax_f16x2(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
                                              float sl, bool force) {
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
    float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
    float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
    float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
    mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
    mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
    mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
  }
  if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool vis = mx[k] != -INFINITY;
      const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
      const float alpha = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
      l[k] *= alpha;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d;
        o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
      }
    }
  }
  uint32_t hs[2];
  exp_pack(s, p, hs);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float2 f = sum_f16x2(hs[k]);
    l[k] += f.x + f.y;
  }
}
// v_lo: descriptor low word of a 128B-swizzled f16 tile [64 keys][64 d], wgmma B MN-major (trans-b).
__device__ __forceinline__ void pv(float* o, const uint32_t* p, uint32_t v_lo) {
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
  wg_commit();
}

TCL8_BLOCK


__device__ __forceinline__ void qk_head(float* s, uint32_t q, uint32_t k) {
    const uint64_t high = uint64_t(32u | (2u << 30)) << 32;
    wg_fence();
    wgmma_e4m3(s, high | q, high | k, 0);
    wgmma_e4m3(s, high | (q + 2), high | (k + 2), 1);
    wg_commit();
}
__device__ __forceinline__ void head_s16_pack(uint32_t* s16, const float* f) {
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t r;
            asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(f[4 * g + 2 * k + 1]), "f"(f[4 * g + 2 * k]));
            s16[2 * g + k] = r;
        }
}

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
struct FShape {
    static constexpr bool HEAD = L == 8 && C == 2 && NMAX == 768 && LOOP == 4 && PUSH == 1;
    static constexpr int RB = HEAD ? 64 : 128;
    static constexpr bool M63_DIRECT_GLOBAL = L == 8 && C == 2 && NMAX == 768 && LOOP == 4 && PUSH == 1;
    static constexpr int ROWS = L * 16;                    // query rows: token * 16 + head
    static constexpr int TILE = L == 1 ? 32 : 64;          // keys per step: mma.sync 32, wgmma 64
    static constexpr int NROW = NMAX;                      // at most NMAX - L cached keys plus L new ones
    static constexpr int NTH = L == 1 || HEAD ? 256 : 512;         // L 8: two warpgroups per KV head, alternate tiles
    static constexpr int MINB = (L == 1 && NMAX <= 384) || HEAD ? 2 : 1;  // CTAs per SM
    static constexpr int SRC = C;                          // records per row at its owner
    static constexpr int RECV = ROWS;
    // L 8 per-warpgroup V tiles: LOOP 0 one f16 tile, else two E4M3 V^T tiles (TCL8).
    static constexpr int VH = L == 1 ? 0 : LOOP == 0 ? 4 * 8192 : (HEAD ? 2 : 4) * 2 * TCL8_VT;
    // When the separate receive buffers would not fit, they sit over the K rows behind a cluster barrier.
    static constexpr bool OVL = 2 * NROW * 128 + ROWS * 64 + 544 + RECV * 264 + 1024 + VH > (MINB == 2 ? 113 : 226) * 1024;
    // Head route: first-wave pairs hold NMAX cached keys and second-wave pairs NMAX2; each warpgroup keeps RING of its
    // 64-key tiles in shared memory (tile k in slot k % RING), so the K and V regions hold SROW rows.
    static constexpr int NMAX2 = HEAD ? 512 : NMAX;
    static constexpr int RING = HEAD ? 3 : 0;
    static constexpr int SROW = HEAD ? 2 * RING * 64 : NROW;
    static constexpr int OFF_V = SROW * RB;
    static constexpr int OFF_Q = 2 * SROW * RB;
    static constexpr int OFF_MX = OFF_Q + (HEAD ? ROWS / 2 : ROWS) * 64;
    static constexpr int OFF_BAR = OFF_MX + 2 * 4 * 16 * 4;
    static constexpr int OFF_RO = OVL ? 0 : OFF_BAR + 16;
    static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
    static constexpr int END = HEAD ? OFF_BAR + 16 : OVL ? OFF_BAR + 16 : OFF_RML + RECV * 8;
    static constexpr int OFF_VH = (END + 1023) / 1024 * 1024;
    // LA 0: every tile issued in the prologue. 1 <= LA < 100: tiles k < LA issued in the prologue and tile k + LA
    // when tile k is awaited, from page-table entries kept in shared memory at OFF_PG. LA > 100: tiles k < LA - 100
    // in the prologue, the rest in one burst after the prologue barrier.
    static constexpr bool TRICKLE = L == 8 && LA > 0 && LA < 100;
    static constexpr int NT0 = L == 8 && LA > 0 ? (LA < 100 ? LA : LA - 100) : 1 << 20;
    static constexpr int OFF_PG = OFF_VH + VH;
    static constexpr int SMEM = OFF_PG + (L == 1 ? NROW * 4 : 0) + (TRICKLE ? 128 * ((NROW / 64 + 1) / 2) * 4 : 0);
    // L 8: the two warpgroups per head stage their partials [2][128 rows][68] and (m, l) over K and V after compute.
    static constexpr int OFF_ST = 72 * 1024;
    static_assert(HEAD || L == 1 || (OFF_ST + 2 * 128 * 68 * 4 + 2 * 128 * 8 <= OFF_Q && (!OVL || OFF_RML + RECV * 8 <= OFF_ST)),
                  "staging overlaps");
    static_assert(HEAD || !OVL || OFF_RML + RECV * 8 <= OFF_V, "receive buffers exceed the K rows");
    // PUSH: each rank receives [source][slot] records of 64 f16 (o / l) at OFF_RO and (m, l) at OFF_BML by bulk copy;
    // warpgroup pair slice 1 hands its registers to slice 0 through OFF_X, and slice 0 stages the combined rows by
    // owner in the V tiles.
    static constexpr int OFF_BML = OFF_RO + ROWS * 128;
    static constexpr int OFF_X = HEAD ? 0 : OFF_ST;
    static constexpr int RBYTES = L == 8 && PUSH ? ROWS * 136 : RECV * 264;
    static_assert(HEAD || L == 1 || !PUSH || (OFF_BML + ROWS * 8 <= OFF_X && OFF_X + 256 * 36 * 4 <= OFF_Q && ROWS * 136 <= VH),
                  "bulk push buffers overlap");
    static_assert(SMEM <= 232448, "shared memory");
    // L 8: cluster partials as normalized f16 for the CUDA merge.
    static constexpr bool H16 = L == 8;
};

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
__global__ void __launch_bounds__(FShape<L, C, NMAX, LOOP, PUSH, LA>::NTH, FShape<L, C, NMAX, LOOP, PUSH, LA>::MINB) full_cluster_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int64_t* __restrict__ cache_loc,
    const float* __restrict__ ksp, const float* __restrict__ vsp, float* __restrict__ po, float2* __restrict__ pml,
    float qk_scale, int runtime_G, int P) {
    constexpr int G = 256;
    using S = FShape<L, C, NMAX, LOOP, PUSH, LA>;
    constexpr int ROWS = S::ROWS, RPR = ROWS / C, NROW = S::NROW, TILE = S::TILE, NTH = S::NTH, SRC = S::SRC;
    constexpr int QR = S::HEAD ? ROWS / 2 : ROWS;
    constexpr int JOBS = QR + (S::HEAD ? 2 : 4) * L;
    constexpr int QLANES = S::HEAD ? 4 : 8;
    constexpr int JIT = (JOBS + NTH / QLANES - 1) / (NTH / QLANES);
    constexpr int GIT = (RPR + NTH / 16 - 1) / (NTH / 16);
    // Tiles per streaming unit: L 1 a warp takes every fourth 32-key tile, L 8 a warpgroup every second 64-key tile.
    constexpr int NTU = L == 1 ? (NROW / 32 + 3) / 4 : (NROW / 64 + 1) / 2;
    constexpr int PGU = 4 * NTU;                           // L 1: 4 rows per lane per tile; L 8: 2 per thread per tile
    // L 1: tiles in flight per warp slice; LA 0 keeps one, LA > 0 issues LA tiles in the prologue and tile k + LA
    // when tile k is awaited (LA at least NTU issues the whole slice up front).
    constexpr int LAH = L == 1 && LA > 0 ? (LA < NTU ? LA : NTU) : 1;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* Ks = smem;
    uint8_t* Vs = smem + S::OFF_V;
    uint8_t* Qs = smem + S::OFF_Q;
    float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
    float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
    float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
    float* Sl = Mx + 64;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t bar = sbase + S::OFF_BAR;

    const int b = 0, gi = blockIdx.x;
    const int rank = gi % C, cl = gi / C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int part = tid & 7;
    // Compute unit: L 1 warp (h, s) = (warp & 1, warp >> 1); L 8 warpgroup (h, s) = (wg & 1, wg >> 1). The two
    // heads' units of slice s (a warp pair or a warpgroup pair) stream that slice's whole 128-byte rows.
    const int h = S::HEAD ? rank : L == 1 ? warp & 1 : (tid >> 7) & 1;
    const int s = S::HEAD ? tid >> 7 : L == 1 ? warp >> 1 : tid >> 8;
    const int pt8 = L == 1 ? tid & 63 : tid & 255;
    // L 8: each warpgroup streams its own head's 64-byte halves of its slice's rows (4 chunks of 16 B per row,
    // two rows per thread per tile), so a tile's landing is the warpgroup's own business.
    const int lr8 = L == 1 ? (pt8 >> 3) : (tid & 127) >> 2;

    // CTA gi holds cached keys [gi * P, gi * P + P), P from shapes only, so the page-table loads need no seq_lens:
    // seq_lens and the page table, then every K and V row of the slice, are two dependent round trips.
    const bool owns_new = S::HEAD ? (gi >= G - 2) : false;
    // Head route: P is the number of first-wave pairs (half the SM count); pair pi < P holds NMAX keys, later pairs NMAX2.
    const int pi = gi / 2;
    const int c0 = S::HEAD ? (pi < P ? pi * NMAX : P * NMAX + (pi - P) * S::NMAX2) : gi * P;
    const int plen = S::HEAD ? (pi < P ? NMAX : S::NMAX2) : P;
    const int* pt = page_table + (int64_t)b * pts + c0;
    const int pmax = (S::HEAD && owns_new) ? 0 : min(plen, pts - c0);
    int pg[PGU];
#pragma unroll
    for (int k = 0; k < NTU; k++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int row = L == 1 ? 32 * (s + 4 * k) + (pt8 >> 3) + 8 * e : 64 * (s + 2 * k) + lr8 + 32 * (e & 1);
            pg[4 * k + e] = (L == 1 || e < 2) && row < pmax ? __ldg(pt + row) : 0;
        }
    const int seq = __ldg(seq_lens + b);

    const float ksc = __ldg(ksp), vsc = __ldg(vsp);
    uint4 raw[JIT], raw_hi[JIT];
    const int qpart = tid & (QLANES - 1);
    int64_t loc[JIT];
    // PDL: the code above reads only the page table, seq_lens, the scales and cached rows; qkv comes from the
    // previous kernel, so every thread waits for it here and dependents may launch from here on.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = tid / QLANES + NTH / QLANES * it;
        int tok, col;
        if (job < QR) { tok = S::HEAD ? job >> 3 : job >> 4; col = (S::HEAD ? (job & 7) + h * 8 : job & 15) * 64; }
        else if (job < QR + (S::HEAD ? L : 2 * L)) { tok = S::HEAD ? job - QR : (job - ROWS) >> 1; col = 1024 + (S::HEAD ? h : (job - ROWS) & 1) * 64; }
        else { tok = S::HEAD ? job - QR - L : (job - ROWS - 2 * L) >> 1; col = 1152 + (S::HEAD ? h : (job - ROWS) & 1) * 64; }
        raw[it] = make_uint4(0, 0, 0, 0);
        if constexpr (S::HEAD) raw_hi[it] = make_uint4(0, 0, 0, 0);
        loc[it] = 0;
        if (job < JOBS && (!S::HEAD || job < QR || owns_new)) {
            raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + (S::HEAD ? 2 * qpart : part));
            if constexpr (S::HEAD) raw_hi[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + 2 * qpart + 1);
            if (job >= QR) loc[it] = __ldg(cache_loc + b * L + tok);
        }
    }

    if constexpr (!S::M63_DIRECT_GLOBAL) {
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RBYTES));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    }

    // The new keys go to the CTA whose slice ends at seq (the last one when seq = G * P); on the head route the last
    // CTA pair owns them alone, so no cached slice carries the new-key work.
    const int n_c = (S::HEAD && owns_new) ? 0 : max(0, min(plen, seq - c0));
    const bool last = S::HEAD ? owns_new : (gi == min(seq / P, G - 1));
    const int n = n_c + (last ? L : 0);
    // One commit group per tile.
    const int chunk = L == 1 ? pt8 & 7 : 4 * h + (tid & 3);
    auto issue8 = [&](const int k, const int p0, const int p1) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int row = 64 * (s + 2 * k) + lr8 + 32 * e;
            if (row < n_c) {
                const int64_t src = (int64_t)(e ? p1 : p0) * 128 + chunk * 16;
                const uint32_t off = row * S::RB + (((S::HEAD ? chunk & 3 : chunk) ^ (S::HEAD ? (row >> 1) & 3 : row & 7)) << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
            }
        }
    };
    if constexpr (L == 8 && LA > 0) {
        static_assert(!S::HEAD || S::NT0 <= S::RING, "prologue tiles must sit in their own ring slots");
#pragma unroll
        for (int k = 0; k < NTU && k < S::NT0; k++) {
            issue8(k, pg[4 * k], pg[4 * k + 1]);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        if constexpr (S::TRICKLE) {
            int* PG = reinterpret_cast<int*>(smem + S::OFF_PG);
            if ((S::HEAD ? chunk & 3 : chunk) == 0) {
#pragma unroll
                for (int k = S::NT0; k < NTU; k++) {
                    PG[64 * (s + 2 * k) + lr8] = pg[4 * k];
                    PG[64 * (s + 2 * k) + lr8 + 32] = pg[4 * k + 1];
                }
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < NTU; k++) {
            if constexpr (L == 1) { if (k >= LAH) continue; }
#pragma unroll
            for (int e = 0; e < (L == 1 ? 4 : 2); e++) {
                const int row = L == 1 ? 32 * (s + 4 * k) + (pt8 >> 3) + 8 * e : 64 * (s + 2 * k) + lr8 + 32 * e;
                if (row < n_c) {
                    const int64_t src = (int64_t)pg[4 * k + e] * 128 + chunk * 16;
                    const uint32_t off = row * S::RB + (((S::HEAD ? chunk & 3 : chunk) ^ (S::HEAD ? (row >> 1) & 3 : row & 7)) << 4);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        }
    }

    if constexpr (L == 1) {
        if ((S::HEAD ? chunk & 3 : chunk) == 0) {
            int* PG = reinterpret_cast<int*>(smem + S::OFF_PG);
#pragma unroll
            for (int k = LAH; k < NTU; ++k)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = 32 * (s + 4 * k) + (pt8 >> 3) + 8 * e;
                    if (row < NROW) PG[row] = pg[4*k+e];
                }
        }
    }
    // Padding rows of the last key tile are zeroed so masked keys never multiply a NaN byte. On the head route a last
    // tile past the ring's first lap shares its slot with an earlier full tile, whose finite rows stay there (and whose
    // copies may still be landing), so only first-lap tiles are zeroed.
    for (int i = tid; i < (S::HEAD && (n >> 7) >= S::RING ? 0 : ((n + TILE - 1) & ~(TILE - 1)) - n) * (S::RB / 16); i += NTH) {
        const int row = n + i / (S::RB / 16);
        *reinterpret_cast<uint4*>(Ks + row * S::RB + (i % (S::RB / 16)) * 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Vs + row * S::RB + (i % (S::RB / 16)) * 16) = make_uint4(0, 0, 0, 0);
    }

    // Per-head rmsnorm and E4M3 rounding: queries to Qs; on the CTA holding seq the new keys and values to the
    // cache and to this CTA's key rows, which no other CTA reads. Eight lanes per 64-wide row.
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
    const int njobs = last ? JOBS : QR;
#pragma unroll
    for (int it = 0; it < JIT; it++) {
        const int job = tid / QLANES + NTH / QLANES * it;
        if (job >= njobs) continue;
        float x[S::HEAD ? 16 : 8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __bfloat1622float2(hv[i]);
            x[2 * i] = f.x;
            x[2 * i + 1] = f.y;
        }
        if constexpr (S::HEAD) {
            const __nv_bfloat162* hv_hi = reinterpret_cast<const __nv_bfloat162*>(&raw_hi[it]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __bfloat1622float2(hv_hi[i]);
                x[8 + 2 * i] = f.x; x[9 + 2 * i] = f.y;
            }
        }
        const bool is_v = job >= QR + (S::HEAD ? L : 2 * L);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += x[i] * x[i];
        if constexpr (S::HEAD) {
            // Two independent eight-value chains reproduce the former eight-lane reduction.
            float ss_hi = 0.f;
#pragma unroll
            for (int i = 8; i < 16; i++) ss_hi += x[i] * x[i];
            ss += ss_hi;
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if constexpr (!S::HEAD) ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        int tok;
        if (job < QR) tok = S::HEAD ? job >> 3 : job >> 4;
        else if (!is_v) tok = S::HEAD ? job - QR : (job - ROWS) >> 1;
        else tok = S::HEAD ? job - QR - L : (job - ROWS - 2 * L) >> 1;
        const float mul = is_v ? vinv : rsqrtf(ss * (1.0f / 64.0f) + 1e-5f) * (job < QR ? 1.0f : kinv);
        uint2 q8;
        q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
        q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
        uint2 q8_hi;
        if constexpr (S::HEAD) {
            q8_hi.x = f2_to_e4m3x2(x[8] * mul, x[9] * mul) | (f2_to_e4m3x2(x[10] * mul, x[11] * mul) << 16);
            q8_hi.y = f2_to_e4m3x2(x[12] * mul, x[13] * mul) | (f2_to_e4m3x2(x[14] * mul, x[15] * mul) << 16);
        }
        if (job < QR) {
            // L 8: a 128B-swizzled [64 rows][128 B] tile, row token * 8 + head % 8, KV head h at byte h * 64.
            if constexpr (L == 1) *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
            else if constexpr (S::HEAD) *reinterpret_cast<uint4*>(Qs + job * 64 + ((qpart ^ ((job >> 1) & 3)) << 4)) = make_uint4(q8.x, q8.y, q8_hi.x, q8_hi.y);
            else *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
        } else {
            const int hh = S::HEAD ? h : (job - ROWS) & 1;
            uint8_t* cache = is_v ? vc : kc;
            uint8_t* rows = is_v ? Vs : Ks;
            if constexpr (S::HEAD) *reinterpret_cast<uint4*>(cache + loc[it] * 128 + hh * 64 + qpart * 16) = make_uint4(q8.x, q8.y, q8_hi.x, q8_hi.y);
            else *reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8;
            if constexpr (S::HEAD) *reinterpret_cast<uint4*>(rows + (n_c+tok) * 64 + ((qpart ^ (((n_c+tok) >> 1) & 3)) << 4)) = make_uint4(q8.x, q8.y, q8_hi.x, q8_hi.y);
            else *reinterpret_cast<uint2*>(rows + swz(n_c + tok, hh * 64 + part * 8)) = q8;
        }
    }
    if constexpr (L == 8 && LOOP != 0) {
        // Rows 64..71 of both V^T tiles of each warpgroup hold E4M3 1.0: PV's columns 64..71 sum each row of P.
        const uint32_t vt = sbase + S::OFF_VH + (tid >> 7) * 2 * TCL8_VT + 4224 + 4 * (tid & 127);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(vt), "r"(0x38383838u) : "memory");
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(vt + TCL8_VT), "r"(0x38383838u) : "memory");
    }
    if constexpr (L == 8) fence_async();
    __syncthreads();
    if constexpr (L == 8 && LA > 100) {
#pragma unroll
        for (int k = S::NT0; k < NTU; k++) {
            issue8(k, pg[4 * k], pg[4 * k + 1]);
            asm volatile("cp.async.commit_group;\n" ::);
        }
    }

    if constexpr (L == 1) {
        // Warp (h, s): KV head h over its own tiles s, s + 4, ...; m16n8k16 f16 MMAs on exact E4M3 -> f16
        // operands with the start file's permuted QK k index and ldmatrix.trans V^T fragments.
        const float scale = qk_scale * ksc;
        const int R0 = h * 8 + g;
        uint32_t qf[4][4];
        {
            const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
#pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                const uint32_t w0 = q0[kc * 4 + t];
                qf[kc][0] = e4m3x2_to_h2(w0);
                qf[kc][1] = 0u;
                qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
                qf[kc][3] = 0u;
            }
        }
        const int lr = lane & 7, li = lane >> 3;
        const uint32_t koff = sbase + lr * 128 + (((h * 4 + li) ^ lr) << 4);
        const uint32_t voff = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + (li >> 1)) ^ lr) << 4);
        const uint32_t voff2 = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
        float m = -1e30f, l = 0.f, o[4][2][4];
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int par = 0; par < 2; par++)
#pragma unroll
                for (int e = 0; e < 4; e++) o[c][par][e] = 0.f;
        auto step = [&](const int kr, auto masked) {
            uint32_t kq[4][4], vq[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) ldsm4(kq[nt], koff + (kr + nt * 8) * 128);
            ldsm4t(vq[0], voff + kr * 128);
            ldsm4t(vq[1], voff2 + kr * 128);
            ldsm4t(vq[2], voff + (kr + 16) * 128);
            ldsm4t(vq[3], voff2 + (kr + 16) * 128);
            float sc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
#pragma unroll
                for (int e = 0; e < 4; e++) sc[nt][e] = 0.f;
#pragma unroll
                for (int kc = 0; kc < 4; kc++)
                    mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
            }
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float v = sc[nt][e];
                    if constexpr (decltype(masked)::value) {
                        v = kr + nt * 8 + 2 * t + e < n ? v : -INFINITY;
                        sc[nt][e] = v;
                    }
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(m, mx * scale);
            const float alpha = exp2f(m - mnew);
            m = mnew;
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float pe = exp2f(fmaf(sc[nt][e], scale, -mnew));
                    sc[nt][e] = pe;
                    sum += pe;
                }
            l = l * alpha + sum;
#pragma unroll
            for (int c = 0; c < 4; c++)
#pragma unroll
                for (int par = 0; par < 2; par++) {
                    o[c][par][0] *= alpha;
                    o[c][par][1] *= alpha;
                }
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), 0u,
                                        pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]), 0u};
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
                    for (int par = 0; par < 2; par++) {
                        const uint32_t sel = par ? 0x31u : 0x20u;
                        mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
                    }
                }
            }
        };
#pragma unroll 1
        for (int k = 0; k < NTU; k++) {
            const int kr = 32 * (s + 4 * k);
            if (kr >= n) break;
            const int kn = k + LAH;
            if (kn < NTU) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = 32 * (s + 4 * kn) + (pt8 >> 3) + 8 * e;
                    if (row < n_c) {
                        const int64_t src = (int64_t)reinterpret_cast<const int*>(smem + S::OFF_PG)[row] * 128 + chunk * 16;
                        const uint32_t off = row * S::RB + (((S::HEAD ? chunk & 3 : chunk) ^ (S::HEAD ? (row >> 1) & 3 : row & 7)) << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + off), "l"(kc + src));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + S::OFF_V + off), "l"(vc + src));
                    }
                }
            }
            asm volatile("cp.async.commit_group;");
            cp_wait<LAH>();
            named_sync(1 + s, 64);
            if (kr + 32 <= n) step(kr, std::false_type{});
            else step(kr, std::true_type{});
        }
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);

        // Four key slices per head share a max; their rescaled sums meet in shared memory (over the K rows).
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        float* Sb = reinterpret_cast<float*>(Ks);
        if (t == 0) Mx[s * 16 + R0] = m;
        __syncthreads();
        const float M = fmaxf(fmaxf(Mx[R0], Mx[16 + R0]), fmaxf(Mx[32 + R0], Mx[48 + R0]));
        const float f = exp2f(m - M);
#pragma unroll
        for (int c = 0; c < 4; c++)
            *reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + 16 * c + 4 * t) =
                make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
        if (t == 0) Sl[s * 16 + R0] = l * f;
        __syncthreads();
        const int R = tid >> 4, q = tid & 15;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + 4 * q);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        const int owner = R % C, rec = (R / C) * SRC + rank;
        const uint32_t rbar = mapa(bar, owner);
        push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
        if (q == 0) {
            const float Mr = fmaxf(fmaxf(Mx[R], Mx[16 + R]), fmaxf(Mx[32 + R], Mx[48 + R]));
            push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, Sl[R] + Sl[16 + R] + Sl[32 + R] + Sl[48 + R], rbar);
        }
    } else {
        const int attend_c0 = (S::HEAD && last) ? seq : c0;
        // Warpgroup (h, s) runs KV head h over tiles s, s + 2, ... in 64-key tiles: S = Q K^T as two e4m3 wgmmas
        // (Q row r is token r / 8, query head 8h + r % 8). LOOP 0: the f16x2 lazy-rescale softmax, V converted to the
        // warpgroup's f16 tile, then O += P V as four f16 wgmmas with P from registers. LOOP 1 + PIPE: the TCL8
        // E4M3 block (P and V^T in E4M3, row sums from the ones columns).
        const int wg = tid >> 7, w = (tid >> 5) & 3;
        const float sl = qk_scale * ksc;
        const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
        // Tile k of this warpgroup has landed once at most NTU - 1 - k of its slice's commit groups are pending.
        auto land = [&](const int k) {
            if constexpr (S::TRICKLE) {
                // Issue tile k + LA (an empty group past the slice), so exactly LA groups are newer than tile k's.
                const int kn = k + LA;
                if (kn < NTU) {
                    const int* PG = reinterpret_cast<const int*>(smem + S::OFF_PG);
                    const int r0 = 64 * (s + 2 * kn) + lr8;
                    issue8(kn, r0 < n_c ? PG[r0] : 0, r0 + 32 < n_c ? PG[r0 + 32] : 0);
                }
                asm volatile("cp.async.commit_group;\n" ::);
                cp_wait<LA>();
            } else {
                [&]<int... K>(std::integer_sequence<int, K...>) { ((NTU - 1 - k == K ? cp_wait<K>() : void()), ...); }(
                    std::make_integer_sequence<int, NTU>{});
            }
            fence_async();
            named_sync(7 + wg, 128);
        };
        float o[LOOP == 0 ? 32 : 36], nb[2] = {0.f, 0.f}, lsum[2];
        int ntiles = 0;
        if constexpr (LOOP == 0) {
            const uint32_t vt = sbase + S::OFF_VH + wg * 8192, v_lo = desc_lo(vt);
            float sacc[32], has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
            uint32_t p[16];
#pragma unroll
            for (int i = 0; i < 32; ++i) o[i] = 0.f;
            auto tile = [&](const int i, auto masked, const bool first) {
                qk(sacc, q_lo, k_lo + i * 512);
                v_to_f16(vt, sbase + S::OFF_V + i * 8192, h, tid & 127);
                fence_async();
                named_sync(3 + wg, 128);
                wg_wait<0>();
                const int kr = 64 * i;
                if constexpr (decltype(masked)::value) {
#pragma unroll
                    for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
                        for (int k = 0; k < 2; ++k)
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int idx = kr + 8 * g8 + 2 * t + e;
                                if (!(idx < n && attend_c0 + idx <= seq + 2 * w + k)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
                            }
                }
                softmax_f16x2(sacc, p, nb, has, l, o, sl, first || decltype(masked)::value);
                pv(o, p, v_lo);
                wg_wait<0>();
            };
#pragma unroll 1
            for (int k = 0; k < NTU; ++k) {
                const int i = s + 2 * k, kr = 64 * i;
                if (kr >= n) break;
                land(k);
                if (kr + 64 <= n && attend_c0 + kr + 63 <= seq) tile(i, std::false_type{}, k == 0);
                else tile(i, std::true_type{}, k == 0);
                ntiles++;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                float lk = l[k];
                lk += __shfl_xor_sync(0xffffffffu, lk, 1);
                lk += __shfl_xor_sync(0xffffffffu, lk, 2);
                lsum[k] = lk;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 36; ++i) o[i] = 0.f;
            const int ntl = (n + 63) >> 6;
            ntiles = ntl > s ? (ntl - s + 1) >> 1 : 0;
            auto mask = [&](float* sc, const int k) {
                const int kr = 64 * (s + 2 * k);
                const bool mk = !(kr + 64 <= n && attend_c0 + kr + 63 <= seq);
                if (mk) {
#pragma unroll
                    for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
                        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int idx = kr + 8 * g8 + 2 * t + e;
                                if (!(idx < n && attend_c0 + idx <= seq + 2 * w + kk)) sc[4 * g8 + 2 * kk + e] = -INFINITY;
                            }
                }
                return mk;
            };
            auto kd = [&](const int k) { return k_lo + (s + 2 * k) * 512; };
            auto vr = [&](const int k) { return sbase + S::OFF_V + (s + 2 * k) * 8192; };
            if constexpr (LOOP == 4) {
                // PIPE 2 with the uniform-register diet: slice, head and warp come from lane-0 shuffles so ptxas keeps
                // the descriptors, barrier ids and landing addresses in uniform registers; the loop runs on the tile
                // index with running addresses, and tiles k >= kmask are the masked ones.
                static_assert(S::TRICKLE, "LOOP 4 is the trickle-issue loop");
                const uint32_t su = __shfl_sync(~0u, s, 0), hu = __shfl_sync(~0u, h, 0), wu = __shfl_sync(~0u, w, 0);
                const uint32_t sb = __shfl_sync(~0u, sbase, 0), unt = __shfl_sync(~0u, ntiles, 0);
                const int kmask = __shfl_sync(~0u, max(0, ((min(n, seq - attend_c0 + 1) >> 6) - (int)su + 1) >> 1), 0);
                const uint32_t uq = desc_lo(sb + S::OFF_Q + (S::HEAD ? 0 : hu * 64)), vtb = sb + S::OFF_VH + (S::HEAD ? su : 2 * su + hu) * 2 * TCL8_VT;
                const uint32_t ul = ((vtb & 0x3FFFF) >> 4) | (8u << 16), wbar = 3 + (S::HEAD ? su : 2 * su + hu), lbar = 7 + (S::HEAD ? su : 2 * su + hu);
                uint32_t uk = desc_lo(sb + (S::HEAD ? 0 : hu * 64)) + su * (S::RB * 4);
                // Transpose of tile k by warp w (16-key group w): the c = 2 source chunk is the c = 0 one with byte
                // bit 5 flipped (the V rows are 1024-aligned and 4h + chunk has bit 1 clear).
                const int mi = lane >> 3, ri = lane & 7, key = 16 * wu + 8 * (mi & 1) + ri;
                uint32_t vsrc = sb + S::OFF_V + su * (64 * S::RB) + key * S::RB + ((((S::HEAD ? 0 : 4 * hu) + (mi >> 1)) ^ (S::HEAD ? (lane >> 1) & 3 : lane & 7)) << 4);
                const uint32_t doff = vtb + ((ri >> 2) * 528 + wu * 128 + (((2 * ri) & 7) << 4) + (mi & 1) * 16 + (mi >> 1) * 1056);
                auto vtr = [&](const uint32_t dst) {
#pragma unroll
                    for (int c = 0; c < 4; c += 2) {
                        uint32_t r0, r1, r2, r3;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(c ? vsrc ^ 32u : vsrc));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                                     :: "r"(dst + c * 1056),
                                        "r"(prmt(r0, r1, 0x6420)), "r"(prmt(r0, r1, 0x7531)),
                                        "r"(prmt(r2, r3, 0x6420)), "r"(prmt(r2, r3, 0x7531)) : "memory");
                    }
                };
                // Trickle issue: landing tile k issues tile k + LA, rows irow and irow + 32 of the slice (this head's
                // half of each row).
                int irow = 64 * (int)su + lr8 + 128 * LA;
                const uint32_t idst = sb + (64 * (int)su + lr8) * S::RB + (((S::HEAD ? chunk & 3 : chunk) ^ (S::HEAD ? (lr8 >> 1) & 3 : lr8 & 7)) << 4);
                uint32_t ipg = sb + S::OFF_PG + irow * 4;
                // The chunk's K and V row pointers, pinned so ptxas does not rebuild them from %tid in the loop.
                const uint8_t *kcc, *vcc;
                asm volatile("mov.b64 %0, %1;" : "=l"(kcc) : "l"(kc + chunk * 16));
                asm volatile("mov.b64 %0, %1;" : "=l"(vcc) : "l"(vc + chunk * 16));
                auto issue_u = [&](const uint32_t kn) {
                    if (kn < NTU) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            if (irow + 32 * e < n_c) {
                                int pg0;
                                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg0) : "r"(ipg + 128 * e));
                                const uint32_t dst = idst + (kn % S::RING) * (128 * S::RB) + (32 * S::RB) * e;
                                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(kcc + (int64_t)pg0 * 128));
                                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + S::OFF_V), "l"(vcc + (int64_t)pg0 * 128));
                            }
                        }
                    }
                    irow += 128;
                    ipg += 512;
                    asm volatile("cp.async.commit_group;\n" ::);
                };
                auto land_u = [&]() {
                    cp_wait<LA>();
                    if constexpr (!S::M63_DIRECT_GLOBAL) fence_async();
                    named_sync(lbar, 128);
                };
                if (unt != 0) {
                    uint32_t s16[16], p[8];
                    float sf[32];
                    float has[2] = {0.f, 0.f};
                    const uint32_t sl2 = h2pack(sl);
                    issue_u(LA);
                    land_u();
                    qk_head(sf, uq, uk);
                    vtr(doff);
                    wg_wait<0>();
                    head_s16_pack(s16, sf);
#pragma unroll
                    for (uint32_t k = 0; k < NTU; ++k) {
                        if (k >= unt) break;
                        if (k + 1 < unt) issue_u(k + 1 + LA);
                        const bool m = (int)k >= kmask;
                        if (m) {
                            const int kr = 64 * ((int)su + 2 * (int)k);
#pragma unroll
                            for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
                                for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                                    for (int e = 0; e < 2; ++e) {
                                        const int idx = kr + 8 * g8 + 2 * t + e;
                                        if (!(idx < n && attend_c0 + idx <= seq + 2 * (int)wu + kk))
                                            s16[2 * g8 + kk] = e ? (s16[2 * g8 + kk] & 0xFFFFu) | 0xFC000000u : (s16[2 * g8 + kk] & 0xFFFF0000u) | 0xFC00u;
                                    }
                        }
                        if (k == 0) softmax_head16<true>(s16, p, nb, has, o, sl2, true);
                        else softmax_head16<false>(s16, p, nb, has, o, sl2, m);
                        fence_async();
                        named_sync(wbar, 128);
                        pv_fp8_lo(o, p, ul + (k & 1) * (TCL8_VT >> 4));
                        if (k + 1 < unt) {
                            land_u();
                            // Tile k + 1 sits in ring slot (k + 1) % RING.
                            const bool wrap = (k + 1) % S::RING == 0;
                            uk = wrap ? uk - (S::RING - 1) * 8 * S::RB : uk + 8 * S::RB;
                            vsrc = wrap ? vsrc - (S::RING - 1) * 128 * S::RB : vsrc + 128 * S::RB;
                            qk_head(sf, uq, uk);
                            vtr(doff + ((k + 1) & 1) * TCL8_VT);
                        }
                        wg_wait<0>();
                        if (k + 1 < unt) head_s16_pack(s16, sf);
                    }
                }
            } else {
                tcl8_run<LOOP - 1>(ntiles, land, mask, kd, vr, q_lo, sbase + S::OFF_VH + wg * 2 * TCL8_VT, h, w, lane, 3 + wg,
                                   sl, o, nb);
            }
            lsum[0] = o[32];
            lsum[1] = o[34];
        }

        // Partials (m, l, o) in the merge's units: m = -nb is the row's reference in scaled log2 units.
        if constexpr (!PUSH) {
            // Each warpgroup stages its rows; the pair's two partials combine as 512 threads push float4s to the owners.
            __syncthreads();
            float* St = reinterpret_cast<float*>(smem + S::OFF_ST);
            float2* Sml = reinterpret_cast<float2*>(smem + S::OFF_ST + 2 * 128 * 68 * 4);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float lk = lsum[k];
                const int R = (2 * w + k) * 16 + h * 8 + g;
                float* row = St + (s * 128 + R) * 68 + 2 * t;
#pragma unroll
                for (int g8 = 0; g8 < 8; ++g8) *reinterpret_cast<float2*>(row + 8 * g8) = make_float2(o[4 * g8 + 2 * k], o[4 * g8 + 2 * k + 1]);
                if (t == 0) Sml[s * 128 + R] = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
            }
            fence_async();
            __syncthreads();
            asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
            if constexpr (S::OVL) {
                // Every rank is done reading its K rows before any rank pushes over them.
                asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int R = (tid >> 4) + 32 * it, qd = tid & 15;
                const float2 a0 = Sml[R], a1 = Sml[128 + R];
                const float M = fmaxf(a0.x, a1.x), f0 = exp2f(a0.x - M), f1 = exp2f(a1.x - M);
                const float4 o0 = *reinterpret_cast<const float4*>(St + R * 68 + 4 * qd);
                const float4 o1 = *reinterpret_cast<const float4*>(St + (128 + R) * 68 + 4 * qd);
                const int owner = R % C, rec = (R / C) * SRC + rank;
                const uint32_t rbar = mapa(bar, owner);
                push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * qd) * 4, owner),
                      make_float4(o0.x * f0 + o1.x * f1, o0.y * f0 + o1.y * f1, o0.z * f0 + o1.z * f1, o0.w * f0 + o1.w * f1), rbar);
                if (qd == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), M, a0.y * f0 + a1.y * f1, rbar);
            }
        } else if constexpr (S::HEAD) {
            // Each slice keeps one token parity and stages only the other's FP32
            // accumulators. Its own completed V-transpose pair is exactly 9 KiB,
            // disjoint from every other warpgroup's live tensor operands.
            static_assert(2*TCL8_VT >= 9*128*8);
            float2* X = reinterpret_cast<float2*>(smem + S::OFF_VH + wg*2*TCL8_VT);
            const int u = tid & 127;
            named_sync(3 + wg, 128);
            if (s == 0) {
#pragma unroll
                for (int j=0;j<8;++j) X[128*j+u]=make_float2(o[4*j+2],o[4*j+3]);
                X[128*8+u]=make_float2(lsum[1]>0.f ? -nb[1] : -1e30f,lsum[1]);
            } else {
#pragma unroll
                for (int j=0;j<8;++j) X[128*j+u]=make_float2(o[4*j],o[4*j+1]);
                X[128*8+u]=make_float2(lsum[0]>0.f ? -nb[0] : -1e30f,lsum[0]);
            }
            named_sync(12+h,256);
            // Each head's two warpgroups meet on a counted CTA barrier. No CTA
            // waits for another CTA, and no scratch overlaps a live WG buffer.
            const float2* Y = reinterpret_cast<const float2*>(smem+S::OFF_VH+(wg^1)*2*TCL8_VT);
            float2 peer[9];
#pragma unroll
            for(int j=0;j<9;++j) peer[j]=Y[128*j+u];
            auto publish = [&](auto owned) {
                constexpr int K = decltype(owned)::value;
                const float own_m=lsum[K]>0.f ? -nb[K] : -1e30f;
                const float m0=K==0 ? own_m : peer[8].x;
                const float m1=K==0 ? peer[8].x : own_m;
                const float l0=K==0 ? lsum[K] : peer[8].y;
                const float l1=K==0 ? peer[8].y : lsum[K];
                const float M=fmaxf(m0,m1);
                float f0=exp2f(m0-M),f1=exp2f(m1-M);
                const float lc=l0*f0+l1*f1;
                const float inv=lc>0.f ? 1.f/lc : 0.f;
                f0*=inv;f1*=inv;
                uint32_t packed[8];
#pragma unroll
                for(int j=0;j<8;++j) {
                    const float x0=K==0 ? o[4*j+2*K] : peer[j].x;
                    const float y0=K==0 ? o[4*j+2*K+1] : peer[j].y;
                    const float x1=K==0 ? peer[j].x : o[4*j+2*K];
                    const float y1=K==0 ? peer[j].y : o[4*j+2*K+1];
                    packed[j]=pack_f16x2(x0*f0+x1*f1,y0*f0+y1*f1);
                }
                const int R=(2*w+K)*16+h*8+g;
                const int64_t global_row=((int64_t)b*(G/2)+gi/2)*ROWS+R;
#pragma unroll
                for(int base=0;base<8;base+=4) {
                    if(G!=256) {
#pragma unroll
                        for(int j=0;j<4;j+=2) {
                            const uint32_t v=(t&1)?packed[base+j]:packed[base+j+1];
                            const uint32_t other=__shfl_xor_sync(0xffffffffu,v,1);
                            if(t&1)packed[base+j]=other;else packed[base+j+1]=other;
                        }
#pragma unroll
                        for(int j=0;j<2;++j) {
                            const uint32_t v=(t&2)?packed[base+j]:packed[base+j+2];
                            const uint32_t other=__shfl_xor_sync(0xffffffffu,v,2);
                            if(t&2)packed[base+j]=other;else packed[base+j+2]=other;
                        }
                    }
                    uint8_t* dst=reinterpret_cast<uint8_t*>(po)+global_row*256+16*(base+t);
                    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst),
                        "r"(packed[base]),"r"(packed[base+1]),"r"(packed[base+2]),"r"(packed[base+3]):"memory");
                }
                if(t==0)pml[global_row]=make_float2(M,lc);
            };
            if(s==0)publish(std::integral_constant<int,0>{});
            else publish(std::integral_constant<int,1>{});
        } else {
            // The pair's slice-1 warpgroups hand o, m and l to the slice-0 thread holding the same rows and columns,
            // which combines them and stages o / l as f16 and (m, l) by owner rank (R % C) and slot (R / C) in the V
            // tiles; each owner then gets one bulk copy of its o rows and one of its (m, l) pairs. The receive
            // buffers sit over the K rows, so this rank arrives on the cluster barrier as soon as its loops are done
            // and every rank waits on it before pushing.
            __syncthreads();
            if constexpr (!S::M63_DIRECT_GLOBAL)
                asm volatile("barrier.cluster.wait.aligned;\nbarrier.cluster.arrive.release.aligned;\n" ::: "memory");
            float4* X = reinterpret_cast<float4*>(smem + S::OFF_X) + (tid & (S::HEAD ? 127 : 255));
            if (s == 1) {
#pragma unroll
                for (int j = 0; j < 8; ++j) X[(S::HEAD ? 128 : 256) * j] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
                X[(S::HEAD ? 128 : 256) * 8] = make_float4(lsum[0] > 0.f ? -nb[0] : -1e30f, lsum[0], lsum[1] > 0.f ? -nb[1] : -1e30f, lsum[1]);
            }
            __syncthreads();
            if constexpr (C == 2 && NMAX == 768 && LOOP == 4 && PUSH == 1) {
                // Our direct global publication reuses the normalized pack from candidates.md:1672.
                // Preserve the X handoff and pair normalization, then write each CTA's normalized FP16
                // rows directly in 16-byte vectors. C2 launch placement and resource allocation stay fixed.
                uint32_t packed[2][8];
                float row_max[2], row_sum[2];
                if (s == 0) {
                    const float4 ml1 = X[(S::HEAD ? 128 : 256) * 8];
                    const float m1[2] = {ml1.x, ml1.z}, l1[2] = {ml1.y, ml1.w};
                    float f0[2], f1[2];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const float m0 = lsum[k] > 0.f ? -nb[k] : -1e30f;
                        const float M = fmaxf(m0, m1[k]);
                        f0[k] = exp2f(m0 - M);
                        f1[k] = exp2f(m1[k] - M);
                        const float lc = lsum[k] * f0[k] + l1[k] * f1[k];
                        const float inv = lc > 0.f ? 1.f / lc : 0.f;
                        f0[k] *= inv;
                        f1[k] *= inv;
                        row_max[k] = M;
                        row_sum[k] = lc;
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 x = X[(S::HEAD ? 128 : 256) * j];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const float a = k ? x.z : x.x, b1 = k ? x.w : x.y;
                            packed[k][j] = pack_f16x2(o[4 * j + 2 * k] * f0[k] + a * f1[k],
                                                     o[4 * j + 2 * k + 1] * f0[k] + b1 * f1[k]);
                        }
                    }
                }
                if (s == 0) {
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int R = (2 * w + k) * 16 + h * 8 + g;
                        const int64_t global_row = ((int64_t)b * (S::HEAD ? G / 2 : G) + (S::HEAD ? gi / 2 : gi)) * ROWS + R;
#pragma unroll
                        for (int base = 0; base < 8; base += 4) {
                            // Our native packed-word layout removes the quad transpose only
                            // when the fixed-128 merge can restore pair order at output.
                            if (G != 128 && !(S::HEAD && (G == 256 || G == 264))) {
                                // Transpose the quad's four packed words from each of four dimension blocks.
#pragma unroll
                                for (int j = 0; j < 4; j += 2) {
                                    const uint32_t v = (t & 1) ? packed[k][base + j] : packed[k][base + j + 1];
                                    const uint32_t other = __shfl_xor_sync(0xffffffffu, v, 1);
                                    if (t & 1) packed[k][base + j] = other;
                                    else packed[k][base + j + 1] = other;
                                }
#pragma unroll
                                for (int j = 0; j < 2; ++j) {
                                    const uint32_t v = (t & 2) ? packed[k][base + j] : packed[k][base + j + 2];
                                    const uint32_t other = __shfl_xor_sync(0xffffffffu, v, 2);
                                    if (t & 2) packed[k][base + j] = other;
                                    else packed[k][base + j + 2] = other;
                                }
                            }
                            uint8_t* dst = reinterpret_cast<uint8_t*>(po) + global_row * 256 + 16 * (base + t);
                            asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
                                :: "l"(dst), "r"(packed[k][base]), "r"(packed[k][base + 1]),
                                   "r"(packed[k][base + 2]), "r"(packed[k][base + 3]) : "memory");
                        }
                        if (t == 0) pml[global_row] = make_float2(row_max[k], row_sum[k]);
                    }
                }
            } else {
            // Conflict-free C2 staging: lee101/openkernels docs/ideas.md; independently derived XOR layout.
            if (s == 0) {
                const float4 ml1 = X[(S::HEAD ? 128 : 256) * 8];
                const float m1[2] = {ml1.x, ml1.z}, l1[2] = {ml1.y, ml1.w};
                float f0[2], f1[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float m0 = lsum[k] > 0.f ? -nb[k] : -1e30f;
                    const float M = fmaxf(m0, m1[k]);
                    f0[k] = exp2f(m0 - M);
                    f1[k] = exp2f(m1[k] - M);
                    const float lc = lsum[k] * f0[k] + l1[k] * f1[k];
                    const float inv = lc > 0.f ? 1.f / lc : 0.f;
                    f0[k] *= inv;
                    f1[k] *= inv;
                    const int R = (2 * w + k) * 16 + h * 8 + g;
                    if (t == 0) reinterpret_cast<float2*>(smem + S::OFF_VH + ROWS * 128)[(R % C) * RPR + R / C] = make_float2(M, lc);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 x = X[(S::HEAD ? 128 : 256) * j];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int R = (2 * w + k) * 16 + h * 8 + g;
                        const float a = k ? x.z : x.x, b1 = k ? x.w : x.y;
                        *reinterpret_cast<uint32_t*>(smem + S::OFF_VH + ((R % C) * RPR + R / C) * 128 + (((8 * j + 2 * t) * 2) ^ (C == 2 ? ((R & 7) << 4) : 0))) =
                            pack_f16x2(o[4 * j + 2 * k] * f0[k] + a * f1[k], o[4 * j + 2 * k + 1] * f0[k] + b1 * f1[k]);
                    }
                }
            }
            fence_async();
            __syncthreads();
            asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
            if (lane == 0 && warp < C) {
                const uint32_t rbar = mapa(bar, warp);
                asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                             ::"r"(mapa(sbase + S::OFF_RO + rank * RPR * 128, warp)), "r"(sbase + S::OFF_VH + warp * RPR * 128),
                             "n"(RPR * 128), "r"(rbar) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                             ::"r"(mapa(sbase + S::OFF_BML + rank * RPR * 8, warp)), "r"(sbase + S::OFF_VH + ROWS * 128 + warp * RPR * 8),
                             "n"(RPR * 8), "r"(rbar) : "memory");
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            }
        }
        if constexpr (S::M63_DIRECT_GLOBAL) {
            // M63_GLOBAL_PARTIALS
            return;
        }
    }

    // Wait for every record addressed to this rank, then write the cluster's unnormalized partial: o and (m, l)
    // against the cluster's row max. 16 lanes per row.
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
    const int qd = tid & 15;
    const int64_t pbase = ((int64_t)b * (G / C) + cl) * ROWS;
#pragma unroll
    for (int it = 0; it < GIT; it++) {
        const int slot = (tid >> 4) + NTH / 16 * it;
        if (slot >= RPR) continue;
        const int R = rank + C * slot;
        float2 ml[SRC];
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < SRC; c++) {
            if constexpr (L == 8 && PUSH) ml[c] = reinterpret_cast<const float2*>(smem + S::OFF_BML)[c * RPR + slot];
            else ml[c] = Rml[slot * SRC + c];
            M = fmaxf(M, ml[c].x);
        }
        float ls = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < SRC; c++) {
            const float w = exp2f(ml[c].x - M);
            ls += w * ml[c].y;
            if constexpr (L == 8 && PUSH) {
                // Records [source][slot]: o / l as 64 f16, then (m, l).
                const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + (c * RPR + slot) * 128 + ((8 * qd) ^ (C == 2 ? ((R & 7) << 4) : 0)));
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                const float wl = w * ml[c].y;
                acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
            } else {
                const float4 v = *reinterpret_cast<const float4*>(Ro + (slot * SRC + c) * 64 + 4 * qd);
                acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
            }
        }
        if constexpr (S::H16) {
            // o / l as 64 f16 in the first 128 bytes of the row's 256-byte slot.
            const float r = ls > 0.f ? 1.f / ls : 0.f;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(po) + (pbase + R) * 256 + 8 * qd) =
                make_uint2(pack_f16x2(acc.x * r, acc.y * r), pack_f16x2(acc.z * r, acc.w * r));
        } else {
            *reinterpret_cast<float4*>(po + (pbase + R) * 64 + 4 * qd) = acc;
        }
        if (qd == 0) pml[pbase + R] = make_float2(M, ls);
    }
    if constexpr (L == 8 && PUSH) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
cudaLaunchConfig_t full_config(int grid, cudaLaunchAttribute* attr) {
    using S = FShape<L, C, NMAX, LOOP, PUSH, LA>;
    auto kern = full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(S::NTH, 1, 1);
    cfg.dynamicSmemBytes = S::SMEM;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    add_cpol(cfg, attr);
    return cfg;
}

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
void launch_full(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
                 const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
                 int batch, int G, int P, cudaStream_t stream) {
    cudaLaunchAttribute attr[3];
    cudaLaunchConfig_t cfg = full_config<L, C, NMAX, LOOP, PUSH, LA>(batch * G, attr);
    cfg.stream = stream;
    if (g_pdl) {
        attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs += 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA>, (const __nv_bfloat16*)qkv, seq_lens,
                                         page_table, pts, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, po,
                                         (float2*)pml, qk_scale, G, P);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("full_cluster launch failed: ") + cudaGetErrorString(err));
    }
}

template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
int occupancy_full() {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = full_config<L, C, NMAX, LOOP, PUSH, LA>(C * 64, attr);
    int num = 0;
    cudaOccupancyMaxActiveClusters(&num, full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA>, &cfg);
    return num;
}

// Final merge of NCL f16 cluster partials o / l per output row (token * 16 + head): NG groups of 16 threads each fold
// every NG-th partial against their own max with four d values per thread, then 16 threads combine the groups and
// apply the gated rmsnorm.
template <int NG, int PER>
__global__ void __launch_bounds__(NG * 16) full_merge_kernel(const uint8_t* __restrict__ po, const float2* __restrict__ pml,
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, float eps,
    int L, int ncl) {
    __shared__ float So[NG][64];
    __shared__ float2 Sml[NG];
    const int tok = blockIdx.x >> 4, head = blockIdx.x & 15, b = tok / L, j = tok - b * L;
    const int tid = threadIdx.x, q = tid & 15, pg = tid >> 4;
    const uint2 graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)tok * 2304 + 1280 + head * 64) + q);
    const float vs = __ldg(vsp);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // Missing partials carry m = -1e30 and l = 0, so an empty group stays finite.
    float M = -1e30f, ls = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c0 = 0; c0 < ncl; c0 += NG * PER) {
        float2 ml[PER];
        uint2 o[PER];
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int c = c0 + pg + NG * i;
            const int64_t r = ((int64_t)(b * ncl + c) * L + j) * 16 + head;
            ml[i] = c < ncl ? pml[r] : make_float2(-1e30f, 0.f);
            o[i] = c < ncl ? *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q) : make_uint2(0u, 0u);
        }
        float Mn = M;
#pragma unroll
        for (int i = 0; i < PER; i++) Mn = fmaxf(Mn, ml[i].x);
        const float sc = exp2f(M - Mn);
        M = Mn;
        ls *= sc;
        a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const float w = exp2f(ml[i].x - M) * ml[i].y;
            ls += w;
            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&o[i].x));
            const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&o[i].y));
            a.x += w * x.x; a.y += w * x.y; a.z += w * y.x; a.w += w * y.y;
        }
    }
    *reinterpret_cast<float4*>(&So[pg][4 * q]) = a;
    if (q == 0) Sml[pg] = make_float2(M, ls);
    __syncthreads();
    if (tid >= 16) return;
    float Mx = -1e30f;
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) Mx = fmaxf(Mx, Sml[g2].x);
    float lt = 0.f;
    float4 at = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) {
        const float w = exp2f(Sml[g2].x - Mx);
        lt += w * Sml[g2].y;
        const float4 v = *reinterpret_cast<const float4*>(&So[g2][4 * q]);
        at.x += w * v.x; at.y += w * v.y; at.z += w * v.z; at.w += w * v.w;
    }
    const float f = vs / lt;
    at.x *= f; at.y *= f; at.z *= f; at.w *= f;
    float ss = at.x * at.x + at.y * at.y + at.z * at.z + at.w * at.w;
#pragma unroll
    for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffu, ss, k);
    const float rn = rsqrtf(ss * (1.0f / 64.0f) + eps);
    const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    auto sg = [](float x) { return 1.f / (1.f + __expf(-x)); };
    __nv_bfloat162 y01 = __floats2bfloat162_rn(at.x * rn * sg(g01.x), at.y * rn * sg(g01.y));
    __nv_bfloat162 y23 = __floats2bfloat162_rn(at.z * rn * sg(g23.x), at.w * rn * sg(g23.y));
    uint2 yo;
    yo.x = *reinterpret_cast<uint32_t*>(&y01);
    yo.y = *reinterpret_cast<uint32_t*>(&y23);
    *(reinterpret_cast<uint2*>(out + (int64_t)tok * 1024 + head * 64) + q) = yo;
}

// Upfront fixed-count partial loads: lee101/openkernels docs/ideas.md; this merge is independently implemented.
template <int NG, int PER, int NC = 128>
__global__ void __launch_bounds__(NG * 16) full_merge_terminal128_kernel(const uint8_t* __restrict__ po, const float2* __restrict__ pml,
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, float eps,
    int runtime_L, int runtime_ncl) {
    constexpr int L=8,ncl=NC;
    constexpr int NP=(NC+15)/16;
    __shared__ float So[NG][64];
    __shared__ float2 Sml[NG];
    const int tok = blockIdx.x >> 4, head = blockIdx.x & 15, b = tok / L, j = tok - b * L;
    const int tid = threadIdx.x, q = tid & 15, pg = (tid >> 4) & 15;
    // Word u holds semantic pair p(u): swap the low two-bit groups, preserving
    // bit 4. All partial loads and FP32 folds keep this common permutation.
    const int u = tid & 31;
    const int output_pair = (u & 16) | ((u & 3) << 2) | ((u >> 2) & 3);
    const uint32_t graw = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)tok * 2304 + 1280 + head * 64) + output_pair);
    const float vs = __ldg(vsp);
    // Compute independent gate arithmetic while the attention grid completes.
    float2 gate_sig = make_float2(0.f, 0.f);
    if (tid < 32) {
        const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
        gate_sig.x = 1.f / (1.f + __expf(-gate.x));
        gate_sig.y = 1.f / (1.f + __expf(-gate.y));
    }
    asm volatile("" :: "f"(gate_sig.x), "f"(gate_sig.y) : "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // The dispatcher selects this kernel only for batch1/L8/ncl128. Each of the
    // sixteen explicitly bounded groups read eight valid partials, with no
    // runtime chunk loop, masked loads, or rescaling of zero accumulators.
    static_assert(NG == 16, "this static-128 merge requires sixteen source groups");
    float2 ml[NP];
    uint2 o[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        const int c = pg + 16 * i;
        const int64_t r = ((int64_t)(b * NC + c) * 8 + j) * 16 + head;
        ml[i] = c < NC ? pml[r] : make_float2(-1e30f,0.f);
        o[i] = c < NC ? *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q) : make_uint2(0,0);
    }
    float M = -1e30f;
#pragma unroll
    for (int i = 0; i < NP; ++i) M = fmaxf(M, ml[i].x);
    float ls = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        const float weight = exp2f(ml[i].x - M) * ml[i].y;
        ls += weight;
        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&o[i].x));
        const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&o[i].y));
        a.x += weight * x.x; a.y += weight * x.y;
        a.z += weight * y.x; a.w += weight * y.y;
    }
    *reinterpret_cast<float4*>(&So[pg][4 * q]) = a;
    if (q == 0) Sml[pg] = make_float2(M, ls);
    __syncthreads();
    // Our full-warp terminal fold assigns two dimensions per lane; the
    // sixteen source groups fold directly here after one CTA barrier.
    if (tid >= 32) return;
    float Mx = -1e30f;
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) Mx = fmaxf(Mx, Sml[g2].x);
    float lt = 0.f;
    float2 at = make_float2(0.f, 0.f);
#pragma unroll
    for (int g2 = 0; g2 < NG; g2++) {
        const float w = exp2f(Sml[g2].x - Mx);
        lt += w * Sml[g2].y;
        const float2 v = *reinterpret_cast<const float2*>(&So[g2][2 * tid]);
        at.x += w * v.x; at.y += w * v.y;
    }
    const float f = vs / lt;
    at.x *= f; at.y *= f;
    float ss = at.x * at.x + at.y * at.y;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rn = rsqrtf(ss * (1.0f / 64.0f) + eps);
    const __nv_bfloat162 value = __floats2bfloat162_rn(at.x * rn * gate_sig.x, at.y * rn * gate_sig.y);
    *(reinterpret_cast<uint32_t*>(out + (int64_t)tok * 1024 + head * 64) + output_pair) =
        *reinterpret_cast<const uint32_t*>(&value);
}

template <int NG, int PER>
void launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, float eps, int L,
                  int ncl, int tokens, bool hog, cudaStream_t stream) {
    auto kern = L == 8 && ncl == 132 && tokens == 8 ? full_merge_terminal128_kernel<16, PER, 132> : L == 8 && ncl == 128 && tokens == 8 ? full_merge_terminal128_kernel<16, PER> : full_merge_kernel<NG, PER>;
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(tokens * 16, 1, 1);
    cfg.blockDim = dim3(L == 8 && (ncl == 128 || ncl == 132) && tokens == 8 ? 256 : NG * 16, 1, 1);
    cfg.stream = stream;
    // Always a programmatic dependent of the cluster kernel, like the Triton merge's launch_pdl: it launches once
    // every cluster CTA has passed griddepcontrol.launch_dependents and waits for their writes in griddepcontrol.wait.
    cfg.attrs = attr;
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 1;

    // HOG: the merge blocks claim 120 KB of shared memory, so the early PDL launch cannot stack them on the SMs left
    // idle by the cluster grid; each takes an SM of its own as the cluster CTAs exit.
    if (hog) {
        static bool configured[3] = {false, false, false};
        const int which = L == 8 && tokens == 8 ? (ncl == 132 ? 2 : ncl == 128) : 0;
        if (!configured[which]) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024);
            configured[which] = true;
        }
        cfg.dynamicSmemBytes = 120 * 1024;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)po, (const float2*)pml,
                                         (const __nv_bfloat16*)qkv, vsp, (__nv_bfloat16*)out, eps, L, ncl);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("full_merge launch failed: ") + cudaGetErrorString(err));
    }
}

#define MINST(NG, PER) template void launch_merge<NG, PER>(const float*, const float*, const void*, const float*, void*, \
    float, int, int, int, bool, cudaStream_t);
MINST(8, 9)

#define FINST(L, C, N, LP, PU, LA) template void launch_full<L, C, N, LP, PU, LA>(const void*, const int*, const int*, int, \
    void*, void*, const int64_t*, const float*, const float*, float*, float*, float, int, int, int, cudaStream_t); \
    template int occupancy_full<L, C, N, LP, PU, LA>();
FINSTANCES

}  // namespace g101f
"""
HEAD_FULLC_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace g101f {
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
void launch_full(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
                 const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
                 int batch, int G, int P, cudaStream_t stream);
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
int occupancy_full();
template <int NG, int PER>
void launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, float eps, int L,
                  int ncl, int tokens, bool hog, cudaStream_t stream);
}

void full_cluster(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache,
                  torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor po, torch::Tensor pml, double qk_scale, int64_t q_len, int64_t cluster, int64_t nmax,
                  int64_t loop, int64_t push, int64_t la, int64_t G, int64_t P) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int batch = seq_lens.size(0);
#define FCALL(L, C, N, LP, PU, LA) if (q_len == L && cluster == C && nmax == N && loop == LP && push == PU && la == LA) { \
        g101f::launch_full<L, C, N, LP, PU, LA>(qkv.data_ptr(), \
        seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0), k_cache.data_ptr(), \
        v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), \
        po.data_ptr<float>(), pml.data_ptr<float>(), (float)qk_scale, batch, (int)G, (int)P, stream); return; }
    FCALLS
    throw std::runtime_error("no full_cluster instance");
}

void full_merge(torch::Tensor po, torch::Tensor pml, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out,
                double eps, int64_t q_len, int64_t ncl, int64_t ng2) {
    const int64_t ng = ng2 % 100;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int tokens = out.size(0) * out.size(1);
#define MCALL(NG, PER) if (ng == NG) { g101f::launch_merge<NG, PER>(po.data_ptr<float>(), \
        pml.data_ptr<float>(), qkv.data_ptr(), v_scale.data_ptr<float>(), out.data_ptr(), (float)eps, (int)q_len, \
        (int)ncl, tokens, ng2 >= 200, stream); return; }
    MCALL(8, 9)
    throw std::runtime_error("no full_merge instance");
}

int64_t full_occupancy(int64_t q_len, int64_t cluster, int64_t nmax, int64_t loop, int64_t push, int64_t la) {
#define OCALL(L, C, N, LP, PU, LA) if (q_len == L && cluster == C && nmax == N && loop == LP && push == PU && la == LA) \
        return g101f::occupancy_full<L, C, N, LP, PU, LA>();
    OCALLS
    throw std::runtime_error("no full_cluster instance");
}
"""
HEAD_TCL8_SRC = r"""
// V^T tiles are 9 x 4 core matrices of 8 d-rows x 16 keys, keys in the e4m3 A-fragment order of P. Rows 64..71
// hold E4M3 1.0, written once, so PV as m64n72 accumulates O in columns 0..63 and the row sum of the e4m3 P it
// used in columns 64..71.
constexpr int TCL8_VT = 4752;


// A rescale puts the row max at P = 2^RESC_TO; a tile rescales when its max passes 2^RESC_AT (E4M3 max 448).
constexpr float RESC_TO = 0.f, RESC_AT = 8.f;
// Interleaved (no swizzle) K-major descriptor: LBO 128 B between core matrices along K, SBO 512 B along N.
__device__ __forceinline__ uint64_t desc_il(uint32_t addr) {
  return (uint64_t(33u) << 32) | ((addr & 0x3FFFF) >> 4) | (8u << 16);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3)
       | (__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3) << 16);
}

__device__ __forceinline__ void wgmma_e4m3_n72_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {OREGS}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
               : OCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void pv_fp8(float* o, const uint32_t* p, uint32_t vt) {
  wg_fence();
  wgmma_e4m3_n72_rs(o, p, desc_il(vt));
  wgmma_e4m3_n72_rs(o, p + 4, desc_il(vt + 256));
  wg_commit();
}

// pv_fp8 from the V^T tile's desc_il low word (shared addresses stay below 2^18, so the low word is additive).
__device__ __forceinline__ void pv_fp8_lo(float* o, const uint32_t* p, uint32_t v_lo) {
  wg_fence();
  wgmma_e4m3_n72_rs(o, p, (uint64_t(33u) << 32) | v_lo);
  wgmma_e4m3_n72_rs(o, p + 4, (uint64_t(33u) << 32) | (v_lo + 16));
  wg_commit();
}
__device__ __forceinline__ bool elect_one() {
  uint32_t e;
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(e));
  return e != 0;
}

// s is the m64n64 QK accumulator (s[4g + 2k + e]: row warp*16 + lane/4 + 8k, key 8g + 2(lane%4) + e). Keys
// tk > hi or tk <= lo[k] are masked. Each row keeps a reference nb = -m * sl (log2 units); P = 2^(s * sl + nb).
// The reference moves to the row max on forced tiles and whenever a row's tile max exceeds it by more than 8,
// so P stays at most 256 and the exponentials are taken once. P is packed to E4M3 in the A-fragment order; l is
// o[32 + 2k] and is rescaled with O.
__device__ __forceinline__ void softmax_fp8(float* s, uint32_t* p, float* nb, float* has, float* o,
                                            float sl, bool force, bool mask, int tbase, int hi, int lo0, int lo1, int lq) {
  if (mask) {
    const int c0 = tbase + lq;
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        int tk = c0 + 8 * g + e;
        if (tk > hi || tk <= lo0) s[4 * g + e] = -CUDART_INF_F;
        if (tk > hi || tk <= lo1) s[4 * g + 2 + e] = -CUDART_INF_F;
      }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
    float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
    float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
    float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
    mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
  }
  if (__any_sync(0xffffffff, force || mx[0] > RESC_AT || mx[1] > RESC_AT)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -CUDART_INF_F;
      const float d = (has[k] != 0.f ? mx[k] > RESC_AT : vis) ? mx[k] - RESC_TO : 0.f;
      const float alpha = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
#pragma unroll
      for (int g = 0; g < 8; ++g) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
#pragma unroll
      for (int g = 0; g < 9; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
    }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = exp2f(s[i]);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const float* x = s + 16 * kk;
    p[4 * kk] = e4m3x4(x[0], x[1], x[4], x[5]);
    p[4 * kk + 1] = e4m3x4(x[2], x[3], x[6], x[7]);
    p[4 * kk + 2] = e4m3x4(x[8], x[9], x[12], x[13]);
    p[4 * kk + 3] = e4m3x4(x[10], x[11], x[14], x[15]);
  }
}
// FP32 scores: QK accumulates in f32, and after the wait each score pair is rounded to the f16 tile the softmax reads,
// s16[2 g + k] = (s[4 g + 2 k], s[4 g + 2 k + 1]) of the f32 layout. An RMS-normalized E4M3 query against any E4M3 key
// row scores under 3.1e4 (Cauchy-Schwarz), inside the f16 range at k_scale 1.
__device__ __forceinline__ uint32_t sc_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t h2pack(float x) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ float hmax_lohi(uint32_t v) {
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
  return fmaxf(f.x, f.y);
}
__device__ __forceinline__ uint32_t hfma2_sat(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
// P is the E4M3 byte of the piecewise-linear 2^x, round(8 x + 56) for x = s sl + nb in [-7, RL_AT], which reads as 0.955 to 1.111 times 2^x (E4M3 rounding of the
// exact 2^x gives 0.94 to 1.07) and is exact at integers from -6 up, where the exponent field is nonzero; the row sums
// come from the same bytes (ones column). y = sat((x + 7) / 16) is one f16 FMA with c = (nb + 7) / 16 f16-exact,
// and 128 y + 1536 lands in [1024, 2048), where the f16 ulp is 1, so each half's low byte is the rounded byte.
// Code 0 takes x at or under -6.9375. A move rounds c up and places the row max at 2^RL_TO, so code 0 lies at or under
// 2^-9 of it through c's grid and the f16 rounding of the scores, no x passes RL_AT (byte 126 = 448), and the reference
// stays 16 c - 7 exactly.
constexpr float RL_TO = 2.125f, RL_AT = 8.75f;
template<bool FIRST>
__device__ __forceinline__ void softmax_head16(uint32_t* s, uint32_t* p, float* nb, float* has, float* o, uint32_t sl2, bool force) {
  const float slf = __low2float(*reinterpret_cast<const __half2*>(&sl2));
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint32_t a = hmax2(hmax2(s[k], s[2 + k]), hmax2(s[4 + k], s[6 + k]));
    const uint32_t b = hmax2(hmax2(s[8 + k], s[10 + k]), hmax2(s[12 + k], s[14 + k]));
    mx[k] = fmaf(hmax_lohi(hmax2(a, b)), slf, nb[k]);
  }
  if (__any_sync(0xffffffff, force || mx[0] > RL_AT || mx[1] > RL_AT)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -CUDART_INF_F;
      const float d = (FIRST ? vis : mx[k] > RL_AT) ? mx[k] - RL_TO : 0.f;
      const float nbn = 16.f * __half2float(__float2half_ru((nb[k] - d + 7.f) * 0.0625f)) - 7.f;
      const float alpha = exp2f(nbn - nb[k]);
      if (vis) has[k] = 1.f;
      nb[k] = nbn;
#pragma unroll
      for (int g = 0; g < 9; ++g) { if constexpr (!FIRST) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; } }
    }
  }
  const uint32_t a2 = h2pack(slf * 0.0625f);
  const uint32_t c2[2] = {h2pack((nb[0] + 7.f) * 0.0625f), h2pack((nb[1] + 7.f) * 0.0625f)};
#pragma unroll
  for (int j = 0; j < 16; ++j) s[j] = hfma2(hfma2_sat(s[j], a2, c2[j & 1]), 0x58005800u, 0x66006600u);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const uint32_t* x = s + 8 * kk;
    p[4 * kk] = prmt(x[0], x[2], 0x6420);
    p[4 * kk + 1] = prmt(x[1], x[3], 0x6420);
    p[4 * kk + 2] = prmt(x[4], x[6], 0x6420);
    p[4 * kk + 3] = prmt(x[5], x[7], 0x6420);
  }
}
template<bool FIRST>
__device__ __forceinline__ void softmax_head(float* s, uint32_t* p, float* nb, float* has, float* o,
                                            float sl, bool force, bool mask, int tbase, int hi, int lo0, int lo1, int lq) {
  if (mask) {
    const int c0 = tbase + lq;
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        int tk = c0 + 8 * g + e;
        if (tk > hi || tk <= lo0) s[4 * g + e] = -CUDART_INF_F;
        if (tk > hi || tk <= lo1) s[4 * g + 2 + e] = -CUDART_INF_F;
      }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
  float mx[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
    float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
    float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
    float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
    mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
  }
  if (__any_sync(0xffffffff, force || mx[0] > RESC_AT || mx[1] > RESC_AT)) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
      mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
      const bool vis = mx[k] != -CUDART_INF_F;
      // A later tile implies this slice had cached keys in its first tile.
      const float d = (FIRST ? vis : mx[k] > RESC_AT) ? mx[k] - RESC_TO : 0.f;
      const float alpha = exp2f(-d);
      if (vis) has[k] = 1.f;
      nb[k] -= d;
#pragma unroll
      for (int g = 0; g < 8; ++g) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
#pragma unroll
      for (int g = 0; g < 9; ++g) { if constexpr (!FIRST) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; } }
    }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = exp2f(s[i]);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const float* x = s + 16 * kk;
    p[4 * kk] = e4m3x4(x[0], x[1], x[4], x[5]);
    p[4 * kk + 1] = e4m3x4(x[2], x[3], x[6], x[7]);
    p[4 * kk + 2] = e4m3x4(x[8], x[9], x[12], x[13]);
    p[4 * kk + 3] = e4m3x4(x[10], x[11], x[14], x[15]);
  }
}


// Warp w transposes 16-key group w of KV head h of the raw V rows at vs (64 keys x 128 B, 128B swizzle) into the
// V^T tile at vt: row d holds keys in the order the e4m3 A fragment of P expects (logical slot 4t + i of each 16-key
// group is physical key 2t + (i & 1) + 8 (i >> 1)). ldmatrix.trans on b16 pairs gives (key, key + 1) per d pair;
// prmt splits the pairs into d rows.
__device__ __forceinline__ void vt_e4m3_warp(uint32_t vs, uint32_t vt, int h, int w, int lane) {
  const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
  const int key = 16 * w + 8 * (mi & 1) + ri;
#pragma unroll
  for (int c = 0; c < 4; c += 2) {
    const int chunk = c + (mi >> 1);
    const uint32_t src = vs + key * 128 + (((4 * h + chunk) ^ (key & 7)) << 4);
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src));
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const uint32_t a = cc ? r2 : r0, b = cc ? r3 : r1;
      const int d = 16 * (c + cc) + 2 * j;
      const uint32_t dst = vt + ((d >> 3) * 528 + w * 128) + ((d & 7) << 4) + 4 * t;
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst), "r"(prmt(a, b, 0x6420)) : "memory");
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + 16), "r"(prmt(a, b, 0x7531)) : "memory");
    }
  }
}

// One warpgroup (warp w, KV head h) over nt 64-key tiles: tile k's K at descriptor low word kd(k), its raw V rows
// (64 keys x 128 B, 128B swizzle) at shared address vr(k), V^T double-buffered at vt and vt + TCL8_VT; wbar is the
// warpgroup's named barrier. land(k)
// waits for tile k's rows and syncs everyone who loaded them (it must order the transpose of tile k after every
// warp's PV of tile k - 2); mask(s, k) masks tile k's scores in place and returns whether it masked. O (36 floats,
// l = o[32 + 2k]) and nb carry across calls.
// PIPE 0: every step in order. PIPE 1: QK(k + 1) and the V(k + 1) transpose are issued before softmax(k), with two
// S buffers (the loop is unrolled by exactly 2 so they stay statically indexed), and waited on with PV(k). PIPE 2:
// QK(k + 1) and the transpose are issued right after PV(k) and both are waited on together.
template <int PIPE, class Land, class Mask, class KD, class VR>
__device__ __forceinline__ void tcl8_run(const int nt, Land land, Mask mask, KD kd, VR vr, const uint32_t q_lo,
                                         const uint32_t vt, const int h, const int w, const int lane, const int wbar,
                                         const float sl, float* o, float* nb) {
  float has[2] = {0.f, 0.f};
  uint32_t p[8];
  if (nt == 0) return;
  if constexpr (PIPE == 0) {
    float s0[32];
#pragma unroll 1
    for (int k = 0; k < nt; ++k) {
      land(k);
      qk(s0, q_lo, kd(k));
      vt_e4m3_warp(vr(k), vt, h, w, lane);
      fence_async();
      named_sync(wbar, 128);
      wg_wait<0>();
      const bool m = mask(s0, k);
      softmax_fp8(s0, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
      pv_fp8(o, p, vt);
      wg_wait<0>();
    }
  } else if constexpr (PIPE == 1) {
    float s0[32], s1[32];
    land(0);
    qk(s0, q_lo, kd(0));
    vt_e4m3_warp(vr(0), vt, h, w, lane);
    wg_wait<0>();
    // Waits stay unconditional: a wait on only one side of the next-tile branch makes ptxas serialize every wgmma.
    auto step = [&](const int k, float* sc, float* sn, const uint32_t vc, const uint32_t vn) {
      if (k + 1 < nt) {
        land(k + 1);
        qk(sn, q_lo, kd(k + 1));
        vt_e4m3_warp(vr(k + 1), vn, h, w, lane);
      }
      const bool m = mask(sc, k);
      softmax_fp8(sc, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
      fence_async();
      named_sync(wbar, 128);
      pv_fp8(o, p, vc);
      wg_wait<0>();
    };
#pragma unroll 1
    for (int k = 0; k < nt; k += 2) {
      step(k, s0, s1, vt, vt + TCL8_VT);
      if (k + 1 < nt) step(k + 1, s1, s0, vt + TCL8_VT, vt);
    }
  } else {
    float s0[32];
    land(0);
    qk(s0, q_lo, kd(0));
    vt_e4m3_warp(vr(0), vt, h, w, lane);
    wg_wait<0>();
#pragma unroll 1
    for (int k = 0; k < nt; ++k) {
      const bool m = mask(s0, k);
      softmax_fp8(s0, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
      fence_async();
      named_sync(wbar, 128);
      pv_fp8(o, p, vt + (k & 1) * TCL8_VT);
      if (k + 1 < nt) {
        land(k + 1);
        qk(s0, q_lo, kd(k + 1));
        vt_e4m3_warp(vr(k + 1), vt + ((k + 1) & 1) * TCL8_VT, h, w, lane);
      }
      wg_wait<0>();
    }
  }
}
"""
def _head_module():
    insts = [(8,2,768,4,1,1)]
    src = (HEAD_FULLC_SRC.replace("TCL8_BLOCK", HEAD_TCL8_SRC)
           .replace("FINSTANCES", " ".join(f"FINST{i}" for i in insts))
           .replace("{QREGS}", "{" + ", ".join(f"%{i}" for i in range(32)) + "}")
           .replace("QCONS", ", ".join(f'"+f"(d[{i}])' for i in range(32)))
           .replace("{OREGS}", "{" + ", ".join(f"%{i}" for i in range(36)) + "}")
           .replace("OCONS", ", ".join(f'"+f"(d[{i}])' for i in range(36))))
    cpp = (HEAD_FULLC_CPP.replace("FCALLS", " ".join(f"FCALL{i}" for i in insts))
           .replace("OCALLS", " ".join(f"OCALL{i}" for i in insts)) + "\nvoid set_pdl(bool on);\nvoid set_cpol(int64_t p);\n")
    return _unit(
        name="o50f2_attention_head_full",
        cpp_sources=[cpp],
        cuda_sources=[src],
        functions=["full_cluster", "full_merge", "full_occupancy", "set_pdl", "set_cpol"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    )


_HEAD_ENABLED = True

_HEAD_WAVES = {}


def _head_waves(device):
    if device not in _HEAD_WAVES:
        _HEAD_WAVES[device] = torch.cuda.get_device_properties(device).multi_processor_count // 2
    return _HEAD_WAVES[device]


def _full_head(data,cfg):
    qkv,pt=data["qkv"],data["page_table"]
    G=256;nc=128;L=8;device=qkv.device
    po=torch.empty((1,nc,128,64),dtype=torch.float32,device=device)
    ml=torch.empty((1,nc,128,2),dtype=torch.float32,device=device)
    _HEAD.set_cpol(0)
    # The last argument is the first-wave pair count: CTAs below the SM count run one per SM ahead of their
    # co-resident second-wave CTAs, so those pairs take 768 cached keys and the rest 512.
    _HEAD.full_cluster(qkv,data["seq_lens"],pt,data["k_cache"],data["v_cache"],data["cache_loc"],
        data["k_scale"],data["v_scale"],po,ml,cfg["sm_scale"]*cfg["qk_scale_factor"]*LOG2E,
        8,2,768,4,1,1,G,_head_waves(device))
    out=torch.empty((1,8,1024),dtype=torch.bfloat16,device=device)
    _FULLC.full_merge(po,ml,qkv,data["v_scale"],out,RMS_EPS,8,nc,208)
    return out

def _full_cluster(data,cfg):
    if (_HEAD_ENABLED and cfg["batch"]==1 and cfg["q_len"]==8
            and _full_grid(data["page_table"].shape[1],8,2,640)<=128):
        return _full_head(data,cfg)
    return _full_base(data,cfg)

# The five kernel families compile as one extension, one nvcc process per family.
_UNITS.clear()
_V, _STREAM, _VSLIDE, _FULLC, _D = [b() for b in (_v_module, _stream_module, _vslide_module, _fullc_module, _d_module)]
_HEAD = _head_module()
with ThreadPoolExecutor(1) as _pool:
    _UNITS_BUILD[:] = [_pool.submit(_build_units)]
    _UNITS_BUILD[0].result()
# Programmatic dependent launch for the attention kernels: each waits for the previous kernel only before its first
# qkv read, so its page-table and cached K/V loads overlap that kernel's tail. Off for this problem's own timing;
# a decode step that chains its kernels with PDL turns it on.
PDL = False
for _m in (_V, _STREAM, _VSLIDE, _FULLC, _D, _HEAD):
    _m.set_pdl(PDL)
# The L2 evict_first policy word that tcv_attn's producers pass to their K/V copies.
_V_POL = _V.tcv_l2_policy()


def _prewarm():
    """Every lazily built table, grid and workspace a scored shape reaches, built now so that a CUDA graph captured
    on a fresh input holds the kernels alone."""
    device = torch.device("cuda", torch.cuda.current_device())
    _inv_freq(ROPE_THETA, device)
    for batch in (16, 32):
        _flat_work(device, batch, FLAT_CONFIGS[FLAT_ROUTE[batch]][0])
        _vflat_work(device, batch, 8, VFLAT_CONFIGS[batch])
        _v_table(device, _v_grid(device), batch)
    _d_grid(device, DVARIANT)
    torch.cuda.synchronize()


ROPE_THETA = 500000.0
_prewarm()


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    if (cfg["window"] == 2048 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
            and cfg["page_size"] == 1 and length == 1):
        return _slide_decode(data, cfg)
    if (cfg["window"] == 2048 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
            and cfg["page_size"] == 1 and length == 8):
        return _slide_verify(data, cfg)
    if (cfg["window"] and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
            and length in (1, 8) and _slide_config(batch, length) is not None):
        return _slide(data, cfg)
    if (cfg["window"] == 0 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
            and cfg["page_size"] == 1 and batch == 1 and length in (1, 8)):
        return _full_cluster(data, cfg)
    if (cfg["window"] == 0 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
            and cfg["page_size"] != 1 and batch < 8 and length == 1):
        return _full_small(data, cfg)
    if (cfg["window"] == 0 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
            and length == 8 and batch <= 64):
        return _verify(data, cfg)
    if (cfg["window"] == 0 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
            and length == 1 and (DECODE_SK_MIN_BATCH <= batch or cfg["page_size"] == 1) and batch <= 64):
        return _decode_sk(data, cfg)

    if cfg["rope_theta"]:
        q, k = _qk_norm(hq, hkv, d)(qkv, data["positions"], _cos_sin(cfg["rope_theta"], d, device))
    else:
        q, k = _qk_norm(hq, hkv, d)(qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]

    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)

    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        # The 5.473 query factor is folded into the softmax scale, as SGLang does.
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
                      has_norm=True)
    return o.view(batch, length, hq * d)
