# okc: problem=muse_attention_decode
# SPDX-License-Identifier: Apache-2.0
# Attribution (Apache License 2.0, section 4): this file modifies, or builds on the design of, the works
# below; each entry names the modules concerned and what changed.
# - lee101/openkernels
#   - b1d, b1h, bds, d1f, vc: Apache License 2.0. Built on the design of lee101/openkernels attention v45
#     (https://github.com/lee101/openkernels, commit b962743, Copyright (c) lee101, Apache License 2.0; the repository's
#     LICENSE names no other holder) by the Open Kernel Lab.
# - vjeux/okc-2026
#   - vjeux: vjeux/okc-2026 muse_attention_decode.py
#     (https://github.com/vjeux/okc-2026/blob/f35a41e/muse_attention_decode.py, commit f35a41e), Copyright (c) vjeux,
#     Apache License 2.0: the full-layer kernel and its host planning (vjeux.cu, this file), built as two extensions.
#     What this code changes relative to that file:
#     - both extensions: the top-level names carry per-family names, and the extensions their own names, built by the
#       dispatch at its first call; the PyTorch fallback and kernel_fn are removed (the dispatch table routes only the
#       shapes below here); the host plan keeps only the branches these shapes take, and the launcher's first-call
#       attribute / occupancy block runs in prep_vj (prepare); the 2^24-poll deadlock watchdog runs an empty asm where
#       the original traps, its out-of-line call kept in every poll loop; the warp-specialized kernels' three cross-role
#       __syncthreads are one non-aligned barrier.sync 5 over all threads (xrole_sync); the producers issue
#       fence.proxy.async.shared::cta after their generic reads of a page-index slot (filled by cp.async.bulk), before
#       the barrier that frees it for the next bulk refill; each extension instantiates only the kernels its launcher
#       picks (vj3: the flat kernel at q_len 1 and 8; vjr: the flat q_len 8 kernel and the per-request q_len 8 kernels
#       with actual sequence lengths, plain or cooperative, with or without the one-tile fold), and the code only the
#       others used is removed: cluster mode (the DSMEM reduction, its launch attribute and parameters), the per-request
#       q_len 1 kernels, the per-request builds without the speculative length, the PDL launch.
#     - vj3 (decode 16|full, decode 32|full, verify 32|full): no further change.
#     - vjr (verify 1|full; VJ_V1F = 1, -Xcompiler=-fno-gnu-unique): every thread issues fence.acq_rel.gpu after its
#       merge reds / stores, before the CTA barrier and thread 0's acq_rel arrive; its build's flat q_len 8 kernel
#       merges through per-(CTA, request) slots of f16 O / l and FP32 (m, l) summed in a fixed order (det_rows) instead
#       of FP32 atomics.
#     - that flat q_len 8 kernel's cooperative finalize: thread 0 arrives at the grid counter first and the arrival rank
#       picks the CTA's rows (rank k: rows [kR, (k+1)R), one row per warp), so the last arrivers have no rows and exit;
#       a CTA with rows computes its row's request / slot run and prefetches its gate row before the wait (det_prep),
#       runs the row finalize once with every global access predicated off (det_fin: instruction-cache warm-up; skipped
#       by the last 32 ranks), then waits for the count and runs it for real, in det_rows' slot order (replays stay
#       bitwise identical).
#     - vjr's per-row readiness merge (the cooperative per-request q_len 8 grid): each warp publishes the rows it merged
#       instead of the CTA publishing once (its merge reds, a warp barrier, fence.acq_rel.gpu, then one relaxed red per
#       row of the keys it merged onto that row's counter, two parities by the epoch); CTAs without finalize rows exit
#       at once; each row's finalizer polls its own row's counter, and the finalize runs one predicated-off pass first
#       (instruction cache warm-up while it waits).
# - SGLang
#   - the stock path (dispatch): SGLang (https://github.com/sgl-project/sglang, commit a55ab7d5, Apache License 2.0):
#     the ops of the task's baseline (FusedQKNorm, store_cache, FA3 flash_attn_with_kvcache, rms_norm_gate), called for
#     the layouts the kernel modules are not tuned for. Design references: FlashAttention-3 (Tri Dao et al.,
#     BSD-3-Clause): E4M3 P before PV, warpgroup ping-pong.
# - ZhimaoL/sglang
#   - zhw: ZhimaoL/sglang okc_patch/_cuda_src_wst.py (https://github.com/ZhimaoL/sglang, branch x-vfgpdl of its okc
#     series), Apache License 2.0, as trimmed in keell0renz/muse-open-kernel-challenge (commit 890809c,
#     muse_attention_decode.py, Apache License 2.0): the kernel wst_ct14b, its launcher and its host scratch (zhw.cu,
#     this file). What this code changes relative to that file:
#     - the build switches resolved to the form that file builds (ZH_SCH=1: Schraudolph P; OKC_WST_ACC32=1: FP32
#       partials), the other branches and the exact-exp helpers removed; source lines rewrapped to 120 columns;
#     - the scratch (partials, tickets) sized per state for the config's batch instead of a module-level cache; the
#       route (batch 9 to 31, q_len 8, full layer) is the dispatch's row.
"""Gated attention decode (muse_attention_decode) on H200: kernel_fn dispatches each call by its config (ROUTES) to one
kernel module tuned for it, by batch band (BAND_TABLE): the batch-1 sliding clusters (b1d / b1h), the batched sliding
kernels (bds decode, vc verify), d1f (decode 1 full), zhw (verify full, batches 9-31) and vjeux's full-layer kernels
(vj3 / vjr); every other config (batches outside the table, page size 64, heads dp, ...) runs the SGLang ops of the
task's baseline.

A module's state is created at a config's first call (before any graph capture: the judge and the harness call
eagerly first), sized for its limits (Limits), and kept in _STATES; every extension is compiled at the first call,
in parallel (_ext).

File layout, top to bottom: the shared helpers (COMMON_CUH, the device helpers the CUDA sources below
include, and the host helpers); one section per kernel module, its top-level names prefixed with the
module's (b1d_build) and gathered at the section's end into a namespace (b1d.build), as the dispatch calls
them; then the dispatch. The modules, in order, with the scored shapes each serves:
    b1d    decode 1|sliding
    b1h    verify 1|sliding
    bds    decode 16|sliding, decode 32|sliding
    d1f    decode 1|full
    vc     verify 16|sliding, verify 32|sliding
    vjeux  vj3: decode 16|full, decode 32|full, verify 32|full; vjr: verify 1|full
    zhw    verify 16|full
"""

from types import SimpleNamespace
from typing import NamedTuple, TypedDict

import torch
from torch.utils.cpp_extension import load_inline


# ==================================================================================================== shared helpers
# Device helpers the CUDA sources below include, each held once: a module's source takes the string in place
# of its #include line.
COMMON_CUH = r"""// Device helpers shared by b1d, b1h, bds, vc and d1f (all __forceinline__).
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// 1 / (1 + 2^(-x log2 e)) by ex2.approx + rcp.approx (no IEEE division path)
__device__ __forceinline__ float sig_fast(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * x));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return r;
}
// RoPE angle pos * invf in fp32 (as the reference), cos / sin after an exact double-precision reduction
__device__ __forceinline__ void rope_cs2(float invf, int pos, float& sn, float& cs) {
  const float ang = (float)pos * invf;
  const double a = (double)ang, k = rint(a * 0.15915494309189535);
  __sincosf((float)(a - k * 6.283185307179586), &sn, &cs);
}
__device__ __forceinline__ uint32_t e2h(uint32_t two) {  // 2 x e4m3 (low 16 bits) -> f16x2
  __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xffff), __NV_E4M3);
  return *(uint32_t*)&r;
}
__device__ __forceinline__ uint32_t pk(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ uint32_t pk8(float a, float b, float c, float d) {  // 4 floats -> 4 x e4m3 (byte 0 = a)
  uint32_t r;
  asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\nmov.b32 %0, "
      "{l, h};\n}\n"
      : "=r"(r)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
// __nv_fp8_e4m3 constructor bytes (byte 0 = a)
__device__ __forceinline__ uint32_t f8x4(float a, float b, float c, float d) {
  __nv_fp8_e4m3 fa(a), fb(b), fc(c), fd(d);
  return (uint32_t)fa.__x | ((uint32_t)fb.__x << 8) | ((uint32_t)fc.__x << 16) | ((uint32_t)fd.__x << 24);
}
// wgmma shared-memory descriptors, K-major: 128 B swizzle with SBO 1024, 64 B swizzle with SBO 512
__device__ __forceinline__ uint64_t gdesc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t gdesc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
template <int ACC>
__device__ __forceinline__ void ss8(float* d, uint64_t da, uint64_t db) {  // S (+)= Q K^T, 8 keys, k32 (m64n8k32 e4m3)
  if constexpr (ACC == 0)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 0, 1, 1;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "l"(da), "l"(db));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 1, 1, 1;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "l"(da), "l"(db));
}
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void stsm4t(uint32_t a, const uint32_t* r) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(r[0]), "r"(r[1]),
               "r"(r[2]), "r"(r[3])
               : "memory");
}
// cp.async (L1-cached) of 8 bytes; shared-memory vector loads
__device__ __forceinline__ void st_cp8(uint32_t d, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(g) : "memory");
}
__device__ __forceinline__ uint2 st_ld8(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint4 st_ld16(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a)
               : "memory");
  return v;
}"""


# Host helpers the modules and the dispatch share.
LOG2E = 1.4426950408889634
NSDIV = 128  # d1f: page-table slots per split (its split count, and the dispatch's d1f predicate)


def rope_invf(theta, device):
    """RoPE inverse frequencies exactly as the reference builds them (fp32, the 32 pairs of head dim 64); theta 0: the
    kernels apply no rotation (the table is then ones)."""
    t = theta if theta else 1.0
    return (1.0 / (t ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()


def hopper():
    """Whether the current device is a Hopper GPU (sm_90): the kernels are built for sm_90a only."""
    return torch.cuda.get_device_capability() == (9, 0)


# ==================================================================================================== module b1d
# decode 1|sliding: gated GQA attention of one request (q_len 1, 16 query / 2 KV heads of 64, page size 1, a sliding
# window of at most 2048 keys) over the FP8 KV cache, the new token's K / V written to the cache, RMSNorm and the
# sigmoid gate: bf16 out [1, 1, 1024].
#
# How: two 16-CTA clusters (one graph node), cluster hk = KV head hk with its 8 query heads (the KV heads share
# nothing). Rank s of a cluster takes 1/16 of the window (at most 128 keys); ranks 0..7 own query head 8 hk + s. Each
# CTA (one warpgroup) derives its 8 query heads (RMSNorm, RoPE, f16), loads head hk's half of its keys' FP8 K / V rows
# into shared memory; each warp computes S^T = K Q^T over its own 32 keys as soon as they land (m16n8k16 mma.sync, E4M3
# converted exactly to f16, FP32 accumulators) and P with its own maximum (f16); after one CTA barrier each warp
# computes O^T for 16 dims over all keys, one HMMA chain per source warp combined with FP32 factors; the partials are
# pushed to the head owners with st.async into distributed shared memory, which fold them in a fixed order, normalize
# and gate. Why fast: one launch, each CTA streams half rows of 1/16 of the window, no CTA barrier ahead of the QK and
# no async-proxy fence, one warpgroup per SM, and the merge never leaves the cluster. Details: the header of the CUDA
# source.
#
# PDL form (`build(pdl=True)`, for a layer that launches this kernel right after its producer): griddepcontrol.wait and
# griddepcontrol.launch_dependents at kernel entry, and the programmatic stream serialization launch attribute next to
# the cluster attribute. The standard's preferred placement differs and is not implemented here: the page-table /
# metadata loads before the wait (with an order point), launch_dependents after the main loop. The judge file strips
# the PDL form (its SASS is the plain kernel's).
#
# The state holds no scratch (a launch reads only its arguments and the RoPE table); prepare sets the kernel's
# shared-memory and cluster attributes on the current device and checks that two 16-CTA clusters fit.

b1d_CUDA = r"""// decode 1|sliding (batch 1, q_len 1, 16 query / 2 KV heads of 64, page size 1, window W <= 2048
// keys) in two 16-CTA clusters, one per KV head: gated GQA attention over the FP8 KV cache; writes the new token's K /
// V row to the cache. Apache License 2.0 (see the file header); built on lee101/openkernels attention v45 by the Open
// Kernel Lab.
//
// What: out bf16 [1, 1, 1024] = sigmoid(gate) * RMSNorm(attention) per query head, from qkv bf16 [1, 2304] (16 query,
// 2 K, 2 V, 16 gate heads of 64) and the paged FP8 K / V caches. The new token (position seq) is attended from shared
// memory; its K (RMSNorm, RoPE) and V go, E4M3 with 1 / kv_scale, to cache row cache_loc at the end (never read here).
//
// Decomposition: cluster hk (16 CTAs x 128 threads) serves KV head hk, query heads 8 hk .. + 7; CTA rank s takes 1/16
// of the window [seq - W + 1, seq], each warp a quarter of that (<= 32 keys). Page-table entries load speculatively for
// seq = cap - 1 (CTA-uniform fallback). Each warp cp.asyncs head hk's 64 B of its K, then its V rows; the warp holding
// the new token (the "marker" row, -2) builds that row itself. The query (RMSNorm, RoPE) goes as f16 into a Q tile
// shared by a CTA barrier. As soon as its own K rows land, each warp computes S^T = K Q^T over its 32 keys by m16n8k16
// mma.sync (E4M3 converted exactly to f16, FP32 accumulators) and P = 2^(s - mu_w) with its own maximum (mu_w =
// max - 8, P <= 256) in f16, stored as P^T beside its maxima. After one CTA barrier each warp computes O^T for its 16
// dims over all 128 keys, one chain per source warp x combined in FP32 with the factors 2^(mu_x - mu) (mu = CTA
// maximum - 8); warp 1 forms l = ones x P^T the same way.
// Merge: rank r < 8 owns query head 8 hk + r; every rank st.asyncs each head's 64-dim O and (mu, l) into the owner's
// DSMEM inbox, completing on its mbarrier (16 senders x 264 B); owner warp 0 folds the senders in a fixed order (no
// atomics: replays are bitwise identical), then RMSNorm and the gate.
//
// Shared memory (offsets from the 1024-aligned base sb; 128 B swizzle on the K / V rows):
//   0       K rows [128 keys][128 B] (only head hk's 64 B filled); warp w's 32 rows at 4096 w
//   16384   V rows, same layout
//   40192   owner inbox: [16 senders][64] f32 O (dim order), then (at + 4096) [16 senders] (mu, l) f32 pairs
//   44416   owner mbarrier (ranks 0..7)
//   65536   Q tile: f16 [8 heads] rows of 144 B in B-fragment order (lane (g, t) reads dims 16 c + 4 t .. + 3)
//   67584   warp maxima f32 [8 heads][4 warps]
//   67840   P^T f16 [128 keys][8 heads] (16 B rows)
//   126976  dummy cp.async target of the marker row (128 B per warp)
//   128000  prologue inputs staged by cp.async (query, RoPE table, new K / V, cache_loc, gate)
//
// Why fast: one launch; each CTA streams 1/16 of one head's window; only shuffle -> select -> address -> cp.async
// depend on the first global loads; each warp's QK starts on its own K rows; per-warp maxima leave one CTA barrier
// after the landing and no async-proxy fence.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define D 64
""" + COMMON_CUH + r"""
struct C {
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;
  int maxp, L, W;
  long long nrows;  // page-table width (cap), new tokens (1), window, cache rows
  const __nv_bfloat16* qkv;
  const long long* loc;
  const float* invf;             // RoPE inverse frequencies
  float theta, qsc, kinv, vinv;  // RoPE theta (0: none), qk_scale_factor, 1 / kv_scale for the new K and V
  float qk;
  __nv_bfloat16* ob;  // score scale sm_scale * kv_scale * log2 e; output
};
__device__ __forceinline__ void st_cp16d(uint32_t d, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(g) : "memory");
}
// d += A B, m16n8k16 f16 -> FP32 (fragments: a0 (g, 2t..), a1 (g + 8, 2t..), a2 (g, 2t + 8..), a3 (g + 8, 2t + 8..);
// b0 (2t.., g), b1 (2t + 8.., g); d (g, 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1))
__device__ __forceinline__ void hmma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 x E4M3 -> two f16x2 (exact): lo = bytes 0, 1; hi = bytes 2, 3
__device__ __forceinline__ void e4x4(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l_, h_;\nmov.b32 {l_, h_}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l_;\ncvt.rn.f16x2.e4m3x2 %1, h_;\n}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(x));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__global__ void __launch_bounds__(128, 1) b1d(C p) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int hk = blockIdx.x >> 4;  // cluster hk = KV head hk
  const int s = blockIdx.x & 15;   // key range s; ranks 0..7 own query head 8 hk + s
  const int cap = p.maxp;          // page size 1 (dispatch contract)
  const int* ptb = p.pt;
  extern __shared__ __align__(128) uint8_t smem[];
  // 1024-aligned (128 B swizzle atoms)
  const uint32_t sb = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  const uint32_t ring = sb + w * 4096;  // this warp's 32 K rows; its V rows at + 16384
  const uint32_t bar = sb + 44416;
  int ncta = 0;
  auto part = [&](int lo, int n, int& ws_, int& we_) {  // CTA s, warp w share of [lo, lo + n)
    const int cs = lo + (int)((long long)n * s / 16), ce = lo + (int)((long long)n * (s + 1) / 16);
    ncta = ce - cs;
    ws_ = cs + (ce - cs) * w / 4;
    we_ = cs + (ce - cs) * (w + 1) / 4;
  };
  // ---- entry loads: seq and the speculative page-table entries, the first global accesses
  int seq;
  asm volatile("ld.global.s32 %0, [%1];\n" : "=r"(seq) : "l"(p.seq) : "memory");
  int ws = 0, we = 0, raw = -1;  // warp key range [ws, we); page-table entry of slot lane
  bool mk = false;
  {
    const int guess = cap - p.L, g0 = max(0, guess - p.W + 1), ng = max(0, guess - g0);
    part(g0, ng + 1, ws, we);  // [g0, guess] incl. the new-token marker at guess
    const int kp = ws + lane;
    if (kp < we && kp >= 0 && kp < guess && kp < cap) raw = ptb[kp];  // in-bounds speculative index only
    if (kp < we && kp == guess) raw = -2;  // marker: valid only under the guard (guess == seq)
    mk = kp < we && kp == guess;
  }
  const bool kspec = __any_sync(0xffffffffu, mk);  // this warp holds the (speculative) marker
  // KV issue bases, page-table independent and pinned above the entry barrier: lane copies 16 B chunk
  // cc = 4 hk + (lane & 3) of rows 8 i + lane / 4 (128 B swizzle); the marker row goes to a dummy target
  const int cc = 4 * hk + (lane & 3);
  uint32_t dkb = ring + (uint32_t)(lane >> 2) * 128u + (uint32_t)((cc ^ (lane >> 2)) << 4);
  uint32_t dmm = sb + 126976u + (uint32_t)w * 128u + (uint32_t)(lane & 3) * 16u;
  const uint8_t* gk = p.kc + cc * 16;
  const uint8_t* gv = p.vc + cc * 16;
  asm volatile("" : "+r"(dkb), "+r"(dmm), "+l"(gk), "+l"(gv));
  bool kmkf = false;  // this warp holds the new token's row
  uint2 qd = make_uint2(0, 0);
  float2 ivq2 = make_float2(0.f, 0.f);
  uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
  uint4 gpre = make_uint4(0, 0, 0, 0);
  long long lcn = 0;
  // ---- entry protocol: owner mbarrier init + arm; its cluster wait precedes the first remote st.async

  if (s < 8 && tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(4224) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  {  // prologue inputs (cp.async group 0), below the entry barrier so ptxas cannot hoist them above the entry loads
    const __nv_bfloat16* row0 = p.qkv;
    const uint32_t stg = sb + 128000u;
    st_cp8(stg + tid * 8, row0 + (8 * hk + (tid >> 4)) * D + (tid & 15) * 4);
    st_cp8(stg + 2048 + tid * 8, p.invf + (tid & 15) * 2);
    if (kspec) {  // lanes 16..31 repeat lanes 0..15
      const int h = hk, d0 = (lane & 15) * 4;
      st_cp8(stg + 4352 + lane * 8, row0 + 16 * D + h * D + d0);
      st_cp8(stg + 4608 + lane * 8, row0 + 18 * D + h * D + d0);
      if (lane == 0) st_cp8(stg + 4864, p.loc);
    }
    if (s < 8 && tid < 8) st_cp16d(stg + 4992 + tid * 16, row0 + (20 + 8 * hk + s) * D + 8 * tid);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  // ---- guard / fallback (CTA-uniform: every thread read the same seq)
  int rl = -1;  // cache row of slot lane: -1 none, -2 the new token
  {
    const bool guard = cap >= p.L && seq == cap - p.L;
    if (guard)
      rl = raw;  // [g0, guess) == [lo, seq): every index < seq
    else {       // fallback: real boundaries and page table; no speculative value survives
      const int lo = max(0, seq - p.W + 1), H = max(0, seq - lo);
      part(lo, H + 1, ws, we);
      const int kp = ws + lane;
      rl = kp < we ? (kp == seq ? -2 : ((kp >= 0 && kp < cap) ? ptb[kp] : -1)) : -1;
    }
  }
  if (rl >= 0 && (long long)rl >= p.nrows) rl = -1;  // reject rows beyond the cache
  if (rl < -2) rl = -1;
  // ---- KV issue: K rows (group 1), then V rows (group 2); invalid rows zero-filled, the marker row to the dummy
  {
    int rw[4];
#pragma unroll
    for (int i = 0; i < 4; i++) rw[i] = __shfl_sync(0xffffffffu, rl, i * 8 + (lane >> 2));
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(rw[i] == -2 ? dmm : dkb + 1024u * i),
                   "l"(gk + (size_t)max(rw[i], 0) * 128), "r"(rw[i] >= 0 ? 16 : 0)
                   : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile(
          "cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(rw[i] == -2 ? dmm : dkb + 16384u + 1024u * i),
          "l"(gv + (size_t)max(rw[i], 0) * 128), "r"(rw[i] >= 0 ? 16 : 0)
          : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  {
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    __syncwarp();  // cache_loc is staged by lane 0 and read by the warp's lanes
    const uint32_t stg = sb + 128000u;
    qd = st_ld8(stg + tid * 8);
    {
      const uint2 f = st_ld8(stg + 2048 + tid * 8);
      ivq2 = make_float2(__uint_as_float(f.x), __uint_as_float(f.y));
    }
    if (kspec) {
      kraw = st_ld8(stg + 4352 + lane * 8);
      vraw = st_ld8(stg + 4608 + lane * 8);
      {
        const uint2 f = st_ld8(stg + 4864);
        lcn = (long long)(((unsigned long long)f.y << 32) | f.x);
      }
    }
    if (s < 8 && tid < 8) gpre = st_ld16(stg + 4992 + tid * 16);
  }

  uint32_t kb4 = 0, vb4 = 0;
  const uint32_t qtile = sb + 65536;
  // ---- prologue, in the KV trip's shadow: the query (all threads) and the new key (marker warp, same RoPE angles)
  {
    const bool kmk = __any_sync(0xffffffffu, rl == -2);
    kmkf = kmk;
    if (kmk && !kspec) {  // the guard failed and the marker moved here: late loads
      const int h = hk, d0 = (lane & 15) * 4;
      kraw = *(const uint2*)(p.qkv + 16 * D + h * D + d0);
      vraw = *(const uint2*)(p.qkv + 18 * D + h * D + d0);
      lcn = p.loc[0];
    }
    float sn2[2] = {0.f, 0.f}, cs2v[2] = {1.f, 1.f};  // RoPE angles of position seq, pairs 2 (tid & 15) + {0, 1}
    if (p.theta > 0.f) {
      rope_cs2(ivq2.x, seq, sn2[0], cs2v[0]);
      rope_cs2(ivq2.y, seq, sn2[1], cs2v[1]);
    }
    {  // 4 query values: RMSNorm over the 16 lanes of the head, RoPE, f16 into the Q tile
      const __nv_bfloat162* qb = (const __nv_bfloat162*)&qd;
      const float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
      float x[4] = {f0.x, f0.y, f1.x, f1.y};
      float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss / D + 1e-5f);  // qsc folded into the score scale
#pragma unroll
      for (int i = 0; i < 4; i++) x[i] *= rn;
      if (p.theta > 0.f) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const float e = x[i], o = x[i + 1];
          x[i] = e * cs2v[i >> 1] - o * sn2[i >> 1];
          x[i + 1] = e * sn2[i >> 1] + o * cs2v[i >> 1];
        }
      }
      {  // dims 4 j .. + 3 (j = tid & 15) at byte 32 (j & 3) + 8 (j >> 2) of head row tid >> 4: lane (g, t) then reads
         // its 4 chunks' dims 16 c + 4 t .. + 3 of head g as 32 B
        const int j = tid & 15;
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(qtile + (tid >> 4) * 144 + (j & 3) * 32 + (j >> 2) * 8),
                     "r"(pk(x[0], x[1])), "r"(pk(x[2], x[3]))
                     : "memory");
      }
    }
    if (kmk) {  // marker warp: the new K / V row's head-hk half (lanes 0..15) into its ring slot
      const int h = hk, d0 = (lane & 15) * 4;
      float k[4], v[4], ss = 0.f;
      const __nv_bfloat16* kr = (const __nv_bfloat16*)&kraw;
      const __nv_bfloat16* vr = (const __nv_bfloat16*)&vraw;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        k[i] = __bfloat162float(kr[i]);
        v[i] = __bfloat162float(vr[i]);
        ss += k[i] * k[i];
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; i++) k[i] *= rn;
      if (p.theta > 0.f) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const float e = k[i], o = k[i + 1];
          k[i] = e * cs2v[i >> 1] - o * sn2[i >> 1];
          k[i + 1] = e * sn2[i >> 1] + o * cs2v[i >> 1];
        }
      }
      kb4 = 0;
      vb4 = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        __nv_fp8_e4m3 fk(k[i] * p.kinv), fv(v[i] * p.vinv);
        kb4 |= (uint32_t)fk.__x << (8 * i);
        vb4 |= (uint32_t)fv.__x << (8 * i);
      }
      {
        const int rm = __ffs(__ballot_sync(0xffffffffu, rl == -2)) - 1, c4 = h * 4 + (d0 >> 4);
        const uint32_t da = ring + rm * 128 + ((c4 ^ (rm & 7)) << 4) + (d0 & 15);
        if (lane < 16) {
          asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(da), "r"(kb4) : "memory");
          asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(da + 16384u), "r"(vb4) : "memory");
        }
      }
    }
  }
  __syncthreads();  // the Q tile, in the KV trip's shadow
  const uint32_t mxs = sb + 67584u, ptile = sb + 67840u;  // warp maxima [head][warp] f32; P^T [key][head] f16
  // ---- attention: per-warp S^T and P^T, one CTA barrier, then O^T for the warp's 16 dims over all 128 keys
  {
    const int h = hk;
    // Q^T B fragments, chunk c: qf[2 c] = dims 16 c + 4 t, + 1 of head g, qf[2 c + 1] = + 2, + 3
    uint32_t qf[8];
    {
      const uint4 u0 = st_ld16(qtile + g * 144 + t * 32), u1 = st_ld16(qtile + g * 144 + t * 32 + 16);
      qf[0] = u0.x;
      qf[1] = u0.y;
      qf[2] = u0.z;
      qf[3] = u0.w;
      qf[4] = u1.x;
      qf[5] = u1.y;
      qf[6] = u1.z;
      qf[7] = u1.w;
    }
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");  // this thread's K rows (the V rows may still fly)
    __syncwarp();                                           // the warp's K rows (the marker K row is its own store)
    // S^T, m-tile m = the warp's keys 16 m .. + 15: [0] head 2t key 16m+g, [1] head 2t+1, [2] / [3] key 16m+8+g
    float s4[2][4];
    {
      float sa[2][2][4];  // [m][chunk pair][d]: two 2-long accumulator chains per m-tile
#pragma unroll
      for (int m = 0; m < 2; m++)
#pragma unroll
        for (int q = 0; q < 2; q++)
#pragma unroll
          for (int i = 0; i < 4; i++) sa[m][q][i] = 0.f;
#pragma unroll
      // ldmatrix x4 #i: m-tile i >> 1, chunks 2 (i & 1) + {0, 1}; keys 16 m + {0..7, 8..15}
      for (int i = 0; i < 4; i++) {
        const int m = i >> 1, cb = 2 * (i & 1);
        const int kl = 16 * m + 8 * ((lane >> 3) & 1) + (lane & 7), ch = 4 * h + cb + (lane >> 4);
        uint32_t r[4];
        ldsm4(ring + (uint32_t)kl * 128u + (uint32_t)((ch ^ (lane & 7)) << 4), r);
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          // A: rows = keys; columns 2t, 2t+1 = dims 16c+4t, +1; 2t+8, 2t+9 = dims 16c+4t+2, +3
          const int c = cb + cc;
          uint32_t a[4];
          e4x4(r[2 * cc], a[0], a[2]);
          e4x4(r[2 * cc + 1], a[1], a[3]);
          hmma(sa[m][c >> 1], a, qf[2 * c], qf[2 * c + 1]);
        }
      }
#pragma unroll
      for (int m = 0; m < 2; m++)
#pragma unroll
        for (int i = 0; i < 4; i++) s4[m][i] = sa[m][0][i] + sa[m][1][i];
    }
    {  // slot r of the warp's 32 is valid iff r < its key count
      const int cnt = we - ws;
      if (cnt < 32) {
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
          for (int i = 0; i < 4; i++)
            if (16 * m + 8 * (i >> 1) + g >= cnt) s4[m][i] = -INFINITY;
      }
    }
    float mx[2];  // this warp's maximum of heads 2t + e
#pragma unroll
    for (int e = 0; e < 2; e++) mx[e] = fmaxf(fmaxf(s4[0][e], s4[0][2 + e]), fmaxf(s4[1][e], s4[1][2 + e]));
#pragma unroll
    for (int o = 4; o < 32; o <<= 1)
#pragma unroll
      for (int e = 0; e < 2; e++) mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], o));
    const float qk2 = p.qk * p.qsc;
    // P = 2^(s - mu_w) with the warp's own maximum (mu_w = max - 8: P <= 256), f16 P^T rows; the maxima [head][warp]
    {
      float muw[2];
#pragma unroll
      for (int e = 0; e < 2; e++) muw[e] = mx[e] == -INFINITY ? 0.f : mx[e] * qk2 - 8.f;
#pragma unroll
      for (int m = 0; m < 2; m++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const float p0 = ex2(fmaf(s4[m][2 * hh], qk2, -muw[0])), p1 = ex2(fmaf(s4[m][2 * hh + 1], qk2, -muw[1]));
          const int key = 32 * w + 16 * m + 8 * hh + g;
          asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(ptile + (uint32_t)key * 16u + (uint32_t)t * 4u),
                       "r"(pk(p0, p1))
                       : "memory");
        }
      if (g == 0) {
#pragma unroll
        for (int e = 0; e < 2; e++)
          asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(mxs + (uint32_t)((2 * t + e) * 4 + w) * 4u), "f"(mx[e])
                       : "memory");
      }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();  // P^T of all 128 keys, the warp maxima, every V row of the CTA
    float O[4];                  // O^T: [0] dim 16w+2g head 2t, [1] head 2t+1, [2] dim 16w+2g+1 head 2t, [3] head 2t+1
    float L[2] = {0.f, 0.f};     // warp 1: l of heads 2t + e
    float M[2], mu[2], f[4][2];  // heads 2t + e: CTA maximum, mu, factors 2^(mu_x - mu) of source warp x
    {
      // P^T B fragments, k-chunk kc: pb[2 kc], pb[2 kc + 1] (keys 16 kc + 2t, +1 / + 8 + 2t, + 9 of head g)
      uint32_t pb[16];
#pragma unroll
      for (int i = 0; i < 4; i++) ldsm4t(ptile + (uint32_t)(32 * i + 8 * (lane >> 3) + (lane & 7)) * 16u, pb + 4 * i);
      // V^T A fragments (E4M3): ldmatrix.trans of the key rows, chunk 4 hk + w (dims 16 w .. + 15)
      uint32_t vr[16];
#pragma unroll
      for (int i = 0; i < 4; i++) {  // #i: k-chunks 2i + {0, 1} (lane >> 4), keys + {0..7, 8..15} ((lane >> 3) & 1)
        const int j = 32 * i + 16 * (lane >> 4) + 8 * ((lane >> 3) & 1) + (lane & 7);
        ldsm4t(sb + 16384u + (uint32_t)j * 128u + (uint32_t)(((4 * h + w) ^ (lane & 7)) << 4), vr + 4 * i);
      }
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const uint4 v = st_ld16(mxs + (uint32_t)(2 * t + e) * 16u);
        const float mw[4] = {__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w)};
        M[e] = fmaxf(fmaxf(mw[0], mw[1]), fmaxf(mw[2], mw[3]));
        mu[e] = M[e] == -INFINITY ? 0.f : M[e] * qk2 - 8.f;
#pragma unroll
        // <= 1; 0 for an empty warp
        for (int x = 0; x < 4; x++) f[x][e] = mw[x] == -INFINITY ? 0.f : ex2((mw[x] * qk2 - 8.f) - mu[e]);
      }
      float oa[4][4];  // one chain per source warp x (k-chunks 2x, 2x + 1)

#pragma unroll
      for (int x = 0; x < 4; x++)
#pragma unroll
        for (int i = 0; i < 4; i++) oa[x][i] = 0.f;
#pragma unroll
      // trans: lane holds keys 2t, 2t+1 x dims 2g, 2g+1 -> rows g = dim 16w + 2g, g + 8 = dim 16w + 2g + 1
      for (int kc = 0; kc < 8; kc++) {
        const uint32_t r0 = __byte_perm(vr[2 * kc], 0, 0x3120), r1 = __byte_perm(vr[2 * kc + 1], 0, 0x3120);
        uint32_t va[4];
        e4x4(r0, va[0], va[1]);
        e4x4(r1, va[2], va[3]);
        hmma(oa[kc >> 1], va, pb[2 * kc], pb[2 * kc + 1]);
      }
      if (w == 1) {  // l = ones x P^T, one chain per source warp, combined as O
        const uint32_t ones[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
        float la[4][4];
#pragma unroll
        for (int x = 0; x < 4; x++)
#pragma unroll
          for (int i = 0; i < 4; i++) la[x][i] = 0.f;
#pragma unroll
        for (int kc = 0; kc < 8; kc++) hmma(la[kc >> 1], ones, pb[2 * kc], pb[2 * kc + 1]);
#pragma unroll
        for (int e = 0; e < 2; e++)
          L[e] = fmaf(f[1][e], la[1][e], f[0][e] * la[0][e]) + fmaf(f[3][e], la[3][e], f[2][e] * la[2][e]);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {  // fixed order: (x0 + x1) + (x2 + x3), columns 2t + (i & 1)
        const int e = i & 1;
        O[i] = fmaf(f[1][e], oa[1][i], f[0][e] * oa[0][i]) + fmaf(f[3][e], oa[3][i], f[2][e] * oa[2][i]);
      }
    }
    // entry rendezvous (owners' barriers initialized)
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#pragma unroll
    for (int e = 0; e < 2; e++) {  // to owner r = 2t + e: dims 16w + 2g, + 1
      const int r = 2 * t + e;
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                   : "=r"(ra)
                   : "r"(sb + 40192u + (uint32_t)(s * 64 + 16 * w + 2 * g) * 4u), "r"(r));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(bar), "r"(r));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(ra),
                   "r"(__float_as_uint(O[e])), "r"(__float_as_uint(O[2 + e])), "r"(rb)
                   : "memory");
    }
    if (w == 1 && g == 0) {
#pragma unroll
      for (int e = 0; e < 2; e++) {  // (m, l) of head r = 2t + e
        const int r = 2 * t + e;
        const float mo = M[e] == -INFINITY ? -INFINITY : mu[e];
        uint32_t rm, rb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                     : "=r"(rm)
                     : "r"(sb + 40192u + 4096u + (uint32_t)s * 8u), "r"(r));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(bar), "r"(r));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(rm),
                     "r"(__float_as_uint(mo)), "r"(__float_as_uint(L[e])), "r"(rb)
                     : "memory");
      }
    }
  }
  float sg8[8];  // the fold lane's 8 gate sigmoids, while the inbox fills
  if (s < 8) {   // ---- owners: query head 8 hk + s
    if (tid < 8) {
      const __nv_bfloat16* gq = (const __nv_bfloat16*)&gpre;
#pragma unroll
      for (int i = 0; i < 8; i++) sg8[i] = sig_fast(__bfloat162float(gq[i]));
    }
    {
      uint32_t done = 0;
      while (!done)
        asm volatile(
            "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 "
            "%0, 1, 0, P_;\n}\n"
            : "=r"(done)
            : "r"(bar), "r"(0)
            : "memory");
    }
    // fold: lane 8 qr + o takes senders 4 qr .. + 3 (in order), dims 8 o .. + 7; two butterflies combine the quarters
    if (tid < 32) {
      const int o = tid & 7, qr = tid >> 3;
      const float* ib = (const float*)(smem + (sb - (uint32_t)__cvta_generic_to_shared(smem)) + 40192);
      float4 mq[8], va[4], vb[4];
      float2 mlk[4];
#pragma unroll
      for (int i = 0; i < 8; i++) mq[i] = ((const float4*)(ib + 1024))[i];
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const int k = 4 * qr + kk;
        va[kk] = ((const float4*)(ib + k * 64))[2 * o];
        vb[kk] = ((const float4*)(ib + k * 64))[2 * o + 1];
        mlk[kk] = *(const float2*)(ib + 1024 + 2 * k);
      }
      float t8[8];
#pragma unroll
      for (int i = 0; i < 8; i++) t8[i] = fmaxf(mq[i].x, mq[i].z);
#pragma unroll
      for (int i = 0; i < 4; i++) t8[i] = fmaxf(t8[i], t8[i + 4]);
      const float Mo = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
      float a[9];
#pragma unroll
      for (int i = 0; i < 9; i++) a[i] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const float wt = mlk[kk].x == -INFINITY ? 0.f : ex2(mlk[kk].x - Mo);
        a[0] += wt * va[kk].x;
        a[1] += wt * va[kk].y;
        a[2] += wt * va[kk].z;
        a[3] += wt * va[kk].w;
        a[4] += wt * vb[kk].x;
        a[5] += wt * vb[kk].y;
        a[6] += wt * vb[kk].z;
        a[7] += wt * vb[kk].w;
        a[8] += wt * mlk[kk].y;
      }
#pragma unroll
      for (int i = 0; i < 9; i++) a[i] += __shfl_xor_sync(0xffffffffu, a[i], 8);
#pragma unroll
      for (int i = 0; i < 9; i++) a[i] += __shfl_xor_sync(0xffffffffu, a[i], 16);
      const float vl = p.vinv * a[8];  // rmsnorm(c a) = a rsqrt(mean(a^2) + eps / c^2): no 1 / l
      float ss = ((a[0] * a[0] + a[1] * a[1]) + (a[2] * a[2] + a[3] * a[3])) +
                 ((a[4] * a[4] + a[5] * a[5]) + (a[6] * a[6] + a[7] * a[7]));
#pragma unroll
      for (int x = 1; x < 8; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
      // no denormal fix-up (arg >= eps (vinv l)^2)
      float rn;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(ss * (1.f / D) + 1e-5f * vl * vl));
      if (qr == 0) {
        uint32_t ov[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const __nv_bfloat162 b2 =
              __floats2bfloat162_rn(a[2 * i] * rn * sg8[2 * i], a[2 * i + 1] * rn * sg8[2 * i + 1]);
          ov[i] = *(const uint32_t*)&b2;
        }
        *(uint4*)(p.ob + (8 * hk + s) * 64 + 8 * o) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      }
    }
  }
  if (kmkf && lane < 16) {  // the marker warp, sole writer of the new row's head-hk half
    const int h = hk, d0 = (lane & 15) * 4;
    *(uint32_t*)(p.kc + (size_t)lcn * 128 + h * D + d0) = kb4;
    *(uint32_t*)(p.vc + (size_t)lcn * 128 + h * D + d0) = vb4;
  }
}

#define B1D_NAT 1  // launch attributes: the cluster
static cudaLaunchConfig_t b1d_cfg(cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(32);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 196608;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = B1D_NAT;
  return cfg;
}
int64_t prep_d() {  // returns the resident 16-CTA clusters (0: setup failed)

  if (cudaFuncSetAttribute(b1d, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  if (cudaFuncSetAttribute(b1d, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  cudaLaunchAttribute at[B1D_NAT];
  cudaLaunchConfig_t cfg = b1d_cfg(0, at);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)b1d, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n;
}
void run_d(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
           torch::Tensor seq, torch::Tensor invf, torch::Tensor ob,
           double theta, double qsc, double kvs, double qk, int64_t W) {
  C p = {};
  p.kc = (const uint8_t*)kc.data_ptr();
  p.vc = (const uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.maxp = (int)pt.size(1);
  p.L = 1;
  p.W = (int)W;
  p.nrows = kc.numel() / 128;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = (const long long*)loc.data_ptr<int64_t>();
  p.invf = invf.data_ptr<float>();
  p.theta = (float)theta;
  p.qsc = (float)qsc;
  p.kinv = (float)(1.0 / kvs);
  p.vinv = (float)(1.0 / kvs);
  p.qk = (float)qk;
  p.ob = (__nv_bfloat16*)ob.data_ptr();
  cudaLaunchAttribute at[B1D_NAT];
  cudaLaunchConfig_t cfg = b1d_cfg(at::cuda::getCurrentCUDAStream(), at);
  cudaError_t e = cudaLaunchKernelEx(&cfg, b1d, p);
  TORCH_CHECK(e == cudaSuccess, "b1d launch: ", cudaGetErrorString(e));
}
"""

b1d_SHAPES = ["decode 1|sliding"]  # batch 1, q_len 1, 16 / 2 heads of 64, page size 1, window 1..2048, any context
b1d_DETERMINISTIC = True  # the head owners fold the 16 partials in a fixed order
b1d_NAME = "attn_decode1_sliding_c4"  # the extension (load_inline name)
b1d_DECL = (
    "int64_t prep_d(); void run_d(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, "
    "torch::Tensor pt, "
    "torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, {}double theta, double qsc, double kvs, double qk, "
    "int64_t W);"
)


def b1d__load(name, defines=(), decl_extra=""):
    return load_inline(
        name,
        cpp_sources=b1d_DECL.format(decl_extra),
        cuda_sources=b1d_CUDA,
        functions=["prep_d", "run_d"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def b1d_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        raise ValueError("b1d: this file carries no PDL form")
    return b1d__load(b1d_NAME)


def b1d_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), its launch attributes and the 16-CTA cluster
    residency check, the RoPE table."""
    if (limits.batch, limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size) != (
        1,
        1,
        16,
        2,
        64,
        1,
    ) or not 0 < limits.window <= 2048:
        raise ValueError(f"b1d: {limits} is outside decode 1|sliding")
    ext = b1d_build(pdl=pdl) if ext is None else ext
    if ext.prep_d() < 2:
        raise RuntimeError("b1d: two 16-CTA clusters not co-resident")
    return {"ext": ext, "invf": rope_invf(limits.rope_theta, limits.device)}


def b1d_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [1, 1, 1024]."""
    cfg = x["config"]
    args = (x["qkv"], x["cache_loc"], x["k_cache"], x["v_cache"], x["page_table"], x["seq_lens"], state["invf"], out)
    ks = float(cfg["kv_scale"])
    tail = (
        float(cfg["rope_theta"]),
        float(cfg["qk_scale_factor"]),
        ks,
        float(cfg["sm_scale"]) * ks * LOG2E,
        int(cfg["window"]),
    )
    state["ext"].run_d(*args, *tail)
    return out


def b1d_kernel_fn(data, state):
    return b1d_run(state, data, torch.empty((1, 1, 16 * 64), dtype=torch.bfloat16, device=data["qkv"].device))




b1d = SimpleNamespace(DETERMINISTIC=b1d_DETERMINISTIC, SHAPES=b1d_SHAPES, build=b1d_build, kernel_fn=b1d_kernel_fn,
                      prepare=b1d_prepare, run=b1d_run)


# ==================================================================================================== module b1h
# verify 1|sliding: gated GQA attention of one request's 8 new tokens (q_len 8, 16 query / 2 KV heads of 64, page size
# 1, a sliding window of at most 2048 keys) over the FP8 KV cache, the new tokens' K / V written to the cache, RMSNorm
# and the sigmoid gate: bf16 out [1, 8, 1024].
#
# How: four 16-CTA clusters (one graph node), cluster c = KV head c & 1 with its 8 query heads for tokens 4 (c >> 1) ..
# + 3 (the clusters share nothing), one warpgroup per CTA: rank s takes 1/16 of the window (at most 128 keys) for its 4
# tokens x 8 query heads, one useful token per warp in the 64-row wgmma tile (the other 8 rows of each warp's 16 are
# zero padding); rank 15 also builds and attends the block's own 8 keys (the token-0 clusters store them). Q K^T and P V
# run on e4m3 wgmmas (FP32 accumulators, E4M3 P); the partials are pushed with one level of st.async to the row owners
# (every rank owns query head 8 hk + (s & 7) for 2 of its cluster's 4 tokens), which fold the 16 partials in a fixed
# order, normalize and gate. Why fast: one launch over the whole window, one warpgroup per SM with half the scalar
# softmax chain per warp (the post-landing chain is partly issue-bound), the page-table loads first and the KV copies
# right behind them, the merge in distributed shared memory. Details: the header of the CUDA source.
#
# PDL form (`build(pdl=True)`, for a layer whose predecessor writes only qkv): everything that reads no qkv runs before
# griddepcontrol.wait (seq and the page table, mbarrier init, the cluster arrive, the RoPE table, every K / V history
# copy); after it, launch_dependents and the qkv reads (into registers); no global store precedes the wait. The
# programmatic stream serialization attribute sits next to the cluster attribute. The judge file strips the PDL form.
#
# The state holds no scratch (a launch reads only its arguments and the RoPE table); prepare sets the kernel's
# shared-memory and cluster attributes on the current device and checks that four 16-CTA clusters fit.

b1h_CUDA = r"""// verify 1|sliding (batch 1, q_len 8, 16 query / 2 KV heads of 64, page size 1, window W <= 2048
// keys) in four 16-CTA clusters: gated GQA attention of 8 new tokens over the FP8 KV cache; writes the new tokens' K /
// V rows to the cache. Apache License 2.0 (see the file header): built on the design of lee101/openkernels attention
// v45 by the Open Kernel Lab.
//
// What: qkv bf16 [8, 2304] (per token 16 Q, 2 K, 2 V, 16 gate heads) -> bf16 [1, 8, 1024] = sigmoid(gate) *
// RMSNorm(attention). Token j (position seq + j) attends history keys [seq + j - W + 1, seq) and new tokens 0 .. j.
// The new K (RMSNorm, RoPE) and V, E4M3 with 1 / kv_scale, go to cache rows cache_loc at the end (unread here).
//
// Decomposition: one warpgroup per CTA. Cluster c: KV head hk = c & 1, tokens tb .. tb + 3, tb = 4 (c >> 1); clusters
// never talk. Rank s takes 1/16 of token 0's history window (<= 128 keys, two 64-key blocks). wgmma row 16 w + g =
// token tb + w, query head 8 hk + g; rows 16 w + 8 + g are zero padding (dropped). Rank 15 also builds and attends
// head hk's half of the 8 new K / V rows; only the tb = 0 clusters store them.
//   - entry: seq and the page-table entries for the guess seq = cap - 8 load first; if seq differs, the CTA reloads
//     the real window (CTA-uniform). Only compare -> ballot -> shuffle -> address -> cp.async depend on the page table.
//     Q, RoPE frequencies, new K / V, cache_loc and gate inputs are staged by cp.async behind those loads;
//   - Q prep (RMSNorm, RoPE, E4M3) overlaps the KV copies;
//   - S = Q K^T (m64n64k32 e4m3); V^T transposed while it runs; masks skipped (CTA-uniformly) when every slot is valid
//     for every token; P = 2^(s - m), part MUFU, part f16 polynomial on the FMA pipe; E4M3 P in registers; O = P V and
//     l = P x ones in one accumulator chain.
// Merge: rank s owns query head 8 hk + (s & 7), tokens tb + 2 (s >> 3) + {0, 1}. Unnormalized O (|O| <= 136 x 448 <
// f16 max) as f16 plus (m, l) go to the owner by st.async into DSMEM, completing on its mbarrier. Fold warp w < 2
// folds one token: weights 2^(m_k - M), fixed-order sums (no atomics: replays are bitwise identical), RMSNorm, gate.
//
// Shared memory (offsets from the 1024-aligned base sb; 128 B swizzle on K / V rows and Q, 64 B on V^T):
//   0       history blocks b = 0, 1 at 16384 b: K rows [64 keys][128 B], V rows at + 8192
//   32768   H_NTB  new-token K block [8][128 B]
//   40960   H_QS   Q tile [64 rows][128 B]
//   49152   H_VF   V^T tiles: blocks 0, 1, new tokens (4096 B each)
//   61440   H_ONES e4m3 ones for the row sums
//   62464   H_TB   RoPE table [8 tokens][32 pairs] (sin, cos)
//   65536   H_INB  owner inbox: [2 tokens][16 ranks][64] f16 O, then (+ 4096) [2][16] (m, l) f32
//   82944   H_BAR  owner mbarrier
//   83968   H_STG  staged prologue inputs (later: the sigmoid pin)
// K / V rows and Q use head hk's 64 B of each 128 B row.
//
// Why fast: one launch over 64 SMs, each CTA streams head hk's half of 1/16 of the window; one warp per scheduler (the
// post-landing chain is partly issue-bound, so each warp carries one useful token); KV copies issue right behind the
// page-table loads; FP8 tensor cores for both products; the merge stays in each cluster.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define D 64
""" + COMMON_CUH + r"""
struct CV {
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;  // K / V caches, page table, seq_lens
  const __nv_bfloat16* qkv;
  const long long* loc;
  const float* invf;
  __nv_bfloat16* ob;
  int maxp, W;
  unsigned nrows;  // cache rows, clamped to INT_MAX
  // theta 0: no RoPE; vscale unread (keeps qk's parameter offset); qk = sm_scale * kv_scale * qk_scale_factor * log2 e
  float theta, kinv, vinv, vscale, qk;
};
// m64n64k32 accumulator operands: read-write (V1_WG_S), write-only (V1_WG_SO), operand numbers (V1_WG_D)
#define V1_WG_S(d)                                                                                            \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),  \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define V1_WG_SO(d)                                                                                           \
  "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), \
      "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]),  \
      "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), \
      "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
#define V1_WG_D                                                                                                      \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%" \
  "30,%31}"
template <int ACC>
// S (+)= Q K^T, A and B in smem
__device__ __forceinline__ void v1_ss64(float* d, uint64_t da, uint64_t db) {
  if constexpr (ACC == 0)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " V1_WG_D ", %32, %33, 0, 1, 1;\n"
                 : V1_WG_SO(d)
                 : "l"(da), "l"(db));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " V1_WG_D ", %32, %33, 1, 1, 1;\n"
                 : V1_WG_S(d)
                 : "l"(da), "l"(db));
}
// O (+ if sd)= P V, A (P) in registers
__device__ __forceinline__ void v1_rs64(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " V1_WG_D
               ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : V1_WG_S(d)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
// row sums (+ if sd)= P x ones, m64n8k32
__device__ __forceinline__ void v1_rs8(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
// 64-key V block (128 B swizzle) -> K-major SW64 V^T tile; warp w: keys 16 w .. + 15. Dim d goes to V^T row rho(d)
// (within each 16: dims {0,1,4,5,8,9,12,13} -> rows 0..7, the rest -> 8..15); the push and the fold follow O's column
// order.
__device__ __forceinline__ void v1_vt(uint32_t vrows, uint32_t vt, uint32_t la_off, uint32_t sa_off) {
  const uint32_t la = vrows + la_off;
  uint32_t x[8], y[8];
  ldsm4(la, x);
  ldsm4(la ^ 32u, x + 4);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    y[2 * q] = __byte_perm(x[2 * q], x[2 * q + 1], 0x5140);
    y[2 * q + 1] = __byte_perm(x[2 * q], x[2 * q + 1], 0x7362);
  }
  stsm4t(vt + sa_off, y);
  stsm4t(vt + sa_off + 2048, y + 4);
}
// shared-memory offsets from sb (header layout)
#define H_NTB 32768u
#define H_QS 40960u
#define H_VF 49152u
#define H_VNT 57344u  // new-token V^T tile
#define H_ONES 61440u
#define H_TB 62464u
#define H_INB 65536u
#define H_BAR 82944u
#define H_STG 83968u
#define H_SMEM 175104  // over half an SM's shared memory: one CTA per SM
#define H_TX 4352      // bytes per owner
// (2^a, 2^b) as f16x2 on the FMA pipe (a, b <= ~0): 2^rint(x) via exponent bits, 2^f quadratic on [-0.5, 0.5]
__device__ __forceinline__ uint32_t h_ex2h(float a, float b) {
  __half2 x = __hmax2(__floats2half2_rn(a, b), __float2half2_rn(-14.f));
  const __half2 M = __float2half2_rn(1039.f);
  const __half2 r = __hadd2(x, M);  // 1024 + 15 + rint(x)
  const __half2 f = __hsub2(x, __hsub2(r, M));
  const __half2 q =
      __hfma2(__hfma2(__float2half2_rn(0.24203533f), f, __float2half2_rn(0.70360118f)), f, __float2half2_rn(1.f));
  const uint32_t sc = (*(const uint32_t*)&r << 10) & 0x7C007C00u;  // biased exponent 15 + n
  const __half2 y = __hmul2(q, *(const __half2*)&sc);
  return *(const uint32_t*)&y;
}
__device__ __forceinline__ uint32_t h_pk8h(uint32_t lo, uint32_t hi) {  // two f16x2 -> 4 x e4m3 (byte 0 = lo.x)
  uint32_t r;
  asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f16x2 l, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 h, %2;\nmov.b32 %0, {l, "
      "h};\n}\n"
      : "=r"(r)
      : "r"(lo), "r"(hi));
  return r;
}
__device__ __forceinline__ void st_cp16(uint32_t d, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void st_cp4(uint32_t d, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(g) : "memory");
}
// useful row g's f16 O and (m, l) to its owner (ra, rb: inbox, mbarrier): O[token w & 1][rank s][64] (V^T row
// order), (m, l)[token][s] at + 4096
__device__ __forceinline__ void h_push(const float (&o)[32], const float (&mq)[2], const float (&lacc)[4], uint32_t ra,
                                       uint32_t rb, int w, int t, int s) {
#pragma unroll
  for (int hh = 0; hh < 1; hh++) {
    const int tok = w & 1;
#pragma unroll
    for (int WG = 0; WG < 2; WG++) {
      uint32_t q[4];
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int jx = 2 * WG + u;
        q[2 * u] = pk(o[8 * jx + 2 * hh], o[8 * jx + 2 * hh + 1]);
        q[2 * u + 1] = pk(o[8 * jx + 4 + 2 * hh], o[8 * jx + 4 + 2 * hh + 1]);
      }
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(
                       ra + (uint32_t)(tok * 16 + s) * 128u + (uint32_t)(32 * WG + 8 * t) * 2u),
                   "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(rb)
                   : "memory");
    }
    // lane t == 0 (predicated, no branch)
    asm volatile(
        "{\n.reg .pred q_;\nsetp.eq.b32 q_, %4, 0;\n@q_ st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 "
        "[%0], {%1,%2}, [%3];\n}\n" ::"r"(ra + 4096u + (uint32_t)(tok * 16 + s) * 8u),
        "r"(__float_as_uint(mq[hh])), "r"(__float_as_uint(lacc[2 * hh])), "r"(rb), "r"(t)
        : "memory");
  }
}
__global__ void __launch_bounds__(128, 1) b1h(CV p) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int cluster = blockIdx.x >> 4, hk = cluster & 1, tb = 4 * (cluster >> 1), s = blockIdx.x & 15;
  const bool NT = s == 15;  // rank 15 also handles the new keys
  const int cap = p.maxp;   // page size 1 (dispatch contract)
  const int* ptb = p.pt;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sb = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  uint8_t* sgen = smem + (sb - (uint32_t)__cvta_generic_to_shared(smem));
  auto part = [&](int lo, int n, int& cs_, int& ce_) {
    cs_ = lo + n * s / 16;
    ce_ = lo + n * (s + 1) / 16;
  };
  // ---- entry loads: seq, then the speculative page-table entries
  int seq;
  asm volatile("ld.global.s32 %0, [%1];\n" : "=r"(seq) : "l"(p.seq) : "memory");
  int cs, ce, raw = -1;  // CTA key range [cs, ce); page-table entry of CTA slot 32 w + lane
  {
    const int guess = cap - 8, g0 = max(0, guess - p.W + 1), ng = max(0, guess - g0);
    part(g0, ng, cs, ce);
    const int kp = cs + 32 * w + lane;
    if (kp < ce && kp >= 0 && kp < cap) raw = ptb[kp];
  }
  // Q row qr (token ql, head 8 hk + (qr & 7)), dims 16 qh .. + 15; new token nlt, dims nd0 .. + 3
  const int qr = 16 * w + (lane >> 2), qh = lane & 3, ql = tb + w;
  const int nlt = tid >> 4, nd0 = (tid & 15) * 4;
  // KV issue bases: lane c8 = lane & 7 copies 16 B chunk c8 & 3 of head hk's K (c8 < 4) or V half of rows
  // 4 i + lane / 8 of the warp's 32 slots (slot 32 w + r = block w / 2, key 32 (w & 1) + r)
  const int rq = lane >> 3, c8 = lane & 7, ch = hk * 4 + (c8 & 3);
  const uint8_t* gkv = (c8 < 4 ? p.kc : p.vc) + hk * 64 + (c8 & 3) * 16;
  uint32_t da0, da1;
  {
    const uint32_t dbase =
        sb + (uint32_t)(w >> 1) * 16384u + (c8 < 4 ? 0u : 8192u) + (uint32_t)(32 * (w & 1) + rq) * 128u;
    da0 = dbase + ((uint32_t)(ch ^ rq) << 4);
    da1 = dbase + ((uint32_t)(ch ^ (4 + rq)) << 4);
  }
  // keep the bases above the entry barrier (no sinking into the guard's join)
  asm volatile("" : "+r"(da0), "+r"(da1), "+l"(gkv));
  // ---- entry: owner mbarrier init + arm, ones tile, new-token V^T zero fill, CTA barrier, cluster arrive
  const uint32_t bar = sb + H_BAR;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(H_TX) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(sb + H_ONES + tid * 4), "r"(0x38383838u) : "memory");  // e4m3 1.0
  if (NT) {  // keys 8..31 of the k-step stay zero; keys 0..7 are written by the prologue
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(sb + H_VNT + tid * 16), "r"(0u) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(sb + H_VNT + 2048u + tid * 16), "r"(0u) : "memory");
  }
  __syncthreads();
  // staged inputs (cp.async group 0), placed here so that ptxas keeps the seq / page-table loads ahead of them and
  // the guard's seq compare behind them
  {
    const __nv_bfloat16* src = p.qkv + (size_t)ql * 2304 + (hk * 8 + (qr & 7)) * D + qh * 16;
#pragma unroll
    for (int i = 0; i < 2; i++) st_cp16(sb + H_STG + tid * 32 + 16 * i, src + 8 * i, 16);
    st_cp8(sb + H_STG + 8192 + tid * 8, p.invf + (nd0 >> 1));
    if (NT) {
      const __nv_bfloat16* krow = p.qkv + (size_t)nlt * 2304;
      st_cp8(sb + H_STG + 9216 + tid * 8, krow + (16 + hk) * D + nd0);
      st_cp8(sb + H_STG + 10240 + tid * 8, krow + (18 + hk) * D + nd0);
      st_cp8(sb + H_STG + 11264 + tid * 8, p.loc + nlt);
    }
    if (w < 2) {  // fold warps only
      const __nv_bfloat16* gsrc = p.qkv + (size_t)(tb + 2 * (s >> 3) + w) * 2304 + 20 * D + (8 * hk + (s & 7)) * D +
                                  16 * (lane >> 3) + 4 * ((lane >> 1) & 3) + 2 * (lane & 1);
      st_cp4(sb + H_STG + 12288 + tid * 4, gsrc);
    }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  // ---- guard / fallback (CTA-uniform); vm: the warp's validity bits, bit 4 i = this lane's copy i
  const bool guard = cap >= 8 && seq == cap - 8;
  int rl = -1;
  if (guard)
    rl = raw;
  else {
    const int lo = max(0, seq - p.W + 1), H = max(0, seq - lo);
    part(lo, H, cs, ce);
    const int kp = cs + 32 * w + lane;
    rl = (kp < ce && kp >= 0 && kp < cap) ? ptb[kp] : -1;
  }
  // the unsigned compare rejects negative entries and rows >= nrows; invalid rows zero-fill (ignore-src from row 0)
  const bool ok = (unsigned)rl < p.nrows;
  const uint32_t vm = __ballot_sync(0xffffffffu, ok) >> rq;
  const unsigned ru = ok ? (unsigned)rl : 0u;
  // ---- KV issue
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const unsigned rw = __shfl_sync(0xffffffffu, ru, 4 * i + rq);
    asm volatile("{\n.reg .pred q_;\nsetp.eq.u32 q_, %2, 0;\ncp.async.cg.shared.global [%0], [%1], 16, q_;\n}\n" ::"r"(
                     ((i & 1) ? da1 : da0) + 512u * i),
                 "l"(gkv + (size_t)rw * 128), "r"(vm & (1u << (4 * i)))
                 : "memory");
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");  // staged inputs
  float2 ivk;
  {
    const uint2 f = st_ld8(sb + H_STG + 8192 + tid * 8);
    ivk = make_float2(__uint_as_float(f.x), __uint_as_float(f.y));
  }
  uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0), gv = make_uint2(0, 0);
  long long locv = 0;
  if (NT) {
    kraw = st_ld8(sb + H_STG + 9216 + tid * 8);
    vraw = st_ld8(sb + H_STG + 10240 + tid * 8);
    const uint2 f = st_ld8(sb + H_STG + 11264 + tid * 8);
    locv = (long long)(((unsigned long long)f.y << 32) | f.x);
  }
  if (w < 2) {
    uint32_t f;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(sb + H_STG + 12288 + tid * 4) : "memory");
    gv.x = f;
  }
  uint32_t kb4 = 0, vb4 = 0;  // rank 15: new K / V bytes for the cache
  // ---- RoPE table, Q rows, (rank 15) new K / V rows, while the copies fly
  {
    float sn2[2] = {0.f, 0.f}, cs2v[2] = {1.f, 1.f};
    if (p.theta > 0.f) {
      rope_cs2(ivk.x, seq + nlt, sn2[0], cs2v[0]);
      rope_cs2(ivk.y, seq + nlt, sn2[1], cs2v[1]);
      asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"r"(sb + H_TB + tid * 16), "f"(sn2[0]), "f"(cs2v[0]),
                   "f"(sn2[1]), "f"(cs2v[1])
                   : "memory");
    }
    float x[16];
    uint4 qraw[2];
#pragma unroll
    for (int i = 0; i < 2; i++) qraw[i] = st_ld16(sb + H_STG + tid * 32 + 16 * i);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const __nv_bfloat162* bb = (const __nv_bfloat162*)&qraw[i];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float2 v = __bfloat1622float2(bb[j]);
        x[8 * i + 2 * j] = v.x;
        x[8 * i + 2 * j + 1] = v.y;
      }
    }
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) sq += x[i] * x[i];
    const float peer = __shfl_xor_sync(0xffffffffu, sq, 1);
    // fixed order: (q0 + q1) + (q2 + q3) in every lane
    float ss = ((qh & 1) ? peer : sq) + ((qh & 1) ? sq : peer);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] *= rn;
    // new token nlt, dims nd0 .. + 3: RMSNorm over the token's 16 lanes, RoPE
    if (NT) {
      float kk4[4], vv4[4], s2 = 0.f;
      const __nv_bfloat16* kr = (const __nv_bfloat16*)&kraw;
      const __nv_bfloat16* vr = (const __nv_bfloat16*)&vraw;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        kk4[i] = __bfloat162float(kr[i]);
        vv4[i] = __bfloat162float(vr[i]);
        s2 += kk4[i] * kk4[i];
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
      const float kr2 = rsqrtf(s2 / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; i++) kk4[i] *= kr2;
      if (p.theta > 0.f) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const float e = kk4[i], o = kk4[i + 1];
          kk4[i] = e * cs2v[i >> 1] - o * sn2[i >> 1];
          kk4[i + 1] = e * sn2[i >> 1] + o * cs2v[i >> 1];
        }
      }
      kb4 = pk8(kk4[0] * p.kinv, kk4[1] * p.kinv, kk4[2] * p.kinv, kk4[3] * p.kinv);
      vb4 = pk8(vv4[0] * p.vinv, vv4[1] * p.vinv, vv4[2] * p.vinv, vv4[3] * p.vinv);
      const uint32_t dd = sb + H_NTB + nlt * 128 + ((((hk * 64 + nd0) >> 4) ^ (nlt & 7)) << 4) + (nd0 & 15);
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(dd), "r"(kb4) : "memory");
#pragma unroll
      // V bytes straight into the V^T tile (row map of v1_vt)
      for (int i = 0; i < 4; i++) {
        const int d = nd0 + i, u = d & 15, rr = (d & ~15) | (((u >> 1) & 1) * 8 + (u >> 2) * 2 + (u & 1));
        asm volatile("st.shared.u8 [%0], %1;\n" ::"r"(sb + H_VNT + rr * 64 + (((rr >> 1) & 3) << 4) + 2 * nlt),
                     "r"((vb4 >> (8 * i)) & 0xffu)
                     : "memory");
      }
    }
    if (p.theta > 0.f) {  // CTA-uniform
      __syncthreads();    // RoPE table
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float4 cv = *(const float4*)(sgen + H_TB + (ql * 32 + 8 * qh + i) * 8);
        float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * cv.y - o * cv.x;
        x[2 * i + 1] = e * cv.x + o * cv.y;
        e = x[2 * i + 2];
        o = x[2 * i + 3];
        x[2 * i + 2] = e * cv.w - o * cv.z;
        x[2 * i + 3] = e * cv.z + o * cv.w;
      }
    }
    uint32_t q4[4];
#pragma unroll
    for (int i = 0; i < 4; i++) q4[i] = pk8(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
    const int cc = 4 * hk + qh;
    const uint32_t qdst = sb + H_QS + qr * 128 + ((cc ^ (qr & 7)) << 4);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(qdst), "r"(q4[0]), "r"(q4[1]), "r"(q4[2]), "r"(q4[3])
                 : "memory");
    // padded row: zero
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(qdst + 8u * 128u), "r"(0u) : "memory");
  }
  // entry rendezvous (owners' mbarriers initialized)
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  // ---- S = Q K^T; V^T transposed while it runs
  const uint32_t kb0 = sb;
  const uint64_t dQ = gdesc_sw128(sb + H_QS + 64 * hk), dK = gdesc_sw128(kb0 + 64 * hk);
  float s0[32], s1[32], sn8[4];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  v1_ss64<0>(s0, dQ, dK);
  v1_ss64<1>(s0, dQ + 2, dK + 2);
  v1_ss64<0>(s1, dQ, dK + 1024);
  v1_ss64<1>(s1, dQ + 2, dK + 1024 + 2);
  // CTA-uniform (C7520 otherwise)
  if (NT) {
    const uint64_t dN = gdesc_sw128(sb + H_NTB + 64 * hk);
    ss8<0>(sn8, dQ, dN);
    ss8<1>(sn8, dQ + 2, dN + 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  uint32_t la_off, sa_off;
  {
    const int ar = lane & 7, am = lane >> 3, key = 16 * w + 8 * (am & 1) + ar;
    la_off = 8192 + key * 128 + (((4 * hk + (am >> 1)) ^ (key & 7)) << 4);
    const int sr = lane & 7, sm = lane >> 3, d = 16 * (sm >> 1) + 2 * sr - (sr & 1) + 2 * (sm & 1), u = d & 15;
    const int rr = (d & ~15) | (((u >> 1) & 1) * 8 + (u >> 2) * 2 + (u & 1));  // V^T row rho(d)
    sa_off = rr * 64 + ((w ^ ((rr >> 1) & 3)) << 4);
  }
  const uint32_t vt0 = sb + H_VF;
  v1_vt(kb0, vt0, la_off, sa_off);
  v1_vt(kb0 + 16384, vt0 + 4096, la_off, sa_off);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T -> async proxy
  __syncthreads();
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  // ---- masks, row max, P = ex2, e4m3 pack
  const int n = ce - cs, c0 = cs;  // n may be 0
  const int lo7 = max(0, seq + 7 - p.W + 1);
  const bool hm = n < 128 || c0 < lo7;
  float mq[2];
  uint32_t h1[16];  // f16x2 P of s1, FMA-pipe part
  int loj[2];       // the useful row's window start
#pragma unroll
  for (int hh = 0; hh < 1; hh++) loj[hh] = max(0, seq + tb + w - p.W + 1);
  if (hm) {  // CTA-uniform
#pragma unroll
    for (int hh = 0; hh < 1; hh++)  // slots 0..7 (window edge) and 120..127 (n)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int sl = 2 * t + e;
        if (!(c0 + sl >= loj[hh])) s0[2 * hh + e] = -INFINITY;
        if (!(sl + 120 < n)) s1[28 + 2 * hh + e] = -INFINITY;
      }
    if (!(lo7 - c0 <= 8 && n > 120)) {  // general mask (fallback ranges)
#pragma unroll
      for (int hh = 0; hh < 1; hh++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int sl = 8 * j + 2 * t + e;
            if (!(sl < n && c0 + sl >= loj[hh])) s0[4 * j + 2 * hh + e] = -INFINITY;
            if (!(sl + 64 < n && c0 + sl + 64 >= loj[hh])) s1[4 * j + 2 * hh + e] = -INFINITY;
          }
    }
  }
  if (NT) {  // new key i: causal and inside the window
#pragma unroll
    for (int hh = 0; hh < 1; hh++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = 2 * t + e;
        if (!(i <= tb + w && seq + i >= loj[hh])) sn8[2 * hh + e] = -INFINITY;
      }
  }
  float bm[2], nmf[2];
#pragma unroll
  for (int hh = 0; hh < 1; hh++) {
    float t8[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
      t8[j] =
          fmaxf(fmaxf(s0[4 * j + 2 * hh], s0[4 * j + 2 * hh + 1]), fmaxf(s1[4 * j + 2 * hh], s1[4 * j + 2 * hh + 1]));
#pragma unroll
    for (int j = 0; j < 4; j++) t8[j] = fmaxf(t8[j], t8[j + 4]);
    float b = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
    if (NT) b = fmaxf(b, fmaxf(sn8[2 * hh], sn8[2 * hh + 1]));
    bm[hh] = b;
  }
#pragma unroll
  for (int hh = 0; hh < 1; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 1));
#pragma unroll
  for (int hh = 0; hh < 1; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 2));
#pragma unroll
  for (int hh = 0; hh < 1; hh++) {
    mq[hh] = bm[hh] == -INFINITY ? -INFINITY : bm[hh] * p.qk;
    nmf[hh] = bm[hh] == -INFINITY ? 0.f : bm[hh] * p.qk;
  }
  // block 0's PV is issued first; block 1's exps and pack overlap it. MUFU / FMA-pipe split: block 0 j < 6 / j >= 6,
  // block 1 j < 4 / j >= 4
  uint32_t h0[4];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int hh = 0; hh < 1; hh++) {
      if (j < 6) {
#pragma unroll
        for (int e = 0; e < 2; e++) s0[4 * j + 2 * hh + e] = ex2(fmaf(s0[4 * j + 2 * hh + e], p.qk, -nmf[hh]));
      } else {
        h0[2 * (j - 6) + hh] =
            h_ex2h(fmaf(s0[4 * j + 2 * hh], p.qk, -nmf[hh]), fmaf(s0[4 * j + 2 * hh + 1], p.qk, -nmf[hh]));
      }
    }
  uint32_t pa0[8] = {}, pa1[8] = {}, pan[4];
#pragma unroll
  // f32 MUFU values (pk8 order)
  for (int r = 0; r < 6; r += 2) {
    const int c = r >> 2, q = (r >> 1) & 1, hh = r & 1, j0 = 4 * c + 2 * q;
    pa0[r] = pk8(s0[4 * j0 + 2 * hh], s0[4 * j0 + 4 + 2 * hh], s0[4 * j0 + 2 * hh + 1], s0[4 * j0 + 4 + 2 * hh + 1]);
  }
#pragma unroll
  // pk8's A byte order
  for (int hh = 0; hh < 1; hh++) pa0[6 + hh] = __byte_perm(h_pk8h(h0[hh], h0[2 + hh]), 0u, 0x3120);
  float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
  const uint64_t dOnes =
      (uint64_t)(((sb + H_ONES) & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
  const uint64_t dV = gdesc_sw64(vt0);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  v1_rs64(o, pa0, dV, 0);
  v1_rs8(lacc, pa0, dOnes, 0);
  v1_rs64(o, pa0 + 4, dV + 2, 1);
  v1_rs8(lacc, pa0 + 4, dOnes, 1);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int hh = 0; hh < 1; hh++) {
      if (j < 4) {
#pragma unroll
        for (int e = 0; e < 2; e++) s1[4 * j + 2 * hh + e] = ex2(fmaf(s1[4 * j + 2 * hh + e], p.qk, -nmf[hh]));
      } else {
        h1[2 * (j - 4) + hh] =
            h_ex2h(fmaf(s1[4 * j + 2 * hh], p.qk, -nmf[hh]), fmaf(s1[4 * j + 2 * hh + 1], p.qk, -nmf[hh]));
      }
    }
  if (NT) {
#pragma unroll
    for (int hh = 0; hh < 1; hh++) {
      sn8[2 * hh] = ex2(fmaf(sn8[2 * hh], p.qk, -nmf[hh]));
      sn8[2 * hh + 1] = ex2(fmaf(sn8[2 * hh + 1], p.qk, -nmf[hh]));
    }
  }
#pragma unroll
  for (int r = 0; r < 4; r += 2) {
    const int q = (r >> 1) & 1, hh = r & 1, j0 = 2 * q;
    pa1[r] = pk8(s1[4 * j0 + 2 * hh], s1[4 * j0 + 4 + 2 * hh], s1[4 * j0 + 2 * hh + 1], s1[4 * j0 + 4 + 2 * hh + 1]);
  }
#pragma unroll
  for (int q = 0; q < 2; q++)
#pragma unroll
    for (int hh = 0; hh < 1; hh++)
      pa1[4 + 2 * q + hh] = __byte_perm(h_pk8h(h1[2 * (2 * q) + hh], h1[2 * (2 * q + 1) + hh]), 0u, 0x3120);
  pan[0] = pan[1] = pan[2] = pan[3] = 0u;
  if (NT) {
    pan[0] = pk8(sn8[0], 0.f, sn8[1], 0.f);
  }
  // block 1 (and the new keys) continue block 0's accumulators
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  v1_rs64(o, pa1, dV + 256, 1);
  v1_rs8(lacc, pa1, dOnes, 1);
  v1_rs64(o, pa1 + 4, dV + 256 + 2, 1);
  v1_rs8(lacc, pa1 + 4, dOnes, 1);
  if (NT) {
    v1_rs64(o, pan, dV + 512, 1);
    v1_rs8(lacc, pan, dOnes, 1);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  // ---- push to owner rank g + 8 (w >> 1)
  {
    uint32_t ra, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(sb + H_INB), "r"(g + 8 * (w >> 1)));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(bar), "r"(g + 8 * (w >> 1)));
    h_push(o, mq, lacc, ra, rb, w, t, s);
  }
  {                // ---- fold (warps 0, 1)
    float sg2[2];  // gate sigmoids, computed while the inbox fills
    if (w < 2) {
      const __nv_bfloat16* gq = (const __nv_bfloat16*)&gv;
#pragma unroll
      for (int i = 0; i < 2; i++) sg2[i] = sig_fast(__bfloat162float(gq[i]));
      // store to the dead staging area: pins the sigmoid ahead of the wait (ptxas sinks it otherwise)
      asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(sb + H_STG + tid * 8), "f"(sg2[0]), "f"(sg2[1])
                   : "memory");
    }
    {
      uint32_t done = 0;
      while (!done)
        asm volatile(
            "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 "
            "%0, 1, 0, P_;\n}\n"
            : "=r"(done)
            : "r"(bar), "r"(0)
            : "memory");
    }
    if (w < 2) {
      // lane: dims slot d4 = lane / 2 (V^T row order), ranks 8 sh .. + 7 with sh = lane & 1
      const int d4 = lane >> 1, sh = lane & 1;
      const float* ib = (const float*)(sgen + H_INB);
      const float* ml = ib + 1024;
      const uint32_t hx = 32 * ((d4 >> 2) >> 1) + 8 * (d4 & 3) + 4 * ((d4 >> 2) & 1);
      float4 mlv[8];
      uint2 hv[8];
#pragma unroll
      for (int k = 0; k < 8; k++) mlv[k] = *(const float4*)(ml + (w * 16 + 2 * k) * 2);
#pragma unroll
      for (int k = 0; k < 8; k++) hv[k] = *(const uint2*)((const __half*)ib + (w * 16 + 8 * sh + k) * 64 + hx);
      float t8[8];
#pragma unroll
      for (int k = 0; k < 8; k++) t8[k] = fmaxf(mlv[k].x, mlv[k].z);
#pragma unroll
      for (int k = 0; k < 4; k++) t8[k] = fmaxf(t8[k], t8[k + 4]);
      const float Mo = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
      // M is finite (rank 15 attends every token's own new key): an empty rank's m = -inf gives weight +0 unguarded
      float4 mown[4];
#pragma unroll
      for (int k = 0; k < 4; k++) mown[k] = *(const float4*)(ml + (w * 16 + 8 * sh + 2 * k) * 2);
      float cwv[8], Lc[2] = {0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float4 v = mown[k >> 1];
        const float mkk = (k & 1) ? v.z : v.x, lkk = (k & 1) ? v.w : v.y;
        cwv[k] = ex2(mkk - Mo);
        Lc[k & 1] = fmaf(cwv[k], lkk, Lc[k & 1]);
      }
      float4 a4[2];  // two chains: even, odd ranks
#pragma unroll
      for (int c = 0; c < 2; c++) a4[c] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int c = k & 1;
        const float cw = cwv[k];
        const float2 v01 = __half22float2(*(const __half2*)&hv[k].x), v23 = __half22float2(*(const __half2*)&hv[k].y);
        a4[c].x += cw * v01.x;
        a4[c].y += cw * v01.y;
        a4[c].z += cw * v23.x;
        a4[c].w += cw * v23.y;
      }
      float4 a = make_float4(a4[0].x + a4[1].x, a4[0].y + a4[1].y, a4[0].z + a4[1].z, a4[0].w + a4[1].w);
      // ranks 0..7 + 8..15 (commutative: both lanes hold the same sums)
      a.x += __shfl_xor_sync(0xffffffffu, a.x, 1);
      a.y += __shfl_xor_sync(0xffffffffu, a.y, 1);
      a.z += __shfl_xor_sync(0xffffffffu, a.z, 1);
      a.w += __shfl_xor_sync(0xffffffffu, a.w, 1);
      float Lr = Lc[0] + Lc[1];
      Lr += __shfl_xor_sync(0xffffffffu, Lr, 1);
      const float vl = p.vinv * Lr;  // rmsnorm(c a) = a rsqrt(mean(a^2) + eps / c^2): no 1 / l
      float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
      for (int x = 2; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
      // no denormal fix-up (arg >= eps (vinv l)^2)
      float rn;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(ss * (1.f / D) + 1e-5f * vl * vl));
      const __nv_bfloat162 ov = __floats2bfloat162_rn((sh ? a.z : a.x) * rn * sg2[0], (sh ? a.w : a.y) * rn * sg2[1]);
      __nv_bfloat16* od = p.ob + (size_t)(tb + 2 * (s >> 3) + w) * 16 * D + (8 * hk + (s & 7)) * D + 16 * (d4 >> 2) +
                          4 * (d4 & 3) + 2 * sh;
      *(uint32_t*)od = *(const uint32_t*)&ov;
    }
  }
  // single writer of the new cache rows
  if (NT && tb == 0) {
    const size_t lc = (size_t)locv * 128 + hk * 64 + nd0;
    *(uint32_t*)((uint8_t*)p.kc + lc) = kb4;
    *(uint32_t*)((uint8_t*)p.vc + lc) = vb4;
  }
}

#define B1H_NAT 1  // cluster
static cudaLaunchConfig_t b1h_cfg(cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(64);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = H_SMEM;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = B1H_NAT;
  return cfg;
}
int64_t prep_h() {  // attributes; returns the number of co-resident 16-CTA clusters (0: error)
  if (cudaFuncSetAttribute(b1h, cudaFuncAttributeMaxDynamicSharedMemorySize, H_SMEM) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  if (cudaFuncSetAttribute(b1h, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  cudaLaunchAttribute at[B1H_NAT];
  cudaLaunchConfig_t cfg = b1h_cfg(0, at);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)b1h, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n;
}
void run_h(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
           torch::Tensor seq, torch::Tensor invf, torch::Tensor ob,
           double theta, double kvs, double qk, int64_t W) {
  CV p = {};
  p.kc = (const uint8_t*)kc.data_ptr();
  p.vc = (const uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = (const long long*)loc.data_ptr<int64_t>();
  p.invf = invf.data_ptr<float>();
  p.ob = (__nv_bfloat16*)ob.data_ptr();
  p.maxp = (int)pt.size(1);
  p.W = (int)W;
  p.nrows = (unsigned)std::min<int64_t>(kc.numel() / 128, 2147483647);
  p.theta = (float)theta;
  p.kinv = (float)(1.0 / kvs);
  p.vinv = (float)(1.0 / kvs);
  p.vscale = (float)kvs;
  p.qk = (float)qk;
  cudaLaunchAttribute at[B1H_NAT];
  cudaLaunchConfig_t cfg = b1h_cfg(at::cuda::getCurrentCUDAStream(), at);
  cudaError_t e = cudaLaunchKernelEx(&cfg, b1h, p);
  TORCH_CHECK(e == cudaSuccess, "b1h launch: ", cudaGetErrorString(e));
}
"""

b1h_SHAPES = ["verify 1|sliding"]  # batch 1, q_len 8, 16 / 2 heads of 64, page size 1, window 1..2048, any context
b1h_DETERMINISTIC = True  # fixed fold order at the head owners
b1h_NAME = "attn_verify1_sliding_r16b"  # the extension (load_inline name)
b1h_DECL = (
    "int64_t prep_h(); void run_h(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, "
    "torch::Tensor pt, "
    "torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, {}double theta, double kvs, double qk, int64_t W);"
)


def b1h__load(name, defines=(), decl_extra=""):
    return load_inline(
        name,
        cpp_sources=b1h_DECL.format(decl_extra),
        cuda_sources=b1h_CUDA,
        functions=["prep_h", "run_h"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def b1h_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        raise ValueError("b1h: this file carries no PDL form")
    return b1h__load(b1h_NAME)


def b1h_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), its launch attributes and the four-cluster
    residency check, the RoPE table."""
    if (limits.batch, limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size) != (
        1,
        8,
        16,
        2,
        64,
        1,
    ) or not 0 < limits.window <= 2048:
        raise ValueError(f"b1h: {limits} is outside verify 1|sliding")
    ext = b1h_build(pdl=pdl) if ext is None else ext
    if ext.prep_h() < 4:
        raise RuntimeError("b1h: four 16-CTA clusters not co-resident")
    return {"ext": ext, "invf": rope_invf(limits.rope_theta, limits.device)}


def b1h_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [1, 8, 1024]."""
    cfg = x["config"]
    args = (x["qkv"], x["cache_loc"], x["k_cache"], x["v_cache"], x["page_table"], x["seq_lens"], state["invf"], out)
    ks = float(cfg["kv_scale"])
    tail = (
        float(cfg["rope_theta"]),
        ks,
        float(cfg["sm_scale"]) * ks * LOG2E * float(cfg["qk_scale_factor"]),
        int(cfg["window"]),
    )
    state["ext"].run_h(*args, *tail)
    return out


def b1h_kernel_fn(data, state):
    return b1h_run(state, data, torch.empty((1, 8, 16 * 64), dtype=torch.bfloat16, device=data["qkv"].device))




b1h = SimpleNamespace(DETERMINISTIC=b1h_DETERMINISTIC, SHAPES=b1h_SHAPES, build=b1h_build, kernel_fn=b1h_kernel_fn,
                      prepare=b1h_prepare, run=b1h_run)


# ==================================================================================================== module bds
# decode 16|sliding and decode 32|sliding: gated GQA attention of B requests (q_len 1, 16 query / 2 KV heads of 64,
# page size 1, a sliding window of at most 2048 keys) over the FP8 KV cache, the new tokens' K / V written to the cache,
# RMSNorm and the sigmoid gate: bf16 out [B, 1, 1024].
#
# How: one CTA per (request, KV head, key split); the C splits of a (request, KV head) form one cluster (C = 3 at B 16,
# 2 at B 32: one wave of 2 B clusters). Q K^T and P V on e4m3 wgmmas (FP32 accumulators) straight on the cache bytes;
# the partials are pushed with st.async to the head owner, which folds them in a fixed order, normalizes and gates (the
# CUDA source's header has the details). Why fast: the key splits fill the GPU in one wave (96 / 128 CTAs) and the merge
# stays in distributed shared memory (one launch). prepare checks that the 2 B clusters are co-resident (a head owner
# must never wait on a later wave).
#
# PDL form (`build(pdl=True)`, stripped from the judge file): everything that reads no qkv runs before
# griddepcontrol.wait (seq / loc / invf, mbarrier init, the entry cluster arrive, the page table, every K / V history
# copy), then the wait, launch_dependents, and the qkv reads; the programmatic stream serialization attribute sits next
# to the cluster attribute. The predecessor writes only qkv; no global store precedes the wait.

bds_CUDA = r"""// bds: gated GQA attention decode, batch 16 / 32, sliding window (<= 2048 keys), FP8 KV cache.
// Apache License 2.0 (see the file header); built on lee101/openkernels attention v45 by the Open Kernel Lab.
//
// What: per request b (new token at seq = seq_lens[b]) and KV head hk (query heads 8 hk .. + 7): q = E4M3(RoPE(
//   RMSNorm(q))); k = E4M3(RoPE(RMSNorm(k)) / kv_scale) and v = E4M3(v / kv_scale) to cache row loc[b]; O =
//   softmax(sm_scale qk_scale_factor q K^T) V over keys [max(0, seq - W + 1), seq]; out = RMSNorm(O) sigmoid(gate),
//   bf16 [B, 1024]. FP8 wgmma reads the cache bytes as stored: kv_scale is folded into p.qk (base 2) and p.vsc.
// Decomposition: B * 2 * C CTAs of 256 threads, clusters of C (3 at B 16, 2 at B 32); CTA (b, hk, split s) takes
//   1 / C of the window, each warp 1 / 8 of that (<= KPW keys); every K row is issued before any V row. Per
//   warpgroup: S^T = K Q^T (m64n8k32), softmax, P^T as hi + lo E4M3, O^T = V^T P^T (m64n16k32) per V chunk as it lands.
// Merge: each warpgroup st.asyncs (O, M, L) per head to the owning split's inbox; the owner folds the 2 C partials in
//   fixed order (no atomics, bitwise deterministic). A closing cluster barrier keeps every CTA resident until every
//   inbox is full.
// Why fast: one wave (96 / 128 CTAs), every key requested at once; QK + softmax overlap the V stream (the per-SM stream
//   is the bound); FP8 wgmma on the stored bytes; merge in DSMEM (one launch, no global scratch).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define D 64  // head dim
""" + COMMON_CUH + r"""
// qkv [B, 2304] bf16 (q 16x64 | k 2x64 | v 2x64 | gate 16x64); kc / vc E4M3 [rows, 2, 64]; pt page table (page
// size 1); theta 0: no RoPE; kinv = vinv = 1 / kv_scale = 1 / vsc
struct BP {
  const __nv_bfloat16* qkv;
  const long long* loc;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq;
  const float* invf;
  __nv_bfloat16* out;
  int maxp, W;
  float theta, kinv, vinv, qk, vsc;
};
// 4 floats in [0, 448) -> hi + lo E4M3 words (byte i = element i): hi = p rounded to 3 mantissa bits (exact in E4M3
// above 2^-6), lo = E4M3(p - hi); |p - hi - lo| <= 2^-8 |p| (+ 2^-10 absolute)
__device__ __forceinline__ void bds_hilo(const float* p, uint32_t& hi, uint32_t& lo) {
  float h[4], l[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    h[i] = __uint_as_float((__float_as_uint(p[i]) + 0x80000u) & 0xfff00000u);
    l[i] = p[i] - h[i];
  }
  hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(h[0], h[1]), __NV_SATFINITE, __NV_E4M3) |
       ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(h[2], h[3]), __NV_SATFINITE, __NV_E4M3) << 16);
  lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(l[0], l[1]), __NV_SATFINITE, __NV_E4M3) |
       ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(l[2], l[3]), __NV_SATFINITE, __NV_E4M3) << 16);
}
// Per-C constants; shared-memory byte offsets from the aligned base
template <int C>
struct BdsL {
  static constexpr int KPW = (2048 / (8 * C) + 31) / 32 * 32;  // keys per warp (window <= 2048), multiple of 32
  // HMX: max heads per split
  static constexpr int NB = KPW / 16, NI = KPW / 8, NPT = KPW / 32, HMX = (8 + C - 1) / C;
  // owner of head h; first head of split o
  static __device__ __forceinline__ int owner(int h) { return (h * C) >> 3; }
  static __device__ __forceinline__ int first(int o) { return (8 * o + C - 1) / C; }
  // 0   K per warpgroup: [block j][warp wi][16 rows][64 B] (one m64 wgmma A tile per block); OV V [warp][KPW][64 B]
  // OQ  query [8 heads][64 B]; OP P^T per warpgroup: [64-key group][heads 0..7 hi, 0..7 lo][64 B]; all 64 B swizzle
  // OML per-warp (m, l) [8 warps][8 heads]; OIN / OMB inbox O / (M, L) [2 C partials][HMX heads]; OBAR, OCB mbarriers
  static constexpr int KWG = KPW * 256, VW = KPW * 64, PWG = KPW * 64;
  static constexpr int OV = 2 * KWG, OQ = OV + 8 * VW, OP = OQ + 1024;
  static constexpr int OML = OP + 2 * PWG, OIN = OML + 512, OMB = OIN + 2 * C * HMX * 256, OBAR = OMB + 2 * C * HMX * 8;
  static constexpr int OCB = OBAR + 64;
  static constexpr int SMEM = OCB + 64 + 1024;
};

template <int C>
__global__ void __launch_bounds__(256, 1) okl_bds(BP p) {
  using Ly = BdsL<C>;
  constexpr int KPW = Ly::KPW, NB = Ly::NB, NI = Ly::NI, NPT = Ly::NPT, HMX = Ly::HMX;
  // (g, t): wgmma fragment row group / column pair; s = cluster rank
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x % C, hk = (blockIdx.x / C) & 1, b = blockIdx.x / (2 * C);
  extern __shared__ __align__(128) uint8_t smem[];
  // 64 B swizzle atoms need 512 B alignment
  const uint32_t sb = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  const int wg = w >> 2, wi = w & 3;
  const uint32_t qs = sb + Ly::OQ;
  auto kaddr = [&](int r, int ch) -> uint32_t {  // 64 B swizzle
    return sb + wg * Ly::KWG + wi * 1024 + (r >> 4) * 4096 + (r & 15) * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
  };
  // chunk ^= bits (1, 3) of r: the 8 rows of each PV ldmatrix hit 8 distinct 16 B bank groups
  auto vaddr = [&](int ww, int r, int ch) -> uint32_t {
    return sb + Ly::OV + ww * Ly::VW + r * 64 + ((ch ^ (((r >> 1) & 1) | (((r >> 3) & 1) << 1))) << 4);
  };
  constexpr int KS = KPW / 32, NKS = 4 * KS;  // 32-key PV k-steps per warp, per warpgroup
  const uint32_t mlw = sb + Ly::OML, inb = sb + Ly::OIN, mlb = sb + Ly::OMB, bar = sb + Ly::OBAR;
  const uint32_t vbar = sb + Ly::OCB + 8 * KS * wg;
  const bool own = Ly::owner(w) == s;        // warp w folds query head w here
  const bool nw = (s == C - 1) && (w == 7);  // writes the new token (its last key)
  const __nv_bfloat16* row = p.qkv + (size_t)b * 2304;
  uint2 qr[4];
  if (w == 0) {
    const __nv_bfloat16* qh = row + (8 * hk + g) * D + 4 * t;
#pragma unroll
    for (int i = 0; i < 4; i++) qr[i] = *(const uint2*)(qh + 16 * i);
  }
  const float ivq = __ldg(p.invf + 2 * t + (g & 1) + 8 * (g >> 1));
  uint32_t gr = 0;
  if (own) gr = *(const uint32_t*)(row + 1280 + (8 * hk + w) * D + 2 * lane);  // gate dims 2 lane, + 1
  uint32_t kr = 0, vr = 0;
  float ivk = 0.f;
  long long lc = 0;
  if (nw) {
    kr = *(const uint32_t*)(row + 1024 + hk * D + 2 * lane);
    vr = *(const uint32_t*)(row + 1152 + hk * D + 2 * lane);
    ivk = __ldg(p.invf + lane);
    lc = p.loc[b];
  }
  const int seq = p.seq[b];
  // ---- mbarrier init, entry cluster arrive
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    // 2 C partials x owned heads x (256 B O + 8 B (M, L))
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar),
                 "r"(C * 2 * (Ly::first(s + 1) - Ly::first(s)) * 264)
                 : "memory");
    for (int u = 0; u < 2 * KS; u++)  // chunk u % KS of warpgroup u / KS: 128 arrivals
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(sb + Ly::OCB + 8 * u) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  // ---- warp w's keys [ws, we) of the window [k0, seq]
  const int k0 = max(0, seq - p.W + 1), n = seq + 1 - k0;
  const int cs = k0 + n * s / C, ce = k0 + n * (s + 1) / C;
  const int ws = cs + (ce - cs) * w / 8, we = cs + (ce - cs) * (w + 1) / 8, nk = we - ws;
  int pr[NPT];
  {
    const int* ptb = p.pt + (size_t)b * p.maxp;
    const int lim = min(we, seq);
#pragma unroll
    for (int j = 0; j < NPT; j++) {
      const int kp = ws + lane + 32 * j;
      pr[j] = kp < lim ? __ldg(ptb + kp) : -1;
    }
  }
  // ---- query (warp 0): RMSNorm, RoPE, E4M3 (reference rounding point); lane (g, t): head g, dims 4t + 16i .. + 3
  if (w == 0) {
    float x[16], ss = 0.f;
    uint32_t qb[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const __nv_bfloat162* hp = (const __nv_bfloat162*)&qr[i];
      const float2 f0 = __bfloat1622float2(hp[0]), f1 = __bfloat1622float2(hp[1]);
      x[4 * i] = f0.x;
      x[4 * i + 1] = f0.y;
      x[4 * i + 2] = f1.x;
      x[4 * i + 3] = f1.y;
    }
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] *= rn;
    // pair (x[2j], x[2j+1]): angle index 2t + (j&1) + 8(j>>1), held by lane (j, t)
    if (p.theta > 0.f) {
      float s1, c1;
      rope_cs2(ivq, seq, s1, c1);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float sn = __shfl_sync(0xffffffffu, s1, j * 4 + t), cn = __shfl_sync(0xffffffffu, c1, j * 4 + t);
        const float e = x[2 * j], o = x[2 * j + 1];
        x[2 * j] = e * cn - o * sn;
        x[2 * j + 1] = e * sn + o * cn;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) qb[i] = f8x4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
    // async-proxy fence: the wgmmas read it after the K-issue CTA barrier
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(qs + g * 64 + ((i ^ ((g >> 1) & 3)) << 4) + 4 * t), "r"(qb[i])
                   : "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  // ---- new token: K (RMSNorm, RoPE), V in E4M3 to the cache and warp 7's last key
  if (nw) {
    const __nv_bfloat162 kb2 = *(const __nv_bfloat162*)&kr, vb2 = *(const __nv_bfloat162*)&vr;
    float2 kf = __bfloat1622float2(kb2);
    const float2 vf = __bfloat1622float2(vb2);
    float ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rn = rsqrtf(ss / D + 1e-5f);
    kf.x *= rn;
    kf.y *= rn;
    if (p.theta > 0.f) {
      float sn, cn;
      rope_cs2(ivk, seq, sn, cn);
      const float e = kf.x, o = kf.y;
      kf.x = e * cn - o * sn;
      kf.y = e * sn + o * cn;
    }
    __nv_fp8_e4m3 f0(kf.x * p.kinv), f1(kf.y * p.kinv), g0(vf.x * p.vinv), g1(vf.y * p.vinv);
    const unsigned short k2 = (unsigned short)(f0.__x | (f1.__x << 8)), v2 = (unsigned short)(g0.__x | (g1.__x << 8));
    *(unsigned short*)(p.kc + (size_t)lc * 128 + hk * 64 + 2 * lane) = k2;
    *(unsigned short*)(p.vc + (size_t)lc * 128 + hk * 64 + 2 * lane) = v2;
    const int rN = nk - 1;
    asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(kaddr(rN, (2 * lane) >> 4) + ((2 * lane) & 15)), "h"(k2) : "memory");
    asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(vaddr(7, rN, (2 * lane) >> 4) + ((2 * lane) & 15)), "h"(v2)
                 : "memory");
  }
  const int c = lane & 3, rq = lane >> 2;
  // ---- K rows (the new token's row skipped), then, after the CTA barrier, V rows
  {
    const uint8_t* kcb = p.kc + hk * 64 + c * 16;
#pragma unroll
    for (int i = 0; i < NI; i++) {
      const int r = 8 * i + rq, rw = __shfl_sync(0xffffffffu, pr[i >> 2], ((i & 3) << 3) | rq);
      if (!(ws + r == seq && r < nk))
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(kaddr(r, c)),
                     "l"(kcb + (size_t)max(rw, 0) * 128), "r"(rw >= 0 ? 16 : 0)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  asm volatile("bar.sync 4, 256;\n" ::: "memory");  // all K rows issued
  {
    const uint8_t* vcb = p.vc + hk * 64 + c * 16;
#pragma unroll
    for (int i = 0; i < NI; i++) {
      const int r = 8 * i + rq, rw = __shfl_sync(0xffffffffu, pr[i >> 2], ((i & 3) << 3) | rq);
      if (!(ws + r == seq && r < nk))
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(vaddr(w, r, c)),
                     "l"(vcb + (size_t)max(rw, 0) * 128), "r"(rw >= 0 ? 16 : 0)
                     : "memory");
      if ((i & 3) == 3)  // rows 32 (i / 4) .. + 31: arrive when they land
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(vbar + 8 * (i >> 2)) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  // ---- S^T = K Q^T (FP8 wgmma); lane (g, t): keys 16j + g (+8) of warp w x query heads 2t, 2t + 1
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");  // own K rows (V pending)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory");
  float sc[NB][4];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int j = 0; j < NB; j++)
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const uint64_t da = gdesc_sw64(sb + wg * Ly::KWG + j * 4096 + ks * 32), db = gdesc_sw64(qs + ks * 32);
      if (ks == 0)
        ss8<0>(sc[j], da, db);
      else
        ss8<1>(sc[j], da, db);
    }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  // ---- softmax (heads 2t: m0, 2t + 1: m1); p = 2^(s - m + 8) in (0, 256] as hi + lo E4M3 in P^T:
  // logical key 4g + i of k-step u <-> local key 32u + g + 8i
  const uint32_t pw = sb + Ly::OP + wg * Ly::PWG;
  {
    if (nk < KPW) {  // raw scores (qk > 0 folded into the exponent); empty slots only in a short window
#pragma unroll
      for (int j = 0; j < NB; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int kk = 16 * j + g + ((e >> 1) << 3);
          sc[j][e] = kk < nk ? sc[j][e] : -INFINITY;
        }
    }
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < NB; j++) {
      m0 = fmaxf(m0, fmaxf(sc[j][0], sc[j][2]));
      m1 = fmaxf(m1, fmaxf(sc[j][1], sc[j][3]));
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    m0 *= p.qk;
    m1 *= p.qk;
    const float r0 = (m0 == -INFINITY ? 0.f : m0) - 8.f, r1 = (m1 == -INFINITY ? 0.f : m1) - 8.f;
    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int u = 0; u < NB / 2; u++) {
      float pa[4], pq[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        pa[i] = ex2(fmaf(sc[2 * u + (i >> 1)][2 * (i & 1)], p.qk, -r0));
        pq[i] = ex2(fmaf(sc[2 * u + (i >> 1)][2 * (i & 1) + 1], p.qk, -r1));
      }
      l0 += (pa[0] + pa[1]) + (pa[2] + pa[3]);
      l1 += (pq[0] + pq[1]) + (pq[2] + pq[3]);
      uint32_t hA, lA, hB, lB;
      bds_hilo(pa, hA, lA);
      bds_hilo(pq, hB, lB);
      const int col = KPW * wi + 32 * u + 4 * g;
      const uint32_t pc = pw + (col >> 6) * 1024 + (col & 15);
      const int ch = (col & 63) >> 4;
      const int n0 = 2 * t, n1 = 2 * t + 1, n2 = 8 + 2 * t, n3 = 9 + 2 * t;
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pc + n0 * 64 + ((ch ^ ((n0 >> 1) & 3)) << 4)), "r"(hA) : "memory");
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pc + n1 * 64 + ((ch ^ ((n1 >> 1) & 3)) << 4)), "r"(hB) : "memory");
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pc + n2 * 64 + ((ch ^ ((n2 >> 1) & 3)) << 4)), "r"(lA) : "memory");
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pc + n3 * 64 + ((ch ^ ((n3 >> 1) & 3)) << 4)), "r"(lB) : "memory");
    }
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, x);
      l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (g == 0) {
      asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(mlw + (w * 8 + 2 * t) * 8), "f"(m0), "f"(l0) : "memory");
      asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(mlw + (w * 8 + 2 * t + 1) * 8), "f"(m1), "f"(l1)
                   : "memory");
    }
  }
  // generic stores (P^T, (m, l), new V row) -> async proxy
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory");
  float2 sg = make_float2(0.f, 0.f);
  if (own) {
    const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&gr);
    sg = make_float2(__fdividef(1.f, 1.f + __expf(-gf.x)), __fdividef(1.f, 1.f + __expf(-gf.y)));
  }
  // every peer's inbox mbarrier initialized
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  // ---- O^T = V^T P^T (A = V^T from registers, warp wi <-> dims 16 wi ..); one accumulator per source warp (own max)
  uint32_t A[NKS][4];
  float acc[4][8];
  {
    // matrix q row i <-> key rho: keys 2t, 2t + 1 land in lane (g, t), dims 2g, 2g + 1
    const int q = lane >> 3, i = lane & 7;
    const int rho = (i >> 1) + 8 * (i & 1) + 16 * (q & 1) + 4 * (q >> 1);
    const uint32_t vr = sb + Ly::OV + rho * 64 + ((wi ^ (((rho >> 1) & 1) | (((rho >> 3) & 1) << 1))) << 4);
#pragma unroll
    for (int u = 0; u < KS; u++) {
      {
        uint32_t done = 0;
        while (!done)
          asm volatile(
              "{\n .reg .pred P_;\n mbarrier.try_wait.parity.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, 1, 0, "
              "P_;\n}\n"
              : "=r"(done)
              : "r"(vbar + 8 * u), "r"(0)
              : "memory");
      }
#pragma unroll
      for (int ww = 0; ww < 4; ww++) {
        const int kk = ww * KS + u;
        uint32_t x0, x1, x2, x3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                     : "r"(vr + (4 * wg + ww) * Ly::VW + u * 2048)
                     : "memory");
        A[kk][0] = __byte_perm(x0, x1, 0x6420);
        A[kk][1] = __byte_perm(x0, x1, 0x7531);
        A[kk][2] = __byte_perm(x2, x3, 0x6420);
        A[kk][3] = __byte_perm(x2, x3, 0x7531);
      }
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int ww = 0; ww < 4; ww++) {
        const int kk = ww * KS + u;
        const uint64_t db = gdesc_sw64(pw + (kk >> 1) * 1024 + (kk & 1) * 32);
        float* d = acc[ww];
        if (u == 0)
          asm volatile(
              "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, "
              "0, 1, 1;\n"
              : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
              : "r"(A[kk][0]), "r"(A[kk][1]), "r"(A[kk][2]), "r"(A[kk][3]), "l"(db));
        else
          asm volatile(
              "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, "
              "1, 1, 1;\n"
              : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
              : "r"(A[kk][0]), "r"(A[kk][1]), "r"(A[kk][2]), "r"(A[kk][3]), "l"(db));
      }
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  // overlapping the wgmma: per-head max / sum (2t: A, 2t + 1: B) over the warpgroup's 4 warps
  float fa[4], fb[4], MA = -INFINITY, MB = -INFINITY, LA = 0.f, LB = 0.f;
  {
    float2 ma[4], mb[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                   : "=f"(ma[k].x), "=f"(ma[k].y)
                   : "r"(mlw + ((4 * wg + k) * 8 + 2 * t) * 8)
                   : "memory");
      asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                   : "=f"(mb[k].x), "=f"(mb[k].y)
                   : "r"(mlw + ((4 * wg + k) * 8 + 2 * t + 1) * 8)
                   : "memory");
      MA = fmaxf(MA, ma[k].x);
      MB = fmaxf(MB, mb[k].x);
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
      fa[k] = ma[k].x == -INFINITY ? 0.f : ex2(ma[k].x - MA);
      fb[k] = mb[k].x == -INFINITY ? 0.f : ex2(mb[k].x - MB);
      LA += fa[k] * ma[k].y;
      LB += fb[k] * mb[k].y;
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  // keep the compiler off the live accumulators and A fragments until the wait
#pragma unroll
  for (int k = 0; k < 4; k++)
#pragma unroll
    for (int e = 0; e < 8; e++) asm volatile("" : "+f"(acc[k][e])::"memory");
#pragma unroll
  for (int kk = 0; kk < NKS; kk++)
#pragma unroll
    for (int e = 0; e < 4; e++) asm volatile("" ::"r"(A[kk][e]) : "memory");
  // head 2t: hi d0 / d2, lo d4 / d6; head 2t + 1: d1 / d3, d5 / d7; dims 16 wi + 2g (d0, d1), + 1 (d2, d3)
  float oa0 = 0.f, oa1 = 0.f, ob0 = 0.f, ob1 = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    oa0 += fa[k] * (acc[k][0] + acc[k][4]);
    oa1 += fa[k] * (acc[k][2] + acc[k][6]);
    ob0 += fb[k] * (acc[k][1] + acc[k][5]);
    ob1 += fb[k] * (acc[k][3] + acc[k][7]);
  }
  // ---- st.async partial 2 s + wg to each head's owner, own CTA too (one ordering mechanism for every inbox write)
  {
    const int pi = 2 * s + wg;
    const bool mlw0 = wi == 0 && g == 0;
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int h = 2 * t + e, ow = Ly::owner(h), hl = h - Ly::first(ow);
      const uint32_t ia = inb + (uint32_t)(((pi * HMX + hl) * 64 + 16 * wi + 2 * g) * 4),
                     ma = mlb + (uint32_t)((pi * HMX + hl) * 8);
      {
        uint32_t ra, rm, rb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(ia), "r"(ow));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(bar), "r"(ow));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(ra),
                     "r"(__float_as_uint(e ? ob0 : oa0)), "r"(__float_as_uint(e ? ob1 : oa1)), "r"(rb)
                     : "memory");
        if (mlw0) {
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rm) : "r"(ma), "r"(ow));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(rm),
                       "r"(__float_as_uint(e ? MB : MA)), "r"(__float_as_uint(e ? LB : LA)), "r"(rb)
                       : "memory");
        }
      }
    }
  }
  // ---- owner warp w <-> query head w, lane <-> dims 2 lane, + 1; other warps only close the cluster barrier
  const int hh = w;
  if (Ly::owner(hh) != s) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    return;
  }
  const int hl = hh - Ly::first(s);
  {
    uint32_t done = 0;
    while (!done)
      asm volatile(
          "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, "
          "1, 0, P_;\n}\n"
          : "=r"(done)
          : "r"(bar), "r"(0)
          : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  constexpr int NPI = 2 * C;
  float2 pm[NPI], pv[NPI];
  float Mt = -INFINITY;
#pragma unroll
  for (int k = 0; k < NPI; k++) {
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(pm[k].x), "=f"(pm[k].y)
                 : "r"(mlb + (uint32_t)(k * HMX + hl) * 8u)
                 : "memory");
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(pv[k].x), "=f"(pv[k].y)
                 : "r"(inb + (uint32_t)((k * HMX + hl) * 64 + 2 * lane) * 4u)
                 : "memory");
    Mt = fmaxf(Mt, pm[k].x);
  }
  float Lt = 0.f;
  float2 a2 = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < NPI; k++) {
    const float wt = pm[k].x == -INFINITY ? 0.f : ex2(pm[k].x - Mt);
    Lt += wt * pm[k].y;
    a2.x += wt * pv[k].x;
    a2.y += wt * pv[k].y;
  }
  float ss = a2.x * a2.x + a2.y * a2.y;  // RMSNorm of unnormalized O; 1 / Lt folded in
#pragma unroll
  for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
  const float inv = __fdividef(p.vsc, Lt);
  const float sc2 = inv * rsqrtf(ss * (inv * inv) / D + 1e-5f);
  const __nv_bfloat162 ob = __floats2bfloat162_rn(a2.x * sc2 * sg.x, a2.y * sc2 * sg.y);
  *(__nv_bfloat162*)(p.out + (size_t)b * 1024 + (8 * hk + hh) * D + 2 * lane) = ob;
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

// ---- host
#define BDS_NUM_ATTRS 1  // cluster
template <int C>
static cudaLaunchConfig_t bds_cfg(int B, cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * 2 * C);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = BdsL<C>::SMEM;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = BDS_NUM_ATTRS;
  return cfg;
}
template <int C>
static int64_t bds_prep(int B) {
  TORCH_CHECK(
      cudaFuncSetAttribute(okl_bds<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, BdsL<C>::SMEM) == cudaSuccess,
      "bds: smem attribute");
  cudaLaunchAttribute at[BDS_NUM_ATTRS];
  cudaLaunchConfig_t cfg = bds_cfg<C>(B, 0, at);
  int n = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveClusters(&n, (void*)okl_bds<C>, &cfg) == cudaSuccess,
              "bds: cluster occupancy query");
  return n;
}
int64_t prep_bds(int64_t C, int64_t B) {  // returns co-resident clusters of size C
  TORCH_CHECK(C == 2 || C == 3, "bds: cluster size ", C);
  return C == 2 ? bds_prep<2>((int)B) : bds_prep<3>((int)B);
}
template <int C>
static cudaError_t bds_launch(const BP& p, int B, cudaStream_t st) {
  cudaLaunchAttribute at[BDS_NUM_ATTRS];
  cudaLaunchConfig_t cfg = bds_cfg<C>(B, st, at);
  return cudaLaunchKernelEx(&cfg, okl_bds<C>, p);
}
void run_bds(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
             torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, double theta, double kvs, double qk, int64_t W,
             int64_t C
) {
  TORCH_CHECK(C == 2 || C == 3, "bds: cluster size ", C);
  BP p = {};
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = (const long long*)loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr();
  p.vc = (uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.invf = invf.data_ptr<float>();
  p.out = (__nv_bfloat16*)ob.data_ptr();
  p.maxp = (int)pt.size(1);
  p.W = (int)W;
  p.theta = (float)theta;
  p.kinv = (float)(1.0 / kvs);
  p.vinv = (float)(1.0 / kvs);
  p.qk = (float)qk;
  p.vsc = (float)kvs;
  TORCH_CHECK(p.qk > 0.f, "bds: the logit scale must be positive");  // maxima are taken on unscaled scores
  const int B = (int)seq.size(0);
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const cudaError_t e = C == 2 ? bds_launch<2>(p, B, st) : bds_launch<3>(p, B, st);
  TORCH_CHECK(e == cudaSuccess, "bds launch: ", cudaGetErrorString(e));
}
"""

# batch 2 .. 32 (scored: 16 / 32), q_len 1, 16 / 2 heads of 64, page size 1, window 1..2048
bds_SHAPES = ["decode 16|sliding", "decode 32|sliding"]
bds_DETERMINISTIC = True  # fixed fold order at the head owner
bds_NAME = "attn_decode_sliding_batched_r4e"  # the extension
bds_BANDS = (2, 32)  # the decode batches prepare admits (dispatch.BAND_TABLE routes them)


def bds_cluster_size(batch):
    """Key splits per (request, KV head): 3 to batch 16, 2 above (the scored batches' tuning: 3 at 16, 2 at 32)."""
    return 3 if batch <= 16 else 2
bds_DECL = (
    "int64_t prep_bds(int64_t C, int64_t B); void run_bds(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, "
    "torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, double theta, "
    "double kvs, "
    "double qk, int64_t W, int64_t C{});"
)


def bds__load(name, defines=(), decl_extra=""):
    return load_inline(
        name,
        cpp_sources=bds_DECL.format(decl_extra),
        cuda_sources=bds_CUDA,
        functions=["prep_bds", "run_bds"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def bds_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        raise ValueError("bds: this file carries no PDL form")
    return bds__load(bds_NAME)


def bds_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), its launch attributes, the co-residency check
    of the batch's clusters, the RoPE table."""
    if (
        not bds_BANDS[0] <= limits.batch <= bds_BANDS[1]
        or (limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size)
        != (1, 16, 2, 64, 1)
        or not 0 < limits.window <= 2048
    ):
        raise ValueError(f"bds: {limits} is outside decode 2 .. 32 sliding")
    ext = bds_build(pdl=pdl) if ext is None else ext
    B, C = limits.batch, bds_cluster_size(limits.batch)
    occ = ext.prep_bds(C, B)
    if occ < 2 * B:  # one wave of clusters, or the owners would wait on a later wave
        raise RuntimeError("bds: %d co-resident clusters < %d" % (occ, 2 * B))
    return {"ext": ext, "C": C, "invf": rope_invf(limits.rope_theta, limits.device)}


def bds_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [B, 1, 1024]."""
    cfg = x["config"]
    ks = float(cfg["kv_scale"])  # the qk argument: the base-2 logit scale with the K scale folded in
    state["ext"].run_bds(
        x["qkv"],
        x["cache_loc"],
        x["k_cache"],
        x["v_cache"],
        x["page_table"],
        x["seq_lens"],
        state["invf"],
        out,
        float(cfg["rope_theta"]),
        ks,
        float(cfg["sm_scale"]) * ks * LOG2E * float(cfg["qk_scale_factor"]),
        int(cfg["window"]),
        state["C"],
    )
    return out




def bds_kernel_fn(data, state):
    B = data["config"]["batch"]
    return bds_run(state, data, torch.empty((B, 1, 16 * 64), dtype=torch.bfloat16, device=data["qkv"].device))


bds = SimpleNamespace(DETERMINISTIC=bds_DETERMINISTIC, SHAPES=bds_SHAPES, build=bds_build, kernel_fn=bds_kernel_fn,
                      prepare=bds_prepare, run=bds_run)


# ==================================================================================================== module d1f
# decode 1|full: gated GQA attention of one request (q_len 1, 16 query / 2 KV heads of 64, page size 1, full layer: no
# RoPE) over the FP8 KV cache, the new token's K / V written to the cache, RMSNorm and the sigmoid gate: bf16 out
# [1, 1, 1024]. For page tables of more than 17 x 128 slots (shorter ones: the stock path).
#
# How: one CTA per split of the page table's capacity (NS = ceil(slots / 128) splits, at most 128). Each warp issues the
# K rows of its blocks first, then their V rows; scores, the lazy softmax maximum (it moves only when a score exceeds it
# by more than 8, log2 units) and P on transposed m16n8k16 f16 tiles (FP32 accumulate) as K arrives, O^T += V^T P^T (and
# l on a ones tile) as V arrives; f16 O / l partials in a state buffer, each 8 B word tagged with the launch's parity (a
# word every CTA reads at its start, flipped by CTA 0 at its end), merged by CTAs 0 .. 15 (one output row each, in a
# fixed order) as soon as their polls see every word tagged; one extra warm-up CTA runs the tail's code early. Why fast:
# one launch over all SMs, only one block's PV left after the last arrival, no rescale on most blocks, no second merge
# kernel, no fence or atomic between a split's stores and the merge. Details: the header of the CUDA source.
#
# The state's parity word and partials are persistent scratch: a state is not reentrant across concurrent streams.

d1f_CUDA = r"""// decode 1|full (batch 1, q_len 1, 16 query / 2 KV heads of 64, page size 1, full layer: no RoPE,
// every key 0 .. seq): gated GQA attention over the FP8 KV cache; writes the new token's K / V row to the cache. Apache
// License 2.0 (see the file header); built on lee101/openkernels attention v45 by the Open Kernel Lab.
//
// What: qkv bf16 [1, 2304] (16 query, 2 K, 2 V, 16 gate heads of 64), FP8 K / V caches [rows][2 x 64], page_table
// [1][cap], seq_lens -> bf16 [1, 1, 1024] = sigmoid(gate) * RMSNorm(attention) per query head. Key seq is the new
// token: its K (RMSNorm) and V, quantized to E4M3 with 1 / kv_scale, are used from shared memory; CTA 0 writes them
// to cache row cache_loc.
//
// Decomposition: NS CTAs (16 <= NS <= 128) x 256 threads; CTA s takes page-table slots [s chunk, (s + 1) chunk), warp
// w 1/8 of that, both KV heads, in 16-key blocks and waves of NRB blocks; per wave every block's K rows are issued
// (one cp.async group each), then their V rows. Warps 1, 2 build the KV heads' Q^T B fragments (RMSNorm, f16) before
// the one CTA barrier. m16n8k16 f16 MMAs (FP32 accumulate), transposed so the 16 keys fill M:
//   (1) per K_i: S^T = K Q^T (E4M3 -> f16 in registers); a lazy reference (log2 units) moves only when a score
//       exceeds it by more than 8 (warp vote), so P <= 2^8 fits f16; P and the reference go into slot i's consumed K
//       half; l += P on a fifth m-tile of ones;
//   (2) per V_i: O rescaled to block i's reference if it moved there (rare), then O^T += V^T P^T.
//
// Merge: the CTA folds its 8 warps in fixed order and stores its split's partial: wo [NS][16][64] f16 O / L, wml
// [NS][16] (M, L) f32. Every 8 B word carries this launch's parity in bit 0 (of its first f16 / of L; readers clear
// it), stored relaxed: no fence, no counter. The parity is word cnt[0], read by every CTA at its start and flipped by
// CTA 0 once every split has stored; every launch rewrites every word, so a stale word carries the other parity. CTAs
// 0 .. 15 each merge one head over all splits in fixed order, re-reading stale words until all are in, then apply
// RMSNorm and the gate. A warm-up CTA (s = NS, global side effects off) pulls the tail's code into L2. Fixed orders:
// replays are bitwise identical. The parity word and the partials are persistent scratch.
//
// Shared memory (from the 128-aligned base sb): warp w's ring at NRB 4096 w, slot i at + 4096 i: K rows [16][128 B],
// V rows at + 2048 (swizzled, d1f_fk / d1f_fv); after S^T the K half holds P's B fragments [32][16 B] and the
// reference [32][16 B]; after the loop the warp's partial, then the merge's. tab = 8 NRB 4096: the new K, V rows
// (128 B each); tab + 256: gate values [16][64] bf16; tab + 2304: Q^T B fragments [2][4 k-steps][32 lanes][8 B].
//
// Why fast: one launch, the merge in 16 split CTAs (no grid barrier); loads issued before seq is needed; the whole wave
// in flight, K before V, so one PV step follows the last arrival; no CTA barrier in the loop; few rescales;
// conflict-free swizzles; readiness travels with the data.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#define D 64
""" + COMMON_CUH + r"""
#define NRB 5  // ring slots per warp = blocks per wave

// c += A B, m16n8k16, f16 inputs, f32 accumulate
__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                      uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movt(uint32_t a) {  // 8x8 b16 fragment -> fragment of the transpose
  uint32_t d;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
  return d;
}
// ring-slot swizzles (chunk c of row r at c ^ f(r)). K: rows 2q, 2q + 1 in different 64 B halves (conflict-free);
// V: rows 2t, 2t + 1 share the XOR (a lane's 8 V loads: 2 base registers)
__device__ __forceinline__ int d1f_fk(int r) { return ((r & 1) << 2) | ((r >> 1) & 3); }
__device__ __forceinline__ int d1f_fv(int r) { return r & 6; }
// 2 x e4m3 in the low / high 16 bits of w -> f16x2
__device__ __forceinline__ uint32_t d1f_cvl(uint32_t w) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, l;\n}\n" : "=r"(r) : "r"(w));
  return r;
}
__device__ __forceinline__ uint32_t d1f_cvh(uint32_t w) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(w));
  return r;
}

// maxp = cap; chunk / wch: slots per CTA / warp; qsc = qk_scale_factor; qk = sm_scale * kv_scale * log2 e;
// kinv / vinv = 1 / kv_scale (new K / V); vscale = kv_scale
struct P1 {
  const __nv_bfloat16* qkv;
  const int64_t* loc;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq;
  float* wo;
  float* wml;
  unsigned long long* cnt;
  __nv_bfloat16* out;
  int maxp, NS, chunk, wch;
  float qsc, qk, kinv, vinv, vscale;
};

// one CTA per split s, plus the warm-up CTA s = NS
__global__ void __launch_bounds__(256, 1) d1f(P1 p) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x;
  const int maxk = p.maxp;
  const int cs = min(s * p.chunk, maxk), ce = min(cs + p.chunk, maxk);
  const int ws = min(cs + w * p.wch, ce), we0 = min(ws + p.wch, ce);
  const int* ptb = p.pt;
  // wave 0's page-table entries in copy order: the first loads
  int pe[NRB][4];
#pragma unroll
  for (int i = 0; i < NRB; i++)
#pragma unroll
    for (int q = 0; q < 4; q++) pe[i][q] = ptb[min(ws + i * 16 + q * 4 + (lane >> 3), maxk - 1)];
  const __nv_bfloat16* row0 = p.qkv;
  const bool qprod = (w == 1 || w == 2);
  const int qph = w - 1;
  uint4 qraw[2];
  if (qprod) {
    const uint4* qp = (const uint4*)(row0 + (qph * 8 + g) * D + t * 16);
    qraw[0] = qp[0];
    qraw[1] = qp[1];
  }
  uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
  if (w == 0) {
    const int h = lane >> 4, d0 = (lane & 15) * 4;
    kraw = *(const uint2*)(row0 + 16 * D + h * D + d0);
    vraw = *(const uint2*)(row0 + 18 * D + h * D + d0);
  }
  const uint2 gpre = *(const uint2*)(row0 + 20 * D + tid * 4);
  const long long lcn = (w == 0 && s == 0) ? (long long)p.loc[0] : 0;
  const int seq = p.seq[0];
  uint32_t par0 = 0;
  if (tid == 0) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(par0) : "l"(p.cnt) : "memory");
  const int we = min(we0, seq + 1);
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = ((uint32_t)__cvta_generic_to_shared(smem) + 127u) & ~127u;
  const uint32_t tab = sb + 8 * NRB * 4096;
  const uint32_t ring = sb + w * NRB * 4096;
  const int c = lane & 7;
  const int nb = max(0, (we - ws + 15) >> 4);
  const int lim = min(we, seq);  // keys below lim are history rows
  // a lane's copy destinations in a slot: row 4q + (lane >> 3), chunk c
  uint32_t dq[2][4];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const int r = q * 4 + (lane >> 3);
    dq[0][q] = r * 128 + ((c ^ d1f_fk(r)) << 4);
    dq[1][q] = 2048 + r * 128 + ((c ^ d1f_fv(r)) << 4);
    // pinned in registers (not recomputed per block)
    asm volatile("mov.b32 %0, %0;" : "+r"(dq[0][q]));
    asm volatile("mov.b32 %0, %0;" : "+r"(dq[1][q]));
  }
  const uint8_t* const sbase[2] = {p.kc + c * 16, p.vc + c * 16};
  int pw[NRB][4];
#pragma unroll
  for (int i = 0; i < NRB; i++)
#pragma unroll
    for (int q = 0; q < 4; q++) pw[i][q] = pe[i][q];
  uint32_t qb[2][4][2];  // lane (g, t): Q^T B fragments, head h*8+g, k-step kk = dims 16t + 4kk .. + 3 (f16)
  const uint32_t qsm = tab + 256 + 2048;
  const uint32_t gsm = tab + 256;
  // S^T (16 keys x 8 heads), O^T (16 dims x 8 heads): lane (g, t) holds heads 2t, 2t + 1 of kv head h
  float o[2][4][4], mx[2][2], ls[2][4];  // ls: the ones m-tile
  const float qk = p.qk;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    mx[h][0] = mx[h][1] = -INFINITY;
    ls[h][0] = ls[h][1] = ls[h][2] = ls[h][3] = 0.f;
#pragma unroll
    for (int n = 0; n < 4; n++) o[h][n][0] = o[h][n][1] = o[h][n][2] = o[h][n][3] = 0.f;
  }
  // slot offsets: K rows g, g + 8, chunk 4h + t; V rows 2t, + 1, + 8, + 9, chunk 4h + (g >> 1), half g & 1
  const uint32_t kof = g * 128 + ((t ^ d1f_fk(g)) << 4),
                 vof = 2048 + t * 256 + (((g >> 1) ^ (2 * t)) << 4) + (g & 1) * 8;
  const float iqk = __fdividef(1.f, qk);
  float th[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}},
        cr[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}};
  // waves of NRB blocks (every warp runs the first pass: the CTA barrier). Rows past we zero-filled from distinct
  // addresses, key seq patched in from tab. Waits: an empty group per step, then wait_group 2 NRB (K_i at step i of
  // (1), V_i at step i of (2); (1) padded to NRB steps)
  int kb0 = ws;
  do {
#pragma unroll
    for (int kv = 0; kv < 2; kv++)
#pragma unroll
      for (int i = 0; i < NRB; i++) {
        const int kb = kb0 + 16 * i;
        const uint32_t d0 = ring + i * 4096;
        if (kb + 16 <= lim) {
#pragma unroll
          for (int q = 0; q < 4; q++) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0 + dq[kv][q]),
                         "l"(sbase[kv] + (size_t)pw[i][q] * 128));
          }
        } else if (kb < we) {
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int r = q * 4 + (lane >> 3), kp = kb + r;
            // key seq is patched in when it is this warp's; past we: zero-fill
            if (kp != seq || kp >= we) {
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d0 + dq[kv][q]),
                           "l"(sbase[kv] + (size_t)(kp < we ? pw[i][q] : r) * 128), "r"(kp < we ? 16 : 0));
            }
          }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      }
    if (kb0 == ws) {  // the first pass
      asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(gsm + tid * 8), "r"(gpre.x), "r"(gpre.y));
      if (w == 0) {  // new key (RMSNorm) and value, quantized to E4M3
        const int h = lane >> 4, d0 = (lane & 15) * 4;
        float k[4], v[4], ss = 0.f;
        const __nv_bfloat16* kr = (const __nv_bfloat16*)&kraw;
        const __nv_bfloat16* vr = (const __nv_bfloat16*)&vraw;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          k[i] = __bfloat162float(kr[i]);
          v[i] = __bfloat162float(vr[i]);
          ss += k[i] * k[i];
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
        for (int i = 0; i < 4; i++) k[i] *= rn;
        uint32_t kb4 = 0, vb4 = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_fp8_e4m3 fk(k[i] * p.kinv), fv(v[i] * p.vinv);
          kb4 |= (uint32_t)fk.__x << (8 * i);
          vb4 |= (uint32_t)fv.__x << (8 * i);
        }
        asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(tab + h * D + d0), "r"(kb4));
        asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(tab + 128 + h * D + d0), "r"(vb4));
        if (s == 0) {
          *(uint32_t*)(p.kc + (size_t)lcn * 128 + h * D + d0) = kb4;
          *(uint32_t*)(p.vc + (size_t)lcn * 128 + h * D + d0) = vb4;
        }
      }
      if (qprod) {
        const int h = qph;
        const __nv_bfloat162* bb = (const __nv_bfloat162*)&qraw[0];
        const __nv_bfloat162* bc = (const __nv_bfloat162*)&qraw[1];
        float x[16], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float2 f = __bfloat1622float2(bb[i]);
          x[2 * i] = f.x;
          x[2 * i + 1] = f.y;
          f = __bfloat1622float2(bc[i]);
          x[8 + 2 * i] = f.x;
          x[9 + 2 * i] = f.y;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rn = rsqrtf(ss / D + 1e-5f) * p.qsc;
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] *= rn;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t b0 = pk(x[4 * j], x[4 * j + 1]), b1 = pk(x[4 * j + 2], x[4 * j + 3]);
          asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(qsm + h * 1024 + j * 256 + lane * 8), "r"(b0), "r"(b1)
                       : "memory");
        }
      }
      __syncthreads();  // tab, gate values, Q fragments ready
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int j = 0; j < 4; j++)
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                       : "=r"(qb[h][j][0]), "=r"(qb[h][j][1])
                       : "r"(qsm + h * 1024 + j * 256 + lane * 8)
                       : "memory");
      if (s < 16) {  // a merger's poll lines into L2, after the CTA's copies (never ahead of the page-table reads)
        const int k = tid & 127;
        if (k < p.NS) {
          const void* a = tid < 128 ? (const void*)((const __half*)p.wo + ((size_t)k * 16 + s) * D)
                                    : (const void*)(p.wml + (size_t)k * 32);
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(a));
        }
      }
    }
    if (kb0 <= seq && seq < we && seq < kb0 + 16 * NRB) {  // the new token's row in this wave: from tab into its slot
      const int i = (seq - kb0) >> 4, r = (seq - kb0) & 15;
      if ((lane >> 3) == (r >> 2)) {
        const uint32_t d0 = ring + i * 4096 + r * 128;
        uint4 kv, vv;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(kv.x), "=r"(kv.y), "=r"(kv.z), "=r"(kv.w)
                     : "r"(tab + c * 16));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(vv.x), "=r"(vv.y), "=r"(vv.z), "=r"(vv.w)
                     : "r"(tab + 128 + c * 16));
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(d0 + ((c ^ d1f_fk(r)) << 4)), "r"(kv.x), "r"(kv.y),
                     "r"(kv.z), "r"(kv.w));
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(d0 + 2048 + ((c ^ d1f_fv(r)) << 4)), "r"(vv.x),
                     "r"(vv.y), "r"(vv.z), "r"(vv.w));
      }
    }
    if (kb0 < we) {
      const int nr = min(NRB, (we - kb0 + 15) >> 4);
      uint32_t mvm = 0;  // bit i: the reference moved at block i
#pragma unroll 1
      for (int i = 0; i < nr; i++) {
        asm volatile("cp.async.commit_group;\ncp.async.wait_group %0;\n" ::"n"(2 * NRB) : "memory");
        __syncwarp();
        const uint32_t sk = ring + i * 4096;
        const int kb = kb0 + 16 * i;
        uint4 kw[2][2];
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int n = 0; n < 2; n++)
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(kw[h][n].x), "=r"(kw[h][n].y), "=r"(kw[h][n].z), "=r"(kw[h][n].w)
                         : "r"(sk + (kof ^ (h * 64)) + 1024 * n));
        // raw q.k: keys g, g + 8 x heads 2t, 2t + 1
        float v[2][4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          float sa[4] = {0.f, 0.f, 0.f, 0.f}, sz[4] = {0.f, 0.f, 0.f, 0.f};
          const uint32_t k0[4] = {kw[h][0].x, kw[h][0].y, kw[h][0].z, kw[h][0].w},
                         k1[4] = {kw[h][1].x, kw[h][1].y, kw[h][1].z, kw[h][1].w};
#pragma unroll
          for (int kk = 0; kk < 4; kk++)
            mma16(kk & 1 ? sz : sa, d1f_cvl(k0[kk]), d1f_cvl(k1[kk]), d1f_cvh(k0[kk]), d1f_cvh(k1[kk]), qb[h][kk][0],
                  qb[h][kk][1]);
#pragma unroll
          for (int j = 0; j < 4; j++) v[h][j] = sa[j] + sz[j];
        }
        if (kb + 16 > we) {  // the warp's last block: keys past we masked
#pragma unroll
          for (int h = 0; h < 2; h++)
#pragma unroll
            for (int j = 0; j < 4; j++)
              if (kb + g + 8 * (j >> 1) >= we) v[h][j] = -INFINITY;
        }
        float bq[2][2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          bq[h][0] = fmaxf(v[h][0], v[h][2]);
          bq[h][1] = fmaxf(v[h][1], v[h][3]);
        }
        // P with the current reference (recomputed below if it moves)
        float pr[2][4];
        uint32_t pb[2][2];
        auto probs = [&](int h) {
          pr[h][0] = ex2(fmaf(v[h][0], qk, -mx[h][0]));
          pr[h][1] = ex2(fmaf(v[h][1], qk, -mx[h][1]));
          pr[h][2] = ex2(fmaf(v[h][2], qk, -mx[h][0]));
          pr[h][3] = ex2(fmaf(v[h][3], qk, -mx[h][1]));
          // keys 2t, 2t + 1 (+ 8) of head g
          pb[h][0] = movt(pk(pr[h][0], pr[h][1]));
          pb[h][1] = movt(pk(pr[h][2], pr[h][3]));
        };
        probs(0);
        probs(1);
        const bool moved = __any_sync(
            0xffffffffu, (bq[0][0] > th[0][0] || bq[0][1] > th[0][1]) || (bq[1][0] > th[1][0] || bq[1][1] > th[1][1]));
        if (moved) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            float b0 = bq[h][0], b1 = bq[h][1];
#pragma unroll
            for (int x = 4; x < 32; x <<= 1) {
              b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, x));
              b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, x));
            }
            const float n0 = fmaxf(mx[h][0], b0 * qk), n1 = fmaxf(mx[h][1], b1 * qk);
            const float s0 = ex2(mx[h][0] - n0), s1 = ex2(mx[h][1] - n1);  // l to the new reference (0 while -inf)
            ls[h][0] *= s0;
            ls[h][1] *= s1;
            ls[h][2] *= s0;
            ls[h][3] *= s1;
            mx[h][0] = n0;
            mx[h][1] = n1;
            th[h][0] = (n0 + 8.f) * iqk;
            th[h][1] = (n1 + 8.f) * iqk;
            probs(h);
          }
        }
        // l += sum of P (ones tile)
#pragma unroll
        for (int h = 0; h < 2; h++)
          mma16(ls[h], 0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u, pb[h][0], pb[h][1]);
        mvm |= (uint32_t)moved << i;
        __syncwarp();  // every lane's K loads done before the slot's K half is overwritten
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sk + lane * 16), "r"(pb[0][0]), "r"(pb[0][1]),
                     "r"(pb[1][0]), "r"(pb[1][1]));
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"r"(sk + 512 + lane * 16), "f"(mx[0][0]),
                     "f"(mx[0][1]), "f"(mx[1][0]), "f"(mx[1][1]));
      }
#pragma unroll 1
      for (int i = nr; i < NRB; i++)
        asm volatile("cp.async.commit_group;\n" ::
                         : "memory");  // pad (1) to NRB steps
#pragma unroll 1
      for (int i = 0; i < nr; i++) {
        // before V_i's wait: P fragments; O rescaled if the reference moved at block i
        const uint32_t sk = ring + i * 4096;
        uint32_t pb[2][2];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(pb[0][0]), "=r"(pb[0][1]), "=r"(pb[1][0]), "=r"(pb[1][1])
                     : "r"(sk + lane * 16));
        if ((mvm >> i) & 1u) {
          float rf[2][2];
          asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                       : "=f"(rf[0][0]), "=f"(rf[0][1]), "=f"(rf[1][0]), "=f"(rf[1][1])
                       : "r"(sk + 512 + lane * 16));
#pragma unroll
          for (int h = 0; h < 2; h++) {  // (O is 0 while cr is -inf)
            const float s0 = ex2(cr[h][0] - rf[h][0]), s1 = ex2(cr[h][1] - rf[h][1]);
            cr[h][0] = rf[h][0];
            cr[h][1] = rf[h][1];
#pragma unroll
            for (int mt = 0; mt < 4; mt++) {
              o[h][mt][0] *= s0;
              o[h][mt][1] *= s1;
              o[h][mt][2] *= s0;
              o[h][mt][3] *= s1;
            }
          }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group %0;\n" ::"n"(2 * NRB) : "memory");
        __syncwarp();
        uint2 vw[2][4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int ro[4] = {0, 128, 1024, 1152};
#pragma unroll
          for (int q = 0; q < 4; q++)
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                         : "=r"(vw[h][q].x), "=r"(vw[h][q].y)
                         : "r"(sk + (vof ^ (h * 64)) + ro[q]));
        }
        // V^T A fragments: keys 2t, 2t + 1 (a0, a1), 2t + 8, 2t + 9 (a2, a3); m-tile mt rows g, g + 8 = dims 8g + 2mt,
        // 8g + 2mt + 1
        uint32_t va[2][4][4];
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            const int wi = mt >> 1;
            const uint32_t sel = (mt & 1) ? 0x7362u : 0x5140u;
            const uint32_t x0 = wi ? vw[h][0].y : vw[h][0].x, x1 = wi ? vw[h][1].y : vw[h][1].x,
                           x2 = wi ? vw[h][2].y : vw[h][2].x, x3 = wi ? vw[h][3].y : vw[h][3].x;
            const uint32_t u01 = __byte_perm(x0, x1, sel), u23 = __byte_perm(x2, x3, sel);
            va[h][mt][0] = d1f_cvl(u01);
            va[h][mt][1] = d1f_cvh(u01);
            va[h][mt][2] = d1f_cvl(u23);
            va[h][mt][3] = d1f_cvh(u23);
          }
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            float cc[4] = {o[h][mt][0], o[h][mt][1], o[h][mt][2], o[h][mt][3]};
            mma16(cc, va[h][mt][0], va[h][mt][1], va[h][mt][2], va[h][mt][3], pb[h][0], pb[h][1]);
            o[h][mt][0] = cc[0];
            o[h][mt][1] = cc[1];
            o[h][mt][2] = cc[2];
            o[h][mt][3] = cc[3];
          }
      }
    }
    kb0 += 16 * NRB;
    if (kb0 < we) {  // the next wave's page-table entries (the slots are consumed)
#pragma unroll
      for (int i = 0; i < NRB; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) pw[i][q] = ptb[min(kb0 + i * 16 + q * 4 + (lane >> 3), maxk - 1)];
      __syncwarp();
    }
  } while (kb0 < we);
  asm volatile("cp.async.wait_group 0;\n");
  __syncwarp();            // the ring is free
  constexpr int RB = 144;  // bytes per partial row: 64 f16 (O / l) + 16 pad
  // warp k's partial at the start of its ring: [16 rows][RB] f16 O / l, then [16] (max, sum) f32
  const uint32_t wp0 = sb;
  auto wpart = [&](int k) -> uint32_t { return wp0 + k * NRB * 4096; };
  const uint32_t mo = wpart(w);
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float l = ls[h][e];  // every row of the ones tile holds the full sum
      const float inv = l > 0.f ? __fdividef(1.f, l) : 0.f;
      const int r = h * 8 + 2 * t + e;
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(mo + r * RB + 16 * g),
                   "r"(pk(o[h][0][e] * inv, o[h][0][e + 2] * inv)), "r"(pk(o[h][1][e] * inv, o[h][1][e + 2] * inv)),
                   "r"(pk(o[h][2][e] * inv, o[h][2][e + 2] * inv)), "r"(pk(o[h][3][e] * inv, o[h][3][e + 2] * inv)));
      if (g == 0)
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(mo + 16 * RB + r * 8), "f"(nb ? mx[h][e] : -INFINITY),
                     "f"(l));
    }
  __shared__ uint32_t par_s;
  if (tid == 0) par_s = par0 & 1u;
  __syncthreads();
  // CTA combine of the 8 warps (fixed order)
  const int r = tid >> 4, dv = tid & 15;
  float2 mlk[8];
  uint2 vk[8];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(mlk[k].x), "=f"(mlk[k].y)
                 : "r"(wpart(k) + 16 * RB + r * 8));
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(vk[k].x), "=r"(vk[k].y) : "r"(wpart(k) + r * RB + dv * 8));
  }
  const float M = fmaxf(fmaxf(fmaxf(mlk[0].x, mlk[1].x), fmaxf(mlk[2].x, mlk[3].x)),
                        fmaxf(fmaxf(mlk[4].x, mlk[5].x), fmaxf(mlk[6].x, mlk[7].x)));
  float wk[8];
#pragma unroll
  for (int k = 0; k < 8; k++) wk[k] = mlk[k].x == -INFINITY ? 0.f : ex2(mlk[k].x - M) * mlk[k].y;
  float L;
  float4 acc;
  {
    float l2[4];
    float4 a2[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 x0 = __half22float2(*(const __half2*)&vk[2 * k].x),
                   y0 = __half22float2(*(const __half2*)&vk[2 * k].y);
      const float2 x1 = __half22float2(*(const __half2*)&vk[2 * k + 1].x),
                   y1 = __half22float2(*(const __half2*)&vk[2 * k + 1].y);
      l2[k] = wk[2 * k] + wk[2 * k + 1];
      a2[k] = make_float4(fmaf(wk[2 * k + 1], x1.x, wk[2 * k] * x0.x), fmaf(wk[2 * k + 1], x1.y, wk[2 * k] * x0.y),
                          fmaf(wk[2 * k + 1], y1.x, wk[2 * k] * y0.x), fmaf(wk[2 * k + 1], y1.y, wk[2 * k] * y0.y));
    }
    L = (l2[0] + l2[1]) + (l2[2] + l2[3]);
    acc = make_float4((a2[0].x + a2[1].x) + (a2[2].x + a2[3].x), (a2[0].y + a2[1].y) + (a2[2].y + a2[3].y),
                      (a2[0].z + a2[1].z) + (a2[2].z + a2[3].z), (a2[0].w + a2[1].w) + (a2[2].w + a2[3].w));
  }
  const uint32_t par = par_s;
  const bool dry = s == p.NS;  // the warm-up CTA
  if (!dry) {
    const float inv = L > 0.f ? __fdividef(1.f, L) : 0.f;
    const unsigned long long ow64 =
        ((unsigned long long)pk(acc.z * inv, acc.w * inv) << 32) | ((pk(acc.x * inv, acc.y * inv) & ~1u) | par);
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"((__half*)p.wo + ((size_t)s * 16 + r) * D + dv * 4),
                 "l"(ow64)
                 : "memory");
  }
  if (dv == 0 && !dry) {
    const unsigned long long ml64 = ((unsigned long long)((__float_as_uint(L) & ~1u) | par) << 32) | __float_as_uint(M);
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"(p.wml + ((size_t)s * 16 + r) * 2), "l"(ml64) : "memory");
  }
  // CTAs 0 .. 15 merge head row s; the warm-up CTA runs it dry
  if (s >= 16 && !dry) return;
  __syncthreads();  // the combine's reads done before the rings are reused
  // warp w folds splits w + 8 kh + 16 j (lane d4 + 16 kh), halves meet by shuffle, the 8 warps in smem, warp 0
  // finishes. A word is in once its tag equals par
  const int d4 = lane & 15, kh = lane >> 4, hr = s & 15;
  const char* obase = (const char*)p.wo + (size_t)((w + 8 * kh) * 16 + hr) * 128 + d4 * 8;
  const char* mbase = (const char*)p.wml + (size_t)((w + 8 * kh) * 16 + hr) * 8;
  // warp-uniform rounds: re-read the missing words, then fold all as they stand (the fold's code warms up early)
  float Mw, lw;
  float4 ow;
  {
    unsigned long long om[8], mw[8];
    uint32_t need = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) need |= (w + 8 * kh + 16 * j < p.NS && !dry ? 1u : 0u) << j;
    const uint32_t pb = par;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      om[j] = pb ^ 1u;
      mw[j] = (unsigned long long)(pb ^ 1u) << 32;
    }
    while (true) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (need & (1u << j)) {  // 8 B scalar loads (single-copy atomic, as the stores)
          asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(om[j]) : "l"(obase + j * 32768) : "memory");
          asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(mw[j]) : "l"(mbase + j * 2048) : "memory");
        }
      uint32_t stale = 0;  // bit j: a word of split j still carries the other parity
#pragma unroll
      for (int j = 0; j < 8; j++) stale |= (((((uint32_t)om[j]) ^ pb) | (((uint32_t)(mw[j] >> 32)) ^ pb)) & 1u) << j;
      need &= stale;
      float2 mlv[8];
      uint2 vv[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {  // the tags cleared; splits past NS weigh 0
        const unsigned long long o = om[j] & ~1ull, m = mw[j] & ~(1ull << 32);
        vv[j] = make_uint2((uint32_t)o, (uint32_t)(o >> 32));
        mlv[j] = make_float2(w + 8 * kh + 16 * j < p.NS ? __uint_as_float((uint32_t)m) : -INFINITY,
                             __uint_as_float((uint32_t)(m >> 32)));
      }
      float mm = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; j++) mm = fmaxf(mm, mlv[j].x);
      Mw = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, 16));
      float l2[2] = {0.f, 0.f};
      float4 a2[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int q = j & 1;
        const float wj = mlv[j].x == -INFINITY ? 0.f : ex2(mlv[j].x - Mw) * mlv[j].y;
        const float2 xa = __half22float2(*(const __half2*)&vv[j].x), xb = __half22float2(*(const __half2*)&vv[j].y);
        l2[q] += wj;
        a2[q].x = fmaf(wj, xa.x, a2[q].x);
        a2[q].y = fmaf(wj, xa.y, a2[q].y);
        a2[q].z = fmaf(wj, xb.x, a2[q].z);
        a2[q].w = fmaf(wj, xb.y, a2[q].w);
      }
      lw = l2[0] + l2[1];
      ow = make_float4(a2[0].x + a2[1].x, a2[0].y + a2[1].y, a2[0].z + a2[1].z, a2[0].w + a2[1].w);
      lw += __shfl_xor_sync(0xffffffffu, lw, 16);
      ow = make_float4(ow.x + __shfl_xor_sync(0xffffffffu, ow.x, 16), ow.y + __shfl_xor_sync(0xffffffffu, ow.y, 16),
                       ow.z + __shfl_xor_sync(0xffffffffu, ow.z, 16), ow.w + __shfl_xor_sync(0xffffffffu, ow.w, 16));
      if (!__any_sync(0xffffffffu, need != 0)) break;
    }
  }
  float* xs = (float*)smem;  // [8 warps][16 d4] float4 O, then [8] (max, sum)
  if (kh == 0) {
    ((float4*)xs)[w * 16 + d4] = ow;
    if (d4 == 0) ((float2*)(xs + 512))[w] = make_float2(Mw, lw);
  }
  __syncthreads();
  // every split has stored (so has read the parity): flip it
  if (s == 0 && tid == 0)
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(p.cnt), "r"(par_s ^ 1u) : "memory");
  if (w == 0) {  // lane (d4, kh): warp results 4 kh .. + 3, dims 4 d4 .. + 3
    float2 gm[4];
    float4 go[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      gm[k] = ((const float2*)(xs + 512))[kh * 4 + k];
      go[k] = ((const float4*)xs)[(kh * 4 + k) * 16 + d4];
    }
    float mr = fmaxf(fmaxf(gm[0].x, gm[1].x), fmaxf(gm[2].x, gm[3].x));
    const float Mr = fmaxf(mr, __shfl_xor_sync(0xffffffffu, mr, 16));
    float wg[4];
#pragma unroll
    for (int k = 0; k < 4; k++) wg[k] = gm[k].x == -INFINITY ? 0.f : ex2(gm[k].x - Mr);
    float l = fmaf(wg[1], gm[1].y, wg[0] * gm[0].y) + fmaf(wg[3], gm[3].y, wg[2] * gm[2].y);
    float4 o4 = make_float4(fmaf(wg[1], go[1].x, wg[0] * go[0].x) + fmaf(wg[3], go[3].x, wg[2] * go[2].x),
                            fmaf(wg[1], go[1].y, wg[0] * go[0].y) + fmaf(wg[3], go[3].y, wg[2] * go[2].y),
                            fmaf(wg[1], go[1].z, wg[0] * go[0].z) + fmaf(wg[3], go[3].z, wg[2] * go[2].z),
                            fmaf(wg[1], go[1].w, wg[0] * go[0].w) + fmaf(wg[3], go[3].w, wg[2] * go[2].w));
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    o4 = make_float4(o4.x + __shfl_xor_sync(0xffffffffu, o4.x, 16), o4.y + __shfl_xor_sync(0xffffffffu, o4.y, 16),
                     o4.z + __shfl_xor_sync(0xffffffffu, o4.z, 16), o4.w + __shfl_xor_sync(0xffffffffu, o4.w, 16));
    const float inv = __fdividef(p.vscale, l);
    const float4 a4 = make_float4(o4.x * inv, o4.y * inv, o4.z * inv, o4.w * inv);
    float ss = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
#pragma unroll
    for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
    const float rn = rsqrtf(ss / D + 1e-5f);
    if (kh == 0) {
      uint2 u;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(u.x), "=r"(u.y) : "r"(gsm + (hr * 64 + d4 * 4) * 2));
      const __nv_bfloat16* gb = (const __nv_bfloat16*)&u;
      const float vals[4] = {a4.x, a4.y, a4.z, a4.w};
      __nv_bfloat16 ob[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        ob[i] = __float2bfloat16(__fdividef(vals[i] * rn, 1.f + __expf(-__bfloat162float(gb[i]))));
      if (!dry) *(uint2*)(p.out + (size_t)hr * D + d4 * 4) = *(uint2*)ob;
    }
  }
}

static constexpr int D1F_SMEM = 8 * NRB * 4096 + 256 + 2048 + 2048 + 128;
static void d1f_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    cudaGetLastError();
    TORCH_CHECK(false, "d1f: ", what, ": ", cudaGetErrorString(e));
  }
}
// returns how many d1f CTAs fit at once: the 16 mergers spin until every split has stored, so a split still to run
// needs room beside them (the caller requires more than 16)
int64_t prep_d1f() {
  d1f_check(cudaFuncSetAttribute(d1f, cudaFuncAttributeMaxDynamicSharedMemorySize, D1F_SMEM),
            "the shared-memory attribute");
  int dev = 0, sms = 0, per_sm = 0;
  d1f_check(cudaGetDevice(&dev), "the current device");
  d1f_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "the SM count");
  d1f_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, d1f, 256, D1F_SMEM), "the occupancy query");
  return (int64_t)per_sm * sms;
}
void run_d1f(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
             torch::Tensor seq, torch::Tensor wo, torch::Tensor wml, torch::Tensor cnt, torch::Tensor out, double qsc,
             double sm_scale, double kv_scale, int64_t NS
) {
  TORCH_CHECK(NS >= 16 && NS <= 128 && pt.size(0) == 1 && seq.size(0) == 1, "d1f: B = 1 and NS >= 16");
  P1 p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr();
  p.vc = (uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.wo = wo.data_ptr<float>();
  p.wml = wml.data_ptr<float>();
  p.cnt = (unsigned long long*)cnt.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.maxp = pt.size(1);
  p.NS = (int)NS;
  p.chunk = (p.maxp + p.NS - 1) / p.NS;
  p.wch = (p.chunk + 7) / 8;
  TORCH_CHECK((long long)p.chunk * p.NS >= p.maxp && 8 * p.wch >= p.chunk, "d1f: split cover");
  p.qsc = qsc;
  p.qk = (float)(sm_scale * 1.4426950408889634);
  p.kinv = 1.f / kv_scale;
  p.vinv = 1.f / kv_scale;
  p.vscale = kv_scale;
  d1f<<<(int)NS + 1, 256, D1F_SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}
"""

# batch 1, q_len 1, 16 / 2 heads of 64, page size 1, full layer, more than 17 x 128 page-table slots
d1f_SHAPES = ["decode 1|full"]
d1f_DETERMINISTIC = True  # the mergers fold the splits in a fixed order
d1f_NAME = "attn_decode1_full_r11vl"  # the extension (load_inline name)
d1f_MERGERS = 16  # CTAs 0 .. 15 merge, one head row each, waiting for every split: more CTAs than this must fit at once
d1f_DECL = (
    "int64_t prep_d1f(); void run_d1f(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, "
    "torch::Tensor pt, "
    "torch::Tensor seq, torch::Tensor wo, torch::Tensor wml, torch::Tensor cnt, torch::Tensor out, double qsc, "
    "double sm_scale, "
    "double kv_scale, int64_t NS);"
)


def d1f__load(name, defines=(), decl=d1f_DECL):
    return load_inline(
        name,
        cpp_sources=decl,
        cuda_sources=d1f_CUDA,
        functions=["prep_d1f", "run_d1f"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def d1f_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        raise ValueError("d1f: this file carries no PDL form")
    return d1f__load(d1f_NAME)


def d1f_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already) with its launch attribute, the split count and
    the merge scratch (partials tagged 1, the parity word 0). Raises if the attribute cannot be set or the GPU cannot
    hold more than the merge's MERGERS CTAs at once."""
    NS = min(128, (limits.max_pages + NSDIV - 1) // NSDIV)  # 128 splits: 8 per merge thread
    if (
        (limits.batch, limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size)
        != (1, 1, 16, 2, 64, 1)
        or limits.window
        or not 16 <= NS <= 128
    ):
        raise ValueError(f"d1f: {limits} is outside decode 1|full")
    ext = d1f_build(pdl=pdl) if ext is None else ext
    resident = ext.prep_d1f()  # raises if the attribute or a query fails
    if resident <= d1f_MERGERS:
        raise RuntimeError(
            f"d1f: {resident} CTAs fit on the GPU at once <= {d1f_MERGERS}: the merge's waiting CTAs would "
            "leave no room for a split still to arrive"
        )
    dev = limits.device
    # the partials' words start with tag 1 (bit 0 of every 32-bit word set): launch 0 (parity 0) never takes them
    tag1 = lambda n: torch.ones((n,), dtype=torch.int32, device=dev).view(torch.float32)
    return {
        "ext": ext,
        "NS": NS,
        "wo": tag1(NS * 16 * 64),
        "wml": tag1(NS * 16 * 2),
        "cnt": torch.zeros((2,), dtype=torch.int32, device=dev),
    }


def d1f_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [1, 1, 1024]."""
    cfg = x["config"]
    ks = float(cfg["kv_scale"])
    state["ext"].run_d1f(
        x["qkv"],
        x["cache_loc"],
        x["k_cache"],
        x["v_cache"],
        x["page_table"],
        x["seq_lens"],
        state["wo"],
        state["wml"],
        state["cnt"],
        out,
        float(cfg["qk_scale_factor"]),
        float(cfg["sm_scale"]) * ks,
        ks,
        state["NS"],
    )
    return out


def d1f_kernel_fn(data, state):
    return d1f_run(state, data, torch.empty((1, 1, 16 * 64), dtype=torch.bfloat16, device=data["qkv"].device))




d1f = SimpleNamespace(DETERMINISTIC=d1f_DETERMINISTIC, SHAPES=d1f_SHAPES, build=d1f_build, kernel_fn=d1f_kernel_fn,
                      prepare=d1f_prepare, run=d1f_run)


# ==================================================================================================== module vc
# verify 16|sliding and verify 32|sliding, and every batch 2 .. 32 (serving's verify batches): gated GQA attention of B
# requests' 8 new tokens (q_len 8, 16 query / 2 KV heads of 64, page size 1, a sliding window of at most 2048 keys) over
# the FP8 KV cache, the new tokens' K / V written to the cache, RMSNorm and the sigmoid gate: bf16 out [B, 8, 1024].
#
# How: the 8 tokens x 8 query heads of a KV head are the 64 rows of every wgmma; Q K^T on m64n128k32 / m64n8k32 e4m3
# wgmmas with FP32 accumulators, P V on m64n64k32 e4m3 (FP32 accumulators) with E4M3 P from registers; partials pushed
# with st.async to the token owners in the cluster and folded in a fixed order, then RMSNorm and the gate. Batch 16:
# okl_vcw, one cluster of 8 CTAs of ONE warpgroup (128 threads) per (request, KV head), each CTA a chunk in two 128-key
# steps, the query work split by token over the ranks (256 small CTAs: every SM busy, each CTA's chain on its own
# scheduler share); each step's K rows are requested before its V rows (step 0 starts on the first wave's K half and
# transposes V after its softmax). Batch 32: okl_vc (2 CTAs of 512 threads per (request, KV head), warpgroup pairs
# taking turns on the softmax): okl_vcw's 64 clusters at 4 CTAs / SM are not all co-resident (63; one second wave). The
# CUDA source's header has the details. Other batches: okl_vcw to batch 16, okl_vc above (a sweep at every serving batch
# beat SGLang 2.2-2.9x).

vc_CUDA = r"""// vc: gated GQA attention verify (8 new tokens per request), batch 2 .. 32
// (okl_vcw to 16, okl_vc above), sliding window (<= 2048 keys), FP8 KV cache. Apache License 2.0 (see the file header);
// built on lee101/openkernels attention v45 by the Open Kernel Lab.
//
// What: per request b (tokens jt = 0..7 at seq + jt) and KV head h (q heads 8h .. 8h + 7): q = RoPE(RMSNorm(q)) in
//   E4M3; new k = RoPE(RMSNorm(k)) / kv_scale, v / kv_scale to E4M3 cache rows loc[8b + jt]; token jt attends positions
//   [max(0, seq + jt - W + 1), seq + jt]; out = RMSNorm(O) * sigmoid(gate), bf16. FP8 cache bytes feed the tensor
//   cores; kv_scale folds into p.qk (base-2 logit scale) and p.vscale.
// Decomposition: wgmma row = 8 token + head, so each K / V row is read once per (b, h). okl_vc (batch 32): clusters of
//   NSP = 2 CTAs of 4 warpgroups; the history is cut into NQ = 4 NSP chunks, each two online-softmax steps of 128
//   keys: S = Q K^T (e4m3 wgmma, FP32 acc), P to E4M3 in registers, O += P V with B = V^T transposed in smem (e4m3
//   wgmma reads B K-major only). The last chunk also attends the 8 new keys (causal). Pairs {0, 1} / {2, 3} alternate
//   the softmax (token on named barriers 8 / 9). okl_vcw (batch 16): see its header.
// Merge: token jt belongs to CTA jt NSP / 8; partials (O / l fp16, (m, l)) reach its inbox by st.shared or st.async
//   (complete_tx on a per-pair inbox mbarrier), folded in a fixed order: no atomics, bitwise deterministic.
// Why fast: 128 CTAs, each K / V byte read once, copies in flight early, one pair's softmax under the other's MMAs.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
""" + COMMON_CUH + r"""
// m64n64 wgmma accumulator operands (read-write) and their asm placeholders
#define VC_WG_S(d)                                                                                            \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),  \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define VC_WG_D                                                                                                      \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%" \
  "30,%31}"
template <int ACC>
// S (+)= Q K^T, 128 keys, k32 (one wgmma)
__device__ __forceinline__ void vc_ss128(float* d, uint64_t da, uint64_t db) {
  if constexpr (ACC == 0)
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%"
        "56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]),
          "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]),
          "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]),
          "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]),
          "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]),
          "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]),
          "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]),
          "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
        : "l"(da), "l"(db));
  else
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%"
        "56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
          "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
          "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
          "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
          "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
          "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
          "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db));
}
__device__ __forceinline__ void vc_rs64(float* d, const uint32_t* a, uint64_t db, int sd) {  // O (+)= P V, k32
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " VC_WG_D
               ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : VC_WG_S(d)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
// S accumulator (m64n64: s[4j + 2hh + e] = row g + 8hh, key 8j + 2t + e) -> e4m3 A fragments of two k32 PV wgmmas
__device__ __forceinline__ void vc_packP8(const float* s, uint32_t* pa) {
#pragma unroll
  for (int c = 0; c < 2; c++) {
    pa[4 * c + 0] = pk8(s[16 * c + 0], s[16 * c + 1], s[16 * c + 4], s[16 * c + 5]);
    pa[4 * c + 1] = pk8(s[16 * c + 2], s[16 * c + 3], s[16 * c + 6], s[16 * c + 7]);
    pa[4 * c + 2] = pk8(s[16 * c + 8], s[16 * c + 9], s[16 * c + 12], s[16 * c + 13]);
    pa[4 * c + 3] = pk8(s[16 * c + 10], s[16 * c + 11], s[16 * c + 14], s[16 * c + 15]);
  }
}
// SW64 byte offset of row r, 16 B chunk c
__device__ __forceinline__ uint32_t vc_sw64(int r, int c) { return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); }
// V staging rows (cp.async destination, read only by vc_vt): key r at row r ^ ((r >> 3) & 1) of an SW64 tile, so each
// ldmatrix matrix (8 keys of one parity, PV key order) spans all 8 16 B bank groups: conflict-free
__device__ __forceinline__ uint32_t vc_vrow(int r, int c) { return vc_sw64(r ^ ((r >> 3) & 1), c); }
// vc_vt lane offsets, warp w (keys 16w .. 16w + 15). vc_la: ldmatrix source in PV's k order (k 4t + i = key
// 8 (i >> 1) + 2t + (i & 1), as vc_packP8); vc_sa: stmatrix.trans destination, 8 dims distinct mod 8 per matrix
__device__ __forceinline__ uint32_t vc_la(int w, int lane) {
  const int ar = lane & 7, am = lane >> 3;
  return vc_vrow(16 * w + 8 * (ar & 1) + 2 * (ar >> 1) + (am & 1), am >> 1);
}
__device__ __forceinline__ uint32_t vc_sa(int w, int lane) {
  const int sr = lane & 7, sm = lane >> 3, d = 16 * (sm >> 1) + 4 * (sr >> 1) + (sr & 1) + 2 * ((sm & 1) ^ (sr >> 2));
  return (uint32_t)(d * 64 + ((w ^ ((d >> 1) & 3)) << 4));
}
// 64 V rows (vc_vrow layout) -> K-major SW64 e4m3 V^T tile (PV's B). Lanes t >= 2 swap the dim pairs of a matrix
// pair, so each matrix's 8 dims are distinct mod 8
__device__ __forceinline__ void vc_vt(uint32_t vrows, uint32_t vt, uint32_t la_off, uint32_t sa_off) {
  const uint32_t la = vrows + la_off, s0 = (threadIdx.x & 2) ? 0x7362u : 0x5140u, s1 = s0 ^ 0x2222u;
  uint32_t x[8], y[8];
  ldsm4(la, x);
  ldsm4(la ^ 32u, x + 4);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    y[2 * q] = __byte_perm(x[2 * q], x[2 * q + 1], s0);
    y[2 * q + 1] = __byte_perm(x[2 * q], x[2 * q + 1], s1);
  }
  stsm4t(vt + sa_off, y);
  stsm4t(vt + sa_off + 2048, y + 4);
}
// kc / vc (kcw / vcw written): E4M3 [nrows, 2, 64]; pt [B, maxp] page table (page size 1); qkv [8B, 2304] bf16
// (q 16x64 | k 2x64 | v 2x64 | gate 16x64); loc [8B] new cache rows; invf [32] RoPE inverse frequencies; ob [8B, 1024]
// bf16; theta 0: no RoPE
struct VCP {
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;
  const __nv_bfloat16* qkv;
  const long long* loc;
  const float* invf;
  __nv_bfloat16* ob;
  uint8_t* kcw;
  uint8_t* vcw;
  int maxp, W;
  long long nrows;
  float theta, kinv, vinv, vscale, qk;
};
// okl_vc smem layout (from the 1024 B aligned base); NQ chunks per cluster, TOKMAX tokens a CTA owns at most
struct VCL {
  static constexpr int NSP = 2, N1 = 128, KPW = 128 + N1, NQ = 4 * NSP, TOKMAX = (8 + NSP - 1) / NSP;
  static constexpr uint32_t K = 0;               // K rows of (wq, step s): (wq * KPW + 128 s) * 64
  static constexpr uint32_t V = 4u * KPW * 64;   // V rows, same indexing
  static constexpr uint32_t VT = 2 * V;          // V^T per warpgroup (8 KB, reused by both steps)
  static constexpr uint32_t QS = VT + 32768u;    // Q: 64 rows x 64 B, SW64
  static constexpr uint32_t NTK = QS + 4096u;    // new keys: 8 rows x 64 B
  static constexpr uint32_t NTV = NTK + 512u;    // new values: 32 rows x 64 B (rows 8..31 zero)
  static constexpr uint32_t NTVT = NTV + 2048u;  // new-key V^T (4 KB)
  // (cos, sin) of position seq + t, frequency f at (t * 32 + f) * 8
  static constexpr uint32_t ROPE = NTVT + 4096u;
  // inbox: [owned token][q head][partial k] 128 B (fp16 O / l)
  static constexpr uint32_t INB = ROPE + 2048u;
  static constexpr uint32_t ML = INB + TOKMAX * 8 * NQ * 128;  // (m, l) [owned token][q head][partial k]
  // gate rows of the owned tokens (bf16, 1 KB per token)
  static constexpr uint32_t GATE = ML + TOKMAX * 8 * NQ * 8;
  // 8 block barriers [step s][wq] + 2 inbox barriers (one per pair)
  static constexpr uint32_t BAR = GATE + TOKMAX * 1024;
  static constexpr int SMEM = (int)BAR + 128 + 1024;
};
__device__ __forceinline__ void vc_mbw(uint32_t bar, uint32_t ph) {  // wait for phase ph of a CTA-local mbarrier
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok)
                 : "r"(bar), "r"(ph)
                 : "memory");
  } while (!ok);
}
// bf16 bits 0..15 -> f32
__device__ __forceinline__ float vc_lo(uint32_t x) { return __uint_as_float(x << 16); }
// bf16 bits 16..31 -> f32
__device__ __forceinline__ float vc_hi(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }
// okl_vc warpgroup step: 128 keys from chunk index s0k. FIRST: o starts at zero; LST: adds the 8 new keys (P = 0
// unless NTW). mid / post: step-1 copies (after V^T / after the softmax turn). n, cs: chunk length, start; lo7: token
// 7's window start (>= every row's start).
template <bool FIRST, bool LST, class F, class G>
__device__ __forceinline__ void vc_step(F&& mid, G&& post, float* o, float* mrow, float* lrow, uint32_t kb, uint32_t vb,
                                        uint32_t vt, uint64_t dQ, uint32_t sb_ntk, uint32_t sb_ntvt, uint32_t la_off,
                                        uint32_t sa_off, int s0k, int n, int cs, int seq, int W, int lo7, bool NTW,
                                        float qk, int w, int t, int wq) {
  constexpr int NK = 128;
  float sv[NK / 2], sn8[4];  // S (m64n128 accumulator layout); S of the 8 new keys
  const uint64_t dK = gdesc_sw64(kb);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  vc_ss128<0>(sv, dQ, dK);
  vc_ss128<1>(sv, dQ + 2, dK + 2);
  if constexpr (LST) {
    const uint64_t dN = gdesc_sw64(sb_ntk);
    ss8<0>(sn8, dQ, dN);
    ss8<1>(sn8, dQ + 2, dN + 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  vc_vt(vb, vt, la_off, sa_off);
  vc_vt(vb + 4096u, vt + 4096u, la_off, sa_off);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T (generic stmatrix) -> wgmma
  mid();  // step 0: this thread's share of pair {0, 1}'s step-1 copies, behind the V^T smem work
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wq) : "memory");  // this warpgroup's V^T tile complete
  // softmax turn: pair g waits for its token on named barrier 8 + g (256 syncing + 256 arriving threads)
  asm volatile("bar.sync %0, 512;\n" ::"r"(8 + (wq >> 1)) : "memory");
  const bool hm = n < s0k + NK || (cs + s0k) < lo7;  // warpgroup-uniform: some key of the step is masked for some row
  // edge: masked slots only in the step's first 8 and last 8 (warpgroup-uniform)
  const int hrel = n - s0k;
  const bool edge = lo7 - (cs + s0k) <= 8 && hrel >= NK - 8;
  // both rows of the thread at once, tree reductions
  float sc[2], rsum[2], bm[2], nmf[2];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int jt = 2 * w + hh, loj = max(0, seq + jt - W + 1);  // rows g + 8 hh: token jt, q head g
    if (hm) {
      if (edge) {
        const int lrel = loj - (cs + s0k);  // <= 8; hrel >= NK - 8
#pragma unroll
        for (int e = 0; e < 2; e++) {
          if (2 * t + e < lrel) sv[2 * hh + e] = -INFINITY;
          if (NK - 8 + 2 * t + e >= hrel) sv[4 * (NK / 8 - 1) + 2 * hh + e] = -INFINITY;
        }
      } else {
#pragma unroll
        for (int j = 0; j < NK / 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int sl = s0k + 8 * j + 2 * t + e;
            if (!(sl < n && cs + sl >= loj)) sv[4 * j + 2 * hh + e] = -INFINITY;
          }
      }
    }
    if constexpr (LST) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = 2 * t + e;
        if (!(NTW && i <= jt && seq + i >= loj)) sn8[2 * hh + e] = -INFINITY;
      }
    }
    float a[NK / 8];
#pragma unroll
    for (int j = 0; j < NK / 8; j++) a[j] = fmaxf(sv[4 * j + 2 * hh], sv[4 * j + 2 * hh + 1]);
#pragma unroll
    for (int j = 0; j < NK / 16; j++) a[j] = fmaxf(a[j], a[j + NK / 16]);
#pragma unroll
    for (int j = 0; j < NK / 32; j++) a[j] = fmaxf(a[j], a[j + NK / 32]);
#pragma unroll
    for (int j = 0; j < NK / 64; j++) a[j] = fmaxf(a[j], a[j + NK / 64]);
    a[0] = fmaxf(a[0], a[1]);
    if constexpr (LST) a[0] = fmaxf(a[0], fmaxf(sn8[2 * hh], sn8[2 * hh + 1]));
    bm[hh] = a[0];
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 1));
#pragma unroll
  for (int hh = 0; hh < 2; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 2));
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const float mn = fmaxf(mrow[hh], bm[hh] == -INFINITY ? -INFINITY : bm[hh] * qk);
    nmf[hh] = mn == -INFINITY ? 0.f : mn;
    sc[hh] = ex2(mrow[hh] - nmf[hh]);
    mrow[hh] = mn;
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
#pragma unroll
    for (int j = 0; j < NK / 8; j++)
#pragma unroll
      for (int e = 0; e < 2; e++) sv[4 * j + 2 * hh + e] = ex2(fmaf(sv[4 * j + 2 * hh + e], qk, -nmf[hh]));
    if constexpr (LST) {
      sn8[2 * hh] = ex2(fmaf(sn8[2 * hh], qk, -nmf[hh]));
      sn8[2 * hh + 1] = ex2(fmaf(sn8[2 * hh + 1], qk, -nmf[hh]));
    }
  }
  // pass the token once the exponentials are issued (MUFU is shared); none after pair {2, 3}'s last step
  if (!LST || (wq >> 1) == 0) asm volatile("bar.arrive %0, 512;\n" ::"r"(8 + ((wq >> 1) ^ 1)) : "memory");
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    float a[NK / 8];
#pragma unroll
    for (int j = 0; j < NK / 8; j++) a[j] = sv[4 * j + 2 * hh] + sv[4 * j + 2 * hh + 1];
    if constexpr (LST) a[0] += sn8[2 * hh] + sn8[2 * hh + 1];
#pragma unroll
    for (int j = 0; j < NK / 16; j++) a[j] += a[j + NK / 16];
#pragma unroll
    for (int j = 0; j < NK / 32; j++) a[j] += a[j + NK / 32];
#pragma unroll
    for (int j = 0; j < NK / 64; j++) a[j] += a[j + NK / 64];
    a[0] += a[1];
    rsum[hh] = a[0];
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) rsum[hh] += __shfl_xor_sync(0xffffffffu, rsum[hh], 1);
#pragma unroll
  for (int hh = 0; hh < 2; hh++) rsum[hh] += __shfl_xor_sync(0xffffffffu, rsum[hh], 2);
  uint32_t pa[NK / 8], pan[4];
  vc_packP8(sv, pa);
  vc_packP8(sv + 32, pa + 8);
  // schedule boundary: keeps ptxas from hoisting the rescale / PV setup into the exponentials (spills)
  if constexpr (!FIRST) asm volatile("fence.acq_rel.cta;" ::: "memory");
  post();  // step 0: pair {2, 3}'s step-1 blocks, after this warpgroup's softmax
  if constexpr (!FIRST) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      o[4 * j] *= sc[0];
      o[4 * j + 1] *= sc[0];
      o[4 * j + 2] *= sc[1];
      o[4 * j + 3] *= sc[1];
    }
    lrow[0] *= sc[0];
    lrow[1] *= sc[1];
  }
  lrow[0] += rsum[0];
  lrow[1] += rsum[1];
  const uint64_t dV = gdesc_sw64(vt);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  vc_rs64(o, pa, dV, FIRST ? 0 : 1);
  vc_rs64(o, pa + 4, dV + 2, 1);
  vc_rs64(o, pa + 8, dV + 256, 1);
  vc_rs64(o, pa + 12, dV + 256 + 2, 1);
  if constexpr (LST) {
    pan[0] = pk8(sn8[0], sn8[1], 0.f, 0.f);
    pan[1] = pk8(sn8[2], sn8[3], 0.f, 0.f);
    pan[2] = 0u;
    pan[3] = 0u;
    vc_rs64(o, pan, gdesc_sw64(sb_ntvt), 1);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  // nothing in flight across the next data wait / V^T reuse
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
// CTA (b, h, c), c = cluster rank; warpgroup wq runs chunk 4c + wq
__global__ void __launch_bounds__(512, 1) okl_vc(VCP p) {
  using Ly = VCL;
  constexpr int NSP = Ly::NSP, N1 = Ly::N1, KPW = Ly::KPW, NQ = Ly::NQ;
  static_assert(NQ * (128 + N1) >= 2047, "chunks must cover a 2047-key history");
  // (g, t): the lane's wgmma fragment row group / column pair
  const int tid = threadIdx.x, lane = tid & 31, wq = tid >> 7, wt = tid & 127, w = wt >> 5, g = lane >> 2, t = lane & 3;
  const int c = (int)blockIdx.x % NSP, bh = (int)blockIdx.x / NSP, b = bh >> 1, h = bh & 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0a = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sb = (s0a + 1023u) & ~1023u;
  const bool LAST = c == NSP - 1;  // also attends (and writes) the 8 new keys
  const int tok0 = (8 * c + NSP - 1) / NSP, ntok = (8 * (c + 1) + NSP - 1) / NSP - tok0;  // tokens this CTA finishes
  // ---- entry: seq first (critical chain seq -> page table -> K/V)
  const int seq = p.seq[b];
  // block barriers bfull + 8 (4s + q4), 512 arrivals as copies land; inbox barriers binb (pair {0, 1}), binb + 8
  const uint32_t bfull = sb + Ly::BAR, binb = sb + Ly::BAR + 64;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 512;\n" ::"r"(bfull + 8 * s) : "memory");
    // per pair: remote partial rows, 128 B O / l + 8 B (m, l) each
    const uint32_t tx = (uint32_t)(ntok * 8 * (NQ - 4) / 2 * 136);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(binb + 8 * i) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(binb + 8 * i), "r"(tx) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // independent loads: query row tid >> 3 (token * 8 + q head), dims 8 d8 .. + 7
  const int qrow = tid >> 3, d8 = tid & 7, qtok = qrow >> 3;
  const uint4 qa = *(const uint4*)(p.qkv + ((size_t)b * 8 + qtok) * 2304 + (8 * h + (qrow & 7)) * 64 + 8 * d8);
  const bool NTP = LAST && tid < 64;  // new rows: token tid >> 3
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  long long locv = 0;
  if (NTP) {
    const __nv_bfloat16* krow = p.qkv + ((size_t)b * 8 + qrow) * 2304;
    kraw = *(const uint4*)(krow + (16 + h) * 64 + 8 * d8);
    vraw = *(const uint4*)(krow + (18 + h) * 64 + 8 * d8);
    locv = p.loc[b * 8 + qrow];
  }
  const bool fin = tid < ntok * 64;  // 8 threads per finished row, warp-uniform
  const int fr = tid >> 3, fu = tid & 7, ftok = tok0 + (fr >> 3), fqh = fr & 7;
  if (tid < ntok * 64) {  // gate rows of the owned tokens -> smem
    const __nv_bfloat16* gs =
        p.qkv + ((size_t)b * 8 + tok0 + (tid >> 6)) * 2304 + 20 * 64 + 8 * h * 64 + 8 * (tid & 63);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sb + Ly::GATE + tid * 16), "l"(gs) : "memory");
  }
  const float ivt = tid < 256 ? __ldg(p.invf + (tid & 31)) : 0.f;
  // ---- page-table entries of block (step s, warpgroup q4): key tid >> 2
  const int W = p.W, lo0 = max(0, seq - W + 1), H = seq - lo0;
  const int* ptb = p.pt + (size_t)b * p.maxp;
  int rl[2][4];
#pragma unroll
  for (int s = 0; s < 2; s++)
#pragma unroll
    for (int q4 = 0; q4 < 4; q4++) {
      const int q2 = 4 * c + q4, cs2 = lo0 + H * q2 / NQ, n2 = lo0 + H * (q2 + 1) / NQ - cs2;
      const int kk = 128 * s + (tid >> 2);
      rl[s][q4] = kk < n2 ? __ldg(ptb + cs2 + kk) : -1;
    }
  // ---- RoPE table (position seq + (tid >> 5), frequency tid & 31), zeroed new-key tiles
  if (tid < 256) {
    float sn = 0.f, cs2 = 1.f;
    if (p.theta > 0.f) rope_cs2(ivt, seq + (tid >> 5), sn, cs2);
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(sb + Ly::ROPE + tid * 8), "f"(cs2), "f"(sn) : "memory");
  }
  // NTK | NTV | NTVT
  if (tid < 416)
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(sb + Ly::NTK + tid * 16), "r"(0u) : "memory");
  __syncthreads();  // barrier init, RoPE table, zero tiles
  // entry rendezvous (inbox barriers initialized)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  // ---- K/V copies, every thread a share of every block: step 0 here, step 1 inside step 0; block (s, q4) completes
  // barrier 4s + q4
  auto issue = [&](const int s, const int q_begin, const int q_end) {
#pragma unroll
    for (int q4 = 0; q4 < 4; q4++) {
      if (q4 < q_begin || q4 >= q_end) continue;
      const int rv = rl[s][q4], rw = (rv >= 0 && (long long)rv < p.nrows) ? rv : -1;
      const uint32_t kt = sb + Ly::K + (uint32_t)(q4 * KPW + 128 * s) * 64u;
      const int kr = tid >> 2, ch = tid & 3;
      const uint32_t dd = kt + vc_sw64(kr, ch);
      const size_t off = (size_t)max(rw, 0) * 128 + h * 64 + ch * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dd), "l"(p.kc + off), "r"(rw >= 0 ? 16 : 0)
                   : "memory");
      asm volatile(
          "cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((dd + Ly::V) ^ (uint32_t)((tid >> 5 & 1) << 6)),
          "l"(p.vc + off), "r"(rw >= 0 ? 16 : 0)
          : "memory");
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bfull + 8 * (4 * s + q4)) : "memory");
    }
  };
  // ---- query prep (8 threads per row): RMSNorm, RoPE at seq + token, E4M3 into the Q tile
  {
    float x[8], ss = 0.f;
    const uint32_t qw[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      x[2 * j] = vc_lo(qw[j]);
      x[2 * j + 1] = vc_hi(qw[j]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss / 64 + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] *= rn;
    if (p.theta > 0.f) {
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        float4 r4;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(r4.x), "=f"(r4.y), "=f"(r4.z), "=f"(r4.w)
                     : "r"(sb + Ly::ROPE + (qtok * 32 + 4 * d8 + i) * 8));
        float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * r4.x - o * r4.y;
        x[2 * i + 1] = e * r4.y + o * r4.x;
        e = x[2 * i + 2];
        o = x[2 * i + 3];
        x[2 * i + 2] = e * r4.z - o * r4.w;
        x[2 * i + 3] = e * r4.w + o * r4.z;
      }
    }
    const uint32_t q0 = f8x4(x[0], x[1], x[2], x[3]), q1 = f8x4(x[4], x[5], x[6], x[7]);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(sb + Ly::QS + vc_sw64(qrow, d8 >> 1) + (d8 & 1) * 8),
                 "r"(q0), "r"(q1)
                 : "memory");
  }
  issue(0, 0, 4);
  // new keys (RMSNorm, RoPE) / values, / kv_scale to E4M3: to the cache and new-key tiles
  if (NTP) {
    float k[8], v[8], s2 = 0.f;
    const uint32_t kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      k[2 * j] = vc_lo(kw[j]);
      k[2 * j + 1] = vc_hi(kw[j]);
      v[2 * j] = vc_lo(vw[j]);
      v[2 * j + 1] = vc_hi(vw[j]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) s2 += k[i] * k[i];
    s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
    const float kr = rsqrtf(s2 / 64 + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) k[i] *= kr;
    if (p.theta > 0.f) {
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        float4 r4;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(r4.x), "=f"(r4.y), "=f"(r4.z), "=f"(r4.w)
                     : "r"(sb + Ly::ROPE + (qrow * 32 + 4 * d8 + i) * 8));
        float e = k[2 * i], o = k[2 * i + 1];
        k[2 * i] = e * r4.x - o * r4.y;
        k[2 * i + 1] = e * r4.y + o * r4.x;
        e = k[2 * i + 2];
        o = k[2 * i + 3];
        k[2 * i + 2] = e * r4.z - o * r4.w;
        k[2 * i + 3] = e * r4.w + o * r4.z;
      }
    }
    const uint32_t k0 = f8x4(k[0] * p.kinv, k[1] * p.kinv, k[2] * p.kinv, k[3] * p.kinv),
                   k1 = f8x4(k[4] * p.kinv, k[5] * p.kinv, k[6] * p.kinv, k[7] * p.kinv);
    const uint32_t v0 = f8x4(v[0] * p.vinv, v[1] * p.vinv, v[2] * p.vinv, v[3] * p.vinv),
                   v1 = f8x4(v[4] * p.vinv, v[5] * p.vinv, v[6] * p.vinv, v[7] * p.vinv);
    const size_t lc = (size_t)locv * 128 + h * 64 + 8 * d8;
    *(uint2*)(p.kcw + lc) = make_uint2(k0, k1);
    *(uint2*)(p.vcw + lc) = make_uint2(v0, v1);
    const uint32_t so = vc_sw64(qrow, d8 >> 1) + (d8 & 1) * 8;
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(sb + Ly::NTK + so), "r"(k0), "r"(k1) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(sb + Ly::NTV + so), "r"(v0), "r"(v1) : "memory");
    asm volatile("bar.sync 7, 64;\n" ::: "memory");  // the 8 new rows are in the NTV tile
    vc_vt(sb + Ly::NTV, sb + Ly::NTVT, vc_la(tid >> 5, lane), vc_sa(tid >> 5, lane));  // rows 0..7: vc_vrow = vc_sw64
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // Q, new-key tiles (generic stores) -> wgmma
  __syncthreads();
  // ---- two steps of 128 keys per warpgroup
  const int q = 4 * c + wq, cs = lo0 + H * q / NQ, n = lo0 + H * (q + 1) / NQ - cs;  // this warpgroup's chunk
  uint32_t la_off, sa_off;
  la_off = vc_la(w, lane);
  sa_off = vc_sa(w, lane);
  const uint64_t dQ = gdesc_sw64(sb + Ly::QS);
  const int lo7 = max(0, seq + 7 - W + 1);
  const bool NTW = LAST && wq == 3;  // the last chunk also attends the new keys
  float o[32], lrow[2] = {0.f, 0.f}, mrow[2] = {-INFINITY, -INFINITY};
  const uint32_t kb0 = sb + Ly::K + (uint32_t)(wq * KPW) * 64u, vt = sb + Ly::VT + wq * 8192u;
  if (wq >= 2) asm volatile("bar.arrive 8, 512;\n" ::: "memory");  // pair {0, 1} takes the first softmax turn
  // peers' inbox barriers initialized
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  vc_mbw(bfull + 8 * wq, 0u);
  // pair {2, 3}'s share of pair {0, 1}'s step-1 blocks, after its own step-0 data (else they block the MIO queue)
  if (tid >= 256) issue(1, 0, 2);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  vc_step<true, false>(
      [&]() {
        if (tid < 256) issue(1, 0, 2);
      },
      [&]() { issue(1, 2, 4); }, o, mrow, lrow, kb0, kb0 + Ly::V, vt, dQ, sb + Ly::NTK, sb + Ly::NTVT, la_off, sa_off,
      0, n, cs, seq, W, lo7, NTW, p.qk, w, t, wq);
  vc_mbw(bfull + 8 * (4 + wq), 0u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  vc_step<false, true>([]() {}, []() {}, o, mrow, lrow, kb0 + 8192u, kb0 + 8192u + Ly::V, vt, dQ, sb + Ly::NTK,
                       sb + Ly::NTVT, la_off, sa_off, 128, n, cs, seq, W, lo7, NTW, p.qk, w, t, wq);
  // ---- push partial rows (O / l fp16, (m, l)) to the token's owner: row 16w + g + 8hh = token 2w + hh, q head g;
  // slot k = q; local by st.shared, remote by st.async
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int tk = 2 * w + hh, own = (tk * NSP) / 8, lt = tk - (8 * own + NSP - 1) / NSP;  // warp-uniform
    const float l = lrow[hh], il = l > 0.f ? __fdividef(1.f, l) : 0.f;
    uint32_t hv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const __half2 h2 = __floats2half2_rn(o[4 * j + 2 * hh] * il, o[4 * j + 2 * hh + 1] * il);
      hv[j] = *(const uint32_t*)&h2;
    }
    const uint32_t slot = (uint32_t)((lt * 8 + g) * NQ + q);
    const uint32_t ra = sb + Ly::INB + slot * 128u + t * 32u, rm = sb + Ly::ML + slot * 8u;
    if (own == c) {
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(ra), "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3])
                   : "memory");
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(ra + 16u), "r"(hv[4]), "r"(hv[5]), "r"(hv[6]),
                   "r"(hv[7])
                   : "memory");
      if (t == 0) asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(rm), "f"(mrow[hh]), "f"(l) : "memory");
    } else {
      uint32_t xa, xm, xb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xa) : "r"(ra), "r"(own));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xb) : "r"(binb + 8u * (wq >> 1)), "r"(own));
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(xa),
          "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3]), "r"(xb)
          : "memory");
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(xa + 16u),
          "r"(hv[4]), "r"(hv[5]), "r"(hv[6]), "r"(hv[7]), "r"(xb)
          : "memory");
      if (t == 0) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xm) : "r"(rm), "r"(own));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(xm),
                     "r"(__float_as_uint(mrow[hh])), "r"(__float_as_uint(l)), "r"(xb)
                     : "memory");
      }
    }
  }
  // this thread's gate copy
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  // ---- fold the NQ partials of row fr: pair {0, 1}'s while pair {2, 3} still computes, then pair {2, 3}'s
  const uint32_t fs = (uint32_t)fr * NQ;
  float Mf = -INFINITY, Lf = 0.f, af[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto fold = [&](const int pb) {  // partials k of pair pb ((k & 3) >> 1 == pb)
    float m2[NQ / 2], l2[NQ / 2], Mp = -INFINITY;
#pragma unroll
    for (int i = 0; i < NQ / 2; i++) {
      const int k = 4 * (i >> 1) + 2 * pb + (i & 1);
      asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                   : "=f"(m2[i]), "=f"(l2[i])
                   : "r"(sb + Ly::ML + (fs + k) * 8u)
                   : "memory");
      Mp = fmaxf(Mp, m2[i]);
    }
    const float Mn = fmaxf(Mf, Mp), so = Mf == -INFINITY ? 0.f : ex2(Mf - Mn);
    Lf *= so;
#pragma unroll
    for (int i = 0; i < 8; i++) af[i] *= so;
#pragma unroll
    for (int i = 0; i < NQ / 2; i++) {  // rows are O / l, so the weights carry l
      const int k = 4 * (i >> 1) + 2 * pb + (i & 1);
      uint4 u;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                   : "r"(sb + Ly::INB + (fs + k) * 128u + fu * 16u)
                   : "memory");
      const float wk = m2[i] == -INFINITY ? 0.f : ex2(m2[i] - Mn) * l2[i];
      Lf += wk;
      const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        const float2 x = __half22float2(*(const __half2*)&uw[jj]);
        af[2 * jj] = fmaf(wk, x.x, af[2 * jj]);
        af[2 * jj + 1] = fmaf(wk, x.y, af[2 * jj + 1]);
      }
    }
    Mf = Mn;
  };
  auto inbox_wait = [&](const uint32_t bar) {
    uint32_t done = 0;
    while (!done)
      asm volatile(
          "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, "
          "1, 0, P_;\n}\n"
          : "=r"(done)
          : "r"(bar), "r"(0)
          : "memory");
  };
  const int d0 = 32 * (fu & 1) + 2 * (fu >> 1);
  float sg[8];  // sigmoid(gate), while pair {0, 1} waits for pair {2, 3}
  if (wq < 2) {
    asm volatile("bar.sync 10, 256;\n" ::: "memory");  // pair {0, 1}'s local partials, gate rows
    if (fin) {
      const uint32_t ga = sb + Ly::GATE + (uint32_t)(fr >> 3) * 1024u + (uint32_t)(fqh * 64 + d0) * 2u;
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        uint32_t gv;
        asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(gv) : "r"(ga + 16u * jj) : "memory");
        sg[2 * jj] = __fdividef(1.f, 1.f + __expf(-vc_lo(gv)));
        sg[2 * jj + 1] = __fdividef(1.f, 1.f + __expf(-vc_hi(gv)));
      }
    }
    inbox_wait(binb);
    if (fin) fold(0);
  }
  __syncthreads();  // pair {2, 3}'s local partials
  inbox_wait(binb + 8);
  if (fin) {
    fold(1);
    const float inv = __fdividef(p.vscale, Lf);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      af[i] *= inv;
      ss += af[i] * af[i];
    }
#pragma unroll
    for (int x = 1; x < 8; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
    const float rn = rsqrtf(ss / 64 + 1e-5f);
    __nv_bfloat16* dst = p.ob + ((size_t)b * 8 + ftok) * 1024 + (8 * h + fqh) * 64 + d0;
#pragma unroll
    for (int jj = 0; jj < 4; jj++)
      *(__nv_bfloat162*)(dst + 8 * jj) =
          __floats2bfloat162_rn(af[2 * jj] * rn * sg[2 * jj], af[2 * jj + 1] * rn * sg[2 * jj + 1]);
  }
}
// okl_vcw (batch 16): clusters of 8 one-warpgroup CTAs, CTA (b, h, r) runs end-aligned chunk r (256 slots) in two
//   steps like okl_vc's; rank 7 adds the 8 new keys. ~2 CTAs / SM, up to 3 (bounds (128, 3)): all 32 clusters
//   co-resident.
// Copies: one mbarrier per step's K rows and one per its V rows; step 0's V after the query work, step 1's inside step
//   0. Step 0's PV stays in flight until step 1's wait_group 1, before V^T is overwritten.
// Query / new tokens: rank r prepares token r's query rows and new K / V row and st.asyncs them to every rank's Q tile
//   (rank 7's new-key tiles), complete_tx on a per-CTA query mbarrier.
// Merge: token jt belongs to rank jt; push as in okl_vc, fold in rank order. Inbox and (m, l) alias the step-0 K / V
//   rows: a cluster barrier (arrive after step 0's QK and V^T, wait before the push) orders them.
struct VWL {
  static constexpr int NR = 8;
  static constexpr uint32_t K = 0;         // K rows of step s: K + 8192 s (128 keys x 64 B, SW64)
  static constexpr uint32_t V = 16384;     // V rows, same indexing
  static constexpr uint32_t VT = 32768;    // V^T (8 KB, reused by both steps)
  static constexpr uint32_t QS = 40960;    // Q: 64 rows x 64 B, SW64
  static constexpr uint32_t NTK = 45056;   // new keys: 8 rows x 64 B (rank 7)
  static constexpr uint32_t NTV = 45568;   // new values: 32 rows x 64 B (rows 8..31 zero)
  static constexpr uint32_t NTVT = 47616;  // new-key V^T (4 KB)
  // K barriers bfull + 8 s, inbox barrier (+ 16), query barrier (+ 24), V barriers (+ 32 + 8 s)
  static constexpr uint32_t BAR = 51712;
  static constexpr uint32_t INB = K;  // inbox [q head][rank k] 128 B (fp16 O / l): step 0's K rows (8 KB)
  static constexpr uint32_t ML = V;   // (m, l) [q head][rank k]: step 0's V rows
  static constexpr int SMEM = (int)BAR + 64 + 1024;
};
// okl_vcw step (as vc_step). FIRST ends with the cluster arrive that frees the step-0 rows for the inbox; bv: the
// step's V barrier; mid runs after the QK issue (step 1: after V^T), before the QK wait.
template <bool FIRST, class F>
__device__ __forceinline__ void vw_step(F&& mid, float* o, float* mrow, float* lrow, uint32_t kb, uint32_t vb,
                                        uint32_t bv, uint32_t vt, uint64_t dQ, uint32_t sb_ntk, uint32_t sb_ntvt,
                                        uint32_t la_off, uint32_t sa_off, int s0k, int cs, int seq, int W, int lo7,
                                        bool NTW, float qk, int w, int t) {
  constexpr int NK = 128;
  float sv[NK / 2], sn8[4];  // S (m64n128 accumulator layout); S of the 8 new keys
  const uint64_t dK = gdesc_sw64(kb);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  vc_ss128<0>(sv, dQ, dK);
  vc_ss128<1>(sv, dQ + 2, dK + 2);
  if (!FIRST && NTW) {
    const uint64_t dN = gdesc_sw64(sb_ntk);
    ss8<0>(sn8, dQ, dN);
    ss8<1>(sn8, dQ + 2, dN + 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  if constexpr (!FIRST) {
    vc_mbw(bv, 0u);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");  // step 0's PV (reads the V^T tile) done
    vc_vt(vb, vt, la_off, sa_off);
    vc_vt(vb + 4096u, vt + 4096u, la_off, sa_off);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T (generic stmatrix) -> wgmma
  }
  mid();  // step 0: the step-1 copies, while the QK wgmma runs
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  if constexpr (!FIRST)
    asm volatile("bar.sync 1, 128;\n" ::
                     : "memory");        // the V^T tile complete
  // CTA-uniform: some slot precedes some row's window start (hm); only the first 8 do (lj8)
  const bool hm = (cs + s0k) < lo7, lj8 = lo7 - (cs + s0k) <= 8;
  // both rows of the thread at once, tree reductions
  float sc[2], rsum[2], bm[2], nmf[2];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int jt = 2 * w + hh, loj = max(0, seq + jt - W + 1);  // rows g + 8 hh: token jt, q head g
    if (hm) {
      if (lj8) {
#pragma unroll
        for (int e = 0; e < 2; e++)
          if (cs + s0k + 2 * t + e < loj) sv[2 * hh + e] = -INFINITY;
      } else {
#pragma unroll
        for (int j = 0; j < NK / 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++)
            if (cs + s0k + 8 * j + 2 * t + e < loj) sv[4 * j + 2 * hh + e] = -INFINITY;
      }
    }
    float a[NK / 8];
#pragma unroll
    for (int j = 0; j < NK / 8; j++) a[j] = fmaxf(sv[4 * j + 2 * hh], sv[4 * j + 2 * hh + 1]);
#pragma unroll
    for (int j = 0; j < NK / 16; j++) a[j] = fmaxf(a[j], a[j + NK / 16]);
#pragma unroll
    for (int j = 0; j < NK / 32; j++) a[j] = fmaxf(a[j], a[j + NK / 32]);
#pragma unroll
    for (int j = 0; j < NK / 64; j++) a[j] = fmaxf(a[j], a[j + NK / 64]);
    a[0] = fmaxf(a[0], a[1]);
    if (!FIRST && NTW) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = 2 * t + e;
        if (!(i <= jt && seq + i >= loj)) sn8[2 * hh + e] = -INFINITY;
      }
      a[0] = fmaxf(a[0], fmaxf(sn8[2 * hh], sn8[2 * hh + 1]));
    }
    bm[hh] = a[0];
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 1));
#pragma unroll
  for (int hh = 0; hh < 2; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 2));
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const float mn = fmaxf(mrow[hh], bm[hh] == -INFINITY ? -INFINITY : bm[hh] * qk);
    nmf[hh] = mn == -INFINITY ? 0.f : mn;
    sc[hh] = ex2(mrow[hh] - nmf[hh]);
    mrow[hh] = mn;
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
#pragma unroll
    for (int j = 0; j < NK / 8; j++)
#pragma unroll
      for (int e = 0; e < 2; e++) sv[4 * j + 2 * hh + e] = ex2(fmaf(sv[4 * j + 2 * hh + e], qk, -nmf[hh]));
    if (!FIRST && NTW) {
      sn8[2 * hh] = ex2(fmaf(sn8[2 * hh], qk, -nmf[hh]));
      sn8[2 * hh + 1] = ex2(fmaf(sn8[2 * hh + 1], qk, -nmf[hh]));
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    float a[NK / 8];
#pragma unroll
    for (int j = 0; j < NK / 8; j++) a[j] = sv[4 * j + 2 * hh] + sv[4 * j + 2 * hh + 1];
#pragma unroll
    for (int j = 0; j < NK / 16; j++) a[j] += a[j + NK / 16];
#pragma unroll
    for (int j = 0; j < NK / 32; j++) a[j] += a[j + NK / 32];
#pragma unroll
    for (int j = 0; j < NK / 64; j++) a[j] += a[j + NK / 64];
    a[0] += a[1];
    if (!FIRST && NTW) a[0] += sn8[2 * hh] + sn8[2 * hh + 1];
    rsum[hh] = a[0];
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) rsum[hh] += __shfl_xor_sync(0xffffffffu, rsum[hh], 1);
#pragma unroll
  for (int hh = 0; hh < 2; hh++) rsum[hh] += __shfl_xor_sync(0xffffffffu, rsum[hh], 2);
  uint32_t pa[NK / 8];
  vc_packP8(sv, pa);
  vc_packP8(sv + 32, pa + 8);
  if constexpr (FIRST) {  // the V rows (landed during the softmax) -> V^T
    vc_mbw(bv, 0u);
    vc_vt(vb, vt, la_off, sa_off);
    vc_vt(vb + 4096u, vt + 4096u, la_off, sa_off);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T (generic stmatrix) -> wgmma
    asm volatile("bar.sync 1, 128;\n" ::: "memory");                // the V^T tile complete; step 0's K / V rows read
    // step-0 rows free for the inbox; relaxed (a release arrive would wait for the step-1 copies): the rows' reads are
    // complete (V^T consumed before bar.sync, QK waited for)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  }
  if constexpr (!FIRST) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      o[4 * j] *= sc[0];
      o[4 * j + 1] *= sc[0];
      o[4 * j + 2] *= sc[1];
      o[4 * j + 3] *= sc[1];
    }
    lrow[0] *= sc[0];
    lrow[1] *= sc[1];
  }
  lrow[0] += rsum[0];
  lrow[1] += rsum[1];
  const uint64_t dV = gdesc_sw64(vt);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  vc_rs64(o, pa, dV, FIRST ? 0 : 1);
  vc_rs64(o, pa + 4, dV + 2, 1);
  vc_rs64(o, pa + 8, dV + 256, 1);
  vc_rs64(o, pa + 12, dV + 256 + 2, 1);
  if (!FIRST && NTW) {
    const uint32_t pan[4] = {pk8(sn8[0], sn8[1], 0.f, 0.f), pk8(sn8[2], sn8[3], 0.f, 0.f), 0u, 0u};
    vc_rs64(o, pan, gdesc_sw64(sb_ntvt), 1);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  // step 0's PV stays in flight into step 1
  if constexpr (!FIRST) asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
// CTA (b, h, r), r = cluster rank = chunk r
__global__ void __launch_bounds__(128, 3) okl_vcw(VCP p) {
  using Ly = VWL;
  constexpr int NR = Ly::NR;
  static_assert(NR * 256 >= 2047, "chunks must cover a 2047-key history");
  // (g, t): the lane's wgmma fragment row group / column pair
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int r = (int)blockIdx.x % NR, bh = (int)blockIdx.x / NR, b = bh >> 1, h = bh & 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0a = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sb = (s0a + 1023u) & ~1023u;
  const bool NTW = r == NR - 1;  // also attends the 8 new keys
  // ---- entry: seq first (critical chain seq -> page table -> K/V)
  const int seq = p.seq[b];
  // K / V barriers bfull / bvf + 8s; the inbox barrier
  const uint32_t bfull = sb + Ly::BAR, binb = sb + Ly::BAR + 16, bvf = sb + Ly::BAR + 32;
  // copy slot: chunk tid & 3 of key rows 32j + (tid >> 2), SW64 swizzled
  const uint32_t kdst = sb + Ly::K + (uint32_t)(tid >> 2) * 64u + ((uint32_t)((tid & 3) ^ ((tid >> 3) & 3)) << 4);
  const uint32_t vdst = (kdst + Ly::V) ^ (uint32_t)((tid >> 5 & 1) << 6);  // vc_vrow: row bit 3 = tid bit 5
  // chunk: positions [seq - 256 (8 - r), seq - 256 (7 - r)); those < lo0 are not loaded and are masked
  const int W = p.W, lo0 = max(0, seq - W + 1), cs = seq - 256 * (NR - r);
  const int* ptb = p.pt + (size_t)b * p.maxp;
  int rl[2][4];
#pragma unroll
  for (int s = 0; s < 2; s++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int ps = cs + 128 * s + 32 * j + (tid >> 2);
      rl[s][j] = ps >= lo0 ? __ldg(ptb + ps) : -1;
    }
  const uint32_t bq = sb + Ly::BAR + 24;  // the query barrier: Q rows from every rank (+ rank 7: the new K / V rows)
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(bfull) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(bfull + 8) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(bvf) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(bvf + 8) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(binb) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bq) : "memory");
    // peers' partial rows of this rank's token: 7 ranks x 8 q heads x (128 B O / l + 8 B (m, l))
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(binb),
                 "r"((uint32_t)((NR - 1) * 8 * 136))
                 : "memory");
    // the Q tile (64 rows x 64 B) and, at rank 7, the 8 new K and V rows (64 B each)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bq), "r"(NTW ? 4096u + 1024u : 4096u)
                 : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // token r's rows: q head qh = tid >> 4, dims 4 f4 .. + 3; warp 0: new K (lanes 0..15) / V row; the gate
  const int qh = tid >> 4, f4 = tid & 15;
  const __nv_bfloat16* tokrow = p.qkv + ((size_t)b * 8 + r) * 2304;
  const uint2 qa = *(const uint2*)(tokrow + (8 * h + qh) * 64 + 4 * f4);
  uint2 nraw = make_uint2(0u, 0u);
  long long locv = 0;
  if (w == 0) {
    nraw = *(const uint2*)(tokrow + ((lane < 16 ? 16 : 18) + h) * 64 + 4 * f4);
    locv = p.loc[b * 8 + r];
  }
  const int fqh = qh, fu = f4, d0 = 16 * (fu & 3) + 2 * (fu >> 2);
  const uint32_t* gsrc = (const uint32_t*)(tokrow + 20 * 64 + (8 * h + fqh) * 64 + d0);
  const uint32_t gv0 = __ldg(gsrc), gv1 = __ldg(gsrc + 4);
  const float2 ivf = __ldg((const float2*)p.invf + f4);  // frequencies 2 f4, 2 f4 + 1
  __syncthreads();                                       // barriers initialized
  // entry rendezvous: peers' query barriers initialized
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  // ---- K/V copies: a step's K (kv 0) or V rows (kv 1), one mbarrier each (the V arrive also tracks earlier copies)
  auto copy = [&](const int s, const int kv) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int rv = rl[s][j], rw = (rv >= 0 && (long long)rv < p.nrows) ? rv : -1;
      const size_t off = (size_t)max(rw, 0) * 128 + h * 64 + (tid & 3) * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((kv ? vdst : kdst) + 8192u * s + 2048u * j),
                   "l"((kv ? p.vc : p.kc) + off), "r"(rw >= 0 ? 16u : 0u)
                   : "memory");
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"((kv ? bvf : bfull) + 8 * s) : "memory");
  };
  copy(0, 0);
  // ---- token r's query rows (16 threads per row): RMSNorm, RoPE at seq + r, E4M3
  float rc[2] = {1.f, 1.f}, rs[2] = {0.f, 0.f};
  if (p.theta > 0.f) {
    rope_cs2(ivf.x, seq + r, rs[0], rc[0]);
    rope_cs2(ivf.y, seq + r, rs[1], rc[1]);
  }
  uint32_t qv, nv = 0u;
  {
    float x[4] = {vc_lo(qa.x), vc_hi(qa.x), vc_lo(qa.y), vc_hi(qa.y)};
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    const float rn = rsqrtf(ss / 64 + 1e-5f);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const float e = x[2 * j] * rn, o = x[2 * j + 1] * rn;
      x[2 * j] = e * rc[j] - o * rs[j];
      x[2 * j + 1] = e * rs[j] + o * rc[j];
    }
    qv = f8x4(x[0], x[1], x[2], x[3]);
  }
  // token r's new K (RMSNorm, RoPE) / V row, / kv_scale to E4M3: to the cache
  if (w == 0) {
    const bool isk = lane < 16;
    float x[4] = {vc_lo(nraw.x), vc_hi(nraw.x), vc_lo(nraw.y), vc_hi(nraw.y)};
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if (isk) {
      const float rn = rsqrtf(ss / 64 + 1e-5f);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const float e = x[2 * j] * rn, o = x[2 * j + 1] * rn;
        x[2 * j] = e * rc[j] - o * rs[j];
        x[2 * j + 1] = e * rs[j] + o * rc[j];
      }
    }
    const float sc = isk ? p.kinv : p.vinv;
    nv = f8x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    *(uint32_t*)((isk ? p.kcw : p.vcw) + (size_t)locv * 128 + h * 64 + 4 * f4) = nv;
  }
  if (NTW && tid < 96)  // new-value rows 8..31: zero (the transpose reads 32 rows)
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(sb + Ly::NTV + 512u + tid * 16), "r"(0u) : "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank's query barrier initialized
  {
    const uint32_t qo = sb + Ly::QS + vc_sw64(8 * r + qh, f4 >> 2) + (f4 & 3) * 4u;
#pragma unroll
    for (int k = 0; k < NR; k++) {
      uint32_t xa, xb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xa) : "r"(qo), "r"(k));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xb) : "r"(bq), "r"(k));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(xa), "r"(qv),
                   "r"(xb)
                   : "memory");
    }
    if (w == 0) {  // the new K / V row to rank 7's new-key tiles (row r)
      const uint32_t no = sb + (lane < 16 ? Ly::NTK : Ly::NTV) + vc_sw64(r, f4 >> 2) + (f4 & 3) * 4u;
      uint32_t xa, xb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xa) : "r"(no), "r"(NR - 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xb) : "r"(bq), "r"(NR - 1));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(xa), "r"(nv),
                   "r"(xb)
                   : "memory");
    }
  }
  copy(0, 1);
  {  // the Q tile (and rank 7's new rows) landed
    uint32_t done = 0;
    while (!done)
      asm volatile(
          "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, "
          "1, 0, P_;\n}\n"
          : "=r"(done)
          : "r"(bq), "r"(0)
          : "memory");
  }
  // rank 7: the new-key V^T tile
  if (NTW) {
    asm volatile("bar.sync 2, 128;\n" ::: "memory");                                // the zero rows 8..31
    if (w < 2) vc_vt(sb + Ly::NTV, sb + Ly::NTVT, vc_la(w, lane), vc_sa(w, lane));  // rows 0..7: vc_vrow = vc_sw64
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");                  // V^T (generic stmatrix) -> wgmma
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
  }
  // ---- two steps of 128 key slots
  uint32_t la_off, sa_off;
  la_off = vc_la(w, lane);
  sa_off = vc_sa(w, lane);
  const uint64_t dQ = gdesc_sw64(sb + Ly::QS);
  const int lo7 = max(0, seq + 7 - W + 1);
  float o[32], lrow[2] = {0.f, 0.f}, mrow[2] = {-INFINITY, -INFINITY};
  const uint32_t vt = sb + Ly::VT;
  vc_mbw(bfull, 0u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  vw_step<true>(
      [&]() {
        copy(1, 0);
        copy(1, 1);
      },
      o, mrow, lrow, sb + Ly::K, sb + Ly::V, bvf, vt, dQ, sb + Ly::NTK, sb + Ly::NTVT, la_off, sa_off, 0, cs, seq, W,
      lo7, NTW, p.qk, w, t);
  vc_mbw(bfull + 8, 0u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  vw_step<false>([]() {}, o, mrow, lrow, sb + Ly::K + 8192u, sb + Ly::V + 8192u, bvf + 8, vt, dQ, sb + Ly::NTK,
                 sb + Ly::NTVT, la_off, sa_off, 128, cs, seq, W, lo7, NTW, p.qk, w, t);
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::
                   : "memory");  // every rank's step-0 rows free (the inbox)
// ---- push partial rows as in okl_vc: owner rank = token 2w + hh; slot g * NR + r
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int own = 2 * w + hh;  // warp-uniform
    const float l = lrow[hh], il = l > 0.f ? __fdividef(1.f, l) : 0.f;
    uint32_t hv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const __half2 h2 = __floats2half2_rn(o[4 * j + 2 * hh] * il, o[4 * j + 2 * hh + 1] * il);
      hv[j] = *(const uint32_t*)&h2;
    }
    const uint32_t slot = (uint32_t)(g * NR + r);
    const uint32_t ra = sb + Ly::INB + slot * 128u + t * 32u, rm = sb + Ly::ML + slot * 8u;
    if (own == r) {
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(ra), "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3])
                   : "memory");
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(ra + 16u), "r"(hv[4]), "r"(hv[5]), "r"(hv[6]),
                   "r"(hv[7])
                   : "memory");
      if (t == 0) asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(rm), "f"(mrow[hh]), "f"(l) : "memory");
    } else {
      uint32_t xa, xm, xb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xa) : "r"(ra), "r"(own));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xb) : "r"(binb), "r"(own));
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(xa),
          "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3]), "r"(xb)
          : "memory");
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(xa + 16u),
          "r"(hv[4]), "r"(hv[5]), "r"(hv[6]), "r"(hv[7]), "r"(xb)
          : "memory");
      if (t == 0) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xm) : "r"(rm), "r"(own));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(xm),
                     "r"(__float_as_uint(mrow[hh])), "r"(__float_as_uint(l)), "r"(xb)
                     : "memory");
      }
    }
  }
  // ---- fold token r's 8 partials per q head in rank order (16 threads per row); gate sigmoid while peers' rows arrive
  float sg[4];
  sg[0] = __fdividef(1.f, 1.f + __expf(-vc_lo(gv0)));
  sg[1] = __fdividef(1.f, 1.f + __expf(-vc_hi(gv0)));
  sg[2] = __fdividef(1.f, 1.f + __expf(-vc_lo(gv1)));
  sg[3] = __fdividef(1.f, 1.f + __expf(-vc_hi(gv1)));
  __syncthreads();  // the local partial
  {
    uint32_t done = 0;
    while (!done)
      asm volatile(
          "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, "
          "1, 0, P_;\n}\n"
          : "=r"(done)
          : "r"(binb), "r"(0)
          : "memory");
  }
  const uint32_t fs = (uint32_t)fqh * NR;
  float m2[NR], l2[NR], M = -INFINITY;
#pragma unroll
  for (int k = 0; k < NR; k++) {
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(m2[k]), "=f"(l2[k])
                 : "r"(sb + Ly::ML + (fs + k) * 8u)
                 : "memory");
    M = fmaxf(M, m2[k]);
  }
  float Lf = 0.f, af[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < NR; k++) {  // rows are O / l, so the weights carry l
    uint2 u;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(u.x), "=r"(u.y)
                 : "r"(sb + Ly::INB + (fs + k) * 128u + fu * 8u)
                 : "memory");
    const float wk = m2[k] == -INFINITY ? 0.f : ex2(m2[k] - M) * l2[k];
    Lf += wk;
    const float2 x0 = __half22float2(*(const __half2*)&u.x), x1 = __half22float2(*(const __half2*)&u.y);
    af[0] = fmaf(wk, x0.x, af[0]);
    af[1] = fmaf(wk, x0.y, af[1]);
    af[2] = fmaf(wk, x1.x, af[2]);
    af[3] = fmaf(wk, x1.y, af[3]);
  }
  const float inv = __fdividef(p.vscale, Lf);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    af[i] *= inv;
    ss += af[i] * af[i];
  }
#pragma unroll
  for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
  const float rn = rsqrtf(ss / 64 + 1e-5f);
  __nv_bfloat16* dst = p.ob + ((size_t)b * 8 + r) * 1024 + (8 * h + fqh) * 64 + d0;
  *(__nv_bfloat162*)(dst) = __floats2bfloat162_rn(af[0] * rn * sg[0], af[1] * rn * sg[1]);
  *(__nv_bfloat162*)(dst + 8) = __floats2bfloat162_rn(af[2] * rn * sg[2], af[3] * rn * sg[3]);
}

int64_t prep_vc(int64_t nsp) {  // kernel attributes: nsp 8 okl_vcw, 2 okl_vc
  TORCH_CHECK(nsp == 8 || nsp == 2, "vc: split count ", nsp);
  if (nsp == 8) {
    TORCH_CHECK(cudaFuncSetAttribute(okl_vcw, cudaFuncAttributeMaxDynamicSharedMemorySize, VWL::SMEM) == cudaSuccess,
                "vc: smem attribute");
    TORCH_CHECK(cudaFuncSetAttribute(okl_vcw, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess,
                "vc: carveout attribute");
  } else {
    TORCH_CHECK(cudaFuncSetAttribute(okl_vc, cudaFuncAttributeMaxDynamicSharedMemorySize, VCL::SMEM) == cudaSuccess,
                "vc: smem attribute");
  }
  return 1;
}
template <class KF>
void vc_launch(KF kern, const VCP& p, int ctas, int threads, int smem, int cluster, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cluster;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
  TORCH_CHECK(e == cudaSuccess, "vc launch: ", cudaGetErrorString(e));
}
void run_vc(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
            torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, double theta, double kvs, double qk, int64_t W
) {
  const int B = (int)seq.size(0);
  TORCH_CHECK(qkv.numel() == (int64_t)B * 8 * 2304 && loc.numel() == (int64_t)B * 8,
              "vc: q_len 8 (L == 8), 16/2 heads, head dim 64 only");
  TORCH_CHECK(W > 0 && W <= 2048, "vc: window <= 2048 only");
  TORCH_CHECK(B >= 2 && B <= 32, "vc: batch 2 to 32 only");
  VCP p = {};
  p.kc = (const uint8_t*)kc.data_ptr();
  p.vc = (const uint8_t*)vc.data_ptr();
  p.kcw = (uint8_t*)kc.data_ptr();
  p.vcw = (uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = (const long long*)loc.data_ptr<int64_t>();
  p.invf = invf.data_ptr<float>();
  p.ob = (__nv_bfloat16*)ob.data_ptr();
  p.maxp = (int)pt.size(1);
  p.W = (int)W;
  p.nrows = kc.numel() / 128;
  p.theta = (float)theta;
  p.kinv = (float)(1.0 / kvs);
  p.vinv = (float)(1.0 / kvs);
  p.vscale = (float)kvs;
  p.qk = (float)qk;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (B <= 16)  // okl_vcw (8-CTA clusters) to batch 16, okl_vc (2 x 512 threads) above
    vc_launch(okl_vcw, p, B * 2 * VWL::NR, 128, VWL::SMEM, VWL::NR, st);
  else
    vc_launch(okl_vc, p, B * 2 * VCL::NSP, 512, VCL::SMEM, VCL::NSP, st);
}
"""

# batch 2 .. 32 (scored: 16 / 32), q_len 8, 16 / 2 heads of 64, page size 1, window 1..2048
vc_SHAPES = ["verify 16|sliding", "verify 32|sliding"]
vc_DETERMINISTIC = True  # fixed fold order at the head owners
vc_NAME = "attn_verify_sliding_batched_w12b"  # the extension
# cluster size per batch: okl_vcw (8 ranks of 128 threads) at 16, okl_vc (2 x 512 threads) at 32
vc_BANDS = (2, 32)  # the verify batches prepare admits: okl_vcw to 16, okl_vc above (dispatch.BAND_TABLE routes them)
# the C++ declarations without the closing ");" of run_vc (the stamp build appends its stamps argument)
vc_DECL = (
    "int64_t prep_vc(int64_t nsp); void run_vc(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, "
    "torch::Tensor vc, "
    "torch::Tensor pt, torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, double theta, double kvs, double qk, "
    "int64_t W"
)


def vc__load(name, defines=(), decl_extra=""):
    return load_inline(
        name,
        cpp_sources=vc_DECL + decl_extra + ");",
        cuda_sources=vc_CUDA,
        functions=["prep_vc", "run_vc"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def vc_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        raise ValueError("vc: this file carries no PDL form")
    return vc__load(vc_NAME)


def vc_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), the launch attribute of the batch's instance,
    the RoPE table."""
    if (
        not vc_BANDS[0] <= limits.batch <= vc_BANDS[1]
        or (limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size)
        != (8, 16, 2, 64, 1)
        or not 0 < limits.window <= 2048
    ):
        raise ValueError(f"vc: {limits} is outside verify 2 .. 32 sliding")
    ext = vc_build(pdl=pdl) if ext is None else ext
    nsp = 8 if limits.batch <= 16 else 2
    ext.prep_vc(nsp)
    return {"ext": ext, "nsp": nsp, "invf": rope_invf(limits.rope_theta, limits.device)}


def vc_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [B, 8, 1024]."""
    cfg = x["config"]
    ks = float(cfg["kv_scale"])  # the qk argument: the base-2 logit scale with the K scale folded in
    args = (
        x["qkv"],
        x["cache_loc"],
        x["k_cache"],
        x["v_cache"],
        x["page_table"],
        x["seq_lens"],
        state["invf"],
        out,
        float(cfg["rope_theta"]),
        ks,
        float(cfg["sm_scale"]) * ks * LOG2E * float(cfg["qk_scale_factor"]),
        int(cfg["window"]),
    )
    state["ext"].run_vc(*args)
    return out


def vc_kernel_fn(data, state):
    B = data["config"]["batch"]
    return vc_run(state, data, torch.empty((B, 8, 16 * 64), dtype=torch.bfloat16, device=data["qkv"].device))




vc = SimpleNamespace(DETERMINISTIC=vc_DETERMINISTIC, SHAPES=vc_SHAPES, build=vc_build, kernel_fn=vc_kernel_fn,
                     prepare=vc_prepare, run=vc_run)


# ==================================================================================================== module vjeux
# Full-layer attention (vjeux's kernel): gated GQA attention over the FP8 KV cache (16 query / 2 KV heads of 64, page
# size 1, no window), the new tokens' K / V written to the cache, RMSNorm and the sigmoid gate: bf16 out [B, L, 1024].
# Two variants, two extensions built from one source (VJ_V1F):
# - vj3 (decode 16|full, decode 32|full, verify 32|full, verify batches 2-8): the flat kernel, one pass of 2 CTAs per
#   SM over equal shares of all requests' keys (a share may span requests), partials merged with FP32 atomics in a
#   workspace that the last CTA resets; the cooperative finalize at q_len 8 when the whole grid is co-resident.
# - vjr (verify 1|full): the per-request warp-specialized split-KV kernel over ~2 CTAs per SM (slightly fewer: headroom
#   for the finalize tail), its FP32 atomic merge ordered by a per-thread fence.acq_rel; the cooperative finalize from
#   64 splits when the grid fits; actual sequence length validated before the producer uses any K/V address. Its build
#   also instantiates the flat q_len 8 kernel with a fixed-order slot merge (bitwise replays), which no route uses.
# How: warp-specialized producer (TMA row loads, one mbarrier per pipeline stage) and consumer warpgroups (e4m3 wgmma,
# FP32 accumulators). Why fast: every SM streams keys from the first to the last cycle, whatever the length spread.
# prepare sets every instance's attributes and reads the occupancies the launch checks (prep_vj); the workspace (FP32
# accumulators, zero between calls) lives in the state: a state is not reentrant across concurrent streams.

vjeux_CUDA = r"""// vjeux/okc-2026's full-layer attention kernel (Apache License 2.0: see the file header), built
// twice: VJ_V1F 0 = vj3 (the flat kernel at q_len 1 and 8: decode 16|32 full, verify 32|full), VJ_V1F 1 = vjr (q_len 8:
// verify 1|full's per-request kernels and verify 16|full's flat kernel with the fixed-order slot merge). Each build
// instantiates only the kernels its launcher picks (the instance list above prep_l).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

// (out of line: keeps the trap off the polling loop's code)
__device__ __noinline__ void spin_fail() { asm volatile("" ::: "memory"); }
#define SPIN_T0 unsigned _spin_n = 0 /* (an iteration count, not a %globaltimer read per poll) */
#define SPIN_CHECK                           \
  do {                                       \
    if (++_spin_n > (1u << 24)) spin_fail(); \
  } while (0) /* (>= 2^24 global polls: seconds) */
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;  // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F || (VJ_V1F && L == 8);
  static constexpr int NP = WS ? 128 : 0;  // producer threads
  static constexpr int NTX = NT + NP;      // threads per CTA
  static constexpr int MINB = 2;           // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248
                                   : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory) for the
  // per-request grid of one request
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 4;
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                 // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;  // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;   // flat partition: requests per call
constexpr int MAXSEG = 64;  // flat partition: segments per CTA

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;  // optional per-CTA phase timestamps (globaltimer), null in normal runs
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;           // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;             // log2(page size)
  int lrb;            // log2(row bytes of a cache row: Hkv * 64)
  int off32;          // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;  // ceil(2^32 / n_splits) (0: n_splits == 1)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n" ::"r"(dst),
      "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// ---- sm_90 TMA row loads tracked by one mbarrier per pipeline stage ----
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// unbounded wait for a phase (producer / consumer hand-off)
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile(
      "{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
// 16 zero bytes into shared memory through the same cp.async path (no global read)
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void bar_sync_n(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive_n(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
// the cross-role barrier of the warp-specialized kernels: producer and consumer warpgroups reach it from
// different instructions, so it must be the non-.aligned barrier.sync (bar.sync = barrier.sync.aligned is undefined
// there)
__device__ __forceinline__ void xrole_sync() { asm volatile("barrier.sync 5, %0;\n" ::"r"(blockDim.x) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS)
    asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else
    __syncthreads();
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// two e4m3 (HIGH 16 bits of x) -> f16x2: ptxas folds the half select into F2FP's operand (.H1), no SHF
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
// two e4m3 (low 16 bits of x) -> f16x2 (low byte -> low half)
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 2^lo, 2^hi as a packed f16 pair: the inputs rounded to f16 (|x| <= 8 here: error <= 2^-8), one MUFU op
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) { return pack_h2(ex2(lo), ex2(hi)); }
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140);
  b0[0] = cvt2(x);
  b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362);
  b0[2] = cvt2(x);
  b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140);
  b0[4] = cvt2(x);
  b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362);
  b0[6] = cvt2(x);
  b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140);
  b1[0] = cvt2(x);
  b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362);
  b1[2] = cvt2(x);
  b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140);
  b1[4] = cvt2(x);
  b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362);
  b1[6] = cvt2(x);
  b1[7] = cvt2h(x);
}

#if VJ_V1F
// the merge / barrier fences as fence.acq_rel.gpu (MEMBAR.ALL.GPU) instead of __threadfence's
// fence.sc.gpu (MEMBAR.SC.GPU + ERRBAR + CCTL.IVALL): the message-passing pattern needs release / acquire only
__device__ __forceinline__ void rel_fence() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
#endif
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
#if VJ_V1F
// ---- predicated global accesses (one instruction each, never a branch: a pass with the predicate off executes, and
// so fetches, the same code) ----
// per-row readiness counters: ws_cnt[16384 + (parity * 128 + row) * 32] (one request pair)
constexpr int ROWCNT_BASE = 16384;
__device__ __forceinline__ float4 ld_cg4p(const float* a, bool on) {
  float4 v;
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n mov.b32 %0, 0;\n mov.b32 %1, 0;\n mov.b32 %2, 0;\n mov.b32 %3, 0;\n"
      " @q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(a), "r"((int)on)
      : "memory");
  return v;
}
__device__ __forceinline__ float ld_cg1p(const float* a, bool on) {
  float v;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n mov.b32 %0, 0;\n @q ld.global.cg.f32 %0, [%1];\n}\n"
               : "=f"(v)
               : "l"(a), "r"((int)on)
               : "memory");
  return v;
}
__device__ __forceinline__ uint4 ld_g4p(const void* a, bool on) {
  uint4 v;
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n mov.b32 %0, 0;\n mov.b32 %1, 0;\n mov.b32 %2, 0;\n mov.b32 %3, 0;\n"
      " @q ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(a), "r"((int)on)
      : "memory");
  return v;
}
__device__ __forceinline__ void st_z8p(float* a, bool on) {  // 8 zero floats (32 bytes)
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n @q st.global.v4.f32 [%0], {0f00000000, 0f00000000, 0f00000000, "
      "0f00000000};\n"
      " @q st.global.v4.f32 [%0+16], {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n}\n" ::"l"(a),
      "r"((int)on)
      : "memory");
}
__device__ __forceinline__ void st_z1p(float* a, bool on) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n @q st.global.f32 [%0], 0f00000000;\n}\n" ::"l"(a),
               "r"((int)on)
               : "memory");
}
__device__ __forceinline__ void st_g4p(void* a, uint4 v, bool on) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n @q st.global.v4.b32 [%0], {%1, %2, %3, %4};\n}\n" ::"l"(a),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"((int)on)
               : "memory");
}
__device__ __forceinline__ uint4 ld_cg4u_p(const void* a, bool on) {
  uint4 v;
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n mov.b32 %0, 0;\n mov.b32 %1, 0;\n mov.b32 %2, 0;\n mov.b32 %3, 0;\n"
      " @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(a), "r"((int)on)
      : "memory");
  return v;
}
__device__ __forceinline__ float2 ld_cg2f_p(const float* a, bool on) {
  float2 v;
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n mov.b32 %0, 0;\n mov.b32 %1, 0;\n"
      " @q ld.global.cg.v2.f32 {%0, %1}, [%2];\n}\n"
      : "=f"(v.x), "=f"(v.y)
      : "l"(a), "r"((int)on)
      : "memory");
  return v;
}
#endif

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3)
               : "memory");
}

// ---- per-warp phase profile of the main loops (diagnostic builds only: -DOKC_PROF=1) ----
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP

// ---- sm_90 warpgroup MMA helpers ----
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// K-major, 128-byte swizzled shared-memory matrix descriptor (8-row groups 1024 bytes apart)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x64] (+)= A[64x32] (e4m3, registers) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// the same with scale-d = 0 and write-only accumulators: the previous tile's (masked) scores do not feed this
// wgmma, so ptxas sees no non-wgmma definition of its accumulators inside the pipeline (warning C7515, which
// serializes every wgmma of the function)
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(e[0]),
        "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
// ~8 instructions instead of the ~20 of an integer division, which matters in once-per-launch (cold) code
__device__ __forceinline__ int fdiv_i(int x, int d) {
  // approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
// sigmoid for the output gate: 0.5 + 0.5 tanh(x / 2) with the hardware tanh (3 instructions; abs error ~2^-12,
// below the BF16 output's rounding) or exp + fast reciprocal
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch_dependents() {
  // (no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
// in the once-per-launch address math
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// four f16 (two f16x2 words, low first) -> four e4m3 bytes (low byte first)
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu);
  a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu);
  b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}

__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}

template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];              // TMA mode: one per stage (64 bytes keeps the members after it 16-byte aligned)
  uint64_t pbar[4];              // producer mode: page-index slots landed (TMA)
  int pgc;                       // page-index fills issued in this CTA's earlier segments
  int dbgn;                      // debug builds: progress-mark count
  int vidx;                      // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];  // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];              // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];             // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];               // V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];               // V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;                // consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];                  // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];                 // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8 with FP8 PV and the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];  // raw k (2 heads) then v (2 heads) rows per token
  uint8_t kn[L * ROWB];            // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];    // RoPE inverse frequencies (staged with cp.async)
  float scl[4];       // k_scale, v_scale
  long long cloc[L];  // cache rows of the block's tokens
  int flag;
  int sense;  // the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;  // this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks : the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};

// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version needs ~2x the instructions).
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {  // one copy (the common case): no copy loop, no per-copy branches
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x;
      y[1] += xa.y;
      y[2] += xa.z;
      y[3] += xa.w;
      y[4] += xb.x;
      y[5] += xb.y;
      y[6] += xb.z;
      y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (p.nc == 8) {  // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {      // (the rolled 4-copy loop below takes two dependent L2 round trips)
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x;
        y[1] += xa[c].y;
        y[2] += xa[c].z;
        y[3] += xa[c].w;
        y[4] += xb[c].x;
        y[5] += xb[c].y;
        y[6] += xb[c].z;
        y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
      }
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x;
        y[1] += xa[u].y;
        y[2] += xa[u].z;
        y[3] += xa[u].w;
        y[4] += xb[u].x;
        y[5] += xb[u].y;
        y[6] += xb[u].z;
        y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined: this runs once per launch and is otherwise fetched cold.
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                        const int dry) {
  const int tid = threadIdx.x;
  // loads of a group of passes first (one L2 round trip per group), then math and stores; groups of 2 passes in a
  // rolled loop (this runs once per launch from a cold instruction cache: q_len 8 has 4 passes)
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 +
                                                (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {xa[u].x * inv, xa[u].y * inv, xa[u].z * inv, xa[u].w * inv,
                    xb[u].x * inv, xb[u].y * inv, xb[u].z * inv, xb[u].w * inv};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry)
        *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}

// the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
// common path of every tile
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
          *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
          *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_,
                                        const bool first, const int start_, const int end_, const int seq_,
                                        const int n_keys_, const int copy_, const int chunk_, const int tb_ = 0,
                                        const int seq_real_ = 0, const bool skip_init_ = false) {
  // (returns false only in the per-request kernels, when the speculated length missed: nothing global was written yet
  // and the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE (per-request kernels; the flat kernels decide at run time, p.coop): each launch mode is its own build, so it
  // carries only its own epilogue (once-per-launch code runs from a cold instruction cache). MODE & 1: the cooperative
  // finalize (else plain split-KV); MODE & 2 (ONE): grids whose every split holds at most one tile (the host checks):
  // the tile loop, the in-loop copies and the first-tile tests fold at compile time
  constexpr bool ONE = !FLAT && (MODE & 2) != 0;
  const bool M_COOP = FLAT ? p.coop != 0 : (MODE & 1) != 0;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;  // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;      // rows per producer pass
    constexpr int PK = TILE / PR;   // passes per tile
    if (!skip_init_) {              // (the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {  // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);  // F2: one warpgroup per head takes each tile
        }

        mbar_fence_init();
      }
      xrole_sync();  // both roles, one named barrier: no role-divergent __syncthreads
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // page indices by TMA (q_len 1 flat only: the q_len 8 flat kernel does not gain from it)
      constexpr bool TMAPG_ON = (L == 1);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;  // fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
        if (q == 0) {
          for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
          mbar_fence_init();
        }
        asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);  // window offset of the first page
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
        // the slot's generic reads before the async proxy: bar.sync 2 frees it for a later bulk_load (refill)
        fence_proxy_async();
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);

      // tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);  // in flight while this tile's copies issue
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const int r = r0 + PR * k;
            const int pos = start + x * TILE + r;
            const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
            if (pos < cache_end) {
              if (p.off32) {  // caches below 4 GB: 32-bit offsets (uniform branch)
                const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
                                     (uint32_t)(pair * 128 + ch * 16);
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              } else {
                const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              }
            } else if (pos >= end) {
              cp_async16_zero(kb + so, p.k_cache);
              cp_async16_zero(vb + so, p.v_cache);
            }
          }
        cp_async_mbar_arrive(&S.full[st]);

        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");  // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }

      PROF_DUMP;

      cp_wait<0>();
      if constexpr (FLAT) xrole_sync();  // only flat segments reuse shared storage

      return true;
    }
  }
  if constexpr (ROLE != 1) {
    const int prow = tid >> 1, phalf = tid & 1;
    const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
    const int part = tid & 7;

    // ---- producer helpers ----
    // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
    // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
    const int cchunk = tid & 7, crow0 = tid >> 3;
    constexpr int RPP = NT / 8;  // rows per pass
    auto issue_kv = [&](int x, bool with_new) {
      const int st = x % STAGES;
      const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
      bool generic = false;  // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
      // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
      // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
      if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {  // (in-loop issues only: the
        // prologue's cold copy of the tile-0 issue stays the plain one: it does not pay there)
        const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
        const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          const int r = crow0 + RPP * k;
          const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
          const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
          cp_async16(kst + so, p.k_cache + off, 16);
          cp_async16(vst + so, p.v_cache + off, 16);
        }
        return;
      }
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        const int sw = ((cchunk ^ (r & 7)) << 4);
        uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
        uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
        if (pos < end && pos < seq) {
          if (p.off32) {  // caches below 4 GB: 32-bit offsets (uniform branch)
            const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
                                 (uint32_t)(pair * 128 + cchunk * 16);
            cp_async16(smem_u32(dk), p.k_cache + off, 16);
            cp_async16(smem_u32(dv), p.v_cache + off, 16);
          } else {
            const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
            const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
            cp_async16(smem_u32(dk), p.k_cache + off, 16);
            cp_async16(smem_u32(dv), p.v_cache + off, 16);
          }
        } else if (pos < end) {
          if (with_new) {
            *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
            generic = true;
          }
        } else {  // past the range: masked out of S; V must be finite (P = 0 times V)
          *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
        }
      }
      if (L == 8 && generic) fence_proxy_async();
    };
    auto issue_idx = [&](int y) {
      if (phalf == 0 && prow < TILE && y < ntiles) {
        const int pos = start + y * TILE + prow;
        if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
      }
    };
    // producer mode: wait for stage `st` (tile i) and write the block's own new keys / values into it
    auto ws_patch = [&](int i, int st) {  // the block's own new rows (positions >= seq) into tile i's stage
      const int t0 = start + i * TILE;
      const int lo = max(t0, seq), hi = min(t0 + TILE, end);
      if (lo < hi) {  // same for every consumer thread
        for (int e = tid; e < (hi - lo) * 8; e += NT) {
          const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        if (L == 8) fence_proxy_async();
      }
      return lo < hi;
    };
    auto ws_acquire = [&](int i, int st) {
      mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
      const int t0 = start + i * TILE;
      const int lo = max(t0, seq), hi = min(t0 + TILE, end);
      if (lo < hi) {  // same for every consumer thread
        for (int e = tid; e < (hi - lo) * 8; e += NT) {
          const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        if (L == 8) fence_proxy_async();
      }
      return lo < hi;
    };

    // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
    int tidL = tid, partL = part;        // (re-read after the page-index copies are issued)
    constexpr int QPASS = L * 16 / RPP;  // L*16 rows, RPP rows per pass
    const bool has_new = end > seq;
    constexpr int KPASS = (L * 4 + RPP - 1) / RPP;  // L*4 rows (k, v of 2 heads), RPP rows per pass
    constexpr bool QDIR = L == 8 && !FLAT;
    constexpr bool IDXF = !WS;
    {
      if constexpr (!WS) {
#pragma unroll
        for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
      }
      cp_commit();
      if constexpr (!FLAT) {  // (per-request kernels: speculative length)
        // a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
        // copies (or out of the speculative retry loop to the kernel top)
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
        partL = tidL & 7;
      }

      pdl_wait();  // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
      // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
      tfor<L * 16 * 8, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
        const int rr = e >> 3, ch = e & 7;
        const int j = rr >> 4, hh = rr & 15;
        cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]),
                   p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
      });
      if (has_new) {
        tfor<L * 4 * 8, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
          const int rr = e >> 3, ch = e & 7;
          const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
          const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
          cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
        });
      }
      // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
      if (tidL < 8)
        cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
      else if (tidL == 8)
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      else if (tidL == 9)
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      else if (!FLAT && M_COOP && tidL == 10)  // the coop barrier's flag / epoch, early
        cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
      else if (tidL >= 16 && tidL < 16 + L) {
        const int jj = tidL - 16;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])),
                     "l"(p.cache_loc + b * L + jj));
      }
      cp_commit();
      if (split == 0) {                      // warm L2 with the gate rows for whichever CTA finishes last
        tfor<L * 16, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
          const __nv_bfloat16* gp =
              p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
        });
      }

      // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
      // (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
      // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
      cp_wait<IDXF ? 1 : 0>();
      csync<WS, NT>();
      if constexpr (!FLAT) {
        // this CTA's ranges and page indices came from the speculated length (see the kernel); the real
        // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has
        // been written: drain the copies and let the caller redo the segment with the real length (today's path)
        if (!WS && seq_real_ != seq) {
          cp_wait<0>();
          __syncthreads();
          return false;
        }
      }
      if constexpr (!WS) {
        constexpr int PRE = STAGES - 1;  // two streams: one cp.async group per tile, the loop issues pairs
        bool one = false;
        // a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
        // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
        // pipeline's group count expects
        if (ONE && p.off32 && p.lp == 0) {
          one = true;
          const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
          const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
          const int cend = min(end, seq);
#pragma unroll
          for (int k = 0; k < TILE / RPP; ++k) {
            const int r = crow0 + RPP * k;
            const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);

            // branch-free (per-row branches are costly in cold code):
            // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
            // rows are skipped (written by the patch pass after the new-k/v pass)
            const int pr = start + r;
            const bool cached = pr < cend;
            const bool doit = cached || pr >= end;
            const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;  // (zero-filled index past the cached rows)
            cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
            cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
            // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
          }
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k) cp_commit();
        }
        if (!one) {
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k) {  // (unrolled: no loop branches; rolled: one copy of the issue code)
            if (k < PRE && k < ntiles) issue_kv(k, false);
            issue_idx(k + STAGES - 1);
            if (k < PRE - 1 || k == STAGES - 2) cp_commit();
          }
        }
      }
    }

    if constexpr (IDXF) {  // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
      cp_wait<STAGES - 1>();
      csync<WS, NT>();
    }
    // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
    if (p.rope) {
      tfor<L * 32, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
        const int j = e >> 5, i = e & 31;
        const float ang = (float)(seq + j) * S.ifreq[i];  // fp32 angle, as the reference builds it
        float sv, cv;
        // Cody-Waite reduction mod 2 pi with a 3-part constant (6.25 has 5 significant bits: exact products for
        // |k| < 2^19, angles up to ~3e6), then the hardware sin / cos on [-pi, pi]: ~5e-7 absolute, against
        // ~30 cold instructions (and a Payne-Hanek call above |x| ~ 1e5) for the accurate sincosf
        const float kq = rintf(ang * 0.15915493667125702f);
        float rr = fmaf(-kq, 6.25f, ang);
        rr = fmaf(-kq, 0.03318530693650246f, rr);
        rr = fmaf(-kq, 2.430837753308879e-10f, rr);
        __sincosf(rr, &sv, &cv);
        S.cs[e] = cv;
        S.sn[e] = sv;
      });
    }
    csync<WS, NT>();

    const float kscale = S.scl[0], vscale = S.scl[1];
    const float sl2 = p.scale_log2 * kscale;

    if constexpr (QDIR) {
      // (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
      // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
      constexpr int RP4 = NT / 4;  // rows per pass
      constexpr int QP4 = L * 16 / RP4;
      const int q4 = tidL & 3;
#pragma unroll
      for (int ps = 0; ps < QP4; ++ps) {
        const int rr = ps * RP4 + (tidL >> 2);
        const int j = rr >> 4, hh = rr & 15;
        const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
        const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
        const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
        float x[16];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 fa = __bfloat1622float2(ha[e]);
          const float2 fb = __bfloat1622float2(hb[e]);
          x[2 * e] = fa.x;
          x[2 * e + 1] = fa.y;
          x[8 + 2 * e] = fb.x;
          x[8 + 2 * e + 1] = fb.y;
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 16; ++e) x[e] *= r;
        if (p.rope) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int i = q4 * 8 + e;
            const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        const int hk4 = hh >> 3, gg4 = hh & 7;
        const int r4 = j * 8 + gg4, kb = q4 * 16;
        *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
            make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                       e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
      }
    } else
#pragma unroll
      for (int ps = 0; ps < QPASS; ++ps) {
        const int rr = ps * RPP + (tidL >> 3);
        const int j = rr >> 4, hh = rr & 15;
        const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float x[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h2[e]);
          x[2 * e] = f.x;
          x[2 * e + 1] = f.y;
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
        ss = oct_sum(ss);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
        uint4 qw;
        uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
        // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
        // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
        const float qsc = (L == 8) ? 1.f : sl2;
        const int hk = hh >> 3, gg = hh & 7;
        if constexpr (QDIR) {
          // straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
          // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read
          const int r = j * 8 + gg, kb = partL * 8;
          *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
              make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
          continue;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
        if constexpr (L == 1) {
          const uint32_t t1 = qwp[1];
          qwp[1] = qwp[2];
          qwp[2] = t1;
        }  // (quad order 0, 2, 1, 3)
        // (producer mode) in place over the raw row (same thread, same 16 bytes)
        *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
      }
    // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier
    if constexpr (QDIR) fence_proxy_async();

    if (has_new) {
#pragma unroll
      for (int ps = 0; ps < KPASS; ++ps) {
        const int rr = ps * RPP + (tidL >> 3);
        const bool live = rr < L * 4;
        const int kind = rr / (2 * L);
        const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
        float x[8];
        const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h2[e]);
          x[2 * e] = f.x;
          x[2 * e + 1] = f.y;
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
        ss = oct_sum(ss);  // every lane of the warp (rows of both kinds share warps)
        float sc;
        if (kind == 0) {
          const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
          for (int e = 0; e < 8; ++e) x[e] *= r;
          if (p.rope && live) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int i = partL * 4 + e;
              const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
              const float a0 = x[2 * e], a1 = x[2 * e + 1];
              x[2 * e] = a0 * c - a1 * sn;
              x[2 * e + 1] = a0 * sn + a1 * c;
            }
          }
          sc = __fdividef(1.f, kscale);  // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
        } else {                         // exact for the power-of-two scales)
          sc = __fdividef(1.f, vscale);
        }
        if (live) {
          uint32_t w0 = 0, w1 = 0;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
            w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
          }
          uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
          *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
          const int pos = seq + jj;
          if (pos >= start && pos < end) {
            const int64_t row = S.cloc[jj];
            uint8_t* g8 = const_cast<uint8_t*>(
                cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
            *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
          }
        }
      }
    }
    csync<WS, NT>();
    if (!WS && has_new) {
      // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
      for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
        const int st = x % STAGES;
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          const int r = crow0 + RPP * k;
          const int pos = start + x * TILE + r;
          if (pos >= seq && pos < end) {
            const int sw = ((cchunk ^ (r & 7)) << 4);
            *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          }
        }
      }
      if (L == 8) fence_proxy_async();  // new keys written with st.shared, read by the QK wgmma
    }

    // ---- consumer state ----
    constexpr int MT = 1;                   // m-tiles per warp
    constexpr int NROW = (L == 1) ? 1 : 2;  // rows per thread
    // (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
    // L==8: warpgroup = KV head
    const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);
    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
    const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);
    const int wgi = hk;  // named barrier of this warpgroup
    float o[MT][8][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
    float m_r[NROW], l_r[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      m_r[r] = -INFINITY;
      l_r[r] = 0.f;
    }
    // tiles with no window / causal / range edge skip the per-element mask
    const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
    const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

    if constexpr (L == 1) {
      // Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
      // 16*tig + 4*ks + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
      uint32_t qa[4][2];
      {
        const uint8_t* qs = S.kvq + hk * 8 * 128;  // (q_len 1: the flat kernel, producer mode)
        const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
        const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
        // (chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
        qa[0][0] = l0.x;
        qa[0][1] = l0.y;
        qa[1][0] = l0.z;
        qa[1][1] = l0.w;
        qa[2][0] = l1.x;
        qa[2][1] = l1.y;
        qa[3][0] = l1.z;
        qa[3][1] = l1.w;
      }

      for (int i = 0; i < ntiles; ++i) {
        if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();

        const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
        const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
        const int t0 = start + i * TILE;
        const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
        // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
        float s[4][4];
        uint32_t kw[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int key = 32 * wsub + 8 * nt + g;
          const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
          kw[nt][0] = kb.x;
          kw[nt][1] = kb.y;
          kw[nt][2] = kb.z;
          kw[nt][3] = kb.w;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {  // (unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
          float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]),
                    cvt2h(kw[nt][2 * h]));
            mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]),
                    cvt2h(kw[nt][2 * h + 1]));
          }
          s[nt][0] = se[0] + so[2];
          s[nt][1] = se[1] + so[3];
          s[nt][2] = 0.f;
          s[nt][3] = 0.f;
        }
        if (!interior) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
              if (pos >= end) s[nt][e] = -INFINITY;
            }
        }
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
        mx = quad_max(mx);
        const float m_new = fmaxf(m_r[0], mx);
        if (m_new != -INFINITY) {
          const float alpha = ex2(m_r[0] - m_new);
          m_r[0] = m_new;
          float ls = 0.f;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const float pv = ex2(s[nt][e] - m_new);
              s[nt][e] = pv;
              ls += pv;
            }
          if constexpr (ONE) {  // (the only tile: o = 0 and l = 0, alpha would only multiply zeros)
            l_r[0] = ls;
          } else {
            l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= alpha;
              o[0][t][1] *= alpha;
            }
          }
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t b0[8], b1[8];
            load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
            const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
            const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
            for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
          }
        }
        if constexpr (WS) {  // this warp is done with the stage
          __syncwarp();
          mbar_arrive(&S.empty[(tb + i) % STAGES]);
        }
        PROF_TILE;
      }
      PROF_DUMP;
      pdl_launch_dependents();
    } else {
      // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
      // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
      // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
      uint8_t* V16 = S.kvq;
      uint32_t qa8[2][4];  // e4m3 A fragments, k-steps of 32 dims
      if constexpr (!QDIR) {
        const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;  // f16 staging, row = j*8 + g
        const int r0 = 16 * wsub + g, r1 = r0 + 8;
        // producer mode: in place in S.kvq, row j*16 + hk*8 + g
        const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
        const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {  // dims 32*ks + 16*hf + 4*tig .. +3
            const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
            const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
            const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
            qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
            qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
          }
        }
        // the A tile for the SS QK^T wgmma
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int kb = 32 * ks + 16 * hf + 4 * tig;
            *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) +
                                         (kb & 15)) = qa8[ks][2 * hf];
            *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) +
                                         (kb & 15)) = qa8[ks][2 * hf + 1];
          }
        fence_proxy_async();  // read by the wgmma after the loop's first barrier
      }
      float cr[2] = {0.f, 0.f};  // per-row offsets (log2 units), rows g and g+8
      const float ssc = sl2;     // raw score -> log2 units
      // the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
      float thr[2] = {0.f, 0.f};
      float lacc[4] = {0.f, 0.f, 0.f, 0.f};
      bool first = true;
      // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
      float* oz = &o[0][0][0];  // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);

      const int ckey = tid >> 2, cq = tid & 3;  // V conversion: key, two 16-byte chunks
      // FP8 PV: the per-CTA kernels (the flat kernel's register budget would serialize its wgmmas)
      // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
      const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;  // (warp: uniform)
      const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
      const int vr0 = (vw >= 4) ? 1 : 0;  // rows d + vr0 then d + 1 - vr0 (bank spread)
      // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
      // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
      // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
      const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
      const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
      const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
      const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
      // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
      // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
      // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
      const int stj = lane & 7, stm = lane >> 3;
      const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
      // (stmatrix stores for the per-request kernels only: the flat kernel does not gain from them)
      constexpr bool STSM_ON = !FLAT;
      // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
      // hand their registers to anything the next tile writes before that
      uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
      // per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
      // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it
      // without a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
      // per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
      constexpr bool LSYNCN = !FLAT;
      constexpr bool LSYNC = WS;
      int st_c = tb % STAGES;
      uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
      // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
      // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
      const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
      const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
      const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
      const uint32_t vsrc0 = smem_u32(S.v);
      uint8_t* vtb_c = S.kvq + hk * 4608;
      const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
      uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
      const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
      const int i_new = seq > start ? (seq - start) / TILE : 0;  // first tile that can hold the block's new rows
      // interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
      uint32_t i_lo = 0, i_span = 0;

      // (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
      // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
      // exact mask test and the new-row patch run only on the rare tiles
      uint32_t r_lo = 0x7fffffffu, r_span = 0u;
      if constexpr (WS) {
        const int hi2 = min(end - 1, seq - 1);
        const int a = (lo_all - start + TILE - 1) / TILE;
        const int z = hi2 - (TILE - 1) - start;
        const int bz = z >= 0 ? z / TILE : -1;
        r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
        r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
      }
      // (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
      // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (the exps segment is
      // long for few instructions; both warpgroups start each tile together on the same stage)

      int i_cur = 0, cnt2 = 0;  // F2: this warpgroup's claimed tile, and how many it has taken

      const int nit = ntiles;
      constexpr int UNR8 = WS && FLAT ? 2 : 1;  // (pragma arguments are not macro-expanded;
      // plain split-KV with many tiles per CTA gains from the unroll, 1-tile coop grids do not)
#pragma unroll(UNR8)
      for (int jj = 0; jj < nit; ++jj) {
        const int i = jj;  // S2: tiles 2jj and 2jj + 1; F2: claimed

        if constexpr (WS) {
          // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
          // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
          bool patched;

          mbar_wait_full(&S.full[st_c], ph_c);
          patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) &&
                    ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);

          if (patched || i == 0) csync<WS, NT>();
          // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
          // buffer, so the tile needs no warpgroup barrier before its transpose)
        } else {
          cp_wait<STAGES - 2>();
          __syncthreads();        // tile i landed; previous tile's PV done (V16 free)
        }

        const int st = st_c;

        float s[32];
        wgmma_fence();

        const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
        const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
        const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
        const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);

        wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
        wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);

        wgmma_commit();
        if constexpr (!WS) {  // the copies for tile i + STAGES - 1
          if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
          issue_idx(i + 2 * STAGES - 2);
          cp_commit();
        }
        if constexpr (FLAT) {
          // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
          // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
          wgmma_wait<1>();
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          float* od0 = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
        }
        uint8_t* V16t = V16 + 0;  // PV reads it asynchronously: double buffer
        // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
        uint8_t* vtb = vtb_c;

        if (jj == 0) {  // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                        // wgmma also produces the row sums (after the first barrier: the q staging shares
                        // this space)
          const int wt = tid & 127;
          *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
              make_uint2(0x38383838u, 0x38383838u);
        }

        // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
        const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);  // (off1 == off0 ^ 32)
          // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
          if constexpr (STSM_ON) {
            stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                    prmt(r2, r3, vsel1));
          } else {
#pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) {
              const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
              const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
              *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;  // row 16(2u+g2) + 2vw + vr0
              *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;  // row 16(2u+g2) + 2vw + 1 - vr0
            }
          }
        }
        if (!LSYNC && !LSYNCN) fence_proxy_async();  // V^T written with st.shared, read by the PV wgmma

        if (LSYNC || LSYNCN) {  // (/ N: fence + barrier just before the PV)
        } else
          wgsync(wgi);  // this head's V16 / V^T ready
                        // V16 ready
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(s[e]);

#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

        if constexpr (WS) {  // K (wgmma) and V (conversion) of the stage are consumed
          mbar_arrive(&S.empty[st]);
        }

        const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
        const int t0 = start + i * TILE;
        const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
        if (!interior) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int pj = seq + 2 * wsub + hf;
            const int vlo = p.window ? max(start, pj - p.window + 1) : start;
            const int vhi = min(end - 1, pj);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int pos = t0 + 8 * nt + 2 * tig + e;
                if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
              }
          }
        }
        // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
        // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
        // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
        constexpr bool PCHK = WS && FLAT;
        const bool chk = PCHK && !first;
        float mlo = -INFINITY, mhi = -INFINITY;
        if (!chk) {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
            mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
          }
        }
        // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
        // partial max; only the (rare) offset move and the first tile reduce over the row's quad
        if (!chk) {
          mlo *= ssc;  // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
          mhi *= ssc;
        }
        float dlo, dhi;
        if (first) {
          mlo = quad_max(mlo);
          mhi = quad_max(mhi);

          dlo = (mlo == -INFINITY) ? 0.f : mlo;
          dhi = (mhi == -INFINITY) ? 0.f : mhi;
          cr[0] = dlo;
          cr[1] = dhi;

          first = false;
        } else {
          dlo = cr[0];
          dhi = cr[1];
          if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
            // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
            mlo = quad_max(mlo);
            mhi = quad_max(mhi);  // (warp-uniform branch: full-mask shuffles)

            const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
            // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= alo;
              o[0][t][1] *= alo;
              o[0][t][2] *= ahi;
              o[0][t][3] *= ahi;
            }
            lacc[0] *= alo;
            lacc[1] *= alo;
            lacc[2] *= ahi;
            lacc[3] *= ahi;  // (FP8 PV: the row sums live here too)
            cr[0] = nlo;
            cr[1] = nhi;
            dlo = nlo;
            dhi = nhi;
          }
        }
        // my turn for the exponentials

        // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
        constexpr bool PK2 = PCHK;
        if constexpr (PK2) {
          auto pack2 = [&]() {  // both halves of P from the scores (32 independent chains)
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              const float* sv = s + 16 * kk;
              pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)),
                                  ex2(fmaf(sv[5], ssc, -dlo)));
              pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)),
                                  ex2(fmaf(sv[7], ssc, -dhi)));
              pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)),
                                  ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
              pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)),
                                  ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
            }
          };
          pack2();
          if (chk) {
            // an e4m3 byte above 0x78 (P > 256: a score past its row's offset + 8) sets bit 7 when 0x07 is added
            constexpr uint32_t PB = 0x07070707u;
            const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                                 (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) &
                                0x80808080u;
            if (__any_sync(0xffffffffu, ov != 0u)) {
              // rare: offsets up to the tile's row maxima, state rescaled (no PV of this tile issued yet; the previous
              // tile's finished at its end), both halves repacked (P <= 1 afterwards: one pass)
              float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
              for (int nt = 0; nt < 8; ++nt) {
                hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
                hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
              }
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                o[0][t][0] *= alo;
                o[0][t][1] *= alo;
                o[0][t][2] *= ahi;
                o[0][t][3] *= ahi;
              }
              lacc[0] *= alo;
              lacc[1] *= alo;
              lacc[2] *= ahi;
              lacc[3] *= ahi;
              cr[0] = nlo;
              cr[1] = nhi;
              dlo = nlo;
              dhi = nhi;
              pack2();
            }
          }
          float* odk = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          if constexpr (LSYNC) {  // every warp's V^T for this tile written (and visible to the async proxy)
            fence_proxy_async();
            wgsync(wgi);
          }
          wgmma_fence();

          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);

          wgmma_commit();
        }
#pragma unroll
        for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
          const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
          bool rchk = chk;  // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                            // would otherwise retrigger the check forever)
#pragma unroll 1
          for (;;) {  // (repeated once after a rare offset move; otherwise a single pass)
            pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1),
                                EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
            pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1),
                                EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
            pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1),
                                EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
            pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1),
                                EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
            if constexpr (!PCHK)
              break;
            else {
              if (!rchk) break;
              {
                // (test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
                constexpr uint32_t PB = 0x07070707u;
                const uint32_t ov =
                    ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
                if (!__any_sync(0xffffffffu, ov != 0u)) break;
                {
                  // rare: a score of this half passed its row's offset + 8: offsets up to the half's row maxima,
                  // state rescaled (half 0's PV wgmma finished first), this half repacked
                  float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])),
                                    fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
                  float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])),
                                    fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
                  hlo = quad_max(hlo) * ssc;
                  hhi = quad_max(hhi) * ssc;
                  const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
                  const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
                  if ((kk == 1)) {  // (a PV wgmma may still accumulate into o)
                    wgmma_wait<0>();
                    float* odw = &o[0][0][0];
#pragma unroll
                    for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
                  }
#pragma unroll
                  for (int t = 0; t < 8; ++t) {
                    o[0][t][0] *= alo;
                    o[0][t][1] *= alo;
                    o[0][t][2] *= ahi;
                    o[0][t][3] *= ahi;
                  }
                  lacc[0] *= alo;
                  lacc[1] *= alo;
                  lacc[2] *= ahi;
                  lacc[3] *= ahi;
                  cr[0] = nlo;
                  cr[1] = nhi;
                  dlo = nlo;
                  dhi = nhi;
                  rchk = false;
                }
              }
            }
          }  // (pack / check loop)
#undef EXQ
             // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {  // every warp's V^T for this tile written (and visible to the async proxy)
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);

          wgmma_commit();
        }

        float* od = &o[0][0][0];

        // done before the next tile (no wgmma in flight across the loop edge)
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

        // (!PVSPLIT)

        PROF_TILE;

        if (++st_c == STAGES) {
          st_c = 0;
          ph_c ^= 1u;
        }
        vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
        vdesc_c ^= vdesc_x;
      }
      PROF_DUMP;
      pdl_launch_dependents();

      wgmma_wait<0>();

#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

      {
        float* od = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      }

      m_r[0] = first ? -INFINITY : cr[0];
      m_r[1] = first ? -INFINITY : cr[1];
      l_r[0] = 0.25f * lacc[0];  // every lane of the quad holds the full row sum; the epilogue quad-sums
      l_r[1] = 0.25f * lacc[2];
    }

    // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
    bool do_red = true;
    // stream 1's state was merged into stream 0
    if (L == 1) {
      // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
      cp_wait<0>();
      csync<WS, NT>();
      float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
      if (wsub == 1) {
        xs[0] = m_r[0];
        xs[1] = l_r[0];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          xs[2 + 2 * t] = o[0][t][0];
          xs[3 + 2 * t] = o[0][t][1];
        }
      }
      csync<WS, NT>();
      if (wsub == 0) {
        const float m1 = xs[0], l1 = xs[1];
        const float mm = fmaxf(m_r[0], m1);
        const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
        const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m_r[0] = mm;
        l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
          o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
        }
      } else {
        do_red = false;
      }
    }
#if VJ_V1F
    // per-request q_len 8 (verify 1|full): the reds as before (each warp merges its own 16 rows: tokens 2 wsub,
    // 2 wsub + 1 x heads 8 hk .. 8 hk + 7), then, on cooperative grids, per-row readiness instead of a CTA barrier
    constexpr bool STAGED = !FLAT && (L == 8);
    if constexpr (STAGED) {
      const int arow = bp * p.nc + copy;
#pragma unroll
      for (int r = 0; r < NROW; ++r) {
        const int hf = r & 1;
        const int j = 2 * wsub + hf, hh = hk * 8 + g;
        const float lsum = quad_sum(l_r[r]);
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        float* acc = p.ws_acc + ((ix_t)(arow * L + j) * 16 + hh) * 64;
        const bool odd = tig & 1;
#pragma unroll
        for (int t = 0; t < 8; t += 2) {  // (lane pairs swap halves: 4 consecutive dims per lane, as below)
          const float a0 = o[0][t][2 * hf] * f, a1 = o[0][t][2 * hf + 1] * f;
          const float b0 = o[0][t + 1][2 * hf] * f, b1 = o[0][t + 1][2 * hf + 1] * f;
          const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
          const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
          red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0,
                 odd ? b1 : r1);
        }
        if (tig == 0) red_f32(p.ws_l + (arow * L + j) * 16 + hh, lsum * f);
      }
      do_red = false;
      if (M_COOP) {
        // ---- per-row readiness (cooperative grids): no CTA barrier and no single hot counter. Each warp publishes
        // its own 16 rows: its reds, then (after a warp barrier) its fence, then one relaxed red per row of the keys
        // it merged onto that row's counter (one 128-byte line per row; two parities alternating with the epoch).
        // The finalizer of a row waits for exactly that row's counter to reach n_keys.
        const int ep = S.sense;
        const int mine = end - start;
        int* rcb = p.ws_cnt + ROWCNT_BASE + (((ep & 1) * (L * 16)) << 5);
        __syncwarp();
        rel_fence();  // this warp's reds are performed at gpu scope before its counter reds below
        if (lane < 16) {
          const int row = (2 * wsub + (lane >> 3)) * 16 + hk * 8 + (lane & 7);
          asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(rcb + (row << 5)), "r"(mine) : "memory");
        }
        // this CTA's slice of the rows (CTAs without rows are done: they neither wait nor read)
        const int nact = fdiv_i(n_keys + chunk - 1, chunk);  // splits with keys
        const int R = fdiv_i(L * 16 + nact - 1, nact);       // rows per CTA
        const int r_lo = (int)blockIdx.x * R, r_hi = min(L * 16, r_lo + R);
        if (r_lo < r_hi) {
          const int part = tid & 7;
          int* rco = p.ws_cnt + ROWCNT_BASE + ((((ep & 1) ^ 1) * (L * 16)) << 5);
          // pass 0 runs the same instructions with every load and store predicated off: the once-per-launch finalize
          // code is fetched into the instruction cache while this CTA waits, instead of after the last arrival
#pragma unroll 1
          for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {  // warp-uniform trip count (shuffles below)
              const int rr = rbase + (tid >> 3);
              const bool act = rr < r_hi;
              const int rq = act ? rr : r_lo;
              const int j = rq >> 4, hh = rq & 15;
              if (pass) {
                if (act && part == 0) {
                  int v;
                  SPIN_T0;
                  for (;;) {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(rcb + (rr << 5)) : "memory");
                    if (v >= n_keys) break;
                    SPIN_CHECK;
                    __nanosleep(32);
                  }
                  rco[rr << 5] = 0;                            // the other parity: next launch's counter
                  if (rr == 0) p.ws_cnt[24576 + bp] = ep + 1;  // every CTA with keys has arrived: it read the epoch
                }
                __syncwarp();  // the poller's acquire orders its row group's reads below
              }
              const bool go = pass && act;  // loads and stores (predicated, not branched)
              const uint4 graw = ld_g4p(
                  p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8,
                  go);
              float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
              float lsum = 0.f;
              {
                float4 xa[8], xb[8];
                float lc[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                  const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
                  xa[c] = ld_cg4p(acc, go);
                  xb[c] = ld_cg4p(acc + 4, go);
                  lc[c] = ld_cg1p(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh, go);
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                  y[0] += xa[c].x;
                  y[1] += xa[c].y;
                  y[2] += xa[c].z;
                  y[3] += xa[c].w;
                  y[4] += xb[c].x;
                  y[5] += xb[c].y;
                  y[6] += xb[c].z;
                  y[7] += xb[c].w;
                  lsum += lc[c];
                  float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
                  st_z8p(acc, go);
                  st_z1p(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh, go && part == 0);
                }
              }
              const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
              float ss = 0.f;
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                y[e] = y[e] * inv;
                ss += y[e] * y[e];
              }
              ss += __shfl_xor_sync(0xffffffffu, ss, 1);
              ss += __shfl_xor_sync(0xffffffffu, ss, 2);
              ss += __shfl_xor_sync(0xffffffffu, ss, 4);
              const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
              const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
              uint4 ov;
              uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const float2 gt = __bfloat1622float2(g2[e]);
                const float s0 = sigm(gt.x), s1 = sigm(gt.y);
                __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
                ow[e] = *reinterpret_cast<uint32_t*>(&r2);
              }
              st_g4p(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov, go);
            }
          }
        }
        return true;
      }
    }
#endif
    if (do_red) {  // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
      for (int r = 0; r < NROW; ++r) {
        const int mt = r >> 1, hf = r & 1;
        const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
        const int hh = hk * 8 + g;
        const float lsum = quad_sum(l_r[r]);
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
        if constexpr (L == 1) {
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                     o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {
          // 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (tig, tig ^ 1) swap halves so
          // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) +
          // 0..3)
          const bool odd = tig & 1;
#pragma unroll
          for (int t = 0; t < 8; t += 2) {
            // mine: (t, 2tig..2tig+1) and (t+1, same); partner's: same t's at 2(tig^1)..
            const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
            const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
            // even lane sends its t+1 pair, odd lane sends its t pair
            const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
            const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
            // even lane: t (dims 2tig, 2tig+1, then the partner's); odd lane: t+1 (the partner's, then mine) --
            // selects, one atomic, no branch
            red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0,
                   odd ? b1 : r1);
          }
        }
        if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
    // (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
    // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
    // others' for the last CTA's reads
#if VJ_V1F
    // every thread that issued reds waits for them to be performed at gpu scope before the CTA barrier, so the
    // arrive below publishes them: without it a waiter / the last CTA could read (and zero) a row while another
    // warp's reds to it were still in flight (bar.sync does not wait for outstanding red.global operations)
    rel_fence();
#endif
    csync<WS, NT>();
    // (flat cooperative grids: every request is finalized after all CTAs have merged all their segments, flat_finalize)
    if (!((FLAT && (L == 8)) && M_COOP)) {
      if (tid == 0) {
        const int mine = end - start;
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                     : "=r"(old)
                     : "l"(p.ws_cnt + bp), "r"(mine)
                     : "memory");

        S.flag = (old + mine == n_keys);
      }
      csync<WS, NT>();
      if (S.flag) {
        // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
            if (p.nc == 1) {
          fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
        } else {
          const int part = tid & 7;
          for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
            const int j = rr >> 4, hh = rr & 15;
            float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float lsum = 0.f;
            // gate row in flight with the copies (one L2 round trip per row instead of two)
            const uint4 graw = *reinterpret_cast<const uint4*>(
                p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
            sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
            const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              y[e] = y[e] * inv;
              ss += y[e] * y[e];
            }
            ss = oct_sum(ss);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
            uint4 ov;
            uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 gt = __bfloat1622float2(g2[e]);
              const float s0 = sigm(gt.x), s1 = sigm(gt.y);
              __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
              ow[e] = *reinterpret_cast<uint32_t*>(&r2);
            }
            *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
          }
        }
        if (tid == 0) p.ws_cnt[bp] = 0;
      }
    }
    // consumers' shared memory is reused by the next segment
    if constexpr (WS) {
      if constexpr (FLAT) xrole_sync();
    } else
      __syncthreads();  // only flat has another segment
  }
  return true;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();  // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  // (thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  if (tid == 0) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");

    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;

    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {  // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv +
                                                             (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      y[e] = y[e] * inv;
      ss += y[e] * y[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = sigm(gt.x), s1 = sigm(gt.y);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // (one request, page size 1: the host checks): SGLang's FA3 backend builds
    // page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
    // flashattention_backend.py, init_forward_metadata: decode / target-verify paths), so with one request its row
    // is exactly seq_len + q_len entries wide. Without a producer warp (WS false: no instance today) the page table's
    // width is a shape: speculate seq = width - q_len and issue the window's page indices in the same trip as
    // cache_seqlens; the real length is checked (segment) before the indices are used for any K/V address or any
    // softmax work, and a miss re-runs everything with the real one. The warp-specialized kernels use the real length
    const int seq_ld = __ldg(p.seq_lens + b);
    int seq = Cfg<L, FLAT>::WS ? seq_ld : p.max_pages - L;
    for (;;) {
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      // whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys: they skip the
      // workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys)
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path
      const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      int start = lo + split * chunk;
      int end = min(seq + L, start + chunk);
      if (start >= end) {
        if (seq != seq_ld) {
          seq = seq_ld;
          continue;
        }  // (an empty split only on the real length)
        return;
      }
      if constexpr (Cfg<L, FLAT>::WS) {
        const int copy = split - fdiv_i(split, p.nc) * p.nc;
        if (threadIdx.x >= NT) {
          asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
          segment<L, FLAT, 1, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, copy, chunk, 0, seq_ld);
        } else {
          asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
          segment<L, FLAT, 2, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, copy, chunk, 0, seq_ld);
        }
        return;
      } else {
        if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys,
                                      split - fdiv_i(split, p.nc) * p.nc, chunk, 0, seq_ld))
          return;
      }
      seq = seq_ld;  // (miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {  // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  // the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;

  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = L == 1;  // (compile time: no run-time branch in the main flow)
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {  // the first segment's stage barriers (segment skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {  // many requests: the generic partition by lane 0 (after the whole prefix sum)
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? 600 : 400;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v)
                lo_b = mid;
              else
                hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
      // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
    } else if (fpart) {
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? 600 : 400;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {  // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);  // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      // segment list: the requests with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes)
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (mi != 0u && csf < cef) {  // the first segment's first STAGES tiles of page indices toward L2
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0),
                  inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;  // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  // every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? 600 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  // (experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {  // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }  // (a float estimate + correction
  // in place of the 64-bit division call does not pay: code layout)

  int vc = c;

  if (!fpart) {  // virtual -> real key positions
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;  // the last request whose virtual start is <= v
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v)
          lo_b = mid;
        else
          hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {  // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }

  // segment list in shared memory (keeps the per-segment loop state out of registers)
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();  // (warp 0 wrote the list before the barrier above)
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;

      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0, 0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
    }
    // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

typedef void (*KernFn)(const Params);
// The instances, each one the launcher can pick: vj3 (VJ_V1F 0) the flat kernel at q_len 1 and 8, attn_kernel<1, true>
// and attn_kernel<8, true>; vjr (VJ_V1F 1, q_len 8) the flat kernel attn_kernel<8, true> (verify 16|full) and the
// per-request kernels of verify 1|full, one build per launch mode (segment's MODE), all warp-specialized with the real
// length (one request, page size 1): vj_kreq[ONE][cooperative], the plain builds also the fallback for a cooperative
// grid that is not resident.
#if VJ_V1F
const KernFn vj_kreq[2][2] = {{attn_kernel<8, false, 0>, attn_kernel<8, false, 1>},
                              {attn_kernel<8, false, 2>, attn_kernel<8, false, 3>}};
#endif
template <int L>
constexpr int vj_smem(bool flat) {
  return (int)(flat ? sizeof(Smem<L, true>) : sizeof(Smem<L, false>)) + 1024;
}

// prepare: the launch attributes of every instance and the occupancies launch<L> reads, in this order: occ_f (the flat
// kernel), SMs, and in vjr's build occ_c, occ_c1 (the cooperative per-request instances: plain, ONE)
template <int L>
std::vector<int64_t> prep_l() {
  static_assert(!VJ_V1F || L == 8, "vjr: q_len 8");
  int occ_f = 0, nsm = 0, dev;
#if !VJ_V1F
  const int sm_f = vj_smem<L>(true);
  cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
#endif
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
#if VJ_V1F
  const int sm_n = vj_smem<L>(false);
  int occ_c = 0, occ_c1 = 0;
  for (int one = 0; one < 2; ++one)
    for (int coop = 0; coop < 2; ++coop)
      cudaFuncSetAttribute(vj_kreq[one][coop], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, vj_kreq[0][1], Cfg<L, false>::NTX, sm_n);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, vj_kreq[1][1], Cfg<L, false>::NTX, sm_n);
  return {occ_f, nsm, occ_c, occ_c1};
#else
  return {occ_f, nsm};
#endif
}

template <int L>
void launch(const Params& p, dim3 grid, cudaStream_t stream, const std::vector<int64_t>& occ) {
  static_assert(!VJ_V1F || L == 8, "vjr: q_len 8");
  TORCH_CHECK(occ.size() == (VJ_V1F ? 4u : 2u), "launch: the values of prep_vj");
  const long long ctas = (long long)grid.x * grid.y * grid.z, nsm = occ[1];
  Params q = p;
  // the cooperative finalize waits for every CTA: only when the whole grid of the instance launched is resident, else
  // its grid barrier would wait forever (then the instance without it)
#if VJ_V1F
  if (!p.flat) {
    // every split holds at most one tile (ONE): whole tiles per split (the kernel's chunk) and at least as many splits
    // as the longest request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    const int one = (long long)p.n_splits * 64 >= kmax;
    if (q.coop && ctas > occ[2 + one] * nsm) q.coop = 0;
    vj_kreq[one][q.coop]<<<grid, Cfg<L, false>::NTX, vj_smem<L>(false), stream>>>(q);
    return;
  }
#else
  if (q.coop && ctas > occ[0] * nsm) q.coop = 0;
  attn_kernel<L, true><<<grid, Cfg<L, true>::NTX, vj_smem<L>(true), stream>>>(q);
#endif
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l, torch::Tensor ws_cnt,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window, int64_t rope, int64_t n_splits,
         int64_t flat, int64_t nc, double scale_log2, std::optional<torch::Tensor> dbg, int64_t coop,
         std::vector<int64_t> occ) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B;
  p.Hq = (int)Hq;
  p.Hkv = (int)Hkv;
  p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window;
  p.rope = (int)rope;
  p.n_splits = (int)n_splits;
  p.flat = (int)flat;
  p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024)
                   ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits)
                   : 0u;
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;  // larger caches: 64-bit offsets
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
#if VJ_V1F
  TORCH_CHECK(L == 8, "vjr: q_len 8");
  TORCH_CHECK(
      !flat && B == 1 && Hkv == 2 && P == 1 && page_table.size(1) >= L,
      "vjr: the per-request kernels, one request pair (per-row readiness counters), page size 1 (speculative length)");
#else
  TORCH_CHECK(flat && (L == 1 || L == 8), "vj3: the flat kernel, q_len 1 or 8");
#endif
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)coop;
#if VJ_V1F
  launch<8>(p, grid, stream, occ);
#else
  if (L == 1)
    launch<1>(p, grid, stream, occ);
  else
    launch<8>(p, grid, stream, occ);
#endif
}

std::vector<int64_t> prep_vj(int64_t L) {  // prepare: see prep_l
#if VJ_V1F
  TORCH_CHECK(L == 8, "vjr: q_len 8");
  return prep_l<8>();
#else
  TORCH_CHECK(L == 1 || L == 8, "vj3: q_len 1 or 8");
  return L == 1 ? prep_l<1>() : prep_l<8>();
#endif
}
"""

# vj3's (batch, q_len) beyond its scored shapes: verify batches 2 .. 8, decode batches 2 .. 32 (dispatch.BAND_TABLE;
# the flat kernel takes the batch at run time)
vjeux_VJ3_BAND = (*((b, 8) for b in range(2, 9)), *((b, 1) for b in range(2, 33)))
vjeux_SHAPES = {
    "vj3": ["decode 16|full", "decode 32|full", "verify 32|full"],
    "vjr": ["verify 1|full"],
}  # batch 1, q_len 8; both: 16 / 2 heads of 64, page size 1, full layer, any context
# vj3 and vjr merge split partials with FP32 atomics (replays differ by FP32 reordering)
vjeux_DETERMINISTIC = {"vj3": False, "vjr": False}
vjeux_NAMES = {"vj3": "attn_full_flat_vj3", "vjr": "attn_verify1_full_vjr"}
vjeux_FLAGS = {
    "vj3": ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
    "vjr": ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "-Xcompiler=-fno-gnu-unique"],
}
vjeux_V1F = {"vj3": 0, "vjr": 1}  # VJ_V1F: the verify 1|full build
vjeux_BUILD = {"vj3": "vj3", "vjr": "vjr"}  # variant -> the extension it runs
vjeux_CPP = r"""
std::vector<int64_t> prep_vj(int64_t L);
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t coop, std::vector<int64_t> occ);
"""
vjeux_Q_HEADS_PER_PAIR = 16  # query heads per KV-head pair (the kernel's unit of work)
vjeux_TILE_KEYS = 64  # keys per pipeline tile
vjeux_WORKSPACE_MIN_ROWS = 1 << 15  # the workspace's floor in rows; arbitrary (the kernels use B * nc * L * 16 rows)


def vjeux__load(variant, defines=(), suffix=""):
    return load_inline(
        name=vjeux_NAMES[variant] + suffix,
        cpp_sources=vjeux_CPP,
        cuda_sources=f"#define VJ_V1F {vjeux_V1F[variant]}\n" + vjeux_CUDA,
        functions=["run", "prep_vj"],
        extra_cuda_cflags=vjeux_FLAGS[variant] + list(defines),
        verbose=False,
    )


def vjeux_build(*, variant, pdl=False):
    """The variant's extension, compiled (no GPU query)."""
    if pdl:
        raise ValueError("vjeux: no PDL form")
    return vjeux__load(variant)


def vjeux__inv_freq(theta, device):
    """RoPE inverse frequencies, 1 / theta^(2i / 64), one per pair (zeros without RoPE)."""
    if theta:
        t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
    else:
        t = torch.zeros(32, device=device)
    return t.float().contiguous()


def vjeux_prepare(limits, *, variant, pdl=False, ext=None):
    """State for a config's limits: the variant's extension (ext: built already), its attributes and occupancies
    (prep_vj), the split plan, the zeroed workspace, the RoPE table."""
    B, L, hkv, dev = limits.batch, limits.q_len, limits.num_kv_heads, limits.device
    want = {"vj3": ((16, 1), (32, 1), (32, 8), *vjeux_VJ3_BAND), "vjr": ((1, 8),)}[variant]
    if (
        (B, L) not in want
        or (limits.num_q_heads, hkv, limits.head_dim, limits.page_size) != (16, 2, 64, 1)
        or limits.window
    ):
        raise ValueError(f"vjeux {variant}: {limits} is outside its shapes")
    ext = vjeux_build(variant=vjeux_BUILD[variant], pdl=pdl) if ext is None else ext
    target = 2 * torch.cuda.get_device_properties(dev).multi_processor_count
    pairs = hkv // 2
    # the flat kernel: one CTA pass per SM pair over all requests' keys (cooperative finalize at q_len 8)
    if variant == "vj3":
        n_splits = max(1, target // pairs)
        flat, nc, coop = 1, 1, int(L == 8 and n_splits * pairs <= target)
    else:  # one request: split-KV over 2 CTAs per SM (slightly below: headroom for the finalize tail), cooperative
        # finalize for 64 splits or more when the grid fits
        reqs = B * pairs
        tiles = max(1, (limits.max_pages * limits.page_size + vjeux_TILE_KEYS - 1) // vjeux_TILE_KEYS)
        n_splits = max(1, min(tiles, ((target * 21) // 22) // reqs))
        flat, nc, coop = 0, max(1, min(n_splits, 8)), 0 if n_splits < 64 else int(n_splits * reqs <= target)
    # persistent FP32 accumulators: the last CTA zeroes them
    n = max(B * pairs * nc * L * vjeux_Q_HEADS_PER_PAIR, vjeux_WORKSPACE_MIN_ROWS)
    ws = (
        torch.zeros(n * 64, dtype=torch.float32, device=dev),
        torch.zeros(n, dtype=torch.float32, device=dev),
        torch.zeros(n, dtype=torch.int32, device=dev),
    )
    return {
        "build": vjeux_BUILD[variant],
        "ext": ext,
        "occ": ext.prep_vj(L),
        "n_splits": n_splits,
        "flat": flat,
        "nc": nc,
        "coop": coop,
        "ws": ws,
        "inv": vjeux__inv_freq(limits.rope_theta, dev),
        "L": L,
        "dbg": None,
    }


def vjeux_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [B, L, 1024]."""
    cfg = x["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    ws_acc, ws_l, ws_cnt = state["ws"]
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    state["ext"].run(
        x["qkv"],
        x["seq_lens"],
        x["cache_loc"],
        x["k_cache"],
        x["v_cache"],
        x["page_table"],
        x["k_scale"],
        x["v_scale"],
        state["inv"],
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        B,
        L,
        hq,
        hkv,
        cfg["page_size"],
        cfg["window"],
        1 if cfg["rope_theta"] else 0,
        state["n_splits"],
        state["flat"],
        state["nc"],
        scale_log2,
        state["dbg"],
        state["coop"],
        state["occ"],
    )
    return out


def vjeux_kernel_fn(data, state):
    cfg = data["config"]
    return vjeux_run(
        state,
        data,
        torch.empty(
            (cfg["batch"], cfg["q_len"], cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=data["qkv"].device
        ),
    )




vjeux = SimpleNamespace(DETERMINISTIC=vjeux_DETERMINISTIC, SHAPES=vjeux_SHAPES, build=vjeux_build,
                        kernel_fn=vjeux_kernel_fn, prepare=vjeux_prepare, run=vjeux_run)


# ==================================================================================================== module zhw
# verify 16|full: gated GQA attention of a verify batch (q_len 8, 16 query / 2 KV heads of 64, page size 1, full
# layer: no RoPE) over the FP8 KV cache, the block's new K / V written to the cache, RMSNorm and the sigmoid gate:
# bf16 out [B, 8, 1024], for batches 9 to 31.
#
# How: ZhimaoL's wst_ct14b, one cooperative launch of one CTA per SM. The batch's 128-key tiles form one line (each
# request's start weighted 3 tiles of setup); each CTA takes an equal range of it, across request boundaries (stream-K
# over requests). In a CTA, 4 producer warps copy K / V with cp.async onto mbarriers; two consumer warpgroups, one per
# KV head, run QK on FP8 wgmma (f16 accumulate), P as E4M3, and PV plus the row sum in one m64n72k32 over a ones row
# of V^T. Pieces store FP32 partials; the last CTA to arrive on a request's ticket folds them in a fixed order and
# writes the output. Why fast: equal work per SM whatever the request lengths, and P from Schraudolph's exp2: the E4M3
# code byte comes out of one f16 FMA (round(8 y) + bias), no MUFU and no conversion. That P is RN_e4m3 of the
# octave-linear 2^y, 0 to +6.15% above exact: +-3.0% around a constant factor, which cancels because P.V and the row
# sum take the same P (the rules let P's exp2 be approximated). Every other exp is exact. Details: the header of the
# CUDA source.
#
# PDL forms (`build(pdl=True, form=...)`, for a layer whose predecessor writes only qkv; the judge file strips them):
# the programmatic stream serialization attribute next to the cooperative one, griddepcontrol.wait in each thread before
# its first qkv read, launch_dependents after the main loop. Form "w": setup, lens prefix and the first page-table reads
# before the wait; "h": also the K / V history copies (producers wait at the new rows' build); "wn": "w" without the
# cooperative attribute (one CTA per SM, co-resident by occupancy).
#
# The tickets and partials are persistent scratch: a state is not reentrant across concurrent streams.

zhw_CUDA = r"""// verify 16|full: wst_ct14b, ZhimaoL's full-layer verify attention
// (q_len 8), balanced over the batch: G co-resident CTAs (one per SM) take equal ranges of the batch's 128-key tiles
// across request boundaries (stream-K over requests; each request start weighted bw tiles), 4 producer warps (cp.async
// + mbarriers) feed two consumer warpgroups (one per KV head; QK m64n128k32 f16-accumulating FP8 wgmma, PV and the row
// sum in one m64n72k32 over a ones row), FP32 partials, and the last CTA of each request folds its pieces in a fixed
// order (tickets) and writes the gated output.
// P is E4M3 from Schraudolph's exp2 (the code byte is round(8 y) + bias, i.e. RN_e4m3 of the octave-linear 2^y: 0 to
// +6.15% above exact, +-3.0% around a constant factor, which cancels since P.V and the row sum take the same P);
// every other exp is exact (fast-math ex2.approx.f32).
// Source: ZhimaoL/sglang (https://github.com/ZhimaoL/sglang, branch x-vfgpdl of its okc series,
// okc_patch/_cuda_src_wst.py, Apache
// License 2.0), as trimmed in keell0renz/muse-open-kernel-challenge (commit 890809c, muse_attention_decode.py, Apache
// License 2.0; trimmed there to the cooperative balanced kernel). Changes here: the build switches resolved to the
// form that file builds (ZH_SCH=1: Schraudolph P; OKC_WST_ACC32=1: FP32 partials), the other branches and the
// exact-exp helpers removed, the lines rewrapped to 120 columns.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define DINL __device__ __forceinline__

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DINL void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DINL void cpa_mbar_arrive_noinc(unsigned bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar) : "memory");
}
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_f(float& x)    { asm volatile("" : "+f"(x)); }
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_u(b[i]);
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_f(b[i]);
}

// no-swizzle (interleaved core matrices) descriptor - the V images
// 128B-swizzled K-major descriptor (TMA SWIZZLE_128B tiles, 128B rows, 8-row groups 1024B)
DINL unsigned long long make_desc_sw128(unsigned saddr) {
    return (unsigned long long)((saddr >> 4) & 0x3FFF)
         | (1ull << 16)
         | ((unsigned long long)(1024 >> 4) << 32)
         | (1ull << 62);
}

template <int ACC>
DINL void wgmma_qk(unsigned* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(ACC));
}

DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
DINL unsigned prmt(unsigned a, unsigned b, unsigned sel) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
DINL int pi_lane(int lam) {
    return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}

constexpr int KIMG = 16384;             // K image: [128 keys][128B] SW128 (both kv heads)
constexpr int VIMGH = 8192;             // per-head V image (pi-permuted, interleaved)
constexpr int STG = KIMG + 2 * VIMGH;   // 32KB per stage
constexpr int RAWB = 16384;             // raw V slab: [128 keys][128B] SW128
constexpr unsigned NEG = 0xFC00;
#define M_INIT (-30000.0f)
// serving: 4 dims of one split-KV O partial row as fp32 (fp32 partials, or the bank's bf16 ones)
DINL float4 ld_part4(const float* __restrict__ ws_acc, long row, int dq) {
    return __ldcg(reinterpret_cast<const float4*>(ws_acc + row * 64 + dq));
}

DINL void mask_lohi(unsigned (&s)[32], int limA, int limB, int lowA, int lowB, int t) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int k0 = 2 * t + 8 * j;
        if (k0 > limA || k0 < lowA)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
        if (k0 + 1 > limA || k0 + 1 < lowA) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
        if (k0 > limB || k0 < lowB)         s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
        if (k0 + 1 > limB || k0 + 1 < lowB) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
    }
}

// Schraudolph's 2^y in e4m3 (exponent = floor(y) + 7, mantissa = 8 * frac(y), linear in frac: +0..6%
// mid-octave, inside e4m3's own 6.25% rounding). t = fma(s, 8c, 1144 - 8m) lands in [1024, 2048) where
// the f16 ulp is 1, so the f16 bit pattern's low byte IS the code; max(t, 1024) clamps code >= 0
// (masked = -inf -> 0). The row sums come from the PV wgmma (ones column), so l matches the P used.
DINL void wgmma_pv72(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
        "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(1));
}

constexpr int VIMG9 = 9216;             // per-head V^T image with the ones row (72 rows x 128B, SW128)

constexpr int STG2 = KIMG + RAWB;
DINL void cpa16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
// ---------------------------------------------------------------- wst_ct10 helpers
// QK first k-step, write-only accumulators (a fresh S per key block)
DINL void wgmma_qkw(unsigned* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
          "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
          "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
          "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// softmax_sch without the accumulator rescale and the packing (both run after PV(kt-1) retires): mask, max, lazy
// reference (m, kc, al), e4m3 codes in place. Returns whether this warp's rows moved their reference.
DINL bool softmax_sch_a(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&kc)[2], float qk2f,
                        __half2 qk8h2, int diag, int limA, int limB, int t) {
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = 2 * t + 8 * j;
            if (k0 > limA)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > limA) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > limB)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > limB) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    __half2 t0v[8], t1v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
        t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
    }
#pragma unroll
    for (int st = 4; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < st) {
            t0v[j] = __hmax2(t0v[j], t0v[j + st]);
            t1v[j] = __hmax2(t1v[j], t1v[j + st]);
        }
    const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
    const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
    al[0] = 1.0f; al[1] = 1.0f;
    const bool ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
    const bool moved = !__all_sync(0xFFFFFFFFu, ok);
    if (moved) {
        float r0 = f0, r1 = f1;
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
        const float mn0 = ceilf(fmaxf(m[0], r0 * qk2f) * 8.0f) * 0.125f;   // 1/8-octave reference: kc exact in f16
        const float mn1 = ceilf(fmaxf(m[1], r1 * qk2f) * 8.0f) * 0.125f;
        al[0] = exp2f(m[0] - mn0);
        al[1] = exp2f(m[1] - mn1);
        m[0] = mn0; m[1] = mn1;
        kc[0] = __float2half2_rn(1144.0f - 8.0f * mn0);
        kc[1] = __float2half2_rn(1144.0f - 8.0f * mn1);
    }
    const __half2 h1024 = __float2half2_rn(1024.0f);
#pragma unroll
    for (int j = 0; j < 32; j++)
        s[j] = h2u32(__hmax2(__hfma2(u32h2(s[j]), qk8h2, kc[j & 1]), h1024));
    return moved;
}

// softmax_sch_a for q_len 1: only row A (q rows g of warp 0) is live; row B registers (token 1, q = 0) hold exact
// zeros, which pack to e4m3 code 0 (P = 0), so they are left untouched.

// ---- attn-engine bal: wst_ct14b = wst_ct14 (FQ, PBF, in-kernel merge) with the work balanced over the batch (stream-K
// over requests) ----
template <int CORE = 0>
__device__ __forceinline__ void eng_bal_row(const float* __restrict__ ws_acc, const float* __restrict__ ws_m,
        const float* __restrict__ ws_l,
                                            long recb, int pst, int r, int dq, int np, float vsc, uint4 graw, float eps,
                                            __nv_bfloat16* __restrict__ op, unsigned gmask) {
    // one row, 8 threads x 8 dims: fold np partials (16 per batch, loads in flight together, online merge across
    // batches)
    float M = -1e30f, Ls = 0.f, a[8];
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] = 0.f;
#pragma unroll 1
    for (int p0 = 0; p0 < np; p0 += 6) {   // attn-next (bank 16)
        float mv[6], lv[6];
        float4 xv[6][2];
#pragma unroll
        for (int p = 0; p < 6; p++) {
            if (p0 + p < np) {
                const long row = recb + (long)(p0 + p) * pst + r;
                mv[p] = __ldcg(ws_m + row);
                lv[p] = __ldcg(ws_l + row);
                xv[p][0] = ld_part4(ws_acc, row, dq);
                xv[p][1] = ld_part4(ws_acc, row, dq + 4);
            } else {
                mv[p] = -1e30f; lv[p] = 0.f; xv[p][0] = xv[p][1] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        float Mc = M;
#pragma unroll
        for (int p = 0; p < 6; p++) Mc = fmaxf(Mc, mv[p]);
        const float sc = exp2f(M - Mc);
        Ls *= sc;
#pragma unroll
        for (int i = 0; i < 8; i++) a[i] *= sc;
        M = Mc;
#pragma unroll
        for (int p = 0; p < 6; p++) {
            const float w = exp2f(mv[p] - M);
            Ls += lv[p] * w;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                a[4 * i] += w * xv[p][i].x; a[4 * i + 1] += w * xv[p][i].y;
                a[4 * i + 2] += w * xv[p][i].z; a[4 * i + 3] += w * xv[p][i].w;
            }
        }
    }
    const float inv = vsc / Ls;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { a[i] *= inv; ss += a[i] * a[i]; }
    if constexpr (CORE) {   // serving: the riders' pre-norm attention output (no RMSNorm, no gate)
        uint4 c;
        unsigned* cu = reinterpret_cast<unsigned*>(&c);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const __nv_bfloat162 rr = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
            cu[i] = *reinterpret_cast<const unsigned*>(&rr);
        }
        *reinterpret_cast<uint4*>(op) = c;
        return;
    }
#pragma unroll
    for (int o2 = 1; o2 < 8; o2 <<= 1) ss += __shfl_xor_sync(gmask, ss, o2);   // the row's 8 lanes only
    const float rn = rsqrtf(ss * (1.0f / 64.f) + eps);
    const __nv_bfloat162* g = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 o;
    unsigned* ou = reinterpret_cast<unsigned*>(&o);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float s0 = 1.f / (1.f + __expf(-__bfloat162float(g[i].x))), s1 = 1.f / (1.f
                + __expf(-__bfloat162float(g[i].y)));
        const __nv_bfloat162 rr = __floats2bfloat162_rn(a[2 * i] * rn * s0, a[2 * i + 1] * rn * s1);
        ou[i] = *reinterpret_cast<const unsigned*>(&rr);
    }
    *reinterpret_cast<uint4*>(op) = o;
}
// one WG: wait until every piece of request fb arrived (its counter is a multiple of 256), then fold rows j + k * nb
// (16 rows per pass)
template <int CORE = 0>
__device__ __forceinline__ void eng_bal_fold(const int* __restrict__ ctr, const float* __restrict__ ws_acc,
        const float* __restrict__ ws_m,
                                             const float* __restrict__ ws_l, const __nv_bfloat16* __restrict__ qkv,
                                                     int qkv_stride,
                                             int gate_col0, __nv_bfloat16* __restrict__ out, float vsc, float eps,
                                             int fb, int wg, int j, int nb, int np, long recb, int L, int t128) {
    const int LG = L * 8;
    const int nk = j < LG ? (LG - j + nb - 1) / nb : 0;   // rows j + k nb of this folder (WG-uniform); np partials
    if (nk <= 0) return;
    const int kk = t128 >> 3, dq = (t128 & 7) * 8;       // 16 rows per pass, 8 threads per row
    if (t128 == 0) {
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory"); } while (v & 255u);
    }
    asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
    const unsigned gm = 0xffu << (t128 & 24);
    for (int k = kk; k < nk; k += 16) {
        const int r = j + k * nb;
        const long tok_r = (long)fb * L + (r >> 3);
        const int qcol = (wg * 8 + (r & 7)) * 64 + dq;
        uint4 graw = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (!CORE) graw = *reinterpret_cast<const uint4*>(qkv + tok_r * qkv_stride + gate_col0 + qcol);
        __nv_bfloat16* op = out + tok_r * (16 * 64) + qcol;
        eng_bal_row<CORE>(ws_acc, ws_m, ws_l, recb, 2 * LG, r, dq, np, vsc, graw, eps, op, gm);
    }
}
template <int NST, int PF, int NPW, int RR, int DEC, int CORE = 0>
__global__ void __launch_bounds__(256 + 128 * NPW, 1) wst_ct14b(
    const unsigned char* __restrict__ q8,
    const unsigned char* __restrict__ vc_,
    const int* __restrict__ pt,
    const int* __restrict__ lens,
    float* __restrict__ ws_acc, float* __restrict__ ws_m, float* __restrict__ ws_l,
    const float* __restrict__ k_scale,
    float smqk_log2e, int B, int L, int maxP, int spl, int S, int window,
    const __nv_bfloat16* __restrict__ qkv = nullptr, int qkv_stride = 0, int gate_col0 = 0,
    __nv_bfloat16* __restrict__ out = nullptr, int* __restrict__ tickets = nullptr,
    const float* __restrict__ v_scale = nullptr, const unsigned char* __restrict__ kc_ = nullptr,
    const long long* __restrict__ cache_loc = nullptr, float rcp_k = 1.f, float rcp_v = 1.f, float eps = 1e-5f)
{
    constexpr int PDL = 0, FUSE = 0, EX = 0, MODE = 0, PFL2 = 0, ABL = 0, FQ = CORE ? 0 : 1, PBF = 1;
    constexpr int NPT = 128 * NPW;               // producer threads
    constexpr int NWP = 4 * NPW;                 // producer warps
    constexpr int VP = (128 + 4 * NWP - 1) / (4 * NWP);   // cp.async passes per tile (4 rows per warp per pass; K + V)
    const int tid = threadIdx.x;
    const int c = blockIdx.x, G = gridDim.x;
    const int LG = L * 8;

    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned vimg_base = sbase + NST * STG2;      // 2 bufs x 2 heads x 9KB (72-row V^T images)
    const unsigned mb = vimg_base + 2 * 2 * VIMG9;
    const unsigned mfull = mb, mempty = mb + NST * 8;
    // tile prefix over the batch [B + 1]
    int* sP = reinterpret_cast<int*>(smem + NST * STG2 + 4 * VIMG9 + 2 * NST * 8 + 64);
    if (tid < NST) {
        mbar_init(mfull + tid * 8, NPT);        // every producer's cp.async noinc
        mbar_init(mempty + tid * 8, 256);       // both consumer WGs
    }
    if (tid < 256) {                             // ones row (64) + zero rows (65-71) of all 4 V^T images
        const int img = tid >> 6, o = (tid & 63) * 16;
        const unsigned v = o < 128 ? 0x38383838u : 0u;
        *reinterpret_cast<uint4*>(smem + NST * STG2 + img * VIMG9 + 8192 + o) = make_uint4(v, v, v, v);
        fence_proxy_async();
    }
    // one producer warp: tiles per request from the device-side lengths -> prefix
    if (tid >= 256 && tid < 288) {
        const int ln = tid & 31;
        int run = 0;
#pragma unroll 1
        for (int cb = 0; cb < B; cb += 32) {
            const int bb = cb + ln;
            int tl = 0;
            if (bb < B) { const int sb = lens[bb]; tl = (sb + L - (window ? max(0, sb - window + 1) : 0) + 127) >> 7; }
            int x = tl;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (ln >= o) x += y; }
            if (bb < B) sP[bb + 1] = run + x;
            run += __shfl_sync(0xffffffffu, x, 31);
        }
        if (ln == 0) sP[0] = 0;
    }
    fence_barrier_init();
    __syncthreads();
    const int T = sP[B];
    const int Ge = min(G, T);
    if (c >= Ge) return;                         // T < G: no tiles here
    // virtual map: request b = [V(b), V(b + 1)), V(b) = sP[b] + bw b: bw setup units (no tile; a piece start costs
    // about bw tiles of
    // consumer time) then its tiles; CTA c owns virtual [c W / Ge, (c + 1) W / Ge), W = T + bw B
    const int bw = spl;
    const int W = T + bw * B;
    auto VV = [&](int bb) { return sP[bb] + bw * bb; };
    auto cof = [&](int v) { return (int)(((long long)(v + 1) * Ge - 1) / W); };   // the CTA holding virtual unit v
    const int v0 = (int)(((long long)c * W) / Ge), v1 = (int)(((long long)(c + 1) * W) / Ge);
    int b0, tbs = 0, ntl = 0;
    {
        int lo_ = 0, hi_ = B - 1;                // largest b with V(b) <= v0
        while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (VV(mid) <= v0) lo_ = mid; else hi_ = mid - 1; }
        int bf = -1;
        for (int bb = lo_; bb < B && VV(bb) + bw < v1; bb++) {
            const int r0 = VV(bb) + bw, x0 = max(v0, r0), x1 = min(v1, VV(bb + 1));
            if (x1 > x0) { if (bf < 0) { bf = bb; tbs = x0 - r0; } ntl += x1 - x0; }
        }
        b0 = bf;
    }
    if (ntl == 0) return;                        // only setup units here

    // ---------- producer: K and V rows by cp.async, the CTA's tiles back to back
    if (tid >= 256) {
        if (NPW == 1) asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");
        if (NPW >= 2 && NPW <= 4) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (NPW >= 5) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        const int ptid = tid - 256;
        const int pw = ptid >> 5, pl = ptid & 31;
        const int vsub = pl >> 3, vch = pl & 7;     // 4 rows per instruction, 8 lanes per row
        // q rows of the later pieces (their q build follows a drain) + gate rows of every piece (fold) -> L2
        if (!CORE && ptid < 32 * L) {
            const int isg = ptid >= 16 * L, tq = (isg ? ptid - 16 * L : ptid) >> 4, ln_ = ptid & 15;
#pragma unroll 1
            for (int pb = isg ? b0 : b0 + 1; pb < B && VV(pb) + bw < v1; pb++)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + ((long)pb * L + tq) * qkv_stride + (isg
                        ? gate_col0 : 0) + ln_ * 64));
        }
        int pvs[PF][VP];
        int sb = b0, st_ = tbs, snt = sP[b0 + 1] - sP[b0];                // stage cursor (request, tile of it)
        int sseq = lens[b0], sbs = window ? max(0, sseq - window + 1) : 0;
        int fb = sb, ft = st_, fnt = snt, fseq = sseq, fbase = sbs;        // fetch cursor (runs PF tiles ahead)
        const int* fprow = pt + (long)fb * maxP;
        auto fetch = [&](int (&pv)[VP]) {
            const int p0 = fbase + ft * 128;
            const int last = fseq + L - 1 - p0;       // >= 0: every tile holds a valid row
#pragma unroll
            for (int i = 0; i < VP; i++) {
                const int r = i * 4 * NWP + pw * 4 + vsub;
                if (r < 128) pv[i] = fprow[p0 + min(r, last)];
            }
            if (++ft == fnt) {
                ++fb; ft = 0;
                if (fb < B) { fnt = sP[fb + 1] - sP[fb]; fseq = lens[fb]; fbase = window ? max(0, fseq - window + 1)
                        : 0; fprow = pt + (long)fb * maxP; }
            }
        };
        auto stage = [&](int kt, const int (&pv)[VP]) {
            const int sl = kt % NST;
            const int round = kt / NST;
            if (round > 0) mbar_wait(mempty + sl * 8, (round - 1) & 1);
            if (MODE == 2) {
                mbar_arrive(mfull + sl * 8);
            } else {
                const unsigned st = sbase + sl * STG2;
#pragma unroll
                for (int i = 0; i < VP; i++) {
                    const int r = i * 4 * NWP + pw * 4 + vsub;
                    if (r < 128) {
                        const long src = (long)pv[i] * 128 + vch * 16;
                        cpa16(st + r * 128 + ((vch ^ (r & 7)) << 4), kc_ + src);
                        cpa16(st + KIMG + r * 128 + ((vch ^ ((r >> 4) & 7)) << 4), vc_ + src);
                    }
                }
                cpa_mbar_arrive_noinc(mfull + sl * 8);
            }
        };
#pragma unroll
        for (int u = 0; u < PF; u++) {
#pragma unroll
            for (int i = 0; i < VP; i++) pvs[u][i] = 0;
            if (u < ntl) fetch(pvs[u]);
        }
        bool nrdone = false;
        // unit = (token, k|v, kv head): 8 lanes x 8 dims; k RMSNorm / scale -> e4m3 -> cache
        auto newrows = [&](int nrb) {
            const int nu = ptid >> 3, nd0 = (ptid & 7) * 8;
            const int ntok = nu >> 2, nisv = (nu >> 1) & 1, nkh = nu & 1;
            const bool act = nu < 4 * L;
            float x[8];
            if (act) {
                const uint4 raw = *reinterpret_cast<const uint4*>(qkv + ((long)nrb * L + ntok) * qkv_stride
                                                                  + (16 + 2 * nisv + nkh) * 64 + nd0);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int i = 0; i < 4; i++) { x[2 * i] = __bfloat162float(p2[i].x); x[2 * i
                        + 1] = __bfloat162float(p2[i].y); }
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) x[i] = 0.f;
            }
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) ss += x[i] * x[i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            const float sc = nisv ? rcp_v : rsqrtf(ss * (1.0f / 64) + eps) * rcp_k;
            if (act) {
                uint2 q8v;
                q8v.x = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[0] * sc, x[1] * sc), __NV_SATFINITE, __NV_E4M3)
                      | ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[2] * sc, x[3] * sc), __NV_SATFINITE,
                              __NV_E4M3) << 16);
                q8v.y = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[4] * sc, x[5] * sc), __NV_SATFINITE, __NV_E4M3)
                      | ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[6] * sc, x[7] * sc), __NV_SATFINITE,
                              __NV_E4M3) << 16);
                unsigned char* dst = const_cast<unsigned char*>(nisv ? vc_ : kc_) + cache_loc[(long)nrb * L
                        + ntok] * 128 + nkh * 64 + nd0;
                *reinterpret_cast<uint2*>(dst) = q8v;
            }
            __threadfence();
            // every producer thread: rows in L2 before staging
            asm volatile("bar.sync 8, %0;" :: "r"(NPT) : "memory");
        };
        for (int kt0 = 0; kt0 < ntl; kt0 += PF) {
#pragma unroll
            for (int u = 0; u < PF; u++) {
                const int kt = kt0 + u;
                if (kt < ntl) {
                    // this piece holds new positions
                    if (!CORE && !nrdone && sbs + st_ * 128 + 127 >= sseq) { newrows(sb); nrdone = true; }
                    stage(kt, pvs[u]);
                    if (kt + PF < ntl) fetch(pvs[u]);
                    if (++st_ == snt) {
                        ++sb; st_ = 0; nrdone = false;
                        if (sb < B) { snt = sP[sb + 1] - sP[sb]; sseq = lens[sb]; sbs = window ? max(0, sseq - window
                                + 1) : 0; }
                    }
                }
            }
        }
        return;
    }

    // ---------- consumer warpgroups (WG w = kv head w)
    if (NPW == 1) asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
    if (NPW == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 200;" ::: "memory");
    if (NPW == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 176;" ::: "memory");
    if (NPW == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    if (NPW == 5) asm volatile("setmaxnreg.inc.sync.aligned.u32 168;" ::: "memory");
    if (NPW == 6) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    const int wg = tid >> 7;
    const int wiw = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;
    const int t128 = tid & 127;
    const int kcv = t128 & 7;                            // 16-key group: lanes 0-7 of each octet
    const int d0 = 16 * (t128 >> 5) + 4 * ((t128 >> 3) & 3);   // 4-dim window
    const int cbyte = 64 * wg + d0;

    const float qk2f = k_scale[0] * smqk_log2e;
    const int tok0 = 2 * wiw;
    int gb = 0;                                  // ring position (CTA-local tile index) of the piece's first tile
#pragma unroll 1
    // pieces: the requests with tiles in [v0, v1)
    for (int b = b0, tb0 = tbs; b < B && VV(b) + bw < v1; b++, tb0 = 0) {
    const int tb1 = min(v1, VV(b + 1)) - (VV(b) + bw);
    if (tb1 <= tb0) continue;
    const int nst_total = tb1 - tb0;
    const int seqb = lens[b];
    const int tot = seqb + L;
    const int base = window ? max(0, seqb - window + 1) : 0;   // first position token 0 sees
    const int lo = base + tb0 * 128;
    const int hi = min(tot, base + tb1 * 128);
    unsigned qf[8];
    if constexpr (FQ) {   // dims 16 c4 + 4t .. +3 (c4 = 2 sl2 + hi) of q head 8 wg + h, tokens tok0, tok0 + 1
        float x[2][16];
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const __nv_bfloat16* qp = qkv + ((long)b * L + tok) * qkv_stride + (wg * 8 + h) * 64 + 4 * t;
#pragma unroll
            for (int c4 = 0; c4 < 4; c4++) {
                uint2 raw = make_uint2(0u, 0u);
                if (tok < L) raw = *reinterpret_cast<const uint2*>(qp + 16 * c4);
                const __nv_bfloat162 u0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
                const __nv_bfloat162 u1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
                x[rr][4 * c4 + 0] = __bfloat162float(u0.x); x[rr][4 * c4 + 1] = __bfloat162float(u0.y);
                x[rr][4 * c4 + 2] = __bfloat162float(u1.x); x[rr][4 * c4 + 3] = __bfloat162float(u1.y);
            }
        }
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) ss += x[rr][i] * x[rr][i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float rn = rsqrtf(ss * (1.0f / 64) + eps);
#pragma unroll
            for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
                for (int hi2 = 0; hi2 < 2; hi2++) {
                    const int c4 = 2 * sl2 + hi2;
                    qf[4 * sl2 + rr + 2 * hi2] =
                        (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[rr][4 * c4] * rn, x[rr][4 * c4 + 1] * rn),
                                __NV_SATFINITE, __NV_E4M3)
                        | ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[rr][4 * c4 + 2] * rn, x[rr][4 * c4
                                + 3] * rn), __NV_SATFINITE, __NV_E4M3) << 16);
                }
        }
    } else {
#pragma unroll
    for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const unsigned char* qp = q8 + (((long)b * L + tok) * 16 + wg * 8 + h) * 64
                                    + sl2 * 32 + 4 * t;
            qf[4 * sl2 + rr]     = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
            qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
        }
    }

    float m[2] = {M_INIT, M_INIT}, al[2];
    __half2 kc[2] = {__float2half2_rn(-60000.0f), __float2half2_rn(-60000.0f)};
    const __half2 qk8h2 = __float2half2_rn(8.0f * qk2f);
    float acc[36];
#pragma unroll
    for (int i = 0; i < 36; i++) acc[i] = 0.f;
    float alc[2] = {1.f, 1.f};   // serving: lazy rescales since the last fold (rows A, B)
    bool fl = false;
    float* const fsm = reinterpret_cast<float*>(smem + (NST * STG2 + 4 * VIMG9 + 2 * NST * 8 + 64 + ((4 * (B + 1)
            + 15) & ~15))) + wg * 128 + t128;
    unsigned sv[32] = {}, pk[16] = {};

    const int vA = min(hi - 1, seqb + tok0);
    const int vB = min(hi - 1, seqb + tok0 + 1);
    const int wA = window ? (seqb + tok0 - window + 1) : -0x40000000;      // sliding lower bounds
    const int wB = window ? (seqb + tok0 + 2 - window) : -0x40000000;
    if (nst_total > 0) {   // FA3 order (prefill owner's fmha4): nothing pending across a back edge or branch merge
        unsigned voff[16], vsto[4];
#pragma unroll
        for (int ww = 0; ww < 4; ww++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int lamb = kcv * 16 + ww * 4;
                const int kk = ((lamb + q) & ~31) | pi_lane((lamb + q) & 31);
                voff[4 * ww + q] = KIMG + kk * 128 + ((((cbyte >> 4) ^ ((kk >> 4) & 7)) << 4) | (cbyte & 15));
            }
#pragma unroll
        for (int rr = 0; rr < 4; rr++) vsto[rr] = (d0 + rr) * 128 + ((kcv ^ ((d0 + rr) & 7)) << 4);
        fence_ubank(voff);
        fence_ubank(vsto);
        const unsigned long long dq0 = make_desc_sw128(sbase + 64 * wg);
        const unsigned long long dv0 = make_desc_sw128(vimg_base + wg * VIMG9);
        auto qk_issue = [&](unsigned (&s_)[32], int kt) {
            if (ABL & 64) return;
            const unsigned long long dq = dq0 + (unsigned long long)(((gb + kt) % NST) * (STG2 >> 4));
            wgmma_fence();
            wgmma_qkw(s_, qf, dq);
            wgmma_qk<1>(s_, qf + 4, dq + 2);
            wgmma_commit();
        };
        auto pv_issue = [&](int kt) {
            if (ABL & 4) return;
            const unsigned long long dv = dv0 + (unsigned long long)(((gb + kt) & 1) * (2 * VIMG9 >> 4));
            fence_fbank(acc);
            fence_ubank(pk);
            wgmma_fence();
#pragma unroll
            for (int js = 0; js < 4; js++) wgmma_pv72(acc, pk + 4 * js, dv + 2 * js);
            wgmma_commit();
        };
        auto vtrans = [&](int kt) {   // own V half of tile kt: raw (SW128) -> V^T image (gb + kt) & 1
            if (ABL & 1) {
                if (!(ABL & 4096)) fence_proxy_async();
                if (!(ABL & 8192)) asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
                return;
            }
            const char* rb = smem + ((gb + kt) % NST) * STG2;
            unsigned w[4][4];
#pragma unroll
            for (int ww = 0; ww < 4; ww++) {
                unsigned lv[4];
#pragma unroll
                for (int q = 0; q < 4; q++) lv[q] = *reinterpret_cast<const unsigned*>(rb + voff[4 * ww + q]);
                const unsigned t0 = prmt(lv[0], lv[1], 0x5140);
                const unsigned t1 = prmt(lv[0], lv[1], 0x7362);
                const unsigned t2 = prmt(lv[2], lv[3], 0x5140);
                const unsigned t3 = prmt(lv[2], lv[3], 0x7362);
                w[ww][0] = prmt(t0, t2, 0x5410);
                w[ww][1] = prmt(t0, t2, 0x7632);
                w[ww][2] = prmt(t1, t3, 0x5410);
                w[ww][3] = prmt(t1, t3, 0x7632);
            }
            char* vimg = smem + NST * STG2 + (((gb + kt) & 1) * 2 + wg) * VIMG9;
#pragma unroll
            for (int rr = 0; rr < 4; rr++)
                *reinterpret_cast<uint4*>(vimg + vsto[rr]) = make_uint4(w[0][rr], w[1][rr], w[2][rr], w[3][rr]);
            fence_proxy_async();
            asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
        };
        bool resc = false;
        auto sm_a = [&](unsigned (&s_)[32], int kt) {   // mask, max, lazy reference, e4m3 codes in place
            const int p0 = lo + kt * 128;
            const int limA = vA - p0, limB = vB - p0;
            const int lowA = wA - p0, lowB = wB - p0;
            const int diag = (limA < 127) | (limB < 127);
            const int wdiag = (lowA > 0) | (lowB > 0);
            if (wdiag) mask_lohi(s_, limA, limB, lowA, lowB, t);
            resc = softmax_sch_a(s_, m, al, kc, qk2f, qk8h2, diag & !wdiag, limA, limB, t);
        };
        auto sm_b = [&](unsigned (&s_)[32]) {   // after PV(kt-1): rescale acc, pack the codes as the next A operand
            if (resc) {
#pragma unroll
                for (int j = 0; j < 9; j++) {
                    acc[4 * j]     *= al[0]; acc[4 * j + 1] *= al[0];
                    acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
                    if (j < 1) { alc[0] *= al[0]; alc[1] *= al[1]; }
                }
            }
#pragma unroll
            for (int js = 0; js < 4; js++) {
                pk[4 * js]     = prmt(s_[8 * js],     s_[8 * js + 2], 0x6420);
                pk[4 * js + 1] = prmt(s_[8 * js + 1], s_[8 * js + 3], 0x6420);
                pk[4 * js + 2] = prmt(s_[8 * js + 4], s_[8 * js + 6], 0x6420);
                pk[4 * js + 3] = prmt(s_[8 * js + 5], s_[8 * js + 7], 0x6420);
            }
        };
        const bool live = !DEC || tok0 < L;      // DEC (q_len 1): a warp whose 16 q rows are all tokens >= L skips
        {   // kt = 0                               // the softmax (its P stays 0)
            unsigned s0[32];
            mbar_wait(mfull + (gb % NST) * 8, (gb / NST) & 1);
            fence_proxy_async();                    // K landed by cp.async (generic proxy) -> wgmma reads
            qk_issue(s0, 0);
            vtrans(0);
            wgmma_wait<0>();
            fence_ubank(s0);
            mbar_arrive(mempty + (gb % NST) * 8);
            if (live) {
                sm_a(s0, 0);
                sm_b(s0);
            }
        }
        if (RR && nst_total > 1 && wg == 1) asm volatile("bar.arrive 6, 256;" ::: "memory");   // WG0 issues first
        for (int kt = 1; kt < nst_total; kt++) {
            const int sl_ = (gb + kt) % NST;
            unsigned s1[32];
            mbar_wait(mfull + sl_ * 8, ((gb + kt) / NST) & 1);
            if (!(ABL & 8)) fence_proxy_async();
            if (RR) asm volatile("bar.sync %0, 256;" :: "r"(6 + wg) : "memory");
            qk_issue(s1, kt);
            if ((kt & 15) == 0) {   // serving: fp32 fold, the wgmma accumulator restarts at 0
#pragma unroll
                for (int i = 0; i < 36; i++) {
                    float* const p_ = fsm + i * 256;
                    *p_ = fl ? fmaf(*p_, alc[(i >> 1) & 1], acc[i]) : acc[i];
                    acc[i] = 0.f;
                }
                alc[0] = 1.f; alc[1] = 1.f; fl = true;
            }
            pv_issue(kt - 1);
            if (RR) asm volatile("bar.arrive %0, 256;" :: "r"(6 + (wg ^ 1)) : "memory");
            vtrans(kt);
            wgmma_wait<1>();
            fence_ubank(s1);
            mbar_arrive(mempty + sl_ * 8);          // K read, raw V transposed
            if (live && !(ABL & 2)) sm_a(s1, kt);
            fence_ubank(s1);                        // codes done before the PV(kt-1) wait (overlap the PV wgmma)
            wgmma_wait<0>();
            fence_fbank(acc);
            fence_ubank(pk);
            if (live && !(ABL & 2)) sm_b(s1);
        }
        if (RR && nst_total > 1 && wg == 0) asm volatile("bar.sync 6, 256;" ::: "memory");   // WG1's last arrive
        pv_issue(nst_total - 1);
        wgmma_wait<0>();
        if (fl) {
#pragma unroll
            for (int i = 0; i < 36; i++) acc[i] = fmaf(fsm[i * 256], alc[(i >> 1) & 1], acc[i]);
        }
    }
    fence_ubank(pk);
    fence_fbank(acc);
    // attn-engine bal: this piece's bf16 O partial -> slot c + b (staged in this WG's idle V^T image), then arrive on
    // (b, kv head)
    {
        const long pbase = ((long)(c + b) * 2 + wg) * LG;
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            if (tok >= L) continue;
            const long row = pbase + tok * 8 + h;
            if (t == 0) {
                ws_m[row] = m[rr];
                ws_l[row] = acc[32 + 2 * rr];
            }
            float* op = ws_acc + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++)
                *reinterpret_cast<float2*>(op + 8 * j) = make_float2(acc[4 * j + 2 * rr], acc[4 * j + 2 * rr + 1]);
        }
    }
    gb += nst_total;
    }   // pieces
    asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");   // every partial + m / l store of this WG issued
    if (t128 == 0) {   // one release for all pieces, then the per-request arrivals (+1, last piece + 256 - n_b + 1)
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll 1
        for (int ab = b0; ab < B && VV(ab) + bw < v1; ab++) {
            if (min(v1, VV(ab + 1)) <= max(v0, VV(ab) + bw)) continue;   // no tiles of ab here
            const int cf = cof(VV(ab) + bw), cl = cof(VV(ab + 1) - 1);
            const unsigned inc = c == cl ? (unsigned)(256 - (cl - cf + 1) + 1) : 1u;
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(tickets + ab * 2 + wg), "r"(inc) : "memory");
        }
    }
    const float vsc = v_scale[0];
#pragma unroll 1
    // fold: the interior pieces of each request (1-piece CTAs) fold its rows
    for (int fb = b0; fb < B && VV(fb) + bw < v1; fb++) {
        if (min(v1, VV(fb + 1)) <= max(v0, VV(fb) + bw)) continue;
        const int cf = cof(VV(fb) + bw), cl = cof(VV(fb + 1) - 1);
        const int nb = cl - cf + 1, j = c - cf;
        const int jlo = nb >= 3 ? 1 : 0, jhi = nb >= 3 ? nb - 2 : nb - 1;
        if (j < jlo || j > jhi) continue;
        eng_bal_fold<CORE>(tickets + fb * 2 + wg, ws_acc, ws_m, ws_l, qkv, qkv_stride, gate_col0, out, vsc, eps, fb,
                wg, j - jlo, jhi - jlo + 1, nb,
                     ((long)(cf + fb) * 2 + wg) * LG, L, t128);
    }
}

template <int NST, int PF = 2, int NPW = 4, int RR = 1, int CORE = 0>
static void launch_ct14b(int G, cudaStream_t stream,
                         const unsigned char* vcp, const unsigned char* kcp, const int* pt, const int* lens,
                         float* wa, float* wm, float* wl, const float* ks, float smqk, int B, int L, int maxP,
                                 int window, int bw,
                         const __nv_bfloat16* qkv, int qkv_stride, const long long* cache_loc, float rcp_k,
                                 float rcp_v, float eps,
                         __nv_bfloat16* out, int* tick, const float* vs, const unsigned char* q8 = nullptr) {
    auto f0 = wst_ct14b<NST, PF, NPW, RR, 0, CORE>;
    TORCH_CHECK(L > 1, "wst_attn_bal: q_len 1 is not built");
    // + the step-7 fold copy
    const int smem = NST * STG2 + 4 * VIMG9 + 2 * NST * 8 + 64 + ((4 * (B + 1) + 15) & ~15) + 36864;
    static int set = 0;
    if (smem > set) {
        cudaFuncSetAttribute(f0, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = smem;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)G, 1, 1);
    cfg.blockDim = dim3(256 + 128 * NPW, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    // the in-kernel merge waits on other CTAs: co-residency guaranteed (or an error)
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, f0, q8, vcp, pt, lens, wa, wm, wl, ks, smqk,
                                       B, L, maxP, bw, G, window, qkv, qkv_stride, (16 + 2 * 2) * 64, out, tick, vs,
                                               kcp, cache_loc,
                                       rcp_k, rcp_v, eps);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
// attn-engine bal: the fulls balanced over the batch (wst_ct14b, G co-resident CTAs, in-kernel merge)
void wst_attn_bal(torch::Tensor qkv, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                  torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor ws_acc, torch::Tensor ws_m,
                  torch::Tensor ws_l, torch::Tensor k_scale, double smqk_log2e, int64_t B, int64_t L, int64_t maxP,
                  int64_t G, int64_t window, int64_t bw, double rcp_k, double rcp_v, double eps,
                  torch::Tensor out, torch::Tensor tickets, torch::Tensor v_scale) {
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_ct14b<4, 2, 4, 1>((int)G, stream, reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
                             reinterpret_cast<const unsigned char*>(k_cache.data_ptr()), page_table.data_ptr<int>(),
                             seq_lens.data_ptr<int>(), reinterpret_cast<float*>(ws_acc.data_ptr()),
                                     ws_m.data_ptr<float>(),
                             ws_l.data_ptr<float>(), k_scale.data_ptr<float>(), (float)smqk_log2e, (int)B, (int)L,
                                     (int)maxP,
                             (int)window, (int)bw, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                                     (int)qkv.stride(0),
                             reinterpret_cast<const long long*>(cache_loc.data_ptr()), (float)rcp_k, (float)rcp_v,
                                     (float)eps,
                             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), tickets.data_ptr<int>(),
                                     v_scale.data_ptr<float>());
}
"""

# batch 9 .. 31 (scored: 16), q_len 8, 16 / 2 heads of 64, page size 1, full layer
zhw_SHAPES = ["verify 16|full"]
zhw_DETERMINISTIC = True  # the last arriver folds the pieces in a fixed order
zhw_NAME = "attn_verify_full_wst_ct14b"  # the extension (load_inline name)
zhw_BATCHES = (9, 31)  # the verify batches prepare admits (dispatch.BAND_TABLE routes them)
zhw_BW = 3  # setup weight of a request start, in tiles
zhw_DECL = (
    "void wst_attn_bal(torch::Tensor qkv, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, "
    "torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor ws_acc, torch::Tensor ws_m, torch::Tensor ws_l, "
    "torch::Tensor k_scale, double smqk_log2e, int64_t B, int64_t L, int64_t maxP, int64_t G, int64_t window, "
    "int64_t bw, double rcp_k, double rcp_v, double eps, torch::Tensor out, torch::Tensor tickets, "
    "torch::Tensor v_scale);"
)


def zhw__load(name, defines=()):
    return load_inline(
        name,
        cpp_sources=zhw_DECL,
        cuda_sources=zhw_CUDA,
        functions=["wst_attn_bal"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def zhw_build(*, pdl=False, form="w"):
    """The extension, compiled (no GPU query); pdl: the PDL form `form` (module docstring)."""
    if pdl:
        raise ValueError("zhw: this file carries no PDL form")
    return zhw__load(zhw_NAME)


def zhw_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), the grid (one CTA per SM) and the scratch:
    FP32 partial rows (G + B) x 2 KV heads x 64 (token, head) rows and the per-(request, KV head) tickets (+256 per
    launch: never reset). Raises outside verify 9 .. 31 full."""
    if (
        not zhw_BATCHES[0] <= limits.batch <= zhw_BATCHES[1]
        or (limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size)
        != (8, 16, 2, 64, 1)
        or limits.window
    ):
        raise ValueError(f"zhw: {limits} is outside verify 9 .. 31 full")
    dev = limits.device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    n = (G + limits.batch) * 2 * 64
    return {
        "ext": zhw_build(pdl=pdl) if ext is None else ext,
        "G": G,
        "acc": torch.empty((n, 64), dtype=torch.float32, device=dev),
        "m": torch.empty((n,), dtype=torch.float32, device=dev),
        "l": torch.empty((n,), dtype=torch.float32, device=dev),
        "tickets": torch.zeros((2 * limits.batch,), dtype=torch.int32, device=dev),
    }


def zhw_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [B, 8, 1024]."""
    cfg = x["config"]
    B, L = cfg["batch"], 8
    pt = x["page_table"]
    rk = 1.0 / float(cfg["kv_scale"])
    state["ext"].wst_attn_bal(
        x["qkv"].view(B * L, -1),
        x["k_cache"].view(torch.uint8),
        x["v_cache"].view(torch.uint8),
        pt,
        x["seq_lens"],
        x["cache_loc"],
        state["acc"],
        state["m"],
        state["l"],
        x["k_scale"],
        float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E,
        B,
        L,
        pt.stride(0),
        state["G"],
        0,
        zhw_BW,
        rk,
        rk,
        1e-5,
        out.view(B * L, -1),
        state["tickets"],
        x["v_scale"],
    )
    return out


def zhw_kernel_fn(data, state):
    B = data["config"]["batch"]
    return zhw_run(state, data, torch.empty((B, 8, 16 * 64), dtype=torch.bfloat16, device=data["qkv"].device))


zhw = SimpleNamespace(DETERMINISTIC=zhw_DETERMINISTIC, SHAPES=zhw_SHAPES, build=zhw_build, kernel_fn=zhw_kernel_fn,
                      prepare=zhw_prepare, run=zhw_run)


# ==================================================================================================== dispatch
class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


class Limits(NamedTuple):
    """What a config admits, which a module's state is sized for: the config's shape fields, the page table's width
    (max pages per request), the RoPE base (its table lives in the state) and the device."""

    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    max_pages: int
    window: int
    rope_theta: float
    device: torch.device


def _fp8_paged_inputs(data):
    """The input layout every OKL kernel takes: FP8 caches, int32 page table / lengths, int64 cache rows, BF16 qkv,
    contiguous."""
    return (
        data["k_cache"].element_size() == 1
        and data["v_cache"].element_size() == 1
        and data["page_table"].dtype == torch.int32
        and data["seq_lens"].dtype == torch.int32
        and data["cache_loc"].dtype == torch.int64
        and data["qkv"].dtype == torch.bfloat16
        and data["qkv"].is_contiguous()
        and data["page_table"].is_contiguous()
        and data["k_cache"].is_contiguous()
        and data["v_cache"].is_contiguous()
    )


# ---------------------------------------------------------------------------------------------------- stock (SGLang)
# Configs outside the tuned layouts run the task's stock path, as baseline.py does (SGLang, Apache License 2.0):
# FusedQKNorm (+RoPE) -> store_cache -> FA3 flash_attn_with_kvcache -> rms_norm_gate. The ops are the baseline's own
# imports (always present where the baseline runs), imported at first use.
_STOCK = []


def _stock_ops():
    if not _STOCK:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
        from sglang.kernels.ops.kvcache.kvcache import store_cache
        from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
        from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate

        _STOCK.append((flash_attn_with_kvcache, store_cache, FusedQKNorm, rms_norm_gate, {}, {}))
    return _STOCK[0]


def _stock_run(cfg, data):
    fa, store_cache, FusedQKNorm, rms_norm_gate, norms, ropes = _stock_ops()
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    key = (hq, hkv, d)
    if key not in norms:
        norms[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=1e-5)
    if cfg["rope_theta"]:
        th = cfg["rope_theta"]
        if th not in ropes:
            inv_freq = 1.0 / (th ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
            freqs = torch.einsum("i,j -> ij", torch.arange(1 << 21, dtype=torch.float, device=device), inv_freq)
            ropes[th] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
        q, k = norms[key](qkv, data["positions"], ropes[th])
    else:
        q, k = norms[key](qkv)
    v = qkv[:, (hq + hkv) * d : (hq + 2 * hkv) * d]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(
        k.to(torch.float8_e4m3fn).view(torch.uint8),
        v.to(torch.float8_e4m3fn).view(torch.uint8),
        k_cache.view(-1, hkv * d).view(torch.uint8),
        v_cache.view(-1, hkv * d).view(torch.uint8),
        data["cache_loc"],
        reserved_skip_index=-1,
    )
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(
            k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
            v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv),
        )
    out = fa(
        q=q.view(tokens, hq, d).to(torch.float8_e4m3fn),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d :]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=1e-5, has_norm=True)
    return o.view(batch, length, hq * d)


# ---------------------------------------------------------------------------------------------------- batch bands
# (layer, q_len) -> rows (lo, hi, route), batches inclusive; a batch no row covers runs the SGLang stock path, as does a
# config outside the route's layout (its predicate below). Verify rows (q_len 8): measured on H200 at ~80K context,
# each route timed against the stock path at every serving batch (1-8, even to 32, odd for correctness); a row is kept
# where the route wins at every batch in two sweeps. Decode rows (q_len 1): the same method at the decode shapes.
BAND_TABLE = {
    ("full", 1): ((1, 1, "d1f"), (2, 32, "vj3")),
    ("full", 8): ((1, 1, "vjr"), (2, 8, "vj3"), (9, 31, "zhw"), (32, 32, "vj3")),
    ("sliding", 1): ((1, 1, "b1d"), (2, 32, "bds")),
    ("sliding", 8): ((1, 1, "b1h"), (2, 32, "vc")),
}


def _band_route(cfg):
    """The route BAND_TABLE names for this config's layer, q_len and batch, or None (the stock path)."""
    for lo, hi, route in BAND_TABLE.get(("sliding" if cfg["window"] else "full", cfg["q_len"]), ()):
        if lo <= cfg["batch"] <= hi:
            return route
    return None


# ---------------------------------------------------------------------------------------------------- route layouts
def _gqa_page1(cfg):
    """16 query / 2 KV heads of 64, page size 1: the layout every kernel module is built for"""
    return (
        cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and cfg["page_size"] == 1
    )


def _vj_ok(cfg, data):
    """vjeux: 32-bit page-table indexing"""
    return _gqa_page1(cfg) and data["page_table"].numel() < (1 << 31)


def _zhw_ok(cfg, data):
    """wst_ct14b: FP8 paged inputs with a unit-stride page table, 32-bit indexing"""
    return (
        _gqa_page1(cfg)
        and _fp8_paged_inputs(data)
        and data["page_table"].stride(1) == 1
        and data["page_table"].numel() < (1 << 31)
        and data["qkv"].numel() < (1 << 31)
        and hopper()
    )


# d1f takes page tables of more than this many NSDIV-slot splits; inherited from lee101 attention v45's routing
# (shorter tables took its other path, here the stock path), not re-measured
D1F_MIN_SPLITS = 18


def _d1f_ok(cfg, data):
    return (
        _gqa_page1(cfg)
        and _fp8_paged_inputs(data)
        and hopper()
        and (data["page_table"].shape[1] + NSDIV - 1) // NSDIV >= D1F_MIN_SPLITS
    )


def _sliding_ok(cfg, data):
    """the sliding-window kernels: a window of at most 2048 keys, FP8 paged inputs"""
    return _gqa_page1(cfg) and 0 < cfg["window"] <= 2048 and _fp8_paged_inputs(data) and hopper()


# a qkv row: 16 query, 2 key and 2 value heads of 64, then the 16 x 64 gate
QKV_WIDTH = (16 + 2 + 2) * 64 + 16 * 64


def _b1h_ok(cfg, data):
    return _sliding_ok(cfg, data) and data["cache_loc"].numel() == 8 and data["qkv"].numel() == 8 * QKV_WIDTH


def _vc_ok(cfg, data):
    B = cfg["batch"]
    return _sliding_ok(cfg, data) and data["cache_loc"].numel() == B * 8 and data["qkv"].numel() == B * 8 * QKV_WIDTH


def _routed(name, layout):
    """The predicate of route `name`: BAND_TABLE names it for the config, and the inputs fit its layout."""
    return lambda cfg, data: _band_route(cfg) == name and layout(cfg, data)


def _any(cfg, data):
    return True


# ---------------------------------------------------------------------------------------------------- dispatch
# config -> (route, module, variant, extension, predicate): the first route whose predicate holds serves the call; the
# stock row takes the rest. A module's SHAPES[variant] are the scored shapes its row serves; DETERMINISTIC (per variant
# where it differs) False = replays are not bitwise (FP32 atomic merges): the flattener derives ATOMIC_MERGE_SHAPES
# from both.
ROUTES = (
    ("vj3", vjeux, "vj3", "vj3", _routed("vj3", _vj_ok)),  # vjeux flat kernel
    ("zhw", zhw, None, "zhw", _routed("zhw", _zhw_ok)),  # wst_ct14b, stream-K over requests
    ("d1f", d1f, None, "d1f", _routed("d1f", _d1f_ok)),
    ("b1d", b1d, None, "b1d", _routed("b1d", _sliding_ok)),  # one 16-CTA cluster
    ("b1h", b1h, None, "b1h", _routed("b1h", _b1h_ok)),  # one 16-CTA cluster
    ("vc", vc, None, "vc", _routed("vc", _vc_ok)),  # okl_vcw to batch 16, okl_vc above
    ("bds", bds, None, "bds", _routed("bds", _sliding_ok)),  # clusters of key splits
    ("vjr", vjeux, "vjr", "vjr", _routed("vjr", _vj_ok)),  # vjeux per-request kernel (batch 1)
    ("stock", None, None, None, _any),  # every other config: the SGLang ops
)
# Not used by this file: the scored shapes whose module variant is not bitwise reproducible across replays
# (FP32 atomic merges), declared for replay checks that compare those outputs within a tolerance.
ATOMIC_MERGE_SHAPES = ['decode 16|full', 'decode 32|full', 'verify 32|full', 'verify 1|full']
# extension -> (module, build knobs): the 8 compiled extensions (vjeux: two, vj3 and vjr)
EXTENSIONS = {
    "vjr": (vjeux, {"variant": "vjr"}),
    "vj3": (vjeux, {"variant": "vj3"}),
    "bds": (bds, {}),
    "vc": (vc, {}),
    "b1d": (b1d, {}),
    "b1h": (b1h, {}),
    "d1f": (d1f, {}),
    "zhw": (zhw, {}),
}
_EXTS = {}  # extension -> the built extension
_STATES = {}  # (route, Limits) -> the module's state
# the gates' sanitizer driver appends to _PAR_DONE to skip the thread pool, which crashes compute-sanitizer at exit;
# each route then builds its extension at its first call
_PAR_DONE = []


def _ext():
    """Every extension, built at the first call (never first inside a graph capture), the nvcc runs overlapping."""
    if not _PAR_DONE:
        _PAR_DONE.append(True)
        import concurrent.futures as cf

        with cf.ThreadPoolExecutor(max_workers=len(EXTENSIONS)) as ex:
            futures = {k: ex.submit(m.build, **kw) for k, (m, kw) in EXTENSIONS.items()}
            for k, f in futures.items():
                _EXTS[k] = f.result()
    return _EXTS


def _state(name, module, variant, ext, cfg, data):
    """The route's state for this config's limits, prepared at their first call."""
    lim = Limits(
        cfg["batch"],
        cfg["q_len"],
        cfg["num_q_heads"],
        cfg["num_kv_heads"],
        cfg["head_dim"],
        cfg["page_size"],
        data["page_table"].shape[1],
        cfg["window"],
        cfg["rope_theta"],
        data["qkv"].device,
    )
    state = _STATES.get((name, lim))
    if state is None:
        exts = _ext()
        if ext not in exts:
            m, kw = EXTENSIONS[ext]
            exts[ext] = m.build(**kw)
        state = module.prepare(lim, ext=exts[ext], **({} if variant is None else {"variant": variant}))
        _STATES[(name, lim)] = state
    return state


def kernel_fn(data):
    cfg = data["config"]
    for name, module, variant, ext, ok in ROUTES:
        if ok(cfg, data):
            if module is None:
                return _stock_run(cfg, data)
            state = _state(name, module, variant, ext, cfg, data)
            return module.kernel_fn(data, state)
    raise ValueError("no route for config %r" % (cfg,))


