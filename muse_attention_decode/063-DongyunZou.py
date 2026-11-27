# okc: problem=muse_attention_decode
"""Muse Spark gated attention decode / verify: one CUDA kernel per call. q_len 1 runs the muse_attn kernels of
attn_decode_v16.cuh (muse_attn::q1 slide / split kernels on window layers and batch-1 full layers, q1::full_kernel on
full layers with batch >= 2); q_len 8 at batch 1 runs muse_attn::vb1::vb1_kernel (verify_b1_v1.cuh), q_len 8 at
batch >= 2 on sliding layers attn_verify::verify_kernel (verify/attn_verify_v9.cuh), q_len 8 at batch >= 2 on full
layers attn_r3::verify_r3_kernel (r3/attn_r3_verify.cuh). See the header comments in the CUDA source below.
Built from source in this file with torch.utils.cpp_extension.load_inline.

q_len 8 on sliding layers and batch-1 full layers (hq = 8 hkv, hkv even, power-of-two pages, plan supported) runs sv2 (attn agent,
round 5): FP8 wgmma QK / PV, E4M3 Q, P by the log2 fixed-point carrier (expcast) rounded to E4M3, row sums from a ones
row, the whole window resident per CTA, splits merged through L2 by a self-resetting counter. See SV_SRC.

Numerics (q_len 8, batch >= 2): queries RMS-normalized (and RoPE'd) in FP32 and rounded to Q = hi + lo, both FP8 E4M3;
cached keys and values stay FP8 E4M3 (QK and PV as FP8 wgmma, FP32 accumulation); scores and softmax in FP32 (exp2
units); P rounded to E4M3 for the PV MMA; the new cache entries rounded to E4M3 (RN, satfinite). q_len 8 at batch 1:
Q rounded to FP16, the FP8 E4M3 keys / values converted to FP16 in registers for mma.sync (FP32 accumulation), P in
FP16. q_len 8 on full layers at batch >= 2 (attn_r3): queries rounded once to FP8 E4M3; keys / values FP8 E4M3
(FP8 wgmma, FP32 accumulation); softmax in FP32 (exp2 units, lazy running max); P rounded to E4M3 by the hardware
convert from an f16 log2 carrier; the row sum is the sum of the same E4M3 P. q_len 1: see the header.
"""

import hashlib
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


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


CUDA_SRC = r"""
#define R3_DV 8
#ifndef R3_F16S
#define R3_F16S 1
#endif
// Muse Spark gated attention decode / verify on H200 (sm_90a): one kernel per call. attn_decode v16 (v15 with changes to the q_len 1 full-layer kernels only).
//
// q_len 1 (v10): two new kernels in namespace muse_attn::q1 (slide_kernel for window layers, full_kernel for full
// layers and many-request window layers); see the comment there. q_len 8 (and the q_len 1 fallback for > 2,112
// (request, pair) units): v9's attn_kernel<L>, unchanged, described below.
//
// Each CTA owns (request b, KV-head pair p, key split s) and both KV heads' 128-byte cache rows.
//   prep      q of the pair's 16 query heads x L tokens: RMSNorm (x qk_scale folded into the score scale),
//             interleaved RoPE on sliding layers, FP16 into smem. The CTA of the last split also builds the
//             block's L new keys / values (RMSNorm, RoPE, / scale, E4M3), stores them at cache_loc and keeps
//             them in an extra smem tile that it attends last (causal inside the block).
//   main      cp.async ring of S stages x 64 tokens (K and V rows, XOR-swizzled 16-byte chunks), FP8 -> FP16
//             by cvt.rn.f16x2.e4m3x2, QK and PV with mma.sync m16n8k16 (FP32 accumulate), online softmax in
//             exp2 units. Warps 0-3 serve KV head 0 of the pair, 4-7 head 1. L = 1: one m16 tile per head
//             (8 real rows), the 4 warps split each tile's keys. L = 8: four m16 tiles per head (64 rows),
//             one per warp, each warp sees every key.
//   combine   warps -> CTA partial in smem; the splits of a request run as clusters of CL <= 8 CTAs, which
//             merge their partials through DSMEM (CTA rank r takes rows r, r + CL, ...). With one cluster per
//             request that is final; otherwise each cluster's merged rows go to global and a last-arriver
//             ticket per request (__syncthreads + one atom.add.acq_rel.gpu; the last reads with ld.global.cg)
//             makes one CTA merge the cluster partials and apply the epilogue.
//   epilogue  a = O / l * v_scale; out = a * rsqrt(mean(a^2) + eps) * sigmoid(gate), BF16.
//
// Layout contract (raw pointers, no torch types): see AttnParams.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cooperative_groups.h>
#include <type_traits>

namespace muse_attn {

constexpr int D = 64;            // head dim
constexpr int G = 8;             // query heads per KV head
constexpr int TN = 64;           // tokens per pipeline stage
constexpr int NSTAGE = 4;        // ring depth
constexpr int NTHREADS = 256;    // 8 warps
constexpr int ROWB = 128;        // bytes of one token's K (or V) for a KV-head pair
constexpr int GROUP = 16;        // splits merged per first-level ticket
constexpr float LOG2E = 1.4426950408889634f;
constexpr float RMS_EPS = 1e-5f;

struct AttnParams {
  const __nv_bfloat16* qkv;   // [T, qkv_stride] per token: q (hq*64) | k (hkv*64) | v (hkv*64) | gate (hq*64)
  int qkv_stride;             // elements per token row (2304 under tp8)
  const int64_t* positions;   // [T] position of each new token (RoPE)
  const int64_t* cache_loc;   // [T] flat cache row of each new token
  const int32_t* page_table;  // [B, pt_stride] physical page per logical page
  int pt_stride;
  const int32_t* seq_lens;    // [B] cached tokens before the block
  uint8_t* k_cache;           // E4M3 [rows, hkv, 64], rows = pages * page_size
  uint8_t* v_cache;
  const float* k_scale;       // device scalars: key = e4m3 * k_scale
  const float* v_scale;
  __nv_bfloat16* out;         // [T, hq*64]
  int batch, q_len, hq, hkv, page_size, window;  // window 0 = full attention
  float rope_theta;           // 0 = no RoPE
  float qk_scale, sm_scale;   // 5.473, 1/8
  int nsplit;                 // splits per (request, pair): from attn_choose_nsplit
  int cluster;                // cluster size CL (0: none). The CL consecutive splits of a cluster merge through DSMEM;
                              // with nsplit > CL the per-cluster results meet in global memory (one ticket level).
                              // From attn_plan / attn_choose_cluster.
  float* ws;                  // workspace, attn_workspace_floats() floats
  int* tickets;               // attn_ticket_count() ints, zero before the first launch; left zero after each
  int pdl;                    // 1: issue seq_lens -> page indices -> first KV gathers before griddepcontrol.wait
                              //    (in a PDL chain they do not depend on the predecessor); 0: standalone order
  unsigned long long* probe;  // optional (nullptr): per-CTA stamps [cta][16]: %globaltimer x 8, clock64 x 8
  float inv_freq[D / 2];      // v10: 1 / rope_theta^(2i/64) (fp32, as the reference); attn_launch fills it from rope_theta
};

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define ATTN_STAMP(k)                                                                                    \
  do {                                                                                                   \
    if (p.probe != nullptr && threadIdx.x == 0)                                                          \
      p.probe[((size_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 + (k)] = gtimer(), \
      p.probe[((size_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 + 8 + (k)] = clock64(); \
  } while (0)

constexpr int MAX_CL = 8;        // portable cluster size
constexpr int MAX_CL_NP = 16;    // non-portable cluster size (sliding layers at small batch, when co-resident)
constexpr int SD = D + 4;        // smem row stride (floats) of partial O rows: 4-bank shift per row
__host__ __device__ constexpr int rows_of(int q_len) { return 2 * G * q_len; }   // real query rows per CTA
__host__ __device__ constexpr int ngroups_of(int nsplit) { return (nsplit + GROUP - 1) / GROUP; }
// tickets per request after the request-level one: the level-1 groups, or one per cluster rank (<= 16)
__host__ __device__ constexpr int ticket_slots(int nsplit) { return ngroups_of(nsplit) > 16 ? ngroups_of(nsplit) : 16; }

// Workspace (global mode, nsplit > 1): level-1 partials [B*npairs][nsplit] + level-2 [B*npairs][ngroups] slots
// of rows x 66 floats. Cluster mode needs none.
inline size_t attn_workspace_floats(int batch, int q_len, int hkv, int nsplit, int cluster) {
  // v10 q_len 1 plans (cluster encodings q1::MODE_FULL = 2000, q1::MODE_SLIDE = 1000 + CL)
  if (q_len == 1 && cluster >= 2000) return (size_t)(nsplit + batch * (hkv / 2)) * 16 * (D + 4) * 2;   // LL words
  if (q_len == 1 && cluster >= 1800) return (size_t)batch * (hkv / 2) * (cluster - 1800) * 16 * (D + 4);   // full split
  if (q_len == 1 && cluster >= 1700) return (size_t)batch * (hkv / 2) * (cluster - 1700) * 16 * (D + 4);   // pair partials
  if (q_len == 1 && cluster >= 1500) return (size_t)batch * hkv * (cluster - 1500) * G * (D + 4);   // split partials
  if (q_len == 1 && cluster >= 1000) return 0;
  if (cluster) {
    const int ncl = nsplit / cluster;
    return ncl > 1 ? (size_t)batch * (hkv / 2) * ncl * rows_of(q_len) * (D + 2) : 0;
  }
  if (nsplit <= 1) return 0;
  const int ng = ngroups_of(nsplit);
  return (size_t)batch * (hkv / 2) * rows_of(q_len) * (D + 2) * (nsplit + (ng > 1 ? ng : 0));
}
inline size_t attn_ticket_count(int batch, int hkv, int nsplit) {   // stride per request: 1 + max(groups, 16)
  return (size_t)batch * (hkv / 2) * (1 + ticket_slots(nsplit));
}

// Shape-only split count. Sliding layers (a short span): at most 8 splits, so that one cluster merges them;
// full layers: one wave at two CTAs per SM, at least two 64-token tiles per split, at most 256 splits.
inline int attn_choose_nsplit(int batch, int q_len, int hkv, int window, int max_kv, int num_sms) {
  const int span = window ? (window - 1) : max_kv;
  const int tiles = (span + TN - 1) / TN;
  const int bp = batch * (hkv / 2);
  int ns = (2 * num_sms) / bp;
  int max_ns = tiles / 2 > 1 ? tiles / 2 : 1;
  if (ns > max_ns) ns = max_ns;
  if (ns > GROUP * GROUP) ns = GROUP * GROUP;
  if (window && ns > MAX_CL) ns = MAX_CL;
  if (ns < 1) ns = 1;
  if (ns <= MAX_CL) { int pw = 1; while (pw * 2 <= ns) pw *= 2; ns = pw; }  // ROWS % nsplit == 0 for clusters
  return ns;
}


// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;  // src-size 0: zero-fill
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// Byte offset of (row, 16-byte chunk) in a tile of 128-byte rows, chunk XOR-swizzled by the row.
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }

__device__ __forceinline__ uint32_t fp8x2_to_f16x2(uint16_t x) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x), __NV_E4M3);
  return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Normalize one 64-dim head vector held as one pair per lane (dims 2*lane, 2*lane+1), optional RoPE.
__device__ __forceinline__ float2 norm_rope_pair(float2 x, int64_t pos, float theta) {
  float ss = warp_sum(x.x * x.x + x.y * x.y);
  float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
  x.x *= r;
  x.y *= r;
  if (theta != 0.0f) {
    int lane = threadIdx.x & 31;
    float inv_freq = 1.0f / powf(theta, (float)(2 * lane) / (float)D);
    float ang = (float)pos * inv_freq;
    float s, c;
    sincosf(ang, &s, &c);
    float e = x.x * c - x.y * s;
    float o = x.x * s + x.y * c;
    x.x = e;
    x.y = o;
  }
  return x;
}

__device__ __forceinline__ float2 norm_pair(float2 x) {
  float ss = warp_sum(x.x * x.x + x.y * x.y);
  float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
  return make_float2(x.x * r, x.y * r);
}
__device__ __forceinline__ float2 rope_pair(float2 x, float c, float s) {
  return make_float2(x.x * c - x.y * s, x.x * s + x.y * c);
}

// Ticket for cross-CTA hand-off (as CUTLASS's semaphore): every thread's stores, __syncthreads(), then one thread's
// acq_rel atomic: its release is cumulative over the CTA's stores ordered before it by the barrier; the last
// arriver's acquire, followed by __syncthreads(), orders its CTA's later loads (ld.global.cg) after all of them.
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* ptr, int v) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
  return old;
}

// Online-softmax state merge: (m, l, o) += (m2, l2, o2); exp2 units.
__device__ __forceinline__ void merge_state(float& m, float& l, float2& o, float m2, float l2, float2 o2) {
  float mn = fmaxf(m, m2);
  float a = exp2f(m - mn), b = exp2f(m2 - mn);
  l = l * a + l2 * b;
  o.x = o.x * a + o2.x * b;
  o.y = o.y * a + o2.y * b;
  m = mn;
}

// ---------------------------------------------------------------- the kernel
struct Smem {
  uint8_t ring[NSTAGE][TN * 2 * ROWB];     // per stage: K rows [TN][128] then V rows [TN][128] (E4M3)
  union {
    __half q[2][4 * 16][D];                // prep: per KV head of the pair, up to 64 query rows, FP16
    __half kv16[2][TN][2 * D];             // L=8 main loop: the current tile's K and V in FP16 (swizzled)
  } u;
  uint8_t new16[2][16 * ROWB];             // L=1: the new token's K / V rows (rows >= L zero), E4M3, swizzled
  float rx[16 * SD];                       // L=1 cluster mode: peers' partial rows pushed to their owner,
  float rxml[16 * 2];                      //   [source rank][owned row] (O rows of SD floats, then (m, l))
  unsigned long long rx_bar;               // L=1 cluster mode: completes when every peer's rows have arrived
  int last_flag;
};
// Shared memory requested when the grid fits one CTA per SM (more than two CTAs can share): see attn_smem_for.
constexpr size_t SMEM_ONE_PER_SM = 120 * 1024;
// FP16 tile: rows of 256 bytes (both KV heads), 16-byte chunk c of row r stored at chunk c ^ (r & 7).
__device__ __forceinline__ int swz16(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// Cluster push helpers (sm_90): remote async stores that complete_tx on the destination CTA's mbarrier.
__device__ __forceinline__ uint32_t mapa_u32(uint32_t local_addr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local_addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
                  "r"(__float_as_uint(v.w)), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async_v2(uint32_t raddr, float2 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
               :: "r"(raddr), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(rbar) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// The merge buffer aliases the ring after the main loop: [8 warps][16 rows][64] O + [8][16][2] (m, l).
static_assert(sizeof(float) * (8 * 16 * (SD + 2) + 16 * (SD + 2)) <= sizeof(uint8_t) * NSTAGE * TN * 2 * ROWB,
              "merge alias");

template <int L>
__global__ void __launch_bounds__(NTHREADS, 2) attn_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  constexpr int MT = (L == 1) ? 1 : 4;          // m16 tiles per KV head
  constexpr int KSPLIT = 4 / MT;                // warps sharing one m tile (split the keys)
  constexpr int KEYS_W = TN / KSPLIT;           // keys of a tile per warp
  constexpr int NT_S = KEYS_W / 8;              // n8 tiles of S per warp
  constexpr int KS_P = KEYS_W / 16;             // k16 steps of PV per warp
  constexpr int ROWS = rows_of(L);              // real rows per CTA (16 L)

  // PDL: let a dependent kernel (e.g. the o projection) launch now and prefetch its weights; it must
  // griddepcontrol.wait before reading our output. No effect without the programmatic-launch attribute.
  asm volatile("griddepcontrol.launch_dependents;");
  ATTN_STAMP(0);
  const int split = blockIdx.x, pair = blockIdx.y, b = blockIdx.z;
  const int nsplit = p.nsplit;
  // integer divisions by runtime values cost ~100+ cycles of dependent latency (I2F / MUFU.RCP / F2I chains): the
  // cluster size is a power of two and cluster-mode split counts are multiples of it, so use shifts and masks
  const int CLp = p.cluster ? p.cluster : 1;
  const int lcl = 31 - __clz(CLp);                  // log2(cluster size)
  const bool ns_pow2 = (nsplit & (nsplit - 1)) == 0;
  const int lns = 31 - __clz(nsplit);
  const int npairs = p.hkv / 2;
  const int bp = b * npairs + pair;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int hp = warp >> 2;                     // KV head within the pair
  const int wsub = warp & 3;                    // m tile (L=8) or key part (L=1)
  const int kvh0 = pair * 2;                    // first KV head of the pair
  const int row_stride = p.hkv * D;             // bytes per cache row (all KV heads)

  const int seq = p.seq_lens[b];
  const int base = p.window ? max(0, seq - (p.window - 1)) : 0;
  const int span = seq - base;
  const int tiles_b = (span + TN - 1) / TN;
  const int tps = ns_pow2 ? ((tiles_b + nsplit - 1) >> lns) : (tiles_b + nsplit - 1) / nsplit;
  const int t_begin = min(split * tps, tiles_b);
  const int t_end = min(t_begin + tps, tiles_b);
  const int ntile = t_end - t_begin;
  const bool owns_new = (split == nsplit - 1);
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float score_scale = p.qk_scale * p.sm_scale * LOG2E * kscale;

  // ---- KV gather setup: thread -> token tid/4 of a tile, chunks 2*(tid%4), +1 of K and of V
  const int g_tok = tid >> 2, g_ch = (tid & 3) * 2;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  const int pshift = 31 - __clz(p.page_size);   // page size is a power of two
  // physical page of this thread's token in `tile` (-1 past the chunk); loaded NSTAGE tiles before use
  auto page_of = [&](int tile) -> int {
    int pos = base + tile * TN + g_tok;
    if (tile >= t_end || pos >= seq) return -1;
    return __ldg(pt + (pos >> pshift));
  };
  const uint32_t ring0 = smem_u32(sm.ring[0]);
  const uint32_t soff0 = swz(g_tok, g_ch), soff1 = swz(g_tok, g_ch + 1);   // this thread's chunks, every stage
  const int pmask = p.page_size - 1;
  const uint8_t* kbase = p.k_cache + kvh0 * D + g_ch * 16;
  const uint8_t* vbase = p.v_cache + kvh0 * D + g_ch * 16;
  auto issue = [&](int tile, int stage, int pg) {
    const bool v = pg >= 0;
    const size_t row = v ? (((size_t)pg << pshift) + ((base + tile * TN + g_tok) & pmask)) : 0;
    const uint8_t* ks = kbase + row * row_stride;
    const uint8_t* vs = vbase + row * row_stride;
    const uint32_t dk = ring0 + stage * (TN * 2 * ROWB), dv = dk + TN * ROWB;
    cp_async16(dk + soff0, ks, v);
    cp_async16(dk + soff1, ks + 16, v);
    cp_async16(dv + soff0, vs, v);
    cp_async16(dv + soff1, vs + 16, v);
  };

  // page indices of the first 2*NSTAGE-1 tiles: loads only; the prep math below overlaps their latency
  int p0[NSTAGE - 1], pr[NSTAGE];   // pr: pages of tiles i+NSTAGE-1 .. i+2*NSTAGE-2 at loop iteration i
#pragma unroll
  for (int s2 = 0; s2 < NSTAGE - 1; ++s2) p0[s2] = page_of(t_begin + s2);
#pragma unroll
  for (int k = 0; k < NSTAGE; ++k) pr[k] = page_of(t_begin + NSTAGE - 1 + k);
  auto issue_first = [&]() {  // the gathers of the first NSTAGE-1 tiles
#pragma unroll
    for (int s2 = 0; s2 < NSTAGE - 1; ++s2) {
      if (s2 < ntile) issue(t_begin + s2, s2, p0[s2]);
      cp_async_commit();
    }
  };
  // PDL: seq_lens, the page table and the cached KV rows are step metadata / earlier steps' data, not the
  // predecessor's output: with p.pdl the first gathers start before the wait. qkv is read only after it.
  if (p.pdl) issue_first();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // ---- prep loads (independent of seq_lens)
  constexpr int NV = 2 * G * L / 8;             // q vectors per warp: v = warp + 8k
  constexpr int NKV = (2 * L + 7) / 8;          // new (token, KV head) vectors per warp: v = warp + 8k
  const bool rope = p.rope_theta != 0.0f;
  float2 xq[NV], xk[NKV], xv[NKV];
  int64_t posl[L];
#pragma unroll
  for (int t = 0; t < L; ++t) posl[t] = p.positions[b * L + t];
  // the new tokens' cache rows (last split): loaded now, not in the prep math (a DRAM trip on its critical path)
  int64_t locl[NKV];
#pragma unroll
  for (int k = 0; k < NKV; ++k) {
    const int v = warp + 8 * k;
    locl[k] = (owns_new && v < 2 * L) ? p.cache_loc[b * L + v / 2] : 0;
  }
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    const int v = warp + 8 * k, h2 = v / (G * L), rr = v % (G * L);
    const int qh = (kvh0 + h2) * G + rr % G, t = b * L + rr / G;
    xq[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)t * p.qkv_stride + qh * D + 2 * lane));
  }
#pragma unroll

  // the new token's k / v (last split only), issued with the q loads
  for (int k = 0; k < NKV; ++k) {
    const int v = warp + 8 * k;
    xk[k] = xv[k] = make_float2(0.f, 0.f);
    if (owns_new && v < 2 * L) {
      const int t = b * L + v / 2, kvh = kvh0 + v % 2;
      const __nv_bfloat16* row = p.qkv + (size_t)t * p.qkv_stride;
      xk[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + (p.hq + kvh) * D + 2 * lane));
      xv[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + (p.hq + p.hkv + kvh) * D + 2 * lane));
    }
  }
  // Start the gathers before the prep math so their latency overlaps it.
  // standalone: the gathers of the first tiles go out as soon as their page indices arrive (the qkv loads above
  // are already in flight), before the prep math
  if (!p.pdl) issue_first();
  // Gates. Cluster mode: each epilogue thread (item it = tid: row (it/8)*CL + rank, dims 8(it%8)..) loads its
  // 16 bytes now; global mode: the rows this CTA's position could finalize are prefetched to L2.
  const bool gate_pre = p.cluster && nsplit == p.cluster && ((ROWS * 8) >> lcl) <= NTHREADS;
  uint4 gpre = make_uint4(0, 0, 0, 0);
  if (gate_pre) {
    const int NIp = (ROWS * 8) >> lcl;              // items this CTA finalizes
    if (tid < (NIp < 32 ? 32 : NIp)) {
      const int itp = NIp < 32 ? (tid & (NIp - 1)) : tid;
      const int R = ((itp >> 3) << lcl) + (split & (CLp - 1)), c = itp & 7, h2 = R / (8 * L), rr = R % (8 * L);
      const int qh = (kvh0 + h2) * G + rr % G, t = b * L + rr / G;
      gpre = *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 8 * c);
    }
  } else {
    const int CLh = (nsplit < MAX_CL) ? nsplit : MAX_CL, rk = split % CLh;
    if (tid < ROWS / CLh) {
      const int R = tid * CLh + rk, h2 = R / (8 * L), rr = R % (8 * L);
      const int qh = (kvh0 + h2) * G + rr % G, t = b * L + rr / G;
      const void* gp = p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    }
  }
  // ---- prep math: RoPE angle per token (lane = rotation pair), then normalize / rotate / store
  float cs[L], sn[L];
  if (rope) {
    const float inv_freq = 1.0f / powf(p.rope_theta, (float)(2 * lane) / (float)D);
#pragma unroll
    for (int t = 0; t < L; ++t) sincosf((float)posl[t] * inv_freq, &sn[t], &cs[t]);
  }
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    const int v = warp + 8 * k, h2 = v / (G * L), rr = v % (G * L);
    float2 x = norm_pair(xq[k]);
    if (rope) x = rope_pair(x, cs[rr / G], sn[rr / G]);
    // FP16 query carries the whole score scale (5.473 / 8 * log2 e * k_scale): scores come out in exp2 units
    *reinterpret_cast<__half2*>(&sm.u.q[h2][rr][2 * lane]) = __floats2half2_rn(x.x * score_scale, x.y * score_scale);
  }
  if (L == 1) {  // padding rows 8..15 of each head's m tile
    for (int i = tid; i < 2 * 8 * D; i += NTHREADS) sm.u.q[i / (8 * D)][8 + (i / D) % 8][i % D] = __float2half(0.f);
  }
  __nv_fp8x2_storage_t nk8[NKV], nv8[NKV];      // the new rows (L=8: attended after the main loop)
  if (L == 1 && owns_new) {
    for (int i = tid; i < 2 * 16 * ROWB / 16; i += NTHREADS) {
      const int r = (i / 8) % 16;
      if (r >= L) reinterpret_cast<uint4*>(&sm.new16[0][0])[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (owns_new) {
    const float ik = 1.0f / kscale, iv = 1.0f / vscale;
#pragma unroll
    for (int k = 0; k < NKV; ++k) {
      const int v = warp + 8 * k;
      if (v < 2 * L) {
        const int tok = v / 2, h2 = v % 2, kvh = kvh0 + h2, t = b * L + tok;
        float2 kk = norm_pair(xk[k]);
        if (rope) kk = rope_pair(kk, cs[tok], sn[tok]);
        __nv_fp8x2_storage_t k8 = __nv_cvt_float2_to_fp8x2(make_float2(kk.x * ik, kk.y * ik), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t v8 = __nv_cvt_float2_to_fp8x2(make_float2(xv[k].x * iv, xv[k].y * iv), __NV_SATFINITE, __NV_E4M3);
        const int64_t loc = locl[k];
        *reinterpret_cast<__nv_fp8x2_storage_t*>(p.k_cache + loc * row_stride + kvh * D + 2 * lane) = k8;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(p.v_cache + loc * row_stride + kvh * D + 2 * lane) = v8;
        nk8[k] = k8;
        nv8[k] = v8;
        if (L == 1) {
          const int byte = h2 * D + 2 * lane, off = swz(tok, byte >> 4) + (byte & 15);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(&sm.new16[0][off]) = k8;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(&sm.new16[1][off]) = v8;
        }
      }
    }
  }
  // standalone: start the gathers of the first NSTAGE-1 tiles now (their page indices have arrived)
  // L=1 cluster mode: this CTA's receive mbarrier expects ROWS rows x 264 bytes (every source's pushes); the
  // relaxed cluster arrive here and the wait before the pushes make every peer's init visible first.
  const bool push_mode = (L == 1) && p.cluster > 1;
  if (push_mode && tid == 0) {
    const uint32_t bar = smem_u32(&sm.rx_bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
    asm volatile("fence.mbarrier_init.release.cluster;");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(ROWS * (D + 2) * 4));
  }
  if (push_mode) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  __syncthreads();
  ATTN_STAMP(1);

  // ---- Q fragments (A of m16n8k16), dims permuted: k {2t,2t+1,2t+8,2t+9} <- dims 16ks + 4t .. 4t+3
  uint32_t qa[4][4];
  {
    const int r0 = wsub * 16 * (MT > 1) + g;   // L=8: m tile wsub; L=1: tile 0
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (L == 1) {  // dims permuted to match the E4M3 word layout of K
        const __half* q0 = &sm.u.q[hp][r0][16 * ks + 4 * t4];
        const __half* q1 = &sm.u.q[hp][r0 + 8][16 * ks + 4 * t4];
        uint2 u0 = *reinterpret_cast<const uint2*>(q0);
        uint2 u1 = *reinterpret_cast<const uint2*>(q1);
        qa[ks][0] = u0.x;  // row g, k 2t..2t+1
        qa[ks][1] = u1.x;  // row g+8
        qa[ks][2] = u0.y;  // row g, k 2t+8..
        qa[ks][3] = u1.y;  // row g+8
      } else {       // natural dims (K from the FP16 tile by ldmatrix)
        qa[ks][0] = *reinterpret_cast<const uint32_t*>(&sm.u.q[hp][r0][16 * ks + 2 * t4]);
        qa[ks][1] = *reinterpret_cast<const uint32_t*>(&sm.u.q[hp][r0 + 8][16 * ks + 2 * t4]);
        qa[ks][2] = *reinterpret_cast<const uint32_t*>(&sm.u.q[hp][r0][16 * ks + 8 + 2 * t4]);
        qa[ks][3] = *reinterpret_cast<const uint32_t*>(&sm.u.q[hp][r0 + 8][16 * ks + 8 + 2 * t4]);
      }
    }
  }

  // ---- per-warp state: rows g (h=0) and g+8 (h=1) of its m tile
  float m_r[2] = {-1e30f, -1e30f}, l_r[2] = {0.f, 0.f};
  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  // query token of each fragment row (for masks): L=8 rows g -> token 2*wsub, g+8 -> 2*wsub+1
  const int tok_r0 = (L == 1) ? 0 : 2 * wsub, tok_r1 = (L == 1) ? 0 : 2 * wsub + 1;
  const int key0_w = (L == 1) ? wsub * KEYS_W : 0;   // first key of this warp inside a tile

  // Process one tile at `kv` (K rows, then V rows at + TN*ROWB). key_pos0 = position of tile row 0.
  // n_valid: rows < n_valid are real keys. causal_new: keys are the block's own tokens (key j visible to
  // query token >= j).
  const uint32_t k16_base = smem_u32(&sm.u.kv16[0][0][0]), v16_base = smem_u32(&sm.u.kv16[1][0][0]);
  auto process = [&](const uint8_t* kv, int vofs, int key_pos0, int n_valid, bool causal_new) {
    float s[NT_S][4];
    if (L == 1) {
#pragma unroll
      for (int nt = 0; nt < NT_S; ++nt) {
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        const int krow = key0_w + nt * 8 + g;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t w = *reinterpret_cast<const uint32_t*>(kv + swz(krow, hp * 4 + ks) + 4 * t4);
          mma16816(s[nt], qa[ks], fp8x2_to_f16x2(w & 0xffff), fp8x2_to_f16x2(w >> 16));
        }
      }
    } else {
      // E4M3 tile -> FP16 tile once per CTA (unit = 16 bytes of one K or V row), then ldmatrix fragments
#pragma unroll
      for (int k = 0; k < (2 * TN * 8) / NTHREADS; ++k) {
        const int u2 = tid + NTHREADS * k, isv = u2 / (TN * 8), row = (u2 / 8) % TN, c8 = u2 % 8;
        const uint4 w = *reinterpret_cast<const uint4*>(kv + isv * TN * ROWB + swz(row, c8));
        uint4 lo, hi;
        lo.x = fp8x2_to_f16x2(w.x & 0xffff); lo.y = fp8x2_to_f16x2(w.x >> 16);
        lo.z = fp8x2_to_f16x2(w.y & 0xffff); lo.w = fp8x2_to_f16x2(w.y >> 16);
        hi.x = fp8x2_to_f16x2(w.z & 0xffff); hi.y = fp8x2_to_f16x2(w.z >> 16);
        hi.z = fp8x2_to_f16x2(w.w & 0xffff); hi.w = fp8x2_to_f16x2(w.w >> 16);
        uint8_t* dst = reinterpret_cast<uint8_t*>(&sm.u.kv16[isv][0][0]);
        *reinterpret_cast<uint4*>(dst + swz16(row, 2 * c8)) = lo;
        *reinterpret_cast<uint4*>(dst + swz16(row, 2 * c8 + 1)) = hi;
      }
      __syncthreads();
#pragma unroll
      for (int nt = 0; nt < NT_S; ++nt) {
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ks += 2) {
          uint32_t r[4];
          ldsm_x4(r, k16_base + swz16(nt * 8 + (lane & 7), hp * 8 + 2 * ks + (lane >> 3)));
          mma16816(s[nt], qa[ks], r[0], r[1]);
          mma16816(s[nt], qa[ks + 1], r[2], r[3]);
        }
      }
    }
    // scale, mask (boundary tiles only), row max
    const bool need_mask = causal_new || n_valid < TN || (p.window && key_pos0 <= seq + (L - 1) - p.window);
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < NT_S; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if (L == 1 && e >= 2) continue;   // rows g+8 of the L=1 m16 tile are padding
        float x = s[nt][e];
        if (need_mask) {
          const int kr = key0_w + nt * 8 + 2 * t4 + (e & 1);
          const int tokq = (e < 2) ? tok_r0 : tok_r1;
          bool vis = kr < n_valid;
          if (causal_new) vis = vis && (kr <= tokq);
          else if (p.window) vis = vis && (key_pos0 + kr > seq + tokq - p.window);
          x = vis ? x : -INFINITY;
        }
        s[nt][e] = x;
        mx[e >> 1] = fmaxf(mx[e >> 1], x);
      }
    }
    constexpr int NH = (L == 1) ? 1 : 2;      // fragment row halves holding real rows
    float alpha[2] = {1.f, 1.f};
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
      float mn = fmaxf(m_r[h], mx[h]);
      alpha[h] = exp2f(m_r[h] - mn);
      m_r[h] = mn;
    }
    float rs[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < NT_S; ++nt) {
#pragma unroll
      for (int e = 0; e < 2 * NH; ++e) {
        float pe = exp2f(s[nt][e] - m_r[e >> 1]);
        s[nt][e] = pe;
        rs[e >> 1] += pe;
      }
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) l_r[h] = l_r[h] * alpha[h] + rs[h];  // per-thread partial row sums
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[j][0] *= alpha[0]; o[j][1] *= alpha[0];
      if (NH == 2) { o[j][2] *= alpha[1]; o[j][3] *= alpha[1]; }
    }
    // PV: k16 steps over this warp's keys
    const uint8_t* vb = kv + vofs;
#pragma unroll
    for (int kk = 0; kk < KS_P; ++kk) {
      uint32_t pa[4];
      pa[0] = pack_f16x2(s[2 * kk][0], s[2 * kk][1]);
      pa[1] = (NH == 2) ? pack_f16x2(s[2 * kk][2], s[2 * kk][3]) : 0u;
      pa[2] = pack_f16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[3] = (NH == 2) ? pack_f16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]) : 0u;
      if (L != 1) {  // V^T fragments by ldmatrix.trans from the FP16 tile; n tile j = dims 8j .. 8j+7
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint32_t r[4];
          const int mat = lane >> 3;
          ldsm_x4_t(r, v16_base + swz16(kk * 16 + (mat & 1) * 8 + (lane & 7), hp * 8 + 2 * q + (mat >> 1)));
          mma16816(o[2 * q], pa, r[0], r[1]);
          mma16816(o[2 * q + 1], pa, r[2], r[3]);
        }
        continue;
      }
      // E4M3 V fragment keys {2t,2t+1,2t+8,2t+9}, dims 8g + j for n tile j
      const int kb = key0_w + kk * 16;
      const int ch = hp * 4 + (g >> 1), inb = (g & 1) * 8;
      uint2 r0 = *reinterpret_cast<const uint2*>(vb + swz(kb + 2 * t4, ch) + inb);
      uint2 r1 = *reinterpret_cast<const uint2*>(vb + swz(kb + 2 * t4 + 1, ch) + inb);
      uint2 r8 = *reinterpret_cast<const uint2*>(vb + swz(kb + 2 * t4 + 8, ch) + inb);
      uint2 r9 = *reinterpret_cast<const uint2*>(vb + swz(kb + 2 * t4 + 9, ch) + inb);
      uint32_t lo01[4] = {prmt(r0.x, r1.x, 0x5140), prmt(r0.x, r1.x, 0x7362),
                          prmt(r0.y, r1.y, 0x5140), prmt(r0.y, r1.y, 0x7362)};
      uint32_t lo89[4] = {prmt(r8.x, r9.x, 0x5140), prmt(r8.x, r9.x, 0x7362),
                          prmt(r8.y, r9.y, 0x5140), prmt(r8.y, r9.y, 0x7362)};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        // n tiles j = 2q (low halves) and 2q+1 (high halves)
        mma16816(o[2 * q], pa, fp8x2_to_f16x2(lo01[q] & 0xffff), fp8x2_to_f16x2(lo89[q] & 0xffff));
        mma16816(o[2 * q + 1], pa, fp8x2_to_f16x2(lo01[q] >> 16), fp8x2_to_f16x2(lo89[q] >> 16));
      }
    }
  };


  // ---- main loop over this CTA's cached tiles
  // One barrier per tile: tile i is complete (wait), every warp is past tile i-1 (barrier), so the refill of
  // tile i+NSTAGE-1 goes into tile i-1's stage; then tile i is processed.
  for (int i = 0; i < ntile; ++i) {
    const int tile = t_begin + i;
    cp_async_wait<NSTAGE - 2>();
    __syncthreads();
    if (i + NSTAGE - 1 < ntile) issue(tile + NSTAGE - 1, (i + NSTAGE - 1) % NSTAGE, pr[0]);
    cp_async_commit();
#pragma unroll
    for (int k = 0; k < NSTAGE - 1; ++k) pr[k] = pr[k + 1];
    pr[NSTAGE - 1] = page_of(tile + 2 * NSTAGE - 1);
    const int pos0 = base + tile * TN;
    process(sm.ring[i % NSTAGE], TN * ROWB, pos0, min(TN, seq - pos0), false);
  }
  ATTN_STAMP(2);
  // L=1: the new token (built in the prep into new16) after the cached tiles (warps of key part 0)
  if (L == 1 && owns_new && wsub == 0) process(&sm.new16[0][0], 16 * ROWB, seq, L, true);
  cp_async_wait<0>();
  __syncthreads();
  if (L != 1 && owns_new) {
    // the block's new rows into ring stage 0 (E4M3 layout), every other row zero, then attend causally
    uint8_t* st = sm.ring[0];
    for (int i = tid; i < 2 * TN * ROWB / 16; i += NTHREADS) {
      const int r = (i / 8) % TN;
      if (r >= L) reinterpret_cast<uint4*>(st)[i] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < NKV; ++k) {
      const int v = warp + 8 * k;
      if (v < 2 * L) {
        const int tok = v / 2, h2 = v % 2, byte = h2 * D + 2 * lane;
        const int off = swz(tok, byte >> 4) + (byte & 15);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(st + off) = nk8[k];
        *reinterpret_cast<__nv_fp8x2_storage_t*>(st + TN * ROWB + off) = nv8[k];
      }
    }
    __syncthreads();
    process(st, TN * ROWB, seq, L, true);
    __syncthreads();
  }
  ATTN_STAMP(3);

  // ---- warp states -> smem (aliasing the ring): O [warp][16][64], (m, l) [warp][16]
  float* mo = reinterpret_cast<float*>(sm.ring);
  float* mml = mo + 8 * 16 * SD;
#pragma unroll
  for (int h = 0; h < ((L == 1) ? 1 : 2); ++h) {   // L=1: rows g+8 are padding
    float lsum = l_r[h];
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    const int r = g + 8 * h;
    if (t4 == 0) {
      mml[(warp * 16 + r) * 2] = m_r[h];
      mml[(warp * 16 + r) * 2 + 1] = lsum;
    }
    float* orow = &mo[(warp * 16 + r) * SD];
    if (L == 1) {  // permuted output dims: n tile j, column n -> dim 8n + j: this thread holds dims 16t .. 16t+15
      float4* d4 = reinterpret_cast<float4*>(orow + 16 * t4);
      d4[0] = make_float4(o[0][2 * h], o[1][2 * h], o[2][2 * h], o[3][2 * h]);
      d4[1] = make_float4(o[4][2 * h], o[5][2 * h], o[6][2 * h], o[7][2 * h]);
      d4[2] = make_float4(o[0][2 * h + 1], o[1][2 * h + 1], o[2][2 * h + 1], o[3][2 * h + 1]);
      d4[3] = make_float4(o[4][2 * h + 1], o[5][2 * h + 1], o[6][2 * h + 1], o[7][2 * h + 1]);
    } else {       // natural: n tile j, column n -> dim 8j + n
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *reinterpret_cast<float2*>(orow + 8 * j + 2 * t4) = make_float2(o[j][2 * h], o[j][2 * h + 1]);
    }
  }
  __syncthreads();

  // Combine work items: 8 threads per CTA row R (dims 8c .. 8c+7). CTA row R: KV head h2 = R / (8L),
  // row in head rr = R % (8L) (token rr / 8, head rr % 8).
  constexpr int ITEMS = ROWS * 8;
  // Called by whole warps (the row's 8 lanes are an aligned group of a fully active warp); `valid` gates the store.
  auto epilogue = [&](int R, int c, float l, const float* ov, bool have_gate = false, uint4 gate_in = uint4(),
                      bool valid = true) {
    const int h2 = R / (8 * L), rr = R % (8 * L);
    const int tok = rr / G, qh = (kvh0 + h2) * G + rr % G;
    const int t = b * L + tok;
    const float inv = __fdividef(vscale, l);
    float a[8], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] = ov[j] * inv; ss += a[j] * a[j]; }
    // the row's 8 lanes are an aligned group; every lane of the warp executes this (full mask, no emulation)
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
    const uint4 graw = have_gate ? gate_in
                               : *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D +
                                                                 qh * D + 8 * c);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 oraw;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gt = __bfloat1622float2(gb[j]);
      ob[j] = __floats2bfloat162_rn(__fdividef(a[2 * j] * r, 1.0f + __expf(-gt.x)),
                                    __fdividef(a[2 * j + 1] * r, 1.0f + __expf(-gt.y)));
    }
    if (valid) *reinterpret_cast<uint4*>(p.out + (size_t)t * (p.hq * D) + qh * D + 8 * c) = oraw;
  };
  // Merge n (m, l, O) states for (R, c): pointers from `slot(k)` (base of a [ROWS][64] O block followed by
  // its [ROWS][2] (m, l)); batches of 8, each batch's loads issued together. CG: global (ld.cg) or DSMEM.
  auto merge_n = [&](auto slot, int n, int R, int c, float& m, float& l, float* ov, bool global) {
    m = -1e30f; l = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] = 0.f;
    for (int s0 = 0; s0 < n; s0 += 8) {
      float2 ml[8];
      float4 oa[8], ob2[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        ml[k] = make_float2(-1e30f, 0.f);
        oa[k] = ob2[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (s0 + k < n) {
          const float* q = slot(s0 + k);
          if (global) {    // global slots: rows of D floats
            ml[k] = __ldcg(reinterpret_cast<const float2*>(q + ROWS * D + 2 * R));
            oa[k] = __ldcg(reinterpret_cast<const float4*>(q + R * D + 8 * c));
            ob2[k] = __ldcg(reinterpret_cast<const float4*>(q + R * D + 8 * c + 4));
          } else {         // smem / DSMEM CTA partials: rows of SD floats
            ml[k] = *reinterpret_cast<const float2*>(q + ROWS * SD + 2 * R);
            oa[k] = *reinterpret_cast<const float4*>(q + R * SD + 8 * c);
            ob2[k] = *reinterpret_cast<const float4*>(q + R * SD + 8 * c + 4);
          }
        }
      }
      float mn = m;
#pragma unroll
      for (int k = 0; k < 8; ++k) mn = fmaxf(mn, ml[k].x);
      const float x = exp2f(m - mn);
      l *= x;
#pragma unroll
      for (int j = 0; j < 8; ++j) ov[j] *= x;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float w = exp2f(ml[k].x - mn);
        l += w * ml[k].y;
        ov[0] += w * oa[k].x; ov[1] += w * oa[k].y; ov[2] += w * oa[k].z; ov[3] += w * oa[k].w;
        ov[4] += w * ob2[k].x; ov[5] += w * ob2[k].y; ov[6] += w * ob2[k].z; ov[7] += w * ob2[k].w;
      }
      m = mn;
    }
  };

  static_assert(L != 8 || 8 * 16 == ROWS, "L=8: mml follows mo directly");
  // ---- CTA partial in smem, layout [ROWS][64] O then [ROWS][2] (m, l). L=8: the warp buffers already are
  // (warp w = h2*4 + rr/16, row rr%16 -> R). L=1: merge the 4 key-part warps of each row.
  float* cpo = mo;
  if (push_mode) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every peer's rx_bar is initialized
  if (L == 1) {
    cpo = mml + 8 * 16 * 2;
    float* cpml = cpo + ROWS * SD;
    for (int it = tid; it < ITEMS; it += NTHREADS) {
      const int R = it >> 3, c = it & 7, h2 = R / 8, rr = R % 8;
      float m = -1e30f, l = 0.f, ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float mk[4], lk[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int w = h2 * 4 + k;
        mk[k] = mml[(w * 16 + rr) * 2];
        lk[k] = mml[(w * 16 + rr) * 2 + 1];
        m = fmaxf(m, mk[k]);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int w = h2 * 4 + k;
        const float4 a = *reinterpret_cast<const float4*>(&mo[(w * 16 + rr) * SD + 8 * c]);
        const float4 bq = *reinterpret_cast<const float4*>(&mo[(w * 16 + rr) * SD + 8 * c + 4]);
        const float y = exp2f(mk[k] - m);
        l += lk[k] * y;
        ov[0] += a.x * y; ov[1] += a.y * y; ov[2] += a.z * y; ov[3] += a.w * y;
        ov[4] += bq.x * y; ov[5] += bq.y * y; ov[6] += bq.z * y; ov[7] += bq.w * y;
      }
      float* dsto = cpo + R * SD + 8 * c;
      float* dstml = cpml + 2 * R;
      if (push_mode) {  // push the row to its owner (rank R % CL): slot [my rank][R / CL], async + complete_tx
        const int CL = CLp, RL = ROWS >> lcl, slot = (split & (CL - 1)) * RL + (R >> lcl), owner = R & (CL - 1);
        const uint32_t rbar = mapa_u32(smem_u32(&sm.rx_bar), owner);
        const uint32_t ro = mapa_u32(smem_u32(&sm.rx[slot * SD + 8 * c]), owner);
        st_async_v4(ro, make_float4(ov[0], ov[1], ov[2], ov[3]), rbar);
        st_async_v4(ro + 16, make_float4(ov[4], ov[5], ov[6], ov[7]), rbar);
        if (c == 0) st_async_v2(mapa_u32(smem_u32(&sm.rxml[2 * slot]), owner), make_float2(m, l), rbar);
        continue;
      }
      *reinterpret_cast<float4*>(dsto) = make_float4(ov[0], ov[1], ov[2], ov[3]);
      *reinterpret_cast<float4*>(dsto + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
      if (c == 0) *reinterpret_cast<float2*>(dstml) = make_float2(m, l);
    }
  }
  ATTN_STAMP(4);

  const float* cpml = cpo + ROWS * SD;
  if (nsplit == 1) {
    __syncthreads();
    for (int it = tid; it < ITEMS; it += NTHREADS) {
      const int R = it >> 3, c = it & 7;
      const float4 a = *reinterpret_cast<const float4*>(cpo + R * SD + 8 * c);
      const float4 bq = *reinterpret_cast<const float4*>(cpo + R * SD + 8 * c + 4);
      const float ov[8] = {a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w};
      epilogue(R, c, cpml[2 * R + 1], ov);
    }
    return;
  }

  if (p.cluster) {
    // ---- one cluster of nsplit CTAs per request: merge through DSMEM, rank r finalizes rows r, r + CL, ...
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int CL = p.cluster, rank = (int)cluster.block_rank();
    const int ncl = nsplit >> lcl, clus = split >> lcl;
    const size_t per = (size_t)ROWS * (D + 2);
    float* gslots = p.ws + (size_t)bp * ncl * per;   // this request's cluster results (ncl > 1)
    if (L == 1) {
      // rows were pushed to their owners with complete_tx: wait for all ROWS x 264 bytes, then merge locally
      {
        const uint32_t bar = smem_u32(&sm.rx_bar);
        uint32_t done = 0;
        while (!done) {
          asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                       : "=r"(done) : "r"(bar) : "memory");
        }
      }
      ATTN_STAMP(6);
      const int RL = ROWS >> lcl;
      // Local merge of the CL slots of each owned row, specialized per cluster size (no runtime-predicated loops):
      // one warp holds NI items (row rl, dims 8c..) x GS slot groups (GS = 32 / NI); each lane merges CL / GS slots,
      // a butterfly over the groups leaves every group with the result; the epilogue is spread over the groups
      // (8 / GS dims per lane), every lane stores its dims.
      auto local_merge = [&](auto clc) {
        constexpr int CLT = decltype(clc)::value;
        constexpr int RLT = ROWS / CLT, NI = RLT * 8, GS = NI >= 32 ? 1 : 32 / NI, PER = CLT / GS;
        constexpr int DPL = 8 / GS;                            // epilogue dims per lane
        for (int base_it = warp * 32; base_it < (NI >= 32 ? NI : 32); base_it += NTHREADS) {
          const int lane_item = (NI >= 32) ? (base_it + lane) : (lane % NI);
          const int grp = (NI >= 32) ? 0 : (lane / NI);
          const bool live = lane_item < NI;
          const int it = live ? lane_item : 0;
          const int rl = it >> 3, c = it & 7, R = rl * CLT + rank;
          float2 ml[PER];
          float m = -1e30f;
#pragma unroll
          for (int k = 0; k < PER; ++k) {
            ml[k] = *reinterpret_cast<const float2*>(&sm.rxml[2 * ((grp * PER + k) * RLT + rl)]);
            m = fmaxf(m, ml[k].x);
          }
          float l = 0.f, ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int k = 0; k < PER; ++k) {
            const int slot = (grp * PER + k) * RLT + rl;
            const float4 a = *reinterpret_cast<const float4*>(&sm.rx[slot * SD + 8 * c]);
            const float4 bq = *reinterpret_cast<const float4*>(&sm.rx[slot * SD + 8 * c + 4]);
            const float y = exp2f(ml[k].x - m);
            l += ml[k].y * y;
            ov[0] += a.x * y; ov[1] += a.y * y; ov[2] += a.z * y; ov[3] += a.w * y;
            ov[4] += bq.x * y; ov[5] += bq.y * y; ov[6] += bq.z * y; ov[7] += bq.w * y;
          }
#pragma unroll
          for (int o = NI; o < 32; o <<= 1) {                 // butterfly over the GS slot groups
            const float mo2 = __shfl_xor_sync(0xffffffffu, m, o), lo2 = __shfl_xor_sync(0xffffffffu, l, o);
            const float mn = fmaxf(m, mo2), x = exp2f(m - mn), y = exp2f(mo2 - mn);
            l = l * x + lo2 * y;
#pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = ov[j] * x + __shfl_xor_sync(0xffffffffu, ov[j], o) * y;
            m = mn;
          }
          ATTN_STAMP(5);
          if (ncl == 1) {
            if (GS == 1) {
              epilogue(R, c, l, ov, gate_pre, gpre, live);
            } else {
              // spread epilogue: lane (grp, c) owns dims 8c + grp*DPL .. +DPL-1 of row R
              const float inv = __fdividef(vscale, l);
              float a2[DPL], ss = 0.f;
#pragma unroll
              for (int j = 0; j < DPL; ++j) { a2[j] = ov[grp * DPL + j] * inv; ss += a2[j] * a2[j]; }
              ss += __shfl_xor_sync(0xffffffffu, ss, 1);
              ss += __shfl_xor_sync(0xffffffffu, ss, 2);
              ss += __shfl_xor_sync(0xffffffffu, ss, 4);
#pragma unroll
              for (int o = NI; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
              const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
              const int h2 = R / (8 * L), rr = R % (8 * L);
              const int tok = rr / G, qh = (kvh0 + h2) * G + rr % G, t = b * L + tok;
              uint4 graw = gpre;
              if (!gate_pre)
                graw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 8 * c);
              const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&graw);
              __nv_bfloat162 outv[DPL / 2];
#pragma unroll
              for (int j = 0; j < DPL / 2; ++j) {
                const float g0 = __bfloat162float(gb[grp * DPL + 2 * j]), g1 = __bfloat162float(gb[grp * DPL + 2 * j + 1]);
                outv[j] = __floats2bfloat162_rn(__fdividef(a2[2 * j] * r, 1.0f + __expf(-g0)),
                                                __fdividef(a2[2 * j + 1] * r, 1.0f + __expf(-g1)));
              }
              __nv_bfloat16* op = p.out + (size_t)t * (p.hq * D) + qh * D + 8 * c + grp * DPL;
              if (live) {
                if (DPL == 2) *reinterpret_cast<__nv_bfloat162*>(op) = outv[0];
                else *reinterpret_cast<uint2*>(op) = *reinterpret_cast<const uint2*>(outv);
              }
            }
          } else if (live && grp == 0) {
            float* dst = gslots + (size_t)clus * per;
            *reinterpret_cast<float4*>(dst + R * D + 8 * c) = make_float4(ov[0], ov[1], ov[2], ov[3]);
            *reinterpret_cast<float4*>(dst + R * D + 8 * c + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
            if (c == 0) *reinterpret_cast<float2*>(dst + ROWS * D + 2 * R) = make_float2(m, l);
          }
        }
      };
      switch (CL) {
        case 2: local_merge(std::integral_constant<int, 2>()); break;
        case 4: local_merge(std::integral_constant<int, 4>()); break;
        case 8: local_merge(std::integral_constant<int, 8>()); break;
        default: local_merge(std::integral_constant<int, 16>()); break;
      }
      ATTN_STAMP(7);
      if (ncl == 1) return;
      // ---- clusters meet in global memory: per rank r, the ncl owners of rows r, r + CL, ... take a ticket;
      // the last merges those rows over the ncl cluster results (16 threads per item, <= 2 slots each, one
      // batch of loads, a 16-lane shuffle tree), then applies the epilogue.
      __syncthreads();
      if (tid == 0) {
        int* tk = p.tickets + (size_t)bp * (1 + ticket_slots(nsplit)) + 1 + rank;
        const int prev = atom_add_acq_rel_gpu(tk, 1);
        sm.last_flag = (prev == ncl - 1);
        if (sm.last_flag) *tk = 0;
      }
      __syncthreads();
      ATTN_STAMP(4);   // (re-stamped) ticket taken
      if (!sm.last_flag) return;
      {
        const int item = tid >> 4, sg = tid & 15;            // RL * 8 = 16 items for CL = 8
        const bool live = item < RL * 8;
        const int R = (live ? (item >> 3) : 0) * CL + rank, c = item & 7;
        float m2 = -1e30f, l2 = 0.f, ov2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float2 mlk[2];
        float4 oa[2], ob[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int sl = sg + 16 * k;
          const bool v = live && sl < ncl;
          const float* q = gslots + (size_t)(v ? sl : 0) * per;
          mlk[k] = v ? __ldcg(reinterpret_cast<const float2*>(q + ROWS * D + 2 * R)) : make_float2(-1e30f, 0.f);
          oa[k] = v ? __ldcg(reinterpret_cast<const float4*>(q + R * D + 8 * c)) : make_float4(0.f, 0.f, 0.f, 0.f);
          ob[k] = v ? __ldcg(reinterpret_cast<const float4*>(q + R * D + 8 * c + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const float mn = fmaxf(m2, mlk[k].x), x = exp2f(m2 - mn), y = exp2f(mlk[k].x - mn);
          l2 = l2 * x + mlk[k].y * y;
          ov2[0] = ov2[0] * x + oa[k].x * y; ov2[1] = ov2[1] * x + oa[k].y * y;
          ov2[2] = ov2[2] * x + oa[k].z * y; ov2[3] = ov2[3] * x + oa[k].w * y;
          ov2[4] = ov2[4] * x + ob[k].x * y; ov2[5] = ov2[5] * x + ob[k].y * y;
          ov2[6] = ov2[6] * x + ob[k].z * y; ov2[7] = ov2[7] * x + ob[k].w * y;
          m2 = mn;
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {    // merge across the 16 slot groups of the item (lanes of a half-warp)
          const float mo2 = __shfl_xor_sync(0xffffffffu, m2, o), lo2 = __shfl_xor_sync(0xffffffffu, l2, o);
          const float mn = fmaxf(m2, mo2), x = exp2f(m2 - mn), y = exp2f(mo2 - mn);
          l2 = l2 * x + lo2 * y;
#pragma unroll
          for (int j = 0; j < 8; ++j) ov2[j] = ov2[j] * x + __shfl_xor_sync(0xffffffffu, ov2[j], o) * y;
          m2 = mn;
        }
        // hand the item's result to the 8-lane epilogue layout through smem (the ring is free)
        float* stage_o = reinterpret_cast<float*>(sm.ring[NSTAGE - 1]);
        if (live && sg == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j) stage_o[item * 9 + j] = ov2[j];
          stage_o[item * 9 + 8] = l2;
        }
        __syncthreads();
        if (tid < 32) {
          const bool valid = tid < RL * 8;
          const int it2 = valid ? tid : 0;
          float ov3[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) ov3[j] = stage_o[it2 * 9 + j];
          epilogue((it2 >> 3) * CL + rank, it2 & 7, stage_o[it2 * 9 + 8], ov3, false, uint4(), valid);
        }
        ATTN_STAMP(3);   // (re-stamped) final rows of this rank written
      }
      return;
    }
    cluster.sync();                                // every CTA partial of the cluster is in smem
    ATTN_STAMP(6);
    for (int it = tid; it < (((ITEMS >> lcl) + 31) & ~31); it += NTHREADS) {
      const bool valid = it < (ITEMS >> lcl);
      const int R = (valid ? (it >> 3) : 0) * CL + rank, c = it & 7;
      float m, l, ov[8];
      merge_n([&](int k) { return cluster.map_shared_rank(cpo, k); }, CL, R, c, m, l, ov, false);
      epilogue(R, c, l, ov, gate_pre, gpre, valid);
    }
    ATTN_STAMP(7);
    cluster.sync();                                // peers finished reading this CTA's smem
    ATTN_STAMP(5);
    return;
  }

  // ---- global mode: level 1 = this split's partial; tickets per group of GROUP splits, then per request
  const size_t per = (size_t)ROWS * (D + 2);
  const int ng = ngroups_of(nsplit);
  float* ws1 = p.ws;                                              // [bp][nsplit] slots
  float* ws2 = p.ws + (size_t)npairs * p.batch * nsplit * per;    // [bp][ng] slots
  {
    __syncthreads();
    float* dst = ws1 + ((size_t)bp * nsplit + split) * per;
    for (int i = tid; i < ROWS * D / 4; i += NTHREADS)
      reinterpret_cast<float4*>(dst)[i] = *reinterpret_cast<const float4*>(cpo + (i / (D / 4)) * SD + (i % (D / 4)) * 4);
    for (int i = tid; i < ROWS * 2; i += NTHREADS) dst[ROWS * D + i] = cpml[i];
  }
  const int grp = split / GROUP;
  const int g_lo = grp * GROUP, g_hi = min(g_lo + GROUP, nsplit);
  int* tk1 = p.tickets + (size_t)bp * (1 + ticket_slots(nsplit)) + 1 + grp;
  int* tk2 = p.tickets + (size_t)bp * (1 + ticket_slots(nsplit));
  __syncthreads();
  if (tid == 0) {
    const int prev = atom_add_acq_rel_gpu(tk1, 1);
    sm.last_flag = (prev == g_hi - g_lo - 1);
    if (sm.last_flag) *tk1 = 0;  // reset for the next launch (no other CTA touches it any more)
  }
  __syncthreads();
  ATTN_STAMP(5);
  if (!sm.last_flag) return;
  const float* src1 = ws1 + ((size_t)bp * nsplit + g_lo) * per;
  if (ng == 1) {
    for (int it = tid; it < ITEMS; it += NTHREADS) {
      float m, l, ov[8];
      merge_n([&](int k) { return src1 + (size_t)k * per; }, g_hi - g_lo, it >> 3, it & 7, m, l, ov, true);
      epilogue(it >> 3, it & 7, l, ov);
    }
    ATTN_STAMP(6);
    return;
  }
  {  // level 2: publish this group's merge; the last group finishes
    float* dst = ws2 + ((size_t)bp * ng + grp) * per;
    for (int it = tid; it < ITEMS; it += NTHREADS) {
      const int R = it >> 3, c = it & 7;
      float m, l, ov[8];
      merge_n([&](int k) { return src1 + (size_t)k * per; }, g_hi - g_lo, R, c, m, l, ov, true);
      *reinterpret_cast<float4*>(dst + R * D + 8 * c) = make_float4(ov[0], ov[1], ov[2], ov[3]);
      *reinterpret_cast<float4*>(dst + R * D + 8 * c + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
      if (c == 0) *reinterpret_cast<float2*>(dst + ROWS * D + 2 * R) = make_float2(m, l);
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int prev = atom_add_acq_rel_gpu(tk2, 1);
    sm.last_flag = (prev == ng - 1);
    if (sm.last_flag) *tk2 = 0;
  }
  __syncthreads();
  if (!sm.last_flag) return;
  const float* src2 = ws2 + (size_t)bp * ng * per;
  for (int it = tid; it < ITEMS; it += NTHREADS) {
    float m, l, ov[8];
    merge_n([&](int k) { return src2 + (size_t)k * per; }, ng, it >> 3, it & 7, m, l, ov, true);
    epilogue(it >> 3, it & 7, l, ov);
  }
  ATTN_STAMP(7);
}


// ================================================================ q_len 1 (v10): split-KV decode on an S^T = K Q^T core
//
// Per warp and per 16-key m-tile of ONE KV head: S^T[key][q] = K Q^T with mma.sync m16n8k16 (16 keys on M, the 8
// query heads of the KV head on N: no padding rows), K from E4M3 by cvt.rn.f16x2.e4m3x2, Q in FP16 carrying the
// whole score scale (exp2 units). The head dims are permuted so that lane (g, t) reads one 16-byte K chunk per key
// (dims 16t .. 16t+15) and 8 bytes of V per key (dims 8g .. 8g+7). Online softmax per query column (8 lanes share a
// column: 3 shuffles); P^T -> the PV B operand by movmatrix.trans; O^T = V^T P^T with M = 64 dims (4 m-tiles),
// A = V^T built by PRMT + cvt from the E4M3 rows. Lane (g, t) ends with O[q 2t, 2t+1] at dims 8g .. 8g+7.
//
// Two kernels (separate code, each small):
//   slide_kernel  window layers, few sequences. One cluster of CL CTAs per (b, KV head); CTA r takes keys
//                 [r kpc, (r+1) kpc) of the window + new token, warp w of it kpw keys, all its K/V half-rows
//                 (64 B, cp.async, one group per m-tile) issued right after their page entries. Warp partials
//                 merge in smem; the CTA partial rows go by st.async + complete_tx into their owner rank's smem
//                 (row R -> rank R mod min(CL, 8)), which merges CL slots and applies the gated RMSNorm. No gpu-scope
//                 fence anywhere.
//   full_kernel   full layers and many-request window layers. One CTA per SM, 16 warps; both heads of a pair per
//                 warp (128-byte rows). Warps are given to units (b, pair) in proportion to their key counts (on the
//                 device, from seq_lens); the warps of a unit inside one CTA claim its 16-key tiles from a smem
//                 counter (no CTA barrier per tile), each through its own cp.async ring of 3 stages. At the end
//                 (rings drained) the unit's warps merge in smem; a unit spread over nc > 1 CTAs publishes CTA
//                 partials to global slots as LL words (value | generation tag: one relaxed 64-bit store each, no
//                 fence, no atomic), and its last NF = min(nc, 16) CTAs each merge a share of the 16 rows, polling the
//                 words until every one carries this call's tag; they then advance the unit's generation (tickets[u]).
// The new token (key `span` of its unit) is built by the warp that holds its tile (RMSNorm, RoPE, / scale, E4M3),
// written to the cache at cache_loc and into its smem slot instead of a gather.
namespace q1 {

constexpr int KT = 16;                 // keys per m-tile
constexpr int RW = D + 4;              // floats per partial row: O[64], m, l, pad
constexpr int NR = 2 * G;              // full kernel: rows per unit (pair): R = h * 8 + q
constexpr int SMAX = 4;                // slide kernel: max stages per warp
constexpr int NFMAX = 16;              // full kernel: max finishers per unit
constexpr float NEG = -1e30f;
// AttnParams::cluster encodings of the q_len 1 plans: MODE_SLIDE + CL (slide kernel, clusters of CL CTAs merging
// through DSMEM), MODE_SPLIT + NS (slide kernel, NS CTAs per unit without clusters, last-arriver merge in global
// memory), MODE_FULL (full kernel)
// MODE_PAIR + NS (pair slide kernel: NS CTAs per (request, KV-head pair), last-arriver merge in global memory)
// MODE_FSPLIT + NS (full-layer split kernel: NS CTAs per (request, pair), the last 16 arrivers finish one row each)
enum { MODE_SLIDE = 1000, MODE_SPLIT = 1500, MODE_PAIR = 1700, MODE_FSPLIT = 1800, MODE_FULL = 2000 };

__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void cp_wait_dyn(int n) {
  if (n <= 0) cp_async_wait<0>();
  else if (n == 1) cp_async_wait<1>();
  else if (n == 2) cp_async_wait<2>();
  else cp_async_wait<3>();
}
__device__ __forceinline__ uint32_t fp8x2(float a, float b) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#ifndef Q1_FS_LAYOUT
#define Q1_FS_LAYOUT 0          // full-split partials: 0 [split][row] fp32, 1 [row][split] fp32, 2 [row][split] fp16 O / l
#endif
#ifndef Q1_MUTANT
#define Q1_MUTANT 0   // correctness controls only: split / pair slide: 4 tickets never reset, 5 rank 0 merges at once;
                      // 6 full split: the finishers do not wait for the last arrival, 7 its ticket is never reset;
                      // 1 finisher reads without any tag check, 2 skips the O-word tag
                      // check, 3 slide owner skips its receive-barrier wait (each must fail the fresh-input stress)
#endif
#ifndef Q1_SLIDE_PREP_FIRST
#define Q1_SLIDE_PREP_FIRST 0   // slide kernel, standalone: 1 q / new-row prep under the page-table trip, 0 after the gathers
#endif
#ifndef Q1_TICKET
#define Q1_TICKET 1   // full-kernel merge: 1 last-arriver ticket (fence + atomic; finishers = last NF arrivers),
                      // 0 LL words (value | tag) polled by static finishers
#endif
#ifndef Q1_FULL_PREP_FIRST
#define Q1_FULL_PREP_FIRST 0   // full kernel, standalone: 1 q / new-row prep before the first gathers, 0 after them
#endif
#ifndef Q1_PRO
#define Q1_PRO 0   // 1: full-kernel prologue stamps (1 alloc, 2 sync, 3 claims, 4 pages, 5 prep, 6 issue, 7 tile0)
                   // 2: full-kernel tail stamps (1 loop end, 2 drained, 3 published, 4 gate, 5 polled, 6 merged, 7 stored)
#endif
__device__ __forceinline__ void stamp(const AttnParams& p, int k) {
  if (p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = (size_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = gtimer();
    unsigned long long ck = clock64();
    if (k == 0) {   // entry stamp: SM id in the top 16 bits of its clock
      uint32_t sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      ck = (ck & 0xffffffffffffull) | ((unsigned long long)sm << 48);
    }
    p.probe[c * 16 + 8 + k] = ck;
  }
}
__device__ __forceinline__ const __nv_bfloat16* gate_ptr(const AttnParams& p, int b, int qh) {
  return p.qkv + (size_t)b * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D;
}
// RoPE (cos, sin) of rotation pair i = lane at `pos`, as the reference computes it (fp32 inv_freq and angle);
// inv_freq comes from the launch parameters (host-computed once per theta).
__device__ __forceinline__ float2 rope_cs(const AttnParams& p, int lane, int64_t pos) {
  float sn, cs;
  sincosf((float)pos * p.inv_freq[lane], &sn, &cs);
  return make_float2(cs, sn);
}

// One warp's running state for one KV head.
struct HS {
  uint32_t q[8];         // B fragments of QK: f16x2 of q row g, dims 16t + 2j, +1 (j = 0..7)
  float m[2], l[2];      // query columns 2t, 2t+1 (l: this lane's keys only until the final reduce)
  float o[4][4];         // dim m-tile i: O[2t][8g+2i], O[2t+1][8g+2i], O[2t][8g+2i+1], O[2t+1][8g+2i+1]
};
__device__ __forceinline__ void hs_init(HS& s) {
  s.m[0] = s.m[1] = NEG;
  s.l[0] = s.l[1] = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) s.o[i][0] = s.o[i][1] = s.o[i][2] = s.o[i][3] = 0.f;
}
// One 16-key m-tile of one head. kg / k8: lane's K chunks (dims 16t..) of keys g and g+8; r0 r1 r8 r9: its V bytes
// (dims 8g..8g+7) of keys 2t, 2t+1, 2t+8, 2t+9. Keys >= nvalid are masked (their rows must be zero or finite).
__device__ __forceinline__ void head_step(HS& s, uint4 kg, uint4 k8, uint2 r0, uint2 r1, uint2 r8, uint2 r9, int nvalid,
                                          int lane) {
  const int g = lane >> 2;
  const uint32_t wg[4] = {kg.x, kg.y, kg.z, kg.w}, w8[4] = {k8.x, k8.y, k8.z, k8.w};
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t a[4] = {fp8x2_to_f16x2(wg[ks] & 0xffff), fp8x2_to_f16x2(w8[ks] & 0xffff),
                           fp8x2_to_f16x2(wg[ks] >> 16), fp8x2_to_f16x2(w8[ks] >> 16)};
    mma16816(c, a, s.q[2 * ks], s.q[2 * ks + 1]);
  }
  if (nvalid < KT) {
    if (g >= nvalid) c[0] = c[1] = -INFINITY;
    if (g + 8 >= nvalid) c[2] = c[3] = -INFINITY;
  }
  float mx0 = fmaxf(c[0], c[2]), mx1 = fmaxf(c[1], c[3]);
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
  }
  const float mn0 = fmaxf(s.m[0], mx0), mn1 = fmaxf(s.m[1], mx1);
  const float al0 = ex2(s.m[0] - mn0), al1 = ex2(s.m[1] - mn1);
  s.m[0] = mn0;
  s.m[1] = mn1;
  const float e0 = ex2(c[0] - mn0), e1 = ex2(c[1] - mn1), e2 = ex2(c[2] - mn0), e3 = ex2(c[3] - mn1);
  s.l[0] = s.l[0] * al0 + (e0 + e2);
  s.l[1] = s.l[1] * al1 + (e1 + e3);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s.o[i][0] *= al0; s.o[i][1] *= al1; s.o[i][2] *= al0; s.o[i][3] *= al1;
  }
  const uint32_t b0 = movm_t(pack_f16x2(e0, e1)), b1 = movm_t(pack_f16x2(e2, e3));
  const uint32_t v01[4] = {prmt(r0.x, r1.x, 0x5140), prmt(r0.x, r1.x, 0x7362), prmt(r0.y, r1.y, 0x5140),
                           prmt(r0.y, r1.y, 0x7362)};
  const uint32_t v89[4] = {prmt(r8.x, r9.x, 0x5140), prmt(r8.x, r9.x, 0x7362), prmt(r8.y, r9.y, 0x5140),
                           prmt(r8.y, r9.y, 0x7362)};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t a[4] = {fp8x2_to_f16x2(v01[i] & 0xffff), fp8x2_to_f16x2(v01[i] >> 16),
                           fp8x2_to_f16x2(v89[i] & 0xffff), fp8x2_to_f16x2(v89[i] >> 16)};
    mma16816(s.o[i], a, b0, b1);
  }
}
// q prep for one head: lane (g, t) holds q row g, dims 16t .. 16t+15 (raw bf16 in qa, qb).
__device__ __forceinline__ void q_math(HS& s, uint4 qa, uint4 qb, bool rope, float2 csl, float scale, int lane) {
  const int t = lane & 3;
  float x[16];
  const uint32_t w[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
    x[2 * k] = f.x;
    x[2 * k + 1] = f.y;
  }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS) * scale;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float e = x[2 * k] * rn, o = x[2 * k + 1] * rn;
    const float c = __shfl_sync(0xffffffffu, csl.x, 8 * t + k), sn = __shfl_sync(0xffffffffu, csl.y, 8 * t + k);
    if (rope) {
      const float e2 = e * c - o * sn;
      o = e * sn + o * c;
      e = e2;
    }
    s.q[k] = pack_f16x2(e, o);
  }
}
// Final row sums; the head's partial rows q = 2t, 2t+1 -> smem rows [8][RW] (O 64, m, l).
__device__ __forceinline__ void hs_store(HS& s, float* wp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float l = s.l[e];
    l += __shfl_xor_sync(0xffffffffu, l, 4);
    l += __shfl_xor_sync(0xffffffffu, l, 8);
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    float* row = wp + (2 * t + e) * RW;
    reinterpret_cast<float4*>(row + 8 * g)[0] = make_float4(s.o[0][e], s.o[0][2 + e], s.o[1][e], s.o[1][2 + e]);
    reinterpret_cast<float4*>(row + 8 * g)[1] = make_float4(s.o[2][e], s.o[2][2 + e], s.o[3][e], s.o[3][2 + e]);
    if (g == 0) *reinterpret_cast<float2*>(row + D) = make_float2(s.m[e], l);
  }
}
__device__ __forceinline__ void merge_into(float& m, float& l, float4& o, float m2, float l2, float4 o2) {
  const float mn = fmaxf(m, m2), x = ex2(m - mn), y = ex2(m2 - mn);
  l = l * x + l2 * y;
  o.x = o.x * x + o2.x * y; o.y = o.y * x + o2.y * y; o.z = o.z * x + o2.z * y; o.w = o.w * x + o2.w * y;
  m = mn;
}
// Gated output norm of one row, 4 dims per lane over an aligned 16-lane group (all 32 lanes call it).
__device__ __forceinline__ void epi4(const AttnParams& p, int b, int qh, int c4, float l, float4 o, uint2 graw,
                                     float vscale, bool valid) {
  const float inv = __fdividef(vscale, l);
  const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
  float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
  for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
  const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
  const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
  __nv_bfloat162 o01 = __floats2bfloat162_rn(__fdividef(a0 * r, 1.0f + __expf(-g01.x)), __fdividef(a1 * r, 1.0f + __expf(-g01.y)));
  __nv_bfloat162 o23 = __floats2bfloat162_rn(__fdividef(a2 * r, 1.0f + __expf(-g23.x)), __fdividef(a3 * r, 1.0f + __expf(-g23.y)));
  uint2 out;
  out.x = *reinterpret_cast<uint32_t*>(&o01);
  out.y = *reinterpret_cast<uint32_t*>(&o23);
  if (valid) *reinterpret_cast<uint2*>(p.out + (size_t)b * (p.hq * D) + qh * D + 4 * c4) = out;
}

// The last arriver's merge of n published partial rows (stride floats apart; O 64, m, l), lane: dims 4 c4. Compact
// loops on purpose: this runs once per call from a cold instruction cache (a 16x-unrolled single-batch version
// measured 0.7 us slower).
__device__ __forceinline__ void merge_slots(const float* row0, int stride, int n, int c4, float& m, float& l, float4& o) {
  m = NEG;
  for (int k = 0; k < n; ++k) m = fmaxf(m, __ldcg(row0 + k * stride + D));
  l = 0.f;
  o = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < n; ++k) {
    const float* row = row0 + k * stride;
    const float y = ex2(__ldcg(row + D) - m);
    const float4 a = __ldcg(reinterpret_cast<const float4*>(row + 4 * c4));
    l += y * __ldcg(row + D + 1);
    o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
  }
}

// ================================================================ slide kernel (per KV head)
// Tile layout per stage: K [16 rows][64 B] (row r at 64 r: conflict-free reads), then V [16][64 B] with row r in
// 128-byte line r >> 1, half r & 1, 16-byte chunk (4 (r & 1) + c) ^ 2 ((r >> 1) & 3) (conflict-free V reads).
constexpr int STILE = KT * D;          // 1 KB
constexpr int SSTAGE = 2 * STILE;
__device__ __forceinline__ int svoff(int r, int c) {
  return (r >> 1) * 128 + (((((r & 1) << 2) + c) ^ (((r >> 1) & 3) << 1)) << 4);
}
struct SGeom {
  int lkpc, kpw, S;   // log2 keys per CTA (power of two >= 16), keys per warp (multiple of 16), ring stages per warp
};
template <int NW>
__host__ __device__ inline SGeom slide_geom(int window, int lcl) {
  SGeom gm;
  int lk = 4;                         // a unit has at most `window` keys (window - 1 cached + the new token)
  while ((1 << (lk + lcl)) < window) ++lk;
  gm.lkpc = lk;
  const int kpw = ((1 << lk) + NW - 1) / NW;
  gm.kpw = (kpw + KT - 1) / KT * KT;
  const int mt = gm.kpw / KT;
  gm.S = mt < SMAX ? mt : SMAX;
  return gm;
}
template <int NW>
__host__ __device__ inline size_t slide_smem(int window, int CL) {
  int lcl = 0;
  while ((1 << lcl) < CL) ++lcl;
  const SGeom gm = slide_geom<NW>(window, lcl);
  const int CLR = CL < G ? CL : G, RL = G / CLR;
  return (size_t)NW * gm.S * SSTAGE + (size_t)NW * G * RW * 4 + (size_t)CL * RL * RW * 4 + G * D * 2 + 64;
}

template <int NW>
__global__ void __launch_bounds__(NW * 32, 1) slide_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  const int CL = gridDim.x, rank = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  // split mode: the CL CTAs of a unit are no cluster (no DSMEM, no co-residency); they meet in global memory
  const bool split = p.cluster >= MODE_SPLIT;
  const int seq = p.seq_lens[b];                       // cold trip 1
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const int lcl = 31 - __clz(CL);
  const int CLR = CL < G ? CL : G, lclr = 31 - __clz(CLR), RL = G >> lclr;
  const SGeom gw = slide_geom<NW>(p.window, lcl);
  const int S = gw.S;
  uint8_t* ring = smem + (size_t)warp * S * SSTAGE;
  float* wp = reinterpret_cast<float*>(smem + (size_t)NW * S * SSTAGE);
  float* rx = wp + NW * G * RW;
  uint64_t* bar = reinterpret_cast<uint64_t*>(rx + CL * RL * RW);
  __half* qs16 = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(bar) + 64);   // [8][64] f16 Q, after the barrier
  static_assert(NW == G, "slide kernel: one Q row per warp");
  const bool owner = !split && rank < CLR;             // owns rows rank + CLR jj, jj < RL
  if (CL > 1 && owner && tid == 0) {
    const uint32_t ba = smem_u32(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(ba));
    asm volatile("fence.mbarrier_init.release.cluster;");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(ba), "r"(CL * RL * (D + 2) * 4));
  }
  if (CL > 1 && !split) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // the step's qkv-side inputs (standalone: now, with seq_lens; pdl: after griddepcontrol.wait)
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  const int eit = tid, ejj = eit >> 4, e4 = eit & 15;   // owner epilogue item: row rank + CLR ejj, dims 4 e4
  const bool eown = owner && eit < RL * 16;
  const int eqh = kvh * G + rank + CLR * ejj;
  uint32_t qrw = 0;                                    // q row `warp` of this KV head, dims 2 lane, +1 (bf16x2)
  uint4 graw8 = make_uint4(0, 0, 0, 0);                // owner warp jj = warp < RL: gate of its row, dims 8 (lane & 7)
  uint32_t nkr = 0, nvr = 0;
  int64_t pos = 0, loc = 0;
  uint2 graw = make_uint2(0, 0);
  auto qkv_loads = [&]() {
    qrw = *reinterpret_cast<const uint32_t*>(qrow + (kvh * G + warp) * D + 2 * lane);
    if (CL > 1 && owner && warp < RL)
      graw8 = *reinterpret_cast<const uint4*>(gate_ptr(p, b, kvh * G + rank + CLR * warp) + 8 * (lane & 7));
    nkr = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + kvh) * D + 2 * lane);
    nvr = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + p.hkv + kvh) * D + 2 * lane);
    pos = p.positions[b];
    loc = p.cache_loc[b];
    if (CL == 1 && eown) graw = *reinterpret_cast<const uint2*>(gate_ptr(p, b, eqh) + 4 * e4);
    if (split && tid < G * 16)   // any CTA of the unit may be its last arriver: item (row tid / 16, dims 4 (tid % 16))
      graw = *reinterpret_cast<const uint2*>(gate_ptr(p, b, kvh * G + (tid >> 4)) + 4 * (tid & 15));
  };
  if (!p.pdl) qkv_loads();
  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  const int base = max(0, seq - (p.window - 1)), span = seq - base, nkeys = span + 1;
  // this warp's keys [k0, k1) (shifts only: the CTA share is a power of two)
  const int c0 = min(rank << gw.lkpc, nkeys), c1 = min(c0 + (1 << gw.lkpc), nkeys);
  const int k0 = min(c0 + warp * gw.kpw, c1), k1 = min(k0 + gw.kpw, c1);
  const int mt = (k1 - k0 + KT - 1) >> 4;
  // lane's gather share per m-tile: 16-byte chunk c = lane & 3 of rows (lane >> 2) + 8 q, q = 0, 1 (K and V)
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  auto pages = [&](int (&pe)[2], int tile) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int kk = k0 + tile * KT + (lane >> 2) + 8 * q;
      pe[q] = (kk < k1 && kk < span) ? __ldg(pt + ((base + kk) >> pshift)) : -1;
    }
  };
  const uint32_t rs = (uint32_t)p.hkv * D;
  const uint8_t* kb = p.k_cache + kvh * D + (lane & 3) * 16;
  const uint8_t* vb = p.v_cache + kvh * D + (lane & 3) * 16;
  const uint32_t ring0 = smem_u32(ring);
  auto issue = [&](int slot, const int (&pe)[2], int tile) {
    const uint32_t st = ring0 + slot * SSTAGE;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int jr = (lane >> 2) + 8 * q, kk = k0 + tile * KT + jr;
      if (kk == span && kk < k1) continue;             // the new token's slot: written from registers
      const bool v = pe[q] >= 0;
      const uint32_t row = v ? (((uint32_t)pe[q] << pshift) + ((base + kk) & pmask)) : 0u;
      const size_t off = (size_t)row * rs;
      cp_async16(st + jr * D + (lane & 3) * 16, kb + off, v);
      cp_async16(st + STILE + svoff(jr, lane & 3), vb + off, v);
    }
  };
  int pe[SMAX][2];
#pragma unroll
  for (int i = 0; i < SMAX; ++i)
    if (i < S) pages(pe[i], i);                        // trip 2
  const bool rope = p.rope_theta != 0.0f;
  HS s;
  hs_init(s);
  const bool own_new = span >= k0 && span < k1;
  const int tnew = (span - k0) >> 4, jnew = (span - k0) & (KT - 1);
  uint32_t nk8 = 0, nv8 = 0;
  // pass 0: standalone prep under the page-table trip (inputs already loaded), then the gathers;
  // pass 1 (pdl): gathers first, then griddepcontrol.wait, the qkv-side loads and the prep
  const int prep_pass = (p.pdl || !Q1_SLIDE_PREP_FIRST) ? 1 : 0;
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == prep_pass) {
      if (pass == 1 && p.pdl) qkv_loads();
      const float2 csl = rope ? rope_cs(p, lane, pos) : make_float2(1.f, 0.f);
      {   // Q once per CTA: warp w -> row w; the lane's dims form rotation pair `lane` (no cos / sin shuffles)
        const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qrw));
        const float rn = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.0f / D) + RMS_EPS) * (p.qk_scale * p.sm_scale * LOG2E * kscale);
        float e = x.x * rn, o2 = x.y * rn;
        if (rope) {
          const float e2 = e * csl.x - o2 * csl.y;
          o2 = e * csl.y + o2 * csl.x;
          e = e2;
        }
        *reinterpret_cast<uint32_t*>(qs16 + warp * D + 2 * lane) = pack_f16x2(e, o2);
      }
      if (own_new) {   // the new token: RMSNorm + RoPE on k, both / scale -> E4M3 (lane: dims 2 lane, +1)
        const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr));
        const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr));
        const float rn = rsqrtf(warp_sum(kf.x * kf.x + kf.y * kf.y) * (1.0f / D) + RMS_EPS);
        float x0 = kf.x * rn, x1 = kf.y * rn;
        if (rope) {
          const float y0 = x0 * csl.x - x1 * csl.y;
          x1 = x0 * csl.y + x1 * csl.x;
          x0 = y0;
        }
        const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
        nk8 = fp8x2(x0 * ik, x1 * ik);
        nv8 = fp8x2(vf.x * iv, vf.y * iv);
        const size_t off = (size_t)loc * rs + kvh * D + 2 * lane;
        *reinterpret_cast<uint16_t*>(p.k_cache + off) = (uint16_t)nk8;
        *reinterpret_cast<uint16_t*>(p.v_cache + off) = (uint16_t)nv8;
      }
    }
    if (pass == 0) {
#pragma unroll
      for (int i = 0; i < SMAX; ++i) {
        if (i < S) {
          if (i < mt) issue(i, pe[i], i);
          cp_async_commit();
        }
      }
      stamp(p, 1);
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
  }
  __syncthreads();   // the Q tile is complete
  {
    const uint4 f0 = *reinterpret_cast<const uint4*>(qs16 + g * D + 16 * t);
    const uint4 f1 = *reinterpret_cast<const uint4*>(qs16 + g * D + 16 * t + 8);
    s.q[0] = f0.x; s.q[1] = f0.y; s.q[2] = f0.z; s.q[3] = f0.w; s.q[4] = f1.x; s.q[5] = f1.y; s.q[6] = f1.z; s.q[7] = f1.w;
  }
  auto new_to_smem = [&](int slot) {
    uint8_t* st = ring + slot * SSTAGE;
    *reinterpret_cast<uint16_t*>(st + jnew * D + 2 * lane) = (uint16_t)nk8;
    *reinterpret_cast<uint16_t*>(st + STILE + svoff(jnew, lane >> 3) + 2 * (lane & 7)) = (uint16_t)nv8;
  };
  if (own_new && tnew < S) new_to_smem(tnew);
  int pn[2];
  if (mt > S) pages(pn, S);
  stamp(p, 5);
  for (int i = 0; i < mt; ++i) {
    cp_wait_dyn(S - 1);
    __syncwarp();
    if (i == 0) stamp(p, 6);
    const int slot = i % S;
    const uint8_t* kt = ring + slot * SSTAGE;
    const uint8_t* vt = kt + STILE;
    const int ch = g >> 1, inb = (g & 1) * 8;
    head_step(s, *reinterpret_cast<const uint4*>(kt + g * D + 16 * t), *reinterpret_cast<const uint4*>(kt + (g + 8) * D + 16 * t),
              *reinterpret_cast<const uint2*>(vt + svoff(2 * t, ch) + inb), *reinterpret_cast<const uint2*>(vt + svoff(2 * t + 1, ch) + inb),
              *reinterpret_cast<const uint2*>(vt + svoff(2 * t + 8, ch) + inb), *reinterpret_cast<const uint2*>(vt + svoff(2 * t + 9, ch) + inb),
              min(KT, k1 - k0 - i * KT), lane);
    __syncwarp();
    if (i + S < mt) {
      issue(slot, pn, i + S);
      if (own_new && tnew == i + S) new_to_smem(slot);
      if (i + S + 1 < mt) pages(pn, i + S + 1);
    }
    cp_async_commit();
  }
  stamp(p, 2);
  hs_store(s, wp + warp * G * RW, lane);
  __syncthreads();
  // CTA merge: item (row R = query head, dims 4 c4) over the NW warp partials
  float cm = NEG, clv = 0.f;
  float4 co = make_float4(0.f, 0.f, 0.f, 0.f);
  const int R = tid >> 4, c4 = tid & 15;
  if (tid < G * 16) {   // two passes (max first): no serial ex2 chain
#pragma unroll
    for (int w = 0; w < NW; ++w) cm = fmaxf(cm, wp[(w * G + R) * RW + D]);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float* row = wp + (w * G + R) * RW;
      const float y = ex2(row[D] - cm);
      const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
      clv += y * row[D + 1];
      co.x += y * a.x; co.y += y * a.y; co.z += y * a.z; co.w += y * a.w;
    }
  }
  if (CL == 1) {
    if (tid < G * 16) epi4(p, b, kvh * G + R, c4, clv, co, graw, vscale, true);
    return;
  }
  if (split) {   // publish the CTA partial; the unit's last arriving CTA merges the CL partials
    __shared__ int s_last;
    float* slots = p.ws + (size_t)(b * p.hkv + kvh) * CL * G * RW;
    if (tid < G * 16) {
      float* row = slots + (rank * G + R) * RW;
      __stcg(reinterpret_cast<float4*>(row + 4 * c4), co);
      if (c4 == 0) __stcg(reinterpret_cast<float2*>(row + D), make_float2(cm, clv));
    }
    __syncthreads();
    if (tid == 0) {   // release (this CTA's partial, ordered by the barrier) + acquire (the earlier arrivers')
      int* tk = p.tickets + b * p.hkv + kvh;
      int prev;
      asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tk) : "memory");
      if (prev == CL - 1 && Q1_MUTANT != 4) *tk = 0;   // every CTA of the unit has arrived: reset for the next call
      s_last = Q1_MUTANT == 5 ? rank == 0 : prev == CL - 1;
    }
    __syncthreads();
    stamp(p, 3);
    if (!s_last || tid >= G * 16) return;
    float l, m;
    float4 o;
    merge_slots(slots + R * RW, G * RW, CL, c4, m, l, o);
    epi4(p, b, kvh * G + R, c4, l, o, graw, vscale, true);
    stamp(p, 4);
    return;
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every owner's receive barrier is initialized
  if (tid < G * 16) {
    const int own = R & (CLR - 1), sl = rank * RL + (R >> lclr);
    const uint32_t rbar = mapa_u32(smem_u32(bar), own);
    const uint32_t ro = mapa_u32(smem_u32(rx + sl * RW + 4 * c4), own);
    st_async_v4(ro, co, rbar);
    if (c4 == 0) st_async_v2(mapa_u32(smem_u32(rx + sl * RW + D), own), make_float2(cm, clv), rbar);
  }
  stamp(p, 3);
  if (owner && warp < RL) {   // owned row rank + CLR warp: lane (c8 = dims 8 c8.., q = sources q, q + 4, q + 8, q + 12)
    const uint32_t ba = smem_u32(bar);
    uint32_t done = Q1_MUTANT == 3;
    while (!done) {
      asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], 0;\n selp.u32 %0, 1, 0, q;\n}"
                   : "=r"(done) : "r"(ba) : "memory");
    }
    const int jj = warp, c8 = lane & 7, q = lane >> 3;
    float m = NEG, l = 0.f, o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float ms[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int src = q + 4 * k;
      ms[k] = src < CL ? rx[(src * RL + jj) * RW + D] : NEG;
      m = fmaxf(m, ms[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int src = q + 4 * k;
      if (src < CL) {
        const float* row = rx + (src * RL + jj) * RW;
        const float y = ex2(ms[k] - m);
        const float4 a0 = *reinterpret_cast<const float4*>(row + 8 * c8);
        const float4 a1 = *reinterpret_cast<const float4*>(row + 8 * c8 + 4);
        l += y * row[D + 1];
        o[0] += y * a0.x; o[1] += y * a0.y; o[2] += y * a0.z; o[3] += y * a0.w;
        o[4] += y * a1.x; o[5] += y * a1.y; o[6] += y * a1.z; o[7] += y * a1.w;
      }
    }
#pragma unroll
    for (int off = 8; off < 32; off <<= 1) {   // merge the 4 source quarters (every lane ends with the row's chunk c8)
      const float m2 = __shfl_xor_sync(0xffffffffu, m, off), l2 = __shfl_xor_sync(0xffffffffu, l, off);
      const float mn = fmaxf(m, m2), x = ex2(m - mn), y = ex2(m2 - mn);
      l = l * x + l2 * y;
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = o[j] * x + __shfl_xor_sync(0xffffffffu, o[j], off) * y;
      m = mn;
    }
    const float inv = __fdividef(vscale, l);
    float a[8], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] = o[j] * inv; ss += a[j] * a[j]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&graw8);
    uint4 ov;
    uint32_t* op = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gg = __bfloat1622float2(gb[j]);
      __nv_bfloat162 ob = __floats2bfloat162_rn(__fdividef(a[2 * j] * r, 1.0f + __expf(-gg.x)),
                                                __fdividef(a[2 * j + 1] * r, 1.0f + __expf(-gg.y)));
      op[j] = *reinterpret_cast<uint32_t*>(&ob);
    }
    if (q == 0) *reinterpret_cast<uint4*>(p.out + (size_t)b * (p.hq * D) + (kvh * G + rank + CLR * jj) * D + 8 * c8) = ov;
  }
  stamp(p, 4);
}

// ================================================================ full kernel (per KV-head pair)
constexpr int TILE = KT * ROWB;        // 2 KB: 16 rows of 128 B (both heads of the pair)
constexpr int STAGE = 2 * TILE;        // K tile | V tile
#ifndef Q1_GPRE
#define Q1_GPRE 1   // full kernel: the gate rows of the CTA's first / last unit are copied to smem (cp.async) once the
                    // rings drain, under the level-0 merge and the ticket, instead of a load round trip per finisher
#endif
#ifndef Q1_TREL
#define Q1_TREL 0   // full kernel: the publish ticket is one atom.add.release.gpu (no separate __threadfence); neutral
#endif
#ifndef Q1_FNW
#define Q1_FNW 16
#endif
#ifndef Q1_FS
#define Q1_FS 3
#endif
constexpr int FNW = Q1_FNW;            // warps per CTA
constexpr int FS = Q1_FS;              // ring stages per warp
constexpr int UPP = FNW * 32 / 256;    // level-0 merge: units per pass (256 threads per unit)
// K tile: chunk c of row r at r*128 + 16 (c ^ 4 (r & 1)); V tile: 16 (c ^ (r & 7)) (conflict-free fragment reads).
__device__ __forceinline__ int kswz(int r, int c) { return r * ROWB + ((c ^ ((r & 1) << 2)) << 4); }
__device__ __forceinline__ int vswz(int r, int c) { return r * ROWB + ((c ^ (r & 7)) << 4); }
__host__ __device__ constexpr size_t full_smem() {
  return (size_t)FNW * FS * STAGE + (size_t)FNW * RW * 4 + (size_t)(Q1_GPRE ? 2 : 1) * NR * D * 2 + 256;
}
static_assert((size_t)FNW * NR * RW * 4 <= (size_t)FNW * FS * STAGE, "warp partials alias the rings");

// Keys of a unit: the attended cached span (window - 1 at most on window layers) + the new token.
__device__ __forceinline__ int unit_keys(const AttnParams& p, int seq) {
  return (p.window ? min(seq, p.window - 1) : seq) + 1;
}
// Warps -> units. Unit u = b * npairs + pair holds n_u keys and owns global warps [wb(u), wb(u+1)),
// wb(u) = u + round((W - U) * P_u / T) (P_u: keys of the units before u, T: all keys), double precision.
// Run by one warp for the CTA's FNW warps: lane l < FNW resolves global warp gw0 + l.
struct FAlloc {
  int u, wb0, wb1, n, seq;
};
__device__ __forceinline__ FAlloc full_alloc(const AttnParams& p, int gw0, int W, int lane) {
  const int lnp = 31 - __clz(p.hkv >> 1), U = p.batch << lnp;   // npairs = hkv / 2 is a power of two
  const int gw = gw0 + (lane & (FNW - 1));
  FAlloc a;
  a.u = 0; a.wb0 = 0; a.wb1 = W; a.n = 1; a.seq = 0;
  int T = 0;
#pragma unroll 1
  for (int u0 = 0; u0 < U; u0 += 32) {
    const int u = u0 + lane;
    T += __reduce_add_sync(0xffffffffu, u < U ? unit_keys(p, p.seq_lens[u >> lnp]) : 0);
  }
  const double ex = (double)(W - U) / (double)T;
  int P = 0;
#pragma unroll 1
  for (int u0 = 0; u0 < U; u0 += 32) {
    const int u = u0 + lane, nb = min(32, U - u0);
    const int sq = u < U ? p.seq_lens[u >> lnp] : 0;
    const int n = u < U ? unit_keys(p, sq) : 0;
    int inc = n;   // inclusive scan
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += y;
    }
    const int wb = u + __double2int_rn(ex * (double)(P + inc - n));
    const int wbn = u + 1 + __double2int_rn(ex * (double)(P + inc));
    // the last unit of this block whose first warp is <= gw (wb strictly increasing): binary search over lanes
    int lo = 0;
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
      const int cand = lo + st;
      const int v = __shfl_sync(0xffffffffu, wb, min(cand, 31));
      if (cand < nb && v <= gw) lo = cand;
    }
    const int f_u = __shfl_sync(0xffffffffu, u, lo), f_wb = __shfl_sync(0xffffffffu, wb, lo);
    const int f_wbn = __shfl_sync(0xffffffffu, wbn, lo), f_n = __shfl_sync(0xffffffffu, n, lo);
    const int f_sq = __shfl_sync(0xffffffffu, sq, lo);
    if (f_wb <= gw && gw < f_wbn) { a.u = f_u; a.wb0 = f_wb; a.wb1 = f_wbn; a.n = f_n; a.seq = f_sq; }
    P += __shfl_sync(0xffffffffu, inc, 31);
  }
  return a;
}

__global__ void __launch_bounds__(FNW * 32, 1) full_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  __shared__ int s_unit[FNW], s_k0[FNW], s_k1[FNW], s_wb0[FNW], s_wb1[FNW];
  __shared__ int s_ctr[FNW];     // tile claim counters of the CTA's units (index: unit - first unit)
  __shared__ int s_fin[2][3];    // per published unit (first, last of the CTA): unit, finisher index (-1 none), nc
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int NCTA = gridDim.x, W = NCTA * FNW, gw = blockIdx.x * FNW + warp;
  const int npairs = p.hkv / 2;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  __shared__ int s_n[FNW], s_seq[FNW], s_ck0[FNW], s_ck1[FNW], s_wz[FNW], s_wa[FNW];
  __shared__ uint32_t s_gen[2];
  if (warp == 0) {   // cold trip 1 (seq_lens) and the CTA's warp -> unit map, once per CTA
    const FAlloc fa = full_alloc(p, blockIdx.x * FNW, W, lane);
    const unsigned lw = blockIdx.x * FNW + (lane & (FNW - 1)) - fa.wb0, nw = fa.wb1 - fa.wb0;
    const int k0 = (int)(lw * (unsigned)fa.n / nw), k1 = (int)((lw + 1) * (unsigned)fa.n / nw);
    // the CTA's key range of each warp's unit: first / last warp of the same unit among lanes 0..FNW-1
    int wa = lane & (FNW - 1), wz = wa;
#pragma unroll
    for (int w = 0; w < FNW; ++w) {
      const int uw = __shfl_sync(0xffffffffu, fa.u, w);
      if (uw == fa.u) { wa = min(wa, w); wz = max(wz, w); }
    }
    const int ck0 = __shfl_sync(0xffffffffu, k0, wa), ck1 = __shfl_sync(0xffffffffu, k1, wz);
    if (lane < FNW) {
      s_unit[lane] = fa.u; s_wb0[lane] = fa.wb0; s_wb1[lane] = fa.wb1; s_n[lane] = fa.n; s_seq[lane] = fa.seq;
      s_k0[lane] = k0; s_k1[lane] = k1; s_ck0[lane] = ck0; s_ck1[lane] = ck1; s_wz[lane] = wz; s_wa[lane] = wa;
      s_ctr[lane] = 0;
    }
    if (lane < 6) (&s_fin[0][0])[lane] = -1;
    // generations of the CTA's first and last unit (this call's LL tags: gen + 1); read before any partial is written
    const int ue = __shfl_sync(0xffffffffu, fa.u, lane == 0 ? 0 : FNW - 1);
    if (lane < 2) s_gen[lane] = *reinterpret_cast<volatile const uint32_t*>(p.tickets + ue);
  }
  __syncthreads();
  if (Q1_PRO == 1) stamp(p, 1);
  const int lnp = 31 - __clz(npairs);
  const int myu = s_unit[warp];
  const int b = myu >> lnp, pair = myu & (npairs - 1);
  const int n = s_n[warp], span = n - 1, base = s_seq[warp] - span;

  // the unit's q, new row, cache row (standalone: now; pdl: after griddepcontrol.wait)
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  uint4 qr[2][2];
  uint2 nkr = make_uint2(0, 0), nvr = make_uint2(0, 0);
  int64_t pos = 0, loc = 0;
  auto qkv_loads = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4* src = reinterpret_cast<const uint4*>(qrow + ((pair * 2 + h) * G + g) * D + 16 * t);
      qr[h][0] = src[0];
      qr[h][1] = src[1];
    }
    const int kvh = pair * 2 + (lane >> 4), d0 = 4 * (lane & 15);
    nkr = *reinterpret_cast<const uint2*>(qrow + (p.hq + kvh) * D + d0);
    nvr = *reinterpret_cast<const uint2*>(qrow + (p.hq + p.hkv + kvh) * D + d0);
    pos = p.positions[b];
    loc = p.cache_loc[b];
  };
  if (!p.pdl) qkv_loads();
  if (Q1_PRO == 1) stamp(p, 2);
  // this CTA's key range of my unit (union of its warps' ranges) and my place among its warps
  const int ck0 = s_ck0[warp], ck1 = s_ck1[warp], wz = s_wz[warp];
  int* ctr = &s_ctr[myu - s_unit[0]];
  const bool has_span = span >= ck0 && span < ck1;
  const int ts = has_span ? ck0 + ((span - ck0) & ~(KT - 1)) : ck1;   // the span tile [ts, n) is not pooled
  const int npool = (ts - ck0 + KT - 1) >> 4;
  const bool desig = has_span && warp == wz;            // takes the span tile first
  const int wi = warp - s_wa[warp], nwu = wz - s_wa[warp] + 1;   // my index among the unit's warps of this CTA
  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  // tile descriptor: key start | (valid keys << 24), -1: none
  int pend = -1;                                        // designated warp: its deferred round-robin tile
  auto claim = [&]() -> int {
    if (pend >= 0) { const int dd = pend; pend = -1; return dd; }
    int k = 0;
    if (lane == 0) k = atomicAdd(ctr, 1) + (FS + 1) * nwu;
    k = __shfl_sync(0xffffffffu, k, 0);
    if (k >= npool) return -1;
    const int kb0 = ck0 + k * KT;
    return kb0 | (min(KT, ts - kb0) << 24);
  };
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  auto pages = [&](int (&pe)[4], int d) {
    const int kb0 = d & 0xffffff, nv = d >> 24;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jr = (lane >> 3) + 4 * q, kk = kb0 + jr;
      pe[q] = (d >= 0 && jr < nv && kk < span) ? __ldg(pt + ((base + kk) >> pshift)) : -1;
    }
  };
  const uint32_t rs = (uint32_t)p.hkv * D;
  const int c = lane & 7;
  const uint8_t* kb = p.k_cache + pair * 2 * D + c * 16;
  const uint8_t* vb = p.v_cache + pair * 2 * D + c * 16;
  uint8_t* ring = smem + (size_t)warp * FS * STAGE;
  const uint32_t ring0 = smem_u32(ring);
  auto issue = [&](int slot, const int (&pe)[4], int d) {
    const uint32_t st = ring0 + slot * STAGE;
    const int kb0 = d & 0xffffff, nv = d >> 24;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jr = (lane >> 3) + 4 * q, kk = kb0 + jr;
      if (kk == span && jr < nv) continue;             // the new token's slot: written from registers
      const bool v = pe[q] >= 0;
      const uint32_t row = v ? (((uint32_t)pe[q] << pshift) + ((base + kk) & pmask)) : 0u;
      const size_t off = (size_t)row * rs;
      cp_async16(st + kswz(jr, c), kb + off, v);
      cp_async16(st + TILE + vswz(jr, c), vb + off, v);
    }
  };
  int d[FS], dn;
  int pe[FS][4], pn[4];
  {   // first tiles: round-robin over the unit's warps of this CTA (tile wi + i * nwu); the designated warp starts with
      // the span tile and keeps its last round-robin tile for later; the counter starts after the round-robin tiles
    auto desc = [&](int kk) -> int {
      if (kk >= npool) return -1;
      const int kb0 = ck0 + kk * KT;
      return kb0 | (min(KT, ts - kb0) << 24);
    };
#pragma unroll
    for (int i = 0; i < FS; ++i) d[i] = desig ? (i == 0 ? (ts | ((n - ts) << 24)) : desc(wi + (i - 1) * nwu)) : desc(wi + i * nwu);
    dn = desc(wi + (desig ? FS - 1 : FS) * nwu);
    pend = desig ? desc(wi + FS * nwu) : -1;
  }
  if (Q1_PRO == 1) stamp(p, 3);
#pragma unroll
  for (int i = 0; i < FS; ++i) pages(pe[i], d[i]);     // trip 2
  pages(pn, dn);
  if (Q1_PRO == 1) stamp(p, 4);
  const bool rope = p.rope_theta != 0.0f;
  HS s0, s1;
  hs_init(s0);
  hs_init(s1);
  const int prep_pass = (p.pdl || !Q1_FULL_PREP_FIRST) ? 1 : 0;   // default: gathers first, prep under their trip
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == prep_pass) {
      if (pass == 1 && p.pdl) qkv_loads();
      const float2 csl = rope ? rope_cs(p, lane, pos) : make_float2(1.f, 0.f);
      const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
      q_math(s0, qr[0][0], qr[0][1], rope, csl, sc, lane);
      q_math(s1, qr[1][0], qr[1][1], rope, csl, sc, lane);
      if (desig) {   // the new token (lane l: head l >> 4, dims 4 (l & 15) .. +3) -> cache and slot 0
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.y));
        float ss = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
        float x0 = k01.x * rn, x1 = k01.y * rn, x2 = k23.x * rn, x3 = k23.y * rn;
        const int i0 = 2 * (lane & 15);
        const float c0 = __shfl_sync(0xffffffffu, csl.x, i0), s0v = __shfl_sync(0xffffffffu, csl.y, i0);
        const float c1 = __shfl_sync(0xffffffffu, csl.x, i0 + 1), s1v = __shfl_sync(0xffffffffu, csl.y, i0 + 1);
        if (rope) {
          const float y0 = x0 * c0 - x1 * s0v, y1 = x0 * s0v + x1 * c0;
          const float y2 = x2 * c1 - x3 * s1v, y3 = x2 * s1v + x3 * c1;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
        const uint32_t nk8 = fp8x2(x0 * ik, x1 * ik) | (fp8x2(x2 * ik, x3 * ik) << 16);
        const uint32_t nv8 = fp8x2(v01.x * iv, v01.y * iv) | (fp8x2(v23.x * iv, v23.y * iv) << 16);
        const size_t off = (size_t)loc * rs + pair * 2 * D + 4 * lane;
        *reinterpret_cast<uint32_t*>(p.k_cache + off) = nk8;
        *reinterpret_cast<uint32_t*>(p.v_cache + off) = nv8;
        const int jr = span - ts;
        *reinterpret_cast<uint32_t*>(ring + kswz(jr, lane >> 2) + 4 * (lane & 3)) = nk8;
        *reinterpret_cast<uint32_t*>(ring + TILE + vswz(jr, lane >> 2) + 4 * (lane & 3)) = nv8;
      }
      if (Q1_PRO == 1) stamp(p, 5);
    }
    if (pass == 0) {
#pragma unroll
      for (int i = 0; i < FS; ++i) {
        if (d[i] >= 0) issue(i, pe[i], d[i]);
        cp_async_commit();
      }
      stamp(p, Q1_PRO == 1 ? 6 : 1);
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
  }
  if (!Q1_PRO) stamp(p, 5);
  int slot = 0;
  bool first = true;
  while (d[0] >= 0) {
    cp_async_wait<FS - 1>();
    __syncwarp();
    if (first) { stamp(p, Q1_PRO == 1 ? 7 : 6); first = false; }
    const uint8_t* kt = ring + slot * STAGE;
    const uint8_t* vt = kt + TILE;
    const int nv = d[0] >> 24, ch = g >> 1, inb = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      HS& s = h ? s1 : s0;
      head_step(s, *reinterpret_cast<const uint4*>(kt + kswz(g, h * 4 + t)), *reinterpret_cast<const uint4*>(kt + kswz(g + 8, h * 4 + t)),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 1, h * 4 + ch) + inb),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 8, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 9, h * 4 + ch) + inb),
                nv, lane);
    }
    __syncwarp();
    if (dn >= 0) issue(slot, pn, dn);
    cp_async_commit();
#pragma unroll
    for (int i = 0; i < FS - 1; ++i) d[i] = d[i + 1];
    d[FS - 1] = dn;
    if (dn >= 0) {
      dn = claim();
      pages(pn, dn);
    }
    slot = slot == FS - 1 ? 0 : slot + 1;
  }
  cp_async_wait<0>();
  if (!Q1_PRO) stamp(p, 2);
  if (Q1_PRO == 2) stamp(p, 1);
  __syncthreads();                                     // every ring drained: the warp partials alias them
  if (Q1_PRO == 2) stamp(p, 2);
#if Q1_GPRE
  {   // gate rows [2 units][16 rows][64] of the CTA's first / last unit: 256 chunks of 16 B, landed by the finisher
    __nv_bfloat16* gpre = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)FNW * FS * STAGE + (size_t)FNW * RW * 4);
    if (tid < 2 * NR * 8) {
      const int k = tid >> 7, rr = (tid >> 3) & 15, ch = tid & 7;
      const int u = k ? s_unit[FNW - 1] : s_unit[0];
      cp_async16(smem_u32(gpre + (k * NR + rr) * D + ch * 8), gate_ptr(p, u >> lnp, (u & (npairs - 1)) * NR + rr) + ch * 8, true);
    }
    cp_async_commit();
  }
#endif
  float* wp = reinterpret_cast<float*>(smem);
  hs_store(s0, wp + warp * NR * RW, lane);
  hs_store(s1, wp + (warp * NR + G) * RW, lane);
  __syncthreads();
  // ---- level 0: the warps of each unit in this CTA (contiguous runs); 2 units per pass of 512 threads.
  // A unit spread over nc > 1 CTAs is published as LL words (value | tag << 32, one relaxed 64-bit store each,
  // tag = (gen_u + 1) << 12 | u with gen_u = tickets[u]): no fence, no atomic. Its last NF CTAs are its finishers.
  const int cta = blockIdx.x;
  const int u_lo = s_unit[0], u_hi = s_unit[FNW - 1];
  uint64_t* slots = reinterpret_cast<uint64_t*>(p.ws);   // [G + U][NR][RW] LL words
  const uint32_t gen_lo = s_gen[0], gen_hi = s_gen[1];
  for (int ub = u_lo; ub <= u_hi; ub += UPP) {
    const int u = ub + (tid >> 8), R = (tid >> 4) & 15, c4 = tid & 15;
    if (u <= u_hi) {   // 8 whole warps agree on u
      int ua = FNW, uz = -1;
#pragma unroll
      for (int w = 0; w < FNW; ++w)
        if (s_unit[w] == u) { ua = min(ua, w); uz = w; }
      const int ub0 = u >> lnp, upr = u & (npairs - 1);
      const int cf = s_wb0[ua] / FNW, cl = (s_wb1[ua] - 1) / FNW;
      uint2 graw = make_uint2(0, 0);
      if (cf == cl) graw = *reinterpret_cast<const uint2*>(gate_ptr(p, ub0, upr * NR + R) + 4 * c4);
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int w = ua; w <= uz; ++w) m = fmaxf(m, wp[(w * NR + R) * RW + D]);   // two passes: no serial ex2 chain
      for (int w = ua; w <= uz; ++w) {
        const float* row = wp + (w * NR + R) * RW;
        const float y = ex2(row[D] - m);
        const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
        l += y * row[D + 1];
        o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
      }
      if (cf == cl) {   // the unit lies in this CTA: final
        epi4(p, ub0, upr * NR + R, c4, l, o, graw, vscale, true);
      } else {
#if Q1_TICKET
        float* dstf = reinterpret_cast<float*>(slots) + ((size_t)(cta + u) * NR + R) * RW;
        *reinterpret_cast<float4*>(dstf + 4 * c4) = o;
        if (c4 == 0) *reinterpret_cast<float2*>(dstf + D) = make_float2(m, l);
        if (R == 0 && c4 == 0) {
          const int k = (u == u_lo) ? 0 : 1;
          s_fin[k][0] = u;
          s_fin[k][2] = cl - cf + 1;
        }
#else
        const uint32_t tag = ((uint32_t)((u == u_lo ? gen_lo : gen_hi) + 1) << 12) | (uint32_t)u;
        uint64_t* dst = slots + ((size_t)(cta + u) * NR + R) * RW;
        const uint64_t th = (uint64_t)tag << 32;
        asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};" :: "l"(dst + 4 * c4),
                     "l"(th | __float_as_uint(o.x)), "l"(th | __float_as_uint(o.y)) : "memory");
        asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};" :: "l"(dst + 4 * c4 + 2),
                     "l"(th | __float_as_uint(o.z)), "l"(th | __float_as_uint(o.w)) : "memory");
        if (c4 == 0)
          asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};" :: "l"(dst + D),
                       "l"(th | __float_as_uint(m)), "l"(th | __float_as_uint(l)) : "memory");
        if (R == 0 && c4 == 0) {
          const int k = (u == u_lo) ? 0 : 1, nc = cl - cf + 1, NF = min(nc, NFMAX);
          s_fin[k][0] = u;
          s_fin[k][1] = cta >= cl - NF + 1 ? cta - (cl - NF + 1) : -1;
          s_fin[k][2] = nc;
        }
#endif
      }
    }
  }
  __syncthreads();
#if Q1_TICKET
  if (tid == 0) {   // release the CTA's partials (the rings are drained: the fence waits for these stores only)
#if !Q1_TREL
    __threadfence();
#endif
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (s_fin[k][0] >= 0) {
        const int nc = s_fin[k][2], NF = min(nc, NFMAX);
#if Q1_TREL
        int prev;
        asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(p.tickets + s_fin[k][0]) : "memory");
#else
        const int prev = atomicAdd(p.tickets + s_fin[k][0], 1);
#endif
        s_fin[k][1] = prev - (nc - NF);   // >= 0: finisher index (the last NF arrivers)
      }
    }
  }
  __syncthreads();
#endif
  if (!Q1_PRO) stamp(p, 3);
  if (Q1_PRO == 2) stamp(p, 3);
  // ---- finishers: rows fi, fi + NF, ... of the unit over its nc CTA partials, spread over the warps (WPR warps per
  // row, partials strided over them); each batch of 8 partials is polled until every word carries this call's tag.
  float* red = reinterpret_cast<float*>(smem + (size_t)FNW * FS * STAGE);   // [FNW][RW]
  __nv_bfloat16* gsm = reinterpret_cast<__nv_bfloat16*>(red + FNW * RW);     // [<= 16 rows][64] gate (Q1_GPRE: [2][16][64])
#if Q1_GPRE
  cp_async_wait<0>();
  __syncthreads();   // the preloaded gate rows
#endif
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    const int fi = s_fin[k][1];
    if (fi < 0) continue;
    const int u = s_fin[k][0], nc = s_fin[k][2], NF = min(nc, NFMAX);
    const int nrow = (NR - fi + NF - 1) / NF, WPR = FNW / nrow;
    const int ub0 = u >> lnp, upr = u & (npairs - 1);
    const uint32_t gen = (u == u_lo ? gen_lo : gen_hi) + 1, tag = (gen << 12) | (uint32_t)u;
#if !Q1_GPRE
    for (int i = tid; i < nrow * D / 2; i += FNW * 32) {   // this finisher's gate rows
      const int rr = i / (D / 2), dd = 2 * (i % (D / 2));
      *reinterpret_cast<uint32_t*>(gsm + rr * D + dd) =
          *reinterpret_cast<const uint32_t*>(gate_ptr(p, ub0, upr * NR + fi + rr * NF) + dd);
    }
#endif
    int cf = 0;
#pragma unroll
    for (int w = 0; w < FNW; ++w)
      if (s_unit[w] == u) cf = s_wb0[w] / FNW;
    if (Q1_PRO == 2 && k == 0) stamp(p, 4);
#if Q1_TICKET
    if (tid == 0 && Q1_MUTANT != 1) {   // the earlier finishers wait for the last arrival
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p.tickets + u) : "memory");
      } while (v < nc);
    }
#else
    if (warp == 0) {   // one warp polls the (m, l) words of every (row, partial) of this finisher, all in flight per round
      const int nq = nrow * nc;
      for (int q0 = 0; q0 < nq; q0 += 32 * 8) {
        unsigned pending = 0xffu;
        while (pending) {
          uint64_t a[8][2];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int q = min(q0 + lane + 32 * j, nq - 1), rr = q / nc, i = q - rr * nc;
            const uint64_t* row = slots + ((size_t)(cf + i + u) * NR + fi + rr * NF) * RW + D;
            if (pending & (1u << j))
              asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(a[j][0]), "=l"(a[j][1]) : "l"(row) : "memory");
          }
#pragma unroll
          for (int j = 0; j < 8; ++j)
            if ((pending & (1u << j)) &&
                (Q1_MUTANT == 1 || q0 + lane + 32 * j >= nq || ((uint32_t)(a[j][0] >> 32) == tag && (uint32_t)(a[j][1] >> 32) == tag)))
              pending &= ~(1u << j);
          if (pending) __nanosleep(128);
        }
      }
      __syncwarp();
    }
#endif
    __syncthreads();
    if (Q1_PRO == 2 && k == 0) stamp(p, 5);
    const int ri = warp / WPR, wi = warp - ri * WPR;
    const int R = fi + ri * NF;
    float m = NEG, l = 0.f;
    float2 o = make_float2(0.f, 0.f);
    if (ri < nrow) {
#if Q1_TICKET
      for (int i0 = wi; i0 < nc; i0 += 8 * WPR) {   // published before the ticket: plain L2 loads, 8 partials per trip
        float2 ml[8], a[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int i = min(i0 + j * WPR, nc - 1);
          const float* row = reinterpret_cast<const float*>(slots) + ((size_t)(cf + i + u) * NR + R) * RW;
          ml[j] = __ldcg(reinterpret_cast<const float2*>(row + D));
          a[j] = __ldcg(reinterpret_cast<const float2*>(row + 2 * lane));
        }
        float M = m;
#pragma unroll
        for (int j = 0; j < 8; ++j) {   // padding entries (i >= nc): zeroed, never weighted by 0
          if (i0 + j * WPR >= nc) { ml[j] = make_float2(NEG, 0.f); a[j] = make_float2(0.f, 0.f); }
          M = fmaxf(M, ml[j].x);
        }
        const float x = ex2(m - M);
        l *= x; o.x *= x; o.y *= x;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float y = ex2(ml[j].x - M);
          l += y * ml[j].y;
          o.x += y * a[j].x;
          o.y += y * a[j].y;
        }
        m = M;
      }
#else
      for (int i0 = wi; i0 < nc; i0 += 4 * WPR) {
        uint64_t wml[4][2], wo[4][2];
        bool ok;
        do {   // every word carries the tag (relaxed stores of one partial may land in any order)
          ok = true;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int i = min(i0 + j * WPR, nc - 1);
            const uint64_t* row = slots + ((size_t)(cf + i + u) * NR + R) * RW;
            asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(wml[j][0]), "=l"(wml[j][1]) : "l"(row + D) : "memory");
            asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(wo[j][0]), "=l"(wo[j][1]) : "l"(row + 2 * lane) : "memory");
          }
#pragma unroll
          for (int j = 0; j < 4; ++j)
            ok = ok && (i0 + j * WPR >= nc || ((uint32_t)(wml[j][0] >> 32) == tag && (uint32_t)(wml[j][1] >> 32) == tag &&
                                               (uint32_t)(wo[j][0] >> 32) == tag && (uint32_t)(wo[j][1] >> 32) == tag));
        } while (Q1_MUTANT == 0 && !__all_sync(0xffffffffu, ok));
        // padding entries (i >= nc) re-read a slot this batch did not verify: zero them, never weight them by 0
        float mj[4], lj[4], oj0[4], oj1[4], M = m;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const bool v = i0 + j * WPR < nc;
          mj[j] = v ? __uint_as_float((uint32_t)wml[j][0]) : NEG;
          lj[j] = v ? __uint_as_float((uint32_t)wml[j][1]) : 0.f;
          oj0[j] = v ? __uint_as_float((uint32_t)wo[j][0]) : 0.f;
          oj1[j] = v ? __uint_as_float((uint32_t)wo[j][1]) : 0.f;
          M = fmaxf(M, mj[j]);
        }
        const float x = ex2(m - M);
        l *= x; o.x *= x; o.y *= x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float y = ex2(mj[j] - M);
          l += y * lj[j];
          o.x += y * oj0[j];
          o.y += y * oj1[j];
        }
        m = M;
      }
#endif
    }
    if (!Q1_PRO) stamp(p, 7);
    if (Q1_PRO == 2 && k == 0) stamp(p, 6);
    reinterpret_cast<float2*>(red + warp * RW)[lane] = o;
    if (lane == 0) *reinterpret_cast<float2*>(red + warp * RW + D) = make_float2(m, l);
    __syncthreads();
    if (wi == 0 && ri < nrow) {
      float M = NEG;
      for (int w = warp; w < warp + WPR; ++w) M = fmaxf(M, red[w * RW + D]);
      float L = 0.f;
      float2 O = make_float2(0.f, 0.f);
      for (int w = warp; w < warp + WPR; ++w) {
        const float y = ex2(red[w * RW + D] - M);
        const float2 a = reinterpret_cast<const float2*>(red + w * RW)[lane];
        L += y * red[w * RW + D + 1];
        O.x += y * a.x; O.y += y * a.y;
      }
      const float inv = __fdividef(vscale, L);
      const float a0 = O.x * inv, a1 = O.y * inv;
      const float r = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.0f / D) + RMS_EPS);
#if Q1_GPRE
      const float2 gg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gsm + ((u == u_lo ? 0 : 1) * NR + R) * D + 2 * lane));
#else
      const float2 gg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gsm + ri * D + 2 * lane));
#endif
      *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)ub0 * (p.hq * D) + (upr * NR + R) * D + 2 * lane) =
          __floats2bfloat162_rn(__fdividef(a0 * r, 1.0f + __expf(-gg.x)), __fdividef(a1 * r, 1.0f + __expf(-gg.y)));
    }
    __syncthreads();
    // every publisher of u read gen_u before its partial carried the tag: the next call's generation
#if Q1_TICKET
    (void)gen; (void)tag;
    if (tid == 0) {
      const int prev = atomicAdd(p.tickets + u, 1);
      if (prev == nc + NF - 1) atomicExch(p.tickets + u, 0);   // every publisher and finisher is past it: reset
    }
#else
    if (tid == 0) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p.tickets + u), "r"(gen) : "memory");
#endif
    if (Q1_PRO == 2 && k == 0) stamp(p, 7);
  }
  if (!Q1_PRO) stamp(p, 4);
}

// ================================================================ pair slide kernel (window layers, many units)
// One CTA per (request, KV-head pair, key split): both heads' 128-byte cache rows per key (the per-head slide kernel
// gathers 64-byte half-rows, whose row rate caps the gather bandwidth). The NS CTAs of a unit are plain CTAs (padded
// to one per SM) that meet in global memory: each publishes its CTA partial, an acq_rel ticket elects the last
// arriver, which merges the NS partials and applies the epilogue. Warps own contiguous key ranges (rings of S stages
// of 16 keys, K and V tiles as in the full kernel), two head states each.
constexpr int PW = 8;   // warps per pair-slide CTA
__host__ __device__ inline size_t slidep_smem(int window, int NS) {
  int lns = 0;
  while ((1 << lns) < NS) ++lns;
  const SGeom gm = slide_geom<PW>(window, lns);
  const size_t rings = (size_t)PW * gm.S * STAGE, parts = (size_t)PW * NR * RW * 4;
  return rings > parts ? rings : parts;
}
__global__ void __launch_bounds__(PW * 32, 1) slidep_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  const int NS = gridDim.x, rank = blockIdx.x, pair = blockIdx.y, b = blockIdx.z, npairs = gridDim.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int seq = p.seq_lens[b];                       // cold trip 1
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const SGeom gw = slide_geom<PW>(p.window, 31 - __clz(NS));
  const int S = gw.S;
  uint8_t* ring = smem + (size_t)warp * S * STAGE;
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  const int R = tid >> 4, c4 = tid & 15;               // merge / epilogue item: row R (q head pair * 16 + R), dims 4 c4
  static_assert(PW * 32 == NR * 16, "pair slide kernel: one merge item per thread");
  uint4 qr[2][2];
  uint2 nkr = make_uint2(0, 0), nvr = make_uint2(0, 0), graw = make_uint2(0, 0);
  int64_t pos = 0, loc = 0;
  auto qkv_loads = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4* src = reinterpret_cast<const uint4*>(qrow + ((pair * 2 + h) * G + g) * D + 16 * t);
      qr[h][0] = src[0];
      qr[h][1] = src[1];
    }
    const int kvh = pair * 2 + (lane >> 4), d0 = 4 * (lane & 15);
    nkr = *reinterpret_cast<const uint2*>(qrow + (p.hq + kvh) * D + d0);
    nvr = *reinterpret_cast<const uint2*>(qrow + (p.hq + p.hkv + kvh) * D + d0);
    pos = p.positions[b];
    loc = p.cache_loc[b];
    graw = *reinterpret_cast<const uint2*>(gate_ptr(p, b, pair * NR + R) + 4 * c4);
  };
  if (!p.pdl) qkv_loads();
  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  const int base = max(0, seq - (p.window - 1)), span = seq - base, nkeys = span + 1;
  const int c0 = min(rank << gw.lkpc, nkeys), c1 = min(c0 + (1 << gw.lkpc), nkeys);
  const int k0 = min(c0 + warp * gw.kpw, c1), k1 = min(k0 + gw.kpw, c1);
  const int mt = (k1 - k0 + KT - 1) >> 4;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  auto pages = [&](int (&pe)[4], int tile) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int kk = k0 + tile * KT + (lane >> 3) + 4 * q;
      pe[q] = (kk < k1 && kk < span) ? __ldg(pt + ((base + kk) >> pshift)) : -1;
    }
  };
  const uint32_t rs = (uint32_t)p.hkv * D;
  const int c = lane & 7;
  const uint8_t* kb = p.k_cache + pair * 2 * D + c * 16;
  const uint8_t* vb = p.v_cache + pair * 2 * D + c * 16;
  const uint32_t ring0 = smem_u32(ring);
  auto issue = [&](int slot, const int (&pe)[4], int tile) {
    const uint32_t st = ring0 + slot * STAGE;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jr = (lane >> 3) + 4 * q, kk = k0 + tile * KT + jr;
      if (kk == span && kk < k1) continue;             // the new token's slot: written from registers
      const bool v = pe[q] >= 0;
      const uint32_t row = v ? (((uint32_t)pe[q] << pshift) + ((base + kk) & pmask)) : 0u;
      const size_t off = (size_t)row * rs;
      cp_async16(st + kswz(jr, c), kb + off, v);
      cp_async16(st + TILE + vswz(jr, c), vb + off, v);
    }
  };
  int pe[SMAX][4];
#pragma unroll
  for (int i = 0; i < SMAX; ++i)
    if (i < S) pages(pe[i], i);                        // trip 2
  const bool rope = p.rope_theta != 0.0f;
  HS s0, s1;
  hs_init(s0);
  hs_init(s1);
  const bool own_new = span >= k0 && span < k1;
  const int tnew = (span - k0) >> 4, jnew = (span - k0) & (KT - 1);
  uint32_t nk8 = 0, nv8 = 0;
  // pass 0: the first gathers (then griddepcontrol.wait); pass 1: q / new-row prep under their trip
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      if (p.pdl) qkv_loads();
      const float2 csl = rope ? rope_cs(p, lane, pos) : make_float2(1.f, 0.f);
      const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
      q_math(s0, qr[0][0], qr[0][1], rope, csl, sc, lane);
      q_math(s1, qr[1][0], qr[1][1], rope, csl, sc, lane);
      if (own_new) {   // the new token (lane l: head l >> 4, dims 4 (l & 15) .. +3) -> cache
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.y));
        float ss = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
        float x0 = k01.x * rn, x1 = k01.y * rn, x2 = k23.x * rn, x3 = k23.y * rn;
        const int i0 = 2 * (lane & 15);
        const float cs0 = __shfl_sync(0xffffffffu, csl.x, i0), sn0 = __shfl_sync(0xffffffffu, csl.y, i0);
        const float cs1 = __shfl_sync(0xffffffffu, csl.x, i0 + 1), sn1 = __shfl_sync(0xffffffffu, csl.y, i0 + 1);
        if (rope) {
          const float y0 = x0 * cs0 - x1 * sn0, y1 = x0 * sn0 + x1 * cs0;
          const float y2 = x2 * cs1 - x3 * sn1, y3 = x2 * sn1 + x3 * cs1;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
        nk8 = fp8x2(x0 * ik, x1 * ik) | (fp8x2(x2 * ik, x3 * ik) << 16);
        nv8 = fp8x2(v01.x * iv, v01.y * iv) | (fp8x2(v23.x * iv, v23.y * iv) << 16);
        const size_t off = (size_t)loc * rs + pair * 2 * D + 4 * lane;
        *reinterpret_cast<uint32_t*>(p.k_cache + off) = nk8;
        *reinterpret_cast<uint32_t*>(p.v_cache + off) = nv8;
      }
    } else {
#pragma unroll
      for (int i = 0; i < SMAX; ++i) {
        if (i < S) {
          if (i < mt) issue(i, pe[i], i);
          cp_async_commit();
        }
      }
      stamp(p, 1);
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
  }
  auto new_to_smem = [&](int slot) {
    uint8_t* st = ring + slot * STAGE;
    *reinterpret_cast<uint32_t*>(st + kswz(jnew, lane >> 2) + 4 * (lane & 3)) = nk8;
    *reinterpret_cast<uint32_t*>(st + TILE + vswz(jnew, lane >> 2) + 4 * (lane & 3)) = nv8;
  };
  if (own_new && tnew < S) new_to_smem(tnew);
  int pn[4];
  if (mt > S) pages(pn, S);
  stamp(p, 5);
  for (int i = 0; i < mt; ++i) {
    cp_wait_dyn(S - 1);
    __syncwarp();
    if (i == 0) stamp(p, 6);
    const int slot = i % S;
    const uint8_t* kt = ring + slot * STAGE;
    const uint8_t* vt = kt + TILE;
    const int nv = min(KT, k1 - k0 - i * KT), ch = g >> 1, inb = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      HS& s = h ? s1 : s0;
      head_step(s, *reinterpret_cast<const uint4*>(kt + kswz(g, h * 4 + t)), *reinterpret_cast<const uint4*>(kt + kswz(g + 8, h * 4 + t)),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 1, h * 4 + ch) + inb),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 8, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 9, h * 4 + ch) + inb),
                nv, lane);
    }
    __syncwarp();
    if (i + S < mt) {
      issue(slot, pn, i + S);
      if (own_new && tnew == i + S) new_to_smem(slot);
      if (i + S + 1 < mt) pages(pn, i + S + 1);
    }
    cp_async_commit();
  }
  cp_async_wait<0>();
  stamp(p, 2);
  __syncthreads();                                     // every ring drained: the warp partials alias them
  float* wp = reinterpret_cast<float*>(smem);
  hs_store(s0, wp + warp * NR * RW, lane);
  hs_store(s1, wp + (warp * NR + G) * RW, lane);
  __syncthreads();
  float cm = NEG, clv = 0.f;
  float4 co = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < PW; ++w) cm = fmaxf(cm, wp[(w * NR + R) * RW + D]);   // two passes: no serial ex2 chain
#pragma unroll
  for (int w = 0; w < PW; ++w) {
    const float* row = wp + (w * NR + R) * RW;
    const float y = ex2(row[D] - cm);
    const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
    clv += y * row[D + 1];
    co.x += y * a.x; co.y += y * a.y; co.z += y * a.z; co.w += y * a.w;
  }
  const int qh = pair * NR + R;
  if (NS == 1) {
    epi4(p, b, qh, c4, clv, co, graw, vscale, true);
    return;
  }
  __shared__ int s_last;
  float* slots = p.ws + (size_t)(b * npairs + pair) * NS * NR * RW;
  {
    float* row = slots + (rank * NR + R) * RW;
    __stcg(reinterpret_cast<float4*>(row + 4 * c4), co);
    if (c4 == 0) __stcg(reinterpret_cast<float2*>(row + D), make_float2(cm, clv));
  }
  __syncthreads();
  stamp(p, 3);
  if (tid == 0) {   // release (this CTA's partial, ordered by the barrier) + acquire (the earlier arrivers')
    int* tk = p.tickets + b * npairs + pair;
    int prev;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tk) : "memory");
    if (prev == NS - 1 && Q1_MUTANT != 4) *tk = 0;   // every CTA of the unit has arrived: reset for the next call
    s_last = Q1_MUTANT == 5 ? rank == 0 : prev == NS - 1;
  }
  __syncthreads();
  if (!s_last) return;
  float m, l;
  float4 o;
  merge_slots(slots + R * RW, NR * RW, NS, c4, m, l, o);
  epi4(p, b, qh, c4, l, o, graw, vscale, true);
  stamp(p, 4);
}

// ================================================================ full-layer split kernel (few (request, pair) units)
// One CTA per (request, KV-head pair, key split), NS = SMs / units CTAs per unit (plain CTAs, one per SM), the pair's
// 128-byte rows, 8 warps with contiguous key ranges and rings of 4 stages (the pair slide kernel's loop). Each CTA
// publishes its partial (16 rows); an acq_rel ticket makes the last NF = min(NS, 16) arrivers the finishers: finisher f
// waits until all NS partials are published, stages rows f, f + NF, ... of every partial into smem (cp.async: one L2
// round trip), merges them (16 groups x 16 lanes, then one warp) and applies the epilogue. The finishers count
// themselves out on the same ticket; the last one resets it.
constexpr int FSW = 8;   // warps per full-split CTA
constexpr int FSS = 4;   // ring stages per warp
__host__ __device__ constexpr size_t fsplit_smem() { return (size_t)FSW * FSS * STAGE; }
static_assert((size_t)FSW * NR * RW * 4 <= fsplit_smem(), "full split: warp partials alias the rings");
__global__ void __launch_bounds__(FSW * 32, 1) fsplit_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ uint2 gsm[NR * 16];   // gate of every row (any CTA may finish any row): row R, dims 4 c4
  __shared__ int s_fi;
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  const int NS = gridDim.x, rank = blockIdx.x, pair = blockIdx.y, b = blockIdx.z, npairs = gridDim.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int seq = p.seq_lens[b];                       // cold trip 1
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  constexpr int S = FSS;
  uint8_t* ring = smem + (size_t)warp * S * STAGE;
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  const int R = tid >> 4, c4 = tid & 15;               // CTA-merge item: row R (q head pair * 16 + R), dims 4 c4
  static_assert(FSW * 32 == NR * 16, "full split: one merge item per thread");
  uint4 qr[2][2];
  uint2 nkr = make_uint2(0, 0), nvr = make_uint2(0, 0);
  int64_t pos = 0, loc = 0;
  auto qkv_loads = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4* src = reinterpret_cast<const uint4*>(qrow + ((pair * 2 + h) * G + g) * D + 16 * t);
      qr[h][0] = src[0];
      qr[h][1] = src[1];
    }
    const int kvh = pair * 2 + (lane >> 4), d0 = 4 * (lane & 15);
    nkr = *reinterpret_cast<const uint2*>(qrow + (p.hq + kvh) * D + d0);
    nvr = *reinterpret_cast<const uint2*>(qrow + (p.hq + p.hkv + kvh) * D + d0);
    pos = p.positions[b];
    loc = p.cache_loc[b];
    gsm[tid] = *reinterpret_cast<const uint2*>(gate_ptr(p, b, pair * NR + R) + 4 * c4);
  };
  if (!p.pdl) qkv_loads();
  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  const int span = seq, nkeys = span + 1;              // every cached key + the new token
  const int kpc = ((nkeys + NS - 1) / NS + KT - 1) & ~(KT - 1);
  const int kpw = ((kpc + FSW - 1) / FSW + KT - 1) & ~(KT - 1);
  const int c0 = min(rank * kpc, nkeys), c1 = min(c0 + kpc, nkeys);
  const int k0 = min(c0 + warp * kpw, c1), k1 = min(k0 + kpw, c1);
  const int mt = (k1 - k0 + KT - 1) >> 4;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  auto pages = [&](int (&pe)[4], int tile) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int kk = k0 + tile * KT + (lane >> 3) + 4 * q;
      pe[q] = (kk < k1 && kk < span) ? __ldg(pt + (kk >> pshift)) : -1;
    }
  };
  const uint32_t rs = (uint32_t)p.hkv * D;
  const int c = lane & 7;
  const uint8_t* kb = p.k_cache + pair * 2 * D + c * 16;
  const uint8_t* vb = p.v_cache + pair * 2 * D + c * 16;
  const uint32_t ring0 = smem_u32(ring);
  auto issue = [&](int slot, const int (&pe)[4], int tile) {
    const uint32_t st = ring0 + slot * STAGE;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jr = (lane >> 3) + 4 * q, kk = k0 + tile * KT + jr;
      if (kk == span && kk < k1) continue;             // the new token's slot: written from registers
      const bool v = pe[q] >= 0;
      const uint32_t row = v ? (((uint32_t)pe[q] << pshift) + (kk & pmask)) : 0u;
      const size_t off = (size_t)row * rs;
      cp_async16(st + kswz(jr, c), kb + off, v);
      cp_async16(st + TILE + vswz(jr, c), vb + off, v);
    }
  };
  int pe[S][4];
#pragma unroll
  for (int i = 0; i < S; ++i) pages(pe[i], i);         // trip 2
  const bool rope = p.rope_theta != 0.0f;
  HS s0, s1;
  hs_init(s0);
  hs_init(s1);
  const bool own_new = span >= k0 && span < k1;
  const int tnew = (span - k0) >> 4, jnew = (span - k0) & (KT - 1);
  uint32_t nk8 = 0, nv8 = 0;
  for (int pass = 0; pass < 2; ++pass) {   // pass 0: the first gathers, griddepcontrol.wait; pass 1: prep under them
    if (pass == 1) {
      if (p.pdl) qkv_loads();
      const float2 csl = rope ? rope_cs(p, lane, pos) : make_float2(1.f, 0.f);
      const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
      q_math(s0, qr[0][0], qr[0][1], rope, csl, sc, lane);
      q_math(s1, qr[1][0], qr[1][1], rope, csl, sc, lane);
      if (own_new) {   // the new token (lane l: head l >> 4, dims 4 (l & 15) .. +3) -> cache
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.y));
        float ss = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
        float x0 = k01.x * rn, x1 = k01.y * rn, x2 = k23.x * rn, x3 = k23.y * rn;
        const int i0 = 2 * (lane & 15);
        const float cs0 = __shfl_sync(0xffffffffu, csl.x, i0), sn0 = __shfl_sync(0xffffffffu, csl.y, i0);
        const float cs1 = __shfl_sync(0xffffffffu, csl.x, i0 + 1), sn1 = __shfl_sync(0xffffffffu, csl.y, i0 + 1);
        if (rope) {
          const float y0 = x0 * cs0 - x1 * sn0, y1 = x0 * sn0 + x1 * cs0;
          const float y2 = x2 * cs1 - x3 * sn1, y3 = x2 * sn1 + x3 * cs1;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
        nk8 = fp8x2(x0 * ik, x1 * ik) | (fp8x2(x2 * ik, x3 * ik) << 16);
        nv8 = fp8x2(v01.x * iv, v01.y * iv) | (fp8x2(v23.x * iv, v23.y * iv) << 16);
        const size_t off = (size_t)loc * rs + pair * 2 * D + 4 * lane;
        *reinterpret_cast<uint32_t*>(p.k_cache + off) = nk8;
        *reinterpret_cast<uint32_t*>(p.v_cache + off) = nv8;
      }
    } else {
#pragma unroll
      for (int i = 0; i < S; ++i) {
        if (i < mt) issue(i, pe[i], i);
        cp_async_commit();
      }
      stamp(p, 1);
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
  }
  auto new_to_smem = [&](int slot) {
    uint8_t* st = ring + slot * STAGE;
    *reinterpret_cast<uint32_t*>(st + kswz(jnew, lane >> 2) + 4 * (lane & 3)) = nk8;
    *reinterpret_cast<uint32_t*>(st + TILE + vswz(jnew, lane >> 2) + 4 * (lane & 3)) = nv8;
  };
  if (own_new && tnew < S) new_to_smem(tnew);
  int pn[4];
  if (mt > S) pages(pn, S);
  if (Q1_PRO != 3) stamp(p, 5);
  for (int i = 0; i < mt; ++i) {
    cp_async_wait<S - 1>();
    __syncwarp();
    if (i == 0 && Q1_PRO != 3) stamp(p, 6);
    const int slot = i & (S - 1);
    const uint8_t* kt = ring + slot * STAGE;
    const uint8_t* vt = kt + TILE;
    const int nv = min(KT, k1 - k0 - i * KT), ch = g >> 1, inb = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      HS& s = h ? s1 : s0;
      head_step(s, *reinterpret_cast<const uint4*>(kt + kswz(g, h * 4 + t)), *reinterpret_cast<const uint4*>(kt + kswz(g + 8, h * 4 + t)),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 1, h * 4 + ch) + inb),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 8, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 9, h * 4 + ch) + inb),
                nv, lane);
    }
    __syncwarp();
    if (i + S < mt) {
      issue(slot, pn, i + S);
      if (own_new && tnew == i + S) new_to_smem(slot);
      if (i + S + 1 < mt) pages(pn, i + S + 1);
    }
    cp_async_commit();
  }
  cp_async_wait<0>();
  stamp(p, 2);
  __syncthreads();                                     // every ring drained: the warp partials alias them
  float* wp = reinterpret_cast<float*>(smem);
  hs_store(s0, wp + warp * NR * RW, lane);
  hs_store(s1, wp + (warp * NR + G) * RW, lane);
  __syncthreads();
  float cm = NEG, clv = 0.f;
  float4 co = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < FSW; ++w) cm = fmaxf(cm, wp[(w * NR + R) * RW + D]);   // two passes: no serial ex2 chain
#pragma unroll
  for (int w = 0; w < FSW; ++w) {
    const float* row = wp + (w * NR + R) * RW;
    const float y = ex2(row[D] - cm);
    const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
    clv += y * row[D + 1];
    co.x += y * a.x; co.y += y * a.y; co.z += y * a.z; co.w += y * a.w;
  }
  if (NS == 1) {
    epi4(p, b, pair * NR + R, c4, clv, co, gsm[tid], vscale, true);
    return;
  }
  // partial rows of RB bytes: layout 0 [NS][16 rows] fp32 (O 64, m, l); 1 [16 rows][NS] fp32 (a finisher's rows are
  // contiguous); 2 [16 rows][NS] with O / l in fp16 (128 B) + (m, l) fp32
  constexpr int RB = Q1_FS_LAYOUT == 2 ? 144 : RW * 4, MOFF = Q1_FS_LAYOUT == 2 ? 128 : D * 4;
  uint8_t* slots = reinterpret_cast<uint8_t*>(p.ws) + (size_t)(b * npairs + pair) * NS * NR * RB;
  {
    uint8_t* row = slots + (Q1_FS_LAYOUT == 0 ? (size_t)rank * NR + R : (size_t)R * NS + rank) * RB;
    if (Q1_FS_LAYOUT == 2) {
      const float inv = clv > 0.f ? __fdividef(1.0f, clv) : 0.f;
      __stcg(reinterpret_cast<uint2*>(row + 8 * c4), make_uint2(pack_f16x2(co.x * inv, co.y * inv), pack_f16x2(co.z * inv, co.w * inv)));
    } else {
      __stcg(reinterpret_cast<float4*>(row + 16 * c4), co);
    }
    if (c4 == 0) __stcg(reinterpret_cast<float2*>(row + MOFF), make_float2(cm, clv));
  }
  __syncthreads();
  stamp(p, 3);
  const int NF = min(NS, NR);
  int* tk = p.tickets + b * npairs + pair;
  if (tid == 0) {   // release (this CTA's partial, ordered by the barrier) + acquire (the earlier arrivers')
    int prev;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tk) : "memory");
    s_fi = prev - (NS - NF);   // >= 0: finisher index (the last NF arrivers)
  }
  __syncthreads();
  const int fi = s_fi;
  if (fi < 0) return;
  if (tid == 0 && Q1_MUTANT != 6) {   // wait for the last arrival (the finishers arrive last, so they are resident)
    int v;
    do {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(tk) : "memory");
    } while (v < NS);
  }
  __syncthreads();
  stamp(p, 4);
  uint8_t* stg = smem;                                 // [NS][RB] the row's partials
  float* red = reinterpret_cast<float*>(smem + (size_t)NS * RB);   // [16 groups][16 lanes][6]
  for (int Rf = fi; Rf < NR; Rf += NF) {
    const uint32_t s0a = smem_u32(stg);
    if (Q1_FS_LAYOUT == 0) {
      for (int i = tid; i < NS * (RB / 16); i += FSW * 32) {
        const int k = i / (RB / 16), j = i - k * (RB / 16);
        cp_async16(s0a + 16 * i, slots + ((size_t)k * NR + Rf) * RB + 16 * j, true);
      }
    } else {
      const uint8_t* src = slots + (size_t)Rf * NS * RB;
      for (int i = tid; i < NS * (RB / 16); i += FSW * 32) cp_async16(s0a + 16 * i, src + 16 * i, true);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    if (Q1_PRO == 3) stamp(p, 5);
    {   // group grp = tid / 16 merges partials grp, grp + 16, ... for dims 4 c4 (two passes: no serial ex2 chain)
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k = R; k < NS; k += 16) m = fmaxf(m, *reinterpret_cast<const float*>(stg + k * RB + MOFF));
      for (int k = R; k < NS; k += 16) {
        const uint8_t* row = stg + k * RB;
        const float2 ml = *reinterpret_cast<const float2*>(row + MOFF);
        float4 a;
        float y = ex2(ml.x - m);
        if (Q1_FS_LAYOUT == 2) {   // O / l: weight by l
          const uint2 h = *reinterpret_cast<const uint2*>(row + 8 * c4);
          const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
          const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
          a = make_float4(a01.x, a01.y, a23.x, a23.y);
          y *= ml.y;
          l += y;
        } else {
          a = *reinterpret_cast<const float4*>(row + 16 * c4);
          l += y * ml.y;
        }
        o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
      }
      float* rd = red + (R * 16 + c4) * 6;
      rd[0] = m; rd[1] = l; rd[2] = o.x; rd[3] = o.y; rd[4] = o.z; rd[5] = o.w;
    }
    __syncthreads();
    if (Q1_PRO == 3) stamp(p, 6);
    if (warp == 0) {   // lanes 0-15: the 16 groups of dims 4 (lane & 15); lanes 16-31 mirror them (no store)
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k = 0; k < 16; ++k) m = fmaxf(m, red[(k * 16 + (lane & 15)) * 6]);
      for (int k = 0; k < 16; ++k) {
        const float* rd = red + (k * 16 + (lane & 15)) * 6;
        const float y = ex2(rd[0] - m);
        l += y * rd[1];
        o.x += y * rd[2]; o.y += y * rd[3]; o.z += y * rd[4]; o.w += y * rd[5];
      }
      epi4(p, b, pair * NR + Rf, lane & 15, l, o, gsm[Rf * 16 + (lane & 15)], vscale, lane < 16);
    }
    __syncthreads();
  }
  stamp(p, 7);
  if (tid == 0) {   // count this finisher out; the last one resets the ticket for the next call
    const int prev = atomicAdd(tk, 1);
    if (prev == NS + NF - 1 && Q1_MUTANT != 7) atomicExch(tk, 0);
  }
}

}  // namespace q1

// ---------------------------------------------------------------- host launcher
inline size_t attn_smem_bytes() { return sizeof(Smem); }

template <int L>
inline void attn_set_attr() {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(attn_kernel<L>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_ONE_PER_SM); cudaFuncSetAttribute(attn_kernel<L>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(attn_kernel<L>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    done = true;
  }
}

inline int attn_num_sms() {
  static int n = 0;
  if (!n) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev); }
  return n;
}
inline size_t attn_smem_for(int batch, int hkv, int nsplit) {
  (void)batch; (void)hkv; (void)nsplit;
  return sizeof(Smem);
}
static_assert(sizeof(Smem) <= SMEM_ONE_PER_SM, "smem");
template <int L>
inline bool attn_clusters_fit_t(int batch, int hkv, int nsplit, int cl) {
  attn_set_attr<L>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(nsplit, hkv / 2, batch);
  cfg.blockDim = dim3(NTHREADS, 1, 1);
  cfg.dynamicSmemBytes = attn_smem_for(batch, hkv, nsplit);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, attn_kernel<L>, &cfg) != cudaSuccess) { cudaGetLastError(); return false; }
  return n >= batch * (hkv / 2) * (nsplit / cl);
}
template <int L>
inline int attn_choose_cluster_t(int batch, int hkv, int nsplit) {
  if (nsplit <= 1 || nsplit > MAX_CL_NP || (L != 1 && nsplit > MAX_CL)) return 0;
  return attn_clusters_fit_t<L>(batch, hkv, nsplit, nsplit) ? nsplit : 0;
}
inline int attn_choose_cluster(int batch, int q_len, int hkv, int nsplit) {
  return q_len == 1 ? attn_choose_cluster_t<1>(batch, hkv, nsplit) : attn_choose_cluster_t<8>(batch, hkv, nsplit);
}

// v9's plan (q_len 8; q_len 1 fallback when the v10 kernels do not apply)
inline void attn_plan_v9(int batch, int q_len, int hkv, int window, int max_kv, int num_sms, int* nsplit, int* cluster) {
  int ns = attn_choose_nsplit(batch, q_len, hkv, window, max_kv, num_sms);
  if (q_len == 1 && window && ns == MAX_CL) {
    const int tiles = (window - 1 + TN - 1) / TN;
    if (tiles >= 2 * MAX_CL_NP && attn_choose_cluster(batch, q_len, hkv, MAX_CL_NP)) ns = MAX_CL_NP;
  }
  if (q_len == 1 && !window && ns > GROUP) {
    int n8 = (ns / MAX_CL) * MAX_CL;
    while (n8 > GROUP && !attn_clusters_fit_t<1>(batch, hkv, n8, MAX_CL)) n8 -= MAX_CL;
    if (n8 > GROUP && n8 / MAX_CL <= GROUP * GROUP) { *nsplit = n8; *cluster = MAX_CL; return; }
  }
  *nsplit = ns;
  *cluster = attn_choose_cluster(batch, q_len, hkv, ns);
}

// ---- q_len 1 (v10) host side
namespace q1 {
constexpr int SNW = 8;   // slide kernel warps per CTA
#ifndef Q1_SLIDE_MAX_UNITS
#define Q1_SLIDE_MAX_UNITS 66   // window layers with more (request, KV head) units take the full kernel
#endif
#ifndef Q1_SLIDE_MIN_CL
#define Q1_SLIDE_MIN_CL 2       // the slide kernel only with clusters of at least this many CTAs per unit
#endif
#ifndef Q1_SLIDE_PAD
#define Q1_SLIDE_PAD 0          // 1: request > 114 KB smem so that no two slide CTAs share an SM
#endif
#ifndef Q1_FSPLIT_MAXU
#define Q1_FSPLIT_MAXU 1        // full layers with at most this many (request, pair) units: full-split kernel
#endif
#ifndef Q1_SLIDE_PAIR
#define Q1_SLIDE_PAIR 1         // window layers with >= Q1_SLIDE_PAIR_MINU (request, pair) units: pair slide kernel
#endif
#ifndef Q1_SLIDE_PAIR_MINU
#define Q1_SLIDE_PAIR_MINU 32
#endif
#ifndef Q1_SLIDE_SPLIT
#define Q1_SLIDE_SPLIT 1        // 1: split mode (no clusters) when the clusters would not all fit at one CTA per SM;
                                // 2: always; 0: never
#endif
inline size_t slide_smem_req(int window, int CL, bool pad = Q1_SLIDE_PAD) {
  size_t s = slide_smem<SNW>(window, CL);
  if (pad && s < 116 * 1024) s = 116 * 1024;   // > half an SM: one CTA per SM
  return s;
}
inline void slide_set_attr(size_t smem) {
  static size_t done = 0;
  if (smem > done) {
    cudaFuncSetAttribute(slide_kernel<SNW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(slide_kernel<SNW>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(slide_kernel<SNW>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    done = smem;
  }
}
inline void slidep_set_attr(size_t smem) {
  static size_t done = 0;
  if (smem > done) {
    cudaFuncSetAttribute(slidep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(slidep_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = smem;
  }
}
inline void fsplit_set_attr() {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(fsplit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fsplit_smem()); cudaFuncSetAttribute(fsplit_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
  }
}
inline void full_set_attr() {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)full_smem()); cudaFuncSetAttribute(full_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
  }
}
// all `units` clusters of CL slide CTAs resident at once (pad: at one CTA per SM)
inline bool slide_fits(int batch, int hkv, int window, int CL, bool pad = Q1_SLIDE_PAD) {
  const size_t smem = slide_smem_req(window, CL, pad);
  slide_set_attr(smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CL, hkv, batch);
  cfg.blockDim = dim3(SNW * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, slide_kernel<SNW>, &cfg) != cudaSuccess) { cudaGetLastError(); return false; }
  return n >= batch * hkv;
}
#ifndef Q1_FORCE_CL
#define Q1_FORCE_CL 0
#endif
#ifndef Q1_FULL_V9_UNITS
#define Q1_FULL_V9_UNITS 1      // full layers with at most this many (request, pair) units take v9's q_len 1 kernel
#endif
// q_len 1 plan: (nsplit, cluster) in AttnParams' encoding; false if the v10 kernels do not apply
inline bool plan(int batch, int hkv, int window, int num_sms, int* nsplit, int* cluster) {
  const int US = batch * hkv, U = batch * (hkv / 2);
  if (window && Q1_SLIDE_PAIR && U >= Q1_SLIDE_PAIR_MINU && U <= num_sms) {   // pair slide: NS = 2^k, U NS <= SMs
    int NS = 1;
    while (NS < 16 && 2 * NS * U <= num_sms) NS *= 2;
    *nsplit = NS; *cluster = MODE_PAIR + NS; return true;
  }
  if (window && US <= Q1_SLIDE_MAX_UNITS) {
    for (int CL = (Q1_FORCE_CL ? Q1_FORCE_CL : 16); CL >= Q1_SLIDE_MIN_CL; CL >>= 1) {
      if (US * CL > num_sms) continue;
      // clusters that cannot all sit at one CTA per SM double up some SMs (those CTAs then take ~2x as long):
      // split mode instead (US * CL <= num_sms plain CTAs, one per SM, merged through global memory)
      if (CL > 1 && (Q1_SLIDE_SPLIT == 2 || (Q1_SLIDE_SPLIT == 1 && !slide_fits(batch, hkv, window, CL, true)))) {
        *nsplit = CL; *cluster = MODE_SPLIT + CL; return true;
      }
      if (CL == 1 || slide_fits(batch, hkv, window, CL)) { *nsplit = CL; *cluster = MODE_SLIDE + CL; return true; }
    }
  }
  if (!window && U <= Q1_FSPLIT_MAXU) {   // few full-layer units: NS = SMs / U plain CTAs each, distributed finishers
    const int NS = num_sms / U < 199 ? num_sms / U : 199;
    *nsplit = NS; *cluster = MODE_FSPLIT + NS; return true;
  }
  if (!window && U <= Q1_FULL_V9_UNITS) return false;   // v9's cluster + ticket kernel (faster at b1 for now)
  if (U <= num_sms * FNW) { *nsplit = num_sms; *cluster = MODE_FULL; return true; }
  return false;
}
inline cudaError_t launch(const AttnParams& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  int na = 0;
  if (p.cluster >= MODE_FULL) {
    full_set_attr();
    cfg.gridDim = dim3(p.nsplit, 1, 1);
    cfg.blockDim = dim3(FNW * 32, 1, 1);
    cfg.dynamicSmemBytes = full_smem();
  } else if (p.cluster >= MODE_FSPLIT) {
    fsplit_set_attr();   // > half an SM: one CTA per SM
    cfg.gridDim = dim3(p.cluster - MODE_FSPLIT, p.hkv / 2, p.batch);
    cfg.blockDim = dim3(FSW * 32, 1, 1);
    cfg.dynamicSmemBytes = fsplit_smem();
  } else if (p.cluster >= MODE_PAIR) {
    const int NS = p.cluster - MODE_PAIR;
    size_t smem = slidep_smem(p.window, NS);
    if (smem < 116 * 1024) smem = 116 * 1024;   // > half an SM: one CTA per SM
    slidep_set_attr(smem);
    cfg.gridDim = dim3(NS, p.hkv / 2, p.batch);
    cfg.blockDim = dim3(PW * 32, 1, 1);
    cfg.dynamicSmemBytes = smem;
  } else {
    const bool split = p.cluster >= MODE_SPLIT;
    const int CL = p.cluster - (split ? MODE_SPLIT : MODE_SLIDE);
    const size_t smem = slide_smem_req(p.window, CL, split || Q1_SLIDE_PAD);
    slide_set_attr(smem);
    cfg.gridDim = dim3(CL, p.hkv, p.batch);
    cfg.blockDim = dim3(SNW * 32, 1, 1);
    cfg.dynamicSmemBytes = smem;
    if (CL > 1 && !split) {
      at[na].id = cudaLaunchAttributeClusterDimension;
      at[na].val.clusterDim.x = CL; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
      ++na;
    }
  }
  if (p.pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.stream = stream;
  cfg.attrs = at;
  cfg.numAttrs = na;
  if (p.cluster >= MODE_FULL) return cudaLaunchKernelEx(&cfg, full_kernel, p);
  if (p.cluster >= MODE_FSPLIT) return cudaLaunchKernelEx(&cfg, fsplit_kernel, p);
  if (p.cluster >= MODE_PAIR) return cudaLaunchKernelEx(&cfg, slidep_kernel, p);
  return cudaLaunchKernelEx(&cfg, slide_kernel<SNW>, p);
}
}  // namespace q1

// The plan the kernel uses (shape-only, once per shape). q_len 1: the v10 kernels (cluster = q1::MODE_SLIDE + CL with
// nsplit = CL, or q1::MODE_FULL with nsplit = grid size); q_len 8 (and the q_len 1 fallback): v9's plan.
inline void attn_plan(int batch, int q_len, int hkv, int window, int max_kv, int num_sms, int* nsplit, int* cluster) {
  if (q_len == 1 && q1::plan(batch, hkv, window, num_sms, nsplit, cluster)) return;
  attn_plan_v9(batch, q_len, hkv, window, max_kv, num_sms, nsplit, cluster);
}
static_assert(q1::MODE_FULL == 2000 && q1::MODE_SLIDE == 1000 && q1::MODE_SPLIT == 1500 && q1::MODE_PAIR == 1700 && q1::MODE_FSPLIT == 1800 && q1::NR == 16 && q1::RW == D + 4, "attn_workspace_floats");

template <int L>
inline cudaError_t attn_launch_t(const AttnParams& p, cudaStream_t stream) {
  attn_set_attr<L>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.nsplit, p.hkv / 2, p.batch);
  cfg.blockDim = dim3(NTHREADS, 1, 1);
  cfg.dynamicSmemBytes = attn_smem_for(p.batch, p.hkv, p.nsplit);
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (p.cluster) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = p.cluster; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (p.pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  return cudaLaunchKernelEx(&cfg, attn_kernel<L>, p);
}

// Launch with the plan from attn_plan (nsplit, cluster), workspace attn_workspace_floats(...) floats and
// attn_ticket_count(...) ints zeroed once (left zero after every call). p.pdl = 1: the launch carries the
// programmatic-stream-serialization attribute and the kernels issue seq_lens / page-table / KV gathers before
// griddepcontrol.wait (qkv, positions, cache_loc only after it).
inline cudaError_t attn_launch(const AttnParams& p, cudaStream_t stream) {
  if (p.q_len == 1 && p.cluster >= q1::MODE_SLIDE) {
    AttnParams q = p;   // RoPE inverse frequencies as the reference computes them: 1 / theta^(2i/64) in fp32
    for (int i = 0; i < D / 2; ++i)
      q.inv_freq[i] = p.rope_theta != 0.0f ? 1.0f / powf(p.rope_theta, (float)(2 * i) / (float)D) : 0.0f;
    return q1::launch(q, stream);
  }
  if (p.q_len == 1) return attn_launch_t<1>(p, stream);
  if (p.q_len == 8) return attn_launch_t<8>(p, stream);
  return cudaErrorInvalidValue;
}

}  // namespace muse_attn

// verify_b1 v1: Muse Spark gated attention for the q_len 8 speculative-verify block at batch 1 on H200 (sm_90a).
//
// Same contract as muse_attn (include attn_decode_vN.cuh first: AttnParams and its base helpers). Per request the 8
// new tokens' q are RMS-normalized (x qk_scale x sm_scale x log2 e x k_scale, folded into Q), RoPE'd on sliding
// layers, rounded to FP16; the 8 new K / V rows are normalized / RoPE'd / divided by the cache scale, rounded to E4M3
// (RN, satfinite), written at cache_loc and attended as the block's own last 8 keys (causal inside the block);
// out = rmsnorm(a) * sigmoid(gate), BF16 [B*8][hq*64].
//
// Units: NH = 1 (one KV head: window layers) or NH = 2 (a KV-head pair, 128-byte rows: full layers). A unit's keys
// (the attended cached span, then one extra 16-key tile holding the 8 new rows) are split over NS CTAs (plain CTAs,
// one per SM, contiguous tile ranges). A CTA has 8 warps in key groups of 2 NH warps (head h x row half r: tokens
// 4r .. 4r+3, 8 query heads each = 32 query rows); a group shares one cp.async ring of S stages of 16 keys (one
// named barrier per tile), each warp keeps its 32 rows' state in registers and computes S^T = K Q^T and O^T = V^T P^T
// with mma.sync m16n8k16 (FP8 -> FP16 by cvt.rn.f16x2.e4m3x2, FP32 accumulation, online softmax in exp2 units,
// P^T to the PV B operand by movmatrix). The key groups merge in smem; with NS > 1 every CTA publishes its rows'
// partials, an acq_rel ticket makes the last NF = min(NS, rows) arrivers finishers (finisher f: rows f, f + NF, ...,
// after every CTA has published: stage the row's NS partials and its gate into smem with cp.async, merge,
// epilogue); the finishers count out on the same ticket and the last one resets it.
// PDL: launch_dependents first; seq_lens, page-table entries and the first KV gathers before griddepcontrol.wait,
// q, the new rows, positions and gates after it.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace muse_attn {
namespace vb1 {

constexpr int L = 8;          // tokens per verify block
constexpr int KT = 16;        // keys per sub-tile
#ifndef VB1_SUB
#define VB1_SUB 2
#endif
constexpr int SUB = VB1_SUB;  // sub-tiles per tile (one softmax step and one ring stage per tile)
constexpr int RW = D + 4;     // floats per partial row: O 64, m, l, pad
#ifndef VB1_S
#define VB1_S 4
#endif
constexpr int S = VB1_S;      // ring stages per key group
constexpr float NEG = -1e30f;

#ifndef VB1_MUTANT
#define VB1_MUTANT 0   // correctness controls only: 1 finishers do not wait for the last arrival, 2 ticket never reset,
                     // 3 cluster owners do not wait for their sources
#endif
#ifndef VB1_TOUCH
#define VB1_TOUCH 0      // prologue: one load each from the workspace and ticket pages (TLB warm-up)
#endif
#ifndef VB1_PRO
#define VB1_PRO 0        // diagnostics: 1 CTA-merge phase stamps, 2 finisher phase stamps
#endif
#ifndef VB1_SLIDE_NS
#define VB1_SLIDE_NS 32  // window layers: CTAs per KV head
#endif
#ifndef VB1_CLUSTER
#define VB1_CLUSTER 0    // window layers: the NS CTAs of a head form a cluster and merge through DSMEM
#endif

#ifndef VB1_TPW1
#define VB1_TPW1 2       // tokens per warp, one-head units (4: 8 warps per CTA, 2: 16)
#endif
#ifndef VB1_TPW2
#define VB1_TPW2 2       // tokens per warp, pair units
#endif
template <int TPW>
struct QS {               // one warp: TPW tokens x 8 query heads of one KV head
  uint32_t q[TPW][8];     // B fragments of QK per token (f16x2: q row g, dims 16t + 2j, +1)
  float m[TPW][2], l[TPW][2];   // per token: query columns 2t, 2t+1
  float o[TPW][4][4];     // per token, dim m-tile i: O[2t][8g+2i], O[2t+1][8g+2i], O[2t][8g+2i+1], O[2t+1][8g+2i+1]
};
__host__ __device__ constexpr int nwarps(int tpw) { return tpw == 2 ? 16 : 8; }

__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t movm(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t e4m3x2(float a, float b) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void stamp(const AttnParams& p, int k) {
  if (p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = (size_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = gtimer();
    unsigned long long ck = clock64();
    if (k == 0) {
      uint32_t sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      ck = (ck & 0xffffffffffffull) | ((unsigned long long)sm << 48);
    }
    p.probe[c * 16 + 8 + k] = ck;
  }
}

// Tile layouts. NH = 1: K row r at 64 r; V row r in 128-byte line r >> 1, half r & 1, chunk (4 (r & 1) + c) ^ 2 ((r >> 1) & 3).
// NH = 2: K chunk c of row r at 128 r + 16 (c ^ 4 (r & 1)); V at 128 r + 16 (c ^ (r & 7)). Conflict-free fragment reads.
template <int NH>
__device__ __forceinline__ int koff(int r, int c) {
  return NH == 1 ? r * 64 + 16 * c : r * 128 + ((c ^ ((r & 1) << 2)) << 4);
}
template <int NH>
__device__ __forceinline__ int voff(int r, int c) {
  return NH == 1 ? (r >> 1) * 128 + (((((r & 1) << 2) + c) ^ (((r >> 1) & 3) << 1)) << 4) : r * 128 + ((c ^ (r & 7)) << 4);
}

// q of one token / head for the lane's B fragments (lane (g, t): q row g, dims 16t .. 16t+15), x scale, RoPE pairs.
__device__ __forceinline__ void q_frag(uint32_t (&q)[8], uint4 qa, uint4 qb, bool rope, float2 csl, float scale, int lane) {
  const int t = lane & 3;
  float x[16];
  const uint32_t w[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
    x[2 * k] = f.x;
    x[2 * k + 1] = f.y;
  }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS) * scale;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float e = x[2 * k] * rn, o = x[2 * k + 1] * rn;
    const float c = __shfl_sync(0xffffffffu, csl.x, 8 * t + k), sn = __shfl_sync(0xffffffffu, csl.y, 8 * t + k);
    if (rope) {
      const float e2 = e * c - o * sn;
      o = e * sn + o * c;
      e = e2;
    }
    q[k] = pack_f16x2(e, o);
  }
}

// One 16-key tile for the warp's 4 tokens. Mask (when `masked`): cached tile (kb >= 0: key index of row 0) row
// valid iff kb + row in [lo_j, span); the new tile (kb < 0): row valid iff row <= token j.
struct LaneOff {          // the lane's fragment offsets inside a stage (K tile, then V tile at + TILEB)
  int k0, k8, v0, v1, v8, v9;
};
template <int NH>
__device__ __forceinline__ LaneOff lane_off(int h, int lane) {
  const int g = lane >> 2, t = lane & 3, ch = g >> 1, inb = (g & 1) * 8;
  LaneOff o;
  o.k0 = koff<NH>(g, h * 4 + t);
  o.k8 = koff<NH>(g + 8, h * 4 + t);
  o.v0 = voff<NH>(2 * t, h * 4 + ch) + inb;
  o.v1 = voff<NH>(2 * t + 1, h * 4 + ch) + inb;
  o.v8 = voff<NH>(2 * t + 8, h * 4 + ch) + inb;
  o.v9 = voff<NH>(2 * t + 9, h * 4 + ch) + inb;
  return o;
}
// One tile of SUB x 16 keys (sub-tile u: K at kt + u SUBB, V at kt + u SUBB + SUBB / 2) for the warp's TPW tokens:
// one softmax step per tile. Mask (when `masked`): cached tile (kb >= 0: key index of row 0) row valid iff its key
// index is in [lo0 + j, span); the new tile (kb < 0): sub-tile 0 row valid iff row <= token j, sub-tile 1 none.
template <int NH, int TPW>
__device__ __forceinline__ void tile_step(QS<TPW>& s, const uint8_t* kt, const LaneOff& lo, int lane, int r,
                                          bool masked, int kb, int span, int lo0) {
  constexpr int SUBB = KT * 64 * NH * 2;
  const int g = lane >> 2;
  // the tokens interleaved phase by phase (independent chains: QK, max, exp, PV); K / V converted per k-step /
  // m-tile right before use (fewer live registers)
  float c[TPW][SUB][4];
#pragma unroll
  for (int u = 0; u < SUB; ++u) {
    const uint4 kg = *reinterpret_cast<const uint4*>(kt + u * SUBB + lo.k0);
    const uint4 k8 = *reinterpret_cast<const uint4*>(kt + u * SUBB + lo.k8);
    const uint32_t wg[4] = {kg.x, kg.y, kg.z, kg.w}, w8[4] = {k8.x, k8.y, k8.z, k8.w};
#pragma unroll
    for (int n = 0; n < TPW; ++n) c[n][u][0] = c[n][u][1] = c[n][u][2] = c[n][u][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t ka[4] = {fp8x2_to_f16x2(wg[ks] & 0xffff), fp8x2_to_f16x2(w8[ks] & 0xffff),
                              fp8x2_to_f16x2(wg[ks] >> 16), fp8x2_to_f16x2(w8[ks] >> 16)};
#pragma unroll
      for (int n = 0; n < TPW; ++n) mma16816(c[n][u], ka, s.q[n][2 * ks], s.q[n][2 * ks + 1]);
    }
  }
  if (masked) {
#pragma unroll
    for (int n = 0; n < TPW; ++n) {
      const int j = TPW * r + n;
#pragma unroll
      for (int u = 0; u < SUB; ++u) {
        bool v0, v8;
        if (kb < 0) {
          v0 = u == 0 && g <= j;
          v8 = false;
        } else {
          const int k = kb + 16 * u + g, lo = lo0 + j;
          v0 = k >= lo && k < span;
          v8 = k + 8 >= lo && k + 8 < span;
        }
        if (!v0) c[n][u][0] = c[n][u][1] = -INFINITY;
        if (!v8) c[n][u][2] = c[n][u][3] = -INFINITY;
      }
    }
  }
  float mx[TPW][2];
#pragma unroll
  for (int n = 0; n < TPW; ++n) {
    mx[n][0] = fmaxf(c[n][0][0], c[n][0][2]);
    mx[n][1] = fmaxf(c[n][0][1], c[n][0][3]);
#pragma unroll
    for (int u = 1; u < SUB; ++u) {
      mx[n][0] = fmaxf(mx[n][0], fmaxf(c[n][u][0], c[n][u][2]));
      mx[n][1] = fmaxf(mx[n][1], fmaxf(c[n][u][1], c[n][u][3]));
    }
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1)
#pragma unroll
    for (int n = 0; n < TPW; ++n) {
      mx[n][0] = fmaxf(mx[n][0], __shfl_xor_sync(0xffffffffu, mx[n][0], o));
      mx[n][1] = fmaxf(mx[n][1], __shfl_xor_sync(0xffffffffu, mx[n][1], o));
    }
  uint32_t bb[TPW][SUB][2];
  float al[TPW][2];
  bool moved = false;
#pragma unroll
  for (int n = 0; n < TPW; ++n) {
    const float mn0 = fmaxf(s.m[n][0], mx[n][0]), mn1 = fmaxf(s.m[n][1], mx[n][1]);
    moved |= (mn0 != s.m[n][0]) | (mn1 != s.m[n][1]);
    al[n][0] = ex2f(s.m[n][0] - mn0);
    al[n][1] = ex2f(s.m[n][1] - mn1);
    s.m[n][0] = mn0;
    s.m[n][1] = mn1;
    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int u = 0; u < SUB; ++u) {
      const float e0 = ex2f(c[n][u][0] - mn0), e1 = ex2f(c[n][u][1] - mn1), e2 = ex2f(c[n][u][2] - mn0),
                  e3 = ex2f(c[n][u][3] - mn1);
      l0 += e0 + e2;
      l1 += e1 + e3;
      bb[n][u][0] = pack_f16x2(e0, e1);
      bb[n][u][1] = pack_f16x2(e2, e3);
    }
    s.l[n][0] = s.l[n][0] * al[n][0] + l0;
    s.l[n][1] = s.l[n][1] * al[n][1] + l1;
  }
  if (__any_sync(0xffffffffu, moved)) {   // lazy O rescale: only when some running max moved
#pragma unroll
    for (int n = 0; n < TPW; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        s.o[n][i][0] *= al[n][0]; s.o[n][i][1] *= al[n][1]; s.o[n][i][2] *= al[n][0]; s.o[n][i][3] *= al[n][1];
      }
  }
#pragma unroll
  for (int n = 0; n < TPW; ++n)
#pragma unroll
    for (int u = 0; u < SUB; ++u) {
      bb[n][u][0] = movm(bb[n][u][0]);
      bb[n][u][1] = movm(bb[n][u][1]);
    }
#pragma unroll
  for (int u = 0; u < SUB; ++u) {
    const uint8_t* vt = kt + u * SUBB + SUBB / 2;
    const uint2 r0 = *reinterpret_cast<const uint2*>(vt + lo.v0);
    const uint2 r1 = *reinterpret_cast<const uint2*>(vt + lo.v1);
    const uint2 r8 = *reinterpret_cast<const uint2*>(vt + lo.v8);
    const uint2 r9 = *reinterpret_cast<const uint2*>(vt + lo.v9);
    const uint32_t v01[4] = {prmt(r0.x, r1.x, 0x5140), prmt(r0.x, r1.x, 0x7362), prmt(r0.y, r1.y, 0x5140),
                             prmt(r0.y, r1.y, 0x7362)};
    const uint32_t v89[4] = {prmt(r8.x, r9.x, 0x5140), prmt(r8.x, r9.x, 0x7362), prmt(r8.y, r9.y, 0x5140),
                             prmt(r8.y, r9.y, 0x7362)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t va[4] = {fp8x2_to_f16x2(v01[i] & 0xffff), fp8x2_to_f16x2(v01[i] >> 16),
                              fp8x2_to_f16x2(v89[i] & 0xffff), fp8x2_to_f16x2(v89[i] >> 16)};
#pragma unroll
      for (int n = 0; n < TPW; ++n) mma16816(s.o[n][i], va, bb[n][u][0], bb[n][u][1]);
    }
  }
}

// Final row sums of token n; rows (2t + e) of that token's 8 query heads -> smem rows [8][RW] (O 64, m, l).
template <int TPW>
__device__ __forceinline__ void q4_store(QS<TPW>& s, int n, float* wp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float l = s.l[n][e];
    l += __shfl_xor_sync(0xffffffffu, l, 4);
    l += __shfl_xor_sync(0xffffffffu, l, 8);
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    float* row = wp + (2 * t + e) * RW;
    reinterpret_cast<float4*>(row + 8 * g)[0] = make_float4(s.o[n][0][e], s.o[n][0][2 + e], s.o[n][1][e], s.o[n][1][2 + e]);
    reinterpret_cast<float4*>(row + 8 * g)[1] = make_float4(s.o[n][2][e], s.o[n][2][2 + e], s.o[n][3][e], s.o[n][3][2 + e]);
    if (g == 0) *reinterpret_cast<float2*>(row + D) = make_float2(s.m[n][e], l);
  }
}

// Gated output norm of one row, 4 dims per lane over an aligned 16-lane group (all 32 lanes call it).
__device__ __forceinline__ void epi(__nv_bfloat16* out, float l, float4 o, uint2 graw, float vscale, bool valid) {
  const float inv = __fdividef(vscale, l);
  const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
  float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
  for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float rr = rsqrtf(ss * (1.0f / D) + RMS_EPS);
  const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
  const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
  __nv_bfloat162 o01 = __floats2bfloat162_rn(__fdividef(a0 * rr, 1.0f + __expf(-g01.x)), __fdividef(a1 * rr, 1.0f + __expf(-g01.y)));
  __nv_bfloat162 o23 = __floats2bfloat162_rn(__fdividef(a2 * rr, 1.0f + __expf(-g23.x)), __fdividef(a3 * rr, 1.0f + __expf(-g23.y)));
  if (valid) *reinterpret_cast<uint2*>(out) = make_uint2(*reinterpret_cast<uint32_t*>(&o01), *reinterpret_cast<uint32_t*>(&o23));
}

template <int NH>
__host__ __device__ constexpr int stage_bytes() { return SUB * KT * 64 * NH * 2; }
template <int NH, int TPW>
__host__ __device__ constexpr size_t smem_bytes(int ns) {
  // [0, A): rings (NKG x S stages) | warp partials (NW x 8 TPW rows) | finisher staging (rows + gates + red)
  const size_t rings = (size_t)(nwarps(TPW) / (NH * 8 / TPW)) * S * stage_bytes<NH>();
  const size_t parts = (size_t)nwarps(TPW) * 8 * TPW * RW * 4;
  const size_t stg = (size_t)(64 * NH + ns) * RW * 4 + 16 * 128 + 16 * 16 * 6 * 4;
  size_t a = rings > parts ? rings : parts;
  if (stg > a) a = stg;
  // + the new-row tile, then (cluster mode) the receive barrier, rx [ROWS][RW], owned gates, owner red
  const size_t total = a + stage_bytes<NH>() + 128 + (size_t)64 * NH * RW * 4 + 2048 + 16 * 16 * 6 * 4;
  return total < 116 * 1024 ? 116 * 1024 : total;   // > half an SM: one CTA per SM
}

template <int NH, int TPW>
__global__ void __launch_bounds__(nwarps(TPW) * 32, 1) vb1_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_fi;
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  constexpr int NW = nwarps(TPW), GW = NH * (8 / TPW), NKG = NW / GW, STG = stage_bytes<NH>(), SUBB = STG / SUB;
  constexpr int TILEB = SUBB / 2, TK = SUB * KT;        // V offset in a sub-tile, keys per tile
  constexpr int ROWS = NH * 64, RPW = 8 * TPW;         // rows per unit, rows per warp
  const int NS = gridDim.x, rank = blockIdx.x, unit = blockIdx.y, b = blockIdx.z, nunits = gridDim.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kg = warp / GW, wi = warp % GW, h = wi % NH, r = wi / NH;   // key group, head in unit, row part
  const int kvh = unit * NH + h;
  const int seq = p.seq_lens[b];                       // cold trip 1
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const __nv_bfloat16* qkv = p.qkv + (size_t)b * L * p.qkv_stride;
  const bool clus = p.cluster >= 100;                  // the NS CTAs of a unit are a cluster: DSMEM merge
  auto gate_ptr0 = [&](int R) {
    const int hh = R >> 6, j = (R >> 3) & 7, q = R & 7;
    return qkv + (size_t)j * p.qkv_stride + (p.hq + 2 * p.hkv) * D + ((unit * NH + hh) * G + q) * D;
  };
  if (clus) {
    uint8_t* nt0 = smem + (size_t)(smem_bytes<NH, TPW>(NS) - 128 - ROWS * RW * 4 - 2048 - 16 * 16 * 6 * 4);
    if (tid == 0) {
      const uint32_t ba = smem_u32(nt0);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(ba));
      asm volatile("fence.mbarrier_init.release.cluster;");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(ba), "r"(ROWS * (D + 2) * 4));
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  // q rows (4 tokens of this warp's half, query heads kvh * 8 + g; lane: dims 16t ..) and positions: standalone now
  uint4 qr[TPW][2];
  int64_t pos4[TPW];
  // the new-row tile's inputs (CTA owning the last tile; warp j: token j, lane: dims 2 lane, +1 of each head)
  uint32_t nkr[NH], nvr[NH];
  int64_t posj = 0, locj = 0;
  bool own_new = false;
  auto q_loads = [&]() {
    if (own_new && warp < L) {
      const __nv_bfloat16* row = qkv + (size_t)warp * p.qkv_stride;
#pragma unroll
      for (int hh = 0; hh < NH; ++hh) {
        nkr[hh] = *reinterpret_cast<const uint32_t*>(row + (p.hq + unit * NH + hh) * D + 2 * lane);
        nvr[hh] = *reinterpret_cast<const uint32_t*>(row + (p.hq + p.hkv + unit * NH + hh) * D + 2 * lane);
      }
      posj = p.positions[b * L + warp];
      locj = p.cache_loc[b * L + warp];
    }
#pragma unroll
    for (int n = 0; n < TPW; ++n) {
      const int j = TPW * r + n;
      const uint4* src = reinterpret_cast<const uint4*>(qkv + (size_t)j * p.qkv_stride + (kvh * G + (lane >> 2)) * D + 16 * (lane & 3));
      qr[n][0] = src[0];
      qr[n][1] = src[1];
      pos4[n] = p.positions[b * L + j];
    }
  };
  const int W = p.window;
  const int base = W ? max(0, seq - (W - 1)) : 0, span = seq - base;   // attended cached keys [base, seq)
  const int T = (span + TK - 1) / TK + 1;              // cached tiles + the new-row tile (last)
  const int t0 = (int)((long long)rank * T / NS), t1 = (int)((long long)(rank + 1) * T / NS);
  own_new = t1 == T;
  if (!p.pdl) q_loads();
  const int gt0 = t0 + (t1 - t0) * kg / NKG, gt1 = t0 + (t1 - t0) * (kg + 1) / NKG, nt = gt1 - gt0;
  const int lo0 = W ? span - W + 1 : -(1 << 30);       // query j attends cached key k >= lo0 + j
  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  // the group's gathers: thread gt copies 16-byte chunk cc of row rr of a tile's K and V (GW * 32 == 16 CPR), or of
  // K (kv 0) or V (kv 1) only (GW * 32 == 32 CPR)
  const int gt = tid - kg * GW * 32;
  constexpr int CPR = 4 * NH, KVB = GW * 32 == 32 * CPR ? 1 : 0;   // chunks per row; one of K / V per thread
  static_assert(GW * 32 == 16 * CPR || GW * 32 == 32 * CPR, "gather mapping");
  const int kv = KVB ? gt / (16 * CPR) : 0, gq = KVB ? gt % (16 * CPR) : gt;
  const int rr = gq / CPR, cc = gq % CPR;
  const uint32_t rs = (uint32_t)p.hkv * D;
  const uint8_t* kbp = p.k_cache + unit * NH * D + cc * 16;
  const uint8_t* vbp = p.v_cache + unit * NH * D + cc * 16;
  uint8_t* ring = smem + (size_t)kg * S * STG;
  const uint32_t ring0 = smem_u32(ring);
  struct PG { int e[SUB]; };
  auto page = [&](int i) -> PG {                       // group-local tile i: this thread's rows' pages (-1: none)
    PG pg;
    const int tile = gt0 + i;
#pragma unroll
    for (int u = 0; u < SUB; ++u) {
      const int k = tile * TK + u * KT + rr;
      pg.e[u] = (i < nt && tile < T - 1 && k < span) ? __ldg(pt + ((base + k) >> pshift)) : -1;
    }
    return pg;
  };
  auto issue = [&](int i, const PG& pg) {
    const int tile = gt0 + i;
    if (i >= nt || tile == T - 1) return;              // the new-row tile is built in smem
    const uint32_t st = ring0 + (i % S) * STG;
#pragma unroll
    for (int u = 0; u < SUB; ++u) {
      const int k = tile * TK + u * KT + rr;
      const bool v = pg.e[u] >= 0;
      const uint32_t row = v ? (((uint32_t)pg.e[u] << pshift) + ((base + k) & pmask)) : 0u;
      const size_t off = (size_t)row * rs;
      if (!KVB || kv == 0) cp_async16(st + u * SUBB + koff<NH>(rr, cc), kbp + off, v);
      if (!KVB || kv == 1) cp_async16(st + u * SUBB + TILEB + voff<NH>(rr, cc), vbp + off, v);
    }
  };
  {
    PG pe[S - 1];
#pragma unroll
    for (int i = 0; i < S - 1; ++i) pe[i] = page(i);   // trip 2
#pragma unroll
    for (int i = 0; i < S - 1; ++i) {
      issue(i, pe[i]);
      cp_async_commit();
    }
  }
  if (VB1_TOUCH && NS > 1 && !clus && tid < 2) {   // warm this SM's TLB for the workspace and ticket pages
    const void* tp = tid == 0 ? (const void*)(p.ws + (size_t)(b * nunits + unit) * NS * ROWS * RW)
                              : (const void*)(p.tickets + b * nunits + unit);
    uint32_t dummy;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(dummy) : "l"(tp) : "memory");
  }
  if (!VB1_PRO) stamp(p, 1);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (p.pdl) q_loads();
  // the new-row tile (CTA owning tile T - 1): zero it, then warp j builds token j's K / V rows of the unit's heads
  uint8_t* ntile = smem + (size_t)(smem_bytes<NH, TPW>(NS) - STG - 128 - ROWS * RW * 4 - 2048 - 16 * 16 * 6 * 4);
  uint64_t* cbar = reinterpret_cast<uint64_t*>(ntile + STG);
  float* rx = reinterpret_cast<float*>(ntile + STG + 128);   // cluster mode: [source rank][RL][RW]
  uint8_t* ogate = reinterpret_cast<uint8_t*>(rx + ROWS * RW);   // [RL][128 B]
  float* ored = reinterpret_cast<float*>(ogate + 2048);    // [RL][NGRP][16][6]
  const int RL = ROWS / NS;                            // cluster mode: rows owned per CTA (rank + NS k)
  if (clus && tid < RL * 8) {   // the owned rows' gates
    const int k = tid >> 3;
    *reinterpret_cast<uint4*>(ogate + k * 128 + 16 * (tid & 7)) =
        *reinterpret_cast<const uint4*>(gate_ptr0(rank + NS * k) + 8 * (tid & 7));
  }
  if (own_new) {
    for (int i = tid; i < STG / 16; i += NW * 32) reinterpret_cast<uint4*>(ntile)[i] = make_uint4(0, 0, 0, 0);
  }
  const bool rope = p.rope_theta != 0.0f;
  QS<TPW> s;
#pragma unroll
  for (int n = 0; n < TPW; ++n) {
    s.m[n][0] = s.m[n][1] = NEG;
    s.l[n][0] = s.l[n][1] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) s.o[n][i][0] = s.o[n][i][1] = s.o[n][i][2] = s.o[n][i][3] = 0.f;
  }
  {
    const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
#pragma unroll
    for (int n = 0; n < TPW; ++n) {
      float2 csl = make_float2(1.f, 0.f);
      if (rope) {
        float sn, cs;
        sincosf((float)pos4[n] * p.inv_freq[lane], &sn, &cs);
        csl = make_float2(cs, sn);
      }
      q_frag(s.q[n], qr[n][0], qr[n][1], rope, csl, sc, lane);
    }
  }
  __syncthreads();   // the new-row tile is zeroed
  if (own_new && warp < L) {
    const int j = warp;                                // token j
    const int64_t loc = locj;
    float2 csl = make_float2(1.f, 0.f);
    if (rope) {
      float sn, cs;
      sincosf((float)posj * p.inv_freq[lane], &sn, &cs);
      csl = make_float2(cs, sn);
    }
    const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
#pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
      const int kh = unit * NH + hh;
      const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr[hh]));
      const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr[hh]));
      const float rn = rsqrtf(warp_sum(kf.x * kf.x + kf.y * kf.y) * (1.0f / D) + RMS_EPS);
      float x0 = kf.x * rn, x1 = kf.y * rn;
      if (rope) {
        const float y0 = x0 * csl.x - x1 * csl.y;
        x1 = x0 * csl.y + x1 * csl.x;
        x0 = y0;
      }
      const uint16_t nk = (uint16_t)e4m3x2(x0 * ik, x1 * ik), nv = (uint16_t)e4m3x2(vf.x * iv, vf.y * iv);
      const size_t off = (size_t)loc * rs + kh * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(p.k_cache + off) = nk;
      *reinterpret_cast<uint16_t*>(p.v_cache + off) = nv;
      const int byte = hh * 64 + 2 * lane, c16 = byte >> 4, w16 = byte & 15;
      *reinterpret_cast<uint16_t*>(ntile + koff<NH>(j, c16) + w16) = nk;
      *reinterpret_cast<uint16_t*>(ntile + TILEB + voff<NH>(j, c16) + w16) = nv;
    }
  }
  __syncthreads();   // the new-row tile is complete
  if (!VB1_PRO) stamp(p, 5);
  // ---- main loop: group-local tiles 0 .. nt-1 (one named barrier per tile)
  PG pn = page(S - 1);
  const LaneOff lof = lane_off<NH>(h, lane);
  for (int i = 0; i < nt; ++i) {
    cp_async_wait<S - 2>();
    asm volatile("bar.sync %0, %1;" ::"r"(1 + kg), "r"(GW * 32) : "memory");
    if (i == 0 && !VB1_PRO) stamp(p, 6);
    issue(i + S - 1, pn);
    cp_async_commit();
    pn = page(i + S);
    const int tile = gt0 + i;
    const bool isnew = tile == T - 1;
    const uint8_t* kt = isnew ? ntile : ring + (i % S) * STG;
    const int kb = isnew ? -1 : tile * TK;
    const bool masked = isnew || kb + TK > span || kb < lo0 + L - 1;
    tile_step<NH, TPW>(s, kt, lof, lane, r, masked, kb, span, lo0);
  }
  cp_async_wait<0>();
  stamp(p, 2);
  __syncthreads();                                     // rings done: the warp partials alias them
  if (VB1_PRO == 1) stamp(p, 5);
  float* wp = reinterpret_cast<float*>(smem);          // [warp][RPW rows: token n, head q][RW]
#pragma unroll
  for (int n = 0; n < TPW; ++n) q4_store<TPW>(s, n, wp + (warp * RPW + n * 8) * RW, lane);
  __syncthreads();
  if (VB1_PRO == 1) stamp(p, 6);
  // ---- key groups -> CTA partial: item (unit row R = h * 64 + j * 8 + q, dims 4 c4); NH * 1024 items
  const int c4 = tid & 15;
  constexpr int IPT = ROWS * 16 / (NW * 32);           // items per thread (4 NH)
  float cmv[IPT], clv[IPT];
  float4 cov[IPT];
#pragma unroll
  for (int it = 0; it < IPT; ++it) {
    const int R = (tid >> 4) + it * (NW * 32 / 16), hh = R >> 6, j = (R >> 3) & 7, q = R & 7;
    const int w0 = (j / TPW) * NH + hh, rowi = (j % TPW) * 8 + q;   // warp index within a group, row in its partial
    float m = NEG;
#pragma unroll
    for (int g2 = 0; g2 < NKG; ++g2) m = fmaxf(m, wp[((g2 * GW + w0) * RPW + rowi) * RW + D]);
    float l = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int g2 = 0; g2 < NKG; ++g2) {
      const float* row = wp + ((g2 * GW + w0) * RPW + rowi) * RW;
      const float y = ex2f(row[D] - m);
      const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
      l += y * row[D + 1];
      o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
    }
    cmv[it] = m; clv[it] = l; cov[it] = o;
  }
  auto out_ptr = [&](int R) {   // unit row R -> output (token j, query head (unit NH + R / 64) * 8 + q)
    const int hh = R >> 6, j = (R >> 3) & 7, q = R & 7;
    return p.out + (size_t)(b * L + j) * (p.hq * D) + ((unit * NH + hh) * G + q) * D;
  };
  auto gate_ptr = [&](int R) {
    const int hh = R >> 6, j = (R >> 3) & 7, q = R & 7;
    return qkv + (size_t)j * p.qkv_stride + (p.hq + 2 * p.hkv) * D + ((unit * NH + hh) * G + q) * D;
  };
  if (clus) {   // push each row's CTA partial to its owner (rank R % NS), merge the NS partials of the owned rows
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every owner's receive barrier is initialized
    const uint32_t lbar = smem_u32(cbar);
#pragma unroll
    for (int it = 0; it < IPT; ++it) {
      const int R = (tid >> 4) + it * (NW * 32 / 16), own = R % NS, sl = rank * RL + R / NS;
      const uint32_t rbar = mapa_u32(lbar, own);
      st_async_v4(mapa_u32(smem_u32(rx + sl * RW + 4 * c4), own), cov[it], rbar);
      if (c4 == 0) st_async_v2(mapa_u32(smem_u32(rx + sl * RW + D), own), make_float2(cmv[it], clv[it]), rbar);
    }
    {
      uint32_t done = VB1_MUTANT == 3;   // mutant 3: the owner does not wait for its sources
      while (!done) {
        asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], 0;\n selp.u32 %0, 1, 0, q;\n}"
                     : "=r"(done) : "r"(lbar) : "memory");
      }
    }
    stamp(p, 3);
    const int NGRP = max(1, 16 / RL);
    if (tid < RL * NGRP * 16) {   // item (owned row k, source group grp, dims 4 c4): sources grp, grp + NGRP, ...
      const int k = tid / (NGRP * 16), grp = (tid >> 4) % NGRP;
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int sr = grp; sr < NS; sr += NGRP) m = fmaxf(m, rx[(sr * RL + k) * RW + D]);
      for (int sr = grp; sr < NS; sr += NGRP) {
        const float* row = rx + (sr * RL + k) * RW;
        const float y = ex2f(row[D] - m);
        const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
        l += y * row[D + 1];
        o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
      }
      float* rd = ored + ((k * NGRP + grp) * 16 + c4) * 6;
      rd[0] = m; rd[1] = l; rd[2] = o.x; rd[3] = o.y; rd[4] = o.z; rd[5] = o.w;
    }
    __syncthreads();
    if (warp < (RL + 1) / 2) {
      const int k = min(tid >> 4, RL - 1);
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int q2 = 0; q2 < NGRP; ++q2) m = fmaxf(m, ored[((k * NGRP + q2) * 16 + c4) * 6]);
      for (int q2 = 0; q2 < NGRP; ++q2) {
        const float* rd = ored + ((k * NGRP + q2) * 16 + c4) * 6;
        const float y = ex2f(rd[0] - m);
        l += y * rd[1];
        o.x += y * rd[2]; o.y += y * rd[3]; o.z += y * rd[4]; o.w += y * rd[5];
      }
      const uint2 graw = *reinterpret_cast<const uint2*>(ogate + k * 128 + 8 * c4);
      epi(out_ptr(rank + NS * k) + 4 * c4, l, o, graw, vscale, (tid >> 4) < RL);
    }
    stamp(p, 7);
    return;
  }
  if (NS == 1) {
#pragma unroll
    for (int it = 0; it < IPT; ++it) {
      const int R = (tid >> 4) + it * (NW * 32 / 16);
      const uint2 graw = *reinterpret_cast<const uint2*>(gate_ptr(R) + 4 * c4);
      epi(out_ptr(R) + 4 * c4, clv[it], cov[it], graw, vscale, true);
    }
    return;
  }
  if (VB1_PRO == 1) stamp(p, 1);
  // ---- publish [unit][rank][ROWS][RW], ticket, finishers
  float* slots = p.ws + (size_t)(b * nunits + unit) * NS * ROWS * RW;
#pragma unroll
  for (int it = 0; it < IPT; ++it) {
    const int R = (tid >> 4) + it * (NW * 32 / 16);
    float* row = slots + ((size_t)rank * ROWS + R) * RW;
    __stcg(reinterpret_cast<float4*>(row + 4 * c4), cov[it]);
    if (c4 == 0) __stcg(reinterpret_cast<float2*>(row + D), make_float2(cmv[it], clv[it]));
  }
  __syncthreads();
  stamp(p, 3);
  const int NF = min(NS, ROWS);
  int* tk = p.tickets + b * nunits + unit;
  if (tid == 0) {   // release (this CTA's partials, ordered by the barrier) + acquire (the earlier arrivers')
    int prev;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tk) : "memory");
    s_fi = prev - (NS - NF);
  }
  __syncthreads();
  const int fi = s_fi;
  if (fi < 0) return;
  if (tid == 0 && VB1_MUTANT != 1) {   // wait for the last arrival (the finishers arrive last: they are resident)
    int v;
    do {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(tk) : "memory");
    } while (v < NS);
  }
  __syncthreads();
  stamp(p, 4);
  // this finisher's rows fi, fi + NF, ... in batches of up to 16: stage every row's NS partials and its gate (one
  // cp.async batch), then item (row k, group grp, dims 4 c4) merges partials grp, grp + NGRP, ..., then one 16-lane
  // group per row combines the NGRP groups and applies the epilogue
  const int RPF = (ROWS - fi + NF - 1) / NF;
  for (int k0 = 0; k0 < RPF; k0 += 16) {
    const int RB = min(16, RPF - k0), NGRP = max(1, 16 / RB);
    float* stg = reinterpret_cast<float*>(smem);                     // [RB][NS][RW]
    uint8_t* gst = smem + (size_t)RB * NS * RW * 4;                  // [RB][128 B]
    float* red = reinterpret_cast<float*>(gst + RB * 128);           // [RB][NGRP][16][6]
    const uint32_t sa = smem_u32(stg);
    for (int i = tid; i < RB * NS * (RW / 4); i += NW * 32) {
      const int kr = i / (NS * (RW / 4)), rem = i - kr * (NS * (RW / 4)), sp = rem / (RW / 4), jj = rem - sp * (RW / 4);
      const int R = fi + (k0 + kr) * NF;
      cp_async16(sa + 16 * i, slots + ((size_t)sp * ROWS + R) * RW + 4 * jj, true);
    }
    if (tid < RB * 8) cp_async16(smem_u32(gst) + 16 * tid, gate_ptr(fi + (k0 + (tid >> 3)) * NF) + 8 * (tid & 7), true);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    if (VB1_PRO == 2) stamp(p, 5);
    if (tid < RB * NGRP * 16) {
      const int kr = tid / (NGRP * 16), grp = (tid >> 4) % NGRP;
      const float* sf = stg + (size_t)kr * NS * RW;
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k = grp; k < NS; k += NGRP) m = fmaxf(m, sf[k * RW + D]);
      for (int k = grp; k < NS; k += NGRP) {
        const float* row = sf + k * RW;
        const float y = ex2f(row[D] - m);
        const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
        l += y * row[D + 1];
        o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
      }
      float* rd = red + ((kr * NGRP + grp) * 16 + c4) * 6;
      rd[0] = m; rd[1] = l; rd[2] = o.x; rd[3] = o.y; rd[4] = o.z; rd[5] = o.w;
    }
    __syncthreads();
    if (VB1_PRO == 2) stamp(p, 6);
    if (warp < (RB + 1) / 2) {   // thread (row kr = tid / 16, dims 4 c4); a half-warp past RB mirrors (no store)
      const int kr = min(tid >> 4, RB - 1);
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k = 0; k < NGRP; ++k) m = fmaxf(m, red[((kr * NGRP + k) * 16 + c4) * 6]);
      for (int k = 0; k < NGRP; ++k) {
        const float* rd = red + ((kr * NGRP + k) * 16 + c4) * 6;
        const float y = ex2f(rd[0] - m);
        l += y * rd[1];
        o.x += y * rd[2]; o.y += y * rd[3]; o.z += y * rd[4]; o.w += y * rd[5];
      }
      const uint2 graw = *reinterpret_cast<const uint2*>(gst + kr * 128 + 8 * c4);
      epi(out_ptr(fi + (k0 + kr) * NF) + 4 * c4, l, o, graw, vscale, (tid >> 4) < RB);
    }
    __syncthreads();
  }
  stamp(p, 7);
  if (tid == 0) {   // count this finisher out; the last one resets the ticket for the next call
    const int prev = atomicAdd(tk, 1);
    if (prev == NS + NF - 1 && VB1_MUTANT != 2) atomicExch(tk, 0);
  }
}

// ---------------------------------------------------------------- host side
inline bool cluster_fits(int units, int NS);
// Plan (shape-only): false if this path does not apply (batch != 1 or q_len != 8). cluster = NH (heads per unit),
// nsplit = NS (CTAs per unit).
inline bool plan(int batch, int q_len, int hkv, int window, int num_sms, int* nsplit, int* cluster) {
  if (batch != 1 || q_len != 8) return false;
  const int NH = window ? 1 : 2;
  if (hkv % NH) return false;
  const int units = batch * hkv / NH;
  int NS = window ? VB1_SLIDE_NS : num_sms / units;
  if (NS * units > num_sms) NS = num_sms / units;
  if (NS < 1) NS = 1;
  *nsplit = NS;
  *cluster = NH;
  // window layers: one cluster of NS (<= 16, dividing 64) CTAs per KV head if all fit at one CTA per SM
  if (window && VB1_CLUSTER && NS > 1 && NS <= 16 && 64 % NS == 0 && cluster_fits(units, NS)) *cluster = NH + 100;
  return true;
}
inline size_t workspace_floats(int batch, int hkv, int nsplit, int cluster) {
  if (cluster >= 100) return 0;
  return nsplit > 1 ? (size_t)batch * (hkv / cluster) * nsplit * cluster * 64 * RW : 0;
}
inline size_t ticket_count(int batch, int hkv, int nsplit, int cluster) {
  return (size_t)batch * (hkv / (cluster % 100)) + 1;
}
template <int NH, int TPW>
inline void set_attr(size_t smem) {
  static size_t done = 0;
  if (smem > done) {
    cudaFuncSetAttribute(vb1_kernel<NH, TPW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(vb1_kernel<NH, TPW>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(vb1_kernel<NH, TPW>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    done = smem;
  }
}
// `units` clusters of NS one-head CTAs resident at once (one CTA per SM)
inline bool cluster_fits(int units, int NS) {
  const size_t smem = smem_bytes<1, VB1_TPW1>(NS);
  set_attr<1, VB1_TPW1>(smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS, units, 1);
  cfg.blockDim = dim3(nwarps(VB1_TPW1) * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, vb1_kernel<1, VB1_TPW1>, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return n >= units;
}
// Launch with the plan (p.nsplit, p.cluster), p.ws of workspace_floats(...) floats, p.tickets of ticket_count(...)
// zeroed ints (left zero after every call); fills p.inv_freq.
inline cudaError_t launch(const AttnParams& p0, cudaStream_t stream) {
  AttnParams p = p0;
  for (int i = 0; i < D / 2; ++i)
    p.inv_freq[i] = p.rope_theta != 0.0f ? 1.0f / powf(p.rope_theta, (float)(2 * i) / (float)D) : 0.0f;
  const int NH = p.cluster % 100, NS = p.nsplit;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS, p.hkv / NH, p.batch);
  cudaLaunchAttribute at[2];
  int na = 0;
  if (p.cluster >= 100) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = NS; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (p.pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  cfg.stream = stream;
  if (NH == 1) {
    cfg.blockDim = dim3(nwarps(VB1_TPW1) * 32, 1, 1);
    cfg.dynamicSmemBytes = smem_bytes<1, VB1_TPW1>(NS);
    set_attr<1, VB1_TPW1>(cfg.dynamicSmemBytes);
    return cudaLaunchKernelEx(&cfg, vb1_kernel<1, VB1_TPW1>, p);
  }
  cfg.blockDim = dim3(nwarps(VB1_TPW2) * 32, 1, 1);
  cfg.dynamicSmemBytes = smem_bytes<2, VB1_TPW2>(NS);
  set_attr<2, VB1_TPW2>(cfg.dynamicSmemBytes);
  return cudaLaunchKernelEx(&cfg, vb1_kernel<2, VB1_TPW2>, p);
}

}  // namespace vb1
}  // namespace muse_attn

// attn_verify v9 (FROZEN 2026-11-03: v8 + consumer bookkeeping cleanup (AV_CLEAN) + producer-written V^T in stream
// mode (AV_PVT); do not edit): Muse Spark gated attention for the q_len = 8 speculative-verify block on H200 (sm_90a).
//
// Same contract as muse_attn (attn_decode_vN.cuh, AttnParams; include that header first): per request b the 8 new
// tokens' q are RMS-normalized (x qk_scale, folded into the score scale), RoPE'd on sliding layers and rounded to
// Q = hi + lo (both E4M3); the 8 new K / V rows are normalized / RoPE'd / divided by the cache scale, rounded to E4M3
// and written at cache_loc; attention runs over the paged FP8 cache (window or full) plus the new rows, causal
// inside the block; out = rmsnorm(a) * sigmoid(gate), BF16 [B*8][hq*64].
//
// One CTA per SM, 256 + 32 NPW threads (NPW = 8: 512): warps 0-3 / 4-7 = two consumer warpgroups, one per KV head of
// the pair the CTA serves (64 query rows each: 8 tokens x 8 query heads, row = token * 8 + head); warps 8.. =
// producers.
//   producer   gathers only. Per unit (64 keys of one (request, KV-head pair)) each producer warp copies its tokens'
//              128-byte K and V rows (both heads; 8 lanes per row, one 16-byte cp.async each) into a ring stage
//              (16-byte chunks XOR-swizzled by row = the wgmma 128B-swizzle layout), one cp.async group per unit and
//              warp; with GD groups in flight it waits for its oldest (wait_group GD-1), fences (async proxy) and
//              arrives on that unit's full[s] (count = producer warps). Page-table entries are loaded PF units ahead.
//              (AV_PWU 1: each warp gathers whole units instead, full count 1.) The last unit of a pair (the block's
//              own 8 new rows) is not gathered: the consumers build it (norm, RoPE, / scale, E4M3, cache write) after
//              griddepcontrol.wait, into a tile of its own, while the producer's first gathers are in flight.
//   consumer   per unit j (warpgroup h, KV head h), FA3 order: QK(j) (wgmma m64n64k32 E4M3 SS: A = the head's Q tile
//              holding hi and lo, B = the stage's K tile) and PV(j-1) (wgmma m64n72k32 E4M3 RS: A = P(j-1) in E4M3
//              registers, B = V(j-1)^T plus a ones row, K-major, so column 64 accumulates the row sums) are issued
//              back to back; under them the warpgroup transposes V(j) (its head's half: ldmatrix.trans, byte
//              permutes, stmatrix) into a double-buffered V^T tile and releases the stage; wait_group 1 -> S(j);
//              online softmax in exp2 units with a lazy rescale (the max moves by > 8 only) overlaps PV(j-1); the
//              lane's P columns equal its V^T A-fragment keys, so P packs straight into E4M3 (cvt.satfinite);
//              wait_group 0; O is rescaled if the max moved. The loop body is uniform so ptxas keeps wgmma async.
//   schedule   computed on the device from seq_lens: units = (pair bp, tile), tiles = ceil(span/64) past + 1 new.
//              MODE_CLUSTER: CL x NC CTAs per pair split its units evenly; the CL CTAs of a cluster merge their
//              (m, l, O) partials through DSMEM (rank r finalizes rows r, r + CL, ...); with NC > 1 the clusters'
//              merged rows go to global and a last-arriver ticket per (pair, rank) merges them.
//              MODE_STREAM: min(G, units) persistent CTAs take equal contiguous unit ranges (stream-K over all
//              pairs); a pair split over several CTAs publishes partials to global slot (cta + bp), the last arriver
//              (ticket per pair) merges them in CTA order (deterministic). Tickets reset themselves.
//   PDL        launch_dependents at the start (AV_LATE_PDL 1: after the producers' last gather landed); seq_lens,
//              page-table and KV-cache gathers (step metadata and old cache rows) run before griddepcontrol.wait;
//              q, the new rows and the gate are read after it.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cooperative_groups.h>
#include <algorithm>

namespace attn_verify {

constexpr int D = 64;            // head dim
constexpr int QL = 8;            // q_len
constexpr int TN = 64;           // keys per unit / stage
constexpr int ROWB = 128;        // bytes of one token's K (or V) for a KV-head pair
constexpr int TILE = TN * ROWB;  // one 64 x 128 B tile
constexpr int NCONS = 256;       // consumer threads (2 warpgroups)
#ifndef AV_NPW
#define AV_NPW 8                 // producer warps: 8 (one token per thread per unit) or 4 (two tokens per thread)
#endif
constexpr int NPW = AV_NPW;      // producer warps
constexpr int TPW = 64 / (NPW > 8 ? 8 : NPW);  // tokens per producer warp per unit
constexpr int TPT = TPW / 4;     // tokens per producer lane per unit: 8 lanes per 128-byte row (one 16 B chunk each),
                                 // 4 rows per instruction, every sector requested once
constexpr int US = NPW > 8 ? 2 : 1;          // producer warp groups taking alternate units
constexpr int FULLCNT = NPW > 8 ? 8 : NPW;   // producer warps per unit (full-barrier arrivals)
constexpr int NTHR = NCONS + 32 * NPW;
// register split (setmaxnreg; the CTA's pool = NTHR x the launch allocation: 128 at 512 threads, 168 at 384)
#ifndef AV_PREG
#define AV_PREG (NPW == 16 ? 40 : (NPW == 8 ? (AV_K128 ? 56 : 72) : 104))
#endif
#ifndef AV_CREG
#define AV_CREG (NPW == 16 ? 168 : (NPW == 8 ? (AV_K128 ? 200 : 184) : 200))
#endif
constexpr int STAGE = 2 * TILE;  // K [64][128 B] | V E4M3 [64][128 B]
constexpr int MAXST = 8;         // ring stages (full[8], empty[8]); the shape plans use 7 (smem)
constexpr int MAXBP = 256;       // max batch * pairs
#ifndef AV_PF
#define AV_PF 4
#endif
constexpr int PF = AV_PF;        // page-table lookahead (units)
#ifndef AV_GD
#define AV_GD 5
#endif
constexpr int GD = AV_GD;        // cp.async groups (units) in flight per producer warp before it signals the oldest
constexpr int SLOT = 128 * (D + 2);  // one partial: O [128][64] then (m, l) [128][2]
constexpr int MAXNC = 16;
constexpr int VTB = 9 * 4 * 128;  // one transposed V tile: 72 rows (dims 0..63, ones row 64, zero 65..71) x 64 keys
                                  // FP8, K-major without swizzle: [row / 8][key / 16][row % 8][16 B] core matrices
constexpr int RCVB = 144;        // bytes per pushed partial row: O / l as F16 [8 lane parts][8] | m, l | pad
#ifndef AV_ZFILL
#define AV_ZFILL 0               // 1: cp.async with a src-size operand (zero fill) for every row
#endif
#ifndef AV_LATE_PDL
#define AV_LATE_PDL 0            // 1: launch_dependents after the producers' last gather landed (not at the start):
#endif                           //    the next kernel's prologue (weight prefetch) then does not slow the gathers
#ifndef AV_ONEASM
#define AV_ONEASM 1              // 1: each QK / PV issue is one asm statement (fence, k-steps, commit)
#endif
#ifndef AV_PVT
#define AV_PVT 1                 // stream mode: the producer warps write each stage's V^T (the consumers do not transpose)
#endif
#ifndef AV_PVFIRST
#define AV_PVFIRST 0             // two-stage consumer: PV(j-1) issued before QK(j+1), waits 2 / 1 (QK stays in flight)
#endif
#ifndef AV_CLEAN
#define AV_CLEAN 1               // consumer bookkeeping: 32-bit descriptor words, pinned per-lane conv_v offsets
#endif
#define AV_VT_LBO0 128           // V^T descriptor strides (bytes): core matrices along K / along N
#define AV_VT_SBO0 512
#ifndef AV_PFENCE
#define AV_PFENCE 1              // two-stage consumer: P computed before the wgmma wait (keeps softmax under the MMAs)
#endif
#ifndef AV_STASYNC
#define AV_STASYNC 1             // cluster merge: partial rows by st.async + complete_tx (no release / acquire cluster barrier)
#endif
#ifndef AV_DMERGE
#define AV_DMERGE 1              // stream mode: the pair's CTAs share the final merge (else the last arriver alone)
#endif
#ifndef AV_QLO
#define AV_QLO 1                 // 1: Q = hi + lo (two E4M3 terms); 0: one E4M3 term (RS QK only)
#endif
#ifndef AV_RSQK
#define AV_RSQK 1                // 1: QK in the RS form (Q from registers: half the QK shared-memory operand traffic)
#endif
#ifndef AV_MUTANT
#define AV_MUTANT 0              // 1: broken on purpose (the first arriver merges stale slots): stress-test control
#endif
#ifndef AV_PWU
#define AV_PWU 1                 // stream mode: producer warps gather whole units each (the probe's per-warp form)
#endif
#ifndef AV_K128
#define AV_K128 0                // two 64-key units (128 keys) per consumer step
#endif
constexpr int NVT = AV_K128 ? 4 : 2;  // transposed V tiles per head
#ifndef AV_TWO_S
#define AV_TWO_S 2               // 1: two score buffers, QK(j+1) under softmax(j) (ptxas C7513: wgmma serialized);
                                 // 2: two buffers, QK(j+1) + PV(j-1) under softmax(j) (needs AV_ONEASM);
                                 // 0: one buffer, FA3 order (clean)
#endif
#ifndef AV_EARLY_PG
#define AV_EARLY_PG 0            // cluster mode: producer page loads before the CTA barrier (measured: no gain)
#endif
#ifndef AV_STREAM_BP
#define AV_STREAM_BP 16          // full layers with at least this many (request, pair)s run stream-K; fewer: clusters
#endif
#ifndef AV_POLY
#define AV_POLY 0                // k16 groups (of 4) of P computed by the FMA-pipe exp2 instead of MUFU
#endif
#ifndef AV_PINGPONG
#define AV_PINGPONG 0            // the two consumer warpgroups take turns issuing their wgmma (FA3 schedule)
#endif        // cluster partials merged per (pair, rank) at level 2
constexpr float LOG2E = 1.4426950408889634f;
constexpr float EPS = 1e-5f;
enum { MODE_CLUSTER = 0, MODE_STREAM = 1 };

struct VParams {
  muse_attn::AttnParams a;
  int mode, CL, NC, G, nst, BP, npairs;
  int dbg;  // diagnostics only (0 in normal use): bit 0 consumers skip compute, bit 2 no gather, bit 3 producer alone (no ring), bit 4 consumer alone (no producer, no hand-off)
            
};

struct Lay { int qt, v16, ones, nt, rcv, bar, ustart, seqs, rope, misc, total; };
// pvt (AV_PVT, stream mode): every ring stage (and the new-rows tile) carries its own transposed V, written by the
// producer warp that gathered it: stage = K | V | V^T head 0 | V^T head 1 (25 KB)
__host__ __device__ inline Lay layout(int nst, bool cluster, bool pvt = false) {
  Lay l;
  const int sg = pvt ? STAGE + 2 * VTB : STAGE;
  l.qt = nst * sg;                  // Q tiles [2][64][128 B] (hi | lo per head)
  l.v16 = l.qt + 2 * TILE;          // transposed FP8 V tiles [head][2 buffers][VTB] (none with pvt)
  l.ones = l.v16;                   // (unused: the ones row is row 64 of each transposed tile)
  l.nt = l.v16 + (pvt ? 0 : 2 * NVT * VTB);  // the block's 8 new K / V rows ([64][128 B] each, rows 8..63 zero)
  l.rcv = l.nt + sg;                // cluster mode: the partial rows this CTA merges, pushed by every rank [CL][128 / CL][144 B]
  l.bar = l.rcv + (cluster ? 128 * RCVB : 0);  // full[8], empty[8]
  l.ustart = l.bar + 144;           // [MAXBP + 1] unit prefix (bar: full[8], empty[8], the cluster receive barrier)
  l.seqs = l.ustart + 4 * (MAXBP + 4);
  l.rope = l.seqs + 4 * MAXBP;      // [8][32] (cos, sin)
  l.misc = l.rope + 8 * 32 * 8;
  l.total = l.misc + 64 + 1024;     // + alignment slack
  return l;
}

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
// try_wait with a suspend-time hint: a waiting warp sleeps until the phase completes (or 0.1 ms) instead of
// spinning on the issue slots the consumers need
__device__ __forceinline__ void mbar_wait_sleep(uint32_t a, uint32_t par) {
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2; @!p bra W%=; }" ::"r"(a),
               "r"(par), "r"(100000) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {
#ifdef AV_TEST_WAIT
  asm volatile("{ .reg .pred p; W%=: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }" ::"r"(a),
               "r"(par) : "memory");
#else
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }" ::"r"(a),
               "r"(par) : "memory");
#endif
}
__device__ __forceinline__ bool mbar_test(uint32_t a, uint32_t par) {  // non-blocking: has phase par completed?
  uint32_t r;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(r) : "r"(a), "r"(par) : "memory");
  return r != 0;
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_async16_full(uint32_t dst, const void* src) {  // no src-size operand
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ uint32_t f8x2_to_h2(uint32_t x16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)x16, __NV_E4M3);
  return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
// 4 E4M3 -> 2 x f16x2
__device__ __forceinline__ void f8x4_to_h2x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ float2 f8x2_to_f2(uint32_t x16) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)x16, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}
__device__ __forceinline__ uint32_t f2_to_f8x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// wgmma shared-memory descriptor, 128-byte swizzle; lbo / sbo in bytes
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) |
         (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void wg_wait2() { asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
#define AV_ACC32(d)                                                                                            \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),   \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),    \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),   \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define AV_OUT32(d)                                                                                            \
  "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]),   \
      "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]),    \
      "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]),   \
      "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
#define AV_D32                                                                                                 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "   \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31}"
// S[64 x 64] (+)= A(desc, E4M3, K-major) x B(desc, E4M3, K-major), one k32 step
__device__ __forceinline__ void wg_qk(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", %32, %33, p, 1, 1;\n}\n"
               : AV_ACC32(d)
               : "l"(da), "l"(db), "r"(scale_d));
}
// O[64 x 72] += P(registers, F16) x [V | ones](desc, F16, MN-major), one k16 step. Columns 0..63 are P V; the
// second 64-column block (at LBO) is a constant tile whose column 64 is all ones, so column 64 = the row sum of P.
__device__ __forceinline__ void wg_pv(float (&d)[36], const uint32_t (&a)[4], uint64_t db) {
#ifdef AV_EXP_N64  // timing experiment only (no row sums: wrong results)
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, "
               "%11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, "
               "%31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : AV_ACC32(d)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
  return;
#endif
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, "
               "%11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, "
               "%31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 1;\n}\n"
               : AV_ACC32(d), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

// O[64 x 72] += P(registers, E4M3) x Vt(desc, E4M3, K-major), one k32 step; column 64 = row sums (ones row)
__device__ __forceinline__ void wg_pv8(float (&d)[36], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, "
               "%11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, "
               "%31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
               : AV_ACC32(d), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// One asm statement per issue (fence, the k-steps, commit): every input register (descriptors, P) is defined before
// the stage starts, so ptxas need not inject a warpgroup.arrive (C7519) and serialize the wgmma (C7513).
__device__ __forceinline__ void wg_qk4(float (&d)[32], uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2,
                                       uint64_t b2, uint64_t a3, uint64_t b3) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nwgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", %32, %33, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", %34, %35, p1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", %36, %37, p1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", %38, %39, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : AV_OUT32(d)  // outputs only: the first k-step ignores the old S (scale-d 0), so the softmax's
                              // writes to this buffer are no input of the stage
               : "l"(a0), "l"(b0), "l"(a1), "l"(b1), "l"(a2), "l"(b2), "l"(a3), "l"(b3)
               : "memory");
}
// RS form: A (Q hi / lo) from registers, k-steps: hi 0..31, hi 32..63, lo 0..31, lo 32..63 against K chunks b0, b1
__device__ __forceinline__ void wg_qk4_rs(float (&d)[32], const uint32_t (&a)[4][4], uint64_t b0, uint64_t b1) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nwgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%32, %33, %34, %35}, %48, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%36, %37, %38, %39}, %49, p1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%40, %41, %42, %43}, %48, p1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%44, %45, %46, %47}, %49, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : AV_OUT32(d)
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]),
                 "r"(a[3][2]), "r"(a[3][3]), "l"(b0), "l"(b1)
               : "memory");
}
// single-E4M3 Q (AV_QLO 0): the hi k-steps only
__device__ __forceinline__ void wg_qk2_rs(float (&d)[32], const uint32_t (&a)[4][4], uint64_t b0, uint64_t b1) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nwgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%32, %33, %34, %35}, %40, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%36, %37, %38, %39}, %41, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : AV_OUT32(d)
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "l"(b0), "l"(b1)
               : "memory");
}
// AV_CLEAN forms: descriptors as 32-bit (lo, hi) words (the address moves in lo only: no 64-bit carries) built in the asm
__device__ __forceinline__ uint32_t pin_u32(uint32_t x) {  // identity through a SHFL: ptxas cannot rematerialize it
  return __shfl_sync(0xffffffffu, x, threadIdx.x & 31);
}
__device__ __forceinline__ void wg_qk4_rs_lh(float (&d)[32], const uint32_t (&a)[4][4], uint32_t b0, uint32_t bh) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b32 t;\n.reg .b64 d0, d1;\nadd.u32 t, %48, 2;\n"
               "mov.b64 d0, {%48, %49};\nmov.b64 d1, {t, %49};\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%32, %33, %34, %35}, d0, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%36, %37, %38, %39}, d1, p1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%40, %41, %42, %43}, d0, p1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", {%44, %45, %46, %47}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : AV_OUT32(d)
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]),
                 "r"(a[3][2]), "r"(a[3][3]), "r"(b0), "r"(bh)
               : "memory");
}
#define AV_D36                                                                                                 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "   \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}"
__device__ __forceinline__ void wg_pv8x2(float (&d)[36], const uint32_t (&a0)[4], const uint32_t (&a1)[4], uint64_t b0,
                                         uint64_t b1) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " AV_D36 ", {%36, %37, %38, %39}, %44, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " AV_D36 ", {%40, %41, %42, %43}, %45, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : AV_ACC32(d), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]),
                 "l"(b0), "l"(b1)
               : "memory");
}
__device__ __forceinline__ void wg_pv8x2_lh(float (&d)[36], const uint32_t (&a0)[4], const uint32_t (&a1)[4], uint32_t bl,
                                            uint32_t bh) {
  asm volatile("{\n.reg .pred p;\n.reg .b32 t;\n.reg .b64 d0, d1;\nadd.u32 t, %44, 16;\nmov.b64 d0, {%44, %45};\n"
               "mov.b64 d1, {t, %45};\nsetp.ne.b32 p, 1, 0;\nwgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " AV_D36 ", {%36, %37, %38, %39}, d0, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " AV_D36 ", {%40, %41, %42, %43}, d1, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : AV_ACC32(d), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]),
                 "r"(bl), "r"(bh)
               : "memory");
}
// K-major descriptor without swizzle: lbo / sbo in bytes (core matrices along K / along M,N)
__device__ __forceinline__ uint64_t gdesc_ns(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}
// 4 floats -> 4 E4M3 bytes (v0 in the low byte), RN, satfinite
__device__ __forceinline__ uint32_t e4m3x4(float v0, float v1, float v2, float v3) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r0), "r"(r1),
               "r"(r2), "r"(r3) : "memory");
}

// Online-softmax merge of n partial states (exp2 units) for CTA row R, dims 8c .. 8c+7; loads issued 4 slots at a
// time so their latencies overlap. Out of line (rare paths: keep the kernels' code small).
template <bool GLOBAL>
__device__ __forceinline__ void merge_rows_t(const float* s0, size_t stride, const float* const* sl, int n, int R, int c,
                                             float& m, float& l, float* ov) {
  m = -1e30f;
  l = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) ov[j] = 0.f;
  for (int k0 = 0; k0 < n; k0 += 4) {
    float2 ml[4];
    float4 a[4], b[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      ml[q] = make_float2(-1e30f, 0.f);
      a[q] = b[q] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (k0 + q < n) {
        const float* s = GLOBAL ? s0 + (size_t)(k0 + q) * stride : sl[k0 + q];
        if (GLOBAL) {
          ml[q] = __ldcg(reinterpret_cast<const float2*>(s + 128 * D + 2 * R));
          a[q] = __ldcg(reinterpret_cast<const float4*>(s + R * D + 8 * c));
          b[q] = __ldcg(reinterpret_cast<const float4*>(s + R * D + 8 * c + 4));
        } else {
          ml[q] = *reinterpret_cast<const float2*>(s + 128 * D + 2 * R);
          a[q] = *reinterpret_cast<const float4*>(s + R * D + 8 * c);
          b[q] = *reinterpret_cast<const float4*>(s + R * D + 8 * c + 4);
        }
      }
    }
    float mn = m;
#pragma unroll
    for (int q = 0; q < 4; ++q) mn = fmaxf(mn, ml[q].x);
    const float x = exp2f(m - mn);
    l *= x;
#pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] *= x;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float y = exp2f(ml[q].x - mn);
      l += ml[q].y * y;
      ov[0] += a[q].x * y; ov[1] += a[q].y * y; ov[2] += a[q].z * y; ov[3] += a[q].w * y;
      ov[4] += b[q].x * y; ov[5] += b[q].y * y; ov[6] += b[q].z * y; ov[7] += b[q].w * y;
    }
    m = mn;
  }
}
__device__ __noinline__ void merge_global(const float* s0, int n, int R, int c, float& m, float& l, float* ov) {
  merge_rows_t<true>(s0, SLOT, nullptr, n, R, c, m, l, ov);
}
__device__ __noinline__ void merge_dsmem(const float* const* sl, int n, int R, int c, float& m, float& l, float* ov) {
  merge_rows_t<false>(nullptr, 0, sl, n, R, c, m, l, ov);
}

// Epilogue for CTA row R (KV head h2 = R / 64 of pair, row r = token * 8 + head), dims 8c .. 8c+7. The 8 lanes of
// an aligned group hold the 8 chunks of one row.
__device__ __noinline__ void epilogue_item(const muse_attn::AttnParams& p, int b, int pair, int R, int c,
                                              float l, const float* ov, float vscale) {
  const int h2 = R >> 6, r = R & 63, tok = r >> 3;
  const int qh = (pair * 2 + h2) * 8 + (r & 7), t = b * QL + tok;
  const float inv = vscale / l;
  float a[8], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { a[j] = ov[j] * inv; ss += a[j] * a[j]; }
  const int lane = threadIdx.x & 31;
  const unsigned gm = 0xFFu << (lane & 24);
  ss += __shfl_xor_sync(gm, ss, 1);
  ss += __shfl_xor_sync(gm, ss, 2);
  ss += __shfl_xor_sync(gm, ss, 4);
  const float rs = rsqrtf(ss * (1.0f / D) + EPS);
  const uint4 graw =
      *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 8 * c);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 oraw;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 g = __bfloat1622float2(gb[j]);
    ob[j] = __floats2bfloat162_rn(__fdividef(a[2 * j] * rs, 1.0f + __expf(-g.x)), __fdividef(a[2 * j + 1] * rs, 1.0f + __expf(-g.y)));
  }
  *reinterpret_cast<uint4*>(p.out + (size_t)t * (p.hq * D) + qh * D + 8 * c) = oraw;
}

// Epilogue for CTA row R, part sub = 2 c4 + half: dims 8j + 2c4 + {0, 1}, j in [4 half, 4 half + 4); the 8 parts of
// a row sit in 8 aligned consecutive lanes. a8 = unnormalized O (l its normalizer).
__device__ __noinline__ void epilogue_part(const muse_attn::AttnParams& p, int b, int pair, int R, int sub, float l,
                                           const float* a8, float vscale) {
  const int h2 = R >> 6, r = R & 63, tok = r >> 3, c4 = sub >> 1, hf = sub & 1;
  const int qh = (pair * 2 + h2) * 8 + (r & 7), t = b * QL + tok;
  const float inv = vscale / l;
  float a[8], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { a[j] = a8[j] * inv; ss += a[j] * a[j]; }
  const int lane = threadIdx.x & 31;
  const unsigned gm = 0xFFu << (lane & 24);
  ss += __shfl_xor_sync(gm, ss, 1);
  ss += __shfl_xor_sync(gm, ss, 2);
  ss += __shfl_xor_sync(gm, ss, 4);
  const float rs = rsqrtf(ss * (1.0f / D) + EPS);
  const __nv_bfloat16* gp = p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D;
  __nv_bfloat16* op = p.out + (size_t)t * (p.hq * D) + qh * D;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int dim = 8 * (4 * hf + q) + 2 * c4;
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + dim));
    *reinterpret_cast<__nv_bfloat162*>(op + dim) = __floats2bfloat162_rn(
        __fdividef(a[2 * q] * rs, 1.0f + __expf(-g.x)), __fdividef(a[2 * q + 1] * rs, 1.0f + __expf(-g.y)));
  }
}

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
// optional diagnostics: p.probe [cta][8] %globaltimer stamps (nullptr: off)
constexpr int PSTRIDE = 16 + 4 * 64;  // per CTA: 16 phase stamps, then 4 x 64 per-unit stamps
#define AV_STAMP(k) \
  do { if (p.probe != nullptr) { p.probe[(size_t)blockIdx.x * PSTRIDE + (k)] = gtimer(); \
       p.probe[(size_t)blockIdx.x * PSTRIDE + 16 + (k)] = clock64(); } } while (0)
#ifndef AV_UNIT_STAMPS
#define AV_USTAMP(w, i) do { } while (0)
#else
#define AV_USTAMP(w, i) \
  do { if (p.probe != nullptr && (i) < 64) p.probe[(size_t)blockIdx.x * PSTRIDE + 16 + 64 * (w) + (i)] = gtimer(); } while (0)
#endif

// first CTA whose stream range contains unit u
__device__ __forceinline__ int owner_of(long long u, long long U, int G) { return (int)(((u + 1) * G - 1) / U); }

// 2^x for x <= 8 (or -inf) on the FMA pipe: round-to-nearest split x = n + f, f in [-0.5, 0.5], degree-3 minimax
// 2^f (rel. err ~1e-4, below FP16's), exponent added as an integer
__device__ __forceinline__ float exp2_poly(float x) {
  x = fmaxf(x, -126.f);
  const float t = x + 12582912.f;            // 1.5 * 2^23: round x to an integer in t's low mantissa bits
  const float n = t - 12582912.f, f = x - n;
  float p = fmaf(f, 0.0555041086648216f, 0.2402264923172690f);
  p = fmaf(p, f, 0.6931471805599453f);
  p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x) {  // 2 x exp2 on f16x2 (one MUFU op)
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }

// ---------------------------------------------------------------- the kernel
template <int MODE>
__global__ void __launch_bounds__(NTHR, 1) verify_kernel(const __grid_constant__ VParams vp) {
  const muse_attn::AttnParams& p = vp.a;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = smraw + ((1024u - (su32(smraw) & 1023u)) & 1023u);
  const int nst = vp.nst;
  // per-warp units in stream mode only (cluster plans have few units per CTA: one warp per unit is slower there)
  constexpr bool PWU = AV_PWU != 0 && MODE == MODE_STREAM;
  constexpr bool PVT = AV_PVT != 0 && PWU;     // the producer warps transpose V into the stage
  constexpr int SG = PVT ? STAGE + 2 * VTB : STAGE;  // ring stage bytes
  const Lay LY = layout(nst, MODE == MODE_CLUSTER, PVT);
  int* ustart = reinterpret_cast<int*>(sm + LY.ustart);
  int* seqs = reinterpret_cast<int*>(sm + LY.seqs);
  int* misc = reinterpret_cast<int*>(sm + LY.misc);
  float2* ropet = reinterpret_cast<float2*>(sm + LY.rope);
  const uint32_t bar_full = su32(sm + LY.bar), bar_empty = bar_full + 64;

#if !AV_LATE_PDL
  asm volatile("griddepcontrol.launch_dependents;");
#endif
  if (threadIdx.x == 0) AV_STAMP(0);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int BP = vp.BP, npairs = vp.npairs;

  // ---- unit schedule from seq_lens (step metadata: may be read before griddepcontrol.wait)
  if (warp == 0) {
    for (int b = lane; b < p.batch; b += 32) seqs[b] = p.seq_lens[b];
    __syncwarp();
    if (lane == 0 && p.probe != nullptr && seqs[0] != -12345) AV_STAMP(4);  // seq_lens arrived
    int carry = 0;
    for (int b0 = 0; b0 < BP; b0 += 32) {
      const int bp = b0 + lane;
      int n = 0;
      if (bp < BP) {
        const int seq = seqs[bp / npairs];
        const int span = p.window ? min(seq, p.window - 1) : seq;
        n = (span + TN - 1) / TN + 1;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
      }
      if (bp < BP) ustart[bp] = carry + incl - n;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) ustart[BP] = carry;
  }
  {  // transposed V tiles: zero, except row 64 (core-matrix group 8, row 0) = E4M3 1.0 for every key (row sums)
    const int ntv = PVT ? 2 * (nst + 1) : 2 * NVT;  // V^T tiles: per stage and the new-rows tile (PVT), or the buffers
    for (int i = tid; i < ntv * VTB / 16; i += NTHR) {
      const int tile = (i * 16) / VTB, r = (i * 16) % VTB;  // byte offset in its tile: ones row = groups (8 * 4 + kc) x 128, row 0
      const bool one = r >= 8 * 4 * 128 && (r & 127) < 16;
      uint8_t* base = PVT ? sm + (tile >> 1 < nst ? (tile >> 1) * SG : LY.nt) + 2 * TILE + (tile & 1) * VTB
                          : sm + LY.v16 + tile * VTB;
      reinterpret_cast<uint4*>(base)[r / 16] = one ? make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u)
                                                   : make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < STAGE / 16; i += NTHR) reinterpret_cast<uint4*>(sm + LY.nt)[i] = make_uint4(0, 0, 0, 0);
    fence_async_smem();
  }
  if (tid == 32) {
    for (int i = 0; i < nst; ++i) {
      mbar_init(bar_full + 8 * i, PWU ? 1 : FULLCNT);  // arrivals per unit: its producer warp(s)
      mbar_init(bar_empty + 8 * i, 8);        // one per consumer warp
    }
    if (MODE == MODE_CLUSTER && AV_STASYNC) mbar_init(bar_full + 128, 1);  // the pushed partial rows (complete_tx)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (MODE == MODE_CLUSTER && AV_STASYNC)  // 128 rows x 136 bytes arrive by st.async from the cluster's ranks
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar_full + 128), "r"(128 * 136) : "memory");
  }
  // cluster mode, producer: one pair per CTA, so its range follows from seq_lens alone: the page entries of the first
  // PF units are loaded before the CTA barrier (they need neither the schedule nor the barrier inits)
  int pge[PF][TPT];
#pragma unroll
  for (int k = 0; k < PF; ++k)
#pragma unroll
    for (int a = 0; a < TPT; ++a) pge[k][a] = 0;
  if (AV_EARLY_PG && MODE == MODE_CLUSTER && warp >= 8) {
    const int pq0 = NPW > 8 ? ((tid - NCONS) & 255) : (tid - NCONS);
    const int jt = TPW * (pq0 >> 5) + ((lane) >> 3), psh = 31 - __clz(p.page_size);  // token of a = 0 (+ 4 a)
    const int NS = vp.CL * vp.NC, sidx = blockIdx.x % NS, b = (blockIdx.x / NS) / npairs;
    const int seq = __ldg(p.seq_lens + b);
    const int span = p.window ? min(seq, p.window - 1) : seq;
    const int n = (span + TN - 1) / TN + 1;
    const int ur = (int)((long long)n * sidx / NS), ure = (int)((long long)n * (sidx + 1) / NS);
    const int nc = min(ure, n - 1) - ur;
    const int pos0 = (p.window ? max(0, seq - (p.window - 1)) : 0) + ur * TN + jt;
    const int32_t* ptrow = p.page_table + (size_t)b * p.pt_stride;
#pragma unroll
    for (int k = 0; k < PF; ++k)
#pragma unroll
      for (int a = 0; a < TPT; ++a) {
        const int pos = pos0 + k * TN + 4 * a;
        if (k < nc && pos < seq) pge[k][a] = __ldg(ptrow + (pos >> psh));
      }
  }
  __syncthreads();
  // cluster mode: every CTA of the cluster must have started before a peer writes its shared memory: arrive now,
  // wait just before the first remote store
  if (MODE == MODE_CLUSTER) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  // ---- this CTA's unit range
  int u0, u1, cbp = 0, crank = 0, ccl = 0;
  const long long U = ustart[BP];
  if (MODE == MODE_STREAM) {
    const int ge = (int)min((long long)vp.G, U);
    u0 = blockIdx.x < ge ? (int)(U * blockIdx.x / ge) : 0;
    u1 = blockIdx.x < ge ? (int)(U * (blockIdx.x + 1) / ge) : 0;
  } else {
    const int NS = vp.CL * vp.NC, s = blockIdx.x % NS;
    cbp = blockIdx.x / NS;
    crank = s % vp.CL;
    ccl = s / vp.CL;
    const int a = ustart[cbp], n = ustart[cbp + 1] - a;
    u0 = a + (int)((long long)n * s / NS);
    u1 = a + (int)((long long)n * (s + 1) / NS);
  }
  const int nu = u1 - u0;
  if (tid == 0) AV_STAMP(1);
  auto find_bp = [&](int u) {  // pair containing unit u (binary search)
    int lo = 0, hi = BP - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (ustart[mid] <= u) lo = mid; else hi = mid - 1;
    }
    return lo;
  };
  const int row_stride = p.hkv * D;
  const int pshift = 31 - __clz(p.page_size);
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const bool rope = p.rope_theta != 0.0f;

  // consumer state (kept outside the role branch so the cluster stage can read it)
  float o[36], m_r[2], l_r[2];  // o[32] / o[34]: row sums (column 64; nonzero in lanes with c4 == 0)
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  m_r[0] = m_r[1] = -1e30f;
  l_r[0] = l_r[1] = 0.f;
  const int h = (warp >> 2) & 1, wq = warp & 3, ti = tid & 127, c4 = lane & 3, g8 = lane >> 2;

  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(AV_PREG));
    if (tid == NCONS) AV_STAMP(11);
    // ================================================================ producer warpgroup: gathers only
    // thread pt: token jt of every unit, 16-byte chunks cq and cq + 1 of its K and V rows. The 4 lanes of a token
    // cover all four 32-byte sectors of its 128-byte row in each instruction (one L2 request per row). The block's
    // new rows (the last unit of a pair) are built by the consumers into their own tile: no stage here.
    const int pt = tid - NCONS;
    if constexpr (PWU) {
    // per-warp units (like the gather probe's per-warp rings): producer warp pw gathers whole units, the CTA's
    // cached units of global index G = pw, pw + NPW, ... into stage G mod nst (128 rows, 32 cp.async per lane), and
    // publishes each one alone (full count 1). Lane: chunk cq of the rows of tokens tq + 4 a, a < 16. A warp keeps
    // up to two units in flight, but publishes its pending one before it blocks on a stage (no circular wait).
    // At most nst warps gather (stride npu = min(NPW, nst)): a warp then waits for the empty phase of unit G - nst
    // only after unit G - 2 nst was consumed (its own previous wait), so the parity waits cannot alias.
    const int npu = min(NPW, nst);
    if (nu > 0 && !(vp.dbg & 16) && (pt >> 5) < npu) {
      const int pw = pt >> 5, tq = lane >> 3, cq = lane & 7;
      const size_t vdelta = (size_t)(p.v_cache - p.k_cache);
      const int pmask = p.page_size - 1;
      // segment cursor (monotonic in G): the pair segment holding cached unit G
      int segua = u0, gseq = 0, s_nc = 0, s_ub = u0, s_seq = 0, s_base = 0;
      const int32_t* s_pt = p.page_table;
      const uint8_t* s_kb = p.k_cache;
      auto load_seg = [&]() {
        const int bp = find_bp(segua), b = bp / npairs, pair = bp - b * npairs;
        const int beg = ustart[bp], last = ustart[bp + 1] - 1;
        s_ub = min(u1, last + 1);
        s_nc = min(s_ub, last) - segua;
        s_seq = seqs[b];
        s_base = (p.window ? max(0, s_seq - (p.window - 1)) : 0) + (segua - beg) * TN + tq;
        s_pt = p.page_table + (size_t)b * p.pt_stride;
        s_kb = p.k_cache + pair * ROWB + cq * 16;
      };
      auto locate = [&](int G) -> bool {  // advance the cursor to unit G; false past the CTA's last one
        while (G >= gseq + s_nc && s_ub < u1) { gseq += s_nc; segua = s_ub; load_seg(); }
        return G < gseq + s_nc;
      };
      int pg[16];
      auto load_pg = [&](int posu) {
#pragma unroll
        for (int a = 0; a < 16; ++a) {
          const int pos = posu + 4 * a;
          pg[a] = pos < s_seq ? __ldg(s_pt + (pos >> pshift)) : 0;
        }
      };
      auto publish = [&](int stg) {
        if constexpr (PVT) {  // the unit's V rows (every lane's copies landed): V^T of both heads into the stage
          __syncwarp();
          const uint32_t vs = su32(sm + stg * SG) + TILE, vt = su32(sm + stg * SG) + 2 * TILE;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh)
#pragma unroll
            for (int wq2 = 0; wq2 < 4; ++wq2)
#pragma unroll
              for (int db = 0; db < 64; db += 32) {
                const int key = 16 * wq2 + (lane & 7) + 8 * ((lane >> 3) & 1);
                const int chunk = 4 * hh + (db >> 4) + (lane >> 4);
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(vs + swz(key, chunk), r0, r1, r2, r3);
                const int mi = lane >> 3, nn = db + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
                stsm_x4(vt + hh * VTB + ((nn >> 3) * 4 + wq2) * 128 + (nn & 7) * 16, __byte_perm(r0, r1, 0x6420),
                        __byte_perm(r0, r1, 0x7531), __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
              }
        }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_full + 8 * stg);
      };
      load_seg();
      int G = pw, prev_st = -1;  // prev_st: stage of this warp's unpublished unit, if any
      bool ok = locate(G);
      int posu = s_base + (G - gseq) * TN;
      if (ok) load_pg(posu);
      while (ok) {
        const int stg = G % nst;
        if (G >= nst && !(vp.dbg & 8)) {
          const uint32_t eb = bar_empty + 8 * stg, par = ((G / nst) & 1) ^ 1;
          if (prev_st >= 0 && !__shfl_sync(0xffffffffu, (int)mbar_test(eb, par), 0)) {
            cp_async_wait<0>();
            publish(prev_st);
            prev_st = -1;
          }
          mbar_wait_sleep(eb, par);
        }
        const uint32_t ks0 = su32(sm + stg * SG);
#pragma unroll
        for (int a = 0; a < 16; ++a) {
          const int pos = posu + 4 * a;
          const uint32_t so = swz(tq + 4 * a, cq);
          if (pos < s_seq && !(vp.dbg & 4)) {
            const uint8_t* src = s_kb + (size_t)(((uint32_t)pg[a] << pshift) + (uint32_t)(pos & pmask)) * row_stride;
            cp_async16_full(ks0 + so, src);
            cp_async16_full(ks0 + TILE + so, src + vdelta);
          } else {
            asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(ks0 + so), "r"(0) : "memory");
            asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(ks0 + TILE + so), "r"(0) : "memory");
          }
        }
        cp_async_commit();
        if (pt == 0 && G == 0) AV_STAMP(6);
        G += npu;  // the next unit's page entries load while the previous unit lands
        ok = locate(G);
        if (ok) {
          posu = s_base + (G - gseq) * TN;
          load_pg(posu);
        }
        if (prev_st >= 0) {
          cp_async_wait<1>();
          publish(prev_st);
        }
        prev_st = stg;
      }
      if (prev_st >= 0) {
        cp_async_wait<0>();
        publish(prev_st);
      }
      if (pt == 0) AV_STAMP(7);
    }
    } else {
    if (nu > 0 && !(vp.dbg & 16)) {
      // 16 producer warps: two groups of 8, group g gathers the units of global index = g mod 2 (US = 2)
      const int grp = NPW > 8 ? (pt >> 8) : 0, pq = NPW > 8 ? (pt & 255) : pt;
      // lane: 16-byte chunk cq = lane % 8 of the K and V rows of tokens jt + 4 a (a < TPT), jt = TPW warp + lane / 8
      const int jt = TPW * (pq >> 5) + (lane >> 3), cq = lane & 7;
      uint32_t soff0[TPT];
#pragma unroll
      for (int a = 0; a < TPT; ++a) soff0[a] = swz(jt + 4 * a, cq);
      const size_t vdelta = (size_t)(p.v_cache - p.k_cache);
      const int pmask = p.page_size - 1;
      // this warp's units have global (CTA) cached-unit index G = grp, grp + US, ...: stage G mod nst
      int G = grp, st = grp, ph = 0, nmine = 0, npub = 0, pst = grp;  // pst: stage of the oldest unpublished one
      auto publish = [&]() {  // this warp's rows of its oldest pending unit are in smem: visible to wgmma, arrive
#ifndef AV_EXP_NOFENCE  // timing experiment only (with dbg 8): no proxy fence
        fence_async_smem();
#endif
        __syncwarp();
        if ((pt & 31) == 0) mbar_arrive(bar_full + 8 * pst);
        ++npub;
        pst += US;
        if (pst >= nst) pst -= nst;
      };
      int gseq = 0;  // global index of the segment's first cached unit
      // per pair segment [ua, ub) of this CTA's units: its cached units are gathered in order (the new unit, the
      // pair's last, is not); page entries PF of this warp's units ahead in registers, restarted per segment
      for (int ua = u0; ua < u1;) {
        const int bp = find_bp(ua), b = bp / npairs, pair = bp - b * npairs;
        const int beg = ustart[bp], last = ustart[bp + 1] - 1, ub = min(u1, last + 1);
        const int nc = min(ub, last) - ua;  // cached units in the segment
        const int seq = seqs[b];
        const int i1 = G - gseq;            // this warp's first unit in the segment
        const int pos0 = (p.window ? max(0, seq - (p.window - 1)) : 0) + (ua - beg) * TN + jt;
        const int32_t* ptrow = p.page_table + (size_t)b * p.pt_stride;
        const uint8_t* kb = p.k_cache + pair * ROWB + cq * 16;
        int pg[PF][TPT];
#pragma unroll
        for (int k = 0; k < PF; ++k)
#pragma unroll
          for (int a = 0; a < TPT; ++a) {
            const int i = i1 + US * k, pos = pos0 + i * TN + 4 * a;
            pg[k][a] = (AV_EARLY_PG && MODE == MODE_CLUSTER && US == 1) ? pge[k][a]
                                                          : ((i < nc && pos < seq) ? __ldg(ptrow + (pos >> pshift)) : 0);
          }
        if (pt == 0 && ua == u0) AV_STAMP(12);
        for (int i0 = 0; i1 + US * i0 < nc; i0 += PF) {
#pragma unroll
          for (int k = 0; k < PF; ++k) {
            const int i = i1 + US * (i0 + k);
            if (i < nc) {
              if (G >= nst && !(vp.dbg & 8)) mbar_wait_sleep(bar_empty + 8 * st, ph ^ 1);
              const uint32_t ks0 = su32(sm + st * SG);
#pragma unroll
              for (int a = 0; a < TPT; ++a) {
                const int pos = pos0 + i * TN + 4 * a;
                const bool v = pos < seq && !(vp.dbg & 4);
                const uint8_t* src = kb + (size_t)(v ? (((uint32_t)pg[k][a] << pshift) + (uint32_t)(pos & pmask)) : 0u) * row_stride;
#if AV_ZFILL
                cp_async16(ks0 + soff0[a], src, v ? 16 : 0);
                cp_async16(ks0 + TILE + soff0[a], src + vdelta, v ? 16 : 0);
#else
                if (v) {
                  cp_async16_full(ks0 + soff0[a], src);
                  cp_async16_full(ks0 + TILE + soff0[a], src + vdelta);
                } else {  // past the end of the cached keys: zeros (they meet -inf scores, but must not be NaN)
                  asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(ks0 + soff0[a]), "r"(0) : "memory");
                  asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(ks0 + TILE + soff0[a]), "r"(0) : "memory");
                }
#endif
              }
              cp_async_commit();
              if (nmine == 0 && pt == 0) AV_STAMP(6);
              ++nmine;
              G += US;
              st += US;
              if (st >= nst) { st -= nst; ph ^= 1; }
              if (nmine - npub >= GD) {  // the warp's oldest pending unit has landed: publish it
#ifndef AV_EXP_NOWAIT  // timing experiment only (with dbg 8): never wait for the groups
                cp_async_wait<GD - 1>();
#endif
                publish();
              }
#pragma unroll
              for (int a = 0; a < TPT; ++a) {
                const int inx = i + US * PF, pn = pos0 + inx * TN + 4 * a;
                pg[k][a] = (inx < nc && pn < seq) ? __ldg(ptrow + (pn >> pshift)) : 0;
              }
            }
          }
        }
        gseq += nc;
        ua = ub;
      }
      while (npub < nmine) {  // the tail, oldest first: wait for exactly that unit's group
        const int left = nmine - npub - 1;  // groups younger than the oldest unpublished one
        if (left >= 4) cp_async_wait<4>();
        else if (left == 3) cp_async_wait<3>();
        else if (left == 2) cp_async_wait<2>();
        else if (left == 1) cp_async_wait<1>();
        else cp_async_wait<0>();
        publish();
      }
      if (pt == 0) AV_STAMP(7);
    }
    }
#if AV_LATE_PDL
    named_bar(6, 32 * NPW);  // every producer warp's last gather has landed: the dependent grid may launch
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    if (MODE == MODE_CLUSTER) {  // the start barrier's wait, then the merge barrier (partials pushed)
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      if (!AV_STASYNC) cooperative_groups::this_cluster().sync();
    }
  } else {
    // ================================================================ consumers (warpgroup h = KV head h of the pair)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(AV_CREG));
    uint8_t* qt = sm + LY.qt + h * TILE;
    const uint32_t vtb = su32(sm + LY.v16) + h * NVT * VTB;  // this head's transposed FP8 V tiles
    const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
    griddep_wait();
    if (tid == 0) AV_STAMP(14);
    if (MODE == MODE_CLUSTER) {  // the gates of the rows this CTA finalizes (cluster rank r: rows r, r + CL, ...)
      const int CL = vp.CL, b = cbp / npairs, pair = cbp % npairs;
      for (int it = tid; it < 1024 / CL; it += NCONS) {
        const int R = (it >> 3) * CL + crank, c = it & 7, h2 = R >> 6, r = R & 63;
        const int qh = (pair * 2 + h2) * 8 + (r & 7), t = b * QL + (r >> 3);
        asm volatile("prefetch.global.L1 [%0];" ::"l"(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 8 * c));
      }
    }

    // the softmax state of a finished segment -> output or partial
    auto finish_stream = [&](int bp) {
      float lt[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float x = l_r[e];
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        lt[e] = x;
      }
      const int b = bp / npairs, pair = bp % npairs;
      const int ge = (int)min((long long)vp.G, U);
      const int cf = owner_of(ustart[bp], U, ge), cl = owner_of(ustart[bp + 1] - 1, U, ge);
      const int k = cl - cf + 1;
      if (k == 1) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = 16 * wq + g8 + 8 * e, tok = r >> 3;
          const int qh = (pair * 2 + h) * 8 + (r & 7), t = b * QL + tok;
          const float inv = vscale / lt[e];
          float ss = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float x0 = o[4 * j + 2 * e] * inv, x1 = o[4 * j + 2 * e + 1] * inv;
            ss += x0 * x0 + x1 * x1;
          }
          ss += __shfl_xor_sync(0xffffffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          const float rs = rsqrtf(ss * (1.0f / D) + EPS) * inv;
          const __nv_bfloat16* gp = p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 2 * c4;
          __nv_bfloat16* op = p.out + (size_t)t * (p.hq * D) + qh * D + 2 * c4;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));
            *reinterpret_cast<__nv_bfloat162*>(op + 8 * j) =
                __floats2bfloat162_rn(__fdividef(o[4 * j + 2 * e] * rs, 1.0f + __expf(-g.x)),
                                      __fdividef(o[4 * j + 2 * e + 1] * rs, 1.0f + __expf(-g.y)));
          }
        }
        return;
      }
      float* slot = p.ws + (size_t)(blockIdx.x + bp) * SLOT;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int R = h * 64 + 16 * wq + g8 + 8 * e;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          __stcg(reinterpret_cast<float2*>(slot + R * D + 8 * j + 2 * c4), make_float2(o[4 * j + 2 * e], o[4 * j + 2 * e + 1]));
        if (c4 == 0) __stcg(reinterpret_cast<float2*>(slot + 128 * D + 2 * R), make_float2(m_r[e], lt[e]));
      }
      __threadfence();
      named_bar(1, NCONS);
#if AV_DMERGE
      // distributed merge: the pair's CTAs whose range ends inside the pair (all but a last CTA that goes on to the
      // next pair) wait until all k partials are published, then each merges its share of the 1024 row parts. All
      // CTAs are co-resident (one per SM) and a CTA waits only at its last segment, after it published every
      // earlier one: no circular wait. Counters arrive[bp] / done[bp]; the last participant to finish resets both.
      {
        const long long pend = ustart[bp + 1];
        const bool part = (long long)u1 <= pend;
        const int ucl = (int)(U * (cl + 1) / ge);  // range end of the pair's last CTA
        const int np = k - (ucl > pend ? 1 : 0), me = blockIdx.x - cf;
        int* arrive = p.tickets + bp;
        int* done = p.tickets + BP + bp;
        if (tid == 0) atomicAdd(arrive, 1);
        if (part) {
          if (tid == 0 && !AV_MUTANT) {  // AV_MUTANT: test control only (merges without waiting: stale slots)
            int v;
            while (true) {
              asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(arrive) : "memory");
              if (v >= k) break;
              __nanosleep(200);
            }
          }
          named_bar(1, NCONS);
          __threadfence();
          if (tid == 0 && me == 0) AV_STAMP(15);
          const float* s0 = p.ws + (size_t)(cf + bp) * SLOT;
          // shares in whole warps of items (the epilogue's 8-lane shuffles need every lane of the warp)
          const int i0 = 32 * ((32 * me) / np), i1 = 32 * ((32 * (me + 1)) / np);
          for (int it = i0 + tid; it < i1; it += NCONS) {
            float m, l, ov[8];
            merge_global(s0, k, it >> 3, it & 7, m, l, ov);
            epilogue_item(p, b, pair, it >> 3, it & 7, l, ov, vscale);
          }
          if (tid == 0 && me == 0) AV_STAMP(13);
          named_bar(1, NCONS);
          if (tid == 0) {
            __threadfence();
            if (atomicAdd(done, 1) == np - 1) {  // every participant has passed its wait
              *arrive = 0;
              *done = 0;
            }
          }
        }
      }
      if (false) {
#else
      if (tid == 0) {
        const int prev = atomicAdd(p.tickets + bp, 1);
        misc[0] = (prev == (AV_MUTANT ? 0 : k - 1));  // AV_MUTANT: test control only (first arriver merges)
        if (prev == k - 1) p.tickets[bp] = 0;
      }
      named_bar(1, NCONS);
      if (misc[0]) {
#endif
        __threadfence();
        if (tid == 0) AV_STAMP(15);  // probe: this CTA merges the pair (last arriver)
        const float* s0 = p.ws + (size_t)(cf + bp) * SLOT;
        for (int it = tid; it < 128 * 8; it += NCONS) {
          float m, l, ov[8];
          merge_global(s0, k, it >> 3, it & 7, m, l, ov);
          epilogue_item(p, b, pair, it >> 3, it & 7, l, ov, vscale);
        }
        if (tid == 0) AV_STAMP(13);
      }
      named_bar(1, NCONS);  // misc[0] reused by the next segment
    };

    // the block's 8 new tokens x 2 KV heads: K = rmsnorm (+ RoPE) / k_scale, V / v_scale, E4M3, written to the cache
    // at cache_loc and to the new-rows tile (rows = tokens). Thread: vector tid / 16, dims 4 (tid % 16) .. + 3.
    auto build_new = [&](int b, int pair) {
      const int v = tid >> 4, part = tid & 15, tok = v >> 1, h2 = v & 1, kvh = pair * 2 + h2, t = b * QL + tok;
      const __nv_bfloat16* rowp = p.qkv + (size_t)t * p.qkv_stride;
      const uint2 kr = *reinterpret_cast<const uint2*>(rowp + (p.hq + kvh) * D + 4 * part);
      const uint2 vr = *reinterpret_cast<const uint2*>(rowp + (p.hq + p.hkv + kvh) * D + 4 * part);
      const int64_t loc = p.cache_loc[t];
      float k[4], vv[4];
      {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
        k[0] = k01.x; k[1] = k01.y; k[2] = k23.x; k[3] = k23.y;
        vv[0] = v01.x; vv[1] = v01.y; vv[2] = v23.x; vv[3] = v23.y;
      }
      float ss = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float rs = rsqrtf(ss * (1.0f / D) + EPS);
#pragma unroll
      for (int i = 0; i < 4; ++i) k[i] *= rs;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float2 cs = ropet[tok * 32 + 2 * part + i];
          const float e = k[2 * i], od = k[2 * i + 1];
          k[2 * i] = e * cs.x - od * cs.y;
          k[2 * i + 1] = e * cs.y + od * cs.x;
        }
      }
      const float ik = 1.0f / kscale, iv = 1.0f / vscale;
      const uint32_t k8 = f2_to_f8x2(k[0] * ik, k[1] * ik) | (f2_to_f8x2(k[2] * ik, k[3] * ik) << 16);
      const uint32_t v8 = f2_to_f8x2(vv[0] * iv, vv[1] * iv) | (f2_to_f8x2(vv[2] * iv, vv[3] * iv) << 16);
      *reinterpret_cast<uint32_t*>(p.k_cache + (size_t)loc * row_stride + kvh * D + 4 * part) = k8;
      *reinterpret_cast<uint32_t*>(p.v_cache + (size_t)loc * row_stride + kvh * D + 4 * part) = v8;
      const int byte = h2 * D + 4 * part, off = swz(tok, byte >> 4) + (byte & 15);
      *reinterpret_cast<uint32_t*>(sm + LY.nt + off) = k8;
      *reinterpret_cast<uint32_t*>(sm + LY.nt + TILE + off) = v8;
    };

    auto prep_q = [&](int bp, bool has_new) {
      const int b = bp / npairs, pair = bp % npairs;
      named_bar(1, NCONS);
      if (rope) {
        const int tok = tid >> 5, pi = tid & 31;
        const float inv_freq = 1.0f / powf(p.rope_theta, (float)(2 * pi) / (float)D);
        float sn, cs;
        sincosf((float)p.positions[b * QL + tok] * inv_freq, &sn, &cs);
        ropet[tok * 32 + pi] = make_float2(cs, sn);
      }
      named_bar(1, NCONS);
      if (has_new) build_new(b, pair);
      const int r = ti >> 1, half = ti & 1, tok = r >> 3;
      const int qh = (pair * 2 + h) * 8 + (r & 7), t = b * QL + tok;
      const uint4* src = reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + qh * D + 32 * half);
      float x[32];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 w = src[k];
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(bw[j]);
          x[8 * k + 2 * j] = f.x;
          x[8 * k + 2 * j + 1] = f.y;
        }
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 32; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      const float rs = rsqrtf(ss * (1.0f / D) + EPS);
#pragma unroll
      for (int i = 0; i < 32; ++i) x[i] *= rs;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float2 cs = ropet[tok * 32 + 16 * half + i];
          const float e = x[2 * i], od = x[2 * i + 1];
          x[2 * i] = e * cs.x - od * cs.y;
          x[2 * i + 1] = e * cs.y + od * cs.x;
        }
      }
      // Q = hi + lo, both E4M3: hi in k-bytes 64 h .. (this head's K columns), lo in the other half of the row
      // (multiplied by this head's K through its own descriptor)
      uint32_t q8[8], l8[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t a = f2_to_f8x2(x[4 * k], x[4 * k + 1]), b2 = f2_to_f8x2(x[4 * k + 2], x[4 * k + 3]);
        q8[k] = a | (b2 << 16);
        const float2 ha = f8x2_to_f2(a), hb = f8x2_to_f2(b2);
        l8[k] = f2_to_f8x2(x[4 * k] - ha.x, x[4 * k + 1] - ha.y) | (f2_to_f8x2(x[4 * k + 2] - hb.x, x[4 * k + 3] - hb.y) << 16);
      }
      const int ch0 = 4 * h + 2 * half, cl0 = 4 * (1 - h) + 2 * half;
      *reinterpret_cast<uint4*>(qt + swz(r, ch0)) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
      *reinterpret_cast<uint4*>(qt + swz(r, ch0 + 1)) = make_uint4(q8[4], q8[5], q8[6], q8[7]);
      *reinterpret_cast<uint4*>(qt + swz(r, cl0)) = make_uint4(l8[0], l8[1], l8[2], l8[3]);
      *reinterpret_cast<uint4*>(qt + swz(r, cl0 + 1)) = make_uint4(l8[4], l8[5], l8[6], l8[7]);
      fence_async_smem();
      if (has_new) named_bar(1, NCONS);  // the new-rows tile (both heads' rows) is complete
      else named_bar(2 + h, 128);
      if (PVT && has_new) {  // the new rows' V^T (this warpgroup's head), next to the tile as in a ring stage
        const uint32_t vs = su32(sm + LY.nt) + TILE, vt = su32(sm + LY.nt) + 2 * TILE + h * VTB;
#pragma unroll
        for (int db = 0; db < 64; db += 32) {
          const int key = 16 * wq + (lane & 7) + 8 * ((lane >> 3) & 1), chunk = 4 * h + (db >> 4) + (lane >> 4);
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(vs + swz(key, chunk), r0, r1, r2, r3);
          const int mi = lane >> 3, nn = db + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
          stsm_x4(vt + ((nn >> 3) * 4 + wq) * 128 + (nn & 7) * 16, __byte_perm(r0, r1, 0x6420),
                  __byte_perm(r0, r1, 0x7531), __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
        }
        fence_async_smem();
        named_bar(2 + h, 128);
      }
    };

    float s0[32], s1[32];  // scores of even / odd units: QK(j+1) runs into one while softmax(j) reads the other
#pragma unroll
    for (int k = 0; k < 32; ++k) s0[k] = s1[k] = 0.f;
    uint32_t qa[4][4];  // AV_RSQK: this thread's Q A fragments (hi k 0..31, hi 32..63, lo 0..31, lo 32..63)
    uint32_t pa0[2][4], pa1[2][4];  // P (E4M3) of even / odd units (an in-flight PV reads one while softmax writes the other)
    const uint64_t dq = gdesc(su32(qt), 16, 1024);
    int st = 0, ph = 0;  // ring position of the next unit to wait for
    auto advance = [&]() { if (++st == nst) { st = 0; ph ^= 1; } };
    const uint64_t dk0 = gdesc(su32(sm), 16, 1024);  // stage s: + s * (STAGE >> 4)
#if AV_CLEAN
    // warp-uniform descriptor words (head from a lane-0 broadcast): K-major 128 B swizzle (LBO 16, SBO 1024) for K,
    // no swizzle (LBO 128, SBO 512) for V^T; the address field (lo bits 0..13) moves in lo only
    const int hu = __shfl_sync(0xffffffffu, h, 0);
    const uint32_t klo0 = ((su32(sm) & 0x3FFFF) >> 4) + 4 * hu + (1u << 16), khi = (1024u >> 4) | (1u << 30);
    const uint32_t vtbu = su32(sm + LY.v16) + hu * NVT * VTB;
    const uint32_t vlo0 = ((vtbu & 0x3FFFF) >> 4) + ((uint32_t)(AV_VT_LBO0 >> 4) << 16), vhi = AV_VT_SBO0 >> 4;
#endif
    auto issue_qk = [&](float (&sd)[32], int off) {  // S = Q K^T of the K tile at smem offset off (after its full barrier)
      const uint64_t dk = dk0 + (uint64_t)(off >> 4);
#if AV_CLEAN && AV_RSQK && AV_QLO
      wg_qk4_rs_lh(sd, qa, klo0 + ((uint32_t)off >> 4), khi);
      return;
#endif
#if AV_RSQK
      if (AV_QLO) wg_qk4_rs(sd, qa, dk + 2 * (2 * h), dk + 2 * (2 * h + 1));
      else wg_qk2_rs(sd, qa, dk + 2 * (2 * h), dk + 2 * (2 * h + 1));
      return;
#endif
#if AV_ONEASM && !defined(AV_EXP_NOLO)
      wg_qk4(sd, dq + 2 * (2 * h), dk + 2 * (2 * h), dq + 2 * (2 * h + 1), dk + 2 * (2 * h + 1),  // Q hi
             dq + 2 * (2 * (1 - h)), dk + 2 * (2 * h), dq + 2 * (2 * (1 - h) + 1), dk + 2 * (2 * h + 1));  // Q lo
      return;
#endif
      wg_fence();
      wg_qk(sd, dq + 2 * (2 * h), dk + 2 * (2 * h), 0);          // Q hi
      wg_qk(sd, dq + 2 * (2 * h + 1), dk + 2 * (2 * h + 1), 1);
#ifndef AV_EXP_NOLO  // timing experiment only: without the Q lo k-steps
      wg_qk(sd, dq + 2 * (2 * (1 - h)), dk + 2 * (2 * h), 1);    // Q lo (the other half of the Q row)
      wg_qk(sd, dq + 2 * (2 * (1 - h) + 1), dk + 2 * (2 * h + 1), 1);
#endif
      wg_commit();
    };
    // transposed V tile b: k-step kk (32 keys = 2 core-matrix columns) at + 256 bytes (+ 16 in the descriptor)
#ifndef AV_VT_LBO
#define AV_VT_LBO 128
#define AV_VT_SBO 512
#endif
    const uint64_t dv0 = gdesc_ns(vtb, AV_VT_LBO, AV_VT_SBO), dv1 = gdesc_ns(vtb + VTB, AV_VT_LBO, AV_VT_SBO);
    // PVT: O += P Vt with the V^T of the stage (or new-rows tile) at smem offset voff
    auto issue_pv_at = [&](const uint32_t (&pa)[2][4], int voff) {
      const uint32_t va = su32(sm) + (uint32_t)voff + 2 * TILE + (uint32_t)hu * VTB;
      wg_pv8x2_lh(o, pa[0], pa[1], ((va & 0x3FFFF) >> 4) + ((uint32_t)(AV_VT_LBO0 >> 4) << 16), vhi);
    };
    auto issue_pv = [&](const uint32_t (&pa)[2][4], int buf) {  // O += P Vt of tile buf (+ row sums)
#if AV_CLEAN
      wg_pv8x2_lh(o, pa[0], pa[1], vlo0 + (uint32_t)buf * (VTB >> 4), vhi);
      return;
#endif
      const uint64_t dv = buf ? dv1 : dv0;
#if AV_ONEASM
      wg_pv8x2(o, pa[0], pa[1], dv, dv + 16);
      return;
#endif
      wg_fence();
      wg_pv8(o, pa[0], dv);
      wg_pv8(o, pa[1], dv + 16);
      wg_commit();
    };
    // head h's V of the tile at smem offset off (E4M3 [key][128 B], 128B-swizzled; head h = bytes 64 h ..) ->
    // transposed tile buf, FA3's LDSM.T + byte permute + STSM: warp wq takes keys 16 wq .. 16 wq + 15 (core-matrix
    // column kc = wq). After the permute lane t holds, for dims d, d + 1, the keys {2c, 2c+1, 8+2c, 9+2c} (c = t % 4)
    // of the 16: the key order of the P registers (QK accumulator columns 2c, 2c+1, 8+2c, 9+2c), so P needs no
    // shuffles and the tile's logical key k <-> physical key {0,1,8,9, 2,3,10,11, ...}[k].
#if AV_CLEAN
    uint32_t cvs[2], cvd[2];  // per-lane LDSM / STSM offsets of conv_v (pinned: not rematerialized per unit)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int db = 32 * i, key = 16 * wq + (lane & 7) + 8 * ((lane >> 3) & 1), chunk = 4 * h + (db >> 4) + (lane >> 4);
      const int mi = lane >> 3, n = db + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
      cvs[i] = pin_u32((uint32_t)swz(key, chunk));
      cvd[i] = pin_u32((uint32_t)(((n >> 3) * 4 + wq) * 128 + (n & 7) * 16));
    }
    const uint32_t smb = su32(sm) + TILE;
#endif
    auto conv_v = [&](int off, int buf) {
#if AV_CLEAN
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(smb + (uint32_t)off + cvs[i], r0, r1, r2, r3);
        stsm_x4(vtbu + (uint32_t)buf * VTB + cvd[i], __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
      }
      return;
#endif
      const uint32_t vs = su32(sm + off + TILE);
      const uint32_t vd = vtb + buf * VTB;
      const int k0 = 16 * wq;
#pragma unroll
      for (int db = 0; db < 64; db += 32) {
        // ldmatrix rows: lane L -> matrix L / 8 (keys + 8 (bit 0), dims + 16 (bit 1)), row L % 8
        const int key = k0 + (lane & 7) + 8 * ((lane >> 3) & 1);
        const int chunk = 4 * h + (db >> 4) + (lane >> 4);
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vs + swz(key, chunk), r0, r1, r2, r3);
        const uint32_t w0 = __byte_perm(r0, r1, 0x6420), w1 = __byte_perm(r0, r1, 0x7531);
        const uint32_t w2 = __byte_perm(r2, r3, 0x6420), w3 = __byte_perm(r2, r3, 0x7531);
        // stmatrix rows: lane L -> matrix L / 8: dims db + 2 r + {0, 1, 16, 17}[L / 8], r = L % 8
        const int mi = lane >> 3, n = db + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
        stsm_x4(vd + ((n >> 3) * 4 + wq) * 128 + (n & 7) * 16, w0, w1, w2, w3);
      }
    };
    auto release = [&](int s_) {  // every lane of the warp is done with stage s_
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar_empty + 8 * s_) : "memory");
    };
    // ping-pong: warpgroup h issues its tensor work after the other one has issued its own (named barriers 4 + h)
    auto pp_sync = [&]() { if (AV_PINGPONG) named_bar(4 + h, NCONS); };
    auto pp_arrive = [&]() { if (AV_PINGPONG) named_arrive(4 + (1 - h), NCONS); };
    if (AV_PINGPONG && h == 1) named_arrive(4, NCONS);  // warpgroup 0 goes first

    bool first = true;
    int u = u0;
    while (u < u1) {
      const int bp = find_bp(u);
      const int ua = u, ub = min(u1, ustart[bp + 1]), n = ub - ua;
      const int seq = seqs[bp / npairs];
      const int base = p.window ? max(0, seq - (p.window - 1)) : 0;
      const int t0 = ua - ustart[bp], tnew = ustart[bp + 1] - ustart[bp] - 1;
      prep_q(bp, ub == ustart[bp + 1]);
#if AV_RSQK
      {  // A fragment (m64k32, 8-bit): a0 / a2 = row 16 wq + lane / 4, a1 / a3 = + 8; k = 4 (lane % 4) .. + 3, a2 / a3 + 16
        const int r0 = 16 * wq + (lane >> 2), c = lane & 3;
        const int cb[4] = {4 * h, 4 * h + 2, 4 * (1 - h), 4 * (1 - h) + 2};  // first 16-byte chunk of each k-step
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int r = r0 + 8 * (i & 1), ch = cb[ks] + (i >> 1);
            qa[ks][i] = *reinterpret_cast<const uint32_t*>(qt + r * ROWB + ((ch ^ (r & 7)) << 4) + 4 * c);
          }
      }
#endif
#pragma unroll
      for (int k = 0; k < 36; ++k) o[k] = 0.f;
      m_r[0] = m_r[1] = -1e30f;
      l_r[0] = l_r[1] = 0.f;
      if (vp.dbg & 8) { u = ub; continue; }  // diagnostics: producer alone (stages overwritten, nothing consumed)
      if (vp.dbg & 1) {  // diagnostics: gather only
        for (int j = 0; j < n; ++j) {
          if (t0 + j == tnew) continue;  // the new-rows tile has no ring stage
          mbar_wait(bar_full + 8 * st, ph);
          release(st);
          advance();
        }
        u = ub;
        continue;
      }
      // online softmax of the scores in s for unit t of the pair -> P (FP16 A fragments); returns whether the
      // running max moved (then alpha holds the O rescale factors, to apply once the previous PV has completed)
      auto softmax = [&](float (&s)[32], uint32_t (&pa)[2][4], int t, float (&alpha)[2]) -> bool {
        const bool is_new = (t == tnew);
        const int kp0 = base + t * TN;
        const int nvalid = is_new ? QL : min(TN, seq - kp0);
        const bool need_mask = is_new || nvalid < TN || (p.window && kp0 <= seq + (QL - 1) - p.window);
        if (need_mask) {  // visible columns of row e: [lo[e], hi[e])
          int lo[2], hi[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int tq = 2 * wq + e;
            lo[e] = (!is_new && p.window) ? max(0, seq + tq - p.window + 1 - kp0) : 0;
            hi[e] = is_new ? tq + 1 : nvalid;
          }
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int col = 8 * jj + 2 * c4 + (e & 1);
              s[4 * jj + e] = (col >= lo[e >> 1] && col < hi[e >> 1]) ? s[4 * jj + e] : -INFINITY;
            }
          }
        }
        // row max over the quad; lazy rescale: the running max moves only when a row's max exceeds it by more
        // than 8 (exp2 units), so P <= 2^8 (FP16-safe) and O / l are rescaled rarely; the decision is warp-uniform
        bool moved = false;
        float mx[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {  // tree of scalars (an array here was kept in local memory)
          const float a0 = fmaxf(s[2 * e], s[2 * e + 1]), a1 = fmaxf(s[4 + 2 * e], s[5 + 2 * e]);
          const float a2 = fmaxf(s[8 + 2 * e], s[9 + 2 * e]), a3 = fmaxf(s[12 + 2 * e], s[13 + 2 * e]);
          const float a4 = fmaxf(s[16 + 2 * e], s[17 + 2 * e]), a5 = fmaxf(s[20 + 2 * e], s[21 + 2 * e]);
          const float a6 = fmaxf(s[24 + 2 * e], s[25 + 2 * e]), a7 = fmaxf(s[28 + 2 * e], s[29 + 2 * e]);
          const float t0 = fmaxf(fmaxf(a0, a4), fmaxf(a1, a5)), t1 = fmaxf(fmaxf(a2, a6), fmaxf(a3, a7));
          const float tm = fmaxf(t0, t1);
          mx[e] = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
          mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 2)) * sc;
        }
        if (__any_sync(0xffffffffu, mx[0] > m_r[0] + 8.f || mx[1] > m_r[1] + 8.f)) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float mn = fmaxf(m_r[e], mx[e]);
            alpha[e] = ex2(m_r[e] - mn);
            m_r[e] = mn;
          }
          moved = true;
        }
        const float nm[2] = {-m_r[0], -m_r[1]};
#pragma unroll
        for (int q = 0; q < 32; ++q) s[q] = fmaf(s[q], sc, nm[(q >> 1) & 1]);
        // P = exp2(x - m) <= 2^8 in E4M3 (FA3's precision for P); A fragment of k-step kk: a0 = row g8, keys (cols)
        // 2c, 2c+1, 8+2c, 9+2c of the first 16, a1 = row g8 + 8, a2 / a3 = the second 16
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const int j0 = 4 * (4 * kk);  // s index of column block 8 (4 kk)
          pa[kk][0] = e4m3x4(ex2(s[j0]), ex2(s[j0 + 1]), ex2(s[j0 + 4]), ex2(s[j0 + 5]));
          pa[kk][1] = e4m3x4(ex2(s[j0 + 2]), ex2(s[j0 + 3]), ex2(s[j0 + 6]), ex2(s[j0 + 7]));
          pa[kk][2] = e4m3x4(ex2(s[j0 + 8]), ex2(s[j0 + 9]), ex2(s[j0 + 12]), ex2(s[j0 + 13]));
          pa[kk][3] = e4m3x4(ex2(s[j0 + 10]), ex2(s[j0 + 11]), ex2(s[j0 + 14]), ex2(s[j0 + 15]));
        }
        return moved;
      };
      auto rescale_o = [&](const float (&alpha)[2]) {
#pragma unroll
        for (int jj = 0; jj < 9; ++jj) {
          o[4 * jj] *= alpha[0]; o[4 * jj + 1] *= alpha[0];
          o[4 * jj + 2] *= alpha[1]; o[4 * jj + 3] *= alpha[1];
        }
      };
      // Pipeline per unit j (two score buffers, two P buffers, two FP16 V buffers): entry with QK(j) and PV(j-1)
      // committed; wait 1 -> S(j); V(j) -> FP16, stage released; QK(j+1) issued (or an empty group); softmax(j)
      // overlaps PV(j-1) and QK(j+1); wait 1 -> PV(j-1) done; rescale O; PV(j) issued. Empty commit groups keep the
      // group count uniform (unit 0 has no PV(-1), the last unit no QK(j+1)).
      float al[2] = {1.f, 1.f};
      auto take = [&](int j, int& off, int& sidx) {  // unit j's K/V tile: the new-rows tile or the next ring stage
        if (t0 + j == tnew) { off = LY.nt; sidx = -1; return; }
        if (!(vp.dbg & 16)) mbar_wait(bar_full + 8 * st, ph);
        off = st * SG;
        sidx = (vp.dbg & 16) ? -1 : st;  // dbg 16: compute on whatever the stage holds, no hand-off
        advance();
      };
#if AV_K128
      // two units (128 keys) per step: scores s0 (unit A) and s1 (unit B, -inf if absent), P of 4 k32 steps,
      // transposed V tiles [step buffer][A, B]; FA3 order (QK(J), PV(J-1), V(J) transpose, wait 1, softmax(J),
      // wait 0, rescale)
      auto mask_s = [&](float (&sd)[32], int t) {  // t < 0: a missing second unit (all -inf)
        const bool is_new = (t == tnew);
        const int kp0 = base + t * TN;
        const int nvalid = t < 0 ? 0 : (is_new ? QL : min(TN, seq - kp0));
        if (t < 0 || is_new || nvalid < TN || (p.window && kp0 <= seq + (QL - 1) - p.window)) {
          int lo[2], hi[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int tq = 2 * wq + e;
            lo[e] = (t >= 0 && !is_new && p.window) ? max(0, seq + tq - p.window + 1 - kp0) : 0;
            hi[e] = t < 0 ? 0 : (is_new ? tq + 1 : nvalid);
          }
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int col = 8 * jj + 2 * c4 + (e & 1);
              sd[4 * jj + e] = (col >= lo[e >> 1] && col < hi[e >> 1]) ? sd[4 * jj + e] : -INFINITY;
            }
          }
        }
      };
      auto softmax2 = [&](uint32_t (&pa)[4][4], float (&alpha)[2]) -> bool {
        bool moved = false;
        float mx[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {  // scalar tree over both units' 32 + 32 values of the row pair
#define AV_M2(jj) fmaxf(fmaxf(s0[4 * (jj) + 2 * e], s0[4 * (jj) + 2 * e + 1]), fmaxf(s1[4 * (jj) + 2 * e], s1[4 * (jj) + 2 * e + 1]))
          const float a0 = AV_M2(0), a1 = AV_M2(1), a2 = AV_M2(2), a3 = AV_M2(3);
          const float a4 = AV_M2(4), a5 = AV_M2(5), a6 = AV_M2(6), a7 = AV_M2(7);
#undef AV_M2
          const float t0 = fmaxf(fmaxf(a0, a4), fmaxf(a1, a5)), t1 = fmaxf(fmaxf(a2, a6), fmaxf(a3, a7));
          const float tm = fmaxf(t0, t1);
          mx[e] = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
          mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 2)) * sc;
        }
        if (__any_sync(0xffffffffu, mx[0] > m_r[0] + 8.f || mx[1] > m_r[1] + 8.f)) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float mn = fmaxf(m_r[e], mx[e]);
            alpha[e] = ex2(m_r[e] - mn);
            m_r[e] = mn;
          }
          moved = true;
        }
        const float nm[2] = {-m_r[0], -m_r[1]};
#pragma unroll
        for (int q = 0; q < 32; ++q) { s0[q] = fmaf(s0[q], sc, nm[(q >> 1) & 1]); s1[q] = fmaf(s1[q], sc, nm[(q >> 1) & 1]); }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const int j0 = 4 * (4 * kk);
          pa[kk][0] = e4m3x4(ex2(s0[j0]), ex2(s0[j0 + 1]), ex2(s0[j0 + 4]), ex2(s0[j0 + 5]));
          pa[kk][1] = e4m3x4(ex2(s0[j0 + 2]), ex2(s0[j0 + 3]), ex2(s0[j0 + 6]), ex2(s0[j0 + 7]));
          pa[kk][2] = e4m3x4(ex2(s0[j0 + 8]), ex2(s0[j0 + 9]), ex2(s0[j0 + 12]), ex2(s0[j0 + 13]));
          pa[kk][3] = e4m3x4(ex2(s0[j0 + 10]), ex2(s0[j0 + 11]), ex2(s0[j0 + 14]), ex2(s0[j0 + 15]));
          pa[2 + kk][0] = e4m3x4(ex2(s1[j0]), ex2(s1[j0 + 1]), ex2(s1[j0 + 4]), ex2(s1[j0 + 5]));
          pa[2 + kk][1] = e4m3x4(ex2(s1[j0 + 2]), ex2(s1[j0 + 3]), ex2(s1[j0 + 6]), ex2(s1[j0 + 7]));
          pa[2 + kk][2] = e4m3x4(ex2(s1[j0 + 8]), ex2(s1[j0 + 9]), ex2(s1[j0 + 12]), ex2(s1[j0 + 13]));
          pa[2 + kk][3] = e4m3x4(ex2(s1[j0 + 10]), ex2(s1[j0 + 11]), ex2(s1[j0 + 14]), ex2(s1[j0 + 15]));
        }
        return moved;
      };
      auto qk4 = [&](float (&sd)[32], int off) {
        const uint64_t dk = dk0 + (uint64_t)(off >> 4);
        wg_qk(sd, dq + 2 * (2 * h), dk + 2 * (2 * h), 0);
        wg_qk(sd, dq + 2 * (2 * h + 1), dk + 2 * (2 * h + 1), 1);
        wg_qk(sd, dq + 2 * (2 * (1 - h)), dk + 2 * (2 * h), 1);
        wg_qk(sd, dq + 2 * (2 * (1 - h) + 1), dk + 2 * (2 * h + 1), 1);
      };
      auto issue_qk2 = [&](int offA, int offB) { wg_fence(); qk4(s0, offA); qk4(s1, offB); wg_commit(); };
      auto issue_pv2 = [&](const uint32_t (&pa)[4][4], int buf) {
        const uint64_t da = gdesc_ns(vtb + (2 * buf) * VTB, AV_VT_LBO, AV_VT_SBO);
        const uint64_t db = gdesc_ns(vtb + (2 * buf + 1) * VTB, AV_VT_LBO, AV_VT_SBO);
        wg_fence();
        wg_pv8(o, pa[0], da);
        wg_pv8(o, pa[1], da + 16);
        wg_pv8(o, pa[2], db);
        wg_pv8(o, pa[3], db + 16);
        wg_commit();
      };
      uint32_t pq0[4][4], pq1[4][4];  // P of the current / next step
      const int nM = (n + 1) >> 1;
      auto pick2 = [&](int J, int& oA, int& sA_, int& oB, int& sB_, int& tB) {
        take(2 * J, oA, sA_);
        tB = 2 * J + 1 < n ? t0 + 2 * J + 1 : -1;
        if (tB >= 0) take(2 * J + 1, oB, sB_);
        else { oB = oA; sB_ = -1; }
      };
      {
        int oA, sA_, oB, sB_, tB;
        pick2(0, oA, sA_, oB, sB_, tB);
        if (first && tid == 0) AV_STAMP(2);
        first = false;
        issue_qk2(oA, oB);
        conv_v(oA, 0);
        if (tB >= 0) conv_v(oB, 1);
        fence_async_smem();
        wg_wait0();
        fence_regs(s0);
        fence_regs(s1);
        if (sA_ >= 0) release(sA_);
        if (sB_ >= 0) release(sB_);
        named_bar(2 + h, 128);
        mask_s(s0, t0);
        mask_s(s1, tB);
        softmax2(pq0, al);
      }
      auto step2 = [&](uint32_t (&pn)[4][4], const uint32_t (&pp)[4][4], int J) {
        int oA, sA_, oB, sB_, tB;
        pick2(J, oA, sA_, oB, sB_, tB);
        issue_qk2(oA, oB);
        issue_pv2(pp, (J - 1) & 1);
        conv_v(oA, 2 * (J & 1));
        if (tB >= 0) conv_v(oB, 2 * (J & 1) + 1);
        fence_async_smem();
        wg_wait1();
        fence_regs(s0);
        fence_regs(s1);
        if (sA_ >= 0) release(sA_);
        if (sB_ >= 0) release(sB_);
        named_bar(2 + h, 128);
        mask_s(s0, t0 + 2 * J);
        mask_s(s1, tB);
        const bool moved = softmax2(pn, al);
        wg_wait0();
        fence_regs(o);
        if (moved) rescale_o(al);
      };
      for (int J = 1; J < nM; J += 2) {
        step2(pq1, pq0, J);
        if (J + 1 < nM) step2(pq0, pq1, J + 1);
      }
      if ((nM - 1) & 1) issue_pv2(pq1, 1);
      else issue_pv2(pq0, 0);
#elif AV_TWO_S == 2
      // FA3 two-stage order: at step j, QK(j+1) and PV(j-1) are in flight while V(j) is transposed and softmax(j)
      // runs on S(j) (completed in the previous step); wait 0; O rescaled. Every input of a wgmma (P, O, the
      // descriptors; S is output-only, AV_ONEASM) is defined before its pipeline starts: ptxas keeps them async.
      int offA, sidA;
      take(0, offA, sidA);
      if (first && tid == 0) AV_STAMP(2);
      first = false;
      issue_qk(s0, offA);
      if (!AV_PVFIRST) {
        wg_wait0();
        fence_regs(s0);
      }
      auto step2s = [&](float (&sc)[32], float (&sn)[32], uint32_t (&pn)[2][4], const uint32_t (&pp)[2][4], int j) {
        int noff = LY.nt, nsid = -1;  // past the last unit: a dummy QK on the new-rows tile, so that S is always
        if (j + 1 < n) take(j + 1, noff, nsid);  // the output of an issue (no register merge of async results)
        issue_qk(sn, noff);
        fence_regs(sn);
        if (j > 0) issue_pv(pp, (j - 1) & 1);
        conv_v(offA, j & 1);  // its buffer's last reader PV(j-2) completed in the previous step
        if (sidA >= 0) release(sidA);  // K(j) read by QK(j), V(j) transposed
        fence_async_smem();
        const bool moved = softmax(sc, pn, t0 + j, al);
#if AV_PFENCE
        // pin P(j) (all its ex2 / packing) before the wait: without this the compiler sinks most of the softmax
        // below wait_group 0, i.e. after QK(j+1) and PV(j-1) complete, and the overlap is lost (seen in the SASS)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(pn[kk][q])::"memory");
#endif
        wg_wait0();
#if AV_PFENCE
        // keep P(j-1) (the in-flight PV's A operand) alive up to the wait: otherwise ptxas reuses its registers for
        // the softmax temporaries and must hoist the wait (WARPGROUP.DEPBAR) above most of the softmax
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" ::"r"(pp[kk][q]) : "memory");
#endif
        fence_regs(sn);
        fence_regs(o);
        if (moved) rescale_o(al);
        named_bar(2 + h, 128);  // every thread's V(j)^T is in place before PV(j)
        offA = noff;
        sidA = nsid;
      };
      if constexpr (PVT) {
        // the producer wrote each stage's V^T: no transpose here; unit j's stage (K and V^T) is released once
        // PV(j) has completed, at the end of step j + 1
        int prevOff = 0, prevSid = -1;
        auto step2v = [&](float (&sc)[32], float (&sn)[32], uint32_t (&pn)[2][4], const uint32_t (&pp)[2][4], int j) {
          int noff = LY.nt, nsid = -1;
          if (j + 1 < n) take(j + 1, noff, nsid);
          issue_qk(sn, noff);
          fence_regs(sn);
          if (j > 0) issue_pv_at(pp, prevOff);
          const bool moved = softmax(sc, pn, t0 + j, al);
          wg_wait0();
          fence_regs(sn);
          fence_regs(o);
          if (j > 0 && prevSid >= 0) release(prevSid);  // PV(j-1) done: unit j-1's stage is free
          if (moved) rescale_o(al);
          prevOff = offA;
          prevSid = sidA;
          offA = noff;
          sidA = nsid;
        };
        for (int j = 0; j < n; j += 2) {
          step2v(s0, s1, pa0, pa1, j);
          if (j + 1 < n) step2v(s1, s0, pa1, pa0, j + 1);
        }
        if ((n - 1) & 1) issue_pv_at(pa1, prevOff);
        else issue_pv_at(pa0, prevOff);
        wg_wait0();
        fence_regs(o);
        if (prevSid >= 0) release(prevSid);
      } else {
#if AV_PVFIRST
      // PV(j-1) first, then QK(j+1): wait_group 2 retires QK(j) (S(j) for softmax(j)), wait_group 1 retires PV(j-1)
      // (O rescaled) while QK(j+1) stays in flight across the step boundary
      auto step2p = [&](float (&sc)[32], float (&sn)[32], uint32_t (&pn)[2][4], const uint32_t (&pp)[2][4], int j) {
        if (j > 0) issue_pv(pp, (j - 1) & 1);
        else wg_commit();  // the empty "PV(-1)" group
        int noff = LY.nt, nsid = -1;
        if (j + 1 < n) take(j + 1, noff, nsid);
        issue_qk(sn, noff);
        fence_regs(sn);
        wg_wait2();
        fence_regs(sc);
        conv_v(offA, j & 1);
        if (sidA >= 0) release(sidA);
        fence_async_smem();
        const bool moved = softmax(sc, pn, t0 + j, al);
        wg_wait1();
        fence_regs(o);
        if (moved) rescale_o(al);
        named_bar(2 + h, 128);
        offA = noff;
        sidA = nsid;
      };
      if (true) {
        int j = 0;
        for (; j + 1 < n; j += 2) {
          step2p(s0, s1, pa0, pa1, j);
          step2p(s1, s0, pa1, pa0, j + 1);
        }
        if (j < n) step2p(s0, s1, pa0, pa1, j);
      } else
#endif
      for (int j = 0; j < n; j += 2) {
        step2s(s0, s1, pa0, pa1, j);
        if (j + 1 < n) step2s(s1, s0, pa1, pa0, j + 1);
      }
      if ((n - 1) & 1) issue_pv(pa1, 1);
      else issue_pv(pa0, 0);
      }
#elif AV_TWO_S
      int coff, cst;
      take(0, coff, cst);
      if (first && tid == 0) AV_STAMP(2);
      first = false;
      issue_qk(s0, coff);
      wg_commit();  // the empty "PV(-1)" group
      auto step = [&](float (&sc)[32], float (&sn)[32], uint32_t (&pn)[2][4], const uint32_t (&pp)[2][4], int j) {
        wg_wait1();  // QK(j) done
        fence_regs(sc);
#ifndef AV_EXP_NOCONV  // timing experiment only: no V conversion / fence / barrier (wrong results)
        conv_v(coff, j & 1);  // its last reader PV(j-2) completed in the previous step
#endif
        if (cst >= 0) release(cst);  // K(j) read, V(j) converted
        int noff = 0, nst2 = -1;
        if (j + 1 < n) {
          take(j + 1, noff, nst2);
          issue_qk(sn, noff);
        } else {
          wg_commit();  // empty in place of QK(j+1)
        }
        const bool moved = softmax(sc, pn, t0 + j, al);
        wg_wait1();  // PV(j-1) done
        fence_regs(o);
#ifndef AV_EXP_NORESC  // compile experiment only (wrong results)
        if (moved) rescale_o(al);
#endif
#ifndef AV_EXP_NOCONV
        fence_async_smem();
        named_bar(2 + h, 128);  // every thread's FP16 V(j) is in place
#endif
        issue_pv(pn, j & 1);
        coff = noff;
        cst = nst2;
      };
      for (int j = 0; j < n; j += 2) {
        step(s0, s1, pa0, pa1, j);
        if (j + 1 < n) step(s1, s0, pa1, pa0, j + 1);
      }
#else
      // single score buffer (FA3 order): QK(j) and PV(j-1) issued back to back, V(j) transposed under them,
      // wait 1 -> S(j), softmax(j) overlaps PV(j-1), wait 0, rescale
      {
        int off0, sid0;
        take(0, off0, sid0);
        if (first && tid == 0) AV_STAMP(2);
        first = false;
        issue_qk(s0, off0);
        wg_wait0();
        fence_regs(s0);
        conv_v(off0, 0);
        if (sid0 >= 0) release(sid0);
        fence_async_smem();
        named_bar(2 + h, 128);
        softmax(s0, pa0, t0, al);
      }
      auto unit_step = [&](uint32_t (&pn)[2][4], const uint32_t (&pp)[2][4], int j) {
        int off, sid;
        take(j, off, sid);
        issue_qk(s0, off);
        issue_pv(pp, (j - 1) & 1);
        conv_v(off, j & 1);  // under QK(j); PV(j-2), the buffer's last reader, completed in the previous step
        fence_async_smem();
        wg_wait1();
        fence_regs(s0);
        if (sid >= 0) release(sid);
        named_bar(2 + h, 128);
        const bool moved = softmax(s0, pn, t0 + j, al);
        wg_wait0();
        fence_regs(o);
        if (moved) rescale_o(al);
      };
      for (int j = 1; j < n; j += 2) {
        unit_step(pa1, pa0, j);
        if (j + 1 < n) unit_step(pa0, pa1, j + 1);
      }
      if ((n - 1) & 1) issue_pv(pa1, 1);
      else issue_pv(pa0, 0);
#endif
      wg_wait0();
      fence_regs(o);
      u = ub;
      l_r[0] = o[32];
      l_r[1] = o[34];
      if (MODE == MODE_STREAM) finish_stream(bp);
    }
    if (tid == 0) AV_STAMP(3);
#if AV_LATE_PDL
    asm volatile("griddepcontrol.launch_dependents;");  // (in case the trigger counts every thread of the CTA)
#endif
    if (MODE == MODE_CLUSTER) {
      // push this CTA's partial rows to their owners (rank R mod CL merges row R): per (src rank, R / CL) a 144-byte
      // record: O / l as F16 in the lane's own column order (part 2 c4 + half: columns 8j + 2c4 + {0, 1}, j in
      // [4 half, 4 half + 4)), then (m, l). Two 16-byte remote stores per row per lane.
      namespace cg = cooperative_groups;
      cg::cluster_group cluster = cg::this_cluster();
      const int CL = vp.CL, NC = vp.NC, RPC = 128 / CL;
      const int b = cbp / npairs, pair = cbp % npairs;
      uint8_t* rcv = sm + LY.rcv;
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every peer has started
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float x = l_r[e];
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        const float inv = x > 0.f ? 1.0f / x : 0.f;
        const int R = h * 64 + 16 * wq + g8 + 8 * e;
#if AV_STASYNC
        // st.async + complete_tx on the owner's receive barrier: no cluster-wide release / acquire barrier
        const uint32_t own = (uint32_t)(R % CL), roff = (crank * RPC + R / CL) * RCVB;
        uint32_t rdst, rbar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(su32(rcv) + roff), "r"(own));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(bar_full + 128), "r"(own));
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint4 w;
          w.x = pack_h2(o[4 * (4 * hf + 0) + 2 * e] * inv, o[4 * (4 * hf + 0) + 2 * e + 1] * inv);
          w.y = pack_h2(o[4 * (4 * hf + 1) + 2 * e] * inv, o[4 * (4 * hf + 1) + 2 * e + 1] * inv);
          w.z = pack_h2(o[4 * (4 * hf + 2) + 2 * e] * inv, o[4 * (4 * hf + 2) + 2 * e + 1] * inv);
          w.w = pack_h2(o[4 * (4 * hf + 3) + 2 * e] * inv, o[4 * (4 * hf + 3) + 2 * e + 1] * inv);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                       ::"r"(rdst + (2 * c4 + hf) * 16), "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(rbar) : "memory");
        }
        if (c4 == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       ::"r"(rdst + 128), "r"(__float_as_uint(m_r[e])), "r"(__float_as_uint(x)), "r"(rbar) : "memory");
#else
        uint8_t* dst = (uint8_t*)cluster.map_shared_rank((void*)rcv, R % CL) + (crank * RPC + R / CL) * RCVB;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint4 w;
          w.x = pack_h2(o[4 * (4 * hf + 0) + 2 * e] * inv, o[4 * (4 * hf + 0) + 2 * e + 1] * inv);
          w.y = pack_h2(o[4 * (4 * hf + 1) + 2 * e] * inv, o[4 * (4 * hf + 1) + 2 * e + 1] * inv);
          w.z = pack_h2(o[4 * (4 * hf + 2) + 2 * e] * inv, o[4 * (4 * hf + 2) + 2 * e + 1] * inv);
          w.w = pack_h2(o[4 * (4 * hf + 3) + 2 * e] * inv, o[4 * (4 * hf + 3) + 2 * e + 1] * inv);
          *reinterpret_cast<uint4*>(dst + (2 * c4 + hf) * 16) = w;
        }
        if (c4 == 0) *reinterpret_cast<float2*>(dst + 128) = make_float2(m_r[e], x);
#endif
      }
      if (tid == 0) AV_STAMP(8);
#if AV_STASYNC
      mbar_wait(bar_full + 128, 0);  // every rank's 128 x 136 bytes for this CTA's rows have landed
#else
      cluster.sync();  // release / acquire: every rank's pushes are visible
#endif
      if (tid == 0) AV_STAMP(9);
      // merge item (row ri, part sub): 8 values; the 8 parts of a row sit in 8 consecutive lanes
      const int nitems = RPC * 8;
      float* slot = p.ws + ((size_t)cbp * NC + ccl) * SLOT;
      for (int it = tid; it < nitems; it += NCONS) {
        const int ri = it >> 3, sub = it & 7, R = ri * CL + crank;
        float m = -1e30f, L = 0.f, a8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) a8[j] = 0.f;
        for (int k = 0; k < CL; ++k) {
          const uint8_t* rec = rcv + (k * RPC + ri) * RCVB;
          const float2 ml = *reinterpret_cast<const float2*>(rec + 128);
          const uint4 w = *reinterpret_cast<const uint4*>(rec + sub * 16);
          const float mn = fmaxf(m, ml.x), x = exp2f(m - mn), y = ml.y * exp2f(ml.x - mn);
          const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ww[q]));
            a8[2 * q] = a8[2 * q] * x + f.x * y;
            a8[2 * q + 1] = a8[2 * q + 1] * x + f.y * y;
          }
          L = L * x + y;
          m = mn;
        }
        if (NC == 1) {
          epilogue_part(p, b, pair, R, sub, L, a8, vscale);
        } else {  // unnormalized (O, m, l) in the same part order for the level-2 merge
          __stcg(reinterpret_cast<float4*>(slot + R * D + 8 * sub), make_float4(a8[0], a8[1], a8[2], a8[3]));
          __stcg(reinterpret_cast<float4*>(slot + R * D + 8 * sub + 4), make_float4(a8[4], a8[5], a8[6], a8[7]));
          if (sub == 0) __stcg(reinterpret_cast<float2*>(slot + 128 * D + 2 * R), make_float2(m, L));
        }
      }
      if (tid == 0) AV_STAMP(10);
      if (NC > 1) {
        __threadfence();
        named_bar(1, NCONS);
        if (tid == 0) {
          int* tk = p.tickets + cbp * CL + crank;
          const int prev = atomicAdd(tk, 1);
          misc[0] = (prev == (AV_MUTANT ? 0 : NC - 1));
          if (prev == NC - 1) *tk = 0;
        }
        named_bar(1, NCONS);
        if (misc[0]) {
          __threadfence();
          const float* s0 = p.ws + (size_t)cbp * NC * SLOT;
          for (int it = tid; it < nitems; it += NCONS) {
            const int R = (it >> 3) * CL + crank, sub = it & 7;
            float m, l, ov[8];
            merge_global(s0, NC, R, sub, m, l, ov);
            epilogue_part(p, b, pair, R, sub, l, ov, vscale);
          }
        }
      }
    }
  }

  if (tid == 0) AV_STAMP(5);
}

// ---------------------------------------------------------------- host side
struct Plan { int mode, CL, NC, G, nst, BP; size_t smem; };

inline int num_sms() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}

inline void init_attrs() {
  static bool done = false;
  if (done) return;
  done = true;
  cudaFuncSetAttribute(verify_kernel<MODE_CLUSTER>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024); cudaFuncSetAttribute(verify_kernel<MODE_CLUSTER>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(verify_kernel<MODE_STREAM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024); cudaFuncSetAttribute(verify_kernel<MODE_STREAM>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(verify_kernel<MODE_CLUSTER>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

// clusters of CL CTAs (nst-stage rings) that can be resident at once
inline int max_clusters(int CL, int nst) {
  static int cache[17][MAXST + 1] = {};
  if (cache[CL][nst]) return cache[CL][nst];
  init_attrs();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CL * 64, 1, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = layout(nst, true).total;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, verify_kernel<MODE_CLUSTER>, &cfg) != cudaSuccess) {
    cudaGetLastError();
    n = 0;
  }
  cache[CL][nst] = n > 0 ? n : -1;
  return n > 0 ? n : 0;
}

#ifndef AV_T_UNIT
#define AV_T_UNIT 1.0  // plan cost model (us): per unit of the busiest CTA,
#define AV_T_CL 2.5    // a cluster (DSMEM) merge,
#define AV_T_L2 4.5    // a level-2 (global ticket) merge
#endif
// Shared-memory cap for the plans (bytes; default: the whole SM). The decode layer sets ~110 KB so that the next
// kernel's CTA (PDL) can co-reside: make_plan then uses fewer ring stages (>= 2).
inline int& smem_cap() { static int c = 227 * 1024; return c; }
// Cluster plan bounds for a crowded GPU (the decode layer): the largest cluster size, and the share of the clusters
// cudaOccupancyMaxActiveClusters reports (on an empty GPU) that a plan may use; defaults: no limit.
inline int& cl_cap() { static int c = 16; return c; }
inline double& cl_share() { static double f = 1.0; return f; }

// Plan override for tuning (mode < 0: none). Set from the host before make_plan.
struct Force { int mode = -1, CL = 1, NC = 1, G = 0, nst = MAXST; };
inline Force& force() { static Force f; return f; }

// Shape-only plan. max_kv = page-table columns * page size.
//   full, >= 4 pairs: stream-K over all units, one CTA per SM.
//   otherwise: clusters of CL CTAs (DSMEM merge) x NC per pair (level-2 ticket merge), co-resident in one wave
//   (<= one CTA per SM), NC <= MAXNC, about >= 1 unit per CTA: the (CL, NC) of least modelled time.
inline Plan make_plan(int batch, int hkv, int window, int max_kv) {
  Plan pl{};
  const int nsm = num_sms();
  pl.BP = batch * (hkv / 2);
  pl.nst = MAXST;
  const Force& f = force();
  if (f.mode >= 0) {
    pl.mode = f.mode; pl.CL = f.CL; pl.NC = f.NC; pl.nst = f.nst;
    pl.G = pl.mode == MODE_STREAM ? (f.G > 0 ? f.G : nsm) : pl.BP * pl.CL * pl.NC;
    pl.smem = layout(pl.nst, pl.mode == MODE_CLUSTER, pl.mode == MODE_STREAM && AV_PVT && AV_PWU).total;
    return pl;
  }
  const int span = window ? std::min(max_kv, window - 1) : max_kv;
  const int units = (span + TN - 1) / TN + 1;
  if (!window && pl.BP >= AV_STREAM_BP) {
    pl.mode = MODE_STREAM;
    pl.CL = 1;
    pl.NC = 1;
  } else {
    // cost model (us, measured on the v5 sweeps): ~1 per unit of the busiest CTA, + the cluster (DSMEM) merge,
    // + the level-2 (global, ticket) merge; only plans whose clusters are all co-resident in one wave
    double best = 1e30;
    int bcl = 0, bnc = 0;
    for (int cl : {16, 8, 4, 2, 1}) {
      if (cl > cl_cap()) continue;
      const int mc = (int)(max_clusters(cl, MAXST - 2) * cl_share());
      const int ncmax = std::min(std::min(mc / pl.BP, nsm / (pl.BP * cl)), std::min(MAXNC, std::max(1, units / cl)));
      for (int nc = 1; nc <= (cl > 1 ? ncmax : 1); ++nc) {  // (CL 1 with a level-2 merge measured 2x slower)
        const double t = AV_T_UNIT * ((units + cl * nc - 1) / (cl * nc)) + (cl > 1 ? AV_T_CL : 0.0) + (nc > 1 ? AV_T_L2 : 0.0);
        if (t < best - 1e-9) { best = t; bcl = cl; bnc = nc; }
      }
    }
    if (bcl == 0) {
      pl.mode = MODE_STREAM;
      pl.CL = 1;
      pl.NC = 1;
    } else {
      pl.mode = MODE_CLUSTER;
      pl.CL = bcl;
      pl.NC = bnc;
    }
  }
  if (pl.mode == MODE_STREAM) pl.G = nsm;
  else pl.G = pl.BP * pl.CL * pl.NC;
  if (pl.mode == MODE_CLUSTER) pl.nst = MAXST - 2;  // the receive buffer takes two stages
  const bool pvt = pl.mode == MODE_STREAM && AV_PVT && AV_PWU;
  while (pl.nst > 2 && layout(pl.nst, pl.mode == MODE_CLUSTER, pvt).total > smem_cap()) --pl.nst;
  pl.smem = layout(pl.nst, pl.mode == MODE_CLUSTER, pvt).total;
  return pl;
}
inline size_t workspace_floats(const Plan& pl) {
  if (pl.mode == MODE_STREAM) return (size_t)(pl.G + pl.BP) * SLOT;
  return pl.NC > 1 ? (size_t)pl.BP * pl.NC * SLOT : 0;
}
inline size_t ticket_count(const Plan& pl) {
  return pl.mode == MODE_STREAM ? (size_t)pl.BP * (AV_DMERGE ? 2 : 1) : (size_t)pl.BP * pl.CL;
}

// p: q_len 8; p.ws / p.tickets sized by workspace_floats / ticket_count of the same plan (tickets zeroed once);
// p.nsplit is ignored. Launched with PDL (programmatic stream serialization).
inline cudaError_t launch(const muse_attn::AttnParams& p, const Plan& pl, cudaStream_t st, int dbg = 0) {
  if (p.q_len != QL || pl.BP > MAXBP || p.batch > MAXBP || pl.nst < 2 || pl.nst > MAXST) return cudaErrorInvalidValue;
  init_attrs();
  VParams vp;
  vp.a = p;
  vp.mode = pl.mode; vp.CL = pl.CL; vp.NC = pl.NC; vp.G = pl.G; vp.nst = pl.nst; vp.BP = pl.BP;
  vp.npairs = p.hkv / 2;
  vp.dbg = dbg;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(pl.G, 1, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = pl.smem;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  int na = 0;
  at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[na].val.programmaticStreamSerializationAllowed = 1;
  ++na;
  if (pl.mode == MODE_CLUSTER) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = pl.CL;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
    cfg.attrs = at;
    cfg.numAttrs = na;
    return cudaLaunchKernelEx(&cfg, verify_kernel<MODE_CLUSTER>, vp);
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  return cudaLaunchKernelEx(&cfg, verify_kernel<MODE_STREAM>, vp);
}

}  // namespace attn_verify

// Gated attention for the q_len = 8 verify block on H200 (sm_90a), round-3 kernel.
//
// Contract (AttnParams of attn_decode_vN.cuh; include that header first): per request b the 8 new tokens' q are
// RMS-normalized (the 5.473 factor folded into the score scale), RoPE'd on sliding layers and rounded once to E4M3;
// the 8 new K / V rows are normalized / RoPE'd / divided by the cache scale, rounded to E4M3 and written at
// cache_loc; attention runs over the paged FP8 cache (window or full) plus the new rows, causal inside the block;
// out = rmsnorm(a) * sigmoid(gate), BF16 [B*8][hq*64].
//
// One CTA per SM, 512 threads: warps 0-7 produce, warps 8-11 / 12-15 consume (one warpgroup per KV head of a pair,
// 64 query rows = 8 tokens x 8 query heads, row = token * 8 + head).
//   work      units = (request-pair bp, 128-key tile) over the keys [lo, s + 8) of each request (lo = max(0,
//             s + 1 - window) on sliding layers, 0 on full layers; the last 8 positions are the block's own rows);
//             every CTA takes an equal contiguous range of the unit list (stream-K), computed on the device from
//             seq_lens. A range covering a whole request finishes it; a partial segment publishes (m, l, O) per row
//             and the last of the request's CTAs to finish merges them in CTA order (deterministic).
//   producer  each warp owns 16 keys of every tile: page indices are copied 4 tiles ahead into a shared ring
//             (4-byte cp.async), then 8 lanes per 128-byte row copy the K and V rows (both heads) with 16-byte
//             cp.async into a 4-stage ring (K rows 128B-swizzled); with 2 tiles in flight per warp it waits for its
//             oldest, transposes its 16 keys of V into V^T (ldmatrix.trans + byte permutes + stmatrix: the key order
//             the P registers have), fences the async proxy and arrives on the stage's full barrier. Keys at or past
//             s (the new rows, padding) are zero-filled; the consumers write the new rows into the stage.
//   consumer  per tile: QK(i) = 2 x wgmma m64n128k32 E4M3 (A = the head's Q from registers, B = the K tile), then
//             PV(i-1) = 4 x wgmma m64n72k32 E4M3 (A = P(i-1) from registers, B = V^T plus a row of ones, whose
//             column accumulates the row sum of the same P); wait for QK(i); softmax in exp2 units with a lazy
//             running max (moves only when a row's max exceeds it by more than 0.8); P from a log2 fixed-point
//             carrier: the f16 of relu((z + K0) 2^-19) is a subnormal whose bit pattern is t ~ 32 (z + K0); the
//             f16 with pattern (t << 5) + offset is ~2^(z + 8) (mantissa linear inside each octave) and the hardware
//             convert rounds it to E4M3, subnormals included (K0 = 18 + 1/64 and an offset of 16 keep every key exact
//             E4M3 rounding would keep). The running max is checked on the packed carriers; the exact maximum is
//             taken on the first tile of a segment and whenever the check fires.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace attn_r3 {

using muse_attn::AttnParams;

constexpr int D = 64;
constexpr int QL = 8;
constexpr int TK = 128;                  // keys per tile
constexpr int ROWB = 128;                // bytes of one token's K (or V) row for a KV-head pair
constexpr int KB = TK * ROWB;            // K tile [128 keys][128 B], 128B swizzle
constexpr int VB = TK * ROWB;            // V landing tile, same layout
constexpr int NVR = 72;                  // V^T rows: 64 dims, a row of ones, 7 zero rows
constexpr int VTB = NVR * TK;            // per head: [row / 8][key / 16][row % 8][16 B], no swizzle (9 KB)
constexpr int LB = KB + VB;              // landing stage: the K tile and the V rows (32 KB)
constexpr int VTS = 2 * VTB;             // V^T stage, both heads (18 KB)
#ifndef R3_NL
#define R3_NL 5
#endif
#ifndef R3_NV
#define R3_NV 3
#endif
#ifndef R3_LAG
#define R3_LAG 3
#endif
constexpr int NL = R3_NL;                // landing stages: held from the gather until the tile's QK is done
constexpr int NV = R3_NV;                // V^T stages: held from the transpose until the tile's PV is done
constexpr int NPW = 8;                   // producer warps
constexpr int NTHR = 32 * NPW + 256;     // 512
constexpr int PREG = 56, CREG = 200;     // setmaxnreg: (128 - 56) x 8 warps covers (200 - 128) x 8
constexpr int LAG = R3_LAG;              // tiles in flight per producer warp before it publishes the oldest
constexpr int IA = LAG + 1, IR = 8;      // page-index lookahead (tiles) and ring slots (IR >= IA + LAG)
constexpr int MAXBP = 256;               // max batch x pairs
#ifndef R3_DV
#define R3_DV 4
#endif
constexpr int DV = R3_DV;                // virtual units ahead of every request-pair but the first: a CTA whose
                                         // range crosses into a new request pays them (its extra segment's
                                         // preparation, partial store and merge) instead of real tiles
constexpr int NCTA = 132;
constexpr int ROWF = D + 4;              // partial row: O[64], m, l, 2 pad (16-byte aligned rows)
constexpr int SLOTF = 128 * ROWF;        // one partial: both heads' 64 rows
// shared memory
constexpr int OFF_VT = NL * LB;                 // V^T stages
constexpr int OFF_IDX = OFF_VT + NV * VTS;      // [IR][TK] int32 page indices
constexpr int OFF_BAR = OFF_IDX + IR * TK * 4;  // full[NL], kfree[NL], vtfree[NV], new rows ready
constexpr int OFF_US = OFF_BAR + ((2 * NL + NV + 1) * 8 + 15) / 16 * 16;  // ustart[MAXBP + 1]
constexpr int OFF_SEQ = OFF_US + (MAXBP + 1) * 4 + 4;  // seq[MAXBP]
constexpr int OFF_NEW = OFF_SEQ + MAXBP * 4;    // new rows [2 segments][2 heads][8 tokens][K 64 B | V 64 B]
constexpr int OFF_IFQ = OFF_NEW + 2 * 2 * QL * 128;  // RoPE inverse frequencies [32]
constexpr int SMEM_USED = OFF_IFQ + (D / 2) * 4;
constexpr int SMEM = SMEM_USED + 1024;          // + alignment slack
#ifndef R3_NOSTAMP
#define R3_NOSTAMP 0    // 1: no phase stamps compiled (their clock reads also act as scheduling barriers)
#endif
#ifndef R3_DELAY
#define R3_DELAY 0      // order probe: ns by which CTA R3_DELAY_CTA delays publishing its partials
#endif
#ifndef R3_DELAY_CTA
#define R3_DELAY_CTA 5
#endif
#ifndef R3_MUT
#define R3_MUT 0  // gate mutants (tests must fail): 1 merge drops a partial, 2 causal edge off by one,
                  // 3 new rows not attended, 4 no cache write, 5 partial slots swapped, 6 merge without waiting,
                  // 7 a carrier shift without the O rescale, 8 a carrier shift without advancing the max
#endif
constexpr float K0 = 18.015625f;                // carrier offset (18 + 1/64)
constexpr uint32_t PAT_OFF = 0x13F013F0u;       // ((15 + 8 - 18) << 10) - 16 in both halves
constexpr float TAU = 0.8f;                     // lazy rescale threshold (exp2 units)
constexpr uint32_t TSH = 578;                   // carrier of a row's max after a shift: > 32 K0 + 1/2 (= 577)
constexpr float LOG2E = 1.4426950408889634f;

// the producer issues tile i once tile i - NL's QK is done; the consumer QKs tile i - NL after it is published at
// producer step i - NL + LAG: NL > LAG (NL >= LAG + 2 keeps the producer from waiting on the consumer's current
// tile); the transpose of tile j waits for PV(j - NV), done in consumer step j - NV + 1: NV >= 2 (3: no stall)
static_assert(NL >= LAG + 2 && NV >= 2 && IR >= IA + LAG && IA >= LAG + 1, "ring sizes");
static_assert(SMEM <= 227 * 1024, "shared memory");

// ---------------------------------------------------------------- small helpers
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
// V^T byte offset of (dim row n, tile key k): core matrices [n / 8][k / 16][n % 8][16 B]; inside a 16-key group the
// keys sit in the order the P registers hold them: physical slot 4 c + i holds key {2c, 2c+1, 8+2c, 9+2c}[i]
__device__ __forceinline__ int vt_off(int n, int k) {
  const int m = k & 15;
  const int slot = 4 * ((m & 7) >> 1) + (m & 1) + ((m >> 3) << 1);
  return ((n >> 3) * 8 + (k >> 4)) * 128 + (n & 7) * 16 + slot;
}
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }" ::"r"(a),
               "r"(par) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src) {  // zero fill, nothing read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint64_t gdesc_sw(uint32_t saddr) {  // K-major, 128B swizzle, SBO 1024
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t gdesc_vt(uint32_t saddr) {  // K-major, no swizzle, LBO 128 (keys), SBO 1024 (rows)
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// sin and cos of a RoPE angle (position x inverse frequency, fp32 as the reference); one out-of-line copy keeps
// the once-per-segment preparation small (sincosf carries a long slow path for large angles)
__device__ __noinline__ float2 sincos_ang(float a) {
  float sn, cs;
  sincosf(a, &sn, &cs);
  return make_float2(sn, cs);
}
__device__ __forceinline__ float rcpa(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// sigmoid(g) = 1 / (1 + e^-g) with the approximate reciprocal (|error| ~1 ulp of fp32, far below the bf16 output)
__device__ __forceinline__ float sigm(float g) { return rcpa(1.0f + __expf(-g)); }
__device__ __forceinline__ uint32_t f2h2_relu(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// relu(a * 1 + b) on two f16 (exact here: carriers and offsets are multiples of 2^-24 below 2^-13)
__device__ __forceinline__ uint32_t hadd2_relu(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("{\n.reg .b32 one;\nmov.b32 one, 0x3C003C00;\nfma.rn.relu.f16x2 %0, %1, one, %2;\n}" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_h(uint32_t a, uint32_t b) {  // two f16x2 -> 4 E4M3 bytes (a low)
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_f(float v0, float v1, float v2, float v3) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

#define R3_D64                                                                                                  \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "    \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, " \
  "%45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}"
#define R3_A64(d)                                                                                                 \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),      \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),       \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),      \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),      \
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),      \
      "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),      \
      "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),      \
      "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
#define R3_D36                                                                                                  \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "    \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}"
#define R3_A36(d)                                                                                                 \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),      \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),       \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),      \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),      \
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35])

// S[64 x 128] = Q x K^T over the head's 64 dims (two k-steps of 32); the first step overwrites
__device__ __forceinline__ void wg_qk(float (&s)[64], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %72, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " R3_D64 ", {%64, %65, %66, %67}, %72, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " R3_D64 ", {%68, %69, %70, %71}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : R3_A64(s)
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
// S[64 x 128] = Q x K^T with f16 accumulators (R3_F16S): 32 regs, f16x2 of row g / g + 8, cols 8 jj + 2 tq, + 1
#define R3_D32H \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define R3_A32H(d) \
  "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), \
      "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), \
      "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), \
      "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
__device__ __forceinline__ void wg_qk16(uint32_t (&s)[32], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %40, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 " R3_D32H ", {%32, %33, %34, %35}, %40, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 " R3_D32H ", {%36, %37, %38, %39}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : R3_A32H(s)
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
__device__ __forceinline__ uint32_t hfma2_relu_u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t h2splat(float x) {
  __half2 h = __float2half2_rn(x);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float hmax_halves(uint32_t a) {
  const __half2 h = *reinterpret_cast<const __half2*>(&a);
  return fmaxf(__low2float(h), __high2float(h));
}
// O[64 x 72] += P x [V^T ; ones] over 128 keys (four k-steps of 32)
__device__ __forceinline__ void wg_pv(float (&o)[36], const uint32_t (&p)[16], uint64_t d0) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 e1, e2, e3;\nsetp.ne.b32 p, 1, 0;\n"
               "add.s64 e1, %52, 16;\nadd.s64 e2, %52, 32;\nadd.s64 e3, %52, 48;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " R3_D36 ", {%36, %37, %38, %39}, %52, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " R3_D36 ", {%40, %41, %42, %43}, e1, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " R3_D36 ", {%44, %45, %46, %47}, e2, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " R3_D36 ", {%48, %49, %50, %51}, e3, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : R3_A36(o)
               : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]), "r"(p[8]),
                 "r"(p[9]), "r"(p[10]), "r"(p[11]), "r"(p[12]), "r"(p[13]), "r"(p[14]), "r"(p[15]), "l"(d0)
               : "memory");
}

// ---------------------------------------------------------------- work list
struct Work {
  int npairs, BP, U;
  int u0, u1;
};
__device__ __forceinline__ int find_bp(const int* us, int BP, int u) {  // largest bp with us[bp] <= u
  int lo = 0, hi = BP - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (us[mid] <= u) lo = mid; else hi = mid - 1;
  }
  return lo;
}
__device__ __forceinline__ int lds(uint32_t a) {
  int v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* a) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
// a walk over consecutive units: unit = us[bp] + t; nt units in bp; request b, pair pp, its length s, first key lo
struct Cursor {
  int bp, t, nt, b, pp, s, lo;
};
__device__ __forceinline__ int owner_of(int u, int U) { return (int)(((long long)(u + 1) * NCTA - 1) / U); }
__device__ __forceinline__ int cta_u0(int c, int U) { return (int)(((long long)c * U) / NCTA); }
__device__ __forceinline__ bool cta_has_units(int c, int U) { return cta_u0(c, U) < cta_u0(c + 1, U); }
__device__ __forceinline__ int lo_of(int s, int window) { return window ? max(0, s + 1 - window) : 0; }

// optional per-CTA phase stamps (p.probe != nullptr): [cta][PSTR] = globaltimer x 16, clock64 x 16, then (R3_PROF
// builds only) cycle counters of producer warps 0 / 7 and consumer warps 8 / 12
constexpr int PSTR = 64;
#if R3_NOSTAMP
#define R3_STAMP(k, who) \
  do {                   \
  } while (0)
#else
#define R3_STAMP(k, who)                                                                                  \
  do {                                                                                                    \
    if (p.probe != nullptr && tid == (who)) {                                                             \
      p.probe[(size_t)blockIdx.x * PSTR + (k)] = muse_attn::gtimer();                                     \
      p.probe[(size_t)blockIdx.x * PSTR + 16 + (k)] = clock64();                                          \
    }                                                                                                     \
  } while (0)
#endif
#ifdef R3_PROF
__device__ __forceinline__ uint32_t clk32() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(r)::"memory");
  return r;
}
#define PROF(...) __VA_ARGS__
#else
#define PROF(...)
#endif

// ---------------------------------------------------------------- the kernel
// SL: sliding layers (RoPE on the new rows' q / k, the window's left edge masked); full layers compile without both
template <bool SL>
__global__ void __launch_bounds__(NTHR, 1) verify_r3_kernel(const __grid_constant__ AttnParams p) {
  extern __shared__ __align__(1024) uint8_t smraw[];
  // 1024-byte aligned base, derived from the shared array (so every access through it stays a shared access)
  uint8_t* sm = smraw + ((1024u - (su32(smraw) & 1023u)) & 1023u);
  const uint32_t sb = su32(sm);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  int* us = (int*)(sm + OFF_US);
  int* seq = (int*)(sm + OFF_SEQ);
  const uint32_t bar = sb + OFF_BAR;  // full[l] at bar + 8 l, kfree[l] at bar + 8 (NL + l), vtfree[v] at bar + 8 (2 NL + v)
  const int npairs = p.hkv >> 1, B = p.batch, BP = B * npairs;
  const int window = SL ? p.window : 0;
  R3_STAMP(0, 0);
  if (p.pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // work plan. Group mode (NG = p.nsplit > 0): CTA c works on request-pair c / NG, the (c % NG)-th contiguous
  // NG-th of its tiles (one segment per CTA). Stream mode (NG = 0): unit counts per request-pair and their prefix
  // sums (one warp); every CTA takes an equal contiguous range of all units.
  const int NG = p.nsplit;
  if (NG > 0) {
    if (tid == 0) {
      const int b = ((int)blockIdx.x / NG) / npairs;
      seq[b] = __ldg(p.seq_lens + b);
    }
  } else if (warp == 0) {
    int carry = 0;
    for (int base = 0; base < BP; base += 32) {
      const int bp = base + lane;
      int n = 0;
      if (bp < BP) {
        const int b = bp / npairs;
        const int s = __ldg(p.seq_lens + b);
        if (bp % npairs == 0) seq[b] = s;
        n = (s + QL - lo_of(s, window) + TK - 1) / TK + (bp > 0 ? DV : 0);
      }
      int x = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (bp < BP) us[bp] = carry + x - n;
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) us[BP] = carry;
  }
  if (tid >= 32 && tid < 32 + D / 2) ((float*)(sm + OFF_IFQ))[tid - 32] = p.inv_freq[tid - 32];
  if (tid == 0) {
    for (int l = 0; l < NL; ++l) { mbar_init(bar + 8 * l, NPW); mbar_init(bar + 8 * (NL + l), 8); }
    for (int v = 0; v < NV; ++v) mbar_init(bar + 8 * (2 * NL + v), 8);
    mbar_init(bar + 8 * (2 * NL + NV), 8);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // the ones row (64) and zero rows (65-71) of every stage's V^T, both heads
  for (int i = tid; i < NV * 2 * 64; i += NTHR) {
    const int st = i / 128, h = (i / 64) & 1, r = i & 63;  // r: 64 x 16-byte pieces = rows 64..71 x 8 key groups
    const int row = 64 + (r >> 3), kg = r & 7;
    const uint32_t v = row == 64 ? 0x38383838u : 0u;
    *(uint4*)(sm + OFF_VT + st * VTS + h * VTB + ((row >> 3) * 8 + kg) * 128 + (row & 7) * 16) = make_uint4(v, v, v, v);
  }
  __syncthreads();
  const int U = NG ? 0 : us[BP];
  R3_STAMP(1, 256);
  const int rowstride = p.hkv * D;  // bytes per cache row (all KV heads of a token)
  const uint32_t us_s = sb + OFF_US, seq_s = sb + OFF_SEQ;
  // tiles of request-pair bp (its length s): the keys [lo, s + 8) in 128-key tiles
  auto ntiles = [&](int s) { return (s + QL - lo_of(s, window) + TK - 1) / TK; };
  // the CTA's real units (tiles), walked from the last: request-pairs bpL (tile tL of its ntL first) down, nseg of them
  int nu = 0, nseg = 0, bpL = -1, tL = 0, ntL = 0;
  if (NG > 0) {
    const int bp = (int)blockIdx.x / NG, rk = (int)blockIdx.x - bp * NG;
    const int nt = ntiles(seq[bp / npairs]), t0 = rk * nt / NG, t1 = (rk + 1) * nt / NG;
    if (t1 <= t0) return;  // (more CTAs than tiles: this one holds none)
    nu = t1 - t0; nseg = 1; bpL = bp; tL = t1 - 1; ntL = nt;
  } else {
    const int u0 = (int)(((long long)blockIdx.x * U) / NCTA), u1 = (int)(((long long)(blockIdx.x + 1) * U) / NCTA);
    if (u0 >= u1) return;
    const int bp0 = find_bp(us, BP, u0);
    for (int bp = find_bp(us, BP, u1 - 1); bp >= bp0; --bp) {
      const int r0 = max(u0, lds(us_s + 4 * bp) + (bp > 0 ? DV : 0)), r1 = min(u1, lds(us_s + 4 * bp + 4));
      if (r1 > r0) {
        if (bpL < 0) { bpL = bp; tL = r1 - 1 - lds(us_s + 4 * bp) - (bp > 0 ? DV : 0); }
        nu += r1 - r0;
        ++nseg;
      }
    }
    if (nu == 0) return;
    ntL = lds(us_s + 4 * bpL + 4) - lds(us_s + 4 * bpL) - (bpL > 0 ? DV : 0);
  }
  auto cur_set = [&](Cursor& c, int bp, int t) {
    c.bp = bp; c.t = t;
    c.b = bp / npairs; c.pp = bp - c.b * npairs;
    c.s = lds(seq_s + 4 * c.b); c.lo = lo_of(c.s, window);
    c.nt = NG ? ntiles(c.s) : lds(us_s + 4 * (bp + 1)) - lds(us_s + 4 * bp) - (bp > 0 ? DV : 0);  // real tiles
  };
  // every CTA walks its units from the last to the first (a request's newest keys first: the running max is
  // usually found on the first tile, so the rescale check rarely fires)
  auto cur_prev = [&](Cursor& c) {
    if (--c.t < 0 && c.bp > 0) {
      cur_set(c, c.bp - 1, 0);
      c.t = c.nt - 1;
    }
  };
  // (with more than 2 segments the consumers write the new rows into the cache themselves)

  if (wg < 2) {
    // ============================================================ producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
    const int pw = warp;                 // 0..7: keys 16 pw .. 16 pw + 15 of every tile
    const int rsub = lane >> 3, ch = lane & 7;
    const uint32_t ring = sb + OFF_IDX;
    const bool p1 = p.page_size == 1;
    // this lane's rows of every tile: keys 16 pw + 4 k + rsub (k = 0..3), 16-byte chunk ch; their landing offsets
    uint32_t dst[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) dst[k] = swz(16 * pw + 4 * k + rsub, ch);
    Cursor gc, ic;  // the unit being gathered (u0 + i) and the one whose page indices are copied (IA ahead)
    cur_set(gc, bpL, tL);
    ic = gc;
    // page indices of unit u1 - 1 - i (this warp's 16 keys) into ring slot i % IR, units in order (ic moves); key
    // 16 pw + 4 k + r is stored at 16 pw + 4 r + k, so that a lane reads its 4 indices with one 16-byte load
    auto idx_copy = [&](int i) {
      if (i >= nu) return;
      if (p1 && lane < 16) {
        const int pos = ic.lo + TK * ic.t + 16 * pw + lane;
        if (pos < ic.s)
          cp4(ring + ((i % IR) * TK + 16 * pw + 4 * (lane & 3) + (lane >> 2)) * 4,
              p.page_table + (size_t)ic.b * p.pt_stride + pos);
      }
      cur_prev(ic);
    };
    for (int i = 0; i < IA; ++i) idx_copy(i);
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    R3_STAMP(8, 0);
    PROF(uint32_t pc_e = 0, pc_w = 0, pc_g = 0, pc_x = 0, pc_t = 0; const uint32_t pc_0 = clk32();)
    for (int i = 0; i < nu + LAG; ++i) {
      if (i < nu) {
        const int sl = i % NL;
        PROF(const uint32_t ca = clk32();)
        if (i >= NL) mbar_wait(bar + 8 * (NL + sl), ((i / NL) - 1) & 1);  // tile i - NL's K is consumed
        PROF(const uint32_t cb = clk32(); pc_e += cb - ca;)
        idx_copy(i + IA);
        PROF(pc_x += clk32() - cb;)
        const int s = gc.s, p0 = gc.lo + TK * gc.t;
        const uint32_t ks = sb + sl * LB, vs = ks + KB;
        const uint8_t* kb = p.k_cache + ch * 16 + ROWB * gc.pp;  // this lane's chunk of the pair's K / V rows
        const uint8_t* vb = p.v_cache + ch * 16 + ROWB * gc.pp;
        const int pb = p0 + 16 * pw + rsub;                       // position of key k: pb + 4 k
        if (p1 && p0 + TK <= s) {
          // every key of the tile is cached (the common case): 4 indices, 8 copies, no branches
          uint32_t r[4];
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                       : "r"(ring + ((i % IR) * TK + 16 * pw + 4 * rsub) * 4));
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            cp16(ks + dst[k], kb + (size_t)r[k] * (uint32_t)rowstride);
            cp16(vs + dst[k], vb + (size_t)r[k] * (uint32_t)rowstride);
          }
        } else {
          const int32_t* pt = p.page_table + (size_t)gc.b * p.pt_stride;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int pos = pb + 4 * k;
            if (pos < s) {
              int row;
              if (p1) row = lds(ring + ((i % IR) * TK + 16 * pw + 4 * rsub + k) * 4);
              else row = __ldg(pt + pos / p.page_size) * p.page_size + pos % p.page_size;
              cp16(ks + dst[k], kb + (size_t)row * (uint32_t)rowstride);
              cp16(vs + dst[k], vb + (size_t)row * (uint32_t)rowstride);
            } else {  // the block's own rows and padding: zero-filled, nothing read
              cp16z(ks + dst[k], kb);
              cp16z(vs + dst[k], vb);
            }
          }
        }
        PROF(pc_g += clk32() - cb;)
        cur_prev(gc);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      __syncwarp();
      // with a programmatic launch: one tile (32 KB per CTA, cached rows only) lands before the previous kernel ends
      if (i == 0 && p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
      if (i == 0) R3_STAMP(9, 0);
      if (i >= LAG) {
        const int j = i - LAG, sl = j % NL, sv = j % NV;
        PROF(const uint32_t ca = clk32();)
        asm volatile("cp.async.wait_group %0;" ::"n"(LAG) : "memory");
        __syncwarp();
        if (j == 0) R3_STAMP(10, 0);
        if (j >= NV) mbar_wait(bar + 8 * (2 * NL + sv), ((j / NV) - 1) & 1);  // PV(j - NV) is done
        PROF(pc_w += clk32() - ca;)
        // V (both heads) of this warp's 16 keys -> V^T. ldmatrix.trans rows: lane L -> matrix L / 8 (keys + 8 for
        // bit 0, dims + 16 for bit 1), row L % 8; after the byte permutes lane c holds, for dims d, d + 1, the keys
        // {2c, 2c+1, 8+2c, 9+2c} of the 16; stmatrix rows: lane L -> dims db + 2 (L % 8) + {0, 1, 16, 17}[L / 8]
        const uint32_t vsrc = sb + sl * LB + KB, vt = sb + OFF_VT + sv * VTS;
        uint32_t r[4][4];
#pragma unroll
        for (int x = 0; x < 4; ++x) {  // x = 2 h + (db / 32)
          const int key = 16 * pw + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int chunk = 4 * (x >> 1) + 2 * (x & 1) + (lane >> 4);
          ldsm_x4_t(vsrc + swz(key, chunk), r[x][0], r[x][1], r[x][2], r[x][3]);
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          const int mi = lane >> 3, n = 32 * (x & 1) + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
          stsm_x4(vt + (x >> 1) * VTB + ((n >> 3) * 8 + pw) * 128 + (n & 7) * 16, __byte_perm(r[x][0], r[x][1], 0x6420),
                  __byte_perm(r[x][0], r[x][1], 0x7531), __byte_perm(r[x][2], r[x][3], 0x6420),
                  __byte_perm(r[x][2], r[x][3], 0x7531));
        }
        fence_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + 8 * sl);
        if (j == 0) R3_STAMP(11, 0);
        PROF(pc_t += clk32() - ca;)
      }
    }
    R3_STAMP(7, 0);
    if (nseg <= 2 && R3_MUT != 4) {
      // the block's new rows (written into the shared scratch by the consumers) -> the cache, for the segments
      // holding their request's last unit: thread -> head t / 128, token (t / 16) % 8, K or V, 8 bytes
      mbar_wait(bar + 8 * (2 * NL + NV), 0);
      const int hh = tid >> 7, tok = (tid >> 4) & 7, part = (tid >> 3) & 1, c8 = tid & 7;
      for (int k = 0; k < nseg; ++k) {
        const int bpk = bpL - k;
        const bool last = k == 1 || tL == ntL - 1;
        if (!last) continue;
        const int b = bpk / npairs, kv = 2 * (bpk - b * npairs) + hh;
        uint2 v;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y)
                     : "r"(sb + OFF_NEW + k * 2048 + hh * 1024 + tok * 128 + part * 64 + c8 * 8));
        const int64_t crow = __ldg(p.cache_loc + b * QL + tok);
        *(uint2*)((part ? p.v_cache : p.k_cache) + (size_t)crow * rowstride + kv * D + c8 * 8) = v;
      }
    }
    PROF(if (p.probe != nullptr && lane == 0 && (pw == 0 || pw == 7)) {
      unsigned long long* pr = p.probe + (size_t)blockIdx.x * PSTR + 32 + (pw ? 6 : 0);
      pr[0] = pc_e; pr[1] = pc_w; pr[2] = pc_g; pr[3] = clk32() - pc_0; pr[4] = pc_x; pr[5] = pc_t;
    })
    return;
  }

  // ============================================================ consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREG));
  const int h = wg - 2;                  // KV head of the pair
  const int cw = warp & 3, g = lane >> 2, tq = lane & 3;
  const int j0 = 2 * cw, j1 = j0 + 1;    // the two tokens of this thread's rows (16 cw + g, + 8); query head g
  const float c = __ldg(p.k_scale) * p.sm_scale * p.qk_scale * LOG2E;  // exp2 units per raw score unit
  const float vsc = __ldg(p.v_scale), ik = 1.0f / __ldg(p.k_scale);
  const float s19 = c * 0x1p-19f;
  // this head's new rows of segment k: [token][K 64 | V 64] at nrow0 + (k & 1) * 2 KB
  uint8_t* const nrow0 = sm + OFF_NEW + h * QL * 128;
  float* ws = p.ws;
  int* tickets = p.tickets;

  uint32_t q[8], q2[8];  // Q fragments of the current and the next segment
#if R3_F16S
  uint32_t S[32];   // f16x2 accumulators
  float O[36];
#else
  float S[64], O[36];
#endif
  uint32_t P[16];
  float m0 = -INFINITY, m1 = -INFINITY;            // running row maxima, exp2 units (score x c)
  int pub0 = -1, pub1 = -1;                     // partial segments published at the end (slot 0 / 1)

  // ---- per-segment preparation: Q of (b, kv) into qo and, when one of the segment's tiles holds the block's new
  // rows, those rows (K / V of head kv, E4M3) into the shared scratch nr (and into the cache by one CTA)
  const float* ifq = (const float*)(sm + OFF_IFQ);  // RoPE inverse frequencies
  // the global loads of a segment's preparation (issued for both up-front segments before any math: the gather
  // keeps the load path busy, so every serial round trip costs ~1-2 us)
  struct PrepIn {
    uint2 w[2][4];  // Q: thread rows 16 cw + g (token j0) and + 8 (token j1), query head 8 kv + g, dims 16 qd + 4 tq
    uint2 kw, vw;   // new rows: token tl = (tid % 128) / 16, dims 4 ql .. + 3 (ql = tid % 16)
  };
  const int tw = tid & 127, tl = tw >> 4, ql = tw & 15;
  auto prep_load = [&](const Cursor& cu, bool need_new, PrepIn& in) {
    const int b = cu.b, kv = 2 * cu.pp + h;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const __nv_bfloat16* src = p.qkv + (size_t)(b * QL + (rr ? j1 : j0)) * p.qkv_stride + (8 * kv + g) * D;
#pragma unroll
      for (int qd = 0; qd < 4; ++qd) in.w[rr][qd] = *(const uint2*)(src + 16 * qd + 4 * tq);
    }
    in.kw = make_uint2(0u, 0u);
    in.vw = make_uint2(0u, 0u);
    if (need_new) {
      const __nv_bfloat16* row = p.qkv + (size_t)(b * QL + tl) * p.qkv_stride;
      in.kw = *(const uint2*)(row + (p.hq + kv) * D + 4 * ql);
      in.vw = *(const uint2*)(row + (p.hq + p.hkv + kv) * D + 4 * ql);
    }
  };
  auto prep = [&](const Cursor& cu, bool need_new, bool write_cache, const PrepIn& in, uint32_t (&qo)[8], uint8_t* nr) {
    const int b = cu.b, kv = 2 * cu.pp + h, s = cu.s;
    const bool rope = SL && p.rope_theta != 0.0f;
    const uint2(&w)[2][4] = in.w;
    const uint2 kw = in.kw, vw = in.vw;
    // RoPE angles of this thread's 16 (token, frequency) pairs, 2 computed per lane and shared by the 8 lanes with
    // the same tq: pair 8 rr + 2 qd + e (dims 16 qd + 4 tq + 2 e, frequency 8 qd + 2 tq + e) is computed by lane
    // (4 rr + qd) * 4 + tq
    float cA = 1.f, sA = 0.f, cB = 1.f, sB = 0.f;
    if (rope) {
      const int pos = s + ((g >> 2) ? j1 : j0), f = 8 * (g & 3) + 2 * tq;
      const float2 ra = sincos_ang((float)pos * ifq[f]), rb = sincos_ang((float)pos * ifq[f + 1]);
      sA = ra.x; cA = ra.y; sB = rb.x; cB = rb.y;
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      float x[16];
#pragma unroll
      for (int qd = 0; qd < 4; ++qd) {  // dims 16 qd + 4 tq .. + 3
        const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&w[rr][qd].x);
        const float2 bb = __bfloat1622float2(*(const __nv_bfloat162*)&w[rr][qd].y);
        x[4 * qd] = a.x; x[4 * qd + 1] = a.y; x[4 * qd + 2] = bb.x; x[4 * qd + 3] = bb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.0f / D) + 1e-5f);
#pragma unroll
      for (int k = 0; k < 16; ++k) x[k] *= rn;
      if (rope) {
#pragma unroll
        for (int qd = 0; qd < 4; ++qd)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int src = (4 * rr + qd) * 4 + tq;
            const float cs = __shfl_sync(0xffffffffu, e ? cB : cA, src);
            const float sn = __shfl_sync(0xffffffffu, e ? sB : sA, src);
            const float a = x[4 * qd + 2 * e], bb = x[4 * qd + 2 * e + 1];
            x[4 * qd + 2 * e] = a * cs - bb * sn;
            x[4 * qd + 2 * e + 1] = a * sn + bb * cs;
          }
      }
      // k-step 0: dims 0-31 = qd 0 (k 4tq..), qd 1 (k 16 + 4tq..); k-step 1: qd 2, qd 3
      qo[0 + rr] = e4m3x4_f(x[0], x[1], x[2], x[3]);
      qo[2 + rr] = e4m3x4_f(x[4], x[5], x[6], x[7]);
      qo[4 + rr] = e4m3x4_f(x[8], x[9], x[10], x[11]);
      qo[6 + rr] = e4m3x4_f(x[12], x[13], x[14], x[15]);
    }
    if (need_new) {
      // the 8 new rows of head kv: thread -> token tl (16 threads per token), dims 4 ql .. + 3
      float k4[4], v4[4];
      {
        const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&kw.x), bb = __bfloat1622float2(*(const __nv_bfloat162*)&kw.y);
        k4[0] = a.x; k4[1] = a.y; k4[2] = bb.x; k4[3] = bb.y;
        const float2 va = __bfloat1622float2(*(const __nv_bfloat162*)&vw.x), vb = __bfloat1622float2(*(const __nv_bfloat162*)&vw.y);
        v4[0] = va.x; v4[1] = va.y; v4[2] = vb.x; v4[3] = vb.y;
      }
      float ss = k4[0] * k4[0] + k4[1] * k4[1] + k4[2] * k4[2] + k4[3] * k4[3];
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss * (1.0f / D) + 1e-5f);
#pragma unroll
      for (int k = 0; k < 4; ++k) k4[k] *= rn;
      if (rope) {
        const int pos = s + tl;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float2 r = sincos_ang((float)pos * ifq[2 * ql + e]);
          const float sn = r.x, cs = r.y;
          const float a = k4[2 * e], bb = k4[2 * e + 1];
          k4[2 * e] = a * cs - bb * sn;
          k4[2 * e + 1] = a * sn + bb * cs;
        }
      }
      const float iv = 1.0f / vsc;
      const uint32_t kq = e4m3x4_f(k4[0] * ik, k4[1] * ik, k4[2] * ik, k4[3] * ik);
      const uint32_t vq = e4m3x4_f(v4[0] * iv, v4[1] * iv, v4[2] * iv, v4[3] * iv);
      if (write_cache && R3_MUT != 4) {  // once per request-pair: the CTA owning its last unit
        const int64_t crow = __ldg(p.cache_loc + b * QL + tl);
        *(uint32_t*)(p.k_cache + (size_t)crow * rowstride + kv * D + 4 * ql) = kq;
        *(uint32_t*)(p.v_cache + (size_t)crow * rowstride + kv * D + 4 * ql) = vq;
      }
      *(uint32_t*)(nr + tl * 128 + 4 * ql) = kq;
      *(uint32_t*)(nr + tl * 128 + 64 + 4 * ql) = vq;
    }
  };

  // ---- epilogue of rows (16 cw + g, + 8) from O (dims 8 jj + 2 tq + e) and the row sums
  auto epilogue = [&](const Cursor& cu, const float (&o)[36], float l0, float l1) {
    const int b = cu.b, kv = 2 * cu.pp + h;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const float il = vsc * rcpa(rr ? l1 : l0);
      float x[16], ss = 0.f;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
#pragma unroll
        for (int e = 0; e < 2; ++e) { x[2 * jj + e] = o[4 * jj + 2 * rr + e] * il; ss += x[2 * jj + e] * x[2 * jj + e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.0f / D) + 1e-5f);
      const int tok = b * QL + (rr ? j1 : j0), qh = 8 * kv + g;
      const __nv_bfloat16* gp = p.qkv + (size_t)tok * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D;
      __nv_bfloat16* op = p.out + (size_t)tok * (p.hq * D) + qh * D;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int d = 8 * jj + 2 * tq;
        const float2 gt = __bfloat1622float2(*(const __nv_bfloat162*)(gp + d));
        const float y0 = x[2 * jj] * rn * sigm(gt.x);
        const float y1 = x[2 * jj + 1] * rn * sigm(gt.y);
        *(__nv_bfloat162*)(op + d) = __floats2bfloat162_rn(y0, y1);
      }
    }
  };
  // row sums sit in column 64: o[32] (row 16 cw + g) / o[34] (+ 8) of lane tq == 0
  auto rowsums = [&](float& l0, float& l1) {
    l0 = __shfl_sync(0xffffffffu, O[32], lane & ~3);
    l1 = __shfl_sync(0xffffffffu, O[34], lane & ~3);
  };

  PROF(uint32_t cc_f = 0, cc_s = 0, cc_v = 0, cc_n = 0, cc_q = 0, cc_p = 0, cc_e = 0, cc_g = 0; const uint32_t cc_0 = clk32();)
  const uint64_t dq0 = gdesc_sw(sb) + 4 * h;    // K tile of landing stage 0, head h's 64 bytes
  const uint64_t dv0 = gdesc_vt(sb + OFF_VT + h * VTB);
  constexpr uint64_t SDL = LB >> 4, SDV = VTS >> 4;
  constexpr uint32_t LIM = (uint32_t)(32.0f * (K0 + TAU));  // carrier pattern of z = TAU

  // the block's new rows into the stages (landing sl, V^T sv) when the tile (first key p0) holds them: K (this
  // head's 64 bytes) and V^T
  auto new_rows = [&](const uint8_t* nrow, int sl, int sv, int p0, int s) {
    if (p0 + TK > s) {
      const int tw = tid & 127, tl = tw >> 4, ql = tw & 15, key = s + tl - p0;
      if (key >= 0 && key < TK && R3_MUT != 3) {
        const uint32_t kq = *(const uint32_t*)(nrow + tl * 128 + 4 * ql);
        const uint32_t vq = *(const uint32_t*)(nrow + tl * 128 + 64 + 4 * ql);
        *(uint32_t*)(sm + sl * LB + swz(key, 4 * h + (ql >> 2)) + 4 * (ql & 3)) = kq;
        uint8_t* vt = sm + OFF_VT + sv * VTS + h * VTB;
#pragma unroll
        for (int e = 0; e < 4; ++e) vt[vt_off(4 * ql + e, key)] = (uint8_t)(vq >> (8 * e));
      }
      fence_async();
      nbar(1 + h, 128);
    }
  };
  // masks: the window's left edge (key < s + j - window + 1) and the block's causal edge (key > s + j). Element
  // (jj, e) holds tile key 8 jj + 2 tq + (e & 1); it is kept iff lo_j <= 8 jj + (e & 1) <= hi_j, one unsigned
  // compare against the row's range [lo_j, hi_j] (key bounds shifted by -p0 - 2 tq)
  auto mask = [&](int p0, int s) {
    const bool mleft = SL && window && p0 < s + QL - window;
    const bool mright = p0 + TK > s;
    if (mleft || mright) {
      const int base = p0 + 2 * tq;
      const int lo0 = mleft ? s + j0 - window + 1 - base : -(1 << 20);
      const int lo1 = mleft ? s + j1 - window + 1 - base : -(1 << 20);
      const int hi0 = mright ? s + j0 + (R3_MUT == 2) - base : (1 << 20);
      const int hi1 = mright ? s + j1 + (R3_MUT == 2) - base : (1 << 20);
      const uint32_t w0 = (uint32_t)(hi0 - lo0), w1 = (uint32_t)(hi1 - lo1);  // >= 0: window - 1 or ~2^20
#if R3_F16S
#pragma unroll
      for (int jj = 0; jj < 16; ++jj)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {   // pair (row g / g + 8): lo key 8 jj, hi key 8 jj + 1 (from 2 tq)
          const int lo_ = rr ? lo1 : lo0;
          const uint32_t w_ = rr ? w1 : w0;
          const bool kl = (uint32_t)(8 * jj - lo_) <= w_, kh = (uint32_t)(8 * jj + 1 - lo_) <= w_;
          const uint32_t keep = (kl ? 0x0000FFFFu : 0u) | (kh ? 0xFFFF0000u : 0u);
          S[2 * jj + rr] = (S[2 * jj + rr] & keep) | (0xFC00FC00u & ~keep);
        }
#else
#pragma unroll
      for (int jj = 0; jj < 16; ++jj)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int k = 8 * jj + (e & 1);
          const bool keep = (e & 2) ? (uint32_t)(k - lo1) <= w1 : (uint32_t)(k - lo0) <= w0;
          if (!keep) S[4 * jj + e] = -INFINITY;
        }
#endif
    }
  };
  // exact row max of the tile; moves m and gives the rescale factors
  auto exact_max = [&](float& a0, float& a1) {
#if R3_F16S
    uint32_t y0 = S[0], y1 = S[1];
#pragma unroll
    for (int jj = 1; jj < 16; ++jj) { y0 = hmax2(y0, S[2 * jj]); y1 = hmax2(y1, S[2 * jj + 1]); }
    float x0 = hmax_halves(y0), x1 = hmax_halves(y1);
#else
    float x0 = fmaxf(S[0], S[1]), x1 = fmaxf(S[2], S[3]);
#pragma unroll
    for (int jj = 1; jj < 16; ++jj) { x0 = fmaxf(x0, fmaxf(S[4 * jj], S[4 * jj + 1])); x1 = fmaxf(x1, fmaxf(S[4 * jj + 2], S[4 * jj + 3])); }
#endif
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
    const float n0 = fmaxf(m0, x0 * c), n1 = fmaxf(m1, x1 * c);  // c > 0: the max commutes with the scale
    a0 = (m0 == -INFINITY) ? 1.f : ex2(m0 - n0);
    a1 = (m1 == -INFINITY) ? 1.f : ex2(m1 - n1);
    m0 = n0; m1 = n1;
  };
  // carriers of the tile against the running max (lo half: even key, hi half: odd key)
  auto carriers = [&](uint32_t (&W)[32]) {
#if R3_F16S
    // z = relu(c S + K0 - m) in f16, then x 2^-19 (the f16 subnormal 0x0020): pattern ~ 32 (z + K0 - m); the f16
    // rounding of K0 - m shifts a whole row alike (cancels in the softmax)
    const uint32_t c2 = h2splat(c), z0 = h2splat(K0 - m0), z1 = h2splat(K0 - m1);
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
      W[2 * jj] = hmul2_u(hfma2_relu_u(S[2 * jj], c2, z0), 0x00200020u);
      W[2 * jj + 1] = hmul2_u(hfma2_relu_u(S[2 * jj + 1], c2, z1), 0x00200020u);
    }
#else
    const float cs0 = (K0 - m0) * 0x1p-19f, cs1 = (K0 - m1) * 0x1p-19f;
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
      W[2 * jj] = f2h2_relu(fmaf(S[4 * jj + 1], s19, cs0), fmaf(S[4 * jj], s19, cs0));
      W[2 * jj + 1] = f2h2_relu(fmaf(S[4 * jj + 3], s19, cs1), fmaf(S[4 * jj + 2], s19, cs1));
    }
#endif
  };
  // carriers -> f16 ~ 2^(z + 8) -> E4M3 P in the A-fragment order of the PV MMA
  auto pack = [&](uint32_t (&W)[32]) {
#pragma unroll
    for (int k = 0; k < 32; ++k) W[k] = W[k] * 32u + PAT_OFF;  // t < 1024: no carry between the halves
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      P[4 * kk + 0] = e4m3x4_h(W[8 * kk + 0], W[8 * kk + 2]);
      P[4 * kk + 1] = e4m3x4_h(W[8 * kk + 1], W[8 * kk + 3]);
      P[4 * kk + 2] = e4m3x4_h(W[8 * kk + 4], W[8 * kk + 6]);
      P[4 * kk + 3] = e4m3x4_h(W[8 * kk + 5], W[8 * kk + 7]);
    }
  };

  // the first two segments are prepared up front (Q into q / q2, new rows into buffers 0 / 1), the rest on demand
  if (p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv is the previous kernel's output
  R3_STAMP(12, 256);
  Cursor cu;
  cur_set(cu, bpL, tL);
  PROF(const uint32_t cp0 = clk32();)
  {
    // segment 0: tiles tL down; new rows if its highest tile holds some of them. The cache rows are written by
    // the producer warps at their end (by the consumers when the CTA has more than 2 segments).
    const int n0 = min(cu.t + 1, nu);
    const bool nn0 = cu.lo + TK * cu.t + TK > cu.s;
    Cursor c1 = cu;
    PrepIn in0, in1;
    prep_load(cu, nn0, in0);
    if (n0 < nu) {  // segment 1: the previous request-pair from its last tile (which holds the new rows)
      cur_set(c1, cu.bp - 1, 0);
      c1.t = c1.nt - 1;
      prep_load(c1, true, in1);
    }
    prep(cu, nn0, nseg > 2 && cu.t == cu.nt - 1, in0, q, nrow0);
    R3_STAMP(13, 256);
    if (n0 < nu) {
      prep(c1, true, nseg > 2, in1, q2, nrow0 + 2048);
      R3_STAMP(14, 256);
    }
  }
  nbar(1 + h, 128);  // the new rows (shared scratch) of the whole warpgroup
  __syncwarp();
  if (lane == 0) mbar_arrive(bar + 8 * (2 * NL + NV));  // for the producer's cache write
  PROF(cc_p += clk32() - cp0;)
  R3_STAMP(2, 256);
  int i = 0, seg = 0;
  while (i < nu) {
    // a segment: this CTA's n tiles of request-pair bp, from tile th down to tile t0
    const int bp = cu.bp, th = cu.t, nt = cu.nt, s = cu.s, lo = cu.lo;
    const int n = min(th + 1, nu - i), t0 = th - n + 1;
    const uint8_t* nrow = nrow0 + (seg & 1) * 2048;
    PROF(++cc_g;)
    if (seg >= 2) {  // (only with more than 2 segments: these hold their request's last tile)
      PROF(const uint32_t cp1 = clk32();)
      PrepIn in2;
      prep_load(cu, true, in2);
      prep(cu, true, true, in2, q, nrow0 + (seg & 1) * 2048);
      nbar(1 + h, 128);
      PROF(cc_p += clk32() - cp1;)
    }
#pragma unroll
    for (int k = 0; k < 36; ++k) O[k] = 0.f;
    m0 = m1 = -INFINITY;
    int sl = i % NL, sv = i % NV;
    {
      // the segment's first tile: QK alone, exact max
      const int p0 = lo + TK * th;
      PROF(const uint32_t ca = clk32();)
      mbar_wait(bar + 8 * sl, (i / NL) & 1);
      PROF(cc_f += clk32() - ca;)
      if (i == 0) R3_STAMP(3, 256);
      new_rows(nrow, sl, sv, p0, s);
      wg_fence();
      
#if R3_F16S
      wg_qk16(S, q, dq0 + sl * SDL);
#else
      wg_qk(S, q, dq0 + sl * SDL);
#endif

      wg_wait<0>();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + 8 * (NL + sl));  // K consumed
      mask(p0, s);
      float a0, a1;
      exact_max(a0, a1);
      uint32_t W[32];
      carriers(W);
      pack(W);
      if (i == 0) R3_STAMP(14, 256);
    }
    for (int k = 1; k < n; ++k) {
      const int pv = sv, ii = i + k;
      sl = ii % NL;
      sv = ii % NV;
      const int p0 = lo + TK * (th - k);
      PROF(const uint32_t ca = clk32();)
      mbar_wait(bar + 8 * sl, (ii / NL) & 1);
      PROF(const uint32_t cq0 = clk32(); cc_f += cq0 - ca;)
      new_rows(nrow, sl, sv, p0, s);
      wg_fence();
      
#if R3_F16S
      wg_qk16(S, q, dq0 + sl * SDL);
#else
      wg_qk(S, q, dq0 + sl * SDL);
#endif

      wg_pv(O, P, dv0 + pv * SDV);
      wg_wait<1>();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + 8 * (NL + sl));  // K consumed
      PROF(const uint32_t cs0 = clk32(); cc_q += cs0 - cq0;)
      mask(p0, s);
      float a0 = 1.f, a1 = 1.f;
      uint32_t W[32];
      carriers(W);
      // the running-max check on the packed carriers: fires when a score passes the max by more than TAU
      uint32_t r0 = W[0], r1 = W[1];
#pragma unroll
      for (int jj = 1; jj < 16; ++jj) { r0 = hmax2(r0, W[2 * jj]); r1 = hmax2(r1, W[2 * jj + 1]); }
      uint32_t rm = hmax2(__byte_perm(r0, r1, 0x5410), __byte_perm(r0, r1, 0x7632));  // lo row 0, hi row 1
      rm = hmax2(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
      rm = hmax2(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
      // the check fired: the carriers are t = RN(32 (z - m + K0)), linear in the f16 bit pattern below 2048, so
      // raising a row's max by d / 32 (d integer) is t - d on its carriers, exactly what a recomputation with the new
      // max gives (no key that exact rounding keeps is lost). d = t_max - TSH puts the row's top carrier at TSH (the
      // new max stays below the row's true max: t_max <= 32 (z_max - m + K0) + 1/2). Carriers past the linear range
      // (a max that jumped by > 13 octaves) take the exact path.
      const uint32_t t0 = rm & 0xffffu, t1 = rm >> 16;
      if (__any_sync(0xffffffffu, t0 > LIM || t1 > LIM)) {
        PROF(++cc_n;)
        if (__any_sync(0xffffffffu, t0 >= 2048u || t1 >= 2048u)) {
          exact_max(a0, a1);
          carriers(W);
        } else {
          const uint32_t d0 = t0 > LIM ? t0 - TSH : 0u, d1 = t1 > LIM ? t1 - TSH : 0u;
          const uint32_t n0 = (0x8000u | d0) * 0x10001u, n1 = (0x8000u | d1) * 0x10001u;  // -d * 2^-24 in both halves
#pragma unroll
          for (int jj = 0; jj < 16; ++jj) {
            W[2 * jj] = hadd2_relu(W[2 * jj], n0);
            W[2 * jj + 1] = hadd2_relu(W[2 * jj + 1], n1);
          }
          const float e0 = (float)d0 * (1.0f / 32.0f), e1 = (float)d1 * (1.0f / 32.0f);
          if (R3_MUT != 8) {  // (mutant 8: the max is not advanced)
            m0 += e0;
            m1 += e1;
          }
          a0 = (d0 && R3_MUT != 7) ? ex2(-e0) : 1.f;  // (mutant 7: O is not rescaled)
          a1 = (d1 && R3_MUT != 7) ? ex2(-e1) : 1.f;
        }
      }
      PROF(const uint32_t cs1 = clk32(); cc_s += cs1 - cs0;)
      wg_wait<0>();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + 8 * (2 * NL + pv));  // V^T of the previous tile consumed
      PROF(cc_v += clk32() - cs1;)
      if (a0 != 1.f || a1 != 1.f) {
#pragma unroll
        for (int jj = 0; jj < 9; ++jj) { O[4 * jj] *= a0; O[4 * jj + 1] *= a0; O[4 * jj + 2] *= a1; O[4 * jj + 3] *= a1; }
      }
      pack(W);
    }
    // drain: the segment's last PV, then finish or publish
    wg_fence();
    wg_pv(O, P, dv0 + sv * SDV);
    wg_wait<0>();
    __syncwarp();
    if (lane == 0) mbar_arrive(bar + 8 * (2 * NL + sv));
    if (i == 0) R3_STAMP(15, 256);
    PROF(const uint32_t ce0 = clk32();)
    float l0, l1;
    rowsums(l0, l1);
    if (t0 == 0 && th == nt - 1) {
      epilogue(cu, O, l0, l1);
    } else {
      // partial: slot 0 for the segment holding the CTA's first unit u0, else slot 1; rows 64 h + 16 cw + g (+ 8)
      const int which = ((i + n == nu) ? 0 : 1) ^ (R3_MUT == 5);
      float* slot = ws + ((size_t)blockIdx.x * 2 + which) * SLOTF;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        float* row = slot + (size_t)(64 * h + 16 * cw + g + 8 * rr) * ROWF;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj)
          *(float2*)(row + 8 * jj + 2 * tq) = make_float2(O[4 * jj + 2 * rr], O[4 * jj + 2 * rr + 1]);
        if (tq == 0) *(float2*)(row + D) = make_float2(rr ? m1 : m0, rr ? l1 : l0);
      }
      if (which) pub1 = bp; else pub0 = bp;
    }
    PROF(cc_e += clk32() - ce0;)
    i += n;
    if (seg == 0) {
#pragma unroll
      for (int k = 0; k < 8; ++k) q[k] = q2[k];
    }
    ++seg;
    if (i < nu) {
      cur_set(cu, bp - 1, 0);
      cu.t = cu.nt - 1;
    }
  }

  R3_STAMP(4, 256);
  PROF(if (p.probe != nullptr && lane == 0 && cw == 0) {
    unsigned long long* pr = p.probe + (size_t)blockIdx.x * PSTR + 44 + 9 * h;
    pr[0] = cc_f; pr[1] = cc_s; pr[2] = cc_v; pr[3] = cc_n; pr[4] = clk32() - cc_0; pr[5] = cc_q; pr[6] = cc_p;
    pr[7] = cc_e; pr[8] = cc_g;
  })
  // ---- publish this CTA's partial segments (the ring is drained), then merge this CTA's share of the rows of
  // every request-pair it holds a partial of. Every CTA arrives for all its partials before it waits, and all
  // CTAs are resident (one per SM), so every wait ends.
#if R3_DELAY
  // order probe: one CTA publishes its partials R3_DELAY ns late (its mergers must wait for them)
  if ((int)blockIdx.x == R3_DELAY_CTA) {
    const unsigned long long t0 = muse_attn::gtimer();
    while (muse_attn::gtimer() - t0 < (unsigned long long)R3_DELAY) {
    }
  }
#endif
  __threadfence();  // each thread's partial rows
  nbar(3, 256);     // both consumer warpgroups stored theirs
  const int tc = tid - 256;
  if (tc == 0) {
    if (pub0 >= 0) atomicAdd(tickets + pub0, 1);
    if (pub1 >= 0) atomicAdd(tickets + pub1, 1);
  }
  __shared__ int s_wc[8], s_rank;
  int* plist = (int*)sm;             // workspace slot of each participant, in CTA order (the landing stages are free)
  float* cmb = (float*)(sm + 1024);  // per (slice, pair): M, L, 4 sums
  for (int which = 0; which < 2; ++which) {
    const int bp = which ? pub1 : pub0;
    if (bp < 0) continue;
    // the participants: the CTAs with real units of bp (with fewer units than CTAs some CTAs between hold none)
    int cc, ub0 = 0;
    bool has;
    if (NG > 0) {  // the group's CTAs bp * NG + rank with a non-empty tile range
      const int nt = ntiles(lds(seq_s + 4 * (bp / npairs)));
      cc = bp * NG + tc;
      has = tc < NG && (tc + 1) * nt / NG > tc * nt / NG;
    } else {
      ub0 = lds(us_s + 4 * bp);
      const int ub1 = lds(us_s + 4 * bp + 4);
      const int c_first = owner_of(ub0 + (bp > 0 ? DV : 0), U), c_last = owner_of(ub1 - 1, U);
      cc = c_first + tc;
      has = cc <= c_last && cta_has_units(cc, U);
    }
    const unsigned bal = __ballot_sync(0xffffffffu, has);
    if (lane == 0) s_wc[tc >> 5] = __popc(bal);
    nbar(3, 256);
    int n = 0, off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int x = s_wc[w];
      off += (w < (tc >> 5)) ? x : 0;
      n += x;
    }
    if (has) {
      const int k = off + __popc(bal & ((1u << lane) - 1));
      plist[k] = cc * 2 + ((NG > 0 || cta_u0(cc, U) >= ub0) ? 0 : 1);  // slot 0 iff bp is cc's first segment
      if (cc == (int)blockIdx.x) s_rank = k;
    }
    nbar(3, 256);
    const int rank = s_rank, r0 = 128 * rank / n, R = 128 * (rank + 1) / n - r0;  // this CTA's rows of bp
    if (R > 0) {
      // thread -> (slice, pair): pair = (row, dims 4 dg .. + 3), slice = every S-th participant
      const int G = R * 16;
      int S = 1;
      while (S < 16 && 2 * S * G <= 256) S *= 2;
      const int b = bp / npairs, pp = bp - b * npairs;
      // the gate values of the (at most 4) pairs this thread finishes, loaded before the wait for the partials
      uint2 gpre[4];
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const int pi = (S > 1) ? (z == 0 ? tc : G) : 256 * z + tc;
        gpre[z] = make_uint2(0u, 0u);
        if (pi < G) {
          const int row = r0 + (pi >> 4), rl = row & 63;
          const int tok = b * QL + (rl >> 3), qh = 8 * (2 * pp + (row >> 6)) + (rl & 7);
          gpre[z] = *(const uint2*)(p.qkv + (size_t)tok * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 4 * (pi & 15));
        }
      }
      if (tc == 0) {
        while (R3_MUT != 6 && ld_relaxed(tickets + bp) < n) {  // (mutant 6: no wait for the partials)
        }
        __threadfence();
      }
      nbar(3, 256);
      R3_STAMP(5, 256);
      for (int base = 0; base < S * G; base += 256) {
        const int pi = base + tc, sl = pi / G, pr = pi - sl * G;
        const bool act = pi < S * G;
        const int row = r0 + (pr >> 4), dg = pr & 15;
        float M = -INFINITY, L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (act) {
          for (int k0 = sl; k0 < n - (R3_MUT == 1); k0 += 8 * S) {  // 8 participants per round, loads first
            float2 ml[8];
            float4 ov[8];
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              const int k = k0 + z * S;
              if (k < n - (R3_MUT == 1)) {
                const float* rp = ws + (size_t)plist[k] * SLOTF + (size_t)row * ROWF;
                ml[z] = __ldcg((const float2*)(rp + D));
                ov[z] = __ldcg((const float4*)(rp + 4 * dg));
              } else {
                ml[z] = make_float2(-INFINITY, 0.f);
                ov[z] = make_float4(0.f, 0.f, 0.f, 0.f);
              }
            }
            float bm = M;
#pragma unroll
            for (int z = 0; z < 8; ++z) bm = fmaxf(bm, ml[z].x);
            const float sc = (M == -INFINITY) ? 0.f : ex2(M - bm);
            L *= sc; a0 *= sc; a1 *= sc; a2 *= sc; a3 *= sc;
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              const float w = (ml[z].x == -INFINITY) ? 0.f : ex2(ml[z].x - bm);
              L += w * ml[z].y; a0 += w * ov[z].x; a1 += w * ov[z].y; a2 += w * ov[z].z; a3 += w * ov[z].w;
            }
            M = bm;
          }
        }
        if (S > 1) {  // S * G <= 256: one pass; combine the slices of pair pi (pi < G)
          if (act) {
            float* e = cmb + (size_t)pi * 8;
            e[0] = M; e[1] = L; e[2] = a0; e[3] = a1; e[4] = a2; e[5] = a3;
          }
          nbar(3, 256);
          if (pi < G) {
            float Mx = -INFINITY;
            for (int q = 0; q < S; ++q) Mx = fmaxf(Mx, cmb[(size_t)(q * G + pi) * 8]);
            L = 0.f; a0 = a1 = a2 = a3 = 0.f;
            for (int q = 0; q < S; ++q) {
              const float* e = cmb + (size_t)(q * G + pi) * 8;
              const float w = (e[0] == -INFINITY) ? 0.f : ex2(e[0] - Mx);
              L += w * e[1]; a0 += w * e[2]; a1 += w * e[3]; a2 += w * e[4]; a3 += w * e[5];
            }
          }
        }
        // epilogue of (row, dims 4 dg .. + 3); the 16 dim groups of a row are 16 consecutive lanes
        const bool fin = (S > 1) ? (pi < G) : act;
        const float il = fin ? vsc * rcpa(L) : 0.f;
        const float x0 = a0 * il, x1 = a1 * il, x2 = a2 * il, x3 = a3 * il;
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (fin) {
          const float rn = rsqrtf(ss * (1.0f / D) + 1e-5f);
          const int hh = row >> 6, rl = row & 63;
          const int tok = b * QL + (rl >> 3), qh = 8 * (2 * pp + hh) + (rl & 7);
          const int z = base >> 8;  // (selects, not a dynamic register index)
          const uint2 gw = z == 0 ? gpre[0] : z == 1 ? gpre[1] : z == 2 ? gpre[2] : gpre[3];
          const float2 g01 = __bfloat1622float2(*(const __nv_bfloat162*)&gw.x);
          const float2 g23 = __bfloat1622float2(*(const __nv_bfloat162*)&gw.y);
          const __nv_bfloat162 y01 = __floats2bfloat162_rn(x0 * rn * sigm(g01.x), x1 * rn * sigm(g01.y));
          const __nv_bfloat162 y23 = __floats2bfloat162_rn(x2 * rn * sigm(g23.x), x3 * rn * sigm(g23.y));
          uint2 ow;
          ow.x = *(const uint32_t*)&y01;
          ow.y = *(const uint32_t*)&y23;
          *(uint2*)(p.out + (size_t)tok * (p.hq * D) + qh * D + 4 * dg) = ow;
        }
      }
      R3_STAMP(6, 256);
    }
    if (tc == 0) {  // depart; the last one resets both counters for the next call
      if (atomicAdd(tickets + MAXBP + bp, 1) == n - 1) {
        tickets[bp] = 0;
        tickets[MAXBP + bp] = 0;
      }
    }
    nbar(3, 256);  // plist and s_rank are rewritten for the next request-pair
  }
}

// ---------------------------------------------------------------- host side
inline size_t workspace_floats() { return (size_t)NCTA * 2 * SLOTF; }
inline int ticket_count() { return 2 * MAXBP; }  // per request-pair: arrivals, departures
inline bool supported(const AttnParams& p) {
  return p.q_len == QL && (p.hkv % 2) == 0 && p.batch * (p.hkv / 2) <= MAXBP && p.hq == 8 * p.hkv;
}
// CTAs per request-pair of the group mode, from shapes only (0: the stream mode over all 132 CTAs). Sliding layers
// and single-request full layers: each CTA one contiguous tile range of one request-pair (no CTA crosses a request;
// up to 17 tiles of a 2,048-key window over 132 / B CTAs). Full layers with B >= 2: stream units.
#ifndef R3_GM
#define R3_GM 1
#endif
#ifndef R3_GTPC
#define R3_GTPC 1  // fewest tiles per CTA in the group mode
#endif
#ifndef R3_GTOT
#define R3_GTOT NCTA  // most CTAs of a sliding-layer group plan (fewer CTAs land sooner beside a predecessor)
#endif
inline int groups(const AttnParams& p, int max_kv) {
  const int BP = p.batch * (p.hkv / 2);
  if (!R3_GM || BP > NCTA || (p.window == 0 && BP > 1)) return 0;
  const int cap = p.window ? max(1, R3_GTOT / BP) : NCTA;
  const int span = p.window ? min(p.window + QL - 1, max_kv + QL) : max_kv + QL;  // most keys of a request-pair
  return max(1, min(min(NCTA / BP, cap), ((span + TK - 1) / TK + R3_GTPC - 1) / R3_GTPC));
}
template <bool SL>
inline cudaError_t launch_t(const AttnParams& p, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(verify_r3_kernel<SL>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(verify_r3_kernel<SL>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.nsplit > 0 ? p.batch * (p.hkv / 2) * p.nsplit : NCTA, 1, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = p.pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, verify_r3_kernel<SL>, p);
}
// max_kv: the page table's capacity in keys (a shape, not a value)
inline cudaError_t launch(const AttnParams& p, int max_kv, cudaStream_t stream) {
  AttnParams q = p;
  q.nsplit = groups(p, max_kv);
  return q.window ? launch_t<true>(q, stream) : launch_t<false>(q, stream);
}

}  // namespace attn_r3


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

std::vector<int64_t> plan(int64_t batch, int64_t q_len, int64_t hkv, int64_t window, int64_t max_kv) {
  int dev = 0, sms = 132, ns = 1, cl = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  // batch-1 q_len 8: the vb1 kernel (its plan's cluster code is returned + 9000)
  if (muse_attn::vb1::plan((int)batch, (int)q_len, (int)hkv, (int)window, sms, &ns, &cl)) return {ns, 9000 + cl};
  muse_attn::attn_plan((int)batch, (int)q_len, (int)hkv, (int)window, (int)max_kv, sms, &ns, &cl);
  return {ns, cl};
}

int64_t workspace_floats(int64_t batch, int64_t q_len, int64_t hkv, int64_t nsplit, int64_t cluster) {
  if (cluster >= 9000) return (int64_t)muse_attn::vb1::workspace_floats((int)batch, (int)hkv, (int)nsplit, (int)cluster - 9000);
  return (int64_t)muse_attn::attn_workspace_floats((int)batch, (int)q_len, (int)hkv, (int)nsplit, (int)cluster);
}

int64_t ticket_count(int64_t batch, int64_t hkv, int64_t nsplit, int64_t cluster) {
  if (cluster >= 9000) return (int64_t)muse_attn::vb1::ticket_count((int)batch, (int)hkv, (int)nsplit, (int)cluster - 9000);
  return (int64_t)muse_attn::attn_ticket_count((int)batch, (int)hkv, (int)nsplit);
}

void run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
         torch::Tensor seq_lens, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets,
         int64_t batch, int64_t q_len, int64_t hq, int64_t hkv, int64_t page_size, int64_t window,
         double rope_theta, double qk_scale, double sm_scale, int64_t nsplit, int64_t cluster, torch::Tensor probe) {
  muse_attn::AttnParams p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = (int)qkv.stride(0);
  p.positions = positions.data_ptr<int64_t>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.page_table = page_table.data_ptr<int32_t>();
  p.pt_stride = (int)page_table.stride(0);
  p.seq_lens = seq_lens.data_ptr<int32_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.batch = (int)batch; p.q_len = (int)q_len; p.hq = (int)hq; p.hkv = (int)hkv;
  p.page_size = (int)page_size; p.window = (int)window;
  p.rope_theta = (float)rope_theta; p.qk_scale = (float)qk_scale; p.sm_scale = (float)sm_scale;
  p.nsplit = (int)nsplit;
  p.cluster = (int)cluster;
  p.pdl = 0;
  p.ws = ws.numel() ? ws.data_ptr<float>() : nullptr;
  p.tickets = tickets.data_ptr<int32_t>();
  p.probe = probe.numel() ? reinterpret_cast<unsigned long long*>(probe.data_ptr<int64_t>()) : nullptr;
  cudaError_t e;
  if (cluster >= 9000) {
    p.cluster = (int)cluster - 9000;
    e = muse_attn::vb1::launch(p, at::cuda::getCurrentCUDAStream());
  } else {
    e = muse_attn::attn_launch(p, at::cuda::getCurrentCUDAStream());
  }
  TORCH_CHECK(e == cudaSuccess, "attn_launch: ", cudaGetErrorString(e));
}

static attn_verify::Plan vplan(int64_t batch, int64_t hkv, int64_t window, int64_t max_kv, std::vector<int64_t> f) {
  attn_verify::Force& fo = attn_verify::force();
  if (f.size() >= 4 && f[0] >= 0) {
    fo.mode = (int)f[0]; fo.CL = (int)f[1]; fo.NC = (int)f[2]; fo.nst = (int)f[3]; fo.G = f.size() > 4 ? (int)f[4] : 0;
  } else {
    fo.mode = -1;
  }
  attn_verify::Plan pl = attn_verify::make_plan((int)batch, (int)hkv, (int)window, (int)max_kv);
  fo.mode = -1;
  return pl;
}
std::vector<int64_t> verify_plan(int64_t batch, int64_t hkv, int64_t window, int64_t max_kv, std::vector<int64_t> f) {
  const attn_verify::Plan pl = vplan(batch, hkv, window, max_kv, f);
  return {(int64_t)attn_verify::workspace_floats(pl), (int64_t)attn_verify::ticket_count(pl), pl.mode, pl.CL, pl.NC,
          pl.G, pl.nst};
}
void run_verify(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                torch::Tensor seq_lens, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets,
                int64_t batch, int64_t q_len, int64_t hq, int64_t hkv, int64_t page_size, int64_t window,
                double rope_theta, double qk_scale, double sm_scale, int64_t max_kv, std::vector<int64_t> f,
                torch::Tensor probe, int64_t dbg) {
  muse_attn::AttnParams p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = (int)qkv.stride(0);
  p.positions = positions.data_ptr<int64_t>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.page_table = page_table.data_ptr<int32_t>();
  p.pt_stride = (int)page_table.stride(0);
  p.seq_lens = seq_lens.data_ptr<int32_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.batch = (int)batch; p.q_len = (int)q_len; p.hq = (int)hq; p.hkv = (int)hkv;
  p.page_size = (int)page_size; p.window = (int)window;
  p.rope_theta = (float)rope_theta; p.qk_scale = (float)qk_scale; p.sm_scale = (float)sm_scale;
  p.nsplit = 1; p.cluster = 0; p.pdl = 0;
  p.probe = probe.numel() ? reinterpret_cast<unsigned long long*>(probe.data_ptr<int64_t>()) : nullptr;
  p.ws = ws.numel() ? ws.data_ptr<float>() : nullptr;
  p.tickets = tickets.data_ptr<int32_t>();
  const attn_verify::Plan pl = vplan(batch, hkv, window, max_kv, f);
  cudaError_t e = attn_verify::launch(p, pl, at::cuda::getCurrentCUDAStream(), (int)dbg);
  TORCH_CHECK(e == cudaSuccess, "attn_verify::launch: ", cudaGetErrorString(e));
}
bool r3_supported(int64_t batch, int64_t hq, int64_t hkv) {
  muse_attn::AttnParams p = {};
  p.batch = (int)batch; p.q_len = 8; p.hq = (int)hq; p.hkv = (int)hkv;
  return attn_r3::supported(p);
}
int64_t r3_ws_floats() { return (int64_t)attn_r3::workspace_floats(); }
int64_t r3_tickets() { return (int64_t)attn_r3::ticket_count(); }
void run_r3(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
            torch::Tensor seq_lens, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
            torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets,
            int64_t batch, int64_t q_len, int64_t hq, int64_t hkv, int64_t page_size, int64_t window,
            double rope_theta, double qk_scale, double sm_scale, torch::Tensor probe) {
  muse_attn::AttnParams p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = (int)qkv.stride(0);
  p.positions = positions.data_ptr<int64_t>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.page_table = page_table.data_ptr<int32_t>();
  p.pt_stride = (int)page_table.stride(0);
  p.seq_lens = seq_lens.data_ptr<int32_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.batch = (int)batch; p.q_len = (int)q_len; p.hq = (int)hq; p.hkv = (int)hkv;
  p.page_size = (int)page_size; p.window = (int)window;
  p.rope_theta = (float)rope_theta; p.qk_scale = (float)qk_scale; p.sm_scale = (float)sm_scale;
  p.nsplit = 1; p.cluster = 0; p.pdl = 0;
  p.probe = probe.numel() ? reinterpret_cast<unsigned long long*>(probe.data_ptr<int64_t>()) : nullptr;
  p.ws = ws.data_ptr<float>();
  p.tickets = tickets.data_ptr<int32_t>();
  for (int i = 0; i < muse_attn::D / 2; ++i)
    p.inv_freq[i] = p.rope_theta != 0.0f ? 1.0f / powf(p.rope_theta, (float)(2 * i) / (float)muse_attn::D) : 0.0f;
  TORCH_CHECK(attn_r3::supported(p), "attn_r3: unsupported shape");
  cudaError_t e = attn_r3::launch(p, (int)(page_table.size(1) * page_size), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "attn_r3::launch: ", cudaGetErrorString(e));
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>
std::vector<int64_t> plan(int64_t batch, int64_t q_len, int64_t hkv, int64_t window, int64_t max_kv);
std::vector<int64_t> verify_plan(int64_t batch, int64_t hkv, int64_t window, int64_t max_kv, std::vector<int64_t> f);
void run_verify(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                torch::Tensor seq_lens, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets,
                int64_t batch, int64_t q_len, int64_t hq, int64_t hkv, int64_t page_size, int64_t window,
                double rope_theta, double qk_scale, double sm_scale, int64_t max_kv, std::vector<int64_t> f,
                torch::Tensor probe, int64_t dbg);
bool r3_supported(int64_t batch, int64_t hq, int64_t hkv);
int64_t r3_ws_floats();
int64_t r3_tickets();
void run_r3(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
            torch::Tensor seq_lens, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
            torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets,
            int64_t batch, int64_t q_len, int64_t hq, int64_t hkv, int64_t page_size, int64_t window,
            double rope_theta, double qk_scale, double sm_scale, torch::Tensor probe);
int64_t workspace_floats(int64_t batch, int64_t q_len, int64_t hkv, int64_t nsplit, int64_t cluster);
int64_t ticket_count(int64_t batch, int64_t hkv, int64_t nsplit, int64_t cluster);
void run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
         torch::Tensor seq_lens, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets,
         int64_t batch, int64_t q_len, int64_t hq, int64_t hkv, int64_t page_size, int64_t window,
         double rope_theta, double qk_scale, double sm_scale, int64_t nsplit, int64_t cluster, torch::Tensor probe);
"""

_MOD = None
PROBE = None  # set to an int64 CUDA tensor to record per-CTA phase stamps (diagnostics only)
DBG = 0  # attn_verify diagnostics flags (0 in normal use)
FORCE = []  # attn_verify plan override [mode, CL, NC, nst(, G)] for tuning; [] = shape plan
_EMPTY = {}
_FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo",
          "-Xcompiler=-fno-gnu-unique"]  # function statics of inline host code stay per module (A/B in one process)
_WS = {}
_NSPLIT = {}


def _mod():
    global _MOD
    if _MOD is None:
        tag = hashlib.sha1((CUDA_SRC + CPP_SRC + str(_FLAGS)).encode()).hexdigest()[:12]
        _MOD = load_inline(
            name=f"muse_attn_a310_{tag}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
            functions=["plan", "workspace_floats", "ticket_count", "run", "verify_plan", "run_verify", "r3_supported", "r3_ws_floats", "r3_tickets", "run_r3"],
            extra_cuda_cflags=_FLAGS,
            verbose=False)
    return _MOD


def _empty(device):
    if str(device) not in _EMPTY:
        _EMPTY[str(device)] = torch.empty(0, dtype=torch.int64, device=device)
    return _EMPTY[str(device)]


def _base_kernel_fn(data: Inputs) -> torch.Tensor:
    mod = _mod()
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    table = data["page_table"]
    device = data["qkv"].device
    max_kv = table.shape[1] * page
    key = (batch, length, hkv, window, max_kv, str(device))
    if key not in _NSPLIT:
        nsplit, cluster = mod.plan(batch, length, hkv, window, max_kv)
        nws = mod.workspace_floats(batch, length, hkv, nsplit, cluster)
        ntk = mod.ticket_count(batch, hkv, nsplit, cluster)
        # Workspace (not derived from the inputs' values): partials and self-resetting tickets.
        _WS[key] = (torch.empty(max(nws, 1), dtype=torch.float32, device=device),
                    torch.zeros(ntk, dtype=torch.int32, device=device))
        _NSPLIT[key] = (nsplit, cluster)
    ws, tickets = _WS[key]
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    qkv = data["qkv"].view(batch * length, -1)
    if length == 8 and window == 0 and mod.r3_supported(batch, hq, hkv):  # q_len 8 full layers: attn_r3
        rkey = ("r3", str(device))
        if rkey not in _WS:
            # Workspace (not derived from the inputs' values): partial slots and self-resetting counters.
            _WS[rkey] = (torch.empty(mod.r3_ws_floats(), dtype=torch.float32, device=device),
                         torch.zeros(mod.r3_tickets(), dtype=torch.int32, device=device))
        rws, rtk = _WS[rkey]
        mod.run_r3(qkv, data["positions"], data["cache_loc"], table, data["seq_lens"], data["k_cache"],
                   data["v_cache"], data["k_scale"], data["v_scale"], out, rws, rtk, batch, length, hq, hkv, page,
                   window, float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]),
                   PROBE if PROBE is not None else _empty(device))
        return out
    if length == 8 and _NSPLIT[key][1] < 9000:  # batch >= 2 (batch 1: the vb1 kernel through mod.run)
        vkey = ("verify", tuple(FORCE)) + key
        if vkey not in _WS:
            nws, ntk = mod.verify_plan(batch, hkv, window, max_kv, list(FORCE))[:2]
            _WS[vkey] = (torch.empty(max(nws, 1), dtype=torch.float32, device=device),
                         torch.zeros(max(ntk, 1), dtype=torch.int32, device=device))
        vws, vtk = _WS[vkey]
        mod.run_verify(qkv, data["positions"], data["cache_loc"], table, data["seq_lens"], data["k_cache"],
                       data["v_cache"], data["k_scale"], data["v_scale"], out, vws, vtk, batch, length, hq, hkv, page,
                       window, float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), max_kv,
                       list(FORCE), PROBE if PROBE is not None else _empty(device), DBG)
        return out
    mod.run(qkv, data["positions"], data["cache_loc"], table, data["seq_lens"], data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws, tickets, batch, length, hq, hkv, page, window,
            float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), *_NSPLIT[key],
            PROBE if PROBE is not None else _empty(device))
    return out


SV_SRC = r"""
#define SV_F16S 1
// sv2: q_len 8 sliding-window verify attention for Muse Spark on H200 (sm_90a), latency-first, FP8 wgmma core.
//
// Contract (as muse_attn): per request b the 8 new tokens' q are RMS-normalized, RoPE'd and rounded once to E4M3
// (the score scale qk_scale * sm_scale * k_scale * log2 e is applied to the FP32 scores); the 8 new K / V rows are
// normalized / RoPE'd / divided by the cache scales, rounded to E4M3 (RN, satfinite), written at cache_loc and
// attended as the block's own last 8 keys (causal inside the block); out = rmsnorm(a) * sigmoid(gate), BF16.
//
// Work: unit = (request b, KV-head pair hp). Its keys [lo, seq + 8), lo = max(0, seq - 2047), are cut into S * KG
// contiguous pieces of `piece` keys (multiple of 16); CTA (s, hp, b) owns pieces s KG .. s KG + KG - 1. The CTA has
// 2 KG warpgroups: WG (h, kg) = KV head h of the pair over piece kg, 64 query rows (row = 16 w + g / + 8: token
// 2w / 2w+1, query head g). The whole piece is resident: one dependent trip for every page index, then every K / V
// row (128 B, both heads) by 16-byte cp.async into 128B-swizzled landing rows, one commit group per 64-key step.
// Per step: S = Q K^T by 2 x wgmma m64n64k32 E4M3 (Q from registers, K from the landing rows); V^T of the step by
// ldmatrix.trans + byte permutes + stmatrix (keys in the P register order, a row of ones under the 64 dims);
// exact running max; P by the log2 fixed-point carrier (f16 subnormal pattern ~ 32 (z + K0), shifted into an f16
// ~ 2^(z + 8), hardware-rounded to E4M3: no MUFU); O[64 x 72] += P [V^T; ones] by 2 x wgmma m64n72k32 (the ones
// column is the row sum of the same E4M3 P). Edge steps (window edge, causal block, piece end) are masked.
// Merge: the key groups through smem, then the S splits of a unit through L2: partial rows (O, m, l: fp32) by
// st.global.cg, one release-add on the unit's counter, every CTA spins until all S arrived (the grid is
// co-resident: S * units <= #SMs), CTA s merges rows [s RPS, (s+1) RPS) in two passes (max, then sum; LPI lanes per
// row item split the sources), gated RMSNorm, BF16 out. The counter counts to 2S; the last CTA resets it.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace sv2 {
constexpr int D = 64, QL = 8, G = 8;
constexpr int BK = 64;                 // keys per step
constexpr int ROWB = 128;              // landing row bytes (both heads)
constexpr int STEPB = BK * ROWB;       // 8 KB per step (K or V)
constexpr int NVR = 72;                // V^T rows: 64 dims, ones, 7 zeros
constexpr int VTB = NVR * BK;          // 4,608 B per V^T buffer: [row / 8][key / 16][row % 8][16 B]
constexpr int RW = 68;                 // partial row floats: O[64], m, l, 2 pad
constexpr float K0 = 18.015625f;       // carrier offset (18 + 1/64)
// P carrier offset: ((15 + POFF - 18) << 10) - 16 in both halves, P ~ 2^(z + POFF). Exact running max: POFF 8 (z <= 0);
// lazy max (moves only when a block max passes it by more than TAU = 2.8): POFF 6, P <= 2^8.8 < 448 (E4M3 max)
constexpr uint32_t PAT_EXACT = 0x13F013F0u, PAT_LAZY = 0x0BF00BF0u;
constexpr float TAU_LAZY = 2.8f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float RMS_EPS = 1e-5f;

#ifndef SV_CG
#define SV_CG 0   // 1: partials by st.global.cg / ld.global.cg (L2 only); 0: plain (after the acquire + barrier)
#endif
#ifndef SV_DELAY
#define SV_DELAY 0   // gate delay (ns) before the last split of every unit publishes its partial
#endif
#ifndef SV_PROF
#define SV_PROF 0   // 1: probe slots 11-14 = thread 0 loop clocks (barrier, QK + V^T, softmax, PV), cumulative
#endif
#ifndef SV_VTDELAY
#define SV_VTDELAY 0   // gate delay (ns) of warp 3 of every WG before it writes its V^T share (m6 probe)
#endif
#ifndef SV_CLU
#define SV_CLU 0   // 1: cluster (DSMEM) merge plan for sliding layers with <= 4 request-pairs (measured slower: off)
#endif
#ifndef SV_LAZY_ALL
#define SV_LAZY_ALL 0
#endif
#ifndef SV_PTPF
#define SV_PTPF 0   // 1: batch 1: prefetch the page-table row to L2 at entry (measured slower: off)
#endif
#ifndef SV_PAIR
#define SV_PAIR 0   // 1: two 64-key steps per loop iteration (1-CTA plans; measured x0.98-1.00: off)
#endif
#ifndef SV_F16S
#define SV_F16S 0   // 1: QK with f16 accumulators, max / carriers on packed f16 pairs
#endif
#ifndef SV_MUT
#define SV_MUT 0   // gate mutants (tests must fail): 1 no spin, 2 causal mask off by one, 3 window edge off by one,
                   // 4 counter never reset, 5 merge skips the last source, 6 no V^T fence / barrier
#endif

struct Params {
  const __nv_bfloat16* qkv;
  int qkv_stride;
  const int64_t* cache_loc;
  const int32_t* page_table;
  int pt_stride;
  const int32_t* seq_lens;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;
  float* ws;            // [units][S][128][RW]
  int* tickets;         // [units], zero before / after every call
  int hq, hkv, pshift, window;
  float sscale;         // qk_scale * sm_scale * log2(e) (times k_scale on the device)
  int pdl;              // 1: launched with programmatic stream serialization behind the qkv producer: seq_lens, page
                        // indices and every K / V gather are issued before griddepcontrol.wait, qkv reads after it
  unsigned long long* probe;   // optional [cta][16]: globaltimer x 8, clock64 x 8
  float inv_freq[D / 2];
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    case 7: cp_wait<7>(); break;
    case 8: cp_wait<8>(); break;
    default: cp_wait<9>(); break;
  }
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint64_t gdesc_sw(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t gdesc_vt(uint32_t saddr) {   // K-major, no swizzle, LBO 128 (keys), SBO 512 (rows)
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32);
}
__device__ __noinline__ float2 sincos_ang(float a) {   // (cos, sin)
  float s, c;
  sincosf(a, &s, &c);
  return make_float2(c, s);
}
__device__ __forceinline__ uint32_t f2h2_relu(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_h(uint32_t a, uint32_t b) {   // two f16x2 -> 4 E4M3 bytes (a low)
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_f(float v0, float v1, float v2, float v3) {   // v0 lowest byte
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return r;
}
__device__ __forceinline__ uint16_t e4m3x2(float a, float b) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
template <typename T> __device__ __forceinline__ void stp(T* a, T v) {
  if (SV_CG) __stcg(a, v); else *a = v;
}
template <typename T> __device__ __forceinline__ T ldp(const T* a) {
  if (SV_CG) return __ldcg(a);
  return *a;
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ uint4 ld_dsmem_v4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ float2 ld_dsmem_f2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ float2 bf2f(uint32_t x) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
}

#define SV2_D32 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define SV2_A32(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define SV2_D36 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}"
#define SV2_A36(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), \
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35])

// S[64 x 64] = Q K^T over the head's 64 dims (two k-steps of 32; the first overwrites)
__device__ __forceinline__ void wg_qk(float (&s)[32], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %40, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " SV2_D32 ", {%32, %33, %34, %35}, %40, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " SV2_D32 ", {%36, %37, %38, %39}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : SV2_A32(s)
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
// O[64 x 72] += P [V^T ; ones] over 64 keys (two k-steps of 32)
__device__ __forceinline__ void wg_pv(float (&o)[36], const uint32_t (&p)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 e1;\nsetp.ne.b32 p, 1, 0;\nadd.s64 e1, %44, 16;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%36, %37, %38, %39}, %44, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%40, %41, %42, %43}, e1, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : SV2_A36(o)
               : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]), "l"(d0)
               : "memory");
}

__device__ __forceinline__ void cstamp(const Params& p, int k) {
  if (!SV_PROF && p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = clock64();
  }
}
// S[64 x 64] = Q K^T with f16 accumulators (16 regs: f16x2 of row g / g + 8, cols 8 j + 2 t, + 1)
__device__ __forceinline__ void wg_qk16(uint32_t (&s)[16], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %24, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %24, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%20, %21, %22, %23}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : "+r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3]), "+r"(s[4]), "+r"(s[5]), "+r"(s[6]), "+r"(s[7]),
                 "+r"(s[8]), "+r"(s[9]), "+r"(s[10]), "+r"(s[11]), "+r"(s[12]), "+r"(s[13]), "+r"(s[14]), "+r"(s[15])
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hfma2_relu_u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ float hmax_f(uint32_t a) {   // max of the two f16 halves, as fp32
  const __half2 h = *reinterpret_cast<const __half2*>(&a);
  return fmaxf(__low2float(h), __high2float(h));
}
__device__ __forceinline__ uint32_t h2splat(float x) {
  __half2 h = __float2half2_rn(x);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void stamp(const Params& p, int k) {
  if (p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = gtimer();
  }
}

// smem layout (bytes) for KG key groups x NST steps
template <int KG, int NST, int RING = 0>
struct Lay {
  static constexpr int NSL = RING ? RING : NST;               // landing slots per piece (RING: a ring of steps)
  static constexpr int LAND = NSL * STEPB;                    // one piece's K (or V) landing rows
  static constexpr int OFF_V = KG * LAND;                     // V landing after all K landing
  static constexpr int OFF_VT = 2 * KG * LAND;                // V^T: [2 KG WGs][2 buffers][VTB]
  static constexpr int OFF_CS = OFF_VT + 2 * KG * 2 * VTB;    // RoPE table [8][32] float2
  static constexpr int OFF_NEW = OFF_CS + QL * 32 * 8;        // (ring) the block's new rows [8 tokens][K | V 128 B]
  static constexpr int SMEM = OFF_NEW + (RING ? QL * 256 : 0);
  static constexpr int XM = 4 * 32 * 40 * 4 * 2;              // key-group exchange (KG = 2), aliases the landing
  static constexpr int SMEM_ALLOC = (SMEM > XM ? SMEM : XM) + 1024;   // + alignment slack
};

template <int KG, int NST, int MINB, bool DEC, bool CLU, int RING = 0>
__global__ void __launch_bounds__(KG * 256, MINB) sv2_kernel(const __grid_constant__ Params p) {
  constexpr int NT = KG * 256;
  using LY = Lay<KG, NST, RING>;
  static_assert(RING == 0 || (!DEC && !CLU), "ring mode: coupled sliding plans only");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  const uint32_t sb = su32(sm);
  // PDL: let the successor launch once every CTA of this grid is resident (each CTA triggers at entry, so the
  // successor's CTAs can only take what is left beside a fully resident grid: the L2 merge cannot starve)
  if (p.pdl) asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  const int s = blockIdx.x, hp = blockIdx.y, b = blockIdx.z, S = gridDim.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wi = warp & 3, h = wg & 1, kg = wg >> 1;
  const int hh = hp * 2 + h;                         // this WG's KV head
  const uint32_t rs = (uint32_t)p.hkv * D;           // cache row stride
  const __nv_bfloat16* qkv_b = p.qkv + (size_t)b * QL * p.qkv_stride;
  float2* cs = reinterpret_cast<float2*>(sm + LY::OFF_CS);

  if (SV_PTPF && gridDim.z == 1) {   // batch 1: the request's whole page-table row to L2 under the seq_lens trip
    const int lines = (p.pt_stride * 4 + 127) >> 7, per = (lines + S - 1) / S;
    for (int l = tid; l < per; l += NT) {
      const int li = s * per + l;
      if (li < lines) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + (size_t)li * 32));
    }
  }
  const int seq = p.seq_lens[b];                     // trip 1
  // ---- inputs independent of seq (under trip 1)
  const int j0 = 2 * wi, j1 = j0 + 1;
  uint2 qr[2][4];   // [row][dim group]: dims 4t + 16 c .. +3 (bf16 x 4)
  // new-row task tau = warp (+ 8 KG i): token tau >> 1, head tau & 1 of the pair; lane: dims 2 lane, +1
  constexpr int NW = KG * 8, NTASK = (2 * QL + NW - 1) / NW;
  uint32_t nkr[NTASK], nvr[NTASK];
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  // ---- this CTA's merge rows and their gates (prefetched before the hand-off; one item per thread: host checks)
  constexpr int ROWS = 128;
  const int RPS = (ROWS + S - 1) / S;
  const int r0 = s * RPS, r1 = min(r0 + RPS, ROWS);
  const int nitems = max(0, r1 - r0) * 8;
  int lpi = 1;
  while (S <= 36 && lpi < 4 && nitems * lpi * 2 <= NT) lpi *= 2;   // lanes per item: a row's 8 items x lpi lanes fit a warp
  uint4 graw = make_uint4(0, 0, 0, 0);
  // ---- the inputs the qkv producer writes (q, the new rows, the gates): at entry standalone, after
  // griddepcontrol.wait in a PDL chain (never read through const __restrict__: nvcc would hoist the loads)
  auto qkv_loads = [&]() {
    {
      const __nv_bfloat16* q0 = qkv_b + (size_t)j0 * p.qkv_stride + (hh * G + g) * D + 4 * t;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        qr[0][c] = *reinterpret_cast<const uint2*>(q0 + 16 * c);
        qr[1][c] = *reinterpret_cast<const uint2*>(q0 + p.qkv_stride + 16 * c);
      }
    }
#pragma unroll
    for (int i = 0; i < NTASK; ++i) {
      const int tau = warp + NW * i;
      nkr[i] = nvr[i] = 0;
      if (tau < 2 * QL) {
        const int jn = tau >> 1, hn = hp * 2 + (tau & 1);
        const __nv_bfloat16* row = qkv_b + (size_t)jn * p.qkv_stride;
        nkr[i] = *reinterpret_cast<const uint32_t*>(row + (p.hq + hn) * D + 2 * lane);
        nvr[i] = *reinterpret_cast<const uint32_t*>(row + (p.hq + p.hkv + hn) * D + 2 * lane);
      }
    }
  {
      const int it = tid / lpi;
      if (it < nitems) {
        const int R = r0 + (it >> 3), c8 = it & 7, hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
        graw = *reinterpret_cast<const uint4*>(qkv_b + (size_t)jR * p.qkv_stride + (p.hq + 2 * p.hkv) * D +
                                               ((hp * 2 + hR) * G + qR) * D + 8 * c8);
      }
    }
  };
  if (!p.pdl) qkv_loads();
  // ---- key ranges
  const int W1 = p.window > 0 ? p.window - 1 : (1 << 30);   // full layers: no window edge
  const int lo = max(0, seq - W1), end = seq + QL, N = end - lo;
  const int Q = S * KG;
  // CLU: pieces of the old keys only, the last rank also takes the remainder and the block's new rows
  const int piece = CLU ? ((((N - QL) + Q - 1) / Q) + 15) & ~15 : (((N + Q - 1) / Q) + 15) & ~15;
  int pa[KG], pe[KG];
#pragma unroll
  for (int k = 0; k < KG; ++k) {
    pa[k] = min(lo + (s * KG + k) * piece, end);
    pe[k] = (CLU && s * KG + k == Q - 1) ? end : min(pa[k] + piece, end);
  }
  int nsteps = 0;
#pragma unroll
  for (int k = 0; k < KG; ++k) nsteps = max(nsteps, (pe[k] - pa[k] + BK - 1) / BK);
  // ---- page indices (trip 2). Item i = tid + NT k (k < 2): piece i >> 9, key slot (i >> 3) & 63, chunk i & 7
  const int pshift = p.pshift, pmask = (1 << pshift) - 1;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  // gather items: WG (h, kg) copies its own head's 64-B halves of piece kg (the WGs never wait for each other):
  // item k < 2 of thread tw = tid & 127: key slot (tw + 128 k) >> 2, 16-B chunk 4 h + (tw & 3)
  // (DEC = false: the CTA copies whole 128-B rows, item i = tid + NT k: piece i >> 9, slot
  // (i >> 3) & 63, chunk i & 7, and the WGs meet at a CTA barrier per step)
  const int tw = tid & 127;
  int pg[NST][2];
#pragma unroll
  for (int st = 0; st < NST; ++st)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = tid + NT * k, kgi = DEC ? kg : i >> 9;
      const int pos = pa[kgi] + st * BK + (DEC ? (tw + 128 * k) >> 2 : (i >> 3) & 63);
      pg[st][k] = (pos < min(pe[kgi], seq)) ? __ldg(pt + (pos >> pshift)) : -1;
    }
  // RoPE table under trip 2
  for (int e = tid; e < QL * 32; e += NT)
    cs[e] = sincos_ang((float)(seq + (e >> 5)) * p.inv_freq[e & 31]);
  // ---- the gathers (trip 3): one commit group per step (every thread commits one per issued step)
  auto issue_step = [&](int st, const int (&pgs)[2]) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (pgs[k] >= 0) {
        const int i = tid + NT * k, kgi = DEC ? kg : i >> 9;
        const int slot = DEC ? (tw + 128 * k) >> 2 : (i >> 3) & 63, ch = DEC ? 4 * h + (tw & 3) : i & 7;
        const int pos = pa[kgi] + st * BK + slot;
        const size_t off = (size_t)(((uint32_t)pgs[k] << pshift) | (uint32_t)(pos & pmask)) * rs + hp * 2 * D + ch * 16;
        const int o = kgi * LY::LAND + (RING ? st % LY::NSL : st) * STEPB + swz(slot, ch);
        cp16(sb + o, p.k_cache + off);
        cp16(sb + LY::OFF_V + o, p.v_cache + off);
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int st = 0; st < LY::NSL; ++st)
    if (st < nsteps) issue_step(st, pg[st]);
  int issued = min(nsteps, LY::NSL);
  stamp(p, 1);
  if (p.pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    qkv_loads();
  }
  // finalize(st): once step st is issued (its slot free), the slot rows the gather never writes: the rows past a
  // piece's end (zero: V^T must be finite) and the block's new rows (from the stash) of every piece ending at st
  uint8_t* stash = sm + LY::OFF_NEW;   // [token][K 128 B (both heads) | V 128 B]
  auto finalize = [&](int st) {
#pragma unroll
    for (int k = 0; k < KG; ++k) {
      const int n = pe[k] - pa[k];
      if (n <= 0 || st * BK >= n) continue;
      uint8_t* kslot = sm + k * LY::LAND + (RING ? st % LY::NSL : st) * STEPB;
      const int r0z = n & (BK - 1);
      if (r0z && (n - 1) / BK == st)   // the piece's last step: rows past its end
        for (int e = tid; e < (BK - r0z) * 16; e += NT) {   // 16 x 16 B per row: K 8 chunks, V 8 chunks
          const int r = r0z + (e >> 4), c = e & 15;
          *reinterpret_cast<uint4*>(kslot + (c >> 3) * LY::OFF_V + r * ROWB + (c & 7) * 16) = make_uint4(0, 0, 0, 0);
        }
      for (int e = tid; e < QL * 16; e += NT) {   // new rows of this step: token e / 16, K / V (e / 8) & 1, chunk e & 7
        const int jn = e >> 4, isv = (e >> 3) & 1, c = e & 7, pos = seq + jn;
        const int sl = pos - pa[k];
        if (pos < pe[k] && sl >= st * BK && sl < st * BK + BK) {
          *reinterpret_cast<uint4*>(kslot + isv * LY::OFF_V + swz(sl & (BK - 1), c)) =
              *reinterpret_cast<const uint4*>(stash + jn * 256 + isv * 128 + c * 16);
        }
      }
    }
  };
  if (!RING) {   // zero the landing rows past each piece's end up to its last step's end (V^T must be finite)
#pragma unroll
    for (int k = 0; k < KG; ++k) {
      const int n = pe[k] - pa[k], n64 = (n + BK - 1) & ~(BK - 1);
      for (int e = tid; e < (n64 - n) * 16; e += NT) {   // 16 x 16 B per row: K 8 chunks, V 8 chunks
        const int r = n + (e >> 4), c = e & 15;
        *reinterpret_cast<uint4*>(sm + (c >> 3) * LY::OFF_V + k * LY::LAND + r * ROWB + (c & 7) * 16) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  // V^T ones / zero rows (64 .. 71) of this WG's two buffers: row 64 = ones (E4M3 1.0 = 0x38), 65 .. 71 = 0
  {
    uint8_t* vt = sm + LY::OFF_VT + wg * 2 * VTB;
    const int tw = tid & 127;
    for (int e = tw; e < 2 * 4 * 8; e += 128) {   // [buffer][key group][row 64 + r]: 16 B each
      const int bf = e >> 5, kgp = (e >> 3) & 3, r = e & 7;
      *reinterpret_cast<uint4*>(vt + bf * VTB + (8 * 4 + kgp) * 128 + r * 16) =
          r == 0 ? make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u) : make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();   // RoPE table ready
  // ---- new rows: RMSNorm + RoPE on k, both / scale -> E4M3, to the cache and into the owning piece's landing rows
#pragma unroll
  for (int i = 0; i < NTASK; ++i) {
    const int tau = warp + NW * i;
    if (tau >= 2 * QL) continue;
    const int jn = tau >> 1, hl = tau & 1, pos = seq + jn;
    int kgi = -1;
#pragma unroll
    for (int k = 0; k < KG; ++k)
      if (pos >= pa[k] && pos < pe[k]) kgi = k;
    if (kgi >= 0) {
      const float2 kf = bf2f(nkr[i]), vf = bf2f(nvr[i]);
      float ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      float x0 = kf.x * rn, x1 = kf.y * rn;
      const float2 c = cs[jn * 32 + lane];
      const float y0 = x0 * c.x - x1 * c.y;
      x1 = x0 * c.y + x1 * c.x;
      x0 = y0;
      const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
      const uint16_t k8 = e4m3x2(x0 * ik, x1 * ik), v8 = e4m3x2(vf.x * iv, vf.y * iv);
      const int64_t loc = p.cache_loc[b * QL + jn];
      const size_t off = (size_t)loc * rs + (hp * 2 + hl) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(p.k_cache + off) = k8;
      *reinterpret_cast<uint16_t*>(p.v_cache + off) = v8;
      if (RING) {
        *reinterpret_cast<uint16_t*>(stash + jn * 256 + hl * 64 + 2 * lane) = k8;
        *reinterpret_cast<uint16_t*>(stash + jn * 256 + 128 + hl * 64 + 2 * lane) = v8;
      } else {   // whole pieces resident: straight into the step's landing rows
        const int sl = pos - pa[kgi], byte = hl * 64 + 2 * lane;
        const int o = kgi * LY::LAND + (sl >> 6) * STEPB + swz(sl & 63, byte >> 4) + (byte & 15);
        *reinterpret_cast<uint16_t*>(sm + o) = k8;
        *reinterpret_cast<uint16_t*>(sm + LY::OFF_V + o) = v8;
      }
    }
  }
  if (RING) {
    __syncthreads();   // the stash is complete
    for (int st = 0; st < issued; ++st) finalize(st);
  }
  if (DEC) {   // (otherwise the first step's CTA barrier does it)
    fence_async();
    __syncthreads();   // new rows, zero rows, V^T ones rows: written and fenced for the async proxy
  }
  // ---- Q (E4M3, unit scale): A fragments, k-step ks: a0 row g dims 32ks + 4t.., a1 row g+8, a2 row g dims +16, a3
  uint32_t qa[8];
  {
    float x[2][16];   // [row][4 c + e]: dim 16 c + 4 t + e
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float ss = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 f0 = bf2f(qr[r][c].x), f1 = bf2f(qr[r][c].y);
        x[r][4 * c] = f0.x; x[r][4 * c + 1] = f0.y; x[r][4 * c + 2] = f1.x; x[r][4 * c + 3] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      const int jt = r == 0 ? j0 : j1;
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 2; ++e) {   // pair (dims 16c + 4t + 2e, +1) = rotation pair 8c + 2t + e
          const float2 cc = cs[jt * 32 + 8 * c + 2 * t + e];
          const float a = x[r][4 * c + 2 * e] * rn, bq = x[r][4 * c + 2 * e + 1] * rn;
          x[r][4 * c + 2 * e] = a * cc.x - bq * cc.y;
          x[r][4 * c + 2 * e + 1] = a * cc.y + bq * cc.x;
        }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[4 * ks + 0] = e4m3x4_f(x[0][8 * ks], x[0][8 * ks + 1], x[0][8 * ks + 2], x[0][8 * ks + 3]);
      qa[4 * ks + 1] = e4m3x4_f(x[1][8 * ks], x[1][8 * ks + 1], x[1][8 * ks + 2], x[1][8 * ks + 3]);
      qa[4 * ks + 2] = e4m3x4_f(x[0][8 * ks + 4], x[0][8 * ks + 5], x[0][8 * ks + 6], x[0][8 * ks + 7]);
      qa[4 * ks + 3] = e4m3x4_f(x[1][8 * ks + 4], x[1][8 * ks + 5], x[1][8 * ks + 6], x[1][8 * ks + 7]);
    }
  }
  // ---- main loop
  const float c = p.sscale * kscale;                 // score -> exp2 units
  const float s19 = c * 0x1p-19f;
  float O[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) O[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY;
  const int a = pa[kg], e = pe[kg];
  const int lw0 = seq + j0 - W1 + (SV_MUT == 3), lw1 = seq + j1 - W1 + (SV_MUT == 3);   // window lower bounds
  const int hi0 = seq + j0 - (SV_MUT == 2), hi1 = seq + j1 - (SV_MUT == 2);              // causal upper bounds
  const uint32_t kland = sb + kg * LY::LAND, vland = sb + LY::OFF_V + kg * LY::LAND;
  const uint32_t vtb = sb + LY::OFF_VT + wg * 2 * VTB;
  const uint64_t dq0 = gdesc_sw(kland) + 4 * h;
  long long pc_b = 0, pc_q = 0, pc_s = 0, pc_v = 0, pc_t = 0;
#define SVP(acc) do { if (SV_PROF) { const long long _n = clock64(); acc += _n - pc_t; pc_t = _n; } } while (0)
  const int nw = DEC ? (e - a + BK - 1) / BK : nsteps;   // DEC: this WG's steps (it waits for its own copies only)
  constexpr bool PAIRL = SV_PAIR && RING == 0 && MINB == 1 && KG == 1 && !CLU;
  constexpr bool LAZY = DEC || SV_LAZY_ALL;
  constexpr float TAU = LAZY ? TAU_LAZY : 0.f;
  constexpr uint32_t PATV = LAZY ? PAT_LAZY : PAT_EXACT;
  // V of step st (this WG's head) -> V^T buffer st & 1: warp wi transposes keys 16 wi .. 16 wi + 15
  auto vt_step = [&](int st) {
    const uint32_t vsrc = vland + (RING ? st % LY::NSL : st) * STEPB, vt = vtb + (st & 1) * VTB;
    uint32_t r[2][4];
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      const int key = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
      const int chunk = 4 * h + 2 * x + (lane >> 4);
      ldsm_x4_t(vsrc + swz(key, chunk), r[x][0], r[x][1], r[x][2], r[x][3]);
    }
    if (SV_VTDELAY > 0 && wi == 3) {
      const unsigned long long t0 = gtimer();
      while (gtimer() - t0 < (unsigned long long)SV_VTDELAY) {}
    }
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      const int mi = lane >> 3, n = 32 * x + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
      stsm_x4(vt + ((n >> 3) * 4 + wi) * 128 + (n & 7) * 16, __byte_perm(r[x][0], r[x][1], 0x6420),
              __byte_perm(r[x][0], r[x][1], 0x7531), __byte_perm(r[x][2], r[x][3], 0x6420),
              __byte_perm(r[x][2], r[x][3], 0x7531));
    }
  };
  // masks of one step: the window's left edge, the block's causal edge, the piece end (key 8 j + 2 t + (ee & 1))
  auto mask_step = [&](float (&Sx)[32], int k0, int nk) {
    if (nk < BK || k0 < seq + (QL - 1) - W1 || k0 + BK > seq) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int ee = 0; ee < 4; ++ee) {
          const int kk = 8 * j + 2 * t + (ee & 1), pos = k0 + kk;
          const bool keep = kk < nk && ((ee & 2) ? (pos >= lw1 && pos <= hi1) : (pos >= lw0 && pos <= hi0));
          if (!keep) Sx[4 * j + ee] = -INFINITY;
        }
    }
  };
  auto carriers = [&](const float (&Sx)[32], uint32_t (&P)[8]) {
    const float cs0 = (K0 - (m0 == -INFINITY ? 0.f : m0)) * 0x1p-19f;
    const float cs1 = (K0 - (m1 == -INFINITY ? 0.f : m1)) * 0x1p-19f;
    uint32_t W[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      W[2 * j] = f2h2_relu(fmaf(Sx[4 * j + 1], s19, cs0), fmaf(Sx[4 * j], s19, cs0)) * 32u + PATV;
      W[2 * j + 1] = f2h2_relu(fmaf(Sx[4 * j + 3], s19, cs1), fmaf(Sx[4 * j + 2], s19, cs1)) * 32u + PATV;
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      P[4 * kk + 0] = e4m3x4_h(W[8 * kk + 0], W[8 * kk + 2]);
      P[4 * kk + 1] = e4m3x4_h(W[8 * kk + 1], W[8 * kk + 3]);
      P[4 * kk + 2] = e4m3x4_h(W[8 * kk + 4], W[8 * kk + 6]);
      P[4 * kk + 3] = e4m3x4_h(W[8 * kk + 5], W[8 * kk + 7]);
    }
  };
  if constexpr (PAIRL) {
    // two 64-key steps per iteration: one barrier, QK(st) and QK(st + 1) back to back, one max / rescale round over
    // the 128 keys, PV(st) and PV(st + 1) back to back (V^T buffers 0 / 1)
    for (int st = 0; st < nw; st += 2) {
      const bool two = st + 1 < nw;
      cp_wait_dyn(issued - 1 - (two ? st + 1 : st));
      fence_async();
      if (DEC) nbar(1 + wg, 128); else __syncthreads();
      if (st == 0) stamp(p, 2);
      const int k0a = a + st * BK, nka = min(BK, e - k0a);
      const int k0b = k0a + BK, nkb = two ? min(BK, e - k0b) : 0;
      if (!DEC && nka <= 0) continue;   // WG-uniform
      const bool hasb = nkb > 0;        // WG-uniform
      float Sa[32], Sb[32];
      wg_fence();
      wg_qk(Sa, qa, dq0 + (uint64_t)(((RING ? st % LY::NSL : st) * STEPB) >> 4));
      if (hasb) wg_qk(Sb, qa, dq0 + (uint64_t)(((RING ? (st + 1) % LY::NSL : st + 1) * STEPB) >> 4));
      vt_step(st);
      if (hasb) vt_step(st + 1);
      if (SV_MUT != 6) fence_async();
      wg_wait<0>();
      if (SV_MUT != 6) nbar(1 + wg, 128);
      if (!hasb) {
#pragma unroll
        for (int i = 0; i < 32; ++i) Sb[i] = -INFINITY;
      }
      mask_step(Sa, k0a, nka);
      if (hasb) mask_step(Sb, k0b, nkb);
      float x0 = fmaxf(fmaxf(Sa[0], Sa[1]), fmaxf(Sb[0], Sb[1])), x1 = fmaxf(fmaxf(Sa[2], Sa[3]), fmaxf(Sb[2], Sb[3]));
#pragma unroll
      for (int j = 1; j < 8; ++j) {
        x0 = fmaxf(x0, fmaxf(fmaxf(Sa[4 * j], Sa[4 * j + 1]), fmaxf(Sb[4 * j], Sb[4 * j + 1])));
        x1 = fmaxf(x1, fmaxf(fmaxf(Sa[4 * j + 2], Sa[4 * j + 3]), fmaxf(Sb[4 * j + 2], Sb[4 * j + 3])));
      }
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
      const float b0 = x0 * c, b1 = x1 * c;
      const float n0 = b0 > m0 + TAU ? b0 : m0, n1 = b1 > m1 + TAU ? b1 : m1;
      if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
        const float a0 = (m0 == -INFINITY) ? 1.f : ex2(m0 - n0), a1 = (m1 == -INFINITY) ? 1.f : ex2(m1 - n1);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
          O[4 * j] *= a0; O[4 * j + 1] *= a0;
          O[4 * j + 2] *= a1; O[4 * j + 3] *= a1;
        }
        m0 = n0; m1 = n1;
      }
      uint32_t Pa[8], Pb[8];
      carriers(Sa, Pa);
      if (hasb) carriers(Sb, Pb);
      wg_fence();
      wg_pv(O, Pa, gdesc_vt(vtb));
      if (hasb) wg_pv(O, Pb, gdesc_vt(vtb + VTB));
      wg_wait<0>();
    }
  } else {
  for (int st = 0; st < nw; ++st) {
    if (SV_PROF) pc_t = clock64();
    cp_wait_dyn(issued - 1 - st);
    fence_async();
    if (DEC) nbar(1 + wg, 128); else __syncthreads();
    SVP(pc_b);
    if (st == 0) stamp(p, 2);
    if (RING && st >= 1 && issued < nsteps) {   // slot of step st - 1 is free (every warp is past it): refill
      int pgx[2];
#pragma unroll
      for (int x = 0; x < NST; ++x)
        if (x == issued) { pgx[0] = pg[x][0]; pgx[1] = pg[x][1]; }
      issue_step(issued, pgx);
      finalize(issued);
      ++issued;
    }
    const int k0 = a + st * BK, nk = min(BK, e - k0);
    if (!DEC && nk <= 0) continue;   // WG-uniform
    float Sv[32];
    uint32_t S16[16];
    wg_fence();
    if (SV_F16S) wg_qk16(S16, qa, dq0 + (uint64_t)(((RING ? st % LY::NSL : st) * STEPB) >> 4));
    else wg_qk(Sv, qa, dq0 + (uint64_t)(((RING ? st % LY::NSL : st) * STEPB) >> 4));
    {   // V^T of this step (this WG's head): warp wi transposes keys 16 wi .. 16 wi + 15
      const uint32_t vsrc = vland + (RING ? st % LY::NSL : st) * STEPB, vt = vtb + (st & 1) * VTB;
      uint32_t r[2][4];
#pragma unroll
      for (int x = 0; x < 2; ++x) {   // x = dim half (32 dims)
        const int key = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
        const int chunk = 4 * h + 2 * x + (lane >> 4);
        ldsm_x4_t(vsrc + swz(key, chunk), r[x][0], r[x][1], r[x][2], r[x][3]);
      }
      if (SV_VTDELAY > 0 && wi == 3) {
        const unsigned long long t0 = gtimer();
        while (gtimer() - t0 < (unsigned long long)SV_VTDELAY) {}
      }
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int mi = lane >> 3, n = 32 * x + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
        stsm_x4(vt + ((n >> 3) * 4 + wi) * 128 + (n & 7) * 16, __byte_perm(r[x][0], r[x][1], 0x6420),
                __byte_perm(r[x][0], r[x][1], 0x7531), __byte_perm(r[x][2], r[x][3], 0x6420),
                __byte_perm(r[x][2], r[x][3], 0x7531));
      }
      if (SV_MUT != 6) fence_async();
    }
    wg_wait<0>();
    if (SV_MUT != 6) nbar(1 + wg, 128);
    SVP(pc_q);
    if (SV_F16S) {   // f16 path: masked pairs -> -inf (0xFC00), row max on packed pairs
      const bool edge16 = nk < BK || k0 < seq + (QL - 1) - W1 || k0 + BK > seq;
      if (edge16) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int kk = 8 * j + 2 * t, pos = k0 + kk;
            const int lw = r ? lw1 : lw0, hi = r ? hi1 : hi0;
            const bool k0k = kk < nk && pos >= lw && pos <= hi, k1k = kk + 1 < nk && pos + 1 >= lw && pos + 1 <= hi;
            const uint32_t keep = (k0k ? 0x0000FFFFu : 0u) | (k1k ? 0xFFFF0000u : 0u);
            S16[2 * j + r] = (S16[2 * j + r] & keep) | (0xFC00FC00u & ~keep);
          }
      }
    }
    // masks: the window's left edge, the block's causal edge, the piece end (element (j, e): key 8 j + 2 t + (e & 1))
    const bool edge = !SV_F16S && (nk < BK || k0 < seq + (QL - 1) - W1 || k0 + BK > seq);
    if (edge) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int ee = 0; ee < 4; ++ee) {
          const int kk = 8 * j + 2 * t + (ee & 1), pos = k0 + kk;
          const bool keep = kk < nk && ((ee & 2) ? (pos >= lw1 && pos <= hi1) : (pos >= lw0 && pos <= hi0));
          if (!keep) Sv[4 * j + ee] = -INFINITY;
        }
    }
    // exact running max (exp2 units)
    float x0, x1;
    if (SV_F16S) {
      uint32_t y0 = hmax2u(hmax2u(hmax2u(S16[0], S16[2]), hmax2u(S16[4], S16[6])), hmax2u(hmax2u(S16[8], S16[10]), hmax2u(S16[12], S16[14])));
      uint32_t y1 = hmax2u(hmax2u(hmax2u(S16[1], S16[3]), hmax2u(S16[5], S16[7])), hmax2u(hmax2u(S16[9], S16[11]), hmax2u(S16[13], S16[15])));
      x0 = hmax_f(y0); x1 = hmax_f(y1);
    } else {
      x0 = fmaxf(Sv[0], Sv[1]); x1 = fmaxf(Sv[2], Sv[3]);
#pragma unroll
      for (int j = 1; j < 8; ++j) {
        x0 = fmaxf(x0, fmaxf(Sv[4 * j], Sv[4 * j + 1]));
        x1 = fmaxf(x1, fmaxf(Sv[4 * j + 2], Sv[4 * j + 3]));
      }
    }
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
    const float b0 = x0 * c, b1 = x1 * c;
    constexpr bool LAZY = DEC || SV_LAZY_ALL;
    constexpr float TAU = LAZY ? TAU_LAZY : 0.f;   // lazy max (full-layer pieces; SV_LAZY_ALL: every plan)
    const float n0 = b0 > m0 + TAU ? b0 : m0, n1 = b1 > m1 + TAU ? b1 : m1;
    if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
      const float a0 = (m0 == -INFINITY) ? 1.f : ex2(m0 - n0), a1 = (m1 == -INFINITY) ? 1.f : ex2(m1 - n1);
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        O[4 * j] *= a0; O[4 * j + 1] *= a0;
        O[4 * j + 2] *= a1; O[4 * j + 3] *= a1;
      }
      m0 = n0; m1 = n1;
    }
    // carriers -> E4M3 P in the PV A-fragment order (k-step kk: keys 32 kk .. 32 kk + 31)
    uint32_t P[8];
    {
      const float cs0 = (K0 - (m0 == -INFINITY ? 0.f : m0)) * 0x1p-19f;
      const float cs1 = (K0 - (m1 == -INFINITY ? 0.f : m1)) * 0x1p-19f;
      uint32_t W[16];
      if (SV_F16S) {   // z = relu(c S + K0 - m) in f16, then x 2^-19 (f16 subnormal 0x0020): pattern ~ 32 (z + K0 - m)
        const uint32_t ch2 = h2splat(c), z0 = h2splat(cs0 * 0x1p19f), z1 = h2splat(cs1 * 0x1p19f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          W[2 * j] = hmul2_u(hfma2_relu_u(S16[2 * j], ch2, z0), 0x00200020u) * 32u + ((DEC || SV_LAZY_ALL) ? PAT_LAZY : PAT_EXACT);
          W[2 * j + 1] = hmul2_u(hfma2_relu_u(S16[2 * j + 1], ch2, z1), 0x00200020u) * 32u + ((DEC || SV_LAZY_ALL) ? PAT_LAZY : PAT_EXACT);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          W[2 * j] = f2h2_relu(fmaf(Sv[4 * j + 1], s19, cs0), fmaf(Sv[4 * j], s19, cs0)) * 32u + ((DEC || SV_LAZY_ALL) ? PAT_LAZY : PAT_EXACT);
          W[2 * j + 1] = f2h2_relu(fmaf(Sv[4 * j + 3], s19, cs1), fmaf(Sv[4 * j + 2], s19, cs1)) * 32u + ((DEC || SV_LAZY_ALL) ? PAT_LAZY : PAT_EXACT);
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        P[4 * kk + 0] = e4m3x4_h(W[8 * kk + 0], W[8 * kk + 2]);
        P[4 * kk + 1] = e4m3x4_h(W[8 * kk + 1], W[8 * kk + 3]);
        P[4 * kk + 2] = e4m3x4_h(W[8 * kk + 4], W[8 * kk + 6]);
        P[4 * kk + 3] = e4m3x4_h(W[8 * kk + 5], W[8 * kk + 7]);
      }
    }
    SVP(pc_s);
    wg_fence();
    wg_pv(O, P, gdesc_vt(vtb + (st & 1) * VTB));
    wg_wait<0>();
    SVP(pc_v);
  }
  }
  if (SV_PROF && p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + 11] = pc_b; p.probe[c * 16 + 12] = pc_q; p.probe[c * 16 + 13] = pc_s; p.probe[c * 16 + 14] = pc_v;
  }
  stamp(p, 3);
  cstamp(p, 11);
  // row sums: the ones column (O[32] row g, O[34] row g + 8) of lane t = 0
  float l0 = __shfl_sync(0xffffffffu, O[32], lane & ~3), l1 = __shfl_sync(0xffffffffu, O[34], lane & ~3);
  cstamp(p, 12);
  if (m0 == -INFINITY) m0 = -1e30f;
  if (m1 == -INFINITY) m1 = -1e30f;
  // ---- key groups -> one CTA partial (smem; aliases the landing rows once every warp is past the loop)
  if (KG > 1) {
    __syncthreads();
    float* xm = reinterpret_cast<float*>(sm);
    if (kg == 1) {
      float* d = xm + ((warp - 8) * 32 + lane) * 40;
#pragma unroll
      for (int j = 0; j < 8; ++j) *reinterpret_cast<float4*>(d + 4 * j) = make_float4(O[4 * j], O[4 * j + 1], O[4 * j + 2], O[4 * j + 3]);
      *reinterpret_cast<float4*>(d + 32) = make_float4(m0, m1, l0, l1);
    }
    __syncthreads();
    if (kg == 0) {
      const float* d = xm + (warp * 32 + lane) * 40;
      const float4 ml = *reinterpret_cast<const float4*>(d + 32);
      const float n0 = fmaxf(m0, ml.x), n1 = fmaxf(m1, ml.y);
      const float a0 = ex2(m0 - n0), b0 = ex2(ml.x - n0), a1 = ex2(m1 - n1), b1 = ex2(ml.y - n1);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float4 v = *reinterpret_cast<const float4*>(d + 4 * j);
        O[4 * j] = O[4 * j] * a0 + v.x * b0; O[4 * j + 1] = O[4 * j + 1] * a0 + v.y * b0;
        O[4 * j + 2] = O[4 * j + 2] * a1 + v.z * b1; O[4 * j + 3] = O[4 * j + 3] * a1 + v.w * b1;
      }
      l0 = l0 * a0 + ml.z * b0; l1 = l1 * a1 + ml.w * b1;
      m0 = n0; m1 = n1;
    }
  }
  if constexpr (CLU) {
    // ---- cluster merge: every rank stages its partial (f16 O / l rows in its WGs' V^T regions, (m, l) in the
    // dead RoPE table), one cluster barrier (release / acquire), rank s pulls rows [s RPS, ...) of all S ranks over
    // DSMEM and merges them (fixed order), a second barrier keeps every rank's smem alive until all pulls are done
    float2* mls = reinterpret_cast<float2*>(sm + LY::OFF_CS);   // [128] (m, l)
    {
      uint8_t* stg = sm + LY::OFF_VT + wg * 2 * VTB + wi * 2048;   // 16 rows x 128 B (row r: chunk j at j ^ (r & 7))
      const float i0 = l0 > 0.f ? 1.0f / l0 : 0.f, i1 = l1 > 0.f ? 1.0f / l1 : 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<__half2*>(stg + g * 128 + ((j ^ (g & 7)) << 4) + 4 * t) = __floats2half2_rn(O[4 * j] * i0, O[4 * j + 1] * i0);
        *reinterpret_cast<__half2*>(stg + (g + 8) * 128 + ((j ^ (g & 7)) << 4) + 4 * t) = __floats2half2_rn(O[4 * j + 2] * i1, O[4 * j + 3] * i1);
      }
      if (t == 0) {
        mls[h * 64 + 16 * wi + g] = make_float2(m0, l0);
        mls[h * 64 + 16 * wi + g + 8] = make_float2(m1, l1);
      }
    }
    stamp(p, 4);
    if (SV_MUT != 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    stamp(p, 6);
    const int nsrc = SV_MUT == 5 ? S - 1 : S;
    {
      const int slot = tid, it = slot / lpi, sub = slot % lpi;
      const bool act = it < nitems;
      const int R = r0 + (act ? (it >> 3) : 0), c8 = it & 7;
      const int hR = R >> 6, wR = (R >> 4) & 3, rR = R & 15;
      const uint32_t orow = su32(sm + LY::OFF_VT + hR * 2 * VTB + wR * 2048 + rR * 128 + ((c8 ^ (rR & 7)) << 4));
      const uint32_t oml = su32(mls + R);
      float2 ml[4];
      uint4 vh[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {   // sources q = sub + lpi k (S <= 16, lpi = 4)
        const int q = min(sub + lpi * k, nsrc - 1);
        ml[k] = ld_dsmem_f2(mapa(oml, q));
        vh[k] = ld_dsmem_v4(mapa(orow, q));
      }
      float M = -1e30f;
#pragma unroll
      for (int k = 0; k < 4; ++k) M = fmaxf(M, (sub + lpi * k < nsrc) ? ml[k].x : -1e30f);
      for (int o = 1; o < lpi; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
      float Ls = 0.f, Oa[8];
#pragma unroll
      for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float w = (sub + lpi * k < nsrc) ? ex2(ml[k].x - M) * ml[k].y : 0.f;
        Ls += w;
        const __half2* hv = reinterpret_cast<const __half2*>(&vh[k]);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const float2 f = __half22float2(hv[d]);
          Oa[2 * d] += f.x * w; Oa[2 * d + 1] += f.y * w;
        }
      }
      for (int o = 1; o < lpi; o <<= 1) {
        Ls += __shfl_xor_sync(0xffffffffu, Ls, o);
#pragma unroll
        for (int d = 0; d < 8; ++d) Oa[d] += __shfl_xor_sync(0xffffffffu, Oa[d], o);
      }
      const float inv = act ? __fdividef(vscale, Ls) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int d = 0; d < 8; ++d) { Oa[d] *= inv; ss += Oa[d] * Oa[d]; }
      for (int o = lpi; o < 8 * lpi; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (act && sub == 0) {
        const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
        const int jR = (R >> 3) & 7, qR = R & 7;
        const int col = ((hp * 2 + hR) * G + qR) * D + 8 * c8;
        const uint32_t* gw = reinterpret_cast<const uint32_t*>(&graw);
        uint4 ov;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 gg = bf2f(gw[k]);
          __nv_bfloat162 ob = __floats2bfloat162_rn(Oa[2 * k] * r / (1.0f + __expf(-gg.x)), Oa[2 * k + 1] * r / (1.0f + __expf(-gg.y)));
          ow[k] = *reinterpret_cast<uint32_t*>(&ob);
        }
        *reinterpret_cast<uint4*>(p.out + (size_t)(b * QL + jR) * (p.hq * D) + col) = ov;
      }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
    stamp(p, 9);
    return;
  }
  // ---- publish (f16 O / l, fp32 m and l): Oh [unit][R][S][64 f16], ML [unit][R][S] float2, R = h 64 + 16 wi + g
  // (+8). Each warp stages its 16 rows in its WG's (idle) V^T region, then writes whole 128-B lines.
  const int unit = b * gridDim.y + hp;
  __half* Oh = reinterpret_cast<__half*>(p.ws) + (size_t)unit * ROWS * S * D;
  float2* ML = reinterpret_cast<float2*>(p.ws + (size_t)gridDim.z * gridDim.y * ROWS * S * (D / 2)) + (size_t)unit * ROWS * S;
  if (SV_DELAY > 0 && s == S - 1) {
    const unsigned long long t0 = gtimer();
    while (gtimer() - t0 < (unsigned long long)SV_DELAY) {}
  }
  if (kg == 0) {
    uint8_t* stg = sm + LY::OFF_VT + wg * 2 * VTB + wi * 2048;   // 16 rows x 128 B
    const float i0 = l0 > 0.f ? 1.0f / l0 : 0.f, i1 = l1 > 0.f ? 1.0f / l1 : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // row g / g + 8, dims 8 j + 2 t, +1; 16-B chunk j swizzled by the row
      *reinterpret_cast<__half2*>(stg + g * 128 + ((j ^ (g & 7)) << 4) + 4 * t) = __floats2half2_rn(O[4 * j] * i0, O[4 * j + 1] * i0);
      *reinterpret_cast<__half2*>(stg + (g + 8) * 128 + ((j ^ (g & 7)) << 4) + 4 * t) = __floats2half2_rn(O[4 * j + 2] * i1, O[4 * j + 3] * i1);
    }
    __syncwarp();
    const int Rw = h * 64 + 16 * wi;
#pragma unroll
    for (int k = 0; k < 4; ++k) {   // chunk e = lane + 32 k: row e / 8, chunk e % 8
      const int e = lane + 32 * k, r = e >> 3, c = e & 7;
      const uint4 v = *reinterpret_cast<const uint4*>(stg + r * 128 + ((c ^ (r & 7)) << 4));
      stp(reinterpret_cast<uint4*>(Oh + ((size_t)(Rw + r) * S + s) * D + 8 * c), v);
    }
    if (t == 0) {
      stp(ML + (size_t)(Rw + g) * S + s, make_float2(m0, l0));
      stp(ML + (size_t)(Rw + g + 8) * S + s, make_float2(m1, l1));
    }
  }
  cstamp(p, 13);
  stamp(p, 4);
  __syncthreads();
  cstamp(p, 14);
  stamp(p, 10);
  if (tid == 0) {   // release this CTA's partial, wait for the unit's S partials, count out (the last resets)
    int* tk = p.tickets + unit;
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(tk) : "memory");
    stamp(p, 5);
    if (SV_MUT != 1) {
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(tk) : "memory");
      } while (v < S);
    }
    const int prev = atomicAdd(tk, 1);
    if (prev == 2 * S - 1 && SV_MUT != 4) atomicExch(tk, 0);
  }
  __syncthreads();
  stamp(p, 6);
  if constexpr (DEC) {
    // ---- wide merge (S >= ROWS: one row R = s per CTA): warp w, lane (sub = lane >> 3, c8 = lane & 7) takes sources
    // q = 4 w + sub + 32 k; max and sums reduce over sub (shuffles), then over the 8 warps through smem (fixed order)
    float* xs = reinterpret_cast<float*>(sm);   // the landing rows are dead: [16] maxes, [8 warps][8 c8][10]
    const int R = s, sub = lane >> 3, c8 = lane & 7, nsrc = SV_MUT == 5 ? S - 1 : S;
    if (R < ROWS) {
      float2 ml[5];
      uint4 vh[5];
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int q = min(4 * warp + sub + 32 * k, nsrc - 1);
        ml[k] = ldp(ML + (size_t)R * S + q);
        vh[k] = ldp(reinterpret_cast<const uint4*>(Oh + ((size_t)R * S + q) * D + 8 * c8));
      }
      float M = -1e30f;
#pragma unroll
      for (int k = 0; k < 5; ++k) M = fmaxf(M, ml[k].x);
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
      if (lane == 0) xs[warp] = M;
      __syncthreads();
#pragma unroll
      for (int w = 0; w < 8; ++w) M = fmaxf(M, xs[w]);
      float Ls = 0.f, Oa[8];
#pragma unroll
      for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const float w = (4 * warp + sub + 32 * k < nsrc) ? ex2(ml[k].x - M) * ml[k].y : 0.f;
        Ls += w;
        const __half2* hv = reinterpret_cast<const __half2*>(&vh[k]);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const float2 f = __half22float2(hv[d]);
          Oa[2 * d] += f.x * w; Oa[2 * d + 1] += f.y * w;
        }
      }
#pragma unroll
      for (int o = 8; o < 32; o <<= 1) {
        Ls += __shfl_xor_sync(0xffffffffu, Ls, o);
#pragma unroll
        for (int d = 0; d < 8; ++d) Oa[d] += __shfl_xor_sync(0xffffffffu, Oa[d], o);
      }
      float* xw = xs + 16 + (warp * 8 + c8) * 10;
      if (sub == 0) {
#pragma unroll
        for (int d = 0; d < 8; ++d) xw[d] = Oa[d];
        xw[8] = Ls;
      }
      __syncthreads();
      if (warp == 0) {
        Ls = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const float* xr = xs + 16 + (w * 8 + c8) * 10;
#pragma unroll
          for (int d = 0; d < 8; ++d) Oa[d] += xr[d];
          Ls += xr[8];
        }
        const float inv = __fdividef(vscale, Ls);
        float ss = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) { Oa[d] *= inv; ss += Oa[d] * Oa[d]; }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (lane < 8) {
          const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
          const int hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
          const int col = ((hp * 2 + hR) * G + qR) * D + 8 * c8;
          const uint32_t* gw = reinterpret_cast<const uint32_t*>(&graw);
          uint4 ov;
          uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 gg = bf2f(gw[k]);
            __nv_bfloat162 ob = __floats2bfloat162_rn(Oa[2 * k] * r / (1.0f + __expf(-gg.x)), Oa[2 * k + 1] * r / (1.0f + __expf(-gg.y)));
            ow[k] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (size_t)(b * QL + jR) * (p.hq * D) + col) = ov;
        }
      }
    }
    stamp(p, 9);
    return;
  } else {
  // ---- merge rows [r0, r1): item = (row, dims 8 c8), LPI lanes per item split the sources (q = sub + LPI k):
  // one batch of loads (clamped indices, all in flight), max, weights, sums (fixed order: deterministic)
  const int nsrc = SV_MUT == 5 ? S - 1 : S;
  constexpr int MAXQ = 9;                                // sources per lane (host: S <= MAXQ * lpi)
  for (int base = 0; base < nitems * lpi; base += NT) {   // block-uniform trip count
    const int slot = base + tid, it = slot / lpi, sub = slot % lpi;
    const bool act = it < nitems;
    const int R = r0 + (act ? (it >> 3) : 0), c8 = it & 7;
    float2 ml[MAXQ];
    uint4 vh[MAXQ];
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
      const int q = min(sub + lpi * k, nsrc - 1);
      ml[k] = ldp(ML + (size_t)R * S + q);
      vh[k] = ldp(reinterpret_cast<const uint4*>(Oh + ((size_t)R * S + q) * D + 8 * c8));
    }
    float M = -1e30f;
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) M = fmaxf(M, ml[k].x);
    for (int o = 1; o < lpi; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    stamp(p, 7);
    float Ls = 0.f, Oa[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
      const float w = (sub + lpi * k < nsrc) ? ex2(ml[k].x - M) * ml[k].y : 0.f;   // weight of O / l
      Ls += w;
      const __half2* hv = reinterpret_cast<const __half2*>(&vh[k]);
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 f = __half22float2(hv[d]);
        Oa[2 * d] += f.x * w; Oa[2 * d + 1] += f.y * w;
      }
    }
    for (int o = 1; o < lpi; o <<= 1) {
      Ls += __shfl_xor_sync(0xffffffffu, Ls, o);
#pragma unroll
      for (int d = 0; d < 8; ++d) Oa[d] += __shfl_xor_sync(0xffffffffu, Oa[d], o);
    }
    stamp(p, 8);
    const float inv = act ? __fdividef(vscale, Ls) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) { Oa[d] *= inv; ss += Oa[d] * Oa[d]; }
    for (int o = lpi; o < 8 * lpi; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);   // the row's 8 items
    if (act && sub == 0) {
      const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      const int hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
      const int col = ((hp * 2 + hR) * G + qR) * D + 8 * c8;
      const uint32_t* gw = reinterpret_cast<const uint32_t*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gg = bf2f(gw[k]);
        __nv_bfloat162 ob = __floats2bfloat162_rn(Oa[2 * k] * r / (1.0f + __expf(-gg.x)), Oa[2 * k + 1] * r / (1.0f + __expf(-gg.y)));
        ow[k] = *reinterpret_cast<uint32_t*>(&ob);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)(b * QL + jR) * (p.hq * D) + col) = ov;
    }
  }
  }
  stamp(p, 9);
}

// ---------------------------------------------------------------- host side
struct Plan { int KG, NST, S, MINB, RING; bool DEC, CLU; size_t smem; };
constexpr int NSTS[4] = {1, 2, 5, 10};

inline int piece_of(int window, int S, int KG) {
  const int N = window - 1 + QL, Q = S * KG;
  return (((N + Q - 1) / Q) + 15) & ~15;
}
inline size_t smem_of(int KG, int NST) {
  if (KG == 1) {
    switch (NST) {
      case 1: return Lay<1, 1>::SMEM_ALLOC;
      case 2: return Lay<1, 2>::SMEM_ALLOC;
      case 5: return Lay<1, 5>::SMEM_ALLOC;
      default: return Lay<1, 10>::SMEM_ALLOC;
    }
  }
  return Lay<2, 5>::SMEM_ALLOC;
}
// force: [KG, S] (0 = auto). ok = 0: not supported (caller falls back)
inline int occ_of(int KG, int NST, int MINB);
inline int occ_ring(int minb);
inline bool make_plan(int batch, int hkv, int window, int nsm, int fkg, int fs, Plan& pl, int max_kv = 0, int ring = 0, int dec = 0) {
  if (hkv % 2) return false;
  pl.RING = 0;
  const int units = batch * hkv / 2;
  if (window <= 0) {   // full layers: one request-pair over every SM (wide merge), whole piece resident
    if (units != 1 || max_kv <= 0) return false;
    pl.KG = 1; pl.MINB = 1; pl.DEC = true; pl.CLU = false;
    pl.S = fs > 0 ? fs : nsm;
    if (pl.S < 128) return false;
    const int piece = (((max_kv + pl.S - 1) / pl.S) + 15) & ~15;
    const int nst = (piece + BK - 1) / BK;
    if (nst > 10) return false;
    pl.NST = 10;   // the decoupled, wide-merge instantiation (it walks only the steps its piece has)
    pl.smem = smem_of(1, pl.NST);
    return pl.smem <= 227 * 1024 && (size_t)pl.S <= (size_t)nsm * occ_of(1, pl.NST, 1);
  }
  pl.DEC = false;
  pl.CLU = false;
  if (units <= 4 && fkg <= 0 && (fs <= 0 || fs == 16) && window - 1 <= 16 * 128 && SV_CLU) {
    pl.KG = 1; pl.MINB = 1; pl.S = 16; pl.NST = 5; pl.CLU = true;   // 128-key pieces (last rank: + 7 + 8): 3 steps
    pl.smem = smem_of(1, 5);
    return true;
  }
  pl.KG = fkg > 0 ? fkg : 1;
  int S = nsm / units;
  if (S > 33) S = 33;
  if (fs > 0) S = fs;
  if (S < 1) return false;
  pl.MINB = 1;
  if (units >= 24 && fkg <= 0 && fs <= 0 &&
      (piece_of(window, 2 * S, 1) + BK - 1) / BK <= 5) {   // many requests: two CTAs of 8 warps per SM
    S *= 2;
    pl.MINB = 2;
  }
  pl.S = S;
  const int nst = (piece_of(window, S, pl.KG) + BK - 1) / BK;
  pl.NST = 0;
  if (pl.MINB == 2) pl.NST = 5;
  else if (pl.KG == 2) pl.NST = nst <= 5 ? 5 : 0;
  else
    for (int i = 0; i < 3; ++i)
      if (NSTS[i] >= nst) { pl.NST = NSTS[i]; break; }
  if (pl.NST == 0 || nst > pl.NST) return false;
  pl.smem = smem_of(pl.KG, pl.NST);
  // 2 landing slots (56 KB / CTA): the layer's form (ring > 0), and the default of the two-CTA plan (measured
  // faster standalone: v32 s x1.04; the one-CTA B 16 plan keeps its whole pieces resident: ring x0.97 there)
  if ((ring > 0 || pl.MINB == 2) && pl.KG == 1 && pl.NST == 5) {
    pl.RING = 2;
    pl.smem = Lay<1, 5, 2>::SMEM_ALLOC;
  }
  const int rps = (128 + S - 1) / S, items = rps * 8;
  int lpi = 1;
  while (lpi < 4 && items * lpi * 2 <= pl.KG * 256) lpi *= 2;
  return pl.smem <= 227 * 1024 && (size_t)units * S <= (size_t)nsm * (pl.RING ? occ_ring(pl.MINB) : occ_of(pl.KG, pl.NST, pl.MINB)) && S <= 9 * lpi &&
         items * lpi <= pl.KG * 256;
}

template <int KG, int NST, int MINB, bool DEC>
inline int occ_t() {
  static int n = -1;
  if (n < 0) {
    auto k = sv2_kernel<KG, NST, MINB, DEC, false>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay<KG, NST>::SMEM_ALLOC);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, KG * 256, Lay<KG, NST>::SMEM_ALLOC) != cudaSuccess) n = 0;
  }
  return n;
}
template <int MINB>
inline int occ_ring_t() {
  static int n = -1;
  if (n < 0) {
    auto k = sv2_kernel<1, 5, MINB, false, false, 2>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay<1, 5, 2>::SMEM_ALLOC);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, 256, Lay<1, 5, 2>::SMEM_ALLOC) != cudaSuccess) n = 0;
  }
  return n;
}
inline int occ_ring(int minb) { return minb == 2 ? occ_ring_t<2>() : occ_ring_t<1>(); }
inline int occ_of(int KG, int NST, int MINB) {
  if (KG == 1 && MINB == 2) return occ_t<1, 5, 2, false>();
  if (KG == 1) return NST == 1 ? occ_t<1, 1, 1, false>() : NST == 2 ? occ_t<1, 2, 1, false>() : NST == 5 ? occ_t<1, 5, 1, false>() : occ_t<1, 10, 1, true>();
  return occ_t<2, 5, 1, false>();
}
template <int KG, int NST, int MINB, bool DEC>
inline cudaError_t launch_t(const Params& p, const Plan& pl, int batch, cudaStream_t st) {
  auto k = sv2_kernel<KG, NST, MINB, DEC, false>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pl.smem);
  dim3 grid(pl.S, p.hkv / 2, batch);
  k<<<grid, KG * 256, pl.smem, st>>>(p);
  return cudaGetLastError();
}
#if SV_CLU
// cluster plan: S ranks of one (request, pair) form a cluster (non-portable size up to 16), DSMEM merge
inline cudaError_t launch_clu(const Params& p, const Plan& pl, int batch, cudaStream_t st) {
  auto k = sv2_kernel<1, 5, 1, false, true>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pl.smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(pl.S, p.hkv / 2, batch);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = pl.smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = pl.S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, k, p);
}
#endif
inline cudaError_t launch_ring(const Params& p, const Plan& pl, int batch, cudaStream_t st) {
  auto k = pl.MINB == 2 ? sv2_kernel<1, 5, 2, false, false, 2> : sv2_kernel<1, 5, 1, false, false, 2>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pl.smem);
  dim3 grid(pl.S, p.hkv / 2, batch);
  k<<<grid, 256, pl.smem, st>>>(p);
  return cudaGetLastError();
}
inline cudaError_t launch(const Params& p, const Plan& pl, int batch, cudaStream_t st) {
  if (pl.RING) return launch_ring(p, pl, batch, st);
#if SV_CLU
  if (pl.CLU) return launch_clu(p, pl, batch, st);
#endif
  if (pl.KG == 1 && pl.MINB == 2 && pl.NST == 5) return launch_t<1, 5, 2, false>(p, pl, batch, st);
  if (pl.KG == 1) {
    switch (pl.NST) {
      case 1: return launch_t<1, 1, 1, false>(p, pl, batch, st);
      case 2: return launch_t<1, 2, 1, false>(p, pl, batch, st);
      case 5: return launch_t<1, 5, 1, false>(p, pl, batch, st);
      case 10: return launch_t<1, 10, 1, true>(p, pl, batch, st);   // full layers at batch 1: decoupled WGs
    }
  } else if (pl.NST == 5) {
    return launch_t<2, 5, 1, false>(p, pl, batch, st);
  }
  return cudaErrorInvalidValue;
}
}  // namespace sv2

// sv2: q_len 8 sliding-window verify attention for Muse Spark on H200 (sm_90a), latency-first, FP8 wgmma core.
//
// Contract (as muse_attn): per request b the 8 new tokens' q are RMS-normalized, RoPE'd and rounded once to E4M3
// (the score scale qk_scale * sm_scale * k_scale * log2 e is applied to the FP32 scores); the 8 new K / V rows are
// normalized / RoPE'd / divided by the cache scales, rounded to E4M3 (RN, satfinite), written at cache_loc and
// attended as the block's own last 8 keys (causal inside the block); out = rmsnorm(a) * sigmoid(gate), BF16.
//
// Work: unit = (request b, KV-head pair hp). Its keys [lo, seq + 8), lo = max(0, seq - 2047), are cut into S * KG
// contiguous pieces of `piece` keys (multiple of 16); CTA (s, hp, b) owns pieces s KG .. s KG + KG - 1. The CTA has
// 2 KG warpgroups: WG (h, kg) = KV head h of the pair over piece kg, 64 query rows (row = 16 w + g / + 8: token
// 2w / 2w+1, query head g). The whole piece is resident: one dependent trip for every page index, then every K / V
// row (128 B, both heads) by 16-byte cp.async into 128B-swizzled landing rows, one commit group per 64-key step.
// Per step: S = Q K^T by 2 x wgmma m64n64k32 E4M3 (Q from registers, K from the landing rows); V^T of the step by
// ldmatrix.trans + byte permutes + stmatrix (keys in the P register order, a row of ones under the 64 dims);
// exact running max; P by the log2 fixed-point carrier (f16 subnormal pattern ~ 32 (z + K0), shifted into an f16
// ~ 2^(z + 8), hardware-rounded to E4M3: no MUFU); O[64 x 72] += P [V^T; ones] by 2 x wgmma m64n72k32 (the ones
// column is the row sum of the same E4M3 P). Edge steps (window edge, causal block, piece end) are masked.
// Merge: the key groups through smem, then the S splits of a unit through L2: partial rows (O, m, l: fp32) by
// st.global.cg, one release-add on the unit's counter, every CTA spins until all S arrived (the grid is
// co-resident: S * units <= #SMs), CTA s merges rows [s RPS, (s+1) RPS) in two passes (max, then sum; LPI lanes per
// row item split the sources), gated RMSNorm, BF16 out. The counter counts to 2S; the last CTA resets it.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace sv2d {
constexpr int D = 64, QL = 8, G = 8;
constexpr int BK = 64;                 // keys per step
constexpr int ROWB = 128;              // landing row bytes (both heads)
constexpr int STEPB = BK * ROWB;       // 8 KB per step (K or V)
constexpr int NVR = 72;                // V^T rows: 64 dims, ones, 7 zeros
constexpr int VTB = NVR * BK;          // 4,608 B per V^T buffer: [row / 8][key / 16][row % 8][16 B]
constexpr int RW = 68;                 // partial row floats: O[64], m, l, 2 pad
constexpr float K0 = 18.015625f;       // carrier offset (18 + 1/64)
// P carrier offset: ((15 + POFF - 18) << 10) - 16 in both halves, P ~ 2^(z + POFF). Exact running max: POFF 8 (z <= 0);
// lazy max (moves only when a block max passes it by more than TAU = 2.8): POFF 6, P <= 2^8.8 < 448 (E4M3 max)
constexpr uint32_t PAT_EXACT = 0x13F013F0u, PAT_LAZY = 0x0BF00BF0u;
constexpr float TAU_LAZY = 2.8f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float RMS_EPS = 1e-5f;

#ifndef SV_CG
#define SV_CG 0   // 1: partials by st.global.cg / ld.global.cg (L2 only); 0: plain (after the acquire + barrier)
#endif
#ifndef SV_DELAY
#define SV_DELAY 0   // gate delay (ns) before the last split of every unit publishes its partial
#endif
#ifndef SV_PROF
#define SV_PROF 0   // 1: probe slots 11-14 = thread 0 loop clocks (barrier, QK + V^T, softmax, PV), cumulative
#endif
#ifndef SV_VTDELAY
#define SV_VTDELAY 0   // gate delay (ns) of warp 3 of every WG before it writes its V^T share (m6 probe)
#endif
#ifndef SV_MUT
#define SV_MUT 0   // gate mutants (tests must fail): 1 no spin, 2 causal mask off by one, 3 window edge off by one,
                   // 4 counter never reset, 5 merge skips the last source, 6 no V^T fence / barrier
#endif

struct Params {
  const __nv_bfloat16* qkv;
  int qkv_stride;
  const int64_t* cache_loc;
  const int32_t* page_table;
  int pt_stride;
  const int32_t* seq_lens;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;
  float* ws;            // [units][S][128][RW]
  int* tickets;         // [units], zero before / after every call
  int hq, hkv, pshift, window;
  float sscale;         // qk_scale * sm_scale * log2(e) (times k_scale on the device)
  int pdl;              // 1: launched with programmatic stream serialization behind the qkv producer: seq_lens, page
                        // indices and every K / V gather are issued before griddepcontrol.wait, qkv reads after it
  unsigned long long* probe;   // optional [cta][16]: globaltimer x 8, clock64 x 8
  float inv_freq[D / 2];
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    case 7: cp_wait<7>(); break;
    case 8: cp_wait<8>(); break;
    default: cp_wait<9>(); break;
  }
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint64_t gdesc_sw(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t gdesc_vt(uint32_t saddr) {   // K-major, no swizzle, LBO 128 (keys), SBO 512 (rows)
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32);
}
__device__ __noinline__ float2 sincos_ang(float a) {   // (cos, sin)
  float s, c;
  sincosf(a, &s, &c);
  return make_float2(c, s);
}
__device__ __forceinline__ uint32_t f2h2_relu(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_h(uint32_t a, uint32_t b) {   // two f16x2 -> 4 E4M3 bytes (a low)
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_f(float v0, float v1, float v2, float v3) {   // v0 lowest byte
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return r;
}
__device__ __forceinline__ uint16_t e4m3x2(float a, float b) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
template <typename T> __device__ __forceinline__ void stp(T* a, T v) {
  if (SV_CG) __stcg(a, v); else *a = v;
}
template <typename T> __device__ __forceinline__ T ldp(const T* a) {
  if (SV_CG) return __ldcg(a);
  return *a;
}
__device__ __forceinline__ float2 bf2f(uint32_t x) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
}

#define SV2_D32 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define SV2_A32(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define SV2_D36 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}"
#define SV2_A36(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), \
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35])

// S[64 x 64] = Q K^T over the head's 64 dims (two k-steps of 32; the first overwrites)
__device__ __forceinline__ void wg_qk(float (&s)[32], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %40, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " SV2_D32 ", {%32, %33, %34, %35}, %40, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " SV2_D32 ", {%36, %37, %38, %39}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : SV2_A32(s)
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
// O[64 x 72] += P [V^T ; ones] over 64 keys (two k-steps of 32)
__device__ __forceinline__ void wg_pv(float (&o)[36], const uint32_t (&p)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 e1;\nsetp.ne.b32 p, 1, 0;\nadd.s64 e1, %44, 16;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%36, %37, %38, %39}, %44, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%40, %41, %42, %43}, e1, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : SV2_A36(o)
               : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]), "l"(d0)
               : "memory");
}

__device__ __forceinline__ void cstamp(const Params& p, int k) {
  if (!SV_PROF && p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = clock64();
  }
}
__device__ __forceinline__ void stamp(const Params& p, int k) {
  if (p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = gtimer();
  }
}

// smem layout (bytes) for KG key groups x NST steps
template <int KG, int NST>
struct Lay {
  static constexpr int LAND = NST * STEPB;                    // one piece's K (or V) landing rows
  static constexpr int OFF_V = KG * LAND;                     // V landing after all K landing
  static constexpr int OFF_VT = 2 * KG * LAND;                // V^T: [2 KG WGs][2 buffers][VTB]
  static constexpr int OFF_CS = OFF_VT + 2 * KG * 2 * VTB;    // RoPE table [8][32] float2
  static constexpr int SMEM = OFF_CS + QL * 32 * 8;
  static constexpr int XM = 4 * 32 * 40 * 4 * 2;              // key-group exchange (KG = 2), aliases the landing
  static constexpr int SMEM_ALLOC = (SMEM > XM ? SMEM : XM) + 1024;   // + alignment slack
};

template <int KG, int NST, int MINB, bool DEC>
__global__ void __launch_bounds__(KG * 256, MINB) sv2_kernel(const __grid_constant__ Params p) {
  constexpr int NT = KG * 256;
  using LY = Lay<KG, NST>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  const uint32_t sb = su32(sm);
  stamp(p, 0);
  const int s = blockIdx.x, hp = blockIdx.y, b = blockIdx.z, S = gridDim.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wi = warp & 3, h = wg & 1, kg = wg >> 1;
  const int hh = hp * 2 + h;                         // this WG's KV head
  const uint32_t rs = (uint32_t)p.hkv * D;           // cache row stride
  const __nv_bfloat16* qkv_b = p.qkv + (size_t)b * QL * p.qkv_stride;
  float2* cs = reinterpret_cast<float2*>(sm + LY::OFF_CS);

  const int seq = p.seq_lens[b];                     // trip 1
  // ---- inputs independent of seq (under trip 1)
  const int j0 = 2 * wi, j1 = j0 + 1;
  uint2 qr[2][4];   // [row][dim group]: dims 4t + 16 c .. +3 (bf16 x 4)
  // new-row task tau = warp (+ 8 KG i): token tau >> 1, head tau & 1 of the pair; lane: dims 2 lane, +1
  constexpr int NW = KG * 8, NTASK = (2 * QL + NW - 1) / NW;
  uint32_t nkr[NTASK], nvr[NTASK];
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  // ---- this CTA's merge rows and their gates (prefetched before the hand-off; one item per thread: host checks)
  constexpr int ROWS = 128;
  const int RPS = (ROWS + S - 1) / S;
  const int r0 = s * RPS, r1 = min(r0 + RPS, ROWS);
  const int nitems = max(0, r1 - r0) * 8;
  int lpi = 1;
  while (S <= 36 && lpi < 4 && nitems * lpi * 2 <= NT) lpi *= 2;   // lanes per item: a row's 8 items x lpi lanes fit a warp
  uint4 graw = make_uint4(0, 0, 0, 0);
  // ---- the inputs the qkv producer writes (q, the new rows, the gates): at entry standalone, after
  // griddepcontrol.wait in a PDL chain (never read through const __restrict__: nvcc would hoist the loads)
  auto qkv_loads = [&]() {
    {
      const __nv_bfloat16* q0 = qkv_b + (size_t)j0 * p.qkv_stride + (hh * G + g) * D + 4 * t;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        qr[0][c] = *reinterpret_cast<const uint2*>(q0 + 16 * c);
        qr[1][c] = *reinterpret_cast<const uint2*>(q0 + p.qkv_stride + 16 * c);
      }
    }
#pragma unroll
    for (int i = 0; i < NTASK; ++i) {
      const int tau = warp + NW * i;
      nkr[i] = nvr[i] = 0;
      if (tau < 2 * QL) {
        const int jn = tau >> 1, hn = hp * 2 + (tau & 1);
        const __nv_bfloat16* row = qkv_b + (size_t)jn * p.qkv_stride;
        nkr[i] = *reinterpret_cast<const uint32_t*>(row + (p.hq + hn) * D + 2 * lane);
        nvr[i] = *reinterpret_cast<const uint32_t*>(row + (p.hq + p.hkv + hn) * D + 2 * lane);
      }
    }
  {
      const int it = tid / lpi;
      if (it < nitems) {
        const int R = r0 + (it >> 3), c8 = it & 7, hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
        graw = *reinterpret_cast<const uint4*>(qkv_b + (size_t)jR * p.qkv_stride + (p.hq + 2 * p.hkv) * D +
                                               ((hp * 2 + hR) * G + qR) * D + 8 * c8);
      }
    }
  };
  if (!p.pdl) qkv_loads();
  // ---- key ranges
  const int W1 = p.window > 0 ? p.window - 1 : (1 << 30);   // full layers: no window edge
  const int lo = max(0, seq - W1), end = seq + QL, N = end - lo;
  const int Q = S * KG;
  const int piece = (((N + Q - 1) / Q) + 15) & ~15;
  int pa[KG], pe[KG];
#pragma unroll
  for (int k = 0; k < KG; ++k) {
    pa[k] = min(lo + (s * KG + k) * piece, end);
    pe[k] = min(pa[k] + piece, end);
  }
  int nsteps = 0;
#pragma unroll
  for (int k = 0; k < KG; ++k) nsteps = max(nsteps, (pe[k] - pa[k] + BK - 1) / BK);
  // ---- page indices (trip 2). Item i = tid + NT k (k < 2): piece i >> 9, key slot (i >> 3) & 63, chunk i & 7
  const int pshift = p.pshift, pmask = (1 << pshift) - 1;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  // gather items: WG (h, kg) copies its own head's 64-B halves of piece kg (the WGs never wait for each other):
  // item k < 2 of thread tw = tid & 127: key slot (tw + 128 k) >> 2, 16-B chunk 4 h + (tw & 3)
  // (DEC = false: the CTA copies whole 128-B rows, item i = tid + NT k: piece i >> 9, slot
  // (i >> 3) & 63, chunk i & 7, and the WGs meet at a CTA barrier per step)
  const int tw = tid & 127;
  int pg[NST][2];
#pragma unroll
  for (int st = 0; st < NST; ++st)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = tid + NT * k, kgi = DEC ? kg : i >> 9;
      const int pos = pa[kgi] + st * BK + (DEC ? (tw + 128 * k) >> 2 : (i >> 3) & 63);
      pg[st][k] = (pos < min(pe[kgi], seq)) ? __ldg(pt + (pos >> pshift)) : -1;
    }
  // RoPE table under trip 2
  for (int e = tid; e < QL * 32; e += NT)
    cs[e] = sincos_ang((float)(seq + (e >> 5)) * p.inv_freq[e & 31]);
  // ---- the gathers (trip 3): one commit group per step
#pragma unroll
  for (int st = 0; st < NST; ++st) {
    if (st < nsteps) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (pg[st][k] >= 0) {
          const int i = tid + NT * k, kgi = DEC ? kg : i >> 9;
          const int slot = DEC ? (tw + 128 * k) >> 2 : (i >> 3) & 63, ch = DEC ? 4 * h + (tw & 3) : i & 7;
          const int pos = pa[kgi] + st * BK + slot;
          const size_t off = (size_t)(((uint32_t)pg[st][k] << pshift) | (uint32_t)(pos & pmask)) * rs + hp * 2 * D + ch * 16;
          const int o = kgi * LY::LAND + st * STEPB + swz(slot, ch);
          cp16(sb + o, p.k_cache + off);
          cp16(sb + LY::OFF_V + o, p.v_cache + off);
        }
      }
      cp_commit();
    }
  }
  stamp(p, 1);
  if (p.pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    qkv_loads();
  }
  // zero the landing rows past each piece's end up to its last step's end (never gathered; V^T must be finite)
#pragma unroll
  for (int k = 0; k < KG; ++k) {
    const int n = pe[k] - pa[k], n64 = (n + BK - 1) & ~(BK - 1);
    for (int e = tid; e < (n64 - n) * 16; e += NT) {   // 16 x 16 B per row: K 8 chunks, V 8 chunks
      const int r = n + (e >> 4), c = e & 15;
      *reinterpret_cast<uint4*>(sm + (c >> 3) * LY::OFF_V + k * LY::LAND + r * ROWB + (c & 7) * 16) = make_uint4(0, 0, 0, 0);
    }
  }
  // V^T ones / zero rows (64 .. 71) of this WG's two buffers: row 64 = ones (E4M3 1.0 = 0x38), 65 .. 71 = 0
  {
    uint8_t* vt = sm + LY::OFF_VT + wg * 2 * VTB;
    const int tw = tid & 127;
    for (int e = tw; e < 2 * 4 * 8; e += 128) {   // [buffer][key group][row 64 + r]: 16 B each
      const int bf = e >> 5, kgp = (e >> 3) & 3, r = e & 7;
      *reinterpret_cast<uint4*>(vt + bf * VTB + (8 * 4 + kgp) * 128 + r * 16) =
          r == 0 ? make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u) : make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();   // RoPE table ready
  // ---- new rows: RMSNorm + RoPE on k, both / scale -> E4M3, to the cache and into the owning piece's landing rows
#pragma unroll
  for (int i = 0; i < NTASK; ++i) {
    const int tau = warp + NW * i;
    if (tau >= 2 * QL) continue;
    const int jn = tau >> 1, hl = tau & 1, pos = seq + jn;
    int kgi = -1;
#pragma unroll
    for (int k = 0; k < KG; ++k)
      if (pos >= pa[k] && pos < pe[k]) kgi = k;
    if (kgi >= 0) {
      const float2 kf = bf2f(nkr[i]), vf = bf2f(nvr[i]);
      float ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      float x0 = kf.x * rn, x1 = kf.y * rn;
      const float2 c = cs[jn * 32 + lane];
      const float y0 = x0 * c.x - x1 * c.y;
      x1 = x0 * c.y + x1 * c.x;
      x0 = y0;
      const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
      const uint16_t k8 = e4m3x2(x0 * ik, x1 * ik), v8 = e4m3x2(vf.x * iv, vf.y * iv);
      const int64_t loc = p.cache_loc[b * QL + jn];
      const size_t off = (size_t)loc * rs + (hp * 2 + hl) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(p.k_cache + off) = k8;
      *reinterpret_cast<uint16_t*>(p.v_cache + off) = v8;
      const int sl = pos - pa[kgi], byte = hl * 64 + 2 * lane;
      const int o = kgi * LY::LAND + (sl >> 6) * STEPB + swz(sl & 63, byte >> 4) + (byte & 15);
      *reinterpret_cast<uint16_t*>(sm + o) = k8;
      *reinterpret_cast<uint16_t*>(sm + LY::OFF_V + o) = v8;
    }
  }
  if (DEC) {   // (otherwise the first step's CTA barrier does it)
    fence_async();
    __syncthreads();   // new rows, zero rows, V^T ones rows: written and fenced for the async proxy
  }
  // ---- Q (E4M3, unit scale): A fragments, k-step ks: a0 row g dims 32ks + 4t.., a1 row g+8, a2 row g dims +16, a3
  uint32_t qa[8];
  {
    float x[2][16];   // [row][4 c + e]: dim 16 c + 4 t + e
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float ss = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 f0 = bf2f(qr[r][c].x), f1 = bf2f(qr[r][c].y);
        x[r][4 * c] = f0.x; x[r][4 * c + 1] = f0.y; x[r][4 * c + 2] = f1.x; x[r][4 * c + 3] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      const int jt = r == 0 ? j0 : j1;
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 2; ++e) {   // pair (dims 16c + 4t + 2e, +1) = rotation pair 8c + 2t + e
          const float2 cc = cs[jt * 32 + 8 * c + 2 * t + e];
          const float a = x[r][4 * c + 2 * e] * rn, bq = x[r][4 * c + 2 * e + 1] * rn;
          x[r][4 * c + 2 * e] = a * cc.x - bq * cc.y;
          x[r][4 * c + 2 * e + 1] = a * cc.y + bq * cc.x;
        }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[4 * ks + 0] = e4m3x4_f(x[0][8 * ks], x[0][8 * ks + 1], x[0][8 * ks + 2], x[0][8 * ks + 3]);
      qa[4 * ks + 1] = e4m3x4_f(x[1][8 * ks], x[1][8 * ks + 1], x[1][8 * ks + 2], x[1][8 * ks + 3]);
      qa[4 * ks + 2] = e4m3x4_f(x[0][8 * ks + 4], x[0][8 * ks + 5], x[0][8 * ks + 6], x[0][8 * ks + 7]);
      qa[4 * ks + 3] = e4m3x4_f(x[1][8 * ks + 4], x[1][8 * ks + 5], x[1][8 * ks + 6], x[1][8 * ks + 7]);
    }
  }
  // ---- main loop
  const float c = p.sscale * kscale;                 // score -> exp2 units
  const float s19 = c * 0x1p-19f;
  float O[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) O[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY;
  const int a = pa[kg], e = pe[kg];
  const int lw0 = seq + j0 - W1 + (SV_MUT == 3), lw1 = seq + j1 - W1 + (SV_MUT == 3);   // window lower bounds
  const int hi0 = seq + j0 - (SV_MUT == 2), hi1 = seq + j1 - (SV_MUT == 2);              // causal upper bounds
  const uint32_t kland = sb + kg * LY::LAND, vland = sb + LY::OFF_V + kg * LY::LAND;
  const uint32_t vtb = sb + LY::OFF_VT + wg * 2 * VTB;
  const uint64_t dq0 = gdesc_sw(kland) + 4 * h;
  long long pc_b = 0, pc_q = 0, pc_s = 0, pc_v = 0, pc_t = 0;
#define SVP(acc) do { if (SV_PROF) { const long long _n = clock64(); acc += _n - pc_t; pc_t = _n; } } while (0)
  const int nw = DEC ? (e - a + BK - 1) / BK : nsteps;   // DEC: this WG's steps (it waits for its own copies only)
  for (int st = 0; st < nw; ++st) {
    if (SV_PROF) pc_t = clock64();
    cp_wait_dyn(nsteps - 1 - st);
    fence_async();
    if (DEC) nbar(1 + wg, 128); else __syncthreads();
    SVP(pc_b);
    if (st == 0) stamp(p, 2);
    const int k0 = a + st * BK, nk = min(BK, e - k0);
    if (!DEC && nk <= 0) continue;   // WG-uniform
    float Sv[32];
    wg_fence();
    wg_qk(Sv, qa, dq0 + (uint64_t)((st * STEPB) >> 4));
    {   // V^T of this step (this WG's head): warp wi transposes keys 16 wi .. 16 wi + 15
      const uint32_t vsrc = vland + st * STEPB, vt = vtb + (st & 1) * VTB;
      uint32_t r[2][4];
#pragma unroll
      for (int x = 0; x < 2; ++x) {   // x = dim half (32 dims)
        const int key = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
        const int chunk = 4 * h + 2 * x + (lane >> 4);
        ldsm_x4_t(vsrc + swz(key, chunk), r[x][0], r[x][1], r[x][2], r[x][3]);
      }
      if (SV_VTDELAY > 0 && wi == 3) {
        const unsigned long long t0 = gtimer();
        while (gtimer() - t0 < (unsigned long long)SV_VTDELAY) {}
      }
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int mi = lane >> 3, n = 32 * x + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
        stsm_x4(vt + ((n >> 3) * 4 + wi) * 128 + (n & 7) * 16, __byte_perm(r[x][0], r[x][1], 0x6420),
                __byte_perm(r[x][0], r[x][1], 0x7531), __byte_perm(r[x][2], r[x][3], 0x6420),
                __byte_perm(r[x][2], r[x][3], 0x7531));
      }
      if (SV_MUT != 6) fence_async();
    }
    wg_wait<0>();
    if (SV_MUT != 6) nbar(1 + wg, 128);
    SVP(pc_q);
    // masks: the window's left edge, the block's causal edge, the piece end (element (j, e): key 8 j + 2 t + (e & 1))
    const bool edge = nk < BK || k0 < seq + (QL - 1) - W1 || k0 + BK > seq;
    if (edge) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int ee = 0; ee < 4; ++ee) {
          const int kk = 8 * j + 2 * t + (ee & 1), pos = k0 + kk;
          const bool keep = kk < nk && ((ee & 2) ? (pos >= lw1 && pos <= hi1) : (pos >= lw0 && pos <= hi0));
          if (!keep) Sv[4 * j + ee] = -INFINITY;
        }
    }
    // exact running max (exp2 units)
    float x0 = fmaxf(Sv[0], Sv[1]), x1 = fmaxf(Sv[2], Sv[3]);
#pragma unroll
    for (int j = 1; j < 8; ++j) {
      x0 = fmaxf(x0, fmaxf(Sv[4 * j], Sv[4 * j + 1]));
      x1 = fmaxf(x1, fmaxf(Sv[4 * j + 2], Sv[4 * j + 3]));
    }
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
    const float b0 = x0 * c, b1 = x1 * c;
    constexpr float TAU = DEC ? TAU_LAZY : 0.f;   // lazy max on the long full-layer pieces only
    const float n0 = b0 > m0 + TAU ? b0 : m0, n1 = b1 > m1 + TAU ? b1 : m1;
    if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
      const float a0 = (m0 == -INFINITY) ? 1.f : ex2(m0 - n0), a1 = (m1 == -INFINITY) ? 1.f : ex2(m1 - n1);
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        O[4 * j] *= a0; O[4 * j + 1] *= a0;
        O[4 * j + 2] *= a1; O[4 * j + 3] *= a1;
      }
      m0 = n0; m1 = n1;
    }
    // carriers -> E4M3 P in the PV A-fragment order (k-step kk: keys 32 kk .. 32 kk + 31)
    uint32_t P[8];
    {
      const float cs0 = (K0 - (m0 == -INFINITY ? 0.f : m0)) * 0x1p-19f;
      const float cs1 = (K0 - (m1 == -INFINITY ? 0.f : m1)) * 0x1p-19f;
      uint32_t W[16];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        W[2 * j] = f2h2_relu(fmaf(Sv[4 * j + 1], s19, cs0), fmaf(Sv[4 * j], s19, cs0)) * 32u + (DEC ? PAT_LAZY : PAT_EXACT);
        W[2 * j + 1] = f2h2_relu(fmaf(Sv[4 * j + 3], s19, cs1), fmaf(Sv[4 * j + 2], s19, cs1)) * 32u + (DEC ? PAT_LAZY : PAT_EXACT);
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        P[4 * kk + 0] = e4m3x4_h(W[8 * kk + 0], W[8 * kk + 2]);
        P[4 * kk + 1] = e4m3x4_h(W[8 * kk + 1], W[8 * kk + 3]);
        P[4 * kk + 2] = e4m3x4_h(W[8 * kk + 4], W[8 * kk + 6]);
        P[4 * kk + 3] = e4m3x4_h(W[8 * kk + 5], W[8 * kk + 7]);
      }
    }
    SVP(pc_s);
    wg_fence();
    wg_pv(O, P, gdesc_vt(vtb + (st & 1) * VTB));
    wg_wait<0>();
    SVP(pc_v);
  }
  if (SV_PROF && p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + 11] = pc_b; p.probe[c * 16 + 12] = pc_q; p.probe[c * 16 + 13] = pc_s; p.probe[c * 16 + 14] = pc_v;
  }
  stamp(p, 3);
  cstamp(p, 11);
  // row sums: the ones column (O[32] row g, O[34] row g + 8) of lane t = 0
  float l0 = __shfl_sync(0xffffffffu, O[32], lane & ~3), l1 = __shfl_sync(0xffffffffu, O[34], lane & ~3);
  cstamp(p, 12);
  if (m0 == -INFINITY) m0 = -1e30f;
  if (m1 == -INFINITY) m1 = -1e30f;
  // ---- key groups -> one CTA partial (smem; aliases the landing rows once every warp is past the loop)
  if (KG > 1) {
    __syncthreads();
    float* xm = reinterpret_cast<float*>(sm);
    if (kg == 1) {
      float* d = xm + ((warp - 8) * 32 + lane) * 40;
#pragma unroll
      for (int j = 0; j < 8; ++j) *reinterpret_cast<float4*>(d + 4 * j) = make_float4(O[4 * j], O[4 * j + 1], O[4 * j + 2], O[4 * j + 3]);
      *reinterpret_cast<float4*>(d + 32) = make_float4(m0, m1, l0, l1);
    }
    __syncthreads();
    if (kg == 0) {
      const float* d = xm + (warp * 32 + lane) * 40;
      const float4 ml = *reinterpret_cast<const float4*>(d + 32);
      const float n0 = fmaxf(m0, ml.x), n1 = fmaxf(m1, ml.y);
      const float a0 = ex2(m0 - n0), b0 = ex2(ml.x - n0), a1 = ex2(m1 - n1), b1 = ex2(ml.y - n1);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float4 v = *reinterpret_cast<const float4*>(d + 4 * j);
        O[4 * j] = O[4 * j] * a0 + v.x * b0; O[4 * j + 1] = O[4 * j + 1] * a0 + v.y * b0;
        O[4 * j + 2] = O[4 * j + 2] * a1 + v.z * b1; O[4 * j + 3] = O[4 * j + 3] * a1 + v.w * b1;
      }
      l0 = l0 * a0 + ml.z * b0; l1 = l1 * a1 + ml.w * b1;
      m0 = n0; m1 = n1;
    }
  }
  // ---- publish (f16 O / l, fp32 m and l): Oh [unit][R][S][64 f16], ML [unit][R][S] float2, R = h 64 + 16 wi + g
  // (+8). Each warp stages its 16 rows in its WG's (idle) V^T region, then writes whole 128-B lines.
  const int unit = b * gridDim.y + hp;
  __half* Oh = reinterpret_cast<__half*>(p.ws) + (size_t)unit * ROWS * S * D;
  float2* ML = reinterpret_cast<float2*>(p.ws + (size_t)gridDim.z * gridDim.y * ROWS * S * (D / 2)) + (size_t)unit * ROWS * S;
  if (SV_DELAY > 0 && s == S - 1) {
    const unsigned long long t0 = gtimer();
    while (gtimer() - t0 < (unsigned long long)SV_DELAY) {}
  }
  if (kg == 0) {
    uint8_t* stg = sm + LY::OFF_VT + wg * 2 * VTB + wi * 2048;   // 16 rows x 128 B
    const float i0 = l0 > 0.f ? 1.0f / l0 : 0.f, i1 = l1 > 0.f ? 1.0f / l1 : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // row g / g + 8, dims 8 j + 2 t, +1; 16-B chunk j swizzled by the row
      *reinterpret_cast<__half2*>(stg + g * 128 + ((j ^ (g & 7)) << 4) + 4 * t) = __floats2half2_rn(O[4 * j] * i0, O[4 * j + 1] * i0);
      *reinterpret_cast<__half2*>(stg + (g + 8) * 128 + ((j ^ (g & 7)) << 4) + 4 * t) = __floats2half2_rn(O[4 * j + 2] * i1, O[4 * j + 3] * i1);
    }
    __syncwarp();
    const int Rw = h * 64 + 16 * wi;
#pragma unroll
    for (int k = 0; k < 4; ++k) {   // chunk e = lane + 32 k: row e / 8, chunk e % 8
      const int e = lane + 32 * k, r = e >> 3, c = e & 7;
      const uint4 v = *reinterpret_cast<const uint4*>(stg + r * 128 + ((c ^ (r & 7)) << 4));
      stp(reinterpret_cast<uint4*>(Oh + ((size_t)(Rw + r) * S + s) * D + 8 * c), v);
    }
    if (t == 0) {
      stp(ML + (size_t)(Rw + g) * S + s, make_float2(m0, l0));
      stp(ML + (size_t)(Rw + g + 8) * S + s, make_float2(m1, l1));
    }
  }
  cstamp(p, 13);
  stamp(p, 4);
  __syncthreads();
  cstamp(p, 14);
  stamp(p, 10);
  if (tid == 0) {   // release this CTA's partial, wait for the unit's S partials, count out (the last resets)
    int* tk = p.tickets + unit;
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(tk) : "memory");
    stamp(p, 5);
    if (SV_MUT != 1) {
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(tk) : "memory");
      } while (v < S);
    }
    const int prev = atomicAdd(tk, 1);
    if (prev == 2 * S - 1 && SV_MUT != 4) atomicExch(tk, 0);
  }
  __syncthreads();
  stamp(p, 6);
  if constexpr (DEC) {
    // ---- wide merge (S >= ROWS: one row R = s per CTA): warp w, lane (sub = lane >> 3, c8 = lane & 7) takes sources
    // q = 4 w + sub + 32 k; max and sums reduce over sub (shuffles), then over the 8 warps through smem (fixed order)
    float* xs = reinterpret_cast<float*>(sm);   // the landing rows are dead: [16] maxes, [8 warps][8 c8][10]
    const int R = s, sub = lane >> 3, c8 = lane & 7, nsrc = SV_MUT == 5 ? S - 1 : S;
    if (R < ROWS) {
      float2 ml[5];
      uint4 vh[5];
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int q = min(4 * warp + sub + 32 * k, nsrc - 1);
        ml[k] = ldp(ML + (size_t)R * S + q);
        vh[k] = ldp(reinterpret_cast<const uint4*>(Oh + ((size_t)R * S + q) * D + 8 * c8));
      }
      float M = -1e30f;
#pragma unroll
      for (int k = 0; k < 5; ++k) M = fmaxf(M, ml[k].x);
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
      if (lane == 0) xs[warp] = M;
      __syncthreads();
#pragma unroll
      for (int w = 0; w < 8; ++w) M = fmaxf(M, xs[w]);
      float Ls = 0.f, Oa[8];
#pragma unroll
      for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const float w = (4 * warp + sub + 32 * k < nsrc) ? ex2(ml[k].x - M) * ml[k].y : 0.f;
        Ls += w;
        const __half2* hv = reinterpret_cast<const __half2*>(&vh[k]);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const float2 f = __half22float2(hv[d]);
          Oa[2 * d] += f.x * w; Oa[2 * d + 1] += f.y * w;
        }
      }
#pragma unroll
      for (int o = 8; o < 32; o <<= 1) {
        Ls += __shfl_xor_sync(0xffffffffu, Ls, o);
#pragma unroll
        for (int d = 0; d < 8; ++d) Oa[d] += __shfl_xor_sync(0xffffffffu, Oa[d], o);
      }
      float* xw = xs + 16 + (warp * 8 + c8) * 10;
      if (sub == 0) {
#pragma unroll
        for (int d = 0; d < 8; ++d) xw[d] = Oa[d];
        xw[8] = Ls;
      }
      __syncthreads();
      if (warp == 0) {
        Ls = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const float* xr = xs + 16 + (w * 8 + c8) * 10;
#pragma unroll
          for (int d = 0; d < 8; ++d) Oa[d] += xr[d];
          Ls += xr[8];
        }
        const float inv = __fdividef(vscale, Ls);
        float ss = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) { Oa[d] *= inv; ss += Oa[d] * Oa[d]; }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (lane < 8) {
          const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
          const int hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
          const int col = ((hp * 2 + hR) * G + qR) * D + 8 * c8;
          const uint32_t* gw = reinterpret_cast<const uint32_t*>(&graw);
          uint4 ov;
          uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 gg = bf2f(gw[k]);
            __nv_bfloat162 ob = __floats2bfloat162_rn(Oa[2 * k] * r / (1.0f + __expf(-gg.x)), Oa[2 * k + 1] * r / (1.0f + __expf(-gg.y)));
            ow[k] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (size_t)(b * QL + jR) * (p.hq * D) + col) = ov;
        }
      }
    }
    stamp(p, 9);
    return;
  } else {
  // ---- merge rows [r0, r1): item = (row, dims 8 c8), LPI lanes per item split the sources (q = sub + LPI k):
  // one batch of loads (clamped indices, all in flight), max, weights, sums (fixed order: deterministic)
  const int nsrc = SV_MUT == 5 ? S - 1 : S;
  constexpr int MAXQ = 9;                                // sources per lane (host: S <= MAXQ * lpi)
  for (int base = 0; base < nitems * lpi; base += NT) {   // block-uniform trip count
    const int slot = base + tid, it = slot / lpi, sub = slot % lpi;
    const bool act = it < nitems;
    const int R = r0 + (act ? (it >> 3) : 0), c8 = it & 7;
    float2 ml[MAXQ];
    uint4 vh[MAXQ];
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
      const int q = min(sub + lpi * k, nsrc - 1);
      ml[k] = ldp(ML + (size_t)R * S + q);
      vh[k] = ldp(reinterpret_cast<const uint4*>(Oh + ((size_t)R * S + q) * D + 8 * c8));
    }
    float M = -1e30f;
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) M = fmaxf(M, ml[k].x);
    for (int o = 1; o < lpi; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    stamp(p, 7);
    float Ls = 0.f, Oa[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
      const float w = (sub + lpi * k < nsrc) ? ex2(ml[k].x - M) * ml[k].y : 0.f;   // weight of O / l
      Ls += w;
      const __half2* hv = reinterpret_cast<const __half2*>(&vh[k]);
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 f = __half22float2(hv[d]);
        Oa[2 * d] += f.x * w; Oa[2 * d + 1] += f.y * w;
      }
    }
    for (int o = 1; o < lpi; o <<= 1) {
      Ls += __shfl_xor_sync(0xffffffffu, Ls, o);
#pragma unroll
      for (int d = 0; d < 8; ++d) Oa[d] += __shfl_xor_sync(0xffffffffu, Oa[d], o);
    }
    stamp(p, 8);
    const float inv = act ? __fdividef(vscale, Ls) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) { Oa[d] *= inv; ss += Oa[d] * Oa[d]; }
    for (int o = lpi; o < 8 * lpi; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);   // the row's 8 items
    if (act && sub == 0) {
      const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      const int hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
      const int col = ((hp * 2 + hR) * G + qR) * D + 8 * c8;
      const uint32_t* gw = reinterpret_cast<const uint32_t*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gg = bf2f(gw[k]);
        __nv_bfloat162 ob = __floats2bfloat162_rn(Oa[2 * k] * r / (1.0f + __expf(-gg.x)), Oa[2 * k + 1] * r / (1.0f + __expf(-gg.y)));
        ow[k] = *reinterpret_cast<uint32_t*>(&ob);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)(b * QL + jR) * (p.hq * D) + col) = ov;
    }
  }
  }
  stamp(p, 9);
}

// ---------------------------------------------------------------- host side
struct Plan { int KG, NST, S, MINB; bool DEC; size_t smem; };
constexpr int NSTS[4] = {1, 2, 5, 10};

inline int piece_of(int window, int S, int KG) {
  const int N = window - 1 + QL, Q = S * KG;
  return (((N + Q - 1) / Q) + 15) & ~15;
}
inline size_t smem_of(int KG, int NST) {
  if (KG == 1) {
    switch (NST) {
      case 1: return Lay<1, 1>::SMEM_ALLOC;
      case 2: return Lay<1, 2>::SMEM_ALLOC;
      case 5: return Lay<1, 5>::SMEM_ALLOC;
      default: return Lay<1, 10>::SMEM_ALLOC;
    }
  }
  return Lay<2, 5>::SMEM_ALLOC;
}
// force: [KG, S] (0 = auto). ok = 0: not supported (caller falls back)
inline int occ_of(int KG, int NST, int MINB);
inline bool make_plan(int batch, int hkv, int window, int nsm, int fkg, int fs, Plan& pl, int max_kv = 0) {
  if (hkv % 2) return false;
  const int units = batch * hkv / 2;
  if (window <= 0) {   // full layers: one request-pair over every SM (wide merge), whole piece resident
    if (units != 1 || max_kv <= 0) return false;
    pl.KG = 1; pl.MINB = 1;
    pl.S = fs > 0 ? fs : nsm;
    if (pl.S < 128) return false;
    const int piece = (((max_kv + pl.S - 1) / pl.S) + 15) & ~15;
    const int nst = (piece + BK - 1) / BK;
    if (nst > 10) return false;
    pl.NST = 10;   // the decoupled, wide-merge instantiation (it walks only the steps its piece has)
    pl.smem = smem_of(1, pl.NST);
    return pl.smem <= 227 * 1024 && (size_t)pl.S <= (size_t)nsm * occ_of(1, pl.NST, 1);
  }
  pl.KG = fkg > 0 ? fkg : 1;
  int S = nsm / units;
  if (S > 33) S = 33;
  if (fs > 0) S = fs;
  if (S < 1) return false;
  pl.MINB = 1;
  if (units >= 24 && fkg <= 0 && fs <= 0 &&
      (piece_of(window, 2 * S, 1) + BK - 1) / BK <= 5) {   // many requests: two CTAs of 8 warps per SM
    S *= 2;
    pl.MINB = 2;
  }
  pl.S = S;
  const int nst = (piece_of(window, S, pl.KG) + BK - 1) / BK;
  pl.NST = 0;
  if (pl.MINB == 2) pl.NST = 5;
  else if (pl.KG == 2) pl.NST = nst <= 5 ? 5 : 0;
  else
    for (int i = 0; i < 3; ++i)
      if (NSTS[i] >= nst) { pl.NST = NSTS[i]; break; }
  if (pl.NST == 0 || nst > pl.NST) return false;
  pl.smem = smem_of(pl.KG, pl.NST);
  const int rps = (128 + S - 1) / S, items = rps * 8;
  int lpi = 1;
  while (lpi < 4 && items * lpi * 2 <= pl.KG * 256) lpi *= 2;
  return pl.smem <= 227 * 1024 && (size_t)units * S <= (size_t)nsm * occ_of(pl.KG, pl.NST, pl.MINB) && S <= 9 * lpi &&
         items * lpi <= pl.KG * 256;
}

template <int KG, int NST, int MINB, bool DEC>
inline int occ_t() {
  static int n = -1;
  if (n < 0) {
    auto k = sv2_kernel<KG, NST, MINB, DEC>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay<KG, NST>::SMEM_ALLOC);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, KG * 256, Lay<KG, NST>::SMEM_ALLOC) != cudaSuccess) n = 0;
  }
  return n;
}
inline int occ_of(int KG, int NST, int MINB) {
  if (KG == 1 && MINB == 2) return occ_t<1, 5, 2, false>();
  if (KG == 1) return NST == 1 ? occ_t<1, 1, 1, false>() : NST == 2 ? occ_t<1, 2, 1, false>() : NST == 5 ? occ_t<1, 5, 1, false>() : occ_t<1, 10, 1, true>();
  return occ_t<2, 5, 1, false>();
}
template <int KG, int NST, int MINB, bool DEC>
inline cudaError_t launch_t(const Params& p, const Plan& pl, int batch, cudaStream_t st) {
  auto k = sv2_kernel<KG, NST, MINB, DEC>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pl.smem);
  dim3 grid(pl.S, p.hkv / 2, batch);
  k<<<grid, KG * 256, pl.smem, st>>>(p);
  return cudaGetLastError();
}
inline cudaError_t launch(const Params& p, const Plan& pl, int batch, cudaStream_t st) {
  if (pl.KG == 1 && pl.MINB == 2 && pl.NST == 5) return launch_t<1, 5, 2, false>(p, pl, batch, st);
  if (pl.KG == 1) {
    switch (pl.NST) {
      case 1: return launch_t<1, 1, 1, false>(p, pl, batch, st);
      case 2: return launch_t<1, 2, 1, false>(p, pl, batch, st);
      case 5: return launch_t<1, 5, 1, false>(p, pl, batch, st);
      case 10: return launch_t<1, 10, 1, true>(p, pl, batch, st);   // full layers at batch 1: decoupled WGs
    }
  } else if (pl.NST == 5) {
    return launch_t<2, 5, 1, false>(p, pl, batch, st);
  }
  return cudaErrorInvalidValue;
}
}  // namespace sv2d

#ifndef SV_D002
#define SV_D002 1
#endif
// host binding for sv2.cuh (torch)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include <cmath>

static int sv2_nsm() {
  static int n = 0;
  if (!n) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev); }
  return n;
}
// [ok, KG, NST, S, smem, ws_floats, tickets]; f = [KG, S] overrides (0 = auto)
std::vector<int64_t> sv_plan(int64_t batch, int64_t hq, int64_t hkv, int64_t window, int64_t max_kv, std::vector<int64_t> f) {
  sv2::Plan pl;
  if (hq != 8 * hkv) return {0, 0, 0, 0, 0, 0, 0};
  const bool ok = sv2::make_plan((int)batch, (int)hkv, (int)window, sv2_nsm(), f.size() > 0 ? (int)f[0] : 0,
                                 f.size() > 1 ? (int)f[1] : 0, pl, (int)max_kv, f.size() > 2 ? (int)f[2] : 0, f.size() > 4 ? (int)f[4] : 0);
  if (!ok) return {0, 0, 0, 0, 0, 0, 0};
  const int64_t units = batch * hkv / 2;
  return {1, pl.KG, pl.NST, pl.S, (int64_t)pl.smem, units * pl.S * 128 * 34, units};
}
void sv_run(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor page_table, torch::Tensor seq_lens,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor out, torch::Tensor ws, torch::Tensor tickets, int64_t batch, int64_t hq, int64_t hkv,
            int64_t page_size, int64_t window, double rope_theta, double qk_scale, double sm_scale,
            std::vector<int64_t> f, torch::Tensor probe) {
  sv2::Plan pl;
  const int max_kv = (int)(page_table.size(1) * page_size);
  if (window <= 0 && SV_D002) {   // full layers at batch 1: the 002 kernel source (namespace sv2d)
    sv2d::Plan pd;
    TORCH_CHECK(sv2d::make_plan((int)batch, (int)hkv, (int)window, sv2_nsm(), 0, 0, pd, max_kv), "sv2d: unsupported shape");
    sv2d::Params q = {};
    q.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
    q.qkv_stride = (int)qkv.stride(0);
    q.cache_loc = cache_loc.data_ptr<int64_t>();
    q.page_table = page_table.data_ptr<int32_t>();
    q.pt_stride = (int)page_table.stride(0);
    q.seq_lens = seq_lens.data_ptr<int32_t>();
    q.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
    q.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
    q.k_scale = k_scale.data_ptr<float>();
    q.v_scale = v_scale.data_ptr<float>();
    q.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    q.ws = ws.data_ptr<float>();
    q.tickets = tickets.data_ptr<int32_t>();
    q.hq = (int)hq; q.hkv = (int)hkv; q.window = 0;
    int ps2 = 0; while ((1 << ps2) < page_size) ++ps2;
    q.pshift = ps2;
    q.sscale = (float)(qk_scale * sm_scale * 1.4426950408889634);
    q.probe = probe.numel() ? reinterpret_cast<unsigned long long*>(probe.data_ptr<int64_t>()) : nullptr;
    for (int i = 0; i < sv2::D / 2; ++i) q.inv_freq[i] = 0.0f;
    cudaError_t e2 = sv2d::launch(q, pd, (int)batch, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(e2 == cudaSuccess, "sv2d::launch: ", cudaGetErrorString(e2));
    return;
  }
  TORCH_CHECK(sv2::make_plan((int)batch, (int)hkv, (int)window, sv2_nsm(), f.size() > 0 ? (int)f[0] : 0,
                             f.size() > 1 ? (int)f[1] : 0, pl, max_kv, f.size() > 2 ? (int)f[2] : 0, f.size() > 4 ? (int)f[4] : 0), "sv2: unsupported shape");
  sv2::Params p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = (int)qkv.stride(0);
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.page_table = page_table.data_ptr<int32_t>();
  p.pt_stride = (int)page_table.stride(0);
  p.seq_lens = seq_lens.data_ptr<int32_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws = ws.data_ptr<float>();
  p.tickets = tickets.data_ptr<int32_t>();
  p.hq = (int)hq; p.hkv = (int)hkv; p.window = (int)window;
  int ps = 0; while ((1 << ps) < page_size) ++ps;
  p.pshift = ps;
  p.sscale = (float)(qk_scale * sm_scale * 1.4426950408889634);
  p.pdl = f.size() > 3 ? (int)f[3] : 0;   // the layer sets 1 (and launches with the PDL attribute)
  p.probe = probe.numel() ? reinterpret_cast<unsigned long long*>(probe.data_ptr<int64_t>()) : nullptr;
  for (int i = 0; i < sv2::D / 2; ++i)
    p.inv_freq[i] = rope_theta != 0.0 ? 1.0f / powf((float)rope_theta, (float)(2 * i) / (float)sv2::D) : 0.0f;
  cudaError_t e = sv2::launch(p, pl, (int)batch, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "sv2::launch: ", cudaGetErrorString(e));
}

"""
SV_CPP = r"""
#include <torch/extension.h>
#include <vector>
std::vector<int64_t> sv_plan(int64_t batch, int64_t hq, int64_t hkv, int64_t window, int64_t max_kv, std::vector<int64_t> f);
void sv_run(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor page_table, torch::Tensor seq_lens,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor out, torch::Tensor ws, torch::Tensor tickets, int64_t batch, int64_t hq, int64_t hkv,
            int64_t page_size, int64_t window, double rope_theta, double qk_scale, double sm_scale,
            std::vector<int64_t> f, torch::Tensor probe);
"""
_SVMOD = None
SV_FORCE = []   # sv2 plan override [KG, S] for tuning; [] = shape plan


def _svmod():
    global _SVMOD
    if _SVMOD is None:
        tag = hashlib.sha1((SV_SRC + SV_CPP + str(_FLAGS)).encode()).hexdigest()[:12]
        _SVMOD = load_inline(name=f"muse_sv2_{tag}", cpp_sources=SV_CPP, cuda_sources=SV_SRC,
                             functions=["sv_plan", "sv_run"], extra_cuda_cflags=_FLAGS, verbose=False)
    return _SVMOD


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    if length == 8 and d == 64 and page > 0 and page & (page - 1) == 0:
        dev = data["qkv"].device
        max_kv = data["page_table"].shape[1] * page
        key = ("sv", batch, hq, hkv, window, max_kv, tuple(SV_FORCE), str(dev))
        if key not in _WS:
            m = _svmod()
            pl = m.sv_plan(batch, hq, hkv, window, max_kv, list(SV_FORCE))
            # Workspace (not derived from the inputs' values): partials and self-resetting counters.
            _WS[key] = ((torch.empty(pl[-2], dtype=torch.float32, device=dev),
                         torch.zeros(pl[-1], dtype=torch.int32, device=dev)) if pl[0] else None)
        if _WS[key] is not None:
            ws, tk = _WS[key]
            out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
            _svmod().sv_run(data["qkv"].view(batch * length, -1), data["cache_loc"], data["page_table"],
                            data["seq_lens"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], out,
                            ws, tk, batch, hq, hkv, page, window, float(cfg["rope_theta"]),
                            float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), list(SV_FORCE),
                            PROBE if PROBE is not None else _empty(dev))
            return out
    return _base_kernel_fn(data)
