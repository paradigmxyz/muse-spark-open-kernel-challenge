# okc: problem=muse_attention_decode
"""Gated attention decode for Muse Spark Open on H200: one fused CUDA kernel per call.

Based on Adrian's muse_attention_decode solution in muse-spark-open-kernels (Apache-2.0). Changed here: this notice,
code formatting, and the ptxas flag
-regUsageLevel=6; the rest of the kernel is his.

Common to both kernels:
  - the step's new keys and values (QK-norm, RoPE, FP8) are written to the cache rows the page table
    gives and attended from the stage they would occupy; queries are normalized (and rotated) in-kernel;
  - the cache is gathered with cp.async straight from the page table, issued by many warps at once
    (one warp issues an 8 KB stage in ~0.4 us, research/attention_decode/micro/issue_probe.py);
  - single requests and decode's sliding layers run as thread-block clusters sized to fit one wave: each
    CTA pushes its partial rows into the cluster CTA that owns them, which writes RMSNorm(o) * sigmoid(gate)
    (verify's single full request instead strides its stages over every SM and merges through a global
    exchange); batched full layers are split evenly over the GPU, each CTA writes a partial per request it
    touched, and the last CTA to write one of a request (an atomic count, left at zero for the next call)
    merges them into the output;
  - the code a launch executes is kept small: after the bench's L2 flush every executed KB costs
    ~0.125 us of instruction fetch (research/attention_decode/micro/icache_probe.py).
Decode (q_len 1), fda_dec: warp pairs gather 32-key chunks; each warp attends one KV head on f16
  tensor cores in transposed form (S^T = K Q^T, O^T += V^T P^T, mma.sync m16n8k16, plus a ones tile whose
  product is the row sums), every FP8 byte converted once, the query kept in f16, P moved to its B fragment
  by movmatrix; V^T's fragments are loaded and converted under the QK MMAs, and shared memory is addressed by
  32-bit offsets taken once. The new key is a row of the request's last chunk (a sliding window is exactly 64
  chunks), built in place by the warp of its KV head. The chain of dependent cold loads (seq_len -> page-table
  entries -> KV rows) is issued first and never waits on anything else: seq_lens heads the kernel, slots
  are 32-bit (a widened load result would wait on the load at once), and a single request's page-table
  row is prefetched to L2 while seq_lens is in flight. Sliding windows run one cluster a request, sized so
  every CTA has an SM of its own; clusters push their CTA-merged rows with st.async into the owner's
  inbox (owner warps work in parallel; a cluster of 16's one owner warp spreads its 16 rows over four lane
  groups). One to three sliding requests split by KV head instead (fda_dec1h): two clusters of 16 a request, each
  attending one KV head on the 64-byte halves of the rows, a 32-key chunk a warp, so a CTA gathers 16 KB and runs one
  warp a sub-partition (a cluster of both heads gathered 32 KB a CTA and ran its chunks two warps a sub-partition, and
  the chunk math and the gather were most of the span). Clusters of 6 (16-17 requests, 2-3 chunks a pair) request every
  chunk at once (a 4-stage ring). Batches of 31..33 sliding requests instead run four CTAs a request without clusters
  (124-132 CTAs where clusters of 3 fill 93-99 SMs) and merge rows through a global exchange (fda_dec's MODE 2).
  Single full requests merge their 14 clusters through an FP32 accumulator; batched full layers
  split the flattened chunks over two CTAs per SM, each pair's partial added to the request's accumulator
  (regular partials kept only for rows out of its range). Their balance (fda_v89e7tw3, scratch/decfull): a launch in
  clusters of 2 makes CTAs 0..131 the first and 132..263 the second CTA on their SMs, and the first half takes 3% more
  of the flattened chunks (a second CTA ran ~4-6% slower); the split counts DEC_VSW = 8 virtual chunks at each request
  start (a request switch stalls each crossing pair); warp 0 finds the CTA's range by ballots before the CTA barrier;
  the CTA's 4 pairs share its range through a shared-memory claim counter (no pair is held by an uneven split's extra
  chunk); at the end the pairs' terms of the CTA's last request are summed in shared memory and sent as one red.add a
  thread, and a CTA that merges several requests requests their accumulator rows together.
Verify (q_len 8), fda_ver: 64-key stages; a producer warpgroup only issues the gathers (slots loaded 4
  stages ahead, cp.async completion tracked by mbarriers); warpgroup h attends KV head h with FP8 wgmma,
  64 rows = 8 tokens x 8 query heads, FP8 queries and P in [0, 256] as FA3 does, QK(s+1) and PV(s) in
  flight together while it writes V^T of s + 1, keys permuted so the score accumulators are P's A fragments.
  Batched full layers (128-key stages) run four consumer warpgroups, one per (KV head, 64-key half of each stage), with
  Q in shared memory, every exponential on MUFU and P offset 6 / rescale threshold 2.8 (fda_ver's NC = 4).
DP heads run SGLang's FA3 with fused pre-processing (attempt 002).
"""

from typing import TypedDict

import torch
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate


class Config(TypedDict):
    batch: int  # B
    q_len: int  # L: 1 for decode, 8 for a speculative verify block (causal inside it)
    num_q_heads: int  # Hq: 16 per GPU under TP8
    num_kv_heads: int  # Hkv: 2; each serves Hq / Hkv query heads
    head_dim: int  # 64
    page_size: (
        int  # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    )
    window: (
        int  # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    )
    rope_theta: float  # 500000 on sliding-window layers; 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float  # 1/8
    kv_scale: float  # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)


class Inputs(TypedDict):
    qkv: (
        torch.Tensor
    )  # bfloat16 [B, L, (2*Hq + 2*Hkv)*64]: q, keys, values, gate logits per token
    positions: torch.Tensor  # int64 [B*L], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor  # int64 [B*L], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor  # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: (
        torch.Tensor | None
    )  # int32, FA3's tile schedule on full-attention decode steps
    k_cache: torch.Tensor  # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor  # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor  # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor  # float32 [], value = e4m3 * v_scale
    page_table: (
        torch.Tensor
    )  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: (
        torch.Tensor
    )  # int32 [B], cached tokens per request; the block starts at this position
    config: Config


RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634
SMS = 132
MAX_BATCH = 128
# Co-resident clusters on H200 at two CTAs per SM (cudaOccupancyMaxActiveClusters, up to 112 KB of shared
# memory per CTA; research/attention_decode/micro/cluster_occ.py): a grid beyond this runs in two waves.
MAX_CLUSTERS = {16: 14, 8: 30, 4: 62, 2: 132}
# Clusters the block scheduler places one CTA per SM, measured with the decode kernel itself (micro/b89_stamps.py --cta
# --batch, sliding B 5-66): clusters of 16, 8, 4 and 2 alone up to 7, 15, 30 and 66 (micro/cluster_occ.py's capacities
# at 200 KB a CTA); clusters of 6 put two CTAs on 4-10 SMs from 18 clusters on and clusters of 3 on 1-7 SMs from 40 on,
# though cluster_occ.py's GPC layout leaves room for 21 and 43. A CTA sharing its SM finishes 1.4-2.9 us late.
MAX_CLUSTERS_ALONE = {16: 7, 8: 15, 6: 17, 4: 30, 3: 39, 2: 66}

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEVI __device__ __forceinline__
namespace cg = cooperative_groups;

namespace fda {
constexpr int POLY = 3;   // ex2_sat's polynomial degree

constexpr int NQ = 16;            // query heads (TP8)
constexpr int ROWB = 128;         // bytes per token per cache tensor: 2 KV heads x 64 FP8
constexpr int QKVW = 2304;        // bf16 per token in the fused projection output
constexpr int KOFF = 1024, VOFF = 1152, GOFF = 1280;
constexpr int SK = 32;            // keys per chunk
constexpr int STAGE = SK * ROWB * 2;  // 8 KB: 32 K rows, then 32 V rows
constexpr int PROW = 68;          // floats per partial row: O[64], m (log2), l, 2 pad
constexpr int MAXB = 128;
constexpr int NPAIR = 4;          // warp pairs per CTA (8 warps)
constexpr int NJMAX = 8;          // decode MODE 1 / 2: a pair's chunks whose slots the prologue fetches into shared memory
constexpr int DEC_HOLD = 2 * 132 * NPAIR;   // decode MODE 0: pair slots of one request (<= grid x NPAIR)

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;   // [32] RoPE inverse frequencies, as the reference computes them
  float* partial;
  __nv_bfloat16* out;
  int* counters;           // zero between calls: per-request (MODE 0) or per-rank (MODE 1) arrival counts
  float* acc;              // zero between calls: [b][128 rows][PROW] request b's additive O, l, out-of-range flag
  int B, max_pages, page_shift, window, kpr;
  float sc_log2;           // sm_scale * qk_scale_factor * log2(e)
  float eps;
  int rope;
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {   // global -> this CTA's shared memory
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEVI void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
DEVI void cp_async16s(uint32_t dst, const void* src) {   // to a 32-bit shared address (constant offsets fold into it)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
// One KV head's 64-byte half of a 128-byte cache row, the line's other half read by the other head's CTA: L2::128B fills
// the whole line on the miss, so that read finds it (or merges with the fill) instead of a second DRAM access.
DEVI void cp_async16s_h(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_async16s_nh(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
// The same, issued only where `on` (a predicate, not a branch region: ptxas keeps a row's copies in line with the others)
DEVI void cp_async16s_nhp(uint32_t dst, const void* src, int n, bool on) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %3, 0;\n @p cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n}"
               :: "r"(dst), "l"(src), "r"(n), "r"((int)on) : "memory");
}
DEVI void cp_async16s_n(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
// The KV gather reads every row once: its copies take an L2 evict_first policy (createpolicy), so the lines a call reads
// again (page-table lines, query rows, partials, gate rows) are not displaced by the stream's ~300-660 MB
DEVI void cp_async16s_pol(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
DEVI void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEVI void pair_sync(int pair) { asm volatile("bar.sync %0, 64;" :: "r"(1 + pair) : "memory"); }
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// 2^x for x = s sc - o on the FMA pipes (FA4's software exponential), from the raw score s: y = sat(s sc / 256 +
// (125 - o) / 256) is x clamped to [-125, 131] and moved to [0, 1] (x = 256 y - 125: the saturating FFMA is the scale
// FFMA and the clamp at once, no half-rate FMNMX, and takes a masked -inf to 2^-125, 0 in E4M3); n = rint(x) by the
// 1.5 * 2^23 rounding constant, f = x - n exactly by one more FFMA; 2^f on [-0.5, 0.5] by a degree-POLY polynomial
// (relative error 1.7e-3 / 7.5e-5: in simulation E4M3(P) differs from the SFU's on 1.1% / 0.05% of values, by one
// step, and the RMS error of E4M3(P) is unchanged to 4 digits); n added into the exponent bits. 8 / 7 instructions.
DEVI float ex2_sat(float s, float s256, float k) {
  float y;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(s), "f"(s256), "f"(k));
  constexpr float C = 12582912.f - 125.f;   // 1.5 * 2^23 - 125, exact
  const float t = fmaf(y, 256.f, C), f = fmaf(y, 256.f, C - t);
  const float q = POLY == 2 ? fmaf(fmaf(0.23842373490333557f, f, 0.7034376263618469f), f, 1.0004427433013916f)
                            : fmaf(fmaf(fmaf(0.055171120911836624f, f, 0.24260976910591125f), f, 0.6932609677314758f), f,
                                   0.9999281764030457f);
  return __int_as_float(__float_as_int(q) + (__float_as_int(t) << 23));
}
// Packed half-precision steps of the verify softmax (two scores a register, low half the even column).
DEVI uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t y; asm("max.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y; }
DEVI uint32_t e4m3x2h(uint32_t a) {   // two halves to two E4M3 bytes, the low half in the low byte (nearest even, saturating)
  uint16_t y;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(y) : "r"(a));
  return y;
}
DEVI uint32_t h2splat(float x) { const __half2 h = __float2half2_rn(x); return *reinterpret_cast<const uint32_t*>(&h); }
DEVI float f16r(float x) { return __half2float(__float2half_rn(x)); }
// x, y rounded to BF16, where SGLang's kernels hand BF16 activations on: FusedQKNorm's q and k (the normalized row rounded
// before RoPE too), the cache rows before E4M3, and FA3's output, which rms_norm_gate reads.
DEVI void bf16r2(float& x, float& y) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
  const uint32_t w = *reinterpret_cast<const uint32_t*>(&h);
  x = __uint_as_float(w << 16);
  y = __uint_as_float(w & 0xffff0000u);
}
template <int N> DEVI void bf16r_n(float* x) {
#pragma unroll
  for (int i = 0; i < N; i += 2) bf16r2(x[i], x[i + 1]);
}
// sin and cos of a RoPE angle: reduced by 2 pi in two FMAs (Cody-Waite), then the SFU on [-pi, pi]; within
// ~4e-7 of sincosf for |x| up to ~1e6, in 7 instructions and no slow path (whose code a cold launch pays to fetch).
DEVI void sincos_fast(float x, float& s, float& c) {
  const float k = rintf(x * 0.159154943091895336f);
  float r = fmaf(-k, 6.28318548202514648438f, x);
  r = fmaf(-k, -1.7484556000744487e-7f, r);
  __sincosf(r, &s, &c);
}
// Four floats to four E4M3 bytes, x0 in the lowest byte (round to nearest even, saturating).
DEVI uint32_t pack4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEVI uint16_t pack2(float x0, float x1) {   // two floats to two E4M3 bytes, x0 in the low byte
  uint16_t d;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(x1), "f"(x0));
  return d;
}
DEVI void unpack4(uint32_t w, uint32_t& lo, uint32_t& hi) {   // 4 FP8 -> bytes (0,1), (2,3) as f16x2
  asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
DEVI uint32_t pack_h2(float lo, float hi) { uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
DEVI uint32_t movt(uint32_t x) { uint32_t y; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y; }
DEVI void hmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t word(const uint4& u, int i) { return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w; }
DEVI void bf16x8_to_f32(const uint4& u, float* f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
// RMSNorm over 64 dims held 16 per lane by the 4 lanes of a quad.
DEVI void rms16(float* x, float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float r = rsqrtf(ss * (1.f / 64.f) + eps);
#pragma unroll
  for (int i = 0; i < 16; ++i) x[i] *= r;
}
// Interleaved RoPE of dims [16q, 16q+16): lane f holds cos/sin of frequency f at this position.
DEVI void rope16(float* x, int q, float cs, float sn) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float c = __shfl_sync(0xffffffffu, cs, 8 * q + i), s = __shfl_sync(0xffffffffu, sn, 8 * q + i);
    const float e = x[2 * i], o = x[2 * i + 1];
    x[2 * i] = e * c - o * s;
    x[2 * i + 1] = e * s + o * c;
  }
}
// K rows: 16-byte chunk c of row r sits at chunk c ^ ((r & 1) << 2); V rows: c ^ (((r >> 1) & 3) << 1)
// (conflict-free for the fragment loads below).
DEVI int kswz(int r, int c) { return r * ROWB + ((c ^ ((r & 1) << 2)) << 4); }
DEVI int vswz(int r, int c) { return r * ROWB + ((c ^ (((r >> 1) & 3) << 1)) << 4); }
DEVI long long slot_at(const int* pt, int pos, int shift) {   // cache row of position pos
  return ((long long)__ldg(pt + (pos >> shift)) << shift) + (pos & ((1 << shift) - 1));
}
// Even split of Tc units over G CTAs, in 32-bit arithmetic: Tc * G < 2^32 for any batch up to MAX_BATCH at
// contexts up to 1M (64-bit division is a ~100-instruction routine on the critical path).
DEVI int owner(int c, int Tc, int G) { return (int)(((unsigned)c * (unsigned)G + (unsigned)G - 1u) / (unsigned)Tc); }
DEVI int range_lo(int i, int Tc, int G) { return (int)((unsigned)i * (unsigned)Tc / (unsigned)G); }

// Arrive on a request's count once this CTA's partial is written: one thread, release and acquire at GPU
// scope after a barrier of the writers (CUTLASS's GenericBarrier pattern; no fence per thread). Returns
// the count before this arrival.
// A claim of one unit from a CTA counter in shared memory: atom.inc, not atom.add, which ptxas turns into a warp-aggregated
// atomic whose result is shuffled to the lanes at once (the warp then waits for the round trip right there); an increment
// with a bound it never reaches is the same claim and is not aggregated.
DEVI int atom_shared_claim(int* a) {
  int r;
  asm volatile("atom.shared.inc.u32 %0, [%1], 0x7fffffff;" : "=r"(r) : "r"(smem_u32(a)));
  return r;
}
DEVI int atom_relaxed_add(int* a, int v) { int r; asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(a), "r"(v) : "memory"); return r; }
DEVI int arrive_count(int* cnt) {
  int prev;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(cnt) : "memory");
  return prev;
}
// Additive partials (FoldAttention's declared reference): with the reference fixed at 0 for every CTA, a
// CTA's (O, l, m) adds as O 2^(m - 8) and l 2^(m - 8) (P carries 2^8), so partials of a request merge by
// red.global.add into one FP32 accumulator, spread over the CTAs as they finish, and the last CTA reads
// 64 + 2 floats per row instead of every partial. FP32 holds the terms while |m - 8| < 90 (scores span
// ~20 octaves here; beyond that, dec_add_scale below).
DEVI void red_add2(float* a, float x, float y) { asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(a), "f"(x), "f"(y) : "memory"); }
DEVI void red_add4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

// Decode's additive partials: the scale 2^(m - 8) of a row with sum l, 0 for an empty row and for one out of the
// additive range (out: only its regular partial, O with (m, l), is kept, and the merge adds it to the accumulator, a
// partial with reference 8). Regular partials of in-range rows are never read, so they aren't written.
DEVI float dec_add_scale(float m, float l, bool& out) {
  out = l > 0.f && !(fabsf(m - 8.f) < 90.f);
  return l > 0.f && !out ? ex2(m - 8.f) : 0.f;
}
// Folds partial (m2, l2, x[N]) into (M, Ls, a[N]) (an empty one, l2 = 0, changes nothing).
template <int N>
DEVI void fold_partial(float& M, float& Ls, float (&a)[N], float m2, float l2, const float (&x)[N]) {
  if (!(l2 > 0.f)) return;
  const float mn = fmaxf(M, m2), w = Ls > 0.f ? ex2(M - mn) : 0.f, w2 = ex2(m2 - mn);
  M = mn;
  Ls = fmaf(Ls, w, l2 * w2);
#pragma unroll
  for (int i = 0; i < N; ++i) a[i] = fmaf(a[i], w, x[i] * w2);
}

DEVI float2 sigmoid2(uint32_t gw) {   // sigmoids of two bf16 gate logits, low half first
  const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);
  return make_float2(__fdividef(1.f, 1.f + __expf(-g0)), __fdividef(1.f, 1.f + __expf(-g1)));
}

// How many CTAs hold units [cs, ce) of an even split of Tc units over G CTAs (those with empty ranges,
// when Tc < G, hold none), and the first of them.
DEVI int holders(int cs, int ce, int Tc, int G, int& i0) {
  i0 = owner(cs, Tc, G);
  const int i1 = owner(ce - 1, Tc, G);
  if (Tc >= G) return i1 - i0 + 1;
  int cnt = 0;
  for (int i = i0; i <= i1; ++i) cnt += range_lo(i, Tc, G) < range_lo(i + 1, Tc, G);
  return cnt;
}

// Decode MODE 0 is launched as clusters of 2, so the first G / 2 CTAs are the first CTA on each SM and the last G / 2 the
// second (the cluster dispatch fills every SM once before any twice; without clusters 8 of 132 SMs had it the other way:
// scratch/decfull/cluster_place.py), and a second CTA ran ~4-6% slower than its SM's first (scratch/decfull/dec_cmp.py).
// So the first half of the grid takes the first DEC_W1 / 2^16 of the flattened chunks and the second half the rest, each
// half split evenly. Only the speed depends on the placement: the split is a function of the CTA index alone.
constexpr unsigned DEC_W1 = 33751;   // (1 + 0.03) / 2 in 16-bit fixed point
// A request switch inside a CTA's range costs each of its pairs a stall (the flush, then the new query's load and RMSNorm
// before the next copies: +1.7..+2.9 us a crossing pair, dec_cmp.py), so the split counts DEC_VSW virtual units at the start
// of every request (as the verify split's VSW): request b occupies units [V_b, V_(b+1)), V_b = s_cum[b] + DEC_VSW b, and
// unit v maps to real chunk max(s_cum[b], v - DEC_VSW (b + 1)) of the request b that holds it.
constexpr int DEC_VSW = 8;
DEVI int dec_vreal(const int* s_cum, int B, int v) {
  int lo = 0, hi = B;   // largest b with V_b <= v
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_cum[mid] + DEC_VSW * mid <= v) lo = mid; else hi = mid - 1; }
  return lo == B ? s_cum[B] : max(s_cum[lo], v - DEC_VSW * (lo + 1));
}
struct Split2 {
  int Tc, T1, G2;
  DEVI Split2(int tc, int g) : Tc(tc), T1((int)(((unsigned long long)tc * DEC_W1) >> 16)), G2(g >> 1) {}
  DEVI int lo(int i) const { return i < G2 ? range_lo(i, T1, G2) : T1 + range_lo(i - G2, Tc - T1, G2); }
  DEVI int own(int c) const { return c < T1 ? owner(c, T1, G2) : G2 + owner(c - T1, Tc - T1, G2); }
  // how many CTAs hold units [cs, ce) (those with empty ranges hold none), and the first of them
  DEVI int holders(int cs, int ce, int& i0) const {
    i0 = own(cs);
    const int i1 = own(ce - 1);
    if (T1 >= G2 && Tc - T1 >= G2) return i1 - i0 + 1;
    int cnt = 0;
    for (int i = i0; i <= i1; ++i) cnt += lo(i) < lo(i + 1);
    return cnt;
  }
};

// Output = RMSNorm(o / l * v_scale) * sigmoid(gate) of 4 x N4 consecutive dims of one row: gw holds their
// gate logits (loaded before any store, so no load waits behind a store it might alias), and the row's
// other dims are on the `lanes` - 1 neighbouring lanes.
template <int N4>
DEVI void ver_out(const Params& p, float (&a)[4 * N4], float ls, int lanes, const uint2 (&gw)[N4], __nv_bfloat16* op, float vscale) {
  const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
#pragma unroll
  for (int i = 0; i < 4 * N4; ++i) a[i] *= inv;
  bf16r_n<4 * N4>(a);   // FA3's BF16 output, which rms_norm_gate reads
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4 * N4; ++i) ss = fmaf(a[i], a[i], ss);
  for (int sh = 1; sh < lanes; sh <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
  const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
  for (int i = 0; i < N4; ++i) {
    const float g0 = __uint_as_float(gw[i].x << 16), g1 = __uint_as_float(gw[i].x & 0xffff0000u);
    const float g2 = __uint_as_float(gw[i].y << 16), g3 = __uint_as_float(gw[i].y & 0xffff0000u);
    const __nv_bfloat162 v01 = __floats2bfloat162_rn(__fdividef(a[4 * i] * r, 1.f + __expf(-g0)), __fdividef(a[4 * i + 1] * r, 1.f + __expf(-g1)));
    const __nv_bfloat162 v23 = __floats2bfloat162_rn(__fdividef(a[4 * i + 2] * r, 1.f + __expf(-g2)), __fdividef(a[4 * i + 3] * r, 1.f + __expf(-g3)));
    *reinterpret_cast<uint2*>(op + 4 * i) = make_uint2(*reinterpret_cast<const uint32_t*>(&v01), *reinterpret_cast<const uint32_t*>(&v23));
  }
}
// Chunk prefix sums: ceil((cached + L) / CK) chunks over positions [kstart, seq + L), the block's new rows
// included (decode's new key is a row of its last chunk).
template <int CK, int L>
DEVI int chunks_of(int seq, int kstart) {
  return (seq + L - kstart + CK - 1) / CK;
}
template <int CK, int L>
DEVI void build_partition(const Params& p, int* s_cum, int* s_seq, int lane) {
  int run = 0;
  for (int base = 0; base < p.B; base += 32) {
    const int b = base + lane;
    const int seq = b < p.B ? p.seq_lens[b] : 0;
    const int kstart = p.window ? max(0, seq - p.window + 1) : 0;
    int x = b < p.B ? chunks_of<CK, L>(seq, kstart) : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (b < p.B) { s_seq[b] = seq; s_cum[b + 1] = run + x; }
    run += __shfl_sync(0xffffffffu, x, 31);
  }
  if (lane == 0) s_cum[0] = 0;
}

// MODE 0, warp 0, B <= 32: build_partition's prefix sums kept in registers (lane b < B: ex = s_cum[b]), then this CTA's chunk
// range [c0, c0 + n) and first request b0 by ballots over the lanes, published at out[0..2] before the CTA barrier: every
// thread's divisions and binary searches over shared memory after the barrier took 0.3-0.45 us of the startup
// (scratch/decfull/dec_cmp.py: "range known"), on the chain seq_lens -> page table -> KV rows.
template <int CK, int L>
DEVI void dec_range_w0(const Params& p, int* s_cum, int* s_seq, int lane, int* out) {
  const int seq = lane < p.B ? p.seq_lens[lane] : 0;
  const int kstart = p.window ? max(0, seq - p.window + 1) : 0;
  const int x = lane < p.B ? chunks_of<CK, L>(seq, kstart) : 0;
  int inc = x;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += y;
  }
  const int ex = inc - x;
  if (lane < p.B) { s_seq[lane] = seq; s_cum[lane + 1] = inc; }
  if (lane == 0) s_cum[0] = 0;
  const int Tc = __shfl_sync(0xffffffffu, inc, 31);   // lanes past B add nothing
  const int VT = Tc + DEC_VSW * p.B;   // the split's virtual units (dec_vreal), by a ballot instead of a binary search
  const Split2 sp(VT, (int)gridDim.x);
  auto vr = [&](int v) {
    if (v >= VT) return Tc;
    const int r = 31 - __clz(__ballot_sync(0xffffffffu, lane < p.B && ex + DEC_VSW * lane <= v));   // V_0 = 0 <= v
    return max(__shfl_sync(0xffffffffu, ex, r), v - DEC_VSW * (r + 1));
  };
  const int c0 = vr(sp.lo((int)blockIdx.x)), c1 = vr(sp.lo((int)blockIdx.x + 1));
  const int b0 = 31 - __clz(__ballot_sync(0xffffffffu, lane < p.B && ex <= c0));   // s_cum[0] = 0 <= c0
  if (lane == 0) { out[0] = c0; out[1] = c1 - c0; out[2] = b0; }
}

// A warp's state for one KV head h: S^T = K Q^T (M = 16 keys, N = 8 query heads, K = 64 dims) and
// O^T += V^T P^T (M = 64 dims, N = 8 query heads, K = 16 keys). Thread (g, t) = (lane >> 2, lane & 3).
// Dim permutation, the same for Q and K: k-step s, mma k {2t, 2t+1, 2t+8, 2t+9} <-> dims 16t + 4s + {0..3}.
// V^T rows: m-tile mi, row g <-> dim 8g + mi, row g + 8 <-> dim 8g + 4 + mi.
// The row sums come from the same MMA as O^T, as a fifth m-tile of ones (FA3's trick: the sums of the f16-rounded P
// that O^T weighs by, and no per-key adds or cross-lane reduction): l[c] = row sums of heads 2t + (c & 1).
struct Dec {
  uint32_t qb[4][2];   // Q^T B fragments [k-step][b0, b1]
  float m[2];          // running max, log2 units, of q heads 2t, 2t + 1
  float l[4];          // ones x P^T accumulator: l[e] (and l[2 + e]) = the sum of head 2t + e
  float o[4][4];       // O^T accumulators [dim m-tile][c0..c3]
};
constexpr uint32_t F16_ONES = 0x3C003C00u;   // two f16 1.0

DEVI void dec_init(Dec& s, const uint4 (&q)[2], int t, float eps, bool rope, float cs, float sn) {
  float x[16];
  bf16x8_to_f32(q[0], x);
  bf16x8_to_f32(q[1], x + 8);
  rms16(x, eps);
  bf16r_n<16>(x);   // FusedQKNorm's BF16 q: the normalized row is rounded before RoPE too
  if (rope) {
    rope16(x, t, cs, sn);
    bf16r_n<16>(x);
  }
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    s.qb[st][0] = pack_h2(x[4 * st], x[4 * st + 1]);
    s.qb[st][1] = pack_h2(x[4 * st + 2], x[4 * st + 3]);
  }
  s.m[0] = s.m[1] = -INFINITY;
  s.l[0] = s.l[1] = s.l[2] = s.l[3] = 0.f;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) s.o[mi][0] = s.o[mi][1] = s.o[mi][2] = s.o[mi][3] = 0.f;
}

DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEVI uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
// A lane's fragment offsets in a stage, the same for every chunk: K rows g + 8 i (i = 0..3) at byte chunk 4 h + t,
// kswz's swizzle bit is g's; V keys 16 ks + 2 t + {0, 1, 8, 9} at dims 8 g.., whose swizzle term is t's for all four.
DEVI uint32_t dec_koff(int h, int g, int t) { return kswz(g, 4 * h + t); }
DEVI uint32_t dec_voff(int h, int g, int t) { return SK * ROWB + vswz(2 * t, 4 * h + (g >> 1)) + (g & 1) * 8; }

// One 32-key chunk for KV head h at shared address st (+ the lane's offsets); keys at or past hi are masked. Every
// fragment is loaded at once, and V^T's permutes and conversions (independent of P) run under the QK MMAs and the row
// maxima, so P's MMAs follow P directly.
template <bool MASK>
DEVI void dec_chunk(Dec& s, uint32_t st, uint32_t koff, uint32_t voff, float sc, int hi, int g, int t) {
  uint4 kr[4];      // K rows g, g + 8, 16 + g, 24 + g
  uint2 vr[2][4];   // V keys 16 ks + 2 t + {0, 1, 8, 9}, dims 8 g .. 8 g + 7
#pragma unroll
  for (int i = 0; i < 4; ++i) kr[i] = lds128(st + koff + 1024 * i);
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    vr[ks][0] = lds64(st + voff + 2048 * ks);
    vr[ks][1] = lds64(st + voff + 2048 * ks + 128);
    vr[ks][2] = lds64(st + voff + 2048 * ks + 1024);
    vr[ks][3] = lds64(st + voff + 2048 * ks + 1152);
  }
  float S[2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {   // k-steps 0-1 and 2-3 in separate accumulators: MMA chains of 2, not 4
    const uint4 ka = kr[2 * mt], kb = kr[2 * mt + 1];
    float S2[4] = {0.f, 0.f, 0.f, 0.f};
    S[mt][0] = S[mt][1] = S[mt][2] = S[mt][3] = 0.f;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      uint32_t a0, a1, a2, a3;
      unpack4(word(ka, st), a0, a2);
      unpack4(word(kb, st), a1, a3);
      hmma(st < 2 ? S[mt] : S2, a0, a1, a2, a3, s.qb[st][0], s.qb[st][1]);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) S[mt][c] += S2[c];
    if (MASK) {
      if (16 * mt + g >= hi) S[mt][0] = S[mt][1] = -INFINITY;
      if (16 * mt + g + 8 >= hi) S[mt][2] = S[mt][3] = -INFINITY;
    }
  }
  // A[ks][i][mi]: fragment a_i of m-tile mi, the f16 pair (V[key][dim], V[key + 1][dim]) of keys 16 ks + 2 t (i = 0, 1)
  // or + 8 (i = 2, 3), dim 8 g + mi (i = 0, 2) or 8 g + 4 + mi (i = 1, 3)
  uint32_t A[2][4][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint2 v0 = vr[ks][0], v1 = vr[ks][1], v2 = vr[ks][2], v3 = vr[ks][3];
    unpack4(__byte_perm(v0.x, v1.x, 0x5140), A[ks][0][0], A[ks][0][1]); unpack4(__byte_perm(v0.x, v1.x, 0x7362), A[ks][0][2], A[ks][0][3]);
    unpack4(__byte_perm(v0.y, v1.y, 0x5140), A[ks][1][0], A[ks][1][1]); unpack4(__byte_perm(v0.y, v1.y, 0x7362), A[ks][1][2], A[ks][1][3]);
    unpack4(__byte_perm(v2.x, v3.x, 0x5140), A[ks][2][0], A[ks][2][1]); unpack4(__byte_perm(v2.x, v3.x, 0x7362), A[ks][2][2], A[ks][2][3]);
    unpack4(__byte_perm(v2.y, v3.y, 0x5140), A[ks][3][0], A[ks][3][1]); unpack4(__byte_perm(v2.y, v3.y, 0x7362), A[ks][3][2], A[ks][3][3]);
  }
  float mn[2], al[2];
  bool grew = false;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float mx = fmaxf(fmaxf(S[0][e], S[0][2 + e]), fmaxf(S[1][e], S[1][2 + e]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mn[e] = fmaxf(s.m[e], mx * sc);
    grew |= mn[e] > s.m[e] && s.m[e] > -INFINITY;   // while the max is -inf, O and l are zero: nothing to rescale
    al[e] = s.m[e] > -INFINITY ? ex2(s.m[e] - mn[e]) : 1.f;
    s.m[e] = mn[e];
  }
  if (__any_sync(0xffffffffu, grew)) {
#pragma unroll
    for (int c = 0; c < 4; ++c) s.l[c] *= al[c & 1];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      s.o[mi][0] *= al[0]; s.o[mi][2] *= al[0];
      s.o[mi][1] *= al[1]; s.o[mi][3] *= al[1];
    }
  }
  // P scaled by 2^8 (f16 subnormals then reach 2^-32 of the row max); l carries the same scale.
  const float o0 = mn[0] == -INFINITY ? 0.f : mn[0] - 8.f, o1 = mn[1] == -INFINITY ? 0.f : mn[1] - 8.f;
  uint32_t pb[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const float p0 = ex2(fmaf(S[mt][0], sc, -o0)), p1 = ex2(fmaf(S[mt][1], sc, -o1));
    const float p2 = ex2(fmaf(S[mt][2], sc, -o0)), p3 = ex2(fmaf(S[mt][3], sc, -o1));
    pb[mt][0] = movt(pack_h2(p0, p1));   // P^T[keys 16mt + 2t, +1][head g]
    pb[mt][1] = movt(pack_h2(p2, p3));   // P^T[keys 16mt + 8 + 2t, +1][head g]
  }
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) hmma(s.o[mi], A[ks][0][mi], A[ks][1][mi], A[ks][2][mi], A[ks][3][mi], pb[ks][0], pb[ks][1]);
    hmma(s.l, F16_ONES, F16_ONES, F16_ONES, F16_ONES, pb[ks][0], pb[ks][1]);
  }
}

// The warp's 8 rows (its KV head's query heads 2t + e, dims 8g..8g+7, m, l) at dst rows 0..7.
DEVI void dec_dump(const Dec& s, float* dst, int g, int t) {
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const float l = s.l[e];
    float* row = dst + (2 * t + e) * PROW;
    *reinterpret_cast<float4*>(row + 8 * g) = make_float4(s.o[0][e], s.o[1][e], s.o[2][e], s.o[3][e]);
    *reinterpret_cast<float4*>(row + 8 * g + 4) = make_float4(s.o[0][2 + e], s.o[1][2 + e], s.o[2][2 + e], s.o[3][2 + e]);
    if (g == 0) { row[64] = s.m[e]; row[65] = l; }
  }
}
// The warp's 8 rows added to the request's accumulator rows acc; (m, l) also at dst rows 0..7, and O there too for a
// row out of the additive range (dec_add_scale).
DEVI void dec_dump_add(const Dec& s, float* dst, float* acc, int g, int t) {
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const float l = s.l[e];
    float* row = dst + (2 * t + e) * PROW;
    bool out;
    const float f = dec_add_scale(s.m[e], l, out);
    if (out) {
      *reinterpret_cast<float4*>(row + 8 * g) = make_float4(s.o[0][e], s.o[1][e], s.o[2][e], s.o[3][e]);
      *reinterpret_cast<float4*>(row + 8 * g + 4) = make_float4(s.o[0][2 + e], s.o[1][2 + e], s.o[2][2 + e], s.o[3][2 + e]);
    }
    if (g == 0) { row[64] = s.m[e]; row[65] = l; }
    float* ar = acc + (2 * t + e) * PROW;
    red_add4(ar + 8 * g, s.o[0][e] * f, s.o[1][e] * f, s.o[2][e] * f, s.o[3][e] * f);
    red_add4(ar + 8 * g + 4, s.o[0][2 + e] * f, s.o[1][2 + e] * f, s.o[2][2 + e] * f, s.o[3][2 + e] * f);
    if (g == 0) red_add2(ar + 64, l * f, out ? 1.f : 0.f);
  }
}
// dec_dump_add for the CTA's last request at the end of the loop: the regular partial (m, l; O of an out-of-range row) to dst
// as there, and the additive terms (O f, l f, out flag) to the pair's staging rows srow in shared memory instead of
// red.adds, so the CTA sums its pairs' terms and sends one red.add a thread (the arrival's release then waits for 5x fewer).
DEVI void dec_dump_stage(const Dec& s, float* dst, float* srow, int g, int t) {
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const float l = s.l[e];
    float* row = dst + (2 * t + e) * PROW;
    bool out;
    const float f = dec_add_scale(s.m[e], l, out);
    if (out) {
      *reinterpret_cast<float4*>(row + 8 * g) = make_float4(s.o[0][e], s.o[1][e], s.o[2][e], s.o[3][e]);
      *reinterpret_cast<float4*>(row + 8 * g + 4) = make_float4(s.o[0][2 + e], s.o[1][2 + e], s.o[2][2 + e], s.o[3][2 + e]);
    }
    if (g == 0) { row[64] = s.m[e]; row[65] = l; }
    float* sr = srow + (2 * t + e) * PROW;
    *reinterpret_cast<float4*>(sr + 8 * g) = make_float4(s.o[0][e] * f, s.o[1][e] * f, s.o[2][e] * f, s.o[3][e] * f);
    *reinterpret_cast<float4*>(sr + 8 * g + 4) = make_float4(s.o[0][2 + e] * f, s.o[1][2 + e] * f, s.o[2][2 + e] * f, s.o[3][2 + e] * f);
    if (g == 0) *reinterpret_cast<float2*>(sr + 64) = make_float2(l * f, out ? 1.f : 0.f);
  }
}
DEVI void dec_stage_zero(float* srow, int lane) {   // the staging rows of a warp that holds none of the request's keys
#pragma unroll
  for (int i = 0; i < 4; ++i) {   // 8 rows x 16 float4
    const int e = lane + 32 * i;
    *reinterpret_cast<float4*>(srow + (e >> 4) * PROW + 4 * (e & 15)) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  if (lane < 8) *reinterpret_cast<float2*>(srow + lane * PROW + 64) = make_float2(0.f, 0.f);
}
// 8 rows that hold no keys: O zeroed too, since a merge weighs it by 0 and stale bytes could be NaN or Inf.
DEVI void dec_dump_empty(float* dst, int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {   // 8 rows x 16 float4
    const int e = lane + 32 * i;
    *reinterpret_cast<float4*>(dst + (e >> 4) * PROW + 4 * (e & 15)) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  if (lane < 8) { dst[lane * PROW + 64] = -INFINITY; dst[lane * PROW + 65] = 0.f; }
}

// Where a CTA-local chunk index lands: request b, chunk lc of it, and that request's geometry. Its keys are
// positions pos0() .. pos0() + 31; the last chunk holds the new key, at row seq - pos0().
struct Chunk {
  int b, lc, seq, kstart, ncb, ck;
  DEVI bool last() const { return lc == ncb - 1; }
  DEVI int pos0() const { return kstart + ck * lc; }
};
// A lane's row of a chunk: the cache row s of position min(pos0 + lane, seq), and (MODE 0, last chunk) the new
// token's key and value dims 2 lane, 2 lane + 1 of the warp's KV head, as bf16 pairs.
struct Slot {
  int s;   // 32 bits (one shuffle a row): 2^31 rows of 128 B would outgrow any GPU
  uint32_t k2, v2;
};

// The new token's key and value of KV head h (QK-norm, RoPE, FP8) at row r of a stage, lane holding dims
// 2 lane, 2 lane + 1 (k2, v2; cs, sn: RoPE of frequency lane at its position); also stored to cache row sl.
// Warp h reads only head h's bytes of a stage, so the row needs no barrier beyond the stage's own. The scales'
// reciprocals are taken here, not at kernel entry: an IEEE division waits for its operand, and its slow-path
// call stops ptxas from hoisting later loads above it, so at entry it would delay the seq_lens load by a
// whole cold load of k_scale.
DEVI void build_row(uint8_t* stage, const Params& p, int r, long long sl, int h, int lane, uint32_t k2, uint32_t v2,
                    float kscale, float vscale, float cs, float sn) {
  const float kinv = 1.f / kscale, vinv = 1.f / vscale;
  float k0 = __uint_as_float(k2 << 16), k1 = __uint_as_float(k2 & 0xffff0000u);
  float ss = fmaf(k0, k0, k1 * k1);
#pragma unroll
  for (int sh = 1; sh < 32; sh <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
  const float rn = rsqrtf(ss * (1.f / 64.f) + p.eps);
  k0 *= rn;
  k1 *= rn;
  bf16r2(k0, k1);   // FusedQKNorm's BF16 k: the normalized row is rounded before RoPE too
  if (p.rope) {
    const float e = k0;
    k0 = e * cs - k1 * sn;
    k1 = e * sn + k1 * cs;
    bf16r2(k0, k1);
  }
  // the cache rows as SGLang stores them: k and v in BF16, divided by the scales in BF16 when set (k / k_scale on a BF16
  // tensor), then E4M3; at scale 1 the division and its rounding change nothing
  float kx = k0, ky = k1, vx = __uint_as_float(v2 << 16), vy = __uint_as_float(v2 & 0xffff0000u);
  if (kinv != 1.f) { kx *= kinv; ky *= kinv; bf16r2(kx, ky); }
  if (vinv != 1.f) { vx *= vinv; vy *= vinv; bf16r2(vx, vy); }
  const uint16_t kq = pack2(kx, ky);
  const uint16_t vq = pack2(vx, vy);
  const int c = 4 * h + (lane >> 3), o = (2 * lane) & 15;
  *reinterpret_cast<uint16_t*>(stage + kswz(r, c) + o) = kq;
  *reinterpret_cast<uint16_t*>(stage + SK * ROWB + vswz(r, c) + o) = vq;
  *reinterpret_cast<uint16_t*>(p.k_cache + sl * ROWB + 64 * h + 2 * lane) = kq;
  *reinterpret_cast<uint16_t*>(p.v_cache + sl * ROWB + 64 * h + 2 * lane) = vq;
}

// Cluster inboxes: each CTA pushes its rows into their owner's inbox with st.async, the bytes counted on the owner's
// mbarrier (armed, by one thread before its cluster barrier arrival, for all of them), so an owner waits for its own rows
// only, and no cluster barrier sits between the last chunk and the output. `extra` arrivals besides the arming one: the
// CTA's own pushing warps, each arriving (release) once its rows for this CTA are stored locally (no async store targets
// the executing CTA), so the owner's acquire-wait covers them.
DEVI void inbox_arm_n(uint64_t* bar, uint32_t bytes, uint32_t extra) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(1u + extra) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
DEVI void inbox_arrive(uint64_t* bar) {   // a local arrival (release, CTA scope) on this CTA's inbox mbarrier
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void inbox_wait(uint64_t* bar) {
  asm volatile("{\n .reg .pred p;\n LAB_IN: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra LAB_IN;\n}"
               :: "r"(smem_u32(bar)) : "memory");
}
DEVI uint32_t mapa(uint32_t addr, int rank) {   // a shared address of this CTA, in cluster CTA rank
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI void st_async4(uint32_t addr, float x, float y, float z, float w, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(x), "f"(y), "f"(z), "f"(w), "r"(bar) : "memory");
}
DEVI void st_async2(uint32_t addr, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(x), "f"(y), "r"(bar) : "memory");
}
DEVI float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// Exchange through global memory: the buffer is zero between calls; a writer stores every 32-bit
// word as its bits + 1 (never 0: 0xFFFFFFFF is a NaN, in FP32 and as two FP16), the reader polls the words
// themselves until none is 0 (relaxed loads at GPU scope, each word single-copy atomic), decodes them and stores the
// zeros back for the next call. No fence, atomic or second read sits between a writer's last store and the reader.
DEVI uint32_t xenc(float x) { return __float_as_uint(x) + 1u; }
DEVI float xdec(uint32_t w) { return __uint_as_float(w - 1u); }
DEVI void st_relaxed2(uint32_t* a, uint32_t x, uint32_t y) {
  asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};" :: "l"(a), "r"(x), "r"(y) : "memory");
}
DEVI void st_relaxed4(uint32_t* a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
DEVI uint2 ld_relaxed2(const uint32_t* a) {
  uint2 v;
  asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory");
  return v;
}
DEVI uint4 ld_relaxed4(const uint32_t* a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory");
  return v;
}
DEVI void red_relaxed_add(int* a, int v) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(a), "r"(v) : "memory"); }
DEVI int ld_relaxed(const int* a) { int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
constexpr int ROW_TX = 64 * 4 + 8;   // bytes of a pushed row: 64 dims, then (m, l)
// Merge of the first n <= N partial rows (O, then m and l at 64, 65) for dims 2 lane, 2 lane + 1: the maxima first,
// then every row's loads and weight together (an empty row weighs 0).
template <int N, typename Row>
DEVI void merge_rows(Row row, int lane, float& M, float& Ls, float& a0, float& a1) {
  float mw[N], lw[N];
  M = -INFINITY;
#pragma unroll
  for (int r = 0; r < N; ++r) {
    const float2 ml = *reinterpret_cast<const float2*>(row(r) + 64);
    mw[r] = ml.x;
    lw[r] = ml.y;
    if (lw[r] > 0.f) M = fmaxf(M, mw[r]);
  }
  Ls = a0 = a1 = 0.f;
#pragma unroll
  for (int r = 0; r < N; ++r) {
    const float2 ow = *reinterpret_cast<const float2*>(row(r) + 2 * lane);
    const float w = lw[r] > 0.f ? ex2(mw[r] - M) : 0.f;
    Ls = fmaf(lw[r], w, Ls);
    a0 = fmaf(ow.x, w, a0);
    a1 = fmaf(ow.y, w, a1);
  }
}
// Decode's output of a row held 2 dims a lane (dims 2 lane, 2 lane + 1) with sum ls, sig its gates' sigmoids (see dec_out8).
DEVI void dec_out_row(const Params& p, float a0, float a1, float ls, float2 sig, __nv_bfloat16* op, float vs) {
  const float inv = ls > 0.f ? __fdividef(vs, ls) : 0.f;
  a0 *= inv;
  a1 *= inv;
  bf16r2(a0, a1);   // FA3's BF16 output, which rms_norm_gate reads
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int sh = 1; sh < 32; sh <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
  const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
  *reinterpret_cast<__nv_bfloat162*>(op) = __floats2bfloat162_rn(a0 * r * sig.x, a1 * r * sig.y);
}
// Merge of an owner's N inbox rows (O, then m and l at 64, 65), spread over the warp: lane (rg, dg) = (lane >> 3,
// lane & 7) takes rows rg, rg + 4, .. and dims 8 dg .. 8 dg + 7, and the four row groups meet by shuffles (a warp-wide
// chain of N maxima and N exponentials per lane was most of the owner's time). Every lane ends with dims 8 dg.. of the
// merged row (x), its maximum M and sum L; an empty row weighs 0.
template <int N, typename Row>
DEVI void merge_rows8(Row row, int lane, float& M, float& L, float (&x)[8]) {
  constexpr int R = (N + 3) / 4;
  const int rg = lane >> 3, dg = lane & 7;
  float mw[R], lw[R];
  float4 o[R][2];
  M = -INFINITY;
#pragma unroll
  for (int i = 0; i < R; ++i) {
    const int r = rg + 4 * i;
    float2 ml = make_float2(-INFINITY, 0.f);
    o[i][0] = o[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (N % 4 == 0 || r < N) {
      ml = *reinterpret_cast<const float2*>(row(r) + 64);
      o[i][0] = *reinterpret_cast<const float4*>(row(r) + 8 * dg);
      o[i][1] = *reinterpret_cast<const float4*>(row(r) + 8 * dg + 4);
    }
    mw[i] = ml.x;
    lw[i] = ml.y;
    if (lw[i] > 0.f) M = fmaxf(M, mw[i]);
  }
  M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
  M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
  L = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) x[k] = 0.f;
#pragma unroll
  for (int i = 0; i < R; ++i) {
    const float w = lw[i] > 0.f ? ex2(mw[i] - M) : 0.f;
    L = fmaf(lw[i], w, L);
    x[0] = fmaf(o[i][0].x, w, x[0]); x[1] = fmaf(o[i][0].y, w, x[1]); x[2] = fmaf(o[i][0].z, w, x[2]); x[3] = fmaf(o[i][0].w, w, x[3]);
    x[4] = fmaf(o[i][1].x, w, x[4]); x[5] = fmaf(o[i][1].y, w, x[5]); x[6] = fmaf(o[i][1].z, w, x[6]); x[7] = fmaf(o[i][1].w, w, x[7]);
  }
#pragma unroll
  for (int sh = 8; sh < 32; sh <<= 1) {
    L += __shfl_xor_sync(0xffffffffu, L, sh);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] += __shfl_xor_sync(0xffffffffu, x[k], sh);
  }
}
DEVI void sigmoid8(const uint4& gw, float (&sig)[8]) {   // sigmoids of 8 bf16 gate logits
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 s2 = sigmoid2(word(gw, i));
    sig[2 * i] = s2.x;
    sig[2 * i + 1] = s2.y;
  }
}
// Decode's output of a row held 8 dims a lane (dims 8 dg.., dg = lane & 7; the four lane groups hold copies) with sum ls,
// sig its gates' sigmoids: O = x v / ls in BF16 (FA3's output, which rms_norm_gate reads), the sum of squares over dg by
// three shuffles, and group 0 stores 16 bytes a lane.
DEVI void dec_out8(const Params& p, const float (&x)[8], float ls, const float (&sig)[8], __nv_bfloat16* op, float vs, int lane) {
  const float inv = ls > 0.f ? __fdividef(vs, ls) : 0.f;
  float y[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) y[k] = x[k] * inv;
  bf16r_n<8>(y);
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss = fmaf(y[k], y[k], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
  if (lane < 8) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 b = __floats2bfloat162_rn(y[2 * i] * r * sig[2 * i], y[2 * i + 1] * r * sig[2 * i + 1]);
      w[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    *reinterpret_cast<uint4*>(op) = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

// MODE 0: CTAs split the flattened chunk range evenly over the batch; each warp pair writes its
//         partial per request to slot ((cta + b) * NPAIR + pair), and the last CTA to arrive on a
//         request's count merges its partials.
// MODE 1: clusters of CS CTAs, p.kpr clusters per request, each CTA one contiguous slice; the CTA
//         pushes its merged partial for head q into the inbox of the cluster CTA that owns q (rank q % CS),
//         and once its inbox is full the owner writes the output (kpr == 1) or a partial (kpr > 1, merged
//         by the last of the kpr owners of each rank).
// MODE 2: no clusters: CS (< 16) CTAs a request (grid [CS, B]), each a contiguous slice of its chunks. The CTA merges its
//         pairs (as MODE 1), then stores its 16 rows (O, then m and l) to a zeroed global exchange as encoded words (xenc:
//         never 0) by relaxed stores; owner warp o of CTA rank polls head rank + o CS's CS rows until no word is 0 (later
//         rounds only the missing rows; the lines prefetched to L2 at entry), merges them, writes the output and zeroes
//         them. No fence, atomic or barrier sits between a CTA's rows and the owner; every CTA of a request waits only for
//         its request's CS CTAs, which never wait on another request (one wave: the plan keeps the grid within the SMs).
template <bool PS1, int MODE, int CS, int DP>
__global__ void __launch_bounds__(256, 2) fda_dec(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  // MODE 1: rank r owns heads r, r + CS, ... (own of them, at most OWN); its inbox holds a row of each from every rank
  constexpr int OWN = (16 + CS - 1) / CS, IN = MODE == 1 ? CS * OWN : 0;
  uint8_t* ring = smem;                                                      // [NPAIR][DP][STAGE]
  // MODE 1, after the loop: pair pp's 16 rows (warp h's 8 at row 8 h) at the start of its own ring
  float* inbox = reinterpret_cast<float*>(ring + NPAIR * DP * STAGE);        // MODE 1: [CS][OWN][PROW]
  uint64_t* inbar = reinterpret_cast<uint64_t*>(inbox + IN * PROW);          // MODE 1: the inbox's mbarrier
  int* s_cum = reinterpret_cast<int*>(inbar + (MODE == 1 ? 1 : 0));          // MODE 0: [MAXB + 1]
  int* s_seq = s_cum + MAXB + 1;                                             // MODE 0: [MAXB]
  int* s_merge = s_seq + MAXB;                                               // [0] count, [1..MAXB] requests this CTA merges,
                                                                             // [MAXB + 1] the slow path's slot count
  int* s_hold = s_merge + MAXB + 2;                                          // MODE 0: [<= grid * NPAIR] slots of a request
  int* s_next = s_hold + DEC_HOLD;                                           // MODE 0: the CTA's next unclaimed chunk
  int* s_ci = s_next + 1;                                                    // MODE 0: [NPAIR][4] each pair's next chunks
  int* s_rng = s_ci + 4 * NPAIR;                                             // MODE 0: warp 0's {c0, n, b0} (B <= 32)
  int* const s_slw = s_cum + 3 * MAXB + 3;                                   // MODE 1 / 2: [NPAIR][2][NJMAX][32] chunk slots

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int pair = warp >> 1, h = warp & 1;
  uint8_t* myring = ring + pair * DP * STAGE;
  // Shared addresses as 32-bit integers, taken once: a generic pointer's conversion inside a cluster kernel reads the
  // CTA's cluster id (S2R) at each use, on the copies' and the chunk loads' critical paths.
  const uint32_t myring_s = smem_u32(myring), koff = dec_koff(h, g, t), voff = dec_voff(h, g, t);
  const int shift = PS1 ? 0 : p.page_shift;

  // ---- this CTA's chunks: count n, and where chunk ci lands. The seq_lens load heads the kernel's chain of
  // dependent cold loads (seq_len -> page-table entries -> KV rows), so it is issued first, and every input that
  // doesn't depend on it is requested before anything waits for a load.
  int n = 0, c0 = 0, b0 = 0;
  int rank = 0, kc = 0;                  // MODE 1: rank in the cluster, cluster of the request (grid: [kpr CS, B])
  int seq1 = 0, kstart1 = 0, ncb1 = 0;   // MODE 1: the request's geometry
  uint4 qraw[2];
  uint4 gate8 = {};            // MODE 1, owner warps: gate logits of head rank + warp CS, dims 8 (lane & 7) .. + 7 (CS 16)
  uint32_t gate2 = 0;          // or dims 2 lane, 2 lane + 1 (CS < 16)
  uint32_t k2 = 0, v2 = 0;     // MODE 1: the new key and value (see Slot)
  float cs1 = 1.f, sn1 = 0.f;  // MODE 1: RoPE of frequency lane at position seq
  uint2 gate4 = {};            // MODE 2, owner warp o: gate logits of head rank + o CS, dims 4 (lane & 15) .. + 3
  if constexpr (MODE >= 1) {   // MODE 2 as MODE 1: [CS CTAs, B requests], rank = blockIdx.x, kc = 0
    rank = (int)(blockIdx.x % CS);
    kc = (int)(blockIdx.x / CS);
    b0 = (int)blockIdx.y;
    seq1 = __ldg(p.seq_lens + b0);
    const __nv_bfloat16* tok = p.qkv + (long long)b0 * QKVW;
    const uint4* qs = reinterpret_cast<const uint4*>(tok + (8 * h + g) * 64 + 16 * t);
    qraw[0] = qs[0]; qraw[1] = qs[1];
    k2 = *reinterpret_cast<const uint32_t*>(tok + KOFF + 64 * h + 2 * lane);
    v2 = *reinterpret_cast<const uint32_t*>(tok + VOFF + 64 * h + 2 * lane);
    if (rank + warp * CS < 16) {
      if constexpr (MODE == 2) gate4 = *reinterpret_cast<const uint2*>(tok + GOFF + (rank + warp * CS) * 64 + 4 * (lane & 15));
      else if constexpr (CS == 16) gate8 = *reinterpret_cast<const uint4*>(tok + GOFF + (rank + warp * CS) * 64 + 8 * (lane & 7));
      else gate2 = *reinterpret_cast<const uint32_t*>(tok + GOFF + (rank + warp * CS) * 64 + 2 * lane);
    }
    if (p.B == 1) {   // the request's whole page-table row into L2 while seq_lens is in flight, its CTAs a slice each: the
                      // window's entries are somewhere in it, and their load after seq_len then hits L2 (a cold hop less)
      const int lines = (p.max_pages + 31) >> 5, per = (lines + gridDim.x - 1) / gridDim.x;
      for (int i = blockIdx.x * per + threadIdx.x; i < min(lines, (blockIdx.x + 1) * per); i += blockDim.x)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p.page_table + 32LL * i));
    }
  } else {
    if (warp == 0) {
      if (p.B <= 32) dec_range_w0<SK, 1>(p, s_cum, s_seq, lane, s_rng);
      else build_partition<SK, 1>(p, s_cum, s_seq, lane);
    }
    if (threadIdx.x == 0) *s_next = 0;   // claims count from the first chunk past the static ones (see the MODE 0 loop)
  }
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float ifreq = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  if constexpr (MODE == 2) {
    // owner warp o < 16 / CS: its head's exchange lines (2 CS lines of rows, then the (m, l) words) into L2 now: after the
    // flush they are cold, and a poll that misses waits a DRAM trip (micro/b89_xchg.py, 16 rows: 0.99 -> 0.61 us from the
    // last row's stores to the poll's end with these prefetches and whole-sector stores)
    static_assert(MODE != 2 || (CS < 16 && 16 % CS == 0), "decode MODE 2: CS a divisor of 16 below 16");
    if (warp < 16 / CS) {
      const uint32_t* xo = reinterpret_cast<const uint32_t*>(p.acc);
      const uint32_t* xm = xo + (long long)p.B * 16 * CS * 64;
      const int q = rank + warp * CS;
      if (lane < 2 * CS)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(xo + ((long long)(b0 * 16 + q) * CS + (lane >> 1)) * 64 + 32 * (lane & 1)));
      else if (lane == 2 * CS)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(xm + (long long)(b0 * 16 + q) * CS * 2));
    }
  }
  if constexpr (MODE == 1) {
    // the other CS - 1 ranks' rows of each owned head by st.async, and the 8 warps' arrivals after their pushes (this
    // CTA's own rows are stored locally)
    if (threadIdx.x == 0) inbox_arm_n(inbar, (16 - rank + CS - 1) / CS * (CS - 1) * ROW_TX, 2 * NPAIR);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited on before the first push
    kstart1 = p.window ? max(0, seq1 - p.window + 1) : 0;
    ncb1 = chunks_of<SK, 1>(seq1, kstart1);
    if (p.rope) sincos_fast((float)seq1 * ifreq, sn1, cs1);
    int lo = 0, m = ncb1;   // this cluster's chunks [lo, lo + m) (no runtime division for one cluster a request)
    if (p.kpr > 1) {
      lo = range_lo(kc, ncb1, p.kpr);
      m = range_lo(kc + 1, ncb1, p.kpr) - lo;
    }
    c0 = lo + range_lo(rank, m, CS);
    n = lo + range_lo(rank + 1, m, CS) - c0;
  } else if constexpr (MODE == 2) {
    kstart1 = p.window ? max(0, seq1 - p.window + 1) : 0;
    ncb1 = chunks_of<SK, 1>(seq1, kstart1);
    if (p.rope) sincos_fast((float)seq1 * ifreq, sn1, cs1);
    c0 = range_lo(rank, ncb1, CS);
    n = range_lo(rank + 1, ncb1, CS) - c0;
  } else {
    __syncthreads();
    if (p.B <= 32) {   // warp 0's range (dec_range_w0)
      c0 = s_rng[0];
      n = s_rng[1];
      b0 = s_rng[2];
    } else {
      const Split2 sp(s_cum[p.B] + DEC_VSW * p.B, (int)gridDim.x);   // over the virtual units
      c0 = dec_vreal(s_cum, p.B, sp.lo((int)blockIdx.x));
      n = dec_vreal(s_cum, p.B, sp.lo((int)blockIdx.x + 1)) - c0;
      int lo = 0, hi = p.B - 1;   // first request of this CTA: largest b with s_cum[b] <= c0
      while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_cum[mid] <= c0) lo = mid; else hi = mid - 1; }
      b0 = lo;
    }
  }
  auto locate = [&](int ci) {   // MODE 0: a CTA spans few requests, so a scan from b0 is short
    Chunk c;
    if constexpr (MODE >= 1) {
      c.b = b0; c.lc = c0 + ci; c.seq = seq1; c.kstart = kstart1; c.ncb = ncb1;
    } else {
      const int at = c0 + ci;
      int b = b0;
      while (s_cum[b + 1] <= at) ++b;
      c.b = b; c.lc = at - s_cum[b]; c.seq = s_seq[b];
      c.kstart = p.window ? max(0, c.seq - p.window + 1) : 0;
      c.ncb = s_cum[b + 1] - s_cum[b];
    }
    c.ck = SK;
    return c;
  };

  // ---- the pair's pipeline: chunks ci = pair + NPAIR * j, DP stages, K rows by warp 0, V rows by warp 1
  const int nj = n > pair ? (n - pair + NPAIR - 1) / NPAIR : 0;
  const int njs = MODE >= 1 && PS1 && CS < 16 ? min(nj, NJMAX) : 0;   // chunks whose slots come from the prologue's
  // copies (not clusters of 16, i.e. decode 1 full: +0.5 us there with them, cause not found; its knock-out was worth -0.13)
  int* const slw = s_slw + (2 * pair + h) * (NJMAX * 32);
  auto load_slot = [&](int j) {   // this lane's row of chunk j (MODE 0: the new key with the last chunk, a chunk early)
    Slot sl{0, k2, v2};
    if (j < nj) {
      const Chunk c = locate(pair + NPAIR * j);
      const int pos = min(c.pos0() + lane, c.seq);
      const int* pt = p.page_table + (long long)c.b * p.max_pages;
      sl.s = PS1 ? __ldg(pt + pos) : (int)slot_at(pt, pos, shift);
      if (MODE == 0 && c.last()) {
        const __nv_bfloat16* tok = p.qkv + (long long)c.b * QKVW + 64 * h + 2 * lane;
        sl.k2 = *reinterpret_cast<const uint32_t*>(tok + KOFF);
        sl.v2 = *reinterpret_cast<const uint32_t*>(tok + VOFF);
      }
    }
    return sl;
  };
  auto issue = [&](int j, const Slot& sl) {   // cached rows; the new key's row built in place, rows past it zeroed
    if (j < nj) {
      const Chunk c = locate(pair + NPAIR * j);
      uint8_t* st = myring + (j % DP) * STAGE;
      const int nr = c.seq - c.pos0();   // the new key's row (>= SK: another chunk's)
      const uint8_t* src = (h ? p.v_cache : p.k_cache) + (lane & 7) * 16;
      const uint32_t dst = myring_s + (j % DP) * STAGE + h * (SK * ROWB);
      if (nr >= SK) {   // 32 cached rows
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int row = r * 4 + (lane >> 3), cc = lane & 7;
          const int sr = __shfl_sync(0xffffffffu, sl.s, row);
          cp_async16s(dst + (h ? vswz(row, cc) : kswz(row, cc)), src + (long long)sr * ROWB);
        }
      } else {   // never a copy into the row built below
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int row = r * 4 + (lane >> 3), cc = lane & 7;
          const int sr = __shfl_sync(0xffffffffu, sl.s, row);
          if (row != nr) cp_async16s_n(dst + (h ? vswz(row, cc) : kswz(row, cc)), src + (long long)sr * ROWB, row < nr ? 16 : 0);
        }
        float cs = cs1, sn = sn1;
        if (MODE == 0 && p.rope) sincos_fast((float)c.seq * ifreq, sn, cs);
        build_row(st, p, nr, __shfl_sync(0xffffffffu, sl.s, nr), h, lane, sl.k2, sl.v2, kscale, vscale, cs, sn);
      }
    }
    cp_commit();
  };
  Dec s;
  bool live = false;   // s holds keys of request cur_b
  int cur_b = MODE == 0 ? -1 : b0;
  auto flush = [&](int upto) {   // MODE 0: partials of requests [max(cur_b, b0), upto), empty but cur_b's
    for (int b = max(cur_b, b0); b < upto; ++b) {
      float* dst = p.partial + (((long long)(blockIdx.x + b) * NPAIR + pair) * 16 + 8 * h) * PROW;
      if (b == cur_b && live) dec_dump_add(s, dst, p.acc + ((long long)b * 128 + 8 * h) * PROW, g, t);
      else dec_dump_empty(dst, lane);
    }
  };
  if constexpr (MODE == 0) {
    // The CTA's chunks [c0, c0 + n) are shared by its NPAIR pairs: pair p takes chunks p + NPAIR k (k < 4), then claims one
    // chunk at a time from the CTA's counter s_next (a pair that runs ahead takes more, so neither a pair's extra chunk of an
    // uneven split nor its own slow stretch holds the CTA; claims only grow, so each pair still meets its requests in order).
    // Lane 0 of the K warp claims chunk j + 4 while it works on chunk j and stores the index into the pair's ring s_ci before
    // the next pair barrier, after which both warps read it: nothing waits for the atomic within the iteration that issued it.
    static_assert(DP == 3, "MODE 0's index ring holds chunks j + 3, j + 4");
    constexpr int ST = 4 * NPAIR;   // chunks given out statically
    const uint64_t kvpol = l2_evict_first();   // the KV rows are read once (as fda_ver SPLIT's)
    auto load_slot0 = [&](int ci) {   // this lane's row of chunk ci (the new key with a request's last chunk, a chunk early)
      Slot sl{0, k2, v2};
      if (ci < n) {
        const Chunk c = locate(ci);
        const int pos = min(c.pos0() + lane, c.seq);
        const int* pt = p.page_table + (long long)c.b * p.max_pages;
        sl.s = PS1 ? __ldg(pt + pos) : (int)slot_at(pt, pos, shift);
        if (c.last()) {
          const __nv_bfloat16* tok = p.qkv + (long long)c.b * QKVW + 64 * h + 2 * lane;
          sl.k2 = *reinterpret_cast<const uint32_t*>(tok + KOFF);
          sl.v2 = *reinterpret_cast<const uint32_t*>(tok + VOFF);
        }
      }
      return sl;
    };
    auto issue0 = [&](int j, int ci, const Slot& sl) {   // cached rows; the new key's row built in place, rows past it zeroed
      if (ci < n) {
        const Chunk c = locate(ci);
        uint8_t* st = myring + (j % DP) * STAGE;
        const int nr = c.seq - c.pos0();   // the new key's row (>= SK: another chunk's)
        const uint8_t* src = (h ? p.v_cache : p.k_cache) + (lane & 7) * 16;
        const uint32_t dst = myring_s + (j % DP) * STAGE + h * (SK * ROWB);
        if (nr >= SK) {   // 32 cached rows
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int row = r * 4 + (lane >> 3), cc = lane & 7;
            const int sr = __shfl_sync(0xffffffffu, sl.s, row);
            cp_async16s_pol(dst + (h ? vswz(row, cc) : kswz(row, cc)), src + (long long)sr * ROWB, kvpol);
          }
        } else {   // never a copy into the row built below
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int row = r * 4 + (lane >> 3), cc = lane & 7;
            const int sr = __shfl_sync(0xffffffffu, sl.s, row);
            if (row != nr) cp_async16s_n(dst + (h ? vswz(row, cc) : kswz(row, cc)), src + (long long)sr * ROWB, row < nr ? 16 : 0);
          }
          float cs = 1.f, sn = 0.f;
          if (p.rope) sincos_fast((float)c.seq * ifreq, sn, cs);
          build_row(st, p, nr, __shfl_sync(0xffffffffu, sl.s, nr), h, lane, sl.k2, sl.v2, kscale, vscale, cs, sn);
        }
      }
      cp_commit();
    };
    int* s_pci = s_ci + 4 * pair;
    {   // prologue: the slots of the first DP - 1 chunks together, then their copies
      Slot s0[DP - 1];
#pragma unroll
      for (int d = 0; d < DP - 1; ++d) s0[d] = load_slot0(pair + NPAIR * d);
#pragma unroll
      for (int d = 0; d < DP - 1; ++d) issue0(d, pair + NPAIR * d, s0[d]);
    }
    if (h == 0 && lane == 0) s_pci[3] = pair + 3 * NPAIR;   // chunk 3, read after the first pair barrier
    Slot pending = load_slot0(pair + NPAIR * (DP - 1));     // slots of chunk j + 2, the next to issue
    const float sc = p.sc_log2 * kscale;
    int claim = 0;   // K warp, lane 0: chunk j + 3 less ST (from iteration j - 1), stored into the ring at the top of iteration j
    int ci0 = pair, ci1 = pair + NPAIR, ci2 = pair + NPAIR * (DP - 1);   // chunks j, j + 1, j + 2
    for (int j = 0; ci0 < n; ++j) {
      const Chunk c = locate(ci0);
      if (c.b != cur_b || !live) {
        flush(c.b);
        const uint4* qs = reinterpret_cast<const uint4*>(p.qkv + (long long)c.b * QKVW + (8 * h + g) * 64 + 16 * t);
        qraw[0] = qs[0]; qraw[1] = qs[1];
        float cs = 1.f, sn = 0.f;
        if (p.rope) sincos_fast((float)c.seq * ifreq, sn, cs);
        dec_init(s, qraw, t, p.eps, p.rope, cs, sn);
        cur_b = c.b;
        live = true;
      }
      // chunk j + 3 (claimed in iteration j - 1, a chunk's math ago; chunk 3 is static), read by both warps after this barrier
      if (h == 0 && lane == 0 && j > 0) s_pci[(j + 3) & 3] = claim + ST;
      cp_wait<DP - 2>();
      pair_sync(pair);   // the partner's rows have landed, and both are done with chunk j - 1's stage
      issue0(j + DP - 1, ci2, pending);
      const int ci3 = s_pci[(j + 3) & 3];
      pending = load_slot0(ci3);
      if (h == 0 && lane == 0) claim = atom_shared_claim(s_next);   // chunk j + 4 (less ST)
      const uint32_t st = myring_s + (j % DP) * STAGE;
      const int hi = c.seq + 1 - c.pos0();   // keys past the new one are masked
      if (hi < SK) dec_chunk<true>(s, st, koff, voff, sc, hi, g, t);
      else dec_chunk<false>(s, st, koff, voff, sc, SK, g, t);
      ci0 = ci1; ci1 = ci2; ci2 = ci3;
    }
  } else {
  {   // prologue: slots of the first DP - 1 chunks together, then their copies. MODE 1 prepares its query while those
      // slots are in flight (after the copies its shuffles would queue behind them in the memory-instruction pipe),
      // except a single sliding request (clusters of 16 on a RoPE layer): there the copies are the critical path, the
      // query's RoPE would delay them, and the query is ready long before the rows land anyway (micro/dec_ab.py:
      // batched sliding -0.16..-0.22 us before the copies, decode 1 sliding +0.24 us). Clusters under 16 (batched
      // sliding) send the first chunk's copies before the query, its later chunks' after it (decode 16 / 32 sliding
      // -0.13 / -0.13 us against the query before every copy, micro/dec_ab.py).
    Slot s0[DP - 1];
#pragma unroll
    for (int d = 0; d < DP - 1; ++d) s0[d] = load_slot(d);
    if constexpr (PS1) {   // chunks DP - 1 .. njs - 1: their slots into this warp's words, the oldest cp.async group
      for (int jj = DP - 1; jj < njs; ++jj) {
        const Chunk c = locate(pair + NPAIR * jj);
        cp_async4(smem_u32(slw + 32 * jj + lane), p.page_table + (long long)c.b * p.max_pages + min(c.pos0() + lane, c.seq));
      }
      cp_commit();
    }
    constexpr int EARLY = MODE >= 1 && CS < 16 ? 1 : 0;   // chunks whose copies go out before the query's preparation
#pragma unroll
    for (int d = 0; d < EARLY; ++d) issue(d, s0[d]);
    if (MODE >= 1 && (CS < 16 || !p.rope)) {
      dec_init(s, qraw, t, p.eps, p.rope, cs1, sn1);
      live = true;
    }
#pragma unroll
    for (int d = EARLY; d < DP - 1; ++d) issue(d, s0[d]);
  }
  Slot pending = DP - 1 < njs ? Slot{0, k2, v2} : load_slot(DP - 1);   // slots of the next chunk to issue (past njs)
  const float sc = p.sc_log2 * kscale;
  for (int j = 0; j < nj; ++j) {
    const Chunk c = locate(pair + NPAIR * j);
    if (c.b != cur_b || !live) {
      float cs = cs1, sn = sn1;
      if (MODE == 0) {
        flush(c.b);
        const uint4* qs = reinterpret_cast<const uint4*>(p.qkv + (long long)c.b * QKVW + (8 * h + g) * 64 + 16 * t);
        qraw[0] = qs[0]; qraw[1] = qs[1];
        if (p.rope) sincos_fast((float)c.seq * ifreq, sn, cs);
      }
      dec_init(s, qraw, t, p.eps, p.rope, cs, sn);
      cur_b = c.b;
      live = true;
    }
    cp_wait<DP - 2>();
    pair_sync(pair);   // the partner's rows have landed, and both are done with chunk j - 1's stage
    // (the wait above also covers the prologue's slot group, older than every copy group)
    issue(j + DP - 1, j + DP - 1 < njs ? Slot{slw[32 * (j + DP - 1) + lane], k2, v2} : pending);
    if (j + DP >= njs) pending = load_slot(j + DP);
    const uint32_t st = myring_s + (j % DP) * STAGE;
    const int hi = c.seq + 1 - c.pos0();   // keys past the new one are masked
    if (hi < SK) dec_chunk<true>(s, st, koff, voff, sc, hi, g, t);
    else dec_chunk<false>(s, st, koff, voff, sc, SK, g, t);
  }
  }
  cp_wait<0>();

  if constexpr (MODE == 0) {
    if (cur_b < 0) cur_b = b0;
    const int b_last = n ? locate(n - 1).b : b0;
    const int q = threadIdx.x >> 4, d4 = 4 * (threadIdx.x & 15);   // in a merge: head q, dims d4..d4 + 3
    auto gate_of = [&](int b) { return *reinterpret_cast<const uint2*>(p.qkv + (long long)b * QKVW + GOFF + q * 64 + d4); };
    const uint2 gate0 = gate_of(b0), gate1 = gate_of(b_last);   // requested now, used after the arrivals
    flush(b_last);   // the requests before the CTA's last as in the loop; the last one's (where the pairs end) staged:
    pair_sync(pair);   // the partner is done with the pair's stages, where the staging rows go
    {
      float* srow = reinterpret_cast<float*>(myring) + 8 * h * PROW;   // the pair's [16][PROW] staging rows
      float* dst = p.partial + (((long long)(blockIdx.x + b_last) * NPAIR + pair) * 16 + 8 * h) * PROW;
      if (cur_b == b_last && live) dec_dump_stage(s, dst, srow, g, t);
      else { dec_dump_empty(dst, lane); dec_stage_zero(srow, lane); }
    }
    __syncthreads();
    {   // the CTA's sum of its pairs' terms of request b_last: one red.add a thread (head q, dims d4..; (l f, flag) at d4 = 0)
      const int qq = threadIdx.x >> 4, dd = 4 * (threadIdx.x & 15);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      float2 lf2 = make_float2(0.f, 0.f);
#pragma unroll
      for (int pp = 0; pp < NPAIR; ++pp) {
        const float* sr = reinterpret_cast<const float*>(ring + pp * DP * STAGE) + qq * PROW;
        const float4 x = *reinterpret_cast<const float4*>(sr + dd);
        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
        if (dd == 0) { const float2 y = *reinterpret_cast<const float2*>(sr + 64); lf2.x += y.x; lf2.y += y.y; }
      }
      float* ar = p.acc + ((long long)b_last * 128 + qq) * PROW;
      if (n > 0) {
        red_add4(ar + dd, v.x, v.y, v.z, v.w);
        if (dd == 0) red_add2(ar + 64, lf2.x, lf2.y);
      }
    }
    // ---- one arrival per request this CTA touched (lane k of warp 0 on request b0 + k); the last CTA to arrive merges
    __syncthreads();   // every partial of this CTA is written
    const Split2 sp(s_cum[p.B] + DEC_VSW * p.B, (int)gridDim.x);
    if (warp == 0) {
      int cnt = 0;
      for (int base = b0; n > 0 && base <= b_last; base += 32) {
        const int b = base + lane;
        int i0;
        const bool last = b <= b_last &&
                          arrive_count(p.counters + b) + 1 == sp.holders(s_cum[b] + DEC_VSW * (b + 1), s_cum[b + 1] + DEC_VSW * (b + 1), i0);
        const unsigned bal = __ballot_sync(0xffffffffu, last);
        if (last) s_merge[1 + cnt + __popc(bal & ((1u << lane) - 1u))] = b;
        cnt += __popc(bal);
      }
      if (lane == 0) s_merge[0] = cnt;
    }
    __syncthreads();
    // the merges: each request's accumulator rows are requested before the previous request's output, so a CTA that merges
    // several waits for one round trip, not one each
    const int nmg = s_merge[0];
    auto acc_of = [&](int k) { return p.acc + ((long long)s_merge[1 + k] * 128 + q) * PROW; };
    float4 vnx = make_float4(0.f, 0.f, 0.f, 0.f);
    float2 lnx = make_float2(0.f, 0.f);
    if (nmg > 0) { vnx = *reinterpret_cast<const float4*>(acc_of(0) + d4); lnx = *reinterpret_cast<const float2*>(acc_of(0) + 64); }
    for (int k = 0; k < nmg; ++k) {
      const int b = s_merge[1 + k];
      const uint2 gw[1] = {b == b_last ? gate1 : b == b0 ? gate0 : gate_of(b)};
      float* ar = acc_of(k);   // read, then left at zero
      const float4 va = vnx;
      const float2 lf = lnx;
      if (k + 1 < nmg) { vnx = *reinterpret_cast<const float4*>(acc_of(k + 1) + d4); lnx = *reinterpret_cast<const float2*>(acc_of(k + 1) + 64); }
      __syncwarp();
      *reinterpret_cast<float4*>(ar + d4) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d4 == 0) *reinterpret_cast<float2*>(ar + 64) = make_float2(0.f, 0.f);
      float a[4] = {va.x, va.y, va.z, va.w};
      if (!__syncthreads_or(lf.y != 0.f)) {
        ver_out<1>(p, a, lf.x, 16, gw, p.out + (long long)b * (NQ * 64) + q * 64 + d4, vscale);
        if (threadIdx.x == 0) p.counters[b] = 0;
        continue;
      }
      // a row out of the additive range: the accumulator (reference 8) and the out-of-range rows of the holders' pair
      // slots, the empty ones skipped
      if (warp == 0) {   // the non-empty pair slots, in order: lanes test 32 slots at a time
        int cnt = 0;
        const int i0 = sp.own(s_cum[b] + DEC_VSW * (b + 1)), i1 = sp.own(s_cum[b + 1] - 1 + DEC_VSW * (b + 1));
        for (int base = i0 * NPAIR; base < (i1 + 1) * NPAIR; base += 32) {
          const int sl = base + lane, i = sl / NPAIR;
          bool ok = sl < (i1 + 1) * NPAIR && sp.lo(i) < sp.lo(i + 1);
          const long long slot = (long long)(i + b) * NPAIR + sl % NPAIR;
          ok = ok && p.partial[(slot * 16) * PROW + 65] > 0.f;
          const unsigned bal = __ballot_sync(0xffffffffu, ok);
          if (ok) s_hold[cnt + __popc(bal & ((1u << lane) - 1u))] = (int)slot;
          cnt += __popc(bal);
        }
        if (lane == 0) s_merge[MAXB + 1] = cnt;   // its own word: s_merge[MAXB] is the 128th merged request's id
      }
      __syncthreads();
      const int np = s_merge[MAXB + 1];
      float M = lf.x > 0.f ? 8.f : -INFINITY, Ls = lf.x;   // the accumulator as a partial (reference 8)
      for (int k0 = 0; k0 < np; ++k0) {
        const float* row = p.partial + ((long long)s_hold[k0] * 16 + q) * PROW;
        const float2 ml = *reinterpret_cast<const float2*>(row + 64);
        if (!(ml.y > 0.f) || fabsf(ml.x - 8.f) < 90.f) continue;   // in range: already in the accumulator
        const float4 x = *reinterpret_cast<const float4*>(row + d4);
        const float xv[4] = {x.x, x.y, x.z, x.w};
        fold_partial(M, Ls, a, ml.x, ml.y, xv);
      }
      ver_out<1>(p, a, Ls, 16, gw, p.out + (long long)b * (NQ * 64) + q * 64 + d4, vscale);
      if (threadIdx.x == 0) p.counters[b] = 0;
      __syncthreads();   // s_hold is free again
    }
  } else if constexpr (MODE == 2) {
    // ---- the pairs merged in the CTA (as MODE 1), then the CTA's rows into the exchange (p.acc as words: [B][16 heads][CS]
    // [64] O, then [B][16][CS] (m, l)), every word as xenc (never 0) by a relaxed store, so an owner polling the words
    // themselves sees each one exactly when it lands; thread (q, d4) holds dims d4 .. d4 + 3 of head q, so a store
    // instruction covers two whole 256-byte rows
    uint32_t* xo = reinterpret_cast<uint32_t*>(p.acc);
    uint32_t* xm = xo + (long long)p.B * 16 * CS * 64;
    pair_sync(pair);   // the partner is done with the pair's stages, where its rows go
    {
      float* rows = reinterpret_cast<float*>(myring) + 8 * h * PROW;
      if (live) dec_dump(s, rows, g, t); else dec_dump_empty(rows, lane);
    }
    __syncthreads();
    {
      const int q = threadIdx.x >> 4, d4 = (threadIdx.x & 15) * 4;
      auto red_row = [&](int pp) { return reinterpret_cast<const float*>(ring + pp * DP * STAGE) + q * PROW; };
      float mw[NPAIR], lw[NPAIR], M = -INFINITY;
#pragma unroll
      for (int pp = 0; pp < NPAIR; ++pp) {
        const float* row = red_row(pp);
        mw[pp] = row[64];
        lw[pp] = row[65];
        if (lw[pp] > 0.f) M = fmaxf(M, mw[pp]);
      }
      float Ls = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int pp = 0; pp < NPAIR; ++pp) {
        const float4 ow = *reinterpret_cast<const float4*>(red_row(pp) + d4);
        const float w = lw[pp] > 0.f ? ex2(mw[pp] - M) : 0.f;
        Ls = fmaf(lw[pp], w, Ls);
        a[0] = fmaf(ow.x, w, a[0]); a[1] = fmaf(ow.y, w, a[1]);
        a[2] = fmaf(ow.z, w, a[2]); a[3] = fmaf(ow.w, w, a[3]);
      }
      const long long r = (long long)(b0 * 16 + q) * CS + rank;
      st_relaxed4(xo + r * 64 + d4, xenc(a[0]), xenc(a[1]), xenc(a[2]), xenc(a[3]));
      if (d4 == 0) st_relaxed2(xm + r * 2, xenc(M), xenc(Ls));
    }
    // ---- owner warp o < 16 / CS of head rank + o CS: lane (rr, dq) reads rows rr + 2 k (k < CS / 2), dims 4 dq .. 4 dq + 3
    // (a warp instruction two whole 256-byte rows), lane r < CS row r's (m, l). A lane's loads are all in flight together;
    // later rounds load only the rows a word of which was still 0
    constexpr int RPI = 2, K = (CS + RPI - 1) / RPI, KM = 1;
    if (warp >= 16 / CS) return;
    const int q = rank + warp * CS, w = 0, rr = lane >> 4, dq = lane & 15, d0 = 4 * dq;
    uint32_t* xr = xo + (long long)(b0 * 16 + q) * CS * 64 + d0;
    uint32_t* xmr = xm + (long long)(b0 * 16 + q) * CS * 2;
    uint4 o[K];
    uint2 ml[KM];
#pragma unroll
    for (int k = 0; k < K; ++k) o[k] = make_uint4(1u, 1u, 1u, 1u);   // xenc(0): a row past CS weighs 0
#pragma unroll
    for (int k = 0; k < KM; ++k) ml[k] = make_uint2(xenc(-INFINITY), 1u);
    // pieces still to read (a bit a row): later rounds load only the rows a word of which was still 0
    uint32_t need = 0u, needm = 0u;
#pragma unroll
    for (int k = 0; k < K; ++k) if (CS % RPI == 0 || rr + RPI * k < CS) need |= 1u << k;
#pragma unroll
    for (int k = 0; k < KM; ++k) if (lane + 32 * k < CS) needm |= 1u << k;
    for (;;) {
#pragma unroll
      for (int k = 0; k < K; ++k)
        if ((need >> k) & 1u) o[k] = ld_relaxed4(xr + (long long)(rr + RPI * k) * 64);
#pragma unroll
      for (int k = 0; k < KM; ++k)
        if ((needm >> k) & 1u) ml[k] = ld_relaxed2(xmr + 2 * (lane + 32 * k));
#pragma unroll
      for (int k = 0; k < K; ++k)
        if (o[k].x && o[k].y && o[k].z && o[k].w) need &= ~(1u << k);
#pragma unroll
      for (int k = 0; k < KM; ++k)
        if (ml[k].x && ml[k].y) needm &= ~(1u << k);
      if (__all_sync(0xffffffffu, (need | needm) == 0u)) break;
    }
    float mk[KM], lk[KM], M = -INFINITY;
#pragma unroll
    for (int k = 0; k < KM; ++k) {
      mk[k] = xdec(ml[k].x);
      lk[k] = xdec(ml[k].y);
      if (lk[k] > 0.f) M = fmaxf(M, mk[k]);
    }
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
    float wk[KM], L = 0.f;
#pragma unroll
    for (int k = 0; k < KM; ++k) {
      wk[k] = lk[k] > 0.f ? ex2(mk[k] - M) : 0.f;
      L = fmaf(lk[k], wk[k], L);
    }
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) L += __shfl_xor_sync(0xffffffffu, L, sh);
    float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < K; ++k) {   // row rr + RPI k: its weight is lane (row & 31)'s wk[row >> 5] (RPI k's multiple of 32 = k's)
      const float wr = __shfl_sync(0xffffffffu, wk[(RPI * k) >> 5], (rr + RPI * k) & 31);
      x[0] = fmaf(xdec(o[k].x), wr, x[0]);
      x[1] = fmaf(xdec(o[k].y), wr, x[1]);
      x[2] = fmaf(xdec(o[k].z), wr, x[2]);
      x[3] = fmaf(xdec(o[k].w), wr, x[3]);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) x[c] += __shfl_xor_sync(0xffffffffu, x[c], 16);   // the two row groups
    // RMSNorm(x v / L) * sigmoid(gate) of O in BF16 (see dec_out8); the gates' sigmoids and v_scale pinned here, not hoisted
    // to the gates' cold load at entry
    uint2 gw = gate4;
    float vs = vscale;
    asm volatile("" : "+r"(gw.x), "+r"(gw.y), "+f"(vs));
    const float2 s01 = sigmoid2(gw.x), s23 = sigmoid2(gw.y);
    const float inv = L > 0.f ? __fdividef(vs, L) : 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) x[c] *= inv;
    bf16r_n<4>(x);
    float ss = fmaf(x[0], x[0], fmaf(x[1], x[1], fmaf(x[2], x[2], x[3] * x[3])));
#pragma unroll
    for (int sh = 1; sh < 16; sh <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
    const float rn = rsqrtf(fmaf(ss, 1.f / 64.f, p.eps));
    if (rr == 0) {
      const __nv_bfloat162 v01 = __floats2bfloat162_rn(x[0] * rn * s01.x, x[1] * rn * s01.y);
      const __nv_bfloat162 v23 = __floats2bfloat162_rn(x[2] * rn * s23.x, x[3] * rn * s23.y);
      *reinterpret_cast<uint2*>(p.out + (long long)b0 * (NQ * 64) + q * 64 + d0) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&v01), *reinterpret_cast<const uint32_t*>(&v23));
    }
    // the exchange words zeroed again for the next call, after the output (stores issued ahead of the merge would queue its
    // shuffles behind them in the memory-instruction pipe): this lane's O words and (m, l) words (no other lane reads them)
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const int r = rr + RPI * k;
      if (CS % RPI == 0 || r < CS) *reinterpret_cast<uint4*>(xr + (long long)r * 64) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (w == 0) {
#pragma unroll
      for (int k = 0; k < KM; ++k) if (lane + 32 * k < CS) *reinterpret_cast<uint2*>(xmr + 2 * (lane + 32 * k)) = make_uint2(0u, 0u);
    }
  } else {
    // ---- merge the 8 warps (4 per KV head), push each head's row into the inbox of the CTA that owns it (rank
    // q % CS) with st.async: whole 256-byte rows (a warp's own rows, pushed unmerged, scatter 16-byte pieces over
    // four owners and land 1 us later)
    pair_sync(pair);   // the partner is done with the pair's stages, where its rows go
    {
      float* rows = reinterpret_cast<float*>(myring) + 8 * h * PROW;
      if (live) dec_dump(s, rows, g, t); else dec_dump_empty(rows, lane);
    }
    __syncthreads();
    const int q = threadIdx.x >> 4, d4 = (threadIdx.x & 15) * 4;   // 16 heads x 16 lanes of 4 dims
    auto red_row = [&](int pp) { return reinterpret_cast<const float*>(ring + pp * DP * STAGE) + q * PROW; };
    float mw[NPAIR], lw[NPAIR], M = -INFINITY;   // the row maxima first, so the weights don't chain
#pragma unroll
    for (int pp = 0; pp < NPAIR; ++pp) {
      const float* row = red_row(pp);
      mw[pp] = row[64];
      lw[pp] = row[65];
      if (lw[pp] > 0.f) M = fmaxf(M, mw[pp]);
    }
    float Ls = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int pp = 0; pp < NPAIR; ++pp) {   // every load in flight together: empty rows weigh 0
      const float4 ow = *reinterpret_cast<const float4*>(red_row(pp) + d4);
      const float w = lw[pp] > 0.f ? ex2(mw[pp] - M) : 0.f;
      Ls = fmaf(lw[pp], w, Ls);
      a[0] = fmaf(ow.x, w, a[0]); a[1] = fmaf(ow.y, w, a[1]);
      a[2] = fmaf(ow.z, w, a[2]); a[3] = fmaf(ow.w, w, a[3]);
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every owner's inbox is armed
    {
      const int oq = q % CS;
      if (oq == rank) {   // a head this CTA owns: its row straight into its own inbox slot (no async store to its own CTA)
        float* lrow = inbox + (rank * OWN + q / CS) * PROW;
        *reinterpret_cast<float4*>(lrow + d4) = make_float4(a[0], a[1], a[2], a[3]);
        if (d4 == 0) *reinterpret_cast<float2*>(lrow + 64) = make_float2(M, Ls);
      } else {
        const uint32_t row = mapa(smem_u32(inbox + (rank * OWN + q / CS) * PROW), oq), bar = mapa(smem_u32(inbar), oq);
        st_async4(row + 4 * d4, a[0], a[1], a[2], a[3], bar);
        if (d4 == 0) st_async2(row + 4 * 64, M, Ls, bar);
      }
      __syncwarp();   // the warp's local stores, then one release arrival on the own inbox (its owner warps acquire it)
      if (lane == 0) inbox_arrive(inbar);
    }
    const int own = (16 - rank + CS - 1) / CS;
    if constexpr (CS < 16) {
      // owner warp o: the cluster's row of head rank + o CS (the CTA's heads in parallel), each lane merging its 2 dims of
      // the CS (<= 8) rows; one cluster a request (kpr 1)
      if (warp >= own) return;
      const int o = warp, qo = rank + o * CS;
      const float2 sig = sigmoid2(gate2);
      inbox_wait(inbar);
      float a0, a1;
      merge_rows<CS>([&](int rr) { return inbox + (rr * OWN + o) * PROW; }, lane, M, Ls, a0, a1);
      dec_out_row(p, a0, a1, Ls, sig, p.out + (long long)b0 * (NQ * 64) + qo * 64 + 2 * lane, vscale);
    } else {   // CS 16: owner warp 0, 16 rows, 4 a lane group (merge_rows8)
      if (warp >= own) return;
      const int o = warp, qo = rank + o * CS, dg = lane & 7;
      __nv_bfloat16* op = p.out + (long long)b0 * (NQ * 64) + qo * 64 + 8 * dg;
      // The gates' sigmoids, taken while the rows are on their way: pinned between the push and the wait (an exponential
      // hoisted to its operand's load at entry stalls the warp there on a cold load)
      uint4 gw = gate8;
      float vs = vscale;
      asm volatile("" : "+r"(gw.x), "+r"(gw.y), "+r"(gw.z), "+r"(gw.w), "+f"(vs));
      float sig[8];
      sigmoid8(gw, sig);
      asm volatile("" :: "f"(sig[0]), "f"(sig[1]), "f"(sig[2]), "f"(sig[3]), "f"(sig[4]), "f"(sig[5]), "f"(sig[6]), "f"(sig[7]));
      inbox_wait(inbar);
      float x[8];
      merge_rows8<CS>([&](int rr) { return inbox + (rr * OWN + o) * PROW; }, lane, M, Ls, x);
      if (p.kpr == 1) {
        dec_out8(p, x, Ls, sig, op, vs, lane);
      } else {
        // The kpr clusters' rows of head qo meet in the zeroed exchange area (p.acc as words, [kc][16 heads][PROW]): every
        // cluster stores its merged row (O, m, l) as encoded words (xenc: never 0), counts in (a relaxed atomic: no
        // fence waits for the stores) and, while the count is on its way, loads the other clusters' rows; the last to
        // count in merges them (a word still 0 has not landed: read again) with its own as merge_rows8 does, writes the
        // output and leaves the area and the count at zero; the others are done. One round trip after the last
        // cluster's rows (the count's, the loads' alongside), and weights relative to the rows' own maxima keep every
        // sum in range (no additive reference, no fallback).
        uint32_t* xa = reinterpret_cast<uint32_t*>(p.acc) + (long long)b0 * p.kpr * 16 * PROW;
        {
          uint32_t* xr = xa + ((long long)kc * 16 + qo) * PROW;
          if (lane < 8) {   // lane groups hold copies of the row: group 0 stores it
            st_relaxed4(xr + 8 * dg, xenc(x[0]), xenc(x[1]), xenc(x[2]), xenc(x[3]));
            st_relaxed4(xr + 8 * dg + 4, xenc(x[4]), xenc(x[5]), xenc(x[6]), xenc(x[7]));
          }
          if (lane == 0) st_relaxed2(xr + 64, xenc(M), xenc(Ls));
        }
        int* cnt = p.counters + MAXB + b0 * 16 + qo;
        int arrived = 0;
        if (lane == 0) arrived = atom_relaxed_add(cnt, 1);
        const int rg = lane >> 3;   // lane group rg: the other clusters' rows j = rg + 4 i (cluster j, or j + 1 from kc on)
        auto other = [&](int i) { const int j = rg + 4 * i; return j < kc ? j : j + 1; };
        uint4 w0[4], w1[4];
        uint2 wml[4];
        auto poll = [&]() {
          bool landed = true;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int k = other(i);
            w0[i] = w1[i] = make_uint4(1u, 1u, 1u, 1u);   // an empty row: O 0, m -inf, l 0
            wml[i] = make_uint2(xenc(-INFINITY), 1u);
            if (rg + 4 * i < p.kpr - 1) {
              const uint32_t* xr = xa + ((long long)k * 16 + qo) * PROW;
              w0[i] = ld_relaxed4(xr + 8 * dg);
              w1[i] = ld_relaxed4(xr + 8 * dg + 4);
              wml[i] = ld_relaxed2(xr + 64);
            }
            landed = landed && w0[i].x && w0[i].y && w0[i].z && w0[i].w && w1[i].x && w1[i].y && w1[i].z && w1[i].w &&
                     wml[i].x && wml[i].y;
          }
          return landed;
        };
        bool landed = poll();
        if (__shfl_sync(0xffffffffu, arrived, 0) != p.kpr - 1) return;
        while (!__all_sync(0xffffffffu, landed)) landed = poll();
        __syncwarp();
#pragma unroll
        for (int i = 0; i <= 4; ++i) {   // every row zeroed again (this cluster's as i = 4, by group 0), and the count
          const int k = i < 4 ? other(i) : kc;
          if (i < 4 ? rg + 4 * i < p.kpr - 1 : rg == 0) {
            uint32_t* xr = xa + ((long long)k * 16 + qo) * PROW;
            *reinterpret_cast<uint4*>(xr + 8 * dg) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(xr + 8 * dg + 4) = make_uint4(0u, 0u, 0u, 0u);
            if (dg == 0) *reinterpret_cast<uint2*>(xr + 64) = make_uint2(0u, 0u);
          }
        }
        if (lane == 0) *cnt = 0;
        // the merge: this cluster's row (group 0) and the polled ones, the maxima first, every weight relative to them
        float mk[4], lk[4];
        float M2 = rg == 0 && Ls > 0.f ? M : -INFINITY;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          mk[i] = xdec(wml[i].x);
          lk[i] = xdec(wml[i].y);
          if (lk[i] > 0.f) M2 = fmaxf(M2, mk[i]);
        }
        M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, 8));
        M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, 16));
        const float w = rg == 0 && Ls > 0.f ? ex2(M - M2) : 0.f;
        float L2 = Ls * w, y[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) y[c] = x[c] * w;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float wi = lk[i] > 0.f ? ex2(mk[i] - M2) : 0.f;
          L2 = fmaf(lk[i], wi, L2);
          y[0] = fmaf(xdec(w0[i].x), wi, y[0]); y[1] = fmaf(xdec(w0[i].y), wi, y[1]);
          y[2] = fmaf(xdec(w0[i].z), wi, y[2]); y[3] = fmaf(xdec(w0[i].w), wi, y[3]);
          y[4] = fmaf(xdec(w1[i].x), wi, y[4]); y[5] = fmaf(xdec(w1[i].y), wi, y[5]);
          y[6] = fmaf(xdec(w1[i].z), wi, y[6]); y[7] = fmaf(xdec(w1[i].w), wi, y[7]);
        }
#pragma unroll
        for (int sh = 8; sh < 32; sh <<= 1) {
          L2 += __shfl_xor_sync(0xffffffffu, L2, sh);
#pragma unroll
          for (int c = 0; c < 8; ++c) y[c] += __shfl_xor_sync(0xffffffffu, y[c], sh);
        }
        dec_out8(p, y, L2, sig, op, vs, lane);
      }
    }
  }
}

template <bool PS1, int MODE, int CS, int DP>
void launch_dec(const Params& p, int grid, cudaStream_t stream) {
  constexpr int smem = NPAIR * DP * STAGE + (MODE == 1 ? CS * ((16 + CS - 1) / CS) * PROW * 4 + 8 : 0) +
                       (3 * MAXB + 3 + (MODE == 0 ? DEC_HOLD + 1 + 4 * NPAIR + 3 : NPAIR * 2 * NJMAX * 32)) * 4;
  auto kern = fda_dec<PS1, MODE, CS, DP>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (CS > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  // MODE 1: [kpr clusters of CS, B requests], so a CTA's request is blockIdx.y (no division before seq_lens)
  TORCH_CHECK(MODE == 0 || grid == p.B * p.kpr * CS, "decode cluster grid");
  TORCH_CHECK(MODE == 0 || CS == 16 || p.kpr == 1, "decode: several clusters a request only of 16");
  TORCH_CHECK(MODE == 0 || p.kpr <= 17, "decode: at most 17 clusters a request (the first polls 4 rows a lane group)");
  TORCH_CHECK(MODE == 0 || (long long)p.B * p.kpr * 16 <= 128LL * 128, "decode: the clusters' exchange rows exceed acc");
  TORCH_CHECK(MODE != 2 || (p.kpr == 1 && (long long)p.B * CS * 16 * 66 <= 128LL * 128 * 68), "decode MODE 2: exchange exceeds acc");
  cfg.gridDim = MODE >= 1 ? dim3((unsigned)(p.kpr * CS), (unsigned)p.B, 1) : dim3((unsigned)grid, 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeClusterDimension;
  attr1[0].val.clusterDim.x = MODE == 1 ? CS : 2;   // MODE 0: clusters of 2 only fix the placement (see Split2)
  attr1[0].val.clusterDim.y = 1;
  attr1[0].val.clusterDim.z = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = MODE == 2 ? 0 : 1;   // MODE 2: no cluster (a global exchange)
  TORCH_CHECK(MODE != 0 || grid % 2 == 0, "decode MODE 0: an even grid (clusters of 2)");
  cudaLaunchKernelEx(&cfg, kern, p);
}

// Sliding requests split by KV head (fda_dec1h; B <= 3, grid [2 CS, B]): two clusters of 16 a request, cluster hh attending
// KV head hh (query heads 8 hh .. 8 hh + 7) on the 64-byte halves of the rows. A CTA gathers 16 KB and attends its 128 keys with 4 warps, a 32-key chunk each
// (fda_dec MODE 1 gathered 32 KB a CTA and ran both heads' chunks two warps a sub-partition: the chunk math and the gather
// were most of decode 1 sliding's span). Each warp loads its own chunk, waits for its own copies (no pair barrier), and the
// warp holding the new key builds its row (head hh's half) in place; the CTA merges its 4 warps' rows, pushes head q's row to
// rank q of its cluster (ranks 0..7 own the 8 query heads), and each owner merges its 16 rows and writes the output.
template <bool PS1>
__global__ void __launch_bounds__(128, 1) fda_dec1h(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int CS = 16, W = 4;   // CTAs a cluster, warps a CTA (a chunk each: a window is 64 chunks)
  uint8_t* ring = smem;                                                    // [W][STAGE]: warp w's chunk (head hh's halves), then its rows
  float* inbox = reinterpret_cast<float*>(ring + W * STAGE);               // owners: [CS][PROW], a row from each rank
  uint64_t* inbar = reinterpret_cast<uint64_t*>(inbox + CS * PROW);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int rank = (int)(blockIdx.x % CS), hh = (int)(blockIdx.x / CS), b = (int)blockIdx.y;
  const bool owner = rank < 8;   // of query head 8 hh + rank
  const uint32_t st = smem_u32(ring + warp * STAGE), koff = dec_koff(hh, g, t), voff = dec_voff(hh, g, t);
  const int shift = PS1 ? 0 : p.page_shift;

  // ---- the request's inputs (ptxas issues seq_lens' load after the qkv loads and the prefetch loop; volatile loads
  // forcing seq_lens and the scales ahead of both measured neutral, as agent B's register-scoreboard remedies did)
  const int seq = __ldg(p.seq_lens + b);
  const __nv_bfloat16* tok = p.qkv + (long long)b * QKVW;
  const int* pt = p.page_table + (long long)b * p.max_pages;
  uint4 qraw[2];
  {
    const uint4* qs = reinterpret_cast<const uint4*>(tok + (8 * hh + g) * 64 + 16 * t);
    qraw[0] = qs[0]; qraw[1] = qs[1];
  }
  const uint32_t k2 = *reinterpret_cast<const uint32_t*>(tok + KOFF + 64 * hh + 2 * lane);
  const uint32_t v2 = *reinterpret_cast<const uint32_t*>(tok + VOFF + 64 * hh + 2 * lane);
  uint4 gate8 = {};
  if (owner && warp == 0) gate8 = *reinterpret_cast<const uint4*>(tok + GOFF + (8 * hh + rank) * 64 + 8 * (lane & 7));
  {   // the page-table row into L2 while seq_lens is in flight, a slice a CTA (2 CS CTAs: no runtime division)
    const int lines = (p.max_pages + 31) >> 5, per = (lines + 2 * CS - 1) / (2 * CS);
    for (int i = blockIdx.x * per + threadIdx.x; i < min(lines, ((int)blockIdx.x + 1) * per); i += blockDim.x)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(pt + 32LL * i));
  }
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float ifreq = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  // owners: the other 15 ranks' rows by st.async, and one local arrival (the warp that stores this CTA's own row)
  if (owner && threadIdx.x == 0) inbox_arm_n(inbar, (CS - 1) * ROW_TX, 1);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited on before the first push
  const int kstart = p.window ? max(0, seq - p.window + 1) : 0;
  const int ncb = chunks_of<SK, 1>(seq, kstart);
  const int c0 = range_lo(rank, ncb, CS), n = range_lo(rank + 1, ncb, CS) - c0;   // n <= W (64 chunks over 16 CTAs)

  // ---- warp w: chunk c0 + w, its rows gathered (lane (g, t): rows g + 8 j, 16-byte piece t of head hh's half), the new key's
  // row built in place, rows past it zeroed
  Dec s;
  const bool live = warp < n;
  if (live) {
    const int pos0 = kstart + SK * (c0 + warp), nr = seq - pos0;   // the new key's row (>= SK: another chunk's)
    const int pos = min(pos0 + lane, seq);
    const int sl = PS1 ? __ldg(pt + pos) : (int)slot_at(pt, pos, shift);
    float cs1 = 1.f, sn1 = 0.f;   // RoPE at position seq, behind the page-table load (only the new row and the query need it)
    if (p.rope) sincos_fast((float)seq * ifreq, sn1, cs1);
    const int c = 4 * hh + t;
    int sr[4];   // the four rows' slots, shuffled together
#pragma unroll
    for (int j = 0; j < 4; ++j) sr[j] = __shfl_sync(0xffffffffu, sl, g + 8 * j);
    uint32_t sb = st;   // the stage's shared address, kept in a register (not rematerialized from the cluster CTA id)
    asm volatile("" : "+r"(sb));
#pragma unroll
    for (int j = 0; j < 4; ++j) {   // predicated copies, no branch region a row: rows past the new key's zeroed, none into
      const int row = g + 8 * j;    // the new key's row (built below)
      const long long off = (long long)sr[j] * ROWB + 64 * hh + 16 * t;
      const int n16 = row < nr ? 16 : 0;
      cp_async16s_nhp(sb + kswz(row, c), p.k_cache + off, n16, row != nr);
      cp_async16s_nhp(sb + SK * ROWB + vswz(row, c), p.v_cache + off, n16, row != nr);
    }
    cp_commit();
    if (nr < SK) build_row(ring + warp * STAGE, p, nr, __shfl_sync(0xffffffffu, sl, nr), hh, lane, k2, v2, kscale, vscale, cs1, sn1);
    dec_init(s, qraw, t, p.eps, p.rope, cs1, sn1);
    cp_wait<0>();
    __syncwarp();   // every lane's copies (and the built row) visible to the warp
    dec_chunk<true>(s, st, koff, voff, p.sc_log2 * kscale, seq + 1 - pos0, g, t);
  }

  // ---- the 4 warps' rows merged in the CTA (thread (q, d4): query head 8 hh + q, dims d4 .. d4 + 3), then pushed to rank q
  {
    float* rows = reinterpret_cast<float*>(ring + warp * STAGE);
    __syncwarp();   // the warp's fragment loads are done with its stage, where its rows go
    if (live) dec_dump(s, rows, g, t); else dec_dump_empty(rows, lane);
  }
  __syncthreads();
  const int q = threadIdx.x >> 4, d4 = (threadIdx.x & 15) * 4;   // 8 heads x 16 lanes of 4 dims
  auto red_row = [&](int w) { return reinterpret_cast<const float*>(ring + w * STAGE) + q * PROW; };
  float mw[W], lw[W], M = -INFINITY;   // the row maxima first, so the weights don't chain
#pragma unroll
  for (int w = 0; w < W; ++w) {
    const float* row = red_row(w);
    mw[w] = row[64];
    lw[w] = row[65];
    if (lw[w] > 0.f) M = fmaxf(M, mw[w]);
  }
  float Ls = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int w = 0; w < W; ++w) {   // every load in flight together: empty rows weigh 0
    const float4 ow = *reinterpret_cast<const float4*>(red_row(w) + d4);
    const float wt = lw[w] > 0.f ? ex2(mw[w] - M) : 0.f;
    Ls = fmaf(lw[w], wt, Ls);
    a[0] = fmaf(ow.x, wt, a[0]); a[1] = fmaf(ow.y, wt, a[1]);
    a[2] = fmaf(ow.z, wt, a[2]); a[3] = fmaf(ow.w, wt, a[3]);
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every owner's inbox is armed
  if (q == rank) {   // a head this CTA owns: its row straight into its own inbox slot (no async store to its own CTA)
    float* lrow = inbox + rank * PROW;
    *reinterpret_cast<float4*>(lrow + d4) = make_float4(a[0], a[1], a[2], a[3]);
    if (d4 == 0) *reinterpret_cast<float2*>(lrow + 64) = make_float2(M, Ls);
  } else {
    const uint32_t row = mapa(smem_u32(inbox + rank * PROW), q), bar = mapa(smem_u32(inbar), q);
    st_async4(row + 4 * d4, a[0], a[1], a[2], a[3], bar);
    if (d4 == 0) st_async2(row + 4 * 64, M, Ls, bar);
  }
  if (owner && warp == (rank >> 1)) {   // the warp holding the own row's stores: one release arrival (its owner warp acquires)
    __syncwarp();
    if (lane == 0) inbox_arrive(inbar);
  }
  if (!owner || warp != 0) return;
  // ---- owner warp 0: the 16 rows of query head 8 hh + rank, 4 a lane group (merge_rows8), and the output
  const int dg = lane & 7;
  __nv_bfloat16* op = p.out + (long long)b * (NQ * 64) + (8 * hh + rank) * 64 + 8 * dg;
  uint4 gw = gate8;   // the gates' sigmoids while the rows are on their way (not hoisted to entry)
  float vs = vscale;
  asm volatile("" : "+r"(gw.x), "+r"(gw.y), "+r"(gw.z), "+r"(gw.w), "+f"(vs));
  float sig[8];
  sigmoid8(gw, sig);
  asm volatile("" :: "f"(sig[0]), "f"(sig[1]), "f"(sig[2]), "f"(sig[3]), "f"(sig[4]), "f"(sig[5]), "f"(sig[6]), "f"(sig[7]));
  inbox_wait(inbar);
  float x[8];
  merge_rows8<CS>([&](int rr) { return inbox + rr * PROW; }, lane, M, Ls, x);
  dec_out8(p, x, Ls, sig, op, vs, lane);
}

template <bool PS1>
void launch_dec1h(const Params& p, int grid, cudaStream_t stream) {
  constexpr int smem = 4 * STAGE + 16 * PROW * 4 + 16;
  auto kern = fda_dec1h<PS1>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  TORCH_CHECK(grid == 32 * p.B && p.B <= 3 && p.window > 0 && p.window <= 64 * SK, "decode by KV head: B <= 3 sliding, 2 x 16 CTAs a request");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(32, (unsigned)p.B, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeClusterDimension;
  attr1[0].val.clusterDim.x = 16;
  attr1[0].val.clusterDim.y = 1;
  attr1[0].val.clusterDim.z = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, p);
}

template <bool PS1>
void launch_dec_mode(const Params& p, int grid, int mode, int cs, cudaStream_t stream) {
  if (mode == 3) launch_dec1h<PS1>(p, grid, stream);   // one sliding request, by KV head
  else if (mode == 0) launch_dec<PS1, 0, 1, 3>(p, grid, stream);
  else if (mode == 2) {   // MODE 2 (no clusters, a global exchange): four CTAs a request (B 31..33)
    TORCH_CHECK(cs == 4, "decode MODE 2: only four CTAs a request are instantiated");
    launch_dec<PS1, 2, 4, 3>(p, grid, stream);
  }
  else if (cs == 16) launch_dec<PS1, 1, 16, 2>(p, grid, stream);   // one request (B = 1): the deeper prologue only queues
  else if (cs == 8) launch_dec<PS1, 1, 8, 3>(p, grid, stream);
  else if (cs == 6) launch_dec<PS1, 1, 6, 4>(p, grid, stream);   // B 16-17: 2-3 chunks a pair, all requested at once
  else if (cs == 4) launch_dec<PS1, 1, 4, 3>(p, grid, stream);
  else if (cs == 3) launch_dec<PS1, 1, 3, 3>(p, grid, stream);
  else launch_dec<PS1, 1, 2, 3>(p, grid, stream);
}

// ================================================================================================
// Verify blocks (q_len 8) on FP8 wgmma, warp-specialized:
//   warpgroup 2 (producer) only issues: per stage it gathers the 64 keys' K and V rows (cp.async, four
//     whole 128-byte lines per warp instruction, slots loaded a stage ahead from rows prefetched to L2, landing marked by
//     cp.async.mbarrier.arrive as CUTLASS's PipelineAsync does) and builds the block's new rows in
//     place (QK-norm, RoPE, FP8; also stored to the cache), never waiting for data;
//   warpgroup h in {0, 1} (consumer) attends KV head h, 64 rows = 8 tokens x 8 query heads,
//     pipelined as FA3: QK(s+1) and PV(s) are issued together; while they run the warpgroup writes
//     V_h^T of stage s + 1 (keys permuted so the score accumulators are P's A fragments), then the row
//     maxima of s + 1, O and l in FP32, and P(s+1).
//     S = Q_h K^T   wgmma m64n64k32 x 2, A = FP8 Q in registers (FA3's query precision)
//     O += P V      wgmma m64n72k32 x 2 on V^T plus 8 rows of ones, so the same MMA returns the row
//                   sums of the FP8-rounded P (P in [0, 256], FA3's Max_offset 8); each stage's
//                   product starts from zero and is added in FP32 (FP8 wgmma accumulates with ~14 bits).
constexpr int VK = 64;                   // keys per stage
constexpr int VL = 8;                    // tokens per verify block
constexpr int VT_ROWS = 72;              // V^T: 64 dims + 8 rows of ones
constexpr int DR = 8;                    // stages in the K/V ring
constexpr int VTB = VT_ROWS * ROWB;      // 9 KB
// EXACT: the verify softmax at the stock kernel's precision (FA3's FP8 path): S accumulated in FP32, row maxima in
// FP32, P = 2^x by the SFU or FA4's degree-3 polynomial (relative error 7.5e-5) and then rounded to E4M3. Otherwise:
// S accumulated in FP16 (wgmma .f16), packed f16 row maxima, P by a linear (Schraudolph) exponent (within 6.4% of 2^x
// before the E4M3 rounding): ~10% faster on batched full verify, below stock precision in its arithmetic but within the
// user's precision policy (2026-10-27, AGENTS.md; output errors are unchanged: numerics_2026-10-26.md). FLAG IT before any
// official run.
constexpr bool EXACT = false;   // the stock kernel's precision; false is the fast arithmetic described above
constexpr float PO = 8.0f;                         // P = 2^(x - m + PO): the row maximum at 2^PO
constexpr float TAU = EXACT ? 0.8f : 0.7f;         // octaves a score may pass the reference max: P stays below 448
// P by a linear exponent (Schraudolph, centred by D): with z = sat(Z1 + s nsc), nsc = -sc/64, z in [0.5, 1] where its
// f16 bits are linear in x = s sc - (m - PO), so C - 32 bits(z) per lane is 1024 (x - D + 15): the f16 bits of
// 2^(x - D) with a linear mantissa (within 6.4% of 2^x, z's 1/32-octave step included, against E4M3's own 6.25% rounding;
// research_2026-10-26.md 3.5, numerics_2026-10-26.md V2). x <= -14 and a masked -inf saturate at z = 1: P = 2^-14, 0 in
// E4M3. Two instructions a pair on the FMA pipes and no MUFU, whose queue the producer's cp.async share.
constexpr float LX_D = 0.0437f, LX_Z0 = 1.f - (14.f + LX_D) / 64.f, LX_ZP = LX_Z0 + (LX_D - PO) / 64.f;
constexpr uint32_t LX_C = 0x83da83d3u;   // (round(32 (0x3800 + (Z0 - 0.5) 2^11) + 15 1024) * 0x10001) mod 2^32
DEVI uint32_t hexp2_lin(uint32_t s2, uint32_t nsc2, uint32_t c1) {
  uint32_t z, r;
  asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(s2), "r"(nsc2), "r"(c1));
  asm("mad.lo.u32 %0, %1, 0xffffffe0, %2;" : "=r"(r) : "r"(z), "r"(LX_C));
  return r;
}
// The f16 constant of a row (its reference m) and the reference it really applies: P's scale is 2^(-64 c1), so a
// rescale between two references must use 64 (c1 - LX_ZP), not m (consistent to the bit).
DEVI float lx_c1(float m) { return m == -INFINITY ? 1.f : f16r(LX_ZP + m * (1.f / 64.f)); }
DEVI float lx_ref(float m) { return m == -INFINITY ? -INFINITY : 64.f * (lx_c1(m) - LX_ZP); }
// MODE 1 inbox rows: a sender's O / l in FP16 (128 B, in the sender thread's order: dims 8 i + 2 t, + 1 at word 8 t + i),
// then (m, l) in FP32 at byte 128; rows 144 B apart so each 16-byte piece is aligned.
constexpr int IROW = 144;

// Merge of N inbox rows (stride bytes apart) for dims 2 lane, 2 lane + 1: the maxima first, then every row's
// loads and weight l 2^(m - M) together (an empty row weighs 0).
template <int N>
DEVI void merge_rows_h(const uint8_t* row0, int stride, int lane, float& M, float& Ls, float& a0, float& a1) {
  float mw[N], lw[N];
  M = -INFINITY;
#pragma unroll
  for (int r = 0; r < N; ++r) {
    const float2 ml = *reinterpret_cast<const float2*>(row0 + r * stride + 128);
    mw[r] = ml.x;
    lw[r] = ml.y;
    if (lw[r] > 0.f) M = fmaxf(M, mw[r]);
  }
  Ls = a0 = a1 = 0.f;
  const int wo = 4 * (8 * (lane & 3) + (lane >> 2));
#pragma unroll
  for (int r = 0; r < N; ++r) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(row0 + r * stride + wo));
    const float w = lw[r] > 0.f ? lw[r] * ex2(mw[r] - M) : 0.f;
    Ls += w;
    a0 = fmaf(f.x, w, a0);
    a1 = fmaf(f.y, w, a1);
  }
}

DEVI int sw128(int r, int c) { return r * ROWB + ((c ^ (r & 7)) << 4); }
// A K-major, 128-byte swizzle wgmma descriptor (8-row groups 1024 B apart) kept as its low word: address >> 4 in bits
// 0..13 (shared memory < 256 KB, so offsets add without a carry out of them) and LBO 1 at bit 16; the high word (SBO 64,
// 128-byte swizzle) is the constant 0x40000040, joined in only at the wgmma. Offsets are then single 32-bit adds instead of 64-bit add/carry chains
// and their register copies (ptxas still moves both halves to uniform registers for each wgmma).
struct Desc {
  uint32_t lo;
  DEVI Desc operator+(int x) const { return Desc{lo + (uint32_t)x}; }
  DEVI operator uint64_t() const {
    uint64_t d;
    asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(0x40000040u));
    return d;
  }
};
DEVI Desc desc_of(uint32_t addr) { return Desc{((addr >> 4) & 0x3FFFu) | (1u << 16)}; }
#define WG_ACC8(d, b) "+f"(d[b + 0]), "+f"(d[b + 1]), "+f"(d[b + 2]), "+f"(d[b + 3]), "+f"(d[b + 4]), "+f"(d[b + 5]), "+f"(d[b + 6]), "+f"(d[b + 7])
DEVI void wgmma_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : WG_ACC8(d, 0), WG_ACC8(d, 8), WG_ACC8(d, 16), WG_ACC8(d, 24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
}
DEVI void wgmma_n72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, "
      "%18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
      : WG_ACC8(d, 0), WG_ACC8(d, 8), WG_ACC8(d, 16), WG_ACC8(d, 24), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
}
// S of a 128-key stage in one MMA per k-step: N = 128 keys (both 64-key halves, 16 KB of K rows contiguous), its
// accumulators exactly those of two N = 64 MMAs on the halves (d0: keys 0..63, d1: keys 64..127).
DEVI void wgmma_n128(float (&d0)[32], float (&d1)[32], const uint32_t (&a)[4], uint64_t desc, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
      "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
      "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
      "{%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
      : WG_ACC8(d0, 0), WG_ACC8(d0, 8), WG_ACC8(d0, 16), WG_ACC8(d0, 24),
        WG_ACC8(d1, 0), WG_ACC8(d1, 8), WG_ACC8(d1, 16), WG_ACC8(d1, 24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
}
// S of a 64-key half with Q from shared memory too (SS mode; frees Q's 8 registers): descriptors for Q (64 rows of
// one head, K-major, 128-byte swizzle, as the K rows) and K.
DEVI void wgmma_n64_ss(float (&d)[32], uint64_t adesc, uint64_t bdesc, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : WG_ACC8(d, 0), WG_ACC8(d, 8), WG_ACC8(d, 16), WG_ACC8(d, 24)
      : "l"(adesc), "l"(bdesc), "r"(accumulate));
}
#undef WG_ACC8
// S of 8 keys (MODE 2's extension keys 64..71 of the window's last unit; RA's tiny last stage): m64n8k32, FP32
// accumulator, register c: row r_(c >> 1), key 2 t + (c & 1), as the n64 layout's first block.
DEVI void wgmma_n8_ss(float (&d)[4], uint64_t adesc, uint64_t bdesc, int accumulate) {   // A = Q from shared memory
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(adesc), "l"(bdesc), "r"(accumulate));
}
DEVI void wgmma_n8(float (&d)[4], const uint32_t (&a)[4], uint64_t desc, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
}
// S = Q K^T with a half-precision accumulator: 16 registers of two scores each (row r0 / r1 alternating), half
// the registers and, downstream, half the softmax instructions of the FP32 accumulator.
#define WG_ACC8R(d, b) "+r"(d[b + 0]), "+r"(d[b + 1]), "+r"(d[b + 2]), "+r"(d[b + 3]), "+r"(d[b + 4]), "+r"(d[b + 5]), "+r"(d[b + 6]), "+r"(d[b + 7])
DEVI void wgmma_n64h_ss(uint32_t (&d)[16], uint64_t adesc, uint64_t bdesc, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "%16, %17, p, 1, 1;\n}\n"
      : WG_ACC8R(d, 0), WG_ACC8R(d, 8)
      : "l"(adesc), "l"(bdesc), "r"(accumulate));
}
DEVI void wgmma_n64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t desc, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
      : WG_ACC8R(d, 0), WG_ACC8R(d, 8)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
}
// The same over a 128-key stage: N = 128 in one MMA per k-step, registers 0..15 the first half's, 16..31 the second's.
DEVI void wgmma_n128h(uint32_t (&d0)[16], uint32_t (&d1)[16], const uint32_t (&a)[4], uint64_t desc, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : WG_ACC8R(d0, 0), WG_ACC8R(d0, 8), WG_ACC8R(d1, 0), WG_ACC8R(d1, 8)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
}
#undef WG_ACC8R
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEVI void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
// Pins registers at this point, so no access to them moves across the wait (or the zeroing) before it.
template <int N> DEVI void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
DEVI void fence_regs(uint32_t (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) asm volatile("" : "+r"(r[i >> 2][i & 3]) :: "memory");
}
DEVI void fence_regs(uint32_t (&r)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
DEVI void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra LAB_WAIT;\n}"
               :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
// The barrier's current phase also waits for this thread's earlier cp.async copies (no count of its own).
DEVI void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];" :: "r"(smem_u32(bar)) : "memory");
}
// base + slot * ROWB, written as a 32-bit carry chain so ptxas emits one IMAD.WIDE.U32 with the 64-bit addend (from
// (size_t)slot * 128 + base it emits a shift, a high-word multiply and a 64-bit add, the product shared by K and V)
DEVI const uint8_t* row_addr(const uint8_t* base, uint32_t slot) {
  uint32_t lo, hi;
  asm("{\n .reg .b32 bl, bh;\n mov.b64 {bl, bh}, %3;\n mad.lo.cc.u32 %0, %2, 128, bl;\n madc.hi.u32 %1, %2, 128, bh;\n}"
      : "=r"(lo), "=r"(hi) : "r"(slot), "l"(base));
  return reinterpret_cast<const uint8_t*>(((uint64_t)hi << 32) | lo);
}

// Stage geometry: request b, its stage lc (of ncb), positions from kstart + w lc (w keys a stage).
struct Cur {
  int b, lc, ncb, seq, kstart;
  const int* pt;   // the producer's page-table row of request b (the consumers never read it)
  DEVI int pos0(int w) const { return kstart + w * lc; }   // w keys a stage
};

// The 16 bf16 of this thread's piece of request b's new rows: token bj's key (bv = 0) or value, KV head bh, dims 16 bq..
DEVI void ver_piece(const Params& p, int b, int bj, int bv, int bh, int bq, uint4 (&r)[2]) {
  const __nv_bfloat16* src = p.qkv + ((long long)b * VL + bj) * QKVW + (bv ? VOFF : KOFF) + bh * 64 + bq * 16;
  r[0] = *reinterpret_cast<const uint4*>(src);
  r[1] = *reinterpret_cast<const uint4*>(src + 8);
}
// This thread's piece (r0, r1: ver_piece) of the block's new rows, at row brow of its stage, returned for the cache
// row of position seq + bj (stored after the stage is published: the proxy fence would wait for the store). The
// lanes in `mask` (whole quads) run it together.
DEVI uint4 ver_build(uint8_t* kd, uint8_t* vd, const Params& p, const Cur& x, int brow, unsigned mask,
                    int bj, int bv, int bh, int bq, float kinv, float vinv, const uint4& r0, const uint4& r1) {
  const int pos = x.seq + bj;
  float v[16];
  bf16x8_to_f32(r0, v);
  bf16x8_to_f32(r1, v + 8);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  float f = vinv;
  if (!bv) {
    const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= r;
    bf16r_n<16>(v);   // FusedQKNorm's BF16 k: the normalized row is rounded before RoPE too
    if (p.rope) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {   // cos / sin at the reference's float angle
        float sn, cs;
        sincos_fast((float)pos * __ldg(p.inv_freq + 8 * bq + i), sn, cs);
        const float e = v[2 * i], o = v[2 * i + 1];
        v[2 * i] = e * cs - o * sn;
        v[2 * i + 1] = e * sn + o * cs;
      }
      bf16r_n<16>(v);
    }
    f = kinv;
  }
  if (f != 1.f) {   // the cache rows as SGLang stores them: divided by the scale in BF16 when set, then E4M3
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= f;
    bf16r_n<16>(v);
  }
  const uint4 w = make_uint4(pack4(v[0], v[1], v[2], v[3]), pack4(v[4], v[5], v[6], v[7]), pack4(v[8], v[9], v[10], v[11]),
                             pack4(v[12], v[13], v[14], v[15]));
  *reinterpret_cast<uint4*>((bv ? vd : kd) + sw128(brow, 4 * bh + bq)) = w;
  fence_async();   // the wgmma reads the stage through the async proxy
  return w;
}
// MODE 2: ver_build from inputs requested earlier: the piece's 16 bf16 (r0, r1), and the (cos, sin) of its 8 RoPE angles
// (rt: frequencies 8 bq.. at its position) from the CTA's table; into half dh of row brow of its stage.
DEVI uint4 ver_build_rows(uint8_t* kd, uint8_t* vd, const Params& p, const float2* rt, int brow, unsigned mask, int bv, int dh,
                          int bq, const uint4& r0, const uint4& r1, float kinv, float vinv, uint8_t* kx, uint8_t* vtx) {
  float v[16];
  bf16x8_to_f32(r0, v);
  bf16x8_to_f32(r1, v + 8);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
  ss += __shfl_xor_sync(mask, ss, 1);
  ss += __shfl_xor_sync(mask, ss, 2);
  float f = vinv;
  if (!bv) {
    const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= r;
    bf16r_n<16>(v);   // FusedQKNorm's BF16 k: the normalized row is rounded before RoPE too
    if (p.rope) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {   // cos / sin at the reference's float angle
        const float2 a = rt[i];
        const float e = v[2 * i], o = v[2 * i + 1];
        v[2 * i] = e * a.x - o * a.y;
        v[2 * i + 1] = e * a.y + o * a.x;
      }
      bf16r_n<16>(v);
    }
    f = kinv;
  }
  if (f != 1.f) {   // the cache rows as SGLang stores them: divided by the scale in BF16 when set, then E4M3
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= f;
    bf16r_n<16>(v);
  }
  const uint4 w = make_uint4(pack4(v[0], v[1], v[2], v[3]), pack4(v[4], v[5], v[6], v[7]), pack4(v[8], v[9], v[10], v[11]),
                             pack4(v[12], v[13], v[14], v[15]));
  if (brow < VK) {
    *reinterpret_cast<uint4*>((bv ? vd : kd) + sw128(brow, 4 * dh + bq)) = w;
  } else if (!bv) {   // an extension key: row e of kx
    *reinterpret_cast<uint4*>(kx + sw128(brow - VK, 4 * dh + bq)) = w;
  } else {   // its value, transposed into column e of vtx: byte 4 (e / 2) + e % 2 of chunk 4 dh (the PV k-step's key order)
    const int e = brow - VK, kb = 4 * (e >> 1) + (e & 1);
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) vtx[sw128(16 * bq + i, 4 * dh) + kb] = (uint8_t)(ww[i >> 2] >> (8 * (i & 3)));
  }
  fence_async();   // the wgmma reads the stage through the async proxy
  return w;
}

// V_h^T of a stage as FA3 transposes FP8 V: ldmatrix.trans, byte permutes, stmatrix. Warp w4 of the
// warpgroup takes dims 16 w4..16 w4 + 15 and, per round r, the key groups 16 (2r)..16 (2r) + 15 and the next:
// ldmatrix.trans of 8 keys x 16 dims gives thread T keys 2j, 2j + 1 (j = T & 3) of dim pair T >> 2; the
// permutes pair them with keys 8 + 2j, 9 + 2j into the 4-key words of the PV k-step's key order (kappa =
// 4t + i <-> key 8 (i / 2) + 2t + (i % 2)), and stmatrix writes them as V^T rows. Lanes 16-31 swap their even
// and odd dims, so each stmatrix's 8 rows fall in 8 different 128-byte swizzle phases (conflict-free).
struct VtAddr { uint32_t ld[2], st[2]; uint32_t sel, selx; };
DEVI VtAddr vt_addr(int h, int w4, int lane) {
  VtAddr a;
  const int m8 = lane >> 3, row = lane & 7;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int key = 16 * (2 * r + (lane >> 4)) + 8 * (m8 & 1) + row;   // ldmatrix: lane -> matrix m8, row
    a.ld[r] = (uint32_t)sw128(key, 4 * h + w4);   // ld[1] = ld[0] + 4096 (32 keys on, same swizzle phase)
    const int dim = 16 * w4 + 2 * row + ((m8 & 1) ^ (row >= 4 ? 1 : 0));   // stmatrix: X (even) / Y (odd) rows
    a.st[r] = (uint32_t)sw128(dim, 4 * h + 2 * r + (lane >> 4));
  }
  // The selectors through a shuffle: ptxas otherwise rematerializes them (lane, compare, two moves, select, xor)
  // in every loop iteration.
  a.sel = __shfl_sync(0xffffffffu, lane >= 16 ? 0x7531u : 0x6420u, lane);
  a.selx = __shfl_sync(0xffffffffu, lane >= 16 ? 0x6420u : 0x7531u, lane);
  return a;
}
// The transpose in two halves, so the loads can go out early and their latency pass under other work: the
// ldmatrix results (two rounds of four registers), then the permutes and stmatrix.
DEVI void ver_transpose_ld(uint32_t vr, const VtAddr& a, uint32_t (&r)[2][4]) {
  const uint32_t b = vr + a.ld[0];   // one address: the second round is 4096 bytes on
#pragma unroll
  for (int i = 0; i < 2; ++i)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[i][0]), "=r"(r[i][1]), "=r"(r[i][2]), "=r"(r[i][3]) : "r"(b + 4096u * i));
}
DEVI void ver_transpose_st(uint32_t vt, const VtAddr& a, const uint32_t (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t x0 = __byte_perm(r[i][0], r[i][1], a.sel), y0 = __byte_perm(r[i][0], r[i][1], a.selx);
    const uint32_t x1 = __byte_perm(r[i][2], r[i][3], a.sel), y1 = __byte_perm(r[i][2], r[i][3], a.selx);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(vt + a.st[i]), "r"(x0), "r"(y0), "r"(x1), "r"(y1) : "memory");
  }
}
DEVI void ver_transpose_lo(uint32_t vr, uint32_t vt, const VtAddr& a) {   // keys 0..31 only (round 0)
  const uint32_t b = vr + a.ld[0];
  uint32_t r0, r1, r2, r3;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(b));
  const uint32_t x0 = __byte_perm(r0, r1, a.sel), y0 = __byte_perm(r0, r1, a.selx);
  const uint32_t x1 = __byte_perm(r2, r3, a.sel), y1 = __byte_perm(r2, r3, a.selx);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(vt + a.st[0]), "r"(x0), "r"(y0), "r"(x1), "r"(y1) : "memory");
}
DEVI void ver_transpose(uint32_t vr, uint32_t vt, const VtAddr& a) {
  const uint32_t b = vr + a.ld[0];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(b + 4096u * r));
    const uint32_t x0 = __byte_perm(r0, r1, a.sel), y0 = __byte_perm(r0, r1, a.selx);
    const uint32_t x1 = __byte_perm(r2, r3, a.sel), y1 = __byte_perm(r2, r3, a.selx);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(vt + a.st[r]), "r"(x0), "r"(y0), "r"(x1), "r"(y1) : "memory");
  }
}

// MODE 2 extension keys: unit keys 64 + 2 t + (c & 1) of rows r_(c >> 1), masked as ver_mask masks its keys
DEVI void ver_mask_x(float (&dx)[4], int w4, int t, int kend0, int kbeg0) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int k = 64 + 2 * t + (c & 1), jt = 2 * w4 + (c >> 1);
    if (k >= kend0 + jt || k < kbeg0 + jt) dx[c] = -INFINITY;
  }
}
// EXACT: the scores of a 64-key half in FP32, register 4 i + c: row r_(c >> 1), column 8 i + 2 t + (c & 1).
DEVI void ver_mask(float (&d)[32], int w4, int t, int kend0, int kbeg0) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int k = 8 * i + 2 * t + (c & 1), jt = 2 * w4 + (c >> 1);
      if (k >= kend0 + jt || k < kbeg0 + jt) d[4 * i + c] = -INFINITY;
    }
}
template <int HS>
DEVI void ver_rowmax(const float (&d)[HS][32], float (&mx)[2]) {
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] = fmaxf(d[0][4 * i + 2 * rr], d[0][4 * i + 2 * rr + 1]);
#pragma unroll
      for (int hh = 1; hh < HS; ++hh) a[i] = fmaxf(a[i], fmaxf(d[hh][4 * i + 2 * rr], d[hh][4 * i + 2 * rr + 1]));
    }
#pragma unroll
    for (int w = 4; w > 0; w >>= 1)
#pragma unroll
      for (int i = 0; i < w; ++i) a[i] = fmaxf(a[i], a[i + w]);
    a[0] = fmaxf(a[0], __shfl_xor_sync(0xffffffffu, a[0], 1));
    mx[rr] = fmaxf(a[0], __shfl_xor_sync(0xffffffffu, a[0], 2));
  }
}
// P = 2^(s sc - (m - 8)) as the PV MMA's A fragments (blocks 4ks..4ks+3 of the scores): in [0, 256] when m is the row
// maximum, below 448 while no score passes m + TAU. 6 of every 16 exponentials on the FMA pipes, the rest on the SFU.
// NEMU of every 16 exponentials on the FMA pipes (6: the two-warpgroup consumers' best; with four consumer warps a
// scheduler the MUFU queue is the cheaper side: 0, verify 32 / 16 full -4.9 / -4.6%), against the reference m - po.
template <int NEMU = 6>
DEVI void ver_p(const float (&d)[32], uint32_t (&pa)[2][4], const float (&m)[2], float sc, float po = PO) {
  static_assert(NEMU == 0 || NEMU == 2 || NEMU == 4 || NEMU == 6 || NEMU == 8, "exponential split");
  const float o0 = m[0] == -INFINITY ? 0.f : m[0] - po, o1 = m[1] == -INFINITY ? 0.f : m[1] - po;
  const float s256 = sc * (1.f / 256.f), k0 = (125.f - o0) * (1.f / 256.f), k1 = (125.f - o1) * (1.f / 256.f);   // ex2_sat's
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    float e[16];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = 4 * (4 * ks + u);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int j = 4 * u + c;
        const bool fma_pipe = NEMU == 8 ? j % 2 == 1 : NEMU == 6 ? (j % 4 == 3 || j % 8 == 1) : NEMU == 4 ? j % 4 == 3
                              : NEMU == 2 ? j % 8 == 1 : false;
        e[j] = fma_pipe ? ex2_sat(d[i + c], s256, c < 2 ? k0 : k1) : ex2(fmaf(d[i + c], sc, c < 2 ? -o0 : -o1));
      }
    }
    pa[ks][0] = pack4(e[0], e[1], e[4], e[5]);
    pa[ks][1] = pack4(e[2], e[3], e[6], e[7]);
    pa[ks][2] = pack4(e[8], e[9], e[12], e[13]);
    pa[ks][3] = pack4(e[10], e[11], e[14], e[15]);
  }
}
// The scores of a 64-key half in half precision: register 2 i + rr holds row r_rr (token 2 w4 + rr), columns
// 8 i + 2 t (low half) and 8 i + 2 t + 1 (high half), as the wgmma's f16 accumulator lays them out.
// Scores of keys at or past the token's position, or before its window, to -inf.
DEVI void ver_mask(uint32_t (&d)[16], int w4, int t, int kend0, int kbeg0) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      uint32_t keep = 0u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int k = 8 * i + 2 * t + e, jt = 2 * w4 + rr;
        if (!(k >= kend0 + jt || k < kbeg0 + jt)) keep |= 0xffffu << (16 * e);
      }
      d[2 * i + rr] = (d[2 * i + rr] & keep) | (0xfc00fc00u & ~keep);
    }
}
// Row maxima (raw scores) of a stage's HS halves for rows r0 / r1: packed maxima down to one register a row,
// then the rows' two candidates side by side, so the quad's two shuffles serve both rows.
template <int HS>
DEVI void ver_rowmax(const uint32_t (&d)[HS][16], float (&mx)[2]) {
  uint32_t a[2][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      a[rr][i] = d[0][2 * i + rr];
#pragma unroll
      for (int hh = 1; hh < HS; ++hh) a[rr][i] = hmax2(a[rr][i], d[hh][2 * i + rr]);
    }
#pragma unroll
  for (int w = 4; w > 0; w >>= 1)
#pragma unroll
    for (int i = 0; i < w; ++i) {
      a[0][i] = hmax2(a[0][i], a[0][i + w]);
      a[1][i] = hmax2(a[1][i], a[1][i + w]);
    }
  uint32_t x = hmax2(__byte_perm(a[0][0], a[1][0], 0x5410), __byte_perm(a[0][0], a[1][0], 0x7632));   // (r0, r1)
  x = hmax2(x, __shfl_xor_sync(0xffffffffu, x, 1));
  x = hmax2(x, __shfl_xor_sync(0xffffffffu, x, 2));
  const __half2 h = *reinterpret_cast<const __half2*>(&x);
  mx[0] = __low2float(h);
  mx[1] = __high2float(h);
}

// P = 2^(s sc + n), n = 8 - m (f16, exact: m is kept f16-representable), as the PV MMA's A fragments (blocks
// 4ks..4ks+3 of the scores), in half precision: one fma, one ex2 and one E4M3 conversion per two scores. P is in
// [0, 256] when m is the row maximum, and below 448 (E4M3's largest) while no score passes m + TAU.
constexpr uint32_t EMU = 0x0000u;   // pairs 8 ks + 2 u + rr of a half whose 2^x runs on the FMA pipes
DEVI void ver_p(const uint32_t (&d)[16], uint32_t (&pa)[2][4], uint32_t sc2, uint32_t n0, uint32_t n1) {
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    uint32_t e[8];   // e[2 u + rr]: block 4 ks + u, row rr
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      e[j] = e4m3x2h(hexp2_lin(d[8 * ks + j], sc2, j & 1 ? n1 : n0));
    }
    pa[ks][0] = e[0] | (e[2] << 16);
    pa[ks][1] = e[1] | (e[3] << 16);
    pa[ks][2] = e[4] | (e[6] << 16);
    pa[ks][3] = e[5] | (e[7] << 16);
  }
}

// The flattened split balances work, not stages: a CTA that switches requests pays ~3 stages (its partial,
// the next request's Q, an unpipelined first stage; stamps.py --set seg: 2-request CTAs ended ~4 us after the
// others). Request b occupies virtual units [V_b, V_{b+1}), V_b = s_cum[b] + VSW b, its first VSW units the
// switch; CTAs split the VT = Tc + VSW B units evenly, and virtual unit v maps to real stage
// max(s_cum[b], v - VSW (b + 1)) of the request b that holds it.
constexpr int VSW = 3;
constexpr int PTD = 4;   // SPLIT producer: page-table ring slots (entries copied PTD - 1 stages ahead)
DEVI int vreal(const int* s_cum, int B, int v) {
  int lo = 0, hi = B;   // largest b with V_b <= v
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_cum[mid] + VSW * mid <= v) lo = mid; else hi = mid - 1; }
  return lo == B ? s_cum[B] : max(s_cum[lo], v - VSW * (lo + 1));
}
// The flattened split's start, by warp 0 before the CTA barrier: the chunk prefix sums (s_cum, s_seq, read later by
// advance and the merge), this CTA's first real stage, its request and its stage count into s_c0 = {request, stage,
// stages of the request, seq_len, count}, from two ballots per bound over the lanes' prefixes when B <= 32 (the binary
// searches over shared memory after the barrier took ~1 us of a ~7 us startup: micro/stamps_t.py), then an L2 prefetch
// of the page-table lines of the CTA's first four stages, so the producer's first slot loads find them on their way.
template <int CK, int L>
DEVI void flat_start(const Params& p, int* s_cum, int* s_seq, int* s_c0, int lane, int shift) {
  int first, cnt, r0, c_r0, ncb0, seq0;
  if (p.B <= 32) {
    const bool live = lane < p.B;
    const int seq = live ? p.seq_lens[lane] : 0;
    const int x = live ? chunks_of<CK, L>(seq, p.window ? max(0, seq - p.window + 1) : 0) : 0;
    int inc = x;   // s_cum[lane + 1]
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += y;
    }
    if (live) { s_seq[lane] = seq; s_cum[lane + 1] = inc; }
    if (lane == 0) s_cum[0] = 0;
    const int Tc = __shfl_sync(0xffffffffu, inc, 31), VT = Tc + VSW * p.B, ex = inc - x;   // ex = s_cum[lane]
    const int vn = live ? inc + VSW * (lane + 1) : 0x7fffffff;   // V_(lane + 1): request lane + 1's first virtual unit
    auto real = [&](int v) {   // vreal(v): r requests start at or before v
      const int r = __popc(__ballot_sync(0xffffffffu, vn <= v)), cr = __shfl_sync(0xffffffffu, ex, r & 31);
      return r >= p.B ? Tc : max(cr, v - VSW * (r + 1));
    };
    first = real(range_lo(blockIdx.x, VT, gridDim.x));
    cnt = real(range_lo(blockIdx.x + 1, VT, gridDim.x)) - first;
    r0 = __popc(__ballot_sync(0xffffffffu, lane < p.B - 1 && inc <= first));   // the largest r with s_cum[r] <= first
    c_r0 = __shfl_sync(0xffffffffu, ex, r0);
    ncb0 = __shfl_sync(0xffffffffu, x, r0);
    seq0 = __shfl_sync(0xffffffffu, seq, r0);
  } else {
    build_partition<CK, L>(p, s_cum, s_seq, lane);
    __syncwarp();
    const int VT = s_cum[p.B] + VSW * p.B;
    first = vreal(s_cum, p.B, range_lo(blockIdx.x, VT, gridDim.x));
    cnt = vreal(s_cum, p.B, range_lo(blockIdx.x + 1, VT, gridDim.x)) - first;
    int lo = 0, hi = p.B - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_cum[mid] <= first) lo = mid; else hi = mid - 1; }
    r0 = lo;
    c_r0 = s_cum[lo];
    ncb0 = s_cum[lo + 1] - s_cum[lo];
    seq0 = s_seq[lo];
  }
  if (lane == 0) { s_c0[0] = r0; s_c0[1] = first - c_r0; s_c0[2] = ncb0; s_c0[3] = seq0; s_c0[4] = cnt; }
  const int e = (((p.window ? max(0, seq0 - p.window + 1) : 0) + CK * (first - c_r0)) >> shift) + 32 * lane;
  if (lane < 16 && cnt > 0 && e < ((seq0 + L + (1 << shift) - 1) >> shift))
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.page_table + (long long)r0 * p.max_pages + e));
}
// Flattened split (MODE 0, kpr == 0): the merge of request b, after the CTA's loop. b's holders are the CTAs i0 .. i0 + nh - 1
// whose units meet b's stages; its mergers are those whose last request is b (all but the last holder when that one goes
// on into b + 1), so no CTA merges two requests one after the other (that cost verify 32 full ~3 us). Merger j of nm merges
// rows of all nh partials, as merge_ra does (threads take 8 dims of a row, groups of rp rows split the holders, the last
// holder's first, groups combine by shuffles, then through shared memory), polls each word until it has landed (finish_fl
// writes them with no fence and no count) and zeroes it for the next call. Session c89: the shares go by tickets, in the
// mergers' order of arrival, the last merger to arrive merging nothing (static shares put the last merger's share, its cold
// code and the count's round trip after its own partial: the request's last step), and all 512 consumer threads take part
// with 6 partials in flight a round, so a share's rows of all ~9 holders come in one L2 round trip (~1 us at the tail,
// measured: 4 partials a round and 256 threads took 2-4 rounds one after another). This replaces a merge of all ~9 x 17 KB by the last holder to arrive, on one
// SM, after a GPU-scope release and a serial listing of the holders, with ~21 KB of cold code (micro/stamps_t.py). Out of
// line, so its code does not feed the register allocation and schedule of the consumers' stage loop: every change to an
// inline merge moved the loop by several us (micro/stamps_ab.py); out of line the same merge ran 1-1.7 us faster (ab.py).
__device__ __noinline__ void fl_merge(const __nv_bfloat16* qkv, __nv_bfloat16* out, int* counters, uint32_t* acc, int B,
                               float eps, float vscale, const int* s_cum, int* s_slot, int* s_flag, float* ring, int b) {
  const int tid = threadIdx.x, lane = tid & 31;
  uint32_t* const fml = acc + (long long)(gridDim.x + B) * (VL * NQ) * 32;   // [slot][128 rows][2 words]
  float* const red = ring;   // [512][10]: the ring is free after the loop
  const int VT = s_cum[B] + VSW * B, G = gridDim.x;
  int i0;
  const int nh = holders(s_cum[b] + VSW * (b + 1), s_cum[b + 1] + VSW * (b + 1), VT, G, i0);
  const int nm = VT >= G && nh > 1 && b + 1 < B && owner(s_cum[b + 1] + VSW * (b + 2), VT, G) == i0 + nh - 1 ? nh - 1 : nh;
  int j = (int)blockIdx.x - i0;
  if (VT < G) {   // tiny batches only: some CTAs have no units, so list the holders' slots
    asm volatile("bar.sync 15, 512;" ::: "memory");   // s_slot is free
    if (tid == 0)
      for (int i = i0, k = 0; k < nh; ++i)
        if (range_lo(i, VT, G) < range_lo(i + 1, VT, G)) {
          if (i == (int)blockIdx.x) s_flag[1] = k;
          s_slot[k++] = i + b;
        }
    asm volatile("bar.sync 15, 512;" ::: "memory");
    j = s_flag[1];
  }
  if (j >= nm) return;   // the last holder, merging b + 1 instead (uniform over the CTA)
  // A ticket (b's count): the last merger to arrive merges nothing, the others take a share each (all rows if nm = 1). The
  // last ticket resets the count for the next call, as nothing else touches it (a second count of the shares done put one
  // more atomic round trip, ~500 cycles at the tail, ahead of each share's exit).
  const int S = nm > 1 ? nm - 1 : 1;   // the shares
  asm volatile("bar.sync 15, 512;" ::: "memory");   // every thread has read the previous request's ticket
  if (tid == 0) {
    const int v = atom_relaxed_add(counters + b, 1);
    if (v == nm - 1) counters[b] = 0;
    s_slot[1003] = v;
  }
  asm volatile("bar.sync 15, 512;" ::: "memory");
  j = s_slot[1003];   // this CTA's share
  if (j >= S) return;   // the last merger to arrive (uniform over the CTA)
  // holder k's slot, the last holder first: its partial is the one written long ago when that CTA went on into b + 1
  auto slot = [&](int k) { return VT >= G ? i0 + (nh - 1 - k) + b : s_slot[nh - 1 - k]; };
  const int c = tid & 7, q = tid >> 3;
  const int r0 = (VL * NQ) * j / S, rows = (VL * NQ) * (j + 1) / S - r0;
  const int rp = rows > 32 ? 64 : rows > 16 ? 32 : rows > 8 ? 16 : rows > 4 ? 8 : rows > 2 ? 4 : rows > 1 ? 2 : 1, ng = 64 / rp;
  const int grp = q / rp, dbase = 32 * (c & 1) + 2 * (c >> 1);   // this thread's dims: dbase + 8 u, + 1
  auto gate = [&](int R, uint32_t (&gw)[4]) {
#pragma unroll
    for (int u = 0; u < 4; ++u)
      gw[u] = *reinterpret_cast<const uint32_t*>(qkv + ((long long)b * VL + (R >> 4)) * QKVW + GOFF + (R & 15) * 64 + dbase + 8 * u);
  };
  uint32_t gw0[4] = {0u, 0u, 0u, 0u};
  if (grp == 0 && (q & (rp - 1)) < rows) {
    gate(r0 + (q & (rp - 1)), gw0);
    if (c == 0) {   // the last holder's rows of this share (the leaver's: written long ago), from DRAM meanwhile
      const long long rw = (long long)slot(0) * (VL * NQ) + r0 + (q & (rp - 1));
      asm volatile("prefetch.global.L2 [%0];" :: "l"(acc + rw * 32));
      asm volatile("prefetch.global.L2 [%0];" :: "l"(fml + 2 * rw));
    }
  }
  const unsigned rmask = 0xffu << (lane & 24);   // the 8 lanes of this thread's row
  for (int base = 0; base < rows; base += 64) {   // one pass unless rows > 64 (then ng = 1)
    const int rr = base + (q & (rp - 1)), R = r0 + rr;
    const bool live = rr < rows;
    uint32_t gw[4] = {gw0[0], gw0[1], gw0[2], gw0[3]};
    if (base > 0 && live && grp == 0) gate(R, gw);
    float M = -INFINITY, L = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    auto fold = [&](float m2, float l2, const float (&a2)[8]) {   // a2: O / l of a partial, weighed by l2 here
      const float Mn = fmaxf(M, m2), x0 = ex2(M - Mn), x1 = ex2(m2 - Mn) * l2;
      M = Mn;
      L = L * x0 + x1;
#pragma unroll
      for (int e = 0; e < 8; ++e) a[e] = a[e] * x0 + a2[e] * x1;
    };
    for (int k0 = grp; k0 < nh; k0 += 6 * ng) {   // up to 6 partials a round (each round one L2 round trip)
      // Each partial is folded, and its O words zeroed for the next call, in the round its words are seen landed: at the tail
      // the request's last partial lands rounds after the others, and folding a round's partials only once all of them had
      // landed left ~1400 cycles of folds behind the last landing (micro/h95_stamps.py)
      unsigned pend = 0u;   // the thread's partials of this round not folded yet
#pragma unroll
      for (int u = 0; u < 6; ++u) pend |= (live && k0 + u * ng < nh ? 1u : 0u) << u;
      while (pend) {   // a word still 0 has not landed: read again
        uint4 ov[6];
        uint2 mw[6];
#pragma unroll
        for (int u = 0; u < 6; ++u) {
          ov[u] = make_uint4(0u, 0u, 0u, 0u);
          mw[u] = make_uint2(0u, 0u);
          if ((pend >> u) & 1u) {
            const long long rw = (long long)slot(k0 + u * ng) * (VL * NQ) + R;
            ov[u] = ld_relaxed4(acc + rw * 32 + 4 * c);
            mw[u] = ld_relaxed2(fml + 2 * rw);
          }
        }
#pragma unroll
        for (int u = 0; u < 6; ++u) {
          if (!(ov[u].x && ov[u].y && ov[u].z && ov[u].w && mw[u].x && mw[u].y)) continue;
          pend ^= 1u << u;
          *reinterpret_cast<uint4*>(acc + ((long long)slot(k0 + u * ng) * (VL * NQ) + R) * 32 + 4 * c) = make_uint4(0u, 0u, 0u, 0u);
          const float l2 = xdec(mw[u].y);
          if (!(l2 > 0.f)) continue;
          const uint32_t w[4] = {ov[u].x - 1u, ov[u].y - 1u, ov[u].z - 1u, ov[u].w - 1u};
          float a2[8];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
            a2[2 * e] = f.x;
            a2[2 * e + 1] = f.y;
          }
          fold(xdec(mw[u].x), l2, a2);
        }
      }
      __syncwarp(rmask);   // the row's 8 lanes have read its (m, l) words: zero them again
#pragma unroll
      for (int u = 0; u < 6; ++u)
        if (c == 0 && live && k0 + u * ng < nh)
          *reinterpret_cast<uint2*>(fml + 2 * ((long long)slot(k0 + u * ng) * (VL * NQ) + R)) = make_uint2(0u, 0u);
    }
    if (ng > 1) {
      auto fold_from = [&](float m2, float l2, const float (&a2)[8]) {   // a2 already weighed
        if (!(l2 > 0.f)) return;
        const float Mn = fmaxf(M, m2), x0 = ex2(M - Mn), x1 = ex2(m2 - Mn);
        M = Mn;
        L = L * x0 + l2 * x1;
#pragma unroll
        for (int e = 0; e < 8; ++e) a[e] = a[e] * x0 + a2[e] * x1;
      };
      auto shfl_fold = [&](int sh) {   // the group sh / 8 lanes away holds the same row and dims
        const float m2 = __shfl_xor_sync(0xffffffffu, M, sh), l2 = __shfl_xor_sync(0xffffffffu, L, sh);
        float a2[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) a2[e] = __shfl_xor_sync(0xffffffffu, a[e], sh);
        fold_from(m2, l2, a2);
      };
      if (rp == 1) shfl_fold(8);
      if (rp <= 2) shfl_fold(16);
      const int nw = rp < 4 ? 16 : ng, st = rp < 4 ? 32 : 8 * rp;   // holders of a (row, dims) left, their stride
      float* mine = red + tid * 10;
      mine[0] = M; mine[1] = L;
#pragma unroll
      for (int e = 0; e < 8; ++e) mine[2 + e] = a[e];
      asm volatile("bar.sync 15, 512;" ::: "memory");
      if (tid < st)
        for (int g2 = 1; g2 < nw; ++g2) {
          const float* o2 = red + (tid + st * g2) * 10;
          float a2[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) a2[e] = o2[2 + e];
          fold_from(o2[0], o2[1], a2);
        }
      asm volatile("bar.sync 15, 512;" ::: "memory");   // the scratch is free for the next pass
    }
    // RMSNorm(a / L * v_scale) * sigmoid(gate) of dims dbase + 8 u, + 1; the row's other dims on its 8 lanes
    const float inv = L > 0.f ? __fdividef(vscale, L) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) a[e] *= inv;
    bf16r_n<8>(a);   // FA3's BF16 output, which rms_norm_gate reads
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(a[e], a[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + eps);
    if (live && grp == 0) {
      __nv_bfloat16* orow = out + ((long long)b * VL + (R >> 4)) * (NQ * 64) + (R & 15) * 64 + dbase;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float g0 = __uint_as_float(gw[u] << 16), g1 = __uint_as_float(gw[u] & 0xffff0000u);
        *reinterpret_cast<__nv_bfloat162*>(orow + 8 * u) =
            __floats2bfloat162_rn(__fdividef(a[2 * u] * rn, 1.f + __expf(-g0)), __fdividef(a[2 * u + 1] * rn, 1.f + __expf(-g1)));
      }
    }
  }
}

// MODE 0: flattened, balanced over the batch; each CTA writes a partial per request it touches (fence-free, finish_fl),
// and the request's holders whose last request it is merge it, a share of its rows each (fl_merge). MODE 1: clusters
// of CS CTAs, p.kpr per request; rows pushed to their owner CTA, one cluster barrier, owners finish
// (kpr > 1: owners write partials, and the last of the kpr owners of each rank merges them).
// MODE 2 (one request, kpr = 1: sliding windows): one cluster of CS CTAs per KV head hc. The CTA's 64-key units of that
// head are split between its consumer warpgroups (warpgroup w takes every other unit, from the last down, so a unit
// holding only the block's new keys, which needs no cache rows, comes first), each fed by its own pair of producer
// warps with the head's 64-byte half rows, into half w of the ring rows (the layout MODE 1 gives head w), on barriers
// of its own; warpgroup 1 hands its 64-row partial to warpgroup 0 through shared memory, warpgroup 0 pushes the merged
// rows to their owners by st.async, and the owners (two warps a row) merge CS partials of each of their 64 / CS rows
// and write the output: no cross-cluster stage. Its prologue requests the length first (see there), its RoPE angles
// come from a per-CTA table, and it runs without setmaxnreg.
// NC consumer warpgroups: 4 on the batched full layers (MODE 0, 128-key stages), 2 otherwise. With 4, warpgroup 2 j + h
// takes KV head h and the 64-key half j of every ring stage, so each SM scheduler holds four consumer warps instead of two
// (at stock precision the consumers' per-warp latency chains were the bound: one warp issues at IPC ~0.32); the ring, its
// 128-key stages and the producer's work are unchanged. Each warpgroup keeps its own O / m / l and its own part of the
// V^T buffers (head h, half j), a slot is released by one arrival per consumer warp (16), and the two halves of a head meet
// in shared memory at each request's end (j = 1 hands O, l, m to j = 0, which finishes the request as before). 640 threads
// launch at 96 registers (65536 / 20 warps); setmaxnreg moves them to 104 for the consumers (Q in shared memory, so the
// 64-key consumer fits) and 64 for a leaner producer (4 x 128 x 104 + 128 x 64 = 96 x 640: the split must sum to the
// launch allocation, or the consumers' inc waits forever). The softmax knobs are re-swept for four warps a scheduler (KEMU,
// KPO, KTAU below). Same-process vs the two-warpgroup kernel (fda_v85): verify 32 / 16 full -5.3 / -5.3%; consumers alone
// -1.7 / -0.7%, and the full kernel 10 us above its consumer bound instead of 18 (ab.py with zero-fill / idle knock-outs).
// NC = 4 for the request-aligned sliding plan (RA: MODE 0, 64-key stages) too, as alternating stages (ALT): warpgroup
// 2 j + h takes KV head h and the CTA's stages j, j + 2, ... whole (no split overhead), with V^T buffers of its own. Same-
// process vs fda_v88 (micro/ab.py, the files' order rotated every rep, 120 reps): verify 32 sliding -3.5% [-5.2, -2.0]
// (8 stages a CTA: the alternating loop ends ~1 us earlier, the producer's stream then bounds it), verify 16 sliding -0.8%
// (4 stages: within the noise). MODE 1 (verify 1 full) compiles the same way (ver_nc 4 for MODE 1) and is correct
// (review_mode1, review_v65), but measured neutral (+0.2% [-1.6, +2.3]): its loop ends ~1 us earlier, its 640-thread
// cluster CTAs start ~0.3-0.7 us later and the in-CTA merge of the last stage's warpgroup is on the critical path, so it
// stays on two warpgroups.
template <int MODE, int HS> constexpr int ver_nc() { return MODE == 2 ? 2 : 4; }
template <bool PS1, int MODE, int CS, int HS>
__global__ void __launch_bounds__(128 * (ver_nc<MODE, HS>() + 1), 1) fda_ver(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int NC = ver_nc<MODE, HS>(), NT = 128 * (NC + 1);   // consumer warpgroups; threads
  // A stage is HS halves of VK = 64 keys (full layers take 128-key stages: one barrier, wait and rescale
  // vote per 128 keys; sliding windows keep 64 for balance over their 33 stages).
  constexpr int VS = VK * HS, KTS = VS * ROWB, STS = 2 * KTS, DRS = DR / HS;
  constexpr bool CL = MODE != 0;                   // one request (MODE 1 flat, MODE 2 in clusters): inbox and staging
  constexpr int NHB = MODE == 2 ? 2 : 1;           // full / empty barrier sets (MODE 2: one per consumer warpgroup)
  constexpr int OWN = (MODE == 2 ? 64 : 128) / CS, GW = (OWN + 7) / 8;   // rows this CTA owns (MODE 2: of its head); per warp
  constexpr int LST = MODE == 2 ? -2 : 1;          // a warpgroup's next unit
  // MODE 0 with 64-key stages is only launched request-aligned (kpr > 0, fda_attend checks): none of the flattened
  // plan's code (partition, request switches, its merge) is compiled into it, so less cold code is fetched.
  constexpr bool RA = MODE == 0 && HS == 1;
  // RAH (fda_v89d9): RA in clusters of 2 (CS 2), one KV head a CTA: request b's 4 CTAs are (head hc, rank) = (r >> 1, r & 1),
  // each pair a cluster that splits head hc's window; a ring slot holds two 64-key units of the head (its 64 bytes of each
  // row, unit 2 s + u in half u of the 128-byte ring rows, the layout MODE 2 gives its halves), so the consumers' code is
  // RA's with "head h" read as "half h" and the query head hc; the 4 x 2 warpgroup partials of a row meet in the owner CTA's
  // shared memory (st.async), with no global exchange. VSP: the keys of a ring slot.
  constexpr bool RAH = RA && CS == 2;
  constexpr int VSP = RAH ? 2 * VK : VK * HS;
  constexpr bool SPLIT = NC == 4 && HS == 2, ALT = NC == 4 && HS == 1;   // NC = 4: 64-key halves of 128-key stages / whole
                                                                         // 64-key stages alternating between two warpgroups
  constexpr int VTN = ALT ? 4 : 2 * HS;                            // V^T buffers (ALT: [j][2], others: [2][HS])
  uint8_t* ring = smem;                                            // [DRS][K rows | V rows]
  uint8_t* vt = ring + DRS * STS;                                  // [VTN][VTB]
  uint8_t* vtx = vt + VTN * VTB;                                   // MODE 2: the extension keys' V^T (72 rows, keys 0..31)
  uint8_t* kx = vtx + VTB;                                         // MODE 2: their K rows (8)
  uint8_t* qs = vt + VTN * VTB;                                    // NC = 4: [2 halves / parities][64 rows x 128 B] Q (both heads a row)
  uint64_t* full = reinterpret_cast<uint64_t*>(vt + VTN * VTB + (MODE == 2 ? VTB + 1024 : 0) + (NC == 4 ? 2 * 64 * ROWB : 0)); // [NHB][DRS] the stage's rows have landed
  uint64_t* empty = full + NHB * DRS;                              // [NHB][DRS] the consumers are done with them
  uint8_t* inbox = reinterpret_cast<uint8_t*>(empty + NHB * DRS);  // cluster plans: [CS][OWN] rows of IROW bytes
  uint8_t* xstage = inbox + (CL ? 128 * IROW : 0);                 // MODE 1: the query rows (entry), then the heads' handoff;
                                                                   // MODE 2: warpgroup 1's 64 rows
  uint64_t* inbar = reinterpret_cast<uint64_t*>(xstage + (CL ? 128 * IROW : 0));   // MODE 2: the inbox's mbarrier
  float2* rope_t = reinterpret_cast<float2*>(inbar + (MODE == 2 ? 2 : MODE == 1 ? 1 : 0));   // MODE 2: [VL][32] RoPE (cos, sin)
  int* s_cum = reinterpret_cast<int*>(rope_t + (MODE == 2 ? VL * 32 : 0));   // MODE 0
  int* s_seq = s_cum + MAXB + 1;
  int* s_flag = s_seq + MAXB;                                      // [2] merge decision broadcast
  int* s_slot = s_flag + 3;                                        // MODE 0: [<= grid] slots of a request's holders
  int* s_mrg = s_slot + 1024;                                      // MODE 0 flattened: [s_flag[2]] requests this CTA merges
  int* s_c0 = s_slot;                                              // MODE 0 flattened: the CTA's start (flat_start), until the merge
  float* xbuf = reinterpret_cast<float*>(s_mrg + MAXB);            // SPLIT: [head][38 values][128 threads], half 1's O, l, m
  int* s_pt = reinterpret_cast<int*>(xbuf + 2 * 38 * 128);         // SPLIT: [PTD][128] the producer's page-table entries (a word a thread)
  // ALT: warpgroup j = 1's partial for j = 0, [head][64 rows] of IROW bytes (O / l in FP16, then (m, l), as MODE 2's);
  // MODE 1 puts it in xstage, free from the query rows' copy (consumed at entry) to the push's staging (after the merge)
  uint8_t* xho = MODE == 1 ? xstage : reinterpret_cast<uint8_t*>(xbuf);
  // ALT: the producer threads' new-row pieces (32 B each, by cp.async at entry, counted on pcbar), not 8 registers
  uint8_t* xpc = MODE == 1 ? reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(s_cum + 2 * MAXB + 4) + 15) & ~(uintptr_t)15)
                            : xho + (RAH ? 8 * 32 * IROW : 2 * 64 * IROW);   // 16-byte aligned (cp.async)
  uint64_t* pcbar = reinterpret_cast<uint64_t*>(xpc + 128 * 32);
  uint64_t* const inbar_h = pcbar + 1;   // RAH: the inbox's mbarrier; the inbox is xho, [8 partials][32 rows][IROW]
  int* const s_pt1 = reinterpret_cast<int*>(pcbar + 2);   // MODE 1: [PTD][64] the producer's page-table entries (a word a row)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);   // warp-uniform to ptxas, so each role gets its own register budget
  int n = 0, rank = 0, cl = 0, hc = 0;   // hc: MODE 2's KV head
  bool mini = false;   // RA: this CTA's last stage is the request's tiny last stage (tokens 1..7 as keys only)
  bool xt = false;   // MODE 2: the window's last unit holds <= 8 keys, which extend the unit before (its keys 64..71)
  Cur c0;   // this CTA's first stage
  uint32_t graw[GW];
  // MODE 2: the entry chain is seq_lens -> page table -> KV rows, so the length is requested first, and what does not
  // depend on it is done while it is in flight: the cluster arrival (waited on before the first push; warp 0's once the
  // inbox is armed, as CUTLASS's fence_barrier_init + cluster_arrive_relaxed), the barriers' setup, the request's
  // projection rows prefetched into L2 (as MODE 1, below), and the consumers' query rows in registers (after the length:
  // loads issued ahead of it, every CTA asking for the same lines, had queued it, +2 us on batched sliding). The CTA
  // barrier is in the role branches, after the producers have requested their first page-table entries. (MODE 1 keeps
  // its order below: MODE 2's cost its full layer 2%, ab.py 120 reps.)
  uint2 qraw[2][4];   // MODE 2 consumers: load_q's query rows (tokens 2 w4 + rr, head 8 hc + g, dims 16 u + 4 t..)
  float ifq[8];       // RA consumers: load_q's RoPE frequencies 8 u + 2 t + e (at [2 u + e]), requested at entry
  uint4 tpc[2] = {};  // RA, the request's last CTA, j = 1 warpgroups: a tiny-stage projection piece (16 bf16), requested at entry
  uint32_t gwr[2] = {0u, 0u};   // RAH consumers: the gate logits of their owner rows warp, warp + 16 (dims 2 lane, + 1)
  float rfr = 0.f;    // MODE 2, threads < VL * 32: the RoPE frequency tid & 31 of the angle table
  float kscale, vscale;
  if constexpr (MODE == 2) {
    // The constant V^T rows, written by each consumer warpgroup for itself (whole rows of one value each, so both write
    // all of them) and made visible to its MMAs by the proxy fence and warpgroup barrier ahead of its first PV: no proxy
    // fence here, where it waited for every request a thread had outstanding (the length, the scales, queued behind the
    // page-table row's L2 prefetches) and, alone, cost ~0.4 us; the barriers' setup before any request goes out (its
    // release fence waits for them too)
    if (tid < 256) {
      for (int i = tid & 127; i < 2 * HS * 8 * 8; i += 128) {   // the ones rows 64..71 of every V^T buffer
        const int r = 64 + ((i >> 3) & 7);
        *reinterpret_cast<uint4*>(vt + (i >> 6) * VTB + sw128(r, i & 7)) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
      }
      for (int i = tid & 127; i < VT_ROWS * 8; i += 128) {   // the extension's V^T: zeros (keys past the window's end), ones rows
        const uint32_t v = (i >> 3) >= 64 ? 0x38383838u : 0u;
        *reinterpret_cast<uint4*>(vtx + (i >> 3) * ROWB + 16 * (i & 7)) = make_uint4(v, v, v, v);
      }
    }
    if (warp == 0) {
      if (lane == 0) {
        for (int i = 0; i < NHB * DRS; ++i) { mbar_init(&full[i], 64); mbar_init(&empty[i], 128); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // the other CS - 1 ranks' OWN rows each by st.async (128 + 8 bytes a row), and the arrivals of warpgroup 0's 4
        // warps after their pushes (this CTA's own rows are stored locally)
        inbox_arm_n(inbar, (CS - 1) * OWN * 136, 4);
      }
      __syncwarp();
      asm volatile("barrier.arrive 11, 160;" ::: "memory");   // the producers may arrive on the stage barriers now
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
    // kpr == 1 (fda_attend checks): the cluster index is (b, hc), with no runtime division ahead of the length's load
    rank = (int)(blockIdx.x % CS);
    cl = (int)(blockIdx.x / CS);
    hc = cl & 1;
    cl >>= 1;
    c0.b = cl;
    c0.seq = __ldg(p.seq_lens + c0.b);
    if (p.rope && tid < VL * 32) rfr = __ldg(p.inv_freq + (tid & 31));
    kscale = __ldg(p.k_scale);
    vscale = __ldg(p.v_scale);
    if (wg < 2) {   // the consumers' query rows, independent of the length (load_q reads them)
      const int w4q = warp & 3, gq = lane >> 2, tq = lane & 3;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const __nv_bfloat16* qr = p.qkv + ((long long)c0.b * VL + 2 * w4q + rr) * QKVW + (8 * hc + gq) * 64;
#pragma unroll
        for (int u = 0; u < 4; ++u) qraw[rr][u] = *reinterpret_cast<const uint2*>(qr + 16 * u + 4 * tq);
      }
    }
    if (warp != 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    constexpr int nc = NHB * CS;
    const int i = (int)blockIdx.x % nc;
    const char* tok = reinterpret_cast<const char*>(p.qkv + (long long)c0.b * VL * QKVW);
    for (int e = i + nc * tid; e < VL * QKVW * 2 / 128; e += nc * 384) asm volatile("prefetch.global.L2 [%0];" :: "l"(tok + 128 * e));
    if (i == 1 % nc && tid == 0 && p.rope) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.inv_freq));
    {   // the request's page-table row, a slice a CTA (as the decode kernel's one-request path): the window's slots, loaded
        // after the length, then come from L2 (one cold DRAM round trip less ahead of the first KV copies)
      const uintptr_t b0 = reinterpret_cast<uintptr_t>(p.page_table + (long long)c0.b * p.max_pages);
      const uintptr_t lo = b0 & ~(uintptr_t)127, hi = b0 + (uintptr_t)p.max_pages * 4;
      for (uintptr_t a = lo + 128 * (uintptr_t)(i + nc * tid); a < hi; a += 128 * (uintptr_t)(nc * 384))
        asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    }
  }
  // MODE 1 (one request on a full layer; flat: G CTAs, no cluster): nothing at entry waits for a load. Thread 0 sets up the
  // query rows' barrier and sends them (8 tokens x 2 KB, contiguous) into xstage by 8 bulk copies (every CTA's 2,048 small
  // loads of the same 16 KB made the slowest warp's Q ready ~3.5 us); the stage barriers are the producer's (below), set up
  // while its first requests are in flight: mbarrier.init serializes (~20-40 ns each), and 18 of them ahead of everything
  // held the first copies ~0.8 us. No CTA barrier, no prologue proxy fence (each consumer warpgroup's V^T setup is ordered
  // before its first MMA by load_q's fence and pv_issue's barrier), and no load here: setmaxnreg, each role's first step,
  // waits for the warp's pending loads.
  if constexpr (MODE == 1) {
    if (tid == 0) {
      uint64_t* qbar = reinterpret_cast<uint64_t*>(s_cum + 4);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      const int R = (int)blockIdx.x;   // the row this CTA merges (R < 128): its gate logits too, into the inbox's last 128 B
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(qbar)), "r"(VL * 2048 + (R < VL * NQ ? 128 : 0))
                   : "memory");
#pragma unroll
      for (int tk = 0; tk < VL; ++tk) bulk_g2s(xstage + 2048 * tk, p.qkv + (long long)tk * QKVW, 2048, qbar);   // B = 1
      if (R < VL * NQ) bulk_g2s(inbox + 128 * IROW - 128, p.qkv + (long long)(R >> 4) * QKVW + GOFF + (R & 15) * 64, 128, qbar);
    }
  }
  if constexpr (MODE == 0 && !RA) {   // MODE 1 / 2 / RA: each role loads them (below)
    kscale = __ldg(p.k_scale);
    vscale = __ldg(p.v_scale);
  }

  if constexpr (MODE == 2) {
    // The block's RoPE angles once per CTA, (cos, sin) of position seq + token at frequency f, one per thread: every
    // query row and new key reads them (the 8 query heads of a token share them: per-thread sincos was ~8K MUFU ops a CTA)
    if (p.rope && tid < VL * 32) {
      float sn, cs;
      sincos_fast((float)(c0.seq + (tid >> 5)) * rfr, sn, cs);
      rope_t[tid] = make_float2(cs, sn);
    }
    c0.kstart = p.window ? max(0, c0.seq - p.window + 1) : 0;
    c0.ncb = chunks_of<VS, VL>(c0.seq, c0.kstart);
    // A window's 2,055 keys are 32 units and 7: the 7 (the block's tokens 1..7) extend the 32nd unit, so each of the 32
    // warpgroups has one unit (33 units left one with two: ~1 us behind the others)
    xt = c0.ncb >= 2 && c0.seq + VL - c0.kstart - (c0.ncb - 1) * VK <= VL;
    if (xt) --c0.ncb;
    const int lo = range_lo(rank, c0.ncb, CS);   // kpr = 1: the cluster has the head's every unit
    c0.lc = lo;
    n = range_lo(rank + 1, c0.ncb, CS) - lo;
  } else if constexpr (MODE == 1) {   // B = 1; the stage geometry needs the length, which each role loads (below)
    c0.b = 0;
    c0.lc = c0.ncb = c0.seq = c0.kstart = 0;
  } else if constexpr (RA) {
    // RA's entry chain is seq_lens -> page-table entries -> KV rows, and nothing the producer needs waits behind anything
    // else: the ring barriers are set up first, by thread 0 before any load of its own (17 inits, serialized on the SM,
    // ~0.45 us: v89 ran them once the length had landed, ahead of a CTA barrier every role waited at), and published to
    // the producers by named barrier 11 (warp 0 arrives, the producers sync before their first barrier operation) and to
    // the consumers by load_q's barrier; the length is requested next, by every thread. No CTA barrier and no prologue
    // proxy fence (it waited for every load a thread had outstanding). Each role takes its stages (ra_part) inside its
    // branch once the length has landed; the consumers request their query rows, RoPE frequencies and scales first.
    if (tid == 0) {
      for (int i = 0; i < DRS; ++i) { mbar_init(&full[i], 128); mbar_init(&empty[i], 8); }
      mbar_init(pcbar, 128);   // every producer thread's cp.async arrival (the new-row pieces)
      // RAH: the partner's 4 warpgroups' rows of the 32 this CTA owns by st.async (136 bytes a row), and the 256 threads of
      // this CTA whose rows it owns, one release arrival each after storing them locally (no async store targets the own
      // CTA). fda_v89d15b: d9 arrived once a warp (lane 0 after __syncwarp: valid, but compute-sanitizer racecheck credits a
      // release only with its own thread's stores, ~200000 RAW reports on verify 32 sliding; scratch/v89d/race_mbar.py shows
      // the class in a 16-warp kernel, and every writer arriving is clean there and here, at no measured cost)
      if constexpr (RAH) inbox_arm_n(inbar_h, 4 * 32 * 136, 256);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    c0.b = (int)blockIdx.x / p.kpr;
    // The length is read by every thread here, before the role branch, but taken to a uniform value inside each branch:
    // straight from the load, ptxas moved it into a uniform register right behind the load, so every warp waited for it
    // ahead of the branch (the producer's first page-table loads, the consumers' query rows). The address term is 0
    // ((lane kpr) >> 31: lane < 32, kpr <= 132) but per-lane to ptxas, and the two branches' shuffles differ (lane 0 /
    // 31), so neither is hoisted above the branch.
    c0.seq = __ldg(p.seq_lens + c0.b + ((lane * p.kpr) >> 31));
    if (warp == 0) {
      __syncwarp();
      asm volatile("barrier.arrive 11, 160;" ::: "memory");   // the producers may use the ring barriers now
    }
    // RAH: every thread's cluster arrival (warp 0's behind the inbox's init and its release fence); the pushes wait for both
    // CTAs' (as CUTLASS's fence_barrier_init + cluster_arrive_relaxed)
    if constexpr (RAH) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  } else {
  if (RA || p.kpr > 0) {   // request-aligned: CTAs [b kpr, (b + 1) kpr) split request b's stages (no CTA spans two); the
                            // first ncb % kpr CTAs take one stage more, so the request's last stage is in a shorter share
    c0.b = blockIdx.x / p.kpr;
    c0.seq = __ldg(p.seq_lens + c0.b);
    c0.kstart = p.window ? max(0, c0.seq - p.window + 1) : 0;
    c0.ncb = chunks_of<VS, VL>(c0.seq, c0.kstart);
    // A full window's last stage holds only the block's tokens 1..7 as keys (positions seq + 1 ..), yet costs a whole
    // stage on the CTA holding it, one more than the others (33 = 8 x 4 + 1 = 4 x 8 + 1): the other ncb - 1 stages split
    // evenly instead, and the request's last CTA also takes that one, as a narrow stage (8 keys, one PV k-step) after
    // its regular ones (EXACT's softmax arithmetic only).
    const int j = blockIdx.x % p.kpr;
    const bool tiny = RA && EXACT && c0.kstart + VS * (c0.ncb - 1) == c0.seq + 1 && c0.ncb - 1 >= p.kpr;
    const int nreg = c0.ncb - (tiny ? 1 : 0), q = nreg / p.kpr, r = nreg - q * p.kpr;
    c0.lc = j * q + min(j, r);
    n = q + (j < r ? 1 : 0);
    mini = tiny && j == p.kpr - 1;
    if (mini) ++n;
  } else if (warp == 0) {
    flat_start<VS, VL>(p, s_cum, s_seq, s_c0, lane, PS1 ? 0 : p.page_shift);
  }
  if (tid == (MODE == 0 && !RA ? 32 : 0)) {   // flattened: warp 1, so nothing waits behind warp 0's partition
    s_flag[2] = 0;
    // empty: NC = 4, one arrival per consumer warp (16); otherwise one per consumer thread
    // empty: NC = 4, one arrival per consumer warp that reads the stage (SPLIT: all 16; ALT: the two warpgroups of its
    // parity, 8); otherwise one per consumer thread
    for (int i = 0; i < DRS; ++i) { mbar_init(&full[i], 128); mbar_init(&empty[i], SPLIT ? 16 : ALT ? 8 : 256); }
    if (ALT) mbar_init(pcbar, 128);   // every producer thread's cp.async arrival
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (!ALT)   // ALT: each consumer warpgroup sets up its own buffers (below), off the prologue
    for (int i = tid; i < VTN * 8 * 8; i += NT) {   // the ones rows 64..71 of every V^T buffer
      const int r = 64 + ((i >> 3) & 7);
      *reinterpret_cast<uint4*>(vt + (i >> 6) * VTB + sw128(r, i & 7)) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    }
  fence_async();
  __syncthreads();
  }   // MODE 0 prologue
  // MODE 2: the CTA barrier (the barriers' setup and the angle table are visible)
  auto cta_barrier = [&]() {
    // barrier.sync, not bar.sync (= barrier.sync.aligned): it is reached from the producer and the consumer branches, and
    // an aligned barrier must be the same instruction for every thread (compute-sanitizer synccheck: "Divergent thread(s)
    // in block" at both sites; the peer session's receipt, research/decode_layer/agent_push25.md, runs 37-38)
    if constexpr (MODE == 2) asm volatile("barrier.sync 0;" ::: "memory");
  };
  if (MODE == 0 && !RA && p.kpr == 0) {   // flat_start's results
    c0.b = s_c0[0];
    c0.lc = s_c0[1];
    c0.ncb = s_c0[2];
    c0.seq = s_c0[3];
    n = s_c0[4];
    c0.kstart = p.window ? max(0, c0.seq - p.window + 1) : 0;
  }
  c0.pt = p.page_table + (long long)c0.b * p.max_pages;
  // RA: CTAs [b kpr, (b + 1) kpr) split request b's stages (no CTA spans two); the first ncb % kpr CTAs take one stage
  // more, so the request's last stage is in a shorter share. A full window's last stage holds only the block's tokens
  // 1..7 as keys (positions seq + 1 ..), yet costs a whole stage on the CTA holding it, one more than the others (33 = 8 x
  // 4 + 1 = 4 x 8 + 1): the other ncb - 1 stages split evenly instead, and the request's last CTA also takes that one, as
  // a narrow stage (8 keys, one PV k-step) after its regular ones (EXACT's softmax arithmetic only). Each role calls it
  // in its own branch, once the length (requested in the prologue) has landed.
  auto ra_part = [&]() {
    c0.kstart = p.window ? max(0, c0.seq - p.window + 1) : 0;
    c0.ncb = chunks_of<VS, VL>(c0.seq, c0.kstart);
    if constexpr (RAH) {   // kpr = 4 (fda_attend): (head, rank) = (r >> 1, r & 1); ring slots of 2 units split over the pair
      const int r4 = (int)blockIdx.x - c0.b * p.kpr;
      hc = r4 >> 1;
      rank = r4 & 1;
      // the tiny last unit (tokens 1..7 as keys) apart only when the other units fill whole slots: with an odd count it takes
      // the last slot's free half as a regular unit (apart, it was also built into that half: its keys counted twice)
      const bool tiny = c0.kstart + VK * (c0.ncb - 1) == c0.seq + 1 && c0.ncb - 1 >= 2 && ((c0.ncb - 1) & 1) == 0;
      const int nreg = c0.ncb - (tiny ? 1 : 0), nsl = (nreg + 1) >> 1, q = nsl >> 1, r = nsl & 1;
      c0.ncb = nsl;   // the request's ring slots (a last one with one unit has its second half past the block: masked)
      c0.lc = rank * q + min(rank, r);
      n = q + (rank < r ? 1 : 0);
      mini = tiny && rank == (q > 0 ? 1 : 0);   // rank 1 (rank 0's slots come first) unless it has none (one slot: rank 0's)
      return;
    }
    const int j = (int)blockIdx.x - c0.b * p.kpr;
    const bool tiny = c0.kstart + VS * (c0.ncb - 1) == c0.seq + 1 && c0.ncb - 1 >= p.kpr;
    const int nreg = c0.ncb - (tiny ? 1 : 0), q = nreg / p.kpr, r = nreg - q * p.kpr;
    c0.lc = j * q + min(j, r);
    n = q + (j < r ? 1 : 0);   // the ring stages; the request's last CTA (mini) also attends the tiny one (tiny_build / mini_end)
    mini = tiny && j == p.kpr - 1;
  };
  auto advance = [&](Cur& x) {   // to the CTA's next stage (the producer also steps past its last: harmless, unused)
    ++x.lc;
    if constexpr (MODE == 0 && !RA) {
      if (__any_sync(0xffffffffu, x.lc == x.ncb)) {   // a vote: ptxas sees a uniform branch
        ++x.b;
        x.lc = 0;
        x.ncb = s_cum[x.b + 1] - s_cum[x.b];
        x.seq = s_seq[x.b];
        x.kstart = p.window ? max(0, x.seq - p.window + 1) : 0;
        x.pt = p.page_table + (long long)x.b * p.max_pages;
      }
    }
  };

  if (wg == NC) {
    // ---------------- producer: 96 registers, the consumers 200 (96 x 128 + 200 x 256 <= the block's 168 x 384); MODE 2
    // keeps the launch's 168 for every role. NC = 4: 64, the consumers 104 (64 x 128 + 104 x 512 = the block's 96 x 640; Q
    // in shared memory)
    if constexpr (NC == 4) asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    else if constexpr (MODE != 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n" ::: "memory");
    const int pt = tid - 128 * NC, pw = pt >> 5, sub = lane >> 3, ch = lane & 7;
    const int bj = pt >> 4, bv = (pt >> 3) & 1, bh = (pt >> 2) & 1, bq = pt & 3;   // new-row piece
    const int shift = PS1 ? 0 : p.page_shift;
    if constexpr (MODE == 2) {
      // Two independent half-producers: warps 2 hw, 2 hw + 1 feed consumer warpgroup hw's units (the CTA's units
      // c0.lc + n - 1 - hw, then every other one down), head hc's 64 bytes of each row into half hw of the ring rows,
      // on barriers of their own; each warp takes rows r0..r0 + 31 of a unit, a page-table entry per lane.
      const int hw = pw >> 1, r0 = 32 * (pw & 1), q4 = lane >> 2, c4 = lane & 3;
      const int pj = (pt & 63) >> 3, pv = (pt >> 2) & 1, pq = pt & 3;   // new-row piece: token pj, key / value pv, dims 16 pq..
      const int nw = (n + 1 - hw) >> 1;
      auto load_pt2 = [&](const Cur& x) {   // slot of row r0 + lane of unit x; 0 at or past the block (built, or zeros)
        const int pos = x.pos0(VK) + r0 + lane;
        if (pos >= x.seq) return 0;
        return PS1 ? __ldg(x.pt + pos) : (__ldg(x.pt + (pos >> shift)) << shift) + (pos & ((1 << shift) - 1));
      };
      Cur iss = c0, ahead = c0;   // units s and s + 2 of this half
      iss.lc = ahead.lc = c0.lc + n - 1 - hw;
      int slot1 = nw > 0 ? load_pt2(ahead) : 0, slot2 = 0;
      if (nw > 1) {
        ahead.lc -= 2;
        slot2 = load_pt2(ahead);
      }
      // the new-row piece's inputs, if this CTA holds a unit with new rows (its last): requested now, used after the copies
      uint4 br[2];
      if (n > 0 && c0.lc + n - 1 >= min((c0.seq - c0.kstart) / VK, c0.ncb - 1)) {   // (an extended last unit holds them all when seq % 64 == 0)
        const __nv_bfloat16* src = p.qkv + ((long long)c0.b * VL + pj) * QKVW + (pv ? VOFF : KOFF) + hc * 64 + pq * 16;
        br[0] = *reinterpret_cast<const uint4*>(src);
        br[1] = *reinterpret_cast<const uint4*>(src + 8);
      }
      const float kinv = 1.f / kscale, vinv = 1.f / vscale;   // after the first loads are out (as below)
      // The first unit's cache rows go out before the CTA barrier: they need only the stage barriers' init (warp 0's, named
      // barrier 11); the barrier (the angle table the new rows read) is passed after them. Waiting for it first held the
      // first copies until the slowest consumer had written its angle table (~1.5 us)
      asm volatile("barrier.sync 11, 160;" ::: "memory");
      if (nw == 0) cta_barrier();
      for (int s = 0; s < nw; ++s) {
        const int slots = slot1;   // loaded two iterations ago
        slot1 = slot2;
        const Cur cur = iss;
        iss.lc -= 2;
        if (s + 2 < nw) {
          ahead.lc -= 2;
          slot2 = load_pt2(ahead);
        }
        const int idx = s & (DRS - 1);
        mbar_wait(&empty[hw * DRS + idx], (((unsigned)s / DRS) & 1) ^ 1);
        uint8_t* kd = ring + idx * STS;
        uint8_t* vd = kd + KTS;
        const int pos0 = cur.pos0(VK);
        if (pos0 + VK <= cur.seq) {   // every row from the cache
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = r0 + 8 * i + q4;
            const size_t src = (size_t)(uint32_t)__shfl_sync(0xffffffffu, slots, 8 * i + q4) * ROWB + 64 * hc + 16 * c4;
            cp_async16s_h(smem_u32(kd + sw128(row, 4 * hw + c4)), p.k_cache + src);
            cp_async16s_h(smem_u32(vd + sw128(row, 4 * hw + c4)), p.v_cache + src);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = r0 + 8 * i + q4, pos = pos0 + row;
            const size_t src = (size_t)(uint32_t)__shfl_sync(0xffffffffu, slots, 8 * i + q4) * ROWB + 64 * hc + 16 * c4;
            if (pos < cur.seq) {
              cp_async16s_h(smem_u32(kd + sw128(row, 4 * hw + c4)), p.k_cache + src);
              cp_async16s_h(smem_u32(vd + sw128(row, 4 * hw + c4)), p.v_cache + src);
            } else if (pos >= cur.seq + VL) {   // past the block: masked, but must be finite; plain stores (zero-fill
                                                // cp.async took ~0.9 us to issue for a unit of new keys only)
              *reinterpret_cast<uint4*>(kd + sw128(row, 4 * hw + c4)) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(vd + sw128(row, 4 * hw + c4)) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
          fence_async();   // the zeros are visible to the wgmma (async proxy)
        }
        cp_async_arrive(&full[hw * DRS + idx]);
        if (s == 0) cta_barrier();
        const int brow = cur.seq + pj - pos0;
        const bool mine = brow >= 0 && brow < VK + (xt && cur.lc == c0.ncb - 1 ? VL : 0);   // the last unit: its extension too
        const unsigned bmask = __ballot_sync(0xffffffffu, mine);
        uint4 w;
        if (mine) w = ver_build_rows(kd, vd, p, rope_t + pj * 32 + 8 * pq, brow, bmask, pv, hw, pq, br[0], br[1], kinv, vinv, kx, vtx);
        mbar_arrive(&full[hw * DRS + idx]);
        if (mine) {
          const long long slot = slot_at(cur.pt, cur.seq + pj, p.page_shift);
          *reinterpret_cast<uint4*>((pv ? p.v_cache : p.k_cache) + slot * ROWB + hc * 64 + pq * 16) = w;
        }
      }
    } else if constexpr (SPLIT) {
      // The lean producer (setmaxnreg 64) of SPLIT, i.e. MODE 0's flattened split of a full layer (kstart 0, kpr 0): one
      // cursor (ab, alc, ancb, aseq), at stage s + PTA, whose page-table entries each thread copies (its row prow's, 4 bytes
      // by cp.async) into its own word of a PTD-slot ring in shared memory, PTA iterations ahead, and waits for with
      // cp.async.wait_group, holding no register scoreboard: loaded into registers two iterations ahead, an entry was
      // waited for one iteration after its load by the loop's register rotation (ptxas keeps every load on one scoreboard;
      // ncu: ~30% of the producer warps' time). Each iteration commits stage s's rows, after its barrier's arrival (which so
      // waits for no entry), then stage s + PTA's entry. Stages s .. s + PTA - 1 ride along as packed words, lc | b << 16 |
      // bit 31 (not every row from the cache: a request's last one or two stages), and that rare path rebuilds its geometry
      // from the word, s_seq and the parameters. (v85's two full cursors, the scales and the new-row indices spilled ~16
      // words a stage at 32 registers; this loop has no spills at 64.)
      constexpr int PTA = PTD - 1;
      const int jl = lane & 7, prow = 64 * (jl >> 2) + 16 * pw + 4 * (jl & 3) + sub;
      int ab = c0.b, alc = c0.lc, ancb = c0.ncb, aseq = c0.seq;
      auto info = [&]() { return alc | (ab << 16) | (VS * alc + VS > aseq ? (int)0x80000000 : 0); };
      const uint32_t ptw = smem_u32(s_pt + prow);   // this thread's word of slot k: ptw + 512 (k % PTD)
      auto cp_entry = [&](int k, bool live) {   // the cursor's stage's entry for row prow into slot k % PTD (0 past the block)
        const int pos = VS * alc + prow;
        const bool ok = live && pos < aseq + VL;
        const int* src = p.page_table + (long long)ab * p.max_pages + (ok ? pos >> shift : 0);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n\tcp.async.commit_group;"
                     :: "r"(ptw + 512 * (k % PTD)), "l"(src), "r"(ok ? 4 : 0) : "memory");
      };
      auto adv = [&]() {   // the cursor to the CTA's next stage (past its last too: harmless, never loaded)
        ++alc;
        if (__any_sync(0xffffffffu, alc == ancb)) {
          ++ab;
          alc = 0;
          ancb = s_cum[ab + 1] - s_cum[ab];
          aseq = s_seq[ab];
        }
      };
      auto slot_of = [&](int v, int hh, int i) { return (uint32_t)__shfl_sync(0xffffffffu, v, 4 * hh + i, 8); };
      const uint8_t* const kb = p.k_cache + ch * 16;
      const long long dvk = p.v_cache - p.k_cache;   // V row = K row + dvk
      const uint32_t de = smem_u32(ring) + (16 * pw + sub) * ROWB + ((ch ^ sub) << 4);
      const uint32_t dodd = smem_u32(ring) + (16 * pw + sub) * ROWB + ((ch ^ (4 + sub)) << 4);
      const uint64_t kvpol = l2_evict_first();
      int infs[PTA];
#pragma unroll
      for (int k = 0; k < PTA; ++k) {   // stages 0 .. PTA - 1's entries, each group after an empty one (stage k - PTA's rows)
        if (k > 0) adv();
        asm volatile("cp.async.commit_group;" ::: "memory");
        cp_entry(k, k < n);
        infs[k] = info();
      }
      for (int s = 0; s < n; ++s) {
        asm volatile("cp.async.wait_group %0;" :: "n"(2 * (PTA - 1)) : "memory");   // stage s's entry (and every older group)
        const int inf = infs[0];
        int slots = s_pt[128 * (s % PTD) + prow];
        if constexpr (!PS1) slots = (slots << shift) + ((VS * (inf & 0xffff) + prow) & ((1 << shift) - 1));
#pragma unroll
        for (int k = 0; k + 1 < PTA; ++k) infs[k] = infs[k + 1];
        const int idx = s & (DRS - 1);
        mbar_wait(&empty[idx], (((unsigned)s / DRS) & 1) ^ 1);
        if (__all_sync(0xffffffffu, inf >= 0)) {   // every row from the cache
          const uint32_t be = de + idx * STS, bo = dodd + idx * STS;
#pragma unroll
          for (int hh = 0; hh < HS; ++hh)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint32_t sl = slot_of(slots, hh, i);
              const uint32_t d = ((i & 1) ? bo : be) + hh * (64 * ROWB) + i * (4 * ROWB);
              const uint8_t* ka = row_addr(kb, sl);
              cp_async16s_pol(d, ka, kvpol);
              cp_async16s_pol(d + KTS, ka + dvk, kvpol);
            }
          cp_async_arrive(&full[idx]);
          mbar_arrive(&full[idx]);
        } else {
          Cur cur;   // the rare path's geometry
          cur.b = (inf >> 16) & 0x7fff;
          cur.lc = inf & 0xffff;
          cur.ncb = 0;   // unused here
          cur.seq = s_seq[cur.b];
          cur.kstart = 0;
          cur.pt = p.page_table + (long long)cur.b * p.max_pages;
          const int pos0 = VS * cur.lc;
          uint8_t* kd = ring + idx * STS;
          uint8_t* vd = kd + KTS;
  #pragma unroll
          for (int hh = 0; hh < HS; ++hh)
  #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int row = 64 * hh + 16 * pw + 4 * i + sub, pos = pos0 + row;
              const uint32_t slot = slot_of(slots, hh, i);
              if (pos < cur.seq) {
                cp_async16(kd + sw128(row, ch), p.k_cache + (size_t)slot * ROWB + ch * 16);
                cp_async16(vd + sw128(row, ch), p.v_cache + (size_t)slot * ROWB + ch * 16);
              } else if (pos >= cur.seq + VL) {   // past the block: V finite (P is 0 there), K anything (masked scores)
                *reinterpret_cast<uint4*>(vd + sw128(row, ch)) = make_uint4(0u, 0u, 0u, 0u);
              }
            }
          cp_async_arrive(&full[idx]);
          const int q = (int)threadIdx.x - 128 * NC, qj = q >> 4, qv = (q >> 3) & 1, qh = (q >> 2) & 1, qq = q & 3;   // new-row piece
          const int brow = cur.seq + qj - pos0;
          const unsigned bmask = __ballot_sync(0xffffffffu, brow >= 0 && brow < VS);
          uint4 w;
          if (brow >= 0 && brow < VS) {
            uint4 br[2];
            ver_piece(p, cur.b, qj, qv, qh, qq, br);
            w = ver_build(kd, vd, p, cur, brow, bmask, qj, qv, qh, qq, rcp_approx(__ldg(p.k_scale)), rcp_approx(__ldg(p.v_scale)),
                          br[0], br[1]);
          }
          mbar_arrive(&full[idx]);
          if (brow >= 0 && brow < VS) {
            const long long slot = slot_at(cur.pt, cur.seq + qj, p.page_shift);
            *reinterpret_cast<uint4*>((qv ? p.v_cache : p.k_cache) + slot * ROWB + qh * 64 + qq * 16) = w;
          }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");   // stage s's rows
        adv();
        cp_entry(s + PTA, s + PTA < n);
        infs[PTA - 1] = info();
      }
    } else if constexpr (MODE == 1) {
      // MODE 1 (one request, full layer): CTA gb of G takes the request's 64-key stages gb, gb + G, gb + 2 G, ... (strided:
      // the CTAs' stage counts differ by at most one, as an even contiguous split's), so a stage's positions do not depend on
      // the length: the first two stages' page-table entries are requested at entry, beside the length (two cold DRAM trips
      // at once instead of one behind the other). The length decides which stages exist and which rows come from the cache;
      // no entry is used before it has landed, and none is read past the table's extent. Lane 8 sub + j (j < 4) copies the
      // entry of row 16 pw + 4 j + sub into its word of a PTD-slot shared ring PTA stages ahead (cp.async, waited for by
      // cp.async.wait_group, as SPLIT's producer: no register scoreboard), and the 8 lanes of a row take it by a shuffle.
      constexpr int PTA = PTD - 1;
      const int G = (int)gridDim.x, gb = (int)blockIdx.x, jl = lane & 7, prow = 16 * pw + 4 * (jl & 3) + sub;
      const int maxpos = p.max_pages << shift;
      const uint32_t ptw = smem_u32(s_pt1 + prow);   // the word of slot k: ptw + 256 (k % PTD), written by this lane only
      auto cp_entry = [&](int k) {   // CTA stage k's entry (global stage gb + k G) of row prow; a group per call
        const int pos = VK * (gb + k * G) + prow;
        if (jl < 4) {
          const bool ok = pos < maxpos;
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(ptw + 256 * (k % PTD)),
                       "l"(p.page_table + (ok ? pos >> shift : 0)), "r"(ok ? 4 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      };
      // producer thread 0's scales (for the consumers) requested with the first entries and the length, ahead of its
      // barrier setup: ptxas had put them behind the length's first use, which it hoisted over that setup (a second cold
      // DRAM trip behind the first)
      float ksc = 0.f, vsc = 0.f;
      if (pt == 0) {
        ksc = __ldg(p.k_scale);
        vsc = __ldg(p.v_scale);
      }
#pragma unroll
      for (int k = 0; k < PTA; ++k) {   // stages 0 .. PTA - 1's entries, each group after an empty one (stage k - PTA's rows)
        asm volatile("cp.async.commit_group;" ::: "memory");
        cp_entry(k);
      }
      const int seq = __ldg(p.seq_lens);
      const uint8_t* const kb = p.k_cache + ch * 16;
      const long long dvk = p.v_cache - p.k_cache;   // V row = K row + dvk
      const uint32_t de = smem_u32(ring) + (16 * pw + sub) * ROWB + ((ch ^ sub) << 4);
      const uint32_t dodd = smem_u32(ring) + (16 * pw + sub) * ROWB + ((ch ^ (4 + sub)) << 4);
      if (pt == 0) {   // the stage barriers while the loads are in flight, then the length and scales for the consumers
        for (int i = 0; i < DRS; ++i) { mbar_init(&full[i], 128); mbar_init(&empty[i], 8); }   // empty: ALT's 8 warps a parity
        mbar_init(pcbar, 128);   // every producer thread's cp.async arrival (the new-row pieces)
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        s_flag[0] = 0;   // the merge signal's pollers (below) race for it
        s_seq[0] = seq;
        s_seq[1] = __float_as_int(ksc);
        s_seq[2] = __float_as_int(vsc);
      }
      // the barriers once the first requests have landed (an empty asm consumes them: ptxas sank them below the barrier when
      // their first use came after it); producer thread 0's setup is then visible to the producer warps (11) and, by the
      // first producer warp's arrival, to the consumer warps (15)
      asm volatile("" :: "r"(seq));
      asm volatile("barrier.sync 11, 128;" ::: "memory");
      if (pw == 0) asm volatile("barrier.arrive 15, 544;" ::: "memory");
      const int ncb = chunks_of<VK, VL>(seq, 0);
      // This thread's new-row piece (token bj, key / value bv, head bh, dims 16 bq..): by cp.async into xpc (counted on
      // pcbar) if this CTA holds the stage of position seq + bj; used when the producer reaches that stage
      if (((seq + bj) / VK) % G == gb) {
        const __nv_bfloat16* src = p.qkv + (long long)bj * QKVW + (bv ? VOFF : KOFF) + bh * 64 + bq * 16;
        cp_async16(xpc + 32 * pt, src);
        cp_async16(xpc + 32 * pt + 16, src + 8);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(pcbar)) : "memory");
      for (int s = 0; gb + s * G < ncb; ++s) {   // the CTA's stages (no division ahead of the first copies)
        asm volatile("cp.async.wait_group %0;" :: "n"(2 * (PTA - 1)) : "memory");   // stage s's entry (and every older group)
        int slots = jl < 4 ? s_pt1[64 * (s % PTD) + prow] : 0;
        if constexpr (!PS1) slots = (slots << shift) + ((VK * (gb + s * G) + prow) & ((1 << shift) - 1));
        const int idx = s & (DRS - 1);
        mbar_wait(&empty[idx], (((unsigned)s / DRS) & 1) ^ 1);
        const int pos0 = VK * (gb + s * G);
        if (__all_sync(0xffffffffu, pos0 + VK <= seq)) {   // every row from the cache
          const uint32_t be = de + idx * STS, bo = dodd + idx * STS;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t d = ((i & 1) ? bo : be) + i * (4 * ROWB);
            const uint8_t* ka = row_addr(kb, (uint32_t)__shfl_sync(0xffffffffu, slots, i, 8));
            cp_async16s(d, ka);
            cp_async16s(d + KTS, ka + dvk);
          }
          cp_async_arrive(&full[idx]);
          mbar_arrive(&full[idx]);   // no new rows here (they sit at positions >= seq)
        } else {
          uint8_t* kd = ring + idx * STS;
          uint8_t* vd = kd + KTS;
  #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = 16 * pw + 4 * i + sub, pos = pos0 + row;
            const uint32_t slot = (uint32_t)__shfl_sync(0xffffffffu, slots, i, 8);
            if (pos < seq) {
              cp_async16(kd + sw128(row, ch), p.k_cache + (size_t)slot * ROWB + ch * 16);
              cp_async16(vd + sw128(row, ch), p.v_cache + (size_t)slot * ROWB + ch * 16);
            } else if (pos >= seq + VL) {   // past the block: V finite (P is 0 there), K anything (its scores are masked)
              *reinterpret_cast<uint4*>(vd + sw128(row, ch)) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
          cp_async_arrive(&full[idx]);
          const int brow = seq + bj - pos0;
          const bool mine = brow >= 0 && brow < VK;
          const unsigned bmask = __ballot_sync(0xffffffffu, mine);
          uint4 w;
          if (mine) {   // the piece landed long ago; the scales reloaded here, off the loop's registers
            mbar_wait(pcbar, 0);
            const uint4 r0 = *reinterpret_cast<const uint4*>(xpc + 32 * pt), r1 = *reinterpret_cast<const uint4*>(xpc + 32 * pt + 16);
            Cur cur = c0;
            cur.seq = seq;
            w = ver_build(kd, vd, p, cur, brow, bmask, bj, bv, bh, bq, 1.f / __ldg(p.k_scale), 1.f / __ldg(p.v_scale), r0, r1);
          }
          mbar_arrive(&full[idx]);
          if (mine) {
            const long long slot = slot_at(p.page_table, seq + bj, p.page_shift);
            *reinterpret_cast<uint4*>((bv ? p.v_cache : p.k_cache) + slot * ROWB + bh * 64 + bq * 16) = w;
          }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");   // stage s's rows
        cp_entry(s + PTA);   // (past the request's last stage: copied, never read)
      }
      // The merge's signal (CTA gb < 128 merges row gb): lane 0 of each producer warp polls the count of the row's KV head,
      // warp pw starting pw x 128 ns late (four loads in flight a round, not one); the first to see it complete wins s_flag,
      // releases the consumers (named barrier 10: their 512 threads and this warp) and arrives on the count (the last of
      // the head's 64 mergers resets it); the others stop at their next poll.
      if (gb < VL * NQ) {
        constexpr int M1CNT = 3072;
        const int nh = min(ncb, G);
        int* const cn = p.counters + M1CNT + 32 * ((gb >> 3) & 1);
        int won = 0;
        if (lane == 0) {
          if (pw) __nanosleep(128 * pw);
          bool seen = false;
          while (!(seen = ld_relaxed(cn) >= nh) && !*reinterpret_cast<volatile int*>(s_flag)) {}
          won = seen && atomicCAS(s_flag, 0, 1) == 0;
        }
        if (__shfl_sync(0xffffffffu, won, 0)) {
          asm volatile("barrier.arrive 10, 544;" ::: "memory");
          if (lane == 0 && atom_relaxed_add(cn, 1) == nh + 63) *cn = 0;
        }
      }
    } else {   // MODE 0: the four producer warps feed the consumer warpgroups
    if constexpr (RA) {   // the length, uniform from here (see the prologue)
      c0.seq = __shfl_sync(0xffffffffu, c0.seq, 0);
      ra_part();
    }
    // Page-table entries: lane 8 sub + j loads the slot of row 64 (j >> 2) + 16 pw + 4 (j & 3) + sub (HS 1: lanes j < 4),
    // so the 8 lanes of a row (segment sub) take its slot by a shuffle from a constant segment lane, 4 hh + i: one load a
    // stage, one slot register per stage in flight, no lane-index registers.
    const int jl = lane & 7, prow = 64 * (jl >> 2) + 16 * pw + 4 * (jl & 3) + sub;
    auto load_pt = [&](const Cur& x, bool live) {   // slot of row prow of stage x, 0 past the block (RAH: key prow of the slot)
      const int pos = x.pos0(VSP) + prow;
      if (!live || (HS == 1 && !RAH && jl >= 4) || pos >= x.seq + VL) return 0;
      return PS1 ? __ldg(x.pt + pos) : (__ldg(x.pt + (pos >> shift)) << shift) + (pos & ((1 << shift) - 1));
    };
    auto slot_of = [&](int v, int hh, int i) { return (uint32_t)__shfl_sync(0xffffffffu, v, 4 * hh + i, 8); };
    // Whole-stage addressing: piece ch of a row's K is at k_cache + 16 ch + slot * ROWB, one IMAD.WIDE.U32 from a base held
    // in registers (row_addr), and its V a 64-bit add of the uniform v_cache - k_cache; the lane's rows 64 hh + 16 pw +
    // 4 i + sub sit in two swizzle phases (i even, i odd), so each destination is one of two per-stage bases plus a
    // constant. (As in v54 these are the rows of all but a request's last stage: no per-row tests.)
    // RAH: piece ch of a ring row is piece ch & 3 of head hc's 64 bytes of key 64 (ch >> 2) + row (the half's unit)
    const uint8_t* const kb = p.k_cache + (RAH ? 64 * hc + 16 * (ch & 3) : ch * 16);
    const long long dvk = p.v_cache - p.k_cache;   // V row = K row + dvk
    const uint32_t de = smem_u32(ring) + (16 * pw + sub) * ROWB + ((ch ^ sub) << 4);
    const uint32_t dodd = smem_u32(ring) + (16 * pw + sub) * ROWB + ((ch ^ (4 + sub)) << 4);
    Cur iss = c0, ahead = c0;   // stages s and s + 2
    int slot1 = load_pt(ahead, n > 0), slot2 = 0;
    if (n > 1) {
      advance(ahead);
      slot2 = load_pt(ahead, true);
    }
    // The request-aligned plans' new-row pieces, requested behind the first page-table entries when one of this CTA's
    // stages holds them: loaded on reaching that stage, they put a cold DRAM trip on the critical path of the CTA that
    // holds the request's end (ra_stamps: verify 16 / 32 sliding published it 2.2 / 2.1 us after the whole stages).
    uint4 br[2] = {};
    if constexpr (ALT) {   // the 8 registers they took spilled the 64-register producer's loop: shared memory instead
      const int pb = c0.seq + bj - c0.pos0(VSP);
      if (pb >= 0 && pb < VSP * n && (!RAH || bh == hc)) {
        const __nv_bfloat16* src = p.qkv + ((long long)c0.b * VL + bj) * QKVW + (bv ? VOFF : KOFF) + bh * 64 + bq * 16;
        cp_async16(xpc + 32 * pt, src);
        cp_async16(xpc + 32 * pt + 16, src + 8);
      }
      // RA: the ring barriers (and pcbar) are thread 0's, published by warp 0's arrival on named barrier 11 (non-aligned:
      // MODE 2 reaches it from two sites); the page-table loads and these pieces are out before this wait
      if constexpr (RA) asm volatile("barrier.sync 11, 160;" ::: "memory");
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(pcbar)) : "memory");
    } else if constexpr (RA || MODE == 1) {
      const int pb = c0.seq + bj - c0.pos0(VS);
      if (pb >= 0 && pb < VS * n) ver_piece(p, c0.b, bj, bv, bh, bq, br);
    }
    // After the first page-table loads are out: a division's slow-path branch ahead of them held them back until the
    // scales' cold load landed (and inside the stage loop it cost verify 16 full 3%).
    const float kinv = MODE == 0 && !RA ? rcp_approx(kscale) : 1.f / kscale, vinv = MODE == 0 && !RA ? rcp_approx(vscale) : 1.f / vscale;
    for (int s = 0; s < n; ++s, advance(iss)) {   // iss: stage s, advanced in place (no copy)
      const int slots = slot1;   // loaded two iterations ago
      slot1 = slot2;
      const Cur& cur = iss;
      advance(ahead);
      slot2 = load_pt(ahead, s + 2 < n);
      const int idx = s & (DRS - 1);
      mbar_wait(&empty[idx], (((unsigned)s / DRS) & 1) ^ 1);
      const int pos0 = cur.pos0(VSP);
      if (__all_sync(0xffffffffu, pos0 + VSP <= cur.seq)) {   // every row from the cache (all but a request's last stage)
        const uint32_t be = de + idx * STS, bo = dodd + idx * STS;
#pragma unroll
        for (int hh = 0; hh < HS; ++hh)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t sl = slot_of(slots, RAH ? (ch >> 2) : hh, i);
            const uint32_t d = ((i & 1) ? bo : be) + hh * (64 * ROWB) + i * (4 * ROWB);
            const uint8_t* ka = row_addr(kb, sl);
            cp_async16s_h(d, ka);
            cp_async16s_h(d + KTS, ka + dvk);
          }
        cp_async_arrive(&full[idx]);
        mbar_arrive(&full[idx]);   // no new rows here (they sit at positions >= seq)
        continue;
      }
      uint8_t* kd = ring + idx * STS;
      uint8_t* vd = kd + KTS;
      {
#pragma unroll
        for (int hh = 0; hh < HS; ++hh)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = 64 * hh + 16 * pw + 4 * i + sub, key = RAH ? 64 * (ch >> 2) + row : row, pos = pos0 + key;
            const uint32_t slot = slot_of(slots, RAH ? (ch >> 2) : hh, i);
            const int sch = RAH ? 4 * hc + (ch & 3) : ch;   // the source piece
            if (pos < cur.seq) {
              cp_async16s_h(smem_u32(kd + sw128(row, ch)), p.k_cache + (size_t)slot * ROWB + sch * 16);
              cp_async16s_h(smem_u32(vd + sw128(row, ch)), p.v_cache + (size_t)slot * ROWB + sch * 16);
            } else if (pos >= cur.seq + VL) {   // past the block: V finite (P is 0 there), K anything (its scores are
                                                // masked to -inf); plain stores (zero-fill cp.async took ~0.9 us to issue)
              *reinterpret_cast<uint4*>(vd + sw128(row, ch)) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
      }
      cp_async_arrive(&full[idx]);
      // RAH: key brow of the slot is row brow & 63 of half brow >> 6; only head hc's pieces
      const int brow = cur.seq + bj - pos0;
      const bool bmine = brow >= 0 && brow < VSP && (!RAH || bh == hc);
      const unsigned bmask = __ballot_sync(0xffffffffu, bmine);
      uint4 w;
      if (bmine) {
        if constexpr (ALT) {   // the piece landed long ago (requested at entry); the scales reloaded here, off the loop's
                               // registers
          mbar_wait(pcbar, 0);
          br[0] = *reinterpret_cast<const uint4*>(xpc + 32 * pt);
          br[1] = *reinterpret_cast<const uint4*>(xpc + 32 * pt + 16);
          w = ver_build(kd, vd, p, cur, RAH ? (brow & 63) : brow, bmask, bj, bv, RAH ? (brow >> 6) : bh, bq, 1.f / __ldg(p.k_scale),
                        1.f / __ldg(p.v_scale), br[0], br[1]);
        } else {
          if constexpr (!(RA || MODE == 1)) ver_piece(p, cur.b, bj, bv, bh, bq, br);
          w = ver_build(kd, vd, p, cur, brow, bmask, bj, bv, bh, bq, kinv, vinv, br[0], br[1]);
        }
      }
      mbar_arrive(&full[idx]);
      if (bmine) {
        const long long slot = slot_at(p.page_table + (long long)cur.b * p.max_pages, cur.seq + bj, p.page_shift);
        *reinterpret_cast<uint4*>((bv ? p.v_cache : p.k_cache) + slot * ROWB + bh * 64 + bq * 16) = w;
      }
    }
    if constexpr (RA) {   // the tiny stage's rows (tiny_build's) to their cache rows
      if (mini) {
        // both heads' pieces are staged (RAH: head hc's, by its one building warpgroup)
        if constexpr (RAH) asm volatile("barrier.sync 12, 256;" ::: "memory");
        else asm volatile("barrier.sync 12, 384;" ::: "memory");
        if (pt < (RAH ? 56 : 112)) {
          const int hh = RAH ? hc : pt >= 56 ? 1 : 0, wt = pt - (RAH ? 0 : 56 * hh), tb = 1 + (wt >> 3), tv = (wt >> 2) & 1, tq = wt & 3;
          const long long slot = slot_at(c0.pt, c0.seq + tb, p.page_shift);
          const uint4 w = *reinterpret_cast<const uint4*>(qs + 64 * ROWB + 6144 + ((RAH ? 0 : hh) * 56 + wt) * 16);
          *reinterpret_cast<uint4*>((tv ? p.v_cache : p.k_cache) + slot * ROWB + hh * 64 + tq * 16) = w;
        }
      }
    }
    }   // MODE 0 / 1 producer
  } else {
    // ---------------- consumers: warpgroup wg attends KV head wg (MODE 2: head hc, from half wg of the ring rows)
    if constexpr (MODE == 2) {
      cta_barrier();
    } else if constexpr (NC == 4) {
      if constexpr (RA) {   // the consumers' inputs first (setmaxnreg then waits for them): the thread's query row (ALT: token
                            // 2 w4 + j of head 8 h + g), its RoPE frequencies, the scales; v89 requested them ~0.6 us later,
                            // behind the CTA barrier (load_q's loads, the prologue's scale loads ahead of the length)
        // RAH: every warpgroup's query head is the CTA's KV head (r >> 1 of the request's 4 CTAs)
        const int jq = wg >> 1, hq0 = RAH ? ((int)blockIdx.x - c0.b * p.kpr) >> 1 : wg & 1, w4q = warp & 3, gq = lane >> 2,
                  tq = lane & 3;
        const __nv_bfloat16* qr = p.qkv + ((long long)c0.b * VL + 2 * w4q + jq) * QKVW + (8 * hq0 + gq) * 64;
#pragma unroll
        for (int u = 0; u < 4; ++u) qraw[0][u] = *reinterpret_cast<const uint2*>(qr + 16 * u + 4 * tq);
        if (p.rope) {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const float2 f = __ldg(reinterpret_cast<const float2*>(p.inv_freq + 8 * u + 2 * tq));
            ifq[2 * u] = f.x;
            ifq[2 * u + 1] = f.y;
          }
        }
        kscale = __ldg(p.k_scale);
        vscale = __ldg(p.v_scale);
        // tiny_build's inputs if this is its request's last CTA (whether its last stage is the tiny one is known only with the
        // length): piece wt < 56 of a j = 1 warpgroup is token 1 + wt / 8's key (bit 2 of wt clear) or value, dims 16 (wt & 3)..
        const int wt = tid & 127;
        // (RAH: either CTA of the head's pair, its half-0 warpgroup: rank 1 takes the tiny stage unless it has no ring slot)
        if (jq == 1 && (RAH ? (wg & 1) == 0 : (int)blockIdx.x - c0.b * p.kpr == p.kpr - 1) && wt < 56) {
          const __nv_bfloat16* src = p.qkv + ((long long)c0.b * VL + 1 + (wt >> 3)) * QKVW + ((wt >> 2) & 1 ? VOFF : KOFF) +
                                     hq0 * 64 + (wt & 3) * 16;
          tpc[0] = *reinterpret_cast<const uint4*>(src);
          tpc[1] = *reinterpret_cast<const uint4*>(src + 8);
        }
      }
      asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
      if constexpr (RA) {   // the length has landed (setmaxnreg waited for it), uniform from here (see the prologue)
        c0.seq = __shfl_sync(0xffffffffu, c0.seq, 31);
        ra_part();
        if constexpr (RAH) {   // the owner rows' gate logits (row r: token 4 rank + r / 8, query head 8 hc + r % 8), long before use:
                               // a row a warp per load (dims 2 lane, + 1 of rows warp, warp + 16), one line each; the owner merge
                               // takes its words by shuffles (loaded in its own map, 4 dims of a row a half-warp, two lines a load,
                               // the loop ended ~0.15 us later: fda_v93f6, scratch/v93f/rsf2.py)
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int r = warp + 16 * k;
            gwr[k] = *reinterpret_cast<const uint32_t*>(p.qkv + ((long long)c0.b * VL + 4 * rank + (r >> 3)) * QKVW + GOFF +
                                                        (8 * hc + (r & 7)) * 64 + 2 * lane);
          }
        }
      }
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 200;\n" ::: "memory");
    }
    if constexpr (MODE == 1) {   // the length and the scales, loaded by the producer (no consumer load is then in flight at
                                 // load_q's proxy fence, which would wait for it), and the stage barriers set up
      asm volatile("barrier.sync 15, 544;" ::: "memory");
      c0.seq = s_seq[0];
      kscale = __int_as_float(s_seq[1]);
      vscale = __int_as_float(s_seq[2]);
    }
    // NC = 4: warpgroup 2 jh + h takes head h and the 64-key half jh of every stage (HW = 1 half a warpgroup)
    constexpr int HW = NC == 4 ? 1 : HS;
    // NC = 4's softmax knobs, re-swept for four consumer warps a scheduler: all exponentials on MUFU (SPLIT: verify 32 / 16
    // full -4.9 / -4.6% against 6/16; ALT: 6/16 +1..+3%), and SPLIT's P offset 6 with lazy-rescale threshold 2.8 (P <= 2^(PO +
    // TAU) < 448; numerics_2026-10-26.md); ALT keeps PO 8 / TAU 0.8 (PO 6 measured no better there). The other verify kernels
    // keep 6/16, PO 8, TAU 0.8.
    constexpr int KEMU = NC == 4 ? 0 : 6;
    constexpr bool OLDW = RA || NC == 4;   // QK(k) and PV(k - 1) retired by one wait (below)
    // (the fast path's linear-exponent constants assume P offset PO = 8: it keeps TAU, or P would pass 2^(8 + 2.8) > 448 and
    // saturate in E4M3)
    constexpr float KPO = SPLIT ? 6.0f : PO, KTAU = SPLIT && EXACT ? 2.8f : TAU;
    const int h = NC == 4 ? (wg & 1) : wg, jh = NC == 4 ? (wg >> 1) : 0, w4 = warp & 3, g = lane >> 2, t = lane & 3;
    const int hq = MODE == 2 || RAH ? hc : h;   // the KV head of this warpgroup's rows (h itself picks the ring half)
    const int fb = MODE == 2 ? h * DRS : 0;   // its full / empty barriers
    // the request's row (token * NQ + query head) of owned row r: MODE 2 owns rows of head hc (r = token * 8 + head - 8 hc)
    auto grow = [&](int r) { return MODE == 2 ? (r >> 3) * NQ + 8 * hc + (r & 7) : r; };
    if constexpr (MODE == 2) {
#pragma unroll
      for (int k = 0; k < GW; ++k) {   // gate logits of the rows this CTA may finish (prefetched into L2)
        const int o = warp + 8 * k, R = grow(rank + o * CS);
        if (o < OWN) graw[k] = *reinterpret_cast<const uint32_t*>(p.qkv + ((long long)c0.b * VL + R / NQ) * QKVW + GOFF + (R % NQ) * 64 + 2 * lane);
      }
    }
    const VtAddr vta = vt_addr(h, w4, lane);
    // The softmax scale in half precision (the f16 fma applies exactly this value to every score of every stage)
    const float sc = EXACT ? p.sc_log2 * kscale : f16r(p.sc_log2 * kscale);   // f16: the f16 fma applies exactly it
    const uint32_t sc2 = h2splat(-sc * (1.f / 64.f));   // nsc of the linear exponent
    const Desc kdesc = desc_of(smem_u32(ring) + 64 * h), vdesc = desc_of(smem_u32(vt) + 64 * h);
    uint32_t qa[2][4], pa[HW][2][4];   // Q (unless QS); P of each 64-key half this warpgroup takes
    constexpr bool QS = NC == 4;       // Q from shared memory (SS-mode QK): 8 registers fewer
    const Desc qdesc = desc_of(smem_u32(qs + (ALT ? 0 : jh) * (64 * ROWB)) + 64 * h);   // ALT: the head's shared tile
    // the V^T buffer of stage s (half hh): ALT, warpgroup j's own pair, by its stages' parity (s = j + 2 i: (s >> 1) & 1 = i & 1)
    auto vtbuf = [&](int s, int hh) { return ALT ? 2 * jh + ((s >> 1) & 1) : (s & 1) * HS + hh; };
    float dx[4];   // MODE 2: S of the extension keys (keys 64..71 of the window's last unit; masked for every other unit)
    uint32_t pax[4] = {0u, 0u, 0u, 0u};   // their P (an MMA k-step of 32 keys, keys 8..31 zero)
    const Desc kxdesc = desc_of(smem_u32(kx) + 64 * h), vxdesc = desc_of(smem_u32(vtx) + 64 * h);
    float o[36], m[2], l[2];   // O (dims 8i + 2t, + 1) and, at 32..35, l from the ones rows (the PV MMA's accumulator)
    // S of each 64-key half: FP32 (EXACT) or two f16 a register (m, in log2 units, then stays f16-representable)
    std::conditional_t<EXACT, float, uint32_t> d[HW][EXACT ? 32 : 16];
    // the reference a row's maximum sets: exact, or the one the linear exponent's f16 row constant really applies
    auto ref_of = [&](float mx) { return EXACT ? mx * sc : lx_ref(f16r(mx * sc)); };
    // ALT: the head's two warpgroups split its 64 query rows (warpgroup j prepares rows 16 w4 + 8 j + g, token 2 w4 + j) into
    // one tile they share: half the normalize / RoPE work and no duplicate loads (four warpgroups each preparing all 64
    // made Q ready 0.5-0.8 us later than the two-warpgroup kernel, ra_stamps / stamps_m1)
    constexpr int NQR = ALT ? 1 : 2;   // rows a thread prepares
    auto load_q = [&](const Cur& x) {   // rows r0 / r1 = tokens 2 w4 / 2 w4 + 1 of head 8 hq + g, dims 16u + 4t..+3
      float q[2][16];
#pragma unroll
      for (int ri = 0; ri < NQR; ++ri) {
        const int rr = ALT ? jh : ri;
        const __nv_bfloat16* qr = p.qkv + ((long long)x.b * VL + 2 * w4 + rr) * QKVW + (8 * hq + g) * 64;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint2 v = MODE == 2 ? qraw[rr][u]   // MODE 2: at entry; MODE 1: copied at entry; RA: before setmaxnreg
                          : RA ? qraw[0][u]
                          : MODE == 1 ? *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(xstage) + (2 * w4 + rr) * 1024 + (8 * hq + g) * 64 + 16 * u + 4 * t)
                                      : *reinterpret_cast<const uint2*>(qr + 16 * u + 4 * t);
          q[ri][4 * u] = __uint_as_float(v.x << 16); q[ri][4 * u + 1] = __uint_as_float(v.x & 0xffff0000u);
          q[ri][4 * u + 2] = __uint_as_float(v.y << 16); q[ri][4 * u + 3] = __uint_as_float(v.y & 0xffff0000u);
        }
      }
#pragma unroll
      for (int ri = 0; ri < NQR; ++ri) {
        const int rr = ALT ? jh : ri;
        rms16(q[ri], p.eps);
        bf16r_n<16>(q[ri]);   // FusedQKNorm's BF16 q: the normalized row is rounded before RoPE too
        if (p.rope) {
          const float pos = (float)(x.seq + 2 * w4 + rr);
#pragma unroll
          for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              float cs, sn;
              if constexpr (MODE == 2) {   // the CTA's angle table
                const float2 r = rope_t[(2 * w4 + rr) * 32 + 8 * u + 2 * t + e];
                cs = r.x;
                sn = r.y;
              } else {
                sincos_fast(pos * (RA ? ifq[2 * u + e] : __ldg(p.inv_freq + 8 * u + 2 * t + e)), sn, cs);
              }
              const float a = q[ri][4 * u + 2 * e], b = q[ri][4 * u + 2 * e + 1];
              q[ri][4 * u + 2 * e] = a * cs - b * sn;
              q[ri][4 * u + 2 * e + 1] = a * sn + b * cs;
            }
          bf16r_n<16>(q[ri]);
        }
      }
      if constexpr (QS) {   // row 16 w4 + 8 rr + g (token 2 w4 + rr, head g) of its tile, bytes 64 h + 16 u + 4 t..
#pragma unroll
        for (int ri = 0; ri < NQR; ++ri) {
          const int rr = ALT ? jh : ri;
#pragma unroll
          for (int u = 0; u < 4; ++u)
            *reinterpret_cast<uint32_t*>(qs + (ALT ? 0 : jh) * (64 * ROWB) + sw128(16 * w4 + 8 * rr + g, 4 * h + u) + 4 * t) =
                pack4(q[ri][4 * u], q[ri][4 * u + 1], q[ri][4 * u + 2], q[ri][4 * u + 3]);
        }
        fence_async();   // the wgmma reads Q through the async proxy
        // ALT (= RA): all four consumer warpgroups, which also publishes thread 0's ring-barrier init to them (v89: 13 + h,
        // the head's pair, behind the CTA barrier)
        if constexpr (ALT) asm volatile("bar.sync 13, 512;" ::: "memory");   // both warpgroups' rows of each head
        else asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");   // the warpgroup's 64 rows are written
      } else {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          qa[ks][0] = pack4(q[0][8 * ks], q[0][8 * ks + 1], q[0][8 * ks + 2], q[0][8 * ks + 3]);
          qa[ks][1] = pack4(q[1][8 * ks], q[1][8 * ks + 1], q[1][8 * ks + 2], q[1][8 * ks + 3]);
          qa[ks][2] = pack4(q[0][8 * ks + 4], q[0][8 * ks + 5], q[0][8 * ks + 6], q[0][8 * ks + 7]);
          qa[ks][3] = pack4(q[1][8 * ks + 4], q[1][8 * ks + 5], q[1][8 * ks + 6], q[1][8 * ks + 7]);
        }
      }
    };
    auto qk = [&](int s) {   // issue S = Q K^T of stage s, both halves in one group
      const int fi = s & (DRS - 1);
      mbar_wait(&full[fb + fi], ((unsigned)s / DRS) & 1);
      wg_fence();
      if constexpr (HW == 2) {   // both halves in one MMA per k-step
        if constexpr (EXACT) {
          wgmma_n128(d[0], d[HW - 1], qa[0], kdesc + fi * (STS >> 4), 0);
          wgmma_n128(d[0], d[HW - 1], qa[1], kdesc + fi * (STS >> 4) + 2, 1);
        } else {
          wgmma_n128h(d[0], d[HW - 1], qa[0], kdesc + fi * (STS >> 4), 0);
          wgmma_n128h(d[0], d[HW - 1], qa[1], kdesc + fi * (STS >> 4) + 2, 1);
        }
      } else {
#pragma unroll
        for (int hh = 0; hh < HW; ++hh) {
          const int ha = SPLIT ? jh : hh;   // the half's place in the stage
          if constexpr (EXACT && QS) {
            wgmma_n64_ss(d[hh], qdesc, kdesc + fi * (STS >> 4) + ha * (VK * ROWB >> 4), 0);
            wgmma_n64_ss(d[hh], qdesc + 2, kdesc + fi * (STS >> 4) + ha * (VK * ROWB >> 4) + 2, 1);
          } else if constexpr (QS) {
            wgmma_n64h_ss(d[hh], qdesc, kdesc + fi * (STS >> 4) + ha * (VK * ROWB >> 4), 0);
            wgmma_n64h_ss(d[hh], qdesc + 2, kdesc + fi * (STS >> 4) + ha * (VK * ROWB >> 4) + 2, 1);
          } else if constexpr (EXACT) {
            wgmma_n64(d[hh], qa[0], kdesc + fi * (STS >> 4) + ha * (VK * ROWB >> 4), 0);
            wgmma_n64(d[hh], qa[1], kdesc + fi * (STS >> 4) + ha * (VK * ROWB >> 4) + 2, 1);
          } else {
            wgmma_n64h(d[hh], qa[0], kdesc + fi * (STS >> 4) + ha * (VK * ROWB >> 4), 0);
            wgmma_n64h(d[hh], qa[1], kdesc + fi * (STS >> 4) + ha * (VK * ROWB >> 4) + 2, 1);
          }
        }
      }
      if constexpr (MODE == 2) {   // the extension keys (every unit: no branch among the MMAs; only the last one's count)
        wgmma_n8(dx, qa[0], kxdesc, 0);
        wgmma_n8(dx, qa[1], kxdesc + 2, 1);
      }
      wg_commit();
    };
    auto transpose_nf = [&](int s) {   // V_h^T of stage s into buffer s & 1 (its last PV, of s - 2, is complete)
#pragma unroll
      for (int hh = 0; hh < HW; ++hh) {
        const int ha = SPLIT ? jh : hh;
        ver_transpose(smem_u32(ring + (s & (DRS - 1)) * STS + KTS + ha * VK * ROWB), smem_u32(vt + vtbuf(s, ha) * VTB), vta);
      }
    };
    auto transpose = [&](int s) { transpose_nf(s); fence_async(); };
    uint32_t vr[HW][2][4];   // V(k) as ldmatrix left it, between transpose_ld and transpose_st
    auto transpose_ld = [&](int s) {
#pragma unroll
      for (int hh = 0; hh < HW; ++hh) ver_transpose_ld(smem_u32(ring + (s & (DRS - 1)) * STS + KTS + hh * VK * ROWB), vta, vr[hh]);
    };
    auto transpose_st = [&](int s) {
#pragma unroll
      for (int hh = 0; hh < HW; ++hh) ver_transpose_st(smem_u32(vt + ((s & 1) * HS + hh) * VTB), vta, vr[hh]);
    };
    auto mask = [&](const Cur& x) {   // only the stages at a request's edges hold keys to mask
#pragma unroll
      for (int hh = 0; hh < HW; ++hh) {
        const int pos = x.pos0(VSP) + VK * (SPLIT ? jh : RAH ? h : hh), kend0 = x.seq + 1 - pos;
        const int kbeg0 = p.window ? x.seq - p.window + 1 - pos : -(1 << 30);
        if (kend0 < VK || kbeg0 + VL - 1 > 0) ver_mask(d[hh], w4, t, kend0, kbeg0);
      }
    };
    auto rowmax = [&](float (&mx)[2]) { ver_rowmax<HW>(d, mx); };
    auto p_all = [&]() {   // P of every half against m
      if constexpr (EXACT) {
#pragma unroll
        for (int hh = 0; hh < HW; ++hh) ver_p<KEMU>(d[hh], pa[hh], m, sc, KPO);
      } else {
        const uint32_t n0 = h2splat(lx_c1(m[0])), n1 = h2splat(lx_c1(m[1]));
#pragma unroll
        for (int hh = 0; hh < HW; ++hh) ver_p(d[hh], pa[hh], sc2, n0, n1);
      }
    };
    auto fence_d = [&]() {
#pragma unroll
      for (int hh = 0; hh < HW; ++hh) fence_regs(d[hh]);
    };
    // O += P V of stage s, once the warpgroup's V^T_s is whole: accumulated in the MMA across the request's
    // stages, as FA3's FP8 path does (no FP32 promotion step).
    auto pv_issue = [&](int s) {
      asm volatile("bar.sync %0, 128;" :: "r"(NC == 4 ? 4 + wg : 1 + h) : "memory");   // NC 4: 4..7 (3 is the j = 0 pair's)
      wg_fence();
#pragma unroll
      for (int hh = 0; hh < HW; ++hh) {
        const int ha = SPLIT ? jh : hh;
        wgmma_n72(o, pa[hh][0], vdesc + vtbuf(s, ha) * (VTB >> 4), 1);
        wgmma_n72(o, pa[hh][1], vdesc + vtbuf(s, ha) * (VTB >> 4) + 2, 1);
      }
      if constexpr (MODE == 2) wgmma_n72(o, pax, vxdesc, 1);
      wg_commit();
    };
    auto pv_done = [&]() {   // after the wait: O is whole again, and P_s is free
      fence_regs(o);
#pragma unroll
      for (int hh = 0; hh < HW; ++hh) fence_regs(pa[hh]);
    };
    // The consumers are done with stage s's ring slot: NC = 4, one arrival per warp (the warp's reads are ordered before
    // lane 0's release by the __syncwarp); otherwise one per thread.
    auto release = [&](int s) {
      if constexpr (NC == 4) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[fb + (s & (DRS - 1))]);
      } else {
        mbar_arrive(&empty[fb + (s & (DRS - 1))]);
      }
    };
    // Request-aligned (RA): the CTA's partial of its request at slot blockIdx.x of the zeroed exchange area (acc): 128
    // rows of O / l in FP16, 128 bytes apart, in the writer thread's order (word 8 t + i holds dims 8 i + 2 t, + 1), so
    // each row-thread's two 16-byte stores fill one whole 32-byte sector (rows 144 bytes apart, (m, l) inline, split
    // sectors: the stores cost ~2.5 us); (m, l) in an array of their own after every slot's rows; every word as its
    // bits + 1 (see xenc); then the request's count, relaxed: no fence waits for the stores, the merging CTAs check
    // every word they read instead (and zero it).
    uint32_t* const ra_x = reinterpret_cast<uint32_t*>(p.acc);
    uint32_t* const ra_ml = ra_x + (long long)gridDim.x * (VL * NQ) * 32;   // [slot][128 rows][2 words]
    // The count first, then the rows: the count is only a hint (the merge checks every word it reads and reads a word
    // again until it has landed), so the arrival need not wait behind the CTA's 17 KB of row stores (it was issued after
    // them and reached L2 ~0.5-0.9 us later: ra_stamps.py), and the returned count tells the last holder that it is the
    // last (its own spin load used to queue behind its stores too).
    int ra_prev = 0;   // tid 0: the request's count before this CTA's arrival
    auto finish_ra = [&](int b) {
      if (tid == 0) ra_prev = atom_relaxed_add(p.counters + b, 1);
      uint32_t* xs = ra_x + (long long)blockIdx.x * (VL * NQ) * 32;
      uint32_t* ms = ra_ml + (long long)blockIdx.x * (VL * NQ) * 2;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int R = (2 * w4 + rr) * NQ + 8 * h + g;
        const float il = l[rr] > 0.f ? rcp_approx(l[rr]) : 0.f;
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = pack_h2(o[4 * i + 2 * rr] * il, o[4 * i + 2 * rr + 1] * il) + 1u;
        st_relaxed4(xs + R * 32 + 8 * t, w[0], w[1], w[2], w[3]);
        st_relaxed4(xs + R * 32 + 8 * t + 4, w[4], w[5], w[6], w[7]);
        if (t == 0) st_relaxed2(ms + 2 * R, xenc(m[rr]), xenc(l[rr]));
      }
    };
    // Its merge: the holders are the request's first nh = min(ncb, kpr) CTAs (see the split); holder j merges rows
    // [128 j / nh, 128 (j + 1) / nh). Threads take 4 words (8 dims) of a row, groups of rp rows (a power of two) split
    // the holders, four partials in flight a round; groups combine by shuffles within a warp, then through shared
    // memory (at most 7 folds). The gate logits are requested before the wait; the output in fast math.
    auto merge_ra = [&](int b) {
      const int nh = min(c0.ncb, p.kpr), j = (int)blockIdx.x % p.kpr, c = tid & 7, q = tid >> 3;
      const int r0 = (VL * NQ) * j / nh, rows = (VL * NQ) * (j + 1) / nh - r0;
      const int rp = rows > 16 ? 32 : rows > 8 ? 16 : rows > 4 ? 8 : rows > 2 ? 4 : rows > 1 ? 2 : 1, ng = 32 / rp;
      const int grp = q / rp, dbase = 32 * (c & 1) + 2 * (c >> 1);   // this thread's dims: dbase + 8 u, + 1
      uint32_t* xb = ra_x + (long long)(b * p.kpr) * (VL * NQ) * 32;   // holder i's rows at + i 128 32
      uint32_t* mb = ra_ml + (long long)(b * p.kpr) * (VL * NQ) * 2;   // its (m, l) words at + i 128 2
      auto gate = [&](int R, uint32_t (&gw)[4]) {
#pragma unroll
        for (int u = 0; u < 4; ++u)
          gw[u] = *reinterpret_cast<const uint32_t*>(p.qkv + ((long long)b * VL + (R >> 4)) * QKVW + GOFF + (R & 15) * 64 + dbase + 8 * u);
      };
      uint32_t gw0[4] = {0u, 0u, 0u, 0u};
      if (grp == 0 && (q & (rp - 1)) < rows) gate(r0 + (q & (rp - 1)), gw0);
      int ra_prev2 = 0;   // tid 0: the count before this CTA's second arrival (its value is needed only at the end)
      if (tid == 0) {
        if (ra_prev != nh - 1) while (ld_relaxed(p.counters + b) < nh) {}   // the last to arrive need not wait
        ra_prev2 = atom_relaxed_add(p.counters + b, 1);
      }
      asm volatile("bar.sync 3, 256;" ::: "memory");
      const unsigned rmask = 0xffu << (lane & 24);   // the 8 lanes of this thread's row
      float* red = reinterpret_cast<float*>(ring);   // the ring is free after the loop: [256][10]
      for (int base = 0; base < rows; base += 32) {   // one pass unless rows > 32 (then ng = 1)
        const int rr = base + (q & (rp - 1)), R = r0 + rr;
        const bool live = rr < rows;
        uint32_t gw[4] = {gw0[0], gw0[1], gw0[2], gw0[3]};
        if (base > 0 && live && grp == 0) gate(R, gw);
        float M = -INFINITY, L = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        auto fold = [&](float m2, float l2, const float (&a2)[8]) {   // a2: O / l of a partial, weighed by l2 here
          const float Mn = fmaxf(M, m2), x0 = ex2(M - Mn), x1 = ex2(m2 - Mn) * l2;
          M = Mn;
          L = L * x0 + x1;
#pragma unroll
          for (int e = 0; e < 8; ++e) a[e] = a[e] * x0 + a2[e] * x1;
        };
        for (int k0 = grp; k0 < nh; k0 += 4 * ng) {
          uint4 ov[4];
          uint2 mw[4];
          for (;;) {   // the count went up without a fence: a word still 0 has not landed, read again
            bool ok = true;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              ov[u] = make_uint4(1u, 1u, 1u, 1u);
              mw[u] = make_uint2(xenc(-INFINITY), 1u);
              if (live && k0 + u * ng < nh) {
                const long long rw = (long long)(k0 + u * ng) * (VL * NQ) + R;
                ov[u] = ld_relaxed4(xb + rw * 32 + 4 * c);
                mw[u] = ld_relaxed2(mb + 2 * rw);
              }
              ok = ok && ov[u].x && ov[u].y && ov[u].z && ov[u].w && mw[u].x && mw[u].y;
            }
            if (ok) break;
          }
          __syncwarp(rmask);   // the row's 8 lanes have read its (m, l)
          float2 ml[4];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            ml[u] = make_float2(xdec(mw[u].x), xdec(mw[u].y));
            if (live && k0 + u * ng < nh) {   // zero again for the next call
              const long long rw = (long long)(k0 + u * ng) * (VL * NQ) + R;
              *reinterpret_cast<uint4*>(xb + rw * 32 + 4 * c) = make_uint4(0u, 0u, 0u, 0u);
              if (c == 0) *reinterpret_cast<uint2*>(mb + 2 * rw) = make_uint2(0u, 0u);
            }
          }
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            if (!(ml[u].y > 0.f)) continue;
            const uint32_t w[4] = {ov[u].x - 1u, ov[u].y - 1u, ov[u].z - 1u, ov[u].w - 1u};
            float a2[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
              a2[2 * e] = f.x;
              a2[2 * e + 1] = f.y;
            }
            fold(ml[u].x, ml[u].y, a2);
          }
        }
        if (ng > 1) {
          auto fold_from = [&](float m2, float l2, const float (&a2)[8]) {   // a2 already weighed
            if (!(l2 > 0.f)) return;
            const float Mn = fmaxf(M, m2), x0 = ex2(M - Mn), x1 = ex2(m2 - Mn);
            M = Mn;
            L = L * x0 + l2 * x1;
#pragma unroll
            for (int e = 0; e < 8; ++e) a[e] = a[e] * x0 + a2[e] * x1;
          };
          auto shfl_fold = [&](int sh) {   // the group sh / 8 lanes away holds the same row and dims
            const float m2 = __shfl_xor_sync(0xffffffffu, M, sh), l2 = __shfl_xor_sync(0xffffffffu, L, sh);
            float a2[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) a2[e] = __shfl_xor_sync(0xffffffffu, a[e], sh);
            fold_from(m2, l2, a2);
          };
          if (rp == 1) shfl_fold(8);
          if (rp <= 2) shfl_fold(16);
          const int nw = rp < 4 ? 8 : ng, st = rp < 4 ? 32 : 8 * rp;   // holders of a (row, dims) left, their stride
          float* mine = red + tid * 10;
          mine[0] = M; mine[1] = L;
#pragma unroll
          for (int e = 0; e < 8; ++e) mine[2 + e] = a[e];
          asm volatile("bar.sync 3, 256;" ::: "memory");
          if (tid < st)
            for (int g2 = 1; g2 < nw; ++g2) {
              const float* o2 = red + (tid + st * g2) * 10;
              float a2[8];
#pragma unroll
              for (int e = 0; e < 8; ++e) a2[e] = o2[2 + e];
              fold_from(o2[0], o2[1], a2);
            }
          asm volatile("bar.sync 3, 256;" ::: "memory");   // the scratch is free for the next pass
        }
        // RMSNorm(a / L * v_scale) * sigmoid(gate) of dims dbase + 8 u, + 1; the row's other dims on its 8 lanes
        const float inv = L > 0.f ? __fdividef(vscale, L) : 0.f;
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) a[e] *= inv;
        bf16r_n<8>(a);   // FA3's BF16 output, which rms_norm_gate reads
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(a[e], a[e], ss);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rn = rsqrtf(ss * (1.f / 64.f) + p.eps);
        if (live && grp == 0) {
          __nv_bfloat16* orow = p.out + ((long long)b * VL + (R >> 4)) * (NQ * 64) + (R & 15) * 64 + dbase;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const float g0 = __uint_as_float(gw[u] << 16), g1 = __uint_as_float(gw[u] & 0xffff0000u);
            *reinterpret_cast<__nv_bfloat162*>(orow + 8 * u) =
                __floats2bfloat162_rn(__fdividef(a[2 * u] * rn, 1.f + __expf(-g0)), __fdividef(a[2 * u + 1] * rn, 1.f + __expf(-g1)));
          }
        }
      }
      if (tid == 0 && ra_prev2 == 2 * nh - 1) p.counters[b] = 0;   // the last second arrival resets the count
    };
    // RA's tiny last stage (keys 0..6 = tokens 1..7, key c seen by token jt iff c < jt; rows 7.. are zeros), EXACT: S of
    // 8 keys in FP32, its row maxima and the loop's lazy rescale, P = 2^(s sc - (m - PO)) in the PV A fragment's block 0
    // (the rest 0), V^T of keys 0..31, one PV k-step. The CTA's last PV (of k - 1) is complete: V^T buffer k & 1 is free.
    auto mini_stage = [&](int k) {
      const int fi = k & (DRS - 1), vb = ALT ? 2 * jh : (k & 1) * HS;   // ALT: either buffer of the pair (its PVs are done)
      mbar_wait(&full[fi], ((unsigned)k / DRS) & 1);
      float dm[4] = {0.f, 0.f, 0.f, 0.f};
      wg_fence();
      if constexpr (QS) {
        wgmma_n8_ss(dm, qdesc, kdesc + fi * (STS >> 4), 0);
        wgmma_n8_ss(dm, qdesc + 2, kdesc + fi * (STS >> 4) + 2, 1);
      } else {
        wgmma_n8(dm, qa[0], kdesc + fi * (STS >> 4), 0);
        wgmma_n8(dm, qa[1], kdesc + fi * (STS >> 4) + 2, 1);
      }
      wg_commit();
      ver_transpose_lo(smem_u32(ring + fi * STS + KTS), smem_u32(vt + vb * VTB), vta);
      wg_wait0();
      fence_regs(dm);
      release(k);
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (2 * t + (c & 1) >= 2 * w4 + (c >> 1)) dm[c] = -INFINITY;
      float mx[2];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        float a = fmaxf(dm[2 * rr], dm[2 * rr + 1]);
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        mx[rr] = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
      }
      const float mn0 = fmaxf(m[0], ref_of(mx[0])), mn1 = fmaxf(m[1], ref_of(mx[1]));
      if (__any_sync(0xffffffffu, mn0 > m[0] + KTAU || mn1 > m[1] + KTAU)) {
        const float a0 = mn0 == -INFINITY ? 1.f : ex2(m[0] - mn0), a1 = mn1 == -INFINITY ? 1.f : ex2(m[1] - mn1);
#pragma unroll
        for (int i = 0; i < 9; ++i) {   // O and its l columns
          o[4 * i] *= a0; o[4 * i + 1] *= a0;
          o[4 * i + 2] *= a1; o[4 * i + 3] *= a1;
        }
        m[0] = mn0;
        m[1] = mn1;
      }
      const float o0 = m[0] == -INFINITY ? 0.f : m[0] - KPO, o1 = m[1] == -INFINITY ? 0.f : m[1] - KPO;
      const uint32_t pm[4] = {pack4(ex2(fmaf(dm[0], sc, -o0)), ex2(fmaf(dm[1], sc, -o0)), 0.f, 0.f),
                              pack4(ex2(fmaf(dm[2], sc, -o1)), ex2(fmaf(dm[3], sc, -o1)), 0.f, 0.f), 0u, 0u};
      fence_async();   // V^T (generic-proxy stores) before the async-proxy MMA reads it
      asm volatile("bar.sync %0, 128;" :: "r"(NC == 4 ? 4 + wg : 1 + h) : "memory");   // the warpgroup's V^T is whole
      wg_fence();
      wgmma_n72(o, pm, vdesc + vb * (VTB >> 4), 1);
      wg_commit();
      wg_wait0();
      fence_regs(o);
    };
    // RA's tiny last stage (tokens 1..7 as keys, no cache rows) on the request's last CTA, split in time (fda_v89d7): its rows are
    // built early, by the j = 1 warpgroups before load_q's barrier (tiny_build: the Q-prep phase, while the SFU is idle), and
    // attended late, by the j = 0 warpgroups right after their ring stages (mini_end: j = 0 ends ~0.4 us before j = 1, whose
    // last stage is the CTA's last, so the attention fits under it). v89 built them in the producer behind the request's last
    // regular stage (that CTA ended ~0.7-0.9 us after the others: every merge of the request waited for it); built and attended
    // together before the ring stages (d6), the build's 16 sin / cos a thread queued on the SFU behind j = 0's first stage's
    // exponentials and took ~1 us (scratch/v89d/rsd.py). The rows go to a 5 KB tile in the second Q tile (ALT uses one): the
    // keys at rows 0..7 (sw128, head h's 64 B a row), the values at rows 8..39 as a ring stage's V (rows 15..39 zero: keys
    // 7..31 of the PV k-step), and the pieces staged at + 6 KB for the producer, which stores them to their cache rows after
    // its ring stages (named barrier 12).
    uint8_t* const ttile = qs + 64 * ROWB;
    auto tiny_build = [&]() {   // the j = 1 warpgroup of head h, request's last CTA
      const int wt = tid & 127, tb = 1 + (wt >> 3), tv = (wt >> 2) & 1, tq = wt & 3;
      {   // the zero value rows 15..39 of head h's half (key rows 7..31; a key row 7 is masked, any finite value)
        for (int i = wt; i < 25 * 4; i += 128) {
          const int row = 15 + (i >> 2);
          *reinterpret_cast<uint4*>(ttile + sw128(row, 4 * h + (i & 3))) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (wt < 64) {   // warps 0 and 1 whole (the RMSNorm's quad shuffles); the pieces are wt < 56
        float v[16];
        bf16x8_to_f32(tpc[0], v);
        bf16x8_to_f32(tpc[1], v + 8);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        float f = 1.f / vscale;
        if (!tv) {
          const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] *= r;
          bf16r_n<16>(v);   // FusedQKNorm's BF16 k: the normalized row is rounded before RoPE too
          if (p.rope) {
            const float4 fa = __ldg(reinterpret_cast<const float4*>(p.inv_freq + 8 * tq));
            const float4 fb = __ldg(reinterpret_cast<const float4*>(p.inv_freq + 8 * tq + 4));
            const float fr[8] = {fa.x, fa.y, fa.z, fa.w, fb.x, fb.y, fb.z, fb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // cos / sin at the reference's float angle
              float sn, cs;
              sincos_fast((float)(c0.seq + tb) * fr[i], sn, cs);
              const float e = v[2 * i], o2 = v[2 * i + 1];
              v[2 * i] = e * cs - o2 * sn;
              v[2 * i + 1] = e * sn + o2 * cs;
            }
            bf16r_n<16>(v);
          }
          f = 1.f / kscale;
        }
        if (f != 1.f) {   // the cache rows as SGLang stores them: divided by the scale in BF16 when set, then E4M3
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] *= f;
          bf16r_n<16>(v);
        }
        const uint4 w = make_uint4(pack4(v[0], v[1], v[2], v[3]), pack4(v[4], v[5], v[6], v[7]), pack4(v[8], v[9], v[10], v[11]),
                                   pack4(v[12], v[13], v[14], v[15]));
        if (wt < 56) {
          *reinterpret_cast<uint4*>(ttile + 6144 + (h * 56 + wt) * 16) = w;
          *reinterpret_cast<uint4*>(ttile + sw128((tv ? 8 : 0) + tb - 1, 4 * h + tq)) = w;
        }
      }
      fence_async();   // the MMAs read the keys through the async proxy (load_q's barrier follows)
      if constexpr (RAH) asm volatile("barrier.arrive 12, 256;" ::: "memory");   // the staged pieces, for the producer's cache
      else asm volatile("barrier.arrive 12, 384;" ::: "memory");                 // stores
    };
    // mini_stage's attention of the tiny stage from ttile, by the j = 0 warpgroup of head h after its ring stages (its V^T buffers
    // are free: its last PV is complete)
    auto mini_end = [&]() {
      const int vb = 2 * jh;
      float dm[4] = {0.f, 0.f, 0.f, 0.f};
      const Desc ktd = desc_of(smem_u32(ttile) + 64 * h);
      wg_fence();
      wgmma_n8_ss(dm, qdesc, ktd, 0);
      wgmma_n8_ss(dm, qdesc + 2, ktd + 2, 1);
      wg_commit();
      ver_transpose_lo(smem_u32(ttile + 8 * ROWB), smem_u32(vt + vb * VTB), vta);
      wg_wait0();
      fence_regs(dm);
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (2 * t + (c & 1) >= 2 * w4 + (c >> 1)) dm[c] = -INFINITY;   // key c' (token c' + 1) seen by token jt iff c' < jt
      float mx[2];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        float a = fmaxf(dm[2 * rr], dm[2 * rr + 1]);
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        mx[rr] = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
      }
      const float mn0 = fmaxf(m[0], ref_of(mx[0])), mn1 = fmaxf(m[1], ref_of(mx[1]));
      if (__any_sync(0xffffffffu, mn0 > m[0] + KTAU || mn1 > m[1] + KTAU)) {
        const float a0 = mn0 == -INFINITY ? 1.f : ex2(m[0] - mn0), a1 = mn1 == -INFINITY ? 1.f : ex2(m[1] - mn1);
#pragma unroll
        for (int i = 0; i < 9; ++i) {   // O and its l columns
          o[4 * i] *= a0; o[4 * i + 1] *= a0;
          o[4 * i + 2] *= a1; o[4 * i + 3] *= a1;
        }
        m[0] = mn0;
        m[1] = mn1;
      }
      const float o0 = m[0] == -INFINITY ? 0.f : m[0] - KPO, o1 = m[1] == -INFINITY ? 0.f : m[1] - KPO;
      const uint32_t pm[4] = {pack4(ex2(fmaf(dm[0], sc, -o0)), ex2(fmaf(dm[1], sc, -o0)), 0.f, 0.f),
                              pack4(ex2(fmaf(dm[2], sc, -o1)), ex2(fmaf(dm[3], sc, -o1)), 0.f, 0.f), 0u, 0u};
      fence_async();   // V^T (generic-proxy stores) before the async-proxy MMA reads it
      asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");   // the warpgroup's V^T is whole
      wg_fence();
      wgmma_n72(o, pm, vdesc + vb * (VTB >> 4), 1);
      wg_commit();
      wg_wait0();
      fence_regs(o);
    };
    // MODE 0 flattened (FL): request b's partial at slot blockIdx.x + b of the zeroed exchange area, written as finish_ra
    // writes its own (O / l in FP16 in the writer's order, (m, l) after every slot's rows, each word its bits + 1), and no
    // count: the merge checks every word it reads (data-as-flag), so nothing waits for a count's round trip.
    // The request's gate logits (8 tokens x 2 KB) go to L2 first, for whichever holders merge them.
    uint32_t* const fl_ml = ra_x + (long long)(gridDim.x + p.B) * (VL * NQ) * 32;   // [slot][128 rows][2 words]
    auto finish_fl = [&](int b) {
      if (tid < 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.qkv + ((long long)b * VL + (tid >> 4)) * QKVW + GOFF) + 128 * (tid & 15)));
      uint32_t* xs = ra_x + (long long)(blockIdx.x + b) * (VL * NQ) * 32;
      uint32_t* ms = fl_ml + (long long)(blockIdx.x + b) * (VL * NQ) * 2;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int R = (2 * w4 + rr) * NQ + 8 * h + g;
        const float il = l[rr] > 0.f ? rcp_approx(l[rr]) : 0.f;
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = pack_h2(o[4 * i + 2 * rr] * il, o[4 * i + 2 * rr + 1] * il) + 1u;
        st_relaxed4(xs + R * 32 + 8 * t, w[0], w[1], w[2], w[3]);
        st_relaxed4(xs + R * 32 + 8 * t + 4, w[4], w[5], w[6], w[7]);
        if (t == 0) st_relaxed2(ms + 2 * R, xenc(m[rr]), xenc(l[rr]));
      }
    };
    Cur x = c0;   // the current stage's geometry
    int nn = n;   // this warpgroup's stages (MODE 2: its units, every other one of the CTA's, from the last down)
    if constexpr (MODE == 2) {
      nn = (n + 1 - h) >> 1;
      x.lc = c0.lc + n - 1 - h;
    }
    if constexpr (MODE == 1) {
      // MODE 1: one request on a full layer, flat (G CTAs, no cluster). Warpgroup (h, jh) attends head h over the CTA's stages
      // jh, jh + 2, ... (CTA-local index i; global stage gb + i G, the producer's strided split), as ALT does over contiguous
      // ones; the head's two partials meet in shared memory (jh = 1 -> jh = 0, ALT's handoff), and jh = 0 writes the CTA's 64
      // rows of head h into the CTA's slot of the zeroed exchange (p.acc as words: [slot][128 rows][32 words] of O / l in
      // FP16 in the writer's order, word 8 t + i holding dims 8 i + 2 t, + 1, then [slot][128 rows][2 words] (m, l); every
      // word its bits + 1, so 0 is "not landed"), after one relaxed arrival on head h's count: no fence, no reduction, no
      // cluster stage. CTA R < 128 then merges row R of every holder once its head's count is complete (below).
      constexpr int M1CNT = 3072;   // head h's count: counters[M1CNT + 32 h] (a 128-byte line each)
      const int G = (int)gridDim.x, gb = (int)blockIdx.x, seq = c0.seq;
      const int ncb = chunks_of<VK, VL>(seq, 0), nst = gb < ncb ? (ncb - 1 - gb) / G + 1 : 0, cnt = (nst - jh + 1) >> 1;
      uint32_t* const xo = reinterpret_cast<uint32_t*>(p.acc);
      uint32_t* const xm = xo + (long long)G * (VL * NQ) * 32;
      m[0] = m[1] = -INFINITY;
#pragma unroll
      for (int i = 0; i < 36; ++i) o[i] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int c = 0; c < 4; ++c) pa[0][ks][c] = 0u;
      {   // this warpgroup's two V^T buffers (ALT's setup): ones rows 64..71 of both, rows 0..63 of the second zeroed (the first
          // PV, of "stage jh - 2", reads it with P = 0); load_q's proxy fence and pv_issue's barrier order these stores
        const int wt = tid & 127;
#pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
          const int c = wt + 128 * r2, row = c >> 2;
          *reinterpret_cast<uint4*>(vt + (2 * jh + 1) * VTB + sw128(row, 4 * h + (c & 3))) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (wt < 64) {
          const int b2 = wt >> 5, row = 64 + ((wt >> 2) & 7);
          *reinterpret_cast<uint4*>(vt + (2 * jh + b2) * VTB + sw128(row, 4 * h + (wt & 3))) =
              make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
        }
      }
      // the warpgroup that hands its partial over (finishes first): jh = 0 when the stage count is even (jh = 1 then holds the
      // CTA's last stage), else jh = 1; the other folds
      const int jw = (nst & 1) ? 1 : 0;
      mbar_wait(reinterpret_cast<uint64_t*>(s_cum + 4), 0);   // the query rows, in xstage
      load_q(x);   // both warpgroups of the head (their rows of its tile, then the pair barrier)
      if (jh != jw) asm volatile("barrier.arrive 12, 512;" ::: "memory");   // xstage is read: the handoff may overwrite it
      // The rows' constants that change only with m (the rescale below): the rescale thresholds and (fast path) P's f16
      // offsets; and the transpose's lane addresses through an identity shuffle (ptxas otherwise rematerialized them from
      // the lane index every stage)
      float th0 = m[0] + KTAU, th1 = m[1] + KTAU;
      uint32_t nc0 = 0u, nc1 = 0u;
      if constexpr (!EXACT) {
        nc0 = h2splat(lx_c1(m[0]));
        nc1 = h2splat(lx_c1(m[1]));
      }
      VtAddr vtm = vta;
      vtm.ld[0] = (uint32_t)__shfl_sync(0xffffffffu, (int)vta.ld[0], lane);
      vtm.st[0] = (uint32_t)__shfl_sync(0xffffffffu, (int)vta.st[0], lane);
      vtm.st[1] = (uint32_t)__shfl_sync(0xffffffffu, (int)vta.st[1], lane);
      int i = jh;
      for (int u = 0; u < cnt; ++u) {
        i = jh + 2 * u;
        const int k = gb + i * G;   // the global stage
        qk(i);
        pv_issue(i - 2);
        wg_wait0();   // QK(i), then PV(i - 2), issued right behind it
        pv_done();
        fence_d();
        if (k >= ncb - 2) {   // only the request's last two stages hold keys at or past a token's position
          const int kend0 = seq + 1 - VK * k;
          if (kend0 < VK) ver_mask(d[0], w4, t, kend0, -(1 << 30));
        }
        float mx[2];
        rowmax(mx);
        const float mn0 = fmaxf(m[0], ref_of(mx[0])), mn1 = fmaxf(m[1], ref_of(mx[1]));
        if (__any_sync(0xffffffffu, mn0 > th0 || mn1 > th1)) {
          const float a0 = mn0 == -INFINITY ? 1.f : ex2(m[0] - mn0), a1 = mn1 == -INFINITY ? 1.f : ex2(m[1] - mn1);
#pragma unroll
          for (int i2 = 0; i2 < 9; ++i2) {   // O and its l columns
            o[4 * i2] *= a0; o[4 * i2 + 1] *= a0;
            o[4 * i2 + 2] *= a1; o[4 * i2 + 3] *= a1;
          }
          m[0] = mn0;
          m[1] = mn1;
          th0 = m[0] + KTAU;
          th1 = m[1] + KTAU;
          if constexpr (!EXACT) {
            nc0 = h2splat(lx_c1(m[0]));
            nc1 = h2splat(lx_c1(m[1]));
          }
        }
        // V^T of stage i into the pair's other buffer (PV(i - 2) is retired, PV(i - 4) read this one)
        ver_transpose(smem_u32(ring + (i & (DRS - 1)) * STS + KTS), smem_u32(vt + vtbuf(i, 0) * VTB), vtm);
        if constexpr (EXACT) p_all();
        else ver_p(d[0], pa[0], sc2, nc0, nc1);
        fence_async();
        release(i);   // K(i) and V(i) are consumed
      }
      if (cnt > 0) {
        pv_issue(i);
        wg_wait0();
        pv_done();
      }
      // The head's two partials meet at the warpgroup that finishes last: jw (above) leaves O / l in FP16 and (m, l) in xho
      // (rows (2 w4 + rr) 8 + g of head h), the other folds them into its own, as soon as its last PV is retired, and writes
      // the merged rows, O / L in FP16, to the exchange (named barriers 12 and 8 + h, non-aligned: reached from two sites)
      uint8_t* const hrow = xho + (h * 64 + 16 * w4 + g) * IROW;   // + rr 8 IROW
      if (jh == jw) {
        asm volatile("barrier.sync 12, 512;" ::: "memory");
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const float lr = o[32 + 2 * rr], il = lr > 0.f ? rcp_approx(lr) : 0.f;
          uint32_t w[8];
#pragma unroll
          for (int i2 = 0; i2 < 8; ++i2) w[i2] = pack_h2(o[4 * i2 + 2 * rr] * il, o[4 * i2 + 2 * rr + 1] * il);
          uint8_t* row = hrow + rr * 8 * IROW;
          *reinterpret_cast<uint4*>(row + 32 * t) = make_uint4(w[0], w[1], w[2], w[3]);
          *reinterpret_cast<uint4*>(row + 32 * t + 16) = make_uint4(w[4], w[5], w[6], w[7]);
          if (t == 0) *reinterpret_cast<float2*>(row + 128) = make_float2(lr > 0.f ? m[rr] : -INFINITY, lr);
        }
        asm volatile("barrier.arrive %0, 256;" :: "r"(8 + h) : "memory");
      } else {
        asm volatile("barrier.sync %0, 256;" :: "r"(8 + h) : "memory");
        uint32_t w[2][8], wm[2][2];   // the two rows' exchange words: O / L in FP16 (+ 1), then (m, l) (+ 1)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const uint8_t* row = hrow + rr * 8 * IROW;
          const uint4 wa = *reinterpret_cast<const uint4*>(row + 32 * t), wb = *reinterpret_cast<const uint4*>(row + 32 * t + 16);
          const float2 ml1 = *reinterpret_cast<const float2*>(row + 128);
          const float l0 = o[32 + 2 * rr];
          const float M = l0 > 0.f ? (ml1.y > 0.f ? fmaxf(m[rr], ml1.x) : m[rr]) : ml1.x;
          const float w0 = l0 > 0.f ? ex2(m[rr] - M) : 0.f, w1 = ml1.y > 0.f ? ml1.y * ex2(ml1.x - M) : 0.f;
          const float L = fmaf(l0, w0, w1), iL = L > 0.f ? rcp_approx(L) : 0.f, x0 = w0 * iL, x1 = w1 * iL;
          const uint32_t v1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
          for (int i2 = 0; i2 < 8; ++i2) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v1[i2]));
            w[rr][i2] = pack_h2(fmaf(o[4 * i2 + 2 * rr], x0, f.x * x1), fmaf(o[4 * i2 + 2 * rr + 1], x0, f.y * x1)) + 1u;
          }
          wm[rr][0] = xenc(L > 0.f ? M : -INFINITY);
          wm[rr][1] = xenc(L);
        }
        if (nst > 0) {
          if ((tid & 127) == 0) red_relaxed_add(p.counters + M1CNT + 32 * h, 1);   // the count first: only a hint (the merge
                                                                                 // checks every word)
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const long long rw = (long long)gb * (VL * NQ) + (2 * w4 + rr) * NQ + 8 * h + g;
            st_relaxed4(xo + rw * 32 + 8 * t, w[rr][0], w[rr][1], w[rr][2], w[rr][3]);
            st_relaxed4(xo + rw * 32 + 8 * t + 4, w[rr][4], w[rr][5], w[rr][6], w[rr][7]);
            if (t == 0) st_relaxed2(xm + rw * 2, wm[rr][0], wm[rr][1]);
          }
        }
      }
      // The merge: CTA R < 128 finishes row R (token R / 16, query head R % 16) from the nh = min(ncb, G) holders' slots once
      // the count of its KV head says all have arrived (the CTA's producer warps poll it and release these 512 threads, and
      // make the merger's arrival: the head's 64 mergers arrive once more and the last resets it). Thread (q, c) takes
      // partials q, q + 64, q + 128 (< nh) and words 4 c .. 4 c + 3 (dims dbase + 8 u, + 1), each re-read until it has
      // landed, then zeroes them; the warp folds its four groups maxima-first by shuffles, and warp 0 combines the 16 warps'
      // entries (lane 8 j + c: warps 4 j..4 j + 3, then shuffles) and writes the output in fast math (lanes 0..7).
      if (gb < VL * NQ) {
        constexpr int KM = 3;   // partials a thread: holders <= 192 (fda_attend checks)
        const int R = gb, hr = (R >> 3) & 1, nh = min(ncb, G), c = tid & 7, q = tid >> 3;
        const int dbase = 32 * (c & 1) + 2 * (c >> 1);
        int* const cn = p.counters + M1CNT + 32 * hr;
        asm volatile("barrier.sync 10, 544;" ::: "memory");   // a producer warp has seen the count complete (above)
        uint4 ov[KM];
        uint2 mw[KM];
        unsigned need = 0u;
#pragma unroll
        for (int u = 0; u < KM; ++u) {
          ov[u] = make_uint4(1u, 1u, 1u, 1u);
          mw[u] = make_uint2(xenc(-INFINITY), 1u);   // an absent partial: m = -inf, l = 0
          if (q + 64 * u < nh) need |= 1u << u;
        }
        while (need) {   // the count went up before the rows were stored: a word still 0 has not landed, read it again
#pragma unroll
          for (int u = 0; u < KM; ++u)
            if ((need >> u) & 1u) {
              const long long rw = (long long)(q + 64 * u) * (VL * NQ) + R;
              ov[u] = ld_relaxed4(xo + rw * 32 + 4 * c);
              mw[u] = ld_relaxed2(xm + rw * 2);
            }
#pragma unroll
          for (int u = 0; u < KM; ++u)
            if (ov[u].x && ov[u].y && ov[u].z && ov[u].w && mw[u].x && mw[u].y) need &= ~(1u << u);
        }
        __syncwarp();   // every lane's reads are done (the 8 lanes of a partial, all in this warp, read its (m, l))
#pragma unroll
        for (int u = 0; u < KM; ++u)   // zero again for the next call, right after the read: the stores drain under the fold
          if (q + 64 * u < nh) {       // and the output
            const long long rw = (long long)(q + 64 * u) * (VL * NQ) + R;
            *reinterpret_cast<uint4*>(xo + rw * 32 + 4 * c) = make_uint4(0u, 0u, 0u, 0u);
            if (c == 0) *reinterpret_cast<uint2*>(xm + rw * 2) = make_uint2(0u, 0u);
          }
        // maxima first within the warp (its four groups' partials: lanes 8 j + c, j = 0..3, hold the same dims c), the warp's
        // weighted sums by shuffles, then one barrier and the 16 warps' combine (rescaled to the largest M) by threads 0..7
        float mk[KM], lk[KM], Mw = -INFINITY;
#pragma unroll
        for (int u = 0; u < KM; ++u) {
          mk[u] = xdec(mw[u].x);
          lk[u] = xdec(mw[u].y);
          if (lk[u] > 0.f) Mw = fmaxf(Mw, mk[u]);
        }
        Mw = fmaxf(Mw, __shfl_xor_sync(0xffffffffu, Mw, 8));
        Mw = fmaxf(Mw, __shfl_xor_sync(0xffffffffu, Mw, 16));
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, L = 0.f;
#pragma unroll
        for (int u = 0; u < KM; ++u) {
          const float wk = lk[u] > 0.f ? lk[u] * ex2(mk[u] - Mw) : 0.f;
          L += wk;
          const uint32_t wv[4] = {ov[u].x - 1u, ov[u].y - 1u, ov[u].z - 1u, ov[u].w - 1u};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&wv[e]));
            a[2 * e] = fmaf(f.x, wk, a[2 * e]);
            a[2 * e + 1] = fmaf(f.y, wk, a[2 * e + 1]);
          }
        }
#pragma unroll
        for (int sh = 8; sh < 32; sh <<= 1) {
          L += __shfl_xor_sync(0xffffffffu, L, sh);
#pragma unroll
          for (int e = 0; e < 8; ++e) a[e] += __shfl_xor_sync(0xffffffffu, a[e], sh);
        }
        float* const red = reinterpret_cast<float*>(ring);   // the ring is free after the loop: [16 warps][8 c][12]
        if (lane < 8) {
          float4* const rs = reinterpret_cast<float4*>(red + (warp * 8 + c) * 12);
          rs[0] = make_float4(Mw, L, a[0], a[1]);
          rs[1] = make_float4(a[2], a[3], a[4], a[5]);
          rs[2] = make_float4(a[6], a[7], 0.f, 0.f);
        }
        asm volatile("barrier.sync 10, 512;" ::: "memory");
        if (warp == 0) {   // lane 8 j + c: the entries of warps 4 j..4 j + 3 for dims c, rescaled to the row's M, then summed
          const int j4 = lane >> 3;
          float4 e[4][3];
#pragma unroll
          for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int v = 0; v < 3; ++v) e[k][v] = reinterpret_cast<const float4*>(red + ((4 * j4 + k) * 8 + c) * 12)[v];
          float M = -INFINITY;
#pragma unroll
          for (int k = 0; k < 4; ++k)
            if (e[k][0].y > 0.f) M = fmaxf(M, e[k][0].x);
          M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
          M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
          float tt[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float s = e[k][0].y > 0.f ? ex2(e[k][0].x - M) : 0.f;
            tt[0] = fmaf(e[k][0].y, s, tt[0]);
            tt[1] = fmaf(e[k][0].z, s, tt[1]);
            tt[2] = fmaf(e[k][0].w, s, tt[2]);
            tt[3] = fmaf(e[k][1].x, s, tt[3]);
            tt[4] = fmaf(e[k][1].y, s, tt[4]);
            tt[5] = fmaf(e[k][1].z, s, tt[5]);
            tt[6] = fmaf(e[k][1].w, s, tt[6]);
            tt[7] = fmaf(e[k][2].x, s, tt[7]);
            tt[8] = fmaf(e[k][2].y, s, tt[8]);
          }
#pragma unroll
          for (int sh = 8; sh < 32; sh <<= 1)
#pragma unroll
            for (int v = 0; v < 9; ++v) tt[v] += __shfl_xor_sync(0xffffffffu, tt[v], sh);
          if (lane < 8) {   // lane c: the row's dims dbase + 8 u, + 1
            const float inv = tt[0] > 0.f ? __fdividef(vscale, tt[0]) : 0.f;
            float ss = 0.f;
#pragma unroll
            for (int e2 = 0; e2 < 8; ++e2) a[e2] = tt[1 + e2] * inv;
            bf16r_n<8>(a);   // FA3's BF16 output, which rms_norm_gate reads
#pragma unroll
            for (int e2 = 0; e2 < 8; ++e2) ss = fmaf(a[e2], a[e2], ss);
            ss += __shfl_xor_sync(0xffu, ss, 1);
            ss += __shfl_xor_sync(0xffu, ss, 2);
            ss += __shfl_xor_sync(0xffu, ss, 4);
            const float rn = rsqrtf(ss * (1.f / 64.f) + p.eps);
            const uint32_t* const gs = reinterpret_cast<const uint32_t*>(inbox + 128 * IROW - 128) + (dbase >> 1);   // gate row
            __nv_bfloat16* orow = p.out + (long long)(R >> 4) * (NQ * 64) + (R & 15) * 64 + dbase;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint32_t gw = gs[4 * u];
              const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);
              *reinterpret_cast<__nv_bfloat162*>(orow + 8 * u) =
                  __floats2bfloat162_rn(__fdividef(a[2 * u] * rn, 1.f + __expf(-g0)), __fdividef(a[2 * u + 1] * rn, 1.f + __expf(-g1)));
            }
          }
        }
        (void)cn;   // (the arrival on the count is the winning poller's)
      }
      return;
    }
    if constexpr (ALT) {
      // Alternating stages: warpgroup (h, j) takes the CTA's regular stages j, j + 2, ... whole, and RA's tiny last stage
      // goes to j = 1 (as many regular stages as j = 0, or one fewer); QK(k) and PV of its previous stage (k - 2) are retired
      // by one wait. Then the head's two partials meet in shared memory and threads 0..255 (j = 0) go on as the two-
      // warpgroup kernel's (RA's finish_ra / merge_ra).
      const int nreg = n, cnt = (nreg - jh + 1) >> 1;   // n: the ring stages (tiny_build / mini_end take the tiny one)
      const bool tny = RA && mini && jh == 0 && (!RAH || h == 0);   // the tiny keys' attention: j = 0 (RAH: of half 0), after
                                                                      // its ring stages
      m[0] = m[1] = -INFINITY;
#pragma unroll
      for (int i = 0; i < 36; ++i) o[i] = 0.f;
      // This warpgroup's two V^T buffers, its head's 64 columns: the ones rows 64..71, and the second buffer's rows 0..63 zeroed
      // (the stage loop's first PV, of "stage j - 2", reads it with P = 0). Straight-line, off the prologue (as a CTA-wide
      // loop before __syncthreads, with the other buffers' ones rows, it held the producer's start ~0.2-0.5 us); load_q's
      // proxy fence and pv_issue's barrier order these stores before the warpgroup's first PV.
      {
        const int wt = tid & 127;
#pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {   // 256 zero chunks: rows 0..63 x the head's 4 chunks of buffer 2 j + 1
          const int c = wt + 128 * r2, row = c >> 2;
          *reinterpret_cast<uint4*>(vt + (2 * jh + 1) * VTB + sw128(row, 4 * h + (c & 3))) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (wt < 64) {   // 64 ones chunks: rows 64..71 x the head's 4 chunks of buffers 2 j and 2 j + 1
          const int b2 = wt >> 5, row = 64 + ((wt >> 2) & 7);
          *reinterpret_cast<uint4*>(vt + (2 * jh + b2) * VTB + sw128(row, 4 * h + (wt & 3))) =
              make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
        }
      }
      if (RA && mini && jh == 1 && (!RAH || h == 0)) tiny_build();   // before load_q's barrier, which publishes the tile to j = 0
      if (n > 0) load_q(x);   // both warpgroups of the head (their rows of its tile, then the pair barrier)
      // One loop body for every stage (the first one's own copy was ~2 KB of code fetched cold, at ~0.125 us a KB): the
      // first iteration's PV is of "stage j - 2", the zeroed buffer times P = 0, and the lazy rescale from m = -inf takes the
      // first stage's maxima exactly (O x 0, m = the maxima).
#pragma unroll
      for (int hh = 0; hh < HW; ++hh)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
          for (int c = 0; c < 4; ++c) pa[hh][ks][c] = 0u;
      x.lc += jh - 2;   // stepped by 2 a stage (re-adding c0.lc each stage kept it alive across the loop: one LDL a stage)
      if (cnt > 0) {
        int k = jh;
        for (int i = 0; i < cnt; ++i) {
          k = jh + 2 * i;
          x.lc += 2;
          qk(k);
          pv_issue(k - 2);
          wg_wait0();   // QK(k), then PV(k - 2), issued right behind it
          pv_done();
          fence_d();
          if (i == 0 || x.lc >= x.ncb - 2) mask(x);   // a CTA's first stage (a window's start), a request's last two
          float mx[2];
          rowmax(mx);
          const float mn0 = fmaxf(m[0], ref_of(mx[0])), mn1 = fmaxf(m[1], ref_of(mx[1]));
          if (__any_sync(0xffffffffu, mn0 > m[0] + KTAU || mn1 > m[1] + KTAU)) {
            const float a0 = mn0 == -INFINITY ? 1.f : ex2(m[0] - mn0), a1 = mn1 == -INFINITY ? 1.f : ex2(m[1] - mn1);
#pragma unroll
            for (int i2 = 0; i2 < 9; ++i2) {   // O and its l columns
              o[4 * i2] *= a0; o[4 * i2 + 1] *= a0;
              o[4 * i2 + 2] *= a1; o[4 * i2 + 3] *= a1;
            }
            m[0] = mn0;
            m[1] = mn1;
          }
          transpose_nf(k);   // into the pair's other buffer: PV(k - 2) is retired, PV(k - 4) read this one
          p_all();
          fence_async();
          release(k);   // K(k) and V(k) are consumed
        }
        pv_issue(k);
        wg_wait0();
        pv_done();
      }
      if (tny) mini_end();
      if constexpr (RAH) {
        // fda_v89d9: the pair's merge in the owners' shared memory. This warpgroup's 64 rows (token 2 w4 + rr, query head g of
        // hc): those of tokens 4 o .. 4 o + 3 go to owner o = w4 / 2, as partial 4 rank + wg at local row (2 (w4 & 1) + rr) 8 + g:
        // O / l in FP16 in the thread's order (dims 8 i + 2 t, + 1 at word 8 t + i), then (m, l) at byte 128 (MODE 2's format);
        // by st.async counted on the owner's inbox mbarrier, or stored locally with one release arrival a warp.
        const int own = w4 >> 1;
        const uint32_t bar_r = mapa(smem_u32(inbar_h), own);
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // both CTAs' inboxes are armed
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const float lr = o[32 + 2 * rr], il = lr > 0.f ? rcp_approx(lr) : 0.f, mo = lr > 0.f ? m[rr] : -INFINITY;
          uint32_t w[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) w[i] = pack_h2(o[4 * i + 2 * rr] * il, o[4 * i + 2 * rr + 1] * il);
          uint8_t* const row = xho + ((4 * rank + wg) * 32 + (2 * (w4 & 1) + rr) * 8 + g) * IROW;
          if (own == rank) {
            *reinterpret_cast<uint4*>(row + 32 * t) = make_uint4(w[0], w[1], w[2], w[3]);
            *reinterpret_cast<uint4*>(row + 32 * t + 16) = make_uint4(w[4], w[5], w[6], w[7]);
            if (t == 0) *reinterpret_cast<float2*>(row + 128) = make_float2(mo, lr);
          } else {
            const uint32_t dst = mapa(smem_u32(row), own);
            st_async4(dst + 32 * t, __uint_as_float(w[0]), __uint_as_float(w[1]), __uint_as_float(w[2]), __uint_as_float(w[3]), bar_r);
            st_async4(dst + 32 * t + 16, __uint_as_float(w[4]), __uint_as_float(w[5]), __uint_as_float(w[6]), __uint_as_float(w[7]), bar_r);
            if (t == 0) st_async2(dst + 128, mo, lr, bar_r);
          }
        }
        if (own == rank) inbox_arrive(inbar_h);   // the thread's local rows (release; the owner's wait acquires them)
        // The owner: the 8 partials of its 32 rows (the wait acquires the local arrivals and the remote bytes). Half-warps take
        // rows (lanes 0..15 row warp, 16..31 row warp + 16) and a lane 4 dims, its 8 bytes of a row (words 2 cc, 2 cc + 1: dims
        // d0 = 16 (cc & 3) + 2 (cc >> 2), + 1 and d0 + 8, + 1), so 16 lanes, not 32, compute each partial's weight and the
        // RMSNorm's sum takes four shuffles, not five. With two rows of 2 dims a lane (MODE 2's owner merge) a warp ran 348
        // instructions (28 MUFU) from the inbox wait to its last output store, ~1.1 us with four warps a scheduler; this map
        // 247 (18 MUFU), ~0.8 us (scratch/v93f/rsf2.py f93rah / f6rah). The output in fast math.
        const int r = warp + 16 * (lane >> 4), cc = lane & 15, d0 = 16 * (cc & 3) + 2 * (cc >> 2);
        float sg[4];   // the gates' sigmoids of dims d0, + 1, d0 + 8, + 1 and v_scale while the rows are on their way
        {
          const int src = d0 >> 1;   // the lane of gwr[lane >> 4] holding dims d0, + 1 (d0 + 8, + 1: lane src + 4)
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const uint32_t g01 = __shfl_sync(0xffffffffu, gwr[0], src + 4 * k), g16 = __shfl_sync(0xffffffffu, gwr[1], src + 4 * k);
            const float2 s2 = sigmoid2(lane < 16 ? g01 : g16);
            sg[2 * k] = s2.x;
            sg[2 * k + 1] = s2.y;
          }
        }
        float vs = vscale;
        asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]), "+f"(vs));
        inbox_wait(inbar_h);
        {
          const uint8_t* const row0 = xho + r * IROW;   // partial i's row r at + i 32 IROW
          float mw[8], lw[8], M = -INFINITY;
#pragma unroll
          for (int i = 0; i < 8; ++i) {   // the maxima first, then every partial's loads and weight together
            const float2 ml = *reinterpret_cast<const float2*>(row0 + i * 32 * IROW + 128);
            mw[i] = ml.x;
            lw[i] = ml.y;
            if (lw[i] > 0.f) M = fmaxf(M, mw[i]);
          }
          float a[4] = {0.f, 0.f, 0.f, 0.f}, Ls = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const uint2 v = *reinterpret_cast<const uint2*>(row0 + i * 32 * IROW + 8 * cc);
            const float w = lw[i] > 0.f ? lw[i] * ex2(mw[i] - M) : 0.f;
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            Ls += w;
            a[0] = fmaf(f0.x, w, a[0]);
            a[1] = fmaf(f0.y, w, a[1]);
            a[2] = fmaf(f1.x, w, a[2]);
            a[3] = fmaf(f1.y, w, a[3]);
          }
          // RMSNorm(a / L * v_scale) * sigmoid(gate) over the row's 16 lanes, of O in BF16 (FA3's output, which
          // rms_norm_gate reads)
          const float inv = Ls > 0.f ? __fdividef(vs, Ls) : 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) a[e] *= inv;
          bf16r_n<4>(a);
          float ss = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) ss = fmaf(a[e], a[e], ss);
#pragma unroll
          for (int sh = 1; sh < 16; sh <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
          const float rn = rsqrtf(fmaf(ss, 1.f / 64.f, p.eps));
          __nv_bfloat16* const op = p.out + ((long long)c0.b * VL + 4 * rank + (r >> 3)) * (NQ * 64) + (8 * hc + (r & 7)) * 64 + d0;
#pragma unroll
          for (int k = 0; k < 2; ++k)
            *reinterpret_cast<__nv_bfloat162*>(op + 8 * k) = __floats2bfloat162_rn(a[2 * k] * rn * sg[2 * k], a[2 * k + 1] * rn * sg[2 * k + 1]);
        }
        return;
      }
      // The head's two partials meet (as MODE 2's two warpgroups): j = 1 leaves O / l in FP16 (128 B a row, word 8 t + i:
      // dims 8 i + 2 t, + 1) and (m, l) in xho, rows (2 w4 + rr) 8 + g of head h; j = 0 folds them into its O (relative to
      // the merged reference) and l (named barrier 8 + h).
      uint8_t* const hrow = xho + (h * 64 + 16 * w4 + g) * IROW;   // + rr 8 IROW
      if (jh == 1) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const float lr = o[32 + 2 * rr], il = lr > 0.f ? rcp_approx(lr) : 0.f;
          uint32_t w[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) w[i] = pack_h2(o[4 * i + 2 * rr] * il, o[4 * i + 2 * rr + 1] * il);
          uint8_t* row = hrow + rr * 8 * IROW;
          *reinterpret_cast<uint4*>(row + 32 * t) = make_uint4(w[0], w[1], w[2], w[3]);
          *reinterpret_cast<uint4*>(row + 32 * t + 16) = make_uint4(w[4], w[5], w[6], w[7]);
          if (t == 0) *reinterpret_cast<float2*>(row + 128) = make_float2(lr > 0.f ? m[rr] : -INFINITY, lr);
        }
        asm volatile("bar.arrive %0, 256;" :: "r"(8 + h) : "memory");
        return;   // the merges and outputs are threads 0..255's
      }
      asm volatile("bar.sync %0, 256;" :: "r"(8 + h) : "memory");
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const uint8_t* row = hrow + rr * 8 * IROW;
        const uint4 wa = *reinterpret_cast<const uint4*>(row + 32 * t), wb = *reinterpret_cast<const uint4*>(row + 32 * t + 16);
        const float2 ml1 = *reinterpret_cast<const float2*>(row + 128);
        const float l0 = o[32 + 2 * rr];
        const float M = l0 > 0.f ? (ml1.y > 0.f ? fmaxf(m[rr], ml1.x) : m[rr]) : ml1.x;
        const float w0 = l0 > 0.f ? ex2(m[rr] - M) : 0.f, w1 = ml1.y > 0.f ? ml1.y * ex2(ml1.x - M) : 0.f;
        const uint32_t v1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v1[i]));
          o[4 * i + 2 * rr] = fmaf(o[4 * i + 2 * rr], w0, f.x * w1);
          o[4 * i + 2 * rr + 1] = fmaf(o[4 * i + 2 * rr + 1], w0, f.y * w1);
        }
        const float L = fmaf(l0, w0, w1);
        o[32 + 2 * rr] = o[33 + 2 * rr] = L;
        m[rr] = L > 0.f ? M : -INFINITY;
      }
      l[0] = o[32];
      l[1] = o[34];
      if constexpr (RA) {
        if (n > 0) finish_ra(x.b);
      }
    } else {
    for (int s = 0; s < nn;) {   // one request at a time: stages s .. s + seg - 1
      const int seg = MODE == 2 ? nn : min(nn - s, x.ncb - x.lc) - (mini ? 1 : 0);   // RA: the tiny last stage after the loop
      load_q(x);
      qk(s);
      transpose(s);
      wg_wait0();
      fence_d();
      if constexpr (MODE == 2) fence_regs(dx);
      release(s);
      mask(x);
      if constexpr (MODE == 2) {
        if (xt && x.lc == c0.ncb - 1) {
          const int pos = x.pos0(VS), kend0 = x.seq + 1 - pos, kbeg0 = p.window ? x.seq - p.window + 1 - pos : -(1 << 30);
          ver_mask_x(dx, w4, t, kend0, kbeg0);
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) dx[c] = -INFINITY;
        }
      }
      {
        float mx[2];
        rowmax(mx);
        if constexpr (MODE == 2) {
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            float xm = fmaxf(dx[2 * rr], dx[2 * rr + 1]);
            xm = fmaxf(xm, __shfl_xor_sync(0xffffffffu, xm, 1));
            mx[rr] = fmaxf(mx[rr], fmaxf(xm, __shfl_xor_sync(0xffffffffu, xm, 2)));
          }
        }
        m[0] = ref_of(mx[0]);
        m[1] = ref_of(mx[1]);
      }
#pragma unroll
      for (int i = 0; i < 36; ++i) o[i] = 0.f;
      p_all();
      if constexpr (MODE == 2) {   // P of the extension keys, against the same reference (the f16 path's offset D included)
        float e[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float mr = m[c >> 1], off = (mr == -INFINITY ? 0.f : mr - PO) + (EXACT ? 0.f : LX_D);
          e[c] = ex2(fmaf(dx[c], sc, -off));
        }
        pax[0] = pack4(e[0], e[1], 0.f, 0.f);
        pax[1] = pack4(e[2], e[3], 0.f, 0.f);
      }
      for (int k = s + 1; k < s + seg; ++k) {   // QK(k) and PV(k - 1) in flight together
        x.lc += LST;   // within the request (MODE 2: two units down)
        qk(k);
        pv_issue(k - 1);
        if constexpr (OLDW) {   // QK(k) and PV(k - 1) retired together: the request-aligned plan (its 4-8 stages gain
                                // nothing) and the four-warpgroup kernel (other warps already fill the MMA wait;
                                // the split wait there cost verify 16 / 32 full +1.4 / +1.0%)
          wg_wait0();
          pv_done();
        } else {
          wg_wait1();   // QK(k) only: PV(k - 1) keeps running under the masks, row maxima and V^T(k)
        }
        fence_d();
        if constexpr (HW == 2) transpose_ld(k);   // V(k)'s loads now (shared memory is quiet), latency under the row maxima
        // The row maxima first, then P(k) once. Lazy rescaling (FA4): the reference m moves (O and l rescaled)
        // only when a row's maximum passes it by more than TAU. A score past m by up to TAU gives P below
        // 2^(8 + TAU) < 448. Only a request's last two stages can hold keys to mask (and its first, a window's start,
        // which MODE 2's descending order can reach inside the loop).
        if (x.lc >= x.ncb - 2 || (MODE == 2 && x.lc == 0)) mask(x);
        float mx[2];
        rowmax(mx);
        const float mn0 = fmaxf(m[0], ref_of(mx[0])), mn1 = fmaxf(m[1], ref_of(mx[1]));
        const bool resc = __any_sync(0xffffffffu, mn0 > m[0] + KTAU || mn1 > m[1] + KTAU);
        if constexpr (!OLDW) {
          // V^T(k) into buffer k & 1: its last reader PV(k - 2) was retired in the previous iteration, and every warp of the
          // warpgroup has since passed pv_issue(k - 1)'s barrier; PV(k - 1) reads the other buffer
          if constexpr (HW == 2) transpose_st(k);
          else transpose_nf(k);
          wg_wait0();   // PV(k - 1): O and P(k - 1)'s registers are free
          pv_done();
        }
        if constexpr (MODE == 2) {   // the extension was the first unit's only (PV(k - 1) of the first used it)
          fence_regs(dx);
          pax[0] = pax[1] = 0u;
        }
        if (resc) {
          const float a0 = mn0 == -INFINITY ? 1.f : ex2(m[0] - mn0), a1 = mn1 == -INFINITY ? 1.f : ex2(m[1] - mn1);
#pragma unroll
          for (int i = 0; i < 9; ++i) {   // O and its l columns
            o[4 * i] *= a0; o[4 * i + 1] *= a0;
            o[4 * i + 2] *= a1; o[4 * i + 3] *= a1;
          }
          m[0] = mn0;
          m[1] = mn1;
        }
        if constexpr (OLDW) transpose_nf(k);   // the original place (64-key stages or halves)
        p_all();
        fence_async();
        release(k);   // K(k) and V(k) are consumed
      }
      pv_issue(s + seg - 1);
      wg_wait0();
      pv_done();
      if (RA && mini) {
        x.lc += LST;
        mini_stage(s + seg);
        ++s;
      }
      if constexpr (NC == 4) {
        // The head's two warpgroups (halves) meet: jh = 1 leaves O (l at 32, 34) and m in shared memory (field-major,
        // thread i's word of field f at f 128 + i: conflict-free), jh = 0 folds them in. Named barriers 8 + h (written)
        // and 10 + h (read: jh = 1 waits for it before writing the next request's).
        float* xb = xbuf + h * (38 * 128) + (tid & 127);
        if (jh == 1) {
          if (s > 0) asm volatile("bar.sync %0, 256;" :: "r"(10 + h) : "memory");
#pragma unroll
          for (int i = 0; i < 36; ++i) xb[i * 128] = o[i];
          xb[36 * 128] = m[0];
          xb[37 * 128] = m[1];
          asm volatile("bar.arrive %0, 256;" :: "r"(8 + h) : "memory");
        } else {
          asm volatile("bar.sync %0, 256;" :: "r"(8 + h) : "memory");
          float a0[2], a1[2];
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const float m1 = xb[(36 + rr) * 128], M = fmaxf(m[rr], m1);
            a0[rr] = m[rr] == -INFINITY ? 0.f : ex2(m[rr] - M);
            a1[rr] = m1 == -INFINITY ? 0.f : ex2(m1 - M);
            m[rr] = M;
          }
#pragma unroll
          for (int i = 0; i < 36; ++i) o[i] = o[i] * a0[(i >> 1) & 1] + xb[i * 128] * a1[(i >> 1) & 1];
          if (s + seg < nn) asm volatile("bar.arrive %0, 256;" :: "r"(10 + h) : "memory");
        }
      }
      l[0] = o[32];
      l[1] = o[34];
      s += seg;
      if (NC != 4 || jh == 0) {   // the head's finishing warpgroup (NC = 2: both)
        if constexpr (RA) finish_ra(x.b);
        else if constexpr (MODE == 0) finish_fl(x.b);
      }
      if (s < nn) advance(x);   // the next request's first stage
    }
    }   // ALT / the others' stage loops
    if (NC == 4 && jh == 1 && !SPLIT) return;   // the merges and outputs are the jh = 0 pair's (threads 0..255; SPLIT: all 512)
    // (MODE 1 returned after its own merge, above)
    if constexpr (MODE == 0) {
      if constexpr (RA) {
        if (n > 0) merge_ra(c0.b);
      } else {
        for (int b = c0.b; n > 0 && b <= x.b; ++b)   // this CTA's share of each request it held
          fl_merge(p.qkv, p.out, p.counters, reinterpret_cast<uint32_t*>(p.acc), p.B, p.eps, vscale, s_cum, s_slot, s_flag, reinterpret_cast<float*>(ring), b);
      }
    } else if constexpr (MODE == 2) {
      // The rows of head hc (r = token * 8 + head - 8 hc): warpgroup 1 hands its partial to warpgroup 0 through shared
      // memory (O / l in FP16 in the thread's order, dims 8 i + 2 t, + 1 at word 8 t + i, then (m, l)); warpgroup 0 merges it
      // into its own and pushes the merged rows straight into their owners' inboxes (rank r % CS, slot r / CS of this
      // sender's block), by st.async counted on the owner's mbarrier: half the bytes, CS partials per owned row instead of
      // 2 CS, and no local staging or bulk copies (16 of them took ~0.5 us to issue, whatever their size).
      const bool live = nn > 0;
      uint8_t* const xs1 = xstage;   // warpgroup 1's rows, [64] of IROW bytes
      if (h == 1) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          uint8_t* row = xs1 + ((2 * w4 + rr) * 8 + g) * IROW;
          const float il = live && l[rr] > 0.f ? rcp_approx(l[rr]) : 0.f;
          uint32_t w[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) w[i] = live ? pack_h2(o[4 * i + 2 * rr] * il, o[4 * i + 2 * rr + 1] * il) : 0u;
          *reinterpret_cast<uint4*>(row + 32 * t) = make_uint4(w[0], w[1], w[2], w[3]);
          *reinterpret_cast<uint4*>(row + 32 * t + 16) = make_uint4(w[4], w[5], w[6], w[7]);
          if (t == 0) *reinterpret_cast<float2*>(row + 128) = make_float2(live ? m[rr] : -INFINITY, live ? l[rr] : 0.f);
        }
      }
      asm volatile("bar.sync 3, 256;" ::: "memory");   // warpgroup 1's rows are written
      if (h == 0) {   // the same rows as this thread's, the same words: O (unnormalized here) w0 + (O / l)_1 l_1 w1
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every owner's inbox is armed
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int R = (2 * w4 + rr) * 8 + g;
          const uint8_t* src = xs1 + R * IROW;
          const uint4 wa = *reinterpret_cast<const uint4*>(src + 32 * t), wb = *reinterpret_cast<const uint4*>(src + 32 * t + 16);
          const float2 ml1 = *reinterpret_cast<const float2*>(src + 128);
          const float m0 = live ? m[rr] : -INFINITY, l0 = live ? l[rr] : 0.f;
          const float M = l0 > 0.f ? (ml1.y > 0.f ? fmaxf(m0, ml1.x) : m0) : ml1.x;
          const float w0 = l0 > 0.f ? ex2(m0 - M) : 0.f, w1 = ml1.y > 0.f ? ml1.y * ex2(ml1.x - M) : 0.f;
          const float L = fmaf(l0, w0, w1), iL = L > 0.f ? rcp_approx(L) : 0.f;
          const float x0 = w0 * iL, x1 = w1 * iL;
          const uint32_t v1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
          uint32_t w[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v1[i]));
            const float a = live ? o[4 * i + 2 * rr] : 0.f, b = live ? o[4 * i + 2 * rr + 1] : 0.f;
            w[i] = pack_h2(fmaf(a, x0, f.x * x1), fmaf(b, x0, f.y * x1));
          }
          if (R % CS == rank) {   // a row this CTA owns: straight into its own inbox slot (no async store to its own CTA)
            uint8_t* lrow = inbox + (rank * OWN + R / CS) * IROW;
            *reinterpret_cast<uint4*>(lrow + 32 * t) = make_uint4(w[0], w[1], w[2], w[3]);
            *reinterpret_cast<uint4*>(lrow + 32 * t + 16) = make_uint4(w[4], w[5], w[6], w[7]);
            if (t == 0) *reinterpret_cast<float2*>(lrow + 128) = make_float2(L > 0.f ? M : -INFINITY, L);
          } else {
            const uint32_t dst = mapa(smem_u32(inbox + (rank * OWN + R / CS) * IROW), R % CS), bar = mapa(smem_u32(inbar), R % CS);
            st_async4(dst + 32 * t, __uint_as_float(w[0]), __uint_as_float(w[1]), __uint_as_float(w[2]), __uint_as_float(w[3]), bar);
            st_async4(dst + 32 * t + 16, __uint_as_float(w[4]), __uint_as_float(w[5]), __uint_as_float(w[6]), __uint_as_float(w[7]), bar);
            if (t == 0) st_async2(dst + 128, L > 0.f ? M : -INFINITY, L, bar);
          }
        }
        __syncwarp();   // the warp's local stores, then one release arrival on the own inbox (the owners acquire it)
        if (lane == 0) inbox_arrive(inbar);
      }
      // The owners (kpr = 1): two warps a row, warp w merging partials [0, CS / 2) of row w & 3 if w < 4, [CS / 2, CS) if
      // not, handing them to its partner through the inbox's free rows (named barrier 7 + row); the first writes the row.
      static_assert(MODE != 2 || OWN <= 4, "MODE 2 merges four owned rows with eight warps");
      // the owner row's gate sigmoids and v_scale while the rows are on their way (pinned here, not sunk to the output)
      float2 sig = sigmoid2(graw[0]);
      float vs = vscale;
      asm volatile("" : "+f"(sig.x), "+f"(sig.y), "+f"(vs));
      inbox_wait(inbar);   // this CTA's rows from every rank of the cluster (no cluster barrier)
      constexpr int NA = CS / 2;
      const int o = warp & 3;
      float M, Ls, a0, a1;
      if (warp < 4) merge_rows_h<NA>(inbox + o * IROW, OWN * IROW, lane, M, Ls, a0, a1);
      else merge_rows_h<CS - NA>(inbox + (NA * OWN + o) * IROW, OWN * IROW, lane, M, Ls, a0, a1);
      float4* xc = reinterpret_cast<float4*>(inbox + CS * OWN * IROW) + o * 32 + lane;   // [4 rows][32 lanes] (M, Ls, a0, a1)
      if (warp >= 4 && o < OWN) *xc = make_float4(M, Ls, a0, a1);
      if (o < OWN) asm volatile("bar.sync %0, 64;" :: "r"(7 + o) : "memory");
      if (warp < 4 && o < OWN) {
        const float4 v = *xc;
        const float Mf = Ls > 0.f ? (v.y > 0.f ? fmaxf(M, v.x) : M) : v.x;
        const float x0 = Ls > 0.f ? ex2(M - Mf) : 0.f, x1 = v.y > 0.f ? ex2(v.x - Mf) : 0.f;
        const int R = grow(rank + o * CS);
        dec_out_row(p, fmaf(a0, x0, v.z * x1), fmaf(a1, x0, v.w * x1), fmaf(Ls, x0, v.y * x1), sig,
                    p.out + ((long long)c0.b * VL + R / NQ) * (NQ * 64) + (R % NQ) * 64 + 2 * lane, vs);
      }
    }
  }
}

template <bool PS1, int MODE, int CS, int HS>
void launch_ver(const Params& p, int grid, cudaStream_t stream) {
  constexpr int DRS = DR / HS;
  constexpr int smem = DRS * 2 * VK * HS * ROWB + 2 * HS * VTB + (MODE == 2 ? VTB + 1024 : 0) + 2 * (MODE == 2 ? 2 : 1) * DRS * 8 +
                       (MODE == 2   ? 2 * 128 * IROW + 16 + VL * 32 * 8 + (2 * MAXB + 4) * 4
                        : MODE == 1 ? 2 * 128 * IROW + 8 + (2 * MAXB + 4) * 4
                                    : (3 * MAXB + 4 + 1024) * 4) +
                       (ver_nc<MODE, HS>() == 4 && HS == 2 ? 2 * 38 * 128 * 4 + 2 * 64 * ROWB + PTD * 128 * 4 : 0) +   // SPLIT: the halves'
                                                                                                  // meeting buffer, Q, the entries
                       (ver_nc<MODE, HS>() == 4 && HS == 1 ? 2 * VTB + 2 * 64 * ROWB + (MODE == 0 ? (CS == 2 ? 8 * 32 * IROW + 8 : 2 * 64 * IROW) : 0) +
                                                              128 * 32 + 32 + (MODE == 1 ? PTD * 64 * 4 + 16 : 0) : 0);   // ALT: V^T, Q, RA's
                                                              // handoff (RAH: its inbox), the pieces; MODE 1: the entries
  auto kern = fda_ver<PS1, MODE, CS, HS>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (CS > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid, 1, 1);
  cfg.blockDim = dim3(128 * (ver_nc<MODE, HS>() + 1), 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeClusterDimension;
  attr1[0].val.clusterDim.x = CS;
  attr1[0].val.clusterDim.y = 1;
  attr1[0].val.clusterDim.z = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = CS > 1 ? 1 : 0;   // a cluster attribute exactly when there is a cluster (MODE 1: CS 1; RAH: 2)
  cudaLaunchKernelEx(&cfg, kern, p);
}

// Verify plans in use: MODE 0 with 64-key (sliding: request-aligned, RAH in clusters of 2) or 128-key (full: flattened)
// stages; one request: MODE 2 (a cluster of 16 per KV head) on sliding windows, MODE 1 (64-key stages strided over every
// SM, a global exchange) on full layers.
template <bool PS1>
void launch_ver_mode(const Params& p, int grid, int mode, int cs, int hs, cudaStream_t stream) {
  if (mode == 0) {
    if (hs == 2) launch_ver<PS1, 0, 1, 2>(p, grid, stream);
    else if (cs == 2) launch_ver<PS1, 0, 2, 1>(p, grid, stream);   // RAH
    else launch_ver<PS1, 0, 1, 1>(p, grid, stream);
  } else if (mode == 2) {
    launch_ver<PS1, 2, 16, 1>(p, grid, stream);
  } else {   // MODE 1: one request on a full layer, flat (no cluster)
    launch_ver<PS1, 1, 1, 1>(p, grid, stream);
  }
}

}  // namespace fda

void fda_attend(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache,
                torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq,
                torch::Tensor partial, torch::Tensor out, torch::Tensor counters, torch::Tensor acc, int64_t L,
                int64_t page_size, int64_t window, double sc_log2, double eps, bool rope, int64_t grid, int64_t mode,
                int64_t cs, int64_t kpr) {
  using namespace fda;
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.partial = partial.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.counters = counters.data_ptr<int>();
  p.acc = acc.data_ptr<float>();
  p.B = (int)seq_lens.size(0);
  p.max_pages = (int)page_table.size(1);
  int shift = 0;
  while ((1LL << shift) < page_size) ++shift;
  p.page_shift = shift;
  p.window = (int)window;
  p.kpr = (int)kpr;
  p.sc_log2 = (float)sc_log2;
  p.eps = (float)eps;
  p.rope = rope ? 1 : 0;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (L == 1) {
    if (page_size == 1) launch_dec_mode<true>(p, (int)grid, (int)mode, (int)cs, stream);
    else launch_dec_mode<false>(p, (int)grid, (int)mode, (int)cs, stream);
  } else {
    const int hs = window || mode ? 1 : 2;   // 128-key stages on batched full layers
    TORCH_CHECK(mode == 0 || (mode == 1 && cs == 1 && !window && p.B == 1 && grid >= VL * NQ && grid <= 192 &&
                                  (long long)grid * VL * NQ * 34 <= acc.numel()) || (mode == 2 && cs == 16 && kpr == 1),
                "verify cluster plan without a kernel");
    TORCH_CHECK(mode != 0 || (hs == 1) == (kpr > 0), "verify MODE 0: 64-key stages are request-aligned, 128-key flattened");
    TORCH_CHECK(mode != 0 || cs == 1 || (cs == 2 && kpr == 4 && window && grid == 4 * p.B), "verify MODE 0 clusters: RAH (kpr 4) only");
    if (page_size == 1) launch_ver_mode<true>(p, (int)grid, (int)mode, (int)cs, hs, stream);
    else launch_ver_mode<false>(p, (int)grid, (int)mode, (int)cs, hs, stream);
  }
}
"""

CPP_DECL = """
void fda_attend(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache,
                torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq,
                torch::Tensor partial, torch::Tensor out, torch::Tensor counters, torch::Tensor acc, int64_t L,
                int64_t page_size, int64_t window, double sc_log2, double eps, bool rope, int64_t grid, int64_t mode,
                int64_t cs, int64_t kpr);
"""

_MOD = None
_INV_FREQ = {}
_COUNTERS = {}  # per device: arrival counts, left at zero by every call
_ACC = {}  # per device: [MAXB][128][68] FP32 accumulators, left at zero by every call


def _module():
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load_inline

        _MOD = load_inline(
            "fda_v162",
            CPP_DECL,
            cuda_sources=CUDA_SRC,
            functions=["fda_attend"],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-std=c++20",
                "-Xptxas=-regUsageLevel=6",
            ],
        )
    return _MOD


def _inv_freq(theta, device):
    """[32] RoPE inverse frequencies exactly as reference._rope computes them (a constant of the config)."""
    key = (theta, str(device))
    if key not in _INV_FREQ:
        _INV_FREQ[key] = (
            1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
            if theta
            else torch.zeros(32, dtype=torch.float32, device=device)
        )
    return _INV_FREQ[key]


# Verify runs one CTA per SM (384 threads, ~180 KB of shared memory): co-resident clusters of each size.
MAX_CLUSTERS_1 = {16: 7, 8: 15, 4: 30, 2: 66}


def _plan(cfg):
    """(grid, mode, cluster size, per request: clusters (MODE 1; MODE 2: per KV head) or CTAs (MODE 0; 0 = the flattened
    split)) from the shapes alone; every grid fits one wave."""
    batch, window = cfg["batch"], cfg["window"]
    if cfg["q_len"] != 1:
        if batch > 1:
            if window:  # short requests: whole CTAs per request, so none switches requests mid-way
                kpr = max(
                    1, SMS // batch
                )  # RAH (cs 2) at kpr 4: one KV head a CTA, a cluster of 2 a head (fda_v89d9)
                return batch * kpr, 0, 2 if kpr == 4 else 1, kpr
            return SMS, 0, 1, 0
        if window:  # MODE 2: one cluster of 16 per KV head, its 33 units over 16 CTAs x 2 warpgroups, no cross-cluster merge
            return 2 * 16, 2, 16, 1
        return (
            SMS,
            1,
            1,
            SMS,
        )  # MODE 1: the request's stages strided over every SM, no cluster
    if window:
        # B 31..33: MODE 2 (no clusters, a global exchange), four CTAs a request (124-132 CTAs, one an SM) against clusters
        # of 3 (93-99 CTAs): -1.5 / -2.1 / -1.5% at B 31 / 32 / 33 (micro/b89_abB.py). Elsewhere it loses: with as many
        # CTAs as the clusters (B 24-30, 48, 64) its global exchange costs +3..+7% more than the clusters' DSMEM push, with
        # fewer (B 17, 34) +13..+14%; B 16 with eight CTAs a request against clusters of 6 is even (+0.4%, one module).
        # (Its -3.3 / -1.7% at B 20 / 40 were against clusters of 6 / 3 doubled up on SMs; MAX_CLUSTERS_ALONE's clusters
        # of 4 / 2 there gain -9.4 / -5.2%.)
        if 31 <= batch <= 33:
            return batch * 4, 2, 4, 1
        if (
            2 * batch <= MAX_CLUSTERS_ALONE[16] and window <= 64 * 32
        ):  # by KV head (fda_dec1h): two clusters of 16 a request,
            return (
                batch * 2 * 16,
                3,
                16,
                1,
            )  # half the gather and chunk math a SM; 4 warps a CTA hold a 2,048-key window
        # one cluster a request, the largest whose B clusters each get SMs of their own (B = 32: clusters of 3,
        # 11.2 us, vs 12.2 with two of 4 doubled up and 12.3 with two clusters of 2 a request; micro/dec_ab.py)
        cs = next((c for c in (16, 8, 6, 4, 3, 2) if batch <= MAX_CLUSTERS_ALONE[c]), 2)
        return batch * cs, 1, cs, 1
    if (
        batch == 1
    ):  # every cluster of 16 that fits (two CTAs on most SMs), merged through the accumulator
        return MAX_CLUSTERS[16] * 16, 1, 16, MAX_CLUSTERS[16]
    return SMS * 2, 0, 1, 0


def _attend(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    qkv = data["qkv"]
    grid, mode, cs, kpr = _plan(cfg)
    slots = batch * kpr if mode != 0 else (grid + batch) * (4 if length == 1 else 1)
    partial = torch.empty(
        (slots * length * 16 * 68,), dtype=torch.float32, device=qkv.device
    )
    out = torch.empty((batch, length, 16 * 64), dtype=torch.bfloat16, device=qkv.device)
    key = str(qkv.device)
    if key not in _COUNTERS:
        _COUNTERS[key] = torch.zeros(4096, dtype=torch.int32, device=qkv.device)
        _ACC[key] = torch.zeros(
            max(128 * 128 * 68, (SMS + MAX_BATCH) * 128 * 34),
            dtype=torch.float32,
            device=qkv.device,
        )
    _module().fda_attend(
        qkv,
        data["seq_lens"],
        data["page_table"],
        data["k_cache"],
        data["v_cache"],
        data["k_scale"],
        data["v_scale"],
        _inv_freq(cfg["rope_theta"], qkv.device),
        partial,
        out,
        _COUNTERS[key],
        _ACC[key],
        length,
        cfg["page_size"],
        cfg["window"],
        cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
        RMS_EPS,
        bool(cfg["rope_theta"]),
        grid,
        mode,
        cs,
        kpr,
    )
    return out


# ---------------------------------------------------------------------------------------------
# DP heads: one Triton kernel for QK-norm, RoPE, FP8 q and the FP8 cache store,
# then FA3 as the baseline calls it, then rms_norm_gate (attempt 002).
FP8_E4M3_MAX = 448.0
ROPE_POSITIONS = 1 << 21
_ROPE = {}


@triton.jit(do_not_specialize=["n_rows"])
def _pre_attention_kernel(
    QKV,
    Q_OUT,
    POS,
    COS_SIN,
    K_CACHE,
    V_CACHE,
    CACHE_LOC,
    K_SCALE,
    V_SCALE,
    eps,
    stride_qkv,
    n_rows,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, D)
    mask = row_mask[:, None] & (cols < D)[None, :]
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = (rows // HEADS).to(tl.int64)
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
    src = token * stride_qkv + head * D
    x = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    xn = x * rstd[:, None]
    if HAS_ROPE:
        xn = xn.to(QKV.dtype.element_ty).to(tl.float32)
        xp = tl.load(QKV + src[:, None] + (cols ^ 1)[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=mask, other=1.0)
        sin = tl.load(
            COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=mask, other=0.0
        )
        xn = tl.where(
            (cols % 2 == 0)[None, :], xn * cos - xp * sin, xp * sin + xn * cos
        )
    y = tl.where(is_v[:, None], x, xn.to(QKV.dtype.element_ty).to(tl.float32))
    if HAS_SCALE:
        y = tl.where(
            is_k[:, None],
            y / tl.load(K_SCALE),
            tl.where(is_v[:, None], y / tl.load(V_SCALE), y),
        )
    y8 = tl.minimum(tl.maximum(y, -FP8_MAX), FP8_MAX).to(K_CACHE.dtype.element_ty)
    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_dst = (
        loc * (NUM_KV_HEADS * D)
        + tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS) * D
    )
    tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], y8, mask=mask & is_k[:, None])
    tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], y8, mask=mask & is_v[:, None])
    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], y8, mask=mask & is_q[:, None])


def _cos_sin(theta, d, device):
    key = (theta, d, str(device))
    if key not in _ROPE:
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d)
        )
        freqs = torch.einsum(
            "i,j -> ij",
            torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device),
            inv_freq,
        )
        _ROPE[key] = torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()
    return _ROPE[key]


def _fa3(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    q8 = torch.empty((tokens, hq * d), dtype=FP8, device=qkv.device)
    has_rope = cfg["rope_theta"] != 0
    n_rows = tokens * (hq + 2 * hkv)
    _pre_attention_kernel[(triton.cdiv(n_rows, 8),)](
        qkv,
        q8,
        data["positions"],
        _cos_sin(cfg["rope_theta"], d, qkv.device) if has_rope else qkv,
        data["k_cache"].view(-1, hkv * d),
        data["v_cache"].view(-1, hkv * d),
        data["cache_loc"],
        data["k_scale"],
        data["v_scale"],
        RMS_EPS,
        qkv.stride(0),
        n_rows,
        NUM_Q_HEADS=hq,
        NUM_KV_HEADS=hkv,
        D=d,
        BLOCK_M=8,
        HAS_ROPE=has_rope,
        HAS_SCALE=cfg["kv_scale"] != 1.0,
        FP8_MAX=FP8_E4M3_MAX,
        num_warps=4,
    )
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(
            k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
            v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv),
        )
    out = flash_attn_with_kvcache(
        q=q8.view(tokens, hq, d),
        k_cache=data["k_cache"],
        v_cache=data["v_cache"],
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
    o = rms_norm_gate(
        out.reshape(tokens, hq * d).to(torch.bfloat16),
        qkv[:, (hq + 2 * hkv) * d :],
        None,
        head_dim=d,
        eps=RMS_EPS,
        has_norm=True,
    )
    return o.view(batch, length, hq * d)


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if (
        cfg["q_len"] in (1, 8)
        and cfg["num_q_heads"] == 16
        and cfg["num_kv_heads"] == 2
        and cfg["head_dim"] == 64
        and cfg["batch"] <= MAX_BATCH
        and cfg["page_size"] & (cfg["page_size"] - 1) == 0
    ):
        return _attend(data)
    return _fa3(data)
