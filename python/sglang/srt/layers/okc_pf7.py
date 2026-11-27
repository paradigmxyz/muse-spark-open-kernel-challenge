"""pf7: the prefill board's W4A16 wgmma expert kernels for later-turn prefills (512 <= T < 8192) on Hopper.

Where it plugs in (okc_moe.py): path_for_tokens returns "pf7" for 512 <= T < 8192 when the process plan's "pf7" is
True, and _experts then calls experts() here instead of the hybrid (_pf_experts). One rule on the token count T only;
below 512 and from 8192 up nothing changes. Same bank (the okc repack, okc_moe._D8_SLOTS bit layout), no second copy.

Gate (gate() + vote(), once per process, in the first NVFP4 MoE layer's hook, on every TP rank):
  at T = 512, 513, 2047, 2048, 4096, 8191, pf7 and the current hybrid run on the same inputs (that layer's real local
  experts, router-like routing with the busiest GPU's skew) and are both compared with okc_moe._block_reference, the
  FP32 model from the native tensors. pf7 passes a T if its output is finite and
    max|pf7 - ref| <= 1.05 max|hybrid - ref| + ulp_bf16(max|ref|) and max|pf7 - ref| <= 1e-2 max|ref|, and
    rel L2(pf7) <= 1.05 rel L2(hybrid) + 1e-4 and rel L2(pf7) <= 1e-2;
  plus a CUDA-graph replay at T 753 equal to eager, and two eager runs bit-identical. The ranks then vote with a CPU
  all_reduce(MIN) on the TP group's gloo group; any FAIL, exception or env kill switch on any rank keeps the hybrid on
  every rank. Nothing here raises out of the hook.
  The verdict goes to the log as a WARNING at startup and again at the first eager forward of any length (the judge's
  log ends at a short warm-up request).

Kill switch: SGLANG_OKC_PF7=0 (read when the gate runs) keeps the hybrid.

Numerics (pf7): BF16 activations and weights in, FP32 accumulation on the tensor cores, the FP32 global scale on the
FP32 sum, SwiGLU in FP32 (expf, IEEE divide), one BF16 rounding per GEMM output, the post-norm as the hybrid's
(gain + w, FP32 sum over the token's slots in order). This is okc_moe's "exact" rounding, not "stock": the gate is an
accuracy gate (no worse than the hybrid against FP32), not a bitwise one.

Memory: no persistent tensor. Per call X' and I' [8 T + 1024, 4096] BF16 (84 MB at T 512, 1.09 GB at T 8191) plus
a few KB of plan tables, against the hybrid's a1 + W13 dequant + h + cold buffers (about 4.8 GB at T 8191), so the
transient peak at these T goes down. Two NVRTC modules (sm_90a).

Vendored: muse_prefill_layer/submission.py @ H-pf-21 (scored/submission_h_pf21.py): _pf7_wgmma_src, _PF7_SRC,
_Pf7Kernel, pf7_plan_kernel, pf7_gather_kernel, pf7_post_norm_kernel, _pf7_buffers, _pf7_plan, _pf7_experts.
serving: changes are marked "serving:" (the 8-op decode, two launches only, the post-norm gain and eps).
"""

from __future__ import annotations

import logging
import os
import time

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

PF7_MIN_TOKENS = 512    # pf7 from this many tokens up ...
PF7_MAX_TOKENS = 8192   # ... and below this many (from ~8K up the hybrid's grouped GEMM keeps the tensor cores busier)
PF7_STAGES = 6
PF7_TILES = (32, 64, 96, 128)
PF7_THREADS = 256
PF7_HIDDEN = 4096       # KDIM / OUTW in the kernel source (Muse's expert hidden size and intermediate size)
PF7_NE = 32             # local experts per rank: the kernel's plan table holds 32 entries
GATE_TOKENS = (512, 513, 2047, 2048, 4096, 8191)
GATE_CAPTURE_TOKENS = 753
GATE_SLACK = 1.05
GATE_L2_FLOOR = 1e-4
GATE_CAP = 1e-2
ENV_SWITCH = "SGLANG_OKC_PF7"

_KERNELS = {}       # "g1", "g2": the compiled modules (once per process)
_VERDICT = {"text": None, "noted": False}


def _moe():
    from sglang.srt.layers import okc_moe

    return okc_moe


def enabled_by_env():
    return os.environ.get(ENV_SWITCH, "1").strip() != "0"


def in_range(tokens):
    """The one dispatch rule (shape range on T only)."""
    return PF7_MIN_TOKENS <= tokens < PF7_MAX_TOKENS


def _cu_api():
    return _moe()._cu_api()


# ---------------------------------------------------------------------------------------------
# pf7: every local expert of a prefill step in two persistent W4A16 kernels on Hopper's warpgroup MMA
# (wgmma), weights dequantized in registers (the A operand), activations in shared memory (the B operand).
# The swap-AB / register-A layout, the device-built tile plan and the biggest-first order follow a technique
# studied in the public vjeux/okc-2026 repository (credited; this code is our own, nothing of theirs copied).
#
# serving: the bank is okc_moe's (_bank_codes / _cu_repack_sf on the _D8_SLOTS bit layout); only the register decode
# (e2m1x2) differs from the board's source, and the post-norm reads the bank's gain and eps.
# Bank: okc_w4a16_gemm's lossless repack (_cu_repack: the same and only bank). Each lane's 16-byte word
# of the repack is already its m16n8k16 A fragment for four k-steps of a 64-column group; a wgmma m64nNk16 A
# operand in registers is that fragment on each of the warpgroup's 4 warps (warp i: rows 16i .. 16i + 15).
# The repack permutes K inside each 64-column group (lane t's fragments cover physical columns 16t .. 16t + 15);
# the activations get the same permutation, so the products pair the right columns:
#   logical position L = 16 ks + kappa (ks the k-step, kappa 0..15) holds physical column
#   P(L) = 16 ((kappa % 8) / 2) + 4 ks + 2 (kappa / 8) + kappa % 2.
# pf7_gather_kernel writes X' (the pre-expert-normed rows, sorted by expert, permuted, zero pad rows) and
# GEMM 1's epilogue writes its output I' permuted the same way for GEMM 2.
#
# Plan (pf7_plan_kernel, on the device): an expert with c pairs gets ceil(c / 32) * 32 rows (pad <= 31), in tiles of
# 128 rows plus one remainder of 32, 64 or 96; experts in order of pairs, largest first. An item is (expert,
# M-block, tile); an expert's items run M-block by M-block with its tiles adjacent, so the CTAs reading one weight
# slab run together and share it in L2. One CTA per SM claims items with an atomic counter (zeroed per call).
#
# CTA: 2 warpgroups x 2 slabs x 64 weight rows. GEMM 1: per warpgroup 64 gate rows and the matching 64 up rows,
# so silu(gate) * up is formed in registers (128 features per CTA, 32 M-blocks); GEMM 2: 256 output rows (16
# M-blocks). Token tiles N = 32 / 64 / 96 / 128 (wgmma m64nNk16, N / 2 FP32 accumulators per slab).
# Pipeline: a cp.async ring of PF7_STAGES 64-column stages (weights 8 KB codes + 1 KB scales, activations
# N x 128 B in the 128-byte-swizzled K-major layout wgmma reads), continuous across items.
#
# Numerics (exact statements):
#   * weight element = bf16(code x 2^-126) x bf16(E4M3 scale x 2^119) in one bf16x2 FMA = code x scale x 2^-7,
#     exact in BF16 (as okc_w4a16_gemm); activations BF16 as given (X' is a copy).
#   * each output is an FP32 sum over K = 4096 accumulated by the tensor cores in 256 steps of 16 (64-column
#     groups in increasing order, inside a group k-steps 0..3 of the permuted order; each step's 16 products
#     are summed inside the MMA, as for any wgmma / mma.sync GEMM); then x global scale x 2^7 in FP32.
#   * GEMM 1: silu(g) * u in FP32 with silu(g) = g / (1 + expf(-g)) (expf, IEEE divide; no tanh or fast-math
#     approximation); gate and up stay FP32 into the SiLU, where SGLang rounds them to BF16 first; then one BF16
#     rounding (I'), as SGLang's silu_and_mul output is BF16.
#   * GEMM 2: one BF16 rounding of (sum x gs2 x 2^7) (y, as Marlin's BF16 output).
#   * pf7_post_norm_kernel: per token, the sum over its local slots k (k = 0..7 in order) of
#     g_k x rmsnorm(y_k x (gain + w)) in FP32, as pf_post_norm_kernel; one BF16 rounding.
# Not fused across the identity communication points.
# ---------------------------------------------------------------------------------------------


def _pf7_wgmma_src():
    """wgmma.mma_async m64nNk16 (A from registers, B by descriptor, BF16 in, FP32 accumulate) for each tile N."""
    parts = []
    for n in PF7_TILES:
        na = n // 2
        d = ", ".join("%" + str(i) for i in range(na))
        a = ", ".join("%" + str(na + i) for i in range(4))
        cons = ", ".join('"+f"(d[' + str(i) + '])' for i in range(na))
        parts.append(
            "template <> struct Wg<" + str(n) + "> {\n"
            "  static __device__ __forceinline__ void mma(float (&d)[64], const u32 (&a)[4], u64 desc) {\n"
            '    asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %' + str(na + 5) + ', 0;\\n"\n'
            '        "wgmma.mma_async.sync.aligned.m64n' + str(n) + 'k16.f32.bf16.bf16 {' + d + '}, {' + a + '}, %'
            + str(na + 4) + ', p, 1, 1, 0;\\n}\\n"\n'
            "        : " + cons + "\n"
            '        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
            "  }\n};\n")
    return "".join(parts)



_PF7_SRC = r'''
// Defines from the host: GATED (1: GEMM 1 + SwiGLU, 0: GEMM 2), NSTAGE, KNAME.
// serving: two launches only (the board's one-launch FUSED build is not vendored).
#define FUSED 0
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define KDIM 4096
#define KG (KDIM / 64)
#define NW (GATED ? 8192 : 4096)
#define NBW (NW / 16)
#define MB (GATED ? 32 : 16)
#define MB1 32  // GEMM 1 items per tile
#define OUTW 4096
#define B_BYTES (128 * 128)
#define A_BYTES (16 * 512)
#define S_BYTES (16 * 64)
#define STAGE_BYTES (B_BYTES + A_BYTES + S_BYTES)
#define EPI_STRIDE (GATED ? 272 : 528)
#define EPI_BYTES (128 * EPI_STRIDE)

template <int N> struct Wg;
WGMMA_WRAPPERS

static __device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 r;
  asm volatile("{\n .reg .u64 t;\n cvta.to.shared.u64 t, %1;\n cvt.u32.u64 %0, t;\n}\n" : "=r"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ void cp16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
static __device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
static __device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
static __device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> static __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
static __device__ __forceinline__ void fence_acc(float& r) { asm volatile("" : "+f"(r) :: "memory"); }

// wgmma's shared-memory descriptor for the activation tile: each token's 64 K values are one 128-byte line, and
// eight consecutive tokens form a 1 KB block whose 16-byte chunks are XOR-permuted by the token's index within
// the block (the 128-byte swizzle). Fields: start address, leading byte offset 16 (not used by this layout),
// stride byte offset 1024 (from one 8-token block to the next), layout type 1 (128-byte swizzle) in bits 62-63.
// The start field counts 16-byte units, so k-step ks (32 bytes further along K) is desc + 2 ks.
static __device__ __forceinline__ u64 make_desc(u32 saddr) {
  return (u64)((saddr >> 4) & 0x3FFFu) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62);
}

// bf16x2 product, exact here (E2M1 x E4M3 fits BF16), subnormal inputs kept (no .ftz for bf16).
static __device__ __forceinline__ u32 bf2mul(u32 x, u32 s) {
  u32 d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(s), "r"(0x80008000u));
  return d;
}
// serving: the okc bank's 8-op layout (okc_moe._D8_SLOTS, as okc_w4a16_d8 decodes it; D3's V8 on the prefill board).
// Register r of a k-step (0: row g, k 2t / 2t+1; 1: row g + 8, the same k; 2: row g, k 2t+8 / 2t+9; 3: row g + 8,
// k 2t+8 / 2t+9) -> bf16x2 equal to value * 2^-126. Registers 0-2 are one shifted mask each; register 3's 8 bits sit
// at 10, 11, 13, 14, 26, 27, 29, 30 and one carry-free 64-bit multiply by 2^2 + 2^8 + 2^13 gathers them.
static __device__ __forceinline__ u32 d8_gather(u32 t) {
  u32 lo, hi;
  asm("{\n\t.reg .b64 p;\n\tmul.wide.u32 p, %2, 8452;\n\tmov.b64 {%0, %1}, p;\n\t}" : "=r"(lo), "=r"(hi) : "r"(t));
  return (lo | hi) & 0x81C081C0u;
}
static __device__ __forceinline__ u32 e2m1x2(u32 q, int r) {
  return r == 0 ? (q & 0x81C081C0u)
       : r == 1 ? ((q << 6) & 0x81C081C0u)
       : r == 2 ? ((q << 3) & 0x81C081C0u)
                : d8_gather(q & 0x6C006C00u);
}
// Two E4M3 scales (low byte: row g, high byte: row g + 8) -> bf16x2 splats of scale * 2^119 (as okc_w4a16_gemm).
static __device__ __forceinline__ void cvt_scales(u16 s2, u32& sg, u32& sg8) {
  u32 h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(s2));
  const u32 b = ((h >> 3) & 0x1FFF1FFFu) + 0x73807380u;
  sg = __byte_perm(b, 0u, 0x1010);
  sg8 = __byte_perm(b, 0u, 0x3232);
}
static __device__ __forceinline__ u16 f2bf(float x) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
static __device__ __forceinline__ u32 word4(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

struct Item { int e, row0, n, mb, nt; };

// Plan table (by sorted position p, 8 ints): expert, tile prefix, tiles, padded row base, padded rows.
static __device__ __forceinline__ Item decode(int item, const int* stab) {
  int p = 0;
#pragma unroll
  for (int i = 1; i < 32; ++i) p = (stab[i * 8 + 1] * MB <= item) ? i : p;
  const int nt = stab[p * 8 + 2];
  const int q = item - stab[p * 8 + 1] * MB;
  Item it;
  it.mb = q / nt;
  const int j = q - it.mb * nt;
  it.e = stab[p * 8];
  it.row0 = stab[p * 8 + 3] + 128 * j;
  it.n = min(128, stab[p * 8 + 4] - 128 * j);
  it.nt = nt;
  return it;
}

// The 16-row weight block of SMEM block idx = (warpgroup w, slab s, warp wp) = (idx >> 3, (idx >> 2) & 1, idx & 3):
// GEMM 1: slab 0 gate rows, slab 1 the up rows of the same 64 features 128 mb + 64 w ..; GEMM 2: rows 256 mb + 128 w
// + 64 s + 16 wp ...
static __device__ __forceinline__ int nb_of(int mb, int idx) {
  const int w = idx >> 3, s = (idx >> 2) & 1, wp = idx & 3;
  return GATED ? (s * (NBW / 2) + mb * 8 + 4 * w + wp) : (mb * 16 + 8 * w + 4 * s + wp);
}

// One thread's copies of a stage, as sources at stage 0 (bytes; stage kg adds kg x the stride): code chunks of
// blocks warp and 8 + warp (512 B per block per stage, lane l's 16 B), one scale chunk (threads < 64: block tid / 4,
// quarter tid % 4 of its 64 B), activation rows tid / 8 + 32 i (i < 4, row < n), 16-byte chunk tid % 8.
struct Loads { const char* a0; const char* a1; const char* sc; const char* b; int n; };

static __device__ __forceinline__ void loads_for(Loads& L, const Item& it, const char* X, const char* Wq,
                                                 const char* Sq, int tid) {
  const int warp = tid >> 5, lane = tid & 31;
  const u64 eb = (u64)it.e * NBW;
  L.a0 = Wq + (eb + nb_of(it.mb, warp)) * (KG * 512) + lane * 16;
  L.a1 = Wq + (eb + nb_of(it.mb, 8 + warp)) * (KG * 512) + lane * 16;
  L.sc = Sq + (eb + nb_of(it.mb, (tid >> 2) & 15)) * (KG * 64) + (tid & 3) * 16;
  L.b = X + (u64)(it.row0 + (tid >> 3)) * (KDIM * 2) + (tid & 7) * 16;
  L.n = it.n;
}

static __device__ __forceinline__ void issue_stage(const Loads& L, int kg, u32 slot, int tid) {
  const int warp = tid >> 5, lane = tid & 31;
  cp16(slot + B_BYTES + warp * 512 + lane * 16, L.a0 + kg * 512);
  cp16(slot + B_BYTES + (8 + warp) * 512 + lane * 16, L.a1 + kg * 512);
  if (tid < 64) cp16(slot + B_BYTES + A_BYTES + (tid >> 2) * 64 + (tid & 3) * 16, L.sc + kg * 64);
  const int rb = tid >> 3, ch = tid & 7;
  const u32 bo = slot + rb * 128 + ((ch ^ (rb & 7)) << 4);  // row rb, chunk ch, 128-byte swizzle
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (rb + 32 * i < L.n) cp16(bo + 4096 * i, L.b + (u64)i * (32 * KDIM * 2) + kg * 128);
}

#if FUSED && !GATED
// GEMM 2 of the one-launch kernel: wait until every GEMM 1 item of expert e has stored its I' columns (done[e]
// counts them, incremented with a release after each item's epilogue barrier; this load is the acquire).
static __device__ __forceinline__ void wait_done(const int* done, int e, int need) {
  int v;
  unsigned spins = 0;
  do {
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + e) : "memory");
    if (++spins == (1u << 26)) __trap();  // seconds: a broken count traps instead of hanging
  } while (v < need);
}
#endif

struct Cursor { Item ld; Loads L; int kg, seq, live; };

// One stage: 4 k-steps; per k-step the two slabs' A fragments are dequantized into one of two register sets and
// two wgmmas (one per slab, the same B) are issued as one group; waiting for all but the newest group frees the
// other set. After k-step 1 (stage gstage - 1 then retired by this warpgroup), the CTA barrier makes stage
// gstage + 1 visible and the slot of stage gstage - 1 is refilled with stage gstage + NSTAGE - 1.
template <int N>
static __device__ __forceinline__ void stage(float (&acc0)[64], float (&acc1)[64], int gstage, Cursor& cur,
                                             const volatile int* qs, const int* stab, int total, unsigned char* smem,
                                             u32 sbase, const char* X, const char* Wq, const char* Sq, int tid,
                                             int w, int wp, int lane, const int* done) {
  const int slot = gstage % NSTAGE;
  const unsigned char* sp = smem + slot * STAGE_BYTES;
  const int i0 = (w * 2) * 4 + wp, i1 = (w * 2 + 1) * 4 + wp;
  const uint4 wv0 = *reinterpret_cast<const uint4*>(sp + B_BYTES + i0 * 512 + lane * 16);
  const uint4 wv1 = *reinterpret_cast<const uint4*>(sp + B_BYTES + i1 * 512 + lane * 16);
  const u16 sv0 = *reinterpret_cast<const u16*>(sp + B_BYTES + A_BYTES + i0 * 64 + lane * 2);
  const u16 sv1 = *reinterpret_cast<const u16*>(sp + B_BYTES + A_BYTES + i1 * 64 + lane * 2);
  u32 sg0, sg80, sg1, sg81;
  cvt_scales(sv0, sg0, sg80);
  cvt_scales(sv1, sg1, sg81);
  const u64 d0 = make_desc(sbase + slot * STAGE_BYTES);
  u32 a[2][2][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int b = ks & 1;
    const u32 q0 = word4(wv0, ks), q1 = word4(wv1, ks);
    a[b][0][0] = bf2mul(e2m1x2(q0, 0), sg0);
    a[b][0][1] = bf2mul(e2m1x2(q0, 1), sg80);
    a[b][0][2] = bf2mul(e2m1x2(q0, 2), sg0);
    a[b][0][3] = bf2mul(e2m1x2(q0, 3), sg80);
    a[b][1][0] = bf2mul(e2m1x2(q1, 0), sg1);
    a[b][1][1] = bf2mul(e2m1x2(q1, 1), sg81);
    a[b][1][2] = bf2mul(e2m1x2(q1, 2), sg1);
    a[b][1][3] = bf2mul(e2m1x2(q1, 3), sg81);
    wg_fence();
    Wg<N>::mma(acc0, a[b][0], d0 + 2 * ks);
    Wg<N>::mma(acc1, a[b][1], d0 + 2 * ks);
    wg_commit();
    wg_wait<1>();
    if (ks == 1) {
      cp_wait<NSTAGE - 3>();
      fence_proxy_async();
      __syncthreads();
      if (cur.kg == KG) {
        cur.kg = 0;
        ++cur.seq;
        const int nx = qs[cur.seq & 1];
        cur.live = nx < total;
        if (cur.live) {
          cur.ld = decode(nx, stab);
#if FUSED && !GATED
          wait_done(done, cur.ld.e, cur.ld.nt * MB1);  // before any copy of its I' rows
#endif
          loads_for(cur.L, cur.ld, X, Wq, Sq, tid);
        }
      }
      if (cur.live) issue_stage(cur.L, cur.kg, sbase + ((gstage + NSTAGE - 1) % NSTAGE) * STAGE_BYTES, tid);
      cp_commit();
      ++cur.kg;
    }
  }
}

// GEMM 1: features 64 w + 16 wp + g (+ 8) of the CTA's 128, stored at their permuted position (P^-1) for GEMM 2;
// GEMM 2: rows 128 w + 64 s + 16 wp + g (+ 8) of the CTA's 256. Staged in SMEM, then 16-byte row stores.
template <int N>
static __device__ __forceinline__ void epilogue(float (&acc0)[64], float (&acc1)[64], unsigned char* epi,
                                                const Item& it, float f, int w, int wp, int g, int t,
                                                u16* __restrict__ OUT, int tid) {
#pragma unroll
  for (int j = 0; j < N / 8; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = 8 * j + 2 * t + (i & 1);
      const int gp = g + 8 * (i >> 1);
#if GATED
      const float x = acc0[4 * j + i] * f;
      const float u = acc1[4 * j + i] * f;
      const float v = x / (1.0f + expf(-x)) * u;
      const int pos = 64 * w + 16 * (gp >> 2) + 2 * wp + (gp & 1) + 8 * ((gp >> 1) & 1);
      *reinterpret_cast<u16*>(epi + col * EPI_STRIDE + 2 * pos) = f2bf(v);
#else
      const int o = 128 * w + 16 * wp + gp;
      *reinterpret_cast<u16*>(epi + col * EPI_STRIDE + 2 * o) = f2bf(acc0[4 * j + i] * f);
      *reinterpret_cast<u16*>(epi + col * EPI_STRIDE + 2 * (o + 64)) = f2bf(acc1[4 * j + i] * f);
#endif
    }
  }
  __syncthreads();
  const int cpr = GATED ? 16 : 32;  // 16-byte chunks per row
  for (int c = tid; c < it.n * cpr; c += 256) {
    const int r = c / cpr, ch = c - r * cpr;
    const uint4 v = *reinterpret_cast<const uint4*>(epi + r * EPI_STRIDE + ch * 16);
    *reinterpret_cast<uint4*>(OUT + (u64)(it.row0 + r) * OUTW + it.mb * (GATED ? 128 : 256) + ch * 8) = v;
  }
  __syncthreads();
}

template <int N>
static __device__ __forceinline__ void run_item(float (&acc0)[64], float (&acc1)[64], int& gstage, Cursor& cur,
                                                const volatile int* qs, const int* stab, int total,
                                                unsigned char* smem, u32 sbase, const char* X, const char* Wq,
                                                const char* Sq, int tid, int w, int wp, int lane, const int* done) {
#pragma unroll
  for (int i = 0; i < 64; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }
#pragma unroll 1
  for (int kg = 0; kg < KG; ++kg) {
    stage<N>(acc0, acc1, gstage, cur, qs, stab, total, smem, sbase, X, Wq, Sq, tid, w, wp, lane, done);
    ++gstage;
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    fence_acc(acc0[i]);
    fence_acc(acc1[i]);
  }
}

// X: GEMM 1 X' [rows, 4096], GEMM 2 I' [rows, 4096] (BF16); OUT: GEMM 1 I', GEMM 2 y [rows, 4096] (BF16).
// tab: the plan by sorted position; meta: [tiles, padded rows, GEMM 1 counter, GEMM 2 counter, done[32] (FUSED)].
#if FUSED
static __device__ __forceinline__ void pf7_body(const u16* __restrict__ Xh, const uint4* __restrict__ Wqv,
                                                const u16* __restrict__ Sqh, const float* __restrict__ GS,
                                                u16* __restrict__ OUT, const int* __restrict__ tab,
                                                int* __restrict__ meta, int* __restrict__ done) {
#else
extern "C" __global__ void __launch_bounds__(256, 1)
KNAME(const u16* __restrict__ Xh, const uint4* __restrict__ Wqv, const u16* __restrict__ Sqh,
      const float* __restrict__ GS, u16* __restrict__ OUT, const int* __restrict__ tab, int* __restrict__ meta) {
  int* const done = nullptr;
#endif
  extern __shared__ unsigned char smem_raw[];
  const char* X = reinterpret_cast<const char*>(Xh);
  const char* Wq = reinterpret_cast<const char*>(Wqv);
  const char* Sq = reinterpret_cast<const char*>(Sqh);
  const u32 sraw = smem_u32(smem_raw);
  const u32 pad = (1024u - (sraw & 1023u)) & 1023u;
  unsigned char* smem = smem_raw + pad;
  const u32 sbase = sraw + pad;
  unsigned char* epi = smem + NSTAGE * STAGE_BYTES;
  int* stab = reinterpret_cast<int*>(epi + EPI_BYTES);
  volatile int* qs = stab + 256;
  const int tid = threadIdx.x, lane = tid & 31, wp = (tid >> 5) & 3, w = tid >> 7, g = lane >> 2, t = lane & 3;
  int* counter = meta + (GATED ? 2 : 3);
  stab[tid] = tab[tid];
  if (tid == 0) qs[0] = atomicAdd(counter, 1);
  __syncthreads();
  const int total = meta[0] * MB;
  int nx = qs[0];
  if (nx >= total) return;
  Item it = decode(nx, stab);
#if FUSED && !GATED
  wait_done(done, it.e, it.nt * MB1);
#endif
  Cursor cur;
  cur.ld = it;
  loads_for(cur.L, it, X, Wq, Sq, tid);
  for (int st = 0; st < NSTAGE - 1; ++st) {
    issue_stage(cur.L, st, sbase + st * STAGE_BYTES, tid);
    cp_commit();
  }
  cur.kg = NSTAGE - 1;
  cur.seq = 0;
  cur.live = 1;
  cp_wait<NSTAGE - 2>();
  fence_proxy_async();
  __syncthreads();
  int seq = 0, gstage = 0;
  float acc0[64], acc1[64];
  while (true) {
    if (tid == 0) qs[(seq + 1) & 1] = atomicAdd(counter, 1);  // read after the next barrier
    const float f = GS[it.e] * 128.0f;  // global scale, and 2^7 for the dequant bias
    if (it.n == 32) {
      run_item<32>(acc0, acc1, gstage, cur, qs, stab, total, smem, sbase, X, Wq, Sq, tid, w, wp, lane, done);
      epilogue<32>(acc0, acc1, epi, it, f, w, wp, g, t, OUT, tid);
    } else if (it.n == 64) {
      run_item<64>(acc0, acc1, gstage, cur, qs, stab, total, smem, sbase, X, Wq, Sq, tid, w, wp, lane, done);
      epilogue<64>(acc0, acc1, epi, it, f, w, wp, g, t, OUT, tid);
    } else if (it.n == 96) {
      run_item<96>(acc0, acc1, gstage, cur, qs, stab, total, smem, sbase, X, Wq, Sq, tid, w, wp, lane, done);
      epilogue<96>(acc0, acc1, epi, it, f, w, wp, g, t, OUT, tid);
    } else {
      run_item<128>(acc0, acc1, gstage, cur, qs, stab, total, smem, sbase, X, Wq, Sq, tid, w, wp, lane, done);
      epilogue<128>(acc0, acc1, epi, it, f, w, wp, g, t, OUT, tid);
    }
#if FUSED && GATED
    if (tid == 0) {  // release: the item's I' stores (before the epilogue's last barrier), then the count
      __threadfence();
      atomicAdd(done + it.e, 1);
    }
#endif
    ++seq;
    nx = qs[seq & 1];
    if (nx >= total) break;
    it = decode(nx, stab);
  }
  cp_wait<0>();
}
'''

def _pf7_smem_bytes(gated):
    stage = 128 * 128 + 16 * 512 + 16 * 64
    epi = 128 * (272 if gated else 528)
    return PF7_STAGES * stage + epi + 256 * 4 + 16 + 1024  # + the 1024-byte alignment slack


class _Pf7Kernel:
    """One pf7 GEMM: NVRTC (sm_90a, for wgmma) -> cubin -> cuModuleLoadData -> cuLaunchKernel."""

    def __init__(self, gated):
        import numpy as np
        driver, nvrtc = _cu_api()
        self.driver, self.np = driver, np
        driver.cuInit(0)
        # serving: two launches only (no one-launch build)
        self.name = f"pf7_w4a16_wgmma_g{1 if gated else 2}"
        defines = {"GATED": int(gated), "NSTAGE": PF7_STAGES}
        src = ("".join(f"#define {k} {v}\n" for k, v in defines.items()) + f"#define KNAME {self.name}\n"
               + _PF7_SRC.replace("WGMMA_WRAPPERS", _pf7_wgmma_src()))
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), f"{self.name}.cu".encode(), 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram {err}")
        t0 = time.time()
        opts = [b"--gpu-architecture=sm_90a", b"-std=c++17", b"--ptxas-options=-v"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err == nvrtc.nvrtcResult.NVRTC_ERROR_INVALID_OPTION:  # an NVRTC without ptxas options: compile without
            opts = opts[:2]
            (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        _, n = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * n
        nvrtc.nvrtcGetProgramLog(prog, log)
        self.log = log.decode(errors="replace").strip("\x00 \n")
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtc {self.name} {err}:\n{self.log[-6000:]}")
        self.compile_s = time.time() - t0
        _, n = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * n
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        nvrtc.nvrtcDestroyProgram(prog)
        self._image = np.frombuffer(cubin, dtype=np.uint8).copy()
        err, self.mod = driver.cuModuleLoadData(self._image.ctypes.data)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData {err}")
        err, self.fn = driver.cuModuleGetFunction(self.mod, self.name.encode())
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction {err}")
        attr = driver.CUfunction_attribute
        self.smem = _pf7_smem_bytes(gated)
        (err,) = driver.cuFuncSetAttribute(self.fn, attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuFuncSetAttribute(max dynamic smem {self.smem}) {err}")
        self.regs = driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn)[1]
        self.lmem = driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn)[1]

    def __call__(self, num_sms, ptrs):
        np, driver = self.np, self.driver
        vals = np.array([int(p) for p in ptrs], dtype=np.uint64)
        base = int(vals.ctypes.data)
        addrs = np.array([base + 8 * i for i in range(len(vals))], dtype=np.uint64)
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        (err,) = driver.cuLaunchKernel(self.fn, num_sms, 1, 1, PF7_THREADS, 1, 1, self.smem, stream,
                                       int(addrs.ctypes.data), 0)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernel {self.name} {err}")


@triton.jit
def pf7_plan_kernel(offs_ptr, tab_ptr, texp_ptr, meta_ptr, NE: tl.constexpr):
    # offs[e] = end of local expert e's slots in perm (start = offs[e - 1], 0 for e = 0). Per expert: c pairs,
    # padded = ceil(c / 32) * 32 rows, tiles = ceil(padded / 128), pbase = exclusive sum of padded (expert order).
    # rank = position by c descending, then expert id; tab[rank] = (e, tile prefix in rank order, tiles, pbase,
    # padded, 0, 0, 0); texp[e] = (pbase, padded, c, start); meta = (tiles, padded rows, 0, 0): the counters zeroed.
    e = tl.arange(0, NE)
    end = tl.load(offs_ptr + e)
    start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
    c = end - start
    padded = (c + 31) // 32 * 32
    tiles = (padded + 127) // 128
    pbase = tl.cumsum(padded, axis=0) - padded
    ci = c[:, None]
    cj = c[None, :]
    before = (cj > ci) | ((cj == ci) & (e[None, :] < e[:, None]))
    rank = tl.sum(before.to(tl.int32), axis=1)
    prefix = tl.sum(tl.where(before, tiles[None, :], 0), axis=1)
    tl.store(tab_ptr + rank * 8 + 0, e)
    tl.store(tab_ptr + rank * 8 + 1, prefix)
    tl.store(tab_ptr + rank * 8 + 2, tiles)
    tl.store(tab_ptr + rank * 8 + 3, pbase)
    tl.store(tab_ptr + rank * 8 + 4, padded)
    zero = tl.zeros([NE], dtype=tl.int32)
    tl.store(tab_ptr + rank * 8 + 5, zero)
    tl.store(tab_ptr + rank * 8 + 6, zero)
    tl.store(tab_ptr + rank * 8 + 7, zero)
    tl.store(texp_ptr + e * 4 + 0, pbase)
    tl.store(texp_ptr + e * 4 + 1, padded)
    tl.store(texp_ptr + e * 4 + 2, c)
    tl.store(texp_ptr + e * 4 + 3, start)
    tl.store(meta_ptr + 0, tl.sum(tiles, axis=0))
    tl.store(meta_ptr + 1, tl.sum(padded, axis=0))
    tl.store(meta_ptr + 2, 0)
    tl.store(meta_ptr + 3, 0)
    tl.store(meta_ptr + 4 + e, zero)  # the one-launch kernel's done counters


@triton.jit
def pf7_gather_kernel(x_ptr, perm_ptr, texp_ptr, meta_ptr, out_ptr, nprog,
                      K: tl.constexpr, TOPK: tl.constexpr, NE: tl.constexpr):
    # Row r < meta[1] of X': expert e = the number of experts whose padded rows end at or before r; q = r - pbase[e];
    # q < c[e]: X'[r, L] = x[perm[start[e] + q] // TOPK, P(L)] (P: the repack's K permutation in each 64-column
    # group, see the pf7 header); q >= c[e]: zeros (pad rows).
    pid = tl.program_id(0)
    total = tl.load(meta_ptr + 1)
    ex = tl.arange(0, NE)
    pb = tl.load(texp_ptr + ex * 4 + 0)
    pd = tl.load(texp_ptr + ex * 4 + 1)
    cnt = tl.load(texp_ptr + ex * 4 + 2)
    st = tl.load(texp_ptr + ex * 4 + 3)
    cols = tl.arange(0, K)
    L = cols % 64
    kap = L % 16
    src = (cols - L) + 16 * ((kap % 8) // 2) + 4 * (L // 16) + 2 * (kap // 8) + (kap % 2)
    for r in range(pid, total, nprog):
        e = tl.sum((pb + pd <= r).to(tl.int32), axis=0)
        sel = ex == e
        q = r - tl.sum(tl.where(sel, pb, 0), axis=0)
        live = q < tl.sum(tl.where(sel, cnt, 0), axis=0)
        s0 = tl.sum(tl.where(sel, st, 0), axis=0)
        slot = tl.load(perm_ptr + s0 + q, mask=live, other=0)
        tok = (slot // TOPK).to(tl.int64)
        v = tl.load(x_ptr + tok * K + src, mask=(cols < K) & live, other=0.0)
        tl.store(out_ptr + r.to(tl.int64) * K + cols, v)


@triton.jit
def pf7_post_norm_kernel(y_ptr, keys_ptr, inv_ptr, texp_ptr, topk_w_ptr, norm_w_ptr, out_ptr, eps, gain,
                         H: tl.constexpr, TOPK: tl.constexpr, NE: tl.constexpr):
    # out[t] = sum over t's local slots k (in order) of g[t, k] * rmsnorm(y_k * (gain + w)) in FP32, y_k = y[pbase[e] +
    # inv[s] - start[e]] (s = t * TOPK + k, e = key[s] < NE; y holds gs2 already); other GPUs' slots skipped.
    # serving: gain and eps from the bank (okc_moe.pf_post_norm_kernel's effective weight gain + w).
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    w = gain + tl.load(norm_w_ptr + cols).to(tl.float32)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        s = t * TOPK + k
        key = tl.load(keys_ptr + s)
        if key < NE:
            g = tl.load(topk_w_ptr + s)
            row = (tl.load(texp_ptr + key * 4) + tl.load(inv_ptr + s) - tl.load(texp_ptr + key * 4 + 3)).to(tl.int64)
            yk = tl.load(y_ptr + row * H + cols).to(tl.float32) * w
            ms = tl.sum(yk * yk, axis=0) / H
            acc += yk * (g / tl.sqrt(ms + eps))
    tl.store(out_ptr + t.to(tl.int64) * H + cols, acc.to(tl.bfloat16))


def workspace_bytes(tokens):
    """X' and I' of one call (the only device memory pf7 allocates besides a few KB of plan tables)."""
    return 2 * (tokens * _moe().TOP_K + PF7_NE * 32) * PF7_HIDDEN * 2


def _pf7_buffers(tokens, dev):
    """X' (reused for y) and I': [8 T + 32 x 32, 4096] BF16 each (every pair local, plus <= 31 pad rows per expert)."""
    rows = tokens * _moe().TOP_K + PF7_NE * 32
    return (torch.empty((rows, PF7_HIDDEN), dtype=torch.bfloat16, device=dev),
            torch.empty((rows, PF7_HIDDEN), dtype=torch.bfloat16, device=dev))


def _pf7_plan(topk_ids, local_start, bank):
    """The device plan: (key, perm, inv, tab, texp, meta), see pf7_plan_kernel."""
    m = _moe()
    dev = topk_ids.device
    key, perm, offs, inv = m._pf_layout(topk_ids, local_start, bank, 0)  # every local expert keyed e, others 2 NE
    tab = torch.empty((PF7_NE * 8,), dtype=torch.int32, device=dev)
    texp = torch.empty((PF7_NE * 4,), dtype=torch.int32, device=dev)
    meta = torch.empty((4 + PF7_NE,), dtype=torch.int32, device=dev)
    pf7_plan_kernel[(1,)](offs, tab, texp, meta, NE=PF7_NE, num_warps=1)
    return key, perm, inv, tab, texp, meta


def kernels():
    """GEMM 1 and GEMM 2, compiled once per process (NVRTC, sm_90a)."""
    if not _KERNELS:
        g1 = _Pf7Kernel(True)
        g2 = _Pf7Kernel(False)
        _KERNELS.update(g1=g1, g2=g2)
    return _KERNELS


def experts(x, topk_weights, topk_ids, local_start, bank):
    """The local experts' post-normed, weighted sum per token, [T, 4096] BF16 (as okc_moe._pf_experts), by pf7.
    serving: two launches on one stream (GEMM 2 starts after every GEMM 1 row is written); x already normed."""
    m = _moe()
    x = x.contiguous()
    tokens = x.shape[0]
    dev = x.device
    topk_weights = topk_weights.to(torch.float32).contiguous()
    key, perm, inv, tab, texp, meta = _pf7_plan(topk_ids, local_start, bank)
    xa, xi = _pf7_buffers(tokens, dev)
    rows = bank["row_progs"]
    pf7_gather_kernel[(rows,)](x, perm, texp, meta, xa, rows, K=PF7_HIDDEN, TOPK=m.TOP_K, NE=PF7_NE, num_warps=4)
    k = kernels()
    cu = bank["cu"]
    # CTAs claim work items through integer counters; each item writes only its own rows, in a fixed K order, so the
    # output does not depend on which CTA ran which item.
    k["g1"](bank["num_sms"], (xa.data_ptr(), cu["w13"].data_ptr(), cu["sf13"].data_ptr(), cu["gs13"].data_ptr(),
                              xi.data_ptr(), tab.data_ptr(), meta.data_ptr()))
    k["g2"](bank["num_sms"], (xi.data_ptr(), cu["w2"].data_ptr(), cu["sf2"].data_ptr(), cu["gs2"].data_ptr(),
                              xa.data_ptr(), tab.data_ptr(), meta.data_ptr()))
    out = torch.empty((tokens, PF7_HIDDEN), dtype=torch.bfloat16, device=dev)
    pf7_post_norm_kernel[(tokens,)](xa, key, inv, texp, topk_weights, bank["post_w"], out, bank["post_eps"],
                                    bank["post_gain"], H=PF7_HIDDEN, TOPK=m.TOP_K, NE=PF7_NE, num_warps=8)
    return out


# ---- the gate --------------------------------------------------------------------------------------------------

def _bf16_ulp(v):
    """One BF16 ulp at magnitude v (8 significant bits): 2^(floor(log2 v) - 7)."""
    v = float(v)
    if not v > 0.0 or v != v or v == float("inf"):
        return 0.0
    import math

    return 2.0 ** (math.floor(math.log2(v)) - 7)


def errors(out, ref):
    """(max |out - ref|, rel L2, max |ref|, finite) of out [T, H] against the FP32 reference."""
    o = out.float()
    d = o - ref
    finite = bool(torch.isfinite(o).all())
    return (float(d.abs().max()) if finite else float("inf"),
            float(d.norm() / ref.norm().clamp(min=1e-12)) if finite else float("inf"),
            float(ref.abs().max()), finite)


def judge_case(pf7_err, hyb_err):
    """The accuracy rule for one T: pf7 no worse than the hybrid (5% and one BF16 ulp of max|ref| of slack), capped."""
    p_max, p_l2, ref_max, p_fin = pf7_err
    h_max, h_l2, _, _ = hyb_err
    if not p_fin:
        return False
    ok_max = p_max <= GATE_SLACK * h_max + _bf16_ulp(ref_max) and p_max <= GATE_CAP * ref_max
    ok_l2 = p_l2 <= GATE_SLACK * h_l2 + GATE_L2_FLOOR and p_l2 <= GATE_CAP
    return bool(ok_max and ok_l2)


def _case_inputs(tokens, n, dev):
    m = _moe()
    g = torch.Generator(device=dev).manual_seed(71 + n)
    x = torch.randn((tokens, m.HIDDEN), generator=g, device=dev).to(torch.bfloat16)
    _, ids, w = m._ref_routing(tokens, 72 + n, dev, skewed=n % 2 == 1)
    ids = ((ids + m.SELFTEST_LOCAL_START) % m.N_EXPERTS).to(torch.int32).contiguous()
    ls = torch.tensor([m.SELFTEST_LOCAL_START], dtype=torch.int32, device=dev)
    return x, w.float().contiguous(), ids, ls


def gate(bank, raw, plan, tokens_list=GATE_TOKENS):
    """This rank's verdict: {"ok", "cases": [(T, pf7 errors, hybrid errors, pass)], "notes", "error"}. Never raises.
    plan: the process plan without pf7 (the hybrid must be on: it is the comparison)."""
    res = {"ok": False, "cases": [], "notes": [], "error": None, "s": 0.0}
    t0 = time.time()
    if not enabled_by_env():
        res["error"] = f"{ENV_SWITCH}=0"
        return res
    if not (plan.get("ok") and plan.get("pf_cold") and plan.get("pf_hot")):
        res["error"] = "the hybrid is not on in this process (nothing to compare against)"
        return res
    m = _moe()
    try:
        base = dict(plan, pf7=False)
        dev = bank["keys"].device
        post = bank["post_gain"] + bank["post_w"].float()
        k = kernels()
        res["notes"].append(f"g1 regs {k['g1'].regs} local {k['g1'].lmem} B, g2 regs {k['g2'].regs} local "
                            f"{k['g2'].lmem} B, smem {k['g1'].smem} / {k['g2'].smem} B")
        ok = True
        for n, tokens in enumerate(tokens_list):
            x, w, ids, ls = _case_inputs(tokens, n, dev)
            hyb = m._experts(x, w, ids, ls, bank, base)
            p7 = experts(x, w, ids, ls, bank)
            ref = m._block_reference(x, ids, w, m.SELFTEST_LOCAL_START, raw, post, bank["post_eps"])
            pe, he = errors(p7, ref), errors(hyb, ref)
            good = judge_case(pe, he)
            if n == 0:  # determinism: a second eager run is bit for bit the first
                same = torch.equal(experts(x, w, ids, ls, bank), p7)
                res["notes"].append(f"repeat T {tokens}: {'bit-identical' if same else 'DIFFERS'}")
                good = good and same
            res["cases"].append((tokens, pe, he, good))
            ok = ok and good
            del x, w, ids, hyb, p7, ref
        cap_plan = dict(plan, pf7=True)
        cap = m._capture_test(bank, cap_plan, GATE_CAPTURE_TOKENS, m.PF_TEST_COUNTS_753)
        cap = bool(cap and cap_plan["pf7"])  # an eager pf7 failure inside the test would have switched it to the hybrid
        res["notes"].append(f"capture T {GATE_CAPTURE_TOKENS}: {'PASS' if cap else 'FAIL'}")
        res["ok"] = bool(ok and cap)
    except Exception as exc:  # noqa: BLE001 -- any failure keeps the hybrid
        res["ok"] = False
        res["error"] = f"{type(exc).__name__}: {str(exc)[-400:]}"
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    res["s"] = round(time.time() - t0, 1)
    return res


def _tp_group():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_group


def vote(local_ok):
    """(all ranks ok, how): CPU all_reduce(MIN) over the TP group's gloo group. False on any error."""
    try:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return bool(local_ok), "1 process"
        group = _tp_group()
        if group.world_size == 1:
            return bool(local_ok), "1 rank"
        flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
        return bool(flag.item()), f"{group.world_size} ranks"
    except Exception as exc:  # noqa: BLE001
        return False, f"vote raised {type(exc).__name__}: {str(exc)[-200:]}"


def decide(bank, raw, plan):
    """gate() then vote(): True if pf7 runs 512 <= T < 8192 in this process. Called once per process on every rank
    (also when this rank's plan failed, so that every rank reaches the vote). Never raises."""
    try:
        res = gate(bank, raw, plan) if bank is not None else {"ok": False, "cases": [], "notes": [],
                                                                "error": "no okc plan on this rank", "s": 0.0}
    except Exception as exc:  # noqa: BLE001
        res = {"ok": False, "cases": [], "notes": [], "error": f"{type(exc).__name__}: {exc}", "s": 0.0}
    agreed, how = vote(res["ok"])
    try:
        _VERDICT["text"] = verdict_text(res, agreed, how)
    except Exception as exc:  # noqa: BLE001 -- the vote is cast; only the text failed
        _VERDICT["text"] = f"[okc] [pf7] {'PASS' if agreed else 'FAIL'} ({how}); verdict text failed: {exc}"
    _VERDICT["noted"] = False
    try:
        logger.warning(_VERDICT["text"])
    except Exception:  # noqa: BLE001
        pass
    return agreed


def mark_fallback(reason):
    """This rank left pf7 after an eager exception: later verdict lines say so (the others may still run pf7)."""
    _VERDICT["text"] = (f"[okc] [pf7] FELL BACK to the hybrid on this rank ({reason}); startup verdict was: "
                        + str(_VERDICT["text"]))


def verdict_text(res, agreed, how):
    def fmt(e):
        return f"max {e[0]:.3e} L2 {e[1]:.3e}"

    cases = "; ".join(f"T {t}: pf7 {fmt(p)} vs hybrid {fmt(h)} {'ok' if g else 'WORSE'}"
                      for t, p, h, g in res["cases"])
    tested = ",".join(str(t) for t, *_ in res["cases"]) or "none"
    route = f"{PF7_MIN_TOKENS} <= T < {PF7_MAX_TOKENS} -> {'pf7' if agreed else 'hybrid'}"
    text = (f"[okc] [pf7] {'PASS' if agreed else 'FAIL'} ({how}; this rank {'PASS' if res['ok'] else 'FAIL'}); "
            f"{route}; accuracy gate vs FP32 at T {tested} (bitwise vs hybrid: no, by design); {cases}")
    if res.get("notes"):
        text += "; " + "; ".join(res["notes"])
    if res.get("error"):
        text += f"; reason: {res['error']}"
    return text + f" ({res.get('s', 0.0)} s)"


def note_first_forward():
    """The verdict again as a WARNING (okc_moe._pf7_note decides when: the first eager forward of any length)."""
    if _VERDICT["text"] is None:
        return
    _VERDICT["noted"] = True
    logger.warning(_VERDICT["text"] + " [first forward]")
