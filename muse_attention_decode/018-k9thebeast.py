# okc: problem=muse_attention_decode
"""Gated GQA attention decode over a paged FP8 KV cache (attint_v36 + ATT-056 sfw head diet + ATT-058 sfw tail v2: bitwise merge plan + 16-B st.async): one fused CUDA kernel per sliding layer, a whole-row
split-KV kernel per full layer, FA3 only as the fallback for shapes neither kernel covers.

Sliding-window layers (ATT-002): ONE kernel per call. A thread-block cluster per (sequence, KV-head pair, block token) -- one
CTA per window split -- builds q (RMSNorm, RoPE), gathers whole 128 B cache rows of its share of the window through the page
table with cp.async into a shared-memory ring, and attends them. Decode and small verify blocks run f16 HMMA on the e4m3 rows
widened in registers (S^T = K Q^T orientation); 8-token verify blocks run a warp-specialized kernel (a producer warpgroup, one
consumer warpgroup per KV head: FP8 wgmma QK with q rounded to e4m3 before the 5.473 factor, f16 PV). The splits of a cluster
merge their partials over distributed shared memory, apply v_scale, RMSNorm x sigmoid(gate) and write bf16; the last split also
stores the block's new K/V rows at cache_loc and attends them from shared memory. No workspace, no counters.

Sliding-window decode steps (page size 1) with batch x KV-head pairs >= 3 (ATT-006): one cluster of NS CTAs per (request, pair);
a producer warpgroup gathers whole 128 B K / V rows into dedicated tiles, FP8 wgmma QK straight from the tile, f16
PV, FP32 per-split partials exchanged over DSMEM to row-owner CTAs (st.async), RMSNorm x sigmoid(gate) there.

Full-attention layers (ATT-001), after a fused Triton prologue (q -> FP8 E4M3, new K/V rows stored):
  every CTA of a persistent grid takes an equal share of all sequences' tokens (the concatenated (sequence, kv-head pair)
  ranges, so uneven lengths cost no tail) and reads WHOLE 128 B cache rows (both KV heads of a pair) with 16 B cp.async
  into a multi-stage shared-memory ring (page-table entries come through the ring too); each (CTA, sequence) segment
  leaves one FP32 partial (16 * q_len rows x 64, row max, row sum).
  decode (att_kern<1>)  4 warps x 2 CTAs per SM, QK^T and PV on mma.sync m16n8k32 e4m3 (block-diagonal Q over the two
                        kv heads, PV transposed so P^T comes straight from the score registers), FP8 P scaled by 2^8
  verify (att_verws)    warp-specialized: a producer warpgroup (cp.async + mbarrier ring) and one consumer warpgroup
                        per kv head on FP8 wgmma (S = Q K^T) and f16 wgmma (O += P V, V converted to f16 in shared
                        memory, P as f16 straight from the softmax); PV(i) is issued in chunks between the pieces of
                        softmax(i+1), the two warpgroups take turns on their exps, rows are rescaled lazily and the
                        exps run against the lagged row max under a row-sum guard (exact redo on a trigger); causal
                        inside the block
  att_comb              (programmatic dependent launch) merges each sequence's partials in one pass, then RMSNorm x
                        sigmoid(gate)

Batch-1 sliding-window layers (ATT-003): one cluster of window splits per (block-token group, KV head), each CTA
one tile of the window (seq_lens -> page-table entries -> cache rows), FP32 row-sharded DSMEM combine and the
epilogue spread over the cluster.
Verify blocks (ATT-020) get a ninth, new-token CTA per cluster: it attends the block's 8 new tokens (causal) in its
tile and stores their cache rows, so the owners merge 9 FP32 partials instead of attending the new tokens in front
of every CTA's merge barrier.
Batch-1 decode (ATT-020 r3) issues the window's page-table entries right after the length's load, for the length the
page table's width implies (SGLang slices it to max(cache_seqlens) = seq + L), and verifies it against seq_lens before
the gather: a page table of any other width, a page size above 1, and verify blocks take the exact path.

B = 1 full-attention layers (ATT-004), decode and verify: ONE kernel per call. Every CTA normalizes q itself,
takes a fixed share of the page table's width (its page-table entries issued at entry, with the length), builds
the block's new K/V rows locally (stored to the cache, attended from shared memory), runs the warp-specialized
whole-row split-KV attention (ATT-001's consumers), and row-owner CTAs merge the FP32 partials in-kernel (an
arrival counter that every call returns to zero), then RMSNorm x sigmoid(gate).

Everything else (other q_len, head layouts the kernels do not cover, sliding verify blocks beyond the fused kernel's plan)
runs the champion's path: fused Triton prologue, FA3 (flash_attn_with_kvcache), PDL Triton epilogue.

Full-layer verify producer (ATT-018, bitwise the same smem image as ATT-001's): each producer warp owns a contiguous block of 32 rows and loads the
block's 32 page-table entries as one contiguous 128 B line (4 line requests per tile instead of 16); full tiles take a copy path without predicates.

Fixed-geometry instances (ATT-005, code shape only: outputs are bitwise those of the generic kernels, which remain the path of every
other shape). For the scored tp8 / page-1 shapes (Hq 16, Hkv 2, B <= 32, the 132-SM grids) the kernels are also compiled with the
geometry as constants, selected at launch from shapes alone (FX_MASK): the decode full-layer kernel gets a prologue without
shared-memory scans, barriers, binary search and 64-bit divisions (lengths one per lane, shuffles and a ballot); the sliding kernels
get q_len, the split count, heads, page size and window as constants and unrolled merges. Every cluster kernel arrives with barrier.cluster.arrive.relaxed after the
mbarrier-init fence instead of a release arrive, which removed a device-scope memory barrier from every cluster kernel entry.

Speculative exps (ATT-017: robustness to peaky keys). The full-layer verify consumers (att_verws), the sliding verify kernel and the
sliding decode kernel compute the exps of a tile against a lagged row maximum, under an FP32 row-sum guard (a thread's 32-token (decode: 4)
partial sum above 60000 means some P could leave f16's range: exact max, shift, redo). The reference is the running max plus a +6 (log2)
margin whenever an exact path sets it (a power-of-two scale: numerically free, the f16 flush floor moves up by 6 binades), and the guard
threshold sits just under f16's maximum instead of 2^13. N(0,1) keys (row maxima 8-10 log2 above the first tile's) now fall back ~20-70x
less often than with a zero margin, and the scored soft keys practically never.

ATT-048 (full layers, B >= 2, the fixed-geometry instances: tp8, page 1, the 132-SM grids): the prologue is folded into
att_wkern (decode), so that path runs no Triton prologue kernel. Bitwise the Triton prologue's arithmetic (its reduction tree, div.full,
rsqrt.approx.ftz, e4m3 rounding).
Decode: the stage carries the unit's bf16 q (with a segment's first tile) and the new token's bf16 k | v and cache row (with the
tile ending the unit); the consumer computes q8 and the new K / V rows (stored to the cache, written over the stage row before the QK).

ATT-052 (verify, batch 32, tp8, page 1): the split-KV combine runs as att_comb16 -- 256 CTAs of 8 warps with two (token, q head) rows per
warp and at most 128 registers (2 CTAs per SM), so the whole combine is resident while the main kernel's last CTAs finish. att_comb<8>
(512 CTAs at 111 registers = 264 slots) left 248 CTAs as a second wave behind the first wave's merges. Per row the arithmetic is att_comb<8>'s,
operation for operation (outputs bitwise equal): rows with at most 8 partials merge the real slots only (att_comb's masked batch slots add exact
zeros), longer rows run att_comb's own batch loop; the finished row is broadcast from lane group 0 and the four lane groups finish one
bf16 pair each. Chosen by shape only (ATT_COMB16_SHAPE); every other shape calls att_comb<8> as before.

ATT-053 (att_comb<8>: the combine of the decode and verify full layers at batch >= 8): the same tail -- lane group 0's row broadcast, each lane
group finishing one bf16 pair, 1 + exp(-gate) of the pair computed before the wait -- and fast paths for rows with at most 12 / 20 partials (3 / 5
real slots per lane group; att_comb's masked batch slots add exact zeros, so the outputs are bitwise att_comb's): predicated loads whose addresses
and predicates are set up before the wait. Rows with more partials run att_comb's own batch loop. The combine's CTA size follows the batch: 2 / 4 / 8 warps
(one row each) so that the grid stays at or below one CTA per SM (decode 16: 128 CTAs of 2 warps, decode 32: 128 of 4, verify 16: 256 of 8).

ATT-059 v2 (B = 1 full layers, b1w_dec / b1_ver; bitwise attint_v38): the entry waves are cut down to what the kernels need first. Decode: the q / new-row / gate rows and the k / v scales are loaded after the
mbarrier barrier instead of with the length (the length, whose consumers gate the page-table wait and the gather issue, no longer shares a scoreboard and the load queue with them). Verify: the q-class rows are issued with the
length instead of one barrier later, and each CTA loads only the q rows of its own kv head (the other half was dead: 8 KB of loads per CTA). Same arithmetic in the same order; outputs bitwise attint_v38's.
"""

from typing import TypedDict

import hashlib
import math

import torch
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch.utils.cpp_extension import load_inline
from triton.language.extra import libdevice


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


RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634
_INV_FREQ = {}
_SMS = {}

# ATT-001 configuration (constants chosen offline in the lab)
ATT_QLENS = (1, 8)              # q_len values on the ATT-001 path
ATT_PAD = True                  # ATT-034: q_len 2..7 on the 8-token verify kernel (att_verws PADL instances), padded to 8 token slots
ATT_VER_MODE = 4                # verify kernel: warp-specialized wgmma (att_verws)
ATT_STAGES = {1: 3, 8: 3}       # ring stages per q_len
ATT_CTAS_PER_SM = {1: 2, 8: 1}  # decode: 4 warps x 2 CTAs per SM; verify: 8 warps x 1
ATT_SMALL_B = 2                 # batch <= this: decode runs 1 CTA per SM with 4 stages (fewer partials to merge)
ATT_MIN_TOK = 256               # fewest tokens per CTA (short contexts use fewer CTAs)
ATT_COMB_SPLIT_B = 8            # below this batch the combine gives each (token, head) row 8 warps, else 1
ATT_COMB16 = True               # ATT-052: the one-wave combine (att_comb16: two rows per warp, 256 CTAs) at ATT_COMB16_SHAPE
ATT_COMB16_SHAPE = (32, 8, 16, 2, 1)  # (batch, q_len, q heads, kv heads, page size): the scored verify-32 full shape only
ATT_ENABLE = True
ATT_WGD = 1                     # ATT-026: decode B >= 2 full layers on att_wkern (FP8 wgmma consumer; 0: att_kern)
# ATT-005 fixed-geometry instances (stored constant chosen offline in the lab; each bit selects an instance family, the generic kernels
# serve every shape an instance does not cover): bit 0 att_kern (decode full layers, B <= 32), bit 3 sf1 (sliding decode, B >= 2),
# bit 4 sfw (sliding verify, B >= 3); the batch-1 full-layer kernels (ATT-004) carry no fixed-geometry instance
FX_MASK = 0b1111001  # ATT-014: bits 5/6 = fixed-geometry verify prologue (5 = full, 6 = lite)
ATT_FUSE = (1,)    # ATT-048: q_len values whose fixed-geometry full-layer kernels (tp8, page 1, B 2..32) fold the prologue in (no Triton kernel)


def _num_sms(device):
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[device]


def _fa3_static_splits(total_mblocks, num_sms, num_n_blocks, max_splits=128):
    """FA3's num_splits_heuristic (hopper/heuristics.h, causal decode case): the fewest splits within 85% of the best
    wave efficiency. Depends on shapes only."""
    if total_mblocks >= 0.8 * num_sms or num_n_blocks <= 4:
        return 1
    max_splits = min(max_splits, num_sms, num_n_blocks)
    eff = []
    for s in range(1, max_splits + 1):
        waves = total_mblocks * s / num_sms
        eff.append(waves / math.ceil(waves))
    best = max(eff)
    return next(s for s in range(1, max_splits + 1) if eff[s - 1] >= 0.85 * best)


def _inv_freq(theta, d, device):
    """RoPE inverse frequencies, computed as the reference and SGLang do (a constant of the model config)."""
    key = (theta, d, str(device))
    if key not in _INV_FREQ:
        _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
    return _INV_FREQ[key]


@triton.jit
def _rms_rope_pairs(e, o, pos, inv_freq, HAS_ROPE: tl.constexpr, EPS: tl.constexpr, D: tl.constexpr):
    """e, o: [H, D/2] fp32 even/odd columns of H heads. RMSNorm over each head's D values, then interleaved RoPE."""
    var = (tl.sum(e * e, axis=1) + tl.sum(o * o, axis=1)) / D
    r = tl.rsqrt(var + EPS)[:, None]
    e = e * r
    o = o * r
    if HAS_ROPE:
        ang = pos * inv_freq[None, :]
        c = libdevice.cos(ang)
        s = libdevice.sin(ang)
        e, o = e * c - o * s, e * s + o * c
    return e, o


@triton.jit
def _prologue_kernel(QKV, POS, LOC, KC, VC, QO, KS, VS, INV_FREQ, stride_qkv,
                     HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, HAS_ROPE: tl.constexpr,
                     EPS: tl.constexpr, LAUNCH_DEP: tl.constexpr):
    if LAUNCH_DEP:
        tl.extra.cuda.gdc_launch_dependents()  # the full-layer attention kernel may launch and start its setup now
    t = tl.program_id(0)
    HALF: tl.constexpr = D // 2
    i = tl.arange(0, HALF)
    row = QKV + t.to(tl.int64) * stride_qkv
    pos = tl.load(POS + t).to(tl.float32)
    if HAS_ROPE:
        inv_freq = tl.load(INV_FREQ + i)
    else:
        inv_freq = i.to(tl.float32)
    # queries: [HQ, D/2] even and odd columns
    hq = tl.arange(0, HQ)
    qoff = hq[:, None] * D + 2 * i[None, :]
    qe = tl.load(row + qoff).to(tl.float32)
    qo = tl.load(row + qoff + 1).to(tl.float32)
    qe, qo = _rms_rope_pairs(qe, qo, pos, inv_freq, HAS_ROPE, EPS, D)
    qdst = QO + t.to(tl.int64) * (HQ * D)
    tl.store(qdst + qoff, qe.to(tl.float8e4nv))
    tl.store(qdst + qoff + 1, qo.to(tl.float8e4nv))
    # keys and values: [HKV, D/2] each
    hk = tl.arange(0, HKV)
    koff = hk[:, None] * D + 2 * i[None, :]
    ke = tl.load(row + HQ * D + koff).to(tl.float32)
    ko = tl.load(row + HQ * D + koff + 1).to(tl.float32)
    ke, ko = _rms_rope_pairs(ke, ko, pos, inv_freq, HAS_ROPE, EPS, D)
    ve = tl.load(row + (HQ + HKV) * D + koff).to(tl.float32)
    vo = tl.load(row + (HQ + HKV) * D + koff + 1).to(tl.float32)
    kinv = 1.0 / tl.load(KS)
    vinv = 1.0 / tl.load(VS)
    loc = tl.load(LOC + t).to(tl.int64)
    kdst = KC + loc * (HKV * D)
    vdst = VC + loc * (HKV * D)
    tl.store(kdst + koff, (ke * kinv).to(tl.float8e4nv))
    tl.store(kdst + koff + 1, (ko * kinv).to(tl.float8e4nv))
    tl.store(vdst + koff, (ve * vinv).to(tl.float8e4nv))
    tl.store(vdst + koff + 1, (vo * vinv).to(tl.float8e4nv))


@triton.jit
def _epilogue_kernel(O, QKV, OUT, stride_qkv, GATE_OFF: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr,
                     EPS: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # FA3's output is complete and visible past this point
    t = tl.program_id(0)
    h = tl.arange(0, HQ)
    c = tl.arange(0, D)
    off = h[:, None] * D + c[None, :]
    o = tl.load(O + t.to(tl.int64) * (HQ * D) + off).to(tl.float32)
    var = tl.sum(o * o, axis=1) / D
    o = o * tl.rsqrt(var + EPS)[:, None]
    g = tl.load(QKV + t.to(tl.int64) * stride_qkv + GATE_OFF + off).to(tl.float32)
    o = o * tl.sigmoid(g)
    tl.store(OUT + t.to(tl.int64) * (HQ * D) + off, o.to(tl.bfloat16))


# ---------------------------------------------------------------------------------------------------------------------
# ATT-001: whole-row split-KV decode attention for full layers (CUDA)

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define ATT_TN 128
#define FULLM 0xffffffffu
#define ATT017_V_GTHR 60000.0f
#define ATT017_V_LAZY 10.0f
#define ATT017_V_MARGP 6.0f
#define ATT017_V_MARGR 6.0f
// ATT-014 helpers. opaque_trunc: the truncation of a value LLVM knows nothing about (the comparisons of span in the producer / consumer
// are canonicalized by the kind of instruction that defines it). ballot_imm: a warp ballot with an immediate member mask.
__device__ __forceinline__ int opaque_trunc(long long x) {
  asm volatile("" : "+l"(x));
  return (int)x;
}
__device__ __forceinline__ unsigned ballot_imm(bool p) {
  unsigned r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n vote.sync.ballot.b32 %0, q, 0xffffffff;\n}\n" : "=r"(r) : "r"((int)p));
  return r;
}

struct AttArgs {
  const uint8_t* q8;
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;
  const float* ks;
  float* part_o;
  float2* part_ml;
  int B, Hq, page, max_pages, nps, rowstride, min_tok;
  float qk_scale;
  int Lr;  // ATT-034: real tokens per request of a padded verify block (PADL instances only; 8 slots)
  // ATT-048 (fused-prologue instances only): the inputs the folded prologue reads
  const __nv_bfloat16* qkv;  // [tokens][qkv_stride]: q (16 x 64) | k (2 x 64) | v (2 x 64) | gate
  const long long* loc;      // cache_loc [tokens]
  const float* vs;           // v_scale
  int qkv_stride;            // elements
};

struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(uint32_t d, const void* s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
}
__device__ __forceinline__ void cpa16z(uint32_t d, const void* s) {  // 16 zero bytes, nothing read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(0) : "memory");
}
__device__ __forceinline__ void cpa16s(uint32_t d, const void* s, int bytes) {  // bytes 16 or 0 (zero fill)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cpa4(uint32_t d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(s) : "memory");
}
// the barrier's phase completes once all of this thread's earlier cp.async copies have landed (count = producer threads)
__device__ __forceinline__ void cpa_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  }
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
// bytes (x0, x1, x2, x3) as e4m3, x0 in the lowest byte
__device__ __forceinline__ uint32_t pk4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// ATT-010: e4m3x2 halves -> f16x2 and the native f16 HMMA the sm_90 lowering of mma8 is made of (see mma8h).
__device__ __forceinline__ uint32_t cvt_lo(uint32_t x) {  // bytes 0, 1 of x as f16x2 (exact)
  uint32_t d;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n}\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt_hi(uint32_t x) {  // bytes 2, 3
  uint32_t d;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, hi;\n}\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ void hmma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// mma8 with the A operand pre-unpacked (l* = bytes 0,1 of each A register as f16x2, h* = bytes 2,3): C + (hi.Bhi + lo.Blo), the order
// of the sm_90 lowering of mma.m16n8k32.e4m3 (two f16 HMMAs chained from zero, then one FP32 add into C): bitwise the same result
__device__ __forceinline__ void mma8h(float* c, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3, uint32_t h0, uint32_t h1,
                                      uint32_t h2, uint32_t h3, uint32_t b0, uint32_t b1) {
  float r[4] = {0.f, 0.f, 0.f, 0.f};
  hmma16(r, l0, l1, l2, l3, cvt_lo(b0), cvt_lo(b1));
  hmma16(r, h0, h1, h2, h3, cvt_hi(b0), cvt_hi(b1));
  c[0] += r[0];
  c[1] += r[1];
  c[2] += r[2];
  c[3] += r[3];
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

struct It {
  int u, t, x;  // unit (request * npair + pair), token offset in the unit, position from the CTA's first token
};

// ATT-005 fixed-geometry range setup (template argument GC > 0 of att_kern / att_verws / att_comb). The host checks: B <= 32,
// Hkv 2 (one KV pair per request, so units are sequences), Hq 16, grid == GC and GC * B * (longest cache length) < 2^32. Lane i
// of every warp holds request i's length v: the scan, the batch total, the CTA's share [lo, hi) of the concatenated ranges and
// its first (request, offset) come from shuffles and one ballot -- no shared-memory round trip, no barrier and, when the batch
// is long enough for the whole grid (total >= GC * min_tok, the common case), no run-time division.
struct FxRange {
  int span, bl, t;
  bool ok;
};
template <int GC>
__device__ __forceinline__ FxRange fx_range(const AttArgs& a, int lane, int c, int v) {
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(FULLM, incl, o);
    if (lane >= o) incl += n;
  }
  const uint32_t tot = (uint32_t)__shfl_sync(FULLM, incl, 31);
  const uint32_t excl = (uint32_t)(incl - v);
  uint32_t lo, hi;
  FxRange r;
  r.ok = true;
  if (__builtin_expect((unsigned long long)tot >= (unsigned long long)GC * (unsigned)a.min_tok, 1)) {
    lo = (uint32_t)c * tot / GC;
    hi = (uint32_t)(c + 1) * tot / GC;
  } else {  // a short batch: fewer CTAs than the grid share it (run-time divisors, off the common path)
    const uint32_t G = max(1u, tot / (uint32_t)a.min_tok);
    if ((uint32_t)c >= G) {
      r.ok = false;
      r.span = r.bl = r.t = 0;
      return r;
    }
    lo = (uint32_t)c * tot / G;
    hi = (uint32_t)(c + 1) * tot / G;
  }
  const unsigned m = __ballot_sync(FULLM, lane >= 1 && lane < a.B && excl <= lo);
  r.bl = __popc(m);
  r.t = (int)(lo - __shfl_sync(FULLM, excl, r.bl));
  r.span = (int)(hi - lo);
  return r;
}

// Per q_len: L_ = 1 (decode: 4 warps, 16 rows = the pair's 16 q heads) or 8 (verify: 8 warps, 128 rows).
template <int L_> struct KCfg {
  static constexpr int NW = (L_ == 1) ? 4 : 8;
  static constexpr int NTHR = NW * 32;
  static constexpr int QB = 16 * L_ * 64;                     // FP8 q bytes of one unit
  static constexpr int SST = 32768 + QB;                      // stage: [K 16 KB | V 16 KB | q]
  static constexpr int SCR = (L_ == 1) ? 16 * 68 : 4 * 32 * 68;  // merge scratch (floats)
  static constexpr int NML = (L_ == 1) ? 64 : 256;            // per-warp row max / sum slots (floats each)
};
template <int L_, int S> constexpr size_t smem_fixed() {
  return (size_t)S * (KCfg<L_>::SST + ATT_TN * 4) + (size_t)(KCfg<L_>::SCR + 2 * KCfg<L_>::NML) * 4;
}

// One persistent CTA per equal share of the concatenated (request, kv pair) token ranges, as tiles of <= 128 tokens
// that never straddle a unit. Ring of S stages, each 128 B token row with its 16 B chunks XOR-swizzled by (row & 7).
// Decode: warp w of 4 owns tokens 32w..32w+31 of every tile and all 16 rows (block-diagonal Q over the pair's two kv
// heads); P.V transposed (O^T = V^T P^T) so P^T comes straight from the score registers. Verify: warp w of 8 owns kv
// head w>>2, rows 32*((w>>1)&1).. of its 64 (8 heads x 8 positions) and tokens 64*(w&1).. of every tile.
// Per segment (CTA, unit): one FP32 partial (rows x 64, row max in log2 units, row sum of 2^8-scaled weights).
// MODE 0: attention; MODE 1: the memory stream alone (no math, no output).
// GC > 0: fixed-geometry instance (fx_range above); GC == 0: the generic kernel.
template <int L_, int S, int MODE, bool P1, int GC = 0>
__global__ void __launch_bounds__(KCfg<L_>::NTHR, 1) att_kern(const AttArgs a) {
  using C = KCfg<L_>;
  constexpr int NTHR = C::NTHR, SST = C::SST, D = S - 1;
  constexpr bool FX = GC > 0;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sKV = smem;
  int* sIdx = reinterpret_cast<int*>(smem + S * SST);
  float* sScr = reinterpret_cast<float*>(sIdx + S * ATT_TN);
  float* sM = sScr + C::SCR;
  float* sL = sM + C::NML;
  int* sLen = reinterpret_cast<int*>(sL + C::NML);
  int* sPre = sLen + a.B;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (MODE == 0) gdc_launch();
  const int c = blockIdx.x;
  const int nps = FX ? 0 : a.nps, npm = (1 << nps) - 1;
  const int RS = FX ? 128 : a.rowstride, HQ = FX ? 16 : a.Hq;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  if constexpr (FX) {
    const int v = (lane < a.B) ? a.seq[lane] : 0;
    if (L_ == 1)
      for (int i = tid; i < C::SCR; i += NTHR) sScr[i] = 0.f;  // independent of v: runs in the shadow of the length load
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();  // sLen and the zeroed merge scratch
  } else {
    for (int i = tid; i < a.B; i += NTHR) sLen[i] = a.seq[i];
    if (L_ == 1)
      for (int i = tid; i < C::SCR; i += NTHR) sScr[i] = 0.f;
    __syncthreads();
    if (warp == 0) {
      int carry = 0;
      for (int base = 0; base < a.B; base += 32) {
        int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int n = __shfl_up_sync(FULLM, v, o);
          if (lane >= o) v += n;
        }
        if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
        carry += __shfl_sync(FULLM, v, 31);
      }
      if (lane == 0) sPre[0] = 0;
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    const long long gl = T / a.min_tok;
    const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
    if (c >= G) return;
    const long long lo = (long long)c * T / G;
    span_v = (int)((long long)(c + 1) * T / G - lo);
    int bl = 0, bh = a.B;
    while (bh - bl > 1) {
      const int md = (bl + bh) >> 1;
      if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
    }
    const long long off = lo - ((long long)sPre[bl] << nps);
    const int len0 = sLen[bl];
    const int p0 = (int)(off / len0);
    it0_v.u = (bl << nps) + p0;
    it0_v.t = (int)(off - (long long)p0 * len0);
    it0_v.x = 0;
  }
  const int span = span_v;
  const It it0 = it0_v;
  const float qks = a.qk_scale * a.ks[0];

  auto cnt_of = [&](const It& it) -> int {
    const int len = sLen[it.u >> nps];
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = sLen[it.u >> nps];
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };
  auto issue_idx = [&](const It& it, int slot) {
    if (it.x < span) {
      const int n = cnt_of(it);
      if (tid < n) {
        const int tt = it.t + tid;
        const int* src = a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page);
        cpa4(su32(sIdx + slot * ATT_TN + tid), src);
      }
    }
  };
  auto issue_data = [&](const It& it, int stg) {
    if (it.x < span) {
      constexpr int RP = NTHR / 8;  // token rows per pass
      const int n = cnt_of(it);
      const bool first = (it.x == 0) || (it.t == 0);
      const int b = it.u >> nps, pr = it.u & npm;
      const int ch = tid & 7, r0 = tid >> 3;
      const uint8_t* kb = a.kc + pr * 128 + ch * 16;
      const uint8_t* vb = a.vc + pr * 128 + ch * 16;
      uint8_t* st = sKV + stg * SST;
      const uint32_t dk = su32(st) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      const int* ix = sIdx + stg * ATT_TN + r0;
#pragma unroll
      for (int j = 0; j < ATT_TN / RP; ++j) {
        const int i = r0 + RP * j;
        const uint32_t d = dk + j * RP * 128;
        const bool ok = i < n;
        const int e = ok ? ix[RP * j] : 0;
        // 32-bit byte offsets: the host routes caches of 4 GB or more to FA3
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((it.t + i) % a.page)) * (uint32_t)RS;
        cpa16s(d, kb + off, ok ? 16 : 0);
        cpa16s(d + 16384, vb + off, ok ? 16 : 0);
      }
      if (MODE == 0 && first) {
        if (L_ == 1) {
          if (tid < 64) cpa16(su32(st + 32768 + tid * 16), a.q8 + ((long long)b * HQ + 16 * pr) * 64 + tid * 16);
        } else {
          // q rows of the unit as [kv head][position][head in group][64 B]
          for (int ci = tid; ci < 16 * L_ * 4; ci += NTHR) {
            const int j = ci >> 6, h16 = (ci >> 2) & 15, part = ci & 3;
            const uint8_t* src = a.q8 + (((long long)b * L_ + j) * HQ + 16 * pr + h16) * 64 + part * 16;
            cpa16(su32(st + 32768 + ((h16 >> 3) * (8 * L_) + j * 8 + (h16 & 7)) * 64 + part * 16), src);
          }
        }
      }
    }
  };

  // Ring schedule: commit group g holds the data of tile g and the page-table entries of tile g + D; the entries of
  // tiles 0..D-1 come first in their own group. Tile g uses stage g % S and index slot g % S.
  It iI = it0, iD = it0, iC = it0;
  for (int j = 0; j < D; ++j) { issue_idx(iI, j); adv(iI); }
  cpa_commit();
  gdc_wait();  // the prologue's q rows and new cache rows are complete and visible past this point
  cpa_wait<0>();
  __syncthreads();
  for (int j = 0; j < D; ++j) {
    if (j) __syncthreads();  // index slot (j + D) % S held tile j - 1's entries, read in the previous step
    issue_data(iD, j);
    adv(iD);
    issue_idx(iI, (j + D) % S);
    adv(iI);
    cpa_commit();
  }

  // consumer state
  constexpr int NQA = (L_ == 1) ? 8 : 16;
  constexpr int NR = (L_ == 1) ? 2 : 4;      // rows per thread (softmax)
  constexpr int NACC = (L_ == 1) ? 8 : 16;   // accumulator fragments
  uint32_t qa[NQA];
  float mrow[NR], lrow[NR];
  float acc[NACC][4];
#pragma unroll
  for (int k = 0; k < NQA; ++k) qa[k] = 0u;
  uint32_t qlo[8], qhi[8];  // L_ == 1: the f16 halves of the q fragments (ATT-010)
#pragma unroll
  for (int k = 0; k < 8; ++k) qlo[k] = qhi[k] = 0u;
#pragma unroll
  for (int k = 0; k < NR; ++k) { mrow[k] = -1e30f; lrow[k] = 0.f; }
#pragma unroll
  for (int g = 0; g < NACC; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;

  const int sw = lane & 7, mi = lane >> 3, a4 = lane & 3, g4 = lane >> 2;
  int stg = 0;
#pragma unroll 1
  while (iC.x < span) {
    cpa_wait<D - 1>();
    __syncthreads();
    {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }
    const int n = cnt_of(iC);
    const int lenC = sLen[iC.u >> nps];
    const bool first = (iC.x == 0) || (iC.t == 0);
    const bool last = (iC.t + n == lenC) || (iC.x + n == span);
    if (MODE == 0) {
      uint8_t* st = sKV + stg * SST;
      const uint32_t sK = su32(st);
      const uint32_t sV = sK + 16384;
      if (L_ == 1) {
        // ------------------------------------------------------------------------------------------ decode
        if (first) {
          const uint32_t q = su32(st + 32768) + g4 * 64 + a4 * 4;
          qa[0] = lds32(q);
          qa[1] = lds32(q + 16);
          qa[2] = lds32(q + 32);
          qa[3] = lds32(q + 48);
          qa[4] = lds32(q + 512);
          qa[5] = lds32(q + 528);
          qa[6] = lds32(q + 544);
          qa[7] = lds32(q + 560);
#pragma unroll
          for (int k = 0; k < 8; ++k) { qlo[k] = cvt_lo(qa[k]); qhi[k] = cvt_hi(qa[k]); }
          mrow[0] = mrow[1] = -1e30f;
          lrow[0] = lrow[1] = 0.f;
#pragma unroll
          for (int g = 0; g < 8; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;
        }
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        const uint32_t kb = sK + (warp * 32 + sw) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t b0, b1, b2, b3;
          ldsm4(kb + j * 1024 + ((mi ^ sw) << 4), b0, b1, b2, b3);
          mma8h(s[j], qlo[0], 0u, qlo[1], 0u, qhi[0], 0u, qhi[1], 0u, b0, b1);
          mma8h(s[j], qlo[2], 0u, qlo[3], 0u, qhi[2], 0u, qhi[3], 0u, b2, b3);
          ldsm4(kb + j * 1024 + (((4 + mi) ^ sw) << 4), b0, b1, b2, b3);
          mma8h(s[j], 0u, qlo[4], 0u, qlo[5], 0u, qhi[4], 0u, qhi[5], b0, b1);
          mma8h(s[j], 0u, qlo[6], 0u, qlo[7], 0u, qhi[6], 0u, qhi[7], b2, b3);
        }
        if (n < ATT_TN) {
          const int tb = warp * 32 + a4 * 2;
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e)
              if (tb + j * 8 + e >= n) { s[j][e] = -INFINITY; s[j][2 + e] = -INFINITY; }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
          mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
        const float mn0 = fmaxf(mrow[0], mx0 * qks), mn1 = fmaxf(mrow[1], mx1 * qks);
        const float al0 = ex2(mrow[0] - mn0), al1 = ex2(mrow[1] - mn1);
        mrow[0] = mn0;
        mrow[1] = mn1;
        const float nb0 = 8.f - mn0, nb1 = 8.f - mn1;  // P scaled by 2^8: e4m3 keeps 8 more binades of small weights
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            s[j][e] = ex2(fmaf(s[j][e], qks, nb0));
            s[j][2 + e] = ex2(fmaf(s[j][2 + e], qks, nb1));
            ps0 += s[j][e];
            ps1 += s[j][2 + e];
          }
        }
        lrow[0] = lrow[0] * al0 + ps0;
        lrow[1] = lrow[1] * al1 + ps1;
        if (__any_sync(FULLM, (al0 != 1.f) || (al1 != 1.f))) {  // rescale only when a running max moved
          const int src = a4 * 8;
          const float a00 = __shfl_sync(FULLM, al0, src), a01 = __shfl_sync(FULLM, al0, src + 4);
          const float a10 = __shfl_sync(FULLM, al1, src), a11 = __shfl_sync(FULLM, al1, src + 4);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            acc[g][0] *= a00; acc[g][1] *= a01; acc[g][2] *= a00; acc[g][3] *= a01;
            acc[g + 4][0] *= a10; acc[g + 4][1] *= a11; acc[g + 4][2] *= a10; acc[g + 4][3] *= a11;
          }
        }
        // O^T += V^T P^T: A = V^T (16 dims x 32 tokens per chunk; ldmatrix.trans + byte permutes, token order
        // 2a, 2a+1, 8+2a, 9+2a per 16), B = P^T straight from the score accumulators in the same token order
        const uint32_t pb0 = pk4(s[0][0], s[0][1], s[1][0], s[1][1]);
        const uint32_t pb1 = pk4(s[2][0], s[2][1], s[3][0], s[3][1]);
        const uint32_t pc0 = pk4(s[0][2], s[0][3], s[1][2], s[1][3]);
        const uint32_t pc1 = pk4(s[2][2], s[2][3], s[3][2], s[3][3]);
        const uint32_t vb = sV + (warp * 32 + mi * 8 + sw) * 128;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          uint32_t r0, r1, r2, r3;
          ldsm4t(vb + ((g ^ sw) << 4), r0, r1, r2, r3);
          const uint32_t x0 = prmt(r0, r1, 0x6420u), x1 = prmt(r0, r1, 0x7531u);
          const uint32_t x2 = prmt(r2, r3, 0x6420u), x3 = prmt(r2, r3, 0x7531u);
          if (g < 4) mma8(acc[g], x0, x1, x2, x3, pb0, pb1);
          else mma8(acc[g], x0, x1, x2, x3, pc0, pc1);
        }
        if (last) {
          float lt0 = lrow[0], lt1 = lrow[1];
          lt0 += __shfl_xor_sync(FULLM, lt0, 1);
          lt0 += __shfl_xor_sync(FULLM, lt0, 2);
          lt1 += __shfl_xor_sync(FULLM, lt1, 1);
          lt1 += __shfl_xor_sync(FULLM, lt1, 2);
          if (a4 == 0) {
            sM[warp * 16 + g4] = mrow[0];
            sM[warp * 16 + 8 + g4] = mrow[1];
            sL[warp * 16 + g4] = lt0;
            sL[warp * 16 + 8 + g4] = lt1;
          }
          const int h0 = 2 * a4;
          const int de = 2 * g4;
          const long long slot = (long long)c + iC.u;
          const int row = tid >> 3, d0 = (tid & 7) * 8;
          float4* dst = reinterpret_cast<float4*>(a.part_o + (slot * 16 + row) * 64 + d0);
          // ATT-010: each warp parks its raw accumulators in its own 32 K rows of the stage it just consumed (4 KB = 16 rows x 64 floats,
          // columns XOR-swizzled by the row; nothing else reads those rows any more), one barrier, then every thread merges its 8
          // columns of one row over the four warps with the arithmetic of the serial merge it replaces (v = acc0 f0, then
          // v = fma(acc_w, f_w, v) for w = 1, 2, 3): bitwise the same partial, four barriers fewer.
          __syncwarp();  // the warp's ldmatrix reads of these rows (issued collectively) are complete before any lane overwrites them
          float* mine = reinterpret_cast<float*>(st) + warp * 1024;
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const int hb = (g >> 2) * 8, d = (g & 3) * 16 + de;
            const int r0 = hb + h0, r1 = r0 + 1;
            *reinterpret_cast<float2*>(mine + r0 * 64 + (d ^ (((r0 >> 1) & 3) << 3))) = make_float2(acc[g][0], acc[g][2]);
            *reinterpret_cast<float2*>(mine + r1 * 64 + (d ^ (((r1 >> 1) & 3) << 3))) = make_float2(acc[g][1], acc[g][3]);
          }
          __syncthreads();
          const float M = fmaxf(fmaxf(sM[row], sM[16 + row]), fmaxf(sM[32 + row], sM[48 + row]));
          const float f0 = ex2(sM[row] - M), f1 = ex2(sM[16 + row] - M), f2 = ex2(sM[32 + row] - M), f3 = ex2(sM[48 + row] - M);
          const float* base = reinterpret_cast<const float*>(st) + row * 64 + (d0 ^ (((row >> 1) & 3) << 3));
          const float4 a0 = *reinterpret_cast<const float4*>(base), a1 = *reinterpret_cast<const float4*>(base + 4);
          const float4 b0 = *reinterpret_cast<const float4*>(base + 1024), b1 = *reinterpret_cast<const float4*>(base + 1024 + 4);
          const float4 c0 = *reinterpret_cast<const float4*>(base + 2048), c1 = *reinterpret_cast<const float4*>(base + 2048 + 4);
          const float4 e0 = *reinterpret_cast<const float4*>(base + 3072), e1 = *reinterpret_cast<const float4*>(base + 3072 + 4);
          float4 r0v, r1v;
          r0v.x = fmaf(e0.x, f3, fmaf(c0.x, f2, fmaf(b0.x, f1, a0.x * f0)));
          r0v.y = fmaf(e0.y, f3, fmaf(c0.y, f2, fmaf(b0.y, f1, a0.y * f0)));
          r0v.z = fmaf(e0.z, f3, fmaf(c0.z, f2, fmaf(b0.z, f1, a0.z * f0)));
          r0v.w = fmaf(e0.w, f3, fmaf(c0.w, f2, fmaf(b0.w, f1, a0.w * f0)));
          r1v.x = fmaf(e1.x, f3, fmaf(c1.x, f2, fmaf(b1.x, f1, a1.x * f0)));
          r1v.y = fmaf(e1.y, f3, fmaf(c1.y, f2, fmaf(b1.y, f1, a1.y * f0)));
          r1v.z = fmaf(e1.z, f3, fmaf(c1.z, f2, fmaf(b1.z, f1, a1.z * f0)));
          r1v.w = fmaf(e1.w, f3, fmaf(c1.w, f2, fmaf(b1.w, f1, a1.w * f0)));
          dst[0] = r0v;
          dst[1] = r1v;
          if (tid < 16) {
            const float Mt = fmaxf(fmaxf(sM[tid], sM[16 + tid]), fmaxf(sM[32 + tid], sM[48 + tid]));
            float l = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) l += ex2(sM[w * 16 + tid] - Mt) * sL[w * 16 + tid];
            a.part_ml[slot * 16 + tid] = make_float2(Mt, l);
          }
        }
      }
    }
    adv(iC);
    stg = (stg + 1 == S) ? 0 : stg + 1;
  }
  cpa_wait<0>();
}

// ===================================================================================================================
// Verify blocks (q_len 8) on full layers: FP8 wgmma. Two consumer warpgroups (warps 0-3: the pair's first kv head,
// 4-7: the second), each owning its head's 64 rows (8 positions x 8 q heads) over every token of the tile; all 256
// threads share the cp.async producer work of the ring (as in att_kern).
//   S = Q K^T     wgmma m64n128k32 e4m3 (A = q rows from registers, B = the head's 64 B of each swizzled K row)
//   V -> f16      each thread converts one token's 64 values of its head into a double-buffered swizzled f16 tile
//                 (overlaps the QK MMAs)
//   softmax       FP32 in the accumulator layout (rows lane/4 and lane/4 + 8), causal limit inside the block
//   O += P V      wgmma m64n64k16 f16 (A = P from registers, B = the f16 V tile, MN-major), left in flight into the
//                 next tile
__device__ __forceinline__ uint64_t mdesc(uint32_t saddr, uint32_t sbo) {  // 128B swizzle, LBO unused
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) |
         ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
#define VDHI 0x40000040u  // descriptor high word: SBO 1024 B, 128B swizzle
// ATT-041: a coherent load (no .nc) of q8, which the PDL predecessor (the Triton prologue) writes. ptxas treats ld.global.nc as a read of
// immutable data and may schedule it above griddepcontrol.wait; the consumer would then read the previous call's q rows.
__device__ __forceinline__ uint32_t ldg32(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> o0; bytes 2,3 -> o1)
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& o0, uint32_t& o1) {
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(o0), "=r"(o1) : "r"(w));
}
__device__ __forceinline__ uint32_t h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void wg_qk(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
                                      int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, {%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
      : "memory");
}
// B = V_h as f16 [tokens][64 dims] (MN-major, transposed)
__device__ __forceinline__ void wg_pv(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
                                      int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
      : "memory");
}

// Warp-specialized verify kernel: warpgroup 0 = producer (cp.async into a ring of S stages, completion tracked per
// stage by an mbarrier; page-table entries through its own cp.async ring PF = S tiles ahead), warpgroups 1, 2 =
// consumers for the pair's two kv heads (as att_ver), synchronized only through the full/empty mbarriers.
// ATT-014: GC > 0 compiles the prologue for the fixed geometry (tp8, page 1, B <= 32, grid GC; the host checks it), FL picks the flow: 1 = v12's
// skeleton with cheaper arithmetic, 2 = one barrier + shuffle scan. The producer and consumer code is the same text in every instance and
// receives the same run-time values (nps, span, it0, sLen, sQks).
// ATT-018: NP selects the producer: false = ATT-001's, true = a producer warp that owns a contiguous block of 32 rows and loads its block's
// page-table entries as one contiguous 128 B line (the fixed-geometry instance only: the other geometries keep ATT-001's).
// PADL (ATT-034): a block of Lr = a.Lr in 2..7 tokens in the 8-token layout (q8 rows b * Lr + j, partial rows 16 j + head): the q of a
// token >= Lr is zero, and the causal base of the softmax mask is len - Lr. The PDL wait (dep_ok) and the mask-free run (c_end) keep the
// 8-token bounds: they only ever fire earlier / less often than the real block needs.
// ATT-048: the folded full-layer prologue, bitwise the Triton prologue (_prologue_kernel, Triton 3.8 PTX): fp32 division as div.full.f32,
// rsqrt.approx.ftz.f32, and per head row (Triton lane l: columns 2l, 2l + 1) the sum of squares s = fma(x, x, shfl.bfly(x * x, 16)), then
// s += shfl.bfly(s, 8 / 4 / 2 / 1); __fmul_rn / __fmaf_rn / __fadd_rn keep every rounding (no contraction, no reassociation)
__device__ __forceinline__ float a48_divf(float x, float y) {
  float r;
  asm("div.full.f32 %0, %1, %2;\n" : "=f"(r) : "f"(x), "f"(y));
  return r;
}
__device__ __forceinline__ float a48_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float a48_sumsq(float x) {  // one column parity of a head row, Triton's warp layout (lane l)
  float s = __fmaf_rn(x, x, __shfl_xor_sync(FULLM, __fmul_rn(x, x), 16));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 8));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 4));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 2));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 1));
  return s;
}
__device__ __forceinline__ float a48_rms(float e, float o) {  // the RMSNorm factor of this lane's columns (Triton lane = lane)
  return a48_rsqrt(__fadd_rn(a48_divf(__fadd_rn(a48_sumsq(e), a48_sumsq(o)), 64.f), 1e-5f));
}
__device__ __forceinline__ float a48_bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float a48_bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint16_t a48_e4m3x2(float lo, float hi) {  // lo -> byte 0, hi -> byte 1
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// a coherent load of the call's inputs (never .nc: plain loads stay below any barrier or wait they follow)
__device__ __forceinline__ uint32_t a48_ld32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint2 a48_ld64(const void* p) {
  uint2 v;
  asm volatile("ld.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ long long a48_ld64s(const void* p) {
  long long v;
  asm volatile("ld.global.b64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void a48_cpa8(uint32_t d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(s) : "memory");
}

template <int S, bool P1, int GC = 0, int FL = 0, bool NP = false, bool PADL = false>
__global__ void __launch_bounds__(384, 1) att_verws(const AttArgs a) {
  constexpr int L_ = 8, PF = S;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  uint8_t* sKV = smem;                                     // S x [K 16 KB | V 16 KB]
  uint8_t* sVh = smem + S * 32768;                         // [2 heads][2 buffers][128 tokens][128 B] f16
  int* sIdx = reinterpret_cast<int*>(sVh + 65536);         // PF x [16 row groups][8]
  const uint32_t barF = su32(sIdx + PF * ATT_TN), barE = barF + 8 * S;
  int* sLen = sIdx + PF * ATT_TN + 4 * S;
  int* sPre = sLen + a.B;
  float* sQks = reinterpret_cast<float*>(sPre + a.B + 1);  // the score scale, re-read inside each exp turn
  // ATT-025: the fixed-geometry instance (B <= 32) keeps 8 KB of redo scratch per consumer warp behind the last word (host: +65552 B)
  const uint32_t redo_base = GC > 0 ? ((su32(sQks + 1) + 15u) & ~15u) : 0u;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  gdc_launch();
  const int nps = a.nps, npm = (1 << nps) - 1;
  const int c = blockIdx.x;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  if constexpr (FL == 1) {
    const long long c64 = (long long)c;
    asm volatile("" ::"l"(c64));  // one sign extension of c in the dominating block, as v12's prologue computes it before the consumer
  }
  if constexpr (FL == 2) {
    // Lane i of EVERY warp loads request i's length: the scan, the total, this CTA's share [lo, hi) of the concatenated ranges and its first
    // (request, offset) come from shuffles and one ballot (fx_range, as att_kern) -- no sPre round trip, no second barrier and, when the
    // batch is long enough for the whole grid (the common case), no run-time division. The score scale and the mbarrier inits run in the
    // shadow of the length load.
    const int v = (lane < a.B) ? a.seq[lane] : 0;
    if (tid == 0) *sQks = a.qk_scale * a.ks[0];
    if (tid == 0) {
      for (int s = 0; s < S; ++s) {
        mbar_init(barF + 8 * s, 128);
        mbar_init(barE + 8 * s, 8);
      }
    }
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();  // sLen and the mbarrier inits
  } else {
    for (int i = tid; i < a.B; i += 384) sLen[i] = a.seq[i];
    if (tid == 0) *sQks = a.qk_scale * a.ks[0];
    if (tid == 0) {
      for (int s = 0; s < S; ++s) {
        mbar_init(barF + 8 * s, 128);
        mbar_init(barE + 8 * s, 8);
      }
    }
    __syncthreads();
    if (warp == 0) {
      if constexpr (FL == 1) {
        // inclusive prefix of the (<= 32) lengths by broadcast loads: no shuffles, so no out-of-line collective stubs
        uint32_t acc = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) acc += (j <= lane && j < a.B) ? (uint32_t)sLen[j] : 0u;
        if (lane < a.B) sPre[lane + 1] = (int)acc;
        if (lane == 0) sPre[0] = 0;
      } else {
        int carry = 0;
        for (int base = 0; base < a.B; base += 32) {
          int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(FULLM, v, o);
            if (lane >= o) v += n;
          }
          if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
          carry += __shfl_sync(FULLM, v, 31);
        }
        if (lane == 0) sPre[0] = 0;
      }
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    if constexpr (FL == 1) {
      // constant-divisor shares when the batch fills the grid (T >= GC * min_tok, the common case), run-time divisors otherwise; one
      // request per unit (Hkv 2), so the request holding lo is the number of lanes whose exclusive prefix is <= lo, and its offset needs
      // no division
      long long lo, hi;
      if (__builtin_expect(T >= (long long)GC * a.min_tok, 1)) {
        lo = (long long)c * T / GC;
        hi = (long long)(c + 1) * T / GC;
      } else {
        const long long G = max(1ll, T / a.min_tok);
        if ((long long)c >= G) return;
        lo = (long long)c * T / G;
        hi = (long long)(c + 1) * T / G;
      }
      const bool inrange = lane >= 1 && lane < a.B && (long long)sPre[lane] <= lo;
      const int bl = __popc(ballot_imm(inrange));
      span_v = (int)(hi - lo);
      it0_v.u = bl;
      it0_v.t = (int)(lo - (long long)sPre[bl]);
      asm volatile("" : "+r"(span_v), "+r"(it0_v.u), "+r"(it0_v.t));  // no value-range facts about the interface values
      span_v = opaque_trunc((long long)span_v);
    } else {
      const long long gl = T / a.min_tok;
      const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
      if (c >= G) return;
      const long long lo = (long long)c * T / G;
      span_v = (int)((long long)(c + 1) * T / G - lo);
      int bl = 0, bh = a.B;
      while (bh - bl > 1) {
        const int md = (bl + bh) >> 1;
        if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
      }
      const long long off = lo - ((long long)sPre[bl] << nps);
      const int len0 = sLen[bl];
      const int p0 = (int)(off / len0);
      it0_v.u = (bl << nps) + p0;
      it0_v.t = (int)(off - (long long)p0 * len0);
      it0_v.x = 0;
    }
  }
  const int span = span_v;
  const It it0 = it0_v;
  auto cnt_of = [&](const It& it) -> int {
    const int len = sLen[it.u >> nps];
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = sLen[it.u >> nps];
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };

  // griddepcontrol.wait (the prologue's q rows and new cache rows complete and visible) is deferred: the producer
  // streams older rows while the prologue still runs and waits only before the first tile holding new rows; the
  // consumers wait before their first q load
  if (warp < 4) {
    // ------------------------------------------------------------------------------------------------ producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if constexpr (!NP) {
      bool dep_ok = false;
      const int ch = tid & 7, r0 = tid >> 3;  // rows r0 + 16 j of every tile, 16 B chunk ch
      const uint32_t dst0 = su32(sKV) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      auto issue_idx = [&](const It& it, int slot) {  // this thread loads row r0 + 16 ch's entry for its row group
        if (it.x < span) {
          const int n = cnt_of(it), row = r0 + 16 * ch;
          if (row < n) {
            const int tt = it.t + row;
            cpa4(su32(sIdx + slot * ATT_TN + r0 * 8 + ch),
                 a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page));
          }
        }
      };
      It iI = it0, iD = it0;
#pragma unroll 1
      for (int p = 0; p < PF; ++p) {
        issue_idx(iI, p);
        adv(iI);
        cpa_commit();
      }
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; iD.x < span; ++g) {
        cpa_wait<PF - 1>();  // the entries of tile g (group g) have landed
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        {
          const int n = cnt_of(iD);
          if (!dep_ok && iD.t + n > sLen[iD.u >> nps] - L_) {  // this tile holds the block's new rows
            gdc_wait();
            dep_ok = true;
          }
          const int pr = iD.u & npm;
          const uint8_t* kb = a.kc + pr * 128 + ch * 16;
          const uint8_t* vb = a.vc + pr * 128 + ch * 16;
          const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + r0 * 8);
          const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + r0 * 8 + 4);
          const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
          const uint32_t d0 = dst0 + stg * 32768;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int i = r0 + 16 * j;
            const bool ok = i < n;
            const int e = ok ? ea[j] : 0;
            const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((iD.t + i) % a.page)) * (uint32_t)a.rowstride;
            cpa16s(d0 + j * 2048, kb + off, ok ? 16 : 0);
            cpa16s(d0 + j * 2048 + 16384, vb + off, ok ? 16 : 0);
          }
        }
        cpa_arrive(barF + 8 * stg);
        adv(iD);
        __syncwarp();  // every lane of the row group read this slot before it is refilled
        issue_idx(iI, slot);
        adv(iI);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
    } else {
      bool dep_ok = false;
      // ATT-018: producer warp w owns the rows 32 w + rr + 4 j of every tile (rr = lane / 8 the row group, j = 0 .. 7; 16 B chunk ch = lane % 8
      // of each row). Its 32 lanes load the warp's 32 page-table entries as ONE contiguous 128 B line (lane l: entry 32 w + l, written at word
      // 8 (l & 3) + l / 4 of the warp's 32-word block, which makes the 8 entries of each row group consecutive: two LDS.128, the 4 B writes
      // are bank-conflict free) -- 4 line requests per tile instead of 16, and no thread reads an entry another warp loaded. A full tile
      // (the common case) takes a copy path without predicates and zero fill.
      const int ch = tid & 7, rr = (tid >> 3) & 3;
      const int rb = 32 * warp + rr;  // the thread's row j = 0; row j is rb + 4 j, whose smem swizzle key (row & 7) is rr for even j, rr ^ 4 for odd j
      const uint32_t dE = su32(sKV) + rb * 128 + ((ch ^ rr) << 4);
      const uint32_t dO = su32(sKV) + rb * 128 + ((ch ^ rr ^ 4) << 4);
      const int ewb = (4 * warp + rr) * 8;                                  // the thread's 8 entries in a ring slot
      const int pdst = (4 * warp + (lane & 3)) * 8 + (lane >> 2);          // where this lane's entry goes
      auto issue_idx = [&](const It& it, int slot) {  // this lane loads entry 32 w + lane of the tile
        if (it.x < span) {
          const int n = cnt_of(it), row = 32 * warp + lane;
          if (row < n) {
            const int tt = it.t + row;
            cpa4(su32(sIdx + slot * ATT_TN + pdst),
                 a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page));
          }
        }
      };
      It iI = it0, iD = it0;
#pragma unroll 1
      for (int p = 0; p < PF; ++p) {
        issue_idx(iI, p);
        adv(iI);
        cpa_commit();
      }
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; iD.x < span; ++g) {
        cpa_wait<PF - 1>();  // the entries of tile g (group g) have landed
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        {
          const int n = cnt_of(iD);
          if (!dep_ok && iD.t + n > sLen[iD.u >> nps] - L_) {  // this tile holds the block's new rows
            gdc_wait();
            dep_ok = true;
          }
          const int pr = iD.u & npm;
          const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + ewb);
          const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + ewb + 4);
          const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
          const uint32_t dEc = dE + stg * 32768, dOc = dO + stg * 32768;
          auto copy_checked = [&]() {  // any tile: rows >= n are zero-filled, page sizes above 1 index inside the page
            const uint8_t* kb = a.kc + pr * 128 + ch * 16;
            const uint8_t* vb = a.vc + pr * 128 + ch * 16;
            const int nrel = n - rb;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const bool ok = 4 * j < nrel;
              const int e = ok ? ea[j] : 0;
              const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((iD.t + rb + 4 * j) % a.page)) * (uint32_t)a.rowstride;
              const uint32_t d = ((j & 1) ? dOc : dEc) + j * 512;
              cpa16s(d, kb + off, ok ? 16 : 0);
              cpa16s(d + 16384, vb + off, ok ? 16 : 0);
            }
          };
          if constexpr (P1) {
            if (n == ATT_TN) {  // a full tile: every row valid, 32-bit offsets
              const uint32_t cofs = (uint32_t)(pr * 128 + ch * 16);
              const uint64_t kb64 = (uint64_t)a.kc + cofs, vb64 = (uint64_t)a.vc + cofs;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const uint32_t off = (uint32_t)ea[j] * (uint32_t)a.rowstride;
                const uint32_t d = ((j & 1) ? dOc : dEc) + j * 512;
                cpa16(d, reinterpret_cast<const void*>(kb64 + off));
                cpa16(d + 16384, reinterpret_cast<const void*>(vb64 + off));
              }
            } else {
              copy_checked();
            }
          } else {
            copy_checked();
          }
        }
        cpa_arrive(barF + 8 * stg);
        adv(iD);
        __syncwarp();  // every lane that reads this slot's entries has read them before it is refilled
        issue_idx(iI, slot);
        adv(iI);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
    }
    cpa_wait<0>();

    // AD-011: re-touch completed segment slabs after this CTA's stream.
    if constexpr (GC > 0) {
      int uu = it0.u, rem = span, off = it0.t;
      while (rem > sLen[uu >> nps] - off) {
        rem -= sLen[uu >> nps] - off;
        ++uu; off = 0;
      }
      for (int u = it0.u; u < uu; ++u) {
        const long long sl = (long long)c + u;
        for (int line = tid; line < 256; line += 128) {
          const void* p = a.part_o + sl * 8192 + line * 32;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
        }
        if (tid < 8) {
          const void* p = a.part_ml + sl * 128 + tid * 16;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
        }
      }
    }
    return;
  }

  // -------------------------------------------------------------------------------------------------- consumers
  // Steady steps (counted down from each prepare): QK(i+1) and the first chunk of PV(i) are issued back to back, then
  // softmax(i+1) runs on the MUFU/FMA pipes while the rest of PV(i) runs on the tensor cores (P alternates between two
  // register sets and the f16 V tile between two buffers, both fixed by the step's parity). The two warpgroups take
  // turns through named barriers 3/4: on odd steps each one's exps run alone inside its turn (the PV chunks issued
  // just before it), on even steps the exps and PV chunks run outside an empty turn that keeps the warpgroups in order. Boundary steps (a partial or masked tile,
  // a segment's last tile) drain PV, flush at a segment end and prepare the next tile from scratch.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const float qks = a.qk_scale * a.ks[0];
  gdc_wait();  // before the first q load
  const int h = __shfl_sync(FULLM, (warp >> 2) - 1, 0);  // warp-uniform to the compiler (descriptors in uniform regs)
  const int wq = warp & 3, g4 = lane >> 2, a4 = lane & 3;
  uint32_t qa[8];
  float s[64], o[32];
  uint32_t pa[32], pb[32];
#pragma unroll
  for (int k = 0; k < 8; ++k) qa[k] = 0u;
#pragma unroll
  for (int k = 0; k < 64; ++k) s[k] = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) { o[k] = 0.f; pa[k] = 0u; pb[k] = 0u; }
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f;
  const int vt = wq * 32 + lane, vsw = vt & 7;
  uint32_t lofs[4], sofs[8];
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) lofs[cc] = 16384 + vt * 128 + (((4 * h + cc) ^ vsw) << 4);
#pragma unroll
  for (int cc = 0; cc < 8; ++cc) sofs[cc] = vt * 128 + ((cc ^ vsw) << 4);
  const uint32_t sVh0 = su32(sVh + h * 32768);
  // descriptor low words (start address >> 4, LBO field 1): + stage * 2048 / + V buffer * 1024 + k-step * 128
  const uint32_t qd_lo = ((su32(sKV) + 64 * h) >> 4) | 0x10000u, pd_lo = (sVh0 >> 4) | 0x10000u;

  // tile state: the consumer's position, its stage and the mbarrier parity
  It iC = it0;
  int stg = 0, ph = 0;
  auto stage_next = [&]() { if (++stg == S) { stg = 0; ph ^= 1; } };
  // QK of the tile at iC (stage stg): optional q reload, then issue
  auto load_q = [&]() {
    const int b = iC.u >> nps, pr = iC.u & npm;
    if constexpr (PADL) {  // tokens 2 wq, 2 wq + 1 of the block; a token >= Lr has no q row: zero (the address is clamped, the load kept legal)
      const bool v0 = 2 * wq < a.Lr, v1 = 2 * wq + 1 < a.Lr;
      const uint8_t* q0 = a.q8 + (((long long)b * a.Lr + min(2 * wq, a.Lr - 1)) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint8_t* q1 = a.q8 + (((long long)b * a.Lr + min(2 * wq + 1, a.Lr - 1)) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint32_t x0 = ldg32(q0), x1 = ldg32(q1), x2 = ldg32(q0 + 16), x3 = ldg32(q1 + 16);
      const uint32_t x4 = ldg32(q0 + 32), x5 = ldg32(q1 + 32), x6 = ldg32(q0 + 48), x7 = ldg32(q1 + 48);
      qa[0] = v0 ? x0 : 0u;
      qa[1] = v1 ? x1 : 0u;
      qa[2] = v0 ? x2 : 0u;
      qa[3] = v1 ? x3 : 0u;
      qa[4] = v0 ? x4 : 0u;
      qa[5] = v1 ? x5 : 0u;
      qa[6] = v0 ? x6 : 0u;
      qa[7] = v1 ? x7 : 0u;
    } else {
      const uint8_t* q0 = a.q8 + (((long long)b * L_ + 2 * wq) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint8_t* q1 = q0 + (long long)a.Hq * 64;
      qa[0] = ldg32(q0);
      qa[1] = ldg32(q1);
      qa[2] = ldg32(q0 + 16);
      qa[3] = ldg32(q1 + 16);
      qa[4] = ldg32(q0 + 32);
      qa[5] = ldg32(q1 + 32);
      qa[6] = ldg32(q0 + 48);
      qa[7] = ldg32(q1 + 48);
    }
  };
  bool q_pre = false;  // the first tile's q rows were loaded right after griddepcontrol.wait
  // V bytes of the next step's tile, loaded at the end of the previous overlapped step so the LDS latency hides under
  // its wgmma wait and the bookkeeping (a wgmma.fence waits for every outstanding load of the warp)
  uint32_t wv[16];
  auto qk_issue = [&](bool first) {
    if (first && !q_pre) load_q();
    q_pre = false;
    const uint32_t dlo = qd_lo + stg * 2048;
    wgmma_fence();
    wg_qk(s, qa[0], qa[1], qa[2], qa[3], ((uint64_t)VDHI << 32) | dlo, 0);
    wg_qk(s, qa[4], qa[5], qa[6], qa[7], ((uint64_t)VDHI << 32) | (dlo + 2), 1);
    wgmma_commit();
  };
  // this thread's token of the stage's V half -> f16 buffer vb
  auto vload = [&](uint32_t (&w)[16], int sg) {
    const uint32_t sK = su32(sKV + sg * 32768);
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3]) : "r"(sK + lofs[cc])
                   : "memory");
  };
  auto vstore = [&](const uint32_t (&w)[16], int vb) {
    const uint32_t hb = sVh0 + vb * 16384;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      uint32_t f0, f1, f2, f3, f4, f5, f6, f7;
      cvt4(w[4 * cc], f0, f1);
      cvt4(w[4 * cc + 1], f2, f3);
      cvt4(w[4 * cc + 2], f4, f5);
      cvt4(w[4 * cc + 3], f6, f7);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(hb + sofs[2 * cc]), "r"(f0), "r"(f1), "r"(f2),
                   "r"(f3) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(hb + sofs[2 * cc + 1]), "r"(f4), "r"(f5),
                   "r"(f6), "r"(f7) : "memory");
    }
    // (made visible to the tensor cores by the fence before the PV barrier)
  };
  auto vconvert = [&](int vb) {
    uint32_t w[16];
    vload(w, stg);
    vstore(w, vb);
  };
  auto release = [&]() {
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * stg);
  };
  // mask + online softmax of S (tile at iC) into the P registers P; sets al0/al1 and updates m, l
  auto softmax = [&](uint32_t (&P)[32], auto masked) {
    const int n = cnt_of(iC);
    const int lenC = sLen[iC.u >> nps];
    const int pnew = lenC - (PADL ? a.Lr : L_) - iC.t;
    if (decltype(masked)::value && (n < ATT_TN || pnew + 1 < ATT_TN)) {
      const int lim0 = min(n, pnew + 2 * wq + 1), lim1 = min(n, pnew + 2 * wq + 2);
#pragma unroll
      for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = 8 * j + 2 * a4 + e;
          if (tok >= lim0) s[4 * j + e] = -INFINITY;
          if (tok >= lim1) s[4 * j + 2 + e] = -INFINITY;
        }
    }
    float t0[16], t1[16];  // balanced max trees (depth 5)
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      t0[j] = fmaxf(s[4 * j], s[4 * j + 1]);
      t1[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { t0[j] = fmaxf(t0[j], t0[j + 8]); t1[j] = fmaxf(t1[j], t1[j + 8]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { t0[j] = fmaxf(t0[j], t0[j + 4]); t1[j] = fmaxf(t1[j], t1[j + 4]); }
#pragma unroll
    for (int j = 0; j < 2; ++j) { t0[j] = fmaxf(t0[j], t0[j + 2]); t1[j] = fmaxf(t1[j], t1[j + 2]); }
    t0[0] = fmaxf(t0[0], t0[1]);
    t1[0] = fmaxf(t1[0], t1[1]);
    float mx0 = t0[0], mx1 = t1[0];
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
    const float mn0 = fmaxf(m0, fmaf(mx0, qks, ATT017_V_MARGP)), mn1 = fmaxf(m1, fmaf(mx1, qks, ATT017_V_MARGP));
    al0 = ex2(m0 - mn0);
    al1 = ex2(m1 - mn1);
    m0 = mn0;
    m1 = mn1;
    float fs0 = 0.f, fs1 = 0.f;  // FP32 row sums of the FP32 exps (P itself is packed to f16 for the MMA)
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const float e0 = ex2(fmaf(s[8 * kk + 0], qks, -mn0)), e1 = ex2(fmaf(s[8 * kk + 1], qks, -mn0));
      const float e2 = ex2(fmaf(s[8 * kk + 2], qks, -mn1)), e3 = ex2(fmaf(s[8 * kk + 3], qks, -mn1));
      const float e4 = ex2(fmaf(s[8 * kk + 4], qks, -mn0)), e5 = ex2(fmaf(s[8 * kk + 5], qks, -mn0));
      const float e6 = ex2(fmaf(s[8 * kk + 6], qks, -mn1)), e7 = ex2(fmaf(s[8 * kk + 7], qks, -mn1));
      P[4 * kk + 0] = h2(e0, e1);
      P[4 * kk + 1] = h2(e2, e3);
      P[4 * kk + 2] = h2(e4, e5);
      P[4 * kk + 3] = h2(e6, e7);
      fs0 += (e0 + e1) + (e4 + e5);
      fs1 += (e2 + e3) + (e6 + e7);
    }
    l0 = l0 * al0 + fs0;
    l1 = l1 * al1 + fs1;
  };
  // the mask-free softmax in pieces, so the overlapped path can issue its PV MMAs in small chunks between them
  // (a back-to-back burst of 8 wgmmas blocks the issuing warp until the tensor cores have drained most of it)
  float ofs0 = 0.f, ofs1 = 0.f;  // FP32 row sums (as FA3)
  float omn0 = 0.f, omn1 = 0.f;
  // speculative exps against the lagged running max (r19-fable-verify): no max tree ahead of the MUFU work; a guard on
  // the FP32 row sums afterwards (a thread's partial sum above 60000: some P could leave f16's range) falls back to the
  // exact (lazy-threshold) max and redoes the exps. ATT-017: wherever an exact path sets the reference it adds a margin of
  // 6 (log2) -- a power-of-two scale -- so the fall-backs stay rare for peaky (N(0,1)) keys too
  auto spec_begin = [&]() {
    omn0 = m0;
    omn1 = m1;
    al0 = 1.f;
    al1 = 1.f;
    ofs0 = 0.f;
    ofs1 = 0.f;
  };
  // the overlapped path's exps with the FFMAs hoisted out of the exp turn: s <- x = s qks - m (lagged max) in place
  // before the turn; inside it only ex2, the f16 packs and the FP32 row sums
  auto pre_x = [&](float sc) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      s[4 * j] = fmaf(s[4 * j], sc, -omn0);
      s[4 * j + 1] = fmaf(s[4 * j + 1], sc, -omn0);
      s[4 * j + 2] = fmaf(s[4 * j + 2], sc, -omn1);
      s[4 * j + 3] = fmaf(s[4 * j + 3], sc, -omn1);
    }
  };
  // the score scale read from shared memory after the turn barrier: every FFMA and exp of the turn depends on this
  // load, which cannot move above the barrier (the same value as qks, so the numerics are unchanged)
  auto turn_scale = [&]() -> float {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(su32(sQks)) : "memory");
    return v;
  };
  auto sexp_x = [&](uint32_t (&P)[32], auto kc) {
    constexpr int kk = decltype(kc)::value;
    const float e0 = ex2(s[8 * kk + 0]), e1 = ex2(s[8 * kk + 1]), e2 = ex2(s[8 * kk + 2]), e3 = ex2(s[8 * kk + 3]);
    const float e4 = ex2(s[8 * kk + 4]), e5 = ex2(s[8 * kk + 5]), e6 = ex2(s[8 * kk + 6]), e7 = ex2(s[8 * kk + 7]);
    P[4 * kk + 0] = h2(e0, e1);
    P[4 * kk + 1] = h2(e2, e3);
    P[4 * kk + 2] = h2(e4, e5);
    P[4 * kk + 3] = h2(e6, e7);
    if (kk == 0) {  // the sums start at +0 and every piece is >= +0 or NaN, so 0 + x == x bitwise: assign
      ofs0 = (e0 + e1) + (e4 + e5);
      ofs1 = (e2 + e3) + (e6 + e7);
    } else {
      ofs0 += (e0 + e1) + (e4 + e5);
      ofs1 += (e2 + e3) + (e6 + e7);
    }
  };
  // guard (a row partial sum > 60000 or inf / NaN anywhere in the warp): the exact row max of x, lazy threshold 10, shift x
  // (and the margin), redo
  auto guard_x = [&](uint32_t (&P)[32]) {
    if (__any_sync(FULLM, !(ofs0 <= ATT017_V_GTHR) || !(ofs1 <= ATT017_V_GTHR))) {
      if constexpr (GC > 0) {
        // ATT-025: the rare redo on a shared-memory copy of the scores (8 KB per consumer warp, [j][lane] float4: conflict-free), as ROLLED
        // loops: no local memory and no unrolled copy in either steady step. The same operations in the same order as the unrolled redo
        // (bitwise equal); the K tile is already released at this point, so the staged copy of the scores is the only source.
        const uint32_t rb = redo_base + (uint32_t)(warp - 4) * 8192u + (uint32_t)lane * 16u;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + j * 512), "f"(s[4 * j]), "f"(s[4 * j + 1]),
                       "f"(s[4 * j + 2]), "f"(s[4 * j + 3]) : "memory");
        float mx0, mx1;
        {
          float4 v;
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rb) : "memory");
          mx0 = fmaxf(v.x, v.y);
          mx1 = fmaxf(v.z, v.w);
        }
#pragma unroll 1
        for (int j = 1; j < 16; ++j) {
          float4 v;
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rb + j * 512) : "memory");
          mx0 = fmaxf(mx0, fmaxf(v.x, v.y));
          mx1 = fmaxf(mx1, fmaxf(v.z, v.w));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
        const float d0 = (mx0 > ATT017_V_LAZY) ? mx0 + ATT017_V_MARGR : 0.f, d1 = (mx1 > ATT017_V_LAZY) ? mx1 + ATT017_V_MARGR : 0.f;  // the running max moves by d
        al0 = ex2(-d0);
        al1 = ex2(-d1);
        m0 += d0;
        m1 += d1;
        omn0 = m0;
        omn1 = m1;
        float f0 = 0.f, f1 = 0.f;
#pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
          float4 a, b;
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "r"(rb + 2 * kk * 512) : "memory");
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "r"(rb + (2 * kk + 1) * 512) : "memory");
          const float e0 = ex2(a.x - d0), e1 = ex2(a.y - d0), e2 = ex2(a.z - d1), e3 = ex2(a.w - d1);
          const float e4 = ex2(b.x - d0), e5 = ex2(b.y - d0), e6 = ex2(b.z - d1), e7 = ex2(b.w - d1);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + 2 * kk * 512), "r"(h2(e0, e1)), "r"(h2(e2, e3)),
                       "r"(h2(e4, e5)), "r"(h2(e6, e7)) : "memory");
          f0 += (e0 + e1) + (e4 + e5);  // the sums start at +0 and every piece is >= +0 or NaN, so 0 + x == x bitwise
          f1 += (e2 + e3) + (e6 + e7);
        }
        ofs0 = f0;
        ofs1 = f1;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(P[4 * kk]), "=r"(P[4 * kk + 1]), "=r"(P[4 * kk + 2]), "=r"(P[4 * kk + 3])
                       : "r"(rb + 2 * kk * 512) : "memory");
        // the running max moved: wait for this tile's PV (O then holds every earlier tile), rescale O now
        wgmma_wait0();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
        }
      } else {
      using std::integral_constant;
      float t0[16], t1[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        t0[j] = fmaxf(s[4 * j], s[4 * j + 1]);
        t1[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) { t0[j] = fmaxf(t0[j], t0[j + 8]); t1[j] = fmaxf(t1[j], t1[j + 8]); }
#pragma unroll
      for (int j = 0; j < 4; ++j) { t0[j] = fmaxf(t0[j], t0[j + 4]); t1[j] = fmaxf(t1[j], t1[j + 4]); }
#pragma unroll
      for (int j = 0; j < 2; ++j) { t0[j] = fmaxf(t0[j], t0[j + 2]); t1[j] = fmaxf(t1[j], t1[j + 2]); }
      float mx0 = fmaxf(t0[0], t0[1]), mx1 = fmaxf(t1[0], t1[1]);
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
      const float d0 = (mx0 > ATT017_V_LAZY) ? mx0 + ATT017_V_MARGR : 0.f, d1 = (mx1 > ATT017_V_LAZY) ? mx1 + ATT017_V_MARGR : 0.f;  // the running max moves by d
      al0 = ex2(-d0);
      al1 = ex2(-d1);
      m0 += d0;
      m1 += d1;
      omn0 = m0;
      omn1 = m1;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        s[4 * j] -= d0;
        s[4 * j + 1] -= d0;
        s[4 * j + 2] -= d1;
        s[4 * j + 3] -= d1;
      }
      ofs0 = 0.f;
      ofs1 = 0.f;
      sexp_x(P, integral_constant<int, 0>{});
      sexp_x(P, integral_constant<int, 1>{});
      sexp_x(P, integral_constant<int, 2>{});
      sexp_x(P, integral_constant<int, 3>{});
      sexp_x(P, integral_constant<int, 4>{});
      sexp_x(P, integral_constant<int, 5>{});
      sexp_x(P, integral_constant<int, 6>{});
      sexp_x(P, integral_constant<int, 7>{});
      // the running max moved: wait for this tile's PV (O then holds every earlier tile), rescale O now
      wgmma_wait0();
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
      }
      }
    }
    l0 = l0 * al0 + ofs0;
    l1 = l1 * al1 + ofs1;
  };
  // two PV k-steps (tokens 16 k0 .. 16 k0 + 31) of the f16 V tile at plo, committed as one group
  auto pv_chunk = [&](uint32_t (&X)[32], uint32_t plo, auto kc) {
    constexpr int k0 = decltype(kc)::value;
    wgmma_fence();  // explicit (a compiler-inserted one inside the divergent overlap branch serializes the wgmmas)
    wg_pv(o, X[4 * k0], X[4 * k0 + 1], X[4 * k0 + 2], X[4 * k0 + 3], ((uint64_t)VDHI << 32) | (plo + k0 * 128), 1);
    wg_pv(o, X[4 * k0 + 4], X[4 * k0 + 5], X[4 * k0 + 6], X[4 * k0 + 7], ((uint64_t)VDHI << 32) | (plo + k0 * 128 + 128), 1);
    wgmma_commit();
  };
  // prepare the tile at iC from scratch into V buffer VB: wait, QK, V convert, S, release, softmax into P. Then the
  // length of the steady run that follows (nst overlapped steps: their current and next tiles are full, mask-free and
  // in this segment), the run's first V bytes, and iC moved to the run's end (the boundary step's current tile).
  // c_end: tiles starting at t with t + 128 <= c_end are full, mask-free and in the current segment
  int c_end = 0, nst = 0;
  auto prepare = [&](uint32_t (&P)[32], auto vbc) {
    constexpr int VB = decltype(vbc)::value;
    {
      const int len = sLen[iC.u >> nps];
      c_end = min(min(len, iC.t + (span - iC.x)), len - L_ + 1);
    }
    mbar_wait(barF + 8 * stg, ph);
    fence_async_smem();
    qk_issue((iC.x == 0) || (iC.t == 0));
    vconvert(VB);
    wgmma_wait0();
    release();
    softmax(P, std::true_type{});
    // O is complete here (every earlier PV was waited for): apply this tile's al right away (O = 0 on a segment's
    // first tile, where any finite al keeps it 0)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
    }
    nst = max(0, (c_end - iC.t - ATT_TN) >> 7);
    if (nst > 0) {  // the run's first step converts the next tile's V: its bytes now
      int s1 = stg + 1, p1 = ph;
      if (s1 == S) { s1 = 0; p1 ^= 1; }
      mbar_wait(barF + 8 * s1, p1);
      vload(wv, s1);
    }
    iC.t += nst * ATT_TN;
    iC.x += nst * ATT_TN;
  };
  auto flush = [&]() {
    float lt0 = l0, lt1 = l1;
    lt0 += __shfl_xor_sync(FULLM, lt0, 1);
    lt0 += __shfl_xor_sync(FULLM, lt0, 2);
    lt1 += __shfl_xor_sync(FULLM, lt1, 1);
    lt1 += __shfl_xor_sync(FULLM, lt1, 2);
    const long long slot = (long long)c + iC.u;
    float* po = a.part_o + slot * (128 * 64);
    const int R0 = 32 * wq + 8 * h + g4, R1 = R0 + 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = 8 * j + 2 * a4;
      *reinterpret_cast<float2*>(po + R0 * 64 + d) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(po + R1 * 64 + d) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    if (a4 == 0) {
      a.part_ml[slot * 128 + R0] = make_float2(m0, lt0);
      a.part_ml[slot * 128 + R1] = make_float2(m1, lt1);
    }
    m0 = m1 = -1e30f;
    l0 = l1 = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) o[k] = 0.f;
  };
  // steady step (nst > 0): PV of the current tile (P in X, f16 V buffer VC) in chunks, overlapped with the next
  // tile's QK and its softmax into Y (V converted into buffer 1 - VC). No tile bookkeeping: the run was counted.
  auto step_s = [&](uint32_t (&X)[32], uint32_t (&Y)[32], auto vcc) {
    using std::integral_constant;
    constexpr int VC = decltype(vcc)::value;
    int stg_n = stg + 1, ph_n = ph;  // the next tile's stage
    if (stg_n == S) { stg_n = 0; ph_n ^= 1; }
    fence_async_smem();     // the next tile's cp.async data and this thread's f16 V rows (a step earlier) -> async proxy
    named_bar(1 + h, 128);  // every thread of the warpgroup has written and fenced its row
    const uint32_t plo = pd_lo + VC * 1024;
    {
      const uint32_t dlo = qd_lo + stg_n * 2048;
      wgmma_fence();
      wg_qk(s, qa[0], qa[1], qa[2], qa[3], ((uint64_t)VDHI << 32) | dlo, 0);
      wg_qk(s, qa[4], qa[5], qa[6], qa[7], ((uint64_t)VDHI << 32) | (dlo + 2), 1);
      wgmma_commit();
    }
    pv_chunk(X, plo, integral_constant<int, 0>{});
    stg = stg_n;
    ph = ph_n;
    vstore(wv, 1 - VC);
    if constexpr (VC == 0) {
      // even steps: the exps and this tile's remaining PV chunks interleaved, outside the turn; the turn itself is
      // empty (its barrier id depends on both row sums, so no exp can sink below it): it keeps the warpgroups in order
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");  // QK of the next tile done
      release();
      spec_begin();
      pre_x(qks);
      pv_chunk(X, plo, integral_constant<int, 2>{});
      sexp_x(Y, integral_constant<int, 0>{});
      sexp_x(Y, integral_constant<int, 1>{});
      sexp_x(Y, integral_constant<int, 2>{});
      pv_chunk(X, plo, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 3>{});
      sexp_x(Y, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 5>{});
      pv_chunk(X, plo, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 7>{});
      {
        const int z = (!(ofs0 < 0.f) && !(ofs1 < 0.f)) ? 0 : 1;  // always 0: sums of exps are >= +0, inf or NaN
        named_bar(3 + h + z, 256);
      }
      named_arrive(4 - h, 256);  // the other warpgroup's turn
    } else {
      // odd steps: this tile's remaining PV chunks issued first, then the exps alone inside the turn (the scale is
      // re-read after the barrier, so no exp can move above it; the arrive's id depends on both row sums)
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      release();
      spec_begin();
      pv_chunk(X, plo, integral_constant<int, 2>{});
      pv_chunk(X, plo, integral_constant<int, 4>{});
      pv_chunk(X, plo, integral_constant<int, 6>{});
      named_bar(3 + h, 256);  // this warpgroup's turn on the MUFU-heavy exps
      pre_x(turn_scale());
      sexp_x(Y, integral_constant<int, 0>{});
      sexp_x(Y, integral_constant<int, 1>{});
      sexp_x(Y, integral_constant<int, 2>{});
      sexp_x(Y, integral_constant<int, 3>{});
      sexp_x(Y, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 5>{});
      sexp_x(Y, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 7>{});
      {
        const int z = (!(ofs0 < 0.f) && !(ofs1 < 0.f)) ? 0 : 1;  // always 0
        named_arrive(4 - h + z, 256);  // the other warpgroup's turn
      }
    }
    guard_x(Y);  // includes the l update (and, on its rare slow path, the O rescale)
    if (--nst > 0) {  // the next step is steady too: its next tile's V bytes now
      int s2 = stg + 1, p2 = ph;
      if (s2 == S) { s2 = 0; p2 ^= 1; }
      mbar_wait(barF + 8 * s2, p2);
      vload(wv, s2);
    }
    wgmma_wait0();
  };
  // boundary step (nst == 0): PV of the current tile drained, flush at a segment end, prepare the next tile.
  // Returns false when the CTA's range is done.
  auto step_b = [&](uint32_t (&X)[32], uint32_t (&Y)[32], auto vcc) -> bool {
    constexpr int VC = decltype(vcc)::value;
    const int n = cnt_of(iC);
    const bool last = (iC.t + n == sLen[iC.u >> nps]) || (iC.x + n == span);
    It inx = iC;
    adv(inx);
    const bool has_next = inx.x < span;
    fence_async_smem();
    named_bar(1 + h, 128);
    const uint32_t plo = pd_lo + VC * 1024;
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
      wg_pv(o, X[4 * kk], X[4 * kk + 1], X[4 * kk + 2], X[4 * kk + 3], ((uint64_t)VDHI << 32) | (plo + kk * 128), 1);
    wgmma_commit();
    wgmma_wait0();
    if (last) flush();
    if (!has_next) return false;
    iC = inx;
    stage_next();
    prepare(Y, std::integral_constant<int, 1 - VC>{});
    return true;
  };
  if (h == 1) named_arrive(3, 256);  // warpgroup 1 takes the first turn
  if (iC.x < span) {
    using std::integral_constant;
    load_q();  // overlaps the first stage's flight
    q_pre = true;
    prepare(pa, integral_constant<int, 0>{});
#pragma unroll 1
    while (true) {
      if (__builtin_expect(nst > 0, 1)) step_s(pa, pb, integral_constant<int, 0>{});
      else if (!step_b(pa, pb, integral_constant<int, 0>{})) break;
      if (__builtin_expect(nst > 0, 1)) step_s(pb, pa, integral_constant<int, 1>{});
      else if (!step_b(pb, pa, integral_constant<int, 1>{})) break;
    }
  }
  wgmma_wait0();
  if (h == 0) named_bar(3, 256);  // absorbs the other warpgroup's last arrive
}

template <int S, bool P1, int GC = 0, int FL = 0, bool NP = false, bool PADL = false>
static int launch_verws(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_verws<S, P1, GC, FL, NP, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  const size_t smem = 1024 + (size_t)S * (32768 + ATT_TN * 4 + 16) + 65536 + (size_t)(2 * a.B + 2) * 4 + (GC > 0 ? (size_t)65552 : (size_t)0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, att_verws<S, P1, GC, FL, NP, PADL>, a);
  return (int)cudaGetLastError();
}

// ===== ATT-053 =====
// ATT-053: att_comb<8>'s (RPC = 8: a warp per (token, q head) row) fast paths and tail, from ATT-052's att_comb16 (the arithmetic per row is att_comb's, op for op).
//   * A row with at most 4 * KBF partials has at most KBF real slots per lane group (partials c0 + lg + 4 k), and att_comb's KB = 8 batch is those KBF slots plus
//     masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l and O (weight 0, or 1 when the whole batch is masked): the KBF-slot merge below is
//     bitwise att_comb's first batch. KBF = 3 serves rows with <= 12 partials, KBF = 5 rows with <= 20 (the scored full layers: decode 32 / verify 16 have 8..11
//     partials per row, decode 16 has 16..20); longer rows run att_comb's own batch loop (comb8_generic).
//   * the loads are predicated asm loads (no branch blocks: a masked slot keeps the preset masked values), their addresses, predicates and presets are set up
//     before the wait (the pins), so only the loads themselves follow the griddepcontrol.wait. Every partial load is behind the wait.
//   * the tail: the butterfly over the 4 lane groups is att_comb's; lane group 0's l and O are broadcast and each lane group finishes ONE of the row's four bf16
//     pairs; 1 + exp(-gate) of the lane's pair is computed before the wait (it does not depend on the partials).
#define ATT053_FAST 1  // 0: only the tail (every row runs att_comb's batch loop); 1: the fast paths for every shape; 2: only for verify blocks (a.L > 1)
__device__ __forceinline__ void c8_ld(float2& ml, float4& xa, float4& xb, const float2* pm, const float4* po, int ok) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ge.s32 q, %10, 0;\n"
      " @q ld.global.v2.f32 {%0, %1}, [%11];\n"
      " @q ld.global.v4.f32 {%2, %3, %4, %5}, [%12];\n"
      " @q ld.global.v4.f32 {%6, %7, %8, %9}, [%12+16];\n}\n"
      : "+f"(ml.x), "+f"(ml.y), "+f"(xa.x), "+f"(xa.y), "+f"(xa.z), "+f"(xa.w), "+f"(xb.x), "+f"(xb.y), "+f"(xb.z), "+f"(xb.w)
      : "r"(ok), "l"(pm), "l"(po)
      : "memory");
}

// the KBF-slot merge of one row (the setup before the wait, the wait, the loads, att_comb's first batch with only its real slots)
template <int KBF>
__device__ __forceinline__ void c8_row(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
  const long long base0 = ((long long)(c0 + lg) + u) * a.rows + r;
  const float2* pm0 = a.part_ml + base0;
  const float4* po0 = reinterpret_cast<const float4*>(a.part_o + base0 * 64) + 2 * sub;
  const long long st = 4LL * a.rows;  // two slots of a lane group are 4 partials apart
  float2 ml[KBF];
  float4 xa[KBF], xb[KBF];
  const float2* pm[KBF];
  const float4* po[KBF];
  int ok[KBF];
#pragma unroll
  for (int k = 0; k < KBF; ++k) {
    ml[k] = make_float2(-1e30f, 0.f);
    xa[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    xb[k] = xa[k];
    pm[k] = pm0 + k * st;
    po[k] = po0 + k * st * 16;
    ok[k] = c1 - (c0 + lg + 4 * k);  // >= 0: the slot is a real partial (c <= c1)
    asm volatile("" : "+f"(ml[k].x), "+f"(ml[k].y), "+f"(xa[k].x), "+f"(xa[k].y), "+f"(xa[k].z), "+f"(xa[k].w), "+f"(xb[k].x), "+f"(xb[k].y), "+f"(xb[k].z),
                 "+f"(xb[k].w), "+l"(pm[k]), "+l"(po[k]), "+r"(ok[k]));  // all of this is done before the wait
  }
  gdc_wait();
#pragma unroll
  for (int k = 0; k < KBF; ++k) c8_ld(ml[k], xa[k], xb[k], pm[k], po[k], ok[k]);
  float mb = -1e30f;
#pragma unroll
  for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[k].x);
  float ls = 0.f;
  float os[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
  for (int k = 0; k < KBF; ++k) {
    const float w = ex2(ml[k].x - mb);
    ls += w * ml[k].y;
    os[0] += w * xa[k].x; os[1] += w * xa[k].y; os[2] += w * xa[k].z; os[3] += w * xa[k].w;
    os[4] += w * xb[k].x; os[5] += w * xb[k].y; os[6] += w * xb[k].z; os[7] += w * xb[k].w;
  }
  Mo = mb;
  lo = ls;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = os[k];
}

// att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim: any number of partials
__device__ __forceinline__ void c8_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void c8_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1, __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr / d0, x1 * rr / d1);
}

// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
template <int RPC>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs a) {
  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

// ===================================================================================================================
// ATT-026: decode (q_len 1) full-layer attention for B >= 2 (att_kern<1>'s ranges, ring and partials) with b1w_dec's FP8 wgmma
// consumer: S^T = K Q^T (m64n8k32 e4m3 SS, tokens on M, K straight from the swizzled stage, q from a persistent swizzled
// [8][128 B] tile), the exact tile max per q row (shuffles + one 4-warp smem exchange), P = 2^(s - tile max + 8) (FP32 exps, FP32
// row sums), P^T in e4m3 to a swizzled smem tile, O_t^T = V^T P^T (m64n8k32 e4m3 RS: A = V^T from ldmatrix.trans + byte permutes,
// no widening) into the tile's own FP32 accumulator, folded into the FP32 running O once complete. No padded query rows; 16 wgmma per tile instead of 24 emulated mma.sync (48 HMMA + 131 unpacks + 104 FADD).
// One FP32 partial per (CTA, unit) segment in att_kern's format (att_comb unchanged).
__device__ __forceinline__ uint64_t a26desc(uint32_t saddr) {  // K-major operand, 128B swizzle, SBO 1024 B
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void a26_qk(float (&d)[4], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(acc));
}
__device__ __forceinline__ void a26_pv(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(acc));
}
__device__ __forceinline__ void a26_sts16(uint32_t addr, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory");
}
__device__ __forceinline__ void a26_sts64(uint32_t addr, uint32_t x, uint32_t y) {
  asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(addr), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ uint2 a26_lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint16_t a26_e4m3x2(float lo, float hi) {  // lo -> byte 0, hi -> byte 1
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void a26_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

template <int S, bool FP = false> constexpr size_t wsmem_fixed() {  // + (2 B + 1) ints of lengths / prefix sums
  return 1024 + (size_t)S * (32768 + (FP ? 3072 : 1024) + ATT_TN * 4) + 1024 + 2048 + 256;  // ATT-048: FP stages carry 3 KB of inputs
}

template <int S, bool P1, int GC = 0, bool FP = false>
__global__ void __launch_bounds__(128, 1) att_wkern(const AttArgs a) {
  // ATT-048 FP (fixed-geometry instances only): the prologue folded in. Stage = [K 16 KB | V 16 KB | q bf16 2 KB | new k | v bf16 512 B,
  // its cache row 8 B | pad] instead of [.. | q e4m3 1 KB]
  constexpr int NTHR = 128, SST = 32768 + (FP ? 3072 : 1024), D = S - 1;
  constexpr bool FX = GC > 0;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);  // 1 KB aligned swizzle atoms
  uint8_t* sKV = smem;                                                      // S x [K 16 KB | V 16 KB | q 1 KB]
  uint8_t* sQ = sKV + S * SST;                                              // [8][128 B] e4m3 q of the current unit, swizzled
  uint8_t* sP = sQ + 1024;                                                  // [2 kv heads][8][128 B] e4m3 P^T, swizzled
  float4* sRed = reinterpret_cast<float4*>(sP + 2048);                      // [4 warps][4]: row max / row sum exchange
  int* sIdx = reinterpret_cast<int*>(sRed + 16);
  int* sLen = sIdx + S * ATT_TN;
  int* sPre = sLen + a.B;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  gdc_launch();
  const int c = blockIdx.x;
  const int nps = FX ? 0 : a.nps, npm = (1 << nps) - 1;
  const int RS = FX ? 128 : a.rowstride, HQ = FX ? 16 : a.Hq;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  if constexpr (FX) {
    const int v = (lane < a.B) ? a.seq[lane] : 0;
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();
  } else {
    for (int i = tid; i < a.B; i += NTHR) sLen[i] = a.seq[i];
    __syncthreads();
    if (warp == 0) {
      int carry = 0;
      for (int base = 0; base < a.B; base += 32) {
        int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int n = __shfl_up_sync(FULLM, v, o);
          if (lane >= o) v += n;
        }
        if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
        carry += __shfl_sync(FULLM, v, 31);
      }
      if (lane == 0) sPre[0] = 0;
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    const long long gl = T / a.min_tok;
    const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
    if (c >= G) return;
    const long long lo = (long long)c * T / G;
    span_v = (int)((long long)(c + 1) * T / G - lo);
    int bl = 0, bh = a.B;
    while (bh - bl > 1) {
      const int md = (bl + bh) >> 1;
      if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
    }
    const long long off = lo - ((long long)sPre[bl] << nps);
    const int len0 = sLen[bl];
    const int p0 = (int)(off / len0);
    it0_v.u = (bl << nps) + p0;
    it0_v.t = (int)(off - (long long)p0 * len0);
    it0_v.x = 0;
  }
  const int span = span_v;
  const It it0 = it0_v;
  const float qks = a.qk_scale * a.ks[0];
  // ATT-048: warps 0, 1 build the new K rows (x 1 / k_scale), warps 2, 3 the V rows (x 1 / v_scale): Triton's div.full reciprocals
  float sinv = 0.f;
  if constexpr (FP) sinv = a48_divf(1.f, warp < 2 ? a.ks[0] : a.vs[0]);

  auto cnt_of = [&](const It& it) -> int {
    const int len = sLen[it.u >> nps];
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = sLen[it.u >> nps];
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };
  auto issue_idx = [&](const It& it, int slot) {
    if (it.x < span) {
      const int n = cnt_of(it);
      if (tid < n) {
        const int tt = it.t + tid;
        const int* src = a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page);
        cpa4(su32(sIdx + slot * ATT_TN + tid), src);
      }
    }
  };
  auto issue_data = [&](const It& it, int stg) {
    if (it.x < span) {
      constexpr int RP = NTHR / 8;  // token rows per pass
      const int n = cnt_of(it);
      const bool first = (it.x == 0) || (it.t == 0);
      const int b = it.u >> nps, pr = it.u & npm;
      const int ch = tid & 7, r0 = tid >> 3;
      const uint8_t* kb = a.kc + pr * 128 + ch * 16;
      const uint8_t* vb = a.vc + pr * 128 + ch * 16;
      uint8_t* st = sKV + stg * SST;
      const uint32_t dk = su32(st) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      const int* ix = sIdx + stg * ATT_TN + r0;
#pragma unroll
      for (int j = 0; j < ATT_TN / RP; ++j) {
        const int i = r0 + RP * j;
        const uint32_t d = dk + j * RP * 128;
        const bool ok = i < n;
        const int e = ok ? ix[RP * j] : 0;
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((it.t + i) % a.page)) * (uint32_t)RS;
        cpa16s(d, kb + off, ok ? 16 : 0);
        cpa16s(d + 16384, vb + off, ok ? 16 : 0);
      }
      if constexpr (FP) {
        // ATT-048: the unit's q (16 heads x 64 bf16, 2 KB; one token per request) with a segment's first tile and, with the tile that ends
        // the unit (it holds the new token, position len - 1), that token's k | v (bf16, 512 B) and its cache row index, from the inputs
        const uint8_t* qrow = reinterpret_cast<const uint8_t*>(a.qkv) + (long long)b * a.qkv_stride * 2;
        if (first) cpa16(su32(st + 32768 + tid * 16), qrow + tid * 16);
        if (it.t + n == sLen[b] && tid < 33) {
          if (tid < 32) cpa16(su32(st + 32768 + 2048 + tid * 16), qrow + 2048 + tid * 16);
          else a48_cpa8(su32(st + 32768 + 2560), a.loc + b);
        }
      } else {
        if (first && tid < 64)  // the unit's 16 q heads x 64 e4m3 into the stage's q slot (moved to sQ by its first tile)
          cpa16(su32(st + 32768 + tid * 16), a.q8 + ((long long)b * HQ + 16 * pr) * 64 + tid * 16);
      }
    }
  };

  // Ring schedule (att_kern's): commit group g holds the data of tile g and the page-table entries of tile g + D
  It iI = it0, iD = it0, iC = it0;
  for (int j = 0; j < D; ++j) { issue_idx(iI, j); adv(iI); }
  cpa_commit();
  if constexpr (!FP) gdc_wait();  // the prologue's q rows and new cache rows are complete and visible past this point
  cpa_wait<0>();
  __syncthreads();
  for (int j = 0; j < D; ++j) {
    if (j) __syncthreads();
    issue_data(iD, j);
    adv(iD);
    issue_idx(iI, (j + D) % S);
    adv(iI);
    cpa_commit();
  }

  const int sw = lane & 7, a4 = lane & 3, g4 = lane >> 2;
  const uint32_t sQa = su32(sQ), sPa = su32(sP);
  const uint64_t dq00 = a26desc(sQa), dq01 = a26desc(sQa + 32), dq10 = a26desc(sQa + 64), dq11 = a26desc(sQa + 96);
  const uint64_t dP = a26desc(sPa);  // P^T of kv head h, k-step ks: + (1024 h + 32 ks) / 16
  float mrow[2][2], lrow[2][2];  // [kv head][q head 2 a4 + j]
  float o[2][4];                 // running O^T (FP32): [0] (dim 16w+2g, q 2a), [1] (16w+2g, 2a+1), [2] (16w+2g+1, 2a), [3] (.., 2a+1)
  float ot[2][4];                // the last tile's P V (wgmma accumulator), folded in once complete: O = O pa + pf O_t
  float pa[2][2], pf[2][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    mrow[h][0] = mrow[h][1] = -1e30f;
    lrow[h][0] = lrow[h][1] = 0.f;
    pa[h][0] = pa[h][1] = 1.f;
    pf[h][0] = pf[h][1] = 0.f;
    o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
    ot[h][0] = ot[h][1] = ot[h][2] = ot[h][3] = 0.f;
  }
  auto fold = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[h][e] = fmaf(pf[h][e & 1], ot[h][e], o[h][e] * pa[h][e & 1]);
  };
  int stg = 0;
#pragma unroll 1
  while (iC.x < span) {
    cpa_wait<D - 1>();
    fence_async_smem();  // this thread's landed copies -> the async proxy (wgmma)
    __syncthreads();
    if constexpr (!(FP && GC==264)) {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }
    const int n = cnt_of(iC);
    const int lenC = sLen[iC.u >> nps];
    const bool first = (iC.x == 0) || (iC.t == 0);
    const bool last = (iC.t + n == lenC) || (iC.x + n == span);
    const uint32_t sK = su32(sKV + stg * SST);
    const uint32_t sV = sK + 16384;
    a26_wait0();  // the previous tile's PV (normally complete): O_t, its A registers and sP free
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
    fold();
    if (first) {  // a new unit: its q into the swizzled B tile (row r = q head r | q head 8 + r), a fresh softmax state
      if constexpr (FP) {
        // ATT-048: q = RMSNorm(q) -> e4m3 from the stage's bf16 copy, in the Triton prologue's layout (warp w: heads w + 4 j; lane: columns
        // 2 lane, 2 lane + 1) and arithmetic
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int hq = warp + 4 * j, qrow = hq & 7;
          const uint32_t w2 = lds32(sK + 32768 + hq * 128 + lane * 4);
          const float xe = a48_bf_lo(w2), xo = a48_bf_hi(w2);
          const float r = a48_rms(xe, xo);
          a26_sts16(sQa + qrow * 128 + ((((hq >> 3) * 4 + (lane >> 3)) ^ qrow) << 4) + 2 * (lane & 7),
                    a48_e4m3x2(__fmul_rn(r, xe), __fmul_rn(r, xo)));
        }
      } else {
        const int hq = tid >> 3, c8 = tid & 7, qrow = hq & 7, qch = (hq >> 3) * 4 + (c8 >> 1);
        const uint2 qv = a26_lds64(sK + 32768 + tid * 8);
        a26_sts64(sQa + qrow * 128 + ((qch ^ qrow) << 4) + (c8 & 1) * 8, qv.x, qv.y);
      }
      fence_async_smem();
      named_bar(1, 128);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mrow[h][0] = mrow[h][1] = -1e30f;
        lrow[h][0] = lrow[h][1] = 0.f;
        o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
      }
    }
    if constexpr (FP) {
      if (iC.t + n == lenC) {
        // ATT-048: this tile ends the unit, so its last row (n - 1) is the new token: its K (warps 0, 1) / V (warps 2, 3) head rows as the
        // Triton prologue computes them, stored to the cache (the call's output) and over the stage row (gathered stale) before the QK
        const uint32_t ex = sK + 32768 + 2048;
        const uint32_t w2 = lds32(ex + warp * 128 + lane * 4);
        const float xe = a48_bf_lo(w2), xo = a48_bf_hi(w2);
        uint16_t pk;
        if (warp < 2) {
          const float r = a48_rms(xe, xo);
          pk = a48_e4m3x2(__fmul_rn(__fmul_rn(r, xe), sinv), __fmul_rn(__fmul_rn(r, xo), sinv));
        } else {
          pk = a48_e4m3x2(__fmul_rn(sinv, xe), __fmul_rn(sinv, xo));
        }
        long long loc;
        asm volatile("ld.shared.b64 %0, [%1];\n" : "=l"(loc) : "r"(ex + 512) : "memory");
        const int rr = n - 1, bb = (warp & 1) * 64 + 2 * lane;
        a26_sts16(sK + (warp >> 1) * 16384 + rr * 128 + (((bb >> 4) ^ (rr & 7)) << 4) + (bb & 15), pk);
        *reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(warp < 2 ? a.kc : a.vc) + loc * 128 + bb) = pk;
        fence_async_smem();
        named_bar(1, 128);
      }
    }
    float s[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) s[h][hf][0] = s[h][hf][1] = s[h][hf][2] = s[h][hf][3] = 0.f;
    const uint64_t dK = a26desc(sK);
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint64_t kd = dK + (uint64_t)((hf * 8192 + 64 * h) >> 4);  // + bytes / 16 in the start-address field
        a26_qk(s[h][hf], kd, h ? dq10 : dq00, 0);
        a26_qk(s[h][hf], kd + 2, h ? dq11 : dq01, 1);
      }
    wgmma_commit();
    if constexpr (FP && GC==264) {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }

    // V^T A fragments (under the QK's latency): warp w takes dims 16w.. of each kv head; k-step ks = positions 32 ks ..
    uint32_t va[2][4][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(sV + (64 * (ks >> 1) + 32 * (ks & 1) + lane) * 128 + (((4 * h + warp) ^ sw) << 4), r0, r1, r2, r3);
        va[h][ks][0] = prmt(r0, r1, 0x6240u);
        va[h][ks][1] = prmt(r0, r1, 0x7351u);
        va[h][ks][2] = prmt(r2, r3, 0x6240u);
        va[h][ks][3] = prmt(r2, r3, 0x7351u);
      }
    a26_wait0();  // this tile's QK
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(s[h][hf][e])::"memory");
    float x[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) x[h][hf][e] = s[h][hf][e];
    if (n < ATT_TN) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (64 * hf + 16 * warp + g4 + 8 * (e >> 1) >= n) x[h][hf][e] = -INFINITY;
    }
    float mx[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(fmaxf(x[h][0][j], x[h][0][2 + j]), fmaxf(x[h][1][j], x[h][1][2 + j]));
#pragma unroll
    for (int off = 4; off < 32; off <<= 1)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(mx[h][j], __shfl_xor_sync(FULLM, mx[h][j], off));
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
    named_bar(1, 128);
    {
      const float4 r0 = sRed[a4], r1 = sRed[4 + a4], r2 = sRed[8 + a4], r3 = sRed[12 + a4];
      mx[0][0] = fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x));
      mx[0][1] = fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y));
      mx[1][0] = fmaxf(fmaxf(r0.z, r1.z), fmaxf(r2.z, r3.z));
      mx[1][1] = fmaxf(fmaxf(r0.w, r1.w), fmaxf(r2.w, r3.w));
    }
    float nb[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float tm = mx[h][j] * qks;  // the tile's max (log2 units)
        const float dm = tm - mrow[h][j];  // > 0: the tile raises the running max
        const float e = ex2(-fabsf(dm));   // the fold factor that is not 1 (bitwise 2^(m_old - m_new) / 2^(tm - m_new))
        pa[h][j] = dm > 0.f ? e : 1.f;
        pf[h][j] = dm > 0.f ? 1.f : e;
        mrow[h][j] = fmaxf(mrow[h][j], tm);
        nb[h][j] = 8.f - tm;  // P scaled by 2^8 below the tile's max
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float p0 = ex2(fmaf(x[h][hf][0], qks, nb[h][0]));
        const float p1 = ex2(fmaf(x[h][hf][1], qks, nb[h][1]));
        const float p2 = ex2(fmaf(x[h][hf][2], qks, nb[h][0]));
        const float p3 = ex2(fmaf(x[h][hf][3], qks, nb[h][1]));
        ps0 += p0 + p2;
        ps1 += p1 + p3;
        const int r0 = 2 * a4, r1 = r0 + 1, cb = 4 * hf + warp;
        a26_sts16(sPa + h * 1024 + r0 * 128 + ((cb ^ r0) << 4) + 2 * g4, a26_e4m3x2(p0, p2));
        a26_sts16(sPa + h * 1024 + r1 * 128 + ((cb ^ r1) << 4) + 2 * g4, a26_e4m3x2(p1, p3));
      }
      lrow[h][0] = fmaf(pf[h][0], ps0, lrow[h][0] * pa[h][0]);
      lrow[h][1] = fmaf(pf[h][1], ps1, lrow[h][1] * pa[h][1]);
    }
    fence_async_smem();
    named_bar(1, 128);  // every warp's P^T is in sP
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        a26_pv(ot[h], va[h][ks][0], va[h][ks][1], va[h][ks][2], va[h][ks][3], dP + (uint64_t)(64 * h + 2 * ks), ks);
    wgmma_commit();
    if (last) {  // the segment's FP32 partial: O from the accumulator, the row sums over the lane groups and warps (fixed order)
      a26_wait0();
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
      fold();
#pragma unroll
      for (int h = 0; h < 2; ++h) {  // folded: the next tile's fold is a no-op
        pa[h][0] = pa[h][1] = 1.f;
        pf[h][0] = pf[h][1] = 0.f;
      }
      const long long slot = (long long)c + iC.u;
      float lt[2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float l = lrow[h][j];
          l += __shfl_xor_sync(FULLM, l, 4);
          l += __shfl_xor_sync(FULLM, l, 8);
          l += __shfl_xor_sync(FULLM, l, 16);
          lt[h][j] = l;
        }
      if (g4 == 0) sRed[warp * 4 + a4] = make_float4(lt[0][0], lt[0][1], lt[1][0], lt[1][1]);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int row = 8 * h + 2 * a4 + j;
          *reinterpret_cast<float2*>(a.part_o + (slot * 16 + row) * 64 + 16 * warp + 2 * g4) = make_float2(o[h][j], o[h][2 + j]);
        }
      named_bar(1, 128);
      if (warp == 0 && g4 == 0) {
        const float4 u0 = sRed[a4], u1 = sRed[4 + a4], u2 = sRed[8 + a4], u3 = sRed[12 + a4];
        const float L[4] = {((u0.x + u1.x) + u2.x) + u3.x, ((u0.y + u1.y) + u2.y) + u3.y, ((u0.z + u1.z) + u2.z) + u3.z,
                            ((u0.w + u1.w) + u2.w) + u3.w};
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 2; ++j) a.part_ml[slot * 16 + 8 * h + 2 * a4 + j] = make_float2(mrow[h][j], L[2 * h + j]);
      }
    }
    adv(iC);
    stg = (stg + 1 == S) ? 0 : stg + 1;
  }
  a26_wait0();
  cpa_wait<0>();
}

template <int S, bool P1, int GC = 0, bool FP = false>
static int launch_watt(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_wkern<S, P1, GC, FP>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  const size_t smem = wsmem_fixed<S, FP>() + (size_t)(2 * a.B + 1) * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = FP ? 0 : 1;  // ATT-048: the fused kernel reads only the call's inputs: plain stream order (no programmatic dependency)
  cudaLaunchKernelEx(&cfg, att_wkern<S, P1, GC, FP>, a);
  return (int)cudaGetLastError();
}

template <int L_, int S, int MODE, bool P1, int GC = 0>
static int launch_att(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_kern<L_, S, MODE, P1, GC>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  const size_t smem = smem_fixed<L_, S>() + (size_t)(2 * a.B + 1) * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(KCfg<L_>::NTHR, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, att_kern<L_, S, MODE, P1, GC>, a);
  return (int)cudaGetLastError();
}

// ATT-014: the fixed-geometry verify instances (defined after att_comb_launch, so every earlier kernel keeps its relative order)
static int launch_verws_fx(const AttArgs& a, int grid, cudaStream_t st, int flow);

extern "C" int att_main_launch(const void* q8, const void* kc, const void* vc, const void* pt, const void* seq,
                               const void* ks, void* part_o, void* part_ml, int B, int L, int Hq, int Hkv, int page,
                               int max_pages, float qk_scale, int grid, int stages, int mode, int min_tok,
                               int fxmask, int Lr, const void* qkv, const void* loc, const void* vs, int qkv_stride, int fused,
                               void* stream) {
  AttArgs a;
  a.Lr = Lr;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.loc = (const long long*)loc;
  a.vs = (const float*)vs;
  a.qkv_stride = qkv_stride;
  a.q8 = (const uint8_t*)q8;
  a.kc = (const uint8_t*)kc;
  a.vc = (const uint8_t*)vc;
  a.pt = (const int*)pt;
  a.seq = (const int*)seq;
  a.ks = (const float*)ks;
  a.part_o = (float*)part_o;
  a.part_ml = (float2*)part_ml;
  a.B = B;
  a.Hq = Hq;
  a.page = page;
  a.max_pages = max_pages;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.rowstride = Hkv * 64;
  a.min_tok = min_tok;
  a.qk_scale = qk_scale;
  cudaStream_t st = (cudaStream_t)stream;
  const bool p1 = page == 1;
  // ATT-005 fixed-geometry instances: tp8 / page-1 shapes (Hq 16, Hkv 2, B <= 32) on the 132-SM grids, when the 32-bit range
  // arithmetic cannot overflow (every cache length is <= max_pages * page); bit 0 of fxmask
  const unsigned long long lim = (unsigned long long)B * (unsigned long long)max_pages * (unsigned long long)page * (unsigned long long)grid;
  const bool fxg = p1 && Hq == 16 && Hkv == 2 && B >= 1 && B <= 32 && lim < (1ull << 32);
  const bool fx = (fxmask & 1) && fxg;
  if (fused) {  // ATT-048: the fixed-geometry instances with the prologue folded in (the host checked the same geometry)
    if (L == 1 && mode == 0 && (fxmask & 128) && fx && B >= 2) {
      if (stages == 3 && grid == 264) return launch_watt<3, true, 264, true>(a, grid, st);
      if (stages == 4 && grid == 132) return launch_watt<4, true, 132, true>(a, grid, st);
    }
    return -2;
  }
  if (L == 1 && mode == 0 && (fxmask & 128)) {  // ATT-026: decode on the wgmma consumer (att_wkern)
    if (stages == 3) {
      if (fx && grid == 264) return launch_watt<3, true, 264>(a, grid, st);
      return p1 ? launch_watt<3, true>(a, grid, st) : launch_watt<3, false>(a, grid, st);
    }
    if (stages == 4) {
      if (fx && grid == 132) return launch_watt<4, true, 132>(a, grid, st);
      return p1 ? launch_watt<4, true>(a, grid, st) : launch_watt<4, false>(a, grid, st);
    }
  }
  if (L == 8 && mode == 4 && Lr != 8) {  // ATT-034: a block of Lr = 2..7 tokens in the 8-token layout
    if (stages == 3) return p1 ? launch_verws<3, true, 0, 0, false, true>(a, grid, st) : launch_verws<3, false, 0, 0, false, true>(a, grid, st);
    return -1;
  }
  if (L == 8 && mode == 4) {  // verify: warp-specialized wgmma
    if (stages == 3) {
      if (fxg && grid == 132 && (fxmask & 96)) return launch_verws_fx(a, grid, st, (fxmask & 32) ? 2 : 1);  // ATT-014: bits 5 / 6
      return p1 ? launch_verws<3, true>(a, grid, st) : launch_verws<3, false>(a, grid, st);
    }
    if (stages == 4) return p1 ? launch_verws<4, true>(a, grid, st) : launch_verws<4, false>(a, grid, st);
  }
  return -1;
}

extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);  // partial rows per unit: the token slots of the main kernel's layout (ATT-034: 8 for padded blocks)
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / rpc, 1, 1);
  cfg.blockDim = dim3(rpc >= 2 ? 32 * rpc : 256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (rpc == 8) cudaLaunchKernelEx(&cfg, att_comb<8>, a);
  else if (rpc == 4) cudaLaunchKernelEx(&cfg, att_comb<4>, a);
  else if (rpc == 2) cudaLaunchKernelEx(&cfg, att_comb<2>, a);
  else cudaLaunchKernelEx(&cfg, att_comb<1>, a);
  return (int)cudaGetLastError();
}

static int launch_verws_fx(const AttArgs& a, int grid, cudaStream_t st, int flow) {
  if (flow == 2) return launch_verws<3, true, 132, 2, true>(a, grid, st);  // ATT-018: the scored geometry takes the contiguous-block producer
  return launch_verws<3, true, 132, 1>(a, grid, st);
}

// ===== ATT-052 =====
// ATT-052: the verify-32 combine in ONE wave (defined last: every earlier kernel keeps its place in the module).
// att_comb<8> runs a warp per (token, q head) row: 512 CTAs of 256 threads at 111 registers fit 2 per SM (264 slots), so 248 CTAs form a
// second wave behind the first wave's merges. att_comb16 gives a warp TWO rows (a CTA = the 16 q heads of one (token, KV pair); they
// share the range arithmetic), launches 256 CTAs and is bounded to 128 registers, so every CTA is resident while the main kernel's last
// CTAs finish. Per row the arithmetic is att_comb<8>'s, operation for operation (the outputs are bitwise equal):
//   * lane group g (8 lanes) merges the partials c0 + g + 4 k. When a row has at most 4 * KBF partials every lane group has at most KBF
//     real ones, and att_comb's KB = 8 batch is those KBF slots plus masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l
//     and O (weight 0, or 1 when every slot of the batch is masked): the fast path merges the KBF slots of both rows with all loads in
//     flight together. Rows with more partials run att_comb's own batch loop;
//   * the butterfly over the 4 lane groups, vsc / l, RMSNorm and sigmoid(gate) are att_comb's. att_comb read the finished row from lane
//     group 0 only: here lane group 0's l and O are broadcast and each lane group finishes one of the row's four bf16 pairs; the
//     1 + exp(-gate) of the lane's pair does not depend on the partials and is computed before the wait.
__device__ __forceinline__ void comb16_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo,
                                               float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;  // att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void comb16_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1,
                                            __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr / d0, x1 * rr / d1);
}

template <int KBF>
__global__ void __launch_bounds__(256, 2) att_comb16(const CombArgs a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rid = blockIdx.x * 16 + warp * 2;  // the warp's first row (token tok, head h); its second row is head h + 1
  const int tok = rid / a.Hq, h = rid - tok * a.Hq;
  const int b = tok / a.L, j = tok - b * a.L;
  const int pr = h >> 4, r = j * 16 + (h & 15);
  const int lg = lane >> 3, sub = lane & 7;
  // the gate pair of this lane (dims 8 sub + 2 lg, + 1) of each row; 1 + exp(-gate) is an input-only term
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[32]);
  float d00 = 1.f + __expf(-g0.x), d01 = 1.f + __expf(-g0.y), d10 = 1.f + __expf(-g1.x), d11 = 1.f + __expf(-g1.y);
  int pre = 0, tot = 0;
  for (int i = lane; i < a.B; i += 32) {
    const int v = a.seq[i];
    tot += v;
    if (i < b) pre += v;
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) {
    pre += __shfl_xor_sync(FULLM, pre, off);
    tot += __shfl_xor_sync(FULLM, tot, off);
  }
  const int len = a.seq[b];
  const long long T = (long long)tot << a.nps;
  const long long gl = T / a.min_tok;
  const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
  const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
  const long long u = ((long long)b << a.nps) + pr;
  int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
  const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
  asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11));  // the range and the gate terms are done before the wait
  gdc_wait();
  float M[2], l[2], o[2][8];
  if (__builtin_expect(c1 - c0 < 4 * KBF, 1)) {
    float2 ml[2][KBF];
    float4 xa[2][KBF], xb[2][KBF];
#pragma unroll
    for (int k = 0; k < KBF; ++k) {
      const int c = c0 + lg + 4 * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        const float4* po = reinterpret_cast<const float4*>(a.part_o + base * 64) + 2 * sub;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = a.part_ml[base + i];
          xa[i][k] = po[16 * i];
          xb[i][k] = po[16 * i + 1];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = make_float2(-1e30f, 0.f);
          xa[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          xb[i][k] = xa[i][k];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float mb = -1e30f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[i][k].x);
      float ls = 0.f;
      float os[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) {
        const float w = ex2(ml[i][k].x - mb);
        ls += w * ml[i][k].y;
        os[0] += w * xa[i][k].x; os[1] += w * xa[i][k].y; os[2] += w * xa[i][k].z; os[3] += w * xa[i][k].w;
        os[4] += w * xb[i][k].x; os[5] += w * xb[i][k].y; os[6] += w * xb[i][k].z; os[7] += w * xb[i][k].w;
      }
      M[i] = mb;
      l[i] = ls;
#pragma unroll
      for (int k = 0; k < 8; ++k) o[i][k] = os[k];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) comb16_generic(a, u, c0, c1, r + i, lg, sub, M[i], l[i], o[i]);
  }
  __nv_bfloat16* orow = a.out + (long long)tok * a.Hq * 64 + h * 64;
  comb16_tail(M[0], l[0], o[0], lane, lg, sub, vsc, a.eps, d00, d01, orow);
  comb16_tail(M[1], l[1], o[1], lane, lg, sub, vsc, a.eps, d10, d11, orow + 64);
}

extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / 16, 1, 1);  // a CTA = the 16 rows of one (token, KV pair): Hq is a multiple of 16
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, att_comb16<2>, a);
  return (int)cudaGetLastError();
}
"""

_CPP_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
extern "C" int att_main_launch(const void* q8, const void* kc, const void* vc, const void* pt, const void* seq,
                               const void* ks, void* part_o, void* part_ml, int B, int L, int Hq, int Hkv, int page,
                               int max_pages, float qk_scale, int grid, int stages, int mode, int min_tok,
                               int fxmask, int Lr, const void* qkv, const void* loc, const void* vs, int qkv_stride,
                               int fused, void* stream);
extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream);
extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream);

int64_t att_main(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                 torch::Tensor ks, torch::Tensor part_o, torch::Tensor part_ml, int64_t B, int64_t L, int64_t Hq,
                 int64_t Hkv, int64_t page, int64_t max_pages, double qk_scale, int64_t grid, int64_t stages,
                 int64_t mode, int64_t min_tok, int64_t fxmask, int64_t Lr, torch::Tensor qkv, torch::Tensor loc,
                 torch::Tensor vs, int64_t qkv_stride, int64_t fused) {
  return att_main_launch(q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), pt.data_ptr(), seq.data_ptr(), ks.data_ptr(),
                         part_o.data_ptr(), part_ml.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)page,
                         (int)max_pages, (float)qk_scale, (int)grid, (int)stages, (int)mode, (int)min_tok, (int)fxmask,
                         (int)Lr, qkv.data_ptr(), loc.data_ptr(), vs.data_ptr(), (int)qkv_stride, (int)fused,
                         (void*)at::cuda::getCurrentCUDAStream().stream());
}

int64_t att_comb(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor seq, torch::Tensor qkv, torch::Tensor vs,
                 torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t qkv_stride,
                 int64_t gate_off, int64_t grid, int64_t min_tok, double eps, int64_t pdl, int64_t rpc, int64_t lpad) {
  return att_comb_launch(part_o.data_ptr(), part_ml.data_ptr(), seq.data_ptr(), qkv.data_ptr(), vs.data_ptr(),
                         out.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)qkv_stride, (int)gate_off, (int)grid,
                         (int)min_tok, (float)eps, (int)pdl, (int)rpc, (int)lpad,
                         (void*)at::cuda::getCurrentCUDAStream().stream());
}

int64_t att_comb16(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor seq, torch::Tensor qkv, torch::Tensor vs,
                   torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t qkv_stride,
                   int64_t gate_off, int64_t grid, int64_t min_tok, double eps, int64_t pdl, int64_t lpad) {
  return att_comb16_launch(part_o.data_ptr(), part_ml.data_ptr(), seq.data_ptr(), qkv.data_ptr(), vs.data_ptr(),
                           out.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)qkv_stride, (int)gate_off, (int)grid,
                           (int)min_tok, (float)eps, (int)pdl, (int)lpad,
                           (void*)at::cuda::getCurrentCUDAStream().stream());
}
"""


# Shared, unmodified combine device helpers. Each translation unit below
# expands to its original source, including all ordering and precision comments.
_COMB_DEVICE_HELPERS_SRC = r"""__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
// ===== ATT-053 =====
// ATT-053: att_comb<8>'s (RPC = 8: a warp per (token, q head) row) fast paths and tail, from ATT-052's att_comb16 (the arithmetic per row is att_comb's, op for op).
//   * A row with at most 4 * KBF partials has at most KBF real slots per lane group (partials c0 + lg + 4 k), and att_comb's KB = 8 batch is those KBF slots plus
//     masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l and O (weight 0, or 1 when the whole batch is masked): the KBF-slot merge below is
//     bitwise att_comb's first batch. KBF = 3 serves rows with <= 12 partials, KBF = 5 rows with <= 20 (the scored full layers: decode 32 / verify 16 have 8..11
//     partials per row, decode 16 has 16..20); longer rows run att_comb's own batch loop (comb8_generic).
//   * the loads are predicated asm loads (no branch blocks: a masked slot keeps the preset masked values), their addresses, predicates and presets are set up
//     before the wait (the pins), so only the loads themselves follow the griddepcontrol.wait. Every partial load is behind the wait.
//   * the tail: the butterfly over the 4 lane groups is att_comb's; lane group 0's l and O are broadcast and each lane group finishes ONE of the row's four bf16
//     pairs; 1 + exp(-gate) of the lane's pair is computed before the wait (it does not depend on the partials).
#define ATT053_FAST 1  // 0: only the tail (every row runs att_comb's batch loop); 1: the fast paths for every shape; 2: only for verify blocks (a.L > 1)
__device__ __forceinline__ void c8_ld(float2& ml, float4& xa, float4& xb, const float2* pm, const float4* po, int ok) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ge.s32 q, %10, 0;\n"
      " @q ld.global.v2.f32 {%0, %1}, [%11];\n"
      " @q ld.global.v4.f32 {%2, %3, %4, %5}, [%12];\n"
      " @q ld.global.v4.f32 {%6, %7, %8, %9}, [%12+16];\n}\n"
      : "+f"(ml.x), "+f"(ml.y), "+f"(xa.x), "+f"(xa.y), "+f"(xa.z), "+f"(xa.w), "+f"(xb.x), "+f"(xb.y), "+f"(xb.z), "+f"(xb.w)
      : "r"(ok), "l"(pm), "l"(po)
      : "memory");
}

// the KBF-slot merge of one row (the setup before the wait, the wait, the loads, att_comb's first batch with only its real slots)
template <int KBF>
__device__ __forceinline__ void c8_row(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
  const long long base0 = ((long long)(c0 + lg) + u) * a.rows + r;
  const float2* pm0 = a.part_ml + base0;
  const float4* po0 = reinterpret_cast<const float4*>(a.part_o + base0 * 64) + 2 * sub;
  const long long st = 4LL * a.rows;  // two slots of a lane group are 4 partials apart
  float2 ml[KBF];
  float4 xa[KBF], xb[KBF];
  const float2* pm[KBF];
  const float4* po[KBF];
  int ok[KBF];
#pragma unroll
  for (int k = 0; k < KBF; ++k) {
    ml[k] = make_float2(-1e30f, 0.f);
    xa[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    xb[k] = xa[k];
    pm[k] = pm0 + k * st;
    po[k] = po0 + k * st * 16;
    ok[k] = c1 - (c0 + lg + 4 * k);  // >= 0: the slot is a real partial (c <= c1)
    asm volatile("" : "+f"(ml[k].x), "+f"(ml[k].y), "+f"(xa[k].x), "+f"(xa[k].y), "+f"(xa[k].z), "+f"(xa[k].w), "+f"(xb[k].x), "+f"(xb[k].y), "+f"(xb[k].z),
                 "+f"(xb[k].w), "+l"(pm[k]), "+l"(po[k]), "+r"(ok[k]));  // all of this is done before the wait
  }
  gdc_wait();
#pragma unroll
  for (int k = 0; k < KBF; ++k) c8_ld(ml[k], xa[k], xb[k], pm[k], po[k], ok[k]);
  float mb = -1e30f;
#pragma unroll
  for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[k].x);
  float ls = 0.f;
  float os[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
  for (int k = 0; k < KBF; ++k) {
    const float w = ex2(ml[k].x - mb);
    ls += w * ml[k].y;
    os[0] += w * xa[k].x; os[1] += w * xa[k].y; os[2] += w * xa[k].z; os[3] += w * xa[k].w;
    os[4] += w * xb[k].x; os[5] += w * xb[k].y; os[6] += w * xb[k].z; os[7] += w * xb[k].w;
  }
  Mo = mb;
  lo = ls;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = os[k];
}

// att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim: any number of partials
__device__ __forceinline__ void c8_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void c8_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1, __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr * d0, x1 * rr * d1);
}

"""

_COMB_CUDA_SRC = (r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define FULLM 0xffffffffu
struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
};

"""
    + _COMB_DEVICE_HELPERS_SRC
    + r"""// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
template <int RPC>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs a) {
  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    d0 = __fdividef(1.f, d0);
    d1 = __fdividef(1.f, d1);
    asm volatile("" : "+f"(d0), "+f"(d1) :: "memory");
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);  // partial rows per unit: the token slots of the main kernel's layout (ATT-034: 8 for padded blocks)
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / rpc, 1, 1);
  cfg.blockDim = dim3(rpc >= 2 ? 32 * rpc : 256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (rpc == 8) cudaLaunchKernelEx(&cfg, att_comb<8>, a);
  else if (rpc == 4) cudaLaunchKernelEx(&cfg, att_comb<4>, a);
  else if (rpc == 2) cudaLaunchKernelEx(&cfg, att_comb<2>, a);
  else cudaLaunchKernelEx(&cfg, att_comb<1>, a);
  return (int)cudaGetLastError();
}

// ===== ATT-052 =====
// ATT-052: the verify-32 combine in ONE wave (defined last: every earlier kernel keeps its place in the module).
// att_comb<8> runs a warp per (token, q head) row: 512 CTAs of 256 threads at 111 registers fit 2 per SM (264 slots), so 248 CTAs form a
// second wave behind the first wave's merges. att_comb16 gives a warp TWO rows (a CTA = the 16 q heads of one (token, KV pair); they
// share the range arithmetic), launches 256 CTAs and is bounded to 128 registers, so every CTA is resident while the main kernel's last
// CTAs finish. Per row the arithmetic is att_comb<8>'s, operation for operation (the outputs are bitwise equal):
//   * lane group g (8 lanes) merges the partials c0 + g + 4 k. When a row has at most 4 * KBF partials every lane group has at most KBF
//     real ones, and att_comb's KB = 8 batch is those KBF slots plus masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l
//     and O (weight 0, or 1 when every slot of the batch is masked): the fast path merges the KBF slots of both rows with all loads in
//     flight together. Rows with more partials run att_comb's own batch loop;
//   * the butterfly over the 4 lane groups, vsc / l, RMSNorm and sigmoid(gate) are att_comb's. att_comb read the finished row from lane
//     group 0 only: here lane group 0's l and O are broadcast and each lane group finishes one of the row's four bf16 pairs; the
//     1 + exp(-gate) of the lane's pair does not depend on the partials and is computed before the wait.
__device__ __forceinline__ void comb16_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo,
                                               float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;  // att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void comb16_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1,
                                            __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr * d0, x1 * rr * d1);
}

template <int KBF>
__global__ void __launch_bounds__(256, 2) att_comb16(const CombArgs a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rid = blockIdx.x * 16 + warp * 2;  // the warp's first row (token tok, head h); its second row is head h + 1
  const int tok = rid / a.Hq, h = rid - tok * a.Hq;
  const int b = tok / a.L, j = tok - b * a.L;
  const int pr = h >> 4, r = j * 16 + (h & 15);
  const int lg = lane >> 3, sub = lane & 7;
  // the gate pair of this lane (dims 8 sub + 2 lg, + 1) of each row; 1 + exp(-gate) is an input-only term
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[32]);
  float d00 = 1.f + __expf(-g0.x), d01 = 1.f + __expf(-g0.y), d10 = 1.f + __expf(-g1.x), d11 = 1.f + __expf(-g1.y);
  int pre = 0, tot = 0;
  for (int i = lane; i < a.B; i += 32) {
    const int v = a.seq[i];
    tot += v;
    if (i < b) pre += v;
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) {
    pre += __shfl_xor_sync(FULLM, pre, off);
    tot += __shfl_xor_sync(FULLM, tot, off);
  }
  const int len = a.seq[b];
  const long long T = (long long)tot << a.nps;
  const long long gl = T / a.min_tok;
  const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
  const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
  const long long u = ((long long)b << a.nps) + pr;
  int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
  const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
  asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11));  // the range and the gate terms are done before the wait
  d00 = __fdividef(1.f, d00); d01 = __fdividef(1.f, d01);
  d10 = __fdividef(1.f, d10); d11 = __fdividef(1.f, d11);
  asm volatile("" : "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11) :: "memory");
  gdc_wait();
  float M[2], l[2], o[2][8];
  if (__builtin_expect(c1 - c0 < 4 * KBF, 1)) {
    float2 ml[2][KBF];
    float4 xa[2][KBF], xb[2][KBF];
#pragma unroll
    for (int k = 0; k < KBF; ++k) {
      const int c = c0 + lg + 4 * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        const float4* po = reinterpret_cast<const float4*>(a.part_o + base * 64) + 2 * sub;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = a.part_ml[base + i];
          xa[i][k] = po[16 * i];
          xb[i][k] = po[16 * i + 1];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = make_float2(-1e30f, 0.f);
          xa[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          xb[i][k] = xa[i][k];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float mb = -1e30f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[i][k].x);
      float ls = 0.f;
      float os[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) {
        const float w = ex2(ml[i][k].x - mb);
        ls += w * ml[i][k].y;
        os[0] += w * xa[i][k].x; os[1] += w * xa[i][k].y; os[2] += w * xa[i][k].z; os[3] += w * xa[i][k].w;
        os[4] += w * xb[i][k].x; os[5] += w * xb[i][k].y; os[6] += w * xb[i][k].z; os[7] += w * xb[i][k].w;
      }
      M[i] = mb;
      l[i] = ls;
#pragma unroll
      for (int k = 0; k < 8; ++k) o[i][k] = os[k];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) comb16_generic(a, u, c0, c1, r + i, lg, sub, M[i], l[i], o[i]);
  }
  __nv_bfloat16* orow = a.out + (long long)tok * a.Hq * 64 + h * 64;
  comb16_tail(M[0], l[0], o[0], lane, lg, sub, vsc, a.eps, d00, d01, orow);
  comb16_tail(M[1], l[1], o[1], lane, lg, sub, vsc, a.eps, d10, d11, orow + 64);
}

extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / 16, 1, 1);  // a CTA = the 16 rows of one (token, KV pair): Hq is a multiple of 16
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, att_comb16<2>, a);
  return (int)cudaGetLastError();
}
""")
_COMB_CPP_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream);
extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream);

int64_t att_comb(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor seq, torch::Tensor qkv, torch::Tensor vs,
                 torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t qkv_stride,
                 int64_t gate_off, int64_t grid, int64_t min_tok, double eps, int64_t pdl, int64_t rpc, int64_t lpad) {
  return att_comb_launch(part_o.data_ptr(), part_ml.data_ptr(), seq.data_ptr(), qkv.data_ptr(), vs.data_ptr(),
                         out.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)qkv_stride, (int)gate_off, (int)grid,
                         (int)min_tok, (float)eps, (int)pdl, (int)rpc, (int)lpad,
                         (void*)at::cuda::getCurrentCUDAStream().stream());
}

int64_t att_comb16(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor seq, torch::Tensor qkv, torch::Tensor vs,
                   torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t qkv_stride,
                   int64_t gate_off, int64_t grid, int64_t min_tok, double eps, int64_t pdl, int64_t lpad) {
  return att_comb16_launch(part_o.data_ptr(), part_ml.data_ptr(), seq.data_ptr(), qkv.data_ptr(), vs.data_ptr(),
                           out.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)qkv_stride, (int)gate_off, (int)grid,
                           (int)min_tok, (float)eps, (int)pdl, (int)lpad,
                           (void*)at::cuda::getCurrentCUDAStream().stream());
}
"""

_AD027_EXT = {}
_AD027_RPC8_SRC = (r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define FULLM 0xffffffffu
struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
};

"""
    + _COMB_DEVICE_HELPERS_SRC
    + r"""// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
template <int RPC, bool FIX = false>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs input) {
  CombArgs a = input;
  if constexpr (FIX) { a.L = 8; a.rows = 128; a.Hq = 16; a.nps = 0; a.min_tok = 256; a.grid = 132; }

  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    d0 = __fdividef(1.f, d0);
    d1 = __fdividef(1.f, d1);
    asm volatile("" : "+f"(d0), "+f"(d1) :: "memory");
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);  // partial rows per unit: the token slots of the main kernel's layout (ATT-034: 8 for padded blocks)
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / rpc, 1, 1);
  cfg.blockDim = dim3(rpc >= 2 ? 32 * rpc : 256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (rpc == 8) { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb<8, true>, a); else cudaLaunchKernelEx(&cfg, att_comb<8>, a); }
  else if (rpc == 4) { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb<4, true>, a); else cudaLaunchKernelEx(&cfg, att_comb<4>, a); }
  else if (rpc == 2) { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb<2, true>, a); else cudaLaunchKernelEx(&cfg, att_comb<2>, a); }
  else { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb<1, true>, a); else cudaLaunchKernelEx(&cfg, att_comb<1>, a); }
  return (int)cudaGetLastError();
}

// ===== ATT-052 =====
// ATT-052: the verify-32 combine in ONE wave (defined last: every earlier kernel keeps its place in the module).
// att_comb<8> runs a warp per (token, q head) row: 512 CTAs of 256 threads at 111 registers fit 2 per SM (264 slots), so 248 CTAs form a
// second wave behind the first wave's merges. att_comb16 gives a warp TWO rows (a CTA = the 16 q heads of one (token, KV pair); they
// share the range arithmetic), launches 256 CTAs and is bounded to 128 registers, so every CTA is resident while the main kernel's last
// CTAs finish. Per row the arithmetic is att_comb<8>'s, operation for operation (the outputs are bitwise equal):
//   * lane group g (8 lanes) merges the partials c0 + g + 4 k. When a row has at most 4 * KBF partials every lane group has at most KBF
//     real ones, and att_comb's KB = 8 batch is those KBF slots plus masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l
//     and O (weight 0, or 1 when every slot of the batch is masked): the fast path merges the KBF slots of both rows with all loads in
//     flight together. Rows with more partials run att_comb's own batch loop;
//   * the butterfly over the 4 lane groups, vsc / l, RMSNorm and sigmoid(gate) are att_comb's. att_comb read the finished row from lane
//     group 0 only: here lane group 0's l and O are broadcast and each lane group finishes one of the row's four bf16 pairs; the
//     1 + exp(-gate) of the lane's pair does not depend on the partials and is computed before the wait.
__device__ __forceinline__ void comb16_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo,
                                               float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;  // att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void comb16_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1,
                                            __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr * d0, x1 * rr * d1);
}

template <int KBF>
__global__ void __launch_bounds__(256, 2) att_comb16(const CombArgs a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rid = blockIdx.x * 16 + warp * 2;  // the warp's first row (token tok, head h); its second row is head h + 1
  const int tok = rid / a.Hq, h = rid - tok * a.Hq;
  const int b = tok / a.L, j = tok - b * a.L;
  const int pr = h >> 4, r = j * 16 + (h & 15);
  const int lg = lane >> 3, sub = lane & 7;
  // the gate pair of this lane (dims 8 sub + 2 lg, + 1) of each row; 1 + exp(-gate) is an input-only term
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[32]);
  float d00 = 1.f + __expf(-g0.x), d01 = 1.f + __expf(-g0.y), d10 = 1.f + __expf(-g1.x), d11 = 1.f + __expf(-g1.y);
  int pre = 0, tot = 0;
  for (int i = lane; i < a.B; i += 32) {
    const int v = a.seq[i];
    tot += v;
    if (i < b) pre += v;
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) {
    pre += __shfl_xor_sync(FULLM, pre, off);
    tot += __shfl_xor_sync(FULLM, tot, off);
  }
  const int len = a.seq[b];
  const long long T = (long long)tot << a.nps;
  const long long gl = T / a.min_tok;
  const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
  const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
  const long long u = ((long long)b << a.nps) + pr;
  int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
  const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
  asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11));  // the range and the gate terms are done before the wait
  d00 = __fdividef(1.f, d00); d01 = __fdividef(1.f, d01);
  d10 = __fdividef(1.f, d10); d11 = __fdividef(1.f, d11);
  asm volatile("" : "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11) :: "memory");
  gdc_wait();
  float M[2], l[2], o[2][8];
  if (__builtin_expect(c1 - c0 < 4 * KBF, 1)) {
    float2 ml[2][KBF];
    float4 xa[2][KBF], xb[2][KBF];
#pragma unroll
    for (int k = 0; k < KBF; ++k) {
      const int c = c0 + lg + 4 * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        const float4* po = reinterpret_cast<const float4*>(a.part_o + base * 64) + 2 * sub;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = a.part_ml[base + i];
          xa[i][k] = po[16 * i];
          xb[i][k] = po[16 * i + 1];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = make_float2(-1e30f, 0.f);
          xa[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          xb[i][k] = xa[i][k];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float mb = -1e30f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[i][k].x);
      float ls = 0.f;
      float os[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) {
        const float w = ex2(ml[i][k].x - mb);
        ls += w * ml[i][k].y;
        os[0] += w * xa[i][k].x; os[1] += w * xa[i][k].y; os[2] += w * xa[i][k].z; os[3] += w * xa[i][k].w;
        os[4] += w * xb[i][k].x; os[5] += w * xb[i][k].y; os[6] += w * xb[i][k].z; os[7] += w * xb[i][k].w;
      }
      M[i] = mb;
      l[i] = ls;
#pragma unroll
      for (int k = 0; k < 8; ++k) o[i][k] = os[k];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) comb16_generic(a, u, c0, c1, r + i, lg, sub, M[i], l[i], o[i]);
  }
  __nv_bfloat16* orow = a.out + (long long)tok * a.Hq * 64 + h * 64;
  comb16_tail(M[0], l[0], o[0], lane, lg, sub, vsc, a.eps, d00, d01, orow);
  comb16_tail(M[1], l[1], o[1], lane, lg, sub, vsc, a.eps, d10, d11, orow + 64);
}

extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / 16, 1, 1);  // a CTA = the 16 rows of one (token, KV pair): Hq is a multiple of 16
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, att_comb16<2>, a);
  return (int)cudaGetLastError();
}
""")
_AD027_COMB16_SRC = (r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define FULLM 0xffffffffu
struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
};

"""
    + _COMB_DEVICE_HELPERS_SRC
    + r"""// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
template <int RPC>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs a) {
  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    d0 = __fdividef(1.f, d0);
    d1 = __fdividef(1.f, d1);
    asm volatile("" : "+f"(d0), "+f"(d1) :: "memory");
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);  // partial rows per unit: the token slots of the main kernel's layout (ATT-034: 8 for padded blocks)
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / rpc, 1, 1);
  cfg.blockDim = dim3(rpc >= 2 ? 32 * rpc : 256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (rpc == 8) cudaLaunchKernelEx(&cfg, att_comb<8>, a);
  else if (rpc == 4) cudaLaunchKernelEx(&cfg, att_comb<4>, a);
  else if (rpc == 2) cudaLaunchKernelEx(&cfg, att_comb<2>, a);
  else cudaLaunchKernelEx(&cfg, att_comb<1>, a);
  return (int)cudaGetLastError();
}

// ===== ATT-052 =====
// ATT-052: the verify-32 combine in ONE wave (defined last: every earlier kernel keeps its place in the module).
// att_comb<8> runs a warp per (token, q head) row: 512 CTAs of 256 threads at 111 registers fit 2 per SM (264 slots), so 248 CTAs form a
// second wave behind the first wave's merges. att_comb16 gives a warp TWO rows (a CTA = the 16 q heads of one (token, KV pair); they
// share the range arithmetic), launches 256 CTAs and is bounded to 128 registers, so every CTA is resident while the main kernel's last
// CTAs finish. Per row the arithmetic is att_comb<8>'s, operation for operation (the outputs are bitwise equal):
//   * lane group g (8 lanes) merges the partials c0 + g + 4 k. When a row has at most 4 * KBF partials every lane group has at most KBF
//     real ones, and att_comb's KB = 8 batch is those KBF slots plus masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l
//     and O (weight 0, or 1 when every slot of the batch is masked): the fast path merges the KBF slots of both rows with all loads in
//     flight together. Rows with more partials run att_comb's own batch loop;
//   * the butterfly over the 4 lane groups, vsc / l, RMSNorm and sigmoid(gate) are att_comb's. att_comb read the finished row from lane
//     group 0 only: here lane group 0's l and O are broadcast and each lane group finishes one of the row's four bf16 pairs; the
//     1 + exp(-gate) of the lane's pair does not depend on the partials and is computed before the wait.
__device__ __forceinline__ void comb16_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo,
                                               float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;  // att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void comb16_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1,
                                            __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr * d0, x1 * rr * d1);
}

template <int KBF, bool FIX = false>
__global__ void __launch_bounds__(256, 2) att_comb16(const CombArgs input) {
  CombArgs a = input;
  if constexpr (FIX) { a.L = 8; a.rows = 128; a.Hq = 16; a.nps = 0; a.min_tok = 256; a.grid = 132; }

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rid = blockIdx.x * 16 + warp * 2;  // the warp's first row (token tok, head h); its second row is head h + 1
  const int tok = rid / a.Hq, h = rid - tok * a.Hq;
  const int b = tok / a.L, j = tok - b * a.L;
  const int pr = h >> 4, r = j * 16 + (h & 15);
  const int lg = lane >> 3, sub = lane & 7;
  // the gate pair of this lane (dims 8 sub + 2 lg, + 1) of each row; 1 + exp(-gate) is an input-only term
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[32]);
  float d00 = 1.f + __expf(-g0.x), d01 = 1.f + __expf(-g0.y), d10 = 1.f + __expf(-g1.x), d11 = 1.f + __expf(-g1.y);
  int pre = 0, tot = 0;
  for (int i = lane; i < a.B; i += 32) {
    const int v = a.seq[i];
    tot += v;
    if (i < b) pre += v;
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) {
    pre += __shfl_xor_sync(FULLM, pre, off);
    tot += __shfl_xor_sync(FULLM, tot, off);
  }
  const int len = a.seq[b];
  const long long T = (long long)tot << a.nps;
  const long long gl = T / a.min_tok;
  const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
  const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
  const long long u = ((long long)b << a.nps) + pr;
  int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
  const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
  asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11));  // the range and the gate terms are done before the wait
  d00 = __fdividef(1.f, d00); d01 = __fdividef(1.f, d01);
  d10 = __fdividef(1.f, d10); d11 = __fdividef(1.f, d11);
  asm volatile("" : "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11) :: "memory");
  gdc_wait();
  float M[2], l[2], o[2][8];
  if (__builtin_expect(c1 - c0 < 4 * KBF, 1)) {
    float2 ml[2][KBF];
    float4 xa[2][KBF], xb[2][KBF];
#pragma unroll
    for (int k = 0; k < KBF; ++k) {
      const int c = c0 + lg + 4 * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        const float4* po = reinterpret_cast<const float4*>(a.part_o + base * 64) + 2 * sub;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = a.part_ml[base + i];
          xa[i][k] = po[16 * i];
          xb[i][k] = po[16 * i + 1];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = make_float2(-1e30f, 0.f);
          xa[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          xb[i][k] = xa[i][k];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float mb = -1e30f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[i][k].x);
      float ls = 0.f;
      float os[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) {
        const float w = ex2(ml[i][k].x - mb);
        ls += w * ml[i][k].y;
        os[0] += w * xa[i][k].x; os[1] += w * xa[i][k].y; os[2] += w * xa[i][k].z; os[3] += w * xa[i][k].w;
        os[4] += w * xb[i][k].x; os[5] += w * xb[i][k].y; os[6] += w * xb[i][k].z; os[7] += w * xb[i][k].w;
      }
      M[i] = mb;
      l[i] = ls;
#pragma unroll
      for (int k = 0; k < 8; ++k) o[i][k] = os[k];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) comb16_generic(a, u, c0, c1, r + i, lg, sub, M[i], l[i], o[i]);
  }
  __nv_bfloat16* orow = a.out + (long long)tok * a.Hq * 64 + h * 64;
  comb16_tail(M[0], l[0], o[0], lane, lg, sub, vsc, a.eps, d00, d01, orow);
  comb16_tail(M[1], l[1], o[1], lane, lg, sub, vsc, a.eps, d10, d11, orow + 64);
}

extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / 16, 1, 1);  // a CTA = the 16 rows of one (token, KV pair): Hq is a multiple of 16
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb16<2, true>, a); else cudaLaunchKernelEx(&cfg, att_comb16<2>, a); }
  return (int)cudaGetLastError();
}
""")

def _ad027_extension(role, source):
    if role not in _AD027_EXT:
        name = "ad023_comb_" + hashlib.sha1((source + _COMB_CPP_SRC).encode()).hexdigest()[:12]
        _AD027_EXT[role] = load_inline(name=name, cpp_sources=_COMB_CPP_SRC, cuda_sources=source,
            functions=["att_comb", "att_comb16"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _AD027_EXT[role]

def _ad027_choice(batch, length, hq, hkv, grid, min_tok, device):
    rpc = _comb_rpc(batch * length * hq, batch, device)
    if rpc == 8 and length == 8 and hq == 16 and hkv == 2 and grid == 132 and min_tok == 256:
        return _ad027_extension("rpc8", _AD027_RPC8_SRC)
    return _comb_ext()


_COMB_EXT = []
def _comb_ext():
    if not _COMB_EXT:
        name = "ad023_comb_" + hashlib.sha1((_COMB_CUDA_SRC + _COMB_CPP_SRC).encode()).hexdigest()[:12]
        _COMB_EXT.append(load_inline(name=name, cpp_sources=_COMB_CPP_SRC, cuda_sources=_COMB_CUDA_SRC,
                                    functions=["att_comb", "att_comb16"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    return _COMB_EXT[0]

_EXT = []


def _ext():
    if not _EXT:
        name = "okc_att053e_" + hashlib.sha1((_CUDA_SRC + _CPP_SRC).encode()).hexdigest()[:12]
        _EXT.append(load_inline(name=name, cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC,
                                functions=["att_main", "att_comb", "att_comb16"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    return _EXT[0]


_AD062_SRC = r"""#define launch_watt ad098_c_launch_watt
#define att_wkern ad098_c_att_wkern

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define ATT_TN 128
#define FULLM 0xffffffffu
#define ATT017_V_GTHR 60000.0f
#define ATT017_V_LAZY 10.0f
#define ATT017_V_MARGP 6.0f
#define ATT017_V_MARGR 6.0f
// ATT-014 helpers. opaque_trunc: the truncation of a value LLVM knows nothing about (the comparisons of span in the producer / consumer
// are canonicalized by the kind of instruction that defines it). ballot_imm: a warp ballot with an immediate member mask.
__device__ __forceinline__ int opaque_trunc(long long x) {
  asm volatile("" : "+l"(x));
  return (int)x;
}
__device__ __forceinline__ unsigned ballot_imm(bool p) {
  unsigned r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n vote.sync.ballot.b32 %0, q, 0xffffffff;\n}\n" : "=r"(r) : "r"((int)p));
  return r;
}

struct AttArgs {
  const uint8_t* q8;
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;
  const float* ks;
  float* part_o;
  float2* part_ml;
  int B, Hq, page, max_pages, nps, rowstride, min_tok;
  float qk_scale;
  int Lr;  // ATT-034: real tokens per request of a padded verify block (PADL instances only; 8 slots)
  // ATT-048 (fused-prologue instances only): the inputs the folded prologue reads
  const __nv_bfloat16* qkv;  // [tokens][qkv_stride]: q (16 x 64) | k (2 x 64) | v (2 x 64) | gate
  const long long* loc;      // cache_loc [tokens]
  const float* vs;           // v_scale
  int qkv_stride;            // elements
};

struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(uint32_t d, const void* s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
}
__device__ __forceinline__ void cpa16z(uint32_t d, const void* s) {  // 16 zero bytes, nothing read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(0) : "memory");
}
__device__ __forceinline__ void cpa16s(uint32_t d, const void* s, int bytes) {  // bytes 16 or 0 (zero fill)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cpa4(uint32_t d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(s) : "memory");
}
// the barrier's phase completes once all of this thread's earlier cp.async copies have landed (count = producer threads)
__device__ __forceinline__ void cpa_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  }
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
// bytes (x0, x1, x2, x3) as e4m3, x0 in the lowest byte
__device__ __forceinline__ uint32_t pk4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// ATT-010: e4m3x2 halves -> f16x2 and the native f16 HMMA the sm_90 lowering of mma8 is made of (see mma8h).
__device__ __forceinline__ uint32_t cvt_lo(uint32_t x) {  // bytes 0, 1 of x as f16x2 (exact)
  uint32_t d;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n}\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt_hi(uint32_t x) {  // bytes 2, 3
  uint32_t d;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, hi;\n}\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ void hmma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// mma8 with the A operand pre-unpacked (l* = bytes 0,1 of each A register as f16x2, h* = bytes 2,3): C + (hi.Bhi + lo.Blo), the order
// of the sm_90 lowering of mma.m16n8k32.e4m3 (two f16 HMMAs chained from zero, then one FP32 add into C): bitwise the same result
__device__ __forceinline__ void mma8h(float* c, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3, uint32_t h0, uint32_t h1,
                                      uint32_t h2, uint32_t h3, uint32_t b0, uint32_t b1) {
  float r[4] = {0.f, 0.f, 0.f, 0.f};
  hmma16(r, l0, l1, l2, l3, cvt_lo(b0), cvt_lo(b1));
  hmma16(r, h0, h1, h2, h3, cvt_hi(b0), cvt_hi(b1));
  c[0] += r[0];
  c[1] += r[1];
  c[2] += r[2];
  c[3] += r[3];
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

struct It {
  int u, t, x;  // unit (request * npair + pair), token offset in the unit, position from the CTA's first token
};

// ATT-005 fixed-geometry range setup (template argument GC > 0 of att_kern / att_verws / att_comb). The host checks: B <= 32,
// Hkv 2 (one KV pair per request, so units are sequences), Hq 16, grid == GC and GC * B * (longest cache length) < 2^32. Lane i
// of every warp holds request i's length v: the scan, the batch total, the CTA's share [lo, hi) of the concatenated ranges and
// its first (request, offset) come from shuffles and one ballot -- no shared-memory round trip, no barrier and, when the batch
// is long enough for the whole grid (total >= GC * min_tok, the common case), no run-time division.
struct FxRange {
  int span, bl, t;
  bool ok;
};
template <int GC>
__device__ __forceinline__ FxRange fx_range(const AttArgs& a, int lane, int c, int v) {
  int incl = v, wi = (v + 127) / 128;
  const int nw = wi;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(FULLM, incl, o);
    const int w = __shfl_up_sync(FULLM, wi, o);
    if (lane >= o) { incl += n; wi += w; }
  }
  const uint32_t tot = (uint32_t)__shfl_sync(FULLM, incl, 31);
  const uint32_t wt = (uint32_t)__shfl_sync(FULLM, wi, 31);
  const uint32_t excl = (uint32_t)(incl - v), wx = (uint32_t)(wi - nw);
  uint32_t lo, hi;
  FxRange r;
  r.ok = true;
  if (__builtin_expect((unsigned long long)tot >= (unsigned long long)GC * (unsigned)a.min_tok, 1)) {
    lo = (uint32_t)c * wt / GC;
    hi = (uint32_t)(c + 1) * wt / GC;
  } else {
    const uint32_t G = max(1u, tot / (uint32_t)a.min_tok);
    if ((uint32_t)c >= G) { r.ok = false; r.span = r.bl = r.t = 0; return r; }
    lo = (uint32_t)c * wt / G;
    hi = (uint32_t)(c + 1) * wt / G;
  }
  const unsigned ml = __ballot_sync(FULLM, lane >= 1 && lane < a.B && wx <= lo);
  const unsigned mh = __ballot_sync(FULLM, lane >= 1 && lane < a.B && wx <= hi);
  r.bl = __popc(ml);
  const int bh = __popc(mh);
  r.t = (int)(128u * (lo - __shfl_sync(FULLM, wx, r.bl)));
  const uint32_t lo_token = __shfl_sync(FULLM, excl, r.bl) + r.t;
  const uint32_t hi_local = min((uint32_t)__shfl_sync(FULLM, v, bh), 128u * (hi - __shfl_sync(FULLM, wx, bh)));
  const uint32_t hi_token = __shfl_sync(FULLM, excl, bh) + hi_local;
  r.span = (int)(hi_token - lo_token);
  return r;
}

// Per q_len: L_ = 1 (decode: 4 warps, 16 rows = the pair's 16 q heads) or 8 (verify: 8 warps, 128 rows).
template <int L_> struct KCfg {
  static constexpr int NW = (L_ == 1) ? 4 : 8;
  static constexpr int NTHR = NW * 32;
  static constexpr int QB = 16 * L_ * 64;                     // FP8 q bytes of one unit
  static constexpr int SST = 32768 + QB;                      // stage: [K 16 KB | V 16 KB | q]
  static constexpr int SCR = (L_ == 1) ? 16 * 68 : 4 * 32 * 68;  // merge scratch (floats)
  static constexpr int NML = (L_ == 1) ? 64 : 256;            // per-warp row max / sum slots (floats each)
};
template <int L_, int S> constexpr size_t smem_fixed() {
  return (size_t)S * (KCfg<L_>::SST + ATT_TN * 4) + (size_t)(KCfg<L_>::SCR + 2 * KCfg<L_>::NML) * 4;
}

// One persistent CTA per equal share of the concatenated (request, kv pair) token ranges, as tiles of <= 128 tokens
// that never straddle a unit. Ring of S stages, each 128 B token row with its 16 B chunks XOR-swizzled by (row & 7).
// Decode: warp w of 4 owns tokens 32w..32w+31 of every tile and all 16 rows (block-diagonal Q over the pair's two kv
// heads); P.V transposed (O^T = V^T P^T) so P^T comes straight from the score registers. Verify: warp w of 8 owns kv
// head w>>2, rows 32*((w>>1)&1).. of its 64 (8 heads x 8 positions) and tokens 64*(w&1).. of every tile.
// Per segment (CTA, unit): one FP32 partial (rows x 64, row max in log2 units, row sum of 2^8-scaled weights).
// MODE 0: attention; MODE 1: the memory stream alone (no math, no output).
// GC > 0: fixed-geometry instance (fx_range above); GC == 0: the generic kernel.
template <int L_, int S, int MODE, bool P1, int GC = 0>
__global__ void __launch_bounds__(KCfg<L_>::NTHR, 1) att_kern(const AttArgs a) {
  using C = KCfg<L_>;
  constexpr int NTHR = C::NTHR, SST = C::SST, D = S - 1;
  constexpr bool FX = GC > 0;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sKV = smem;
  int* sIdx = reinterpret_cast<int*>(smem + S * SST);
  float* sScr = reinterpret_cast<float*>(sIdx + S * ATT_TN);
  float* sM = sScr + C::SCR;
  float* sL = sM + C::NML;
  int* sLen = reinterpret_cast<int*>(sL + C::NML);
  int* sPre = sLen + a.B;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (MODE == 0) gdc_launch();
  const int c = blockIdx.x;
  const int nps = FX ? 0 : a.nps, npm = (1 << nps) - 1;
  const int RS = FX ? 128 : a.rowstride, HQ = FX ? 16 : a.Hq;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  if constexpr (FX) {
    const int v = (lane < a.B) ? a.seq[lane] : 0;
    if (L_ == 1)
      for (int i = tid; i < C::SCR; i += NTHR) sScr[i] = 0.f;  // independent of v: runs in the shadow of the length load
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();  // sLen and the zeroed merge scratch
  } else {
    for (int i = tid; i < a.B; i += NTHR) sLen[i] = a.seq[i];
    if (L_ == 1)
      for (int i = tid; i < C::SCR; i += NTHR) sScr[i] = 0.f;
    __syncthreads();
    if (warp == 0) {
      int carry = 0;
      for (int base = 0; base < a.B; base += 32) {
        int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int n = __shfl_up_sync(FULLM, v, o);
          if (lane >= o) v += n;
        }
        if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
        carry += __shfl_sync(FULLM, v, 31);
      }
      if (lane == 0) sPre[0] = 0;
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    const long long gl = T / a.min_tok;
    const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
    if (c >= G) return;
    const long long lo = (long long)c * T / G;
    span_v = (int)((long long)(c + 1) * T / G - lo);
    int bl = 0, bh = a.B;
    while (bh - bl > 1) {
      const int md = (bl + bh) >> 1;
      if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
    }
    const long long off = lo - ((long long)sPre[bl] << nps);
    const int len0 = sLen[bl];
    const int p0 = (int)(off / len0);
    it0_v.u = (bl << nps) + p0;
    it0_v.t = (int)(off - (long long)p0 * len0);
    it0_v.x = 0;
  }
  const int span = span_v;
  const It it0 = it0_v;
  const float qks = a.qk_scale * a.ks[0];

  auto cnt_of = [&](const It& it) -> int {
    const int len = sLen[it.u >> nps];
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = sLen[it.u >> nps];
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };
  auto issue_idx = [&](const It& it, int slot) {
    if (it.x < span) {
      const int n = cnt_of(it);
      if (tid < n) {
        const int tt = it.t + tid;
        const int* src = a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page);
        cpa4(su32(sIdx + slot * ATT_TN + tid), src);
      }
    }
  };
  auto issue_data = [&](const It& it, int stg) {
    if (it.x < span) {
      constexpr int RP = NTHR / 8;  // token rows per pass
      const int n = cnt_of(it);
      const bool first = (it.x == 0) || (it.t == 0);
      const int b = it.u >> nps, pr = it.u & npm;
      const int ch = tid & 7, r0 = tid >> 3;
      const uint8_t* kb = a.kc + pr * 128 + ch * 16;
      const uint8_t* vb = a.vc + pr * 128 + ch * 16;
      uint8_t* st = sKV + stg * SST;
      const uint32_t dk = su32(st) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      const int* ix = sIdx + stg * ATT_TN + r0;
#pragma unroll
      for (int j = 0; j < ATT_TN / RP; ++j) {
        const int i = r0 + RP * j;
        const uint32_t d = dk + j * RP * 128;
        const bool ok = i < n;
        const int e = ok ? ix[RP * j] : 0;
        // 32-bit byte offsets: the host routes caches of 4 GB or more to FA3
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((it.t + i) % a.page)) * (uint32_t)RS;
        cpa16s(d, kb + off, ok ? 16 : 0);
        cpa16s(d + 16384, vb + off, ok ? 16 : 0);
      }
      if (MODE == 0 && first) {
        if (L_ == 1) {
          if (tid < 64) cpa16(su32(st + 32768 + tid * 16), a.q8 + ((long long)b * HQ + 16 * pr) * 64 + tid * 16);
        } else {
          // q rows of the unit as [kv head][position][head in group][64 B]
          for (int ci = tid; ci < 16 * L_ * 4; ci += NTHR) {
            const int j = ci >> 6, h16 = (ci >> 2) & 15, part = ci & 3;
            const uint8_t* src = a.q8 + (((long long)b * L_ + j) * HQ + 16 * pr + h16) * 64 + part * 16;
            cpa16(su32(st + 32768 + ((h16 >> 3) * (8 * L_) + j * 8 + (h16 & 7)) * 64 + part * 16), src);
          }
        }
      }
    }
  };

  // Ring schedule: commit group g holds the data of tile g and the page-table entries of tile g + D; the entries of
  // tiles 0..D-1 come first in their own group. Tile g uses stage g % S and index slot g % S.
  It iI = it0, iD = it0, iC = it0;
  for (int j = 0; j < D; ++j) { issue_idx(iI, j); adv(iI); }
  cpa_commit();
  gdc_wait();  // the prologue's q rows and new cache rows are complete and visible past this point
  cpa_wait<0>();
  __syncthreads();
  for (int j = 0; j < D; ++j) {
    if (j) __syncthreads();  // index slot (j + D) % S held tile j - 1's entries, read in the previous step
    issue_data(iD, j);
    adv(iD);
    issue_idx(iI, (j + D) % S);
    adv(iI);
    cpa_commit();
  }

  // consumer state
  constexpr int NQA = (L_ == 1) ? 8 : 16;
  constexpr int NR = (L_ == 1) ? 2 : 4;      // rows per thread (softmax)
  constexpr int NACC = (L_ == 1) ? 8 : 16;   // accumulator fragments
  uint32_t qa[NQA];
  float mrow[NR], lrow[NR];
  float acc[NACC][4];
#pragma unroll
  for (int k = 0; k < NQA; ++k) qa[k] = 0u;
  uint32_t qlo[8], qhi[8];  // L_ == 1: the f16 halves of the q fragments (ATT-010)
#pragma unroll
  for (int k = 0; k < 8; ++k) qlo[k] = qhi[k] = 0u;
#pragma unroll
  for (int k = 0; k < NR; ++k) { mrow[k] = -1e30f; lrow[k] = 0.f; }
#pragma unroll
  for (int g = 0; g < NACC; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;

  const int sw = lane & 7, mi = lane >> 3, a4 = lane & 3, g4 = lane >> 2;
  int stg = 0;
#pragma unroll 1
  while (iC.x < span) {
    cpa_wait<D - 1>();
    __syncthreads();
    {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }
    const int n = cnt_of(iC);
    const int lenC = sLen[iC.u >> nps];
    const bool first = (iC.x == 0) || (iC.t == 0);
    const bool last = (iC.t + n == lenC) || (iC.x + n == span);
    if (MODE == 0) {
      uint8_t* st = sKV + stg * SST;
      const uint32_t sK = su32(st);
      const uint32_t sV = sK + 16384;
      if (L_ == 1) {
        // ------------------------------------------------------------------------------------------ decode
        if (first) {
          const uint32_t q = su32(st + 32768) + g4 * 64 + a4 * 4;
          qa[0] = lds32(q);
          qa[1] = lds32(q + 16);
          qa[2] = lds32(q + 32);
          qa[3] = lds32(q + 48);
          qa[4] = lds32(q + 512);
          qa[5] = lds32(q + 528);
          qa[6] = lds32(q + 544);
          qa[7] = lds32(q + 560);
#pragma unroll
          for (int k = 0; k < 8; ++k) { qlo[k] = cvt_lo(qa[k]); qhi[k] = cvt_hi(qa[k]); }
          mrow[0] = mrow[1] = -1e30f;
          lrow[0] = lrow[1] = 0.f;
#pragma unroll
          for (int g = 0; g < 8; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;
        }
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        const uint32_t kb = sK + (warp * 32 + sw) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t b0, b1, b2, b3;
          ldsm4(kb + j * 1024 + ((mi ^ sw) << 4), b0, b1, b2, b3);
          mma8h(s[j], qlo[0], 0u, qlo[1], 0u, qhi[0], 0u, qhi[1], 0u, b0, b1);
          mma8h(s[j], qlo[2], 0u, qlo[3], 0u, qhi[2], 0u, qhi[3], 0u, b2, b3);
          ldsm4(kb + j * 1024 + (((4 + mi) ^ sw) << 4), b0, b1, b2, b3);
          mma8h(s[j], 0u, qlo[4], 0u, qlo[5], 0u, qhi[4], 0u, qhi[5], b0, b1);
          mma8h(s[j], 0u, qlo[6], 0u, qlo[7], 0u, qhi[6], 0u, qhi[7], b2, b3);
        }
        if (n < ATT_TN) {
          const int tb = warp * 32 + a4 * 2;
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e)
              if (tb + j * 8 + e >= n) { s[j][e] = -INFINITY; s[j][2 + e] = -INFINITY; }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
          mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
        const float mn0 = fmaxf(mrow[0], mx0 * qks), mn1 = fmaxf(mrow[1], mx1 * qks);
        const float al0 = ex2(mrow[0] - mn0), al1 = ex2(mrow[1] - mn1);
        mrow[0] = mn0;
        mrow[1] = mn1;
        const float nb0 = 8.f - mn0, nb1 = 8.f - mn1;  // P scaled by 2^8: e4m3 keeps 8 more binades of small weights
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            s[j][e] = ex2(fmaf(s[j][e], qks, nb0));
            s[j][2 + e] = ex2(fmaf(s[j][2 + e], qks, nb1));
            ps0 += s[j][e];
            ps1 += s[j][2 + e];
          }
        }
        lrow[0] = lrow[0] * al0 + ps0;
        lrow[1] = lrow[1] * al1 + ps1;
        if (__any_sync(FULLM, (al0 != 1.f) || (al1 != 1.f))) {  // rescale only when a running max moved
          const int src = a4 * 8;
          const float a00 = __shfl_sync(FULLM, al0, src), a01 = __shfl_sync(FULLM, al0, src + 4);
          const float a10 = __shfl_sync(FULLM, al1, src), a11 = __shfl_sync(FULLM, al1, src + 4);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            acc[g][0] *= a00; acc[g][1] *= a01; acc[g][2] *= a00; acc[g][3] *= a01;
            acc[g + 4][0] *= a10; acc[g + 4][1] *= a11; acc[g + 4][2] *= a10; acc[g + 4][3] *= a11;
          }
        }
        // O^T += V^T P^T: A = V^T (16 dims x 32 tokens per chunk; ldmatrix.trans + byte permutes, token order
        // 2a, 2a+1, 8+2a, 9+2a per 16), B = P^T straight from the score accumulators in the same token order
        const uint32_t pb0 = pk4(s[0][0], s[0][1], s[1][0], s[1][1]);
        const uint32_t pb1 = pk4(s[2][0], s[2][1], s[3][0], s[3][1]);
        const uint32_t pc0 = pk4(s[0][2], s[0][3], s[1][2], s[1][3]);
        const uint32_t pc1 = pk4(s[2][2], s[2][3], s[3][2], s[3][3]);
        const uint32_t vb = sV + (warp * 32 + mi * 8 + sw) * 128;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          uint32_t r0, r1, r2, r3;
          ldsm4t(vb + ((g ^ sw) << 4), r0, r1, r2, r3);
          const uint32_t x0 = prmt(r0, r1, 0x6420u), x1 = prmt(r0, r1, 0x7531u);
          const uint32_t x2 = prmt(r2, r3, 0x6420u), x3 = prmt(r2, r3, 0x7531u);
          if (g < 4) mma8(acc[g], x0, x1, x2, x3, pb0, pb1);
          else mma8(acc[g], x0, x1, x2, x3, pc0, pc1);
        }
        if (last) {
          float lt0 = lrow[0], lt1 = lrow[1];
          lt0 += __shfl_xor_sync(FULLM, lt0, 1);
          lt0 += __shfl_xor_sync(FULLM, lt0, 2);
          lt1 += __shfl_xor_sync(FULLM, lt1, 1);
          lt1 += __shfl_xor_sync(FULLM, lt1, 2);
          if (a4 == 0) {
            sM[warp * 16 + g4] = mrow[0];
            sM[warp * 16 + 8 + g4] = mrow[1];
            sL[warp * 16 + g4] = lt0;
            sL[warp * 16 + 8 + g4] = lt1;
          }
          const int h0 = 2 * a4;
          const int de = 2 * g4;
          const long long slot = (long long)c + iC.u;
          const int row = tid >> 3, d0 = (tid & 7) * 8;
          float4* dst = reinterpret_cast<float4*>(a.part_o + (slot * 16 + row) * 64 + d0);
          // ATT-010: each warp parks its raw accumulators in its own 32 K rows of the stage it just consumed (4 KB = 16 rows x 64 floats,
          // columns XOR-swizzled by the row; nothing else reads those rows any more), one barrier, then every thread merges its 8
          // columns of one row over the four warps with the arithmetic of the serial merge it replaces (v = acc0 f0, then
          // v = fma(acc_w, f_w, v) for w = 1, 2, 3): bitwise the same partial, four barriers fewer.
          __syncwarp();  // the warp's ldmatrix reads of these rows (issued collectively) are complete before any lane overwrites them
          float* mine = reinterpret_cast<float*>(st) + warp * 1024;
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const int hb = (g >> 2) * 8, d = (g & 3) * 16 + de;
            const int r0 = hb + h0, r1 = r0 + 1;
            *reinterpret_cast<float2*>(mine + r0 * 64 + (d ^ (((r0 >> 1) & 3) << 3))) = make_float2(acc[g][0], acc[g][2]);
            *reinterpret_cast<float2*>(mine + r1 * 64 + (d ^ (((r1 >> 1) & 3) << 3))) = make_float2(acc[g][1], acc[g][3]);
          }
          __syncthreads();
          const float M = fmaxf(fmaxf(sM[row], sM[16 + row]), fmaxf(sM[32 + row], sM[48 + row]));
          const float f0 = ex2(sM[row] - M), f1 = ex2(sM[16 + row] - M), f2 = ex2(sM[32 + row] - M), f3 = ex2(sM[48 + row] - M);
          const float* base = reinterpret_cast<const float*>(st) + row * 64 + (d0 ^ (((row >> 1) & 3) << 3));
          const float4 a0 = *reinterpret_cast<const float4*>(base), a1 = *reinterpret_cast<const float4*>(base + 4);
          const float4 b0 = *reinterpret_cast<const float4*>(base + 1024), b1 = *reinterpret_cast<const float4*>(base + 1024 + 4);
          const float4 c0 = *reinterpret_cast<const float4*>(base + 2048), c1 = *reinterpret_cast<const float4*>(base + 2048 + 4);
          const float4 e0 = *reinterpret_cast<const float4*>(base + 3072), e1 = *reinterpret_cast<const float4*>(base + 3072 + 4);
          float4 r0v, r1v;
          r0v.x = fmaf(e0.x, f3, fmaf(c0.x, f2, fmaf(b0.x, f1, a0.x * f0)));
          r0v.y = fmaf(e0.y, f3, fmaf(c0.y, f2, fmaf(b0.y, f1, a0.y * f0)));
          r0v.z = fmaf(e0.z, f3, fmaf(c0.z, f2, fmaf(b0.z, f1, a0.z * f0)));
          r0v.w = fmaf(e0.w, f3, fmaf(c0.w, f2, fmaf(b0.w, f1, a0.w * f0)));
          r1v.x = fmaf(e1.x, f3, fmaf(c1.x, f2, fmaf(b1.x, f1, a1.x * f0)));
          r1v.y = fmaf(e1.y, f3, fmaf(c1.y, f2, fmaf(b1.y, f1, a1.y * f0)));
          r1v.z = fmaf(e1.z, f3, fmaf(c1.z, f2, fmaf(b1.z, f1, a1.z * f0)));
          r1v.w = fmaf(e1.w, f3, fmaf(c1.w, f2, fmaf(b1.w, f1, a1.w * f0)));
          dst[0] = r0v;
          dst[1] = r1v;
          if (tid < 16) {
            const float Mt = fmaxf(fmaxf(sM[tid], sM[16 + tid]), fmaxf(sM[32 + tid], sM[48 + tid]));
            float l = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) l += ex2(sM[w * 16 + tid] - Mt) * sL[w * 16 + tid];
            a.part_ml[slot * 16 + tid] = make_float2(Mt, l);
          }
        }
      }
    }
    adv(iC);
    stg = (stg + 1 == S) ? 0 : stg + 1;
  }
  cpa_wait<0>();
}

// ===================================================================================================================
// Verify blocks (q_len 8) on full layers: FP8 wgmma. Two consumer warpgroups (warps 0-3: the pair's first kv head,
// 4-7: the second), each owning its head's 64 rows (8 positions x 8 q heads) over every token of the tile; all 256
// threads share the cp.async producer work of the ring (as in att_kern).
//   S = Q K^T     wgmma m64n128k32 e4m3 (A = q rows from registers, B = the head's 64 B of each swizzled K row)
//   V -> f16      each thread converts one token's 64 values of its head into a double-buffered swizzled f16 tile
//                 (overlaps the QK MMAs)
//   softmax       FP32 in the accumulator layout (rows lane/4 and lane/4 + 8), causal limit inside the block
//   O += P V      wgmma m64n64k16 f16 (A = P from registers, B = the f16 V tile, MN-major), left in flight into the
//                 next tile
__device__ __forceinline__ uint64_t mdesc(uint32_t saddr, uint32_t sbo) {  // 128B swizzle, LBO unused
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) |
         ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
#define VDHI 0x40000040u  // descriptor high word: SBO 1024 B, 128B swizzle
// ATT-041: a coherent load (no .nc) of q8, which the PDL predecessor (the Triton prologue) writes. ptxas treats ld.global.nc as a read of
// immutable data and may schedule it above griddepcontrol.wait; the consumer would then read the previous call's q rows.
__device__ __forceinline__ uint32_t ldg32(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> o0; bytes 2,3 -> o1)
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& o0, uint32_t& o1) {
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(o0), "=r"(o1) : "r"(w));
}
__device__ __forceinline__ uint32_t h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void wg_qk(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
                                      int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, {%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
      : "memory");
}
// B = V_h as f16 [tokens][64 dims] (MN-major, transposed)
__device__ __forceinline__ void wg_pv(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
                                      int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
      : "memory");
}

// Warp-specialized verify kernel: warpgroup 0 = producer (cp.async into a ring of S stages, completion tracked per
// stage by an mbarrier; page-table entries through its own cp.async ring PF = S tiles ahead), warpgroups 1, 2 =
// consumers for the pair's two kv heads (as att_ver), synchronized only through the full/empty mbarriers.
// ATT-014: GC > 0 compiles the prologue for the fixed geometry (tp8, page 1, B <= 32, grid GC; the host checks it), FL picks the flow: 1 = v12's
// skeleton with cheaper arithmetic, 2 = one barrier + shuffle scan. The producer and consumer code is the same text in every instance and
// receives the same run-time values (nps, span, it0, sLen, sQks).
// ATT-018: NP selects the producer: false = ATT-001's, true = a producer warp that owns a contiguous block of 32 rows and loads its block's
// page-table entries as one contiguous 128 B line (the fixed-geometry instance only: the other geometries keep ATT-001's).
// PADL (ATT-034): a block of Lr = a.Lr in 2..7 tokens in the 8-token layout (q8 rows b * Lr + j, partial rows 16 j + head): the q of a
// token >= Lr is zero, and the causal base of the softmax mask is len - Lr. The PDL wait (dep_ok) and the mask-free run (c_end) keep the
// 8-token bounds: they only ever fire earlier / less often than the real block needs.
// ATT-048: the folded full-layer prologue, bitwise the Triton prologue (_prologue_kernel, Triton 3.8 PTX): fp32 division as div.full.f32,
// rsqrt.approx.ftz.f32, and per head row (Triton lane l: columns 2l, 2l + 1) the sum of squares s = fma(x, x, shfl.bfly(x * x, 16)), then
// s += shfl.bfly(s, 8 / 4 / 2 / 1); __fmul_rn / __fmaf_rn / __fadd_rn keep every rounding (no contraction, no reassociation)
__device__ __forceinline__ float a48_divf(float x, float y) {
  float r;
  asm("div.full.f32 %0, %1, %2;\n" : "=f"(r) : "f"(x), "f"(y));
  return r;
}
__device__ __forceinline__ float a48_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float a48_sumsq(float x) {  // one column parity of a head row, Triton's warp layout (lane l)
  float s = __fmaf_rn(x, x, __shfl_xor_sync(FULLM, __fmul_rn(x, x), 16));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 8));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 4));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 2));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 1));
  return s;
}
__device__ __forceinline__ float a48_rms(float e, float o) {  // the RMSNorm factor of this lane's columns (Triton lane = lane)
  return a48_rsqrt(__fadd_rn(a48_divf(__fadd_rn(a48_sumsq(e), a48_sumsq(o)), 64.f), 1e-5f));
}
__device__ __forceinline__ float a48_bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float a48_bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint16_t a48_e4m3x2(float lo, float hi) {  // lo -> byte 0, hi -> byte 1
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// a coherent load of the call's inputs (never .nc: plain loads stay below any barrier or wait they follow)
__device__ __forceinline__ uint32_t a48_ld32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint2 a48_ld64(const void* p) {
  uint2 v;
  asm volatile("ld.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ long long a48_ld64s(const void* p) {
  long long v;
  asm volatile("ld.global.b64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void a48_cpa8(uint32_t d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(s) : "memory");
}

template <int S, bool P1, int GC = 0, int FL = 0, bool NP = false, bool PADL = false>
__global__ void __launch_bounds__(384, 1) att_verws(const AttArgs a) {
  constexpr int L_ = 8, PF = S;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  uint8_t* sKV = smem;                                     // S x [K 16 KB | V 16 KB]
  uint8_t* sVh = smem + S * 32768;                         // [2 heads][2 buffers][128 tokens][128 B] f16
  int* sIdx = reinterpret_cast<int*>(sVh + 65536);         // PF x [16 row groups][8]
  const uint32_t barF = su32(sIdx + PF * ATT_TN), barE = barF + 8 * S;
  int* sLen = sIdx + PF * ATT_TN + 4 * S;
  int* sPre = sLen + a.B;
  float* sQks = reinterpret_cast<float*>(sPre + a.B + 1);  // the score scale, re-read inside each exp turn
  // ATT-025: the fixed-geometry instance (B <= 32) keeps 8 KB of redo scratch per consumer warp behind the last word (host: +65552 B)
  const uint32_t redo_base = GC > 0 ? ((su32(sQks + 1) + 15u) & ~15u) : 0u;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  gdc_launch();
  const int nps = a.nps, npm = (1 << nps) - 1;
  const int c = blockIdx.x;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  if constexpr (FL == 1) {
    const long long c64 = (long long)c;
    asm volatile("" ::"l"(c64));  // one sign extension of c in the dominating block, as v12's prologue computes it before the consumer
  }
  if constexpr (FL == 2) {
    // Lane i of EVERY warp loads request i's length: the scan, the total, this CTA's share [lo, hi) of the concatenated ranges and its first
    // (request, offset) come from shuffles and one ballot (fx_range, as att_kern) -- no sPre round trip, no second barrier and, when the
    // batch is long enough for the whole grid (the common case), no run-time division. The score scale and the mbarrier inits run in the
    // shadow of the length load.
    const int v = (lane < a.B) ? a.seq[lane] : 0;
    if (tid == 0) *sQks = a.qk_scale * a.ks[0];
    if (tid == 0) {
      for (int s = 0; s < S; ++s) {
        mbar_init(barF + 8 * s, 128);
        mbar_init(barE + 8 * s, 8);
      }
    }
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();  // sLen and the mbarrier inits
  } else {
    for (int i = tid; i < a.B; i += 384) sLen[i] = a.seq[i];
    if (tid == 0) *sQks = a.qk_scale * a.ks[0];
    if (tid == 0) {
      for (int s = 0; s < S; ++s) {
        mbar_init(barF + 8 * s, 128);
        mbar_init(barE + 8 * s, 8);
      }
    }
    __syncthreads();
    if (warp == 0) {
      if constexpr (FL == 1) {
        // inclusive prefix of the (<= 32) lengths by broadcast loads: no shuffles, so no out-of-line collective stubs
        uint32_t acc = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) acc += (j <= lane && j < a.B) ? (uint32_t)sLen[j] : 0u;
        if (lane < a.B) sPre[lane + 1] = (int)acc;
        if (lane == 0) sPre[0] = 0;
      } else {
        int carry = 0;
        for (int base = 0; base < a.B; base += 32) {
          int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(FULLM, v, o);
            if (lane >= o) v += n;
          }
          if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
          carry += __shfl_sync(FULLM, v, 31);
        }
        if (lane == 0) sPre[0] = 0;
      }
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    if constexpr (FL == 1) {
      // constant-divisor shares when the batch fills the grid (T >= GC * min_tok, the common case), run-time divisors otherwise; one
      // request per unit (Hkv 2), so the request holding lo is the number of lanes whose exclusive prefix is <= lo, and its offset needs
      // no division
      long long lo, hi;
      if (__builtin_expect(T >= (long long)GC * a.min_tok, 1)) {
        lo = (long long)c * T / GC;
        hi = (long long)(c + 1) * T / GC;
      } else {
        const long long G = max(1ll, T / a.min_tok);
        if ((long long)c >= G) return;
        lo = (long long)c * T / G;
        hi = (long long)(c + 1) * T / G;
      }
      const bool inrange = lane >= 1 && lane < a.B && (long long)sPre[lane] <= lo;
      const int bl = __popc(ballot_imm(inrange));
      span_v = (int)(hi - lo);
      it0_v.u = bl;
      it0_v.t = (int)(lo - (long long)sPre[bl]);
      asm volatile("" : "+r"(span_v), "+r"(it0_v.u), "+r"(it0_v.t));  // no value-range facts about the interface values
      span_v = opaque_trunc((long long)span_v);
    } else {
      const long long gl = T / a.min_tok;
      const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
      if (c >= G) return;
      const long long lo = (long long)c * T / G;
      span_v = (int)((long long)(c + 1) * T / G - lo);
      int bl = 0, bh = a.B;
      while (bh - bl > 1) {
        const int md = (bl + bh) >> 1;
        if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
      }
      const long long off = lo - ((long long)sPre[bl] << nps);
      const int len0 = sLen[bl];
      const int p0 = (int)(off / len0);
      it0_v.u = (bl << nps) + p0;
      it0_v.t = (int)(off - (long long)p0 * len0);
      it0_v.x = 0;
    }
  }
  const int span = span_v;
  const It it0 = it0_v;
  auto cnt_of = [&](const It& it) -> int {
    const int len = sLen[it.u >> nps];
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = sLen[it.u >> nps];
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };

  // griddepcontrol.wait (the prologue's q rows and new cache rows complete and visible) is deferred: the producer
  // streams older rows while the prologue still runs and waits only before the first tile holding new rows; the
  // consumers wait before their first q load
  if (warp < 4) {
    // ------------------------------------------------------------------------------------------------ producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if constexpr (!NP) {
      bool dep_ok = false;
      const int ch = tid & 7, r0 = tid >> 3;  // rows r0 + 16 j of every tile, 16 B chunk ch
      const uint32_t dst0 = su32(sKV) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      auto issue_idx = [&](const It& it, int slot) {  // this thread loads row r0 + 16 ch's entry for its row group
        if (it.x < span) {
          const int n = cnt_of(it), row = r0 + 16 * ch;
          if (row < n) {
            const int tt = it.t + row;
            cpa4(su32(sIdx + slot * ATT_TN + r0 * 8 + ch),
                 a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page));
          }
        }
      };
      It iI = it0, iD = it0;
#pragma unroll 1
      for (int p = 0; p < PF; ++p) {
        issue_idx(iI, p);
        adv(iI);
        cpa_commit();
      }
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; iD.x < span; ++g) {
        cpa_wait<PF - 1>();  // the entries of tile g (group g) have landed
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        {
          const int n = cnt_of(iD);
          if (!dep_ok && iD.t + n > sLen[iD.u >> nps] - L_) {  // this tile holds the block's new rows
            gdc_wait();
            dep_ok = true;
          }
          const int pr = iD.u & npm;
          const uint8_t* kb = a.kc + pr * 128 + ch * 16;
          const uint8_t* vb = a.vc + pr * 128 + ch * 16;
          const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + r0 * 8);
          const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + r0 * 8 + 4);
          const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
          const uint32_t d0 = dst0 + stg * 32768;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int i = r0 + 16 * j;
            const bool ok = i < n;
            const int e = ok ? ea[j] : 0;
            const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((iD.t + i) % a.page)) * (uint32_t)a.rowstride;
            cpa16s(d0 + j * 2048, kb + off, ok ? 16 : 0);
            cpa16s(d0 + j * 2048 + 16384, vb + off, ok ? 16 : 0);
          }
        }
        cpa_arrive(barF + 8 * stg);
        adv(iD);
        __syncwarp();  // every lane of the row group read this slot before it is refilled
        issue_idx(iI, slot);
        adv(iI);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
    } else {
      bool dep_ok = false;
      // ATT-018: producer warp w owns the rows 32 w + rr + 4 j of every tile (rr = lane / 8 the row group, j = 0 .. 7; 16 B chunk ch = lane % 8
      // of each row). Its 32 lanes load the warp's 32 page-table entries as ONE contiguous 128 B line (lane l: entry 32 w + l, written at word
      // 8 (l & 3) + l / 4 of the warp's 32-word block, which makes the 8 entries of each row group consecutive: two LDS.128, the 4 B writes
      // are bank-conflict free) -- 4 line requests per tile instead of 16, and no thread reads an entry another warp loaded. A full tile
      // (the common case) takes a copy path without predicates and zero fill.
      const int ch = tid & 7, rr = (tid >> 3) & 3;
      const int rb = 32 * warp + rr;  // the thread's row j = 0; row j is rb + 4 j, whose smem swizzle key (row & 7) is rr for even j, rr ^ 4 for odd j
      const uint32_t dE = su32(sKV) + rb * 128 + ((ch ^ rr) << 4);
      const uint32_t dO = su32(sKV) + rb * 128 + ((ch ^ rr ^ 4) << 4);
      const int ewb = (4 * warp + rr) * 8;                                  // the thread's 8 entries in a ring slot
      const int pdst = (4 * warp + (lane & 3)) * 8 + (lane >> 2);          // where this lane's entry goes
      auto issue_idx = [&](const It& it, int slot) {  // this lane loads entry 32 w + lane of the tile
        if (it.x < span) {
          const int n = cnt_of(it), row = 32 * warp + lane;
          if (row < n) {
            const int tt = it.t + row;
            cpa4(su32(sIdx + slot * ATT_TN + pdst),
                 a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page));
          }
        }
      };
      It iI = it0, iD = it0;
#pragma unroll 1
      for (int p = 0; p < PF; ++p) {
        issue_idx(iI, p);
        adv(iI);
        cpa_commit();
      }
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; iD.x < span; ++g) {
        cpa_wait<PF - 1>();  // the entries of tile g (group g) have landed
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        {
          const int n = cnt_of(iD);
          if (!dep_ok && iD.t + n > sLen[iD.u >> nps] - L_) {  // this tile holds the block's new rows
            gdc_wait();
            dep_ok = true;
          }
          const int pr = iD.u & npm;
          const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + ewb);
          const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + ewb + 4);
          const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
          const uint32_t dEc = dE + stg * 32768, dOc = dO + stg * 32768;
          auto copy_checked = [&]() {  // any tile: rows >= n are zero-filled, page sizes above 1 index inside the page
            const uint8_t* kb = a.kc + pr * 128 + ch * 16;
            const uint8_t* vb = a.vc + pr * 128 + ch * 16;
            const int nrel = n - rb;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const bool ok = 4 * j < nrel;
              const int e = ok ? ea[j] : 0;
              const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((iD.t + rb + 4 * j) % a.page)) * (uint32_t)a.rowstride;
              const uint32_t d = ((j & 1) ? dOc : dEc) + j * 512;
              cpa16s(d, kb + off, ok ? 16 : 0);
              cpa16s(d + 16384, vb + off, ok ? 16 : 0);
            }
          };
          if constexpr (P1) {
            if (n == ATT_TN) {  // a full tile: every row valid, 32-bit offsets
              const uint32_t cofs = (uint32_t)(pr * 128 + ch * 16);
              const uint64_t kb64 = (uint64_t)a.kc + cofs, vb64 = (uint64_t)a.vc + cofs;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const uint32_t off = (uint32_t)ea[j] * (uint32_t)a.rowstride;
                const uint32_t d = ((j & 1) ? dOc : dEc) + j * 512;
                cpa16(d, reinterpret_cast<const void*>(kb64 + off));
                cpa16(d + 16384, reinterpret_cast<const void*>(vb64 + off));
              }
            } else {
              copy_checked();
            }
          } else {
            copy_checked();
          }
        }
        cpa_arrive(barF + 8 * stg);
        adv(iD);
        __syncwarp();  // every lane that reads this slot's entries has read them before it is refilled
        issue_idx(iI, slot);
        adv(iI);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
    }
    cpa_wait<0>();

    // AD-011: re-touch completed segment slabs after this CTA's stream.
    if constexpr (GC > 0) {
      int uu = it0.u, rem = span, off = it0.t;
      while (rem > sLen[uu >> nps] - off) {
        rem -= sLen[uu >> nps] - off;
        ++uu; off = 0;
      }
      for (int u = it0.u; u < uu; ++u) {
        const long long sl = (long long)c + u;
        for (int line = tid; line < 256; line += 128) {
          const void* p = a.part_o + sl * 8192 + line * 32;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
        }
        if (tid < 8) {
          const void* p = a.part_ml + sl * 128 + tid * 16;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
        }
      }
    }
    return;
  }

  // -------------------------------------------------------------------------------------------------- consumers
  // Steady steps (counted down from each prepare): QK(i+1) and the first chunk of PV(i) are issued back to back, then
  // softmax(i+1) runs on the MUFU/FMA pipes while the rest of PV(i) runs on the tensor cores (P alternates between two
  // register sets and the f16 V tile between two buffers, both fixed by the step's parity). The two warpgroups take
  // turns through named barriers 3/4: on odd steps each one's exps run alone inside its turn (the PV chunks issued
  // just before it), on even steps the exps and PV chunks run outside an empty turn that keeps the warpgroups in order. Boundary steps (a partial or masked tile,
  // a segment's last tile) drain PV, flush at a segment end and prepare the next tile from scratch.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const float qks = a.qk_scale * a.ks[0];
  gdc_wait();  // before the first q load
  const int h = __shfl_sync(FULLM, (warp >> 2) - 1, 0);  // warp-uniform to the compiler (descriptors in uniform regs)
  const int wq = warp & 3, g4 = lane >> 2, a4 = lane & 3;
  uint32_t qa[8];
  float s[64], o[32];
  uint32_t pa[32], pb[32];
#pragma unroll
  for (int k = 0; k < 8; ++k) qa[k] = 0u;
#pragma unroll
  for (int k = 0; k < 64; ++k) s[k] = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) { o[k] = 0.f; pa[k] = 0u; pb[k] = 0u; }
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f;
  const int vt = wq * 32 + lane, vsw = vt & 7;
  uint32_t lofs[4], sofs[8];
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) lofs[cc] = 16384 + vt * 128 + (((4 * h + cc) ^ vsw) << 4);
#pragma unroll
  for (int cc = 0; cc < 8; ++cc) sofs[cc] = vt * 128 + ((cc ^ vsw) << 4);
  const uint32_t sVh0 = su32(sVh + h * 32768);
  // descriptor low words (start address >> 4, LBO field 1): + stage * 2048 / + V buffer * 1024 + k-step * 128
  const uint32_t qd_lo = ((su32(sKV) + 64 * h) >> 4) | 0x10000u, pd_lo = (sVh0 >> 4) | 0x10000u;

  // tile state: the consumer's position, its stage and the mbarrier parity
  It iC = it0;
  int stg = 0, ph = 0;
  auto stage_next = [&]() { if (++stg == S) { stg = 0; ph ^= 1; } };
  // QK of the tile at iC (stage stg): optional q reload, then issue
  auto load_q = [&]() {
    const int b = iC.u >> nps, pr = iC.u & npm;
    if constexpr (PADL) {  // tokens 2 wq, 2 wq + 1 of the block; a token >= Lr has no q row: zero (the address is clamped, the load kept legal)
      const bool v0 = 2 * wq < a.Lr, v1 = 2 * wq + 1 < a.Lr;
      const uint8_t* q0 = a.q8 + (((long long)b * a.Lr + min(2 * wq, a.Lr - 1)) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint8_t* q1 = a.q8 + (((long long)b * a.Lr + min(2 * wq + 1, a.Lr - 1)) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint32_t x0 = ldg32(q0), x1 = ldg32(q1), x2 = ldg32(q0 + 16), x3 = ldg32(q1 + 16);
      const uint32_t x4 = ldg32(q0 + 32), x5 = ldg32(q1 + 32), x6 = ldg32(q0 + 48), x7 = ldg32(q1 + 48);
      qa[0] = v0 ? x0 : 0u;
      qa[1] = v1 ? x1 : 0u;
      qa[2] = v0 ? x2 : 0u;
      qa[3] = v1 ? x3 : 0u;
      qa[4] = v0 ? x4 : 0u;
      qa[5] = v1 ? x5 : 0u;
      qa[6] = v0 ? x6 : 0u;
      qa[7] = v1 ? x7 : 0u;
    } else {
      const uint8_t* q0 = a.q8 + (((long long)b * L_ + 2 * wq) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint8_t* q1 = q0 + (long long)a.Hq * 64;
      qa[0] = ldg32(q0);
      qa[1] = ldg32(q1);
      qa[2] = ldg32(q0 + 16);
      qa[3] = ldg32(q1 + 16);
      qa[4] = ldg32(q0 + 32);
      qa[5] = ldg32(q1 + 32);
      qa[6] = ldg32(q0 + 48);
      qa[7] = ldg32(q1 + 48);
    }
  };
  bool q_pre = false;  // the first tile's q rows were loaded right after griddepcontrol.wait
  // V bytes of the next step's tile, loaded at the end of the previous overlapped step so the LDS latency hides under
  // its wgmma wait and the bookkeeping (a wgmma.fence waits for every outstanding load of the warp)
  uint32_t wv[16];
  auto qk_issue = [&](bool first) {
    if (first && !q_pre) load_q();
    q_pre = false;
    const uint32_t dlo = qd_lo + stg * 2048;
    wgmma_fence();
    wg_qk(s, qa[0], qa[1], qa[2], qa[3], ((uint64_t)VDHI << 32) | dlo, 0);
    wg_qk(s, qa[4], qa[5], qa[6], qa[7], ((uint64_t)VDHI << 32) | (dlo + 2), 1);
    wgmma_commit();
  };
  // this thread's token of the stage's V half -> f16 buffer vb
  auto vload = [&](uint32_t (&w)[16], int sg) {
    const uint32_t sK = su32(sKV + sg * 32768);
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3]) : "r"(sK + lofs[cc])
                   : "memory");
  };
  auto vstore = [&](const uint32_t (&w)[16], int vb) {
    const uint32_t hb = sVh0 + vb * 16384;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      uint32_t f0, f1, f2, f3, f4, f5, f6, f7;
      cvt4(w[4 * cc], f0, f1);
      cvt4(w[4 * cc + 1], f2, f3);
      cvt4(w[4 * cc + 2], f4, f5);
      cvt4(w[4 * cc + 3], f6, f7);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(hb + sofs[2 * cc]), "r"(f0), "r"(f1), "r"(f2),
                   "r"(f3) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(hb + sofs[2 * cc + 1]), "r"(f4), "r"(f5),
                   "r"(f6), "r"(f7) : "memory");
    }
    // (made visible to the tensor cores by the fence before the PV barrier)
  };
  auto vconvert = [&](int vb) {
    uint32_t w[16];
    vload(w, stg);
    vstore(w, vb);
  };
  auto release = [&]() {
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * stg);
  };
  // mask + online softmax of S (tile at iC) into the P registers P; sets al0/al1 and updates m, l
  auto softmax = [&](uint32_t (&P)[32], auto masked) {
    const int n = cnt_of(iC);
    const int lenC = sLen[iC.u >> nps];
    const int pnew = lenC - (PADL ? a.Lr : L_) - iC.t;
    if (decltype(masked)::value && (n < ATT_TN || pnew + 1 < ATT_TN)) {
      const int lim0 = min(n, pnew + 2 * wq + 1), lim1 = min(n, pnew + 2 * wq + 2);
#pragma unroll
      for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = 8 * j + 2 * a4 + e;
          if (tok >= lim0) s[4 * j + e] = -INFINITY;
          if (tok >= lim1) s[4 * j + 2 + e] = -INFINITY;
        }
    }
    float t0[16], t1[16];  // balanced max trees (depth 5)
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      t0[j] = fmaxf(s[4 * j], s[4 * j + 1]);
      t1[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { t0[j] = fmaxf(t0[j], t0[j + 8]); t1[j] = fmaxf(t1[j], t1[j + 8]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { t0[j] = fmaxf(t0[j], t0[j + 4]); t1[j] = fmaxf(t1[j], t1[j + 4]); }
#pragma unroll
    for (int j = 0; j < 2; ++j) { t0[j] = fmaxf(t0[j], t0[j + 2]); t1[j] = fmaxf(t1[j], t1[j + 2]); }
    t0[0] = fmaxf(t0[0], t0[1]);
    t1[0] = fmaxf(t1[0], t1[1]);
    float mx0 = t0[0], mx1 = t1[0];
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
    const float mn0 = fmaxf(m0, fmaf(mx0, qks, ATT017_V_MARGP)), mn1 = fmaxf(m1, fmaf(mx1, qks, ATT017_V_MARGP));
    al0 = ex2(m0 - mn0);
    al1 = ex2(m1 - mn1);
    m0 = mn0;
    m1 = mn1;
    float fs0 = 0.f, fs1 = 0.f;  // FP32 row sums of the FP32 exps (P itself is packed to f16 for the MMA)
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const float e0 = ex2(fmaf(s[8 * kk + 0], qks, -mn0)), e1 = ex2(fmaf(s[8 * kk + 1], qks, -mn0));
      const float e2 = ex2(fmaf(s[8 * kk + 2], qks, -mn1)), e3 = ex2(fmaf(s[8 * kk + 3], qks, -mn1));
      const float e4 = ex2(fmaf(s[8 * kk + 4], qks, -mn0)), e5 = ex2(fmaf(s[8 * kk + 5], qks, -mn0));
      const float e6 = ex2(fmaf(s[8 * kk + 6], qks, -mn1)), e7 = ex2(fmaf(s[8 * kk + 7], qks, -mn1));
      P[4 * kk + 0] = h2(e0, e1);
      P[4 * kk + 1] = h2(e2, e3);
      P[4 * kk + 2] = h2(e4, e5);
      P[4 * kk + 3] = h2(e6, e7);
      fs0 += (e0 + e1) + (e4 + e5);
      fs1 += (e2 + e3) + (e6 + e7);
    }
    l0 = l0 * al0 + fs0;
    l1 = l1 * al1 + fs1;
  };
  // the mask-free softmax in pieces, so the overlapped path can issue its PV MMAs in small chunks between them
  // (a back-to-back burst of 8 wgmmas blocks the issuing warp until the tensor cores have drained most of it)
  float ofs0 = 0.f, ofs1 = 0.f;  // FP32 row sums (as FA3)
  float omn0 = 0.f, omn1 = 0.f;
  // speculative exps against the lagged running max (r19-fable-verify): no max tree ahead of the MUFU work; a guard on
  // the FP32 row sums afterwards (a thread's partial sum above 60000: some P could leave f16's range) falls back to the
  // exact (lazy-threshold) max and redoes the exps. ATT-017: wherever an exact path sets the reference it adds a margin of
  // 6 (log2) -- a power-of-two scale -- so the fall-backs stay rare for peaky (N(0,1)) keys too
  auto spec_begin = [&]() {
    omn0 = m0;
    omn1 = m1;
    al0 = 1.f;
    al1 = 1.f;
    ofs0 = 0.f;
    ofs1 = 0.f;
  };
  // the overlapped path's exps with the FFMAs hoisted out of the exp turn: s <- x = s qks - m (lagged max) in place
  // before the turn; inside it only ex2, the f16 packs and the FP32 row sums
  auto pre_x = [&](float sc) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      s[4 * j] = fmaf(s[4 * j], sc, -omn0);
      s[4 * j + 1] = fmaf(s[4 * j + 1], sc, -omn0);
      s[4 * j + 2] = fmaf(s[4 * j + 2], sc, -omn1);
      s[4 * j + 3] = fmaf(s[4 * j + 3], sc, -omn1);
    }
  };
  // the score scale read from shared memory after the turn barrier: every FFMA and exp of the turn depends on this
  // load, which cannot move above the barrier (the same value as qks, so the numerics are unchanged)
  auto turn_scale = [&]() -> float {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(su32(sQks)) : "memory");
    return v;
  };
  auto sexp_x = [&](uint32_t (&P)[32], auto kc) {
    constexpr int kk = decltype(kc)::value;
    const float e0 = ex2(s[8 * kk + 0]), e1 = ex2(s[8 * kk + 1]), e2 = ex2(s[8 * kk + 2]), e3 = ex2(s[8 * kk + 3]);
    const float e4 = ex2(s[8 * kk + 4]), e5 = ex2(s[8 * kk + 5]), e6 = ex2(s[8 * kk + 6]), e7 = ex2(s[8 * kk + 7]);
    P[4 * kk + 0] = h2(e0, e1);
    P[4 * kk + 1] = h2(e2, e3);
    P[4 * kk + 2] = h2(e4, e5);
    P[4 * kk + 3] = h2(e6, e7);
    if (kk == 0) {  // the sums start at +0 and every piece is >= +0 or NaN, so 0 + x == x bitwise: assign
      ofs0 = (e0 + e1) + (e4 + e5);
      ofs1 = (e2 + e3) + (e6 + e7);
    } else {
      ofs0 += (e0 + e1) + (e4 + e5);
      ofs1 += (e2 + e3) + (e6 + e7);
    }
  };
  // guard (a row partial sum > 60000 or inf / NaN anywhere in the warp): the exact row max of x, lazy threshold 10, shift x
  // (and the margin), redo
  auto guard_x = [&](uint32_t (&P)[32]) {
    if (__any_sync(FULLM, !(ofs0 <= ATT017_V_GTHR) || !(ofs1 <= ATT017_V_GTHR))) {
      if constexpr (GC > 0) {
        // ATT-025: the rare redo on a shared-memory copy of the scores (8 KB per consumer warp, [j][lane] float4: conflict-free), as ROLLED
        // loops: no local memory and no unrolled copy in either steady step. The same operations in the same order as the unrolled redo
        // (bitwise equal); the K tile is already released at this point, so the staged copy of the scores is the only source.
        const uint32_t rb = redo_base + (uint32_t)(warp - 4) * 8192u + (uint32_t)lane * 16u;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + j * 512), "f"(s[4 * j]), "f"(s[4 * j + 1]),
                       "f"(s[4 * j + 2]), "f"(s[4 * j + 3]) : "memory");
        float mx0, mx1;
        {
          float4 v;
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rb) : "memory");
          mx0 = fmaxf(v.x, v.y);
          mx1 = fmaxf(v.z, v.w);
        }
#pragma unroll 1
        for (int j = 1; j < 16; ++j) {
          float4 v;
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rb + j * 512) : "memory");
          mx0 = fmaxf(mx0, fmaxf(v.x, v.y));
          mx1 = fmaxf(mx1, fmaxf(v.z, v.w));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
        const float d0 = (mx0 > ATT017_V_LAZY) ? mx0 + ATT017_V_MARGR : 0.f, d1 = (mx1 > ATT017_V_LAZY) ? mx1 + ATT017_V_MARGR : 0.f;  // the running max moves by d
        al0 = ex2(-d0);
        al1 = ex2(-d1);
        m0 += d0;
        m1 += d1;
        omn0 = m0;
        omn1 = m1;
        float f0 = 0.f, f1 = 0.f;
#pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
          float4 a, b;
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "r"(rb + 2 * kk * 512) : "memory");
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "r"(rb + (2 * kk + 1) * 512) : "memory");
          const float e0 = ex2(a.x - d0), e1 = ex2(a.y - d0), e2 = ex2(a.z - d1), e3 = ex2(a.w - d1);
          const float e4 = ex2(b.x - d0), e5 = ex2(b.y - d0), e6 = ex2(b.z - d1), e7 = ex2(b.w - d1);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + 2 * kk * 512), "r"(h2(e0, e1)), "r"(h2(e2, e3)),
                       "r"(h2(e4, e5)), "r"(h2(e6, e7)) : "memory");
          f0 += (e0 + e1) + (e4 + e5);  // the sums start at +0 and every piece is >= +0 or NaN, so 0 + x == x bitwise
          f1 += (e2 + e3) + (e6 + e7);
        }
        ofs0 = f0;
        ofs1 = f1;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(P[4 * kk]), "=r"(P[4 * kk + 1]), "=r"(P[4 * kk + 2]), "=r"(P[4 * kk + 3])
                       : "r"(rb + 2 * kk * 512) : "memory");
        // the running max moved: wait for this tile's PV (O then holds every earlier tile), rescale O now
        wgmma_wait0();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
        }
      } else {
      using std::integral_constant;
      float t0[16], t1[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        t0[j] = fmaxf(s[4 * j], s[4 * j + 1]);
        t1[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) { t0[j] = fmaxf(t0[j], t0[j + 8]); t1[j] = fmaxf(t1[j], t1[j + 8]); }
#pragma unroll
      for (int j = 0; j < 4; ++j) { t0[j] = fmaxf(t0[j], t0[j + 4]); t1[j] = fmaxf(t1[j], t1[j + 4]); }
#pragma unroll
      for (int j = 0; j < 2; ++j) { t0[j] = fmaxf(t0[j], t0[j + 2]); t1[j] = fmaxf(t1[j], t1[j + 2]); }
      float mx0 = fmaxf(t0[0], t0[1]), mx1 = fmaxf(t1[0], t1[1]);
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
      const float d0 = (mx0 > ATT017_V_LAZY) ? mx0 + ATT017_V_MARGR : 0.f, d1 = (mx1 > ATT017_V_LAZY) ? mx1 + ATT017_V_MARGR : 0.f;  // the running max moves by d
      al0 = ex2(-d0);
      al1 = ex2(-d1);
      m0 += d0;
      m1 += d1;
      omn0 = m0;
      omn1 = m1;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        s[4 * j] -= d0;
        s[4 * j + 1] -= d0;
        s[4 * j + 2] -= d1;
        s[4 * j + 3] -= d1;
      }
      ofs0 = 0.f;
      ofs1 = 0.f;
      sexp_x(P, integral_constant<int, 0>{});
      sexp_x(P, integral_constant<int, 1>{});
      sexp_x(P, integral_constant<int, 2>{});
      sexp_x(P, integral_constant<int, 3>{});
      sexp_x(P, integral_constant<int, 4>{});
      sexp_x(P, integral_constant<int, 5>{});
      sexp_x(P, integral_constant<int, 6>{});
      sexp_x(P, integral_constant<int, 7>{});
      // the running max moved: wait for this tile's PV (O then holds every earlier tile), rescale O now
      wgmma_wait0();
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
      }
      }
    }
    l0 = l0 * al0 + ofs0;
    l1 = l1 * al1 + ofs1;
  };
  // two PV k-steps (tokens 16 k0 .. 16 k0 + 31) of the f16 V tile at plo, committed as one group
  auto pv_chunk = [&](uint32_t (&X)[32], uint32_t plo, auto kc) {
    constexpr int k0 = decltype(kc)::value;
    wgmma_fence();  // explicit (a compiler-inserted one inside the divergent overlap branch serializes the wgmmas)
    wg_pv(o, X[4 * k0], X[4 * k0 + 1], X[4 * k0 + 2], X[4 * k0 + 3], ((uint64_t)VDHI << 32) | (plo + k0 * 128), 1);
    wg_pv(o, X[4 * k0 + 4], X[4 * k0 + 5], X[4 * k0 + 6], X[4 * k0 + 7], ((uint64_t)VDHI << 32) | (plo + k0 * 128 + 128), 1);
    wgmma_commit();
  };
  // prepare the tile at iC from scratch into V buffer VB: wait, QK, V convert, S, release, softmax into P. Then the
  // length of the steady run that follows (nst overlapped steps: their current and next tiles are full, mask-free and
  // in this segment), the run's first V bytes, and iC moved to the run's end (the boundary step's current tile).
  // c_end: tiles starting at t with t + 128 <= c_end are full, mask-free and in the current segment
  int c_end = 0, nst = 0;
  auto prepare = [&](uint32_t (&P)[32], auto vbc) {
    constexpr int VB = decltype(vbc)::value;
    {
      const int len = sLen[iC.u >> nps];
      c_end = min(min(len, iC.t + (span - iC.x)), len - L_ + 1);
    }
    mbar_wait(barF + 8 * stg, ph);
    fence_async_smem();
    qk_issue((iC.x == 0) || (iC.t == 0));
    vconvert(VB);
    wgmma_wait0();
    release();
    softmax(P, std::true_type{});
    // O is complete here (every earlier PV was waited for): apply this tile's al right away (O = 0 on a segment's
    // first tile, where any finite al keeps it 0)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
    }
    nst = max(0, (c_end - iC.t - ATT_TN) >> 7);
    if (nst > 0) {  // the run's first step converts the next tile's V: its bytes now
      int s1 = stg + 1, p1 = ph;
      if (s1 == S) { s1 = 0; p1 ^= 1; }
      mbar_wait(barF + 8 * s1, p1);
      vload(wv, s1);
    }
    iC.t += nst * ATT_TN;
    iC.x += nst * ATT_TN;
  };
  auto flush = [&]() {
    float lt0 = l0, lt1 = l1;
    lt0 += __shfl_xor_sync(FULLM, lt0, 1);
    lt0 += __shfl_xor_sync(FULLM, lt0, 2);
    lt1 += __shfl_xor_sync(FULLM, lt1, 1);
    lt1 += __shfl_xor_sync(FULLM, lt1, 2);
    const long long slot = (long long)c + iC.u;
    float* po = a.part_o + slot * (128 * 64);
    const int R0 = 32 * wq + 8 * h + g4, R1 = R0 + 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = 8 * j + 2 * a4;
      *reinterpret_cast<float2*>(po + R0 * 64 + d) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(po + R1 * 64 + d) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    if (a4 == 0) {
      a.part_ml[slot * 128 + R0] = make_float2(m0, lt0);
      a.part_ml[slot * 128 + R1] = make_float2(m1, lt1);
    }
    m0 = m1 = -1e30f;
    l0 = l1 = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) o[k] = 0.f;
  };
  // steady step (nst > 0): PV of the current tile (P in X, f16 V buffer VC) in chunks, overlapped with the next
  // tile's QK and its softmax into Y (V converted into buffer 1 - VC). No tile bookkeeping: the run was counted.
  auto step_s = [&](uint32_t (&X)[32], uint32_t (&Y)[32], auto vcc) {
    using std::integral_constant;
    constexpr int VC = decltype(vcc)::value;
    int stg_n = stg + 1, ph_n = ph;  // the next tile's stage
    if (stg_n == S) { stg_n = 0; ph_n ^= 1; }
    fence_async_smem();     // the next tile's cp.async data and this thread's f16 V rows (a step earlier) -> async proxy
    named_bar(1 + h, 128);  // every thread of the warpgroup has written and fenced its row
    const uint32_t plo = pd_lo + VC * 1024;
    {
      const uint32_t dlo = qd_lo + stg_n * 2048;
      wgmma_fence();
      wg_qk(s, qa[0], qa[1], qa[2], qa[3], ((uint64_t)VDHI << 32) | dlo, 0);
      wg_qk(s, qa[4], qa[5], qa[6], qa[7], ((uint64_t)VDHI << 32) | (dlo + 2), 1);
      wgmma_commit();
    }
    pv_chunk(X, plo, integral_constant<int, 0>{});
    stg = stg_n;
    ph = ph_n;
    vstore(wv, 1 - VC);
    if constexpr (VC == 0) {
      // even steps: the exps and this tile's remaining PV chunks interleaved, outside the turn; the turn itself is
      // empty (its barrier id depends on both row sums, so no exp can sink below it): it keeps the warpgroups in order
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");  // QK of the next tile done
      release();
      spec_begin();
      pre_x(qks);
      pv_chunk(X, plo, integral_constant<int, 2>{});
      sexp_x(Y, integral_constant<int, 0>{});
      sexp_x(Y, integral_constant<int, 1>{});
      sexp_x(Y, integral_constant<int, 2>{});
      pv_chunk(X, plo, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 3>{});
      sexp_x(Y, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 5>{});
      pv_chunk(X, plo, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 7>{});
      {
        const int z = (!(ofs0 < 0.f) && !(ofs1 < 0.f)) ? 0 : 1;  // always 0: sums of exps are >= +0, inf or NaN
        named_bar(3 + h + z, 256);
      }
      named_arrive(4 - h, 256);  // the other warpgroup's turn
    } else {
      // odd steps: this tile's remaining PV chunks issued first, then the exps alone inside the turn (the scale is
      // re-read after the barrier, so no exp can move above it; the arrive's id depends on both row sums)
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      release();
      spec_begin();
      pv_chunk(X, plo, integral_constant<int, 2>{});
      pv_chunk(X, plo, integral_constant<int, 4>{});
      pv_chunk(X, plo, integral_constant<int, 6>{});
      named_bar(3 + h, 256);  // this warpgroup's turn on the MUFU-heavy exps
      pre_x(turn_scale());
      sexp_x(Y, integral_constant<int, 0>{});
      sexp_x(Y, integral_constant<int, 1>{});
      sexp_x(Y, integral_constant<int, 2>{});
      sexp_x(Y, integral_constant<int, 3>{});
      sexp_x(Y, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 5>{});
      sexp_x(Y, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 7>{});
      {
        const int z = (!(ofs0 < 0.f) && !(ofs1 < 0.f)) ? 0 : 1;  // always 0
        named_arrive(4 - h + z, 256);  // the other warpgroup's turn
      }
    }
    guard_x(Y);  // includes the l update (and, on its rare slow path, the O rescale)
    if (--nst > 0) {  // the next step is steady too: its next tile's V bytes now
      int s2 = stg + 1, p2 = ph;
      if (s2 == S) { s2 = 0; p2 ^= 1; }
      mbar_wait(barF + 8 * s2, p2);
      vload(wv, s2);
    }
    wgmma_wait0();
  };
  // boundary step (nst == 0): PV of the current tile drained, flush at a segment end, prepare the next tile.
  // Returns false when the CTA's range is done.
  auto step_b = [&](uint32_t (&X)[32], uint32_t (&Y)[32], auto vcc) -> bool {
    constexpr int VC = decltype(vcc)::value;
    const int n = cnt_of(iC);
    const bool last = (iC.t + n == sLen[iC.u >> nps]) || (iC.x + n == span);
    It inx = iC;
    adv(inx);
    const bool has_next = inx.x < span;
    fence_async_smem();
    named_bar(1 + h, 128);
    const uint32_t plo = pd_lo + VC * 1024;
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
      wg_pv(o, X[4 * kk], X[4 * kk + 1], X[4 * kk + 2], X[4 * kk + 3], ((uint64_t)VDHI << 32) | (plo + kk * 128), 1);
    wgmma_commit();
    wgmma_wait0();
    if (last) flush();
    if (!has_next) return false;
    iC = inx;
    stage_next();
    prepare(Y, std::integral_constant<int, 1 - VC>{});
    return true;
  };
  if (h == 1) named_arrive(3, 256);  // warpgroup 1 takes the first turn
  if (iC.x < span) {
    using std::integral_constant;
    load_q();  // overlaps the first stage's flight
    q_pre = true;
    prepare(pa, integral_constant<int, 0>{});
#pragma unroll 1
    while (true) {
      if (__builtin_expect(nst > 0, 1)) step_s(pa, pb, integral_constant<int, 0>{});
      else if (!step_b(pa, pb, integral_constant<int, 0>{})) break;
      if (__builtin_expect(nst > 0, 1)) step_s(pb, pa, integral_constant<int, 1>{});
      else if (!step_b(pb, pa, integral_constant<int, 1>{})) break;
    }
  }
  wgmma_wait0();
  if (h == 0) named_bar(3, 256);  // absorbs the other warpgroup's last arrive
}

template <int S, bool P1, int GC = 0, int FL = 0, bool NP = false, bool PADL = false>
static int launch_verws(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_verws<S, P1, GC, FL, NP, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  const size_t smem = 1024 + (size_t)S * (32768 + ATT_TN * 4 + 16) + 65536 + (size_t)(2 * a.B + 2) * 4 + (GC > 0 ? (size_t)65552 : (size_t)0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, att_verws<S, P1, GC, FL, NP, PADL>, a);
  return (int)cudaGetLastError();
}

// ===== ATT-053 =====
// ATT-053: att_comb<8>'s (RPC = 8: a warp per (token, q head) row) fast paths and tail, from ATT-052's att_comb16 (the arithmetic per row is att_comb's, op for op).
//   * A row with at most 4 * KBF partials has at most KBF real slots per lane group (partials c0 + lg + 4 k), and att_comb's KB = 8 batch is those KBF slots plus
//     masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l and O (weight 0, or 1 when the whole batch is masked): the KBF-slot merge below is
//     bitwise att_comb's first batch. KBF = 3 serves rows with <= 12 partials, KBF = 5 rows with <= 20 (the scored full layers: decode 32 / verify 16 have 8..11
//     partials per row, decode 16 has 16..20); longer rows run att_comb's own batch loop (comb8_generic).
//   * the loads are predicated asm loads (no branch blocks: a masked slot keeps the preset masked values), their addresses, predicates and presets are set up
//     before the wait (the pins), so only the loads themselves follow the griddepcontrol.wait. Every partial load is behind the wait.
//   * the tail: the butterfly over the 4 lane groups is att_comb's; lane group 0's l and O are broadcast and each lane group finishes ONE of the row's four bf16
//     pairs; 1 + exp(-gate) of the lane's pair is computed before the wait (it does not depend on the partials).
#define ATT053_FAST 1  // 0: only the tail (every row runs att_comb's batch loop); 1: the fast paths for every shape; 2: only for verify blocks (a.L > 1)
__device__ __forceinline__ void c8_ld(float2& ml, float4& xa, float4& xb, const float2* pm, const float4* po, int ok) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ge.s32 q, %10, 0;\n"
      " @q ld.global.v2.f32 {%0, %1}, [%11];\n"
      " @q ld.global.v4.f32 {%2, %3, %4, %5}, [%12];\n"
      " @q ld.global.v4.f32 {%6, %7, %8, %9}, [%12+16];\n}\n"
      : "+f"(ml.x), "+f"(ml.y), "+f"(xa.x), "+f"(xa.y), "+f"(xa.z), "+f"(xa.w), "+f"(xb.x), "+f"(xb.y), "+f"(xb.z), "+f"(xb.w)
      : "r"(ok), "l"(pm), "l"(po)
      : "memory");
}

// the KBF-slot merge of one row (the setup before the wait, the wait, the loads, att_comb's first batch with only its real slots)
template <int KBF>
__device__ __forceinline__ void c8_row(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
  const long long base0 = ((long long)(c0 + lg) + u) * a.rows + r;
  const float2* pm0 = a.part_ml + base0;
  const float4* po0 = reinterpret_cast<const float4*>(a.part_o + base0 * 64) + 2 * sub;
  const long long st = 4LL * a.rows;  // two slots of a lane group are 4 partials apart
  float2 ml[KBF];
  float4 xa[KBF], xb[KBF];
  const float2* pm[KBF];
  const float4* po[KBF];
  int ok[KBF];
#pragma unroll
  for (int k = 0; k < KBF; ++k) {
    ml[k] = make_float2(-1e30f, 0.f);
    xa[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    xb[k] = xa[k];
    pm[k] = pm0 + k * st;
    po[k] = po0 + k * st * 16;
    ok[k] = c1 - (c0 + lg + 4 * k);  // >= 0: the slot is a real partial (c <= c1)
    asm volatile("" : "+f"(ml[k].x), "+f"(ml[k].y), "+f"(xa[k].x), "+f"(xa[k].y), "+f"(xa[k].z), "+f"(xa[k].w), "+f"(xb[k].x), "+f"(xb[k].y), "+f"(xb[k].z),
                 "+f"(xb[k].w), "+l"(pm[k]), "+l"(po[k]), "+r"(ok[k]));  // all of this is done before the wait
  }
  gdc_wait();
#pragma unroll
  for (int k = 0; k < KBF; ++k) c8_ld(ml[k], xa[k], xb[k], pm[k], po[k], ok[k]);
  float mb = -1e30f;
#pragma unroll
  for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[k].x);
  float ls = 0.f;
  float os[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
  for (int k = 0; k < KBF; ++k) {
    const float w = ex2(ml[k].x - mb);
    ls += w * ml[k].y;
    os[0] += w * xa[k].x; os[1] += w * xa[k].y; os[2] += w * xa[k].z; os[3] += w * xa[k].w;
    os[4] += w * xb[k].x; os[5] += w * xb[k].y; os[6] += w * xb[k].z; os[7] += w * xb[k].w;
  }
  Mo = mb;
  lo = ls;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = os[k];
}

// att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim: any number of partials
__device__ __forceinline__ void c8_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void c8_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1, __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr / d0, x1 * rr / d1);
}

// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
template <int RPC>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs a) {
  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

// ===================================================================================================================
// ATT-026: decode (q_len 1) full-layer attention for B >= 2 (att_kern<1>'s ranges, ring and partials) with b1w_dec's FP8 wgmma
// consumer: S^T = K Q^T (m64n8k32 e4m3 SS, tokens on M, K straight from the swizzled stage, q from a persistent swizzled
// [8][128 B] tile), the exact tile max per q row (shuffles + one 4-warp smem exchange), P = 2^(s - tile max + 8) (FP32 exps, FP32
// row sums), P^T in e4m3 to a swizzled smem tile, O_t^T = V^T P^T (m64n8k32 e4m3 RS: A = V^T from ldmatrix.trans + byte permutes,
// no widening) into the tile's own FP32 accumulator, folded into the FP32 running O once complete. No padded query rows; 16 wgmma per tile instead of 24 emulated mma.sync (48 HMMA + 131 unpacks + 104 FADD).
// One FP32 partial per (CTA, unit) segment in att_kern's format (att_comb unchanged).
__device__ __forceinline__ uint64_t a26desc(uint32_t saddr) {  // K-major operand, 128B swizzle, SBO 1024 B
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void a26_qk(float (&d)[4], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(acc));
}
__device__ __forceinline__ void a26_pv(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(acc));
}
__device__ __forceinline__ void a26_sts16(uint32_t addr, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory");
}
__device__ __forceinline__ void a26_sts64(uint32_t addr, uint32_t x, uint32_t y) {
  asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(addr), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ uint2 a26_lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint16_t a26_e4m3x2(float lo, float hi) {  // lo -> byte 0, hi -> byte 1
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void a26_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

template <int S, bool FP = false> constexpr size_t wsmem_fixed() {  // + (2 B + 1) ints of lengths / prefix sums
  return 1024 + (size_t)S * (32768 + (FP ? 3072 : 1024) + ATT_TN * 4) + 1024 + 2048 + 256;  // ATT-048: FP stages carry 3 KB of inputs
}

template <int S, bool P1, int GC = 0, bool FP = false>
__global__ void __launch_bounds__(128, 1) att_wkern(const AttArgs a) {
  // ATT-048 FP (fixed-geometry instances only): the prologue folded in. Stage = [K 16 KB | V 16 KB | q bf16 2 KB | new k | v bf16 512 B,
  // its cache row 8 B | pad] instead of [.. | q e4m3 1 KB]
  constexpr int NTHR = 128, SST = 32768 + (FP ? 3072 : 1024), D = S - 1;
  constexpr bool FX = GC > 0;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);  // 1 KB aligned swizzle atoms
  uint8_t* sKV = smem;                                                      // S x [K 16 KB | V 16 KB | q 1 KB]
  uint8_t* sQ = sKV + S * SST;                                              // [8][128 B] e4m3 q of the current unit, swizzled
  uint8_t* sP = sQ + 1024;                                                  // [2 kv heads][8][128 B] e4m3 P^T, swizzled
  float4* sRed = reinterpret_cast<float4*>(sP + 2048);                      // [4 warps][4]: row max / row sum exchange
  int* sIdx = reinterpret_cast<int*>(sRed + 16);
  int* sLen = sIdx + S * ATT_TN;
  int* sPre = sLen + a.B;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float ad098_ks, ad098_s;
  if constexpr (FP && GC == 264) {
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(ad098_ks) : "l"(a.ks) : "memory");
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(ad098_s) : "l"(warp < 2 ? a.ks : a.vs) : "memory");
  }
  gdc_launch();
  const int c = blockIdx.x;
  const int nps = FX ? 0 : a.nps, npm = (1 << nps) - 1;
  const int RS = FX ? 128 : a.rowstride, HQ = FX ? 16 : a.Hq;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  const int a82_len = (lane < a.B) ? a.seq[lane] : 0;
  if constexpr (FX) {
    const int v = a82_len;
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();
  } else {
    for (int i = tid; i < a.B; i += NTHR) sLen[i] = a.seq[i];
    __syncthreads();
    if (warp == 0) {
      int carry = 0;
      for (int base = 0; base < a.B; base += 32) {
        int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int n = __shfl_up_sync(FULLM, v, o);
          if (lane >= o) v += n;
        }
        if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
        carry += __shfl_sync(FULLM, v, 31);
      }
      if (lane == 0) sPre[0] = 0;
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    const long long gl = T / a.min_tok;
    const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
    if (c >= G) return;
    const long long lo = (long long)c * T / G;
    span_v = (int)((long long)(c + 1) * T / G - lo);
    int bl = 0, bh = a.B;
    while (bh - bl > 1) {
      const int md = (bl + bh) >> 1;
      if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
    }
    const long long off = lo - ((long long)sPre[bl] << nps);
    const int len0 = sLen[bl];
    const int p0 = (int)(off / len0);
    it0_v.u = (bl << nps) + p0;
    it0_v.t = (int)(off - (long long)p0 * len0);
    it0_v.x = 0;
  }
  const int span = span_v;
  const It it0 = it0_v;
  const float qks = a.qk_scale * ((FP && GC == 264) ? ad098_ks : a.ks[0]);
  // ATT-048: warps 0, 1 build the new K rows (x 1 / k_scale), warps 2, 3 the V rows (x 1 / v_scale): Triton's div.full reciprocals
  float sinv = 0.f;
  if constexpr (FP) sinv = a48_divf(1.f, GC == 264 ? ad098_s : (warp < 2 ? a.ks[0] : a.vs[0]));

  auto cnt_of = [&](const It& it) -> int {
    const int len = __shfl_sync(FULLM, a82_len, it.u >> nps);
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = __shfl_sync(FULLM, a82_len, it.u >> nps);
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };
  auto issue_idx = [&](const It& it, int slot) {
    if (it.x < span) {
      const int n = cnt_of(it);
      if (tid < n) {
        const int tt = it.t + tid;
        const int* src = a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page);
        cpa4(su32(sIdx + slot * ATT_TN + tid), src);
      }
    }
  };
  auto issue_data = [&](const It& it, int stg) {
    if (it.x < span) {
      constexpr int RP = NTHR / 8;  // token rows per pass
      const int n = cnt_of(it);
      const bool first = (it.x == 0) || (it.t == 0);
      const int b = it.u >> nps, pr = it.u & npm;
      const int ch = tid & 7, r0 = tid >> 3;
      const uint8_t* kb = a.kc + pr * 128 + ch * 16;
      const uint8_t* vb = a.vc + pr * 128 + ch * 16;
      uint8_t* st = sKV + stg * SST;
      const uint32_t dk = su32(st) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      const int* ix = sIdx + stg * ATT_TN + r0;
#pragma unroll
      for (int j = 0; j < ATT_TN / RP; ++j) {
        const int i = r0 + RP * j;
        const uint32_t d = dk + j * RP * 128;
        const bool ok = i < n;
        const int e = ok ? ix[RP * j] : 0;
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((it.t + i) % a.page)) * (uint32_t)RS;
        cpa16s(d, kb + off, ok ? 16 : 0);
        cpa16s(d + 16384, vb + off, ok ? 16 : 0);
      }
      if constexpr (FP) {
        // ATT-048: the unit's q (16 heads x 64 bf16, 2 KB; one token per request) with a segment's first tile and, with the tile that ends
        // the unit (it holds the new token, position len - 1), that token's k | v (bf16, 512 B) and its cache row index, from the inputs
        const uint8_t* qrow = reinterpret_cast<const uint8_t*>(a.qkv) + (long long)b * a.qkv_stride * 2;
        if (first) cpa16(su32(st + 32768 + tid * 16), qrow + tid * 16);
        if (it.t + n == __shfl_sync(FULLM, a82_len, b) && tid < 33) {
          if (tid < 32) cpa16(su32(st + 32768 + 2048 + tid * 16), qrow + 2048 + tid * 16);
          else a48_cpa8(su32(st + 32768 + 2560), a.loc + b);
        }
      } else {
        if (first && tid < 64)  // the unit's 16 q heads x 64 e4m3 into the stage's q slot (moved to sQ by its first tile)
          cpa16(su32(st + 32768 + tid * 16), a.q8 + ((long long)b * HQ + 16 * pr) * 64 + tid * 16);
      }
    }
  };

  // Ring schedule (att_kern's): commit group g holds the data of tile g and the page-table entries of tile g + D
  It iI = it0, iD = it0, iC = it0;
  for (int j = 0; j < D; ++j) { issue_idx(iI, j); adv(iI); }
  cpa_commit();
  if constexpr (!FP) gdc_wait();  // the prologue's q rows and new cache rows are complete and visible past this point
  cpa_wait<0>();
  __syncthreads();
  for (int j = 0; j < D; ++j) {
    if (j) __syncthreads();
    issue_data(iD, j);
    adv(iD);
    issue_idx(iI, (j + D) % S);
    adv(iI);
    cpa_commit();
  }

  const int sw = lane & 7, a4 = lane & 3, g4 = lane >> 2;
  const uint32_t sQa = su32(sQ), sPa = su32(sP);
  const uint64_t dq00 = a26desc(sQa), dq01 = a26desc(sQa + 32), dq10 = a26desc(sQa + 64), dq11 = a26desc(sQa + 96);
  const uint64_t dP = a26desc(sPa);  // P^T of kv head h, k-step ks: + (1024 h + 32 ks) / 16
  float mrow[2][2], lrow[2][2];  // [kv head][q head 2 a4 + j]
  float o[2][4];                 // running O^T (FP32): [0] (dim 16w+2g, q 2a), [1] (16w+2g, 2a+1), [2] (16w+2g+1, 2a), [3] (.., 2a+1)
  float ot[2][4];                // the last tile's P V (wgmma accumulator), folded in once complete: O = O pa + pf O_t
  float pa[2][2], pf[2][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    mrow[h][0] = mrow[h][1] = -1e30f;
    lrow[h][0] = lrow[h][1] = 0.f;
    pa[h][0] = pa[h][1] = 1.f;
    pf[h][0] = pf[h][1] = 0.f;
    o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
    ot[h][0] = ot[h][1] = ot[h][2] = ot[h][3] = 0.f;
  }
  auto fold = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[h][e] = fmaf(pf[h][e & 1], ot[h][e], o[h][e] * pa[h][e & 1]);
  };
  int stg = 0;
#pragma unroll 1
  while (iC.x < span) {
    cpa_wait<D - 1>();
    fence_async_smem();  // this thread's landed copies -> the async proxy (wgmma)
    __syncthreads();
    if constexpr (!(FP && GC==264)) {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }
    const int n = cnt_of(iC);
    const int lenC = __shfl_sync(FULLM, a82_len, iC.u >> nps);
    const bool first = (iC.x == 0) || (iC.t == 0);
    const bool last = (iC.t + n == lenC) || (iC.x + n == span);
    const uint32_t sK = su32(sKV + stg * SST);
    const uint32_t sV = sK + 16384;
    a26_wait0();  // the previous tile's PV (normally complete): O_t, its A registers and sP free
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
    fold();
    if (first) {  // a new unit: its q into the swizzled B tile (row r = q head r | q head 8 + r), a fresh softmax state
      if constexpr (FP) {
        // ATT-048: q = RMSNorm(q) -> e4m3 from the stage's bf16 copy, in the Triton prologue's layout (warp w: heads w + 4 j; lane: columns
        // 2 lane, 2 lane + 1) and arithmetic
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int hq = warp + 4 * j, qrow = hq & 7;
          const uint32_t w2 = lds32(sK + 32768 + hq * 128 + lane * 4);
          const float xe = a48_bf_lo(w2), xo = a48_bf_hi(w2);
          const float r = a48_rms(xe, xo);
          a26_sts16(sQa + qrow * 128 + ((((hq >> 3) * 4 + (lane >> 3)) ^ qrow) << 4) + 2 * (lane & 7),
                    a48_e4m3x2(__fmul_rn(r, xe), __fmul_rn(r, xo)));
        }
      } else {
        const int hq = tid >> 3, c8 = tid & 7, qrow = hq & 7, qch = (hq >> 3) * 4 + (c8 >> 1);
        const uint2 qv = a26_lds64(sK + 32768 + tid * 8);
        a26_sts64(sQa + qrow * 128 + ((qch ^ qrow) << 4) + (c8 & 1) * 8, qv.x, qv.y);
      }
      fence_async_smem();
      named_bar(1, 128);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mrow[h][0] = mrow[h][1] = -1e30f;
        lrow[h][0] = lrow[h][1] = 0.f;
        o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
      }
    }
    if constexpr (FP) {
      if (iC.t + n == lenC) {
        // ATT-048: this tile ends the unit, so its last row (n - 1) is the new token: its K (warps 0, 1) / V (warps 2, 3) head rows as the
        // Triton prologue computes them, stored to the cache (the call's output) and over the stage row (gathered stale) before the QK
        const uint32_t ex = sK + 32768 + 2048;
        const uint32_t w2 = lds32(ex + warp * 128 + lane * 4);
        const float xe = a48_bf_lo(w2), xo = a48_bf_hi(w2);
        uint16_t pk;
        if (warp < 2) {
          const float r = a48_rms(xe, xo);
          pk = a48_e4m3x2(__fmul_rn(__fmul_rn(r, xe), sinv), __fmul_rn(__fmul_rn(r, xo), sinv));
        } else {
          pk = a48_e4m3x2(__fmul_rn(sinv, xe), __fmul_rn(sinv, xo));
        }
        long long loc;
        asm volatile("ld.shared.b64 %0, [%1];\n" : "=l"(loc) : "r"(ex + 512) : "memory");
        const int rr = n - 1, bb = (warp & 1) * 64 + 2 * lane;
        a26_sts16(sK + (warp >> 1) * 16384 + rr * 128 + (((bb >> 4) ^ (rr & 7)) << 4) + (bb & 15), pk);
        *reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(warp < 2 ? a.kc : a.vc) + loc * 128 + bb) = pk;
        fence_async_smem();
        named_bar(1, 128);
      }
    }
    float s[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) s[h][hf][0] = s[h][hf][1] = s[h][hf][2] = s[h][hf][3] = 0.f;
    const uint64_t dK = a26desc(sK);
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint64_t kd = dK + (uint64_t)((hf * 8192 + 64 * h) >> 4);  // + bytes / 16 in the start-address field
        a26_qk(s[h][hf], kd, h ? dq10 : dq00, 0);
        a26_qk(s[h][hf], kd + 2, h ? dq11 : dq01, 1);
      }
    wgmma_commit();
    if constexpr (FP && GC==264) {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }

    // V^T A fragments (under the QK's latency): warp w takes dims 16w.. of each kv head; k-step ks = positions 32 ks ..
    uint32_t va[2][4][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(sV + (64 * (ks >> 1) + 32 * (ks & 1) + lane) * 128 + (((4 * h + warp) ^ sw) << 4), r0, r1, r2, r3);
        va[h][ks][0] = prmt(r0, r1, 0x6240u);
        va[h][ks][1] = prmt(r0, r1, 0x7351u);
        va[h][ks][2] = prmt(r2, r3, 0x6240u);
        va[h][ks][3] = prmt(r2, r3, 0x7351u);
      }
    a26_wait0();  // this tile's QK
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(s[h][hf][e])::"memory");
    float x[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) x[h][hf][e] = s[h][hf][e];
    if (n < ATT_TN) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (64 * hf + 16 * warp + g4 + 8 * (e >> 1) >= n) x[h][hf][e] = -INFINITY;
    }
    float mx[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(fmaxf(x[h][0][j], x[h][0][2 + j]), fmaxf(x[h][1][j], x[h][1][2 + j]));
#pragma unroll
    for (int off = 4; off < 32; off <<= 1)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(mx[h][j], __shfl_xor_sync(FULLM, mx[h][j], off));
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
    named_bar(1, 128);
    {
      const float4 r0 = sRed[a4], r1 = sRed[4 + a4], r2 = sRed[8 + a4], r3 = sRed[12 + a4];
      mx[0][0] = fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x));
      mx[0][1] = fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y));
      mx[1][0] = fmaxf(fmaxf(r0.z, r1.z), fmaxf(r2.z, r3.z));
      mx[1][1] = fmaxf(fmaxf(r0.w, r1.w), fmaxf(r2.w, r3.w));
    }
    float nb[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float tm = mx[h][j] * qks;  // the tile's max (log2 units)
        const float dm = tm - mrow[h][j];  // > 0: the tile raises the running max
        const float e = ex2(-fabsf(dm));   // the fold factor that is not 1 (bitwise 2^(m_old - m_new) / 2^(tm - m_new))
        pa[h][j] = dm > 0.f ? e : 1.f;
        pf[h][j] = dm > 0.f ? 1.f : e;
        mrow[h][j] = fmaxf(mrow[h][j], tm);
        nb[h][j] = 8.f - tm;  // P scaled by 2^8 below the tile's max
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float p0 = ex2(fmaf(x[h][hf][0], qks, nb[h][0]));
        const float p1 = ex2(fmaf(x[h][hf][1], qks, nb[h][1]));
        const float p2 = ex2(fmaf(x[h][hf][2], qks, nb[h][0]));
        const float p3 = ex2(fmaf(x[h][hf][3], qks, nb[h][1]));
        ps0 += p0 + p2;
        ps1 += p1 + p3;
        const int r0 = 2 * a4, r1 = r0 + 1, cb = 4 * hf + warp;
        a26_sts16(sPa + h * 1024 + r0 * 128 + ((cb ^ r0) << 4) + 2 * g4, a26_e4m3x2(p0, p2));
        a26_sts16(sPa + h * 1024 + r1 * 128 + ((cb ^ r1) << 4) + 2 * g4, a26_e4m3x2(p1, p3));
      }
      lrow[h][0] = fmaf(pf[h][0], ps0, lrow[h][0] * pa[h][0]);
      lrow[h][1] = fmaf(pf[h][1], ps1, lrow[h][1] * pa[h][1]);
    }
    fence_async_smem();
    named_bar(1, 128);  // every warp's P^T is in sP
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        a26_pv(ot[h], va[h][ks][0], va[h][ks][1], va[h][ks][2], va[h][ks][3], dP + (uint64_t)(64 * h + 2 * ks), ks);
    wgmma_commit();
    if (last) {  // the segment's FP32 partial: O from the accumulator, the row sums over the lane groups and warps (fixed order)
      float lt[2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float l = lrow[h][j];
          l += __shfl_xor_sync(FULLM, l, 4);
          l += __shfl_xor_sync(FULLM, l, 8);
          l += __shfl_xor_sync(FULLM, l, 16);
          lt[h][j] = l;
        }
      if (g4 == 0) sRed[warp * 4 + a4] = make_float4(lt[0][0], lt[0][1], lt[1][0], lt[1][1]);
      a26_wait0();
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
      fold();
#pragma unroll
      for (int h = 0; h < 2; ++h) {  // folded: the next tile's fold is a no-op
        pa[h][0] = pa[h][1] = 1.f;
        pf[h][0] = pf[h][1] = 0.f;
      }
      const long long slot = (long long)c + iC.u;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int row = 8 * h + 2 * a4 + j;
          *reinterpret_cast<float2*>(a.part_o + (slot * 16 + row) * 64 + 16 * warp + 2 * g4) = make_float2(o[h][j], o[h][2 + j]);
        }
      named_bar(1, 128);
      if (warp == 0 && g4 == 0) {
        const float4 u0 = sRed[a4], u1 = sRed[4 + a4], u2 = sRed[8 + a4], u3 = sRed[12 + a4];
        const float L[4] = {((u0.x + u1.x) + u2.x) + u3.x, ((u0.y + u1.y) + u2.y) + u3.y, ((u0.z + u1.z) + u2.z) + u3.z,
                            ((u0.w + u1.w) + u2.w) + u3.w};
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 2; ++j) a.part_ml[slot * 16 + 8 * h + 2 * a4 + j] = make_float2(mrow[h][j], L[2 * h + j]);
      }
    }
    adv(iC);
    stg = (stg + 1 == S) ? 0 : stg + 1;
  }
  a26_wait0();
  cpa_wait<0>();
}

template <int S, bool P1, int GC = 0, bool FP = false>
static int launch_watt(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_wkern<S, P1, GC, FP>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  const size_t smem = wsmem_fixed<S, FP>() + (size_t)(2 * a.B + 1) * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = FP ? 0 : 1;  // ATT-048: the fused kernel reads only the call's inputs: plain stream order (no programmatic dependency)
  cudaLaunchKernelEx(&cfg, att_wkern<S, P1, GC, FP>, a);
  return (int)cudaGetLastError();
}

template <int L_, int S, int MODE, bool P1, int GC = 0>
static int launch_att(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_kern<L_, S, MODE, P1, GC>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  const size_t smem = smem_fixed<L_, S>() + (size_t)(2 * a.B + 1) * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(KCfg<L_>::NTHR, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, att_kern<L_, S, MODE, P1, GC>, a);
  return (int)cudaGetLastError();
}

// ATT-014: the fixed-geometry verify instances (defined after att_comb_launch, so every earlier kernel keeps its relative order)
static int launch_verws_fx(const AttArgs& a, int grid, cudaStream_t st, int flow);

extern "C" int att_main_launch(const void* q8, const void* kc, const void* vc, const void* pt, const void* seq,
                               const void* ks, void* part_o, void* part_ml, int B, int L, int Hq, int Hkv, int page,
                               int max_pages, float qk_scale, int grid, int stages, int mode, int min_tok,
                               int fxmask, int Lr, const void* qkv, const void* loc, const void* vs, int qkv_stride, int fused,
                               void* stream) {
  AttArgs a;
  a.Lr = Lr;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.loc = (const long long*)loc;
  a.vs = (const float*)vs;
  a.qkv_stride = qkv_stride;
  a.q8 = (const uint8_t*)q8;
  a.kc = (const uint8_t*)kc;
  a.vc = (const uint8_t*)vc;
  a.pt = (const int*)pt;
  a.seq = (const int*)seq;
  a.ks = (const float*)ks;
  a.part_o = (float*)part_o;
  a.part_ml = (float2*)part_ml;
  a.B = B;
  a.Hq = Hq;
  a.page = page;
  a.max_pages = max_pages;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.rowstride = Hkv * 64;
  a.min_tok = min_tok;
  a.qk_scale = qk_scale;
  cudaStream_t st = (cudaStream_t)stream;
  const bool p1 = page == 1;
  // ATT-005 fixed-geometry instances: tp8 / page-1 shapes (Hq 16, Hkv 2, B <= 32) on the 132-SM grids, when the 32-bit range
  // arithmetic cannot overflow (every cache length is <= max_pages * page); bit 0 of fxmask
  const unsigned long long lim = (unsigned long long)B * (unsigned long long)max_pages * (unsigned long long)page * (unsigned long long)grid;
  const bool fxg = p1 && Hq == 16 && Hkv == 2 && B >= 1 && B <= 32 && lim < (1ull << 32);
  if (fused && L == 1 && mode == 0 && fxg && B >= 2 && stages == 3 && grid == 264)
    return launch_watt<3, true, 264, true>(a, grid, st);
  return -62;
}
"""
_AD062_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
extern "C" int att_main_launch(const void* q8, const void* kc, const void* vc, const void* pt, const void* seq,
                               const void* ks, void* part_o, void* part_ml, int B, int L, int Hq, int Hkv, int page,
                               int max_pages, float qk_scale, int grid, int stages, int mode, int min_tok,
                               int fxmask, int Lr, const void* qkv, const void* loc, const void* vs, int qkv_stride,
                               int fused, void* stream);
extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream);
extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream);

int64_t att_main(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                 torch::Tensor ks, torch::Tensor part_o, torch::Tensor part_ml, int64_t B, int64_t L, int64_t Hq,
                 int64_t Hkv, int64_t page, int64_t max_pages, double qk_scale, int64_t grid, int64_t stages,
                 int64_t mode, int64_t min_tok, int64_t fxmask, int64_t Lr, torch::Tensor qkv, torch::Tensor loc,
                 torch::Tensor vs, int64_t qkv_stride, int64_t fused) {
  return att_main_launch(q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), pt.data_ptr(), seq.data_ptr(), ks.data_ptr(),
                         part_o.data_ptr(), part_ml.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)page,
                         (int)max_pages, (float)qk_scale, (int)grid, (int)stages, (int)mode, (int)min_tok, (int)fxmask,
                         (int)Lr, qkv.data_ptr(), loc.data_ptr(), vs.data_ptr(), (int)qkv_stride, (int)fused,
                         (void*)at::cuda::getCurrentCUDAStream().stream());
}

"""
_AD062_EXT = []
def _ad062_ext():
    if not _AD062_EXT:
        name = "ad062_dec_" + hashlib.sha1((_AD062_SRC + _AD062_CPP).encode()).hexdigest()[:12]
        _AD062_EXT.append(load_inline(name=name, cpp_sources=_AD062_CPP, cuda_sources=_AD062_SRC,
            functions=["att_main"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    return _AD062_EXT[0]

_AD062_ALIGNCOMB_SRC = (r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define FULLM 0xffffffffu
struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
};

"""
    + _COMB_DEVICE_HELPERS_SRC
    + r"""// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
template <int RPC>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs a) {
  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0, wp = 0, wt = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v; wt += (v + 127) / 128;
      if (i < b) { pre += v; wp += (v + 127) / 128; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
      wp += __shfl_xor_sync(FULLM, wp, o);
      wt += __shfl_xor_sync(FULLM, wt, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    int c0 = (int)(((long long)(wp + 1) * G - 1) / wt);
    int c1 = (int)(((long long)(wp + (len + 127) / 128) * G - 1) / wt);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    d0 = __fdividef(1.f, d0);
    d1 = __fdividef(1.f, d1);
    asm volatile("" : "+f"(d0), "+f"(d1) :: "memory");
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);  // partial rows per unit: the token slots of the main kernel's layout (ATT-034: 8 for padded blocks)
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / rpc, 1, 1);
  cfg.blockDim = dim3(rpc >= 2 ? 32 * rpc : 256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (rpc == 8) cudaLaunchKernelEx(&cfg, att_comb<8>, a);
  else if (rpc == 4) cudaLaunchKernelEx(&cfg, att_comb<4>, a);
  else if (rpc == 2) cudaLaunchKernelEx(&cfg, att_comb<2>, a);
  else cudaLaunchKernelEx(&cfg, att_comb<1>, a);
  return (int)cudaGetLastError();
}

// ===== ATT-052 =====
// ATT-052: the verify-32 combine in ONE wave (defined last: every earlier kernel keeps its place in the module).
// att_comb<8> runs a warp per (token, q head) row: 512 CTAs of 256 threads at 111 registers fit 2 per SM (264 slots), so 248 CTAs form a
// second wave behind the first wave's merges. att_comb16 gives a warp TWO rows (a CTA = the 16 q heads of one (token, KV pair); they
// share the range arithmetic), launches 256 CTAs and is bounded to 128 registers, so every CTA is resident while the main kernel's last
// CTAs finish. Per row the arithmetic is att_comb<8>'s, operation for operation (the outputs are bitwise equal):
//   * lane group g (8 lanes) merges the partials c0 + g + 4 k. When a row has at most 4 * KBF partials every lane group has at most KBF
//     real ones, and att_comb's KB = 8 batch is those KBF slots plus masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l
//     and O (weight 0, or 1 when every slot of the batch is masked): the fast path merges the KBF slots of both rows with all loads in
//     flight together. Rows with more partials run att_comb's own batch loop;
//   * the butterfly over the 4 lane groups, vsc / l, RMSNorm and sigmoid(gate) are att_comb's. att_comb read the finished row from lane
//     group 0 only: here lane group 0's l and O are broadcast and each lane group finishes one of the row's four bf16 pairs; the
//     1 + exp(-gate) of the lane's pair does not depend on the partials and is computed before the wait.
__device__ __forceinline__ void comb16_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo,
                                               float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;  // att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void comb16_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1,
                                            __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr * d0, x1 * rr * d1);
}

template <int KBF>
__global__ void __launch_bounds__(256, 2) att_comb16(const CombArgs a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rid = blockIdx.x * 16 + warp * 2;  // the warp's first row (token tok, head h); its second row is head h + 1
  const int tok = rid / a.Hq, h = rid - tok * a.Hq;
  const int b = tok / a.L, j = tok - b * a.L;
  const int pr = h >> 4, r = j * 16 + (h & 15);
  const int lg = lane >> 3, sub = lane & 7;
  // the gate pair of this lane (dims 8 sub + 2 lg, + 1) of each row; 1 + exp(-gate) is an input-only term
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[32]);
  float d00 = 1.f + __expf(-g0.x), d01 = 1.f + __expf(-g0.y), d10 = 1.f + __expf(-g1.x), d11 = 1.f + __expf(-g1.y);
  int pre = 0, tot = 0;
  for (int i = lane; i < a.B; i += 32) {
    const int v = a.seq[i];
    tot += v;
    if (i < b) pre += v;
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) {
    pre += __shfl_xor_sync(FULLM, pre, off);
    tot += __shfl_xor_sync(FULLM, tot, off);
  }
  const int len = a.seq[b];
  const long long T = (long long)tot << a.nps;
  const long long gl = T / a.min_tok;
  const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
  const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
  const long long u = ((long long)b << a.nps) + pr;
  int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
  const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
  asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11));  // the range and the gate terms are done before the wait
  d00 = __fdividef(1.f, d00); d01 = __fdividef(1.f, d01);
  d10 = __fdividef(1.f, d10); d11 = __fdividef(1.f, d11);
  asm volatile("" : "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11) :: "memory");
  gdc_wait();
  float M[2], l[2], o[2][8];
  if (__builtin_expect(c1 - c0 < 4 * KBF, 1)) {
    float2 ml[2][KBF];
    float4 xa[2][KBF], xb[2][KBF];
#pragma unroll
    for (int k = 0; k < KBF; ++k) {
      const int c = c0 + lg + 4 * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        const float4* po = reinterpret_cast<const float4*>(a.part_o + base * 64) + 2 * sub;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = a.part_ml[base + i];
          xa[i][k] = po[16 * i];
          xb[i][k] = po[16 * i + 1];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = make_float2(-1e30f, 0.f);
          xa[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          xb[i][k] = xa[i][k];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float mb = -1e30f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[i][k].x);
      float ls = 0.f;
      float os[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) {
        const float w = ex2(ml[i][k].x - mb);
        ls += w * ml[i][k].y;
        os[0] += w * xa[i][k].x; os[1] += w * xa[i][k].y; os[2] += w * xa[i][k].z; os[3] += w * xa[i][k].w;
        os[4] += w * xb[i][k].x; os[5] += w * xb[i][k].y; os[6] += w * xb[i][k].z; os[7] += w * xb[i][k].w;
      }
      M[i] = mb;
      l[i] = ls;
#pragma unroll
      for (int k = 0; k < 8; ++k) o[i][k] = os[k];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) comb16_generic(a, u, c0, c1, r + i, lg, sub, M[i], l[i], o[i]);
  }
  __nv_bfloat16* orow = a.out + (long long)tok * a.Hq * 64 + h * 64;
  comb16_tail(M[0], l[0], o[0], lane, lg, sub, vsc, a.eps, d00, d01, orow);
  comb16_tail(M[1], l[1], o[1], lane, lg, sub, vsc, a.eps, d10, d11, orow + 64);
}

extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream) {
  CombArgs a;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / 16, 1, 1);  // a CTA = the 16 rows of one (token, KV pair): Hq is a multiple of 16
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, att_comb16<2>, a);
  return (int)cudaGetLastError();
}
""")
_AD062_ALIGNCOMB_EXT = []
def _ad062_aligncomb_ext():
    if not _AD062_ALIGNCOMB_EXT:
        name = "ad062_ac_" + hashlib.sha1((_AD062_ALIGNCOMB_SRC + _COMB_CPP_SRC).encode()).hexdigest()[:12]
        _AD062_ALIGNCOMB_EXT.append(load_inline(name=name, cpp_sources=_COMB_CPP_SRC, cuda_sources=_AD062_ALIGNCOMB_SRC,
            functions=["att_comb", "att_comb16"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    return _AD062_ALIGNCOMB_EXT[0]

_AD076_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define ATT_TN 128
#define FULLM 0xffffffffu
#define ATT017_V_GTHR 60000.0f
#define ATT017_V_LAZY 1.0f
#define ATT017_V_MARGP 2.0f
#define ATT017_V_MARGR 2.0f
// ATT-014 helpers. opaque_trunc: the truncation of a value LLVM knows nothing about (the comparisons of span in the producer / consumer
// are canonicalized by the kind of instruction that defines it). ballot_imm: a warp ballot with an immediate member mask.
__device__ __forceinline__ int opaque_trunc(long long x) {
  asm volatile("" : "+l"(x));
  return (int)x;
}
__device__ __forceinline__ unsigned ballot_imm(bool p) {
  unsigned r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n vote.sync.ballot.b32 %0, q, 0xffffffff;\n}\n" : "=r"(r) : "r"((int)p));
  return r;
}

struct AttArgs {
  const uint8_t* q8;
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;
  const float* ks;
  float* part_o;
  float2* part_ml;
  int B, Hq, page, max_pages, nps, rowstride, min_tok;
  float qk_scale;
  int Lr;  // ATT-034: real tokens per request of a padded verify block (PADL instances only; 8 slots)
  // ATT-048 (fused-prologue instances only): the inputs the folded prologue reads
  const __nv_bfloat16* qkv;  // [tokens][qkv_stride]: q (16 x 64) | k (2 x 64) | v (2 x 64) | gate
  const long long* loc;      // cache_loc [tokens]
  const float* vs;           // v_scale
  int qkv_stride;            // elements
  int boundary_cost;          // AD-115: restart charge code of the request-boundary partition (see fx_range)
};

struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(uint32_t d, const void* s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
}
__device__ __forceinline__ void cpa16z(uint32_t d, const void* s) {  // 16 zero bytes, nothing read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(0) : "memory");
}
__device__ __forceinline__ void cpa16s(uint32_t d, const void* s, int bytes) {  // bytes 16 or 0 (zero fill)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cpa4(uint32_t d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(s) : "memory");
}
// the barrier's phase completes once all of this thread's earlier cp.async copies have landed (count = producer threads)
__device__ __forceinline__ void cpa_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  }
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
// bytes (x0, x1, x2, x3) as e4m3, x0 in the lowest byte
__device__ __forceinline__ uint32_t pk4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// ATT-010: e4m3x2 halves -> f16x2 and the native f16 HMMA the sm_90 lowering of mma8 is made of (see mma8h).
__device__ __forceinline__ uint32_t cvt_lo(uint32_t x) {  // bytes 0, 1 of x as f16x2 (exact)
  uint32_t d;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n}\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt_hi(uint32_t x) {  // bytes 2, 3
  uint32_t d;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, hi;\n}\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ void hmma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// mma8 with the A operand pre-unpacked (l* = bytes 0,1 of each A register as f16x2, h* = bytes 2,3): C + (hi.Bhi + lo.Blo), the order
// of the sm_90 lowering of mma.m16n8k32.e4m3 (two f16 HMMAs chained from zero, then one FP32 add into C): bitwise the same result
__device__ __forceinline__ void mma8h(float* c, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3, uint32_t h0, uint32_t h1,
                                      uint32_t h2, uint32_t h3, uint32_t b0, uint32_t b1) {
  float r[4] = {0.f, 0.f, 0.f, 0.f};
  hmma16(r, l0, l1, l2, l3, cvt_lo(b0), cvt_lo(b1));
  hmma16(r, h0, h1, h2, h3, cvt_hi(b0), cvt_hi(b1));
  c[0] += r[0];
  c[1] += r[1];
  c[2] += r[2];
  c[3] += r[3];
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

struct It {
  int u, t, x;  // unit (request * npair + pair), token offset in the unit, position from the CTA's first token
};

// ATT-005 fixed-geometry range setup (template argument GC > 0 of att_kern / att_verws / att_comb). The host checks: B <= 32,
// Hkv 2 (one KV pair per request, so units are sequences), Hq 16, grid == GC and GC * B * (longest cache length) < 2^32. Lane i
// of every warp holds request i's length v: the scan, the batch total, the CTA's share [lo, hi) of the concatenated ranges and
// its first (request, offset) come from shuffles and one ballot -- no shared-memory round trip, no barrier and, when the batch
// is long enough for the whole grid (total >= GC * min_tok, the common case), no run-time division.
struct FxRange {
  int span, bl, t;
  bool ok;
};
// AD-118: the per-CTA share (the batch's 128-key tiles T over the grid G) above which AD-115's cap binds. At or below it a full
// grid keeps k = k_max (cost 3) even when that adds a tile to CTAs without a request start: measured on the 4-stage ring, cost 3
// beat the cap on such inputs at shares 74-153 (verify 16 / 32 full), 99.5 (B28 ctx60000) and 170.5 (B24 ctx120000) tiles per CTA,
// tied at 113.7 (B16 ctx120000) and lost at 227 (B32 ctx120000 equal lengths, where the extra tile is not repaid).
#define AD118_CAP_SHARE 190u
template <int GC>
__device__ __forceinline__ FxRange fx_range(const AttArgs& a, int lane, int c, int v) {
  // AD-115: work in 64-key units. Request b weighs 2 n_b + k units (n_b = its 128-key tiles): k virtual units before its first tile,
  // so a CTA that holds a request start (and pays the restart: PV drain, partial flush, q reload) takes k units less real work. A
  // unit coordinate inside a real tile floors to the tile start (the tile belongs to the CTA holding its second unit), so CTA
  // starts stay 128-aligned. The launch's min_tok % 256 carries the code: bits 0..5 k_max, bit 6 the cap. With the cap, on a full
  // grid holding more than AD118_CAP_SHARE tiles per CTA (AD-118; at or below it k = k_max, see AD118_CAP_SHARE), k is k_max,
  // else k_max - 1, else 4: the largest that gives no CTA without a request start more real tiles than k = 4
  // (two tiles, AD-104's charge) does. Such a CTA holds at most ceil(ceil(W_4 / G) / 2) = ceil(W_4 / 2G) tiles (W_k = 2 T + k B
  // units, T the batch's real tiles), so k must keep W_k within W_4 rounded up to a multiple of 2 G: (k - 4) B <= slack =
  // (-W_4) mod 2 G. The extra charge is spent only inside that rounding slack. A batch that does not fill the grid keeps k = 4.
  // The combines compute the same k (ad115_cost there). k comes from two warp reductions before the scan, and the tail uses the
  // shuffled prefix wxk = wx + k, so the code after this function compiles exactly as with a fixed charge (AD-115 desk SASS check).
  int k = a.boundary_cost & 63;
  if (a.boundary_cost & 64) {
    const unsigned toks = __reduce_add_sync(FULLM, (unsigned)v);
    const unsigned tiles = __reduce_add_sync(FULLM, (unsigned)(v + 127) >> 7);  // v >= 0
    const int r4 = (int)((2u * tiles + 4u * (unsigned)a.B) % (2u * GC));
    // AD-118: the cap binds only above AD118_CAP_SHARE tiles per CTA; at or below it any k <= k_max fits (2 G > (k_max - 4) B)
    const int slack = tiles > AD118_CAP_SHARE * GC ? (r4 ? 2 * GC - r4 : 0) : 2 * GC;
    const bool full = (unsigned long long)toks >= (unsigned long long)GC * (unsigned)a.min_tok;
    k = full ? ((k - 4) * a.B <= slack ? k : ((k - 5) * a.B <= slack ? k - 1 : 4)) : 4;
  }
  int incl = v, wi = 2 * ((v + 127) / 128) + (lane < a.B ? k : 0);
  const int nw = wi;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(FULLM, incl, o);
    const int w = __shfl_up_sync(FULLM, wi, o);
    if (lane >= o) { incl += n; wi += w; }
  }
  const uint32_t tot = (uint32_t)__shfl_sync(FULLM, incl, 31);
  const uint32_t wt = (uint32_t)__shfl_sync(FULLM, wi, 31);
  const uint32_t excl = (uint32_t)(incl - v), wx = (uint32_t)(wi - nw);
  const uint32_t wxk = wx + (uint32_t)k;
  uint32_t lo, hi;
  FxRange r;
  r.ok = true;
  if (__builtin_expect((unsigned long long)tot >= (unsigned long long)GC * (unsigned)a.min_tok, 1)) {
    lo = (uint32_t)c * wt / GC;
    hi = (uint32_t)(c + 1) * wt / GC;
  } else {
    const uint32_t G = max(1u, tot / (uint32_t)a.min_tok);
    if ((uint32_t)c >= G) { r.ok = false; r.span = r.bl = r.t = 0; return r; }
    lo = (uint32_t)c * wt / G;
    hi = (uint32_t)(c + 1) * wt / G;
  }
  const unsigned ml = __ballot_sync(FULLM, lane >= 1 && lane < a.B && wx <= lo);
  const unsigned mh = __ballot_sync(FULLM, lane >= 1 && lane < a.B && wx <= hi);
  r.bl = __popc(ml);
  const int bh = __popc(mh);
  r.t = 128 * (max(0, (int)(lo - __shfl_sync(FULLM, wxk, r.bl))) >> 1);
  const uint32_t lo_token = __shfl_sync(FULLM, excl, r.bl) + r.t;
  const uint32_t hi_local = min((uint32_t)__shfl_sync(FULLM, v, bh), (uint32_t)(128 * (max(0, (int)(hi - __shfl_sync(FULLM, wxk, bh))) >> 1)));
  const uint32_t hi_token = __shfl_sync(FULLM, excl, bh) + hi_local;
  r.span = (int)(hi_token - lo_token);
  r.ok = r.span > 0;
  return r;
}

// Per q_len: L_ = 1 (decode: 4 warps, 16 rows = the pair's 16 q heads) or 8 (verify: 8 warps, 128 rows).
template <int L_> struct KCfg {
  static constexpr int NW = (L_ == 1) ? 4 : 8;
  static constexpr int NTHR = NW * 32;
  static constexpr int QB = 16 * L_ * 64;                     // FP8 q bytes of one unit
  static constexpr int SST = 32768 + QB;                      // stage: [K 16 KB | V 16 KB | q]
  static constexpr int SCR = (L_ == 1) ? 16 * 68 : 4 * 32 * 68;  // merge scratch (floats)
  static constexpr int NML = (L_ == 1) ? 64 : 256;            // per-warp row max / sum slots (floats each)
};
template <int L_, int S> constexpr size_t smem_fixed() {
  return (size_t)S * (KCfg<L_>::SST + ATT_TN * 4) + (size_t)(KCfg<L_>::SCR + 2 * KCfg<L_>::NML) * 4;
}

// One persistent CTA per equal share of the concatenated (request, kv pair) token ranges, as tiles of <= 128 tokens
// that never straddle a unit. Ring of S stages, each 128 B token row with its 16 B chunks XOR-swizzled by (row & 7).
// Decode: warp w of 4 owns tokens 32w..32w+31 of every tile and all 16 rows (block-diagonal Q over the pair's two kv
// heads); P.V transposed (O^T = V^T P^T) so P^T comes straight from the score registers. Verify: warp w of 8 owns kv
// head w>>2, rows 32*((w>>1)&1).. of its 64 (8 heads x 8 positions) and tokens 64*(w&1).. of every tile.
// Per segment (CTA, unit): one FP32 partial (rows x 64, row max in log2 units, row sum of 2^8-scaled weights).
// MODE 0: attention; MODE 1: the memory stream alone (no math, no output).
// GC > 0: fixed-geometry instance (fx_range above); GC == 0: the generic kernel.
template <int L_, int S, int MODE, bool P1, int GC = 0>
__global__ void __launch_bounds__(KCfg<L_>::NTHR, 1) att_kern(const AttArgs a) {
  using C = KCfg<L_>;
  constexpr int NTHR = C::NTHR, SST = C::SST, D = S - 1;
  constexpr bool FX = GC > 0;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sKV = smem;
  int* sIdx = reinterpret_cast<int*>(smem + S * SST);
  float* sScr = reinterpret_cast<float*>(sIdx + S * ATT_TN);
  float* sM = sScr + C::SCR;
  float* sL = sM + C::NML;
  int* sLen = reinterpret_cast<int*>(sL + C::NML);
  int* sPre = sLen + a.B;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (MODE == 0) gdc_launch();
  const int c = blockIdx.x;
  const int nps = FX ? 0 : a.nps, npm = (1 << nps) - 1;
  const int RS = FX ? 128 : a.rowstride, HQ = FX ? 16 : a.Hq;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  if constexpr (FX) {
    const int v = (lane < a.B) ? a.seq[lane] : 0;
    if (L_ == 1)
      for (int i = tid; i < C::SCR; i += NTHR) sScr[i] = 0.f;  // independent of v: runs in the shadow of the length load
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();  // sLen and the zeroed merge scratch
  } else {
    for (int i = tid; i < a.B; i += NTHR) sLen[i] = a.seq[i];
    if (L_ == 1)
      for (int i = tid; i < C::SCR; i += NTHR) sScr[i] = 0.f;
    __syncthreads();
    if (warp == 0) {
      int carry = 0;
      for (int base = 0; base < a.B; base += 32) {
        int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int n = __shfl_up_sync(FULLM, v, o);
          if (lane >= o) v += n;
        }
        if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
        carry += __shfl_sync(FULLM, v, 31);
      }
      if (lane == 0) sPre[0] = 0;
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    const long long gl = T / a.min_tok;
    const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
    if (c >= G) return;
    const long long lo = (long long)c * T / G;
    span_v = (int)((long long)(c + 1) * T / G - lo);
    int bl = 0, bh = a.B;
    while (bh - bl > 1) {
      const int md = (bl + bh) >> 1;
      if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
    }
    const long long off = lo - ((long long)sPre[bl] << nps);
    const int len0 = sLen[bl];
    const int p0 = (int)(off / len0);
    it0_v.u = (bl << nps) + p0;
    it0_v.t = (int)(off - (long long)p0 * len0);
    it0_v.x = 0;
  }
  const int span = span_v;
  const It it0 = it0_v;
  const float qks = a.qk_scale * a.ks[0];

  auto cnt_of = [&](const It& it) -> int {
    const int len = sLen[it.u >> nps];
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = sLen[it.u >> nps];
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };
  auto issue_idx = [&](const It& it, int slot) {
    if (it.x < span) {
      const int n = cnt_of(it);
      if (tid < n) {
        const int tt = it.t + tid;
        const int* src = a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page);
        cpa4(su32(sIdx + slot * ATT_TN + tid), src);
      }
    }
  };
  auto issue_data = [&](const It& it, int stg) {
    if (it.x < span) {
      constexpr int RP = NTHR / 8;  // token rows per pass
      const int n = cnt_of(it);
      const bool first = (it.x == 0) || (it.t == 0);
      const int b = it.u >> nps, pr = it.u & npm;
      const int ch = tid & 7, r0 = tid >> 3;
      const uint8_t* kb = a.kc + pr * 128 + ch * 16;
      const uint8_t* vb = a.vc + pr * 128 + ch * 16;
      uint8_t* st = sKV + stg * SST;
      const uint32_t dk = su32(st) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      const int* ix = sIdx + stg * ATT_TN + r0;
#pragma unroll
      for (int j = 0; j < ATT_TN / RP; ++j) {
        const int i = r0 + RP * j;
        const uint32_t d = dk + j * RP * 128;
        const bool ok = i < n;
        const int e = ok ? ix[RP * j] : 0;
        // 32-bit byte offsets: the host routes caches of 4 GB or more to FA3
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((it.t + i) % a.page)) * (uint32_t)RS;
        cpa16s(d, kb + off, ok ? 16 : 0);
        cpa16s(d + 16384, vb + off, ok ? 16 : 0);
      }
      if (MODE == 0 && first) {
        if (L_ == 1) {
          if (tid < 64) cpa16(su32(st + 32768 + tid * 16), a.q8 + ((long long)b * HQ + 16 * pr) * 64 + tid * 16);
        } else {
          // q rows of the unit as [kv head][position][head in group][64 B]
          for (int ci = tid; ci < 16 * L_ * 4; ci += NTHR) {
            const int j = ci >> 6, h16 = (ci >> 2) & 15, part = ci & 3;
            const uint8_t* src = a.q8 + (((long long)b * L_ + j) * HQ + 16 * pr + h16) * 64 + part * 16;
            cpa16(su32(st + 32768 + ((h16 >> 3) * (8 * L_) + j * 8 + (h16 & 7)) * 64 + part * 16), src);
          }
        }
      }
    }
  };

  // Ring schedule: commit group g holds the data of tile g and the page-table entries of tile g + D; the entries of
  // tiles 0..D-1 come first in their own group. Tile g uses stage g % S and index slot g % S.
  It iI = it0, iD = it0, iC = it0;
  for (int j = 0; j < D; ++j) { issue_idx(iI, j); adv(iI); }
  cpa_commit();
  gdc_wait();  // the prologue's q rows and new cache rows are complete and visible past this point
  cpa_wait<0>();
  __syncthreads();
  for (int j = 0; j < D; ++j) {
    if (j) __syncthreads();  // index slot (j + D) % S held tile j - 1's entries, read in the previous step
    issue_data(iD, j);
    adv(iD);
    issue_idx(iI, (j + D) % S);
    adv(iI);
    cpa_commit();
  }

  // consumer state
  constexpr int NQA = (L_ == 1) ? 8 : 16;
  constexpr int NR = (L_ == 1) ? 2 : 4;      // rows per thread (softmax)
  constexpr int NACC = (L_ == 1) ? 8 : 16;   // accumulator fragments
  uint32_t qa[NQA];
  float mrow[NR], lrow[NR];
  float acc[NACC][4];
#pragma unroll
  for (int k = 0; k < NQA; ++k) qa[k] = 0u;
  uint32_t qlo[8], qhi[8];  // L_ == 1: the f16 halves of the q fragments (ATT-010)
#pragma unroll
  for (int k = 0; k < 8; ++k) qlo[k] = qhi[k] = 0u;
#pragma unroll
  for (int k = 0; k < NR; ++k) { mrow[k] = -1e30f; lrow[k] = 0.f; }
#pragma unroll
  for (int g = 0; g < NACC; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;

  const int sw = lane & 7, mi = lane >> 3, a4 = lane & 3, g4 = lane >> 2;
  int stg = 0;
#pragma unroll 1
  while (iC.x < span) {
    cpa_wait<D - 1>();
    __syncthreads();
    {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }
    const int n = cnt_of(iC);
    const int lenC = sLen[iC.u >> nps];
    const bool first = (iC.x == 0) || (iC.t == 0);
    const bool last = (iC.t + n == lenC) || (iC.x + n == span);
    if (MODE == 0) {
      uint8_t* st = sKV + stg * SST;
      const uint32_t sK = su32(st);
      const uint32_t sV = sK + 16384;
      if (L_ == 1) {
        // ------------------------------------------------------------------------------------------ decode
        if (first) {
          const uint32_t q = su32(st + 32768) + g4 * 64 + a4 * 4;
          qa[0] = lds32(q);
          qa[1] = lds32(q + 16);
          qa[2] = lds32(q + 32);
          qa[3] = lds32(q + 48);
          qa[4] = lds32(q + 512);
          qa[5] = lds32(q + 528);
          qa[6] = lds32(q + 544);
          qa[7] = lds32(q + 560);
#pragma unroll
          for (int k = 0; k < 8; ++k) { qlo[k] = cvt_lo(qa[k]); qhi[k] = cvt_hi(qa[k]); }
          mrow[0] = mrow[1] = -1e30f;
          lrow[0] = lrow[1] = 0.f;
#pragma unroll
          for (int g = 0; g < 8; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;
        }
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        const uint32_t kb = sK + (warp * 32 + sw) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t b0, b1, b2, b3;
          ldsm4(kb + j * 1024 + ((mi ^ sw) << 4), b0, b1, b2, b3);
          mma8h(s[j], qlo[0], 0u, qlo[1], 0u, qhi[0], 0u, qhi[1], 0u, b0, b1);
          mma8h(s[j], qlo[2], 0u, qlo[3], 0u, qhi[2], 0u, qhi[3], 0u, b2, b3);
          ldsm4(kb + j * 1024 + (((4 + mi) ^ sw) << 4), b0, b1, b2, b3);
          mma8h(s[j], 0u, qlo[4], 0u, qlo[5], 0u, qhi[4], 0u, qhi[5], b0, b1);
          mma8h(s[j], 0u, qlo[6], 0u, qlo[7], 0u, qhi[6], 0u, qhi[7], b2, b3);
        }
        if (n < ATT_TN) {
          const int tb = warp * 32 + a4 * 2;
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e)
              if (tb + j * 8 + e >= n) { s[j][e] = -INFINITY; s[j][2 + e] = -INFINITY; }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
          mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
        const float mn0 = fmaxf(mrow[0], mx0 * qks), mn1 = fmaxf(mrow[1], mx1 * qks);
        const float al0 = ex2(mrow[0] - mn0), al1 = ex2(mrow[1] - mn1);
        mrow[0] = mn0;
        mrow[1] = mn1;
        const float nb0 = 8.f - mn0, nb1 = 8.f - mn1;  // P scaled by 2^8: e4m3 keeps 8 more binades of small weights
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            s[j][e] = ex2(fmaf(s[j][e], qks, nb0));
            s[j][2 + e] = ex2(fmaf(s[j][2 + e], qks, nb1));
            ps0 += s[j][e];
            ps1 += s[j][2 + e];
          }
        }
        lrow[0] = lrow[0] * al0 + ps0;
        lrow[1] = lrow[1] * al1 + ps1;
        if (__any_sync(FULLM, (al0 != 1.f) || (al1 != 1.f))) {  // rescale only when a running max moved
          const int src = a4 * 8;
          const float a00 = __shfl_sync(FULLM, al0, src), a01 = __shfl_sync(FULLM, al0, src + 4);
          const float a10 = __shfl_sync(FULLM, al1, src), a11 = __shfl_sync(FULLM, al1, src + 4);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            acc[g][0] *= a00; acc[g][1] *= a01; acc[g][2] *= a00; acc[g][3] *= a01;
            acc[g + 4][0] *= a10; acc[g + 4][1] *= a11; acc[g + 4][2] *= a10; acc[g + 4][3] *= a11;
          }
        }
        // O^T += V^T P^T: A = V^T (16 dims x 32 tokens per chunk; ldmatrix.trans + byte permutes, token order
        // 2a, 2a+1, 8+2a, 9+2a per 16), B = P^T straight from the score accumulators in the same token order
        const uint32_t pb0 = pk4(s[0][0], s[0][1], s[1][0], s[1][1]);
        const uint32_t pb1 = pk4(s[2][0], s[2][1], s[3][0], s[3][1]);
        const uint32_t pc0 = pk4(s[0][2], s[0][3], s[1][2], s[1][3]);
        const uint32_t pc1 = pk4(s[2][2], s[2][3], s[3][2], s[3][3]);
        const uint32_t vb = sV + (warp * 32 + mi * 8 + sw) * 128;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          uint32_t r0, r1, r2, r3;
          ldsm4t(vb + ((g ^ sw) << 4), r0, r1, r2, r3);
          const uint32_t x0 = prmt(r0, r1, 0x6420u), x1 = prmt(r0, r1, 0x7531u);
          const uint32_t x2 = prmt(r2, r3, 0x6420u), x3 = prmt(r2, r3, 0x7531u);
          if (g < 4) mma8(acc[g], x0, x1, x2, x3, pb0, pb1);
          else mma8(acc[g], x0, x1, x2, x3, pc0, pc1);
        }
        if (last) {
          float lt0 = lrow[0], lt1 = lrow[1];
          lt0 += __shfl_xor_sync(FULLM, lt0, 1);
          lt0 += __shfl_xor_sync(FULLM, lt0, 2);
          lt1 += __shfl_xor_sync(FULLM, lt1, 1);
          lt1 += __shfl_xor_sync(FULLM, lt1, 2);
          if (a4 == 0) {
            sM[warp * 16 + g4] = mrow[0];
            sM[warp * 16 + 8 + g4] = mrow[1];
            sL[warp * 16 + g4] = lt0;
            sL[warp * 16 + 8 + g4] = lt1;
          }
          const int h0 = 2 * a4;
          const int de = 2 * g4;
          const long long slot = (long long)c + iC.u;
          const int row = tid >> 3, d0 = (tid & 7) * 8;
          float4* dst = reinterpret_cast<float4*>(a.part_o + (slot * 16 + row) * 64 + d0);
          // ATT-010: each warp parks its raw accumulators in its own 32 K rows of the stage it just consumed (4 KB = 16 rows x 64 floats,
          // columns XOR-swizzled by the row; nothing else reads those rows any more), one barrier, then every thread merges its 8
          // columns of one row over the four warps with the arithmetic of the serial merge it replaces (v = acc0 f0, then
          // v = fma(acc_w, f_w, v) for w = 1, 2, 3): bitwise the same partial, four barriers fewer.
          __syncwarp();  // the warp's ldmatrix reads of these rows (issued collectively) are complete before any lane overwrites them
          float* mine = reinterpret_cast<float*>(st) + warp * 1024;
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const int hb = (g >> 2) * 8, d = (g & 3) * 16 + de;
            const int r0 = hb + h0, r1 = r0 + 1;
            *reinterpret_cast<float2*>(mine + r0 * 64 + (d ^ (((r0 >> 1) & 3) << 3))) = make_float2(acc[g][0], acc[g][2]);
            *reinterpret_cast<float2*>(mine + r1 * 64 + (d ^ (((r1 >> 1) & 3) << 3))) = make_float2(acc[g][1], acc[g][3]);
          }
          __syncthreads();
          const float M = fmaxf(fmaxf(sM[row], sM[16 + row]), fmaxf(sM[32 + row], sM[48 + row]));
          const float f0 = ex2(sM[row] - M), f1 = ex2(sM[16 + row] - M), f2 = ex2(sM[32 + row] - M), f3 = ex2(sM[48 + row] - M);
          const float* base = reinterpret_cast<const float*>(st) + row * 64 + (d0 ^ (((row >> 1) & 3) << 3));
          const float4 a0 = *reinterpret_cast<const float4*>(base), a1 = *reinterpret_cast<const float4*>(base + 4);
          const float4 b0 = *reinterpret_cast<const float4*>(base + 1024), b1 = *reinterpret_cast<const float4*>(base + 1024 + 4);
          const float4 c0 = *reinterpret_cast<const float4*>(base + 2048), c1 = *reinterpret_cast<const float4*>(base + 2048 + 4);
          const float4 e0 = *reinterpret_cast<const float4*>(base + 3072), e1 = *reinterpret_cast<const float4*>(base + 3072 + 4);
          float4 r0v, r1v;
          r0v.x = fmaf(e0.x, f3, fmaf(c0.x, f2, fmaf(b0.x, f1, a0.x * f0)));
          r0v.y = fmaf(e0.y, f3, fmaf(c0.y, f2, fmaf(b0.y, f1, a0.y * f0)));
          r0v.z = fmaf(e0.z, f3, fmaf(c0.z, f2, fmaf(b0.z, f1, a0.z * f0)));
          r0v.w = fmaf(e0.w, f3, fmaf(c0.w, f2, fmaf(b0.w, f1, a0.w * f0)));
          r1v.x = fmaf(e1.x, f3, fmaf(c1.x, f2, fmaf(b1.x, f1, a1.x * f0)));
          r1v.y = fmaf(e1.y, f3, fmaf(c1.y, f2, fmaf(b1.y, f1, a1.y * f0)));
          r1v.z = fmaf(e1.z, f3, fmaf(c1.z, f2, fmaf(b1.z, f1, a1.z * f0)));
          r1v.w = fmaf(e1.w, f3, fmaf(c1.w, f2, fmaf(b1.w, f1, a1.w * f0)));
          dst[0] = r0v;
          dst[1] = r1v;
          if (tid < 16) {
            const float Mt = fmaxf(fmaxf(sM[tid], sM[16 + tid]), fmaxf(sM[32 + tid], sM[48 + tid]));
            float l = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) l += ex2(sM[w * 16 + tid] - Mt) * sL[w * 16 + tid];
            a.part_ml[slot * 16 + tid] = make_float2(Mt, l);
          }
        }
      }
    }
    adv(iC);
    stg = (stg + 1 == S) ? 0 : stg + 1;
  }
  cpa_wait<0>();
}

// ===================================================================================================================
// Verify blocks (q_len 8) on full layers: FP8 wgmma. Two consumer warpgroups (warps 0-3: the pair's first kv head,
// 4-7: the second), each owning its head's 64 rows (8 positions x 8 q heads) over every token of the tile; all 256
// threads share the cp.async producer work of the ring (as in att_kern).
//   S = Q K^T     wgmma m64n128k32 e4m3 (A = q rows from registers, B = the head's 64 B of each swizzled K row)
//   V -> f16      each thread converts one token's 64 values of its head into a double-buffered swizzled f16 tile
//                 (overlaps the QK MMAs)
//   softmax       FP32 in the accumulator layout (rows lane/4 and lane/4 + 8), causal limit inside the block
//   O += P V      wgmma m64n64k16 f16 (A = P from registers, B = the f16 V tile, MN-major), left in flight into the
//                 next tile
__device__ __forceinline__ uint64_t mdesc(uint32_t saddr, uint32_t sbo) {  // 128B swizzle, LBO unused
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) |
         ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
#define VDHI 0x40000040u  // descriptor high word: SBO 1024 B, 128B swizzle
// ATT-041: a coherent load (no .nc) of q8, which the PDL predecessor (the Triton prologue) writes. ptxas treats ld.global.nc as a read of
// immutable data and may schedule it above griddepcontrol.wait; the consumer would then read the previous call's q rows.
__device__ __forceinline__ uint32_t ldg32(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> o0; bytes 2,3 -> o1)
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& o0, uint32_t& o1) {
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(o0), "=r"(o1) : "r"(w));
}
__device__ __forceinline__ uint32_t h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// AD-107: packed-half helpers for the FP16-accumulator consumer
__device__ __forceinline__ uint32_t a107_hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
// AD-121 v2: keep the direct-bits exp2 packed. Clamp x+48 to the half binade
// [32,63], whose codes are 0x5000 + round(32*(x+16)). Subtract and shift to
// obtain f16 P codes, with the same scale of 2 as DLT-236. Additional log2
// rounding is <=1/64. Each difference is <=0x3e0: no inter-half carry.
// Masked -inf becomes zero; high scores become +inf and enter the guard.
__device__ __forceinline__ uint32_t a107_ex2h2(uint32_t x) {
  uint32_t shifted, lower, bounded;
  asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(shifted) : "r"(x), "r"(0x52005200u));
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(lower) : "r"(shifted), "r"(0x50005000u));
  asm("min.f16x2 %0, %1, %2;\n" : "=r"(bounded) : "r"(lower), "r"(0x53e053e0u));
  return (bounded - 0x50005000u) << 5;
}
// The redo uses the identical packed encoder after shifting the saved score.
__device__ __forceinline__ float a121_code(float x) {
  return __uint_as_float(a107_ex2h2(h2(x, x)) & 0xffffu);
}
__device__ __forceinline__ uint32_t a121_pack(float lo, float hi) {
  uint32_t word;
  asm("prmt.b32 %0, %1, %2, 0x5410;\n" : "=r"(word) : "r"(__float_as_uint(lo)), "r"(__float_as_uint(hi)));
  return word;
}
__device__ __forceinline__ float a107_lo(uint32_t w) {
  float f;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.f32.f16 %0, lo;\n}\n" : "=f"(f) : "r"(w));
  return f;
}
__device__ __forceinline__ float a107_hi(uint32_t w) {
  float f;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.f32.f16 %0, hi;\n}\n" : "=f"(f) : "r"(w));
  return f;
}
// the f16x2 scores widened to the champion's FP32 layout (s[2i] = low half of sh[i]) and back
__device__ __forceinline__ void a107_unpack(const uint32_t (&w)[32], float (&f)[64]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    f[2 * i] = a107_lo(w[i]);
    f[2 * i + 1] = a107_hi(w[i]);
  }
}
__device__ __forceinline__ void a107_pack(const float (&f)[64], uint32_t (&w)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) w[i] = h2(f[2 * i], f[2 * i + 1]);
}
// QK^T with .f16 accumulators: S[64 rows x 128 keys] as 32 f16x2 registers per thread
__device__ __forceinline__ void wg_qk_h(uint32_t (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
                                        int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
      : "memory");
}
// AD-109: the PV wgmma with a ones column. N = 72: columns 0..63 of B are the f16 V tile, columns 64..71 (the second 128B-swizzle
// atom, at the descriptor's leading byte offset) are f16 1.0, so d[32..35] accumulate this thread's two row sums of P in FP32
// next to O (d[32], d[33]: its first row; d[34], d[35]: its second)
__device__ __forceinline__ void wg_pv72(float (&d)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
                                        int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35"
      "}, {%36, %37, %38, %39}, %40, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
      : "memory");
}
// per-half unsigned maximum of two f16x2 words (two of these in a row compile to one VIMNMX3.U16x2)
__device__ __forceinline__ uint32_t a109_umax2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.u16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// AD-121 v3: redo only at +inf/NaN, not at the finite half value 2^15.
// Every finite P is safe: |P*V| <= 65504*448 and both PV and its ones-column
// row sums accumulate in FP32. The 128-key tile cannot overflow FP32.
// Adding0x0400 sets bit15 iff that half is >=0x7c00; a cross-half carry
// requires >=0xfc00, whose own sign bit already triggers the guard.
__device__ __forceinline__ bool a109_big(uint32_t w) { return (((w + 0x04000400u) | w) & 0x80008000u) != 0u; }
// the 2 KB ones region: thread i of 128 writes 16 B of f16 1.0 and fences them for the tensor cores (a CTA barrier follows)
__device__ __forceinline__ void a109_ones(uint32_t base, int i) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" ::"r"(base + 16u * (uint32_t)i), "r"(0x3C003C00u) : "memory");
  fence_async_smem();
}
// PV descriptor steps (start address in bits 0..13, LBO in bits 16..29, both in 16 B units; mod 2^32): a k-step moves the start
// +2048 B and the LBO -2048 B, a V buffer +16 KB and -16 KB, so start + LBO stays on the ones region
#define A109_KSTEP 0xFF800080u
#define A109_VSTEP 0xFC000400u
// AD-112: packed-half helpers for the consistent edge-tile softmax
__device__ __forceinline__ uint32_t a112_hmax2(uint32_t a, uint32_t b) {  // per-half maximum (a NaN half yields the other half, as fmaxf)
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ float a112_f16r(float x) {  // x rounded to the nearest f16-representable value, as an FP32
  float r;
  asm("{\n .reg .b16 h;\n cvt.rn.f16.f32 h, %1;\n cvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "f"(x));
  return r;
}
// B = V_h as f16 [tokens][64 dims] (MN-major, transposed)

// Warp-specialized verify kernel: warpgroup 0 = producer (cp.async into a ring of S stages, completion tracked per
// stage by an mbarrier; page-table entries through its own cp.async ring PF = S tiles ahead), warpgroups 1, 2 =
// consumers for the pair's two kv heads (as att_ver), synchronized only through the full/empty mbarriers.
// ATT-014: GC > 0 compiles the prologue for the fixed geometry (tp8, page 1, B <= 32, grid GC; the host checks it), FL picks the flow: 1 = v12's
// skeleton with cheaper arithmetic, 2 = one barrier + shuffle scan. The producer and consumer code is the same text in every instance and
// receives the same run-time values (nps, span, it0, sLen, sQks).
// ATT-018: NP selects the producer: false = ATT-001's, true = a producer warp that owns a contiguous block of 32 rows and loads its block's
// page-table entries as one contiguous 128 B line (the fixed-geometry instance only: the other geometries keep ATT-001's).
// PADL (ATT-034): a block of Lr = a.Lr in 2..7 tokens in the 8-token layout (q8 rows b * Lr + j, partial rows 16 j + head): the q of a
// token >= Lr is zero, and the causal base of the softmax mask is len - Lr. The PDL wait (dep_ok) and the mask-free run (c_end) keep the
// 8-token bounds: they only ever fire earlier / less often than the real block needs.
// ATT-048: the folded full-layer prologue, bitwise the Triton prologue (_prologue_kernel, Triton 3.8 PTX): fp32 division as div.full.f32,
// rsqrt.approx.ftz.f32, and per head row (Triton lane l: columns 2l, 2l + 1) the sum of squares s = fma(x, x, shfl.bfly(x * x, 16)), then
// s += shfl.bfly(s, 8 / 4 / 2 / 1); __fmul_rn / __fmaf_rn / __fadd_rn keep every rounding (no contraction, no reassociation)
__device__ __forceinline__ float a48_divf(float x, float y) {
  float r;
  asm("div.full.f32 %0, %1, %2;\n" : "=f"(r) : "f"(x), "f"(y));
  return r;
}
__device__ __forceinline__ float a48_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float a48_sumsq(float x) {  // one column parity of a head row, Triton's warp layout (lane l)
  float s = __fmaf_rn(x, x, __shfl_xor_sync(FULLM, __fmul_rn(x, x), 16));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 8));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 4));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 2));
  s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 1));
  return s;
}
__device__ __forceinline__ float a48_rms(float e, float o) {  // the RMSNorm factor of this lane's columns (Triton lane = lane)
  return a48_rsqrt(__fadd_rn(a48_divf(__fadd_rn(a48_sumsq(e), a48_sumsq(o)), 64.f), 1e-5f));
}
__device__ __forceinline__ float a48_bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float a48_bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint16_t a48_e4m3x2(float lo, float hi) {  // lo -> byte 0, hi -> byte 1
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// a coherent load of the call's inputs (never .nc: plain loads stay below any barrier or wait they follow)
__device__ __forceinline__ uint32_t a48_ld32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint2 a48_ld64(const void* p) {
  uint2 v;
  asm volatile("ld.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ long long a48_ld64s(const void* p) {
  long long v;
  asm volatile("ld.global.b64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void a48_cpa8(uint32_t d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(s) : "memory");
}

template <int S, bool P1, int GC = 0, int FL = 0, bool NP = false, bool PADL = false>
__global__ void __launch_bounds__(384, 1) att_verws(const AttArgs a) {
  constexpr int L_ = 8, PF = S;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  uint8_t* sKV = smem;                                     // S x [K 16 KB | V 16 KB]
  uint8_t* sVh = smem + S * 32768;                         // [2 heads][2 buffers][128 tokens][128 B] f16
  uint8_t* sOnes = sVh + 65536;                            // AD-109: 2 KB of f16 1.0, columns 64..71 of the PV B operand
  int* sIdx = reinterpret_cast<int*>(sOnes + 2048);        // PF x [16 row groups][8]
  const uint32_t barF = su32(sIdx + PF * ATT_TN), barE = barF + 8 * S;
  int* sLen = sIdx + PF * ATT_TN + 4 * S;
  int* sPre = sLen + a.B;
  float* sQks = reinterpret_cast<float*>(sPre + a.B + 1);  // the score scale, re-read inside each exp turn
  // ATT-025: the fixed-geometry instance (B <= 32) keeps redo scratch per consumer warp behind the last word (AD-111: 3.5 KB of f16
  // x words per warp, groups 0 .. 6; host: +28688 B)
  const uint32_t redo_base = GC > 0 ? ((su32(sQks + 1) + 15u) & ~15u) : 0u;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  gdc_launch();
  const int nps = a.nps, npm = (1 << nps) - 1;
  const int c = blockIdx.x;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  if constexpr (FL == 1) {
    const long long c64 = (long long)c;
    asm volatile("" ::"l"(c64));  // one sign extension of c in the dominating block, as v12's prologue computes it before the consumer
  }
  if constexpr (FL == 2) {
    // Lane i of EVERY warp loads request i's length: the scan, the total, this CTA's share [lo, hi) of the concatenated ranges and its first
    // (request, offset) come from shuffles and one ballot (fx_range, as att_kern) -- no sPre round trip, no second barrier and, when the
    // batch is long enough for the whole grid (the common case), no run-time division. The score scale and the mbarrier inits run in the
    // shadow of the length load.
    const int v = (lane < a.B) ? a.seq[lane] : 0;
    if (tid == 0) *sQks = a.qk_scale * a.ks[0];
    if (tid == 0) {
      for (int s = 0; s < S; ++s) {
        mbar_init(barF + 8 * s, 128);
        mbar_init(barE + 8 * s, 8);
      }
    }
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp >= 4 && warp < 8) a109_ones(su32(sOnes), tid - 128);  // AD-109: before the barrier that precedes every wgmma
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();  // sLen and the mbarrier inits
  } else {
    for (int i = tid; i < a.B; i += 384) sLen[i] = a.seq[i];
    if (tid == 0) *sQks = a.qk_scale * a.ks[0];
    if (tid == 0) {
      for (int s = 0; s < S; ++s) {
        mbar_init(barF + 8 * s, 128);
        mbar_init(barE + 8 * s, 8);
      }
    }
    if (warp >= 4 && warp < 8) a109_ones(su32(sOnes), tid - 128);  // AD-109: before the barrier that precedes every wgmma
    __syncthreads();
    if (warp == 0) {
      if constexpr (FL == 1) {
        // inclusive prefix of the (<= 32) lengths by broadcast loads: no shuffles, so no out-of-line collective stubs
        uint32_t acc = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) acc += (j <= lane && j < a.B) ? (uint32_t)sLen[j] : 0u;
        if (lane < a.B) sPre[lane + 1] = (int)acc;
        if (lane == 0) sPre[0] = 0;
      } else {
        int carry = 0;
        for (int base = 0; base < a.B; base += 32) {
          int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(FULLM, v, o);
            if (lane >= o) v += n;
          }
          if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
          carry += __shfl_sync(FULLM, v, 31);
        }
        if (lane == 0) sPre[0] = 0;
      }
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    if constexpr (FL == 1) {
      // constant-divisor shares when the batch fills the grid (T >= GC * min_tok, the common case), run-time divisors otherwise; one
      // request per unit (Hkv 2), so the request holding lo is the number of lanes whose exclusive prefix is <= lo, and its offset needs
      // no division
      long long lo, hi;
      if (__builtin_expect(T >= (long long)GC * a.min_tok, 1)) {
        lo = (long long)c * T / GC;
        hi = (long long)(c + 1) * T / GC;
      } else {
        const long long G = max(1ll, T / a.min_tok);
        if ((long long)c >= G) return;
        lo = (long long)c * T / G;
        hi = (long long)(c + 1) * T / G;
      }
      const bool inrange = lane >= 1 && lane < a.B && (long long)sPre[lane] <= lo;
      const int bl = __popc(ballot_imm(inrange));
      span_v = (int)(hi - lo);
      it0_v.u = bl;
      it0_v.t = (int)(lo - (long long)sPre[bl]);
      asm volatile("" : "+r"(span_v), "+r"(it0_v.u), "+r"(it0_v.t));  // no value-range facts about the interface values
      span_v = opaque_trunc((long long)span_v);
    } else {
      const long long gl = T / a.min_tok;
      const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
      if (c >= G) return;
      const long long lo = (long long)c * T / G;
      span_v = (int)((long long)(c + 1) * T / G - lo);
      int bl = 0, bh = a.B;
      while (bh - bl > 1) {
        const int md = (bl + bh) >> 1;
        if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
      }
      const long long off = lo - ((long long)sPre[bl] << nps);
      const int len0 = sLen[bl];
      const int p0 = (int)(off / len0);
      it0_v.u = (bl << nps) + p0;
      it0_v.t = (int)(off - (long long)p0 * len0);
      it0_v.x = 0;
    }
  }
  const int span = span_v;
  const It it0 = it0_v;
  auto cnt_of = [&](const It& it) -> int {
    const int len = sLen[it.u >> nps];
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = sLen[it.u >> nps];
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };

  // griddepcontrol.wait (the prologue's q rows and new cache rows complete and visible) is deferred: the producer
  // streams older rows while the prologue still runs and waits only before the first tile holding new rows; the
  // consumers wait before their first q load
  if (warp < 4) {
    // ------------------------------------------------------------------------------------------------ producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if constexpr (!NP) {
      bool dep_ok = false;
      const int ch = tid & 7, r0 = tid >> 3;  // rows r0 + 16 j of every tile, 16 B chunk ch
      const uint32_t dst0 = su32(sKV) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      auto issue_idx = [&](const It& it, int slot) {  // this thread loads row r0 + 16 ch's entry for its row group
        if (it.x < span) {
          const int n = cnt_of(it), row = r0 + 16 * ch;
          if (row < n) {
            const int tt = it.t + row;
            cpa4(su32(sIdx + slot * ATT_TN + r0 * 8 + ch),
                 a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page));
          }
        }
      };
      It iI = it0, iD = it0;
#pragma unroll 1
      for (int p = 0; p < PF; ++p) {
        issue_idx(iI, p);
        adv(iI);
        cpa_commit();
      }
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; iD.x < span; ++g) {
        cpa_wait<PF - 1>();  // the entries of tile g (group g) have landed
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        {
          const int n = cnt_of(iD);
          if (!dep_ok && iD.t + n > sLen[iD.u >> nps] - L_) {  // this tile holds the block's new rows
            gdc_wait();
            dep_ok = true;
          }
          const int pr = iD.u & npm;
          const uint8_t* kb = a.kc + pr * 128 + ch * 16;
          const uint8_t* vb = a.vc + pr * 128 + ch * 16;
          const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + r0 * 8);
          const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + r0 * 8 + 4);
          const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
          const uint32_t d0 = dst0 + stg * 32768;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int i = r0 + 16 * j;
            const bool ok = i < n;
            const int e = ok ? ea[j] : 0;
            const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((iD.t + i) % a.page)) * (uint32_t)a.rowstride;
            cpa16s(d0 + j * 2048, kb + off, ok ? 16 : 0);
            cpa16s(d0 + j * 2048 + 16384, vb + off, ok ? 16 : 0);
          }
        }
        cpa_arrive(barF + 8 * stg);
        adv(iD);
        __syncwarp();  // every lane of the row group read this slot before it is refilled
        issue_idx(iI, slot);
        adv(iI);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
    } else {
      bool dep_ok = false;
      // ATT-018: producer warp w owns the rows 32 w + rr + 4 j of every tile (rr = lane / 8 the row group, j = 0 .. 7; 16 B chunk ch = lane % 8
      // of each row). Its 32 lanes load the warp's 32 page-table entries as ONE contiguous 128 B line (lane l: entry 32 w + l, written at word
      // 8 (l & 3) + l / 4 of the warp's 32-word block, which makes the 8 entries of each row group consecutive: two LDS.128, the 4 B writes
      // are bank-conflict free) -- 4 line requests per tile instead of 16, and no thread reads an entry another warp loaded. A full tile
      // (the common case) takes a copy path without predicates and zero fill.
      const int ch = tid & 7, rr = (tid >> 3) & 3;
      const int rb = 32 * warp + rr;  // the thread's row j = 0; row j is rb + 4 j, whose smem swizzle key (row & 7) is rr for even j, rr ^ 4 for odd j
      const uint32_t dE = su32(sKV) + rb * 128 + ((ch ^ rr) << 4);
      const uint32_t dO = su32(sKV) + rb * 128 + ((ch ^ rr ^ 4) << 4);
      const int ewb = (4 * warp + rr) * 8;                                  // the thread's 8 entries in a ring slot
      const int pdst = (4 * warp + (lane & 3)) * 8 + (lane >> 2);          // where this lane's entry goes
      auto issue_idx = [&](const It& it, int slot) {  // this lane loads entry 32 w + lane of the tile
        if (it.x < span) {
          const int n = cnt_of(it), row = 32 * warp + lane;
          if (row < n) {
            const int tt = it.t + row;
            cpa4(su32(sIdx + slot * ATT_TN + pdst),
                 a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page));
          }
        }
      };
      It iI = it0, iD = it0;
#pragma unroll 1
      for (int p = 0; p < PF; ++p) {
        issue_idx(iI, p);
        adv(iI);
        cpa_commit();
      }
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; iD.x < span; ++g) {
        cpa_wait<PF - 1>();  // the entries of tile g (group g) have landed
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        {
          const int n = cnt_of(iD);
          if (!dep_ok && iD.t + n > sLen[iD.u >> nps] - L_) {  // this tile holds the block's new rows
            gdc_wait();
            dep_ok = true;
          }
          const int pr = iD.u & npm;
          const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + ewb);
          const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + ewb + 4);
          const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
          const uint32_t dEc = dE + stg * 32768, dOc = dO + stg * 32768;
          auto copy_checked = [&]() {  // any tile: rows >= n are zero-filled, page sizes above 1 index inside the page
            const uint8_t* kb = a.kc + pr * 128 + ch * 16;
            const uint8_t* vb = a.vc + pr * 128 + ch * 16;
            const int nrel = n - rb;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const bool ok = 4 * j < nrel;
              const int e = ok ? ea[j] : 0;
              const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((iD.t + rb + 4 * j) % a.page)) * (uint32_t)a.rowstride;
              const uint32_t d = ((j & 1) ? dOc : dEc) + j * 512;
              cpa16s(d, kb + off, ok ? 16 : 0);
              cpa16s(d + 16384, vb + off, ok ? 16 : 0);
            }
          };
          if constexpr (P1) {
            if (n == ATT_TN) {  // a full tile: every row valid, 32-bit offsets
              const uint32_t cofs = (uint32_t)(pr * 128 + ch * 16);
              const uint64_t kb64 = (uint64_t)a.kc + cofs, vb64 = (uint64_t)a.vc + cofs;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const uint32_t off = (uint32_t)ea[j] * (uint32_t)a.rowstride;
                const uint32_t d = ((j & 1) ? dOc : dEc) + j * 512;
                cpa16(d, reinterpret_cast<const void*>(kb64 + off));
                cpa16(d + 16384, reinterpret_cast<const void*>(vb64 + off));
              }
            } else {
              copy_checked();
            }
          } else {
            copy_checked();
          }
        }
        cpa_arrive(barF + 8 * stg);
        adv(iD);
        __syncwarp();  // every lane that reads this slot's entries has read them before it is refilled
        issue_idx(iI, slot);
        adv(iI);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
    }
    cpa_wait<0>();

    // AD-011: re-touch completed segment slabs after this CTA's stream.
    if constexpr (GC > 0) {
      int uu = it0.u, rem = span, off = it0.t;
      while (rem > sLen[uu >> nps] - off) {
        rem -= sLen[uu >> nps] - off;
        ++uu; off = 0;
      }
      for (int u = it0.u; u < uu; ++u) {
        const long long sl = (long long)c + u;
        for (int line = tid; line < 256; line += 128) {
          const void* p = a.part_o + sl * 8192 + line * 32;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
        }
        if (tid < 8) {
          const void* p = a.part_ml + sl * 128 + tid * 16;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
        }
      }
    }
    return;
  }

  // -------------------------------------------------------------------------------------------------- consumers
  // Steady steps (counted down from each prepare): QK(i+1) and the first chunk of PV(i) are issued back to back, then
  // softmax(i+1) runs on the MUFU/FMA pipes while the rest of PV(i) runs on the tensor cores (P alternates between two
  // register sets and the f16 V tile between two buffers, both fixed by the step's parity). The two warpgroups take
  // turns through named barriers 3/4: on odd steps each one's exps run alone inside its turn (the PV chunks issued
  // just before it), on even steps the exps and PV chunks run outside an empty turn that keeps the warpgroups in order. Boundary steps (a partial or masked tile,
  // a segment's last tile) drain PV, flush at a segment end and prepare the next tile from scratch.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const float qks = a.qk_scale * a.ks[0];
  const float sch = a112_f16r(qks);  // AD-112: the f16 score scale every tile applies (pre_x's h2(sc, sc)), as an FP32
  gdc_wait();  // before the first q load
  const int h = __shfl_sync(FULLM, (warp >> 2) - 1, 0);  // warp-uniform to the compiler (descriptors in uniform regs)
  const int wq = warp & 3, g4 = lane >> 2, a4 = lane & 3;
  uint32_t qa[8];
  float s[64], o[36];  // AD-109: o[32 .. 35] = the PV's ones column: this thread's two row sums (the running l)
  uint32_t sh[32];  // AD-107: f16x2 QK^T accumulators (two adjacent keys of one row per register)
  uint32_t pa[32], pb[32];
#pragma unroll
  for (int k = 0; k < 8; ++k) qa[k] = 0u;
#pragma unroll
  for (int k = 0; k < 64; ++k) s[k] = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) { o[k] = 0.f; pa[k] = 0u; pb[k] = 0u; }
  o[32] = o[33] = o[34] = o[35] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, al0 = 1.f, al1 = 1.f;
  const int vt = wq * 32 + lane, vsw = vt & 7;
  uint32_t lofs[4], sofs[8];
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) lofs[cc] = 16384 + vt * 128 + (((4 * h + cc) ^ vsw) << 4);
#pragma unroll
  for (int cc = 0; cc < 8; ++cc) sofs[cc] = vt * 128 + ((cc ^ vsw) << 4);
  const uint32_t sVh0 = su32(sVh + h * 32768);
  // descriptor low words (start address >> 4 | LBO << 16, 16 B units): QK + stage * 2048 (LBO field 1); AD-109: PV + V buffer *
  // A109_VSTEP + k-step * A109_KSTEP with LBO = the ones region - start (the N = 72 operand's second atom)
  const uint32_t qd_lo = ((su32(sKV) + 64 * h) >> 4) | 0x10000u,
                 pd_lo = (sVh0 >> 4) | (((su32(sOnes) - sVh0) >> 4) << 16);

  // tile state: the consumer's position, its stage and the mbarrier parity
  It iC = it0;
  int stg = 0, ph = 0;
  auto stage_next = [&]() { if (++stg == S) { stg = 0; ph ^= 1; } };
  // QK of the tile at iC (stage stg): optional q reload, then issue
  auto load_q = [&]() {
    const int b = iC.u >> nps, pr = iC.u & npm;
    if constexpr (PADL) {  // tokens 2 wq, 2 wq + 1 of the block; a token >= Lr has no q row: zero (the address is clamped, the load kept legal)
      const bool v0 = 2 * wq < a.Lr, v1 = 2 * wq + 1 < a.Lr;
      const uint8_t* q0 = a.q8 + (((long long)b * a.Lr + min(2 * wq, a.Lr - 1)) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint8_t* q1 = a.q8 + (((long long)b * a.Lr + min(2 * wq + 1, a.Lr - 1)) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint32_t x0 = ldg32(q0), x1 = ldg32(q1), x2 = ldg32(q0 + 16), x3 = ldg32(q1 + 16);
      const uint32_t x4 = ldg32(q0 + 32), x5 = ldg32(q1 + 32), x6 = ldg32(q0 + 48), x7 = ldg32(q1 + 48);
      qa[0] = v0 ? x0 : 0u;
      qa[1] = v1 ? x1 : 0u;
      qa[2] = v0 ? x2 : 0u;
      qa[3] = v1 ? x3 : 0u;
      qa[4] = v0 ? x4 : 0u;
      qa[5] = v1 ? x5 : 0u;
      qa[6] = v0 ? x6 : 0u;
      qa[7] = v1 ? x7 : 0u;
    } else {
      const uint8_t* q0 = a.q8 + (((long long)b * L_ + 2 * wq) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
      const uint8_t* q1 = q0 + (long long)a.Hq * 64;
      qa[0] = ldg32(q0);
      qa[1] = ldg32(q1);
      qa[2] = ldg32(q0 + 16);
      qa[3] = ldg32(q1 + 16);
      qa[4] = ldg32(q0 + 32);
      qa[5] = ldg32(q1 + 32);
      qa[6] = ldg32(q0 + 48);
      qa[7] = ldg32(q1 + 48);
    }
  };
  bool q_pre = false;  // the first tile's q rows were loaded right after griddepcontrol.wait
  // V bytes of the next step's tile, loaded at the end of the previous overlapped step so the LDS latency hides under
  // its wgmma wait and the bookkeeping (a wgmma.fence waits for every outstanding load of the warp)
  uint32_t wv[16];
  auto qk_issue = [&](bool first) {
    if (first && !q_pre) load_q();
    q_pre = false;
    const uint32_t dlo = qd_lo + stg * 2048;
    wgmma_fence();
    wg_qk_h(sh, qa[0], qa[1], qa[2], qa[3], ((uint64_t)VDHI << 32) | dlo, 0);
    wg_qk_h(sh, qa[4], qa[5], qa[6], qa[7], ((uint64_t)VDHI << 32) | (dlo + 2), 1);
    wgmma_commit();
  };
  // this thread's token of the stage's V half -> f16 buffer vb
  auto vload = [&](uint32_t (&w)[16], int sg) {
    const uint32_t sK = su32(sKV + sg * 32768);
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3]) : "r"(sK + lofs[cc])
                   : "memory");
  };
  auto vstore = [&](const uint32_t (&w)[16], int vb) {
    const uint32_t hb = sVh0 + vb * 16384;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      uint32_t f0, f1, f2, f3, f4, f5, f6, f7;
      cvt4(w[4 * cc], f0, f1);
      cvt4(w[4 * cc + 1], f2, f3);
      cvt4(w[4 * cc + 2], f4, f5);
      cvt4(w[4 * cc + 3], f6, f7);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(hb + sofs[2 * cc]), "r"(f0), "r"(f1), "r"(f2),
                   "r"(f3) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(hb + sofs[2 * cc + 1]), "r"(f4), "r"(f5),
                   "r"(f6), "r"(f7) : "memory");
    }
    // (made visible to the tensor cores by the fence before the PV barrier)
  };
  auto vconvert = [&](int vb) {
    uint32_t w[16];
    vload(w, stg);
    vstore(w, vb);
  };
  auto release = [&]() {
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * stg);
  };
  // mask + online softmax of S (tile at iC) into the P registers P; sets al0/al1 and updates m.
  // AD-112: this edge-tile path runs the SAME packed-half formula as the steady path (pre_x / sexp_x): x = fma.rn.f16x2(s_h, sc_h, -m),
  // P = ex2.approx.f16x2(x), with the running max kept f16-representable wherever it is set (here and in the guard), so every tile of a
  // segment subtracts exactly the m the bookkeeping (al, l, the split-KV partials) accounts for. AD-107 v1 ran the edge tiles in FP32 on
  // a widened copy of the f16 scores (exact scale and max) and the steady tiles in f16 (f16 scale and max): keys in the two tile classes
  // then carried weights differing by a constant factor (up to 2^0.06 at logits near 2^6), which exact cancellation exposed.
  auto softmax = [&](uint32_t (&P)[32], auto masked) {
    const int n = cnt_of(iC);
    const int lenC = sLen[iC.u >> nps];
    const int pnew = lenC - (PADL ? a.Lr : L_) - iC.t;
    if (decltype(masked)::value && (n < ATT_TN || pnew + 1 < ATT_TN)) {
      const int lim0 = min(n, pnew + 2 * wq + 1), lim1 = min(n, pnew + 2 * wq + 2);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        // sh[2 j] holds keys 8 j + 2 a4 (low half) and 8 j + 2 a4 + 1 (high half) of this thread's first row, sh[2 j + 1] the same keys
        // of its second row; a masked key's score becomes -inf (f16 0xFC00), so its x is -inf and its P exactly +0
        const int tok = 8 * j + 2 * a4;
        if (tok + 1 >= lim0) sh[2 * j] = (tok >= lim0) ? 0xFC00FC00u : ((sh[2 * j] & 0x0000FFFFu) | 0xFC000000u);
        if (tok + 1 >= lim1) sh[2 * j + 1] = (tok >= lim1) ? 0xFC00FC00u : ((sh[2 * j + 1] & 0x0000FFFFu) | 0xFC000000u);
      }
    }
    // the exact row max of the f16 scores: packed max trees (depth 4) over this thread's 16 registers of each row, then the two
    // halves and the quad
    uint32_t t0[8], t1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      t0[j] = a112_hmax2(sh[2 * j], sh[2 * j + 16]);
      t1[j] = a112_hmax2(sh[2 * j + 1], sh[2 * j + 17]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) { t0[j] = a112_hmax2(t0[j], t0[j + 4]); t1[j] = a112_hmax2(t1[j], t1[j + 4]); }
#pragma unroll
    for (int j = 0; j < 2; ++j) { t0[j] = a112_hmax2(t0[j], t0[j + 2]); t1[j] = a112_hmax2(t1[j], t1[j + 2]); }
    t0[0] = a112_hmax2(t0[0], t0[1]);
    t1[0] = a112_hmax2(t1[0], t1[1]);
    float mx0 = fmaxf(a107_lo(t0[0]), a107_hi(t0[0])), mx1 = fmaxf(a107_lo(t1[0]), a107_hi(t1[0]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
    // the new running max: the f16-scaled row max plus the margin, rounded to an f16-representable value, or the old max (already
    // one). A row whose keys are all masked (mx = -inf) keeps its old max; in the f16 shift below, -65504 stands in for the initial
    // -1e30 sentinel (x = -inf * sc + 65504 = -inf, P = +0, instead of NaN from -inf + inf).
    const float mn0 = fmaxf(m0, a112_f16r(fmaf(mx0, sch, ATT017_V_MARGP))), mn1 = fmaxf(m1, a112_f16r(fmaf(mx1, sch, ATT017_V_MARGP)));
    al0 = ex2(m0 - mn0);
    al1 = ex2(m1 - mn1);
    m0 = mn0;
    m1 = mn1;
    const float mb0 = fmaxf(mn0, -65504.f), mb1 = fmaxf(mn1, -65504.f);
    const uint32_t sc2e = h2(qks, qks), nb0 = h2(-mb0, -mb0), nb1 = h2(-mb1, -mb1);
    // AD-109: no row sums: the PV's ones column adds this tile's P to o[32 .. 35]
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      P[4 * kk + 0] = a107_ex2h2(a107_hfma2(sh[4 * kk + 0], sc2e, nb0));
      P[4 * kk + 1] = a107_ex2h2(a107_hfma2(sh[4 * kk + 1], sc2e, nb1));
      P[4 * kk + 2] = a107_ex2h2(a107_hfma2(sh[4 * kk + 2], sc2e, nb0));
      P[4 * kk + 3] = a107_ex2h2(a107_hfma2(sh[4 * kk + 3], sc2e, nb1));
    }
  };
  // the mask-free softmax in pieces, so the overlapped path can issue its PV MMAs in small chunks between them
  // (a back-to-back burst of 8 wgmmas blocks the issuing warp until the tensor cores have drained most of it)
  uint32_t pm0 = 0u, pm1 = 0u, pmx = 0u;  // AD-109: running u16x2 maxima of the P words (two chains) and their maximum
  float omn0 = 0.f, omn1 = 0.f;
  // speculative exps against the lagged running max (r19-fable-verify): no max tree ahead of the MUFU work; a guard on
  // the FP32 row sums afterwards (a thread's partial sum above 60000: some P could leave f16's range) falls back to the
  // exact (lazy-threshold) max and redoes the exps. ATT-017: wherever an exact path sets the reference it adds a margin of
  // 6 (log2) -- a power-of-two scale -- so the fall-backs stay rare for peaky (N(0,1)) keys too
  auto spec_begin = [&]() {
    omn0 = m0;
    omn1 = m1;
    al0 = 1.f;
    al1 = 1.f;
  };
  // the overlapped path's exps with the FFMAs hoisted out of the exp turn: s <- x = s qks - m (lagged max) in place
  // before the turn; inside it only ex2, the f16 packs and the FP32 row sums
  auto pre_x = [&](float sc) {
    // AD-107: x = s * sc - m in one f16x2 fma per register pair (even registers: this thread's first row)
    const uint32_t sc2 = h2(sc, sc), nb0 = h2(-omn0, -omn0), nb1 = h2(-omn1, -omn1);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      sh[2 * j] = a107_hfma2(sh[2 * j], sc2, nb0);
      sh[2 * j + 1] = a107_hfma2(sh[2 * j + 1], sc2, nb1);
    }
  };
  // the score scale read from shared memory after the turn barrier: every FFMA and exp of the turn depends on this
  // load, which cannot move above the barrier (the same value as qks, so the numerics are unchanged)
  auto turn_scale = [&]() -> float {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(su32(sQks)) : "memory");
    return v;
  };
  auto sexp_x = [&](uint32_t (&P)[32], auto kc) {
    constexpr int kk = decltype(kc)::value;
    // AD-107: the exps of the f16x2 scores are the f16 P operands themselves. AD-109: no row sums here (the PV wgmma's ones
    // column accumulates them); the guard and the turn id read the per-half unsigned maximum of the P words
    P[4 * kk + 0] = a107_ex2h2(sh[4 * kk + 0]);
    P[4 * kk + 1] = a107_ex2h2(sh[4 * kk + 1]);
    P[4 * kk + 2] = a107_ex2h2(sh[4 * kk + 2]);
    P[4 * kk + 3] = a107_ex2h2(sh[4 * kk + 3]);
    if (kk == 0) {
      pm0 = a109_umax2(P[0], P[2]);
      pm1 = a109_umax2(P[1], P[3]);
    } else {
      pm0 = a109_umax2(pm0, a109_umax2(P[4 * kk + 0], P[4 * kk + 2]));
      pm1 = a109_umax2(pm1, a109_umax2(P[4 * kk + 1], P[4 * kk + 3]));
    }
    if (kk == 7) pmx = a109_umax2(pm0, pm1);
  };
  // guard (AD-121: some P of the warp is inf or NaN; finite half P is safe in the FP32 PV and row sums):
  // the exact row max of x, lazy threshold 10, shift x (and the margin), redo
  auto guard_x = [&](uint32_t (&P)[32]) {
    if (__any_sync(FULLM, a109_big(pmx))) {
      if constexpr (GC > 0) {
        // ATT-025: the rare redo on a shared-memory copy of the scores, as ROLLED loops: no local memory and no unrolled copy in either
        // steady step. AD-109: the copy is the f16 x words themselves ([kk][lane] uint4 = sh[4 kk .. 4 kk + 3]), each half widened to
        // FP32 exactly where it is read: the same values and operations as AD-107's FP32 copy, so the max, the exps and P are bitwise
        // its redo. AD-111: groups kk = 0 .. 6 go to shared memory (3.5 KB per consumer warp) and group 7 stays in its four registers
        // (handled once, outside the rolled loops), which leaves room for a 4th ring stage. A maximum does not depend on the order of
        // its operands and every exp is computed alone, so the result is bitwise the 8-slot redo's. The K tile is already released
        // at this point, so the staged copy is the only source.
        const uint32_t rb = redo_base + (uint32_t)(warp - 4) * 3584u + (uint32_t)lane * 16u;
#pragma unroll
        for (int kk = 0; kk < 7; ++kk)
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + kk * 512), "r"(sh[4 * kk]), "r"(sh[4 * kk + 1]),
                       "r"(sh[4 * kk + 2]), "r"(sh[4 * kk + 3]) : "memory");
        const uint32_t g0 = sh[28], g1 = sh[29], g2 = sh[30], g3 = sh[31];  // group 7: words 0, 2 this thread's first row, 1, 3 its second
        float mx0 = fmaxf(fmaxf(a107_lo(g0), a107_hi(g0)), fmaxf(a107_lo(g2), a107_hi(g2)));
        float mx1 = fmaxf(fmaxf(a107_lo(g1), a107_hi(g1)), fmaxf(a107_lo(g3), a107_hi(g3)));
#pragma unroll 1
        for (int kk = 0; kk < 7; ++kk) {
          uint32_t v0, v1, v2, v3;
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(rb + kk * 512) : "memory");
          mx0 = fmaxf(mx0, fmaxf(fmaxf(a107_lo(v0), a107_hi(v0)), fmaxf(a107_lo(v2), a107_hi(v2))));
          mx1 = fmaxf(mx1, fmaxf(fmaxf(a107_lo(v1), a107_hi(v1)), fmaxf(a107_lo(v3), a107_hi(v3))));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
        // AD-112: the running max moves to an f16-representable value r (d = r - m, exact in FP32), or stays (d = 0)
        const float r0 = (mx0 > ATT017_V_LAZY) ? a112_f16r(m0 + (mx0 + ATT017_V_MARGR)) : m0;
        const float r1 = (mx1 > ATT017_V_LAZY) ? a112_f16r(m1 + (mx1 + ATT017_V_MARGR)) : m1;
        const float d0 = r0 - m0, d1 = r1 - m1;
        al0 = ex2(-d0);
        al1 = ex2(-d1);
        m0 = r0;
        m1 = r1;
        omn0 = m0;
        omn1 = m1;
#pragma unroll 1
        for (int kk = 0; kk < 7; ++kk) {
          uint32_t v0, v1, v2, v3;
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(rb + kk * 512) : "memory");
          const float e0 = a121_code(a107_lo(v0) - d0), e1 = a121_code(a107_hi(v0) - d0), e2 = a121_code(a107_lo(v1) - d1), e3 = a121_code(a107_hi(v1) - d1);
          const float e4 = a121_code(a107_lo(v2) - d0), e5 = a121_code(a107_hi(v2) - d0), e6 = a121_code(a107_lo(v3) - d1), e7 = a121_code(a107_hi(v3) - d1);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + kk * 512), "r"(a121_pack(e0, e1)), "r"(a121_pack(e2, e3)),
                       "r"(a121_pack(e4, e5)), "r"(a121_pack(e6, e7)) : "memory");
        }
        {
          const float e0 = a121_code(a107_lo(g0) - d0), e1 = a121_code(a107_hi(g0) - d0), e2 = a121_code(a107_lo(g1) - d1), e3 = a121_code(a107_hi(g1) - d1);
          const float e4 = a121_code(a107_lo(g2) - d0), e5 = a121_code(a107_hi(g2) - d0), e6 = a121_code(a107_lo(g3) - d1), e7 = a121_code(a107_hi(g3) - d1);
          P[28] = a121_pack(e0, e1);
          P[29] = a121_pack(e2, e3);
          P[30] = a121_pack(e4, e5);
          P[31] = a121_pack(e6, e7);
        }
#pragma unroll
        for (int kk = 0; kk < 7; ++kk)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(P[4 * kk]), "=r"(P[4 * kk + 1]), "=r"(P[4 * kk + 2]), "=r"(P[4 * kk + 3])
                       : "r"(rb + kk * 512) : "memory");
        // the running max moved: wait for this tile's PV (O then holds every earlier tile), rescale O and its row sums now
        wgmma_wait0();
#pragma unroll
        for (int j = 0; j < 9; ++j) {
          o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
        }
      } else {
      using std::integral_constant;
      a107_unpack(sh, s);  // AD-107: the exact redo runs on the FP32 copy of the f16 x values
      float t0[16], t1[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        t0[j] = fmaxf(s[4 * j], s[4 * j + 1]);
        t1[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) { t0[j] = fmaxf(t0[j], t0[j + 8]); t1[j] = fmaxf(t1[j], t1[j + 8]); }
#pragma unroll
      for (int j = 0; j < 4; ++j) { t0[j] = fmaxf(t0[j], t0[j + 4]); t1[j] = fmaxf(t1[j], t1[j + 4]); }
#pragma unroll
      for (int j = 0; j < 2; ++j) { t0[j] = fmaxf(t0[j], t0[j + 2]); t1[j] = fmaxf(t1[j], t1[j + 2]); }
      float mx0 = fmaxf(t0[0], t0[1]), mx1 = fmaxf(t1[0], t1[1]);
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
      // AD-112: the running max moves to an f16-representable value r (d = r - m, exact in FP32), or stays (d = 0)
      const float r0 = (mx0 > ATT017_V_LAZY) ? a112_f16r(m0 + (mx0 + ATT017_V_MARGR)) : m0;
      const float r1 = (mx1 > ATT017_V_LAZY) ? a112_f16r(m1 + (mx1 + ATT017_V_MARGR)) : m1;
      const float d0 = r0 - m0, d1 = r1 - m1;
      al0 = ex2(-d0);
      al1 = ex2(-d1);
      m0 = r0;
      m1 = r1;
      omn0 = m0;
      omn1 = m1;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        s[4 * j] -= d0;
        s[4 * j + 1] -= d0;
        s[4 * j + 2] -= d1;
        s[4 * j + 3] -= d1;
      }
      a107_pack(s, sh);  // AD-107: the shifted x back to the f16x2 registers sexp_x reads
      sexp_x(P, integral_constant<int, 0>{});
      sexp_x(P, integral_constant<int, 1>{});
      sexp_x(P, integral_constant<int, 2>{});
      sexp_x(P, integral_constant<int, 3>{});
      sexp_x(P, integral_constant<int, 4>{});
      sexp_x(P, integral_constant<int, 5>{});
      sexp_x(P, integral_constant<int, 6>{});
      sexp_x(P, integral_constant<int, 7>{});
      // the running max moved: wait for this tile's PV (O then holds every earlier tile), rescale O and its row sums now
      wgmma_wait0();
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
      }
      }
    }
    // AD-109: no l update: the next PV adds this tile's P to o[32 .. 35] (rescaled above when the running max moved)
  };
  // two PV k-steps (tokens 16 k0 .. 16 k0 + 31) of the f16 V tile at plo, committed as one group
  auto pv_chunk = [&](uint32_t (&X)[32], uint32_t plo, auto kc) {
    constexpr int k0 = decltype(kc)::value;
    wgmma_fence();  // explicit (a compiler-inserted one inside the divergent overlap branch serializes the wgmmas)
    wg_pv72(o, X[4 * k0], X[4 * k0 + 1], X[4 * k0 + 2], X[4 * k0 + 3], ((uint64_t)VDHI << 32) | (plo + k0 * A109_KSTEP), 1);
    wg_pv72(o, X[4 * k0 + 4], X[4 * k0 + 5], X[4 * k0 + 6], X[4 * k0 + 7], ((uint64_t)VDHI << 32) | (plo + (k0 + 1) * A109_KSTEP), 1);
    wgmma_commit();
  };
  // prepare the tile at iC from scratch into V buffer VB: wait, QK, V convert, S, release, softmax into P. Then the
  // length of the steady run that follows (nst overlapped steps: their current and next tiles are full, mask-free and
  // in this segment), the run's first V bytes, and iC moved to the run's end (the boundary step's current tile).
  // c_end: tiles starting at t with t + 128 <= c_end are full, mask-free and in the current segment
  int c_end = 0, nst = 0;
  auto prepare = [&](uint32_t (&P)[32], auto vbc) {
    constexpr int VB = decltype(vbc)::value;
    {
      const int len = sLen[iC.u >> nps];
      c_end = min(min(len, iC.t + (span - iC.x)), len - L_ + 1);
    }
    mbar_wait(barF + 8 * stg, ph);
    fence_async_smem();
    qk_issue((iC.x == 0) || (iC.t == 0));
    vconvert(VB);
    wgmma_wait0();
    release();
    softmax(P, std::true_type{});
    // O is complete here (every earlier PV was waited for): apply this tile's al right away (O = 0 on a segment's
    // first tile, where any finite al keeps it 0)
#pragma unroll
    for (int j = 0; j < 9; ++j) {  // AD-109: j = 8 is the row sums
      o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
    }
    nst = max(0, (c_end - iC.t - ATT_TN) >> 7);
    if (nst > 0) {  // the run's first step converts the next tile's V: its bytes now
      int s1 = stg + 1, p1 = ph;
      if (s1 == S) { s1 = 0; p1 ^= 1; }
      mbar_wait(barF + 8 * s1, p1);
      vload(wv, s1);
    }
    iC.t += nst * ATT_TN;
    iC.x += nst * ATT_TN;
  };
  auto flush = [&]() {
    const float lt0 = o[32], lt1 = o[34];  // AD-109: the ones column holds the full-row sums (in every lane of the quad)
    const long long slot = (long long)c + iC.u;
    float* po = a.part_o + slot * (128 * 64);
    const int R0 = 32 * wq + 8 * h + g4, R1 = R0 + 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = 8 * j + 2 * a4;
      *reinterpret_cast<float2*>(po + R0 * 64 + d) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(po + R1 * 64 + d) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    if (a4 == 0) {
      a.part_ml[slot * 128 + R0] = make_float2(m0, lt0);
      a.part_ml[slot * 128 + R1] = make_float2(m1, lt1);
    }
    m0 = m1 = -1e30f;
#pragma unroll
    for (int k = 0; k < 36; ++k) o[k] = 0.f;
  };
  // steady step (nst > 0): PV of the current tile (P in X, f16 V buffer VC) in chunks, overlapped with the next
  // tile's QK and its softmax into Y (V converted into buffer 1 - VC). No tile bookkeeping: the run was counted.
  auto step_s = [&](uint32_t (&X)[32], uint32_t (&Y)[32], auto vcc) {
    using std::integral_constant;
    constexpr int VC = decltype(vcc)::value;
    int stg_n = stg + 1, ph_n = ph;  // the next tile's stage
    if (stg_n == S) { stg_n = 0; ph_n ^= 1; }
    fence_async_smem();     // the next tile's cp.async data and this thread's f16 V rows (a step earlier) -> async proxy
    named_bar(1 + h, 128);  // every thread of the warpgroup has written and fenced its row
    const uint32_t plo = pd_lo + VC * A109_VSTEP;
    {
      const uint32_t dlo = qd_lo + stg_n * 2048;
      wgmma_fence();
      wg_qk_h(sh, qa[0], qa[1], qa[2], qa[3], ((uint64_t)VDHI << 32) | dlo, 0);
      wg_qk_h(sh, qa[4], qa[5], qa[6], qa[7], ((uint64_t)VDHI << 32) | (dlo + 2), 1);
      wgmma_commit();
    }
    pv_chunk(X, plo, integral_constant<int, 0>{});
    stg = stg_n;
    ph = ph_n;
    vstore(wv, 1 - VC);
    if constexpr (VC == 0) {
      // even steps: the exps and this tile's remaining PV chunks interleaved, outside the turn; the turn itself is
      // empty (its barrier id depends on the P maximum, so no exp can sink below it): it keeps the warpgroups in order
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");  // QK of the next tile done
      release();
      spec_begin();
      pre_x(qks);
      pv_chunk(X, plo, integral_constant<int, 2>{});
      sexp_x(Y, integral_constant<int, 0>{});
      sexp_x(Y, integral_constant<int, 1>{});
      sexp_x(Y, integral_constant<int, 2>{});
      pv_chunk(X, plo, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 3>{});
      sexp_x(Y, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 5>{});
      pv_chunk(X, plo, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 7>{});
      {
        const int z = (pmx == 0x80008000u) ? 1 : 0;  // AD-109: always 0: needs two -0.0 maxima, and ex2 never yields -0.0
        named_bar(3 + h + z, 256);
      }
      named_arrive(4 - h, 256);  // the other warpgroup's turn
    } else {
      // odd steps: this tile's remaining PV chunks issued first, then the exps alone inside the turn (the scale is
      // re-read after the barrier, so no exp can move above it; the arrive's id depends on the P maximum)
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      release();
      spec_begin();
      pv_chunk(X, plo, integral_constant<int, 2>{});
      pv_chunk(X, plo, integral_constant<int, 4>{});
      pv_chunk(X, plo, integral_constant<int, 6>{});
      named_bar(3 + h, 256);  // this warpgroup's turn on the MUFU-heavy exps
      pre_x(turn_scale());
      sexp_x(Y, integral_constant<int, 0>{});
      sexp_x(Y, integral_constant<int, 1>{});
      sexp_x(Y, integral_constant<int, 2>{});
      sexp_x(Y, integral_constant<int, 3>{});
      sexp_x(Y, integral_constant<int, 4>{});
      sexp_x(Y, integral_constant<int, 5>{});
      sexp_x(Y, integral_constant<int, 6>{});
      sexp_x(Y, integral_constant<int, 7>{});
      {
        const int z = (pmx == 0x80008000u) ? 1 : 0;  // always 0 (AD-109: the P maximum)
        named_arrive(4 - h + z, 256);  // the other warpgroup's turn
      }
    }
    guard_x(Y);  // includes the l update (and, on its rare slow path, the O rescale)
    if (--nst > 0) {  // the next step is steady too: its next tile's V bytes now
      int s2 = stg + 1, p2 = ph;
      if (s2 == S) { s2 = 0; p2 ^= 1; }
      mbar_wait(barF + 8 * s2, p2);
      vload(wv, s2);
    }
    wgmma_wait0();
  };
  // boundary step (nst == 0): PV of the current tile drained, flush at a segment end, prepare the next tile.
  // Returns false when the CTA's range is done.
  auto step_b = [&](uint32_t (&X)[32], uint32_t (&Y)[32], auto vcc) -> bool {
    constexpr int VC = decltype(vcc)::value;
    const int n = cnt_of(iC);
    const bool last = (iC.t + n == sLen[iC.u >> nps]) || (iC.x + n == span);
    It inx = iC;
    adv(inx);
    const bool has_next = inx.x < span;
    fence_async_smem();
    named_bar(1 + h, 128);
    const uint32_t plo = pd_lo + VC * A109_VSTEP;
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
      wg_pv72(o, X[4 * kk], X[4 * kk + 1], X[4 * kk + 2], X[4 * kk + 3], ((uint64_t)VDHI << 32) | (plo + kk * A109_KSTEP), 1);
    wgmma_commit();
    wgmma_wait0();
    if (last) flush();
    if (!has_next) return false;
    iC = inx;
    stage_next();
    prepare(Y, std::integral_constant<int, 1 - VC>{});
    return true;
  };
  if (h == 1) named_arrive(3, 256);  // warpgroup 1 takes the first turn
  if (iC.x < span) {
    using std::integral_constant;
    load_q();  // overlaps the first stage's flight
    q_pre = true;
    prepare(pa, integral_constant<int, 0>{});
#pragma unroll 1
    while (true) {
      if (__builtin_expect(nst > 0, 1)) step_s(pa, pb, integral_constant<int, 0>{});
      else if (!step_b(pa, pb, integral_constant<int, 0>{})) break;
      if (__builtin_expect(nst > 0, 1)) step_s(pb, pa, integral_constant<int, 1>{});
      else if (!step_b(pb, pa, integral_constant<int, 1>{})) break;
    }
  }
  wgmma_wait0();
  if (h == 0) named_bar(3, 256);  // absorbs the other warpgroup's last arrive
}

template <int S, bool P1, int GC = 0, int FL = 0, bool NP = false, bool PADL = false>
static int launch_verws(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_verws<S, P1, GC, FL, NP, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  // AD-109: + the ones region; AD-111: + 3.5 KB of redo scratch per consumer warp. At B = 32 and S = 4: 230,744 B
  const size_t smem = 1024 + (size_t)S * (32768 + ATT_TN * 4 + 16) + 65536 + 2048 + (size_t)(2 * a.B + 2) * 4 +
                      (GC > 0 ? (size_t)28688 : (size_t)0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, att_verws<S, P1, GC, FL, NP, PADL>, a);
  return (int)cudaGetLastError();
}

// ===== ATT-053 =====
// ATT-053: att_comb<8>'s (RPC = 8: a warp per (token, q head) row) fast paths and tail, from ATT-052's att_comb16 (the arithmetic per row is att_comb's, op for op).
//   * A row with at most 4 * KBF partials has at most KBF real slots per lane group (partials c0 + lg + 4 k), and att_comb's KB = 8 batch is those KBF slots plus
//     masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l and O (weight 0, or 1 when the whole batch is masked): the KBF-slot merge below is
//     bitwise att_comb's first batch. KBF = 3 serves rows with <= 12 partials, KBF = 5 rows with <= 20 (the scored full layers: decode 32 / verify 16 have 8..11
//     partials per row, decode 16 has 16..20); longer rows run att_comb's own batch loop (comb8_generic).
//   * the loads are predicated asm loads (no branch blocks: a masked slot keeps the preset masked values), their addresses, predicates and presets are set up
//     before the wait (the pins), so only the loads themselves follow the griddepcontrol.wait. Every partial load is behind the wait.
//   * the tail: the butterfly over the 4 lane groups is att_comb's; lane group 0's l and O are broadcast and each lane group finishes ONE of the row's four bf16
//     pairs; 1 + exp(-gate) of the lane's pair is computed before the wait (it does not depend on the partials).
#define ATT053_FAST 1  // 0: only the tail (every row runs att_comb's batch loop); 1: the fast paths for every shape; 2: only for verify blocks (a.L > 1)
__device__ __forceinline__ void c8_ld(float2& ml, float4& xa, float4& xb, const float2* pm, const float4* po, int ok) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ge.s32 q, %10, 0;\n"
      " @q ld.global.v2.f32 {%0, %1}, [%11];\n"
      " @q ld.global.v4.f32 {%2, %3, %4, %5}, [%12];\n"
      " @q ld.global.v4.f32 {%6, %7, %8, %9}, [%12+16];\n}\n"
      : "+f"(ml.x), "+f"(ml.y), "+f"(xa.x), "+f"(xa.y), "+f"(xa.z), "+f"(xa.w), "+f"(xb.x), "+f"(xb.y), "+f"(xb.z), "+f"(xb.w)
      : "r"(ok), "l"(pm), "l"(po)
      : "memory");
}

// the KBF-slot merge of one row (the setup before the wait, the wait, the loads, att_comb's first batch with only its real slots)
template <int KBF>
__device__ __forceinline__ void c8_row(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
  const long long base0 = ((long long)(c0 + lg) + u) * a.rows + r;
  const float2* pm0 = a.part_ml + base0;
  const float4* po0 = reinterpret_cast<const float4*>(a.part_o + base0 * 64) + 2 * sub;
  const long long st = 4LL * a.rows;  // two slots of a lane group are 4 partials apart
  float2 ml[KBF];
  float4 xa[KBF], xb[KBF];
  const float2* pm[KBF];
  const float4* po[KBF];
  int ok[KBF];
#pragma unroll
  for (int k = 0; k < KBF; ++k) {
    ml[k] = make_float2(-1e30f, 0.f);
    xa[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    xb[k] = xa[k];
    pm[k] = pm0 + k * st;
    po[k] = po0 + k * st * 16;
    ok[k] = c1 - (c0 + lg + 4 * k);  // >= 0: the slot is a real partial (c <= c1)
    asm volatile("" : "+f"(ml[k].x), "+f"(ml[k].y), "+f"(xa[k].x), "+f"(xa[k].y), "+f"(xa[k].z), "+f"(xa[k].w), "+f"(xb[k].x), "+f"(xb[k].y), "+f"(xb[k].z),
                 "+f"(xb[k].w), "+l"(pm[k]), "+l"(po[k]), "+r"(ok[k]));  // all of this is done before the wait
  }
  gdc_wait();
#pragma unroll
  for (int k = 0; k < KBF; ++k) c8_ld(ml[k], xa[k], xb[k], pm[k], po[k], ok[k]);
  float mb = -1e30f;
#pragma unroll
  for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[k].x);
  float ls = 0.f;
  float os[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
  for (int k = 0; k < KBF; ++k) {
    const float w = ex2(ml[k].x - mb);
    ls += w * ml[k].y;
    os[0] += w * xa[k].x; os[1] += w * xa[k].y; os[2] += w * xa[k].z; os[3] += w * xa[k].w;
    os[4] += w * xb[k].x; os[5] += w * xb[k].y; os[6] += w * xb[k].z; os[7] += w * xb[k].w;
  }
  Mo = mb;
  lo = ls;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = os[k];
}

// att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim: any number of partials
__device__ __forceinline__ void c8_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void c8_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1, __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr / d0, x1 * rr / d1);
}

// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
template <int RPC>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs a) {
  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v;
      if (i < b) pre += v;
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

// ===================================================================================================================
// ATT-026: decode (q_len 1) full-layer attention for B >= 2 (att_kern<1>'s ranges, ring and partials) with b1w_dec's FP8 wgmma
// consumer: S^T = K Q^T (m64n8k32 e4m3 SS, tokens on M, K straight from the swizzled stage, q from a persistent swizzled
// [8][128 B] tile), the exact tile max per q row (shuffles + one 4-warp smem exchange), P = 2^(s - tile max + 8) (FP32 exps, FP32
// row sums), P^T in e4m3 to a swizzled smem tile, O_t^T = V^T P^T (m64n8k32 e4m3 RS: A = V^T from ldmatrix.trans + byte permutes,
// no widening) into the tile's own FP32 accumulator, folded into the FP32 running O once complete. No padded query rows; 16 wgmma per tile instead of 24 emulated mma.sync (48 HMMA + 131 unpacks + 104 FADD).
// One FP32 partial per (CTA, unit) segment in att_kern's format (att_comb unchanged).
__device__ __forceinline__ uint64_t a26desc(uint32_t saddr) {  // K-major operand, 128B swizzle, SBO 1024 B
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void a26_qk(float (&d)[4], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(acc));
}
__device__ __forceinline__ void a26_pv(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(acc));
}
__device__ __forceinline__ void a26_sts16(uint32_t addr, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory");
}
__device__ __forceinline__ void a26_sts64(uint32_t addr, uint32_t x, uint32_t y) {
  asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(addr), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ uint2 a26_lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint16_t a26_e4m3x2(float lo, float hi) {  // lo -> byte 0, hi -> byte 1
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void a26_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

template <int S, bool FP = false> constexpr size_t wsmem_fixed() {  // + (2 B + 1) ints of lengths / prefix sums
  return 1024 + (size_t)S * (32768 + (FP ? 3072 : 1024) + ATT_TN * 4) + 1024 + 2048 + 256;  // ATT-048: FP stages carry 3 KB of inputs
}

template <int S, bool P1, int GC = 0, bool FP = false>
__global__ void __launch_bounds__(128, 1) att_wkern(const AttArgs a) {
  // ATT-048 FP (fixed-geometry instances only): the prologue folded in. Stage = [K 16 KB | V 16 KB | q bf16 2 KB | new k | v bf16 512 B,
  // its cache row 8 B | pad] instead of [.. | q e4m3 1 KB]
  constexpr int NTHR = 128, SST = 32768 + (FP ? 3072 : 1024), D = S - 1;
  constexpr bool FX = GC > 0;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);  // 1 KB aligned swizzle atoms
  uint8_t* sKV = smem;                                                      // S x [K 16 KB | V 16 KB | q 1 KB]
  uint8_t* sQ = sKV + S * SST;                                              // [8][128 B] e4m3 q of the current unit, swizzled
  uint8_t* sP = sQ + 1024;                                                  // [2 kv heads][8][128 B] e4m3 P^T, swizzled
  float4* sRed = reinterpret_cast<float4*>(sP + 2048);                      // [4 warps][4]: row max / row sum exchange
  int* sIdx = reinterpret_cast<int*>(sRed + 16);
  int* sLen = sIdx + S * ATT_TN;
  int* sPre = sLen + a.B;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  gdc_launch();
  const int c = blockIdx.x;
  const int nps = FX ? 0 : a.nps, npm = (1 << nps) - 1;
  const int RS = FX ? 128 : a.rowstride, HQ = FX ? 16 : a.Hq;
  int span_v = 0;
  It it0_v;
  it0_v.u = it0_v.t = it0_v.x = 0;
  if constexpr (FX) {
    const int v = (lane < a.B) ? a.seq[lane] : 0;
    const FxRange r = fx_range<GC>(a, lane, c, v);
    if (!r.ok) return;
    if (warp == 0 && lane < a.B) sLen[lane] = v;
    span_v = r.span;
    it0_v.u = r.bl;
    it0_v.t = r.t;
    __syncthreads();
  } else {
    for (int i = tid; i < a.B; i += NTHR) sLen[i] = a.seq[i];
    __syncthreads();
    if (warp == 0) {
      int carry = 0;
      for (int base = 0; base < a.B; base += 32) {
        int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int n = __shfl_up_sync(FULLM, v, o);
          if (lane >= o) v += n;
        }
        if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
        carry += __shfl_sync(FULLM, v, 31);
      }
      if (lane == 0) sPre[0] = 0;
    }
    __syncthreads();
    const long long T = (long long)sPre[a.B] << nps;
    const long long gl = T / a.min_tok;
    const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
    if (c >= G) return;
    const long long lo = (long long)c * T / G;
    span_v = (int)((long long)(c + 1) * T / G - lo);
    int bl = 0, bh = a.B;
    while (bh - bl > 1) {
      const int md = (bl + bh) >> 1;
      if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
    }
    const long long off = lo - ((long long)sPre[bl] << nps);
    const int len0 = sLen[bl];
    const int p0 = (int)(off / len0);
    it0_v.u = (bl << nps) + p0;
    it0_v.t = (int)(off - (long long)p0 * len0);
    it0_v.x = 0;
  }
  const int span = span_v;
  const It it0 = it0_v;
  const float qks = a.qk_scale * a.ks[0];
  // ATT-048: warps 0, 1 build the new K rows (x 1 / k_scale), warps 2, 3 the V rows (x 1 / v_scale): Triton's div.full reciprocals
  float sinv = 0.f;
  if constexpr (FP) sinv = a48_divf(1.f, warp < 2 ? a.ks[0] : a.vs[0]);

  auto cnt_of = [&](const It& it) -> int {
    const int len = sLen[it.u >> nps];
    return min(min(ATT_TN, len - it.t), span - it.x);
  };
  auto adv = [&](It& it) {
    if (it.x < span) {
      const int len = sLen[it.u >> nps];
      const int n = min(min(ATT_TN, len - it.t), span - it.x);
      it.t += n;
      it.x += n;
      if (it.t == len) { it.u++; it.t = 0; }
    }
  };
  auto issue_idx = [&](const It& it, int slot) {
    if (it.x < span) {
      const int n = cnt_of(it);
      if (tid < n) {
        const int tt = it.t + tid;
        const int* src = a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page);
        cpa4(su32(sIdx + slot * ATT_TN + tid), src);
      }
    }
  };
  auto issue_data = [&](const It& it, int stg) {
    if (it.x < span) {
      constexpr int RP = NTHR / 8;  // token rows per pass
      const int n = cnt_of(it);
      const bool first = (it.x == 0) || (it.t == 0);
      const int b = it.u >> nps, pr = it.u & npm;
      const int ch = tid & 7, r0 = tid >> 3;
      const uint8_t* kb = a.kc + pr * 128 + ch * 16;
      const uint8_t* vb = a.vc + pr * 128 + ch * 16;
      uint8_t* st = sKV + stg * SST;
      const uint32_t dk = su32(st) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
      const int* ix = sIdx + stg * ATT_TN + r0;
#pragma unroll
      for (int j = 0; j < ATT_TN / RP; ++j) {
        const int i = r0 + RP * j;
        const uint32_t d = dk + j * RP * 128;
        const bool ok = i < n;
        const int e = ok ? ix[RP * j] : 0;
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((it.t + i) % a.page)) * (uint32_t)RS;
        cpa16s(d, kb + off, ok ? 16 : 0);
        cpa16s(d + 16384, vb + off, ok ? 16 : 0);
      }
      if constexpr (FP) {
        // ATT-048: the unit's q (16 heads x 64 bf16, 2 KB; one token per request) with a segment's first tile and, with the tile that ends
        // the unit (it holds the new token, position len - 1), that token's k | v (bf16, 512 B) and its cache row index, from the inputs
        const uint8_t* qrow = reinterpret_cast<const uint8_t*>(a.qkv) + (long long)b * a.qkv_stride * 2;
        if (first) cpa16(su32(st + 32768 + tid * 16), qrow + tid * 16);
        if (it.t + n == sLen[b] && tid < 33) {
          if (tid < 32) cpa16(su32(st + 32768 + 2048 + tid * 16), qrow + 2048 + tid * 16);
          else a48_cpa8(su32(st + 32768 + 2560), a.loc + b);
        }
      } else {
        if (first && tid < 64)  // the unit's 16 q heads x 64 e4m3 into the stage's q slot (moved to sQ by its first tile)
          cpa16(su32(st + 32768 + tid * 16), a.q8 + ((long long)b * HQ + 16 * pr) * 64 + tid * 16);
      }
    }
  };

  // Ring schedule (att_kern's): commit group g holds the data of tile g and the page-table entries of tile g + D
  It iI = it0, iD = it0, iC = it0;
  for (int j = 0; j < D; ++j) { issue_idx(iI, j); adv(iI); }
  cpa_commit();
  if constexpr (!FP) gdc_wait();  // the prologue's q rows and new cache rows are complete and visible past this point
  cpa_wait<0>();
  __syncthreads();
  for (int j = 0; j < D; ++j) {
    if (j) __syncthreads();
    issue_data(iD, j);
    adv(iD);
    issue_idx(iI, (j + D) % S);
    adv(iI);
    cpa_commit();
  }

  const int sw = lane & 7, a4 = lane & 3, g4 = lane >> 2;
  const uint32_t sQa = su32(sQ), sPa = su32(sP);
  const uint64_t dq00 = a26desc(sQa), dq01 = a26desc(sQa + 32), dq10 = a26desc(sQa + 64), dq11 = a26desc(sQa + 96);
  const uint64_t dP = a26desc(sPa);  // P^T of kv head h, k-step ks: + (1024 h + 32 ks) / 16
  float mrow[2][2], lrow[2][2];  // [kv head][q head 2 a4 + j]
  float o[2][4];                 // running O^T (FP32): [0] (dim 16w+2g, q 2a), [1] (16w+2g, 2a+1), [2] (16w+2g+1, 2a), [3] (.., 2a+1)
  float ot[2][4];                // the last tile's P V (wgmma accumulator), folded in once complete: O = O pa + pf O_t
  float pa[2][2], pf[2][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    mrow[h][0] = mrow[h][1] = -1e30f;
    lrow[h][0] = lrow[h][1] = 0.f;
    pa[h][0] = pa[h][1] = 1.f;
    pf[h][0] = pf[h][1] = 0.f;
    o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
    ot[h][0] = ot[h][1] = ot[h][2] = ot[h][3] = 0.f;
  }
  auto fold = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[h][e] = fmaf(pf[h][e & 1], ot[h][e], o[h][e] * pa[h][e & 1]);
  };
  int stg = 0;
#pragma unroll 1
  while (iC.x < span) {
    cpa_wait<D - 1>();
    fence_async_smem();  // this thread's landed copies -> the async proxy (wgmma)
    __syncthreads();
    if constexpr (!(FP && GC==264)) {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }
    const int n = cnt_of(iC);
    const int lenC = sLen[iC.u >> nps];
    const bool first = (iC.x == 0) || (iC.t == 0);
    const bool last = (iC.t + n == lenC) || (iC.x + n == span);
    const uint32_t sK = su32(sKV + stg * SST);
    const uint32_t sV = sK + 16384;
    a26_wait0();  // the previous tile's PV (normally complete): O_t, its A registers and sP free
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
    fold();
    if (first) {  // a new unit: its q into the swizzled B tile (row r = q head r | q head 8 + r), a fresh softmax state
      if constexpr (FP) {
        // ATT-048: q = RMSNorm(q) -> e4m3 from the stage's bf16 copy, in the Triton prologue's layout (warp w: heads w + 4 j; lane: columns
        // 2 lane, 2 lane + 1) and arithmetic
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int hq = warp + 4 * j, qrow = hq & 7;
          const uint32_t w2 = lds32(sK + 32768 + hq * 128 + lane * 4);
          const float xe = a48_bf_lo(w2), xo = a48_bf_hi(w2);
          const float r = a48_rms(xe, xo);
          a26_sts16(sQa + qrow * 128 + ((((hq >> 3) * 4 + (lane >> 3)) ^ qrow) << 4) + 2 * (lane & 7),
                    a48_e4m3x2(__fmul_rn(r, xe), __fmul_rn(r, xo)));
        }
      } else {
        const int hq = tid >> 3, c8 = tid & 7, qrow = hq & 7, qch = (hq >> 3) * 4 + (c8 >> 1);
        const uint2 qv = a26_lds64(sK + 32768 + tid * 8);
        a26_sts64(sQa + qrow * 128 + ((qch ^ qrow) << 4) + (c8 & 1) * 8, qv.x, qv.y);
      }
      fence_async_smem();
      named_bar(1, 128);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mrow[h][0] = mrow[h][1] = -1e30f;
        lrow[h][0] = lrow[h][1] = 0.f;
        o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
      }
    }
    if constexpr (FP) {
      if (iC.t + n == lenC) {
        // ATT-048: this tile ends the unit, so its last row (n - 1) is the new token: its K (warps 0, 1) / V (warps 2, 3) head rows as the
        // Triton prologue computes them, stored to the cache (the call's output) and over the stage row (gathered stale) before the QK
        const uint32_t ex = sK + 32768 + 2048;
        const uint32_t w2 = lds32(ex + warp * 128 + lane * 4);
        const float xe = a48_bf_lo(w2), xo = a48_bf_hi(w2);
        uint16_t pk;
        if (warp < 2) {
          const float r = a48_rms(xe, xo);
          pk = a48_e4m3x2(__fmul_rn(__fmul_rn(r, xe), sinv), __fmul_rn(__fmul_rn(r, xo), sinv));
        } else {
          pk = a48_e4m3x2(__fmul_rn(sinv, xe), __fmul_rn(sinv, xo));
        }
        long long loc;
        asm volatile("ld.shared.b64 %0, [%1];\n" : "=l"(loc) : "r"(ex + 512) : "memory");
        const int rr = n - 1, bb = (warp & 1) * 64 + 2 * lane;
        a26_sts16(sK + (warp >> 1) * 16384 + rr * 128 + (((bb >> 4) ^ (rr & 7)) << 4) + (bb & 15), pk);
        *reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(warp < 2 ? a.kc : a.vc) + loc * 128 + bb) = pk;
        fence_async_smem();
        named_bar(1, 128);
      }
    }
    float s[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) s[h][hf][0] = s[h][hf][1] = s[h][hf][2] = s[h][hf][3] = 0.f;
    const uint64_t dK = a26desc(sK);
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint64_t kd = dK + (uint64_t)((hf * 8192 + 64 * h) >> 4);  // + bytes / 16 in the start-address field
        a26_qk(s[h][hf], kd, h ? dq10 : dq00, 0);
        a26_qk(s[h][hf], kd + 2, h ? dq11 : dq01, 1);
      }
    wgmma_commit();
    if constexpr (FP && GC==264) {
      const int s2 = (stg + D) % S;
      issue_data(iD, s2);
      adv(iD);
      issue_idx(iI, (stg + 2 * D) % S);
      adv(iI);
      cpa_commit();
    }

    // V^T A fragments (under the QK's latency): warp w takes dims 16w.. of each kv head; k-step ks = positions 32 ks ..
    uint32_t va[2][4][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(sV + (64 * (ks >> 1) + 32 * (ks & 1) + lane) * 128 + (((4 * h + warp) ^ sw) << 4), r0, r1, r2, r3);
        va[h][ks][0] = prmt(r0, r1, 0x6240u);
        va[h][ks][1] = prmt(r0, r1, 0x7351u);
        va[h][ks][2] = prmt(r2, r3, 0x6240u);
        va[h][ks][3] = prmt(r2, r3, 0x7351u);
      }
    a26_wait0();  // this tile's QK
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(s[h][hf][e])::"memory");
    float x[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) x[h][hf][e] = s[h][hf][e];
    if (n < ATT_TN) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (64 * hf + 16 * warp + g4 + 8 * (e >> 1) >= n) x[h][hf][e] = -INFINITY;
    }
    float mx[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(fmaxf(x[h][0][j], x[h][0][2 + j]), fmaxf(x[h][1][j], x[h][1][2 + j]));
#pragma unroll
    for (int off = 4; off < 32; off <<= 1)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(mx[h][j], __shfl_xor_sync(FULLM, mx[h][j], off));
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
    named_bar(1, 128);
    {
      const float4 r0 = sRed[a4], r1 = sRed[4 + a4], r2 = sRed[8 + a4], r3 = sRed[12 + a4];
      mx[0][0] = fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x));
      mx[0][1] = fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y));
      mx[1][0] = fmaxf(fmaxf(r0.z, r1.z), fmaxf(r2.z, r3.z));
      mx[1][1] = fmaxf(fmaxf(r0.w, r1.w), fmaxf(r2.w, r3.w));
    }
    float nb[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float tm = mx[h][j] * qks;  // the tile's max (log2 units)
        const float dm = tm - mrow[h][j];  // > 0: the tile raises the running max
        const float e = ex2(-fabsf(dm));   // the fold factor that is not 1 (bitwise 2^(m_old - m_new) / 2^(tm - m_new))
        pa[h][j] = dm > 0.f ? e : 1.f;
        pf[h][j] = dm > 0.f ? 1.f : e;
        mrow[h][j] = fmaxf(mrow[h][j], tm);
        nb[h][j] = 8.f - tm;  // P scaled by 2^8 below the tile's max
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float p0 = ex2(fmaf(x[h][hf][0], qks, nb[h][0]));
        const float p1 = ex2(fmaf(x[h][hf][1], qks, nb[h][1]));
        const float p2 = ex2(fmaf(x[h][hf][2], qks, nb[h][0]));
        const float p3 = ex2(fmaf(x[h][hf][3], qks, nb[h][1]));
        ps0 += p0 + p2;
        ps1 += p1 + p3;
        const int r0 = 2 * a4, r1 = r0 + 1, cb = 4 * hf + warp;
        a26_sts16(sPa + h * 1024 + r0 * 128 + ((cb ^ r0) << 4) + 2 * g4, a26_e4m3x2(p0, p2));
        a26_sts16(sPa + h * 1024 + r1 * 128 + ((cb ^ r1) << 4) + 2 * g4, a26_e4m3x2(p1, p3));
      }
      lrow[h][0] = fmaf(pf[h][0], ps0, lrow[h][0] * pa[h][0]);
      lrow[h][1] = fmaf(pf[h][1], ps1, lrow[h][1] * pa[h][1]);
    }
    fence_async_smem();
    named_bar(1, 128);  // every warp's P^T is in sP
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        a26_pv(ot[h], va[h][ks][0], va[h][ks][1], va[h][ks][2], va[h][ks][3], dP + (uint64_t)(64 * h + 2 * ks), ks);
    wgmma_commit();
    if (last) {  // the segment's FP32 partial: O from the accumulator, the row sums over the lane groups and warps (fixed order)
      a26_wait0();
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
      fold();
#pragma unroll
      for (int h = 0; h < 2; ++h) {  // folded: the next tile's fold is a no-op
        pa[h][0] = pa[h][1] = 1.f;
        pf[h][0] = pf[h][1] = 0.f;
      }
      const long long slot = (long long)c + iC.u;
      float lt[2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float l = lrow[h][j];
          l += __shfl_xor_sync(FULLM, l, 4);
          l += __shfl_xor_sync(FULLM, l, 8);
          l += __shfl_xor_sync(FULLM, l, 16);
          lt[h][j] = l;
        }
      if (g4 == 0) sRed[warp * 4 + a4] = make_float4(lt[0][0], lt[0][1], lt[1][0], lt[1][1]);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int row = 8 * h + 2 * a4 + j;
          *reinterpret_cast<float2*>(a.part_o + (slot * 16 + row) * 64 + 16 * warp + 2 * g4) = make_float2(o[h][j], o[h][2 + j]);
        }
      named_bar(1, 128);
      if (warp == 0 && g4 == 0) {
        const float4 u0 = sRed[a4], u1 = sRed[4 + a4], u2 = sRed[8 + a4], u3 = sRed[12 + a4];
        const float L[4] = {((u0.x + u1.x) + u2.x) + u3.x, ((u0.y + u1.y) + u2.y) + u3.y, ((u0.z + u1.z) + u2.z) + u3.z,
                            ((u0.w + u1.w) + u2.w) + u3.w};
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 2; ++j) a.part_ml[slot * 16 + 8 * h + 2 * a4 + j] = make_float2(mrow[h][j], L[2 * h + j]);
      }
    }
    adv(iC);
    stg = (stg + 1 == S) ? 0 : stg + 1;
  }
  a26_wait0();
  cpa_wait<0>();
}

template <int S, bool P1, int GC = 0, bool FP = false>
static int launch_watt(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_wkern<S, P1, GC, FP>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  const size_t smem = wsmem_fixed<S, FP>() + (size_t)(2 * a.B + 1) * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = FP ? 0 : 1;  // ATT-048: the fused kernel reads only the call's inputs: plain stream order (no programmatic dependency)
  cudaLaunchKernelEx(&cfg, att_wkern<S, P1, GC, FP>, a);
  return (int)cudaGetLastError();
}

template <int L_, int S, int MODE, bool P1, int GC = 0>
static int launch_att(const AttArgs& a, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(att_kern<L_, S, MODE, P1, GC>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    attr = true;
  }
  const size_t smem = smem_fixed<L_, S>() + (size_t)(2 * a.B + 1) * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(KCfg<L_>::NTHR, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr1[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, att_kern<L_, S, MODE, P1, GC>, a);
  return (int)cudaGetLastError();
}

// ATT-014: the fixed-geometry verify instances (defined after att_comb_launch, so every earlier kernel keeps its relative order)
static int launch_verws_fx(const AttArgs& a, int grid, cudaStream_t st, int flow);

extern "C" int att_main_launch(const void* q8, const void* kc, const void* vc, const void* pt, const void* seq,
                               const void* ks, void* part_o, void* part_ml, int B, int L, int Hq, int Hkv, int page,
                               int max_pages, float qk_scale, int grid, int stages, int mode, int min_tok,
                               int fxmask, int Lr, const void* qkv, const void* loc, const void* vs, int qkv_stride, int fused,
                               void* stream) {
  AttArgs a;
  // AD-104: decode the public launch configuration before original guards.
  a.boundary_cost = min_tok % 256;
  min_tok -= a.boundary_cost;
  a.Lr = Lr;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.loc = (const long long*)loc;
  a.vs = (const float*)vs;
  a.qkv_stride = qkv_stride;
  a.q8 = (const uint8_t*)q8;
  a.kc = (const uint8_t*)kc;
  a.vc = (const uint8_t*)vc;
  a.pt = (const int*)pt;
  a.seq = (const int*)seq;
  a.ks = (const float*)ks;
  a.part_o = (float*)part_o;
  a.part_ml = (float2*)part_ml;
  a.B = B;
  a.Hq = Hq;
  a.page = page;
  a.max_pages = max_pages;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.rowstride = Hkv * 64;
  a.min_tok = min_tok;
  a.qk_scale = qk_scale;
  cudaStream_t st = (cudaStream_t)stream;
  const bool p1 = page == 1;
  // ATT-005 fixed-geometry instances: tp8 / page-1 shapes (Hq 16, Hkv 2, B <= 32) on the 132-SM grids, when the 32-bit range
  // arithmetic cannot overflow (every cache length is <= max_pages * page); bit 0 of fxmask
  const unsigned long long lim = (unsigned long long)B * (unsigned long long)max_pages * (unsigned long long)page * (unsigned long long)grid;
  const bool fxg = p1 && Hq == 16 && Hkv == 2 && B >= 1 && B <= 32 && lim < (1ull << 32);
  // AD-111: this fixed-geometry instance runs a 4-stage ring (32 KB of K / V per stage). Redo groups 0..6 stay in
  // shared memory; group 7 stays in registers. The host's verify ring setting (stages 3) selects it
  if (!fused && L == 8 && Lr == 8 && mode == 4 && fxg && grid == 132 && stages == 3 && (fxmask & 32))
    return launch_verws<4, true, 132, 2, true>(a, grid, st);
  return -76;
}
'''
_AD076_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
extern "C" int att_main_launch(const void* q8, const void* kc, const void* vc, const void* pt, const void* seq,
                               const void* ks, void* part_o, void* part_ml, int B, int L, int Hq, int Hkv, int page,
                               int max_pages, float qk_scale, int grid, int stages, int mode, int min_tok,
                               int fxmask, int Lr, const void* qkv, const void* loc, const void* vs, int qkv_stride,
                               int fused, void* stream);
extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream);
extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream);

int64_t att_main(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                 torch::Tensor ks, torch::Tensor part_o, torch::Tensor part_ml, int64_t B, int64_t L, int64_t Hq,
                 int64_t Hkv, int64_t page, int64_t max_pages, double qk_scale, int64_t grid, int64_t stages,
                 int64_t mode, int64_t min_tok, int64_t fxmask, int64_t Lr, torch::Tensor qkv, torch::Tensor loc,
                 torch::Tensor vs, int64_t qkv_stride, int64_t fused) {
  return att_main_launch(q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), pt.data_ptr(), seq.data_ptr(), ks.data_ptr(),
                         part_o.data_ptr(), part_ml.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)page,
                         (int)max_pages, (float)qk_scale, (int)grid, (int)stages, (int)mode, (int)min_tok, (int)fxmask,
                         (int)Lr, qkv.data_ptr(), loc.data_ptr(), vs.data_ptr(), (int)qkv_stride, (int)fused,
                         (void*)at::cuda::getCurrentCUDAStream().stream());
}

"""
_AD076_EXT = []
def _ad076_ext():
    if not _AD076_EXT:
        name = "ad076_ver_" + hashlib.sha1((_AD076_SRC + _AD076_CPP).encode()).hexdigest()[:12]
        _AD076_EXT.append(load_inline(name=name, cpp_sources=_AD076_CPP, cuda_sources=_AD076_SRC,
            functions=["att_main"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    return _AD076_EXT[0]

_AD076_RPC8 = (r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define FULLM 0xffffffffu
struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
  int boundary_cost;  // AD-115: the main kernel's restart charge code (ad115_cost)
};

"""
    + _COMB_DEVICE_HELPERS_SRC
    + r"""// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
// AD-118: the per-CTA share (the batch's 128-key tiles T over the grid G) above which AD-115's cap binds. At or below it a full
// grid keeps k = k_max (cost 3) even when that adds a tile to CTAs without a request start: measured on the 4-stage ring, cost 3
// beat the cap on such inputs at shares 74-153 (verify 16 / 32 full), 99.5 (B28 ctx60000) and 170.5 (B24 ctx120000) tiles per CTA,
// tied at 113.7 (B16 ctx120000) and lost at 227 (B32 ctx120000 equal lengths, where the extra tile is not repaid).
#define AD118_CAP_SHARE 190u
// AD-115: the restart charge k (64-key units) of att_verws's partition, as fx_range in _AD076_SRC computes it: the code's bits 0..5
// are k_max, bit 6 the cap (k_max, else k_max - 1, else 4 on a full grid; 4 otherwise). lim >= 4 B always (W_4 <= 2 G M4), so for
// k_max <= 6 (the codes the host uses) the clamp below equals fx_range's select.
__device__ __forceinline__ int ad115_cost(int code, int T, int B, int G, bool full) {
  const int kmax = code & 63;
  if (!(code & 64)) return kmax;
  if (!full) return min(4, kmax);
  if (T <= (int)AD118_CAP_SHARE * G) return kmax;  // AD-118: the cap binds only above AD118_CAP_SHARE tiles per CTA
  const int m4 = ((2 * T + 4 * B + G - 1) / G + 1) >> 1;
  return max(min(4, kmax), min(kmax, (2 * G * m4 - 2 * T) / B));
}

template <int RPC, bool FIX = false, int BATCH = 0>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs input) {
  CombArgs a = input;
  if constexpr (FIX) { a.L = 8; a.rows = 128; a.Hq = 16; a.nps = 0; a.min_tok = 256; a.grid = 132; }

  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0, wp = 0, wt = 0;
    for (int i = lane; i < (BATCH ? BATCH : a.B); i += 32) {
      const int v = a.seq[i];
      tot += v; wt += (v + 127) / 128;
      if (i < b) { pre += v; wp += (v + 127) / 128; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    wp += __shfl_xor_sync(FULLM, wp, o);
    wt += __shfl_xor_sync(FULLM, wt, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int k = ad115_cost(a.boundary_cost, wt, (BATCH ? BATCH : a.B), (int)G, G == (long long)a.grid);  // AD-115
    wp = 2 * wp + k * b;
    wt = 2 * wt + k * (BATCH ? BATCH : a.B);
    int c0 = (int)(((long long)(wp + k + 2) * G - 1) / wt), c1 = (int)(((long long)(wp + k + 2 * ((len + 127) / 128)) * G - 1) / wt);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    d0 = __fdividef(1.f, d0);
    d1 = __fdividef(1.f, d1);
    asm volatile("" : "+f"(d0), "+f"(d1) :: "memory");
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0, wp = 0, wt = 0;
    for (int i = lane; i < (BATCH ? BATCH : a.B); i += 32) {
      const int v = a.seq[i];
      tot += v; wt += (v + 127) / 128;
      if (i < b) { pre += v; wp += (v + 127) / 128; }
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    wp += __shfl_xor_sync(FULLM, wp, o);
    wt += __shfl_xor_sync(FULLM, wt, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int k = ad115_cost(a.boundary_cost, wt, (BATCH ? BATCH : a.B), (int)G, G == (long long)a.grid);  // AD-115
    wp = 2 * wp + k * b;
    wt = 2 * wt + k * (BATCH ? BATCH : a.B);
    const int c0 = (int)(((long long)(wp + k + 2) * G - 1) / wt), c1 = (int)(((long long)(wp + k + 2 * ((len + 127) / 128)) * G - 1) / wt);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
  CombArgs a;
  a.boundary_cost = min_tok % 256;
  min_tok -= a.boundary_cost;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);  // partial rows per unit: the token slots of the main kernel's layout (ATT-034: 8 for padded blocks)
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / rpc, 1, 1);
  cfg.blockDim = dim3(rpc >= 2 ? 32 * rpc : 256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (rpc == 8) { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) { if (B == 16) cudaLaunchKernelEx(&cfg, att_comb<8, true, 16>, a); else cudaLaunchKernelEx(&cfg, att_comb<8, true>, a); } else cudaLaunchKernelEx(&cfg, att_comb<8>, a); }
  else if (rpc == 4) { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb<4, true>, a); else cudaLaunchKernelEx(&cfg, att_comb<4>, a); }
  else if (rpc == 2) { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb<2, true>, a); else cudaLaunchKernelEx(&cfg, att_comb<2>, a); }
  else { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb<1, true>, a); else cudaLaunchKernelEx(&cfg, att_comb<1>, a); }
  return (int)cudaGetLastError();
}

// ===== ATT-052 =====
// ATT-052: the verify-32 combine in ONE wave (defined last: every earlier kernel keeps its place in the module).
// att_comb<8> runs a warp per (token, q head) row: 512 CTAs of 256 threads at 111 registers fit 2 per SM (264 slots), so 248 CTAs form a
// second wave behind the first wave's merges. att_comb16 gives a warp TWO rows (a CTA = the 16 q heads of one (token, KV pair); they
// share the range arithmetic), launches 256 CTAs and is bounded to 128 registers, so every CTA is resident while the main kernel's last
// CTAs finish. Per row the arithmetic is att_comb<8>'s, operation for operation (the outputs are bitwise equal):
//   * lane group g (8 lanes) merges the partials c0 + g + 4 k. When a row has at most 4 * KBF partials every lane group has at most KBF
//     real ones, and att_comb's KB = 8 batch is those KBF slots plus masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l
//     and O (weight 0, or 1 when every slot of the batch is masked): the fast path merges the KBF slots of both rows with all loads in
//     flight together. Rows with more partials run att_comb's own batch loop;
//   * the butterfly over the 4 lane groups, vsc / l, RMSNorm and sigmoid(gate) are att_comb's. att_comb read the finished row from lane
//     group 0 only: here lane group 0's l and O are broadcast and each lane group finishes one of the row's four bf16 pairs; the
//     1 + exp(-gate) of the lane's pair does not depend on the partials and is computed before the wait.
__device__ __forceinline__ void comb16_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo,
                                               float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;  // att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void comb16_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1,
                                            __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr * d0, x1 * rr * d1);
}

template <int KBF>
__global__ void __launch_bounds__(256, 2) att_comb16(const CombArgs a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rid = blockIdx.x * 16 + warp * 2;  // the warp's first row (token tok, head h); its second row is head h + 1
  const int tok = rid / a.Hq, h = rid - tok * a.Hq;
  const int b = tok / a.L, j = tok - b * a.L;
  const int pr = h >> 4, r = j * 16 + (h & 15);
  const int lg = lane >> 3, sub = lane & 7;
  // the gate pair of this lane (dims 8 sub + 2 lg, + 1) of each row; 1 + exp(-gate) is an input-only term
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[32]);
  float d00 = 1.f + __expf(-g0.x), d01 = 1.f + __expf(-g0.y), d10 = 1.f + __expf(-g1.x), d11 = 1.f + __expf(-g1.y);
  int pre = 0, tot = 0, wp = 0, wt = 0;
  for (int i = lane; i < a.B; i += 32) {
    const int v = a.seq[i];
    tot += v; wt += (v + 127) / 128;
    if (i < b) { pre += v; wp += (v + 127) / 128; }
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) {
    pre += __shfl_xor_sync(FULLM, pre, off);
    tot += __shfl_xor_sync(FULLM, tot, off);
    wp += __shfl_xor_sync(FULLM, wp, off);
    wt += __shfl_xor_sync(FULLM, wt, off);
  }
  const int len = a.seq[b];
  const long long T = (long long)tot << a.nps;
  const long long gl = T / a.min_tok;
  const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
  const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
  const long long u = ((long long)b << a.nps) + pr;
  const int k = ad115_cost(a.boundary_cost, wt, a.B, (int)G, G == (long long)a.grid);  // AD-115
  wp = 2 * wp + k * b;
  wt = 2 * wt + k * a.B;
  int c0 = (int)(((long long)(wp + k + 2) * G - 1) / wt), c1 = (int)(((long long)(wp + k + 2 * ((len + 127) / 128)) * G - 1) / wt);
  const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
  asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11));  // the range and the gate terms are done before the wait
  d00 = __fdividef(1.f, d00); d01 = __fdividef(1.f, d01);
  d10 = __fdividef(1.f, d10); d11 = __fdividef(1.f, d11);
  asm volatile("" : "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11) :: "memory");
  gdc_wait();
  float M[2], l[2], o[2][8];
  if (__builtin_expect(c1 - c0 < 4 * KBF, 1)) {
    float2 ml[2][KBF];
    float4 xa[2][KBF], xb[2][KBF];
#pragma unroll
    for (int k = 0; k < KBF; ++k) {
      const int c = c0 + lg + 4 * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        const float4* po = reinterpret_cast<const float4*>(a.part_o + base * 64) + 2 * sub;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = a.part_ml[base + i];
          xa[i][k] = po[16 * i];
          xb[i][k] = po[16 * i + 1];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = make_float2(-1e30f, 0.f);
          xa[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          xb[i][k] = xa[i][k];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float mb = -1e30f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[i][k].x);
      float ls = 0.f;
      float os[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) {
        const float w = ex2(ml[i][k].x - mb);
        ls += w * ml[i][k].y;
        os[0] += w * xa[i][k].x; os[1] += w * xa[i][k].y; os[2] += w * xa[i][k].z; os[3] += w * xa[i][k].w;
        os[4] += w * xb[i][k].x; os[5] += w * xb[i][k].y; os[6] += w * xb[i][k].z; os[7] += w * xb[i][k].w;
      }
      M[i] = mb;
      l[i] = ls;
#pragma unroll
      for (int k = 0; k < 8; ++k) o[i][k] = os[k];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) comb16_generic(a, u, c0, c1, r + i, lg, sub, M[i], l[i], o[i]);
  }
  __nv_bfloat16* orow = a.out + (long long)tok * a.Hq * 64 + h * 64;
  comb16_tail(M[0], l[0], o[0], lane, lg, sub, vsc, a.eps, d00, d01, orow);
  comb16_tail(M[1], l[1], o[1], lane, lg, sub, vsc, a.eps, d10, d11, orow + 64);
}

extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream) {
  CombArgs a;
  a.boundary_cost = min_tok % 256;
  min_tok -= a.boundary_cost;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / 16, 1, 1);  // a CTA = the 16 rows of one (token, KV pair): Hq is a multiple of 16
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, att_comb16<2>, a);
  return (int)cudaGetLastError();
}
""")
_AD076_COMB16 = (r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define FULLM 0xffffffffu
struct CombArgs {
  const float* part_o;
  const float2* part_ml;
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* vs;
  __nv_bfloat16* out;
  int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
  float eps;
  int boundary_cost;  // AD-115: the main kernel's restart charge code (ad115_cost)
};

"""
    + _COMB_DEVICE_HELPERS_SRC
    + r"""// RPC rows (token, q head) per CTA of 8 warps: RPC = 1 (8 warps split one row's partials: few rows, many partials) or
// 8 (a warp per row). Each warp merges 4 partials per round (8 lanes x 8 dims each) after the rows' max, then
// RMSNorm x sigmoid(gate) -> bf16.
// AD-118: the per-CTA share (the batch's 128-key tiles T over the grid G) above which AD-115's cap binds. At or below it a full
// grid keeps k = k_max (cost 3) even when that adds a tile to CTAs without a request start: measured on the 4-stage ring, cost 3
// beat the cap on such inputs at shares 74-153 (verify 16 / 32 full), 99.5 (B28 ctx60000) and 170.5 (B24 ctx120000) tiles per CTA,
// tied at 113.7 (B16 ctx120000) and lost at 227 (B32 ctx120000 equal lengths, where the extra tile is not repaid).
#define AD118_CAP_SHARE 190u
// AD-115: the restart charge k (64-key units) of att_verws's partition, as fx_range in _AD076_SRC computes it: the code's bits 0..5
// are k_max, bit 6 the cap (k_max, else k_max - 1, else 4 on a full grid; 4 otherwise). lim >= 4 B always (W_4 <= 2 G M4), so for
// k_max <= 6 (the codes the host uses) the clamp below equals fx_range's select.
__device__ __forceinline__ int ad115_cost(int code, int T, int B, int G, bool full) {
  const int kmax = code & 63;
  if (!(code & 64)) return kmax;
  if (!full) return min(4, kmax);
  if (T <= (int)AD118_CAP_SHARE * G) return kmax;  // AD-118: the cap binds only above AD118_CAP_SHARE tiles per CTA
  const int m4 = ((2 * T + 4 * B + G - 1) / G + 1) >> 1;
  return max(min(4, kmax), min(kmax, (2 * G * m4 - 2 * T) / B));
}

template <int RPC>
__global__ void __launch_bounds__(RPC == 1 ? 256 : 32 * RPC, RPC == 8 ? 2 : 1) att_comb(const CombArgs a) {
  if constexpr (RPC >= 2) {  // ATT-053: a warp per row, RPC rows per CTA of RPC warps
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    // the gate pair of this lane (dims 8 sub + 2 lg, + 1); 1 + exp(-gate) is an input-only term
    const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
    const float2 gf = __bfloat1622float2(gp);
    float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
    int pre = 0, tot = 0, wp = 0, wt = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v; wt += (v + 127) / 128;
      if (i < b) { pre += v; wp += (v + 127) / 128; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    wp += __shfl_xor_sync(FULLM, wp, o);
    wt += __shfl_xor_sync(FULLM, wt, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int k = ad115_cost(a.boundary_cost, wt, a.B, (int)G, G == (long long)a.grid);  // AD-115
    wp = 2 * wp + k * b;
    wt = 2 * wt + k * a.B;
    int c0 = (int)(((long long)(wp + k + 2) * G - 1) / wt), c1 = (int)(((long long)(wp + k + 2 * ((len + 127) / 128)) * G - 1) / wt);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));  // the range and the gate terms are done before the wait
    d0 = __fdividef(1.f, d0);
    d1 = __fdividef(1.f, d1);
    asm volatile("" : "+f"(d0), "+f"(d1) :: "memory");
    float M, l, o[8];
    const int kr = (c1 - c0) >> 2;  // ceil(partials / 4) - 1: the real slots of a lane group
    const bool fast = ATT053_FAST == 1 || (ATT053_FAST == 2 && a.L > 1);
    if (fast && kr < 3) {
      c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else if (fast && kr < 5) {
      c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
    } else {
      gdc_wait();
      c8_generic(a, u, c0, c1, r, lg, sub, M, l, o);
    }
    c8_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
  } else {
    constexpr int WPR = 8 / RPC;  // warps per row
    __shared__ float sO[8][64];
    __shared__ float sLs[8];
    __shared__ float sMx[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
    const int tok = rid / a.Hq, h = rid - tok * a.Hq;
    const int b = tok / a.L, j = tok - b * a.L;
    const int pr = h >> 4, r = j * 16 + (h & 15);
    const int lg = lane >> 3, sub = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
    int pre = 0, tot = 0, wp = 0, wt = 0;
    for (int i = lane; i < a.B; i += 32) {
      const int v = a.seq[i];
      tot += v; wt += (v + 127) / 128;
      if (i < b) { pre += v; wp += (v + 127) / 128; }
    }
  #pragma unroll
    for (int o = 16; o; o >>= 1) {
      pre += __shfl_xor_sync(FULLM, pre, o);
      tot += __shfl_xor_sync(FULLM, tot, o);
    wp += __shfl_xor_sync(FULLM, wp, o);
    wt += __shfl_xor_sync(FULLM, wt, o);
    }
    const int len = a.seq[b];
    const long long T = (long long)tot << a.nps;
    const long long gl = T / a.min_tok;
    const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
    const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
    const long long u = ((long long)b << a.nps) + pr;
    const int k = ad115_cost(a.boundary_cost, wt, a.B, (int)G, G == (long long)a.grid);  // AD-115
    wp = 2 * wp + k * b;
    wt = 2 * wt + k * a.B;
    const int c0 = (int)(((long long)(wp + k + 2) * G - 1) / wt), c1 = (int)(((long long)(wp + k + 2 * ((len + 127) / 128)) * G - 1) / wt);
    const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
    gdc_wait();
    // one pass: lane group (wr, lg) merges partials c0 + wr * 4 + lg + NLG * k, KB of them per batch with all loads in
    // flight together (online rescaling across batches), then the lane groups and warps merge with rescaling
    constexpr int NLG = WPR * 4, KB = 8;
    float M = -1e30f, l = 0.f;
    float o[8];
  #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
      float2 ml[KB];
      float4 x0[KB], x1[KB];
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int c = cb + NLG * k;
        if (c <= c1) {
          const long long base = (c + u) * a.rows + r;
          ml[k] = a.part_ml[base];
          x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
          x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
        } else {
          ml[k] = make_float2(-1e30f, 0.f);
          x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          x1[k] = x0[k];
        }
      }
      float mb = M;
  #pragma unroll
      for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
      const float sc = ex2(M - mb);
      l *= sc;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] *= sc;
  #pragma unroll
      for (int k = 0; k < KB; ++k) {
        const float w = ex2(ml[k].x - mb);
        l += w * ml[k].y;
        o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
        o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
      }
      M = mb;
    }
  #pragma unroll
    for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
      const float Mo = __shfl_xor_sync(FULLM, M, off);
      const float Mn = fmaxf(M, Mo);
      const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
      l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
      M = Mn;
    }
    if (WPR > 1) {
      if (lg == 0) {
  #pragma unroll
        for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
        if (sub == 0) {
          sLs[warp] = l;
          sMx[warp] = M;
        }
      }
      __syncthreads();
      if (warp != 0) return;
      float Mx = -1e30f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
      l = 0.f;
  #pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
  #pragma unroll
      for (int w = 0; w < WPR; ++w) {
        const float sw = ex2(sMx[w] - Mx);
        l += sLs[w] * sw;
  #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
      }
    }
    // lanes sub (any lg) hold dims 8 sub .. 8 sub + 7 of the row
    const float inv = vsc / l;
    float ss = 0.f;
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] *= inv;
      ss += o[k] * o[k];
    }
  #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
    if (lg == 0) {
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
  #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(g2[k]);
        r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      }
      *reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
    }
  }
}

extern "C" int att_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                               const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                               int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
  CombArgs a;
  a.boundary_cost = min_tok % 256;
  min_tok -= a.boundary_cost;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);  // partial rows per unit: the token slots of the main kernel's layout (ATT-034: 8 for padded blocks)
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / rpc, 1, 1);
  cfg.blockDim = dim3(rpc >= 2 ? 32 * rpc : 256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (rpc == 8) cudaLaunchKernelEx(&cfg, att_comb<8>, a);
  else if (rpc == 4) cudaLaunchKernelEx(&cfg, att_comb<4>, a);
  else if (rpc == 2) cudaLaunchKernelEx(&cfg, att_comb<2>, a);
  else cudaLaunchKernelEx(&cfg, att_comb<1>, a);
  return (int)cudaGetLastError();
}

// ===== ATT-052 =====
// ATT-052: the verify-32 combine in ONE wave (defined last: every earlier kernel keeps its place in the module).
// att_comb<8> runs a warp per (token, q head) row: 512 CTAs of 256 threads at 111 registers fit 2 per SM (264 slots), so 248 CTAs form a
// second wave behind the first wave's merges. att_comb16 gives a warp TWO rows (a CTA = the 16 q heads of one (token, KV pair); they
// share the range arithmetic), launches 256 CTAs and is bounded to 128 registers, so every CTA is resident while the main kernel's last
// CTAs finish. Per row the arithmetic is att_comb<8>'s, operation for operation (the outputs are bitwise equal):
//   * lane group g (8 lanes) merges the partials c0 + g + 4 k. When a row has at most 4 * KBF partials every lane group has at most KBF
//     real ones, and att_comb's KB = 8 batch is those KBF slots plus masked slots (m = -1e30, l = 0, O = 0), which add exact zeros to l
//     and O (weight 0, or 1 when every slot of the batch is masked): the fast path merges the KBF slots of both rows with all loads in
//     flight together. Rows with more partials run att_comb's own batch loop;
//   * the butterfly over the 4 lane groups, vsc / l, RMSNorm and sigmoid(gate) are att_comb's. att_comb read the finished row from lane
//     group 0 only: here lane group 0's l and O are broadcast and each lane group finishes one of the row's four bf16 pairs; the
//     1 + exp(-gate) of the lane's pair does not depend on the partials and is computed before the wait.
__device__ __forceinline__ void comb16_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo,
                                               float (&oo)[8]) {
  constexpr int NLG = 4, KB = 8;  // att_comb<8>'s batch loop for one row (WPR = 1, wr = 0), verbatim
  float M = -1e30f, l = 0.f;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
    float2 ml[KB];
    float4 x0[KB], x1[KB];
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const int c = cb + NLG * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        ml[k] = a.part_ml[base];
        x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
        x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
      } else {
        ml[k] = make_float2(-1e30f, 0.f);
        x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        x1[k] = x0[k];
      }
    }
    float mb = M;
#pragma unroll
    for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
    const float sc = ex2(M - mb);
    l *= sc;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
    for (int k = 0; k < KB; ++k) {
      const float w = ex2(ml[k].x - mb);
      l += w * ml[k].y;
      o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
      o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
    }
    M = mb;
  }
  Mo = M;
  lo = l;
#pragma unroll
  for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

// butterfly over the 4 lane groups (att_comb's), the broadcast of lane group 0's row, RMSNorm x sigmoid(gate) of this lane's bf16 pair
// (dims 8 sub + 2 lg, + 1): d0 / d1 = 1 + exp(-gate) of the two dims
__device__ __forceinline__ void comb16_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1,
                                            __nv_bfloat16* dst) {
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {  // the warp's 4 lane groups
    const float Mo = __shfl_xor_sync(FULLM, M, off);
    const float Mn = fmaxf(M, Mo);
    const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
    l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
    M = Mn;
  }
  // the row as lane group 0 holds it (att_comb stored from the lg == 0 lanes): every lane group works on a copy
  const int src = lane & 7;
  l = __shfl_sync(FULLM, l, src);
  float ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ob[k] *= inv;
    ss += ob[k] * ob[k];
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
  const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
  const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
  *reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr * d0, x1 * rr * d1);
}

template <int KBF, bool FIX = false>
__global__ void __launch_bounds__(256, 2) att_comb16(const CombArgs input) {
  CombArgs a = input;
  if constexpr (FIX) { a.L = 8; a.rows = 128; a.Hq = 16; a.nps = 0; a.min_tok = 256; a.grid = 132; }

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rid = blockIdx.x * 16 + warp * 2;  // the warp's first row (token tok, head h); its second row is head h + 1
  const int tok = rid / a.Hq, h = rid - tok * a.Hq;
  const int b = tok / a.L, j = tok - b * a.L;
  const int pr = h >> 4, r = j * 16 + (h & 15);
  const int lg = lane >> 3, sub = lane & 7;
  // the gate pair of this lane (dims 8 sub + 2 lg, + 1) of each row; 1 + exp(-gate) is an input-only term
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[32]);
  float d00 = 1.f + __expf(-g0.x), d01 = 1.f + __expf(-g0.y), d10 = 1.f + __expf(-g1.x), d11 = 1.f + __expf(-g1.y);
  int pre = 0, tot = 0, wp = 0, wt = 0;
  for (int i = lane; i < a.B; i += 32) {
    const int v = a.seq[i];
    tot += v; wt += (v + 127) / 128;
    if (i < b) { pre += v; wp += (v + 127) / 128; }
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) {
    pre += __shfl_xor_sync(FULLM, pre, off);
    tot += __shfl_xor_sync(FULLM, tot, off);
    wp += __shfl_xor_sync(FULLM, wp, off);
    wt += __shfl_xor_sync(FULLM, wt, off);
  }
  const int len = a.seq[b];
  const long long T = (long long)tot << a.nps;
  const long long gl = T / a.min_tok;
  const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
  const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
  const long long u = ((long long)b << a.nps) + pr;
  const int k = ad115_cost(a.boundary_cost, wt, a.B, (int)G, G == (long long)a.grid);  // AD-115
  wp = 2 * wp + k * b;
  wt = 2 * wt + k * a.B;
  int c0 = (int)(((long long)(wp + k + 2) * G - 1) / wt), c1 = (int)(((long long)(wp + k + 2 * ((len + 127) / 128)) * G - 1) / wt);
  const float vsc = a.vs[0];  // an input: loaded before the wait, not after the merge
  asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11));  // the range and the gate terms are done before the wait
  d00 = __fdividef(1.f, d00); d01 = __fdividef(1.f, d01);
  d10 = __fdividef(1.f, d10); d11 = __fdividef(1.f, d11);
  asm volatile("" : "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11) :: "memory");
  gdc_wait();
  float M[2], l[2], o[2][8];
  if (__builtin_expect(c1 - c0 < 4 * KBF, 1)) {
    float2 ml[2][KBF];
    float4 xa[2][KBF], xb[2][KBF];
#pragma unroll
    for (int k = 0; k < KBF; ++k) {
      const int c = c0 + lg + 4 * k;
      if (c <= c1) {
        const long long base = (c + u) * a.rows + r;
        const float4* po = reinterpret_cast<const float4*>(a.part_o + base * 64) + 2 * sub;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = a.part_ml[base + i];
          xa[i][k] = po[16 * i];
          xb[i][k] = po[16 * i + 1];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          ml[i][k] = make_float2(-1e30f, 0.f);
          xa[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          xb[i][k] = xa[i][k];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float mb = -1e30f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[i][k].x);
      float ls = 0.f;
      float os[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
      for (int k = 0; k < KBF; ++k) {
        const float w = ex2(ml[i][k].x - mb);
        ls += w * ml[i][k].y;
        os[0] += w * xa[i][k].x; os[1] += w * xa[i][k].y; os[2] += w * xa[i][k].z; os[3] += w * xa[i][k].w;
        os[4] += w * xb[i][k].x; os[5] += w * xb[i][k].y; os[6] += w * xb[i][k].z; os[7] += w * xb[i][k].w;
      }
      M[i] = mb;
      l[i] = ls;
#pragma unroll
      for (int k = 0; k < 8; ++k) o[i][k] = os[k];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) comb16_generic(a, u, c0, c1, r + i, lg, sub, M[i], l[i], o[i]);
  }
  __nv_bfloat16* orow = a.out + (long long)tok * a.Hq * 64 + h * 64;
  comb16_tail(M[0], l[0], o[0], lane, lg, sub, vsc, a.eps, d00, d01, orow);
  comb16_tail(M[1], l[1], o[1], lane, lg, sub, vsc, a.eps, d10, d11, orow + 64);
}

extern "C" int att_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
                                 const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
                                 int grid, int min_tok, float eps, int pdl, int lpad, void* stream) {
  CombArgs a;
  a.boundary_cost = min_tok % 256;
  min_tok -= a.boundary_cost;
  a.part_o = (const float*)part_o;
  a.part_ml = (const float2*)part_ml;
  a.seq = (const int*)seq;
  a.qkv = (const __nv_bfloat16*)qkv;
  a.vs = (const float*)vs;
  a.out = (__nv_bfloat16*)out;
  a.B = B;
  a.L = L;
  a.Hq = Hq;
  int nps = 0;
  while ((2 << nps) < Hkv) ++nps;
  a.nps = nps;
  a.qkv_stride = qkv_stride;
  a.gate_off = gate_off;
  a.grid = grid;
  a.min_tok = min_tok;
  a.rows = 16 * (lpad > L ? lpad : L);
  a.eps = eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * L * Hq / 16, 1, 1);  // a CTA = the 16 rows of one (token, KV pair): Hq is a multiple of 16
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  { if (L == 8 && a.rows == 128 && Hq == 16 && Hkv == 2 && min_tok == 256 && grid == 132) cudaLaunchKernelEx(&cfg, att_comb16<2, true>, a); else cudaLaunchKernelEx(&cfg, att_comb16<2>, a); }
  return (int)cudaGetLastError();
}
""")

def _att_ok(cfg):
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    return (ATT_ENABLE and not cfg["window"] and not cfg["rope_theta"] and (cfg["q_len"] in ATT_QLENS or (ATT_PAD and 1 < cfg["q_len"] < 8))
            and cfg["head_dim"] == 64 and hkv % 2 == 0 and (hkv // 2) & (hkv // 2 - 1) == 0 and hq == 8 * hkv)


def _fuse_ok(cfg, data, qkv):
    """ATT-048: the shapes whose full-layer kernel folds the prologue in (q_len in ATT_FUSE): the fixed-geometry att_wkern (decode, B 2..32)
    instances -- tp8, page 1, the 132-SM grids, 32-bit range arithmetic -- the same conditions att_main_launch checks (it refuses
    otherwise), and a 16-byte aligned qkv (cp.async rows of it)."""
    batch, length = cfg["batch"], cfg["q_len"]
    if not (length in ATT_FUSE and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and 2 <= batch <= 32):
        return False
    if length == 1:
        if not (ATT_WGD and FX_MASK & 1):
            return False
        grid = _num_sms(qkv.device) * (1 if batch <= ATT_SMALL_B else ATT_CTAS_PER_SM[1])
        if (grid, 4 if batch <= ATT_SMALL_B else ATT_STAGES[1]) not in ((264, 3), (132, 4)):
            return False
    else:
        grid = _num_sms(qkv.device) * ATT_CTAS_PER_SM[8]
        if not (FX_MASK & 32 and ATT_VER_MODE == 4 and grid == 132 and ATT_STAGES[8] == 3):
            return False
    loc = data["cache_loc"]
    return (batch * data["page_table"].shape[1] * grid < (1 << 32) and qkv.stride(1) == 1 and qkv.stride(0) % 8 == 0
            and qkv.data_ptr() % 16 == 0 and loc.dtype == torch.int64 and loc.is_contiguous())


def _comb_rpc(rows, batch, device):
    """ATT-053: rows (token, q head) per CTA of the split-KV combine (one warp per row: att_comb<2 / 4 / 8>), the smallest power of two in 2..8 that
    keeps the grid at or below one CTA per SM: the decode combines (256 / 512 rows) run 128 CTAs of 2 / 4 warps instead of 32 / 64 CTAs of 8 warps
    (every SM then reads a quarter / half of the partials through its L1 fill path); the verify combines (>= 1024 rows) keep 8. Batches below
    ATT_COMB_SPLIT_B keep the 8-warps-per-row kernel (att_comb<1>)."""
    if batch < ATT_COMB_SPLIT_B:
        return 1
    per_sm = -(-rows // _num_sms(device))
    rpc = 2
    while rpc < per_sm and rpc < 8:
        rpc *= 2
    return rpc


# AD-115: the restart charge code of the aligned verify partition (min_tok % 256, decoded by ad115_cost): up to 6 64-key units
# (3 tiles; AD-113 measured 3 best on the 4-stage ring), capped so that CTAs without a request start keep the tiles of 4 units
# (2 tiles, AD-104), and 4 units when the batch does not fill the grid. AD-118: on a full grid the cap binds only when the
# batch holds more than AD118_CAP_SHARE (in the CUDA sources) 128-key tiles per CTA; below that the charge stays 3 tiles.
AD104_BOUNDARY_COST = 64 + 6

def att_full(data, q8, qkv, stages=None, mode=0, grid=None, min_tok=None, fused=False):
    """Full-layer attention + epilogue (ATT-001) after the prologue (ATT-048: fused, the kernel folds it in; q8 unused): bf16 [tokens, hq * 64]."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    device = qkv.device
    a62_aligned = fused and length == 1 and 8 <= batch <= 32 and hq == 16 and hkv == 2 and cfg["page_size"] == 1 and grid in (None, 264) and stages in (None, 3)
    a76_aligned = (not fused and length == 8 and 8 <= batch <= 32 and hq == 16 and hkv == 2
                   and cfg["page_size"] == 1 and mode == 0 and grid in (None, 132) and stages in (None, 3)
                   and min_tok in (None, 256) and _num_sms(device) == 132
                   and batch * data["page_table"].shape[1] * 132 < (1 << 32))
    ext = _ad062_ext() if a62_aligned else (_ad076_ext() if a76_aligned else _ext())
    lk = 8 if 1 < length < 8 else length  # ATT-034: token slots of the kernels' layout (a block of 2..7 tokens is padded to 8)
    small = length == 1 and batch <= ATT_SMALL_B
    grid = grid or _num_sms(device) * (1 if small else ATT_CTAS_PER_SM[lk])
    stages = stages or (4 if small else ATT_STAGES[lk])
    min_tok = min_tok or ATT_MIN_TOK
    launch_min_tok = min_tok + (AD104_BOUNDARY_COST if a76_aligned else 0)
    units = batch * (hkv // 2)
    rows = 16 * lk
    part_o = torch.empty(((grid + units) * rows * 64,), dtype=torch.float32, device=device)
    part_ml = torch.empty(((grid + units) * rows * 2,), dtype=torch.float32, device=device)
    kc, vc = data["k_cache"], data["v_cache"]
    kmode = ATT_VER_MODE if (lk == 8 and mode == 0) else mode
    rc = ext.att_main(qkv if fused else q8, kc, vc, data["page_table"], data["cache_seqlens"], data["k_scale"], part_o, part_ml, batch,
                      lk, hq, hkv, cfg["page_size"], data["page_table"].shape[1],
                      cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, grid, stages, kmode, launch_min_tok,
                      FX_MASK | (ATT_WGD << 7), length, qkv, data["cache_loc"], data["v_scale"], qkv.stride(0), 1 if fused else 0)
    if rc:
        raise RuntimeError(f"att_main launch failed ({rc})")
    tokens = batch * length
    res = torch.empty((tokens, hq * 64), dtype=torch.bfloat16, device=device)
    if mode == 0:
        if (ATT_COMB16 and (batch, length, hq, hkv, cfg["page_size"]) == ATT_COMB16_SHAPE):
            # ATT-052: the scored verify-32 shape (tp8, page 1): 256 CTAs, two rows per warp, one wave (a static shape dispatch)
            (_ad027_extension("ad076_comb16", _AD076_COMB16) if a76_aligned else _ad027_extension("comb16", _AD027_COMB16_SRC)).att_comb16(part_o, part_ml, data["cache_seqlens"], qkv, data["v_scale"], res, batch, length, hq, hkv,
                           qkv.stride(0), (hq + 2 * hkv) * 64, grid, launch_min_tok, RMS_EPS, 1, lk)
        else:
            (_ad062_aligncomb_ext() if a62_aligned else (_ad027_extension("ad076_rpc8", _AD076_RPC8) if a76_aligned else _ad027_choice(batch, length, hq, hkv, grid, min_tok, device))).att_comb(part_o, part_ml, data["cache_seqlens"], qkv, data["v_scale"], res, batch, length, hq, hkv,
                         qkv.stride(0), (hq + 2 * hkv) * 64, grid, launch_min_tok, RMS_EPS, 1, _comb_rpc(tokens * hq, batch, device), lk)
    return res


# ---------------------------------------------------------------------------------------------------------------------
# ATT-002: one fused kernel per sliding-window layer call (CUDA)

_SF_SRC = r'''// ATT-002 r4 + ATT-009: one fused kernel per sliding-window layer call (prologue + window attention + combine + epilogue).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

// ATT-013: RoPE angles above 1e5 are reduced by 2*pi before sincosf, whose slow path starts at |x| > 105615
DEV void rope_sincos(float ang, float* sn, float* cs) {
  if (ang > 100000.f) {
    const float k = rintf(ang * 0.15915493667125702f);
    ang = fmaf(-k, 6.2831854820251465f, ang);
    ang = fmaf(-k, -1.7484555314695172e-07f, ang);
    ang = fmaf(-k, -6.8604980400235275e-15f, ang);
  }
  sincosf(ang, sn, cs);
}
#define SF_NS sf116
#define SF_ENTRY sliding_fused
#define SF_ENTRY8 sliding_fused8

namespace SF_NS {


constexpr int NT = 256;    // threads per CTA (8 warps)
constexpr int TK = 128;    // cached keys per ring stage
constexpr int ROWB = 128;  // smem bytes per key row: 2 KV heads x 64 fp8
constexpr int NEWK = 32;   // smem slots for the block's new tokens (one 32-key group)
constexpr int NST = 2;     // ring stages (K and V of 128 keys: 32 KB each)
constexpr int MAXPT = 2048;  // page-table entries per CTA (its whole window share)


DEV uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEV void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEV void cp4(uint32_t dst, const void* src) {  // ATT-042: a 4-byte copy (page-table entries)
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
template <int N>
DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

DEV void ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// D = A(16x32 e4m3, row) * B(32x8 e4m3, col) + D, fp32 accumulate
DEV void mma8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// D = A(16x16 f16, row) * B(16x8 f16, col) + D, fp32 accumulate
DEV void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// bytes 0,1 (lo) or 2,3 (hi) of r: two e4m3 -> f16x2 (low byte -> low half); exact
DEV uint32_t cvt_lo(uint32_t r) {
  uint32_t d;
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(d) : "r"(r));
  return d;
}
DEV uint32_t cvt_hi(uint32_t r) {
  uint32_t d;
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(r));
  return d;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEV float lds_f32(uint32_t a) {  // a volatile shared load: nothing that depends on it moves above an earlier barrier
  float v;
  asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory");
  return v;
}
// two floats -> two e4m3 (RN, satfinite): lo -> byte 0, hi -> byte 1
DEV uint32_t e4m3x2(float lo, float hi) {
  return static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}
DEV uint32_t pack4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
DEV void bf16x8(const uint4& r, float (&x)[8]) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
DEV float sumx8(float v) {  // sum over the 8 lanes of an aligned 8-lane group
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}
// swizzled offset of 16-byte chunk c of key row `slot` in a [slots][128 B] tile
DEV uint32_t swz(int slot, int c) { return slot * ROWB + ((c ^ (slot & 7)) << 4); }

DEV uint32_t h2u(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEV float2 u2f(uint32_t u) { return __half22float2(*reinterpret_cast<__half2*>(&u)); }

DEV void movtrans(uint32_t& d, uint32_t a) {  // 8x8 b16 matrix fragment -> its transpose
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) {  // this CTA's smem address -> the same offset in CTA `rank` of the cluster
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
DEV void st_cluster_v2(uint32_t a, uint32_t x, uint32_t y) {
  asm volatile("st.shared::cluster.v2.b32 [%0], {%1, %2};\n" ::"r"(a), "r"(x), "r"(y) : "memory");
}
DEV void st_cluster_v4f(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
// no memory-ordering guarantee of its own (no MEMBAR): the caller's mbarrier inits carry their own fence.mbarrier_init.release.cluster
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
DEV void mbar_arrive_remote(uint32_t cluster_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" ::"r"(cluster_bar) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra LAB_WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}

// ---- wgmma (TB = 8 verify kernel): K-major operands with the 128-byte swizzle (16-B chunk c of row r at c ^ (r & 7))
DEV uint64_t wdesc(uint32_t saddr) {  // SBO = 1024 B (8 rows x 128 B); LBO unused for swizzled K-major
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// S (+)= A(desc) * B(desc)^T: m64n128k32, e4m3 x e4m3 -> f32 (q and the cached keys straight from smem)
DEV void wg_qk128(float (&d)[64], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
    " %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(a), "l"(b), "r"(acc));
}
// S (+)= A(desc) * B(desc)^T: m64n32k32 e4m3 (the block's new tokens)
DEV void wg_qk32(float (&d)[16], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "l"(a), "l"(b), "r"(acc));
}
// S (+)= A(desc) * B(desc)^T: m64n64k32 e4m3 (a half tile: 64 keys)
DEV void wg_qk64(float (&d)[32], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(a), "l"(b), "r"(acc));
}
// O += P(regs, f16) * B(desc): m64n64k16
DEV void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
}
DEV void mbar_init_tx(uint32_t bar, uint32_t tx) {  // one local arrival carrying the expected incoming bytes
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
DEV void bulk_to_cluster(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {  // local smem -> peer smem
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_commit_wait_read() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
// ATT-058: 8 / 16 B into a peer CTA's shared memory, complete_tx on the peer's barrier (the FX sfw tail's row exchange)
DEV void st_async_v2(uint32_t a, float x, float y, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
DEV void st_async_v4(uint32_t a, float4 v, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar) : "memory");
}

// One CTA per (request, KV-head pair, block token, window split); the nsplit CTAs of a (request, pair, token) form a
// thread-block cluster whose last CTA (the one that also attends the block's new tokens) merges the partials that the
// others write into its shared memory (DSMEM), then runs the epilogue.
// LC / NSC > 0: q_len and the split count compiled in; FXC: HQ 16, HKV 2, page 1 and the 2048 window compiled in (ATT-005
// fixed-geometry instances; the all-zero instance is the generic kernel).
template <int LC, int NSC, int FXC>
__global__ void __launch_bounds__(NT, 1)
sf1_kernel(const __nv_bfloat16* __restrict__ qkv, int row_stride, const int* __restrict__ seq_lens,
           const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
           uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k_scale_p,
           const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out,
           int L_a, int HQ_a, int HKV_a, int page_log2_a, int W_a, int nsplit_a, float qk_log2) {
  constexpr bool FX = FXC != 0;
  const int L = LC ? LC : L_a;
  const int nsplit = NSC ? NSC : nsplit_a;
  const int HQ = FX ? 16 : HQ_a, HKV = FX ? 2 : HKV_a, page_log2 = FX ? 0 : page_log2_a, W = FX ? 2048 : W_a;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sRing = smem;                                   // [NST][K | V][TK][128] fp8, chunk-swizzled
  uint8_t* sNew = sRing + NST * 2 * TK * ROWB;             // [K | V][NEWK][128]: the block's new keys / values
  uint8_t* sQ = sNew + 2 * NEWK * ROWB;                    // [2][8][64] f16 q, dims permuted per k16 step
  int* sPT = reinterpret_cast<int*>(sQ + 2 * 8 * 128);     // [MAXPT] page-table entries of this split
  float2* sRope = reinterpret_cast<float2*>(sPT + MAXPT);  // [8][32] (cos, sin)
  uint8_t* sGate = reinterpret_cast<uint8_t*>(sRope + 8 * 32);  // [16][64] bf16 gate of this token (leader)
  uint64_t* sBar = reinterpret_cast<uint64_t*>(sGate + 16 * 64 * 2);
  float* sInO = reinterpret_cast<float*>(sBar + 2);        // [nsplit][16][64] O / l in fp32 (leader's inbox)
  float2* sInML = reinterpret_cast<float2*>(sInO + nsplit * 16 * 64);  // [nsplit][16] (m, l)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int npair = HKV >> 1;
  const int split = blockIdx.x % nsplit;
  const int unit = blockIdx.x / nsplit;  // (b * npair + pair) * L + j0
  const int j0 = unit % L;
  const int pair = (unit / L) % npair;
  const int b = unit / (L * npair);
  const int kvrb = HKV * 64;
  const bool leader = split == nsplit - 1;
  const size_t tok = static_cast<size_t>(b * L + j0);
  const uint32_t bar = s2u(sBar);
  if (leader && tid == 0 && nsplit > 1) mbar_init(bar, nsplit - 1);
  cluster_arrive_relaxed();  // the mbarrier init above has its own release fence; waited for before any remote access

  // ---- 1. loads that do not depend on seq_lens (everything is cold in DRAM: issue it all up front)
  const int seq = __ldg(seq_lens + b);
  const float kscale = __ldg(k_scale_p), vscale = __ldg(v_scale_p);
  const float ifq = (tid < 32 * L) ? __ldg(inv_freq + (tid & 31)) : 0.f;
  uint4 qraw = make_uint4(0, 0, 0, 0);
  if (tid < 128) qraw = __ldg(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (pair * 16 + (tid >> 3)) * 64 + (tid & 7) * 8));
  const bool isv = tid >= 128;
  const int kj = (tid & 127) >> 4, kh = (tid >> 3) & 1, kc8 = tid & 7;
  const bool kvtask = leader && ((tid & 127) < 16 * L);
  uint4 kvraw = make_uint4(0, 0, 0, 0);
  int64_t newloc = 0;
  if (kvtask) {
    kvraw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + kj) * row_stride +
                                                 (HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));
    newloc = __ldg(cache_loc + b * L + kj);
  }
  if (leader && tid < 128)  // the gate (2 KB) straight into smem, its own cp.async group
    cp16(s2u(sGate) + tid * 16, qkv + tok * row_stride + (HQ + 2 * HKV) * 64 + pair * 16 * 64 + tid * 8, 16);
  cp_commit();

  // ---- 2. this split's keys: positions [lo + kbeg, lo + kbeg + nkeys) of the union window [seq - C, seq)
  const int C = min(seq, W - 1);
  const int lo = seq - C;
  const int chunk = (C + nsplit - 1) / nsplit;
  const int kbeg = split * chunk;
  const int nkeys = max(0, min(chunk, C - kbeg));
  const int ntiles = (nkeys + TK - 1) / TK;
  {
    const int* ptb = page_table + (size_t)b * pt_stride;
    // a split holds at most ceil((W - 1) / nsplit) keys: with the split count known, fewer page-table slots per thread
    constexpr int KPT = (FX && NSC > 0) ? (((2047 + NSC - 1) / NSC + NT - 1) / NT) : 8;
    int v[KPT];
#pragma unroll
    for (int k = 0; k < KPT; ++k) {
      const int key = tid + NT * k;
      v[k] = (key < nkeys) ? __ldg(ptb + ((lo + kbeg + key) >> page_log2)) : 0;
    }
#pragma unroll
    for (int k = 0; k < KPT; ++k)
      if (tid + NT * k < nkeys) sPT[tid + NT * k] = v[k];
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {  // zero the unused new-token slots (finite V for P = 0): 2 * (NEWK - L) * 8 <= 496 < 2 NT
    const int x = tid + NT * k;
    if (x < 2 * (NEWK - L) * 8) {
      const int reg = x / ((NEWK - L) * 8), r = x % ((NEWK - L) * 8);
      *reinterpret_cast<uint4*>(sNew + reg * NEWK * ROWB + L * ROWB + r * 16) = make_uint4(0, 0, 0, 0);
    }
  }
  if (tid < 32 * L) {
    const float ang = __fmul_rn(static_cast<float>(seq + (tid >> 5)), ifq);
    float sn, cs;
    rope_sincos(ang, &sn, &cs);
    sRope[tid] = make_float2(cs, sn);
  }
  __syncthreads();

  // ---- 3. the ring: tiles 0 and 1 in flight now, tile t + 2 after tile t is consumed
  const int lc = tid & 7, lk = tid >> 3;
  const int pmask = (1 << page_log2) - 1;
  auto issue = [&](int t, int stage) {
    const uint32_t sK = s2u(sRing + stage * 2 * TK * ROWB), sV = sK + TK * ROWB;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int slot = lk + 32 * i, key = t * TK + slot;
      const bool v = key < nkeys;
      const int64_t row = v ? ((static_cast<int64_t>(sPT[key]) << page_log2) | ((lo + kbeg + key) & pmask)) : 0;
      const size_t go = static_cast<size_t>(row) * kvrb + pair * 128 + lc * 16;
      const uint32_t so = swz(slot, lc);
      cp16(sK + so, kc + go, v ? 16 : 0);
      cp16(sV + so, vc + go, v ? 16 : 0);
    }
  };
#pragma unroll 1
  for (int t = 0; t < NST; ++t) {
    if (t < ntiles) issue(t, t);
    cp_commit();
  }

  // ---- 4. prologue: q (RMSNorm, RoPE) in f16 and the block's new K / V (leader: stored to the cache and to smem)
  if (tid < 128) {
    const int hl = tid >> 3, c8 = tid & 7;
    float x[8];
    bf16x8(qraw, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    const float r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
    uint32_t w[4];
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      const float2 cs = sRope[j0 * 32 + c8 * 4 + pi];
      const float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
      w[pi] = h2u(ev * cs.x - od * cs.y, ev * cs.y + od * cs.x);
    }
    const int row = hl & 7, c = c8 >> 1, ho = (c8 & 1) * 8;  // row = q head within its KV head
    uint8_t* qrow = sQ + ((hl >> 3) * 8 + row) * 128;
    *reinterpret_cast<uint2*>(qrow + (((2 * c) ^ row) << 4) + ho) = make_uint2(w[0], w[2]);
    *reinterpret_cast<uint2*>(qrow + (((2 * c + 1) ^ row) << 4) + ho) = make_uint2(w[1], w[3]);
  }
  if (leader) {
    float x[8];
    bf16x8(kvraw, x);
    float r = 1.f;
    if (!isv) {
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
    }
    const float inv = 1.f / (isv ? vscale : kscale);
    const int jr = min(kj, L - 1);
    uint32_t w[2];
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
      if (!isv) {
        const float2 cs = sRope[jr * 32 + kc8 * 4 + pi];
        const float e2 = ev * cs.x - od * cs.y;
        od = ev * cs.y + od * cs.x;
        ev = e2;
      }
      const uint32_t pr = e4m3x2(ev * inv, od * inv);
      if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
    }
    if (kvtask) {
      if (j0 == 0) {  // one CTA per (request, pair) writes the cache
        uint8_t* gdst = (isv ? vc : kc) + static_cast<size_t>(newloc) * kvrb + (pair * 2 + kh) * 64 + kc8 * 8;
        *reinterpret_cast<uint2*>(gdst) = make_uint2(w[0], w[1]);
      }
      uint8_t* sdst = sNew + (isv ? NEWK * ROWB : 0) + swz(kj, kh * 4 + (kc8 >> 1)) + (kc8 & 1) * 8;
      *reinterpret_cast<uint2*>(sdst) = make_uint2(w[0], w[1]);
    }
  }
  __syncthreads();

  // ---- 5. attention, transposed: S^T = K Q^T (m16 = keys, n8 = the 8 q heads of KV head h), O^T += V^T P^T
  const int h = warp >> 2, ks = warp & 3;  // 4 warps per KV head split each tile's keys
  const int g = lane >> 2, t4 = lane & 3;
  const float qs = qk_log2 * kscale;
  uint32_t qb[4][2];
#pragma unroll
  for (int c2 = 0; c2 < 2; ++c2) {
    uint32_t r[4];
    ldsm4(s2u(sQ + (h * 8 + (lane & 7)) * 128 + (((4 * c2 + (lane >> 3)) ^ (lane & 7)) << 4)), r);
    qb[2 * c2][0] = r[0];
    qb[2 * c2][1] = r[1];
    qb[2 * c2 + 1][0] = r[2];
    qb[2 * c2 + 1][1] = r[3];
  }
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads 2*t4, 2*t4+1
  float o[4][4];  // O^T per 16-dim block c: (dim 16c+2g | 16c+2g+1) x (head 2t4 | 2t4+1)
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[c][e] = 0.f;
  const int lim = seq + j0 - W + 1;

  const int nvt = ntiles + (leader ? 1 : 0);  // the block's new tokens are one extra 32-key "tile"
#pragma unroll 1
  for (int t = 0; t < nvt; ++t) {
    const bool cached = t < ntiles;
    uint32_t sK, sV;
    int nvalid, kpos0;
    if (cached) {
      cp_wait<NST - 1>();
      __syncthreads();
      sK = s2u(sRing + (t % NST) * 2 * TK * ROWB);
      sV = sK + TK * ROWB;
      nvalid = min(TK, nkeys - t * TK);
      kpos0 = lo + kbeg + t * TK;
    } else {
      sK = s2u(sNew);
      sV = sK + NEWK * ROWB;
      nvalid = L;
      kpos0 = 0;
    }
    const int ng = (nvalid + 31) >> 5;
#pragma unroll 1
    for (int gi = ks; gi < ng; gi += 4) {
      const int slot0 = gi * 32;
      float st[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int e = 0; e < 4; ++e) st[mi][e] = 0.f;
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          uint32_t r[4];  // (keys 0-7 | 8-15) x (chunk 2c2 | 2c2+1) of head h
          ldsm4(sK + swz(slot0 + 16 * mi + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * c2 + (lane >> 4)), r);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const uint32_t a[4] = {cvt_lo(r[2 * q]), cvt_lo(r[2 * q + 1]), cvt_hi(r[2 * q]), cvt_hi(r[2 * q + 1])};
            mma16(st[mi], a, qb[2 * c2 + q][0], qb[2 * c2 + q][1]);
          }
        }
      }
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int slot = slot0 + 16 * mi + g + 8 * (e >> 1);
          const bool ok = cached ? (slot < nvalid && kpos0 + slot >= lim) : (slot < nvalid && slot <= j0);
          st[mi][e] = ok ? st[mi][e] * qs : -INFINITY;
          if (e & 1) mx1 = fmaxf(mx1, st[mi][e]); else mx0 = fmaxf(mx0, st[mi][e]);
        }
#pragma unroll
      for (int off = 4; off < 32; off <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
      }
      const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
      const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
      m0 = n0;
      m1 = n1;
      float p[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        p[mi][0] = ex2(st[mi][0] - n0);
        p[mi][1] = ex2(st[mi][1] - n1);
        p[mi][2] = ex2(st[mi][2] - n0);
        p[mi][3] = ex2(st[mi][3] - n1);
      }
      l0 = l0 * a0 + (p[0][0] + p[0][2] + p[1][0] + p[1][2]);
      l1 = l1 * a1 + (p[0][1] + p[0][3] + p[1][1] + p[1][3]);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        o[c][0] *= a0;
        o[c][1] *= a1;
        o[c][2] *= a0;
        o[c][3] *= a1;
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {  // keys slot0 + 16kk .. +15
        uint32_t pb0, pb1;  // P^T B fragments: (keys 2t4, 2t4+1 | +8) x head g
        movtrans(pb0, h2u(p[kk][0], p[kk][1]));
        movtrans(pb1, h2u(p[kk][2], p[kk][3]));
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          uint32_t v[4];  // (keys 0-7 | 8-15) x (chunk 2cp | 2cp+1), transposed b16 = (key, dim pair)
          ldsm4t(sV + swz(slot0 + 16 * kk + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * cp + (lane >> 4)), v);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const uint32_t x0 = cvt_lo(v[2 * q]), y0 = cvt_hi(v[2 * q]);          // keys k, k+1 at dims d, d+1
            const uint32_t x1 = cvt_lo(v[2 * q + 1]), y1 = cvt_hi(v[2 * q + 1]);  // keys k+8, k+9
            const uint32_t a[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410),
                                   prmt(x1, y1, 0x7632)};
            mma16(o[2 * cp + q], a, pb0, pb1);
          }
        }
      }
    }
    if (cached) {
      __syncthreads();
      if (t + NST < ntiles) issue(t + NST, t % NST);
      cp_commit();
    }
  }

  // ---- 6. this CTA's partial: merge the 4 key-slice warps per KV head in smem, then O / l (fp32) and (m, l) per row
#pragma unroll
  for (int off = 4; off < 32; off <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, off);
    l1 += __shfl_xor_sync(0xffffffffu, l1, off);
  }
  float* scO = reinterpret_cast<float*>(sRing);  // [8 warps][8 heads][64]
  float* scM = scO + 8 * 8 * 64;                  // [8 warps][8 heads]
  float* scL = scM + 64;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float2*>(scO + (warp * 8 + 2 * t4) * 64 + 16 * c + 2 * g) = make_float2(o[c][0], o[c][2]);
    *reinterpret_cast<float2*>(scO + (warp * 8 + 2 * t4 + 1) * 64 + 16 * c + 2 * g) = make_float2(o[c][1], o[c][3]);
  }
  if (g == 0) {
    scM[warp * 8 + 2 * t4] = m0;
    scM[warp * 8 + 2 * t4 + 1] = m1;
    scL[warp * 8 + 2 * t4] = l0;
    scL[warp * 8 + 2 * t4 + 1] = l1;
  }
  __syncthreads();
  const int hh = tid >> 7, gg = (tid >> 4) & 7, d4 = (tid & 15) * 4;
  float M = -1e30f;
#pragma unroll
  for (int k = 0; k < 4; ++k) M = fmaxf(M, scM[(hh * 4 + k) * 8 + gg]);
  float lsum = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int w = (hh * 4 + k) * 8 + gg;
    const float wt = ex2(scM[w] - M);
    lsum += wt * scL[w];
    const float4 v = *reinterpret_cast<const float4*>(scO + w * 64 + d4);
    acc.x += wt * v.x;
    acc.y += wt * v.y;
    acc.z += wt * v.z;
    acc.w += wt * v.w;
  }
  const int pr = hh * 8 + gg;  // q head within the pair
  const float il = lsum > 0.f ? 1.f / lsum : 0.f;
  const float4 ow4 = make_float4(acc.x * il, acc.y * il, acc.z * il, acc.w * il);

  // ---- 7. exchange: the others write into the leader's inbox (DSMEM) and arrive on its barrier
  cluster_wait();
  if (!leader) {
    const uint32_t rank = nsplit - 1;
    st_cluster_v4f(mapa(s2u(sInO + (split * 16 + pr) * 64 + d4), rank), ow4);
    if ((tid & 15) == 0) st_cluster_v2(mapa(s2u(sInML + split * 16 + pr), rank), __float_as_uint(M), __float_as_uint(lsum));
    __syncthreads();
    if (tid == 0) mbar_arrive_remote(mapa(bar, rank));
    return;
  }
  *reinterpret_cast<float4*>(sInO + (split * 16 + pr) * 64 + d4) = ow4;
  if ((tid & 15) == 0) sInML[split * 16 + pr] = make_float2(M, lsum);
  if (nsplit > 1) mbar_wait(bar, 0);
  cp_wait<0>();  // the gate
  __syncthreads();

  // ---- 8. leader: merge the splits, v_scale, RMSNorm x sigmoid(gate) -> bf16
  const int row = tid >> 4, d0 = (tid & 15) * 4;
  float Mx = -1e30f;
  float wsum = 0.f, y[4] = {0.f, 0.f, 0.f, 0.f};
  auto mx_step = [&](int s) { Mx = fmaxf(Mx, sInML[s * 16 + row].x); };
  auto acc_step = [&](int s) {
    const float2 ml = sInML[s * 16 + row];
    const float w = ml.y * ex2(ml.x - Mx);
    const float4 ov = *reinterpret_cast<const float4*>(sInO + (s * 16 + row) * 64 + d0);
    wsum += w;
    y[0] += w * ov.x;
    y[1] += w * ov.y;
    y[2] += w * ov.z;
    y[3] += w * ov.w;
  };
  if constexpr (NSC > 0) {  // fixed split count: unrolled, all the inbox loads in flight together
#pragma unroll
    for (int s = 0; s < NSC; ++s) mx_step(s);
#pragma unroll
    for (int s = 0; s < NSC; ++s) acc_step(s);
  } else {
    for (int s = 0; s < nsplit; ++s) mx_step(s);
    for (int s = 0; s < nsplit; ++s) acc_step(s);
  }
  const float sc = vscale / wsum;
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    y[e] *= sc;
    ss += y[e] * y[e];
  }
#pragma unroll
  for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const uint2 graw = *reinterpret_cast<const uint2*>(sGate + (row * 64 + d0) * 2);
  const float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                       __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
  float z[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) z[e] = y[e] * rn * __frcp_rn(1.f + __expf(-gt[e]));
  __nv_bfloat162 r01 = __floats2bfloat162_rn(z[0], z[1]);
  __nv_bfloat162 r23 = __floats2bfloat162_rn(z[2], z[3]);
  uint2 ow;
  ow.x = *reinterpret_cast<uint32_t*>(&r01);
  ow.y = *reinterpret_cast<uint32_t*>(&r23);
  *reinterpret_cast<uint2*>(out + tok * HQ * 64 + (pair * 16 + row) * 64 + d0) = ow;
}

// O += P(regs, f16) * V(desc): m64n64k16 with V stored key-major f16 (MN-major B, transpose flag)
DEV void wg_pvt(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1) : "memory");
}
DEV void mbar_init_n(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_arrive_local(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_wait_cta(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n LAB_WAITC:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra LAB_WAITC;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
// the barrier's phase completes once all of this thread's earlier cp.async copies have landed
DEV void cpa_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void cvt4(uint32_t w, uint32_t& o0, uint32_t& o1) {  // 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> o0; 2,3 -> o1)
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(o0), "=r"(o1) : "r"(w));
}

// ---- AD-116: the packed-half sfw consumer (AD-114 / AD-112 / AD-109's form): f16 QK^T accumulators, packed shift / exp / max, the
// row sums from a ones column of the f16 PV
// S (+)= A(desc) * B(desc)^T with f16 accumulators: m64n128k32 / m64n64k32 / m64n32k32, e4m3 x e4m3 -> f16x2 registers
DEV void a116_qk128(uint32_t (&d)[32], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "l"(a), "l"(b), "r"(acc));
}
DEV void a116_qk64(uint32_t (&d)[16], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "l"(a), "l"(b), "r"(acc));
}
DEV void a116_qk32(uint32_t (&d)[8], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7])
    : "l"(a), "l"(b), "r"(acc));
}
// O (+)= P(regs, f16) * [V | 1](desc): m64n72k16, V key-major f16 (MN-major B, transpose flag); columns 64..71 = the ones atom, so
// d[32], d[33] (d[34], d[35]) accumulate the thread's first (second) row sum of P in FP32 next to O
DEV void a116_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1) : "memory");
}
// PV descriptor with the ones atom (bits 0..13 start, 16..29 LBO, both in 16 B units; SBO 1024 B and the 128B swizzle in the high
// word): a k-step adds A116_KSTEP to the low word (start +2048 B, LBO -2048 B), so start + LBO stays on the ones region
DEV uint32_t a116_d72(uint32_t saddr, uint32_t ones) { return ((saddr & 0x3FFFF) >> 4) | ((((ones - saddr) >> 4) & 0x3FFF) << 16); }
#define A116_DHI (((uint64_t)((1024u >> 4) | (1u << 30))) << 32)
#define A116_KSTEP 0xFF800080u
DEV uint32_t a116_hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
DEV uint32_t a116_hmax2(uint32_t a, uint32_t b) {  // per-half maximum (-inf halves never win)
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t a116_umax2(uint32_t a, uint32_t b) {  // per-half unsigned maximum (two in a row fuse to one VIMNMX3.U16x2)
  uint32_t d;
  asm("max.u16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t a116_ex2h2(uint32_t x) {
  uint32_t d;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(d) : "r"(x));
  return d;
}
DEV float a116_lo(uint32_t w) {
  float f;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.f32.f16 %0, lo;\n}\n" : "=f"(f) : "r"(w));
  return f;
}
DEV float a116_hi(uint32_t w) {
  float f;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.f32.f16 %0, hi;\n}\n" : "=f"(f) : "r"(w));
  return f;
}
DEV uint32_t a116_h2(float x) {  // (x, x) rounded to f16
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(d) : "f"(x));
  return d;
}
DEV float a116_f16ru(float x) {  // x rounded toward +inf to an f16 value, as an FP32 (-inf stays -inf)
  float r;
  asm("{\n .reg .b16 h;\n cvt.rp.f16.f32 h, %1;\n cvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "f"(x));
  return r;
}
// some half of w is >= 0x7800 (an f16 >= 2^15, +inf or NaN): adding 0x0800 to that half sets its bit 15; the low half carries
// into the high one only when it is >= 0xF800, and then w's own bit 15 is set (AD-109)
DEV bool a116_big(uint32_t w) { return (((w + 0x08000800u) | w) & 0x80008000u) != 0u; }
// the halves of v selected by lo / hi become f16 -inf (a masked key slot)
DEV uint32_t a116_mask(uint32_t v, bool lo, bool hi) {
  return (lo ? 0xFC00u : (v & 0xFFFFu)) | (hi ? 0xFC000000u : (v & 0xFFFF0000u));
}
// the row maxima of a packed score tile (even registers: row g, odd: row g + 8) over the thread's quad, as FP32 (f16 values)
template <int N>
DEV void a116_rowmax(const uint32_t (&v)[N], float& mx0, float& mx1) {
  uint32_t t[N];
#pragma unroll
  for (int i = 0; i < N; ++i) t[i] = v[i];
  // a tree with compile-time strides (even registers with even, odd with odd: every stride is even)
  if constexpr (N >= 32) {
#pragma unroll
    for (int i = 0; i < 16; ++i) t[i] = a116_hmax2(t[i], t[i + 16]);
  }
  if constexpr (N >= 16) {
#pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = a116_hmax2(t[i], t[i + 8]);
  }
  if constexpr (N >= 8) {
#pragma unroll
    for (int i = 0; i < 4; ++i) t[i] = a116_hmax2(t[i], t[i + 4]);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) t[i] = a116_hmax2(t[i], t[i + 2]);
  uint32_t r = a116_hmax2(prmt(t[0], t[1], 0x5410u), prmt(t[0], t[1], 0x7632u));  // (row g, row g + 8)
  r = a116_hmax2(r, __shfl_xor_sync(0xffffffffu, r, 1));
  r = a116_hmax2(r, __shfl_xor_sync(0xffffffffu, r, 2));
  mx0 = a116_lo(r);
  mx1 = a116_hi(r);
}
// P = ex2.approx.f16x2(fma.rn.f16x2(s, f16(qs), -m)) of N packed score registers (the one formula of every P site), and the
// per-half unsigned maximum of the P words
template <int N>
DEV uint32_t a116_exps(const uint32_t (&s)[N], uint32_t (&P)[N], uint32_t sc2, uint32_t nb0, uint32_t nb1) {
#pragma unroll
  for (int i = 0; i < N; ++i) P[i] = a116_ex2h2(a116_hfma2(s[i], sc2, (i & 1) ? nb1 : nb0));
  uint32_t pm0 = a116_umax2(P[0], P[2]), pm1 = a116_umax2(P[1], P[3]);
#pragma unroll
  for (int i = 4; i < N; i += 4) {
    pm0 = a116_umax2(pm0, a116_umax2(P[i], P[i + 2]));
    pm1 = a116_umax2(pm1, a116_umax2(P[i + 1], P[i + 3]));
  }
  return a116_umax2(pm0, pm1);
}

// AD-116: the PV at N = 64 into the 36 accumulators (the ones columns untouched): the tail half (whose sums are added in FP32) and
// the v1n oracle (no sums anywhere: l = 0, invalid outputs)
DEV void a116_pv64(float (&d)[36], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1) : "memory");
}
// TB = 8 verify kernel, warp-specialized (after ATT-001's att_verws): warpgroup 0 = producer (cp.async of each tile's
// whole K / V rows into a ring of SW stages, completion per stage on a "full" mbarrier), warpgroups 1, 2 = consumers
// for the pair's two KV heads (QK in FP8 on wgmma straight from the stage, the head's V converted by its own
// warpgroup to f16 key-major, PV in f16 on wgmma, online softmax), released stage by stage on "empty" mbarriers: no
// CTA-wide barrier in the tile loop. One CTA per (request, KV-head pair, window split), all 8 block tokens; the NS
// CTAs of a (request, pair) form a cluster and merge their partials all-to-all over DSMEM (CTA k: rows k*RB..).
constexpr int SW = 3;       // ring stages (32 KB each)
constexpr int PTW = 2048;   // page-table entries per CTA (a whole window when one CTA takes it)
// AD-116: the ones region's offset from the 1 KB-aligned smem base: the end of the champion's layout (sQs + 16 B = 217856 B)
// rounded up to 1 KB
constexpr uint32_t A116_ONES = ((SW * 2 * TK * ROWB + 2 * 2 * TK * 128 + 64 * 128 + 2 * NEWK * ROWB + PTW * 4 + 8 * 32 * 8 +
                                 64 * 128 + 72 * 64 * 4 + 80 * 8 + 8 * (2 + 3 * 4) + 16) + 1023) & ~1023u;
static_assert(A116_ONES == 218112, "AD-116: the ones region sits past the champion's smem layout");
// FXC (ATT-005 fixed-geometry instance): HQ 16, HKV 2, page 1 and the 2048 window compiled in, fewer page-table slots per thread, the
// mbarrier inits and the cluster arrive issued after the first loads; FXC == 0 is the generic kernel.
// V2: 4-stage ring + one f16 V tile per warpgroup (same 160 KB as 3 stages + two V tiles), the split last tile
// (early + tail halves) and the producer's copy throttle; chosen for 1-3 splits (the 4-6 split instances lose ~1.5 us with it)
// PADL (ATT-034): q_len Lr_a in 2..7 on the 8-token kernel. The block is padded to 8 token slots: q, new K / V and gate of a token
// >= Lr read nothing (zero rows: the slots attend nothing real, and the causal mask keeps the real tokens off them), the new K / V
// rows of tokens >= Lr are not stored to the cache, and their output rows are not written. Tokens are addressed b * Lr + j.
template <int NS, int FXC = 0, bool V2 = false, bool PADL = false>
__global__ void __launch_bounds__(384, 1)
sfw_kernel(const __nv_bfloat16* __restrict__ qkv, int row_stride, const int* __restrict__ seq_lens,
           const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
           uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k_scale_p,
           const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out,
           int HQ_a, int HKV_a, int page_log2_a, int W_a, float qk_log2, int Lr_a) {
  static_assert(!(PADL && FXC != 0), "the padded-block instances are generic");
  constexpr int SWk = V2 ? 4 : SW;  // ring stages of this instance
  constexpr bool FX = FXC != 0;
  const int HQ = FX ? 16 : HQ_a, HKV = FX ? 2 : HKV_a, page_log2 = FX ? 0 : page_log2_a, W = FX ? 2048 : W_a;
  // one CTA per (request, KV head, window split): its 64 rows (8 tokens x 8 q heads); RB rows merged per CTA
  constexpr int L = 8, NTW = 384, NR = 64, RB = (NR + NS - 1) / NS;
  const int Lr = PADL ? Lr_a : L;  // real tokens per request (token b * Lr + j); L = 8 token slots
  constexpr int PTL = FX ? (((2047 + NS - 1) / NS + NTW - 1) / NTW) : ((PTW + NTW - 1) / NTW);  // a split holds <= ceil(2047 / NS) keys
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  uint8_t* sRing = smem;                                       // SWk x [K 16 KB | V 16 KB] fp8
  uint8_t* sVh = sRing + SWk * 2 * TK * ROWB;                   // [2 heads][2 bufs][128 keys][128 B] f16 (later: outbox)
  uint8_t* sQ8 = sVh + (V2 ? 2 : 4) * TK * 128;  // = sRing + 160 KB in both layouts; [64 rows][2 heads x 64] e4m3
  uint8_t* sNew = sQ8 + 64 * 128;                              // [K | V][NEWK][128] fp8: the block's new tokens
  int* sPT = reinterpret_cast<int*>(sNew + 2 * NEWK * ROWB);   // [PTW]
  float2* sRope = reinterpret_cast<float2*>(sPT + PTW);        // [8][32]
  uint8_t* sGate = reinterpret_cast<uint8_t*>(sRope + 8 * 32); // [RB <= 64][128 B]
  float* sInO = reinterpret_cast<float*>(sGate + 64 * 128);    // [NS][RB][64] fp32
  float2* sInML = reinterpret_cast<float2*>(sInO + 72 * 64);   // [NS][RB + 1]
  uint64_t* sBar = reinterpret_cast<uint64_t*>(sInML + 80);    // [0] exchange, [1 + 2 s + half] full, [1 + 2 SWk + s] empty
  float* sQs = reinterpret_cast<float*>(sBar + 14);            // ATT-024: the score scale (after the 14 barriers)
  float* sOutO = reinterpret_cast<float*>(sVh);                // [64][64] fp32 (after the tile loop; warpgroup 1's buffers)
  float2* sOutML = reinterpret_cast<float2*>(sVh + 64 * 256);  // [64 + 8]
  float4* sX = reinterpret_cast<float4*>(V2 ? sRing : sVh + 32768);  // [9][128] warpgroup 2's partials (V2: the ring)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int npair = HKV >> 1;
  const int split = blockIdx.x % NS;
  const int hd = (blockIdx.x / NS) & 1;   // this CTA's KV head of the pair
  const int unit = (blockIdx.x / NS) >> 1;  // b * npair + pair
  const int pair = unit % npair, b = unit / npair;
  const int kvrb = HKV * 64;
  const bool lastsp = split == NS - 1;
  const uint32_t bar = s2u(sBar), barF = bar + 8, barE = bar + 8 + 16 * SWk;  // full: barF + 8 (2 stage + half)
  constexpr int RBM = (RB + 1) & ~1;  // (m, l) entries per block in the copies: an even count (16 B multiples)
  const int nrow = min(RB, NR - split * RB);  // rows of this CTA's block
  const int init_tid = FX ? NTW - 32 : 0;  // ATT-056: FX instances initialize from the last (consumer) warp
  auto init_bars = [&]() {
    if (tid == init_tid) {
      if (NS > 1) mbar_init_tx(bar, (uint32_t)((NS - 1) * (FX ? nrow * 264 : nrow * 256 + ((nrow + 1) & ~1) * 8)));  // ATT-058: FX by st.async
      for (int s = 0; s < SWk; ++s) {
        mbar_init_n(barF + 16 * s, 64);      // stage half 0: producer warps 0-1's cp.async arrivals
        mbar_init_n(barF + 16 * s + 8, 64);  // stage half 1: producer warps 2-3
        mbar_init_n(barE + 8 * s, 8);        // one arrival per consumer warp
      }
      if (V2) mbar_init_n(barF + 8 * 3 * SWk, 64);  // the tail half (rows 64.. of warpgroup 2's last tile): warps 2-3
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  };
  if constexpr (!FX) {
    init_bars();
    cluster_arrive_relaxed();
  } else if (warp == NTW / 32 - 1) {
    // ATT-056 (r52 plan H, the head diet): the mbarrier inits move off the producers' path: the last consumer warp's lane 0 issues
    // them before any load of its own (straight-line SYNCS: per-lane inits compile to a serial waterfall, mbarrier.init takes a
    // uniform address) and arrives on barrier 7, which the producers pass after their page-table loads, under that DRAM trip
    init_bars();
    named_arrive(7, 160);
  }

  // ---- 1. loads that do not depend on seq_lens (ATT-056, FX: only the length and the three scalars here: the length is the first
  // load of every warp; the producers' page-table entries go out the moment it lands, the consumers' rows after them, section 2)
  const int seq = __ldg(seq_lens + b);
  const float kscale = __ldg(k_scale_p), vscale = __ldg(v_scale_p);
  const int ct = tid - 128;  // consumer thread index (>= 0 in warpgroups 1, 2)
  const float ifq = FX ? ((ct >= 0) ? __ldg(inv_freq + (ct & 31)) : 0.f) : ((tid < 256) ? __ldg(inv_freq + (tid & 31)) : 0.f);
  uint4 qraw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {  // q rows: consumer threads, 4 tasks each
    const int task = ct + 256 * k, jt = task >> 7, hl = (task >> 3) & 15, c8 = task & 7;
    qraw[k] = make_uint4(0, 0, 0, 0);
    if constexpr (PADL) {
      if (ct >= 0 && jt < Lr)
        qraw[k] = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * Lr + jt) * row_stride + (pair * 16 + hl) * 64 + c8 * 8));
    } else {
      if (!FX && ct >= 0)
        qraw[k] = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + jt) * row_stride + (pair * 16 + hl) * 64 + c8 * 8));
    }
  }
  const bool isv = ct >= 128;
  const int kj = (ct & 127) >> 4, kh = (ct >> 3) & 1, kc8 = ct & 7;
  const bool kvtask = lastsp && ct >= 0;  // warp-uniform (the K RMSNorm shuffles); stores below for this CTA's head only
  uint4 kvraw = make_uint4(0, 0, 0, 0);
  int64_t newloc = 0;
  if (!FX && kvtask && (!PADL || kj < Lr)) {
    kvraw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * Lr + kj) * row_stride +
                                                 (HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));
    newloc = __ldg(cache_loc + b * Lr + kj);
  }
  if constexpr (FX) {
    // ATT-056: the gate rows go out from the consumers after the page-table loads (section 2); the commit below is then an empty group
    // for the producers, in place of v36's gate-row group, so their copy throttle counts the same groups
  } else {
    for (int x = tid; x < nrow * 8; x += NTW) {  // gate rows of this CTA's row block -> smem
      const int r = x >> 3, c = x & 7, R = split * RB + r;
      const int jt = (R >> 3) & 7, col = (pair * 16 + hd * 8 + (R & 7)) * 64;
      if constexpr (PADL) {  // a token >= Lr: 16 zero bytes, nothing read
        cp16(s2u(sGate) + r * 128 + ((c ^ (R & 7)) << 4), qkv + (size_t)(b * Lr + min(jt, Lr - 1)) * row_stride + (HQ + 2 * HKV) * 64 + col + c * 8,
             jt < Lr ? 16 : 0);
      } else {
        cp16(s2u(sGate) + r * 128 + ((c ^ (R & 7)) << 4), qkv + (size_t)(b * L + jt) * row_stride + (HQ + 2 * HKV) * 64 + col + c * 8, 16);
      }
    }
  }
  cp_commit();
  if constexpr (FX) cluster_arrive_relaxed();  // under the length's DRAM trip (ATT-056: the inits were done by the last warp, above)

  // ---- 2. this split's keys, page-table entries, zero padding, RoPE table
  const int C = min(seq, W - 1);
  const int lo = seq - C;
  const int chunk = (C + NS - 1) / NS;
  const int kbeg = split * chunk;
  const int nkeys = max(0, min(chunk, C - kbeg));
  const int ntiles = (nkeys + TK - 1) / TK;
  const int nst = (ntiles + 1) >> 1;  // ring stages: tile 2t in half 0 (warpgroup 1), tile 2t + 1 in half 1 (warpgroup 2)
  // early tile: every stage fits the ring, warpgroup 2 has the split's last tile and it holds <= 64 keys (verify 16:
  // 683 = 5 x 128 + 43): its copies go first and warpgroup 2 runs it as a half tile ahead of the exp turns, while the
  // first stage is still in flight; then warpgroup 2 has one loop tile fewer than warpgroup 1
  const bool early = nst <= SWk && ntiles >= 2 && (ntiles & 1) == 0 && (V2 || nkeys - (ntiles - 1) * TK <= 64);
  const int nlast = nkeys - (ntiles - 1) * TK;  // keys of the split's last tile (V2 early mode: <= 64 early, the rest at the tail)
  const bool tail = V2 && early && nlast > 64;
  const uint32_t barT = s2u(sBar) + 8 * (1 + 3 * SWk);  // the tail half's full barrier
  int pv[8];  // ATT-042: this lane's page-table entries (fixed-geometry producers)
  if constexpr (FX) {
    // ATT-042 (FXP): no CTA-wide barrier here.  Producers load the page-table entries they will read themselves (page 1: the entry index is
    // the key position; the 4 lanes of a quad share their rows and each loads 2 of the 8 row slots j = c, c + 4 for every stage) and store them
    // to sPT for the later stages; consumers build the RoPE table and the zero padding among themselves behind barrier 6 (the 256
    // consumers; ATT-056: the last one initialized the mbarriers).
    static_assert((((2047 + NS - 1) / NS + TK - 1) / TK + 1) / 2 <= 4, "FXP: at most 4 stages per CTA");
    static_assert(RB * 8 <= 256, "ATT-056: one 16-B gate chunk per consumer thread");
    if (warp < 4) {
      const int phalf = tid >> 6, pr0 = (tid >> 2) & 15, pc = tid & 3;
      // ATT-056: the moment the length is in hand. One base register (this lane's slot 0) and compile-time offsets 2 t TK + 64 jj
      // (immediates, no per-load 64-bit address math); coherent .cg loads, so ptxas keeps them above the bar.arrive below (it sinks
      // .nc loads past it)
      const int kb0 = phalf * TK + pr0 + 16 * pc;
      const int* ptq = page_table + (size_t)b * pt_stride + (lo + kbeg + kb0);
      asm("" : "+l"(ptq));  // one base for the 8 loads (ptxas rebuilds the 64-bit address per predicated load otherwise)
      const int kq = nkeys - kb0;  // key < nkeys <=> offset < kq
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int off = 2 * t * TK + 64 * jj;
          pv[2 * t + jj] = (off < kq) ? __ldcg(ptq + off) : 0;
        }
      named_arrive(8, 384);  // ATT-056: the consumers' first wave goes out after the page-table loads
      named_bar(7, 160);     // ATT-056: the mbarrier inits (the last warp's arrive) before the first cp.async.mbarrier.arrive
      // ATT-056: stage 0 (and warpgroup 2's early tile) straight from the registers, in the head: each lane takes the entries of
      // its row r0 from the quad by shuffles (lane c of the quad holds row slots j = c and c + 4 of every stage); no STS /
      // __syncwarp / LDS and no jump to the far producer loop before the first copy. Same rows, slots, chunks, groups as v36.
      const int qd0 = lane & ~3;
      const size_t hoff = static_cast<size_t>(pair * 128 + hd * 64 + pc * 16);  // this lane's 16-B chunk of the head's 64 B
      const int ch = phalf * 4 + pc;
      if (early && phalf == 1) {  // the early tile (tile 2 nst - 1, rows < 64) first
        const int tt = 2 * nst - 1, nt = nkeys - tt * TK;
        const uint32_t d0 = s2u(sRing + (nst - 1) * 2 * TK * ROWB);
        const int pe = nst >= 4 ? pv[6] : (nst == 3 ? pv[4] : (nst == 2 ? pv[2] : pv[0]));  // stage nst - 1's slots j = c
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int row = pr0 + 16 * j;
          const bool ok = row < nt;
          const int e = __shfl_sync(0xffffffffu, pe, qd0 | j);
          const size_t go = static_cast<size_t>(ok ? static_cast<int64_t>(e) : 0) * kvrb + hoff;
          const uint32_t so = swz(row, ch);
          cp16(d0 + so, kc + go, ok ? 16 : 0);
          cp16(d0 + TK * ROWB + so, vc + go, ok ? 16 : 0);
        }
        cpa_arrive(barF + 16 * (nst - 1) + 8);
      }
      if (nst > 0 && !(early && phalf == 1 && nst == 1)) {  // stage 0: tile phalf (with one stage, warpgroup 2's tile is the early one)
        if (V2 && (NS == 2 || NS == 3) && phalf == 1) __nanosleep(400);  // ATT-022: stage 0's second tile after the first one's loads
        const int nt = min(TK, nkeys - phalf * TK);
        const uint32_t d0 = s2u(sRing);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if constexpr (V2) {  // copy throttle: at most 3 (>= 4 stages) or 4 groups of 4 copies of this thread in flight
            if (!(j & 1)) {
              if (nst >= 4) cp_wait<2>(); else cp_wait<3>();
            }
          }
          const int row = pr0 + 16 * j;
          const bool ok = row < nt;
          const int e = __shfl_sync(0xffffffffu, pv[j >> 2], qd0 | (j & 3));
          const size_t go = static_cast<size_t>(ok ? static_cast<int64_t>(e) : 0) * kvrb + hoff;
          const uint32_t so = swz(row, ch);
          cp16(d0 + so, kc + go, ok ? 16 : 0);
          cp16(d0 + TK * ROWB + so, vc + go, ok ? 16 : 0);
          if constexpr (V2) {
            if (j & 1) cp_commit();
          }
        }
        cpa_arrive(barF + 8 * phalf);
      }
      // this lane's entries -> sPT for stages 1.. and the tail half; after the __syncwarp every lane of the warp sees the warp's entries
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int key = (2 * t + phalf) * TK + pr0 + 16 * (pc + 4 * jj);
          if (key < nkeys) sPT[key] = pv[2 * t + jj];
        }
      __syncwarp();
    } else {
      named_bar(8, 384);  // ATT-056: after the producers' page-table loads
      // consumers: the q rows of this CTA's KV head (2 tasks each: the other head's half of sQ8 is never read), the new K / V rows of
      // its head (last split), the gate rows of its row block (one chunk each): needed by the prologue / the epilogue only
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int task = ct + 256 * k, jt = task >> 6, hl = hd * 8 + ((task >> 3) & 7), c8 = task & 7;
        qraw[k] = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + jt) * row_stride + (pair * 16 + hl) * 64 + c8 * 8));
      }
      if (kvtask && kh == hd) {
        kvraw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + kj) * row_stride +
                                                     (HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));
        newloc = __ldg(cache_loc + b * L + kj);
      }
      if (ct < nrow * 8) {  // gate rows of this CTA's row block -> smem
        const int r = ct >> 3, c = ct & 7, R = split * RB + r;
        const int jt = (R >> 3) & 7, col = (pair * 16 + hd * 8 + (R & 7)) * 64;
        cp16(s2u(sGate) + r * 128 + ((c ^ (R & 7)) << 4), qkv + (size_t)(b * L + jt) * row_stride + (HQ + 2 * HKV) * 64 + col + c * 8, 16);
      }
      cp_commit();
#pragma unroll
      for (int k = 0; k < 2; ++k) {  // zero the unused new-token slots: 384 slots over the 256 consumer threads
        const int x = ct + 256 * k;
        if (x < 2 * (NEWK - L) * 8) {
          const int reg = x / ((NEWK - L) * 8), r = x % ((NEWK - L) * 8);
          *reinterpret_cast<uint4*>(sNew + reg * NEWK * ROWB + L * ROWB + r * 16) = make_uint4(0, 0, 0, 0);
        }
      }
      {
        const float ang = __fmul_rn(static_cast<float>(seq + (ct >> 5)), ifq);  // table slot ct = 32 token + frequency
        float sn, cs;
        rope_sincos(ang, &sn, &cs);
        sRope[ct] = make_float2(cs, sn);
      }
      named_bar(6, 256);  // RoPE table, zero padding and (ATT-056: the last warp's) mbarrier inits are visible
    }
  } else {
    {
      const int* ptb = page_table + (size_t)b * pt_stride;
      int v[PTL];
  #pragma unroll
      for (int k = 0; k < PTL; ++k) {
        const int key = tid + NTW * k;
        v[k] = (key < nkeys) ? __ldg(ptb + ((lo + kbeg + key) >> page_log2)) : 0;
      }
  #pragma unroll
      for (int k = 0; k < PTL; ++k)
        if (tid + NTW * k < nkeys) sPT[tid + NTW * k] = v[k];
    }
    if constexpr (FX) {
      if (tid < 2 * (NEWK - L) * 8) {  // == NTW: one slot per thread
        const int reg = tid / ((NEWK - L) * 8), r = tid % ((NEWK - L) * 8);
        *reinterpret_cast<uint4*>(sNew + reg * NEWK * ROWB + L * ROWB + r * 16) = make_uint4(0, 0, 0, 0);
      }
    } else {
      for (int x = tid; x < 2 * (NEWK - L) * 8; x += NTW) {
        const int reg = x / ((NEWK - L) * 8), r = x % ((NEWK - L) * 8);
        *reinterpret_cast<uint4*>(sNew + reg * NEWK * ROWB + L * ROWB + r * 16) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 256) {
      const float ang = __fmul_rn(static_cast<float>(seq + (tid >> 5)), ifq);
      float sn, cs;
      rope_sincos(ang, &sn, &cs);
      sRope[tid] = make_float2(cs, sn);
    }
    __syncthreads();  // page-table entries, RoPE table, zero padding
  }

  if (warp >= 4) {
  // ---- 3. prologue (consumer warpgroups; the producer is already copying tiles): q (RMSNorm, RoPE, e4m3 before the
  // 5.473 factor) and the block's new K / V (last split)
#pragma unroll
  for (int k = 0; k < (FX ? 2 : 4); ++k) {  // ATT-056 (FX): this CTA's KV head only (hl = 8 hd ..)
    const int task = ct + 256 * k, jt = FX ? task >> 6 : task >> 7, hl = FX ? hd * 8 + ((task >> 3) & 7) : (task >> 3) & 15, c8 = task & 7;
    {
      float x[8];
      bf16x8(qraw[k], x);
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      const float r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
      uint32_t w[2];
#pragma unroll
      for (int pi = 0; pi < 4; ++pi) {
        const float2 cs = sRope[jt * 32 + c8 * 4 + pi];
        const float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
        const uint32_t pr = e4m3x2(ev * cs.x - od * cs.y, ev * cs.y + od * cs.x);
        if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
      }
      const int row = jt * 8 + (hl & 7);
      *reinterpret_cast<uint2*>(sQ8 + swz(row, (hl >> 3) * 4 + (c8 >> 1)) + (c8 & 1) * 8) = make_uint2(w[0], w[1]);
    }
  }
  if (kvtask) {
    float x[8];
    bf16x8(kvraw, x);
    float r = 1.f;
    if (!isv) {
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
    }
    const float inv = 1.f / (isv ? vscale : kscale);
    uint32_t w[2];
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
      if (!isv) {
        const float2 cs = sRope[kj * 32 + kc8 * 4 + pi];
        const float e2 = ev * cs.x - od * cs.y;
        od = ev * cs.y + od * cs.x;
        ev = e2;
      }
      const uint32_t pr = e4m3x2(ev * inv, od * inv);
      if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
    }
    if (kh == hd) {  // this CTA's KV head: the cache row and its new-token slot
      uint8_t* gdst = (isv ? vc : kc) + static_cast<size_t>(newloc) * kvrb + (pair * 2 + kh) * 64 + kc8 * 8;
      if (!PADL || kj < Lr) *reinterpret_cast<uint2*>(gdst) = make_uint2(w[0], w[1]);  // padded tokens are never stored
      uint8_t* sdst = sNew + (isv ? NEWK * ROWB : 0) + swz(kj, kh * 4 + (kc8 >> 1)) + (kc8 & 1) * 8;
      *reinterpret_cast<uint2*>(sdst) = make_uint2(w[0], w[1]);
    }
  }
  if (ct == 0) {
    *sQs = qk_log2 * kscale;  // ATT-024: re-read after each exp-turn barrier (the exp pin below)
    reinterpret_cast<uint32_t*>(sQs)[1] = a116_h2(qk_log2 * kscale);  // AD-116: the packed f16 scale the turn re-reads
  }
  if (ct < 128)  // AD-116: the ones region (2 KB of f16 1.0, 16 B per thread): columns 64..71 of every PV's B operand
    asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" ::"r"(s2u(smem) + A116_ONES + 16u * (uint32_t)ct), "r"(0x3C003C00u)
                 : "memory");
  fence_async_smem();  // q and the new K rows are read by wgmma
  named_bar(3, 256);
  }

  float o[36];  // AD-116: o[32..35] = the PV's ones columns (the FP32 row sums of P)
  float m0 = -60000.f, m1 = -60000.f, l0 = 0.f, l1 = 0.f;  // AD-116: an f16-representable start (-m is a finite f16 bias)
  const int h = (warp >> 2) - 1, wq = warp & 3, g = lane >> 2, t4 = lane & 3;
  if (warp < 4) {
    // ---------------------------------------------------------------------------------------------- producer
    // stage t: rows r0 + 16 i, 16-B chunk ch; chunks 0-3 = tile 2t, 4-7 = tile 2t + 1 (this head's 64 B of each row)
    // warp-uniform halves: warps 0-1 copy half 0 (warpgroup 1's tiles), warps 2-3 half 1 (rows r0 + 16 j, chunk ch)
    const int half = tid >> 6, ch = half * 4 + (tid & 3), r0 = (tid >> 2) & 15;
    const int pmask = (1 << page_log2) - 1;
    // FX (ATT-056): the early tile and stage 0 went out from the head (entries in registers); sPT holds this warp's entries
    if (!FX && early && half == 1) {  // warpgroup 2's early tile (tile 2 nst - 1: stage nst - 1, half 1), rows < 64, first
      const int tt = 2 * nst - 1, nt = nkeys - tt * TK;
      const uint32_t d0 = s2u(sRing + (nst - 1) * 2 * TK * ROWB);
#pragma unroll 2
      for (int j = 0; j < 4; ++j) {
        const int row = r0 + 16 * j, key = tt * TK + row;
        const bool ok = row < nt;
        const int64_t rr = ok ? ((static_cast<int64_t>(sPT[key]) << page_log2) | ((lo + kbeg + key) & pmask)) : 0;
        const size_t go = static_cast<size_t>(rr) * kvrb + pair * 128 + hd * 64 + (ch & 3) * 16;
        const uint32_t so = swz(row, ch);
        cp16(d0 + so, kc + go, ok ? 16 : 0);
        cp16(d0 + TK * ROWB + so, vc + go, ok ? 16 : 0);
      }
      cpa_arrive(barF + 16 * (nst - 1) + 8);
    }
#pragma unroll 1
    for (int t = 0; t < nst; ++t) {
      if (early && half == 1 && t == nst - 1) {  // rows < 64 went first (the early half); V2: rows 64.. now (the tail half)
        if (tail) {
          const int tt = 2 * nst - 1, nt = nkeys - tt * TK;
          const uint32_t d0 = s2u(sRing + (nst - 1) * 2 * TK * ROWB);
#pragma unroll 2
          for (int j = 4; j < 8; ++j) {
            const int row = r0 + 16 * j, key = tt * TK + row;
            const bool ok = row < nt;
            const int64_t rr = ok ? ((static_cast<int64_t>(sPT[key]) << page_log2) | ((lo + kbeg + key) & pmask)) : 0;
            const size_t go = static_cast<size_t>(rr) * kvrb + pair * 128 + hd * 64 + (ch & 3) * 16;
            const uint32_t so = swz(row, ch);
            cp16(d0 + so, kc + go, ok ? 16 : 0);
            cp16(d0 + TK * ROWB + so, vc + go, ok ? 16 : 0);
          }
          cpa_arrive(barT);
        }
        break;
      }
      if (FX && t == 0) continue;  // ATT-056: stage 0 went out from the head
      const int stg = t % SWk;
      if (t >= SWk) mbar_wait_cta(barE + 8 * stg, ((t / SWk) & 1) ^ 1);
      else if (t > 0) __nanosleep(250);  // first fill: each stage's loads ~250 ns after the previous one's
      else if (V2 && (NS == 2 || NS == 3) && half == 1) __nanosleep(400);  // ATT-022: stage 0's second tile after the first one's loads
      const int tt = 2 * t + half, nt = min(TK, nkeys - tt * TK);
      const uint32_t d0 = s2u(sRing + stg * 2 * TK * ROWB);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if constexpr (V2) {  // copy throttle: at most 3 (>= 4 stages) or 4 groups of 4 copies of this thread in flight
          if (!(j & 1)) {
            if (nst >= 4) cp_wait<2>(); else cp_wait<3>();
          }
        }
        const int row = r0 + 16 * j, key = tt * TK + row;
        const bool ok = row < nt;
        const int64_t rr = ok ? ((static_cast<int64_t>(sPT[key]) << page_log2) | ((lo + kbeg + key) & pmask)) : 0;
        const size_t go = static_cast<size_t>(rr) * kvrb + pair * 128 + hd * 64 + (ch & 3) * 16;
        const uint32_t so = swz(row, ch);
        cp16(d0 + so, kc + go, ok ? 16 : 0);
        cp16(d0 + TK * ROWB + so, vc + go, ok ? 16 : 0);
        if constexpr (V2) {
          if (j & 1) cp_commit();
        }
      }
      cpa_arrive(barF + 16 * stg + 8 * half);
    }
  } else {
    // ---------------------------------------------------------------------------------------------- consumers
    const int tk0 = 2 * wq, tk1 = 2 * wq + 1;
    const int lim0 = seq + tk0 - W + 1, lim1 = seq + tk1 - W + 1;
    const int limall = seq + 7 - W + 1;  // a tile starting at or after this position is inside every token's window
    const float qs = qk_log2 * kscale;
    const uint32_t qbase = s2u(sQ8) + 64 * hd;  // both warpgroups: this CTA's head
    // this thread's V row (key vt) of head h: 4 x 16 B of the stage's V half -> 8 x 16 B f16 in buffer vb
    const int vt = wq * 32 + lane, vsw = vt & 7;
    const uint32_t vh0 = s2u(sVh + h * (V2 ? 1 : 2) * TK * 128);  // V2: one f16 V tile per warpgroup
#pragma unroll
    for (int k = 0; k < 36; ++k) o[k] = 0.f;
    const uint32_t qs2r = a116_h2(qs);   // AD-116: f16(qs) in both halves (the scale of every P site)
    const float qsh = a116_lo(qs2r);     // ... as an FP32
    const uint32_t ones = s2u(smem) + A116_ONES;  // the 2 KB of f16 1.0 under every PV's columns 64..71
    uint32_t nb0 = a116_h2(-m0), nb1 = nb0;  // -m as f16 pairs, refreshed wherever m moves
    auto vconvert = [&](const uint8_t* vrows, int nrows, int vb, int hf) {  // hf: the 64-B half of each row
      if constexpr (FX && V2 && !PADL && (NS == 2 || NS == 3)) {
      if (vt < nrows) {
        uint32_t w[16];
        const uint32_t src = s2u(vrows) + vt * ROWB;
        uint32_t src_sw = src + (((4 * hf) ^ vsw) << 4);
        asm("" : "+r"(src_sw));
#pragma unroll
        for (int cc = 0; cc < 4; ++cc)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3])
                       : "r"(src_sw ^ (cc << 4)) : "memory");
        const uint32_t dst = vh0 + vb * TK * 128 + vt * 128;
        uint32_t dst_sw = dst + (vsw << 4);
        asm("" : "+r"(dst_sw));
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          uint32_t f[8];
          cvt4(w[4 * cc], f[0], f[1]);
          cvt4(w[4 * cc + 1], f[2], f[3]);
          cvt4(w[4 * cc + 2], f[4], f[5]);
          cvt4(w[4 * cc + 3], f[6], f[7]);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst_sw ^ ((2 * cc) << 4)), "r"(f[0]),
                       "r"(f[1]), "r"(f[2]), "r"(f[3]) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst_sw ^ ((2 * cc + 1) << 4)), "r"(f[4]),
                       "r"(f[5]), "r"(f[6]), "r"(f[7]) : "memory");
        }
      }
      } else {
      if (vt < nrows) {
        uint32_t w[16];
        const uint32_t src = s2u(vrows) + vt * ROWB;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3])
                       : "r"(src + (((4 * hf + cc) ^ vsw) << 4)) : "memory");
        const uint32_t dst = vh0 + vb * TK * 128 + vt * 128;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          uint32_t f[8];
          cvt4(w[4 * cc], f[0], f[1]);
          cvt4(w[4 * cc + 1], f[2], f[3]);
          cvt4(w[4 * cc + 2], f[4], f[5]);
          cvt4(w[4 * cc + 3], f[6], f[7]);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + (((2 * cc) ^ vsw) << 4)), "r"(f[0]),
                       "r"(f[1]), "r"(f[2]), "r"(f[3]) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + (((2 * cc + 1) ^ vsw) << 4)), "r"(f[4]),
                       "r"(f[5]), "r"(f[6]), "r"(f[7]) : "memory");
        }
      }
      }
    };
    uint32_t s[32];  // AD-116: S as f16x2 QK accumulators (register i: FP32-layout elements 2 i, 2 i + 1 = word i of P)
    uint32_t P[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = 0u;
    // AD-116: exact running max over this tile (packed trees) + the ATT-017 margin, rounded up to an f16 value; the rescale
    // factors for O and its sum columns
    auto rowmax = [&](float& a0, float& a1) {
      float mx0, mx1;
      a116_rowmax(s, mx0, mx1);
      const float n0 = fmaxf(m0, a116_f16ru(fmaf(mx0, qsh, 6.0f))), n1 = fmaxf(m1, a116_f16ru(fmaf(mx1, qsh, 6.0f)));
      a0 = ex2(m0 - n0);
      a1 = ex2(m1 - n1);
      m0 = n0;
      m1 = n1;
      nb0 = a116_h2(-m0);
      nb1 = a116_h2(-m1);
    };

    // the block's new tokens first (last split; under the first stage's DRAM latency): 32 slots (L valid) from sNew,
    // V in f16 buffer 1 (the cached tiles start in buffer 0)
    if (lastsp && h == 0) {  // warpgroup 1 only: the same rows as warpgroup 2's
      uint32_t s2[8];  // AD-116: f16 accumulators
#pragma unroll
      for (int i = 0; i < 8; ++i) s2[i] = 0u;
      const uint32_t kbase = s2u(sNew) + 64 * hd;
      wg_fence();
      a116_qk32(s2, wdesc(qbase), wdesc(kbase), 0);
      a116_qk32(s2, wdesc(qbase + 32), wdesc(kbase + 32), 1);
      wg_commit();
      vconvert(sNew + NEWK * ROWB, NEWK, V2 ? 0 : 1, hd);
      wg_wait0();
#pragma unroll
      for (int j = 0; j < 4; ++j) {  // AD-116: register 2 j (row g) / 2 j + 1 (row g + 8), halves = slots 8 j + 2 t4, + 1
        const int slot = 8 * j + 2 * t4;
        s2[2 * j] = a116_mask(s2[2 * j], !(slot < L && slot <= tk0), !(slot + 1 < L && slot + 1 <= tk0));
        s2[2 * j + 1] = a116_mask(s2[2 * j + 1], !(slot < L && slot <= tk1), !(slot + 1 < L && slot + 1 <= tk1));
      }
      float mx0, mx1;
      a116_rowmax(s2, mx0, mx1);
      m0 = a116_f16ru(mx0 * qsh);  // every row sees at least its own token
      m1 = a116_f16ru(mx1 * qsh);
      nb0 = a116_h2(-m0);
      nb1 = a116_h2(-m1);
      uint32_t pa[8];
      (void)a116_exps(s2, pa, qs2r, nb0, nb1);  // the sums ride in the PV's ones columns
      fence_async_smem();  // the f16 V rows -> wgmma
      named_bar(1 + h, 128);
      const uint32_t pv = vh0 + (V2 ? 0 : TK * 128);
      const uint32_t dlo = a116_d72(pv, ones);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
        a116_pv72(o, a, A116_DHI | (dlo + kk * A116_KSTEP));
      }
      wg_commit();
      wg_wait0();
    }

    // the cached tiles. The two consumer warpgroups take turns on their exps (named barriers 4 + h; after ATT-001's
    // v28), so one warpgroup's MUFU phase runs under the other's wgmma / V-convert work; warpgroup 1 pre-arrives once
    // and skips its last arrive. Past the first tile the exps run speculatively against the running max (no max tree
    // ahead of the MUFU work); a row partial sum above 60000 anywhere in the warp (some P could leave f16's range)
    // makes the warp take the exact max and redo them (after ATT-001's v35). ATT-017: the exact max carries a +6 margin.
    int vb = 0;
    if (early && h == 1) {  // warpgroup 2's early tile (the split's last, <= 64 keys): a half tile, exact max, no turn
      const int stg = nst - 1;
      mbar_wait_cta(barF + 16 * stg + 8, 0);
      fence_async_smem();  // the stage's cp.async data -> wgmma
      const uint8_t* src8 = sRing + stg * 2 * TK * ROWB;
      const int tt = 2 * stg + 1;
      const int nvalid = nkeys - tt * TK;
      const int kpos0 = lo + kbeg + tt * TK;
      uint32_t sx[16];  // AD-116: f16 accumulators
#pragma unroll
      for (int k = 0; k < 16; ++k) sx[k] = 0u;
      wg_fence();
      a116_qk64(sx, wdesc(qbase), wdesc(s2u(src8) + 64), 0);
      a116_qk64(sx, wdesc(qbase + 32), wdesc(s2u(src8) + 64 + 32), 1);
      wg_commit();
      vconvert(src8 + TK * ROWB, 64, vb, 1);
      wg_wait0();
      __syncwarp();
      if (lane == 0) mbar_arrive_local(barE + 8 * stg);
      if constexpr (FX) {
        if (nvalid < 64) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {  // AD-116: register 2 j (row g) / 2 j + 1 (row g + 8), halves = slots 8 j + 2 t4, + 1
            const int c = 8 * j + 2 * t4;
            sx[2 * j] = a116_mask(sx[2 * j], c >= nvalid, c + 1 >= nvalid);
            sx[2 * j + 1] = a116_mask(sx[2 * j + 1], c >= nvalid, c + 1 >= nvalid);
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c = 8 * j + 2 * t4;
          sx[2 * j] = a116_mask(sx[2 * j], !(c < nvalid && kpos0 + c >= lim0), !(c + 1 < nvalid && kpos0 + c + 1 >= lim0));
          sx[2 * j + 1] = a116_mask(sx[2 * j + 1], !(c < nvalid && kpos0 + c >= lim1), !(c + 1 < nvalid && kpos0 + c + 1 >= lim1));
        }
      }
      float mx0, mx1;
      a116_rowmax(sx, mx0, mx1);
      m0 = fmaxf(m0, a116_f16ru(fmaf(mx0, qsh, 6.0f)));  // the split's newest keys: finite max; v2: the +6 margin
      m1 = fmaxf(m1, a116_f16ru(fmaf(mx1, qsh, 6.0f)));
      nb0 = a116_h2(-m0);
      nb1 = a116_h2(-m1);
      uint32_t px[16];
      (void)a116_exps(sx, px, qs2r, nb0, nb1);  // O and its sum columns are still zero
      fence_async_smem();  // this thread's f16 V row -> wgmma
      named_bar(2, 128);   // warpgroup 2's V rows are written
      const uint32_t pv = vh0 + vb * TK * 128;
      const uint32_t dlo = a116_d72(pv, ones);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t a[4] = {px[4 * kk], px[4 * kk + 1], px[4 * kk + 2], px[4 * kk + 3]};
        a116_pv72(o, a, A116_DHI | (dlo + kk * A116_KSTEP));
      }
      wg_commit();
      wg_wait0();
      if constexpr (!V2) vb ^= 1;
    }
    const int nloop = (early && h == 1) ? nst - 1 : nst;  // warpgroup 2's tiles 1, 3, .. (its early tile is done)
    const bool arr_last = (h == 0) != early;  // whether this warpgroup's last loop turn hands over to the other
    if (nst > 0 && h == 1) named_arrive(4, 256);  // warpgroup 0 takes the first exp turn
#pragma unroll 1
    for (int t = 0; t < nloop; ++t) {  // this warpgroup's tile 2t + h (half h of stage t; may be empty: all masked)
      const int stg = t % SWk;
      mbar_wait_cta(barF + 16 * stg + 8 * h, (t / SWk) & 1);
      fence_async_smem();  // the stage's cp.async data -> wgmma
      const uint8_t* src8 = sRing + stg * 2 * TK * ROWB;
      const uint32_t kbase = s2u(src8) + 64 * h;
      const int tt = 2 * t + h;
      const int nvalid = min(TK, nkeys - tt * TK);
      const int kpos0 = lo + kbeg + tt * TK;
      wg_fence();
      a116_qk128(s, wdesc(qbase), wdesc(kbase), 0);
      a116_qk128(s, wdesc(qbase + 32), wdesc(kbase + 32), 1);
      wg_commit();
      vconvert(src8 + TK * ROWB, TK, vb, h);
      wg_wait0();
      __syncwarp();
      if (lane == 0) mbar_arrive_local(barE + 8 * stg);  // this warp is done with the stage (K read, V copied)
      if (nvalid < TK) {  // partial (or empty) tile: the slots past the split's keys (AD-116: f16 -inf halves)
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int c = 8 * j + 2 * t4;
          s[2 * j] = a116_mask(s[2 * j], c >= nvalid, c + 1 >= nvalid);
          s[2 * j + 1] = a116_mask(s[2 * j + 1], c >= nvalid, c + 1 >= nvalid);
        }
      }
      if (kpos0 < limall) {  // window edge: keys start at lo >= seq - W + 1, so only slots 0..6 can precede a window
        const int c = kpos0 + 2 * t4;
        s[0] = a116_mask(s[0], c < lim0, c + 1 < lim0);
        s[1] = a116_mask(s[1], c < lim1, c + 1 < lim1);
      }
      bool exact = t == 0;  // the first cached tile (the last split's comes after its new tokens): exact max
      float a0 = 1.f, a1 = 1.f;
      if (exact) rowmax(a0, a1);
      named_bar(4 + h, 256);  // this warpgroup's exp turn
      // ATT-024: the scale re-read from shared memory pins the exps below the turn barrier (with the register copy ptxas
      // hoists all 64 above it and the turns stop ordering the two warpgroups' MUFU phases); AD-116: f16(qs) in both halves
      uint32_t qsv;
      asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(qsv) : "r"(s2u(sQs) + 4u) : "memory");
      uint32_t pmx = a116_exps(s, P, qsv, nb0, nb1);
      // AD-116: every exp of the turn before the hand-over (the P words' maximum is stored before the arrive)
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(s2u(sQs) + 8u), "r"(pmx) : "memory");
      if (t + 1 < nloop || arr_last) named_arrive(5 - h, 256);  // the other warpgroup's turn
      if (!exact && __any_sync(0xffffffffu, a116_big(pmx))) {  // AD-116: some P >= 2^15, inf or NaN: exact max, redo
        exact = true;
        rowmax(a0, a1);
        pmx = a116_exps(s, P, qsv, nb0, nb1);
      }
      if (exact) {
        o[32] *= a0;  // AD-116: the sum columns
        o[33] *= a0;
        o[34] *= a1;
        o[35] *= a1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          o[4 * j] *= a0;
          o[4 * j + 1] *= a0;
          o[4 * j + 2] *= a1;
          o[4 * j + 3] *= a1;
        }
      }
      fence_async_smem();  // this thread's f16 V row -> wgmma
      named_bar(1 + h, 128);  // the warpgroup's whole V tile is written
      const uint32_t pv = vh0 + vb * TK * 128;
      const uint32_t dlo = a116_d72(pv, ones);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t a[4] = {P[4 * kk], P[4 * kk + 1], P[4 * kk + 2], P[4 * kk + 3]};
        a116_pv72(o, a, A116_DHI | (dlo + kk * A116_KSTEP));
      }
      wg_commit();
      wg_wait0();
      if constexpr (!V2) vb ^= 1;
    }
    if (tail && h == 1) {  // the tail half of warpgroup 2's last tile (keys 64..): online update, no turn
      const int stg = nst - 1;
      mbar_wait_cta(barT, 0);
      fence_async_smem();  // the cp.async data -> wgmma
      const uint8_t* src8 = sRing + stg * 2 * TK * ROWB;
      const int tt = 2 * stg + 1;
      const int nvalid = nkeys - tt * TK - 64;
      const int kpos0 = lo + kbeg + tt * TK + 64;
      uint32_t sx[16];  // AD-116: f16 accumulators
#pragma unroll
      for (int k = 0; k < 16; ++k) sx[k] = 0u;
      wg_fence();
      a116_qk64(sx, wdesc(qbase), wdesc(s2u(src8) + 64 + 64 * ROWB), 0);
      a116_qk64(sx, wdesc(qbase + 32), wdesc(s2u(src8) + 64 + 32 + 64 * ROWB), 1);
      wg_commit();
      if constexpr (FX && V2 && !PADL && (NS == 2 || NS == 3)) {
      if (vt < 64) {  // this thread's V row 64 + vt -> f16 row 64 + vt
        uint32_t w[16];
        const uint32_t src = s2u(src8 + TK * ROWB) + (64 + vt) * ROWB;
        uint32_t src_sw = src + ((4 ^ vsw) << 4);
        asm("" : "+r"(src_sw));
#pragma unroll
        for (int cc = 0; cc < 4; ++cc)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3])
                       : "r"(src_sw ^ (cc << 4)) : "memory");
        const uint32_t dst = vh0 + (64 + vt) * 128;
        uint32_t dst_sw = dst + (vsw << 4);
        asm("" : "+r"(dst_sw));
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          uint32_t f[8];
          cvt4(w[4 * cc], f[0], f[1]);
          cvt4(w[4 * cc + 1], f[2], f[3]);
          cvt4(w[4 * cc + 2], f[4], f[5]);
          cvt4(w[4 * cc + 3], f[6], f[7]);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst_sw ^ ((2 * cc) << 4)), "r"(f[0]),
                       "r"(f[1]), "r"(f[2]), "r"(f[3]) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst_sw ^ ((2 * cc + 1) << 4)), "r"(f[4]),
                       "r"(f[5]), "r"(f[6]), "r"(f[7]) : "memory");
        }
      }
      } else {
      if (vt < 64) {  // this thread's V row 64 + vt -> f16 row 64 + vt
        uint32_t w[16];
        const uint32_t src = s2u(src8 + TK * ROWB) + (64 + vt) * ROWB;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3])
                       : "r"(src + (((4 + cc) ^ vsw) << 4)) : "memory");
        const uint32_t dst = vh0 + (64 + vt) * 128;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          uint32_t f[8];
          cvt4(w[4 * cc], f[0], f[1]);
          cvt4(w[4 * cc + 1], f[2], f[3]);
          cvt4(w[4 * cc + 2], f[4], f[5]);
          cvt4(w[4 * cc + 3], f[6], f[7]);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + (((2 * cc) ^ vsw) << 4)), "r"(f[0]),
                       "r"(f[1]), "r"(f[2]), "r"(f[3]) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + (((2 * cc + 1) ^ vsw) << 4)), "r"(f[4]),
                       "r"(f[5]), "r"(f[6]), "r"(f[7]) : "memory");
        }
      }
      }
      wg_wait0();
      if constexpr (FX) {
        if (nvalid < 64) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {  // AD-116: register 2 j (row g) / 2 j + 1 (row g + 8), halves = slots 8 j + 2 t4, + 1
            const int c = 8 * j + 2 * t4;
            sx[2 * j] = a116_mask(sx[2 * j], c >= nvalid, c + 1 >= nvalid);
            sx[2 * j + 1] = a116_mask(sx[2 * j + 1], c >= nvalid, c + 1 >= nvalid);
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c = 8 * j + 2 * t4;
          sx[2 * j] = a116_mask(sx[2 * j], !(c < nvalid && kpos0 + c >= lim0), !(c + 1 < nvalid && kpos0 + c + 1 >= lim0));
          sx[2 * j + 1] = a116_mask(sx[2 * j + 1], !(c < nvalid && kpos0 + c >= lim1), !(c + 1 < nvalid && kpos0 + c + 1 >= lim1));
        }
      }
      float mx0, mx1;
      a116_rowmax(sx, mx0, mx1);
      const float n0 = fmaxf(m0, a116_f16ru(fmaf(mx0, qsh, 6.0f))), n1 = fmaxf(m1, a116_f16ru(fmaf(mx1, qsh, 6.0f)));  // v2: +6
      const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
      m0 = n0;
      m1 = n1;
      nb0 = a116_h2(-m0);
      nb1 = a116_h2(-m1);
      uint32_t px[16];
      (void)a116_exps(sx, px, qs2r, nb0, nb1);
      // AD-116: the tail half's row sums by FP32 adds of its f16 P words, folded over the quad (whole rows, as the ones columns hold)
      float r0 = 0.f, r1 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        r0 += a116_lo(px[i]) + a116_hi(px[i]);
        r1 += a116_lo(px[i + 1]) + a116_hi(px[i + 1]);
      }
      r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
      r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
      r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
      r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
      o[32] = o[32] * a0 + r0;  // the sum columns
      o[33] = o[33] * a0 + r0;
      o[34] = o[34] * a1 + r1;
      o[35] = o[35] * a1 + r1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= a0;
        o[4 * j + 1] *= a0;
        o[4 * j + 2] *= a1;
        o[4 * j + 3] *= a1;
      }
      fence_async_smem();  // this thread's f16 V row -> wgmma
      named_bar(2, 128);
      const uint32_t pv = vh0 + 64 * 128;
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {  // AD-116: N = 64 here (with N 72 ptxas serializes every wgmma of the kernel: C7511)
        const uint32_t a[4] = {px[4 * kk], px[4 * kk + 1], px[4 * kk + 2], px[4 * kk + 3]};
        a116_pv64(o, a, wdesc(pv + kk * 2048));
      }
      wg_commit();
      wg_wait0();
    }
    l0 = o[32];  // AD-116: the whole rows' sums (the ones columns), in every lane of the quad
    l1 = o[34];
  }

  // ---- 4. both consumer warpgroups hold fp32 partials of the same 64 rows over different tiles: warpgroup 2 hands
  // its (O, m, l) to warpgroup 1 through its own f16 V buffers (thread-matched, conflict-free), warpgroup 1 merges and
  // writes the CTA's fp32 partial rows (O / l, m, l) into the outbox (its own buffers), then all-to-all
  if constexpr (FX) {
    // ---- 4 (ATT-058, r52 plan B: the TAIL). Both consumer warpgroups hold fp32 partials of the same 64 rows over different tiles; they
    // merge DISJOINT ROW HALVES in parallel: warpgroup 1 the rows R0 = 16 wq + g of its threads, warpgroup 2 the rows R1 = R0 + 8.
    // Warpgroup 2 parks the R0 half of its (O, m, l) in its own f16 V tile (dead after its last PV; outside the ring, which frees only
    // after warpgroup 1's last tile) the moment its loop ends; warpgroup 1, at its own loop end, takes it (no CTA barrier) and parks its
    // R1 half in its own V tile for warpgroup 2 (named barriers 9 / 10; thread-matched float4 slots). Every consumer thread then sends
    // its merged, normalized row straight from registers to the row's owner CTA (st.async into the owner's inbox, complete_tx on its
    // barrier; this CTA's own rows by plain stores): no outbox, no proxy fence, no bulk copies.
    static_assert(V2 && NS > 1, "ATT-058: the FX tail assumes the V2 layout (one f16 V tile per warpgroup) and a cluster");
    if (warp >= 4) {
      const int ci = ct & 127;
      float4* xa = reinterpret_cast<float4*>(sVh + TK * 128);  // [4][128] + (m, l) [128]: warpgroup 2's R0 half (its own V tile)
      float4* xb = reinterpret_cast<float4*>(sVh);             // [4][128] + (m, l) [128]: warpgroup 1's R1 half (its own V tile)
      float v[16], mm, ll;
      if (h == 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) xa[k * 128 + ci] = make_float4(o[8 * k], o[8 * k + 1], o[8 * k + 4], o[8 * k + 5]);
        reinterpret_cast<float2*>(xa + 4 * 128)[ci] = make_float2(m0, l0);
        named_arrive(9, 256);  // ATT-058: warpgroup 2's R0 half is parked
        named_bar(10, 256);    // ATT-058: warpgroup 1's R1 half is parked
        float4 x[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) x[k] = xb[k * 128 + ci];
        const float2 xm = reinterpret_cast<const float2*>(xb + 4 * 128)[ci];
        mm = fmaxf(xm.x, m1);
        const float a1 = ex2(xm.x - mm), b1 = ex2(m1 - mm);
#pragma unroll
        for (int k = 0; k < 4; ++k) {  // ATT-058 (v2): v36's contraction plan, explicit ('Y': warpgroup 2's product fused)
          v[4 * k] = __fmaf_rn(o[8 * k + 2], b1, __fmul_rn(x[k].x, a1));
          v[4 * k + 1] = __fmaf_rn(o[8 * k + 3], b1, __fmul_rn(x[k].y, a1));
          v[4 * k + 2] = __fmaf_rn(o[8 * k + 6], b1, __fmul_rn(x[k].z, a1));
          v[4 * k + 3] = __fmaf_rn(o[8 * k + 7], b1, __fmul_rn(x[k].w, a1));
        }
        ll = __fmaf_rn(xm.y, a1, __fmul_rn(l1, b1));  // 'O'
      } else {
        // ATT-058: the R1 half goes out first (the loads below cannot move above the bar.arrive; with the loads first, ptxas sinks the
        // arrive below the merge arithmetic and warpgroup 2 waits ~0.05 us longer)
#pragma unroll
        for (int k = 0; k < 4; ++k) xb[k * 128 + ci] = make_float4(o[8 * k + 2], o[8 * k + 3], o[8 * k + 6], o[8 * k + 7]);
        reinterpret_cast<float2*>(xb + 4 * 128)[ci] = make_float2(m1, l1);
        named_arrive(10, 256);  // ATT-058: warpgroup 1's R1 half is parked
        named_bar(9, 256);      // ATT-058: warpgroup 2's R0 half (parked at its own loop end)
        float4 y4[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) y4[k] = xa[k * 128 + ci];
        const float2 ym = reinterpret_cast<const float2*>(xa + 4 * 128)[ci];
        mm = fmaxf(m0, ym.x);
        const float a0 = ex2(m0 - mm), b0 = ex2(ym.x - mm);
#pragma unroll
        for (int k = 0; k < 4; ++k) {  // ATT-058 (v2): v36's contraction plan, explicit (o_4j 'O', o_4j+1 'Y')
          v[4 * k] = __fmaf_rn(o[8 * k], a0, __fmul_rn(y4[k].x, b0));
          v[4 * k + 1] = __fmaf_rn(y4[k].y, b0, __fmul_rn(o[8 * k + 1], a0));
          v[4 * k + 2] = __fmaf_rn(o[8 * k + 4], a0, __fmul_rn(y4[k].z, b0));
          v[4 * k + 3] = __fmaf_rn(y4[k].w, b0, __fmul_rn(o[8 * k + 5], a0));
        }
        ll = __fmaf_rn(l0, a0, __fmul_rn(ym.y, b0));  // 'O'
      }
      // AD-116: ll is the whole row's sum already (the ones columns): no quad shuffles
      const float il = ll > 0.f ? __fdividef(1.f, ll) : 0.f;
      cp_wait<0>();    // this thread's gate chunk (the barrier below makes every chunk visible)
      cluster_wait();  // every peer has started: its inbox barrier is initialized
      // ATT-058 (v2): 16-B chunks. The lanes t4 = 2c, 2c + 1 hold the two halves (columns 8j + 4c + 0..1 / + 2..3) of chunk 2j + c of
      // every j: the even lane sends the chunks of the even j, the odd lane those of the odd j; each gets the other half by a shuffle
      float w[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) w[i] = v[i] * il;  // the normalized row (v36's o * i)
      const bool odd = (t4 & 1) != 0;
      float p[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {  // j = 2i (w[4i], w[4i + 1]) and j = 2i + 1 (w[4i + 2], w[4i + 3]): give the half the partner sends
        p[2 * i] = __shfl_xor_sync(0xffffffffu, odd ? w[4 * i] : w[4 * i + 2], 1);
        p[2 * i + 1] = __shfl_xor_sync(0xffffffffu, odd ? w[4 * i + 1] : w[4 * i + 3], 1);
      }
      const int Rw = 16 * wq + g + 8 * h, oc = Rw / RB, orow = Rw - oc * RB;  // this thread's merged row, its owner CTA
      float* drow = sInO + (split * RB + orow) * 64;
      float2* dml = sInML + split * RBM + orow;
      if (oc == split) {  // this CTA's own rows: plain stores into its inbox slot
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int cc = 2 * (2 * i + (odd ? 1 : 0)) + (t4 >> 1);  // chunk 2j + c of j = 2i + odd
          const float4 c4 = odd ? make_float4(p[2 * i], p[2 * i + 1], w[4 * i + 2], w[4 * i + 3]) : make_float4(w[4 * i], w[4 * i + 1], p[2 * i], p[2 * i + 1]);
          *reinterpret_cast<float4*>(reinterpret_cast<uint8_t*>(drow) + ((cc ^ g) << 4)) = c4;
        }
        if (t4 == 0) *dml = make_float2(mm, ll);
      } else {  // a peer's rows: st.async into its inbox slot [this split][row of the owner's block]
        const uint32_t rbar = mapa(bar, (uint32_t)oc), ra = mapa(s2u(drow), (uint32_t)oc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int cc = 2 * (2 * i + (odd ? 1 : 0)) + (t4 >> 1);
          const float4 c4 = odd ? make_float4(p[2 * i], p[2 * i + 1], w[4 * i + 2], w[4 * i + 3]) : make_float4(w[4 * i], w[4 * i + 1], p[2 * i], p[2 * i + 1]);
          st_async_v4(ra + ((cc ^ g) << 4), c4, rbar);
        }
        if (t4 == 0) st_async_v2(mapa(s2u(dml), (uint32_t)oc), mm, ll, rbar);
      }
    } else {
      cp_wait<0>();
      cluster_wait();
    }
    __syncthreads();  // ATT-058: the gate rows and this CTA's own rows are visible (the peers' rows: the inbox barrier, section 5)
  } else {
  __syncthreads();  // every warpgroup is done with its V buffers and the ring
  if (warp >= 8) {
    const int ci = ct & 127;
#pragma unroll
    for (int j = 0; j < 8; ++j) sX[j * 128 + ci] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
    sX[8 * 128 + ci] = make_float4(m0, m1, l0, l1);
  }
  __syncthreads();
  if (warp >= 4 && warp < 8) {
    const int ci = ct;
    const float4 x = sX[8 * 128 + ci];
    const float M0 = fmaxf(m0, x.x), M1 = fmaxf(m1, x.y);
    const float a0 = ex2(m0 - M0), b0 = ex2(x.x - M0), a1 = ex2(m1 - M1), b1 = ex2(x.y - M1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 y = sX[j * 128 + ci];
      o[4 * j] = o[4 * j] * a0 + y.x * b0;
      o[4 * j + 1] = o[4 * j + 1] * a0 + y.y * b0;
      o[4 * j + 2] = o[4 * j + 2] * a1 + y.z * b1;
      o[4 * j + 3] = o[4 * j + 3] * a1 + y.w * b1;
    }
    l0 = l0 * a0 + x.z * b0;
    l1 = l1 * a1 + x.w * b1;
    m0 = M0;
    m1 = M1;
    // AD-116: l0 / l1 are the whole rows' sums already (the ones columns): no quad shuffles
    const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
    const int R0 = 16 * wq + g, R1 = R0 + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int cs = (((2 * j + (t4 >> 1)) ^ g) << 2) + ((t4 & 1) << 1);  // columns 8j + 2t4, +1 (R0 & 7 = R1 & 7 = g)
      *reinterpret_cast<float2*>(sOutO + R0 * 64 + cs) = make_float2(o[4 * j] * i0, o[4 * j + 1] * i0);
      *reinterpret_cast<float2*>(sOutO + R1 * 64 + cs) = make_float2(o[4 * j + 2] * i1, o[4 * j + 3] * i1);
    }
    if (t4 == 0) {  // (m, l) blocks at 16-B aligned offsets k * RBM
      sOutML[(R0 / RB) * RBM + R0 % RB] = make_float2(m0, l0);
      sOutML[(R1 / RB) * RBM + R1 % RB] = make_float2(m1, l1);
    }
  }
  fence_async_smem();
  __syncthreads();
  cluster_wait();
  if (NS > 1 && tid < NS && tid != split) {  // one thread per peer: its row block, by bulk copy
    const uint32_t k = tid, pb = mapa(bar, k);
    const int nk = min(RB, NR - (int)k * RB);
    bulk_to_cluster(mapa(s2u(sInO + split * RB * 64), k), s2u(sOutO + k * RB * 64), nk * 256, pb);
    bulk_to_cluster(mapa(s2u(sInML + split * RBM), k), s2u(sOutML + k * RBM), ((nk + 1) & ~1) * 8, pb);
    bulk_commit_wait_read();
  }
  if (NS > 1) mbar_wait(bar, 0);
  cp_wait<0>();  // the gate rows
  __syncthreads();
  }  // ATT-058: the v36 tail for the generic / padded instances

  // ---- 5. merge this CTA's row block over the splits, v_scale, RMSNorm x sigmoid(gate) -> bf16 (all 384 threads:
  // TPR threads per row, DPT values each)
  constexpr int TPR = (RB * 16 <= NTW) ? 16 : ((RB * 8 <= NTW) ? 8 : 4), DPT = 64 / TPR, NQ = DPT / 4;
  const int row0 = tid / TPR, d0 = (tid % TPR) * DPT;
  const bool rowok = row0 < nrow;  // the rest compute a duplicate row (full-warp shuffles below) and store nothing
  const int row = rowok ? row0 : 0;
  const int R = split * RB + row;
  float den[DPT];  // ATT-058 (FX): 1 + exp(-gate) of this thread's values, before the inbox wait (the same values as v36's)
  if constexpr (FX) {
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      const uint32_t gb = (d0 + 4 * q) * 2;
      const uint2 graw = *reinterpret_cast<const uint2*>(sGate + row * 128 + ((((gb >> 4) ^ (R & 7)) << 4) | (gb & 15)));
      const float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                           __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
      for (int e = 0; e < 4; ++e) den[4 * q + e] = 1.f + __expf(-gt[e]);
    }
    mbar_wait(bar, 0);  // ATT-058: the peers' rows (st.async, complete_tx)
  }
  float2 ml[NS];
  float4 ov[NS][NQ];
#pragma unroll
  for (int s = 0; s < NS; ++s) {  // every load first; this CTA's own block is still in the outbox
    const uint32_t mla = (!FX && s == split) ? s2u(sOutML + split * RBM + row) : s2u(sInML + s * RBM + row);  // ATT-058: FX inbox only
    const uint32_t oa = (!FX && s == split) ? s2u(sOutO + R * 64) : s2u(sInO + (s * RB + row) * 64);
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(ml[s].x), "=f"(ml[s].y) : "r"(mla));
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      const uint32_t oc = (d0 >> 2) + q;  // 16-B chunk of the fp32 row -> its swizzled place
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                   : "=f"(ov[s][q].x), "=f"(ov[s][q].y), "=f"(ov[s][q].z), "=f"(ov[s][q].w)
                   : "r"(oa + ((oc ^ (R & 7)) << 4)));
    }
  }
  float Mx = -1e30f;
#pragma unroll
  for (int s = 0; s < NS; ++s) Mx = fmaxf(Mx, ml[s].x);
  float wsum = 0.f, y[DPT];
#pragma unroll
  for (int d = 0; d < DPT; ++d) y[d] = 0.f;
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    const float w = ml[s].y * ex2(ml[s].x - Mx);
    wsum += w;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      y[4 * q] += w * ov[s][q].x;
      y[4 * q + 1] += w * ov[s][q].y;
      y[4 * q + 2] += w * ov[s][q].z;
      y[4 * q + 3] += w * ov[s][q].w;
    }
  }
  const float sc = __fdividef(vscale, wsum);
  float ss = 0.f;
#pragma unroll
  for (int d = 0; d < DPT; ++d) {
    y[d] *= sc;
    ss += y[d] * y[d];
  }
#pragma unroll
  for (int off = 1; off < TPR; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const int jt = (R >> 3) & 7;
  __nv_bfloat16* dst = out + static_cast<size_t>(b * Lr + jt) * HQ * 64 + (pair * 16 + hd * 8 + (R & 7)) * 64 + d0;
  const bool rowout = rowok && (!PADL || jt < Lr);  // padded tokens write no output row
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    float z[4];
    if constexpr (FX) {  // ATT-058: the denominators were computed before the inbox wait
#pragma unroll
      for (int e = 0; e < 4; ++e) z[e] = __fdividef(y[4 * q + e] * rn, den[4 * q + e]);
    } else {
    const uint32_t gb = (d0 + 4 * q) * 2;
    const uint2 graw = *reinterpret_cast<const uint2*>(sGate + row * 128 + ((((gb >> 4) ^ (R & 7)) << 4) | (gb & 15)));
    const float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                         __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
    for (int e = 0; e < 4; ++e) z[e] = __fdividef(y[4 * q + e] * rn, 1.f + __expf(-gt[e]));
    }
    __nv_bfloat162 r01 = __floats2bfloat162_rn(z[0], z[1]);
    __nv_bfloat162 r23 = __floats2bfloat162_rn(z[2], z[3]);
    uint2 ow;
    ow.x = *reinterpret_cast<uint32_t*>(&r01);
    ow.y = *reinterpret_cast<uint32_t*>(&r23);
    if (rowout) *reinterpret_cast<uint2*>(dst + 4 * q) = ow;
  }
}

size_t smemw() {  // AD-116: + the 2 KB ones region at A116_ONES (the old end rounded up to 1 KB)
  return 1024 + A116_ONES + 2048;
}

size_t smem1(int nsplit) {
  return NST * 2 * TK * ROWB + 2 * NEWK * ROWB + 2 * 8 * 128 + MAXPT * 4 + 8 * 32 * 8 + 16 * 64 * 2 + 16 +
         (size_t)nsplit * (16 * 64 * 4 + 16 * 8);
}

template <int LC, int NSC, int FXC>
static void run_sf1(const __nv_bfloat16* qkv, int row_stride, const int* seq_lens, const int64_t* cache_loc,
                    const int* page_table, int pt_stride, uint8_t* kc, uint8_t* vc, const float* k_scale,
                    const float* v_scale, const float* inv_freq, __nv_bfloat16* out, int B, int L, int HQ, int HKV,
                    int page_log2, int W, int nsplit, float qk_log2) {
  const size_t smem = smem1(nsplit);
  static size_t smem_set = 0;
  if (smem > smem_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(sf1_kernel<LC, NSC, FXC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(sf1_kernel<LC, NSC, FXC>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    smem_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(B * (HKV / 2) * L * nsplit));
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)nsplit;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = nsplit > 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sf1_kernel<LC, NSC, FXC>, qkv, row_stride, seq_lens, cache_loc, page_table,
                                    pt_stride, kc, vc, k_scale, v_scale, inv_freq, out, L, HQ, HKV, page_log2, W, nsplit,
                                    qk_log2));
}

template <int NS, int FXC, bool V2, bool PADL = false>
static void run_sfw(const __nv_bfloat16* qkv, int row_stride, const int* seq_lens, const int64_t* cache_loc,
                    const int* page_table, int pt_stride, uint8_t* kc, uint8_t* vc, const float* k_scale,
                    const float* v_scale, const float* inv_freq, __nv_bfloat16* out, int B, int HQ, int HKV,
                    int page_log2, int W, float qk_log2, int Lr) {
  const size_t smem = smemw();
  static bool attr_set = false;
  if (!attr_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(sfw_kernel<NS, FXC, V2, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr_set = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(B * HKV * NS));  // (request, KV head, split)
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr1[2];
  attr1[0].id = cudaLaunchAttributeClusterDimension;
  attr1[0].val.clusterDim.x = (unsigned)NS;
  attr1[0].val.clusterDim.y = 1;
  attr1[0].val.clusterDim.z = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  if (NS == 2) {  // ATT-022: spread the 2-CTA clusters of the 128-CTA verify-32 grid over the GPCs
    attr1[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attr1[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
    cfg.numAttrs = 2;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sfw_kernel<NS, FXC, V2, PADL>, qkv, row_stride, seq_lens, cache_loc, page_table, pt_stride,
                                    kc, vc, k_scale, v_scale, inv_freq, out, HQ, HKV, page_log2, W, qk_log2, Lr));
}

}  // namespace SF_NS

void SF_ENTRY(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc,
              torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
              torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t L, int64_t HQ,
              int64_t HKV, int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2, int64_t fxmask) {
  using namespace SF_NS;
  using std::integral_constant;
  auto go = [&](auto lc, auto nsc, auto fxc) {
    run_sf1<decltype(lc)::value, decltype(nsc)::value, decltype(fxc)::value>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)row_stride, seq_lens.data_ptr<int>(),
        cache_loc.data_ptr<int64_t>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
        reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
        k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)B, (int)L, (int)HQ, (int)HKV, (int)page_log2, (int)W,
        (int)nsplit, (float)qk_log2);
  };
  // ATT-005 fixed-geometry instances (bit 3 of fxmask): the tp8 / page-1 / 2048-window shapes at the stored (q_len, split) plans
  const bool fx = HQ == 16 && HKV == 2 && page_log2 == 0 && W == 2048 && (fxmask & 8);
  if (fx && L == 1 && nsplit == 16) return go(integral_constant<int, 1>{}, integral_constant<int, 16>{}, integral_constant<int, 1>{});
  if (fx && L == 1 && nsplit == 8) return go(integral_constant<int, 1>{}, integral_constant<int, 8>{}, integral_constant<int, 1>{});
  if (fx && L == 1 && nsplit == 6) return go(integral_constant<int, 1>{}, integral_constant<int, 6>{}, integral_constant<int, 1>{});
  if (fx && L == 1 && nsplit == 3) return go(integral_constant<int, 1>{}, integral_constant<int, 3>{}, integral_constant<int, 1>{});
  if (fx && L == 8 && nsplit == 8) return go(integral_constant<int, 8>{}, integral_constant<int, 8>{}, integral_constant<int, 1>{});
  return go(integral_constant<int, 0>{}, integral_constant<int, 0>{}, integral_constant<int, 0>{});
}

void SF_ENTRY8(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc,
               torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
               torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t HQ, int64_t HKV,
               int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2, int64_t fxmask, int64_t Lr) {
  using namespace SF_NS;
  using std::integral_constant;
  TORCH_CHECK(nsplit == 1 || nsplit == 2 || nsplit == 3 || nsplit == 4 || nsplit == 6, "TB=8 kernel: 1, 2, 3, 4 or 6 splits");
  TORCH_CHECK(Lr >= 1 && Lr <= 8, "TB=8 kernel: 1 to 8 tokens");
  const bool fx = HQ == 16 && HKV == 2 && page_log2 == 0 && W == 2048 && (fxmask & 16);  // bit 4 of fxmask
  auto go = [&](auto nsc, auto fxc, auto padc) {
    run_sfw<decltype(nsc)::value, decltype(fxc)::value, (decltype(nsc)::value <= 3), decltype(padc)::value>(  // V2 layout for 1-3 splits
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)row_stride, seq_lens.data_ptr<int>(),
        cache_loc.data_ptr<int64_t>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
        reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
        k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)B, (int)HQ, (int)HKV, (int)page_log2, (int)W, (float)qk_log2, (int)Lr);
  };
  using full_t = integral_constant<bool, false>;
  using pad_t = integral_constant<bool, true>;
  if (Lr != 8) {  // ATT-034: a block of 1 to 7 tokens padded to the 8 token slots (generic instances only)
    if (nsplit == 1) return go(integral_constant<int, 1>{}, integral_constant<int, 0>{}, pad_t{});
    if (nsplit == 2) return go(integral_constant<int, 2>{}, integral_constant<int, 0>{}, pad_t{});
    if (nsplit == 3) return go(integral_constant<int, 3>{}, integral_constant<int, 0>{}, pad_t{});
    if (nsplit == 4) return go(integral_constant<int, 4>{}, integral_constant<int, 0>{}, pad_t{});
    return go(integral_constant<int, 6>{}, integral_constant<int, 0>{}, pad_t{});
  }
  if (fx && nsplit == 3) return go(integral_constant<int, 3>{}, integral_constant<int, 1>{}, full_t{});
  if (fx && nsplit == 2) return go(integral_constant<int, 2>{}, integral_constant<int, 1>{}, full_t{});
  if (nsplit == 1) return go(integral_constant<int, 1>{}, integral_constant<int, 0>{}, full_t{});
  if (nsplit == 2) return go(integral_constant<int, 2>{}, integral_constant<int, 0>{}, full_t{});
  if (nsplit == 3) return go(integral_constant<int, 3>{}, integral_constant<int, 0>{}, full_t{});
  if (nsplit == 4) return go(integral_constant<int, 4>{}, integral_constant<int, 0>{}, full_t{});
  return go(integral_constant<int, 6>{}, integral_constant<int, 0>{}, full_t{});
}

'''


_SF_CPP = (r"""void sliding_fused(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2, int64_t fxmask);
void sliding_fused8(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t HQ, int64_t HKV, int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2, int64_t fxmask, int64_t Lr);""")


_SF_PLANV = 6


_SF = {}


def _sf_ext():
    if "ext" not in _SF:
        _SF["ext"] = load_inline(
            name="att042_sf_" + hashlib.sha1(_SF_SRC.encode()).hexdigest()[:12], cpp_sources=_SF_CPP,
            cuda_sources=_SF_SRC, functions=["sliding_fused", "sliding_fused8"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _SF["ext"]


def _sf_plan(batch, q_len, hkv):
    """(kernel, window splits = cluster size): kernel 1 = one CTA per block token (decode, small verify), 8 = all 8
    verify tokens per CTA on wgmma, 0 = keep FA3. Stored constants of the shape, chosen in the lab."""
    units = batch * (hkv // 2)
    if q_len == 1:
        return (1, 16) if units <= 2 else ((1, 8) if units <= 8 else ((1, 6) if units <= 16 else ((1, 3) if units <= 39 else ((1, 2) if units <= 66 else (1, 3)))))
    if q_len == 8 or (1 < q_len < 8 and units > 2):  # ATT-034: q_len 2..7 beyond 2 units pads to the 8-token kernel
        return (8, 4) if units <= 2 else ((8, 6) if units <= 8 else ((8, 3) if units <= 16 else ((8, 2) if units <= 33 else (8, 1))))
    return (1, 8) if units <= 2 else (0, 0)


def _sf_ok(cfg):
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    return (1 < cfg["window"] <= 2049 and cfg["rope_theta"] > 0 and cfg["head_dim"] == 64 and hkv % 2 == 0 and hq == 8 * hkv
            and 1 <= cfg["q_len"] <= 8 and page > 0 and (page & (page - 1)) == 0)


def _sliding_fused(data, cfg):
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"].view(batch * length, -1)
    device = qkv.device
    kind, nsplit = _sf_plan(batch, length, hkv)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    args = (qkv, qkv.stride(0), data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out)
    tail = (cfg["page_size"].bit_length() - 1, cfg["window"], nsplit, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)
    if kind == 8:
        _sf_ext().sliding_fused8(*args, batch, hq, hkv, *tail, FX_MASK, length)
    else:
        _sf_ext().sliding_fused(*args, batch, length, hq, hkv, *tail, FX_MASK)
    return out



# ---------------------------------------------------------------------------------------------------------------------
# ATT-003: batch-1 sliding-window layers (CUDA). One cluster of window splits per (block-token group, KV head): the
# window computed from seq_lens, its page-table entries, then the cache rows (one tile per CTA); FP32 row-sharded DSMEM
# combine (st.async + mbarrier) and the epilogue spread over the cluster.

_SB_SRC = r'''// ATT-003: batch-1 sliding-window layers (16 q heads, 2 KV heads, head dim 64), minimum latency.
// One thread-block cluster of NS CTAs per (group of TB block tokens, KV head h): decode 2 clusters, verify 2 * 8 / TB.
// CTA s attends the window keys [lo + s*TK, lo + (s+1)*TK) of the request's window union [lo, seq) for the TB tokens x
// 8 q heads of KV head h (its 64-B halves of the cache rows; each key fragment converted once for all TB tokens), one
// tile, one softmax pass. The block's new tokens are attended from shared memory (never re-read from the cache): decode
// puts the new token in the free slot after the last cached key; verify builds the 8 new tokens' K / V in every CTA
// under the gather and the row owners attend them for their rows (FP32) while their inbox fills, as one more partial;
// one CTA per KV head stores them at cache_loc. Every CTA merges its warps' partials (FP32, smem) and sends each
// q-head row (O / l and (m, l), FP32) to the CTA that finishes that row (st.async into its shared memory, completion
// counted in bytes on its mbarrier); the owners merge the NS partials, apply v_scale, RMSNorm x sigmoid(gate), store
// bf16. Accumulators, row statistics and split partials are FP32; f16 only as MMA operands (q, P, K / V tiles).
// ATT-049: (1) each warp gathers the keys it attends (one page-table line per warp) and waits only for its own rows (no CTA
// barrier between the gather and QK; the prologue's barrier orders q and the new tokens' rows); (2) the cache slots of the new
// rows (cache_loc) are loaded once the rows have landed and the rows are stored at the CTA's end: issued with the first wave,
// that one load delayed the cold length load by ~700 clk; (3) the CTA partials go to the owners unnormalized (O and its (m, l):
// one reciprocal fewer on every sender) and the owners take the RMSNorm sum of squares under their reciprocal. FP32 throughout.
// ATT-055: the speculative page-table entries are copied to shared memory by cp.async: their completion is their own
// group, so on a hit the gather waits for the entries only (as register loads they shared one scoreboard with every
// other first-wave load (q, gate, new K / V, scales, inv_freq) and the gather waited for the slowest of them);
// the speculative window is used at verify too.
// ATT-020 (SB_SPW): batch-1 decode loads the window's page-table entries right after the length, for the length the page
// table's width implies, and verifies it against seq_lens before the gather (exact path on a miss, page size > 1, verify).
// ATT-020 (SB_NS9): verify clusters get a ninth, new-token CTA that attends the block's 8 new tokens (causal) in its tile
// and stores their rows; the owners then merge 9 partials and no longer attend the new tokens in front of the merge barrier.
// The window is computed exactly from seq_lens at kernel entry ([seq - W + 1, seq + L) for the block), its logical pages
// (position / page) are looked up in the request's page-table row, then the cache rows are gathered: three dependent
// reads, every independent load issued with the first (fenced, so ptxas cannot sink them), the q prologue, RoPE tables
// and the new tokens' K / V under the gather.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

// ATT-013: RoPE angles above 1e5 are reduced by 2*pi before sincosf, whose slow path starts at |x| > 105615
DEV void rope_sincos(float ang, float* sn, float* cs) {
  if (ang > 100000.f) {
    const float k = rintf(ang * 0.15915493667125702f);
    ang = fmaf(-k, 6.2831854820251465f, ang);
    ang = fmaf(-k, -1.7484555314695172e-07f, ang);
    ang = fmaf(-k, -6.8604980400235275e-15f, ang);
  }
  sincosf(ang, sn, cs);
}
#define SB_NS sb
#define SB_ENTRY sliding_b1
// ATT-020 options (stored constants chosen in the lab; 0 / 1, read as constexpr flags below):
#ifndef SB_NS9
#define SB_NS9 1  // verify: 8 CTAs over the cached window + the new-token CTA per cluster (cluster of 9)
#endif
#ifndef SB_PCP
#define SB_PCP 1  // gather issue without branches: the new tokens' slots get predicated-off copies (r49: v1 sliding -0.18 us, 2 GPUs x 3 builds)
#endif
#ifndef SB_QK2
#define SB_QK2 0  // QK as two 2-deep HMMA chains (dims 0-31 / 32-63) summed in FP32
#endif
#ifndef SB_SPW
#define SB_SPW 1  // decode: the window's page-table entries speculatively from the page table's width, verified before the gather
#endif
#ifndef SB_FRCP
#define SB_FRCP 0  // the merges' 1 / row sum by rcp.approx (MUFU.RCP, ~1 ulp)
#endif

namespace SB_NS {
namespace {  // internal linkage: two builds in one process never share a kernel, launcher or its one-time guard

constexpr int ROWB = 128;  // bytes per cache row (2 KV heads x 64 fp8)
constexpr int NX = 16;     // smem slots for the block's new tokens (one m16 key tile)


DEV uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
DEV void cp16p(uint32_t dst, const void* src, int bytes, bool p) {  // predicated (no branch around it)
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(static_cast<int>(bytes)), "r"(static_cast<int>(p)) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEV void cp4(uint32_t dst, const void* src, int bytes) {  // ATT-055: one 4-B entry (bytes 0: zero-filled, nothing read)
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
DEV void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
DEV void ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// D = A(16x16 f16, row) * B(16x8 f16, col) + D, fp32 accumulate
DEV void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// bytes 0,1 (lo) or 2,3 (hi) of r: two e4m3 -> f16x2 (low byte -> low half); exact

// AD-108 (h16): packed f16 helpers. D = A(16x16 f16, row) * B(16x8 f16, col) + D with f16 accumulators: c[0] = (row g: cols 2 t4,
// 2 t4 + 1) as f16x2 (low half = col 2 t4), c[1] = (row g + 8: the same cols)
DEV void mma16h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint32_t hmax2u(uint32_t a, uint32_t b) {  // elementwise max of two f16x2 (NaN-free inputs)
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t hmul2u(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {  // a * b + c, one f16 rounding
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
DEV uint32_t ex2h2(uint32_t x) {  // 2^x on both halves (MUFU, f16x2)
  uint32_t d;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(d) : "r"(x));
  return d;
}
DEV uint32_t f2h2(float x) {  // (x, x) as f16x2
  uint32_t d;
  asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b32 %0, {h, h}; }\n" : "=r"(d) : "f"(x));
  return d;
}
DEV uint32_t cvt_lo(uint32_t r) {
  uint32_t d;
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(d) : "r"(r));
  return d;
}
DEV uint32_t cvt_hi(uint32_t r) {
  uint32_t d;
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(r));
  return d;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEV float rcp_row(float x) {  // 1 / row sum (> 0): rcp.approx (ATT-020 SB_FRCP) or IEEE round-to-nearest
  if constexpr (SB_FRCP) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
  } else {
    return __frcp_rn(x);
  }
}
DEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// two floats -> two e4m3 (RN, satfinite): lo -> byte 0, hi -> byte 1
DEV uint32_t e4m3x2(float lo, float hi) {
  return static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}
DEV void bf16x8(const uint4& r, float (&x)[8]) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
DEV float sumx8(float v) {  // sum over the 8 lanes of an aligned 8-lane group
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}
// swizzled offset of 16-byte chunk c of key row `slot` in a [slots][128 B] tile
DEV uint32_t swz(int slot, int c) { return slot * ROWB + ((c ^ (slot & 7)) << 4); }
DEV uint32_t h2u(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEV float2 u2f(uint32_t u) { return __half22float2(*reinterpret_cast<__half2*>(&u)); }
DEV void movtrans(uint32_t& d, uint32_t a) {  // 8x8 b16 matrix fragment -> its transpose
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) {  // this CTA's smem address -> the same offset in CTA `rank`
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
// one local arrival carrying the bytes the CTA will receive; visible cluster-wide after the next cluster barrier
DEV void mbar_init_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra LAB_WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
// 8 bytes into a cluster peer's shared memory, completion counted (bytes) on its mbarrier
DEV void st_async2(uint32_t addr, uint32_t x, uint32_t y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
               ::"r"(addr), "r"(x), "r"(y), "r"(bar) : "memory");
}

// S^T (16 keys x the 8 q heads of KV head h) of the m16 key tile at rows slot0.. of a [slots][128 B] fp8 tile
DEV void st_async4(uint32_t addr, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(addr), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)), "r"(__float_as_uint(c)),
                 "r"(__float_as_uint(d)), "r"(bar) : "memory");
}
DEV void st_async1(uint32_t addr, uint32_t x, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               ::"r"(addr), "r"(x), "r"(bar) : "memory");
}

// S^T (16 keys x the 8 q heads of KV head h) of the m16 key tile at rows slot0.. of a [slots][128 B] fp8 tile
template <int TB>
DEV void qk_tile(float (&st)[TB][4], uint32_t sKb, int slot0, int h, int lane, const uint32_t (&qb)[TB][4][2]) {
  float s2[TB][4];  // SB_QK2: dims 32-63 accumulate here (two 2-deep HMMA chains, summed in FP32 at the end)
#pragma unroll
  for (int t = 0; t < TB; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) st[t][e] = s2[t][e] = 0.f;
#pragma unroll
  for (int c2 = 0; c2 < 2; ++c2) {
    uint32_t r[4];  // (keys 0-7 | 8-15) x (chunk 2c2 | 2c2+1) of head h
    ldsm4(sKb + swz(slot0 + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * c2 + (lane >> 4)), r);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t a[4] = {cvt_lo(r[2 * q]), cvt_lo(r[2 * q + 1]), cvt_hi(r[2 * q]), cvt_hi(r[2 * q + 1])};
#pragma unroll
      for (int t = 0; t < TB; ++t) mma16(SB_QK2 && c2 ? s2[t] : st[t], a, qb[t][2 * c2 + q][0], qb[t][2 * c2 + q][1]);
    }
  }
  if constexpr (SB_QK2) {
#pragma unroll
    for (int t = 0; t < TB; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) st[t][e] += s2[t][e];
  }
}

// O^T (+)= V^T P^T over the m16 key tile at rows slot0.. (p: this tile's probabilities in the S^T fragment layout)
template <int TB>
DEV void pv_tile(float (&o)[TB][4][4], const float (&p)[TB][4], uint32_t sVb, int slot0, int h, int lane) {
  uint32_t pb[TB][2];  // P^T B fragments: (keys 2t4, 2t4+1 | +8) x head g, per token
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    movtrans(pb[t][0], h2u(p[t][0], p[t][1]));
    movtrans(pb[t][1], h2u(p[t][2], p[t][3]));
  }
#pragma unroll
  for (int cp = 0; cp < 2; ++cp) {
    uint32_t v[4];  // (keys 0-7 | 8-15) x (chunk 2cp | 2cp+1), transposed b16 = (key, dim pair)
    ldsm4t(sVb + swz(slot0 + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * cp + (lane >> 4)), v);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t x0 = cvt_lo(v[2 * q]), y0 = cvt_hi(v[2 * q]);          // keys k, k+1 at dims d, d+1
      const uint32_t x1 = cvt_lo(v[2 * q + 1]), y1 = cvt_hi(v[2 * q + 1]);  // keys k+8, k+9
      const uint32_t a[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
#pragma unroll
      for (int t = 0; t < TB; ++t) mma16(o[t][2 * cp + q], a, pb[t][0], pb[t][1]);
    }
  }
}


// AD-108 (h16): S^T (16 keys x the 8 q heads of KV head h) with f16 accumulators: sh[t][0] = (key g: heads 2 t4 | 2 t4 + 1),
// sh[t][1] = (key g + 8: the same heads), f16x2
template <int TB>
DEV void qk_tile_h(uint32_t (&sh)[TB][2], uint32_t sKb, int slot0, int h, int lane, const uint32_t (&qb)[TB][4][2]) {
#pragma unroll
  for (int t = 0; t < TB; ++t) sh[t][0] = sh[t][1] = 0u;
#pragma unroll
  for (int c2 = 0; c2 < 2; ++c2) {
    uint32_t r[4];  // (keys 0-7 | 8-15) x (chunk 2c2 | 2c2+1) of head h
    ldsm4(sKb + swz(slot0 + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * c2 + (lane >> 4)), r);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t a[4] = {cvt_lo(r[2 * q]), cvt_lo(r[2 * q + 1]), cvt_hi(r[2 * q]), cvt_hi(r[2 * q + 1])};
#pragma unroll
      for (int t = 0; t < TB; ++t) mma16h(sh[t], a, qb[t][2 * c2 + q][0], qb[t][2 * c2 + q][1]);
    }
  }
}

// AD-108 (h16): O^T (+)= V^T P^T over the m16 key tile at rows slot0.. (p: this tile's f16 probabilities, packed as the S^T
// fragment: p[t][0] = (key g: heads 2 t4 | 2 t4 + 1), p[t][1] = (key g + 8: ...)); plus the row sums on the tensor core:
// a 16 x 16 tile of ones as the A operand gives lo[t][0], lo[t][1] = sum over the tile's keys of P for heads 2 t4, 2 t4 + 1
// (FP32, the same in every lane group; [2], [3] repeat them)
template <int TB>
DEV void pv_tile_h(float (&o)[TB][4][4], float (&lo)[TB][4], const uint32_t (&p)[TB][2], uint32_t sVb, int slot0, int h,
                   int lane) {
  uint32_t pb[TB][2];  // P^T B fragments: (keys 2t4, 2t4+1 | +8) x head g, per token
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    movtrans(pb[t][0], p[t][0]);
    movtrans(pb[t][1], p[t][1]);
  }
  const uint32_t ones[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
#pragma unroll
  for (int t = 0; t < TB; ++t) mma16(lo[t], ones, pb[t][0], pb[t][1]);
#pragma unroll
  for (int cp = 0; cp < 2; ++cp) {
    uint32_t v[4];  // (keys 0-7 | 8-15) x (chunk 2cp | 2cp+1), transposed b16 = (key, dim pair)
    ldsm4t(sVb + swz(slot0 + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * cp + (lane >> 4)), v);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t x0 = cvt_lo(v[2 * q]), y0 = cvt_hi(v[2 * q]);          // keys k, k+1 at dims d, d+1
      const uint32_t x1 = cvt_lo(v[2 * q + 1]), y1 = cvt_hi(v[2 * q + 1]);  // keys k+8, k+9
      const uint32_t a[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
#pragma unroll
      for (int t = 0; t < TB; ++t) mma16(o[t][2 * cp + q], a, pb[t][0], pb[t][1]);
    }
  }
}

template <int L, int NS, int NW, int TB>
struct Cfg {
  // verify with an odd cluster size (SB_NS9): the last cluster rank is the NEW-TOKEN CTA (it attends the block's L new
  // tokens in its tile, causally; no page table, no gather); the NSC = NS - 1 others split the cached window
  static constexpr bool NTC = L > 1 && (NS % 2) == 1;
  static constexpr int NSC = NS - (NTC ? 1 : 0);  // CTAs over the cached window
  static constexpr int NSP = NS + (NS & 1);     // inbox stride per row (even: 16-B aligned (m, l) pairs)
  static constexpr int NT = 32 * NW;            // threads per CTA
  static constexpr int TK = 2048 / NSC;         // window keys per CTA (one tile)
  static constexpr int KW = TK / NW;            // keys per warp
  static constexpr int MT = KW / 16;            // m16 key tiles per warp
  static constexpr int KPP = NT / 4;            // keys per gather pass (4 threads x 16 B per 64-B half row)
  static constexpr int NI = TK / KPP;           // cache rows each thread gathers
  static constexpr int R = 8 * TB;              // q rows of the CTA's partial: TB tokens x 8 q heads
  static constexpr int NOWN = NSC < R ? NSC : R;  // CTAs that finish rows
  static constexpr int RPO = R / NOWN;          // rows each of them finishes
  static constexpr int DPT = R * 64 / NT;       // dims per thread in the merge and send (2, 4 or 8)
  static constexpr uint32_t INB = RPO * NS * (64 * 4 + 8);  // bytes each owner receives (FP32 O / l rows + (m, l))
  static constexpr size_t SMEM = (size_t)(2 * TK + 2 * NX) * ROWB + R * 128 + (NW * R * 64 + 2 * NW * R) * 4 +
                                 RPO * NSP * (64 * 4 + 8) + L * 32 * 8 + 16 +
                                 (size_t)NI * NT * 4;  // ATT-055: the speculative entries (cp.async)
  static_assert(MT >= 1 && KW % 16 == 0 && TK % KPP == 0 && L % TB == 0, "split / warp shape");
  static_assert(64 * TB <= NT && DPT >= 2 && DPT <= 8 && RPO <= NW, "thread shape");
  static_assert(!NTC || (L <= 16 && L <= TK), "new-token CTA");
};

template <int L, int NS, int NW, int TB>
__global__ void __launch_bounds__(32 * NW, 1)
sb_kernel(const __nv_bfloat16* __restrict__ qkv, int row_stride, const int* __restrict__ seq_lens,
          const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
          uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k_scale_p,
          const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out,
          int page_log2, int W, float qk_log2, int pt_cols) {
  using C_ = Cfg<L, NS, NW, TB>;
  constexpr int NT = C_::NT, TK = C_::TK, KW = C_::KW, MT = C_::MT, KPP = C_::KPP, NI = C_::NI;
  constexpr int R = C_::R, NOWN = C_::NOWN, RPO = C_::RPO, DPT = C_::DPT;
  constexpr bool NTC = C_::NTC;
  constexpr int NSC = C_::NSC, NSP = C_::NSP;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sK = smem;                                          // [TK][128] fp8 keys (head h's half), chunk-swizzled
  uint8_t* sV = sK + TK * ROWB;                                // [TK][128] fp8 values
  uint8_t* sXK = sV + TK * ROWB;                               // [NX][128] verify: the block's new keys (last CTA)
  uint8_t* sXV = sXK + NX * ROWB;                              // [NX][128] verify: the block's new values
  uint8_t* sQ = sXV + NX * ROWB;                               // [R][64] f16 q (token, q head of KV head h), permuted
  float* sScO = reinterpret_cast<float*>(sQ + R * 128);        // [NW warps][R rows][64] partial O
  float* sScM = sScO + NW * R * 64;                            // [R][NW] row max (log2 units) per warp
  float* sScL = sScM + NW * R;                                 // [R][NW] row sum per warp
  float* sInO = sScL + NW * R;                                 // [RPO][NSP][64] FP32 O / l of the rows finished here
  float2* sInML = reinterpret_cast<float2*>(sInO + RPO * NSP * 64);  // [RPO][NSP] (m, l)
  float2* sRope = sInML + RPO * NSP;                           // [L][32] (cos, sin) at positions seq + i
  uint64_t* sBar = reinterpret_cast<uint64_t*>(sRope + L * 32);
  int* sSeq = reinterpret_cast<int*>(sBar + 1);                // SB_SPW: the request's length, for every thread
  int* sPte = reinterpret_cast<int*>(sBar + 2);                // ATT-055: [NI][NT] the speculative entries (cp.async)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int s = blockIdx.x % NS;  // cluster rank = window split
  const int u = blockIdx.x / NS;  // cluster = (block tokens j0 .. j0 + TB - 1, KV head h)
  const int h = u & 1, j0 = (u >> 1) * TB;
  const bool owner = s < NOWN;
  const bool isnt = NTC && s == NSC;  // the new-token CTA (verify, SB_NS9)
  const uint32_t bar = s2u(sBar);
  if constexpr (L == 1) {
    if (tid == 0 && owner) mbar_init_tx(bar, C_::INB);
    cluster_arrive_relaxed();  // waited for before the first remote store
  }

  // ---- 1. the request's length, and every load that does not need it, at once (all of it is cold in DRAM)
  // ATT-049: warp w gathers the KW keys it attends (keys kr + 8 i: one page-table line per warp at page size 1), chunk lc
  static_assert(KW == 8 * NI, "KFW: a warp gathers its own keys");
  const int kr = warp * KW + (lane >> 2), lc = lane & 3;
  constexpr int KS = 8;
  int pte[NI];  // the physical pages of this thread's window keys: page_table[b][position / page]
  // SB_SPW (decode and verify, ATT-055): thread 0 loads the length FIRST (a load issued ahead of this cold hop delays it ~700
  // clk); the window's entries (cp.async: see the header) are issued at once for the length the page table's width implies
  // (SGLang's FA3 metadata slices the page table to max(cache_seqlens) = seq + L at batch 1), page size 1, verified before the
  // gather (the exact path on a miss); decode issues them with the length (before the barrier), verify after it (measured,
  // ATT-055); every other load after the barrier.
  constexpr bool SPWC = SB_SPW != 0;  // ATT-055: the speculative window at decode and verify
  int seq_ld = 0, seq_g = 0;
  bool spec = false;
  if constexpr (SPWC) {
    if (tid == 0) seq_ld = __ldcg(seq_lens);
    seq_g = (pt_cols << page_log2) - L;
    spec = page_log2 == 0 && seq_g >= 0;  // CTA-uniform
    if constexpr (L > 1) __syncthreads();
    const int Cg = min(seq_g, W - 1);
    const int nkg = spec ? min(max(Cg - s * TK, 0), TK) : 0;
    const int baseg = seq_g - Cg + s * TK;
    // ATT-055: the entries go to shared memory by cp.async (their own completion group): on a hit the gather waits for them
    // only, not for the rest of the first wave (which shares one register scoreboard with register-loaded entries)
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      const int key = kr + KS * i;
      cp4(s2u(sPte + i * NT + tid), page_table + (key < nkg ? baseg + key : 0), key < nkg ? 4 : 0);
    }
    cp_commit();
    if constexpr (L == 1) __syncthreads();  // ATT-055: decode: the rest of the first wave after the length and the entries
  } else {
    seq_ld = __ldcg(seq_lens);  // coherent loads (ld.global.cg): ptxas keeps them above the fence below
  }
  const float kscale = __ldcg(k_scale_p), vscale = __ldcg(v_scale_p);
  const float ifq = __ldcg(inv_freq + ((NT - 1 - tid) & 31));  // the RoPE-table entries this thread computes
  uint4 qraw = make_uint4(0, 0, 0, 0);  // thread < 64 TB: token j0 + (tid >> 6), q head (tid >> 3) & 7, dims 8 (tid & 7)..
  if (tid < 64 * TB)
    qraw = __ldcg(reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(j0 + (tid >> 6)) * row_stride + h * 512) + (tid & 63));
  const int frow = s * RPO + warp;  // the row this warp finishes (owners, warp < RPO): token j0 + frow / 8, q head frow % 8
  const int fj = j0 + (frow >> 3), fq = h * 8 + (frow & 7);
  uint32_t graw = 0;  // its gate: dims 2 lane, 2 lane + 1
  if (owner && warp < RPO)
    graw = __ldcg(reinterpret_cast<const unsigned int*>(qkv + static_cast<size_t>(fj) * row_stride + 20 * 64 + fq * 64) + lane);
  // new tokens: the top 16 L threads (K: [NT - 16L, NT - 8L), V: [NT - 8L, NT)), 8 threads x 8 dims per token, apart
  // from the q-prologue warps
  const int kt = tid - (NT - 16 * L);
  const bool isv = kt >= 8 * L;
  const int kj = (kt & (8 * L - 1)) >> 3, kc8 = tid & 7;
  // decode: every CTA (its leader is known only after seq_lens); verify: the new-token CTA (SB_NS9) or every CTA (the owners
  // attend the new tokens)
  const bool kvload = kt >= 0 && (!NTC || isnt);
  uint4 kvraw = make_uint4(0, 0, 0, 0);
  int64_t newloc = 0;
  if (kvload) {
    kvraw = __ldcg(reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(kj) * row_stride + (16 + (isv ? 2 : 0) + h) * 64) + kc8);
  }

  int seq = seq_ld;
  bool hit = false;
  if constexpr (SPWC) {
    if (tid == 0) *sSeq = seq_ld;
    // a scheduling fence (every load above is issued before the first cp.async) and the length for every thread
    __syncthreads();
    seq = *sSeq;
    hit = spec && seq == seq_g;  // CTA- and cluster-uniform
  }

  // AD-032: verify: the mbarrier init (with its cluster fence) and the cluster arrive come behind the first wave: ahead of it they delay
  // the cold loads of the length and the page-table entries (v1 s -0.11 us; decode unmoved, so it keeps its order)
  if constexpr (L > 1) {
    if (tid == 0 && owner) mbar_init_tx(bar, C_::INB);
    cluster_arrive_relaxed();  // waited for before the first remote store
  }
  // ---- 2. the window from seq_lens, its page-table entries (all in flight together), then the gather
  const int C = min(seq, W - 1);
  const int nk = isnt ? 0 : min(max(C - s * TK, 0), TK);  // cached keys of this CTA (the new-token CTA: none)
  const int base = isnt ? seq : seq - C + s * TK;           // position of its slot 0 (the new-token CTA: token 0's)
  const int lead = L == 1 ? min(C / TK, NS - 1) : NS - 1;  // the CTA that attends (and stores) the new tokens
  const bool isl = s == lead;
  const int nslot = C - lead * TK;  // decode: the new token's slot, right after the last cached key
  if constexpr (SPWC) {  // ATT-055: the gather reads the entries from shared memory on both paths (one LDS definition: the
                         // gather never waits on the register scoreboard that the rest of the first wave shares)
    if (!hit) {  // the exact entries from seq (any page size; a page table wider than seq + L)
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int key = kr + KS * i;
        pte[i] = key < nk ? __ldcg(page_table + ((base + key) >> page_log2)) : 0;
      }
      __syncthreads();  // a scheduling fence (as below)
      cp_wait_all();    // the speculative copies have landed (same slots)
#pragma unroll
      for (int i = 0; i < NI; ++i) sPte[i * NT + tid] = pte[i];
    } else {
      cp_wait_all();  // a hit: only the entries' group is in flight here
    }
#pragma unroll
    for (int i = 0; i < NI; ++i) pte[i] = sPte[i * NT + tid];
  } else
  if (!SPWC || !hit) {  // the exact entries from seq (verify; any page size; a page table wider than seq + L)
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      const int key = kr + KS * i;
      pte[i] = key < nk ? __ldcg(page_table + ((base + key) >> page_log2)) : 0;
    }
    // a scheduling fence: every load above (the NI page-table entries, q, gate, scales, new K / V) is issued before the
    // first cp.async; without it ptxas sinks each entry's load to its row's cp.async and serializes NI DRAM trips
    __syncthreads();
  }
  {
    const int pmask = (1 << page_log2) - 1;
    const uint32_t k0 = s2u(sK), v0 = s2u(sV);
    if constexpr (L == 1) {  // AD-043: K and V in their own completion groups: the QK starts when K has landed
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int key = kr + KS * i;
        const bool skip = isl && key == nslot;
        const bool v = key < nk;
        const uint32_t row = v ? ((static_cast<uint32_t>(pte[i]) << page_log2) | static_cast<uint32_t>((base + key) & pmask)) : 0u;
        cp16p(k0 + swz(key, 4 * h + lc), kc + static_cast<size_t>(row) * ROWB + h * 64 + lc * 16, v ? 16 : 0, !skip);
      }
      cp_commit();
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int key = kr + KS * i;
        const bool skip = isl && key == nslot;
        const bool v = key < nk;
        const uint32_t row = v ? ((static_cast<uint32_t>(pte[i]) << page_log2) | static_cast<uint32_t>((base + key) & pmask)) : 0u;
        cp16p(v0 + swz(key, 4 * h + lc), vc + static_cast<size_t>(row) * ROWB + h * 64 + lc * 16, v ? 16 : 0, !skip);
      }
      cp_commit();
    } else {
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      const int key = kr + KS * i;
      // the new tokens' slots (decode leader: nslot; verify new-token CTA: 0 .. L-1) are written from registers below
      const bool skip = (L == 1 && isl && key == nslot) || (NTC && isnt && key < L);
      if (!SB_PCP && skip) continue;
      const bool v = key < nk;
      const uint32_t row = v ? ((static_cast<uint32_t>(pte[i]) << page_log2) | static_cast<uint32_t>((base + key) & pmask)) : 0u;
      const size_t go = static_cast<size_t>(row) * ROWB + h * 64 + lc * 16;  // cache rows < 2^32
      const uint32_t so = swz(key, 4 * h + lc);
      if constexpr (SB_PCP) {  // no branch in the loop: the skipped slots' copies are predicated off
        cp16p(k0 + so, kc + go, v ? 16 : 0, !skip);
        cp16p(v0 + so, vc + go, v ? 16 : 0, !skip);
      } else {
        cp16(k0 + so, kc + go, v ? 16 : 0);
        cp16(v0 + so, vc + go, v ? 16 : 0);
      }
    }
    cp_commit();
    }
  }

  // ---- 3. under the gather: the gate's sigmoid, RoPE tables, q (RMSNorm, RoPE) in f16, the new tokens' K / V
  float sg0 = 0.f, sg1 = 0.f;  // sigmoid(gate) of the finished row
  if (owner && warp < RPO) {
    sg0 = __frcp_rn(1.f + __expf(-__uint_as_float(graw << 16)));
    sg1 = __frcp_rn(1.f + __expf(-__uint_as_float(graw & 0xffff0000u)));
  }
  for (int x = NT - 1 - tid; x < 32 * L; x += NT) {  // from the top warps down (decode: the last warp)
    const float ang = __fmul_rn(static_cast<float>(seq + (x >> 5)), ifq);
    float sn, cs;
    rope_sincos(ang, &sn, &cs);
    sRope[x] = make_float2(cs, sn);
  }
  __syncthreads();
  if (tid < 64 * TB) {  // token t, q head hl of KV head h, dims 8 c8 .. 8 c8 + 7
    const int t = tid >> 6, hl = (tid >> 3) & 7, c8 = tid & 7;
    float x[8];
    bf16x8(qraw, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    const float r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
    uint32_t w[4];
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      const float2 cs = sRope[(j0 + t) * 32 + c8 * 4 + pi];
      const float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
      w[pi] = h2u(ev * cs.x - od * cs.y, ev * cs.y + od * cs.x);
    }
    const int c = c8 >> 1, ho = (c8 & 1) * 8;
    uint8_t* qd = sQ + (t * 8 + hl) * 128;
    *reinterpret_cast<uint2*>(qd + (((2 * c) ^ hl) << 4) + ho) = make_uint2(w[0], w[2]);
    *reinterpret_cast<uint2*>(qd + (((2 * c + 1) ^ hl) << 4) + ho) = make_uint2(w[1], w[3]);
  }
  uint32_t nw0 = 0, nw1 = 0;  // ATT-049: this thread's new K / V bytes (e4m3), stored to the cache at the CTA's end
  // the threads that store the block's new rows (one CTA per KV head): their cache slots are loaded once the rows have landed
  const bool nst = kvload && (NTC ? isnt : (L > 1 || isl)) && j0 == 0 && (L == 1 || (NTC ? isnt : s == NS - 1));
  if ((NTC ? isnt : (L > 1 || isl)) && warp >= (NT - 16 * L) / 32) {  // the new-token warps (whole warps: sumx8)
    float x[8];
    bf16x8(kvraw, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = sumx8(ss);
    const float r = isv ? 1.f : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float inv = 1.f / (isv ? vscale : kscale);
    const int jr = min(kj, L - 1);
    uint32_t w[2];
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
      if (!isv) {
        const float2 cs = sRope[jr * 32 + kc8 * 4 + pi];
        const float e2 = ev * cs.x - od * cs.y;
        od = ev * cs.y + od * cs.x;
        ev = e2;
      }
      const uint32_t pr = e4m3x2(ev * inv, od * inv);
      if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
    }
    if (kvload) {
      nw0 = w[0];  // ATT-049: stored to the cache at the CTA's end
      nw1 = w[1];
      const uint32_t so = L == 1 ? swz(nslot, 4 * h + (kc8 >> 1)) : swz(kj, 4 * h + (kc8 >> 1));
      uint8_t* sdst = (L == 1 || NTC ? (isv ? sV : sK) : (isv ? sXV : sXK)) + so + (kc8 & 1) * 8;
      *reinterpret_cast<uint2*>(sdst) = make_uint2(w[0], w[1]);
    }
  }
  cluster_wait();  // every CTA's mbarrier is initialized (arrived at kernel start: free here, under the gather)
  // ATT-049: the CTA barrier orders the prologue (sQ, the new tokens' rows written by other warps) under the gather; then
  // each warp waits only for its own K rows (every lane its copies, then a warp barrier for the others')
  __syncthreads();
  const int g = lane >> 2, t4 = lane & 3;
  const float qs = qk_log2 * kscale;
  uint32_t qb[TB][4][2];
#pragma unroll
  for (int t = 0; t < TB; ++t)
#pragma unroll
    for (int c2 = 0; c2 < 2; ++c2) {
      uint32_t r[4];
      ldsm4(s2u(sQ + (t * 8 + (lane & 7)) * 128 + (((4 * c2 + (lane >> 3)) ^ (lane & 7)) << 4)), r);
      qb[t][2 * c2][0] = r[0];
      qb[t][2 * c2][1] = r[1];
      qb[t][2 * c2 + 1][0] = r[2];
      qb[t][2 * c2 + 1][1] = r[3];
    }
  if constexpr (L == 1) { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); } else { cp_wait_all(); }
  __syncwarp();

  if (nst) newloc = __ldcg(reinterpret_cast<const long long*>(cache_loc) + kj);  // ATT-049: off the head's critical loads
  // ---- 4. attention, transposed: S^T = K Q^T (m16 = keys, n8 = the 8 q heads of KV head h, one n8 block per token),
  //         O^T += V^T P^T; each K / V fragment is converted once for the TB tokens
  const int lim0 = seq + j0 - W + 1;               // oldest position token j0 sees (token j0 + t: lim0 + t)
  const int nvalid = NTC && isnt ? L : nk + ((L == 1 && isl) ? 1 : 0);
  const bool full = nvalid == TK && base >= lim0 + TB - 1;  // CTA-uniform: every slot visible to all TB tokens
  float m[TB][2], l[TB][2], o[TB][4][4];
  if constexpr (L > 1) {  // AD-119 h16v: AD-108's f16 consumer at verify only; decode keeps the champion's code
  if (qs <= 2.0f) {
  // AD-108 (h16): S^T accumulated in f16, packed (key g | key g+8) x heads (2 t4 | 2 t4 + 1); packed softmax; P as f16 pairs;
  // exact FP32 row sums on the tensor core (pv_tile_h); FP32 O accumulators, partials and merge as before
  uint32_t sh[MT][TB][2];
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) qk_tile_h<TB>(sh[mi], s2u(sK), warp * KW + 16 * mi, h, lane, qb);
  if (!full) {
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int slot = warp * KW + 16 * mi + g + 8 * e2;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          // new-token CTA: slot i holds the block's token i (position seq + i), visible to tokens j >= i (causal)
          const bool ok = slot < nvalid && base + slot >= lim0 + t && (!NTC || !isnt || slot <= j0 + t);
          sh[mi][t][e2] = ok ? sh[mi][t][e2] : 0xfc00fc00u;  // (-inf, -inf): p = 0
        }
      }
  }
  uint32_t mh[TB];  // packed raw-score row max per (head 2 t4 | 2 t4 + 1)
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    mh[t] = hmax2u(sh[0][t][0], sh[0][t][1]);
#pragma unroll
    for (int mi = 1; mi < MT; ++mi) mh[t] = hmax2u(mh[t], hmax2u(sh[mi][t][0], sh[mi][t][1]));
  }
#pragma unroll
  for (int off = 4; off < 32; off <<= 1)
#pragma unroll
    for (int t = 0; t < TB; ++t) mh[t] = hmax2u(mh[t], __shfl_xor_sync(0xffffffffu, mh[t], off));
  const uint32_t qs2 = f2h2(qs);  // (qs, qs): the log2 scale (qs > 0 keeps the max)
  // m: row max in log2 units (FP32, for the merge), floored at -65504 (a fully masked warp: p = ex2(-inf) = 0)
  uint32_t nm2[TB];  // -(the same), packed
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const uint32_t m2 = hmax2u(hmul2u(mh[t], qs2), 0xfbfffbffu);
    const float2 mf = u2f(m2);
    m[t][0] = mf.x;
    m[t][1] = mf.y;
    nm2[t] = m2 ^ 0x80008000u;
  }
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      sh[mi][t][0] = ex2h2(hfma2u(sh[mi][t][0], qs2, nm2[t]));
      sh[mi][t][1] = ex2h2(hfma2u(sh[mi][t][1], qs2, nm2[t]));
    }
  // o: per token, O^T per 16-dim block c: (dim 16c+2g | 16c+2g+1) x (head 2t4 | 2t4+1)
  float lo[TB][4];    // the ones m-tile: row sums of the warp's keys for heads 2t4 | 2t4+1 (FP32; [2], [3] repeat them)
#pragma unroll
  for (int t = 0; t < TB; ++t) {
#pragma unroll
    for (int e = 0; e < 4; ++e) lo[t][e] = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[t][c][e] = 0.f;
  }
  if constexpr (L == 1) {  // AD-043: V landed
    cp_wait_all();
    __syncwarp();
  }
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) pv_tile_h<TB>(o, lo, sh[mi], s2u(sV), warp * KW + 16 * mi, h, lane);
  // l: complete over the warp's keys in every lane: no shuffle
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    l[t][0] = lo[t][0];
    l[t][1] = lo[t][1];
  }
  } else {
  float st[MT][TB][4];
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) qk_tile<TB>(st[mi], s2u(sK), warp * KW + 16 * mi, h, lane, qb);
#pragma unroll
  for (int t = 0; t < TB; ++t) m[t][0] = m[t][1] = -1e30f;
  if (full) {
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          m[t][e & 1] = fmaxf(m[t][e & 1], st[mi][t][e]);  // raw scores; the scale is folded into the exp
        }
  } else {
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int slot = warp * KW + 16 * mi + g + 8 * (e >> 1);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          // new-token CTA: slot i holds the block's token i (position seq + i), visible to tokens j >= i (causal)
          const bool ok = slot < nvalid && base + slot >= lim0 + t && (!NTC || !isnt || slot <= j0 + t);
          st[mi][t][e] = ok ? st[mi][t][e] : -INFINITY;
          m[t][e & 1] = fmaxf(m[t][e & 1], st[mi][t][e]);
        }
      }
  }
#pragma unroll
  for (int off = 4; off < 32; off <<= 1)
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      m[t][0] = fmaxf(m[t][0], __shfl_xor_sync(0xffffffffu, m[t][0], off));
      m[t][1] = fmaxf(m[t][1], __shfl_xor_sync(0xffffffffu, m[t][1], off));
    }
#pragma unroll
  for (int t = 0; t < TB; ++t) {  // -> log2 units (qs > 0 keeps the max; finite floor for fully masked warps)
    m[t][0] = fmaxf(m[t][0] * qs, -1e30f);
    m[t][1] = fmaxf(m[t][1] * qs, -1e30f);
  }
#pragma unroll
  for (int t = 0; t < TB; ++t) l[t][0] = l[t][1] = 0.f;
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      st[mi][t][0] = ex2(fmaf(st[mi][t][0], qs, -m[t][0]));
      st[mi][t][1] = ex2(fmaf(st[mi][t][1], qs, -m[t][1]));
      st[mi][t][2] = ex2(fmaf(st[mi][t][2], qs, -m[t][0]));
      st[mi][t][3] = ex2(fmaf(st[mi][t][3], qs, -m[t][1]));
      l[t][0] += st[mi][t][0] + st[mi][t][2];
      l[t][1] += st[mi][t][1] + st[mi][t][3];
    }
  }
#pragma unroll
  for (int t = 0; t < TB; ++t)
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[t][c][e] = 0.f;
  if constexpr (L == 1) {  // AD-043: V landed
    cp_wait_all();
    __syncwarp();
  }
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) pv_tile<TB>(o, st[mi], s2u(sV), warp * KW + 16 * mi, h, lane);
#pragma unroll
  for (int off = 4; off < 32; off <<= 1)
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      l[t][0] += __shfl_xor_sync(0xffffffffu, l[t][0], off);
      l[t][1] += __shfl_xor_sync(0xffffffffu, l[t][1], off);
    }
  }
  } else {
  float st[MT][TB][4];
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) qk_tile<TB>(st[mi], s2u(sK), warp * KW + 16 * mi, h, lane, qb);
#pragma unroll
  for (int t = 0; t < TB; ++t) m[t][0] = m[t][1] = -1e30f;
  if (full) {
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          m[t][e & 1] = fmaxf(m[t][e & 1], st[mi][t][e]);  // raw scores; the scale is folded into the exp
        }
  } else {
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int slot = warp * KW + 16 * mi + g + 8 * (e >> 1);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          // new-token CTA: slot i holds the block's token i (position seq + i), visible to tokens j >= i (causal)
          const bool ok = slot < nvalid && base + slot >= lim0 + t && (!NTC || !isnt || slot <= j0 + t);
          st[mi][t][e] = ok ? st[mi][t][e] : -INFINITY;
          m[t][e & 1] = fmaxf(m[t][e & 1], st[mi][t][e]);
        }
      }
  }
#pragma unroll
  for (int off = 4; off < 32; off <<= 1)
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      m[t][0] = fmaxf(m[t][0], __shfl_xor_sync(0xffffffffu, m[t][0], off));
      m[t][1] = fmaxf(m[t][1], __shfl_xor_sync(0xffffffffu, m[t][1], off));
    }
#pragma unroll
  for (int t = 0; t < TB; ++t) {  // -> log2 units (qs > 0 keeps the max; finite floor for fully masked warps)
    m[t][0] = fmaxf(m[t][0] * qs, -1e30f);
    m[t][1] = fmaxf(m[t][1] * qs, -1e30f);
  }
#pragma unroll
  for (int t = 0; t < TB; ++t) l[t][0] = l[t][1] = 0.f;
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      st[mi][t][0] = ex2(fmaf(st[mi][t][0], qs, -m[t][0]));
      st[mi][t][1] = ex2(fmaf(st[mi][t][1], qs, -m[t][1]));
      st[mi][t][2] = ex2(fmaf(st[mi][t][2], qs, -m[t][0]));
      st[mi][t][3] = ex2(fmaf(st[mi][t][3], qs, -m[t][1]));
      l[t][0] += st[mi][t][0] + st[mi][t][2];
      l[t][1] += st[mi][t][1] + st[mi][t][3];
    }
  }
#pragma unroll
  for (int t = 0; t < TB; ++t)
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[t][c][e] = 0.f;
  if constexpr (L == 1) {  // AD-043: V landed
    cp_wait_all();
    __syncwarp();
  }
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) pv_tile<TB>(o, st[mi], s2u(sV), warp * KW + 16 * mi, h, lane);
#pragma unroll
  for (int off = 4; off < 32; off <<= 1)
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      l[t][0] += __shfl_xor_sync(0xffffffffu, l[t][0], off);
      l[t][1] += __shfl_xor_sync(0xffffffffu, l[t][1], off);
    }
  }

  // ---- 5. the CTA's partial: merge the NW key-slice warps (smem), then send each row (O / l and (m, l), FP32) to
  //         the CTA that finishes it
  // [warp][row][64] with the column XOR 16 on rows whose (row >> 1) is odd: the 4 t4 lanes of a store hit 2 bank halves
  const int sx = (t4 & 1) << 4;
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    float* so = sScO + (warp * R + t * 8) * 64;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      *reinterpret_cast<float2*>(so + (2 * t4) * 64 + ((16 * c + 2 * g) ^ sx)) = make_float2(o[t][c][0], o[t][c][2]);
      *reinterpret_cast<float2*>(so + (2 * t4 + 1) * 64 + ((16 * c + 2 * g) ^ sx)) = make_float2(o[t][c][1], o[t][c][3]);
    }
    if (g == 0) {
      sScM[(t * 8 + 2 * t4) * NW + warp] = m[t][0];
      sScM[(t * 8 + 2 * t4 + 1) * NW + warp] = m[t][1];
      sScL[(t * 8 + 2 * t4) * NW + warp] = l[t][0];
      sScL[(t * 8 + 2 * t4 + 1) * NW + warp] = l[t][1];
    }
  }
  // verify: the row owners attend the block's new tokens for their rows here, in the time the later warps of their
  // SMSPs still spend on attention (q . k_i for i <= j over dims 2 lane, 2 lane + 1, warp-reduced; FP32)
  float xm = -1e30f, xl = 0.f, xo0 = 0.f, xo1 = 0.f;
  if constexpr (L > 1 && !NTC) {
    if (owner && warp < RPO) {
      const int t = frow >> 3, hl = frow & 7, jt = j0 + t, c8 = lane >> 2, pi = lane & 3;
      const float2 qv = u2f(*reinterpret_cast<const uint32_t*>(
          sQ + (t * 8 + hl) * 128 + ((((c8 >> 1) * 2 + (pi & 1)) ^ hl) << 4) + (c8 & 1) * 8 + (pi >> 1) * 4));
      const uint32_t kvo = (2 * lane) & 15;  // byte of dims 2 lane, 2 lane + 1 in their 16-B chunk
      float sc[L];
#pragma unroll
      for (int i = 0; i < L; ++i) {
        const float2 k2 = u2f(cvt_lo(*reinterpret_cast<const uint16_t*>(sXK + swz(i, 4 * h + (lane >> 3)) + kvo)));
        sc[i] = qv.x * k2.x + qv.y * k2.y;
      }
#pragma unroll
      for (int off = 1; off < 32; off <<= 1)
#pragma unroll
        for (int i = 0; i < L; ++i) sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], off);
#pragma unroll
      for (int i = 0; i < L; ++i) {
        sc[i] = i <= jt ? sc[i] * qs : -INFINITY;
        xm = fmaxf(xm, sc[i]);
      }
#pragma unroll
      for (int i = 0; i < L; ++i) {
        const float pv = ex2(sc[i] - xm);
        const float2 v2 = u2f(cvt_lo(*reinterpret_cast<const uint16_t*>(sXV + swz(i, 4 * h + (lane >> 3)) + kvo)));
        xl += pv;
        xo0 += pv * v2.x;
        xo1 += pv * v2.y;
      }
      }
  }
  __syncthreads();
  {
    constexpr int TPR = 64 / DPT;  // threads per row
    const int r = tid / TPR, d0 = (tid % TPR) * DPT;  // row r = token r / 8, q head r % 8 of KV head h
    float mw[NW], lw[NW];  // the warps' (m, l) of row r: vector loads, broadcast over the row's threads
#pragma unroll
    for (int k = 0; k < NW; k += 4) {
      const float4 a = *reinterpret_cast<const float4*>(sScM + r * NW + k);
      const float4 b = *reinterpret_cast<const float4*>(sScL + r * NW + k);
      mw[k] = a.x; mw[k + 1] = a.y; mw[k + 2] = a.z; mw[k + 3] = a.w;
      lw[k] = b.x; lw[k + 1] = b.y; lw[k + 2] = b.z; lw[k + 3] = b.w;
    }
    float M = mw[0];
#pragma unroll
    for (int w = 1; w < NW; ++w) M = fmaxf(M, mw[w]);
    float lsum = 0.f, acc[DPT];
#pragma unroll
    for (int d = 0; d < DPT; ++d) acc[d] = 0.f;
    const int cx = ((r >> 1) & 1) << 4;  // the store's column swizzle
    const float wself = ex2(sScM[r * NW + (tid % TPR) % NW] - M);  // warp (k % NW)'s weight, k = thread in the row
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float wt = __shfl_sync(0xffffffffu, wself, (lane & ~(TPR - 1)) | w);
      lsum += wt * lw[w];
      const float* src = sScO + (w * R + r) * 64;
      if constexpr (DPT >= 4) {
#pragma unroll
        for (int d4 = 0; d4 < DPT; d4 += 4) {
          const float4 v = *reinterpret_cast<const float4*>(src + ((d0 + d4) ^ cx));
          acc[d4] += wt * v.x;
          acc[d4 + 1] += wt * v.y;
          acc[d4 + 2] += wt * v.z;
          acc[d4 + 3] += wt * v.w;
        }
      } else {
        const float2 v = *reinterpret_cast<const float2*>(src + (d0 ^ cx));
        acc[0] += wt * v.x;
        acc[1] += wt * v.y;
      }
    }
    const float il = 1.f;  // ATT-049: unnormalized partial (O, with its (m, l)); the owner divides once
    const uint32_t dst = r / RPO, rr = r % RPO;
    const uint32_t rbar = mapa(bar, dst);
    const uint32_t ia = mapa(s2u(sInO + (rr * NSP + s) * 64 + d0), dst);
    if constexpr (DPT == 8) {
      st_async4(ia, acc[0] * il, acc[1] * il, acc[2] * il, acc[3] * il, rbar);
      st_async4(ia + 16, acc[4] * il, acc[5] * il, acc[6] * il, acc[7] * il, rbar);
    } else if constexpr (DPT == 4) {
      st_async4(ia, acc[0] * il, acc[1] * il, acc[2] * il, acc[3] * il, rbar);
    } else {
      st_async2(ia, __float_as_uint(acc[0] * il), __float_as_uint(acc[1] * il), rbar);
    }
    if (d0 == 0) st_async2(mapa(s2u(sInML + rr * NSP + s), dst), __float_as_uint(M), __float_as_uint(lsum), rbar);
  }

  if (nst) {  // ATT-049: the block's new rows into the cache (an opaque copy keeps the slot arithmetic here)
    int64_t nl = newloc;
    asm volatile("" : "+l"(nl));
    uint8_t* gdst = (isv ? vc : kc) + static_cast<size_t>(nl) * ROWB + h * 64 + kc8 * 8;
    *reinterpret_cast<uint2*>(gdst) = make_uint2(nw0, nw1);
  }
  // ---- 6. the rows this CTA finishes: (verify) the block's new tokens for the row, merge with the NS partials, v_scale,
  //         RMSNorm x sigmoid(gate) -> bf16
  if (owner && warp < RPO) {
    mbar_wait(bar, 0);
    const int rr = warp;
    const float2* mlr = sInML + rr * NSP;
    const float* orow = sInO + rr * NSP * 64 + 2 * lane;
    float2 f[NS];  // the NS partial rows' dims 2 lane, 2 lane + 1 (issued first, independent of the weights)
#pragma unroll
    for (int src = 0; src < NS; ++src) f[src] = *reinterpret_cast<const float2*>(orow + src * 64);
    float mm[NSP];  // every source's row max, broadcast loads (two (m, l) pairs per 16 B)
#pragma unroll
    for (int k = 0; k < NSP; k += 2) {
      const float4 v = *reinterpret_cast<const float4*>(mlr + k);
      mm[k] = v.x;
      mm[k + 1] = k + 1 < NS ? v.z : -INFINITY;  // an odd NS: the pad slot is never written
    }
#pragma unroll
    for (int w = 1; w < NS; w <<= 1)  // a register tree, no shuffles
#pragma unroll
      for (int k = 0; k + w < NS; k += 2 * w) mm[k] = fmaxf(mm[k], mm[k + w]);
    const float Mx = L > 1 && !NTC ? fmaxf(mm[0], xm) : mm[0];
    // ATT-049: unnormalized partials: source s's weight 2^(m_s - M), its mass l_s 2^(m_s - M) summed by a butterfly (power-of-2
    // NS: the lanes repeat every NS, log2 NS rounds; otherwise 5 rounds over zeros) beside the weighted sum
    float wl, wll;
    if constexpr ((NS & (NS - 1)) == 0) {
      const float2 mine = mlr[lane & (NS - 1)];
      wl = ex2(mine.x - Mx);
      wll = mine.y * wl;
    } else {
      const float2 mine = mlr[lane < NS ? lane : 0];
      wl = lane < NS ? ex2(mine.x - Mx) : 0.f;
      wll = lane < NS ? mine.y * wl : 0.f;
    }
    constexpr int WR = (NS & (NS - 1)) == 0 ? NS : 32;
    float wsum = wll;
#pragma unroll
    for (int off = 1; off < WR; off <<= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
    float y0 = 0.f, y1 = 0.f;
    if constexpr (L > 1 && !NTC) {  // the new tokens' partial is unnormalized: weight 2^(m_x - M), mass l_x
      const float ex = ex2(xm - Mx);
      y0 = ex * xo0;
      y1 = ex * xo1;
      wsum += ex * xl;
    }
    if constexpr (L == 1 && NS == 16) {
      float z0[4] = {0.f,0.f,0.f,0.f}, z1[4] = {0.f,0.f,0.f,0.f};
#pragma unroll
      for (int src = 0; src < NS; ++src) {
        const float w = __shfl_sync(0xffffffffu, wl, src);
        z0[src & 3] += w * f[src].x;
        z1[src & 3] += w * f[src].y;
      }
      y0 = (z0[0] + z0[1]) + (z0[2] + z0[3]);
      y1 = (z1[0] + z1[1]) + (z1[2] + z1[3]);
    } else {
#pragma unroll
      for (int src = 0; src < NS; ++src) {
        const float w = __shfl_sync(0xffffffffu, wl, src);
        y0 += w * f[src].x;
        y1 += w * f[src].y;
      }
    }
    // the RMSNorm sum of squares on the unscaled row, under the reciprocal: ss(y sc) = sc^2 ss(y)
    float uu = y0 * y0 + y1 * y1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) uu += __shfl_xor_sync(0xffffffffu, uu, off);
    if (vscale > 1099511627776.f) {
      const float sc = vscale * rcp_row(wsum);
      y0 *= sc;
      y1 *= sc;
      const float ss = uu * (sc * sc);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(fj) * 1024 + fq * 64 + 2 * lane) =
        __floats2bfloat162_rn(y0 * rn * sg0, y1 * rn * sg1);
      return;
    }
    const float vs2 = (vscale * vscale) * (1.f / 64.f);
    const float epsm = (wsum * wsum) * 1e-5f;
    const float rn = vscale * rsqrtf(fmaf(uu, vs2, epsm));
    __nv_bfloat162 o2 = __floats2bfloat162_rn(y0 * rn * sg0, y1 * rn * sg1);
    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(fj) * 1024 + fq * 64 + 2 * lane) = o2;
  }
}

#ifndef SB_NWD
#define SB_NWD 4  // warps per CTA, decode
#endif
#ifndef SB_NWV
#define SB_NWV 8  // warps per CTA, verify
#endif
#ifndef SB_TBV
#define SB_TBV 2  // block tokens per CTA, verify
#endif

template <int L, int NS, int NW, int TB>
void launch(const torch::Tensor& qkv, int64_t row_stride, const torch::Tensor& seq_lens, const torch::Tensor& cache_loc,
            const torch::Tensor& page_table, const torch::Tensor& k_cache, const torch::Tensor& v_cache,
            const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
            const torch::Tensor& out, int page_log2, int W, float qk_log2) {
  auto kern = sb_kernel<L, NS, NW, TB>;
  constexpr size_t smem = Cfg<L, NS, NW, TB>::SMEM;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(L / TB * 2 * NS));
  cfg.blockDim = dim3(32 * NW);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr1[1];
  attr1[0].id = cudaLaunchAttributeClusterDimension;
  attr1[0].val.clusterDim.x = (unsigned)NS;
  attr1[0].val.clusterDim.y = 1;
  attr1[0].val.clusterDim.z = 1;
  cfg.attrs = attr1;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)row_stride,
                                    seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(), page_table.data_ptr<int>(),
                                    (int)page_table.stride(0), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
                                    reinterpret_cast<uint8_t*>(v_cache.data_ptr()), k_scale.data_ptr<float>(),
                                    v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), page_log2, W, qk_log2,
                                    (int)page_table.size(1)));
}

}  // namespace
}  // namespace SB_NS

void SB_ENTRY(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc,
              torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
              torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t page_log2,
              int64_t W, int64_t nsplit, double qk_log2) {
  if (L == 1)
    SB_NS::launch<1, 16, SB_NWD, 1>(qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale,
                                    inv_freq, out, (int)page_log2, (int)W, (float)qk_log2);
  else
    SB_NS::launch<8, SB_NS9 ? 9 : 8, SB_NWV, SB_TBV>(qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache,
                                                     k_scale, v_scale, inv_freq, out, (int)page_log2, (int)W, (float)qk_log2);
}



'''


_SB_CPP = (r"""void sliding_b1(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2);""")


SB_VERIFY_SPLITS = 8  # window splits per verify cluster over the cached window (+ the new-token CTA: ATT-020 SB_NS9)
# ATT-020 options in _SB_SRC, chosen in the lab (3 twin-controlled benches on 3 GPUs): SB_NS9 = 1 (verify 1 sliding
# -0.23 us vs an identical-code twin); SB_QK2, SB_FRCP = 0 (no gain beyond the module-placement noise). r49: SB_PCP = 1 (the
# branch-free gather issue): verify 1 sliding -0.18 us (slim screens, 2 GPUs, 3 builds per arm, bitwise), decode 1 sliding +-0.03.


_SB = {}


def _sb_ext():
    if "ext" not in _SB:
        _SB["ext"] = load_inline(
            name="ad032_v2_sb_" + hashlib.sha1(_SB_SRC.encode()).hexdigest()[:12], cpp_sources=_SB_CPP,
            cuda_sources=_SB_SRC, functions=["sliding_b1"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _SB["ext"]


def _sb_ok(cfg):
    page = cfg["page_size"]
    return (cfg["batch"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 1 < cfg["window"] <= 2048 and cfg["rope_theta"] > 0 and cfg["q_len"] in (1, 8)
            and page > 0 and (page & (page - 1)) == 0)


def _sliding_b1(data, cfg, nsplit=None):
    length = cfg["q_len"]
    qkv = data["qkv"].view(length, -1)
    device = qkv.device
    out = torch.empty((1, length, 16 * 64), dtype=torch.bfloat16, device=device)
    ns = 16 if length == 1 else (nsplit or SB_VERIFY_SPLITS)  # the extension runs verify on 8 splits
    _sb_ext().sliding_b1(qkv, qkv.stride(0), data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"],
                         data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], 64, device), out,
                         length, cfg["page_size"].bit_length() - 1, cfg["window"], ns,
                         cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# ATT-004: B = 1 full-attention layers in ONE kernel per call (CUDA)

# Shared readable helpers; concatenation preserves both CUDA sources exactly.
_B1_COMMON_SRC = r'''// ATT-004: B = 1 full-attention layers, one kernel per call (decode and the 8-token verify block).
// Every CTA: q RMSNorm -> e4m3 in shared memory; a fixed share of the page table's width W (a shape), its first tiles'
// page-table entries issued at entry together with the length (tokens >= the length are masked; an equal share of the
// length when the table is more than twice as wide); the block's new K/V rows built in the CTA that owns them, stored to
// the cache and attended from shared memory (never reread); warp-specialized split-KV attention over whole 128 B cache
// rows (both kv heads); one FP32 partial (O, m, l) per CTA, published by a release-add on an arrival counter. Row-owner
// CTAs (the grid is one CTA per SM, all co-resident) wait for every arrival, merge their row over every partial (FP32,
// fixed order) and apply v_scale, RMSNorm x sigmoid(gate). The owners' acks return the counter to zero inside every
// call. Every accumulator, row sum, running (m, l) and partial is FP32; e4m3 / f16 appear only as MMA operands (q, K,
// P, V) and in the FP8 cache.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

namespace b1p8 {  // ATT-047: this build's own symbols (never shared with a v31 build)

#define DEV __device__ __forceinline__
constexpr int TN = 128;          // tokens per tile
constexpr unsigned FM = 0xffffffffu;
constexpr int PST = 68;          // floats per partial row: 64 dims, m (log2 units), l, 2 pad
constexpr float EPS = 1e-5f;

struct Args {
  const __nv_bfloat16* qkv;  // [L][qkv_stride]: q (16 x 64) | k (2 x 64) | v (2 x 64) | gate (16 x 64)
  const long long* loc;      // cache_loc [L]
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;             // page table [max_pages]
  const int* seq;            // cache_seqlens [1] (the block's new tokens included)
  const float* ks;
  const float* vs;
  float* part;               // FP32 partials (64 dims per row): decode [16 rows][G][PST], verify [G][128 rows][PST]
  int* mk;                   // [0]: the arrival counter, zero at entry and at exit of every call (the last row
                             // owner's acknowledgement resets it)
  int* flags;                // lab scratch (timeline stamps of lab builds)
  __nv_bfloat16* out;        // [L][16 x 64]
  int W;                     // page-table width in tokens
  int sh, rm;                // W / grid, W % grid: CTA c's share of W starts at c sh + min(c, rm) (no division)
  int page, qkv_stride, nown;
  int depth;                 // producer: issue tile g only after tile g - depth has landed (0: as the ring allows)
  int warm;                  // producer: touch the epilogue's global lines once its tiles have landed
  float qk_scale;            // sm_scale x qk_scale_factor x log2(e)
  int Lr;                    // ATT-034: real tokens of a padded verify block (b1_ver PADL instances; 8 token slots)
};


#define CST(i) do {} while (0)
#define FST(id) do {} while (0)
DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cpa16(uint32_t d, const void* s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
}
DEV void cpa16s(uint32_t d, const void* s, int bytes) {  // bytes 16 or 0 (zero fill, nothing read)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(bytes) : "memory");
}
DEV void cpa4(uint32_t d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(s) : "memory");
}
DEV void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEV void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
DEV void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
DEV void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
DEV uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
DEV uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
DEV void sts128(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void sts64(uint32_t addr, uint32_t x, uint32_t y) {
  asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(addr), "r"(x), "r"(y) : "memory");
}
DEV void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
// bytes (x0, x1, x2, x3) as e4m3, x0 in the lowest byte
DEV uint32_t pk4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// loads of the call's inputs, issued where written (volatile: never sunk below their first use)
DEV int ldg_s32(const int* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(v) : "l"(p)); return v; }
DEV float ldg_f32(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(v) : "l"(p)); return v; }
DEV long long ldg_s64(const long long* p) { long long v; asm volatile("ld.global.nc.s64 %0, [%1];\n" : "=l"(v) : "l"(p)); return v; }
DEV uint32_t ldg_u32(const void* p) { uint32_t v; asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(p)); return v; }
DEV uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_relaxed(int* p, int v) { asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEV void st_release(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEV void bf16x8(const uint4& r, float (&x)[8]) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}



// ===================================================================================================================
// Decode (q_len 1), warp-specialized: warps 4-7 = producer warpgroup (cp.async of whole 128 B rows into a ring of S
// stages of 128 tokens x [K 16 KB | V 16 KB], XOR-swizzled; completion per stage on a "full" mbarrier; page-table
// entries through its own cp.async ring PF = S tiles ahead; issuing as soon as its entries land), warps 0-3 = consumer
// warpgroup (att_kern<1>'s consumer: warp w owns tokens 32w..32w+31 of every tile and all 16 rows, block-diagonal Q
// over the two kv heads, QK and P.V on mma.sync e4m3, P.V transposed so P^T comes straight from the score registers,
// P scaled by 2^8, FP32 row sums of the FP32 exps), releasing each stage on an "empty" mbarrier. The new token's rows
// are read by the consumers from shared memory (ldmatrix row addresses); its stage row is zero-filled.
DEV void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  }
}
// the barrier's phase completes once all of this thread's earlier cp.async copies have landed (count = producer threads)
DEV void cpa_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
// one bulk (TMA) copy global -> shared, completion counted in bytes on the mbarrier
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}


// cp.async of 16 B with an L2 128 B prefetch: the other 64 B of the cache line are the partner CTA's (head split)
DEV void cpa16h(uint32_t d, const void* s, int bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(bytes) : "memory");
}
DEV void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
DEV void st_release_s32(int* p, int v) { asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEV void red_add_s32(int* p, int v) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }

// the warp's max of x in one redux.sync (an order-preserving map of floats onto signed integers)
DEV float warp_max_f32(float x) {
  int k = __float_as_int(x);
  k ^= (k >> 31) & 0x7fffffff;
  int r;
  asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;\n" : "=r"(r) : "r"(k));
  r ^= (r >> 31) & 0x7fffffff;
  return __int_as_float(r);
}

// Row owner, NW warps (NI partials each, at most 2 per lane): every CTA's partial is published (the counter reached G,
// seen by the caller), so each lane loads its partials' (m, l) and the warp their 64 dims (2 per lane) into registers,
// every load at once; the merge runs from registers in a fixed order (deterministic): the max, one weight per partial,
// the weighted sums, the NW warps in order; v_scale, RMSNorm x sigmoid(gate), bf16.
// pdata: row r of CTA 0's partial (64 dims, then m, l); ostride: floats from one CTA's row r to the next.
template <int NI, int NW>
DEV void owner_row(const Args& a, int r, int G, const float* pdata, long long ostride, float* sXo, float vsc,
                   uint32_t graw, int w, int wfin, int lane, int bar) {
  static_assert(NI <= 64, "at most two partials per lane");
  const int cc0 = w + NW * lane, cc1 = w + NW * (lane + 32);  // this lane's (m, l) slots i = lane, lane + 32
  const bool has0 = lane < NI && cc0 < G, has1 = lane + 32 < NI && cc1 < G;
  float2 ml0 = make_float2(-1e30f, 0.f), ml1 = make_float2(-1e30f, 0.f);
  if (has0) ml0 = __ldcg(reinterpret_cast<const float2*>(pdata + (long long)cc0 * ostride + 64));
  if (has1) ml1 = __ldcg(reinterpret_cast<const float2*>(pdata + (long long)cc1 * ostride + 64));
  float2 v[NI];
#pragma unroll
  for (int i = 0; i < NI; ++i)
    v[i] = (w + NW * i < G) ? __ldcg(reinterpret_cast<const float2*>(pdata + (long long)(w + NW * i) * ostride) + lane)
                            : make_float2(0.f, 0.f);
  const float M = warp_max_f32(fmaxf(ml0.x, ml1.x));
  const float w0 = has0 ? ex2(ml0.x - M) : 0.f, w1 = has1 ? ex2(ml1.x - M) : 0.f;
  float L = w0 * ml0.y + w1 * ml1.y;
#pragma unroll
  for (int o = 16; o; o >>= 1) L += __shfl_xor_sync(FM, L, o);
  float x0 = 0.f, x1 = 0.f;
#pragma unroll
  for (int i = 0; i < NI; ++i) {  // fixed order
    const float wb = __shfl_sync(FM, i < 32 ? w0 : w1, i & 31);
    x0 = fmaf(wb, v[i].x, x0);
    x1 = fmaf(wb, v[i].y, x1);
  }
  float* sXw = sXo + w * PST;
  *reinterpret_cast<float2*>(sXw + 2 * lane) = make_float2(x0, x1);
  if (lane == 0) *reinterpret_cast<float2*>(sXw + 64) = make_float2(M, L);
  named_bar(bar, 32 * NW);
  if (w == wfin) {
    float Mt = -1e30f;
#pragma unroll
    for (int k = 0; k < NW; ++k) Mt = fmaxf(Mt, sXo[k * PST + 64]);
    float y0 = 0.f, y1 = 0.f, l = 0.f;
#pragma unroll
    for (int k = 0; k < NW; ++k) {  // fixed order
      const float s = ex2(sXo[k * PST + 64] - Mt);
      const float2 u = *reinterpret_cast<const float2*>(sXo + k * PST + 2 * lane);
      y0 = fmaf(s, u.x, y0);
      y1 = fmaf(s, u.y, y1);
      l = fmaf(s, sXo[k * PST + 65], l);
    }
    const float inv = __fdividef(vsc, l);
    y0 *= inv;
    y1 *= inv;
    float ss = y0 * y0 + y1 * y1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(FM, ss, o);
    const float rr = rsqrtf(ss * (1.f / 64.f) + EPS);
    const float g0 = __uint_as_float(graw << 16), g1 = __uint_as_float(graw & 0xffff0000u);
    *reinterpret_cast<__nv_bfloat162*>(a.out + r * 64 + 2 * lane) =
        __floats2bfloat162_rn(__fdividef(y0 * rr, 1.f + __expf(-g0)), __fdividef(y1 * rr, 1.f + __expf(-g1)));
  }
}

template <int S, bool P1>
__global__ void __launch_bounds__(256, 1) b1_dec(const Args a) {
  constexpr int SST = 32768, PF = S;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sKV = smem;                                            // S x [K 16 KB | V 16 KB]
  int* sIdx = reinterpret_cast<int*>(smem + S * SST);             // PF x 128 entries, [row group][8]
  uint64_t* bars = reinterpret_cast<uint64_t*>(sIdx + PF * TN);   // full[S], empty[S]
  uint8_t* sQ = reinterpret_cast<uint8_t*>(bars + 2 * S);        // 16 heads x 64 e4m3
  uint8_t* sNew = sQ + 1024;                                      // the new token: K row 128 B | V row 128 B
  float* sM = reinterpret_cast<float*>(sNew + 256);               // 4 warps x 16 rows
  float* sL = sM + 64;
  float* sMg = sL + 64;                                           // owner: 8 warps x PST
  const uint32_t barF = su32(bars), barE = barF + 8 * S;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = blockIdx.x, G = gridDim.x;
  const bool prod = warp >= 4;
  const bool owner = c < a.nown;  // merges row (q head) c with all 8 warps once every CTA's partial has arrived

  // ---- entry: this CTA's first page-table entries first (no division, nothing waited on before they are issued),
  // then every other independent load
  int lo = (c * a.sh + min(c, a.rm)) * TN;
  int hi = min(a.W, lo + (a.sh + (c < a.rm ? 1 : 0)) * TN);
  // producer thread (pr0, pch) loads the entry of row pr0 + 16 pch of a tile and later reads rows pr0 + 16 j
  const int ptid = tid - 128, pch = ptid & 7, pr0 = ptid >> 3;
  auto issue_idx = [&](int g, int slot, int lo_, int hi_) {
    const int tt = lo_ + g * TN + pr0 + 16 * pch;
    if (tt < hi_) cpa4(su32(sIdx + slot * TN + pr0 * 8 + pch), a.pt + (P1 ? tt : tt / a.page));
  };
  if (prod) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {  // before the length is known: hi may pass it
      issue_idx(p, p, lo, hi);
      cpa_commit();
    }
  }
  const int T = ldg_s32(a.seq);
  uint4 qr = make_uint4(0u, 0u, 0u, 0u), nr = make_uint4(0u, 0u, 0u, 0u);
  long long loc0 = 0;
  uint32_t graw = 0u;
  if (!prod) {
    qr = ldg16(a.qkv + tid * 8);  // q head tid / 8, dims 8 (tid % 8) ..
    if (warp == 0) {
      nr = ldg16(a.qkv + 1024 + lane * 8);  // lanes 0-15: new K (2 heads x 64), 16-31: new V
      loc0 = ldg_s64(a.loc);
    }
  } else if (owner && warp == 4) {
    graw = ldg_u32(a.qkv + 1280 + c * 64 + 2 * lane);  // gate of row (q head) c, dims 2 lane, 2 lane + 1
  }
  const float ksc = ldg_f32(a.ks), vsc = ldg_f32(a.vs);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      mbar_init(barF + 8 * s, 128);
      mbar_init(barE + 8 * s, 4);
    }
  }
  __syncthreads();  // mbarriers initialized (early: the producer starts as soon as its entries land)

  // ---- the length
  if (2 * T < a.W) {  // the table is much wider than the sequence: an equal share of the length instead
    const int nt = (T + TN - 1) / TN;
    const int sh = nt / G, rm = nt % G;
    lo = (c * sh + min(c, rm)) * TN;
    hi = min(T, lo + (sh + (c < rm ? 1 : 0)) * TN);
    if (prod) {
      cpa_wait<0>();
#pragma unroll
      for (int p = 0; p < PF; ++p) {
        issue_idx(p, p, lo, hi);
        cpa_commit();
      }
    }
  }
  const int hiE = min(hi, T);
  const int span = max(hiE - lo, 0);
  const int ntiles = (span + TN - 1) / TN;
  const int tnew = T - 1;  // the block's new token
  const bool mine = lo <= tnew && tnew < hiE;

  if (prod) {
    // -------------------------------------------------------------------------------------------------- producer
    {
      const uint32_t dst0 = su32(sKV) + pr0 * 128 + ((pch ^ (pr0 & 7)) << 4);
      const uint8_t* kb = a.kc + pch * 16;
      const uint8_t* vb = a.vc + pch * 16;
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; g < ntiles; ++g) {
        cpa_wait<PF - 1>();  // tile g's entries (its group) have landed
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        if (a.depth && g >= a.depth) {  // landing-gated issue: tile g - depth has landed
          const int gd = g - a.depth;
          mbar_wait(barF + 8 * (gd % S), (gd / S) & 1);
        }
        const int t0 = lo + g * TN, n = min(TN, hiE - t0);
        const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * TN + pr0 * 8);
        const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * TN + pr0 * 8 + 4);
        const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
        const uint32_t d0 = dst0 + stg * SST;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int i = pr0 + 16 * j, tok = t0 + i;
          const bool ok = i < n && tok != tnew;  // the new token's row: zero-filled here, read from sNew
          const int e = ok ? ea[j] : 0;
          // 32-bit byte offsets: the host routes caches of 4 GB or more elsewhere
          const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)(tok & (a.page - 1))) * 128u;
          cpa16s(d0 + j * 2048, kb + off, ok ? 16 : 0);
          cpa16s(d0 + j * 2048 + 16384, vb + off, ok ? 16 : 0);
        }
        cpa_arrive(barF + 8 * stg);
        __syncwarp();  // every lane of the row group read this slot before it is refilled
        issue_idx(g + PF, slot, lo, hiE);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
      cpa_wait<0>();
      // the epilogue's first global accesses (this CTA's 16 partial rows, the counter, the owner's output row):
      // touched now, while the consumers finish, so their address translations are warm when needed
      if (a.warm) {  // the partial's 16 rows (3 lines each: 272 B), the counter, the owner's output row
        if (ptid < 48) prefetch_l2(a.part + ((long long)(ptid / 3) * G + c) * PST + (ptid % 3) * 32);
        if (ptid == 48) prefetch_l2(a.mk);
        if (ptid == 49 && owner) prefetch_l2(a.out + c * 64);
      }
    }
    if (!owner) return;
    named_bar(3, 256);  // every CTA's partial has arrived (the consumers' thread 0 saw the count)
    owner_row<17, 8>(a, c, G, a.part + (long long)c * G * PST, PST, sMg, vsc, graw, warp, 4, lane, 3);
    return;
  }

  // ---------------------------------------------------------------------------------------------------- consumers
  {
    // q: RMSNorm over each head's 64 dims, rounded to e4m3 (the 5.473 factor is folded into the softmax scale)
    float x[8];
    bf16x8(qr, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FM, ss, 1);
    ss += __shfl_xor_sync(FM, ss, 2);
    ss += __shfl_xor_sync(FM, ss, 4);
    const float r = rsqrtf(ss * (1.f / 64.f) + EPS);
    sts64(su32(sQ + tid * 8), pk4(x[0] * r, x[1] * r, x[2] * r, x[3] * r), pk4(x[4] * r, x[5] * r, x[6] * r, x[7] * r));
    // the new token's K/V rows: built here, stored to the cache, attended from shared memory (never reread)
    if (mine && warp == 0) {
      bf16x8(nr, x);
      ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(FM, ss, 1);
      ss += __shfl_xor_sync(FM, ss, 2);
      ss += __shfl_xor_sync(FM, ss, 4);
      const float rk = (lane < 16) ? rsqrtf(ss * (1.f / 64.f) + EPS) / ksc : 1.f / vsc;
      const uint32_t w0 = pk4(x[0] * rk, x[1] * rk, x[2] * rk, x[3] * rk);
      const uint32_t w1 = pk4(x[4] * rk, x[5] * rk, x[6] * rk, x[7] * rk);
      sts64(su32(sNew + lane * 8), w0, w1);
      *reinterpret_cast<uint2*>((lane < 16 ? a.kc : a.vc) + loc0 * 128 + (lane & 15) * 8) = make_uint2(w0, w1);
    }
  }
  named_bar(1, 128);  // sQ and sNew written
  const int sw = lane & 7, mi = lane >> 3, a4 = lane & 3, g4 = lane >> 2;
  uint32_t qa[8];
  {
    const uint32_t q = su32(sQ) + g4 * 64 + a4 * 4;
    qa[0] = lds32(q);
    qa[1] = lds32(q + 16);
    qa[2] = lds32(q + 32);
    qa[3] = lds32(q + 48);
    qa[4] = lds32(q + 512);
    qa[5] = lds32(q + 528);
    qa[6] = lds32(q + 544);
    qa[7] = lds32(q + 560);
  }
  const float qks = a.qk_scale * ksc;
  const uint32_t sN = su32(sNew);
  float mrow[2] = {-1e30f, -1e30f}, lrow[2] = {0.f, 0.f};
  float acc[8][4];
#pragma unroll
  for (int g = 0; g < 8; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;
  int stg = 0, ph = 0;
#pragma unroll 1
  for (int k = 0; k < ntiles; ++k) {
    mbar_wait(barF + 8 * stg, ph);
    {
      const int t0 = lo + k * TN;
      const int n = min(TN, hiE - t0);
      // the new token's row among this warp's 32 (only in the CTA that owns it: elsewhere sNew is never written,
      // and a masked row's V still enters P.V, where 0 x a stale NaN byte would be NaN)
      const int nk = mine ? tnew - t0 - warp * 32 : -1000;
      const uint32_t sK = su32(sKV + stg * SST);
      const uint32_t sV = sK + 16384;
      float s[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
      const uint32_t kb = sK + (warp * 32 + sw) * 128;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool nj = nk == j * 8 + sw;
        uint32_t b0, b1, b2, b3;
        ldsm4(nj ? sN + mi * 16 : kb + j * 1024 + ((mi ^ sw) << 4), b0, b1, b2, b3);
        mma8(s[j], qa[0], 0u, qa[1], 0u, b0, b1);
        mma8(s[j], qa[2], 0u, qa[3], 0u, b2, b3);
        ldsm4(nj ? sN + 64 + mi * 16 : kb + j * 1024 + (((4 + mi) ^ sw) << 4), b0, b1, b2, b3);
        mma8(s[j], 0u, qa[4], 0u, qa[5], b0, b1);
        mma8(s[j], 0u, qa[6], 0u, qa[7], b2, b3);
      }
      if (n < TN) {
        const int tb = warp * 32 + a4 * 2;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (tb + j * 8 + e >= n) { s[j][e] = -INFINITY; s[j][2 + e] = -INFINITY; }
      }
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
        mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(FM, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(FM, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FM, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FM, mx1, 2));
      const float mn0 = fmaxf(mrow[0], mx0 * qks), mn1 = fmaxf(mrow[1], mx1 * qks);
      const float al0 = ex2(mrow[0] - mn0), al1 = ex2(mrow[1] - mn1);
      mrow[0] = mn0;
      mrow[1] = mn1;
      const float nb0 = 8.f - mn0, nb1 = 8.f - mn1;  // P scaled by 2^8: e4m3 keeps 8 more binades of small weights
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          s[j][e] = ex2(fmaf(s[j][e], qks, nb0));
          s[j][2 + e] = ex2(fmaf(s[j][2 + e], qks, nb1));
          ps0 += s[j][e];
          ps1 += s[j][2 + e];
        }
      }
      lrow[0] = lrow[0] * al0 + ps0;
      lrow[1] = lrow[1] * al1 + ps1;
      if (__any_sync(FM, (al0 != 1.f) || (al1 != 1.f))) {  // rescale only when a running max moved
        const int src = a4 * 8;
        const float a00 = __shfl_sync(FM, al0, src), a01 = __shfl_sync(FM, al0, src + 4);
        const float a10 = __shfl_sync(FM, al1, src), a11 = __shfl_sync(FM, al1, src + 4);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          acc[g][0] *= a00; acc[g][1] *= a01; acc[g][2] *= a00; acc[g][3] *= a01;
          acc[g + 4][0] *= a10; acc[g + 4][1] *= a11; acc[g + 4][2] *= a10; acc[g + 4][3] *= a11;
        }
      }
      // O^T += V^T P^T: A = V^T (16 dims x 32 tokens per chunk; ldmatrix.trans + byte permutes, token order
      // 2a, 2a+1, 8+2a, 9+2a per 16), B = P^T straight from the score accumulators in the same token order
      const uint32_t pb0 = pk4(s[0][0], s[0][1], s[1][0], s[1][1]);
      const uint32_t pb1 = pk4(s[2][0], s[2][1], s[3][0], s[3][1]);
      const uint32_t pc0 = pk4(s[0][2], s[0][3], s[1][2], s[1][3]);
      const uint32_t pc1 = pk4(s[2][2], s[2][3], s[3][2], s[3][3]);
      const bool nv = nk == mi * 8 + sw;
      const uint32_t vb = nv ? sN + 128 : sV + (warp * 32 + mi * 8 + sw) * 128;
      const int vx = nv ? 0 : sw;  // sNew's row is not swizzled
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(vb + ((g ^ vx) << 4), r0, r1, r2, r3);
        const uint32_t x0 = prmt(r0, r1, 0x6420u), x1 = prmt(r0, r1, 0x7531u);
        const uint32_t x2 = prmt(r2, r3, 0x6420u), x3 = prmt(r2, r3, 0x7531u);
        if (g < 4) mma8(acc[g], x0, x1, x2, x3, pb0, pb1);
        else mma8(acc[g], x0, x1, x2, x3, pc0, pc1);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * stg);
    if (++stg == S) { stg = 0; ph ^= 1; }
  }

  // ---- the CTA's partial: per-warp states merged in a fixed order (deterministic); consumers only (named barrier 1)
  {
    float lt0 = lrow[0], lt1 = lrow[1];
    lt0 += __shfl_xor_sync(FM, lt0, 1);
    lt0 += __shfl_xor_sync(FM, lt0, 2);
    lt1 += __shfl_xor_sync(FM, lt1, 1);
    lt1 += __shfl_xor_sync(FM, lt1, 2);
    if (a4 == 0) {
      sM[warp * 16 + g4] = mrow[0];
      sM[warp * 16 + 8 + g4] = mrow[1];
      sL[warp * 16 + g4] = lt0;
      sL[warp * 16 + 8 + g4] = lt1;
    }
    named_bar(1, 128);  // also: every tile is consumed, the ring is the merge scratch now
    float* scr = reinterpret_cast<float*>(sKV) + warp * (16 * PST);
    const int h0 = 2 * a4;
    float f[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = (k >> 1) * 8 + h0 + (k & 1);
      const float M = fmaxf(fmaxf(sM[row], sM[16 + row]), fmaxf(sM[32 + row], sM[48 + row]));
      f[k] = ex2(sM[warp * 16 + row] - M);
    }
    const int de = 2 * g4;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int hb = (g >> 2) * 8, d = (g & 3) * 16 + de, kk = (g >> 2) * 2;
      *reinterpret_cast<float2*>(scr + (hb + h0) * PST + d) = make_float2(acc[g][0] * f[kk], acc[g][2] * f[kk]);
      *reinterpret_cast<float2*>(scr + (hb + h0 + 1) * PST + d) = make_float2(acc[g][1] * f[kk + 1], acc[g][3] * f[kk + 1]);
    }
    named_bar(1, 128);
    const int row = tid >> 3, d0 = (tid & 7) * 8;
    const float* s0 = reinterpret_cast<const float*>(sKV) + row * PST + d0;
    float4 u0 = *reinterpret_cast<const float4*>(s0), u1 = *reinterpret_cast<const float4*>(s0 + 4);
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      const float4 v0 = *reinterpret_cast<const float4*>(s0 + w * 16 * PST);
      const float4 v1 = *reinterpret_cast<const float4*>(s0 + w * 16 * PST + 4);
      u0.x += v0.x; u0.y += v0.y; u0.z += v0.z; u0.w += v0.w;
      u1.x += v1.x; u1.y += v1.y; u1.z += v1.z; u1.w += v1.w;
    }
    float* dst = a.part + ((long long)row * G + c) * PST;  // partials row-major by row: an owner's rows are contiguous
    *reinterpret_cast<float4*>(dst + d0) = u0;
    *reinterpret_cast<float4*>(dst + d0 + 4) = u1;
    if (tid < 16) {
      const float M = fmaxf(fmaxf(sM[tid], sM[16 + tid]), fmaxf(sM[32 + tid], sM[48 + tid]));
      float l = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) l += ex2(sM[w * 16 + tid] - M) * sL[w * 16 + tid];
      *reinterpret_cast<float2*>(a.part + ((long long)tid * G + c) * PST + 64) = make_float2(M, l);
    }
  }
  named_bar(1, 128);  // every row of the partial is stored
  if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(a.mk) : "memory");  // published
  if (!owner) return;
  int old = 0;
  if (tid == 0) {
    while (ld_acquire(a.mk) < G) {
    }
    old = atomicAdd(a.mk, 1);  // this owner's ack; its value is needed only after the merge
  }
  named_bar(3, 256);  // with the producer warps
  owner_row<17, 8>(a, c, G, a.part + (long long)c * G * PST, PST, sMg, vsc, graw, warp, 4, lane, 3);
  if (tid == 0 && old == G + a.nown - 1) atomicExch(a.mk, 0);  // the last owner's ack: back to zero for the next call
}

template <int S> static size_t dec_smem() {
  return (size_t)S * (32768 + TN * 4) + 16 * S + 1024 + 256 + 64 * 4 * 2 + (size_t)8 * PST * 4;
}
template <int S, bool P1>
static int launch_dec(const Args& a, int grid, cudaStream_t st) {
  const size_t smem = dec_smem<S>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(b1_dec<S, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  b1_dec<S, P1><<<grid, 256, smem, st>>>(a);
  return (int)cudaGetLastError();
}

#define VDHI 0x40000040u  // wgmma descriptor high word: SBO 1024 B, 128B swizzle
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> o0; bytes 2,3 -> o1)
DEV void cvt4(uint32_t w, uint32_t& o0, uint32_t& o1) {
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(o0), "=r"(o1) : "r"(w));
}
DEV uint32_t h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV void wg_qk(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, {%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
      : "memory");
}
// B = V_h as f16 [tokens][64 dims] (MN-major, transposed)
DEV void wg_pv(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
      : "memory");
}

// ATT-019 v4: the B = 1 verify kernel, consumer warpgroups on alternating WHOLE tiles with a MUFU ping-pong. Producer
// warpgroup as before (whole 128 B rows, the two CTAs of a pair split the kv heads). Consumer warpgroup h takes the
// CTA's tiles h, h + 2, ... whole (256 keys, the same 64 rows). Per tile: QK of both halves (Q, K and the score-mask bias
// from shared memory), the tile's V widened to f16 while the QK runs, the stage released, the exact row max (online
// softmax: O and l rescaled, O complete since the previous PV was drained), then the exps -- the warpgroups' exp phases
// strictly alternate in tile order (named barriers 3 / 4), so each one's QK, V widening, row max and PV run under the
// other's exps -- the f16 P with FP32 row sums, and the PV of all 16 k-steps (drained before the warpgroup's next QK).
// Masks are data: a third QK k-step multiplies a per-row position indicator (448 at k = the row's block position) by a
// bias tile (-448 where a key lies past the range end or beyond that position's causal limit; zero columns for every
// tile but the CTA's last, and the previous one when the new tokens reach back into it), so masked scores sit ~2e5
// below any real one and their exps are exactly 0. No code writes
// the QK accumulators (ptxas would serialize every wgmma) and the last tile runs the same, warm, loop body.
// ATT-047 (B1V_P8, the default): the PV is e4m3 x e4m3, as FA3's FP8 forward computes it. P = 2^(s qks - m + 8) with the exact
// running row max m (so P <= 2^8 < 448: e4m3 never saturates, and the 2^8 keeps 8 more binades of small weights; O and the
// FP32 row sums of the FP32 exps both carry it, so O / l and every merge are unchanged), rounded to e4m3 (nearest even)
// straight from the QK accumulator registers; per tile 8 wgmma m64n64k32 (A = P from registers, B = V^T from shared memory,
// FP32 accumulators). FP8 wgmma reads B only K-major, so the PRODUCER warps transpose each landed V tile into a ring of 4
// V^T slots ([2 halves][64 dims][128 B], 128B swizzle): PV k-slot 4a + b of each 16-key group holds key 2a + (b & 1) +
// 8 (b >> 1) -- the QK accumulator's own order, so P needs no shuffles. Producer warp w copies, and later transposes, key
// rows 32 w .. 32 w + 31 of both halves (ldmatrix.x4.trans + 4 byte permutes + stmatrix.x4 per 32 keys x 16 dims) and
// publishes the slot on barT; the consumers neither widen V nor write shared memory in the loop.
// f16 pair (lo, hi) packed; volatile: kept in program order before the barrier that precedes the PV wgmmas (ptxas
// otherwise packs each PV operand just in time into one register window and serializes every wgmma)
DEV uint32_t h2v(float lo, float hi) {
  uint32_t r;
  asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
#ifndef B1V_FIRST1
#define B1V_FIRST1 0
#endif
#ifndef B1V_TURN
#define B1V_TURN 1   // the warpgroups' exp phases alternate (MUFU ping-pong)
#endif
#ifndef B1V_PVSPLIT
#define B1V_PVSPLIT 0  // f16 path only: 1 = the first half's PV issued inside the turn, between the two halves' exps
#endif
#ifndef B1V_P8
#define B1V_P8 1  // ATT-047: e4m3 P x e4m3 V^T PV wgmmas, V^T built by the producer warps (0: f16 P x V widened by the consumers)
#endif
#ifndef B1V_PREG
#define B1V_PREG 40   // producer registers (setmaxnreg); 128 x B1V_PREG + 256 x B1V_CREG <= 65536
#endif
#ifndef B1V_CREG
#define B1V_CREG 232  // consumer registers
#endif
// 4 floats -> e4m3 bytes (x0 in the lowest byte), round to nearest even (P <= 2^8 never reaches the 448 saturation); volatile
// for the same reason as h2v
DEV uint32_t pk4v(float x0, float x1, float x2, float x3) {
  uint32_t r;
  asm volatile("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
               " mov.b32 %0, {lo, hi};\n}\n"
               : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
// O (+)= P V over 32 keys: A = P (e4m3 registers: 64 rows x 32 key slots), B = V^T (e4m3, [64 dims][32 key slots], K-major,
// 128B swizzle), FP32 accumulators
DEV void wg_pv8(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)
      : "memory");
}
// four 8x8 b16 matrices to shared memory (lane 8 m + r gives row r of matrix m; register m holds this lane's 4 bytes of
// matrix m, row lane / 4, bytes 4 (lane % 4) ..)
DEV void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3) : "memory");
}
// S = Q K^T (the first k-step: scale-d false, so the accumulators are pure outputs for the compiler; a "+f" operand
// would make every earlier write to them -- the score masks -- a dependence of the wgmma, which ptxas answers by
// serializing all wgmmas of the kernel), both operands from shared memory
DEV void wg_qk_ss0(float (&d)[64], uint64_t qdesc, uint64_t kdesc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, %64, %65, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
        "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
        "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
        "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
        "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "l"(qdesc), "l"(kdesc)
      : "memory");
}
// S (+)= Q K^T, both operands from shared memory (128B-swizzled K-major tiles, 1024 B per 8 rows)
DEV void wg_qk_ss(float (&d)[64], uint64_t qdesc, uint64_t kdesc, int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, %64, %65, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(qdesc), "l"(kdesc), "r"(scale_d)
      : "memory");
}

'''

_B1_SRC = _B1_COMMON_SRC + r'''// PADL (ATT-034): a block of Lr = a.Lr in 2..7 tokens on the 8-token layout: the first new token is T - Lr, the q rows and new K / V
// rows of token slots >= Lr read nothing (zero q: finite scores; the new rows are never built, stored or attended since their
// positions are >= T), and the owner rows are the 16 Lr of the real tokens (a.nown).
template <int S, bool P1, bool PADL = false>
__global__ void __launch_bounds__(384, 1) b1_ver(const Args a) {
  constexpr int L_ = 8, PF = S, TN2 = 2 * TN;  // a tile: 256 keys of one kv head (two halves of 128)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  uint8_t* sKV = smem;                                            // S x [K 16 KB | V 16 KB]
  uint8_t* sVh = smem + S * 32768;                                // B1V_P8: the V^T ring, 4 slots x [2 halves][64 dims][128 B]
                                                                  // e4m3, 128B swizzle; else [2 warpgroups][256 tokens][128 B] f16 V
  uint8_t* sQ = sVh + 65536;                                      // the head's Q tile: 64 rows x 128 B, 128B swizzle
                                                                  // (dims in chunks 0-3, the position indicator in 4-5)
  uint8_t* sB = sQ + 8192;                                        // score-mask bias: 128 rows x 128 B, 128B swizzle
                                                                  // (columns: half 0 | half 1 | zeros)
  int* sIdx = reinterpret_cast<int*>(sB + 16384);                 // PF x [2 halves][16 row groups][8]
  uint64_t* bars = reinterpret_cast<uint64_t*>(sIdx + PF * TN2);  // full[S], empty[S] (B1V_P8: + V^T full[4])
  uint8_t* sNew = reinterpret_cast<uint8_t*>(bars + 2 * S + 4 * B1V_P8);  // [8 tokens][K 128 B | V 128 B]
  float* sX = reinterpret_cast<float*>(sNew + 2048);              // owner: 8 warps x PST
  float* sQks = sX + 8 * PST;                                     // the score scale (re-read inside each exp turn)
  float* sPin = sQks + 4;                                         // 256 consumer threads: row sums stored before the arrive
  const uint32_t barF = su32(bars), barE = barF + 8 * S;
  const uint32_t barT = barE + 8 * S;  // V^T full[4]: tile v's V^T is in ring slot v & 3 (arrivals: the 4 producer warps)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = blockIdx.x, G = gridDim.x;
  const bool prod = warp < 4;
  const bool owner = c < a.nown;  // merges row c (= position c / 16, q head c % 16)
  const int ct = tid - 128;       // consumer thread 0..255
  // head split: CTAs 2 sp and 2 sp + 1 share key range sp, each one kv head hc (its 64 B of every cache row); the
  // ring's 128 B rows hold half 0 (keys t0 + row) in bytes 0-63 and half 1 (keys t0 + 128 + row) in bytes 64-127, one
  // consumer warpgroup per half over the same 64 rows (8 positions x the head's 8 q heads), merged at the end
  const int hc = c & 1, sp = c >> 1, Gp = G >> 1;
  int fcnt = 0;
  (void)fcnt;
  if (tid == 0) CST(0);

  // ---- entry: this CTA's first page-table entries first (no division, nothing waited on before they are issued),
  // then every other independent load
  int lo = (sp * a.sh + min(sp, a.rm)) * TN2;
  int hi = min(a.W, lo + (a.sh + (sp < a.rm ? 1 : 0)) * TN2);
  const int pch = tid & 7, pr0 = tid >> 3;  // producer: 16 B chunk pch of rows of the row group pr0 of a tile
  auto issue_idx = [&](int g, int slot, int lo_, int hi_) {  // this thread loads the entries of row group pr0's row pch
    const int rr = 32 * (pr0 >> 2) + 4 * pch + (pr0 & 3);   // entry pr0 * 8 + j <-> row 32 (pr0 >> 2) + 4 j + (pr0 & 3)
    const int tt = lo_ + g * TN2 + rr;
    if (tt < hi_) cpa4(su32(sIdx + slot * TN2 + pr0 * 8 + pch), a.pt + (P1 ? tt : tt / a.page));
    if (tt + TN < hi_) cpa4(su32(sIdx + slot * TN2 + TN + pr0 * 8 + pch), a.pt + (P1 ? tt + TN : (tt + TN) / a.page));
  };
  if (prod) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {  // before the length is known: hi may pass it
      issue_idx(p, p, lo, hi);
      cpa_commit();
    }
  }
  const int T = ldg_s32(a.seq);
  const float ksc = ldg_f32(a.ks), vsc = ldg_f32(a.vs);
  uint4 qr[4], nr = make_uint4(0u, 0u, 0u, 0u);
  long long locj = 0;
  uint32_t graw = 0u;
  if (!prod) {
    // q rows: consumer thread ct -> row ct / 2 (position j = row / 16, q head row % 16), dims 32 (ct % 2) ..
    const int row = ct >> 1, j = row >> 4, hq = row & 15;
    const int jq = PADL ? min(j, a.Lr - 1) : j;  // PADL: a token slot >= Lr has no row to read (clamped, then zeroed)
    const __nv_bfloat16* qp = a.qkv + (long long)jq * a.qkv_stride + hq * 64 + (ct & 1) * 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qr[i] = make_uint4(0u, 0u, 0u, 0u);
      if ((hq >> 3) == hc) qr[i] = ldg16(qp + 8 * i);  // ATT-059: this CTA's kv head's rows only
      if (PADL && j >= a.Lr) qr[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    // new K/V of token (consumer warp) w8 = ct / 32: lanes 0-15 K (2 heads x 64), 16-31 V
    const int w8 = ct >> 5, w8r = PADL ? min(w8, a.Lr - 1) : w8;  // PADL: a slot >= Lr is never used (its position is >= T)
    nr = ldg16(a.qkv + (long long)w8r * a.qkv_stride + 1024 + lane * 8);
    locj = ldg_s64(a.loc + w8r);
    if (owner && w8 == 0) {
      const int jo = c >> 4, ho = c & 15;
      graw = ldg_u32(a.qkv + (long long)jo * a.qkv_stride + 1280 + ho * 64 + 2 * lane);
    }
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      mbar_init(barF + 8 * s, 128);
      mbar_init(barE + 8 * s, 4);  // the 4 warps of the warpgroup that processes the tile
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) mbar_init(barT + 8 * j, 4);  // the 4 producer warps
  }
  __syncthreads();  // mbarriers initialized
  if (tid == 0) CST(1);
  // ---- the length
  if (2 * T < a.W) {
    const int nt = (T + TN2 - 1) / TN2;
    const int sh = nt / Gp, rm = nt % Gp;
    lo = (sp * sh + min(sp, rm)) * TN2;
    hi = min(T, lo + (sh + (sp < rm ? 1 : 0)) * TN2);
    if (prod) {
      cpa_wait<0>();
#pragma unroll
      for (int p = 0; p < PF; ++p) {
        issue_idx(p, p, lo, hi);
        cpa_commit();
      }
    }
  }
  const int hiE = min(hi, T);
  const int span = max(hiE - lo, 0);
  const int ntiles = (span + TN2 - 1) / TN2;
  const int tn0 = T - (PADL ? a.Lr : L_);     // the block's first new token
  const bool mine = max(tn0, lo) < hiE;       // this CTA owns some of the new tokens

  if (prod) {
    // -------------------------------------------------------------------------------------------------- producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(B1V_PREG) : "memory");
    const int hf = pch >> 2;  // this thread's chunks: half hf (keys t0 + 128 hf + row), head hc's bytes 16 (pch & 3) ..
    const uint8_t* kb = a.kc + hc * 64 + (pch & 3) * 16;
    const uint8_t* vb = a.vc + hc * 64 + (pch & 3) * 16;
    // warp pw copies key rows 32 pw .. 32 pw + 31 of both halves (row 32 pw + 4 j + pq: 4 rows x 2 halves per cp.async
    // instruction, as before) and later transposes exactly those rows: the refill of a stage needs no producer barrier
    const int pw = tid >> 5, pq = (tid >> 3) & 3;
    const uint32_t prb = su32(sKV) + (uint32_t)(32 * pw + pq) * 128u;
    const uint32_t dstA = prb + ((uint32_t)(pch ^ pq) << 4), dstB = prb + ((uint32_t)(pch ^ (pq + 4)) << 4);  // j even / odd
    const int DT = min(max(a.depth, 1), S - 1);  // tile v is transposed right after tile v + DT's issue (the landing gate
                                                 // has seen v land), the last DT tiles after the loop
    int relseen = -1;  // the last tile whose stage release (its QK done) this thread has waited for
    int synced = 0;    // named barrier 6 passed: the consumers' sNew is written
    // ldmatrix.x4.trans source of lane 8 m + r: key row 32 pw + lane, 16 B chunk cc ^ r (cc = 4 hs + dim group, XORed in)
    const uint32_t lsrc = su32(sKV) + 16384u + (uint32_t)(32 * pw + lane) * 128u + ((uint32_t)(lane & 7) << 4);
    // byte permutes of the transposed pairs (lane: dims 2 (lane >> 2), + 1 of 16; keys 2 (lane & 3), + 1 of each 8): selector
    // 0x6420 = the even dim's 4 key slots, 0x7531 = the odd dim's; swapped for dims 8..15 so that each stmatrix matrix holds 8
    // dims with distinct (dim & 7): bank-conflict-free stores into the swizzled V^T rows
    const uint32_t sel0 = (lane >> 2) < 4 ? 0x6420u : 0x7531u, sel1 = sel0 ^ 0x1111u;
    // stmatrix.x4 row address of lane 8 m + r: V^T row (dim) sn of the 16-dim group, 16 B chunk 2 pw + (m >> 1) (key slots
    // 0-15 / 16-31 of this warp's 32 keys), XOR row & 7
    const int sm = lane >> 3, sr = lane & 7, sn = 2 * sr + ((sm & 1) ^ (sr >> 2)), sq = 2 * pw + (sm >> 1);
    const uint32_t sdst = su32(sVh) + (uint32_t)sn * 128u + ((uint32_t)(sq ^ (sn & 7)) << 4);
    auto transpose = [&](int v) {
      const int sv = v % S;
      mbar_wait(barF + 8 * sv, (v / S) & 1);  // tile v has landed (every producer thread's copies)
      if (v >= 4 && v - 2 > relseen) {        // slot v & 3 held tile v - 4: free once tile v - 2's QK is done (the same
        const int u = v - 2;                  // warpgroup retired PV(v - 4) before it)
        mbar_wait(barE + 8 * (u % S), (u / S) & 1);
        relseen = u;
      }
      const int t0 = lo + v * TN2;
      if (mine && t0 + min(TN2, hiE - t0) > tn0) {  // the tile holds new tokens: their V rows (zero-filled) from sNew
        if (!synced) {
          named_bar(6, 384);
          synced = 1;
        }
        const int jt = lane >> 2, cc = lane & 3, tok = tn0 + jt;
        if (tok < hiE) {
#pragma unroll
          for (int hs = 0; hs < 2; ++hs) {
            const int i = tok - t0 - TN * hs;
            if (i >= 32 * pw && i < 32 * pw + 32)
              sts128(su32(sKV) + (uint32_t)sv * 32768u + 16384u + (uint32_t)i * 128u + ((uint32_t)((4 * hs + cc) ^ (i & 7)) << 4),
                     lds128(su32(sNew) + (uint32_t)jt * 256u + 128u + (uint32_t)hc * 64u + (uint32_t)cc * 16u));
          }
        }
        __syncwarp();
      }
      const uint32_t src = lsrc + (uint32_t)sv * 32768u, dst = sdst + (uint32_t)(v & 3) * 16384u;
#pragma unroll
      for (int hs = 0; hs < 2; ++hs) {  // per half: the 4 loads in flight together, then the permutes and stores
        uint32_t r[4][4];
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) ldsm4t(src ^ ((uint32_t)(4 * hs + dg) << 4), r[dg][0], r[dg][1], r[dg][2], r[dg][3]);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg)
          stsm4(dst + (uint32_t)(hs * 8192 + dg * 2048), prmt(r[dg][0], r[dg][1], sel0), prmt(r[dg][0], r[dg][1], sel1),
                prmt(r[dg][2], r[dg][3], sel0), prmt(r[dg][2], r[dg][3], sel1));
      }
      // no proxy fence here: its MEMBAR would wait on this thread's in-flight copies; the consumers fence after their barT
      // wait (as for the cp.async data after barF)
      __syncwarp();
      if (lane == 0) mbar_arrive(barT + 8 * (v & 3));
      if (tid == 0 && (v < 2 || v == ntiles - 1)) CST(v < 2 ? 29 + v : 31);
    };
    int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
    for (int g = 0; g < ntiles + DT; ++g) {  // DT more iterations transpose the last tiles (one copy of the transpose code)
      if (g < ntiles) {
      cpa_wait<PF - 1>();  // tile g's entries (its group) have landed
      __syncwarp();
      if (g >= S) {
        mbar_wait(barE + 8 * stg, ph ^ 1);
        relseen = g - S;
      }
      // landing-gated issue: tile g - depth has landed (B1V_FIRST1: tile 0 alone first, so it lands early; the
      // deeper stream starts once it has)
      const int dep = (B1V_FIRST1 && g == 1) ? 1 : a.depth;
      if (dep && g >= dep) {
        const int gd = g - dep;
        mbar_wait(barF + 8 * (gd % S), (gd / S) & 1);
        if (tid == 0 && gd < 6) CST(8 + gd);
      }
      const int t0 = lo + g * TN2 + TN * hf, n = min(TN, hiE - t0);  // this thread's half
      const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * TN2 + TN * hf + pr0 * 8);
      const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * TN2 + TN * hf + pr0 * 8 + 4);
      const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
      const uint32_t dA = dstA + stg * 32768, dB = dstB + stg * 32768;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int i = 32 * pw + 4 * j + pq, tok = t0 + i;
        const uint32_t dj = ((j & 1) ? dB : dA) + (uint32_t)j * 512u;
        const bool ok = i < n && tok < tn0;  // new tokens' rows: zero-filled here, written from sNew
        const int e = ok ? ea[j] : 0;
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)(tok & (a.page - 1))) * 128u;
        cpa16h(dj, kb + off, ok ? 16 : 0);  // 64 B of a 128 B line: the partner CTA reads the rest
        cpa16h(dj + 16384, vb + off, ok ? 16 : 0);
      }
      cpa_arrive(barF + 8 * stg);
      if (tid == 0 && g < 6) CST(2 + g);
      __syncwarp();  // every lane of the row group read this slot before it is refilled
      issue_idx(g + PF, slot, lo, hiE);
      cpa_commit();
      if (++stg == S) { stg = 0; ph ^= 1; }
      if (++slot == PF) slot = 0;
      }
      if (g >= DT) transpose(g - DT);
    }
    if (!synced) named_bar(6, 384);  // (no tile of this CTA holds a new token) the barrier's producer side, once
    cpa_wait<0>();
    if (tid == 0) CST(21);
    // the epilogue's first global accesses (this CTA's partial, the counter, the owner's output row): touched now,
    // while the consumers finish, so their address translations are warm when the epilogue needs them
    if (tid < 32 && a.warm) {
      if (tid < 17) prefetch_l2(a.part + (long long)c * 64 * PST + tid * 64);
      if (tid == 17) prefetch_l2(a.mk);
      if (tid == 18 && owner) prefetch_l2(a.out + c * 64);
    }
    return;
  }

  // -------------------------------------------------------------------------------------------------- consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(B1V_CREG) : "memory");
  {
    // q: RMSNorm over each head's 64 dims (two threads per row), rounded to e4m3 (5.473 folded into the scale)
    float x[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float y[8];
      bf16x8(qr[i], y);
#pragma unroll
      for (int k = 0; k < 8; ++k) x[8 * i + k] = y[k];
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FM, ss, 1);
    const float r = rsqrtf(ss * (1.f / 64.f) + EPS);
    {  // this CTA's head: tile row R = position * 8 + q head % 8, dims 32 (ct & 1) .. in 16 B chunks 2 (ct & 1) + 0, 1
      const int qrow = ct >> 1, qj = qrow >> 4, qh = qrow & 15;
      if ((qh >> 3) == hc) {
        const int R = qj * 8 + (qh & 7);
        const uint32_t rb = su32(sQ) + R * 128;
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          const float* xx = x + 16 * c2;
          const uint4 v = make_uint4(pk4(xx[0] * r, xx[1] * r, xx[2] * r, xx[3] * r),
                                     pk4(xx[4] * r, xx[5] * r, xx[6] * r, xx[7] * r),
                                     pk4(xx[8] * r, xx[9] * r, xx[10] * r, xx[11] * r),
                                     pk4(xx[12] * r, xx[13] * r, xx[14] * r, xx[15] * r));
          sts128(rb + (((2 * (ct & 1) + c2) ^ (R & 7)) << 4), v);
        }
        if ((ct & 1) == 0) {  // the position indicator: k = position -> 448 (e4m3 0x7e), k 0..31 of chunks 4-5
          const uint32_t ind = 0x7eu << (8 * (qj & 3));
          sts128(rb + ((4 ^ (R & 7)) << 4), make_uint4(qj < 4 ? ind : 0u, qj < 4 ? 0u : ind, 0u, 0u));
          sts128(rb + ((5 ^ (R & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
        }
        fence_async_smem();  // the tile is read by the QK wgmmas (async proxy)
      }
    }
    // the new tokens' K/V rows (token w8 = consumer warp) inside this CTA's range
    const int w8 = ct >> 5, tok = tn0 + w8;
    if (tok >= lo && tok < hiE) {
      float y[8];
      bf16x8(nr, y);
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s2 += y[i] * y[i];
      s2 += __shfl_xor_sync(FM, s2, 1);
      s2 += __shfl_xor_sync(FM, s2, 2);
      s2 += __shfl_xor_sync(FM, s2, 4);
      const float rk = (lane < 16) ? rsqrtf(s2 * (1.f / 64.f) + EPS) / ksc : 1.f / vsc;
      const uint32_t w0 = pk4(y[0] * rk, y[1] * rk, y[2] * rk, y[3] * rk);
      const uint32_t w1 = pk4(y[4] * rk, y[5] * rk, y[6] * rk, y[7] * rk);
      sts64(su32(sNew + w8 * 256 + lane * 8), w0, w1);
      if (((lane >> 3) & 1) == hc)  // this CTA's head (the partner stores the other)
        *reinterpret_cast<uint2*>((lane < 16 ? a.kc : a.vc) + locj * 128 + (lane & 15) * 8) = make_uint2(w0, w1);
    }
  }
  {  // the bias tile starts all zero (16 KB: 64 B per consumer thread)
    const uint32_t zb = su32(sB) + ct * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) sts128(zb + 16 * i, make_uint4(0u, 0u, 0u, 0u));
    fence_async_smem();
    if (ct == 0) *sQks = a.qk_scale * ksc;
  }
  named_bar(5, 256);  // sQ, sB, sNew, the scale written (both consumer warpgroups)
  named_arrive(6, 384);  // the producer may read sNew (the new tokens' V rows) from here on

  const float qks = a.qk_scale * ksc;
  const int h = (warp >> 2) - 1, wq = warp & 3, g4 = lane >> 2, a4 = lane & 3;
  float sl[64], sh[64], o[32];  // S of the tile's halves (QK accumulators), O
  uint32_t pv0[16], pv1[16];     // e4m3 P of the halves: PV k-step c's A operand = P[4 c .. 4 c + 3]
#pragma unroll
  for (int k = 0; k < 64; ++k) { sl[k] = 0.f; sh[k] = 0.f; }
#pragma unroll
  for (int k = 0; k < 32; ++k) o[k] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // running row max (log2 units), FP32 row sums
  const int vt = wq * 32 + lane, vsw = vt & 7;
  const uint32_t qd0 = (su32(sKV) >> 4) | 0x10000u;
  const uint32_t pt_lo = (su32(sVh) >> 4) | 0x10000u;  // the V^T ring's descriptor (slot j: + 1024 j, half: + 512)
  const uint32_t qt_lo = (su32(sQ) >> 4) | 0x10000u;  // the Q tile's descriptor (same layout as a K stage half)
  const uint32_t bt_lo = (su32(sB) >> 4) | 0x10000u;  // the bias tile's
  const uint32_t pin = su32(sPin + ct), qks_a = su32(sQks);

  auto t0_of = [&](int kk, int hs) { return lo + kk * TN2 + TN * hs; };
  auto n_of = [&](int kk, int hs) { return min(TN, hiE - (lo + kk * TN2 + TN * hs)); };
  // S = Q K^T over half hs (keys t0 + 128 hs + 0..127) + indicator x bias column bcol (the masks)
  auto qk_half = [&](float (&Sx)[64], int sg, int hs, uint32_t bcol) {
    const uint32_t dlo = qd0 + sg * 2048 + 4 * hs;
    wg_qk_ss0(Sx, ((uint64_t)VDHI << 32) | qt_lo, ((uint64_t)VDHI << 32) | dlo);
    wg_qk_ss(Sx, ((uint64_t)VDHI << 32) | (qt_lo + 2), ((uint64_t)VDHI << 32) | (dlo + 2), 1);
    wg_qk_ss(Sx, ((uint64_t)VDHI << 32) | (qt_lo + 4), ((uint64_t)VDHI << 32) | (bt_lo + bcol), 1);
  };
  auto release = [&](int sg) {
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * sg);
  };
  // the new tokens' K rows of half hs of tile kk into stage sg (warp 0 of the warpgroup); true if the half holds any
  auto newk = [&](int sg, int kk, int hs) -> bool {
    const int t0 = t0_of(kk, hs), n = n_of(kk, hs);
    const bool any = mine && t0 + n > tn0;
    if (any && wq == 0) {
      const int jt = lane >> 2, cc = lane & 3, i = tn0 + jt - t0;
      if (i >= 0 && i < n) {
        const uint4 kv = lds128(su32(sNew) + jt * 256 + hc * 64 + cc * 16);
        sts128(su32(sKV + sg * 32768) + i * 128 + (((4 * hs + cc) ^ (i & 7)) << 4), kv);
      }
    }
    return any;
  };
  // the last tile's bias rows: key vt of half hs gets -448 (e4m3 0xfe) at k = p for each block position p it is masked
  // for (past the range end, or beyond the position's causal limit); k 8..31 stay zero
  auto bias_rows = [&](int kk) {
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
      const int n = n_of(kk, hs), pnew = tn0 - t0_of(kk, hs);
      uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const bool mk = vt >= min(n, pnew + p + 1);
        if (p < 4) w0 |= mk ? (0xfeu << (8 * p)) : 0u;
        else w1 |= mk ? (0xfeu << (8 * (p - 4))) : 0u;
      }
      sts128(su32(sB) + vt * 128 + (((2 * hs) ^ vsw) << 4), make_uint4(w0, w1, 0u, 0u));
    }
  };
  // the new tokens are the range's last positions: when the last tile holds fewer keys than them, the rest end the
  // previous tile's half 1 -> their K rows injected there too, and their causal masks (no range end inside that half)
  // written into bias column 6 (zero for every other tile), read by that half's bias k-step
  auto prev_rows = [&](int sg, int kk) {
    newk(sg, kk, 1);
    const int n = n_of(kk, 1), pnew = tn0 - t0_of(kk, 1);
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const bool mk = vt >= min(n, pnew + p + 1);
      if (p < 4) w0 |= mk ? (0xfeu << (8 * p)) : 0u;
      else w1 |= mk ? (0xfeu << (8 * (p - 4))) : 0u;
    }
    sts128(su32(sB) + vt * 128 + ((6 ^ vsw) << 4), make_uint4(w0, w1, 0u, 0u));
  };
  auto tmax = [&](const float (&Sx)[64], float& mx0, float& mx1) {  // this thread's maxima of its two rows, folded in
    float t0[16], t1[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      t0[j] = fmaxf(Sx[4 * j], Sx[4 * j + 1]);
      t1[j] = fmaxf(Sx[4 * j + 2], Sx[4 * j + 3]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { t0[j] = fmaxf(t0[j], t0[j + 8]); t1[j] = fmaxf(t1[j], t1[j + 8]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { t0[j] = fmaxf(t0[j], t0[j + 4]); t1[j] = fmaxf(t1[j], t1[j + 4]); }
#pragma unroll
    for (int j = 0; j < 2; ++j) { t0[j] = fmaxf(t0[j], t0[j + 2]); t1[j] = fmaxf(t1[j], t1[j + 2]); }
    mx0 = fmaxf(mx0, fmaxf(t0[0], t0[1]));
    mx1 = fmaxf(mx1, fmaxf(t1[0], t1[1]));
  };
  auto quadmax = [&](float& mx0, float& mx1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(FM, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FM, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FM, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FM, mx1, 2));
  };
  // x = s qks - m + 8, its exps packed into e4m3 P (operand of the PV; P <= 2^8), the FP32 row sums of the FP32 exps added
  // to l0 / l1. Accumulator group 2 c holds this thread's keys 32 c + 2 a4, + 1, + 8, + 9 (and group 2 c + 1 the same + 16)
  // of rows g4 / g4 + 8: exactly the PV k-slots 4 a4 .. 4 a4 + 3 (and 16 + ...) of A registers a0 / a1 (a2 / a3)
  auto sexp8_half = [&](const float (&Sx)[64], uint32_t (&P)[16], float sc) {
    const float b0 = 8.f - m0, b1 = 8.f - m1;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const float x0 = fmaf(Sx[8 * kk + 0], sc, b0), x1 = fmaf(Sx[8 * kk + 1], sc, b0);
      const float x2 = fmaf(Sx[8 * kk + 2], sc, b1), x3 = fmaf(Sx[8 * kk + 3], sc, b1);
      const float x4 = fmaf(Sx[8 * kk + 4], sc, b0), x5 = fmaf(Sx[8 * kk + 5], sc, b0);
      const float x6 = fmaf(Sx[8 * kk + 6], sc, b1), x7 = fmaf(Sx[8 * kk + 7], sc, b1);
      const float e0 = ex2(x0), e1 = ex2(x1), e2 = ex2(x2), e3 = ex2(x3);
      const float e4 = ex2(x4), e5 = ex2(x5), e6 = ex2(x6), e7 = ex2(x7);
      P[2 * kk] = pk4v(e0, e1, e4, e5);      // row g4
      P[2 * kk + 1] = pk4v(e2, e3, e6, e7);  // row g4 + 8
      l0 += (e0 + e1) + (e4 + e5);
      l1 += (e2 + e3) + (e6 + e7);
    }
  };
  // PV k-steps of half hs (keys 128 hs + 32 c ..) of V^T ring slot vs, A = P
  auto pv8_half = [&](const uint32_t (&P)[16], uint32_t pbase, int hs) {
#pragma unroll
    for (int c = 0; c < 4; ++c)
      wg_pv8(o, P[4 * c], P[4 * c + 1], P[4 * c + 2], P[4 * c + 3], ((uint64_t)VDHI << 32) | (pbase + 512u * hs + 2u * c));
  };
  auto turn_scale = [&]() -> float {  // re-read after the turn barrier: no FFMA / exp of the turn moves above it
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(qks_a) : "memory");
    return v;
  };
  // one tile: wait, (last tile: new K rows + bias rows), QK (+ masks), (f16 path: V widened + published), stage released,
  // row max -> online softmax rescale, the exps in this warpgroup's MUFU turn, (e4m3 path: the producer's V^T), PV (drained
  // at the warpgroup's next tile)
  auto tile = [&](int kk) {
    const int sg = kk % S, pp = (kk / S) & 1;
    const bool last = kk == ntiles - 1;
    const bool prev = kk == ntiles - 2 && mine && t0_of(kk, 1) + n_of(kk, 1) > tn0;  // new tokens end its half 1
    const bool tlw = tid == 128 + 128 * h && kk < 6;  // stamps of warpgroup h's tiles (lab timeline only)
    (void)tlw;
    FST(60);
    mbar_wait(barF + 8 * sg, pp);
    if (tlw && kk == h) CST(14 + h);
    FST(61);
    if (last) {  // warpgroup-uniform; no wgmma inside
      newk(sg, kk, 0);
      newk(sg, kk, 1);
      bias_rows(kk);
    }
    if (prev) prev_rows(sg, kk);  // warpgroup-uniform; no wgmma inside
    fence_async_smem();  // the tile's cp.async data (+ new K rows, bias rows) -> async proxy
    if (last || prev) named_bar(1 + h, 128);
    wgmma_wait0();  // this warpgroup's previous PV: the P registers (f16 path: and the V buffer) are free
    const uint32_t bc0 = last ? 0u : 4u, bc1 = last ? 2u : (prev ? 6u : 4u);  // bias columns (16 B units): masks or zeros
    wgmma_fence();
    qk_half(sl, sg, 0, bc0);
    qk_half(sh, sg, 1, bc1);
    wgmma_commit();
    FST(62);
    wgmma_wait0();  // QK done
    release(sg);    // the tile's stage: K read by the QK (f16 path: V bytes widened); e4m3 path: also tells the producer
                    // that this warpgroup's previous PV has retired (its V^T slot may be refilled)
    FST(63);
    if (tlw && kk < 2) CST(22 + kk);  // first tiles: QK done
    {
      float mx0 = -INFINITY, mx1 = -INFINITY;
      tmax(sl, mx0, mx1);
      tmax(sh, mx0, mx1);
      quadmax(mx0, mx1);
      const float mn0 = fmaxf(m0, mx0 * qks), mn1 = fmaxf(m1, mx1 * qks);
      const float a0 = ex2(m0 - mn0), a1 = ex2(m1 - mn1);
      m0 = mn0;
      m1 = mn1;
      l0 *= a0;
      l1 *= a1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {  // O holds every earlier tile (their PV was drained)
        o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1;
      }
    }
#if B1V_TURN
    named_bar(3 + h, 256);  // this warpgroup's MUFU turn (tiles in order: the warpgroups alternate)
#endif
    FST(66);
    {
      const float sc = turn_scale();
      sexp8_half(sl, pv0, sc);
      sexp8_half(sh, pv1, sc);
      asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(pin), "f"(l0 + l1) : "memory");  // every exp before the arrive
    }
#if B1V_TURN
    named_arrive(4 - h, 256);  // the other warpgroup's turn
#endif
    if (tlw && kk < 2) CST(24 + kk);  // first tiles: exps done
    if (tlw && kk >= 2 && kk < 4) CST(26 + (kk - 2));  // second tiles: exps done
    FST(64);
    mbar_wait(barT + 8 * (kk & 3), (kk >> 2) & 1);  // the producer's V^T of this tile (ring slot kk & 3)
    fence_async_smem();                              // its generic stores -> async proxy (the PV wgmmas)
    wgmma_fence();
    {
      const uint32_t pbase = pt_lo + 1024u * (uint32_t)(kk & 3);
      pv8_half(pv0, pbase, 0);
      pv8_half(pv1, pbase, 1);
    }
    wgmma_commit();
    FST(65);
  };
  auto flush = [&]() {  // into shared memory (the ring, free once both warpgroups are done)
    float lt0 = l0, lt1 = l1;
    lt0 += __shfl_xor_sync(FM, lt0, 1);
    lt0 += __shfl_xor_sync(FM, lt0, 2);
    lt1 += __shfl_xor_sync(FM, lt1, 1);
    lt1 += __shfl_xor_sync(FM, lt1, 2);
    const int R0 = 16 * wq + g4, R1 = R0 + 8;  // local row = position * 8 + q head % 8 (positions 2 wq, 2 wq + 1)
    float* p0 = reinterpret_cast<float*>(sKV) + (h * 64 + R0) * PST;  // this warpgroup's state
    float* p1 = reinterpret_cast<float*>(sKV) + (h * 64 + R1) * PST;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = 8 * j + 2 * a4;
      *reinterpret_cast<float2*>(p0 + d) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(p1 + d) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    if (a4 == 0) {
      *reinterpret_cast<float2*>(p0 + 64) = make_float2(m0, lt0);
      *reinterpret_cast<float2*>(p1 + 64) = make_float2(m1, lt1);
    }
  };
  {
#if B1V_TURN
    if (h == 1) named_arrive(3, 256);  // warpgroup 0 (tile 0) takes the first turn
#endif
#pragma unroll 1
    for (int kk = h; kk < ntiles; kk += 2) tile(kk);  // whole tiles, round robin (odd count: warpgroup 0 one more)
#if B1V_TURN
    if (h == ((ntiles & 1) ? 1 : 0)) named_bar(3 + (ntiles & 1), 256);  // the last unmatched arrive of the ping-pong
#endif
    wgmma_wait0();
  }
  FST(30);
  if (tid == 128) CST(16);
  if (tid == 256) CST(28);  // warpgroup 1 loop done
  named_bar(5, 256);  // both warpgroups are done with the ring
  flush();
  named_bar(5, 256);
  {  // the two halves' states merged (fixed order) into the CTA's partial, stored coalesced
    const float* A = reinterpret_cast<const float*>(sKV);
    const float* B = A + 64 * PST;
    float4* dst = reinterpret_cast<float4*>(a.part + (long long)c * 64 * PST);  // [CTA][64 rows][PST], contiguous
#pragma unroll 5
    for (int i = ct; i < 64 * PST / 4; i += 256) {
      const int row = i / (PST / 4), q4 = i - row * (PST / 4);
      const float mA = A[row * PST + 64], mB = B[row * PST + 64];
      const float M = fmaxf(mA, mB), fa = ex2(mA - M), fb = ex2(mB - M);
      const float4 x = reinterpret_cast<const float4*>(A)[i], y = reinterpret_cast<const float4*>(B)[i];
      dst[i] = q4 < 16 ? make_float4(fmaf(x.x, fa, y.x * fb), fmaf(x.y, fa, y.y * fb), fmaf(x.z, fa, y.z * fb),
                                     fmaf(x.w, fa, y.w * fb))
                       : make_float4(M, fmaf(x.y, fa, y.y * fb), 0.f, 0.f);
    }
  }
  named_bar(5, 256);  // every row of the partial is stored
  if (tid == 128) CST(17);
  if (tid == 128) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(a.mk) : "memory");  // published
  if (tid == 128) CST(18);
  if (!owner) return;
  int old = 0;
  if (tid == 128) {
    while (ld_acquire(a.mk) < G) {
    }
    old = atomicAdd(a.mk, 1);  // this owner's ack; its value is needed only after the merge
    CST(19);
  }
  named_bar(5, 256);
  // ---- row owner: CTA c merges row c (position c / 16, q head c % 16) over every partial (the 8 consumer warps)
  {  // its kv head's Gp partials: CTAs 2 s + hr, local row (position) * 8 + (q head % 8)
    const int hr = (c >> 3) & 1, lr = (c >> 4) * 8 + (c & 7);
    owner_row<9, 8>(a, c, Gp, a.part + (long long)(hr * 64 + lr) * PST, 2LL * 64 * PST, sX, vsc, graw, warp - 4, 0,
                    lane, 5);
  }
  if (tid == 128) CST(20);
  if (tid == 128 && old == G + a.nown - 1) atomicExch(a.mk, 0);  // the last owner's ack: back to zero for the next call
}


template <int S> static size_t ver_smem() {
  return 1024 + (size_t)S * (32768 + 2 * TN * 4) + 65536 + 16 * S + 32 * B1V_P8 + 8192 + 2048 + 8 * PST * 4 + 2048 + 16384;
}
template <int S, bool P1, bool PADL = false>
static int launch_ver(const Args& a, int grid, cudaStream_t st) {
  const size_t smem = ver_smem<S>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(b1_ver<S, P1, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  b1_ver<S, P1, PADL><<<grid, 384, smem, st>>>(a);
  return (int)cudaGetLastError();
}

// ===================================================================================================================
// ATT-026: decode (q_len 1) with FP8 wgmma consumers, tokens on M: no padded query rows, no e4m3 -> f16 widening.
// Producer warpgroup (warps 4-7) and the row owners exactly as b1_dec. Consumer warpgroup (warps 0-3), per tile of 128 tokens:
//   S^T = K Q^T     wgmma m64n8k32 e4m3 (SS): A = 64 tokens x 32 dims of one kv head straight from the swizzled stage, B = that
//                   kv head's 8 q heads ([8][128 B] e4m3, swizzled: row r = q head r | q head 8 + r); 8 per tile (2 kv heads x 2
//                   token halves x 2 k-steps). Warp w holds tokens 64hf + 16w + g + 8e of half hf, q heads 2a, 2a + 1.
//   softmax         the exact max of the tile per q row (the warp's 32 tokens by shuffles, the 4 warps through one smem exchange);
//                   P = 2^(s - tile max + 8) (FP32 exps; e4m3 P keeps the full 2^8 range below EVERY tile's own max), FP32 row
//                   sums; P^T rounded to e4m3 into a [2 kv heads][8][128 B] swizzled tile, position 2g + e of each warp's
//                   16-token group = token g + 8e.
//   O_t^T = V^T P^T wgmma m64n8k32 e4m3 (RS): A = V^T, 16 dims x 32 positions per warp (ldmatrix.trans of the stage's V rows + byte
//                   permutes, the bytes stay e4m3), B = P^T; 8 per tile (2 kv heads x 4 k-steps) into the tile's own FP32
//                   accumulator, left in flight under the next tile's QK, then folded into the FP32 running O:
//                   O = O 2^(m_old - m_new) + 2^(tile max - m_new) O_t. One warpgroup accumulator: no cross-warp merge of O.
// FP32: every accumulator (wgmma f32), running max, row sum and partial; e4m3 only as MMA operands (q, K, P, V).
DEV uint64_t w26desc(uint32_t saddr) {  // K-major operand, 128B swizzle, SBO 1024 B (8 rows x 128 B), LBO unused
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
#ifndef W26_MASK
#define W26_MASK 1
#endif
DEV void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
// S^T (+)= A(desc: 64 tokens x 32 dims) B(desc: 8 q heads x 32 dims)^T
DEV void w26_qk(float (&d)[4], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(acc));
}
// O^T (+)= A(registers: 64 dims x 32 positions, e4m3) B(desc: 8 q heads x 32 positions)^T
DEV void w26_pv(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(acc));
}
DEV void sts16(uint32_t addr, uint16_t v) { asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory"); }
DEV uint16_t e4m3x2_u16(float lo, float hi) {  // lo -> byte 0, hi -> byte 1
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

template <int S, bool P1>
__global__ void __launch_bounds__(256, 1) b1w_dec(const Args a) {
  constexpr int SST = 32768, PF = S;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);  // the swizzle atoms need 1 KB alignment
  uint8_t* sKV = smem;                                            // S x [K 16 KB | V 16 KB], XOR-swizzled 128 B rows
  uint8_t* sQ = sKV + S * SST;                                    // [8][128 B] e4m3, swizzled
  uint8_t* sP = sQ + 1024;                                        // [2 kv heads][8][128 B] e4m3 P^T, swizzled
  int* sIdx = reinterpret_cast<int*>(sP + 2048);                  // PF x 128 entries, [row group][8]
  uint64_t* bars = reinterpret_cast<uint64_t*>(sIdx + PF * TN);   // full[S], empty[S]
  uint8_t* sNew = reinterpret_cast<uint8_t*>(bars + 2 * S);       // the new token: K row 128 B | V row 128 B
  float4* sRed = reinterpret_cast<float4*>(sNew + 256);           // [4 warps][4]: row max / row sum exchange
  float* sMg = reinterpret_cast<float*>(sRed + 16);               // owner: 8 warps x PST
  const uint32_t barF = su32(bars), barE = barF + 8 * S;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = blockIdx.x, G = gridDim.x;
  const bool prod = warp >= 4;
  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const bool owner = false;  // merges row (q head) c with all 8 warps once every CTA's partial has arrived

  // ---- entry (as b1_dec): this CTA's first page-table entries first, then every other independent load
  int lo = (c * a.sh + min(c, a.rm)) * TN;
  int hi = min(a.W, lo + (a.sh + (c < a.rm ? 1 : 0)) * TN);
  const int ptid = tid - 128, pch = ptid & 7, pr0 = ptid >> 3;
  auto issue_idx = [&](int g, int slot, int lo_, int hi_) {
    const int tt = lo_ + g * TN + pr0 + 16 * pch;
    if (tt < hi_) cpa4(su32(sIdx + slot * TN + pr0 * 8 + pch), a.pt + (P1 ? tt : tt / a.page));
  };
  if (prod) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      issue_idx(p, p, lo, hi);
      cpa_commit();
    }
  }
  const int T = ldg_s32(a.seq);
  uint4 qr = make_uint4(0u, 0u, 0u, 0u), nr = make_uint4(0u, 0u, 0u, 0u);
  long long loc0 = 0;
  uint32_t graw = 0u;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      mbar_init(barF + 8 * s, 128);
      mbar_init(barE + 8 * s, 4);
    }
  }
  __syncthreads();
  if (!prod) {
    qr = ldg16(a.qkv + tid * 8);  // q head tid / 8, dims 8 (tid % 8) ..
    if (warp == 0) {
      nr = ldg16(a.qkv + 1024 + lane * 8);  // lanes 0-15: new K (2 heads x 64), 16-31: new V
      loc0 = ldg_s64(a.loc);
    }
  } else if (owner && warp == 4) {
    graw = ldg_u32(a.qkv + 1280 + c * 64 + 2 * lane);
  }
  const float ksc = ldg_f32(a.ks), vsc = ldg_f32(a.vs);

  if (2 * T < a.W) {
    const int nt = (T + TN - 1) / TN;
    const int sh = nt / G, rm = nt % G;
    lo = (c * sh + min(c, rm)) * TN;
    hi = min(T, lo + (sh + (c < rm ? 1 : 0)) * TN);
    if (prod) {
      cpa_wait<0>();
#pragma unroll
      for (int p = 0; p < PF; ++p) {
        issue_idx(p, p, lo, hi);
        cpa_commit();
      }
    }
  }
  const int hiE = min(hi, T);
  const int span = max(hiE - lo, 0);
  const int ntiles = (span + TN - 1) / TN;
  const int tnew = T - 1;
  const bool mine = lo <= tnew && tnew < hiE;

  if (prod) {
    // -------------------------------------------------------------------------------------------- producer (as b1_dec)
    {
      const uint32_t dst0 = su32(sKV) + pr0 * 128 + ((pch ^ (pr0 & 7)) << 4);
      const uint8_t* kb = a.kc + pch * 16;
      const uint8_t* vb = a.vc + pch * 16;
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; g < ntiles; ++g) {
        cpa_wait<PF - 1>();
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        if (a.depth && g >= a.depth) {
          const int gd = g - a.depth;
          mbar_wait(barF + 8 * (gd % S), (gd / S) & 1);
        }
        const int t0 = lo + g * TN, n = min(TN, hiE - t0);
        const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * TN + pr0 * 8);
        const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * TN + pr0 * 8 + 4);
        const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
        const uint32_t d0 = dst0 + stg * SST;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int i = pr0 + 16 * j, tok = t0 + i;
          const bool ok = i < n && tok != tnew;  // the new token's row: zero-filled here, written from sNew by the consumers
          const int e = ok ? ea[j] : 0;
          const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)(tok & (a.page - 1))) * 128u;
          cpa16s(d0 + j * 2048, kb + off, ok ? 16 : 0);
          cpa16s(d0 + j * 2048 + 16384, vb + off, ok ? 16 : 0);
        }
        cpa_arrive(barF + 8 * stg);
        __syncwarp();
        issue_idx(g + PF, slot, lo, hiE);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
      cpa_wait<0>();
      if (a.warm) {
        if (ptid < 48) prefetch_l2(a.part + ((long long)(ptid / 3) * G + c) * PST + (ptid % 3) * 32);
        if (ptid == 48) prefetch_l2(a.mk);
        if (ptid == 49 && owner) prefetch_l2(a.out + c * 64);
      }
    }
    if (!owner) return;
    named_bar(3, 256);
    owner_row<17, 8>(a, c, G, a.part + (long long)c * G * PST, PST, sMg, vsc, graw, warp, 4, lane, 3);
    return;
  }

  // ---------------------------------------------------------------------------------------------------- consumers
  {
    // q: RMSNorm over each head's 64 dims, rounded to e4m3 into the swizzled [8][128] B operand (the 5.473 factor is folded
    // into the softmax scale)
    float x[8];
    bf16x8(qr, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FM, ss, 1);
    ss += __shfl_xor_sync(FM, ss, 2);
    ss += __shfl_xor_sync(FM, ss, 4);
    const float r = rsqrtf(ss * (1.f / 64.f) + EPS);
    const int hq = tid >> 3, c8 = tid & 7, qrow = hq & 7, qch = (hq >> 3) * 4 + (c8 >> 1);
    sts64(su32(sQ + qrow * 128 + ((qch ^ qrow) << 4) + (c8 & 1) * 8), pk4(x[0] * r, x[1] * r, x[2] * r, x[3] * r),
          pk4(x[4] * r, x[5] * r, x[6] * r, x[7] * r));
    // the new token's K/V rows: built here, stored to the cache and to sNew (copied into its stage row before its tile)
    if (mine && warp == 0) {
      bf16x8(nr, x);
      ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(FM, ss, 1);
      ss += __shfl_xor_sync(FM, ss, 2);
      ss += __shfl_xor_sync(FM, ss, 4);
      const float rk = (lane < 16) ? rsqrtf(ss * (1.f / 64.f) + EPS) / ksc : 1.f / vsc;
      const uint32_t w0 = pk4(x[0] * rk, x[1] * rk, x[2] * rk, x[3] * rk);
      const uint32_t w1 = pk4(x[4] * rk, x[5] * rk, x[6] * rk, x[7] * rk);
      sts64(su32(sNew + lane * 8), w0, w1);
      *reinterpret_cast<uint2*>((lane < 16 ? a.kc : a.vc) + loc0 * 128 + (lane & 15) * 8) = make_uint2(w0, w1);
    }
  }
  fence_async_smem();  // sQ is read by wgmma
  named_bar(1, 128);   // sQ and sNew written
  const int sw = lane & 7, a4 = lane & 3, g4 = lane >> 2;
  const float qks = a.qk_scale * ksc;
  const uint32_t sQa = su32(sQ), sPa = su32(sP);
  const uint64_t dq00 = w26desc(sQa), dq01 = w26desc(sQa + 32), dq10 = w26desc(sQa + 64), dq11 = w26desc(sQa + 96);
  const uint64_t dP = w26desc(sPa);  // P^T of kv head h, k-step ks: + (1024 h + 32 ks) / 16
  float mrow[2][2], lrow[2][2];  // [kv head][q head 2 a4 + j]: running max (log2 units, uniform over the warpgroup), row sum
  float o[2][4];                 // running O^T of kv head h (FP32): [0] (dim 16w+2g, q 2a), [1] (16w+2g, 2a+1), [2] (16w+2g+1, 2a),
                                 // [3] (16w+2g+1, 2a+1)
  float ot[2][4];                // the last tile's P V (wgmma accumulator, same layout), folded in once complete
  float pa[2][2], pf[2][2];      // its fold factors: O = O pa + pf O_t
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    mrow[h][0] = mrow[h][1] = -1e30f;
    lrow[h][0] = lrow[h][1] = 0.f;
    pa[h][0] = pa[h][1] = 1.f;
    pf[h][0] = pf[h][1] = 0.f;
    o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
    ot[h][0] = ot[h][1] = ot[h][2] = ot[h][3] = 0.f;
  }
  auto fold = [&]() {  // O = O pa + pf O_t (FP32)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[h][e] = fmaf(pf[h][e & 1], ot[h][e], o[h][e] * pa[h][e & 1]);
  };
  int stg = 0, ph = 0;
#pragma unroll 1
  for (int k = 0; k < ntiles; ++k) {
    mbar_wait(barF + 8 * stg, ph);
    // the previous tile's PV (issued before this tile's data landed: normally complete): O final for the tiles before, its
    // A registers and sP free. (A wait_group 1 that leaves a group in flight across the loop's back edge makes ptxas
    // serialize every wgmma: C7514.)
    wgmma_wait0();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
    fold();
    const int t0 = lo + k * TN;
    const int n = min(TN, hiE - t0);
    const uint32_t sK = su32(sKV + stg * SST);
    const uint32_t sV = sK + 16384;
    if (mine && tnew >= t0 && tnew < t0 + TN) {  // the new token's rows (zero-filled by the producer) from sNew
      if (tid < 16) {
        const int i = tnew - t0, ch = tid & 7;
        sts128(sK + (tid >> 3) * 16384 + i * 128 + ((ch ^ (i & 7)) << 4), lds128(su32(sNew) + (tid >> 3) * 128 + ch * 16));
        fence_async_smem();  // the K row is read by wgmma
      }
      named_bar(1, 128);
    }
    fence_async_smem();  // the stage's data -> the async proxy (wgmma)
    float s[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) s[h][hf][0] = s[h][hf][1] = s[h][hf][2] = s[h][hf][3] = 0.f;
    const uint64_t dK = w26desc(sK);
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint64_t kd = dK + (uint64_t)((hf * 8192 + 64 * h) >> 4);  // + bytes / 16 in the start-address field
        w26_qk(s[h][hf], kd, h ? dq10 : dq00, 0);
        w26_qk(s[h][hf], kd + 2, h ? dq11 : dq01, 1);
      }
    wgmma_commit();
    // V^T A fragments (built under the QK's latency) of this tile: warp w takes dims 16w.. of each kv head; k-step ks = positions 32 ks .. 32 ks + 31 = the
    // 16-token groups of warps 2 (ks & 1), 2 (ks & 1) + 1 of half ks >> 1 (lane l reads token row 64 (ks >> 1) + 32 (ks & 1) + l)
    uint32_t va[2][4][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(sV + (64 * (ks >> 1) + 32 * (ks & 1) + lane) * 128 + (((4 * h + warp) ^ sw) << 4), r0, r1, r2, r3);
        // bytes of r_m: (token 2a, dim 2g), (2a, 2g+1), (2a+1, 2g), (2a+1, 2g+1) of matrix m (tokens 8m.. of the 32)
        va[h][ks][0] = prmt(r0, r1, 0x6240u);  // dim 2g, positions 4a..4a+3 = tokens 2a, 2a+8, 2a+1, 2a+9
        va[h][ks][1] = prmt(r0, r1, 0x7351u);  // dim 2g+1
        va[h][ks][2] = prmt(r2, r3, 0x6240u);  // the second 16-token group
        va[h][ks][3] = prmt(r2, r3, 0x7351u);
      }
    wgmma_wait0();  // this tile's QK
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(s[h][hf][e])::"memory");
    // scores of the tile's empty positions (a partial last tile): -inf
    float x[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) x[h][hf][e] = s[h][hf][e];
    if (W26_MASK && n < TN) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (64 * hf + 16 * warp + g4 + 8 * (e >> 1) >= n) x[h][hf][e] = -INFINITY;
    }
    // exact running max: the warp's tokens (shuffles over the 8 lane groups), then the 4 warps (smem)
    float mx[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(fmaxf(x[h][0][j], x[h][0][2 + j]), fmaxf(x[h][1][j], x[h][1][2 + j]));
#pragma unroll
    for (int off = 4; off < 32; off <<= 1)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(mx[h][j], __shfl_xor_sync(FM, mx[h][j], off));
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
    named_bar(1, 128);
    {
      const float4 r0 = sRed[a4], r1 = sRed[4 + a4], r2 = sRed[8 + a4], r3 = sRed[12 + a4];
      mx[0][0] = fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x));
      mx[0][1] = fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y));
      mx[1][0] = fmaxf(fmaxf(r0.z, r1.z), fmaxf(r2.z, r3.z));
      mx[1][1] = fmaxf(fmaxf(r0.w, r1.w), fmaxf(r2.w, r3.w));
    }
    float nb[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float tm = mx[h][j] * qks;  // the tile's max (log2 units)
        const float dm = tm - mrow[h][j];  // > 0: the tile raises the running max
        const float e = ex2(-fabsf(dm));   // the fold factor that is not 1 (bitwise 2^(m_old - m_new) / 2^(tm - m_new))
        pa[h][j] = dm > 0.f ? e : 1.f;
        pf[h][j] = dm > 0.f ? 1.f : e;
        mrow[h][j] = fmaxf(mrow[h][j], tm);
        nb[h][j] = 8.f - tm;  // P scaled by 2^8 below the tile's max: e4m3 keeps 8 more binades of small weights
      }
    // P (FP32 exps, FP32 row sums), O rescaled, P^T as e4m3 into sP
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float p0 = ex2(fmaf(x[h][hf][0], qks, nb[h][0]));  // token g, q 2a
        const float p1 = ex2(fmaf(x[h][hf][1], qks, nb[h][1]));  // token g, q 2a+1
        const float p2 = ex2(fmaf(x[h][hf][2], qks, nb[h][0]));  // token g+8, q 2a
        const float p3 = ex2(fmaf(x[h][hf][3], qks, nb[h][1]));  // token g+8, q 2a+1
        ps0 += p0 + p2;
        ps1 += p1 + p3;
        const int r0 = 2 * a4, r1 = r0 + 1, cb = 4 * hf + warp;
        sts16(sPa + h * 1024 + r0 * 128 + ((cb ^ r0) << 4) + 2 * g4, e4m3x2_u16(p0, p2));
        sts16(sPa + h * 1024 + r1 * 128 + ((cb ^ r1) << 4) + 2 * g4, e4m3x2_u16(p1, p3));
      }
      lrow[h][0] = fmaf(pf[h][0], ps0, lrow[h][0] * pa[h][0]);
      lrow[h][1] = fmaf(pf[h][1], ps1, lrow[h][1] * pa[h][1]);
    }
    fence_async_smem();  // P^T -> the async proxy
    named_bar(1, 128);   // every warp's P^T is in sP (and every warp's previous PV has completed: sP was free)
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        w26_pv(ot[h], va[h][ks][0], va[h][ks][1], va[h][ks][2], va[h][ks][3], dP + (uint64_t)(64 * h + 2 * ks), ks);
    wgmma_commit();
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * stg);  // K read by the waited QK, V by ldmatrix (consumed by the issued PV)
    if (++stg == S) { stg = 0; ph ^= 1; }
  }
  wgmma_wait0();
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
  fold();

  // ---- the CTA's partial: O straight from the warpgroup accumulator (one thread per (row, 2 dims)), the row sums summed over
  // the 8 lane groups and the 4 warps in a fixed order, the running max uniform; consumers only (named barrier 1)
  {
    float lt[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float l = lrow[h][j];
        l += __shfl_xor_sync(FM, l, 4);
        l += __shfl_xor_sync(FM, l, 8);
        l += __shfl_xor_sync(FM, l, 16);
        lt[h][j] = l;
      }
    // sRed's last readers (the last tile's max exchange) passed that tile's P barrier: free
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(lt[0][0], lt[0][1], lt[1][0], lt[1][1]);
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row = 8 * h + 2 * a4 + j;
        *reinterpret_cast<float2*>(a.part + ((long long)row * G + c) * PST + 16 * warp + 2 * g4) = make_float2(o[h][j], o[h][2 + j]);
      }
    named_bar(1, 128);
    if (warp == 0 && g4 == 0) {
      const float4 u0 = sRed[a4], u1 = sRed[4 + a4], u2 = sRed[8 + a4], u3 = sRed[12 + a4];
      const float L[4] = {((u0.x + u1.x) + u2.x) + u3.x, ((u0.y + u1.y) + u2.y) + u3.y, ((u0.z + u1.z) + u2.z) + u3.z,
                          ((u0.w + u1.w) + u2.w) + u3.w};
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int row = 8 * h + 2 * a4 + j;
          *reinterpret_cast<float2*>(a.part + ((long long)row * G + c) * PST + 64) = make_float2(mrow[h][j], L[2 * h + j]);
        }
    }
  }
  named_bar(1, 128);  // every row of the partial is stored
  return;  // PDL completion orders every partial before its dependent merge.
}

// AD-056: pre-landed owner CTAs; same eight-warp FP32 merge after PDL completion.
template <int NI, int NW>
DEV void ad056_owner_prepared(const Args& a, int r, int G, const float* pdata, long long ostride, float* sXo, float vsc,
                   uint32_t graw, int w, int wfin, int lane, int bar, const float* const* ptrs, const float2* gates) {
  static_assert(NI <= 64, "at most two partials per lane");
  const int cc0 = w + NW * lane, cc1 = w + NW * (lane + 32);  // this lane's (m, l) slots i = lane, lane + 32
  const bool has0 = lane < NI && cc0 < G, has1 = lane + 32 < NI && cc1 < G;
  float2 ml0 = make_float2(-1e30f, 0.f), ml1 = make_float2(-1e30f, 0.f);
  if (has0) ml0 = __ldcg(reinterpret_cast<const float2*>(ptrs[w] + (long long)(NW * lane) * ostride + 64));
  if (has1) ml1 = __ldcg(reinterpret_cast<const float2*>(pdata + (long long)cc1 * ostride + 64));
  float2 v[NI];
  const float2* obase = reinterpret_cast<const float2*>(ptrs[w]) + lane;
#pragma unroll
  for (int i = 0; i < NI; ++i)
    v[i] = (w + NW * i < G) ? __ldcg(obase + (long long)i * NW * (ostride / 2))
                            : make_float2(0.f, 0.f);
  const float M = warp_max_f32(fmaxf(ml0.x, ml1.x));
  const float w0 = has0 ? ex2(ml0.x - M) : 0.f, w1 = has1 ? ex2(ml1.x - M) : 0.f;
  float L = w0 * ml0.y + w1 * ml1.y;
#pragma unroll
  for (int o = 16; o; o >>= 1) L += __shfl_xor_sync(FM, L, o);
  float x0 = 0.f, x1 = 0.f;
#pragma unroll
  for (int i = 0; i < NI; ++i) {  // fixed order
    const float wb = __shfl_sync(FM, i < 32 ? w0 : w1, i & 31);
    x0 = fmaf(wb, v[i].x, x0);
    x1 = fmaf(wb, v[i].y, x1);
  }
  float* sXw = sXo + w * PST;
  *reinterpret_cast<float2*>(sXw + 2 * lane) = make_float2(x0, x1);
  if (lane == 0) *reinterpret_cast<float2*>(sXw + 64) = make_float2(M, L);
  named_bar(bar, 32 * NW);
  if (w == wfin) {
    float Mt = -1e30f;
#pragma unroll
    for (int k = 0; k < NW; ++k) Mt = fmaxf(Mt, sXo[k * PST + 64]);
    float y0 = 0.f, y1 = 0.f, l = 0.f;
#pragma unroll
    for (int k = 0; k < NW; ++k) {  // fixed order
      const float s = ex2(sXo[k * PST + 64] - Mt);
      const float2 u = *reinterpret_cast<const float2*>(sXo + k * PST + 2 * lane);
      y0 = fmaf(s, u.x, y0);
      y1 = fmaf(s, u.y, y1);
      l = fmaf(s, sXo[k * PST + 65], l);
    }
    const float inv = __fdividef(vsc, l);
    y0 *= inv;
    y1 *= inv;
    float ss = y0 * y0 + y1 * y1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(FM, ss, o);
    const float rr = rsqrtf(ss * (1.f / 64.f) + EPS);
    const float2 denom = gates[lane];
    *reinterpret_cast<__nv_bfloat162*>(a.out + r * 64 + 2 * lane) =
        __floats2bfloat162_rn(__fdividef(y0 * rr, denom.x), __fdividef(y1 * rr, denom.y));
  }
}

template <int GC>
__global__ void __launch_bounds__(256, 1) b1_owner_pdl(const Args a, int runtime_G) {
  const int G = GC ? GC : runtime_G;
  __shared__ float sm[8 * PST];
  __shared__ const float* ptrs[8];
  __shared__ float2 gates[32];
  __shared__ float scale;
  const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) & 7, r = blockIdx.x;
  // Useful preparation from immutable inputs / dimensions only. No partial
  // contents may be consumed before the hardware completion dependency.
  if (lane == 0)
    ptrs[w] = a.part + ((long long)r * G + w) * PST;
  if (threadIdx.x == 0) scale = ldg_f32(a.vs);
  if (w == 4) {
    const uint32_t raw = ldg_u32(a.qkv + 1280 + r * 64 + 2 * lane);
    const float g0 = __uint_as_float(raw << 16), g1 = __uint_as_float(raw & 0xffff0000u);
    gates[lane] = make_float2(1.f + __expf(-g0), 1.f + __expf(-g1));
  }
  // All table writers publish to all readers in this CTA. The following PDL
  // wait separately orders global main-kernel partial writes before reads.
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
#ifndef AD056_TAIL_ORACLE
  ad056_owner_prepared<17, 8>(a, r, G, a.part + (long long)r * G * PST, PST,
                              sm, scale, 0u, w, 4, lane, 3, ptrs, gates);
#endif
}

template <int S> static size_t wdec_smem() {
  return 1024 + (size_t)S * 32768 + 1024 + 2048 + (size_t)S * TN * 4 + 16 * S + 256 + 256 + (size_t)8 * PST * 4;
}
template <int S, bool P1>
static int launch_wdec(const Args& a, int grid, cudaStream_t st) {
  const size_t smem = wdec_smem<S>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(b1w_dec<S, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute pdl_attr[1];
  pdl_attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = pdl_attr; cfg.numAttrs = 0;
  cudaError_t rc = cudaLaunchKernelEx(&cfg, b1w_dec<S, P1>, a);
  if (rc != cudaSuccess) return (int)rc;
  cfg.gridDim = dim3(16, 1, 1); cfg.dynamicSmemBytes = 0;
  cfg.numAttrs = 1;
  if (grid == 132) rc = cudaLaunchKernelEx(&cfg, b1_owner_pdl<132>, a, grid);
  else rc = cudaLaunchKernelEx(&cfg, b1_owner_pdl<0>, a, grid);
  if (rc != cudaSuccess) return (int)rc;
  return (int)cudaGetLastError();
}

}  // namespace b1p8

void b1_run(torch::Tensor qkv, int64_t qkv_stride, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc,
            torch::Tensor pt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor part,
            torch::Tensor cnt, torch::Tensor out, int64_t L, int64_t W, int64_t page, double qk_scale, int64_t grid,
            int64_t stages, int64_t Lr) {
  b1p8::Args a;
  a.Lr = (int)Lr;
  a.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  a.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  a.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  a.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  a.pt = reinterpret_cast<const int*>(pt.data_ptr());
  a.seq = reinterpret_cast<const int*>(seq.data_ptr());
  a.ks = reinterpret_cast<const float*>(ks.data_ptr());
  a.vs = reinterpret_cast<const float*>(vs.data_ptr());
  a.part = reinterpret_cast<float*>(part.data_ptr());
  a.mk = reinterpret_cast<int*>(cnt.data_ptr());
  a.flags = reinterpret_cast<int*>(cnt.data_ptr()) + 256;
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.W = (int)W;
  const int64_t nsh = L == 8 ? grid / 2 : grid;  // verify: CTA pairs share a key range (head split)
  const int64_t tile = L == 8 ? 256 : 128;
  const int64_t nt = (W + tile - 1) / tile;
  a.sh = (int)(nt / nsh);
  a.rm = (int)(nt % nsh);
  a.page = (int)page;
  a.qkv_stride = (int)qkv_stride;
  a.nown = (int)(16 * Lr < grid ? 16 * Lr : grid);
  a.qk_scale = (float)qk_scale;
  a.depth = (int)((stages >> 16) & 255);
  a.warm = (int)((stages >> 29) & 1);
  const int ns = (int)(stages & 255);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int rc = -1;
  const bool p1 = page == 1;
  const bool wgd = (stages >> 30) & 1;  // ATT-026: decode on the wgmma consumer
  if (L == 1 && ns == 4 && wgd) rc = p1 ? b1p8::launch_wdec<4, true>(a, (int)grid, st) : b1p8::launch_wdec<4, false>(a, (int)grid, st);
  if (L == 8 && Lr != 8 && ns == 3) rc = p1 ? b1p8::launch_ver<3, true, true>(a, (int)grid, st) : b1p8::launch_ver<3, false, true>(a, (int)grid, st);
  else if (L == 8 && ns == 3) rc = p1 ? b1p8::launch_ver<3, true>(a, (int)grid, st) : b1p8::launch_ver<3, false>(a, (int)grid, st);
  if (L == 8 && Lr == 8 && ns == 4) rc = p1 ? b1p8::launch_ver<4, true>(a, (int)grid, st) : b1p8::launch_ver<4, false>(a, (int)grid, st);
  TORCH_CHECK(rc == 0, "b1_run: launch failed (", rc, ")");
}
'''

_B1_CPP = (r"""void b1_run(torch::Tensor qkv, int64_t qkv_stride, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor part, torch::Tensor cnt, torch::Tensor out, int64_t L, int64_t W, int64_t page, double qk_scale, int64_t grid, int64_t stages, int64_t Lr);""")

B1_ENABLE = True
B1_QLENS = (1, 8)          # q_len values on the B = 1 path
B1_STAGES = {1: 4, 8: 3}   # ring stages per q_len
B1_DEPTH = {1: 2, 8: 2}    # producer landing-gated issue depth per q_len (lab-measured; 0: as many as the ring holds)
B1_WARM = 1                # producer: touch the epilogue's lines (partial, counter, output) after its last tile
B1_WGD = 1                 # ATT-026: decode on b1w_dec (FP8 wgmma consumers, tokens on M; 0: b1_dec)
_B1 = {}
_B1_VER_SRC = _B1_COMMON_SRC + r'''// AD-114: the packed-half consumer (AD-107 / AD-112's form in b1_ver): f16 QK^T accumulators, packed scale / exp / max / sums
// S = Q K^T with f16 accumulators, both operands from shared memory; the first k-step (scale-d false: pure outputs, as wg_qk_ss0)
DEV void wg_qk_ss0_h(uint32_t (&d)[32], uint64_t qdesc, uint64_t kdesc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, %32, %33, p, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
        "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
        "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "l"(qdesc), "l"(kdesc)
      : "memory");
}
// S (+)= Q K^T with f16 accumulators, both operands from shared memory
DEV void wg_qk_ss_h(uint32_t (&d)[32], uint64_t qdesc, uint64_t kdesc, int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, %32, %33, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(qdesc), "l"(kdesc), "r"(scale_d)
      : "memory");
}
DEV uint32_t a114_hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
DEV uint32_t a114_hmax2(uint32_t a, uint32_t b) {  // per-half maximum (-inf halves never win; a NaN half yields the other, as fmaxf)
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t a114_hadd2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// AD-125: attention-only approximate exp2, keeping both scores packed.
// In the half binade [32,63], x+47 has code 0x5000+round(32*(x+15)).
// Subtracting the base and shifting by five produces scale-one f16 P bits.
// Thus x=0 maps to 1 and x=8 maps to 256, preserving the existing FP8 scale.
// The mantissa uses the permitted bit-level attention exp2 approximation;
// additional log2 quantization is at most 1/64. The final P stays E4M3.
// Masked -inf maps to zero. The exact running maximum bounds live x near 8;
// clamping at 16 is defensive. Each half difference is at most 0x3e0, so the
// subtraction and shift cannot borrow or carry across halves. No edge changes.
DEV uint32_t a114_ex2h2(uint32_t x) {
  uint32_t shifted, lower, bounded;
  asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(shifted) : "r"(x), "r"(0x51e051e0u));
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(lower) : "r"(shifted), "r"(0x50005000u));
  asm("min.f16x2 %0, %1, %2;\n" : "=r"(bounded) : "r"(lower), "r"(0x53e053e0u));
  return (bounded - 0x50005000u) << 5;
}
DEV float a114_lo(uint32_t w) {
  float f;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.f32.f16 %0, lo;\n}\n" : "=f"(f) : "r"(w));
  return f;
}
DEV float a114_hi(uint32_t w) {
  float f;
  asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.f32.f16 %0, hi;\n}\n" : "=f"(f) : "r"(w));
  return f;
}
DEV uint32_t a114_h2(float x) {  // (x, x) rounded to f16
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(d) : "f"(x));
  return d;
}
DEV float a114_f16rd(float x) {  // x rounded toward -inf to an f16 value, as an FP32 (+huge -> 65504)
  float r;
  asm("{\n .reg .b16 h;\n cvt.rm.f16.f32 h, %1;\n cvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "f"(x));
  return r;
}
// two f16x2 exps -> four e4m3 bytes (a.lo in the lowest byte, then a.hi, b.lo, b.hi), round to nearest even (P <= 2^8 never
// saturates); volatile for the same reason as pk4v (kept in program order before the barrier that precedes the PV wgmmas)
DEV uint32_t a114_pk4(uint32_t a, uint32_t b) {
  uint32_t r;
  asm volatile("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
               " mov.b32 %0, {lo, hi};\n}\n"
               : "=r"(r) : "r"(a), "r"(b));
  return r;
}

// AD-114 v2: O (+)= P [V | 1] over 32 keys: B = V^T plus 8 rows of e4m3 ones ([72 rows][32 key slots], K-major, 128B swizzle), so
// accumulator columns 64..71 (d[32 .. 35]) are the row sums of P; FP32 accumulators
DEV void wg_pv8_72(float (&d)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35"
      "}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)
      : "memory");
}

// PADL (ATT-034): a block of Lr = a.Lr in 2..7 tokens on the 8-token layout: the first new token is T - Lr, the q rows and new K / V
// rows of token slots >= Lr read nothing (zero q: finite scores; the new rows are never built, stored or attended since their
// positions are >= T), and the owner rows are the 16 Lr of the real tokens (a.nown).
template <int S, bool P1, bool PADL = false>
__global__ void __launch_bounds__(384, 1) b1_ver(const Args a) {
  constexpr int L_ = 8, PF = S, TN2 = 2 * TN;  // a tile: 256 keys of one kv head (two halves of 128)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  uint8_t* sKV = smem;                                            // S x [K 16 KB | V 16 KB]
  uint8_t* sVh = smem + S * 32768;                                // B1V_P8: the V^T ring, 4 slots x [2 halves][64 dims][128 B]
                                                                  // e4m3, 128B swizzle; else [2 warpgroups][256 tokens][128 B] f16 V
  uint8_t* sQ = sVh + 73728;                                      // the head's Q tile: 64 rows x 128 B, 128B swizzle
                                                                  // (dims in chunks 0-3, the position indicator in 4-5)
  uint8_t* sB = sQ + 8192;                                        // score-mask bias: 128 rows x 128 B, 128B swizzle
                                                                  // (columns: half 0 | half 1 | zeros)
  int* sIdx = reinterpret_cast<int*>(sB + 16384);                 // PF x [2 halves][16 row groups][8]
  uint64_t* bars = reinterpret_cast<uint64_t*>(sIdx + PF * TN2);  // full[S], empty[S] (B1V_P8: + V^T full[4])
  uint8_t* sNew = reinterpret_cast<uint8_t*>(bars + 2 * S + 4 * B1V_P8);  // [8 tokens][K 128 B | V 128 B]
  float* sX = reinterpret_cast<float*>(sNew + 2048);              // owner: 8 warps x PST
  float* sQks = sX + 8 * PST;                                     // the score scale (re-read inside each exp turn)
  float* sPin = sQks + 4;                                         // 256 consumer threads: row sums stored before the arrive
  const uint32_t barF = su32(bars), barE = barF + 8 * S;
  const uint32_t barT = barE + 8 * S;  // V^T full[4]: tile v's V^T is in ring slot v & 3 (arrivals: the 4 producer warps)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = blockIdx.x, G = gridDim.x;
  const bool prod = warp < 4;
  const bool owner = c < a.nown;  // merges row c (= position c / 16, q head c % 16)
  const int ct = tid - 128;       // consumer thread 0..255
  // head split: CTAs 2 sp and 2 sp + 1 share key range sp, each one kv head hc (its 64 B of every cache row); the
  // ring's 128 B rows hold half 0 (keys t0 + row) in bytes 0-63 and half 1 (keys t0 + 128 + row) in bytes 64-127, one
  // consumer warpgroup per half over the same 64 rows (8 positions x the head's 8 q heads), merged at the end
  const int hc = c & 1, sp = c >> 1, Gp = G >> 1;
  int fcnt = 0;
  (void)fcnt;
  if (tid == 0) CST(0);

  // ---- entry: this CTA's first page-table entries first (no division, nothing waited on before they are issued),
  // then every other independent load
  int lo = (sp * a.sh + min(sp, a.rm)) * TN2;
  int hi = min(a.W, lo + (a.sh + (sp < a.rm ? 1 : 0)) * TN2);
  const int pch = tid & 7, pr0 = tid >> 3;  // producer: 16 B chunk pch of rows of the row group pr0 of a tile
  auto issue_idx = [&](int g, int slot, int lo_, int hi_) {  // this thread loads the entries of row group pr0's row pch
    const int rr = 32 * (pr0 >> 2) + 4 * pch + (pr0 & 3);   // entry pr0 * 8 + j <-> row 32 (pr0 >> 2) + 4 j + (pr0 & 3)
    const int tt = lo_ + g * TN2 + rr;
    if (tt < hi_) cpa4(su32(sIdx + slot * TN2 + pr0 * 8 + pch), a.pt + (P1 ? tt : tt / a.page));
    if (tt + TN < hi_) cpa4(su32(sIdx + slot * TN2 + TN + pr0 * 8 + pch), a.pt + (P1 ? tt + TN : (tt + TN) / a.page));
  };
  if (prod) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {  // before the length is known: hi may pass it
      issue_idx(p, p, lo, hi);
      cpa_commit();
    }
  }
  const int T = ldg_s32(a.seq);
  const float ksc = ldg_f32(a.ks), vsc = ldg_f32(a.vs);
  uint4 qr[4], nr = make_uint4(0u, 0u, 0u, 0u);
  long long locj = 0;
  uint32_t graw = 0u;
  if (!prod) {
    // q rows: consumer thread ct -> row ct / 2 (position j = row / 16, q head row % 16), dims 32 (ct % 2) ..
    const int row = ct >> 1, j = row >> 4, hq = row & 15;
    const int jq = PADL ? min(j, a.Lr - 1) : j;  // PADL: a token slot >= Lr has no row to read (clamped, then zeroed)
    const __nv_bfloat16* qp = a.qkv + (long long)jq * a.qkv_stride + hq * 64 + (ct & 1) * 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qr[i] = make_uint4(0u, 0u, 0u, 0u);
      if ((hq >> 3) == hc) qr[i] = ldg16(qp + 8 * i);  // ATT-059: this CTA's kv head's rows only
      if (PADL && j >= a.Lr) qr[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    // new K/V of token (consumer warp) w8 = ct / 32: lanes 0-15 K (2 heads x 64), 16-31 V
    const int w8 = ct >> 5, w8r = PADL ? min(w8, a.Lr - 1) : w8;  // PADL: a slot >= Lr is never used (its position is >= T)
    nr = ldg16(a.qkv + (long long)w8r * a.qkv_stride + 1024 + lane * 8);
    locj = ldg_s64(a.loc + w8r);
    if (owner && w8 == 0) {
      const int jo = c >> 4, ho = c & 15;
      graw = ldg_u32(a.qkv + (long long)jo * a.qkv_stride + 1280 + ho * 64 + 2 * lane);
    }
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      mbar_init(barF + 8 * s, 128);
      mbar_init(barE + 8 * s, 4);  // the 4 warps of the warpgroup that processes the tile
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) mbar_init(barT + 8 * j, 4);  // the 4 producer warps
  }
  __syncthreads();  // mbarriers initialized
  if (tid == 0) CST(1);
  // ---- the length
  if (2 * T < a.W) {
    const int nt = (T + TN2 - 1) / TN2;
    const int sh = nt / Gp, rm = nt % Gp;
    lo = (sp * sh + min(sp, rm)) * TN2;
    hi = min(T, lo + (sh + (sp < rm ? 1 : 0)) * TN2);
    if (prod) {
      cpa_wait<0>();
#pragma unroll
      for (int p = 0; p < PF; ++p) {
        issue_idx(p, p, lo, hi);
        cpa_commit();
      }
    }
  }
  const int hiE = min(hi, T);
  const int span = max(hiE - lo, 0);
  const int ntiles = (span + TN2 - 1) / TN2;
  const int tn0 = T - (PADL ? a.Lr : L_);     // the block's first new token
  const bool mine = max(tn0, lo) < hiE;       // this CTA owns some of the new tokens

  if (prod) {
    // -------------------------------------------------------------------------------------------------- producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(B1V_PREG) : "memory");
    const int hf = pch >> 2;  // this thread's chunks: half hf (keys t0 + 128 hf + row), head hc's bytes 16 (pch & 3) ..
    const uint8_t* kb = a.kc + hc * 64 + (pch & 3) * 16;
    const uint8_t* vb = a.vc + hc * 64 + (pch & 3) * 16;
    // warp pw copies key rows 32 pw .. 32 pw + 31 of both halves (row 32 pw + 4 j + pq: 4 rows x 2 halves per cp.async
    // instruction, as before) and later transposes exactly those rows: the refill of a stage needs no producer barrier
    const int pw = tid >> 5, pq = (tid >> 3) & 3;
    const uint32_t prb = su32(sKV) + (uint32_t)(32 * pw + pq) * 128u;
    const uint32_t dstA = prb + ((uint32_t)(pch ^ pq) << 4), dstB = prb + ((uint32_t)(pch ^ (pq + 4)) << 4);  // j even / odd
    const int DT = min(max(a.depth, 1), S - 1);  // tile v is transposed right after tile v + DT's issue (the landing gate
                                                 // has seen v land), the last DT tiles after the loop
    int relseen = -1;  // the last tile whose stage release (its QK done) this thread has waited for
    int synced = 0;    // named barrier 6 passed: the consumers' sNew is written
    // ldmatrix.x4.trans source of lane 8 m + r: key row 32 pw + lane, 16 B chunk cc ^ r (cc = 4 hs + dim group, XORed in)
    const uint32_t lsrc = su32(sKV) + 16384u + (uint32_t)(32 * pw + lane) * 128u + ((uint32_t)(lane & 7) << 4);
    // byte permutes of the transposed pairs (lane: dims 2 (lane >> 2), + 1 of 16; keys 2 (lane & 3), + 1 of each 8): selector
    // 0x6420 = the even dim's 4 key slots, 0x7531 = the odd dim's; swapped for dims 8..15 so that each stmatrix matrix holds 8
    // dims with distinct (dim & 7): bank-conflict-free stores into the swizzled V^T rows
    const uint32_t sel0 = (lane >> 2) < 4 ? 0x6420u : 0x7531u, sel1 = sel0 ^ 0x1111u;
    // stmatrix.x4 row address of lane 8 m + r: V^T row (dim) sn of the 16-dim group, 16 B chunk 2 pw + (m >> 1) (key slots
    // 0-15 / 16-31 of this warp's 32 keys), XOR row & 7
    const int sm = lane >> 3, sr = lane & 7, sn = 2 * sr + ((sm & 1) ^ (sr >> 2)), sq = 2 * pw + (sm >> 1);
    const uint32_t sdst = su32(sVh) + (uint32_t)sn * 128u + ((uint32_t)(sq ^ (sn & 7)) << 4);
    auto transpose = [&](int v) {
      const int sv = v % S;
      mbar_wait(barF + 8 * sv, (v / S) & 1);  // tile v has landed (every producer thread's copies)
      if (v >= 4 && v - 2 > relseen) {        // slot v & 3 held tile v - 4: free once tile v - 2's QK is done (the same
        const int u = v - 2;                  // warpgroup retired PV(v - 4) before it)
        mbar_wait(barE + 8 * (u % S), (u / S) & 1);
        relseen = u;
      }
      const int t0 = lo + v * TN2;
      if (mine && t0 + min(TN2, hiE - t0) > tn0) {  // the tile holds new tokens: their V rows (zero-filled) from sNew
        if (!synced) {
          named_bar(6, 384);
          synced = 1;
        }
        const int jt = lane >> 2, cc = lane & 3, tok = tn0 + jt;
        if (tok < hiE) {
#pragma unroll
          for (int hs = 0; hs < 2; ++hs) {
            const int i = tok - t0 - TN * hs;
            if (i >= 32 * pw && i < 32 * pw + 32)
              sts128(su32(sKV) + (uint32_t)sv * 32768u + 16384u + (uint32_t)i * 128u + ((uint32_t)((4 * hs + cc) ^ (i & 7)) << 4),
                     lds128(su32(sNew) + (uint32_t)jt * 256u + 128u + (uint32_t)hc * 64u + (uint32_t)cc * 16u));
          }
        }
        __syncwarp();
      }
      const uint32_t src = lsrc + (uint32_t)sv * 32768u, dst = sdst + (uint32_t)(v & 3) * 18432u;  // AD-114 v2: 72-row halves
#pragma unroll
      for (int hs = 0; hs < 2; ++hs) {  // per half: the 4 loads in flight together, then the permutes and stores
        uint32_t r[4][4];
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) ldsm4t(src ^ ((uint32_t)(4 * hs + dg) << 4), r[dg][0], r[dg][1], r[dg][2], r[dg][3]);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg)
          stsm4(dst + (uint32_t)(hs * 9216 + dg * 2048), prmt(r[dg][0], r[dg][1], sel0), prmt(r[dg][0], r[dg][1], sel1),
                prmt(r[dg][2], r[dg][3], sel0), prmt(r[dg][2], r[dg][3], sel1));
      }
      // no proxy fence here: its MEMBAR would wait on this thread's in-flight copies; the consumers fence after their barT
      // wait (as for the cp.async data after barF)
      __syncwarp();
      if (lane == 0) mbar_arrive(barT + 8 * (v & 3));
      if (tid == 0 && (v < 2 || v == ntiles - 1)) CST(v < 2 ? 29 + v : 31);
    };
    int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
    for (int g = 0; g < ntiles + DT; ++g) {  // DT more iterations transpose the last tiles (one copy of the transpose code)
      if (g < ntiles) {
      cpa_wait<PF - 1>();  // tile g's entries (its group) have landed
      __syncwarp();
      if (g >= S) {
        mbar_wait(barE + 8 * stg, ph ^ 1);
        relseen = g - S;
      }
      // landing-gated issue: tile g - depth has landed (B1V_FIRST1: tile 0 alone first, so it lands early; the
      // deeper stream starts once it has)
      const int dep = (B1V_FIRST1 && g == 1) ? 1 : a.depth;
      if (dep && g >= dep) {
        const int gd = g - dep;
        mbar_wait(barF + 8 * (gd % S), (gd / S) & 1);
        if (tid == 0 && gd < 6) CST(8 + gd);
      }
      const int t0 = lo + g * TN2 + TN * hf, n = min(TN, hiE - t0);  // this thread's half
      const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * TN2 + TN * hf + pr0 * 8);
      const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * TN2 + TN * hf + pr0 * 8 + 4);
      const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
      const uint32_t dA = dstA + stg * 32768, dB = dstB + stg * 32768;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int i = 32 * pw + 4 * j + pq, tok = t0 + i;
        const uint32_t dj = ((j & 1) ? dB : dA) + (uint32_t)j * 512u;
        const bool ok = i < n && tok < tn0;  // new tokens' rows: zero-filled here, written from sNew
        const int e = ok ? ea[j] : 0;
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)(tok & (a.page - 1))) * 128u;
        cpa16h(dj, kb + off, ok ? 16 : 0);  // 64 B of a 128 B line: the partner CTA reads the rest
        cpa16h(dj + 16384, vb + off, ok ? 16 : 0);
      }
      cpa_arrive(barF + 8 * stg);
      if (tid == 0 && g < 6) CST(2 + g);
      __syncwarp();  // every lane of the row group read this slot before it is refilled
      issue_idx(g + PF, slot, lo, hiE);
      cpa_commit();
      if (++stg == S) { stg = 0; ph ^= 1; }
      if (++slot == PF) slot = 0;
      }
      if (g >= DT) transpose(g - DT);
    }
    if (!synced) named_bar(6, 384);  // (no tile of this CTA holds a new token) the barrier's producer side, once
    cpa_wait<0>();
    if (tid == 0) CST(21);
    // the epilogue's first global accesses (this CTA's partial, the counter, the owner's output row): touched now,
    // while the consumers finish, so their address translations are warm when the epilogue needs them
    if (tid < 32 && a.warm) {
      if (tid < 17) prefetch_l2(a.part + (long long)c * 64 * PST + tid * 64);
      if (tid == 17) prefetch_l2(a.mk);
      if (tid == 18 && owner) prefetch_l2(a.out + c * 64);
    }
    return;
  }

  // -------------------------------------------------------------------------------------------------- consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(B1V_CREG) : "memory");
  {
    // q: RMSNorm over each head's 64 dims (two threads per row), rounded to e4m3 (5.473 folded into the scale)
    float x[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float y[8];
      bf16x8(qr[i], y);
#pragma unroll
      for (int k = 0; k < 8; ++k) x[8 * i + k] = y[k];
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FM, ss, 1);
    const float r = rsqrtf(ss * (1.f / 64.f) + EPS);
    {  // this CTA's head: tile row R = position * 8 + q head % 8, dims 32 (ct & 1) .. in 16 B chunks 2 (ct & 1) + 0, 1
      const int qrow = ct >> 1, qj = qrow >> 4, qh = qrow & 15;
      if ((qh >> 3) == hc) {
        const int R = qj * 8 + (qh & 7);
        const uint32_t rb = su32(sQ) + R * 128;
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          const float* xx = x + 16 * c2;
          const uint4 v = make_uint4(pk4(xx[0] * r, xx[1] * r, xx[2] * r, xx[3] * r),
                                     pk4(xx[4] * r, xx[5] * r, xx[6] * r, xx[7] * r),
                                     pk4(xx[8] * r, xx[9] * r, xx[10] * r, xx[11] * r),
                                     pk4(xx[12] * r, xx[13] * r, xx[14] * r, xx[15] * r));
          sts128(rb + (((2 * (ct & 1) + c2) ^ (R & 7)) << 4), v);
        }
        if ((ct & 1) == 0) {  // the position indicator: k = position -> 448 (e4m3 0x7e), k 0..31 of chunks 4-5
          const uint32_t ind = 0x7eu << (8 * (qj & 3));
          sts128(rb + ((4 ^ (R & 7)) << 4), make_uint4(qj < 4 ? ind : 0u, qj < 4 ? 0u : ind, 0u, 0u));
          sts128(rb + ((5 ^ (R & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
        }
        fence_async_smem();  // the tile is read by the QK wgmmas (async proxy)
      }
    }
    // the new tokens' K/V rows (token w8 = consumer warp) inside this CTA's range
    const int w8 = ct >> 5, tok = tn0 + w8;
    if (tok >= lo && tok < hiE) {
      float y[8];
      bf16x8(nr, y);
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s2 += y[i] * y[i];
      s2 += __shfl_xor_sync(FM, s2, 1);
      s2 += __shfl_xor_sync(FM, s2, 2);
      s2 += __shfl_xor_sync(FM, s2, 4);
      const float rk = (lane < 16) ? rsqrtf(s2 * (1.f / 64.f) + EPS) / ksc : 1.f / vsc;
      const uint32_t w0 = pk4(y[0] * rk, y[1] * rk, y[2] * rk, y[3] * rk);
      const uint32_t w1 = pk4(y[4] * rk, y[5] * rk, y[6] * rk, y[7] * rk);
      sts64(su32(sNew + w8 * 256 + lane * 8), w0, w1);
      if (((lane >> 3) & 1) == hc)  // this CTA's head (the partner stores the other)
        *reinterpret_cast<uint2*>((lane < 16 ? a.kc : a.vc) + locj * 128 + (lane & 15) * 8) = make_uint2(w0, w1);
    }
  }
  {  // the bias tile starts all zero (16 KB: 64 B per consumer thread)
    const uint32_t zb = su32(sB) + ct * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) sts128(zb + 16 * i, make_uint4(0u, 0u, 0u, 0u));
    {  // AD-114 v2: the ones rows of the V^T ring (rows 64-71 of each half of each slot, e4m3 1.0 = 0x38; swizzle-free since every
       // byte is equal; the producer's transposes write rows 0-63 only): 8 regions x 1 KB, 32 B per consumer thread
      const int r = ct >> 5;
      const uint32_t ob = su32(sVh) + (uint32_t)(r >> 1) * 18432u + (uint32_t)(r & 1) * 9216u + 8192u + (uint32_t)(ct & 31) * 32u;
      sts128(ob, make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
      sts128(ob + 16, make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
    }
    fence_async_smem();
    if (ct == 0) {
      *sQks = a.qk_scale * ksc;
      reinterpret_cast<uint32_t*>(sQks)[1] = a114_h2(a.qk_scale * ksc);  // AD-114: the packed f16 scale the exps re-read
    }
  }
  named_bar(5, 256);  // sQ, sB, sNew, the scale written (both consumer warpgroups)
  named_arrive(6, 384);  // the producer may read sNew (the new tokens' V rows) from here on

  const float qks = a.qk_scale * ksc;
  const float sch = a114_lo(a114_h2(qks));  // AD-114: the f16 score scale every tile's exps apply, as an FP32
  const int h = (warp >> 2) - 1, wq = warp & 3, g4 = lane >> 2, a4 = lane & 3;
  uint32_t sl[32], sh[32];  // AD-114: S of the tile's halves as f16x2 QK accumulators (even registers row g4, odd g4 + 8)
  float o[36];  // O; AD-114 v2: o[32], o[33] (o[34], o[35]) = the row sums of row g4 (g4 + 8): the ones columns
  uint32_t pv0[16], pv1[16];     // e4m3 P of the halves: PV k-step c's A operand = P[4 c .. 4 c + 3]
#pragma unroll
  for (int k = 0; k < 32; ++k) { sl[k] = 0u; sh[k] = 0u; }
#pragma unroll
  for (int k = 0; k < 36; ++k) o[k] = 0.f;
  float m0 = -1e30f, m1 = -1e30f;  // running row max (log2 units); the FP32 row sums ride in o[32 .. 35]
  const int vt = wq * 32 + lane, vsw = vt & 7;
  const uint32_t qd0 = (su32(sKV) >> 4) | 0x10000u;
  const uint32_t pt_lo = (su32(sVh) >> 4) | 0x10000u;  // the V^T ring's descriptor (AD-114 v2: slot j: + 1152 j, half: + 576)
  const uint32_t qt_lo = (su32(sQ) >> 4) | 0x10000u;  // the Q tile's descriptor (same layout as a K stage half)
  const uint32_t bt_lo = (su32(sB) >> 4) | 0x10000u;  // the bias tile's
  const uint32_t pin = su32(sPin + ct), qks_a = su32(sQks);

  auto t0_of = [&](int kk, int hs) { return lo + kk * TN2 + TN * hs; };
  auto n_of = [&](int kk, int hs) { return min(TN, hiE - (lo + kk * TN2 + TN * hs)); };
  // S = Q K^T over half hs (keys t0 + 128 hs + 0..127) + indicator x bias column bcol (the masks)
  // AD-114: f16 accumulators; the bias k-step's -200704 overflows them to -inf on every masked key
  auto qk_half = [&](uint32_t (&Sx)[32], int sg, int hs, uint32_t bcol) {
    const uint32_t dlo = qd0 + sg * 2048 + 4 * hs;
    wg_qk_ss0_h(Sx, ((uint64_t)VDHI << 32) | qt_lo, ((uint64_t)VDHI << 32) | dlo);
    wg_qk_ss_h(Sx, ((uint64_t)VDHI << 32) | (qt_lo + 2), ((uint64_t)VDHI << 32) | (dlo + 2), 1);
    wg_qk_ss_h(Sx, ((uint64_t)VDHI << 32) | (qt_lo + 4), ((uint64_t)VDHI << 32) | (bt_lo + bcol), 1);
  };
  auto release = [&](int sg) {
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * sg);
  };
  // the new tokens' K rows of half hs of tile kk into stage sg (warp 0 of the warpgroup); true if the half holds any
  auto newk = [&](int sg, int kk, int hs) -> bool {
    const int t0 = t0_of(kk, hs), n = n_of(kk, hs);
    const bool any = mine && t0 + n > tn0;
    if (any && wq == 0) {
      const int jt = lane >> 2, cc = lane & 3, i = tn0 + jt - t0;
      if (i >= 0 && i < n) {
        const uint4 kv = lds128(su32(sNew) + jt * 256 + hc * 64 + cc * 16);
        sts128(su32(sKV + sg * 32768) + i * 128 + (((4 * hs + cc) ^ (i & 7)) << 4), kv);
      }
    }
    return any;
  };
  // the last tile's bias rows: key vt of half hs gets -448 (e4m3 0xfe) at k = p for each block position p it is masked
  // for (past the range end, or beyond the position's causal limit); k 8..31 stay zero
  auto bias_rows = [&](int kk) {
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
      const int n = n_of(kk, hs), pnew = tn0 - t0_of(kk, hs);
      uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const bool mk = vt >= min(n, pnew + p + 1);
        if (p < 4) w0 |= mk ? (0xfeu << (8 * p)) : 0u;
        else w1 |= mk ? (0xfeu << (8 * (p - 4))) : 0u;
      }
      sts128(su32(sB) + vt * 128 + (((2 * hs) ^ vsw) << 4), make_uint4(w0, w1, 0u, 0u));
    }
  };
  // the new tokens are the range's last positions: when the last tile holds fewer keys than them, the rest end the
  // previous tile's half 1 -> their K rows injected there too, and their causal masks (no range end inside that half)
  // written into bias column 6 (zero for every other tile), read by that half's bias k-step
  auto prev_rows = [&](int sg, int kk) {
    newk(sg, kk, 1);
    const int n = n_of(kk, 1), pnew = tn0 - t0_of(kk, 1);
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const bool mk = vt >= min(n, pnew + p + 1);
      if (p < 4) w0 |= mk ? (0xfeu << (8 * p)) : 0u;
      else w1 |= mk ? (0xfeu << (8 * (p - 4))) : 0u;
    }
    sts128(su32(sB) + vt * 128 + ((6 ^ vsw) << 4), make_uint4(w0, w1, 0u, 0u));
  };
  // AD-114: this thread's maxima of its two rows over both halves' f16 scores: packed max trees (16 + 8 + 4 + 2 + 1 per row), then
  // the two halves of the last pair
  auto tmax_h = [&](float& mx0, float& mx1) {
    uint32_t t0[16], t1[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      t0[j] = a114_hmax2(sl[2 * j], sh[2 * j]);
      t1[j] = a114_hmax2(sl[2 * j + 1], sh[2 * j + 1]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { t0[j] = a114_hmax2(t0[j], t0[j + 8]); t1[j] = a114_hmax2(t1[j], t1[j + 8]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { t0[j] = a114_hmax2(t0[j], t0[j + 4]); t1[j] = a114_hmax2(t1[j], t1[j + 4]); }
#pragma unroll
    for (int j = 0; j < 2; ++j) { t0[j] = a114_hmax2(t0[j], t0[j + 2]); t1[j] = a114_hmax2(t1[j], t1[j + 2]); }
    t0[0] = a114_hmax2(t0[0], t0[1]);
    t1[0] = a114_hmax2(t1[0], t1[1]);
    mx0 = fmaxf(a114_lo(t0[0]), a114_hi(t0[0]));
    mx1 = fmaxf(a114_lo(t1[0]), a114_hi(t1[0]));
  };
  auto quadmax = [&](float& mx0, float& mx1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(FM, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FM, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FM, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FM, mx1, 2));
  };
  // AD-114: x = s f16(qks) + b (b = 8 - m, an f16 value) in one fused f16x2 FMA per register, P = e4m3 of ex2.approx.f16x2(x)
  // (P <= 2^8); v2: no row sums here (the PV's ones columns add them). Register 4 kk (row g4) and 4 kk + 2 hold
  // this thread's keys 16 kk + 2 a4, + 1 and 16 kk + 8 + 2 a4, + 1 of the half (4 kk + 1 / 4 kk + 3: the same keys of row g4 + 8):
  // exactly the PV k-slots 4 a4 .. 4 a4 + 3 of A register P[2 kk] (P[2 kk + 1]), as the FP32 form packed them
  auto sexp8_half = [&](const uint32_t (&Sx)[32], uint32_t (&P)[16], uint32_t sc2, uint32_t nb0, uint32_t nb1) {
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const uint32_t e0 = a114_ex2h2(a114_hfma2(Sx[4 * kk + 0], sc2, nb0));
      const uint32_t e1 = a114_ex2h2(a114_hfma2(Sx[4 * kk + 1], sc2, nb1));
      const uint32_t e2 = a114_ex2h2(a114_hfma2(Sx[4 * kk + 2], sc2, nb0));
      const uint32_t e3 = a114_ex2h2(a114_hfma2(Sx[4 * kk + 3], sc2, nb1));
      P[2 * kk] = a114_pk4(e0, e2);      // row g4
      P[2 * kk + 1] = a114_pk4(e1, e3);  // row g4 + 8
    }
  };
  // PV k-steps of half hs (keys 128 hs + 32 c ..) of V^T ring slot vs, A = P
  auto pv8_half = [&](const uint32_t (&P)[16], uint32_t pbase, int hs) {
#pragma unroll
    for (int c = 0; c < 4; ++c)
      wg_pv8_72(o, P[4 * c], P[4 * c + 1], P[4 * c + 2], P[4 * c + 3], ((uint64_t)VDHI << 32) | (pbase + 576u * hs + 2u * c));
  };
  // one tile: wait, (last tile: new K rows + bias rows), QK (+ masks), (f16 path: V widened + published), stage released,
  // row max -> online softmax rescale, the exps in this warpgroup's MUFU turn, (e4m3 path: the producer's V^T), PV (drained
  // at the warpgroup's next tile)
  auto tile = [&](int kk) {
    const int sg = kk % S, pp = (kk / S) & 1;
    const bool last = kk == ntiles - 1;
    const bool prev = kk == ntiles - 2 && mine && t0_of(kk, 1) + n_of(kk, 1) > tn0;  // new tokens end its half 1
    const bool tlw = tid == 128 + 128 * h && kk < 6;  // stamps of warpgroup h's tiles (lab timeline only)
    (void)tlw;
    FST(60);
    mbar_wait(barF + 8 * sg, pp);
    if (tlw && kk == h) CST(14 + h);
    FST(61);
    if (last) {  // warpgroup-uniform; no wgmma inside
      newk(sg, kk, 0);
      newk(sg, kk, 1);
      bias_rows(kk);
    }
    if (prev) prev_rows(sg, kk);  // warpgroup-uniform; no wgmma inside
    fence_async_smem();  // the tile's cp.async data (+ new K rows, bias rows) -> async proxy
    if (last || prev) named_bar(1 + h, 128);
    wgmma_wait0();  // this warpgroup's previous PV: the P registers (f16 path: and the V buffer) are free
    const uint32_t bc0 = last ? 0u : 4u, bc1 = last ? 2u : (prev ? 6u : 4u);  // bias columns (16 B units): masks or zeros
    wgmma_fence();
    qk_half(sl, sg, 0, bc0);
    qk_half(sh, sg, 1, bc1);
    wgmma_commit();
    FST(62);
    wgmma_wait0();  // QK done
    release(sg);    // the tile's stage: K read by the QK (f16 path: V bytes widened); e4m3 path: also tells the producer
                    // that this warpgroup's previous PV has retired (its V^T slot may be refilled)
    FST(63);
    if (tlw && kk < 2) CST(22 + kk);  // first tiles: QK done
    {
      float mx0, mx1;
      tmax_h(mx0, mx1);
      quadmax(mx0, mx1);
      // AD-114: the new running max m = 8 - b, b = the f16 bias of the exps rounded toward -inf, so m >= every scaled score
      // (m = -1e30 at the start: b = 65504; a row whose keys are all masked keeps its max)
      const float mn0 = 8.f - a114_f16rd(8.f - fmaxf(m0, mx0 * sch)), mn1 = 8.f - a114_f16rd(8.f - fmaxf(m1, mx1 * sch));
      const float a0 = ex2(m0 - mn0), a1 = ex2(m1 - mn1);
      m0 = mn0;
      m1 = mn1;
#pragma unroll
      for (int j = 0; j < 9; ++j) {  // O and its sum columns hold every earlier tile (their PV was drained)
        o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1;
      }
    }
    asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pin), "r"(__float_as_uint(m0) ^ __float_as_uint(m1)) : "memory");  // AD-003: integer dependency pin
#if B1V_TURN
    named_bar(3 + h, 256);  // this warpgroup's MUFU turn (tiles in order: the warpgroups alternate)
#endif
    FST(66);
    {
      // AD-114: the packed scale re-read after the turn barrier (no FMA / exp of the turn moves above it); the f16 biases 8 - m
      uint32_t sc2;
      asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sc2) : "r"(qks_a + 4u) : "memory");
      const uint32_t nb0 = a114_h2(8.f - m0), nb1 = a114_h2(8.f - m1);
      sexp8_half(sl, pv0, sc2, nb0, nb1);
      sexp8_half(sh, pv1, sc2, nb0, nb1);
      uint32_t px = 0u;  // AD-114 v2: the pin reads every P word (every exp and pack before the arrive)
#pragma unroll
      for (int k = 0; k < 16; ++k) px ^= pv0[k] ^ pv1[k];
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pin), "r"(px) : "memory");
    }
#if B1V_TURN
    named_arrive(4 - h, 256);  // the other warpgroup's turn
#endif
    if (tlw && kk < 2) CST(24 + kk);  // first tiles: exps done
    if (tlw && kk >= 2 && kk < 4) CST(26 + (kk - 2));  // second tiles: exps done
    FST(64);
    mbar_wait(barT + 8 * (kk & 3), (kk >> 2) & 1);  // the producer's V^T of this tile (ring slot kk & 3)
    fence_async_smem();                              // its generic stores -> async proxy (the PV wgmmas)
    wgmma_fence();
    {
      const uint32_t pbase = pt_lo + 1152u * (uint32_t)(kk & 3);
      pv8_half(pv0, pbase, 0);
      pv8_half(pv1, pbase, 1);
    }
    wgmma_commit();
    FST(65);
  };
  auto flush = [&]() {  // into shared memory (the ring, free once both warpgroups are done)
    const float lt0 = o[32], lt1 = o[34];  // AD-114 v2: the ones columns hold the whole rows' sums in every lane of the quad
    const int R0 = 16 * wq + g4, R1 = R0 + 8;  // local row = position * 8 + q head % 8 (positions 2 wq, 2 wq + 1)
    float* p0 = reinterpret_cast<float*>(sKV) + (h * 64 + R0) * PST;  // this warpgroup's state
    float* p1 = reinterpret_cast<float*>(sKV) + (h * 64 + R1) * PST;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = 8 * j + 2 * a4;
      *reinterpret_cast<float2*>(p0 + d) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(p1 + d) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    if (a4 == 0) {
      *reinterpret_cast<float2*>(p0 + 64) = make_float2(m0, lt0);
      *reinterpret_cast<float2*>(p1 + 64) = make_float2(m1, lt1);
    }
  };
  {
#if B1V_TURN
    if (h == 1) named_arrive(3, 256);  // warpgroup 0 (tile 0) takes the first turn
#endif
#pragma unroll 1
    for (int kk = h; kk < ntiles; kk += 2) tile(kk);  // whole tiles, round robin (odd count: warpgroup 0 one more)
#if B1V_TURN
    if (h == ((ntiles & 1) ? 1 : 0)) named_bar(3 + (ntiles & 1), 256);  // the last unmatched arrive of the ping-pong
#endif
    wgmma_wait0();
  }
  FST(30);
  if (tid == 128) CST(16);
  if (tid == 256) CST(28);  // warpgroup 1 loop done
  named_bar(5, 256);  // both warpgroups are done with the ring
  flush();
  named_bar(5, 256);
  {  // the two halves' states merged (fixed order) into the CTA's partial, stored coalesced
    const float* A = reinterpret_cast<const float*>(sKV);
    const float* B = A + 64 * PST;
    float4* dst = reinterpret_cast<float4*>(a.part + (long long)c * 64 * PST);  // [CTA][64 rows][PST], contiguous
#pragma unroll 5
    for (int i = ct; i < 64 * PST / 4; i += 256) {
      const int row = i / (PST / 4), q4 = i - row * (PST / 4);
      const float mA = A[row * PST + 64], mB = B[row * PST + 64];
      const float M = fmaxf(mA, mB), fa = ex2(mA - M), fb = ex2(mB - M);
      const float4 x = reinterpret_cast<const float4*>(A)[i], y = reinterpret_cast<const float4*>(B)[i];
      dst[i] = q4 < 16 ? make_float4(fmaf(x.x, fa, y.x * fb), fmaf(x.y, fa, y.y * fb), fmaf(x.z, fa, y.z * fb),
                                     fmaf(x.w, fa, y.w * fb))
                       : make_float4(M, fmaf(x.y, fa, y.y * fb), 0.f, 0.f);
    }
  }
  named_bar(5, 256);  // every row of the partial is stored
  if (tid == 128) CST(17);
  if (tid == 128) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(a.mk) : "memory");  // published
  if (tid == 128) CST(18);
  if (!owner) return;
  int old = 0;
  if (tid == 128) {
    while (ld_acquire(a.mk) < G) {
    }
    old = atomicAdd(a.mk, 1);  // this owner's ack; its value is needed only after the merge
    CST(19);
  }
  named_bar(5, 256);
  // ---- row owner: CTA c merges row c (position c / 16, q head c % 16) over every partial (the 8 consumer warps)
  {  // its kv head's Gp partials: CTAs 2 s + hr, local row (position) * 8 + (q head % 8)
    const int hr = (c >> 3) & 1, lr = (c >> 4) * 8 + (c & 7);
    owner_row<9, 8>(a, c, Gp, a.part + (long long)(hr * 64 + lr) * PST, 2LL * 64 * PST, sX, vsc, graw, warp - 4, 0,
                    lane, 5);
  }
  if (tid == 128) CST(20);
  if (tid == 128 && old == G + a.nown - 1) atomicExch(a.mk, 0);  // the last owner's ack: back to zero for the next call
}


template <int S> static size_t ver_smem() {
  return 1024 + (size_t)S * (32768 + 2 * TN * 4) + 73728 + 16 * S + 32 * B1V_P8 + 8192 + 2048 + 8 * PST * 4 + 2048 + 16384;
}
template <int S, bool P1, bool PADL = false>
static int launch_ver(const Args& a, int grid, cudaStream_t st) {
  const size_t smem = ver_smem<S>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(b1_ver<S, P1, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  b1_ver<S, P1, PADL><<<grid, 384, smem, st>>>(a);
  return (int)cudaGetLastError();
}

// ===================================================================================================================
// ATT-026: decode (q_len 1) with FP8 wgmma consumers, tokens on M: no padded query rows, no e4m3 -> f16 widening.
// Producer warpgroup (warps 4-7) and the row owners exactly as b1_dec. Consumer warpgroup (warps 0-3), per tile of 128 tokens:
//   S^T = K Q^T     wgmma m64n8k32 e4m3 (SS): A = 64 tokens x 32 dims of one kv head straight from the swizzled stage, B = that
//                   kv head's 8 q heads ([8][128 B] e4m3, swizzled: row r = q head r | q head 8 + r); 8 per tile (2 kv heads x 2
//                   token halves x 2 k-steps). Warp w holds tokens 64hf + 16w + g + 8e of half hf, q heads 2a, 2a + 1.
//   softmax         the exact max of the tile per q row (the warp's 32 tokens by shuffles, the 4 warps through one smem exchange);
//                   P = 2^(s - tile max + 8) (FP32 exps; e4m3 P keeps the full 2^8 range below EVERY tile's own max), FP32 row
//                   sums; P^T rounded to e4m3 into a [2 kv heads][8][128 B] swizzled tile, position 2g + e of each warp's
//                   16-token group = token g + 8e.
//   O_t^T = V^T P^T wgmma m64n8k32 e4m3 (RS): A = V^T, 16 dims x 32 positions per warp (ldmatrix.trans of the stage's V rows + byte
//                   permutes, the bytes stay e4m3), B = P^T; 8 per tile (2 kv heads x 4 k-steps) into the tile's own FP32
//                   accumulator, left in flight under the next tile's QK, then folded into the FP32 running O:
//                   O = O 2^(m_old - m_new) + 2^(tile max - m_new) O_t. One warpgroup accumulator: no cross-warp merge of O.
// FP32: every accumulator (wgmma f32), running max, row sum and partial; e4m3 only as MMA operands (q, K, P, V).
DEV uint64_t w26desc(uint32_t saddr) {  // K-major operand, 128B swizzle, SBO 1024 B (8 rows x 128 B), LBO unused
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
#ifndef W26_MASK
#define W26_MASK 1
#endif
DEV void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
// S^T (+)= A(desc: 64 tokens x 32 dims) B(desc: 8 q heads x 32 dims)^T
DEV void w26_qk(float (&d)[4], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(acc));
}
// O^T (+)= A(registers: 64 dims x 32 positions, e4m3) B(desc: 8 q heads x 32 positions)^T
DEV void w26_pv(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(acc));
}
DEV void sts16(uint32_t addr, uint16_t v) { asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory"); }
DEV uint16_t e4m3x2_u16(float lo, float hi) {  // lo -> byte 0, hi -> byte 1
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

template <int S, bool P1>
__global__ void __launch_bounds__(256, 1) b1w_dec(const Args a) {
  constexpr int SST = 32768, PF = S;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);  // the swizzle atoms need 1 KB alignment
  uint8_t* sKV = smem;                                            // S x [K 16 KB | V 16 KB], XOR-swizzled 128 B rows
  uint8_t* sQ = sKV + S * SST;                                    // [8][128 B] e4m3, swizzled
  uint8_t* sP = sQ + 1024;                                        // [2 kv heads][8][128 B] e4m3 P^T, swizzled
  int* sIdx = reinterpret_cast<int*>(sP + 2048);                  // PF x 128 entries, [row group][8]
  uint64_t* bars = reinterpret_cast<uint64_t*>(sIdx + PF * TN);   // full[S], empty[S]
  uint8_t* sNew = reinterpret_cast<uint8_t*>(bars + 2 * S);       // the new token: K row 128 B | V row 128 B
  float4* sRed = reinterpret_cast<float4*>(sNew + 256);           // [4 warps][4]: row max / row sum exchange
  float* sMg = reinterpret_cast<float*>(sRed + 16);               // owner: 8 warps x PST
  const uint32_t barF = su32(bars), barE = barF + 8 * S;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = blockIdx.x, G = gridDim.x;
  const bool prod = warp >= 4;
  const bool owner = c < a.nown;  // merges row (q head) c with all 8 warps once every CTA's partial has arrived

  // ---- entry (as b1_dec): this CTA's first page-table entries first, then every other independent load
  int lo = (c * a.sh + min(c, a.rm)) * TN;
  int hi = min(a.W, lo + (a.sh + (c < a.rm ? 1 : 0)) * TN);
  const int ptid = tid - 128, pch = ptid & 7, pr0 = ptid >> 3;
  auto issue_idx = [&](int g, int slot, int lo_, int hi_) {
    const int tt = lo_ + g * TN + pr0 + 16 * pch;
    if (tt < hi_) cpa4(su32(sIdx + slot * TN + pr0 * 8 + pch), a.pt + (P1 ? tt : tt / a.page));
  };
  if (prod) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      issue_idx(p, p, lo, hi);
      cpa_commit();
    }
  }
  const int T = ldg_s32(a.seq);
  uint4 qr = make_uint4(0u, 0u, 0u, 0u), nr = make_uint4(0u, 0u, 0u, 0u);
  long long loc0 = 0;
  uint32_t graw = 0u;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      mbar_init(barF + 8 * s, 128);
      mbar_init(barE + 8 * s, 4);
    }
  }
  __syncthreads();
  if (!prod) {
    qr = ldg16(a.qkv + tid * 8);  // q head tid / 8, dims 8 (tid % 8) ..
    if (warp == 0) {
      nr = ldg16(a.qkv + 1024 + lane * 8);  // lanes 0-15: new K (2 heads x 64), 16-31: new V
      loc0 = ldg_s64(a.loc);
    }
  } else if (owner && warp == 4) {
    graw = ldg_u32(a.qkv + 1280 + c * 64 + 2 * lane);
  }
  const float ksc = ldg_f32(a.ks), vsc = ldg_f32(a.vs);

  if (2 * T < a.W) {
    const int nt = (T + TN - 1) / TN;
    const int sh = nt / G, rm = nt % G;
    lo = (c * sh + min(c, rm)) * TN;
    hi = min(T, lo + (sh + (c < rm ? 1 : 0)) * TN);
    if (prod) {
      cpa_wait<0>();
#pragma unroll
      for (int p = 0; p < PF; ++p) {
        issue_idx(p, p, lo, hi);
        cpa_commit();
      }
    }
  }
  const int hiE = min(hi, T);
  const int span = max(hiE - lo, 0);
  const int ntiles = (span + TN - 1) / TN;
  const int tnew = T - 1;
  const bool mine = lo <= tnew && tnew < hiE;

  if (prod) {
    // -------------------------------------------------------------------------------------------- producer (as b1_dec)
    {
      const uint32_t dst0 = su32(sKV) + pr0 * 128 + ((pch ^ (pr0 & 7)) << 4);
      const uint8_t* kb = a.kc + pch * 16;
      const uint8_t* vb = a.vc + pch * 16;
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; g < ntiles; ++g) {
        cpa_wait<PF - 1>();
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        if (a.depth && g >= a.depth) {
          const int gd = g - a.depth;
          mbar_wait(barF + 8 * (gd % S), (gd / S) & 1);
        }
        const int t0 = lo + g * TN, n = min(TN, hiE - t0);
        const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * TN + pr0 * 8);
        const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * TN + pr0 * 8 + 4);
        const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
        const uint32_t d0 = dst0 + stg * SST;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int i = pr0 + 16 * j, tok = t0 + i;
          const bool ok = i < n && tok != tnew;  // the new token's row: zero-filled here, written from sNew by the consumers
          const int e = ok ? ea[j] : 0;
          const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)(tok & (a.page - 1))) * 128u;
          cpa16s(d0 + j * 2048, kb + off, ok ? 16 : 0);
          cpa16s(d0 + j * 2048 + 16384, vb + off, ok ? 16 : 0);
        }
        cpa_arrive(barF + 8 * stg);
        __syncwarp();
        issue_idx(g + PF, slot, lo, hiE);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
      cpa_wait<0>();
      if (a.warm) {
        if (ptid < 48) prefetch_l2(a.part + ((long long)(ptid / 3) * G + c) * PST + (ptid % 3) * 32);
        if (ptid == 48) prefetch_l2(a.mk);
        if (ptid == 49 && owner) prefetch_l2(a.out + c * 64);
      }
    }
    if (!owner) return;
    named_bar(3, 256);
    owner_row<17, 8>(a, c, G, a.part + (long long)c * G * PST, PST, sMg, vsc, graw, warp, 4, lane, 3);
    return;
  }

  // ---------------------------------------------------------------------------------------------------- consumers
  {
    // q: RMSNorm over each head's 64 dims, rounded to e4m3 into the swizzled [8][128] B operand (the 5.473 factor is folded
    // into the softmax scale)
    float x[8];
    bf16x8(qr, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FM, ss, 1);
    ss += __shfl_xor_sync(FM, ss, 2);
    ss += __shfl_xor_sync(FM, ss, 4);
    const float r = rsqrtf(ss * (1.f / 64.f) + EPS);
    const int hq = tid >> 3, c8 = tid & 7, qrow = hq & 7, qch = (hq >> 3) * 4 + (c8 >> 1);
    sts64(su32(sQ + qrow * 128 + ((qch ^ qrow) << 4) + (c8 & 1) * 8), pk4(x[0] * r, x[1] * r, x[2] * r, x[3] * r),
          pk4(x[4] * r, x[5] * r, x[6] * r, x[7] * r));
    // the new token's K/V rows: built here, stored to the cache and to sNew (copied into its stage row before its tile)
    if (mine && warp == 0) {
      bf16x8(nr, x);
      ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(FM, ss, 1);
      ss += __shfl_xor_sync(FM, ss, 2);
      ss += __shfl_xor_sync(FM, ss, 4);
      const float rk = (lane < 16) ? rsqrtf(ss * (1.f / 64.f) + EPS) / ksc : 1.f / vsc;
      const uint32_t w0 = pk4(x[0] * rk, x[1] * rk, x[2] * rk, x[3] * rk);
      const uint32_t w1 = pk4(x[4] * rk, x[5] * rk, x[6] * rk, x[7] * rk);
      sts64(su32(sNew + lane * 8), w0, w1);
      *reinterpret_cast<uint2*>((lane < 16 ? a.kc : a.vc) + loc0 * 128 + (lane & 15) * 8) = make_uint2(w0, w1);
    }
  }
  fence_async_smem();  // sQ is read by wgmma
  named_bar(1, 128);   // sQ and sNew written
  const int sw = lane & 7, a4 = lane & 3, g4 = lane >> 2;
  const float qks = a.qk_scale * ksc;
  const uint32_t sQa = su32(sQ), sPa = su32(sP);
  const uint64_t dq00 = w26desc(sQa), dq01 = w26desc(sQa + 32), dq10 = w26desc(sQa + 64), dq11 = w26desc(sQa + 96);
  const uint64_t dP = w26desc(sPa);  // P^T of kv head h, k-step ks: + (1024 h + 32 ks) / 16
  float mrow[2][2], lrow[2][2];  // [kv head][q head 2 a4 + j]: running max (log2 units, uniform over the warpgroup), row sum
  float o[2][4];                 // running O^T of kv head h (FP32): [0] (dim 16w+2g, q 2a), [1] (16w+2g, 2a+1), [2] (16w+2g+1, 2a),
                                 // [3] (16w+2g+1, 2a+1)
  float ot[2][4];                // the last tile's P V (wgmma accumulator, same layout), folded in once complete
  float pa[2][2], pf[2][2];      // its fold factors: O = O pa + pf O_t
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    mrow[h][0] = mrow[h][1] = -1e30f;
    lrow[h][0] = lrow[h][1] = 0.f;
    pa[h][0] = pa[h][1] = 1.f;
    pf[h][0] = pf[h][1] = 0.f;
    o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
    ot[h][0] = ot[h][1] = ot[h][2] = ot[h][3] = 0.f;
  }
  auto fold = [&]() {  // O = O pa + pf O_t (FP32)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[h][e] = fmaf(pf[h][e & 1], ot[h][e], o[h][e] * pa[h][e & 1]);
  };
  int stg = 0, ph = 0;
#pragma unroll 1
  for (int k = 0; k < ntiles; ++k) {
    mbar_wait(barF + 8 * stg, ph);
    // the previous tile's PV (issued before this tile's data landed: normally complete): O final for the tiles before, its
    // A registers and sP free. (A wait_group 1 that leaves a group in flight across the loop's back edge makes ptxas
    // serialize every wgmma: C7514.)
    wgmma_wait0();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
    fold();
    const int t0 = lo + k * TN;
    const int n = min(TN, hiE - t0);
    const uint32_t sK = su32(sKV + stg * SST);
    const uint32_t sV = sK + 16384;
    if (mine && tnew >= t0 && tnew < t0 + TN) {  // the new token's rows (zero-filled by the producer) from sNew
      if (tid < 16) {
        const int i = tnew - t0, ch = tid & 7;
        sts128(sK + (tid >> 3) * 16384 + i * 128 + ((ch ^ (i & 7)) << 4), lds128(su32(sNew) + (tid >> 3) * 128 + ch * 16));
        fence_async_smem();  // the K row is read by wgmma
      }
      named_bar(1, 128);
    }
    fence_async_smem();  // the stage's data -> the async proxy (wgmma)
    float s[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) s[h][hf][0] = s[h][hf][1] = s[h][hf][2] = s[h][hf][3] = 0.f;
    const uint64_t dK = w26desc(sK);
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint64_t kd = dK + (uint64_t)((hf * 8192 + 64 * h) >> 4);  // + bytes / 16 in the start-address field
        w26_qk(s[h][hf], kd, h ? dq10 : dq00, 0);
        w26_qk(s[h][hf], kd + 2, h ? dq11 : dq01, 1);
      }
    wgmma_commit();
    // V^T A fragments (built under the QK's latency) of this tile: warp w takes dims 16w.. of each kv head; k-step ks = positions 32 ks .. 32 ks + 31 = the
    // 16-token groups of warps 2 (ks & 1), 2 (ks & 1) + 1 of half ks >> 1 (lane l reads token row 64 (ks >> 1) + 32 (ks & 1) + l)
    uint32_t va[2][4][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(sV + (64 * (ks >> 1) + 32 * (ks & 1) + lane) * 128 + (((4 * h + warp) ^ sw) << 4), r0, r1, r2, r3);
        // bytes of r_m: (token 2a, dim 2g), (2a, 2g+1), (2a+1, 2g), (2a+1, 2g+1) of matrix m (tokens 8m.. of the 32)
        va[h][ks][0] = prmt(r0, r1, 0x6240u);  // dim 2g, positions 4a..4a+3 = tokens 2a, 2a+8, 2a+1, 2a+9
        va[h][ks][1] = prmt(r0, r1, 0x7351u);  // dim 2g+1
        va[h][ks][2] = prmt(r2, r3, 0x6240u);  // the second 16-token group
        va[h][ks][3] = prmt(r2, r3, 0x7351u);
      }
    wgmma_wait0();  // this tile's QK
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(s[h][hf][e])::"memory");
    // scores of the tile's empty positions (a partial last tile): -inf
    float x[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) x[h][hf][e] = s[h][hf][e];
    if (W26_MASK && n < TN) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (64 * hf + 16 * warp + g4 + 8 * (e >> 1) >= n) x[h][hf][e] = -INFINITY;
    }
    // exact running max: the warp's tokens (shuffles over the 8 lane groups), then the 4 warps (smem)
    float mx[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(fmaxf(x[h][0][j], x[h][0][2 + j]), fmaxf(x[h][1][j], x[h][1][2 + j]));
#pragma unroll
    for (int off = 4; off < 32; off <<= 1)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(mx[h][j], __shfl_xor_sync(FM, mx[h][j], off));
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
    named_bar(1, 128);
    {
      const float4 r0 = sRed[a4], r1 = sRed[4 + a4], r2 = sRed[8 + a4], r3 = sRed[12 + a4];
      mx[0][0] = fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x));
      mx[0][1] = fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y));
      mx[1][0] = fmaxf(fmaxf(r0.z, r1.z), fmaxf(r2.z, r3.z));
      mx[1][1] = fmaxf(fmaxf(r0.w, r1.w), fmaxf(r2.w, r3.w));
    }
    float nb[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float tm = mx[h][j] * qks;  // the tile's max (log2 units)
        const float dm = tm - mrow[h][j];  // > 0: the tile raises the running max
        const float e = ex2(-fabsf(dm));   // the fold factor that is not 1 (bitwise 2^(m_old - m_new) / 2^(tm - m_new))
        pa[h][j] = dm > 0.f ? e : 1.f;
        pf[h][j] = dm > 0.f ? 1.f : e;
        mrow[h][j] = fmaxf(mrow[h][j], tm);
        nb[h][j] = 8.f - tm;  // P scaled by 2^8 below the tile's max: e4m3 keeps 8 more binades of small weights
      }
    // P (FP32 exps, FP32 row sums), O rescaled, P^T as e4m3 into sP
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float p0 = ex2(fmaf(x[h][hf][0], qks, nb[h][0]));  // token g, q 2a
        const float p1 = ex2(fmaf(x[h][hf][1], qks, nb[h][1]));  // token g, q 2a+1
        const float p2 = ex2(fmaf(x[h][hf][2], qks, nb[h][0]));  // token g+8, q 2a
        const float p3 = ex2(fmaf(x[h][hf][3], qks, nb[h][1]));  // token g+8, q 2a+1
        ps0 += p0 + p2;
        ps1 += p1 + p3;
        const int r0 = 2 * a4, r1 = r0 + 1, cb = 4 * hf + warp;
        sts16(sPa + h * 1024 + r0 * 128 + ((cb ^ r0) << 4) + 2 * g4, e4m3x2_u16(p0, p2));
        sts16(sPa + h * 1024 + r1 * 128 + ((cb ^ r1) << 4) + 2 * g4, e4m3x2_u16(p1, p3));
      }
      lrow[h][0] = fmaf(pf[h][0], ps0, lrow[h][0] * pa[h][0]);
      lrow[h][1] = fmaf(pf[h][1], ps1, lrow[h][1] * pa[h][1]);
    }
    fence_async_smem();  // P^T -> the async proxy
    named_bar(1, 128);   // every warp's P^T is in sP (and every warp's previous PV has completed: sP was free)
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        w26_pv(ot[h], va[h][ks][0], va[h][ks][1], va[h][ks][2], va[h][ks][3], dP + (uint64_t)(64 * h + 2 * ks), ks);
    wgmma_commit();
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * stg);  // K read by the waited QK, V by ldmatrix (consumed by the issued PV)
    if (++stg == S) { stg = 0; ph ^= 1; }
  }
  wgmma_wait0();
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
  fold();

  // ---- the CTA's partial: O straight from the warpgroup accumulator (one thread per (row, 2 dims)), the row sums summed over
  // the 8 lane groups and the 4 warps in a fixed order, the running max uniform; consumers only (named barrier 1)
  {
    float lt[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float l = lrow[h][j];
        l += __shfl_xor_sync(FM, l, 4);
        l += __shfl_xor_sync(FM, l, 8);
        l += __shfl_xor_sync(FM, l, 16);
        lt[h][j] = l;
      }
    // sRed's last readers (the last tile's max exchange) passed that tile's P barrier: free
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(lt[0][0], lt[0][1], lt[1][0], lt[1][1]);
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row = 8 * h + 2 * a4 + j;
        *reinterpret_cast<float2*>(a.part + ((long long)row * G + c) * PST + 16 * warp + 2 * g4) = make_float2(o[h][j], o[h][2 + j]);
      }
    named_bar(1, 128);
    if (warp == 0 && g4 == 0) {
      const float4 u0 = sRed[a4], u1 = sRed[4 + a4], u2 = sRed[8 + a4], u3 = sRed[12 + a4];
      const float L[4] = {((u0.x + u1.x) + u2.x) + u3.x, ((u0.y + u1.y) + u2.y) + u3.y, ((u0.z + u1.z) + u2.z) + u3.z,
                          ((u0.w + u1.w) + u2.w) + u3.w};
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int row = 8 * h + 2 * a4 + j;
          *reinterpret_cast<float2*>(a.part + ((long long)row * G + c) * PST + 64) = make_float2(mrow[h][j], L[2 * h + j]);
        }
    }
  }
  named_bar(1, 128);  // every row of the partial is stored
  if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(a.mk) : "memory");  // published
  if (!owner) return;
  int old = 0;
  if (tid == 0) {
    while (ld_acquire(a.mk) < G) {
    }
    old = atomicAdd(a.mk, 1);
  }
  named_bar(3, 256);  // with the producer warps
  owner_row<17, 8>(a, c, G, a.part + (long long)c * G * PST, PST, sMg, vsc, graw, warp, 4, lane, 3);
  if (tid == 0 && old == G + a.nown - 1) atomicExch(a.mk, 0);
}

template <int S> static size_t wdec_smem() {
  return 1024 + (size_t)S * 32768 + 1024 + 2048 + (size_t)S * TN * 4 + 16 * S + 256 + 256 + (size_t)8 * PST * 4;
}
template <int S, bool P1>
static int launch_wdec(const Args& a, int grid, cudaStream_t st) {
  const size_t smem = wdec_smem<S>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(b1w_dec<S, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  b1w_dec<S, P1><<<grid, 256, smem, st>>>(a);
  return (int)cudaGetLastError();
}

}  // namespace b1p8

void b1_run(torch::Tensor qkv, int64_t qkv_stride, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc,
            torch::Tensor pt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor part,
            torch::Tensor cnt, torch::Tensor out, int64_t L, int64_t W, int64_t page, double qk_scale, int64_t grid,
            int64_t stages, int64_t Lr) {
  b1p8::Args a;
  a.Lr = (int)Lr;
  a.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  a.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  a.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  a.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  a.pt = reinterpret_cast<const int*>(pt.data_ptr());
  a.seq = reinterpret_cast<const int*>(seq.data_ptr());
  a.ks = reinterpret_cast<const float*>(ks.data_ptr());
  a.vs = reinterpret_cast<const float*>(vs.data_ptr());
  a.part = reinterpret_cast<float*>(part.data_ptr());
  a.mk = reinterpret_cast<int*>(cnt.data_ptr());
  a.flags = reinterpret_cast<int*>(cnt.data_ptr()) + 256;
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.W = (int)W;
  const int64_t nsh = L == 8 ? grid / 2 : grid;  // verify: CTA pairs share a key range (head split)
  const int64_t tile = L == 8 ? 256 : 128;
  const int64_t nt = (W + tile - 1) / tile;
  a.sh = (int)(nt / nsh);
  a.rm = (int)(nt % nsh);
  a.page = (int)page;
  a.qkv_stride = (int)qkv_stride;
  a.nown = (int)(16 * Lr < grid ? 16 * Lr : grid);
  a.qk_scale = (float)qk_scale;
  a.depth = (int)((stages >> 16) & 255);
  a.warm = (int)((stages >> 29) & 1);
  const int ns = (int)(stages & 255);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int rc = -1;
  const bool p1 = page == 1;
  const bool wgd = (stages >> 30) & 1;  // ATT-026: decode on the wgmma consumer
  if (L == 1 && ns == 4 && wgd) rc = p1 ? b1p8::launch_wdec<4, true>(a, (int)grid, st) : b1p8::launch_wdec<4, false>(a, (int)grid, st);
  if (L == 8 && Lr != 8 && ns == 3) rc = p1 ? b1p8::launch_ver<3, true, true>(a, (int)grid, st) : b1p8::launch_ver<3, false, true>(a, (int)grid, st);
  else if (L == 8 && ns == 3) rc = p1 ? b1p8::launch_ver<3, true>(a, (int)grid, st) : b1p8::launch_ver<3, false>(a, (int)grid, st);
  if (L == 8 && Lr == 8 && ns == 4) rc = p1 ? b1p8::launch_ver<4, true>(a, (int)grid, st) : b1p8::launch_ver<4, false>(a, (int)grid, st);
  TORCH_CHECK(rc == 0, "b1_run: launch failed (", rc, ")");
}
'''


B1_TL = 0       # lab only: 1 = the timeline build (-DB1_TL)
B1V_FLAGS = ""  # lab only: extra -D switches of the verify kernel ("A=1 B=2")


def _b1_ext(verify=False):
    src = _B1_VER_SRC if verify else _B1_SRC
    flags = (["-DB1_TL"] if B1_TL else []) + ["-D" + f for f in B1V_FLAGS.split()]
    key = "ext" + "|".join(flags) + ("|verify" if verify else "")
    if key not in _B1:
        _B1[key] = load_inline(
            name="att047_b1_" + hashlib.sha1((src + _B1_CPP + " ".join(flags)).encode()).hexdigest()[:12],
            cpp_sources=_B1_CPP, cuda_sources=src, functions=["b1_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags, verbose=False)
    return _B1[key]


B1_WS_ML = 256  # 32-bit words of per-CTA publish markers in the workspace


def _b1_counter(device):
    """The B = 1 kernels' arrival counter (and spare room): zero when allocated, and every call returns it to zero (the
    last row owner's acknowledgement resets it)."""
    key = ("cnt", str(device), B1_TL)
    if key not in _B1:
        n = B1_WS_ML + (64 + 2 * (132 * 32 + 132 * 8 * 128) + 64 if B1_TL else 0)
        _B1[key] = torch.zeros(n, dtype=torch.int32, device=device)
    return _B1[key]


def _b1_ok(cfg, data):
    page = cfg["page_size"]
    return (B1_ENABLE and cfg["batch"] == 1 and not cfg["window"] and not cfg["rope_theta"]
            and (cfg["q_len"] in B1_QLENS or (ATT_PAD and 1 < cfg["q_len"] < 8))  # ATT-034: 2..7 on the 8-token kernel, padded
            and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and page > 0 and (page & (page - 1)) == 0 and data["k_cache"].numel() < (1 << 32)
            and 16 * cfg["q_len"] <= _num_sms(data["qkv"].device) <= 136)


def _b1_full(data, cfg):
    """B = 1 full-attention layer in one kernel: returns bf16 [1, L, 1024]."""
    length = cfg["q_len"]
    lk = 8 if 1 < length < 8 else length  # ATT-034: token slots of the kernel (a block of 2..7 tokens is padded to 8)
    qkv = data["qkv"].view(length, -1)
    device = qkv.device
    grid = _num_sms(device) & ~1 if lk == 8 else _num_sms(device)  # verify: CTA pairs (head split)
    part = torch.empty((grid, 16 * lk, 68 if lk == 1 else 68), dtype=torch.float32, device=device)
    out = torch.empty((1, length, 16 * 64), dtype=torch.bfloat16, device=device)
    stages = B1_STAGES[lk] | (B1_DEPTH[lk] << 16) | (B1_WARM << 29) | ((B1_WGD if lk == 1 else 0) << 30)
    _b1_ext(lk == 8).b1_run(qkv, qkv.stride(0), data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                     data["cache_seqlens"], data["k_scale"], data["v_scale"], part, _b1_counter(device), out, lk,
                     data["page_table"].shape[1] * cfg["page_size"], cfg["page_size"],
                     cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, grid, stages, length)
    return out



# ---------------------------------------------------------------------------------------------------------------------
# ATT-006: sliding-window decode (q_len 1) for batch x KV-head pairs >= 3 (CUDA)

_D6_SRC = r"""// ATT-006: sliding-window DECODE (q_len 1, page size 1) for batch x KV-head pairs >= 2, one fused kernel per call.
// NS = 2 (40-66 pairs: a cluster of 3 only fits 39 times) and NS = 1 (67-132: one CTA per request and pair, no
// exchange) run the same kernel with their 8 / 16 tiles in a ring of the 6 tile slots (slot reuse gated by per-slot
// "empty" barriers the consumer warps arrive on); NS >= 3 never reuses a slot.
// One thread-block cluster of NS CTAs per (request, KV-head pair); CTA s takes the s-th share of the window's cached keys.
// Warpgroup 0 gathers whole 128 B K and V cache rows (both KV heads of the pair) with cp.async into dedicated shared-memory
// tiles (one slot per 128-key tile, no reuse), each tile's arrival on its own mbarrier, at most `depth` tiles in flight
// (tile t is issued once tile t - depth has landed). Warpgroups 1 and 2 (KV heads 0 and 1): QK^T on FP8 wgmma
// (S^T = K Q^T, m64n8k32, q rounded to e4m3 before the 5.473 factor as FA3 does) straight from the tile, online softmax
// per warp in FP32 (past a warp's first tile the exps run against its running max under an FP32 row-sum guard: a sum
// above 60000 redoes the tile with the exact max + 6), PV on f16 mma.sync (V widened exactly from e4m3 in registers, P f16,
// FP32 accumulators). The last split builds the new token's K (RMSNorm, RoPE) and V, stores them at cache_loc and starts
// the softmax state of its first warp per head from them (never re-read from the cache). Each CTA merges its 4 warps per
// KV head in shared memory, then sends each q-head row's FP32 partial (O / l, m, l) to the row's owner CTA (st.async into
// the owner's shared memory, complete_tx on its mbarrier); owners merge the NS partials, apply v_scale and
// RMSNorm x sigmoid(gate), and store bf16. No global workspace, no counters.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

#define DEV __device__ __forceinline__

// ATT-013: RoPE angles above 1e5 are reduced by 2*pi before sincosf, whose slow path starts at |x| > 105615
DEV void rope_sincos(float ang, float* sn, float* cs) {
  if (ang > 100000.f) {
    const float k = rintf(ang * 0.15915493667125702f);
    ang = fmaf(-k, 6.2831854820251465f, ang);
    ang = fmaf(-k, -1.7484555314695172e-07f, ang);
    ang = fmaf(-k, -6.8604980400235275e-15f, ang);
  }
  sincosf(ang, sn, cs);
}
#ifndef D6_NAMESPACE
#define D6_NAMESPACE ad098_scope_d6
#endif
#ifndef D6_ENTRY
#define D6_ENTRY sliding_dec
#define D6_OCC sliding_dec_clusters
#endif

namespace D6_NAMESPACE {

constexpr int NTH = 384;               // producer warpgroup + one consumer warpgroup per KV head of the pair
constexpr int TK = 128;                // keys per tile
constexpr int ROWB = 128;              // bytes per cache row: 2 KV heads x 64 e4m3
constexpr int MAXT = 6;                // tile slots: at most 768 keys per CTA (NS >= 3 for a 2048-key window)
constexpr int MAXK = MAXT * TK;
constexpr int TILEB = 2 * TK * ROWB;   // 32 KB per tile: K rows | V rows
constexpr int INROWS = 32;             // inbox rows (NS x rows per CTA <= 32)
#ifndef D6_NINIT
#define D6_NINIT 1
#endif
constexpr int NINIT = D6_NINIT;  // half tiles of the first burst issued by all 384 threads: 0, 1 (K0) or 3 (K0 K1 V0)

#define STAMP(k) do { } while (0)
#define GSTAMP(k) do { } while (0)

DEV uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
// the barrier's phase step happens once all of this thread's earlier cp.async copies have landed
DEV void cpa_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory"); }
DEV void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// D = A(16x16 f16, row) * B(16x8 f16, col) + D, fp32 accumulate
DEV void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// bytes 0,1 (lo) or 2,3 (hi) of r: two e4m3 -> f16x2 (low byte -> low half); exact
DEV uint32_t cvt_lo(uint32_t r) {
  uint32_t d;
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(d) : "r"(r));
  return d;
}
DEV uint32_t cvt_hi(uint32_t r) {
  uint32_t d;
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(r));
  return d;
}
// volatile variants: kept in program order (issued before the wgmma wait, under its latency)
DEV uint32_t cvt_lo_v(uint32_t r) {
  uint32_t d;
  asm volatile("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(d) : "r"(r));
  return d;
}
DEV uint32_t cvt_hi_v(uint32_t r) {
  uint32_t d;
  asm volatile("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(r));
  return d;
}
DEV uint32_t prmt_v(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// two floats -> two e4m3 (RN, satfinite): lo -> byte 0, hi -> byte 1
DEV uint32_t e4m3x2(float lo, float hi) {
  return static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}
DEV void bf16x8(const uint4& r, float (&x)[8]) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
DEV float sumx8(float v) {  // sum over the 8 lanes of an aligned 8-lane group
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}
// swizzled offset of 16-byte chunk c of key row `slot` in a [slots][128 B] tile (the wgmma 128 B swizzle)
DEV uint32_t swz(int slot, int c) { return slot * ROWB + ((c ^ (slot & 7)) << 4); }
DEV uint32_t h2u(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEV float2 u2f(uint32_t u) { return __half22float2(*reinterpret_cast<__half2*>(&u)); }
DEV void movtrans(uint32_t& d, uint32_t a) {  // 8x8 b16 matrix fragment -> its transpose
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) {  // this CTA's smem address -> the same offset in CTA `rank` of the cluster
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void mbar_init_n(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_arrive_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
DEV void mbar_arrive_local(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_wait_cta(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n LAB_WAITC:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra LAB_WAITC;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
DEV void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n LAB_WAITX:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra LAB_WAITX;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
DEV void st_async_v4f(uint32_t a, float4 v, uint32_t mbar) {  // 16 B into a peer CTA's smem, complete_tx on its barrier
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar) : "memory");
}
DEV void st_async_v2f(uint32_t a, float x, float y, uint32_t mbar) {  // 8 B
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
DEV void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// wgmma: K-major operands with the 128-byte swizzle (16-B chunk c of row r at c ^ (r & 7)); SBO = 1024 B (8 rows)
DEV uint64_t wdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// S^T (+)= A(desc: 64 keys x 32 dims e4m3) * B(desc: 8 q heads x 32 dims e4m3)^T, fp32
DEV void wg_qk8(float (&d)[4], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(acc));
}
DEV float dot8(uint2 a, uint2 b) {  // 8 e4m3 x 8 e4m3 in fp32
  const uint32_t aw[2] = {a.x, a.y}, bw[2] = {b.x, b.y};
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float2 a0 = u2f(cvt_lo(aw[i])), a1 = u2f(cvt_hi(aw[i]));
    const float2 b0 = u2f(cvt_lo(bw[i])), b1 = u2f(cvt_hi(bw[i]));
    s = fmaf(a0.x, b0.x, s);
    s = fmaf(a0.y, b0.y, s);
    s = fmaf(a1.x, b1.x, s);
    s = fmaf(a1.y, b1.y, s);
  }
  return s;
}

// one thread's share of a half tile (the K or V rows of tile t): 16-B chunks tidx, tidx + 384, tidx + 768 of 1024
DEV void issue_share(int tidx, int t, int isv, const int* sPT, uint8_t* sKV, const uint8_t* kc, const uint8_t* vc,
                     int nt, uint32_t kvrb, uint32_t pairo) {
  const uint8_t* src = isv ? vc : kc;
  const uint32_t dst = s2u(sKV + t * TILEB + isv * (TK * ROWB));
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int c = tidx + NTH * k;
    if (c < 1024) {
      const int row = c >> 3, ch = c & 7;
      const bool ok = row < nt;
      const uint32_t off = (ok ? static_cast<uint32_t>(sPT[t * TK + row]) * kvrb : 0u) + pairo + ch * 16;
      cp16(dst + swz(row, ch), src + off, ok ? 16 : 0);
    }
  }
}

// PG (ATT-034): page sizes above 1. The page_log2 argument (trailing: the scored page-1 instances do not read it) is the log2 of the
// page size and the producer's page-table block maps each key position p to the cache row page_table[p >> lg] << lg | p & (2^lg - 1).
template <int NS, bool PG = false>
__global__ void __launch_bounds__(NTH, 1)
d6_kernel(const __nv_bfloat16* __restrict__ qkv, int row_stride, const int* __restrict__ seq_lens,
          const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
          uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k_scale_p,
          const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out,
          int HQ, int HKV, int pair_log2, int W, int depth, float qk_log2, int page_log2) {
  constexpr int RB = (16 + NS - 1) / NS;  // q-head rows of the pair merged by each split CTA
  constexpr bool RING = NS <= 2;           // 2 splits: up to 1024 keys = 8 tiles, 1 split: 16 tiles, in the 6 slots
  constexpr int MAXK_T = NS == 1 ? 16 * TK : (RING ? 8 * TK : MAXK);  // page-table entries per split
  constexpr int NPTL = MAXK_T / 128;             // page-table loads per producer thread
  constexpr int NFULL = 2 * (MAXK_T / TK > MAXT ? MAXK_T / TK : MAXT);  // single-use K / V landing barriers, by tile
  constexpr int INROWS_T = NS == 1 ? 16 : INROWS;  // inbox rows (1 split: only this CTA's 16 rows)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  uint8_t* sKV = smem;                                          // [MAXT][K TK x 128 | V TK x 128] e4m3, swizzled
  uint8_t* sQ8 = sKV + MAXT * TILEB;                            // [8][128]: q head r of KV head h at bytes 64h.. (swz)
  int* sPT = reinterpret_cast<int*>(sQ8 + 8 * 128);             // [MAXK_T] cache row of each of this split's keys
  float2* sRope = reinterpret_cast<float2*>(sPT + MAXK_T);      // [32] (cos, sin)
  uint8_t* sNew = reinterpret_cast<uint8_t*>(sRope + 32);       // [K 128 | V 128] e4m3: the new token's rows
  float* sInO = reinterpret_cast<float*>(sNew + 256);           // [NS][RB][64] fp32 partial O of the owned rows (swz)
  float2* sInML = reinterpret_cast<float2*>(sInO + INROWS_T * 64);  // [NS][RB] (m, l)
  float4* sScr = reinterpret_cast<float4*>(sInML + INROWS_T);       // [2 heads][16][32 lanes]: warp states (merge)
  uint64_t* sBar = reinterpret_cast<uint64_t*>(sScr + 2 * 16 * 32);  // [0] exchange, [1 + 2t] K / [2 + 2t] V of tile t,
                                                                      // then (ring) [1 + NFULL + slot] slot released

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int split = blockIdx.x % NS;  // = the CTA's rank in its cluster
  const int unit = blockIdx.x / NS;   // b * npair + pair (npair = HKV / 2, a power of two)
  const int pair = unit & ((1 << pair_log2) - 1), b = unit >> pair_log2;
  const int kvrb = HKV * 64;
  const bool lastsp = split == NS - 1;
  const uint32_t barX = s2u(sBar), barF = barX + 8, barE = barF + 8 * NFULL;
  const int myr0 = split * RB;
  const int nrow = max(0, min(RB, 16 - myr0));  // rows this CTA merges
  if (tid == 0) {
    STAMP(0);
    GSTAMP(20);
  }

  // ---- 1. loads that do not depend on seq_lens (everything is cold in DRAM: issue it all up front)
  const int seq = __ldg(seq_lens + b);
  const int ct = tid - 128;   // consumer thread (>= 0 in warpgroups 1, 2)
  const int ct2 = ct - 128;   // warpgroup 2 thread (>= 0)
  const size_t tok = static_cast<size_t>(b);  // q_len 1: token b
  float kscale = 1.f, vscale = 1.f;
  if (ct >= 0) {
    kscale = __ldg(k_scale_p);
    vscale = __ldg(v_scale_p);
  }
  uint4 qraw = make_uint4(0, 0, 0, 0);
  if (ct >= 0 && ct < 128)
    qraw = __ldg(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (pair * 16 + (ct >> 3)) * 64 + (ct & 7) * 8));
  float ifq = 0.f;
  if (ct2 >= 0 && ct2 < 32) ifq = __ldg(inv_freq + ct2);
  const bool kvtask = lastsp && ct2 >= 0 && ct2 < 32;
  const bool isv = ct2 >= 16;
  const int kh = (ct2 >> 3) & 1, kc8 = ct2 & 7;
  uint4 kvraw = make_uint4(0, 0, 0, 0);
  int64_t newloc = 0;
  if (kvtask) {
    kvraw = __ldg(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));
    newloc = __ldg(cache_loc + b);
  }
  // final-merge threads: warps 1-3 of warpgroup 1 (consumer threads 32..127), row mt >> 4 of the owned block,
  // dims (mt & 15) * 4
  const int mt = NS == 1 ? ct : ct - 32, mrow = mt >> 4;
  const bool merger = mt >= 0 && mt < 32 * ((nrow + 1) >> 1);
  uint2 graw = make_uint2(0, 0);
  if (merger && mrow < nrow)
    graw = __ldg(reinterpret_cast<const uint2*>(qkv + tok * row_stride + (HQ + 2 * HKV) * 64 + (pair * 16 + myr0 + mrow) * 64 +
                                                (mt & 15) * 4));
  if (tid == 0) {
    mbar_init_n(barX, 1);
    mbar_arrive_tx(barX, (uint32_t)(NS * nrow * (64 * 4 + 8)));  // every split's rows, this CTA's own included
#pragma unroll
    for (int t = 0; t < NFULL; ++t)  // barrier 2t + isv; the first NINIT half tiles (K0, K1, V0 = 0, 2, 1) by all
      mbar_init_n(barF + 8 * t, (t == 0 && NINIT >= 1) || (t == 2 && NINIT >= 2) || (t == 1 && NINIT >= 3) ? NTH : 128);
    if constexpr (RING) {
#pragma unroll
      for (int sl = 0; sl < MAXT; ++sl) mbar_init_n(barE + 8 * sl, 8);  // one arrival per consumer warp
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  cluster_arrive_relaxed();  // the barrier inits are released by the fence above; waited for before the exchange

  // ---- 2. this split's keys: positions [lo + kbeg, lo + kbeg + nkeys) of the cached window [seq - C, seq)
  const int C = min(seq, W - 1), lo = seq - C;
  const int chunk = (C + NS - 1) / NS, kbeg = split * chunk;
  const int nkeys = max(0, min(chunk, C - kbeg));
  const int ntiles = (nkeys + TK - 1) / TK;
  const int base = lo + kbeg;
  // half tiles in the order K0 K1 V0 K2 V1 .. K(n-1) V(n-2) V(n-1): the K rows of tile t + 1 go out before the V
  // rows of tile t, so a tile's QK and softmax run while its V rows are still landing (the last tile included)
  const int nh = 2 * ntiles;
  auto half = [&](int i, int& t, int& isv) {
    if (i == 0) { t = 0; isv = 0; }
    else if (i == nh - 1) { t = ntiles - 1; isv = 1; }
    else if (i & 1) { t = (i + 1) >> 1; isv = 0; }
    else { t = (i >> 1) - 1; isv = 1; }
  };
  // the first NINIT half tiles go out from all 384 threads (the consumers are idle until K0 lands); NINIT is 0, 1 or 3,
  // so their barriers (K0 | K0, K1, V0: the 1-tile order K0 V0 included) are the ones initialized for 384 arrivals
  auto init_issue = [&](int tidx) {
#pragma unroll
    for (int i = 0; i < NINIT; ++i)
      if (i < nh) {
        int t, isv;
        half(i, t, isv);
        issue_share(tidx, t, isv, sPT, sKV, kc, vc, min(TK, nkeys - t * TK), kvrb, pair * 128);
        cpa_arrive(barF + 16 * t + 8 * isv);
      }
  };

  if (warp < 4) {
    // ------------------------------------------------------------------------------------------------- producer
    if constexpr (PG) {  // ATT-034: page size 2^page_log2: key position p is row page_table[p >> lg] << lg | p & (2^lg - 1)
      const int* ptb = page_table + static_cast<size_t>(b) * pt_stride;
      const int pmask = (1 << page_log2) - 1;
      int v[NPTL];
#pragma unroll
      for (int k = 0; k < NPTL; ++k) v[k] = (tid + 128 * k < nkeys) ? __ldg(ptb + ((base + tid + 128 * k) >> page_log2)) : 0;
#pragma unroll
      for (int k = 0; k < NPTL; ++k)
        if (tid + 128 * k < nkeys) sPT[tid + 128 * k] = (v[k] << page_log2) | ((base + tid + 128 * k) & pmask);
    } else {  // the cache row of every key of the split (page size 1: the page-table entry), all loads in one wave
      const int* ptb = page_table + static_cast<size_t>(b) * pt_stride + base + tid;
      int v[NPTL];
#pragma unroll
      for (int k = 0; k < NPTL; ++k) v[k] = (tid + 128 * k < nkeys) ? __ldg(ptb + 128 * k) : 0;
#pragma unroll
      for (int k = 0; k < NPTL; ++k)
        if (tid + 128 * k < nkeys) sPT[tid + 128 * k] = v[k];
    }
    if (NINIT > 0) {
      named_bar(7, NTH);  // the rows are in sPT; every warp issues a share of the first half tiles
      if (tid == 0) STAMP(1);
      init_issue(tid);
    } else {
      named_bar(1, 128);
      if (tid == 0) STAMP(1);
    }
    const int ch = tid & 7, rg = tid >> 3;  // rows 8 rg + j (j < 8) of every tile, 16 B chunk ch
    const uint32_t colb = pair * 128 + ch * 16;
    // depth & 15: half tiles in flight; depth >> 4: the last (depth >> 4) half tiles are released together, as soon as
    // the one gating the first of them has landed
    const int depth2 = depth & 15, tailx = (depth >> 4) & 15;  // half tiles in flight; tail release
#pragma unroll 1
    for (int i = min(NINIT, nh); i < nh; ++i) {
      int t, isv;
      const int wi = min(i, max(nh - tailx, 0)) - depth2;
      if (wi >= 0) {  // landing-gated: half tile wi is in
        half(wi, t, isv);
        mbar_wait_cta(barF + 16 * t + 8 * isv, 0);
      }
      half(i, t, isv);
      if constexpr (RING) {  // the K rows of tile t (issued before its V rows) take the slot of tile t - MAXT
        if (isv == 0 && t >= MAXT) mbar_wait_cta(barE + 8 * (t % MAXT), (t / MAXT - 1) & 1);
      }
      const int slot = RING ? t % MAXT : t;
      const int nt = min(TK, nkeys - t * TK);
      const int4 ra = *reinterpret_cast<const int4*>(sPT + t * TK + 8 * rg);
      const int4 rb = *reinterpret_cast<const int4*>(sPT + t * TK + 8 * rg + 4);
      const int rows[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
      const uint32_t d0 = s2u(sKV + slot * TILEB + isv * (TK * ROWB)) + (8 * rg) * ROWB;
      const uint8_t* src = isv ? vc : kc;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const bool ok = 8 * rg + j < nt;
        const uint32_t off = ok ? static_cast<uint32_t>(rows[j]) * static_cast<uint32_t>(kvrb) + colb : colb;
        cp16(d0 + j * ROWB + ((ch ^ j) << 4), src + off, ok ? 16 : 0);  // swz(8 rg + j, ch): (8 rg + j) & 7 = j
      }
      cpa_arrive(barF + 16 * t + 8 * isv);
      if (tid == 0 && i == 0) STAMP(2);
    }
    if (tid == 0) STAMP(3);
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }

  // --------------------------------------------------------------------------------------------------- consumers
  const int h = ct >> 7, wq = (ct >> 5) & 3, g = lane >> 2, t4 = lane & 3;
  // ---- 3. prologue: RoPE table (warpgroup 2's first warp), q (warpgroup 1: RMSNorm, RoPE, e4m3 before the 5.473
  // factor), the new K / V (last split, warpgroup 2's first warp: stored to the cache and to sNew)
  if (ct2 >= 0 && ct2 < 32) {
    const float ang = __fmul_rn(static_cast<float>(seq), ifq);
    float sn, cs;
    rope_sincos(ang, &sn, &cs);
    sRope[ct2] = make_float2(cs, sn);
  }
  named_bar(2, 256);
  if (ct < 128) {
    const int hl = ct >> 3, c8 = ct & 7;
    float x[8];
    bf16x8(qraw, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    const float r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
    uint32_t w[2];
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      const float2 cs = sRope[c8 * 4 + pi];
      const float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
      const uint32_t pr = e4m3x2(ev * cs.x - od * cs.y, ev * cs.y + od * cs.x);
      if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
    }
    *reinterpret_cast<uint2*>(sQ8 + swz(hl & 7, (hl >> 3) * 4 + (c8 >> 1)) + (c8 & 1) * 8) = make_uint2(w[0], w[1]);
  } else if (kvtask) {
    float x[8];
    bf16x8(kvraw, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = sumx8(ss);  // every lane: K and V share this warp, each 8-lane group is one head of K or V
    const float r = isv ? 1.f : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float inv = 1.f / (isv ? vscale : kscale);
    uint32_t w[2];
#pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
      if (!isv) {
        const float2 cs = sRope[kc8 * 4 + pi];
        const float e2 = ev * cs.x - od * cs.y;
        od = ev * cs.y + od * cs.x;
        ev = e2;
      }
      const uint32_t pr = e4m3x2(ev * inv, od * inv);
      if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
    }
    uint8_t* gdst = (isv ? vc : kc) + static_cast<size_t>(newloc) * kvrb + (pair * 2 + kh) * 64 + kc8 * 8;
    *reinterpret_cast<uint2*>(gdst) = make_uint2(w[0], w[1]);
    *reinterpret_cast<uint2*>(sNew + (isv ? 128 : 0) + kh * 64 + kc8 * 8) = make_uint2(w[0], w[1]);
  }
  fence_async_smem();  // q is read by wgmma
  named_bar(3, 256);
  if (ct == 0) STAMP(4);
  if (NINIT > 0) {
    named_bar(7, NTH);
    init_issue(tid);
  }

  // ---- 4. attention, transposed: S^T = K Q^T on wgmma (warp wq holds keys 16 wq .. +15 of each 64-key block),
  // O^T += V^T P^T on mma.sync; per-warp online softmax state for q heads 2 t4, 2 t4 + 1 of KV head h
  const float qs = qk_log2 * kscale;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float o[4][4];  // O^T per 16-dim block c: (dim 16c+2g | 16c+2g+1) x (head 2t4 | 2t4+1)
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[c][e] = 0.f;
  bool fresh = true;  // no softmax state yet: the next tile takes the exact max
  if (lastsp && wq == 0) {
    // the new token (position seq) seeds this warp's state: m = its score, l = 1, O = its V row (P = 1); one score is no
    // reference for a tile of keys, so the warp's first cached tile takes the exact max (ATT-017; it always fell back)
    const uint2 kn = *reinterpret_cast<const uint2*>(sNew + 64 * h + 8 * g);
    const int qa = 2 * t4, qb = 2 * t4 + 1;
    const uint2 xa = *reinterpret_cast<const uint2*>(sQ8 + swz(qa, 4 * h + (g >> 1)) + (g & 1) * 8);
    const uint2 xb = *reinterpret_cast<const uint2*>(sQ8 + swz(qb, 4 * h + (g >> 1)) + (g & 1) * 8);
    float sa = dot8(xa, kn), sb = dot8(xb, kn);
#pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      sa += __shfl_xor_sync(0xffffffffu, sa, off);
      sb += __shfl_xor_sync(0xffffffffu, sb, off);
    }
    m0 = sa * qs;
    m1 = sb * qs;
    l0 = l1 = (g == 0) ? 1.f : 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint16_t vv = *reinterpret_cast<const uint16_t*>(sNew + 128 + 64 * h + 16 * c + 2 * g);
      const float2 vf = u2f(cvt_lo(static_cast<uint32_t>(vv)));
      o[c][0] = o[c][1] = vf.x;
      o[c][2] = o[c][3] = vf.y;
    }
  }
  float sg[4] = {0.f, 0.f, 0.f, 0.f};  // sigmoid(gate) of the merge threads, ahead of everything that waits
  if (merger) {
    const float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
                         __uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      sg[e] = __fdividef(1.f, 1.f + __expf(-gt[e]));
      asm volatile("" : "+f"(sg[e]));
    }
  }
  const uint32_t qa0 = s2u(sQ8) + 64 * h;
  const uint64_t dq0 = wdesc(qa0), dq1 = wdesc(qa0 + 32);
  if constexpr (NS == 6 && !PG) {
  // QK of tile t on wgmma (async): its K rows must have landed; acc is written by the warpgroup's tensor cores
  auto issue_qk = [&](int t, float (&acc)[2][4]) {
    if (t < ntiles) mbar_wait_cta(barF + 16 * t, 0);  // the tile's K rows (none: nothing to wait for, never read)
    fence_async_smem();               // the tile's cp.async data -> wgmma
    if (ct == 0 && t < 6) STAMP(5 + t);
    const int tcl = min(t, max(ntiles - 1, 0));
    const uint32_t kb = s2u(sKV + (RING ? tcl % MAXT : tcl) * TILEB) + 64 * h;
#pragma unroll
    for (int bk = 0; bk < 2; ++bk)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[bk][e] = 0.f;
    wg_fence();
    wg_qk8(acc[0], wdesc(kb), dq0, 0);
    wg_qk8(acc[0], wdesc(kb + 32), dq1, 1);
    wg_qk8(acc[1], wdesc(kb + 64 * ROWB), dq0, 0);
    wg_qk8(acc[1], wdesc(kb + 64 * ROWB + 32), dq1, 1);
    wg_commit();
  };
  // Software pipeline (K rows go out one tile ahead of V rows): softmax(t), then QK(t + 1) is issued and runs on the
  // tensor cores while the warp waits for tile t's V rows and does PV(t)
  float acc[2][4];  // one accumulator set: dead once softmax(t) has produced P, then refilled by QK(t + 1)
  issue_qk(0, acc);
  auto body = [&](int t, auto lastc) {
    const int nvalid = min(TK, nkeys - t * TK);
    const bool two = nvalid > 64;  // the second 64-key block has keys (uniform: wgmma is warpgroup-wide)
    wg_wait0();
    if (ct == 0 && t == 0) STAMP(15);
    if (ct == 0 && t == ntiles - 1) STAMP(18);
#pragma unroll
    for (int bk = 0; bk < 2; ++bk)  // pin the accumulators below the wait (no read may be hoisted above it)
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(acc[bk][e])::"memory");
    if (nvalid < TK) {
#pragma unroll
      for (int bk = 0; bk < 2; ++bk)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (64 * bk + 16 * wq + g + 8 * (e >> 1) >= nvalid) acc[bk][e] = -INFINITY;
    }
    float a0 = 1.f, a1 = 1.f, r0, r1;
    float p[2][4];
    auto rowmax = [&]() {
      float mx0 = fmaxf(fmaxf(acc[0][0], acc[0][2]), fmaxf(acc[1][0], acc[1][2]));
      float mx1 = fmaxf(fmaxf(acc[0][1], acc[0][3]), fmaxf(acc[1][1], acc[1][3]));
#pragma unroll
      for (int off = 4; off < 32; off <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
      }
      const float n0 = fmaxf(m0, fmaf(mx0, qs, 6.0f)), n1 = fmaxf(m1, fmaf(mx1, qs, 6.0f));
      a0 = ex2(m0 - n0);
      a1 = ex2(m1 - n1);
      m0 = n0;
      m1 = n1;
    };
    auto exps = [&]() {
#pragma unroll
      for (int bk = 0; bk < 2; ++bk) {
        p[bk][0] = ex2(fmaf(acc[bk][0], qs, -m0));
        p[bk][1] = ex2(fmaf(acc[bk][1], qs, -m1));
        p[bk][2] = ex2(fmaf(acc[bk][2], qs, -m0));
        p[bk][3] = ex2(fmaf(acc[bk][3], qs, -m1));
      }
      r0 = (p[0][0] + p[0][2]) + (p[1][0] + p[1][2]);
      r1 = (p[0][1] + p[0][3]) + (p[1][1] + p[1][3]);
    };
    bool exact = fresh;
    if (exact) rowmax();
    exps();
    if (!exact && __any_sync(0xffffffffu, !(r0 <= 60000.0f && r1 <= 60000.0f))) {  // some P could leave f16's range
      exact = true;
      rowmax();
      exps();
    }
    if (exact) {
      l0 *= a0;
      l1 *= a1;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        o[c][0] *= a0;
        o[c][1] *= a1;
        o[c][2] *= a0;
        o[c][3] *= a1;
      }
    }
    l0 += r0;
    l1 += r1;
    fresh = false;
    if (ct == 0 && t == 0) STAMP(16);
    uint32_t pb[2][2];  // P^T B fragments: (keys 2t4, 2t4+1 | +8) x head g, per block
#pragma unroll
    for (int bk = 0; bk < 2; ++bk) {
      movtrans(pb[bk][0], h2u(p[bk][0], p[bk][1]));
      movtrans(pb[bk][1], h2u(p[bk][2], p[bk][3]));
    }
    if constexpr (!decltype(lastc)::value) issue_qk(t + 1, acc);  // the next tile's QK runs under this tile's PV
    mbar_wait_cta(barF + 16 * t + 8, 0);       // the tile's V rows
    if (ct == 0 && t == ntiles - 1) STAMP(24);
    // V^T A fragments of this warp's keys: ldmatrix.trans of (keys 0-7 | 8-15) x (chunk 2cp | 2cp+1) of head h, the
    // bytes permuted into key pairs, then exact e4m3 -> f16x2
    const uint32_t vbase = s2u(sKV + (RING ? t % MAXT : t) * TILEB + TK * ROWB);
#pragma unroll
    for (int bk = 0; bk < 2; ++bk) {
      if (bk == 1 && !two) break;
#pragma unroll
      for (int cp = 0; cp < 2; ++cp) {
        uint32_t vf[4];  // bytes (key 2t4: dim 2g, 2g+1 | key 2t4+1: dim 2g, 2g+1)
        ldsm4t(vbase + swz(64 * bk + 16 * wq + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * cp + (lane >> 4)), vf);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint32_t p0 = prmt(vf[2 * q], vf[2 * q], 0x3120);  // (k: 2g, k+1: 2g, k: 2g+1, k+1: 2g+1)
          const uint32_t p1 = prmt(vf[2 * q + 1], vf[2 * q + 1], 0x3120);
          const uint32_t va[4] = {cvt_lo(p0), cvt_hi(p0), cvt_lo(p1), cvt_hi(p1)};  // dim 2g | 2g+1 x key pairs
          mma16(o[2 * cp + q], va, pb[bk][0], pb[bk][1]);
        }
      }
    }
    if constexpr (RING) {  // this warp is done with the tile's slot (K: the waited wgmma; V: the ldmatrix above)
      if (t + MAXT < ntiles) {
        __syncwarp();
        if (lane == 0) mbar_arrive_local(barE + 8 * (t % MAXT));
      }
    }
  };
#pragma unroll 1
  for (int t = 0; t < ntiles - 1; ++t) body(t, std::false_type{});
  if (ntiles > 0) body(ntiles - 1, std::true_type{});
  wg_wait0();  // ntiles == 0: the prologue QK was issued on an unused slot
  } else {
  // QK of tile t on wgmma (async): its K rows must have landed; acc is written by the warpgroup's tensor cores
  auto issue_qk = [&](int t, float (&acc)[2][4]) {
    mbar_wait_cta(barF + 16 * t, 0);  // the tile's K rows
    fence_async_smem();               // the tile's cp.async data -> wgmma
    if (ct == 0 && t < 6) STAMP(5 + t);
    const uint32_t kb = s2u(sKV + (RING ? t % MAXT : t) * TILEB) + 64 * h;
#pragma unroll
    for (int bk = 0; bk < 2; ++bk)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[bk][e] = 0.f;
    wg_fence();
    wg_qk8(acc[0], wdesc(kb), dq0, 0);
    wg_qk8(acc[0], wdesc(kb + 32), dq1, 1);
    if (min(TK, nkeys - t * TK) > 64) {
      wg_qk8(acc[1], wdesc(kb + 64 * ROWB), dq0, 0);
      wg_qk8(acc[1], wdesc(kb + 64 * ROWB + 32), dq1, 1);
    }
    wg_commit();
  };
  // Software pipeline (K rows go out one tile ahead of V rows): softmax(t), then QK(t + 1) is issued and runs on the
  // tensor cores while the warp waits for tile t's V rows and does PV(t)
  float acc[2][4];  // one accumulator set: dead once softmax(t) has produced P, then refilled by QK(t + 1)
  if (ntiles > 0) issue_qk(0, acc);
#pragma unroll 1
  for (int t = 0; t < ntiles; ++t) {
    const int nvalid = min(TK, nkeys - t * TK);
    const bool two = nvalid > 64;  // the second 64-key block has keys (uniform: wgmma is warpgroup-wide)
    wg_wait0();
    if (ct == 0 && t == 0) STAMP(15);
    if (ct == 0 && t == ntiles - 1) STAMP(18);
#pragma unroll
    for (int bk = 0; bk < 2; ++bk)  // pin the accumulators below the wait (no read may be hoisted above it)
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(acc[bk][e])::"memory");
    if (nvalid < TK) {
#pragma unroll
      for (int bk = 0; bk < 2; ++bk)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (64 * bk + 16 * wq + g + 8 * (e >> 1) >= nvalid) acc[bk][e] = -INFINITY;
    }
    float a0 = 1.f, a1 = 1.f, r0, r1;
    float p[2][4];
    auto rowmax = [&]() {
      float mx0 = fmaxf(fmaxf(acc[0][0], acc[0][2]), fmaxf(acc[1][0], acc[1][2]));
      float mx1 = fmaxf(fmaxf(acc[0][1], acc[0][3]), fmaxf(acc[1][1], acc[1][3]));
#pragma unroll
      for (int off = 4; off < 32; off <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
      }
      const float n0 = fmaxf(m0, fmaf(mx0, qs, 6.0f)), n1 = fmaxf(m1, fmaf(mx1, qs, 6.0f));
      a0 = ex2(m0 - n0);
      a1 = ex2(m1 - n1);
      m0 = n0;
      m1 = n1;
    };
    auto exps = [&]() {
#pragma unroll
      for (int bk = 0; bk < 2; ++bk) {
        p[bk][0] = ex2(fmaf(acc[bk][0], qs, -m0));
        p[bk][1] = ex2(fmaf(acc[bk][1], qs, -m1));
        p[bk][2] = ex2(fmaf(acc[bk][2], qs, -m0));
        p[bk][3] = ex2(fmaf(acc[bk][3], qs, -m1));
      }
      r0 = (p[0][0] + p[0][2]) + (p[1][0] + p[1][2]);
      r1 = (p[0][1] + p[0][3]) + (p[1][1] + p[1][3]);
    };
    bool exact = fresh;
    if (exact) rowmax();
    exps();
    if (!exact && __any_sync(0xffffffffu, !(r0 <= 60000.0f && r1 <= 60000.0f))) {  // some P could leave f16's range
      exact = true;
      rowmax();
      exps();
    }
    if (exact) {
      l0 *= a0;
      l1 *= a1;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        o[c][0] *= a0;
        o[c][1] *= a1;
        o[c][2] *= a0;
        o[c][3] *= a1;
      }
    }
    l0 += r0;
    l1 += r1;
    fresh = false;
    if (ct == 0 && t == 0) STAMP(16);
    uint32_t pb[2][2];  // P^T B fragments: (keys 2t4, 2t4+1 | +8) x head g, per block
#pragma unroll
    for (int bk = 0; bk < 2; ++bk) {
      movtrans(pb[bk][0], h2u(p[bk][0], p[bk][1]));
      movtrans(pb[bk][1], h2u(p[bk][2], p[bk][3]));
    }
    if (t + 1 < ntiles) issue_qk(t + 1, acc);  // the next tile's QK runs under this tile's PV
    mbar_wait_cta(barF + 16 * t + 8, 0);       // the tile's V rows
    if (ct == 0 && t == ntiles - 1) STAMP(24);
    // V^T A fragments of this warp's keys: ldmatrix.trans of (keys 0-7 | 8-15) x (chunk 2cp | 2cp+1) of head h, the
    // bytes permuted into key pairs, then exact e4m3 -> f16x2
    const uint32_t vbase = s2u(sKV + (RING ? t % MAXT : t) * TILEB + TK * ROWB);
#pragma unroll
    for (int bk = 0; bk < 2; ++bk) {
      if (bk == 1 && !two) break;
#pragma unroll
      for (int cp = 0; cp < 2; ++cp) {
        uint32_t vf[4];  // bytes (key 2t4: dim 2g, 2g+1 | key 2t4+1: dim 2g, 2g+1)
        ldsm4t(vbase + swz(64 * bk + 16 * wq + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * cp + (lane >> 4)), vf);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint32_t p0 = prmt(vf[2 * q], vf[2 * q], 0x3120);  // (k: 2g, k+1: 2g, k: 2g+1, k+1: 2g+1)
          const uint32_t p1 = prmt(vf[2 * q + 1], vf[2 * q + 1], 0x3120);
          const uint32_t va[4] = {cvt_lo(p0), cvt_hi(p0), cvt_lo(p1), cvt_hi(p1)};  // dim 2g | 2g+1 x key pairs
          mma16(o[2 * cp + q], va, pb[bk][0], pb[bk][1]);
        }
      }
    }
    if constexpr (RING) {  // this warp is done with the tile's slot (K: the waited wgmma; V: the ldmatrix above)
      if (t + MAXT < ntiles) {
        __syncwarp();
        if (lane == 0) mbar_arrive_local(barE + 8 * (t % MAXT));
      }
    }
  }
  }
  if (ct == 0) STAMP(11);
  if (ct == 128) STAMP(23);
  // every peer's barriers exist before the first remote store; waiting here (not at entry) keeps a late-starting peer
  // off this CTA's critical path (its page-table loads and gathers)
  cluster_wait();

  // ---- 5. this CTA's partial per KV head: the 4 warps of the head merge in parallel (warp w takes the 16-dim block w
  // of the 8 q heads, the others hand it over through lane-major smem) and send each q-head row's slice (unnormalized
  // O; warp 0 also (m, l)) to the row's owner CTA (st.async into the owner's inbox, complete_tx on its barrier; this
  // CTA's own rows go the same way)
  {
    float4* scrO = sScr + h * 16 * 32;  // [4 blocks c][3 senders][32 lanes]
    float4* scrM = scrO + 12 * 32;      // [4 warps][32 lanes]: (m0, m1, l0, l1), l per lane
#pragma unroll
    for (int c = 0; c < 4; ++c)
      if (c != wq) scrO[(c * 3 + (wq < c ? wq : wq - 1)) * 32 + lane] = make_float4(o[c][0], o[c][1], o[c][2], o[c][3]);
    scrM[wq * 32 + lane] = make_float4(m0, m1, l0, l1);
    named_bar(6 + h, 128);
    float own[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) own[e] = wq == 0 ? o[0][e] : wq == 1 ? o[1][e] : wq == 2 ? o[2][e] : o[3][e];
    float4 so[3], sm[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      so[k] = scrO[(wq * 3 + k) * 32 + lane];
      sm[k] = scrM[(k < wq ? k : k + 1) * 32 + lane];
    }
    float M0 = m0, M1 = m1;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      M0 = fmaxf(M0, sm[k].x);
      M1 = fmaxf(M1, sm[k].y);
    }
    const float e0 = ex2(m0 - M0), e1 = ex2(m1 - M1);
    float L0 = e0 * l0, L1 = e1 * l1;
    own[0] *= e0;
    own[1] *= e1;
    own[2] *= e0;
    own[3] *= e1;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float w0 = ex2(sm[k].x - M0), w1 = ex2(sm[k].y - M1);
      L0 += w0 * sm[k].z;
      L1 += w1 * sm[k].w;
      own[0] += w0 * so[k].x;
      own[1] += w1 * so[k].y;
      own[2] += w0 * so[k].z;
      own[3] += w1 * so[k].w;
    }
    if (ct == 0) STAMP(12);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {  // rows 8h + 2t4 (hf 0), 8h + 2t4 + 1 (hf 1): dims 16 wq + 2g, +1
      const int R = 8 * h + 2 * t4 + hf, own_cta = R / RB, orow = R - own_cta * RB;
      const uint32_t rbar = mapa(barX, own_cta);
      const uint32_t dst = mapa(s2u(sInO + (split * RB + orow) * 64), own_cta);
      st_async_v2f(dst + ((((4 * wq + (g >> 1)) ^ (R & 7)) << 4) | ((g & 1) << 3)), own[hf], own[hf + 2], rbar);
    }
    if (wq == 0) {
#pragma unroll
      for (int off = 4; off < 32; off <<= 1) {  // the q-head row sums over the warp's 8 key lanes
        L0 += __shfl_xor_sync(0xffffffffu, L0, off);
        L1 += __shfl_xor_sync(0xffffffffu, L1, off);
      }
      if (g == 0) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int R = 8 * h + 2 * t4 + hf, own_cta = R / RB, orow = R - own_cta * RB;
          st_async_v2f(mapa(s2u(sInML + split * RB + orow), own_cta), hf ? M1 : M0, hf ? L1 : L0, mapa(barX, own_cta));
        }
      }
    }
  }
  if (!merger) return;

  // ---- 6. owners: merge the NS partials of each owned row, v_scale, RMSNorm x sigmoid(gate) -> bf16
  mbar_wait_cluster(barX, 0);
  if (mt == 0) STAMP(13);
  const bool rowok = mrow < nrow;
  const int r = rowok ? mrow : 0;  // threads past nrow rows compute a duplicate of row 0 and store nothing
  const int R = myr0 + r, d0 = (mt & 15) * 4;
  const uint32_t cofs = (((d0 >> 2) ^ (R & 7)) << 4);
  float2 ml[NS];
  float4 ov[NS];
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    ml[s] = sInML[s * RB + r];
    ov[s] = *reinterpret_cast<const float4*>(reinterpret_cast<const uint8_t*>(sInO + (s * RB + r) * 64) + cofs);
  }
  float Mx = -1e30f;
#pragma unroll
  for (int s = 0; s < NS; ++s) Mx = fmaxf(Mx, ml[s].x);
  float wsum = 0.f, y[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    const float w = ex2(ml[s].x - Mx);
    wsum += w * ml[s].y;
    y[0] += w * ov[s].x;
    y[1] += w * ov[s].y;
    y[2] += w * ov[s].z;
    y[3] += w * ov[s].w;
  }
  const float sc = __fdividef(vscale, wsum);
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    y[e] *= sc;
    ss += y[e] * y[e];
  }
#pragma unroll
  for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  float z[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) z[e] = y[e] * rn * sg[e];
  __nv_bfloat162 r01 = __floats2bfloat162_rn(z[0], z[1]);
  __nv_bfloat162 r23 = __floats2bfloat162_rn(z[2], z[3]);
  uint2 ow2;
  ow2.x = *reinterpret_cast<uint32_t*>(&r01);
  ow2.y = *reinterpret_cast<uint32_t*>(&r23);
  if (rowok) *reinterpret_cast<uint2*>(out + tok * HQ * 64 + (pair * 16 + R) * 64 + d0) = ow2;
  if (mt == 0) {
    STAMP(14);
    GSTAMP(21);
  }
}

constexpr size_t SMEM = 1024 + MAXT * TILEB + 8 * 128 + MAXK * 4 + 32 * 8 + 256 + INROWS * 64 * 4 + INROWS * 8 +
                         2 * 16 * 32 * 16 + 8 * (1 + 2 * MAXT);
// the ring: 2 splits = 1024 page-table entries, 16 landing barriers and 6 slot-release barriers; 1 split = 2048
// entries, 32 + 6 barriers and a 16-row inbox
template <int NS>
constexpr size_t smem_bytes() {
  return NS == 1   ? SMEM + (16 * TK - MAXK) * 4 + 8 * (32 + MAXT - 2 * MAXT) - (INROWS - 16) * (64 * 4 + 8)
         : NS == 2 ? SMEM + (8 * TK - MAXK) * 4 + 8 * (16 + MAXT - 2 * MAXT)
                   : SMEM;
}

template <int NS, bool PG = false>
void launch(const at::Tensor& qkv, int64_t row_stride, const at::Tensor& seq_lens, const at::Tensor& cache_loc,
            const at::Tensor& page_table, const at::Tensor& k_cache, const at::Tensor& v_cache, const at::Tensor& k_scale,
            const at::Tensor& v_scale, const at::Tensor& inv_freq, const at::Tensor& out, int64_t units, int64_t HQ,
            int64_t HKV, int64_t pair_log2, int64_t W, int64_t depth, double qk_log2, int64_t page_log2) {
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(d6_kernel<NS, PG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes<NS>()));
    C10_CUDA_CHECK(cudaFuncSetAttribute(d6_kernel<NS, PG>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(units * NS));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = smem_bytes<NS>();
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at1[1];
  at1[0].id = cudaLaunchAttributeClusterDimension;
  at1[0].val.clusterDim.x = (unsigned)NS;
  at1[0].val.clusterDim.y = 1;
  at1[0].val.clusterDim.z = 1;
  cfg.attrs = at1;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, d6_kernel<NS, PG>, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                                    (int)row_stride, seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(),
                                    page_table.data_ptr<int>(), (int)page_table.stride(0),
                                    reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
                                    k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)HQ, (int)HKV, (int)pair_log2, (int)W,
                                    (int)depth, (float)qk_log2, (int)page_log2));
}

template <int NS>
int max_clusters() {
  C10_CUDA_CHECK(cudaFuncSetAttribute(d6_kernel<NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes<NS>()));
  C10_CUDA_CHECK(cudaFuncSetAttribute(d6_kernel<NS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(NS * 64));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = smem_bytes<NS>();
  cudaLaunchAttribute at1[1];
  at1[0].id = cudaLaunchAttributeClusterDimension;
  at1[0].val.clusterDim.x = (unsigned)NS;
  at1[0].val.clusterDim.y = 1;
  at1[0].val.clusterDim.z = 1;
  cfg.attrs = at1;
  cfg.numAttrs = 1;
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, d6_kernel<NS>, &cfg));
  return n;
}

}  // namespace D6_NAMESPACE

#define D6_SWITCH(ns, F, ...)                         \
  switch (ns) {                                       \
    case 1: return D6_NAMESPACE::F<1>(__VA_ARGS__);   \
    case 2: return D6_NAMESPACE::F<2>(__VA_ARGS__);   \
    case 3: return D6_NAMESPACE::F<3>(__VA_ARGS__);   \
    case 4: return D6_NAMESPACE::F<4>(__VA_ARGS__);   \
    case 5: return D6_NAMESPACE::F<5>(__VA_ARGS__);   \
    case 6: return D6_NAMESPACE::F<6>(__VA_ARGS__);   \
    case 8: return D6_NAMESPACE::F<8>(__VA_ARGS__);   \
    case 16: return D6_NAMESPACE::F<16>(__VA_ARGS__); \
    default: TORCH_CHECK(false, "d6: unsupported split count");  \
  }

// ATT-034: the page-size-above-1 instances (the page-1 instances above are the scored ones and are not touched)
#define D6_SWITCH_PG(ns, F, ...)                              \
  switch (ns) {                                               \
    case 1: return D6_NAMESPACE::F<1, true>(__VA_ARGS__);     \
    case 2: return D6_NAMESPACE::F<2, true>(__VA_ARGS__);     \
    case 3: return D6_NAMESPACE::F<3, true>(__VA_ARGS__);     \
    case 4: return D6_NAMESPACE::F<4, true>(__VA_ARGS__);     \
    case 5: return D6_NAMESPACE::F<5, true>(__VA_ARGS__);     \
    case 6: return D6_NAMESPACE::F<6, true>(__VA_ARGS__);     \
    case 8: return D6_NAMESPACE::F<8, true>(__VA_ARGS__);     \
    case 16: return D6_NAMESPACE::F<16, true>(__VA_ARGS__);   \
    default: TORCH_CHECK(false, "d6: unsupported split count");  \
  }

void D6_ENTRY(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
              torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
              torch::Tensor inv_freq, torch::Tensor out, int64_t units, int64_t HQ, int64_t HKV, int64_t pair_log2,
              int64_t W, int64_t ns, int64_t depth, double qk_log2, int64_t page_log2) {
  if (page_log2 > 0) {
    D6_SWITCH_PG(ns, launch, qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, inv_freq, out,
                 units, HQ, HKV, pair_log2, W, depth, qk_log2, page_log2)
  }
  D6_SWITCH(ns, launch, qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, inv_freq, out,
            units, HQ, HKV, pair_log2, W, depth, qk_log2, page_log2)
}

int64_t D6_OCC(int64_t ns) {
  D6_SWITCH(ns, max_clusters)
  return 0;
}

"""

_D6_CPP = (r"""void sliding_dec(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t units, int64_t HQ, int64_t HKV, int64_t pair_log2, int64_t W, int64_t ns, int64_t depth, double qk_log2, int64_t page_log2);
int64_t sliding_dec_clusters(int64_t ns);""")

D6_MIN_UNITS = 2     # batch x KV-head pairs routed to the d6 kernel (fewer: the TB=1 kernel / ATT-003's)
D6_MAX_CTAS = 120     # one wave of 1-CTA-per-SM clusters
D6_NS_LIST = (16,8,6,5,4,3,2,1,)  # window splits (cluster sizes) the extension instantiates, most first; 2 / 1 =
                                  # the 8 / 16-tile ring instances for 40-66 / 80-132 pairs (a cluster of 3 only
                                  # fits 39 times, of 2 66 times)
D6_DEPTH1 = 36          # pacing of the 1-split instance
D6_MIN_UNITS1 = 80      # 1 split only from here: below, sf1 (3-CTA clusters on every SM) is faster; one
                         # SM pulls only ~34 GB/s of random rows, so 67-79 single-CTA units cannot fill HBM
D6_DEPTH = 35           # half tiles (K or V rows of 128 keys) in flight per CTA
_D6 = {}


def _d6_ext():
    if "ext" not in _D6:
        _D6["ext"] = load_inline(
            name="att006_d6_" + hashlib.sha1(_D6_SRC.encode()).hexdigest()[:12], cpp_sources=_D6_CPP,
            cuda_sources=_D6_SRC, functions=["sliding_dec", "sliding_dec_clusters"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _D6["ext"]


def _d6_plan(units, device):
    """Window splits for `units` (request, KV-head pair) clusters: the most splits with units x splits <= D6_MAX_CTAS
    (2 splits: no CTA cap, one 2-CTA cluster per TPC) whose clusters all co-reside (cudaOccupancyMaxActiveClusters: a
    device property), 0 = not covered. Shapes only."""
    key = (units, str(device))
    if key not in _D6:
        ns = 0
        if units >= D6_MIN_UNITS:
            for n in D6_NS_LIST:
                if n == 1 and units < D6_MIN_UNITS1:
                    continue
                if (units * n <= D6_MAX_CTAS or n <= 2) and units <= _d6_ext().sliding_dec_clusters(n):
                    ns = n
                    break
        _D6[key] = ns
    return _D6[key]


def _d6_ok(cfg, data):
    """q_len 1, a power-of-two page size (ATT-034: above 1 on the PG instances), a power-of-two number of KV-head pairs, a cache
    below 4 G elements (32-bit offsets)."""
    npair = cfg["num_kv_heads"] // 2
    page = cfg["page_size"]
    return (cfg["q_len"] == 1 and page > 0 and page & (page - 1) == 0 and npair & (npair - 1) == 0
            and data["k_cache"].numel() < (1 << 32) and _d6_plan(cfg["batch"] * npair, data["qkv"].device) > 0)


def _sliding_dec(data, cfg, ns=None, depth=None):
    batch, hq, hkv, d = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"].view(batch, -1)
    device = qkv.device
    units = batch * (hkv // 2)
    ns = ns or _d6_plan(units, device)
    out = torch.empty((batch, 1, hq * d), dtype=torch.bfloat16, device=device)
    _d6_ext().sliding_dec(qkv, qkv.stride(0), data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"],
                          data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out,
                          units, hq, hkv, (hkv // 2).bit_length() - 1, cfg["window"], ns,
                          max(1, depth or (D6_DEPTH1 if ns == 1 else D6_DEPTH)),
                          cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, cfg["page_size"].bit_length() - 1)
    return out


def kernel_fn(data):
    cfg = data["config"]
    if cfg["window"] and _sb_ok(cfg):
        return _sliding_b1(data, cfg)  # ATT-003: batch-1 sliding layers
    if cfg["window"] and _sf_ok(cfg) and _d6_ok(cfg, data):
        return _sliding_dec(data, cfg)  # ATT-006: decode, batch x pairs >= D6_MIN_UNITS
    if cfg["window"] and _sf_ok(cfg) and _sf_plan(cfg["batch"], cfg["q_len"], cfg["num_kv_heads"])[0]:
        return _sliding_fused(data, cfg)  # ATT-002: one fused kernel for the whole call
    if not cfg["window"] and _b1_ok(cfg, data):
        return _b1_full(data, cfg)  # ATT-004: B = 1 full layer, one kernel for the whole call
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    has_rope = bool(cfg["rope_theta"])
    inv_freq = _inv_freq(cfg["rope_theta"], d, device) if has_rope else data["k_scale"]

    att = _att_ok(cfg) and k_cache.numel() < (1 << 32)  # the ATT kernels use 32-bit byte offsets into the cache
    if att and _fuse_ok(cfg, data, qkv):  # ATT-048: one attention kernel (+ the combine): the prologue folded in
        return att_full(data, None, qkv, fused=True).view(batch, length, hq * d)
    q8 = torch.empty((tokens, hq, d), dtype=FP8, device=device)
    _prologue_kernel[(tokens,)](qkv, data["positions"], data["cache_loc"], k_cache, v_cache, q8,
                                data["k_scale"], data["v_scale"], inv_freq, qkv.stride(0),
                                HQ=hq, HKV=hkv, D=d, HAS_ROPE=has_rope, EPS=RMS_EPS, LAUNCH_DEP=att,
                                num_warps=4)

    if att:
        return att_full(data, q8, qkv).view(batch, length, hq * d)

    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    sched = dict(scheduler_metadata=data["scheduler_metadata"])
    if not window and batch * hkv >= 64:  # uniform splits: no dynamic extra split spilling into a second wave
        n_blocks = -(-data["page_table"].shape[1] * cfg["page_size"] // 128)
        sched = dict(scheduler_metadata=None, num_splits=_fa3_static_splits(batch * hkv, _num_sms(device), n_blocks))
    if sched.get("scheduler_metadata") is None:
        qa = dict(q=q8.view(batch, length, hq, d))
    else:
        qa = dict(q=q8, cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length)
    out = flash_attn_with_kvcache(
        **qa, k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), **sched, **descale)
    if isinstance(out, tuple):
        out = out[0]
    out = out.reshape(tokens, hq, d)
    res = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)
    _epilogue_kernel[(tokens,)](out, qkv, res, qkv.stride(0), GATE_OFF=(hq + 2 * hkv) * d, HQ=hq, D=d,
                                EPS=RMS_EPS, USE_PDL=True, num_warps=4, launch_pdl=True)
    return res.view(batch, length, hq * d)
