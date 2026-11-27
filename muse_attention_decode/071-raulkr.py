# okc: problem=muse_attention_decode
"""The attention step in CUDA (load_inline): flash-decoding over context chunks with the query norm,
RoPE, cache store and FP8 tensor-core scores fused in (decode steps and 8-token verify blocks have
their own kernels), then the chunk combine with the output's RMSNorm x sigmoid(gate): fused into the
attention kernel for chunked verify blocks (the CTAs of a request merge their records after a
per-request arrival barrier, one-wave launches only), a second kernel otherwise. See the comments in
_ATTN_CUDA. Configurations other than 16 query heads / 2 KV heads / head dim 64 use SGLang's path."""

import math

from typing import TypedDict

import torch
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


def _fallback(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device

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


VERIFY_MAX_BATCH = 64
SK_MIN_TOKENS = 600 * 1024  # full layers with batch x capacity from here on: stream-K (chunks win below, and on sliding layers)

_ATTN_CUDA = r"""

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

// Muse Spark attention step (16 query heads, 2 KV heads, head dim 64, paged FP8 E4M3 cache):
// flash-decoding over context chunks, then the chunk combine with the output's RMSNorm x sigmoid(gate),
// fused into the same kernel when the launch is one wave (see fm_merge), else as a second kernel.
//
// attn_kernel: one CTA per (request, chunk of the keys it attends), both KV heads, so every
// gathered cache row (page size 1: one scattered 128-byte row per token for K and for V) is a
// whole line. The CTA normalizes its request's queries itself (RMSNorm, RoPE on sliding layers,
// rounded to E4M3 as FA3 does) and the chunk holding the block's new tokens builds their keys and
// values from the projection output, stores them in the cache and attends them directly.
// Q K^T runs on E4M3 tensor cores (keys straight from the cache bytes, ldmatrix), the softmax
// online in FP32 (exp2), and P V on FP16 tensor cores: each 64-token stage's values are widened
// to FP16 in shared memory (exact) so ldmatrix.trans can feed them; P is FP16.
// Rows of the score tile are (block token j, query head g of the KV head's group): r = 8j + g.

namespace {
constexpr int HD = 64;
constexpr int NQH = 16;
constexpr int TS = 64;            // tokens per pipeline stage
constexpr int NSTG = 4;           // stages
constexpr int KROW = 144;         // shared bytes per token for K (2 heads x 64 + pad: conflict-free ldmatrix)
constexpr int VROW8 = 128;        // FP8 values per token (2 heads x 64)
constexpr int VROWH = 144;        // FP16 values per token per head (64 x 2 B + pad)
constexpr int NWARP = 8;
constexpr int NTHR = NWARP * 32;
constexpr int MAXC = 2048;        // tokens per chunk at most (keeps two CTAs per SM)
constexpr int MAXL = 8;
constexpr int MAXC_COMBINE = 4096;   // chunks per request the combine handles
constexpr int SMEM_K = NSTG * TS * KROW;           // 36,864
constexpr int SMEM_V8 = NSTG * TS * VROW8;         // 32,768
constexpr int SMEM_VH = 2 * TS * VROWH;            // 18,432
constexpr int SMEM_VT = 2 * TS * HD;               // 8,192: transposed E4M3 values (verify kernel)
constexpr int SMEM_Q = MAXL * NQH * HD;            // 8,192: queries, E4M3 [j][head][64]
constexpr int SMEM_NEW = 2 * MAXL * 128;           // 2,048: new keys / values, E4M3 [j][2 heads x 64]
constexpr int SMEM_PG = (MAXC + 64) * 4;           // page ids of the chunk
constexpr int SMEM_TOTAL = SMEM_K + SMEM_V8 + SMEM_VH + SMEM_Q + SMEM_NEW + SMEM_PG;
// Decode kernel (one block token): swizzled 128-byte K rows and one token's buffers leave room for a
// fifth stage at two CTAs per SM.
constexpr int NSD = 5;
constexpr int D_K = NSD * TS * 128;
constexpr int D_V8 = NSD * TS * VROW8;
constexpr int D_Q = NQH * HD;
constexpr int D_NEW = 2 * 128;
constexpr int SMEM_DEC = D_K + D_V8 + SMEM_VH + D_Q + D_NEW + SMEM_PG;
}

__device__ __forceinline__ unsigned at_prmt(unsigned a, unsigned b, unsigned sel) {
    unsigned d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
// Verify kernel's K rows (128 B, eight 16-byte chunks): chunk c of token t sits at c ^ ksw(t), where
// ksw drops bit 1 of t, the bit an n-tile's 8 tokens share in the permuted order, so ldmatrix's
// 8 rows always land in 8 different chunks.
__device__ __forceinline__ int at_ksw(int t) { return (t & 1) | ((t >> 1) & 2) | ((t >> 1) & 4); }
__device__ __forceinline__ void at_cp16(void* s, const void* g) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void at_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// 4-byte async copy (page ids into the shared ring; .ca is the only form for 4-byte copies).
__device__ __forceinline__ void at_cp4(void* s, const void* g) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sa), "l"(g) : "memory");
}
namespace {
constexpr int PR = 8;  // page-id ring slots (64 ids each)
}
template <int N>
__device__ __forceinline__ void at_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

__device__ __forceinline__ void at_ldsm4(unsigned* r, const void* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void at_ldsm4t(unsigned* r, const void* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// 8x8 b16 matrix in fragment layout (thread: row lane / 4, columns 2 (lane % 4) ..) -> its transpose.
__device__ __forceinline__ unsigned at_movt(unsigned x) {
    unsigned d;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(x));
    return d;
}
// wgmma shared-memory matrix descriptor: start, leading / stride byte offsets, layout (0 none,
// 1 128-byte swizzle). Shared addresses carry the CTA's cluster rank above bit 24: masked off.
__device__ __forceinline__ unsigned long long at_desc(const void* p, unsigned lbo, unsigned sbo, unsigned mode) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p) & 0x3FFFFu;
    return (unsigned long long)(a >> 4) | ((unsigned long long)(lbo >> 4) << 16) |
           ((unsigned long long)(sbo >> 4) << 32) | ((unsigned long long)mode << 62);
}
// BF16 round trip (SGLang keeps these values as BF16 tensors).
__device__ __forceinline__ float at_bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
// The same for a pair, through one packed conversion.
__device__ __forceinline__ void at_bf16r2(float& a, float& b) {
    unsigned p;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(b), "f"(a));
    a = __uint_as_float(p << 16);
    b = __uint_as_float(p & 0xffff0000u);
}
__device__ __forceinline__ void at_fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// S^T (64 tokens x 8 queries; warp w: tokens 16 w ..) = K (desc a0 | a1: dims 0-31 | 32-63) Q^T (b0 | b1).
__device__ __forceinline__ void at_wg_qk8(float* d, unsigned long long a0, unsigned long long b0,
                                          unsigned long long a1, unsigned long long b1) {
    const int z = 0;
    asm volatile("{\n.reg .pred pf, pt;\nsetp.ne.b32 pf, %8, %8;\nsetp.eq.b32 pt, %8, %8;\n"
                 "wgmma.fence.sync.aligned;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, pf, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %6, %7, pt, 1, 1;\n"
                 "wgmma.commit_group.sync.aligned;\n"
                 "wgmma.wait_group.sync.aligned 0;\n}\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "l"(a0), "l"(b0), "l"(a1), "l"(b1), "r"(z) : "memory");
}
// S (64 rows x 64 tokens; warp w: rows 16 w ..) = Q (registers, mma.m16n8k32 A layout per warp; qa0 |
// qa1: dims 0-31 | 32-63) K^T (desc b0 | b1).
__device__ __forceinline__ void at_wg_qk64(float* d, const unsigned* qa0, const unsigned* qa1,
                                           unsigned long long b0, unsigned long long b1) {
    const int z = 0;
    asm volatile("{\n.reg .pred pf, pt;\nsetp.ne.b32 pf, %42, %42;\nsetp.eq.b32 pt, %42, %42;\n"
                 "wgmma.fence.sync.aligned;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, pf, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %41, pt, 1, 1;\n"
                 "wgmma.commit_group.sync.aligned;\n"
                 "wgmma.wait_group.sync.aligned 0;\n}\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
                   "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
                   "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
                   "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
                 : "r"(qa0[0]), "r"(qa0[1]), "r"(qa0[2]), "r"(qa0[3]), "r"(qa1[0]), "r"(qa1[1]), "r"(qa1[2]), "r"(qa1[3]),
                   "l"(b0), "l"(b1), "r"(z) : "memory");
}
// D += A (16x32 E4M3) B (32x8 E4M3), FP32 accumulate.
__device__ __forceinline__ void at_mma_f8(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// D += A (16x16 FP16) B (16x8 FP16), FP32 accumulate.
__device__ __forceinline__ void at_mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned at_f8x2(float lo, float hi) {
    const __nv_fp8x2_e4m3 v(make_float2(lo, hi));
    return (unsigned)*reinterpret_cast<const unsigned short*>(&v);
}
__device__ __forceinline__ unsigned at_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
// Four floats -> four E4M3 bytes, the first in the low byte.
__device__ __forceinline__ unsigned at_f8x4(float a, float b, float c, float d) {
    return at_f8x2(a, b) | (at_f8x2(c, d) << 16);
}
// O (64 rows x 64 dims; warp w: rows 16 w ..) += P V with both operands in shared memory: P (desc a0 | a1:
// [query row][head x 64 k positions] E4M3) and V (desc b0 | b1: [dim][head x 64 k positions] E4M3), both K-major,
// 128-byte swizzle; a0 / b0 cover k positions 0-31, a1 / b1 32-63.
__device__ __forceinline__ void at_wg_pv8ss(float* d, unsigned long long a0, unsigned long long b0,
                                            unsigned long long a1, unsigned long long b1) {
    const int z = 0;
    asm volatile("{\n.reg .pred pt;\nsetp.eq.b32 pt, %36, %36;\n"
                 "wgmma.fence.sync.aligned;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, pt, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %34, %35, pt, 1, 1;\n"
                 "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "l"(a0), "l"(b0), "l"(a1), "l"(b1), "r"(z) : "memory");
}
// S (64 rows x 64 tokens; warp w: rows 16 w ..) = Q K^T with both operands in shared memory, K-major, 128-byte
// swizzle: Q (desc a0 | a1: dims 0-31 | 32-63, rows r = 8 j + g) and K (desc b0 | b1).
__device__ __forceinline__ void at_wg_qk64ss(float* d, unsigned long long a0, unsigned long long b0,
                                             unsigned long long a1, unsigned long long b1) {
    const int z = 0;
    asm volatile("{\n.reg .pred pf, pt;\nsetp.ne.b32 pf, %36, %36;\nsetp.eq.b32 pt, %36, %36;\n"
                 "wgmma.fence.sync.aligned;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, pf, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %34, %35, pt, 1, 1;\n"
                 "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
                 : "l"(a0), "l"(b0), "l"(a1), "l"(b1), "r"(z) : "memory");
}
// O (64 rows x 64 dims) += P V: P from registers (wgmma A layout per warp, as mma.m16n8k32's A: a0 | a1 for k
// positions 0-31 | 32-63), V^T from shared memory (desc b0 | b1).
__device__ __forceinline__ void at_wg_pv8rs(float* d, const unsigned* a0, const unsigned* a1,
                                            unsigned long long b0, unsigned long long b1) {
    const int z = 0;
    asm volatile("{\n.reg .pred pt;\nsetp.eq.b32 pt, %42, %42;\n"
                 "wgmma.fence.sync.aligned;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, pt, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %41, pt, 1, 1;\n"
                 "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]),
                   "l"(b0), "l"(b1), "r"(z) : "memory");
}
// Two E4M3 bytes (low 16 bits of x) -> FP16 pair, exact.
__device__ __forceinline__ unsigned at_e4m3x2_h2(unsigned short x) {
    unsigned d;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"(x));
    return d;
}

// part[((b * NC + c) * L + j) * 16 + head] = {O[64] unnormalized, m (log2 units), l}.
// Decode steps run at most two CTAs per SM; past the first wave, CTAs claim (request, chunk) items
// from a counter: a static grid of B * NC CTAs left a partly filled last wave (688 CTAs = 2.6
// waves at 16 requests), and a CTA's speed is set by its own bytes in flight, so that wave cost
// a full one.
// One 8-byte global store (st.global.v2: ptxas otherwise may split a float2 store whose halves sit in unpaired registers).
__device__ __forceinline__ void at_st2(float* p, float a, float b) {
    asm volatile("st.global.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory");
}

__device__ int g_attn_items;  // items claimed so far; the combine kernel resets it

// ---- Fused combine -------------------------------------------------------------------------------------------
// In a one-wave launch every CTA is resident, so the CTAs of a request can wait for each other: each stores its
// records, arrives on the request's counter, waits for all n arrivals, then merges rows [i R / n, (i + 1) R / n)
// of the request's R = L x 16 output rows (row r = j * 16 + head) from the records in L2. The last CTA to leave
// clears both counters, so the next launch (graph replay) finds them at zero.
namespace {
constexpr int FM_MAXB = 256;
}
__device__ int g_fm_cnt[2 * FM_MAXB];  // [b]: arrivals; [FM_MAXB + b]: departures


__device__ __forceinline__ void fm_arrive(int b) {
    __syncthreads();  // every thread's record stores come before thread 0's release
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(&g_fm_cnt[b]) : "memory");
}
__device__ __forceinline__ void fm_wait(int b, int n) {
    if (threadIdx.x == 0) {
        int v;
        do {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(&g_fm_cnt[b]) : "memory");
        } while (v < n);
    }
    __syncthreads();
}
__device__ __forceinline__ void fm_depart(int b, int n) {
    if (threadIdx.x == 0 && atomicAdd(&g_fm_cnt[FM_MAXB + b], 1) == n - 1) {  // everyone is past the wait
        g_fm_cnt[b] = 0;
        g_fm_cnt[FM_MAXB + b] = 0;
    }
}
// Warp-level merge of records k0, k0 + S, ... < n of row r (records rec(k) = base + k * stride, 66 floats:
// O[64] unnormalized, m in log2 units, l); lane holds dims 2 lane, 2 lane + 1. Loads go to L2 (.cg).
__device__ __forceinline__ void fm_part(const float* __restrict__ base, size_t stride, int n, int k0, int S, int r,
                                        int lane, float& M, float& Ls, float& a0, float& a1) {
    M = -INFINITY;
    Ls = a0 = a1 = 0.f;
    const float* rp = base + (size_t)r * 66;
    for (int k = k0; k < n; k += 8 * S) {
        float mm[8], ll[8];
        float2 oo[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int kk = k + u * S;
            if (kk < n) {
                const float* p = rp + (size_t)kk * stride;
                mm[u] = __ldcg(p + 64);
                ll[u] = __ldcg(p + 65);
                oo[u] = __ldcg(reinterpret_cast<const float2*>(p) + lane);
            } else {
                mm[u] = -INFINITY;
                ll[u] = 0.f;
                oo[u] = make_float2(0.f, 0.f);
            }
        }
        float mx = mm[0];
        #pragma unroll
        for (int u = 1; u < 8; ++u) mx = fmaxf(mx, mm[u]);
        const float mn = fmaxf(M, mx), f = exp2f(M - mn);
        Ls *= f;
        a0 *= f;
        a1 *= f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float w = exp2f(mm[u] - mn);
            Ls += w * ll[u];
            a0 += w * oo[u].x;
            a1 += w * oo[u].y;
        }
        M = mn;
    }
}
// out[b, j, head, :] = rmsnorm(bf16(a / Ls * v_scale)) * sigmoid(gate) for row r = j * 16 + head; g = the gate pair.
__device__ __forceinline__ void fm_out(float a0, float a1, float Ls, __nv_bfloat162 g, int r, int L, int b, int lane,
                                       float vsc, __nv_bfloat16* __restrict__ out) {
    const int j = r >> 4, head = r & 15;
    const float inv = vsc / Ls;
    a0 = __bfloat162float(__float2bfloat16(a0 * inv));  // the attention output in BF16 (as FA3 returns it)
    a1 = __bfloat162float(__float2bfloat16(a1 * inv));
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
    const float g0 = __bfloat162float(g.x), g1 = __bfloat162float(g.y);
    reinterpret_cast<__nv_bfloat162*>(out + ((size_t)b * L + j) * (NQH * HD) + head * HD)[lane] =
        __floats2bfloat162_rn(a0 * rs / (1.f + __expf(-g0)), a1 * rs / (1.f + __expf(-g1)));
}
__device__ __forceinline__ __nv_bfloat162 fm_gate(const __nv_bfloat16* __restrict__ qkv, int r, int L, int b, int lane) {
    const int j = r >> 4, head = r & 15;
    return reinterpret_cast<const __nv_bfloat162*>(qkv + ((size_t)b * L + j) * ((2 * NQH + 4) * HD) + (NQH + 4) * HD +
                                                   head * HD)[lane];
}
// Rows [r0, r1) of request b from its n records. Eight rows or more: warp per row. Fewer: S = 8 / rows warps
// per row split its records, then merge through shared memory (scr: 8 x 66 floats). Call with the whole CTA.
__device__ __forceinline__ void fm_merge(const float* __restrict__ base, size_t stride, int n, int r0, int r1, int L,
                                         int b, const __nv_bfloat16* __restrict__ qkv, float vsc,
                                         __nv_bfloat16* __restrict__ out, float* scr) {
    const int rows = r1 - r0;
    if (rows <= 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float M, Ls, a0, a1;
    if (rows >= 8) {
        for (int q = warp; q < rows; q += 8) {
            const __nv_bfloat162 g = fm_gate(qkv, r0 + q, L, b, lane);
            fm_part(base, stride, n, 0, 1, r0 + q, lane, M, Ls, a0, a1);
            fm_out(a0, a1, Ls, g, r0 + q, L, b, lane, vsc, out);
        }
        return;
    }
    const int S = 8 / rows, q = warp / S, sidx = warp % S;
    const bool act = q < rows;
    __nv_bfloat162 g = __floats2bfloat162_rn(0.f, 0.f);
    if (act && sidx == 0) g = fm_gate(qkv, r0 + q, L, b, lane);
    if (act) fm_part(base, stride, n, sidx, S, r0 + q, lane, M, Ls, a0, a1);
    if (S > 1) {
        if (act) {
            if (lane == 0) {
                scr[warp * 66 + 64] = M;
                scr[warp * 66 + 65] = Ls;
            }
            scr[warp * 66 + 2 * lane] = a0;
            scr[warp * 66 + 2 * lane + 1] = a1;
        }
        __syncthreads();
        if (act && sidx == 0) {
            float mx = -INFINITY;
            for (int t = 0; t < S; ++t) mx = fmaxf(mx, scr[(warp + t) * 66 + 64]);
            Ls = a0 = a1 = 0.f;
            for (int t = 0; t < S; ++t) {
                const float* e = scr + (warp + t) * 66;
                const float f = exp2f(e[64] - mx);
                Ls += f * e[65];
                a0 += f * e[2 * lane];
                a1 += f * e[2 * lane + 1];
            }
        }
    }
    if (act && sidx == 0) fm_out(a0, a1, Ls, g, r0 + q, L, b, lane, vsc, out);
}

template <bool P1, bool PDLW = false>
__device__ __forceinline__ void attn_item(
        int b, int c, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, bool trigger, bool fuse, __nv_bfloat16* __restrict__ out) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    extern __shared__ __align__(128) unsigned char smem[];
    // NSD stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + D_K;
    unsigned char* Vh = V8 + D_V8;
    unsigned char* Qs = Vh + SMEM_VH;
    unsigned char* Ns = Qs + D_Q;
    int* Pg = reinterpret_cast<int*>(Ns + D_NEW);
    __shared__ float red_m[NWARP][16], red_l[NWARP][16];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // Projection values first, independent of the cache metadata: query rows r = warp, warp + 8 (r = j * 16 + head)
    // and new-token row warp (j, kind, kv head) for warps below 4 L; and the RoPE frequency.
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    __nv_bfloat162 xq0 = __floats2bfloat162_rn(0.f, 0.f), xq1 = xq0, xn = xq0;
    if (!PDLW) {
        if (warp < L * NQH)
            xq0 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + warp / NQH) * row_stride + (warp % NQH) * HD)[lane];
        if (warp + NWARP < L * NQH)
            xq1 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp + NWARP) / NQH) * row_stride +
                                                          ((warp + NWARP) % NQH) * HD)[lane];
        if (warp < 4 * L)
            xn = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp >> 2)) * row_stride +
                                                         (NQH + 2 * ((warp >> 1) & 1) + (warp & 1)) * HD)[lane];
    }
    const float ifq = inv_freq[lane];
    const int seq = seq_lens[b], total = seq + L;
    const int lo = window ? max(0, seq - (window - 1)) : 0;
    const int cs = lo + c * C, ce = min(cs + C, total);
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nq = L * NQH;
    float* const pout = part + (size_t)(b * NC + c) * L * NQH * 66;
    if (cs >= total) {
        if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = tid; i < nq; i += NTHR) {
            pout[i * 66 + 64] = -1e30f;
            pout[i * 66 + 65] = 0.f;
        }
    } else {

    // Page ids of the chunk's positions.
    const int nst = (ce - cs + TS - 1) / TS;
    const int pg0 = cs / psz, npg = (ce - 1) / psz - pg0 + 1;
    for (int i = tid; i < npg; i += NTHR) Pg[i] = ptab[(size_t)b * max_pages + pg0 + i];

    __syncthreads();  // the page ids, for every thread's gathers

    // Gather: thread (token i = tid / 4, part p = tid % 4) copies 32 B of K and 32 B of V.
    auto gather = [&](int s, bool newok) {
        const int i = tid >> 2, p = tid & 3, pos = cs + s * TS + i;
        unsigned char* kd = Ks + (s % NSD) * TS * 128 + i * 128;
        unsigned char* vd = V8 + (s % NSD) * TS * VROW8 + i * VROW8;
        unsigned char* k0 = kd + ((p ^ (i & 7)) << 4);
        unsigned char* k1 = kd + (((4 + p) ^ (i & 7)) << 4);
        if (pos < seq && pos < ce) {
            const long long row = (long long)Pg[pos / psz - pg0] * psz + pos % psz;
            at_cp16(k0, kc + row * 128 + p * 16);
            at_cp16(k1, kc + row * 128 + 64 + p * 16);
            at_cp16(vd + p * 16, vc + row * 128 + p * 16);
            at_cp16(vd + 64 + p * 16, vc + row * 128 + 64 + p * 16);
        } else if (pos >= ce) {
            // Past the chunk: zero, so masked tokens can't carry NaN bytes into P V.
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(k0) = z;
            *reinterpret_cast<uint4*>(k1) = z;
            *reinterpret_cast<uint4*>(vd + p * 16) = z;
            *reinterpret_cast<uint4*>(vd + 64 + p * 16) = z;
        } else if (newok) {
            const unsigned char* nk = Ns + (pos - seq) * 128;
            const unsigned char* nv = Ns + (1 + pos - seq) * 128;
            *reinterpret_cast<uint4*>(k0) = *reinterpret_cast<const uint4*>(nk + p * 16);
            *reinterpret_cast<uint4*>(k1) = *reinterpret_cast<const uint4*>(nk + 64 + p * 16);
            *reinterpret_cast<uint4*>(vd + p * 16) = *reinterpret_cast<const uint4*>(nv + p * 16);
            *reinterpret_cast<uint4*>(vd + 64 + p * 16) = *reinterpret_cast<const uint4*>(nv + 64 + p * 16);
        }
    };
    // The first stages go out now; a new token's rows are placed below, once they exist.
    #pragma unroll 1
    for (int s = 0; s < NSD - 1; ++s) {
        if (s < nst) gather(s, false);
        at_commit();
    }

    if (PDLW) {  // a programmatic dependent of the QKV projection: its output from here on
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (warp < L * NQH)
            xq0 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + warp / NQH) * row_stride + (warp % NQH) * HD)[lane];
        if (warp + NWARP < L * NQH)
            xq1 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp + NWARP) / NQH) * row_stride +
                                                          ((warp + NWARP) % NQH) * HD)[lane];
        if (warp < 4 * L)
            xn = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp >> 2)) * row_stride +
                                                         (NQH + 2 * ((warp >> 1) & 1) + (warp & 1)) * HD)[lane];
    }
    // Queries: per (token j, head) a warp normalizes 64 values (2 per lane), RoPE, E4M3.
    for (int r = warp; r < nq; r += NWARP) {
        const int j = r / NQH, h = r % NQH;
        const __nv_bfloat162 x2 = r == warp ? xq0 : r == warp + NWARP ? xq1 :
            reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * row_stride + h * HD)[lane];
        float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
        x0 *= rs;
        x1 *= rs;
        if (window) {  // the normed pair in BF16, then RoPE
            at_bf16r2(x0, x1);
            float sn, cn;
            sincosf((float)(seq + j) * ifq, &sn, &cn);
            const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
            x0 = y0;
            x1 = y1;
        }
        at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
        // wgmma B layout per KV head: [16-byte chunk of dims][8 queries][16 B] (no swizzle).
        *reinterpret_cast<unsigned short*>(Qs + (r >> 3) * 512 + (lane >> 3) * 128 + (r & 7) * 16 + (lane & 7) * 2) =
            (unsigned short)at_f8x2(x0, x1);
    }
    // New tokens in this chunk: keys (RMSNorm, RoPE) and values as the cache stores them.
    const bool has_new = ce > seq;
    if (has_new) {
        for (int r = warp; r < 2 * L * 2; r += NWARP) {  // (j, kind, kv head)
            const int j = r >> 2, kind = (r >> 1) & 1, h = r & 1;
            const __nv_bfloat162 x2 = r == warp ? xn : reinterpret_cast<const __nv_bfloat162*>(
                qkv + (size_t)(b * L + j) * row_stride + (NQH + 2 * kind + h) * HD)[lane];
            float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
            if (kind == 0) {
                float ss = x0 * x0 + x1 * x1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                x0 *= rs;
                x1 *= rs;
                if (window) {  // the normed pair in BF16, then RoPE
                    at_bf16r2(x0, x1);
                    float sn, cn;
                    sincosf((float)(seq + j) * ifq, &sn, &cn);
                    const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
                    x0 = y0;
                    x1 = y1;
                }
                at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                x0 /= ksc;
                x1 /= ksc;
            } else {
                x0 /= vsc;
                x1 /= vsc;
            }
            const unsigned short e = (unsigned short)at_f8x2(at_bf16r(x0), at_bf16r(x1));  // scaled k / v in BF16
            reinterpret_cast<unsigned short*>(Ns + (kind + j) * 128 + h * HD)[lane] = e;
            const long long row = cache_loc[b * L + j];
            reinterpret_cast<unsigned short*>((kind ? vc : kc) + row * 128 + h * HD)[lane] = e;
        }
    }
    at_fence_async();
    __syncthreads();

    if (has_new) {  // the new token's rows in the first stages
        #pragma unroll 1
        for (int s = 0; s < NSD - 1 && s < nst; ++s) {
            const int pos = cs + s * TS + (tid >> 2);
            if (pos >= seq && pos < ce) gather(s, true);
        }
        at_fence_async();
        __syncthreads();
    }

    // Warp roles: KV head h, token slice sl (16 tokens) of each stage. Scores as S^T = K Q^T (16 tokens
    // x the head group's 8 queries: m16n8k32 with the keys as A, no padded rows); P V as O^T = V^T P^T
    // (four m-tiles of 16 dims x 8 queries; P^T's B fragments by movmatrix.trans). A query's reference
    // max moves only when its max grows past it by 2^8 (P stays well inside FP16): lanes compare their
    // own scores and vote before any cross-lane reduction. Masks only on slices that reach the window
    // start, the step's own token or the chunk end.
    const int h = warp >> 2, sl = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int t0 = sl * 16;
    // The head group's queries as wgmma B (dims 0-31 | 32-63): core matrices 128 B apart along K.
    const unsigned long long qd0 = at_desc(Qs + h * 512, 128, 512, 0), qd1 = at_desc(Qs + h * 512 + 256, 128, 512, 0);
    const int lo_t = window ? seq - window + 1 : 0, hi_t = seq;  // the step's token attends [lo_t, hi_t]
    const int safe_lo = lo_t, safe_hi = min(hi_t, ce - 1);
    float o[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // queries 2 qq and 2 qq + 1
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f, isc = 1.f / sc;
    float th0 = -INFINITY, th1 = -INFINITY;  // raw-score thresholds (m + 8) / sc

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<NSD - 2>();
        at_fence_async();  // this thread's cp.async and new-row writes, for wgmma's reads
        __syncthreads();
        if (s + NSD - 1 < nst) gather(s + NSD - 1, true);
        at_commit();
        // Widen this stage's values to FP16: thread covers 32 bytes (token i, part p).
        {
            const int i = tid >> 2, p = tid & 3;
            const uint4* src = reinterpret_cast<const uint4*>(V8 + (s % NSD) * TS * VROW8 + i * VROW8 + p * 32);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 w = src[half];
                const unsigned ws[4] = {w.x, w.y, w.z, w.w};
                const int byte0 = p * 32 + half * 16;  // within the token's 128 bytes
                const int hh = byte0 / HD, d0 = byte0 % HD;
                uint4 o0, o1;
                o0.x = at_e4m3x2_h2((unsigned short)(ws[0] & 0xffff));
                o0.y = at_e4m3x2_h2((unsigned short)(ws[0] >> 16));
                o0.z = at_e4m3x2_h2((unsigned short)(ws[1] & 0xffff));
                o0.w = at_e4m3x2_h2((unsigned short)(ws[1] >> 16));
                o1.x = at_e4m3x2_h2((unsigned short)(ws[2] & 0xffff));
                o1.y = at_e4m3x2_h2((unsigned short)(ws[2] >> 16));
                o1.z = at_e4m3x2_h2((unsigned short)(ws[3] & 0xffff));
                o1.w = at_e4m3x2_h2((unsigned short)(ws[3] >> 16));
                uint4* dst = reinterpret_cast<uint4*>(Vh + hh * TS * VROWH + i * VROWH + d0 * 2);
                dst[0] = o0;
                dst[1] = o1;
            }
        }
        __syncthreads();

        const unsigned char* kst = Ks + (s % NSD) * TS * 128;
        const int base = cs + s * TS;
        float c4[4];
        at_wg_qk8(c4, at_desc(kst + h * 64, 16, 1024, 1), qd0, at_desc(kst + h * 64 + 32, 16, 1024, 1), qd1);
        if (base + t0 < ce) {
            if (base + t0 < safe_lo || base + t0 + 15 > safe_hi) {
                const int pA = base + t0 + gq, pB = pA + 8;
                if (!(pA >= lo_t && pA <= hi_t && pA < ce)) c4[0] = c4[1] = -INFINITY;
                if (!(pB >= lo_t && pB <= hi_t && pB < ce)) c4[2] = c4[3] = -INFINITY;
            }
            const float mq0 = fmaxf(c4[0], c4[2]), mq1 = fmaxf(c4[1], c4[3]);
            if (__any_sync(0xffffffffu, mq0 > th0 || mq1 > th1)) {
                float r0 = mq0, r1 = mq1;
                #pragma unroll
                for (int x = 4; x < 32; x <<= 1) {
                    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, x));
                    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, x));
                }
                const float n0 = fmaxf(m0, r0 * sc), n1 = fmaxf(m1, r1 * sc);
                const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
                m0 = n0;
                m1 = n1;
                th0 = (m0 + 8.f) * isc;
                th1 = (m1 + 8.f) * isc;
                l0 *= a0;
                l1 *= a1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    o[n][0] *= a0;
                    o[n][1] *= a1;
                    o[n][2] *= a0;
                    o[n][3] *= a1;
                }
            }
            const float p0 = exp2f(fmaf(c4[0], sc, -m0)), p1 = exp2f(fmaf(c4[1], sc, -m1));
            const float p2 = exp2f(fmaf(c4[2], sc, -m0)), p3 = exp2f(fmaf(c4[3], sc, -m1));
            l0 += p0 + p2;
            l1 += p1 + p3;
            const unsigned pb0 = at_movt(at_h2(p0, p1)), pb1 = at_movt(at_h2(p2, p3));
            const unsigned char* vh = Vh + h * TS * VROWH + t0 * VROWH;
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                unsigned va[4];
                const int mtx = lane >> 3;
                at_ldsm4t(va, vh + ((mtx >> 1) * 8 + (lane & 7)) * VROWH + (mt * 16 + (mtx & 1) * 8) * 2);
                at_mma_f16(o[mt], va, pb0, pb1);
            }
        }
    }

    // The combine kernel (programmatic dependent launch) may start launching while this epilogue runs.
    if (trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // A query's sums are spread over the 8 lanes of its qq; then the token slices of the same head merge.
    #pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    __syncthreads();
    float* ob = reinterpret_cast<float*>(smem);  // [warp][8 queries][64] reusing the K stages
    if (gq == 0) {
        red_m[warp][2 * qq] = m0;
        red_m[warp][2 * qq + 1] = m1;
        red_l[warp][2 * qq] = l0;
        red_l[warp][2 * qq + 1] = l1;
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq] = o[n][0];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq] = o[n][1];
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq + 8] = o[n][2];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq + 8] = o[n][3];
    }
    __syncthreads();
    // Output rows (head group hh, query g); thread per (row, 8 dims).
    if (tid < 2 * 8 * 8) {
        const int d8 = tid & 7, g = (tid >> 3) & 7, hh = tid >> 6;
        float M = -1e30f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) M = fmaxf(M, red_m[hh * 4 + s2][g]);
        float lsum = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const int w = hh * 4 + s2;
            const float f = exp2f(red_m[w][g] - M);
            lsum += red_l[w][g] * f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += ob[(w * 8 + g) * HD + d8 * 8 + k] * f;
        }
        float* dst = pout + (hh * 8 + g) * 66;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[d8 * 8 + k] = acc[k];
        if (d8 == 0) {
            dst[64] = M;
            dst[65] = lsum;
        }
    }
    }  // chunk not empty
    if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");  // (empty chunks: before a merge reads the gates)
    if (fuse) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        fm_arrive(b);
        const int n_eff = min(NC, (total - lo + C - 1) / C);
        fm_wait(b, NC);
        fm_merge(part + (size_t)b * NC * L * NQH * 66, (size_t)L * NQH * 66, n_eff, c * (L * NQH) / NC,
                 (c + 1) * (L * NQH) / NC, L, b, qkv, vsc, out, reinterpret_cast<float*>(Ks));
        fm_depart(b, NC);
    }
}

template <bool P1>
__global__ void __launch_bounds__(NTHR, 2) attn_kernel(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, int fuse, __nv_bfloat16* __restrict__ out) {
    // The first item is the CTA's own index; only a launch with more items than CTAs claims the rest
    // (a single-wave launch pays nothing for the counter). fuse: one wave, the CTAs merge (no combine kernel).
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_item<P1>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages, psz, L,
                  window, inv_freq, C, NC, sm_scale_qk, part, items <= (int)gridDim.x, fuse != 0, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();  // shared memory is reused by the next item
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();  // all have read it before thread 0 claims the next
        if (item >= items) break;
    }
}

// ---- Verify blocks (eight block tokens) ------------------------------------------------------------
// attn_vitem: one (request, chunk) item, both KV heads, 8 warps. Warp (h = warp & 1, mt = warp >> 1)
// owns score rows 16 mt .. 16 mt + 15 of KV head h (block tokens 2 mt and 2 mt + 1) over each whole
// 64-token stage: scores for all 64 tokens, one online-softmax update, P V. A row's reference max
// moves only when the row's max grows by more than 2^8 (P stays well inside FP16), so most stages
// skip the rescale; masks apply only to stages that reach a row's window start, causal limit or the
// chunk end. Stage s + 1's values are widened to FP16 (and its new-token keys placed) while stage s's
// math runs, into the other of two buffers: one barrier per stage. Page ids are loaded a stage
// before their gathers, straight from the page table.
namespace {
constexpr int VS = 4;                                       // ring stages (K and E4M3 V rows)
constexpr int VR_K = VS * TS * 128;                         // 32,768
constexpr int VR_V8 = VS * TS * VROW8;                      // 32,768
constexpr int VR_VT = 2 * TS * 128;                         // 16,384: [buffer] transposed E4M3 values
constexpr int VR_Q = MAXL * NQH * HD;                       // 8,192
constexpr int VR_NEW = 2 * MAXL * 128;                      // 2,048
constexpr int VR_PT = TS * 128;                             // 8,192: P tile [query row][head x 64] E4M3
constexpr int SMEM_VER = VR_K + VR_V8 + VR_VT + VR_Q + VR_NEW + VR_PT;
static_assert(NWARP * 16 * 72 * 4 <= VR_K + VR_V8, "verify record staging fits the K and V stages");
}

__device__ __forceinline__ float at_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool P1, bool PDLW = false>
__device__ __forceinline__ void attn_vitem(
        int b, int c, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, bool trigger, bool fuse, __nv_bfloat16* __restrict__ out) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    constexpr int L = MAXL;
    extern __shared__ __align__(128) unsigned char smem[];
    // VS stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + VR_K;            // VS stages of 64 V rows, 128 B each, chunks swizzled as K's
    unsigned char* Vt = V8 + VR_V8;           // 2 buffers: a stage's values transposed for P V (see vtrans)
    unsigned char* Qs = Vt + VR_VT;           // [j][head][64] E4M3
    unsigned char* Ns = Qs + VR_Q;            // [kind][j][2 heads x 64] E4M3
    unsigned char* Pt = Ns + VR_NEW;          // P tile (1024-byte aligned): warpgroup h's P at head h's 64 bytes

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // This warp's block token (j = warp): projection row, RoPE frequency, new cache row, loaded first.
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    uint4 xw[5];  // rows 4 g + lane / 8 of this warp's block token, dims 8 (lane % 8) ..
    if (!PDLW) {
        const uint4* src = reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + warp) * row_stride);
        #pragma unroll
        for (int g = 0; g < 5; ++g) xw[g] = src[(4 * g + (lane >> 3)) * 8 + (lane & 7)];
    }
    const float ifq = inv_freq[lane];
    const long long new_row = cache_loc[b * L + warp];
    const int seq = seq_lens[b], total = seq + L;
    const int lo = window ? max(0, seq - (window - 1)) : 0;
    // The last chunk takes the remainder (the host trims one chunk per request when that one would
    // spill the launch into a second, nearly empty wave: a 2055-token verify window over 128-token chunks).
    const int cs = lo + c * C, ce = c == NC - 1 ? total : min(cs + C, total);
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    float* const pout = part + (size_t)(b * NC + c) * L * NQH * 66;
    if (fuse && tid < L * NQH / NC + 1) {  // this CTA's output rows: their gates into L2 now
        const int r = c * (L * NQH) / NC + tid;
        if (r < (c + 1) * (L * NQH) / NC)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + ((size_t)b * L + (r >> 4)) * ((2 * NQH + 4) * HD) +
                                                            (NQH + 4) * HD + (r & 15) * HD));
    }
    if (cs >= total) {
        if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");  // (no global write before it: part may alias QKV's buffers)
        for (int i = tid; i < L * NQH; i += NTHR) {
            pout[i * 66 + 64] = -1e30f;
            pout[i * 66 + 65] = 0.f;
        }
    } else {
    const int nst = (ce - cs + TS - 1) / TS;
    // Gather role: tokens gi and gi + 32 of the stage, 16-byte chunk gp of their K and V rows (a warp instruction
    // covers four whole 128-byte rows). Page ids: the first VS - 1 stages' from the page table now, later stages'
    // through the shared ring Pr (ids_async: threads 0..63, cached positions only, by cp.async in the commit group
    // of the stage 2 VS - 3 before theirs, so they have landed when their gather goes out).
    const int gi = tid >> 3, gp = tid & 7;
    const int* pt = ptab + (size_t)b * max_pages;
    int* Pr = reinterpret_cast<int*>(Pt);  // PR slots of 64 ids (the P tile area is unused)
    auto page_of = [&](int s, int u) -> int {
        const int pos = cs + s * TS + gi + 32 * u;
        return (s < nst && pos < seq && pos < ce) ? pt[pos / psz] : -1;
    };
    auto ids_async = [&](int s) {
        const int pos = cs + s * TS + tid;
        if (tid < TS && s < nst && pos < seq && pos < ce) at_cp4(Pr + (s & (PR - 1)) * TS + tid, pt + pos / psz);
    };
    // Stage s's rows into ring slot s % VS: cache rows by async copies (chunk c at c ^ (t & 7) in both the K and
    // the V row); a new token's rows from Ns once those exist (newok; place_new covers the first stages); past the
    // chunk end, zero values (P is 0 there, but the transposed tile must not carry NaN bytes into P V).
    auto gather_tok = [&](int s, int i, int pg, bool newok) {
        const int pos = cs + s * TS + i, c = gp;
        if (s >= nst) return;
        unsigned char* kd = Ks + (s % VS) * TS * 128 + i * 128 + ((c ^ (i & 7)) << 4);
        unsigned char* vd = V8 + (s % VS) * TS * VROW8 + i * VROW8 + ((c ^ (i & 7)) << 4);
        if (pos < seq && pos < ce) {
            const long long row = (long long)pg * psz + pos % psz;
            at_cp16(kd, kc + row * 128 + c * 16);
            at_cp16(vd, vc + row * 128 + c * 16);
        } else {
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            if (pos < ce) {
                if (!newok) return;
                v0 = *reinterpret_cast<const uint4*>(Ns + (L + pos - seq) * 128 + c * 16);
                *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(Ns + (pos - seq) * 128 + c * 16);
            }
            *reinterpret_cast<uint4*>(vd) = v0;
        }
    };
    auto gather = [&](int s, int pg, int pg1, bool newok) {
        gather_tok(s, gi, pg, newok);
        gather_tok(s, gi + 32, pg1, newok);
    };
    auto place_new = [&](int s) {  // a new token's rows (only), for stages gathered before Ns existed
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int pos = cs + s * TS + gi + 32 * u;
            if (s < nst && pos >= seq && pos < ce) gather_tok(s, gi + 32 * u, -1, true);
        }
    };
    // Stage s's values transposed for P V: Vt buffer s & 1 = [dim][head x 64 k positions] E4M3, 128-byte
    // swizzle (chunk ^ (dim & 7)); k position 16 hg + 4 q + i holds key 16 hg + 8 (i >> 1) + 2 q + (i & 1),
    // the order of the score registers. Warp w: two ldmatrix.x4.trans tiles of 16 keys x 32 dims, each
    // giving a lane 2 keys x 2 dims per matrix, regrouped into four 4-key words by byte permutes.
    auto vtrans = [&](int s) {
        const unsigned char* vsrc = V8 + (s % VS) * TS * VROW8;
        unsigned char* vt = Vt + (s & 1) * TS * 128;
        const int tg = lane >> 2, tq = lane & 3, mi = lane >> 3, mr = lane & 7;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int task = warp * 2 + u, hh = task >> 3, hg = (task >> 1) & 3, dgp = task & 1;
            const int key = 16 * hg + 8 * (mi & 1) + mr;
            const int chunk = 4 * hh + 2 * dgp + (mi >> 1);
            unsigned m[4];
            at_ldsm4t(m, vsrc + key * VROW8 + ((chunk ^ (key & 7)) << 4));
            const int oc = 4 * hh + hg, d0 = 32 * dgp + 2 * tg, d2 = d0 + 16;
            *reinterpret_cast<unsigned*>(vt + d0 * 128 + ((oc ^ (d0 & 7)) << 4) + 4 * tq) = at_prmt(m[0], m[1], 0x6420u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1) * 128 + ((oc ^ ((d0 + 1) & 7)) << 4) + 4 * tq) = at_prmt(m[0], m[1], 0x7531u);
            *reinterpret_cast<unsigned*>(vt + d2 * 128 + ((oc ^ (d2 & 7)) << 4) + 4 * tq) = at_prmt(m[2], m[3], 0x6420u);
            *reinterpret_cast<unsigned*>(vt + (d2 + 1) * 128 + ((oc ^ ((d2 + 1) & 7)) << 4) + 4 * tq) = at_prmt(m[2], m[3], 0x7531u);
        }
    };

    // The first VS - 1 stages' gathers go out before the queries are normalized (new-token rows are placed when
    // their stage is widened); prologue group k carries the ring's ids of stage VS - 1 + k.
    {
        int pgs[VS - 1], pgsb[VS - 1];
        #pragma unroll
        for (int s = 0; s < VS - 1; ++s) {
            pgs[s] = page_of(s, 0);
            pgsb[s] = page_of(s, 1);
        }
        #pragma unroll
        for (int s = 0; s < VS - 1; ++s) {
            gather(s, pgs[s], pgsb[s], false);
            if (s < VS - 2) ids_async(VS - 1 + s);
            at_commit();
        }
    }

    if (PDLW) {  // a programmatic dependent of the QKV projection: its output from here on
        asm volatile("griddepcontrol.wait;" ::: "memory");
        const uint4* src = reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + warp) * row_stride);
        #pragma unroll
        for (int g = 0; g < 5; ++g) xw[g] = src[(4 * g + (lane >> 3)) * 8 + (lane & 7)];
    }
    // Warp w normalizes block token j = w: its 16 queries (RMSNorm, RoPE, E4M3), and its keys and
    // values as the cache stores them (one sin / cos per lane serves all of them).
    const bool has_new = ce > seq;
    {
        // Warp w normalizes block token j = w, 4 rows per pass: lanes 8 m .. 8 m + 7 hold dims 8 (lane % 8) .. of row
        // 4 g + m (one 16-byte load each): 16 queries (RMSNorm, RoPE, E4M3), 2 keys, 2 values as the cache stores them.
        const int j = warp, sub = lane >> 3, l8 = lane & 7;
        float cs4[4], sn4[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            cs4[p] = 1.f;
            sn4[p] = 0.f;
            if (window) sincosf((float)(seq + j) * inv_freq[4 * l8 + p], &sn4[p], &cs4[p]);
        }
        #pragma unroll
        for (int g = 0; g < 5; ++g) {
            if (g == 4 && !has_new) break;
            const int r = 4 * g + sub;
            const uint4 w = xw[g];
            const unsigned ww[4] = {w.x, w.y, w.z, w.w};
            float x[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[2 * i] = __uint_as_float(ww[i] << 16);
                x[2 * i + 1] = __uint_as_float(ww[i] & 0xffff0000u);
            }
            float ss = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            if (r < NQH + 2) {  // queries and keys: RMSNorm, RoPE
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float x0 = x[2 * p] * rs, x1 = x[2 * p + 1] * rs;
                    if (window) {  // the normed pair in BF16, then RoPE
                        at_bf16r2(x0, x1);
                        const float y0 = x0 * cs4[p] - x1 * sn4[p], y1 = x0 * sn4[p] + x1 * cs4[p];
                        x0 = y0;
                        x1 = y1;
                    }
                    at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                    x[2 * p] = x0;
                    x[2 * p + 1] = x1;
                }
            }
            if (r < NQH) {  // the queries as wgmma A (K-tile-like): row 8 j + g, head group r / 8 at bytes 64 (r / 8) ..
                const int qrow = 8 * j + (r & 7), qc = 4 * (r >> 3) + (l8 >> 1);
                *reinterpret_cast<uint2*>(Qs + qrow * 128 + ((qc ^ (qrow & 7)) << 4) + 8 * (l8 & 1)) =
                    make_uint2(at_f8x4(x[0], x[1], x[2], x[3]), at_f8x4(x[4], x[5], x[6], x[7]));
            } else {
                const int kind = (r - NQH) >> 1, hh = (r - NQH) & 1;
                const float dv = kind ? vsc : ksc;
                float e[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) e[i] = at_bf16r(x[i] / dv);
                const uint2 ev = make_uint2(at_f8x4(e[0], e[1], e[2], e[3]), at_f8x4(e[4], e[5], e[6], e[7]));
                *reinterpret_cast<uint2*>(Ns + (kind * L + j) * 128 + hh * HD + 8 * l8) = ev;
                *reinterpret_cast<uint2*>((kind ? vc : kc) + new_row * 128 + hh * HD + 8 * l8) = ev;
            }
        }
    }

    const int h = warp >> 2, mt = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int j0 = 2 * mt, j1 = j0 + 1;
    const int hi0 = seq + j0, hi1 = seq + j1;
    const int lo0 = window ? hi0 - window + 1 : 0, lo1 = window ? hi1 - window + 1 : 0;
    // Tokens in [safe_lo, safe_hi] need no mask for either of the warp's rows.
    const int safe_lo = lo1, safe_hi = min(hi0, ce - 1);
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f;

    at_wait<VS - 2>();  // stage 0
    at_fence_async();
    __syncthreads();    // everyone's copies of stage 0; the queries and new rows
    if (has_new) {      // the first stages' new-token rows: their gathers went out before Ns existed
        #pragma unroll
        for (int s = 0; s < VS - 1; ++s) place_new(s);
        at_fence_async();
        __syncthreads();
    }
    vtrans(0);
    const unsigned long long qd0 = at_desc(Qs + h * 64, 16, 1024, 1), qd1 = at_desc(Qs + h * 64 + 32, 16, 1024, 1);
    const unsigned long long kd0 = at_desc(Ks + h * 64, 16, 1024, 1), vd0 = at_desc(Vt + h * 64, 16, 1024, 1);

    float o[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<VS - 3>();  // stage s + 1 (this thread's copies)
        at_fence_async();   // this thread's cp.async and new-key writes, for wgmma's reads
        __syncthreads();    // everyone's; stage s's FP16 values; stage s - 1's readers are done
        {
            const int* sl = Pr + ((s + VS - 1) & (PR - 1)) * TS;  // landed with stage s + 1 (waited above)
            gather(s + VS - 1, sl[gi], sl[gi + 32], true);
        }
        ids_async(s + 2 * VS - 3);
        at_commit();
        if (s + 1 < nst) vtrans(s + 1);

        const unsigned long long kds = kd0 + (unsigned long long)((s % VS) * (TS * 128 >> 4));  // K slot, head h
        const unsigned long long vds = vd0 + (unsigned long long)((s & 1) * (TS * 128 >> 4));   // V^T buffer, head h
        const int base = cs + s * TS;
        float sv[8][4];
        at_wg_qk64ss(&sv[0][0], qd0, kds, qd1, kds + 2);
        if (base < safe_lo || base + TS - 1 > safe_hi) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int pos = base + nt * 8 + qq * 2 + e;
                    if (!(pos >= lo0 && pos <= hi0 && pos < ce)) sv[nt][e] = -INFINITY;
                    if (!(pos >= lo1 && pos <= hi1 && pos < ce)) sv[nt][2 + e] = -INFINITY;
                }
        }
        float mx0 = sv[0][0], mx1 = sv[0][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mx0 = fmaxf(mx0, fmaxf(sv[nt][0], sv[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(sv[nt][2], sv[nt][3]));
        }
        // A row's max crosses the lazy-rescale threshold iff one of its lanes' does: the quad reduction only then.
        if (__any_sync(0xffffffffu, mx0 * sc > m0 + 8.f || mx1 * sc > m1 + 8.f)) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float nm0 = fmaxf(m0, mx0 * sc), nm1 = fmaxf(m1, mx1 * sc);
            const float a0 = at_ex2(m0 - nm0), a1 = at_ex2(m1 - nm1);
            m0 = nm0;
            m1 = nm1;
            l0 *= a0;
            l1 *= a1;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                o[n][0] *= a0;
                o[n][1] *= a0;
                o[n][2] *= a1;
                o[n][3] *= a1;
            }
        }
        // P rounded to E4M3 (as FA3's FP8 path rounds it), packed straight from the score registers: k-step t takes
        // n-tiles 4 t .. 4 t + 3, in the key order vtrans gave the values; then stored to the P tile.
        unsigned pa[2][4];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float p[4][4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                p[u][0] = at_ex2(fmaf(sv[4 * t + u][0], sc, -m0));
                p[u][1] = at_ex2(fmaf(sv[4 * t + u][1], sc, -m0));
                p[u][2] = at_ex2(fmaf(sv[4 * t + u][2], sc, -m1));
                p[u][3] = at_ex2(fmaf(sv[4 * t + u][3], sc, -m1));
                l0 += p[u][0] + p[u][1];
                l1 += p[u][2] + p[u][3];
            }
            pa[t][0] = at_f8x4(p[0][0], p[0][1], p[1][0], p[1][1]);
            pa[t][1] = at_f8x4(p[0][2], p[0][3], p[1][2], p[1][3]);
            pa[t][2] = at_f8x4(p[2][0], p[2][1], p[3][0], p[3][1]);
            pa[t][3] = at_f8x4(p[2][2], p[2][3], p[3][2], p[3][3]);
        }
        // P V with P from the registers: word (t, w) holds row gq (+ 8 for odd w), k positions 32 t + 16 (w >> 1) +
        // 4 q .., wgmma's A layout (one register-sourced wgmma per stage: Q K^T reads both operands from shared memory).
        at_wg_pv8rs(&o[0][0], pa[0], pa[1], vds, vds + 2);
    }

    // The combine kernel (programmatic dependent launch) may start launching while this epilogue runs.
    if (trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    // The warp's 16 record rows (block token j0 | j1, head group h, query gq) through shared memory (rows padded to 72
    // floats: the pair stores hit 32 banks), then out one 256-byte row per store instruction.
    at_wait<0>();
    __syncthreads();  // every warp is past its last stage (K / V stage reads, wgmma) and every async copy has landed
    constexpr int OBS = 72;
    float* ob = reinterpret_cast<float*>(Ks) + warp * 16 * OBS;  // 8 x 4,608 bytes over the K and V stages
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        *reinterpret_cast<float2*>(ob + gq * OBS + n * 8 + qq * 2) = make_float2(o[n][0], o[n][1]);
        *reinterpret_cast<float2*>(ob + (8 + gq) * OBS + n * 8 + qq * 2) = make_float2(o[n][2], o[n][3]);
    }
    __syncwarp();
    float* d0 = pout + (j0 * NQH + h * 8) * 66;  // 8 consecutive record rows each
    float* d1 = pout + (j1 * NQH + h * 8) * 66;
    #pragma unroll
    for (int r = 0; r < 16; ++r)
        *reinterpret_cast<float2*>((r < 8 ? d0 + r * 66 : d1 + (r - 8) * 66) + 2 * lane) =
            *reinterpret_cast<const float2*>(ob + r * OBS + 2 * lane);
    if (qq == 0) {
        *reinterpret_cast<float2*>(d0 + gq * 66 + 64) = make_float2(m0, l0);
        *reinterpret_cast<float2*>(d1 + gq * 66 + 64) = make_float2(m1, l1);
    }
    }  // chunk not empty
    if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");  // (empty chunks: before the merge reads the gates)
    if (fuse) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        fm_arrive(b);
        const int n_eff = min(NC, (total - lo + C - 1) / C);
        fm_wait(b, NC);
        fm_merge(part + (size_t)b * NC * L * NQH * 66, (size_t)L * NQH * 66, n_eff, c * (L * NQH) / NC,
                 (c + 1) * (L * NQH) / NC, L, b, qkv, vsc, out, reinterpret_cast<float*>(Ks));
        fm_depart(b, NC);
    }
}

template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_vkernel(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, int fuse, __nv_bfloat16* __restrict__ out) {
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_vitem<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages, psz,
                   window, inv_freq, C, NC, sm_scale_qk, part, items <= (int)gridDim.x, fuse != 0, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();  // shared memory is reused by the next item
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();  // all have read it before thread 0 claims the next
        if (item >= items) break;
    }
}

// out[b, j, head, :] = rmsnorm(sum_c w_c O_c / sum_c w_c l_c * v_scale) * sigmoid(gate), one block per
// (b, j, head): threads split the chunks for the max, then thread (dim d, group g) sums dim d over
// every 4th chunk and the groups add up in shared memory.
__global__ void __launch_bounds__(256) attn_combine_kernel(
        const float* __restrict__ part, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const float* __restrict__ vscale_p, int L, int window, int C, int NC, __nv_bfloat16* __restrict__ out) {
    __shared__ float fw[MAXC_COMBINE];
    __shared__ float red[8], acc_s[4][HD], ls_s[4];
    const int head = blockIdx.x % NQH, bj = blockIdx.x / NQH, b = bj / L, j = bj % L;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    asm volatile("griddepcontrol.wait;" ::: "memory");  // launched early (PDL): the partials are ready past this
    if (blockIdx.x == 0 && tid == 0) g_attn_items = 0;  // for the next step's attn_kernel
    const int seq = seq_lens[b], total = seq + L;
    const int lo = window ? max(0, seq - (window - 1)) : 0;
    const int nc = min(NC, (total - lo + C - 1) / C);
    const size_t cstride = (size_t)L * NQH * 66;
    const float* base = part + ((size_t)b * NC * L + j) * NQH * 66 + head * 66;
    float mx = -1e30f;
    for (int c = tid; c < nc; c += 256) {
        const float m = base[c * cstride + 64];
        fw[c] = m;
        mx = fmaxf(mx, m);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    float M = red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
    for (int c = tid; c < nc; c += 256) fw[c] = exp2f(fw[c] - M);
    __syncthreads();
    const int d = tid & 63, g = tid >> 6;
    float acc = 0.f, ls = 0.f;
    for (int c = g; c < nc; c += 4) {
        const float f = fw[c];
        acc += base[c * cstride + d] * f;
        if (d == 0) ls += base[c * cstride + 65] * f;
    }
    acc_s[g][d] = acc;
    if (d == 0) ls_s[g] = ls;
    __syncthreads();
    if (tid < HD) {
        const float lsum = ls_s[0] + ls_s[1] + ls_s[2] + ls_s[3];
        // The attention output in BF16 (as FA3 returns it), then normalized in FP32 from those values.
        const float a = __bfloat162float(__float2bfloat16(
            (acc_s[0][tid] + acc_s[1][tid] + acc_s[2][tid] + acc_s[3][tid]) * (vscale_p[0] / lsum)));
        float ss = a * a;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[warp] = ss;
        asm volatile("bar.sync 1, 64;" ::: "memory");
        const float rs = rsqrtf((red[0] + red[1]) * (1.f / HD) + 1e-5f);
        const int row_stride = (2 * NQH + 4) * HD;
        const float gl = __bfloat162float(qkv[(size_t)(b * L + j) * row_stride + (NQH + 4) * HD + head * HD + tid]);
        out[(size_t)(b * L + j) * NQH * HD + head * HD + tid] = __float2bfloat16(a * rs / (1.f + __expf(-gl)));
    }
}

// As attn_combine_kernel with 16 chunk groups: for launches of at most one block per SM.
// out[b, j, head, :] = rmsnorm(sum_c w_c O_c / sum_c w_c l_c * v_scale) * sigmoid(gate), one block per
// (b, j, head): threads split the chunks for the max, then thread (dim d, group g) sums dim d over
// every 16th chunk and the groups add up in shared memory (16 groups: a decode step's full layer has
// ~250 chunks per request, and the sums are bound by load latency).
__global__ void __launch_bounds__(1024) attn_combine_w_kernel(
        const float* __restrict__ part, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const float* __restrict__ vscale_p, int L, int window, int C, int NC, __nv_bfloat16* __restrict__ out) {
    __shared__ float fw[MAXC_COMBINE];
    __shared__ float red[32], acc_s[16][HD], ls_s[16];
    const int head = blockIdx.x % NQH, bj = blockIdx.x / NQH, b = bj / L, j = bj % L;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    asm volatile("griddepcontrol.wait;" ::: "memory");  // launched early (PDL): the partials are ready past this
    if (blockIdx.x == 0 && tid == 0) g_attn_items = 0;  // for the next step's attn_kernel
    const int seq = seq_lens[b], total = seq + L;
    const int lo = window ? max(0, seq - (window - 1)) : 0;
    const int nc = min(NC, (total - lo + C - 1) / C);
    const size_t cstride = (size_t)L * NQH * 66;
    const float* base = part + ((size_t)b * NC * L + j) * NQH * 66 + head * 66;
    float mx = -1e30f;
    for (int c = tid; c < nc; c += 1024) {
        const float m = base[c * cstride + 64];
        fw[c] = m;
        mx = fmaxf(mx, m);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    float M = red[0];
    #pragma unroll
    for (int w = 1; w < 32; ++w) M = fmaxf(M, red[w]);
    for (int c = tid; c < nc; c += 1024) fw[c] = exp2f(fw[c] - M);
    __syncthreads();
    const int d = tid & 63, g = tid >> 6;
    float acc = 0.f, ls = 0.f;
    for (int c = g; c < nc; c += 16) {
        const float f = fw[c];
        acc += base[c * cstride + d] * f;
        if (d == 0) ls += base[c * cstride + 65] * f;
    }
    acc_s[g][d] = acc;
    if (d == 0) ls_s[g] = ls;
    __syncthreads();
    if (tid < HD) {
        float lsum = 0.f, asum = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            lsum += ls_s[k];
            asum += acc_s[k][tid];
        }
        // The attention output in BF16 (as FA3 returns it), then normalized in FP32 from those values.
        const float a = __bfloat162float(__float2bfloat16(asum * (vscale_p[0] / lsum)));
        float ss = a * a;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[warp] = ss;
        asm volatile("bar.sync 1, 64;" ::: "memory");
        const float rs = rsqrtf((red[0] + red[1]) * (1.f / HD) + 1e-5f);
        const int row_stride = (2 * NQH + 4) * HD;
        const float gl = __bfloat162float(qkv[(size_t)(b * L + j) * row_stride + (NQH + 4) * HD + head * HD + tid]);
        out[(size_t)(b * L + j) * NQH * HD + head * HD + tid] = __float2bfloat16(a * rs / (1.f + __expf(-gl)));
    }
}

// One request segment [cs, ce) of a decode step (stream-K): attn_item's pipeline and math with the
// page ids loaded a stage ahead from the page table; one record per head at pout.
template <bool P1, bool PDLW = false>
__device__ __forceinline__ void attn_dseg(
        int b, int cs, int ce, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ pout, float (*red_m)[16], float (*red_l)[16]) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    constexpr int L = 1;
    extern __shared__ __align__(128) unsigned char smem[];
    // NSD stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + D_K;
    unsigned char* Vh = V8 + D_V8;
    unsigned char* Qs = Vh + SMEM_VH;
    unsigned char* Ns = Qs + D_Q;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int seq = seq_lens[b];
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nq = L * NQH;
    const int nst = (ce - cs + TS - 1) / TS;
    // Gather role: tokens gi and gi + 32 of the stage, 16-byte chunk gp of their K and V rows (a warp instruction
    // covers four whole 128-byte rows); page ids a stage ahead of their gathers.
    const int gi = tid >> 3, gp = tid & 7;
    const int* pt = ptab + (size_t)b * max_pages;
    auto page_of = [&](int s, int u) -> int {
        const int pos = cs + s * TS + gi + 32 * u;
        return (s < nst && pos < seq && pos < ce) ? pt[pos / psz] : -1;
    };
    int pgs[NSD], pgs1[NSD];
    #pragma unroll
    for (int s = 0; s < NSD; ++s) {
        pgs[s] = page_of(s, 0);
        pgs1[s] = page_of(s, 1);
    }

    // Gather: token i's chunk gp of K (at chunk gp ^ (i & 7) of its row: wgmma's 128-byte swizzle) and of V; a new
    // token's rows only once Ns holds them (newok).
    auto gather_tok = [&](int s, int i, int pg, bool newok) {
        const int pos = cs + s * TS + i, c = gp;
        unsigned char* kd = Ks + (s % NSD) * TS * 128 + i * 128 + ((c ^ (i & 7)) << 4);
        unsigned char* vd = V8 + (s % NSD) * TS * VROW8 + i * VROW8 + c * 16;
        if (pos < seq && pos < ce) {
            const long long row = (long long)pg * psz + pos % psz;
            at_cp16(kd, kc + row * 128 + c * 16);
            at_cp16(vd, vc + row * 128 + c * 16);
        } else if (pos >= ce) {
            // Past the chunk: zero, so masked tokens can't carry NaN bytes into P V.
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(kd) = z;
            *reinterpret_cast<uint4*>(vd) = z;
        } else if (newok) {
            const unsigned char* nk = Ns + (pos - seq) * 128;
            const unsigned char* nv = Ns + (1 + pos - seq) * 128;
            *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(nk + c * 16);
            *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<const uint4*>(nv + c * 16);
        }
    };
    auto gather = [&](int s, int pg, int pg1, bool newok) {
        gather_tok(s, gi, pg, newok);
        gather_tok(s, gi + 32, pg1, newok);
    };
    if (PDLW) {  // the cached rows of the first stages go out before the wait; the new token's rows are placed below
        #pragma unroll
        for (int s = 0; s < NSD - 1; ++s) {
            if (s < nst) gather(s, pgs[s], pgs1[s], false);
            at_commit();
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");  // a programmatic dependent of the QKV projection: its output from here on
    }
    // Queries: per (token j, head) a warp normalizes 64 values (2 per lane), RoPE, E4M3.
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    for (int r = warp; r < nq; r += NWARP) {
        const int j = r / NQH, h = r % NQH;
        const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * row_stride + h * HD)[lane];
        float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
        x0 *= rs;
        x1 *= rs;
        if (window) {  // the normed pair in BF16, then RoPE
            at_bf16r2(x0, x1);
            float sn, cn;
            sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
            const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
            x0 = y0;
            x1 = y1;
        }
        at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
        // wgmma B layout per KV head: [16-byte chunk of dims][8 queries][16 B] (no swizzle).
        *reinterpret_cast<unsigned short*>(Qs + (r >> 3) * 512 + (lane >> 3) * 128 + (r & 7) * 16 + (lane & 7) * 2) =
            (unsigned short)at_f8x2(x0, x1);
    }
    // New tokens in this chunk: keys (RMSNorm, RoPE) and values as the cache stores them.
    const bool has_new = ce > seq;
    if (has_new) {
        for (int r = warp; r < 2 * L * 2; r += NWARP) {  // (j, kind, kv head)
            const int j = r >> 2, kind = (r >> 1) & 1, h = r & 1;
            const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162*>(
                qkv + (size_t)(b * L + j) * row_stride + (NQH + 2 * kind + h) * HD)[lane];
            float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
            if (kind == 0) {
                float ss = x0 * x0 + x1 * x1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                x0 *= rs;
                x1 *= rs;
                if (window) {  // the normed pair in BF16, then RoPE
                    at_bf16r2(x0, x1);
                    float sn, cn;
                    sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
                    const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
                    x0 = y0;
                    x1 = y1;
                }
                at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                x0 /= ksc;
                x1 /= ksc;
            } else {
                x0 /= vsc;
                x1 /= vsc;
            }
            const unsigned short e = (unsigned short)at_f8x2(at_bf16r(x0), at_bf16r(x1));  // scaled k / v in BF16
            reinterpret_cast<unsigned short*>(Ns + (kind + j) * 128 + h * HD)[lane] = e;
            const long long row = cache_loc[b * L + j];
            reinterpret_cast<unsigned short*>((kind ? vc : kc) + row * 128 + h * HD)[lane] = e;
        }
    }
    at_fence_async();
    __syncthreads();

    if (PDLW) {  // the new token's rows in the first stages, now that Ns holds them
        if (has_new) {
            #pragma unroll
            for (int s = 0; s < NSD - 1; ++s) {
                if (s < nst) {
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int pos = cs + s * TS + gi + 32 * u;
                        if (pos >= seq && pos < ce) gather_tok(s, gi + 32 * u, -1, true);
                    }
                }
            }
            at_fence_async();
            __syncthreads();
        }
    } else {
        #pragma unroll
        for (int s = 0; s < NSD - 1; ++s) {
            if (s < nst) gather(s, pgs[s], pgs1[s], true);
            at_commit();
        }
    }
    int pg_next = pgs[NSD - 1], pg_next1 = pgs1[NSD - 1];

    // Warp roles: KV head h, token slice sl (16 tokens) of each stage. Scores as S^T = K Q^T (16 tokens
    // x the head group's 8 queries: m16n8k32 with the keys as A, no padded rows); P V as O^T = V^T P^T
    // (four m-tiles of 16 dims x 8 queries; P^T's B fragments by movmatrix.trans). A query's reference
    // max moves only when its max grows past it by 2^8 (P stays well inside FP16): lanes compare their
    // own scores and vote before any cross-lane reduction. Masks only on slices that reach the window
    // start, the step's own token or the chunk end.
    const int h = warp >> 2, sl = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int t0 = sl * 16;
    // The head group's queries as wgmma B (dims 0-31 | 32-63): core matrices 128 B apart along K.
    const unsigned long long qd0 = at_desc(Qs + h * 512, 128, 512, 0), qd1 = at_desc(Qs + h * 512 + 256, 128, 512, 0);
    const int lo_t = window ? seq - window + 1 : 0, hi_t = seq;  // the step's token attends [lo_t, hi_t]
    const int safe_lo = lo_t, safe_hi = min(hi_t, ce - 1);
    float o[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // queries 2 qq and 2 qq + 1
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f, isc = 1.f / sc;
    float th0 = -INFINITY, th1 = -INFINITY;  // raw-score thresholds (m + 8) / sc

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<NSD - 2>();
        at_fence_async();  // this thread's cp.async and new-row writes, for wgmma's reads
        __syncthreads();
        if (s + NSD - 1 < nst) gather(s + NSD - 1, pg_next, pg_next1, true);
        at_commit();
        pg_next = page_of(s + NSD, 0);
        pg_next1 = page_of(s + NSD, 1);
        // Widen this stage's values to FP16: thread covers 32 bytes (token i, part p).
        {
            const int i = tid >> 2, p = tid & 3;
            const uint4* src = reinterpret_cast<const uint4*>(V8 + (s % NSD) * TS * VROW8 + i * VROW8 + p * 32);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 w = src[half];
                const unsigned ws[4] = {w.x, w.y, w.z, w.w};
                const int byte0 = p * 32 + half * 16;  // within the token's 128 bytes
                const int hh = byte0 / HD, d0 = byte0 % HD;
                uint4 o0, o1;
                o0.x = at_e4m3x2_h2((unsigned short)(ws[0] & 0xffff));
                o0.y = at_e4m3x2_h2((unsigned short)(ws[0] >> 16));
                o0.z = at_e4m3x2_h2((unsigned short)(ws[1] & 0xffff));
                o0.w = at_e4m3x2_h2((unsigned short)(ws[1] >> 16));
                o1.x = at_e4m3x2_h2((unsigned short)(ws[2] & 0xffff));
                o1.y = at_e4m3x2_h2((unsigned short)(ws[2] >> 16));
                o1.z = at_e4m3x2_h2((unsigned short)(ws[3] & 0xffff));
                o1.w = at_e4m3x2_h2((unsigned short)(ws[3] >> 16));
                uint4* dst = reinterpret_cast<uint4*>(Vh + hh * TS * VROWH + i * VROWH + d0 * 2);
                dst[0] = o0;
                dst[1] = o1;
            }
        }
        __syncthreads();

        const unsigned char* kst = Ks + (s % NSD) * TS * 128;
        const int base = cs + s * TS;
        float c4[4];
        at_wg_qk8(c4, at_desc(kst + h * 64, 16, 1024, 1), qd0, at_desc(kst + h * 64 + 32, 16, 1024, 1), qd1);
        if (base + t0 < ce) {
            if (base + t0 < safe_lo || base + t0 + 15 > safe_hi) {
                const int pA = base + t0 + gq, pB = pA + 8;
                if (!(pA >= lo_t && pA <= hi_t && pA < ce)) c4[0] = c4[1] = -INFINITY;
                if (!(pB >= lo_t && pB <= hi_t && pB < ce)) c4[2] = c4[3] = -INFINITY;
            }
            const float mq0 = fmaxf(c4[0], c4[2]), mq1 = fmaxf(c4[1], c4[3]);
            if (__any_sync(0xffffffffu, mq0 > th0 || mq1 > th1)) {
                float r0 = mq0, r1 = mq1;
                #pragma unroll
                for (int x = 4; x < 32; x <<= 1) {
                    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, x));
                    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, x));
                }
                const float n0 = fmaxf(m0, r0 * sc), n1 = fmaxf(m1, r1 * sc);
                const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
                m0 = n0;
                m1 = n1;
                th0 = (m0 + 8.f) * isc;
                th1 = (m1 + 8.f) * isc;
                l0 *= a0;
                l1 *= a1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    o[n][0] *= a0;
                    o[n][1] *= a1;
                    o[n][2] *= a0;
                    o[n][3] *= a1;
                }
            }
            const float p0 = exp2f(fmaf(c4[0], sc, -m0)), p1 = exp2f(fmaf(c4[1], sc, -m1));
            const float p2 = exp2f(fmaf(c4[2], sc, -m0)), p3 = exp2f(fmaf(c4[3], sc, -m1));
            l0 += p0 + p2;
            l1 += p1 + p3;
            const unsigned pb0 = at_movt(at_h2(p0, p1)), pb1 = at_movt(at_h2(p2, p3));
            const unsigned char* vh = Vh + h * TS * VROWH + t0 * VROWH;
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                unsigned va[4];
                const int mtx = lane >> 3;
                at_ldsm4t(va, vh + ((mtx >> 1) * 8 + (lane & 7)) * VROWH + (mt * 16 + (mtx & 1) * 8) * 2);
                at_mma_f16(o[mt], va, pb0, pb1);
            }
        }
    }

    // A query's sums are spread over the 8 lanes of its qq; then the token slices of the same head merge.
    #pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    __syncthreads();
    float* ob = reinterpret_cast<float*>(smem);  // [warp][8 queries][64] reusing the K stages
    if (gq == 0) {
        red_m[warp][2 * qq] = m0;
        red_m[warp][2 * qq + 1] = m1;
        red_l[warp][2 * qq] = l0;
        red_l[warp][2 * qq + 1] = l1;
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq] = o[n][0];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq] = o[n][1];
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq + 8] = o[n][2];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq + 8] = o[n][3];
    }
    __syncthreads();
    // Output rows (head group hh, query g); thread per (row, 8 dims).
    if (tid < 2 * 8 * 8) {
        const int d8 = tid & 7, g = (tid >> 3) & 7, hh = tid >> 6;
        float M = -1e30f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) M = fmaxf(M, red_m[hh * 4 + s2][g]);
        float lsum = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const int w = hh * 4 + s2;
            const float f = exp2f(red_m[w][g] - M);
            lsum += red_l[w][g] * f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += ob[(w * 8 + g) * HD + d8 * 8 + k] * f;
        }
        float* dst = pout + (hh * 8 + g) * 66;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[d8 * 8 + k] = acc[k];
        if (d8 == 0) {
            dst[64] = M;
            dst[65] = lsum;
        }
    }
}


// ---- Stream-K decode steps -------------------------------------------------------------------------
// attn_sk_kernel: request b attends positions lo_b .. seq_b (n_b tokens); the requests' tokens,
// concatenated (prefix sums S), are split evenly over the grid: CTA x takes [x T / G, (x + 1) T / G),
// one or a few request segments, each run by attn_dseg with its record at part[(x + b) * 16 + head].
namespace {
constexpr int SK_MAXB = 256;
}
__device__ __forceinline__ long long sk_r0(int x, long long T, int G) { return (long long)x * T / G; }
__device__ __forceinline__ unsigned char* dsmem_base() {
    extern __shared__ __align__(128) unsigned char smem[];
    return smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
}
// The CTA holding concatenated token r.
__device__ __forceinline__ int sk_cta_of(long long r, long long T, int G) { return (int)(((r + 1) * G - 1) / T); }
// S[0..B] = prefix sums of the requests' attended tokens (warp 0 of the block; S in shared memory).
__device__ __forceinline__ void sk_prefix(int* S, const int* __restrict__ seq_lens, int B, int window, int lane,
                                          int L = 1) {
    int carry = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
        const int b = b0 + lane;
        int n = 0;
        if (b < B) {
            const int seq = seq_lens[b];
            n = seq + L - (window ? max(0, seq - (window - 1)) : 0);
        }
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, n, o);
            if (lane >= o) n += t;
        }
        if (b < B) S[b + 1] = carry + n;
        carry += __shfl_sync(0xffffffffu, n, 31);
    }
    if (lane == 0) S[0] = 0;
}

template <bool P1>
__global__ void __launch_bounds__(NTHR, 2) attn_sk_kernel(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int B, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ part, int fuse, __nv_bfloat16* __restrict__ out) {
    __shared__ int S[SK_MAXB + 1];
    __shared__ float red_m[NWARP][16], red_l[NWARP][16];
    const int x = (int)blockIdx.x;
    if ((threadIdx.x >> 5) == 0) sk_prefix(S, seq_lens, B, window, threadIdx.x & 31);
    __syncthreads();
    const long long T = S[B];
    // No CTA may end up without tokens (the combine reads every CTA between a request's first and last).
    const int G = (int)min((long long)gridDim.x, T);
    const long long r0 = sk_r0(x, T, G), r1 = sk_r0(x + 1, T, G);
    if (x < G) {
        int lo_ = 0, hi_ = B - 1;  // the request holding r0: largest b with S[b] <= r0
        while (lo_ < hi_) {
            const int mid = (lo_ + hi_ + 1) >> 1;
            if (S[mid] <= r0) lo_ = mid;
            else hi_ = mid - 1;
        }
        int bl = lo_;
        for (int b = lo_; b < B && S[b] < r1; ++b) {
            const int seq = seq_lens[b];
            const int lo = window ? max(0, seq - (window - 1)) : 0;
            const long long a = max(r0, (long long)S[b]), e = min(r1, (long long)S[b + 1]);
            attn_dseg<P1>(b, lo + (int)(a - S[b]), lo + (int)(e - S[b]), qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p,
                      ptab, max_pages, psz, window, inv_freq, sm_scale_qk, part + (size_t)(x + b) * NQH * 66, red_m, red_l);
            if (fuse) fm_arrive(b);
            __syncthreads();  // shared memory is reused by the next segment
            bl = b;
        }
        if (fuse) {
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            const float vsc = vscale_p[0];
            float* scr = reinterpret_cast<float*>(dsmem_base());
            for (int b = lo_; b <= bl; ++b) {
                const int x0 = sk_cta_of(S[b], T, G), x1 = sk_cta_of(S[b + 1] - 1, T, G), n = x1 - x0 + 1, i = x - x0;
                fm_wait(b, n);
                fm_merge(part + (size_t)(x0 + b) * NQH * 66, (size_t)NQH * 66, n, i * NQH / n, (i + 1) * NQH / n, 1, b,
                         qkv, vsc, out, scr);
                fm_depart(b, n);
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Stream-K decode steps (as attn_sk_kernel without its fused combine): the PDL trigger first, so the combine's CTAs
// are resident and waiting when the last segment ends.
template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_sk_kernel2(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int B, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ part) {
    __shared__ int S[SK_MAXB + 1];
    __shared__ float red_m[NWARP][16], red_l[NWARP][16];
    const int x = (int)blockIdx.x;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if ((threadIdx.x >> 5) == 0) sk_prefix(S, seq_lens, B, window, threadIdx.x & 31);
    __syncthreads();
    const long long T = S[B];
    const int G = (int)min((long long)gridDim.x, T);
    const long long r0 = sk_r0(x, T, G), r1 = sk_r0(x + 1, T, G);
    if (x < G) {
        int lo_ = 0, hi_ = B - 1;  // the request holding r0: largest b with S[b] <= r0
        while (lo_ < hi_) {
            const int mid = (lo_ + hi_ + 1) >> 1;
            if (S[mid] <= r0) lo_ = mid;
            else hi_ = mid - 1;
        }
        for (int b = lo_; b < B && S[b] < r1; ++b) {
            const int seq = seq_lens[b];
            const int lo = window ? max(0, seq - (window - 1)) : 0;
            const long long a = max(r0, (long long)S[b]), e = min(r1, (long long)S[b + 1]);
            attn_dseg<P1, PDLW>(b, lo + (int)(a - S[b]), lo + (int)(e - S[b]), qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p,
                          ptab, max_pages, psz, window, inv_freq, sm_scale_qk, part + (size_t)(x + b) * NQH * 66, red_m, red_l);
            __syncthreads();  // shared memory is reused by the next segment
        }
    }
}

// out[b, head, :] = rmsnorm(sum_x w_x O_x / sum_x w_x l_x * v_scale) * sigmoid(gate) over the records
// of the CTAs covering request b; one block per (b, head), as attn_combine_kernel.
__global__ void __launch_bounds__(256) attn_sk_combine(
        const float* __restrict__ part, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const float* __restrict__ vscale_p, int B, int window, int G, __nv_bfloat16* __restrict__ out) {
    __shared__ int S[SK_MAXB + 1];
    __shared__ float fw[2 * NWARP * 66];
    __shared__ float red[8], acc_s[4][HD], ls_s[4];
    const int head = blockIdx.x % NQH, b = blockIdx.x / NQH;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (warp == 0) sk_prefix(S, seq_lens, B, window, lane);
    asm volatile("griddepcontrol.wait;" ::: "memory");  // launched early (PDL): the records are ready past this
    __syncthreads();
    const long long T = S[B];
    G = (int)min((long long)G, T);  // the CTAs that got tokens (attn_sk_kernel)
    const int x0 = sk_cta_of(S[b], T, G), x1 = sk_cta_of(S[b + 1] - 1, T, G);
    const int nr = x1 - x0 + 1;
    const size_t rstride = (size_t)NQH * 66;
    const float* base = part + (size_t)(x0 + b) * rstride + head * 66;
    float mx = -1e30f;
    for (int c = tid; c < nr; c += 256) mx = fmaxf(mx, base[c * rstride + 64]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    float M = red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
    const int d = tid & 63, g = tid >> 6;
    float acc = 0.f, ls = 0.f;
    for (int c = g; c < nr; c += 4) {
        const float* rc = base + c * rstride;
        const float f = exp2f(rc[64] - M);
        acc += rc[d] * f;
        if (d == 0) ls += rc[65] * f;
    }
    acc_s[g][d] = acc;
    if (d == 0) ls_s[g] = ls;
    __syncthreads();
    if (tid < HD) {
        const float lsum = ls_s[0] + ls_s[1] + ls_s[2] + ls_s[3];
        // The attention output in BF16 (as FA3 returns it), then normalized in FP32 from those values.
        const float a = __bfloat162float(__float2bfloat16(
            (acc_s[0][tid] + acc_s[1][tid] + acc_s[2][tid] + acc_s[3][tid]) * (vscale_p[0] / lsum)));
        float ss = a * a;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[warp] = ss;
        asm volatile("bar.sync 1, 64;" ::: "memory");
        const float rs = rsqrtf((red[0] + red[1]) * (1.f / HD) + 1e-5f);
        const int row_stride = (2 * NQH + 4) * HD;
        const float gl = __bfloat162float(qkv[(size_t)b * row_stride + (NQH + 4) * HD + head * HD + tid]);
        out[(size_t)b * NQH * HD + head * HD + tid] = __float2bfloat16(a * rs / (1.f + __expf(-gl)));
    }
}

// One request segment [cs, ce) of a verify block (stream-K): attn_vitem's pipeline and math; records
// [j][head] at pout.
template <bool P1, bool PDLW = false>
__device__ __forceinline__ void attn_vseg(
        int b, int cs, int ce, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ pout) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    constexpr int L = MAXL;
    extern __shared__ __align__(128) unsigned char smem[];
    // VS stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + VR_K;            // VS stages of 64 V rows, 128 B each, chunks swizzled as K's
    unsigned char* Vt = V8 + VR_V8;           // 2 buffers: a stage's values transposed for P V (see vtrans)
    unsigned char* Qs = Vt + VR_VT;           // [j][head][64] E4M3
    unsigned char* Ns = Qs + VR_Q;            // [kind][j][2 heads x 64] E4M3
    unsigned char* Pt = Ns + VR_NEW;          // P tile (1024-byte aligned): warpgroup h's P at head h's 64 bytes

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int seq = seq_lens[b];
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nst = (ce - cs + TS - 1) / TS;
    // Gather role: tokens gi and gi + 32 of the stage, 16-byte chunk gp of their K and V rows (a warp instruction
    // covers four whole 128-byte rows).
    const int gi = tid >> 3, gp = tid & 7;
    const int* pt = ptab + (size_t)b * max_pages;
    auto page_of = [&](int s, int u) -> int {
        const int pos = cs + s * TS + gi + 32 * u;
        return (s < nst && pos < seq && pos < ce) ? pt[pos / psz] : -1;
    };
    // Stage s's rows into ring slot s % VS: cache rows by async copies (chunk c at c ^ (t & 7) in both the
    // K and the V row); a new token's rows from Ns once those exist (newok; place_new covers the first
    // stages); past the chunk end, zero values (P is 0 there, but the transposed tile must not carry NaN
    // bytes into P V).
    // Token i's chunk gp of K and V (both at chunk gp ^ (i & 7) of their rows: wgmma's 128-byte swizzle).
    auto gather_tok = [&](int s, int i, int pg, bool newok) {
        const int pos = cs + s * TS + i, c = gp;
        unsigned char* kd = Ks + (s % VS) * TS * 128 + i * 128 + ((c ^ (i & 7)) << 4);
        unsigned char* vd = V8 + (s % VS) * TS * VROW8 + i * VROW8 + ((c ^ (i & 7)) << 4);
        if (pg >= 0) {
            const long long row = (long long)pg * psz + pos % psz;
            at_cp16(kd, kc + row * 128 + c * 16);
            at_cp16(vd, vc + row * 128 + c * 16);
        } else if (s < nst) {
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            if (pos >= seq && pos < ce) {
                if (!newok) return;
                v0 = *reinterpret_cast<const uint4*>(Ns + (L + pos - seq) * 128 + c * 16);
                *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(Ns + (pos - seq) * 128 + c * 16);
            }
            *reinterpret_cast<uint4*>(vd) = v0;
        }
    };
    auto gather = [&](int s, int pg, int pg1, bool newok) {
        gather_tok(s, gi, pg, newok);
        gather_tok(s, gi + 32, pg1, newok);
    };
    auto place_new = [&](int s) {  // a new token's rows (only), for stages gathered before Ns existed
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int pos = cs + s * TS + gi + 32 * u;
            if (s < nst && pos >= seq && pos < ce) gather_tok(s, gi + 32 * u, -1, true);
        }
    };
    // Stage s's values transposed for P V: Vt buffer s & 1 = [dim][head x 64 k positions] E4M3, 128-byte
    // swizzle (chunk ^ (dim & 7)); k position 16 hg + 4 q + i holds key 16 hg + 8 (i >> 1) + 2 q + (i & 1),
    // the order of the score registers. Warp w: two ldmatrix.x4.trans tiles of 16 keys x 32 dims, each
    // giving a lane 2 keys x 2 dims per matrix, regrouped into four 4-key words by byte permutes.
    auto vtrans = [&](int s) {
        const unsigned char* vsrc = V8 + (s % VS) * TS * VROW8;
        unsigned char* vt = Vt + (s & 1) * TS * 128;
        const int tg = lane >> 2, tq = lane & 3, mi = lane >> 3, mr = lane & 7;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int task = warp * 2 + u, hh = task >> 3, hg = (task >> 1) & 3, dgp = task & 1;
            const int key = 16 * hg + 8 * (mi & 1) + mr;
            const int chunk = 4 * hh + 2 * dgp + (mi >> 1);
            unsigned m[4];
            at_ldsm4t(m, vsrc + key * VROW8 + ((chunk ^ (key & 7)) << 4));
            const int oc = 4 * hh + hg, d0 = 32 * dgp + 2 * tg, d2 = d0 + 16;
            *reinterpret_cast<unsigned*>(vt + d0 * 128 + ((oc ^ (d0 & 7)) << 4) + 4 * tq) = at_prmt(m[0], m[1], 0x6420u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1) * 128 + ((oc ^ ((d0 + 1) & 7)) << 4) + 4 * tq) = at_prmt(m[0], m[1], 0x7531u);
            *reinterpret_cast<unsigned*>(vt + d2 * 128 + ((oc ^ (d2 & 7)) << 4) + 4 * tq) = at_prmt(m[2], m[3], 0x6420u);
            *reinterpret_cast<unsigned*>(vt + (d2 + 1) * 128 + ((oc ^ ((d2 + 1) & 7)) << 4) + 4 * tq) = at_prmt(m[2], m[3], 0x7531u);
        }
    };

    // Page ids of the first VS stages; the first VS - 1 stages' gathers go out before the queries are
    // normalized (new-token rows are placed when their stage is widened).
    int pgr0, pgr1, pgr0b, pgr1b;  // page ids of the next 2 stages to gather (stage s + VS - 1 + i in pgr<i>)
    {
        int pgs[VS + 1], pgsb[VS + 1];
        #pragma unroll
        for (int s = 0; s < VS + 1; ++s) {
            pgs[s] = page_of(s, 0);
            pgsb[s] = page_of(s, 1);
        }
        #pragma unroll
        for (int s = 0; s < VS - 1; ++s) {
            gather(s, pgs[s], pgsb[s], false);
            at_commit();
        }
        pgr0 = pgs[VS - 1 + 0];
        pgr1 = pgs[VS - 1 + 1];
        pgr0b = pgsb[VS - 1 + 0];
        pgr1b = pgsb[VS - 1 + 1];
    }

    // Warp w normalizes block token j = w: its 16 queries (RMSNorm, RoPE, E4M3), and its keys and
    // values as the cache stores them (one sin / cos per lane serves all of them).
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    const bool has_new = ce > seq;
    if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");  // a programmatic dependent of the QKV projection: its output from here on
    {
        // Warp w normalizes block token j = w, 4 rows per pass: lanes 8 m .. 8 m + 7 hold dims 8 (lane % 8) .. of row
        // 4 g + m (one 16-byte load each): 16 queries (RMSNorm, RoPE, E4M3), 2 keys, 2 values as the cache stores them.
        const int j = warp, sub = lane >> 3, l8 = lane & 7;
        const uint4* xrow = reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + j) * row_stride);
        float cs4[4], sn4[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            cs4[p] = 1.f;
            sn4[p] = 0.f;
            if (window) sincosf((float)(seq + j) * inv_freq[4 * l8 + p], &sn4[p], &cs4[p]);
        }
        #pragma unroll
        for (int g = 0; g < 5; ++g) {
            if (g == 4 && !has_new) break;
            const int r = 4 * g + sub;
            const uint4 w = xrow[(4 * g + sub) * 8 + l8];
            const unsigned ww[4] = {w.x, w.y, w.z, w.w};
            float x[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[2 * i] = __uint_as_float(ww[i] << 16);
                x[2 * i + 1] = __uint_as_float(ww[i] & 0xffff0000u);
            }
            float ss = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            if (r < NQH + 2) {  // queries and keys: RMSNorm, RoPE
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float x0 = x[2 * p] * rs, x1 = x[2 * p + 1] * rs;
                    if (window) {  // the normed pair in BF16, then RoPE
                        at_bf16r2(x0, x1);
                        const float y0 = x0 * cs4[p] - x1 * sn4[p], y1 = x0 * sn4[p] + x1 * cs4[p];
                        x0 = y0;
                        x1 = y1;
                    }
                    at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                    x[2 * p] = x0;
                    x[2 * p + 1] = x1;
                }
            }
            if (r < NQH) {  // the queries as wgmma A (K-tile-like): row 8 j + g, head group r / 8 at bytes 64 (r / 8) ..
                const int qrow = 8 * j + (r & 7), qc = 4 * (r >> 3) + (l8 >> 1);
                *reinterpret_cast<uint2*>(Qs + qrow * 128 + ((qc ^ (qrow & 7)) << 4) + 8 * (l8 & 1)) =
                    make_uint2(at_f8x4(x[0], x[1], x[2], x[3]), at_f8x4(x[4], x[5], x[6], x[7]));
            } else {
                const int kind = (r - NQH) >> 1, hh = (r - NQH) & 1;
                const float dv = kind ? vsc : ksc;
                float e[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) e[i] = at_bf16r(x[i] / dv);
                const uint2 ev = make_uint2(at_f8x4(e[0], e[1], e[2], e[3]), at_f8x4(e[4], e[5], e[6], e[7]));
                *reinterpret_cast<uint2*>(Ns + (kind * L + j) * 128 + hh * HD + 8 * l8) = ev;
                *reinterpret_cast<uint2*>((kind ? vc : kc) + cache_loc[b * L + j] * 128 + hh * HD + 8 * l8) = ev;
            }
        }
    }

    const int h = warp >> 2, mt = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int j0 = 2 * mt, j1 = j0 + 1;
    const int hi0 = seq + j0, hi1 = seq + j1;
    const int lo0 = window ? hi0 - window + 1 : 0, lo1 = window ? hi1 - window + 1 : 0;
    // Tokens in [safe_lo, safe_hi] need no mask for either of the warp's rows.
    const int safe_lo = lo1, safe_hi = min(hi0, ce - 1);
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f;

    at_wait<VS - 2>();  // stage 0
    at_fence_async();
    __syncthreads();    // everyone's copies of stage 0; the queries and new rows
    if (has_new) {      // the first stages' new-token rows: their gathers went out before Ns existed
        #pragma unroll
        for (int s = 0; s < VS - 1; ++s) place_new(s);
        at_fence_async();
        __syncthreads();
    }
    vtrans(0);
    const unsigned long long qd0 = at_desc(Qs + h * 64, 16, 1024, 1), qd1 = at_desc(Qs + h * 64 + 32, 16, 1024, 1);
    const unsigned long long kd0 = at_desc(Ks + h * 64, 16, 1024, 1), vd0 = at_desc(Vt + h * 64, 16, 1024, 1);

    float o[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<VS - 3>();  // stage s + 1 (this thread's copies)
        at_fence_async();   // this thread's cp.async and new-key writes, for wgmma's reads
        __syncthreads();    // everyone's; stage s's FP16 values; stage s - 1's readers are done
        gather(s + VS - 1, pgr0, pgr0b, true);
        at_commit();
        pgr0 = pgr1;
        pgr0b = pgr1b;
        pgr1 = page_of(s + VS + 1, 0);  // used 2 stages from now
        pgr1b = page_of(s + VS + 1, 1);
        if (s + 1 < nst) vtrans(s + 1);

        const unsigned long long kds = kd0 + (unsigned long long)((s % VS) * (TS * 128 >> 4));  // K slot, head h
        const unsigned long long vds = vd0 + (unsigned long long)((s & 1) * (TS * 128 >> 4));   // V^T buffer, head h
        const int base = cs + s * TS;
        float sv[8][4];
        at_wg_qk64ss(&sv[0][0], qd0, kds, qd1, kds + 2);
        if (base < safe_lo || base + TS - 1 > safe_hi) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int pos = base + nt * 8 + qq * 2 + e;
                    if (!(pos >= lo0 && pos <= hi0 && pos < ce)) sv[nt][e] = -INFINITY;
                    if (!(pos >= lo1 && pos <= hi1 && pos < ce)) sv[nt][2 + e] = -INFINITY;
                }
        }
        float mx0 = sv[0][0], mx1 = sv[0][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mx0 = fmaxf(mx0, fmaxf(sv[nt][0], sv[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(sv[nt][2], sv[nt][3]));
        }
        // A row's max crosses the lazy-rescale threshold iff one of its lanes' does: the quad reduction only then.
        if (__any_sync(0xffffffffu, mx0 * sc > m0 + 8.f || mx1 * sc > m1 + 8.f)) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float nm0 = fmaxf(m0, mx0 * sc), nm1 = fmaxf(m1, mx1 * sc);
            const float a0 = at_ex2(m0 - nm0), a1 = at_ex2(m1 - nm1);
            m0 = nm0;
            m1 = nm1;
            l0 *= a0;
            l1 *= a1;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                o[n][0] *= a0;
                o[n][1] *= a0;
                o[n][2] *= a1;
                o[n][3] *= a1;
            }
        }
        // P rounded to E4M3 (as FA3's FP8 path rounds it), packed straight from the score registers: k-step t takes
        // n-tiles 4 t .. 4 t + 3, in the key order vtrans gave the values; then stored to the P tile.
        unsigned pa[2][4];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float p[4][4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                p[u][0] = at_ex2(fmaf(sv[4 * t + u][0], sc, -m0));
                p[u][1] = at_ex2(fmaf(sv[4 * t + u][1], sc, -m0));
                p[u][2] = at_ex2(fmaf(sv[4 * t + u][2], sc, -m1));
                p[u][3] = at_ex2(fmaf(sv[4 * t + u][3], sc, -m1));
                l0 += p[u][0] + p[u][1];
                l1 += p[u][2] + p[u][3];
            }
            pa[t][0] = at_f8x4(p[0][0], p[0][1], p[1][0], p[1][1]);
            pa[t][1] = at_f8x4(p[0][2], p[0][3], p[1][2], p[1][3]);
            pa[t][2] = at_f8x4(p[2][0], p[2][1], p[3][0], p[3][1]);
            pa[t][3] = at_f8x4(p[2][2], p[2][3], p[3][2], p[3][3]);
        }
        // P V with P from the registers: word (t, w) holds row gq (+ 8 for odd w), k positions 32 t + 16 (w >> 1) +
        // 4 q .., wgmma's A layout (one register-sourced wgmma per stage: Q K^T reads both operands from shared memory).
        at_wg_pv8rs(&o[0][0], pa[0], pa[1], vds, vds + 2);
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    // The warp's 16 record rows (block token j0 | j1, head group h, query gq) through shared memory (rows padded to 72
    // floats: the pair stores hit 32 banks), then out one 256-byte row per store instruction.
    at_wait<0>();
    __syncthreads();  // every warp is past its last stage (K / V stage reads, wgmma) and every async copy has landed
    constexpr int OBS = 72;
    float* ob = reinterpret_cast<float*>(Ks) + warp * 16 * OBS;  // 8 x 4,608 bytes over the K and V stages
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        *reinterpret_cast<float2*>(ob + gq * OBS + n * 8 + qq * 2) = make_float2(o[n][0], o[n][1]);
        *reinterpret_cast<float2*>(ob + (8 + gq) * OBS + n * 8 + qq * 2) = make_float2(o[n][2], o[n][3]);
    }
    __syncwarp();
    float* d0 = pout + (j0 * NQH + h * 8) * 66;  // 8 consecutive record rows each
    float* d1 = pout + (j1 * NQH + h * 8) * 66;
    #pragma unroll
    for (int r = 0; r < 16; ++r)
        *reinterpret_cast<float2*>((r < 8 ? d0 + r * 66 : d1 + (r - 8) * 66) + 2 * lane) =
            *reinterpret_cast<const float2*>(ob + r * OBS + 2 * lane);
    if (qq == 0) {
        *reinterpret_cast<float2*>(d0 + gq * 66 + 64) = make_float2(m0, l0);
        *reinterpret_cast<float2*>(d1 + gq * 66 + 64) = make_float2(m1, l1);
    }
}


// Stream-K verify blocks: as attn_sk_kernel with n_b = seq_b + 8 - lo_b; records [(x + b)][j][head].
template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_skv_kernel(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int B, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ part) {
    __shared__ int S[SK_MAXB + 1];
    const int x = (int)blockIdx.x;
    if ((threadIdx.x >> 5) == 0) sk_prefix(S, seq_lens, B, window, threadIdx.x & 31, MAXL);
    __syncthreads();
    const long long T = S[B];
    const int G = (int)min((long long)gridDim.x, T);
    const long long r0 = sk_r0(x, T, G), r1 = sk_r0(x + 1, T, G);
    if (x < G) {
        int lo_ = 0, hi_ = B - 1;
        while (lo_ < hi_) {
            const int mid = (lo_ + hi_ + 1) >> 1;
            if (S[mid] <= r0) lo_ = mid;
            else hi_ = mid - 1;
        }
        for (int b = lo_; b < B && S[b] < r1; ++b) {
            const int seq = seq_lens[b];
            const int lo = window ? max(0, seq - (window - 1)) : 0;
            const long long a = max(r0, (long long)S[b]), e = min(r1, (long long)S[b + 1]);
            attn_vseg<P1, PDLW>(b, lo + (int)(a - S[b]), lo + (int)(e - S[b]), qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p,
                      ptab, max_pages, psz, window, inv_freq, sm_scale_qk, part + (size_t)(x + b) * MAXL * NQH * 66);
            __syncthreads();  // shared memory is reused by the next segment
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// out[b, j, head, :] from the records of the CTAs covering request b; one block per (b, j, head).
// Four neighboring (query, head) rows per CTA; two warps per row, four partial accumulators per lane.
__global__ void __launch_bounds__(256) attn_skv_combine(
        const float* __restrict__ part, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const float* __restrict__ vscale_p, int B, int window, int G, __nv_bfloat16* __restrict__ out) {
    constexpr int L = MAXL;
    __shared__ int S[SK_MAXB + 1];
    __shared__ float red[4][2], acc_s[4][4][HD], ls_s[4][4];
    const int tid = threadIdx.x, lane = tid & 31, row = tid >> 6, warp = (tid >> 5) & 1;
    const int rid = 4 * blockIdx.x + row;
    const int head = rid % NQH, bj = rid / NQH, b = bj / L, j = bj % L;
    if ((tid >> 5) == 0) sk_prefix(S, seq_lens, B, window, lane, L);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    const long long T = S[B];
    G = (int)min((long long)G, T);
    const int x0 = sk_cta_of(S[b], T, G), x1 = sk_cta_of(S[b + 1] - 1, T, G);
    const int nr = x1 - x0 + 1;
    const size_t rstride = (size_t)L * NQH * 66;
    const float* base = part + (size_t)(x0 + b) * rstride + (j * NQH + head) * 66;
    float mx = -1e30f;
    for (int c = warp * 32 + lane; c < nr; c += 64) mx = fmaxf(mx, base[c * rstride + 64]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[row][warp] = mx;
    __syncthreads();
    float M = red[row][0];
    #pragma unroll
    for (int w = 1; w < 2; ++w) M = fmaxf(M, red[row][w]);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int g = warp + 2 * u;
        float acc0 = 0.f, acc1 = 0.f, ls = 0.f;
        for (int c = g; c < nr; c += 4) {
            const float* rc = base + c * rstride;
            const float f = exp2f(rc[64] - M);
            acc0 += rc[lane] * f;
            acc1 += rc[lane + 32] * f;
            if (lane == 0) ls += rc[65] * f;
        }
        acc_s[row][g][lane] = acc0;
        acc_s[row][g][lane + 32] = acc1;
        if (lane == 0) ls_s[row][g] = ls;
    }
    __syncthreads();
    if (warp == 0) {
        const float lsum = ls_s[row][0] + ls_s[row][1] + ls_s[row][2] + ls_s[row][3];
        const float a0 = __bfloat162float(__float2bfloat16(
            (acc_s[row][0][lane] + acc_s[row][1][lane] + acc_s[row][2][lane] + acc_s[row][3][lane]) * (vscale_p[0] / lsum)));
        const float a1 = __bfloat162float(__float2bfloat16(
            (acc_s[row][0][lane + 32] + acc_s[row][1][lane + 32] + acc_s[row][2][lane + 32] + acc_s[row][3][lane + 32]) * (vscale_p[0] / lsum)));
        float ss0 = a0 * a0, ss1 = a1 * a1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
        }
        ss0 = __shfl_sync(0xffffffffu, ss0, 0);
        ss1 = __shfl_sync(0xffffffffu, ss1, 0);
        const float rs = rsqrtf((ss0 + ss1) * (1.f / HD) + 1e-5f);
        const int row_stride = (2 * NQH + 4) * HD;
        const size_t gi = (size_t)(b * L + j) * row_stride + (NQH + 4) * HD + head * HD + lane;
        const float gl0 = __bfloat162float(qkv[gi]), gl1 = __bfloat162float(qkv[gi + 32]);
        const size_t oi = (size_t)(b * L + j) * NQH * HD + head * HD + lane;
        out[oi] = __float2bfloat16(a0 * rs / (1.f + __expf(-gl0)));
        out[oi + 32] = __float2bfloat16(a1 * rs / (1.f + __expf(-gl1)));
    }
}

// Combine with every record's loads in flight: RW warps per output row, warp k merges records k, k + RW, ...
// (fm_part: 8 records per batch), then the row's first warp merges the RW partials from shared memory.
// SK: stream-K record layout (records [(x0 + b)][j][head], x0..x1 the CTAs covering request b); else chunked.
template <bool SK, int NT, int RW>
__global__ void __launch_bounds__(NT) attn_cx(const float* __restrict__ part, const __nv_bfloat16* __restrict__ qkv,
                                             const int* __restrict__ seq_lens, const float* __restrict__ vscale_p, int B,
                                             int L, int window, int C, int NC, int G, int nrows,
                                             __nv_bfloat16* __restrict__ out) {
    constexpr int NWT = NT / 32, RPC = NWT / RW;
    __shared__ float sm_m[NWT], sm_l[NWT];
    __shared__ float2 sm_o[NWT][32];
    __shared__ int S[SK ? SK_MAXB + 1 : 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * RPC + warp / RW, sidx = warp % RW;  // output row r = (b * L + j) * 16 + head
    const bool act = r < nrows;
    const int rr = act ? r : 0;
    const int head = rr % NQH, bj = rr / NQH, b = bj / L, j = bj % L;
    if (act && sidx == 0 && lane == 0)  // the gate row into L2 now; loaded past the wait (QKV may still be running)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + ((size_t)b * L + j) * ((2 * NQH + 4) * HD) + (NQH + 4) * HD +
                                                        head * HD));
    const int seq = seq_lens[b];
    const float vsc = vscale_p[0];
    if (SK && warp == 0) sk_prefix(S, seq_lens, B, window, lane, L);
    if (SK) {  // stream-K records: this warp's first batch (fm_part's first 8 loads) into L2 with translations before the wait
        __syncthreads();
        const long long T = S[B];
        const int Ge = (int)min((long long)G, T);
        const int x0 = sk_cta_of(S[b], T, Ge), x1 = sk_cta_of(S[b + 1] - 1, T, Ge);
        if (act && lane < 8 && sidx + lane * RW < x1 - x0 + 1) {
            const char* p = reinterpret_cast<const char*>(part + ((size_t)(x0 + b + sidx + lane * RW) * L * NQH + j * NQH + head) * 66);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 128));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 256));
        }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");  // launched early (PDL): the records are ready past this
    if (!SK && blockIdx.x == 0 && threadIdx.x == 0) g_attn_items = 0;  // for the next step's attn_kernel
    if (SK) __syncthreads();
    __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
    if (act && sidx == 0) g2 = fm_gate(qkv, j * NQH + head, L, b, lane);
    int n;
    const float* base;
    const size_t stride = (size_t)L * NQH * 66;
    if (SK) {
        const long long T = S[B];
        const int Ge = (int)min((long long)G, T);
        const int x0 = sk_cta_of(S[b], T, Ge), x1 = sk_cta_of(S[b + 1] - 1, T, Ge);
        n = x1 - x0 + 1;
        base = part + ((size_t)(x0 + b) * L * NQH + j * NQH + head) * 66;
    } else {
        const int total = seq + L, lo = window ? max(0, seq - (window - 1)) : 0;
        n = min(NC, (total - lo + C - 1) / C);
        base = part + (((size_t)b * NC * L + j) * NQH + head) * 66;
    }
    float M = -INFINITY, Ls = 0.f, a0 = 0.f, a1 = 0.f;
    if (act) fm_part(base, stride, n, sidx, RW, 0, lane, M, Ls, a0, a1);
    if (RW > 1) {
        if (lane == 0) {
            sm_m[warp] = M;
            sm_l[warp] = Ls;
        }
        sm_o[warp][lane] = make_float2(a0, a1);
        __syncthreads();
        if (act && sidx == 0) {
            float mx = -INFINITY;
            #pragma unroll
            for (int t = 0; t < RW; ++t) mx = fmaxf(mx, sm_m[warp + t]);
            Ls = a0 = a1 = 0.f;
            #pragma unroll
            for (int t = 0; t < RW; ++t) {
                const float f = exp2f(sm_m[warp + t] - mx);
                Ls += f * sm_l[warp + t];
                const float2 v = sm_o[warp + t][lane];
                a0 += f * v.x;
                a1 += f * v.y;
            }
        }
    }
    if (act && sidx == 0) fm_out(a0, a1, Ls, g2, j * NQH + head, L, b, lane, vsc, out);
}

static void launch_cx(bool sk, int nrec, const torch::Tensor& part, const torch::Tensor& qkv, const torch::Tensor& seq_lens,
                      const torch::Tensor& vscale, int B, int L, int window, int C, int NC, int G, const torch::Tensor& out,
                      cudaStream_t stream) {
    int rw = nrec <= 8 ? 1 : nrec <= 16 ? 2 : nrec <= 32 ? 4 : nrec <= 64 ? 8 : nrec <= 128 ? 16 : 32;
    if (sk && rw > 16) rw = 16;  // stream-K records: 16 warps per row at most (registers)
    const int nt = rw <= 8 ? 256 : 32 * rw, rpc = nt / 32 / rw;
    const int nrows = B * L * NQH;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)((nrows + rpc - 1) / rpc));
    cfg.blockDim = dim3((unsigned)nt);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const float* pp = (const float*)part.data_ptr<float>();
    const __nv_bfloat16* qp = (const __nv_bfloat16*)qkv.data_ptr();
    const int* sp = seq_lens.data_ptr<int>();
    const float* vp = vscale.data_ptr<float>();
    __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
#define CXL(SKV, NTV, RWV) if (sk == SKV && nt == NTV && rw == RWV) { cudaLaunchKernelEx(&cfg, attn_cx<SKV, NTV, RWV>, pp, qp, sp, vp, B, L, window, C, NC, G, nrows, op); return; }
    CXL(false, 256, 1) CXL(false, 256, 2) CXL(false, 256, 4) CXL(false, 256, 8) CXL(false, 512, 16) CXL(false, 1024, 32)
    CXL(true, 256, 1) CXL(true, 256, 2) CXL(true, 256, 4) CXL(true, 256, 8) CXL(true, 512, 16)
#undef CXL
}

// attn_kernel / attn_vkernel with the PDL trigger at the start (the combine's CTAs become resident and wait).
template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_kernelE(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, __nv_bfloat16* __restrict__ out) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_item<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages, psz, L,
                      window, inv_freq, C, NC, sm_scale_qk, part, false, false, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();
        if (item >= items) break;
    }
}
template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_vkernelE(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, __nv_bfloat16* __restrict__ out) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_vitem<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages, psz,
                       window, inv_freq, C, NC, sm_scale_qk, part, false, false, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();
        if (item >= items) break;
    }
}


// attn_kernel / attn_vkernel without the fused-combine path (for launches that are not fused; trigger as a45's).
template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_kernelN(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, __nv_bfloat16* __restrict__ out) {
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_item<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages,
                            psz, L, window, inv_freq, C, NC, sm_scale_qk, part, items <= (int)gridDim.x, false, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();  // shared memory is reused by the next item
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();  // all have read it before thread 0 claims the next
        if (item >= items) break;
    }
}
template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_vkernelN(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, __nv_bfloat16* __restrict__ out) {
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_vitem<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages,
                             psz, window, inv_freq, C, NC, sm_scale_qk, part, items <= (int)gridDim.x, false, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();  // shared memory is reused by the next item
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();  // all have read it before thread 0 claims the next
        if (item >= items) break;
    }
}


// Stream-K decode steps with a ring of NS stages and MINB CTAs per SM (page ids through the shared ring).
template <bool P1, int NS, bool PDLW = false>
__device__ __forceinline__ void attn_dsegT(
        int b, int cs, int ce, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ pout, float (*red_m)[16], float (*red_l)[16]) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    constexpr int L = 1;
    extern __shared__ __align__(128) unsigned char smem[];
    // NS stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + NS * TS * 128;
    unsigned char* Vh = V8 + NS * TS * VROW8;
    unsigned char* Qs = Vh + SMEM_VH;
    unsigned char* Ns = Qs + D_Q;
    int* Pr = reinterpret_cast<int*>(Ns + D_NEW);  // page-id ring: PR slots of 64 ids (attn_item's page-id area)

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int seq = seq_lens[b];
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nq = L * NQH;
    const int nst = (ce - cs + TS - 1) / TS;
    // Gather role: tokens gi and gi + 32 of the stage, 16-byte chunk gp of their K and V rows (a warp instruction
    // covers four whole 128-byte rows). Page ids: the first NS - 1 stages' from the page table now, later stages'
    // through the shared ring Pr (ids_async: threads 0..63, cached positions only, by cp.async in the commit group of
    // the stage 2 NS - 2 before theirs, so they have landed when their gather goes out).
    const int gi = tid >> 3, gp = tid & 7;
    const int* pt = ptab + (size_t)b * max_pages;
    auto page_of = [&](int s, int u) -> int {
        const int pos = cs + s * TS + gi + 32 * u;
        return (s < nst && pos < seq && pos < ce) ? pt[pos / psz] : -1;
    };
    auto ids_async = [&](int s) {
        const int pos = cs + s * TS + tid;
        if (tid < TS && s < nst && pos < seq && pos < ce) at_cp4(Pr + (s & (PR - 1)) * TS + tid, pt + pos / psz);
    };
    int pgs[NS - 1], pgs1[NS - 1];
    #pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        pgs[s] = page_of(s, 0);
        pgs1[s] = page_of(s, 1);
    }
    // Gather: token i's chunk gp of K (at chunk gp ^ (i & 7) of its row: wgmma's 128-byte swizzle) and of V; a new
    // token's rows only once Ns holds them (newok).
    auto gather_tok = [&](int s, int i, int pg, bool newok) {
        const int pos = cs + s * TS + i, c = gp;
        unsigned char* kd = Ks + (s % NS) * TS * 128 + i * 128 + ((c ^ (i & 7)) << 4);
        unsigned char* vd = V8 + (s % NS) * TS * VROW8 + i * VROW8 + c * 16;
        if (pos < seq && pos < ce) {
            const long long row = (long long)pg * psz + pos % psz;
            at_cp16(kd, kc + row * 128 + c * 16);
            at_cp16(vd, vc + row * 128 + c * 16);
        } else if (pos >= ce) {
            // Past the chunk: zero, so masked tokens can't carry NaN bytes into P V.
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(kd) = z;
            *reinterpret_cast<uint4*>(vd) = z;
        } else if (newok) {
            const unsigned char* nk = Ns + (pos - seq) * 128;
            const unsigned char* nv = Ns + (1 + pos - seq) * 128;
            *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(nk + c * 16);
            *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<const uint4*>(nv + c * 16);
        }
    };
    auto gather = [&](int s, int pg, int pg1, bool newok) {
        gather_tok(s, gi, pg, newok);
        gather_tok(s, gi + 32, pg1, newok);
    };
    if (PDLW) {  // the first stages' cached rows (and ring ids) before the wait; the new token's rows are placed below
        #pragma unroll
        for (int s = 0; s < NS - 1; ++s) {
            if (s < nst) gather(s, pgs[s], pgs1[s], false);
            ids_async(NS - 1 + s);
            at_commit();
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");  // a programmatic dependent of the QKV projection: its output from here on
    }

    // Queries: per (token j, head) a warp normalizes 64 values (2 per lane), RoPE, E4M3.
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    for (int r = warp; r < nq; r += NWARP) {
        const int j = r / NQH, h = r % NQH;
        const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * row_stride + h * HD)[lane];
        float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
        x0 *= rs;
        x1 *= rs;
        if (window) {  // the normed pair in BF16, then RoPE
            at_bf16r2(x0, x1);
            float sn, cn;
            sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
            const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
            x0 = y0;
            x1 = y1;
        }
        at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
        // wgmma B layout per KV head: [16-byte chunk of dims][8 queries][16 B] (no swizzle).
        *reinterpret_cast<unsigned short*>(Qs + (r >> 3) * 512 + (lane >> 3) * 128 + (r & 7) * 16 + (lane & 7) * 2) =
            (unsigned short)at_f8x2(x0, x1);
    }
    // New tokens in this chunk: keys (RMSNorm, RoPE) and values as the cache stores them.
    const bool has_new = ce > seq;
    if (has_new) {
        for (int r = warp; r < 2 * L * 2; r += NWARP) {  // (j, kind, kv head)
            const int j = r >> 2, kind = (r >> 1) & 1, h = r & 1;
            const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162*>(
                qkv + (size_t)(b * L + j) * row_stride + (NQH + 2 * kind + h) * HD)[lane];
            float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
            if (kind == 0) {
                float ss = x0 * x0 + x1 * x1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                x0 *= rs;
                x1 *= rs;
                if (window) {  // the normed pair in BF16, then RoPE
                    at_bf16r2(x0, x1);
                    float sn, cn;
                    sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
                    const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
                    x0 = y0;
                    x1 = y1;
                }
                at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                x0 /= ksc;
                x1 /= ksc;
            } else {
                x0 /= vsc;
                x1 /= vsc;
            }
            const unsigned short e = (unsigned short)at_f8x2(at_bf16r(x0), at_bf16r(x1));  // scaled k / v in BF16
            reinterpret_cast<unsigned short*>(Ns + (kind + j) * 128 + h * HD)[lane] = e;
            const long long row = cache_loc[b * L + j];
            reinterpret_cast<unsigned short*>((kind ? vc : kc) + row * 128 + h * HD)[lane] = e;
        }
    }
    at_fence_async();
    __syncthreads();

    if (PDLW) {  // the new token's rows in the first stages, now that Ns holds them
        if (has_new) {
            #pragma unroll
            for (int s = 0; s < NS - 1; ++s) {
                if (s < nst) {
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int pos = cs + s * TS + gi + 32 * u;
                        if (pos >= seq && pos < ce) gather_tok(s, gi + 32 * u, -1, true);
                    }
                }
            }
            at_fence_async();
            __syncthreads();
        }
    } else {  // prologue group k: stage k's rows and the ring's ids of stage NS - 1 + k
        #pragma unroll
        for (int s = 0; s < NS - 1; ++s) {
            if (s < nst) gather(s, pgs[s], pgs1[s], true);
            ids_async(NS - 1 + s);
            at_commit();
        }
    }

    // Warp roles: KV head h, token slice sl (16 tokens) of each stage. Scores as S^T = K Q^T (16 tokens
    // x the head group's 8 queries: m16n8k32 with the keys as A, no padded rows); P V as O^T = V^T P^T
    // (four m-tiles of 16 dims x 8 queries; P^T's B fragments by movmatrix.trans). A query's reference
    // max moves only when its max grows past it by 2^8 (P stays well inside FP16): lanes compare their
    // own scores and vote before any cross-lane reduction. Masks only on slices that reach the window
    // start, the step's own token or the chunk end.
    const int h = warp >> 2, sl = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int t0 = sl * 16;
    // The head group's queries as wgmma B (dims 0-31 | 32-63): core matrices 128 B apart along K.
    const unsigned long long qd0 = at_desc(Qs + h * 512, 128, 512, 0), qd1 = at_desc(Qs + h * 512 + 256, 128, 512, 0);
    const int lo_t = window ? seq - window + 1 : 0, hi_t = seq;  // the step's token attends [lo_t, hi_t]
    const int safe_lo = lo_t, safe_hi = min(hi_t, ce - 1);
    float o[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // queries 2 qq and 2 qq + 1
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f, isc = 1.f / sc;
    float th0 = -INFINITY, th1 = -INFINITY;  // raw-score thresholds (m + 8) / sc

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<NS - 2>();
        at_fence_async();  // this thread's cp.async and new-row writes, for wgmma's reads
        __syncthreads();
        if (s + NS - 1 < nst) {
            const int* sl = Pr + ((s + NS - 1) & (PR - 1)) * TS;  // landed with stage s (waited above)
            gather(s + NS - 1, sl[gi], sl[gi + 32], true);
        }
        ids_async(s + 2 * (NS - 1));
        at_commit();
        // Widen this stage's values to FP16: thread covers 32 bytes (token i, part p).
        {
            const int i = tid >> 2, p = tid & 3;
            const uint4* src = reinterpret_cast<const uint4*>(V8 + (s % NS) * TS * VROW8 + i * VROW8 + p * 32);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 w = src[half];
                const unsigned ws[4] = {w.x, w.y, w.z, w.w};
                const int byte0 = p * 32 + half * 16;  // within the token's 128 bytes
                const int hh = byte0 / HD, d0 = byte0 % HD;
                uint4 o0, o1;
                o0.x = at_e4m3x2_h2((unsigned short)(ws[0] & 0xffff));
                o0.y = at_e4m3x2_h2((unsigned short)(ws[0] >> 16));
                o0.z = at_e4m3x2_h2((unsigned short)(ws[1] & 0xffff));
                o0.w = at_e4m3x2_h2((unsigned short)(ws[1] >> 16));
                o1.x = at_e4m3x2_h2((unsigned short)(ws[2] & 0xffff));
                o1.y = at_e4m3x2_h2((unsigned short)(ws[2] >> 16));
                o1.z = at_e4m3x2_h2((unsigned short)(ws[3] & 0xffff));
                o1.w = at_e4m3x2_h2((unsigned short)(ws[3] >> 16));
                uint4* dst = reinterpret_cast<uint4*>(Vh + hh * TS * VROWH + i * VROWH + d0 * 2);
                dst[0] = o0;
                dst[1] = o1;
            }
        }
        __syncthreads();

        const unsigned char* kst = Ks + (s % NS) * TS * 128;
        const int base = cs + s * TS;
        float c4[4];
        at_wg_qk8(c4, at_desc(kst + h * 64, 16, 1024, 1), qd0, at_desc(kst + h * 64 + 32, 16, 1024, 1), qd1);
        if (base + t0 < ce) {
            if (base + t0 < safe_lo || base + t0 + 15 > safe_hi) {
                const int pA = base + t0 + gq, pB = pA + 8;
                if (!(pA >= lo_t && pA <= hi_t && pA < ce)) c4[0] = c4[1] = -INFINITY;
                if (!(pB >= lo_t && pB <= hi_t && pB < ce)) c4[2] = c4[3] = -INFINITY;
            }
            const float mq0 = fmaxf(c4[0], c4[2]), mq1 = fmaxf(c4[1], c4[3]);
            if (__any_sync(0xffffffffu, mq0 > th0 || mq1 > th1)) {
                float r0 = mq0, r1 = mq1;
                #pragma unroll
                for (int x = 4; x < 32; x <<= 1) {
                    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, x));
                    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, x));
                }
                const float n0 = fmaxf(m0, r0 * sc), n1 = fmaxf(m1, r1 * sc);
                const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
                m0 = n0;
                m1 = n1;
                th0 = (m0 + 8.f) * isc;
                th1 = (m1 + 8.f) * isc;
                l0 *= a0;
                l1 *= a1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    o[n][0] *= a0;
                    o[n][1] *= a1;
                    o[n][2] *= a0;
                    o[n][3] *= a1;
                }
            }
            const float p0 = exp2f(fmaf(c4[0], sc, -m0)), p1 = exp2f(fmaf(c4[1], sc, -m1));
            const float p2 = exp2f(fmaf(c4[2], sc, -m0)), p3 = exp2f(fmaf(c4[3], sc, -m1));
            l0 += p0 + p2;
            l1 += p1 + p3;
            const unsigned pb0 = at_movt(at_h2(p0, p1)), pb1 = at_movt(at_h2(p2, p3));
            const unsigned char* vh = Vh + h * TS * VROWH + t0 * VROWH;
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                unsigned va[4];
                const int mtx = lane >> 3;
                at_ldsm4t(va, vh + ((mtx >> 1) * 8 + (lane & 7)) * VROWH + (mt * 16 + (mtx & 1) * 8) * 2);
                at_mma_f16(o[mt], va, pb0, pb1);
            }
        }
    }

    // A query's sums are spread over the 8 lanes of its qq; then the token slices of the same head merge.
    #pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    __syncthreads();
    float* ob = reinterpret_cast<float*>(smem);  // [warp][8 queries][64] reusing the K stages
    if (gq == 0) {
        red_m[warp][2 * qq] = m0;
        red_m[warp][2 * qq + 1] = m1;
        red_l[warp][2 * qq] = l0;
        red_l[warp][2 * qq + 1] = l1;
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq] = o[n][0];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq] = o[n][1];
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq + 8] = o[n][2];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq + 8] = o[n][3];
    }
    __syncthreads();
    // Output rows (head group hh, query g); thread per (row, 8 dims).
    if (tid < 2 * 8 * 8) {
        const int d8 = tid & 7, g = (tid >> 3) & 7, hh = tid >> 6;
        float M = -1e30f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) M = fmaxf(M, red_m[hh * 4 + s2][g]);
        float lsum = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const int w = hh * 4 + s2;
            const float f = exp2f(red_m[w][g] - M);
            lsum += red_l[w][g] * f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += ob[(w * 8 + g) * HD + d8 * 8 + k] * f;
        }
        float* dst = pout + (hh * 8 + g) * 66;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[d8 * 8 + k] = acc[k];
        if (d8 == 0) {
            dst[64] = M;
            dst[65] = lsum;
        }
    }
}

template <bool P1, int NS, int MINB, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, MINB) attn_sk_kernelT(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int B, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ part) {
    __shared__ int S[SK_MAXB + 1];
    __shared__ float red_m[NWARP][16], red_l[NWARP][16];
    const int x = (int)blockIdx.x;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if ((threadIdx.x >> 5) == 0) sk_prefix(S, seq_lens, B, window, threadIdx.x & 31);
    __syncthreads();
    const long long T = S[B];
    const int G = (int)min((long long)gridDim.x, T);
    const long long r0 = sk_r0(x, T, G), r1 = sk_r0(x + 1, T, G);
    if (x < G) {
        int lo_ = 0, hi_ = B - 1;  // the request holding r0: largest b with S[b] <= r0
        while (lo_ < hi_) {
            const int mid = (lo_ + hi_ + 1) >> 1;
            if (S[mid] <= r0) lo_ = mid;
            else hi_ = mid - 1;
        }
        for (int b = lo_; b < B && S[b] < r1; ++b) {
            const int seq = seq_lens[b];
            const int lo = window ? max(0, seq - (window - 1)) : 0;
            const long long a = max(r0, (long long)S[b]), e = min(r1, (long long)S[b + 1]);
            attn_dsegT<P1, NS, PDLW>(b, lo + (int)(a - S[b]), lo + (int)(e - S[b]), qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p,
                          ptab, max_pages, psz, window, inv_freq, sm_scale_qk, part + (size_t)(x + b) * NQH * 66, red_m, red_l);
            __syncthreads();  // shared memory is reused by the next segment
        }
    }
}

// attn_sk_kernelT<NS>'s shared memory: K / V rings, one stage's FP16 values, queries, new rows, the page-id
// ring, 1 KB of alignment slack.
constexpr int smem_skT(int ns) { return 2 * ns * TS * 128 + SMEM_VH + D_Q + D_NEW + PR * TS * 4 + 1024; }


// S^T = K Q^T (m64n8k32 x 2) issued without waiting; at_wg_wait4 completes it.
__device__ __forceinline__ void at_wg_qk8_issue(float* d, unsigned long long a0, unsigned long long b0,
                                                unsigned long long a1, unsigned long long b1) {
    const int z = 0;
    asm volatile("{\n.reg .pred pf, pt;\nsetp.ne.b32 pf, %8, %8;\nsetp.eq.b32 pt, %8, %8;\n"
                 "wgmma.fence.sync.aligned;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, pf, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %6, %7, pt, 1, 1;\n"
                 "wgmma.commit_group.sync.aligned;\n}\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "l"(a0), "l"(b0), "l"(a1), "l"(b1), "r"(z) : "memory");
}
__device__ __forceinline__ void at_wg_wait4(float* d) {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) :: "memory");
}

template <bool P1, int NS, bool PDLW = false>
__device__ __forceinline__ void attn_dsegT2(
        int b, int cs, int ce, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ pout, float (*red_m)[16], float (*red_l)[16]) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    constexpr int L = 1;
    extern __shared__ __align__(128) unsigned char smem[];
    // NS stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + NS * TS * 128;
    unsigned char* Vh = V8 + NS * TS * VROW8;
    unsigned char* Qs = Vh + SMEM_VH;
    unsigned char* Ns = Qs + D_Q;
    int* Pr = reinterpret_cast<int*>(Ns + D_NEW);  // page-id ring: PR slots of 64 ids (attn_item's page-id area)

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int seq = seq_lens[b];
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nq = L * NQH;
    const int nst = (ce - cs + TS - 1) / TS;
    // Gather role: tokens gi and gi + 32 of the stage, 16-byte chunk gp of their K and V rows (a warp instruction
    // covers four whole 128-byte rows). Page ids: the first NS - 1 stages' from the page table now, later stages'
    // through the shared ring Pr (ids_async: threads 0..63, cached positions only, by cp.async in the commit group of
    // the stage 2 NS - 2 before theirs, so they have landed when their gather goes out).
    const int gi = tid >> 3, gp = tid & 7;
    const int* pt = ptab + (size_t)b * max_pages;
    auto page_of = [&](int s, int u) -> int {
        const int pos = cs + s * TS + gi + 32 * u;
        return (s < nst && pos < seq && pos < ce) ? pt[pos / psz] : -1;
    };
    auto ids_async = [&](int s) {
        const int pos = cs + s * TS + tid;
        if (tid < TS && s < nst && pos < seq && pos < ce) at_cp4(Pr + (s & (PR - 1)) * TS + tid, pt + pos / psz);
    };
    int pgs[NS - 1], pgs1[NS - 1];
    #pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        pgs[s] = page_of(s, 0);
        pgs1[s] = page_of(s, 1);
    }
    // Gather: token i's chunk gp of K (at chunk gp ^ (i & 7) of its row: wgmma's 128-byte swizzle) and of V; a new
    // token's rows only once Ns holds them (newok).
    auto gather_tok = [&](int s, int i, int pg, bool newok) {
        const int pos = cs + s * TS + i, c = gp;
        unsigned char* kd = Ks + (s % NS) * TS * 128 + i * 128 + ((c ^ (i & 7)) << 4);
        unsigned char* vd = V8 + (s % NS) * TS * VROW8 + i * VROW8 + ((c ^ (i & 7)) << 4);  // swizzled as K's
        if (pos < seq && pos < ce) {
            const long long row = (long long)pg * psz + pos % psz;
            at_cp16(kd, kc + row * 128 + c * 16);
            at_cp16(vd, vc + row * 128 + c * 16);
        } else if (pos >= ce) {
            // Past the chunk: zero, so masked tokens can't carry NaN bytes into P V.
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(kd) = z;
            *reinterpret_cast<uint4*>(vd) = z;
        } else if (newok) {
            const unsigned char* nk = Ns + (pos - seq) * 128;
            const unsigned char* nv = Ns + (1 + pos - seq) * 128;
            *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(nk + c * 16);
            *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<const uint4*>(nv + c * 16);
        }
    };
    auto gather = [&](int s, int pg, int pg1, bool newok) {
        gather_tok(s, gi, pg, newok);
        gather_tok(s, gi + 32, pg1, newok);
    };
    if (PDLW) {  // the first stages' cached rows (and ring ids) before the wait; the new token's rows are placed below
        #pragma unroll
        for (int s = 0; s < NS - 1; ++s) {
            if (s < nst) gather(s, pgs[s], pgs1[s], false);
            ids_async(NS - 1 + s);
            at_commit();
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");  // a programmatic dependent of the QKV projection: its output from here on
    }

    // Queries: per (token j, head) a warp normalizes 64 values (2 per lane), RoPE, E4M3.
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    for (int r = warp; r < nq; r += NWARP) {
        const int j = r / NQH, h = r % NQH;
        const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * row_stride + h * HD)[lane];
        float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
        x0 *= rs;
        x1 *= rs;
        if (window) {  // the normed pair in BF16, then RoPE
            at_bf16r2(x0, x1);
            float sn, cn;
            sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
            const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
            x0 = y0;
            x1 = y1;
        }
        at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
        // wgmma B layout per KV head: [16-byte chunk of dims][8 queries][16 B] (no swizzle).
        *reinterpret_cast<unsigned short*>(Qs + (r >> 3) * 512 + (lane >> 3) * 128 + (r & 7) * 16 + (lane & 7) * 2) =
            (unsigned short)at_f8x2(x0, x1);
    }
    // New tokens in this chunk: keys (RMSNorm, RoPE) and values as the cache stores them.
    const bool has_new = ce > seq;
    if (has_new) {
        for (int r = warp; r < 2 * L * 2; r += NWARP) {  // (j, kind, kv head)
            const int j = r >> 2, kind = (r >> 1) & 1, h = r & 1;
            const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162*>(
                qkv + (size_t)(b * L + j) * row_stride + (NQH + 2 * kind + h) * HD)[lane];
            float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
            if (kind == 0) {
                float ss = x0 * x0 + x1 * x1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                x0 *= rs;
                x1 *= rs;
                if (window) {  // the normed pair in BF16, then RoPE
                    at_bf16r2(x0, x1);
                    float sn, cn;
                    sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
                    const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
                    x0 = y0;
                    x1 = y1;
                }
                at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                x0 /= ksc;
                x1 /= ksc;
            } else {
                x0 /= vsc;
                x1 /= vsc;
            }
            const unsigned short e = (unsigned short)at_f8x2(at_bf16r(x0), at_bf16r(x1));  // scaled k / v in BF16
            reinterpret_cast<unsigned short*>(Ns + (kind + j) * 128 + h * HD)[lane] = e;
            const long long row = cache_loc[b * L + j];
            reinterpret_cast<unsigned short*>((kind ? vc : kc) + row * 128 + h * HD)[lane] = e;
        }
    }
    at_fence_async();
    __syncthreads();

    if (PDLW) {  // the new token's rows in the first stages, now that Ns holds them
        if (has_new) {
            #pragma unroll
            for (int s = 0; s < NS - 1; ++s) {
                if (s < nst) {
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int pos = cs + s * TS + gi + 32 * u;
                        if (pos >= seq && pos < ce) gather_tok(s, gi + 32 * u, -1, true);
                    }
                }
            }
            at_fence_async();
            __syncthreads();
        }
    } else {  // prologue group k: stage k's rows and the ring's ids of stage NS - 1 + k
        #pragma unroll
        for (int s = 0; s < NS - 1; ++s) {
            if (s < nst) gather(s, pgs[s], pgs1[s], true);
            ids_async(NS - 1 + s);
            at_commit();
        }
    }

    // Warp roles: KV head h, token slice sl (16 tokens) of each stage. Scores as S^T = K Q^T (16 tokens
    // x the head group's 8 queries: m16n8k32 with the keys as A, no padded rows); P V as O^T = V^T P^T
    // (four m-tiles of 16 dims x 8 queries; P^T's B fragments by movmatrix.trans). A query's reference
    // max moves only when its max grows past it by 2^8 (P stays well inside FP16): lanes compare their
    // own scores and vote before any cross-lane reduction. Masks only on slices that reach the window
    // start, the step's own token or the chunk end.
    const int h = warp >> 2, sl = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int t0 = sl * 16;
    // The head group's queries as wgmma B (dims 0-31 | 32-63): core matrices 128 B apart along K.
    const unsigned long long qd0 = at_desc(Qs + h * 512, 128, 512, 0), qd1 = at_desc(Qs + h * 512 + 256, 128, 512, 0);
    const int lo_t = window ? seq - window + 1 : 0, hi_t = seq;  // the step's token attends [lo_t, hi_t]
    const int safe_lo = lo_t, safe_hi = min(hi_t, ce - 1);
    float o[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // queries 2 qq and 2 qq + 1
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f, isc = 1.f / sc;
    float th0 = -INFINITY, th1 = -INFINITY;  // raw-score thresholds (m + 8) / sc

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<NS - 2>();
        at_fence_async();  // this thread's cp.async and new-row writes, for wgmma's reads
        __syncthreads();
        if (s + NS - 1 < nst) {
            const int* sl = Pr + ((s + NS - 1) & (PR - 1)) * TS;  // landed with stage s (waited above)
            gather(s + NS - 1, sl[gi], sl[gi + 32], true);
        }
        ids_async(s + 2 * (NS - 1));
        at_commit();
        const unsigned char* kst = Ks + (s % NS) * TS * 128;
        const int base = cs + s * TS;
        float c4[4];
        at_wg_qk8_issue(c4, at_desc(kst + h * 64, 16, 1024, 1), qd0, at_desc(kst + h * 64 + 32, 16, 1024, 1), qd1);
        if (base + t0 < ce) {  // this warp's 16 tokens of head h to FP16 (its own Vh slice) while the wgmma runs
            const int ti = t0 + (lane >> 1), half = lane & 1;
            const unsigned char* vrow = V8 + (s % NS) * TS * VROW8 + ti * VROW8;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int c = 4 * h + 2 * half + q;  // 16-byte chunk: head h, dims 16 (2 half + q) ..
                const uint4 w = *reinterpret_cast<const uint4*>(vrow + ((c ^ (ti & 7)) << 4));
                const unsigned ws[4] = {w.x, w.y, w.z, w.w};
                uint4 o0, o1;
                o0.x = at_e4m3x2_h2((unsigned short)(ws[0] & 0xffff));
                o0.y = at_e4m3x2_h2((unsigned short)(ws[0] >> 16));
                o0.z = at_e4m3x2_h2((unsigned short)(ws[1] & 0xffff));
                o0.w = at_e4m3x2_h2((unsigned short)(ws[1] >> 16));
                o1.x = at_e4m3x2_h2((unsigned short)(ws[2] & 0xffff));
                o1.y = at_e4m3x2_h2((unsigned short)(ws[2] >> 16));
                o1.z = at_e4m3x2_h2((unsigned short)(ws[3] & 0xffff));
                o1.w = at_e4m3x2_h2((unsigned short)(ws[3] >> 16));
                uint4* dst = reinterpret_cast<uint4*>(Vh + h * TS * VROWH + ti * VROWH + (32 * half + 16 * q) * 2);
                dst[0] = o0;
                dst[1] = o1;
            }
            __syncwarp();
        }
        at_wg_wait4(c4);
        if (base + t0 < ce) {
            if (base + t0 < safe_lo || base + t0 + 15 > safe_hi) {
                const int pA = base + t0 + gq, pB = pA + 8;
                if (!(pA >= lo_t && pA <= hi_t && pA < ce)) c4[0] = c4[1] = -INFINITY;
                if (!(pB >= lo_t && pB <= hi_t && pB < ce)) c4[2] = c4[3] = -INFINITY;
            }
            const float mq0 = fmaxf(c4[0], c4[2]), mq1 = fmaxf(c4[1], c4[3]);
            if (__any_sync(0xffffffffu, mq0 > th0 || mq1 > th1)) {
                float r0 = mq0, r1 = mq1;
                #pragma unroll
                for (int x = 4; x < 32; x <<= 1) {
                    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, x));
                    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, x));
                }
                const float n0 = fmaxf(m0, r0 * sc), n1 = fmaxf(m1, r1 * sc);
                const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
                m0 = n0;
                m1 = n1;
                th0 = (m0 + 8.f) * isc;
                th1 = (m1 + 8.f) * isc;
                l0 *= a0;
                l1 *= a1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    o[n][0] *= a0;
                    o[n][1] *= a1;
                    o[n][2] *= a0;
                    o[n][3] *= a1;
                }
            }
            const float p0 = exp2f(fmaf(c4[0], sc, -m0)), p1 = exp2f(fmaf(c4[1], sc, -m1));
            const float p2 = exp2f(fmaf(c4[2], sc, -m0)), p3 = exp2f(fmaf(c4[3], sc, -m1));
            l0 += p0 + p2;
            l1 += p1 + p3;
            const unsigned pb0 = at_movt(at_h2(p0, p1)), pb1 = at_movt(at_h2(p2, p3));
            const unsigned char* vh = Vh + h * TS * VROWH + t0 * VROWH;
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                unsigned va[4];
                const int mtx = lane >> 3;
                at_ldsm4t(va, vh + ((mtx >> 1) * 8 + (lane & 7)) * VROWH + (mt * 16 + (mtx & 1) * 8) * 2);
                at_mma_f16(o[mt], va, pb0, pb1);
            }
        }
    }

    // A query's sums are spread over the 8 lanes of its qq; then the token slices of the same head merge.
    #pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    __syncthreads();
    float* ob = reinterpret_cast<float*>(smem);  // [warp][8 queries][64] reusing the K stages
    if (gq == 0) {
        red_m[warp][2 * qq] = m0;
        red_m[warp][2 * qq + 1] = m1;
        red_l[warp][2 * qq] = l0;
        red_l[warp][2 * qq + 1] = l1;
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq] = o[n][0];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq] = o[n][1];
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq + 8] = o[n][2];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq + 8] = o[n][3];
    }
    __syncthreads();
    // Output rows (head group hh, query g); thread per (row, 8 dims).
    if (tid < 2 * 8 * 8) {
        const int d8 = tid & 7, g = (tid >> 3) & 7, hh = tid >> 6;
        float M = -1e30f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) M = fmaxf(M, red_m[hh * 4 + s2][g]);
        float lsum = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const int w = hh * 4 + s2;
            const float f = exp2f(red_m[w][g] - M);
            lsum += red_l[w][g] * f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += ob[(w * 8 + g) * HD + d8 * 8 + k] * f;
        }
        float* dst = pout + (hh * 8 + g) * 66;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[d8 * 8 + k] = acc[k];
        if (d8 == 0) {
            dst[64] = M;
            dst[65] = lsum;
        }
    }
}

template <bool P1, int NS, int MINB, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, MINB) attn_sk_kernelT2(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int B, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ part) {
    __shared__ int S[SK_MAXB + 1];
    __shared__ float red_m[NWARP][16], red_l[NWARP][16];
    const int x = (int)blockIdx.x;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if ((threadIdx.x >> 5) == 0) sk_prefix(S, seq_lens, B, window, threadIdx.x & 31);
    __syncthreads();
    const long long T = S[B];
    const int G = (int)min((long long)gridDim.x, T);
    const long long r0 = sk_r0(x, T, G), r1 = sk_r0(x + 1, T, G);
    if (x < G) {
        int lo_ = 0, hi_ = B - 1;  // the request holding r0: largest b with S[b] <= r0
        while (lo_ < hi_) {
            const int mid = (lo_ + hi_ + 1) >> 1;
            if (S[mid] <= r0) lo_ = mid;
            else hi_ = mid - 1;
        }
        for (int b = lo_; b < B && S[b] < r1; ++b) {
            const int seq = seq_lens[b];
            const int lo = window ? max(0, seq - (window - 1)) : 0;
            const long long a = max(r0, (long long)S[b]), e = min(r1, (long long)S[b + 1]);
            attn_dsegT2<P1, NS, PDLW>(b, lo + (int)(a - S[b]), lo + (int)(e - S[b]), qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p,
                          ptab, max_pages, psz, window, inv_freq, sm_scale_qk, part + (size_t)(x + b) * NQH * 66, red_m, red_l);
            __syncthreads();  // shared memory is reused by the next segment
        }
    }
}


// Q K^T (SS) issued without waiting: wgmma.wait_group later (at_wg_wait32 with the same accumulators).
__device__ __forceinline__ void at_wg_qk64ss_issue(float* d, unsigned long long a0, unsigned long long b0,
                                                   unsigned long long a1, unsigned long long b1) {
    const int z = 0;
    asm volatile("{\n.reg .pred pf, pt;\nsetp.ne.b32 pf, %36, %36;\nsetp.eq.b32 pt, %36, %36;\n"
                 "wgmma.fence.sync.aligned;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, pf, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %34, %35, pt, 1, 1;\n"
                 "wgmma.commit_group.sync.aligned;\n}\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
                 : "l"(a0), "l"(b0), "l"(a1), "l"(b1), "r"(z) : "memory");
}
__device__ __forceinline__ void at_wg_wait32(float* d) {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 :: "memory");
}
// P V (RS) issued without waiting.
__device__ __forceinline__ void at_wg_pv8rs_issue(float* d, const unsigned* a0, const unsigned* a1,
                                                  unsigned long long b0, unsigned long long b1) {
    const int z = 0;
    asm volatile("{\n.reg .pred pt;\nsetp.eq.b32 pt, %42, %42;\n"
                 "wgmma.fence.sync.aligned;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, pt, 1, 1;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %41, pt, 1, 1;\n"
                 "wgmma.commit_group.sync.aligned;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]),
                   "l"(b0), "l"(b1), "r"(z) : "memory");
}

template <bool P1, bool PDLW, int VAR>
__device__ __forceinline__ void attn_vsegX(
        int b, int cs, int ce, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ pout) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    constexpr int L = MAXL;
    extern __shared__ __align__(128) unsigned char smem[];
    // VS stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + VR_K;            // VS stages of 64 V rows, 128 B each, chunks swizzled as K's
    unsigned char* Vt = V8 + VR_V8;           // 2 buffers: a stage's values transposed for P V (see vtrans)
    unsigned char* Qs = Vt + VR_VT;           // [j][head][64] E4M3
    unsigned char* Ns = Qs + VR_Q;            // [kind][j][2 heads x 64] E4M3
    unsigned char* Pt = Ns + VR_NEW;          // P tile (1024-byte aligned): warpgroup h's P at head h's 64 bytes

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int seq = seq_lens[b];
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nst = (ce - cs + TS - 1) / TS;
    // Gather role: tokens gi and gi + 32 of the stage, 16-byte chunk gp of their K and V rows (a warp instruction
    // covers four whole 128-byte rows).
    const int gi = tid >> 3, gp = tid & 7;
    const int* pt = ptab + (size_t)b * max_pages;
    auto page_of = [&](int s, int u) -> int {
        const int pos = cs + s * TS + gi + 32 * u;
        return (s < nst && pos < seq && pos < ce) ? pt[pos / psz] : -1;
    };
    // Stage s's rows into ring slot s % VS: cache rows by async copies (chunk c at c ^ (t & 7) in both the
    // K and the V row); a new token's rows from Ns once those exist (newok; place_new covers the first
    // stages); past the chunk end, zero values (P is 0 there, but the transposed tile must not carry NaN
    // bytes into P V).
    // Token i's chunk gp of K and V (both at chunk gp ^ (i & 7) of their rows: wgmma's 128-byte swizzle).
    auto gather_tok = [&](int s, int i, int pg, bool newok) {
        const int pos = cs + s * TS + i, c = gp;
        unsigned char* kd = Ks + (s % VS) * TS * 128 + i * 128 + ((c ^ (i & 7)) << 4);
        unsigned char* vd = V8 + (s % VS) * TS * VROW8 + i * VROW8 + ((c ^ (i & 7)) << 4);
        if (pg >= 0) {
            const long long row = (long long)pg * psz + pos % psz;
            at_cp16(kd, kc + row * 128 + c * 16);
            at_cp16(vd, vc + row * 128 + c * 16);
        } else if (s < nst) {
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            if (pos >= seq && pos < ce) {
                if (!newok) return;
                v0 = *reinterpret_cast<const uint4*>(Ns + (L + pos - seq) * 128 + c * 16);
                *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(Ns + (pos - seq) * 128 + c * 16);
            }
            *reinterpret_cast<uint4*>(vd) = v0;
        }
    };
    auto gather = [&](int s, int pg, int pg1, bool newok) {
        gather_tok(s, gi, pg, newok);
        gather_tok(s, gi + 32, pg1, newok);
    };
    auto place_new = [&](int s) {  // a new token's rows (only), for stages gathered before Ns existed
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int pos = cs + s * TS + gi + 32 * u;
            if (s < nst && pos >= seq && pos < ce) gather_tok(s, gi + 32 * u, -1, true);
        }
    };
    // Stage s's values transposed for P V: Vt buffer s & 1 = [dim][head x 64 k positions] E4M3, 128-byte
    // swizzle (chunk ^ (dim & 7)); k position 16 hg + 4 q + i holds key 16 hg + 8 (i >> 1) + 2 q + (i & 1),
    // the order of the score registers. Warp w: two ldmatrix.x4.trans tiles of 16 keys x 32 dims, each
    // giving a lane 2 keys x 2 dims per matrix, regrouped into four 4-key words by byte permutes.
    auto vtrans = [&](int s) {
        const unsigned char* vsrc = V8 + (s % VS) * TS * VROW8;
        unsigned char* vt = VAR == 2 ? ((s % 3) == 2 ? Pt : Vt + (s % 3) * TS * 128) : Vt + (s & 1) * TS * 128;
        const int tg = lane >> 2, tq = lane & 3, mi = lane >> 3, mr = lane & 7;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int task = warp * 2 + u, hh = task >> 3, hg = (task >> 1) & 3, dgp = task & 1;
            const int key = 16 * hg + 8 * (mi & 1) + mr;
            const int chunk = 4 * hh + 2 * dgp + (mi >> 1);
            unsigned m[4];
            at_ldsm4t(m, vsrc + key * VROW8 + ((chunk ^ (key & 7)) << 4));
            const int oc = 4 * hh + hg, d0 = 32 * dgp + 2 * tg, d2 = d0 + 16;
            *reinterpret_cast<unsigned*>(vt + d0 * 128 + ((oc ^ (d0 & 7)) << 4) + 4 * tq) = at_prmt(m[0], m[1], 0x6420u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1) * 128 + ((oc ^ ((d0 + 1) & 7)) << 4) + 4 * tq) = at_prmt(m[0], m[1], 0x7531u);
            *reinterpret_cast<unsigned*>(vt + d2 * 128 + ((oc ^ (d2 & 7)) << 4) + 4 * tq) = at_prmt(m[2], m[3], 0x6420u);
            *reinterpret_cast<unsigned*>(vt + (d2 + 1) * 128 + ((oc ^ ((d2 + 1) & 7)) << 4) + 4 * tq) = at_prmt(m[2], m[3], 0x7531u);
        }
    };

    // Page ids of the first VS stages; the first VS - 1 stages' gathers go out before the queries are
    // normalized (new-token rows are placed when their stage is widened).
    int pgr0, pgr1, pgr0b, pgr1b;  // page ids of the next 2 stages to gather (stage s + VS - 1 + i in pgr<i>)
    {
        int pgs[VS + 1], pgsb[VS + 1];
        #pragma unroll
        for (int s = 0; s < VS + 1; ++s) {
            pgs[s] = page_of(s, 0);
            pgsb[s] = page_of(s, 1);
        }
        #pragma unroll
        for (int s = 0; s < VS - 1; ++s) {
            gather(s, pgs[s], pgsb[s], false);
            at_commit();
        }
        pgr0 = pgs[VS - 1 + 0];
        pgr1 = pgs[VS - 1 + 1];
        pgr0b = pgsb[VS - 1 + 0];
        pgr1b = pgsb[VS - 1 + 1];
    }

    // Warp w normalizes block token j = w: its 16 queries (RMSNorm, RoPE, E4M3), and its keys and
    // values as the cache stores them (one sin / cos per lane serves all of them).
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    const bool has_new = ce > seq;
    if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");  // a programmatic dependent of the QKV projection: its output from here on
    {
        const int j = warp;
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * row_stride);
        __nv_bfloat162 xs[NQH + 4];
        #pragma unroll
        for (int r = 0; r < NQH + 4; ++r) xs[r] = src[r * (HD / 2) + lane];
        float sn = 0.f, cn = 1.f;
        if (window) sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
        #pragma unroll
        for (int r = 0; r < NQH + 4; ++r) {
            if (r >= NQH && !has_new) break;
            float x0 = __bfloat162float(xs[r].x), x1 = __bfloat162float(xs[r].y);
            if (r < NQH + 2) {  // queries and keys: RMSNorm, RoPE
                float ss = x0 * x0 + x1 * x1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                x0 *= rs;
                x1 *= rs;
                if (window) {  // the normed pair in BF16, then RoPE
                    at_bf16r2(x0, x1);
                    const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
                    x0 = y0;
                    x1 = y1;
                }
                at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
            }
            if (r < NQH) {
                {  // the queries as wgmma A (K-tile-like): row 8 j + g, head group r / 8 at bytes 64 (r / 8) ..
                    const int qrow = 8 * j + (r & 7), qc = 4 * (r >> 3) + (lane >> 3);
                    *reinterpret_cast<unsigned short*>(Qs + qrow * 128 + ((qc ^ (qrow & 7)) << 4) + 2 * (lane & 7)) =
                        (unsigned short)at_f8x2(x0, x1);
                }
            } else {
                const int kind = (r - NQH) >> 1, hh = (r - NQH) & 1;
                const float dv = kind ? vsc : ksc;
                const unsigned short e = (unsigned short)at_f8x2(at_bf16r(x0 / dv), at_bf16r(x1 / dv));
                reinterpret_cast<unsigned short*>(Ns + (kind * L + j) * 128 + hh * HD)[lane] = e;
                const long long row = cache_loc[b * L + j];
                reinterpret_cast<unsigned short*>((kind ? vc : kc) + row * 128 + hh * HD)[lane] = e;
            }
        }
    }

    const int h = warp >> 2, mt = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int j0 = 2 * mt, j1 = j0 + 1;
    const int hi0 = seq + j0, hi1 = seq + j1;
    const int lo0 = window ? hi0 - window + 1 : 0, lo1 = window ? hi1 - window + 1 : 0;
    // Tokens in [safe_lo, safe_hi] need no mask for either of the warp's rows.
    const int safe_lo = lo1, safe_hi = min(hi0, ce - 1);
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f;

    at_wait<VS - 2>();  // stage 0
    at_fence_async();
    __syncthreads();    // everyone's copies of stage 0; the queries and new rows
    if (has_new) {      // the first stages' new-token rows: their gathers went out before Ns existed
        #pragma unroll
        for (int s = 0; s < VS - 1; ++s) place_new(s);
        at_fence_async();
        __syncthreads();
    }
    vtrans(0);
    const unsigned long long qd0 = at_desc(Qs + h * 64, 16, 1024, 1), qd1 = at_desc(Qs + h * 64 + 32, 16, 1024, 1);
    const unsigned long long kd0 = at_desc(Ks + h * 64, 16, 1024, 1), vd0 = at_desc(Vt + h * 64, 16, 1024, 1);
    const unsigned long long vd2 = at_desc(Pt + h * 64, 16, 1024, 1);  // VAR 2: third V^T buffer

    float o[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<VS - 3>();  // stage s + 1 (this thread's copies)
        at_fence_async();   // this thread's cp.async and new-key writes, for wgmma's reads
        __syncthreads();    // everyone's; stage s's FP16 values; stage s - 1's readers are done
        gather(s + VS - 1, pgr0, pgr0b, true);
        at_commit();
        pgr0 = pgr1;
        pgr0b = pgr1b;
        pgr1 = page_of(s + VS + 1, 0);  // used 2 stages from now
        pgr1b = page_of(s + VS + 1, 1);
        const unsigned long long kds = kd0 + (unsigned long long)((s % VS) * (TS * 128 >> 4));  // K slot, head h
        const unsigned long long vds = VAR == 2 ? ((s % 3) == 2 ? vd2 : vd0 + (unsigned long long)((s % 3) * (TS * 128 >> 4)))
                                                : vd0 + (unsigned long long)((s & 1) * (TS * 128 >> 4));  // V^T buffer, head h
        const int base = cs + s * TS;
        float sv[8][4];
        at_wg_qk64ss_issue(&sv[0][0], qd0, kds, qd1, kds + 2);
        if (s + 1 < nst) vtrans(s + 1);  // overlaps the Q K^T wgmma
        at_wg_wait32(&sv[0][0]);         // (VAR 2: also completes the previous stage's P V)
        if (base < safe_lo || base + TS - 1 > safe_hi) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int pos = base + nt * 8 + qq * 2 + e;
                    if (!(pos >= lo0 && pos <= hi0 && pos < ce)) sv[nt][e] = -INFINITY;
                    if (!(pos >= lo1 && pos <= hi1 && pos < ce)) sv[nt][2 + e] = -INFINITY;
                }
        }
        float mx0 = sv[0][0], mx1 = sv[0][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mx0 = fmaxf(mx0, fmaxf(sv[nt][0], sv[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(sv[nt][2], sv[nt][3]));
        }
        // A row's max crosses the lazy-rescale threshold iff one of its lanes' does: the quad reduction only then.
        if (__any_sync(0xffffffffu, mx0 * sc > m0 + 8.f || mx1 * sc > m1 + 8.f)) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float nm0 = fmaxf(m0, mx0 * sc), nm1 = fmaxf(m1, mx1 * sc);
            const float a0 = at_ex2(m0 - nm0), a1 = at_ex2(m1 - nm1);
            m0 = nm0;
            m1 = nm1;
            l0 *= a0;
            l1 *= a1;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                o[n][0] *= a0;
                o[n][1] *= a0;
                o[n][2] *= a1;
                o[n][3] *= a1;
            }
        }
        // P rounded to E4M3 (as FA3's FP8 path rounds it), packed straight from the score registers: k-step t takes
        // n-tiles 4 t .. 4 t + 3, in the key order vtrans gave the values; then stored to the P tile.
        unsigned pa[2][4];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float p[4][4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                p[u][0] = at_ex2(fmaf(sv[4 * t + u][0], sc, -m0));
                p[u][1] = at_ex2(fmaf(sv[4 * t + u][1], sc, -m0));
                p[u][2] = at_ex2(fmaf(sv[4 * t + u][2], sc, -m1));
                p[u][3] = at_ex2(fmaf(sv[4 * t + u][3], sc, -m1));
                l0 += p[u][0] + p[u][1];
                l1 += p[u][2] + p[u][3];
            }
            pa[t][0] = at_f8x4(p[0][0], p[0][1], p[1][0], p[1][1]);
            pa[t][1] = at_f8x4(p[0][2], p[0][3], p[1][2], p[1][3]);
            pa[t][2] = at_f8x4(p[2][0], p[2][1], p[3][0], p[3][1]);
            pa[t][3] = at_f8x4(p[2][2], p[2][3], p[3][2], p[3][3]);
        }
        // P V with P from the registers: word (t, w) holds row gq (+ 8 for odd w), k positions 32 t + 16 (w >> 1) +
        // 4 q .., wgmma's A layout (one register-sourced wgmma per stage: Q K^T reads both operands from shared memory).
        if (VAR == 2) at_wg_pv8rs_issue(&o[0][0], pa[0], pa[1], vds, vds + 2);
        else at_wg_pv8rs(&o[0][0], pa[0], pa[1], vds, vds + 2);
    }
    if (VAR == 2) at_wg_wait32(&o[0][0]);

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float* d0 = pout + (j0 * NQH + h * 8 + gq) * 66;
    float* d1 = pout + (j1 * NQH + h * 8 + gq) * 66;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        *reinterpret_cast<float2*>(d0 + n * 8 + qq * 2) = make_float2(o[n][0], o[n][1]);
        *reinterpret_cast<float2*>(d1 + n * 8 + qq * 2) = make_float2(o[n][2], o[n][3]);
    }
    if (qq == 0) {
        d0[64] = m0;
        d0[65] = l0;
        d1[64] = m1;
        d1[65] = l1;
    }
}

template <bool P1, bool PDLW, int VAR>
__global__ void __launch_bounds__(NTHR, 2) attn_skv_kernelX(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int B, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ part) {
    __shared__ int S[SK_MAXB + 1];
    const int x = (int)blockIdx.x;
    if ((threadIdx.x >> 5) == 0) sk_prefix(S, seq_lens, B, window, threadIdx.x & 31, MAXL);
    __syncthreads();
    const long long T = S[B];
    const int G = (int)min((long long)gridDim.x, T);
    const long long r0 = sk_r0(x, T, G), r1 = sk_r0(x + 1, T, G);
    if (x < G) {
        int lo_ = 0, hi_ = B - 1;
        while (lo_ < hi_) {
            const int mid = (lo_ + hi_ + 1) >> 1;
            if (S[mid] <= r0) lo_ = mid;
            else hi_ = mid - 1;
        }
        for (int b = lo_; b < B && S[b] < r1; ++b) {
            const int seq = seq_lens[b];
            const int lo = window ? max(0, seq - (window - 1)) : 0;
            const long long a = max(r0, (long long)S[b]), e = min(r1, (long long)S[b + 1]);
            attn_vsegX<P1, PDLW, VAR>(b, lo + (int)(a - S[b]), lo + (int)(e - S[b]), qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p,
                      ptab, max_pages, psz, window, inv_freq, sm_scale_qk, part + (size_t)(x + b) * MAXL * NQH * 66);
            __syncthreads();  // shared memory is reused by the next segment
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <bool P1, bool PDLW = false>
__device__ __forceinline__ void attn_item2(
        int b, int c, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, bool trigger, bool fuse, __nv_bfloat16* __restrict__ out) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    extern __shared__ __align__(128) unsigned char smem[];
    // NSD stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + D_K;
    unsigned char* Vh = V8 + D_V8;
    unsigned char* Qs = Vh + SMEM_VH;
    unsigned char* Ns = Qs + D_Q;
    int* Pg = reinterpret_cast<int*>(Ns + D_NEW);
    __shared__ float red_m[NWARP][16], red_l[NWARP][16];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // Projection values first, independent of the cache metadata: query rows r = warp, warp + 8 (r = j * 16 + head)
    // and new-token row warp (j, kind, kv head) for warps below 4 L; and the RoPE frequency.
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    __nv_bfloat162 xq0 = __floats2bfloat162_rn(0.f, 0.f), xq1 = xq0, xn = xq0;
    if (!PDLW) {
        if (warp < L * NQH)
            xq0 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + warp / NQH) * row_stride + (warp % NQH) * HD)[lane];
        if (warp + NWARP < L * NQH)
            xq1 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp + NWARP) / NQH) * row_stride +
                                                          ((warp + NWARP) % NQH) * HD)[lane];
        if (warp < 4 * L)
            xn = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp >> 2)) * row_stride +
                                                         (NQH + 2 * ((warp >> 1) & 1) + (warp & 1)) * HD)[lane];
    }
    const float ifq = inv_freq[lane];
    const int seq = seq_lens[b], total = seq + L;
    const int lo = window ? max(0, seq - (window - 1)) : 0;
    const int cs = lo + c * C, ce = min(cs + C, total);
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nq = L * NQH;
    float* const pout = part + (size_t)(b * NC + c) * L * NQH * 66;
    if (cs >= total) {
        if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = tid; i < nq; i += NTHR) {
            pout[i * 66 + 64] = -1e30f;
            pout[i * 66 + 65] = 0.f;
        }
    } else {

    // Page ids of the chunk's positions.
    const int nst = (ce - cs + TS - 1) / TS;
    const int pg0 = cs / psz, npg = (ce - 1) / psz - pg0 + 1;
    for (int i = tid; i < npg; i += NTHR) Pg[i] = ptab[(size_t)b * max_pages + pg0 + i];

    __syncthreads();  // the page ids, for every thread's gathers

    // Gather: thread (token i = tid / 4, part p = tid % 4) copies 32 B of K and 32 B of V.
    auto gather = [&](int s, bool newok) {
        const int i = tid >> 2, p = tid & 3, pos = cs + s * TS + i;
        unsigned char* kd = Ks + (s % NSD) * TS * 128 + i * 128;
        unsigned char* vd = V8 + (s % NSD) * TS * VROW8 + i * VROW8;
        unsigned char* k0 = kd + ((p ^ (i & 7)) << 4);
        unsigned char* k1 = kd + (((4 + p) ^ (i & 7)) << 4);
        if (pos < seq && pos < ce) {
            const long long row = (long long)Pg[pos / psz - pg0] * psz + pos % psz;
            at_cp16(k0, kc + row * 128 + p * 16);
            at_cp16(k1, kc + row * 128 + 64 + p * 16);
            at_cp16(vd + ((p ^ (i & 7)) << 4), vc + row * 128 + p * 16);
            at_cp16(vd + (((4 + p) ^ (i & 7)) << 4), vc + row * 128 + 64 + p * 16);
        } else if (pos >= ce) {
            // Past the chunk: zero, so masked tokens can't carry NaN bytes into P V.
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(k0) = z;
            *reinterpret_cast<uint4*>(k1) = z;
            *reinterpret_cast<uint4*>(vd + ((p ^ (i & 7)) << 4)) = z;
            *reinterpret_cast<uint4*>(vd + (((4 + p) ^ (i & 7)) << 4)) = z;
        } else if (newok) {
            const unsigned char* nk = Ns + (pos - seq) * 128;
            const unsigned char* nv = Ns + (1 + pos - seq) * 128;
            *reinterpret_cast<uint4*>(k0) = *reinterpret_cast<const uint4*>(nk + p * 16);
            *reinterpret_cast<uint4*>(k1) = *reinterpret_cast<const uint4*>(nk + 64 + p * 16);
            *reinterpret_cast<uint4*>(vd + ((p ^ (i & 7)) << 4)) = *reinterpret_cast<const uint4*>(nv + p * 16);
            *reinterpret_cast<uint4*>(vd + (((4 + p) ^ (i & 7)) << 4)) = *reinterpret_cast<const uint4*>(nv + 64 + p * 16);
        }
    };
    // The first stages go out now; a new token's rows are placed below, once they exist.
    #pragma unroll 1
    for (int s = 0; s < NSD - 1; ++s) {
        if (s < nst) gather(s, false);
        at_commit();
    }

    if (PDLW) {  // a programmatic dependent of the QKV projection: its output from here on
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (warp < L * NQH)
            xq0 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + warp / NQH) * row_stride + (warp % NQH) * HD)[lane];
        if (warp + NWARP < L * NQH)
            xq1 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp + NWARP) / NQH) * row_stride +
                                                          ((warp + NWARP) % NQH) * HD)[lane];
        if (warp < 4 * L)
            xn = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp >> 2)) * row_stride +
                                                         (NQH + 2 * ((warp >> 1) & 1) + (warp & 1)) * HD)[lane];
    }
    // Queries: per (token j, head) a warp normalizes 64 values (2 per lane), RoPE, E4M3.
    for (int r = warp; r < nq; r += NWARP) {
        const int j = r / NQH, h = r % NQH;
        const __nv_bfloat162 x2 = r == warp ? xq0 : r == warp + NWARP ? xq1 :
            reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * row_stride + h * HD)[lane];
        float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
        x0 *= rs;
        x1 *= rs;
        if (window) {  // the normed pair in BF16, then RoPE
            at_bf16r2(x0, x1);
            float sn, cn;
            sincosf((float)(seq + j) * ifq, &sn, &cn);
            const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
            x0 = y0;
            x1 = y1;
        }
        at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
        // wgmma B layout per KV head: [16-byte chunk of dims][8 queries][16 B] (no swizzle).
        *reinterpret_cast<unsigned short*>(Qs + (r >> 3) * 512 + (lane >> 3) * 128 + (r & 7) * 16 + (lane & 7) * 2) =
            (unsigned short)at_f8x2(x0, x1);
    }
    // New tokens in this chunk: keys (RMSNorm, RoPE) and values as the cache stores them.
    const bool has_new = ce > seq;
    if (has_new) {
        for (int r = warp; r < 2 * L * 2; r += NWARP) {  // (j, kind, kv head)
            const int j = r >> 2, kind = (r >> 1) & 1, h = r & 1;
            const __nv_bfloat162 x2 = r == warp ? xn : reinterpret_cast<const __nv_bfloat162*>(
                qkv + (size_t)(b * L + j) * row_stride + (NQH + 2 * kind + h) * HD)[lane];
            float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
            if (kind == 0) {
                float ss = x0 * x0 + x1 * x1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                x0 *= rs;
                x1 *= rs;
                if (window) {  // the normed pair in BF16, then RoPE
                    at_bf16r2(x0, x1);
                    float sn, cn;
                    sincosf((float)(seq + j) * ifq, &sn, &cn);
                    const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
                    x0 = y0;
                    x1 = y1;
                }
                at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                x0 /= ksc;
                x1 /= ksc;
            } else {
                x0 /= vsc;
                x1 /= vsc;
            }
            const unsigned short e = (unsigned short)at_f8x2(at_bf16r(x0), at_bf16r(x1));  // scaled k / v in BF16
            reinterpret_cast<unsigned short*>(Ns + (kind + j) * 128 + h * HD)[lane] = e;
            const long long row = cache_loc[b * L + j];
            reinterpret_cast<unsigned short*>((kind ? vc : kc) + row * 128 + h * HD)[lane] = e;
        }
    }
    at_fence_async();
    __syncthreads();

    if (has_new) {  // the new token's rows in the first stages
        #pragma unroll 1
        for (int s = 0; s < NSD - 1 && s < nst; ++s) {
            const int pos = cs + s * TS + (tid >> 2);
            if (pos >= seq && pos < ce) gather(s, true);
        }
        at_fence_async();
        __syncthreads();
    }

    // Warp roles: KV head h, token slice sl (16 tokens) of each stage. Scores as S^T = K Q^T (16 tokens
    // x the head group's 8 queries: m16n8k32 with the keys as A, no padded rows); P V as O^T = V^T P^T
    // (four m-tiles of 16 dims x 8 queries; P^T's B fragments by movmatrix.trans). A query's reference
    // max moves only when its max grows past it by 2^8 (P stays well inside FP16): lanes compare their
    // own scores and vote before any cross-lane reduction. Masks only on slices that reach the window
    // start, the step's own token or the chunk end.
    const int h = warp >> 2, sl = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int t0 = sl * 16;
    // The head group's queries as wgmma B (dims 0-31 | 32-63): core matrices 128 B apart along K.
    const unsigned long long qd0 = at_desc(Qs + h * 512, 128, 512, 0), qd1 = at_desc(Qs + h * 512 + 256, 128, 512, 0);
    const int lo_t = window ? seq - window + 1 : 0, hi_t = seq;  // the step's token attends [lo_t, hi_t]
    const int safe_lo = lo_t, safe_hi = min(hi_t, ce - 1);
    float o[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // queries 2 qq and 2 qq + 1
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f, isc = 1.f / sc;
    float th0 = -INFINITY, th1 = -INFINITY;  // raw-score thresholds (m + 8) / sc

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<NSD - 2>();
        at_fence_async();  // this thread's cp.async and new-row writes, for wgmma's reads
        __syncthreads();
        if (s + NSD - 1 < nst) gather(s + NSD - 1, true);
        at_commit();
        const unsigned char* kst = Ks + (s % NSD) * TS * 128;
        const int base = cs + s * TS;
        float c4[4];
        at_wg_qk8_issue(c4, at_desc(kst + h * 64, 16, 1024, 1), qd0, at_desc(kst + h * 64 + 32, 16, 1024, 1), qd1);
        if (base + t0 < ce) {  // this warp's 16 tokens of head h to FP16 (its own Vh slice) while the wgmma runs
            const int ti = t0 + (lane >> 1), half = lane & 1;
            const unsigned char* vrow = V8 + (s % NSD) * TS * VROW8 + ti * VROW8;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int c = 4 * h + 2 * half + q;
                const uint4 w = *reinterpret_cast<const uint4*>(vrow + ((c ^ (ti & 7)) << 4));
                const unsigned ws[4] = {w.x, w.y, w.z, w.w};
                uint4 o0, o1;
                o0.x = at_e4m3x2_h2((unsigned short)(ws[0] & 0xffff));
                o0.y = at_e4m3x2_h2((unsigned short)(ws[0] >> 16));
                o0.z = at_e4m3x2_h2((unsigned short)(ws[1] & 0xffff));
                o0.w = at_e4m3x2_h2((unsigned short)(ws[1] >> 16));
                o1.x = at_e4m3x2_h2((unsigned short)(ws[2] & 0xffff));
                o1.y = at_e4m3x2_h2((unsigned short)(ws[2] >> 16));
                o1.z = at_e4m3x2_h2((unsigned short)(ws[3] & 0xffff));
                o1.w = at_e4m3x2_h2((unsigned short)(ws[3] >> 16));
                uint4* dst = reinterpret_cast<uint4*>(Vh + h * TS * VROWH + ti * VROWH + (32 * half + 16 * q) * 2);
                dst[0] = o0;
                dst[1] = o1;
            }
            __syncwarp();
        }
        at_wg_wait4(c4);
        if (base + t0 < ce) {
            if (base + t0 < safe_lo || base + t0 + 15 > safe_hi) {
                const int pA = base + t0 + gq, pB = pA + 8;
                if (!(pA >= lo_t && pA <= hi_t && pA < ce)) c4[0] = c4[1] = -INFINITY;
                if (!(pB >= lo_t && pB <= hi_t && pB < ce)) c4[2] = c4[3] = -INFINITY;
            }
            const float mq0 = fmaxf(c4[0], c4[2]), mq1 = fmaxf(c4[1], c4[3]);
            if (__any_sync(0xffffffffu, mq0 > th0 || mq1 > th1)) {
                float r0 = mq0, r1 = mq1;
                #pragma unroll
                for (int x = 4; x < 32; x <<= 1) {
                    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, x));
                    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, x));
                }
                const float n0 = fmaxf(m0, r0 * sc), n1 = fmaxf(m1, r1 * sc);
                const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
                m0 = n0;
                m1 = n1;
                th0 = (m0 + 8.f) * isc;
                th1 = (m1 + 8.f) * isc;
                l0 *= a0;
                l1 *= a1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    o[n][0] *= a0;
                    o[n][1] *= a1;
                    o[n][2] *= a0;
                    o[n][3] *= a1;
                }
            }
            const float p0 = exp2f(fmaf(c4[0], sc, -m0)), p1 = exp2f(fmaf(c4[1], sc, -m1));
            const float p2 = exp2f(fmaf(c4[2], sc, -m0)), p3 = exp2f(fmaf(c4[3], sc, -m1));
            l0 += p0 + p2;
            l1 += p1 + p3;
            const unsigned pb0 = at_movt(at_h2(p0, p1)), pb1 = at_movt(at_h2(p2, p3));
            const unsigned char* vh = Vh + h * TS * VROWH + t0 * VROWH;
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                unsigned va[4];
                const int mtx = lane >> 3;
                at_ldsm4t(va, vh + ((mtx >> 1) * 8 + (lane & 7)) * VROWH + (mt * 16 + (mtx & 1) * 8) * 2);
                at_mma_f16(o[mt], va, pb0, pb1);
            }
        }
    }

    // The combine kernel (programmatic dependent launch) may start launching while this epilogue runs.
    if (trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // A query's sums are spread over the 8 lanes of its qq; then the token slices of the same head merge.
    #pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    __syncthreads();
    float* ob = reinterpret_cast<float*>(smem);  // [warp][8 queries][64] reusing the K stages
    if (gq == 0) {
        red_m[warp][2 * qq] = m0;
        red_m[warp][2 * qq + 1] = m1;
        red_l[warp][2 * qq] = l0;
        red_l[warp][2 * qq + 1] = l1;
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq] = o[n][0];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq] = o[n][1];
        ob[(warp * 8 + 2 * qq) * HD + n * 16 + gq + 8] = o[n][2];
        ob[(warp * 8 + 2 * qq + 1) * HD + n * 16 + gq + 8] = o[n][3];
    }
    __syncthreads();
    // Output rows (head group hh, query g); thread per (row, 8 dims).
    if (tid < 2 * 8 * 8) {
        const int d8 = tid & 7, g = (tid >> 3) & 7, hh = tid >> 6;
        float M = -1e30f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) M = fmaxf(M, red_m[hh * 4 + s2][g]);
        float lsum = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const int w = hh * 4 + s2;
            const float f = exp2f(red_m[w][g] - M);
            lsum += red_l[w][g] * f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += ob[(w * 8 + g) * HD + d8 * 8 + k] * f;
        }
        float* dst = pout + (hh * 8 + g) * 66;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[d8 * 8 + k] = acc[k];
        if (d8 == 0) {
            dst[64] = M;
            dst[65] = lsum;
        }
    }
    }  // chunk not empty
    if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");  // (empty chunks: before a merge reads the gates)
    if (fuse) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        fm_arrive(b);
        const int n_eff = min(NC, (total - lo + C - 1) / C);
        fm_wait(b, NC);
        fm_merge(part + (size_t)b * NC * L * NQH * 66, (size_t)L * NQH * 66, n_eff, c * (L * NQH) / NC,
                 (c + 1) * (L * NQH) / NC, L, b, qkv, vsc, out, reinterpret_cast<float*>(Ks));
        fm_depart(b, NC);
    }
}

template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_kernelN2(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, __nv_bfloat16* __restrict__ out) {
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_item2<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages,
                            psz, L, window, inv_freq, C, NC, sm_scale_qk, part, items <= (int)gridDim.x, false, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();  // shared memory is reused by the next item
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();  // all have read it before thread 0 claims the next
        if (item >= items) break;
    }
}

template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_kernelE2(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, __nv_bfloat16* __restrict__ out) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_item2<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages, psz, L,
                      window, inv_freq, C, NC, sm_scale_qk, part, false, false, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();
        if (item >= items) break;
    }
}

template <bool P1, int NS, bool PDLW = false>
__device__ __forceinline__ void attn_dsegT3(
        int b, int cs, int ce, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ pout, float (*red_m)[16], float (*red_l)[16]) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    constexpr int L = 1;
    extern __shared__ __align__(128) unsigned char smem[];
    // NS stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + NS * TS * 128;
    unsigned char* Qs = V8 + NS * TS * VROW8;  // (no FP16 V buffer: P V reads the FP8 tile)
    unsigned char* Ns = Qs + D_Q;
    int* Pr = reinterpret_cast<int*>(Ns + D_NEW);  // page-id ring: PR slots of 64 ids (attn_item's page-id area)

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int seq = seq_lens[b];
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nq = L * NQH;
    const int nst = (ce - cs + TS - 1) / TS;
    // Gather role: tokens gi and gi + 32 of the stage, 16-byte chunk gp of their K and V rows (a warp instruction
    // covers four whole 128-byte rows). Page ids: the first NS - 1 stages' from the page table now, later stages'
    // through the shared ring Pr (ids_async: threads 0..63, cached positions only, by cp.async in the commit group of
    // the stage 2 NS - 2 before theirs, so they have landed when their gather goes out).
    const int gi = tid >> 3, gp = tid & 7;
    const int* pt = ptab + (size_t)b * max_pages;
    auto page_of = [&](int s, int u) -> int {
        const int pos = cs + s * TS + gi + 32 * u;
        return (s < nst && pos < seq && pos < ce) ? pt[pos / psz] : -1;
    };
    auto ids_async = [&](int s) {
        const int pos = cs + s * TS + tid;
        if (tid < TS && s < nst && pos < seq && pos < ce) at_cp4(Pr + (s & (PR - 1)) * TS + tid, pt + pos / psz);
    };
    int pgs[NS - 1], pgs1[NS - 1];
    #pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        pgs[s] = page_of(s, 0);
        pgs1[s] = page_of(s, 1);
    }
    // Gather: token i's chunk gp of K (at chunk gp ^ (i & 7) of its row: wgmma's 128-byte swizzle) and of V; a new
    // token's rows only once Ns holds them (newok).
    auto gather_tok = [&](int s, int i, int pg, bool newok) {
        const int pos = cs + s * TS + i, c = gp;
        unsigned char* kd = Ks + (s % NS) * TS * 128 + i * 128 + ((c ^ (i & 7)) << 4);
        unsigned char* vd = V8 + (s % NS) * TS * VROW8 + i * VROW8 + ((c ^ (i & 7)) << 4);  // swizzled as K's
        if (pos < seq && pos < ce) {
            const long long row = (long long)pg * psz + pos % psz;
            at_cp16(kd, kc + row * 128 + c * 16);
            at_cp16(vd, vc + row * 128 + c * 16);
        } else if (pos >= ce) {
            // Past the chunk: zero, so masked tokens can't carry NaN bytes into P V.
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(kd) = z;
            *reinterpret_cast<uint4*>(vd) = z;
        } else if (newok) {
            const unsigned char* nk = Ns + (pos - seq) * 128;
            const unsigned char* nv = Ns + (1 + pos - seq) * 128;
            *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(nk + c * 16);
            *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<const uint4*>(nv + c * 16);
        }
    };
    auto gather = [&](int s, int pg, int pg1, bool newok) {
        gather_tok(s, gi, pg, newok);
        gather_tok(s, gi + 32, pg1, newok);
    };
    if (PDLW) {  // the first stages' cached rows (and ring ids) before the wait; the new token's rows are placed below
        #pragma unroll
        for (int s = 0; s < NS - 1; ++s) {
            if (s < nst) gather(s, pgs[s], pgs1[s], false);
            ids_async(NS - 1 + s);
            at_commit();
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");  // a programmatic dependent of the QKV projection: its output from here on
    }

    // Queries: per (token j, head) a warp normalizes 64 values (2 per lane), RoPE, E4M3.
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    for (int r = warp; r < nq; r += NWARP) {
        const int j = r / NQH, h = r % NQH;
        const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * row_stride + h * HD)[lane];
        float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
        x0 *= rs;
        x1 *= rs;
        if (window) {  // the normed pair in BF16, then RoPE
            at_bf16r2(x0, x1);
            float sn, cn;
            sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
            const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
            x0 = y0;
            x1 = y1;
        }
        at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
        // wgmma B layout per KV head: [16-byte chunk of dims][8 queries][16 B] (no swizzle).
        *reinterpret_cast<unsigned short*>(Qs + (r >> 3) * 512 + (lane >> 3) * 128 + (r & 7) * 16 + (lane & 7) * 2) =
            (unsigned short)at_f8x2(x0, x1);
    }
    // New tokens in this chunk: keys (RMSNorm, RoPE) and values as the cache stores them.
    const bool has_new = ce > seq;
    if (has_new) {
        for (int r = warp; r < 2 * L * 2; r += NWARP) {  // (j, kind, kv head)
            const int j = r >> 2, kind = (r >> 1) & 1, h = r & 1;
            const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162*>(
                qkv + (size_t)(b * L + j) * row_stride + (NQH + 2 * kind + h) * HD)[lane];
            float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
            if (kind == 0) {
                float ss = x0 * x0 + x1 * x1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                x0 *= rs;
                x1 *= rs;
                if (window) {  // the normed pair in BF16, then RoPE
                    at_bf16r2(x0, x1);
                    float sn, cn;
                    sincosf((float)(seq + j) * inv_freq[lane], &sn, &cn);
                    const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
                    x0 = y0;
                    x1 = y1;
                }
                at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                x0 /= ksc;
                x1 /= ksc;
            } else {
                x0 /= vsc;
                x1 /= vsc;
            }
            const unsigned short e = (unsigned short)at_f8x2(at_bf16r(x0), at_bf16r(x1));  // scaled k / v in BF16
            reinterpret_cast<unsigned short*>(Ns + (kind + j) * 128 + h * HD)[lane] = e;
            const long long row = cache_loc[b * L + j];
            reinterpret_cast<unsigned short*>((kind ? vc : kc) + row * 128 + h * HD)[lane] = e;
        }
    }
    at_fence_async();
    __syncthreads();

    if (PDLW) {  // the new token's rows in the first stages, now that Ns holds them
        if (has_new) {
            #pragma unroll
            for (int s = 0; s < NS - 1; ++s) {
                if (s < nst) {
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int pos = cs + s * TS + gi + 32 * u;
                        if (pos >= seq && pos < ce) gather_tok(s, gi + 32 * u, -1, true);
                    }
                }
            }
            at_fence_async();
            __syncthreads();
        }
    } else {  // prologue group k: stage k's rows and the ring's ids of stage NS - 1 + k
        #pragma unroll
        for (int s = 0; s < NS - 1; ++s) {
            if (s < nst) gather(s, pgs[s], pgs1[s], true);
            ids_async(NS - 1 + s);
            at_commit();
        }
    }

    // Warp roles: KV head h, token slice sl (16 tokens) of each stage. Scores as S^T = K Q^T (16 tokens
    // x the head group's 8 queries: m16n8k32 with the keys as A, no padded rows); P V as O^T = V^T P^T
    // (four m-tiles of 16 dims x 8 queries; P^T's B fragments by movmatrix.trans). A query's reference
    // max moves only when its max grows past it by 2^8 (P stays well inside FP16): lanes compare their
    // own scores and vote before any cross-lane reduction. Masks only on slices that reach the window
    // start, the step's own token or the chunk end.
    const int h = warp >> 2, sl = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int t0 = sl * 16;
    // The head group's queries as wgmma B (dims 0-31 | 32-63): core matrices 128 B apart along K.
    const unsigned long long qd0 = at_desc(Qs + h * 512, 128, 512, 0), qd1 = at_desc(Qs + h * 512 + 256, 128, 512, 0);
    const int lo_t = window ? seq - window + 1 : 0, hi_t = seq;  // the step's token attends [lo_t, hi_t]
    const int safe_lo = lo_t, safe_hi = min(hi_t, ce - 1);
    float o[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // queries 2 qq and 2 qq + 1
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f, isc = 1.f / sc;
    float th0 = -INFINITY, th1 = -INFINITY;  // raw-score thresholds (m + 8) / sc

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<NS - 2>();
        at_fence_async();  // this thread's cp.async and new-row writes, for wgmma's reads
        __syncthreads();
        if (s + NS - 1 < nst) {
            const int* sl = Pr + ((s + NS - 1) & (PR - 1)) * TS;  // landed with stage s (waited above)
            gather(s + NS - 1, sl[gi], sl[gi + 32], true);
        }
        ids_async(s + 2 * (NS - 1));
        at_commit();
        const unsigned char* kst = Ks + (s % NS) * TS * 128;
        const int base = cs + s * TS;
        float c4[4];
        at_wg_qk8_issue(c4, at_desc(kst + h * 64, 16, 1024, 1), qd0, at_desc(kst + h * 64 + 32, 16, 1024, 1), qd1);
        at_wg_wait4(c4);
        if (base + t0 < ce) {
            if (base + t0 < safe_lo || base + t0 + 15 > safe_hi) {
                const int pA = base + t0 + gq, pB = pA + 8;
                if (!(pA >= lo_t && pA <= hi_t && pA < ce)) c4[0] = c4[1] = -INFINITY;
                if (!(pB >= lo_t && pB <= hi_t && pB < ce)) c4[2] = c4[3] = -INFINITY;
            }
            const float mq0 = fmaxf(c4[0], c4[2]), mq1 = fmaxf(c4[1], c4[3]);
            if (__any_sync(0xffffffffu, mq0 > th0 || mq1 > th1)) {
                float r0 = mq0, r1 = mq1;
                #pragma unroll
                for (int x = 4; x < 32; x <<= 1) {
                    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, x));
                    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, x));
                }
                const float n0 = fmaxf(m0, r0 * sc), n1 = fmaxf(m1, r1 * sc);
                const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
                m0 = n0;
                m1 = n1;
                th0 = (m0 + 8.f) * isc;
                th1 = (m1 + 8.f) * isc;
                l0 *= a0;
                l1 *= a1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    o[n][0] *= a0;
                    o[n][1] *= a1;
                    o[n][2] *= a0;
                    o[n][3] *= a1;
                }
            }
            const float p0 = exp2f(fmaf(c4[0], sc, -m0)), p1 = exp2f(fmaf(c4[1], sc, -m1));
            const float p2 = exp2f(fmaf(c4[2], sc, -m0)), p3 = exp2f(fmaf(c4[3], sc, -m1));
            l0 += p0 + p2;
            l1 += p1 + p3;
            const unsigned pb0 = at_movt(at_h2(p0, p1)), pb1 = at_movt(at_h2(p2, p3));
            // V^T fragments from the FP8 tile: matrix j of an ldmatrix.x4.trans = tokens t0 + 8 (j & 1) .., dims block
            // 2 pr + (j >> 1) of head h (16 bytes, swizzled chunk); a lane's word = tokens 2 qq, 2 qq + 1 x dims 2 gq,
            // 2 gq + 1; bytes (0, 2) / (1, 3) = 2 tokens of dim 2 gq / 2 gq + 1 -> rows gq / gq + 8 of the m-tile.
            const unsigned char* vst = V8 + (s % NS) * TS * VROW8;
            #pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                const int j = lane >> 3, tok = t0 + (j & 1) * 8 + (lane & 7), chunk = 4 * h + 2 * pr + (j >> 1);
                unsigned m4[4];
                at_ldsm4t(m4, vst + tok * VROW8 + ((chunk ^ (tok & 7)) << 4));
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    unsigned va[4];
                    va[0] = at_e4m3x2_h2((unsigned short)at_prmt(m4[2 * u], 0u, 0x20u));
                    va[1] = at_e4m3x2_h2((unsigned short)at_prmt(m4[2 * u], 0u, 0x31u));
                    va[2] = at_e4m3x2_h2((unsigned short)at_prmt(m4[2 * u + 1], 0u, 0x20u));
                    va[3] = at_e4m3x2_h2((unsigned short)at_prmt(m4[2 * u + 1], 0u, 0x31u));
                    at_mma_f16(o[2 * pr + u], va, pb0, pb1);
                }
            }
        }
    }

    // A query's sums are spread over the 8 lanes of its qq; then the token slices of the same head merge.
    #pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    __syncthreads();
    // [warp][8 queries][OBS] reusing the K stages: rows padded to 68 floats, so the pair stores below hit 32 banks.
    constexpr int OBS = 68;
    float* ob = reinterpret_cast<float*>(smem);
    if (gq == 0) {
        red_m[warp][2 * qq] = m0;
        red_m[warp][2 * qq + 1] = m1;
        red_l[warp][2 * qq] = l0;
        red_l[warp][2 * qq + 1] = l1;
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {  // m-tile rows gq / gq + 8 = dims 2 gq / 2 gq + 1
        *reinterpret_cast<float2*>(ob + (warp * 8 + 2 * qq) * OBS + n * 16 + 2 * gq) = make_float2(o[n][0], o[n][2]);
        *reinterpret_cast<float2*>(ob + (warp * 8 + 2 * qq + 1) * OBS + n * 16 + 2 * gq) = make_float2(o[n][1], o[n][3]);
    }
    __syncthreads();
    // Output rows (head group hh = row / 8, query g = row % 8): warp w merges rows 2 w and 2 w + 1, lane l dims 2 l,
    // 2 l + 1, so each record row goes out as one 256-byte store.
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int row = 2 * warp + u, hh = row >> 3, g = row & 7;
        float M = -1e30f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) M = fmaxf(M, red_m[hh * 4 + s2][g]);
        float lsum = 0.f, a0 = 0.f, a1 = 0.f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const int w = hh * 4 + s2;
            const float f = exp2f(red_m[w][g] - M);
            lsum += red_l[w][g] * f;
            const float2 v = *reinterpret_cast<const float2*>(ob + (w * 8 + g) * OBS + 2 * lane);
            a0 += v.x * f;
            a1 += v.y * f;
        }
        float* dst = pout + row * 66;
        at_st2(dst + 2 * lane, a0, a1);
        if (lane == 0) at_st2(dst + 64, M, lsum);
    }
}

template <bool P1, int NS, int MINB, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, MINB) attn_sk_kernelT3(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int B, int window, const float* __restrict__ inv_freq, float sm_scale_qk,
        float* __restrict__ part) {
    __shared__ int S[SK_MAXB + 1];
    __shared__ float red_m[NWARP][16], red_l[NWARP][16];
    const int x = (int)blockIdx.x;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if ((threadIdx.x >> 5) == 0) sk_prefix(S, seq_lens, B, window, threadIdx.x & 31);
    __syncthreads();
    const long long T = S[B];
    const int G = (int)min((long long)gridDim.x, T);
    const long long r0 = sk_r0(x, T, G), r1 = sk_r0(x + 1, T, G);
    if (x < G) {
        int lo_ = 0, hi_ = B - 1;  // the request holding r0: largest b with S[b] <= r0
        while (lo_ < hi_) {
            const int mid = (lo_ + hi_ + 1) >> 1;
            if (S[mid] <= r0) lo_ = mid;
            else hi_ = mid - 1;
        }
        for (int b = lo_; b < B && S[b] < r1; ++b) {
            const int seq = seq_lens[b];
            const int lo = window ? max(0, seq - (window - 1)) : 0;
            const long long a = max(r0, (long long)S[b]), e = min(r1, (long long)S[b + 1]);
            attn_dsegT3<P1, NS, PDLW>(b, lo + (int)(a - S[b]), lo + (int)(e - S[b]), qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p,
                          ptab, max_pages, psz, window, inv_freq, sm_scale_qk, part + (size_t)(x + b) * NQH * 66, red_m, red_l);
            __syncthreads();  // shared memory is reused by the next segment
        }
    }
}

// attn_sk_kernelT3<NS>'s shared memory: K / V rings (FP8 only), queries, new rows, the page-id ring, 1 KB.
constexpr int smem_skT3(int ns) { return 2 * ns * TS * 128 + D_Q + D_NEW + PR * TS * 4 + 1024; }

template <bool P1, bool PDLW = false>
__device__ __forceinline__ void attn_item3(
        int b, int c, const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz_in, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, bool trigger, bool fuse, __nv_bfloat16* __restrict__ out) {
    const int psz = P1 ? 1 : psz_in;  // page size 1: index math folds

    extern __shared__ __align__(128) unsigned char smem[];
    // NSD stages of 64 K rows, 128 B each, chunks swizzled by t & 7 (wgmma's 128-byte swizzle: 1024-byte atoms)
    unsigned char* Ks = smem + ((1024u - ((unsigned)__cvta_generic_to_shared(smem) & 1023u)) & 1023u);
    unsigned char* V8 = Ks + D_K;
    unsigned char* Vh = V8 + D_V8;
    unsigned char* Qs = Vh + SMEM_VH;
    unsigned char* Ns = Qs + D_Q;
    int* Pg = reinterpret_cast<int*>(Ns + D_NEW);
    __shared__ float red_m[NWARP][16], red_l[NWARP][16];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // Projection values first, independent of the cache metadata: query rows r = warp, warp + 8 (r = j * 16 + head)
    // and new-token row warp (j, kind, kv head) for warps below 4 L; and the RoPE frequency.
    const int row_stride = (2 * NQH + 4) * HD;  // 2304
    __nv_bfloat162 xq0 = __floats2bfloat162_rn(0.f, 0.f), xq1 = xq0, xn = xq0;
    if (!PDLW) {
        if (warp < L * NQH)
            xq0 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + warp / NQH) * row_stride + (warp % NQH) * HD)[lane];
        if (warp + NWARP < L * NQH)
            xq1 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp + NWARP) / NQH) * row_stride +
                                                          ((warp + NWARP) % NQH) * HD)[lane];
        if (warp < 4 * L)
            xn = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp >> 2)) * row_stride +
                                                         (NQH + 2 * ((warp >> 1) & 1) + (warp & 1)) * HD)[lane];
    }
    const float ifq = inv_freq[lane];
    const int seq = seq_lens[b], total = seq + L;
    const int lo = window ? max(0, seq - (window - 1)) : 0;
    const int cs = lo + c * C, ce = min(cs + C, total);
    const float ksc = kscale_p[0], vsc = vscale_p[0];
    const int nq = L * NQH;
    float* const pout = part + (size_t)(b * NC + c) * L * NQH * 66;
    if (cs >= total) {
        if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = tid; i < nq; i += NTHR) {
            pout[i * 66 + 64] = -1e30f;
            pout[i * 66 + 65] = 0.f;
        }
    } else {

    // Page ids of the chunk's positions.
    const int nst = (ce - cs + TS - 1) / TS;
    const int pg0 = cs / psz, npg = (ce - 1) / psz - pg0 + 1;
    for (int i = tid; i < npg; i += NTHR) Pg[i] = ptab[(size_t)b * max_pages + pg0 + i];

    __syncthreads();  // the page ids, for every thread's gathers

    // Gather: thread (token i = tid / 4, part p = tid % 4) copies 32 B of K and 32 B of V.
    auto gather = [&](int s, bool newok) {
        const int i = tid >> 2, p = tid & 3, pos = cs + s * TS + i;
        unsigned char* kd = Ks + (s % NSD) * TS * 128 + i * 128;
        unsigned char* vd = V8 + (s % NSD) * TS * VROW8 + i * VROW8;
        unsigned char* k0 = kd + ((p ^ (i & 7)) << 4);
        unsigned char* k1 = kd + (((4 + p) ^ (i & 7)) << 4);
        if (pos < seq && pos < ce) {
            const long long row = (long long)Pg[pos / psz - pg0] * psz + pos % psz;
            at_cp16(k0, kc + row * 128 + p * 16);
            at_cp16(k1, kc + row * 128 + 64 + p * 16);
            at_cp16(vd + ((p ^ (i & 7)) << 4), vc + row * 128 + p * 16);
            at_cp16(vd + (((4 + p) ^ (i & 7)) << 4), vc + row * 128 + 64 + p * 16);
        } else if (pos >= ce) {
            // Past the chunk: zero, so masked tokens can't carry NaN bytes into P V.
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(k0) = z;
            *reinterpret_cast<uint4*>(k1) = z;
            *reinterpret_cast<uint4*>(vd + ((p ^ (i & 7)) << 4)) = z;
            *reinterpret_cast<uint4*>(vd + (((4 + p) ^ (i & 7)) << 4)) = z;
        } else if (newok) {
            const unsigned char* nk = Ns + (pos - seq) * 128;
            const unsigned char* nv = Ns + (1 + pos - seq) * 128;
            *reinterpret_cast<uint4*>(k0) = *reinterpret_cast<const uint4*>(nk + p * 16);
            *reinterpret_cast<uint4*>(k1) = *reinterpret_cast<const uint4*>(nk + 64 + p * 16);
            *reinterpret_cast<uint4*>(vd + ((p ^ (i & 7)) << 4)) = *reinterpret_cast<const uint4*>(nv + p * 16);
            *reinterpret_cast<uint4*>(vd + (((4 + p) ^ (i & 7)) << 4)) = *reinterpret_cast<const uint4*>(nv + 64 + p * 16);
        }
    };
    // The first stages go out now; a new token's rows are placed below, once they exist.
    #pragma unroll 1
    for (int s = 0; s < NSD - 1; ++s) {
        if (s < nst) gather(s, false);
        at_commit();
    }

    if (PDLW) {  // a programmatic dependent of the QKV projection: its output from here on
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (warp < L * NQH)
            xq0 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + warp / NQH) * row_stride + (warp % NQH) * HD)[lane];
        if (warp + NWARP < L * NQH)
            xq1 = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp + NWARP) / NQH) * row_stride +
                                                          ((warp + NWARP) % NQH) * HD)[lane];
        if (warp < 4 * L)
            xn = reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + (warp >> 2)) * row_stride +
                                                         (NQH + 2 * ((warp >> 1) & 1) + (warp & 1)) * HD)[lane];
    }
    // Queries: per (token j, head) a warp normalizes 64 values (2 per lane), RoPE, E4M3.
    for (int r = warp; r < nq; r += NWARP) {
        const int j = r / NQH, h = r % NQH;
        const __nv_bfloat162 x2 = r == warp ? xq0 : r == warp + NWARP ? xq1 :
            reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * row_stride + h * HD)[lane];
        float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
        x0 *= rs;
        x1 *= rs;
        if (window) {  // the normed pair in BF16, then RoPE
            at_bf16r2(x0, x1);
            float sn, cn;
            sincosf((float)(seq + j) * ifq, &sn, &cn);
            const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
            x0 = y0;
            x1 = y1;
        }
        at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
        // wgmma B layout per KV head: [16-byte chunk of dims][8 queries][16 B] (no swizzle).
        *reinterpret_cast<unsigned short*>(Qs + (r >> 3) * 512 + (lane >> 3) * 128 + (r & 7) * 16 + (lane & 7) * 2) =
            (unsigned short)at_f8x2(x0, x1);
    }
    // New tokens in this chunk: keys (RMSNorm, RoPE) and values as the cache stores them.
    const bool has_new = ce > seq;
    if (has_new) {
        for (int r = warp; r < 2 * L * 2; r += NWARP) {  // (j, kind, kv head)
            const int j = r >> 2, kind = (r >> 1) & 1, h = r & 1;
            const __nv_bfloat162 x2 = r == warp ? xn : reinterpret_cast<const __nv_bfloat162*>(
                qkv + (size_t)(b * L + j) * row_stride + (NQH + 2 * kind + h) * HD)[lane];
            float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
            if (kind == 0) {
                float ss = x0 * x0 + x1 * x1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rs = rsqrtf(ss * (1.f / HD) + 1e-5f);
                x0 *= rs;
                x1 *= rs;
                if (window) {  // the normed pair in BF16, then RoPE
                    at_bf16r2(x0, x1);
                    float sn, cn;
                    sincosf((float)(seq + j) * ifq, &sn, &cn);
                    const float y0 = x0 * cn - x1 * sn, y1 = x0 * sn + x1 * cn;
                    x0 = y0;
                    x1 = y1;
                }
                at_bf16r2(x0, x1);  // the BF16 q / k FusedQKNorm returns
                x0 /= ksc;
                x1 /= ksc;
            } else {
                x0 /= vsc;
                x1 /= vsc;
            }
            const unsigned short e = (unsigned short)at_f8x2(at_bf16r(x0), at_bf16r(x1));  // scaled k / v in BF16
            reinterpret_cast<unsigned short*>(Ns + (kind + j) * 128 + h * HD)[lane] = e;
            const long long row = cache_loc[b * L + j];
            reinterpret_cast<unsigned short*>((kind ? vc : kc) + row * 128 + h * HD)[lane] = e;
        }
    }
    at_fence_async();
    __syncthreads();

    if (has_new) {  // the new token's rows in the first stages
        #pragma unroll 1
        for (int s = 0; s < NSD - 1 && s < nst; ++s) {
            const int pos = cs + s * TS + (tid >> 2);
            if (pos >= seq && pos < ce) gather(s, true);
        }
        at_fence_async();
        __syncthreads();
    }

    // Warp roles: KV head h, token slice sl (16 tokens) of each stage. Scores as S^T = K Q^T (16 tokens
    // x the head group's 8 queries: m16n8k32 with the keys as A, no padded rows); P V as O^T = V^T P^T
    // (four m-tiles of 16 dims x 8 queries; P^T's B fragments by movmatrix.trans). A query's reference
    // max moves only when its max grows past it by 2^8 (P stays well inside FP16): lanes compare their
    // own scores and vote before any cross-lane reduction. Masks only on slices that reach the window
    // start, the step's own token or the chunk end.
    const int h = warp >> 2, sl = warp & 3;  // warpgroup h = KV head h
    const int gq = lane >> 2, qq = lane & 3;
    const int t0 = sl * 16;
    // The head group's queries as wgmma B (dims 0-31 | 32-63): core matrices 128 B apart along K.
    const unsigned long long qd0 = at_desc(Qs + h * 512, 128, 512, 0), qd1 = at_desc(Qs + h * 512 + 256, 128, 512, 0);
    const int lo_t = window ? seq - window + 1 : 0, hi_t = seq;  // the step's token attends [lo_t, hi_t]
    const int safe_lo = lo_t, safe_hi = min(hi_t, ce - 1);
    float o[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        #pragma unroll
        for (int k = 0; k < 4; ++k) o[n][k] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // queries 2 qq and 2 qq + 1
    const float sc = sm_scale_qk * ksc * 1.4426950408889634f, isc = 1.f / sc;
    float th0 = -INFINITY, th1 = -INFINITY;  // raw-score thresholds (m + 8) / sc

    #pragma unroll 1
    for (int s = 0; s < nst; ++s) {
        at_wait<NSD - 2>();
        at_fence_async();  // this thread's cp.async and new-row writes, for wgmma's reads
        __syncthreads();
        if (s + NSD - 1 < nst) gather(s + NSD - 1, true);
        at_commit();
        const unsigned char* kst = Ks + (s % NSD) * TS * 128;
        const int base = cs + s * TS;
        float c4[4];
        at_wg_qk8_issue(c4, at_desc(kst + h * 64, 16, 1024, 1), qd0, at_desc(kst + h * 64 + 32, 16, 1024, 1), qd1);
        at_wg_wait4(c4);
        if (base + t0 < ce) {
            if (base + t0 < safe_lo || base + t0 + 15 > safe_hi) {
                const int pA = base + t0 + gq, pB = pA + 8;
                if (!(pA >= lo_t && pA <= hi_t && pA < ce)) c4[0] = c4[1] = -INFINITY;
                if (!(pB >= lo_t && pB <= hi_t && pB < ce)) c4[2] = c4[3] = -INFINITY;
            }
            const float mq0 = fmaxf(c4[0], c4[2]), mq1 = fmaxf(c4[1], c4[3]);
            if (__any_sync(0xffffffffu, mq0 > th0 || mq1 > th1)) {
                float r0 = mq0, r1 = mq1;
                #pragma unroll
                for (int x = 4; x < 32; x <<= 1) {
                    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, x));
                    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, x));
                }
                const float n0 = fmaxf(m0, r0 * sc), n1 = fmaxf(m1, r1 * sc);
                const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
                m0 = n0;
                m1 = n1;
                th0 = (m0 + 8.f) * isc;
                th1 = (m1 + 8.f) * isc;
                l0 *= a0;
                l1 *= a1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    o[n][0] *= a0;
                    o[n][1] *= a1;
                    o[n][2] *= a0;
                    o[n][3] *= a1;
                }
            }
            const float p0 = exp2f(fmaf(c4[0], sc, -m0)), p1 = exp2f(fmaf(c4[1], sc, -m1));
            const float p2 = exp2f(fmaf(c4[2], sc, -m0)), p3 = exp2f(fmaf(c4[3], sc, -m1));
            l0 += p0 + p2;
            l1 += p1 + p3;
            const unsigned pb0 = at_movt(at_h2(p0, p1)), pb1 = at_movt(at_h2(p2, p3));
            // V^T fragments from the FP8 tile (see attn_dsegT3): rows gq / gq + 8 of m-tile n = dims 16 n + 2 gq / + 1.
            const unsigned char* vst = V8 + (s % NSD) * TS * VROW8;
            #pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                const int j = lane >> 3, tok = t0 + (j & 1) * 8 + (lane & 7), chunk = 4 * h + 2 * pr + (j >> 1);
                unsigned m4[4];
                at_ldsm4t(m4, vst + tok * VROW8 + ((chunk ^ (tok & 7)) << 4));
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    unsigned va[4];
                    va[0] = at_e4m3x2_h2((unsigned short)at_prmt(m4[2 * u], 0u, 0x20u));
                    va[1] = at_e4m3x2_h2((unsigned short)at_prmt(m4[2 * u], 0u, 0x31u));
                    va[2] = at_e4m3x2_h2((unsigned short)at_prmt(m4[2 * u + 1], 0u, 0x20u));
                    va[3] = at_e4m3x2_h2((unsigned short)at_prmt(m4[2 * u + 1], 0u, 0x31u));
                    at_mma_f16(o[2 * pr + u], va, pb0, pb1);
                }
            }
        }
    }

    // The combine kernel (programmatic dependent launch) may start launching while this epilogue runs.
    if (trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // A query's sums are spread over the 8 lanes of its qq; then the token slices of the same head merge.
    #pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    __syncthreads();
    // [warp][8 queries][OBS] reusing the K stages: rows padded to 68 floats, so the pair stores below hit 32 banks.
    constexpr int OBS = 68;
    float* ob = reinterpret_cast<float*>(smem);
    if (gq == 0) {
        red_m[warp][2 * qq] = m0;
        red_m[warp][2 * qq + 1] = m1;
        red_l[warp][2 * qq] = l0;
        red_l[warp][2 * qq + 1] = l1;
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {  // m-tile rows gq / gq + 8 = dims 2 gq / 2 gq + 1
        *reinterpret_cast<float2*>(ob + (warp * 8 + 2 * qq) * OBS + n * 16 + 2 * gq) = make_float2(o[n][0], o[n][2]);
        *reinterpret_cast<float2*>(ob + (warp * 8 + 2 * qq + 1) * OBS + n * 16 + 2 * gq) = make_float2(o[n][1], o[n][3]);
    }
    __syncthreads();
    // Output rows (head group hh = row / 8, query g = row % 8): warp w merges rows 2 w and 2 w + 1, lane l dims 2 l,
    // 2 l + 1, so each record row goes out as one 256-byte store.
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int row = 2 * warp + u, hh = row >> 3, g = row & 7;
        float M = -1e30f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) M = fmaxf(M, red_m[hh * 4 + s2][g]);
        float lsum = 0.f, a0 = 0.f, a1 = 0.f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const int w = hh * 4 + s2;
            const float f = exp2f(red_m[w][g] - M);
            lsum += red_l[w][g] * f;
            const float2 v = *reinterpret_cast<const float2*>(ob + (w * 8 + g) * OBS + 2 * lane);
            a0 += v.x * f;
            a1 += v.y * f;
        }
        float* dst = pout + row * 66;
        at_st2(dst + 2 * lane, a0, a1);
        if (lane == 0) at_st2(dst + 64, M, lsum);
    }
    }  // chunk not empty
    if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");  // (empty chunks: before a merge reads the gates)
    if (fuse) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        fm_arrive(b);
        const int n_eff = min(NC, (total - lo + C - 1) / C);
        fm_wait(b, NC);
        fm_merge(part + (size_t)b * NC * L * NQH * 66, (size_t)L * NQH * 66, n_eff, c * (L * NQH) / NC,
                 (c + 1) * (L * NQH) / NC, L, b, qkv, vsc, out, reinterpret_cast<float*>(Ks));
        fm_depart(b, NC);
    }
}

template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_kernelN3(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, __nv_bfloat16* __restrict__ out) {
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_item3<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages,
                            psz, L, window, inv_freq, C, NC, sm_scale_qk, part, items <= (int)gridDim.x, false, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();  // shared memory is reused by the next item
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();  // all have read it before thread 0 claims the next
        if (item >= items) break;
    }
}

template <bool P1, bool PDLW = false>
__global__ void __launch_bounds__(NTHR, 2) attn_kernelE3(
        const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
        const long long* __restrict__ cache_loc, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
        const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const int* __restrict__ ptab,
        int max_pages, int psz, int L, int window, const float* __restrict__ inv_freq, int C, int NC,
        float sm_scale_qk, float* __restrict__ part, int items, __nv_bfloat16* __restrict__ out) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    __shared__ int s_item;
    int item = blockIdx.x;
    for (;;) {
        attn_item3<P1, PDLW>(item / NC, item % NC, qkv, seq_lens, cache_loc, kc, vc, kscale_p, vscale_p, ptab, max_pages, psz, L,
                      window, inv_freq, C, NC, sm_scale_qk, part, false, false, out);
        if (items <= (int)gridDim.x) break;
        __syncthreads();
        if (threadIdx.x == 0) s_item = (int)gridDim.x + atomicAdd(&g_attn_items, 1);
        __syncthreads();
        item = s_item;
        __syncthreads();
        if (item >= items) break;
    }
}

// Launch a main attention kernel; pdl: as a programmatic dependent of the previous kernel.
template <typename... KArgs, typename... Args>
static void launch_main(bool pdl, void (*kfn)(KArgs...), int grid, int smem, cudaStream_t stream, Args... args) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (!pdl) {
        kfn<<<grid, NTHR, smem, stream>>>(args...);
        return;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(NTHR);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kfn, args...);
}

void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
              torch::Tensor kscale, torch::Tensor vscale, torch::Tensor ptab, int64_t psz, int64_t L, int64_t window,
              torch::Tensor inv_freq, int64_t C, int64_t NC, double sm_scale_qk, torch::Tensor part, torch::Tensor out,
              int64_t cw, int64_t sk) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int B = (int)seq_lens.size(0);
    static int sms = 0;
    if (!sms) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    // cw | 0x10000 (decode layer): the main kernel is launched as a programmatic dependent of the QKV projection (page
    // size 1 only) and waits for it (griddepcontrol.wait) just before its first read of qkv.
    const bool pdl_req = cw > 0 && (cw & 0x10000) != 0 && psz == 1;
    bool pdl = pdl_req;
    if (cw > 0) cw &= 0xFFFF;
    const __nv_bfloat16* q_ = (const __nv_bfloat16*)qkv.data_ptr();
    const int* sl_ = seq_lens.data_ptr<int>();
    const long long* cl_ = (const long long*)cache_loc.data_ptr();
    unsigned char* kc_ = (unsigned char*)kc.data_ptr();
    unsigned char* vc_ = (unsigned char*)vc.data_ptr();
    const float* ks_ = kscale.data_ptr<float>();
    const float* vs_ = vscale.data_ptr<float>();
    const int* pt_ = ptab.data_ptr<int>();
    const int mp_ = (int)ptab.size(1), ps_ = (int)psz, w_ = (int)window;
    const float* if_ = inv_freq.data_ptr<float>();
    const float smq = (float)sm_scale_qk;
    float* part_ = part.data_ptr<float>();
    __nv_bfloat16* out_ = (__nv_bfloat16*)out.data_ptr();
    const int items = B * (int)NC;
    // Fused combine (one wave; at most 24 records per request): chunked verify blocks only; cw = -1: never fused.
    const bool fuse = cw != -1 && L == MAXL && sk == 0 && B <= FM_MAXB && items <= 2 * sms && NC <= 24;
    if (L == MAXL && sk > 0) {
        // Stream-K verify blocks: sk CTAs; part holds (sk + B) x 8 x 16 records.
        const int G = (int)sk;
        auto kfn = pdl ? attn_skv_kernel<true, true> : psz == 1 ? attn_skv_kernel<true> : attn_skv_kernel<false>;
        launch_main(pdl, kfn, G, SMEM_VER + 1024, stream, q_, sl_, cl_, kc_, vc_, ks_, vs_, pt_, mp_, ps_, B, w_, if_, smq,
                    part_);
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((unsigned)(B * MAXL * NQH / 4));
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, attn_skv_combine, (const float*)part_, q_, sl_, vs_, B, w_, G, out_);
        return;
    }
    if (L == 1 && sk > 0) {
        // Stream-K decode steps: 3 CTAs per SM (attn_sk_kernelT3<3, 3>), about 64 attended tokens each at least; the
        // records (G + B) x 16 go to `part` when it holds them, else to a workspace of that size; attn_cx merges.
        const long long cap = (long long)ptab.size(1) * psz;
        const int G = (int)std::max(1LL, std::min((long long)(3 * sms), (cap * B + 63) / 64));
        torch::Tensor wk = part;
        if (part.numel() < (long long)(G + B) * NQH * 66) wk = torch::empty({(long long)(G + B) * NQH * 66}, part.options());
        float* wk_ = wk.data_ptr<float>();
        auto kfn = pdl ? attn_sk_kernelT3<true, 3, 3, true> : psz == 1 ? attn_sk_kernelT3<true, 3, 3>
                                                                 : attn_sk_kernelT3<false, 3, 3>;
        launch_main(pdl, kfn, G, smem_skT3(3), stream, q_, sl_, cl_, kc_, vc_, ks_, vs_, pt_, mp_, ps_, B, w_, if_, smq, wk_);
        launch_cx(true, (G + B - 1) / B + 1, wk, qkv, seq_lens, vscale, B, 1, w_, 64, 1, G, out, stream);
        return;
    }
    // Full layers with more than one CTA per SM: chunks twice as long (part stays big enough: NC only shrinks; attn_item's
    // page-id buffer holds MAXC + 64 ids), and the main kernel's PDL trigger at its start (the combine waits resident).
    const bool early = !fuse && window == 0 && B * NC > sms && 2 * C <= MAXC;
    // Decode sliding windows in chunks of at most 256 tokens on more CTAs than SMs (16 / 32 requests): chunks twice as long
    // (not under PDL: there the attention kernel starts during QKV and the shorter chunks measured faster)
    const bool longer = !pdl_req && L == 1 && window != 0 && B * NC > sms && C <= 256;
    if (early || longer) {
        C *= 2;
        NC = (NC + 1) / 2;
    }
    const int items2 = B * (int)NC;
    const int C_ = (int)C, NC_ = (int)NC, L_ = (int)L;
    // PDL only where it measured a gain (stream-K above, N kernels for decode steps, fused verify blocks).
    pdl = pdl_req && !early && (L == 1 || fuse);
    if (early && L == 1) {
        auto kfn = pdl ? attn_kernelE3<true, true> : psz == 1 ? attn_kernelE3<true> : attn_kernelE3<false>;
        launch_main(pdl, kfn, min(items2, 2 * sms), SMEM_DEC + 1024, stream, q_, sl_, cl_, kc_, vc_, ks_, vs_, pt_, mp_, ps_,
                    L_, w_, if_, C_, NC_, smq, part_, items2, out_);
    } else if (early) {
        auto kfn = pdl ? attn_vkernelE<true, true> : psz == 1 ? attn_vkernelE<true> : attn_vkernelE<false>;
        launch_main(pdl, kfn, min(items2, 2 * sms), SMEM_VER + 1024, stream, q_, sl_, cl_, kc_, vc_, ks_, vs_, pt_, mp_, ps_,
                    w_, if_, C_, NC_, smq, part_, items2, out_);
    } else if (L == 1) {
        auto kfn = pdl ? attn_kernelN3<true, true> : psz == 1 ? attn_kernelN3<true> : attn_kernelN3<false>;
        launch_main(pdl, kfn, min(items2, 2 * sms), SMEM_DEC + 1024, stream, q_, sl_, cl_, kc_, vc_, ks_, vs_, pt_, mp_, ps_,
                    L_, w_, if_, C_, NC_, smq, part_, items2, out_);
    } else if (fuse) {
        auto kfn = pdl ? attn_vkernel<true, true> : psz == 1 ? attn_vkernel<true> : attn_vkernel<false>;
        launch_main(pdl, kfn, min(items, 2 * sms), SMEM_VER + 1024, stream, q_, sl_, cl_, kc_, vc_, ks_, vs_, pt_, mp_, ps_,
                    w_, if_, C_, NC_, smq, part_, items, 1, out_);
        return;
    } else {
        auto kfn = pdl ? attn_vkernelN<true, true> : psz == 1 ? attn_vkernelN<true> : attn_vkernelN<false>;
        launch_main(pdl, kfn, min(items, 2 * sms), SMEM_VER + 1024, stream, q_, sl_, cl_, kc_, vc_, ks_, vs_, pt_, mp_, ps_,
                    w_, if_, C_, NC_, smq, part_, items, out_);
    }
    launch_cx(false, NC_, part, qkv, seq_lens, vscale, B, L_, w_, C_, NC_, 0, out, stream);
}
"""

_ATTN_DECL = ("void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor kc, "
              "torch::Tensor vc, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor ptab, int64_t psz, int64_t L, "
              "int64_t window, torch::Tensor inv_freq, int64_t C, int64_t NC, double sm_scale_qk, torch::Tensor part, "
              "torch::Tensor out, int64_t cw, int64_t sk);")
_EXT = {}
_INV_FREQ = {}
SMS = 132
MAX_CHUNK = 2048


def _ext():
    if "m" not in _EXT:
        from torch.utils.cpp_extension import load_inline
        _EXT["m"] = load_inline(name="okc_attn_a69", cpp_sources=_ATTN_DECL, cuda_sources=_ATTN_CUDA,
                                functions=["attn_run"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _EXT["m"]


def _inv_freq(theta, device):
    key = (theta, str(device))
    if key not in _INV_FREQ:
        if theta:
            _INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))).contiguous()
        else:
            _INV_FREQ[key] = torch.zeros(32, dtype=torch.float, device=device)
    return _INV_FREQ[key]


def _sk_grid(cap, batch):
    """Stream-K CTAs for a decode step: about 64 attended tokens each at least, two per SM at most."""
    return max(1, min(2 * SMS, -(-cap * batch // 64)))


def _chunk(cap, batch, last_takes_rest=False):
    """Tokens per CTA: about one wave of two CTAs per SM, a multiple of 64, at most MAX_CHUNK. With
    last_takes_rest (verify kernel), one chunk fewer per request when the extra one would only spill
    the launch into a second, nearly empty wave; the last chunk then takes the remainder."""
    c = -(-cap * batch // (2 * SMS))
    c = max(64, min(MAX_CHUNK, -(-c // 64) * 64))
    nc = -(-cap // c)
    if last_takes_rest and nc > 1 and batch * (nc - 1) <= 2 * SMS < batch * nc:
        nc -= 1
    return c, nc


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    # Verify blocks through ours up to VERIFY_MAX_BATCH requests, SGLang's FA3 path above.
    if (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) != (16, 2, 64) or length not in (1, 8) \
            or (length == 8 and batch > VERIFY_MAX_BATCH):
        return _fallback(data)
    qkv = data["qkv"].contiguous()
    device = qkv.device
    window, psz = cfg["window"], cfg["page_size"]
    ptab = data["page_table"]
    cap = (window - 1 + length) if window else ptab.shape[1] * psz
    out = torch.empty((batch, length, 16 * 64), dtype=torch.bfloat16, device=device)
    if not window and batch * cap >= SK_MIN_TOKENS and batch <= 256:  # stream-K: balanced full layers
        g = _sk_grid(cap, batch)
        c, nc, sk = 64, 1, g
        part = torch.empty((g + batch) * length * 16 * 66, dtype=torch.float32, device=device)
    else:
        c, nc = _chunk(cap, batch, length == 8)
        sk = 0
        part = torch.empty(batch * nc * length * 16 * 66, dtype=torch.float32, device=device)
    _ext().attn_run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
                    data["v_scale"], ptab, psz, length, window, _inv_freq(cfg["rope_theta"], device), c, nc,
                    cfg["sm_scale"] * cfg["qk_scale_factor"], part, out, 0, sk)
    return out
