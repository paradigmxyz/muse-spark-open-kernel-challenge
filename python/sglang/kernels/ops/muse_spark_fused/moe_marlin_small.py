# SPDX-License-Identifier: Apache-2.0
# Weight and scale decode follows Marlin (Copyright (C) Marlin.2024 Elias Frantar, https://github.com/IST-DASLab/marlin,
# Apache-2.0) as carried in SGLang's kernels/jit/csrc/gemm/marlin (dequant.h, marlin_template.h).
"""Routed experts of one Muse Spark NVFP4 layer for small batches, read straight from stock Marlin's packed tensors.

Nothing is repacked: the kernels read the tensors SGLang's Marlin preparation leaves on MuseSpark1xFp4Experts
(w13_weight / w2_weight int32 [32, K/16, 2N]; the block scales [32, K/16, N], one byte each in Marlin's re-encoded form:
the high byte of half(scale) x 2^7 << 1, decoded by Marlin's kFE4M3fn scale routine; the BF16 global scales x 2^119), so
stock Marlin keeps every other batch size and prefill, and the dispatch can pick per size.

Semantics (Marlin's expert call): for token t and its top-8 experts e on this rank,
    x_t    = pre_expert_norm(hidden[t])                          (SGLang's own module, passed in)
    gate/up = BF16(G_e x_t * gs13_e), BF16(U_e x_t * gs13_e)     (stock: Marlin GEMM1 -> BF16)
    inter  = BF16(silu(gate) * up)                               (stock: silu_and_mul, FP32 inside)
    y_e    = W2_e inter * gs2_e                                  (FP32; stock rounds to BF16)
    out[t] = BF16(sum_k w[t, k] * RMSNorm_eps1e-8(y_e * BF16(1 + post_expert_norm)))   (FP32 inside)
Weights decode with Marlin's own instructions (FP4 -> BF16 bit placement, e5m3 scale decode, BF16 scale products), so
every weight value equals Marlin's. Exact SiLU and norm (expf, IEEE division, 1/sqrtf), no fast-math.

Kernels (one launch chain per call of at most MMAX rows; any M runs as repeated static chains):
  route   : per local expert, the list of its routes (token * 8 + slot) and the local id of every route.
  gemm1   : grid (64 gate blocks, 32 experts); 8 warps: 0-3 the 64 gate rows, 4-7 the matching up rows, each a K
            quarter; one 128-bit load per lane per k16 slab = 4 row tiles (Marlin's fragments), mma.sync m16n8k16 with
            the weights as A and up to 32 tokens as B; fixed-order reduction over the K quarters; SwiGLU epilogue.
  gemm2   : grid (64 blocks of W2 rows, 32 experts); 8 warps, each a K eighth; FP32 y rows.
  combine : per token, post-expert norm and weighted sum over its local routes.
Empty experts exit inside the kernels: static shapes, no host synchronisation, capture safe.
"""
import torch

TOP_K, LOCAL_EXPERTS, HD, ID = 8, 32, 4096, 4096
MMAX = 768  # rows per launch chain (the scratch is sized for it: about 150 MiB)
MAX_ROWS = 256  # default dispatch limit for callers; the probe decides per size
# Kernel variants (the dispatch table picks one per size):
# 0 = route kernel + one CTA per (expert, 64-row block), 32-token tiles, 1-slab prefetch (portable fallback, sm_80+).
# 11 = one persistent kernel for gemm1 and gemm2: blocks claim (live expert, 64-row block) items from a counter,
#      all gemm1 items first, and an expert's gemm2 items start when its gemm1 items are done; weights, scales
#      and x through a per-warp cp.async ring (4 slabs per step); 8- or 16-token tiles; then the combine.
# 12 = 11 with one item per (live expert, 16-token tile, 64-row block) (crowded experts spread over the grid).
# Variants 11 and 12 need about 110 KB of shared memory per block (H100 / H200). Their counters are per process:
# calls run one at a time on a stream (no two concurrent calls of 11 / 12 in one process).
VARIANTS = (0, 11, 12)
_EXT, _SCRATCH = {}, {}


def build(arch=None):
    """The compiled kernels (mma.sync: sm_80 and newer), built once per process; sets the shared-memory attribute."""
    from torch.utils.cpp_extension import load_inline
    import hashlib

    if arch not in _EXT:
        a = arch
        if a is None:
            major, minor = torch.cuda.get_device_capability()
            a = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = hashlib.sha1((_CPP + _CUDA + a).encode()).hexdigest()[:16]
        mod = load_inline(name=f"msf_moe_marlin_small_{tag}", cpp_sources=_CPP, cuda_sources=_CUDA,
                          functions=["mms_run", "mms_init"],
                          extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{a},code=sm_{a}"])
        if arch is None:
            mod.mms_init()
        _EXT[arch] = mod
    return _EXT[arch]


def scratch_bytes(rows=MMAX):
    return 4 * (LOCAL_EXPERTS + LOCAL_EXPERTS * rows + 8 * rows) + 2 * 8 * rows * ID + 4 * 8 * rows * HD


def prepare(device):
    """The kernels and this device's scratch (route lists, BF16 intermediate and FP32 expert rows for MMAX rows:
    about 150 MiB), shared by every layer. Call at load, before capture."""
    device = torch.device(device)
    if device not in _SCRATCH:
        build()
        z = dict(device=device)
        _SCRATCH[device] = (torch.zeros(LOCAL_EXPERTS + LOCAL_EXPERTS * MMAX + 8 * MMAX, dtype=torch.int32, **z),
                            torch.zeros(8 * MMAX * ID, dtype=torch.bfloat16, **z),
                            torch.zeros(8 * MMAX * HD, dtype=torch.float32, **z))
    return _SCRATCH[device]


def state(ex):
    """One layer's kernel arguments: views of stock Marlin's tensors on a MuseSpark1xFp4Experts (no copies)."""
    w13, w2 = ex.w13_weight, ex.w2_weight
    s13, s2 = ex.w13_weight_scale, ex.w2_weight_scale
    g13, g2 = ex.w13_weight_scale_2, ex.w2_weight_scale_2
    want = {"w13": (w13, (LOCAL_EXPERTS, HD // 16, 4 * ID), 4), "w2": (w2, (LOCAL_EXPERTS, ID // 16, 2 * HD), 4),
            "s13": (s13, (LOCAL_EXPERTS, HD // 16, 2 * ID), 1), "s2": (s2, (LOCAL_EXPERTS, ID // 16, HD), 1),
            "g13": (g13, (LOCAL_EXPERTS,), 2), "g2": (g2, (LOCAL_EXPERTS,), 2)}
    for k, (t, shape, size) in want.items():
        if tuple(t.shape) != shape or t.element_size() != size or not t.is_contiguous():
            raise ValueError(f"Marlin tensor {k}: {tuple(t.shape)} {t.dtype}")
    if g13.dtype != torch.bfloat16 or g2.dtype != torch.bfloat16:
        raise ValueError("Marlin global scales must be BF16 (BF16 activations)")
    if getattr(ex, "_post_expert_norm_eps", 1e-8) != 1e-8 or not getattr(ex, "_post_expert_norm_weight_first", True):
        raise ValueError("post-expert norm: eps 1e-8, weight first")
    return {"w13": w13, "s13": s13.view(torch.uint8), "g13": g13, "w2": w2, "s2": s2.view(torch.uint8), "g2": g2,
            "post": ex.post_expert_norm.weight.to(torch.bfloat16).contiguous()}


def run(st, hidden, topk_ids, topk_weights, local_start, pre_norm=None, M=None, variant=0):
    """This rank's routed-expert partial sum [M, 4096] BF16 (the expert call's contract). hidden: [>= M, 4096] BF16
    pooled activation; pre_norm: SGLang's pre_expert_norm module (None when hidden is already normalized);
    topk_ids: [>= M, 8] global ids; topk_weights: [>= M, 8]; variant: one of VARIANTS."""
    M = hidden.shape[0] if M is None else M
    out = torch.empty((M, HD), dtype=torch.bfloat16, device=hidden.device)
    if M == 0:
        return out
    x = hidden[:M]
    x = (pre_norm(x) if pre_norm is not None else x).to(torch.bfloat16).contiguous()
    ids = topk_ids[:M].to(torch.int32).contiguous()
    w = topk_weights[:M].to(torch.float32).contiguous()
    sc = prepare(hidden.device)
    ext = build()
    for a in range(0, M, MMAX):
        b = min(M, a + MMAX)
        ext.mms_run(st["w13"], st["s13"], st["g13"], st["w2"], st["s2"], st["g2"], st["post"], x[a:b], ids[a:b], w[a:b],
                    out[a:b], sc[0], sc[1], sc[2], int(local_start), b - a,
                    int(variant))
    return out


_CPP = r"""
#include <torch/extension.h>
void mms_run(torch::Tensor w13, torch::Tensor s13, torch::Tensor g13, torch::Tensor w2, torch::Tensor s2,
             torch::Tensor g2, torch::Tensor post, torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
             torch::Tensor out, torch::Tensor si, torch::Tensor sinter, torch::Tensor sy, int64_t local_start,
             int64_t M,
             int64_t variant);
void mms_init();
"""

_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace mms {
// Programmatic dependent launch (sm_90+): wait for / release the neighbouring kernels of the chain; no-ops elsewhere.
__device__ __forceinline__ void mms_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void mms_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
constexpr int E = 32, TOPK = 8, HD = 4096, ID = 4096, MMAX = 768;
constexpr int TT = 32, NTT = TT / 8;          // tokens per tile, n8 tiles per token tile
constexpr int NTHR = 256;                       // 8 warps
constexpr int N13 = 2 * ID, N2 = HD;            // rows of W13 (gate | up) and W2
constexpr int S13 = HD / 16, S2 = ID / 16;      // k16 slabs
constexpr int RED_FLOATS = 8 * 4 * NTT * 32 * 4;  // per-warp partial sums: [warp][tile][n8][lane][4]
constexpr int SMEM = RED_FLOATS * 4;            // 64 KB

// Marlin's FP4 (E2M1) -> BF16 bit placement (dequant<nv_bfloat162, kFE2M1f, skip_flop = true>): frag[0], frag[1]
__device__ __forceinline__ void deq_fp4(uint32_t q, uint32_t& f0, uint32_t& f1) {
    const uint32_t o1 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
    q <<= 4;
    const uint32_t o2 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
    f0 = o2;
    f1 = o1;
}
// Marlin's block-scale decode (dequant_fp8_scales<nv_bfloat162, kFE4M3fn>) of its re-encoded scale bytes:
// frag[0], frag[1]
__device__ __forceinline__ void deq_scale(uint32_t q, uint32_t& f0, uint32_t& f1) {
    const uint32_t o1 = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);
    q <<= 8;
    const uint32_t o2 = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);
    f0 = o2;
    f1 = o1;
}
// __hmul2 of a BF16 pair by one BF16 lane of s (half = 0: low, 1: high), as Marlin's scale<>()
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t s, int half) {
    const __nv_bfloat16 sv = reinterpret_cast<const __nv_bfloat162*>(&s)->x;
    const __nv_bfloat16 sh = reinterpret_cast<const __nv_bfloat162*>(&s)->y;
    const __nv_bfloat162 s2 = half ? __nv_bfloat162(sh, sh) : __nv_bfloat162(sv, sv);
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), s2);
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Routes: list[e][pos] = token * 8 + slot for local expert e, cnt[e], lid[route] (-1: not on this rank).
__global__ void __launch_bounds__(1024) route_k(const int* __restrict__ ids, int M, int local_start,
                                                int* __restrict__ cnt, int* __restrict__ list, int* __restrict__ lid) {
    __shared__ int sc[E];
    if (threadIdx.x < E) sc[threadIdx.x] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < M * TOPK; r += blockDim.x) {
        const int l = ids[r] - local_start;
        if (l >= 0 && l < E) {
            // Ids are distinct per token for finite router logits, so pos < M <= MMAX. NaN logits can repeat an id:
            // routes past an expert's MMAX entries are dropped (treated as not local), and the count is clamped.
            const int pos = atomicAdd(&sc[l], 1);
            if (pos < MMAX) list[l * MMAX + pos] = r;
            lid[r] = pos < MMAX ? l : -1;
        } else {
            lid[r] = -1;
        }
    }
    __syncthreads();
    if (threadIdx.x < E) cnt[threadIdx.x] = min(sc[threadIdx.x], MMAX);
}

// One warp's GEMM over k16 slabs [s0, s1) for 4 row tiles (one 64-row block) and up to 32 tokens.
// w: the expert's words, row stride ws (= 2N words per slab); sc: its scale bytes, row stride n (= N);
// blk: 64-row block index; xr[nt]: B-operand row of token 8 nt + g (nullptr past the expert's count);
// ntv: n8 tiles holding at least one token (warp-uniform): the others are skipped.
__device__ __forceinline__ void warp_gemm(const uint32_t* __restrict__ w, const uint8_t* __restrict__ sc, int ws, int n,
                                          int blk, int s0, int s1, const __nv_bfloat16* const* xr, int ntv,
                                          float (&acc)[4][NTT][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][nt][i] = 0.f;
    const uint32_t* wp = w + (size_t)s0 * ws + blk * 128 + 4 * lane;
    const uint8_t* sp = sc + (size_t)s0 * n + 64 * blk + 8 * g;
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(wp));  // next slab's weights and scales are loaded one slab ahead
    uint2 sv = __ldg(reinterpret_cast<const uint2*>(sp));
#pragma unroll 2
    for (int s = s0; s < s1; ++s) {
        const uint4 wc = wv;
        const uint2 scv = sv;
        if (s + 1 < s1) {
            wp += ws;
            sp += n;
            wv = __ldg(reinterpret_cast<const uint4*>(wp));
            sv = __ldg(reinterpret_cast<const uint2*>(sp));
        }
        uint32_t sf[4];
        deq_scale(scv.x, sf[0], sf[1]);
        deq_scale(scv.y, sf[2], sf[3]);
        uint32_t bf[NTT][2];
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
            if (nt < ntv && xr[nt] != nullptr) {
                bf[nt][0] = __ldg(reinterpret_cast<const unsigned int*>(xr[nt] + 16 * s + 2 * t));
                bf[nt][1] = __ldg(reinterpret_cast<const unsigned int*>(xr[nt] + 16 * s + 2 * t + 8));
            } else {
                bf[nt][0] = bf[nt][1] = 0u;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? wc.x : j == 1 ? wc.y : j == 2 ? wc.z : wc.w;
            uint32_t b00, b01, b10, b11;
            deq_fp4(q << 8, b00, b01);  // row g      (k 2t.. | k 2t+8..)
            deq_fp4(q, b10, b11);       // row g + 8
            const uint32_t a0 = bmul(b00, sf[j], 0), a2 = bmul(b01, sf[j], 0);
            const uint32_t a1 = bmul(b10, sf[j], 1), a3 = bmul(b11, sf[j], 1);
#pragma unroll
            for (int nt = 0; nt < NTT; ++nt)
                if (nt < ntv) mma(acc[j][nt], a0, a1, a2, a3, bf[nt][0], bf[nt][1]);
        }
    }
}

__device__ __forceinline__ void store_partial(float* red, const float (&acc)[4][NTT][4]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
            *reinterpret_cast<float4*>(red + ((((warp * 4 + j) * NTT + nt) * 32 + lane) * 4)) =
                make_float4(acc[j][nt][0], acc[j][nt][1], acc[j][nt][2], acc[j][nt][3]);
}

// GEMM1 + SwiGLU: inter[route][64 b + r] for the gate rows 64 b.. and up rows ID + 64 b.. of expert e.
__global__ void __launch_bounds__(NTHR) gemm1_k(const uint32_t* __restrict__ w13, const uint8_t* __restrict__ s13,
                                                const __nv_bfloat16* __restrict__ g13,
                                                const __nv_bfloat16* __restrict__ x, const int* __restrict__ cnt,
                                                const int* __restrict__ list,
                                                __nv_bfloat16* __restrict__ inter) {
    const int b = blockIdx.x, e = blockIdx.y, c = cnt[e];
    if (c == 0) return;
    extern __shared__ float red[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2;
    const int up = warp >> 2, q = warp & 3, blk = up ? ID / 64 + b : b;
    const uint32_t* w = w13 + (size_t)e * S13 * (2 * N13);
    const uint8_t* sc = s13 + (size_t)e * S13 * N13;
    const float gs = __bfloat162float(g13[e]);
    for (int t0 = 0; t0 < c; t0 += TT) {
        const __nv_bfloat16* xr[NTT];
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
            const int idx = t0 + 8 * nt + g;
            xr[nt] = idx < c ? x + (size_t)(list[e * MMAX + idx] >> 3) * HD : nullptr;
        }
        float acc[4][NTT][4];
        warp_gemm(w, sc, 2 * N13, N13, blk, q * (S13 / 4), (q + 1) * (S13 / 4), xr, min(NTT, (c - t0 + 7) / 8), acc);
        store_partial(red, acc);
        __syncthreads();
        // epilogue: 2048 (tile, n8, lane, i) positions of the gate block; the up block is the same position + 4 warps
        for (int p = threadIdx.x; p < 4 * NTT * 32 * 4; p += NTHR) {
            const int i = p & 3, ln = (p >> 2) & 31, nt = (p >> 7) % NTT, j = p / (128 * NTT);
            const int base = ((j * NTT + nt) * 32 + ln) * 4 + i, wstride = 4 * NTT * 32 * 4;
            float sg = 0.f, su = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {  // fixed order over the K quarters
                sg += red[k * wstride + base];
                su += red[(4 + k) * wstride + base];
            }
            const int tok = t0 + 8 * nt + 2 * (ln & 3) + (i & 1);
            if (tok < c) {
                const float gt = __bfloat162float(__float2bfloat16(sg * gs));
                const float uv = __bfloat162float(__float2bfloat16(su * gs));
                const float v = gt / (1.f + expf(-gt)) * uv;
                const int col = 64 * b + 16 * j + (ln >> 2) + 8 * (i >> 1);
                inter[(size_t)list[e * MMAX + tok] * ID + col] = __float2bfloat16(v);
            }
        }
        __syncthreads();
    }
}

// GEMM2: y[route][64 b + r] (FP32) for W2 rows 64 b.. of expert e.
__global__ void __launch_bounds__(NTHR) gemm2_k(const uint32_t* __restrict__ w2, const uint8_t* __restrict__ s2,
                                                const __nv_bfloat16* __restrict__ g2,
                                                const __nv_bfloat16* __restrict__ inter, const int* __restrict__ cnt,
                                                const int* __restrict__ list, float* __restrict__ y) {
    const int b = blockIdx.x, e = blockIdx.y, c = cnt[e];
    if (c == 0) return;
    extern __shared__ float red[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2;
    const uint32_t* w = w2 + (size_t)e * S2 * (2 * N2);
    const uint8_t* sc = s2 + (size_t)e * S2 * N2;
    const float gs = __bfloat162float(g2[e]);
    for (int t0 = 0; t0 < c; t0 += TT) {
        const __nv_bfloat16* xr[NTT];
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
            const int idx = t0 + 8 * nt + g;
            xr[nt] = idx < c ? inter + (size_t)list[e * MMAX + idx] * ID : nullptr;
        }
        float acc[4][NTT][4];
        warp_gemm(w, sc, 2 * N2, N2, b, warp * (S2 / 8), (warp + 1) * (S2 / 8), xr, min(NTT, (c - t0 + 7) / 8), acc);
        store_partial(red, acc);
        __syncthreads();
        for (int p = threadIdx.x; p < 4 * NTT * 32 * 4; p += NTHR) {
            const int i = p & 3, ln = (p >> 2) & 31, nt = (p >> 7) % NTT, j = p / (128 * NTT);
            const int base = ((j * NTT + nt) * 32 + ln) * 4 + i, wstride = 4 * NTT * 32 * 4;
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) s += red[k * wstride + base];  // fixed order over the K eighths
            const int tok = t0 + 8 * nt + 2 * (ln & 3) + (i & 1);
            if (tok < c) {
                const int row = 64 * b + 16 * j + (ln >> 2) + 8 * (i >> 1);
                y[(size_t)list[e * MMAX + tok] * HD + row] = s * gs;
            }
        }
        __syncthreads();
    }
}

// Post-expert norm (weight first, eps 1e-8) and the weighted sum over the token's local routes -> BF16.
__global__ void __launch_bounds__(256) combine_k(const float* __restrict__ y, const int* __restrict__ lid,
                                                 const float* __restrict__ tw, const __nv_bfloat16* __restrict__ post,
                                                 __nv_bfloat16* __restrict__ out) {
    __shared__ float part[8];
    const int tok = blockIdx.x, tid = threadIdx.x;
    float wf[16], acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        wf[i] = __bfloat162float(__float2bfloat16(1.f + __bfloat162float(post[tid * 16 + i])));
        acc[i] = 0.f;
    }
    for (int k = 0; k < TOPK; ++k) {
        const int r = tok * TOPK + k;
        if (lid[r] < 0) continue;  // uniform over the block
        float v[16], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = y[(size_t)r * HD + tid * 16 + i] * wf[i];
            ss += v[i] * v[i];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((tid & 31) == 0) part[tid >> 5] = ss;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[i];
        __syncthreads();
        const float rs = tw[r] * (1.f / sqrtf(tot * (1.f / HD) + 1e-8f));
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] += v[i] * rs;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) out[(size_t)tok * HD + tid * 16 + i] = __float2bfloat16(acc[i]);
}

// Per-warp partial sums of an NTV n8-tile pass: [warp][row tile][n8][lane][4].
template <int NTV>
__device__ __forceinline__ void store_partial_v(float* red, const float (&acc)[4][NTV][4]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int nt = 0; nt < NTV; ++nt)
            *reinterpret_cast<float4*>(red + ((((warp * 4 + j) * NTV + nt) * 32 + lane) * 4)) =
                make_float4(acc[j][nt][0], acc[j][nt][1], acc[j][nt][2], acc[j][nt][3]);
}

// ---- cp.async helpers and the 16-token reduction buffer (variant 8 aliases it with its ring).
constexpr int A_RED = 8 * 4 * 2 * 32 * 4 * 4;            // 32 KB

__device__ __forceinline__ uint32_t s_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

// ---- variants 8 and 9: a persistent grid over live (expert, 64-row block) items; every live expert's route list
// is built once per block (one deterministic pass over the ids); weights, scales and the x / inter fragments
// stream through a per-warp cp.async ring.
constexpr int B_LMAX = 8 * MMAX;                                       // route-list entries per block (all experts)
constexpr int B_LIST = (B_LMAX + 8 * 32 + 32 + 32 + 33 + 32 + 4) * 4;
constexpr int X_SLOT = 512 + 256 + 2 * 256;  // per warp and slab: 16 B weights + 8 B scales a lane, x of 2 n8 tiles
constexpr int G_D = 8, G_G = 4;                                  // variant 8: ring slabs, slabs per step
constexpr int G_RING = 8 * G_D * X_SLOT;
constexpr int G_BIG = G_RING > A_RED ? G_RING : A_RED;
constexpr int BG_SMEM = G_BIG + B_LIST;

// One warp's GEMM over slabs [s0, s1) for one 64-row block: compile-time strides, per-group fill branches and running
// pointers, so a slab costs about its dequant and mma.
template <int NTV, bool G1, int SLT = X_SLOT, int DT = G_D, int GT = G_G>
__device__ __forceinline__ void warp_gemm_l(const uint32_t* __restrict__ w, const uint8_t* __restrict__ sc, int blk,
                                            int s0, int s1, const __nv_bfloat16* const* xr,
                                            float (&acc)[4][NTV][4], uint8_t* rw) {
    constexpr int G = GT, D = DT, DG = D / G, SL = SLT, RB = D * SL;
    constexpr int WSB = (G1 ? 2 * N13 : 2 * N2) * 4;  // bytes per slab of weight words
    constexpr int NSB = G1 ? N13 : N2;                // bytes per slab of scales
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int nt = 0; nt < NTV; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][nt][i] = 0.f;
    const char* gw = reinterpret_cast<const char*>(w + (size_t)s0 * (WSB / 4) + blk * 128 + 4 * lane);
    const char* gs = reinterpret_cast<const char*>(sc + (size_t)s0 * NSB + 64 * blk + 8 * g);
    bool hx[NTV];
#pragma unroll
    for (int nt = 0; nt < NTV; ++nt) hx[nt] = xr[nt] != nullptr;
    bool act[NTV];  // n8 tiles holding at least one token
#pragma unroll
    for (int nt = 0; nt < NTV; ++nt) act[nt] = __any_sync(0xffffffffu, hx[nt]);
    // x chunks: chunk c = 16 nt + 2 r + h holds token 8 nt + r, k 8 h .. 8 h + 7 of the slab (16 B); lane L copies
    // chunks L, L + 32, ...; its row pointer comes from lane 4 r, which holds token 8 nt + r as its own (g = r).
    constexpr int NCH = NTV * 16, CPL = (NCH + 31) / 32;
    const char* gc[CPL];
    bool hc[CPL];
#pragma unroll
    for (int k = 0; k < CPL; ++k) {
        const int c = lane + 32 * k, r = (c & 15) >> 1, h = c & 1;
        unsigned long long pr = 0ull;
#pragma unroll
        for (int nt = 2 * k; nt < 2 * k + 2 && nt < NTV; ++nt) {
            const unsigned long long v = __shfl_sync(0xffffffffu, (unsigned long long)xr[nt], 4 * r);
            if ((c >> 4) == nt) pr = v;
        }
        hc[k] = c < NCH && pr != 0ull;
        gc[k] = hc[k] ? reinterpret_cast<const char*>(pr) + 2 * (16 * s0 + 8 * h) : gw;
    }
    const uint32_t r0 = s_addr(rw);
    const uint32_t dw = r0 + lane * 16, ds = r0 + 512 + lane * 8, dx = r0 + 768 + lane * 16;
    uint32_t fo = 0;  // ring offset of the next group to fill
    auto fill_group = [&]() {
#pragma unroll
        for (int u = 0; u < G; ++u) {
            const uint32_t o = fo + u * SL;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dw + o), "l"(gw + u * WSB) : "memory");
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(ds + o), "l"(gs + u * NSB) : "memory");
#pragma unroll
            for (int k = 0; k < CPL; ++k)
                if (hc[k])
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dx + o + k * 512),
                                 "l"(gc[k] + u * 32) : "memory");
        }
        gw += G * WSB;
        gs += G * NSB;
#pragma unroll
        for (int k = 0; k < CPL; ++k) gc[k] += G * 32;
        fo = fo + G * SL == RB ? 0u : fo + G * SL;
    };
    const int ng = (s1 - s0) / G;  // groups (the K slices are multiples of G slabs)
    int filled = 0;
#pragma unroll 1
    for (int k = 0; k < DG - 1; ++k) {
        if (filled < ng) {
            fill_group();
            ++filled;
        }
        cp_commit();
    }
    int co = 0;
#pragma unroll 1
    for (int k = 0; k < ng; ++k) {
        __syncwarp();  // every lane is done reading the group refilled next
        if (filled < ng) {  // into the group consumed last iteration
            fill_group();
            ++filled;
        }
        cp_commit();
        cp_wait<DG - 1>();
        __syncwarp();  // every lane's chunks of this group have landed
        const uint8_t* d = rw + co;
#pragma unroll
        for (int u = 0; u < G; ++u) {
            const uint8_t* du = d + u * SL;
            const uint4 wc = *reinterpret_cast<const uint4*>(du + lane * 16);
            const uint2 scv = *reinterpret_cast<const uint2*>(du + 512 + lane * 8);
            uint32_t sf[4];
            deq_scale(scv.x, sf[0], sf[1]);
            deq_scale(scv.y, sf[2], sf[3]);
            uint32_t bf[NTV][2];
#pragma unroll
            for (int nt = 0; nt < NTV; ++nt) {
                const uint8_t* xb = du + 768 + nt * 256 + g * 32 + 4 * t;  // token 8 nt + g, k 2t.. and 8 + 2t..
                const uint32_t x0 = *reinterpret_cast<const uint32_t*>(xb);
                const uint32_t x1 = *reinterpret_cast<const uint32_t*>(xb + 16);
                bf[nt][0] = hx[nt] ? x0 : 0u;
                bf[nt][1] = hx[nt] ? x1 : 0u;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = j == 0 ? wc.x : j == 1 ? wc.y : j == 2 ? wc.z : wc.w;
                uint32_t b00, b01, b10, b11;
                deq_fp4(q << 8, b00, b01);
                deq_fp4(q, b10, b11);
                const uint32_t a0 = bmul(b00, sf[j], 0), a2 = bmul(b01, sf[j], 0);
                const uint32_t a1 = bmul(b10, sf[j], 1), a3 = bmul(b11, sf[j], 1);
#pragma unroll
                for (int nt = 0; nt < NTV; ++nt)
                    if (nt < 2 || act[nt]) mma(acc[j][nt], a0, a1, a2, a3, bf[nt][0], bf[nt][1]);
            }
        }
        co = co + G * SL == RB ? 0 : co + G * SL;
    }
    cp_wait<0>();
}

// Block-wide, one pass: every local expert's routes in id order (at most MMAX each) into lst at offs[e]; counts in
// cnts (clamped), live experts in ascending order. Ranks come from __match_any_sync within a warp and a per-chunk warp
// table across warps, so the order is deterministic. With mark, writes lid for every route (kept -> expert, else -1).
__device__ __forceinline__ int all_lists(const int* __restrict__ ids, int M, int ls, int* cnts, int* offs, int* live,
                                         int* lst, int* tbl, int* run, int* __restrict__ lid, bool mark) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < E) cnts[tid] = 0;
    __syncthreads();
    for (int r = tid; r < M * TOPK; r += NTHR) {
        const int l = ids[r] - ls;
        if (l >= 0 && l < E) atomicAdd(&cnts[l], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int o = 0;
        for (int e = 0; e < E; ++e) {
            cnts[e] = cnts[e] < MMAX ? cnts[e] : MMAX;
            offs[e] = o;
            o += cnts[e];
        }
        offs[E] = o;
    }
    if (tid < E) run[tid] = 0;
    __syncthreads();
    for (int r0 = 0; r0 < M * TOPK; r0 += NTHR) {
        tbl[tid] = 0;  // [warp][expert], 8 x 32 = NTHR entries
        __syncthreads();
        const int r = r0 + tid;
        int l = -1;
        if (r < M * TOPK) {
            l = ids[r] - ls;
            if (l < 0 || l >= E) l = -1;
        }
        const unsigned peers = __match_any_sync(0xffffffffu, l);
        const int rk = __popc(peers & ((1u << lane) - 1u));
        if (l >= 0 && rk == 0) tbl[warp * E + l] = __popc(peers);
        __syncthreads();
        if (l >= 0) {
            int pos = run[l] + rk;
            for (int k = 0; k < warp; ++k) pos += tbl[k * E + l];
            if (pos < MMAX) lst[offs[l] + pos] = r;
            if (mark) lid[r] = pos < MMAX ? l : -1;
        } else if (mark && r < M * TOPK) {
            lid[r] = -1;
        }
        __syncthreads();
        if (tid < E) {
            int add = 0;
            for (int k = 0; k < 8; ++k) add += tbl[k * E + tid];
            run[tid] += add;
        }
        __syncthreads();
    }
    int nl = 0;
    for (int e = 0; e < E; ++e)
        if (cnts[e] > 0) {
            if (tid == 0) live[nl] = e;
            ++nl;
        }
    __syncthreads();
    return nl;
}

template <int NTV, bool XR, int G>
__device__ __forceinline__ void item1b(const uint32_t* __restrict__ w, const uint8_t* __restrict__ sc, float gs,
                                       const __nv_bfloat16* __restrict__ x, const int* lst, int c, int b, uint8_t* big,
                                       __nv_bfloat16* __restrict__ inter) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2;
    const int up = warp >> 2, q = warp & 3, blk = up ? ID / 64 + b : b;
    constexpr int TTV = 8 * NTV, POS = 4 * NTV * 32 * 4;
    float* red = reinterpret_cast<float*>(big);
    for (int t0 = 0; t0 < c; t0 += TTV) {
        const __nv_bfloat16* xr[NTV];
#pragma unroll
        for (int nt = 0; nt < NTV; ++nt) {
            const int idx = t0 + 8 * nt + g;
            xr[nt] = idx < c ? x + (size_t)(lst[idx] >> 3) * HD : nullptr;
        }
        float acc[4][NTV][4];
        warp_gemm_l<NTV, true>(w, sc, blk, q * (S13 / 4), (q + 1) * (S13 / 4), xr, acc, big + warp * G_D * X_SLOT);
        __syncthreads();
        store_partial_v<NTV>(red, acc);
        __syncthreads();
        for (int p = threadIdx.x; p < POS; p += NTHR) {
            const int i = p & 3, ln = (p >> 2) & 31, nt = (p >> 7) % NTV, j = p / (128 * NTV);
            const int base = ((j * NTV + nt) * 32 + ln) * 4 + i;
            float sg = 0.f, su = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sg += red[k * POS + base];
                su += red[(4 + k) * POS + base];
            }
            const int tok = t0 + 8 * nt + 2 * (ln & 3) + (i & 1);
            if (tok < c) {
                const float gt = __bfloat162float(__float2bfloat16(sg * gs));
                const float uv = __bfloat162float(__float2bfloat16(su * gs));
                const float v = gt / (1.f + expf(-gt)) * uv;
                const int col = 64 * b + 16 * j + (ln >> 2) + 8 * (i >> 1);
                inter[(size_t)lst[tok] * ID + col] = __float2bfloat16(v);
            }
        }
        __syncthreads();
    }
}

template <int NTV, bool XR, int G>
__device__ __forceinline__ void item2b(const uint32_t* __restrict__ w, const uint8_t* __restrict__ sc, float gs,
                                       const __nv_bfloat16* __restrict__ inter, const int* lst, int c, int b,
                                       uint8_t* big, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2;
    constexpr int TTV = 8 * NTV, POS = 4 * NTV * 32 * 4;
    float* red = reinterpret_cast<float*>(big);
    for (int t0 = 0; t0 < c; t0 += TTV) {
        const __nv_bfloat16* xr[NTV];
#pragma unroll
        for (int nt = 0; nt < NTV; ++nt) {
            const int idx = t0 + 8 * nt + g;
            xr[nt] = idx < c ? inter + (size_t)lst[idx] * ID : nullptr;
        }
        float acc[4][NTV][4];
        warp_gemm_l<NTV, false>(w, sc, b, warp * (S2 / 8), (warp + 1) * (S2 / 8), xr, acc, big + warp * G_D * X_SLOT);
        __syncthreads();
        store_partial_v<NTV>(red, acc);
        __syncthreads();
        for (int p = threadIdx.x; p < POS; p += NTHR) {
            const int i = p & 3, ln = (p >> 2) & 31, nt = (p >> 7) % NTV, j = p / (128 * NTV);
            const int base = ((j * NTV + nt) * 32 + ln) * 4 + i;
            float sacc = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sacc += red[k * POS + base];
            const int tok = t0 + 8 * nt + 2 * (ln & 3) + (i & 1);
            if (tok < c) {
                const int row = 64 * b + 16 * j + (ln >> 2) + 8 * (i >> 1);
                y[(size_t)lst[tok] * HD + row] = sacc * gs;
            }
        }
        __syncthreads();
    }
}


// Variant 10: token tiles per live expert (8 tokens when the expert has at most 8, else 16) and their prefix over the
// live experts in tpre[0..nl] (warp 0 scans; tpre reuses all_lists' table), so each (expert, tile, block) is an item.
__device__ __forceinline__ int tile_tokens(int c) { return c <= 8 ? 8 : 16; }
__device__ __forceinline__ int tile_prefix(int nl, const int* cnts, const int* live, int* tpre) {
    if (threadIdx.x < 32) {
        const int i = threadIdx.x;
        int v = 0;
        if (i < nl) {
            const int c = cnts[live[i]], tt = tile_tokens(c);
            v = (c + tt - 1) / tt;
        }
        int incl = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, incl, o);
            if (i >= o) incl += u;
        }
        if (i < nl) tpre[i] = incl - v;
        if (i == nl - 1) tpre[nl] = incl;
        if (nl == 0 && i == 0) tpre[0] = 0;
    }
    __syncthreads();
    return tpre[nl];
}


// ---- variant 11: gemm1 and gemm2 of variant 8 in one persistent kernel. Items are claimed from g_f_next in order:
// gemm1 items (expert-major, 64 per expert), then gemm2 items; a gemm2 item of expert e waits until e's 64 gemm1
// items are done (g_f_done[e]). The last block to finish resets the counters for the next call.
// Why no block waits forever (variants 11 and 12):
//  1. Items are claimed from one atomic counter in increasing order; gemm1 items have the lowest indices.
//  2. Only gemm2 items wait, each for the gemm1 items of its own expert; a gemm1 item never waits.
//  3. A block claims a gemm2 item only after every gemm1 item has been claimed, i.e. is held by a running block.
//  4. A running block holding a gemm1 item needs nothing from other blocks: it computes, stores, fences and counts
//     in bounded time, even if every other resident block is spinning; so every awaited count is reached.
//  5. Blocks not yet resident only claim later items: no co-residency is assumed.
//  6. The awaited count is computed identically in every block from the same ids, and that many gemm1 items exist.
//  7. The last block out resets the counters after all others have exited (each exits only after a claim past the
//     last item), and launches are ordered on one stream (no programmatic launch): no launch sees stale counters.
//  Assumption: no two calls of variants 11 / 12 run concurrently in one process (the counters are per process).
__device__ int g_f_next = 0, g_f_exit = 0;
__device__ int g_f_done[E];

template <bool XR, int G>
__global__ void __launch_bounds__(NTHR, 1) gemm_f(const uint32_t* __restrict__ w13, const uint8_t* __restrict__ s13,
                                                  const __nv_bfloat16* __restrict__ g13,
                                                  const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ w2,
                                                  const uint8_t* __restrict__ s2, const __nv_bfloat16* __restrict__ g2,
                                                  const int* __restrict__ ids, int M, int ls, int* __restrict__ lid,
                                                  __nv_bfloat16* __restrict__ inter, float* __restrict__ y) {
    extern __shared__ __align__(16) uint8_t sm[];
    int* lst = reinterpret_cast<int*>(sm + G_BIG);
    int* tbl = lst + B_LMAX;
    int* cnts = tbl + 8 * 32;
    int* run = cnts + 32;
    int* offs = run + 32;
    int* live = offs + 33;
    int* claim = live + 32;  // spare word after the live list
    const int nl = all_lists(ids, M, ls, cnts, offs, live, lst, tbl, run, lid, blockIdx.x == 0);
    const int n1 = nl * (ID / 64), n2 = nl * (HD / 64);
    while (true) {
        if (threadIdx.x == 0) *claim = atomicAdd(&g_f_next, 1);
        __syncthreads();
        const int item = *claim;
        __syncthreads();  // every thread has read the claim before thread 0 overwrites it
        if (item >= n1 + n2) break;
        if (item < n1) {
            const int e = live[item / (ID / 64)], b = item % (ID / 64), c = cnts[e];
            const uint32_t* w = w13 + (size_t)e * S13 * (2 * N13);
            const uint8_t* sc = s13 + (size_t)e * S13 * N13;
            const float gs = __bfloat162float(g13[e]);
            if (c <= 8) item1b<1, XR, G>(w, sc, gs, x, lst + offs[e], c, b, sm, inter);
            else item1b<2, XR, G>(w, sc, gs, x, lst + offs[e], c, b, sm, inter);
            __threadfence();  // this block's inter rows are visible device-wide before the count
            __syncthreads();
            if (threadIdx.x == 0) atomicAdd(&g_f_done[e], 1);
        } else {
            const int it = item - n1, e = live[it / (HD / 64)], b = it % (HD / 64), c = cnts[e];
            if (threadIdx.x == 0) {
                while (atomicAdd(&g_f_done[e], 0) < ID / 64) __nanosleep(64);
                __threadfence();
            }
            __syncthreads();
            const uint32_t* w = w2 + (size_t)e * S2 * (2 * N2);
            const uint8_t* sc = s2 + (size_t)e * S2 * N2;
            const float gs = __bfloat162float(g2[e]);
            if (c <= 8) item2b<1, XR, G>(w, sc, gs, inter, lst + offs[e], c, b, sm, y);
            else item2b<2, XR, G>(w, sc, gs, inter, lst + offs[e], c, b, sm, y);
        }
    }
    if (threadIdx.x == 0 && atomicAdd(&g_f_exit, 1) == (int)gridDim.x - 1) {  // last block out: reset for the next call
        for (int e = 0; e < E; ++e) g_f_done[e] = 0;
        g_f_next = 0;
        __threadfence();
        g_f_exit = 0;
    }
}

// ---- variant 12: variant 11 with one item per (live expert, token tile, 64-row block) as variant 10; gemm2 items
// of expert e wait for all of e's gemm1 tile items. Own counters (g_ft_*), same protocol as variant 11.
static_assert(ID / 64 == 64 && HD / 64 == 64, "gemm_ft decodes gemm1 and gemm2 items with one 64-block divisor");
__device__ int g_ft_next = 0, g_ft_exit = 0;
__device__ int g_ft_done[2][E];

template <bool XR, int G>
__global__ void __launch_bounds__(NTHR, 2) gemm_ft(const uint32_t* __restrict__ w13, const uint8_t* __restrict__ s13,
                                                  const __nv_bfloat16* __restrict__ g13,
                                                  const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ w2,
                                                  const uint8_t* __restrict__ s2, const __nv_bfloat16* __restrict__ g2,
                                                  const int* __restrict__ ids, int M, int ls, int* __restrict__ lid,
                                                  __nv_bfloat16* __restrict__ inter, float* __restrict__ y) {
    extern __shared__ __align__(16) uint8_t sm[];
    int* lst = reinterpret_cast<int*>(sm + G_BIG);
    int* tbl = lst + B_LMAX;
    int* cnts = tbl + 8 * 32;
    int* run = cnts + 32;
    int* offs = run + 32;
    int* live = offs + 33;
    int* claim = live + 32;  // spare word after the live list
    const int nl = all_lists(ids, M, ls, cnts, offs, live, lst, tbl, run, lid, blockIdx.x == 0);
    const int ntile = tile_prefix(nl, cnts, live, tbl);  // tbl[0..nl] = tile prefix over the live experts
    const int n1 = ntile * (ID / 64), n2 = ntile * (HD / 64);
    while (true) {
        if (threadIdx.x == 0) *claim = atomicAdd(&g_ft_next, 1);
        __syncthreads();
        const int item = *claim;
        __syncthreads();  // every thread has read the claim before thread 0 overwrites it
        if (item >= n1 + n2) break;
        const bool g1 = item < n1;
        const int it = g1 ? item : item - n1, tile = it / 64, b = it % 64;  // 64 = ID / 64 = HD / 64
        int li = 0;
        while (tbl[li + 1] <= tile) ++li;
        const int e = live[li], c = cnts[e], tt = tile_tokens(c), t0 = (tile - tbl[li]) * tt;
        const int cc = c - t0 < tt ? c - t0 : tt;  // this tile's tokens
        if (g1) {
            const uint32_t* w = w13 + (size_t)e * S13 * (2 * N13);
            const uint8_t* sc = s13 + (size_t)e * S13 * N13;
            const float gs = __bfloat162float(g13[e]);
            if (cc <= 8) item1b<1, XR, G>(w, sc, gs, x, lst + offs[e] + t0, cc, b, sm, inter);
            else item1b<2, XR, G>(w, sc, gs, x, lst + offs[e] + t0, cc, b, sm, inter);
        } else {
            if (threadIdx.x == 0) {
                const int need = (ID / 64) * ((c + tt - 1) / tt);  // e's gemm1 items
                while (atomicAdd(&g_ft_done[0][e], 0) < need) __nanosleep(64);
                __threadfence();
            }
            __syncthreads();
            const uint32_t* w = w2 + (size_t)e * S2 * (2 * N2);
            const uint8_t* sc = s2 + (size_t)e * S2 * N2;
            const float gs = __bfloat162float(g2[e]);
            if (cc <= 8) item2b<1, XR, G>(w, sc, gs, inter, lst + offs[e] + t0, cc, b, sm, y);
            else item2b<2, XR, G>(w, sc, gs, inter, lst + offs[e] + t0, cc, b, sm, y);
        }
        __threadfence();  // this block's rows are visible device-wide before the count
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(&g_ft_done[g1 ? 0 : 1][e], 1);
    }
    if (threadIdx.x == 0 && atomicAdd(&g_ft_exit, 1) == (int)gridDim.x - 1) {  // last block out: reset
        for (int e = 0; e < E; ++e) {
            g_ft_done[0][e] = 0;
            g_ft_done[1][e] = 0;
        }
        g_ft_next = 0;
        __threadfence();
        g_ft_exit = 0;
    }
}

// Combine for variants 8 / 9: per token, post-expert norm and weighted sum over its kept local routes (lid >= 0),
// every route's sum of squares computed in one sweep and one barrier (same expressions and order as combine_k).
// Waits for the previous kernel (programmatic dependent launch) after loading the norm weights.
__global__ void __launch_bounds__(256) combine_p(const float* __restrict__ y, const int* __restrict__ ids, int ls,
                                                 const int* __restrict__ lid, const float* __restrict__ tw,
                                                 const __nv_bfloat16* __restrict__ post,
                                                 __nv_bfloat16* __restrict__ out) {
    __shared__ float part[TOPK][8];
    const int tok = blockIdx.x, tid = threadIdx.x;
    float wf[16], acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        wf[i] = __bfloat162float(__float2bfloat16(1.f + __bfloat162float(post[tid * 16 + i])));
        acc[i] = 0.f;
    }
    mms_pdl_wait();
    bool on[TOPK];
    float ss[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int r = tok * TOPK + k, l = ids[r] - ls;
        on[k] = l >= 0 && l < E && lid[r] >= 0;
        ss[k] = 0.f;
        if (on[k]) {
            const float4* yr = reinterpret_cast<const float4*>(y + (size_t)r * HD + tid * 16);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 yv = yr[q];
                const float v0 = yv.x * wf[4 * q], v1 = yv.y * wf[4 * q + 1], v2 = yv.z * wf[4 * q + 2],
                            v3 = yv.w * wf[4 * q + 3];
                ss[k] += v0 * v0;
                ss[k] += v1 * v1;
                ss[k] += v2 * v2;
                ss[k] += v3 * v3;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
        if ((tid & 31) == 0) part[k][tid >> 5] = ss[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        if (!on[k]) continue;
        const int r = tok * TOPK + k;
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[k][i];
        const float rs = tw[r] * (1.f / sqrtf(tot * (1.f / HD) + 1e-8f));
        const float4* yr = reinterpret_cast<const float4*>(y + (size_t)r * HD + tid * 16);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 yv = yr[q];
            acc[4 * q] += (yv.x * wf[4 * q]) * rs;
            acc[4 * q + 1] += (yv.y * wf[4 * q + 1]) * rs;
            acc[4 * q + 2] += (yv.z * wf[4 * q + 2]) * rs;
            acc[4 * q + 3] += (yv.w * wf[4 * q + 3]) * rs;
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) out[(size_t)tok * HD + tid * 16 + i] = __float2bfloat16(acc[i]);
}
}  // namespace mms

static int g_grid11 = 0, g_grid12 = 0;  // variants 11 / 12

void mms_init() {
    cudaFuncSetAttribute(mms::gemm1_k, cudaFuncAttributeMaxDynamicSharedMemorySize, mms::SMEM);
    cudaFuncSetAttribute(mms::gemm2_k, cudaFuncAttributeMaxDynamicSharedMemorySize, mms::SMEM);
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(mms::gemm_f<true, mms::G_G>, cudaFuncAttributeMaxDynamicSharedMemorySize, mms::BG_SMEM);
    int f0 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&f0, mms::gemm_f<true, mms::G_G>, mms::NTHR, mms::BG_SMEM);
    g_grid11 = sms * f0;  // every block resident at once (persistent grid)
    cudaFuncSetAttribute(mms::gemm_ft<true, mms::G_G>, cudaFuncAttributeMaxDynamicSharedMemorySize, mms::BG_SMEM);
    int f1 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&f1, mms::gemm_ft<true, mms::G_G>, mms::NTHR, mms::BG_SMEM);
    g_grid12 = sms * f1;
    (void)cudaGetLastError();  // variants 8 / 9 need more shared memory than some GPUs have: they report it at launch
}

void mms_run(torch::Tensor w13, torch::Tensor s13, torch::Tensor g13, torch::Tensor w2, torch::Tensor s2,
             torch::Tensor g2, torch::Tensor post, torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
             torch::Tensor out, torch::Tensor si, torch::Tensor sinter, torch::Tensor sy, int64_t local_start,
             int64_t M,
             int64_t variant) {
    using namespace mms;
    TORCH_CHECK(M > 0 && M <= MMAX, "rows per launch chain: 1..768");
    TORCH_CHECK(variant == 0 || variant == 11 || variant == 12, "variant: 0, 11 or 12");
    TORCH_CHECK(x.is_contiguous() && ids.is_contiguous() && tw.is_contiguous() && out.is_contiguous(), "contiguous");
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    int* cnt = si.data_ptr<int>();
    int* list = cnt + E;
    int* lid = list + E * MMAX;
    const auto* bx = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* inter = reinterpret_cast<__nv_bfloat16*>(sinter.data_ptr());
    if (variant == 11 || variant == 12) {
        TORCH_CHECK(g_grid11 > 0 && g_grid12 > 0, "variants 11 / 12 need mms_init and enough shared memory");
        auto kern = variant == 11 ? gemm_f<true, G_G> : gemm_ft<true, G_G>;
        kern<<<variant == 11 ? g_grid11 : g_grid12, NTHR, BG_SMEM, st>>>(
            reinterpret_cast<const uint32_t*>(w13.data_ptr()), reinterpret_cast<const uint8_t*>(s13.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(g13.data_ptr()), bx,
            reinterpret_cast<const uint32_t*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(s2.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr()),
            ids.data_ptr<int>(), (int)M, (int)local_start, lid, inter, sy.data_ptr<float>());
        combine_p<<<(int)M, 256, 0, st>>>(sy.data_ptr<float>(), ids.data_ptr<int>(), (int)local_start, lid,
                                          tw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(post.data_ptr()),
                                          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
        const cudaError_t err11 = cudaGetLastError();
        TORCH_CHECK(err11 == cudaSuccess, "moe_marlin_small launch failed: ", cudaGetErrorString(err11));
        return;
    }
    TORCH_CHECK(variant == 0, "moe_marlin_small: no launch path for variant ", variant);
    route_k<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), (int)M, (int)local_start, cnt, list, lid);
    gemm1_k<<<dim3(ID / 64, E), NTHR, SMEM, st>>>(reinterpret_cast<const uint32_t*>(w13.data_ptr()),
                                                  reinterpret_cast<const uint8_t*>(s13.data_ptr()),
                                                  reinterpret_cast<const __nv_bfloat16*>(g13.data_ptr()), bx, cnt, list,
                                                  inter);
    gemm2_k<<<dim3(HD / 64, E), NTHR, SMEM, st>>>(reinterpret_cast<const uint32_t*>(w2.data_ptr()),
                                                  reinterpret_cast<const uint8_t*>(s2.data_ptr()),
                                                  reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr()), inter, cnt,
                                                  list, sy.data_ptr<float>());
    combine_k<<<(int)M, 256, 0, st>>>(sy.data_ptr<float>(), lid, tw.data_ptr<float>(),
                                      reinterpret_cast<const __nv_bfloat16*>(post.data_ptr()),
                                      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    const cudaError_t err = cudaGetLastError();  // a rejected launch is an error, not a stale result (no sync)
    TORCH_CHECK(err == cudaSuccess, "moe_marlin_small launch failed: ", cudaGetErrorString(err));
}
"""
