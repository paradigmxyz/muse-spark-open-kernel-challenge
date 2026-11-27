# okc: problem=muse_attention_decode
"""Gated attention decode for Muse Spark Open: a split-KV FP8 flash-decoding kernel with the pre and post ops
fused in, and a combine kernel.

  attn_split (CUDA)   one CTA per (request, pair of kv heads, split of the keys). Prologue: per-head RMSNorm
                      (+ interleaved RoPE on sliding layers) of the 16 query heads straight from the fused
                      projection output, rounded to E4M3 as FA3 does; split 0 also normalizes the block's new
                      keys and stores them and the values to the FP8 cache. Main loop: a cp.async ring streams the
                      split's paged cache rows (both kv heads: 128 contiguous bytes per token for K and for V),
                      QK^T on FP8 tensor cores (m16n8k32 e4m3), fp32 online softmax, PV on f16 tensor cores with
                      V converted losslessly from E4M3. The last split also attends the block's new entries
                      (causal inside the block) from shared memory, so no split reads a row being written.
  combine (CUDA)      launched with programmatic dependent launch: merges the splits' (output, log-sum-exp),
                      then per-head RMSNorm x sigmoid(gate), BF16 out.
"""

import os
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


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
NUM_SMS = 132
_BUFS = {}
_INV_FREQ = {}
_EXT = None

CPP_SRC = """
void attn_fwd(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
              torch::Tensor positions, torch::Tensor loc, torch::Tensor k_scale, torch::Tensor v_scale,
              torch::Tensor inv_freq, torch::Tensor part_o, torch::Tensor part_lse, torch::Tensor out,
              int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, bool rope, int64_t S,
              double qk_factor, double sm_scale);
"""
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#define BN 64            // keys per tile
#define NTHREADS 128
#define LOG2E 1.4426950408889634f

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Two E4M3 bytes (lo, hi) -> f16x2 (lo, hi), exact.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t x16) {
    uint32_t d;
    asm("{\n .reg .b16 t;\n mov.b16 t, %1;\n cvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(d) : "h"((unsigned short)x16));
    return d;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint16_t to_e4m3x2(float lo, float hi) {
    return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
// Byte offset of 16-byte chunk c of row r in a [rows][128 B] tile, XOR-swizzled against bank conflicts.
__device__ __forceinline__ int swz(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 4); }

struct Params {
    const __nv_bfloat16* qkv;
    uint8_t* kc;
    uint8_t* vc;
    const int* pt;
    const int* seq_lens;
    const int64_t* positions;
    const int64_t* loc;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;
    float* part_o;
    float* part_lse;
    int pt_stride, page, window, rope, S, HQ, HKV;
    float qk_factor, sm_scale;
};

// sin and cos of x (|x| up to ~2^21) with an accurate reduction to [-pi, pi]; x is the fp32 angle as the
// reference forms it (position * inv_freq).
__device__ __forceinline__ void sincos_acc(float x, float* s, float* c) {
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(-k, 6.28318548202514648f, x);
    r = fmaf(-k, -1.7484555314695172e-7f, r);
    __sincosf(r, s, c);
}
__device__ __forceinline__ uint4 ldg16(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

// 8 consecutive dims (chunk c) of a 64-dim head row; the row's 8 chunks sit in 8 consecutive lanes. RMSNorm
// (when norm) and interleaved RoPE at pos (when rope), times mul, rounded to E4M3: 8 bytes.
__device__ __forceinline__ uint2 norm8(uint4 raw, int c, bool norm, bool rope, float pos, float4 invf, float mul) {
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float x[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(hv[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    float inv = norm ? rsqrtf(ss * (1.f / 64) + 1e-5f) * mul : mul;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    if (rope) {
        float fr[4] = {invf.x, invf.y, invf.z, invf.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sn, cs;
            sincos_acc(pos * fr[i], &sn, &cs);
            float a = x[2 * i] * cs - x[2 * i + 1] * sn, b = x[2 * i] * sn + x[2 * i + 1] * cs;
            x[2 * i] = a; x[2 * i + 1] = b;
        }
    }
    uint2 r;
    r.x = (uint32_t)to_e4m3x2(x[0], x[1]) | ((uint32_t)to_e4m3x2(x[2], x[3]) << 16);
    r.y = (uint32_t)to_e4m3x2(x[4], x[5]) | ((uint32_t)to_e4m3x2(x[6], x[7]) << 16);
    return r;
}

// Prologue shared by the kernels: the CTA's query rows (2 kv heads x QR rows: r = j * 8 + g) and, for the
// splits that need them, the block's new keys and values (units u = ((i * 2 + kh) * 2 + kind) * 8 + c).
template <int L, int NT, int QR>
struct Prologue {
    static constexpr int QU = 2 * QR * 8 / NT;               // query units per thread
    static constexpr int NU = (32 * L + NT - 1) / NT;        // new-entry units per thread
    uint4 qraw[QU];
    float qpos[QU];
    uint4 kvraw[NU];
    float kvpos[NU];
    float4 invf;
    __device__ __forceinline__ void load(const Params& p, int b, int kp, int tid, bool need_new) {
        const int HQ = p.HQ, HKV = p.HKV, ROW = (2 * HQ + 2 * HKV) * 64;
        const int c = tid & 7;
        invf = p.rope ? __ldg(reinterpret_cast<const float4*>(p.inv_freq) + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int k = 0; k < QU; ++k) {
            int u = tid + k * NT, rr = u >> 3, hh = rr / QR, r = rr % QR, j = r >> 3, g = r & 7;
            bool v = j < L;
            qraw[k] = v ? ldg16(p.qkv + (size_t)(b * L + j) * ROW + (kp * 16 + hh * 8 + g) * 64 + c * 8)
                        : make_uint4(0, 0, 0, 0);
            qpos[k] = (v && p.rope) ? (float)__ldg(p.positions + b * L + j) : 0.f;
        }
        #pragma unroll
        for (int k = 0; k < NU; ++k) {
            int u = tid + k * NT, row = u >> 3, kind = row & 1, kh = (row >> 1) & 1, i = row >> 2;
            bool v = need_new && u < 32 * L;
            kvraw[k] = v ? ldg16(p.qkv + (size_t)(b * L + i) * ROW + (kind ? HQ + HKV : HQ) * 64 + (kp * 2 + kh) * 64 + c * 8)
                         : make_uint4(0, 0, 0, 0);
            kvpos[k] = (v && p.rope) ? (float)__ldg(p.positions + b * L + i) : 0.f;
        }
    }
    // Queries to sQ ([2][QR][64] E4M3, normalized without the qk factor, as FA3 takes them).
    __device__ __forceinline__ void queries(const Params& p, int tid, uint8_t* sQ) {
        #pragma unroll
        for (int k = 0; k < QU; ++k) {
            int u = tid + k * NT, rr = u >> 3, c = u & 7;
            uint2 q8 = norm8(qraw[k], c, true, p.rope, qpos[k], invf, 1.f);
            *reinterpret_cast<uint2*>(sQ + rr * 64 + c * 8) = q8;
        }
    }
    // The new entries as stored (E4M3); split 0 writes them to the cache.
    __device__ __forceinline__ void new_entries(const Params& p, int b, int kp, int tid, bool store, float ksc,
                                                float vsc, uint2* out) {
        const int CROW = p.HKV * 64;
        #pragma unroll
        for (int k = 0; k < NU; ++k) {
            int u = tid + k * NT, row = u >> 3, c = u & 7, kind = row & 1, kh = (row >> 1) & 1, i = row >> 2;
            if (NU * NT > 32 * L && u >= 32 * L) continue;   // whole warps
            uint2 e = kind ? norm8(kvraw[k], c, false, false, 0.f, invf, 1.f / vsc)
                           : norm8(kvraw[k], c, true, p.rope, kvpos[k], invf, 1.f / ksc);
            out[k] = e;
            if (store) {
                int64_t crow = p.loc[b * L + i];
                uint8_t* dst = (kind ? p.vc : p.kc) + crow * CROW + (kp * 2 + kh) * 64 + c * 8;
                *reinterpret_cast<uint2*>(dst) = e;
            }
        }
    }
    // Writes the new entries into a zeroed [BN][128] K / V tile pair (rows i < L).
    __device__ __forceinline__ void to_tile(int tid, const uint2* e, uint8_t* nk, uint8_t* nv) {
        #pragma unroll
        for (int k = 0; k < NU; ++k) {
            int u = tid + k * NT, row = u >> 3, c = u & 7, kind = row & 1, kh = (row >> 1) & 1, i = row >> 2;
            if (NU * NT > 32 * L && u >= 32 * L) continue;
            int col = kh * 64 + c * 8;
            *reinterpret_cast<uint2*>((kind ? nv : nk) + swz(i, col >> 4) + (col & 15)) = e[k];
        }
    }
};

__device__ __forceinline__ uint32_t f32x2_to_f16x2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ uint32_t ex2_f16x2(uint32_t x) {
    uint32_t y;
    asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool valid) {
    int sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}

template <int L> struct Cfg {
    static constexpr int MT = (L * 8 + 15) / 16;          // m16 tiles per kv head
    static constexpr bool DEC = MT == 1;                  // decode: 2 warps per head split each tile's keys
    static constexpr int NW = DEC ? 4 : 2 * MT;           // warps
    static constexpr int NT = NW * 32;
    static constexpr int KW = DEC ? BN / 2 : BN;          // keys per warp per tile
    static constexpr bool VSMEM = !DEC;                   // V converted to f16 in shared memory once per tile
};

#define NSTAGE 4          // K/V ring stages (verify kernel)
#ifndef DNS
#define DNS 4             // K/V ring stages (decode kernel)
#endif
#define NIDX 16           // page-index ring slots (tiles), fetched a ring's depth ahead of the K/V ring
#define RESCALE 8.0f      // lazy rescale: the running max may lag the true one by up to 2^8

// L: block tokens (<= 8). Rows of one kv head: r = j * 8 + g (token j, head g of the group).
template <int L, bool PAGE1>
__global__ void __launch_bounds__(Cfg<L>::NT) attn_split(Params p) {
    using C = Cfg<L>;
    constexpr int MT = C::MT, NT = C::NT, KW = C::KW, NT8 = KW / 8;
    constexpr int STAGE = BN * 128;
    constexpr int RPP = NT / 8;                    // rows per cp.async pass
    constexpr int PASSES = (BN + RPP - 1) / RPP;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* sK = smem;                            // [DNS][BN][128] E4M3
    uint8_t* sV = sK + DNS * STAGE;             // [DNS][BN][128] E4M3
    uint8_t* sQ = sV + DNS * STAGE;             // [2][MT*16][64] E4M3
    int* sI = reinterpret_cast<int*>(sQ + 2 * MT * 16 * 64);   // [NIDX][BN]
    uint8_t* sH = reinterpret_cast<uint8_t*>(sI + NIDX * BN);  // [BN][256] f16 V (VSMEM)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int split = blockIdx.x, kp = blockIdx.y, b = blockIdx.z;
    const int S = p.S, HQ = p.HQ, HKV = p.HKV;
    const int ROW = (2 * HQ + 2 * HKV) * 64;
    const int CROW = HKV * 64;
    const int seq = p.seq_lens[b];
    const int W = p.window;

    const int lo = W > 0 ? max(seq - W + 1, 0) : 0;
    const int n = seq - lo;
    const int chunk = ((n + S - 1) / S + BN - 1) / BN * BN;
    const int start = lo + split * chunk;
    const int end = min(start + chunk, seq);
    const int ntiles = start < end ? (end - start + BN - 1) / BN : 0;

    // cp.async assignment: chunk tc of rows tr * RPT + [0, RPT).
    constexpr int RPT = BN * 8 / NT;
    const int tc = tid & 7, tr = tid >> 3;
    const int* ptb = p.pt + (size_t)b * p.pt_stride;
    const uint8_t* kbase = p.kc + kp * 128 + tc * 16;
    const uint8_t* vbase = p.vc + kp * 128 + tc * 16;
    uint32_t sdst[RPT];
    #pragma unroll
    for (int i = 0; i < RPT; ++i) sdst[i] = smem_u32(sK) + swz(tr * RPT + i, tc);
    // Page indices of tile t -> ring slot (PAGE1: one cache row per position, contiguous in the table).
    auto fetch_idx = [&](int t) {
        if (PAGE1 && t < ntiles && tid < BN) {
            int pos = start + t * BN + tid;
            cp_async4(smem_u32(sI + (t % NIDX) * BN + tid), ptb + (pos < end ? pos : start), pos < end);
        }
    };
    auto issue = [&](int t) {
        if (t < ntiles) {
            const uint32_t so = (t % DNS) * STAGE;
            const int pos0 = start + t * BN + tr * RPT;
            int rows[RPT];
            if (PAGE1) {
                if (RPT == 4) {
                    int4 r4 = *reinterpret_cast<const int4*>(sI + (t % NIDX) * BN + tr * RPT);
                    rows[0] = r4.x; rows[1] = r4.y; rows[2] = r4.z; rows[3] = r4.w;
                } else {
                    #pragma unroll
                    for (int i = 0; i < RPT; ++i) rows[i] = sI[(t % NIDX) * BN + tr * RPT + i];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < RPT; ++i) {
                    int pos = min(pos0 + i, end - 1);
                    rows[i] = __ldg(ptb + pos / p.page) * p.page + pos % p.page;
                }
            }
            #pragma unroll
            for (int i = 0; i < RPT; ++i) {
                bool v = pos0 + i < end;
                size_t off = v ? (size_t)(unsigned)rows[i] * CROW : 0;
                cp_async16(sdst[i] + so, kbase + off, v);
                cp_async16(sdst[i] + so + DNS * STAGE, vbase + off, v);
            }
        }
        fetch_idx(t + DNS);
        cp_commit();
    };
    for (int t = 0; t < DNS; ++t) fetch_idx(t);
    cp_commit();
    const bool need_new = split == 0 || split == S - 1;
    Prologue<L, NT, MT * 16> pro;
    pro.load(p, b, kp, tid, need_new);
    const float ksc = *p.k_scale, vsc = *p.v_scale;
    cp_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < DNS - 1; ++t) issue(t);
    pro.queries(p, tid, sQ);
    uint2 newe[Prologue<L, NT, MT * 16>::NU];
    if (need_new) pro.new_entries(p, b, kp, tid, split == 0, ksc, vsc, newe);
    __syncthreads();

    // Warp roles.
    const int hh = C::DEC ? warp >> 1 : warp / MT;
    const int mt = C::DEC ? 0 : warp % MT;
    const int kofs = C::DEC ? (warp & 1) * KW : 0;
    const int g = lane >> 2, qd = lane & 3;
    uint32_t qf[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const uint8_t* base = sQ + hh * (MT * 16 * 64) + mt * 16 * 64 + ks * 32 + qd * 4;
        qf[ks][0] = *reinterpret_cast<const uint32_t*>(base + g * 64);
        qf[ks][1] = *reinterpret_cast<const uint32_t*>(base + (g + 8) * 64);
        qf[ks][2] = *reinterpret_cast<const uint32_t*>(base + g * 64 + 16);
        qf[ks][3] = *reinterpret_cast<const uint32_t*>(base + (g + 8) * 64 + 16);
    }
    // f16 query fragments over the permuted dims: step i covers dims 16 i + {4q, 4q+1} (k = 2q, 2q+1) and
    // 16 i + {4q+2, 4q+3} (k = 2q+8, 2q+9).
    uint32_t qh[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t lo = qf[i >> 1][(i & 1) * 2], hi = qf[i >> 1][(i & 1) * 2 + 1];   // rows g, g + 8
        qh[i][0] = e4m3x2_to_f16x2(lo & 0xffff);
        qh[i][1] = e4m3x2_to_f16x2(hi & 0xffff);
        qh[i][2] = e4m3x2_to_f16x2(lo >> 16);
        qh[i][3] = e4m3x2_to_f16x2(hi >> 16);
    }
    // This thread's rows: g (e = 0) -> token 2 mt, g + 8 (e = 1) -> token 2 mt + 1.
    const float scale2 = p.qk_factor * p.sm_scale * ksc * LOG2E;
    int rlo[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        int j = 2 * mt + e;
        rlo[e] = j >= L ? INT_MAX : (W > 0 ? seq + j - W + 1 : INT_MIN);
    }
    constexpr bool PAD1 = L == 1;               // row g + 8 is padding everywhere

    float acc[8][4], lacc[4];
    float mu[2] = {-INFINITY, -INFINITY};       // running max (log2 units), may lag by < RESCALE
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    lacc[0] = lacc[1] = lacc[2] = lacc[3] = 0.f;
    const uint32_t ONES = 0x3C003C00u;

    auto convert_v = [&](const uint8_t* vt) {
        for (int u = tid; u < BN * 8; u += NT) {
            int r = u >> 3, c = u & 7;
            uint4 x = *reinterpret_cast<const uint4*>(vt + swz(r, c));
            uint32_t w[4] = {x.x, x.y, x.z, x.w};
            uint32_t h[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[2 * i] = e4m3x2_to_f16x2(w[i] & 0xffff);
                h[2 * i + 1] = e4m3x2_to_f16x2(w[i] >> 16);
            }
            *reinterpret_cast<uint4*>(sH + r * 256 + (((2 * c) ^ (r & 7)) << 4)) = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(sH + r * 256 + (((2 * c + 1) ^ (r & 7)) << 4)) = make_uint4(h[4], h[5], h[6], h[7]);
        }
    };

    // One tile: keys [kofs, kofs + KW). mode 0: no mask; 1: cache mask (position base + k < kend and >= the
    // row's lower bound); 2: new-entry mask (k <= token, k < L).
    auto tile = [&](auto MODE, const uint8_t* kt, const uint8_t* vt, int base, int kend) {
        constexpr int mode = decltype(MODE)::value;
        float s[NT8][4];
        #pragma unroll
        for (int nt = 0; nt < NT8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        #pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
            int r = kofs + nt * 8 + (lane & 7);
            uint32_t b0, b1, b2, b3;
            ldsm_x4(smem_u32(kt + swz(r, hh * 4 + (lane >> 3))), b0, b1, b2, b3);
            // b0: dims 4q..4q+3 of [0,16), b1: of [16,32), b2, b3: the same in [32,64). f16 k16 steps over a
            // permutation of the dims, matched by qh.
            uint32_t bk[4] = {b0, b1, b2, b3};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                mma_f16(s[nt], qh[i], e4m3x2_to_f16x2(bk[i] & 0xffff), e4m3x2_to_f16x2(bk[i] >> 16));
        }
        float mx[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int nt = 0; nt < NT8; ++nt)
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int e = c >> 1;
                if (PAD1 && e) continue;
                if constexpr (mode != 0) {
                    int k = kofs + nt * 8 + qd * 2 + (c & 1);
                    bool ok;
                    if constexpr (mode == 1) { int pos = base + k; ok = pos < kend && pos >= rlo[e]; }
                    else ok = k < L && k <= 2 * mt + e;
                    s[nt][c] = ok ? s[nt][c] : -INFINITY;
                }
                mx[e] = fmaxf(mx[e], s[nt][c]);
            }
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 1));
            mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 2));
            mx[e] *= scale2;
        }
        bool grow = mx[0] > mu[0] + RESCALE || (!PAD1 && mx[1] > mu[1] + RESCALE);
        if (__any_sync(0xffffffff, grow)) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                float mn = fmaxf(mu[e], mx[e]);
                float alpha = mn == -INFINITY ? 1.f : fast_exp2(mu[e] - mn);
                mu[e] = mn;
                #pragma unroll
                for (int i = 0; i < 8; ++i) { acc[i][2 * e] *= alpha; acc[i][2 * e + 1] *= alpha; }
                lacc[2 * e] *= alpha; lacc[2 * e + 1] *= alpha;
            }
        }
        float nm[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e) nm[e] = mu[e] == -INFINITY ? 0.f : -mu[e];
        uint32_t pp[NT8][2];
        #pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
            pp[nt][0] = ex2_f16x2(f32x2_to_f16x2(fmaf(s[nt][0], scale2, nm[0]), fmaf(s[nt][1], scale2, nm[0])));
            pp[nt][1] = PAD1 ? 0u : ex2_f16x2(f32x2_to_f16x2(fmaf(s[nt][2], scale2, nm[1]),
                                                               fmaf(s[nt][3], scale2, nm[1])));
        }
        #pragma unroll
        for (int ks = 0; ks < NT8 / 2; ++ks) {
            uint32_t pa[4] = {pp[2 * ks][0], pp[2 * ks][1], pp[2 * ks + 1][0], pp[2 * ks + 1][1]};
            mma_f16(lacc, pa, ONES, ONES);
            if (C::VSMEM) {
                int r = kofs + ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                #pragma unroll
                for (int d16 = 0; d16 < 4; ++d16) {
                    uint32_t b0, b1, b2, b3;
                    int c = hh * 8 + d16 * 2 + (lane >> 4);
                    ldsm_x4_t(smem_u32(sH + r * 256 + ((c ^ (r & 7)) << 4)), b0, b1, b2, b3);
                    mma_f16(acc[2 * d16], pa, b0, b1);
                    mma_f16(acc[2 * d16 + 1], pa, b2, b3);
                }
            } else {
                int r = kofs + ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                #pragma unroll
                for (int gp = 0; gp < 2; ++gp) {
                    uint32_t x0, x1, x2, x3;
                    ldsm_x4_t(smem_u32(vt + swz(r, hh * 4 + gp * 2 + (lane >> 4))), x0, x1, x2, x3);
                    uint32_t xs[2][2] = {{x0, x1}, {x2, x3}};
                    #pragma unroll
                    for (int h16 = 0; h16 < 2; ++h16)
                        #pragma unroll
                        for (int par = 0; par < 2; ++par) {
                            uint32_t sel = par ? 0x0031 : 0x0020;
                            uint32_t b0 = e4m3x2_to_f16x2(__byte_perm(xs[h16][0], 0, sel));
                            uint32_t b1 = e4m3x2_to_f16x2(__byte_perm(xs[h16][1], 0, sel));
                            mma_f16(acc[(gp * 2 + h16) * 2 + par], pa, b0, b1);
                        }
                }
            }
        }
    };

    for (int t = 0; t < ntiles; ++t) {
        cp_wait<DNS - 2>();
        __syncthreads();
        int st = t % DNS;
        if (C::VSMEM) convert_v(sV + st * STAGE);
        issue(t + DNS - 1);
        if (C::VSMEM) __syncthreads();
        int base = start + t * BN;
        bool need = base + BN > end || (W > 0 && base < seq + (L - 1) - W + 1);
        if (need) tile(std::integral_constant<int, 1>(), sK + st * STAGE, sV + st * STAGE, base, end);
        else tile(std::integral_constant<int, 0>(), sK + st * STAGE, sV + st * STAGE, base, end);
    }
    cp_wait<0>();
    asm volatile("griddepcontrol.launch_dependents;\n" ::);

    // The block's new keys and values: split 0 stores them to the cache, the last split attends them.
    if (split == S - 1) {
        __syncthreads();
        uint8_t* nk = sK;          // stage 0 reused: rows [0, L) new, the rest zero
        uint8_t* nv = sV;
        for (int i = tid; i < BN * 8; i += NT) {
            *reinterpret_cast<uint4*>(nk + i * 16) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(nv + i * 16) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        pro.to_tile(tid, newe, nk, nv);
        __syncthreads();
        tile(std::integral_constant<int, 2>(), nk, nv, 0, 0);
    }

    float lrow[2] = {lacc[0], lacc[2]};
    if (C::DEC) {
        // Merge the two key halves of each head through shared memory.
        __syncthreads();
        float* red = reinterpret_cast<float*>(smem);   // [2 heads][32 lanes][8*4 acc + 4]
        float* mine = red + (hh * 32 + lane) * 36;
        if (warp & 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int c = 0; c < 4; ++c) mine[4 * i + c] = acc[i][c];
            mine[32] = mu[0]; mine[33] = mu[1];
            mine[34] = lrow[0]; mine[35] = lrow[1];
        }
        __syncthreads();
        if (warp & 1) return;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            float m1 = mine[32 + e], l1 = mine[34 + e];
            float mn = fmaxf(mu[e], m1);
            float a0 = mn == -INFINITY ? 0.f : fast_exp2(mu[e] - mn);
            float a1 = mn == -INFINITY ? 0.f : fast_exp2(m1 - mn);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int c = 2 * e; c < 2 * e + 2; ++c) acc[i][c] = acc[i][c] * a0 + mine[4 * i + c] * a1;
            lrow[e] = lrow[e] * a0 + l1 * a1;
            mu[e] = mn;
        }
    }
    // Partial outputs: O / l and log2-sum-exp per (token, q head, split).
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        int j = 2 * mt + e;
        if (j >= L) continue;
        int h = kp * 16 + hh * 8 + g;
        size_t hr = ((size_t)(b * L + j) * HQ + h) * S + split;
        float l = lrow[e];
        float il = l > 0.f ? vsc / l : 0.f;
        float* o = p.part_o + hr * 64;
        #pragma unroll
        for (int ot = 0; ot < 8; ++ot) {
            if (C::VSMEM) {
                *reinterpret_cast<float2*>(o + ot * 8 + 2 * qd) = make_float2(acc[ot][2 * e] * il, acc[ot][2 * e + 1] * il);
            } else {
                int d0 = (ot >> 1) * 16 + (ot & 1);
                o[d0 + 4 * qd] = acc[ot][2 * e] * il;
                o[d0 + 4 * qd + 2] = acc[ot][2 * e + 1] * il;
            }
        }
        if (qd == 0) p.part_lse[hr] = l > 0.f ? mu[e] + __log2f(l) : -INFINITY;
    }
}

template <int L, bool PAGE1>
static void launch_split(const Params& p, int B, cudaStream_t st) {
    using C = Cfg<L>;
    size_t smem = 2 * DNS * BN * 128 + 2 * C::MT * 16 * 64 + NIDX * BN * 4 + (C::VSMEM ? BN * 256 : 0);
    auto kern = attn_split<L, PAGE1>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    dim3 grid(p.S, p.HKV / 2, B);
    kern<<<grid, C::NT, smem, st>>>(p);
}

// ---- Verify blocks (3 <= L <= 8): one warpgroup per kv head, M = 64 rows (8 tokens x 8 heads) on wgmma. ----
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
    uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
    d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
    d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
    d |= (uint64_t)1 << 62;   // 128-byte swizzle
    return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// S[64 x 64] (+)= Q[64 x 32] (registers, E4M3) x K[64 keys x 32] (smem, K-major, E4M3).
__device__ __forceinline__ void wg_qk(float* d, const uint32_t* a, uint64_t desc, int acc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
        "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// O[64 x 72] += P[64 x 16] (registers, f16) x [V | 1][16 keys x 72] (smem, MN-major, f16).
__device__ __forceinline__ void wg_pv(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
        "%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

#define WG_NT 256
#define WG_SMEM (2 * NSTAGE * BN * 128 + 4 * BN * 128 + 2 * 64 * 64 + 2 * NIDX * BN * 4 + 1024)

template <int L, bool PAGE1>
__global__ void __launch_bounds__(WG_NT, 2) attn_wg(Params p) {
    constexpr int NT = WG_NT, STAGE = BN * 128, RPP = NT / 8, PASSES = BN / RPP;
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);   // 1024B-aligned for the swizzle
    uint8_t* sK = smem;                            // [NSTAGE][BN][128] E4M3, 128B-swizzled
    uint8_t* sV = sK + NSTAGE * STAGE;             // [NSTAGE][BN][128] E4M3
    uint8_t* sH = sV + NSTAGE * STAGE;             // per head: [BN][64] f16 V plane, then an all-ones plane
    uint8_t* sQ = sH + 4 * STAGE;                  // [2][64][64] E4M3
    int* sI = reinterpret_cast<int*>(sQ + 2 * 64 * 64);   // [2][NIDX][BN]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int split = blockIdx.x, kp = blockIdx.y, b = blockIdx.z;
    const int S = p.S, HQ = p.HQ, HKV = p.HKV;
    const int ROW = (2 * HQ + 2 * HKV) * 64;
    const int CROW = HKV * 64;
    const int seq = p.seq_lens[b];
    const int W = p.window;

    const int lo = W > 0 ? max(seq - W + 1, 0) : 0;
    const int n = seq - lo;
    const int chunk = ((n + S - 1) / S + BN - 1) / BN * BN;
    const int start = lo + split * chunk;
    const int end = min(start + chunk, seq);
    const int ntiles = start < end ? (end - start + BN - 1) / BN : 0;

    // Each warpgroup streams its own kv head: chunk tc (of the head's 4) of rows tr * 2 + {0, 1}, its own
    // index ring, its own barriers, so the two run independently.
    const int hh = warp >> 2, tw = tid & 127;
    const int tc = tw & 3, tr = tw >> 2;
    const int* ptb = p.pt + (size_t)b * p.pt_stride;
    const uint8_t* kbase = p.kc + kp * 128 + hh * 64 + tc * 16;
    const uint8_t* vbase = p.vc + kp * 128 + hh * 64 + tc * 16;
    int* sIh = sI + hh * NIDX * BN;
    uint32_t sdst[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) sdst[i] = smem_u32(sK) + swz(tr * 2 + i, hh * 4 + tc);
    auto fetch_idx = [&](int t) {
        if (PAGE1 && t < ntiles && tw < BN) {
            int pos = start + t * BN + tw;
            cp_async4(smem_u32(sIh + (t % NIDX) * BN + tw), ptb + (pos < end ? pos : start), pos < end);
        }
    };
    auto issue = [&](int t) {
        if (t < ntiles) {
            const uint32_t so = (t % NSTAGE) * STAGE;
            const int pos0 = start + t * BN + tr * 2;
            int rows[2];
            if (PAGE1) {
                int2 r2 = *reinterpret_cast<const int2*>(sIh + (t % NIDX) * BN + tr * 2);
                rows[0] = r2.x; rows[1] = r2.y;
            } else {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int pos = min(pos0 + i, end - 1);
                    rows[i] = __ldg(ptb + pos / p.page) * p.page + pos % p.page;
                }
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                bool v = pos0 + i < end;
                size_t off = v ? (size_t)(unsigned)rows[i] * CROW : 0;
                cp_async16(sdst[i] + so, kbase + off, v);
                cp_async16(sdst[i] + so + NSTAGE * STAGE, vbase + off, v);
            }
        }
        fetch_idx(t + NSTAGE);
        cp_commit();
    };
    auto wg_bar = [&]() { asm volatile("bar.sync %0, 128;\n" :: "r"(1 + hh) : "memory"); };
    for (int t = 0; t < NSTAGE; ++t) fetch_idx(t);
    cp_commit();
    const bool need_new = split == 0 || split == S - 1;
    Prologue<L, NT, 64> pro;
    pro.load(p, b, kp, tid, need_new);
    const float ksc = *p.k_scale, vsc = *p.v_scale;
    cp_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t);
    // The ones planes (row sums of P come out of the PV wgmma as columns 64..71).
    for (int i = tid; i < BN * 8; i += NT) {
        uint4 one = make_uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
        *reinterpret_cast<uint4*>(sH + STAGE + i * 16) = one;
        *reinterpret_cast<uint4*>(sH + 3 * STAGE + i * 16) = one;
    }
    pro.queries(p, tid, sQ);
    uint2 newe[Prologue<L, NT, 64>::NU];
    if (need_new) pro.new_entries(p, b, kp, tid, split == 0, ksc, vsc, newe);
    __syncthreads();

    // Warpgroup hh = kv head; warp w of it holds rows 16 w + g (token 2 w) and 16 w + 8 + g (token 2 w + 1).
    const int w = warp & 3;
    const int g = lane >> 2, qd = lane & 3;
    uint32_t qf[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const uint8_t* base = sQ + hh * 4096 + w * 16 * 64 + ks * 32 + qd * 4;
        qf[ks][0] = *reinterpret_cast<const uint32_t*>(base + g * 64);
        qf[ks][1] = *reinterpret_cast<const uint32_t*>(base + (g + 8) * 64);
        qf[ks][2] = *reinterpret_cast<const uint32_t*>(base + g * 64 + 16);
        qf[ks][3] = *reinterpret_cast<const uint32_t*>(base + (g + 8) * 64 + 16);
    }
    const float scale2 = p.qk_factor * p.sm_scale * ksc * LOG2E;
    int rlo[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        int j = 2 * w + e;
        rlo[e] = j >= L ? INT_MAX : (W > 0 ? seq + j - W + 1 : INT_MIN);
    }
    const bool live = 2 * w < L;                // warp holds a real token's rows
    constexpr bool PAD1 = L == 1;               // row g + 8 is padding everywhere
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    float mu[2] = {-INFINITY, -INFINITY};
    const uint32_t hplane = smem_u32(sH + hh * 2 * STAGE);

    // V (E4M3, both heads) -> per-head f16 planes [key][64], 128B-swizzled for the MN-major descriptor.
    // This head's V (E4M3) -> its f16 plane [key][64], 128B-swizzled for the MN-major descriptor.
    auto convert_v = [&](const uint8_t* vt) {
        uint8_t* plane = sH + hh * 2 * STAGE;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int u = tw + k * 128, r = u >> 2, c = hh * 4 + (u & 3);
            uint4 x = *reinterpret_cast<const uint4*>(vt + swz(r, c));
            uint32_t wv[4] = {x.x, x.y, x.z, x.w};
            uint32_t h[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[2 * i] = e4m3x2_to_f16x2(wv[i] & 0xffff);
                h[2 * i + 1] = e4m3x2_to_f16x2(wv[i] >> 16);
            }
            int c8 = (u & 3) * 2;
            *reinterpret_cast<uint4*>(plane + swz(r, c8)) = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(plane + swz(r, c8 + 1)) = make_uint4(h[4], h[5], h[6], h[7]);
        }
    };

    // One tile of BN keys. mode 0: no mask; 1: cache mask; 2: new-entry mask (k <= token, k < L).
    auto tile = [&](auto MODE, const uint8_t* kt, int base, int kend) {
        constexpr int mode = decltype(MODE)::value;
        float s[32];
        const uint32_t kaddr = smem_u32(kt) + hh * 64;
        wg_fence();
        wg_qk(s, qf[0], gmma_desc(kaddr, 16, 1024), 0);
        wg_qk(s, qf[1], gmma_desc(kaddr + 32, 16, 1024), 1);
        wg_commit();
        wg_wait0();
        uint32_t pp[16];
        if (live) {
            float mx[2] = {-INFINITY, -INFINITY};
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                int e = (i >> 1) & 1;
                if constexpr (mode != 0) {
                    int k = (i >> 2) * 8 + qd * 2 + (i & 1);
                    bool ok;
                    if constexpr (mode == 1) { int pos = base + k; ok = pos < kend && pos >= rlo[e]; }
                    else ok = k < L && k <= 2 * w + e;
                    s[i] = ok ? s[i] : -INFINITY;
                }
                if (PAD1 && e) continue;
                mx[e] = fmaxf(mx[e], s[i]);
            }
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 1));
                mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 2));
                mx[e] *= scale2;
            }
            bool grow = mx[0] > mu[0] + RESCALE || (!PAD1 && mx[1] > mu[1] + RESCALE);
            if (__any_sync(0xffffffff, grow)) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float mn = fmaxf(mu[e], mx[e]);
                    float alpha = mn == -INFINITY ? 1.f : fast_exp2(mu[e] - mn);
                    mu[e] = mn;
                    #pragma unroll
                    for (int i = 0; i < 9; ++i) { o[4 * i + 2 * e] *= alpha; o[4 * i + 2 * e + 1] *= alpha; }
                }
            }
            float nm[2];
            #pragma unroll
            for (int e = 0; e < 2; ++e) nm[e] = mu[e] == -INFINITY ? 0.f : -mu[e];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int e = i & 1;
                pp[i] = (PAD1 && e) ? 0u : ex2_f16x2(f32x2_to_f16x2(fmaf(s[2 * i], scale2, nm[e]), fmaf(s[2 * i + 1], scale2, nm[e])));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) pp[i] = 0u;
        }
        wg_fence();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            // A (m64 k16 f16) from the S accumulator layout: n8 blocks 2 ks and 2 ks + 1.
            uint32_t a[4] = {pp[4 * ks], pp[4 * ks + 1], pp[4 * ks + 2], pp[4 * ks + 3]};
            wg_pv(o, a, gmma_desc(hplane + ks * 16 * 128, STAGE, 1024));
        }
        wg_commit();
        wg_wait0();
    };

    for (int t = 0; t < ntiles; ++t) {
        cp_wait<NSTAGE - 2>();
        wg_bar();
        int st = t % NSTAGE;
        convert_v(sV + st * STAGE);
        issue(t + NSTAGE - 1);
        fence_async_smem();
        wg_bar();
        int base = start + t * BN;
        bool need = base + BN > end || (W > 0 && base < seq + (L - 1) - W + 1);
        if (need) tile(std::integral_constant<int, 1>(), sK + st * STAGE, base, end);
        else tile(std::integral_constant<int, 0>(), sK + st * STAGE, base, end);
    }
    cp_wait<0>();
    asm volatile("griddepcontrol.launch_dependents;\n" ::);

    if (split == S - 1) {
        __syncthreads();
        uint8_t* nk = sK;          // stage 0 reused: rows [0, L) new, the rest zero
        uint8_t* nv = sV;
        for (int i = tid; i < BN * 8; i += NT) {
            *reinterpret_cast<uint4*>(nk + i * 16) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(nv + i * 16) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        pro.to_tile(tid, newe, nk, nv);
        __syncthreads();
        convert_v(nv);
        fence_async_smem();
        __syncthreads();
        tile(std::integral_constant<int, 2>(), nk, 0, 0);
    }

    // Partials: rows g (token 2w) and g + 8 (token 2w + 1); n8 block i holds dims 8 i + 2 qd + {0, 1};
    // block 8 holds the row sums.
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        int j = 2 * w + e;
        if (j >= L) continue;
        int h = kp * 16 + hh * 8 + g;
        size_t hr = ((size_t)(b * L + j) * HQ + h) * S + split;
        float l = o[32 + 2 * e];
        float il = l > 0.f ? vsc / l : 0.f;
        float* op = p.part_o + hr * 64;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            *reinterpret_cast<float2*>(op + i * 8 + 2 * qd) = make_float2(o[4 * i + 2 * e] * il, o[4 * i + 2 * e + 1] * il);
        if (qd == 0) p.part_lse[hr] = l > 0.f ? mu[e] + __log2f(l) : -INFINITY;
    }
}

template <int L, bool PAGE1>
static void launch_wg(const Params& p, int B, cudaStream_t st) {
    auto kern = attn_wg<L, PAGE1>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, WG_SMEM);
    dim3 grid(p.S, p.HKV / 2, B);
    kern<<<grid, WG_NT, WG_SMEM, st>>>(p);
}

// One CTA per (token, q head): merge S partials (online, NG groups of splits x 16 lanes of 4 dims), RMSNorm,
// x sigmoid(gate).
template <int NG>
__global__ void __launch_bounds__(NG * 16) combine(const float* __restrict__ part_o, const float* __restrict__ part_lse,
                                               const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
                                               int S, int HQ, int HKV) {
    const int hr = blockIdx.x, tid = threadIdx.x;
    const int t = hr / HQ, h = hr % HQ;
    const int ROW = (2 * HQ + 2 * HKV) * 64;
    const int grp = tid >> 4, d4 = tid & 15;
    float2 g01 = make_float2(0.f, 0.f), g23 = g01;
    if (grp == 0) {
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(
            qkv + (size_t)t * ROW + (HQ + 2 * HKV) * 64 + h * 64 + d4 * 4);
        g01 = __bfloat1622float2(gp[0]);
        g23 = __bfloat1622float2(gp[1]);
    }
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    const float* lse = part_lse + (size_t)hr * S;
    const float4* po = reinterpret_cast<const float4*>(part_o + (size_t)hr * S * 64);
    float m = -INFINITY, ws = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 4
    for (int s = grp; s < S; s += NG) {
        float ls = __ldcg(lse + s);
        float4 o = __ldcg(po + s * 16 + d4);
        if (ls > m) {
            float c = exp2f(m - ls);
            a.x *= c; a.y *= c; a.z *= c; a.w *= c; ws *= c;
            m = ls;
        }
        float w = ls == -INFINITY ? 0.f : exp2f(ls - m);
        a.x += w * o.x; a.y += w * o.y; a.z += w * o.z; a.w += w * o.w; ws += w;
    }
    __shared__ float4 ra[NG][16];
    __shared__ float rm[NG], rw[NG];
    ra[grp][d4] = a;
    if (d4 == 0) { rm[grp] = m; rw[grp] = ws; }
    __syncthreads();
    if (grp) return;
    float M = rm[0];
    #pragma unroll
    for (int i = 1; i < NG; ++i) M = fmaxf(M, rm[i]);
    float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
    float W = 0.f;
    #pragma unroll 8
    for (int i = 0; i < NG; ++i) {
        float c = rm[i] == -INFINITY ? 0.f : exp2f(rm[i] - M);
        float4 v = ra[i][d4];
        x.x += c * v.x; x.y += c * v.y; x.z += c * v.z; x.w += c * v.w; W += c * rw[i];
    }
    float iw = 1.f / W;
    x.x *= iw; x.y *= iw; x.z *= iw; x.w *= iw;
    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    #pragma unroll
    for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0x0000ffff, ss, o);
    float inv = rsqrtf(ss * (1.f / 64) + 1e-5f);
    auto sg = [](float v) { return 1.f / (1.f + __expf(-v)); };
    __nv_bfloat162 r0 = __floats2bfloat162_rn(x.x * inv * sg(g01.x), x.y * inv * sg(g01.y));
    __nv_bfloat162 r1 = __floats2bfloat162_rn(x.z * inv * sg(g23.x), x.w * inv * sg(g23.y));
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + (size_t)hr * 64 + d4 * 4);
    op[0] = r0;
    op[1] = r1;
}

#ifndef XDEC
#define XDEC 2
#endif
void attn_fwd(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
              torch::Tensor positions, torch::Tensor loc, torch::Tensor k_scale, torch::Tensor v_scale,
              torch::Tensor inv_freq, torch::Tensor part_o, torch::Tensor part_lse, torch::Tensor out,
              int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, bool rope, int64_t S,
              double qk_factor, double sm_scale) {
    Params p;
    p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
    p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
    p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
    p.pt = pt.data_ptr<int>();
    p.seq_lens = seq_lens.data_ptr<int>();
    p.positions = positions.data_ptr<int64_t>();
    p.loc = loc.data_ptr<int64_t>();
    p.k_scale = k_scale.data_ptr<float>();
    p.v_scale = v_scale.data_ptr<float>();
    p.inv_freq = inv_freq.data_ptr<float>();
    p.part_o = part_o.data_ptr<float>();
    p.part_lse = part_lse.data_ptr<float>();
    p.pt_stride = (int)pt.stride(0);
    p.page = (int)page; p.window = (int)window; p.rope = rope ? 1 : 0; p.S = (int)S;
    p.HQ = (int)HQ; p.HKV = (int)HKV;
    p.qk_factor = (float)qk_factor; p.sm_scale = (float)sm_scale;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    bool p1 = page == 1;
#define DISPATCH(LL) \
    if (L == LL) { if constexpr (LL <= XDEC) { if (p1) launch_split<LL, true>(p, (int)B, st); else launch_split<LL, false>(p, (int)B, st); } \
                   else { if (p1) launch_wg<LL, true>(p, (int)B, st); else launch_wg<LL, false>(p, (int)B, st); } }
    DISPATCH(1) DISPATCH(2) DISPATCH(3) DISPATCH(4) DISPATCH(5) DISPATCH(6) DISPATCH(7) DISPATCH(8)
#undef DISPATCH

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(B * L * HQ));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const float* po = p.part_o;
    const float* pl = p.part_lse;
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (S > 64) {
        cfg.blockDim = dim3(32 * 16);
        cudaLaunchKernelEx(&cfg, combine<32>, po, pl, p.qkv, o, (int)S, (int)HQ, (int)HKV);
    } else {
        cfg.blockDim = dim3(8 * 16);
        cudaLaunchKernelEx(&cfg, combine<8>, po, pl, p.qkv, o, (int)S, (int)HQ, (int)HKV);
    }
}
"""


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(
            name="muse_attn_decode_v3" + os.environ.get("XNAME", ""), cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["attn_fwd"],
            extra_cuda_cflags=os.environ.get("XFLAGS", "").split() + ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"],
            verbose=False)
    return _EXT


def _splits(batch, pairs, n_keys):
    """Splits per (request, kv-head pair): about two CTAs per SM, each split >= 2 tiles of keys."""
    want = max(1, (int(os.environ.get('XW', 2)) * NUM_SMS) // (batch * pairs))
    return max(1, min(want, -(-n_keys // int(os.environ.get('XK', 128)))))


def _inv_freq(theta, d, device):
    key = (theta, d, device)
    if key not in _INV_FREQ:
        _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
    return _INV_FREQ[key]


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert d == 64 and hq == 8 * hkv and hkv % 2 == 0 and 1 <= length <= 8
    tokens = batch * length
    qkv = data["qkv"]
    device = qkv.device
    window, page = cfg["window"], cfg["page_size"]
    page_table = data["page_table"]
    n_keys = window if window else page_table.shape[1] * page
    S = _splits(batch, hkv // 2, n_keys)
    key = (tokens, hq, S, device)
    if key not in _BUFS:
        _BUFS[key] = (torch.empty((tokens * hq * S * d,), dtype=torch.float32, device=device),
                      torch.empty((tokens * hq * S,), dtype=torch.float32, device=device))
    part_o, part_lse = _BUFS[key]
    rope = bool(cfg["rope_theta"])
    invf = _inv_freq(cfg["rope_theta"] if rope else 1.0, d, device)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    _ext().attn_fwd(qkv, data["k_cache"], data["v_cache"], page_table, data["seq_lens"], data["positions"],
                    data["cache_loc"], data["k_scale"], data["v_scale"], invf, part_o, part_lse, out,
                    batch, length, hq, hkv, page, window, rope, S, cfg["qk_scale_factor"], cfg["sm_scale"])
    return out


_ext()
