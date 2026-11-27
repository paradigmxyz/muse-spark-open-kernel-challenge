# okc: problem=muse_moe_w4a16
"""NVFP4 routed experts on tensor cores, CUDA C++ via load_inline.

prepare() repacks this GPU's 32 experts losslessly into per-warp mma fragment order (moe.cu
comments) and compiles the kernels. kernel_fn runs four kernels: routing tables, the gate/up
GEMM with SiLU * up fused, the down GEMM (which also sums each route's squares for the norm), and
the post-expert norm with the weighted sum."""

from typing import TypedDict

import torch

from nvfp4 import dequantize


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


_MOE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <type_traits>

// NVFP4 routed experts (W4A16): routing tables, two grouped GEMMs on tensor cores, and the
// post-expert norm with the weighted sum.
//
// Weights are repacked at prepare() time into units of (rowblock of 256 rows, 256-wide K chunk).
// Within a unit each warp owns a 16-row tile, stored as the exact mma.sync A fragments its lanes
// need: 4 planes of [32 lanes][16 B] FP4 codes (one 64-wide K group per plane, one 32-bit word
// per k16 step) and 256 B of block scales (8 B per lane: 4 groups x rows r, r+8). The K order
// inside an mma is permuted so that each lane's 4 values in a step come from its own 16-wide
// scale block: lane quad q covers k = 64g + 16q + 4s + {0..3}. B (the tokens) uses the same
// permutation, which for x is just 16 contiguous elements per lane per group.
//
// A word decodes to 4 BF16 pairs with masks and rotations: each E2M1 code lands in the sign, the
// low two exponent bits and the top mantissa bit of a BF16, which is its value times 2^-126
// (code 0.5 becomes a BF16 subnormal). The block scale is stored as an unsigned E5M3 byte,
// (byte << 4) + 0x5B00 is the scale times 2^64 as a BF16, and their product is the exact
// weight times 2^-62; gsc = global scale * 2^62 undoes it in FP32 after the mma.
//
// Work: a unit list over (virtual expert = up to 32 tokens of one expert, rowblock, chunk),
// split across CTAs by cost (stream-K): a unit of an expert with g token groups costs wtab's
// byte g - 1, so a CTA gets fewer of the heavier units. A rowblock a CTA covers entirely is
// finished in registers; one shared by several CTAs is finished by its first CTA (the owner),
// which adds the partial sums the others leave in their slots.

namespace {
constexpr int NW = 16;                   // warps per CTA = 16-row tiles per rowblock
constexpr int NT = NW * 32;
constexpr int CH = 16;                   // 256-wide K chunks per rowblock (K = 4096)
constexpr int WBYTES = 2304;             // one warp's slice of a unit
constexpr int UBYTES = NW * WBYTES;      // 36,864
constexpr int XROW = 528;                // staged x row: 256 BF16 + 16 B, conflict-free 16-B reads
constexpr int MAXTOK = 32;               // tokens per virtual expert
constexpr int XBYTES = MAXTOK * XROW;
constexpr int STAGE = UBYTES + XBYTES;   // 53,760
constexpr int NS = 4;                    // pipeline stages (most; a launch's NSX may be 2)
constexpr int SMEM = NS * STAGE;         // 215,040
constexpr int HID = 4096;
constexpr int MAXVV = 16384 / MAXTOK + 32;  // virtual experts the cost table holds
constexpr int LSLOTS = 2048;             // in-CTA routing (split-I): slots (256 tokens x 8) at most
constexpr int LVV = LSLOTS / MAXTOK + 32;   // and virtual experts
#define MOE_PROF(slot) do { } while (0)   // per-CTA timestamps: bench builds only
}

__device__ __forceinline__ void moe_cp16(void* s, const void* g, int bytes) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sa), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void moe_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void moe_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

// Programmatic dependent launch: wait for the previous grid's writes / let the next grid launch.
__device__ __forceinline__ void moe_dep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void moe_dep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }


__device__ __forceinline__ unsigned moe_sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void moe_bar_init(unsigned long long* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(moe_sa(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void moe_bar_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(moe_sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void moe_bar_expect_only(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(moe_sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ int moe_ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void moe_st_release(int* p, int v) {
    asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void moe_bar_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(moe_sa(b)) : "memory");
}
__device__ __forceinline__ bool moe_bar_try(unsigned long long* b, unsigned parity) {
    unsigned ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok) : "r"(moe_sa(b)), "r"(parity) : "memory");
    return ok != 0;
}
// Bounded: a protocol bug traps (a launch error) instead of hanging the run.
__device__ __forceinline__ void moe_bar_wait(unsigned long long* b, unsigned parity) {
    for (int i = 0; !moe_bar_try(b, parity); ++i)
        if (i == (1 << 22)) __trap();
}
__device__ __forceinline__ void moe_bulk(void* dst, const void* src, unsigned bytes, unsigned long long* b) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(moe_sa(dst)), "l"(src), "r"(bytes), "r"(moe_sa(b)) : "memory");
}
// Weight streams are read once: an evict-first L2 policy keeps them from pushing out prefetched lines.
__device__ __forceinline__ unsigned long long moe_evict_first() {
    unsigned long long p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void moe_bulk_ef(void* dst, const void* src, unsigned bytes, unsigned long long* b,
                                            unsigned long long pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(moe_sa(dst)), "l"(src), "r"(bytes), "r"(moe_sa(b)), "l"(pol) : "memory");
}
__device__ __forceinline__ void moe_prefetch_l2(const void* src, unsigned bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ unsigned moe_bmul2(unsigned a, unsigned b) {
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// A scale byte of the word, as (s, s) BF16 times 2^64.
__constant__ unsigned moe_k16 = 16u;   // raulkr (l5): a multiplier ptxas cannot fold, so IMAD (FMA pipe), not LEA
__device__ __forceinline__ unsigned moe_scale2(unsigned w, unsigned sel) {
    unsigned d;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(w), "r"(sel));
    return d * moe_k16 + 0x5B005B00u;
}

// One step's word -> A fragment: rows r (a0, a2) and r + 8 (a1, a3), k pairs {0,1} and {2,3}.
__device__ __forceinline__ void moe_dq(unsigned w, unsigned sr, unsigned sr8, unsigned* a) {
    const unsigned M = 0x81C081C0u;
    const unsigned o0 = w & M;
    const unsigned o1 = __funnelshift_r(w, w, 6) & M;
    const unsigned o2 = (w << 4) & M;                 // raulkr (l4): IMAD.SHL, not SHF.R.W (see _POS)
    const unsigned o3 = ((w << 6) & 0x80C080C0u) | ((w >> 2) & 0x01000100u);
    a[0] = moe_bmul2(o0, sr);
    a[1] = moe_bmul2(o1, sr8);
    a[2] = moe_bmul2(o2, sr);
    a[3] = moe_bmul2(o3, sr8);
}

__device__ __forceinline__ void moe_mma(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Routing tables built inside every GEMM CTA (LOC kernels, up to LSLOTS slots): the same in all of
// them, an expert's routes in slot order. Chunks of 32 slots go to warps round-robin;
// __match_any_sync groups a chunk's slots by expert; counts per (chunk, expert) in ccnt become
// exclusive offsets, so a slot's route is off[e] + e's routes in earlier chunks + its rank among
// its peers. Every thread calls it (it has barriers); returns the number of virtual experts.
template <int NWT, int CAP = MAXTOK>
__device__ int moe_route_local(const int* __restrict__ ids, int nslots, const int* __restrict__ lsp,
        unsigned short* __restrict__ ccnt, short* __restrict__ sv_e, short* __restrict__ sv_off,
        short* __restrict__ sv_cnt, unsigned short* __restrict__ sr_tok, int* __restrict__ slot2r,
        int* __restrict__ sh) {
    constexpr int CPW = (LSLOTS / 32 + NWT - 1) / NWT;   // chunks per warp, at most
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nch = (nslots + 31) >> 5;
    const int ls = lsp[0];
    int raw[CPW];
    #pragma unroll
    for (int k = 0; k < CPW; ++k) {                       // the ids load together with ls
        const int i = (warp + k * NWT) * 32 + lane;
        raw[k] = i < nslots ? ids[i] : 0;
    }
    for (int j = tid; j < nch * 32; j += NWT * 32) ccnt[j] = 0;
    __syncthreads();
    int ex[CPW];
    unsigned pr[CPW];
    #pragma unroll
    for (int k = 0; k < CPW; ++k) {
        const int c = warp + k * NWT;
        ex[k] = -1;
        pr[k] = 0u;
        if (c < nch) {                                    // warp-uniform
            const int i = c * 32 + lane;
            const unsigned d = (unsigned)(raw[k] - ls);
            const int e = i < nslots && d < 32u ? (int)d : -1;
            const unsigned peers = __match_any_sync(0xffffffffu, e);
            ex[k] = e;
            pr[k] = peers;
            if (e >= 0 && lane == __ffs(peers) - 1) ccnt[c * 32 + e] = (unsigned short)__popc(peers);
        }
    }
    __syncthreads();
    if (warp == 0) {
        // Lane e: exclusive scan of expert e's counts over the chunks, then the expert offsets and
        // virtual experts of at most CAP routes.
        int run = 0;
        for (int c = 0; c < nch; ++c) {
            const int t = ccnt[c * 32 + lane];
            ccnt[c * 32 + lane] = (unsigned short)run;
            run += t;
        }
        const int cnt = run, ns = (cnt + CAP - 1) / CAP;
        int co = cnt, nso = ns;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a = __shfl_up_sync(0xffffffffu, co, o), b = __shfl_up_sync(0xffffffffu, nso, o);
            if (lane >= o) {
                co += a;
                nso += b;
            }
        }
        sh[lane] = co - cnt;
        for (int q = 0; q < ns; ++q) {
            const int v = nso - ns + q;
            sv_e[v] = (short)lane;
            sv_off[v] = (short)(co - cnt + q * CAP);
            sv_cnt[v] = (short)min(CAP, cnt - q * CAP);
        }
        if (lane == 31) {
            sh[32] = nso;
            sh[33] = co;
        }
    }
    __syncthreads();
    const unsigned lt = (1u << lane) - 1u;
    #pragma unroll
    for (int k = 0; k < CPW; ++k) {
        const int c = warp + k * NWT;
        if (c < nch) {
            const int i = c * 32 + lane, e = ex[k];
            int r = -1;
            if (e >= 0) {
                r = sh[e] + ccnt[c * 32 + e] + __popc(pr[k] & lt);
                sr_tok[r] = (unsigned short)(i >> 3);
            }
            if (slot2r != nullptr && i < nslots) slot2r[i] = r;
        }
    }
    __syncthreads();
    return sh[32];
}

// Routing tables from topk ids: per local expert its routes, cut into virtual experts of at
// most MAXTOK tokens. meta = {virtual experts, local routes}; r_tok[r] = token of route r;
// slot2r[t * 8 + j] = route of slot j of token t, or -1 when that expert is not local.
__global__ void __launch_bounds__(1024) moe_prep_kernel(
        const int* __restrict__ ids, int nslots, const int* __restrict__ lsp, int* __restrict__ meta,
        int* __restrict__ v_e, int* __restrict__ v_off, int* __restrict__ v_cnt, int* __restrict__ r_tok,
        int* __restrict__ slot2r, const unsigned char* __restrict__ W13, int grid, int pf, float* __restrict__ ssq,
        int cap) {
    __shared__ int cnt[32], off[32], fill[32], vb[33];
    const int tid = threadIdx.x;
    moe_dep_launch();
    const int ls = lsp[0];
    if (tid < 32) {
        cnt[tid] = 0;
        fill[tid] = 0;
    }
    __syncthreads();
    for (int i = tid; i < nslots; i += blockDim.x) {
        const unsigned e = (unsigned)(ids[i] - ls);
        if (e < 32u) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid < 32) {
        const int c = cnt[tid], ns = c <= MAXTOK ? (c > 0) : (c + cap - 1) / cap;
        int co = c, nso = ns;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a = __shfl_up_sync(0xffffffffu, co, o), b = __shfl_up_sync(0xffffffffu, nso, o);
            if (tid >= o) {
                co += a;
                nso += b;
            }
        }
        off[tid] = co - c;
        vb[tid] = nso - ns;
        if (tid == 31) vb[32] = nso;
        const int base = ns ? c / ns : 0, extra = ns ? c % ns : 0;
        for (int s = 0; s < ns; ++s) {
            const int v = nso - ns + s;
            v_e[v] = tid;
            if (cap == MAXTOK) {
                v_off[v] = co - c + s * MAXTOK;
                v_cnt[v] = min(MAXTOK, c - s * MAXTOK);
            } else {  // cap 64: balanced virtual experts of up to 64 routes
                v_off[v] = co - c + s * base + min(s, extra);
                v_cnt[v] = base + (s < extra);
            }
        }
        if (tid == 31) {
            meta[0] = nso;
            meta[1] = co;
        }
    }
    __syncthreads();
    for (int i = tid; i < nslots; i += blockDim.x) {
        const unsigned e = (unsigned)(ids[i] - ls);
        int r = -1;
        if (e < 32u) {
            r = off[e] + atomicAdd(&fill[e], 1);
            r_tok[r] = i >> 3;
            ssq[r] = 0.f;
        }
        slot2r[i] = r;
    }
    // Start the gate/up GEMM's first units of every CTA on their way into L2.
    const int V = vb[32], U = V << 9, G = min(grid, U);
    for (int i = tid; i < G * pf; i += blockDim.x) {
        const int b = i / pf, u = (int)((long long)U * b / G) + i % pf;
        if (u < (int)((long long)U * (b + 1) / G)) {
            const int v = u >> 9;
            int e = 0;
            while (vb[e + 1] <= v) ++e;
            moe_prefetch_l2(W13 + ((size_t)((e << 9) + (u & 511))) * UBYTES, UBYTES);
        }
    }
}

// One unit's tile for NG token groups. Steps alternate between two accumulators so the four
// mmas of a group are two independent chains.
template <int NG>
__device__ __forceinline__ void moe_unit(const unsigned char* __restrict__ st, int warp, int lane, int n, int q,
                                         float (&acc)[4][2][4]) {
    const uint4* wp = reinterpret_cast<const uint4*>(st + warp * WBYTES);
    const uint2 sc = *reinterpret_cast<const uint2*>(st + warp * WBYTES + 2048 + lane * 8);
    const unsigned char* xb = st + UBYTES + n * XROW + q * 32;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 cw = wp[g * 32 + lane];
        const unsigned sw = g < 2 ? sc.x : sc.y;
        const unsigned sr = moe_scale2(sw, (g & 1) ? 0x4242u : 0x4040u);
        const unsigned sr8 = moe_scale2(sw, (g & 1) ? 0x4343u : 0x4141u);
        unsigned a[4][4];
        moe_dq(cw.x, sr, sr8, a[0]);
        moe_dq(cw.y, sr, sr8, a[1]);
        moe_dq(cw.z, sr, sr8, a[2]);
        moe_dq(cw.w, sr, sr8, a[3]);
        #pragma unroll
        for (int t = 0; t < NG; ++t) {
            const unsigned char* xr = xb + t * 8 * XROW + g * 128;
            const uint4 b01 = *reinterpret_cast<const uint4*>(xr);
            const uint4 b23 = *reinterpret_cast<const uint4*>(xr + 16);
            moe_mma(acc[t][0], a[0], b01.x, b01.y);
            moe_mma(acc[t][1], a[1], b01.z, b01.w);
            moe_mma(acc[t][0], a[2], b23.x, b23.y);
            moe_mma(acc[t][1], a[3], b23.z, b23.w);
        }
    }
}

// The decode layer's pre-expert RMSNorm fused with the routing tables: blocks 0..T-1 each
// normalize a token row (x * rsqrt(mean(x^2) + eps) * (1 + w), FP32 math, BF16 out); block T
// builds the tables as moe_prep_kernel does.
__global__ void __launch_bounds__(512) moe_prep_norm_kernel(
        const int* __restrict__ ids, int ntok, const int* __restrict__ lsp, int* __restrict__ meta,
        int* __restrict__ v_e, int* __restrict__ v_off, int* __restrict__ v_cnt, int* __restrict__ r_tok,
        int* __restrict__ slot2r, const __nv_bfloat16* __restrict__ xin, const float* __restrict__ pw,
        __nv_bfloat16* __restrict__ xout, float eps, float* __restrict__ ssq, int cap) {
    __shared__ int cnt[32], off[32], fill[32];
    __shared__ float red[16];
    const int tid = threadIdx.x;
    moe_dep_launch();
    if ((int)blockIdx.x < ntok) {
        const int t = blockIdx.x, k0 = tid * 8;
        const uint4 v4 = *reinterpret_cast<const uint4*>(xin + (size_t)t * HID + k0);
        const unsigned w[4] = {v4.x, v4.y, v4.z, v4.w};
        float f[8], ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i] = __uint_as_float(w[i] << 16);
            f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
            ss += f[2 * i] * f[2 * i] + f[2 * i + 1] * f[2 * i + 1];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((tid & 31) == 0) red[tid >> 5] = ss;
        __syncthreads();
        float tot = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += red[i];
        const float r = rsqrtf(tot * (1.f / HID) + eps);
        const float4 p0 = *reinterpret_cast<const float4*>(pw + k0);
        const float4 p1 = *reinterpret_cast<const float4*>(pw + k0 + 4);
        const float p[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        uint4 o4;
        unsigned* ow = reinterpret_cast<unsigned*>(&o4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i] * r * p[2 * i], f[2 * i + 1] * r * p[2 * i + 1]);
            ow[i] = *reinterpret_cast<const unsigned*>(&h);
        }
        *reinterpret_cast<uint4*>(xout + (size_t)t * HID + k0) = o4;
        return;
    }
    const int nslots = ntok * 8;
    const int ls = lsp[0];
    if (tid < 32) {
        cnt[tid] = 0;
        fill[tid] = 0;
    }
    __syncthreads();
    for (int i = tid; i < nslots; i += blockDim.x) {
        const unsigned e = (unsigned)(ids[i] - ls);
        if (e < 32u) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid < 32) {
        const int c = cnt[tid], ns = c <= MAXTOK ? (c > 0) : (c + cap - 1) / cap;
        int co = c, nso = ns;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a = __shfl_up_sync(0xffffffffu, co, o), b = __shfl_up_sync(0xffffffffu, nso, o);
            if (tid >= o) {
                co += a;
                nso += b;
            }
        }
        off[tid] = co - c;
        const int base = ns ? c / ns : 0, extra = ns ? c % ns : 0;
        for (int s = 0; s < ns; ++s) {
            const int v = nso - ns + s;
            v_e[v] = tid;
            if (cap == MAXTOK) {
                v_off[v] = co - c + s * MAXTOK;
                v_cnt[v] = min(MAXTOK, c - s * MAXTOK);
            } else {  // cap 64: balanced virtual experts of up to 64 routes
                v_off[v] = co - c + s * base + min(s, extra);
                v_cnt[v] = base + (s < extra);
            }
        }
        if (tid == 31) {
            meta[0] = nso;
            meta[1] = co;
        }
    }
    __syncthreads();
    for (int i = tid; i < nslots; i += blockDim.x) {
        const unsigned e = (unsigned)(ids[i] - ls);
        int r = -1;
        if (e < 32u) {
            r = off[e] + atomicAdd(&fill[e], 1);
            r_tok[r] = i >> 3;
            ssq[r] = 0.f;
        }
        slot2r[i] = r;
    }
}

// EPI 1: gate/up GEMM (x rows via r_tok; tile rows 0-7 gate, 8-15 up) -> silu(gate) * up.
// EPI 2: down GEMM (inter rows = routes) -> y.
// Warp NW is the producer: TMA bulk copies of each unit's 36 KB of weights and its x rows into a
// stage, signalled on full[stage]; the 16 consumer warps compute and arrive on empty[stage].
// The m35 consumers' tight loop (S2l): stage barriers by shared address, per-thread smem offsets precomputed.
__device__ __forceinline__ bool moe_try_sa(unsigned b, unsigned parity) {
    unsigned ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void moe_arrive_sa(unsigned b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory");
}
// moe_unit with this thread's weight word (wl), scale pair (scl) and x row (xl) addresses in the stage.
template <int NG>
__device__ __forceinline__ void moe_unitl(const unsigned char* __restrict__ wl, const unsigned char* __restrict__ scl,
                                          const unsigned char* __restrict__ xl, float (&acc)[4][2][4]) {
    const uint2 sc = *reinterpret_cast<const uint2*>(scl);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 cw = *reinterpret_cast<const uint4*>(wl + g * 512);
        const unsigned sw = g < 2 ? sc.x : sc.y;
        const unsigned sr = moe_scale2(sw, (g & 1) ? 0x4242u : 0x4040u);
        const unsigned sr8 = moe_scale2(sw, (g & 1) ? 0x4343u : 0x4141u);
        unsigned a[4][4];
        moe_dq(cw.x, sr, sr8, a[0]);
        moe_dq(cw.y, sr, sr8, a[1]);
        moe_dq(cw.z, sr, sr8, a[2]);
        moe_dq(cw.w, sr, sr8, a[3]);
        #pragma unroll
        for (int t = 0; t < NG; ++t) {
            const unsigned char* xr = xl + t * 8 * XROW + g * 128;
            const uint4 b01 = *reinterpret_cast<const uint4*>(xr);
            const uint4 b23 = *reinterpret_cast<const uint4*>(xr + 16);
            moe_mma(acc[t][0], a[0], b01.x, b01.y);
            moe_mma(acc[t][1], a[1], b01.z, b01.w);
            moe_mma(acc[t][0], a[2], b23.x, b23.y);
            moe_mma(acc[t][1], a[3], b23.z, b23.w);
        }
    }
}
// nu units in a row (one rowblock segment, one token-group count): wait, compute, release the stage.
template <int NG, int NSX>
__device__ __forceinline__ void moe_seg(const unsigned char* wl, const unsigned char* scl, const unsigned char* xl,
                                        unsigned fsa, unsigned esa, int& i, int nu, int lane, float (&acc)[4][2][4]) {
    #pragma unroll 1
    for (int k = 0; k < nu; ++k, ++i) {
        const int s = i & (NSX - 1);
        const unsigned par = (unsigned)(i / NSX) & 1u;
        for (int w = 0; !moe_try_sa(fsa + 8 * s, par); ++w)
            if (w == (1 << 22)) __trap();
        const int so = s * STAGE;
        moe_unitl<NG>(wl + so, scl + so, xl + so, acc);
        __syncwarp();
        if (lane == 0) moe_arrive_sa(esa + 8 * s);
    }
}

template <int EPI, int NSX>
__global__ void __launch_bounds__(NT + 32, 1) moe_gemm_kernel(
        const unsigned char* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* __restrict__ X,
        const int* meta, const int* v_e, const int* v_off,
        const int* v_cnt, const int* r_tok, __nv_bfloat16* __restrict__ out,
        float* __restrict__ accp, int* __restrict__ cntp, int lg, const unsigned char* __restrict__ W2pf, int pf2,
        unsigned wtab, int xb, float* __restrict__ ssq, const float* __restrict__ pw1) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) unsigned long long full[NSX], empty[NSX];
    __shared__ long long cp[MAXVV + 1];  // cost of the units before virtual expert v
    __shared__ int cw[MAXVV];            // cost of one unit of virtual expert v
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (EPI == 1) moe_dep_wait();
    const int umask = (1 << lg) - 1;
    const int V = meta[0];
    const int U = V << lg;
    const int G = min((int)gridDim.x, U);
    if ((int)blockIdx.x >= G) {
        moe_dep_launch();
        return;
    }
    if (warp == 0) {
        long long carry = 0;
        for (int b0 = 0; b0 < V; b0 += 32) {
            const int v = b0 + lane;
            long long c = 0;
            if (v < V) {
                // Token-group weight x 76, plus xb per token past 4 for one-group experts: a token adds a
                // 512-byte x row to the unit's 36 KB of weights (xb = 8 is byte-proportional).
                const int cnt = v_cnt[v], g = (cnt + 7) >> 3;
                const int w = (int)((wtab >> (8 * (g - 1))) & 255u) * 76 + (g == 1 ? xb * (cnt - 4) : 0);
                cw[v] = w;
                c = (long long)w << lg;
            }
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const long long t = __shfl_up_sync(0xffffffffu, c, o);
                if (lane >= o) c += t;
            }
            if (v < V) cp[v + 1] = carry + c;
            carry += __shfl_sync(0xffffffffu, c, 31);
        }
        if (lane == 0) cp[0] = 0;
    }
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < NSX; ++i) {
            moe_bar_init(&full[i], 1);
            moe_bar_init(&empty[i], NW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // CTA b takes the units u whose cost offset c(u) has floor(c(u) * G / C) == b.
    const long long C = cp[V];
    auto unit_at = [&](long long t) -> int {  // first unit with cost offset >= t
        int lo = 0, hi = V;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (cp[mid] <= t) lo = mid;
            else hi = mid - 1;
        }
        if (lo >= V) return U;
        const long long i = (t - cp[lo] + cw[lo] - 1) / cw[lo];
        return (lo << lg) + (int)min(i, (long long)(umask + 1));
    };
    // Rowblock owners are looked up rarely: C and G come from shared memory there, not registers.
    auto owner = [&](int u) -> int {
        const int v = u >> lg;
        const volatile long long* cv = cp;
        return (int)((cv[v] + (long long)(u & umask) * cw[v]) * (long long)min((int)gridDim.x, meta[0] << lg) / cv[meta[0]]);
    };
    const int ua = unit_at(((long long)blockIdx.x * C + G - 1) / G);
    const int ub = unit_at(((long long)(blockIdx.x + 1) * C + G - 1) / G);

    if (warp == NW) {
        // Producer. A unit's weights need only its expert id, so they go out first (expect_tx
        // without arriving); its x rows follow with the arrival. In GEMM2 only x waits for GEMM1.
        int wv = -1, ie = 0, xv = -1, icnt = 0, srow = -1;
        const unsigned long long pol = moe_evict_first();
        auto issue_w = [&](int u, int i) {
            const int s = i & (NSX - 1);
            if (i >= NSX) moe_bar_wait(&empty[s], ((i / NSX) - 1) & 1);
            if ((u >> lg) != wv) {
                wv = u >> lg;
                ie = v_e[wv];
            }
            if (lane == 0) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                moe_bar_expect_only(&full[s], (unsigned)UBYTES);
                moe_bulk_ef(smem + s * STAGE, W + ((size_t)((ie << lg) + (u & umask))) * UBYTES, UBYTES, &full[s], pol);
            }
        };
        auto issue_x = [&](int u, int i) {
            const int s = i & (NSX - 1);
            if ((u >> lg) != xv) {
                xv = u >> lg;
                icnt = v_cnt[xv];
                const int off = v_off[xv];
                srow = lane < icnt ? (EPI == 1 ? r_tok[off + lane] : off + lane) : -1;
            }
            if (lane == 0) moe_bar_expect(&full[s], (unsigned)(icnt * 512));
            __syncwarp();
            if (srow >= 0)
                moe_bulk(smem + s * STAGE + UBYTES + lane * XROW, X + (size_t)srow * HID + (u & (CH - 1)) * 256, 512,
                         &full[s]);
        };
        const int pre = min(NSX, ub - ua);
        for (int i = 0; i < pre; ++i) {
            issue_w(ua + i, i);
            if (EPI == 1) issue_x(ua + i, i);  // GEMM1's x is ready: complete stage 0 first
        }
        if (EPI == 2) moe_dep_wait();
        moe_dep_launch();
        if (EPI == 2)
            for (int i = 0; i < pre; ++i) issue_x(ua + i, i);
        if (EPI == 1 && pf2 > 0) {
            // The down GEMM's first units for the CTA of the same index, into L2 while we stream.
            const int U2 = (U >> lg) << 8, G2 = min((int)gridDim.x, U2);
            if ((int)blockIdx.x < G2) {
                const int a2 = (int)((long long)U2 * blockIdx.x / G2), b2 = (int)((long long)U2 * (blockIdx.x + 1) / G2);
                for (int u2 = a2 + lane; u2 < min(b2, a2 + pf2); u2 += 32)
                    moe_prefetch_l2(W2pf + ((size_t)((v_e[u2 >> 8] << 8) + (u2 & 255))) * UBYTES, UBYTES);
            }
        }
        for (int i = pre; ua + i < ub; ++i) {
            issue_w(ua + i, i);
            issue_x(ua + i, i);
        }
        return;
    }
    moe_dep_launch();

    const int n = lane >> 2, q = lane & 3;
    float acc[4][2][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][h][i] = 0.f;
    int cv = -1, coff = 0, ccnt = 0, ng = 0;
    float gs = 0.f;
    int seg_c0 = ua & (CH - 1);
    const unsigned fsa = moe_sa(full), esa = moe_sa(empty);
    const unsigned char* const wl = smem + warp * WBYTES + lane * 16;
    const unsigned char* const scl = smem + warp * WBYTES + 2048 + lane * 8;
    const unsigned char* const xl = smem + UBYTES + n * XROW + q * 32;
    int i = 0;

    // One rowblock segment of the range at a time: a tight loop over its units, then its epilogue.
    #pragma unroll 1
    for (int u0 = ua; u0 < ub;) {
        const int v = u0 >> lg;
        const int rem = u0 & umask;
        const int rb = rem >> 4;
        const int u1 = min(ub, u0 - (rem & (CH - 1)) + CH);
        if (v != cv) {
            cv = v;
            coff = v_off[v];
            ccnt = v_cnt[v];
            ng = (ccnt + 7) >> 3;
            gs = gsc[v_e[v]];
        }
        if (EPI == 2) {
            // The epilogue's two (1 + pw) values of this rowblock, into L1 while the units run.
            const float* pp = pw1 + (rb * NW + warp) * 16 + n;
            asm volatile("prefetch.global.L1 [%0];" :: "l"(pp));
            asm volatile("prefetch.global.L1 [%0];" :: "l"(pp + 8));
        }
        if (ng == 1) moe_seg<1, NSX>(wl, scl, xl, fsa, esa, i, u1 - u0, lane, acc);
        else if (ng == 2) moe_seg<2, NSX>(wl, scl, xl, fsa, esa, i, u1 - u0, lane, acc);
        else if (ng == 3) moe_seg<3, NSX>(wl, scl, xl, fsa, esa, i, u1 - u0, lane, acc);
        else moe_seg<4, NSX>(wl, scl, xl, fsa, esa, i, u1 - u0, lane, acc);
        const int u = u1 - 1, c = u & (CH - 1);
        u0 = u1;

        {
            const int tile = rb * NW + warp;
            #pragma unroll
            for (int t = 0; t < 4; ++t)
                #pragma unroll
                for (int k = 0; k < 4; ++k) acc[t][0][k] += acc[t][1][k];
            bool store = true;
            if (!(seg_c0 == 0 && c == CH - 1)) {
                // Shared rowblock. Its first CTA (the owner) reaches it at the end of its range, the
                // others at the start of theirs: they store their partial sums in their own slot and
                // raise their flag; the owner adds those slots. Only token columns are moved.
                const int rbu = u - c;
                const int first = owner(rbu);
                const int last = owner(rbu + CH - 1);
                if ((int)blockIdx.x != first) {
                    float* ap = accp + ((size_t)blockIdx.x * NW + warp) * 512;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < ng) {
                            #pragma unroll
                            for (int k = 0; k < 4; ++k)
                                if (t * 8 + 2 * q + (k & 1) < ccnt)
                                    __stcg(ap + (n + 8 * (k >> 1)) * 32 + t * 8 + 2 * q + (k & 1), acc[t][0][k]);
                        }
                    }
                    asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
                    if (tid == 0) {
                        __threadfence();
                        moe_st_release(cntp + blockIdx.x, 1);
                    }
                    store = false;
                } else {
                    for (int cb = first + 1; cb <= last; ++cb) {
                        if (tid == 0) {
                            for (int w8 = 0; moe_ld_acquire(cntp + cb) == 0; ++w8) {
                                __nanosleep(32);
                                if (w8 == (1 << 26)) __trap();
                            }
                            cntp[cb] = 0;
                        }
                        asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
                        const float* bp = accp + ((size_t)cb * NW + warp) * 512;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t < ng) {
                                #pragma unroll
                                for (int k = 0; k < 4; ++k)
                                    if (t * 8 + 2 * q + (k & 1) < ccnt)
                                        acc[t][0][k] += __ldcg(bp + (n + 8 * (k >> 1)) * 32 + t * 8 + 2 * q + (k & 1));
                            }
                        }
                    }
                }
            }
            if (store) {
                // GEMM2 also adds each route's sum over its 4096 columns of (bf16(y) * (1 + pw))^2:
                // this tile's 16 columns reduced across the lane octet, one atomic per route.
                float p0 = 0.f, p1 = 0.f;
                if (EPI == 2) {
                    p0 = pw1[tile * 16 + n];
                    p1 = pw1[tile * 16 + 8 + n];
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < ng) {
                        float sv[2] = {0.f, 0.f};
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const int tok = t * 8 + 2 * q + j;
                            if (tok < ccnt) {
                                __nv_bfloat16* o = out + (size_t)(coff + tok) * HID;
                                if (EPI == 1) {
                                    const float hg = __bfloat162float(__float2bfloat16(acc[t][0][j] * gs));
                                    const float hu = __bfloat162float(__float2bfloat16(acc[t][0][2 + j] * gs));
                                    o[tile * 8 + n] = __float2bfloat16(__fdividef(hg, 1.f + __expf(-hg)) * hu);
                                } else {
                                    const __nv_bfloat16 y0 = __float2bfloat16(acc[t][0][j] * gs);
                                    const __nv_bfloat16 y1 = __float2bfloat16(acc[t][0][2 + j] * gs);
                                    o[tile * 16 + n] = y0;
                                    o[tile * 16 + 8 + n] = y1;
                                    const float v0 = __bfloat162float(y0) * p0, v1 = __bfloat162float(y1) * p1;
                                    sv[j] = v0 * v0 + v1 * v1;
                                }
                            }
                        }
                        if (EPI == 2) {
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                float v = sv[j];
                                v += __shfl_xor_sync(0xffffffffu, v, 4);
                                v += __shfl_xor_sync(0xffffffffu, v, 8);
                                v += __shfl_xor_sync(0xffffffffu, v, 16);
                                const int tok = t * 8 + 2 * q + j;
                                if (n == 0 && tok < ccnt) atomicAdd(ssq + coff + tok, v);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) acc[t][h][k] = 0.f;
            seg_c0 = 0;
        }
    }
}

// Big-expert GEMMs (moe_gemmx): virtual experts of up to 64 tokens (cap 64 in the routing kernel),
// so an expert with many tokens is streamed and dequantized half as often. The x rows have their
// own ring of 32-row slots (a unit of more than 32 tokens takes two), filled by a second producer
// warp, so the weights keep NSX stages: 4 x 36,864 B of weights + 4 x 16,896 B of x = 215,040 B.
// Units of up to 32 tokens run exactly as in moe_gemm. A unit of 33-64 tokens ("big") has two
// layouts:
//  L2 = 0: each warp keeps its 16-row tile for all tokens (acc[t] = token group t, one mma chain
//          each); x rows 0-31 in the first slot, 32-63 in the second. Every warp reads all x rows,
//          16 x 64 x 512 B = 512 KB of shared-memory reads per unit.
//  L2 = 1: warp w takes the row tiles 2 (w / 2) and 2 (w / 2) + 1 for the tokens of half w % 2
//          (acc[4 rt + t]); half A = the first 8 ceil(n / 16) tokens (first slot), half B the rest
//          (second slot). Each x row is read by 8 warps instead of 16; each word is decoded twice.
template <int NG>
__device__ __forceinline__ void moe_unitx(const unsigned char* __restrict__ st, const unsigned char* __restrict__ xa,
                                          const unsigned char* __restrict__ xb, int warp, int lane, int n, int q,
                                          float (&acc)[8][4]) {
    const uint4* wp = reinterpret_cast<const uint4*>(st + warp * WBYTES);
    const uint2 sc = *reinterpret_cast<const uint2*>(st + warp * WBYTES + 2048 + lane * 8);
    const unsigned char* x0 = xa + n * XROW + q * 32;
    const unsigned char* x1 = xb + n * XROW + q * 32;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 cw = wp[g * 32 + lane];
        const unsigned sw = g < 2 ? sc.x : sc.y;
        const unsigned sr = moe_scale2(sw, (g & 1) ? 0x4242u : 0x4040u);
        const unsigned sr8 = moe_scale2(sw, (g & 1) ? 0x4343u : 0x4141u);
        unsigned a[4][4];
        moe_dq(cw.x, sr, sr8, a[0]);
        moe_dq(cw.y, sr, sr8, a[1]);
        moe_dq(cw.z, sr, sr8, a[2]);
        moe_dq(cw.w, sr, sr8, a[3]);
        #pragma unroll
        for (int t = 0; t < NG; ++t) {
            const unsigned char* xr = (t < 4 ? x0 + t * 8 * XROW : x1 + (t - 4) * 8 * XROW) + g * 128;
            const uint4 b01 = *reinterpret_cast<const uint4*>(xr);
            const uint4 b23 = *reinterpret_cast<const uint4*>(xr + 16);
            const int t1 = NG <= 4 ? t + 4 : t;
            moe_mma(acc[t], a[0], b01.x, b01.y);
            moe_mma(acc[t1], a[1], b01.z, b01.w);
            moe_mma(acc[t], a[2], b23.x, b23.y);
            moe_mma(acc[t1], a[3], b23.z, b23.w);
        }
    }
}

// L2 = 1 big unit: row tiles 2 rp, 2 rp + 1 against NGH token groups of one half (slot xh). Per
// pair of k steps: decode the two words of both tiles, then one 16-B x read per token group feeds
// four mmas.
template <int NGH>
__device__ __forceinline__ void moe_unit2(const unsigned char* __restrict__ st, const unsigned char* __restrict__ xh,
                                          int rp, int lane, int n, int q, float (&acc)[8][4]) {
    const unsigned char* w0 = st + (2 * rp) * WBYTES;
    const unsigned char* w1 = w0 + WBYTES;
    const uint2 sc0 = *reinterpret_cast<const uint2*>(w0 + 2048 + lane * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(w1 + 2048 + lane * 8);
    const unsigned char* xr0 = xh + n * XROW + q * 32;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 c0 = reinterpret_cast<const uint4*>(w0)[g * 32 + lane];
        const uint4 c1 = reinterpret_cast<const uint4*>(w1)[g * 32 + lane];
        const unsigned s0 = g < 2 ? sc0.x : sc0.y, s1 = g < 2 ? sc1.x : sc1.y;
        const unsigned r0 = moe_scale2(s0, (g & 1) ? 0x4242u : 0x4040u);
        const unsigned r08 = moe_scale2(s0, (g & 1) ? 0x4343u : 0x4141u);
        const unsigned r1 = moe_scale2(s1, (g & 1) ? 0x4242u : 0x4040u);
        const unsigned r18 = moe_scale2(s1, (g & 1) ? 0x4343u : 0x4141u);
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            unsigned a[2][2][4];
            moe_dq(kp ? c0.z : c0.x, r0, r08, a[0][0]);
            moe_dq(kp ? c0.w : c0.y, r0, r08, a[0][1]);
            moe_dq(kp ? c1.z : c1.x, r1, r18, a[1][0]);
            moe_dq(kp ? c1.w : c1.y, r1, r18, a[1][1]);
            #pragma unroll
            for (int t = 0; t < NGH; ++t) {
                const uint4 b = *reinterpret_cast<const uint4*>(xr0 + t * 8 * XROW + g * 128 + kp * 16);
                #pragma unroll
                for (int rt = 0; rt < 2; ++rt) {
                    moe_mma(acc[4 * rt + t], a[rt][0], b.x, b.y);
                    moe_mma(acc[4 * rt + t], a[rt][1], b.z, b.w);
                }
            }
        }
    }
}

// Same work split, owner finish and epilogues as moe_gemm_kernel. Warp NW streams the weights
// (ring fw/ew), warp NW + 1 the x rows (ring fx/ex, waits for GEMM1 in GEMM2); the consumers wait
// on both. Unit cost: wtab bytes for 1-4 token groups, wtab2 bytes for 5-8.
// XV: 0 = separate weights and x producer warps and barriers; 1 = the x producer issues a unit's
// rows only after its weights went out (v35's TMA order); 2 = as 1, and the rows complete on the
// weights' barrier (one consumer wait per unit); 3 = one producer warp for both (17 warps);
// 4 = v35's pipeline with room for 64 x rows in each stage (70,656 B, NSX = 3 stages), one producer.
// raulkr (kh): row tiles 2 rp, 2 rp + 1 over K half kh (k groups 2 kh, 2 kh + 1) for NG <= 4 token groups (slot xa).
// Each 16-B x read feeds four mmas (two per tile). acc[4 rt + t] = tile rt, token group t: K-half partial sums.
template <int NG>
__device__ __forceinline__ void moe_unitkh(const unsigned char* __restrict__ st, const unsigned char* __restrict__ xa,
                                           int rp, int kh, int lane, int n, int q, float (&acc)[8][4]) {
    const unsigned char* w0 = st + (2 * rp) * WBYTES;
    const unsigned char* w1 = w0 + WBYTES;
    const unsigned s0 = reinterpret_cast<const unsigned*>(w0 + 2048 + lane * 8)[kh];
    const unsigned s1 = reinterpret_cast<const unsigned*>(w1 + 2048 + lane * 8)[kh];
    const unsigned char* xr0 = xa + n * XROW + q * 32 + kh * 256;
    #pragma unroll
    for (int gg = 0; gg < 2; ++gg) {
        const uint4 c0 = reinterpret_cast<const uint4*>(w0)[(2 * kh + gg) * 32 + lane];
        const uint4 c1 = reinterpret_cast<const uint4*>(w1)[(2 * kh + gg) * 32 + lane];
        const unsigned r0 = moe_scale2(s0, gg ? 0x4242u : 0x4040u);
        const unsigned r08 = moe_scale2(s0, gg ? 0x4343u : 0x4141u);
        const unsigned r1 = moe_scale2(s1, gg ? 0x4242u : 0x4040u);
        const unsigned r18 = moe_scale2(s1, gg ? 0x4343u : 0x4141u);
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            unsigned a[2][2][4];
            moe_dq(kp ? c0.z : c0.x, r0, r08, a[0][0]);
            moe_dq(kp ? c0.w : c0.y, r0, r08, a[0][1]);
            moe_dq(kp ? c1.z : c1.x, r1, r18, a[1][0]);
            moe_dq(kp ? c1.w : c1.y, r1, r18, a[1][1]);
            #pragma unroll
            for (int t = 0; t < NG; ++t) {
                const uint4 b = *reinterpret_cast<const uint4*>(xr0 + t * 8 * XROW + gg * 128 + kp * 16);
                #pragma unroll
                for (int rt = 0; rt < 2; ++rt) {
                    moe_mma(acc[4 * rt + t], a[rt][0], b.x, b.y);
                    moe_mma(acc[4 * rt + t], a[rt][1], b.z, b.w);
                }
            }
        }
    }
}

template <int EPI, int NSX, int L2, int XV>
__global__ void __launch_bounds__(NT + (XV >= 3 ? 32 : 64), 1) moe_gemmx_kernel(
        const unsigned char* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* __restrict__ X,
        const int* meta, const int* v_e, const int* v_off, const int* v_cnt, const int* r_tok,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ accp, int* __restrict__ cntp, int lg, const unsigned char* __restrict__ W2pf, int pf2,
        unsigned wtab, unsigned wtab2, float* __restrict__ ssq, const float* __restrict__ pw1) {
    constexpr int NX = NSX;              // x slots of 32 rows
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int SB = XV == 4 ? UBYTES + 2 * XBYTES : XV == 5 ? UBYTES + XBYTES : UBYTES;   // bytes per weights stage
    // raulkr (x32): XV 5 keeps one 32-row x slot per stage (cap 32), so 4 stages fit
    unsigned char* xbase = smem + NSX * SB;
    __shared__ __align__(8) unsigned long long fw[NSX], ew[NSX], fx[NX], ex[NX];
    __shared__ long long cp[MAXVV + 1];
    __shared__ int cw[MAXVV];
    __shared__ int wdone;                // units whose weights the weights producer issued (XV 1, 2)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int khmin = lg >> 8;           // raulkr (kh): K-half layout from this many token groups (lg | khmin << 8)
    lg &= 255;
    if (EPI == 1) moe_dep_wait();
    const int umask = (1 << lg) - 1;
    const int V = meta[0];
    const int U = V << lg;
    const int G = min((int)gridDim.x, U);
    if ((int)blockIdx.x >= G) {
        moe_dep_launch();
        return;
    }
    if (warp == 0) {
        long long carry = 0;
        for (int b0 = 0; b0 < V; b0 += 32) {
            const int v = b0 + lane;
            long long c = 0;
            if (v < V) {
                const int g = (v_cnt[v] + 7) >> 3;
                const int w = (int)((g <= 4 ? wtab >> (8 * (g - 1)) : wtab2 >> (8 * (g - 5))) & 255u);
                cw[v] = w;
                c = (long long)w << lg;
            }
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const long long t = __shfl_up_sync(0xffffffffu, c, o);
                if (lane >= o) c += t;
            }
            if (v < V) cp[v + 1] = carry + c;
            carry += __shfl_sync(0xffffffffu, c, 31);
        }
        if (lane == 0) cp[0] = 0;
    }
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < NSX; ++i) {
            moe_bar_init(&fw[i], 1);
            moe_bar_init(&ew[i], NW);
            moe_bar_init(&fx[i], 1);
            moe_bar_init(&ex[i], NW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        wdone = 0;
    }
    __syncthreads();
    const long long C = cp[V];
    auto unit_at = [&](long long t) -> int {  // first unit with cost offset >= t
        int lo = 0, hi = V;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (cp[mid] <= t) lo = mid;
            else hi = mid - 1;
        }
        if (lo >= V) return U;
        const long long i = (t - cp[lo] + cw[lo] - 1) / cw[lo];
        return (lo << lg) + (int)min(i, (long long)(umask + 1));
    };
    auto owner = [&](int u) -> int {
        const int v = u >> lg;
        const volatile long long* cv = cp;
        return (int)((cv[v] + (long long)(u & umask) * cw[v]) * (long long)min((int)gridDim.x, meta[0] << lg) / cv[meta[0]]);
    };
    const int ua = unit_at(((long long)blockIdx.x * C + G - 1) / G);
    const int ub = unit_at(((long long)(blockIdx.x + 1) * C + G - 1) / G);

    // x rows of unit u: its first ha rows into one slot, the rest into the next.
    int xv = -1, icnt = 0, ha = 0, s0 = -1, s1 = -1, xi_p = 0;
    auto issue_x4 = [&](int u, int iu) {
        if ((u >> lg) != xv) {
            xv = u >> lg;
            icnt = v_cnt[xv];
            const int off = v_off[xv];
            s0 = lane < icnt ? (EPI == 1 ? r_tok[off + lane] : off + lane) : -1;
            s1 = 32 + lane < icnt ? (EPI == 1 ? r_tok[off + 32 + lane] : off + 32 + lane) : -1;
        }
        const int s = iu % NSX;
        if (lane == 0) moe_bar_expect(&fw[s], (unsigned)(icnt * 512));
        __syncwarp();
        unsigned char* xd = smem + s * SB + UBYTES + lane * XROW;
        const size_t col = (size_t)(u & (CH - 1)) * 256;
        if (s0 >= 0) moe_bulk(xd, X + (size_t)s0 * HID + col, 512, &fw[s]);
        if (s1 >= 0) moe_bulk(xd + 32 * XROW, X + (size_t)s1 * HID + col, 512, &fw[s]);
    };
    auto issue_x = [&](int u, int iu) {
        if ((u >> lg) != xv) {
            xv = u >> lg;
            icnt = v_cnt[xv];
            ha = icnt <= 32 ? icnt : (L2 ? 8 * ((icnt + 15) >> 4) : 32);
            const int off = v_off[xv];
            s0 = lane < ha ? (EPI == 1 ? r_tok[off + lane] : off + lane) : -1;
            s1 = ha + lane < icnt ? (EPI == 1 ? r_tok[off + ha + lane] : off + ha + lane) : -1;
        }
        const int nx = icnt > 32 ? 2 : 1;
        for (int h = 0; h < nx; ++h, ++xi_p) {
            const int xs = xi_p & (NX - 1);
            if (xi_p >= NX) moe_bar_wait(&ex[xs], ((xi_p / NX) - 1) & 1);
            unsigned long long* bar = XV == 2 ? &fw[iu % NSX] : &fx[xs];
            if (lane == 0) {
                if (XV == 2 && h + 1 < nx) moe_bar_expect_only(bar, (unsigned)((h ? icnt - ha : ha) * 512));
                else moe_bar_expect(bar, (unsigned)((h ? icnt - ha : ha) * 512));
            }
            __syncwarp();
            const int sr = h ? s1 : s0;
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            if (sr >= 0)
                moe_bulk(xbase + xs * XBYTES + lane * XROW, X + (size_t)sr * HID + (u & (CH - 1)) * 256, 512, bar);
        }
    };
    if (warp == NW) {
        // Weights producer (and with SP the x rows too): a unit's weights need only its expert id.
        int wv = -1, ie = 0;
        const unsigned long long pol = moe_evict_first();
        auto issue_w = [&](int u, int i) {
            const int s = i % NSX;
            if (i >= NSX) moe_bar_wait(&ew[s], ((i / NSX) - 1) & 1);
            if ((u >> lg) != wv) {
                wv = u >> lg;
                ie = v_e[wv];
            }
            if (lane == 0) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                if (XV == 2 || XV == 4 || XV == 5) moe_bar_expect_only(&fw[s], (unsigned)UBYTES);
                else moe_bar_expect(&fw[s], (unsigned)UBYTES);
                moe_bulk_ef(smem + s * SB, W + ((size_t)((ie << lg) + (u & umask))) * UBYTES, UBYTES, &fw[s], pol);
                if (XV == 1 || XV == 2) {
                    __threadfence_block();
                    *(volatile int*)&wdone = i + 1;
                }
            }
        };
        const int pre = min(NSX, ub - ua);
        for (int i = 0; i < pre; ++i) issue_w(ua + i, i);
        if (XV >= 3 && EPI == 2) moe_dep_wait();
        moe_dep_launch();
        if (XV == 3)
            for (int i = 0; i < pre; ++i) issue_x(ua + i, i);
        if (XV == 4 || XV == 5)
            for (int i = 0; i < pre; ++i) issue_x4(ua + i, i);
        if (EPI == 1 && pf2 > 0) {
            // The down GEMM's first units for the CTA of the same index, into L2 while we stream.
            const int U2 = (U >> lg) << 8, G2 = min((int)gridDim.x, U2);
            if ((int)blockIdx.x < G2) {
                const int a2 = (int)((long long)U2 * blockIdx.x / G2), b2 = (int)((long long)U2 * (blockIdx.x + 1) / G2);
                for (int u2 = a2 + lane; u2 < min(b2, a2 + pf2); u2 += 32)
                    moe_prefetch_l2(W2pf + ((size_t)((v_e[u2 >> 8] << 8) + (u2 & 255))) * UBYTES, UBYTES);
            }
        }
        for (int i = pre; ua + i < ub; ++i) {
            issue_w(ua + i, i);
            if (XV == 3) issue_x(ua + i, i);
            if (XV == 4 || XV == 5) issue_x4(ua + i, i);
        }
        return;
    }
    if (XV < 3 && warp == NW + 1) {
        if (EPI == 2) moe_dep_wait();
        moe_dep_launch();
        for (int u = ua, i = 0; u < ub; ++u, ++i) {
            if (XV == 1 || XV == 2) {
                while (*(volatile int*)&wdone <= i) __nanosleep(20);
                __threadfence_block();
            }
            issue_x(u, i);
        }
        return;
    }
    moe_dep_launch();

    const int n = lane >> 2, q = lane & 3;
    const int rp = warp >> 1, th = warp & 1;
    const int ktile = 2 * (warp & 7) + (warp >> 3);   // raulkr (kh): the tile this warp owns after the swap
    float acc[8][4];
    #pragma unroll
    for (int t = 0; t < 8; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    int cv = -1, coff = 0, ccnt = 0, ng = 0, xi = 0;
    int hb = 0, hn = 0, ngh = 0;          // L2 big units: this warp's first token, tokens, token groups
    float gs = 0.f;
    int seg_c0 = ua & (CH - 1);

    #pragma unroll 1
    for (int u = ua, i = 0; u < ub; ++u, ++i) {
        const int s = i % NSX;
        const int v = u >> lg;
        const int rem = u & umask;
        const int rb = rem >> 4, c = rem & (CH - 1);
        if (v != cv) {
            cv = v;
            coff = v_off[v];
            ccnt = v_cnt[v];
            ng = (ccnt + 7) >> 3;
            gs = gsc[v_e[v]];
            const int ha = 8 * ((ccnt + 15) >> 4);
            hb = th ? ha : 0;
            hn = th ? ccnt - ha : ha;
            ngh = (hn + 7) >> 3;
        }
        const bool two = ng > 4;
        const bool l2 = L2 && two;
        const bool khl = !two && ng >= khmin;   // raulkr (kh)
        if (EPI == 2 && (u == ua || c == 0)) {
            // The epilogue's (1 + pw) values of this rowblock, into L1 while the units run.
            const float* pp = pw1 + (rb * NW + (l2 ? 2 * rp : khl ? ktile : warp)) * 16 + n;
            asm volatile("prefetch.global.L1 [%0];" :: "l"(pp));
            asm volatile("prefetch.global.L1 [%0];" :: "l"(pp + 8));
            if (l2) {
                asm volatile("prefetch.global.L1 [%0];" :: "l"(pp + 16));
                asm volatile("prefetch.global.L1 [%0];" :: "l"(pp + 24));
            }
        }
        const int xs0 = xi & (NX - 1), xs1 = (xi + 1) & (NX - 1);
        moe_bar_wait(&fw[s], (i / NSX) & 1);
        if (XV != 2 && XV != 4 && XV != 5) {
            moe_bar_wait(&fx[xs0], (xi / NX) & 1);
            if (two) moe_bar_wait(&fx[xs1], ((xi + 1) / NX) & 1);
        }
        const unsigned char* st = smem + s * SB;
        const unsigned char* xa = (XV == 4 || XV == 5) ? st + UBYTES : xbase + xs0 * XBYTES;
        const unsigned char* xb = (XV == 4 || XV == 5) ? st + UBYTES + XBYTES : xbase + xs1 * XBYTES;
        if (l2) {
            const unsigned char* xh = th ? xb : xa;
            if (ngh == 1) moe_unit2<1>(st, xh, rp, lane, n, q, acc);
            else if (ngh == 2) moe_unit2<2>(st, xh, rp, lane, n, q, acc);
            else if (ngh == 3) moe_unit2<3>(st, xh, rp, lane, n, q, acc);
            else if (ngh == 4) moe_unit2<4>(st, xh, rp, lane, n, q, acc);
        } else if (khl) {               // raulkr (kh)
            if (ng == 1) moe_unitkh<1>(st, xa, warp & 7, warp >> 3, lane, n, q, acc);
            else if (ng == 2) moe_unitkh<2>(st, xa, warp & 7, warp >> 3, lane, n, q, acc);
            else if (ng == 3) moe_unitkh<3>(st, xa, warp & 7, warp >> 3, lane, n, q, acc);
            else moe_unitkh<4>(st, xa, warp & 7, warp >> 3, lane, n, q, acc);
        } else if (NSX == 2 || !two) {  // 2 stages only up to 8 tokens: never a big unit
            if (ng == 1) moe_unitx<1>(st, xa, xb, warp, lane, n, q, acc);
            else if (ng == 2) moe_unitx<2>(st, xa, xb, warp, lane, n, q, acc);
            else if (ng == 3) moe_unitx<3>(st, xa, xb, warp, lane, n, q, acc);
            else moe_unitx<4>(st, xa, xb, warp, lane, n, q, acc);
        } else {
            if (ng == 5) moe_unitx<5>(st, xa, xb, warp, lane, n, q, acc);
            else if (ng == 6) moe_unitx<6>(st, xa, xb, warp, lane, n, q, acc);
            else if (ng == 7) moe_unitx<7>(st, xa, xb, warp, lane, n, q, acc);
            else moe_unitx<8>(st, xa, xb, warp, lane, n, q, acc);
        }
        const bool rbend = c == CH - 1 || u == ub - 1;
        __syncwarp();
        if (lane == 0) {
            if (!(khl && rbend)) moe_bar_arrive(&ew[s]);   // raulkr (kh): the swap below still needs the stage
            if (XV != 4 && XV != 5) {
                moe_bar_arrive(&ex[xs0]);
                if (two) moe_bar_arrive(&ex[xs1]);
            }
        }
        xi += two ? 2 : 1;

        if (rbend) {
            if (khl) {
                // raulkr (kh): warps w and w ^ 8 hold K-half partials of tiles 2 (w & 7) and 2 (w & 7) + 1. Each gives
                // the partner its half of the partner's tile through the stage's weights area, which every consumer
                // warp has finished reading at the first barrier; the stage is released after the second read.
                float* xch = reinterpret_cast<float*>(smem + s * SB);
                const int kh = warp >> 3;
                asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    if (t < ng) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) xch[(warp * 16 + t * 4 + k) * 32 + lane] = kh ? acc[t][k] : acc[4 + t][k];
                    }
                asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    if (t < ng) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float o = xch[((warp ^ 8) * 16 + t * 4 + k) * 32 + lane];
                            acc[t][k] = (kh ? acc[4 + t][k] : acc[t][k]) + o;
                            acc[4 + t][k] = 0.f;
                        }
                    }
                __syncwarp();
                if (lane == 0) moe_bar_arrive(&ew[s]);
            } else if (!two) {
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) acc[t][k] += acc[t + 4][k];
            }
            // Epilogue for one layout (compile time): RT row tiles x TG token groups of acc,
            // acc index AI(rt, t), tokens tb + t * 8 + 2q + j (fewer than tn), partial slots of
            // 16 RT rows x TS token columns.
            auto epi = [&](auto lay) {
                constexpr bool LL = decltype(lay)::value;
                constexpr int RT = LL ? 2 : 1, TG = LL ? 4 : 8, TS = LL ? 32 : 64;
                const int tb = LL ? hb : 0, tn = LL ? hn : ccnt, gn = LL ? ngh : ng;
                auto tile_of = [&](int rt) { return rb * NW + (LL ? 2 * rp + rt : khl ? ktile : warp); };
                bool store = true;
                if (!(seg_c0 == 0 && c == CH - 1)) {
                    // Shared rowblock (see moe_gemm_kernel).
                    const int rbu = u - c;
                    const int first = owner(rbu);
                    const int last = owner(rbu + CH - 1);
                    if ((int)blockIdx.x != first) {
                        float* ap = accp + ((size_t)blockIdx.x * NW + warp) * 1024;
                        #pragma unroll
                        for (int rt = 0; rt < RT; ++rt)
                            #pragma unroll
                            for (int t = 0; t < TG; ++t) {
                                if (t < gn) {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k)
                                        if (t * 8 + 2 * q + (k & 1) < tn)
                                            __stcg(ap + (16 * rt + n + 8 * (k >> 1)) * TS + t * 8 + 2 * q + (k & 1),
                                                   acc[LL ? 4 * rt + t : t][k]);
                                }
                            }
                        asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
                        if (tid == 0) {
                            __threadfence();
                            moe_st_release(cntp + blockIdx.x, 1);
                        }
                        store = false;
                    } else {
                        for (int cb = first + 1; cb <= last; ++cb) {
                            if (tid == 0) {
                                for (int w8 = 0; moe_ld_acquire(cntp + cb) == 0; ++w8) {
                                    __nanosleep(32);
                                    if (w8 == (1 << 26)) __trap();
                                }
                                cntp[cb] = 0;
                            }
                            asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
                            const float* bp = accp + ((size_t)cb * NW + warp) * 1024;
                            #pragma unroll
                            for (int rt = 0; rt < RT; ++rt)
                                #pragma unroll
                                for (int t = 0; t < TG; ++t) {
                                    if (t < gn) {
                                        #pragma unroll
                                        for (int k = 0; k < 4; ++k)
                                            if (t * 8 + 2 * q + (k & 1) < tn)
                                                acc[LL ? 4 * rt + t : t][k] +=
                                                    __ldcg(bp + (16 * rt + n + 8 * (k >> 1)) * TS + t * 8 + 2 * q + (k & 1));
                                    }
                                }
                        }
                    }
                }
                if (store) {
                    float p0[RT], p1[RT];
                    #pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        p0[rt] = EPI == 2 ? pw1[tile_of(rt) * 16 + n] : 0.f;
                        p1[rt] = EPI == 2 ? pw1[tile_of(rt) * 16 + 8 + n] : 0.f;
                    }
                    #pragma unroll
                    for (int t = 0; t < TG; ++t) {
                        if (t < gn) {
                            float sv[2] = {0.f, 0.f};
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                const int tok = t * 8 + 2 * q + j;
                                if (tok < tn) {
                                    __nv_bfloat16* o = out + (size_t)(coff + tb + tok) * HID;
                                    #pragma unroll
                                    for (int rt = 0; rt < RT; ++rt) {
                                        const float* a4 = acc[LL ? 4 * rt + t : t];
                                        if (EPI == 1) {
                                            // gate/up rounded to BF16 first, as SGLang stores them
                                            const float hg = __bfloat162float(__float2bfloat16(a4[j] * gs));
                                            const float hu = __bfloat162float(__float2bfloat16(a4[2 + j] * gs));
                                            o[tile_of(rt) * 8 + n] = __float2bfloat16(__fdividef(hg, 1.f + __expf(-hg)) * hu);
                                        } else {
                                            const __nv_bfloat16 y0 = __float2bfloat16(a4[j] * gs);
                                            const __nv_bfloat16 y1 = __float2bfloat16(a4[2 + j] * gs);
                                            o[tile_of(rt) * 16 + n] = y0;
                                            o[tile_of(rt) * 16 + 8 + n] = y1;
                                            const float v0 = __bfloat162float(y0) * p0[rt], v1 = __bfloat162float(y1) * p1[rt];
                                            sv[j] += v0 * v0 + v1 * v1;
                                        }
                                    }
                                }
                            }
                            if (EPI == 2) {
                                #pragma unroll
                                for (int j = 0; j < 2; ++j) {
                                    float vv = sv[j];
                                    vv += __shfl_xor_sync(0xffffffffu, vv, 4);
                                    vv += __shfl_xor_sync(0xffffffffu, vv, 8);
                                    vv += __shfl_xor_sync(0xffffffffu, vv, 16);
                                    const int tok = t * 8 + 2 * q + j;
                                    if (n == 0 && tok < tn) atomicAdd(ssq + coff + tb + tok, vv);
                                }
                            }
                        }
                    }
                }
            };
            if (L2 && two) epi(std::true_type{});
            else epi(std::false_type{});
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                #pragma unroll
                for (int k = 0; k < 4; ++k) acc[t][k] = 0.f;
            seg_c0 = 0;
        }
    }
}

// out[t] = sum over local slots j of w[t, j] * rmsnorm(y[r] * (1 + pw)), with each route's sum of
// squares from GEMM2 (ssq): 2^lcpt CTAs of 512 >> lcpt threads per token, 8 columns per thread, no
// reduction. Routing data and pw are read before the wait (the routing kernel finished before GEMM1
// passed its own wait); FP32 math in the reference's order.
__global__ void __launch_bounds__(512) moe_final2_kernel(
        const __nv_bfloat16* Y, const int* slot2r, const float* __restrict__ topw,
        const float* __restrict__ pw1, const float* ssq, __nv_bfloat16* __restrict__ out, int lcpt) {
    const int t = blockIdx.x >> lcpt;
    const int k0 = ((blockIdx.x & ((1 << lcpt) - 1)) * blockDim.x + threadIdx.x) * 8;
    const float4 p0 = *reinterpret_cast<const float4*>(pw1 + k0);
    const float4 p1 = *reinterpret_cast<const float4*>(pw1 + k0 + 4);
    const float p[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    int rr[8];
    float w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        rr[j] = slot2r[t * 8 + j];
        w[j] = topw[t * 8 + j];
    }
    moe_dep_wait();
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (rr[j] >= 0) {
            const uint4 y4 = *reinterpret_cast<const uint4*>(Y + (size_t)rr[j] * HID + k0);
            const float sc = w[j] * rsqrtf(ssq[rr[j]] * (1.f / HID) + 1e-8f);
            const unsigned yw[4] = {y4.x, y4.y, y4.z, y4.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[2 * i] += __uint_as_float(yw[i] << 16) * p[2 * i] * sc;
                o[2 * i + 1] += __uint_as_float(yw[i] & 0xffff0000u) * p[2 * i + 1] * sc;
            }
        }
    }
    uint4 r4;
    unsigned* rw = reinterpret_cast<unsigned*>(&r4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
        rw[i] = *reinterpret_cast<const unsigned*>(&h);
    }
    *reinterpret_cast<uint4*>(out + (size_t)t * HID + k0) = r4;
}

void moe_prep(torch::Tensor ids, torch::Tensor lsp, torch::Tensor meta, torch::Tensor v_e, torch::Tensor v_off,
              torch::Tensor v_cnt, torch::Tensor r_tok, torch::Tensor slot2r, torch::Tensor W13, int64_t grid,
              int64_t pf, torch::Tensor ssq, int64_t cap) {
    moe_prep_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), (int)ids.numel(), lsp.data_ptr<int>(), meta.data_ptr<int>(), v_e.data_ptr<int>(),
        v_off.data_ptr<int>(), v_cnt.data_ptr<int>(), r_tok.data_ptr<int>(), slot2r.data_ptr<int>(),
        (const unsigned char*)W13.data_ptr(), (int)grid, (int)pf, ssq.data_ptr<float>(), (int)cap);
}

static cudaLaunchConfig_t moe_cfg(unsigned grid, unsigned block, size_t smem, cudaLaunchAttribute* attr, bool pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cfg;
}

void moe_gemm(int64_t epi, torch::Tensor W, torch::Tensor gsc, torch::Tensor X, torch::Tensor meta, torch::Tensor v_e,
              torch::Tensor v_off, torch::Tensor v_cnt, torch::Tensor r_tok, torch::Tensor out, torch::Tensor accp,
              torch::Tensor cntp, int64_t lg, int64_t grid, int64_t pdl, torch::Tensor W2pf, int64_t pf2,
              int64_t wtab, int64_t ns, torch::Tensor ssq, torch::Tensor pw1, int64_t xb) {
    const bool two = ns == 2;
    auto k = two ? (epi == 1 ? moe_gemm_kernel<1, 2> : moe_gemm_kernel<2, 2>)
                 : (epi == 1 ? moe_gemm_kernel<1, NS> : moe_gemm_kernel<2, NS>);
    const int smem = (two ? 2 : NS) * STAGE;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = moe_cfg((unsigned)grid, NT + 32, smem, attr, pdl != 0);
    cudaLaunchKernelEx(&cfg, k,
        (const unsigned char*)W.data_ptr(), (const float*)gsc.data_ptr<float>(), (const __nv_bfloat16*)X.data_ptr(),
        (const int*)meta.data_ptr<int>(), (const int*)v_e.data_ptr<int>(), (const int*)v_off.data_ptr<int>(),
        (const int*)v_cnt.data_ptr<int>(), (const int*)r_tok.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr(),
        accp.data_ptr<float>(), cntp.data_ptr<int>(), (int)lg, (const unsigned char*)W2pf.data_ptr(), (int)pf2,
        (unsigned)wtab, (int)xb, ssq.data_ptr<float>(), pw1.data_ptr<float>());
}

void moe_gemmx(int64_t epi, torch::Tensor W, torch::Tensor gsc, torch::Tensor X, torch::Tensor meta,
               torch::Tensor v_e, torch::Tensor v_off, torch::Tensor v_cnt, torch::Tensor r_tok, torch::Tensor out,
               torch::Tensor accp, torch::Tensor cntp, int64_t lg, int64_t grid, int64_t pdl, torch::Tensor W2pf,
               int64_t pf2, int64_t wtab, int64_t wtab2, int64_t ns, torch::Tensor ssq, torch::Tensor pw1,
               int64_t l2) {
    const bool two = ns == 2;
    // 3 stages of 36,864 B of weights + room for 64 x rows (two 32-row halves of 16,896 B)
    // raulkr (kh): l2 == 1 picks the token-half layout (L2 = 1) for units of 5-8 token groups
    // raulkr (x32): l2 == 5 picks 4 stages with one 32-row x slot each (virtual experts of at most 32 tokens)
    auto k = l2 == 5 ? (epi == 1 ? moe_gemmx_kernel<1, 4, 0, 5> : moe_gemmx_kernel<2, 4, 0, 5>)
           : epi == 1 ? (l2 == 1 ? moe_gemmx_kernel<1, 3, 1, 4> : moe_gemmx_kernel<1, 3, 0, 4>)
                      : (l2 == 1 ? moe_gemmx_kernel<2, 3, 1, 4> : moe_gemmx_kernel<2, 3, 0, 4>);
    const bool sp = true;
    const int smem = l2 == 5 ? 4 * (UBYTES + XBYTES) : 3 * (UBYTES + 2 * XBYTES);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = moe_cfg((unsigned)grid, NT + (sp ? 32 : 64), smem, attr, pdl != 0);
    cudaLaunchKernelEx(&cfg, k,
        (const unsigned char*)W.data_ptr(), (const float*)gsc.data_ptr<float>(), (const __nv_bfloat16*)X.data_ptr(),
        (const int*)meta.data_ptr<int>(), (const int*)v_e.data_ptr<int>(), (const int*)v_off.data_ptr<int>(),
        (const int*)v_cnt.data_ptr<int>(), (const int*)r_tok.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr(),
        accp.data_ptr<float>(), cntp.data_ptr<int>(), (int)lg, (const unsigned char*)W2pf.data_ptr(), (int)pf2,
        (unsigned)wtab, (unsigned)wtab2, ssq.data_ptr<float>(), pw1.data_ptr<float>());
}

void moe_final2(torch::Tensor Y, torch::Tensor slot2r, torch::Tensor topw, torch::Tensor pw1, torch::Tensor ssq,
                torch::Tensor out, int64_t lcpt, int64_t pdl) {
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = moe_cfg((unsigned)out.size(0) << lcpt, 512 >> lcpt, 0, attr, pdl != 0);
    cudaLaunchKernelEx(&cfg, moe_final2_kernel, (const __nv_bfloat16*)Y.data_ptr(), (const int*)slot2r.data_ptr<int>(),
                       (const float*)topw.data_ptr<float>(), (const float*)pw1.data_ptr<float>(),
                       (const float*)ssq.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)lcpt);
}

void moe_prep_norm(torch::Tensor ids, torch::Tensor lsp, torch::Tensor meta, torch::Tensor v_e, torch::Tensor v_off,
                   torch::Tensor v_cnt, torch::Tensor r_tok, torch::Tensor slot2r, torch::Tensor xin,
                   torch::Tensor pw, torch::Tensor xout, double eps, torch::Tensor ssq, int64_t cap) {
    const int ntok = (int)xin.size(0);
    moe_prep_norm_kernel<<<ntok + 1, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), ntok, lsp.data_ptr<int>(), meta.data_ptr<int>(), v_e.data_ptr<int>(),
        v_off.data_ptr<int>(), v_cnt.data_ptr<int>(), r_tok.data_ptr<int>(), slot2r.data_ptr<int>(),
        (const __nv_bfloat16*)xin.data_ptr(), pw.data_ptr<float>(), (__nv_bfloat16*)xout.data_ptr(), (float)eps,
        ssq.data_ptr<float>(), (int)cap);
}

// ---- Split-intermediate ("split-I") fused MoE for up to 32 tokens ----------------------------------
// One launch instead of gemm1 + gemm2: a task = (virtual expert, slice of 64 intermediate columns). Its
// 8 A-units (W13 gate and up rows of the slice x 512 K each, warp w: tile w & 7, K half w >> 3) give
// h = x . W13_slice^T; warps 8-15 hand their K half to warps 0-7, which form act = silu(gate) * up as
// BF16 (as gemm1 stores it) in shared memory; its 4 B-units (W2 rows x the slice's 64 K, warp w: tile w
// of 4 rowblocks) give y_part = act . W2[:, slice]^T, added into an FP32 y with float4 atomics (a
// per-warp transpose makes 4 consecutive columns per lane). The routing tables are built in every CTA
// (moe_route_local, virtual experts of at most 8 NG tokens: NG MMA n-blocks, the second skipped when a
// task has 8 tokens or fewer); tasks go round-robin over the CTAs, slice-major (task t = expert t % V,
// slice t / V: the CTAs working at the same time spread their y atomics over all the experts' rows); the
// TMA producer streams the units of
// the CTA's tasks through NSX stages (36 KB of weights, plus the tokens' x rows for A-units). NSX and NG
// are chosen in prepare. The final kernel normalizes and weights y per token and zeroes the rows it read
// for the next call.
namespace {
constexpr int SI_S = 64;                    // intermediate columns per task
constexpr int SI_TASKS = HID / SI_S;        // tasks per expert (intermediate width = HID)
constexpr int SI_AU = 8, SI_BU = 4, SI_UNITS = SI_AU + SI_BU;
constexpr int SI_XROW = 1040;               // staged x row: 512 BF16 + 16 B (conflict-free 16-B reads)
constexpr int SI_AROW = 144;                // act row: 64 BF16 + 16 B
constexpr int SI_MAXCALL = 32;              // tokens per call at most (y rows: 8 per token)
template <int NG> __host__ __device__ constexpr int si_stage() { return UBYTES + 8 * NG * SI_XROW; }
}

// One A-unit: the warp's 16 rows x 256 K (4 groups), x at its K half, for the task's ng (<= NG) token groups.
template <int NG>
__device__ __forceinline__ void si_unit_a(const unsigned char* __restrict__ st, int warp, int lane, int n, int q,
                                          int ng, float (&acc)[NG][2][4]) {
    const uint4* wp = reinterpret_cast<const uint4*>(st + warp * WBYTES);
    const uint2 sc = *reinterpret_cast<const uint2*>(st + warp * WBYTES + 2048 + lane * 8);
    const unsigned char* xb = st + UBYTES + n * SI_XROW + (warp >> 3) * 512 + q * 32;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 cw = wp[g * 32 + lane];
        const unsigned sw = g < 2 ? sc.x : sc.y;
        const unsigned sr = moe_scale2(sw, (g & 1) ? 0x4242u : 0x4040u);
        const unsigned sr8 = moe_scale2(sw, (g & 1) ? 0x4343u : 0x4141u);
        unsigned a[4][4];
        moe_dq(cw.x, sr, sr8, a[0]);
        moe_dq(cw.y, sr, sr8, a[1]);
        moe_dq(cw.z, sr, sr8, a[2]);
        moe_dq(cw.w, sr, sr8, a[3]);
        #pragma unroll
        for (int k = 0; k < NG; ++k) {
            if (k == 0 || k < ng) {                       // warp-uniform
                const unsigned char* xg = xb + k * 8 * SI_XROW + g * 128;
                const uint4 b01 = *reinterpret_cast<const uint4*>(xg);
                const uint4 b23 = *reinterpret_cast<const uint4*>(xg + 16);
                moe_mma(acc[k][0], a[0], b01.x, b01.y);
                moe_mma(acc[k][1], a[1], b01.z, b01.w);
                moe_mma(acc[k][0], a[2], b23.x, b23.y);
                moe_mma(acc[k][1], a[3], b23.z, b23.w);
            }
        }
    }
}

// One tile of a B-unit: rows n, n + 8 of the warp's tile i x the slice's 64 K against act (fragments b01 /
// b23 of the ng token groups), out[k] = the C fragment of token group k.
template <int NG>
__device__ __forceinline__ void si_tile_b(const unsigned char* __restrict__ st, int warp, int lane, int i, int ng,
                                          const uint4 (&b01)[NG], const uint4 (&b23)[NG], float (&out)[NG][4]) {
    const uint4 cw = reinterpret_cast<const uint4*>(st + warp * WBYTES)[i * 32 + lane];
    const unsigned sw = reinterpret_cast<const unsigned*>(st + warp * WBYTES + 2048 + lane * 8)[i >> 1];
    const unsigned sr = moe_scale2(sw, (i & 1) ? 0x4242u : 0x4040u);
    const unsigned sr8 = moe_scale2(sw, (i & 1) ? 0x4343u : 0x4141u);
    unsigned a[4][4];
    moe_dq(cw.x, sr, sr8, a[0]);
    moe_dq(cw.y, sr, sr8, a[1]);
    moe_dq(cw.z, sr, sr8, a[2]);
    moe_dq(cw.w, sr, sr8, a[3]);
    #pragma unroll
    for (int k = 0; k < NG; ++k) {
        if (k == 0 || k < ng) {
            float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
            moe_mma(c0, a[0], b01[k].x, b01[k].y);
            moe_mma(c1, a[1], b01[k].z, b01[k].w);
            moe_mma(c0, a[2], b23[k].x, b23[k].y);
            moe_mma(c1, a[3], b23[k].z, b23[k].w);
            #pragma unroll
            for (int j = 0; j < 4; ++j) out[k][j] = c0[j] + c1[j];
        }
    }
}

// Cluster (CTA pair) helpers: a shared address in the partner CTA, a remote mbarrier arrival, a cluster-
// scope wait, and a 16-byte load from the partner's shared memory.
__device__ __forceinline__ unsigned si_mapa(unsigned addr, unsigned rank) {
    unsigned r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}
__device__ __forceinline__ void si_arrive_remote(unsigned bar) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void si_wait_cluster(unsigned long long* b) {
    unsigned ok = 0;
    for (int i = 0; !ok; ++i) {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                     : "=r"(ok) : "r"(moe_sa(b)) : "memory");
        if (i == (1 << 24)) __trap();
    }
}
__device__ __forceinline__ float4 si_ld_remote(unsigned addr) {
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
    return v;
}

template <int NSX, int NG>
__global__ void __launch_bounds__(NT + 32, 1) moe_si_kernel(
        const unsigned char* __restrict__ W13, const unsigned char* __restrict__ W2, const float* __restrict__ g13,
        const float* __restrict__ g2, const __nv_bfloat16* __restrict__ X, float* Y,
        const int* __restrict__ ids, int nslots, const int* __restrict__ lsp, int* __restrict__ slot2r,
        unsigned long long* __restrict__ prof) {
    constexpr int STAGE = si_stage<NG>();
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) unsigned long long full[NSX], empty[NSX];
    __shared__ short sv_e[LVV], sv_off[LVV], sv_cnt[LVV];
    __shared__ unsigned short sr_tok[LSLOTS];
    __shared__ int sh[34];
    __shared__ __align__(16) unsigned char act[8 * NG * SI_AROW];
    __shared__ __align__(16) float red[8][32][4 * NG];
    __shared__ __align__(16) float tr[NW][160];   // [8 tokens][20]: conflict-free fragment stores
    __shared__ __align__(16) float xch[8][32][4 * NG];   // this CTA's K-half sums of its half task (pairs)
    __shared__ __align__(8) unsigned long long xbar[2];   // partner's sums ready / partner done reading ours
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) MOE_PROF(0);
    // The routing tables (the stage buffers are free until the producer starts: scratch in stage 0).
    const int V = moe_route_local<NW + 1, 8 * NG>(ids, nslots, lsp, reinterpret_cast<unsigned short*>(smem), sv_e,
                                                  sv_off, sv_cnt, sr_tok, blockIdx.x == 0 ? slot2r : nullptr, sh);
    const int ntask = V * SI_TASKS, G = (int)gridDim.x, b = (int)blockIdx.x;
    // A partial last wave of r tasks with 2 r <= G runs as half tasks on the CTA pairs (2 i, 2 i + 1) of
    // the launch's clusters, first (the pair starts together): half hh does A-units 4 hh..4 hh + 3 and,
    // after swapping K-half sums with its partner through distributed shared memory, B-units 2 hh, 2 hh + 1.
    const int q = ntask / G, r = ntask - q * G;
    const bool split = r > 0 && 2 * r <= G;
    const int nfull = q + (!split && b < r ? 1 : 0);          // whole tasks b, b + G, ...
    const int hh = split && b < 2 * r ? (b & 1) : -1;         // half hh of task q G + b / 2, or none
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < NSX; ++i) {
            moe_bar_init(&full[i], 1);
            moe_bar_init(&empty[i], NW);
        }
        moe_bar_init(&xbar[0], 1);
        moe_bar_init(&xbar[1], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // Every thread of both CTAs of the pair: the partner's barriers exist before any remote arrival.
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid == 0) MOE_PROF(1);
    if (nfull == 0 && hh < 0) {
        moe_dep_launch();
        return;
    }
    const int nhalf = hh >= 0 ? SI_UNITS / 2 : 0;
    const int nunits = nhalf + nfull * SI_UNITS;

    if (warp == NW) {
        // Producer. Weights need only the expert: the first stages' go out before the wait for the
        // previous kernel (x, and the final kernel's zeroing of Y, come from earlier kernels).
        const unsigned long long pol = moe_evict_first();
        auto locate = [&](int i, int& v, int& u) -> int {     // unit i of this CTA -> (expert slot, unit, slice)
            int task;
            if (i < nhalf) {                                   // the half task: 4 A-units, then 2 B-units
                u = i < 4 ? 4 * hh + i : SI_AU + 2 * hh + (i - 4);
                task = q * G + (b >> 1);
            } else {
                const int k = (i - nhalf) / SI_UNITS;
                u = (i - nhalf) - k * SI_UNITS;
                task = b + k * G;
            }
            const int sl = task / V;
            v = task - sl * V;
            return sl;
        };
        auto issue_w = [&](int i) {
            int v, u;
            const int sl = locate(i, v, u);
            const int s = i % NSX;
            if (i >= NSX) moe_bar_wait(&empty[s], ((i / NSX) - 1) & 1);
            if (lane == 0) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                moe_bar_expect_only(&full[s], (unsigned)UBYTES);
                const size_t e = (size_t)sv_e[v];
                const unsigned char* src = u < SI_AU ? W13 + ((e * SI_TASKS + sl) * SI_AU + u) * UBYTES
                                                     : W2 + ((e * SI_TASKS + sl) * SI_BU + (u - SI_AU)) * UBYTES;
                moe_bulk_ef(smem + s * STAGE, src, UBYTES, &full[s], pol);
            }
        };
        auto issue_x = [&](int i) {
            int v, u;
            locate(i, v, u);
            const int s = i % NSX;
            const int cnt = sv_cnt[v];
            if (lane == 0) moe_bar_expect(&full[s], u < SI_AU ? (unsigned)(cnt * 1024) : 0u);  // the arrival
            __syncwarp();
            if (u < SI_AU && lane < cnt)
                moe_bulk(smem + s * STAGE + UBYTES + lane * SI_XROW,
                         X + (size_t)sr_tok[sv_off[v] + lane] * HID + u * 512, 1024, &full[s]);
        };
        const int pre = min(NSX, nunits);
        if (lane == 0) MOE_PROF(5);
        for (int i = 0; i < pre; ++i) issue_w(i);
        moe_dep_wait();
        if (lane == 0) MOE_PROF(6);
        moe_dep_launch();
        for (int i = 0; i < pre; ++i) issue_x(i);
        for (int i = pre; i < nunits; ++i) {
            issue_w(i);
            issue_x(i);
        }
        if (lane == 0) MOE_PROF(7);
        return;
    }
    moe_dep_launch();

    const int n = lane >> 2, qd = lane & 3;
    int i = 0;
    for (int k = (hh >= 0 ? -1 : 0); k < nfull; ++k) {      // k = -1: the half task
        const bool half = k < 0;
        const int task = half ? q * G + (b >> 1) : b + k * G;
        const int na = half ? 4 : SI_AU, nb = half ? 2 : SI_BU, b0 = half ? 2 * hh : 0;
        const int v = task % V;
        const int e = sv_e[v], cnt = sv_cnt[v], off = sv_off[v];
        const int ng = (cnt + 7) >> 3;
        const float ga = g13[e], gb = g2[e];
        float acc[NG][2][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[g][h][j] = 0.f;
        #pragma unroll 1
        for (int u = 0; u < na; ++u, ++i) {
            const int s = (int)((unsigned)i % NSX);   // raulkr (l5): unsigned
            moe_bar_wait(&full[s], ((unsigned)i / NSX) & 1u);
            if (tid == 0 && i == 0) MOE_PROF(2);
            si_unit_a<NG>(smem + s * STAGE, warp, lane, n, qd, ng, acc);
            __syncwarp();
            if (lane == 0) moe_bar_arrive(&empty[s]);
        }
        // K halves: warps 8-15 hand theirs to warps 0-7, which write act (gate row n, up row n + 8 of
        // tile `warp` = slice column 8 warp + n; tokens 8 b + 2q and 8 b + 2q + 1 of token group b).
        float hsum[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g)
            #pragma unroll
            for (int j = 0; j < 4; ++j) hsum[g][j] = acc[g][0][j] + acc[g][1][j];
        if (warp >= 8) {
            #pragma unroll
            for (int g = 0; g < NG; ++g)
                *reinterpret_cast<float4*>(&red[warp - 8][lane][4 * g]) = make_float4(hsum[g][0], hsum[g][1], hsum[g][2], hsum[g][3]);
        }
        asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
        if (warp < 8) {
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const float4 o = *reinterpret_cast<const float4*>(&red[warp][lane][4 * g]);
                hsum[g][0] += o.x;
                hsum[g][1] += o.y;
                hsum[g][2] += o.z;
                hsum[g][3] += o.w;
            }
        }
        if (half) {
            // The partner holds the other K half: publish ours in xch, arrive on the partner's xbar[0],
            // wait for its arrival on ours, add its sums (both CTAs then hold identical sums), tell it we
            // are done reading (its xbar[1]; we wait on ours before this CTA exits).
            if (warp < 8) {
                #pragma unroll
                for (int g = 0; g < NG; ++g)
                    *reinterpret_cast<float4*>(&xch[warp][lane][4 * g]) = make_float4(hsum[g][0], hsum[g][1], hsum[g][2], hsum[g][3]);
            }
            asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
            const unsigned partner = (unsigned)(hh ^ 1);
            if (tid == 0) si_arrive_remote(si_mapa(moe_sa(&xbar[0]), partner));
            si_wait_cluster(&xbar[0]);
            if (warp < 8) {
                const unsigned rx = si_mapa(moe_sa(&xch[warp][lane][0]), partner);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    const float4 o = si_ld_remote(rx + 16 * g);
                    hsum[g][0] += o.x;
                    hsum[g][1] += o.y;
                    hsum[g][2] += o.z;
                    hsum[g][3] += o.w;
                }
            }
            asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
            if (tid == 0) si_arrive_remote(si_mapa(moe_sa(&xbar[1]), partner));
        }
        if (warp < 8) {
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g == 0 || g < ng) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        // gate and up rounded to BF16 first, as SGLang's gate/up GEMM output
                        const float hg = __bfloat162float(__float2bfloat16(hsum[g][j] * ga));
                        const float hu = __bfloat162float(__float2bfloat16(hsum[g][2 + j] * ga));
                        *reinterpret_cast<__nv_bfloat16*>(act + (8 * g + 2 * qd + j) * SI_AROW + (warp * 8 + n) * 2) =
                            __float2bfloat16(__fdividef(hg, 1.f + __expf(-hg)) * hu);
                    }
                }
            }
        }
        asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
        if (tid == 0 && k == 0) MOE_PROF(3);
        float* tw = tr[warp];
        uint4 b01[NG], b23[NG];                           // act fragments (the same for every B tile)
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || g < ng) {
                b01[g] = *reinterpret_cast<const uint4*>(act + (8 * g + n) * SI_AROW + qd * 32);
                b23[g] = *reinterpret_cast<const uint4*>(act + (8 * g + n) * SI_AROW + qd * 32 + 16);
            }
        }
        #pragma unroll 1
        for (int bu = b0; bu < b0 + nb; ++bu, ++i) {
            const int s = (int)((unsigned)i % NSX);   // raulkr (l5): unsigned
            moe_bar_wait(&full[s], ((unsigned)i / NSX) & 1u);
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                float o[NG][4];
                si_tile_b<NG>(smem + s * STAGE, warp, lane, t4, ng, b01, b23, o);
                if (t4 == 3) {                            // the stage's last read: release it
                    __syncwarp();
                    if (lane == 0) moe_bar_arrive(&empty[s]);
                }
                // y[off + token][col] += gb * part: through tw [8 tokens][16 cols] for float4 atomics.
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || g < ng) {
                        tw[(2 * qd) * 20 + n] = o[g][0] * gb;
                        tw[(2 * qd + 1) * 20 + n] = o[g][1] * gb;
                        tw[(2 * qd) * 20 + n + 8] = o[g][2] * gb;
                        tw[(2 * qd + 1) * 20 + n + 8] = o[g][3] * gb;
                        __syncwarp();
                        const int tok = 8 * g + (lane >> 2), c4 = (lane & 3) * 4;
                        if (tok < cnt) {
                            const float4 f = *reinterpret_cast<const float4*>(tw + (lane >> 2) * 20 + c4);
                            atomicAdd(reinterpret_cast<float4*>(Y + (size_t)(off + tok) * HID + (4 * bu + t4) * 256 + warp * 16 + c4), f);
                        }
                        __syncwarp();
                    }
                }
            }
        }
    }
    if (hh >= 0) si_wait_cluster(&xbar[1]);   // the partner has read our xch: our shared memory may go
    if (tid == 0) MOE_PROF(4);
}

// out[t] = sum over local slots j of w[t, j] * rmsnorm(bf16(y[r]) * (1 + pw)); then y[r] = 0 for the next
// call. One CTA of 1024 threads per token, 4 columns each.
__global__ void __launch_bounds__(1024) moe_final_si_kernel(
        float* Y, const int* slot2r, const float* __restrict__ topw,
        const float* __restrict__ pw1, __nv_bfloat16* __restrict__ out) {
    __shared__ float red[32][8];
    __shared__ float tot[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int k0 = tid * 4;
    moe_dep_wait();
    const float4 p4 = *reinterpret_cast<const float4*>(pw1 + k0);
    const float p[4] = {p4.x, p4.y, p4.z, p4.w};
    int rr[8];
    float v[8][4], ss[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        rr[j] = slot2r[t * 8 + j];
        ss[j] = 0.f;
        if (rr[j] >= 0) {
            const float4 y4 = *reinterpret_cast<const float4*>(Y + (size_t)rr[j] * HID + k0);
            const float yy[4] = {y4.x, y4.y, y4.z, y4.w};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                v[j][c] = __bfloat162float(__float2bfloat16(yy[c])) * p[c];
                ss[j] += v[j][c] * v[j][c];
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) v[j][c] = 0.f;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], o);
        if (lane == 0) red[warp][j] = ss[j];
    }
    __syncthreads();
    if (tid < 8) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < 32; ++w) s += red[w][tid];
        tot[tid] = s;
    }
    __syncthreads();
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (rr[j] >= 0) {
            const float sc = topw[t * 8 + j] * rsqrtf(tot[j] * (1.f / HID) + 1e-8f);
            #pragma unroll
            for (int c = 0; c < 4; ++c) o[c] += v[j][c] * sc;
            *reinterpret_cast<float4*>(Y + (size_t)rr[j] * HID + k0) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(o[0], o[1]), h1 = __floats2bfloat162_rn(o[2], o[3]);
    uint2 r2;
    r2.x = *reinterpret_cast<const unsigned*>(&h0);
    r2.y = *reinterpret_cast<const unsigned*>(&h1);
    *reinterpret_cast<uint2*>(out + (size_t)t * HID + k0) = r2;
}

// W13s / W2s: splitI_pack.py layouts; Y: FP32 [8 T, HID] zeros (left zeroed by moe_final_si); T <= 32 tokens;
// ns = pipeline stages, ng = token groups of 8 per virtual expert: ng 1 with 2-4 stages or ng 2 with 2-3;
// prof: int64 [grid x 8] per-CTA timestamps (bench builds) or empty.
void moe_si(torch::Tensor W13s, torch::Tensor W2s, torch::Tensor g13, torch::Tensor g2, torch::Tensor X,
            torch::Tensor Y, torch::Tensor ids, torch::Tensor lsp, torch::Tensor slot2r, int64_t grid, int64_t pdl,
            int64_t ns, int64_t ng, torch::Tensor prof) {
    TORCH_CHECK(X.size(0) <= SI_MAXCALL && ids.numel() == X.size(0) * 8 && Y.numel() >= ids.numel() * HID,
                "moe_si: up to 32 tokens, 8 ids each, a y row per route");
    TORCH_CHECK((ng == 1 && ns >= 2 && ns <= 4) || (ng == 2 && ns >= 2 && ns <= 3), "moe_si: ng 1 with 2-4 stages, ng 2 with 2-3");
    auto k = ng == 1 ? (ns == 2 ? moe_si_kernel<2, 1> : ns == 3 ? moe_si_kernel<3, 1> : moe_si_kernel<4, 1>)
                     : (ns == 2 ? moe_si_kernel<2, 2> : moe_si_kernel<3, 2>);
    const int smem = (int)ns * (ng == 1 ? si_stage<1>() : si_stage<2>());
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(grid % 2 == 0, "moe_si: CTA pairs need an even grid");
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = moe_cfg((unsigned)grid, NT + 32, smem, attr, pdl != 0);
    attr[cfg.numAttrs].id = cudaLaunchAttributeClusterDimension;   // CTA pairs (2 i, 2 i + 1)
    attr[cfg.numAttrs].val.clusterDim.x = 2;
    attr[cfg.numAttrs].val.clusterDim.y = 1;
    attr[cfg.numAttrs].val.clusterDim.z = 1;
    cfg.numAttrs += 1;
    cudaLaunchKernelEx(&cfg, k, (const unsigned char*)W13s.data_ptr(), (const unsigned char*)W2s.data_ptr(),
                       (const float*)g13.data_ptr<float>(), (const float*)g2.data_ptr<float>(),
                       (const __nv_bfloat16*)X.data_ptr(), Y.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
                       (int)ids.numel(), (const int*)lsp.data_ptr<int>(), slot2r.data_ptr<int>(),
                       prof.numel() ? (unsigned long long*)prof.data_ptr() : (unsigned long long*)nullptr);
}

void moe_final_si(torch::Tensor Y, torch::Tensor slot2r, torch::Tensor topw, torch::Tensor pw1, torch::Tensor out,
                  int64_t pdl) {
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = moe_cfg((unsigned)out.size(0), 1024, 0, attr, pdl != 0);
    cudaLaunchKernelEx(&cfg, moe_final_si_kernel, Y.data_ptr<float>(), (const int*)slot2r.data_ptr<int>(),
                       (const float*)topw.data_ptr<float>(), (const float*)pw1.data_ptr<float>(),
                       (__nv_bfloat16*)out.data_ptr());
}
"""

# Bit positions (sign, e1, e0, m) of the 8 codes in a step word, keyed by (row half, k offset j).
# A word w decodes as o0 = w & M, o1 = rotr(w, 6) & M, o2 = (w << 4) & M (M = 0x81C081C0) and
# o3 = ((w << 6) & 0x80C080C0) | ((w >> 2) & 0x01000100).
_POS = {
    (0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22),
    (1, 0): (21, 14, 13, 12), (1, 1): (5, 30, 29, 28),
    (0, 2): (11, 4, 3, 2), (0, 3): (27, 20, 19, 18),   # raulkr (l4): o2 = (w << 4) & M
    (1, 2): (9, 10, 1, 0), (1, 3): (25, 26, 17, 16),
}
# E4M3 subnormal m * 2^-9 as an E5M3 code (exponent + 9, 3-bit mantissa).
_SUB = (0, 0, 8, 12, 16, 18, 20, 22)


def unpack_codes(w):
    """uint8 [N, K/2] (low nibble = even k) -> uint8 [N, K] codes."""
    return torch.stack((w & 0x0F, w >> 4), dim=-1).flatten(-2)


def fix_scales(codes, sf):
    """Codes [N, K] uint8 and E4M3 block scales [N, K/16] -> (codes, E5M3 scale bytes), with the
    sign of a negative scale moved into its codes and blocks of scale 0 given codes 0."""
    n, k = codes.shape
    u = sf.view(torch.uint8).to(torch.int32)
    if bool(((u & 0x7F) == 0x7F).any()):
        raise ValueError("NaN block scale")
    neg = (u & 0x80) != 0
    mag = u & 0x7F
    zero = mag == 0
    c = codes.view(n, k // 16, 16)
    c = torch.where(neg.unsqueeze(-1), c ^ 8, c)
    c = torch.where(zero.unsqueeze(-1), torch.zeros_like(c), c)
    e, m = mag >> 3, mag & 7
    sub = torch.tensor(_SUB, dtype=torch.int32, device=u.device)[m]
    s = torch.where(e > 0, ((e + 2) << 3) | m, sub)
    return c.view(n, k), s.to(torch.uint8)


def rowmap(n, gate_up):
    """Tile-order row -> original row. gate_up: tile t holds gate rows 8t..8t+7, then up rows."""
    idx = torch.arange(n)
    if not gate_up:
        return idx
    t, i = idx // 16, idx % 16
    return torch.where(i < 8, 8 * t + i, n // 2 + 8 * t + i - 8)


def pack_matrix(w, sf, gate_up):
    """One expert: uint8 [N, K/2] codes and E4M3 [N, K/16] scales (K = 4096) -> uint8 bytes in
    unit order [rowblock][chunk][warp][2304]."""
    codes = unpack_codes(w)
    n, k = codes.shape
    assert k == 4096 and n % 256 == 0
    codes, s = fix_scales(codes, sf)
    rm = rowmap(n, gate_up).to(codes.device)
    c = codes[rm].to(torch.int32)
    s = s[rm]
    rb = n // 256
    # rows: [rb, warp, half, n]; k: [chunk, g, q, step, j]
    c = c.view(rb, 16, 2, 8, 16, 4, 4, 4, 4)
    word = torch.zeros(rb, 16, 8, 16, 4, 4, 4, dtype=torch.int64, device=c.device)
    for (half, j), pos in _POS.items():
        x = c[:, :, half, :, :, :, :, :, j].to(torch.int64)
        for b, p in zip((3, 2, 1, 0), pos):
            word |= ((x >> b) & 1) << p
    # -> [rb, chunk, warp, g, n, q, step]
    word = word.permute(0, 3, 1, 4, 2, 5, 6).contiguous()
    wb = word.to(torch.int32).view(torch.uint8).view(rb, 16, 16, 2048)
    sc = s.view(rb, 16, 2, 8, 16, 4, 4)            # rb, warp, half, n, chunk, g, q
    sc = sc.permute(0, 4, 1, 3, 6, 5, 2).contiguous().view(rb, 16, 16, 256)  # rb, chunk, warp, n, q, g, half
    return torch.cat((wb, sc), dim=-1).contiguous().view(-1)


def pack_experts(w13, sf13, gs13, w2, sf2, gs2):
    """Local experts [E, ...] -> (W13 bytes [E, 18.9 MB], W2 bytes [E, 9.4 MB], gsc13, gsc2)."""
    e = w13.shape[0]
    p13 = torch.stack([pack_matrix(w13[i], sf13[i], True) for i in range(e)])
    p2 = torch.stack([pack_matrix(w2[i], sf2[i], False) for i in range(e)])
    return p13, p2, (gs13.float() * 2.0 ** 62).contiguous(), (gs2.float() * 2.0 ** 62).contiguous()


# ---- split-I weight layout (see moe_splitI.cu) ----
def pack_splitI(p13, p2):
    '''v20-packed experts p13 uint8 [E, 18.87 MB], p2 uint8 [E, 9.44 MB] -> (s13, s2) of the same sizes.'''
    E = p13.shape[0]
    dev = p13.device
    a = p13.view(E, 32, 16, 16, 2304)                              # e, rb, chunk, warp, bytes
    s = torch.arange(64, device=dev).view(64, 1, 1)
    u = torch.arange(8, device=dev).view(1, 8, 1)
    w = torch.arange(16, device=dev).view(1, 1, 16)
    rb, h = s // 2, s % 2
    chunk = 2 * u + (w >> 3)
    warp = 8 * h + (w & 7)
    s13 = a[:, rb.expand(64, 8, 16), chunk.expand(64, 8, 16), warp.expand(64, 8, 16)]   # e, s, u, w, 2304
    b2 = p2.view(E, 16, 16, 16, 2304)                              # e, rb2, chunk, warp, bytes
    codes = b2[..., :2048].reshape(E, 16, 16, 16, 4, 512)         # e, rb2, c, w, g, 512
    # g next to the other indexed dims (advanced indices split by a slice would move to the front)
    scal = b2[..., 2048:].reshape(E, 16, 16, 16, 32, 4, 2).permute(0, 1, 2, 3, 5, 4, 6)  # e, rb2, c, w, g, lane, half
    s = torch.arange(64, device=dev).view(64, 1, 1, 1)
    b = torch.arange(4, device=dev).view(1, 4, 1, 1)
    w = torch.arange(16, device=dev).view(1, 1, 16, 1)
    i = torch.arange(4, device=dev).view(1, 1, 1, 4)
    shape = (64, 4, 16, 4)
    R, C, W, G = (4 * b + i).expand(shape), (s // 4).expand(shape), w.expand(shape), (s % 4).expand(shape)
    cd = codes[:, R, C, W, G]                                      # e, s, b, w, i, 512
    sc = scal[:, R, C, W, G]                                       # e, s, b, w, i, lane, half
    sc = sc.permute(0, 1, 2, 3, 5, 4, 6)                          # e, s, b, w, lane, i, half
    s2 = torch.cat((cd.reshape(E, 64, 4, 16, 2048), sc.reshape(E, 64, 4, 16, 256)), dim=-1)
    return s13.reshape(E, -1).contiguous(), s2.reshape(E, -1).contiguous()


_MOE_DECL = ("void moe_prep(torch::Tensor ids, torch::Tensor lsp, torch::Tensor meta, torch::Tensor v_e, "
             "torch::Tensor v_off, torch::Tensor v_cnt, torch::Tensor r_tok, torch::Tensor slot2r, torch::Tensor W13, "
             "int64_t grid, int64_t pf, torch::Tensor ssq, int64_t cap);\n"
             "void moe_gemmx(int64_t epi, torch::Tensor W, torch::Tensor gsc, torch::Tensor X, torch::Tensor meta, "
             "torch::Tensor v_e, torch::Tensor v_off, torch::Tensor v_cnt, torch::Tensor r_tok, torch::Tensor out, "
             "torch::Tensor accp, torch::Tensor cntp, int64_t lg, int64_t grid, int64_t pdl, torch::Tensor W2pf, "
             "int64_t pf2, int64_t wtab, int64_t wtab2, int64_t ns, torch::Tensor ssq, torch::Tensor pw1, int64_t l2);\n"
             "void moe_gemm(int64_t epi, torch::Tensor W, torch::Tensor gsc, torch::Tensor X, torch::Tensor meta, "
             "torch::Tensor v_e, torch::Tensor v_off, torch::Tensor v_cnt, torch::Tensor r_tok, torch::Tensor out, "
             "torch::Tensor accp, torch::Tensor cntp, int64_t lg, int64_t grid, int64_t pdl, torch::Tensor W2pf, "
             "int64_t pf2, int64_t wtab, int64_t ns, torch::Tensor ssq, torch::Tensor pw1, int64_t xb);\n"
             "void moe_final2(torch::Tensor Y, torch::Tensor slot2r, torch::Tensor topw, torch::Tensor pw1, "
             "torch::Tensor ssq, torch::Tensor out, int64_t lcpt, int64_t pdl);\n"
             "void moe_si(torch::Tensor W13s, torch::Tensor W2s, torch::Tensor g13, torch::Tensor g2, torch::Tensor X, "
             "torch::Tensor Y, torch::Tensor ids, torch::Tensor lsp, torch::Tensor slot2r, int64_t grid, int64_t pdl, "
             "int64_t ns, int64_t ng, torch::Tensor prof);\n"
             "void moe_final_si(torch::Tensor Y, torch::Tensor slot2r, torch::Tensor topw, torch::Tensor pw1, "
             "torch::Tensor out, int64_t pdl);")

LOCAL = 32
MAX_SLOTS = 16384          # tokens * 8 routed slots the workspaces hold
MAX_V = MAX_SLOTS // 32 + LOCAL


def _build():
    from torch.utils.cpp_extension import load_inline
    return load_inline(name="okc_moe_s2i_l5_bx", cpp_sources=_MOE_DECL, cuda_sources=_MOE_CUDA,
                       functions=["moe_prep", "moe_gemm", "moe_gemmx", "moe_final2", "moe_si", "moe_final_si"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def prepare(weights):
    dev = weights["w13"].device
    sl = slice(0, LOCAL)
    w13, w2 = weights["w13"][sl], weights["w2"][sl]
    p13, p2, g13, g2 = pack_experts(w13, weights["w13_sf"][sl], weights["w13_gs"][sl],
                                    w2, weights["w2_sf"][sl], weights["w2_gs"][sl])
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    i32 = dict(dtype=torch.int32, device=dev)
    st = {
        "ext": _build(), "p13": p13, "p2": p2, "g13": g13, "g2": g2, "grid": sms,
        "pw1": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16).float().contiguous(),  # bf16(1 + w) as SGLang
        "meta": torch.zeros(4, **i32), "v_e": torch.zeros(MAX_V, **i32), "v_off": torch.zeros(MAX_V, **i32),
        "v_cnt": torch.zeros(MAX_V, **i32), "r_tok": torch.zeros(MAX_SLOTS, **i32),
        "slot2r": torch.zeros(MAX_SLOTS, **i32),
        "inter": torch.zeros(MAX_SLOTS, 4096, dtype=torch.bfloat16, device=dev),
        "y": torch.zeros(MAX_SLOTS, 4096, dtype=torch.bfloat16, device=dev),
        "accp": torch.zeros(sms * 16 * 1024, dtype=torch.float32, device=dev),   # moe_gemmx: 16 rows x 64 tokens
        "cntp": torch.zeros(sms, **i32),
        "ssq": torch.zeros(MAX_SLOTS, dtype=torch.float32, device=dev),  # per route: sum of (y * (1 + pw))^2
        "pf": 0,
        "pf2": 0,
        "wtab": _pack_wtab(_WTABS[0]),
        "small_ns": 4,   # pipeline stages up to SMALL_T tokens (A/B tested in prepare)
        "lsp": {},
        "raw": weights,
        "xb": 8,     # m35 unit cost: x bytes per token (make_s2x)
        "big64": True,          # more than 32 tokens: cap-64 virtual experts on moe_gemmx (m36)
        "wtab2": 0x16141210,    # moe_gemmx unit cost for 5-8 token groups (m36's in-prepare A/B)
        "fcfg": (),     # split-I by token count: ((t_max, ("si", stages, groups) or None for m35's path), ...)
        "y32": torch.zeros(256 * 4096, dtype=torch.float32, device=dev),   # split-I: a row per route, <= 32 tokens
        "noprof": torch.empty(0, dtype=torch.int64, device=dev),
    }
    st["s13"], st["s2"] = pack_splitI(p13, p2)
    torch.cuda.synchronize()
    try:
        _wt_sweep(st)
    except Exception as e:
        print(f"[wt] {type(e).__name__}: {str(e)[:300]}")
        st["wtab"] = _pack_wtab(_WTABS[0])
    try:
        _stage_ab(st)
    except Exception as e:
        print(f"[stages] {type(e).__name__}: {str(e)[:300]}")
        st["small_ns"] = 4
    try:
        if _si_check(st):
            _si_ab(st)
    except Exception as e:
        print(f"[split-I] {type(e).__name__}: {str(e)[:300]}")
        st["fcfg"] = ()
    return st


SMALL_T = 8


def _stage_ab(st):
    """2 vs 4 pipeline stages at 1 and 8 tokens (graph replays after an L2 flush, two routings
    each): 2 stages land the first data sooner. Kept if 2% faster overall and outputs match."""
    dev = st["p13"].device
    flush = torch.empty(128 << 20, dtype=torch.uint8, device=dev)
    lsp = torch.zeros(1, dtype=torch.int32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(43)
    tot = {2: 0.0, 4: 0.0}
    ok, row = True, []
    for t in (1, 8):
        for _ in range(2):
            x = torch.randn((t, 4096), generator=gen, device=dev).to(torch.bfloat16)
            ids, w = _route_ids(gen, t, dev), torch.full((t, 8), 0.125, device=dev)
            out = torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)
            outs = {}
            for ns in (4, 2):
                us = _graph_us(lambda: _run(st, x, ids, w, lsp, out, ns=ns), flush)
                tot[ns] += us
                outs[ns] = out.float().clone()
                row.append(f"T={t} ns={ns} {us:.1f}")
            ok = ok and float((outs[2] - outs[4]).norm() / outs[4].norm().clamp(min=1e-12)) < 1e-3
    st["small_ns"] = 2 if ok and tot[2] < 0.98 * tot[4] else 4
    print("[stages] " + " | ".join(row) + f" -> {st['small_ns']} stages up to {SMALL_T} tokens" + ("" if ok else " (MISMATCH)"))
    st["cntp"].zero_()
    torch.cuda.synchronize()


_SI_ALL = (("si", 4, 1), ("si", 2, 1), ("si", 3, 1), ("si", 3, 2), ("si", 2, 2))


def _si_check(st):
    """Split-I against m35's path on reference-like routings at 1-32 tokens (one with 20 tokens on one
    expert: several virtual experts; two with exactly 1 and 3 local experts at 1 token: partial last waves),
    every variant (y must come back zeroed): True if all agree."""
    dev = st["p13"].device
    lsp = torch.zeros(1, dtype=torch.int32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(91)
    worst, n = 0.0, 0
    for t, hot in ((1, -1), (1, -3), (1, 0), (2, 0), (3, 0), (5, 0), (8, 0), (8, 0), (16, 0), (32, 0), (32, 20)):
        x = torch.randn((t, 4096), generator=gen, device=dev).to(torch.bfloat16)
        ids, w = _route_ids(gen, t, dev), torch.softmax(torch.rand((t, 8), generator=gen, device=dev), -1)
        if hot < 0:  # exactly -hot local experts (1: 64 tasks, 3: 192 tasks, partial waves on 132 CTAs)
            ids = torch.tensor([list(range(-hot)) + list(range(100, 108 + hot))], dtype=torch.int32, device=dev)
        if hot > 0:  # local expert 3 in the first `hot` tokens' routes (still distinct per token)
            has = (ids[:hot] == 3).any(1)
            ids[:hot, 0] = torch.where(has, ids[:hot, 0], torch.full_like(ids[:hot, 0], 3))
        ref = torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)
        _run(st, x, ids, w, lsp, ref, fused=False)
        for cfg in _SI_ALL:
            got = torch.full((t, 4096), float("nan"), dtype=torch.bfloat16, device=dev)
            _run(st, x, ids, w, lsp, got, fused=cfg)
            err = float((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-12))
            worst = max(worst, err if err == err else float("inf"))
            n += 1
    torch.cuda.synchronize()
    zeroed = float(st["y32"].abs().max()) == 0.0
    ok = worst < 1e-3 and zeroed
    print(f"[split-I] vs m35 path: worst relative L2 {worst:.1e} over {n} runs, y left zeroed: {zeroed} -> "
          f"{'ok' if ok else 'OFF'}", flush=True)
    return ok


def _si_ab(st):
    """m35's path vs split-I per token bucket (1, 2, 4, 8, 16, 32), timed as the judge does: cold L2 before
    every graph replay, paired ratios (6 routings x 16 rounds, the replay order rotated each round), the
    median paired ratio per variant. Unbiased pick: a bucket takes its best split-I variant when that median
    says it is faster, with a 0.25% tie band (it offsets picking the best of 2-3 noisy medians); each choice
    is used for the token counts above the next smaller bucket. Variants: 2 and 4 stages with one token
    group per virtual expert, from 16 tokens also 3 stages with two."""
    dev = st["p13"].device
    flush = torch.empty(128 << 20, dtype=torch.uint8, device=dev)
    lsp = torch.zeros(1, dtype=torch.int32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(57)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    cfgs = []
    for t in (1, 2, 4, 8, 16, 32):
        variants = (("si", 2, 1), ("si", 4, 1)) + ((("si", 3, 2),) if t > 8 else ())
        sides = (False,) + variants
        graphs = []
        for _ in range(6):
            x = torch.randn((t, 4096), generator=gen, device=dev).to(torch.bfloat16)
            ids, w = _route_ids(gen, t, dev), torch.full((t, 8), 0.125, device=dev)
            out = torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)
            row = []
            for c in sides:
                _run(st, x, ids, w, lsp, out, fused=c)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _run(st, x, ids, w, lsp, out, fused=c)
                row.append(g)
            graphs.append((row, x, ids, w, out))
        ratios = {c: [] for c in variants}
        base_us = []
        for r in range(16):
            for row, *_ in graphs:
                ts = [0.0] * len(sides)
                for k in range(len(sides)):
                    j = (k + r) % len(sides)
                    flush.max()
                    e0.record()
                    row[j].replay()
                    e1.record()
                    torch.cuda.synchronize()
                    ts[j] = e0.elapsed_time(e1) * 1000.0
                base_us.append(ts[0])
                for j, c in enumerate(variants, 1):
                    ratios[c].append(ts[0] / ts[j])
        med = {c: sorted(v)[len(v) // 2] for c, v in ratios.items()}
        best = max(variants, key=med.get)
        win = med[best] > 1.0025
        cfgs.append((t, best if win else None))
        del graphs
        print(f"[split-I] T={t} m35 {sorted(base_us)[len(base_us) // 2]:.1f} us, median m35/split-I "
              + " ".join(f"{c[1]}s{c[2]}g {med[c]:.3f}" for c in variants)
              + (f" -> {best[1]}s{best[2]}g" if win else " -> m35"), flush=True)
    st["fcfg"] = tuple(cfgs)
    st["cntp"].zero_()
    torch.cuda.synchronize()


def _route_ids(gen, t, dev):
    """Top-8 routing like the reference's normal case, rotated so experts 0-31 are the busiest GPU's."""
    scores = torch.rand((t, 256), generator=gen, device=dev)
    z = torch.randn((256,), generator=gen, device=dev)
    u = torch.rand((256,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    ids = scores.topk(8, dim=-1).indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    return ((ids - 32 * pairs.argmax()) % 256).to(torch.int32)


# Unit cost by token groups (1-4) of the unit's virtual expert, for the stream-K split.
_WTABS = ((8, 8, 8, 8), (8, 10, 12, 14), (8, 12, 16, 20), (8, 14, 20, 26), (8, 16, 24, 32), (8, 18, 28, 38))


def _pack_wtab(w):
    return w[0] | (w[1] << 8) | (w[2] << 16) | (w[3] << 24)


def _graph_us(f, flush, reps=7):
    f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        flush.max()
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    return sorted(ts)[len(ts) // 2]


def _wt_sweep(st):
    """Graph replays after an L2 flush on reference-like routings for each unit-cost table; keep
    the fastest whose output matches the uniform split's."""
    dev = st["p13"].device
    flush = torch.empty(128 << 20, dtype=torch.uint8, device=dev)
    lsp = torch.zeros(1, dtype=torch.int32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(29)
    cases = []
    for t in (32, 128, 256, 256):
        x = torch.randn((t, 4096), generator=gen, device=dev).to(torch.bfloat16)
        ids = _route_ids(gen, t, dev)
        w = torch.full((t, 8), 0.125, device=dev)
        cases.append((t, x, ids, w, torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)))
    info = []
    for t, x, ids, w, out in cases:
        c = torch.bincount(ids[ids < 32].long(), minlength=32)
        info.append(f"T={t}: {int(c.sum())} routes, {int((c > 0).sum())} experts, max {int(c.max())}")
    print("[wt] cases " + " | ".join(info))
    ref = None
    results = {}
    for wt in _WTABS:
        p = _pack_wtab(wt)
        row, total = [], 0.0
        for t, x, ids, w, out in cases:
            us = _graph_us(lambda: _run(st, x, ids, w, lsp, out, wtab=p), flush)
            total += us / {32: 160.0, 128: 320.0, 256: 380.0}[t]
            row.append(f"T={t} {us:6.1f}us")
        o = cases[-1][4].float()
        if ref is None:
            ref = o.clone()
        err = float((o - ref).norm() / ref.norm().clamp(min=1e-12))
        if err < 1e-3:
            results[p] = total
        print(f"[wt] {wt}: " + " | ".join(row) + f" | vs uniform {err:.1e}")
    st["wtab"] = min(results, key=results.get)
    print(f"[wt] using {hex(st['wtab'])}")
    st["cntp"].zero_()
    torch.cuda.synchronize()
    return cases


def _torch_experts(data, weights):
    """Plain PyTorch, for configurations the packed bank doesn't cover."""
    cfg = data["config"]
    x = data["hidden_states"]
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
        g = (data["topk_weights"] * (ids == e)).sum(-1)
        w13 = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).to(torch.bfloat16)
        h = x @ w13.T
        inter = torch.nn.functional.silu(h[:, :cfg["d_expert"]]) * h[:, cfg["d_expert"]:]
        w2 = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).to(torch.bfloat16)
        y = (inter @ w2.T).float() * (1.0 + weights["post_norm_w"].float())
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out += g[:, None] * y
    return out.to(torch.bfloat16)


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    t = x.shape[0]
    if cfg["local_start"] != 0 or cfg["local_count"] != LOCAL or t * 8 > MAX_SLOTS:
        return _torch_experts(data, state["raw"])
    ls = cfg["local_start"]
    if ls not in state["lsp"]:
        state["lsp"][ls] = torch.tensor([ls], dtype=torch.int32, device=x.device)
    ids = data["topk_ids"].to(torch.int32).contiguous()
    topw = data["topk_weights"].to(torch.float32).contiguous()
    _run(state, x, ids, topw, state["lsp"][ls], out := torch.empty((t, 4096), dtype=torch.bfloat16, device=x.device))
    return out


def _run(st, x, ids, topw, lsp, out, wtab=None, ns=None, fused=None, p1=None):
    ext = st["ext"]
    t = x.shape[0]
    if fused is None:  # split-I ("si", stages, token groups) as the prepare A/B chose for this many tokens, or None
        fused = next((c[1] for c in st["fcfg"] if t <= c[0]), None)
    if fused:
        ext.moe_si(st["s13"], st["s2"], st["g13"], st["g2"], x, st["y32"], ids, lsp, st["slot2r"], st["grid"], 1,
                   fused[1], fused[2], st["noprof"] if p1 is None else p1)
        ext.moe_final_si(st["y32"], st["slot2r"], topw, st["pw1"], out, 1)
        return
    wtab = st["wtab"] if wtab is None else wtab
    if ns is None:
        ns = st["small_ns"] if t <= SMALL_T else 4
    ssq = st["ssq"]
    meta, v_e, v_off, v_cnt, r_tok, slot2r = (st[k] for k in ("meta", "v_e", "v_off", "v_cnt", "r_tok", "slot2r"))
    if t > 32 and "bigcfg" in st:   # raulkr (bx): the big-token path chosen in prepare for this token count
        st["khmin"], st["bigcap"], st["gl2"], st["big64"] = st["bigcfg"][128 if t <= 192 else 256]
    if st["big64"] and t > 32:   # m36: cap-64 virtual experts, moe_gemmx (3 stages of 64 x rows)
        ext.moe_prep(ids, lsp, meta, v_e, v_off, v_cnt, r_tok, slot2r, st["p13"], st["grid"], st["pf"], ssq,
                     st.get("bigcap", 64))
        kh = st.get("khmin", 9) << 8
        ext.moe_gemmx(1, st["p13"], st["g13"], x, meta, v_e, v_off, v_cnt, r_tok, st["inter"],
                      st["accp"], st["cntp"], 9 | kh, st["grid"], 1, st["p2"], st["pf2"], wtab, st["wtab2"], ns, ssq, st["pw1"],
                      st.get("gl2", 8))
        ext.moe_gemmx(2, st["p2"], st["g2"], st["inter"], meta, v_e, v_off, v_cnt, r_tok, st["y"],
                      st["accp"], st["cntp"], 8 | kh, st["grid"], 1, st["p2"], 0, wtab, st["wtab2"], ns, ssq, st["pw1"],
                      st.get("gl2", 8))
        ext.moe_final2(st["y"], slot2r, topw, st["pw1"], ssq, out, 0, 1)
        return
    ext.moe_prep(ids, lsp, meta, v_e, v_off, v_cnt, r_tok, slot2r, st["p13"], st["grid"], st["pf"], ssq, 32)
    ext.moe_gemm(1, st["p13"], st["g13"], x, meta, v_e, v_off, v_cnt, r_tok, st["inter"],
                 st["accp"], st["cntp"], 9, st["grid"], 1, st["p2"], st["pf2"], wtab, ns, ssq, st["pw1"], st["xb"])
    ext.moe_gemm(2, st["p2"], st["g2"], st["inter"], meta, v_e, v_off, v_cnt, r_tok, st["y"],
                 st["accp"], st["cntp"], 8, st["grid"], 1, st["p2"], 0, wtab, ns, ssq, st["pw1"], st["xb"])
    # 4 CTAs of 128 threads per token up to 32 tokens, one of 512 above (in-prepare A/B, check e7242b30).
    ext.moe_final2(st["y"], slot2r, topw, st["pw1"], ssq, out, 2 if t <= 32 else 0, 1)



# ==== raulkr (bx): the big-token path per token count, chosen by timing decode-like and reference-like routings ====
def _bx_soft_ids(seed, t, routes, experts, dev):
    """[t, 8] ids with `routes` routes on local experts 0..experts-1 (lognormal loads), the rest on 32..255."""
    g = torch.Generator().manual_seed(seed)
    w = torch.exp(0.6 * torch.randn(experts, generator=g))
    cnt = torch.clamp(torch.floor(w / w.sum() * routes).long(), 1, t)
    while int(cnt.sum()) < routes:
        cnt[int(torch.argmin(cnt))] += 1
    while int(cnt.sum()) > routes:
        cnt[int(torch.argmax(cnt))] -= 1
    ids = torch.full((t, 8), -1, dtype=torch.long)
    fill = torch.zeros(t, dtype=torch.long)
    for e in range(experts):
        order = torch.argsort(fill * 4096 + torch.randint(0, 4096, (t,), generator=g))
        toks = order[:int(cnt[e])]
        ids[toks, fill[toks]] = e
        fill[toks] += 1
    for tok in range(t):
        k = int(fill[tok])
        if k < 8:
            ids[tok, k:] = torch.randperm(224, generator=g)[:8 - k] + 32
    return ids.to(torch.int32).to(dev)


_BX_CANDS = ((9, 64, 8, True), (9, 32, 5, True), (9, 32, 8, False), (9, 64, 1, True), (2, 64, 8, True))


def _bx_tune(st):
    import math
    dev = st["p13"].device
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    flush.random_(0, 255)
    lsp = torch.zeros(1, dtype=torch.int32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(5)
    cases = [(128, _bx_soft_ids(11, 128, 213, 20, dev)), (256, _bx_soft_ids(12, 256, 448, 21, dev)),
             (128, _route_ids(gen, 128, dev)), (256, _route_ids(gen, 256, dev))]
    logs = {(t, k): 0.0 for t in (128, 256) for k in _BX_CANDS}
    bad = set()
    row = []
    st.pop("bigcfg", None)
    for t, ids in cases:
        x = torch.randn((t, 4096), generator=gen, device=dev).to(torch.bfloat16)
        w = torch.full((t, 8), 0.125, device=dev)
        out = torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)
        ref, times = None, {}
        for k in _BX_CANDS:
            st["khmin"], st["bigcap"], st["gl2"], st["big64"] = k
            _run(st, x, ids, w, lsp, out)
            torch.cuda.synchronize()
            if ref is None:
                ref = out.float().clone()
            elif float((out.float() - ref).norm() / ref.norm().clamp(min=1e-20)) > 2e-3:
                bad.add(k)
            times[k] = _graph_us(lambda: _run(st, x, ids, w, lsp, out), flush, reps=9)
        for k in _BX_CANDS:
            logs[(t, k)] += math.log(times[k] / times[_BX_CANDS[0]])
        row.append(f"T={t} " + " ".join(f"{k[0]}/{k[1]}/{k[2]}/{int(k[3])}:{times[k]:.1f}" for k in _BX_CANDS))
    cfg = {}
    for t in (128, 256):
        ok = [k for k in _BX_CANDS if k not in bad]
        cfg[t] = min(ok, key=lambda k: logs[(t, k)])
    st["bigcfg"] = cfg
    print("[bx] " + " | ".join(row) + f" | mismatched {sorted(bad)} -> {cfg}", flush=True)


_bx_prepare_orig = prepare


def prepare(weights):
    st = _bx_prepare_orig(weights)
    try:
        _bx_tune(st)
    except Exception as e:
        st["bigcfg"] = {128: _BX_CANDS[0], 256: _BX_CANDS[0]}
        print(f"[bx] {type(e).__name__}: {' '.join(str(e).split())[:300]}", flush=True)
    st["cntp"].zero_()
    torch.cuda.synchronize()
    return st
