// SPDX-License-Identifier: Apache-2.0
// Muse Spark's gated attention for a speculative verify block (8 rows a request) on Hopper, one
// kernel a layer: q and k RMS norms, RoPE, the block's E4M3 cache writes, attention over the paged
// E4M3 cache (page size 1), rmsnorm(O) * sigmoid(gate). A CTA serves a KV head pair of a request
// over a split of its keys. The mma.sync kernels keep q and P in f16; the wgmma kernel (full layers
// of many requests) uses FA3's arithmetic.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <type_traits>

namespace {

namespace cg = cooperative_groups;

constexpr int kD = 64, kTile = 64, kStages = 4, kAhead = kStages - 1, kIdxAhead = kAhead, kIdxSlots = 8,
              kRow = 2 * kD, kStage = 2 * kTile * kRow, kPart = kD + 4, kBlock = 8;
// (request, token)s of a KV head pair at most for one token's tile groups.
constexpr int kGroupUnits = 8;
constexpr float kLog2e = 1.4426950408889634f;
constexpr uint32_t kOnes = 0x3C003C00u;  // two f16 1.0s

struct VerifyAttnParams {
    const __nv_bfloat16* qkv;   // [B * 8, (2 hq + 2 hkv) * 64]: q | k | v | gate
    const int* cache_seqlens;   // [B] keys including the block's 8
    const int* page_table;      // [B, pt_stride] token slots, max_keys valid
    const int64_t* cache_loc;   // [B * 8] slots of the block's rows
    uint8_t* k_cache;           // [slots, hkv, 64] E4M3
    uint8_t* v_cache;
    const float* cos_sin;       // [positions, 64] cos | sin, or null
    float* ws;
    int* counter;
    __nv_bfloat16* out;         // [B * 8, hq * 64]
    int64_t pt_stride;
    int max_keys;
    int window;                 // 0: every key; else a key k is visible from position p iff p - window < k <= p
    int kps;                    // keys a split, or 0: ceil(keys / subs) for each request
    int subs;
    int hq, hkv;
    float q_mult;               // softmax scale * log2(e)
    float eps;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}

__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t movmatrix_t(uint32_t x) {
    uint32_t r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

// Chunk c (16 bytes) of a tile's row r sits at chunk c ^ swz(r): K's and V's fragment loads,
// rows 2 q and 2 q + 1 or rows of one parity 2 apart, fall in distinct banks.
__device__ __forceinline__ int swz(int r) { return (r & 6) ^ ((r & 1) << 2); }

// E4M3 bytes 0-1 (lo) or 2-3 (hi) of x as an f16x2.
__device__ __forceinline__ uint32_t h2_lo(uint32_t x) {
    uint32_t r;
    asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n}" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ uint32_t h2_hi(uint32_t x) {
    uint32_t r;
    asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, hi;\n}" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ float ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// exp2(x * ks + ox), exp2(y * ks + oy) rounded to an f16x2, x's the low half.
__device__ __forceinline__ uint32_t exp2_h2(float x, float y, float ks, float ox, float oy) {
    const float a = ex2(fmaf(x, ks, ox)), c = ex2(fmaf(y, ks, oy));
    uint32_t h;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(c), "f"(a));
    return h;
}

__device__ __forceinline__ float2 f2_of(uint32_t h) { return __half22float2(*reinterpret_cast<const __half2*>(&h)); }

// Two keys' V bytes (dims d .. d + 7 each) as B fragments: out[i] = f16x2 (a's dim d + i, b's).
__device__ __forceinline__ void v_frag(uint2 a, uint2 b, uint32_t* out) {
    const uint32_t p0 = __byte_perm(a.x, b.x, 0x5140), p1 = __byte_perm(a.x, b.x, 0x7362);
    const uint32_t p2 = __byte_perm(a.y, b.y, 0x5140), p3 = __byte_perm(a.y, b.y, 0x7362);
    out[0] = h2_lo(p0), out[1] = h2_hi(p0), out[2] = h2_lo(p1), out[3] = h2_hi(p1);
    out[4] = h2_lo(p2), out[5] = h2_hi(p2), out[6] = h2_lo(p3), out[7] = h2_hi(p3);
}

__device__ __forceinline__ float sigmoid(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }

__device__ __forceinline__ float rsq(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
    return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3) |
           (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3) << 16;
}

__device__ __forceinline__ void bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ int cluster_id() {
    int r;
    asm("mov.u32 %0, %%clusterid.x;" : "=r"(r));
    return r;
}

__device__ __forceinline__ int cluster_count() {
    int r;
    asm("mov.u32 %0, %%nclusterid.x;" : "=r"(r));
    return r;
}

__device__ __forceinline__ void gpu_fence() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

// A CTA's arrival on its merge's counter of n, whether it is the last: thread 0's release covers
// the CTA's partials, the last one's acquire the others'; the last resets the counter.
__device__ __forceinline__ bool merge_count(int* cnt, int n) {
    __syncthreads();
    int last = 0;
    if (threadIdx.x == 0) {
        gpu_fence();
        last = atomicAdd(cnt, 1) == n - 1;
        if (last) *cnt = 0, gpu_fence();
    }
    return __syncthreads_or(last);
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, int parity) {
    asm volatile("{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra WAIT;\n}" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void mbar_expect(uint64_t* bar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

// Two floats into another CTA's shared memory (mapa addresses), counted in its mbarrier's bytes.
__device__ __forceinline__ void st_async2(uint32_t addr, float a, float b, uint32_t bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                 :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}

template <int L, int WP>
__host__ __device__ constexpr int threads() { return L == 1 && WP < 2 ? 128 : 256; }

// Grid (splits, KV head pairs, units); rows r = head of the pair * 8 L + token * 8 + query head.
// L = 1: a block token a unit, as its own decode step (WP: tiles by warp, 2 in tile groups); L = 8:
// a request a unit (HV splits a CTA). Only qkv comes from the grid before (PDL).
template <int L, int WP, int HV, bool PDL>
__global__ void __launch_bounds__(threads<L, WP>() * HV, L == 1 && WP < 2 ? 3 : 2 / HV)
    verify_attn_kernel(const __grid_constant__ VerifyAttnParams prm) {
    static_assert((L == 1 && WP > 0 && HV == 1) || (L == 8 && WP == 0), "shapes this kernel takes");
    constexpr int NB = kBlock;
    constexpr int T = threads<L, WP>(), W = T / 32, R = 16 * L, TT = T * HV, WM = W * HV;
    // The queries' pass: QT threads a row (16 dims a thread for eight tokens, 4 for one).
    constexpr int QROWS = R + 4 * NB, QT = L > 1 ? 4 : 16, QPASS = (QROWS + TT / QT - 1) / (TT / QT);
    constexpr int HALF = kStages * kStage + kIdxSlots * kTile * 4;  // a half's ring and page entries
    const __nv_bfloat16* __restrict__ qkv = prm.qkv;
    const int* __restrict__ page_table = prm.page_table;
    uint8_t* __restrict__ k_cache = prm.k_cache;
    uint8_t* __restrict__ v_cache = prm.v_cache;
    const float* __restrict__ cos_sin = prm.cos_sin;
    __nv_bfloat16* __restrict__ out = prm.out;
    const int window = prm.window, hq = prm.hq, hkv = prm.hkv;
    const int64_t pts = prm.pt_stride;
    const float qk = prm.q_mult, eps = prm.eps;
    extern __shared__ __align__(128) uint8_t smem[];
    const int half = HV > 1 ? threadIdx.x / T : 0, tid = threadIdx.x % T;
    uint8_t* ring = smem + half * HALF;                               // kStages x (K, V) [kTile][kRow]
    int* sidx = reinterpret_cast<int*>(ring + kStages * kStage);     // kIdxSlots x [kTile] page entries
    __half* sq = reinterpret_cast<__half*>(smem + HV * HALF);         // [R][kD] normalized queries
    uint8_t* snew = reinterpret_cast<uint8_t*>(sq + R * kD);         // [K, V][head][token][kD] E4M3
    float2* srope = reinterpret_cast<float2*>(snew + 4 * NB * kD);    // [token][32] (cos, sin)
    float* part = reinterpret_cast<float*>(smem);                     // after the keys: [NP][R][kPart]
    // L = 1: the cluster's partials of rows rank + C i, pushed by st.async, counted in recv_bar.
    constexpr bool push = L == 1;
    float* recv = reinterpret_cast<float*>(srope + 32 * NB);
    __shared__ uint64_t recv_bar;
    constexpr int trigger_after_tiles = PDL;

    cg::cluster_group cluster = cg::this_cluster();
    if constexpr (push) {
        if (threadIdx.x == 0) {
            const int r = cluster.block_rank(), c = cluster.num_blocks(), lc = __ffs(c) - 1;  // c a power of two
            mbar_init(&recv_bar, 1);
            mbar_expect(&recv_bar, ((R - r + c - 1) >> lc << lc) * (kD + 2) * 4);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        // Waited for before the first push: every CTA's recv_bar is set by then.
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
    const int split = blockIdx.x, hp = blockIdx.y, bv = blockIdx.z, pairs = gridDim.y, sub = split * HV + half;
    const int b = bv / (NB / L), j0 = bv % (NB / L) * L;
    const int warp = tid / 32, lane = threadIdx.x % 32, gid = lane / 4, tig = lane % 4, wm = threadIdx.x / 32;
    const int stride = (2 * hq + 2 * hkv) * kD, qr = threadIdx.x / QT, qdim = kD / QT * (threadIdx.x % QT);

    constexpr int QW = kD / QT / 2;  // bf16 pairs a thread
    uint32_t raw[QPASS][QW];
    auto load_q = [&]() {
#pragma unroll
        for (int p = 0; p < QPASS; ++p) {
            const int rho = qr + TT / QT * p;
            int j, col;
            if (rho < R) j = j0 + rho % (8 * L) / 8, col = ((2 * hp + rho / (8 * L)) * 8 + rho % 8) * kD;
            else if (rho < R + 2 * NB) j = (rho - R) % NB, col = (hq + 2 * hp + (rho - R) / NB) * kD;
            else j = (rho - R) % NB, col = (hq + hkv + 2 * hp + (rho - R - 2 * NB) / NB) * kD;
            const __nv_bfloat16* src = qkv + (int64_t)(b * NB + j) * stride + col + qdim;
            if constexpr (QW == 8) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const uint4 v = rho < QROWS ? reinterpret_cast<const uint4*>(src)[k] : make_uint4(0, 0, 0, 0);
                    raw[p][4 * k] = v.x, raw[p][4 * k + 1] = v.y, raw[p][4 * k + 2] = v.z, raw[p][4 * k + 3] = v.w;
                }
            } else {
                const uint2 v = rho < QROWS ? *reinterpret_cast<const uint2*>(src) : make_uint2(0, 0);
                raw[p][0] = v.x, raw[p][1] = v.y;
            }
        }
    };
    // The gate's logits of the pair's heads, read at the very end: into L2 meanwhile.
    static_assert(16 * L <= TT, "a line a thread");
    auto gate_l2 = [&]() {
        const int i = threadIdx.x;
        if (i < 16 * L)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + (int64_t)(b * NB + j0 + i / 16) * stride +
                                                          (hq + 2 * hkv + 16 * hp) * kD + 64 * (i % 16)));
    };
    if constexpr (!PDL) {
        load_q();
        gate_l2();
    }
    // L = 1: warp w brings and reads keys 16 (w % 4) .. + 15 of its tiles itself, no CTA barrier.
    constexpr bool wp = L == 1, groups = wp && WP == 2;
    constexpr int TG = groups ? W / 4 : 1, NI = groups ? kIdxSlots : kAhead + kIdxAhead;  // NI: tiles' first entries
    const int wq = wp ? warp % 4 : warp, tg = groups ? warp / 4 : 0;
    const int ir = wp ? 16 * wq + lane : tid;
    const bool ib = wp ? lane < 16 : tid < kTile;
    const int* __restrict__ pt_row = page_table + (int64_t)b * pts;
    // The new tokens' cache rows, for the one CTA that writes them.
    const int64_t new_loc = tid < 16 * L ? prm.cache_loc[b * NB + j0 + tid / 4 % L] : 0;

    const int seq = max(prm.cache_seqlens[b] - NB, 0);
    // Keys [first, last): the window of the first query here (at seq + j0), through the last.
    const int first = window ? max(0, seq + j0 - window + 1) : 0, last = seq + j0 + L;
    const int kps = prm.kps ? prm.kps : max(kTile, (last - first + prm.subs - 1) / prm.subs);
    const int lo = first + sub * kps, hi = min(last, lo + kps);
    const int n_tiles = hi > lo ? (hi - lo + kTile - 1) / kTile : 0;
    const int cached = min(hi, seq), idx_end = min(cached, prm.max_keys);
    for (int k = tg; k < NI; k += TG) {
        const int pos = lo + k * kTile + ir;
        if (ib && pos < idx_end) cp4(sidx + (k % kIdxSlots) * kTile + ir, pt_row + pos);
    }
    cp_commit();
    auto load_idx = [&](int k) {
        const int pos = lo + k * kTile + ir;
        if (ib && pos < idx_end) cp4(sidx + (k % kIdxSlots) * kTile + ir, pt_row + pos);
    };
    const int chunk = tid % 8, row0 = wp ? 16 * wq + lane / 8 : tid / 8, rstep = wp ? 4 : T / 8;
    auto load_kv = [&](int k) {
        uint8_t* st = ring + (k % kStages) * kStage;
        const int* ix = sidx + (k % kIdxSlots) * kTile;
#pragma unroll
        for (int i = 0; i < (wp ? 4 : kTile * 8 / T); ++i) {
            const int r = row0 + rstep * i, pos = lo + k * kTile + r;
            const bool ok = pos < idx_end;
            const int64_t off = ((ok ? (int64_t)ix[r] : 0) * hkv + 2 * hp) * kD + 16 * chunk;
            const int dst = r * kRow + 16 * (chunk ^ swz(r));
            cp16(st + dst, k_cache + off, ok);
            cp16(st + kTile * kRow + dst, v_cache + off, ok);
        }
    };
    // The block's new keys and values count where this split has them.
    const bool fresh = lo < last && hi > seq;
    const int n_rows = fresh || HV > 1 ? QROWS : R;  // the halves share the queries' threads
    if (cos_sin)
        for (int i = threadIdx.x; i < 32 * NB; i += TT) {
            const float* cs = cos_sin + (int64_t)(seq + i / 32) * kD + i % 32;
            srope[i] = make_float2(cs[0], cs[kD / 2]);
        }
    cp_wait<0>();
    __syncthreads();
    // A warp's tiles in flight from the start (by warp, its group's).
    constexpr int DA = groups ? kStages / TG : kAhead;
    for (int i = 0; i < DA; ++i) {
        if (tg + TG * i < n_tiles) load_kv(tg + TG * i);
        cp_commit();
    }
    if constexpr (PDL) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        load_q();
        gate_l2();
    }
    auto h2 = [](float a, float c) {
        const __half2 h = __floats2half2_rn(a, c);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
#pragma unroll
    for (int p = 0; p < QPASS; ++p) {
        const int rho = qr + TT / QT * p;
        float x[2 * QW];
#pragma unroll
        for (int i = 0; i < QW; ++i) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[p][i]));
            x[2 * i] = f.x, x[2 * i + 1] = f.y;
        }
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 2 * QW; ++i) ss += x[i] * x[i];
        for (int o = QT / 2; o >= 1; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
        if (rho >= n_rows) continue;
        const int j = rho < R ? j0 + rho % (8 * L) / 8 : (rho - R) % NB;
        if (rho < R + 2 * NB) {
            const float inv = rsq(ss / kD + eps);
#pragma unroll
            for (int i = 0; i < 2 * QW; ++i) x[i] *= inv;
            if (cos_sin) {
                // (cos, sin) of the thread's pairs 2 i and 2 i + 1
                const float4* cs = reinterpret_cast<const float4*>(srope + j * 32 + qdim / 2);
#pragma unroll
                for (int i = 0; i < QW / 2; ++i) {
                    const float4 c = cs[i];
                    float e = x[4 * i], od = x[4 * i + 1];
                    x[4 * i] = e * c.x - od * c.y, x[4 * i + 1] = e * c.y + od * c.x;
                    e = x[4 * i + 2], od = x[4 * i + 3];
                    x[4 * i + 2] = e * c.z - od * c.w, x[4 * i + 3] = e * c.w + od * c.z;
                }
            }
        }
        if (rho >= R) {
            uint32_t w[QW / 2];
#pragma unroll
            for (int i = 0; i < QW / 2; ++i) w[i] = fp8x4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
            if constexpr (QW == 8) *reinterpret_cast<uint4*>(snew + (rho - R) * kD + qdim) = make_uint4(w[0], w[1], w[2], w[3]);
            else *reinterpret_cast<uint32_t*>(snew + (rho - R) * kD + qdim) = w[0];
        } else {
            uint32_t w[QW];
#pragma unroll
            for (int i = 0; i < QW; ++i) w[i] = h2(x[2 * i], x[2 * i + 1]);
            if constexpr (QW == 8) {
                uint4* dst = reinterpret_cast<uint4*>(sq + rho * kD + qdim);
                dst[0] = make_uint4(w[0], w[1], w[2], w[3]), dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
            } else {
                *reinterpret_cast<uint2*>(sq + rho * kD + qdim) = make_uint2(w[0], w[1]);
            }
        }
    }
    __syncthreads();
    // Slot 0 holds graph padding rows: skipped, as store_cache does.
    if (fresh && lo <= seq && tid < 16 * L && new_loc != 0) {
        const int r = tid / 4, c = tid % 4, kv = r / (2 * L), h = r / L % 2, j = j0 + r % L;
        *reinterpret_cast<uint4*>((kv ? v_cache : k_cache) + (new_loc * hkv + 2 * hp + h) * kD + 16 * c) =
            *reinterpret_cast<const uint4*>(snew + ((2 * kv + h) * NB + j) * kD + 16 * c);
    }

    // q fragments: L = 1 B of query head gid, L = 8 A of rows 16 (w % 4) + gid, + 8 of head w / 4.
    const int h8 = warp / 4, mt = warp % 4;
    uint32_t qf[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = L == 1 ? i * 8 + gid : h8 * 64 + 16 * mt + gid + 8 * i;
        *reinterpret_cast<uint4*>(qf[i]) = *reinterpret_cast<const uint4*>(sq + r * kD + 16 * tig);
        *reinterpret_cast<uint4*>(qf[i] + 4) = *reinterpret_cast<const uint4*>(sq + r * kD + 16 * tig + 8);
    }

    // L = 1: O^T [head][m-tile][4]; L = 8: O [n-tile][4], n-tile 8 l (PV against ones).
    constexpr int NO = L == 1 ? 32 : 36;
    float o[NO];
    float m_run[4];
    [[maybe_unused]] float l_run[4];
#pragma unroll
    for (int i = 0; i < NO; ++i) o[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m_run[i] = -INFINITY, l_run[i] = 0.f;

    // The tiles' barriers: a half's, or by warp the warp's (its own keys, brought and patched).
    auto tile_sync = [&]() {
        if constexpr (wp) __syncwarp();
        else bar_sync(1 + half, T);
    };
    const int PR = wp ? 16 : kTile, PT = wp ? 32 : T;  // rows from pr0 patched by PT threads
    const int pr0 = wp ? 16 * wq : 0, pt = wp ? lane : tid;
    for (int t = tg; t < n_tiles; t += TG) {
        cp_wait<DA - 1>();
        tile_sync();
        if constexpr (!groups) {
            if (t + kAhead < n_tiles) load_kv(t + kAhead);
            if (t + kAhead + kIdxAhead < n_tiles) load_idx(t + kAhead + kIdxAhead);
            cp_commit();
        }
        uint8_t* st = ring + (t % kStages) * kStage;
        const int base = lo + t * kTile;
        if (base + kTile > seq && base < last) {
            for (int i = pt; i < 2 * PR * 8; i += PT) {
                const int kv = i / (PR * 8), r = pr0 + i / 8 % PR, c = i % 8, pos = base + r;
                if (pos >= seq && pos < hi)
                    *reinterpret_cast<uint4*>(st + kv * kTile * kRow + r * kRow + 16 * (c ^ swz(r))) =
                        *reinterpret_cast<const uint4*>(snew + ((2 * kv + c / 4) * NB + pos - seq) * kD + 16 * (c % 4));
            }
            tile_sync();
        }
        const uint8_t* vt = st + kTile * kRow;

        if constexpr (L == 1) {
            // Keys 16 (w % 4) + gid and + 8 (rows of S^T), query heads 2 tig and + 1 (columns).
            const int k0 = 16 * wq + gid;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 ka = *reinterpret_cast<const uint4*>(st + k0 * kRow + 16 * ((4 * h + tig) ^ swz(k0)));
                const uint4 kb = *reinterpret_cast<const uint4*>(st + (k0 + 8) * kRow + 16 * ((4 * h + tig) ^ swz(k0 + 8)));
                const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
                float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t a[4] = {h2_lo(wa[ks]), h2_lo(wb[ks]), h2_hi(wa[ks]), h2_hi(wb[ks])};
                    mma(s, a, qf[h][2 * ks], qf[h][2 * ks + 1]);
                }
                if (base + k0 >= hi) s[0] = s[1] = -INFINITY;
                if (base + k0 + 8 >= hi) s[2] = s[3] = -INFINITY;
                float mx[2] = {fmaxf(s[0], s[2]), fmaxf(s[1], s[3])}, off[2], alpha[2];
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    for (int x = 4; x <= 16; x <<= 1) mx[c] = fmaxf(mx[c], __shfl_xor_sync(~0u, mx[c], x));
                    const float m_new = fmaxf(m_run[2 * h + c], mx[c] * qk);
                    alpha[c] = m_new == -INFINITY ? 1.f : ex2(m_run[2 * h + c] - m_new);
                    m_run[2 * h + c] = m_new;
                    l_run[2 * h + c] *= alpha[c];
                    off[c] = m_new == -INFINITY ? 0.f : -m_new;
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float* om = o + 16 * h + 4 * m;
                    om[0] *= alpha[0], om[1] *= alpha[1], om[2] *= alpha[0], om[3] *= alpha[1];
                }
                const uint32_t p0 = exp2_h2(s[0], s[1], qk, off[0], off[1]);
                const uint32_t p1 = exp2_h2(s[2], s[3], qk, off[0], off[1]);
                const float2 f0 = f2_of(p0), f1 = f2_of(p1);
                l_run[2 * h] += f0.x + f1.x, l_run[2 * h + 1] += f0.y + f1.y;
                const uint32_t b0 = movmatrix_t(p0), b1 = movmatrix_t(p1);
                // V^T's A fragments: keys 16 (w % 4) + 2 tig + (0, 1, 8, 9), dims 8 gid .. + 7 of head h.
                uint2 v[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int key = 16 * wq + 2 * tig + (e & 1) + 8 * (e >> 1);
                    v[e] = *reinterpret_cast<const uint2*>(vt + key * kRow + 16 * ((4 * h + gid / 2) ^ swz(key)) +
                                                           8 * (gid % 2));
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint32_t sel = m & 1 ? 0x7362 : 0x5140;
                    const uint32_t w01 = __byte_perm(m < 2 ? v[0].x : v[0].y, m < 2 ? v[1].x : v[1].y, sel);
                    const uint32_t w23 = __byte_perm(m < 2 ? v[2].x : v[2].y, m < 2 ? v[3].x : v[3].y, sel);
                    const uint32_t a[4] = {h2_lo(w01), h2_hi(w01), h2_lo(w23), h2_hi(w23)};
                    float(&om)[4] = *reinterpret_cast<float(*)[4]>(o + 16 * h + 4 * m);
                    mma(om, a, b0, b1);
                }
            }
        } else {
            // S for the warp's 16 rows and the tile's 64 keys: n-tile nt, keys 8 nt + (gid, 2 tig + e).
            float s[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int key = 8 * nt + gid;
                const uint4 kw = *reinterpret_cast<const uint4*>(st + key * kRow + 16 * ((4 * h8 + tig) ^ swz(key)));
                const uint32_t kb[4] = {kw.x, kw.y, kw.z, kw.w};
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t a[4] = {qf[0][2 * ks], qf[1][2 * ks], qf[0][2 * ks + 1], qf[1][2 * ks + 1]};
                    mma(s[nt], a, h2_lo(kb[ks]), h2_hi(kb[ks]));
                }
            }
            // The rows' maxima; keys hidden from a row (past hi, after it, out of its window) only on edge tiles.
            float off[2], mxs[2];
            auto row_max = [&](auto edge) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int p = seq + 2 * mt + hh;
                    float mx = -INFINITY;
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            float& v = s[nt][2 * hh + e];
                            const int pos = base + 8 * nt + 2 * tig + e;
                            if constexpr (decltype(edge)::value)
                                v = pos < hi && pos <= p && (!window || pos > p - window) ? v : -INFINITY;
                            mx = fmaxf(mx, v);
                        }
                    mxs[hh] = mx;
                }
            };
            if (base + kTile > min(hi, seq + 1) || (window && base + window < seq + NB)) row_max(std::true_type());
            else row_max(std::false_type());
            float alpha[2];
            bool moved = false;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float mx = mxs[hh];
                mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
                const float m_new = fmaxf(m_run[hh], mx * qk);
                alpha[hh] = m_new == -INFINITY ? 1.f : ex2(m_run[hh] - m_new);
                moved |= m_new != m_run[hh];
                m_run[hh] = m_new;
                off[hh] = m_new == -INFINITY ? 0.f : -m_new;
            }
            // O's rescale; by ex2(0) = 1 where no row of the warp moved, so left out there.
            if (__any_sync(~0u, moved))
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                    for (int nd = 0; nd < 9; ++nd) o[4 * nd + 2 * hh] *= alpha[hh], o[4 * nd + 2 * hh + 1] *= alpha[hh];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t pa[4] = {exp2_h2(s[2 * j][0], s[2 * j][1], qk, off[0], off[0]),
                                        exp2_h2(s[2 * j][2], s[2 * j][3], qk, off[1], off[1]),
                                        exp2_h2(s[2 * j + 1][0], s[2 * j + 1][1], qk, off[0], off[0]),
                                        exp2_h2(s[2 * j + 1][2], s[2 * j + 1][3], qk, off[1], off[1])};
                uint2 vw[2][2];
#pragma unroll
                for (int g = 0; g < 2; ++g)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int key = 16 * j + 8 * g + 2 * tig + e;
                        vw[g][e] = *reinterpret_cast<const uint2*>(vt + key * kRow + 16 * ((4 * h8 + gid / 2) ^ swz(key)) +
                                                                   8 * (gid % 2));
                    }
                uint32_t vb0[8], vb1[8];
                v_frag(vw[0][0], vw[0][1], vb0);
                v_frag(vw[1][0], vw[1][1], vb1);
#pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    float(&od)[4] = *reinterpret_cast<float(*)[4]>(o + 4 * nd);
                    mma(od, pa, vb0[nd], vb1[nd]);
                }
                float(&ol)[4] = *reinterpret_cast<float(*)[4]>(o + 32);
                mma(ol, pa, kOnes, kOnes);
            }
        }
        if constexpr (groups) {
            __syncwarp();
            if (t + DA * TG < n_tiles) load_kv(t + DA * TG);
            if (t + 2 * DA * TG < n_tiles) load_idx(t + 2 * DA * TG);
            cp_commit();
        }
    }
    cp_wait<0>();
    __syncthreads();
    if constexpr (trigger_after_tiles) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    const int rank = cluster.block_rank(), C = cluster.num_blocks(), n_clusters = cluster_count(), cl = cluster_id();
    // The gates again into L2 for the request's last CTA (a long stream since the start evicts them).
    if (n_clusters > 1) gate_l2();
    auto gate = [&](int row) {
        const int j = row % (8 * L) / 8, head = (2 * hp + row / (8 * L)) * 8 + row % 8;
        return row < R ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                             qkv + (int64_t)(b * NB + j0 + j) * stride + (hq + 2 * hkv + head) * kD + 2 * lane))
                       : make_float2(0.f, 0.f);
    };
    auto finish = [&](int row, float2 acc, float l, float2 g) {
        const float sc = l > 0.f ? __fdividef(1.f, l) : 0.f;
        const float ox = acc.x * sc, oy = acc.y * sc;
        float ss = ox * ox + oy * oy;
        for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(~0u, ss, o2);
        const float inv = rsq(ss / kD + eps);
        const int j = row % (8 * L) / 8, head = (2 * hp + row / (8 * L)) * 8 + row % 8;
        *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)(b * NB + j0 + j) * hq + head) * kD + 2 * lane) =
            __floats2bfloat162_rn(ox * inv * sigmoid(g.x), oy * inv * sigmoid(g.y));
    };
    float* wsb = prm.ws + (int64_t)(bv * pairs + hp) * n_clusters * R * kPart;
    // A cluster's row (O, m, l) for the request's merge.
    auto to_merge = [&](int row, float2 acc, float mm, float l) {
        float* dst = wsb + ((int64_t)cl * R + row) * kPart;
        __stcg(reinterpret_cast<float2*>(dst + 2 * lane), acc);
        if (lane == 0) __stcg(reinterpret_cast<float2*>(dst + kD), make_float2(mm, l));
    };
    // A row's merged (O, m, l): its output where the request has one cluster, else for the merge.
    [[maybe_unused]] auto emit = [&](int row, float2 acc, float mm, float l) {
        if (n_clusters == 1) finish(row, acc, l, gate(row));
        else to_merge(row, acc, mm, l);
    };
    // Row row's merged (O, m, l) to its owner, rank row % C (C a power of two).
    [[maybe_unused]] auto push_row = [&](int row, float2 acc, float mm, float l) {
        const int owner = row & (C - 1);
        const uint32_t dst = mapa(smem_u32(recv + ((row & -C) + rank) * kPart), owner);
        const uint32_t bar = mapa(smem_u32(&recv_bar), owner);
        st_async2(dst + 8 * lane, acc.x, acc.y, bar);
        if (lane == 0) st_async2(dst + 4 * kD, mm, l, bar);
    };

    if constexpr (L == 1) {
        // Partials: each warp's own rows (its keys of every tile).
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l2[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                l2[c] = l_run[2 * h + c];
                for (int x = 4; x <= 16; x <<= 1) l2[c] += __shfl_xor_sync(~0u, l2[c], x);
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float* dst = part + (warp * R + h * 8 + 2 * tig + c) * kPart + 8 * gid;
                const float* oh = o + 16 * h;
                *reinterpret_cast<float4*>(dst) = make_float4(oh[c], oh[2 + c], oh[4 + c], oh[6 + c]);
                *reinterpret_cast<float4*>(dst + 4) = make_float4(oh[8 + c], oh[10 + c], oh[12 + c], oh[14 + c]);
                if (gid == 0) dst[kD] = m_run[2 * h + c], dst[kD + 1] = l2[c];
            }
        }
        __syncthreads();
        constexpr int RPW = R / W, NP = W;
        float2 ml[RPW][NP], v[RPW][NP];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int k = 0; k < NP; ++k) {
                const float* src = part + (k * R + RPW * warp + q) * kPart;
                ml[q][k] = *reinterpret_cast<const float2*>(src + kD);
                v[q][k] = *reinterpret_cast<const float2*>(src + 2 * lane);
            }
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            float mm = -INFINITY, l = 0.f;
#pragma unroll
            for (int k = 0; k < NP; ++k) mm = fmaxf(mm, ml[q][k].x);
            float2 acc = make_float2(0.f, 0.f);
#pragma unroll
            for (int k = 0; k < NP; ++k) {
                const float w = ml[q][k].x == -INFINITY ? 0.f : ex2(ml[q][k].x - mm);
                l += w * ml[q][k].y, acc.x += w * v[q][k].x, acc.y += w * v[q][k].y;
            }
            const int row = RPW * warp + q;
            if (C == 1) emit(row, acc, mm, l);
            else push_row(row, acc, mm, l);
        }
    } else {
        float* own = reinterpret_cast<float*>(ring);  // the half's
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int row = h8 * 64 + 16 * mt + gid + 8 * hh, a = 2 * hh;
            float* dst = own + row * kPart + 16 * tig;
            *reinterpret_cast<float4*>(dst) = make_float4(o[a], o[4 + a], o[8 + a], o[12 + a]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(o[16 + a], o[20 + a], o[24 + a], o[28 + a]);
            *reinterpret_cast<float4*>(dst + 8) = make_float4(o[a + 1], o[5 + a], o[9 + a], o[13 + a]);
            *reinterpret_cast<float4*>(dst + 12) = make_float4(o[17 + a], o[21 + a], o[25 + a], o[29 + a]);
            if (tig == 0) own[row * kPart + kD] = m_run[hh], own[row * kPart + kD + 1] = o[32 + a];
        }
        // The halves' partials of a row into the first's: warp w of all WM rows w, w + WM, ...
        if constexpr (HV > 1) __syncthreads();
        for (int row = wm; HV > 1 && row < R; row += WM) {
            float2 ml[HV], v[HV];
            float mm = -INFINITY, l = 0.f;
#pragma unroll
            for (int k = 0; k < HV; ++k) {
                const float* ph = reinterpret_cast<const float*>(smem + k * HALF) + row * kPart;
                ml[k] = *reinterpret_cast<const float2*>(ph + kD);
                v[k] = *reinterpret_cast<const float2*>(ph + 2 * lane);
                mm = fmaxf(mm, ml[k].x);
            }
            float2 acc = make_float2(0.f, 0.f);
#pragma unroll
            for (int k = 0; k < HV; ++k) {
                const float w = ml[k].x == -INFINITY ? 0.f : ex2(ml[k].x - mm);
                l += w * ml[k].y, acc.x += w * v[k].x, acc.y += w * v[k].y;
            }
            __syncwarp();
            *reinterpret_cast<float2*>(part + row * kPart + 2 * lane) = acc;
            if (lane == 0) *reinterpret_cast<float2*>(part + row * kPart + kD) = make_float2(mm, l);
        }
    }
    if constexpr (push) {
        for (int i = wm; C > 1 && i < (R - rank + C - 1) >> (__ffs(C) - 1); i += WM) {
            const int row = rank + C * i;
            const float2 g = n_clusters == 1 ? gate(row) : make_float2(0.f, 0.f);
            mbar_wait_cluster(&recv_bar, 0);
            const float* slot = recv + i * C * kPart;
            float2 ml[16], v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                ml[j] = j < C ? *reinterpret_cast<const float2*>(slot + j * kPart + kD) : make_float2(-INFINITY, 0.f);
                v[j] = j < C ? *reinterpret_cast<const float2*>(slot + j * kPart + 2 * lane) : make_float2(0.f, 0.f);
            }
            float mm = -INFINITY, l = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) mm = fmaxf(mm, ml[j].x);
            float2 acc = make_float2(0.f, 0.f);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float w = ml[j].x == -INFINITY ? 0.f : ex2(ml[j].x - mm);
                l += w * ml[j].y, acc.x += w * v[j].x, acc.y += w * v[j].y;
            }
            if (n_clusters == 1) finish(row, acc, l, g);
            else emit(row, acc, mm, l);
        }
    } else {
        cluster.sync();
        // Rank r merges rows r, r + C, ...: lane j takes partial j's (m, l), then 2 dims a lane.
        constexpr int JP = 16;
        auto partial = [&](int j, int row) { return cluster.map_shared_rank(part, j) + row * kPart; };
        for (int row = rank + C * wm; row < R; row += WM * C) {
            const float2 g = n_clusters == 1 ? gate(row) : make_float2(0.f, 0.f);
            const float2 ml = lane < C ? *reinterpret_cast<const float2*>(partial(lane, row) + kD)
                                       : make_float2(-INFINITY, 0.f);
            float2 v[JP];
#pragma unroll
            for (int j = 0; j < JP; ++j)
                v[j] = j < C ? *reinterpret_cast<const float2*>(partial(j, row) + 2 * lane) : make_float2(0.f, 0.f);
            float mm = ml.x;
            for (int x = 16; x >= 1; x >>= 1) mm = fmaxf(mm, __shfl_xor_sync(~0u, mm, x));
            const float w = ml.x == -INFINITY ? 0.f : ex2(ml.x - mm);
            float l = w * ml.y;
            for (int x = 16; x >= 1; x >>= 1) l += __shfl_xor_sync(~0u, l, x);
            float2 acc = make_float2(0.f, 0.f);
#pragma unroll
            for (int j = 0; j < JP; ++j) {
                const float wj = __shfl_sync(~0u, w, j);
                acc.x += wj * v[j].x, acc.y += wj * v[j].y;
            }
            if (n_clusters == 1) finish(row, acc, l, g);
            else to_merge(row, acc, mm, l);
        }
        // Keeps this CTA's shared memory alive for the others' reads (the wait at the end).
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }

    // Several clusters a unit: the last to finish merges them from the workspace.
    if (n_clusters > 1) {
        constexpr int GJ = L == 1 ? 32 : 16;
        if (merge_count(prm.counter + (bv * pairs + hp) * C + rank, n_clusters)) {
            for (int row = rank + C * wm; row < R; row += WM * C) {
                const float2 g = gate(row);
                float2 acc = make_float2(0.f, 0.f);
                float mm = -INFINITY, l = 0.f;
                for (int c0 = 0; c0 < n_clusters; c0 += GJ) {
                    auto at = [&](int c2) { return wsb + ((int64_t)c2 * R + row) * kPart; };
                    const float2 ml = lane < GJ && c0 + lane < n_clusters
                                          ? __ldcg(reinterpret_cast<const float2*>(at(c0 + lane) + kD))
                                          : make_float2(-INFINITY, 0.f);
                    float2 v[GJ];
#pragma unroll
                    for (int j = 0; j < GJ; ++j)
                        v[j] = c0 + j < n_clusters ? __ldcg(reinterpret_cast<const float2*>(at(c0 + j) + 2 * lane))
                                                   : make_float2(0.f, 0.f);
                    float cm = ml.x;
                    for (int x = 16; x >= 1; x >>= 1) cm = fmaxf(cm, __shfl_xor_sync(~0u, cm, x));
                    const float mn = fmaxf(mm, cm);
                    const float kept = mm == -INFINITY ? 0.f : ex2(mm - mn);
                    const float w = ml.x == -INFINITY ? 0.f : ex2(ml.x - mn);
                    l = l * kept + w * ml.y;
                    acc.x *= kept, acc.y *= kept;
#pragma unroll
                    for (int j = 0; j < GJ; ++j) {
                        const float wj = __shfl_sync(~0u, w, j);
                        acc.x += wj * v[j].x, acc.y += wj * v[j].y;
                    }
                    mm = mn;
                }
                for (int x = 16; x >= 1; x >>= 1) l += __shfl_xor_sync(~0u, l, x);
                finish(row, acc, l, g);
            }
        }
    }
    if constexpr (!push) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
    asm volatile("{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra WAIT;\n}" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void bar_arrive(int id, int threads) {
    asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)) : "memory");
}

__device__ __forceinline__ void stsm_x4(void* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(smem_u32(p)), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }

template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// Registers an in-flight wgmma writes: reads of them stay after the wait this follows.
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}

// wgmma's shared memory descriptor; swizzle 1: 128 bytes.
__device__ __forceinline__ uint64_t desc(const void* p, uint32_t lbo, uint32_t sbo, uint32_t swizzle) {
    return (uint64_t)((smem_u32(p) & 0x3FFFF) >> 4) | (uint64_t)(lbo >> 4) << 16 | (uint64_t)(sbo >> 4) << 32 |
           (uint64_t)swizzle << 62;
}

#define WG_ACC64                                                                                   \
    "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25," \
    "%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,"   \
    "%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define WG_OUT8(c, i)                                                                              \
    c(d[i]), c(d[i + 1]), c(d[i + 2]), c(d[i + 3]), c(d[i + 4]), c(d[i + 5]), c(d[i + 6]), c(d[i + 7])
#define WG_OUT64(c)                                                                                \
    WG_OUT8(c, 0), WG_OUT8(c, 8), WG_OUT8(c, 16), WG_OUT8(c, 24), WG_OUT8(c, 32), WG_OUT8(c, 40),  \
        WG_OUT8(c, 48), WG_OUT8(c, 56)

// S = Q K^T from shared memory; wg_qk0 (acc 0) does not tie d's old registers to the new ones.
__device__ __forceinline__ void wg_qk(float (&d)[64], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {" WG_ACC64 "}, %64, %65, p, 1, 1;\n}"
                 : WG_OUT64("+f")
                 : "l"(da), "l"(db), "r"(acc)
                 : "memory");
}

__device__ __forceinline__ void wg_qk0(float (&d)[64], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {" WG_ACC64 "}, %64, %65, p, 1, 1;\n}"
                 : WG_OUT64("=f")
                 : "l"(da), "l"(db), "r"(acc)
                 : "memory");
}

// O += P V, m64n64k32, P from 4 registers: d (32 floats).
__device__ __forceinline__ void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t db, int acc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {"
                 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,"
                 "%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}"
                 : WG_OUT8("+f", 0), WG_OUT8("+f", 8), WG_OUT8("+f", 16), WG_OUT8("+f", 24)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc)
                 : "memory");
}
#undef WG_OUT64
#undef WG_OUT8
#undef WG_ACC64

// Eight tokens of many requests by wgmma, tiles of 128 keys, with FA3's arithmetic: q and P in
// E4M3, P = exp2(S qk - m + 8) against the running maximum, l summed from P in f32. Warpgroups 0, 1
// attend the pair's heads (one tile's PV beside the next one's QK); warpgroup 2 fills the K, V and
// V^T rings (V^T: head h's dims 8 g .. + 7 at 2048 g + 1024 h).
constexpr int kVT = 384, kVK = 128, kNK = 5, kNR = 4, kNV = 3, kVD = kNR, kVIdx = 8, kVKSlot = kVK * kRow,
              kVTSlot = 2 * kD * kVK;
constexpr float kPOffset = 8.f;
static_assert(kVD < kNK && !(kNR & (kNR - 1)) && !(kVIdx & (kVIdx - 1)), "rings");

// A ring of N slots walked a tile at a time: a tile's slot, and the parity of its slot's uses so far.
template <int N>
struct Ring {
    int slot, phase;
    __device__ void next() {  // selects, no branch (one with a wgmma in flight serializes them)
        slot = slot + 1 == N ? 0 : slot + 1;
        phase ^= slot == 0;
    }
};

// O32: the caches' byte offsets fit 32 bits (fewer producer instructions a row).
template <bool O32, bool PDL>
__global__ void __launch_bounds__(kVT, 1) verify_wg_kernel(const __grid_constant__ VerifyAttnParams prm) {
    constexpr int L = kBlock, R = 16 * L, QROWS = R + 4 * L, QPASS = QROWS / 16;
    const __nv_bfloat16* __restrict__ qkv = prm.qkv;
    const int* __restrict__ page_table = prm.page_table;
    uint8_t* __restrict__ k_cache = prm.k_cache;
    uint8_t* __restrict__ v_cache = prm.v_cache;
    const float* __restrict__ cos_sin = prm.cos_sin;
    __nv_bfloat16* __restrict__ out = prm.out;
    const int window = prm.window, hq = prm.hq, hkv = prm.hkv;
    const float qk = prm.q_mult, eps = prm.eps;
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    uint8_t* kring = smem;                                           // kNK x K
    uint8_t* rring = kring + kNK * kVKSlot;                          // kNR x V's bytes
    uint8_t* vring = rring + kNR * kVKSlot;                          // kNV x V^T
    int* sidx = reinterpret_cast<int*>(vring + kNV * kVTSlot);      // kVIdx x [kVK] page entries
    // E4M3 queries [R][kRow], 64 bytes a row used, in the 128-byte swizzle: wgmma's A by descriptor.
    uint8_t* sq = reinterpret_cast<uint8_t*>(sidx + kVIdx * kVK);
    uint8_t* snew = sq + R * kRow;                                   // [K, V][head][token][kD]
    float2* srope = reinterpret_cast<float2*>(snew + 4 * L * kD);   // [token][32] (cos, sin)
    float* part = reinterpret_cast<float*>(smem);                   // after the keys: [R][kPart]
    __shared__ uint64_t k_full[kNK], k_empty[kNK], v_full[kNV], v_empty[kNV];

    cg::cluster_group cluster = cg::this_cluster();
    const int split = blockIdx.x, hp = blockIdx.y, b = blockIdx.z, pairs = gridDim.y;
    // The barriers' init while thread 0 has no loads in flight for its fence to wait on.
    if (threadIdx.x == 0) {
        for (int s = 0; s < kNK; ++s) mbar_init(k_full + s, 128), mbar_init(k_empty + s, 256);
        for (int s = 0; s < kNV; ++s) mbar_init(v_full + s, 128), mbar_init(v_empty + s, 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // Warp-uniform by shuffle: a divergent branch with a wgmma in flight serializes them (C7518).
    const int warp = __shfl_sync(~0u, threadIdx.x / 32, 0), lane = threadIdx.x % 32, gid = lane / 4, tig = lane % 4;
    const bool producer = warp >= 8;
    const int stride = (2 * hq + 2 * hkv) * kD, dim = 4 * (threadIdx.x % 16);
    const int seq_in = max(prm.cache_seqlens[b] - L, 0);
    const int64_t new_loc = threadIdx.x < 16 * L ? prm.cache_loc[b * L + threadIdx.x / 4 % L] : 0;
    // Only the consumers read qkv, so only they wait for its grid.
    uint2 raw[QPASS];
    if (!producer) {
        if constexpr (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
        for (int p = 0; p < QPASS; ++p) {
            const int rho = threadIdx.x / 16 + 16 * p;
            int j, col;
            if (rho < R) j = rho % (8 * L) / 8, col = ((2 * hp + rho / (8 * L)) * 8 + rho % 8) * kD;
            else if (rho < R + 2 * L) j = (rho - R) % L, col = (hq + 2 * hp + (rho - R) / L) * kD;
            else j = (rho - R) % L, col = (hq + hkv + 2 * hp + (rho - R - 2 * L) / L) * kD;
            raw[p] = *reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + j) * stride + col + dim);
        }
    }
    const int seq = __shfl_sync(~0u, seq_in, 0);
    const int first = window ? max(0, seq - window + 1) : 0, last = seq + L;
    const int kps = prm.kps ? prm.kps : max(kVK, (last - first + prm.subs - 1) / prm.subs);
    const int lo = first + split * kps, hi = min(last, lo + kps);
    const int n_tiles = hi > lo ? (hi - lo + kVK - 1) / kVK : 0;
    const int cached = min(hi, seq), idx_end = min(cached, prm.max_keys);
    const bool fresh = lo < last && hi > seq;
    const int* __restrict__ pt_row = page_table + (int64_t)b * prm.pt_stride;
    // A producer warp's page entries of tile k, those of its rows: one a lane.
    auto load_idx = [&](int k) {
        const int i = 32 * (warp - 8) + lane, pos = lo + k * kVK + i;
        if (pos < idx_end) cp4(sidx + (k & (kVIdx - 1)) * kVK + i, pt_row + pos);
    };
    if (producer) {
        for (int k = 0; k < kVIdx - 1; ++k) load_idx(k);
        cp_commit();
    } else {
        // The new keys and values count where this split has them.
        const int n_rows = fresh ? QROWS : R;
        if (cos_sin) {
            const float* cs = cos_sin + (int64_t)(seq + threadIdx.x / 32) * kD + threadIdx.x % 32;
            srope[threadIdx.x] = make_float2(cs[0], cs[kD / 2]);
        }
        bar_sync(1, 256);
#pragma unroll
        for (int p = 0; p < QPASS; ++p) {
            const int rho = threadIdx.x / 16 + 16 * p;
            const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[p]);
            const float2 f0 = __bfloat1622float2(hv[0]), f1 = __bfloat1622float2(hv[1]);
            float x[4] = {f0.x, f0.y, f1.x, f1.y};
            float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
            for (int o = 8; o >= 1; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
            if (rho >= n_rows) continue;
            const int j = rho < R ? rho % (8 * L) / 8 : (rho - R) % L;
            if (rho < R + 2 * L) {
                const float inv = rsq(ss / kD + eps);
                for (int i = 0; i < 4; ++i) x[i] *= inv;
                if (cos_sin)
                    for (int i = 0; i < 4; i += 2) {
                        const float2 cs = srope[j * 32 + (dim + i) / 2];
                        const float e = x[i], od = x[i + 1];
                        x[i] = e * cs.x - od * cs.y, x[i + 1] = e * cs.y + od * cs.x;
                    }
            }
            uint8_t* dst = rho < R ? sq + rho * kRow + 16 * ((dim / 16) ^ (rho & 7)) + dim % 16
                                   : snew + (rho - R) * kD + dim;
            *reinterpret_cast<uint32_t*>(dst) = fp8x4(x[0], x[1], x[2], x[3]);
        }
        bar_sync(2, 256);
        bar_arrive(3, kVT);
    }
    if (!producer && fresh && lo <= seq && threadIdx.x < 16 * L && new_loc != 0) {
        const int r = threadIdx.x / 4, c = threadIdx.x % 4, kv = r / (2 * L), h = r / L % 2;
        *reinterpret_cast<uint4*>((kv ? v_cache : k_cache) + (new_loc * hkv + 2 * hp + h) * kD + 16 * c) =
            *reinterpret_cast<const uint4*>(snew + r * kD + 16 * c);
    }

    const int h8 = warp / 4, wq = warp % 4;
    float o[32];
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    if (producer) {
        // Warp p handles rows 32 p .. + 31 of every tile: patch, K in, V^T once tile u - kNV's PV
        // is done, then tile u + kVD out once tile u + kVD - kNK's QK is done.
        const int p = warp - 8;
        auto load_kv = [&](int u, int ks) {  // ks: tile u's K slot
            uint8_t* kt = kring + ks * kVKSlot;
            uint8_t* rt = rring + (u & (kNR - 1)) * kVKSlot;
            const int* ix = sidx + (u & (kVIdx - 1)) * kVK;
            const int base = lo + u * kVK;
            if (base + kVK <= idx_end) {
                // The page entries all read before the first copy (each asm a memory barrier).
                int e[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) e[i] = ix[32 * p + lane / 8 + 4 * i];
                using Off = std::conditional_t<O32, uint32_t, int64_t>;
                const int c = lane % 8;
                const Off rs = (Off)hkv * kD;
                const uint8_t* kb = k_cache + (2 * hp * kD + 16 * c);
                const uint8_t* vb = v_cache + (2 * hp * kD + 16 * c);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = 32 * p + lane / 8 + 4 * i, dst = r * kRow + 16 * (c ^ (r & 7));
                    cp16(kt + dst, kb + (Off)e[i] * rs, true);
                    cp16(rt + dst, vb + (Off)e[i] * rs, true);
                }
                return;
            }
            for (int q = lane; q < 32 * 8; q += 32) {
                const int r = 32 * p + q / 8, c = q % 8, pos = base + r;
                if (pos >= seq && pos < hi) continue;
                const bool ok = pos < idx_end;
                const int64_t off = ((ok ? (int64_t)ix[r] : 0) * hkv + 2 * hp) * kD + 16 * c;
                const int dst = r * kRow + 16 * (c ^ (r & 7));
                cp16(kt + dst, k_cache + off, ok);
                cp16(rt + dst, v_cache + off, ok);
            }
        };
        auto patch = [&](int u, int ks) {
            uint8_t* kt = kring + ks * kVKSlot;
            uint8_t* rt = rring + (u & (kNR - 1)) * kVKSlot;
            const int base = lo + u * kVK;
            if (base + kVK > seq && base < last)
                for (int q = lane; q < 32 * 8; q += 32) {
                    const int r = 32 * p + q / 8, c = q % 8, pos = base + r, dst = r * kRow + 16 * (c ^ (r & 7));
                    if (pos >= seq && pos < hi) {
                        const uint8_t* src = snew + (c / 4 * L + pos - seq) * kD + 16 * (c % 4);
                        *reinterpret_cast<uint4*>(kt + dst) = *reinterpret_cast<const uint4*>(src);
                        *reinterpret_cast<uint4*>(rt + dst) = *reinterpret_cast<const uint4*>(src + 2 * L * kD);
                    }
                }
        };
        // V^T rows (64 h + dim) of 128 keys, each 16 in PV's A-fragment key order: ldmatrix.trans,
        // byte permutes, stmatrix (row pairs swapped for r >= 4 to spread the swizzle's chunks).
        auto transpose_v = [&](int u, int vs) {  // vs: tile u's V^T slot
            const int m = lane / 8, r = lane % 8, row = 16 * (m / 2) + 2 * r + (m % 2 ? 1 - r / 4 : r / 4);
            const uint8_t* src = rring + (u & (kNR - 1)) * kVKSlot + (8 * (m % 2) + r) * kRow;
            uint8_t* dst = vring + vs * kVTSlot + 2048 * (row / 8) + kVK * (row % 8);
            const uint32_t sa = lane < 16 ? 0x6420 : 0x7531, sb = sa ^ 0x1111;
            uint32_t x[8][4];  // [4 gi + bp], all loads out before the first store (each asm a memory barrier)
#pragma unroll
            for (int i = 0; i < 8; ++i) ldsm_x4_t(x[i], src + 16 * kRow * (2 * p + i / 4) + 16 * ((2 * (i % 4) + m / 2) ^ r));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int bp = i % 4;
                stsm_x4(dst + 8192 * (bp % 2) + 1024 * (bp / 2) + 16 * ((2 * p + i / 4) ^ (row & 7)),
                        __byte_perm(x[i][0], x[i][1], sa), __byte_perm(x[i][0], x[i][1], sb),
                        __byte_perm(x[i][2], x[i][3], sa), __byte_perm(x[i][2], x[i][3], sb));
            }
        };
        cp_wait<0>();
        __syncwarp();  // the page entries of tiles 0 .. kVIdx - 2
        for (int v = 0; v < kVD; ++v) {
            __syncwarp();
            if (v < n_tiles) load_kv(v, v);
            load_idx(v + kVIdx - 1);
            cp_commit();
        }
        bar_sync(3, kVT);  // the new keys (the patches) and the barriers' init
        Ring<kNK> ku = {0, 0}, kv = {kVD, 0};
        Ring<kNV> vu = {0, 0};
        for (int u = 0; u < n_tiles; ++u) {
            cp_wait<kVD - 1>();  // tile u, and the page entries up to tile u + kVIdx - 1
            patch(u, ku.slot);
            __syncwarp();
            mbar_arrive(k_full + ku.slot);  // QK may go: it needs K only
            if (u >= kNV) mbar_wait(v_empty + vu.slot, vu.phase ^ 1);
            transpose_v(u, vu.slot);
            mbar_arrive(v_full + vu.slot);
            __syncwarp();  // tile u's V bytes read, by every lane, before tile u + kVD's land there
            const int v = u + kVD;
            if (v < n_tiles) {
                if (v >= kNK) mbar_wait(k_empty + kv.slot, kv.phase ^ 1);
                load_kv(v, kv.slot);
            }
            load_idx(v + kVIdx - 1);
            cp_commit();
            ku.next(), kv.next(), vu.next();
        }
    } else {
        // QK(t) goes out before O's rescale for tile t - 1 and PV(t - 1); P(t) is computed while PV(t - 1)
        // runs and packed once it is done (writing a wgmma's registers in flight serializes them). The
        // warpgroups take turns at the softmax (bars 4 and 5).
        const uint64_t dq = desc(sq + h8 * 64 * kRow, 16, 1024, 1), dk = desc(kring + 64 * h8, 16, 1024, 1);
        const uint64_t dv = desc(vring + 1024 * h8, 16, 2048, 1);
        auto issue_qk = [&](int ks, float (&sc)[64]) {
            const uint64_t d = dk + (uint64_t)(ks * (kVKSlot >> 4));
            wg_qk0(sc, dq, d, 0);
            wg_qk(sc, dq + 2, d + 2, 1);
            wg_commit();
        };
        auto issue_pv = [&](int vs, const uint32_t (&pa)[4][4]) {
            const uint64_t d = dv + (uint64_t)(vs * (kVTSlot >> 4));
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) wg_pv(o, pa[kk], d + 2 * kk, 1);
            wg_commit();
        };
        Ring<kNK> kc = {0, 0};
        Ring<kNV> vc = {0, 0};
        // The generic writes (copies, patch, transposition) fenced before wgmma reads them.
        auto wait_full = [&](bool k, bool v) {
            if (k) mbar_wait(k_full + kc.slot, kc.phase);
            if (v) mbar_wait(v_full + vc.slot, vc.phase);
            proxy_fence();
        };
        // S: rows 16 wq + gid (sc[4 i], + 1) and + 8 (sc[4 i + 2], + 3), keys 8 i + 2 tig + e.
        auto keep = [&](int t, int i, int e, int hh) {
            const int pos = lo + t * kVK + 8 * i + 2 * tig + e, p = seq + 2 * wq + hh;
            return pos < hi && pos <= p && (!window || pos > p - window);
        };
        // P's element j of k-step kk's register q: row gid + 8 (q % 2), keys 32 kk + 16 (q / 2) + 2 tig +
        // {0, 1, 8, 9}.
        auto at = [](int kk, int q, int j) { return 4 * (4 * kk + 2 * (q / 2) + j / 2) + 2 * (q % 2) + j % 2; };
        float alpha[2];
        bool moved = false;
        // An edge tile's keys a row does not see as -inf: their P = ex2(-inf) = 0.
        auto hide = [&](int t, float (&sc)[64]) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        if (!keep(t, i, e, hh)) sc[4 * i + 2 * hh + e] = -INFINITY;
        };
        // m_run to the row maxima (l rescaled, O's factors kept), then P in place of S.
        auto softmax = [&](int t, float (&sc)[64]) {
            moved = false;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float m2[2] = {-INFINITY, -INFINITY};  // 2 chains, not one of 32
#pragma unroll
                for (int i = 0; i < 16; ++i)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        m2[e] = fmaxf(m2[e], sc[4 * i + 2 * hh + e]);
                float mx = fmaxf(m2[0], m2[1]);
                mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
                const float m_new = fmaxf(m_run[hh], mx * qk);
                alpha[hh] = m_new == m_run[hh] ? 1.f : ex2(m_run[hh] - m_new);
                moved |= m_new != m_run[hh];
                m_run[hh] = m_new;
                l_run[hh] *= alpha[hh];
            }
            float off[2];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) off[hh] = m_run[hh] == -INFINITY ? 0.f : kPOffset - m_run[hh];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int hh = q % 2;
                    float pv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) pv[j] = ex2(fmaf(sc[at(kk, q, j)], qk, off[hh]));
                    l_run[hh] += (pv[0] + pv[1]) + (pv[2] + pv[3]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) sc[at(kk, q, j)] = pv[j];
                }
        };
        auto pack = [&](const float (&sc)[64], uint32_t (&pa)[4][4]) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    pa[kk][q] = fp8x4(sc[at(kk, q, 0)], sc[at(kk, q, 1)], sc[at(kk, q, 2)], sc[at(kk, q, 3)]);
        };
        auto rescale = [&]() {
            if (__any_sync(~0u, moved)) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) o[4 * i + 2 * hh] *= alpha[hh], o[4 * i + 2 * hh + 1] *= alpha[hh];
                fence_regs(o);
            }
        };
        // The warpgroups take turns at the softmax: warpgroup h8 waits at bar 4 + h8 and passes at the other's.
        auto turn = [&]() { bar_sync(4 + h8, 256); };
        auto pass = [&](int t) {
            if (h8 == 0 || t + 1 < n_tiles) bar_arrive(5 - h8, 256);
        };
        auto is_edge = [&](int t) {
            const int base = lo + t * kVK;
            return base + kVK > cached || (window && base < first + L - 1);
        };
        uint32_t pa[4][4];
        if (h8 == 1 && n_tiles > 0) bar_arrive(4, 256);
        if (n_tiles > 0) {
            float sc[64];
            wait_full(true, false);
            wg_fence();
            issue_qk(kc.slot, sc);
            wg_wait<0>();
            fence_regs(sc);
            mbar_arrive(k_empty);
            turn();
            if (is_edge(0)) hide(0, sc);
            softmax(0, sc);
            pass(0);
            pack(sc, pa);
            kc.next();
        }
        for (int t = 1; t < n_tiles; ++t) {
            float sc[64];
            const bool e = is_edge(t);
            wait_full(true, true);
            wg_fence();
            issue_qk(kc.slot, sc);
            rescale();
            wg_fence();
            issue_pv(vc.slot, pa);
            wg_wait<1>();
            fence_regs(sc);
            mbar_arrive(k_empty + kc.slot);
            turn();
            if (e) hide(t, sc);
            softmax(t, sc);
            pass(t);
            wg_wait<0>();
            fence_regs(o);
            mbar_arrive(v_empty + vc.slot);
            pack(sc, pa);
            kc.next(), vc.next();
        }
        if (n_tiles > 0) {
            wait_full(false, true);
            rescale();
            wg_fence();
            issue_pv(vc.slot, pa);
            wg_wait<0>();
            fence_regs(o);
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            l_run[hh] += __shfl_xor_sync(~0u, l_run[hh], 1);
            l_run[hh] += __shfl_xor_sync(~0u, l_run[hh], 2);
        }
    }
    cp_wait<0>();
    __syncthreads();
    if constexpr (PDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    const int rank = cluster.block_rank(), C = cluster.num_blocks(), n_clusters = gridDim.x / C, cl = split / C;
    float* wsb = prm.ws + (int64_t)(b * pairs + hp) * n_clusters * R * kPart;
    // The gates again into L2 for the request's last CTA (the stream since the start evicted them).
    if (n_clusters > 1 && threadIdx.x < 16 * L)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + (int64_t)(b * L + threadIdx.x / 16) * stride +
                                                      (hq + 2 * hkv + 16 * hp) * kD + 64 * (threadIdx.x % 16)));
    const bool direct = C == 1 && n_clusters > 1;
    if (!producer)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int row = h8 * 64 + 16 * wq + gid + 8 * hh;
            float* dst = direct ? wsb + ((int64_t)cl * R + row) * kPart : part + row * kPart;
            auto put = [&](float* at, float2 v) {
                if (direct) __stcg(reinterpret_cast<float2*>(at), v);
                else *reinterpret_cast<float2*>(at) = v;
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) put(dst + 8 * i + 2 * tig, make_float2(o[4 * i + 2 * hh], o[4 * i + 2 * hh + 1]));
            if (tig == 0) put(dst + kD, make_float2(m_run[hh], l_run[hh]));
        }
    cluster.sync();

    // The cluster's merge: rank r takes rows r, r + C, ..., a warp a row, 2 dims a lane.
    auto gate = [&](int row) {
        const int j = row % (8 * L) / 8, head = (2 * hp + row / (8 * L)) * 8 + row % 8;
        return row < R ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                             qkv + (int64_t)(b * L + j) * stride + (hq + 2 * hkv + head) * kD + 2 * lane))
                       : make_float2(0.f, 0.f);
    };
    auto finish = [&](int row, float2 acc, float l, float2 g) {
        const float scl = l > 0.f ? 1.f / l : 0.f;
        const float ox = acc.x * scl, oy = acc.y * scl;
        float ss = ox * ox + oy * oy;
        for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(~0u, ss, o2);
        const float inv = rsq(ss / kD + eps);
        const int j = row % (8 * L) / 8, head = (2 * hp + row / (8 * L)) * 8 + row % 8;
        *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)(b * L + j) * hq + head) * kD + 2 * lane) =
            __floats2bfloat162_rn(ox * inv * sigmoid(g.x), oy * inv * sigmoid(g.y));
    };
    for (int row = direct ? R : rank + C * warp; !producer && row < R; row += 8 * C) {
        const float2 ml = lane < C ? *reinterpret_cast<const float2*>(cluster.map_shared_rank(part, lane) + row * kPart + kD)
                                   : make_float2(-INFINITY, 0.f);
        float mm = ml.x;
        for (int x = 16; x >= 1; x >>= 1) mm = fmaxf(mm, __shfl_xor_sync(~0u, mm, x));
        const float w = ml.x == -INFINITY ? 0.f : exp2f(ml.x - mm);
        float l = w * ml.y;
        for (int x = 16; x >= 1; x >>= 1) l += __shfl_xor_sync(~0u, l, x);
        float2 acc = make_float2(0.f, 0.f);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float wj = __shfl_sync(~0u, w, j);
            if (j < C) {
                const float2 v = *reinterpret_cast<const float2*>(cluster.map_shared_rank(part, j) + row * kPart + 2 * lane);
                acc.x += wj * v.x, acc.y += wj * v.y;
            }
        }
        if (n_clusters == 1) {
            finish(row, acc, l, gate(row));
        } else {
            float* dst = wsb + ((int64_t)cl * R + row) * kPart;
            __stcg(reinterpret_cast<float2*>(dst + 2 * lane), acc);
            if (lane == 0) __stcg(reinterpret_cast<float2*>(dst + kD), make_float2(mm, l));
        }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Several splits a request: verify_wg_kernel's partials of its rows merged in the order of the splits, GV
// a pass, a warp a row (grid: rows / 8, KV head pairs, requests).
template <bool PDL>
__global__ void __launch_bounds__(256) verify_wg_merge_kernel(const __grid_constant__ VerifyAttnParams prm, int n) {
    constexpr int L = kBlock, R = 16 * L, GV = 8, MG = 4;
    if constexpr (PDL) asm volatile("griddepcontrol.wait;\n griddepcontrol.launch_dependents;" ::: "memory");
    const int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32, hp = blockIdx.y, b = blockIdx.z;
    const int hq = prm.hq, hkv = prm.hkv, stride = (2 * hq + 2 * hkv) * kD;
    const int j = row % (8 * L) / 8, head = (2 * hp + row / (8 * L)) * 8 + row % 8;
    const float* ws = prm.ws + ((int64_t)(b * gridDim.y + hp) * n * R + row) * kPart;  // split c's at + c R kPart
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
        prm.qkv + (int64_t)(b * L + j) * stride + (hq + 2 * hkv + head) * kD + 2 * lane));
    auto at = [&](int c) { return reinterpret_cast<const float2*>(ws + (int64_t)min(c, n - 1) * R * kPart); };
    float2 acc = make_float2(0.f, 0.f);
    float mm = -INFINITY, l = 0.f;
    for (int c1 = 0; c1 < n; c1 += MG * GV) {
        float2 ml[MG], v[MG][GV];  // every load of MG groups out at once
#pragma unroll
        for (int k = 0; k < MG; ++k) {
            const int c0 = c1 + GV * k;
            const float2 m = __ldcg(at(c0 + lane % GV) + kD / 2);
            ml[k] = lane < GV && c0 + lane < n ? m : make_float2(-INFINITY, 0.f);
#pragma unroll
            for (int u = 0; u < GV; ++u) {
                const float2 x = __ldcg(at(c0 + u) + lane);
                v[k][u] = c0 + u < n ? x : make_float2(0.f, 0.f);
            }
        }
#pragma unroll
        for (int k = 0; k < MG; ++k) {
            if (c1 + GV * k >= n) break;
            float cm = ml[k].x;
            for (int x = GV / 2; x >= 1; x >>= 1) cm = fmaxf(cm, __shfl_xor_sync(~0u, cm, x));
            const float mn = fmaxf(mm, __shfl_sync(~0u, cm, 0));
            const float kept = mm == -INFINITY ? 0.f : exp2f(mm - mn);
            const float w = ml[k].x == -INFINITY ? 0.f : exp2f(ml[k].x - mn);
            l = l * kept + w * ml[k].y;
            acc.x *= kept, acc.y *= kept;
#pragma unroll
            for (int u = 0; u < GV; ++u) {
                const float wu = __shfl_sync(~0u, w, u);
                acc.x += wu * v[k][u].x, acc.y += wu * v[k][u].y;
            }
            mm = mn;
        }
    }
    for (int x = 16; x >= 1; x >>= 1) l += __shfl_xor_sync(~0u, l, x);
    const float scl = l > 0.f ? 1.f / l : 0.f;
    const float ox = acc.x * scl, oy = acc.y * scl;
    float ss = ox * ox + oy * oy;
    for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(~0u, ss, o2);
    const float inv = rsq(ss / kD + prm.eps);
    *reinterpret_cast<__nv_bfloat162*>(prm.out + ((int64_t)(b * L + j) * hq + head) * kD + 2 * lane) =
        __floats2bfloat162_rn(ox * inv * sigmoid(g.x), oy * inv * sigmoid(g.y));
}

constexpr size_t verify_wg_smem() {
    return 1024 + (size_t)(kNK + kNR) * kVKSlot + kNV * kVTSlot + kVIdx * kVK * 4 + 128 * kRow + 32 * kD + 8 * 32 * 8;
}

template <bool O32>
int verify_wg_launch(bool pdl, const VerifyAttnParams& prm, int splits, int cluster, int batch, cudaStream_t stream) {
    constexpr size_t smem = verify_wg_smem();
    const auto kernel = pdl ? verify_wg_kernel<O32, true> : verify_wg_kernel<O32, false>;
    static bool set[2] = {};
    if (!set[pdl]) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        set[pdl] = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(splits, prm.hkv / 2, batch);
    cfg.blockDim = dim3(kVT);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = cluster;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 2 : 1;
    const int rc = static_cast<int>(cudaLaunchKernelEx(&cfg, kernel, prm));
    if (rc || splits == cluster) return rc;
    cudaLaunchConfig_t merge = {};
    merge.gridDim = dim3(16 * kBlock / 8, prm.hkv / 2, batch);
    merge.blockDim = dim3(256);
    merge.stream = stream;
    merge.attrs = attr + 1;
    merge.numAttrs = pdl;
    return static_cast<int>(cudaLaunchKernelEx(&merge, pdl ? verify_wg_merge_kernel<true> : verify_wg_merge_kernel<false>,
                                               prm, splits / cluster));
}

template <int L, int WP, int HV>
constexpr size_t verify_attn_smem() {
    return (size_t)HV * (kStages * kStage + kIdxSlots * kTile * 4) + 16 * L * kD * 2 + 4 * kBlock * kD +
           32 * kBlock * 8 + (L == 1 ? 16 * kPart * 4 : 0);
}

template <typename K>
void verify_attn_allow(K kernel, size_t smem) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

template <int L, int WP, int HV>
auto verify_attn_kernel_ptr(bool pdl) {
    return pdl ? verify_attn_kernel<L, WP, HV, true> : verify_attn_kernel<L, WP, HV, false>;
}

template <int L, int WP, int HV>
int verify_attn_launch(bool pdl, const VerifyAttnParams& prm, int splits, int cluster, int units,
                       cudaStream_t stream) {
    constexpr size_t smem = verify_attn_smem<L, WP, HV>();
    const auto kernel = verify_attn_kernel_ptr<L, WP, HV>(pdl);
    static bool set[2] = {};
    if (!set[pdl]) {
        verify_attn_allow(kernel, smem);
        set[pdl] = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(splits, prm.hkv / 2, units);
    cfg.blockDim = dim3(threads<L, WP>() * HV);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = cluster;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 2 : 1;
    return static_cast<int>(cudaLaunchKernelEx(&cfg, kernel, prm));
}

template <int L, int WP, int HV>
int verify_attn_active(int cluster) {
    constexpr size_t smem = verify_attn_smem<L, WP, HV>();
    const auto kernel = verify_attn_kernel_ptr<L, WP, HV>(false);
    verify_attn_allow(kernel, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cluster);
    cfg.blockDim = dim3(threads<L, WP>() * HV);
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = cluster;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, kernel, &cfg) != cudaSuccess) {
        cudaGetLastError();  // a refused cluster size must not stay as the thread's sticky error
        return 0;
    }
    return n;
}

}  // namespace

// Kinds: 1 one token a unit, tiles by warp; 2 the same in tile groups (few units); 3 eight tokens
// a request in halves; 4 eight tokens a request, a split a CTA (many requests); 5 eight tokens a
// request by wgmma on E4M3 (full layers of many requests).
inline int verify_attn_units(int kind, int batch) { return kind >= 3 ? batch : batch * kBlock; }

inline int verify_attn_rows(int kind) { return kind >= 3 ? 16 * kBlock : 16; }

// A cudaError_t, or -1 for a shape it does not take; o32: the caches' offsets fit 32 bits.
inline int verify_attn_run(const VerifyAttnParams& prm, int batch, int kind, int splits, int cluster, bool pdl,
                           bool o32, cudaStream_t stream) {
    if (prm.hq != 8 * prm.hkv || prm.hkv % 2 || cluster < 1 || cluster > 16 || splits % cluster ||
        (kind < 3 && 16 % cluster) || (prm.kps <= 0 && prm.subs <= 0))
        return -1;
    const int units = verify_attn_units(kind, batch);
    switch (kind) {
        case 1: return verify_attn_launch<1, 1, 1>(pdl, prm, splits, cluster, units, stream);
        case 2: return verify_attn_launch<1, 2, 1>(pdl, prm, splits, cluster, units, stream);
        case 3: return verify_attn_launch<8, 0, 2>(pdl, prm, splits, cluster, units, stream);
        case 4: return verify_attn_launch<8, 0, 1>(pdl, prm, splits, cluster, units, stream);
        case 5:
            return o32 ? verify_wg_launch<true>(pdl, prm, splits, cluster, batch, stream)
                       : verify_wg_launch<false>(pdl, prm, splits, cluster, batch, stream);
        default: return -1;
    }
}

inline int verify_attn_active_clusters(int kind, int cluster) {
    switch (kind) {
        case 1: return verify_attn_active<1, 1, 1>(cluster);
        case 2: return verify_attn_active<1, 2, 1>(cluster);
        case 3: return verify_attn_active<8, 0, 2>(cluster);
        case 4: return verify_attn_active<8, 0, 1>(cluster);
        default: return 0;
    }
}

#ifndef VERIFY_ATTN_CORE_ONLY
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

namespace sglang {

/// \brief One layer's attention for a verify block; arguments as muse_spark_verify_attention.py
/// documents them, kps keys a split or 0: each request's keys over subs splits.
void muse_verify_attention(tvm::ffi::TensorView qkv, tvm::ffi::TensorView cache_seqlens,
                           tvm::ffi::TensorView page_table, tvm::ffi::TensorView cache_loc,
                           tvm::ffi::TensorView k_cache, tvm::ffi::TensorView v_cache,
                           tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin, tvm::ffi::TensorView ws,
                           tvm::ffi::TensorView counter, tvm::ffi::TensorView out, int64_t num_q_heads,
                           int64_t num_kv_heads, int64_t window, double softmax_scale, double eps, int64_t kind,
                           int64_t kps, int64_t subs, int64_t splits, int64_t cluster, int64_t pdl) {
    using namespace host;
    SymbolicSize rows{"rows"}, batch{"batch"}, width{"width"}, slots{"slots"}, positions{"positions"};
    SymbolicSize ws_size{"ws"}, counters{"counters"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    const int64_t hq = num_q_heads, hkv = num_kv_heads;
    TensorMatcher({rows, (2 * hq + 2 * hkv) * kD}).with_dtype<bf16_t>().with_device(device).verify(qkv);
    TensorMatcher({batch}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
    TensorMatcher({batch, width}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({rows}).with_dtype<int64_t>().with_device(device).verify(cache_loc);
    TensorMatcher({slots, hkv, kD}).with_dtype<uint8_t>().with_device(device).verify(k_cache).verify(v_cache);
    TensorMatcher({ws_size}).with_dtype<fp32_t>().with_device(device).verify(ws);
    TensorMatcher({counters}).with_dtype<int32_t>().with_device(device).verify(counter);
    TensorMatcher({rows, hq * kD}).with_dtype<bf16_t>().with_device(device).verify(out);
    if (cos_sin.has_value())
        TensorMatcher({positions, kD}).with_dtype<fp32_t>().with_device(device).verify(cos_sin.value());
    const int64_t b = batch.unwrap();
    RuntimeCheck(rows.unwrap() == b * kBlock && b >= 1, "verify attention: 8 rows a request");
    RuntimeCheck(width.unwrap() < (int64_t(1) << 30) && page_table.stride(0) >= width.unwrap(),
                 "verify attention: page table layout");
    const int units = verify_attn_units(static_cast<int>(kind), static_cast<int>(b));
    const int64_t n_clusters = cluster > 0 ? splits / cluster : 0;
    const int64_t need_ws = n_clusters > 1 ? units * (hkv / 2) * n_clusters * verify_attn_rows(kind) * kPart : 0;
    RuntimeCheck(ws_size.unwrap() >= need_ws && counters.unwrap() >= units * (hkv / 2) * cluster,
                 "verify attention: workspace too small");
    const VerifyAttnParams prm{
        .qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        .cache_seqlens = static_cast<const int*>(cache_seqlens.data_ptr()),
        .page_table = static_cast<const int*>(page_table.data_ptr()),
        .cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr()),
        .k_cache = static_cast<uint8_t*>(k_cache.data_ptr()),
        .v_cache = static_cast<uint8_t*>(v_cache.data_ptr()),
        .cos_sin = cos_sin.has_value() ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr,
        .ws = static_cast<float*>(ws.data_ptr()),
        .counter = static_cast<int*>(counter.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .pt_stride = page_table.stride(0),
        .max_keys = static_cast<int>(width.unwrap()),
        .window = static_cast<int>(window),
        .kps = static_cast<int>(kps),
        .subs = static_cast<int>(subs),
        .hq = static_cast<int>(hq),
        .hkv = static_cast<int>(hkv),
        .q_mult = static_cast<float>(softmax_scale * kLog2e),
        .eps = static_cast<float>(eps),
    };
    const auto dev = device.unwrap();
    const bool o32 = slots.unwrap() * hkv * kD <= (int64_t(1) << 32);
    const int rc = verify_attn_run(prm, static_cast<int>(b), static_cast<int>(kind), static_cast<int>(splits),
                                   static_cast<int>(cluster), pdl != 0, o32,
                                   static_cast<cudaStream_t>(TVMFFIEnvGetStream(dev.device_type, dev.device_id)));
    RuntimeCheck(rc == 0, "verify attention launch failed: ", rc);
}

/// \brief How many clusters of `cluster` CTAs of a kind fit on the device at once.
int64_t muse_verify_attention_clusters(int64_t kind, int64_t cluster) {
    return verify_attn_active_clusters(static_cast<int>(kind), static_cast<int>(cluster));
}

}  // namespace sglang
#endif
