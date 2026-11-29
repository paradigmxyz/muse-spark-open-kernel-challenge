// SPDX-License-Identifier: Apache-2.0
// Verify-step experts (T <= 256) on the K256 bank: route, two streamed GEMMs, Marlin-rounded y.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int kConsumers = 4;
constexpr int kSteps = 16;
constexpr int kChunkK = 16 * kSteps;
constexpr int kCodeBytes = kConsumers * kSteps * 32 * 4;
constexpr int kScaleBytes = kConsumers * kSteps * 16;
constexpr int kChunkBytes = kCodeBytes + kScaleBytes;
constexpr int kExperts = 32;
constexpr int kWidth = 4096;
constexpr int kChunks = kWidth / kChunkK;
constexpr int kHotPairs = 32;
constexpr int64_t kScratchElements = (int64_t)(8 * 256 + kExperts * 128) * kChunks * (kChunkK + 8);
template <int RB>
constexpr int kWg3Regs = RB == 4 ? 112 : 104;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
                 " mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}"
                 :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void mma(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
        " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template <int N>
__device__ __forceinline__ void consumers_sync() {
    asm volatile("bar.sync 1, %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ int ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <int HI>
__device__ __forceinline__ uint32_t mul_splat(uint32_t a, uint32_t s) {
    const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                     HI ? __high2bfloat162(sv) : __low2bfloat162(sv));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ __nv_bfloat16 silu_mul(float gate, float up) {
    float result;
    asm("{ .reg .f32 v; "
        "mul.ftz.f32 v, %1, 0fBFB8AA3B; "  // -log2(e)
        "ex2.approx.ftz.f32 v, v; "
        "add.ftz.f32 v, v, 0f3F800000; "
        "div.approx.ftz.f32 v, %1, v; "
        "mul.ftz.f32 %0, %2, v; }"
        : "=f"(result) : "f"(gate), "f"(up));
    return __float2bfloat16_rn(result);
}

template <int N>
struct Int {
    static constexpr int value = N;
};

__device__ __forceinline__ uint32_t scale_pair(uint32_t w, int odd) {
    return __byte_perm(w, 0, odd ? 0x4342 : 0x4140) * 16u + 0x77007700u;
}

__device__ __forceinline__ uint4 decode_fp4(uint32_t q, uint32_t s) {
    constexpr uint32_t kMask = 0x81C081C0u;
    uint4 a;
    a.x = mul_splat<0>(q & kMask, s);
    a.y = mul_splat<1>(__funnelshift_r(q, q, 3) & kMask, s);
    a.z = mul_splat<0>(__funnelshift_r(q, q, 6) & kMask, s);
    a.w = mul_splat<1>(((q & 0x001B001Bu) * 0x8A0u) & kMask, s);
    return a;
}

constexpr int kWarpBytes = kChunkBytes / kConsumers;
__device__ __forceinline__ uint4 chunk_codes(const char* chunk, int rg, int g, int lane) {
    return reinterpret_cast<const uint4*>(chunk + rg * kWarpBytes)[g * 32 + lane];
}
__device__ __forceinline__ uint4 chunk_scales(const char* chunk, int rg, int gid, int h) {
    return reinterpret_cast<const uint4*>(chunk + rg * kWarpBytes + 2048 + 32 * gid)[h];
}

template <int N>
__device__ void wgmma_rs(float* d, const uint4& a, uint64_t desc);
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <>
__device__ __forceinline__ void wgmma_rs<16>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},"
                 " {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<32>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
                 " {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<48>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %29, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},"
                 " {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                   "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<64>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
                 " {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                   "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                   "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
#endif

__global__ void route_kernel(const int* __restrict__ topk_ids, int m, int local_start, int* cnt, int* off,
                             int* pair_tok, int* tok_pair, int* slot_of, int* ready, int ready_tile) {
    __shared__ int s_cnt[kExperts], s_off[kExperts + 1], s_ready, s_warp[32][kExperts];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    if (threadIdx.x < kExperts) s_cnt[threadIdx.x] = 0;
    pdl_wait();
    pdl_trigger();
    __syncthreads();
    for (int i0 = 0; i0 < 8 * m; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = i < 8 * m ? topk_ids[i] - local_start : -1;
        if (e >= kExperts) e = -1;
        const unsigned peers = __match_any_sync(~0u, e);
        for (int k = lane; k < kExperts; k += 32) s_warp[warp][k] = 0;
        __syncwarp();
        if (e >= 0 && lane == __ffs(peers) - 1) s_warp[warp][e] = __popc(peers);
        __syncthreads();
        if (threadIdx.x < kExperts) {
            int acc = s_cnt[threadIdx.x];
            for (int w = 0; w < warps; ++w) {
                const int v = s_warp[w][threadIdx.x];
                s_warp[w][threadIdx.x] = acc;
                acc += v;
            }
            s_cnt[threadIdx.x] = acc;
        }
        __syncthreads();
        if (i < 8 * m) tok_pair[i] = e >= 0 ? s_warp[warp][e] + __popc(peers & ((1u << lane) - 1)) : -1;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int acc = 0, tiles = kExperts;
        for (int e = 0; e < kExperts; ++e) {
            s_off[e] = acc, acc += s_cnt[e];
            if (ready && s_cnt[e] > 8) tiles += (s_cnt[e] + ready_tile - 1) / ready_tile;
        }
        s_off[kExperts] = acc;
        s_ready = ready ? tiles * kChunks * 8 : 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < s_ready; i += blockDim.x) ready[i] = 0;
    if (threadIdx.x <= kExperts) {
        off[threadIdx.x] = s_off[threadIdx.x];
        if (threadIdx.x < kExperts) cnt[threadIdx.x] = s_cnt[threadIdx.x];
    }
    for (int i = threadIdx.x; i < 8 * m; i += blockDim.x) {
        const int e = topk_ids[i] - local_start;
        if (e >= 0 && e < kExperts) {
            const int p = s_off[e] + tok_pair[i];
            tok_pair[i] = p;
            pair_tok[p] = i / 8;
            slot_of[p] = i;
        }
    }
}

template <int MODE, int MT, int CPS, int RB, int WG, bool XP, bool READY = false, int CLASS = 0>
__global__ void __launch_bounds__(32 * (WG == 3 ? kConsumers * RB + 4 : 1 + kConsumers),
                                  CLASS == 1 ? 7 : WG == 3 && RB == 2 ? 2 : 1)
gemm_kernel(const char* __restrict__ w, const float* __restrict__ gscale, const __nv_bfloat16* __restrict__ x,
            __nv_bfloat16* __restrict__ out, const int* __restrict__ slot_of, const int* __restrict__ cnt,
            const int* __restrict__ off, const int* __restrict__ pair_tok, int* __restrict__ ready, int stages) {
    constexpr bool kReady = READY && WG == 0 && RB == 1 && (MT >= 2 || CLASS == 1);
    static_assert(RB == 1 || (CPS == 1 && MT >= 4), "row blocks per item with one chunk a stage");
    static_assert((WG == 0 && RB == 1) || (WG == 3 && RB > 1), "row blocks per item run on wgmma, in core matrices");
    static_assert(WG == 0 || MODE == 2 || XP, "wgmma's gemm1 takes its x gathered");
    constexpr int kCWarps = kConsumers * (WG == 3 ? RB : 1);
    constexpr int kCThreads = 32 * kCWarps;
    constexpr int kTile = 8 * MT;
    constexpr int kRowBlocks = MODE == 1 ? kWidth / 32 : kWidth / 64, kBlocks = kRowBlocks / RB;
    constexpr int kUnits = kChunks / CPS, kUnitBytes = CPS * kChunkBytes, kWBytes = RB * kUnitBytes;
    constexpr bool kCore = RB > 1;
    constexpr int kXs = kChunkK + 8, kXRowBytes = 2 * kXs;
    constexpr int kXBytes = kCore ? kTile * 2 * kChunkK : kTile * kXRowBytes;
    constexpr int kStage = kWBytes + CPS * kXBytes;
    extern __shared__ __align__(128) char smem[];
    __shared__ int item_end[kExperts], tile_end[kExperts], s_cnt[kExperts], s_off[kExperts];
    __shared__ float s_gs[kExperts];
    char* ring = smem;
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + stages * kStage);
    uint64_t* empty = full + stages;
    uint64_t* fullx = empty + stages;
    uint64_t* emptyx = fullx + stages;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (MODE == 1 && CLASS != 1 && CLASS != 4) pdl_wait();
    pdl_trigger();
    if (warp == 0) {
        const int raw = cnt[lane];
        const int c = CLASS == 1 ? (raw <= 8 ? raw : 0) : CLASS == 3 ? (raw > kHotPairs ? raw : 0)
                      : CLASS == 4 ? (raw > 8 && raw <= kHotPairs ? raw : 0) : raw;
        s_cnt[lane] = c, s_off[lane] = off[lane], s_gs[lane] = gscale[lane];
        int tiles = (c + kTile - 1) / kTile;
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(~0u, tiles, d);
            if (lane >= d) tiles += v;
        }
        tile_end[lane] = tiles;
        item_end[lane] = tiles * kBlocks;
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < stages; ++s) {
            mbar_init(&full[s], WG == 3 ? 1 : MODE == 1 && !XP ? 33 : 2);
            if (WG == 3) mbar_init(&fullx[s], 1);
            mbar_init(&empty[s], kCWarps);
            if (WG == 3) mbar_init(&emptyx[s], kCWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int my_item_end = item_end[lane];
    const int total = item_end[kExperts - 1];
    const int n_mine = (blockIdx.x < total ? (total - 1 - blockIdx.x) / gridDim.x + 1 : 0) * kUnits;
    auto chunk_at = [&](int pos) -> int {
        return (int)(blockIdx.x + pos / kUnits * gridDim.x) * kUnits + pos % kUnits;
    };

    auto item = [&](int i, int& e, int& n_tok, int& p0, int& blk, int& tid) {
        e = __popc(__ballot_sync(0xffffffffu, my_item_end <= i));
        const int local = i - (e ? item_end[e - 1] : 0), tile = local / kBlocks;
        blk = local % kBlocks;
        p0 = s_off[e] + tile * kTile;
        n_tok = min(kTile, s_cnt[e] - tile * kTile);
        tid = (e ? tile_end[e - 1] : 0) + tile;
    };

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    if constexpr (WG == 3) {
        if (warp >= kCWarps)
            asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        else
            asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(kWg3Regs<RB>) : "memory");
    }
#endif
    if (WG == 3 && warp >= kCWarps) {
        if (warp >= kCWarps + 2) return;
        const bool wside = warp == kCWarps;
        if (!wside && MODE == 2) pdl_wait();
        int s = 0, round = 0, cur = -1, e = 0, n_tok = 0, p0 = 0, blk = 0, tid = 0;
        for (int pos = 0; pos < n_mine; ++pos) {
            const int c = chunk_at(pos), i = c / kUnits, cc = c % kUnits;
            if (i != cur) item(i, e, n_tok, p0, blk, tid), cur = i;
            char* stage = ring + s * kStage;
            if (round > 0) mbar_wait(wside ? &empty[s] : &emptyx[s], (round - 1) & 1);
            const char* src = wside ? w + (((int64_t)e * kRowBlocks + blk * RB) * kChunks + cc) * kChunkBytes
                                    : reinterpret_cast<const char*>(x + ((int64_t)tid * kChunks + cc) * kTile * kChunkK);
            const int bytes = wside ? kChunkBytes : (n_tok + 7) / 8 * 8 * 2 * kChunkK;
            uint64_t* bar = wside ? &full[s] : &fullx[s];
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(smem_u32(bar)), "r"(wside ? kWBytes : bytes) : "memory");
                for (int rb = 0; rb < (wside ? RB : 1); ++rb)
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1], %2, [%3];"
                                 :: "r"(smem_u32(stage + (wside ? rb * kChunkBytes : kWBytes))),
                                    "l"(src + (int64_t)rb * kChunks * kChunkBytes), "r"(bytes), "r"(smem_u32(bar))
                                 : "memory");
            }
            if (++s == stages) s = 0, ++round;
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }
    if (warp == kCWarps) {
        auto load_w = [&](char* stage, uint64_t* bar, const char* src) {
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(smem_u32(bar)), "r"(kWBytes) : "memory");
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1], %2, [%3];"
                                 :: "r"(smem_u32(stage + rb * kUnitBytes)), "l"(src + (int64_t)rb * kChunks * kChunkBytes),
                                    "r"(kUnitBytes), "r"(smem_u32(bar)) : "memory");
            }
        };
        auto chunk_w = [&](int c) {
            int e, n, p0, blk, tid;
            item(c / kUnits, e, n, p0, blk, tid);
            return w + (((int64_t)e * kRowBlocks + blk * RB) * kChunks + c % kUnits * CPS) * kChunkBytes;
        };
        int ahead = 0;
        if (MODE == 2) {
            for (; ahead < stages && ahead < n_mine; ++ahead)
                load_w(ring + ahead * kStage, &full[ahead], chunk_w(chunk_at(ahead)));
            if constexpr (!(kReady && MODE == 2)) pdl_wait();
        }
        int s = 0, round = 0, cur = -1, n_tok = 0, tid = 0, row[4] = {};
        const char* src = nullptr;
        for (int pos = 0; pos < n_mine; ++pos) {
            const int c = chunk_at(pos), i = c / kUnits, cc = c % kUnits;
            if (i != cur) {
                int e, p0, blk;
                item(i, e, n_tok, p0, blk, tid);
                cur = i;
                src = w + ((int64_t)e * kRowBlocks + blk * RB) * kChunks * kChunkBytes;
                if constexpr (MODE == 1) {
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                        if (32 * q < kTile) row[q] = 32 * q + lane < n_tok ? pair_tok[p0 + 32 * q + lane] : 0;
                }
            }
            char* stage = ring + s * kStage;
            if (pos >= ahead) {
                if (round > 0) mbar_wait(&empty[s], (round - 1) & 1);
                load_w(stage, &full[s], src + (int64_t)cc * kUnitBytes);
            }
            if constexpr (kReady && MODE == 2) {
                if (lane < 8 * CPS) {
                    const int* flag = ready + (tid * kChunks + cc * CPS) * 8 + lane;
                    while (ld_acquire(flag) == 0) __nanosleep(32);
                }
                __syncwarp();
#if __CUDA_ARCH__ >= 900
                if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
            }
            char* xs = stage + kWBytes;
            if (MODE == 1 && !XP) {
                for (int t = 0; t < n_tok; ++t) {
                    const int held = t < 64 ? (t < 32 ? row[0] : row[1]) : (t < 96 ? row[2] : row[3]);
                    const __nv_bfloat16* xr = x + (int64_t)__shfl_sync(~0u, held, t & 31) * kWidth + cc * CPS * kChunkK;
#pragma unroll
                    for (int j = 0; j < CPS; ++j)
                        copy16(xs + (j * kTile + t) * kXRowBytes + 16 * lane, xr + j * kChunkK + 8 * lane);
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(smem_u32(&full[s])) : "memory");
                if (++s == stages) s = 0, ++round;
                continue;
            }
            constexpr int64_t kTileElems = kCore ? (int64_t)kTile * kChunkK : (int64_t)kTile * kXs;
            const __nv_bfloat16* xr = x + ((int64_t)tid * kChunks + cc * CPS) * kTileElems;
            const int x_bytes = kCore ? (n_tok + 7) / 8 * 8 * 2 * kChunkK : n_tok * kXRowBytes;
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(smem_u32(&full[s])), "r"(CPS * x_bytes) : "memory");
#pragma unroll
                for (int j = 0; j < CPS; ++j)
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1], %2, [%3];"
                                 :: "r"(smem_u32(xs + j * kXBytes)), "l"(xr + j * kTileElems),
                                    "r"(x_bytes), "r"(smem_u32(&full[s])) : "memory");
            }
            if (++s == stages) s = 0, ++round;
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        if constexpr (kReady && (MODE == 2 || CLASS == 1 || CLASS == 4)) pdl_wait();
        return;
    }

    const int cw = warp, ctid = threadIdx.x, rg = cw % kConsumers;
    const int rbw = WG == 3 ? cw / kConsumers : 0;
    const int gid = lane / 4, tig = lane % 4, lr = lane % 8, lq = lane / 8;
    int s = 0, round = 0;
    for (int pos = 0; pos < n_mine;) {
        int e, n_tok, p0, blk, tid;
        item(chunk_at(pos) / kUnits, e, n_tok, p0, blk, tid);
        const int nt = (n_tok + 7) / 8;
        const bool odd = nt % 2 == 0;
        constexpr int kSets = MT <= 2 ? 2 : 1;
        constexpr int kAccBlocks = WG == 3 ? 1 : RB;
        float accs[kAccBlocks][MT][4] = {}, acc_odd[MT][4] = {};
        float (&acc)[MT][4] = accs[0];
        for (const int stop = pos + kUnits; pos < stop; ++pos) {
            mbar_wait(&full[s], round & 1);
            const char* stage = ring + s * kStage;
            [[maybe_unused]] uint4 wq[4], wsc[2];
            if constexpr (WG == 3) {
                const char* wb = stage + rbw * kChunkBytes;
#pragma unroll
                for (int g = 0; g < 4; ++g) wq[g] = chunk_codes(wb, rg, g, lane);
#pragma unroll
                for (int h = 0; h < 2; ++h) wsc[h] = chunk_scales(wb, rg, gid, h);
                __syncwarp();
                if (lane == 0) mbar_arrive(&empty[s]);
                mbar_wait(&fullx[s], round & 1);
            }
            auto unit = [&](auto nh) {
                [[maybe_unused]] constexpr int NH = decltype(nh)::value;
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
                if constexpr (WG == 3) {
                    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(stage + kWBytes);
                    const uint64_t desc = (uint64_t)((smem_u32(xs) & 0x3FFFF) >> 4) | (uint64_t)(128 >> 4) << 16
                                          | (uint64_t)(4096 >> 4) << 32;
#pragma unroll
                    for (int g = 0; g < kSteps / 4; ++g) {
                        uint4 a[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                            a[u] = decode_fp4(word(wq[g], u), scale_pair(word(wsc[g / 2], (4 * g + u) % 8 / 2), u & 1));
                        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
                        for (int u = 0; u < 4; ++u) wgmma_rs<16 * NH>(&accs[0][0][0], a[u], desc + 16 * (4 * g + u));
                        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                    }
                    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                    return;
                }
#endif
                uint32_t sb;
                asm volatile("mov.u32 %0, %1;" : "=r"(sb) : "r"(smem_u32(stage)) : "memory");
                auto load1 = [](uint32_t addr) {
                    uint32_t v;
                    asm("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr));
                    return v;
                };
                auto load4 = [](uint32_t addr) {
                    uint4 v;
                    asm("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
                    return v;
                };
                auto load_x4 = [](uint32_t (&v)[4], uint32_t addr) {
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
                };
                auto run_chunk = [&](auto full) {
                    constexpr bool kFull = decltype(full)::value != 0;
                    constexpr int kPairs = kFull ? NH : NH - 1;
                    constexpr int kActive = kFull ? 2 * NH : 2 * NH - 1;
#pragma unroll
                    for (int j = 0; j < CPS; ++j) {
                        const uint32_t cp = sb + j * kChunkBytes + rg * kWarpBytes + 16 * lane;
                        const uint32_t sp = sb + j * kChunkBytes + rg * kWarpBytes + 2048 + 4 * (lane + (lane & ~3));
                        const uint32_t sw0 = load1(sp);
                        const uint32_t sw1 = load1(sp + 16);
                        const uint4 local_sc = {scale_pair(sw0, 0), scale_pair(sw0, 1), scale_pair(sw1, 0),
                                                scale_pair(sw1, 1)};
                        const uint32_t xb = sb + kUnitBytes + 2 * j * kTile * kXs;
                        const uint32_t pair_x = xb + 2 * (((lq >> 1) * 8 + lr) * kXs + (lq & 1) * 8);
                        const uint32_t tail_x = xb + 2 * ((16 * (NH - 1) + lr) * kXs + lq * 8);
                        [[maybe_unused]] uint32_t tail_b[4];
#pragma unroll
                        for (int g = 0; g < kSteps / 4; ++g) {
                            const uint4 q = load4(cp + 512 * g);
                            const uint32_t se = g < 2 ? local_sc.x : local_sc.z;
                            const uint32_t so = g < 2 ? local_sc.y : local_sc.w;
                            const int src = 2 * (g & 1);
                            const uint4 sc = {__shfl_sync(0xffffffffu, se, src, 4), __shfl_sync(0xffffffffu, so, src, 4),
                                              __shfl_sync(0xffffffffu, se, src + 1, 4),
                                              __shfl_sync(0xffffffffu, so, src + 1, 4)};
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const int step = 4 * g + u;
                                if constexpr (!kFull) {
                                    if ((step & 1) == 0) load_x4(tail_b, tail_x + 32 * step);
                                }
                                const uint4 a = decode_fp4(word(q, u), word(sc, u));
                                float (&d)[MT][4] = kSets == 2 && (step & 1) ? acc_odd : acc;
#pragma unroll
                                for (int h = 0; h < kPairs; ++h) {
                                    uint32_t b[4];
                                    load_x4(b, pair_x + 32 * h * kXs + 32 * step);
                                    mma(d[2 * h], a, b[0], b[1]);
                                    mma(d[2 * h + 1], a, b[2], b[3]);
                                }
                                if constexpr (!kFull) {
                                    mma(d[2 * (NH - 1)], a, tail_b[2 * (step & 1)], tail_b[2 * (step & 1) + 1]);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < kActive; ++t) {
                        if constexpr (kSets == 2) {
                            asm volatile("" :: "f"(acc[t][0]), "f"(acc[t][1]), "f"(acc[t][2]), "f"(acc[t][3]),
                                         "f"(acc_odd[t][0]), "f"(acc_odd[t][1]), "f"(acc_odd[t][2]), "f"(acc_odd[t][3])
                                         : "memory");
                        } else {
                            asm volatile("" :: "f"(acc[t][0]), "f"(acc[t][1]), "f"(acc[t][2]), "f"(acc[t][3])
                                         : "memory");
                        }
                    }
                };
                if constexpr (MT == 1) {
                    run_chunk(Int<0>{});
                } else {
                    if (odd) run_chunk(Int<1>{});
                    else run_chunk(Int<0>{});
                }
            };
            if constexpr (MT <= 2) {
                unit(Int<1>{});
            } else if constexpr (MT == 4) {
                if (nt > 2) unit(Int<2>{});
                else unit(Int<1>{});
            } else {
                static_assert(MT == 8, "plans use tiles of 1, 2, 4 or 8 n8 tiles");
                switch ((nt + 1) / 2) {
                    case 1: unit(Int<1>{}); break;
                    case 2: unit(Int<2>{}); break;
                    case 3: unit(Int<3>{}); break;
                    default: unit(Int<4>{}); break;
                }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(WG == 3 ? &emptyx[s] : &empty[s]);
            if (++s == stages) s = 0, ++round;
        }
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[t][q] += acc_odd[t][q];

        const float gsc = s_gs[e];
        auto stock = [gsc](float a) { return __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(256.f * a)) * gsc)); };
        if constexpr (MODE == 1) {
#pragma unroll
            for (int ib = 0; ib < kAccBlocks; ++ib) {
                const int rb = WG == 3 ? rbw : ib;
                const int r = (blk * RB + rb) * 32 + rg * 8 + gid;
                __nv_bfloat16* o = kCore ? out + ((int64_t)tid * kChunks + r / kChunkK) * kTile * kChunkK
                                               + r % kChunkK / 8 * 64 + r % 8
                                         : out + (((int64_t)tid * kChunks + r / kChunkK) * kTile) * kXs + r % kChunkK;
#pragma unroll
                for (int t = 0; t < MT; ++t)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int tok = 8 * t + 2 * tig + j;
                        const float g = stock(accs[ib][t][j]), u = stock(accs[ib][t][2 + j]);
                        if (tok < n_tok) o[kCore ? tok / 8 * 32 * 64 + tok % 8 * 8 : tok * kXs] = silu_mul(g, u);
                    }
            }
            if constexpr (kReady) {
#if __CUDA_ARCH__ >= 900
                asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
                consumers_sync<kCThreads>();
                if (ctid == 0) asm volatile("st.release.gpu.global.u32 [%0], 1;" :: "l"(ready + tid * kChunks * 8 + blk)
                                            : "memory");
            }
        } else {
#pragma unroll
            for (int ib = 0; ib < kAccBlocks; ++ib) {
                const int rb = WG == 3 ? rbw : ib;
                const int r = (blk * RB + rb) * 64 + rg * 16 + gid;
#pragma unroll
                for (int t = 0; t < MT; ++t)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int tok = 8 * t + 2 * tig + j;
                        if (tok < n_tok) {
                            __nv_bfloat16* o = out + (int64_t)slot_of[p0 + tok] * kWidth + r;
                            o[0] = __float2bfloat16_rn(stock(accs[ib][t][j]));
                            o[8] = __float2bfloat16_rn(stock(accs[ib][t][2 + j]));
                        }
                    }
            }
        }
    }
    if constexpr (kReady && (MODE == 2 || CLASS == 1 || CLASS == 4)) pdl_wait();
}

__global__ void gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ cnt,
                              const int* __restrict__ off, const int* __restrict__ pair_tok, int tile,
                              __nv_bfloat16* __restrict__ xg, int core) {
    pdl_wait();
    pdl_trigger();
    const int p = blockIdx.x;
    if (p >= off[kExperts]) return;
    __shared__ int s_tid, s_row;
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x, c = cnt[lane], o = off[lane];
        int tiles = (c + tile - 1) / tile;
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(~0u, tiles, d);
            if (lane >= d) tiles += v;
        }
        if (p >= o && p < o + c) {
            s_tid = tiles - (c + tile - 1) / tile + (p - o) / tile;
            s_row = (p - o) % tile;
        }
    }
    __syncthreads();
    const uint4* src = reinterpret_cast<const uint4*>(x + (int64_t)pair_tok[p] * kWidth);
    for (int v = threadIdx.x; v < kWidth / 8; v += blockDim.x) {
        const int64_t block = (int64_t)s_tid * kChunks + v / (kChunkK / 8);
        if (core)
            reinterpret_cast<uint4*>(xg + block * tile * kChunkK + s_row / 8 * 32 * 64 + s_row % 8 * 8)[v % (kChunkK / 8) * 8] = src[v];
        else
            reinterpret_cast<uint4*>(xg + (block * tile + s_row) * (kChunkK + 8))[v % (kChunkK / 8)] = src[v];
    }
}

__global__ void gather_classes_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ cnt,
                                      const int* __restrict__ off, const int* __restrict__ pair_tok, int wide_tile,
                                      __nv_bfloat16* __restrict__ xg, int64_t hot_base) {
    pdl_wait();
    pdl_trigger();
    const int p = blockIdx.x;
    if (p >= off[kExperts]) return;
    __shared__ int s_tid, s_row, s_cls;
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x, c = cnt[lane], o = off[lane];
        const int cls = c <= 8 ? 0 : hot_base && c > kHotPairs ? 2 : 1;
        const int tile = cls == 0 ? 8 : cls == 1 ? wide_tile : 64;
        int n[3] = {cls == 0 && c > 0, cls == 1 ? (c + tile - 1) / tile : 0, cls == 2 ? (c + tile - 1) / tile : 0};
        for (int d = 1; d < 32; d <<= 1)
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int v = __shfl_up_sync(~0u, n[k], d);
                if (lane >= d) n[k] += v;
            }
        if (p >= o && p < o + c) {
            s_cls = cls;
            s_tid = n[cls] - (c + tile - 1) / tile + (p - o) / tile;
            s_row = (p - o) % tile;
        }
    }
    __syncthreads();
    const uint4* src = reinterpret_cast<const uint4*>(x + (int64_t)pair_tok[p] * kWidth);
    if (s_cls == 2) {
        for (int v = threadIdx.x; v < kWidth / 8; v += blockDim.x) {
            const int64_t block = (int64_t)s_tid * kChunks + v / (kChunkK / 8);
            reinterpret_cast<uint4*>(xg + hot_base + block * 64 * kChunkK + s_row / 8 * 32 * 64 + s_row % 8 * 8)
                [v % (kChunkK / 8) * 8] = src[v];
        }
        return;
    }
    const int tile = s_cls == 0 ? 8 : wide_tile;
    __nv_bfloat16* dst = s_cls == 0 ? xg : xg + (int64_t)kExperts * 8 * kChunks * (kChunkK + 8);
    for (int v = threadIdx.x; v < kWidth / 8; v += blockDim.x) {
        const int64_t block = (int64_t)s_tid * kChunks + v / (kChunkK / 8);
        reinterpret_cast<uint4*>(dst + (block * tile + s_row) * (kChunkK + 8))[v % (kChunkK / 8)] = src[v];
    }
}

template <typename... Params, typename... Args>
int launch(bool pdl, void (*kernel)(Params...), int grid, int block, int smem, cudaStream_t stream,
           Args... args) {
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return static_cast<int>(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

template <int MODE, int MT, int CPS, int RB, int WG, bool XP, bool READY = false, int CLASS = 0>
int launch_gemm(int grid, int stages, const void* w, const float* gs, const void* x, void* out, const int* slot_of,
                const int* cnt, const int* off, const int* pair_tok, int* ready, bool pdl, cudaStream_t stream) {
    constexpr int kThreads = 32 * (WG == 3 ? kConsumers * RB + 4 : 1 + kConsumers);
    constexpr auto kernel = gemm_kernel<MODE, MT, CPS, RB, WG, XP, READY, CLASS>;
    const int smem = stages * (RB * CPS * kChunkBytes + CPS * 8 * MT * 2 * (kChunkK + (RB > 1 ? 0 : 8)))
                     + (WG == 3 ? 32 : 16) * stages;
    static int smem_max = 0, smem_set = 0;
    if (!smem_max) {
        int device;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    }
    if (smem + 1024 > smem_max) return -2;
    if (smem > smem_set) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if constexpr (CLASS == 1) cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        smem_set = smem;
    }
    if constexpr (WG == 3) {
        static int pool_ok = -1;
        if (pool_ok < 0) {
            cudaFuncAttributes attr;
            int device, major = 0;
            cudaGetDevice(&device);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
            pool_ok = cudaFuncGetAttributes(&attr, kernel) == cudaSuccess
                      && (major != 9 || attr.numRegs * kThreads >= 128 * (RB * kWg3Regs<RB> + 32));
            cudaGetLastError();
        }
        if (!pool_ok) return -1;
    }
    return launch(pdl, kernel, grid, kThreads, smem, stream, w, gs, x, out, slot_of, cnt, off, pair_tok, ready, stages);
}

__device__ __forceinline__ uint32_t repack_pair(uint32_t byte) {
    auto tiny = [](uint32_t c) { return ((c & 7) << 6) | ((c & 8) << 12); };
    return tiny(byte & 15) | (tiny(byte >> 4) << 16);
}

__device__ __forceinline__ uint32_t repack_special(uint32_t c) {
    return ((0x3928B1A0u >> (4 * (c & 7))) & 15) | ((c & 8) << 1);
}

__global__ void repack_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sf,
                              uint32_t* __restrict__ bank, int experts, int rows, int swiglu, int* __restrict__ counts) {
    const int blocks = rows / 64;
    const int64_t words = (int64_t)experts * blocks * kChunks * (kChunkBytes / 4);
    int low = 0, bad = 0;
    for (int64_t wi = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; wi < words; wi += (int64_t)gridDim.x * blockDim.x) {
        const int64_t piece = wi / (kChunkBytes / 4), eb = piece / kChunks;
        const int in = static_cast<int>(wi % (kChunkBytes / 4)), warp = in / (kWarpBytes / 4), r = in % (kWarpBytes / 4);
        const int s = static_cast<int>(piece % kChunks), b = static_cast<int>(eb % blocks);
        const int64_t e = eb / blocks;
        auto logical = [&](int rr) {
            const int p = 64 * b + 16 * warp + rr;
            return swiglu ? (p & 8 ? rows / 2 : 0) + 8 * (p >> 4) + (p & 7) : p;
        };
        const uint8_t* cb = codes + e * rows * (kWidth / 2);
        const uint8_t* sb = sf + e * rows * (kWidth / 16);
        uint32_t v = 0;
        if (r < 512) {
            const int g = r >> 7, lane = (r >> 2) & 31, step = 4 * g + (r & 3), gid = lane >> 2, tig = lane & 3;
            const int r0 = logical(gid), r1 = logical(gid + 8), sc = kSteps * s + step;
            const int byte = (kChunkK * s + 16 * step + 2 * tig) / 2;
            const bool z0 = sb[(int64_t)r0 * (kWidth / 16) + sc] < 0x08, z1 = sb[(int64_t)r1 * (kWidth / 16) + sc] < 0x08;
            const uint32_t a0 = z0 ? 0 : cb[(int64_t)r0 * (kWidth / 2) + byte];
            const uint32_t a1 = z1 ? 0 : cb[(int64_t)r1 * (kWidth / 2) + byte];
            const uint32_t a2 = z0 ? 0 : cb[(int64_t)r0 * (kWidth / 2) + byte + 4];
            const uint32_t a3 = z1 ? 0 : cb[(int64_t)r1 * (kWidth / 2) + byte + 4];
            v = repack_pair(a0) | __funnelshift_l(repack_pair(a1), repack_pair(a1), 3)
                | __funnelshift_l(repack_pair(a2), repack_pair(a2), 6) | repack_special(a3 & 15)
                | (repack_special(a3 >> 4) << 16);
        } else {
            for (int k = 0; k < 4; ++k) {
                const int bi = 4 * (r - 512) + k, gid = bi >> 5, step = (bi & 31) >> 1, h = bi & 1;
                const uint32_t x = sb[(int64_t)logical(gid + 8 * h) * (kWidth / 16) + kSteps * s + step];
                low += x < 0x08;
                bad += (x & 0x80) || (x & 0x7F) == 0x7F;
                v |= x << (8 * k);
            }
        }
        bank[wi] = v;
    }
    if (low) atomicAdd(&counts[0], low);
    if (bad) atomicAdd(&counts[1], bad);
}

}  // namespace

extern "C" int verify_moe_run(const void* w13, const void* w2, const float* gs13, const float* gs2, const void* x,
                              const int* expert_ids, void* y, void* inter, void* xg, int* slot_of, int* route,
                              int* ready, int m, int local_start, int sm_count, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (m < 1 || m > 256 || local_start < 0 || sm_count < 1) return -1;
    constexpr bool pdl = true;
    int* cnt = route;
    int* off = route + 32;
    int* pair_tok = route + 72;
    int* tok_pair = pair_tok + 8 * m;
    int err = 0;
    if (m <= 128) {
        const int grid = 3 * sm_count;
        err = launch(pdl, route_kernel, 1, 1024, 0, s, expert_ids, m, local_start, cnt, off, pair_tok, tok_pair,
                     slot_of, static_cast<int*>(nullptr), 0);
        if (m > 32) {
            if (!err) err = launch(pdl, gather_kernel, 8 * m, 256, 0, s, x, cnt, off, pair_tok, 16, xg, 0);
            if (!err)
                err = launch_gemm<1, 2, 2, 1, 0, true>(grid, 2, w13, gs13, xg, inter, nullptr, cnt, off, pair_tok,
                                                       nullptr, pdl, s);
        } else if (!err) {
            err = launch_gemm<1, 2, 2, 1, 0, false>(grid, 2, w13, gs13, x, inter, nullptr, cnt, off, pair_tok, nullptr,
                                                    pdl, s);
        }
        if (!err)
            err = launch_gemm<2, 2, 2, 1, 0, false>(grid, 2, w2, gs2, inter, y, slot_of, cnt, off, pair_tok, nullptr,
                                                    pdl, s);
        return err;
    }
    const int grid = 4 * sm_count, small_grid = 7 * sm_count;
    int* ready_large = ready + kExperts * kChunks * 8;
    constexpr int64_t small = (int64_t)kExperts * 8 * kChunks * (kChunkK + 8);
    constexpr int64_t hot_base = small + (int64_t)kExperts * kHotPairs * kChunks * (kChunkK + 8);
    static_assert(hot_base + (int64_t)(8 * 256 + 63 * kExperts) / 64 * 64 * kChunks * kChunkK <= kScratchElements,
                  "the scratch holds the hot experts' tiles at their most");
    auto* inter_s = static_cast<__nv_bfloat16*>(inter);
    auto* xg_s = static_cast<__nv_bfloat16*>(xg);
    err = launch(pdl, route_kernel, 1, 1024, 0, s, expert_ids, m, local_start, cnt, off, pair_tok, tok_pair, slot_of,
                 ready, 32);
    if (!err)
        err = launch(pdl, gather_classes_kernel, 8 * m, 256, 0, s, static_cast<const __nv_bfloat16*>(x), cnt, off,
                     pair_tok, 32, xg_s, hot_base);
    if (!err)
        err = launch_gemm<1, 8, 1, 4, 3, true, false, 3>(sm_count, 2, w13, gs13, xg_s + hot_base, inter_s + hot_base,
                                                         nullptr, cnt, off, pair_tok, nullptr, pdl, s);
    if (!err)
        err = launch_gemm<1, 4, 1, 1, 0, true, true, 4>(grid, 2, w13, gs13, xg_s + small, inter_s + small, nullptr, cnt,
                                                        off, pair_tok, ready_large, pdl, s);
    if (!err)
        err = launch_gemm<1, 1, 1, 1, 0, true, true, 1>(small_grid, 2, w13, gs13, xg_s, inter_s, nullptr, cnt, off,
                                                        pair_tok, ready, pdl, s);
    if (!err)
        err = launch_gemm<2, 8, 1, 4, 3, false, false, 3>(sm_count, 2, w2, gs2, inter_s + hot_base, y, slot_of, cnt, off,
                                                          pair_tok, nullptr, pdl, s);
    if (!err)
        err = launch_gemm<2, 4, 1, 1, 0, false, true, 4>(grid, 2, w2, gs2, inter_s + small, y, slot_of, cnt, off,
                                                         pair_tok, ready_large, pdl, s);
    if (!err)
        err = launch_gemm<2, 1, 1, 1, 0, false, true, 1>(small_grid, 2, w2, gs2, inter_s, y, slot_of, cnt, off, pair_tok,
                                                         ready, pdl, s);
    return err;
}

extern "C" int verify_moe_repack(const void* codes, const void* sf, void* bank, int rows, int swiglu, int* counts,
                                 int sm_count, void* stream) {
    if (rows < 64 || rows % 64 || sm_count < 1) return -1;
    repack_kernel<<<4 * sm_count, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(codes), static_cast<const uint8_t*>(sf), static_cast<uint32_t*>(bank), kExperts,
        rows, swiglu, counts);
    return static_cast<int>(cudaGetLastError());
}

#ifndef VERIFY_MOE_CORE_ONLY
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

void muse_verify_moe(tvm::ffi::TensorView w13, tvm::ffi::TensorView w2, tvm::ffi::TensorView gs13,
                     tvm::ffi::TensorView gs2, tvm::ffi::TensorView x, tvm::ffi::TensorView expert_ids,
                     tvm::ffi::TensorView y, tvm::ffi::TensorView inter, tvm::ffi::TensorView xg,
                     tvm::ffi::TensorView slot_of, tvm::ffi::TensorView route, tvm::ffi::TensorView ready,
                     int64_t local_start, int64_t sm_count) {
    using namespace host;
    SymbolicSize tokens{"tokens"}, scratch{"scratch"}, pairs{"pairs"}, routes{"routes"}, flags{"flags"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({32, 128, 16, 9216}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({32, 64, 16, 9216}).with_dtype<uint8_t>().with_device(device).verify(w2);
    TensorMatcher({32}).with_dtype<fp32_t>().with_device(device).verify(gs13).verify(gs2);
    TensorMatcher({tokens, 4096}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({tokens, 8}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({tokens, 8, 4096}).with_dtype<bf16_t>().with_device(device).verify(y);
    TensorMatcher({scratch}).with_dtype<bf16_t>().with_device(device).verify(inter).verify(xg);
    TensorMatcher({pairs}).with_dtype<int32_t>().with_device(device).verify(slot_of);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(route);
    TensorMatcher({flags}).with_dtype<int32_t>().with_device(device).verify(ready);
    const int m = static_cast<int>(tokens.unwrap());
    RuntimeCheck(1 <= m && m <= 256, "verify MoE takes 1..256 tokens, got ", m);
    RuntimeCheck(0 <= local_start && local_start < (int64_t(1) << 30), "verify MoE: local_start out of range");
    RuntimeCheck(scratch.unwrap() >= kScratchElements, "verify scratch too small");
    RuntimeCheck(pairs.unwrap() >= 8 * m && routes.unwrap() >= 72 + 16 * m, "verify route buffers too small");
    RuntimeCheck(flags.unwrap() >= (2 * kExperts + 8 * 256 / 32) * kChunks * 8, "verify flags too small");
    const auto dev = device.unwrap();
    const int rc = verify_moe_run(w13.data_ptr(), w2.data_ptr(), static_cast<const float*>(gs13.data_ptr()),
        static_cast<const float*>(gs2.data_ptr()), x.data_ptr(), static_cast<const int*>(expert_ids.data_ptr()),
        y.data_ptr(), inter.data_ptr(), xg.data_ptr(), static_cast<int*>(slot_of.data_ptr()),
        static_cast<int*>(route.data_ptr()), static_cast<int*>(ready.data_ptr()), m, static_cast<int>(local_start),
        static_cast<int>(sm_count), TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    RuntimeCheck(rc == 0, "verify MoE launch failed: ", rc);
}

void muse_verify_repack(tvm::ffi::TensorView codes, tvm::ffi::TensorView sf, tvm::ffi::TensorView bank,
                        tvm::ffi::TensorView counts, int64_t swiglu) {
    using namespace host;
    SymbolicSize rows{"rows"}, blocks{"blocks"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({32, rows, 2048}).with_dtype<uint8_t>().with_device(device).verify(codes);
    TensorMatcher({32, rows, 256}).with_dtype<uint8_t>().with_device(device).verify(sf);
    TensorMatcher({32, blocks, 16, 9216}).with_dtype<uint8_t>().with_device(device).verify(bank);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(counts);
    RuntimeCheck(rows.unwrap() % 64 == 0 && blocks.unwrap() * 64 == rows.unwrap(), "bank rows mismatch");
    const auto dev = device.unwrap();
    const int rc = verify_moe_repack(codes.data_ptr(), sf.data_ptr(), bank.data_ptr(), static_cast<int>(rows.unwrap()),
        static_cast<int>(swiglu), static_cast<int*>(counts.data_ptr()),
        static_cast<int>(runtime::get_sm_count(dev.device_id)), TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    RuntimeCheck(rc == 0, "verify MoE repack failed: ", rc);
}

}  // namespace sglang
#endif
