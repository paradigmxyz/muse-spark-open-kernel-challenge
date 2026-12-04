// Prefill MoE (large T) on the single WGS expert image: dequantize once per weight tile into shared memory, then SS
// wgmma with tokens as M. Every byte the producer stores matches a CPU reference of the layout.
//
// Per token slice (launcher muse_spark_prefill_moe.py): the W4A16 module's route (TC = BM, ngroups 1: per-expert M-tile counts, heaviest first)
// -> pm_gather (expert-sorted A rows, KPERM3 k order) -> pm_gemm<1> (w13, SwiGLU, BF16 intermediate at natural P)
// -> pm_gemm<2> (w2, y BF16 + per-16-column sums of squares) -> pm_finalize (the W4A16 finalize_split, y read as BF16).
//
// pm_gemm: one persistent CTA per SM, 384 threads, __launch_bounds__(384, 1) (<= 168 registers, no setmaxnreg).
//   warpgroup 0 = producer: 4 warps; warp w owns NBW = BN / 64 16-row blocks bi = w * NBW + i of the BN-row weight
//     tile. Per 64-k iteration (stage st = kit / 4 of 256 k, load group lg = kit % 4) each lane loads its WGS code
//     word quad (16 B) and, at lg == 0, its stage's scale pair words (8 B) of the served WGS image straight from global (one iteration
//     ahead, in registers), runs WGS's dq4 (DQ7) + PRMT scale + HMUL2 sequence (wgs_seg, bit for bit) and stores the
//     4 bf16x2 registers of each word with one stmatrix.x4 into a 128B-swizzled K-major B stage (BN x 64 BF16).
//     Thread 0 also issues the A stage's TMA (BM x 64 BF16, SW128). fence.proxy.async, then every producer thread
//     arrives on full[s] (count 128; the TMA bytes ride on expect_tx).
//   warpgroups 1, 2 = consumers: each owns BM / 2 rows of the M tile as NSUB = BM / 128 m64 sub-tiles, N = BN, 4 SS
//     wgmma k16 per iteration, FP32 accumulators NSUB * BN / 2 = 128 per thread. One commit group per iteration,
//     wait_group 1, lane 0 of each consumer warp arrives on empty[s] of the previous iteration (count 8).
//     A sub-tile with no valid rows skips its wgmmas but still waits full / arrives empty (phase lockstep).
//   Schedule: static round-robin over tickets (expert rank r heaviest first, then n tile, then m tile innermost, so
//     CTAs running at the same time share the weight tile through L2). Tiles cost the same; no counters to reset.
//   Epilogues (the WGS large path's arithmetic): marlin_out = BF16(BF16(acc * 2^62) * BF16 global scale).
//     GEMM1: image rows of a 16-row block are 8 gate rows then 8 up rows (column-map order) -> inter[pos][P] BF16,
//       P = 8 * (16-row block) + g, v = gt / (1 + expf(-gt)) * up.
//     GEMM2: y[pos][n] BF16 (exact: marlin_out is BF16), ss_part[pos][n / 16] = sum over the 16 columns of
//       (y * (1 + w))^2 in FP32 (fixed order).
//   Rows past the expert's count (other experts' rows or stale scratch) are computed and never stored.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace pm {

constexpr int K_DIM = 4096, NTILES = K_DIM / 16, MAX_LOCAL = 32;
constexpr int META_CNT = 0, META_OFF = 32, META_ORDER = 64, META_CUM = 96;   // the W4A16 route_kernel's meta layout
constexpr int PIECE = 9216, WPB = 2304, NSTG = 16;   // WGS: bytes per (unit, stage, quarter) / per warp, 256-k stages
constexpr int BK = 64, KIT = K_DIM / BK;          // 64 k-iterations per tile
constexpr int NTHREADS = 384;
constexpr float TWO62 = 4611686018427387904.0f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// ------------------------------------------------------------------------------------------- barriers, TMA, wgmma
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n .reg .pred P1;\n LAB_WAIT:\n"
                 " mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 " @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

// K-major, 128B swizzle (layout type 1 << 62), LBO 16 B (unused), SBO 1024 B (8 rows x 128 B); +2 per k16 step (32 B)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
    return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

// @@WGMMA@@  (muse_spark_prefill_moe.py generates wgmma_ss<128> / wgmma_ss<256>: d (+f, N / 2 floats), A / B descriptors, scale-d)

// -------------------------------------------------------------------------------------- WGS decode (wgs_seg)
// DQ7 dq4 (wgs_main.cu:269): one code word -> registers R0..R3 = (row g | row g+8) x (k 0-7 | k 8-15) fragments,
// values e2m1 * 2^-126
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    constexpr uint32_t M = 0x81C081C0u;
    r0 = q & M;
    r1 = (q * 16u) & M;
    r2 = __funnelshift_l(q, q, 10) & M;
    r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float marlin_out(float acc, float gs) { return bf16r(bf16r(acc * TWO62) * gs); }

// 128B-swizzled K-major tile: row n (128 B of 64 k), 16-B chunk kk / 8 XOR (n & 7); tile base 1024-B aligned
__device__ __forceinline__ uint32_t sw128(int n, int kk) { return n * 128 + ((((kk >> 3) ^ n) & 7) << 4) + (kk & 7) * 2; }

// One B stage: NBW blocks of this warp. cw[i] = the 4 code words (k16 steps j) of block i at this load group,
// sc[i] = its stage's 8 scale bytes ([j][h]). Lane L addresses row (L & 7) + 8 ((L >> 3) & 1) of its block, k chunk
// 16 j + 8 (L >> 4) (wgs_layout.stsm_row_addr).
template <int NBW>
__device__ __forceinline__ void produce_stage(uint32_t sB, int warp, int lane, const uint4 (&cw)[NBW], const uint2 (&sc)[NBW]) {
    const int m = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int i = 0; i < NBW; ++i) {
        const int row = 16 * (warp * NBW + i) + rr + 8 * (m & 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? cw[i].x : j == 1 ? cw[i].y : j == 2 ? cw[i].z : cw[i].w;
            uint32_t r0, r1, r2, r3;
            dq4(q, r0, r1, r2, r3);
            const uint32_t sw = j < 2 ? sc[i].x : sc[i].y, sb = (uint32_t)(j & 1) * 2u;
            const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * 16u + 0x5C005C00u;
            stsm_x4(sB + sw128(row, 16 * j + 8 * (m >> 1)), bmul2l(r0, sgp), bmul2h(r1, sgp), bmul2l(r2, sgp), bmul2h(r3, sgp));
        }
    }
}

// WGS piece of 16-row block rb (of the expert's image) at stage st: [unit][stage][quarter][9216 B]; the serving
// piece is [warp wp (4)][2048 B codes [lg][lane][j] | 256 B scales [g][t][j][h]] (muse_spark_wgs_moe.py, _wgs_copy)
__device__ __forceinline__ const uint8_t* wgs_piece(const uint8_t* img_e, int rb, int st) {
    return img_e + ((size_t)((rb >> 4) * NSTG + st) * 4 + ((rb >> 2) & 3)) * PIECE;
}
template <int NBW>
__device__ __forceinline__ void load_words(const uint8_t* img_e, int rb0, int kit, int lane, uint4 (&cw)[NBW], uint2 (&sc)[NBW]) {
    const int st = kit >> 2, lg = kit & 3;
#pragma unroll
    for (int i = 0; i < NBW; ++i) {
        const int rb = rb0 + i, wp = rb & 3;
        const uint8_t* pc = wgs_piece(img_e, rb, st);
        cw[i] = __ldg(reinterpret_cast<const uint4*>(pc + wp * WPB + lg * 512 + lane * 16));
        if (lg == 0) sc[i] = __ldg(reinterpret_cast<const uint2*>(pc + wp * WPB + 2048 + lane * 8));
    }
}

// L2 prefetch of the words load_words reads PF k-iterations later (tuning knob: the register prefetch is one
// iteration, ~0.5 us of MMA, short of an HBM miss)
template <int NBW>
__device__ __forceinline__ void prefetch_words(const uint8_t* img_e, int rb0, int kit, int lane) {
    const int st = kit >> 2, lg = kit & 3;
#pragma unroll
    for (int i = 0; i < NBW; ++i) {
        const int rb = rb0 + i, wp = rb & 3;
        const uint8_t* pc = wgs_piece(img_e, rb, st);
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(pc + wp * WPB + lg * 512 + lane * 16));
        if (lg == 0 && lane < 16) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(pc + wp * WPB + 2048 + lane * 16));
    }
}

template <int N> struct IC { static constexpr int value = N; };   // compile-time int tag (no <type_traits> in .cu)

// ------------------------------------------------------------------------------------------------ tickets
struct Sched { int cnt[MAX_LOCAL], off[MAX_LOCAL], order[MAX_LOCAL], cum[MAX_LOCAL + 1]; };
struct Tile { int e, row0, nvalid, nt; };
__device__ __forceinline__ Tile ticket(const Sched& S, int i, int NT, int BM) {
    int r = 0;
    while (r < MAX_LOCAL - 1 && S.cum[r + 1] * NT <= i) ++r;
    const int e = S.order[r], mt = S.cum[r + 1] - S.cum[r], loc = i - S.cum[r] * NT;
    const int n = loc / mt, m = loc - n * mt;
    Tile t;
    t.e = e; t.row0 = S.off[e] + m * BM; t.nvalid = min(BM, S.cnt[e] - m * BM); t.nt = n;
    return t;
}

// ------------------------------------------------------------------------------------------------ the GEMM
template <int PH, int BN, int NS>
__global__ void __launch_bounds__(NTHREADS, 1)
pm_gemm_kernel(const uint8_t* __restrict__ wimg, size_t img_stride, const float* __restrict__ gs,
               __nv_bfloat16* __restrict__ out, const int* __restrict__ meta, const float* __restrict__ w1,
               float* __restrict__ ss_part, int pf, const __grid_constant__ CUtensorMap tmA)
{
    constexpr int BM = 32768 / BN, NSUB = BM / 128, NBW = BN / 64;
    constexpr int A_BYTES = BM * 128, B_BYTES = BN * 128, STAGE = A_BYTES + B_BYTES;
    constexpr int NT = (PH == 1 ? 2 * K_DIM : K_DIM) / BN;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem + NS * STAGE);   // full[NS], empty[NS]
    __shared__ Sched S;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2;
    if (tid < MAX_LOCAL) {
        S.cnt[tid] = meta[META_CNT + tid]; S.off[tid] = meta[META_OFF + tid];
        S.order[tid] = meta[META_ORDER + tid]; S.cum[tid] = meta[META_CUM + tid];
    }
    if (tid == 0) {
        S.cum[MAX_LOCAL] = meta[META_CUM + MAX_LOCAL];
        for (int s = 0; s < NS; ++s) { mbar_init(smem_u32(bars + s), 128); mbar_init(smem_u32(bars + NS + s), 8); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int total = S.cum[MAX_LOCAL] * NT;
    const uint32_t s0 = smem_u32(smem);
    int it = 0;   // global k-iteration counter: stage it % NS, phase (it / NS) & 1, identical in every warpgroup

    if (wg == 0) {   // ------------------------------------------------------------------ producer
        for (int i = blockIdx.x; i < total; i += gridDim.x) {
            const Tile T = ticket(S, i, NT, BM);
            const uint8_t* img_e = wimg + (size_t)T.e * img_stride;
            const int rb0 = T.nt * (BN / 16) + warp * NBW;
            // register ring of the weight words, PD = NBUF - 1 k-iterations ahead (a 1-iteration lookahead left the
            // producer stalled on L2 latency and the consumers starved, ncu on L1 r0 T16384 real); the k-loop is
            // unrolled by NBUF so every ring index is a compile-time constant
            constexpr int NBUF = 4;
            uint4 cw[NBUF][NBW];
            uint2 scb[NBUF][NBW], sc[NBW];
#pragma unroll
            for (int j = 0; j < NBUF - 1; ++j) load_words<NBW>(img_e, rb0, j, lane, cw[j], scb[j]);
#pragma unroll 1
            for (int kit0 = 0; kit0 < KIT; kit0 += NBUF) {
#pragma unroll
                for (int j = 0; j < NBUF; ++j) {
                    const int kit = kit0 + j;
                    const int s = it % NS;
                    const uint32_t full = smem_u32(bars + s), empty = smem_u32(bars + NS + s);
                    if (kit + NBUF - 1 < KIT)
                        load_words<NBW>(img_e, rb0, kit + NBUF - 1, lane, cw[(j + NBUF - 1) % NBUF], scb[(j + NBUF - 1) % NBUF]);
                    if (pf > 0 && kit + pf < KIT) prefetch_words<NBW>(img_e, rb0, kit + pf, lane);
                    if ((kit & 3) == 0) {
#pragma unroll
                        for (int b = 0; b < NBW; ++b) sc[b] = scb[j][b];   // a stage's first iteration: its scales
                    }
                    mbar_wait(empty, ((it / NS) & 1) ^ 1);
                    if (tid == 0) {
                        mbar_expect_tx(full, A_BYTES);
                        tma_load_2d(s0 + s * STAGE, &tmA, kit * BK, T.row0, full);
                    }
                    produce_stage<NBW>(s0 + s * STAGE + A_BYTES, warp, lane, cw[j], sc);
                    fence_proxy_async();
                    mbar_arrive(full);
                    ++it;
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------------------- consumers
    const int cw_ = wg - 1, w4 = warp & 3, g = lane >> 2, t = lane & 3;
    float acc[NSUB][BN / 2];
    for (int i = blockIdx.x; i < total; i += gridDim.x) {
        const Tile T = ticket(S, i, NT, BM);
        bool act[NSUB];
#pragma unroll
        for (int sub = 0; sub < NSUB; ++sub) act[sub] = (cw_ * NSUB + sub) * 64 < T.nvalid;
        // k-loop specialized by this warpgroup's count of 64-row sub-tiles holding valid rows (they are a prefix):
        // empty sub-tiles skip their wgmmas, and each variant issues its wgmmas unconditionally (a per-sub-tile skip
        // inside one loop is a divergent path to ptxas and serializes every wgmma, C7520)
        int nact = 0;
#pragma unroll
        for (int sub = 0; sub < NSUB; ++sub) nact += act[sub];
        auto kloop = [&](auto na_) {
            constexpr int NA = decltype(na_)::value;
#pragma unroll 1
            for (int kit = 0; kit < KIT; ++kit, ++it) {
                const int s = it % NS;
                mbar_wait(smem_u32(bars + s), (it / NS) & 1);
                const uint64_t db = desc_sw128(s0 + s * STAGE + A_BYTES);
                wg_fence();
#pragma unroll
                for (int sub = 0; sub < NA; ++sub) {
                    const uint64_t da = desc_sw128(s0 + s * STAGE + (cw_ * NSUB + sub) * 64 * 128);
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) wgmma_ss<BN>(acc[sub], da + 2 * kk, db + 2 * kk, (kit | kk) ? 1 : 0);
                }
                wg_commit();
                wg_wait<1>();
                if (kit > 0 && lane == 0) mbar_arrive(smem_u32(bars + NS + (it - 1) % NS));
            }
            wg_wait<0>();
            if (lane == 0) mbar_arrive(smem_u32(bars + NS + (it - 1) % NS));
        };
        if (nact == NSUB) kloop(IC<NSUB>());
        else if (NSUB == 2 && nact == 1) kloop(IC<(NSUB == 2 ? 1 : 0)>());
        else kloop(IC<0>());

        const float gsb = gs[T.e];
#pragma unroll
        for (int sub = 0; sub < NSUB; ++sub) {
            if (!act[sub]) continue;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int row = (cw_ * NSUB + sub) * 64 + 16 * w4 + g + 8 * hh;
                const bool ok = row < T.nvalid;
                const size_t pos = (size_t)(T.row0 + row);
                if constexpr (PH == 1) {
                    // one row pointer; every store below is that pointer + a compile-time offset (no per-store 64-bit
                    // address arithmetic held across the unrolled epilogue)
                    __nv_bfloat16* orow = out + pos * K_DIM + 8 * T.nt * (BN / 16) + 2 * t;
#pragma unroll
                    for (int blk = 0; blk < BN / 16; ++blk) {
                        float v[2];
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gt = marlin_out(acc[sub][(2 * blk) * 4 + 2 * hh + e], gsb);
                            const float up = marlin_out(acc[sub][(2 * blk + 1) * 4 + 2 * hh + e], gsb);
                            v[e] = gt / (1.f + expf(-gt)) * up;
                        }
                        if (ok) *reinterpret_cast<__nv_bfloat162*>(orow + 8 * blk) = __floats2bfloat162_rn(v[0], v[1]);
                    }
                } else {
                    __nv_bfloat16* yrow = out + pos * K_DIM + T.nt * BN + 2 * t;
                    const float* wrow = w1 + T.nt * BN + 2 * t;
                    float* srow = ss_part + pos * NTILES + (T.nt * BN) / 16;
#pragma unroll
                    for (int b = 0; b < BN / 16; ++b) {
                        float sq = 0.f;
#pragma unroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const int i8 = 2 * b + h2;
                            const float y0 = marlin_out(acc[sub][i8 * 4 + 2 * hh], gsb);
                            const float y1 = marlin_out(acc[sub][i8 * 4 + 2 * hh + 1], gsb);
                            if (ok) *reinterpret_cast<__nv_bfloat162*>(yrow + 8 * i8) = __floats2bfloat162_rn(y0, y1);
                            const float2 wv = __ldg(reinterpret_cast<const float2*>(wrow + 8 * i8));   // one 8-B load
                            const float v0 = y0 * wv.x, v1 = y1 * wv.y;
                            sq += v0 * v0 + v1 * v1;
                        }
                        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
                        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
                        if (ok && t == 0) srow[b] = sq;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------- token windows (route-capped scratch)
// The scratch holds C route rows. Tokens are cut into windows whose local routes fit C: prefix[t] = local routes in
// tokens [0, t) (a pick is local when id - base is in [0, 32): local ids with base 0, or global ids with the
// rank's first expert id), then tb[w + 1] = the last token t with prefix[t] - prefix[tb[w]] <= C
// (greedy). Every token's slots sit in one window, so each window is a complete MoE (route, gather, GEMMs, finalize of
// its tokens). Windows past the last token are empty (tb = T). One CTA; the host launches NW = ceil(T / (C / 8)) passes.
__global__ void __launch_bounds__(1024)
pm_window_kernel(const int* __restrict__ ids, int base, int T, int C, int NW, int* __restrict__ prefix, int* __restrict__ tb)
{
    // shared: cnt[T] local picks per token (one byte), pre[T + 1] the prefix (T <= PM_WIN_MAX_T)
    extern __shared__ int wsm[];
    int* pre = wsm;
    unsigned char* cnt = reinterpret_cast<unsigned char*>(wsm + T + 1);
    __shared__ int s_warp[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int t = tid; t < T; t += 1024) {   // coalesced: a warp reads 32 consecutive tokens' 32-byte id rows
        const int4 a = __ldg(reinterpret_cast<const int4*>(ids + t * 8));
        const int4 b = __ldg(reinterpret_cast<const int4*>(ids + t * 8) + 1);
        const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        int c = 0;
#pragma unroll
        for (int s = 0; s < 8; ++s) c += (unsigned)(v[s] - base) < (unsigned)MAX_LOCAL;
        cnt[t] = (unsigned char)c;
    }
    __syncthreads();
    const int per = (T + 1023) / 1024, t0 = min(T, tid * per), t1 = min(T, t0 + per);
    int c = 0;
    for (int t = t0; t < t1; ++t) c += cnt[t];
    int x = c;   // block exclusive scan of the per-thread chunk sums (thread order = token order)
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += y; }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int v = s_warp[lane];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += y; }
        s_warp[lane] = v;
    }
    __syncthreads();
    int run = x - c + (warp ? s_warp[warp - 1] : 0);
    for (int t = t0; t < t1; ++t) {
        run += cnt[t];
        pre[t + 1] = run;
    }
    if (tid == 0) pre[0] = 0;
    __syncthreads();
    for (int t = tid; t <= T; t += 1024) prefix[t] = pre[t];   // kept in global memory for inspection / tests
    if (tid == 0) {
        int t = 0;
        tb[0] = 0;
        for (int w = 0; w < NW; ++w) {
            int lo = t, hi = T;   // largest t' in [t, T] with pre[t'] - pre[t] <= C
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (pre[mid] - pre[t] <= C) lo = mid; else hi = mid - 1;
            }
            t = lo;
            tb[w + 1] = t;
        }
    }
}

// ---------------------------------------------------------------------------------- route (one token window)
// The W4A16 route_kernel (muse_spark_w4a16_moe.py, local expert = id - base) on the pairs of window w, ngroups 1: stable positions in pair order
// inside each expert, experts ranked heaviest first (ties by id), cum = M tiles of TC rows per rank. pair_pos is indexed
// by the slice's pair index (finalize reads it per token); sorted_pair holds that pair index.
__global__ void __launch_bounds__(1024)
pm_route_kernel(const int* __restrict__ ids, int base, const int* __restrict__ tb, int w, int TC,
                int* __restrict__ meta, int* __restrict__ sorted_pair, int* __restrict__ pair_pos)
{
    __shared__ int s_cnt[MAX_LOCAL], s_off[MAX_LOCAL], s_order[MAX_LOCAL], s_cum[MAX_LOCAL + 1];
    __shared__ int s_wc[32][MAX_LOCAL];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pb = tb[w] * 8, pe = tb[w + 1] * 8, P = pe - pb;
    const int CH = ((P + 31) / 32 + 31) & ~31;
    const int p0 = pb + warp * CH, p1 = min(pe, p0 + CH);
    s_wc[warp][lane] = 0;
    __syncwarp();
    for (int blk = p0; blk < p1; blk += 32) {   // blk, not base: base is the expert base
        const int p = blk + lane;
        int e = -1;
        if (p < p1) { e = ids[p] - base; if (e < 0 || e >= MAX_LOCAL) e = -1; }
        const unsigned mask = __match_any_sync(0xffffffffu, e);
        if (e >= 0 && __popc(mask & ((1u << lane) - 1u)) == 0) s_wc[warp][e] += __popc(mask);
        __syncwarp();
    }
    __syncthreads();
    if (tid < 32) {
        int c = 0;
        for (int v = 0; v < 32; ++v) { const int q = s_wc[v][tid]; s_wc[v][tid] = c; c += q; }
        s_cnt[tid] = c;
    }
    __syncthreads();
    if (tid < 32) {
        const int c = s_cnt[tid];
        int x = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, d); if (tid >= d) x += y; }
        s_off[tid] = x - c;
        int rank = 0;
        for (int j = 0; j < 32; ++j) { const int cj = s_cnt[j]; rank += (cj > c) || (cj == c && j < tid); }
        s_order[rank] = tid;
        __syncwarp();
        const int e = s_order[tid];
        int y = (s_cnt[e] + TC - 1) / TC;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int z = __shfl_up_sync(0xffffffffu, y, d); if (tid >= d) y += z; }
        s_cum[tid + 1] = y;
        if (tid == 0) s_cum[0] = 0;
        __syncwarp();
        meta[META_CNT + tid] = c;
        meta[META_OFF + tid] = s_off[tid];
        meta[META_ORDER + tid] = e;
        meta[META_CUM + tid] = s_cum[tid];
        if (tid == 0) meta[META_CUM + 32] = s_cum[32];
    }
    __syncthreads();
    for (int blk = p0; blk < p1; blk += 32) {   // blk, not base: base is the expert base
        const int p = blk + lane;
        int e = -1;
        if (p < p1) { e = ids[p] - base; if (e < 0 || e >= MAX_LOCAL) e = -1; }
        const unsigned mask = __match_any_sync(0xffffffffu, e);
        const int before = __popc(mask & ((1u << lane) - 1u));
        int pos = -1;
        if (e >= 0) pos = s_off[e] + s_wc[warp][e] + before;
        __syncwarp();
        if (e >= 0 && before == 0) s_wc[warp][e] += __popc(mask);
        __syncwarp();
        if (p < p1) { pair_pos[p] = pos; if (pos >= 0) sorted_pair[pos] = p; }
    }
}

// --------------------------------------------------------------------------------- gather (GEMM1's A rows)
// Grid-stride over the window's sorted positions: xg[pos][P] = x[token][k(P)], k(P) = 256 (P >> 8) + KPERM3[P & 255];
// KPERM3 keeps k pairs together (c even -> i even), so the copy moves 4-byte pairs. An empty window exits at once.
__global__ void __launch_bounds__(256)
pm_gather_kernel(const __nv_bfloat16* __restrict__ X, const int* __restrict__ meta, const int* __restrict__ sorted_pair,
                 __nv_bfloat16* __restrict__ xg)
{
    const int total = meta[META_OFF + MAX_LOCAL - 1] + meta[META_CNT + MAX_LOCAL - 1];
    for (int pos = blockIdx.x; pos < total; pos += gridDim.x) {
        const int tok = __ldg(sorted_pair + pos) >> 3;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(X + (size_t)tok * K_DIM);
        uint32_t* dst = reinterpret_cast<uint32_t*>(xg + (size_t)pos * K_DIM);
#pragma unroll
        for (int u = 0; u < K_DIM / 2 / 256; ++u) {
            const int pp = u * 256 + threadIdx.x, P = 2 * pp, pl = P & 255;
            const int s = pl >> 4, c = pl & 15, lg = s >> 2, j = s & 3, t = (c >> 1) & 3, i = (c >> 3) << 1;
            const int k = (P & ~255) + 16 * (4 * t + j) + 4 * lg + i;
            dst[pp] = __ldg(src + (k >> 1));
        }
    }
}

// ------------------------------------------------------------------------------- finalize (y BF16)
// One 256-thread CTA per token of window w (grid-stride; the W4A16 finalize_split arithmetic, y read as BF16: marlin_out
// values are BF16-exact). Each local slot's sum of squares is reduced once per token, in a fixed order (thread i adds
// partial i, then a warp butterfly, then the 8 warp sums in order); thread i owns columns 16 i .. 16 i + 15.
// out[t] = sum_s topk_w[t,s] * (y_s * w1) * rsqrt(ss_s / 4096 + eps); tokens without a local route write zeros.
__global__ void __launch_bounds__(256)
pm_finalize_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pair_pos, const float* __restrict__ topk_w,
                   const float* __restrict__ w1, const float* __restrict__ ss_part, __nv_bfloat16* __restrict__ out, float eps,
                   const int* __restrict__ tb, int w)
{
    __shared__ float s_part[8][8];   // [slot][warp]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tend = tb[w + 1];
    for (int tkn = tb[w] + blockIdx.x; tkn < tend; tkn += gridDim.x) {
        int pos[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) pos[s] = __ldg(pair_pos + tkn * 8 + s);   // uniform across the CTA
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (pos[s] < 0) continue;
            float v = __ldcg(ss_part + (size_t)pos[s] * NTILES + tid);
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0) s_part[s][warp] = v;
        }
        __syncthreads();
        float acc[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) acc[c] = 0.f;
        const int col0 = tid * 16;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (pos[s] < 0) continue;
            float ss = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) ss += s_part[s][q];
            const float gsc = __ldg(topk_w + tkn * 8 + s) * rsqrtf(ss * (1.0f / K_DIM) + eps);
            const uint4* yp = reinterpret_cast<const uint4*>(y + (size_t)pos[s] * K_DIM + col0);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 r = __ldcg(yp + h);
                const uint32_t wd[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wd[q]));
                    const int c = 8 * h + 2 * q;
                    acc[c] += gsc * (f.x * __ldg(w1 + col0 + c));
                    acc[c + 1] += gsc * (f.y * __ldg(w1 + col0 + c + 1));
                }
            }
        }
        uint4 o[2];
        uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
            ow[q] = *reinterpret_cast<uint32_t*>(&b);
        }
        uint4* op = reinterpret_cast<uint4*>(out + (size_t)tkn * K_DIM + col0);
        op[0] = o[0];
        op[1] = o[1];
        __syncthreads();   // s_part is reused by the next token
    }
}

// ------------------------------------------------------------------- probe: one producer B stage -> global
// 128 threads = the producer warpgroup on one stage (expert image img_e, BN-row tile nt, k-iteration kit); the raw
// swizzled stage bytes go to out (BN * 128 B), for the bitwise gate against wgs_layout.emulate_producer_stsm.
template <int BN>
__global__ void __launch_bounds__(128)
pm_probe_kernel(const uint8_t* __restrict__ img_e, int nt, int kit, uint8_t* __restrict__ out)
{
    constexpr int NBW = BN / 64;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint4 cw[NBW];
    uint2 sc[NBW];
    const int rb0 = nt * (BN / 16) + warp * NBW;
    load_words<NBW>(img_e, rb0, kit & ~3, lane, cw, sc);   // the stage's scales (read at lg == 0)
    load_words<NBW>(img_e, rb0, kit, lane, cw, sc);
    produce_stage<NBW>(smem_u32(smem), warp, lane, cw, sc);
    __syncthreads();
    for (int i = threadIdx.x; i < BN * 128 / 16; i += 128)
        reinterpret_cast<uint4*>(out)[i] = reinterpret_cast<const uint4*>(smem)[i];
}

}  // namespace pm

// ------------------------------------------------------------------------------------------------ host side
using namespace pm;

typedef CUresult (*pm_encode_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static pm_encode_t pm_encode_fn() {
    static pm_encode_t fn = nullptr;
    if (!fn) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess &&
            q == cudaDriverEntryPointSuccess)
            fn = reinterpret_cast<pm_encode_t>(p);
    }
    return fn;
}
// A operand: [rows, 4096] BF16 row-major, box 64 k x BM rows, 128B swizzle; rows past `rows` read as zeros
static int pm_tmap_a(CUtensorMap* m, const void* a, long long rows, int BM) {
    pm_encode_t enc = pm_encode_fn();
    if (!enc) return -1;
    const cuuint64_t dims[2] = {(cuuint64_t)K_DIM, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)K_DIM * 2};
    const cuuint32_t box[2] = {(cuuint32_t)BK, (cuuint32_t)BM}, es[2] = {1, 1};
    return enc(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(a), dims, strides, box, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -2;
}

template <int PH, int BN, int NS>
static int pm_gemm_one(const uint8_t* wimg, const float* gs, const void* A, long long a_rows, void* out, const int* meta,
                       const float* w1, float* ss_part, int pf, int grid, cudaStream_t stream) {
    constexpr int BM = 32768 / BN, SMEM = NS * (BM + BN) * 128 + 2 * NS * 8 + 1024;
    static bool attr = false;
    if (!attr) {
        if (cudaFuncSetAttribute(pm_gemm_kernel<PH, BN, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess)
            return -3;
        attr = true;
    }
    CUtensorMap tm;
    const int rc = pm_tmap_a(&tm, A, a_rows, BM);
    if (rc) return rc;
    const size_t stride = (size_t)(PH == 1 ? 2 * K_DIM : K_DIM) / 256 * NSTG * 4 * PIECE;   // one expert's image
    pm_gemm_kernel<PH, BN, NS><<<grid, NTHREADS, SMEM, stream>>>(wimg, stride, gs, reinterpret_cast<__nv_bfloat16*>(out),
                                                                 meta, w1, ss_part, pf, tm);
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

int pm_gemm_launch(int ph, int bn, int ns, const uint8_t* wimg, const float* gs, const void* A, long long a_rows, void* out,
                   const int* meta, const float* w1, float* ss_part, int pf, int grid, cudaStream_t stream) {
#define PM_CASE(PH_, BN_, NS_) \
    if (ph == PH_ && bn == BN_ && ns == NS_) return pm_gemm_one<PH_, BN_, NS_>(wimg, gs, A, a_rows, out, meta, w1, ss_part, pf, grid, stream);
    PM_CASE(1, 256, 4) PM_CASE(2, 256, 4) PM_CASE(1, 256, 3) PM_CASE(2, 256, 3)
    PM_CASE(1, 128, 4) PM_CASE(2, 128, 4) PM_CASE(1, 128, 3) PM_CASE(2, 128, 3)
#undef PM_CASE
    return -5;
}

// registers and local (spill / stack) bytes per thread of one instantiation (cudaFuncGetAttributes); 0 on success
template <int PH, int BN, int NS>
static int pm_attrs_one(int* regs, int* local_bytes) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, pm_gemm_kernel<PH, BN, NS>) != cudaSuccess) return -6;
    *regs = fa.numRegs;
    *local_bytes = (int)fa.localSizeBytes;
    return 0;
}
int pm_gemm_attrs(int ph, int bn, int ns, int* regs, int* local_bytes) {
#define PM_ACASE(PH_, BN_, NS_) if (ph == PH_ && bn == BN_ && ns == NS_) return pm_attrs_one<PH_, BN_, NS_>(regs, local_bytes);
    PM_ACASE(1, 256, 4) PM_ACASE(2, 256, 4) PM_ACASE(1, 256, 3) PM_ACASE(2, 256, 3)
    PM_ACASE(1, 128, 4) PM_ACASE(2, 128, 4) PM_ACASE(1, 128, 3) PM_ACASE(2, 128, 3)
#undef PM_ACASE
    return -5;
}

constexpr int PM_STRIDE_GRID = 4 * 132;    // grid-stride gather: enough CTAs to fill an H200, cheap when empty
constexpr int PM_FIN_GRID = 4096;          // finalize: one CTA per token in flight (528 serialized ~31 tokens per CTA)
constexpr int PM_WIN_MAX_T = 16384;        // window kernel: prefix + counts of the slice in shared memory

int pm_window_launch(const int* ids, int base, int T, int C, int NW, int* prefix, int* tb, cudaStream_t stream) {
    if (T > PM_WIN_MAX_T) return -7;
    const int smem = (T + 1) * 4 + ((T + 15) & ~15);
    static bool attr = false;
    if (!attr) {
        if (cudaFuncSetAttribute(pm_window_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (PM_WIN_MAX_T + 1) * 4 + PM_WIN_MAX_T) != cudaSuccess) return -3;
        attr = true;
    }
    pm_window_kernel<<<1, 1024, smem, stream>>>(ids, base, T, C, NW, prefix, tb);
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

void pm_route_launch(const int* ids, int base, const int* tb, int w, int TC, int* meta, int* sorted_pair, int* pair_pos,
                     cudaStream_t stream) {
    pm_route_kernel<<<1, 1024, 0, stream>>>(ids, base, tb, w, TC, meta, sorted_pair, pair_pos);
}

void pm_gather_launch(const void* X, const int* meta, const int* sorted_pair, void* xg, cudaStream_t stream) {
    pm_gather_kernel<<<PM_STRIDE_GRID, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(X), meta, sorted_pair,
                                                         reinterpret_cast<__nv_bfloat16*>(xg));
}

void pm_finalize_launch(const void* y, const int* pair_pos, const float* topk_w, const float* w1, const float* ss_part,
                        void* out, float eps, const int* tb, int w, cudaStream_t stream) {
    pm_finalize_kernel<<<PM_FIN_GRID, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(y), pair_pos, topk_w, w1,
                                                           ss_part, reinterpret_cast<__nv_bfloat16*>(out), eps, tb, w);
}

int pm_probe_launch(const uint8_t* img_e, int bn, int nt, int kit, void* out, cudaStream_t stream) {
    const int smem = bn * 128 + 1024;
    if (bn == 256) {
        cudaFuncSetAttribute(pm_probe_kernel<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        pm_probe_kernel<256><<<1, 128, smem, stream>>>(img_e, nt, kit, reinterpret_cast<uint8_t*>(out));
    } else if (bn == 128) {
        pm_probe_kernel<128><<<1, 128, smem, stream>>>(img_e, nt, kit, reinterpret_cast<uint8_t*>(out));
    } else {
        return -5;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}
