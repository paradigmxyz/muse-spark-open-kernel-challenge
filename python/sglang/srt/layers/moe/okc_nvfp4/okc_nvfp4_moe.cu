// Routed NVFP4 experts for Muse Spark on Hopper (W4A16): persistent mma.sync GEMMs on
// losslessly repacked NVFP4 weights. Generated from the Open Kernel Challenge MoE kernel
// (serving/tools/gen_okc_moe.py); see okc_nvfp4_moe.py for the layout and dispatch.
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <algorithm>

#define MAXE 256

__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
// Programmatic dependent launch (sm_90+): a kernel launched with programmatic stream serialization
// may start before the previous kernel ends; pdl_wait() blocks until that kernel has finished and its
// writes are visible, and pdl_trigger() lets the next kernel start launching.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
    return r;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t r;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a) : "memory");
    return r;
}

// byte bi of w (an E4M3 block scale) -> bf16 bits of (scale * 2^63) in both halves.
template <bool GEN>
__device__ __forceinline__ uint32_t scale2(uint32_t w, int bi) {
    if (!GEN) {  // positive normal scales: exponent field + 183, mantissa on top of the bf16 mantissa
        return __byte_perm(w, 0u, 0x4040u | (bi << 8) | bi) * 16u + 0x5B805B80u;
    }
    const uint32_t b = (w >> (8 * bi)) & 0xFFu, v = b & 0x7Fu;
    uint32_t s = (v < 8u) ? (__float_as_uint((float)v * 18014398509481984.0f) >> 16)  // zero or subnormal: v * 2^54
                          : (v << 4) + 0x5B80u;
    s |= (b & 0x80u) << 8;
    return s | (s << 16);
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers (rows g, g+8 alternate), scaled.
// Code bits (sign S, magnitude M2 M1 M0) per 16-bit half, register i:
//   i=0: S 15, M 8..6    i=1: S 12, M 5..3    i=2: S 9, M 2..0    i=3: S 10, M2 14, M1 13, M0 11.
// Each register then holds sign at 15 and magnitude at 8..6 (= e2m1 * 2^-126 as bf16 bits).
__device__ __forceinline__ void dq4(uint32_t q, uint32_t s0, uint32_t s8, uint32_t* a) {
    a[0] = hmul2(q & 0x81C081C0u, s0);
    a[1] = hmul2((q << 3) & 0x81C081C0u, s8);
    a[2] = hmul2((q << 6) & 0x81C081C0u, s0);
    a[3] = hmul2(((q << 5) & 0x80008000u) | ((q >> 6) & 0x01800180u) | ((q >> 5) & 0x00400040u), s8);
}

__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One block. Pairs per local expert (unordered within an expert; each pair's result does not depend
// on its column), active expert list, prefix sum of passes per active expert, and ss = 0.
__global__ void route_kernel(const int* __restrict__ ids, int n_pairs, int M, int ls, int lc, int CP,
                             int* __restrict__ pairs, int* __restrict__ counts, int* __restrict__ actl,
                             int* __restrict__ poff, int* __restrict__ meta, float* __restrict__ ss, int* __restrict__ done) {
    __shared__ int s_cnt[MAXE];
    pdl_trigger();
    for (int i = threadIdx.x; i < lc; i += blockDim.x) { s_cnt[i] = 0; if (done) done[i] = 0; }
    for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) ss[i] = 0.f;
    __syncthreads();
    pdl_wait();
    for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) {
        const int e = ids[i] - ls;
        if (e >= 0 && e < lc) pairs[e * M + atomicAdd(&s_cnt[e], 1)] = i;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int n_act = 0, n_pass = 0;
        for (int e0 = 0; e0 < lc; e0 += 32) {
            const int e = e0 + lane;
            const int c = e < lc ? s_cnt[e] : 0;
            if (e < lc) counts[e] = c;
            const unsigned m = __ballot_sync(0xffffffffu, c > 0);
            const int p = (c + CP - 1) / CP;
            int sc = p;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, sc, o);
                if (lane >= o) sc += v;
            }
            if (c > 0) {
                const int r = n_act + __popc(m & ((1u << lane) - 1u));
                actl[r] = e;
                poff[r] = n_pass + sc - p;
            }
            n_act += __popc(m);
            n_pass += __shfl_sync(0xffffffffu, sc, 31);
        }
        if (lane == 0) { poff[n_act] = n_pass; meta[0] = n_act; }
    }
}

template <int TT, int KS, int W, int D2, bool UP>
struct Cfg {
    static constexpr int NM = UP ? 2 : 1;
    static constexpr int WB = NM * 512;            // weight bytes per chunk per warp: [NM][32 lanes][16 B]
    static constexpr int SO = 2 * WB;              // a stage holds 2 chunks, then their scales [NM][32 lanes][4 B]
    static constexpr int SW = SO + NM * 128;       // bytes per stage per warp
    static constexpr int RED = (KS > 1) ? (W * KS * NM * TT * 512) : 0;
    static constexpr int SMEM = RED + W * KS * D2 * SW;
};

__device__ __forceinline__ void find_item(int w, int& k, const int* s_poff, int n_rb, int CP, int& rb, int& base) {
    while (w >= n_rb * s_poff[k + 1]) k++;
    const int P = s_poff[k + 1] - s_poff[k];
    const int local = w - n_rb * s_poff[k];
    rb = local / P;
    base = (local - rb * P) * CP;
}

// A work item is W consecutive row blocks (16 rows each) of one active expert for one pass of up to
// TT*8 tokens. Warp (kw, rw) takes K slice kw of row block rw; the W warps of a K slice read the same
// activations, so they share them through L1.
// UP: GEMM1, gate rows rb and up rows rb + up_off, epilogue silu(gate) * up -> out[pair, row].
// else: GEMM2, epilogue z = bf16(y) * nw -> out[pair, row], and sum(z^2) per pair into ss.
template <int TT, int KS, int W, int D2, bool UP, bool GEN, bool FUSED>
__device__ __forceinline__ void gemm_body(
    const __nv_bfloat16* __restrict__ act, int act_shift, int K,
    const int* __restrict__ pairs, const int* __restrict__ counts, const int* __restrict__ actl,
    const int* __restrict__ poff, const int* __restrict__ meta, int M, int n_rb,
    const uint4* __restrict__ wq, const uint32_t* __restrict__ ws, const float* __restrict__ gs,
    int RB, int up_off, int local_start,
    __nv_bfloat16* __restrict__ out, int out_ld, const float* __restrict__ nw, float* __restrict__ ss,
    int* __restrict__ done, int need_rg)
{
    using C = Cfg<TT, KS, W, D2, UP>;
    constexpr int NM = C::NM, CP = TT * 8;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int s_poff[MAXE + 1], s_act[MAXE], s_cnt[MAXE];
    float* red = reinterpret_cast<float*>(smem);  // [W][KS][NM][TT][4][32]
    const int n_rg = n_rb / W;

    // GEMM1 reads route's tables, so it waits first. GEMM2 is launched after GEMM1 has passed that
    // wait, so the tables are ready; it waits for GEMM1 (its activations) only after its weight prefetch.
    if (!FUSED) {
        if (UP) pdl_wait();
        pdl_trigger();
    }
    const int n_act = __ldcg(meta);
    for (int i = threadIdx.x; i <= n_act; i += blockDim.x) s_poff[i] = __ldcg(poff + i);
    for (int i = threadIdx.x; i < n_act; i += blockDim.x) {
        const int e = __ldcg(actl + i);
        s_act[i] = e;
        s_cnt[i] = __ldcg(counts + e);
    }
    __syncthreads();
    const int total = n_rg * s_poff[n_act];
    if ((int)blockIdx.x >= total) {
        if (!UP && !FUSED) pdl_wait();
        return;
    }

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int kw = warp % KS, rw = warp / KS;
    const int KC = K >> 6, NCH = KC / KS, kc0 = kw * NCH, NIT = NCH >> 1;
    const int G = gridDim.x;
    const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem + C::RED + warp * D2 * C::SW);
    const uint32_t lw = lane * 16, l4 = lane * 4;
    const size_t up_w = (size_t)up_off * KC * 32, up_s = (size_t)up_off * (KC >> 1) * 32;

    // ---- producer: this warp's chunks of every item it visits, two chunks per stage ----
    int pw = blockIdx.x, pk = 0, pit = 0, pst = 0;
    const uint4* pa = wq;
    const uint32_t* psa = ws;
    auto set_ptrs = [&]() {
        int rg, base;
        find_item(pw, pk, s_poff, n_rg, CP, rg, base);
        const size_t blk = (size_t)s_act[pk] * RB + rg * W + rw;
        pa = wq + (blk * KC + kc0) * 32 + lane;
        psa = ws + (blk * (KC >> 1) + (kc0 >> 1)) * 32 + lane;
    };
    set_ptrs();
    auto produce = [&]() {
        if (pw < total) {
            const uint32_t st = ring + pst * C::SW;
            cp16(st + lw, pa);
            cp16(st + C::WB + lw, pa + 32);
            cp4(st + C::SO + l4, psa);
            if (UP) {
                cp16(st + 512 + lw, pa + up_w);
                cp16(st + C::WB + 512 + lw, pa + up_w + 32);
                cp4(st + C::SO + 128 + l4, psa + up_s);
            }
            pa += 64;
            psa += 32;
        }
        cp_commit();
        pst = (pst + 1 == D2) ? 0 : pst + 1;
        if (++pit == NIT) {
            pit = 0;
            pw += G;
            if (pw < total) set_ptrs();
        }
    };
    #pragma unroll
    for (int i = 0; i < D2 - 1; i++) produce();
    if (!UP && !FUSED) pdl_wait();

    // ---- consumer ----
    auto rows_of = [&](int w, int& k, int* rows) {
        int rg, base;
        find_item(w, k, s_poff, n_rg, CP, rg, base);
        const int e = s_act[k], cnt = s_cnt[k];
        #pragma unroll
        for (int j = 0; j < TT; j++) {
            const int col = base + j * 8 + g;
            rows[j] = col < cnt ? (__ldcg(pairs + e * M + col) >> act_shift) : -1;
        }
    };
    int cst = 0, ck = 0, rk = 0;
    int nrow[TT];
    rows_of(blockIdx.x, rk, nrow);
    for (int w = blockIdx.x; w < total; w += G) {
        int rg, base;
        find_item(w, ck, s_poff, n_rg, CP, rg, base);
        const int e = s_act[ck], cnt = s_cnt[ck], eg = e;
        const int ntile = min(TT, (cnt - base + 7) >> 3);
        if (FUSED && !UP) {  // wait until every up-projection item of this expert has stored its rows
            if (threadIdx.x == 0) {
                const int need = need_rg * (s_poff[ck + 1] - s_poff[ck]);
                while (*reinterpret_cast<volatile int*>(done + ck) < need) __nanosleep(64);
                __threadfence();
            }
            __syncthreads();
        }
        const float gsc = __ldg(gs + eg) * 9.223372036854775808e18f;
        const uint4* xp[TT];
        bool xv[TT];
        #pragma unroll
        for (int j = 0; j < TT; j++) {
            xv[j] = nrow[j] >= 0;
            xp[j] = reinterpret_cast<const uint4*>(act + (size_t)(xv[j] ? nrow[j] : 0) * K + kc0 * 64 + 16 * t);
        }
        if (w + G < total) rows_of(w + G, rk, nrow);
        float acc[NM][TT][4];
        #pragma unroll
        for (int m = 0; m < NM; m++) {
            #pragma unroll
            for (int j = 0; j < TT; j++) {
                #pragma unroll
                for (int q = 0; q < 4; q++) acc[m][j][q] = 0.f;
            }
        }
        for (int it = 0; it < NIT; it++) {
            cp_wait<D2 - 2>();
            const uint32_t st = ring + cst * C::SW;
            uint4 wa[2], wb[2];
            wa[0] = lds128(st + lw);
            wa[1] = lds128(st + C::WB + lw);
            const uint32_t swa = lds32(st + C::SO + l4);
            uint32_t swb = 0;
            if (UP) {
                wb[0] = lds128(st + 512 + lw);
                wb[1] = lds128(st + C::WB + 512 + lw);
                swb = lds32(st + C::SO + 128 + l4);
            }
            uint4 x[TT][4];
            #pragma unroll
            for (int j = 0; j < TT; j++) {
                if (j < ntile) {
                    x[j][0] = UP ? __ldg(xp[j]) : __ldca(xp[j]);
                    x[j][1] = UP ? __ldg(xp[j] + 1) : __ldca(xp[j] + 1);
                    x[j][2] = UP ? __ldg(xp[j] + 8) : __ldca(xp[j] + 8);
                    x[j][3] = UP ? __ldg(xp[j] + 9) : __ldca(xp[j] + 9);
                }
                xp[j] += 16;
            }
            produce();
            cst = (cst + 1 == D2) ? 0 : cst + 1;
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                uint32_t a[4][4], b[4][4];
                {
                    const uint32_t s0 = scale2<GEN>(swa, 2 * u), s8 = scale2<GEN>(swa, 2 * u + 1);
                    const uint32_t* q = &wa[u].x;
                    #pragma unroll
                    for (int s = 0; s < 4; s++) dq4(q[s], s0, s8, a[s]);
                }
                if (UP) {
                    const uint32_t s0 = scale2<GEN>(swb, 2 * u), s8 = scale2<GEN>(swb, 2 * u + 1);
                    const uint32_t* q = &wb[u].x;
                    #pragma unroll
                    for (int s = 0; s < 4; s++) dq4(q[s], s0, s8, b[s]);
                }
                #pragma unroll
                for (int j = 0; j < TT; j++) {
                    if (j < ntile) {
                        const uint4 x0 = x[j][2 * u], x1 = x[j][2 * u + 1];
                        mma(acc[0][j], a[0], x0.x, x0.y);
                        mma(acc[0][j], a[1], x0.z, x0.w);
                        mma(acc[0][j], a[2], x1.x, x1.y);
                        mma(acc[0][j], a[3], x1.z, x1.w);
                        if (UP) {
                            mma(acc[NM - 1][j], b[0], x0.x, x0.y);
                            mma(acc[NM - 1][j], b[1], x0.z, x0.w);
                            mma(acc[NM - 1][j], b[2], x1.x, x1.y);
                            mma(acc[NM - 1][j], b[3], x1.z, x1.w);
                        }
                    }
                }
            }
        }
        if constexpr (KS == 1) {
            #pragma unroll
            for (int j = 0; j < TT; j++) {
                if (j < ntile) {
                    const int col = base + j * 8 + 2 * t;
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const int row = (rg * W + rw) * 16 + g + ((q >> 1) << 3);
                        const int ccol = col + (q & 1);
                        const bool ok = ccol < cnt;
                        const int p = ok ? __ldcg(pairs + e * M + ccol) : 0;
                        float r;
                        if (UP) {
                            const float gv = acc[0][j][q] * gsc, uv = acc[NM - 1][j][q] * gsc;
                            r = gv / (1.f + __expf(-gv)) * uv;
                        } else {
                            r = __bfloat162float(__float2bfloat16(acc[0][j][q] * gsc)) * __ldg(nw + row);
                        }
                        if (ok) out[(size_t)p * out_ld + row] = __float2bfloat16(r);
                        if (!UP) {
                            float sq = r * r;
                            #pragma unroll
                            for (int o = 4; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                            if (lane < 4 && ok) atomicAdd(ss + p, sq);
                        }
                    }
                }
            }
        } else {
            // split-K reduction: red[warp][m][j][q][lane]
            #pragma unroll
            for (int m = 0; m < NM; m++) {
                #pragma unroll
                for (int j = 0; j < TT; j++) {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) red[(((warp * NM + m) * TT + j) * 4 + q) * 32 + lane] = acc[m][j][q];  // warp = rw*KS + kw
                }
            }
            __syncthreads();
            // epilogue: thread i -> (tile j, register q, lane l); warp-aligned, so the column sum is a warp shuffle
            for (int i = threadIdx.x; i < W * ntile * 128; i += 32 * KS * W) {
                const int r2 = i / (ntile * 128), i2 = i - r2 * (ntile * 128);
                const int j = i2 >> 7, q = (i2 >> 5) & 3, l = i2 & 31;
                float v[NM];
                #pragma unroll
                for (int m = 0; m < NM; m++) {
                    float s = 0.f;
                    #pragma unroll
                    for (int w2 = 0; w2 < KS; w2++) s += red[((((r2 * KS + w2) * NM + m) * TT + j) * 4 + q) * 32 + l];
                    v[m] = s;
                }
                const int row = (rg * W + r2) * 16 + (l >> 2) + ((q >> 1) << 3);
                const int col = base + j * 8 + 2 * (l & 3) + (q & 1);
                const bool ok = col < cnt;
                const int p = ok ? __ldcg(pairs + e * M + col) : 0;
                float r;
                if (UP) {
                    const float gv = v[0] * gsc, uv = v[NM - 1] * gsc;
                    r = gv / (1.f + __expf(-gv)) * uv;
                } else {
                    r = __bfloat162float(__float2bfloat16(v[0] * gsc)) * __ldg(nw + row);
                }
                if (ok) out[(size_t)p * out_ld + row] = __float2bfloat16(r);
                if (!UP) {
                    float sq = r * r;
                    #pragma unroll
                    for (int o = 4; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                    if (l < 4 && ok) atomicAdd(ss + p, sq);
                }
            }
        }
        if (FUSED && UP) __threadfence();
        if (KS > 1 || FUSED) __syncthreads();
        if (FUSED && UP && threadIdx.x == 0) atomicAdd(done + ck, 1);
    }
    cp_wait<0>();
}

template <int TT, int KS, int W, int D2, bool UP, bool GEN>
__global__ void __launch_bounds__(32 * KS * W) moe_gemm(
    const __nv_bfloat16* __restrict__ act, int act_shift, int K,
    const int* __restrict__ pairs, const int* __restrict__ counts, const int* __restrict__ actl,
    const int* __restrict__ poff, const int* __restrict__ meta, int M, int n_rb,
    const uint4* __restrict__ wq, const uint32_t* __restrict__ ws, const float* __restrict__ gs,
    int RB, int up_off, int local_start,
    __nv_bfloat16* __restrict__ out, int out_ld, const float* __restrict__ nw, float* __restrict__ ss)
{
    gemm_body<TT, KS, W, D2, UP, GEN, false>(act, act_shift, K, pairs, counts, actl, poff, meta, M, n_rb, wq, ws, gs,
                                            RB, up_off, local_start, out, out_ld, nw, ss, nullptr, 0);
}

static int g_pdl = 1;  // 0 launches without the programmatic attribute (for timing comparisons)

template <typename... Ex, typename... Ac>
static void launch_pdl(void (*kern)(Ex...), dim3 grid, dim3 block, size_t smem, Ac... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = c10::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = g_pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kern, args...);
}

// out[t] = sum over local slots s of topk_weight * rsqrt(mean(z^2) + eps) * z, 8 columns per thread.
__global__ void final_kernel(const int* __restrict__ ids, const float* __restrict__ tw, const float* __restrict__ ss,
                             const __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ out,
                             int ls, int lc, int H, float eps) {
    pdl_trigger();
    const int t = blockIdx.x;
    int act_s[8], n_loc = 0;
    float coef[8];
    #pragma unroll
    for (int s = 0; s < 8; s++) {
        const int e = ids[t * 8 + s];
        if (e >= ls && e < ls + lc) act_s[n_loc++] = s;
    }
    if (n_loc == 0) {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        for (int h0 = threadIdx.x * 8; h0 < H; h0 += blockDim.x * 8)
            *reinterpret_cast<uint4*>(out + (size_t)t * H + h0) = zero;
        pdl_wait();
        return;
    }
    pdl_wait();
    for (int i = 0; i < n_loc; i++) {
        const int s = act_s[i];
        coef[i] = tw[t * 8 + s] * rsqrtf(ss[t * 8 + s] / H + eps);
    }
    for (int h0 = threadIdx.x * 8; h0 < H; h0 += blockDim.x * 8) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < n_loc; i++) {
            const uint4 v = *reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + act_s[i]) * H + h0);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            const float c = coef[i];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const float2 f = __bfloat1622float2(p[k]);
                acc[2 * k] += c * f.x;
                acc[2 * k + 1] += c * f.y;
            }
        }
        uint4 o;
        __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&o);
        #pragma unroll
        for (int k = 0; k < 4; k++) q[k] = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
        *reinterpret_cast<uint4*>(out + (size_t)t * H + h0) = o;
    }
}

static int g_nsm = 0;

template <int TT, int KS, int W, int D2, bool UP, bool GEN>
static void run(const torch::Tensor& act, int act_shift, int K, const torch::Tensor& pairs, const torch::Tensor& counts,
                const torch::Tensor& actl, const torch::Tensor& poff, const torch::Tensor& meta, int M, int n_rb,
                const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs, int RB, int up_off, int ls,
                torch::Tensor& out, const torch::Tensor& nw, torch::Tensor& ss, int max_items) {
    using C = Cfg<TT, KS, W, D2, UP>;
    auto kern = moe_gemm<TT, KS, W, D2, UP, GEN>;
    static int nb = 0;
    if (nb == 0) {
        if (g_nsm == 0) {
            int dev; cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev);
        }
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, 32 * KS * W, C::SMEM);
        if (nb < 1) nb = 1;
    }
    const int grid = std::max(1, std::min(max_items, nb * g_nsm));
    launch_pdl(kern, dim3(grid), dim3(32 * KS * W), C::SMEM,
        reinterpret_cast<const __nv_bfloat16*>(act.data_ptr()), act_shift, K,
        (const int*)pairs.data_ptr<int>(), (const int*)counts.data_ptr<int>(), (const int*)actl.data_ptr<int>(),
        (const int*)poff.data_ptr<int>(), (const int*)meta.data_ptr<int>(),
        M, n_rb, reinterpret_cast<const uint4*>(wq.data_ptr()), reinterpret_cast<const uint32_t*>(ws.data_ptr()),
        (const float*)gs.data_ptr<float>(), RB, up_off, ls,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)out.size(1), (const float*)nw.data_ptr<float>(),
        ss.data_ptr<float>());
}

template <bool UP, bool GEN>
static void dispatch(int64_t tt, int64_t ks, int64_t ww, int64_t d2, const torch::Tensor& act, int act_shift, int K, const torch::Tensor& pairs,
                     const torch::Tensor& counts, const torch::Tensor& actl, const torch::Tensor& poff,
                     const torch::Tensor& meta, int M, int n_rb, const torch::Tensor& wq, const torch::Tensor& ws,
                     const torch::Tensor& gs, int RB, int up_off, int ls, torch::Tensor& out, const torch::Tensor& nw,
                     torch::Tensor& ss, int max_items) {
#define RUN(T, S, WW) run<T, S, WW, 3, UP, GEN>(act, act_shift, K, pairs, counts, actl, poff, meta, M, n_rb, wq, ws, gs, RB, up_off, ls, out, nw, ss, max_items)
    // (KS, W): KS warps split K (few tokens per expert); W row blocks share activations (many tokens)
#define KSW(T) if (ks == 16) RUN(T, 16, 1); else if (ks == 8 && ww == 1) RUN(T, 8, 1); else if (ks == 4 && ww == 1) RUN(T, 4, 1); \
    else if (ks == 4 && ww == 2) RUN(T, 4, 2); else if (ks == 2 && ww == 4) RUN(T, 2, 4); else if (ks == 2 && ww == 8) RUN(T, 2, 8); else RUN(T, 1, 8)
    if (tt == 1) { KSW(1); } else if (tt == 2) { KSW(2); } else { KSW(4); }
#undef KSW
#undef RUN
}

void route(torch::Tensor ids, int64_t M, int64_t ls, int64_t lc, int64_t cp, torch::Tensor pairs, torch::Tensor counts,
           torch::Tensor actl, torch::Tensor poff, torch::Tensor meta, torch::Tensor ss, torch::Tensor done) {
    const int n_pairs = ids.numel();
    launch_pdl(route_kernel, dim3(1), dim3(1024), 0,
        ids.data_ptr<int>(), n_pairs, (int)M, (int)ls, (int)lc, (int)cp, pairs.data_ptr<int>(), counts.data_ptr<int>(),
        actl.data_ptr<int>(), poff.data_ptr<int>(), meta.data_ptr<int>(), ss.data_ptr<float>(),
        done.numel() ? done.data_ptr<int>() : nullptr);
}


// ---------------- tiled grouped GEMM for many tokens per expert (prefill) ----------------
// cp.async pipeline depth of moe_tiled; run_tiled sizes the dynamic shared memory from it.
constexpr int TILED_STAGES = 2;
// Item = (active expert, 64 weight rows, 64 tokens). Warp w owns 16 rows (row block rg*4 + w) over the full K.
// Per stage (2 K-chunks of 64): the block gathers the 64 tokens' activations into swizzled shared memory
// (cp.async), each warp copies its own fragment-packed weights and scales; every dequantized A fragment is
// used for 8 token tiles (64 tokens), every activation tile by 4 warps. One __syncthreads per stage.
template <bool UP, bool GEN>
__global__ void __launch_bounds__(128, 4) moe_tiled(
    const __nv_bfloat16* __restrict__ act, int act_shift, int K,
    const int* __restrict__ pairs, const int* __restrict__ counts, const int* __restrict__ actl,
    const int* __restrict__ poff, const int* __restrict__ meta, int M, int n_rg,
    const uint4* __restrict__ wq, const uint32_t* __restrict__ ws, const float* __restrict__ gs,
    int RB, int up_off, int local_start,
    __nv_bfloat16* __restrict__ out, int out_ld, const float* __restrict__ nw, float* __restrict__ ss)
{
    constexpr int NM = UP ? 2 : 1, NT = 8, TOKT = 64, D = TILED_STAGES;
    constexpr int XS = 2 * TOKT * 128;          // activations: [2 chunks][64 tokens][8 x 16 B], swizzled
    constexpr int WSZ = 4 * NM * 2 * 512;       // weights: [warp][m][2 chunks][32 lanes][16 B]
    constexpr int SSZ = 4 * NM * 128;           // scales: [warp][m][32 lanes][4 B] (chunk pair)
    constexpr int STAGE = XS + WSZ + SSZ;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int s_poff[MAXE + 1], s_act[MAXE], s_cnt[MAXE], s_rows[TOKT], s_pair[TOKT];
    if (UP) pdl_wait();
    pdl_trigger();
    const int n_act = __ldcg(meta);
    for (int i = threadIdx.x; i <= n_act; i += blockDim.x) s_poff[i] = __ldcg(poff + i);
    for (int i = threadIdx.x; i < n_act; i += blockDim.x) { const int e = __ldcg(actl + i); s_act[i] = e; s_cnt[i] = __ldcg(counts + e); }
    __syncthreads();
    const int total = n_rg * s_poff[n_act];
    if (!UP) pdl_wait();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int KC = K >> 6, NPAIR = KC >> 1;
    const size_t up_w = (size_t)up_off * KC * 32, up_s = (size_t)up_off * (KC >> 1) * 32;
    int ck = 0;
    for (int w = blockIdx.x; w < total; w += gridDim.x) {
        int rg, base;
        find_item(w, ck, s_poff, n_rg, TOKT, rg, base);
        const int e = s_act[ck], cnt = s_cnt[ck], eg = e;
        const int ntok = min(TOKT, cnt - base);
        if (tid < TOKT) {
            const int p = tid < ntok ? __ldcg(pairs + e * M + base + tid) : -1;
            s_pair[tid] = p;
            s_rows[tid] = p >= 0 ? (p >> act_shift) : -1;
        }
        __syncthreads();
        const size_t blk = (size_t)eg * RB + rg * 4 + warp;
        const uint4* pa = wq + blk * KC * 32 + lane;
        const uint32_t* psa = ws + blk * (KC >> 1) * 32 + lane;
        auto issue = [&](int sp, int slot) {  // stage = chunk pair sp
            if (sp < NPAIR) {
                unsigned char* st = smem + slot * STAGE;
                // activations: 2 chunks x 64 tokens x 8 segments = 1024 x 16 B, 8 per thread
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int c = tid + 128 * i, kcl = c >> 9, tok = (c >> 3) & 63, seg = c & 7;
                    const int row = s_rows[tok];
                    const __nv_bfloat16* src = act + (size_t)(row >= 0 ? row : 0) * K + (2 * sp + kcl) * 64 + seg * 8;
                    unsigned char* dst = st + ((kcl * 64 + tok) * 8 + (seg ^ (tok & 7))) * 16;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((unsigned)__cvta_generic_to_shared(dst)),
                                 "l"(src), "r"(row >= 0 ? 16 : 0) : "memory");
                }
                #pragma unroll
                for (int m = 0; m < NM; m++) {
                    #pragma unroll
                    for (int u = 0; u < 2; u++)
                        cp16((uint32_t)__cvta_generic_to_shared(st + XS + (((warp * NM + m) * 2 + u) * 32 + lane) * 16),
                             pa + (m ? up_w : 0) + (size_t)(2 * sp + u) * 32);
                    cp4((uint32_t)__cvta_generic_to_shared(st + XS + WSZ + ((warp * NM + m) * 32 + lane) * 4),
                        psa + (m ? up_s : 0) + (size_t)sp * 32);
                }
            }
            cp_commit();
        };
        float acc[NM][NT][4];
        #pragma unroll
        for (int m = 0; m < NM; m++)
            #pragma unroll
            for (int j = 0; j < NT; j++) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;
        #pragma unroll
        for (int q = 0; q < D - 1; q++) issue(q, q);
        for (int sp = 0; sp < NPAIR; sp++) {
            cp_wait<D - 2>();
            __syncthreads();
            issue(sp + D - 1, (sp + D - 1) % D);
            const unsigned char* st = smem + (sp % D) * STAGE;
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                uint32_t a[NM][4][4];
                #pragma unroll
                for (int m = 0; m < NM; m++) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(st + XS + (((warp * NM + m) * 2 + u) * 32 + lane) * 16);
                    const uint32_t sw = *reinterpret_cast<const uint32_t*>(st + XS + WSZ + ((warp * NM + m) * 32 + lane) * 4);
                    const uint32_t s0 = scale2<GEN>(sw, 2 * u), s8 = scale2<GEN>(sw, 2 * u + 1);
                    const uint32_t* q = &wv.x;
                    #pragma unroll
                    for (int s2 = 0; s2 < 4; s2++) dq4(q[s2], s0, s8, a[m][s2]);
                }
                #pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const int tok = nt * 8 + g;
                    const unsigned char* xr = st + (u * 64 + tok) * 128;
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xr + ((2 * t) ^ g) * 16);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xr + ((2 * t + 1) ^ g) * 16);
                    #pragma unroll
                    for (int m = 0; m < NM; m++) {
                        mma(acc[m][nt], a[m][0], x0.x, x0.y);
                        mma(acc[m][nt], a[m][1], x0.z, x0.w);
                        mma(acc[m][nt], a[m][2], x1.x, x1.y);
                        mma(acc[m][nt], a[m][3], x1.z, x1.w);
                    }
                }
            }
        }
        cp_wait<0>();
        // epilogue: c0,c1 row g, tokens 2t,2t+1 of tile nt; c2,c3 row g+8
        const float gsc = __ldg(gs + eg) * 9.223372036854775808e18f;
        const int row0 = (rg * 4 + warp) * 16 + g;
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            float sq[2] = {0.f, 0.f};
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                const int row = row0 + ((q >> 1) << 3), col = nt * 8 + 2 * t + (q & 1);
                const int p = s_pair[col];
                float r;
                if (UP) {
                    const float gv = acc[0][nt][q] * gsc, uv = acc[NM - 1][nt][q] * gsc;
                    r = gv / (1.f + __expf(-gv)) * uv;
                } else {
                    r = __bfloat162float(__float2bfloat16(acc[0][nt][q] * gsc)) * __ldg(nw + row);
                    sq[q & 1] += r * r;
                }
                if (p >= 0) out[(size_t)p * out_ld + row] = __float2bfloat16(r);
            }
            if (!UP) {
                #pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    sq[0] += __shfl_xor_sync(0xffffffffu, sq[0], o);
                    sq[1] += __shfl_xor_sync(0xffffffffu, sq[1], o);
                }
                if (g == 0) {
                    const int p0 = s_pair[nt * 8 + 2 * t], p1 = s_pair[nt * 8 + 2 * t + 1];
                    if (p0 >= 0) atomicAdd(ss + p0, sq[0]);
                    if (p1 >= 0) atomicAdd(ss + p1, sq[1]);
                }
            }
        }
        __syncthreads();
    }
}

template <bool UP, bool GEN>
static void run_tiled(const torch::Tensor& act, int act_shift, int K, const torch::Tensor& pairs, const torch::Tensor& counts,
                      const torch::Tensor& actl, const torch::Tensor& poff, const torch::Tensor& meta, int M, int n_rg,
                      const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs, int RB, int up_off, int ls,
                      torch::Tensor& out, const torch::Tensor& nw, torch::Tensor& ss) {
    constexpr int NM = UP ? 2 : 1, SMEM = TILED_STAGES * (2 * 64 * 128 + 4 * NM * 2 * 512 + 4 * NM * 128);
    auto kern = moe_tiled<UP, GEN>;
    static int nb = 0;
    if (nb == 0) {
        if (g_nsm == 0) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev); }
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, 128, SMEM);
        if (nb < 1) nb = 1;
    }
    launch_pdl(kern, dim3(nb * g_nsm), dim3(128), SMEM,
        reinterpret_cast<const __nv_bfloat16*>(act.data_ptr()), act_shift, K,
        (const int*)pairs.data_ptr<int>(), (const int*)counts.data_ptr<int>(), (const int*)actl.data_ptr<int>(),
        (const int*)poff.data_ptr<int>(), (const int*)meta.data_ptr<int>(), M, n_rg,
        reinterpret_cast<const uint4*>(wq.data_ptr()), reinterpret_cast<const uint32_t*>(ws.data_ptr()),
        (const float*)gs.data_ptr<float>(), RB, up_off, ls,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)out.size(1), (const float*)nw.data_ptr<float>(),
        ss.data_ptr<float>());
}

void moe_tiled_call(torch::Tensor x, torch::Tensor pairs, torch::Tensor counts, torch::Tensor actl, torch::Tensor poff,
                    torch::Tensor meta, int64_t M, int64_t ls, torch::Tensor w13q, torch::Tensor w13s, torch::Tensor gs13,
                    torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs2, int64_t I, int64_t H, torch::Tensor inter,
                    torch::Tensor y, torch::Tensor nw, torch::Tensor ss, int64_t gen) {
    if (gen) {
        run_tiled<true, true>(x, 3, H, pairs, counts, actl, poff, meta, M, I / 64, w13q, w13s, gs13, 2 * I / 16, I / 16, ls, inter, nw, ss);
        run_tiled<false, true>(inter, 0, I, pairs, counts, actl, poff, meta, M, H / 64, w2q, w2s, gs2, H / 16, 0, ls, y, nw, ss);
    } else {
        run_tiled<true, false>(x, 3, H, pairs, counts, actl, poff, meta, M, I / 64, w13q, w13s, gs13, 2 * I / 16, I / 16, ls, inter, nw, ss);
        run_tiled<false, false>(inter, 0, I, pairs, counts, actl, poff, meta, M, H / 64, w2q, w2s, gs2, H / 16, 0, ls, y, nw, ss);
    }
}

void set_pdl(int64_t on) { g_pdl = on ? 1 : 0; }

void final_sum(torch::Tensor ids, torch::Tensor tw, torch::Tensor ss, torch::Tensor y, torch::Tensor out,
               int64_t ls, int64_t lc, double eps) {
    const int m = out.size(0), H = out.size(1);
    launch_pdl(final_kernel, dim3(m), dim3(H / 8 < 1024 ? H / 8 : 1024), 0,
               (const int*)ids.data_ptr<int>(), (const float*)tw.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
               reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               (int)ls, (int)lc, H, (float)eps);
}

void moe_up(torch::Tensor x, torch::Tensor pairs, torch::Tensor counts, torch::Tensor actl, torch::Tensor poff,
            torch::Tensor meta, int64_t M, int64_t ls, torch::Tensor wq, torch::Tensor ws, torch::Tensor gs,
            int64_t I, int64_t H, torch::Tensor inter, torch::Tensor nw, torch::Tensor ss,
            int64_t tt, int64_t ks, int64_t ww, int64_t gen, int64_t max_items) {
    if (gen) dispatch<true, true>(tt, ks, ww, 3, x, 3, H, pairs, counts, actl, poff, meta, M, I / 16, wq, ws, gs, 2 * I / 16, I / 16, ls, inter, nw, ss, max_items);
    else dispatch<true, false>(tt, ks, ww, 3, x, 3, H, pairs, counts, actl, poff, meta, M, I / 16, wq, ws, gs, 2 * I / 16, I / 16, ls, inter, nw, ss, max_items);
}

void moe_down(torch::Tensor inter, torch::Tensor pairs, torch::Tensor counts, torch::Tensor actl, torch::Tensor poff,
              torch::Tensor meta, int64_t M, int64_t ls, torch::Tensor wq, torch::Tensor ws, torch::Tensor gs,
              int64_t I, int64_t H, torch::Tensor y, torch::Tensor nw, torch::Tensor ss,
              int64_t tt, int64_t ks, int64_t ww, int64_t gen, int64_t max_items) {
    if (gen) dispatch<false, true>(tt, ks, ww, 3, inter, 0, I, pairs, counts, actl, poff, meta, M, H / 16, wq, ws, gs, H / 16, 0, ls, y, nw, ss, max_items);
    else dispatch<false, false>(tt, ks, ww, 3, inter, 0, I, pairs, counts, actl, poff, meta, M, H / 16, wq, ws, gs, H / 16, 0, ls, y, nw, ss, max_items);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("route", &route);
    m.def("moe_up", &moe_up);
    m.def("moe_down", &moe_down);
    m.def("final_sum", &final_sum);
    m.def("set_pdl", &set_pdl);
    m.def("moe_tiled_call", &moe_tiled_call);
}
