// okc_attn clslide: sliding-window verify attention (8 query tokens per request, FP8 K/V cache). One cluster of 16 CTAs per
// (request, kv head). Each CTA gathers its keys (at most 136 of window + 8 <= 2176) up front, computes S and a local softmax in
// three chunks, and the partials are combined over distributed shared memory: no workspace, no merge kernel.
// Math: fp8 q (as stock), e4m3 QK with fp32 accumulate, fp32 online softmax, fp16 P and exact fp16 V. Sliding window only.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace okc {
// CL_WS=1: a 5th (producer) warp issues the gathers chunk by chunk and signals one mbarrier per chunk (cp.async.mbarrier.arrive);
// the 4 consumer warps convert V and run QK^T / PV of chunk c while later chunks are still in flight. CL_WS=0: one burst gather.
#ifndef CL_WS
#define CL_WS 0
#endif
constexpr int HD = 64, QL = 8, NTHR = 128, NTHRL = CL_WS ? NTHR + 32 : NTHR;
constexpr int NC16 = 16, MAXK = 144;  // keys per CTA: 144 = 18 n8 tiles = 9 k16 steps; 16 CTAs x 136 keys cover 2176 = window + 8 at most 2168 + 8
constexpr int CL_CHUNKS = 3;  // 18 n8 key tiles split into 3 chunks of 6 (even, so each chunk is whole k16 steps)
constexpr int KT = MAXK / 8, KTC = KT / CL_CHUNKS, KSC = KTC / 2;
static_assert(KT % CL_CHUNKS == 0 && KTC % 2 == 0, "chunks must split the 18 n8 tiles into an even number of tiles");
constexpr int OFF_K = 0, OFF_V = MAXK * 64, OFF_H = 2 * MAXK * 64, SMEM_TOTAL = OFF_H + MAXK * 128;
constexpr int OFF_BAR = SMEM_TOTAL, SMEM_ALL = SMEM_TOTAL + (CL_WS ? 64 : 0), KC = MAXK / CL_CHUNKS, PPL = KC * 4 / 32;
static_assert(PPL > 0 && KC * 4 % 32 == 0, "chunk gather pairs must split over 32 lanes");
constexpr int PACC_LD = 68, OFF_PM = 64 * PACC_LD * 4;  // exchange buffer aliases the raw K/V region (17920 B <= 18432 B)

struct Params {
    const __nv_bfloat16* q; long long q_row;
    const uint8_t* kc; const uint8_t* vc; long long kv_row;
    const int* pt; long long pt_row; const int* lens;
    __nv_bfloat16* out;
    int nkv, win; float c2;
};

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void ldm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_q(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_p(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t cvt_e4m3x2_f16x2(uint32_t two) {
    uint32_t d; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"((unsigned short)two)); return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t pack_b2(float lo, float hi) { __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t pack_q4(const __nv_bfloat16* s) {
    uint2 u = *reinterpret_cast<const uint2*>(s);
    float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x)), b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
    uint32_t lo = __nv_cvt_float2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3), hi = __nv_cvt_float2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_cp_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_wait0(uint32_t b) {   // each chunk barrier completes exactly once (phase 0); bounded spin: a protocol bug traps instead of hanging
    uint32_t ok = 0, n = 0;
    while (!ok) {
        asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], 0;\nselp.u32 %0, 1, 0, P;\n}" : "=r"(ok) : "r"(b) : "memory");
        if (++n > (1u << 24)) __trap();
    }
}
__device__ __forceinline__ void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ float ld_remote(uint32_t a) { float v; asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ float2 ld_remote2(uint32_t a) {
    float2 v; asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}

template <int NC>
__global__ void __cluster_dims__(NC, 1, 1) __launch_bounds__(NTHRL, 1) clslide_kernel(const __grid_constant__ Params p) {
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* Ks = smem + OFF_K; uint8_t* Vs = smem + OFF_V; uint8_t* Vh = smem + OFF_H;
    const int r = blockIdx.x, h = blockIdx.y, b = blockIdx.z, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t bf = sa(smem) + OFF_BAR;
#if CL_WS
    if (tid == 0) {
        for (int i = 0; i < CL_CHUNKS; i++) mb_init(bf + i * 8, 32);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const bool producer = tid >= NTHR;
#else
    const bool producer = false;
#endif
    // Q fragments first: independent of the page-table chain below
    uint32_t qa[2][4];
    if (!producer) {
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
            for (int rr = 0; rr < 4; rr++)
                qa[ks][rr] = pack_q4(p.q + (long long)(b * QL + 2 * w + (rr & 1)) * p.q_row + (h * 8 + g) * HD + ks * 32 + (rr >> 1) * 16 + 4 * t);
    }
    int Lk, lo, span, per, beg, end, nk;
    const int* ptb;
    auto geom = [&](int L) {
        Lk = L; lo = max(0, Lk - QL - p.win); span = Lk - lo;
        per = span > 0 ? ((span + NC - 1) / NC + 7) / 8 * 8 : 0;  // multiple of 8; <= MAXK because span <= window + 8 <= 2176 (wrapper-checked)
        beg = lo + r * per; end = min(beg + per, Lk); nk = max(0, min(per, end - beg));
        ptb = p.pt + (long long)b * p.pt_row + beg;
    };
    const int Lreal = p.lens[b];
    geom(Lreal);
#if CL_WS
    if (producer) {
        const int ln = tid & 31;
        int pi[CL_CHUNKS * PPL];
#pragma unroll
        for (int ch = 0; ch < CL_CHUNKS; ch++)
#pragma unroll
            for (int i = 0; i < PPL; i++) {
                const int key = ch * KC + ((ln + 32 * i) >> 2);
                pi[ch * PPL + i] = key < nk ? ptb[key] : 0;
            }
#pragma unroll
        for (int ch = 0; ch < CL_CHUNKS; ch++) {
#pragma unroll
            for (int i = 0; i < PPL; i++) {
                const int key = ch * KC + ((ln + 32 * i) >> 2), c = (ln + 32 * i) & 3;
                const bool ok = key < nk;
                const long long off = ok ? (long long)pi[ch * PPL + i] * p.kv_row + h * HD + c * 16 : 0;
                const uint32_t sw = key * HD + ((c ^ ((key >> 1) & 3)) << 4);
                cp16(sa(Ks) + sw, p.kc + off, ok ? 16 : 0);
                cp16(sa(Vs) + sw, p.vc + off, ok ? 16 : 0);
            }
            mb_cp_arrive(bf + ch * 8);
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        cluster_sync();   // the producer takes part in the two cluster barriers below, then leaves
        cluster_sync();
        return;
    }
#else
    // burst: every thread loads its own page-table entries and issues all its 16 B gathers at once
    auto gather = [&]() {
#pragma unroll
        for (int i = 0; i < 5; i++) {
            const int key = (tid >> 2) + 32 * i, c = tid & 3;
            if (key < MAXK) {
                const bool ok = key < nk;
                const long long off = ok ? (long long)ptb[key] * p.kv_row + h * HD + c * 16 : 0;
                const uint32_t sw = key * HD + ((c ^ ((key >> 1) & 3)) << 4);
                cp16(sa(Ks) + sw, p.kc + off, ok ? 16 : 0);
                cp16(sa(Vs) + sw, p.vc + off, ok ? 16 : 0);
            }
        }
    };
    gather();
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 5; u++) {
        const int ci = tid + u * NTHR;
        if (ci < MAXK * 4) {
            const int key = ci >> 2, c = ci & 3;
            uint4 raw = *reinterpret_cast<const uint4*>(Vs + key * HD + ((c ^ ((key >> 1) & 3)) << 4));
            uint4 o0 = make_uint4(cvt_e4m3x2_f16x2(raw.x), cvt_e4m3x2_f16x2(raw.x >> 16), cvt_e4m3x2_f16x2(raw.y), cvt_e4m3x2_f16x2(raw.y >> 16));
            uint4 o1 = make_uint4(cvt_e4m3x2_f16x2(raw.z), cvt_e4m3x2_f16x2(raw.z >> 16), cvt_e4m3x2_f16x2(raw.w), cvt_e4m3x2_f16x2(raw.w >> 16));
            uint8_t* dst = Vh + key * 128;
            *reinterpret_cast<uint4*>(dst + (((2 * c) ^ (key & 7)) << 4)) = o0;
            *reinterpret_cast<uint4*>(dst + (((2 * c + 1) ^ (key & 7)) << 4)) = o1;
        }
    }
    __syncthreads();
#endif
    const int pos0 = Lk - QL + 2 * w, pos1 = pos0 + 1, wlo0 = pos0 - p.win, wlo1 = pos1 - p.win;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    // The same math in a loop over chunks of 48 keys with a running max (smaller straight-line code than one unrolled pass)
#pragma unroll 1
    for (int ch = 0; ch < CL_CHUNKS; ch++) {
#if CL_WS
        mb_wait0(bf + ch * 8);   // chunk ch's K and V gathers landed; convert its V to fp16 while later chunks are still in flight
#pragma unroll
        for (int u = 0; u < (KC * 4 + NTHR - 1) / NTHR; u++) {
            const int ci = tid + u * NTHR;
            if (ci < KC * 4) {
                const int key = ch * KC + (ci >> 2), c = ci & 3;
                uint4 raw = *reinterpret_cast<const uint4*>(Vs + key * HD + ((c ^ ((key >> 1) & 3)) << 4));
                uint4 o0 = make_uint4(cvt_e4m3x2_f16x2(raw.x), cvt_e4m3x2_f16x2(raw.x >> 16), cvt_e4m3x2_f16x2(raw.y), cvt_e4m3x2_f16x2(raw.y >> 16));
                uint4 o1 = make_uint4(cvt_e4m3x2_f16x2(raw.z), cvt_e4m3x2_f16x2(raw.z >> 16), cvt_e4m3x2_f16x2(raw.w), cvt_e4m3x2_f16x2(raw.w >> 16));
                uint8_t* dst = Vh + key * 128;
                *reinterpret_cast<uint4*>(dst + (((2 * c) ^ (key & 7)) << 4)) = o0;
                *reinterpret_cast<uint4*>(dst + (((2 * c + 1) ^ (key & 7)) << 4)) = o1;
            }
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");   // the 4 consumer warps: V^T-free fp16 tile of this chunk is complete
#endif
        float sc[KTC][4];
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < KTC; j++) {
            const int jj = ch * KTC + j;
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            const int kl = 8 * jj + (lane & 7), m = lane >> 3;
            uint32_t kf[4];
            ldm4(kf, sa(Ks) + kl * HD + ((m ^ ((kl >> 1) & 3)) << 4));
            mma_q(sc[j], qa[0], kf[0], kf[1]);
            mma_q(sc[j], qa[1], kf[2], kf[3]);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int kloc = 8 * jj + 2 * t + (e & 1), gk = beg + kloc;
                const int ps = (e & 2) ? pos1 : pos0, wl = (e & 2) ? wlo1 : wlo0;
                float v = sc[j][e] * p.c2;
                v = (kloc < nk && gk <= ps && gk >= wl) ? v : -INFINITY;
                sc[j][e] = v;
                if (e & 2) mx1 = fmaxf(mx1, v); else mx0 = fmaxf(mx0, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
        const float a0 = ex2(m0 - u0), a1 = ex2(m1 - u1);
        m0 = n0; m1 = n1; l0 *= a0; l1 *= a1;
#pragma unroll
        for (int n = 0; n < 8; n++) { acc[n][0] *= a0; acc[n][1] *= a0; acc[n][2] *= a1; acc[n][3] *= a1; }
#pragma unroll
        for (int j = 0; j < KTC; j++) {
            sc[j][0] = ex2(sc[j][0] - u0); sc[j][1] = ex2(sc[j][1] - u0);
            sc[j][2] = ex2(sc[j][2] - u1); sc[j][3] = ex2(sc[j][3] - u1);
            l0 += sc[j][0] + sc[j][1]; l1 += sc[j][2] + sc[j][3];
        }
#pragma unroll
        for (int kk = 0; kk < KSC; kk++) {
            uint32_t pa[4] = {pack_h2(sc[2 * kk][0], sc[2 * kk][1]), pack_h2(sc[2 * kk][2], sc[2 * kk][3]),
                              pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
            for (int np = 0; np < 4; np++) {
                const int m = lane >> 3, key = 16 * (ch * KSC + kk) + (m & 1) * 8 + (lane & 7), c2i = 2 * np + (m >> 1);
                uint32_t vf[4];
                ldm4t(vf, sa(Vh) + key * 128 + ((c2i ^ (key & 7)) << 4));
                mma_p(acc[2 * np], pa, vf[0], vf[1]);
                mma_p(acc[2 * np + 1], pa, vf[2], vf[3]);
            }
        }
    }
    const float mx0 = m0, mx1 = m1;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#if CL_WS
    asm volatile("bar.sync 1, 128;" ::: "memory");  // consumers only (the producer sits in the cluster barrier)
#else
    __syncthreads();  // the exchange buffer overlaps the raw K/V tiles other warps may still be reading
#endif
    float* Pacc = reinterpret_cast<float*>(smem);
    float* Pm = reinterpret_cast<float*>(smem + OFF_PM); float* Pl = Pm + 64;
    const int r0 = 16 * w + g, r1 = r0 + 8;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        *reinterpret_cast<float2*>(Pacc + r0 * PACC_LD + 8 * n + 2 * t) = make_float2(acc[n][0], acc[n][1]);
        *reinterpret_cast<float2*>(Pacc + r1 * PACC_LD + 8 * n + 2 * t) = make_float2(acc[n][2], acc[n][3]);
    }
    if (t == 0) { Pm[r0] = mx0; Pl[r0] = l0; Pm[r1] = mx1; Pl[r1] = l1; }
    cluster_sync();
    // combine: CTA r finalizes rows [r*64/NC, (r+1)*64/NC); warp w takes rows w, w+4, ...
    constexpr int NROW = 64 / NC;
    for (int ri = w; ri < NROW; ri += 4) {
        const int row = r * NROW + ri;
        float mj = -INFINITY, lj = 0.f;
        if (lane < NC) {
            const uint32_t rb = mapa(sa(Pm), lane);
            mj = ld_remote(rb + row * 4); lj = ld_remote(rb + (64 + row) * 4);
        }
        float M = mj;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float wj = (mj == -INFINITY) ? 0.f : ex2(mj - M);
        float L = wj * lj;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
        float2 o2 = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float wc = __shfl_sync(0xffffffffu, wj, c);
            const float2 a = ld_remote2(mapa(sa(Pacc), c) + (row * PACC_LD + 2 * lane) * 4);
            o2.x += wc * a.x; o2.y += wc * a.y;
        }
        const float inv = L > 0.f ? 1.f / L : 0.f;
        *reinterpret_cast<uint32_t*>(p.out + (long long)(b * QL + (row >> 3)) * (p.nkv * 8 * HD) + (h * 8 + (row & 7)) * HD + 2 * lane) =
            pack_b2(o2.x * inv, o2.y * inv);
    }
    cluster_sync();  // no CTA leaves while its shared memory is still being read
}
}  // namespace okc

// ws is unused (the combine is in-cluster). NS must be 16 (the cluster size); the wrapper only calls this for batch x kv heads <= 16.
extern "C" int okc_verify_launch(int64_t q, int64_t q_row, int64_t kc, int64_t vc, int64_t kv_row, int64_t pt, int64_t pt_row, int64_t lens,
                                 int64_t out, int64_t ws, int64_t B, int64_t nkv, int64_t NS, int64_t win, double c2, void* stream) {
    using namespace okc;
    static bool once = false;
    if (!once) {
        cudaFuncSetAttribute(clslide_kernel<NC16>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cudaFuncSetAttribute(clslide_kernel<NC16>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALL);
        once = true;
    }
    if (win < 0 || NS != 16) return (int)cudaErrorInvalidValue;
    Params p;
    p.q = reinterpret_cast<const __nv_bfloat16*>(q); p.q_row = q_row;
    p.kc = reinterpret_cast<const uint8_t*>(kc); p.vc = reinterpret_cast<const uint8_t*>(vc); p.kv_row = kv_row;
    p.pt = reinterpret_cast<const int*>(pt); p.pt_row = pt_row; p.lens = reinterpret_cast<const int*>(lens);
    p.out = reinterpret_cast<__nv_bfloat16*>(out); p.nkv = (int)nkv; p.win = (int)win; p.c2 = (float)c2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    clslide_kernel<NC16><<<dim3(NC16, nkv, B), NTHRL, SMEM_ALL, st>>>(p);
    return (int)cudaGetLastError();
}
