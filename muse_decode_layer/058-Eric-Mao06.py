# okc: problem=muse_decode_layer
"""SGLang's decoder layer with the glue fused into a few Triton kernels.

Kept from SGLang: the cuBLAS projections, FA3, the attention output norm-gate, and the Marlin
expert path (moe_align_block_size, two moe_wna16_marlin_gemm, silu_and_mul, post-expert norm).

Replaced:
  * FusedQKNorm + three FP8 casts + store_cache  ->  one kernel: per-head RMSNorm of q and k,
    interleaved RoPE (sliding), q to FP8 for FA3, k and v to FP8 written straight into the
    cache rows.
  * FP32 router GEMV + FusedMuseSparkRouting + the local-id arithmetic + the expert-map gather
    -> two kernels on the side stream: a split-K GEMM (FP32 weights with FP32 FMA, exact, up to
    8 tokens; the BF16 hi + lo pair on the tensor cores above, as SGLang), then one program per
    token: sum the partials, sigmoid, bias, top-8, renormalize, local expert ids.
  * fused_post_expert_norm_weighted_sum (a chain of torch ops at <= 16 tokens) -> one kernel.
  * Both residual boundaries -> one Triton kernel each; the FFN one reads the sliced unpooler
    output directly (no zero pad).
  * The pre-expert RMSNorm -> a Triton row kernel.

Later (see research/notes/muse_decode_layer.md): the component kernels of the attention, MoE
and projection lanes; the MoE route kernel on the router's side stream; and programmatic
dependent launch (PDL) for our own CUDA, Triton and MoE kernels: each is launched with
programmatic stream serialization and executes griddepcontrol.wait before touching any memory,
so only launch latency overlaps the previous kernel's tail (ctypes is used only to pass kernel
arguments to cuLaunchKernelEx). The MoE kernels use the MoE lane's own PDL (its 025), and the split-K Triton GEMM is launched normally (both measured slower otherwise).

cc-layer-054: cu-layer-prof-021 (052 + the attention lane's verify head1 / V5MINI / V5EXPI) + cu-layer-epi-017's
route_top8 at 9..64 tokens + cu-layer-prof-008's padded pz reduce rows at 9..16 tokens.

cc-layer-060: 059-hm (the exact HM 12-bit codec) + cu-layer-epi-022's NORMW epilogue on the PX pooler at
17..32 tokens + cu-layer-unpool-017's w1z exception warp off the x ring through 16 tokens.

cu-layer-epi-025: cc-layer 061-slc + FUSE: the cluster boundary (<= 32 tokens) takes both of its RMSNorms
from one block + cluster reduction instead of two in series.
"""
_SHARED_SRC_000 = r'''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

#define NEG_INF (__int_as_float(0xff800000))
#ifndef BSCF
#define BSCF 0
#endif
#ifndef BLZY
#define BLZY 0
#endif
#ifndef BONL
#define BONL 0
#endif
#define BLZY_T 8.0f
#define ONE_H2 0x3C003C00u
#define BLK 32
#define NT (NWARPS * 32)
#define KP (HKV / 2)
#define ROWB (HKV * 64)
#define STAGE_BYTES (2 * BLK * 128)

__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
__device__ __forceinline__ u16 f2bf(float f) {
    u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16h(u32 dst, const void* src, unsigned long long pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol));
}
__device__ __forceinline__ unsigned long long pol_evict_first() {
    unsigned long long p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ unsigned long long pol_evict_last() {
    unsigned long long p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void stg2h(float* a, float x, float y, unsigned long long pol) {
    asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(a), "f"(x), "f"(y), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
// one arrival on the mbarrier once all of this thread's earlier cp.asyncs have landed (counted in its init count)
__device__ __forceinline__ void cp_mbar_arrive_noinc(u32 a) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint4 lds128(u32 addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}
__device__ __forceinline__ void sts32(u32 addr, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(addr), "r"(v)); }
__device__ __forceinline__ uint2 lds64d(u32 addr) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
    return v;
}
// transpose of an 8 x 8 16-bit tile held as an mma fragment (lane (g, t): row g, cols 2t, 2t + 1)
__device__ __forceinline__ u32 movt(u32 a) {
    u32 d; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a)); return d;
}
// decode K ring swizzle: swap-AB (DSW) reads 16-B chunk 4 h + t of key rows g, g + 8, so odd keys move by 4 chunks
#if DSW
#define KSW(key) (((key) & 1) << 2)
#else
#define KSW(key) ((key) & 1)
#endif
__device__ __forceinline__ void mma_fp8(float* d, const u32* a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 pack_h2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e2h(u32 x16) {
    u32 r; u16 x = (u16)x16; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ u32 pack_e4(float a, float b, float c, float d) {
    u16 lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return (u32)lo | ((u32)hi << 16);
}
// VM (swap-AB): the CTA's warp merge on a tile of whole mma fragments. Head pair P = 4h + t (local heads 2P, 2P + 1)
// and dim pair dp = 4g + mt hold acc[h][mt] as is ((2dp, 2P), (2dp, 2P + 1), (2dp + 1, 2P), (2dp + 1, 2P + 1)) in
// 16-B chunk VCH(P, dp), so a lane stores its 8 fragments with 8 STS.128 and no register moves (the [32][33] float
// tile took 32 scalar STS, 2-way conflicted). The swizzle keeps the stores and the merge's LDS.128 conflict-free.
#define VMG (VM && DSW)
#define VCH(P, dp) ((P) * 32 + ((dp) ^ ((P) & 3) ^ (((dp) >> 3) & 1)))
// DKH1: one KV head per CTA (NHK = 1) instead of a pair; HCL = the query heads a CTA (and its cluster) attends for
#if DKH1
#define NHK 1
#else
#define NHK 2
#endif
#define HCL (8 * NHK)
#if CLUSTER
// DCS = CTAs per cluster: NSPLIT (a request's splits merge on chip into the gated output), or fewer with
// DHCL 1 (each cluster of DCS consecutive splits merges on chip into one partial; the combine takes NSPLIT / DCS)
#ifndef DCS
#define DCS NSPLIT
#endif
#ifndef DHCL
#define DHCL 0
#endif
#define CLDIMS __cluster_dims__(DCS, 1, 1)
// heads each CTA of a cluster finishes; with more CTAs than heads (DKH1, DCS 16), ranks HCL.. finish none
#define HPCD ((HCL / DCS) > 0 ? (HCL / DCS) : 1)
#else
#define CLDIMS
#endif
// thread-block clusters: the NSPLIT CTAs of one (request, KV pair) merge their partials through
// distributed shared memory, so one kernel writes the gated output (no second launch)
__device__ __forceinline__ void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ u32 dsm_map(u32 addr, u32 rank) {
    u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ float dsm_f(u32 a) {
    float v; asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float2 dsm_f2(u32 a) {
    float2 v; asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}
// merge row `row` of the cluster's NSPLIT partial tiles (o at cbase + (row * 64 + d) * 4, m and l at
// moff / loff + row * 4); lane owns dims 2 lane, 2 lane + 1; gated RMSNorm; returns packed bf16x2
__device__ __forceinline__ u32 cluster_merge_row(u32 cbase, u32 moff, u32 loff, int row, int lane, u32 gw, float vs) {
    float mr[NSPLIT], lr[NSPLIT];
    float2 orr[NSPLIT];
#pragma unroll
    for (int r = 0; r < NSPLIT; ++r) {
        const u32 rb = dsm_map(cbase, (u32)r);
        mr[r] = dsm_f(rb + moff + row * 4);
        lr[r] = dsm_f(rb + loff + row * 4);
        orr[r] = dsm_f2(rb + (row * 64 + 2 * lane) * 4);
    }
    float M = NEG_INF;
#pragma unroll
    for (int r = 0; r < NSPLIT; ++r) M = fmaxf(M, mr[r]);
    float Lt = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int r = 0; r < NSPLIT; ++r) {
        const float wt = ex2(mr[r] - M);
        Lt += wt * lr[r]; o0 += wt * orr[r].x; o1 += wt * orr[r].y;
    }
    float a0 = o0 / Lt * vs, a1 = o1 / Lt * vs;
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rr = rsqrtf(ss / 64.0f + 1e-5f);
    const float g0 = bf2f(gw & 0xffff), g1 = bf2f(gw >> 16);
    const float y0 = a0 * rr / (1.0f + __expf(-g0)), y1 = a1 * rr / (1.0f + __expf(-g1));
    return (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
}
#if CLUSTER
// push merge (PUSH 1): each CTA st.async's head h's partial (o[64], m, l) straight into the inbox of the CTA that
// finishes h (plain stores when that is itself), and the inbox mbarrier counts the bytes and the local arrivals.
// No cluster barrier and no remote read on the critical path
// (the pull merge spent ~1.7 us of the B=1 sliding step in two cluster syncs and a DSMEM round trip, cc-attn-002).
#define IBS 72  // inbox row stride in floats: o[64], m, l, pad (288 B rows keep the v4 stores 16-B aligned)
__device__ __forceinline__ void st_async4(u32 a, float x, float y, float z, float w, u32 mb) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mb) : "memory");
}
__device__ __forceinline__ void st_async2(u32 a, float x, float y, u32 mb) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                 :: "r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl0(u32 a) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
                 "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(a), "r"(0u) : "memory");
}
// st.async writes a remote CTA's shared memory only, so a CTA's partials for its own heads go in with plain stores
// and one release arrive per writing thread on its own inbox mbarrier
__device__ __forceinline__ void st_local4(u32 a, float x, float y, float z, float w) {
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void st_local2(u32 a, float x, float y) {
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cta(u32 a) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.release.cta.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
// merge head j of this CTA from the local inbox ([DCS sources][HPCD heads] rows); lane owns dims
// 2 lane, 2 lane + 1; s0, s1 = sigmoid(gate); gated RMSNorm; returns packed bf16x2
__device__ __forceinline__ u32 inbox_merge_row(const float* ib, int j, int lane, float s0, float s1, float vs) {
#if DTRIM
    // vs is 1 / v_scale here. m and l in one 8-B load per source; 1 / Lt and v_scale folded into the RMS eps, so no
    // IEEE divide sits on the chain: (o v / Lt) rsqrt(mean((o v / Lt)^2) + eps) = o rsqrt(mean(o^2) + eps (Lt / v)^2)
    float2 ml[DCS], orr[DCS];
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float* row = ib + (r * HPCD + j) * IBS;
        ml[r] = *reinterpret_cast<const float2*>(row + 64);
        orr[r] = *reinterpret_cast<const float2*>(row + 2 * lane);
    }
    float M = NEG_INF;
#pragma unroll
    for (int r = 0; r < DCS; ++r) M = fmaxf(M, ml[r].x);
    float Lt = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float wt = ex2(ml[r].x - M);
        Lt += wt * ml[r].y; o0 += wt * orr[r].x; o1 += wt * orr[r].y;
    }
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float lv = Lt * vs;
    const float rr = rsqrtf(ss / 64.0f + 1e-5f * lv * lv);
    const float y0 = o0 * rr * s0, y1 = o1 * rr * s1;
    return (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
#else
    float mr[DCS], lr[DCS];
    float2 orr[DCS];
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float* row = ib + (r * HPCD + j) * IBS;
        mr[r] = row[64];
        lr[r] = row[65];
        orr[r] = *reinterpret_cast<const float2*>(row + 2 * lane);
    }
    float M = NEG_INF;
#pragma unroll
    for (int r = 0; r < DCS; ++r) M = fmaxf(M, mr[r]);
    float Lt = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float wt = ex2(mr[r] - M);
        Lt += wt * lr[r]; o0 += wt * orr[r].x; o1 += wt * orr[r].y;
    }
    float a0 = o0 / Lt * vs, a1 = o1 / Lt * vs;
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rr = rsqrtf(ss / 64.0f + 1e-5f);
    const float y0 = a0 * rr * s0, y1 = a1 * rr * s1;
    return (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
#endif
}
// DHCL: the same merge of head j, kept as the cluster's partial (o unnormalized, m, l) for the split combine.
// A cluster with no keys for this request (every source m = -inf) gives m = -inf, l = 0, o = 0.
__device__ __forceinline__ void inbox_merge_part(const float* ib, int j, int lane, float& M, float& Lt, float& o0,
                                                 float& o1) {
    float mr[DCS], lr[DCS];
    float2 orr[DCS];
#pragma unroll
    for (int r = 0; r < DCS; ++r) {
        const float* row = ib + (r * HPCD + j) * IBS;
        mr[r] = row[64];
        lr[r] = row[65];
        orr[r] = *reinterpret_cast<const float2*>(row + 2 * lane);
    }
    M = NEG_INF;
#pragma unroll
    for (int r = 0; r < DCS; ++r) M = fmaxf(M, mr[r]);
    Lt = 0.f; o0 = 0.f; o1 = 0.f;
    if (M != NEG_INF) {
#pragma unroll
        for (int r = 0; r < DCS; ++r) {
            const float wt = ex2(mr[r] - M);
            Lt += wt * lr[r]; o0 += wt * orr[r].x; o1 += wt * orr[r].y;
        }
    }
}
#endif

__device__ __forceinline__ int row_of(const int* ptb, int p) {
#if PS == 0
    return __ldg(ptb + p);
#elif defined(PGN)
    return __ldg(ptb + p / PGN) * PGN + p % PGN;
#else
    return (__ldg(ptb + (p >> PS)) << PS) | (p & ((1 << PS) - 1));
#endif
}

#ifndef DORD
#define DORD 0
#endif
#if DORD
// 058: attn_decode's request slot y (blockIdx.y) -> a request by length rank (0 = longest, ties by index):
// slots 0..h-1 -> ranks 0..h-1, slots h..nb-1 -> ranks nb-1..h (nb <= 32), as attn_verify5's V5ORD 2. In the one-wave
// split grid an SM holds slot y's CTAs next to slot y + nb/2's, so a long request shares the SM with a short one.
// Every warp computes it from the step's lengths; *seq gets the chosen request's length from the same load.
__device__ __forceinline__ int d_order_b(const int* __restrict__ seq_lens, int y, int nb, int* seq) {
    const int lane = threadIdx.x & 31;
    const int len = lane < nb ? __ldg(seq_lens + lane) : -1;
    int rank = 0;
#pragma unroll 8
    for (int i = 0; i < nb; ++i) {
        const int li = __shfl_sync(0xffffffffu, len, i);
        rank += (li > len || (li == len && i < lane)) ? 1 : 0;
    }
    const int h = nb >> 1;
    const int want = y < h ? y : nb - 1 + h - y;
    const u32 m = __ballot_sync(0xffffffffu, lane < nb && rank == want);
    const int b = __ffs((int)m) - 1;
    *seq = __shfl_sync(0xffffffffu, len, b);
    return b;
}
#endif

'''
_SHARED_SRC_001 = '''#define TT {TT}
#define PREW {PREW}
#define FUSE {FUSE}
#define KDIM 8192
#define KS 256
#define MULT 0.1767766952966369f
__device__ __forceinline__ float4 ld_stream4(const float* p) {
    float4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float dot8(float4 a, float4 b, float4 c, float4 d, float acc) {
    acc = fmaf(a.x, c.x, acc); acc = fmaf(a.y, c.y, acc); acc = fmaf(a.z, c.z, acc); acc = fmaf(a.w, c.w, acc);
    acc = fmaf(b.x, d.x, acc); acc = fmaf(b.y, d.y, acc); acc = fmaf(b.z, d.z, acc); acc = fmaf(b.w, d.w, acc);
    return acc;
}
// one halving step of the warp reduce-scatter (compile-time sizes, so v stays in registers)
template <int S, int OFF, int NV>
__device__ __forceinline__ void halve(float (&v)[NV], int lane) {
    if constexpr (S >= 1) {
        const bool hi = (lane & OFF) != 0;
#pragma unroll
        for (int j = 0; j < S; ++j) {
            const float send = hi ? v[j] : v[j + S];
            const float keep = hi ? v[j + S] : v[j];
            v[j] = keep + __shfl_xor_sync(0xffffffffu, send, OFF);
        }
        halve<S / 2, OFF / 2, NV>(v, lane);
    }
}

extern "C" __global__ void __launch_bounds__(256)
router_gemv_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ ws, int T
#if FUSE
                , unsigned int* __restrict__ ctr, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
                int* __restrict__ ids, float* __restrict__ wts, int* __restrict__ lids
#endif
                )
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * 32 + warp * 4;
    const int k0 = blockIdx.y * KS + 4 * lane;
    float4 wv[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        wv[r][0] = ld_stream4(w + (size_t)(row0 + r) * KDIM + k0);
        wv[r][1] = ld_stream4(w + (size_t)(row0 + r) * KDIM + k0 + 128);
    }
#if PREW
    // the weights are constants (no kernel writes them): loaded before the PDL wait; x after it
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    constexpr int NV = 4 * TT;  // partial sums per lane: v[r * TT + t]
    float v[NV];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f), x1 = x0;
        if (t < T) {
            x0 = __ldcg(reinterpret_cast<const float4*>(x + (size_t)t * KDIM + k0));
            x1 = __ldcg(reinterpret_cast<const float4*>(x + (size_t)t * KDIM + k0 + 128));
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r * TT + t] = dot8(wv[r][0], wv[r][1], x0, x1, 0.f);
    }
    halve<NV / 2, 16, NV>(v, lane);
#pragma unroll
    for (int o = 16 / NV; o >= 1; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
    constexpr int SH = (NV == 32) ? 0 : (NV == 16) ? 1 : (NV == 8) ? 2 : 3;
    if ((lane & ((1 << SH) - 1)) == 0) {
        const int idx = lane >> SH, r = idx / TT, t = idx % TT;
        if (t < T) ws[((size_t)blockIdx.y * T + t) * 256 + row0 + r] = v[0];
    }
#if FUSE
    // One token (TT 1): the last CTA to arrive finishes the routing as _routing_top8_kernel does: the sum of
    // the K-slice partials, sigmoid, bias, top 8 (ties to the lower expert id), renormalize, local ids.
    // ctr is zero between calls: the last CTA sets it back. FUSE 1: a fence in every thread and a 64-bit
    // shuffle top 8; FUSE 2: one acq_rel ticket per CTA after the barrier and a redux.sync top 8.
    __shared__ unsigned int s_last;
    __shared__ float s_sc[256];
#if FUSE == 1
    __shared__ unsigned long long s_key[256];
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(ctr, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
#else
    __shared__ unsigned int s_key[256];
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ctr) : "memory");
        s_last = old == gridDim.x * gridDim.y - 1;
        if (s_last) *ctr = 0u;
    }
    __syncthreads();
    if (!s_last) return;
#endif
    const int e = threadIdx.x;
    float lg = 0.f;
#pragma unroll
    for (int s = 0; s < KDIM / KS; ++s) lg += __ldcg(ws + (size_t)s * 256 + e);
    const float sc = 1.f / (1.f + __expf(-lg * MULT));
    float b = sc + bias[e];
    if (b == 0.f) b = 0.f;  // -0 and +0 compare equal
    unsigned int bits = __float_as_uint(b);
    bits ^= (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
#if FUSE == 1
    s_key[e] = ((unsigned long long)bits << 32) | (unsigned int)(255 - e);
#else
    s_key[e] = bits;  // every key >= 0x00800000, so 0 marks a taken one
#endif
    s_sc[e] = sc;
    __syncthreads();
    if (warp == 0) {
        int myid = 0;
        float mysc = 0.f;
#if FUSE == 2
        unsigned int k[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = s_key[lane + 32 * j];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const unsigned int m = __reduce_max_sync(0xffffffffu,
                max(max(max(k[0], k[1]), max(k[2], k[3])), max(max(k[4], k[5]), max(k[6], k[7]))));
            unsigned int c = 256u;
#pragma unroll
            for (int j = 7; j >= 0; --j) c = k[j] == m ? (unsigned int)(lane + 32 * j) : c;
            const int id = (int)__reduce_min_sync(0xffffffffu, c);
#pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = lane + 32 * j == id ? 0u : k[j];
            myid = lane == r ? id : myid;
        }
        if (lane < 8) mysc = s_sc[myid];
#else
        unsigned long long k[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = s_key[lane + 32 * j];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            unsigned long long m = k[0];
#pragma unroll
            for (int j = 1; j < 8; ++j) m = k[j] > m ? k[j] : m;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                const unsigned long long other = __shfl_xor_sync(0xffffffffu, m, o);
                m = other > m ? other : m;
            }
            const int id = 255 - (int)(unsigned int)(m & 0xffffffffull);
#pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = k[j] == m ? 0ull : k[j];
            if (lane == r) { myid = id; mysc = s_sc[id]; }
        }
#endif
        float sum = mysc;
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane < 8) {
            const int local = (myid - *ls_ptr + 256) % 256;
            ids[lane] = myid;
            wts[lane] = mysc / (sum + 1e-15f);
            lids[lane] = local < 32 ? local : -1;
        }
'''
_SHARED_SRC_002 = r'''#define JT (TOKN / 8)
#define NC (NWG * 128)
template <int V>
__device__ __forceinline__ void cl_export(const float (&acc)[TOKN / 2], float4* __restrict__ xp, int tid, int M) {
    constexpr int js = V * JT / CS, je = (V + 1) * JT / CS;
#pragma unroll
    for (int j = 0; j < JT; ++j)
        if ((j < js || j >= je) && 8 * j < M)
            __stcg(xp + j * NC + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
}
template <int V>
__device__ __forceinline__ void cl_reduce(float (&acc)[TOKN / 2], const float4* __restrict__ base, int tid, int M) {
    constexpr int js = V * JT / CS, je = (V + 1) * JT / CS;
#pragma unroll
    for (int u = 0; u < CS; ++u) {
        if (u == V) continue;
#pragma unroll
        for (int j = js; j < je; ++j) {
            if (8 * j < M) {
                const float4 v = __ldcg(base + (u * JT + j) * NC + tid);
                acc[4 * j] += v.x;
                acc[4 * j + 1] += v.y;
                acc[4 * j + 2] += v.z;
                acc[4 * j + 3] += v.w;
            }
        }
    }
}
template <int V>
__device__ __forceinline__ void cl_store(const float (&acc)[TOKN / 2], u16* __restrict__ o, int t, int M, int N) {
    constexpr int js = V * JT / CS, je = (V + 1) * JT / CS;
#pragma unroll
    for (int j = js; j < je; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int tok = 8 * j + 2 * t + e;
            if (tok < M) {
                o[(u64)tok * N] = bf16_rn(acc[4 * j + e]);
                o[(u64)tok * N + 8] = bf16_rn(acc[4 * j + 2 + e]);
            }
        }
    }
}
#define CL_RANKS(F, ...)                                                  \
    do {                                                                  \
        if (rank == 0) F<0>(__VA_ARGS__);                                 \
        else if (CS > 1 && rank == 1) F<(CS > 1 ? 1 : 0)>(__VA_ARGS__);   \
        else if (CS > 2 && rank == 2) F<(CS > 2 ? 2 : 0)>(__VA_ARGS__);   \
        else if (CS > 3 && rank == 3) F<(CS > 3 ? 3 : 0)>(__VA_ARGS__);   \
'''
_SHARED_SRC_003 = '''    float part[SPLITS];
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) part[s] = __ldcg(ws + ((size_t)s * T + t) * 256 + e);
    float lg = 0.f;
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) lg += part[s];
    const float sc = 1.f / (1.f + __expf(-lg * MULT));
    float b = sc + bias[e];
    if (b == 0.f) b = 0.f;  // -0 and +0 compare equal
    unsigned int bits = __float_as_uint(b);
    bits ^= (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    s_key[e] = bits;  // every key >= 0x00800000, so 0 marks a taken one
    s_sc[e] = sc;
    __syncthreads();
    if (warp == 0) {
        int myid = 0;
        float mysc = 0.f;
        unsigned int k[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = s_key[lane + 32 * j];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const unsigned int m = __reduce_max_sync(0xffffffffu,
                max(max(max(k[0], k[1]), max(k[2], k[3])), max(max(k[4], k[5]), max(k[6], k[7]))));
            unsigned int c = 256u;
#pragma unroll
            for (int j = 7; j >= 0; --j) c = k[j] == m ? (unsigned int)(lane + 32 * j) : c;
            const int id = (int)__reduce_min_sync(0xffffffffu, c);
#pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = lane + 32 * j == id ? 0u : k[j];
            myid = lane == r ? id : myid;
        }
        if (lane < 8) mysc = s_sc[myid];
        float sum = mysc;
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane < 8) {
            const int local = (myid - *ls_ptr + 256) % 256;
            ids[t * 8 + lane] = myid;
            wts[t * 8 + lane] = mysc / (sum + 1e-15f);
            lids[t * 8 + lane] = local < 32 ? local : -1;
        }
    }
'''
_SHARED_SRC_004 = r'''
__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* bar, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sm32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sm32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) {
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra WAIT_%=;\n }" :: "r"(sm32(bar)), "r"(parity) : "memory");
}
'''
_SHARED_SRC_005 = '''typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

'''

from typing import TypedDict 
import re 
import types 
import torch 
import triton 
import triton .language as tl 
from sgl_kernel .flash_attn import flash_attn_with_kvcache 
from sgl_kernel .scalar_type import scalar_types 
from torch import nn 
from torch .utils .cpp_extension import load_inline 
from sglang .kernels .ops .activation .activation import silu_and_mul 
from sglang .kernels .ops .moe .moe_wna16_marlin import moe_wna16_marlin_gemm 
from sglang .kernels .ops .muse_spark_v12 .fused_norm_gate import FusedRMSNormGate 
from sglang .srt .layers .moe .fused_moe_triton import moe_align_block_size 
from sglang .srt .layers .muse_spark_layers import MuseSpark1xRMSNorm 
from sglang .srt .layers .quantization .marlin_utils import marlin_make_workspace 
from sglang .srt .layers .quantization .marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin 
from sglang .srt .layers .quantization .unquant import _bf16_gemm_dispatch_impl 
import cupy 
import numpy as np 
import ctypes 
from triton .language .extra import cuda as _tec 
from cuda .bindings import driver as _cu 
PDL =True 
_PDL_ENTRY ='asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;" ::: "memory");'
def _pdl_src (src ):
  'Insert the PDL entry (wait, then launch_dependents) at the top of every extern "C" kernel.'
  out ,pos =[],0 
  for m in re .finditer (r'extern "C" __global__[^{;]*\{',src ):
    out .append (src [pos :m .end ()])
    if "attn_decode("not in m .group (0 )and "attn_verify5("not in m .group (0 ):
      out .append ("\n  "+_PDL_ENTRY +"\n")
    pos =m .end ()
  out .append (src [pos :])
  return "".join (out )
_CTYPES ={np .dtype (np .uint64 ):ctypes .c_uint64 ,np .dtype (np .int64 ):ctypes .c_int64 ,np .dtype (np .int32 ):ctypes .c_int32 ,np .dtype (np .uint32 ):ctypes .c_uint32 ,np .dtype (np .float32 ):ctypes .c_float }
class _PDLKernel :
  "A cupy kernel launched through cuLaunchKernelEx with the PDL attribute, on cupy's current\n    stream (the launch sites wrap torch's stream in cupy.cuda.ExternalStream)."
  def __init__ (self ,kern ):
    object .__setattr__ (self ,"_k",kern )
  def __getattr__ (self ,name ):
    return getattr (self ._k ,name )
  def __setattr__ (self ,name ,value ):
    setattr (self ._k ,name ,value )
  def __call__ (self ,grid ,block ,args ,shared_mem =0 ):
    if not PDL :
      return self ._k (grid ,block ,args ,shared_mem =shared_mem )
    fn =self ._k .kernel if isinstance (self ._k ,cupy .RawKernel )else self ._k 
    g =tuple (grid )+(1 ,)*(3 -len (grid ))
    b =tuple (block )+(1 ,)*(3 -len (block ))
    cfg =_cu .CUlaunchConfig ()
    cfg .gridDimX ,cfg .gridDimY ,cfg .gridDimZ =g 
    cfg .blockDimX ,cfg .blockDimY ,cfg .blockDimZ =b 
    cfg .sharedMemBytes =int (shared_mem )
    cfg .hStream =_cu .CUstream (cupy .cuda .get_current_stream ().ptr )
    attr =_cu .CUlaunchAttribute ()
    attr .id =_cu .CUlaunchAttributeID .CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION 
    attr .value .programmaticStreamSerializationAllowed =1 
    cfg .attrs =[attr ]
    cfg .numAttrs =1 
    vals =tuple (a .item ()for a in args )
    types =tuple (_CTYPES [a .dtype ]for a in args )
    err ,=_cu .cuLaunchKernelEx (cfg ,_cu .CUfunction (fn .ptr ),(vals ,types ),0 )
    if err !=_cu .CUresult .CUDA_SUCCESS :
      raise RuntimeError (f"cuLaunchKernelEx: {err}")
try :
  from triton .language .extra import libdevice 
except ImportError :
  from triton .language .extra .cuda import libdevice 
class Weights (TypedDict ):
  qkv_gate :torch .Tensor 
  o :torch .Tensor 
  attn_residual_gate :torch .Tensor 
  pre_ffn_norm :torch .Tensor 
  router :torch .Tensor 
  router_bias :torch .Tensor 
  pooler :torch .Tensor 
  pre_expert_norm :torch .Tensor 
  w13 :torch .Tensor 
  w13_sf :torch .Tensor 
  w13_gs :torch .Tensor 
  w2 :torch .Tensor 
  w2_sf :torch .Tensor 
  w2_gs :torch .Tensor 
  post_expert_norm :torch .Tensor 
  unpooler :torch .Tensor 
  post_ffn_norm :torch .Tensor 
  ffn_residual_gate :torch .Tensor 
  next_pre_attn_norm :torch .Tensor 
HIDDEN =8192 
RMS_EPS =1e-5 
POST_NORM_EPS =1e-8 
FP8 =torch .float8_e4m3fn 
N_EXPERTS =256 
TOP_K =8 
LOCAL_EXPERTS =32 
D_EXPERT =4096 
ROUTER_FP32_MAX_TOKENS =8 
SLICED_UNPOOL_MAX_TOKENS =8 
UNPOOL_SLICE =HIDDEN //8 
BLOCK_SIZE_M_CANDIDATES =(8 ,16 ,32 ,48 ,64 )
ROPE_THETA =500_000.0 
ROUTER_MULT =0.1767766952966369 
POOL_PRIORITY_MIN_TOKENS =64 
PR_FUSE =1 
PR_KSPLIT =2 
POOL_ROUTER_N =D_EXPERT +2 *N_EXPERTS 
SIDE_STREAM =True 
RESIDUAL_TEMPERATURE =0.3 
@triton .jit 
def _splitk_gemm (x_ptr ,w_ptr ,out_ptr ,ws_ptr ,cnt_ptr ,M ,N ,K ,SPLITS :tl .constexpr ,K_SPLIT :tl .constexpr ,BLOCK_M :tl .constexpr ,BLOCK_N :tl .constexpr ,BLOCK_K :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  pid_n =tl .program_id (0 )
  pid_m =tl .program_id (1 )
  pid_k =tl .program_id (2 )
  offs_m =pid_m *BLOCK_M +tl .arange (0 ,BLOCK_M )
  offs_n =pid_n *BLOCK_N +tl .arange (0 ,BLOCK_N )
  mask_m =offs_m <M 
  mask_n =offs_n <N 
  k0 =pid_k *K_SPLIT 
  acc =tl .zeros ((BLOCK_M ,BLOCK_N ),dtype =tl .float32 )
  for kk in range (0 ,K_SPLIT ,BLOCK_K ):
    offs_k =k0 +kk +tl .arange (0 ,BLOCK_K )
    x =tl .load (x_ptr +offs_m [:,None ]*K +offs_k [None ,:],mask =mask_m [:,None ],other =0.0 )
    w =tl .load (w_ptr +offs_n [:,None ]*K +offs_k [None ,:],mask =mask_n [:,None ],other =0.0 )
    acc =tl .dot (x ,tl .trans (w ),acc )
  out_offs =offs_m [:,None ]*N +offs_n [None ,:]
  mask =mask_m [:,None ]&mask_n [None ,:]
  if SPLITS ==1 :
    tl .store (out_ptr +out_offs ,acc .to (tl .bfloat16 ),mask =mask )
  else :
    tl .store (ws_ptr +pid_k *M *N +out_offs ,acc ,mask =mask )
    tl .debug_barrier ()
    tile =pid_m *tl .num_programs (0 )+pid_n 
    arrived =tl .atomic_add (cnt_ptr +tile ,1 ,sem ="acq_rel",scope ="gpu")
    if arrived ==SPLITS -1 :
      total =tl .zeros ((BLOCK_M ,BLOCK_N ),dtype =tl .float32 )
      for s in tl .static_range (SPLITS ):
        total +=tl .load (ws_ptr +s *M *N +out_offs ,mask =mask ,other =0.0 ,cache_modifier =".cg")
      tl .store (out_ptr +out_offs ,total .to (tl .bfloat16 ),mask =mask )
      tl .atomic_xchg (cnt_ptr +tile ,0 ,sem ="relaxed",scope ="gpu")
_SRC =(
'''
#define T_TILES {T_TILES}
#define NW {NW}
#define CS {CS}
#define U {U}
#define HAS_LO {HAS_LO}
#define OUT_FP32 {OUT_FP32}
#define RW {RW}
''' +
_SHARED_SRC_005 +
r'''__device__ __forceinline__ float bf16_bits_to_float(u16 b) { return __uint_as_float(((u32)b) << 16); }

extern "C" __global__ void
#if CS > 1
__cluster_dims__(CS, 1, 1)
#endif
__launch_bounds__(NW * 32)
gemv(const u16* __restrict__ x, const u16* __restrict__ w, const u16* __restrict__ wlo,
     void* __restrict__ out, int M, int N, int K)
{
    constexpr int TOK = T_TILES * 8;
    constexpr int ROWS = 16 * RW;
    __shared__ float red[NW][ROWS][TOK];
    __shared__ float cred[CS][ROWS][TOK];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int rank = blockIdx.x % CS;
    const int n0 = (blockIdx.x / CS) * ROWS;
    const int kc = K / CS;
    const int kbeg = rank * kc;
    const int iters = kc / (32 * NW);
#if CS > 1
    // Distributed shared memory may only be touched once every CTA of the cluster runs:
    // arrive now, wait just before the first remote store.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
    const uint4* wp[RW][2];
#if HAS_LO
    const uint4* lp[RW][2];
#endif
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            size_t row = (size_t)(n0 + r * 16 + g + h * 8);
            wp[r][h] = reinterpret_cast<const uint4*>(w + row * K + kbeg + t * 8);
#if HAS_LO
            lp[r][h] = reinterpret_cast<const uint4*>(wlo + row * K + kbeg + t * 8);
#endif
        }
    }
    const uint4* xp[T_TILES];
    bool xok[T_TILES];
#pragma unroll
    for (int j = 0; j < T_TILES; ++j) {
        int tok = j * 8 + g;
        xok[j] = tok < M;
        xp[j] = reinterpret_cast<const uint4*>(x + (size_t)(xok[j] ? tok : 0) * K + kbeg + t * 8);
    }
    float c[RW][T_TILES][4];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int j = 0; j < T_TILES; ++j) c[r][j][0] = c[r][j][1] = c[r][j][2] = c[r][j][3] = 0.f;

     
    for (int i0 = 0; i0 < iters; i0 += U) {
        uint4 a[U][RW][2];
#if HAS_LO
        uint4 l[U][RW][2];
#endif
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int off = ((i0 + u) * NW + warp) * 4;
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                a[u][r][0] = ld_stream(wp[r][0] + off);
                a[u][r][1] = ld_stream(wp[r][1] + off);
#if HAS_LO
                l[u][r][0] = ld_stream(lp[r][0] + off);
                l[u][r][1] = ld_stream(lp[r][1] + off);
#endif
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int off = ((i0 + u) * NW + warp) * 4;
#pragma unroll
            for (int j = 0; j < T_TILES; ++j) {
                uint4 b = xok[j] ? __ldg(xp[j] + off) : make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const uint4 &q = a[u][r][0], &q8 = a[u][r][1];
                    mma(c[r][j], q.x, q8.x, q.y, q8.y, b.x, b.y);
                    mma(c[r][j], q.z, q8.z, q.w, q8.w, b.z, b.w);
#if HAS_LO
                    const uint4 &p = l[u][r][0], &p8 = l[u][r][1];
                    mma(c[r][j], p.x, p8.x, p.y, p8.y, b.x, b.y);
                    mma(c[r][j], p.z, p8.z, p.w, p8.w, b.z, b.w);
#endif
                }
            }
        }
    }
     
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int j = 0; j < T_TILES; ++j) {
            red[warp][r * 16 + g][j * 8 + 2 * t] = c[r][j][0];
            red[warp][r * 16 + g][j * 8 + 2 * t + 1] = c[r][j][1];
            red[warp][r * 16 + g + 8][j * 8 + 2 * t] = c[r][j][2];
            red[warp][r * 16 + g + 8][j * 8 + 2 * t + 1] = c[r][j][3];
        }
    __syncthreads();
#if CS > 1
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
    const int mt = M < TOK ? M : TOK;
    for (int idx = threadIdx.x; idx < ROWS * mt; idx += NW * 32) {
        int r = idx % ROWS, tok = idx / ROWS;
        float s = 0.f;
#pragma unroll
        for (int v = 0; v < NW; ++v) s += red[v][r][tok];
#if CS > 1
        u32 local = (u32)__cvta_generic_to_shared(&cred[rank][r][tok]);
        u32 remote;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote) : "r"(local));
        asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(s) : "memory");
#else
        cred[0][r][tok] = s;
#endif
    }
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
    if (rank != 0) return;
    for (int idx = threadIdx.x; idx < ROWS * mt; idx += NW * 32) {
        int r = idx % ROWS, tok = idx / ROWS;
        float s = 0.f;
#pragma unroll
        for (int v = 0; v < CS; ++v) s += cred[v][r][tok];
#if OUT_FP32
        reinterpret_cast<float*>(out)[(size_t)tok * N + n0 + r] = s;
#else
        u32 bits = __float_as_uint(s);
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));  // round to nearest even
        reinterpret_cast<u16*>(out)[(size_t)tok * N + n0 + r] = (u16)(bits >> 16);
#endif
    }
}
'''
)
_KERNELS ={}
def _kernel (t_tiles ,nw ,cs ,u ,has_lo ,out_fp32 ,rw ):
  key =(t_tiles ,nw ,cs ,u ,has_lo ,out_fp32 ,rw )
  if key not in _KERNELS :
    src =_SRC 
    for name ,val in zip (("T_TILES","NW","CS","U","HAS_LO","OUT_FP32","RW"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    _KERNELS [key ]=_PDLKernel (cupy .RawKernel (_pdl_src (src ),"gemv",options =("--std=c++17",)))
  return _KERNELS [key ]
def _cuda_gemv (x ,w ,lo ,out ,m ,n ,k ,params ,is_router ):
  t_tiles =(m +7 )//8 
  nw ,cs ,u ,rw =params ["nw"],params ["cs"],params ["u"],params .get ("rw",1 )
  kern =_kernel (t_tiles ,nw ,cs ,u ,is_router ,is_router ,rw )
  stream =cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream )
  with stream :
    kern (((n //(16 *rw ))*cs ,),(nw *32 ,),(np .uint64 (x .data_ptr ()),np .uint64 (w .data_ptr ()),np .uint64 (lo .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (m ),np .int32 (n ),np .int32 (k )))
  return out 
CUDA_GEMV ={"qkv_gate":{"nw":8 ,"cs":4 ,"u":2 ,"rw":1 },"qkv":{"nw":8 ,"cs":4 ,"u":2 ,"rw":1 },"gate":{"nw":8 ,"cs":4 ,"u":2 ,"rw":1 },"pooler":{"nw":8 ,"cs":2 ,"u":2 ,"rw":1 },"unpooler_slice":{"nw":16 ,"cs":2 ,"u":2 ,"rw":1 },}
def _cuda_ok (p ,m ,n ,k ):
  return m <=8 and n %(16 *p ["rw"])==0 and k %8 ==0 and (k //p ["cs"])%(32 *p ["nw"]*p ["u"])==0 
_PSRC =(
'''
#define T_TILES {T_TILES}
#define NW {NW}
#define RW {RW}
#define CS {CS}
#define U {U}
#define KC {KC}
#define HAS_LO {HAS_LO}
#define OUT_FP32 {OUT_FP32}
''' +
_SHARED_SRC_005 +
r'''extern "C" __global__ void
#if CS > 1
__cluster_dims__(CS, 1, 1)
#endif
__launch_bounds__(NW * 32)
pgemv(const u16* __restrict__ x, const uint4* __restrict__ w, const uint4* __restrict__ wlo,
      void* __restrict__ out, int M, int N, int K)
{
    constexpr int TOK = T_TILES * 8;
    constexpr int ROWS = 16 * RW;
    constexpr int WK = NW / RW;          
    constexpr int CHUNKS = KC / 32;      
    constexpr int ITERS = CHUNKS / WK;   
    constexpr int NB = ITERS / U;
    constexpr int XS = KC + 32;          
    constexpr int PR = ROWS / CS;       // output rows each rank finishes
    extern __shared__ __align__(16) unsigned char smem[];
    u16* xs = reinterpret_cast<u16*>(smem);                      
    float* red = reinterpret_cast<float*>(smem + TOK * XS * 2);   
    float* cred = red + NW * 16 * TOK;                            

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int rank = blockIdx.x % CS;
    const int rb0 = (blockIdx.x / CS) * RW;
    const int kbeg = rank * KC;
    const int r = warp % RW, s = warp / RW;
#if CS > 1
    // Distributed shared memory may only be touched once every CTA of the cluster runs:
    // arrive now, wait just before the first remote store.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
     
    const size_t base = ((size_t)(rb0 + r) * (K / 32) + rank * CHUNKS) * 64 + lane;
    const uint4* wp = w + base;
#if HAS_LO
    const uint4* lp = wlo + base;
#endif
    uint4 cur[U][2], nxt[U][2];
#if HAS_LO
    uint4 curl[U][2], nxtl[U][2];
#endif
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int ci = u * WK + s;
        cur[u][0] = ld_stream(wp + ci * 64);
        cur[u][1] = ld_stream(wp + ci * 64 + 32);
#if HAS_LO
        curl[u][0] = ld_stream(lp + ci * 64);
        curl[u][1] = ld_stream(lp + ci * 64 + 32);
#endif
    }
    // x's K slice for this CTA, tokens past M zero-filled
    for (int idx = threadIdx.x; idx < TOK * (KC / 8); idx += NW * 32) {
        const int tok = idx / (KC / 8), c8 = idx % (KC / 8);
        const u32 dst = (u32)__cvta_generic_to_shared(xs + tok * XS + c8 * 8);
        const u16* src = x + (size_t)(tok < M ? tok : 0) * K + kbeg + c8 * 8;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    float c[T_TILES][4];
#pragma unroll
    for (int j = 0; j < T_TILES; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    const u16* xrow = xs + g * XS + t * 8;
#pragma unroll
    for (int bt = 0; bt < NB; ++bt) {
        if (bt + 1 < NB) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int ci = ((bt + 1) * U + u) * WK + s;
                nxt[u][0] = ld_stream(wp + ci * 64);
                nxt[u][1] = ld_stream(wp + ci * 64 + 32);
#if HAS_LO
                nxtl[u][0] = ld_stream(lp + ci * 64);
                nxtl[u][1] = ld_stream(lp + ci * 64 + 32);
#endif
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int ci = (bt * U + u) * WK + s;
            const uint4 &q = cur[u][0], &q8 = cur[u][1];
#if HAS_LO
            const uint4 &p = curl[u][0], &p8 = curl[u][1];
#endif
#pragma unroll
            for (int j = 0; j < T_TILES; ++j) {
                uint4 b = *reinterpret_cast<const uint4*>(xrow + j * 8 * XS + ci * 32);
                mma(c[j], q.x, q8.x, q.y, q8.y, b.x, b.y);
                mma(c[j], q.z, q8.z, q.w, q8.w, b.z, b.w);
#if HAS_LO
                mma(c[j], p.x, p8.x, p.y, p8.y, b.x, b.y);
                mma(c[j], p.z, p8.z, p.w, p8.w, b.z, b.w);
#endif
            }
        }
        if (bt + 1 < NB) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                cur[u][0] = nxt[u][0]; cur[u][1] = nxt[u][1];
#if HAS_LO
                curl[u][0] = nxtl[u][0]; curl[u][1] = nxtl[u][1];
#endif
            }
        }
    }
     
    float* mine = red + warp * 16 * TOK;
#pragma unroll
    for (int j = 0; j < T_TILES; ++j) {
        mine[g * TOK + j * 8 + 2 * t] = c[j][0];
        mine[g * TOK + j * 8 + 2 * t + 1] = c[j][1];
        mine[(g + 8) * TOK + j * 8 + 2 * t] = c[j][2];
        mine[(g + 8) * TOK + j * 8 + 2 * t + 1] = c[j][3];
    }
    __syncthreads();
#if CS > 1
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
    const int mt = M < TOK ? M : TOK;
    for (int idx = threadIdx.x; idx < ROWS * mt; idx += NW * 32) {
        const int row = idx % ROWS, tok = idx / ROWS;
        const int rr = row >> 4, ro = row & 15;
        float sum = 0.f;
#pragma unroll
        for (int v = 0; v < WK; ++v) sum += red[((v * RW + rr) * 16 + ro) * TOK + tok];
        const int dst = row / PR, prow = row % PR;
#if CS > 1
        const u32 local = (u32)__cvta_generic_to_shared(&cred[(rank * PR + prow) * TOK + tok]);
        u32 remote;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(dst));
        asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(sum) : "memory");
#else
        cred[prow * TOK + tok] = sum;
#endif
    }
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
    for (int idx = threadIdx.x; idx < PR * mt; idx += NW * 32) {
        const int prow = idx % PR, tok = idx / PR;
        float sum = 0.f;
#pragma unroll
        for (int v = 0; v < CS; ++v) sum += cred[(v * PR + prow) * TOK + tok];
        const int n = rb0 * 16 + rank * PR + prow;
#if OUT_FP32
        reinterpret_cast<float*>(out)[(size_t)tok * N + n] = sum;
#else
        u32 bits = __float_as_uint(sum);
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));  // round to nearest even
        reinterpret_cast<u16*>(out)[(size_t)tok * N + n] = (u16)(bits >> 16);
#endif
    }
}
'''
)
_PKERNELS ={}
def _pkernel (t_tiles ,nw ,rw ,cs ,u ,kc ,has_lo ,out_fp32 ):
  key =(t_tiles ,nw ,rw ,cs ,u ,kc ,has_lo ,out_fp32 )
  if key not in _PKERNELS :
    src =_PSRC 
    for name ,val in zip (("T_TILES","NW","RW","CS","U","KC","HAS_LO","OUT_FP32"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    kern =_PDLKernel (cupy .RawKernel (_pdl_src (src ),"pgemv",options =("--std=c++17",)))
    smem =_psmem (t_tiles ,nw ,rw ,cs ,kc )
    if smem >48 *1024 :
      kern .max_dynamic_shared_size_bytes =smem 
    _PKERNELS [key ]=kern 
  return _PKERNELS [key ]
def _psmem (t_tiles ,nw ,rw ,cs ,kc ):
  tok =t_tiles *8 
  return tok *(kc +32 )*2 +nw *16 *tok *4 +16 *rw *tok *4 
def repack (w :torch .Tensor )->torch .Tensor :
  '[N, K] BF16 -> [N/16, K/32, 2, 32 lanes, 8]: per 16-row block, 1 KB per 32-column chunk in\n    mma fragment order (lane g*4+t: row g, then row g+8, columns 8t..8t+7). Layout only.'
  n ,k =w .shape 
  return w .view (n //16 ,2 ,8 ,k //32 ,4 ,8 ).permute (0 ,3 ,1 ,2 ,4 ,5 ).contiguous ()
def _p_ok (p ,m ,n ,k ):
  nw ,rw ,cs ,u =p ["nw"],p ["rw"],p ["cs"],p ["u"]
  if m >32 or nw %rw or n %(16 *rw )or (16 *rw )%cs or k %(32 *cs ):
    return False 
  chunks =k //cs //32 
  if chunks %(nw //rw )or (chunks //(nw //rw ))%u :
    return False 
  return _psmem ((m +7 )//8 ,nw ,rw ,cs ,k //cs )<=200 *1024 
def _pgemv (x ,w ,lo ,out ,m ,n ,k ,p ,is_router ):
  t_tiles =(m +7 )//8 
  nw ,rw ,cs ,u =p ["nw"],p ["rw"],p ["cs"],p ["u"]
  kc =k //cs 
  kern =_pkernel (t_tiles ,nw ,rw ,cs ,u ,kc ,is_router ,is_router )
  stream =cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream )
  with stream :
    kern (((n //(16 *rw ))*cs ,),(nw *32 ,),(np .uint64 (x .data_ptr ()),np .uint64 (w .data_ptr ()),np .uint64 (lo .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (m ),np .int32 (n ),np .int32 (k )),shared_mem =_psmem (t_tiles ,nw ,rw ,cs ,kc ))
  return out 
_PSRC_X ="""    // x's K slice for this CTA, tokens past M zero-filled
    for (int idx = threadIdx.x; idx < TOK * (KC / 8); idx += NW * 32) {
        const int tok = idx / (KC / 8), c8 = idx % (KC / 8);
        const u32 dst = (u32)__cvta_generic_to_shared(xs + tok * XS + c8 * 8);
        const u16* src = x + (size_t)(tok < M ? tok : 0) * K + kbeg + c8 * 8;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
"""
_PSRC_X_FIN ="""#if PREW
    // immutable weights are in flight; the expert rows are the predecessor's
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    __shared__ float fcoef[16];
    __shared__ int fpair[16];
    if (threadIdx.x < topk) {
        const int pi = __ldcg(pov + threadIdx.x);
        fpair[threadIdx.x] = pi;
        fcoef[threadIdx.x] = pi >= 0 ? twv[threadIdx.x] * rsqrtf(__ldcg(ssv + pi) / K + 1e-8f) : 0.f;
    }
    for (int idx = threadIdx.x; idx < (TOK - 1) * (KC / 8); idx += NW * 32) {
        const int tok = 1 + idx / (KC / 8), c8 = idx % (KC / 8);
        *reinterpret_cast<uint4*>(xs + tok * XS + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    for (int c4 = threadIdx.x; c4 < KC / 4; c4 += NW * 32) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int s = 0; s < topk; ++s) {
            const int pi = fpair[s];
            const float4 v = pi >= 0 ? __ldcg(reinterpret_cast<const float4*>(yv + (size_t)pi * K + kbeg) + c4)
                                     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float cf = fcoef[s];
            acc.x += cf * v.x; acc.y += cf * v.y; acc.z += cf * v.z; acc.w += cf * v.w;
        }
        u32 b[4] = {__float_as_uint(acc.x), __float_as_uint(acc.y), __float_as_uint(acc.z), __float_as_uint(acc.w)};
#pragma unroll
        for (int i = 0; i < 4; ++i) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(__uint_as_float(b[i]))); b[i] = (u32)h; }  // round to nearest even
        *reinterpret_cast<uint2*>(xs + c4 * 4) = make_uint2(b[0] | (b[1] << 16), b[2] | (b[3] << 16));
    }
    __syncthreads();
"""
_PSRC_SIG ="      void* __restrict__ out, int M, int N, int K)\n{"
_PSRC_SIG_FIN =("      void* __restrict__ out, int M, int N, int K, const float* __restrict__ yv,\n" "      const float* __restrict__ ssv, const int* __restrict__ pov, const float* __restrict__ twv,\n" "      int topk)\n{")
assert _PSRC .count (_PSRC_X )==1 and _PSRC .count (_PSRC_SIG )==1 
_PSRC_FIN ="#define PREW {PREW}\n"+_PSRC .replace (_PSRC_X ,_PSRC_X_FIN ).replace (_PSRC_SIG ,_PSRC_SIG_FIN )
_PKERNELS_FIN ={}
def _pkernel_fin (nw ,rw ,cs ,u ,kc ,prew =False ):
  'prew: the first U weight chunks per warp are loaded before the PDL wait (the entry wait otherwise).'
  key =(nw ,rw ,cs ,u ,kc ,prew )
  if key not in _PKERNELS_FIN :
    src =_PSRC_FIN 
    for name ,val in zip (("T_TILES","NW","RW","CS","U","KC","HAS_LO","OUT_FP32","PREW"),(1 ,nw ,rw ,cs ,u ,kc ,0 ,0 ,prew )):
      src =src .replace ("{"+name +"}",str (int (val )))
    kern =_PDLKernel (cupy .RawKernel (src if prew else _pdl_src (src ),"pgemv",options =("--std=c++17",)))
    smem =_psmem (1 ,nw ,rw ,cs ,kc )
    if smem >48 *1024 :
      kern .max_dynamic_shared_size_bytes =smem 
    _PKERNELS_FIN [key ]=kern 
  return _PKERNELS_FIN [key ]
def _fin_cfg (g ,n ,k ,prew =False ):
  "The unpooler slice's one-token p config if the fused finish can run there, else None. With prew,\n    U covers each warp's whole K slice (one block), so every weight chunk is loaded before the wait."
  c =next ((c for bound ,c in GEMV16 ["unpooler_slice"]if 1 <=bound ),None )
  w =g ["p"].get ("unpooler_slice")
  if c is None or c [0 ]!="p"or w is None :
    return None 
  p =dict (c [1 ])
  if prew :
    p ["u"]=k //p ["cs"]//32 //(p ["nw"]//p ["rw"])
  if not _p_ok (p ,1 ,n ,k )or p ["u"]>4 :
    return None 
  if n !=w .shape [0 ]*16 or k !=w .shape [1 ]*32 or (k //p ["cs"])%4 :
    return None 
  return p 
def _pgemv_fin (y ,ss ,po ,tw ,g ,n ,k ,p ,prew =False ):
  if FLAT_FIN and not prew and _flat_fin_ok (g ,n ,k ,tw ):
    return _flat_fin (y ,ss ,po ,tw ,g ,n ,k )
  nw ,rw ,cs ,u =p ["nw"],p ["rw"],p ["cs"],p ["u"]
  kc =k //cs 
  w =g ["p"]["unpooler_slice"]
  out =torch .empty ((1 ,n ),dtype =torch .bfloat16 ,device =y .device )
  kern =_pkernel_fin (nw ,rw ,cs ,u ,kc ,prew )
  stream =cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream )
  with stream :
    kern (((n //(16 *rw ))*cs ,),(nw *32 ,),(np .uint64 (y .data_ptr ()),np .uint64 (w .data_ptr ()),np .uint64 (w .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (1 ),np .int32 (n ),np .int32 (k ),np .uint64 (y .data_ptr ()),np .uint64 (ss .data_ptr ()),np .uint64 (po .data_ptr ()),np .uint64 (tw .data_ptr ()),np .int32 (tw .shape [-1 ])),shared_mem =_psmem (1 ,nw ,rw ,cs ,kc ))
  return out 
FLAT_FIN =(8 ,512 ,1 ,1 )
_FLAT_FIN_KERNELS ={}
_FLAT_FIN_SRC ='''
#define R {R}
#define NT {NT}
#define CACHE {CACHE}
#define OUTER {OUTER}
#define KD 4096
typedef unsigned int u32;
typedef unsigned short u16;
__device__ __forceinline__ uint4 ld_w(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float4 load_y(const float4* p) {
#if CACHE
    return __ldg(p);   
#else
    return __ldcg(p);
#endif
}
__device__ __forceinline__ u32 bf_pair(float x, float y) {
    u32 packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(y), "f"(x));
    return packed;
}
__device__ __forceinline__ float dotpair(u32 a, u32 b, float s) {
    s = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), s);
    return fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), s);
}
extern "C" __global__ void __launch_bounds__(NT)
flat_fin(const u16* __restrict__ w, u16* __restrict__ out,
         const float* __restrict__ yv, const float* __restrict__ ssv,
         const int* __restrict__ pov, const float* __restrict__ twv, int topk) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    constexpr int XV = KD / (8 * NT), NW = NT / 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * R;
    __shared__ float coef[16];
    __shared__ int pair[16];
    __shared__ float red[R][NW];
    if (tid < topk) {
        const int pi = __ldcg(pov + tid);
        pair[tid] = pi;
        coef[tid] = pi >= 0 ? twv[tid] * rsqrtf(__ldcg(ssv + pi) / KD + 1e-8f) : 0.f;
    }
    uint4 weights[R][XV];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < XV; ++j)
            weights[r][j] = ld_w(reinterpret_cast<const uint4*>(w + (size_t)(row0 + r) * KD) + j * NT + tid);
    }
    __syncthreads();
    uint4 x[XV];
#if OUTER
     
    float4 ax[XV], bx[XV];
#pragma unroll
    for (int j = 0; j < XV; ++j) {
        ax[j] = make_float4(0.f,0.f,0.f,0.f);
        bx[j] = ax[j];
    }
    for (int s = 0; s < topk; ++s) {
        const int pi = pair[s];
        const float cf = coef[s];
#pragma unroll
        for (int j = 0; j < XV; ++j) {
            const int c4 = 2 * (j * NT + tid);
            const float4 v0 = pi >= 0 ? load_y(reinterpret_cast<const float4*>(yv + (size_t)pi * KD) + c4)
                                      : make_float4(0.f,0.f,0.f,0.f);
            const float4 v1 = pi >= 0 ? load_y(reinterpret_cast<const float4*>(yv + (size_t)pi * KD) + c4 + 1)
                                      : make_float4(0.f,0.f,0.f,0.f);
            ax[j].x += cf*v0.x; ax[j].y += cf*v0.y; ax[j].z += cf*v0.z; ax[j].w += cf*v0.w;
            bx[j].x += cf*v1.x; bx[j].y += cf*v1.y; bx[j].z += cf*v1.z; bx[j].w += cf*v1.w;
        }
    }
#pragma unroll
    for (int j = 0; j < XV; ++j) {
        const float4 a=ax[j], b=bx[j];
        x[j] = make_uint4(bf_pair(a.x,a.y), bf_pair(a.z,a.w), bf_pair(b.x,b.y), bf_pair(b.z,b.w));
    }
#else
#pragma unroll
    for (int j = 0; j < XV; ++j) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
        const int c4 = 2 * (j * NT + tid);
        for (int s = 0; s < topk; ++s) {
            const int pi = pair[s];
            const float4 v0 = pi >= 0 ? load_y(reinterpret_cast<const float4*>(yv + (size_t)pi * KD) + c4)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 v1 = pi >= 0 ? load_y(reinterpret_cast<const float4*>(yv + (size_t)pi * KD) + c4 + 1)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
            const float cf = coef[s];
            a.x += cf * v0.x; a.y += cf * v0.y; a.z += cf * v0.z; a.w += cf * v0.w;
            b.x += cf * v1.x; b.y += cf * v1.y; b.z += cf * v1.z; b.w += cf * v1.w;
        }
        x[j] = make_uint4(bf_pair(a.x,a.y), bf_pair(a.z,a.w), bf_pair(b.x,b.y), bf_pair(b.z,b.w));
    }
#endif
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < XV; ++j) {
            const uint4 z = weights[r][j], v = x[j];
            a = dotpair(z.x, v.x, a); a = dotpair(z.y, v.y, a);
            a = dotpair(z.z, v.z, a); a = dotpair(z.w, v.w, a);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) red[r][warp] = a;
    }
    __syncthreads();
    if (tid < R) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < NW; ++i) a += red[tid][i];
        u16 rounded;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(a));
        out[row0 + tid] = rounded;
    }
}
'''
def _flat_fin_kernel (r ,nt ,cache =0 ,outer =0 ):
  key =(r ,nt ,cache ,outer )
  if key not in _FLAT_FIN_KERNELS :
    src =(_FLAT_FIN_SRC .replace ('{R}',str (r )).replace ('{NT}',str (nt )).replace ('{CACHE}',str (cache )).replace ('{OUTER}',str (outer )))
    _FLAT_FIN_KERNELS [key ]=_PDLKernel (cupy .RawKernel (src ,'flat_fin',options =('--std=c++17',)))
  return _FLAT_FIN_KERNELS [key ]
def _flat_fin_ok (g ,n ,k ,tw ):
  r ,nt =FLAT_FIN [0 ],FLAT_FIN [1 ]
  return ("flat_fin_w"in g and k ==4096 and tw .shape [-1 ]<=16 and n %r ==0 and k %(nt *8 )==0 and nt %32 ==0 and r <=nt )
def _flat_fin (y ,ss ,po ,tw ,g ,n ,k ):
  r ,nt ,ca ,ot =FLAT_FIN 
  w =g ["flat_fin_w"]
  out =torch .empty ((1 ,n ),dtype =torch .bfloat16 ,device =y .device )
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    _flat_fin_kernel (r ,nt ,ca ,ot )((n //r ,),(nt ,),(np .uint64 (w .data_ptr ()),np .uint64 (out .data_ptr ()),np .uint64 (y .data_ptr ()),np .uint64 (ss .data_ptr ()),np .uint64 (po .data_ptr ()),np .uint64 (tw .data_ptr ()),np .int32 (tw .shape [-1 ])))
  return out 
ZD =4 
_ZSYM_DEV ='''
// p: 8 raw bf16x2 of one row; e0x4 is {2^B, 2^B}; raw * 2^B + (-0) is exact
__device__ __forceinline__ void zsym8(u32* p, u32 e0x4) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(p[i]) : "r"(p[i]), "r"(e0x4), "r"(0x80008000u));
}
'''
_PZSRC ='''
#define T_TILES {T_TILES}
#define NW {NW}
#define RW {RW}
#define CS {CS}
#define U {U}
#define KC {KC}
#define NORMW {NORMW}
#define ZD {ZD}
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 4 codes (one per byte, s<<3 | d) -> 4 raw high bytes s<<7 | d
__device__ __forceinline__ u32 hi_bytes(u32 c, u32 e0x4) {
    return ((c & 0x08080808u) << 4) | (c & 0x07070707u);  // raw high byte: zsym8 scales by 2^B
}
'''+_ZSYM_DEV +r"""
 
__device__ __forceinline__ void decode16(uint4 q, u32 z0, u32 z1, u32 e0x4, u32* p) {
    const u32 h0 = hi_bytes(z0 & 0x0F0F0F0Fu, e0x4), h1 = hi_bytes((z0 >> 4) & 0x0F0F0F0Fu, e0x4);
    const u32 h2 = hi_bytes(z1 & 0x0F0F0F0Fu, e0x4), h3 = hi_bytes((z1 >> 4) & 0x0F0F0F0Fu, e0x4);
    p[0] = __byte_perm(q.x, h0, 0x5140); p[1] = __byte_perm(q.x, h0, 0x7362);
    p[2] = __byte_perm(q.y, h1, 0x5140); p[3] = __byte_perm(q.y, h1, 0x7362);
    p[4] = __byte_perm(q.z, h2, 0x5140); p[5] = __byte_perm(q.z, h2, 0x7362);
    p[6] = __byte_perm(q.w, h3, 0x5140); p[7] = __byte_perm(q.w, h3, 0x7362);
    zsym8(p, e0x4);
}

extern "C" __global__ void
#if CS > 1
__cluster_dims__(CS, 1, 1)
#endif
__launch_bounds__(NW * 32)
pzgemv(const u16* __restrict__ x, const uint4* __restrict__ wz, const unsigned char* __restrict__ e0p,
       const int* __restrict__ exc_off, const int* __restrict__ exc_pos, const float* __restrict__ exc_val,
       u16* __restrict__ out, int M, int N, int K, const u16* __restrict__ nw, float* __restrict__ xss, int xst)
{
    constexpr int TOK = T_TILES * 8;
    constexpr int ROWS = 16 * RW;
    constexpr int WK = NW / RW;
    constexpr int CHUNKS = KC / 64;      
    constexpr int ITERS = CHUNKS / WK;
    constexpr int NB = ITERS / U;
    constexpr int XS = KC + 8;           
    constexpr int PR = ROWS / CS;
    static_assert(!NORMW || PR == 32, "NORMW: one warp per token in the epilogue");
    extern __shared__ __align__(16) unsigned char smem[];
    u16* xs = reinterpret_cast<u16*>(smem);
    float* red = reinterpret_cast<float*>(smem + ((TOK * XS * 2 + 15) & ~15));
    float* cred = red + NW * 16 * TOK;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int rank = blockIdx.x % CS;
    const int rb0 = (blockIdx.x / CS) * RW;
    const int kbeg = rank * KC;
    const int r = warp % RW, s = warp / RW;
#if NORMW
     
     
    unsigned short nwv;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(nwv) : "l"(nw + rb0 * 16 + rank * PR + lane));
#endif
#if CS > 1
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
     
    const uint4* wp = wz + ((size_t)(rb0 + r) * (K / 64) + rank * CHUNKS) * 96 + lane;
    const u32 e0a = 0x00800080u * e0p[(rb0 + r) * 16 + g];
    const u32 e0b = 0x00800080u * e0p[(rb0 + r) * 16 + g + 8];
    uint4 cur[U][3], nxt[U][3];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int ci = u * WK + s;
        cur[u][0] = ld_stream(wp + ci * 96);
        cur[u][1] = ld_stream(wp + ci * 96 + 32);
        cur[u][2] = ld_stream(wp + ci * 96 + 64);
    }
    for (int idx = threadIdx.x; idx < TOK * (KC / 8); idx += NW * 32) {
        const int tok = idx / (KC / 8), c8 = idx % (KC / 8);
        const u32 dst = (u32)__cvta_generic_to_shared(xs + tok * XS + c8 * 8);
        const u16* src = x + (size_t)(tok < M ? tok : 0) * K + kbeg + c8 * 8;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
    }
    // this CTA's exceptions (row in CTA << 16 | column in slice, exact FP32 difference)
    const int mt = M < TOK ? M : TOK;
    const int e_beg = exc_off[blockIdx.x];
    const int n_pairs = (exc_off[blockIdx.x + 1] - e_beg) * mt;
    int epos[2];
    float eval[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int idx = threadIdx.x + q * NW * 32;
        epos[q] = idx < n_pairs ? exc_pos[e_beg + idx / mt] : -1;
        eval[q] = idx < n_pairs ? exc_val[e_beg + idx / mt] : 0.f;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    float c[T_TILES][4];
#pragma unroll
    for (int j = 0; j < T_TILES; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    const u16* xrow = xs + g * XS + t * 16;
#pragma unroll
    for (int bt = 0; bt < NB; ++bt) {
        if (bt + 1 < NB) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int ci = ((bt + 1) * U + u) * WK + s;
                nxt[u][0] = ld_stream(wp + ci * 96);
                nxt[u][1] = ld_stream(wp + ci * 96 + 32);
                nxt[u][2] = ld_stream(wp + ci * 96 + 64);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int ci = (bt * U + u) * WK + s;
            u32 a[8], b[8];
            decode16(cur[u][0], cur[u][2].x, cur[u][2].y, e0a, a);
            decode16(cur[u][1], cur[u][2].z, cur[u][2].w, e0b, b);
#pragma unroll
            for (int j = 0; j < T_TILES; ++j) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(xrow + j * 8 * XS + ci * 64);
                const uint4 x1 = *reinterpret_cast<const uint4*>(xrow + j * 8 * XS + ci * 64 + 8);
                mma(c[j], a[0], b[0], a[1], b[1], x0.x, x0.y);
                mma(c[j], a[2], b[2], a[3], b[3], x0.z, x0.w);
                mma(c[j], a[4], b[4], a[5], b[5], x1.x, x1.y);
                mma(c[j], a[6], b[6], a[7], b[7], x1.z, x1.w);
            }
        }
        if (bt + 1 < NB) {
#pragma unroll
            for (int u = 0; u < U; ++u) { cur[u][0] = nxt[u][0]; cur[u][1] = nxt[u][1]; cur[u][2] = nxt[u][2]; }
        }
    }
    float* mine = red + warp * 16 * TOK;
#pragma unroll
    for (int j = 0; j < T_TILES; ++j) {
        mine[g * TOK + j * 8 + 2 * t] = c[j][0];
        mine[g * TOK + j * 8 + 2 * t + 1] = c[j][1];
        mine[(g + 8) * TOK + j * 8 + 2 * t] = c[j][2];
        mine[(g + 8) * TOK + j * 8 + 2 * t + 1] = c[j][3];
    }
    __syncthreads();
    // exceptions land in warp (s = 0, r = row block)'s partials: red[(rr * 16 + ro) * TOK + tok]
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        if (epos[q] >= 0) {
            const int tok = (threadIdx.x + q * NW * 32) % mt;
            const float xv = __uint_as_float(((u32)xs[tok * XS + (epos[q] & 0xFFFF)]) << 16);
            atomicAdd(&red[(epos[q] >> 16) * TOK + tok], xv * eval[q]);
        }
    }
    for (int idx = threadIdx.x + 2 * NW * 32; idx < n_pairs; idx += NW * 32) {
        const int e = e_beg + idx / mt, tok = idx % mt;
        const int pos = exc_pos[e];
        const float xv = __uint_as_float(((u32)xs[tok * XS + (pos & 0xFFFF)]) << 16);
        atomicAdd(&red[(pos >> 16) * TOK + tok], xv * exc_val[e]);
    }
    __syncthreads();
#if CS > 1
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
    for (int idx = threadIdx.x; idx < ROWS * mt; idx += NW * 32) {
        const int row = idx % ROWS, tok = idx / ROWS;
        const int rr = row >> 4, ro = row & 15;
        float sum = 0.f;
#pragma unroll
        for (int v = 0; v < WK; ++v) sum += red[((v * RW + rr) * 16 + ro) * TOK + tok];
        const int dst = row / PR, prow = row % PR;
#if CS > 1
        const u32 local = (u32)__cvta_generic_to_shared(&cred[(rank * PR + prow) * TOK + tok]);
        u32 remote;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(dst));
        asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(sum) : "memory");
#else
        cred[prow * TOK + tok] = sum;
#endif
    }
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
    for (int idx = threadIdx.x; idx < PR * mt; idx += NW * 32) {
        const int prow = idx % PR, tok = idx / PR;
        float sum = 0.f;
#pragma unroll
        for (int v = 0; v < CS; ++v) sum += cred[(v * PR + prow) * TOK + tok];
        u32 bits = __float_as_uint(sum);
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));  // round to nearest even
#if NORMW
         
        // sum of p^2 (xss, zeroed by the boundary before us); its 1 / rms scales gate/up's accumulators
        const int col = rb0 * 16 + rank * PR + prow;
        const float pv = __uint_as_float((bits >> 16) << 16);
        u32 yb = __float_as_uint(pv * (1.f + __uint_as_float(((u32)nwv) << 16)));
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(yb) : "f"(__uint_as_float(yb)));
        out[(size_t)tok * N + col] = (u16)(yb >> 16);
        float sq = pv * pv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(xss + (size_t)tok * xst, sq);
#else
        out[(size_t)tok * N + rb0 * 16 + rank * PR + prow] = (u16)(bits >> 16);
#endif
    }
}
"""
_PZKERNELS ={}
PZ_PAD =True 
_PZSRC_RT =_PZSRC .replace ("    constexpr int TOK = T_TILES * 8;\n","    constexpr int TOK = T_TILES * 8;\n    constexpr int RT = TOK + 1;\n")
assert _PZSRC_RT .count (" * TOK + ")==11 and _PZSRC_RT .count ("16 * TOK;")==2 
_PZSRC_RT =_PZSRC_RT .replace (" * TOK + "," * RT + ").replace ("16 * TOK;","16 * RT;")
def _pz_pad (t_tiles ):
  return 1 if PZ_PAD and t_tiles >1 else 0 
def _pzsmem (t_tiles ,nw ,rw ,cs ,kc ,pad =0 ):
  tok =t_tiles *8 
  rt =tok +pad 
  return ((tok *(kc +8 )*2 +15 )&~15 )+nw *16 *rt *4 +16 *rw *rt *4 
def _pzkernel (t_tiles ,nw ,rw ,cs ,u ,kc ,pad =0 ,normw =0 ):
  key =(t_tiles ,nw ,rw ,cs ,u ,kc ,pad ,normw ,ZD )
  if key not in _PZKERNELS :
    src =_PZSRC_RT if pad else _PZSRC 
    for name ,val in zip (("T_TILES","NW","RW","CS","U","KC","NORMW","ZD"),(t_tiles ,nw ,rw ,cs ,u ,kc ,normw ,ZD )):
      src =src .replace ("{"+name +"}",str (int (val )))
    kern =_PDLKernel (cupy .RawKernel (_pdl_src (src ),"pzgemv",options =("--std=c++17",)))
    smem =_pzsmem (t_tiles ,nw ,rw ,cs ,kc ,pad )
    if smem >48 *1024 :
      kern .max_dynamic_shared_size_bytes =smem 
    _PZKERNELS [key ]=kern 
  return _PZKERNELS [key ]
def repack_z (z ):
  "012's compressed planes -> [N/16, K/64, 1536 B] per 64-column chunk: low bytes of rows g\n    (512 B, lane g*4+t: columns 16t..16t+15), of rows g + 8, then codes (lane: 8 B of row g, 8 of\n    row g + 8). Layout only."
  n ,k =z ["n"],z ["k"]
  low =z ["low"].view (n //16 ,2 ,8 ,k //64 ,4 ,16 ).permute (0 ,3 ,1 ,2 ,4 ,5 ).reshape (n //16 ,k //64 ,1024 )
  code =z ["code"].view (n //16 ,2 ,8 ,k //64 ,4 ,8 ).permute (0 ,3 ,2 ,4 ,1 ,5 ).reshape (n //16 ,k //64 ,512 )
  return torch .cat ([low ,code ],dim =2 ).contiguous ()
def exceptions_for_p (z ,rw :int ,cs :int ):
  'Exceptions in CSR order by CTA (16*rw-row group, K slice): (row in group << 16 | column in\n    slice), and the exact FP32 differences.'
  n ,k =z ["n"],z ["k"]
  rows_per ,kc =16 *rw ,k //cs 
  rows ,cols =z ["exc_rows"].long (),z ["exc_cols"].long ()
  cta =(rows //rows_per )*cs +cols //kc 
  order =torch .argsort (cta ,stable =True )
  ncta =(n //rows_per )*cs 
  counts =torch .bincount (cta ,minlength =ncta )
  off =torch .zeros (ncta +1 ,dtype =torch .int32 ,device =rows .device )
  off [1 :]=torch .cumsum (counts ,0 ).to (torch .int32 )
  pos =(((rows %rows_per )<<16 )|(cols %kc ))[order ].to (torch .int32 )
  return off .contiguous (),pos .contiguous (),z ["exc_val"][order ].contiguous ()
def _pz_ok (p ,m ,n ,k ):
  nw ,rw ,cs ,u =p ["nw"],p ["rw"],p ["cs"],p ["u"]
  if m >32 or nw %rw or n %(16 *rw )or (16 *rw )%cs or k %(64 *cs ):
    return False 
  chunks =k //cs //64 
  if chunks %(nw //rw )or (chunks //(nw //rw ))%u :
    return False 
  return _pzsmem ((m +7 )//8 ,nw ,rw ,cs ,k //cs ,_pz_pad ((m +7 )//8 ))<=200 *1024 
def _pzgemv (x ,state ,layer ,out ,m ,n ,k ,p ,nw_vec =None ,xss =None ,xst =1 ):
  t_tiles =(m +7 )//8 
  nw ,rw ,cs ,u =p ["nw"],p ["rw"],p ["cs"],p ["u"]
  kc =k //cs 
  pad =_pz_pad (t_tiles )
  normw =int (nw_vec is not None )
  kern =_pzkernel (t_tiles ,nw ,rw ,cs ,u ,kc ,pad ,normw )
  wz =state ["pz"][layer ]
  off ,pos ,val =state ["pzexc"][layer ,rw ,cs ]
  e0 =state ["z_all"][layer ]["e0"]
  stream =cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream )
  with stream :
    kern (((n //(16 *rw ))*cs ,),(nw *32 ,),(np .uint64 (x .data_ptr ()),np .uint64 (wz .data_ptr ()),np .uint64 (e0 .data_ptr ()),np .uint64 (off .data_ptr ()),np .uint64 (pos .data_ptr ()),np .uint64 (val .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (m ),np .int32 (n ),np .int32 (k ),np .uint64 (nw_vec .data_ptr ()if normw else 0 ),np .uint64 (xss .data_ptr ()if normw else 0 ),np .int32 (xst )),shared_mem =_pzsmem (t_tiles ,nw ,rw ,cs ,kc ,pad ))
  return out 
def _pooler_pnfm (x ,g ,nw_vec ,xss ,m ,n ,k ,xst =1 ):
  "cu-layer-epi-018: the 9..16-token pooler (pz) with the pre-expert norm's (1 + w) and the per-token\n    sum of squares in its epilogue, or None where that pz config is not the one _gemv16 would run."
  c =next ((c for bound ,c in _gemv16_cfgs ("pooler")if m <=bound ),None )
  if c is None or c [0 ]!="pz"or "pooler"not in g ["pz"]or not x .is_contiguous ():
    return None 
  p =c [1 ]
  z =g ["z_all"]["pooler"]
  if not _pz_ok (p ,m ,n ,k )or n !=z ["n"]or k !=z ["k"]or 16 *p ["rw"]//p ["cs"]!=32 :
    return None 
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  return _pzgemv (x ,g ,"pooler",out ,m ,n ,k ,p ,nw_vec ,xss ,xst )
def compress (w :torch .Tensor ,max_exc_frac :float =0.01 ):
  """Lossless 12-bit form of a BF16 matrix [N, K] for the ZD 4 decoders. Each row has a scale
    exponent B in [0, 127] whose window, exponent fields B + 1 .. B + 15, holds
    the most nonzero values. An in-window value with field f is stored as its raw form (field
    f - B, i.e. 1..15; same sign and mantissa): a 4-bit code (sign, the raw field's high 3 bits)
    and the raw low byte (the raw field's low bit, then the mantissa). The kernels rebuild the raw
    BF16 with byte ops and multiply it by 2^B, which is exact. A zero is stored as raw +-0. A
    nonzero value outside the window is stored as raw +0 and listed with its original value, added
    as x * w. e0 holds S = B + 127 (2^B is the BF16 S << 7). None if more than max_exc_frac would
    be listed (the callers then keep the BF16 weights)."""
  n ,k =w .shape 
  bits =w .contiguous ().view (torch .int16 ).to (torch .int32 )&0xFFFF 
  sign =bits >>15 
  f =(bits >>7 )&0xFF 
  man =bits &0x7F 
  nz =(bits &0x7FFF )!=0 
  hist =torch .zeros ((n ,256 ),dtype =torch .int32 ,device =w .device )
  hist .scatter_add_ (1 ,f .long (),nz .to (torch .int32 ))
  win =torch .nn .functional .conv1d (hist [:,None ].float (),torch .ones (1 ,1 ,15 ,device =w .device )).squeeze (1 )
  cand =win [:,1 :129 ]
  b =cand .argmax (dim =1 )
  b =b .to (torch .int32 )[:,None ]
  rf =f -b 
  inwin =nz &(rf >=1 )&(rf <=15 )
  exc =nz &~inwin 
  if exc .sum ().item ()>max_exc_frac *n *k :
    return None 
  rfc =rf .clamp (0 ,15 )
  zero =torch .zeros_like (bits )
  code =torch .where (inwin ,(sign <<3 )|(rfc >>1 ),torch .where (nz ,zero ,sign <<3 ))
  low =torch .where (inwin ,((rfc &1 )<<7 )|man ,zero )
  raw =((code >>3 )<<15 )|((code &7 )<<8 )|low 
  rawf =(raw >>7 )&0xFF 
  rawz =(raw &0x7FFF )==0 
  if bool ((~rawz &((rawf <1 )|(rawf >15 ))).any ()):
    raise RuntimeError (f"compress [{n}, {k}]: a raw value outside exponent fields 1..15")
  dec =torch .where (rawz ,raw ,(raw &0x807F )|((rawf +b )<<7 ))
  if bool (((dec !=bits )&~exc ).any ())or bool (((raw !=0 )&exc ).any ()):
    raise RuntimeError (f"compress [{n}, {k}]: bad hm planes")
  c8 =code .view (n ,k //8 ,2 ,4 )
  packed =(c8 [:,:,0 ,:]|(c8 [:,:,1 ,:]<<4 )).to (torch .uint8 ).reshape (n ,k //2 )
  rows ,cols =exc .nonzero (as_tuple =True )
  return {"low":low .to (torch .uint8 ).contiguous (),"code":packed .contiguous (),"e0":(b [:,0 ]+127 ).to (torch .uint8 ).contiguous (),"exc_rows":rows .to (torch .int32 ),"exc_cols":cols .to (torch .int32 ),"exc_val":w [rows ,cols ].float ().contiguous (),"n":n ,"k":k }
_QKV16 =[(1 ,("pzh",{'nw':4 ,'rw':2 ,'cs':8 ,'u':4 })),(8 ,("pzh",{"nw":4 ,"rw":1 ,"cs":4 ,"u":2 }))]
GEMV16_ON =True 
O_PZH =True 
_O16_P =[(8 ,("p",{"nw":16 ,"rw":1 ,"cs":1 ,"u":1 }))]
_O16_PZH =[(1 ,("pzh",{"nw":8 ,"rw":1 ,"cs":1 ,"u":1 }))]+_O16_P 
GEMV16 ={"qkv_gate":_QKV16 ,"qkv":_QKV16 ,"gate":_QKV16 ,"o":_O16_PZH ,"pooler":[(1 ,("pzh",{"nw":8 ,"rw":4 ,"cs":8 ,"u":1 ,"live":1 })),(8 ,("pzh",{"nw":16 ,"rw":2 ,"cs":1 ,"u":2 })),(16 ,("pz",{"nw":16 ,"rw":4 ,"cs":2 ,"u":2 }))],"unpooler":[(16 ,("pz",{"nw":16 ,"rw":4 ,"cs":1 ,"u":2 }))],"unpooler_slice":[(1 ,("p",{"nw":16 ,"rw":1 ,"cs":4 ,"u":1 })),(8 ,("p",{"nw":16 ,"rw":1 ,"cs":2 ,"u":4 }))],}
def _gemv16_cfgs (name ):
  if name =="o":
    return _O16_PZH if O_PZH else _O16_P 
  return GEMV16 [name ]
def _gemv16_prepare (mats ):
  g ={"p":{},"pz":{},"pzexc":{},"z_all":{},"pzh":{},"fz":{}}
  for name ,w in mats .items ():
    cfgs =GEMV16 [name ]+(_O16_P +_O16_PZH if name =="o"else [])
    z =compress (w )if any (impl in ("pz","pzh")for _ ,(impl ,_ )in cfgs )else None 
    if z is None or any (impl =="p"for _ ,(impl ,_ )in cfgs ):
      g ["p"][name ]=repack (w )
    if z is not None :
      g ["pz"][name ]=repack_z (z )
      for _ ,(impl ,p )in cfgs :
        if impl =="p":
          continue 
        g ["pzexc"][name ,p ["rw"],p ["cs"]]=exceptions_for_p (z ,p ["rw"],p ["cs"])
        if impl =="pzh"and (name ,p ["rw"],p ["cs"])not in g ["pzh"]:
          hdr =exceptions_header (z ,p ["rw"],p ["cs"])
          if hdr is not None :
            g ["pzh"][name ,p ["rw"],p ["cs"]]=hdr 
      g ["z_all"][name ]={"e0":z ["e0"],"n":z ["n"],"k":z ["k"]}
      if name in FZ_PICK :
        g ["fz"][name ]=_fz_prepare (name ,z )
    n ,k =w .shape 
    for _ ,(impl ,p )in cfgs :
      if impl !="p"and name in g ["pz"]:
        _pzkernel (1 ,p ["nw"],p ["rw"],p ["cs"],p ["u"],k //p ["cs"]).compile ()
        if name =="pooler"and impl =="pz"and 16 *p ["rw"]//p ["cs"]==32 :
          _pzkernel (2 ,p ["nw"],p ["rw"],p ["cs"],p ["u"],k //p ["cs"],1 ).compile ()
        hdr =g ["pzh"].get ((name ,p ["rw"],p ["cs"]))
        if impl =="pzh"and hdr is not None :
          _pzhkernel (1 ,p ["nw"],p ["rw"],p ["cs"],p ["u"],k //p ["cs"],hdr [0 ],int (p .get ("live",0 ))).compile ()
      else :
        _pkernel (1 ,p ["nw"],p ["rw"],p ["cs"],p ["u"],k //p ["cs"],False ,False ).compile ()
  for name ,f in g ["fz"].items ():
    for r ,nt in _FZ_TILES .get (name ,()):
      if r in f ["hdr"]and _fz_ok (r ,nt ,1 ,f ["n"],f ["k"]):
        _fz_kernel (r ,nt ,f ["k"],1 ,f ["hdr"][r ][0 ]).compile ()
  return g 
def _gemv16 (x ,name ,g ,m ,n ,k ):
  'The m <= 8 repacked GEMVs, or None for a shape they were not built for.'
  if m ==1 and FZ_ON and FZ_PICK .get (name )is not None and name in g .get ("fz",{}):
    r ,nt =FZ_PICK [name ]
    out =_fz_gemv (x ,g ["fz"][name ],n ,k ,r ,nt )
    if out is not None :
      return out 
  c =next ((c for bound ,c in _gemv16_cfgs (name )if m <=bound ),None )
  if c is None :
    return None 
  impl ,p =c 
  if name in g ["pz"]and (impl !="p"or name not in g ["p"]):
    z =g ["z_all"][name ]
    if not _pz_ok (p ,m ,n ,k )or n !=z ["n"]or k !=z ["k"]:
      return None 
    out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
    hdr =g ["pzh"].get ((name ,p ["rw"],p ["cs"]))
    if (impl =="pzh"and PZH_ON and hdr is not None and _pzhsmem ((m +7 )//8 ,p ["nw"],p ["rw"],p ["cs"],k //p ["cs"],hdr [0 ])<=200 *1024 ):
      return _pzhgemv (x ,g ,name ,hdr ,out ,m ,n ,k ,p )
    return _pzgemv (x ,g ,name ,out ,m ,n ,k ,p )
  w =g ["p"].get (name )
  if w is None or not _p_ok (p ,m ,n ,k )or n !=w .shape [0 ]*16 or k !=w .shape [1 ]*32 :
    return None 
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  return _pgemv (x ,w ,w ,out ,m ,n ,k ,p ,False )
PZH_ON =True 
_PZHKERNELS ={}
_PZH_OLD_EXC ="""    // this CTA's exceptions (row in CTA << 16 | column in slice, exact FP32 difference)
    const int mt = M < TOK ? M : TOK;
    const int e_beg = exc_off[blockIdx.x];
    const int n_pairs = (exc_off[blockIdx.x + 1] - e_beg) * mt;
    int epos[2];
    float eval[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int idx = threadIdx.x + q * NW * 32;
        epos[q] = idx < n_pairs ? exc_pos[e_beg + idx / mt] : -1;
        eval[q] = idx < n_pairs ? exc_val[e_beg + idx / mt] : 0.f;
    }
"""
_PZH_NEW_EXC ="""    // this CTA's exceptions: ECAP x (row in CTA << 16 | column in slice, FP32 difference bits), -1 past its count
    for (int idx = threadIdx.x; idx < ECAP / 2; idx += NW * 32) {
        const u32 dst = (u32)__cvta_generic_to_shared(hs + 2 * idx);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst), "l"(hdr + (size_t)blockIdx.x * (ECAP / 2) + idx) : "memory");
    }
    const int mt = M < TOK ? M : TOK;
"""
_PZH_OLD_APPLY ="""#pragma unroll
    for (int q = 0; q < 2; ++q) {
        if (epos[q] >= 0) {
            const int tok = (threadIdx.x + q * NW * 32) % mt;
            const float xv = __uint_as_float(((u32)xs[tok * XS + (epos[q] & 0xFFFF)]) << 16);
            atomicAdd(&red[(epos[q] >> 16) * TOK + tok], xv * eval[q]);
        }
    }
    for (int idx = threadIdx.x + 2 * NW * 32; idx < n_pairs; idx += NW * 32) {
        const int e = e_beg + idx / mt, tok = idx % mt;
        const int pos = exc_pos[e];
        const float xv = __uint_as_float(((u32)xs[tok * XS + (pos & 0xFFFF)]) << 16);
        atomicAdd(&red[(pos >> 16) * TOK + tok], xv * exc_val[e]);
    }
"""
_PZH_NEW_APPLY ="""    for (int idx = threadIdx.x; idx < ECAP * mt; idx += NW * 32) {
        const int2 e = hs[idx / mt];
        if (e.x >= 0) {
            const int tok = idx % mt;
            const float xv = __uint_as_float(((u32)xs[tok * XS + (e.x & 0xFFFF)]) << 16);
            atomicAdd(&red[(e.x >> 16) * TOK + tok], xv * __int_as_float(e.y));
        }
    }
"""
_PZH_OLD_XLOAD ='    for (int idx = threadIdx.x; idx < TOK * (KC / 8); idx += NW * 32) {\n        const int tok = idx / (KC / 8), c8 = idx % (KC / 8);'
_PZH_NEW_XLOAD ='    for (int idx = threadIdx.x; idx < (LIVE && M < TOK ? M : TOK) * (KC / 8); idx += NW * 32) {\n        const int tok = idx / (KC / 8), c8 = idx % (KC / 8);'
_PZH_OLD_XREAD ='                const uint4 x0 = *reinterpret_cast<const uint4*>(xrow + j * 8 * XS + ci * 64);\n                const uint4 x1 = *reinterpret_cast<const uint4*>(xrow + j * 8 * XS + ci * 64 + 8);\n'
_PZH_NEW_XREAD ='                const bool xl = !LIVE || g + j * 8 < M;\n                const uint4 x0 = xl ? *reinterpret_cast<const uint4*>(xrow + j * 8 * XS + ci * 64) : make_uint4(0u, 0u, 0u, 0u);\n                const uint4 x1 = xl ? *reinterpret_cast<const uint4*>(xrow + j * 8 * XS + ci * 64 + 8) : make_uint4(0u, 0u, 0u, 0u);\n'
def _pzh_src ():
  src =_PZSRC 
  for old ,new in (("#define KC {KC}\n","#define KC {KC}\n#define ECAP {ECAP}\n#define LIVE {LIVE}\n"),(_PZH_OLD_XLOAD ,_PZH_NEW_XLOAD ),(_PZH_OLD_XREAD ,_PZH_NEW_XREAD ),("pzgemv(const u16* __restrict__ x","pzhgemv(const u16* __restrict__ x"),("       const int* __restrict__ exc_off, const int* __restrict__ exc_pos, " "const float* __restrict__ exc_val,\n","       const int4* __restrict__ hdr,\n"),("    float* red = reinterpret_cast<float*>(smem + ((TOK * XS * 2 + 15) & ~15));\n","    int2* hs = reinterpret_cast<int2*>(smem + ((TOK * XS * 2 + 15) & ~15));  // [ECAP]\n" "    float* red = reinterpret_cast<float*>(hs + ECAP);\n"),(_PZH_OLD_EXC ,_PZH_NEW_EXC ),(_PZH_OLD_APPLY ,_PZH_NEW_APPLY )):
    assert src .count (old )==1 ,old [:60 ]
    src =src .replace (old ,new )
  return src .replace ("{NORMW}","0")
def _pzhsmem (t_tiles ,nw ,rw ,cs ,kc ,ecap ):
  return _pzsmem (t_tiles ,nw ,rw ,cs ,kc )+ecap *8 
def _pzhkernel (t_tiles ,nw ,rw ,cs ,u ,kc ,ecap ,live ):
  key =(t_tiles ,nw ,rw ,cs ,u ,kc ,ecap ,live ,ZD )
  if key not in _PZHKERNELS :
    src =_pzh_src ()
    for name ,val in zip (("T_TILES","NW","RW","CS","U","KC","ECAP","LIVE","ZD"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    kern =_PDLKernel (cupy .RawKernel (_pdl_src (src ),"pzhgemv",options =("--std=c++17",)))
    smem =_pzhsmem (t_tiles ,nw ,rw ,cs ,kc ,ecap )
    if smem >48 *1024 :
      kern .max_dynamic_shared_size_bytes =smem 
    _PZHKERNELS [key ]=kern 
  return _PZHKERNELS [key ]
def exceptions_header (z ,rw :int ,cs :int ,max_cap :int =256 ):
  "exceptions_for_p's per-CTA lists as one fixed-size header per CTA: (ecap, [CTAs, ecap, 2]\n    int32 of (row in group << 16 | column in slice, FP32 difference bits)), pos -1 past a CTA's\n    count. ecap is the largest count rounded up to a power of two (at least 8); None above max_cap."
  off ,pos ,val =exceptions_for_p (z ,rw ,cs )
  counts =(off [1 :]-off [:-1 ]).long ()
  peak =int (counts .max ().item ())
  if peak >max_cap :
    return None 
  ecap =8 
  while ecap <peak :
    ecap *=2 
  ncta ,dev =counts .numel (),pos .device 
  hdr =torch .zeros ((ncta ,ecap ,2 ),dtype =torch .int32 ,device =dev )
  hdr [:,:,0 ]=-1 
  if pos .numel ():
    cta =torch .repeat_interleave (torch .arange (ncta ,device =dev ),counts )
    slot =torch .arange (pos .numel (),device =dev )-off [:-1 ].long ()[cta ]
    hdr [cta ,slot ,0 ]=pos 
    hdr [cta ,slot ,1 ]=val .contiguous ().view (torch .int32 )
  return ecap ,hdr .contiguous ()
def _pzhgemv (x ,g ,name ,hdr ,out ,m ,n ,k ,p ):
  t_tiles =(m +7 )//8 
  nw ,rw ,cs ,u =p ["nw"],p ["rw"],p ["cs"],p ["u"]
  kc =k //cs 
  ecap ,h =hdr 
  kern =_pzhkernel (t_tiles ,nw ,rw ,cs ,u ,kc ,ecap ,int (p .get ("live",0 )))
  stream =cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream )
  with stream :
    kern (((n //(16 *rw ))*cs ,),(nw *32 ,),(np .uint64 (x .data_ptr ()),np .uint64 (g ["pz"][name ].data_ptr ()),np .uint64 (g ["z_all"][name ]["e0"].data_ptr ()),np .uint64 (h .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (m ),np .int32 (n ),np .int32 (k ),np .uint64 (0 ),np .uint64 (0 ),np .int32 (0 )),shared_mem =_pzhsmem (t_tiles ,nw ,rw ,cs ,kc ,ecap ))
  return out 
FZ_ON =True 
FZ_PICK ={"qkv_gate":(2 ,128 ),"pooler":(2 ,128 )}
_FZ_TILES ={"qkv_gate":((2 ,128 ),),"pooler":((2 ,128 ),(2 ,64 ))}
_FZ_RS =(2 ,)
_FZ_KERNELS ={}
_FZ_SRC ='''
#define R {R}
#define NT {NT}
#define KD {KD}
#define MT {MT}
#define ECAP {ECAP}
#define ZD {ZD}
typedef unsigned int u32;
typedef unsigned short u16;
'''+_ZSYM_DEV +'''
__device__ __forceinline__ uint4 ldq(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ldz(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ float bf_lo(u32 v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(u32 v) { return __uint_as_float(v & 0xffff0000u); }
// 4 codes (one per byte, s<<3 | d) -> 4 raw high bytes s<<7 | d
__device__ __forceinline__ u32 hi_bytes(u32 c, u32 e0x4) {
    return ((c & 0x08080808u) << 4) | (c & 0x07070707u);  // raw high byte: zsym8 scales by 2^B
}

extern "C" __global__ void __launch_bounds__(NT)
fzgemv(const u16* __restrict__ x, const uint4* __restrict__ low, const uint2* __restrict__ code,
       const unsigned char* __restrict__ e0p, const int2* __restrict__ hdr, u16* __restrict__ out,
       int M, int N)
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    constexpr int GPR = KD / 16;       
    constexpr int XV = GPR / NT;       
    constexpr int LD = R * XV;         
    constexpr int NWARP = NT / 32;
    constexpr int EPT = (ECAP + NT - 1) / NT;
    static_assert(GPR % NT == 0, "a row must split evenly over the threads");
    __shared__ float red[NWARP][R * MT];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * R;
     
    int2 ex[EPT];
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int idx = tid + e * NT;
        ex[e] = idx < ECAP ? hdr[(size_t)blockIdx.x * ECAP + idx] : make_int2(-1, 0);
    }
    u32 e0x4[R];
#pragma unroll
    for (int r = 0; r < R; ++r) e0x4[r] = 0x00800080u * e0p[n0 + r];
     
    const uint4* lp = low + (size_t)n0 * GPR + tid;
    const uint2* zp = code + (size_t)n0 * GPR + tid;
    uint4 q[LD];
    uint2 z[LD];
#pragma unroll
    for (int j = 0; j < LD; ++j) {
        q[j] = ldq(lp + j * NT);
        z[j] = ldz(zp + j * NT);
    }
    uint4 xr[XV][MT][2];
#pragma unroll
    for (int xi = 0; xi < XV; ++xi) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
             
            const uint4* src = reinterpret_cast<const uint4*>(
                x + (size_t)(t < M ? t : 0) * KD + (size_t)(xi * NT + tid) * 16);
            uint4 a = src[0], b = src[1];
            if (t >= M) { a = make_uint4(0u, 0u, 0u, 0u); b = a; }
            xr[xi][t][0] = a;
            xr[xi][t][1] = b;
        }
    }
    float xe[EPT][MT];
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
#pragma unroll
        for (int t = 0; t < MT; ++t)
            xe[e][t] = ex[e].x >= 0 && t < M
                ? __uint_as_float(((u32)x[(size_t)t * KD + (ex[e].x & 0xFFFF)]) << 16) : 0.f;
    }
    float acc[R][MT];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.f;
    }
#pragma unroll
    for (int j = 0; j < LD; ++j) {
        const int r = j / XV, xi = j % XV;
        const uint4 lq = q[j];
        const u32 z0 = z[j].x, z1 = z[j].y;
         
        const u32 h0 = hi_bytes(z0 & 0x0F0F0F0Fu, e0x4[r]), h1 = hi_bytes((z0 >> 4) & 0x0F0F0F0Fu, e0x4[r]);
        const u32 h2 = hi_bytes(z1 & 0x0F0F0F0Fu, e0x4[r]), h3 = hi_bytes((z1 >> 4) & 0x0F0F0F0Fu, e0x4[r]);
        u32 p[8];   
        p[0] = __byte_perm(lq.x, h0, 0x5140); p[1] = __byte_perm(lq.x, h0, 0x7362);
        p[2] = __byte_perm(lq.y, h1, 0x5140); p[3] = __byte_perm(lq.y, h1, 0x7362);
        p[4] = __byte_perm(lq.z, h2, 0x5140); p[5] = __byte_perm(lq.z, h2, 0x7362);
        p[6] = __byte_perm(lq.w, h3, 0x5140); p[7] = __byte_perm(lq.w, h3, 0x7362);
        zsym8(p, e0x4[r]);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const uint4 a = xr[xi][t][0], b = xr[xi][t][1];
            float s = acc[r][t];
            s = fmaf(bf_lo(p[0]), bf_lo(a.x), s); s = fmaf(bf_hi(p[0]), bf_hi(a.x), s);
            s = fmaf(bf_lo(p[1]), bf_lo(a.y), s); s = fmaf(bf_hi(p[1]), bf_hi(a.y), s);
            s = fmaf(bf_lo(p[2]), bf_lo(a.z), s); s = fmaf(bf_hi(p[2]), bf_hi(a.z), s);
            s = fmaf(bf_lo(p[3]), bf_lo(a.w), s); s = fmaf(bf_hi(p[3]), bf_hi(a.w), s);
            s = fmaf(bf_lo(p[4]), bf_lo(b.x), s); s = fmaf(bf_hi(p[4]), bf_hi(b.x), s);
            s = fmaf(bf_lo(p[5]), bf_lo(b.y), s); s = fmaf(bf_hi(p[5]), bf_hi(b.y), s);
            s = fmaf(bf_lo(p[6]), bf_lo(b.z), s); s = fmaf(bf_hi(p[6]), bf_hi(b.z), s);
            s = fmaf(bf_lo(p[7]), bf_lo(b.w), s); s = fmaf(bf_hi(p[7]), bf_hi(b.w), s);
            acc[r][t] = s;
        }
    }
    // x * original for the exceptions (stored as Z, decoded to 0)
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        if (ex[e].x >= 0) {
            const int rr = ex[e].x >> 16;
            const float d = __int_as_float(ex[e].y);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (rr == r) {
#pragma unroll
                    for (int t = 0; t < MT; ++t) acc[r][t] = fmaf(d, xe[e][t], acc[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float s = acc[r][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) red[warp][r * MT + t] = s;
        }
    }
    __syncthreads();
    for (int i = tid; i < R * MT; i += NT) {
        const int r = i / MT, t = i % MT;
        if (t < M) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) s += red[w][i];
            u32 bits = __float_as_uint(s);
            asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));  // round to nearest even
            out[(size_t)t * N + n0 + r] = (u16)(bits >> 16);
        }
    }
}
'''
def _fz_kernel (r ,nt ,kd ,mt ,ecap ):
  key =(r ,nt ,kd ,mt ,ecap ,ZD )
  if key not in _FZ_KERNELS :
    src =_FZ_SRC 
    for name ,val in zip (("R","NT","KD","MT","ECAP","ZD"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    _FZ_KERNELS [key ]=_PDLKernel (cupy .RawKernel (src ,"fzgemv",options =("--std=c++17",)))
  return _FZ_KERNELS [key ]
def exceptions_rows (z ,r :int ,max_cap :int =1024 ):
  "compress()'s exceptions as one fixed-size header per CTA of r whole rows: (ecap,\n    [N / r, ecap, 2] int32 of (row in CTA << 16 | column, FP32 difference bits)), -1 past a\n    CTA's count. ecap is the largest count rounded up to a power of two; None above max_cap."
  n ,k =z ["n"],z ["k"]
  if n %r or k >65536 or r >32767 :
    return None 
  rows ,cols =z ["exc_rows"].long (),z ["exc_cols"].long ()
  ncta ,dev =n //r ,rows .device 
  cta =rows //r 
  counts =torch .bincount (cta ,minlength =ncta )
  peak =int (counts .max ().item ())if rows .numel ()else 0 
  if peak >max_cap :
    return None 
  ecap =1 
  while ecap <peak :
    ecap *=2 
  hdr =torch .zeros ((ncta ,ecap ,2 ),dtype =torch .int32 ,device =dev )
  hdr [:,:,0 ]=-1 
  if rows .numel ():
    order =torch .argsort (cta ,stable =True )
    cta_s =cta [order ]
    off =torch .zeros (ncta +1 ,dtype =torch .long ,device =dev )
    off [1 :]=torch .cumsum (counts ,0 )
    slot =torch .arange (rows .numel (),device =dev )-off [:-1 ][cta_s ]
    hdr [cta_s ,slot ,0 ]=(((rows %r )<<16 )|cols )[order ].to (torch .int32 )
    hdr [cta_s ,slot ,1 ]=z ["exc_val"][order ].contiguous ().view (torch .int32 )
  return ecap ,hdr .contiguous ()
def _fz_ok (r ,nt ,m ,n ,k ):
  if not (m ==1 and r >=1 and n %r ==0 and k %16 ==0 and nt %32 ==0 and 32 <=nt <=1024 ):
    return False 
  gpr =k //16 
  if gpr %nt :
    return False 
  xv =gpr //nt 
  ld =r *xv 
  regs =6 *ld +8 *xv +2 *r +24 
  return ld <=16 and regs <=min (255 ,65536 //nt )
def _fz_prepare (name ,z ):
  hdrs ={}
  for r in _FZ_RS :
    h =exceptions_rows (z ,r )
    if h is not None :
      hdrs [r ]=h 
  return {"low":z ["low"],"code":z ["code"],"e0":z ["e0"],"n":z ["n"],"k":z ["k"],"hdr":hdrs }
def _fz_gemv (x ,f ,n ,k ,r ,nt ):
  'The one-token flat 12-bit GEMV, or None for a shape or tile it was not built for.'
  if n !=f ["n"]or k !=f ["k"]or r not in f ["hdr"]or not _fz_ok (r ,nt ,1 ,n ,k ):
    return None 
  ecap ,h =f ["hdr"][r ]
  kern =_fz_kernel (r ,nt ,k ,1 ,ecap )
  out =torch .empty ((1 ,n ),dtype =torch .bfloat16 ,device =x .device )
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    kern ((n //r ,),(nt ,),(np .uint64 (x .data_ptr ()),np .uint64 (f ["low"].data_ptr ()),np .uint64 (f ["code"].data_ptr ()),np .uint64 (f ["e0"].data_ptr ()),np .uint64 (h .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (1 ),np .int32 (n )))
  return out 
_W1ZSRC =r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(64) TMap { u64 opaque[16]; };

#define TOKN {TOKN}
#define NWG 1
#define CS {CS}
#define NSX {NS}
#define NSW {NS}
#define XB TOKN
#define EXW (NWG * 4 + 1)
#define NT (NWG * 128 + 64)
#define ECAP {ECAP}
#define OCC {OCC}
#define KG {KG}
#define SB {SB}
#define ZD {ZD}
#define EXG {EXG}

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* bar, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sm32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sm32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) {
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra WAIT_%=;\n }" :: "r"(sm32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TMap* map, int c0, int c1, u64* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(sm32(dst)), "l"((u64)map), "r"(c0), "r"(c1), "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, u32 bytes, u64* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ u64 sdesc(u32 addr) {
    // K-major, 128-byte swizzle: rows of 128 bytes, 8-row atoms 1024 bytes apart
    return (u64)((addr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}

{WGMMA}

__device__ __forceinline__ u32 hi_bytes(u32 c, u32 e0x4) {
    return ((c & 0x08080808u) << 4) | (c & 0x07070707u);  // raw high byte: zsym8 scales by 2^B
}
"""+_ZSYM_DEV +r"""
__device__ __forceinline__ void decode16(uint4 q, u32 z0, u32 z1, u32 e0x4, u32* p) {
    const u32 h0 = hi_bytes(z0 & 0x0F0F0F0Fu, e0x4), h1 = hi_bytes((z0 >> 4) & 0x0F0F0F0Fu, e0x4);
    const u32 h2 = hi_bytes(z1 & 0x0F0F0F0Fu, e0x4), h3 = hi_bytes((z1 >> 4) & 0x0F0F0F0Fu, e0x4);
    p[0] = __byte_perm(q.x, h0, 0x5140); p[1] = __byte_perm(q.x, h0, 0x7362);
    p[2] = __byte_perm(q.y, h1, 0x5140); p[3] = __byte_perm(q.y, h1, 0x7362);
    p[4] = __byte_perm(q.z, h2, 0x5140); p[5] = __byte_perm(q.z, h2, 0x7362);
    p[6] = __byte_perm(q.w, h3, 0x5140); p[7] = __byte_perm(q.w, h3, 0x7362);
    zsym8(p, e0x4);
}

extern "C" __global__ void
#if CS > 1
__cluster_dims__(CS, 1, 1)
#endif
__launch_bounds__(NT, OCC)
w1zgemm(const __grid_constant__ TMap tmx, u16* __restrict__ outp, const unsigned char* __restrict__ wpk,
        const unsigned char* __restrict__ e0p, const int* __restrict__ exc_off,
        const int* __restrict__ exc_pos, const float* __restrict__ exc_val, int M, int N, int K,
        const u16* __restrict__ xg)
{
    constexpr int ROWS = 64 * NWG;
    constexpr int WT = KG * NWG * 6144;           
    constexpr int XT = KG * TOKN * 128;          // x tile bytes per stage
    constexpr int XL = KG * XB * 128;             
    constexpr int PRW = ROWS / CS;               // output rows each rank finishes
    constexpr int TS = (PRW % 32 == 4) ? PRW : PRW + ((36 - PRW % 32) % 32);  // token stride, = 4 mod 32
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (sm32(smem_raw) & 1023)) & 1023);
    unsigned char* xring = smem;
    unsigned char* wring = smem + NSX * XT;
    u64* fullw = reinterpret_cast<u64*>(wring + NSW * WT);
    u64* emptyw = fullw + NSW;
    u64* fullx = emptyw + NSW;
    u64* emptyx = fullx + NSX;
    constexpr int RING = NSX * XT + NSW * WT + 16 * (NSX + NSW);
    constexpr int REDB = CS * TOKN * TS * 4;
#if SB
    constexpr int EXO = (RING + 15) / 16 * 16;
#else
    constexpr int EXO = ((RING > REDB ? RING : REDB) + 15) / 16 * 16;
#endif
    constexpr int TPX = TOKN + 4;                // exct token stride
    float* exct = reinterpret_cast<float*>(smem + EXO);          // [ROWS][TPX]
    int* epos_s = reinterpret_cast<int*>(exct + ROWS * TPX);
    float* eval_s = reinterpret_cast<float*>(epos_s + ECAP);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rank = blockIdx.x % CS;
    const int row0 = (blockIdx.x / CS) * ROWS;
    const int nkt = K / (64 * KG);
    const int kt0 = rank * nkt / CS, kt1 = (rank + 1) * nkt / CS;
    const int nk = kt1 - kt0;
#if SB && CS > 1
     
     
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
     
     
    if (tid == 0) {
        for (int i = 0; i < NSW; ++i) { mbar_init(&fullw[i], 1); mbar_init(&emptyw[i], NWG * 4); }
        for (int i = 0; i < NSX; ++i) { mbar_init(&fullx[i], 1); mbar_init(&emptyx[i], NWG * 4 + (EXG ? 0 : 1)); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmx) : "memory");
    }
    for (int idx = tid; idx < ROWS * TPX; idx += NT) exct[idx] = 0.f;
    __syncthreads();

    float acc[TOKN / 2];
    if (warp == EXW) {
        const int mt = M < TOKN ? M : TOKN;
        const int e_beg = exc_off[blockIdx.x], e_cnt = exc_off[blockIdx.x + 1] - e_beg;
#if EXG
         
         
         
#if EXG == 1
        const bool live = lane < mt;
        const u16* xr = xg + (size_t)(live ? lane : 0) * K + (size_t)kt0 * 64 * KG;
        for (int c0 = 0; c0 < e_cnt; c0 += 32) {
            const int nc = e_cnt - c0 < 32 ? e_cnt - c0 : 32;
            const int pl = lane < nc ? exc_pos[e_beg + c0 + lane] : 0;
            const float vl = lane < nc ? exc_val[e_beg + c0 + lane] : 0.f;
            for (int u0 = 0; u0 < nc; u0 += 8) {
                int pe[8];
                float xv[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    pe[u] = __shfl_sync(0xffffffffu, pl, u0 + u);
                    xv[u] = (live && u0 + u < nc) ? __uint_as_float((u32)xr[pe[u] & 0xFFFF] << 16) : 0.f;
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float v = __shfl_sync(0xffffffffu, vl, u0 + u);
                    if (live && u0 + u < nc) exct[(pe[u] >> 16) * TPX + lane] += __fmul_rn(xv[u], v);
                }
            }
        }
#endif
#else
        // exceptions, in step with the x ring: entries sorted by column, x read from the stage's
         
        for (int i = lane; i < e_cnt; i += 32) { epos_s[i] = exc_pos[e_beg + i]; eval_s[i] = exc_val[e_beg + i]; }
        __syncwarp();
        int ep = 0;
        for (int i = 0; i < nk; ++i) {
            const int sx = i % NSX, lim = (i + 1) * 64 * KG;
            int n_st = 0;
            for (;;) {
                const int e = ep + n_st + lane;
                const unsigned in = __ballot_sync(0xffffffffu, e < e_cnt && (epos_s[e < e_cnt ? e : 0] & 0xFFFF) < lim);
                n_st += __popc(in);
                if (in != 0xffffffffu) break;
            }
            mbar_wait(&fullx[sx], (i / NSX) & 1);
            const unsigned char* xs = xring + sx * XT;
            for (int p = lane; p < n_st * mt; p += 32) {
                const int e = ep + p / mt, tok = p % mt;
                const int pe = epos_s[e], col = (pe & 0xFFFF) - i * 64 * KG;
                const int c = col % 64, kt = col / 64;
                const float xv = __uint_as_float(((u32)*reinterpret_cast<const u16*>(
                    xs + kt * TOKN * 128 + tok * 128 + (((c >> 3) ^ (tok & 7)) << 4) + (c & 7) * 2)) << 16);
                atomicAdd(&exct[(pe >> 16) * TPX + tok], xv * eval_s[e]);
            }
            ep += n_st;
            __syncwarp();
            if (lane == 0) mbar_arrive(&emptyx[sx]);
        }
#endif
    } else if (warp >= NWG * 4) {
        if (lane == 0) {
            constexpr int D = NSW - NSX;
            for (int j = 0; j < nk + D; ++j) {
                if (j < nk) {
                    const int st = j % NSW;
                    if (j >= NSW) mbar_wait(&emptyw[st], ((j / NSW) - 1) & 1);
                    mbar_expect_tx(&fullw[st], WT);
#pragma unroll
                    for (int q = 0; q < NWG; ++q)
                        bulk_load(wring + st * WT + q * KG * 6144,
                                  wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + j) * KG * 6144, KG * 6144, &fullw[st]);
                }
                const int i = j - D;
                if (i >= 0 && i < nk) {
                    const int sx = i % NSX;
                    if (i >= NSX) mbar_wait(&emptyx[sx], ((i / NSX) - 1) & 1);
                    mbar_expect_tx(&fullx[sx], XL);
#pragma unroll
                    for (int gk = 0; gk < KG; ++gk)
                        tma2d(xring + sx * XT + gk * TOKN * 128, &tmx, ((kt0 + i) * KG + gk) * 64, 0, &fullx[sx]);
                }
            }
        }
        __syncwarp();
    } else {
        const int wg = warp >> 2;
#pragma unroll
        for (int j = 0; j < TOKN / 2; ++j) acc[j] = 0.f;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
         
         
        const int wq = warp & 3, g = lane >> 2;
        const int grow = row0 + wg * 64 + wq * 16 + g;
        const u32 e0a = 0x00800080u * e0p[grow], e0b = 0x00800080u * e0p[grow + 8];
        u32 fa[KG][8], fb[KG][8];
        for (int i = 0; i < nk; ++i) {
            mbar_wait(&fullw[i % NSW], (i / NSW) & 1);
            mbar_wait(&fullx[i % NSX], (i / NSX) & 1);
#pragma unroll
            for (int gk = 0; gk < KG; ++gk) {
                const unsigned char* wb = wring + (i % NSW) * WT + (wg * KG + gk) * 6144 + wq * 1536 + lane * 16;
                const uint4 q = *reinterpret_cast<const uint4*>(wb);
                const uint4 q8 = *reinterpret_cast<const uint4*>(wb + 512);
                const uint4 z = *reinterpret_cast<const uint4*>(wb + 1024);
                decode16(q, z.x, z.y, e0a, fa[gk]);
                decode16(q8, z.z, z.w, e0b, fb[gk]);
            }
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int gk = 0; gk < KG; ++gk) {
                const u64 dx = sdesc(sm32(xring + (i % NSX) * XT + gk * TOKN * 128));
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    wgmma_rs(acc, fa[gk][2*t], fb[gk][2*t], fa[gk][2*t+1], fb[gk][2*t+1], dx + 2*t);
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            if (lane == 0) { mbar_arrive(&emptyw[i % NSW]); mbar_arrive(&emptyx[i % NSX]); }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    const int mt = M < TOKN ? M : TOKN;
    __syncthreads();  // exct complete
#if SB
#if CS > 1
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   
#endif
    float* red = reinterpret_cast<float*>(smem + (EXO + ROWS * TPX * 4 + ECAP * 8 + 15) / 16 * 16);  // [CS][TOKN][TS]
#else
    // every CTA of the cluster is past its main loop before anyone writes into a ring
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
    float* red = reinterpret_cast<float*>(smem);  // [CS][TOKN][TS] partials, in the ring
#endif
    if (warp < NWG * 4) {
        const int wg = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = wg * 64 + w * 16 + g + 8 * h;
            const int dst = row / PRW, prow = row % PRW;
            float* base = red + (u64)rank * TOKN * TS + prow;
#if CS > 1
            u32 rbase;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbase) : "r"(sm32(base)), "r"(dst));
#endif
#pragma unroll
            for (int j = 0; j < TOKN / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int tok = 8 * j + 2 * t + e;
#if CS > 1
                    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rbase + (u32)(tok * TS) * 4), "f"(acc[4 * j + 2 * h + e] + exct[row * TPX + tok]) : "memory");
#else
                    base[tok * TS] = acc[4 * j + 2 * h + e] + exct[row * TPX + tok];
#endif
                }
            }
        }
    }
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
    for (int idx = tid; idx < PRW * mt; idx += NT) {
        const int prow = idx % PRW, tok = idx / PRW;
        float sum = 0.f;
#pragma unroll
        for (int v = 0; v < CS; ++v) sum += red[((u64)v * TOKN + tok) * TS + prow];
        const u64 o = (u64)tok * N + row0 + rank * PRW + prow;
        u32 bits = __float_as_uint(sum);
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));  // round to nearest even
        outp[o] = (u16)(bits >> 16);
    }
}
"""
def _w1z_wgmma_src (tokn ):
  nreg =tokn //2 
  outs =", ".join (f"%{i}"for i in range (nreg ))
  cons =", ".join (f'"+f"(d[{i}])'for i in range (nreg ))
  return ("__device__ __forceinline__ void wgmma_rs(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 db) {\n" "    asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %"+str (nreg +5 )+", 0;\\n" f" wgmma.mma_async.sync.aligned.m64n{tokn}k16.f32.bf16.bf16 {{{outs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, %{nreg + 3}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n\"\n" f"        : {cons}\n" "        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(db), \"r\"(1) : \"memory\");\n" "}\n")
W1Z_ON =True 
W1Z_MASK =7 
W1Z_KG =2 
_W1Z_QKVP ={"cs":8 ,"ns":3 ,"ecap":128 ,"occ":3 }
W1Z ={"pooler":[(17 ,32 ,{"cs":4 ,"ns":3 ,"ecap":128 ,"occ":2 })],"unpooler":[(9 ,16 ,{"cs":2 ,"ns":3 ,"ecap":128 ,"occ":2 }),(17 ,32 ,{"cs":2 ,"ns":3 ,"ecap":1024 ,"occ":2 })],"qkv_gate":[(9 ,32 ,_W1Z_QKVP )],"qkv_gate_sw":[(9 ,32 ,_W1Z_QKVP )],}
_W1Z_BIT ={"pooler":1 ,"unpooler":2 ,"qkv_gate":4 ,"qkv_gate_sw":4 }
_W1Z_SRCW ={"qkv_gate_sw":"qkv_gate"}
W1Z_QKV_SWEEP =False 
W1Z_QKV_PICK =0 
W1Z_QKV_VARIANTS ={1 :{"cs":4 ,"ns":3 ,"ecap":512 ,"occ":2 },2 :{"cs":8 ,"ns":3 ,"ecap":512 ,"occ":3 },3 :{"cs":4 ,"ns":4 ,"ecap":512 ,"occ":2 }}
_W1Z_WARNED =set ()
_W1ZKERNELS ={}
_W1Z_EX =True 
_LIBCUDA =None 
W1Z_SB =True 
W1Z_SB_MAX_M =16 
W1Z_EXG =1 
W1Z_EXG_MAX_M =16 
def _w1z_smem (tokn ,cs ,ns ,ecap ,kg =W1Z_KG ,sb =0 ):
  ring =kg *(ns *tokn *128 +ns *6144 )+16 *(2 *ns )
  prw =64 //cs 
  ts =prw if prw %32 ==4 else prw +((36 -prw %32 )%32 )
  red =cs *tokn *ts *4 
  if sb :
    exo =(ring +15 )//16 *16 
    return 1024 +(exo +64 *(tokn +4 )*4 +ecap *8 +15 )//16 *16 +red 
  exo =(max (ring ,red )+15 )//16 *16 
  return 1024 +exo +64 *(tokn +4 )*4 +ecap *8 
def _w1z_kernel (tokn ,cs ,ns ,ecap ,occ ,kg =W1Z_KG ,sb =0 ):
  key =(tokn ,cs ,ns ,ecap ,occ ,kg ,sb ,ZD ,W1Z_EXG if tokn <=W1Z_EXG_MAX_M else 0 )
  k =_W1ZKERNELS .get (key )
  if k is None :
    src =_W1ZSRC .replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    for name ,val in zip (("TOKN","CS","NS","ECAP","OCC","KG","SB","ZD","EXG"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =_pdl_src (src ),options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("w1zgemm")
    k .max_dynamic_shared_size_bytes =_w1z_smem (tokn ,cs ,ns ,ecap ,kg ,sb )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _W1ZKERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
def _w1z_ok (p ,m ,n ,k ,kg =W1Z_KG ,sb =0 ):
  cs ,ns ,ecap ,occ =p ["cs"],p ["ns"],p ["ecap"],p ["occ"]
  tokn =((m +7 )//8 )*8 
  if not 1 <=m <=32 or not 1 <=ecap <=1024 or ns <2 or ns *kg <4 :
    return False 
  if n %64 or k %(64 *kg *cs )or (k //64 )<cs *2 or (k //64 )%cs or 64 %cs :
    return False 
  if (n //64 )*cs >132 *occ :
    return False 
  return _w1z_smem (tokn ,cs ,ns ,ecap ,kg ,sb )<=(227 //occ )*1024 
def _w1z_sb (p ,m ,n ,k ):
  "1 when the SB epilogue keeps this config's occupancy at m tokens, else 0 (the parent's)."
  return int (W1Z_SB and m <=W1Z_SB_MAX_M and p ["cs"]>1 and _w1z_ok (p ,m ,n ,k ,sb =1 ))
def repack_w1z (z ):
  "compress()'s planes -> [N / 64][K / 64][4 warps][1536 B]: per warp (16 rows) the low bytes of\n    rows g (512 B), of rows g + 8 (512 B), then codes (lane: 8 B row g, 8 B row g + 8), a lane's 16\n    values in m16n8k16 A-fragment order (k step s: columns 16s + 2t, +1, 16s + 8 + 2t, +1), so\n    decode16's outputs are wgmma register operands as they are. Layout only."
  n ,k =z ["n"],z ["k"]
  pk =z ["code"].view (n ,k //8 ,4 )
  codes =torch .cat ([pk &0xF ,pk >>4 ],dim =2 ).reshape (n ,k )
  def lane_order (a ):
    return a .reshape (n ,k //64 ,4 ,2 ,4 ,2 ).permute (0 ,1 ,4 ,2 ,3 ,5 ).reshape (n ,k //64 ,4 ,16 )
  lo =lane_order (z ["low"])
  cd =lane_order (codes ).reshape (n ,k //64 ,4 ,2 ,2 ,4 )
  cpk =(cd [...,0 ,:]|(cd [...,1 ,:]<<4 )).reshape (n ,k //64 ,4 ,8 )
  lo =lo .reshape (n //64 ,4 ,2 ,8 ,k //64 ,4 ,16 ).permute (0 ,4 ,1 ,2 ,3 ,5 ,6 ).reshape (n //64 ,k //64 ,4 ,1024 )
  cp =cpk .reshape (n //64 ,4 ,2 ,8 ,k //64 ,4 ,8 ).permute (0 ,4 ,1 ,3 ,5 ,2 ,6 ).reshape (n //64 ,k //64 ,4 ,512 )
  return torch .cat ([lo ,cp ],dim =3 ).reshape (n //64 ,k //64 ,6144 ).contiguous ()
def exceptions_for_w1z (z ,cs ):
  'Exceptions in CSR order by CTA (64 rows, K slice), sorted by column within each CTA: (row in\n    CTA << 16 | column in slice) and the exact FP32 differences, plus the largest per-CTA count.'
  n ,k =z ["n"],z ["k"]
  kc =k //cs 
  rows ,cols =z ["exc_rows"].long (),z ["exc_cols"].long ()
  cta =(rows //64 )*cs +cols //kc 
  order =torch .argsort (cta *kc +cols %kc ,stable =True )
  ncta =(n //64 )*cs 
  counts =torch .bincount (cta ,minlength =ncta )
  off =torch .zeros (ncta +1 ,dtype =torch .int32 ,device =rows .device )
  off [1 :]=torch .cumsum (counts ,0 ).to (torch .int32 )
  pos =(((rows %64 )<<16 )|(cols %kc ))[order ].to (torch .int32 )
  peak =int (counts .max ().item ())if counts .numel ()else 0 
  return (off .contiguous (),pos .contiguous (),z ["exc_val"][order ].contiguous ()),peak 
def _w1z_prepare (dense ):
  g ,zs ,rp ={},{},{}
  for name ,entries in W1Z .items ():
    wname =_W1Z_SRCW .get (name ,name )
    w =dense [wname ]
    n ,k =w .shape 
    if n %64 or k %64 :
      continue 
    if wname not in zs :
      zs [wname ]=compress (w )
    z =zs [wname ]
    if z is None :
      continue 
    if wname not in rp :
      rp [wname ]=repack_w1z (z )
    ranges =[(lo ,hi ,p )for lo ,hi ,p in entries ]
    if _W1Z_BIT [name ]==4 and W1Z_QKV_SWEEP :
      ranges +=[(lo ,hi ,p )for lo ,hi ,_ in entries for p in W1Z_QKV_VARIANTS .values ()]
    exc ={}
    for _ ,_ ,p in ranges :
      if p ["cs"]not in exc :
        exc [p ["cs"]]=exceptions_for_w1z (z ,p ["cs"])
    g [name ]={"wz":rp [wname ],"e0":z ["e0"],"n":n ,"k":k ,"exc":exc }
    print (f"w1z {name}: exceptions {int(z['exc_rows'].numel())}, per-CTA peak by cs "+", ".join (f"{cs}: {e[1]}"for cs ,e in sorted (exc .items ())),flush =True )
    for lo ,hi ,p in ranges :
      for tokn in range (((lo +7 )//8 )*8 ,hi +1 ,8 ):
        _w1z_kernel (tokn ,p ["cs"],p ["ns"],p ["ecap"],p ["occ"])
        if p ["cs"]>1 and _w1z_ok (p ,tokn ,n ,k ,sb =1 ):
          _w1z_kernel (tokn ,p ["cs"],p ["ns"],p ["ecap"],p ["occ"],sb =1 )
  return g 
def _tmap_x (ptr ,inner ,outer ,row_bytes ,box_inner ,box_outer ):
  'A 2-D BF16 TMA tensor map (128-byte swizzle, out-of-bounds rows zero-filled), as cx-proj-019.'
  global _LIBCUDA 
  if _LIBCUDA is None :
    _LIBCUDA =ctypes .CDLL ("libcuda.so.1")
    _LIBCUDA .cuTensorMapEncodeTiled .restype =ctypes .c_int 
    _LIBCUDA .cuLaunchKernel .restype =ctypes .c_int 
  buf =(ctypes .c_uint64 *24 )()
  addr =(ctypes .addressof (buf )+63 )&~63 
  dims =(ctypes .c_uint64 *2 )(inner ,outer )
  strides =(ctypes .c_uint64 *1 )(row_bytes )
  box =(ctypes .c_uint32 *2 )(box_inner ,box_outer )
  estr =(ctypes .c_uint32 *2 )(1 ,1 )
  rc =_LIBCUDA .cuTensorMapEncodeTiled (ctypes .c_void_p (addr ),9 ,2 ,ctypes .c_void_p (ptr ),dims ,strides ,box ,estr ,0 ,3 ,2 ,0 )
  if rc !=0 :
    raise RuntimeError (f"cuTensorMapEncodeTiled failed: {rc}")
  return buf ,addr 
def _w1z_launch (kern ,grid ,block ,smem ,params ):
  global _W1Z_EX 
  stream =torch .cuda .current_stream ().cuda_stream 
  fptr =kern [1 ]
  if PDL and _W1Z_EX :
    func =_cu .CUfunction (fptr )
    cfg =_cu .CUlaunchConfig ()
    cfg .gridDimX ,cfg .gridDimY ,cfg .gridDimZ =grid ,1 ,1 
    cfg .blockDimX ,cfg .blockDimY ,cfg .blockDimZ =block ,1 ,1 
    cfg .sharedMemBytes =int (smem )
    cfg .hStream =_cu .CUstream (stream )
    attr =_cu .CUlaunchAttribute ()
    attr .id =_cu .CUlaunchAttributeID .CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION 
    attr .value .programmaticStreamSerializationAllowed =1 
    cfg .attrs =[attr ]
    cfg .numAttrs =1 
    try :
      err ,=_cu .cuLaunchKernelEx (cfg ,func ,ctypes .addressof (params ),0 )
    except TypeError as e :
      _W1Z_EX =False 
      print ("w1z: cuLaunchKernelEx rejected the raw parameter array; launching without PDL:",e ,flush =True )
    else :
      if err !=_cu .CUresult .CUDA_SUCCESS :
        raise RuntimeError (f"cuLaunchKernelEx: {err}")
      return 
  rc =_LIBCUDA .cuLaunchKernel (ctypes .c_void_p (fptr ),grid ,1 ,1 ,block ,1 ,1 ,int (smem ),ctypes .c_void_p (stream ),params ,None )
  if rc !=0 :
    raise RuntimeError (f"cuLaunchKernel failed: {rc}")
def _w1z (x ,name ,g ,m ,n ,k ):
  'The skinny compressed WGMMA for this (layer, m), or None for a shape it was not built for.'
  p =next ((p for lo ,hi ,p in W1Z [name ]if lo <=m <=hi ),None )
  if p is not None and _W1Z_BIT [name ]==4 and W1Z_QKV_PICK :
    p =W1Z_QKV_VARIANTS [W1Z_QKV_PICK ]
  if p is None or n !=g ["n"]or k !=g ["k"]or x .shape [1 ]!=k or not x .is_contiguous ()or x .data_ptr ()%16 :
    return None 
  exc =g ["exc"].get (p ["cs"])
  if exc is None or exc [1 ]>p ["ecap"]or not _w1z_ok (p ,m ,n ,k ):
    key =(name ,m ,p ["cs"],p ["ns"],p ["occ"])
    if key not in _W1Z_WARNED :
      _W1Z_WARNED .add (key )
      print (f"w1z {name} m {m} {p}: not taken (exceptions {None if exc is None else exc[1]})",flush =True )
    return None 
  (off ,pos ,val ),_ =exc 
  tokn =((m +7 )//8 )*8 
  cs ,ns ,ecap ,occ =p ["cs"],p ["ns"],p ["ecap"],p ["occ"]
  sb =_w1z_sb (p ,m ,n ,k )
  kern =_w1z_kernel (tokn ,cs ,ns ,ecap ,occ ,sb =sb )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (t .data_ptr ())for t in (out ,g ["wz"],g ["e0"],off ,pos ,val )]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k )]
  xgp =ctypes .c_uint64 (x .data_ptr ())
  params =(ctypes .c_void_p *11 )(taddr ,*[ctypes .addressof (v )for v in ptrs +ints +[xgp ]])
  _w1z_launch (kern ,(n //64 )*cs ,192 ,_w1z_smem (tokn ,cs ,ns ,ecap ,sb =sb ),params )
  del tbuf 
  return out 
GEMM_CONFIGS ={"qkv_gate":[(16 ,(16 ,32 ,4 ,128 ,4 ,4 )),(1 <<30 ,None )],"qkv_gate_sw":[(16 ,(16 ,32 ,4 ,128 ,4 ,4 )),(32 ,(32 ,64 ,4 ,128 ,4 ,4 )),(1 <<30 ,None )],"qkv":[(16 ,(16 ,32 ,4 ,128 ,4 ,4 )),(1 <<30 ,None )],"gate":[(16 ,(16 ,32 ,4 ,128 ,4 ,4 )),(1 <<30 ,None )],"o":[(16 ,(16 ,32 ,1 ,128 ,4 ,4 )),(32 ,(32 ,32 ,1 ,128 ,4 ,4 )),(1 <<30 ,None )],"pooler":[(16 ,(16 ,128 ,4 ,128 ,4 ,4 )),(32 ,(32 ,32 ,2 ,128 ,4 ,4 )),(1 <<30 ,None )],"unpooler_slice":[(16 ,(16 ,32 ,8 ,128 ,4 ,4 )),(1 <<30 ,None )],"unpooler":[(1 <<30 ,None )],}
_VG1_SRC =(
'''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
struct alignas(64) TMap { u64 opaque[16]; };

#define TOKN {TOKN}
#define CS {CS}
#define NS {NS}
#define NWG {NWG}
#define TRIG {TRIG}
#define BK 64
#define RB (BK * 2)
#define NT (NWG * 128 + 32)
''' +
_SHARED_SRC_004 +
'''__device__ __forceinline__ void tma2d(void* dst, const TMap* map, int c0, int c1, u64* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(sm32(dst)), "l"((u64)map), "r"(c0), "r"(c1), "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ u64 sdesc(u32 addr) {
    // K-major, 128-byte swizzle: rows of 128 bytes, 8-row atoms 1024 bytes apart
    return (u64)((addr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ u16 bf16_rn(float v) {
    u16 h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

{WGMMA}

 
 
 
 
''' +
_SHARED_SRC_002 +
r'''        else if (CS > 4 && rank == 4) F<(CS > 4 ? 4 : 0)>(__VA_ARGS__);   \
        else if (CS > 5 && rank == 5) F<(CS > 5 ? 5 : 0)>(__VA_ARGS__);   \
        else if (CS > 6 && rank == 6) F<(CS > 6 ? 6 : 0)>(__VA_ARGS__);   \
        else if (CS > 7 && rank == 7) F<(CS > 7 ? 7 : 0)>(__VA_ARGS__);   \
    } while (0)

extern "C" __global__ void __cluster_dims__(CS, 1, 1) __launch_bounds__(NT, 1)
vg1(const __grid_constant__ TMap tmw, const __grid_constant__ TMap tmx, void* __restrict__ dst,
    int M, int N, int K, void* __restrict__ outp)
{
    constexpr int ROWS = 64 * NWG;
    constexpr int WT = ROWS * RB;           // W bytes per stage
    constexpr int XT = TOKN * RB;           // x bytes per stage (rows past M arrive as TMA zeros)
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (sm32(smem_raw) & 1023)) & 1023);
    unsigned char* xring = smem;
    unsigned char* wring = smem + NS * XT;
    u64* full = reinterpret_cast<u64*>(wring + NS * WT);
    u64* emptyb = full + NS;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rest = (int)blockIdx.x;
    const int rank = rest % CS;
    const int row0 = (rest / CS) * ROWS;
    const int nkt = K / BK;
    const int kt0 = rank * nkt / CS, nk = (rank + 1) * nkt / CS - kt0;
    if (tid == 0) {
        for (int i = 0; i < NS; ++i) {
            mbar_init(&full[i], 1);
            mbar_init(&emptyb[i], NWG);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmw) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmx) : "memory");
    }
    __syncthreads();
#if TRIG
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    float acc[TOKN / 2];
    if (warp == NWG * 4) {
        if (lane == 0) {
            for (int i = 0; i < nk; ++i) {
                const int st = i % NS;
                if (i >= NS) mbar_wait(&emptyb[st], ((i / NS) - 1) & 1);
                mbar_expect_tx(&full[st], WT + XT);
                const int kc = (kt0 + i) * BK;
                tma2d(wring + st * WT, &tmw, kc, row0, &full[st]);
                tma2d(xring + st * XT, &tmx, kc, 0, &full[st]);
            }
        }
        __syncwarp();
    } else {
        const int wg = warp >> 2;
#pragma unroll
        for (int j = 0; j < TOKN / 2; ++j) acc[j] = 0.f;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        for (int i = 0; i < nk; ++i) {
            const int st = i % NS;
            mbar_wait(&full[st], (i / NS) & 1);
            const u64 da = sdesc(sm32(wring + st * WT + wg * 64 * RB)), dx = sdesc(sm32(xring + st * XT));
#pragma unroll
            for (int s = 0; s < BK / 16; ++s) wgmma(acc, da + 2 * s, dx + 2 * s);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            if (i > 0) {
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                const int ps = (i - 1) % NS;
                 
                if (lane == 0 && (warp & 3) == 0) mbar_arrive(&emptyb[ps]);
            }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        CL_RANKS(cl_export, acc, reinterpret_cast<float4*>(dst) + (u64)(rest / CS * CS + rank) * JT * NC, tid, M);
    }
     
     
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp < NWG * 4) {
        const int wg = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
        const int r = row0 + wg * 64 + w * 16 + g;
        CL_RANKS(cl_reduce, acc, reinterpret_cast<const float4*>(dst) + (u64)(rest / CS) * CS * JT * NC, tid, M);
        CL_RANKS(cl_store, acc, reinterpret_cast<u16*>(outp) + r, t, M, N);
    }
}
'''
)
def _vg1_wgmma_src (tokn ):
  nreg =tokn //2 
  outs =", ".join (f"%{i}"for i in range (nreg ))
  cons =", ".join (f'"+f"(d[{i}])'for i in range (nreg ))
  return ("__device__ __forceinline__ void wgmma(float* d, u64 da, u64 db) {\n" "    asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %"+str (nreg +2 )+", 0;\\n" f" wgmma.mma_async.sync.aligned.m64n{tokn}k16.f32.bf16.bf16 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n" f"        : {cons}\n" "        : \"l\"(da), \"l\"(db), \"r\"(1) : \"memory\");\n" "}\n")
VG1_ON =True 
VG1 ={"qkv_gate":[(65 ,128 ,{"nwg":1 ,"cs":3 ,"ns":8 ,"trig":0 })],}
_VG1KERNELS ={}
def _vg1_smem (tokn ,ns ,nwg ):
  return 1024 +ns *(tokn +64 *nwg )*128 +16 *ns 
def _vg1_kernel (tokn ,nwg ,cs ,ns ,trig ):
  key =(tokn ,nwg ,cs ,ns ,trig )
  k =_VG1KERNELS .get (key )
  if k is None :
    src =_VG1_SRC .replace ("{WGMMA}",_vg1_wgmma_src (tokn ))
    for name ,val in zip (("TOKN","NWG","CS","NS","TRIG"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =src ,options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("vg1")
    k .max_dynamic_shared_size_bytes =_vg1_smem (tokn ,ns ,nwg )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _VG1KERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
def _vg1_ok (p ,m ,n ,k ):
  nwg ,cs ,ns =p ["nwg"],p ["cs"],p ["ns"]
  tokn =(m +VG1_R -1 )//VG1_R *VG1_R 
  return (64 <m <=256 and nwg in (1 ,2 )and 2 <=cs <=8 and ns >=2 and n %(64 *nwg )==0 and k %64 ==0 and k //64 >=2 *cs and _vg1_smem (tokn ,ns ,nwg )<=227 *1024 )
def _vg1 (x ,w ,name ,m ,n ,k ):
  'vgcl for this (layer, m), or None for a shape it was not built for.'
  p =next ((p for lo ,hi ,p in VG1 .get (name ,())if lo <=m <=hi ),None )
  if (p is None or not _vg1_ok (p ,m ,n ,k )or x .dtype !=torch .bfloat16 or w .dtype !=torch .bfloat16 or not x .is_contiguous ()or not w .is_contiguous ()or tuple (x .shape )!=(m ,k )or tuple (w .shape )!=(n ,k )or x .data_ptr ()%16 or w .data_ptr ()%16 ):
    return None 
  nwg ,cs ,ns ,trig =p ["nwg"],p ["cs"],p ["ns"],p ["trig"]
  tokn =(m +VG1_R -1 )//VG1_R *VG1_R 
  kern =_vg1_kernel (tokn ,nwg ,cs ,ns ,trig )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  ws =torch .empty (cs *tokn *n ,dtype =torch .float32 ,device =x .device )
  tw ,aw =_tmap_x (w .data_ptr (),k ,n ,k *2 ,64 ,64 *nwg )
  tx ,ax =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  wsp ,op =ctypes .c_uint64 (ws .data_ptr ()),ctypes .c_uint64 (out .data_ptr ())
  mm ,nn ,kk =ctypes .c_int32 (m ),ctypes .c_int32 (n ),ctypes .c_int32 (k )
  params =(ctypes .c_void_p *7 )(aw ,ax ,ctypes .addressof (wsp ),ctypes .addressof (mm ),ctypes .addressof (nn ),ctypes .addressof (kk ),ctypes .addressof (op ))
  rc =_LIBCUDA .cuLaunchKernel (ctypes .c_void_p (kern [1 ]),(n //(64 *nwg ))*cs ,1 ,1 ,nwg *128 +32 ,1 ,1 ,_vg1_smem (tokn ,ns ,nwg ),ctypes .c_void_p (torch .cuda .current_stream ().cuda_stream ),params ,None )
  if rc !=0 :
    raise RuntimeError (f"vg1 cuLaunchKernel failed: {rc}")
  del tw ,tx 
  return out 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  m ,k =x .shape 
  n =w .shape [0 ]
  if VG1_ON and 64 <m <=256 and name in VG1 :
    out =_vg1 (x ,w ,name ,m ,n ,k )
    if out is not None :
      return out 
  if W1Z_ON and name in W1Z and (W1Z_MASK &_W1Z_BIT [name ])and name in state .get ("w1z",{}):
    out =_w1z (x ,name ,state ["w1z"][name ],m ,n ,k )
    if out is not None :
      return out 
  if m <=16 and GEMV16_ON and name in GEMV16 and x .is_contiguous ():
    out =_gemv16 (x ,name ,state ["g16"],m ,n ,k )
    if out is not None :
      return out 
  cp =CUDA_GEMV .get (name )
  if cp is not None and _cuda_ok (cp ,m ,n ,k )and x .is_contiguous ():
    out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
    return _cuda_gemv (x ,w ,w ,out ,m ,n ,k ,cp ,False )
  conf =None 
  for bound ,c in GEMM_CONFIGS [name ]:
    if m <=bound :
      conf =c 
      break 
  if conf is not None :
    bm ,bn ,splits ,bk ,warps ,stages =conf 
    if k %(splits *bk )or triton .cdiv (n ,bn )*triton .cdiv (m ,bm )>state [cnt ].numel ():
      conf =None 
  if conf is None :
    return _bf16_gemm_dispatch_impl (x ,w ,None )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  ws =torch .empty (splits *m *n if splits >1 else 1 ,dtype =torch .float32 ,device =x .device )
  grid =(triton .cdiv (n ,bn ),triton .cdiv (m ,bm ),splits )
  _splitk_gemm [grid ](x ,w ,out ,ws ,state [cnt ],m ,n ,k ,SPLITS =splits ,K_SPLIT =k //splits ,BLOCK_M =bm ,BLOCK_N =bn ,BLOCK_K =bk ,num_warps =warps ,num_stages =stages ,launch_pdl =False )
  return out 
@triton .jit 
def _qk_prep_kernel (qkv_ptr ,pos_ptr ,loc_ptr ,invf_ptr ,q_out_ptr ,kc_ptr ,vc_ptr ,ks_ptr ,vs_ptr ,eps ,ROPE :tl .constexpr ,SCALED :tl .constexpr ,ROW :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  row =qkv_ptr +t *ROW 
  h =tl .arange (0 ,16 )
  hk =tl .arange (0 ,2 )
  i =tl .arange (0 ,32 )
  qe =tl .load (row +h [:,None ]*64 +2 *i [None ,:]).to (tl .float32 )
  qo =tl .load (row +h [:,None ]*64 +2 *i [None ,:]+1 ).to (tl .float32 )
  ke =tl .load (row +1024 +hk [:,None ]*64 +2 *i [None ,:]).to (tl .float32 )
  ko =tl .load (row +1024 +hk [:,None ]*64 +2 *i [None ,:]+1 ).to (tl .float32 )
  vv =tl .load (row +1152 +hk [:,None ]*64 +tl .arange (0 ,64 )[None ,:]).to (tl .float32 )
  rq =tl .rsqrt ((tl .sum (qe *qe ,1 )+tl .sum (qo *qo ,1 ))/64.0 +eps )
  rk =tl .rsqrt ((tl .sum (ke *ke ,1 )+tl .sum (ko *ko ,1 ))/64.0 +eps )
  qe =qe *rq [:,None ]
  qo =qo *rq [:,None ]
  ke =ke *rk [:,None ]
  ko =ko *rk [:,None ]
  if ROPE :
    pos =tl .load (pos_ptr +t ).to (tl .float32 )
    ang =pos *tl .load (invf_ptr +i )
    c =libdevice .cos (ang )[None ,:]
    s =libdevice .sin (ang )[None ,:]
    qe ,qo =qe *c -qo *s ,qe *s +qo *c 
    ke ,ko =ke *c -ko *s ,ke *s +ko *c 
  qrow =q_out_ptr +t *1024 
  tl .store (qrow +h [:,None ]*64 +2 *i [None ,:],qe .to (tl .float8e4nv ))
  tl .store (qrow +h [:,None ]*64 +2 *i [None ,:]+1 ,qo .to (tl .float8e4nv ))
  if SCALED :
    kinv =1.0 /tl .load (ks_ptr )
    vinv =1.0 /tl .load (vs_ptr )
    ke =ke *kinv 
    ko =ko *kinv 
    vv =vv *vinv 
  loc =tl .load (loc_ptr +t )
  krow =kc_ptr +loc *128 
  tl .store (krow +hk [:,None ]*64 +2 *i [None ,:],ke .to (tl .float8e4nv ))
  tl .store (krow +hk [:,None ]*64 +2 *i [None ,:]+1 ,ko .to (tl .float8e4nv ))
  tl .store (vc_ptr +loc *128 +hk [:,None ]*64 +tl .arange (0 ,64 )[None ,:],vv .to (tl .float8e4nv ))
@triton .jit 
def _router_gemm_kernel (x_ptr ,w_ptr ,lo_ptr ,ws_ptr ,T ,K :tl .constexpr ,SPLITS :tl .constexpr ,BLOCK_T :tl .constexpr ,BLOCK_N :tl .constexpr ,BLOCK_K :tl .constexpr ,FP32_X :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  pid_n =tl .program_id (0 )
  pid_t =tl .program_id (1 )
  pid_k =tl .program_id (2 )
  offs_t =pid_t *BLOCK_T +tl .arange (0 ,BLOCK_T )
  mask_t =offs_t <T 
  offs_n =pid_n *BLOCK_N +tl .arange (0 ,BLOCK_N )
  K_SPLIT :tl .constexpr =K //SPLITS 
  k0 =pid_k *K_SPLIT 
  acc =tl .zeros ((BLOCK_T ,BLOCK_N ),dtype =tl .float32 )
  for kk in range (0 ,K_SPLIT ,BLOCK_K ):
    offs_k =k0 +kk +tl .arange (0 ,BLOCK_K )
    x =tl .load (x_ptr +offs_t [:,None ]*K +offs_k [None ,:],mask =mask_t [:,None ],other =0.0 )
    w =tl .load (w_ptr +offs_n [:,None ]*K +offs_k [None ,:])
    if FP32_X :
      acc =tl .dot (x ,tl .trans (w ),acc ,input_precision ="ieee")
    else :
      acc =tl .dot (x ,tl .trans (w ),acc )
      lo =tl .load (lo_ptr +offs_n [:,None ]*K +offs_k [None ,:])
      acc =tl .dot (x ,tl .trans (lo ),acc )
  tl .store (ws_ptr +(pid_k *T +offs_t [:,None ])*256 +offs_n [None ,:],acc ,mask =mask_t [:,None ])
@triton .jit 
def _router_gemv_kernel (x_ptr ,w_ptr ,ws_ptr ,T ,K :tl .constexpr ,SPLITS :tl .constexpr ,BLOCK_T :tl .constexpr ,BLOCK_N :tl .constexpr ,BLOCK_K :tl .constexpr ):
  'FP32 x [T, K] (T <= BLOCK_T <= 8) times FP32 router rows, FP32 FMA: partials [SPLITS, T, 256].'
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  pid_n =tl .program_id (0 )
  pid_k =tl .program_id (1 )
  offs_t =tl .arange (0 ,BLOCK_T )
  mask_t =offs_t <T 
  offs_n =pid_n *BLOCK_N +tl .arange (0 ,BLOCK_N )
  K_SPLIT :tl .constexpr =K //SPLITS 
  k0 =pid_k *K_SPLIT 
  acc =tl .zeros ((BLOCK_T ,BLOCK_N ,BLOCK_K ),dtype =tl .float32 )
  for kk in range (0 ,K_SPLIT ,BLOCK_K ):
    offs_k =k0 +kk +tl .arange (0 ,BLOCK_K )
    x =tl .load (x_ptr +offs_t [:,None ]*K +offs_k [None ,:],mask =mask_t [:,None ],other =0.0 )
    w =tl .load (w_ptr +offs_n [:,None ]*K +offs_k [None ,:])
    acc +=x [:,None ,:]*w [None ,:,:]
  out =tl .sum (acc ,axis =2 )
  tl .store (ws_ptr +(pid_k *T +offs_t [:,None ])*256 +offs_n [None ,:],out ,mask =mask_t [:,None ])
@triton .jit 
def _routing_kernel (ws_ptr ,bias_ptr ,ls_ptr ,ids_ptr ,wts_ptr ,lids_ptr ,T ,SPLITS :tl .constexpr ,MULT :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,256 )
  sp =tl .arange (0 ,SPLITS )
  part =tl .load (ws_ptr +(sp [:,None ]*T +t )*256 +cols [None ,:])
  lg =tl .sum (part ,0 )
  scores =tl .sigmoid (lg *MULT )
  biased =scores +tl .load (bias_ptr +cols )
  slot =tl .arange (0 ,8 )
  ids =tl .zeros ((8 ,),dtype =tl .int32 )
  picked =tl .zeros ((8 ,),dtype =tl .float32 )
  for j in tl .static_range (8 ):
    best =tl .argmax (biased ,axis =0 )
    hit =cols ==best 
    p =tl .sum (tl .where (hit ,scores ,0.0 ),axis =0 )
    ids =tl .where (slot ==j ,best ,ids )
    picked =tl .where (slot ==j ,p ,picked )
    biased =tl .where (hit ,float ("-inf"),biased )
  wts =picked /(tl .sum (picked ,axis =0 )+1e-15 )
  ls =tl .load (ls_ptr )
  local =(ids -ls +256 )%256 
  lids =tl .where (local <32 ,local ,-1 )
  tl .store (ids_ptr +t *8 +slot ,ids )
  tl .store (wts_ptr +t *8 +slot ,wts )
  tl .store (lids_ptr +t *8 +slot ,lids )
@triton .jit 
def _post_expert_kernel (y_ptr ,wts_ptr ,lids_ptr ,g_ptr ,out_ptr ,eps ,N :tl .constexpr ):
  t =tl .program_id (0 )
  cols =tl .arange (0 ,N )
  g =1.0 +tl .load (g_ptr +cols ).to (tl .float32 )
  acc =tl .zeros ((N ,),dtype =tl .float32 )
  for s in range (8 ):
    lid =tl .load (lids_ptr +t *8 +s )
    if lid >=0 :
      y =tl .load (y_ptr +(t *8 +s )*N +cols ).to (tl .float32 )*g 
      r =tl .rsqrt (tl .sum (y *y ,0 )/N +eps )
      acc +=(tl .load (wts_ptr +t *8 +s )*r )*y 
  tl .store (out_ptr +t *N +cols ,acc .to (tl .bfloat16 ))
@triton .jit 
def _boundary_kernel (stream_ptr ,br_ptr ,gate_ptr ,gpost_ptr ,wnext_ptr ,out_stream_ptr ,out_bf16_ptr ,out_f32_ptr ,BR_COLS :tl .constexpr ,HAS_GPOST :tl .constexpr ,WRITE_F32 :tl .constexpr ,TEMP :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,8192 )
  if BR_COLS ==8192 :
    br =tl .load (br_ptr +t *BR_COLS +cols ).to (tl .float32 )
  else :
    br =tl .load (br_ptr +t *BR_COLS +cols ,mask =cols <BR_COLS ,other =0.0 ).to (tl .float32 )
  s =tl .load (stream_ptr +t *8192 +cols )
  g =tl .load (gate_ptr +cols ).to (tl .float32 )/TEMP 
  wn =1.0 +tl .load (wnext_ptr +cols ).to (tl .float32 )
  if HAS_GPOST :
    br =br *(1.0 +tl .load (gpost_ptr +cols ).to (tl .float32 ))
  r1 =tl .rsqrt (tl .sum (br *br ,0 )/8192.0 +1e-8 )
  beta =tl .sigmoid (g )
  alpha =tl .sqrt (tl .maximum (tl .sigmoid (-g )*(1.0 +beta ),1e-3 ))
  s2 =alpha *s +beta *(br *r1 )
  tl .store (out_stream_ptr +t *8192 +cols ,s2 )
  r2 =tl .rsqrt (tl .sum (s2 *s2 ,0 )/8192.0 +1e-5 )
  hcur =s2 *r2 *wn 
  tl .store (out_bf16_ptr +t *8192 +cols ,hcur .to (tl .bfloat16 ))
  if WRITE_F32 :
    tl .store (out_f32_ptr +t *8192 +cols ,hcur )
_BOUNDARY_SRC ='\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ float bf(u16 b) { return __uint_as_float(((u32)b) << 16); }\n__device__ __forceinline__ u16 to_bf(float f) {\n    u32 bits = __float_as_uint(f);\n    asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));\n    return (u16)(bits >> 16);\n}\n__device__ __forceinline__ float block_sum(float v, float* red) {\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);\n    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;\n    if (lane == 0) red[warp] = v;\n    __syncthreads();\n    float s = 0.f;\n#pragma unroll\n    for (int w = 0; w < 8; ++w) s += red[w];\n    return s;\n}\n\n// T272: one fresh shared barrier per possible reduction call site. All eight\n// register-source contributions are counted, and every reader acquires its own\n// CTA\'s completed phase. Initial cluster join and full PDL wait remain intact.\n__device__ __forceinline__ void b272_wait(unsigned long long* bar) {\n    const u32 b = (u32)__cvta_generic_to_shared(bar);\n    asm volatile("{ .reg .pred p; b272_wait: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0; @!p bra b272_wait; }"\n                 :: "r"(b) : "memory");\n}\n__device__ __forceinline__ float cluster_sum(float* slot, float v, unsigned long long* bar) {\n     \n    u32 rank;\n    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));\n    if (threadIdx.x < 8) {\n        u32 local = (u32)__cvta_generic_to_shared(&slot[rank]);\n        u32 remote, remote_bar;\n        const u32 local_bar = (u32)__cvta_generic_to_shared(bar);\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"((u32)threadIdx.x));\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_bar) : "r"(local_bar), "r"((u32)threadIdx.x));\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"\n                     :: "r"(remote), "f"(v), "r"(remote_bar) : "memory");\n    }\n    b272_wait(bar);\n    float s = 0.f;\n#pragma unroll\n    for (int r = 0; r < 8; ++r) s += slot[r];\n    return s;\n}\n__device__ __forceinline__ float4 block_sum4(float4 v, float4* red) {\n    for (int o = 16; o > 0; o >>= 1) {\n        v.x += __shfl_xor_sync(0xffffffff, v.x, o);\n        v.y += __shfl_xor_sync(0xffffffff, v.y, o);\n        v.z += __shfl_xor_sync(0xffffffff, v.z, o);\n        v.w += __shfl_xor_sync(0xffffffff, v.w, o);\n    }\n    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;\n    if (lane == 0) red[warp] = v;\n    __syncthreads();\n    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < 8; ++w) {\n        const float4 t = red[w];\n        s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;\n    }\n    return s;\n}\n__device__ __forceinline__ float4 cluster_sum4(float4* slot, float4 v, unsigned long long* bar) {\n    u32 rank;\n    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));\n    if (threadIdx.x < 8) {\n        u32 local = (u32)__cvta_generic_to_shared(&slot[rank]);\n        u32 remote, remote_bar;\n        const u32 local_bar = (u32)__cvta_generic_to_shared(bar);\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"((u32)threadIdx.x));\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_bar) : "r"(local_bar), "r"((u32)threadIdx.x));\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n                     :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");\n    }\n    b272_wait(bar);\n    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int r = 0; r < 8; ++r) {\n        const float4 t = slot[r];\n        s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;\n    }\n    return s;\n}\nextern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(256)\nboundary(const float* __restrict__ stream, const u16* __restrict__ br, int br_cols,\n         const u16* __restrict__ gate, const u16* __restrict__ gpost, int has_gpost,\n         const u16* __restrict__ wnext, float* __restrict__ out_stream, u16* __restrict__ out_h,\n         float* __restrict__ out_h32, int write_f32, float inv_temp, float* __restrict__ zss, int zst,\n         int fuse)\n{\n    __shared__ float red1[8], red2[8], slot1[8], slot2[8];\n    __shared__ float4 red4[8], slot4[8];\n    __shared__ unsigned long long b272_bars[5];\n    __shared__ float b272_fallback1[8], b272_fallback2[8];\n    if (threadIdx.x < 5) {\n        const u32 b = (u32)__cvta_generic_to_shared(b272_bars + threadIdx.x);\n        const u32 bytes = threadIdx.x == 2 ? 128 : 32;\n        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n    __syncthreads();\n    bool ss2_whole = false;\n     \n     \n    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n    const int row = blockIdx.x >> 3;\n    u32 rank;\n    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));\n    const int c0 = rank * 1024 + threadIdx.x * 4;\n    const size_t base = (size_t)row * 8192 + c0;\n     \n    // stream is the call\'s input (first boundary) or the first boundary\'s output (second): every\n     \n    // kernel that let us launch has passed its wait, so the first boundary has completed by now\n     \n     \n    float4 sv = *reinterpret_cast<const float4*>(stream + base);\n    uint2 gv = *reinterpret_cast<const uint2*>(gate + c0);\n    uint2 wv = *reinterpret_cast<const uint2*>(wnext + c0);\n    uint2 bv = make_uint2(0, 0), pv = make_uint2(0, 0);\n    if (has_gpost) pv = *reinterpret_cast<const uint2*>(gpost + c0);\n    float g[4] = {bf(gv.x & 0xffff), bf(gv.x >> 16), bf(gv.y & 0xffff), bf(gv.y >> 16)};\n    float s[4] = {sv.x, sv.y, sv.z, sv.w};\n    float al[4], be[4];\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n        float w = g[i] * inv_temp;\n        be[i] = 1.f / (1.f + expf(-w));\n        al[i] = sqrtf(fmaxf((1.f / (1.f + expf(w))) * (1.f + be[i]), 1e-3f));\n    }\n    // 106: the sliced second boundary (<= 8 tokens: branch columns 0..1023 only) has every branch\n     \n     \n    const bool sliced = br_cols <= 1024;\n    const bool pre = sliced && rank != 0;\n    float s2[4];\n    float br_recompute[4] = {0.f, 0.f, 0.f, 0.f};\n    float ss2 = 0.f;\n    if (pre) {\n        if (has_gpost) {\n            // SGLang scales its explicit zero pad as well. Preserve 0*NaN\n            // and 0*Inf so the uniform fallback can redo the whole boundary.\n            br_recompute[0] = __fmul_rn(0.f, 1.f + bf(pv.x & 0xffff));\n            br_recompute[1] = __fmul_rn(0.f, 1.f + bf(pv.x >> 16));\n            br_recompute[2] = __fmul_rn(0.f, 1.f + bf(pv.y & 0xffff));\n            br_recompute[3] = __fmul_rn(0.f, 1.f + bf(pv.y >> 16));\n        }\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n            s2[i] = al[i] * s[i];\n            ss2 += s2[i] * s2[i];\n            if (!isfinite(br_recompute[i]) || !isfinite(be[i]))\n                ss2 = __uint_as_float(0x7fc00000u);\n        }\n        ss2 = block_sum(ss2, red2);\n    }\n    asm volatile("griddepcontrol.wait;" ::: "memory");\n    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n     \n    if (zss != nullptr && rank == 0 && threadIdx.x == 0) zss[(size_t)row * zst] = 0.f;\n    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    if (!pre) {\n        if (c0 < br_cols) bv = *reinterpret_cast<const uint2*>(br + (size_t)row * br_cols + c0);\n        float b[4] = {bf(bv.x & 0xffff), bf(bv.x >> 16), bf(bv.y & 0xffff), bf(bv.y >> 16)};\n        if (has_gpost) {\n            b[0] *= 1.f + bf(pv.x & 0xffff); b[1] *= 1.f + bf(pv.x >> 16);\n            b[2] *= 1.f + bf(pv.y & 0xffff); b[3] *= 1.f + bf(pv.y >> 16);\n        }\n#pragma unroll\n        for (int i = 0; i < 4; ++i) br_recompute[i] = b[i];\n        if (fuse) {\n             \n             \n             \n            float4 q = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n            for (int i = 0; i < 4; ++i) {\n                const float u = al[i] * s[i], v = be[i] * b[i];\n                q.x += b[i] * b[i]; q.y += u * u; q.z += u * v; q.w += v * v;\n            }\n            q = block_sum4(q, red4);\n            if (!sliced) q = cluster_sum4(slot4, q, b272_bars + 2);\n            const float r1 = rsqrtf(q.x / 8192.f + 1e-8f);\n#pragma unroll\n            for (int i = 0; i < 4; ++i) s2[i] = al[i] * s[i] + be[i] * (b[i] * r1);\n            const float ss2_raw = q.y + r1 * (2.f * q.z + r1 * q.w);\n            ss2 = isnan(ss2_raw) ? ss2_raw : fmaxf(ss2_raw, 0.f);\n            ss2_whole = !sliced;   \n        } else {\n            float ss = b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3];\n            ss = block_sum(ss, red1);\n            const float r1 = rsqrtf((sliced ? ss : cluster_sum(slot1, ss, b272_bars + 0)) / 8192.f + 1e-8f);\n#pragma unroll\n            for (int i = 0; i < 4; ++i) {\n                s2[i] = al[i] * s[i] + be[i] * (b[i] * r1);\n                ss2 += s2[i] * s2[i];\n            }\n            ss2 = block_sum(ss2, red2);\n        }\n    }\n    const float ss2_all = ss2_whole ? ss2 : cluster_sum(slot2, ss2, b272_bars + 1);\n    float r2;\n    if (!isfinite(ss2_all)) {\n        // Uniform across all eight CTAs. Recompute the actual two norms;\n        // the expanded norm and skipped zero-pad multiply are unsafe here.\n        float ss = 0.f;\n#pragma unroll\n        for (int i = 0; i < 4; ++i) ss += br_recompute[i] * br_recompute[i];\n        ss = block_sum(ss, red1);\n        const float r1 = rsqrtf(cluster_sum(b272_fallback1, ss, b272_bars + 3) / 8192.f + 1e-8f);\n        ss2 = 0.f;\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n            s2[i] = al[i] * s[i] + be[i] * (br_recompute[i] * r1);\n            ss2 += s2[i] * s2[i];\n        }\n        ss2 = block_sum(ss2, red2);\n        r2 = rsqrtf(cluster_sum(b272_fallback2, ss2, b272_bars + 4) / 8192.f + 1e-5f);\n    } else {\n        r2 = rsqrtf(ss2_all / 8192.f + 1e-5f);\n    }\n    *reinterpret_cast<float4*>(out_stream + base) = make_float4(s2[0], s2[1], s2[2], s2[3]);\n    float wn[4] = {bf(wv.x & 0xffff), bf(wv.x >> 16), bf(wv.y & 0xffff), bf(wv.y >> 16)};\n    float h[4];\n#pragma unroll\n    for (int i = 0; i < 4; ++i) h[i] = s2[i] * r2 * (1.f + wn[i]);\n    uint2 hv;\n    hv.x = (u32)to_bf(h[0]) | ((u32)to_bf(h[1]) << 16);\n    hv.y = (u32)to_bf(h[2]) | ((u32)to_bf(h[3]) << 16);\n    *reinterpret_cast<uint2*>(out_h + base) = hv;\n    if (write_f32) *reinterpret_cast<float4*>(out_h32 + base) = make_float4(h[0], h[1], h[2], h[3]);\n     \n     \n}\n'
CLUSTER_BOUNDARY_MAX_TOKENS =32 
BND_FUSE =1 
def _boundary (stream ,br ,gate ,gpost ,wnext ,out_stream ,out_h ,out_h32 ,br_cols ,has_gpost ,write_f32 ,state ,zss =None ,zst =1 ):
  tokens =stream .shape [0 ]
  if state .get ("boundary")is not None and tokens <=CLUSTER_BOUNDARY_MAX_TOKENS :
    with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
      state ["boundary"]((tokens *8 ,),(256 ,),(np .uint64 (stream .data_ptr ()),np .uint64 (br .data_ptr ()),np .int32 (br_cols ),np .uint64 (gate .data_ptr ()),np .uint64 (gpost .data_ptr ()),np .int32 (has_gpost ),np .uint64 (wnext .data_ptr ()),np .uint64 (out_stream .data_ptr ()),np .uint64 (out_h .data_ptr ()),np .uint64 (out_h32 .data_ptr ()),np .int32 (write_f32 ),np .float32 (1.0 /RESIDUAL_TEMPERATURE ),np .uint64 (zss .data_ptr ()if zss is not None else 0 ),np .int32 (zst ),np .int32 (BND_FUSE )))
    return 
  assert zss is None ,"zss: only the cluster boundary zeroes it"
  _boundary_kernel [(tokens ,)](stream ,br ,gate ,gpost ,wnext ,out_stream ,out_h ,out_h32 ,BR_COLS =br_cols ,HAS_GPOST =bool (has_gpost ),WRITE_F32 =bool (write_f32 ),TEMP =RESIDUAL_TEMPERATURE ,num_warps =16 ,launch_pdl =PDL )
@triton .jit 
def _rmsnorm_kernel (x_ptr ,w_ptr ,out_ptr ,N :tl .constexpr ,eps ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,N )
  x =tl .load (x_ptr +t *N +cols ).to (tl .float32 )
  r =tl .rsqrt (tl .sum (x *x ,0 )/N +eps )
  y =x *r *(1.0 +tl .load (w_ptr +cols ).to (tl .float32 ))
  tl .store (out_ptr +t *N +cols ,y .to (tl .bfloat16 ))
@triton .jit 
def _rmsnorm_rows_kernel (x_ptr ,w_ptr ,out_ptr ,ROW :tl .constexpr ,N :tl .constexpr ,eps ,PS ,NP :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,N )
  x =tl .load (x_ptr +t *ROW +cols )
  for p in tl .static_range (1 ,NP ):
    x +=tl .load (x_ptr +p *PS +t *ROW +cols )
  x =x .to (tl .bfloat16 ).to (tl .float32 )
  r =tl .rsqrt (tl .sum (x *x ,0 )/N +eps )
  y =x *r *(1.0 +tl .load (w_ptr +cols ).to (tl .float32 ))
  tl .store (out_ptr +t *N +cols ,y .to (tl .bfloat16 ))
@triton .jit 
def _routing_rows_kernel (lg_ptr ,bias_ptr ,ls_ptr ,ids_ptr ,wts_ptr ,lids_ptr ,ROW :tl .constexpr ,LO :tl .constexpr ,MULT :tl .constexpr ,PS ,NP :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,256 )
  hi =tl .load (lg_ptr +t *ROW +cols )
  lo =tl .load (lg_ptr +t *ROW +LO +cols )
  for p in tl .static_range (1 ,NP ):
    hi +=tl .load (lg_ptr +p *PS +t *ROW +cols )
    lo +=tl .load (lg_ptr +p *PS +t *ROW +LO +cols )
  lg =hi +lo 
  scores =tl .sigmoid (lg *MULT )
  biased =scores +tl .load (bias_ptr +cols )
  slot =tl .arange (0 ,8 )
  ids =tl .zeros ((8 ,),dtype =tl .int32 )
  picked =tl .zeros ((8 ,),dtype =tl .float32 )
  for j in tl .static_range (8 ):
    best =tl .argmax (biased ,axis =0 )
    hit =cols ==best 
    p =tl .sum (tl .where (hit ,scores ,0.0 ),axis =0 )
    ids =tl .where (slot ==j ,best ,ids )
    picked =tl .where (slot ==j ,p ,picked )
    biased =tl .where (hit ,float ("-inf"),biased )
  wts =picked /(tl .sum (picked ,axis =0 )+1e-15 )
  ls =tl .load (ls_ptr )
  local =(ids -ls +256 )%256 
  lids =tl .where (local <32 ,local ,-1 )
  tl .store (ids_ptr +t *8 +slot ,ids )
  tl .store (wts_ptr +t *8 +slot ,wts )
  tl .store (lids_ptr +t *8 +slot ,lids )
@triton .jit 
def _routing_rows_net_kernel (lg_ptr ,bias_ptr ,ls_ptr ,ids_ptr ,wts_ptr ,lids_ptr ,ROW :tl .constexpr ,LO :tl .constexpr ,MULT :tl .constexpr ,NATIVE :tl .constexpr ,PS ,NP :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,256 )
  hi =tl .load (lg_ptr +t *ROW +cols )
  lo =tl .load (lg_ptr +t *ROW +LO +cols )
  for p in tl .static_range (1 ,NP ):
    hi +=tl .load (lg_ptr +p *PS +t *ROW +cols )
    lo +=tl .load (lg_ptr +p *PS +t *ROW +LO +cols )
  lg =hi +lo 
  scores =tl .sigmoid (lg *MULT )
  biased =scores +tl .load (bias_ptr +cols )
  bits =tl .where (biased ==0.0 ,0.0 ,biased ).to (tl .uint32 ,bitcast =True )
  flip =tl .where ((bits &0x80000000 )!=0 ,0xffffffff ,0x80000000 ).to (tl .uint32 )
  ordered =bits ^flip 
  keys =(ordered .to (tl .uint64 )<<32 )|(255 -cols ).to (tl .uint64 )
  slot =tl .arange (0 ,8 )
  if NATIVE :
    top =tl .topk (keys ,8 ,descending =True )
  else :
    top =tl .gather (tl .sort (keys ,descending =True ),slot ,axis =0 )
  ids =(255 -(top &0xffffffff ).to (tl .int32 )).to (tl .int32 )
  picked =tl .gather (scores ,ids ,axis =0 )
  wts =picked /(tl .sum (picked ,axis =0 )+1e-15 )
  ls =tl .load (ls_ptr )
  local =(ids -ls +256 )%256 
  lids =tl .where (local <32 ,local ,-1 )
  tl .store (ids_ptr +t *8 +slot ,ids )
  tl .store (wts_ptr +t *8 +slot ,wts )
  tl .store (lids_ptr +t *8 +slot ,lids )
VROUTE ="n4"
MOE_CUDA_SRC =r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <string>
#include <cstdio>
#include <type_traits>

#define DEV __device__ __forceinline__

namespace mk {

constexpr int KD = 4096;           
constexpr int CHUNKS = KD / 64;    
constexpr int BK = 256;            
constexpr int CPS = BK / 64;       
constexpr int KST = KD / BK;       
constexpr int XROW = BK + 8;       
constexpr int MAXE = 256;
constexpr int NOUT = 4096;         
constexpr int MAXK = 16;           
constexpr int KCNT = 1024;         

struct GemmParams {
  const uint4* wq;             
  const uint2* wsf;            
  const float* gs;             
  const __nv_bfloat16* act;    
  const int* offsets;          
  const int* pair_token;       
  const int* pair_of;          
  const float* topw;           
  __nv_bfloat16* inter;        
  float* y;                    
  float* ss;                   
  int* tok_cnt;                
  const int* tok_need;         
  __nv_bfloat16* out;          
  const __nv_bfloat16* normw;  
  int RT;                      
  int nexp;
  int e0;
  int topk;
  int fastsf;
  int fuse_final;
  int dyn;                     
  int* qctr;                   
  int sorted;                 // queue order: experts by descending token count, all blocks of one (e, rb) adjacent
  int l2h;                     
  const int* ids;              
  int M;
  int ksplit;                  
  float* ypart;                
  int* kcnt;                   
  int* gdone;                  
                               
  int rt1;                     
  int pub1;                    
  const uint4* wq2;            
  const float* gs2;            
  int RT2;                     
  int norm_shards;             
   
   
  const float* xss;
  float xeps;
  int xst;                     
};
constexpr int PNF_MAXP = 256;   
constexpr int PNF_MAXM = 64;

DEV void cp_async16(void* smem, const void* gmem) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem) : "memory");
}
DEV void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEV void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

DEV void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

DEV uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}

 
DEV void make_scales(uint32_t two, bool fast, uint32_t& slo, uint32_t& shi) {
  if (fast) {   
    const uint32_t t0 = __byte_perm(two, 0u, 0x4040), t1 = __byte_perm(two, 0u, 0x4141);
    slo = ((t0 & 0x007F007Fu) << 4) + 0x77807780u;
    shi = ((t1 & 0x007F007Fu) << 4) + 0x77807780u;
  } else {
    uint32_t h2;
    unsigned short t = (unsigned short)(two & 0xFFFFu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(t));
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    float2 f = __half22float2(hh);
    const float k = __int_as_float((119 + 127) << 23);
    __nv_bfloat16 a = __float2bfloat16_rn(f.x * k);
    __nv_bfloat16 b = __float2bfloat16_rn(f.y * k);
    __nv_bfloat162 A = __halves2bfloat162(a, a), B = __halves2bfloat162(b, b);
    slo = *reinterpret_cast<uint32_t*>(&A);
    shi = *reinterpret_cast<uint32_t*>(&B);
  }
}

 
 
 
 
 
 
DEV void dequant(uint32_t w, uint32_t slo, uint32_t shi, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t v = __funnelshift_l(w, w, 10);
  const uint32_t r0 = w & M;
  const uint32_t r1 = v & M;
  const uint32_t r2 = (v << 3) & M;
  const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & M;
  a[0] = bmul2(r0, slo);
  a[1] = bmul2(r1, shi);
  a[2] = bmul2(r2, slo);
  a[3] = bmul2(r3, shi);
}

 
 
 
 
DEV uint32_t make_scale2(uint32_t src, int odd) {
  return __byte_perm(src, 0u, odd ? 0x4342 : 0x4140) * 16u + 0x77807780u;
}
DEV uint32_t bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n fma.rn.bf16x2 %0, %1, t, %3;\n}\n"
      : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEV uint32_t bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n fma.rn.bf16x2 %0, %1, t, %3;\n}\n"
      : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEV void dequant_s2(uint32_t w, uint32_t s2, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t v = __funnelshift_l(w, w, 10);
  const uint32_t r0 = w & M;
  const uint32_t r1 = v & M;
  const uint32_t r2 = (v << 3) & M;
  const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & M;
  a[0] = bmul2_lo(r0, s2);
  a[1] = bmul2_hi(r1, s2);
  a[2] = bmul2_lo(r2, s2);
  a[3] = bmul2_hi(r3, s2);
}

DEV void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV int ld_acquire_gpu(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}

DEV unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(bar)) : "memory");
}
DEV void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n }\n"
      :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEV void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

 
 
 
DEV uint64_t l2_evict_first() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(q)); return q; }
DEV uint64_t l2_evict_last() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(q)); return q; }
DEV void tma_load_h(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}

constexpr int UNIT = 9216;         
constexpr int UNIT4 = UNIT / 16;   
 
 
 
 
 
constexpr int U5B = 8896;
constexpr int S5H = 352;

template <int NW, int BT, int NS, int SU, int FU = 0>
struct __align__(16) SmemT {
  uint4 wb[NS][NW / 4][SU][UNIT4];
  __nv_bfloat16 x[NS][BT][SU * BK + 8];
  uint64_t full[NS];
  uint64_t empty[NS];
  uint64_t pubf[2];            
  uint64_t pube[2];            
  int pub_e[2], pub_n[2];
  int off[MAXE + 1];
  int iend[MAXE];
  int iend2[MAXE];
  int4 qit[NS];                
  unsigned char perm[64];     // queue position -> local expert (sorted order, <= 64 local experts)
  int iendB[FU ? MAXE : 1];    
   
  float rp[(FU && BT <= 8) ? PNF_MAXP : 1];
  float rt[(FU && BT <= 8) ? PNF_MAXM : 1];
  uint64_t rready;
};

struct Item { int e, rb, t0, nt; };

template <int BT>
DEV Item decode_item(int item, const int* iend, const int* off, int nexp, int RB) {
  int lo = 0, hi = nexp - 1;
  while (lo < hi) { int mid = (lo + hi) >> 1; if (iend[mid] > item) hi = mid; else lo = mid + 1; }
  const int e = lo;
  const int base = e ? iend[e - 1] : 0;
  const int r = item - base;
  const int T = off[e + 1] - off[e];
  const int ntb = (T + BT - 1) / BT;
  Item it;
  it.e = e;
  it.rb = r / ntb;
  const int tb = r - it.rb * ntb;
  it.t0 = off[e] + tb * BT;
  it.nt = min(BT, T - tb * BT);
  return it;
}

 
 
 
template <int BT>
DEV int heavy_blocks(int T) {
  if (T <= 0) return 0;
  const int ntb = (T + BT - 1) / BT;
  const int tail = T - (ntb - 1) * BT;
  return (BT <= 8 || tail > 8) ? ntb : ntb - 1;
}

template <int BT>
DEV Item decode_any(int id, bool dyn, const int* iend, const int* iend2, const int* off, int nexp, int RB, const unsigned char* perm, bool srt) {
  if (!dyn) return decode_item<BT>(id, iend, off, nexp, RB);
  const int totH = iend[nexp - 1];
  const bool heavy = id < totH;
  const int* ie = heavy ? iend : iend2;
  const int r0 = heavy ? id : id - totH;
  int lo = 0, hi = nexp - 1;
  while (lo < hi) { int mid = (lo + hi) >> 1; if (ie[mid] > r0) hi = mid; else lo = mid + 1; }
  const int e = srt ? perm[lo] : lo;
  const int r = r0 - (lo ? ie[lo - 1] : 0);
  const int T = off[e + 1] - off[e];
  const int ntb = (T + BT - 1) / BT;
  const int nhb = srt ? ntb : heavy_blocks<BT>(T);
  Item it;
  it.e = e;
  int tb;
  if (heavy) { it.rb = r / nhb; tb = r - it.rb * nhb; }
  else { it.rb = r; tb = ntb - 1; }
  it.t0 = off[e] + tb * BT;
  it.nt = min(BT, T - tb * BT);
  return it;
}

template <int NC> struct MinB { static constexpr int v = NC <= 2 ? 8 : ((16 / NC) > 0 ? (16 / NC) : 1); };

 
template <int NC, int BT> struct MinBB { static constexpr int v = (BT > 16 && NC <= 4) ? 2 : MinB<NC>::v; };
 
 
template <int MODE, int NC, int BT> struct MinBM { static constexpr int v = MODE == 3 ? 2 : MinBB<NC, BT>::v; };

 
 
 
 
 
 
 
 
 
 
template <int MODE, bool DYN, int BT> struct PubW { static constexpr int v = ((MODE == 1 || MODE == 3) && DYN && BT <= 16) ? 1 : 0; };

template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F = false, bool FDIV = false>
__global__ void __launch_bounds__((NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, MinBM<MODE, NW / RPW, BT>::v) gemm_kernel(GemmParams p) {
  static_assert(NW % 4 == 0 && BT <= 64 && KST % SU == 0 && NW % RPW == 0, "config");
   
   
   
   
   
   
   
  constexpr bool FUSED = MODE == 3;
  static_assert(!FUSED || (DYN && ((BT <= 8 && RPW == 1) || (BT == 32 && RPW == 2))), "fused config");
  constexpr bool S5 = FUSED && FAST == 2;
  static_assert(!S5 || (NW == 4 && RPW == 1 && BT == 8), "s5 config");
  constexpr int UB = S5 ? U5B : UNIT;     
  constexpr int UQ = UB / 16;             
  constexpr int NCW = NW / RPW;           
  using S = SmemT<NW, BT, NS, SU, (FUSED ? 1 : 0)>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  S& sm = *reinterpret_cast<S*>(smem_raw);
  constexpr int PUB = PubW<MODE, DYN, BT>::v;
  constexpr int NT = (NCW + 1 + PUB) * 32;
  constexpr int NG = BT / 8;
  constexpr int NACC = NG > 2 ? 1 : (NG * RPW == 1 ? 4 : 2);
  constexpr int NKS = KST / SU;           
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nexp = p.nexp;
  const int RB = p.RT / NW;
  const int RG = p.RT / 4;

  if (tid == NCW * 32) {   
    for (int i = 0; i < NS; ++i) { mbar_init(&sm.full[i], 1); mbar_init(&sm.empty[i], NCW); }
    if (PUB) for (int i = 0; i < 2; ++i) { mbar_init(&sm.pubf[i], NCW); mbar_init(&sm.pube[i], 1); }
    mbar_init(&sm.rready, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // bs 1, gate/up (static order): the token's local experts come straight from topk_ids (an input),
   
   
   
   
   
   
   
  int pf = 0, pf_nt = 0;   
  if constexpr (MODE == 1 && !DYN) {
    if (p.M == 1 && warp == NCW) {
      const unsigned FULL = 0xffffffffu;
      int le = -1;
      if (lane < p.topk) { const int v = __ldg(p.ids + lane) - p.e0; if (v >= 0 && v < nexp) le = v; }
      bool first = le >= 0;
      for (int j = 0; j < p.topk; ++j) { const int o = __shfl_sync(FULL, le, j); if (j < lane && o == le) first = false; }
      int below = 0, cnt = 0, dist_below = 0;
      for (int j = 0; j < p.topk; ++j) {
        const int o = __shfl_sync(FULL, le, j);
        const bool f = __shfl_sync(FULL, first, j);
        if (le >= 0 && o >= 0) {
          if (o == le) ++cnt;
          if (o < le) { ++below; if (f) ++dist_below; }
        }
      }
      const int nact = __popc(__ballot_sync(FULL, first));
      const bool big = __ballot_sync(FULL, cnt > BT) != 0u;
      const int item = (int)blockIdx.x;
      if (!big && item < nact * RB) {
        const int k = item / RB, rb = item - k * RB;
        const unsigned m = __ballot_sync(FULL, first && dist_below == k);
        const int src = __ffs(m) - 1;
        const int e = __shfl_sync(FULL, le, src);
        const int nt = __shfl_sync(FULL, cnt, src);
        const unsigned char* wsrc =
            reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + e) * RG + (size_t)rb * (NW / 4)) * KST * UNIT;
        pf = NS < NKS ? NS : NKS;
        pf_nt = nt;
        if (lane == 0) {
          for (int k2 = 0; k2 < pf; ++k2) {
            uint64_t* bar = &sm.full[k2];
            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));
#pragma unroll
            for (int w4 = 0; w4 < NW / 4; ++w4)
              tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + k2 * SU) * UNIT, SU * UNIT, bar);
          }
        }
      }
    }
  }
   
   
   
   
  int pf3 = 0, pe3 = 0, prb3 = 0, pt03 = 0, pnt3 = 0;
  if constexpr (FUSED) {
    if (p.fuse_final & 262144) {   
      for (int e = tid; e < nexp; e += NT) sm.iend2[e] = 0;   
      __syncthreads();
      const int MK = p.M * p.topk;
      for (int i = tid; i < MK; i += NT) {
        const int v = __ldg(p.ids + i) - p.e0;
        if (v >= 0 && v < nexp) atomicAdd(&sm.iend2[v], 1);
      }
      __syncthreads();
    }
    if ((p.fuse_final & 262144) && warp == NCW) {
      const unsigned FULL = 0xffffffffu;
      const int per = (nexp + 31) >> 5, base = lane * per;
      int sI = 0, sT = 0;
      for (int k = 0; k < per; ++k) {
        const int e = base + k;
        if (e < nexp) { const int T = sm.iend2[e]; sI += RB * ((T + BT - 1) / BT); sT += T; }
      }
      int iI = sI, iT = sT;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(FULL, iI, d), b2 = __shfl_up_sync(FULL, iT, d);
        if (lane >= d) { iI += a; iT += b2; }
      }
      const int tot0p = __shfl_sync(FULL, iI, 31);
      const int b = (int)blockIdx.x;
      if (b < tot0p) {
        const unsigned m = __ballot_sync(FULL, iI - sI <= b && b < iI);
        const int src = __ffs(m) - 1;
        int fe = 0, frb = 0, ft0 = 0, fnt = 0;
        if (lane == src) {
          int r = iI - sI, t = iT - sT;
          for (int k = 0; k < per; ++k) {
            const int e = base + k;
            if (e >= nexp) break;
            const int T = sm.iend2[e];
            const int ntb = (T + BT - 1) / BT, ni = RB * ntb;
            if (b < r + ni) {
              const int loc = b - r;
              const int rb = loc / ntb, tb = loc - rb * ntb;
              fe = e; frb = rb; ft0 = t + tb * BT; fnt = min(BT, T - tb * BT);
              break;
            }
            r += ni; t += T;
          }
        }
        pe3 = __shfl_sync(FULL, fe, src); prb3 = __shfl_sync(FULL, frb, src);
        pt03 = __shfl_sync(FULL, ft0, src); pnt3 = __shfl_sync(FULL, fnt, src);
        pf3 = (p.fuse_final & 524288) ? 1 : (NS < NKS ? NS : NKS);
        if (lane == 0) {
          const unsigned char* wsrc =
              reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + pe3) * RG + (size_t)prb3 * (NW / 4)) * KST * UB;
          sm.qit[0] = make_int4(pe3, prb3, pt03, pnt3);   
          const int nu = (p.fuse_final & 1048576) ? SU / 2 : SU;   
          for (int k2 = 0; k2 < pf3; ++k2) {
            uint64_t* bar = &sm.full[k2];
            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + pnt3 * SU * BK * 2));
#pragma unroll
            for (int w4 = 0; w4 < NW / 4; ++w4)
              tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + k2 * SU) * UB, nu * UB, bar);
          }
        }
        __syncwarp();
      }
    }
  }
   
   
   
  if (MODE != 2) pdl_wait();
  pdl_trigger();
  if constexpr (MODE == 1 && !DYN) {
     
     
    if (pf > 0 && warp == NCW && lane == 0)
      for (int k2 = 0; k2 < pf; ++k2)
        for (int r = 0; r < pf_nt; ++r) tma_load(&sm.x[k2][r][0], p.act + k2 * SU * BK, SU * BK * 2, &sm.full[k2]);
  }
   
   
  int qid0 = 0;
  if (FUSED && (p.fuse_final & 8192) && !(p.fuse_final & 262144) && warp == NCW && lane == 0) qid0 = atomicAdd(p.qctr, 1);
  for (int i = tid; i <= nexp; i += NT) sm.off[i] = __ldcg(p.offsets + i);
  __syncthreads();
  // sorted (queue only, <= 64 local experts): experts in descending token count (longest first, so the
  // small experts' cheap items fill the tail), and every token block of one (expert, row block) adjacent
   
  const bool srt = DYN && p.sorted && nexp <= 64;
  if (warp == 0) {
    const int per = (nexp + 31) >> 5;
    const int base = lane * per;
    int sum = 0;
    constexpr bool dyn = DYN;
    int sum2 = 0;
    if (srt) {
      for (int k = 0; k < per; ++k) {
        const int e = base + k;
        if (e < nexp) {
          const int T = sm.off[e + 1] - sm.off[e];
          int rank = 0;
          for (int e2 = 0; e2 < nexp; ++e2) {
            const int T2 = sm.off[e2 + 1] - sm.off[e2];
            rank += (T2 > T) || (T2 == T && e2 < e);
          }
          sm.perm[rank] = (unsigned char)e;
        }
      }
      __syncwarp();
    }
    for (int k = 0; k < per; ++k) {
      const int pos = base + k;
      if (pos < nexp) {
        const int e = srt ? sm.perm[pos] : pos;
        const int T = sm.off[e + 1] - sm.off[e];
        const int nb = T > 0 ? (T + BT - 1) / BT : 0, nh = (dyn && !srt) ? heavy_blocks<BT>(T) : nb;
        sum += RB * nh; sum2 += RB * (nb - nh);
      }
    }
    int inc = sum, inc2 = sum2;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, d), v2 = __shfl_up_sync(0xffffffffu, inc2, d);
      if (lane >= d) { inc += v; inc2 += v2; }
    }
    int run = inc - sum, run2 = inc2 - sum2;
    for (int k = 0; k < per; ++k) {
      const int pos = base + k;
      if (pos < nexp) {
        const int e = srt ? sm.perm[pos] : pos;
        const int T = sm.off[e + 1] - sm.off[e];
        const int nb = T > 0 ? (T + BT - 1) / BT : 0, nh = (dyn && !srt) ? heavy_blocks<BT>(T) : nb;
        run += RB * nh; run2 += RB * (nb - nh);
        sm.iend[pos] = run; sm.iend2[pos] = run2;
        if constexpr (FUSED) sm.iendB[pos] = (run / RB) * (p.RT2 / NW);   
      }
    }
    if constexpr (MODE == 2 && DYN) {
      // cc-moe-007: down items of experts with 1..16 tokens (the sorted queue's suffix), for the half-item tail
      int c16 = 0;
      for (int k = 0; k < per; ++k) {
        const int e = base + k;
        if (e < nexp) { const int T = sm.off[e + 1] - sm.off[e]; c16 += (T >= 1 && T <= 16) ? 1 : 0; }
      }
      c16 = __reduce_add_sync(0xffffffffu, c16);
      if (lane == 0) sm.iendB[0] = RB * c16;
    }
  }
  __syncthreads();
  constexpr bool dyn = DYN;
  // 039: bs-1 down (static order): when twice the items still fit in one wave (2 local experts: 256
   
   
   
   
  constexpr bool KSP = MODE == 2 && !DYN && NG == 1 && (NKS % 2) == 0;
  const int total0 = sm.iend[nexp - 1] + sm.iend2[nexp - 1];
  const int ksh = (KSP && p.ksplit && 2 * total0 <= (int)gridDim.x && total0 * NW <= KCNT) ? 1 : 0;
  const int nks = NKS >> ksh;             
  const int total = total0 << ksh;
   
  // experts with <= 16 tokens) run as two 64-row half items each. A half item's slot holds two
   
   
   
  constexpr bool HALF = MODE == 2 && DYN && FAST && NW == 8 && RPW == 2 && SU == 1 && BT >= 32 && (KST % 2) == 0;
  int hsplit = 0;
  if constexpr (HALF) {
    if (srt && (p.fuse_final & (8388608 | 16777216)))
      hsplit = min(sm.iendB[0], (p.fuse_final & 16777216) ? total : min(total, (int)gridDim.x));
  }
  const int hbase = total - hsplit;   
  const int totalq = total + hsplit;
  if (!FUSED && (int)blockIdx.x >= totalq) {
     
    if (MODE == 2) pdl_wait();
    return;
  }
  const int nmy = (total - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  const int nst = nmy * nks;   

  if (PUB && warp == NCW + 1) {
    if constexpr (FUSED && BT <= 8) {
      if (p.xss) {
         
         
        const int P = sm.off[nexp];
        int tk[PNF_MAXP / 32];
#pragma unroll
        for (int j = 0; j < PNF_MAXP / 32; ++j) { const int i = lane + 32 * j; tk[j] = i < P ? __ldcg(p.pair_token + i) : 0; }
#pragma unroll
        for (int j = 0; j < PNF_MAXM / 32; ++j) {
          const int t = lane + 32 * j;
          if (t < p.M) sm.rt[t] = rsqrtf(__ldcg(p.xss + (size_t)t * p.xst) * (1.f / (float)KD) + p.xeps);
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < PNF_MAXP / 32; ++j) { const int i = lane + 32 * j; if (i < P) sm.rp[i] = sm.rt[tk[j]]; }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.rready);
      }
    }
     
     
     
     
    if (p.gdone && lane == 0) {
      for (int k = 0;; ++k) {
        const int sl = k & 1;
        mbar_wait(&sm.pubf[sl], (uint32_t)((k >> 1) & 1));
        const int e = sm.pub_e[sl], n = sm.pub_n[sl];
        if (e < 0) break;
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        atomicAdd(p.gdone + e, n);
        mbar_arrive(&sm.pube[sl]);
      }
    }
    return;
  }

  if (!DYN && warp == NCW) {
     
    int ks = 0, slot = 0, li = 0, nt = 0, kb = 0;
    const unsigned char* wsrc = nullptr;
    const __nv_bfloat16* xsrc = nullptr;
    const int pre = (MODE == 2) ? (nst < NS ? nst : NS) : pf;   
    if (MODE == 2) {
       
      for (int s = 0; s < pre; ++s) {
        if (ks == 0) {
          const int id = (int)blockIdx.x + li * (int)gridDim.x;
          const Item it = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);
          wsrc = reinterpret_cast<const unsigned char*>(p.wq) +
                 ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;
          nt = it.nt;
          kb = (id & ksh) * nks;
        }
        if (lane == 0) {
          uint64_t* bar = &sm.full[slot];
          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));
#pragma unroll
          for (int w4 = 0; w4 < NW / 4; ++w4)
            tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + (kb + ks) * SU) * UNIT, SU * UNIT, bar);
        }
        if (++ks == nks) { ks = 0; ++li; }
        if (++slot == NS) slot = 0;
      }
      pdl_wait();
      ks = 0; slot = 0; li = 0;
    }
    for (int s = 0; s < nst; ++s) {
      if (ks == 0) {
        const int id = (int)blockIdx.x + li * (int)gridDim.x;
        const Item it = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);
        wsrc = reinterpret_cast<const unsigned char*>(p.wq) +
               ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;
        nt = it.nt;
        kb = (id & ksh) * nks;
        int row = 0;
        if (lane < it.nt) row = (MODE == 1) ? p.pair_token[it.t0 + lane] : (it.t0 + lane);
        xsrc = p.act + (size_t)row * KD;
      }
      if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);
      uint64_t* bar = &sm.full[slot];
      if (lane == 0 && s >= pre) {
        mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));
#pragma unroll
        for (int w4 = 0; w4 < NW / 4; ++w4)
          tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + (kb + ks) * SU) * UNIT, SU * UNIT, bar);
      }
      if (lane < nt && (MODE == 2 || s >= pre)) tma_load(&sm.x[slot][lane][0], xsrc + (kb + ks) * SU * BK, SU * BK * 2, bar);
      if (++ks == nks) { ks = 0; ++li; }
      if (++slot == NS) slot = 0;
    }
    return;
  }

  if (FUSED && warp == NCW) {
     
    const unsigned FULL = 0xffffffffu;
    const int RB2 = p.RT2 / NW, RG2 = p.RT2 / 4;
    const int tot0 = total, tot1 = sm.iendB[nexp - 1];
    int slot = 0, s = 0, ph = 0;
    const bool pre = (p.fuse_final & 262144) != 0;   
     
     
    const bool l2h = BT == 32 && p.l2h != 0;
    uint64_t pol_first = 0, pol_last = 0;
    if constexpr (BT == 32) { pol_first = l2_evict_first(); pol_last = l2_evict_last(); }
    auto take = [&](int qi) -> int {
      int v = 0;
      if (lane == 0) v = atomicAdd(p.qctr + qi, 1);
      v = __shfl_sync(FULL, v, 0);
      return (pre && qi == 0) ? v + (int)gridDim.x : v;
    };
     
     
    // exactly; more than 32 experts, or light items (BT 32 unsorted), keep decode_any.
    const bool qb = nexp <= 32 && (BT <= 8 || srt);
    auto lookup = [&](int q, int phase) -> Item {
      if (!qb) {
        return phase ? decode_any<BT>(q, true, sm.iendB, sm.iend2, sm.off, nexp, RB2, sm.perm, srt)
                     : decode_any<BT>(q, true, sm.iend, sm.iend2, sm.off, nexp, RB, sm.perm, srt);
      }
      int e = 0, o = 0, t = 0, lo = 0, hi = 0;
      if (lane < nexp) {
        const int* ends = phase ? sm.iendB : sm.iend;
        e = srt ? (int)sm.perm[lane] : lane;
        o = sm.off[e]; t = sm.off[e + 1] - o;
        lo = lane ? ends[lane - 1] : 0; hi = ends[lane];
      }
      const unsigned hits = __ballot_sync(FULL, lane < nexp && lo <= q && q < hi);
      const int owner = __ffs(hits) - 1;
      e = __shfl_sync(FULL, e, owner); o = __shfl_sync(FULL, o, owner);
      t = __shfl_sync(FULL, t, owner); lo = __shfl_sync(FULL, lo, owner);
      const int ntb = (t + BT - 1) / BT;
      const int r = q - lo, rb = r / ntb, tb = r - rb * ntb;
      return Item{e, rb, o + tb * BT, min(BT, t - tb * BT)};
    };
    int id = pre ? (int)blockIdx.x : ((p.fuse_final & 8192) ? __shfl_sync(FULL, qid0, 0) : take(0));
    if (id >= tot0) { ph = 1; id = take(1); }
    int e_ready = -1;
    while (id < (ph ? tot1 : tot0)) {
      const Item it = lookup(id, ph);
      const bool wfirst = l2h && (sm.off[it.e + 1] - sm.off[it.e]) <= BT;
      const unsigned char* wsrc = ph
          ? reinterpret_cast<const unsigned char*>(p.wq2) + ((size_t)(p.e0 + it.e) * RG2 + (size_t)it.rb * (NW / 4)) * KST * UB
          : reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UB;
      if (ph && it.e != e_ready) {
         
        const int need = p.rt1 * (sm.off[it.e + 1] - sm.off[it.e]);
        const int* gp = p.gdone + it.e;
        int spins = 0;
        while (ld_acquire_gpu(gp) < need) {
          __nanosleep(64);
          if (++spins > (1 << 24)) __trap();   
        }
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        e_ready = it.e;
      }
      int row = 0;
      if (lane < it.nt) row = ph ? (it.t0 + lane) : p.pair_token[it.t0 + lane];
      const __nv_bfloat16* xsrc = (ph ? (const __nv_bfloat16*)p.inter : p.act) + (size_t)row * KD;
      const int nt = it.nt;
      int nxt = 0, nph = ph;
      if (pf3 && s == 0 && (ph || it.e != pe3 || it.rb != prb3 || it.t0 != pt03 || it.nt != pnt3)) __trap();   
      for (int ks = 0; ks < NKS; ++ks) {
        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);
        uint64_t* bar = &sm.full[slot];
        if (lane == 0 && s < pf3 && (p.fuse_final & 1048576)) {   
#pragma unroll
          for (int w4 = 0; w4 < NW / 4; ++w4)
            tma_load(&sm.wb[slot][w4][0][0] + (SU / 2) * UQ, wsrc + ((size_t)w4 * KST + ks * SU + SU / 2) * UB, (SU - SU / 2) * UB, bar);
        }
        if (lane == 0 && s >= pf3) {   
          if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16), it.rb, it.t0, it.nt);
          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * SU * BK * 2));
#pragma unroll
          for (int w4 = 0; w4 < NW / 4; ++w4) {
            if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar, pol_first);
            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar);
          }
        }
        if (lane < nt) {
          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar, pol_last);
          else tma_load(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar);
        }
        if (ks == NKS - 1) {
          nxt = take(ph);
          if (!ph && nxt >= tot0) { nph = 1; nxt = take(1); }
        }
        ++s;
        if (++slot == NS) slot = 0;
      }
      id = nxt; ph = nph;
    }
    if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);
    if (lane == 0) { sm.qit[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&sm.full[slot]); }
    return;
  }

  if (!FUSED && DYN && warp == NCW) {
    // ---------------- producer ----------------
    int slot = 0, s = 0, li = 0;
    auto next_id = [&]() -> int {
      if (!dyn) return (int)blockIdx.x + (li++) * (int)gridDim.x;
      int v = 0;
      if (lane == 0) v = atomicAdd(p.qctr + (MODE - 1), 1);
      return __shfl_sync(0xffffffffu, v, 0);
    };
    int id = next_id();
    Item it = {0, 0, 0, 0};
    const unsigned char* wsrc = nullptr;
    const bool l2h = p.l2h != 0;
    const uint64_t pol_first = l2_evict_first(), pol_last = l2_evict_last();
    bool wfirst = false;   
    int hh = 0;           // cc-moe-007: 0 = whole item, 1 / 2 = row half 0 / 1 (two K-stages per slot)
    auto set_item = [&]() {
      int bid = id;
      hh = 0;
      if (HALF && id >= hbase) { const int k = id - hbase; bid = hbase + (k >> 1); hh = 1 + (k & 1); }
      it = decode_any<BT>(bid, dyn, sm.iend, sm.iend2, sm.off, nexp, RB, sm.perm, srt);
      wsrc = reinterpret_cast<const unsigned char*>(p.wq) + ((size_t)(p.e0 + it.e) * RG + (size_t)it.rb * (NW / 4)) * KST * UNIT;
      if (hh) wsrc += (size_t)(hh - 1) * KST * UNIT;
      wfirst = l2h && (sm.off[it.e + 1] - sm.off[it.e]) <= BT;
    };
    if (id < totalq) set_item();
    int pre = 0;
    if (MODE == 2) {
       
      if (id < totalq && !hh) {
        pre = NS < NKS ? NS : NKS;
        if (lane == 0) {
          sm.qit[0] = make_int4(it.e, it.rb, it.t0, it.nt);
          for (int k = 0; k < pre; ++k) {
            uint64_t* bar = &sm.full[k];
            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + it.nt * SU * BK * 2));
#pragma unroll
            for (int w4 = 0; w4 < NW / 4; ++w4) {
              if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar, pol_first);
              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar);
            }
          }
        }
      }
      // down reads gate/up's inter only after gate/up has fully finished (forward() / experts() pass
       
      pdl_wait();
    }
    int e_ready = -1;
    while (id < totalq) {
      if (MODE == 2 && p.gdone && it.e != e_ready) {
        const int need = p.rt1 * (sm.off[it.e + 1] - sm.off[it.e]);
        const int* gp = p.gdone + it.e;
        while (ld_acquire_gpu(gp) < need) __nanosleep(64);
         
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        e_ready = it.e;   
      }
      int row = 0, row2 = 0;
      if (lane < it.nt) row = (MODE == 1) ? p.pair_token[it.t0 + lane] : (it.t0 + lane);
      if (BT > 32 && lane + 32 < it.nt) row2 = (MODE == 1) ? p.pair_token[it.t0 + lane + 32] : (it.t0 + lane + 32);
      const __nv_bfloat16* xsrc = p.act + (size_t)row * KD;
      const __nv_bfloat16* xsrc2 = p.act + (size_t)row2 * KD;
      const int nt = it.nt;
      int nxt = totalq;
      const int nsl = hh ? NKS / 2 : NKS;   
      for (int ks = 0; ks < nsl; ++ks) {
        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);
        uint64_t* bar = &sm.full[slot];
        if (HALF && hh) {
           
          if (lane == 0) {
            if (ks == 0) sm.qit[slot] = make_int4(it.e | (hh << 16), it.rb, it.t0, it.nt);
            mbar_expect_tx(bar, (uint32_t)(2 * UNIT + 2 * nt * BK * 2));
#pragma unroll
            for (int w4 = 0; w4 < 2; ++w4) {
              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * UNIT, UNIT, bar, pol_first);
              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * UNIT, UNIT, bar);
            }
          }
          if (lane < nt) {
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
              if (l2h) tma_load_h(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * ks + h2) * BK, BK * 2, bar, pol_last);
              else tma_load(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * ks + h2) * BK, BK * 2, bar);
            }
          }
        } else {
        if (lane == 0 && s >= pre) {
          if (ks == 0) sm.qit[slot] = make_int4(it.e, it.rb, it.t0, it.nt);
          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));
#pragma unroll
          for (int w4 = 0; w4 < NW / 4; ++w4) {
            if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar, pol_first);
            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar);
          }
        }
        if (lane < nt) {
          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar, pol_last);
          else tma_load(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar);
        }
        if (BT > 32 && lane + 32 < nt) tma_load(&sm.x[slot][lane + 32][0], xsrc2 + ks * SU * BK, SU * BK * 2, bar);
        }
        if (ks == nsl - 1) nxt = next_id();
        ++s;
        if (++slot == NS) slot = 0;
      }
      id = nxt;
      if (id < totalq) set_item();
    }
     
    if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);
    if (lane == 0) { sm.qit[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&sm.full[slot]); }
    return;
  }

  // ---------------- consumers ----------------
  const int g = lane >> 2, q = lane & 3;
  const int s5li = (warp & 1) * 32 + lane;   
  const int s5cw = s5li / 3, s5cs = 5 * (s5li - 3 * s5cw);
  float acc[RPW][NACC][NG][4];
  Item cur = {0, 0, 0, 0};
  int cph = 0;   
  int chh = 0;   
  int slot = 0, ks = 0, li = 0, kpart = 0, citem = 0;
  uint32_t phase = 0;
  bool rrdy = false;   
  int pk = 0;   
  auto hand_off = [&](int e, int n) {
    const int sl = pk & 1;
    if (warp == 0) {
      if (pk >= 2) mbar_wait(&sm.pube[sl], (uint32_t)(((pk >> 1) - 1) & 1));
      if (lane == 0) { sm.pub_e[sl] = e; sm.pub_n[sl] = n; }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.pubf[sl]);
    ++pk;
  };
  for (int s = 0;; ++s) {
    if constexpr (DYN) mbar_wait(&sm.full[slot], phase);
    else if (s >= nst) break;
    if (ks == 0) {
      if constexpr (DYN) {
        const int4 v = sm.qit[slot];   
        if (v.x < 0) {
          if constexpr (PUB) { if (p.gdone) hand_off(-1, 0); }
          break;
        }
        cur.e = v.x & 0xFFFF; cur.rb = v.y; cur.t0 = v.z; cur.nt = v.w;
        cph = FUSED ? (v.x >> 16) : 0;
        chh = HALF ? (v.x >> 16) : 0;
      } else {
        const int id = (int)blockIdx.x + li * (int)gridDim.x;
        cur = decode_item<BT>(id >> ksh, sm.iend, sm.off, nexp, RB);
        kpart = id & ksh;
        citem = id >> ksh;
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int a = 0; a < NACC; ++a)
#pragma unroll
          for (int tg = 0; tg < NG; ++tg) { acc[r][a][tg][0] = acc[r][a][tg][1] = acc[r][a][tg][2] = acc[r][a][tg][3] = 0.f; }
    }
    const int ng = (cur.nt + 7) >> 3;
    if constexpr (!DYN) mbar_wait(&sm.full[slot], phase);
     
     
    auto stage = [&](auto ngc) {
      constexpr int NGA = decltype(ngc)::value;
#pragma unroll
      for (int u = 0; u < SU; ++u) {
        uint2 sv[RPW];
        uint32_t s5a = 0, s5c = 0, s5d = 0;
        if constexpr (S5) {
          const uint32_t* sb = reinterpret_cast<const uint32_t*>(&sm.wb[slot][0][0][0] + u * UQ + 512) + (warp >> 1) * (S5H / 4);
          s5a = sb[s5li];
          s5c = sb[64 + s5cw] >> s5cs;
          s5d = sb[86 + (warp & 1)];
        } else {
#pragma unroll
          for (int r = 0; r < RPW; ++r) {
            const int ti = warp * RPW + r;
            sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][ti >> 2][u][0] + 512)[(ti & 3) * 32 + lane];
          }
        }
#pragma unroll
        for (int cc = 0; cc < CPS; ++cc) {
          uint32_t b[NGA][8];
#pragma unroll
          for (int tg = 0; tg < NGA; ++tg) {
            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][tg * 8 + g][u * BK + cc * 64 + q * 16]);
            const uint4 v0 = xp[0], v1 = xp[1];
            b[tg][0] = v0.x; b[tg][1] = v0.y; b[tg][2] = v0.z; b[tg][3] = v0.w;
            b[tg][4] = v1.x; b[tg][5] = v1.y; b[tg][6] = v1.z; b[tg][7] = v1.w;
          }
#pragma unroll
          for (int r = 0; r < RPW; ++r) {
            const int ti = warp * RPW + r;
            const uint4 wv = (&sm.wb[slot][ti >> 2][0][0] + u * UQ)[((ti & 3) * 4 + cc) * 32 + lane];
            uint32_t slo = 0, shi = 0, s2 = 0;
            if constexpr (S5) s2 = ((cc == 3 ? s5c : (s5a >> (5 * cc))) & 0x001F001Fu) * 16u + s5d;
            else if constexpr (FAST) s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);
            else make_scales(((cc < 2) ? sv[r].x : sv[r].y) >> ((cc & 1) * 16), false, slo, shi);
            const uint32_t wj[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              uint32_t a[4];
              if constexpr (FAST) dequant_s2(wj[j], s2, a);
              else dequant(wj[j], slo, shi, a);
#pragma unroll
              for (int tg = 0; tg < NGA; ++tg) mma_bf16(acc[r][j % NACC][tg], a, b[tg][2 * j], b[tg][2 * j + 1]);
            }
          }
        }
      }
    };
     
     
     
     
     
     
    auto stage_big = [&](auto ngc, auto spc) {
      constexpr int NGA = decltype(ngc)::value;
      constexpr int AO = (decltype(spc)::value && NGA <= 2 && NG >= 4) ? 2 : 0;
#pragma unroll
      for (int u = 0; u < SU; ++u) {
        uint2 sv[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
          const int ti = warp * RPW + r;
          sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][ti >> 2][u][0] + 512)[(ti & 3) * 32 + lane];
        }
#pragma unroll
        for (int cc = 0; cc < CPS; ++cc) {
          uint32_t a[RPW][4][4];
#pragma unroll
          for (int r = 0; r < RPW; ++r) {
            const int ti = warp * RPW + r;
            const uint4 wv = (&sm.wb[slot][ti >> 2][u][0])[((ti & 3) * 4 + cc) * 32 + lane];
            const uint32_t s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);
            dequant_s2(wv.x, s2, a[r][0]);
            dequant_s2(wv.y, s2, a[r][1]);
            dequant_s2(wv.z, s2, a[r][2]);
            dequant_s2(wv.w, s2, a[r][3]);
          }
#pragma unroll
          for (int tg = 0; tg < NGA; ++tg) {
            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][tg * 8 + g][u * BK + cc * 64 + q * 16]);
            const uint4 v0 = xp[0], v1 = xp[1];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
              mma_bf16(acc[r][0][tg], a[r][0], v0.x, v0.y);
              mma_bf16(acc[r][0][tg + AO], a[r][1], v0.z, v0.w);
              mma_bf16(acc[r][0][tg], a[r][2], v1.x, v1.y);
              mma_bf16(acc[r][0][tg + AO], a[r][3], v1.z, v1.w);
            }
          }
        }
      }
    };
     
     
     
    auto stage_half = [&](auto ngc, auto spc) {
      constexpr int NGA = decltype(ngc)::value;
      constexpr int AO = (decltype(spc)::value && NGA <= 2 && NG >= 4) ? 2 : 0;   
      uint2 sv[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) sv[r] = reinterpret_cast<const uint2*>(&sm.wb[slot][r][0][0] + 512)[warp * 32 + lane];
#pragma unroll
      for (int cc = 0; cc < CPS; ++cc) {
        uint32_t a[2][4][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint4 wv = (&sm.wb[slot][r][0][0])[(warp * 4 + cc) * 32 + lane];
          const uint32_t s2 = make_scale2((cc < 2) ? sv[r].x : sv[r].y, cc & 1);
          dequant_s2(wv.x, s2, a[r][0]);
          dequant_s2(wv.y, s2, a[r][1]);
          dequant_s2(wv.z, s2, a[r][2]);
          dequant_s2(wv.w, s2, a[r][3]);
        }
#pragma unroll
        for (int tg = 0; tg < NGA; ++tg) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint4* xp = reinterpret_cast<const uint4*>(&sm.x[slot][16 * r + tg * 8 + g][cc * 64 + q * 16]);
            const uint4 v0 = xp[0], v1 = xp[1];
            mma_bf16(acc[r][0][tg], a[r][0], v0.x, v0.y);
            mma_bf16(acc[r][0][tg + AO], a[r][1], v0.z, v0.w);
            mma_bf16(acc[r][0][tg], a[r][2], v1.x, v1.y);
            mma_bf16(acc[r][0][tg + AO], a[r][3], v1.z, v1.w);
          }
        }
      }
    };
    auto run_stage = [&](auto spc) {
    bool hdone = false;
    if constexpr (HALF) {
      if (chh) {
        if (ng <= 1) stage_half(std::integral_constant<int, 1>{}, spc);
        else stage_half(std::integral_constant<int, 2>{}, spc);
        hdone = true;
      }
    }
    if (hdone) {
    } else if constexpr (NG == 1) stage(std::integral_constant<int, 1>{});
    else if constexpr (NG == 2) {
      if (ng >= 2) stage(std::integral_constant<int, 2>{});
      else stage(std::integral_constant<int, 1>{});
    } else {
      static_assert(!FAST || NG == 4 || NG == 6 || NG == 8, "big NG");
      if constexpr (FAST) {
        if (ng <= 1) stage_big(std::integral_constant<int, 1>{}, spc);
        else if (ng <= 2) stage_big(std::integral_constant<int, 2>{}, spc);
        else if (ng <= 3) stage_big(std::integral_constant<int, 3>{}, spc);   
        else if (NG == 4 || ng <= 4) stage_big(std::integral_constant<int, (NG < 4 ? NG : 4)>{}, spc);
        else if (NG == 6 || ng <= 6) stage_big(std::integral_constant<int, (NG < 6 ? NG : 6)>{}, spc);
        else stage_big(std::integral_constant<int, NG>{}, spc);
      }
    }
    };
     
    if constexpr (NG >= 4) {
      if constexpr (ACC2F) run_stage(std::true_type{});
      else if (p.fuse_final & 268435456) run_stage(std::true_type{});
      else run_stage(std::false_type{});
    } else {
      run_stage(std::false_type{});
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.empty[slot]);
    if (++slot == NS) { slot = 0; phase ^= 1u; }
    if (++ks == (chh ? (nks >> 1) : nks)) {
      ks = 0;
      ++li;
       
      const float gsc = (FUSED && cph) ? p.gs2[p.e0 + cur.e] : p.gs[p.e0 + cur.e];
      if constexpr (NG >= 4) {
         
        if (ng <= 2) {
#pragma unroll
          for (int r2 = 0; r2 < RPW; ++r2)
#pragma unroll
            for (int tg = 0; tg < 2; ++tg)
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[r2][0][tg][i] += acc[r2][0][tg + 2][i];
        }
      }
#pragma unroll
      for (int rr = 0; rr < RPW; ++rr) {
      int ti = warp * RPW + rr;
      if constexpr (HALF) {
         
        if (chh) {
          if (rr > 0) continue;
          ti = (chh - 1) * 4 + warp;
#pragma unroll
          for (int tg = 0; tg < NG; ++tg)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[0][0][tg][r] += acc[RPW - 1][0][tg][r];
        }
      }
#pragma unroll
      for (int a = 1; a < NACC; ++a)
#pragma unroll
        for (int tg = 0; tg < NG; ++tg)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[rr][0][tg][r] += acc[rr][a][tg][r];
      if (MODE == 1 || (FUSED && !cph)) {
        const int col = (cur.rb * NW + ti) * 8 + g;
        const bool pnf = FUSED && BT <= 8 && p.xss != nullptr;
        if (pnf && !rrdy) { mbar_wait(&sm.rready, 0); rrdy = true; }
#pragma unroll
        for (int tg = 0; tg < NG; ++tg) {
          if (tg < ng) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const int tok = tg * 8 + 2 * q + i;
              if (tok < cur.nt) {
                const float sc = pnf ? gsc * sm.rp[cur.t0 + tok] : gsc;
                const float gt = acc[rr][0][tg][i] * sc, up = acc[rr][0][tg][2 + i] * sc;
                const float v = (FDIV ? __fdividef(gt, 1.f + __expf(-gt)) : gt / (1.f + __expf(-gt))) * up;
                p.inter[(size_t)(cur.t0 + tok) * NOUT + col] = __float2bfloat16_rn(v);
              }
            }
          }
        }
      } else {
        if (KSP && ksh) {
           
          float* pb = p.ypart + (size_t)(citem * NW + ti) * 256;
#pragma unroll
          for (int r = 0; r < 4; ++r) pb[kpart * 128 + r * 32 + lane] = acc[rr][0][0][r];
          __threadfence();
          __syncwarp();
          int old = 0;
          if (lane == 0) old = atomicAdd(p.kcnt + citem * NW + ti, 1);
          old = __shfl_sync(0xffffffffu, old, 0);
          if (old == 0) continue;   
          __threadfence();
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[rr][0][0][r] += __ldcg(pb + (kpart ^ 1) * 128 + r * 32 + lane);
        }
        const int n0 = (cur.rb * NW + ti) * 16 + g, n1 = n0 + 8;
        const float w0 = (1.f + __bfloat162float(p.normw[n0])) * gsc, w1 = (1.f + __bfloat162float(p.normw[n1])) * gsc;
#pragma unroll
        for (int tg = 0; tg < NG; ++tg) {
          if (tg < ng) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const int tok = tg * 8 + 2 * q + i;
              const bool v = tok < cur.nt;
              const float y0 = acc[rr][0][tg][i] * w0, y1 = acc[rr][0][tg][2 + i] * w1;
              if (v) {
                const size_t base = (size_t)(cur.t0 + tok) * NOUT;
                p.y[base + n0] = y0;
                p.y[base + n1] = y1;
              }
              float part = v ? y0 * y0 + y1 * y1 : 0.f;
              part += __shfl_xor_sync(0xffffffffu, part, 4);
              part += __shfl_xor_sync(0xffffffffu, part, 8);
              part += __shfl_xor_sync(0xffffffffu, part, 16);
              if (g == 0 && v) {
                 
                 
                const int tile = cur.rb * NW + ti;
                atomicAdd(p.ss + (size_t)(cur.t0 + tok) * p.norm_shards + (tile & (p.norm_shards - 1)), part);
              }
            }
          }
        }
      }
      }   
      if constexpr (PUB) {
         
         
        if (p.gdone && !(FUSED && cph)) hand_off(cur.e, NW * cur.nt);
      } else if constexpr ((MODE == 1 || FUSED) && DYN) {
         
         
        if (p.gdone && !(FUSED && cph)) {
          if (p.pub1) {
             
             
            asm volatile("bar.sync 1, %0;\n" :: "r"(NCW * 32) : "memory");
            if (warp == 0 && lane == 0) {
              __threadfence();
              atomicAdd(p.gdone + cur.e, NW * cur.nt);
            }
          } else {
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(p.gdone + cur.e, RPW * cur.nt);
          }
        }
      }
    }
  }
}

 
 
 
 
template <int NSUM>
__global__ void finalize_kernel(const float* __restrict__ y, const float* __restrict__ ss,
                                const int* __restrict__ pair_of, const float* __restrict__ topw,
                                __nv_bfloat16* __restrict__ out, int topk) {
  const int t = blockIdx.x;
  const int c4 = blockIdx.y * blockDim.x + threadIdx.x;   
  __shared__ float coef[MAXK];
  __shared__ int pp[MAXK];
  constexpr int GROUP = NSUM < 32 ? NSUM : 32;
  constexpr int GROUPS = 256 / GROUP;
  constexpr int SLOTS = (MAXK + GROUPS - 1) / GROUPS;
  const int rank = threadIdx.x & (GROUP - 1);
  const int group = threadIdx.x / GROUP;
  int pi_norm[SLOTS];
  float tw_norm[SLOTS];
#pragma unroll
  for (int i = 0; i < SLOTS; ++i) {
    const int slot = group + i * GROUPS;
    pi_norm[i] = slot < topk ? __ldcg(pair_of + t * topk + slot) : -1;
    tw_norm[i] = slot < topk ? topw[t * topk + slot] : 0.f;
    if (slot < topk && rank == 0) pp[slot] = pi_norm[i];
  }
  pdl_wait();
  pdl_trigger();  // layer: the unpooler GEMV after us may launch now (it waits for our completion)
  __syncthreads();
#pragma unroll
  for (int i = 0; i < SLOTS; ++i) {
    const int pi = pi_norm[i], slot = group + i * GROUPS;
    float norm = 0.f;
#pragma unroll
    for (int j = 0; j < NSUM; j += GROUP)
      norm += pi >= 0 ? __ldcg(ss + (size_t)pi * NSUM + j + rank) : 0.f;
#pragma unroll
    for (int d = GROUP / 2; d > 0; d >>= 1)
      norm += __shfl_down_sync(0xffffffffu, norm, d, GROUP);
    if (slot < topk && rank == 0)
      coef[slot] = pi >= 0 ? tw_norm[i] * rsqrtf(norm * (1.f / NOUT) + 1e-8f) : 0.f;
  }
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s0 = 0; s0 < topk; s0 += 8) {
    float4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int pi = (s0 + i < topk) ? pp[s0 + i] : -1;
      v[i] = pi >= 0 ? __ldcs(reinterpret_cast<const float4*>(y + (size_t)pi * NOUT) + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (s0 == 0) __syncthreads();   
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float cf = (s0 + i < topk) ? coef[s0 + i] : 0.f;
      a.x += cf * v[i].x; a.y += cf * v[i].y; a.z += cf * v[i].z; a.w += cf * v[i].w;
    }
  }
  __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
  uint2 st;
  st.x = *reinterpret_cast<uint32_t*>(&lo);
  st.y = *reinterpret_cast<uint32_t*>(&hi);
  reinterpret_cast<uint2*>(out + (size_t)t * NOUT)[c4] = st;
}

__global__ void route_kernel(const int* __restrict__ ids, int M, int topk, int lo, int nexp,
                             int* __restrict__ offsets, int* __restrict__ pair_token,
                             int* __restrict__ pair_of, float* __restrict__ ss,
                             int* __restrict__ tok_cnt, int* __restrict__ tok_need,
                             __nv_bfloat16* __restrict__ out, int* __restrict__ qctr, int* __restrict__ kcnt,
                             int* __restrict__ gdone, int norm_shards) {
  extern __shared__ int s_rank[];
   
   
   
  pdl_wait();
  pdl_trigger();
  if (threadIdx.x < 2) qctr[threadIdx.x] = 0;
  if (kcnt) for (int i = threadIdx.x; i < KCNT; i += blockDim.x) kcnt[i] = 0;
  if (gdone) for (int i = threadIdx.x; i < nexp; i += blockDim.x) gdone[i] = 0;
  __shared__ int s_cnt[MAXE];
  __shared__ int s_off[MAXE + 1];
  const int tid = threadIdx.x;
  const int MK = M * topk;
  for (int e = tid; e < nexp; e += blockDim.x) s_cnt[e] = 0;
  __syncthreads();
  for (int i = tid; i < MK; i += blockDim.x) {
    const int e = ids[i] - lo;
    int r = -1;
    if (e >= 0 && e < nexp) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  if (tid < 32) {
    const int per = (nexp + 31) >> 5;
    const int base = tid * per;
    int sum = 0;
    for (int k = 0; k < per; ++k) { const int e = base + k; if (e < nexp) sum += s_cnt[e]; }
    int inc = sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, d); if (tid >= d) inc += v; }
    int run = inc - sum;
    for (int k = 0; k < per; ++k) { const int e = base + k; if (e < nexp) { s_off[e] = run; run += s_cnt[e]; } }
    if (tid == 31) s_off[nexp] = inc;
  }
  __syncthreads();
  for (int e = tid; e <= nexp; e += blockDim.x) offsets[e] = s_off[e];
  for (int i = tid; i < MK; i += blockDim.x) {
    const int r = s_rank[i];
    int pidx = -1;
    if (r >= 0) { pidx = s_off[ids[i] - lo] + r; pair_token[pidx] = i / topk; }
    pair_of[i] = pidx;
  }
  const int P = s_off[nexp];
  for (int i = tid; i < P * norm_shards; i += blockDim.x) ss[i] = 0.f;
   
}

static int g_sms = 0;
static int g_pdl = 1;
static const float* g_xss = nullptr;  // cu-layer-epi-018: set by experts_pnf for one experts() call
static float g_xeps = 0.f;
static int g_xst = 1;

template <typename... KArgs, typename... Args>
static void launch(void (*kern)(KArgs...), dim3 grid, int block, size_t smem, cudaStream_t st, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (pdl && g_pdl) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...));
}

template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F = false, bool FDIV = false>
struct Launcher {
  static int occ;
  static void init() {
    if (occ) return;
    auto k = gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV>;
    const int sz = (int)sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);
    int o = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, (NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, sz);
    occ = o > 0 ? o : 1;
  }
  static void run(const GemmParams& p, int gm, cudaStream_t st) {
    init();
    const int per = (gm > 0 && gm < occ) ? gm : occ;
    launch(gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV>, g_sms * per, (NW / RPW + 1 + PubW<MODE, DYN, BT>::v) * 32, sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>), st, true, p);
  }
  static std::string info() {
    init();
    cudaFuncAttributes a;
    cudaFuncGetAttributes(&a, gemm_kernel<MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV>);
    char buf[256];
    snprintf(buf, sizeof(buf), "mode %d nw %d rpw %d bt %d ns %d su %d dyn %d: regs %d local %d smem %d occ %d\n", MODE, NW, RPW, BT, NS, SU, (int)DYN,
             a.numRegs, (int)a.localSizeBytes, (int)sizeof(SmemT<NW, BT, NS, SU, (MODE == 3 ? 1 : 0)>), occ);
    return std::string(buf);
  }
};
template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F, bool FDIV> int Launcher<MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV>::occ = 0;

 
#define MK_CFGS(X, MODE)       \
  X(MODE, 1, 8, 2, 16, 2, 1)   \
  X(MODE, 15, 4, 1, 8, 2, 4)   \
  X(MODE, 34, 8, 2, 32, 2, 1)
#define MK_CFGS_S(X, MODE)     \
  X(MODE, 1, 8, 2, 16, 2, 1)   \
  X(MODE, 15, 4, 1, 8, 2, 4)

#define MK_CASE_RUN(MODE, IDX, NW, RPW, BT, NS, SU) case IDX: Launcher<MODE, NW, RPW, BT, NS, SU, true, true>::run(p, gm, st); break;
#define MK_CASE_INFO(MODE, IDX, NW, RPW, BT, NS, SU) s += Launcher<MODE, NW, RPW, BT, NS, SU, true, true>::info();
#define MK_CASE_RUN_S(MODE, IDX, NW, RPW, BT, NS, SU) case IDX: Launcher<MODE, NW, RPW, BT, NS, SU, true, false>::run(p, gm, st); break;
#define MK_CASE_INFO_S(MODE, IDX, NW, RPW, BT, NS, SU) s += Launcher<MODE, NW, RPW, BT, NS, SU, true, false>::info();

static void dispatch(int mode, int cfg, const GemmParams& p, int gm, cudaStream_t st) {
  TORCH_CHECK(!p.xss || (mode == 3 && cfg == 15 && p.fastsf && p.M <= PNF_MAXM && p.M * p.topk <= PNF_MAXP),
              "the pooler-side pre-expert norm needs the fused bs 2-64 kernel");
  if (!p.fastsf) {   
    if (mode == 1) Launcher<1, 4, 1, 8, 4, 1, false, false>::run(p, gm, st);
    else Launcher<2, 4, 1, 8, 4, 1, false, false>::run(p, gm, st);
    return;
  }
  if (mode == 3) {   
    if (cfg == 44) Launcher<3, 8, 2, 32, 2, 1, true, true, true>::run(p, gm, st);
    else if (cfg == 50) Launcher<3, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);   
    else if (cfg == 51) Launcher<3, 16, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);   
    else if (cfg == 46) Launcher<3, 16, 2, 32, 2, 1, true, true, true>::run(p, gm, st);   
    else if (p.fastsf == 2) Launcher<3, 4, 1, 8, 2, 4, 2, true>::run(p, gm, st);  // P35: 5-bit scale units
    else Launcher<3, 4, 1, 8, 2, 4, true, true>::run(p, gm, st);
    return;
  }
  if (p.dyn && cfg == 50) {   
    if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);
    else Launcher<2, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);
  } else if (p.dyn && cfg == 44) {   
    if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, true, true, true>::run(p, gm, st);
    else Launcher<2, 8, 2, 32, 2, 1, true, true, true>::run(p, gm, st);
  } else if (p.dyn && cfg == 52) {   
    Launcher<1, 16, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);
  } else if (p.dyn && cfg == 47) {   
    Launcher<1, 16, 2, 32, 2, 1, true, true, true>::run(p, gm, st);
  } else if (p.dyn) {
    if (mode == 1) {
      switch (cfg) { MK_CFGS(MK_CASE_RUN, 1) default: TORCH_CHECK(false, "bad cfg"); }
    } else {
      switch (cfg) { MK_CFGS(MK_CASE_RUN, 2) default: TORCH_CHECK(false, "bad cfg"); }
    }
  } else {
    if (mode == 1) {
      switch (cfg) { MK_CFGS_S(MK_CASE_RUN_S, 1) default: TORCH_CHECK(false, "bad cfg"); }
    } else {
      switch (cfg) { MK_CFGS_S(MK_CASE_RUN_S, 2) default: TORCH_CHECK(false, "bad cfg"); }
    }
  }
}

static std::string info_all() {
  std::string s;
  MK_CFGS(MK_CASE_INFO, 1)
  MK_CFGS_S(MK_CASE_INFO_S, 1)
  MK_CFGS(MK_CASE_INFO, 2)
  s += Launcher<3, 4, 1, 8, 2, 4, true, true>::info();
  s += "s5 " + Launcher<3, 4, 1, 8, 2, 4, 2, true>::info();
  MK_CFGS_S(MK_CASE_INFO_S, 2)
  s += "cfg44 " + Launcher<1, 8, 2, 32, 2, 1, true, true, true>::info();
  s += "cfg44 " + Launcher<2, 8, 2, 32, 2, 1, true, true, true>::info();
  s += "fused44 " + Launcher<3, 8, 2, 32, 2, 1, true, true, true>::info();
  s += "fused46 " + Launcher<3, 16, 2, 32, 2, 1, true, true, true>::info();
  s += "cfg47 " + Launcher<1, 16, 2, 32, 2, 1, true, true, true>::info();
  s += "cfg50 " + Launcher<1, 8, 2, 32, 2, 1, true, true, true, true>::info();
  s += "cfg50 " + Launcher<2, 8, 2, 32, 2, 1, true, true, true, true>::info();
  s += "fused50 " + Launcher<3, 8, 2, 32, 2, 1, true, true, true, true>::info();
  s += "fused51 " + Launcher<3, 16, 2, 32, 2, 1, true, true, true, true>::info();
  s += "cfg52 " + Launcher<1, 16, 2, 32, 2, 1, true, true, true, true>::info();
  return s;
}

}   

std::string init_all() {
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&mk::g_sms, cudaDevAttrMultiProcessorCount, dev);
  cudaFuncSetAttribute(mk::route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);
  return mk::info_all();
}

torch::Tensor forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,
                      torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,
                      torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,
                      int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,
                      int64_t fastsf, int64_t fuse) {
  const int M = (int)x.size(0);
  const int topk = (int)ids.size(1);
  const int MK = M * topk;
  TORCH_CHECK(nexp >= 1 && nexp <= mk::MAXE, "local_count out of range");
  TORCH_CHECK(topk <= mk::MAXK, "top_k too large");
  TORCH_CHECK(MK * 4 <= 160 * 1024, "too many tokens for route kernel");
  auto st = at::cuda::getCurrentCUDAStream();
   
  const int ksplit = (M == 1 && (fuse & 8)) ? 1 : 0;
   
  const int ovl = (M > 1 && (fuse & 2) && (fuse & 128)) ? 1 : 0;
  auto ibuf = torch::empty({nexp + 1 + 2 * (int64_t)MK + 2 * (int64_t)M + 2 + (ksplit ? mk::KCNT : 0) + (ovl ? nexp : 0)}, x.options().dtype(torch::kInt32));
  int* offsets = ibuf.data_ptr<int>();
  int* pair_token = offsets + nexp + 1;
  int* pair_of = pair_token + MK;
  int* tok_cnt = pair_of + MK;
  int* tok_need = tok_cnt + M;
  int* qctr = tok_need + M;
  int* kcnt = ksplit ? qctr + 2 : nullptr;
  int* gdone = ovl ? qctr + 2 + (ksplit ? mk::KCNT : 0) : nullptr;
  auto ypart = torch::empty({(int64_t)(ksplit ? mk::KCNT * 256 : 1)}, x.options().dtype(torch::kFloat32));
  auto inter = torch::empty({(int64_t)MK, mk::NOUT}, x.options());
  auto y = torch::empty({(int64_t)MK, mk::NOUT}, x.options().dtype(torch::kFloat32));
  auto ss = torch::empty({(int64_t)MK}, x.options().dtype(torch::kFloat32));
  auto out = torch::empty({M, mk::NOUT}, x.options());
  __nv_bfloat16* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

  mk::g_pdl = fuse >= 0 ? 1 : 0;   
  mk::launch(mk::route_kernel, 1, 1024, MK * sizeof(int), st, false, ids.data_ptr<int>(), M, topk, (int)e0, (int)nexp,
             offsets, pair_token, pair_of, ss.data_ptr<float>(), tok_cnt, tok_need, outp, qctr, kcnt, gdone, 1);
  mk::GemmParams p1;
  memset(&p1, 0, sizeof(p1));
  p1.norm_shards = 1;
  p1.wq = reinterpret_cast<const uint4*>(w13q.data_ptr());
  p1.wsf = reinterpret_cast<const uint2*>(w13sf.data_ptr());
  p1.gs = gs13.data_ptr<float>();
  p1.act = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p1.offsets = offsets;
  p1.pair_token = pair_token;
  p1.pair_of = pair_of;
  p1.topw = topw.data_ptr<float>();
  p1.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p1.RT = 2 * mk::NOUT / 16;
  p1.nexp = (int)nexp; p1.e0 = (int)e0; p1.topk = topk; p1.fastsf = (int)fastsf; p1.fuse_final = (int)(fuse & (8192 | 262144 | 524288 | 1048576 | 8388608 | 16777216 | 268435456));
  p1.dyn = (fuse & 2) ? 1 : 0; p1.qctr = qctr;
  p1.ids = ids.data_ptr<int>(); p1.M = M; p1.sorted = (fuse & 4) ? 1 : 0; p1.l2h = (fuse & 64) ? 1 : 0;
  p1.gdone = gdone; p1.rt1 = p1.RT; p1.pub1 = (fuse & 2048) ? 1 : 0;
   
  const bool nw16 = (cfg1 == 46 || cfg1 == 51) && (cfg2 == 46 || cfg2 == 51);   
  if (cfg1 == 46) cfg1 = 44;
  if (cfg1 == 51) cfg1 = 50;
  if (cfg2 == 46) cfg2 = 44;
  if (cfg2 == 51) cfg2 = 50;
   
  const bool fused15 = ovl && (fuse & 16384) && fastsf && cfg1 == 15 && cfg2 == 15 && !(fuse & 4) && !(fuse & 64);
   
   
  const bool fused44 = ovl && (fuse & 536870912) && fastsf && ((cfg1 == 44 && cfg2 == 44) || (cfg1 == 50 && cfg2 == 50)) && (fuse & 4) && nexp <= 64;
  const bool fused = fused15 || fused44;
  TORCH_CHECK(fastsf != 2 || fused15, "5-bit scale units are read only by the fused bs 2-64 kernel");
   
   
  if (!fused) p1.gdone = nullptr;
  if (!fused) mk::dispatch(1, (int)cfg1, p1, (int)gm1, st);

  mk::GemmParams p2 = p1;
  p2.wq = reinterpret_cast<const uint4*>(w2q.data_ptr());
  p2.wsf = reinterpret_cast<const uint2*>(w2sf.data_ptr());
  p2.gs = gs2.data_ptr<float>();
  p2.act = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  p2.inter = nullptr;
  p2.y = y.data_ptr<float>();
  p2.ss = ss.data_ptr<float>();
  p2.tok_cnt = tok_cnt;
  p2.tok_need = tok_need;
  p2.out = outp;
  p2.normw = reinterpret_cast<const __nv_bfloat16*>(normw.data_ptr());
  p2.RT = mk::NOUT / 16;
  p2.ksplit = ksplit; p2.ypart = ypart.data_ptr<float>(); p2.kcnt = kcnt;
  if (fused) {
    mk::GemmParams p3 = p1;   
    p3.wq2 = p2.wq; p3.gs2 = p2.gs; p3.RT2 = p2.RT;
    p3.y = p2.y; p3.ss = p2.ss; p3.normw = p2.normw; p3.out = p2.out;
    mk::dispatch(3, fused44 ? (nw16 ? (cfg1 == 50 ? 51 : 46) : (int)cfg1) : 15, p3, (int)gm1, st);
  } else {
    mk::dispatch(2, (int)cfg2, p2, (int)gm2, st);
  }
  mk::launch(mk::finalize_kernel<1>, dim3(M, mk::NOUT / 1024), 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
             (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);
  return out;
}

 
 
// experts() then runs the two GEMMs and finalize on the buffers route() filled. The caller
 
 
void route(torch::Tensor ids, torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,
           int64_t e0, int64_t nexp, int64_t fuse) {
  const int M = (int)ids.size(0);
  const int topk = (int)ids.size(1);
  const int MK = M * topk;
  TORCH_CHECK(nexp >= 1 && nexp <= mk::MAXE, "local_count out of range");
  TORCH_CHECK(topk <= mk::MAXK, "top_k too large");
  TORCH_CHECK(MK * 4 <= 160 * 1024, "too many tokens for route kernel");
   
  const int ksplit = (M == 1 && (fuse & 8)) ? 1 : 0;
  const int ovl = (M > 1 && (fuse & 2) && (fuse & 128)) ? 1 : 0;
  const int nsh = (fuse >= 0 && (fuse & 33554432)) ? 16 : 1;   
  TORCH_CHECK(ibuf.numel() >= nexp + 1 + 2 * (int64_t)MK + 2 * (int64_t)M + 2 + (ksplit ? mk::KCNT : 0) + (ovl ? nexp : 0)
              && ss.numel() >= (int64_t)MK * nsh, "route buffers");
  auto st = at::cuda::getCurrentCUDAStream();
  int* offsets = ibuf.data_ptr<int>();
  int* pair_token = offsets + nexp + 1;
  int* pair_of = pair_token + MK;
  int* tok_cnt = pair_of + MK;
  int* tok_need = tok_cnt + M;
  int* qctr = tok_need + M;
  int* kcnt = ksplit ? qctr + 2 : nullptr;
  int* gdone = ovl ? qctr + 2 + (ksplit ? mk::KCNT : 0) : nullptr;
  mk::g_pdl = 1;
  mk::launch(mk::route_kernel, 1, 1024, MK * sizeof(int), st, true, ids.data_ptr<int>(), M, topk, (int)e0, (int)nexp,
             offsets, pair_token, pair_of, ss.data_ptr<float>(), tok_cnt, tok_need,
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), qctr, kcnt, gdone, nsh);
}

void experts(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,
             torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,
             torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,
             torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,
             int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,
             int64_t fastsf, int64_t fuse) {
  const int M = (int)x.size(0);
  const int topk = (int)ids.size(1);
  const int MK = M * topk;
  auto st = at::cuda::getCurrentCUDAStream();
  int* offsets = ibuf.data_ptr<int>();
  int* pair_token = offsets + nexp + 1;
  int* pair_of = pair_token + MK;
  int* tok_cnt = pair_of + MK;
  int* tok_need = tok_cnt + M;
  int* qctr = tok_need + M;
  const int ksplit = (M == 1 && (fuse & 8)) ? 1 : 0;
  const int ovl = (M > 1 && (fuse & 2) && (fuse & 128)) ? 1 : 0;
  int* kcnt = ksplit ? qctr + 2 : nullptr;
  int* gdone = ovl ? qctr + 2 + (ksplit ? mk::KCNT : 0) : nullptr;
  auto ypart = torch::empty({(int64_t)(ksplit ? mk::KCNT * 256 : 1)}, x.options().dtype(torch::kFloat32));
  auto inter = torch::empty({(int64_t)MK, mk::NOUT}, x.options());
  auto y = torch::empty({(int64_t)MK, mk::NOUT}, x.options().dtype(torch::kFloat32));
  __nv_bfloat16* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  mk::g_pdl = fuse >= 0 ? 1 : 0;
  const int nsh = (fuse >= 0 && (fuse & 33554432)) ? 16 : 1;   
  TORCH_CHECK(ss.numel() >= (int64_t)MK * nsh, "ss buffer");
  mk::GemmParams p1;
  memset(&p1, 0, sizeof(p1));
  p1.xss = mk::g_xss; p1.xeps = mk::g_xeps; p1.xst = mk::g_xst;   
  p1.norm_shards = nsh;
  p1.wq = reinterpret_cast<const uint4*>(w13q.data_ptr());
  p1.wsf = reinterpret_cast<const uint2*>(w13sf.data_ptr());
  p1.gs = gs13.data_ptr<float>();
  p1.act = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p1.offsets = offsets;
  p1.pair_token = pair_token;
  p1.pair_of = pair_of;
  p1.topw = topw.data_ptr<float>();
  p1.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p1.RT = 2 * mk::NOUT / 16;
  p1.nexp = (int)nexp; p1.e0 = (int)e0; p1.topk = topk; p1.fastsf = (int)fastsf; p1.fuse_final = (int)(fuse & (8192 | 262144 | 524288 | 1048576 | 8388608 | 16777216 | 268435456));
  p1.dyn = (fuse & 2) ? 1 : 0; p1.qctr = qctr;
  p1.ids = ids.data_ptr<int>(); p1.M = M; p1.sorted = (fuse & 4) ? 1 : 0; p1.l2h = (fuse & 64) ? 1 : 0;
  p1.gdone = gdone; p1.rt1 = p1.RT; p1.pub1 = (fuse & 2048) ? 1 : 0;
   
  const bool nw16 = (cfg1 == 46 || cfg1 == 51) && (cfg2 == 46 || cfg2 == 51);   
  if (cfg1 == 46) cfg1 = 44;
  if (cfg1 == 51) cfg1 = 50;
  if (cfg2 == 46) cfg2 = 44;
  if (cfg2 == 51) cfg2 = 50;
   
  const bool fused15 = ovl && (fuse & 16384) && fastsf && cfg1 == 15 && cfg2 == 15 && !(fuse & 4) && !(fuse & 64);
   
   
  const bool fused44 = ovl && (fuse & 536870912) && fastsf && ((cfg1 == 44 && cfg2 == 44) || (cfg1 == 50 && cfg2 == 50)) && (fuse & 4) && nexp <= 64;
  const bool fused = fused15 || fused44;
  TORCH_CHECK(fastsf != 2 || fused15, "5-bit scale units are read only by the fused bs 2-64 kernel");
   
   
  if (!fused) p1.gdone = nullptr;
  if (!fused) mk::dispatch(1, (int)cfg1, p1, (int)gm1, st);
  mk::GemmParams p2 = p1;
  p2.wq = reinterpret_cast<const uint4*>(w2q.data_ptr());
  p2.wsf = reinterpret_cast<const uint2*>(w2sf.data_ptr());
  p2.gs = gs2.data_ptr<float>();
  p2.act = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  p2.inter = nullptr;
  p2.y = y.data_ptr<float>();
  p2.ss = ss.data_ptr<float>();
  p2.tok_cnt = tok_cnt;
  p2.tok_need = tok_need;
  p2.out = outp;
  p2.normw = reinterpret_cast<const __nv_bfloat16*>(normw.data_ptr());
  p2.RT = mk::NOUT / 16;
  p2.ksplit = ksplit; p2.ypart = ypart.data_ptr<float>(); p2.kcnt = kcnt;
  if (fused) {
    mk::GemmParams p3 = p1;   
    p3.wq2 = p2.wq; p3.gs2 = p2.gs; p3.RT2 = p2.RT;
    p3.y = p2.y; p3.ss = p2.ss; p3.normw = p2.normw; p3.out = p2.out;
    mk::dispatch(3, fused44 ? (nw16 ? (cfg1 == 50 ? 51 : 46) : (int)cfg1) : 15, p3, (int)gm1, st);   
  } else {
    mk::dispatch(2, (int)cfg2, p2, (int)gm2, st);
  }
  if (nsh == 16)
    mk::launch(mk::finalize_kernel<16>, dim3(M, mk::NOUT / 1024), 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);
  else
    mk::launch(mk::finalize_kernel<1>, dim3(M, mk::NOUT / 1024), 256, 0, st, true, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
               (const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);
}

// cu-layer-epi-018: experts() with x = the pooler's p * (1 + w) and xss [M] = each token's sum of p^2
void experts_pnf(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,
                 torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,
                 torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,
                 int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,
                 int64_t fastsf, int64_t fuse, torch::Tensor xss, double eps, int64_t xst) {
  TORCH_CHECK(xss.scalar_type() == torch::kFloat32 && xst >= 1 && xss.numel() >= (x.size(0) - 1) * xst + 1, "xss");
  mk::g_xss = xss.data_ptr<float>();
  mk::g_xeps = (float)eps;
  mk::g_xst = (int)xst;
  try {
    experts(x, ids, topw, w13q, w13sf, gs13, w2q, w2sf, gs2, normw, ibuf, ss, out, e0, nexp, cfg1, cfg2, gm1, gm2,
            fastsf, fuse);
  } catch (...) {
    mk::g_xss = nullptr;
    throw;
  }
  mk::g_xss = nullptr;
}
"""
MOE_CPP_SRC ='''
#include <torch/extension.h>
std::string init_all();
torch::Tensor forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,
                      torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,
                      torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,
                      int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,
                      int64_t fastsf, int64_t fuse);
void route(torch::Tensor ids, torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,
           int64_t e0, int64_t nexp, int64_t fuse);
void experts(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,
             torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,
             torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,
             torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,
             int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,
             int64_t fastsf, int64_t fuse);
void experts_pnf(torch::Tensor x, torch::Tensor ids, torch::Tensor topw,
                 torch::Tensor w13q, torch::Tensor w13sf, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor w2sf, torch::Tensor gs2, torch::Tensor normw,
                 torch::Tensor ibuf, torch::Tensor ss, torch::Tensor out,
                 int64_t e0, int64_t nexp, int64_t cfg1, int64_t cfg2, int64_t gm1, int64_t gm2,
                 int64_t fastsf, int64_t fuse, torch::Tensor xss, double eps, int64_t xst);
'''
_POS ={(0 ,0 ):(6 ,7 ,8 ,15 ),(0 ,1 ):(22 ,23 ,24 ,31 ),(1 ,0 ):(28 ,29 ,30 ,5 ),(1 ,1 ):(12 ,13 ,14 ,21 ),(0 ,2 ):(25 ,26 ,27 ,2 ),(0 ,3 ):(9 ,10 ,11 ,18 ),(1 ,2 ):(4 ,0 ,1 ,3 ),(1 ,3 ):(20 ,16 ,17 ,19 )}
def _repack (wq :torch .Tensor ,sf :torch .Tensor ,gate_up :bool ):
  "wq uint8 [E, N, K/2], sf e4m3 [E, N, K/16] -> uint8 units [E, N/64, K/256, 9216]: per\n    64-row group and 256-k slice, 8 KB of codes laid out as each lane's mma A fragments\n    ([tile][chunk][lane][4 words]) then 1 KB of its E4M3 scales ([tile][lane][8]). Pure\n    re-layout of the NVFP4 data."
  E ,N ,KH =wq .shape 
  K =KH *2 
  RT ,RG =N //16 ,N //64 
  dev =wq .device 
  if gate_up :
    half =N //2 
    rt =torch .arange (N //16 ,device =dev ).view (-1 ,1 )
    g =torch .arange (8 ,device =dev ).view (1 ,-1 )
    rows =torch .cat ([8 *rt +g ,half +8 *rt +g ],dim =1 ).reshape (-1 )
  else :
    rows =None 
  units =[]
  for e in range (E ):
    w =wq [e ]if rows is None else wq [e ][rows ]
    s =sf [e ]if rows is None else sf [e ][rows ]
    w =w .to (torch .int32 )
    codes =torch .stack ((w &15 ,w >>4 ),dim =-1 ).reshape (N ,K )
    C =codes .view (RT ,2 ,8 ,K //64 ,4 ,4 ,4 )
    W =torch .zeros ((RT ,8 ,K //64 ,4 ,4 ),dtype =torch .int64 ,device =dev )
    for (h ,l ),pos in _POS .items ():
      cv =C [:,h ,:,:,:,:,l ].to (torch .int64 )
      for b in range (4 ):
        W |=((cv >>b )&1 )<<pos [b ]
    W =W .permute (0 ,2 ,1 ,3 ,4 )
    W =torch .where (W >=2 **31 ,W -2 **32 ,W ).to (torch .int32 ).contiguous ()
    Wv =W .view (RG ,4 ,K //256 ,4 ,32 ,4 ).permute (0 ,2 ,1 ,3 ,4 ,5 ).contiguous ()
    Wv =Wv .view (torch .uint8 ).reshape (RG ,K //256 ,8192 )
    sb =s .view (torch .uint8 ).view (RT ,2 ,8 ,K //256 ,4 ,4 )
    S =sb .permute (0 ,3 ,2 ,5 ,4 ,1 ).contiguous ()
    Sv =S .view (RG ,4 ,K //256 ,32 ,8 ).permute (0 ,2 ,1 ,3 ,4 ).reshape (RG ,K //256 ,1024 )
    units .append (torch .cat ([Wv ,Sv ],dim =-1 ).contiguous ())
  return torch .stack (units )
U5B ,S5H ,UNIT_B =8896 ,352 ,9216 
MOE_S5 =True 
def _repack5 (units :torch .Tensor ):
  "9216 B units [E, RG, KST, 9216] -> 8896 B units (the fused kernel's 5-bit scale layout, see\n    U5B in MOE_CUDA_SRC) and, per expert, whether every scale fits 5 bits above its 16-row tile's\n    minimum (lossless). Experts that don't fit get clamped offsets and must not be used."
  E =units .shape [0 ]
  out =torch .empty ((*units .shape [:-1 ],U5B ),dtype =torch .uint8 ,device =units .device )
  ok =[]
  for e in range (E ):
    u =units [e ].reshape (-1 ,UNIT_B )
    n =u .shape [0 ]
    sc =u [:,8192 :].reshape (n ,2 ,2 ,32 ,4 ,2 ).to (torch .int32 )
    base =sc .amin (dim =(3 ,4 ,5 ))
    off =sc -base [:,:,:,None ,None ,None ]
    ok .append (bool ((off <=31 ).all ()))
    off =off .clamp (0 ,31 ).reshape (n ,2 ,64 ,4 ,2 )
    pair =off [...,0 ]|(off [...,1 ]<<16 )
    A =pair [...,0 ]|(pair [...,1 ]<<5 )|(pair [...,2 ]<<10 )
    p3 =torch .nn .functional .pad (pair [...,3 ],(0 ,2 )).view (n ,2 ,22 ,3 )
    C =p3 [...,0 ]|(p3 [...,1 ]<<5 )|(p3 [...,2 ]<<10 )
    ad =(0x77807780 +base .to (torch .int64 )*0x00100010 )&0xFFFFFFFF 
    ad =torch .where (ad >=2 **31 ,ad -2 **32 ,ad ).to (torch .int32 )
    sec =torch .cat ([A ,C ,ad ],dim =-1 ).contiguous ()
    o =out [e ].view (n ,U5B )
    o [:,:8192 ]=u [:,:8192 ]
    o [:,8192 :]=sec .view (torch .uint8 ).reshape (n ,2 *S5H )
  return out ,ok 
def _build ():
  return load_inline (name ="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot",cpp_sources =MOE_CPP_SRC ,cuda_sources =MOE_CUDA_SRC ,functions =["init_all","forward","route","experts","experts_pnf"],extra_cuda_cflags =["-O3","-std=c++20"],verbose =False ,)
def _all_normal (sf :torch .Tensor )->bool :
  "True when every E4M3 scale has a nonzero exponent field and is not NaN, so the\n    kernel's shift-and-add E4M3 -> BF16 conversion is exact."
  b =sf .view (torch .uint8 )
  e =(b >>3 )&0xF 
  return bool (((e !=0 )&((b &0x7F )!=0x7F )&((b &0x80 )==0 )).all ())
MOE_LANE_MAX_TOKENS =1 <<30 
def _moe_pick_lane (bs :int ):
  dyn =(2 |(128 if bs <=64 else 0 ))if bs >1 else 8 
  if bs <=64 :
    return 15 ,15 ,0 ,0 ,dyn |((16384 |8192 |262144 |524288 )if bs >1 else 0 )
  return 34 ,34 ,0 ,0 ,dyn |4 |64 |2048 
def _moe_lane_pick (tokens ):
  return _moe_pick_lane (tokens )
MOE_NSH16 =1 <<25 
MOE_HALF1 ,MOE_HALFALL =1 <<23 ,1 <<24 
MOE_DHALF =MOE_HALF1 
MOE_ACC2 =1 <<28 
MOE_ACC2_ON =1 
MOE_ACC2F_CFG =True 
MOE_FUSE44 =1 <<29 
MOE_FUSE44_ON =True 
MOE_NW16_MIN =128 
MU_VSEP_FULL =1 
def _moe_layer_pick (tokens ,full_layer =False ):
  c1 ,c2 ,g1 ,g2 ,fuse =_moe_lane_pick (tokens )
  if tokens >64 :
    fuse |=MOE_DHALF 
    if MOE_ACC2_ON :
      fuse |=MOE_ACC2 
      if MOE_ACC2F_CFG :
        c1 ,c2 =(44 if c1 ==34 else c1 ),(44 if c2 ==34 else c2 )
    if MOE_FUSE44_ON and not (MU_VSEP_FULL and full_layer )and c1 ==44 and c2 ==44 and LOCAL_EXPERTS <=64 :
      fuse |=128 |MOE_FUSE44 
      if tokens >MOE_NW16_MIN :
        c1 =c2 =46 
    if full_layer and tokens >MOE_NW16_MIN and c1 ==44 and c2 ==44 :
      c1 =47 
  return c1 ,c2 ,g1 ,g2 ,(fuse |MOE_NSH16 )if tokens >1 else fuse 
def _experts_lane (x ,topk_weights ,local_ids ,state ):
  c1 ,c2 ,g1 ,g2 ,fuse =_moe_lane_pick (x .shape [0 ])
  m =state ["moe"]
  return m ["mod"].forward (x ,local_ids ,topk_weights ,m ["w13q"],m ["w13q"],m ["gs13"],m ["w2q"],m ["w2q"],m ["gs2"],m ["normw"],0 ,LOCAL_EXPERTS ,c1 ,c2 ,g1 ,g2 ,m ["fast"],fuse )
LOG2E =1.4426950408889634 
_ATTN_MODS ={}
_ATTN_DEBUG =False 
ATTN_CL_ALL =0 
ATTN_WMERGE_SLIDING =1 
ATTN_WMERGE_FULL =0 
ATTN_VH_SLIDING =0 
ATTN_VH_FULL =1 
ATTN_PUSH =1 
ATTN_KH1 =1 
_KH1_ALL =False 
ATTN_SLC =8 
ATTN_SLC_STAGES =2 
ATTN_SLC_KH1 =None 
ATTN_SLC_KH1_CTAS =256 
ATTN_SLC_MAX =32 
ATTN_DSW_SLIDING =1 
ATTN_DSW_FULL_MAX =1 <<30 
ATTN_DSW_FORCE =None 
ATTN_DSW_E2BS =0 
ATTN_PV16_SLIDING =1 
ATTN_PV16_FULL =1 
ATTN_PV16_FORCE =None 
ATTN_SMEM_PAD_CAP1 =122880 
ATTN_SMEM_PAD_CAP2 =81920 
ATTN_WMERGE_FULL_DSW =1 
ATTN_SMEM_PAD_FORCE =None 
def _attn_smem_pad (ctas ,dev ):
  if ATTN_SMEM_PAD_FORCE is not None :
    return int (ATTN_SMEM_PAD_FORCE )
  sms =torch .cuda .get_device_properties (dev ).multi_processor_count 
  return ATTN_SMEM_PAD_CAP1 if ctas <=sms else ATTN_SMEM_PAD_CAP2 
ATTN_WMERGE_FULL_FORCE =None 
def _attn_dsw (cfg ,batch ,kb ):
  if ATTN_DSW_FORCE is not None :
    return int (ATTN_DSW_FORCE )
  if cfg ["window"]:
    return int (ATTN_DSW_SLIDING )
  return int (batch *kb <=ATTN_DSW_FULL_MAX )
def _attn_cuda_kernel (defs ,name ="attn_decode"):
  raise RuntimeError (f"{name}: the attention lane's own CUDA source is not carried; attn_decode comes from _CP78D_SRC " "(CP78D_ON) and every verify launch from _CP78_CUDA_SRC (cp78 params)")
@triton .jit 
def _merge_rows (part_o ,part_m ,part_l ,qkv ,out ,v_scale_p ,qkv_stride ,eps ,b ,kb ,r ,sg ,NSPLIT :tl .constexpr ,NSP :tl .constexpr ,R :tl .constexpr ,SC :tl .constexpr ,L :tl .constexpr ,HQ :tl .constexpr ,HKV :tl .constexpr ,SCALED :tl .constexpr ):
  "Merge the splits of rows r ([R] row indices inside the pair's M rows), gated norm, store."
  M :tl .constexpr =16 *L 
  KB :tl .constexpr =HKV //2 
  bk =b *KB +kb 
  ss =tl .arange (0 ,NSP )
  sv =ss <NSPLIT 
  idx =(bk *NSPLIT +ss )[:,None ]*M +r [None ,:]
  d =tl .arange (0 ,64 )
  if NSP <=SC :
    m =tl .load (part_m +idx ,mask =sv [:,None ],other =float ("-inf"),cache_modifier =".cg")
    lp =tl .load (part_l +idx ,mask =sv [:,None ],other =0.0 ,cache_modifier =".cg")
    o =tl .load (part_o +idx [:,:,None ]*64 +d [None ,None ,:],mask =sv [:,None ,None ],other =0.0 ,cache_modifier =".cg")
    mx =tl .max (m ,0 )
    w =tl .exp2 (m -mx [None ,:])
    lt =tl .sum (w *lp ,0 )
    a =tl .sum (o *w [:,:,None ],0 )
  else :
    m =tl .load (part_m +idx ,mask =sv [:,None ],other =float ("-inf"),cache_modifier =".cg")
    mx =tl .max (m ,0 )
    lt =tl .sum (tl .exp2 (m -mx [None ,:])*tl .load (part_l +idx ,mask =sv [:,None ],other =0.0 ,cache_modifier =".cg"),0 )
    a =tl .zeros ([R ,64 ],tl .float32 )
    for s0 in tl .static_range (0 ,NSP ,SC ):
      si =s0 +tl .arange (0 ,SC )
      svc =si <NSPLIT 
      ic =(bk *NSPLIT +si )[:,None ]*M +r [None ,:]
      w =tl .exp2 (tl .load (part_m +ic ,mask =svc [:,None ],other =float ("-inf"),cache_modifier =".cg")-mx [None ,:])
      o =tl .load (part_o +ic [:,:,None ]*64 +d [None ,None ,:],mask =svc [:,None ,None ],other =0.0 ,cache_modifier =".cg")
      a +=tl .sum (o *w [:,:,None ],0 )
  a =a /lt [:,None ]
  if SCALED :
    a =a *tl .load (v_scale_p )
  a =a *tl .rsqrt (tl .sum (a *a ,1 )/64.0 +eps )[:,None ]
  hh =r //L 
  j =r %L 
  tok =(b *L +j ).to (tl .int64 )
  head =kb *16 +hh 
  col =head [:,None ]*64 +d [None ,:]
  y =a *sg 
  tl .store (out +tok [:,None ]*(HQ *64 )+col ,y .to (tl .bfloat16 ))
@triton .jit 
def _attn_triton (qkv ,k_cache ,v_cache ,page_table ,seq_lens ,cache_loc ,k_scale_p ,v_scale_p ,part_o ,part_m ,part_l ,qkv_stride ,pt_stride ,row_stride ,score_scale ,theta ,eps ,NSPLIT :tl .constexpr ,L :tl .constexpr ,HQ :tl .constexpr ,HKV :tl .constexpr ,PAGE :tl .constexpr ,WINDOW :tl .constexpr ,ROPE :tl .constexpr ,SCALED :tl .constexpr ,BLOCK_N :tl .constexpr ,NB :tl .constexpr ,STAGES :tl .constexpr ):
  'Triton split-KV attention (used for verify blocks), from 002 with SWAP=0.'
  s =tl .program_id (0 )
  b =tl .program_id (1 )
  kb =tl .program_id (2 )
  KB :tl .constexpr =HKV //2 
  M :tl .constexpr =16 *L 
  seq =tl .load (seq_lens +b )
  hh =tl .arange (0 ,16 )[:,None ,None ]
  jq =tl .arange (0 ,L )[None ,:,None ]
  c3 =tl .arange (0 ,128 )[None ,None ,:]
  d3 =c3 %64 
  valid =(c3 //64 )==(hh //8 )
  qbase =qkv +(b *L +jq ).to (tl .int64 )*qkv_stride +(kb *16 +hh )*64 
  x =tl .load (qbase +d3 ,mask =valid ,other =0.0 )
  if ROPE :
    xp =tl .load (qbase +(d3 ^1 ),mask =valid ,other =0.0 )
  jj =tl .arange (0 ,NB )[:,None ,None ]
  gg =tl .arange (0 ,2 )[None ,:,None ]
  dd =tl .arange (0 ,64 )[None ,None ,:]
  vj =jj <L 
  tokn =(b *L +jj ).to (tl .int64 )*qkv_stride 
  kp =qkv +tokn +(HQ +kb *2 +gg )*64 
  xk =tl .load (kp +dd ,mask =vj ,other =0.0 )
  if ROPE :
    xkp =tl .load (kp +(dd ^1 ),mask =vj ,other =0.0 )
  xv =tl .load (qkv +tokn +(HQ +HKV +kb *2 +gg )*64 +dd ,mask =vj ,other =0.0 )
  loc =tl .load (cache_loc +b *L +jj ,mask =vj ,other =0 )
  if SCALED :
    k_scale =tl .load (k_scale_p )
    v_scale =tl .load (v_scale_p )
    score_scale =score_scale *k_scale 
  xf =x .to (tl .float32 )
  rs =tl .rsqrt (tl .sum (xf *xf ,axis =2 )/64.0 +eps )
  xn =xf *rs [:,:,None ]
  if ROPE :
    cc =tl .arange (0 ,128 )
    fi =(((cc %64 )//2 )*2 ).to (tl .float32 )/64.0 
    inv =tl .math .div_rn (tl .full ([128 ],1.0 ,tl .float32 ),libdevice .pow (tl .full ([128 ],theta ,tl .float32 ),fi ))
    pos =(seq +tl .arange (0 ,L )).to (tl .float32 )
    ang =pos [:,None ]*inv [None ,:]
    sgn =tl .where (cc %2 ==0 ,-1.0 ,1.0 )
    xn =xn *libdevice .cos (ang )[None ,:,:]+(xp .to (tl .float32 )*rs [:,:,None ])*(libdevice .sin (ang )*sgn [None ,:])[None ,:,:]
  q8 =tl .reshape (xn ,(M ,128 )).to (tl .float8e4nv )
  rr =tl .arange (0 ,M )
  jr =rr %L 
  cn =tl .arange (0 ,128 )
  m_i =tl .full ([M ],float ("-inf"),tl .float32 )
  l_i =tl .zeros ([M ],tl .float32 )
  acc =tl .zeros ([M ,128 ],tl .float32 )
  if WINDOW >0 :
    lo =tl .maximum (seq -(WINDOW -1 ),0 )
  else :
    lo =seq *0 
  n_past =seq -lo 
  chunk =tl .cdiv (tl .cdiv (n_past ,NSPLIT ),BLOCK_N )*BLOCK_N 
  start =lo +s *chunk 
  end =tl .minimum (start +chunk ,seq )
  lim =seq +jr -(WINDOW -1 )
  pt_row =page_table +b *pt_stride 
  for t0 in tl .range (start ,end ,BLOCK_N ,num_stages =STAGES ):
    t =t0 +tl .arange (0 ,BLOCK_N )
    tv =t <end 
    if PAGE ==1 :
      rows =tl .load (pt_row +t ,mask =tv ,other =0 ).to (tl .int64 )
    else :
      rows =tl .load (pt_row +t //PAGE ,mask =tv ,other =0 ).to (tl .int64 )*PAGE +t %PAGE 
    off =rows [:,None ]*row_stride +kb *128 +cn [None ,:]
    k =tl .load (k_cache +off )
    v =tl .load (v_cache +off )
    sc =tl .dot (q8 ,tl .trans (k ))*score_scale 
    msk =tv [None ,:]
    if WINDOW >0 and L >1 :
      msk =msk &(t [None ,:]>=lim [:,None ])
    sc =tl .where (msk ,sc ,float ("-inf"))
    m_new =tl .maximum (m_i ,tl .max (sc ,1 ))
    m_use =tl .where (m_new ==float ("-inf"),0.0 ,m_new )
    alpha =tl .exp2 (m_i -m_use )
    p =tl .exp2 (sc -m_use [:,None ])
    l_i =l_i *alpha +tl .sum (p ,1 )
    acc =acc *alpha [:,None ]+tl .dot (p .to (tl .bfloat16 ),v .to (tl .bfloat16 ))
    m_i =m_new 
  xkf =xk .to (tl .float32 )
  rk =tl .rsqrt (tl .sum (xkf *xkf ,axis =2 )/64.0 +eps )
  kn =xkf *rk [:,:,None ]
  if ROPE :
    c64 =tl .arange (0 ,64 )
    f64 =((c64 //2 )*2 ).to (tl .float32 )/64.0 
    inv64 =tl .math .div_rn (tl .full ([64 ],1.0 ,tl .float32 ),libdevice .pow (tl .full ([64 ],theta ,tl .float32 ),f64 ))
    posk =(seq +tl .arange (0 ,NB )).to (tl .float32 )
    angk =posk [:,None ]*inv64 [None ,:]
    sg64 =tl .where (c64 %2 ==0 ,-1.0 ,1.0 )
    kn =kn *libdevice .cos (angk )[:,None ,:]+(xkp .to (tl .float32 )*rk [:,:,None ])*(libdevice .sin (angk )*sg64 [None ,:])[:,None ,:]
  xvf =xv .to (tl .float32 )
  if SCALED :
    kn =tl .math .div_rn (kn ,tl .full ([NB ,2 ,64 ],1.0 ,tl .float32 )*k_scale )
    xvf =tl .math .div_rn (xvf ,tl .full ([NB ,2 ,64 ],1.0 ,tl .float32 )*v_scale )
  k8 =kn .to (tl .float8e4nv )
  v8 =xvf .to (tl .float8e4nv )
  first =s ==0 
  dst =loc *row_stride +(kb *2 +gg )*64 +dd 
  tl .store (k_cache +dst ,k8 ,mask =vj &first )
  tl .store (v_cache +dst ,v8 ,mask =vj &first )
  k2 =tl .reshape (k8 ,(NB ,128 ))
  v2 =tl .reshape (v8 ,(NB ,128 ))
  jc =tl .arange (0 ,NB )
  sc =tl .dot (q8 ,tl .trans (k2 ))*score_scale 
  sc =tl .where ((jc [None ,:]<=jr [:,None ])&first ,sc ,float ("-inf"))
  m_new =tl .maximum (m_i ,tl .max (sc ,1 ))
  m_use =tl .where (m_new ==float ("-inf"),0.0 ,m_new )
  alpha =tl .exp2 (m_i -m_use )
  p =tl .exp2 (sc -m_use [:,None ])
  l_i =l_i *alpha +tl .sum (p ,1 )
  acc =acc *alpha [:,None ]+tl .dot (p .to (tl .bfloat16 ),v2 .to (tl .bfloat16 ))
  m_i =m_new 
  base =((b *KB +kb )*NSPLIT +s )*M 
  om =(cn //64 )[None ,:]==(rr //(8 *L ))[:,None ]
  tl .store (part_o +(base +rr )[:,None ]*64 +(cn %64 )[None ,:],acc ,mask =om )
  tl .store (part_m +base +rr ,m_i )
  tl .store (part_l +base +rr ,l_i )
@triton .jit 
def _combine (part_o ,part_m ,part_l ,qkv ,out ,v_scale_p ,qkv_stride ,eps ,NSPLIT :tl .constexpr ,NSP :tl .constexpr ,RB :tl .constexpr ,SC :tl .constexpr ,L :tl .constexpr ,HQ :tl .constexpr ,HKV :tl .constexpr ,SCALED :tl .constexpr ,PDL :tl .constexpr =0 ):
  pid =tl .program_id (0 )
  M :tl .constexpr =16 *L 
  KB :tl .constexpr =HKV //2 
  nrb :tl .constexpr =M //RB 
  rb =pid %nrb 
  bk =pid //nrb 
  b =bk //KB 
  kb =bk %KB 
  r =rb *RB +tl .arange (0 ,RB )
  if PDL :
    _tec .gdc_wait ()
    _tec .gdc_launch_dependents ()
  d =tl .arange (0 ,64 )
  tok =(b *L +r %L ).to (tl .int64 )
  col =(kb *16 +r //L )[:,None ]*64 +d [None ,:]
  sg =tl .sigmoid (tl .load (qkv +tok [:,None ]*qkv_stride +(HQ +2 *HKV )*64 +col ).to (tl .float32 ))
  _merge_rows (part_o ,part_m ,part_l ,qkv ,out ,v_scale_p ,qkv_stride ,eps ,b ,kb ,r ,sg ,NSPLIT ,NSP ,RB ,SC ,L ,HQ ,HKV ,SCALED )
def _cdiv (a ,b ):
  return (a +b -1 )//b 
def _pgn (page ):
  return {"PGN":page }if page &(page -1 )else {}
def _n_max (cfg ,data ):
  cap =data ["page_table"].shape [1 ]*cfg ["page_size"]
  return min (cap ,cfg ["window"])if cfg ["window"]else cap 
ATTN_DKF =1 
ATTN_DKF_MAXB =8 
ATTN_DKF_MIN_PAIRS =2 
def _attn_params (cfg ,data ):
  batch ,length =cfg ["batch"],cfg ["q_len"]
  kb =cfg ["num_kv_heads"]//2 
  if length ==1 :
    blocks =_cdiv (_n_max (cfg ,data ),32 )
    if cfg ["window"]:
      nsplit =max (1 ,min (_cdiv (blocks ,4 ),round (128 /(batch *kb ))))
      if batch *kb ==1 or _KH1_ALL :
        cmax =8 if (_KH1_ALL and batch %2 )else 16 
        return {"cuda":1 ,"nsplit":16 ,"warps":4 ,"stages":3 ,"pf":2 ,"fused":0 ,"cluster":1 ,"cmax":cmax ,"kh1":ATTN_KH1 }
      if ATTN_SLC and batch *kb <=ATTN_SLC_MAX :
        kh1 =ATTN_SLC_KH1 
        if kh1 is None :
          kh1 =int (batch *cfg ["num_kv_heads"]*ATTN_SLC <=ATTN_SLC_KH1_CTAS )
        return {"cuda":1 ,"nsplit":ATTN_SLC ,"warps":4 ,"stages":ATTN_SLC_STAGES ,"pf":2 ,"fused":0 ,"cluster":1 ,"cmax":ATTN_SLC ,"kh1":kh1 }
      return {"cuda":1 ,"nsplit":nsplit ,"warps":4 ,"stages":2 ,"pf":2 ,"fused":0 }
    nsplit =round (264 /(batch *kb ))
    if nsplit >_cdiv (blocks ,16 ):
      nsplit =round (132 /(batch *kb ))
    nsplit =max (1 ,min (_cdiv (blocks ,16 ),nsplit ))
    return {"cuda":1 ,"nsplit":nsplit ,"warps":4 ,"stages":2 ,"pf":4 ,"fused":0 ,"cluster":ATTN_CL_ALL }
  nsplit =max (1 ,min (_cdiv (_n_max (cfg ,data ),64 ),round (264 /(batch *kb ))))
  return {"cuda":0 ,"nsplit":nsplit ,"bn":64 ,"warps":4 ,"stages":3 }
_ATTN_COUNTERS ={}
def _attn_counter (dev ,n ):
  'Split-arrival counters for the fused merge; the last split resets its slot to 0.'
  buf =_ATTN_COUNTERS .get (dev )
  if buf is None or buf .numel ()<n :
    buf =_ATTN_COUNTERS [dev ]=torch .zeros (max (n ,4096 ),dtype =torch .int32 ,device =dev )
  return buf 
def _aptr (t ):
  return np .uint64 (t .data_ptr ())
def _attn_run (data ,params ):
  cfg =data ["config"]
  batch ,length =cfg ["batch"],cfg ["q_len"]
  hq ,hkv ,d =cfg ["num_q_heads"],cfg ["num_kv_heads"],cfg ["head_dim"]
  assert d ==64 and hkv %2 ==0 and hq ==8 *hkv 
  kb =hkv //2 
  m =16 *length 
  page =cfg ["page_size"]
  use_cuda =params .get ("cuda",0 )and length ==1 
  cluster =bool (use_cuda and params .get ("cluster",0 ))
  pdl =int (bool (use_cuda and params .get ("pdl",bool (cfg ["window"])or batch *kb ==1 )))
  if use_cuda :
    nsplit =max (1 ,min (params ["nsplit"],_cdiv (_n_max (cfg ,data )+1 ,32 )))
    if cluster :
      nsplit =1 <<(min (nsplit ,params .get ("cmax",8 )).bit_length ()-1 )
  else :
    nsplit =max (1 ,min (params ["nsplit"],_cdiv (_n_max (cfg ,data ),params ["bn"])))
  nsp =triton .next_power_of_2 (nsplit )
  qkv =data ["qkv"].view (batch *length ,-1 )
  dev =qkv .device 
  part_o =torch .empty ((batch *kb *nsplit *m ,64 ),dtype =torch .float32 ,device =dev )
  part_m =torch .empty ((batch *kb *nsplit *m ,),dtype =torch .float32 ,device =dev )
  part_l =torch .empty_like (part_m )
  out =torch .empty ((batch ,length ,hq *64 ),dtype =torch .bfloat16 ,device =dev )
  scaled =cfg ["kv_scale"]!=1.0 
  score =cfg ["sm_scale"]*cfg ["qk_scale_factor"]*LOG2E 
  theta =float (cfg ["rope_theta"]or 1.0 )
  if use_cuda :
    fused =params .get ("fused",1 )
    counter =_attn_counter (dev ,batch *kb )
    dsw =_attn_dsw (cfg ,batch ,kb )
    wmerge =ATTN_WMERGE_SLIDING if cfg ["window"]else (ATTN_WMERGE_FULL_DSW if dsw else ATTN_WMERGE_FULL )
    if not cfg ["window"]and ATTN_WMERGE_FULL_FORCE is not None :
      wmerge =int (ATTN_WMERGE_FULL_FORCE )
    pad =0 
    if not cfg ["window"]and dsw and not cluster :
      pad =_attn_smem_pad (nsplit *batch *kb ,dev )
    pv16 =ATTN_PV16_SLIDING if cfg ["window"]else ATTN_PV16_FULL 
    if ATTN_PV16_FORCE is not None :
      pv16 =ATTN_PV16_FORCE 
    defs ={"PDLT":pdl ,"FUSED":fused ,"CLUSTER":int (cluster ),"HQ":hq ,"HKV":hkv ,"PS":page .bit_length ()-1 ,**_pgn (page ),"WINDOW":cfg ["window"],"PVBF":0 if pv16 else 1 ,"PUSH":int (bool (cluster and wmerge and ATTN_PUSH )),"ROPE":int (bool (cfg ["rope_theta"])),"SCALED":int (scaled ),"STAGES":params ["stages"],"NWARPS":params ["warps"],"NSPLIT":nsplit ,"PF":params ["pf"],"WMERGE":wmerge ,"DSW":dsw ,"DE2BS":int (bool (dsw and ATTN_DSW_E2BS and not pv16 )),"VH":0 if dsw else (ATTN_VH_SLIDING if cfg ["window"]else ATTN_VH_FULL )}
    kh1 =int (bool (cluster and dsw and wmerge and params .get ("kh1",0 )))
    defs ["DKH1"]=kh1 
    bpw =_cdiv (_cdiv (_n_max (cfg ,data )+1 ,32 ),nsplit *params ["warps"])
    defs ["DKF"]=int (ATTN_DKF )if dsw and bpw <=ATTN_DKF_MAXB and batch *kb >=ATTN_DKF_MIN_PAIRS else 0 
    if pad :
      defs ["SMEMPAD"]=pad 
    k =_attn_cuda_kernel (defs )
    smem =max (params ["warps"]*params ["stages"]*2 *32 *128 ,pad )
    with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
      k ((nsplit ,batch ,hkv if kh1 else kb ),(32 *params ["warps"],),(_aptr (qkv ),_aptr (data ["k_cache"]),_aptr (data ["v_cache"]),_aptr (data ["page_table"]),_aptr (data ["seq_lens"]),_aptr (data ["cache_loc"]),_aptr (data ["k_scale"]),_aptr (data ["v_scale"]),_aptr (part_o ),_aptr (part_m ),_aptr (part_l ),_aptr (counter ),_aptr (out ),np .int32 (qkv .stride (0 )),np .int32 (data ["page_table"].stride (0 )),np .float32 (score ),np .float32 (theta )),shared_mem =smem )
  else :
    _attn_triton [(nsplit ,batch ,kb )](qkv ,data ["k_cache"],data ["v_cache"],data ["page_table"],data ["seq_lens"],data ["cache_loc"],data ["k_scale"],data ["v_scale"],part_o ,part_m ,part_l ,qkv .stride (0 ),data ["page_table"].stride (0 ),hkv *64 ,score ,theta ,RMS_EPS ,NSPLIT =nsplit ,L =length ,HQ =hq ,HKV =hkv ,PAGE =page ,WINDOW =cfg ["window"],ROPE =bool (cfg ["rope_theta"]),SCALED =scaled ,BLOCK_N =params ["bn"],NB =16 ,STAGES =params ["stages"],num_warps =params ["warps"])
  if use_cuda and (fused or cluster ):
    return out 
  rb ,cw ,csc =params .get ("crb",1 ),params .get ("cw",2 ),params .get ("csc",32 )
  if nsplit >64 and "crb"not in params :
    rb ,cw ,csc =1 ,8 ,256 
  elif nsplit <=16 and cfg ["window"]and "crb"not in params :
    rb ,cw ,csc =4 ,4 ,32 
  _combine [(batch *kb *m //rb ,)](part_o ,part_m ,part_l ,qkv ,out ,data ["v_scale"],qkv .stride (0 ),RMS_EPS ,NSPLIT =nsplit ,NSP =nsp ,RB =rb ,SC =min (nsp ,csc ),L =length ,HQ =hq ,HKV =hkv ,SCALED =scaled ,num_warps =cw ,PDL =pdl ,launch_pdl =bool (pdl ))
  return out 
ATTN_V4 ={"v2":4 ,"minb":2 ,"defer":0 ,"db":0 ,"sync":1 ,"qss":1 ,"pf":4 ,"stages":2 ,"wg":1 ,"mn":1 ,"qe":1 ,"one":1 }
V5P ={"v2":5 ,"sk":2 ,"npw":2 ,"nv":3 ,"pvh":1 ,"e2i":0 ,"minb":2 ,"stages":2 ,"pf":4 }
V5W4 ={"npw":4 ,"preg":40 ,"creg":96 }
V5_IDV =True 
V5W4_IDV ={"npw":4 ,"preg":48 ,"creg":96 ,"idv":1 }
V5_W4_MIN =1 
def _v5w4 ():
  return V5W4_IDV if V5_IDV else V5W4 
def _v5w4_on (batch ,kb ):
  return batch *kb >=(V5_W4_MIN if V5_IDV else 8 )or V5_W4_ALL 
V5FU ={"lazy":8 ,"uni":1 ,"spec":1 ,"pvh":0 ,"l2":1 }
V5_W4_ALL =False 
V5_NOMAX_ALL =False 
V5_OC =True 
V5_OC_TEST =False 
V5_RAMP_ALL =False 
V5_FULL =True 
V5_ALL =True 
V5_HEAD1_SLIDE =True 
V5_HEAD1_FULL =True 
V5_HEAD1_ALL =False 
V5_MINI_SLIDE =True 
V5_OKR_SLIDE =True 
V5_SQ_FULL1 =True 
V5_EXPI =True 
def _attn_verify_params (cfg ,data ):
  p =_attn_verify_params0 (cfg ,data )
  if p .get ("v2")==5 :
    if cfg ["window"]and V5_MINI_SLIDE :
      p =dict (p ,mini =1 ,okr =int (V5_OKR_SLIDE and cfg ["batch"]*(cfg ["num_kv_heads"]//2 )>=2 ))
    if V5_EXPI and cfg ["window"]:
      p =dict (p ,expi =1 )
  return p 
def _attn_verify_params0 (cfg ,data ):
  'wgmma verify kernels (v4, v5): 64-key blocks; splits sized for ~2 CTAs per SM.'
  batch =cfg ["batch"]
  kb =cfg ["num_kv_heads"]//2 
  blocks =_cdiv ((_n_max (cfg ,data )if data is not None else cfg ["window"])+8 ,64 )
  if cfg ["window"]:
    nsplit =max (1 ,min (blocks ,round (128 /(batch *kb ))))
    if V5_ALL :
      if (V5_HEAD1_SLIDE and batch *kb ==1 )or V5_HEAD1_ALL :
        return dict (V5P ,nsplit =nsplit ,head1 =1 )
      return dict (V5P ,**(_v5w4 ()if _v5w4_on (batch ,kb )else {}),nsplit =nsplit )
    return dict (ATTN_V4 ,nsplit =nsplit )
  else :
    nsplit =round (528 /(batch *kb ))
    if nsplit >_cdiv (blocks ,8 ):
      nsplit =min (round (264 /(batch *kb )),_cdiv (blocks ,4 ))
    nsplit =max (1 ,nsplit )
  if V5_FULL or V5_ALL :
    if ((V5_HEAD1_FULL and batch *kb ==1 )or V5_HEAD1_ALL )and not (blocks >=32 *nsplit or V5_NOMAX_ALL ):
      return dict (V5P ,nsplit =max (1 ,nsplit //2 ),**V5FU ,head1 =1 ,pdl =1 ,sq5 =int (V5_SQ_FULL1 ))
    if _v5w4_on (batch ,kb ):
      nm ={"nomax":7 }if blocks >=32 *nsplit or V5_NOMAX_ALL else {}
      if nm and V5_OC :
        nm ["oc"]=1 
        if V5_OC_TEST :
          nm .update ({"ocb":0 }if batch ==1 else {"nmt":-1 ,"rcall":1 })
      if (blocks >=64 *nsplit and batch *kb *nsplit >264 )or V5_RAMP_ALL :
        nm ["ramp"]=2 
      return dict (V5P ,**_v5w4 (),sk =3 ,nsplit =nsplit ,**V5FU ,**nm )
    return dict (V5P ,nsplit =nsplit ,**V5FU )
  return dict (ATTN_V4 ,nsplit =nsplit ,cluster =ATTN_CL_ALL ,qe =0 )
def _v5_smem (sk ,nv =3 ,idv =0 ,oc =0 ,mini =0 ):
  return sk *16384 +nv *16384 +8192 +4096 *int (bool (idv ))+2048 *int (bool (oc ))+1024 +(6144 if mini else 256 )
def _attn_run_verify (data ,params ):
  cfg =data ["config"]
  batch ,length =cfg ["batch"],cfg ["q_len"]
  hq ,hkv =cfg ["num_q_heads"],cfg ["num_kv_heads"]
  kb =hkv //2 
  m =16 *length 
  page =cfg ["page_size"]
  vbs =64 if params .get ("v2")in (3 ,4 ,5 )else (params .get ("vb",32 )if params .get ("v2")else 32 )
  nsplit =max (1 ,min (params ["nsplit"],_cdiv (_n_max (cfg ,data )+8 ,vbs )))
  cluster =bool (params .get ("v2")==4 and params .get ("cluster",0 ))
  pdl =int (bool (params .get ("v2")in (4 ,5 )and params .get ("pdl",bool (cfg ["window"]))))
  if cluster :
    nsplit =1 <<(min (nsplit ,params .get ("cmax",8 )).bit_length ()-1 )
  nsp =triton .next_power_of_2 (nsplit )
  qkv =data ["qkv"].view (batch *length ,-1 )
  dev =qkv .device 
  part_o =torch .empty ((batch *kb *nsplit *m ,64 ),dtype =torch .float32 ,device =dev )
  part_m =torch .empty ((batch *kb *nsplit *m ,),dtype =torch .float32 ,device =dev )
  part_l =torch .empty_like (part_m )
  out =torch .empty ((batch ,length ,hq *64 ),dtype =torch .bfloat16 ,device =dev )
  scaled =cfg ["kv_scale"]!=1.0 
  score =cfg ["sm_scale"]*cfg ["qk_scale_factor"]*LOG2E 
  theta =float (cfg ["rope_theta"]or 1.0 )
  defs ={"HQ":hq ,"HKV":hkv ,"PS":page .bit_length ()-1 ,**_pgn (page ),"WINDOW":cfg ["window"],"ROPE":int (bool (cfg ["rope_theta"])),"SCALED":int (scaled ),"STAGES":params ["stages"],"NSPLIT":nsplit ,"PF":params ["pf"],"CLUSTER":int (cluster ),"PDLT":pdl }
  v2 =params .get ("v2",0 )
  vb =params .get ("vb",32 )if v2 else 32 
  smem =params ["stages"]*2 *vb *128 
  if v2 ==4 :
    vb =64 
    defs .update ({"V4":1 ,"VMINB":params .get ("minb",2 ),"V4DEFER":params .get ("defer",1 ),"V4DB":params .get ("db",1 ),"ABL":params .get ("abl",0 ),"V4SYNC":params .get ("sync",0 ),"V4QSS":params .get ("qss",0 ),"V4WG":params .get ("wg",0 ),"V4MN":params .get ("mn",0 ),"V4QE":params .get ("qe",0 ),"V4ONE":params .get ("one",0 )})
    if params .get ("one",0 ):
      defs ["V4DB"],defs ["V4QE"]=1 ,0 
    k =_attn_cuda_kernel (defs ,"attn_verify4")
    smem =params ["stages"]*2 *64 *128 +(32768 if defs ["V4DB"]else 16384 )+16384 +1024 
  elif v2 ==5 :
    vb =64 
    npw =params .get ("npw",2 )
    assert npw in (1 ,2 ,4 )
    defs .update ({"V5":1 ,"VMINB":params .get ("minb",2 ),"SK":params .get ("sk",2 ),"NPW":npw ,"PREG":params .get ("preg",24 ),"CREG":params .get ("creg",104 ),"V5E2I":params .get ("e2i",0 ),"NV":params .get ("nv",3 ),"V5PVH":params .get ("pvh",1 ),"V5LAZY":params .get ("lazy",0 ),"V5UNI":params .get ("uni",0 ),"V5SPEC":params .get ("spec",0 ),"V5L2":params .get ("l2",0 ),"V5NOMAX":params .get ("nomax",0 ),"V5NMT":params .get ("nmt",32768 ),"V5CAT":params .get ("cat","1e30f"),"V5RCALL":params .get ("rcall",0 ),"V5RAMP":params .get ("ramp",0 ),"V5IDV":int (bool (params .get ("idv",0 ))and npw ==4 ),"V5HEAD":int (bool (params .get ("head1",0 ))),"V5MINI":int (bool (params .get ("mini",0 ))),"V5EXPI":int (bool (params .get ("expi",0 )))})
    defs ["V5OC"]=int (bool (params .get ("oc",0 ))and defs ["V5NOMAX"]==7 and defs ["V5IDV"]==1 )
    defs ["V5OCB"]=int (params .get ("ocb",24 ))
    defs ["V5OKR"]=int (bool (params .get ("okr",0 )and defs ["V5MINI"]and not defs ["V5UNI"]))
    defs ["V5SQ"]=int (bool (params .get ("sq5",0 ))and not defs ["V5IDV"]and not defs ["V5OC"])
    k =_attn_cuda_kernel (defs ,"attn_verify5")
    smem =_v5_smem (defs ["SK"],defs ["NV"],defs ["V5IDV"],defs ["V5OC"],defs ["V5MINI"])
  elif v2 ==3 :
    vb =64 
    defs .update ({"V3":1 ,"VMINB":params .get ("minb",2 )})
    k =_attn_cuda_kernel (defs ,"attn_verify3")
    smem =params ["stages"]*2 *64 *128 +16384 +1024 
  elif v2 :
    defs .update ({"VB":vb ,"VMINB":params .get ("minb",2 )})
    k =_attn_cuda_kernel (defs ,"attn_verify2")
  else :
    k =_attn_cuda_kernel (defs ,"attn_verify")
  args =(_aptr (qkv ),_aptr (data ["k_cache"]),_aptr (data ["v_cache"]),_aptr (data ["page_table"]),_aptr (data ["seq_lens"]),_aptr (data ["cache_loc"]),_aptr (data ["k_scale"]),_aptr (data ["v_scale"]),_aptr (part_o ),_aptr (part_m ),_aptr (part_l ),np .int32 (qkv .stride (0 )),np .int32 (data ["page_table"].stride (0 )),np .float32 (score ),np .float32 (theta ))
  if v2 in (4 ,5 ):
    args =args +(_aptr (out ),)
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    h1 =2 if v2 ==5 and params .get ("head1",0 )else 1 
    grid =(batch ,nsplit ,kb *h1 )if v2 ==5 and params .get ("ramp")else (nsplit ,batch ,kb *h1 )
    k (grid ,((256 //h1 )+32 *params .get ("npw",2 )if v2 ==5 else 256 if v2 else 128 ,),args ,shared_mem =smem )
  if cluster :
    return out 
  rb ,cw ,csc =params .get ("crb",1 ),params .get ("cw",2 ),params .get ("csc",32 )
  if "crb"not in params :
    rb ,cw ,csc =(8 ,4 ,8 )if nsplit <=8 else (4 ,4 ,16 )if nsplit <=16 else (2 ,4 ,64 )if nsplit <=64 else (1 ,8 ,min (nsp ,512 ))
    if not cfg ["window"]and 8 <nsplit <=16 and CW26_FULL :
      rb =8 
  _combine [(batch *kb *m //rb ,)](part_o ,part_m ,part_l ,qkv ,out ,data ["v_scale"],qkv .stride (0 ),RMS_EPS ,NSPLIT =nsplit ,NSP =nsp ,RB =rb ,SC =min (nsp ,csc ),L =length ,HQ =hq ,HKV =hkv ,SCALED =scaled ,num_warps =cw ,PDL =pdl ,launch_pdl =bool (pdl ))
  return out 
ATTN_LANE_DECODE =True 
ATTN_LANE_VERIFY =True 
CW26_FULL =True 
LANE_VERIFY_MAX_TOKENS =1 <<30 
DECODE_SPLIT_GATE =False 
def _gemm (x ,w ):
  return _bf16_gemm_dispatch_impl (x ,w ,None )
def _marlin_bank (weights ):
  device =weights ["w13"].device 
  layer =types .SimpleNamespace (quant_config =types .SimpleNamespace (group_size =16 ),moe_runner_config =types .SimpleNamespace (is_gated =True ),intermediate_size_per_partition =weights ["w13"].shape [1 ]//2 ,params_dtype =torch .bfloat16 ,w13_weight =weights ["w13"].contiguous (),w2_weight =weights ["w2"].contiguous (),w13_weight_scale =weights ["w13_sf"].contiguous (),w2_weight_scale =weights ["w2_sf"].contiguous (),w13_weight_scale_2 =weights ["w13_gs"].contiguous (),w2_weight_scale_2 =weights ["w2_gs"].contiguous (),)
  prepare_moe_nvfp4_layer_for_marlin (layer )
  return {"w13":layer .w13_weight .data ,"w13_s":layer .w13_weight_scale .data ,"w13_gs":layer .w13_weight_scale_2 .data ,"w2":layer .w2_weight .data ,"w2_s":layer .w2_weight_scale .data ,"w2_gs":layer .w2_weight_scale_2 .data ,"size_n":layer .intermediate_size_per_partition ,"workspace":marlin_make_workspace (device ,max_blocks_per_sm =4 ),}
DMOE_CPP ='''
#include <torch/extension.h>
std::string dmoe_info();
void dmoe_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,
  torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor nw,torch::Tensor out,
  int64_t e0,int64_t ne,int64_t c1,int64_t c2,int64_t flags,torch::Tensor pw,int64_t pnf,double eps);
void dmoe_forward_nf(torch::Tensor x,torch::Tensor ids,
  torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor nw,
  torch::Tensor y,torch::Tensor ss,torch::Tensor po,
  int64_t e0,int64_t ne,int64_t c1,int64_t c2,int64_t flags,torch::Tensor pw,int64_t pnf,double eps);
'''
MOE1_DIRECT =True 
MOE1_CFG =(312 ,315 )
MOE1_FLAGS =6 |2 <<8 
MOE1_FINU =1 
PRE_NORM_FUSE1 =True 
def _moe1_direct (tokens ,state ):
  return MOE1_DIRECT and tokens ==1 and state ["moe"]["fast"]and "dmoe"in state 
def _pnf1 (direct1 ,pooled ,w ):
  return (PRE_NORM_FUSE1 and direct1 and MOE1_CFG [0 ]in (312 ,315 ,316 )and pooled .dtype ==torch .bfloat16 and pooled .is_contiguous ()and w .dtype ==torch .bfloat16 and w .is_contiguous ())
PRE_NORM_FUSEM =False 
PNFM8 =False 
PNFM_MIN_TOKENS ,PNFM_MAX_TOKENS =9 ,32 
PNF_MAXP_HOST =256 
XSS_STRIDE =32 
def _pnfm_ok (tokens ,state ,lane ,direct1 ,full_layer ):
  if not (PRE_NORM_FUSEM and lane and not direct1 and (2 if PNFM8 else PNFM_MIN_TOKENS )<=tokens <=PNFM_MAX_TOKENS and tokens <=POOL_PRIORITY_MIN_TOKENS and tokens <=CLUSTER_BOUNDARY_MAX_TOKENS and tokens *TOP_K <=PNF_MAXP_HOST and state .get ("boundary")is not None and not ROUTER_FIRST ):
    return False 
  c1 ,c2 ,_ ,_ ,fuse =_moe_layer_pick (tokens ,full_layer )
  return bool (state ["moe"]["fast"]and tokens >1 and (fuse &2 )and (fuse &128 )and (fuse &16384 )and c1 ==15 and c2 ==15 and not (fuse &4 )and not (fuse &64 ))
def prepare (weights ):
  device =weights ["qkv_gate"].device 
  router =weights ["router"].float ().contiguous ()
  hi =router .to (torch .bfloat16 )
  lo =(router -hi .float ()).to (torch .bfloat16 )
  inv_freq =1.0 /(ROPE_THETA **(torch .arange (0 ,64 ,2 ,dtype =torch .float ,device =device )/64 ))
  state ={"dense":{name :weights [name ].contiguous ()for name in ("qkv_gate","o","pooler","unpooler")},"unpool_slice":weights ["unpooler"][:UNPOOL_SLICE ].contiguous (),"router":router ,"router_hi":hi .contiguous (),"router_lo":lo .contiguous (),"pool_router":torch .cat ([weights ["pooler"].to (torch .bfloat16 ),hi ,lo ],0 ).contiguous (),"router_bias":weights ["router_bias"].float ().contiguous (),"inv_freq":inv_freq .contiguous (),"o_norm_gate":FusedRMSNormGate (MuseSpark1xRMSNorm (64 ,eps =RMS_EPS ,has_weight =False ),True ,64 ),"vec":{name :weights [name ].contiguous ()for name in ("attn_residual_gate","pre_ffn_norm","pre_expert_norm","post_ffn_norm","ffn_residual_gate","next_pre_attn_norm","post_expert_norm")},"bank":_marlin_bank (weights ),"side_stream":torch .cuda .Stream (device ),"gemm_cnt":torch .zeros (4096 ,dtype =torch .int32 ,device =device ),"gate_cnt":torch .zeros (4096 ,dtype =torch .int32 ,device =device ),"router_ctr":torch .zeros (1 ,dtype =torch .int32 ,device =device ),"routesel_ctr":torch .zeros (1 ,dtype =torch .int32 ,device =device ),"w_qkv":weights ["qkv_gate"][:1280 ].contiguous (),"w_gate":weights ["qkv_gate"][1280 :].contiguous (),"gate_stream":torch .cuda .Stream (device ),"pool_stream":torch .cuda .Stream (device ,priority =-1 ),"router_hp_stream":torch .cuda .Stream (device ,priority =-1 ),}
  mod =_build ()
  print (mod .init_all (),flush =True )
  w13q =_repack (weights ["w13"],weights ["w13_sf"],gate_up =True )
  w2q =_repack (weights ["w2"],weights ["w2_sf"],gate_up =False )
  state ["moe"]={"mod":mod ,"fast":int (_all_normal (weights ["w13_sf"])and _all_normal (weights ["w2_sf"])),"w13q":w13q ,"gs13":(weights ["w13_gs"].float ()*128.0 ).contiguous (),"w2q":w2q ,"gs2":(weights ["w2_gs"].float ()*128.0 ).contiguous (),"normw":weights ["post_expert_norm"].to (torch .bfloat16 ).contiguous (),}
  m =state ["moe"]
  m ["w13q5"],ok13 =_repack5 (w13q )
  m ["w2q5"],ok2 =_repack5 (w2q )
  m ["ok5"]=all (ok13 )and all (ok2 )
  print (f"[mk] 5-bit scale units lossless for {sum(a and b for a, b in zip(ok13, ok2))}/{len(ok13)} experts",flush =True )
  if MOE1_DIRECT :
    state ["dmoe"]=load_inline (name ="mk_cc74_routepacket_srot",cpp_sources =DMOE_CPP ,cuda_sources =DMOE_SRC ,functions =["dmoe_info","dmoe_forward","dmoe_forward_nf","dmoe_egu_ptr"],extra_cuda_cflags =["-O3","-std=c++20"],verbose =False )
    print (state ["dmoe"].dmoe_info (),flush =True )
  state ["g16"]=_gemv16_prepare ({"qkv_gate":state ["dense"]["qkv_gate"],"qkv":state ["w_qkv"],"gate":state ["w_gate"],"o":state ["dense"]["o"],"pooler":state ["dense"]["pooler"],"unpooler_slice":state ["unpool_slice"],"unpooler":state ["dense"]["unpooler"]})
  for prew in (False ,True ):
    fin =_fin_cfg (state ["g16"],UNPOOL_SLICE ,D_EXPERT ,prew )
    if fin is not None :
      _pkernel_fin (fin ["nw"],fin ["rw"],fin ["cs"],fin ["u"],D_EXPERT //fin ["cs"],prew ).compile ()
  state ["g16"]["flat_fin_w"]=state ["unpool_slice"]
  _flat_fin_kernel (*FLAT_FIN ).compile ()
  state ["w1z"]=_w1z_prepare (state ["dense"])
  for ents in VG1 .values ():
    for lo ,hi ,p in ents :
      for tokn in range ((lo +VG1_R -1 )//VG1_R *VG1_R ,(hi +VG1_R -1 )//VG1_R *VG1_R +1 ,VG1_R ):
        _vg1_kernel (tokn ,p ["nwg"],p ["cs"],p ["ns"],p ["trig"])
  state ["boundary"]=_PDLKernel (cupy .RawKernel (_BOUNDARY_SRC ,"boundary",options =("--std=c++17",)))
  state ["boundary"].compile ()
  for tt in (1 ,2 ,4 ,8 ):
    _router_cuda_kernel (tt ).compile ()
  _router_cuda_kernel (1 ,1 ).compile ()
  _router_cuda_kernel (1 ,2 ).compile ()
  _route_sel_kernel ().compile ()
  for splits in sorted ({_router_config (t )[2 ]for t in range (ROUTING_CUDA_MIN_TOKENS ,ROUTING_CUDA_MAX_TOKENS +1 )}):
    _route_cuda_kernel (splits ).compile ()
  _ROUTESEL_KERNEL [1 ].compile ()
  for p in CUDA_GEMV .values ():
    _kernel (1 ,p ["nw"],p ["cs"],p ["u"],False ,False ,p ["rw"]).compile ()
  torch .cuda .synchronize ()
  return state 
def _router_config (tokens ):
  if tokens <=ROUTER_FP32_MAX_TOKENS :
    bt =1 if tokens ==1 else 2 if tokens ==2 else 4 if tokens <=4 else 8 
    return bt ,32 ,32 ,64 ,4 if bt <=2 else 8 ,2 ,True 
  if tokens <=16 :
    return 16 ,32 ,16 ,128 ,4 ,4 ,False 
  if tokens <=32 :
    return 32 ,16 ,16 ,128 ,4 ,4 ,False 
  if tokens <=128 :
    return 64 ,64 ,16 ,64 ,4 ,4 ,False 
  return 64 ,64 ,8 ,64 ,4 ,4 ,False 
_ROUTER_SRC =(
'\n' +
_SHARED_SRC_001 +
'''    }
#if FUSE == 1
    if (threadIdx.x == 0) *ctr = 0u;
#endif
#endif
}
'''
)
_ROUTER_KERNELS ={}
ROUTER_FIRST =False 
ROUTER_FIRST_MIN_TOKENS =2 
ROUTER_PREW =1 
ROUTER_SIDE_CUDA =True 
ROUTER1_FUSED =2 
ROUTER_HP =True 
def _router_cuda_kernel (tt ,fuse =0 ):
  key =(tt ,ROUTER_PREW ,fuse )
  if key not in _ROUTER_KERNELS :
    src =(_ROUTER_SRC .replace ("{TT}",str (tt )).replace ("{PREW}",str (ROUTER_PREW )).replace ("{FUSE}",str (fuse )))
    if not ROUTER_PREW :
      src =_pdl_src (src )
    _ROUTER_KERNELS [key ]=_PDLKernel (cupy .RawKernel (src ,"router_gemv_f32",options =("--std=c++17",)))
  return _ROUTER_KERNELS [key ]
def _router1_fused (x ,local_start ,state ,ws ):
  'One token: logits, top 8, weights and local ids from one kernel (its last CTA routes).'
  dev =x .device 
  ids =torch .empty ((1 ,TOP_K ),dtype =torch .int32 ,device =dev )
  wts =torch .empty ((1 ,TOP_K ),dtype =torch .float32 ,device =dev )
  lids =torch .empty ((1 ,TOP_K ),dtype =torch .int32 ,device =dev )
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    _router_cuda_kernel (1 ,ROUTER1_FUSED )((N_EXPERTS //32 ,HIDDEN //256 ),(256 ,),(np .uint64 (x .data_ptr ()),np .uint64 (state ["router"].data_ptr ()),np .uint64 (ws .data_ptr ()),np .int32 (1 ),np .uint64 (state ["router_ctr"].data_ptr ()),np .uint64 (state ["router_bias"].data_ptr ()),np .uint64 (local_start .data_ptr ()),np .uint64 (ids .data_ptr ()),np .uint64 (wts .data_ptr ()),np .uint64 (lids .data_ptr ())))
  return ids ,wts ,lids 
def _router_ws (tokens ,dev ):
  "Split-K router partials [splits, T, 256] for one call (the CUDA GEMV's 32 K slices at <= 8 tokens)."
  splits =_router_config (tokens )[2 ]
  if tokens <=ROUTER_FP32_MAX_TOKENS :
    splits =max (splits ,HIDDEN //256 )
  return torch .empty (splits *tokens *N_EXPERTS ,dtype =torch .float32 ,device =dev )
def _router_gemv_cuda (x ,tokens ,state ,ws ):
  'Partials [32, T, 256] of x @ router.T into ws (T <= 8, FP32 x).'
  tt =1 if tokens ==1 else 2 if tokens ==2 else 4 if tokens <=4 else 8 
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    _router_cuda_kernel (tt )((N_EXPERTS //32 ,HIDDEN //256 ),(256 ,),(np .uint64 (x .data_ptr ()),np .uint64 (state ["router"].data_ptr ()),np .uint64 (ws .data_ptr ()),np .int32 (tokens )))
def _routing_only (tokens ,local_start ,state ,ws ,splits =32 ):
  dev =local_start .device 
  ids =torch .empty ((tokens ,TOP_K ),dtype =torch .int32 ,device =dev )
  wts =torch .empty ((tokens ,TOP_K ),dtype =torch .float32 ,device =dev )
  lids =torch .empty ((tokens ,TOP_K ),dtype =torch .int32 ,device =dev )
  _select_routes (ws ,state ["router_bias"],local_start ,ids ,wts ,lids ,tokens ,splits ,ROUTING_WARPS )
  return ids ,wts ,lids 
ROUTING_WARPS =4 
def _route (x ,tokens ,local_start ,state ,ws ):
  bt ,bn ,splits ,bk ,warps ,stages ,fp32_x =_router_config (tokens )
  dev =x .device 
  ids =torch .empty ((tokens ,TOP_K ),dtype =torch .int32 ,device =dev )
  wts =torch .empty ((tokens ,TOP_K ),dtype =torch .float32 ,device =dev )
  lids =torch .empty ((tokens ,TOP_K ),dtype =torch .int32 ,device =dev )
  if fp32_x and ROUTER_SIDE_CUDA and x .is_contiguous ():
    if tokens ==1 and ROUTER1_FUSED :
      return _router1_fused (x ,local_start ,state ,ws )
    _router_gemv_cuda (x ,tokens ,state ,ws )
  elif fp32_x :
    _router_gemv_kernel [(N_EXPERTS //bn ,splits )](x ,state ["router"],ws ,tokens ,K =HIDDEN ,SPLITS =splits ,BLOCK_T =bt ,BLOCK_N =bn ,BLOCK_K =bk ,num_warps =warps ,num_stages =stages ,launch_pdl =PDL )
  else :
    grid =(N_EXPERTS //bn ,triton .cdiv (tokens ,bt ),splits )
    _router_gemm_kernel [grid ](x ,state ["router_hi"],state ["router_lo"],ws ,tokens ,K =HIDDEN ,SPLITS =splits ,BLOCK_T =bt ,BLOCK_N =bn ,BLOCK_K =bk ,FP32_X =False ,num_warps =warps ,num_stages =stages ,launch_pdl =PDL )
  if not fp32_x and _routing_cuda_ok (tokens ,ws )and state ["router_bias"].is_contiguous ():
    _routing_cuda (ws ,state ["router_bias"],local_start ,ids ,wts ,lids ,tokens ,splits )
  else :
    _select_routes (ws ,state ["router_bias"],local_start ,ids ,wts ,lids ,tokens ,splits ,ROUTING_WARPS if fp32_x else 1 )
  return ids ,wts ,lids 
_ROUTECU_SRC =(
'''
#define SPLITS {SPLITS}
#define MULT 0.1767766952966369f
extern "C" __global__ void __launch_bounds__(256)
route_top8(const float* __restrict__ ws, int T, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
           int* __restrict__ ids, float* __restrict__ wts, int* __restrict__ lids)
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = blockIdx.x, e = threadIdx.x;
    __shared__ unsigned int s_key[256];
    __shared__ float s_sc[256];
''' +
_SHARED_SRC_003 +
'}\n'
)
ROUTING_CUDA =True 
ROUTING_CUDA_MIN_TOKENS ,ROUTING_CUDA_MAX_TOKENS =9 ,POOL_PRIORITY_MIN_TOKENS 
_ROUTECU_KERNELS ={}
def _route_cuda_kernel (splits ):
  if splits not in _ROUTECU_KERNELS :
    src =_ROUTECU_SRC .replace ("{SPLITS}",str (splits ))
    _ROUTECU_KERNELS [splits ]=_PDLKernel (cupy .RawKernel (src ,"route_top8",options =("--std=c++17",)))
  return _ROUTECU_KERNELS [splits ]
def _routing_cuda_ok (tokens ,ws ):
  return (ROUTING_CUDA and ROUTING_CUDA_MIN_TOKENS <=tokens <=ROUTING_CUDA_MAX_TOKENS and ws .dtype ==torch .float32 and ws .is_contiguous ())
def _routing_cuda (ws ,bias ,local_start ,ids ,wts ,lids ,tokens ,splits ):
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    _route_cuda_kernel (splits )((tokens ,),(256 ,),(np .uint64 (ws .data_ptr ()),np .int32 (tokens ),np .uint64 (bias .data_ptr ()),np .uint64 (local_start .data_ptr ()),np .uint64 (ids .data_ptr ()),np .uint64 (wts .data_ptr ()),np .uint64 (lids .data_ptr ())))
_ROUTESEL_SRC =(
'''
#define SPLITS 32
#define MAXT 8
#define MAXE 64
#define MULT 0.1767766952966369f
extern "C" __global__ void __launch_bounds__(256)
route_sel(const float* __restrict__ ws, int T, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
          int* __restrict__ ids, float* __restrict__ wts, int* __restrict__ lids, unsigned int* __restrict__ ctr,
          int* __restrict__ ibuf, float* __restrict__ ss, int nexp, int ovl, int nsh, int route_work)
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // 051: the only dependent is route_kernel (route_work 0) or pdl_pass (1); each waits before it reads
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = blockIdx.x, e = threadIdx.x;
    __shared__ unsigned int s_key[256];
    __shared__ float s_sc[256];
    __shared__ unsigned int s_last;
    __shared__ int s_e[MAXT * 8];
    __shared__ int s_rank[MAXT * 8];
    __shared__ int s_cnt[MAXE];
    __shared__ int s_off[MAXE + 1];
    if (threadIdx.x < MAXE) s_cnt[threadIdx.x] = 0;
''' +
_SHARED_SRC_003 +
'''    if (!route_work) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ctr) : "memory");
        s_last = old == gridDim.x - 1;
        if (s_last) *ctr = 0u;
    }
    __syncthreads();
    if (!s_last) return;
     
     
    const int MK = T * 8;
    int* offsets = ibuf;
    int* pair_token = offsets + nexp + 1;
    int* pair_of = pair_token + MK;
    int* qctr = pair_of + MK + 2 * T;
    if (threadIdx.x < 2) qctr[threadIdx.x] = 0;
    if (ovl) for (int i = threadIdx.x; i < nexp; i += blockDim.x) qctr[2 + i] = 0;
    for (int i = threadIdx.x; i < MK; i += blockDim.x) {
        const int le = __ldcg(lids + i);
        const int x = (le >= 0 && le < nexp) ? le : -1;
        s_e[i] = x;
        s_rank[i] = x >= 0 ? atomicAdd(&s_cnt[x], 1) : -1;
    }
    __syncthreads();
    if (warp == 0) {
        const int per = (nexp + 31) >> 5;
        const int base = lane * per;
        int sum = 0;
        for (int k = 0; k < per; ++k) { const int x = base + k; if (x < nexp) sum += s_cnt[x]; }
        int inc = sum;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += v; }
        int run = inc - sum;
        for (int k = 0; k < per; ++k) { const int x = base + k; if (x < nexp) { s_off[x] = run; run += s_cnt[x]; } }
        if (lane == 31) s_off[nexp] = inc;
    }
    __syncthreads();
    for (int i = threadIdx.x; i <= nexp; i += blockDim.x) offsets[i] = s_off[i];
    for (int i = threadIdx.x; i < MK; i += blockDim.x) {
        const int r = s_rank[i];
        int pidx = -1;
        if (r >= 0) { pidx = s_off[s_e[i]] + r; pair_token[pidx] = i / 8; }
        pair_of[i] = pidx;
    }
    const int P = s_off[nexp];
    for (int i = threadIdx.x; i < P * nsh; i += blockDim.x) ss[i] = 0.f;
}

// 051: wait for the previous kernel (route_sel with route_work 1) to complete, then let the fused gate/up
 
extern "C" __global__ void pdl_pass(int unused)
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
'''
)
ROUTE_SEL =1 
_ROUTESEL_KERNEL =[]
def _route_sel_kernel ():
  if not _ROUTESEL_KERNEL :
    _ROUTESEL_KERNEL .append (_PDLKernel (cupy .RawKernel (_ROUTESEL_SRC ,"route_sel",options =("--std=c++17",))))
    _ROUTESEL_KERNEL .append (_PDLKernel (cupy .RawKernel (_ROUTESEL_SRC ,"pdl_pass",options =("--std=c++17",))))
  return _ROUTESEL_KERNEL [0 ]
def _route_sel (x ,tokens ,local_start ,state ,ws ,ibuf ,ssq ,fuse ,route_work ):
  "2..8 tokens: router GEMV partials, then routing (+ the MoE route kernel's work if route_work)."
  dev =x .device 
  ids =torch .empty ((tokens ,TOP_K ),dtype =torch .int32 ,device =dev )
  wts =torch .empty ((tokens ,TOP_K ),dtype =torch .float32 ,device =dev )
  lids =torch .empty ((tokens ,TOP_K ),dtype =torch .int32 ,device =dev )
  _router_gemv_cuda (x ,tokens ,state ,ws )
  ovl =int (tokens >1 and bool (fuse &2 )and bool (fuse &128 ))
  nsh =16 if fuse >=0 and fuse &MOE_NSH16 else 1 
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    _route_sel_kernel ()((tokens ,),(256 ,),(np .uint64 (ws .data_ptr ()),np .int32 (tokens ),np .uint64 (state ["router_bias"].data_ptr ()),np .uint64 (local_start .data_ptr ()),np .uint64 (ids .data_ptr ()),np .uint64 (wts .data_ptr ()),np .uint64 (lids .data_ptr ()),np .uint64 (state ["routesel_ctr"].data_ptr ()),np .uint64 (ibuf .data_ptr ()),np .uint64 (ssq .data_ptr ()),np .int32 (LOCAL_EXPERTS ),np .int32 (ovl ),np .int32 (nsh ),np .int32 (int (route_work ))))
    if route_work :
      _ROUTESEL_KERNEL [1 ]((1 ,),(32 ,),(np .int32 (0 ),))
  return ids ,wts ,lids 
MOE_BSM_LARGE =16 
def _block_size_m (tokens ):
  if tokens >=64 :
    return MOE_BSM_LARGE 
  for block_size_m in BLOCK_SIZE_M_CANDIDATES :
    if tokens *TOP_K /LOCAL_EXPERTS /block_size_m <0.9 :
      return block_size_m 
  return BLOCK_SIZE_M_CANDIDATES [-1 ]
def _experts (x ,topk_weights ,local_ids ,state ):
  bank =state ["bank"]
  num_tokens ,size_k =x .shape 
  size_n =bank ["size_n"]
  gemm1_n =2 *size_n 
  block_size_m =_block_size_m (num_tokens )
  sorted_ids ,block_experts ,n_padded =moe_align_block_size (local_ids ,block_size_m ,N_EXPERTS )
  cache2 =torch .empty ((num_tokens *TOP_K ,size_n ),device =x .device ,dtype =x .dtype )
  cache13 =torch .empty ((num_tokens *TOP_K *max (gemm1_n ,size_k ),),device =x .device ,dtype =x .dtype )
  cache1 =cache13 [:num_tokens *TOP_K *gemm1_n ].view (-1 ,gemm1_n )
  cache3 =cache13 [:num_tokens *TOP_K *size_k ].view (-1 ,size_k )
  common =dict (moe_block_size =block_size_m ,mul_topk_weights =False ,is_ep =True ,b_q_type =scalar_types .float4_e2m1f ,is_k_full =True ,use_atomic_add =False ,use_fp32_reduce =True ,is_zp_float =False )
  ws =bank ["workspace"]
  cache1 =moe_wna16_marlin_gemm (x ,cache1 ,bank ["w13"],None ,bank ["w13_s"],bank ["w13_gs"],None ,None ,None ,ws ,sorted_ids ,block_experts ,n_padded ,topk_weights ,top_k =TOP_K ,size_m =num_tokens ,size_n =gemm1_n ,size_k =size_k ,**common )
  silu_and_mul (cache1 .view (-1 ,gemm1_n ),cache2 ,expert_ids =local_ids .view (-1 ),expert_step =1 )
  y =moe_wna16_marlin_gemm (cache2 ,cache3 ,bank ["w2"],None ,bank ["w2_s"],bank ["w2_gs"],None ,None ,None ,ws ,sorted_ids ,block_experts ,n_padded ,topk_weights ,top_k =1 ,size_m =num_tokens *TOP_K ,size_n =size_k ,size_k =size_n ,**common ).view (num_tokens ,TOP_K ,size_k )
  out =torch .empty ((num_tokens ,size_k ),dtype =torch .bfloat16 ,device =x .device )
  _post_expert_kernel [(num_tokens ,)](y ,topk_weights ,local_ids ,state ["vec"]["post_expert_norm"],out ,POST_NORM_EPS ,N =size_k ,num_warps =8 )
  return out 
def _attention_lane_decode_split (data ,state ,cfg ,batch ,tokens ,hq ,hkv ,d ,dev ):
  "The lane's decode kernel (as _attn_run, unfused merge) on the q/k/v rows alone, while the\n    gate rows run on a side stream; the split combine then reads the gate from its own buffer."
  main_stream ,gate_stream =torch .cuda .current_stream (),state ["gate_stream"]
  qkv =_linear (data ["attn_input"],state ["w_qkv"],"qkv",state )
  gate_stream .wait_stream (main_stream )
  with torch .cuda .stream (gate_stream ):
    gate =_linear (data ["attn_input"],state ["w_gate"],"gate",state ,cnt ="gate_cnt")
  params =_attn_params (cfg ,data )
  kb =hkv //2 
  m =16 
  page =cfg ["page_size"]
  nsplit =max (1 ,min (params ["nsplit"],_cdiv (_n_max (cfg ,data )+1 ,32 )))
  nsp =triton .next_power_of_2 (nsplit )
  part_o =torch .empty ((batch *kb *nsplit *m ,64 ),dtype =torch .float32 ,device =dev )
  part_m =torch .empty ((batch *kb *nsplit *m ,),dtype =torch .float32 ,device =dev )
  part_l =torch .empty_like (part_m )
  out =torch .empty ((batch ,1 ,hq *64 ),dtype =torch .bfloat16 ,device =dev )
  scaled =cfg ["kv_scale"]!=1.0 
  score =cfg ["sm_scale"]*cfg ["qk_scale_factor"]*LOG2E 
  theta =float (cfg ["rope_theta"]or 1.0 )
  counter =_attn_counter (dev ,batch *kb )
  defs ={"FUSED":0 ,"HQ":hq ,"HKV":hkv ,"PS":page .bit_length ()-1 ,**_pgn (page ),"WINDOW":cfg ["window"],"ROPE":int (bool (cfg ["rope_theta"])),"SCALED":int (scaled ),"STAGES":params ["stages"],"NWARPS":params ["warps"],"NSPLIT":nsplit ,"PF":params ["pf"]}
  k =_attn_cuda_kernel (defs )
  smem =params ["warps"]*params ["stages"]*2 *32 *128 
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    k ((nsplit ,batch ,kb ),(32 *params ["warps"],),(_aptr (qkv ),_aptr (data ["k_cache"]),_aptr (data ["v_cache"]),_aptr (data ["page_table"]),_aptr (data ["seq_lens"]),_aptr (data ["cache_loc"]),_aptr (data ["k_scale"]),_aptr (data ["v_scale"]),_aptr (part_o ),_aptr (part_m ),_aptr (part_l ),_aptr (counter ),_aptr (out ),np .int32 (qkv .stride (0 )),np .int32 (data ["page_table"].stride (0 )),np .float32 (score ),np .float32 (theta )),shared_mem =smem )
  main_stream .wait_stream (gate_stream )
  if not torch .cuda .is_current_stream_capturing ():
    gate .record_stream (main_stream )
  _combine [(batch *kb *m ,)](part_o ,part_m ,part_l ,gate ,out ,data ["v_scale"],gate .stride (0 ),RMS_EPS ,NSPLIT =nsplit ,NSP =nsp ,RB =1 ,SC =min (nsp ,32 ),L =1 ,HQ =hq ,HKV =hkv ,SCALED =scaled ,GOFF =0 ,num_warps =2 ,launch_pdl =PDL )
  return out .view (tokens ,hq *d )
def _attention_fa3 (data ,state ,cfg ,batch ,length ,tokens ,hq ,hkv ,d ,dev ,scaled ):
  'q, k, v and output-gate rows from one projection on the fused weight, as the baseline computes\n    them (above our kernels\' ranges, its exact GEMM call); then QK-norm and attention (FA3).'
  qkv =_linear (data ["attn_input"],state ["dense"]["qkv_gate"],"qkv_gate",state )
  if qkv .stride (1 )!=1 :
    qkv =qkv .contiguous ()
  gate =qkv [:,hq *d +2 *hkv *d :]
  q8 =torch .empty ((tokens ,hq ,d ),dtype =FP8 ,device =dev )
  _qk_prep_kernel [(tokens ,)](qkv ,data ["positions"],data ["cache_loc"],state ["inv_freq"],q8 ,data ["k_cache"],data ["v_cache"],data ["k_scale"],data ["v_scale"],RMS_EPS ,ROPE =bool (cfg ["rope_theta"]),SCALED =scaled ,ROW =qkv .stride (0 ),num_warps =4 ,launch_pdl =PDL )
  window =cfg ["window"]
  descale ={}
  if scaled :
    descale =dict (k_descale =data ["k_scale"].reshape (1 ,1 ).expand (batch ,hkv ),v_descale =data ["v_scale"].reshape (1 ,1 ).expand (batch ,hkv ))
  out =flash_attn_with_kvcache (q =q8 ,k_cache =data ["k_cache"],v_cache =data ["v_cache"],page_table =data ["page_table"],cache_seqlens =data ["cache_seqlens"],cu_seqlens_q =data ["cu_seqlens_q"],max_seqlen_q =length ,softmax_scale =cfg ["sm_scale"]*cfg ["qk_scale_factor"],causal =True ,window_size =(window -1 ,0 )if window else (-1 ,-1 ),scheduler_metadata =data ["scheduler_metadata"],**descale )
  if isinstance (out ,tuple ):
    out =out [0 ]
  o =state ["o_norm_gate"](out .reshape (tokens ,hq *d ).to (torch .bfloat16 ),gate )
  return o 
NETWORK_TOP8 =True 
_SELECT_HAS_TOPK =hasattr (tl ,"topk")
@triton .jit 
def _routing_top8_kernel (ws_ptr ,bias_ptr ,ls_ptr ,ids_ptr ,wts_ptr ,lids_ptr ,T ,SPLITS :tl .constexpr ,MULT :tl .constexpr ,NATIVE :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,256 )
  sp =tl .arange (0 ,SPLITS )
  part =tl .load (ws_ptr +(sp [:,None ]*T +t )*256 +cols [None ,:])
  lg =tl .sum (part ,0 )
  scores =tl .sigmoid (lg *MULT )
  biased =scores +tl .load (bias_ptr +cols )
  bits =tl .where (biased ==0.0 ,0.0 ,biased ).to (tl .uint32 ,bitcast =True )
  flip =tl .where ((bits &0x80000000 )!=0 ,0xffffffff ,0x80000000 ).to (tl .uint32 )
  ordered =bits ^flip 
  keys =(ordered .to (tl .uint64 )<<32 )|(255 -cols ).to (tl .uint64 )
  slot =tl .arange (0 ,8 )
  if NATIVE :
    top =tl .topk (keys ,8 ,descending =True )
  else :
    top =tl .gather (tl .sort (keys ,descending =True ),slot ,axis =0 )
  ids =(255 -(top &0xffffffff ).to (tl .int32 )).to (tl .int32 )
  picked =tl .gather (scores ,ids ,axis =0 )
  wts =picked /(tl .sum (picked ,axis =0 )+1e-15 )
  ls =tl .load (ls_ptr )
  local =(ids -ls +256 )%256 
  lids =tl .where (local <32 ,local ,-1 )
  tl .store (ids_ptr +t *8 +slot ,ids )
  tl .store (wts_ptr +t *8 +slot ,wts )
  tl .store (lids_ptr +t *8 +slot ,lids )
def _select_routes (ws ,bias ,local_start ,ids ,wts ,lids ,tokens ,splits ,warps ):
  if NETWORK_TOP8 and tokens ==1 :
    _routing_top8_kernel [(tokens ,)](ws ,bias ,local_start ,ids ,wts ,lids ,tokens ,SPLITS =splits ,MULT =ROUTER_MULT ,NATIVE =_SELECT_HAS_TOPK ,num_warps =4 ,launch_pdl =PDL )
  else :
    _routing_kernel [(tokens ,)](ws ,bias ,local_start ,ids ,wts ,lids ,tokens ,SPLITS =splits ,MULT =ROUTER_MULT ,num_warps =warps ,launch_pdl =PDL )
_PXSRC =r"""

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(64) TMap { u64 opaque[16]; };

#define TOKN {TOKN}
#define NWG {NWG}
#define CS {CS}
#define NSX {NSX}
#define NSW {NSW}
#define OUT_FP32 {OUT_FP32}
#define REDG {REDG}
#define ROT {ROT}
#define WL {WL}
#define XB {XB}
#define XCP {XCP}
#define IP {IP}
#define NPW (1 + IP)
#define ZC {ZC}
#define EXW (NWG * 4 + NPW)
#define NT (NWG * 128 + NPW * 32 + ZC * 32)
#define ECAP {ECAP}
#define OCC {OCC}
#define SAFE_RS {SAFE_RS}
#define KG {KG}
#define XP {XP}   
#define ZD {ZD}

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* bar, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sm32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sm32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) {
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra WAIT_%=;\n }" :: "r"(sm32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TMap* map, int c0, int c1, u64* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(sm32(dst)), "l"((u64)map), "r"(c0), "r"(c1), "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, u32 bytes, u64* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ u64 sdesc(u32 addr) {
    // K-major, 128-byte swizzle: rows of 128 bytes, 8-row atoms 1024 bytes apart
    return (u64)((addr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}

{WGMMA}

__device__ __forceinline__ u32 hi_bytes(u32 c, u32 e0x4) {
    return ((c & 0x08080808u) << 4) | (c & 0x07070707u);  // raw high byte: zsym8 scales by 2^B
}
"""+_ZSYM_DEV +r"""
__device__ __forceinline__ void decode16(uint4 q, u32 z0, u32 z1, u32 e0x4, u32* p) {
    const u32 h0 = hi_bytes(z0 & 0x0F0F0F0Fu, e0x4), h1 = hi_bytes((z0 >> 4) & 0x0F0F0F0Fu, e0x4);
    const u32 h2 = hi_bytes(z1 & 0x0F0F0F0Fu, e0x4), h3 = hi_bytes((z1 >> 4) & 0x0F0F0F0Fu, e0x4);
    p[0] = __byte_perm(q.x, h0, 0x5140); p[1] = __byte_perm(q.x, h0, 0x7362);
    p[2] = __byte_perm(q.y, h1, 0x5140); p[3] = __byte_perm(q.y, h1, 0x7362);
    p[4] = __byte_perm(q.z, h2, 0x5140); p[5] = __byte_perm(q.z, h2, 0x7362);
    p[6] = __byte_perm(q.w, h3, 0x5140); p[7] = __byte_perm(q.w, h3, 0x7362);
    zsym8(p, e0x4);
}

extern "C" __global__ void
#if CS > 1 && !REDG
__cluster_dims__(CS, 1, 1)
#endif
__launch_bounds__(NT, OCC)
pxgemm(const __grid_constant__ TMap tmw, const __grid_constant__ TMap tmx, void* __restrict__ outp,
       float* __restrict__ ws, int* __restrict__ cnt, const unsigned char* __restrict__ wpk,
       const u16* __restrict__ xg, const unsigned char* __restrict__ e0p, const int* __restrict__ exc_off,
       const int* __restrict__ exc_pos, const float* __restrict__ exc_val, int M, int N, int K, int KX)
{
    constexpr int ROWS = 64 * NWG;
     
    constexpr int WT = KG * (ZC ? NWG * 6144 : ROWS * 128);
    constexpr int XT = XP * KG * TOKN * 128;          // x tile bytes per stage
    constexpr int XL = XP * KG * XB * 128;             
    constexpr int PRW = ROWS / CS;          // output rows each rank finishes
    constexpr int TS = (PRW % 32 == 4) ? PRW : PRW + ((36 - PRW % 32) % 32);  // token stride, = 4 mod 32
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (sm32(smem_raw) & 1023)) & 1023);
     
    unsigned char* xring = smem;
    unsigned char* wring = smem + NSX * XT;
    constexpr int DATA = NSX * XT + NSW * WT;
    constexpr int REDB = CS * TOKN * TS * 4;
    constexpr int BOFF = ((DATA > REDB ? DATA : REDB) + 15) / 16 * 16;
    u64* fullw = reinterpret_cast<u64*>(smem + BOFF);
    u64* emptyw = fullw + NSW;
    u64* fullx = emptyw + NSW;
    u64* emptyx = fullx + NSX;
    constexpr int EXO = BOFF + 16 * (NSX + NSW);
    constexpr int TPX = TOKN + 4;           // exct token stride
    float* exct = reinterpret_cast<float*>(smem + EXO);           
    int* epos_s = reinterpret_cast<int*>(exct + (ZC ? ROWS * TPX : 0));
    float* eval_s = reinterpret_cast<float*>(epos_s + (ZC ? ECAP : 0));

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rank = blockIdx.x % CS;
    const int row0 = (blockIdx.x / CS) * ROWS;
    const int nkt = K / (64 * KG);
    const int kt0 = rank * nkt / CS, kt1 = (rank + 1) * nkt / CS;
    const int nk = kt1 - kt0;
    // No startup arrive: the post-loop arrive+wait is the first cluster barrier.
    // It must finish before any CTA reuses a peer's ring as reduction storage.
    if (tid == 0) {
        for (int i = 0; i < NSW; ++i) { mbar_init(&fullw[i], 1); mbar_init(&emptyw[i], NWG * 4); }
         
        for (int i = 0; i < NSX; ++i) { mbar_init(&fullx[i], XCP ? 96 : 1); mbar_init(&emptyx[i], NWG * 4 + ZC); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmw) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmx) : "memory");
    }
     
#if ZC
    for (int idx = tid; idx < ROWS * TPX; idx += NT) exct[idx] = 0.f;
#endif
    __syncthreads();

    float acc[TOKN / 2];
#if ZC
    if (warp == EXW) {
        // exceptions, in step with the x ring: entries sorted by column, x read from the stage's
         
        const int mt = M < TOKN ? M : TOKN;
        const int e_beg = exc_off[blockIdx.x], e_cnt = exc_off[blockIdx.x + 1] - e_beg;
        for (int i = lane; i < e_cnt; i += 32) { epos_s[i] = exc_pos[e_beg + i]; eval_s[i] = exc_val[e_beg + i]; }
        __syncwarp();
        int ep = 0;
        for (int i = 0; i < nk / XP; ++i) {
            const int sx = i % NSX, lim = (i + 1) * 64 * KG * XP;
            int n_st = 0;
            for (;;) {
                const int e = ep + n_st + lane;
                const unsigned in = __ballot_sync(0xffffffffu, e < e_cnt && (epos_s[e < e_cnt ? e : 0] & 0xFFFF) < lim);
                n_st += __popc(in);
                if (in != 0xffffffffu) break;
            }
            mbar_wait(&fullx[sx], (i / NSX) & 1);
            const unsigned char* xs = xring + sx * XT;
            for (int p = lane; p < n_st * mt; p += 32) {
                const int e = ep + p / mt, tok = p % mt;
                const int pe = epos_s[e], col = (pe & 0xFFFF) - i * 64 * KG * XP;
                const int c = col % 64, kt = col / 64;
                const float xv = __uint_as_float(((u32)*reinterpret_cast<const u16*>(
                    xs + kt * TOKN * 128 + tok * 128 + (((c >> 3) ^ (tok & 7)) << 4) + (c & 7) * 2)) << 16);
                atomicAdd(&exct[(pe >> 16) * TPX + tok], xv * eval_s[e]);
            }
            ep += n_st;
            __syncwarp();
            if (lane == 0) mbar_arrive(&emptyx[sx]);
        }
    } else
#endif
    if (warp >= NWG * 4) {
#if IP
        if (warp == NWG * 4 && lane == 0) {
             
            for (int i = 0; i < nk; ++i) {
                const int st = i % NSW;
                if (i >= NSW) mbar_wait(&emptyw[st], ((i / NSW) - 1) & 1);
                mbar_expect_tx(&fullw[st], WT);
#pragma unroll
                for (int q = 0; q < NWG; ++q)
                    bulk_load(wring + st * WT + q * KG * 6144,
                              wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + i) * KG * 6144,
                              KG * 6144, &fullw[st]);
            }
        } else if (warp == NWG * 4 + 1 && lane == 0) {
            for (int pi = 0; pi < nk / XP; ++pi) {
                const int sx = pi % NSX;
                if (pi >= NSX) mbar_wait(&emptyx[sx], ((pi / NSX) - 1) & 1);
                mbar_expect_tx(&fullx[sx], XL);
#pragma unroll
                for (int gk = 0; gk < XP * KG; ++gk)
                    tma2d(xring + sx * XT + gk * TOKN * 128, &tmx,
                          ((kt0 + pi * XP) * KG + gk) * 64, 0, &fullx[sx]);
            }
        }
#else
        if (lane == 0) {
            for (int i = 0; i < nk; ++i) {
                 
                 
                if (i % XP == 0) {
                    const int pi = i / XP, sx = pi % NSX;
                    if (pi >= NSX) mbar_wait(&emptyx[sx], ((pi / NSX) - 1) & 1);
                    mbar_expect_tx(&fullx[sx], XL);
#pragma unroll
                    for (int gk = 0; gk < XP * KG; ++gk)
                        tma2d(xring + sx * XT + gk * TOKN * 128, &tmx,
                              ((kt0 + i) * KG + gk) * 64, 0, &fullx[sx]);
                }
                const int st = i % NSW;
                if (i >= NSW) mbar_wait(&emptyw[st], ((i / NSW) - 1) & 1);
                mbar_expect_tx(&fullw[st], WT);
#pragma unroll
                for (int q = 0; q < NWG; ++q)
                    bulk_load(wring + st * WT + q * KG * 6144,
                              wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + i) * KG * 6144,
                              KG * 6144, &fullw[st]);
            }
        }
#endif
        __syncwarp();
    } else {
        const int wg = warp >> 2;
#pragma unroll
        for (int j = 0; j < TOKN / 2; ++j) acc[j] = 0.f;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#if ZC
         
         
        const int wq = warp & 3, g = lane >> 2;
        const int grow = row0 + wg * 64 + wq * 16 + g;
        const u32 e0a = 0x00800080u * e0p[grow], e0b = 0x00800080u * e0p[grow + 8];
        u32 fa[KG][8], fb[KG][8];
        for (int i = 0; i < nk; ++i) {
            mbar_wait(&fullw[i % NSW], (i / NSW) & 1);
            if (i % XP == 0) mbar_wait(&fullx[(i / XP) % NSX], (i / (XP * NSX)) & 1);
#pragma unroll
            for (int gk = 0; gk < KG; ++gk) {
                const unsigned char* wb = wring + (i % NSW) * WT + (wg * KG + gk) * 6144 + wq * 1536 + lane * 16;
                const uint4 q = *reinterpret_cast<const uint4*>(wb);
                const uint4 q8 = *reinterpret_cast<const uint4*>(wb + 512);
                const uint4 z = *reinterpret_cast<const uint4*>(wb + 1024);
                decode16(q, z.x, z.y, e0a, fa[gk]);
                decode16(q8, z.z, z.w, e0b, fb[gk]);
            }
            if (XCP) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int gk = 0; gk < KG; ++gk) {
                const u64 dx = sdesc(sm32(xring + ((i / XP) % NSX) * XT + ((i % XP) * KG + gk) * TOKN * 128));
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    wgmma_rs(acc, fa[gk][2*t], fb[gk][2*t], fa[gk][2*t+1], fb[gk][2*t+1], dx + 2*t);
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            if (lane == 0) {
                mbar_arrive(&emptyw[i % NSW]);
                if (i % XP == XP - 1) mbar_arrive(&emptyx[(i / XP) % NSX]);
            }
        }
#else
        for (int i = 0; i < nk; ++i) {
            mbar_wait(&fullw[i % NSW], (i / NSW) & 1);
            mbar_wait(&fullx[i % NSX], (i / NSX) & 1);
#if XCP
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
            const u32 sa = sm32(wring + (i % NSW) * WT + wg * 8192), sx = sm32(xring + (i % NSX) * XT);
            const u64 da = sdesc(sa), dx = sdesc(sx);
#pragma unroll
            for (int s = 0; s < 4; ++s) wgmma(acc, da + 2 * s, dx + 2 * s);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            if (i > 0) {
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                if (lane == 0) { mbar_arrive(&emptyw[(i - 1) % NSW]); mbar_arrive(&emptyx[(i - 1) % NSX]); }
            }
        }
#endif
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    const int mt = M < TOKN ? M : TOKN;
#if ZC
    __syncthreads();  // exct complete
#define EXA(row, tok) exct[(row) * TPX + (tok)]
#else
#define EXA(row, tok) 0.f
#endif
#if REDG
     
     
     
    const int grp = blockIdx.x / CS;
    float* wsg = ws + (u64)grp * CS * TOKN * ROWS;
    if (warp < NWG * 4) {
        const int wg = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
        float* mine = wsg + (u64)rank * TOKN * ROWS;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = wg * 64 + w * 16 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < TOKN / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int tok = 8 * j + 2 * t + e;
                    if (tok < mt) __stcg(mine + tok * ROWS + row, acc[4 * j + 2 * h + e] + EXA(row, tok));
                }
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int old = atomicAdd(cnt + grp, 1);
        const int target = (old / CS + 1) * CS;
        int now;
        do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(now) : "l"(cnt + grp) : "memory"); } while (now - target < 0);
    }
    __syncthreads();
    for (int idx = tid; idx < PRW * mt; idx += NT) {
        const int prow = idx % PRW, tok = idx / PRW;
        const int row = rank * PRW + prow;
        float sum = 0.f;
#pragma unroll
        for (int v = 0; v < CS; ++v) sum += __ldcg(wsg + ((u64)v * TOKN + tok) * ROWS + row);
        const u64 o = (u64)tok * N + row0 + row;
#if OUT_FP32
        reinterpret_cast<float*>(outp)[o] = sum;
#else
        u32 bits = __float_as_uint(sum);
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));  // round to nearest even
        reinterpret_cast<u16*>(outp)[o] = (u16)(bits >> 16);
#endif
    }
#else
    // every CTA of the cluster is past its main loop before anyone writes into a ring
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
    float* red = reinterpret_cast<float*>(smem);  // [CS][TOKN][TS] partials, in the ring
    if (warp < NWG * 4) {
        const int wg = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = wg * 64 + w * 16 + g + 8 * h;
            const int dst = row / PRW, prow = row % PRW;
            float* base = red + (u64)rank * TOKN * TS + prow;
#if CS > 1
            u32 rbase;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbase) : "r"(sm32(base)), "r"(dst));
#endif
#pragma unroll
            for (int j = 0; j < TOKN / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int tok = 8 * j + 2 * t + e;
#if CS > 1
                    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rbase + (u32)(tok * TS) * 4), "f"(acc[4 * j + 2 * h + e] + EXA(row, tok)) : "memory");
#else
                    base[tok * TS] = acc[4 * j + 2 * h + e] + EXA(row, tok);
#endif
                }
            }
        }
    }
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
    for (int idx = tid; idx < PRW * mt; idx += NT) {
        const int prow = idx % PRW, tok = idx / PRW;
        float sum = 0.f;
#pragma unroll
        for (int v = 0; v < CS; ++v) sum += red[((u64)v * TOKN + tok) * TS + prow];
        const u64 o = (u64)tok * N + row0 + rank * PRW + prow;
#if OUT_FP32
        reinterpret_cast<float*>(outp)[o] = sum;
#else
        u32 bits = __float_as_uint(sum);
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));  // round to nearest even
        reinterpret_cast<u16*>(outp)[o] = (u16)(bits >> 16);
#endif
    }
#endif
}
"""
PX_ON =True 
PX_MASK =1 |4 
_PX_QKV ={"cs":8 ,"xp":2 ,"nx":2 ,"nw":2 ,"occ":3 ,"ecap":96 ,"sb":2 ,"pitch":0 }
_PX_POOL ={"cs":4 ,"xp":1 ,"nx":4 ,"nw":2 ,"occ":2 ,"ecap":96 ,"sb":2 ,"pitch":0 }
PX ={"qkv_gate":[(17 ,32 ,_PX_QKV )],"qkv_gate_sw":[(17 ,32 ,_PX_QKV )],"pooler":[(17 ,32 ,_PX_POOL )],}
_PX_KERNELS ={}
_PX_WARNED =set ()
def _px_source (sb ,pitch ):
  src =_PXSRC 
  old ='constexpr int TS = (PRW % 32 == 4) ? PRW : PRW + ((36 - PRW % 32) % 32);'
  assert src .count (old )==1 
  if pitch >=0 :
    src =src .replace (old ,f'constexpr int TS = PRW + {pitch};')
  if sb :
    old ='constexpr int BOFF = ((DATA > REDB ? DATA : REDB) + 15) / 16 * 16;'
    assert src .count (old )==1 
    src =src .replace (old ,'constexpr int BOFF = (DATA + REDB + 15) / 16 * 16;')
    old ='float* red = reinterpret_cast<float*>(smem);  // [CS][TOKN][TS] partials, in the ring'
    assert src .count (old )==1 
    src =src .replace (old ,'float* red = reinterpret_cast<float*>(smem + DATA); // dedicated [CS][TOKN][TS]')
  if sb ==2 :
    old =('// No startup arrive: the post-loop arrive+wait is the first cluster barrier.\n' '    // It must finish before any CTA reuses a peer\'s ring as reduction storage.')
    assert src .count (old )==1 
    src =src .replace (old ,'''
#if CS > 1
    // Establish peer shared-memory lifetime; no input data is published here.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
''')
    old =r'''// every CTA of the cluster is past its main loop before anyone writes into a ring
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif'''
    assert src .count (old )==1 
    src =src .replace (old ,'''// The reduction does not alias any operand, barrier, or exception storage.
#if CS > 1
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif''')
  return src 
def _px_smem (tokn ,p ):
  rows ,cs =64 ,p ["cs"]
  prw =rows //cs 
  pitch =p ["pitch"]
  ts =prw +pitch if pitch >=0 else (prw if prw %32 ==4 else prw +((36 -prw %32 )%32 ))
  data =p ["nx"]*p ["xp"]*2 *tokn *128 +p ["nw"]*2 *6144 
  red =cs *tokn *ts *4 
  storage =data +red if p ["sb"]else max (data ,red )
  return 1024 +(storage +15 )//16 *16 +16 *(p ["nx"]+p ["nw"])+rows *(tokn +4 )*4 +p ["ecap"]*8 
def _px_kernel (tokn ,p ):
  key =(tokn ,)+tuple (p [t ]for t in ("cs","xp","nx","nw","ecap","occ","sb","pitch"))+(ZD ,)
  k =_PX_KERNELS .get (key )
  if k is None :
    src =_px_source (p ["sb"],p ["pitch"]).replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    values =dict (TOKN =tokn ,NWG =1 ,CS =p ["cs"],XP =p ["xp"],NSX =p ["nx"],NSW =p ["nw"],KG =2 ,ECAP =p ["ecap"],OCC =p ["occ"],IP =0 ,OUT_FP32 =0 ,REDG =0 ,ROT =0 ,WL =1 ,XB =tokn ,XCP =0 ,ZC =1 ,SAFE_RS =1 ,ZD =ZD )
    for name ,val in values .items ():
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =_pdl_src (src ),options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("pxgemm")
    k .max_dynamic_shared_size_bytes =_px_smem (tokn ,p )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _PX_KERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
def _px_ok (p ,m ,n ,k ):
  cs ,xp ,nx ,nw =p ["cs"],p ["xp"],p ["nx"],p ["nw"]
  tokn =(m +7 )//8 *8 
  return (1 <=m <=32 and cs in (2 ,4 ,8 )and xp in (1 ,2 ,4 ,8 )and nx in (1 ,2 ,3 ,4 )and 1 <=nw <=4 and p ["occ"]in (1 ,2 ,3 ,4 )and 1 <=p ["ecap"]<=1024 and p ["sb"]in (0 ,1 ,2 )and p ["pitch"]in (-1 ,0 ,4 )and n %64 ==0 and k %(128 *cs *xp )==0 and k //(128 *cs )>=max (nw ,xp *nx )and _px_smem (tokn ,p )<=(227 //p ["occ"])*1024 )
def _px (x ,name ,g ,m ,n ,k ,p ):
  "The panel-X GEMM for this (layer, m) on w1z's planes, or None (then w1z runs)."
  if n !=g ["n"]or k !=g ["k"]or x .shape [1 ]!=k or not x .is_contiguous ()or x .data_ptr ()%16 :
    return None 
  exc =g ["exc"].get (p ["cs"])
  if exc is None or exc [1 ]>p ["ecap"]or not _px_ok (p ,m ,n ,k ):
    key =(name ,m )+tuple (sorted (p .items ()))
    if key not in _PX_WARNED :
      _PX_WARNED .add (key )
      print (f"px {name} m {m} {p}: not taken (exceptions {None if exc is None else exc[1]})",flush =True )
    return None 
  (off ,pos ,val ),_ =exc 
  tokn =(m +7 )//8 *8 
  kern =_px_kernel (tokn ,p )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tw =(ctypes .c_uint64 *16 )()
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (v )for v in (out .data_ptr (),0 ,0 ,g ["wz"].data_ptr (),x .data_ptr (),g ["e0"].data_ptr (),off .data_ptr (),pos .data_ptr (),val .data_ptr ())]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k ,k )]
  params =(ctypes .c_void_p *15 )(ctypes .addressof (tw ),taddr ,*[ctypes .addressof (v )for v in ptrs +ints ])
  _w1z_launch (kern ,(n //64 )*p ["cs"],192 ,_px_smem (tokn ,p ),params )
  del tbuf 
  return out 
_W1Z_PARENT =_w1z 
def _w1z (x ,name ,g ,m ,n ,k ):
  if PX_ON and (PX_MASK &_W1Z_BIT [name ]):
    p =next ((p for lo ,hi ,p in PX .get (name ,())if lo <=m <=hi ),None )
    if p is not None :
      out =_px (x ,name ,g ,m ,n ,k ,p )
      if out is not None :
        return out 
  return _W1Z_PARENT (x ,name ,g ,m ,n ,k )
def _px_compile (state ,table ):
  for name ,entries in table .items ():
    g =state .get ("w1z",{}).get (name )
    if g is None :
      continue 
    for lo ,hi ,p in entries :
      exc =g ["exc"].get (p ["cs"])
      if exc is None or exc [1 ]>p ["ecap"]:
        print (f"px {name} {p}: w1z keeps it (exception peak {None if exc is None else exc[1]})",flush =True )
        continue 
      for tokn in range ((lo +7 )//8 *8 ,hi +1 ,8 ):
        if _px_ok (p ,tokn ,g ["n"],g ["k"]):
          _px_kernel (tokn ,p )
_PX_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_PX_PARENT_PREPARE (weights )
  if PX_ON :
    _px_compile (state ,PX )
    torch .cuda .synchronize ()
  return state 
_NORMW_LOOP =r"""#if NORMW
    static_assert(PRW <= 32 && 32 % PRW == 0 && NT % 32 == 0, "NORMW: a token's PRW rows in one warp segment");
    for (int b0 = warp * 32; b0 < PRW * mt; b0 += NT) {
        const int idx = b0 + lane;
        const bool live = idx < PRW * mt;
        const int prow = idx % PRW, tok = live ? idx / PRW : 0;
        float sum = 0.f;
#pragma unroll
        for (int v = 0; v < CS; ++v) sum += red[((u64)v * TOKN + tok) * TS + prow];
        u32 bits = __float_as_uint(sum);
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(bits) : "f"(__uint_as_float(bits)));  // round to nearest even
        const float pv = __uint_as_float((bits >> 16) << 16);
        u32 yb = __float_as_uint(pv * (1.f + __uint_as_float(((u32)nwv) << 16)));
        asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.u32.u16 %0, h; shl.b32 %0, %0, 16; }" : "=r"(yb) : "f"(__uint_as_float(yb)));
        if (live) reinterpret_cast<u16*>(outp)[(u64)tok * N + row0 + rank * PRW + prow] = (u16)(yb >> 16);
        float sq = live ? pv * pv : 0.f;
#pragma unroll
        for (int o = PRW / 2; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (live && prow == 0) atomicAdd(xss + (u64)tok * xst, sq);
    }
#else
"""
_NORMW_ARGS =", const u16* __restrict__ nw, float* __restrict__ xss, int xst)\n{"
_NORMW_NWV ='''    const int nk = kt1 - kt0;
#if NORMW
    // the norm weight of the column this lane stores in the epilogue (prow = lane % PRW), loaded before the
    // K loop so its DRAM latency is not in the tail
    unsigned short nwv;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(nwv) : "l"(nw + row0 + rank * PRW + (lane % PRW)));
#endif
'''
def _normw_src (src ,sig ):
  head =("    for (int idx = tid; idx < PRW * mt; idx += NT) {\n" "        const int prow = idx % PRW, tok = idx / PRW;\n" "        float sum = 0.f;\n#pragma unroll\n" "        for (int v = 0; v < CS; ++v) sum += red[((u64)v * TOKN + tok) * TS + prow];\n")
  for old in (head ,"#define ZD {ZD}\n","    const int nk = kt1 - kt0;\n",sig +")\n{"):
    assert src .count (old )==1 ,old 
  i =src .index (head )
  j =src .index ("\n    }\n",i )+len ("\n    }\n")
  src =src [:i ]+_NORMW_LOOP +src [i :j ]+"#endif\n"+src [j :]
  src =src .replace ("#define ZD {ZD}\n","#define ZD {ZD}\n#define NORMW 1\n")
  src =src .replace ("    const int nk = kt1 - kt0;\n",_NORMW_NWV )
  return src .replace (sig +")\n{",sig +_NORMW_ARGS )
_W1ZSRC_N =_normw_src (_W1ZSRC ,"const float* __restrict__ exc_val, int M, int N, int K,\n        const u16* __restrict__ xg")
_W1ZN_KERNELS ={}
_PXN_KERNELS ={}
def _w1zn_kernel (tokn ,cs ,ns ,ecap ,occ ,sb ):
  key =(tokn ,cs ,ns ,ecap ,occ ,W1Z_KG ,sb ,ZD ,W1Z_EXG if tokn <=W1Z_EXG_MAX_M else 0 )
  k =_W1ZN_KERNELS .get (key )
  if k is None :
    src =_W1ZSRC_N .replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    for name ,val in zip (("TOKN","CS","NS","ECAP","OCC","KG","SB","ZD","EXG"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =_pdl_src (src ),options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("w1zgemm")
    k .max_dynamic_shared_size_bytes =_w1z_smem (tokn ,cs ,ns ,ecap ,W1Z_KG ,sb )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _W1ZN_KERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
def _pxn_kernel (tokn ,p ):
  key =(tokn ,)+tuple (p [t ]for t in ("cs","xp","nx","nw","ecap","occ","sb","pitch"))+(ZD ,)
  k =_PXN_KERNELS .get (key )
  if k is None :
    src =_normw_src (_px_source (p ["sb"],p ["pitch"]),"const float* __restrict__ exc_val, int M, int N, int K, int KX")
    src =src .replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    values =dict (TOKN =tokn ,NWG =1 ,CS =p ["cs"],XP =p ["xp"],NSX =p ["nx"],NSW =p ["nw"],KG =2 ,ECAP =p ["ecap"],OCC =p ["occ"],IP =0 ,OUT_FP32 =0 ,REDG =0 ,ROT =0 ,WL =1 ,XB =tokn ,XCP =0 ,ZC =1 ,SAFE_RS =1 ,ZD =ZD )
    for name ,val in values .items ():
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =_pdl_src (src ),options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("pxgemm")
    k .max_dynamic_shared_size_bytes =_px_smem (tokn ,p )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _PXN_KERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
def _normw_ok (g ,x ,m ,n ,k ,p ):
  return (n ==g ["n"]and k ==g ["k"]and x .shape [1 ]==k and x .is_contiguous ()and x .data_ptr ()%16 ==0 and 64 %p ["cs"]==0 and 64 //p ["cs"]<=32 )
def _w1z_pnfm (x ,g ,m ,n ,k ,p ,nw_vec ,xss ,xst ):
  'w1z with the NORMW epilogue, or None for a shape or config it was not built for.'
  exc =g ["exc"].get (p ["cs"])
  if not _normw_ok (g ,x ,m ,n ,k ,p )or exc is None or exc [1 ]>p ["ecap"]or not _w1z_ok (p ,m ,n ,k ):
    return None 
  (off ,pos ,val ),_ =exc 
  tokn =((m +7 )//8 )*8 
  cs ,ns ,ecap ,occ =p ["cs"],p ["ns"],p ["ecap"],p ["occ"]
  sb =_w1z_sb (p ,m ,n ,k )
  kern =_w1zn_kernel (tokn ,cs ,ns ,ecap ,occ ,sb )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (t .data_ptr ())for t in (out ,g ["wz"],g ["e0"],off ,pos ,val )]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k )]
  tail =[ctypes .c_uint64 (x .data_ptr ()),ctypes .c_uint64 (nw_vec .data_ptr ()),ctypes .c_uint64 (xss .data_ptr ()),ctypes .c_int32 (xst )]
  params =(ctypes .c_void_p *14 )(taddr ,*[ctypes .addressof (v )for v in ptrs +ints +tail ])
  _w1z_launch (kern ,(n //64 )*cs ,192 ,_w1z_smem (tokn ,cs ,ns ,ecap ,sb =sb ),params )
  del tbuf 
  return out 
def _px_pnfm (x ,g ,m ,n ,k ,p ,nw_vec ,xss ,xst ):
  'PX with the NORMW epilogue, or None for a shape or config it was not built for.'
  exc =g ["exc"].get (p ["cs"])
  if not _normw_ok (g ,x ,m ,n ,k ,p )or exc is None or exc [1 ]>p ["ecap"]or not _px_ok (p ,m ,n ,k ):
    return None 
  (off ,pos ,val ),_ =exc 
  tokn =(m +7 )//8 *8 
  kern =_pxn_kernel (tokn ,p )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tw =(ctypes .c_uint64 *16 )()
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (v )for v in (out .data_ptr (),0 ,0 ,g ["wz"].data_ptr (),x .data_ptr (),g ["e0"].data_ptr (),off .data_ptr (),pos .data_ptr (),val .data_ptr ())]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k ,k )]
  tail =[ctypes .c_uint64 (nw_vec .data_ptr ()),ctypes .c_uint64 (xss .data_ptr ()),ctypes .c_int32 (xst )]
  params =(ctypes .c_void_p *18 )(ctypes .addressof (tw ),taddr ,*[ctypes .addressof (v )for v in ptrs +ints +tail ])
  _w1z_launch (kern ,(n //64 )*p ["cs"],192 ,_px_smem (tokn ,p ),params )
  del tbuf 
  return out 
_PNFM_W1Z ={"cs":4 ,"ns":3 ,"ecap":128 ,"occ":2 }
PNFM_TC =[(2 ,8 ,"w1z",_PNFM_W1Z ),(17 ,32 ,"px",_PX_POOL )]
_PNFM_SWEEP_TC =[(9 ,16 ,"w1z",_PNFM_W1Z ),(17 ,32 ,"w1z",_PNFM_W1Z )]
PNFM_TC_SWEEP =False 
def _pooler_pnfm_tc (x ,state ,nw_vec ,xss ,m ,n ,k ,xst ):
  e =next (((kind ,p )for lo ,hi ,kind ,p in PNFM_TC if lo <=m <=hi ),None )
  g =state .get ("w1z",{}).get ("pooler")
  if e is None or g is None or nw_vec .dtype !=torch .bfloat16 or not nw_vec .is_contiguous ()or nw_vec .numel ()!=n :
    return None 
  kind ,p =e 
  if kind =="px":
    return _px_pnfm (x ,g ,m ,n ,k ,p ,nw_vec ,xss ,xst )
  return _w1z_pnfm (x ,g ,m ,n ,k ,p ,nw_vec ,xss ,xst )
_PNFM_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_PNFM_PARENT_PREPARE (weights )
  g =state .get ("w1z",{}).get ("pooler")
  if g is not None :
    table =PNFM_TC +(_PNFM_SWEEP_TC if PNFM_TC_SWEEP else [])
    for lo ,hi ,kind ,p in table :
      for tokn in range (((lo +7 )//8 )*8 ,hi +1 ,8 ):
        if kind =="px"and _px_ok (p ,tokn ,g ["n"],g ["k"]):
          _pxn_kernel (tokn ,p )
        elif kind =="w1z"and _w1z_ok (p ,tokn ,g ["n"],g ["k"]):
          _w1zn_kernel (tokn ,p ["cs"],p ["ns"],p ["ecap"],p ["occ"],_w1z_sb (p ,tokn ,g ["n"],g ["k"]))
    torch .cuda .synchronize ()
  return state 
W1Z8_MASK =1 |4 
W1Z ["qkv_gate"]=[(2 ,8 ,_W1Z_QKVP )]+W1Z ["qkv_gate"]
W1Z ["pooler"]=[(2 ,8 ,{"cs":4 ,"ns":3 ,"ecap":128 ,"occ":2 })]+W1Z ["pooler"]
_W1Z8_PARENT =_w1z 
def _w1z (x ,name ,g ,m ,n ,k ):
  if m <=8 and not (W1Z8_MASK &_W1Z_BIT [name ]):
    return None 
  return _W1Z8_PARENT (x ,name ,g ,m ,n ,k )
QPD_MODE =2 
QPD_MIN ,QPD_MAX =2 ,32 
_QPD_KERNELS ={}
_QPD_TRIGGER ='asm volatile("griddepcontrol.launch_dependents;" ::: "memory");'
def _qpd_for (name ,m ):
  return QPD_MODE if name in ("qkv_gate","qkv_gate_sw")and QPD_MIN <=m <=QPD_MAX else 0 
def _qpd_source (src ,family ,mode ):
  assert mode in (0 ,1 ,2 ,3 ,4 )
  assert src .count (_QPD_TRIGGER )==1 
  if mode ==0 :
    return src 
  src =src .replace (_QPD_TRIGGER ,'')
  if mode ==4 :
    return src 
  if family =='fz':
    if mode in (1 ,2 ):
      old ='        z[j] = ldz(zp + j * NT);'
      at ='LD - 1'if mode ==1 else '(LD - 1) / 2'
      new =old +'\n        if (j == '+at +') '+_QPD_TRIGGER 
    else :
      old ='    // x * original for the exceptions (stored as Z, decoded to 0)'
      new ='    '+_QPD_TRIGGER +'\n'+old 
  elif family =='w1z':
    if mode in (1 ,2 ):
      old ='                                  wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + j) * KG * 6144, KG * 6144, &fullw[st]);'
      at ='nk - 1'if mode ==1 else '(nk - 1) / 2'
      new =old +'\n                    if (j == '+at +') '+_QPD_TRIGGER 
    else :
      old ='    __syncthreads();  // exct complete'
      new =old +'\n    '+_QPD_TRIGGER 
  elif family =='px':
    if mode in (1 ,2 ):
      old ='                              KG * 6144, &fullw[st]);\n            }\n        }\n#endif'
      at ='nk - 1'if mode ==1 else '(nk - 1) / 2'
      new ='                              KG * 6144, &fullw[st]);\n                if (i == '+at +') '+_QPD_TRIGGER +'\n            }\n        }\n#endif'
    else :
      old ='    __syncthreads();  // exct complete'
      new =old +'\n    '+_QPD_TRIGGER 
  else :
    raise ValueError (family )
  assert src .count (old )==1 ,(family ,mode ,old ,src .count (old ))
  return src .replace (old ,new )
_qpd_fz_parent =_fz_kernel 
_qpd_w1z_parent =_w1z_kernel 
_qpd_px_parent =_px_kernel 
_qpd_fz_prepare_parent =_fz_prepare 
def _w1z_kernel (tokn ,cs ,ns ,ecap ,occ ,kg =W1Z_KG ,sb =0 ,qpd =0 ):
  if qpd ==0 :
    return _qpd_w1z_parent (tokn ,cs ,ns ,ecap ,occ ,kg ,sb )
  key =(tokn ,cs ,ns ,ecap ,occ ,kg ,sb ,ZD ,W1Z_EXG if tokn <=W1Z_EXG_MAX_M else 0 )
  cache_key =('w1z',qpd )+key 
  k =_QPD_KERNELS .get (cache_key )
  if k is None :
    src =_W1ZSRC .replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    for name ,val in zip (("TOKN","CS","NS","ECAP","OCC","KG","SB","ZD","EXG"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =_qpd_source (_pdl_src (src ),'w1z',qpd ),options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("w1zgemm")
    k .max_dynamic_shared_size_bytes =_w1z_smem (tokn ,cs ,ns ,ecap ,kg ,sb )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _QPD_KERNELS [cache_key ]=k =(k ,int (fn .ptr ))
  return k 
def _px_kernel (tokn ,p ,qpd =0 ):
  if qpd ==0 :
    return _qpd_px_parent (tokn ,p )
  key =(tokn ,)+tuple (p [t ]for t in ("cs","xp","nx","nw","ecap","occ","sb","pitch"))+(ZD ,)
  cache_key =('px',qpd )+key 
  k =_QPD_KERNELS .get (cache_key )
  if k is None :
    src =_px_source (p ["sb"],p ["pitch"]).replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    values =dict (TOKN =tokn ,NWG =1 ,CS =p ["cs"],XP =p ["xp"],NSX =p ["nx"],NSW =p ["nw"],KG =2 ,ECAP =p ["ecap"],OCC =p ["occ"],IP =0 ,OUT_FP32 =0 ,REDG =0 ,ROT =0 ,WL =1 ,XB =tokn ,XCP =0 ,ZC =1 ,SAFE_RS =1 ,ZD =ZD )
    for name ,val in values .items ():
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =_qpd_source (_pdl_src (src ),'px',qpd ),options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("pxgemm")
    k .max_dynamic_shared_size_bytes =_px_smem (tokn ,p )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _QPD_KERNELS [cache_key ]=k =(k ,int (fn .ptr ))
  return k 
def _W1Z_PARENT (x ,name ,g ,m ,n ,k ):
  'The skinny compressed WGMMA for this (layer, m), or None for a shape it was not built for.'
  p =next ((p for lo ,hi ,p in W1Z [name ]if lo <=m <=hi ),None )
  if p is not None and _W1Z_BIT [name ]==4 and W1Z_QKV_PICK :
    p =W1Z_QKV_VARIANTS [W1Z_QKV_PICK ]
  if p is None or n !=g ["n"]or k !=g ["k"]or x .shape [1 ]!=k or not x .is_contiguous ()or x .data_ptr ()%16 :
    return None 
  exc =g ["exc"].get (p ["cs"])
  if exc is None or exc [1 ]>p ["ecap"]or not _w1z_ok (p ,m ,n ,k ):
    key =(name ,m ,p ["cs"],p ["ns"],p ["occ"])
    if key not in _W1Z_WARNED :
      _W1Z_WARNED .add (key )
      print (f"w1z {name} m {m} {p}: not taken (exceptions {None if exc is None else exc[1]})",flush =True )
    return None 
  (off ,pos ,val ),_ =exc 
  tokn =((m +7 )//8 )*8 
  cs ,ns ,ecap ,occ =p ["cs"],p ["ns"],p ["ecap"],p ["occ"]
  sb =_w1z_sb (p ,m ,n ,k )
  kern =_w1z_kernel (tokn ,cs ,ns ,ecap ,occ ,sb =sb ,qpd =_qpd_for (name ,m ))
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (t .data_ptr ())for t in (out ,g ["wz"],g ["e0"],off ,pos ,val )]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k )]
  xgp =ctypes .c_uint64 (x .data_ptr ())
  params =(ctypes .c_void_p *11 )(taddr ,*[ctypes .addressof (v )for v in ptrs +ints +[xgp ]])
  _w1z_launch (kern ,(n //64 )*cs ,192 ,_w1z_smem (tokn ,cs ,ns ,ecap ,sb =sb ),params )
  del tbuf 
  return out 
def _px (x ,name ,g ,m ,n ,k ,p ):
  "The panel-X GEMM for this (layer, m) on w1z's planes, or None (then w1z runs)."
  if n !=g ["n"]or k !=g ["k"]or x .shape [1 ]!=k or not x .is_contiguous ()or x .data_ptr ()%16 :
    return None 
  exc =g ["exc"].get (p ["cs"])
  if exc is None or exc [1 ]>p ["ecap"]or not _px_ok (p ,m ,n ,k ):
    key =(name ,m )+tuple (sorted (p .items ()))
    if key not in _PX_WARNED :
      _PX_WARNED .add (key )
      print (f"px {name} m {m} {p}: not taken (exceptions {None if exc is None else exc[1]})",flush =True )
    return None 
  (off ,pos ,val ),_ =exc 
  tokn =(m +7 )//8 *8 
  kern =_px_kernel (tokn ,p ,qpd =_qpd_for (name ,m ))
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tw =(ctypes .c_uint64 *16 )()
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (v )for v in (out .data_ptr (),0 ,0 ,g ["wz"].data_ptr (),x .data_ptr (),g ["e0"].data_ptr (),off .data_ptr (),pos .data_ptr (),val .data_ptr ())]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k ,k )]
  params =(ctypes .c_void_p *15 )(ctypes .addressof (tw ),taddr ,*[ctypes .addressof (v )for v in ptrs +ints ])
  _w1z_launch (kern ,(n //64 )*p ["cs"],192 ,_px_smem (tokn ,p ),params )
  del tbuf 
  return out 
_qpd_parent_prepare =prepare 
def prepare (weights ):
  state =_qpd_parent_prepare (weights )
  for name in ('qkv_gate','qkv_gate_sw'):
    g =state .get ('w1z',{}).get (name )
    if g is None :
      continue 
    for lo ,hi ,p in W1Z [name ]:
      exc =g ['exc'].get (p ['cs'])
      if exc is None or exc [1 ]>p ['ecap']:
        continue 
      for m in range ((lo +7 )//8 *8 ,hi +1 ,8 ):
        sb =_w1z_sb (p ,m ,g ['n'],g ['k'])
        if _w1z_ok (p ,m ,g ['n'],g ['k']):
          for mode in (2 ,):
            _w1z_kernel (m ,p ['cs'],p ['ns'],p ['ecap'],p ['occ'],sb =sb ,qpd =mode )
    for lo ,hi ,p in PX .get (name ,()):
      exc =g ['exc'].get (p ['cs'])
      if exc is None or exc [1 ]>p ['ecap']:
        continue 
      for m in range ((lo +7 )//8 *8 ,hi +1 ,8 ):
        if _px_ok (p ,m ,g ['n'],g ['k']):
          for mode in (2 ,):
            _px_kernel (m ,p ,qpd =mode )
  return state 
_qpd_source_large =_qpd_source 
def _qpd_source (src ,family ,mode ):
  if family !='pzh':
    return _qpd_source_large (src ,family ,mode )
  assert mode in (0 ,1 ,2 ,3 ,4 )
  assert src .count (_QPD_TRIGGER )==1 
  if mode ==0 :
    return src 
  src =src .replace (_QPD_TRIGGER ,'')
  if mode ==4 :
    return src 
  if mode in (1 ,2 ):
    old ='        }\n#pragma unroll\n        for (int u = 0; u < U; ++u) {\n            const int ci = (bt * U + u) * WK + s;'
    at ='(NB > 1 ? NB - 2 : 0)'if mode ==1 else '(NB > 3 ? NB / 2 - 2 : 0)'
    new ='        }\n        if (bt == '+at +') '+_QPD_TRIGGER +'\n#pragma unroll\n        for (int u = 0; u < U; ++u) {\n            const int ci = (bt * U + u) * WK + s;'
  else :
    old ='    float* mine = red + warp * 16 * TOK;'
    new ='    '+_QPD_TRIGGER +'\n'+old 
  assert src .count (old )==1 
  return src .replace (old ,new )
_qpd_pzh_parent =_pzhkernel 
def _pzhkernel (t_tiles ,nw ,rw ,cs ,u ,kc ,ecap ,live ,qpd =0 ):
  if qpd ==0 :
    return _qpd_pzh_parent (t_tiles ,nw ,rw ,cs ,u ,kc ,ecap ,live )
  key =(t_tiles ,nw ,rw ,cs ,u ,kc ,ecap ,live ,ZD )
  cache_key =('pzh',qpd )+key 
  if cache_key not in _QPD_KERNELS :
    src =_pzh_src ()
    for name ,val in zip (("T_TILES","NW","RW","CS","U","KC","ECAP","LIVE","ZD"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    kern =_PDLKernel (cupy .RawKernel (_qpd_source (_pdl_src (src ),'pzh',qpd ),"pzhgemv",options =("--std=c++17",)))
    smem =_pzhsmem (t_tiles ,nw ,rw ,cs ,kc ,ecap )
    if smem >48 *1024 :
      kern .max_dynamic_shared_size_bytes =smem 
    _QPD_KERNELS [cache_key ]=kern 
  return _QPD_KERNELS [cache_key ]
def _pzhgemv (x ,g ,name ,hdr ,out ,m ,n ,k ,p ):
  t_tiles =(m +7 )//8 
  nw ,rw ,cs ,u =p ["nw"],p ["rw"],p ["cs"],p ["u"]
  kc =k //cs 
  ecap ,h =hdr 
  kern =_pzhkernel (t_tiles ,nw ,rw ,cs ,u ,kc ,ecap ,int (p .get ("live",0 )),qpd =_qpd_for (name ,m ))
  stream =cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream )
  with stream :
    kern (((n //(16 *rw ))*cs ,),(nw *32 ,),(np .uint64 (x .data_ptr ()),np .uint64 (g ["pz"][name ].data_ptr ()),np .uint64 (g ["z_all"][name ]["e0"].data_ptr ()),np .uint64 (h .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (m ),np .int32 (n ),np .int32 (k ),np .uint64 (0 ),np .uint64 (0 ),np .int32 (0 )),shared_mem =_pzhsmem (t_tiles ,nw ,rw ,cs ,kc ,ecap ))
  return out 
_qpd_large_prepare =prepare 
def prepare (weights ):
  state =_qpd_large_prepare (weights )
  g =state .get ('g16')
  if g is not None :
    for name in ('qkv_gate','qkv_gate_sw'):
      if name not in g .get ('z_all',{}):
        continue 
      k =g ['z_all'][name ]['k']
      for bound ,(impl ,p )in _gemv16_cfgs (name ):
        hdr =g ['pzh'].get ((name ,p ['rw'],p ['cs']))
        if impl =='pzh'and hdr is not None :
          for mode in (2 ,):
            _pzhkernel (1 ,p ['nw'],p ['rw'],p ['cs'],p ['u'],k //p ['cs'],hdr [0 ],int (p .get ('live',0 )),qpd =mode ).compile ()
  return state 
MOE1_FLAGS =(MOE1_FLAGS &~248 )|(12 <<4 )
ROUTEPACK_MODE =2 
_routepack_original_router =_router_cuda_kernel 
_ROUTEPACK_KERNELS ={}
def _router_cuda_kernel (tt ,fuse =0 ):
  pack =int (ROUTEPACK_MODE >0 and tt ==1 and fuse >0 )
  if not pack :
    return _routepack_original_router (tt ,fuse )
  key =(tt ,ROUTER_PREW ,fuse ,pack )
  if key not in _ROUTEPACK_KERNELS :
    src =(_ROUTEPACK_SRC .replace ("{ROUTEPACK}",str (pack )).replace ("{TT}",str (tt )).replace ("{PREW}",str (ROUTER_PREW )).replace ("{FUSE}",str (fuse )))
    if not ROUTER_PREW :
      src =_pdl_src (src )
    _ROUTEPACK_KERNELS [key ]=_PDLKernel (cupy .RawKernel (src ,"router_gemv_f32",options =("--std=c++17",)))
  return _ROUTEPACK_KERNELS [key ]
def _router1_fused (x ,local_start ,state ,ws ):
  'One token: logits, top 8, weights and local ids from one kernel (its last CTA routes).'
  dev =x .device 
  ids =torch .empty ((1 ,TOP_K ),dtype =torch .int32 ,device =dev )
  wts =torch .empty ((1 ,TOP_K ),dtype =torch .float32 ,device =dev )
  lids =torch .empty ((1 ,32 if ROUTEPACK_MODE else TOP_K ),dtype =torch .int32 ,device =dev )[:,:TOP_K ]
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    _router_cuda_kernel (1 ,ROUTER1_FUSED )((N_EXPERTS //32 ,HIDDEN //256 ),(256 ,),(np .uint64 (x .data_ptr ()),np .uint64 (state ["router"].data_ptr ()),np .uint64 (ws .data_ptr ()),np .int32 (1 ),np .uint64 (state ["router_ctr"].data_ptr ()),np .uint64 (state ["router_bias"].data_ptr ()),np .uint64 (local_start .data_ptr ()),np .uint64 (ids .data_ptr ()),np .uint64 (wts .data_ptr ()),np .uint64 (lids .data_ptr ())))
  return ids ,wts ,lids 
ROUTEPACK_MODE =4 
ROUTEPACK_MODE =2 
DMOE_SRC =r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string>
namespace dmoe {
constexpr int K = 4096, UNIT = 9216;
__device__ __forceinline__ void trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ uint32_t mullo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{ .reg .b16 l,h; .reg .b32 t; mov.b32 {l,h}, %2; mov.b32 t,{l,l}; fma.rn.bf16x2 %0,%1,t,%3; }"
    : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u)); return d;
}
__device__ __forceinline__ uint32_t mulhi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{ .reg .b16 l,h; .reg .b32 t; mov.b32 {l,h}, %2; mov.b32 t,{h,h}; fma.rn.bf16x2 %0,%1,t,%3; }"
    : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u)); return d;
}
__device__ __forceinline__ void dq(uint32_t w, uint32_t s, uint32_t* a) {
  const uint32_t m=0x81c081c0u;
  a[0]=mullo(w&m,s);
  const uint32_t v=__funnelshift_l(w,w,10);
  a[1]=mulhi(v&m,s);
  a[2]=mullo((v<<3)&m,s);
  a[3]=mulhi(((w&0x001b001bu)*0x1084u)&m,s);
}
__device__ __forceinline__ void mma(float* c,const uint32_t* a,uint32_t b0,uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
struct WStage { uint2 sf; uint4 w[4]; };
__device__ __forceinline__ WStage load_stage(const uint8_t* unit, int rt, int lane) {
  WStage v;
  const uint8_t* sf=unit+8192+((rt%4)*32+lane)*8;
  asm volatile("ld.global.v2.u32 {%0,%1},[%2];" : "=r"(v.sf.x),"=r"(v.sf.y) : "l"(sf) : "memory");
#pragma unroll
  for(int cc=0;cc<4;++cc) {
    const uint8_t* wp=unit+(((rt%4)*4+cc)*32+lane)*16;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];"
      : "=r"(v.w[cc].x),"=r"(v.w[cc].y),"=r"(v.w[cc].z),"=r"(v.w[cc].w)
      : "l"(wp) : "memory");
  }
  return v;
}
__device__ __forceinline__ void consume_stage(const WStage& v, const __nv_bfloat16* sx,
                                             int st,int q,float (&tc)[4][4]) {
#pragma unroll
  for(int cc=0;cc<4;++cc) {
    uint32_t words[4]={v.w[cc].x,v.w[cc].y,v.w[cc].z,v.w[cc].w};
    uint32_t src=cc<2?v.sf.x:v.sf.y;
    uint32_t s=__byte_perm(src,0u,(cc&1)?0x4342:0x4140)*16u+0x77807780u;
#pragma unroll
    for(int j=0;j<4;++j) {
      uint32_t a[4];dq(words[j],s,a);
      int k=st*256+cc*64+q*16+j*4;
      uint2 b=*reinterpret_cast<const uint2*>(sx+k);
      mma(tc[j],a,b.x,b.y);
    }
  }
}
 
 
struct XStage { uint2 lo, hi; };
__device__ __forceinline__ XStage load_xstage(const __nv_bfloat16* x,int st,int lane) {
  int q=lane&3,g=lane>>2;
  const __nv_bfloat16* xp=x+st*256+(g>>2)*64+q*16+(g&3)*4;
  XStage b;
  asm volatile("ld.global.cg.v2.u32 {%0,%1},[%2];" : "=r"(b.lo.x),"=r"(b.lo.y) : "l"(xp) : "memory");
  asm volatile("ld.global.cg.v2.u32 {%0,%1},[%2];" : "=r"(b.hi.x),"=r"(b.hi.y) : "l"(xp+128) : "memory");
  return b;
}
__device__ __forceinline__ void consume_coop(const WStage& v,const XStage& b,int q,float (&tc)[4][4]) {
#pragma unroll
  for(int cc=0;cc<4;++cc) {
    uint32_t words[4]={v.w[cc].x,v.w[cc].y,v.w[cc].z,v.w[cc].w};
    uint32_t src=cc<2?v.sf.x:v.sf.y;
    uint32_t s=__byte_perm(src,0u,(cc&1)?0x4342:0x4140)*16u+0x77807780u;
    uint2 mine=cc<2?b.lo:b.hi;
#pragma unroll
    for(int j=0;j<4;++j) {
      uint32_t a[4];dq(words[j],s,a);
      int source=((cc&1)*4+j)*4+q;
      uint32_t b0=__shfl_sync(0xffffffffu,mine.x,source);
      uint32_t b1=__shfl_sync(0xffffffffu,mine.y,source);
      mma(tc[j],a,b0,b1);
    }
  }
}
struct Params {
  const uint8_t* w;
  const float* gs;
  const __nv_bfloat16* x;
  const int* ids;
  const __nv_bfloat16* nw;   
  __nv_bfloat16* inter;
  float* y;
  float* ss;
  int* po;
  int e0, ne, topk, flags, gy;
  const __nv_bfloat16* pw;   
  float eps;
};
__device__ __forceinline__ int nth_bit(unsigned m, int n) {
  for(int i=0;i<n;++i) m&=m-1;
  return __ffs(m)-1;
}
 
 
 
template<int MODE, int NW, int KS, bool SXF=false, bool XC=false>
__global__ __launch_bounds__(NW*32) void gemv(Params p) {
  static_assert(!(SXF && XC), "one activation path");
  constexpr int TILES=NW/KS;
  __shared__ __nv_bfloat16 sx[XC?8:K];
  __shared__ float part[TILES][KS][16];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const bool late=MODE==1 && (p.flags&2), pre=!SXF && MODE==2 && (p.flags&4);
  if(!late) trigger();
  if(!pre) wait();
  if(late) trigger();
   
  __shared__ int sids[16];
  __shared__ unsigned smask;
  if(warp==0) {
    int es=-1; bool loc=false;
    if(lane<p.topk) { es=__ldcg(p.ids+lane); const int l=es-p.e0; loc=l>=0 && l<p.ne; }
    const unsigned m=__ballot_sync(0xffffffffu,loc);
    if(lane<16) sids[lane]=es;
    if(lane==0) smask=m;
    if constexpr(MODE==1) {
      if(blockIdx.x==0 && blockIdx.y==0 && lane<p.topk) { p.po[lane]=loc?lane:-1; p.ss[lane]=0.f; }
    }
  }
  __syncthreads();
  const unsigned mask=smask;
  const int nloc=__popc(mask);
  const int tile=warp/KS, shard=warp%KS;
  const int rt=blockIdx.x*TILES+tile;
  constexpr int RG=MODE==1?128:64;
   
   
  if(pre && (int)blockIdx.y>=nloc) wait();
  for(int jj=blockIdx.y;jj<nloc;jj+=gridDim.y) {
  const int slot=nth_bit(mask,jj), e=sids[slot];
  const uint8_t* wbase=p.w+((size_t)e*RG+rt/4)*16*UNIT;
  const __nv_bfloat16* x=p.x+(MODE==1?0:slot*K);
  if constexpr(SXF) {
    for(int i=tid*8;i<K;i+=NW*32*8)
      *reinterpret_cast<uint4*>(sx+i)=__ldcg(reinterpret_cast<const uint4*>(x+i));
    __syncthreads();
  }
  WStage stages[16/KS];
#pragma unroll
  for(int i=0;i<16/KS;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
  if(pre) wait();
  if constexpr(!SXF && !XC) {
    for(int i=tid*8;i<K;i+=NW*32*8)
      *reinterpret_cast<uint4*>(sx+i)=__ldcg(reinterpret_cast<const uint4*>(x+i));
    __syncthreads();
  }
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
  if constexpr(XC) {
#pragma unroll
    for(int i=0;i<16/KS;++i) consume_coop(stages[i],load_xstage(x,shard+i*KS,lane),q,tc);
  } else {
#pragma unroll
    for(int i=0;i<16/KS;++i) consume_stage(stages[i],sx,shard+i*KS,q,tc);
  }
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if constexpr(MODE==1) {
    if(tid<TILES*8) {
      int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
      for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
      float scale=p.gs[e]; gate*=scale;up*=scale;
      p.inter[slot*K+(blockIdx.x*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
    }
  } else {
    float sum=0;
    if(tid<TILES*16) {
      int ti=tid/16,r=tid%16,n=(blockIdx.x*TILES+ti)*16+r; float v=0;
#pragma unroll
      for(int s=0;s<KS;++s) v+=part[ti][s][r];
      v*=p.gs[e]*(1.f+__bfloat162float(p.nw[n]));p.y[slot*K+n]=v;sum=v*v;
    }
#pragma unroll
    for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(lane==0 && warp*32<TILES*16) atomicAdd(p.ss+slot,sum);
  }
  __syncthreads();   
  }
}
template<int MODE, int NW, int KS, bool SXF=false, bool XC=false>
__global__ __launch_bounds__(NW*32) void gemv_routepack(Params p) {
  static_assert(!(SXF && XC), "one activation path");
  constexpr int TILES=NW/KS;
  __shared__ __nv_bfloat16 sx[XC?8:K];
  __shared__ float part[TILES][KS][16];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const bool late=MODE==1 && (p.flags&2), pre=!SXF && MODE==2 && (p.flags&4);
  if(!late) trigger();
  if(!pre) wait();
  if(late) trigger();
  static_assert(MODE==2,"published-list consumer is down only");
   
   
   
  const int nloc=__ldg(p.ids+p.topk);
  const int tile=warp/KS, shard=warp%KS;
  const int rt=blockIdx.x*TILES+tile;
  constexpr int RG=MODE==1?128:64;
   
   
  if(pre && (int)blockIdx.y>=nloc) wait();
  for(int jj=blockIdx.y;jj<nloc;jj+=gridDim.y) {
  const unsigned item=(unsigned)__ldg(p.ids+p.topk+1+jj);
  const int slot=item>>8, e=item&255u;
  const uint8_t* wbase=p.w+((size_t)e*RG+rt/4)*16*UNIT;
  const __nv_bfloat16* x=p.x+(MODE==1?0:slot*K);
  if constexpr(SXF) {
    for(int i=tid*8;i<K;i+=NW*32*8)
      *reinterpret_cast<uint4*>(sx+i)=__ldcg(reinterpret_cast<const uint4*>(x+i));
    __syncthreads();
  }
  WStage stages[16/KS];
#pragma unroll
  for(int i=0;i<16/KS;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
  if(pre) wait();
  if constexpr(!SXF && !XC) {
    for(int i=tid*8;i<K;i+=NW*32*8)
      *reinterpret_cast<uint4*>(sx+i)=__ldcg(reinterpret_cast<const uint4*>(x+i));
    __syncthreads();
  }
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
  if constexpr(XC) {
#pragma unroll
    for(int i=0;i<16/KS;++i) consume_coop(stages[i],load_xstage(x,shard+i*KS,lane),q,tc);
  } else {
#pragma unroll
    for(int i=0;i<16/KS;++i) consume_stage(stages[i],sx,shard+i*KS,q,tc);
  }
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if constexpr(MODE==1) {
    if(tid<TILES*8) {
      int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
      for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
      float scale=p.gs[e]; gate*=scale;up*=scale;
      p.inter[slot*K+(blockIdx.x*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
    }
  } else {
    float sum=0;
    if(tid<TILES*16) {
      int ti=tid/16,r=tid%16,n=(blockIdx.x*TILES+ti)*16+r; float v=0;
#pragma unroll
      for(int s=0;s<KS;++s) v+=part[ti][s][r];
      v*=p.gs[e]*(1.f+__bfloat162float(p.nw[n]));p.y[slot*K+n]=v;sum=v*v;
    }
#pragma unroll
    for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(lane==0 && warp*32<TILES*16) atomicAdd(p.ss+slot,sum);
  }
  __syncthreads();   
  }
}
template<int MODE, int NW, int KS, bool SXF=false, bool XC=false>
__global__ __launch_bounds__(NW*32) void gemv_packet(Params p) {
  static_assert(!(SXF && XC), "one activation path");
  constexpr int TILES=NW/KS;
  __shared__ __nv_bfloat16 sx[XC?8:K];
  __shared__ float part[TILES][KS][16];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const bool late=MODE==1 && (p.flags&2), pre=!SXF && MODE==2 && (p.flags&4);
  if(!late) trigger();
  if(!pre) wait();
  if(late) trigger();
  static_assert(MODE==2,"published-list consumer is down only");
   
   
   
  uint4 routes;
   
   
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];"
    : "=r"(routes.x),"=r"(routes.y),"=r"(routes.z),"=r"(routes.w)
    : "l"(p.ids+8) : "memory");
  const int nloc=routes.x;
  const int tile=warp/KS, shard=warp%KS;
  const int rt=blockIdx.x*TILES+tile;
  constexpr int RG=MODE==1?128:64;
   
   
  if(pre && (int)blockIdx.y>=nloc) wait();
  for(int jj=blockIdx.y;jj<nloc;jj+=gridDim.y) {
  const unsigned bits=jj<4 ? routes.y : routes.z;
  const unsigned item=(bits >> ((jj&3)*8)) & 255u;
  const int slot=item>>5, e=item&31u;
  const uint8_t* wbase=p.w+((size_t)e*RG+rt/4)*16*UNIT;
  const __nv_bfloat16* x=p.x+(MODE==1?0:slot*K);
  if constexpr(SXF) {
    for(int i=tid*8;i<K;i+=NW*32*8)
      *reinterpret_cast<uint4*>(sx+i)=__ldcg(reinterpret_cast<const uint4*>(x+i));
    __syncthreads();
  }
  WStage stages[16/KS];
#pragma unroll
  for(int i=0;i<16/KS;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
  if(pre) wait();
  if constexpr(!SXF && !XC) {
    for(int i=tid*8;i<K;i+=NW*32*8)
      *reinterpret_cast<uint4*>(sx+i)=__ldcg(reinterpret_cast<const uint4*>(x+i));
    __syncthreads();
  }
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
  if constexpr(XC) {
#pragma unroll
    for(int i=0;i<16/KS;++i) consume_coop(stages[i],load_xstage(x,shard+i*KS,lane),q,tc);
  } else {
#pragma unroll
    for(int i=0;i<16/KS;++i) consume_stage(stages[i],sx,shard+i*KS,q,tc);
  }
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if constexpr(MODE==1) {
    if(tid<TILES*8) {
      int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
      for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
      float scale=p.gs[e]; gate*=scale;up*=scale;
      p.inter[slot*K+(blockIdx.x*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
    }
  } else {
    float sum=0;
    if(tid<TILES*16) {
      int ti=tid/16,r=tid%16,n=(blockIdx.x*TILES+ti)*16+r; float v=0;
#pragma unroll
      for(int s=0;s<KS;++s) v+=part[ti][s][r];
      v*=p.gs[e]*(1.f+__bfloat162float(p.nw[n]));p.y[slot*K+n]=v;sum=v*v;
    }
#pragma unroll
    for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(lane==0 && warp*32<TILES*16) atomicAdd(p.ss+slot,sum);
  }
  __syncthreads();   
  }
}
 
 
 
 
template<int NW, int KS>
__global__ __launch_bounds__(NW*32, NW==4 ? 4 : 2) void gemv_pnf(Params p) {
  constexpr int TILES=NW/KS, NV=K/(NW*32*8);
  __shared__ __align__(16) __nv_bfloat16 sx[K];
  __shared__ __align__(16) __nv_bfloat16 sw[K];
  __shared__ float part[TILES][KS][16];
  __shared__ float sred[NW];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const bool late=p.flags&2;
  if(!late) trigger();
  wait();
  if(late) trigger();
  __shared__ int sids[16];
  __shared__ unsigned smask;
  if(warp==0) {
    int es=-1; bool loc=false;
    if(lane<p.topk) { es=__ldcg(p.ids+lane); const int l=es-p.e0; loc=l>=0 && l<p.ne; }
    const unsigned m=__ballot_sync(0xffffffffu,loc);
    if(lane<16) sids[lane]=es;
    if(lane==0) smask=m;
    if(blockIdx.x==0 && blockIdx.y==0 && lane<p.topk) { p.po[lane]=loc?lane:-1; p.ss[lane]=0.f; }
  }
  __syncthreads();
  const unsigned mask=smask;
  const int nloc=__popc(mask);
  const int tile=warp/KS, shard=warp%KS;
  const int rt=blockIdx.x*TILES+tile;
  for(int jj=blockIdx.y;jj<nloc;jj+=gridDim.y) {
  const int slot=nth_bit(mask,jj), e=sids[slot];
  const uint8_t* wbase=p.w+((size_t)e*128+rt/4)*16*UNIT;
  WStage stages[16/KS];
#pragma unroll
  for(int i=0;i<16/KS;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
#pragma unroll
  for(int j=0;j<NV;++j) {
    const int i=(tid+j*NW*32)*8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"((uint32_t)__cvta_generic_to_shared(sx+i)), "l"(p.x+i) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"((uint32_t)__cvta_generic_to_shared(sw+i)), "l"(p.pw+i) : "memory");
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  float ssq=0.f;
#pragma unroll
  for(int j=0;j<NV;++j) {   
    const uint4 v=*reinterpret_cast<const uint4*>(sx+(tid+j*NW*32)*8);
    const __nv_bfloat162* h=reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for(int c=0;c<4;++c){const float2 f=__bfloat1622float2(h[c]);ssq+=f.x*f.x;ssq+=f.y*f.y;}
  }
#pragma unroll
  for(int d=16;d;d>>=1) ssq+=__shfl_xor_sync(0xffffffffu,ssq,d);
  if(lane==0) sred[warp]=ssq;
  __syncthreads();
  float tot=0.f;
#pragma unroll
  for(int w=0;w<NW;++w) tot+=sred[w];
  const float rn=rsqrtf(tot/K+p.eps);
#pragma unroll 1
  for(int j=0;j<NV;++j) {
    const int i=(tid+j*NW*32)*8;
    uint4 v=*reinterpret_cast<const uint4*>(sx+i);
    const uint4 gv=*reinterpret_cast<const uint4*>(sw+i);
    __nv_bfloat162* h=reinterpret_cast<__nv_bfloat162*>(&v);
    const __nv_bfloat162* gw2=reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
    for(int c=0;c<4;++c) {
      const float2 f=__bfloat1622float2(h[c]), gw=__bfloat1622float2(gw2[c]);
      h[c]=__floats2bfloat162_rn(f.x*rn*(1.f+gw.x),f.y*rn*(1.f+gw.y));
    }
    *reinterpret_cast<uint4*>(sx+i)=v;
  }
  __syncthreads();
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
#pragma unroll
  for(int i=0;i<16/KS;++i) consume_stage(stages[i],sx,shard+i*KS,q,tc);
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if(tid<TILES*8) {
    int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
    for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
    float scale=p.gs[e]; gate*=scale;up*=scale;
    p.inter[slot*K+(blockIdx.x*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
  }
  __syncthreads();   
  }
}
template<int NW, int KS, bool INTERLEAVE=false>
__global__ __launch_bounds__(NW*32, NW==4 ? 4 : 2) void gemv_pnf_work(Params p) {
  constexpr int TILES=NW/KS, NV=K/(NW*32*8);
  __shared__ __align__(16) __nv_bfloat16 sx[K];
  __shared__ __align__(16) __nv_bfloat16 sw[K];
  __shared__ float part[TILES][KS][16];
  __shared__ float sred[NW];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const bool late=p.flags&2;
  if(!late) trigger();
  wait();
  if(late) trigger();
  __shared__ int sids[16];
  __shared__ unsigned smask;
  if(warp==0) {
    int es=-1; bool loc=false;
    if(lane<p.topk) { es=__ldcg(p.ids+lane); const int l=es-p.e0; loc=l>=0 && l<p.ne; }
    const unsigned m=__ballot_sync(0xffffffffu,loc);
    if(lane<16) sids[lane]=es;
    if(lane==0) smask=m;
    if(blockIdx.x==0 && blockIdx.y==0 && lane<p.topk) { p.po[lane]=loc?lane:-1; p.ss[lane]=0.f; }
  }
  __syncthreads();
  const unsigned mask=smask;
  const int nloc=__popc(mask);
  const int tile=warp/KS, shard=warp%KS;
  constexpr int ROW_BLOCKS=512/TILES;
   
   
  for(int work=blockIdx.x;work<nloc*ROW_BLOCKS;work+=gridDim.x) {
  const int jj=INTERLEAVE ? work%nloc : work/ROW_BLOCKS;
  const int row=INTERLEAVE ? work/nloc : work%ROW_BLOCKS;
  const int rt=row*TILES+tile;
  const int slot=nth_bit(mask,jj), e=sids[slot];
  const uint8_t* wbase=p.w+((size_t)e*128+rt/4)*16*UNIT;
  WStage stages[16/KS];
#pragma unroll
  for(int i=0;i<16/KS;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
#pragma unroll
  for(int j=0;j<NV;++j) {
    const int i=(tid+j*NW*32)*8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"((uint32_t)__cvta_generic_to_shared(sx+i)), "l"(p.x+i) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"((uint32_t)__cvta_generic_to_shared(sw+i)), "l"(p.pw+i) : "memory");
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  float ssq=0.f;
#pragma unroll
  for(int j=0;j<NV;++j) {   
    const uint4 v=*reinterpret_cast<const uint4*>(sx+(tid+j*NW*32)*8);
    const __nv_bfloat162* h=reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for(int c=0;c<4;++c){const float2 f=__bfloat1622float2(h[c]);ssq+=f.x*f.x;ssq+=f.y*f.y;}
  }
#pragma unroll
  for(int d=16;d;d>>=1) ssq+=__shfl_xor_sync(0xffffffffu,ssq,d);
  if(lane==0) sred[warp]=ssq;
  __syncthreads();
  float tot=0.f;
#pragma unroll
  for(int w=0;w<NW;++w) tot+=sred[w];
  const float rn=rsqrtf(tot/K+p.eps);
#pragma unroll 1
  for(int j=0;j<NV;++j) {
    const int i=(tid+j*NW*32)*8;
    uint4 v=*reinterpret_cast<const uint4*>(sx+i);
    const uint4 gv=*reinterpret_cast<const uint4*>(sw+i);
    __nv_bfloat162* h=reinterpret_cast<__nv_bfloat162*>(&v);
    const __nv_bfloat162* gw2=reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
    for(int c=0;c<4;++c) {
      const float2 f=__bfloat1622float2(h[c]), gw=__bfloat1622float2(gw2[c]);
      h[c]=__floats2bfloat162_rn(f.x*rn*(1.f+gw.x),f.y*rn*(1.f+gw.y));
    }
    *reinterpret_cast<uint4*>(sx+i)=v;
  }
  __syncthreads();
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
#pragma unroll
  for(int i=0;i<16/KS;++i) consume_stage(stages[i],sx,shard+i*KS,q,tc);
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if(tid<TILES*8) {
    int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
    for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
    float scale=p.gs[e]; gate*=scale;up*=scale;
    p.inter[slot*K+(row*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
  }
  __syncthreads();   
  }
}
template<int NW, int KS>
__global__ __launch_bounds__(NW*32, NW==4 ? 4 : 2) void gemv_pnf_routepack(Params p) {
  constexpr int TILES=NW/KS, NV=K/(NW*32*8);
  __shared__ __align__(16) __nv_bfloat16 sx[K];
  __shared__ __align__(16) __nv_bfloat16 sw[K];
  __shared__ float part[TILES][KS][16];
  __shared__ float sred[NW];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const bool late=p.flags&2;
  if(!late) trigger();
  wait();
  if(late) trigger();
   
  const int nloc=__ldg(p.ids+p.topk);
  if(blockIdx.x==0 && tid<p.topk) {
    const int es=__ldg(p.ids+tid), l=es-p.e0;
    p.po[tid]=(l>=0 && l<p.ne)?tid:-1; p.ss[tid]=0.f;
  }
  const int tile=warp/KS, shard=warp%KS;
  constexpr int ROW_BLOCKS=512/TILES;
   
   
  for(int work=blockIdx.x;work<nloc*ROW_BLOCKS;work+=gridDim.x) {
  const int jj=work/ROW_BLOCKS;
  const int row=work%ROW_BLOCKS;
  const int rt=row*TILES+tile;
  const unsigned item=(unsigned)__ldg(p.ids+p.topk+1+jj);
  const int slot=item>>8, e=item&255u;
  const uint8_t* wbase=p.w+((size_t)e*128+rt/4)*16*UNIT;
  WStage stages[16/KS];
#pragma unroll
  for(int i=0;i<16/KS;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
#pragma unroll
  for(int j=0;j<NV;++j) {
    const int i=(tid+j*NW*32)*8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"((uint32_t)__cvta_generic_to_shared(sx+i)), "l"(p.x+i) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"((uint32_t)__cvta_generic_to_shared(sw+i)), "l"(p.pw+i) : "memory");
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  float ssq=0.f;
#pragma unroll
  for(int j=0;j<NV;++j) {   
    const uint4 v=*reinterpret_cast<const uint4*>(sx+(tid+j*NW*32)*8);
    const __nv_bfloat162* h=reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for(int c=0;c<4;++c){const float2 f=__bfloat1622float2(h[c]);ssq+=f.x*f.x;ssq+=f.y*f.y;}
  }
#pragma unroll
  for(int d=16;d;d>>=1) ssq+=__shfl_xor_sync(0xffffffffu,ssq,d);
  if(lane==0) sred[warp]=ssq;
  __syncthreads();
  float tot=0.f;
#pragma unroll
  for(int w=0;w<NW;++w) tot+=sred[w];
  const float rn=rsqrtf(tot/K+p.eps);
#pragma unroll 1
  for(int j=0;j<NV;++j) {
    const int i=(tid+j*NW*32)*8;
    uint4 v=*reinterpret_cast<const uint4*>(sx+i);
    const uint4 gv=*reinterpret_cast<const uint4*>(sw+i);
    __nv_bfloat162* h=reinterpret_cast<__nv_bfloat162*>(&v);
    const __nv_bfloat162* gw2=reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
    for(int c=0;c<4;++c) {
      const float2 f=__bfloat1622float2(h[c]), gw=__bfloat1622float2(gw2[c]);
      h[c]=__floats2bfloat162_rn(f.x*rn*(1.f+gw.x),f.y*rn*(1.f+gw.y));
    }
    *reinterpret_cast<uint4*>(sx+i)=v;
  }
  __syncthreads();
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
#pragma unroll
  for(int i=0;i<16/KS;++i) consume_stage(stages[i],sx,shard+i*KS,q,tc);
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if(tid<TILES*8) {
    int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
    for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
    float scale=p.gs[e]; gate*=scale;up*=scale;
    p.inter[slot*K+(row*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
  }
  __syncthreads();   
  }
}
template<int NW, int KS>
__global__ __launch_bounds__(NW*32, NW==4 ? 4 : 2) void gemv_pnf_packet(Params p) {
  constexpr int TILES=NW/KS, NV=K/(NW*32*8);
  __shared__ __align__(16) __nv_bfloat16 sx[K];
  __shared__ __align__(16) __nv_bfloat16 sw[K];
  __shared__ float part[TILES][KS][16];
  __shared__ float sred[NW];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const bool late=p.flags&2;
  if(!late) trigger();
  wait();
  if(late) trigger();
   
  uint4 routes;
   
   
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];"
    : "=r"(routes.x),"=r"(routes.y),"=r"(routes.z),"=r"(routes.w)
    : "l"(p.ids+8) : "memory");
  const int nloc=routes.x;
  if(blockIdx.x==0 && tid<p.topk) {
    const int es=__ldg(p.ids+tid), l=es-p.e0;
    p.po[tid]=(l>=0 && l<p.ne)?tid:-1; p.ss[tid]=0.f;
  }
  const int tile=warp/KS, shard=warp%KS;
  constexpr int ROW_BLOCKS=512/TILES;
   
   
  for(int work=blockIdx.x;work<nloc*ROW_BLOCKS;work+=gridDim.x) {
  const int jj=work/ROW_BLOCKS;
  const int row=work%ROW_BLOCKS;
  const int rt=row*TILES+tile;
  const unsigned bits=jj<4 ? routes.y : routes.z;
  const unsigned item=(bits >> ((jj&3)*8)) & 255u;
  const int slot=item>>5, e=item&31u;
  const uint8_t* wbase=p.w+((size_t)e*128+rt/4)*16*UNIT;
  WStage stages[16/KS];
#pragma unroll
  for(int i=0;i<16/KS;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);
#pragma unroll
  for(int j=0;j<NV;++j) {
    const int i=(tid+j*NW*32)*8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"((uint32_t)__cvta_generic_to_shared(sx+i)), "l"(p.x+i) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"((uint32_t)__cvta_generic_to_shared(sw+i)), "l"(p.pw+i) : "memory");
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  float ssq=0.f;
#pragma unroll
  for(int j=0;j<NV;++j) {   
    const uint4 v=*reinterpret_cast<const uint4*>(sx+(tid+j*NW*32)*8);
    const __nv_bfloat162* h=reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for(int c=0;c<4;++c){const float2 f=__bfloat1622float2(h[c]);ssq+=f.x*f.x;ssq+=f.y*f.y;}
  }
#pragma unroll
  for(int d=16;d;d>>=1) ssq+=__shfl_xor_sync(0xffffffffu,ssq,d);
  if(lane==0) sred[warp]=ssq;
  __syncthreads();
  float tot=0.f;
#pragma unroll
  for(int w=0;w<NW;++w) tot+=sred[w];
  const float rn=rsqrtf(tot/K+p.eps);
#pragma unroll 1
  for(int j=0;j<NV;++j) {
    const int i=(tid+j*NW*32)*8;
    uint4 v=*reinterpret_cast<const uint4*>(sx+i);
    const uint4 gv=*reinterpret_cast<const uint4*>(sw+i);
    __nv_bfloat162* h=reinterpret_cast<__nv_bfloat162*>(&v);
    const __nv_bfloat162* gw2=reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
    for(int c=0;c<4;++c) {
      const float2 f=__bfloat1622float2(h[c]), gw=__bfloat1622float2(gw2[c]);
      h[c]=__floats2bfloat162_rn(f.x*rn*(1.f+gw.x),f.y*rn*(1.f+gw.y));
    }
    *reinterpret_cast<uint4*>(sx+i)=v;
  }
  __syncthreads();
  float tc[4][4]={{0}};
  const int q=lane&3, g=lane>>2;
#pragma unroll
  for(int i=0;i<16/KS;++i) consume_stage(stages[i],sx,shard+i*KS,q,tc);
  float v0=0,v1=0;
#pragma unroll
  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}
  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}
  __syncthreads();
  if(tid<TILES*8) {
    int ti=tid/8, r=tid%8; float gate=0,up=0;
#pragma unroll
    for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}
    float scale=p.gs[e]; gate*=scale;up*=scale;
    p.inter[slot*K+(row*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);
  }
  __syncthreads();   
  }
}
 
__global__ void finish(const float* y,const float* ss,const int* po,const float* tw,
                       __nv_bfloat16* out,int topk) {
  __shared__ float coef[16];__shared__ int pairs[16];
  int tid=threadIdx.x,c4=blockIdx.x*256+tid;
  wait();
  trigger();
  if(tid<topk) {int pi=__ldcg(po+tid);pairs[tid]=pi;coef[tid]=pi>=0?tw[tid]*rsqrtf(__ldcg(ss+pi)/K+1e-8f):0;}
  __syncthreads();
  float4 acc=make_float4(0,0,0,0);
  for(int s=0;s<topk;++s) {
    int pi=pairs[s];float4 v=pi>=0?__ldcs(reinterpret_cast<const float4*>(y+pi*K)+c4):make_float4(0,0,0,0);
    float c=coef[s]; acc.x+=c*v.x;acc.y+=c*v.y;acc.z+=c*v.z;acc.w+=c*v.w;
  }
  __nv_bfloat162 a=__floats2bfloat162_rn(acc.x,acc.y),b=__floats2bfloat162_rn(acc.z,acc.w);
  uint2 v={*reinterpret_cast<uint32_t*>(&a),*reinterpret_cast<uint32_t*>(&b)};
  reinterpret_cast<uint2*>(out)[c4]=v;
}
template<typename... KArgs,typename... Args>
void launch(void(*fn)(KArgs...),dim3 grid,int block,cudaStream_t st,Args... args) {
  cudaLaunchConfig_t c={};c.gridDim=grid;c.blockDim=dim3(block);c.stream=st;
  cudaLaunchAttribute a[1];a[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed=1;c.attrs=a;c.numAttrs=1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c,fn,static_cast<KArgs>(args)...));
}
template<int MODE,int NW,int KS,bool SXF=false,bool XC=false> void run(Params p,cudaStream_t st) {
  launch(gemv<MODE,NW,KS,SXF,XC>,dim3((MODE==1?512:256)/(NW/KS),p.gy),NW*32,st,p);
}
template<int NW,int KS> void run_pnf(Params p,cudaStream_t st) {
  const int requested=(p.flags>>4)&15;
  if(requested>=5) {
     
    const int blocks=(requested-4)*128;
    if((p.flags&9)==9) launch(gemv_pnf_packet<NW,KS>,dim3(blocks),NW*32,st,p);
    else if(p.flags&8) launch(gemv_pnf_work<NW,KS,true>,dim3(blocks),NW*32,st,p);
    else if(p.flags&1) launch(gemv_pnf_routepack<NW,KS>,dim3(blocks),NW*32,st,p);
    else launch(gemv_pnf_work<NW,KS,false>,dim3(blocks),NW*32,st,p);
  } else {
    const int rows=requested ? (requested<p.topk ? requested:p.topk) : p.gy;
    launch(gemv_pnf<NW,KS>,dim3(512/(NW/KS),rows),NW*32,st,p);
  }
}
template<int NW,int KS,bool SXF=false,bool XC=false> void run_routepack_down(Params p,cudaStream_t st) {
  launch(gemv_routepack<2,NW,KS,SXF,XC>,dim3(256/(NW/KS),p.gy),NW*32,st,p);
}
template<int NW,int KS,bool SXF=false,bool XC=false> void run_packet_down(Params p,cudaStream_t st) {
  launch(gemv_packet<2,NW,KS,SXF,XC>,dim3(256/(NW/KS),p.gy),NW*32,st,p);
}
template<int MODE> void dispatch(Params p,cudaStream_t st,int cfg) {
  if constexpr(MODE==2) {
    if(cfg>=200000) {
      switch(cfg-200000) {
        case 312:run_packet_down<4,4>(p,st);return;
        case 315:run_packet_down<8,4>(p,st);return;
        case 316:run_packet_down<8,8>(p,st);return;
        case 415:run_packet_down<8,4,true>(p,st);return;
        case 416:run_packet_down<8,8,true>(p,st);return;
        case 5312:run_packet_down<4,4,false,true>(p,st);return;
        case 5315:run_packet_down<8,4,false,true>(p,st);return;
        case 5316:run_packet_down<8,8,false,true>(p,st);return;
        default:TORCH_CHECK(false,"bad compact-route down cfg");
      }
    }
    if(cfg>=100000) {
      switch(cfg-100000) {
        case 312:run_routepack_down<4,4>(p,st);return;
        case 315:run_routepack_down<8,4>(p,st);return;
        case 316:run_routepack_down<8,8>(p,st);return;
        case 415:run_routepack_down<8,4,true>(p,st);return;
        case 416:run_routepack_down<8,8,true>(p,st);return;
        case 5312:run_routepack_down<4,4,false,true>(p,st);return;
        case 5315:run_routepack_down<8,4,false,true>(p,st);return;
        case 5316:run_routepack_down<8,8,false,true>(p,st);return;
        default:TORCH_CHECK(false,"bad compact-route down cfg");
      }
    }
  }

  if constexpr(MODE==1) {
    if(p.pw) {
      switch(cfg) {
        case 312:run_pnf<4,4>(p,st);return;
        case 315:run_pnf<8,4>(p,st);return;
        case 316:run_pnf<8,8>(p,st);return;
        default:TORCH_CHECK(false,"fused pre-expert norm: bad direct T1 gate/up cfg");
      }
    }
  }
  switch(cfg) {
    case 312:run<MODE,4,4>(p,st);break;
    case 315:run<MODE,8,4>(p,st);break;
    case 316:run<MODE,8,8>(p,st);break;
    case 415:run<MODE,8,4,true>(p,st);break;
    case 416:run<MODE,8,8,true>(p,st);break;
    case 5312:run<MODE,4,4,false,true>(p,st);break;
    case 5315:run<MODE,8,4,false,true>(p,st);break;
    case 5316:run<MODE,8,8,false,true>(p,st);break;
    default:TORCH_CHECK(false,"bad direct T1 MoE cfg");
  }
}
template<int MODE,int NW,int KS,bool SXF=false,bool XC=false> std::string info() {
  cudaFuncAttributes a;C10_CUDA_CHECK(cudaFuncGetAttributes(&a,gemv<MODE,NW,KS,SXF,XC>));int occ=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,gemv<MODE,NW,KS,SXF,XC>,NW*32,0));
  char b[160];snprintf(b,sizeof(b),"dmoe mode%d nw%d ks%d sxf%d xc%d regs%d local%zu smem%zu occ%d\n",MODE,NW,KS,(int)SXF,(int)XC,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,occ);return b;
}
template<int NW,int KS> std::string info_pnf() {
  cudaFuncAttributes a;C10_CUDA_CHECK(cudaFuncGetAttributes(&a,gemv_pnf<NW,KS>));int occ=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,gemv_pnf<NW,KS>,NW*32,0));
  char b[160];snprintf(b,sizeof(b),"dmoe pnf mode1 nw%d ks%d regs%d local%zu smem%zu occ%d\n",NW,KS,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,occ);return b;
}
template<int NW,int KS,bool IL> std::string info_work() {
  cudaFuncAttributes a;C10_CUDA_CHECK(cudaFuncGetAttributes(&a,gemv_pnf_work<NW,KS,IL>));int occ=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,gemv_pnf_work<NW,KS,IL>,NW*32,0));
  char b[160];snprintf(b,sizeof(b),"dmoe flat nw%d ks%d il%d regs%d local%zu smem%zu occ%d\n",NW,KS,(int)IL,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,occ);return b;
}
template<int NW,int KS> std::string info_routepack() {
  cudaFuncAttributes a;C10_CUDA_CHECK(cudaFuncGetAttributes(&a,gemv_pnf_routepack<NW,KS>));int occ=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,gemv_pnf_routepack<NW,KS>,NW*32,0));
  char b[160];snprintf(b,sizeof(b),"routepack nw%d ks%d regs%d local%zu smem%zu occ%d\n",NW,KS,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,occ);return b;
}
template<int NW,int KS> std::string info_routepack_down() {
  cudaFuncAttributes a;C10_CUDA_CHECK(cudaFuncGetAttributes(&a,gemv_routepack<2,NW,KS>));int occ=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,gemv_routepack<2,NW,KS>,NW*32,0));
  char b[160];snprintf(b,sizeof(b),"routepack down nw%d ks%d regs%d local%zu smem%zu occ%d\n",NW,KS,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,occ);return b;
}
template<int NW,int KS> std::string info_packet() {
  cudaFuncAttributes a,b;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a,gemv_pnf_packet<NW,KS>));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&b,gemv_packet<2,NW,KS>));
  char out[256];snprintf(out,sizeof(out),"packet nw%d ks%d GU regs%d local%zu smem%zu DOWN regs%d local%zu smem%zu\n",NW,KS,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,b.numRegs,b.localSizeBytes,b.sharedSizeBytes);return out;
}
}
std::string dmoe_info(){return dmoe::info_packet<4,4>()+dmoe::info_packet<8,4>()+dmoe::info_routepack_down<8,4>()+dmoe::info_routepack_down<4,4>()+dmoe::info_routepack<4,4>()+dmoe::info_routepack<8,4>()+dmoe::info_work<4,4,false>()+dmoe::info_work<4,4,true>()+dmoe::info_work<8,4,false>()+dmoe::info_work<8,4,true>()+dmoe::info_pnf<4,4>()+dmoe::info_pnf<8,4>()+dmoe::info<1,4,4,false,true>()+dmoe::info<2,4,4,false,true>()+dmoe::info<1,8,4,false,true>()+dmoe::info<2,8,4,false,true>()+dmoe::info<1,8,8,false,true>()+dmoe::info<2,8,8,false,true>()+dmoe::info<1,8,4>()+dmoe::info<2,8,4>()+dmoe::info<1,4,4>()+dmoe::info<2,4,4>()+dmoe::info<1,8,8>()+dmoe::info<2,8,8>()+dmoe::info<1,8,4,true>()+dmoe::info<2,8,4,true>()+dmoe::info<1,8,8,true>()+dmoe::info<2,8,8,true>();}
 
void dmoe_set_pnf(dmoe::Params& p,const torch::Tensor& x,const torch::Tensor& pw,int64_t pnf,double eps,int64_t c1) {
  if(!pnf) return;
  TORCH_CHECK((c1==312 || c1==315 || c1==316) && x.scalar_type()==torch::kBFloat16 && x.is_contiguous()
              && pw.scalar_type()==torch::kBFloat16 && pw.is_contiguous() && pw.numel()==dmoe::K,"fused pre-expert norm domain");
  p.pw=reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr());p.eps=(float)eps;
}
void dmoe_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,
  torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor nw,torch::Tensor out,
  int64_t e0,int64_t ne,int64_t c1,int64_t c2,int64_t flags,torch::Tensor pw,int64_t pnf,double eps) {
  int topk=ids.size(1);TORCH_CHECK(x.size(0)==1 && ids.size(0)==1 && topk<=16 && x.size(1)==dmoe::K,"direct T1 MoE domain");
  if(flags&4) flags|=2;   
  const int gy=(flags>>8)>0 && (flags>>8)<topk?(int)(flags>>8):topk;   
  auto inter=torch::empty({topk,dmoe::K},x.options());auto y=torch::empty({topk,dmoe::K},x.options().dtype(torch::kFloat32));
  auto ss=torch::empty({topk},x.options().dtype(torch::kFloat32));auto po=torch::empty({topk},ids.options());
  auto st=at::cuda::getCurrentCUDAStream();
  dmoe::Params p={w13.data_ptr<uint8_t>(),gs13.data_ptr<float>(),reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
    ids.data_ptr<int>(),reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),y.data_ptr<float>(),ss.data_ptr<float>(),po.data_ptr<int>(),(int)e0,(int)ne,topk,(int)flags,gy,nullptr,0.f};
  dmoe_set_pnf(p,x,pw,pnf,eps,c1);
  dmoe::dispatch<1>(p,st,c1);
  p.w=w2.data_ptr<uint8_t>();p.gs=gs2.data_ptr<float>();p.x=reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());p.pw=nullptr;
  dmoe::dispatch<2>(p,st,c2);
  dmoe::launch(dmoe::finish,4,256,st,(const float*)y.data_ptr<float>(),(const float*)ss.data_ptr<float>(),(const int*)po.data_ptr<int>(),(const float*)tw.data_ptr<float>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),topk);
}
// 037: gate/up + down only; the unpooler-slice GEMV does finish's work in its x load (y, ss, po from the caller).
void dmoe_forward_nf(torch::Tensor x,torch::Tensor ids,
  torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor nw,
  torch::Tensor y,torch::Tensor ss,torch::Tensor po,
  int64_t e0,int64_t ne,int64_t c1,int64_t c2,int64_t flags,torch::Tensor pw,int64_t pnf,double eps) {
  int topk=ids.size(1);TORCH_CHECK(x.size(0)==1 && ids.size(0)==1 && topk<=16 && x.size(1)==dmoe::K,"direct T1 MoE domain");
  TORCH_CHECK(y.numel()>=topk*dmoe::K && ss.numel()>=topk && po.numel()>=topk,"direct T1 MoE scratch");
  if(flags&4) flags|=2;
  const int gy=(flags>>8)>0 && (flags>>8)<topk?(int)(flags>>8):topk;
  auto inter=torch::empty({topk,dmoe::K},x.options());
  auto st=at::cuda::getCurrentCUDAStream();
  dmoe::Params p={w13.data_ptr<uint8_t>(),gs13.data_ptr<float>(),reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
    ids.data_ptr<int>(),reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),y.data_ptr<float>(),ss.data_ptr<float>(),po.data_ptr<int>(),(int)e0,(int)ne,topk,(int)flags,gy,nullptr,0.f};
  dmoe_set_pnf(p,x,pw,pnf,eps,c1);
  dmoe::dispatch<1>(p,st,c1);
  p.w=w2.data_ptr<uint8_t>();p.gs=gs2.data_ptr<float>();p.x=reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());p.pw=nullptr;
  dmoe::dispatch<2>(p,st,c2);
}
'''
_ROUTEPACK_SRC =(
'\n#define ROUTEPACK {ROUTEPACK}\n' +
_SHARED_SRC_001 +
'''#if ROUTEPACK == 2
        const int local=(myid-*ls_ptr+256)%256;
        const bool loc=lane<8 && local<32;
        const unsigned mask=__ballot_sync(0xffffffffu,loc);
        const int rank=__popc(mask & ((1u<<lane)-1u));
        const unsigned item=(unsigned)((lane<<5)|local) << ((rank&3)*8);
        unsigned low=loc && rank<4 ? item : 0u;
        unsigned high=loc && rank>=4 ? item : 0u;
         
        #pragma unroll
        for(int shift=16;shift;shift>>=1) {
            low|=__shfl_down_sync(0xffffffffu,low,shift);
            high|=__shfl_down_sync(0xffffffffu,high,shift);
        }
        if(lane==0) *reinterpret_cast<uint4*>(lids+8)=make_uint4(__popc(mask),low,high,0u);
#elif ROUTEPACK == 1
         
         
        const int local=(myid-*ls_ptr+256)%256;
        const bool loc=lane<8 && local<32;
        const unsigned mask=__ballot_sync(0xffffffffu,loc);
        if(lane==0) lids[8]=__popc(mask);
        if(loc) {
            const int rank=__popc(mask & ((1u<<lane)-1u));
            lids[9+rank]=(lane<<8)|local;
        }
#endif
    }
#if FUSE == 1
    if (threadIdx.x == 0) *ctr = 0u;
#endif
#endif
}
'''
)
def _router_cuda_kernel (tt ,fuse =0 ):
  pack =(1 if ROUTEPACK_MODE ==5 else 2 )if ROUTEPACK_MODE >0 and tt ==1 and fuse >0 else 0 
  if not pack :
    return _routepack_original_router (tt ,fuse )
  key =(tt ,ROUTER_PREW ,fuse ,pack )
  if key not in _ROUTEPACK_KERNELS :
    src =(_ROUTEPACK_SRC .replace ("{ROUTEPACK}",str (pack )).replace ("{TT}",str (tt )).replace ("{PREW}",str (ROUTER_PREW )).replace ("{FUSE}",str (fuse )))
    if not ROUTER_PREW :
      src =_pdl_src (src )
    _ROUTEPACK_KERNELS [key ]=_PDLKernel (cupy .RawKernel (src ,"router_gemv_f32",options =("--std=c++17",)))
  return _ROUTEPACK_KERNELS [key ]
def kernel_fn (data ,state ):
  cfg =data ["config"]
  batch ,length ,tokens =cfg ["batch"],cfg ["q_len"],cfg ["tokens"]
  hq ,hkv ,d =cfg ["num_q_heads"],cfg ["num_kv_heads"],cfg ["head_dim"]
  dense ,vec =state ["dense"],state ["vec"]
  dev =data ["attn_input"].device 
  scaled =cfg ["kv_scale"]!=1.0 
  page =cfg ["page_size"]
  main_stream ,gate_stream =torch .cuda .current_stream (),state ["gate_stream"]
  page_ok =True 
  lane_verify =(ATTN_LANE_VERIFY and length ==8 and page_ok and (tokens <=LANE_VERIFY_MAX_TOKENS or not cfg ["window"]))
  if ATTN_LANE_DECODE and length ==1 and page_ok and DECODE_SPLIT_GATE :
    o =_attention_lane_decode_split (data ,state ,cfg ,batch ,tokens ,hq ,hkv ,d ,dev )
  elif ATTN_LANE_DECODE and length ==1 and page_ok :
    qname ="qkv_gate_sw"if cfg ["window"]and 8 <tokens <=32 else "qkv_gate"
    qkv_full =_linear (data ["attn_input"],dense ["qkv_gate"],qname ,state )
    o =_attn_run (dict (data ,qkv =qkv_full .view (batch ,length ,-1 )),_attn_params (cfg ,data )).view (tokens ,hq *d )
  elif lane_verify :
    qkv_full =_linear (data ["attn_input"],dense ["qkv_gate"],"qkv_gate",state )
    o =_attn_run_verify (dict (data ,qkv =qkv_full .view (batch ,length ,-1 )),_attn_verify_params (cfg ,data )).view (tokens ,hq *d )
  else :
    o =_attention_fa3 (data ,state ,cfg ,batch ,length ,tokens ,hq ,hkv ,d ,dev ,scaled )
  attn_output =_linear (o ,dense ["o"],"o",state )
  fp32_router =tokens <=ROUTER_FP32_MAX_TOKENS 
  stream1 =torch .empty ((tokens ,HIDDEN ),dtype =torch .float32 ,device =dev )
  ffn_input =torch .empty ((tokens ,HIDDEN ),dtype =torch .bfloat16 ,device =dev )
  router_input =torch .empty ((tokens ,HIDDEN ),dtype =torch .float32 ,device =dev )if fp32_router else ffn_input 
  router_ws =_router_ws (tokens ,dev )
  lane =tokens <=MOE_LANE_MAX_TOKENS 
  direct1 =_moe1_direct (tokens ,state )
  pnfm =_pnfm_ok (tokens ,state ,lane ,direct1 ,not cfg ["window"])
  xss =torch .empty (tokens *XSS_STRIDE ,dtype =torch .float32 ,device =dev )if pnfm else None 
  _boundary (data ["stream"],attn_output ,vec ["attn_residual_gate"],vec ["attn_residual_gate"],vec ["pre_ffn_norm"],stream1 ,ffn_input ,router_input ,HIDDEN ,0 ,int (fp32_router ),state ,zss =xss ,zst =XSS_STRIDE )
  main_stream =torch .cuda .current_stream ()
  side_stream =state ["side_stream"]if SIDE_STREAM else main_stream 
  if SIDE_STREAM and ROUTER_HP and tokens ==1 :
    side_stream =state ["router_hp_stream"]
  pnf =False 
  egu_armed =False 
  if lane :
    c1 ,c2 ,g1 ,g2 ,fuse =_moe_layer_pick (tokens ,not cfg ["window"])
    ksplit ,ovl =tokens ==1 and bool (fuse &8 ),tokens >1 and bool (fuse &2 )and bool (fuse &128 )
    ibuf =torch .empty (LOCAL_EXPERTS +1 +2 *tokens *TOP_K +2 *tokens +2 +(1024 if ksplit else 0 )+(LOCAL_EXPERTS if ovl else 0 ),dtype =torch .int32 ,device =dev )
    ssq =torch .empty (tokens *TOP_K *(16 if fuse &MOE_NSH16 else 1 ),dtype =torch .float32 ,device =dev )
    expert_output =torch .empty ((tokens ,D_EXPERT ),dtype =torch .bfloat16 ,device =dev )
  if tokens >POOL_PRIORITY_MIN_TOKENS and PR_FUSE and not fp32_router :
    nps =PR_KSPLIT 
    if nps >1 :
      kk =HIDDEN //nps 
      pooled =_pr_fuse (ffn_input ,state ,tokens ,nps ,kk )
    else :
      pooled =torch .mm (ffn_input ,state ["pool_router"].t (),out_dtype =torch .float32 )
    pstride =tokens *POOL_ROUTER_N 
    fork =torch .cuda .Event ()
    fork .record (main_stream )
    side_stream .wait_event (fork )
    with torch .cuda .stream (side_stream ):
      topk_ids =torch .empty ((tokens ,TOP_K ),dtype =torch .int32 ,device =dev )
      topk_weights =torch .empty ((tokens ,TOP_K ),dtype =torch .float32 ,device =dev )
      local_ids =torch .empty ((tokens ,TOP_K ),dtype =torch .int32 ,device =dev )
      if VROUTE =="n4":
        _routing_rows_net_kernel [(tokens ,)](pooled [:,D_EXPERT :],state ["router_bias"],data ["local_start"],topk_ids ,topk_weights ,local_ids ,ROW =POOL_ROUTER_N ,LO =N_EXPERTS ,MULT =ROUTER_MULT ,NATIVE =_SELECT_HAS_TOPK ,PS =pstride ,NP =nps ,num_warps =4 ,launch_pdl =PDL )
      else :
        _routing_rows_kernel [(tokens ,)](pooled [:,D_EXPERT :],state ["router_bias"],data ["local_start"],topk_ids ,topk_weights ,local_ids ,ROW =POOL_ROUTER_N ,LO =N_EXPERTS ,MULT =ROUTER_MULT ,PS =pstride ,NP =nps ,num_warps =1 ,launch_pdl =PDL )
      if lane and not direct1 :
        state ["moe"]["mod"].route (local_ids ,ibuf ,ssq ,expert_output ,0 ,LOCAL_EXPERTS ,fuse )
    expert_input =torch .empty ((tokens ,D_EXPERT ),dtype =torch .bfloat16 ,device =dev )
    _rmsnorm_rows_kernel [(tokens ,)](pooled ,vec ["pre_expert_norm"],expert_input ,ROW =POOL_ROUTER_N ,N =D_EXPERT ,eps =RMS_EPS ,PS =pstride ,NP =nps ,num_warps =8 ,launch_pdl =PDL )
  elif tokens >POOL_PRIORITY_MIN_TOKENS :
    pool_stream =state ["pool_stream"]
    side_stream .wait_stream (main_stream )
    pool_stream .wait_stream (main_stream )
    with torch .cuda .stream (side_stream ):
      topk_ids ,topk_weights ,local_ids =_route (router_input ,tokens ,data ["local_start"],state ,router_ws )
      if lane and not direct1 :
        state ["moe"]["mod"].route (local_ids ,ibuf ,ssq ,expert_output ,0 ,LOCAL_EXPERTS ,fuse )
    with torch .cuda .stream (pool_stream ):
      pooled =_linear (ffn_input ,dense ["pooler"],"pooler",state )
      expert_input =torch .empty ((tokens ,D_EXPERT ),dtype =torch .bfloat16 ,device =dev )
      _rmsnorm_kernel [(tokens ,)](pooled ,vec ["pre_expert_norm"],expert_input ,N =D_EXPERT ,eps =RMS_EPS ,num_warps =8 ,launch_pdl =PDL )
    main_stream .wait_stream (pool_stream )
  else :
    router_first =(ROUTER_FIRST and fp32_router and SIDE_STREAM and router_input .is_contiguous ()and tokens >=ROUTER_FIRST_MIN_TOKENS )
    if router_first :
      _router_gemv_cuda (router_input ,tokens ,state ,router_ws )
    fork =torch .cuda .Event ()
    fork .record (main_stream )
    pooled =None 
    if pnfm :
      pooled =_pooler_pnfm_tc (ffn_input ,state ,vec ["pre_expert_norm"],xss ,tokens ,D_EXPERT ,HIDDEN ,XSS_STRIDE )
      if pooled is None :
        pooled =_pooler_pnfm (ffn_input ,state ["g16"],vec ["pre_expert_norm"],xss ,tokens ,D_EXPERT ,HIDDEN ,XSS_STRIDE )
      pnfm =pooled is not None 
    if pooled is None :
      pooled =_linear (ffn_input ,dense ["pooler"],"pooler",state )
    side_stream .wait_event (fork )
    route_sel =(ROUTE_SEL in (1 ,2 )and lane and not direct1 and 2 <=tokens <=8 and fp32_router and ROUTER_SIDE_CUDA and router_input .is_contiguous ()and not router_first )
    route_work =route_sel and ROUTE_SEL ==2 
    egu_armed =bool (EGU and direct1 and tokens ==1 and not router_first and not route_sel and "egu_flag"in state and _pnf1 (direct1 ,pooled ,vec ["pre_expert_norm"]))
    _EGU_ARM [0 ]=state ["egu_flag"]if egu_armed else None 
    with torch .cuda .stream (side_stream ):
      if router_first :
        topk_ids ,topk_weights ,local_ids =_routing_only (tokens ,data ["local_start"],state ,router_ws )
      elif route_sel :
        topk_ids ,topk_weights ,local_ids =_route_sel (router_input ,tokens ,data ["local_start"],state ,router_ws ,ibuf ,ssq ,fuse ,route_work )
      else :
        topk_ids ,topk_weights ,local_ids =_route (router_input ,tokens ,data ["local_start"],state ,router_ws )
      if lane and not direct1 and not route_work :
        state ["moe"]["mod"].route (local_ids ,ibuf ,ssq ,expert_output ,0 ,LOCAL_EXPERTS ,fuse )
    _EGU_ARM [0 ]=None 
    pnf =_pnf1 (direct1 ,pooled ,vec ["pre_expert_norm"])
    if pnf or pnfm :
      expert_input =pooled 
    else :
      expert_input =torch .empty ((tokens ,D_EXPERT ),dtype =torch .bfloat16 ,device =dev )
      _rmsnorm_kernel [(tokens ,)](pooled ,vec ["pre_expert_norm"],expert_input ,N =D_EXPERT ,eps =RMS_EPS ,num_warps =8 ,launch_pdl =PDL )
  main_stream .wait_stream (side_stream )
  if not torch .cuda .is_current_stream_capturing ():
    for tensor in (topk_ids ,topk_weights ,local_ids ,router_input ,pooled ,expert_input ):
      tensor .record_stream (main_stream )
  fin ,fin_prew =None ,MOE1_FINU ==2 
  if direct1 and MOE1_FINU and tokens <=SLICED_UNPOOL_MAX_TOKENS and topk_weights .is_contiguous ():
    fin =_fin_cfg (state ["g16"],UNPOOL_SLICE ,D_EXPERT ,fin_prew )
  if fin is not None :
    m =state ["moe"]
    fy =torch .empty ((TOP_K ,D_EXPERT ),dtype =torch .float32 ,device =dev )
    fss =torch .empty (TOP_K ,dtype =torch .float32 ,device =dev )
    fpo =torch .empty (TOP_K ,dtype =torch .int32 ,device =dev )
    if egu_armed :
      state ["dmoe"].dmoe_egu_ptr (state ["egu_flag"])
    state ["dmoe"].dmoe_forward_nf (expert_input ,local_ids ,m ["w13q"],m ["gs13"],m ["w2q"],m ["gs2"],m ["normw"],fy ,fss ,fpo ,0 ,LOCAL_EXPERTS ,MOE1_CFG [0 ],(MOE1_CFG [1 ]+((200000 if ROUTEPACK_MODE in (3 ,4 )else 100000 if ROUTEPACK_MODE ==5 else 0 )if local_ids .stride (0 )==32 else 0 )),(MOE1_FLAGS |((9 if ROUTEPACK_MODE in (2 ,4 )else 1 if ROUTEPACK_MODE ==5 else 0 )if local_ids .stride (0 )==32 else 0 )),vec ["pre_expert_norm"],int (pnf )|((8 |(EGN <<4 ))if egu_armed else 0 ),RMS_EPS )
  elif direct1 :
    m =state ["moe"]
    if egu_armed :
      state ["dmoe"].dmoe_egu_ptr (state ["egu_flag"])
    state ["dmoe"].dmoe_forward (expert_input ,local_ids ,topk_weights ,m ["w13q"],m ["gs13"],m ["w2q"],m ["gs2"],m ["normw"],expert_output ,0 ,LOCAL_EXPERTS ,MOE1_CFG [0 ],(MOE1_CFG [1 ]+((200000 if ROUTEPACK_MODE in (3 ,4 )else 100000 if ROUTEPACK_MODE ==5 else 0 )if local_ids .stride (0 )==32 else 0 )),(MOE1_FLAGS |((9 if ROUTEPACK_MODE in (2 ,4 )else 1 if ROUTEPACK_MODE ==5 else 0 )if local_ids .stride (0 )==32 else 0 )),vec ["pre_expert_norm"],int (pnf )|((8 |(EGN <<4 ))if egu_armed else 0 ),RMS_EPS )
  elif lane :
    c1 ,c2 ,g1 ,g2 ,fuse =_moe_layer_pick (tokens ,not cfg ["window"])
    m =state ["moe"]
    w13q ,w2q ,fast =m ["w13q"],m ["w2q"],m ["fast"]
    fused15 =(fast and tokens >1 and (fuse &2 )and (fuse &128 )and (fuse &16384 )and c1 in (15 ,16 ,17 )and c2 ==c1 and not (fuse &4 )and not (fuse &64 ))
    if fused15 and MOE_S5 and m ["ok5"]:
      w13q ,w2q ,fast =m ["w13q5"],m ["w2q5"],2 
    if pnfm :
      assert fused15 ,"the pooler-side pre-expert norm needs the fused bs 2-64 kernel"
      m ["mod"].experts_pnf (expert_input ,local_ids ,topk_weights ,w13q ,w13q ,m ["gs13"],w2q ,w2q ,m ["gs2"],m ["normw"],ibuf ,ssq ,expert_output ,0 ,LOCAL_EXPERTS ,c1 ,c2 ,g1 ,g2 ,fast ,fuse ,xss ,RMS_EPS ,XSS_STRIDE )
    else :
      m ["mod"].experts (expert_input ,local_ids ,topk_weights ,w13q ,w13q ,m ["gs13"],w2q ,w2q ,m ["gs2"],m ["normw"],ibuf ,ssq ,expert_output ,0 ,LOCAL_EXPERTS ,c1 ,c2 ,g1 ,g2 ,fast ,fuse )
  else :
    expert_output =_experts (expert_input ,topk_weights ,local_ids ,state )
  if fin is not None :
    ffn_part =_pgemv_fin (fy ,fss ,fpo ,topk_weights ,state ["g16"],UNPOOL_SLICE ,D_EXPERT ,fin ,fin_prew )
    cols =UNPOOL_SLICE 
  elif tokens <=SLICED_UNPOOL_MAX_TOKENS :
    ffn_part =_linear (expert_output ,state ["unpool_slice"],"unpooler_slice",state )
    cols =UNPOOL_SLICE 
  else :
    ffn_part =_linear (expert_output ,dense ["unpooler"],"unpooler",state )
    cols =HIDDEN 
  stream2 =torch .empty ((tokens ,HIDDEN ),dtype =torch .float32 ,device =dev )
  hidden =torch .empty ((tokens ,HIDDEN ),dtype =torch .bfloat16 ,device =dev )
  _boundary (stream1 ,ffn_part ,vec ["ffn_residual_gate"],vec ["post_ffn_norm"],vec ["next_pre_attn_norm"],stream2 ,hidden ,stream2 ,cols ,1 ,0 ,state )
  return hidden ,stream2 ,topk_ids 
POOL16_W1Z ={"cs":4 ,"ns":3 ,"ecap":128 ,"occ":2 }
W1Z ["pooler"]=[(9 ,16 ,POOL16_W1Z )]+W1Z ["pooler"]
_MU34_RULE =True 
_MU34_MULT =(1.0 ,1.0 )
_MU34_COMB =None 
_MU34_PARENT_PARAMS =_attn_verify_params 
def _attn_verify_params (cfg ,data ):
  p =_MU34_PARENT_PARAMS (cfg ,data )
  bk =cfg ["batch"]*(cfg ["num_kv_heads"]//2 )
  if bk >=8 and p .get ("v2")==5 :
    if _MU34_RULE and cfg ["window"]:
      ns =p ["nsplit"]
      blocks =_cdiv (_n_max (cfg ,data )+8 ,64 )
      if bk *ns <=128 and blocks <=5 *ns :
        p =dict (p ,nsplit =min (blocks ,2 *ns ))
    mult =_MU34_MULT [0 ]if cfg ["window"]else _MU34_MULT [1 ]
    if mult !=1.0 :
      p =dict (p ,nsplit =max (1 ,round (p ["nsplit"]*mult )))
    if _MU34_COMB is not None :
      p =dict (p ,crb =_MU34_COMB [0 ],cw =_MU34_COMB [1 ],csc =_MU34_COMB [2 ])
  return p 
ORS_MODE =3 
ORS_LO ,ORS_HI =9 ,32 
_ORS_CFG ={"nwg":1 ,"kg":2 ,"ns":6 ,"occ":1 ,"early":0 ,"ep":0 ,"prefill":1 }
_ORS_HELPERS =(
_SHARED_SRC_004 +
'''__device__ __forceinline__ void bulk_load(void* dst, const void* src, u32 bytes, u64* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ u64 sdesc(u32 addr) {
    // K-major, 128-byte swizzle: rows of 128 bytes, 8-row atoms 1024 bytes apart
    return (u64)((addr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
'''
)
_ORS_SRC =r'''
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define TOKN {TOKN}
#define KDIM {KDIM}
#define NWG {NWG}
#define KG {KG}
#define NS {NS}
#define OCC {OCC}
#define EARLY {EARLY}
#define EP {EP}
#define PREFILL {PREFILL}
#define WAITPOS {WAITPOS}
#define NT (128*NWG+32)
{HELPERS}
{WGMMA}

extern "C" __global__ void __launch_bounds__(NT, OCC)
oresident(const u16* __restrict__ x, const unsigned char* __restrict__ w,
          u16* __restrict__ out, int M, int N)
{
#if WAITPOS == 0
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    constexpr int NK = KDIM / 64;
    constexpr int NG = NK / KG;
    constexpr int XB = TOKN * KDIM * 2;
    constexpr int WT = NWG * KG * 8192;
    constexpr int ROWS = NWG * 64;
    extern __shared__ unsigned char raw[];
    unsigned char* smem = raw + ((1024 - (sm32(raw) & 1023)) & 1023);
    unsigned char* xs = smem;
    unsigned char* ws = xs + XB;
     
    u64* full = reinterpret_cast<u64*>(ws + NS * WT);
    u64* empty = full + NS;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int row0 = blockIdx.x * ROWS;
    if (tid == 0) {
        for (int s = 0; s < NS; ++s) {
            mbar_init(full+s, 1);
            mbar_init(empty+s, NWG * 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
#if PREFILL
     
     
    __syncthreads();
    if (warp < NWG*4) {
#endif
#if WAITPOS == 1
     
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
     
     
    for (int q = tid; q < XB / 16; q += (PREFILL ? NWG*128 : NT)) {
        int kt = q / (TOKN * 8), rem = q % (TOKN * 8);
        int tok = rem / 8, c = rem % 8;
        int sw = c ^ (tok & 7);
        u32 dst = sm32(xs + (kt*TOKN+tok)*128 + sw*16);
        const u16* src = x + (tok < M ? tok : 0)*KDIM + kt*64 + c*8;
        int bytes = tok < M ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;" ::: "memory");
#if PREFILL
    } else if (lane == 0) {
        for (int i=0; i<NS && i<NG; ++i) {
            mbar_expect_tx(full+i, WT);
#pragma unroll
            for (int wg=0; wg<NWG; ++wg)
                bulk_load(ws+i*WT+wg*KG*8192,
                          w+((u64)(blockIdx.x*NWG+wg)*NK+i*KG)*8192,
                          KG*8192, full+i);
        }
    }
#endif
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    float acc[TOKN/2];
    if (warp >= NWG*4) {
        if (lane == 0) {
            for (int i = (PREFILL ? NS : 0); i < NG; ++i) {
                int s = i % NS;
                if (i >= NS) mbar_wait(empty+s, ((i/NS)-1)&1);
                mbar_expect_tx(full+s, WT);
#pragma unroll
                for (int wg = 0; wg < NWG; ++wg)
                    bulk_load(ws+s*WT+wg*KG*8192,
                              w+((u64)(blockIdx.x*NWG+wg)*NK+i*KG)*8192,
                              KG*8192, full+s);
            }
        }
    } else {
        int wg = warp >> 2;
#pragma unroll
        for (int j=0; j<TOKN/2; ++j) acc[j]=0.f;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        for (int i=0; i<NG; ++i) {
            mbar_wait(full+i%NS, (i/NS)&1);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int gk=0; gk<KG; ++gk) {
                u64 da=sdesc(sm32(ws+(i%NS)*WT+(wg*KG+gk)*8192));
                u64 db=sdesc(sm32(xs+(i*KG+gk)*TOKN*128));
#pragma unroll
                for (int s=0; s<4; ++s) wgmma(acc, da+2*s, db+2*s);
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#if EARLY
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            if (lane==0) mbar_arrive(empty+i%NS);
#else
            if (i>0) {
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                if (lane==0) mbar_arrive(empty+(i-1)%NS);
            }
#endif
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
#if EP
     
    __syncthreads();
#endif
    if (warp < NWG*4) {
        int wg = warp >> 2;
        int wr=warp&3, g=lane>>2, t=lane&3;
#pragma unroll
        for (int h=0; h<2; ++h) {
            int row=wg*64+wr*16+g+8*h;
#pragma unroll
            for (int j=0; j<TOKN/8; ++j) {
#pragma unroll
                for (int e=0; e<2; ++e) {
                    int tok=8*j+2*t+e;
                    u16 value;
                    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(value) : "f"(acc[4*j+2*h+e]));
#if EP
                    reinterpret_cast<u16*>(xs)[tok*(ROWS+8)+row]=value;
#else
                    if (tok<M) out[(u64)tok*N+row0+row]=value;
#endif
                }
            }
        }
    }
#if EP
    __syncthreads();
    for (int q=tid; q<M*(ROWS/8); q+=NT) {
        int tok=q/(ROWS/8), row=(q%(ROWS/8))*8;
        *reinterpret_cast<uint4*>(out+(u64)tok*N+row0+row) =
            *reinterpret_cast<const uint4*>(xs+(tok*(ROWS+8)+row)*2);
    }
#endif
}
'''
_ORS_KERNELS ={}
def _ors_wgmma_src (tokn ):
  nreg =tokn //2 
  outs =", ".join (f"%{i}"for i in range (nreg ))
  cons =", ".join (f'"+f"(d[{i}])'for i in range (nreg ))
  return ("__device__ __forceinline__ void wgmma(float* d, u64 da, u64 db) {\n" "    asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %"+str (nreg +2 )+", 0;\\n" f" wgmma.mma_async.sync.aligned.m64n{tokn}k16.f32.bf16.bf16 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n" f"        : {cons}\n" "        : \"l\"(da), \"l\"(db), \"r\"(1) : \"memory\");\n" "}\n")
def _ors_repack (w ):
  "[n, k] BF16 -> [n / 64][k / 64][64 rows][128 bytes], each 64 x 64 tile in the 128-byte\n    swizzle TMA would produce (16-byte chunk c of row r stored at c ^ (r % 8)); P58's repack_w1."
  n ,k =w .shape 
  t =w .view (n //64 ,64 ,k //64 ,8 ,8 ).permute (0 ,2 ,1 ,3 ,4 )
  r =torch .arange (64 ,device =w .device ).view (64 ,1 )
  src =torch .arange (8 ,device =w .device ).view (1 ,8 )^(r %8 )
  idx =src .view (1 ,1 ,64 ,8 ,1 ).expand (n //64 ,k //64 ,64 ,8 ,8 )
  return torch .gather (t ,3 ,idx ).contiguous ()
def _ors_smem (tokn ,k ,p ):
  return 1024 +tokn *k *2 +p ["ns"]*p ["nwg"]*p ["kg"]*8192 +p ["ns"]*16 
def _ors_kernel (tokn ,k ,p ,waitpos ):
  key =(tokn ,k ,waitpos )+tuple (p [t ]for t in ("nwg","kg","ns","occ","early","ep","prefill"))
  kern =_ORS_KERNELS .get (key )
  if kern is None :
    src =_ORS_SRC .replace ("{HELPERS}",_ORS_HELPERS ).replace ("{WGMMA}",_ors_wgmma_src (tokn ))
    values =dict (TOKN =tokn ,KDIM =k ,NWG =p ["nwg"],KG =p ["kg"],NS =p ["ns"],OCC =p ["occ"],EARLY =p ["early"],EP =p ["ep"],PREFILL =p ["prefill"],WAITPOS =waitpos )
    for name ,val in values .items ():
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =src ,options =("-std=c++17","-arch=sm_90a"))
    fk =mod .get_function ("oresident")
    fk .max_dynamic_shared_size_bytes =_ors_smem (tokn ,k ,p )
    fn =fk .kernel if isinstance (fk ,cupy .RawKernel )else fk 
    _ORS_KERNELS [key ]=kern =(fk ,int (fn .ptr ))
  return kern 
def _ors_ok (p ,m ,n ,k ):
  tokn =(m +7 )//8 *8 
  return (1 <=m <=64 and k %(64 *p ["kg"])==0 and n %(64 *p ["nwg"])==0 and k <=2048 and p ["ns"]>=1 and _ors_smem (tokn ,k ,p )<=227 *1024 )
def _ors (x ,state ,m ,n ,k ,mode ):
  wp =state .get ("ors_w")
  p =_ORS_CFG 
  if (wp is None or mode not in (1 ,2 ,3 )or not _ors_ok (p ,m ,n ,k )or x .shape [1 ]!=k or not x .is_contiguous ()or x .data_ptr ()%16 or wp .numel ()!=n *k ):
    return None 
  tokn =(m +7 )//8 *8 
  kern =_ors_kernel (tokn ,k ,p ,1 if mode ==3 else 0 )
  smem =_ors_smem (tokn ,k ,p )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  ptrs =[ctypes .c_uint64 (v )for v in (x .data_ptr (),wp .data_ptr (),out .data_ptr ())]
  ints =[ctypes .c_int32 (v )for v in (m ,n )]
  params =(ctypes .c_void_p *5 )(*[ctypes .addressof (v )for v in ptrs +ints ])
  grid ,block =n //(64 *p ["nwg"]),128 *p ["nwg"]+32 
  if mode ==1 :
    global _LIBCUDA 
    if _LIBCUDA is None :
      _LIBCUDA =ctypes .CDLL ("libcuda.so.1")
      _LIBCUDA .cuTensorMapEncodeTiled .restype =ctypes .c_int 
      _LIBCUDA .cuLaunchKernel .restype =ctypes .c_int 
    rc =_LIBCUDA .cuLaunchKernel (ctypes .c_void_p (kern [1 ]),grid ,1 ,1 ,block ,1 ,1 ,int (smem ),ctypes .c_void_p (torch .cuda .current_stream ().cuda_stream ),params ,None )
    if rc !=0 :
      raise RuntimeError (f"oresident launch failed: {rc}")
  else :
    _w1z_launch (kern ,grid ,block ,smem ,params )
  return out 
def _ors_modes ():
  return (ORS_MODE ,)
_ORS_PARENT_LINEAR =_linear 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  if name =="o"and ORS_MODE and ORS_LO <=x .shape [0 ]<=ORS_HI :
    out =_ors (x ,state ,x .shape [0 ],w .shape [0 ],x .shape [1 ],ORS_MODE )
    if out is not None :
      return out 
  return _ORS_PARENT_LINEAR (x ,w ,name ,state ,cnt )
_ORS_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_ORS_PARENT_PREPARE (weights )
  w =state ["dense"]["o"]
  n ,k =w .shape 
  if n %64 ==0 and k %128 ==0 :
    state ["ors_w"]=_ors_repack (w )
    for mode in _ors_modes ():
      if mode in (1 ,2 ,3 ):
        for m in range (max (1 ,ORS_LO ),ORS_HI +1 ,8 ):
          tokn =(m +7 )//8 *8 
          if _ors_ok (_ORS_CFG ,tokn ,n ,k ):
            _ors_kernel (tokn ,k ,_ORS_CFG ,1 if mode ==3 else 0 )
  return state 
_ORS_SLIDING =[False ]
_ORS_GATE_LINEAR =_linear 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  if name =="o"and not _ORS_SLIDING [0 ]:
    return _ORS_PARENT_LINEAR (x ,w ,name ,state ,cnt )
  return _ORS_GATE_LINEAR (x ,w ,name ,state ,cnt )
_ORS_PARENT_KERNEL_FN =kernel_fn 
def kernel_fn (data ,state ):
  _ORS_SLIDING [0 ]=bool (data ["config"]["window"])
  return _ORS_PARENT_KERNEL_FN (data ,state )
ORS8_LAYERS =1 
ORS8_NS =8 
ORS8_MAX_TOKENS =1 
_ORS8_MODE =[ORS8_LAYERS ,ORS8_NS ]
def _ors8_cfg (ns ):
  return dict (_ORS_CFG ,ns =ns )
def _ors8 (x ,state ,m ,n ,k ,p ):
  wp =state .get ("ors_w")
  if (wp is None or not _ors_ok (p ,m ,n ,k )or x .shape [1 ]!=k or not x .is_contiguous ()or x .data_ptr ()%16 or wp .numel ()!=n *k ):
    return None 
  tokn =(m +7 )//8 *8 
  kern =_ors_kernel (tokn ,k ,p ,1 )
  smem =_ors_smem (tokn ,k ,p )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  ptrs =[ctypes .c_uint64 (v )for v in (x .data_ptr (),wp .data_ptr (),out .data_ptr ())]
  ints =[ctypes .c_int32 (v )for v in (m ,n )]
  params =(ctypes .c_void_p *5 )(*[ctypes .addressof (v )for v in ptrs +ints ])
  _w1z_launch (kern ,n //(64 *p ["nwg"]),128 *p ["nwg"]+32 ,smem ,params )
  return out 
_ORS8_PARENT_LINEAR =_linear 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  layers ,ns =_ORS8_MODE 
  if name =="o"and layers and 1 <=x .shape [0 ]<=ORS8_MAX_TOKENS and (layers ==2 or _ORS_SLIDING [0 ]):
    out =_ors8 (x ,state ,x .shape [0 ],w .shape [0 ],x .shape [1 ],_ors8_cfg (ns ))
    if out is not None :
      return out 
  return _ORS8_PARENT_LINEAR (x ,w ,name ,state ,cnt )
_ORS8_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_ORS8_PARENT_PREPARE (weights )
  if state .get ("ors_w")is not None :
    n ,k =state ["dense"]["o"].shape 
    p =_ors8_cfg (ORS8_NS )
    if ORS8_LAYERS and _ors_ok (p ,8 ,n ,k ):
      _ors_kernel (8 ,k ,p ,1 )
  return state 
PWW ={"unpooler":((9 ,16 ,2 ),(17 ,32 ,3 )),"pooler":((9 ,16 ,1 ),)}
FTE_MIN ,FTE_MAX =17 ,32 
_PWW_KERNELS ={}
_PWW_PRO ="    for (int idx = tid; idx < ROWS * TPX; idx += NT) exct[idx] = 0.f;\n    __syncthreads();\n"
_PWW_ISSUE ='''    if (warp == NWG * 4 && lane == 0) {  // producer: weights only (immutable), before the PDL wait
        for (int j = 0; j < PWWP && j < nk; ++j) {
            mbar_expect_tx(&fullw[j], WT);
#pragma unroll
            for (int q = 0; q < NWG; ++q)
                bulk_load(wring + j * WT + q * KG * 6144,
                          wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + j) * KG * 6144, KG * 6144, &fullw[j]);
        }
    }
'''
_PWW_LOOP ="                if (j < nk) {\n                    const int st = j % NSW;"
def _pww_source (src ,pp ):
  entry ="\n  "+_PDL_ENTRY +"\n"
  assert src .count (entry )==1 and src .count (_PWW_PRO )==1 and src .count (_PWW_LOOP )==1 
  src =src .replace (entry ,"\n")
  src =src .replace (_PWW_PRO ,_PWW_PRO +_PWW_ISSUE +"    "+_PDL_ENTRY +"\n")
  src =src .replace (_PWW_LOOP ,_PWW_LOOP .replace ("if (j < nk) {","if (j < nk && j >= PWWP) {"))
  return "#define PWWP %d\n"%pp +src 
def _pww_kernel (tokn ,cs ,ns ,ecap ,occ ,sb ,pp ,kg =W1Z_KG ):
  key =(tokn ,cs ,ns ,ecap ,occ ,kg ,sb ,ZD ,W1Z_EXG if tokn <=W1Z_EXG_MAX_M else 0 )
  k =_PWW_KERNELS .get ((pp ,)+key )
  if k is None :
    src =_W1ZSRC .replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    for name ,val in zip (("TOKN","CS","NS","ECAP","OCC","KG","SB","ZD","EXG"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =_pww_source (_pdl_src (src ),pp ),options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("w1zgemm")
    k .max_dynamic_shared_size_bytes =_w1z_smem (tokn ,cs ,ns ,ecap ,kg ,sb )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _PWW_KERNELS [(pp ,)+key ]=k =(k ,int (fn .ptr ))
  return k 
_PWW_W1Z_PARENT =_W1Z_PARENT 
def _W1Z_PARENT (x ,name ,g ,m ,n ,k ):
  pp =next ((pp for lo ,hi ,pp in PWW .get (name ,())if lo <=m <=hi ),0 )
  p =next ((p for lo ,hi ,p in W1Z [name ]if lo <=m <=hi ),None )
  if (pp <=0 or p is None or pp >p ["ns"]or (_W1Z_BIT [name ]==4 and W1Z_QKV_PICK )or n !=g ["n"]or k !=g ["k"]or x .shape [1 ]!=k or not x .is_contiguous ()or x .data_ptr ()%16 ):
    return _PWW_W1Z_PARENT (x ,name ,g ,m ,n ,k )
  exc =g ["exc"].get (p ["cs"])
  if exc is None or exc [1 ]>p ["ecap"]or not _w1z_ok (p ,m ,n ,k ):
    return _PWW_W1Z_PARENT (x ,name ,g ,m ,n ,k )
  (off ,pos ,val ),_ =exc 
  tokn =((m +7 )//8 )*8 
  cs ,ns ,ecap ,occ =p ["cs"],p ["ns"],p ["ecap"],p ["occ"]
  sb =_w1z_sb (p ,m ,n ,k )
  kern =_pww_kernel (tokn ,cs ,ns ,ecap ,occ ,sb ,pp )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (t .data_ptr ())for t in (out ,g ["wz"],g ["e0"],off ,pos ,val )]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k )]
  xgp =ctypes .c_uint64 (x .data_ptr ())
  params =(ctypes .c_void_p *11 )(taddr ,*[ctypes .addressof (v )for v in ptrs +ints +[xgp ]])
  _w1z_launch (kern ,(n //64 )*cs ,192 ,_w1z_smem (tokn ,cs ,ns ,ecap ,sb =sb ),params )
  del tbuf 
  return out 
def _pww_compile (state ):
  for name ,ranges in PWW .items ():
    g =state .get ("w1z",{}).get (name )
    if g is None :
      continue 
    for plo ,phi ,pp in ranges :
      for m in range (plo ,phi +1 ):
        p =next ((p for lo ,hi ,p in W1Z [name ]if lo <=m <=hi ),None )
        if p is None or not 0 <pp <=p ["ns"]:
          continue 
        exc =g ["exc"].get (p ["cs"])
        if exc is None or exc [1 ]>p ["ecap"]or not _w1z_ok (p ,m ,g ["n"],g ["k"]):
          continue 
        sb =_w1z_sb (p ,m ,g ["n"],g ["k"])
        _pww_kernel ((m +7 )//8 *8 ,p ["cs"],p ["ns"],p ["ecap"],p ["occ"],sb ,pp )
_FTE_OLD ="  pdl_wait();\n  pdl_trigger();  // layer: the unpooler GEMV after us may launch now (it waits for our completion)\n"
_FTE_NEW =("  const bool fte = gridDim.x >= %d && gridDim.x <= %d;  // gridDim.x = tokens\n" "  if (fte) pdl_trigger();  // the w1z unpooler pre-issues weights during our wait, then waits for us\n" "  pdl_wait();\n" "  if (!fte) pdl_trigger();\n")%(FTE_MIN ,FTE_MAX )
assert MOE_CUDA_SRC .count (_FTE_OLD )==1 
MOE_CUDA_SRC =MOE_CUDA_SRC .replace (_FTE_OLD ,_FTE_NEW )
def _build ():
  return load_inline (name ="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte",cpp_sources =MOE_CPP_SRC ,cuda_sources =MOE_CUDA_SRC ,functions =["init_all","forward","route","experts","experts_pnf"],extra_cuda_cflags =["-O3","-std=c++20"],verbose =False ,)
_PWW_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_PWW_PARENT_PREPARE (weights )
  _pww_compile (state )
  return state 
PWWX ={"pooler":((17 ,32 ,1 ),)}
_PWWX_KERNELS ={}
_PWWX_PRO =("    for (int idx = tid; idx < ROWS * TPX; idx += NT) exct[idx] = 0.f;\n#endif\n" "    __syncthreads();\n")
_PWWX_ISSUE ='''    if (warp == NWG * 4 && lane == 0) {  // producer: weights only (immutable), before the PDL wait
        for (int j = 0; j < PWWP && j < nk; ++j) {
            mbar_expect_tx(&fullw[j], WT);
#pragma unroll
            for (int q = 0; q < NWG; ++q)
                bulk_load(wring + j * WT + q * KG * 6144,
                          wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + j) * KG * 6144, KG * 6144, &fullw[j]);
        }
    }
'''
_PWWX_W =("                mbar_expect_tx(&fullw[st], WT);\n#pragma unroll\n" "                for (int q = 0; q < NWG; ++q)\n" "                    bulk_load(wring + st * WT + q * KG * 6144,\n" "                              wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + i) * KG * 6144,\n" "                              KG * 6144, &fullw[st]);\n")
def _pwwx_source (src ,pp ):
  entry ="\n  "+_PDL_ENTRY +"\n"
  assert src .count (entry )==1 and src .count (_PWWX_PRO )==1 and src .count (_PWWX_W )==2 
  src =src .replace (entry ,"\n")
  src =src .replace (_PWWX_PRO ,_PWWX_PRO +_PWWX_ISSUE +"    "+_PDL_ENTRY +"\n")
  src =src .replace (_PWWX_W ,"                if (i >= PWWP) {\n"+_PWWX_W +"                }\n")
  return "#define PWWP %d\n"%pp +src 
def _pwwx_kernel (tokn ,p ,pp ):
  key =(pp ,tokn )+tuple (p [t ]for t in ("cs","xp","nx","nw","ecap","occ","sb","pitch"))+(ZD ,)
  k =_PWWX_KERNELS .get (key )
  if k is None :
    src =_px_source (p ["sb"],p ["pitch"]).replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    values =dict (TOKN =tokn ,NWG =1 ,CS =p ["cs"],XP =p ["xp"],NSX =p ["nx"],NSW =p ["nw"],KG =2 ,ECAP =p ["ecap"],OCC =p ["occ"],IP =0 ,OUT_FP32 =0 ,REDG =0 ,ROT =0 ,WL =1 ,XB =tokn ,XCP =0 ,ZC =1 ,SAFE_RS =1 ,ZD =ZD )
    for name ,val in values .items ():
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =_pwwx_source (_pdl_src (src ),pp ),options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("pxgemm")
    k .max_dynamic_shared_size_bytes =_px_smem (tokn ,p )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _PWWX_KERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
_PWWX_PX_PARENT =_px 
def _px (x ,name ,g ,m ,n ,k ,p ):
  pp =next ((pp for lo ,hi ,pp in PWWX .get (name ,())if lo <=m <=hi ),0 )
  if (pp <=0 or pp >p ["nw"]or _qpd_for (name ,m )or n !=g ["n"]or k !=g ["k"]or x .shape [1 ]!=k or not x .is_contiguous ()or x .data_ptr ()%16 ):
    return _PWWX_PX_PARENT (x ,name ,g ,m ,n ,k ,p )
  exc =g ["exc"].get (p ["cs"])
  if exc is None or exc [1 ]>p ["ecap"]or not _px_ok (p ,m ,n ,k ):
    return _PWWX_PX_PARENT (x ,name ,g ,m ,n ,k ,p )
  (off ,pos ,val ),_ =exc 
  tokn =(m +7 )//8 *8 
  kern =_pwwx_kernel (tokn ,p ,pp )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tw =(ctypes .c_uint64 *16 )()
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (v )for v in (out .data_ptr (),0 ,0 ,g ["wz"].data_ptr (),x .data_ptr (),g ["e0"].data_ptr (),off .data_ptr (),pos .data_ptr (),val .data_ptr ())]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k ,k )]
  params =(ctypes .c_void_p *15 )(ctypes .addressof (tw ),taddr ,*[ctypes .addressof (v )for v in ptrs +ints ])
  _w1z_launch (kern ,(n //64 )*p ["cs"],192 ,_px_smem (tokn ,p ),params )
  del tbuf 
  return out 
def _pwwx_compile (state ):
  for name ,ranges in PWWX .items ():
    g =state .get ("w1z",{}).get (name )
    if g is None :
      continue 
    for plo ,phi ,pp in ranges :
      for lo ,hi ,p in PX .get (name ,()):
        exc =g ["exc"].get (p ["cs"])
        if exc is None or exc [1 ]>p ["ecap"]or not 0 <pp <=p ["nw"]:
          continue 
        for tokn in range ((max (lo ,plo )+7 )//8 *8 ,min (hi ,phi )+1 ,8 ):
          if _px_ok (p ,tokn ,g ["n"],g ["k"]):
            _pwwx_kernel (tokn ,p ,pp )
_PWWX_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_PWWX_PARENT_PREPARE (weights )
  if PX_ON :
    _pwwx_compile (state )
  return state 
MOE1_CFG =(MOE1_CFG [0 ],312 )
MOE1_FLAGS =(MOE1_FLAGS &0xFF )|(3 <<8 )
_MU38_FDIV =1 
_MU38_REMAP ={44 :50 ,46 :51 ,47 :52 }
_MU38_PARENT_PICK =_moe_layer_pick 
def _moe_layer_pick (tokens ,full_layer =False ):
  c1 ,c2 ,g1 ,g2 ,fuse =_MU38_PARENT_PICK (tokens ,full_layer )
  if _MU38_FDIV and tokens >64 :
    c1 =_MU38_REMAP .get (c1 ,c1 )
    c2 =_MU38_REMAP .get (c2 ,c2 )
  return c1 ,c2 ,g1 ,g2 ,fuse 
PWS =(2 ,8 )
PWS_SMEM =120 *1024 
FTE8_MIN ,FTE8_MAX =2 ,8 
_PSRC_PW =_PSRC .replace (_PSRC_X ,"    "+_PDL_ENTRY +"\n"+_PSRC_X )
assert _PSRC .count (_PSRC_X )==1 and _PSRC .count (_PDL_ENTRY )==0 
_PKERNELS_PW ={}
def _pkernel_pw (t_tiles ,nw ,rw ,cs ,u ,kc ):
  key =(t_tiles ,nw ,rw ,cs ,u ,kc )
  if key not in _PKERNELS_PW :
    src =_PSRC_PW 
    for name ,val in zip (("T_TILES","NW","RW","CS","U","KC","HAS_LO","OUT_FP32"),key +(0 ,0 )):
      src =src .replace ("{"+name +"}",str (int (val )))
    kern =_PDLKernel (cupy .RawKernel (src ,"pgemv",options =("--std=c++17",)))
    smem =max (_psmem (t_tiles ,nw ,rw ,cs ,kc ),PWS_SMEM )
    if smem >48 *1024 :
      kern .max_dynamic_shared_size_bytes =smem 
    _PKERNELS_PW [key ]=kern 
  return _PKERNELS_PW [key ]
def _pws_cfg (g ,m ,n ,k ):
  "The slice's p config at m tokens if PWS covers it, else None (the parent's GEMV)."
  if not PWS [0 ]<=m <=PWS [1 ]:
    return None 
  c =next ((c for bound ,c in _gemv16_cfgs ("unpooler_slice")if m <=bound ),None )
  w =g ["p"].get ("unpooler_slice")
  if c is None or c [0 ]!="p"or w is None :
    return None 
  p =c [1 ]
  if not _p_ok (p ,m ,n ,k )or n !=w .shape [0 ]*16 or k !=w .shape [1 ]*32 :
    return None 
  return p 
_PWS_GEMV16_PARENT =_gemv16 
def _gemv16 (x ,name ,g ,m ,n ,k ):
  p =_pws_cfg (g ,m ,n ,k )if name =="unpooler_slice"else None 
  if p is None :
    return _PWS_GEMV16_PARENT (x ,name ,g ,m ,n ,k )
  w =g ["p"]["unpooler_slice"]
  t_tiles ,kc =(m +7 )//8 ,k //p ["cs"]
  kern =_pkernel_pw (t_tiles ,p ["nw"],p ["rw"],p ["cs"],p ["u"],kc )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    kern (((n //(16 *p ["rw"]))*p ["cs"],),(p ["nw"]*32 ,),(np .uint64 (x .data_ptr ()),np .uint64 (w .data_ptr ()),np .uint64 (w .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (m ),np .int32 (n ),np .int32 (k )),shared_mem =max (_psmem (t_tiles ,p ["nw"],p ["rw"],p ["cs"],kc ),PWS_SMEM ))
  return out 
_FTE8_NEW =("  const bool fte = (gridDim.x >= %d && gridDim.x <= %d) || (gridDim.x >= %d && gridDim.x <= %d);" "  // gridDim.x = tokens\n" "  if (fte) pdl_trigger();  // the unpooler pre-issues weights during our wait, then waits for us\n" "  pdl_wait();\n" "  if (!fte) pdl_trigger();\n")%(FTE8_MIN ,FTE8_MAX ,FTE_MIN ,FTE_MAX )
assert MOE_CUDA_SRC .count (_FTE_NEW )==1 
MOE_CUDA_SRC =MOE_CUDA_SRC .replace (_FTE_NEW ,_FTE8_NEW )
def _build ():
  return load_inline (name ="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38",cpp_sources =MOE_CPP_SRC ,cuda_sources =MOE_CUDA_SRC ,functions =["init_all","forward","route","experts","experts_pnf"],extra_cuda_cflags =["-O3","-std=c++20"],verbose =False ,)
_PWS_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_PWS_PARENT_PREPARE (weights )
  for m in range (PWS [0 ],PWS [1 ]+1 ):
    p =_pws_cfg (state ["g16"],m ,UNPOOL_SLICE ,D_EXPERT )
    if p is not None :
      _pkernel_pw ((m +7 )//8 ,p ["nw"],p ["rw"],p ["cs"],p ["u"],D_EXPERT //p ["cs"]).compile ()
  return state 
_V13_SRC =(
'''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
struct alignas(64) TMap { u64 opaque[16]; };

#define TOKN {TOKN}
#define CS {CS}
#define NS {NS}
#define EPI {EPI}
#define KW {KW}
#define WAVE {WAVE}
#define PW {PW}
#define NWG 1
#define BK 64
#define RB (BK * 2)
#define NT (128 * KW + 32)
#define WB 6672
''' +
_SHARED_SRC_004 +
'''__device__ __forceinline__ void tma2d(void* dst, const TMap* map, int c0, int c1, u64* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(sm32(dst)), "l"((u64)map), "r"(c0), "r"(c1), "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, u32 bytes, u64* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)) : "memory");
}
__device__ __forceinline__ u64 sdesc(u32 addr) {
    // K-major, 128-byte swizzle: rows of 128 bytes, 8-row atoms 1024 bytes apart
    return (u64)((addr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ u16 bf16_rn(float v) {
    u16 h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

{WGMMA}

#if EPI == 10
''' +
_SHARED_SRC_002 +
r'''    } while (0)
#endif

__device__ __forceinline__ u32 bmul2(u32 a, u32 m2) {
     
    u32 r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(m2), "r"(0x80008000u));
    return r;
}
 
__device__ __forceinline__ void dec8w(u32 lo0, u32 lo1, u32 z, u32 ba, u32 bb, u32 m2, u32* p) {
    const u32 ha = ((z << 4) & 0x80808080u) | (z & 0x07070707u) | (ba & 0x08080808u);
    const u32 hb = (z & 0x80808080u) | ((z >> 4) & 0x07070707u) | (bb & 0x08080808u);
    p[0] = bmul2(__byte_perm(lo0, ha, 0x5140), m2);
    p[1] = bmul2(__byte_perm(lo0, ha, 0x7362), m2);
    p[2] = bmul2(__byte_perm(lo1, hb, 0x5140), m2);
    p[3] = bmul2(__byte_perm(lo1, hb, 0x7362), m2);
}
 
 
__device__ __forceinline__ void v13_decode(const unsigned char* __restrict__ pb, int tid, u32 (&f)[16]) {
    const u32 hdr = *reinterpret_cast<const u32*>(pb + 6144);
    const u32 m2 = ((2u * (hdr & 0xFFu) + 127u) << 7) * 0x00010001u;
    const uint4 q = *reinterpret_cast<const uint4*>(pb + tid * 16);
    const uint4 q8 = *reinterpret_cast<const uint4*>(pb + 2048 + tid * 16);
    const uint4 z = *reinterpret_cast<const uint4*>(pb + 4096 + tid * 16);
    const u32 w = *reinterpret_cast<const u32*>(pb + 6160 + tid * 4);
    dec8w(q.x, q.y, z.x, w << 3, w << 2, m2, f);
    dec8w(q.z, q.w, z.y, w << 1, w, m2, f + 4);
    dec8w(q8.x, q8.y, z.z, w >> 1, w >> 2, m2, f + 8);
    dec8w(q8.z, q8.w, z.w, w >> 3, w >> 4, m2, f + 12);
}

extern "C" __global__ void
#if EPI == 10
__cluster_dims__(CS, 1, 1)
#endif
__launch_bounds__(NT, 1)
v13(const __grid_constant__ TMap tmx, void* __restrict__ dst, int M, int N, int K, void* __restrict__ outp,
    const unsigned char* __restrict__ wz)
{
    constexpr int XT = TOKN * RB;           // x bytes per stage (rows past M arrive as TMA zeros)
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (sm32(smem_raw) & 1023)) & 1023);
    unsigned char* xring = smem;
    unsigned char* pring = xring + NS * XT;
    u64* full = reinterpret_cast<u64*>(pring + NS * WB);
    u64* emptyb = full + NS;

     
     
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rank = (int)(blockIdx.x % CS);
    const int cid = (int)(blockIdx.x / CS);
    const int row0 = cid * 64;
    const int nkt = K / BK;
    const int kt0 = rank * nkt / CS, nk = (rank + 1) * nkt / CS - kt0;
    if (tid == 0) {
        for (int i = 0; i < NS; ++i) {
            mbar_init(&full[i], 1);
            mbar_init(&emptyb[i], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmx) : "memory");
    }
    __syncthreads();

    float acc[TOKN / 2];
    if (warp == 4 * KW) {
        if (lane == 0) {
#if WAVE
             
             
            const int gc = WAVE * CS, nkm = (nkt + CS - 1) / CS;
            const unsigned char* src = wz + ((u64)(blockIdx.x / gc) * nkm * gc + blockIdx.x % gc) * WB;
            const u64 wst = (u64)gc * WB;
#else
            const unsigned char* src = wz + ((u64)(row0 / 64) * nkt + kt0) * WB;
            const u64 wst = WB;
#endif
            int i0 = 0;
#if PW
             
            i0 = nk < PW ? nk : PW;
            for (int i = 0; i < i0; ++i) {
                mbar_expect_tx(&full[i], WB + XT);
                bulk_load(pring + i * WB, src + (u64)i * wst, WB, &full[i]);
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int i = 0; i < i0; ++i) tma2d(xring + i * XT, &tmx, (kt0 + i) * BK, 0, &full[i]);
#endif
            for (int i = i0; i < nk; ++i) {
                const int st = i % NS;
                if (i >= NS) mbar_wait(&emptyb[st], ((i / NS) - 1) & 1);
                mbar_expect_tx(&full[st], WB + XT);
                bulk_load(pring + st * WB, src + (u64)i * wst, WB, &full[st]);
                tma2d(xring + st * XT, &tmx, (kt0 + i) * BK, 0, &full[st]);
            }
        }
        __syncwarp();
    } else {
#if KW == 1
        constexpr int wg = 0;
#else
        const int wg = warp >> 2;
#endif
        const int ct = tid & 127;
#pragma unroll
        for (int j = 0; j < TOKN / 2; ++j) acc[j] = 0.f;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
         
         
         
         
        u32 fa[16], fb[16];
        const int nku = (nk - wg + KW - 1) / KW;
#define V13_STEP(F, U)                                                                                  \
        {                                                                                               \
            const int i_ = KW * (U) + wg;                                                               \
            const int st_ = i_ % NS;                                                                    \
            mbar_wait(&full[st_], (i_ / NS) & 1);                                                       \
            v13_decode(pring + st_ * WB, ct, F);                                                        \
            const u64 dx = sdesc(sm32(xring + st_ * XT));                                               \
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");                                     \
            _Pragma("unroll")                                                                           \
            for (int s = 0; s < 4; ++s) wgmma_rs(acc, F[2 * s], F[8 + 2 * s], F[2 * s + 1], F[9 + 2 * s], dx + 2 * s); \
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");                              \
            if ((U) > 0) {                                                                              \
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");                          \
                if (lane == 0 && (warp & 3) == 0) mbar_arrive(&emptyb[(i_ - KW) % NS]);                 \
            }                                                                                           \
        }
        for (int u = 0; u < nku; u += 2) {
            V13_STEP(fa, u)
            if (u + 1 < nku) V13_STEP(fb, u + 1)
        }
#undef V13_STEP
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#if KW == 2
         
        float4* scr = reinterpret_cast<float4*>(xring);
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (wg == 1) {
#pragma unroll
            for (int j = 0; j < TOKN / 8; ++j)
                scr[j * 128 + ct] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (wg == 0) {
#pragma unroll
            for (int j = 0; j < TOKN / 8; ++j) {
                const float4 v = scr[j * 128 + ct];
                acc[4 * j] += v.x;
                acc[4 * j + 1] += v.y;
                acc[4 * j + 2] += v.z;
                acc[4 * j + 3] += v.w;
            }
        }
#endif
        if (wg == 0) {
#if EPI == 10
            CL_RANKS(cl_export, acc, reinterpret_cast<float4*>(dst) + ((u64)cid * CS + rank) * JT * NC, tid, M);
#else
            const int gq = lane >> 2, t = lane & 3;
            const int r = row0 + warp * 16 + gq;
            u16* o = reinterpret_cast<u16*>(dst) + r;
#pragma unroll
            for (int j = 0; j < TOKN / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int tok = 8 * j + 2 * t + e;
                    if (tok < M) {
                        o[(u64)tok * N] = bf16_rn(acc[4 * j + e]);
                        o[(u64)tok * N + 8] = bf16_rn(acc[4 * j + 2 + e]);
                    }
                }
            }
#endif
        }
    }
#if EPI == 10
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp < 4) {
        const int gq = lane >> 2, t = lane & 3;
        const int r = row0 + warp * 16 + gq;
        CL_RANKS(cl_reduce, acc, reinterpret_cast<const float4*>(dst) + (u64)cid * CS * JT * NC, tid, M);
        CL_RANKS(cl_store, acc, reinterpret_cast<u16*>(outp) + r, t, M, N);
    }
#endif
}
'''
)
_V13_KERNELS ={}
_V13_WB =6672 
def _v13_smem (tokn ,ns ):
  return 1024 +ns *(tokn *128 +_V13_WB )+16 *ns 
def _v13_kernel (tokn ,cs ,ns ,epi ,kw ,wave ,pw ):
  key =(tokn ,cs ,ns ,epi ,kw ,wave ,pw )
  k =_V13_KERNELS .get (key )
  if k is None :
    src =_V13_SRC .replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    for name ,val in zip (("TOKN","CS","NS","EPI","KW","WAVE","PW"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =src ,options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("v13")
    k .max_dynamic_shared_size_bytes =_v13_smem (tokn ,ns )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _V13_KERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
def _v13_bits (w ):
  n ,k =w .shape 
  b =w .contiguous ().view (torch .int16 ).view (n //64 ,64 ,k //64 ,64 ).permute (0 ,2 ,1 ,3 ).reshape (-1 ,4096 )
  return b .to (torch .int32 )&0xFFFF 
def _v13_maps (dev ):
  tid =torch .arange (128 ,device =dev ).view (128 ,1 ,1 )
  hf =torch .arange (2 ,device =dev ).view (1 ,2 ,1 )
  j =torch .arange (16 ,device =dev ).view (1 ,1 ,16 )
  w ,g ,t =tid //32 ,(tid %32 )//4 ,tid %4 
  kofs =torch .tensor ([0 ,1 ,8 ,9 ],device =dev )[j %4 ]
  return (16 *w +8 *hf +g )*64 +16 *(j //4 )+kofs +2 *t 
def _v13_shift (dev ):
  hf =torch .arange (2 ,device =dev ).view (1 ,1 ,2 ,1 ,1 ,1 )
  c8 =torch .arange (2 ,device =dev ).view (1 ,1 ,1 ,2 ,1 ,1 )
  h =torch .arange (2 ,device =dev ).view (1 ,1 ,1 ,1 ,2 ,1 )
  b =torch .arange (4 ,device =dev ).view (1 ,1 ,1 ,1 ,1 ,4 )
  return 8 *b +2 *(2 *hf +c8 )+h 
def _v13_pack (w ):
  bits =_v13_bits (w )
  nb ,dev =bits .shape [0 ],bits .device 
  ex8 ,sgn =(bits >>7 )&0xFF ,bits >>15 
  nz =(bits &0x7FFF )!=0 
  emax =torch .where (nz ,ex8 ,torch .zeros_like (ex8 )).amax (1 )
  emin =torch .where (nz ,ex8 ,torch .full_like (ex8 ,255 )).amin (1 )
  e0 =torch .div (emax -30 ,2 ,rounding_mode ="floor").clamp (min =0 )
  if bool ((emin <2 *e0 +1 ).any ())or bool ((emax >2 *e0 +31 ).any ())or bool ((e0 >63 ).any ()):
    return None 
  es =torch .where (nz ,ex8 -2 *e0 [:,None ],torch .zeros_like (ex8 ))
  lob =torch .where (nz ,((es &1 )<<7 )|(bits &0x7F ),torch .zeros_like (bits ))
  off =es >>1 
  code =(sgn <<3 )|(off &7 )
  src =_v13_maps (dev )
  lo =lob [:,src .permute (1 ,0 ,2 ).reshape (-1 )].to (torch .uint8 )
  cq =code [:,src .reshape (-1 )].view (nb ,128 ,2 ,2 ,2 ,4 )
  nib =(cq [:,:,:,:,0 ,:]|(cq [:,:,:,:,1 ,:]<<4 )).to (torch .uint8 ).reshape (nb ,2048 )
  bq =(off >>3 )[:,src .reshape (-1 )].view (nb ,128 ,2 ,2 ,2 ,4 ).to (torch .int64 )
  word =(bq <<_v13_shift (dev )).sum (dim =(2 ,3 ,4 ,5 ))
  word =torch .where (word >=2 **31 ,word -2 **32 ,word ).to (torch .int32 ).contiguous ()
  hdr =torch .zeros (nb ,4 ,dtype =torch .int32 ,device =dev )
  hdr [:,0 ]=e0 .to (torch .int32 )
  return torch .cat ([lo ,nib ,hdr .view (torch .uint8 ),word .view (torch .uint8 )],1 ).contiguous ()
def _v13_exact (blk ,w ):
  bits =_v13_bits (w )
  nb ,dev =blk .shape [0 ],blk .device 
  if tuple (blk .shape )!=(nb ,_V13_WB ):
    return False 
  src =_v13_maps (dev )
  lo =torch .empty (nb ,4096 ,dtype =torch .int32 ,device =dev )
  lo [:,src .permute (1 ,0 ,2 ).reshape (-1 )]=blk [:,:4096 ].to (torch .int32 )
  z =blk [:,4096 :6144 ].to (torch .int32 ).view (nb ,128 ,2 ,2 ,1 ,4 )
  code =torch .empty (nb ,4096 ,dtype =torch .int32 ,device =dev )
  code [:,src .reshape (-1 )]=torch .cat ([z &0xF ,z >>4 ],4 ).reshape (nb ,4096 )
  e0 =(blk [:,6144 :6148 ].contiguous ().view (torch .int32 ).view (nb ).to (torch .int64 )&0xFF ).double ()
  word =blk [:,6160 :6672 ].contiguous ().view (torch .int32 ).view (nb ,128 ).to (torch .int64 )&0xFFFFFFFF 
  bq =(word .view (nb ,128 ,1 ,1 ,1 ,1 )>>_v13_shift (dev ))&1 
  b3 =torch .empty (nb ,4096 ,dtype =torch .int32 ,device =dev )
  b3 [:,src .reshape (-1 )]=bq .reshape (nb ,4096 ).to (torch .int32 )
  raw =((code >>3 )<<15 )|(((b3 <<3 )|(code &7 ))<<8 )|lo 
  rawf =torch .where (raw >=32768 ,raw -65536 ,raw ).to (torch .int16 ).view (torch .bfloat16 ).float ()
  dec =(rawf *torch .exp2 (2.0 *e0 ).float ()[:,None ]).to (torch .bfloat16 )
  dec =dec .view (torch .int16 ).to (torch .int32 )&0xFFFF 
  return torch .equal (dec ,bits )
def _v13_wave (blk ,n ,k ,cs ,g ):
  nrt ,nkt =n //64 ,k //64 
  if nrt %g or nkt <cs :
    return None 
  gc ,nkm ,dev =g *cs ,-(-nkt //cs ),blk .device 
  b =torch .arange (nrt *cs ,device =dev ).view (1 ,-1 )
  rank =b %cs 
  kt0 =rank *nkt //cs 
  nk =(rank +1 )*nkt //cs -kt0 
  i =torch .arange (nkm ,device =dev ).view (-1 ,1 )
  valid =i <nk 
  nat =torch .where (valid ,(b //cs )*nkt +kt0 +i ,torch .zeros_like (i +b ))
  pos =(b //gc )*nkm *gc +i *gc +b %gc 
  idx =torch .zeros (nrt *cs *nkm ,dtype =torch .long ,device =dev )
  idx [pos .reshape (-1 )]=nat .reshape (-1 )
  out =blk [idx ].contiguous ()
  if not torch .equal (out [pos [valid ]],blk [nat [valid ]]):
    return None 
  return out 
V13U_ON =True 
V13U_LO ,V13U_HI =65 ,128 
V13U_P ={"cs":1 ,"ns":8 ,"epi":8 ,"kw":2 ,"wave":128 }
V13U_PW =0 
V13U_BUILD_PW =(0 ,)
def _v13u (x ,state ):
  ent =state .get ("v13u")
  if ent is None or x .dtype !=torch .bfloat16 or x .dim ()!=2 or not x .is_contiguous ()or x .data_ptr ()%16 :
    return None 
  blk ,n ,k =ent 
  m =x .shape [0 ]
  p =V13U_P 
  if x .shape [1 ]!=k or not V13U_LO <=m <=V13U_HI or not 0 <=V13U_PW <=p ["ns"]:
    return None 
  tokn =(m +V13_R -1 )//V13_R *V13_R 
  kern =_v13_kernel (tokn ,p ["cs"],p ["ns"],p ["epi"],p ["kw"],p ["wave"],V13U_PW )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tbuf ,ax =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  op ,zp =ctypes .c_uint64 (out .data_ptr ()),ctypes .c_uint64 (blk .data_ptr ())
  mm ,nn ,kk =ctypes .c_int32 (m ),ctypes .c_int32 (n ),ctypes .c_int32 (k )
  params =(ctypes .c_void_p *7 )(ax ,ctypes .addressof (op ),ctypes .addressof (mm ),ctypes .addressof (nn ),ctypes .addressof (kk ),ctypes .addressof (op ),ctypes .addressof (zp ))
  grid ,block ,smem =(n //64 )*p ["cs"],128 *p ["kw"]+32 ,_v13_smem (tokn ,p ["ns"])
  if V13U_PW :
    _w1z_launch (kern ,grid ,block ,smem ,params )
  else :
    rc =_LIBCUDA .cuLaunchKernel (ctypes .c_void_p (kern [1 ]),grid ,1 ,1 ,block ,1 ,1 ,smem ,ctypes .c_void_p (torch .cuda .current_stream ().cuda_stream ),params ,None )
    if rc !=0 :
      raise RuntimeError (f"v13 cuLaunchKernel failed: {rc}")
  del tbuf 
  return out 
_V13U_PARENT_LINEAR =_linear 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  if V13U_ON and name =="unpooler"and V13U_LO <=x .shape [0 ]<=V13U_HI :
    out =_v13u (x ,state )
    if out is not None :
      return out 
  return _V13U_PARENT_LINEAR (x ,w ,name ,state ,cnt )
_V13U_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_V13U_PARENT_PREPARE (weights )
  state ["v13u"]=None 
  w ,p =state ["dense"]["unpooler"],V13U_P 
  n ,k =w .shape 
  if not (w .dtype ==torch .bfloat16 and w .is_cuda and n %64 ==0 and k %64 ==0 and (n //64 )%p ["wave"]==0 and (n //64 )*p ["cs"]<=132 and k //64 >=2 *p ["kw"]*p ["cs"]):
    print (f"v13u: unpooler {tuple(w.shape)} {w.dtype} not built; it keeps cuBLAS",flush =True )
    return state 
  blk =_v13_pack (w )
  if blk is None or not _v13_exact (blk ,w ):
    print ("v13u: the unpooler has no exact 13-bit form; it keeps cuBLAS",flush =True )
    return state 
  blkw =_v13_wave (blk ,n ,k ,p ["cs"],p ["wave"])
  del blk 
  torch .cuda .empty_cache ()
  if blkw is None :
    print ("v13u: wave order failed its check; the unpooler keeps cuBLAS",flush =True )
    return state 
  state ["v13u"]=(blkw ,n ,k )
  print (f"v13u: unpooler {tuple(w.shape)} exact, {blkw.numel() / 1e6:.1f} MB in wave order",flush =True )
  for tokn in range ((V13U_LO +15 )//16 *16 ,V13U_HI +1 ,16 ):
    for pw in V13U_BUILD_PW :
      _v13_kernel (tokn ,p ["cs"],p ["ns"],p ["epi"],p ["kw"],p ["wave"],pw )
  return state 
_MU40_RULE =True 
_MU40_PARENT_PARAMS =_attn_verify_params 
def _attn_verify_params (cfg ,data ):
  p =_MU40_PARENT_PARAMS (cfg ,data )
  if _MU40_RULE and data is not None and not cfg ["window"]and p .get ("v2")==5 :
    bk =cfg ["batch"]*(cfg ["num_kv_heads"]//2 )
    ns =p ["nsplit"]
    if bk >=8 and ns >=2 and bk *ns >288 :
      half =ns //2 
      blocks =_cdiv (_n_max (cfg ,data )+8 ,64 )
      if 192 <=bk *half <=288 and blocks <=96 *half :
        p =dict (p ,nsplit =half )
  return p 
_EXFIX_OLD ="""            for (int p = lane; p < n_st * mt; p += 32) {
                const int e = ep + p / mt, tok = p % mt;
                const int pe = epos_s[e], col = (pe & 0xFFFF) - i * 64 * KG * XP;
                const int c = col % 64, kt = col / 64;
                const float xv = __uint_as_float(((u32)*reinterpret_cast<const u16*>(
                    xs + kt * TOKN * 128 + tok * 128 + (((c >> 3) ^ (tok & 7)) << 4) + (c & 7) * 2)) << 16);
                atomicAdd(&exct[(pe >> 16) * TPX + tok], xv * eval_s[e]);
            }
"""
_EXFIX_NEW ="""#if TOKN <= 32
            for (int e = ep; e < ep + n_st; ++e) {
                const int pe = epos_s[e], col = (pe & 0xFFFF) - i * 64 * KG * XP;
                const int c = col & 63, kt = col >> 6;
                const float ev = eval_s[e];
                if (lane < mt) {
                    const float xv = __uint_as_float(((u32)*reinterpret_cast<const u16*>(
                        xs + kt * TOKN * 128 + lane * 128 + (((c >> 3) ^ (lane & 7)) << 4) + (c & 7) * 2)) << 16);
                    exct[(pe >> 16) * TPX + lane] += __fmul_rn(xv, ev);
                }
            }
#else
"""+_EXFIX_OLD +"#endif\n"
_EXFIX_W1Z =tuple (s .replace ("i * 64 * KG * XP","i * 64 * KG")for s in (_EXFIX_OLD ,_EXFIX_NEW ))
assert _PXSRC .count (_EXFIX_OLD )==1 and _W1ZSRC .count (_EXFIX_W1Z [0 ])==1 
_PXSRC =_PXSRC .replace (_EXFIX_OLD ,_EXFIX_NEW )
_W1ZSRC =_W1ZSRC .replace (*_EXFIX_W1Z )
_W1ZSRC_N =_normw_src (_W1ZSRC ,"const float* __restrict__ exc_val, int M, int N, int K,\n        const u16* __restrict__ xg")
BT16_CFG =16 
BT16_MIN ,BT16_MAX =9 ,32 
_BT16_MODE =[BT16_CFG ]
_BT16_EDITS =[('  static_assert(!FUSED || (DYN && ((BT <= 8 && RPW == 1) || (BT == 32 && RPW == 2))), "fused config");\n','  static_assert(!FUSED || (DYN && ((BT <= 8 && RPW == 1) || (BT == 16 && RPW == 1) || (BT == 32 && RPW == 2))), "fused config");\n',1 ),('  static_assert(!S5 || (NW == 4 && RPW == 1 && BT == 8), "s5 config");\n','  static_assert(!S5 || (NW == 4 && RPW == 1 && (BT == 8 || BT == 16)), "s5 config");\n',1 ),('    const bool qb = nexp <= 32 && (BT <= 8 || srt);\n','    const bool qb = nexp <= 32 && (BT <= 16 || srt);  // 058: fused BT 16 queues every block as heavy\n',1 ),('        const int nb = T > 0 ? (T + BT - 1) / BT : 0, nh = (dyn && !srt) ? heavy_blocks<BT>(T) : nb;\n','        const int nb = T > 0 ? (T + BT - 1) / BT : 0, nh = (dyn && !srt && !(MODE == 3 && BT == 16)) ? heavy_blocks<BT>(T) : nb;\n',2 ),('    else if (p.fastsf == 2) Launcher<3, 4, 1, 8, 2, 4, 2, true>::run(p, gm, st);  // P35: 5-bit scale units\n','    else if (cfg == 16 || cfg == 17) {  // cu-layer-prof-058: cfg 15 at BT 16, 2-unit stages (16: 3 slots, 17: 2)\n' '      TORCH_CHECK(p.nexp <= 32, "the fused BT-16 producer finds items by ballot (<= 32 local experts)");\n' '      if (cfg == 16) { if (p.fastsf == 2) Launcher<3, 4, 1, 16, 3, 2, 2, true>::run(p, gm, st); else Launcher<3, 4, 1, 16, 3, 2, true, true>::run(p, gm, st); }\n' '      else { if (p.fastsf == 2) Launcher<3, 4, 1, 16, 2, 2, 2, true>::run(p, gm, st); else Launcher<3, 4, 1, 16, 2, 2, true, true>::run(p, gm, st); }\n' '    }\n' '    else if (p.fastsf == 2) Launcher<3, 4, 1, 8, 2, 4, 2, true>::run(p, gm, st);  // P35: 5-bit scale units\n',1 ),('  const bool fused15 = ovl && (fuse & 16384) && fastsf && cfg1 == 15 && cfg2 == 15 && !(fuse & 4) && !(fuse & 64);\n','  const bool fused15 = ovl && (fuse & 16384) && fastsf && (cfg1 == 15 || cfg1 == 16 || cfg1 == 17) && cfg2 == cfg1 && !(fuse & 4) && !(fuse & 64);\n',2 ),(': (int)cfg1) : 15, p3, (int)gm1, st);',': (int)cfg1) : (int)cfg1, p3, (int)gm1, st);',2 ),('  s += "s5 " + Launcher<3, 4, 1, 8, 2, 4, 2, true>::info();\n','  s += "s5 " + Launcher<3, 4, 1, 8, 2, 4, 2, true>::info();\n' '  s += "fused16 " + Launcher<3, 4, 1, 16, 3, 2, true, true>::info();\n' '  s += "fused16s5 " + Launcher<3, 4, 1, 16, 3, 2, 2, true>::info();\n' '  s += "fused17 " + Launcher<3, 4, 1, 16, 2, 2, true, true>::info();\n' '  s += "fused17s5 " + Launcher<3, 4, 1, 16, 2, 2, 2, true>::info();\n',1 ),]
for _o ,_n ,_c in _BT16_EDITS :
  assert MOE_CUDA_SRC .count (_o )==_c ,(_o [:60 ],MOE_CUDA_SRC .count (_o ))
  MOE_CUDA_SRC =MOE_CUDA_SRC .replace (_o ,_n )
def _build ():
  return load_inline (name ="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16",cpp_sources =MOE_CPP_SRC ,cuda_sources =MOE_CUDA_SRC ,functions =["init_all","forward","route","experts","experts_pnf"],extra_cuda_cflags =["-O3","-std=c++20"],verbose =False ,)
_BT16_PARENT_PICK =_moe_layer_pick 
def _moe_layer_pick (tokens ,full_layer =False ):
  c1 ,c2 ,g1 ,g2 ,fuse =_BT16_PARENT_PICK (tokens ,full_layer )
  b =_BT16_MODE [0 ]
  if b and BT16_MIN <=tokens <=BT16_MAX and c1 ==15 and c2 ==15 :
    c1 =c2 =b 
  return c1 ,c2 ,g1 ,g2 ,fuse 
_BT16_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_BT16_PARENT_PREPARE (weights )
  info =state ["moe"]["mod"].init_all ()
  print ("".join (l +"\n"for l in info .splitlines ()if l .startswith (("fused16","fused17","s5 "))),end ="")
  return state 
_U47_VG1_OLD_ENTRY ='#if TRIG\n    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n'
_U47_VG1_NEW_ENTRY ='#if TRIG == 1\n    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n'
_U47_VG1_OLD_LOOP =('        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n' '        CL_RANKS(cl_export')
_U47_VG1_NEW_LOOP =('        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n' '#if TRIG == 2\n        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n' '        CL_RANKS(cl_export')
assert _VG1_SRC .count (_U47_VG1_OLD_ENTRY )==1 and _VG1_SRC .count (_U47_VG1_OLD_LOOP )==1 
_VG1_SRC =_VG1_SRC .replace (_U47_VG1_OLD_ENTRY ,_U47_VG1_NEW_ENTRY ).replace (_U47_VG1_OLD_LOOP ,_U47_VG1_NEW_LOOP )
VG1 ["qkv_gate"]=[(65 ,128 ,{"nwg":1 ,"cs":3 ,"ns":8 ,"trig":2 })]
O8F_CFG ={"nw":8 ,"rw":1 ,"cs":1 ,"u":1 }
_O8F_PARENT_CFGS =_gemv16_cfgs 
def _gemv16_cfgs (name ):
  cfgs =_O8F_PARENT_CFGS (name )
  if name !="o"or _ORS_SLIDING [0 ]:
    return cfgs 
  return [c for c in cfgs if c [0 ]<2 ]+[(8 ,("pzh",O8F_CFG ))]
_O8F_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_O8F_PARENT_PREPARE (weights )
  g =state .get ("g16")or {}
  hdr =g .get ("pzh",{}).get (("o",1 ,1 ))
  z =g .get ("z_all",{}).get ("o")
  p =O8F_CFG 
  if hdr is not None and z is not None and _pz_ok (p ,8 ,z ["n"],z ["k"]):
    _pzhkernel (1 ,p ["nw"],p ["rw"],p ["cs"],p ["u"],z ["k"]//p ["cs"],hdr [0 ],0 ).compile ()
  return state 
V5PW_ON =True 
_ACK_PARENT_V5PW =_attn_cuda_kernel 
def _attn_cuda_kernel (defs ,name ="attn_decode"):
  if name =="attn_verify5"and "V5PW"not in defs :
    defs =dict (defs ,V5PW =int (bool (V5PW_ON )))
  return _ACK_PARENT_V5PW (defs ,name )
_CP78_CUDA_SRC =(
_SHARED_SRC_000 +
r'''// ======================= verify blocks (q_len 8) =======================
__device__ __forceinline__ uint2 lds64(u32 addr) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
    return v;
}
__device__ __forceinline__ void sts64(u32 addr, uint2 v) {
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(addr), "r"(v.x), "r"(v.y));
}

// ======================= verify v4 (q_len 8): QK and PV on wgmma, PV overlapped with the next block =======================
// Warpgroup e (warps 4e..4e+3) owns KV head e: 64 rows = 8 heads x 8 tokens, warp w % 4 holds rows
// 16 (w % 4) .. +15 exactly as wgmma's m64 A/D fragments expect. Each 64-key block: QK with mma.sync E4M3,
// online softmax in FP32, P in FP16 registers as wgmma's A; V is converted E4M3 -> FP16 once per CTA
// into a transposed (dim-major, 128B-swizzled) tile that wgmma reads as B (K-major).
#if defined(V4) || defined(V5)
#define VB 64
#define VNT 8
#define VSTAGE (2 * VB * 128)
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ unsigned long long sw128_desc(u32 addr) {
    return (unsigned long long)((addr >> 4) & 0x3FFFu) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0(float (&d)[8][4]) {
    asm volatile("wgmma.wait_group.sync.aligned 0;"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        :: "memory");
}
__device__ __forceinline__ void wg_qk(float (&d)[8][4], const u32 (&a)[4], unsigned long long desc, int accum) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accum));
}

// one asm block per GEMM: issue, commit and wait together, so no register of an in-flight wgmma is visible to the compiler
__device__ __forceinline__ void wg_qk_sync(float (&d)[8][4], const u32 (&a0)[4], const u32 (&a1)[4], unsigned long long desc) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 d1;\nsetp.ne.b32 p, %41, 0;\nadd.s64 d1, %40, 2;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "l"(desc), "r"(0)
        : "memory");
}
__device__ __forceinline__ void wg_pv_sync(float (&d)[8][4], const u32 (&pa)[4][4], unsigned long long desc) {
    asm volatile("{\n.reg .b64 d1, d2, d3;\nadd.s64 d1, %48, 2;\nadd.s64 d2, %48, 4;\nadd.s64 d3, %48, 6;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %48, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, d2, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, d3, 1, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]), "r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]),
          "r"(pa[2][0]), "r"(pa[2][1]), "r"(pa[2][2]), "r"(pa[2][3]), "r"(pa[3][0]), "r"(pa[3][1]), "r"(pa[3][2]), "r"(pa[3][3]), "l"(desc)
        : "memory");
}
__device__ __forceinline__ void wg_pv_sync_mn(float (&d)[8][4], const u32 (&pa)[4][4], unsigned long long desc) {
    asm volatile("{\n.reg .b64 d1, d2, d3;\nadd.s64 d1, %48, 128;\nadd.s64 d2, %48, 256;\nadd.s64 d3, %48, 384;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %48, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, d2, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, d3, 1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]), "r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]),
          "r"(pa[2][0]), "r"(pa[2][1]), "r"(pa[2][2]), "r"(pa[2][3]), "r"(pa[3][0]), "r"(pa[3][1]), "r"(pa[3][2]), "r"(pa[3][3]), "l"(desc)
        : "memory");
}

__device__ __forceinline__ void wg_qk_ss(float (&d)[8][4], unsigned long long da, unsigned long long db) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 a1, b1;\nsetp.ne.b32 p, %34, 0;\nadd.s64 a1, %32, 2;\nadd.s64 b1, %33, 2;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, a1, b1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "l"(da), "l"(db), "r"(0)
        : "memory");
}
 
 
 
__device__ __forceinline__ u32 sw128_lo(u32 addr) { return ((addr >> 4) & 0x3FFFu) | (1u << 16); }
__device__ __forceinline__ void wg_qk_ss_lo(float (&d)[8][4], unsigned long long da, u32 blo) {
    asm volatile("{\n.reg .pred p;\n.reg .b32 hi, l1;\n.reg .b64 a1, b0, b1;\nsetp.ne.b32 p, %34, 0;\nadd.s64 a1, %32, 2;\n"
        "mov.b32 hi, 0x40000040;\nadd.u32 l1, %33, 2;\nmov.b64 b0, {%33, hi};\nmov.b64 b1, {l1, hi};\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, b0, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, a1, b1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "l"(da), "r"(blo), "r"(0)
        : "memory");
}
__device__ __forceinline__ void wg_pv_sync_mn_lo(float (&d)[8][4], const u32 (&pa)[4][4], u32 vlo) {
    asm volatile("{\n.reg .b32 hi, l1, l2, l3;\n.reg .b64 d0, d1, d2, d3;\nmov.b32 hi, 0x40000040;\n"
        "add.u32 l1, %48, 128;\nadd.u32 l2, %48, 256;\nadd.u32 l3, %48, 384;\n"
        "mov.b64 d0, {%48, hi};\nmov.b64 d1, {l1, hi};\nmov.b64 d2, {l2, hi};\nmov.b64 d3, {l3, hi};\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, d0, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, d2, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, d3, 1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]), "r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]),
          "r"(pa[2][0]), "r"(pa[2][1]), "r"(pa[2][2]), "r"(pa[2][3]), "r"(pa[3][0]), "r"(pa[3][1]), "r"(pa[3][2]), "r"(pa[3][3]), "r"(vlo)
        : "memory");
}
// QK issue only (fence, two SS wgmmas, commit); the caller waits with wg_wait0(d) after independent work
__device__ __forceinline__ void wg_qk_ss_issue(float (&d)[8][4], unsigned long long da, unsigned long long db) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 a1, b1;\nsetp.ne.b32 p, %34, 0;\nadd.s64 a1, %32, 2;\nadd.s64 b1, %33, 2;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, a1, b1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "l"(da), "l"(db), "r"(0)
        : "memory");
}
__device__ __forceinline__ void reg_fence(float (&d)[8][4]) {
    asm volatile(""
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]));
}
__device__ __forceinline__ void wg_pv(float (&d)[8][4], u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
#endif


// ======================= verify v5 (q_len 8): warp-specialized =======================
// Warps 0-7 are two consumer warpgroups (warpgroup e owns KV head e, rows as in v4): QK on wgmma (Q and K
// from shared memory), online softmax in FP32, PV on wgmma (FP16 P from registers x FP16 V). Warps 8 ..
// 8 + NPW - 1 are the producer: page-table lookups, cp.async gathers of whole K and V rows (E4M3) into an
// SK-stage ring, and the exact E4M3 -> FP16 conversion of V into a 2-stage tile. Producer and consumers
// hand stages over with mbarriers (full: K landed and V converted; kempty: QK done; vempty: PV done), so
// loads and the conversion leave the consumers' serial path.
#ifdef V5
#define NPT (32 * NPW)
 
 
#ifndef V5HEAD
#define V5HEAD 0
#endif
#ifndef V5VCF
#define V5VCF 0
#endif
// V5OKR: the own keys' norm and RoPE run on all four warps of a warpgroup (warp tq: tokens 2 tq, 2 tq + 1), with
// the RoPE angles the query prologue already took for those tokens, so no sincosf or exp2f of their own.
#ifndef V5OKR
#define V5OKR 0
#endif
// V5QE (head1): the consumers' query loads (and on the mini / okr path the own keys' loads) go out at entry, before
// the seq-dependent index math and the mbarrier-init barrier, so their DRAM trip overlaps seq's instead of following it
#ifndef V5QE
#define V5QE 0
#endif
// V5SQ: seq is loaded by thread 0 and read from shared memory after that barrier (one request per CTA, not one per
// warp, for the line every CTA of the grid reads)
#ifndef V5SQ
#define V5SQ 0
#endif
 
 
 
#ifndef V5LZ
#define V5LZ 0
#endif
#if V5QE && !V5HEAD
#error "V5QE is written for the head1 kernel"
#endif
#if V5QE && V5OKR && (!V5MINI || V5UNI)
#error "V5QE's own-key loads follow V5OKR (mini, no uni)"
#endif
#if V5HEAD
#define NCT 128
#if V5NOMAX == 7
#error "head1 is not built for nomax 7 (its rebuild and epilogue re-derive the pair from ctaid.z)"
#endif
#else
#define NCT 256
#endif
__device__ __forceinline__ void mbar_init(u32 a, u32 cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 a) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n"
                 :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void sts128(u32 addr, u32 a, u32 b, u32 c, u32 d) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ float lg2f_(float x) {
    float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ u16 lds16u(u32 addr) {
    u16 v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory"); return v;
}
// two E4M3 bytes -> two floats (exact)
__device__ __forceinline__ void e4x2f(u16 x, float* f) {
    asm("{\n.reg .b16 a, b;\n.reg .b32 y;\ncvt.rn.f16x2.e4m3x2 y, %2;\nmov.b32 {a, b}, y;\ncvt.f32.f16 %0, a;\n"
        "cvt.f32.f16 %1, b;\n}\n" : "=f"(f[0]), "=f"(f[1]) : "h"(x));
}
__device__ __forceinline__ u32 lds32u(u32 addr) {
    u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory"); return v;
}
#ifndef V5ORD
#define V5ORD 0
#endif
#if V5ORD
 
 
 
 
__device__ __forceinline__ int v5_order_b(const int* __restrict__ seq_lens, int y, int nb) {
    const int lane = threadIdx.x & 31;
    const int len = lane < nb ? __ldg(seq_lens + lane) : -1;
    int rank = 0;
    for (int i = 0; i < nb; ++i) {
        const int li = __shfl_sync(0xffffffffu, len, i);
        rank += (li > len || (li == len && i < lane)) ? 1 : 0;
    }
    const int h = nb >> 1;
#if V5ORD == 1
    const int want = y;
#elif V5ORD == 2
    const int want = y < h ? y : nb - 1 + h - y;
#else
    const int want = (y & 1) ? nb - 1 - (y >> 1) : (y >> 1);
#endif
    const u32 m = __ballot_sync(0xffffffffu, lane < nb && rank == want);
    return __ffs((int)m) - 1;
}
#endif
// four E4M3 bytes -> four floats (exact)
__device__ __forceinline__ void e4x4f(u32 x, float* f) {
    asm("{\n.reg .b16 l, h, a, b, c, d;\n.reg .b32 x, y;\nmov.b32 {l, h}, %4;\ncvt.rn.f16x2.e4m3x2 x, l;\n"
        "cvt.rn.f16x2.e4m3x2 y, h;\nmov.b32 {a, b}, x;\nmov.b32 {c, d}, y;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n"
        "cvt.f32.f16 %2, c;\ncvt.f32.f16 %3, d;\n}\n" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "r"(x));
}
#if V5E2I
// exact E4M3 pair -> FP16 pair times 2^-8 on the integer pipe (see 027); acc is scaled by 256 at the end
__device__ __forceinline__ u32 cv_lo(u32 x) {
    u32 v; asm("prmt.b32 %0, %1, %2, 0x9180;" : "=r"(v) : "r"(x), "r"(0u)); return (v << 7) & 0xBF80BF80u;
}
__device__ __forceinline__ u32 cv_hi(u32 x) {
    u32 v; asm("prmt.b32 %0, %1, %2, 0xB3A2;" : "=r"(v) : "r"(x), "r"(0u)); return (v << 7) & 0xBF80BF80u;
}
#else
__device__ __forceinline__ u32 cv_lo(u32 x) {
    u32 r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, l;\n}\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 cv_hi(u32 x) {
    u32 r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(x)); return r;
}
#endif

#if V5PVH
// two k16 steps of PV (32 keys) with P from registers, issued and committed; waited with wg_wait_acc_pa
__device__ __forceinline__ void wg_pv_half(float (&d)[8][4], const u32 (&p0)[4], const u32 (&p1)[4], unsigned long long desc) {
    asm volatile("{\n.reg .b64 d1;\nadd.s64 d1, %40, 128;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, 1, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(p0[0]), "r"(p0[1]), "r"(p0[2]), "r"(p0[3]), "r"(p1[0]), "r"(p1[1]), "r"(p1[2]), "r"(p1[3]), "l"(desc)
        : "memory");
}
__device__ __forceinline__ void wg_wait_acc_pa(float (&d)[8][4], u32 (&pa)[4][4]) {
    asm volatile("wgmma.wait_group.sync.aligned 0;"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+r"(pa[0][0]), "+r"(pa[0][1]), "+r"(pa[0][2]), "+r"(pa[0][3]), "+r"(pa[1][0]), "+r"(pa[1][1]), "+r"(pa[1][2]), "+r"(pa[1][3]),
          "+r"(pa[2][0]), "+r"(pa[2][1]), "+r"(pa[2][2]), "+r"(pa[2][3]), "+r"(pa[3][0]), "+r"(pa[3][1]), "+r"(pa[3][2]), "+r"(pa[3][3])
        :: "memory");
}
#endif

#if V5MINI
 
__device__ __forceinline__ void wg_qk8_ss(float (&d)[4], unsigned long long da, unsigned long long db) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 a1, b1;\nsetp.ne.b32 p, %6, 0;\nadd.s64 a1, %4, 2;\nadd.s64 b1, %5, 2;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, a1, b1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "l"(da), "l"(db), "r"(0)
        : "memory");
}
// one k16 step of PV (keys 8..15 of the step are zero in both P and V), B MN-major
__device__ __forceinline__ void wg_pv1_mn(float (&d)[8][4], const u32 (&a)[4], unsigned long long desc) {
    asm volatile("{\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)
        : "memory");
}
#endif

extern "C" __global__ void __launch_bounds__(NCT + NPT, VMINB) attn_verify5(
    const u16* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int qkv_stride, int pt_stride, float score_c, float theta, u16* __restrict__ out)
{
    extern __shared__ __align__(128) u8 smem[];
#if PDLT
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if V5RAMP
    // grid (batch, splits, pairs): CTAs launch split-major (every request's split 0 first), and split sizes ramp
    // down from (1 + R/8) to (1 - R/8) times the mean, so the CTAs that start last are the short ones and the
    // second wave ends evenly
    const int s = blockIdx.y, b = blockIdx.x, kp = blockIdx.z >> V5HEAD;
#if V5ORD
#error "V5ORD remaps blockIdx.y, the request slot of the batch-major grid; the ramp grid is split-major"
#endif
#elif V5ORD
#if 16 * (SK + NV) > 240 || V5SQ
#error "V5ORD's request slot (byte 248 of the mbarrier region) needs the mbarriers below byte 240 and no V5SQ"
#endif
#if V5HORD
#error "V5ORD and V5HORD both remap the grid"
#endif
    const int s = blockIdx.x, kp = blockIdx.z >> V5HEAD;
    const int b = v5_order_b(seq_lens, (int)blockIdx.y, (int)gridDim.y);
#elif V5HEAD && V5HORD == 1
     
     
    const int s = blockIdx.x >> 1, b = blockIdx.y, kp = blockIdx.z;
#elif V5HEAD && V5HORD == 2
     
    const int s = (blockIdx.z & 1) ? (blockIdx.x + NSPLIT / 2) % NSPLIT : blockIdx.x, b = blockIdx.y,
              kp = blockIdx.z >> 1;
#else
    const int s = blockIdx.x, b = blockIdx.y, kp = blockIdx.z >> V5HEAD;
#endif
#if V5HEAD && V5HORD == 1
    const int eh = blockIdx.x & 1;
#elif V5HEAD
    const int eh = blockIdx.z & 1;  // this CTA's KV head inside the pair
#endif
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if V5SQ
#if 16 * (SK + NV) > 240
#error "V5SQ's seq slot (byte 240 of the mbarrier region) overlaps the mbarriers"
#endif
    // seq's slot: past the mbarriers in their 1024-byte region (16 x (SK + NV) bytes); thread 0 stores it only after
    // its own query loads are out
    const u32 seq_sh = ((smem_u32(smem) + 1023u) & ~1023u) + SK * 16384 + NV * 16384 + 8192 + 240;
    int seq0 = 0;
    if (tid == 0) seq0 = __ldg(seq_lens + b);
#else
    const int seq = __ldg(seq_lens + b);
#endif
    const u16* qkvb = qkv + (long long)b * 8 * qkv_stride;
#if V5OKR && (!V5MINI || V5UNI)
#error "V5OKR is written for the V5MINI consumer without the V5UNI lambda"
#endif
#if V5QE
    // the consumers' loads that need no seq: the query rows (and, on the split with the step's own keys, their K / V
    // rows and cache rows), the same addresses the consumer prologue reads
    uint2 qpre[2][4];
#if V5MINI && V5OKR
    long long nloc_pre = 0;
    uint2 kpre = make_uint2(0u, 0u), vpre = make_uint2(0u, 0u);
#endif
#if SCALED
    float ksc_pre = 1.0f;
#endif
    if (warp < NCT / 32) {
        const int g_ = lane >> 2, t_ = lane & 3, tq_ = warp & 3;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const u16* src = qkvb + (long long)(2 * tq_ + hf) * qkv_stride + (kp * 16 + 8 * eh + g_) * 64 + 4 * t_;
#pragma unroll
            for (int u = 0; u < 4; ++u) qpre[hf][u] = *reinterpret_cast<const uint2*>(src + 16 * u);
        }
#if V5MINI && V5OKR
        if (s == NSPLIT - 1) {
            const int oj_ = 2 * tq_ + (lane >> 4), od0_ = 4 * (lane & 15);
            nloc_pre = __ldg(cache_loc + (long long)b * 8 + oj_);
            kpre = *reinterpret_cast<const uint2*>(qkvb + (long long)oj_ * qkv_stride + (HQ + kp * 2 + eh) * 64 + od0_);
            vpre = *reinterpret_cast<const uint2*>(qkvb + (long long)oj_ * qkv_stride + (HQ + HKV + kp * 2 + eh) * 64 + od0_);
        }
#endif
#if SCALED
        ksc_pre = __ldg(ksc);
#endif
    }
#endif
#if V5SQ
    {
        const u32 bq = ((smem_u32(smem) + 1023u) & ~1023u) + SK * 16384 + NV * 16384 + 8192;  // bar_s
        if (tid == 0) {
            sts32(seq_sh, (u32)seq0);
#pragma unroll
            for (int i = 0; i < SK; ++i) { mbar_init(bq + 8 * i, NPT); mbar_init(bq + 8 * (SK + i), NCT / 32); }
#pragma unroll
            for (int i = 0; i < NV; ++i) { mbar_init(bq + 16 * SK + 8 * i, NPT); mbar_init(bq + 16 * SK + 8 * (NV + i), NCT / 32); }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }
    __syncthreads();
    const int seq = (int)lds32u(seq_sh);
#endif
#if V5MINI
    // the blocks hold only cached keys (2047 in a full window = 32 blocks, not 33 with the own keys); the step's
     
    const int hi = seq;
#else
    const int hi = seq + 8;
#endif
    int lo = 0;
#if WINDOW > 0
    lo = max(seq - (WINDOW - 1), 0);
#endif
    const int nblk = (hi - lo + VB - 1) / VB;
#if V5RAMP
    const int b0 = (int)((long long)nblk * s * ((8 + V5RAMP) * NSPLIT - V5RAMP * s) / (8 * NSPLIT * NSPLIT));
    const int b1 = (int)((long long)nblk * (s + 1) * ((8 + V5RAMP) * NSPLIT - V5RAMP * (s + 1)) / (8 * NSPLIT * NSPLIT));
#else
    const int bper = (nblk + NSPLIT - 1) / NSPLIT;
    const int b0 = s * bper;
    const int b1 = min(b0 + bper, nblk);
#endif
    const int c0 = lo + b0 * VB;
    const int c1 = min(lo + b1 * VB, hi);
    const int n = max(b1 - b0, 0);
    const int* ptb = pt + (long long)b * pt_stride;

    const u32 ring_s = (smem_u32(smem) + 1023u) & ~1023u;  // K E4M3: [SK][64 keys][128 B], 128B-swizzled
    const u32 v8_s = ring_s + SK * 8192;                     // V E4M3: [SK][64 keys][128 B], same layout
    const u32 vt_s = v8_s + SK * 8192;                       // V FP16: [NV stages][2 heads][64 keys][128 B]
    const u32 q_s = vt_s + NV * 16384;                       // Q E4M3: [64 rows][128 B], head e in bytes 64e..64e+63
    const u32 bar_s = q_s + 8192;                            // kfull[SK], kempty[SK], vfull[NV], vempty[NV]
#if V5MINI
    const u32 mk_s = bar_s + 1024;   
#endif
#define BFULL(i) (bar_s + 8 * (i))
#define BKEMP(i) (bar_s + 8 * (SK + (i)))
#define BVFUL(i) (bar_s + 16 * SK + 8 * (i))
#define BVEMP(i) (bar_s + 16 * SK + 8 * (NV + (i)))
#if !V5SQ
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < SK; ++i) { mbar_init(BFULL(i), NPT); mbar_init(BKEMP(i), NCT / 32); }
#pragma unroll
        for (int i = 0; i < NV; ++i) { mbar_init(BVFUL(i), NPT); mbar_init(BVEMP(i), NCT / 32); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#if V5ORD
        sts32(bar_s + 248, (u32)b);   
#endif
    }
    __syncthreads();
#endif

    if (warp >= NCT / 32) {  // ---------------- producer ----------------
#if NPW == 4 && !V5HEAD
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(PREG));
#endif
        // thread pl copies 16-byte chunk q of KPL consecutive keys KPL kq .. KPL kq + KPL - 1 (K and V), so one
        // warp instruction moves 4 whole 128-byte rows and its page-table entries are contiguous; the loop is
        // unrolled by SK so every shared address is a per-thread base register plus an immediate
#if V5HEAD
        // only this CTA's head: logical chunks 4 eh .. 4 eh + 3 of each row, at the same swizzled places
        constexpr int KPL = 256 / NPT;
        constexpr int NC = KPL < 8 ? KPL : 8;
        const int pl = tid - NCT, q = 4 * eh + (pl & 3), kq = pl >> 2;
#else
        constexpr int KPL = 512 / NPT;
        constexpr int NC = KPL < 8 ? KPL : 8;
        const int pl = tid - 256, q = pl & 7, kq = pl >> 3;
#endif
        const u8* ksrc = kc + kp * 128 + q * 16;
        const u8* vsrc = vc + kp * 128 + q * 16;
         
         
         
         
#if V5VCF
        const bool hs = (pl >> 2) & 1;
#endif
        u32 ko[NC], vo[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int key = KPL * kq + c;
            ko[c] = ring_s + key * 128 + ((q ^ (key & 7)) << 4);
            vo[c] = vt_s + (q >> 2) * 8192 + key * 128 + (((2 * (q & 3)) ^ (key & 7)) << 4);  // + 16384 x V stage
        }
        int ix[KPL];
#if V5L2 & 1
        const unsigned long long kvpol = pol_evict_first();
#endif
        auto ldrun = [&](int j) {
            const int p0 = lo + (b0 + j) * VB + KPL * kq;
#if PS == 0
            const int* src = ptb + p0;
            if (KPL >= 4 && j < n && p0 + KPL <= c1 && (reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull) {
#pragma unroll
                for (int v = 0; v < KPL / 4; ++v) {
                    const int4 x = __ldg(reinterpret_cast<const int4*>(src) + v);
                    ix[4 * v] = x.x; ix[4 * v + 1] = x.y; ix[4 * v + 2] = x.z; ix[4 * v + 3] = x.w;
                }
            } else
#endif
            {
#pragma unroll
                for (int r = 0; r < KPL; ++r) ix[r] = (j < n && p0 + r < c1) ? row_of(ptb, p0 + r) : 0;
            }
        };
        ldrun(0);
        const int jend = n + SK - 1;
#if V5UNR & 1
#if !V5TRIM
#error "V5UNR is built on V5TRIM (SK == NV)"
#endif
         
         
        u32 pp = 0u;
#endif
        for (int j0 = 0; j0 < jend; j0 += SK) {
#pragma unroll
            for (int u = 0; u < SK; ++u) {  // block j = j0 + u lives in stage u
                const int j = j0 + u;
                if (j < jend) {
                    if (j < n) {
#if V5UNR & 1
                        if (j0 > 0) mbar_wait(BKEMP(u), pp ^ 1u);  // both QKs of block j - SK are done
#else
                        if (j >= SK) mbar_wait(BKEMP(u), ((j / SK) + 1) & 1);  // both QKs of block j - SK are done
#endif
#if V5KF
                        // K first, as its own cp.async group, then V: kfull no longer waits for the block's V
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {
                            const u32 d = ko[r % NC] + u * 8192 + (r / NC) * (NC * 128);
#if V5L2 & 1
                            cp16h(d, ksrc + (size_t)(u32)ix[r] * ROWB, kvpol);
#else
                            cp16(d, ksrc + (size_t)(u32)ix[r] * ROWB);
#endif
                        }
                        cp_commit();
#if V5LZ
                        if (j == 0) cp_mbar_arrive_noinc(BFULL(0));   
#endif
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {
                            const u32 d = ko[r % NC] + u * 8192 + (r / NC) * (NC * 128);
#if V5L2 & 1
                            cp16h(d + SK * 8192, vsrc + (size_t)(u32)ix[r] * ROWB, kvpol);
#else
                            cp16(d + SK * 8192, vsrc + (size_t)(u32)ix[r] * ROWB);
#endif
                        }
#else
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {
                            const u32 d = ko[r % NC] + u * 8192 + (r / NC) * (NC * 128);
#if V5L2 & 1
                            cp16h(d, ksrc + (size_t)(u32)ix[r] * ROWB, kvpol);
                            cp16h(d + SK * 8192, vsrc + (size_t)(u32)ix[r] * ROWB, kvpol);
#else
                            cp16(d, ksrc + (size_t)(u32)ix[r] * ROWB);
                            cp16(d + SK * 8192, vsrc + (size_t)(u32)ix[r] * ROWB);
#endif
                        }
#if V5LZ
                        if (j == 0) cp_mbar_arrive_noinc(BFULL(0));
#endif
#endif
                        ldrun(j + 1);
                    }
#if V5KF
                    else {
                        cp_commit();  // two groups per block (K, V) on every iteration
                    }
#endif
                    cp_commit();
                    const int jc = j - (SK - 1), uc = (u + 1) % SK;  // the block whose V is converted now, its stage
                    if (jc >= 0) {
#if V5KF
                        cp_wait<2 * SK - 1>();  // this thread's K copies of block jc have landed
#else
                        cp_wait<SK - 1>();  // this thread's copies of block jc have landed
#endif
#if V5LZ
                        if (jc != 0)   
#endif
                        {
                            fence_async_smem();  // its K is visible to wgmma (async proxy): QK may start
                            mbar_arrive(BFULL(uc));
                        }
#if V5KF
                        cp_wait<2 * SK - 2>();  // and its V copies
#endif
#if V5UNR & 1
                        const int vs = uc;
                        if (jc >= NV) mbar_wait(BVEMP(vs), (u == SK - 1) ? (pp ^ 1u) : pp);  // both PVs of block jc - NV are done
#else
                        const int vs = jc % NV;
                        if (jc >= NV) mbar_wait(BVEMP(vs), ((jc / NV) + 1) & 1);  // both PVs of block jc - NV are done
#endif
                        const u32 vsb = vs * 16384;
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {  // each thread converts exactly the chunks it copied
#if V5VCF
                            const u32 kr = hs ? ko[(r ^ 1) % NC] : ko[r % NC], vr = hs ? vo[(r ^ 1) % NC] : vo[r % NC];
                            const uint4 w = lds128(kr + (SK + uc) * 8192 + (r / NC) * (NC * 128));
                            const u32 dv = vr + vsb + (r / NC) * (NC * 128);
#else
                            const uint4 w = lds128(ko[r % NC] + (SK + uc) * 8192 + (r / NC) * (NC * 128));
                            const u32 dv = vo[r % NC] + vsb + (r / NC) * (NC * 128);
#endif
                            sts128(dv, cv_lo(w.x), cv_hi(w.x), cv_lo(w.y), cv_hi(w.y));
#if V5VCF
                            sts128(dv ^ 16u, cv_lo(w.z), cv_hi(w.z), cv_lo(w.w), cv_hi(w.w));   
#else
                            sts128(dv + ((r & 1) ? -16 : 16), cv_lo(w.z), cv_hi(w.z), cv_lo(w.w), cv_hi(w.w));
#endif
                        }
                        fence_async_smem();   
                        mbar_arrive(BVFUL(vs));
                    }
                }
            }
#if V5UNR & 1
            pp ^= 1u;
#endif
        }
        return;
    }

    // ---------------- consumers ----------------
#if NPW == 4 && !V5HEAD
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREG));
#endif
#if V5UNI
    // the warpgroup index as a template constant: every shared address and wgmma descriptor is then warp-uniform
    // (uniform datapath, no R2UR before each wgmma)
    auto consumer = [&](const int e) {  // inlined twice, with e = 0 and e = 1 folded in
#else
    {
#if V5HEAD
    const int e = eh;
#else
    const int e = warp >> 2;
#endif
#endif
    const int g = lane >> 2, t = lane & 3;
    const int tq = warp & 3;
    uint2 qraw[2][4];
#if V5QE
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int u = 0; u < 4; ++u) qraw[hf][u] = qpre[hf][u];
#else
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const u16* src = qkvb + (long long)(2 * tq + hf) * qkv_stride + (kp * 16 + 8 * e + g) * 64 + 4 * t;
#pragma unroll
        for (int u = 0; u < 4; ++u) qraw[hf][u] = *reinterpret_cast<const uint2*>(src + 16 * u);
    }
#endif
#if SCALED
#if V5QE
    score_c *= ksc_pre;
#else
    score_c *= __ldg(ksc);
#endif
#endif
    // the block's own keys/values (threads 0..63 of each warpgroup): token nj, KV head e, dims nd0..+8
    const int t128 = tid & 127, nj = (t128 >> 3) & 7, ne = e, nd0 = 8 * (t128 & 7);
    const bool nthr = t128 < 64;
#if V5MINI
    const bool has_new = s == NSPLIT - 1;
    const int np = seq + nj;
    const bool my_new = nthr && has_new;
#if V5OKR
    // V5OKR's own keys: lane L of warp tq takes token oj = 2 tq + L / 16, dims od0 .. od0 + 3 of KV head e
    const int oj = 2 * tq + (lane >> 4), od0 = 4 * (lane & 15);
#endif
    // the cache row index does not depend on seq: load it at entry, not after the RoPE (a cold trip before the
    // Q-tile barrier on the split that also runs the own-key step)
    long long nloc = 0;
#if V5OKR
#if V5QE
    nloc = nloc_pre;
    const uint2 kraw2 = kpre, vraw2 = vpre;  // loaded at entry on the same split (has_new = s == NSPLIT - 1)
#else
    uint2 kraw2 = make_uint2(0u, 0u), vraw2 = make_uint2(0u, 0u);
    if (has_new) {
        nloc = __ldg(cache_loc + (long long)b * 8 + oj);
        kraw2 = *reinterpret_cast<const uint2*>(qkvb + (long long)oj * qkv_stride + (HQ + kp * 2 + e) * 64 + od0);
        vraw2 = *reinterpret_cast<const uint2*>(qkvb + (long long)oj * qkv_stride + (HQ + HKV + kp * 2 + e) * 64 + od0);
    }
#endif
#else
    if (my_new) nloc = __ldg(cache_loc + (long long)b * 8 + nj);
#endif
#else
    const bool has_new = c1 > seq;
    const int np = seq + nj;
    const bool my_new = nthr && has_new && np >= c0 && np < c1;
#endif
#if !V5OKR
    uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
    if (has_new && nthr) {
        kraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + kp * 2 + ne) * 64 + nd0);
        vraw = *reinterpret_cast<const uint4*>(qkvb + (long long)nj * qkv_stride + (HQ + HKV + kp * 2 + ne) * 64 + nd0);
    }
#endif

    // ---- queries: rows hf = 0, 1 (tokens 2 tq + hf) ----
#if ROPE
#if V5EXPI
     
     
    const float rl = -log2f(theta) * 0.03125f;
#endif
    float rc[2], rsn[2];
    {
#if V5EXPI
        const float inv = exp2f((float)lane * rl);
#else
        const float inv = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
#endif
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) sincosf((float)(seq + 2 * tq + jj) * inv, &rsn[jj], &rc[jj]);
    }
#endif
    {
        u32 qa[2][4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float x[16];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                x[4 * u] = bf2f(qraw[hf][u].x & 0xffff); x[4 * u + 1] = bf2f(qraw[hf][u].x >> 16);
                x[4 * u + 2] = bf2f(qraw[hf][u].y & 0xffff); x[4 * u + 3] = bf2f(qraw[hf][u].y >> 16);
            }
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
            for (int k = 0; k < 16; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int pr = 8 * (k >> 1) + 2 * t + (k & 1);
                const float cs = __shfl_sync(0xffffffffu, rc[hf], pr);
                const float sn = __shfl_sync(0xffffffffu, rsn[hf], pr);
                const float ev = x[2 * k], od = x[2 * k + 1];
                x[2 * k] = ev * cs - od * sn;
                x[2 * k + 1] = ev * sn + od * cs;
            }
#endif
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                qa[c][hf] = pack_e4(x[8 * c], x[8 * c + 1], x[8 * c + 2], x[8 * c + 3]);
                qa[c][2 + hf] = pack_e4(x[8 * c + 4], x[8 * c + 5], x[8 * c + 6], x[8 * c + 7]);
            }
        }
        // row m = 16 tq + 8 hf + g of warpgroup e's A tile; dims 32 c + 16 h + 4 t .. +3 = logical chunk 4 e + 2 c + h
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int mrow = 16 * tq + 8 * hf + g;
            const u32 rb = q_s + mrow * 128;
#pragma unroll
            for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int chunk = 4 * e + 2 * c + h;
                    sts32(rb + ((chunk ^ (mrow & 7)) << 4) + 4 * t, qa[c][2 * h + hf]);
                }
        }
    }
    // ---- the block's own keys and values: norm, RoPE, E4M3, store (patched into the stages later) ----
    uint2 kn8 = make_uint2(0u, 0u), vn8 = make_uint2(0u, 0u);
#if V5OKR
    {
        u32 kn4 = 0u, vn4 = 0u;
        if (has_new) {
            float x[4], v[4];
            x[0] = bf2f(kraw2.x & 0xffff); x[1] = bf2f(kraw2.x >> 16); x[2] = bf2f(kraw2.y & 0xffff); x[3] = bf2f(kraw2.y >> 16);
            v[0] = bf2f(vraw2.x & 0xffff); v[1] = bf2f(vraw2.x >> 16); v[2] = bf2f(vraw2.y & 0xffff); v[3] = bf2f(vraw2.y >> 16);
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss += x[k] * x[k];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            ss += __shfl_xor_sync(0xffffffffu, ss, 8);
            const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
            for (int k = 0; k < 4; ++k) x[k] *= rr;
#if ROPE
            // lane i of this warp holds frequency i's angles for tokens seq + 2 tq + jj in rc[jj], rsn[jj]
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int fi = (od0 >> 1) + k;
                const float ca = __shfl_sync(0xffffffffu, rc[0], fi), cb = __shfl_sync(0xffffffffu, rc[1], fi);
                const float sa = __shfl_sync(0xffffffffu, rsn[0], fi), sb = __shfl_sync(0xffffffffu, rsn[1], fi);
                const float cs = (lane >> 4) ? cb : ca, sn = (lane >> 4) ? sb : sa;
                const float ev = x[2 * k], od = x[2 * k + 1];
                x[2 * k] = ev * cs - od * sn;
                x[2 * k + 1] = ev * sn + od * cs;
            }
#endif
#if SCALED
            const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
            for (int k = 0; k < 4; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
            kn4 = pack_e4(x[0], x[1], x[2], x[3]);
            vn4 = pack_e4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<u32*>(kc + nloc * ROWB + (kp * 2 + e) * 64 + od0) = kn4;
            *reinterpret_cast<u32*>(vc + nloc * ROWB + (kp * 2 + e) * 64 + od0) = vn4;
        }
        // every split writes the own-key tiles (zeros outside the last split), so no NaN reaches P x V
        sts32(mk_s + oj * 128 + (((4 * e + (od0 >> 4)) ^ (oj & 7)) << 4) + (od0 & 15), kn4);
        const u32 vq = mk_s + 1024 + e * 2048 + oj * 128 + (((od0 >> 3) ^ (oj & 7)) << 4) + 2 * (od0 & 7);
        sts64(vq, make_uint2(cv_lo(vn4), cv_hi(vn4)));
        sts64(vq + 1024, make_uint2(0u, 0u));
    }
#else
    if (has_new && nthr) {
        float x[8], v[8];
        const u32 kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x[2 * u] = bf2f(kw[u] & 0xffff); x[2 * u + 1] = bf2f(kw[u] >> 16);
            v[2 * u] = bf2f(vw[u] & 0xffff); v[2 * u + 1] = bf2f(vw[u] >> 16);
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] *= rr;
#if ROPE
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ip = nd0 / 2 + k;
#if V5EXPI
            const float inv = exp2f((float)ip * rl);
#else
            const float inv = 1.0f / powf(theta, (float)(2 * ip) / 64.0f);
#endif
            float sn, cs;
            sincosf((float)np * inv, &sn, &cs);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#if SCALED
        const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
        for (int k = 0; k < 8; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
        kn8 = make_uint2(pack_e4(x[0], x[1], x[2], x[3]), pack_e4(x[4], x[5], x[6], x[7]));
        vn8 = make_uint2(pack_e4(v[0], v[1], v[2], v[3]), pack_e4(v[4], v[5], v[6], v[7]));
        if (my_new) {
#if V5MINI
            const long long loc = nloc;
#else
            const long long loc = cache_loc[(long long)b * 8 + nj];
#endif
            *reinterpret_cast<uint2*>(kc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = kn8;
            *reinterpret_cast<uint2*>(vc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = vn8;
        }
    }
#if V5MINI
    if (nthr) {  // every split writes the own-key tiles (zeros outside the last split), so no NaN reaches P x V
        sts64(mk_s + nj * 128 + (((4 * ne + ((tid & 7) >> 1)) ^ (nj & 7)) << 4) + 8 * (tid & 1), kn8);
        const u32 vq = mk_s + 1024 + ne * 2048 + nj * 128 + (((tid & 7) ^ (nj & 7)) << 4);
        sts128(vq, cv_lo(vn8.x), cv_hi(vn8.x), cv_lo(vn8.y), cv_hi(vn8.y));
        sts128(vq + 1024, 0u, 0u, 0u, 0u);
    }
#endif
#endif
    fence_async_smem();
    bar_named(1 + e, 128);  // this warpgroup's Q tile is written and visible to wgmma

    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    u32 pa[4][4];
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) pa[s2][0] = pa[s2][1] = pa[s2][2] = pa[s2][3] = 0u;
    const u32 qdesc_a = q_s + 64 * e;
#if V5SPEC
    float mus[2] = {0.f, 0.f};  // the exponent offset that goes with m (0 while a row has seen no key)
#endif
#if V5NOMAX == 7
    int dblk = -1;       // the block this warp dropped (P overflowed), rebuilt after the loop
    bool safe7 = false;  // max-first from then on
    volatile int park7[3];  // what the rebuild needs, kept out of the hot loop's registers
    park7[0] = lo + b0 * VB; park7[1] = c1; park7[2] = seq;
#endif
#if V5MINI && V5MPRE
#if V5NOMAX || !V5PVH
#error "mini is built on the max-tracked paths with pvh 1 (no nomax)"
#endif
    {  // the step's own 8 keys first (token j attends own keys 0..j): it needs no gather, so it runs while the
       // producer's first K/V block is still landing. m = -inf, l = 0, acc = 0 here, so there is nothing to rescale.
        
        
        float Sn[4];
        wg_qk8_ss(Sn, sw128_desc(qdesc_a), sw128_desc(mk_s + 64 * e));
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int ee = 0; ee < 2; ++ee)
                if (!(has_new && 2 * t + ee <= 2 * tq + hf)) Sn[2 * hf + ee] = NEG_INF;
        float mu[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = fmaxf(Sn[2 * hf], Sn[2 * hf + 1]);
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            m[hf] = v * score_c;
            mu[hf] = (m[hf] == NEG_INF) ? 0.f : m[hf];
#if V5SPEC
            mus[hf] = mu[hf];
#endif
        }
        const float p0 = ex2(fmaf(Sn[0], score_c, -mu[0])), p1 = ex2(fmaf(Sn[1], score_c, -mu[0]));
        const float p2 = ex2(fmaf(Sn[2], score_c, -mu[1])), p3 = ex2(fmaf(Sn[3], score_c, -mu[1]));
        l[0] = p0 + p1;
        l[1] = p2 + p3;
        const u32 pn[4] = {pack_h2(p0, p1), pack_h2(p2, p3), 0u, 0u};
        wg_pv1_mn(acc, pn, sw128_desc(mk_s + 1024 + 2048 * e));
    }
#endif

#if V5TRIM
#if SK != NV || V5NOMAX != 7 || V5MINI || WINDOW > 0
#error "V5TRIM is written for the nomax 7 full-layer loop with SK == NV"
#endif
    // the loop's bookkeeping as counters and block-index thresholds: stage st = i % SK with parity ph = (i / SK) & 1,
    // blocks i >= i_need reach past c1 or seq (masked), blocks i >= i_pblk hold this step's own keys
#if !(V5UNR & 2)
    int st = 0;
#endif
    u32 ph = 0u;
    const int i_need = (min(c1, seq) - lo) / VB - b0;
    const int i_pblk = has_new ? (seq - lo) / VB - b0 : 0x7fffffff;
    bool slow7 = true;  // safe7, or a row of this warp that has seen no key yet: the max-first path
#endif
#if V5UNR & 2
#if !V5TRIM
#error "V5UNR is built on V5TRIM (SK == NV)"
#endif
     
     
    for (int i0 = 0; i0 < n; i0 += SK) {
#pragma unroll
    for (int st = 0; st < SK; ++st) {
    const int i = i0 + st;
    if (i < n) {
#else
    for (int i = 0; i < n; ++i) {
#endif
#if V5TRIM
        const int vs = st;
        mbar_wait(BFULL(st), ph);
#if V5LZ
        if (i == 0) fence_async_smem();   
#endif
#else
        const int st = i % SK, vs = i % NV;
        mbar_wait(BFULL(st), (i / SK) & 1);
#if V5LZ
        if (i == 0) fence_async_smem();   
#endif
#endif
        const u32 kst = ring_s + st * 8192;
        const u32 vt_h = vt_s + vs * 16384 + e * 8192;
#if V5TRIM
        const bool pblk = i >= i_pblk;
#else
        const int pos0 = lo + (b0 + i) * VB;
        const bool pblk = !V5MINI && has_new && pos0 + VB > seq;  // the block holds this step's own keys: patch them in
        const bool pme = my_new && np >= pos0 && np < pos0 + VB;
        const int ks = np - pos0;
#endif
        if (pblk) {
#if V5TRIM
            const int pos0 = lo + (b0 + i) * VB;
            const bool pme = my_new && np >= pos0 && np < pos0 + VB;
            const int ks = np - pos0;
#endif
            if (pme) {
                const int q16 = 4 * ne + ((tid & 7) >> 1), within = 8 * (tid & 1);
                sts64(kst + ks * 128 + ((q16 ^ (ks & 7)) << 4) + within, kn8);
            }
            fence_async_smem();
            bar_named(1 + e, 128);
        }
#if V5TRIM
        const bool need = i >= i_need;
#else
        bool need = (pos0 + VB > c1) || (pos0 + VB > seq);
#endif
#if WINDOW > 0
        need = need || (pos0 < seq + 8 - WINDOW);
#endif
        float S[VNT][4];
#if V5UNR & 4
        wg_qk_ss_lo(S, sw128_desc(qdesc_a), sw128_lo(kst + 64 * e));
#else
        wg_qk_ss(S, sw128_desc(qdesc_a), sw128_desc(kst + 64 * e));
#endif
        if (lane == 0) mbar_arrive(BKEMP(st));
        reg_fence(S);
        reg_fence(acc);
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2)
            asm volatile("" : "+r"(pa[s2][0]), "+r"(pa[s2][1]), "+r"(pa[s2][2]), "+r"(pa[s2][3]));
        if (need) {
#if V5TRIM
            const int pos0 = lo + (b0 + i) * VB;
#endif
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                    for (int ee = 0; ee < 2; ++ee) {
                        const int p = pos0 + 8 * kt + 2 * t + ee;
                        const int j = 2 * tq + hf;
                        bool ok = (p < c1) && (p <= seq + j);
#if WINDOW > 0
                        ok = ok && (p > seq + j - WINDOW);
#endif
                        if (!ok) S[kt][2 * hf + ee] = NEG_INF;
                    }
        }
#if V5NOMAX >= 6 && (V5PVH || !V5SPEC)
#error "nomax 6/7 are built on spec 1, pvh 0"
#endif
#if V5NOMAX == 7 && V5E2I
#error "nomax 7 rebuilds with unscaled E4M3 V"
#endif
#if V5NOMAX < 6
        float mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
            mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
        }
        bool any_rescale = false;
        float al[2], mu[2];
#if V5SPEC
        // lazy rescale without the quad reductions in the common case: each thread checks its own 16 scores per row
        // against the reference max; only a warp with a jump somewhere reduces over the quad and moves the max
        al[0] = al[1] = 1.0f;
        if (__any_sync(0xffffffffu, (mx[0] * score_c > m[0] + (float)V5LAZY) || (mx[1] * score_c > m[1] + (float)V5LAZY))) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float v = mx[hf];
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                const float vsc = v * score_c;
                const bool up = vsc > m[hf] + (float)V5LAZY;
                const float mn = up ? vsc : m[hf];
                const float muv = (mn == NEG_INF) ? 0.f : mn;
                if (up) al[hf] = ex2(m[hf] - muv);
                any_rescale |= up;
                m[hf] = mn;
                mus[hf] = muv;
            }
        }
        mu[0] = mus[0]; mu[1] = mus[1];
#else
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mx[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
#if V5LAZY
            // lazy rescale (exact): the reference max moves only when the block max exceeds it by more than V5LAZY
            // (log2 units), so P <= 2^V5LAZY (fine in FP16) and acc is rescaled only on those rare jumps
            const float vsc = v * score_c;
            const bool up = vsc > m[hf] + (float)V5LAZY;
            const float mn = up ? vsc : m[hf];
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = up ? ex2(m[hf] - mu[hf]) : 1.0f;
            any_rescale |= up;
#else
            const float mn = fmaxf(m[hf], v * score_c);
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = ex2(m[hf] - mu[hf]);
            any_rescale |= (al[hf] != 1.0f);
#endif
            m[hf] = mn;
        }
#endif
#endif
#if V5PVH
        // rescale first; P of keys 0..31 goes to the tensor cores while keys 32..63's exponentials are computed
        if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
            for (int i2 = 0; i2 < 8; ++i2) {
                acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
            }
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            pa[s2][0] = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            pa[s2][1] = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            pa[s2][2] = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            pa[s2][3] = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
        }
        mbar_wait(BVFUL(vs), (i / NV) & 1);
        if (pblk) {
            if (pme) sts128(vt_h + ks * 128 + (((tid & 7) ^ (ks & 7)) << 4), cv_lo(vn8.x), cv_hi(vn8.x), cv_lo(vn8.y), cv_hi(vn8.y));
            fence_async_smem();
            bar_named(1 + e, 128);
        }
        const unsigned long long vdesc = sw128_desc(vt_h);
        wg_pv_half(acc, pa[0], pa[1], vdesc);
#pragma unroll
        for (int kt = 4; kt < 8; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
#pragma unroll
        for (int s2 = 2; s2 < 4; ++s2) {
            pa[s2][0] = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            pa[s2][1] = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            pa[s2][2] = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            pa[s2][3] = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
        }
        wg_pv_half(acc, pa[2], pa[3], vdesc + 256);
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
        wg_wait_acc_pa(acc, pa);
#else
#if V5NOMAX >= 6
        // No block max in the common case: P = 2^(s c - mu) in place; a per-thread sum <= 2^15 proves every P <= 2^15.
        // Otherwise the warp takes the max of its P values per row and moves the reference up by k = floor(log2
        // max P), scaling this block's P, the row sum, acc and l by the exact power of two 2^-k (no QK redo).
        float al[2] = {1.0f, 1.0f};
        bool any_rescale = false;
        #if V5NOMAX == 7
#if V5TRIM
        const bool fresh = pblk || slow7;
#else
        const bool fresh = pblk || safe7 || __any_sync(0xffffffffu, (m[0] == NEG_INF) || (m[1] == NEG_INF));
#endif
#else
        const bool fresh = __any_sync(0xffffffffu, (m[0] == NEG_INF) || (m[1] == NEG_INF));
#endif
        if (fresh) {
            float mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt) {
                mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
                mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
            }
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float v = mx[hf];
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                const float vsc = v * score_c;
                const bool up = vsc > m[hf] + (float)V5LAZY;
                const float mn = up ? vsc : m[hf];
                const float muv = (mn == NEG_INF) ? 0.f : mn;
                if (up) al[hf] = ex2(m[hf] - muv);
                any_rescale |= up;
                m[hf] = mn;
                mus[hf] = muv;
            }
#if V5TRIM
            slow7 = safe7 || __any_sync(0xffffffffu, (m[0] == NEG_INF) || (m[1] == NEG_INF));
            if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
                for (int i2 = 0; i2 < 8; ++i2) {
                    acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                    acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
                }
            }
#endif
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mus[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mus[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mus[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mus[1])); ps1 += S[kt][3];
        }
        if (!fresh && __any_sync(0xffffffffu, (ps0 > (float)(V5NMT)) || (ps1 > (float)(V5NMT)))) {
            float pm0 = 0.f, pm1 = 0.f;
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt) {
                pm0 = fmaxf(pm0, fmaxf(S[kt][0], S[kt][1]));
                pm1 = fmaxf(pm1, fmaxf(S[kt][2], S[kt][3]));
            }
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 1));
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 2));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 1));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 2));
#if V5NOMAX == 7
            if (V5RCALL || __any_sync(0xffffffffu, !(pm0 <= (float)(V5CAT)) || !(pm1 <= (float)(V5CAT)))) {
                // P near or past the FP32 range (V5RCALL: test hook). Drop this block's P for now: it is rebuilt
                // exactly after the loop; from here on this warp takes the max-first path, so it drops at most one
#pragma unroll
                for (int kt = 0; kt < VNT; ++kt)  // in place (an assigned constant makes ptxas spill the hot loop)
                    asm volatile("and.b32 %0, %0, 0;\n\tand.b32 %1, %1, 0;\n\tand.b32 %2, %2, 0;\n\tand.b32 %3, %3, 0;"
                                 : "+f"(S[kt][0]), "+f"(S[kt][1]), "+f"(S[kt][2]), "+f"(S[kt][3]));
                asm volatile("and.b32 %0, %0, 0;\n\tand.b32 %1, %1, 0;" : "+f"(ps0), "+f"(ps1));
                dblk = i;
                safe7 = true;
#if V5TRIM
                slow7 = true;
#endif
            } else {
#endif
            const int k0 = min((__float_as_int(pm0) >> 23) - 127, 126), k1 = min((__float_as_int(pm1) >> 23) - 127, 126);
            const bool u0 = pm0 > 256.f, u1 = pm1 > 256.f;
            const float s0 = u0 ? __int_as_float((127 - k0) << 23) : 1.0f, s1 = u1 ? __int_as_float((127 - k1) << 23) : 1.0f;
#pragma unroll
            for (int kt = 0; kt < VNT; ++kt) {
                S[kt][0] *= s0; S[kt][1] *= s0; S[kt][2] *= s1; S[kt][3] *= s1;
            }
            ps0 *= s0; ps1 *= s1;
            if (u0) { al[0] = s0; mus[0] += (float)k0; m[0] = mus[0]; }
            if (u1) { al[1] = s1; mus[1] += (float)k1; m[1] = mus[1]; }
            any_rescale |= u0 || u1;
#if V5TRIM
            if (__any_sync(0xffffffffu, u0 || u1)) {
#pragma unroll
                for (int i2 = 0; i2 < 8; ++i2) {
                    acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                    acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
                }
            }
#endif
#if V5NOMAX == 7
            }
#endif
        }
#else
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mu[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mu[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mu[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mu[1])); ps1 += S[kt][3];
        }
#endif
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
#if !V5TRIM  // V5TRIM rescales acc inside the two branches that can move the reference
        if (__any_sync(0xffffffffu, any_rescale)) {
#pragma unroll
            for (int i2 = 0; i2 < 8; ++i2) {
                acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
                acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
            }
        }
#endif
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            pa[s2][0] = pack_h2(S[2 * s2][0], S[2 * s2][1]);
            pa[s2][1] = pack_h2(S[2 * s2][2], S[2 * s2][3]);
            pa[s2][2] = pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]);
            pa[s2][3] = pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]);
        }
#if V5TRIM
        mbar_wait(BVFUL(st), ph);
#else
        mbar_wait(BVFUL(vs), (i / NV) & 1);
#endif
        if (pblk) {
#if V5TRIM
            const int pos0 = lo + (b0 + i) * VB;
            const bool pme = my_new && np >= pos0 && np < pos0 + VB;
            const int ks = np - pos0;
#endif
            if (pme) sts128(vt_h + ks * 128 + (((tid & 7) ^ (ks & 7)) << 4), cv_lo(vn8.x), cv_hi(vn8.x), cv_lo(vn8.y), cv_hi(vn8.y));
            fence_async_smem();
            bar_named(1 + e, 128);
        }
#if V5UNR & 4
        wg_pv_sync_mn_lo(acc, pa, sw128_lo(vt_h));
#else
        wg_pv_sync_mn(acc, pa, sw128_desc(vt_h));
#endif
#endif
        if (lane == 0) mbar_arrive(BVEMP(vs));
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2)
            asm volatile("" : "+r"(pa[s2][0]), "+r"(pa[s2][1]), "+r"(pa[s2][2]), "+r"(pa[s2][3]));
#if V5UNR & 2
    }   
    }  // st
    ph ^= 1u;
    }
#else
#if V5TRIM
        if (++st == SK) { st = 0; ph ^= 1u; }
#endif
    }
#endif
#if V5MINI && !V5MPRE
#if V5SPEC || V5LAZY || V5NOMAX || !V5PVH
#error "mini is built on the plain max path (pvh 1, no lazy / spec / nomax)"
#endif
    {   
        float Sn[4];
        wg_qk8_ss(Sn, sw128_desc(qdesc_a), sw128_desc(mk_s + 64 * e));
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int ee = 0; ee < 2; ++ee)
                if (!(has_new && 2 * t + ee <= 2 * tq + hf)) Sn[2 * hf + ee] = NEG_INF;
        const float mxa[2] = {fmaxf(Sn[0], Sn[1]), fmaxf(Sn[2], Sn[3])};
        float al[2], mu[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mxa[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            const float mn = fmaxf(m[hf], v * score_c);
            mu[hf] = (mn == NEG_INF) ? 0.f : mn;
            al[hf] = ex2(m[hf] - mu[hf]);
            m[hf] = mn;
        }
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2) {
            acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
            acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
        }
        const float p0 = ex2(fmaf(Sn[0], score_c, -mu[0])), p1 = ex2(fmaf(Sn[1], score_c, -mu[0]));
        const float p2 = ex2(fmaf(Sn[2], score_c, -mu[1])), p3 = ex2(fmaf(Sn[3], score_c, -mu[1]));
        l[0] = l[0] * al[0] + (p0 + p1);
        l[1] = l[1] * al[1] + (p2 + p3);
        const u32 pn[4] = {pack_h2(p0, p1), pack_h2(p2, p3), 0u, 0u};
        wg_pv1_mn(acc, pn, sw128_desc(mk_s + 1024 + 2048 * e));
    }
#endif
#if V5NOMAX == 7
    if (dblk >= 0) {  // warp-uniform
        // the block this warp dropped, rebuilt exactly: FP32 scores from the E4M3 Q tile and the keys' cache rows,
        // FP32 P, E4M3 V from the cache (the block holds none of this step's own keys: those take the max-first path).
        // Indices are re-derived here so that none of them occupies a register through the hot loop.
        u32 tx, by_, bz_;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tx));
        asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(by_));
        asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(bz_));
        const int ln = tx & 31, gg = ln >> 2, tt = ln & 3, wq = (tx >> 5) & 3;
        const int pos0 = park7[0] + dblk * VB, c1x = park7[1], seqx = park7[2];
#if V5RAMP
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(by_));
#elif V5ORD
        by_ = lds32u(((smem_u32(smem) + 1023u) & ~1023u) + SK * 16384 + NV * 16384 + 8192 + 248);
#endif
        const int* ptbx = pt + (long long)by_ * pt_stride;
        const int kvh = bz_ * 2 + e;
        const u32 qsx = qdesc_a - 64 * e;
        float S[VNT][4];  // runtime-indexed: local memory (this path is cold)
#pragma unroll 1
        for (int el = 0; el < 32; ++el) {
                const int kt = el >> 2, x = el & 3;
                const int hf = x >> 1, ee = x & 1;
                const int p = pos0 + 8 * kt + 2 * tt + ee;
                const int j = 2 * wq + hf;
                bool ok = (p < c1x) && (p <= seqx + j);
#if WINDOW > 0
                ok = ok && (p > seqx + j - WINDOW);
#endif
                float sv = NEG_INF;
                if (ok) {
                    const int row = 16 * wq + 8 * hf + gg;
                    const u32* kr = reinterpret_cast<const u32*>(kc + (size_t)(u32)row_of(ptbx, p) * ROWB + kvh * 64);
                    const u32 qb = qsx + row * 128;
                    float a = 0.f;
#pragma unroll 1
                    for (int c = 0; c < 16; ++c) {  // dims 4c .. 4c + 3: Q chunk 4e + c / 4, bytes 4 (c % 4) ..
                        float qf[4], kf[4];
                        e4x4f(lds32u(qb + (((4 * e + (c >> 2)) ^ (row & 7)) << 4) + 4 * (c & 3)), qf);
                        e4x4f(kr[c], kf);
                        a = fmaf(qf[0], kf[0], a); a = fmaf(qf[1], kf[1], a);
                        a = fmaf(qf[2], kf[2], a); a = fmaf(qf[3], kf[3], a);
                    }
                    sv = a;
                }
                S[kt][x] = sv;
        }
        float al[2] = {1.0f, 1.0f}, mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            mx[0] = fmaxf(mx[0], fmaxf(S[kt][0], S[kt][1]));
            mx[1] = fmaxf(mx[1], fmaxf(S[kt][2], S[kt][3]));
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float v = mx[hf];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            const float vsc = v * score_c;
            const bool up = vsc > m[hf] + (float)V5LAZY;
            const float mn = up ? vsc : m[hf];
            const float muv = (mn == NEG_INF) ? 0.f : mn;
            if (up) al[hf] = ex2(m[hf] - muv);
            m[hf] = mn;
            mus[hf] = muv;
        }
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < VNT; ++kt) {
            S[kt][0] = ex2(fmaf(S[kt][0], score_c, -mus[0])); ps0 += S[kt][0];
            S[kt][1] = ex2(fmaf(S[kt][1], score_c, -mus[0])); ps0 += S[kt][1];
            S[kt][2] = ex2(fmaf(S[kt][2], score_c, -mus[1])); ps1 += S[kt][2];
            S[kt][3] = ex2(fmaf(S[kt][3], score_c, -mus[1])); ps1 += S[kt][3];
        }
        l[0] = l[0] * al[0] + ps0;
        l[1] = l[1] * al[1] + ps1;
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2) {
            acc[i2][0] *= al[0]; acc[i2][1] *= al[0];
            acc[i2][2] *= al[1]; acc[i2][3] *= al[1];
        }
        // P x V: quad lane 4 g + (k % 8) / 2 holds P[row][k] in slot (k / 8, 2 hf + k % 2); acc[j2][2 hf + ee] is
        // row 16 tq + 8 hf + g, dim 8 j2 + 2 t + ee
#pragma unroll 1
        for (int k = 0; k < 64; ++k) {
            const int src = (ln & ~3) | ((k & 7) >> 1);
            const float p0 = __shfl_sync(0xffffffffu, S[k >> 3][k & 1], src);
            const float p1 = __shfl_sync(0xffffffffu, S[k >> 3][2 + (k & 1)], src);
             
             
            const int pk = pos0 + k;
            bool vok = (pk < c1x) && (pk <= seqx + 2 * wq + 1);
#if WINDOW > 0
            vok = vok && (pk > seqx + 2 * wq - WINDOW);
#endif
            if (vok) {  // warp-uniform
                const u8* vr = vc + (size_t)(u32)row_of(ptbx, pos0 + k) * ROWB + kvh * 64 + 2 * tt;
#pragma unroll
                for (int j2 = 0; j2 < 8; ++j2) {
                    float vf[2];
                    e4x2f(*reinterpret_cast<const u16*>(vr + 8 * j2), vf);
                    acc[j2][0] = fmaf(p0, vf[0], acc[j2][0]); acc[j2][1] = fmaf(p0, vf[1], acc[j2][1]);
                    acc[j2][2] = fmaf(p1, vf[0], acc[j2][2]); acc[j2][3] = fmaf(p1, vf[1], acc[j2][3]);
                }
            }
        }
    }
#endif
#if V5NOMAX == 7
    {  // the epilogue's indices re-derived as well, so they need no register through the loop and the rebuild
    u32 tx3, bx3, by3, bz3;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tx3));
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(bx3));
    asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(by3));
    asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(bz3));
#if V5ORD
    by3 = lds32u(((smem_u32(smem) + 1023u) & ~1023u) + SK * 16384 + NV * 16384 + 8192 + 248);
#endif
#if V5RAMP
    const int s = by3, b = bx3, kp = bz3, g = (tx3 & 31) >> 2, t = tx3 & 3, tq = (tx3 >> 5) & 3;
#else
    const int s = bx3, b = by3, kp = bz3, g = (tx3 & 31) >> 2, t = tx3 & 3, tq = (tx3 >> 5) & 3;
#endif
#endif
#if V5E2I
#pragma unroll
    for (int i2 = 0; i2 < 8; ++i2) { acc[i2][0] *= 256.f; acc[i2][1] *= 256.f; acc[i2][2] *= 256.f; acc[i2][3] *= 256.f; }
#endif
    const long long base = ((long long)(b * KP + kp) * NSPLIT + s) * 128;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        float lt = l[hf];
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        const int j = 2 * tq + hf;
        const long long row = base + (8 * e + g) * 8 + j;
#if V5L2 & 2
        const unsigned long long opol = pol_evict_last();
#pragma unroll
        for (int j2 = 0; j2 < 8; ++j2)
            stg2h(part_o + row * 64 + 8 * j2 + 2 * t, acc[j2][2 * hf], acc[j2][2 * hf + 1], opol);
#else
#pragma unroll
        for (int j2 = 0; j2 < 8; ++j2)
            *reinterpret_cast<float2*>(part_o + row * 64 + 8 * j2 + 2 * t) = make_float2(acc[j2][2 * hf], acc[j2][2 * hf + 1]);
#endif
        if (t == 0) { part_m[row] = m[hf]; part_l[row] = lt; }
    }
#if V5NOMAX == 7
    }
#endif
#if V5UNI
    };
#if V5HEAD
    if (eh == 0) consumer(0); else consumer(1);
#else
    if (warp < 4) consumer(0); else consumer(1);
#endif
#else
    }
#endif
}
#undef BFULL
#undef BKEMP
#undef BVEMP
#undef BVFUL
#endif

'''
)
def _cp78_v5pw_patch (src ):
  def rep (t ,old ,new ):
    assert t .count (old )==1 ,old [:80 ]
    return t .replace (old ,new )
  src =rep (src ,"#ifndef V5SQ\n#define V5SQ 0\n#endif\n","#ifndef V5SQ\n#define V5SQ 0\n#endif\n" "#ifndef V5PW\n#define V5PW 0\n#endif\n" "#if V5PW && V5QE\n#error \"V5QE loads qkv in the shared prologue, before V5PW's consumer wait\"\n#endif\n")
  src =rep (src ,'''    int qkv_stride, int pt_stride, float score_c, float theta, u16* __restrict__ out)
{
    extern __shared__ __align__(128) u8 smem[];
#if PDLT
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if V5RAMP''','''    int qkv_stride, int pt_stride, float score_c, float theta, u16* __restrict__ out)
{
#if V5PW
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
    asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    extern __shared__ __align__(128) u8 smem[];
#if PDLT
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if V5RAMP''')
  src =rep (src ,'''    // ---------------- consumers ----------------
#if NPW == 4 && !V5HEAD
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREG));
#endif
#if V5UNI''','''    // ---------------- consumers ----------------
#if NPW == 4 && !V5HEAD
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREG));
#endif
#if V5PW
    asm volatile("griddepcontrol.wait;" ::: "memory");  // V5PW: the qkv GEMM is complete and visible from here on
#endif
#if V5UNI''')
  return src 
_CP78_SRC =_cp78_v5pw_patch (_CP78_CUDA_SRC )
CP78_ON =True 
CP78_V5PW =1 
_CP78_MODS ={}
def _cp78_v5_smem (sk ,nv =3 ,mini =0 ):
  return sk *16384 +nv *16384 +8192 +1024 +(6144 if mini else 256 )
def _cp78_cuda_kernel (defs ,name ="attn_verify5"):
  defs =dict ({"FUSED":0 ,"NWARPS":4 ,"CLUSTER":0 ,"PUSH":0 ,"PDLT":0 ,"V4ONE":0 ,"DSW":0 ,"DCLE":0 ,"DPWE":0 ,"DKH1":0 ,"VM":0 ,"DKF":0 ,"V5KF":0 ,"DTRIM":0 ,"DORD":0 },**defs )
  key =(name ,)+tuple (sorted (defs .items ()))
  k =_CP78_MODS .get (key )
  if k is None :
    head ="".join (f"#define {n} {v}\n"for n ,v in defs .items ())
    mod =cupy .RawModule (code =_pdl_src (head +_CP78_SRC ),options =("-std=c++17","-arch=sm_90a"))
    k =_PDLKernel (mod .get_function (name ))
    k .max_dynamic_shared_size_bytes =_cp78_v5_smem (defs ["SK"],defs ["NV"],defs .get ("V5MINI",0 ))
    _CP78_MODS [key ]=k 
    if _ATTN_DEBUG :
      print ("KREG cp78",name ,sorted (defs .items ()),"regs",k .num_regs ,"local",k .local_size_bytes ,flush =True )
  return k 
@triton .jit 
def _cp78_merge_rows (part_o ,part_m ,part_l ,qkv ,out ,v_scale_p ,qkv_stride ,eps ,b ,kb ,r ,sg ,NSPLIT :tl .constexpr ,NSP :tl .constexpr ,R :tl .constexpr ,SC :tl .constexpr ,L :tl .constexpr ,HQ :tl .constexpr ,HKV :tl .constexpr ,SCALED :tl .constexpr ,FOLD :tl .constexpr =0 ):
  "Merge the splits of rows r ([R] row indices inside the pair's M rows), gated norm, store (P78)."
  M :tl .constexpr =16 *L 
  KB :tl .constexpr =HKV //2 
  bk =b *KB +kb 
  ss =tl .arange (0 ,NSP )
  sv =ss <NSPLIT 
  idx =(bk *NSPLIT +ss )[:,None ]*M +r [None ,:]
  d =tl .arange (0 ,64 )
  if NSP <=SC :
    m =tl .load (part_m +idx ,mask =sv [:,None ],other =float ("-inf"),cache_modifier =".cg")
    lp =tl .load (part_l +idx ,mask =sv [:,None ],other =0.0 ,cache_modifier =".cg")
    o =tl .load (part_o +idx [:,:,None ]*64 +d [None ,None ,:],mask =sv [:,None ,None ],other =0.0 ,cache_modifier =".cg")
    mx =tl .max (m ,0 )
    w =tl .exp2 (m -mx [None ,:])
    lt =tl .sum (w *lp ,0 )
    a =tl .sum (o *w [:,:,None ],0 )
  else :
    m =tl .load (part_m +idx ,mask =sv [:,None ],other =float ("-inf"),cache_modifier =".cg")
    mx =tl .max (m ,0 )
    lt =tl .sum (tl .exp2 (m -mx [None ,:])*tl .load (part_l +idx ,mask =sv [:,None ],other =0.0 ,cache_modifier =".cg"),0 )
    a =tl .zeros ([R ,64 ],tl .float32 )
    for s0 in tl .static_range (0 ,NSP ,SC ):
      si =s0 +tl .arange (0 ,SC )
      svc =si <NSPLIT 
      ic =(bk *NSPLIT +si )[:,None ]*M +r [None ,:]
      w =tl .exp2 (tl .load (part_m +ic ,mask =svc [:,None ],other =float ("-inf"),cache_modifier =".cg")-mx [None ,:])
      o =tl .load (part_o +ic [:,:,None ]*64 +d [None ,None ,:],mask =svc [:,None ,None ],other =0.0 ,cache_modifier =".cg")
      a +=tl .sum (o *w [:,:,None ],0 )
  if FOLD :
    f =lt 
    if SCALED :
      f =lt /tl .load (v_scale_p )
    a =a *tl .rsqrt (tl .sum (a *a ,1 )/64.0 +eps *f *f )[:,None ]
  else :
    a =a /lt [:,None ]
    if SCALED :
      a =a *tl .load (v_scale_p )
    a =a *tl .rsqrt (tl .sum (a *a ,1 )/64.0 +eps )[:,None ]
  hh =r //L 
  j =r %L 
  tok =(b *L +j ).to (tl .int64 )
  head =kb *16 +hh 
  col =head [:,None ]*64 +d [None ,:]
  y =a *sg 
  tl .store (out +tok [:,None ]*(HQ *64 )+col ,y .to (tl .bfloat16 ))
@triton .jit 
def _cp78_combine (part_o ,part_m ,part_l ,qkv ,out ,v_scale_p ,qkv_stride ,eps ,NSPLIT :tl .constexpr ,NSP :tl .constexpr ,RB :tl .constexpr ,SC :tl .constexpr ,L :tl .constexpr ,HQ :tl .constexpr ,HKV :tl .constexpr ,SCALED :tl .constexpr ,PDL :tl .constexpr =0 ,FOLD :tl .constexpr =0 ,OET :tl .constexpr =0 ):
  pid =tl .program_id (0 )
  M :tl .constexpr =16 *L 
  KB :tl .constexpr =HKV //2 
  nrb :tl .constexpr =M //RB 
  rb =pid %nrb 
  bk =pid //nrb 
  b =bk //KB 
  kb =bk %KB 
  r =rb *RB +tl .arange (0 ,RB )
  if PDL :
    if OET :
      _tec .gdc_launch_dependents ()
    _tec .gdc_wait ()
    if not OET :
      _tec .gdc_launch_dependents ()
  d =tl .arange (0 ,64 )
  tok =(b *L +r %L ).to (tl .int64 )
  col =(kb *16 +r //L )[:,None ]*64 +d [None ,:]
  sg =tl .sigmoid (tl .load (qkv +tok [:,None ]*qkv_stride +(HQ +2 *HKV )*64 +col ).to (tl .float32 ))
  _cp78_merge_rows (part_o ,part_m ,part_l ,qkv ,out ,v_scale_p ,qkv_stride ,eps ,b ,kb ,r ,sg ,NSPLIT ,NSP ,RB ,SC ,L ,HQ ,HKV ,SCALED ,FOLD )
CP78_V5P ={"v2":5 ,"sk":2 ,"npw":2 ,"nv":3 ,"pvh":1 ,"e2i":0 ,"minb":2 ,"stages":2 ,"pf":4 }
CP78_V5W4 ={"npw":4 ,"preg":40 ,"creg":96 }
CP78_V5FU ={"lazy":8 ,"uni":1 ,"spec":1 ,"pvh":0 ,"l2":1 }
CP78_V5_MINI_PRE =True 
CP78_V5_OKR =True 
CP78_FV1_HEAD =True 
CP78_FV1_SQ =True 
CP78_SV_HEAD =True 
CP78_SVH_FOLD =0 
CP78_SV_LAZY =True 
CP78_SV_SPEC =False 
CP78_NM7_BLK =20 
CP78_FV_W1 =True 
CP78_FV_ORD =0 
CP78_V5_TRIM =True 
CP78_V5_UNR =1 
CP78_HORD_DEF =1 
CP78_SV1_OKR =False 
CP78_LZ_DEF =1 
CP78_LZF_DEF =0 
CP78_V5KF_DEF =0 
CP78_V5VCF_DEF =1 
CP78_FOLD_DEF =1 
CP78_CW26_DEF =1 
CP78_OET =0 
def _cp78_num_sms ():
  return torch .cuda .get_device_properties (torch .cuda .current_device ()).multi_processor_count 
CP78_SV_FLOOR =1 
CP78_SVH_CAP =1 
CP78_SVH_MINB =3 
CP78_FVSM_BLK =12 
CP78_SV_NOEMPTY =1 
CP78_SV_CRB8 =1 
CP78_FV_CRB2 =1 
def _cp78_verify_params0 (cfg ,data ):
  batch =cfg ["batch"]
  kb =cfg ["num_kv_heads"]//2 
  blocks =_cdiv ((_n_max (cfg ,data )if data is not None else cfg ["window"])+8 ,64 )
  if cfg ["window"]:
    nsplit =max (1 ,min (blocks ,round (128 /(batch *kb ))))
    if CP78_SV_FLOOR :
      nsplit =max (1 ,min (blocks ,_cp78_num_sms ()//(batch *kb )))
    mini =int (CP78_V5_MINI_PRE or nsplit >=blocks )
    return dict (CP78_V5P ,**(CP78_V5W4 if batch *kb >=8 else {}),nsplit =nsplit ,mini =mini ,okr =int (CP78_V5_OKR ))
  nsplit =528 //(batch *kb )
  if nsplit >_cdiv (blocks ,8 ):
    nsplit =min (264 //(batch *kb ),_cdiv (blocks ,4 ))
  nsplit =max (1 ,nsplit )
  fold =CP78_FV_ORD and kb ==1 and 8 <=batch <=32 
  if CP78_FV_W1 and batch *kb *nsplit >264 and (blocks <64 *nsplit or fold ):
    nsplit =max (1 ,264 //(batch *kb ))
  small =2 <=batch *kb <8 and blocks >=CP78_FVSM_BLK *nsplit 
  if batch *kb >=8 or small :
    nm =({"nomax":7 ,"trim":int (CP78_V5_TRIM ),"unr":CP78_V5_UNR }if blocks >=CP78_NM7_BLK *nsplit or small else {})
    if nm .get ("unr",0 )&1 :
      nm ["preg"]=48 
    if blocks >=64 *nsplit and batch *kb *nsplit >264 :
      nm ["ramp"]=2 
    return dict (dict (CP78_V5P ,**CP78_V5W4 ,sk =3 ,nsplit =nsplit ,**CP78_V5FU ),**nm )
  return dict (CP78_V5P ,nsplit =nsplit ,**CP78_V5FU )
def _cp78_verify_params (cfg ,data ):
  p =_cp78_verify_params0 (cfg ,data )
  one =bool (cfg ["window"])and cfg ["batch"]*(cfg ["num_kv_heads"]//2 )==1 
  if not p .get ("nomax")and one :
    p =dict (p ,head1 =1 )
    if not CP78_SV1_OKR :
      p =dict (p ,okr =0 )
  elif (CP78_SV_HEAD and cfg ["window"]and p ["nsplit"]>=8 and 2 *cfg ["batch"]*(cfg ["num_kv_heads"]//2 )*p ["nsplit"]<=2 *_cp78_num_sms ()):
    p =dict (p ,head1 =1 ,npw =2 ,fold =CP78_SVH_FOLD )
    if CP78_SVH_CAP :
      pairs =cfg ["batch"]*(cfg ["num_kv_heads"]//2 )
      blocks =_cdiv (_n_max (cfg ,data )+8 ,64 )
      cap =max (1 ,_cp78_num_sms ()//(2 *pairs ))
      if (2 *pairs *p ["nsplit"]>_cp78_num_sms ()and 2 *blocks <5 *p ["nsplit"]and _cdiv (_cdiv (cfg ["window"]-1 ,64 ),cap )>=CP78_SVH_MINB ):
        p ["nsplit"]=cap 
    if CP78_SV_NOEMPTY :
      nb =_cdiv (cfg ["window"]-1 ,64 )
      bper =_cdiv (nb ,p ["nsplit"])
      if bper >=3 :
        p ["nsplit"]=_cdiv (nb ,bper )
  elif CP78_FV1_HEAD and not p .get ("nomax")and cfg ["batch"]*(cfg ["num_kv_heads"]//2 )==1 :
    p =dict (p ,head1 =1 ,nsplit =max (1 ,p ["nsplit"]//2 ),pdl =1 ,sq5 =int (CP78_FV1_SQ ))
  if (CP78_SV_LAZY or CP78_SV_SPEC )and cfg ["window"]and p .get ("mini"):
    p =dict (p ,lazy =8 ,spec =int (CP78_SV_SPEC ))
  if not p .get ("ramp")and not p .get ("sq5")and 2 <=cfg ["batch"]<=32 :
    if CP78_FV_ORD and not cfg ["window"]and p .get ("nomax")==7 :
      p =dict (p ,ord =CP78_FV_ORD )
  return p 
def _cp78_run_verify (data ,params ):
  cfg =data ["config"]
  batch ,length =cfg ["batch"],cfg ["q_len"]
  hq ,hkv =cfg ["num_q_heads"],cfg ["num_kv_heads"]
  kb =hkv //2 
  m =16 *length 
  page =cfg ["page_size"]
  assert params .get ("v2")==5 
  nsplit =max (1 ,min (params ["nsplit"],_cdiv (_n_max (cfg ,data )+8 ,64 )))
  pdl =int (bool (params .get ("pdl",bool (cfg ["window"])or batch *kb >1 )))
  nsp =triton .next_power_of_2 (nsplit )
  qkv =data ["qkv"].view (batch *length ,-1 )
  dev =qkv .device 
  part_o =torch .empty ((batch *kb *nsplit *m ,64 ),dtype =torch .float32 ,device =dev )
  part_m =torch .empty ((batch *kb *nsplit *m ,),dtype =torch .float32 ,device =dev )
  part_l =torch .empty_like (part_m )
  out =torch .empty ((batch ,length ,hq *64 ),dtype =torch .bfloat16 ,device =dev )
  scaled =cfg ["kv_scale"]!=1.0 
  score =cfg ["sm_scale"]*cfg ["qk_scale_factor"]*LOG2E 
  theta =float (cfg ["rope_theta"]or 1.0 )
  npw =params .get ("npw",2 )
  assert npw in (1 ,2 ,4 )
  defs ={"HQ":hq ,"HKV":hkv ,"PS":page .bit_length ()-1 ,**_pgn (page ),"WINDOW":cfg ["window"],"ROPE":int (bool (cfg ["rope_theta"])),"SCALED":int (scaled ),"STAGES":params ["stages"],"NSPLIT":nsplit ,"PF":params ["pf"],"CLUSTER":0 ,"PDLT":pdl }
  defs .update ({"V5":1 ,"VMINB":params .get ("minb",2 ),"SK":params .get ("sk",2 ),"NPW":npw ,"PREG":params .get ("preg",24 ),"CREG":params .get ("creg",104 ),"V5E2I":params .get ("e2i",0 ),"NV":params .get ("nv",3 ),"V5PVH":params .get ("pvh",1 ),"V5LAZY":params .get ("lazy",0 ),"V5UNI":params .get ("uni",0 ),"V5SPEC":params .get ("spec",0 ),"V5L2":params .get ("l2",0 ),"V5NOMAX":params .get ("nomax",0 ),"V5NMT":params .get ("nmt",32768 ),"V5CAT":params .get ("cat","1e30f"),"V5RCALL":params .get ("rcall",0 ),"V5RAMP":params .get ("ramp",0 ),"V5MINI":params .get ("mini",0 ),"V5MPRE":params .get ("mpre",1 ),"V5HEAD":params .get ("head1",0 ),"V5EXPI":params .get ("expi",1 ),"V5KF":int (bool (params .get ("vkf",CP78_V5KF_DEF ))),"V5VCF":int (bool (params .get ("vcf",CP78_V5VCF_DEF and not (cfg ["window"]and batch *kb ==1 ))))})
  defs ["V5OKR"]=int (bool (params .get ("okr",0 )and params .get ("mini",0 )and not params .get ("uni",0 )))
  hd1 =bool (params .get ("head1",0 ))
  defs ["V5QE"]=0 
  defs ["V5SQ"]=int (bool (params .get ("sq5",0 )))
  defs ["V5TRIM"]=int (bool (params .get ("trim",0 )and params .get ("nomax",0 )==7 ))
  defs ["V5UNR"]=int (params .get ("unr",0 ))&7 if defs ["V5TRIM"]and defs ["SK"]==defs ["NV"]else 0 
  lz =(CP78_LZ_DEF if cfg ["window"]else CP78_LZF_DEF )and batch *kb ==1 
  defs ["V5LZ"]=int (bool (params .get ("lz",lz )))
  ordv =int (params .get ("ord",0 ))
  if params .get ("ramp")or defs ["V5SQ"]or not 2 <=batch <=32 or 16 *(defs ["SK"]+defs ["NV"])>240 :
    ordv =0 
  defs ["V5ORD"]=ordv 
  hord =CP78_HORD_DEF if not cfg ["window"]else 0 
  defs ["V5HORD"]=int (params .get ("hord",hord ))if hd1 and not params .get ("ramp")and not ordv else 0 
  defs ["V5PW"]=int (bool (CP78_V5PW ))
  k =_cp78_cuda_kernel (defs ,"attn_verify5")
  smem =_cp78_v5_smem (defs ["SK"],defs ["NV"],defs ["V5MINI"])
  args =(_aptr (qkv ),_aptr (data ["k_cache"]),_aptr (data ["v_cache"]),_aptr (data ["page_table"]),_aptr (data ["seq_lens"]),_aptr (data ["cache_loc"]),_aptr (data ["k_scale"]),_aptr (data ["v_scale"]),_aptr (part_o ),_aptr (part_m ),_aptr (part_l ),np .int32 (qkv .stride (0 )),np .int32 (data ["page_table"].stride (0 )),np .float32 (score ),np .float32 (theta ),_aptr (out ))
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    h1 =2 if params .get ("head1",0 )else 1 
    grid =(batch ,nsplit ,kb *h1 )if params .get ("ramp")else (nsplit ,batch ,kb *h1 )
    if defs .get ("V5HORD")==1 :
      grid =(2 *nsplit ,batch ,kb )
    k (grid ,((256 //h1 )+32 *npw ,),args ,shared_mem =smem )
  rb ,cw ,csc =params .get ("crb",1 ),params .get ("cw",2 ),params .get ("csc",32 )
  if "crb"not in params :
    rb ,cw ,csc =(8 ,4 ,8 )if nsplit <=8 else (4 ,4 ,16 )if nsplit <=16 else (2 ,4 ,64 )if nsplit <=64 else (1 ,8 ,min (nsp ,512 ))
    if 8 <nsplit <=16 and params .get ("cw26",CP78_CW26_DEF )and (CP78_SV_CRB8 or not cfg ["window"]):
      rb =8 
    if CP78_FV_CRB2 and 64 <nsplit <=128 :
      rb =2 
  _cp78_combine [(batch *kb *m //rb ,)](part_o ,part_m ,part_l ,qkv ,out ,data ["v_scale"],qkv .stride (0 ),RMS_EPS ,NSPLIT =nsplit ,NSP =nsp ,RB =rb ,SC =min (nsp ,csc ),L =length ,HQ =hq ,HKV =hkv ,SCALED =scaled ,num_warps =cw ,PDL =pdl ,FOLD =int (params .get ("fold",CP78_FOLD_DEF )),OET =int (bool (CP78_OET )),launch_pdl =bool (pdl ))
  return out 
_CP78_PARENT_PARAMS =_attn_verify_params 
_CP78_PARENT_RUN =_attn_run_verify 
def _attn_verify_params (cfg ,data ):
  if CP78_ON and data is not None :
    return dict (_cp78_verify_params (cfg ,data ),cp78 =1 )
  return _CP78_PARENT_PARAMS (cfg ,data )
def _attn_run_verify (data ,params ):
  if params .get ("cp78"):
    return _cp78_run_verify (data ,params )
  return _CP78_PARENT_RUN (data ,params )
CP78_OET =1 
ORS8_MAX_TOKENS =8 
CP78_SC4 =True 
_CP78_SC4_PARENT =_cp78_verify_params 
def _cp78_verify_params (cfg ,data ):
  p =_CP78_SC4_PARENT (cfg ,data )
  ns =max (1 ,min (p ["nsplit"],_cdiv (_n_max (cfg ,data )+8 ,64 )))
  if CP78_SC4 and cfg ["window"]and 16 <ns <=64 and "crb"not in p :
    p =dict (p ,crb =4 ,cw =4 ,csc =64 )
  return p 
_CP78D_SRC =(
'#ifndef DL2\n#define DL2 1\n#endif\n' +
_SHARED_SRC_000 +
r'''extern "C" __global__ void CLDIMS __launch_bounds__(NT) attn_decode(
    const u16* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int* __restrict__ counter, u16* __restrict__ out,
    int qkv_stride, int pt_stride, float score_c, float theta)
{
    extern __shared__ __align__(128) u8 smem[];
    __shared__ int s_last;
#if PDLT
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // let the combine grid get scheduled now
#endif
#if CLUSTER && PUSH
    // inbox for this CTA's heads, filled by every CTA of the cluster. Its mbarrier expects the remote rows' bytes
    // ((NSPLIT - 1) sources x 16 / NSPLIT heads x 264 B, each o[64] + m + l, by st.async) and one arrival from each
     
     
    __shared__ __align__(16) float s_inbox[16 * IBS];
    __shared__ __align__(8) unsigned long long s_mbar;
    if (threadIdx.x == 0) {
        const u32 mb = smem_u32(&s_mbar);
        // VMG: 16 threads (4 dims each) store each own head's row, not 8
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mb), "r"(1 + (VMG ? 16 : 8) * HPCD) : "memory");
        asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
                     :: "r"(mb), "r"((DCS - 1) * HPCD * 264) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
#if DORD
#if CLUSTER || FUSED
#error "DORD is written for the plain split grid with the separate combine"
#endif
    int seq;
    const int s = blockIdx.x, b = d_order_b(seq_lens, (int)blockIdx.y, (int)gridDim.y, &seq);
#else
    const int s = blockIdx.x, b = blockIdx.y;
#endif
#if DKH1
#if !(CLUSTER && PUSH && DSW) || DHCL
#error "DKH1 is the swap-AB cluster push path with one cluster per request"
#endif
    // grid z = KV heads: kp = the pair, hsel = the head within it; local head index 0 is KV head hsel
    const int kp = blockIdx.z >> 1, hsel = blockIdx.z & 1;
#define HG(h) (hsel)
#else
    const int kp = blockIdx.z;
#define HG(h) (h)
#endif
    const int qh0 = kp * 16 + (NHK == 1 ? 8 * HG(0) : 0);  // global query head of local head 0
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
#if !DORD
    const int seq = __ldg(seq_lens + b);
#endif
    const long long tok = (long long)b;  // q_len 1
    const u16* qrow = qkv + tok * qkv_stride;
#if DCLE
     
     
    const long long loc_e = cache_loc[tok];
#endif
#if DPWE && ROPE
    const float inv_e = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);   
#endif

     
    uint4 qraw[4];
#if !DSW
    const int qh = g + 8 * (t >> 1), qd0 = 32 * (t & 1);
#endif
#if CLUSTER
    constexpr int HPC = HPCD;                               
    constexpr int GPW = (HPC + NWARPS - 1) / NWARPS;
    const int rk = s & (DCS - 1);                           
    const bool fin = rk * HPC < HCL;
    u32 gq[GPW];
#endif

    const int hi = seq + 1;
    int lo = 0;
#if WINDOW > 0
    lo = max(seq - (WINDOW - 1), 0);
#endif
    const int nblk = (hi - lo + BLK - 1) / BLK;
    const int bper = (nblk + NSPLIT - 1) / NSPLIT;
    const int b0 = s * bper;
    const int b1 = min(b0 + bper, nblk);
    const int c0 = lo + b0 * BLK;
    const int c1 = min(lo + b1 * BLK, hi);
    const int* ptb = pt + (long long)b * pt_stride;
#if SCALED
    score_c *= __ldg(ksc);
#endif
    const int nw = (b1 - b0 - warp > 0) ? (b1 - b0 - warp + NWARPS - 1) / NWARPS : 0;
    // the warp whose last block holds position seq writes the step's key/value and patches its ring
    const bool owner = (c1 > seq) && (seq >= c0) && (nw > 0) && (b0 + warp + (nw - 1) * NWARPS == nblk - 1);
    const int ne = lane >> 4, nd0 = 4 * (lane & 15);
    uint2 kraw = make_uint2(0u, 0u), vraw = make_uint2(0u, 0u);

    u8* ring = smem + warp * (STAGES * STAGE_BYTES);
    const u32 ring_s = smem_u32(ring);
    const u8* kbase = kc + kp * 128;
    const u8* vbase = vc + kp * 128;

    auto load_idx = [&](int i) -> int {
        const int p = lo + (b0 + warp + i * NWARPS) * BLK + lane;
        return (i < nw && p < c1) ? row_of(ptb, p) : 0;
    };
#if DL2
     
    const unsigned long long kvpol = pol_evict_first();
#endif
    // part: 1 = the block's K rows, 2 = its V rows, 3 = both (interleaved per key)
    auto issue = [&](int i, int idx, int part) {
        const u32 kst = ring_s + (i % STAGES) * STAGE_BYTES;
        const u32 vst = kst + BLK * 128;
#if DKH1
        // only KV head hsel's 64 bytes of each row: logical chunks 4 hsel .. 4 hsel + 3, at their usual swizzled
        // places in the 128-byte ring row (the other half of the row is never read)
        const int q = 4 * hsel + (lane & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = (lane >> 2) + 8 * j;
#else
        const int q = lane & 7;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = (lane >> 3) + 4 * j;
#endif
            const long long row = __shfl_sync(0xffffffffu, idx, key);
#if DL2
            if (part & 1) cp16h(kst + key * 128 + ((q ^ KSW(key)) << 4), kbase + row * ROWB + q * 16, kvpol);
            if (part & 2) cp16h(vst + key * 128 + ((q ^ (key & 6)) << 4), vbase + row * ROWB + q * 16, kvpol);
#else
            if (part & 1) cp16(kst + key * 128 + ((q ^ KSW(key)) << 4), kbase + row * ROWB + q * 16);
            if (part & 2) cp16(vst + key * 128 + ((q ^ (key & 6)) << 4), vbase + row * ROWB + q * 16);
#endif
        }
    };
    // DKF (swap-AB): each block's K and V are separate cp.async groups, K first, so QK and the softmax run while
    // the block's V is still landing (a lone SM's gathers land in issue order: its second 8 KB ~0.4 us after the
    // first). Group order K0 V0 K1 V1 ..., so block i's K is complete at wait_group 2 STAGES - 1, its V at
    // 2 STAGES - 2.
#if DKF && !DSW
#error "DKF is the swap-AB decode path"
#endif
    auto issue_block = [&](int i, int idx, bool on) {
#if DKF
        if (on) issue(i, idx, 1);
        cp_commit();
        if (on) issue(i, idx, 2);
        cp_commit();
#else
        if (on) issue(i, idx, 3);
        cp_commit();
#endif
    };

    // ---- start the gathers before any math ----
    int idx_pro[STAGES - 1];
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) idx_pro[i] = load_idx(i);
    int idxq[PF];
#pragma unroll
    for (int d = 0; d < PF; ++d) idxq[d] = load_idx(STAGES - 1 + d);
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) issue_block(i, idx_pro[i], i < nw);

    // ---- RoPE table: lane l holds pair l's cos/sin at position seq ----
#if ROPE
    float rc, rsn;
    {
#if DPWE
        const float inv = inv_e;
#else
        const float inv = 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
#endif
        sincosf((float)seq * inv, &rsn, &rc);
    }
#endif

    // PDL (layer): the gathers above read only the cache, page table and lengths, and cache_loc (DCLE) is a call
     
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if DSW
#pragma unroll
    for (int h = 0; h < NHK; ++h) {
        const uint4* src = reinterpret_cast<const uint4*>(qrow + (kp * 16 + 8 * HG(h) + g) * 64 + 16 * t);
        qraw[2 * h] = src[0];
        qraw[2 * h + 1] = src[1];
    }
#else
    {
        const uint4* src = reinterpret_cast<const uint4*>(qrow + (kp * 16 + qh) * 64 + qd0);
#pragma unroll
        for (int k = 0; k < 4; ++k) qraw[k] = src[k];
    }
#endif
#if CLUSTER
#pragma unroll
    for (int i = 0; i < GPW; ++i) {
        const int j = warp + i * NWARPS;
        gq[i] = (!DHCL && j < HPC && fin) ? *reinterpret_cast<const u32*>(qrow + (HQ + 2 * HKV) * 64 + (qh0 + rk * HPC + j) * 64 + 2 * lane) : 0u;
    }
#endif
    if (owner) {
        kraw = *reinterpret_cast<const uint2*>(qrow + (HQ + kp * 2 + ne) * 64 + nd0);
        vraw = *reinterpret_cast<const uint2*>(qrow + (HQ + HKV + kp * 2 + ne) * 64 + nd0);
    }
     
#if DSW
     
     
    // so qb[h][w] holds dims 16t + 4w .. 16t + 4w + 3 of head 8 h + g and every K fragment is one lds128.
    u32 qb[NHK][4];
#pragma unroll
    for (int h = 0; h < NHK; ++h) {
        float x[16];
        const u32 ws[8] = {qraw[2 * h].x, qraw[2 * h].y, qraw[2 * h].z, qraw[2 * h].w,
                           qraw[2 * h + 1].x, qraw[2 * h + 1].y, qraw[2 * h + 1].z, qraw[2 * h + 1].w};
#pragma unroll
        for (int u = 0; u < 8; ++u) { x[2 * u] = bf2f(ws[u] & 0xffff); x[2 * u + 1] = bf2f(ws[u] >> 16); }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k] *= r;
#if ROPE
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float cs = __shfl_sync(0xffffffffu, rc, 8 * t + k);
            const float sn = __shfl_sync(0xffffffffu, rsn, 8 * t + k);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
#pragma unroll
        for (int w = 0; w < 4; ++w) qb[h][w] = pack_e4(x[4 * w], x[4 * w + 1], x[4 * w + 2], x[4 * w + 3]);
    }
#else
    u32 qa[4][4];
    {
        float x[32];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32 ws[4] = {qraw[k].x, qraw[k].y, qraw[k].z, qraw[k].w};
#pragma unroll
            for (int u = 0; u < 4; ++u) { x[8 * k + 2 * u] = bf2f(ws[u] & 0xffff); x[8 * k + 2 * u + 1] = bf2f(ws[u] >> 16); }
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 32; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        const float r = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 32; ++k) x[k] *= r;
#if ROPE
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float cs = __shfl_sync(0xffffffffu, rc, qd0 / 2 + k);
            const float sn = __shfl_sync(0xffffffffu, rsn, qd0 / 2 + k);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
        const bool first = t < 2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const u32 lo4 = pack_e4(x[8 * c], x[8 * c + 1], x[8 * c + 2], x[8 * c + 3]);
            const u32 hi4 = pack_e4(x[8 * c + 4], x[8 * c + 5], x[8 * c + 6], x[8 * c + 7]);
            qa[c][0] = first ? lo4 : 0u;
            qa[c][1] = first ? 0u : lo4;
            qa[c][2] = first ? hi4 : 0u;
            qa[c][3] = first ? 0u : hi4;
        }
    }
#endif

    // ---- the step's own key and value (owner warp): norm, RoPE, E4M3, store ----
    u32 k8 = 0, v8 = 0;
    {
        float x[4] = {bf2f(kraw.x & 0xffff), bf2f(kraw.x >> 16), bf2f(kraw.y & 0xffff), bf2f(kraw.y >> 16)};
        float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float r = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 4; ++k) x[k] *= r;
#if ROPE
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float cs = __shfl_sync(0xffffffffu, rc, nd0 / 2 + k);
            const float sn = __shfl_sync(0xffffffffu, rsn, nd0 / 2 + k);
            const float ev = x[2 * k], od = x[2 * k + 1];
            x[2 * k] = ev * cs - od * sn;
            x[2 * k + 1] = ev * sn + od * cs;
        }
#endif
        float v[4] = {bf2f(vraw.x & 0xffff), bf2f(vraw.x >> 16), bf2f(vraw.y & 0xffff), bf2f(vraw.y >> 16)};
#if SCALED
        const float ks = __ldg(ksc), vs = __ldg(vsc);
#pragma unroll
        for (int k = 0; k < 4; ++k) { x[k] = x[k] / ks; v[k] = v[k] / vs; }
#endif
        k8 = pack_e4(x[0], x[1], x[2], x[3]);
        v8 = pack_e4(v[0], v[1], v[2], v[3]);
#if DKH1
        if (owner && ne == hsel) {   
#else
        if (owner) {
#endif
#if DCLE
            const long long loc = loc_e;
#else
            const long long loc = cache_loc[tok];
#endif
            *reinterpret_cast<u32*>(kc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = k8;
            *reinterpret_cast<u32*>(vc + loc * ROWB + (kp * 2 + ne) * 64 + nd0) = v8;
        }
    }

#define OSZ 1056
#if DSW
     
     
     
     
     
    float mm[NHK][2], ll[NHK][2];
    float acc[NHK][4][4];
#if BONL
    float lac[NHK][4];   
#endif
#pragma unroll
    for (int h = 0; h < NHK; ++h) {
        mm[h][0] = mm[h][1] = NEG_INF; ll[h][0] = ll[h][1] = 0.f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) acc[h][mt][0] = acc[h][mt][1] = acc[h][mt][2] = acc[h][mt][3] = 0.f;
#if BONL
        lac[h][0] = lac[h][1] = lac[h][2] = lac[h][3] = 0.f;
#endif
    }
    for (int i = 0; i < nw; ++i) {
        const int ii = i + STAGES - 1;
        issue_block(ii, idxq[0], ii < nw);
#pragma unroll
        for (int d = 0; d < PF - 1; ++d) idxq[d] = idxq[d + 1];
        idxq[PF - 1] = load_idx(ii + PF);
#if DKF
        cp_wait<2 * STAGES - 1>();  // block i's K has landed
#else
        cp_wait<STAGES - 1>();
#endif
        __syncwarp();

        const u32 kst = ring_s + (i % STAGES) * STAGE_BYTES;
        const u32 vst = kst + BLK * 128;
        const int pos0 = lo + (b0 + warp + i * NWARPS) * BLK;
        const bool partial = pos0 + BLK > c1;
        const bool patch = owner && i == nw - 1;
        const int pks = seq - pos0, pq16 = 4 * ne + (nd0 >> 4), pwithin = nd0 & 15;
        if (patch) {
            // the stale cache row was copied before the step's row was stored: patch the ring
            sts32(kst + pks * 128 + ((pq16 ^ KSW(pks)) << 4) + pwithin, k8);
#if !DKF
            sts32(vst + pks * 128 + ((pq16 ^ (pks & 6)) << 4) + pwithin, v8);
#endif
            __syncwarp();
        }

        // S^T: st[h][mt] = keys 16 mt + g (c0, c1), + 8 (c2, c3) x heads 8 h + 2t (c0, c2), + 1 (c1, c3)
        float st[NHK][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int ka = 16 * mt + g, kb8 = ka + 8;
#pragma unroll
            for (int h = 0; h < NHK; ++h) {
                const uint4 kA = lds128(kst + ka * 128 + (((4 * HG(h) + t) ^ KSW(ka)) << 4));
                const uint4 kB = lds128(kst + kb8 * 128 + (((4 * HG(h) + t) ^ KSW(kb8)) << 4));
                st[h][mt][0] = st[h][mt][1] = st[h][mt][2] = st[h][mt][3] = 0.f;
                const u32 fa0[4] = {kA.x, kB.x, kA.y, kB.y};  // k-step 0: dims 16t + 0..7 of keys ka, kb8
                mma_fp8(st[h][mt], fa0, qb[h][0], qb[h][1]);
                const u32 fa1[4] = {kA.z, kB.z, kA.w, kB.w};  // k-step 1: dims 16t + 8..15
                mma_fp8(st[h][mt], fa1, qb[h][2], qb[h][3]);
            }
        }
        // V^T A fragments in FP16 (exact). Without DKF they are converted before the softmax: they don't depend on
        // the scores, so ptxas can interleave them with the QK -> max -> ex2 latency chain (009). With DKF the
         
        u32 vh[NHK][2][4][4];
        auto convert_v = [&]() {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ka = 16 * ks + 2 * t;  // keys ka, ka + 1, ka + 8, ka + 9 share the swizzle (ka & 6) = 2t
#pragma unroll
                for (int h = 0; h < NHK; ++h) {
                    const u32 off = (((4 * HG(h) + (g >> 1)) ^ (2 * t)) << 4) + ((g & 1) << 3);
                    const uint2 vA = lds64d(vst + ka * 128 + off);
                    const uint2 vB = lds64d(vst + (ka + 1) * 128 + off);
                    const uint2 vC = lds64d(vst + (ka + 8) * 128 + off);
                    const uint2 vD = lds64d(vst + (ka + 9) * 128 + off);
                    const u32 wa[2] = {vA.x, vA.y}, wb[2] = {vB.x, vB.y}, wc[2] = {vC.x, vC.y}, wd[2] = {vD.x, vD.y};
#pragma unroll
                    for (int w = 0; w < 2; ++w) {  // dims 8g + 4w .. + 3 -> m-tiles 2w (dims +0, +1), 2w + 1 (+2, +3)
                        const u32 ab01 = __byte_perm(wa[w], wb[w], 0x5140), ab23 = __byte_perm(wa[w], wb[w], 0x7362);
                        const u32 cd01 = __byte_perm(wc[w], wd[w], 0x5140), cd23 = __byte_perm(wc[w], wd[w], 0x7362);
                        vh[h][ks][2 * w][0] = e2h(ab01); vh[h][ks][2 * w][1] = e2h(ab01 >> 16);
                        vh[h][ks][2 * w][2] = e2h(cd01); vh[h][ks][2 * w][3] = e2h(cd01 >> 16);
                        vh[h][ks][2 * w + 1][0] = e2h(ab23); vh[h][ks][2 * w + 1][1] = e2h(ab23 >> 16);
                        vh[h][ks][2 * w + 1][2] = e2h(cd23); vh[h][ks][2 * w + 1][3] = e2h(cd23 >> 16);
                    }
                }
            }
        };
#if !DKF
        convert_v();
#elif DKF == 2
        cp_wait<2 * STAGES - 2>();  // block i's V has landed; converted here, so it still overlaps the softmax
        __syncwarp();
        if (patch) {
            sts32(vst + pks * 128 + ((pq16 ^ (pks & 6)) << 4) + pwithin, v8);
            __syncwarp();
        }
        convert_v();
#endif
        float mx[NHK][2];
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
            mx[h][0] = mx[h][1] = NEG_INF;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float a = BSCF ? st[h][mt][c] : st[h][mt][c] * score_c;
                    if (partial && pos0 + 16 * mt + g + 8 * (c >> 1) >= c1) a = NEG_INF;
                    st[h][mt][c] = a;
                    mx[h][c & 1] = fmaxf(mx[h][c & 1], a);
                }
            }
        }
        float al[NHK][2], mu[NHK][2];
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float x = mx[h][e];
                x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 4));
                x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 8));
                x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));
                if (BSCF) x *= score_c;
#if BLZY
                 
                const bool up = x > mm[h][e] + BLZY_T;
                const float mn = up ? x : mm[h][e];
                mu[h][e] = (mn == NEG_INF) ? 0.f : mn;
                al[h][e] = up ? ex2(mm[h][e] - mn) : 1.0f;
#else
                const float mn = fmaxf(mm[h][e], x);
                mu[h][e] = (mn == NEG_INF) ? 0.f : mn;
                al[h][e] = ex2(mm[h][e] - mu[h][e]);
#endif
                mm[h][e] = mn;
            }
        }
        float ps[NHK][2];
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
            ps[h][0] = ps[h][1] = 0.f;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    st[h][mt][c] = ex2(BSCF ? fmaf(st[h][mt][c], score_c, -mu[h][c & 1]) : st[h][mt][c] - mu[h][c & 1]);
                    if (!BONL) ps[h][c & 1] += st[h][mt][c];
                }
            }
        }
#if !BONL
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
            ll[h][0] = ll[h][0] * al[h][0] + ps[h][0];
            ll[h][1] = ll[h][1] * al[h][1] + ps[h][1];
        }
#endif
        if (!DTRIM || i > 0) {   
            bool resc = false;
#pragma unroll
            for (int h = 0; h < NHK; ++h) resc |= (al[h][0] != 1.0f) | (al[h][1] != 1.0f);
            if (__any_sync(0xffffffffu, resc)) {
#pragma unroll
                for (int h = 0; h < NHK; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        acc[h][mt][0] *= al[h][0]; acc[h][mt][1] *= al[h][1];
                        acc[h][mt][2] *= al[h][0]; acc[h][mt][3] *= al[h][1];
                    }
#if BONL
                    lac[h][0] *= al[h][0]; lac[h][1] *= al[h][1];
#endif
                }
            }
        }
#if DKF == 1
        cp_wait<2 * STAGES - 2>();  // block i's V has landed
        __syncwarp();
        if (patch) {
            sts32(vst + pks * 128 + ((pq16 ^ (pks & 6)) << 4) + pwithin, v8);
            __syncwarp();
        }
        convert_v();
#endif
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const u32 pb0 = movt(pack_h2(st[h][ks][0], st[h][ks][1]));  // P[head g][keys 16ks + 2t, +1]
                const u32 pb1 = movt(pack_h2(st[h][ks][2], st[h][ks][3]));  // P[head g][keys 16ks + 8 + 2t, +1]
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    mma_f16(acc[h][mt], vh[h][ks][mt][0], vh[h][ks][mt][1], vh[h][ks][mt][2], vh[h][ks][mt][3], pb0, pb1);
#if BONL
                mma_f16(lac[h], ONE_H2, 0u, ONE_H2, 0u, pb0, pb1);
#endif
            }
        }
        __syncwarp();
    }
    cp_wait<0>();

    // ---- merge the warps: lane (g, t) holds heads 8 h + 2t + e, dims 8g .. 8g + 7 ----
#pragma unroll
    for (int h = 0; h < NHK; ++h) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#if BONL
            ll[h][e] = lac[h][e];
#else
            float x = ll[h][e];
            x += __shfl_xor_sync(0xffffffffu, x, 4);
            x += __shfl_xor_sync(0xffffffffu, x, 8);
            x += __shfl_xor_sync(0xffffffffu, x, 16);
            ll[h][e] = x;
#endif
        }
    }
    __syncwarp();
    {
#if VMG
        float* os = reinterpret_cast<float*>(ring);            
        float* ms = os + OSZ;                                  // [16]
        float* ls = ms + 16;                                   // [16]
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
            const int P = 4 * h + t;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
                *reinterpret_cast<float4*>(os + 4 * VCH(P, 4 * g + mt)) =
                    make_float4(acc[h][mt][0], acc[h][mt][1], acc[h][mt][2], acc[h][mt][3]);
            if (g == 0) {
#if DTRIM   
                *reinterpret_cast<float4*>(ms + 4 * P) = make_float4(mm[h][0], mm[h][1], ll[h][0], ll[h][1]);
#else
                *reinterpret_cast<float2*>(ms + 2 * P) = make_float2(mm[h][0], mm[h][1]);
                *reinterpret_cast<float2*>(ls + 2 * P) = make_float2(ll[h][0], ll[h][1]);
#endif
            }
        }
#else
        float* os = reinterpret_cast<float*>(ring);           // [32 segments][33]
        float* ms = os + OSZ;                                  // [16]
        float* ls = ms + 16;                                   // [16]
#pragma unroll
        for (int h = 0; h < NHK; ++h) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int hh = 8 * h + 2 * t + e;  // local head (DKH1: 0..7)
                const int sb = (2 * hh + (g >> 2)) * 33 + 8 * (g & 3);
#pragma unroll
                for (int j = 0; j < 8; ++j) os[sb + j] = acc[h][j >> 1][2 * (j & 1) + e];
                if (g == 0) { ms[hh] = mm[h][e]; ls[hh] = ll[h][e]; }
            }
        }
#endif
    }
#else
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }

    for (int i = 0; i < nw; ++i) {
        const int ii = i + STAGES - 1;
        issue_block(ii, idxq[0], ii < nw);
#pragma unroll
        for (int d = 0; d < PF - 1; ++d) idxq[d] = idxq[d + 1];
        idxq[PF - 1] = load_idx(ii + PF);
        cp_wait<STAGES - 1>();
        __syncwarp();

        const u32 kst = ring_s + (i % STAGES) * STAGE_BYTES;
        const u32 vst = kst + BLK * 128;
        const int pos0 = lo + (b0 + warp + i * NWARPS) * BLK;
        const bool partial = pos0 + BLK > c1;
        if (owner && i == nw - 1) {
            // the stale cache row was copied before the step's row was stored: patch the ring
            const int ks = seq - pos0;
            const int q16 = 4 * ne + (nd0 >> 4), within = nd0 & 15;
            sts32(kst + ks * 128 + ((q16 ^ (ks & 1)) << 4) + within, k8);
            sts32(vst + ks * 128 + ((q16 ^ (ks & 6)) << 4) + within, v8);
            __syncwarp();
        }

        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = 8 * j + g;
            const uint4 k0 = lds128(kst + key * 128 + (((2 * t) ^ (g & 1)) << 4));
            const uint4 k1 = lds128(kst + key * 128 + (((2 * t + 1) ^ (g & 1)) << 4));
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            mma_fp8(sc[j], qa[0], k0.x, k0.y);
            mma_fp8(sc[j], qa[1], k0.z, k0.w);
            mma_fp8(sc[j], qa[2], k1.x, k1.y);
            mma_fp8(sc[j], qa[3], k1.z, k1.w);
        }
        float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float a = sc[j][e] * score_c, c = sc[j][2 + e] * score_c;
                if (partial && pos0 + 8 * j + 2 * t + e >= c1) { a = NEG_INF; c = NEG_INF; }
                sc[j][e] = a; sc[j][2 + e] = c;
                mx0 = fmaxf(mx0, a); mx1 = fmaxf(mx1, c);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float mu0 = (mn0 == NEG_INF) ? 0.f : mn0, mu1 = (mn1 == NEG_INF) ? 0.f : mn1;
        const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
        m0 = mn0; m1 = mn1;
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sc[j][e] = ex2(sc[j][e] - mu0); ps0 += sc[j][e];
                sc[j][2 + e] = ex2(sc[j][2 + e] - mu1); ps1 += sc[j][2 + e];
            }
        }
        l0 = l0 * al0 + ps0;
        l1 = l1 * al1 + ps1;
        const float alo = (t < 2) ? al0 : al1;
        if (__any_sync(0xffffffffu, alo != 1.0f)) {
#pragma unroll
            for (int i2 = 0; i2 < 16; ++i2) {
                acc[i2][0] *= al0; acc[i2][1] *= al0; acc[i2][2] *= al1; acc[i2][3] *= al1;
            }
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const u32 a0 = pack_h2(sc[2 * s2][0], sc[2 * s2][1]);
            const u32 a1 = pack_h2(sc[2 * s2][2], sc[2 * s2][3]);
            const u32 a2 = pack_h2(sc[2 * s2 + 1][0], sc[2 * s2 + 1][1]);
            const u32 a3 = pack_h2(sc[2 * s2 + 1][2], sc[2 * s2 + 1][3]);
            const int ka = 16 * s2 + 2 * t;
            const u32 off = ((g ^ (2 * t)) << 4);
            const uint4 vA = lds128(vst + ka * 128 + off);
            const uint4 vB = lds128(vst + (ka + 1) * 128 + off);
            const uint4 vC = lds128(vst + (ka + 8) * 128 + off);
            const uint4 vD = lds128(vst + (ka + 9) * 128 + off);
            const u32 wa[4] = {vA.x, vA.y, vA.z, vA.w}, wb[4] = {vB.x, vB.y, vB.z, vB.w};
            const u32 wc[4] = {vC.x, vC.y, vC.z, vC.w}, wd[4] = {vD.x, vD.y, vD.z, vD.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const u32 ab01 = __byte_perm(wa[w], wb[w], 0x5140), ab23 = __byte_perm(wa[w], wb[w], 0x7362);
                const u32 cd01 = __byte_perm(wc[w], wd[w], 0x5140), cd23 = __byte_perm(wc[w], wd[w], 0x7362);
                mma_f16(acc[4 * w + 0], a0, a1, a2, a3, e2h(ab01), e2h(cd01));
                mma_f16(acc[4 * w + 1], a0, a1, a2, a3, e2h(ab01 >> 16), e2h(cd01 >> 16));
                mma_f16(acc[4 * w + 2], a0, a1, a2, a3, e2h(ab23), e2h(cd23));
                mma_f16(acc[4 * w + 3], a0, a1, a2, a3, e2h(ab23 >> 16), e2h(cd23 >> 16));
            }
        }
        __syncwarp();
    }
    cp_wait<0>();

    // ---- merge the warps ----
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    __syncwarp();
    // Each lane's 32 floats (head qh, dims qd0 .. qd0 + 31) go to one 33-float segment, so the 32 lanes store to
    // 32 different banks (an unpadded [16][64] tile put every lane on bank 0: 32-way conflicts on 32 stores).
    float* os = reinterpret_cast<float*>(ring);           // [32 segments][33]
    float* ms = os + OSZ;                                  // [16]
    float* ls = ms + 16;                                   // [16]
    {
        const bool lo2 = t < 2;  // a select, not acc[i][runtime index]: keeps acc out of local memory
        const int sg0 = (2 * qh + (qd0 >> 5)) * 33;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            os[sg0 + i] = lo2 ? acc[i][0] : acc[i][2];
            os[sg0 + 16 + i] = lo2 ? acc[i][1] : acc[i][3];
        }
        if (t == 0) { ms[g] = m0; ls[g] = l0; }
        if (t == 2) { ms[g + 8] = m1; ls[g + 8] = l1; }
    }
#endif
    __syncthreads();
    const long long pbase = (long long)(b * KP + kp) * NSPLIT;
    const long long base = (pbase + s) * 16;
#if CLUSTER && PUSH
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every CTA's inbox mbarrier is initialized
#endif
#if VMG
    // one thread per (head pair, 4 dims): two LDS.128 per warp give dims d0 .. d0 + 3 of heads h and h + 1
    for (int e = tid; e < 8 * HCL; e += NT) {
        const int P = e >> 4, h = 2 * P, d0 = 4 * (e & 15);
        const int ca = 4 * VCH(P, 2 * (e & 15)), cb = 4 * VCH(P, 2 * (e & 15) + 1);
#if DTRIM
        float4 mw[NWARPS];   
#else
        float2 mw[NWARPS];
#endif
        float M0 = NEG_INF, M1 = NEG_INF;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
#if DTRIM
            mw[w] = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES)) + OSZ + 2 * h);
#else
            mw[w] = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES)) + OSZ + h);
#endif
            M0 = fmaxf(M0, mw[w].x);
            M1 = fmaxf(M1, mw[w].y);
        }
        float o[8], L0 = 0.f, L1 = 0.f;  // o[0..3]: head h, o[4..7]: head h + 1
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = 0.f;
        if (M0 != NEG_INF) {  // a warp with blocks has a finite max for every head of its KV head
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const float* osw = reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES));
                const float w0 = ex2(mw[w].x - M0), w1 = ex2(mw[w].y - M1);
#if DTRIM
                const float2 lw = make_float2(mw[w].z, mw[w].w);
#else
                const float2 lw = *reinterpret_cast<const float2*>(osw + OSZ + 16 + h);
#endif
                L0 += w0 * lw.x; L1 += w1 * lw.y;
                const float4 xa = *reinterpret_cast<const float4*>(osw + ca);  // dims d0, d0 + 1
                const float4 xb = *reinterpret_cast<const float4*>(osw + cb);  // dims d0 + 2, d0 + 3
                o[0] += w0 * xa.x; o[4] += w1 * xa.y; o[1] += w0 * xa.z; o[5] += w1 * xa.w;
                o[2] += w0 * xb.x; o[6] += w1 * xb.y; o[3] += w0 * xb.z; o[7] += w1 * xb.w;
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int hd = h + u;
            const float Mh = u ? M1 : M0, Lh = u ? L1 : L0;
            const float a0 = o[4 * u], a1 = o[4 * u + 1], a2 = o[4 * u + 2], a3 = o[4 * u + 3];
#if CLUSTER && PUSH
            const u32 dst = (u32)(hd / HPC);
            const u32 la = smem_u32(s_inbox + (rk * HPC + hd % HPC) * IBS + d0);
            if (dst == (u32)rk) {  // own head: local stores, then this thread's arrival (16 per own head)
                st_local4(la, a0, a1, a2, a3);
                if (d0 == 0) st_local2(la + 256, Mh, Lh);
                mbar_arrive_cta(smem_u32(&s_mbar));
            } else {
                const u32 ra = dsm_map(la, dst);
                const u32 rm = dsm_map(smem_u32(&s_mbar), dst);
                st_async4(ra, a0, a1, a2, a3, rm);
                if (d0 == 0) st_async2(ra + 256, Mh, Lh, rm);
            }
#elif CLUSTER
            float* cO = reinterpret_cast<float*>(smem + 8192);  // warp 0's ring, past its tile and ms/ls
            *reinterpret_cast<float4*>(cO + hd * 64 + d0) = make_float4(a0, a1, a2, a3);
            if (d0 == 0) { cO[16 * 64 + hd] = Mh; cO[16 * 64 + 16 + hd] = Lh; }
#else
            *reinterpret_cast<float4*>(part_o + (base + hd) * 64 + d0) = make_float4(a0, a1, a2, a3);
            if (d0 == 0) { part_m[base + hd] = Mh; part_l[base + hd] = Lh; }
#endif
        }
    }
#else
    // one thread per (head, 8 dims): the head's max, weights and sum once (the per-element loop redid them for
    // each of the 1024 elements: 0.9-1.6 us of every decode CTA's critical path, probe cc-attn-002)
    for (int e = tid; e < 8 * HCL; e += NT) {
        const int h = e >> 3, d0 = (e & 7) * 8;
        const int so = (2 * h + (d0 >> 5)) * 33 + (d0 & 31);
        float mw[NWARPS], M = NEG_INF;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            mw[w] = reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES))[OSZ + h];
            M = fmaxf(M, mw[w]);
        }
        float o[8], Lt = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = 0.f;
        if (M != NEG_INF) {
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const float* osw = reinterpret_cast<const float*>(smem + w * (STAGES * STAGE_BYTES));
                const float wt = ex2(mw[w] - M);
                Lt += wt * osw[OSZ + 16 + h];
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] += wt * osw[so + j];
            }
        }
#if CLUSTER && PUSH
        {
             
            const u32 dst = (u32)(h / HPC);
            const u32 la = smem_u32(s_inbox + (rk * HPC + h % HPC) * IBS + d0);
            if (dst == (u32)rk) {  // own head: local stores, then this thread's arrival (8 per own head)
                st_local4(la, o[0], o[1], o[2], o[3]);
                st_local4(la + 16, o[4], o[5], o[6], o[7]);
                if (d0 == 0) st_local2(la + 256, M, Lt);
                mbar_arrive_cta(smem_u32(&s_mbar));
            } else {
                const u32 ra = dsm_map(la, dst);
                const u32 rm = dsm_map(smem_u32(&s_mbar), dst);
                st_async4(ra, o[0], o[1], o[2], o[3], rm);
                st_async4(ra + 16, o[4], o[5], o[6], o[7], rm);
                if (d0 == 0) st_async2(ra + 256, M, Lt, rm);
            }
        }
#elif CLUSTER
        float* cO = reinterpret_cast<float*>(smem + 8192);  // warp 0's ring, past its os/ms/ls
        *reinterpret_cast<float4*>(cO + h * 64 + d0) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(cO + h * 64 + d0 + 4) = make_float4(o[4], o[5], o[6], o[7]);
        if (d0 == 0) { cO[16 * 64 + h] = M; cO[16 * 64 + 16 + h] = Lt; }
#else
        float4* po = reinterpret_cast<float4*>(part_o + (base + h) * 64 + d0);
        po[0] = make_float4(o[0], o[1], o[2], o[3]);
        po[1] = make_float4(o[4], o[5], o[6], o[7]);
        if (d0 == 0) { part_m[base + h] = M; part_l[base + h] = Lt; }
#endif
    }
#endif  // VMG
#if CLUSTER && PUSH
    {
#if SCALED
        const float vs = __ldg(vsc);
#else
        const float vs = 1.0f;
#endif
        const float vsa = DTRIM ? 1.0f / vs : vs;   
        // only warps with a head to finish wait; the CTA stays resident (its inbox valid) until they are done,
        // and every push into it has landed by then, so no closing cluster barrier is needed
        if (warp < HPC && fin) {   
#if DHCL
            (void)vs;
            mbar_wait_cl0(smem_u32(&s_mbar));
            const long long cb = ((long long)(b * KP + kp) * (NSPLIT / DCS) + s / DCS) * 16;
#pragma unroll
            for (int i = 0; i < GPW; ++i) {
                const int j = warp + i * NWARPS;
                if (j < HPC) {
                    const int h = rk * HPC + j;
                    float M, Lt, o0, o1;
                    inbox_merge_part(s_inbox, j, lane, M, Lt, o0, o1);
                    reinterpret_cast<float2*>(part_o + (cb + h) * 64)[lane] = make_float2(o0, o1);
                    if (lane == 0) { part_m[cb + h] = M; part_l[cb + h] = Lt; }
                }
            }
#else
            float sg[GPW][2];
#pragma unroll
            for (int i = 0; i < GPW; ++i) {   
                sg[i][0] = 1.0f / (1.0f + __expf(-bf2f(gq[i] & 0xffff)));
                sg[i][1] = 1.0f / (1.0f + __expf(-bf2f(gq[i] >> 16)));
            }
            mbar_wait_cl0(smem_u32(&s_mbar));
#pragma unroll
            for (int i = 0; i < GPW; ++i) {
                const int j = warp + i * NWARPS;
                if (j < HPC) {
                    const int h = rk * HPC + j;
                    const u32 y = inbox_merge_row(s_inbox, j, lane, sg[i][0], sg[i][1], vsa);
                    *reinterpret_cast<u32*>(out + tok * (HQ * 64) + (qh0 + h) * 64 + 2 * lane) = y;
                }
            }
#endif
        }
    }
#elif CLUSTER
    cluster_sync_all();
    {
        const u32 cbase = smem_u32(smem + 8192);
#if SCALED
        const float vs = __ldg(vsc);
#else
        const float vs = 1.0f;
#endif
#pragma unroll
        for (int i = 0; i < GPW; ++i) {
            const int j = warp + i * NWARPS;
            if (j < HPC) {
                const int h = s * HPC + j;
                const u32 y = cluster_merge_row(cbase, 16 * 64 * 4, (16 * 64 + 16) * 4, h, lane, gq[i], vs);
                *reinterpret_cast<u32*>(out + tok * (HQ * 64) + (kp * 16 + h) * 64 + 2 * lane) = y;
            }
        }
    }
    cluster_sync_all();  // keep this CTA's tile alive until every CTA of the cluster has read it
#endif
#if FUSED
    // ---- the last split of this (request, KV pair) to finish merges all splits ----
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int prev = atomicAdd(counter + b * KP + kp, 1);
        s_last = (prev == NSPLIT - 1);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // warp w handles heads w, w + NWARPS, ...; lane owns dims 2 lane, 2 lane + 1
    for (int h = warp; h < 16; h += NWARPS) {
        float M = NEG_INF;
        for (int sp = 0; sp < NSPLIT; ++sp) M = fmaxf(M, __ldcg(part_m + (pbase + sp) * 16 + h));
        float Lt = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll 4
        for (int sp = 0; sp < NSPLIT; ++sp) {
            const long long r = (pbase + sp) * 16 + h;
            const float wt = ex2(__ldcg(part_m + r) - M);
            Lt += wt * __ldcg(part_l + r);
            const float2 o = __ldcg(reinterpret_cast<const float2*>(part_o + r * 64) + lane);
            o0 += wt * o.x; o1 += wt * o.y;
        }
        float a0 = o0 / Lt, a1 = o1 / Lt;
#if SCALED
        a0 *= __ldg(vsc); a1 *= __ldg(vsc);
#endif
        float ss = a0 * a0 + a1 * a1;
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
        const float r = rsqrtf(ss / 64.0f + 1e-5f);
        const int col = (kp * 16 + h) * 64 + 2 * lane;
        const u32 gw = *reinterpret_cast<const u32*>(qrow + (HQ + 2 * HKV) * 64 + col);
        const float g0 = bf2f(gw & 0xffff), g1 = bf2f(gw >> 16);
        const float y0 = a0 * r / (1.0f + __expf(-g0)), y1 = a1 * r / (1.0f + __expf(-g1));
        *reinterpret_cast<u32*>(out + tok * (HQ * 64) + col) = (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
    }
    if (tid == 0) counter[b * KP + kp] = 0;
#endif
}
#undef HG

// ======================= verify blocks (q_len 8) =======================
__device__ __forceinline__ uint2 lds64(u32 addr) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
    return v;
}
__device__ __forceinline__ void sts64(u32 addr, uint2 v) {
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(addr), "r"(v.x), "r"(v.y));
}

'''
)
CP78D_ON =1 
CP78D_FLAGS ={"VM":1 ,"DTRIM":1 ,"BONL":1 ,"BSCF":0 ,"BLZY":0 ,"DCLE":1 ,"DPWE":1 ,"DORD":0 ,"DHCL":0 }
_CP78D_OVR =[None ]
_CP78D_MODS ={}
def _cp78d_kernel (defs ):
  defs =dict ({"FUSED":0 ,"NWARPS":4 ,"CLUSTER":0 ,"PUSH":0 ,"PDLT":0 ,"DSW":0 ,"DKH1":0 ,"DKF":0 },**defs )
  key =tuple (sorted (defs .items ()))
  k =_CP78D_MODS .get (key )
  if k is None :
    head ="".join (f"#define {n} {v}\n"for n ,v in defs .items ())
    opts =("-std=c++17","-arch=sm_90a")if defs ["CLUSTER"]else ("-std=c++17",)
    mod =cupy .RawModule (code =_pdl_src (head +_CP78D_SRC ),options =opts )
    k =_PDLKernel (mod .get_function ("attn_decode"))
    smem =max (defs ["NWARPS"]*defs ["STAGES"]*2 *32 *128 ,defs .get ("SMEMPAD",0 ))
    k .max_dynamic_shared_size_bytes =smem 
    if defs ["CLUSTER"]and defs ["NSPLIT"]>8 :
      cupy .cuda .driver .funcSetAttribute (k .kernel .ptr ,14 ,1 )
    _CP78D_MODS [key ]=k 
  return k 
_CP78D_ATTN_CUDA_KERNEL_PARENT =_attn_cuda_kernel 
def _attn_cuda_kernel (defs ,name ="attn_decode"):
  'P78D: attn_decode from the P78 source (the decode launch in _attn_run is the only attn_decode caller).'
  ovr =_CP78D_OVR [0 ]
  if name !="attn_decode"or not CP78D_ON or (ovr and ovr .get ("_p")):
    return _CP78D_ATTN_CUDA_KERNEL_PARENT (defs ,name )
  d =dict (defs )
  for n in ("PVBF","VH","DE2BS","WMERGE"):
    d .pop (n ,None )
  assert defs .get ("PVBF",0 )==0 and defs .get ("VH",0 )==0 and defs .get ("DE2BS",0 )==0 and defs .get ("WMERGE",1 )==1 
  d .update (CP78D_FLAGS )
  if not d .get ("DSW",0 ):
    for n in ("VM","DTRIM","BONL","BSCF","BLZY"):
      d [n ]=0 
  if ovr :
    d .update ({n :v for n ,v in ovr .items ()if not n .startswith ("_")})
  return _cp78d_kernel (d )
DA_CPDL =0 
DA_CW26 =8 
@triton .jit 
def _combine_gp (part_o ,part_m ,part_l ,qkv ,out ,v_scale_p ,qkv_stride ,eps ,NSPLIT :tl .constexpr ,NSP :tl .constexpr ,RB :tl .constexpr ,SC :tl .constexpr ,L :tl .constexpr ,HQ :tl .constexpr ,HKV :tl .constexpr ,SCALED :tl .constexpr ):
  pid =tl .program_id (0 )
  M :tl .constexpr =16 *L 
  KB :tl .constexpr =HKV //2 
  nrb :tl .constexpr =M //RB 
  rb =pid %nrb 
  bk =pid //nrb 
  b =bk //KB 
  kb =bk %KB 
  r =rb *RB +tl .arange (0 ,RB )
  d =tl .arange (0 ,64 )
  tok =(b *L +r %L ).to (tl .int64 )
  col =(kb *16 +r //L )[:,None ]*64 +d [None ,:]
  sg =tl .sigmoid (tl .load (qkv +tok [:,None ]*qkv_stride +(HQ +2 *HKV )*64 +col ).to (tl .float32 ))
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  _merge_rows (part_o ,part_m ,part_l ,qkv ,out ,v_scale_p ,qkv_stride ,eps ,b ,kb ,r ,sg ,NSPLIT ,NSP ,RB ,SC ,L ,HQ ,HKV ,SCALED )
def _attn_run (data ,params ):
  cfg =data ["config"]
  batch ,length =cfg ["batch"],cfg ["q_len"]
  hq ,hkv ,d =cfg ["num_q_heads"],cfg ["num_kv_heads"],cfg ["head_dim"]
  assert d ==64 and hkv %2 ==0 and hq ==8 *hkv 
  kb =hkv //2 
  m =16 *length 
  page =cfg ["page_size"]
  use_cuda =params .get ("cuda",0 )and length ==1 
  cluster =bool (use_cuda and params .get ("cluster",0 ))
  pdl =int (bool (use_cuda and params .get ("pdl",bool (cfg ["window"])or batch *kb ==1 )))
  if use_cuda :
    nsplit =max (1 ,min (params ["nsplit"],_cdiv (_n_max (cfg ,data )+1 ,32 )))
    if cluster :
      nsplit =1 <<(min (nsplit ,params .get ("cmax",8 )).bit_length ()-1 )
  else :
    nsplit =max (1 ,min (params ["nsplit"],_cdiv (_n_max (cfg ,data ),params ["bn"])))
  nsp =triton .next_power_of_2 (nsplit )
  qkv =data ["qkv"].view (batch *length ,-1 )
  dev =qkv .device 
  part_o =torch .empty ((batch *kb *nsplit *m ,64 ),dtype =torch .float32 ,device =dev )
  part_m =torch .empty ((batch *kb *nsplit *m ,),dtype =torch .float32 ,device =dev )
  part_l =torch .empty_like (part_m )
  out =torch .empty ((batch ,length ,hq *64 ),dtype =torch .bfloat16 ,device =dev )
  scaled =cfg ["kv_scale"]!=1.0 
  score =cfg ["sm_scale"]*cfg ["qk_scale_factor"]*LOG2E 
  theta =float (cfg ["rope_theta"]or 1.0 )
  if use_cuda :
    fused =params .get ("fused",1 )
    counter =_attn_counter (dev ,batch *kb )
    dsw =_attn_dsw (cfg ,batch ,kb )
    wmerge =ATTN_WMERGE_SLIDING if cfg ["window"]else (ATTN_WMERGE_FULL_DSW if dsw else ATTN_WMERGE_FULL )
    if not cfg ["window"]and ATTN_WMERGE_FULL_FORCE is not None :
      wmerge =int (ATTN_WMERGE_FULL_FORCE )
    pad =0 
    if not cfg ["window"]and dsw and not cluster :
      pad =_attn_smem_pad (nsplit *batch *kb ,dev )
    pv16 =ATTN_PV16_SLIDING if cfg ["window"]else ATTN_PV16_FULL 
    if ATTN_PV16_FORCE is not None :
      pv16 =ATTN_PV16_FORCE 
    defs ={"PDLT":pdl ,"FUSED":fused ,"CLUSTER":int (cluster ),"HQ":hq ,"HKV":hkv ,"PS":page .bit_length ()-1 ,**_pgn (page ),"WINDOW":cfg ["window"],"PVBF":0 if pv16 else 1 ,"PUSH":int (bool (cluster and wmerge and ATTN_PUSH )),"ROPE":int (bool (cfg ["rope_theta"])),"SCALED":int (scaled ),"STAGES":params ["stages"],"NWARPS":params ["warps"],"NSPLIT":nsplit ,"PF":params ["pf"],"WMERGE":wmerge ,"DSW":dsw ,"DE2BS":int (bool (dsw and ATTN_DSW_E2BS and not pv16 )),"VH":0 if dsw else (ATTN_VH_SLIDING if cfg ["window"]else ATTN_VH_FULL )}
    kh1 =int (bool (cluster and dsw and wmerge and params .get ("kh1",0 )))
    defs ["DKH1"]=kh1 
    bpw =_cdiv (_cdiv (_n_max (cfg ,data )+1 ,32 ),nsplit *params ["warps"])
    defs ["DKF"]=int (ATTN_DKF )if dsw and bpw <=ATTN_DKF_MAXB and batch *kb >=ATTN_DKF_MIN_PAIRS else 0 
    if pad :
      defs ["SMEMPAD"]=pad 
    k =_attn_cuda_kernel (defs )
    smem =max (params ["warps"]*params ["stages"]*2 *32 *128 ,pad )
    with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
      k ((nsplit ,batch ,hkv if kh1 else kb ),(32 *params ["warps"],),(_aptr (qkv ),_aptr (data ["k_cache"]),_aptr (data ["v_cache"]),_aptr (data ["page_table"]),_aptr (data ["seq_lens"]),_aptr (data ["cache_loc"]),_aptr (data ["k_scale"]),_aptr (data ["v_scale"]),_aptr (part_o ),_aptr (part_m ),_aptr (part_l ),_aptr (counter ),_aptr (out ),np .int32 (qkv .stride (0 )),np .int32 (data ["page_table"].stride (0 )),np .float32 (score ),np .float32 (theta )),shared_mem =smem )
  else :
    _attn_triton [(nsplit ,batch ,kb )](qkv ,data ["k_cache"],data ["v_cache"],data ["page_table"],data ["seq_lens"],data ["cache_loc"],data ["k_scale"],data ["v_scale"],part_o ,part_m ,part_l ,qkv .stride (0 ),data ["page_table"].stride (0 ),hkv *64 ,score ,theta ,RMS_EPS ,NSPLIT =nsplit ,L =length ,HQ =hq ,HKV =hkv ,PAGE =page ,WINDOW =cfg ["window"],ROPE =bool (cfg ["rope_theta"]),SCALED =scaled ,BLOCK_N =params ["bn"],NB =16 ,STAGES =params ["stages"],num_warps =params ["warps"])
  if use_cuda and (fused or cluster ):
    return out 
  ovr =_CP78D_OVR [0 ]or {}
  cpdl =int (ovr .get ("_cpdl",DA_CPDL ))if use_cuda and not pdl and not cfg ["window"]else 0 
  rb ,cw ,csc =params .get ("crb",1 ),params .get ("cw",2 ),params .get ("csc",32 )
  if nsplit >64 and "crb"not in params :
    rb ,cw ,csc =1 ,8 ,256 
  elif nsplit <=16 and cfg ["window"]and "crb"not in params :
    rb ,cw ,csc =4 ,4 ,32 
  elif nsplit <=int (ovr .get ("_cw26",DA_CW26 ))and not cfg ["window"]and "crb"not in params :
    rb ,cw ,csc =(4 ,1 ,32 )if nsplit <=8 else (2 ,1 ,32 )
  if cpdl ==2 :
    assert not pdl 
    _combine_gp [(batch *kb *m //rb ,)](part_o ,part_m ,part_l ,qkv ,out ,data ["v_scale"],qkv .stride (0 ),RMS_EPS ,NSPLIT =nsplit ,NSP =nsp ,RB =rb ,SC =min (nsp ,csc ),L =length ,HQ =hq ,HKV =hkv ,SCALED =scaled ,num_warps =cw ,launch_pdl =True )
    return out 
  _combine [(batch *kb *m //rb ,)](part_o ,part_m ,part_l ,qkv ,out ,data ["v_scale"],qkv .stride (0 ),RMS_EPS ,NSPLIT =nsplit ,NSP =nsp ,RB =rb ,SC =min (nsp ,csc ),L =length ,HQ =hq ,HKV =hkv ,SCALED =scaled ,num_warps =cw ,PDL =int (bool (pdl or cpdl )),launch_pdl =bool (pdl or cpdl ))
  return out 
MOE_TWOE ,MOE_TWOE2 ,MOE_TWOET ,MOE_TWOEH =1 <<27 ,1 <<21 ,1 <<17 ,1 <<15 
MOE_V2E_ALL =MOE_TWOE |MOE_TWOE2 |MOE_TWOET |MOE_TWOEH 
_V2E_MODE =["p",MOE_V2E_ALL ]
_V2E_EDITS =[('    int hh = 0;           // cc-moe-007: 0 = whole item, 1 / 2 = row half 0 / 1 (two K-stages per slot)\n','    int hh = 0;           // cc-moe-007: 0 = whole item, 1 / 2 = row half 0 / 1 (two K-stages per slot)\n' '    // cc-layer-098 (MoE lane 039-v2e): with the sorted queue, gate/up (f & 2^27) and down (f & 2^21) map\n' '    // queue ids onto both ends of the whole-item region; gate/up with f & 2^17 keeps its last grid of\n' '    // items (half a grid with f & 2^15) in sorted order.\n' '    const bool two_e = dyn && srt && ((MODE == 1 && (p.fuse_final & 134217728)) || (MODE == 2 && (p.fuse_final & 2097152)));\n' '    const int nwhole = HALF ? hbase : totalq - ((MODE == 1 && (p.fuse_final & 131072))\n' '        ? min(totalq, (int)gridDim.x >> ((p.fuse_final >> 15) & 1)) : 0);\n',1 ),('      if (HALF && id >= hbase) { const int k = id - hbase; bid = hbase + (k >> 1); hh = 1 + (k & 1); }\n','      if (HALF && id >= hbase) { const int k = id - hbase; bid = hbase + (k >> 1); hh = 1 + (k & 1); }\n' '      else if (two_e && id < nwhole) bid = (id & 1) ? nwhole - 1 - (id >> 1) : (id >> 1);\n',1 ),('p1.fuse_final = (int)(fuse & (8192 | 262144 | 524288 | 1048576 | 8388608 | 16777216 | 268435456));\n','p1.fuse_final = (int)(fuse & (8192 | 32768 | 131072 | 262144 | 524288 | 1048576 | 2097152 | 8388608 | 16777216 | 134217728 | 268435456));\n',2 ),]
for _o ,_n ,_c in _V2E_EDITS :
  assert MOE_CUDA_SRC .count (_o )==_c ,(_o [:60 ],MOE_CUDA_SRC .count (_o ))
  MOE_CUDA_SRC =MOE_CUDA_SRC .replace (_o ,_n )
def _build ():
  return load_inline (name ="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16_v2e",cpp_sources =MOE_CPP_SRC ,cuda_sources =MOE_CUDA_SRC ,functions =["init_all","forward","route","experts","experts_pnf"],extra_cuda_cflags =["-O3","-std=c++20"],verbose =False ,)
_V2E_PARENT_PICK =_moe_layer_pick 
def _moe_layer_pick (tokens ,full_layer =False ):
  if tokens <=64 :
    return _V2E_PARENT_PICK (tokens ,full_layer )
  path ,bits =_V2E_MODE 
  sep =full_layer or path =="s"
  c1 ,c2 ,g1 ,g2 ,fuse =_V2E_PARENT_PICK (tokens ,sep )
  if sep and MU_VSEP_FULL :
    fuse |=bits 
  return c1 ,c2 ,g1 ,g2 ,fuse 
V13E_ON =1 
V13E_TRIG =0 
_V13E_SRC =_V13_SRC .replace ("#define PW {PW}\n","#define PW {PW}\n#define EW 1\n#define ETRIG {ETRIG}\n",1 )
assert _V13E_SRC .count ("            int i0 = 0;\n#if PW\n")==1 
_V13E_SRC =_V13E_SRC .replace ("            int i0 = 0;\n#if PW\n","            int i0 = 0;\n#if PW == 0 && EW\n" "            asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");  // PDL launch: x is the finalize's output\n" "#endif\n#if PW\n",1 )
assert _V13E_SRC .count ("    __syncthreads();\n\n    float acc[TOKN / 2];\n    if (warp == 4 * KW) {\n")==1 
_V13E_SRC =_V13E_SRC .replace ("    __syncthreads();\n\n    float acc[TOKN / 2];\n    if (warp == 4 * KW) {\n","    __syncthreads();\n#if ETRIG\n    asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n#endif\n\n" "    float acc[TOKN / 2];\n    if (warp == 4 * KW) {\n",1 )
_V13E_KERNELS ={}
def _v13e_kernel (tokn ,cs ,ns ,epi ,kw ,wave ,trig ):
  key =(tokn ,cs ,ns ,epi ,kw ,wave ,trig )
  k =_V13E_KERNELS .get (key )
  if k is None :
    src =_V13E_SRC .replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    for name ,val in zip (("TOKN","CS","NS","EPI","KW","WAVE","ETRIG"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    src =src .replace ("{PW}","0")
    mod =cupy .RawModule (code =src ,options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("v13")
    k .max_dynamic_shared_size_bytes =_v13_smem (tokn ,ns )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _V13E_KERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
_V13E_PARENT =_v13u 
def _v13u (x ,state ):
  if not (V13E_ON and PDL and _W1Z_EX and V13U_PW ==0 ):
    return _V13E_PARENT (x ,state )
  ent =state .get ("v13u")
  if ent is None or x .dtype !=torch .bfloat16 or x .dim ()!=2 or not x .is_contiguous ()or x .data_ptr ()%16 :
    return None 
  blk ,n ,k =ent 
  m =x .shape [0 ]
  p =V13U_P 
  if x .shape [1 ]!=k or not V13U_LO <=m <=V13U_HI :
    return None 
  tokn =(m +V13_R -1 )//V13_R *V13_R 
  kern =_v13e_kernel (tokn ,p ["cs"],p ["ns"],p ["epi"],p ["kw"],p ["wave"],V13E_TRIG )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tbuf ,ax =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  op ,zp =ctypes .c_uint64 (out .data_ptr ()),ctypes .c_uint64 (blk .data_ptr ())
  mm ,nn ,kk =ctypes .c_int32 (m ),ctypes .c_int32 (n ),ctypes .c_int32 (k )
  params =(ctypes .c_void_p *7 )(ax ,ctypes .addressof (op ),ctypes .addressof (mm ),ctypes .addressof (nn ),ctypes .addressof (kk ),ctypes .addressof (op ),ctypes .addressof (zp ))
  grid ,block ,smem =(n //64 )*p ["cs"],128 *p ["kw"]+32 ,_v13_smem (tokn ,p ["ns"])
  _w1z_launch (kern ,grid ,block ,smem ,params )
  del tbuf 
  return out 
_V13E_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_V13E_PARENT_PREPARE (weights )
  if V13E_ON and state .get ("v13u")is not None :
    p =V13U_P 
    _v13e_kernel (128 ,p ["cs"],p ["ns"],p ["epi"],p ["kw"],p ["wave"],V13E_TRIG )
  return state 
from triton .tools .tensor_descriptor import TensorDescriptor as _OPD_TD 
@triton .jit 
def _opd_gemm (x_desc ,w_desc ,w_ptr ,out_ptr ,M ,N :tl .constexpr ,K :tl .constexpr ,BM :tl .constexpr ,BN :tl .constexpr ,BK :tl .constexpr ,STAGES :tl .constexpr ,TRIG :tl .constexpr ,PF :tl .constexpr ,PFS :tl .constexpr ,SH :tl .constexpr ):
  pm =tl .program_id (0 )
  pn =tl .program_id (1 )
  m0 =pm *BM 
  if SH :
    m0 =tl .minimum (m0 ,M -BM )
  if PF :
    LPR :tl .constexpr =K //64 
    NL :tl .constexpr =BN *LPR //PFS 
    li =(pm %PFS )*NL +tl .arange (0 ,NL )
    pa =(w_ptr +(pn *BN +li //LPR ).to (tl .int64 )*K +(li %LPR )*64 ).to (tl .int64 )
    tl .inline_asm_elementwise ("prefetch.global.L2 [$1]; mov.u32 $0, 0;","=r,l",[pa ],dtype =tl .int32 ,is_pure =False ,pack =1 )
  if TRIG ==1 :
    _tec .gdc_launch_dependents ()
  _tec .gdc_wait ()
  acc =tl .zeros ((BM ,BN ),tl .float32 )
  for kk in tl .range (0 ,K ,BK ,num_stages =STAGES ):
    a =x_desc .load ([m0 ,kk ])
    b =w_desc .load ([pn *BN ,kk ])
    acc =tl .dot (a ,b .T ,acc )
  if TRIG ==2 :
    _tec .gdc_launch_dependents ()
  om =m0 +tl .arange (0 ,BM )
  on =pn *BN +tl .arange (0 ,BN )
  tl .store (out_ptr +om [:,None ].to (tl .int64 )*N +on [None ,:],acc .to (tl .bfloat16 ),mask =((om >=pm *BM )&(om <M ))[:,None ])
OPD_SH =1 
OPD_ON =1 
OPD_CUB =((129, 160),) 
OPD_LO ,OPD_HI =65 ,256 
OPD_CFG ={128 :(128 ,64 ,128 ,4 ,8 ),256 :(64 ,128 ,64 ,4 ,4 )}
OPD_TRIG ={128 :2 ,256 :2 }
OPD_PF ={128 :1 ,256 :0 }
def _opd (x ,w ,m ,n ,k ):
  if (x .dtype !=torch .bfloat16 or w .dtype !=torch .bfloat16 or x .dim ()!=2 or not x .is_contiguous ()or not w .is_contiguous ()or x .data_ptr ()%16 or w .data_ptr ()%16 or k %64 ):
    return None 
  r =128 if m <=128 else 256 
  bm ,bn ,bk ,st ,nw =OPD_CFG [r ]
  if n %bn or k %bk :
    return None 
  trig ,pf =OPD_TRIG [r ],OPD_PF [r ]
  pfs =1 
  while pf ==2 and pfs *2 <=triton .cdiv (m ,bm )and (bn *k //64 )%(pfs *2 )==0 :
    pfs *=2 
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  xd =_OPD_TD .from_tensor (x ,[bm ,bk ])
  wd =_OPD_TD .from_tensor (w ,[bn ,bk ])
  _opd_gemm [(triton .cdiv (m ,bm ),n //bn )](xd ,wd ,w ,out ,m ,n ,k ,bm ,bn ,bk ,st ,trig ,int (pf >0 ),pfs ,int (OPD_SH and m >bm and m %bm !=0 ),num_warps =nw ,launch_pdl =True )
  return out 
_OPD_PARENT_LINEAR =_linear 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  if OPD_ON and PDL and name =="o"and OPD_LO <=x .shape [0 ]<=OPD_HI and not any (lo <=x .shape [0 ]<=hi for lo ,hi in OPD_CUB ):
    out =_opd (x ,w ,x .shape [0 ],w .shape [0 ],x .shape [1 ])
    if out is not None :
      return out 
  return _OPD_PARENT_LINEAR (x ,w ,name ,state ,cnt )
UPD_ON =1 
VG1_R =8 
V13_R =8 
UPD_CUB =((129, 160),) 
UPD_LO ,UPD_HI =129 ,256 
UPD_CFG =(128 ,128 ,64 ,6 ,8 )
UPD_TRIG =2 
def _upd (x ,w ,m ,n ,k ):
  if (x .dtype !=torch .bfloat16 or w .dtype !=torch .bfloat16 or x .dim ()!=2 or not x .is_contiguous ()or not w .is_contiguous ()or x .data_ptr ()%16 or w .data_ptr ()%16 ):
    return None 
  bm ,bn ,bk ,st ,nw =UPD_CFG 
  if n %bn or k %bk :
    return None 
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  xd =_OPD_TD .from_tensor (x ,[bm ,bk ])
  wd =_OPD_TD .from_tensor (w ,[bn ,bk ])
  _opd_gemm [(triton .cdiv (m ,bm ),n //bn )](xd ,wd ,w ,out ,m ,n ,k ,bm ,bn ,bk ,st ,UPD_TRIG ,0 ,1 ,int (OPD_SH and m >bm and m %bm !=0 ),num_warps =nw ,launch_pdl =True )
  return out 
_UPD_PARENT_LINEAR =_linear 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  if UPD_ON and PDL and name =="unpooler"and UPD_LO <=x .shape [0 ]<=UPD_HI and not any (lo <=x .shape [0 ]<=hi for lo ,hi in UPD_CUB ):
    out =_upd (x ,w ,x .shape [0 ],w .shape [0 ],x .shape [1 ])
    if out is not None :
      return out 
  return _UPD_PARENT_LINEAR (x ,w ,name ,state ,cnt )
BT16_MAX =64 
CLUSTER_BOUNDARY_MAX_TOKENS =64 
ORS_HI =64 
ATTN_SLC_MAX =64 
QV64_HI =64 
VG1 ["qkv_gate"]=[(33 ,64 ,VG1 ["qkv_gate"][0 ][2 ])]+VG1 ["qkv_gate"]
def _vg1_ok (p ,m ,n ,k ):
  nwg ,cs ,ns =p ["nwg"],p ["cs"],p ["ns"]
  tokn =(m +VG1_R -1 )//VG1_R *VG1_R 
  return (32 <m <=256 and nwg in (1 ,2 )and 2 <=cs <=8 and ns >=2 and n %(64 *nwg )==0 and k %64 ==0 and k //64 >=2 *cs and _vg1_smem (tokn ,ns ,nwg )<=227 *1024 )
_CL64_PARENT_LINEAR =_linear 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  m =x .shape [0 ]
  if name =="qkv_gate"and 32 <m <=QV64_HI :
    out =_vg1 (x ,w ,name ,m ,w .shape [0 ],x .shape [1 ])
    if out is not None :
      return out 
  return _CL64_PARENT_LINEAR (x ,w ,name ,state ,cnt )
_CL64_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_CL64_PARENT_PREPARE (weights )
  if state .get ("ors_w")is not None :
    n ,k =state ["dense"]["o"].shape 
    for tokn in range (40 ,ORS_HI +1 ,8 ):
      if _ors_ok (_ORS_CFG ,tokn ,n ,k ):
        _ors_kernel (tokn ,k ,_ORS_CFG ,1 if ORS_MODE ==3 else 0 )
  n ,k =state ["dense"]["qkv_gate"].shape 
  p =VG1 ["qkv_gate"][0 ][2 ]
  for tokn in (48 ,64 ):
    if _vg1_ok (p ,tokn ,n ,k ):
      _vg1_kernel (tokn ,p ["nwg"],p ["cs"],p ["ns"],p ["trig"])
  return state 
_E64_PX ="""#elif TOKN <= 64
            for (int e = ep; e < ep + n_st; ++e) {
                const int pe = epos_s[e], col = (pe & 0xFFFF) - i * 64 * KG * XP;
                const int c = col & 63, kt = col >> 6;
                const float ev = eval_s[e];
                for (int h = 0; h < 2; ++h) {
                    const int tok = lane + 32 * h;
                    if (tok < mt) {
                        const float xv = __uint_as_float(((u32)*reinterpret_cast<const u16*>(
                            xs + kt * TOKN * 128 + tok * 128 + (((c >> 3) ^ (tok & 7)) << 4) + (c & 7) * 2)) << 16);
                        exct[(pe >> 16) * TPX + tok] += __fmul_rn(xv, ev);
                    }
                }
            }
"""
_E64_W1Z =_E64_PX .replace ("i * 64 * KG * XP","i * 64 * KG")
_E64_TAIL_PX ="#else\n"+_EXFIX_OLD +"#endif\n"
_E64_TAIL_W1Z ="#else\n"+_EXFIX_W1Z [0 ]+"#endif\n"
assert _PXSRC .count (_E64_TAIL_PX )==1 and _W1ZSRC .count (_E64_TAIL_W1Z )==1 
_PXSRC =_PXSRC .replace (_E64_TAIL_PX ,_E64_PX +_E64_TAIL_PX )
_W1ZSRC =_W1ZSRC .replace (_E64_TAIL_W1Z ,_E64_W1Z +_E64_TAIL_W1Z )
_W1ZSRC_N =_normw_src (_W1ZSRC ,"const float* __restrict__ exc_val, int M, int N, int K,\n        const u16* __restrict__ xg")
W1Z64_HI =64 
W1Z ["unpooler"]=W1Z ["unpooler"]+[(33 ,W1Z64_HI ,next (p for lo ,hi ,p in W1Z ["unpooler"]if lo <=32 <=hi ))]
_CL64U_W1Z_OK =_w1z_ok 
def _w1z_ok (p ,m ,n ,k ,kg =W1Z_KG ,sb =0 ):
  if 32 <m <=W1Z64_HI :
    tokn =(m +7 )//8 *8 
    return (_CL64U_W1Z_OK (p ,32 ,n ,k ,kg ,sb )and _w1z_smem (tokn ,p ["cs"],p ["ns"],p ["ecap"],kg ,sb )<=(227 //p ["occ"])*1024 )
  return _CL64U_W1Z_OK (p ,m ,n ,k ,kg ,sb )
PXP64_CFG =dict (_PX_POOL ,nx =2 )
PXP64_LO ,PXP64_HI =33 ,40 
PX ["pooler"]=[r for r in PX ["pooler"]if r [1 ]<PXP64_LO ]+[(PXP64_LO ,PXP64_HI ,PXP64_CFG )]
def _px_ok (p ,m ,n ,k ):
  cs ,xp ,nx ,nw =p ["cs"],p ["xp"],p ["nx"],p ["nw"]
  tokn =(m +7 )//8 *8 
  return (1 <=m <=64 and cs in (2 ,4 ,8 )and xp in (1 ,2 ,4 ,8 )and nx in (1 ,2 ,3 ,4 )and 1 <=nw <=4 and p ["occ"]in (1 ,2 ,3 ,4 )and 1 <=p ["ecap"]<=1024 and p ["sb"]in (0 ,1 ,2 )and p ["pitch"]in (-1 ,0 ,4 )and n %64 ==0 and k %(128 *cs *xp )==0 and k //(128 *cs )>=max (nw ,xp *nx )and _px_smem (tokn ,p )<=(227 //p ["occ"])*1024 )
_CL64P_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_CL64P_PARENT_PREPARE (weights )
  g =state .get ("w1z",{}).get ("pooler")
  p =PXP64_CFG 
  if PX_ON and g is not None and (PX_MASK &_W1Z_BIT ["pooler"]):
    exc =g ["exc"].get (p ["cs"])
    if exc is not None and exc [1 ]<=p ["ecap"]:
      for tokn in range ((PXP64_LO +7 )//8 *8 ,PXP64_HI +1 ,8 ):
        if _px_ok (p ,tokn ,g ["n"],g ["k"]):
          _px_kernel (tokn ,p ,qpd =_qpd_for ("pooler",tokn ))
  return state 
ATTN_SLC_MAX =160 
ATTN_FULL_BCAP =336 
ATTN_FULL_BCAP_FAR =128 
ATTN_FULL_NSPLIT_MAX =128 
ATTN_FULL_WAVE =264 
_MXS_PARENT_PARAMS =_attn_params 
def _attn_params (cfg ,data ):
  "Full decode splits each request evenly, so a page table longer than ATTN_FULL_BCAP blocks per split leaves\n    the longest request's few CTAs streaming alone; split those so no CTA reads more than ATTN_FULL_BCAP_FAR,\n    rounded up to whole waves of ATTN_FULL_WAVE CTAs for even lengths."
  p =_MXS_PARENT_PARAMS (cfg ,data )
  if cfg ["q_len"]==1 and not cfg ["window"]and p .get ("cuda")and not p .get ("cluster"):
    blocks =_cdiv (_n_max (cfg ,data ),32 )
    if blocks >ATTN_FULL_BCAP *p ["nsplit"]:
      rows =cfg ["batch"]*(cfg ["num_kv_heads"]//2 )
      far =_cdiv (blocks ,ATTN_FULL_BCAP_FAR )
      if ATTN_FULL_WAVE :
        far =max (far ,_cdiv (rows *far ,ATTN_FULL_WAVE )*ATTN_FULL_WAVE //rows )
      p =dict (p ,nsplit =max (p ["nsplit"],min (ATTN_FULL_NSPLIT_MAX ,far )))
  return p 
QLP_ON =True 
QLP_MIN ,QLP_MAX =2 ,7 
QLP2_MAX =16 
QLP2_MIN_BATCH =8 
_QLP ={"ql":8 }
def _qlp_src (src ):
  def rep (t ,old ,new ):
    assert t .count (old )==1 ,old [:80 ]
    return t .replace (old ,new )
  src =rep (src ,"    const int hi = seq + 8;\n",'''#ifdef V5QL
    const int hi = seq + V5QL;
#else
    const int hi = seq + 8;
#endif
''')
  kv4 =("            *reinterpret_cast<u32*>(kc + nloc * ROWB + (kp * 2 + e) * 64 + od0) = kn4;\n" "            *reinterpret_cast<u32*>(vc + nloc * ROWB + (kp * 2 + e) * 64 + od0) = vn4;\n")
  src =rep (src ,kv4 ,"#ifdef V5QL\n            if (oj < V5QL) {\n#endif\n"+kv4 +"#ifdef V5QL\n            }\n#endif\n")
  src =rep (src ,"        if (my_new) {\n#if V5MINI\n            const long long loc = nloc;\n","#ifdef V5QL\n        if (my_new && nj < V5QL) {\n#else\n        if (my_new) {\n#endif\n" "#if V5MINI\n            const long long loc = nloc;\n")
  return src 
_CP78_SRC =_qlp_src (_CP78_SRC )
_QLP_PARENT_KERNEL =_cp78_cuda_kernel 
def _cp78_cuda_kernel (defs ,name ="attn_verify5"):
  if _QLP ["ql"]!=8 and name =="attn_verify5":
    defs =dict (defs ,V5QL =_QLP ["ql"])
  return _QLP_PARENT_KERNEL (defs ,name )
_QLP_PARENT_FA3 =_attention_fa3 
def _qlp_verify (data ,cfg ,batch ,length ,qkv ,loc ,seq_lens ):
  "length 1..8 real rows per request at positions seq_lens + j, on the 8-row verify kernel: each request's rows\n    are its real tokens, then zero pad rows. Row j attends only to positions <= seq + j, so pad rows (after the real\n    ones) never reach a real row; the kernel's keys stop at seq + length (V5QL), and pad rows write no cache entry."
  dev =qkv .device 
  if length ==8 :
    qp ,lp =qkv .contiguous (),loc .reshape (-1 )
  else :
    qp =qkv .new_zeros ((batch ,8 ,qkv .shape [-1 ]))
    qp [:,:length ]=qkv 
    lp =loc [:,torch .arange (8 ,device =dev ).clamp_ (max =length -1 )].reshape (-1 )
  cfg8 =dict (cfg ,q_len =8 ,tokens =batch *8 )
  d8 =dict (data ,config =cfg8 ,qkv =qp ,cache_loc =lp ,seq_lens =seq_lens )
  _QLP ["ql"]=length 
  try :
    out =_attn_run_verify (d8 ,_attn_verify_params (cfg8 ,d8 ))
  finally :
    _QLP ["ql"]=8 
  return out if length ==8 else out [:,:length ]
def _attention_fa3 (data ,state ,cfg ,batch ,length ,tokens ,hq ,hkv ,d ,dev ,scaled ):
  "A draft of 2..7 tokens runs the verify kernel once with pad rows; 9..16 tokens on a full layer at batch >=\n    QLP2_MIN_BATCH run it twice (sliding layers and smaller batches are faster on FA3's one pass): rows 0..7, then\n    rows 8.. with seq_lens + 8, whose keys at seq .. seq + 7 the first pass has written to the FP8 cache (the\n    copies between the passes are ordinary stream-ordered kernels, so they finish before the second pass starts)."
  page =cfg ["page_size"]
  if not (QLP_ON and CP78_ON and ATTN_LANE_VERIFY and (QLP_MIN <=length <=QLP_MAX or (8 <length <=QLP2_MAX and not cfg ["window"]and batch >=QLP2_MIN_BATCH ))and (batch *8 <=LANE_VERIFY_MAX_TOKENS or not cfg ["window"])):
    return _QLP_PARENT_FA3 (data ,state ,cfg ,batch ,length ,tokens ,hq ,hkv ,d ,dev ,scaled )
  qkv =_linear (data ["attn_input"],state ["dense"]["qkv_gate"],"qkv_gate",state )
  q3 =qkv .view (batch ,length ,qkv .shape [1 ])
  loc =data ["cache_loc"].view (batch ,length )
  if length <8 :
    return _qlp_verify (data ,cfg ,batch ,length ,q3 ,loc ,data ["seq_lens"]).reshape (tokens ,hq *d )
  o1 =_qlp_verify (data ,cfg ,batch ,8 ,q3 [:,:8 ],loc [:,:8 ],data ["seq_lens"])
  o2 =_qlp_verify (data ,cfg ,batch ,length -8 ,q3 [:,8 :],loc [:,8 :],data ["seq_lens"]+8 )
  return torch .cat ((o1 ,o2 ),1 ).reshape (tokens ,hq *d )
DS_O_MODE =2 
DS_O_PFL =4 
DS_O_PEV =0 
DS_O_LO ,DS_O_HI =9 ,32 
@triton .jit 
def _osk_gemm (x_ptr ,w_ptr ,out_ptr ,M ,N ,K :tl .constexpr ,BLOCK_M :tl .constexpr ,BLOCK_N :tl .constexpr ,BLOCK_K :tl .constexpr ,PFL :tl .constexpr ,PEV :tl .constexpr ):
  pid_n =tl .program_id (0 )
  pid_m =tl .program_id (1 )
  if PFL >0 :
    NL :tl .constexpr =BLOCK_N *PFL 
    li =tl .arange (0 ,NL )
    pa =(w_ptr +(pid_n *BLOCK_N +li //PFL ).to (tl .int64 )*K +(li %PFL )*64 ).to (tl .int64 )
    if PEV :
      tl .inline_asm_elementwise ("prefetch.global.L2::evict_last [$1]; mov.u32 $0, 0;","=r,l",[pa ],dtype =tl .int32 ,is_pure =False ,pack =1 )
    else :
      tl .inline_asm_elementwise ("prefetch.global.L2 [$1]; mov.u32 $0, 0;","=r,l",[pa ],dtype =tl .int32 ,is_pure =False ,pack =1 )
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  offs_m =pid_m *BLOCK_M +tl .arange (0 ,BLOCK_M )
  offs_n =pid_n *BLOCK_N +tl .arange (0 ,BLOCK_N )
  mask_m =offs_m <M 
  mask_n =offs_n <N 
  acc =tl .zeros ((BLOCK_M ,BLOCK_N ),dtype =tl .float32 )
  for kk in range (0 ,K ,BLOCK_K ):
    offs_k =kk +tl .arange (0 ,BLOCK_K )
    x =tl .load (x_ptr +offs_m [:,None ]*K +offs_k [None ,:],mask =mask_m [:,None ],other =0.0 )
    w =tl .load (w_ptr +offs_n [:,None ]*K +offs_k [None ,:],mask =mask_n [:,None ],other =0.0 )
    acc =tl .dot (x ,tl .trans (w ),acc )
  tl .store (out_ptr +offs_m [:,None ]*N +offs_n [None ,:],acc .to (tl .bfloat16 ),mask =mask_m [:,None ]&mask_n [None ,:])
def _ds_o (x ,w ,state ,m ,n ,k ):
  conf =None 
  for bound ,c in GEMM_CONFIGS ["o"]:
    if m <=bound :
      conf =c 
      break 
  if conf is None or not PDL :
    return None 
  bm ,bn ,splits ,bk ,warps ,stages =conf 
  pfl =int (DS_O_PFL )
  if (splits !=1 or n %bn or k %bk or x .dim ()!=2 or x .shape [1 ]!=k or not x .is_contiguous ()or not w .is_contiguous ()or x .dtype !=torch .bfloat16 or w .dtype !=torch .bfloat16 or pfl *64 >k or (pfl &(pfl -1 ))):
    return None 
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  grid =(n //bn ,triton .cdiv (m ,bm ),1 )
  if DS_O_MODE ==1 :
    ws =torch .empty (1 ,dtype =torch .float32 ,device =x .device )
    _splitk_gemm [grid ](x ,w ,out ,ws ,state ["gemm_cnt"],m ,n ,k ,SPLITS =1 ,K_SPLIT =k ,BLOCK_M =bm ,BLOCK_N =bn ,BLOCK_K =bk ,num_warps =warps ,num_stages =stages ,launch_pdl =True )
  else :
    _osk_gemm [grid ](x ,w ,out ,m ,n ,k ,BLOCK_M =bm ,BLOCK_N =bn ,BLOCK_K =bk ,PFL =pfl ,PEV =int (bool (DS_O_PEV )),num_warps =warps ,num_stages =stages ,launch_pdl =True )
  return out 
_DS_PARENT_LINEAR =_linear 
def _linear (x ,w ,name ,state ,cnt ="gemm_cnt"):
  if DS_O_MODE and name =="o"and not _ORS_SLIDING [0 ]and DS_O_LO <=x .shape [0 ]<=DS_O_HI :
    out =_ds_o (x ,w ,state ,x .shape [0 ],w .shape [0 ],x .shape [1 ])
    if out is not None :
      return out 
  return _DS_PARENT_LINEAR (x ,w ,name ,state ,cnt )
DA_CPDL =1 
PWWF ={"unpooler":((9 ,16 ,0 ),(17 ,32 ,2 )),"pooler":((9 ,16 ,0 ),)}
_PWWF_ISSUE =_PWW_ISSUE .replace ("        }\n    }\n","""        }
        for (int j = PWWP; j < PWWP + PWWF && j < nk; ++j)
#pragma unroll
            for (int q = 0; q < NWG; ++q)
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                             :: "l"(wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + j) * KG * 6144), "r"(KG * 6144) : "memory");
    }
""")
assert _PWW_ISSUE .count ("        }\n    }\n")==1 
_PWWF_KERNELS ={}
def _pwwf_kernel (tokn ,cs ,ns ,ecap ,occ ,sb ,pp ,pf ,kg =W1Z_KG ):
  key =(tokn ,cs ,ns ,ecap ,occ ,kg ,sb ,ZD ,W1Z_EXG if tokn <=W1Z_EXG_MAX_M else 0 )
  k =_PWWF_KERNELS .get ((pp ,pf )+key )
  if k is None :
    src =_W1ZSRC .replace ("{WGMMA}",_w1z_wgmma_src (tokn ))
    for name ,val in zip (("TOKN","CS","NS","ECAP","OCC","KG","SB","ZD","EXG"),key ):
      src =src .replace ("{"+name +"}",str (int (val )))
    src =_pww_source (_pdl_src (src ),pp )
    assert src .count (_PWW_ISSUE )==1 
    src ="#define PWWF %d\n"%pf +src .replace (_PWW_ISSUE ,_PWWF_ISSUE )
    mod =cupy .RawModule (code =src ,options =("-std=c++17","-arch=sm_90a"))
    kk =mod .get_function ("w1zgemm")
    kk .max_dynamic_shared_size_bytes =_w1z_smem (tokn ,cs ,ns ,ecap ,kg ,sb )
    fn =kk .kernel if isinstance (kk ,cupy .RawKernel )else kk 
    _PWWF_KERNELS [(pp ,pf )+key ]=k =(kk ,int (fn .ptr ))
  return k 
def _pwwf_pick (name ,m ,n ,k ,g ):
  pf =next ((f for lo ,hi ,f in PWWF .get (name ,())if lo <=m <=hi ),0 )
  pp =next ((pp for lo ,hi ,pp in PWW .get (name ,())if lo <=m <=hi ),0 )
  p =next ((p for lo ,hi ,p in W1Z [name ]if lo <=m <=hi ),None )
  if pf <=0 or pp <=0 or p is None or pp >p ["ns"]or (_W1Z_BIT [name ]==4 and W1Z_QKV_PICK ):
    return None 
  exc =g ["exc"].get (p ["cs"])
  if exc is None or exc [1 ]>p ["ecap"]or not _w1z_ok (p ,m ,n ,k ):
    return None 
  return p ,pp ,pf ,exc 
_PWWF_W1Z_PARENT =_W1Z_PARENT 
def _W1Z_PARENT (x ,name ,g ,m ,n ,k ):
  r =None 
  if n ==g ["n"]and k ==g ["k"]and x .shape [1 ]==k and x .is_contiguous ()and x .data_ptr ()%16 ==0 :
    r =_pwwf_pick (name ,m ,n ,k ,g )
  if r is None :
    return _PWWF_W1Z_PARENT (x ,name ,g ,m ,n ,k )
  p ,pp ,pf ,exc =r 
  (off ,pos ,val ),_ =exc 
  tokn =((m +7 )//8 )*8 
  cs ,ns ,ecap ,occ =p ["cs"],p ["ns"],p ["ecap"],p ["occ"]
  sb =_w1z_sb (p ,m ,n ,k )
  kern =_pwwf_kernel (tokn ,cs ,ns ,ecap ,occ ,sb ,pp ,pf )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  tbuf ,taddr =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,tokn )
  ptrs =[ctypes .c_uint64 (t .data_ptr ())for t in (out ,g ["wz"],g ["e0"],off ,pos ,val )]
  ints =[ctypes .c_int32 (v )for v in (m ,n ,k )]
  xgp =ctypes .c_uint64 (x .data_ptr ())
  params =(ctypes .c_void_p *11 )(taddr ,*[ctypes .addressof (v )for v in ptrs +ints +[xgp ]])
  _w1z_launch (kern ,(n //64 )*cs ,192 ,_w1z_smem (tokn ,cs ,ns ,ecap ,sb =sb ),params )
  del tbuf 
  return out 
def _pwwf_compile (state ,table ):
  for name ,ranges in table .items ():
    g =state .get ("w1z",{}).get (name )
    if g is None :
      continue 
    for lo ,hi ,pf in ranges :
      for m in range (lo ,hi +1 ):
        if pf <=0 :
          continue 
        pp =next ((pp for plo ,phi ,pp in PWW .get (name ,())if plo <=m <=phi ),0 )
        p =next ((p for plo ,phi ,p in W1Z [name ]if plo <=m <=phi ),None )
        if p is None or not 0 <pp <=p ["ns"]:
          continue 
        exc =g ["exc"].get (p ["cs"])
        if exc is None or exc [1 ]>p ["ecap"]or not _w1z_ok (p ,m ,g ["n"],g ["k"]):
          continue 
        _pwwf_kernel ((m +7 )//8 *8 ,p ["cs"],p ["ns"],p ["ecap"],p ["occ"],_w1z_sb (p ,m ,g ["n"],g ["k"]),pp ,pf )
_PWWF_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_PWWF_PARENT_PREPARE (weights )
  _pwwf_compile (state ,PWWF )
  return state 
MJP_G50_FULL =1 
_MJP_G50_PARENT_PICK =_moe_layer_pick 
def _moe_layer_pick (tokens ,full_layer =False ):
  c1 ,c2 ,g1 ,g2 ,fuse =_MJP_G50_PARENT_PICK (tokens ,full_layer )
  if MJP_G50_FULL and full_layer and MU_VSEP_FULL and tokens >128 and c1 ==52 and c2 ==50 :
    c1 =50 
  return c1 ,c2 ,g1 ,g2 ,fuse 
CP78_SV1_2B =True 
_CP78_SV1_2B_PARENT =_cp78_verify_params 
def _cp78_verify_params (cfg ,data ):
  p =_CP78_SV1_2B_PARENT (cfg ,data )
  if CP78_SV1_2B and cfg ["window"]and cfg ["batch"]*(cfg ["num_kv_heads"]//2 )==1 and p .get ("head1")and p .get ("mini"):
    nb =_cdiv (min (_n_max (cfg ,data ),cfg ["window"]-1 ),64 )
    if p ["nsplit"]>=nb >=4 :
      p =dict (p ,nsplit =_cdiv (nb ,2 ))
  return p 
CP78_SVH_T8 =True 
_CP78_SVH_T8_PARENT =_cp78_verify_params 
def _cp78_verify_params (cfg ,data ):
  p =_CP78_SVH_T8_PARENT (cfg ,data )
  ns =max (1 ,min (p ["nsplit"],_cdiv (_n_max (cfg ,data )+8 ,64 )))
  if CP78_SVH_T8 and cfg ["window"]and p .get ("head1")and 4 <ns <=8 and "crb"not in p :
    p =dict (p ,crb =8 ,cw =8 ,csc =8 )
  return p 
OPF_Z =4 
_OPF_KERNELS ={}
_OPF_ENTRY ="\n  "+_PDL_ENTRY +"\n"
def _opf_insert (src ,wname ,nbytes ,slice_bytes ):
  assert src .count (_OPF_ENTRY )==1 and nbytes %16 ==0 and 0 <nbytes <=slice_bytes 
  pre =('\n  if (threadIdx.x == 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(' 'reinterpret_cast<const char*>('+wname +') + (size_t)blockIdx.x * '+str (int (slice_bytes ))+'), "r"('+str (int (nbytes ))+') : "memory");')
  return src .replace (_OPF_ENTRY ,pre +_OPF_ENTRY )
def _opf_zkernel (t_tiles ,nw ,rw ,u ,k ,ecap ,live ,pf ):
  key =("z",t_tiles ,nw ,rw ,u ,k ,ecap ,live ,ZD ,pf )
  kern =_OPF_KERNELS .get (key )
  if kern is None :
    src =_pzh_src ()
    for name ,val in zip (("T_TILES","NW","RW","CS","U","KC","ECAP","LIVE","ZD"),(t_tiles ,nw ,rw ,1 ,u ,k ,ecap ,live ,ZD )):
      src =src .replace ("{"+name +"}",str (int (val )))
    sl =rw *(k //64 )*1536 
    kern =_PDLKernel (cupy .RawKernel (_opf_insert (_pdl_src (src ),"wz",sl *pf //16 ,sl ),"pzhgemv",options =("--std=c++17",)))
    smem =_pzhsmem (t_tiles ,nw ,rw ,1 ,k ,ecap )
    if smem >48 *1024 :
      kern .max_dynamic_shared_size_bytes =smem 
    _OPF_KERNELS [key ]=kern 
  return kern 
def _opf_gemv (x ,g ,pf ,m ,n ,k ):
  c =next ((c for bound ,c in _gemv16_cfgs ("o")if m <=bound ),None )
  if c is None or x .dim ()!=2 or not x .is_contiguous ()or x .shape [1 ]!=k :
    return None 
  impl ,p =c 
  if p ["cs"]!=1 :
    return None 
  t_tiles =(m +7 )//8 
  if impl !="pzh"or not PZH_ON or "o"not in g .get ("pz",{}):
    return None 
  z =g ["z_all"]["o"]
  hdr =g ["pzh"].get (("o",p ["rw"],p ["cs"]))
  if hdr is None or not _pz_ok (p ,m ,n ,k )or n !=z ["n"]or k !=z ["k"]:
    return None 
  ecap ,h =hdr 
  if _pzhsmem (t_tiles ,p ["nw"],p ["rw"],1 ,k ,ecap )>200 *1024 :
    return None 
  kern =_opf_zkernel (t_tiles ,p ["nw"],p ["rw"],p ["u"],k ,ecap ,int (p .get ("live",0 )),pf )
  out =torch .empty ((m ,n ),dtype =torch .bfloat16 ,device =x .device )
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    kern ((n //(16 *p ["rw"]),),(p ["nw"]*32 ,),(np .uint64 (x .data_ptr ()),np .uint64 (g ["pz"]["o"].data_ptr ()),np .uint64 (z ["e0"].data_ptr ()),np .uint64 (h .data_ptr ()),np .uint64 (out .data_ptr ()),np .int32 (m ),np .int32 (n ),np .int32 (k ),np .uint64 (0 ),np .uint64 (0 ),np .int32 (0 )),shared_mem =_pzhsmem (t_tiles ,p ["nw"],p ["rw"],1 ,k ,ecap ))
  return out 
_OPF_GEMV16_PARENT =_gemv16 
def _gemv16 (x ,name ,g ,m ,n ,k ):
  if OPF_Z and name =="o"and PDL and 1 <=m <=8 and not _ORS_SLIDING [0 ]:
    out =_opf_gemv (x ,g ,int (OPF_Z ),m ,n ,k )
    if out is not None :
      return out 
  return _OPF_GEMV16_PARENT (x ,name ,g ,m ,n ,k )
def _opf_compile (state ,pfs_z ):
  g =state .get ("g16")or {}
  z =g .get ("z_all",{}).get ("o")
  for pz in {(c ["nw"],c ["rw"],c ["cs"],c ["u"],int (c .get ("live",0 )))for c in (O8F_CFG ,_O16_PZH [0 ][1 ][1 ])}:
    hdr =g .get ("pzh",{}).get (("o",pz [1 ],pz [2 ]))
    if z is None or hdr is None or pz [2 ]!=1 :
      continue 
    for pf in pfs_z :
      if pf :
        _opf_zkernel (1 ,pz [0 ],pz [1 ],pz [3 ],z ["k"],hdr [0 ],pz [4 ],pf ).compile ()
_OPF_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_OPF_PARENT_PREPARE (weights )
  _opf_compile (state ,(OPF_Z ,))
  return state 
def _gupl_patch (src ):
  head ="template<int NW, int KS>\n__global__ __launch_bounds__(NW*32, NW==4 ? 4 : 2) void gemv_pnf_packet(Params p) {"
  assert src .count (head )==1 
  a =src .index (head )
  b =src .index ("\n__global__ void finish(",a )
  fn =src [a :b ]
  rb ="  constexpr int ROW_BLOCKS=512/TILES;\n"
  ld ="  for(int i=0;i<16/KS;++i) stages[i]=load_stage(wbase+(shard+i*KS)*UNIT,rt,lane);\n"
  tc ="  float tc[4][4]={{0}};\n"
  assert fn .count (rb )==1 and fn .count (ld )==1 and fn .count (tc )==1 and fn .endswith ("\n}\n ")
  norm =fn [fn .index (ld )+len (ld ):fn .index (tc )]
  assert norm .count ("cp.async.wait_all")==1 and norm .rstrip ().endswith ("__syncthreads();")
  pl =("  if constexpr(PL) {\n" "  const int total=nloc*ROW_BLOCKS;\n" "  int work=blockIdx.x;\n" "  if(work>=total) return;\n" "  int row=work%ROW_BLOCKS;\n" "  unsigned item=(((work/ROW_BLOCKS)<4 ? routes.y : routes.z) >> (((work/ROW_BLOCKS)&3)*8)) & 255u;\n" "  WStage stages[16/KS];\n" "  {\n" "  const int rt=row*TILES+tile;\n" "  const uint8_t* wbase=p.w+((size_t)(item&31u)*128+rt/4)*16*UNIT;\n" "#pragma unroll\n"+ld +"  }\n"+norm +"  const int q=lane&3, g=lane>>2;\n" "  for(;;) {\n" "  float tc[4][4]={{0}};\n" "#pragma unroll\n" "  for(int i=0;i<16/KS;++i) consume_stage(stages[i],sx,shard+i*KS,q,tc);\n" "  float v0=0,v1=0;\n" "#pragma unroll\n" "  for(int j=0;j<4;++j){v0+=tc[j][0];v1+=tc[j][2];}\n" "  const int crow=row; const unsigned citem=item;\n" "  const int nxt=work+gridDim.x;\n" "  if(nxt<total) {\n" "  const int jj=nxt/ROW_BLOCKS;\n" "  row=nxt%ROW_BLOCKS;\n" "  item=((jj<4 ? routes.y : routes.z) >> ((jj&3)*8)) & 255u;\n" "  const int rt=row*TILES+tile;\n" "  const uint8_t* wbase=p.w+((size_t)(item&31u)*128+rt/4)*16*UNIT;\n" "#pragma unroll\n"+ld +"  }\n" "  if(q==0) {part[tile][shard][g]=v0;part[tile][shard][g+8]=v1;}\n" "  __syncthreads();\n" "  if(tid<TILES*8) {\n" "    int ti=tid/8, r=tid%8; float gate=0,up=0;\n" "#pragma unroll\n" "    for(int s=0;s<KS;++s){gate+=part[ti][s][r];up+=part[ti][s][r+8];}\n" "    const int slot=citem>>5, e=citem&31u;\n" "    float scale=p.gs[e]; gate*=scale;up*=scale;\n" "    p.inter[slot*K+(crow*TILES+ti)*8+r]=__float2bfloat16_rn((gate/(1.f+__expf(-gate)))*up);\n" "  }\n" "  if(nxt>=total) return;\n" "  __syncthreads();\n" "  work=nxt;\n" "  }\n" "  } else {\n")
  fn2 =fn .replace (rb ,rb +pl ).replace (head ,head .replace ("template<int NW, int KS>","template<int NW, int KS, bool PL=false>"))
  fn2 =fn2 [:-len ("\n}\n ")]+"\n  }\n}\n "
  src =src [:a ]+fn2 +src [b :]
  old ="    if((p.flags&9)==9) launch(gemv_pnf_packet<NW,KS>,dim3(blocks),NW*32,st,p);\n"
  new =("    if((p.flags&9)==9) { if(p.flags&65536) launch(gemv_pnf_packet<NW,KS,true>,dim3(blocks),NW*32,st,p);\n" "      else launch(gemv_pnf_packet<NW,KS>,dim3(blocks),NW*32,st,p); }\n")
  assert src .count (old )==1 
  src =src .replace (old ,new )
  gy ="const int gy=(flags>>8)>0 && (flags>>8)<topk?(int)(flags>>8):topk;"
  assert src .count (gy )==2 
  src =src .replace (gy ,"const int gy=((flags>>8)&255)>0 && ((flags>>8)&255)<topk?(int)((flags>>8)&255):topk;")
  tail ="\n}\nstd::string dmoe_info(){return "
  assert src .count (tail )==1 
  info =("\ntemplate<int NW,int KS> std::string info_pl() {\n" "  cudaFuncAttributes a,b;int oa=0,ob=0;\n" "  C10_CUDA_CHECK(cudaFuncGetAttributes(&a,gemv_pnf_packet<NW,KS,true>));\n" "  C10_CUDA_CHECK(cudaFuncGetAttributes(&b,gemv_pnf_packet<NW,KS>));\n" "  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&oa,gemv_pnf_packet<NW,KS,true>,NW*32,0));\n" "  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ob,gemv_pnf_packet<NW,KS>,NW*32,0));\n" "  char out[200];snprintf(out,sizeof(out),\"plpacket nw%d ks%d PL regs%d local%zu occ%d BASE regs%d local%zu occ%d\\n\"," "NW,KS,a.numRegs,a.localSizeBytes,oa,b.numRegs,b.localSizeBytes,ob);return out;\n" "}")
  return src .replace (tail ,info +tail .replace ("{return ","{return dmoe::info_pl<4,4>()+"))
DMOE_SRC =_gupl_patch (DMOE_SRC )
MOE1_FLAGS =(MOE1_FLAGS &~0xF0 )|(8 <<4 )|(1 <<16 )
_GUPL_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_GUPL_PARENT_PREPARE (weights )
  if "dmoe"in state :
    print ([l for l in state ["dmoe"].dmoe_info ().splitlines ()if l .startswith ("plpacket")],flush =True )
  return state 
RS167_MODE ="both"
_RS167_NATIVE_ROUTE_SEL =_route_sel 
_RS167_NATIVE_PREPARE =prepare 
_RS167_KERNELS ={}
def _rs167_source (mode ):
  assert mode =="both"
  src =_ROUTESEL_SRC 
  wait ='    asm volatile("griddepcontrol.wait;" ::: "memory");'
  assert src .count (wait )==2 
  pre ='    float rs_bias;\n    int rs_local_start;\n    asm volatile("ld.global.f32 %0, [%1];" : "=f"(rs_bias) : "l"(bias + threadIdx.x) : "memory");\n    asm volatile("ld.global.u32 %0, [%1];" : "=r"(rs_local_start) : "l"(ls_ptr) : "memory");\n'
  src =src .replace (wait ,pre +wait ,1 )
  assert src .count ('float b = sc + bias[e];')==1 
  src =src .replace ('float b = sc + bias[e];','float b = sc + rs_bias;')
  assert src .count ('(myid - *ls_ptr + 256)')==1 
  src =src .replace ('(myid - *ls_ptr + 256)','(myid - rs_local_start + 256)')
  return src .replace ('route_sel(','route_sel167(')
def _rs167_pair (mode ):
  if mode not in _RS167_KERNELS :
    src =_rs167_source (mode )
    _RS167_KERNELS [mode ]=[_PDLKernel (cupy .RawKernel (src ,name ,options =("--std=c++17",)))for name in ("route_sel167","pdl_pass")]
  return _RS167_KERNELS [mode ]
def _route_sel (x ,tokens ,local_start ,state ,ws ,ibuf ,ssq ,fuse ,route_work ):
  global _ROUTESEL_KERNEL 
  mode =RS167_MODE 
  if mode =="actual"or not 2 <=tokens <=8 :
    return _RS167_NATIVE_ROUTE_SEL (x ,tokens ,local_start ,state ,ws ,ibuf ,ssq ,fuse ,route_work )
  saved =_ROUTESEL_KERNEL 
  try :
    _ROUTESEL_KERNEL =_rs167_pair (mode )
    return _RS167_NATIVE_ROUTE_SEL (x ,tokens ,local_start ,state ,ws ,ibuf ,ssq ,fuse ,route_work )
  finally :
    _ROUTESEL_KERNEL =saved 
def prepare (weights ):
  state =_RS167_NATIVE_PREPARE (weights )
  for kernel in _rs167_pair ("both"):
    kernel .compile ()
  return state 
_PW_EDITS =[("  int xst;","  int wpair;\n  int xst;",1 ),("  constexpr int UQ = UB / 16;","  constexpr int UQ = UB / 16;\n  const bool wpr = SU == 1 && (NW % 8) == 0 && UB == UNIT && p.wpair != 0;",1 ),("              tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + k2 * SU) * UB, nu * UB, bar);","              { if (wpr && nu == SU) { if (!(w4 & 1)) tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * k2) * UB, 2 * UB, bar); }\n" "                else tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + k2 * SU) * UB, nu * UB, bar); }",1 ),("            tma_load(&sm.wb[slot][w4][0][0] + (SU / 2) * UQ, wsrc + ((size_t)w4 * KST + ks * SU + SU / 2) * UB, (SU - SU / 2) * UB, bar);","            { if (wpr) { if (!(w4 & 1)) tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UB, 2 * UB, bar); }\n" "              else tma_load(&sm.wb[slot][w4][0][0] + (SU / 2) * UQ, wsrc + ((size_t)w4 * KST + ks * SU + SU / 2) * UB, (SU - SU / 2) * UB, bar); }",1 ),("            if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar, pol_first);\n" "            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar);","            if (wpr) {\n" "              if (!(w4 & 1)) {\n" "                if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UB, 2 * UB, bar, pol_first);\n" "                else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UB, 2 * UB, bar);\n" "              }\n" "            }\n" "            else if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar, pol_first);\n" "            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar);",1 ),("              if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar, pol_first);\n" "              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar);","              if (wpr) {\n" "                if (!(w4 & 1)) {\n" "                  if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * k) * UNIT, 2 * UNIT, bar, pol_first);\n" "                  else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * k) * UNIT, 2 * UNIT, bar);\n" "                }\n" "              }\n" "              else if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar, pol_first);\n" "              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar);",1 ),("      if (hh) wsrc += (size_t)(hh - 1) * KST * UNIT;","      if (hh) wsrc += (size_t)(hh - 1) * (wpr ? 1 : KST) * UNIT;",1 ),("              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * UNIT, UNIT, bar, pol_first);\n" "              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * UNIT, UNIT, bar);","              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * (wpr ? 2 : 1) * UNIT, UNIT, bar, pol_first);\n" "              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * (wpr ? 2 : 1) * UNIT, UNIT, bar);",1 ),("            if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar, pol_first);\n" "            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar);","            if (wpr) {\n" "              if (!(w4 & 1)) {\n" "                if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UNIT, 2 * UNIT, bar, pol_first);\n" "                else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UNIT, 2 * UNIT, bar);\n" "              }\n" "            }\n" "            else if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar, pol_first);\n" "            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar);",1 ),("  p1.gdone = gdone; p1.rt1 = p1.RT; p1.pub1 = (fuse & 2048) ? 1 : 0;","  p1.gdone = gdone; p1.rt1 = p1.RT; p1.pub1 = (fuse & 2048) ? 1 : 0;\n  p1.wpair = (int)((fuse >> 40) & 1);",2 ),]
for _o ,_n ,_c in _PW_EDITS :
  assert MOE_CUDA_SRC .count (_o )==_c ,(_o [:60 ],MOE_CUDA_SRC .count (_o ))
  MOE_CUDA_SRC =MOE_CUDA_SRC .replace (_o ,_n )
def _build ():
  return load_inline (name ="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16_v2e_pw219",cpp_sources =MOE_CPP_SRC ,cuda_sources =MOE_CUDA_SRC ,functions =["init_all","forward","route","experts","experts_pnf"],extra_cuda_cflags =["-O3","-std=c++20"],verbose =False ,)
PW_ON =True 
PW_CFGS =(44 ,46 ,47 ,50 ,51 ,52 )
def _pw_pair (units ):
  E ,RG ,KST ,U =units .shape 
  return units .view (E ,RG //2 ,2 ,KST ,U ).transpose (2 ,3 ).contiguous ().view (E ,RG ,KST ,U )
class _PWMod :
  def __init__ (self ,mod ,m ):
    self ._mod ,self ._m =mod ,m 
  def __getattr__ (self ,name ):
    return getattr (self ._mod ,name )
  def experts (self ,x ,ids ,topw ,w13q ,w13sf ,gs13 ,w2q ,w2sf ,gs2 ,normw ,ibuf ,ss ,out ,e0 ,nexp ,c1 ,c2 ,g1 ,g2 ,fast ,fuse ):
    m =self ._m 
    if (PW_ON and x .size (0 )>64 and c1 in PW_CFGS and c2 in PW_CFGS and fast ==1 and fuse >=0 and w13q is m ["w13q"]and w13sf is m ["w13q"]and w2q is m ["w2q"]and w2sf is m ["w2q"]):
      w13q =w13sf =m ["w13p"]
      w2q =w2sf =m ["w2p"]
      fuse |=1 <<40 
    return self ._mod .experts (x ,ids ,topw ,w13q ,w13sf ,gs13 ,w2q ,w2sf ,gs2 ,normw ,ibuf ,ss ,out ,e0 ,nexp ,c1 ,c2 ,g1 ,g2 ,fast ,fuse )
_PW_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_PW_PARENT_PREPARE (weights )
  m =state ["moe"]
  m ["w13p"]=_pw_pair (m ["w13q"])
  m ["w2p"]=_pw_pair (m ["w2q"])
  m ["mod"]=_PWMod (m ["mod"],m )
  return state 
EGU =1 
EGN =132 
_EGU_ARM =[None ]
_ROUTEPACK_SRC_EGU =_ROUTEPACK_SRC 
for _old ,_new in (("                int* __restrict__ ids, float* __restrict__ wts, int* __restrict__ lids\n#endif","                int* __restrict__ ids, float* __restrict__ wts, int* __restrict__ lids," " int* __restrict__ egu\n#endif"),("        if(lane==0) *reinterpret_cast<uint4*>(lids+8)=make_uint4(__popc(mask),low,high,0u);\n","        if(lane==0) *reinterpret_cast<uint4*>(lids+8)=make_uint4(__popc(mask),low,high,0u);\n" "        if(lane==0) asm volatile(\"st.release.gpu.global.u32 [%0], %1;\" :: \"l\"(egu), \"r\"(1u) : \"memory\");\n")):
  assert _ROUTEPACK_SRC_EGU .count (_old )==1 
  _ROUTEPACK_SRC_EGU =_ROUTEPACK_SRC_EGU .replace (_old ,_new )
_EGU_RK ={}
def _egu_router_kernel ():
  key =(ROUTER_PREW ,ROUTER1_FUSED )
  if key not in _EGU_RK :
    src =(_ROUTEPACK_SRC_EGU .replace ("{ROUTEPACK}","2").replace ("{TT}","1").replace ("{PREW}",str (ROUTER_PREW )).replace ("{FUSE}",str (ROUTER1_FUSED )))
    if not ROUTER_PREW :
      src =_pdl_src (src )
    _EGU_RK [key ]=_PDLKernel (cupy .RawKernel (src ,"router_gemv_f32",options =("--std=c++17",)))
  return _EGU_RK [key ]
_EGU_PARENT_ROUTER1 =_router1_fused 
def _router1_fused (x ,local_start ,state ,ws ):
  flag =_EGU_ARM [0 ]
  if flag is None or ROUTEPACK_MODE !=2 or ROUTER1_FUSED !=2 :
    return _EGU_PARENT_ROUTER1 (x ,local_start ,state ,ws )
  dev =x .device 
  ids =torch .empty ((1 ,TOP_K ),dtype =torch .int32 ,device =dev )
  wts =torch .empty ((1 ,TOP_K ),dtype =torch .float32 ,device =dev )
  lids =torch .empty ((1 ,32 ),dtype =torch .int32 ,device =dev )[:,:TOP_K ]
  with cupy .cuda .ExternalStream (torch .cuda .current_stream ().cuda_stream ):
    _egu_router_kernel ()((N_EXPERTS //32 ,HIDDEN //256 ),(256 ,),(np .uint64 (x .data_ptr ()),np .uint64 (state ["router"].data_ptr ()),np .uint64 (ws .data_ptr ()),np .int32 (1 ),np .uint64 (state ["router_ctr"].data_ptr ()),np .uint64 (state ["router_bias"].data_ptr ()),np .uint64 (local_start .data_ptr ()),np .uint64 (ids .data_ptr ()),np .uint64 (wts .data_ptr ()),np .uint64 (lids .data_ptr ()),np .uint64 (flag .data_ptr ())))
  return ids ,wts ,lids 
def _egu_patch (src ):
  def sub (s ,old ,new ,count =1 ):
    assert s .count (old )==count ,("EGU patch target",s .count (old ),old [:60 ])
    return s .replace (old ,new )
  src =sub (src ,"  float eps;\n};","  float eps;\n  int* eguf;\n  int egun;\n};")
  head =("template<int NW, int KS, bool PL=false>\n" "__global__ __launch_bounds__(NW*32, NW==4 ? 4 : 2) void gemv_pnf_packet(Params p) {")
  assert src .count (head )==1 
  i =src .index (head )
  pre ,tail =src [:i ],src [i :]
  start =tail .index ("  const bool late=p.flags&2;\n")
  marker ='    : "l"(p.ids+8) : "memory");\n'
  end =tail .index (marker ,start )+len (marker )
  assert "uint4 routes;"in tail [start :end ]and "wait();"in tail [start :end ]
  new =("  const bool late=p.flags&2;\n" "  WStage stages[16/KS];\n" "  uint4 routes;\n" "  bool pre_routes=false, pre_stages=false;\n" "  if constexpr(PL) {\n" "  if(p.eguf && (int)blockIdx.x<p.egun) {\n" "    unsigned f;\n" "    asm volatile(\"ld.acquire.gpu.global.u32 %0,[%1];\" : \"=r\"(f) : \"l\"(p.eguf) : \"memory\");\n" "    if(f) {\n" "      asm volatile(\"ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];\"\n" "        : \"=r\"(routes.x),\"=r\"(routes.y),\"=r\"(routes.z),\"=r\"(routes.w) : \"l\"(p.ids+8) : \"memory\");\n" "      pre_routes=true;\n" "      const int w0=blockIdx.x;\n" "      if(w0<(int)routes.x*(512/TILES)) {\n" "        const int jj0=w0/(512/TILES), rt0=(w0%(512/TILES))*TILES+warp/KS;\n" "        const unsigned bits0=jj0<4 ? routes.y : routes.z;\n" "        const uint8_t* wb0=p.w+((size_t)((bits0 >> ((jj0&3)*8)) & 31u)*128+rt0/4)*16*UNIT;\n" "#pragma unroll\n" "        for(int i=0;i<16/KS;++i) stages[i]=load_stage(wb0+(warp%KS+i*KS)*UNIT,rt0,lane);\n" "        pre_stages=true;\n" "      }\n" "    }\n" "  }\n" "  }\n" "  if(!late) trigger();\n" "  wait();\n" "  if(late) trigger();\n" "  if(p.eguf && blockIdx.x==0 && tid==0)\n" "    asm volatile(\"st.relaxed.gpu.global.u32 [%0],%1;\" :: \"l\"(p.eguf),\"r\"(0u) : \"memory\");\n" "  if(!pre_routes)\n" "    asm volatile(\"ld.global.v4.u32 {%0,%1,%2,%3},[%4];\"\n" "      : \"=r\"(routes.x),\"=r\"(routes.y),\"=r\"(routes.z),\"=r\"(routes.w)\n" "      : \"l\"(p.ids+8) : \"memory\");\n")
  tail =tail [:start ]+new +tail [end :]
  first ="  WStage stages[16/KS];\n  {\n  const int rt=row*TILES+tile;\n"
  assert tail .count (first )==1 and tail .index (first )>tail .index ("  if constexpr(PL) {\n  const int total=")
  tail =tail .replace (first ,"  if(!pre_stages) {\n  const int rt=row*TILES+tile;\n")
  src =pre +tail 
  src =sub (src ,"std::string dmoe_info(){","static int* g_egu=nullptr;\n" "void dmoe_egu_ptr(torch::Tensor f){TORCH_CHECK(f.scalar_type()==torch::kInt32 && f.is_cuda()," "\"egu flag\");g_egu=f.data_ptr<int>();}\nstd::string dmoe_info(){")
  src =sub (src ,"  dmoe_set_pnf(p,x,pw,pnf,eps,c1);\n  dmoe::dispatch<1>(p,st,c1);","  dmoe_set_pnf(p,x,pw,pnf&1,eps,c1);\n  if((pnf>>3)&1) {p.eguf=g_egu;p.egun=(int)((pnf>>4)&4095);}\n" "  dmoe::dispatch<1>(p,st,c1);\n  p.eguf=nullptr;",count =2 )
  return src 
DMOE_SRC =_egu_patch (DMOE_SRC )
DMOE_CPP =DMOE_CPP +"void dmoe_egu_ptr(torch::Tensor f);\n"
_EGU_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_EGU_PARENT_PREPARE (weights )
  state ["egu_flag"]=torch .zeros (1 ,dtype =torch .int32 ,device =weights ["qkv_gate"].device )
  _egu_router_kernel ().compile ()
  return state 
PRF_PICKS =((65 ,128 ,(72 ,8 )),(129 ,256 ,None ))
VGT_XR =1 
_VGT_SRC =_VG1_SRC [:_VG1_SRC .index ("#define JT (TOKN / 8)")]+'''
extern "C" __global__ void __launch_bounds__(NT, 1)
vgt(const __grid_constant__ TMap tmw, const __grid_constant__ TMap tmx, int M, int N, int K, float* __restrict__ outp, int xrows)
{
    constexpr int XT = NWG * 64 * RB;
    constexpr int WT = TOKN * RB;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (sm32(smem_raw) & 1023)) & 1023);
    unsigned char* xring = smem;
    unsigned char* wring = smem + NS * XT;
    u64* full = reinterpret_cast<u64*>(wring + NS * WT);
    u64* emptyb = full + NS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int mtn = (M + 127) >> 7;
    const int mt = (int)blockIdx.x % mtn, rest = (int)blockIdx.x / mtn;
    const int rank = rest % CS;
    const int n0 = (rest / CS) * TOKN, m0 = mt * 128;
    const int nkt = K / BK;
    const int kt0 = rank * nkt / CS, nk = (rank + 1) * nkt / CS - kt0;
    if (tid == 0) {
        for (int i = 0; i < NS; ++i) {
            mbar_init(&full[i], 1);
            mbar_init(&emptyb[i], NWG);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmw) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmx) : "memory");
    }
    if (xrows < NWG * 64) {
        const int pb = (NWG * 64 - xrows) * RB;
        for (int i = tid * 16; i < NS * pb; i += NT * 16) {
            const int st = i / pb;
            *reinterpret_cast<uint4*>(xring + st * XT + xrows * RB + (i - st * pb)) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp == NWG * 4) {
        if (lane == 0) {
            const int pre = nk < NS ? nk : NS;
            for (int i = 0; i < pre; ++i) {
                mbar_expect_tx(&full[i], WT + xrows * RB);
                tma2d(wring + i * WT, &tmw, (kt0 + i) * BK, n0, &full[i]);
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int i = 0; i < nk; ++i) {
                const int st = i % NS;
                const int kc = (kt0 + i) * BK;
                if (i >= NS) {
                    mbar_wait(&emptyb[st], ((i / NS) - 1) & 1);
                    mbar_expect_tx(&full[st], WT + xrows * RB);
                    tma2d(wring + st * WT, &tmw, kc, n0, &full[st]);
                }
                tma2d(xring + st * XT, &tmx, kc, m0, &full[st]);
            }
        }
        __syncwarp();
    } else {
        const int wg = warp >> 2;
        float acc[TOKN / 2];
#pragma unroll
        for (int j = 0; j < TOKN / 2; ++j) acc[j] = 0.f;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        for (int i = 0; i < nk; ++i) {
            const int st = i % NS;
            mbar_wait(&full[st], (i / NS) & 1);
            const u64 dx = sdesc(sm32(xring + st * XT + wg * 64 * RB)), dw = sdesc(sm32(wring + st * WT));
#pragma unroll
            for (int s = 0; s < BK / 16; ++s) wgmma(acc, dx + 2 * s, dw + 2 * s);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            if (i > 0) {
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                if (lane == 0 && (warp & 3) == 0) mbar_arrive(&emptyb[(i - 1) % NS]);
            }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        const int w = warp & 3, g = lane >> 2, t = lane & 3;
        const int tok = m0 + wg * 64 + w * 16 + g;
        float* o = outp + (u64)rank * M * N + n0 + 2 * t;
#pragma unroll
        for (int j = 0; j < TOKN / 8; ++j) {
            if (tok < M)
                *reinterpret_cast<float2*>(o + (u64)tok * N + 8 * j) = make_float2(acc[4 * j], acc[4 * j + 1]);
            if (tok + 8 < M)
                *reinterpret_cast<float2*>(o + (u64)(tok + 8) * N + 8 * j) = make_float2(acc[4 * j + 2],
                                                                                          acc[4 * j + 3]);
        }
    }
}
'''
_VGT_KERNELS ={}
def _vgt_smem (wr ,ns ):
  return 1024 +ns *(128 +wr )*128 +16 *ns 
def _vgt_kernel (wr ,cs ,ns ):
  key =(wr ,cs ,ns )
  k =_VGT_KERNELS .get (key )
  if k is None :
    src =_VGT_SRC .replace ("{WGMMA}",_vg1_wgmma_src (wr ))
    for name ,val in zip (("TOKN","NWG","CS","NS","TRIG"),(wr ,2 ,cs ,ns ,0 )):
      src =src .replace ("{"+name +"}",str (int (val )))
    mod =cupy .RawModule (code =src ,options =("-std=c++17","-arch=sm_90a"))
    k =mod .get_function ("vgt")
    k .max_dynamic_shared_size_bytes =_vgt_smem (wr ,ns )
    fn =k .kernel if isinstance (k ,cupy .RawKernel )else k 
    _VGT_KERNELS [key ]=k =(k ,int (fn .ptr ))
  return k 
def _vgt (x ,w ,m ,cs ,p ):
  wr ,ns =p 
  n ,k =w .shape 
  if (x .dtype !=torch .bfloat16 or w .dtype !=torch .bfloat16 or not x .is_contiguous ()or not w .is_contiguous ()or tuple (x .shape )!=(m ,k )or not 64 <m <=256 or wr %8 or n %wr or k %(64 *cs )or k //64 <2 *cs or x .data_ptr ()%16 or w .data_ptr ()%16 or _vgt_smem (wr ,ns )>227 *1024 ):
    return None 
  kern =_vgt_kernel (wr ,cs ,ns )
  out =torch .empty ((cs ,m ,n ),dtype =torch .float32 ,device =x .device )
  tw ,aw =_tmap_x (w .data_ptr (),k ,n ,k *2 ,64 ,wr )
  xr =(m +7 )//8 *8 if VGT_XR and m <=128 else 128 
  tx ,ax =_tmap_x (x .data_ptr (),k ,m ,k *2 ,64 ,xr )
  op =ctypes .c_uint64 (out .data_ptr ())
  mm ,nn ,kk ,xx =ctypes .c_int32 (m ),ctypes .c_int32 (n ),ctypes .c_int32 (k ),ctypes .c_int32 (xr )
  params =(ctypes .c_void_p *7 )(aw ,ax ,ctypes .addressof (mm ),ctypes .addressof (nn ),ctypes .addressof (kk ),ctypes .addressof (op ),ctypes .addressof (xx ))
  _w1z_launch (kern ,((m +127 )//128 )*(n //wr )*cs ,2 *128 +32 ,_vgt_smem (wr ,ns ),params )
  del tw ,tx 
  return out [0 ]
def _pr_fuse (x ,state ,tokens ,nps ,kk ):
  p =next ((p for lo ,hi ,p in PRF_PICKS if lo <=tokens <=hi ),None )
  if p is not None :
    out =_vgt (x ,state ["pool_router"],tokens ,nps ,p )
    if out is not None :
      return out 
  return torch .bmm (x .view (tokens ,nps ,kk ).transpose (0 ,1 ),state ["pool_router"].view (POOL_ROUTER_N ,nps ,kk ).transpose (0 ,1 ).transpose (1 ,2 ),out_dtype =torch .float32 )[0 ]
_PRF_PARENT_PREPARE =prepare 
def prepare (weights ):
  state =_PRF_PARENT_PREPARE (weights )
  for _ ,_ ,p in PRF_PICKS :
    if p is not None :
      k =_vgt_kernel (p [0 ],PR_KSPLIT ,p [1 ])[0 ]
      print (f"[prf] vgt wr {p[0]} cs {PR_KSPLIT} ns {p[1]}: smem {_vgt_smem(*p)} regs " f"{getattr(k, 'num_regs', '?')} local {getattr(k, 'local_size_bytes', '?')}",flush =True )
  return state 
_MU47_PARENT_PICK =_moe_layer_pick 
def _moe_layer_pick (tokens ,full_layer =False ):
  if full_layer and 64 <tokens <=128 :
    return _MU47_PARENT_PICK (tokens ,False )
  return _MU47_PARENT_PICK (tokens ,full_layer )

# cc-moe 199 HK2: P96 8f18f23d byte for byte above this line. The fused MoE's down tail at 2..32 tokens
# (cfg 15 BT 8, cfg 16/17 BT 16) runs its last half grid of items as 32-row half items (MoE lane
# cu-moe-tail 005, in P88), generalized to BT 16 (x rows [0, 8) / [8, 16), items of <= 8 tokens).
_HK2_EDITS = [
  ("  int wpair;\n  int xst;", "  int wpair;\n  int hk2;\n  int xst;", 1),
  ("  float rt[(FU && BT <= 8) ? PNF_MAXM : 1];\n  uint64_t rready;\n};",
   "  float rt[(FU && BT <= 8) ? PNF_MAXM : 1];\n  uint64_t rready;\n"
   "  // half items: partial tiles of warps 2-3, 2 buffers; only in the HK2 kernels, so the other fused\n"
   "  // kernels keep their smem size (and blocks per SM)\n"
   "  static constexpr bool HKR = FU && NW == 4 && BT <= 16;\n"
   "  float hred[HKR ? 2 : 1][HKR ? 2 : 1][HKR ? 128 : 1];\n};", 1),
  ("  constexpr bool S5 = FUSED && FAST == 2;\n",
   "  constexpr bool S5 = FUSED && FAST == 2;\n"
   "  // cu-moe-tail 005 HK2: the down queue's last half grid of items run as 32-row half items, two K-stages\n"
   "  // per ring slot (stage 2j in tile positions 0-1, 2j+1 in 2-3; x rows [0, HB) / [HB, BT)), so only\n"
   "  // items of <= HB tokens; warps 2-3 hand their partial tiles to warps 0-1 through hred\n"
   "  constexpr bool HK2 = FUSED && NW == 4 && RPW == 1 && (BT == 8 || BT == 16);\n"
   "  constexpr int HB = BT / 2;\n", 1),
  ("    const int tot0 = total, tot1 = sm.iendB[nexp - 1];\n",
   "    const int tot0 = total, tot1 = sm.iendB[nexp - 1];\n"
   "    const int L = (HK2 && p.hk2) ? min(tot1, (int)gridDim.x >> 1) : 0;\n"
   "    const int tot1h = tot1 + L;\n", 1),
  ("    while (id < (ph ? tot1 : tot0)) {\n      const Item it = lookup(id, ph);\n",
   "    while (id < (ph ? tot1h : tot0)) {\n"
   "      int hid = id, hfl = 0;  // hfl 1 / 2 = rows 0-31 / 32-63 of down item hid\n"
   "      if (HK2 && ph && id >= tot1 - L) { const int h = id - (tot1 - L); hid = tot1 - L + (h >> 1); hfl = 1 + (h & 1); }\n"
   "      const Item it = lookup(ph ? hid : id, ph);\n"
   "      if (HK2 && hfl && it.nt > HB) {  // two stages of x for > HB tokens do not fit a slot: run it whole once\n"
   "        if (hfl == 2) { id = take(1); continue; }\n"
   "        hfl = 0;\n"
   "      }\n", 1),
  ("      int row = 0;\n      if (lane < it.nt) row = ph ? (it.t0 + lane) : p.pair_token[it.t0 + lane];\n",
   "      int row = 0;\n"
   "      const int xt = hfl ? (lane & (HB - 1)) : lane;\n"
   "      const bool xl = hfl ? (lane < BT && xt < it.nt) : (lane < it.nt);\n"
   "      if (xl) row = ph ? (it.t0 + xt) : p.pair_token[it.t0 + lane];\n", 1),
  ("      for (int ks = 0; ks < NKS; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n"
   "        uint64_t* bar = &sm.full[slot];\n        if (lane == 0 && s < pf3 && (p.fuse_final & 1048576))",
   "      if (HK2 && hfl) {\n"
   "        const int hb = hfl - 1;\n"
   "        for (int ks = 0; ks < NKS / 2; ++ks) {\n"
   "          if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n"
   "          uint64_t* bar = &sm.full[slot];\n"
   "          if (lane == 0) {\n"
   "            if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16) | (hfl << 17), it.rb, it.t0, it.nt);\n"
   "            mbar_expect_tx(bar, (uint32_t)(SU * UB + 2 * nt * SU * BK * 2));\n"
   "          }\n"
   "          __syncwarp();\n"
   "          if (lane < 4 * SU) {  // lane = (stage kk, unit u, codes | scales) of the half's two tiles\n"
   "            const int kk = lane / (2 * SU), u = (lane >> 1) % SU;\n"
   "            const unsigned char* us = wsrc + (size_t)((2 * ks + kk) * SU + u) * UB;\n"
   "            if constexpr (S5) {\n"
   "              uint4* ud = &sm.wb[slot][0][0][0] + u * UQ;\n"
   "              if (lane & 1) tma_load(ud + 512 + kk * (S5H / 16), us + 8192 + hb * S5H, S5H, bar);\n"
   "              else tma_load(ud + kk * 256, us + hb * 4096, 4096, bar);\n"
   "            } else {\n"
   "              if (lane & 1) tma_load(&sm.wb[slot][0][u][512 + kk * 32], us + 8192 + hb * 512, 512, bar);\n"
   "              else tma_load(&sm.wb[slot][0][u][kk * 256], us + hb * 4096, 4096, bar);\n"
   "            }\n"
   "          }\n"
   "          if (xl) tma_load(&sm.x[slot][lane][0], xsrc + (2 * ks + lane / HB) * SU * BK, SU * BK * 2, bar);\n"
   "          if (ks == NKS / 2 - 1) nxt = take(1);\n"
   "          ++s;\n"
   "          if (++slot == NS) slot = 0;\n"
   "        }\n"
   "        id = nxt;\n"
   "        continue;\n"
   "      }\n"
   "      for (int ks = 0; ks < NKS; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n"
   "        uint64_t* bar = &sm.full[slot];\n        if (lane == 0 && s < pf3 && (p.fuse_final & 1048576))", 1),
  ("  int chh = 0;", "  int hk = 0, xg = g;  // HK2: half item (1 / 2) | partial-tile buffer << 2; this lane's x row\n  int chh = 0;", 1),
  ("        cph = FUSED ? (v.x >> 16) : 0;\n        chh = HALF ? (v.x >> 16) : 0;\n",
   "        cph = FUSED ? ((v.x >> 16) & 1) : 0;\n        chh = HALF ? (v.x >> 16) : 0;\n"
   "        if constexpr (HK2) {\n"
   "          hk = (hk & 4) | ((v.x >> 17) & 3);\n"
   "          xg = (hk & 3) ? ((warp >> 1) * HB + (g & (HB - 1))) : g;\n"
   "        }\n", 1),
  ("&sm.x[slot][tg * 8 + g][u * BK + cc * 64 + q * 16]", "&sm.x[slot][tg * 8 + (HK2 ? xg : g)][u * BK + cc * 64 + q * 16]", 2),
  ("    if (++ks == (chh ? (nks >> 1) : nks)) {", "    if (++ks == ((chh || (HK2 && (hk & 3))) ? (nks >> 1) : nks)) {", 1),
  ("          for (int r = 0; r < 4; ++r) acc[rr][0][tg][r] += acc[rr][a][tg][r];\n      if (MODE == 1 || (FUSED && !cph)) {",
   "          for (int r = 0; r < 4; ++r) acc[rr][0][tg][r] += acc[rr][a][tg][r];\n"
   "      if constexpr (HK2) {\n"
   "        if (hk & 3) {\n"
   "          // warps 2-3 summed the odd K-stages of the tiles of warps 0-1\n"
   "          float* cb = &sm.hred[(hk >> 2) & 1][warp & 1][0];\n"
   "          hk ^= 4;\n"
   "          if (warp >= 2) {\n"
   "#pragma unroll\n"
   "            for (int r = 0; r < 4; ++r) cb[r * 32 + lane] = acc[rr][0][0][r];\n"
   "          }\n"
   "          asm volatile(\"bar.sync 2, %0;\\n\" :: \"r\"(NCW * 32) : \"memory\");\n"
   "          if (warp >= 2) continue;\n"
   "#pragma unroll\n"
   "          for (int r = 0; r < 4; ++r) acc[rr][0][0][r] += cb[r * 32 + lane];\n"
   "          ti = ((hk & 3) - 1) * 2 + (warp & 1);\n"
   "        }\n"
   "      }\n"
   "      if (MODE == 1 || (FUSED && !cph)) {", 1),
  ("  p1.wpair = (int)((fuse >> 40) & 1);", "  p1.wpair = (int)((fuse >> 40) & 1);\n  p1.hk2 = (int)((fuse >> 41) & 1);", 2),
]
for _o, _n, _c in _HK2_EDITS:
  assert MOE_CUDA_SRC.count(_o) == _c, (_o[:60], MOE_CUDA_SRC.count(_o))
  MOE_CUDA_SRC = MOE_CUDA_SRC.replace(_o, _n)
def _build():
  return load_inline(name="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16_v2e_pw219_hk2", cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC, functions=["init_all", "forward", "route", "experts", "experts_pnf"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)
HK2_ON = True
HK2_TOKENS = (2, 16)
_HK2_PARENT_PICK = _moe_layer_pick
def _moe_layer_pick(tokens, full_layer=False):
  c1, c2, g1, g2, fuse = _HK2_PARENT_PICK(tokens, full_layer)
  if HK2_ON and HK2_TOKENS[0] <= tokens <= HK2_TOKENS[1] and c1 in (15, 16, 17) and c2 == c1 and fuse >= 0:
    fuse |= 1 << 41
  return c1, c2, g1, g2, fuse

# ---- cc-layer 282: pre-expert RMSNorm's 1 / rms on gate/up's FP32 accumulators at 2..32 tokens (ruling C6) ----
PRE_NORM_FUSEM = True
PNFM8 = True
PNFM16 = True
_PNF16_EDITS = [
  ("  float rp[(FU && BT <= 8) ? PNF_MAXP : 1];\n  float rt[(FU && BT <= 8) ? PNF_MAXM : 1];\n",
   "  float rp[(FU && BT <= 16) ? PNF_MAXP : 1];\n  float rt[(FU && BT <= 16) ? PNF_MAXM : 1];\n", 1),
  ("    if constexpr (FUSED && BT <= 8) {\n      if (p.xss) {\n",
   "    if constexpr (FUSED && BT <= 16) {\n      if (p.xss) {\n", 1),
  ("        const bool pnf = FUSED && BT <= 8 && p.xss != nullptr;\n",
   "        const bool pnf = FUSED && BT <= 16 && p.xss != nullptr;\n", 1),
  ("TORCH_CHECK(!p.xss || (mode == 3 && cfg == 15 && p.fastsf && ",
   "TORCH_CHECK(!p.xss || (mode == 3 && (cfg == 15 || cfg == 16) && p.fastsf && ", 1),
]
for _o, _n, _c in _PNF16_EDITS:
  assert MOE_CUDA_SRC.count(_o) == _c, (_o[:60], MOE_CUDA_SRC.count(_o))
  MOE_CUDA_SRC = MOE_CUDA_SRC.replace(_o, _n)
def _build():
  return load_inline(name="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16_v2e_pw219_hk2_pnf16", cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC, functions=["init_all", "forward", "route", "experts", "experts_pnf"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)
def _pnfm_ok(tokens, state, lane, direct1, full_layer):
  hi = PNFM_MAX_TOKENS if PNFM16 else 8
  if not (PRE_NORM_FUSEM and lane and not direct1 and (2 if PNFM8 else PNFM_MIN_TOKENS) <= tokens <= hi and tokens <= POOL_PRIORITY_MIN_TOKENS and tokens <= CLUSTER_BOUNDARY_MAX_TOKENS and tokens * TOP_K <= PNF_MAXP_HOST and state.get("boundary") is not None and not ROUTER_FIRST):
    return False
  c1, c2, _, _, fuse = _moe_layer_pick(tokens, full_layer)
  cfgs = (15, 16) if PNFM16 else (15,)
  return bool(state["moe"]["fast"] and tokens > 1 and (fuse & 2) and (fuse & 128) and (fuse & 16384) and c1 in cfgs and c2 == c1 and not (fuse & 4) and not (fuse & 64))
PNFM_TC = [(2, 8, "w1z", _PNFM_W1Z), (9, 16, "w1z", POOL16_W1Z), (17, 32, "px", _PX_POOL)]

# cc-moe 204 KROT: cc-layer 282-pnf fe839a0e byte for byte above this line. Per-item K-stage rotation in the MoE queue producers at 2..256 tokens.
_KROT_EDITS = [
  ('  int hk2;\n  int xst;',
   '  int hk2;\n  int krot;\n  int xst;', 1),
  ('          for (int k2 = 0; k2 < pf3; ++k2) {\n            uint64_t* bar = &sm.full[k2];\n            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + pnt3 * SU * BK * 2));\n',
   '          const int kr3 = p.krot == 1 ? prb3 : (p.krot == 2 ? prb3 + 3 * (pt03 / BT) : 0);\n          for (int k2 = 0; k2 < pf3; ++k2) {\n            const int kq = (k2 + kr3) & (NKS - 1);\n            uint64_t* bar = &sm.full[k2];\n            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + pnt3 * SU * BK * 2));\n', 1),
  ('              { if (wpr && nu == SU) { if (!(w4 & 1)) tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * k2) * UB, 2 * UB, bar); }\n                else tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + k2 * SU) * UB, nu * UB, bar); }\n',
   '              { if (wpr && nu == SU) { if (!(w4 & 1)) tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UB, 2 * UB, bar); }\n                else tma_load(&sm.wb[k2][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UB, nu * UB, bar); }\n', 1),
  ('      const int nt = it.nt;\n      int nxt = 0, nph = ph;\n',
   "      const int nt = it.nt;\n      // cc-moe 203: items of one token block start at different K stages, so the CTAs sharing its x rows\n      // don't all read the same lines at once (same stages summed, in another order)\n      const int kr = p.krot == 1 ? it.rb : (p.krot == 2 ? it.rb + 3 * (it.t0 / BT) : 0);\n      int nxt = 0, nph = ph;\n", 1),
  ("        for (int ks = 0; ks < NKS / 2; ++ks) {\n          if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n          uint64_t* bar = &sm.full[slot];\n          if (lane == 0) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16) | (hfl << 17), it.rb, it.t0, it.nt);\n            mbar_expect_tx(bar, (uint32_t)(SU * UB + 2 * nt * SU * BK * 2));\n          }\n          __syncwarp();\n          if (lane < 4 * SU) {  // lane = (stage kk, unit u, codes | scales) of the half's two tiles\n            const int kk = lane / (2 * SU), u = (lane >> 1) % SU;\n            const unsigned char* us = wsrc + (size_t)((2 * ks + kk) * SU + u) * UB;\n            if constexpr (S5) {\n              uint4* ud = &sm.wb[slot][0][0][0] + u * UQ;\n              if (lane & 1) tma_load(ud + 512 + kk * (S5H / 16), us + 8192 + hb * S5H, S5H, bar);\n              else tma_load(ud + kk * 256, us + hb * 4096, 4096, bar);\n            } else {\n              if (lane & 1) tma_load(&sm.wb[slot][0][u][512 + kk * 32], us + 8192 + hb * 512, 512, bar);\n              else tma_load(&sm.wb[slot][0][u][kk * 256], us + hb * 4096, 4096, bar);\n            }\n          }\n          if (xl) tma_load(&sm.x[slot][lane][0], xsrc + (2 * ks + lane / HB) * SU * BK, SU * BK * 2, bar);\n",
   "        for (int ks = 0; ks < NKS / 2; ++ks) {\n          if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n          const int kp = (ks + kr) & (NKS / 2 - 1);\n          uint64_t* bar = &sm.full[slot];\n          if (lane == 0) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16) | (hfl << 17), it.rb, it.t0, it.nt);\n            mbar_expect_tx(bar, (uint32_t)(SU * UB + 2 * nt * SU * BK * 2));\n          }\n          __syncwarp();\n          if (lane < 4 * SU) {  // lane = (stage kk, unit u, codes | scales) of the half's two tiles\n            const int kk = lane / (2 * SU), u = (lane >> 1) % SU;\n            const unsigned char* us = wsrc + (size_t)((2 * kp + kk) * SU + u) * UB;\n            if constexpr (S5) {\n              uint4* ud = &sm.wb[slot][0][0][0] + u * UQ;\n              if (lane & 1) tma_load(ud + 512 + kk * (S5H / 16), us + 8192 + hb * S5H, S5H, bar);\n              else tma_load(ud + kk * 256, us + hb * 4096, 4096, bar);\n            } else {\n              if (lane & 1) tma_load(&sm.wb[slot][0][u][512 + kk * 32], us + 8192 + hb * 512, 512, bar);\n              else tma_load(&sm.wb[slot][0][u][kk * 256], us + hb * 4096, 4096, bar);\n            }\n          }\n          if (xl) tma_load(&sm.x[slot][lane][0], xsrc + (2 * kp + lane / HB) * SU * BK, SU * BK * 2, bar);\n", 1),
  ('      for (int ks = 0; ks < NKS; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n        uint64_t* bar = &sm.full[slot];\n        if (lane == 0 && s < pf3 && (p.fuse_final & 1048576)) {   \n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4)\n            { if (wpr) { if (!(w4 & 1)) tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UB, 2 * UB, bar); }\n              else tma_load(&sm.wb[slot][w4][0][0] + (SU / 2) * UQ, wsrc + ((size_t)w4 * KST + ks * SU + SU / 2) * UB, (SU - SU / 2) * UB, bar); }\n        }\n        if (lane == 0 && s >= pf3) {   \n          if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16), it.rb, it.t0, it.nt);\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wpr) {\n              if (!(w4 & 1)) {\n                if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UB, 2 * UB, bar, pol_first);\n                else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UB, 2 * UB, bar);\n              }\n            }\n            else if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UB, SU * UB, bar);\n          }\n        }\n        if (lane < nt) {\n          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar, pol_last);\n          else tma_load(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar);\n        }\n',
   '      for (int ks = 0; ks < NKS; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n        const int kq = (ks + kr) & (NKS - 1);\n        uint64_t* bar = &sm.full[slot];\n        if (lane == 0 && s < pf3 && (p.fuse_final & 1048576)) {   \n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4)\n            { if (wpr) { if (!(w4 & 1)) tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UB, 2 * UB, bar); }\n              else tma_load(&sm.wb[slot][w4][0][0] + (SU / 2) * UQ, wsrc + ((size_t)w4 * KST + kq * SU + SU / 2) * UB, (SU - SU / 2) * UB, bar); }\n        }\n        if (lane == 0 && s >= pf3) {   \n          if (ks == 0) sm.qit[slot] = make_int4(it.e | (ph << 16), it.rb, it.t0, it.nt);\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wpr) {\n              if (!(w4 & 1)) {\n                if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UB, 2 * UB, bar, pol_first);\n                else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UB, 2 * UB, bar);\n              }\n            }\n            else if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UB, SU * UB, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UB, SU * UB, bar);\n          }\n        }\n        if (lane < nt) {\n          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);\n          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);\n        }\n', 1),
  ('  p1.wpair = (int)((fuse >> 40) & 1);',
   '  p1.wpair = (int)((fuse >> 40) & 1);\n  p1.krot = (int)((fuse >> 45) & 3);', 2),
  ('          sm.qit[0] = make_int4(it.e, it.rb, it.t0, it.nt);\n          for (int k = 0; k < pre; ++k) {\n            uint64_t* bar = &sm.full[k];\n            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + it.nt * SU * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4) {\n              if (wpr) {\n                if (!(w4 & 1)) {\n                  if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * k) * UNIT, 2 * UNIT, bar, pol_first);\n                  else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * k) * UNIT, 2 * UNIT, bar);\n                }\n              }\n              else if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar, pol_first);\n              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + k * SU) * UNIT, SU * UNIT, bar);\n            }\n          }\n        }\n      }\n',
   '          sm.qit[0] = make_int4(it.e, it.rb, it.t0, it.nt);\n          const int krp = p.krot == 1 ? it.rb : (p.krot == 2 ? it.rb + 3 * (it.t0 / BT) : 0);\n          for (int k = 0; k < pre; ++k) {\n            const int kq = (k + krp) & (NKS - 1);\n            uint64_t* bar = &sm.full[k];\n            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + it.nt * SU * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < NW / 4; ++w4) {\n              if (wpr) {\n                if (!(w4 & 1)) {\n                  if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UNIT, 2 * UNIT, bar, pol_first);\n                  else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UNIT, 2 * UNIT, bar);\n                }\n              }\n              else if (wfirst) tma_load_h(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UNIT, SU * UNIT, bar, pol_first);\n              else tma_load(&sm.wb[k][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UNIT, SU * UNIT, bar);\n            }\n          }\n        }\n      }\n', 1),
  ('      const int nt = it.nt;\n      int nxt = totalq;\n      const int nsl = hh ? NKS / 2 : NKS;   \n',
   '      const int nt = it.nt;\n      int nxt = totalq;\n      const int nsl = hh ? NKS / 2 : NKS;   \n      const int kr = p.krot == 1 ? it.rb : (p.krot == 2 ? it.rb + 3 * (it.t0 / BT) : 0);\n', 1),
  ('      for (int ks = 0; ks < nsl; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n        uint64_t* bar = &sm.full[slot];\n        if (HALF && hh) {\n           \n          if (lane == 0) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (hh << 16), it.rb, it.t0, it.nt);\n            mbar_expect_tx(bar, (uint32_t)(2 * UNIT + 2 * nt * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < 2; ++w4) {\n              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * (wpr ? 2 : 1) * UNIT, UNIT, bar, pol_first);\n              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * ks + w4) * (wpr ? 2 : 1) * UNIT, UNIT, bar);\n            }\n          }\n          if (lane < nt) {\n#pragma unroll\n            for (int h2 = 0; h2 < 2; ++h2) {\n              if (l2h) tma_load_h(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * ks + h2) * BK, BK * 2, bar, pol_last);\n              else tma_load(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * ks + h2) * BK, BK * 2, bar);\n            }\n          }\n        } else {\n        if (lane == 0 && s >= pre) {\n          if (ks == 0) sm.qit[slot] = make_int4(it.e, it.rb, it.t0, it.nt);\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wpr) {\n              if (!(w4 & 1)) {\n                if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UNIT, 2 * UNIT, bar, pol_first);\n                else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * ks) * UNIT, 2 * UNIT, bar);\n              }\n            }\n            else if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + ks * SU) * UNIT, SU * UNIT, bar);\n          }\n        }\n        if (lane < nt) {\n          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar, pol_last);\n          else tma_load(&sm.x[slot][lane][0], xsrc + ks * SU * BK, SU * BK * 2, bar);\n        }\n        if (BT > 32 && lane + 32 < nt) tma_load(&sm.x[slot][lane + 32][0], xsrc2 + ks * SU * BK, SU * BK * 2, bar);\n        }\n',
   '      for (int ks = 0; ks < nsl; ++ks) {\n        if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n        const int kq = (ks + kr) & (NKS - 1), kp = (ks + kr) & (NKS / 2 - 1);\n        uint64_t* bar = &sm.full[slot];\n        if (HALF && hh) {\n           \n          if (lane == 0) {\n            if (ks == 0) sm.qit[slot] = make_int4(it.e | (hh << 16), it.rb, it.t0, it.nt);\n            mbar_expect_tx(bar, (uint32_t)(2 * UNIT + 2 * nt * BK * 2));\n#pragma unroll\n            for (int w4 = 0; w4 < 2; ++w4) {\n              if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * kp + w4) * (wpr ? 2 : 1) * UNIT, UNIT, bar, pol_first);\n              else tma_load(&sm.wb[slot][w4][0][0], wsrc + (size_t)(2 * kp + w4) * (wpr ? 2 : 1) * UNIT, UNIT, bar);\n            }\n          }\n          if (lane < nt) {\n#pragma unroll\n            for (int h2 = 0; h2 < 2; ++h2) {\n              if (l2h) tma_load_h(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * kp + h2) * BK, BK * 2, bar, pol_last);\n              else tma_load(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * kp + h2) * BK, BK * 2, bar);\n            }\n          }\n        } else {\n        if (lane == 0 && s >= pre) {\n          if (ks == 0) sm.qit[slot] = make_int4(it.e, it.rb, it.t0, it.nt);\n          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n#pragma unroll\n          for (int w4 = 0; w4 < NW / 4; ++w4) {\n            if (wpr) {\n              if (!(w4 & 1)) {\n                if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UNIT, 2 * UNIT, bar, pol_first);\n                else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + 2 * kq) * UNIT, 2 * UNIT, bar);\n              }\n            }\n            else if (wfirst) tma_load_h(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UNIT, SU * UNIT, bar, pol_first);\n            else tma_load(&sm.wb[slot][w4][0][0], wsrc + ((size_t)w4 * KST + kq * SU) * UNIT, SU * UNIT, bar);\n          }\n        }\n        if (lane < nt) {\n          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);\n          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);\n        }\n        if (BT > 32 && lane + 32 < nt) tma_load(&sm.x[slot][lane + 32][0], xsrc2 + kq * SU * BK, SU * BK * 2, bar);\n        }\n', 1),
]
for _o, _n, _c in _KROT_EDITS:
  assert MOE_CUDA_SRC.count(_o) == _c, (_o[:60], MOE_CUDA_SRC.count(_o))
  MOE_CUDA_SRC = MOE_CUDA_SRC.replace(_o, _n)
def _build():
  return load_inline(name="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16_v2e_pw219_hk2_pnf16_krotv", cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC, functions=["init_all", "forward", "route", "experts", "experts_pnf"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)
KROT_MODE = 1
KROT_TOKENS = (2, 256)
_KROT_PARENT_PICK = _moe_layer_pick
def _moe_layer_pick(tokens, full_layer=False):
  c1, c2, g1, g2, fuse = _KROT_PARENT_PICK(tokens, full_layer)
  if KROT_MODE and KROT_TOKENS[0] <= tokens <= KROT_TOKENS[1] and fuse >= 0:
    fuse |= KROT_MODE << 45
  return c1, c2, g1, g2, fuse

# cc-moe 207 SMI16: cc-moe-204-krotv 3b5887c1 (P103 + KROT) byte for byte above this line. Stage-major inter in the fused MoE, 9..16 tokens.
_SMI_EDITS = [
  ('  int krot;\n  int xst;',
   '  int krot;\n  int smi;\n  int xst;', 1),
  ('                p.inter[(size_t)(cur.t0 + tok) * NOUT + col] = __float2bfloat16_rn(v);\n',
   "                if (FUSED && p.smi)  // cc-moe 206: [stage][pair][SU * BK + 8], the down ring's x rows\n                  p.inter[((size_t)(col / (SU * BK)) * (p.M * p.topk) + cur.t0 + tok) * (SU * BK + 8) + col % (SU * BK)] = __float2bfloat16_rn(v);\n                else p.inter[(size_t)(cur.t0 + tok) * NOUT + col] = __float2bfloat16_rn(v);\n", 1),
  ('            mbar_expect_tx(bar, (uint32_t)(SU * UB + 2 * nt * SU * BK * 2));\n',
   '            mbar_expect_tx(bar, (uint32_t)(SU * UB + 2 * nt * (p.smi ? SU * BK + 8 : SU * BK) * 2));\n', 1),
  ('          if (xl) tma_load(&sm.x[slot][lane][0], xsrc + (2 * kp + lane / HB) * SU * BK, SU * BK * 2, bar);\n',
   '          if (p.smi) {\n            if (lane == 0 || lane == HB) tma_load(&sm.x[slot][lane][0], p.inter + ((size_t)(2 * kp + lane / HB) * (p.M * p.topk) + it.t0) * (SU * BK + 8), nt * (SU * BK + 8) * 2, bar);\n          } else if (xl) tma_load(&sm.x[slot][lane][0], xsrc + (2 * kp + lane / HB) * SU * BK, SU * BK * 2, bar);\n', 1),
  ('          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * SU * BK * 2));\n',
   '          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * ((ph && p.smi) ? SU * BK + 8 : SU * BK) * 2));\n', 1),
  ('        if (lane < nt) {\n          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);\n          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);\n        }\n        if (ks == NKS - 1) {\n          nxt = take(ph);',
   '        if (ph && p.smi) {\n          if (lane == 0) tma_load(&sm.x[slot][0][0], p.inter + ((size_t)(kq) * (p.M * p.topk) + it.t0) * (SU * BK + 8), nt * (SU * BK + 8) * 2, bar);\n        } else if (lane < nt) {\n          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);\n          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);\n        }\n        if (ks == NKS - 1) {\n          nxt = take(ph);', 1),
  ('  auto inter = torch::empty({(int64_t)MK, mk::NOUT}, x.options());\n',
   '  auto inter = torch::empty({(int64_t)MK, ((fuse >> 50) & 1) ? 4160 : mk::NOUT}, x.options());  // 4160 >= (KD / (SU * BK)) * (SU * BK + 8)\n', 2),
  ('  p1.krot = (int)((fuse >> 45) & 3);\n',
   '  p1.krot = (int)((fuse >> 45) & 3);\n  p1.smi = (int)((fuse >> 50) & 1);\n', 2),
  ('  const bool fused = fused15 || fused44;\n',
   '  const bool fused = fused15 || fused44;\n  if (!fused15) p1.smi = 0;\n', 2),
]
for _o, _n, _c in _SMI_EDITS:
  assert MOE_CUDA_SRC.count(_o) == _c, (_o[:60], MOE_CUDA_SRC.count(_o))
  MOE_CUDA_SRC = MOE_CUDA_SRC.replace(_o, _n)
def _build():
  return load_inline(name="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16_v2e_pw219_hk2_pnf16_krotv_smi", cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC, functions=["init_all", "forward", "route", "experts", "experts_pnf"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)
SMI_ON = True
SMI_TOKENS = (9, 16)
_SMI_PARENT_PICK = _moe_layer_pick
def _moe_layer_pick(tokens, full_layer=False):
  c1, c2, g1, g2, fuse = _SMI_PARENT_PICK(tokens, full_layer)
  if SMI_ON and SMI_TOKENS[0] <= tokens <= SMI_TOKENS[1] and c1 in (15, 16, 17) and c2 == c1 and fuse >= 0:
    fuse |= 1 << 50
  return c1, c2, g1, g2, fuse

# ---- cc-mega 009: PSUM, the 9..32-token unpooler's split-K sum moved into the second boundary; QEX (qkv EXG 0) ----
# PSUM: at 9..32 tokens the W1Z unpooler (cs 2) ends with a cluster split-K epilogue (DSMEM stores of each rank's FP32
# partial, a cluster barrier, the owner's sum, RNE to BF16) that costs ~1.0 us at 16 tokens and ~1.65 at 32 (008s
# #7166 knockouts) right on the critical path. With PSUM each CTA instead stores its FP32 partial (acc + exceptions, the
# exact values it would push over DSMEM) to a per-call [CS][T][8192] buffer and exits; the cluster boundary that reads
# the unpooler's output sums the CS partials in rank order 0..CS-1 from 0.f, rounds to BF16 with the same RNE, and goes
# on unchanged. Same products, same FP32 sum order, same single rounding: bit-identical output. The buffer is a
# per-call torch.empty (graph-pool scratch, like every intermediate), fully written before it is read.
# QEX: the qkv GEMM (the call's first kernel, x cold in DRAM) takes its exceptions in step with the x ring (EXG 0)
# instead of reading x from global per exception (EXG 1). Exact (008t #7170: bit-identical, qkv16 -0.57 us, qkv8 -0.17).
PSUM_ON = 1
PSUM_LO, PSUM_HI = 9, 32
QEX_ON = 1
_PSUM_EPI = r'''
#if PSUM
    if (warp < NWG * 4) {
        const int wg = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
        float* const wsr = reinterpret_cast<float*>(outp) + (size_t)rank * M * N;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = wg * 64 + w * 16 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < TOKN / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int tok = 8 * j + 2 * t + e;
                    if (tok < mt) wsr[(size_t)tok * N + row0 + row] = acc[4 * j + 2 * h + e] + exct[row * TPX + tok];
                }
            }
        }
    }
    return;
#endif
'''
_PSUM_KERNELS = {}


def _psum_w1z_src():
    src = _W1ZSRC
    for old, new in (("#define EXG {EXG}\n", "#define EXG {EXG}\n#define PSUM 1\n"),
                     ("    __syncthreads();  // exct complete\n", "    __syncthreads();  // exct complete\n" + _PSUM_EPI)):
        assert src.count(old) == 1, ("psum anchor", old)
        src = src.replace(old, new)
    return src


def _psum_kernel(tokn, cs, ns, ecap, occ, sb, pp, pf):
    key = (tokn, cs, ns, ecap, occ, W1Z_KG, sb, ZD, W1Z_EXG if tokn <= W1Z_EXG_MAX_M else 0)
    k = _PSUM_KERNELS.get((pp, pf) + key)
    if k is None:
        src = _psum_w1z_src().replace("{WGMMA}", _w1z_wgmma_src(tokn))
        for name, val in zip(("TOKN", "CS", "NS", "ECAP", "OCC", "KG", "SB", "ZD", "EXG"), key):
            src = src.replace("{" + name + "}", str(int(val)))
        src = _pdl_src(src)
        if pp > 0:
            src = _pww_source(src, pp)
            if pf > 0:
                assert src.count(_PWW_ISSUE) == 1
                src = "#define PWWF %d\n" % pf + src.replace(_PWW_ISSUE, _PWWF_ISSUE)
        mod = cupy.RawModule(code=src, options=("-std=c++17", "-arch=sm_90a"))
        kk = mod.get_function("w1zgemm")
        kk.max_dynamic_shared_size_bytes = _w1z_smem(tokn, cs, ns, ecap, W1Z_KG, sb)
        fn = kk.kernel if isinstance(kk, cupy.RawKernel) else kk
        _PSUM_KERNELS[(pp, pf) + key] = k = (kk, int(fn.ptr))
    return k


def _psum_pick(state, m, n, k):
    g = state.get("w1z", {}).get("unpooler")
    if g is None or n != g["n"] or k != g["k"]:
        return None
    p = next((p for lo, hi, p in W1Z["unpooler"] if lo <= m <= hi), None)
    if p is None or p["cs"] < 2:
        return None
    exc = g["exc"].get(p["cs"])
    if exc is None or exc[1] > p["ecap"] or not _w1z_ok(p, m, n, k):
        return None
    pp = next((pp for lo, hi, pp in PWW.get("unpooler", ()) if lo <= m <= hi), 0)
    pf = next((f for lo, hi, f in PWWF.get("unpooler", ()) if lo <= m <= hi), 0) if pp > 0 else 0
    if pp > p["ns"]:
        return None
    return g, p, pp, pf, exc


def _psum_unpooler(x, state):
    m, k = x.shape
    n = HIDDEN
    r = _psum_pick(state, m, n, k)
    if r is None or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    g, p, pp, pf, exc = r
    (off, pos, val), _ = exc
    tokn = ((m + 7) // 8) * 8
    cs, ns, ecap, occ = p["cs"], p["ns"], p["ecap"], p["occ"]
    sb = _w1z_sb(p, m, n, k)
    kern = _psum_kernel(tokn, cs, ns, ecap, occ, sb, pp, pf)
    ws = torch.empty((cs, m, n), dtype=torch.float32, device=x.device)
    tbuf, taddr = _tmap_x(x.data_ptr(), k, m, k * 2, 64, tokn)
    ptrs = [ctypes.c_uint64(t.data_ptr()) for t in (ws, g["wz"], g["e0"], off, pos, val)]
    ints = [ctypes.c_int32(v) for v in (m, n, k)]
    xgp = ctypes.c_uint64(x.data_ptr())
    params = (ctypes.c_void_p * 11)(taddr, *[ctypes.addressof(v) for v in ptrs + ints + [xgp]])
    _w1z_launch(kern, (n // 64) * cs, 192, _w1z_smem(tokn, cs, ns, ecap, sb=sb), params)
    del tbuf
    return ws


_PSUM_BND_OLD = ("        if (c0 < br_cols) bv = *reinterpret_cast<const uint2*>(br + (size_t)row * br_cols + c0);\n"
                 "        float b[4] = {bf(bv.x & 0xffff), bf(bv.x >> 16), bf(bv.y & 0xffff), bf(bv.y >> 16)};\n")
_PSUM_BND_NEW = r'''        float b[4];
        {
            float4 ps4[PCS];
#pragma unroll
            for (int v = 0; v < PCS; ++v)
                ps4[v] = *reinterpret_cast<const float4*>(psum + ((size_t)v * psum_t + row) * 8192 + c0);
            float sx = 0.f, sy = 0.f, sz = 0.f, sw = 0.f;
#pragma unroll
            for (int v = 0; v < PCS; ++v) { sx += ps4[v].x; sy += ps4[v].y; sz += ps4[v].z; sw += ps4[v].w; }
            b[0] = bf(to_bf(sx)); b[1] = bf(to_bf(sy)); b[2] = bf(to_bf(sz)); b[3] = bf(to_bf(sw));
        }
'''
_PSUM_BND_SIG_OLD = "         float* __restrict__ out_h32, int write_f32, float inv_temp, float* __restrict__ zss, int zst,\n         int fuse)\n"
_PSUM_BND_SIG_NEW = ("         float* __restrict__ out_h32, int write_f32, float inv_temp, float* __restrict__ zss, int zst,\n"
                     "         int fuse, const float* __restrict__ psum, int psum_t)\n")
_PSUM_BND = {}


def _psum_boundary_kernel(cs):
    k = _PSUM_BND.get(cs)
    if k is None:
        src = _BOUNDARY_SRC
        for old, new in ((_PSUM_BND_OLD, _PSUM_BND_NEW), (_PSUM_BND_SIG_OLD, _PSUM_BND_SIG_NEW),
                         ("\nboundary(const float* __restrict__ stream", "\nboundary_psum(const float* __restrict__ stream")):
            assert src.count(old) == 1, ("psum boundary anchor", old[:60])
            src = src.replace(old, new)
        src = "#define PCS %d\n" % cs + src
        k = _PSUM_BND[cs] = _PDLKernel(cupy.RawKernel(src, "boundary_psum", options=("--std=c++17",)))
        k.compile()
    return k


_PSUM_PARENT_LINEAR = _linear


def _linear(x, w, name, state, cnt="gemm_cnt"):
    if PSUM_ON and name == "unpooler" and PSUM_LO <= x.shape[0] <= PSUM_HI and x.dim() == 2 and w.shape[0] == HIDDEN:
        ws = _psum_unpooler(x, state)
        if ws is not None:
            return ws
    return _PSUM_PARENT_LINEAR(x, w, name, state, cnt)


_PSUM_PARENT_BOUNDARY = _boundary


def _boundary(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols, has_gpost, write_f32, state, zss=None, zst=1):
    if br.dtype == torch.float32 and br.dim() == 3:  # PSUM partials [CS][T][8192] from _psum_unpooler
        tokens = stream.shape[0]
        assert br_cols == HIDDEN and br.shape[1] == tokens and br.shape[2] == HIDDEN and zss is None
        assert tokens <= CLUSTER_BOUNDARY_MAX_TOKENS and state.get("boundary") is not None
        kern = _psum_boundary_kernel(int(br.shape[0]))
        with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            kern((tokens * 8,), (256,), (np.uint64(stream.data_ptr()), np.uint64(br.data_ptr()), np.int32(br_cols),
                                         np.uint64(gate.data_ptr()), np.uint64(gpost.data_ptr()), np.int32(has_gpost),
                                         np.uint64(wnext.data_ptr()), np.uint64(out_stream.data_ptr()),
                                         np.uint64(out_h.data_ptr()), np.uint64(out_h32.data_ptr()), np.int32(write_f32),
                                         np.float32(1.0 / RESIDUAL_TEMPERATURE), np.uint64(0), np.int32(zst),
                                         np.int32(BND_FUSE), np.uint64(br.data_ptr()), np.int32(tokens)))
        return
    return _PSUM_PARENT_BOUNDARY(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols, has_gpost, write_f32, state, zss, zst)


_QEX_PARENT_W1Z_KERNEL = _w1z_kernel


def _w1z_kernel(tokn, cs, ns, ecap, occ, kg=W1Z_KG, sb=0, qpd=0):
    global W1Z_EXG_MAX_M
    if QEX_ON and qpd:  # qpd != 0 only for qkv_gate / qkv_gate_sw (_qpd_for)
        saved = W1Z_EXG_MAX_M
        W1Z_EXG_MAX_M = 0
        try:
            return _QEX_PARENT_W1Z_KERNEL(tokn, cs, ns, ecap, occ, kg, sb, qpd)
        finally:
            W1Z_EXG_MAX_M = saved
    return _QEX_PARENT_W1Z_KERNEL(tokn, cs, ns, ecap, occ, kg, sb, qpd)


_PSUM_PARENT_PREPARE = prepare


def prepare(weights):
    state = _PSUM_PARENT_PREPARE(weights)
    if state.get("boundary") is not None:
        g = state.get("w1z", {}).get("unpooler")
        if g is not None:
            for m in range(PSUM_LO, PSUM_HI + 1, 8):
                r = _psum_pick(state, m, g["n"], g["k"])
                if r is not None:
                    _, p, pp, pf, _ = r
                    _psum_kernel((m + 7) // 8 * 8, p["cs"], p["ns"], p["ecap"], p["occ"], _w1z_sb(p, m, g["n"], g["k"]), pp, pf)
                    _psum_boundary_kernel(p["cs"])
    return state

# cx-moe: publication-cost control only. Every original dependency wait stays.
# No dependent kernel reads the new completion counters in this build.
_HP_BASE_SRC = MOE_CUDA_SRC
_HP_PARENT_PREPARE = prepare
_HP_PARENT_KERNEL = kernel_fn
_HP_PARENT_PICK = _moe_layer_pick
_HP_MODE = [2]
_HP_BIT = 1 << 47  # 41..42 HK2; 43..44 diagnostic; 45..46 NW8; 48 readiness.

_HP_EDITS = [
    ('  int wpair;\n', '  int wpair;\n  int hpub;\n', 1),
    ('  p1.wpair = (int)((fuse >> 40) & 1);\n',
     '  p1.wpair = (int)((fuse >> 40) & 1);\n'
     '  p1.hpub = (int)((fuse >> 47) & 1);\n'
     '  if (p1.hpub) {\n'
     '    TORCH_CHECK(M > 64 && M <= 256 && fastsf == 1 && ovl &&\n'
     '                cfg1 == 50 && cfg2 == 50 &&\n'
     '                !(fuse & 536870912), "publication-only separate verify guard");\n'
     '    p1.pub1 = 0;  // writers synchronize; GPU acq_rel publication per warp\n'
     '  }\n', 2),
    ('  if (!fused) p1.gdone = nullptr;\n',
     '  if (!fused && !p1.hpub) p1.gdone = nullptr;\n', 2),
    ('  mk::GemmParams p2 = p1;\n',
     '  mk::GemmParams p2 = p1;\n'
     '  if (p1.hpub) { p2.gdone = nullptr; p2.hpub = 0; }\n', 2),
    ('            if (lane == 0) atomicAdd(p.gdone + cur.e, RPW * cur.nt);\n',
     '            if (lane == 0) {\n'
     '              if (p.hpub) {\n'
     '                unsigned prior;\n'
     '                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\\n"\n'
     '                    : "=r"(prior) : "l"(p.gdone + cur.e), "r"((unsigned)(RPW * cur.nt)) : "memory");\n'
     '              } else atomicAdd(p.gdone + cur.e, RPW * cur.nt);\n'
     '            }\n', 1),
]

def _hp_source():
    src = _HP_BASE_SRC
    for old, new, count in _HP_EDITS:
        assert src.count(old) == count, (old[:70], src.count(old), count)
        src = src.replace(old, new)
    return src.replace('namespace mk {', 'namespace cxhp {').replace('mk::', 'cxhp::')

def _hp_build():
    return load_inline(
        name='cx_layer_verify_publication_fullwait_v1',
        cpp_sources=MOE_CPP_SRC, cuda_sources=_hp_source(),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

def prepare(weights):
    state = _HP_PARENT_PREPARE(weights)
    mod = _hp_build()
    print('[cxhp] ' + mod.init_all(), flush=True)
    state['moe']['hp_mod'] = _PWMod(mod, state['moe'])
    return state

def _moe_layer_pick(tokens, full_layer=False):
    c1, c2, g1, g2, fuse = _HP_PARENT_PICK(tokens, full_layer)
    mode = _HP_MODE[0]
    if mode >= 1 and 64 < tokens <= 256 and c1 in (50, 51, 52) and c2 in (50, 51, 52):
        # NW16 cfg51 exists only for the fused kernel. Separate cfg50 is NW8.
        c1, c2 = (50 if c1 == 51 else c1), (50 if c2 == 51 else c2)
        fuse &= ~MOE_FUSE44
        if mode == 2:
            fuse |= 128 | _HP_BIT
        else:
            fuse &= ~128
    return c1, c2, g1, g2, fuse

def _hp_run(data, state, mode):
    old = _HP_MODE[0]
    _HP_MODE[0] = mode
    try:
        if mode >= 0:
            m = dict(state['moe'])
            m['mod'] = m['hp_mod']
            state = dict(state, moe=m)
        return _HP_PARENT_KERNEL(data, state)
    finally:
        _HP_MODE[0] = old

def kernel_fn(data, state):
    return _hp_run(data, state, 2)

# Court C2: one-shot GPU release/acquire, miss -> full wait, final join,
# then finalizer resets every handoff counter after all readers have finished.
_HR_BIT = 1 << 48
_HR_PUB_SOURCE = _hp_source
_HR_PUB_PICK = _moe_layer_pick
_HR_PUB_PREPARE = prepare
_HR_PUB_RUN = _hp_run
_HR_EDITS = [
    ('  int hpub;\n', '  int hpub;\n  int hready;\n', 1),
    ('  p1.hpub = (int)((fuse >> 47) & 1);\n',
     '  p1.hpub = (int)((fuse >> 47) & 1);\n'
     '  p1.hready = (int)((fuse >> 48) & 1);\n'
     '  TORCH_CHECK(!p1.hready || p1.hpub, "ready mode requires publication");\n', 2),
    ('  if (p1.hpub) { p2.gdone = nullptr; p2.hpub = 0; }\n',
     '  if (p1.hpub) { p2.gdone = p1.hready ? gdone : nullptr; p2.hpub = 0; }\n', 2),
    ('                                __nv_bfloat16* __restrict__ out, int topk) {\n',
     '                                __nv_bfloat16* __restrict__ out, int topk, int* hclear, int nexp) {\n', 1),
    ('  pdl_wait();\n  if (!fte) pdl_trigger();\n',
     '  pdl_wait();\n'
     '  // Full down-grid join: no reader or publisher can still touch these counters.\n'
     '  if (hclear && blockIdx.x == 0 && blockIdx.y == 0)\n'
     '    for (int e = threadIdx.x; e < nexp; e += blockDim.x) hclear[e] = 0;\n'
     '  if (!fte) pdl_trigger();\n', 1),
    ('(const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk);\n',
     '(const int*)pair_of, (const float*)topw.data_ptr<float>(), outp, topk, p1.hpub ? gdone : nullptr, (int)nexp);\n', 3),
]

_HR_PRODUCER_EDITS = [
    ('    int pre = 0;\n', '    int pre = 0;\n    bool hp_joined = false;\n', 1),
    ('      pdl_wait();\n',
     '      if (!p.hready) { pdl_wait(); hp_joined = true; }\n', 1),
    ('      if (MODE == 2 && p.gdone && it.e != e_ready) {\n',
     '      if (MODE == 2 && p.hready && !hp_joined && it.e != e_ready) {\n'
     '        const int need = p.rt1 * (sm.off[it.e + 1] - sm.off[it.e]);\n'
     '        const int done = ld_acquire_gpu(p.gdone + it.e);\n'
     '        const bool ready = __all_sync(0xffffffffu, done >= need);\n'
     '        if (!ready) { pdl_wait(); hp_joined = true; }\n'
     '        else {\n'
     '          // Every producer-warp lane acquires before its own inter TMA.\n'
     '          asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n'
     '          e_ready = it.e;\n'
     '        }\n'
     '      }\n'
     '      if (MODE == 2 && !p.hready && p.gdone && it.e != e_ready) {\n', 1),
    ('    if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n'
     '    if (lane == 0) { sm.qit[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&sm.full[slot]); }\n',
     '    // Even an all-ready/empty queue must join before its CTA can finish.\n'
     '    if (MODE == 2 && p.hready && !hp_joined) pdl_wait();\n'
     '    if (s >= NS) mbar_wait(&sm.empty[slot], ((s / NS) - 1) & 1);\n'
     '    if (lane == 0) { sm.qit[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&sm.full[slot]); }\n', 1),
]

def _hp_source():
    src = _HR_PUB_SOURCE()
    for old, new, count in _HR_EDITS:
        assert src.count(old) == count, (old[:70], src.count(old), count)
        src = src.replace(old, new)
    start = src.index('  if (!FUSED && DYN && warp == NCW) {')
    end = src.index('  // ---------------- consumers ----------------', start)
    producer = src[start:end]
    for old, new, count in _HR_PRODUCER_EDITS:
        assert producer.count(old) == count, (old[:70], producer.count(old), count)
        producer = producer.replace(old, new)
    src = src[:start] + producer + src[end:]
    return src.replace('namespace cxhp {', 'namespace cxhr {').replace('cxhp::', 'cxhr::')

def _hp_build():
    return load_inline(
        name='cx_layer_verify_ready_join_reset_v1',
        cpp_sources=MOE_CPP_SRC, cuda_sources=_hp_source(),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

def _moe_layer_pick(tokens, full_layer=False):
    mode = _HP_MODE[0]
    # The mode3 path has exactly the publication control's policy plus readiness.
    _HP_MODE[0] = 2 if mode == 3 else mode
    try:
        c1, c2, g1, g2, fuse = _HR_PUB_PICK(tokens, full_layer)
    finally:
        _HP_MODE[0] = mode
    if mode == 3 and fuse & _HP_BIT:
        fuse |= _HR_BIT
    return c1, c2, g1, g2, fuse

def _hp_run(data, state, mode):
    # Use the original module outside the handoff's token/scale domain.
    if mode >= 1 and (not 64 < data['config']['tokens'] <= 256 or state['moe']['fast'] != 1):
        mode = -1
    return _HR_PUB_RUN(data, state, mode)

def kernel_fn(data, state):
    return _hp_run(data, state, 3)

# C2 publication-cost follow-up. Only the per-warp writer fence under the
# explicit acq_rel RMW is conditional; the warp barrier and every acquire,
# proxy fence, fallback, full join and cleanup remain unchanged.
_NF_READY_SOURCE = _hp_source
_NF_OLD = '''          } else {
            __threadfence();
            __syncwarp();
            if (lane == 0) {
              if (p.hpub) {
'''
_NF_NEW = '''          } else {
            if (!p.hpub) __threadfence();
            __syncwarp();
            if (lane == 0) {
              if (p.hpub) {
'''

def _nf_source(kind):
    assert kind in (0, 1)
    src = _NF_READY_SOURCE()
    assert src.count(_NF_OLD) == 1
    if kind:
        src = src.replace(_NF_OLD, _NF_NEW)
    name = 'cxhnf' + str(kind)
    return src.replace('namespace cxhr {', 'namespace ' + name + ' {').replace('cxhr::', name + '::')

def _nf_build(kind):
    return load_inline(
        name='cx_layer_p105_verify_nofence_selected_v1_' + str(kind),
        cpp_sources=MOE_CPP_SRC, cuda_sources=_nf_source(kind),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

def prepare(weights):
    state = _HP_PARENT_PREPARE(weights)
    mods = []
    for kind in (0, 1):
        mod = _nf_build(kind)
        print('[cxhnf' + str(kind) + '] ' + mod.init_all(), flush=True)
        mods.append(_PWMod(mod, state['moe']))
    state['moe']['nf_mods'] = mods
    state['moe']['hp_mod'] = mods[0]
    return state

def _nf_run(data, state, mode):
    assert mode in (-1, 0, 2, 3, 5, 6)
    kind = int(mode in (5, 6))
    mapped = {5: 2, 6: 3}.get(mode, mode)
    m = dict(state['moe'])
    m['hp_mod'] = m['nf_mods'][kind]
    return _hp_run(data, dict(state, moe=m), mapped)

def kernel_fn(data, state):
    return _nf_run(data, state, 6)

# The wider fused cfg51 is faster than forcing its work onto separate cfg50.
# Admit the handoff only when the parent's existing policy already uses cfg50.
_HS_READY_PICK = _moe_layer_pick
_HS_NF_RUN = _nf_run

def _hs_admit(tokens, full_layer=False):
    c1, c2, _, _, fuse = _HP_PARENT_PICK(tokens, full_layer)
    return 64 < tokens <= 256 and c1 == 50 and c2 == 50 and fuse >= 0

def _moe_layer_pick(tokens, full_layer=False):
    if not _hs_admit(tokens, full_layer):
        return _HP_PARENT_PICK(tokens, full_layer)
    return _HS_READY_PICK(tokens, full_layer)

def _nf_run(data, state, mode):
    config = data['config']
    full = not bool(config['window'])
    if not _hs_admit(config['tokens'], full) or state['moe']['fast'] != 1:
        mode = -1
    return _HS_NF_RUN(data, state, mode)

def kernel_fn(data, state):
    return _nf_run(data, state, 6)

# Verify-only stage-major BF16 intermediate. Adapted from cc-moe 206's
# small-token layout, including separate/half-item down and SU=1 sizing.
_SMV_PARENT_PREPARE = prepare
_SMV_PARENT_KERNEL = kernel_fn
_SMV_PARENT_PICK = _moe_layer_pick
_SMV_BASE_SOURCE = MOE_CUDA_SRC
_SMV_MODE = [1]
_SMV_BIT = 1 << 51  # cc-moe's small-token SMI owns bit 50.

def _smv_replace(src, old, new, count=1):
    assert src.count(old) == count, (old[:80], src.count(old), count)
    return src.replace(old, new)

_SMVC_SMALL_EDITS = dict((old, new) for old, new, count in _SMI_EDITS)
_SMVC_RAW_REPLACE = _smv_replace
def _smv_replace(src, old, new, count=1):
    small = _SMVC_SMALL_EDITS.get(old)
    if small is not None:
        if old.startswith('  auto inter = torch::empty'):
            new = small.replace('((fuse >> 50) & 1) ? 4160 : mk::NOUT',
                                '((fuse >> 51) & 1) ? 4224 : (((fuse >> 50) & 1) ? 4160 : mk::NOUT)')
        elif 'p.inter[(size_t)(cur.t0 + tok)' in old:
            new = new.replace('                else ' + old.lstrip(),
                              '                else ' + small.lstrip())
        elif 'mbar_expect_tx' in old:
            new = small.replace('(ph && p.smi)', '(ph && (p.smi || p.smv))')
        elif 'nxt = take(ph)' in old:
            # The verify branch keeps the parent's evict-last hint. The
            # small branch remains exactly cc-moe's one-copy expression.
            start = new.index('        } else if (lane < nt) {')
            new = new[:start] + '        } else ' + small.lstrip()
        else:
            raise AssertionError(('unexpected small/verify overlap', old[:100]))
        assert old != small and new != small
        old = small
    return _SMVC_RAW_REPLACE(src, old, new, count)

def _smv_source(kind):
    assert kind in (0, 1)
    src = _SMV_BASE_SOURCE
    if kind:
        src = _smv_replace(src, '  int xst;', '  int smv;\n  int xst;')
        src = _smv_replace(src,
            '  auto inter = torch::empty({(int64_t)MK, mk::NOUT}, x.options());\n',
            '  auto inter = torch::empty({(int64_t)MK, ((fuse >> 51) & 1) ? 4224 : mk::NOUT}, x.options());\n', 2)
        src = _smv_replace(src,
            '  p1.wpair = (int)((fuse >> 40) & 1);\n',
            '  p1.wpair = (int)((fuse >> 40) & 1);\n'
            '  p1.smv = (int)((fuse >> 51) & 1);\n'
            '  TORCH_CHECK(!p1.smv || (M > 64 && M <= 256 && fastsf == 1 && p1.dyn &&\n'
            '              (cfg1 == 50 || cfg1 == 51) && (cfg2 == 50 || cfg2 == 51)),\n'
            '              "stage-major verify requires SU=1 gate/up and down");\n', 2)
        src = _smv_replace(src,
            '                p.inter[(size_t)(cur.t0 + tok) * NOUT + col] = __float2bfloat16_rn(v);\n',
            '                if (p.smv)\n'
            '                  p.inter[((size_t)(col / BK) * (p.M * p.topk) + cur.t0 + tok) * (BK + 8) + col % BK] = __float2bfloat16_rn(v);\n'
            '                else p.inter[(size_t)(cur.t0 + tok) * NOUT + col] = __float2bfloat16_rn(v);\n')

        # Fused verify's down phase: gate/up still gathers the original X.
        src = _smv_replace(src,
            '          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * SU * BK * 2));\n',
            '          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UB + nt * ((ph && p.smv) ? BK + 8 : SU * BK) * 2));\n')
        old = '''        if (lane < nt) {
          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);
          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);
        }
        if (ks == NKS - 1) {
          nxt = take(ph);'''
        new = '''        if (ph && p.smv) {
          if (lane == 0) {
            const __nv_bfloat16* src = p.inter + ((size_t)kq * (p.M * p.topk) + it.t0) * (BK + 8);
            if (l2h) tma_load_h(&sm.x[slot][0][0], src, nt * (BK + 8) * 2, bar, pol_last);
            else tma_load(&sm.x[slot][0][0], src, nt * (BK + 8) * 2, bar);
          }
        } else if (lane < nt) {
          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);
          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);
        }
        if (ks == NKS - 1) {
          nxt = take(ph);'''
        src = _smv_replace(src, old, new)

        # Separate down prefetches weights before joining the gate/up kernel.
        # Its expectation includes X even though that copy is issued later.
        src = _smv_replace(src,
            '            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + it.nt * SU * BK * 2));\n',
            '            mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + it.nt * (p.smv ? BK + 8 : SU * BK) * 2));\n')
        src = _smv_replace(src,
            '            mbar_expect_tx(bar, (uint32_t)(2 * UNIT + 2 * nt * BK * 2));\n',
            '            mbar_expect_tx(bar, (uint32_t)(2 * UNIT + 2 * nt * (p.smv ? BK + 8 : BK) * 2));\n')
        old = '''          if (lane < nt) {
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
              if (l2h) tma_load_h(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * kp + h2) * BK, BK * 2, bar, pol_last);
              else tma_load(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * kp + h2) * BK, BK * 2, bar);
            }
          }'''
        new = '''          if (p.smv) {
            if (lane < 2) {
              const __nv_bfloat16* src = p.act + ((size_t)(2 * kp + lane) * (p.M * p.topk) + it.t0) * (BK + 8);
              if (l2h) tma_load_h(&sm.x[slot][16 * lane][0], src, nt * (BK + 8) * 2, bar, pol_last);
              else tma_load(&sm.x[slot][16 * lane][0], src, nt * (BK + 8) * 2, bar);
            }
          } else if (lane < nt) {
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
              if (l2h) tma_load_h(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * kp + h2) * BK, BK * 2, bar, pol_last);
              else tma_load(&sm.x[slot][16 * h2 + lane][0], xsrc + (2 * kp + h2) * BK, BK * 2, bar);
            }
          }'''
        src = _smv_replace(src, old, new)
        # Scope this edit to the dynamic separate producer (the same byte
        # expression also exists in unchanged static and fused producers).
        start = src.index('  if (!FUSED && DYN && warp == NCW) {')
        end = src.index('  // ---------------- consumers ----------------', start)
        producer = src[start:end]
        producer = _smv_replace(producer,
            '          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * SU * BK * 2));\n',
            '          mbar_expect_tx(bar, (uint32_t)((NW / 4) * SU * UNIT + nt * ((MODE == 2 && p.smv) ? BK + 8 : SU * BK) * 2));\n')
        old = '''        if (lane < nt) {
          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);
          else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);
        }
        if (BT > 32 && lane + 32 < nt) tma_load(&sm.x[slot][lane + 32][0], xsrc2 + kq * SU * BK, SU * BK * 2, bar);'''
        new = '''        if (MODE == 2 && p.smv) {
          if (lane == 0) {
            const __nv_bfloat16* src = p.act + ((size_t)kq * (p.M * p.topk) + it.t0) * (BK + 8);
            if (l2h) tma_load_h(&sm.x[slot][0][0], src, nt * (BK + 8) * 2, bar, pol_last);
            else tma_load(&sm.x[slot][0][0], src, nt * (BK + 8) * 2, bar);
          }
        } else {
          if (lane < nt) {
            if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);
            else tma_load(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar);
          }
          if (BT > 32 && lane + 32 < nt) tma_load(&sm.x[slot][lane + 32][0], xsrc2 + kq * SU * BK, SU * BK * 2, bar);
        }'''
        producer = _smv_replace(producer, old, new)
        src = src[:start] + producer + src[end:]
    name = 'cxsmv' + str(kind)
    return src.replace('namespace mk {', 'namespace ' + name + ' {').replace('mk::', name + '::')

def prepare(weights):
    state = _SMV_PARENT_PREPARE(weights)
    mods = {}
    for kind in (1,):
        mod = load_inline(name='cx_layer_p105_selected_wide_stage_major_v1_' + str(kind),
                          cpp_sources=MOE_CPP_SRC, cuda_sources=_smv_source(kind),
                          functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
                          extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
        print('[cxsmv' + str(kind) + '] ' + mod.init_all(), flush=True)
        mods[kind] = _PWMod(mod, state['moe'])
    state['moe']['smv_mods'] = mods
    return state

def _moe_layer_pick(tokens, full_layer=False):
    c1, c2, g1, g2, fuse = _SMV_PARENT_PICK(tokens, full_layer)
    if (_SMV_MODE[0] == 1 and 64 < tokens <= 256 and
            c1 in (50, 51) and c2 in (50, 51) and fuse >= 0):
        fuse |= _SMV_BIT
    return c1, c2, g1, g2, fuse

def _smv_run(data, state, mode):
    assert mode in (-1, 0, 1)
    if not 64 < data['config']['tokens'] <= 256 or state['moe']['fast'] != 1:
        mode = -1
    old = _SMV_MODE[0]
    _SMV_MODE[0] = mode
    try:
        if mode >= 0:
            m = dict(state['moe'])
            m['mod'] = m['smv_mods'][mode]
            state = dict(state, moe=m)
        return _SMV_PARENT_KERNEL(data, state)
    finally:
        _SMV_MODE[0] = old

def kernel_fn(data, state):
    return _smv_run(data, state, 1)

# The controlled layout sweep selects only the parent's wider fused kernel.
# Its domain is disjoint from the selected cfg50 handoff; each uses its own
# reviewed CUDA module. The parent's window-dependent policy defines both.
_VS_LAYOUT_PICK = _moe_layer_pick
_VS_LAYOUT_RUN = _smv_run

def _vs_wide(tokens, full_layer=False):
    c1, c2, _, _, fuse = _HP_PARENT_PICK(tokens, full_layer)
    return 64 < tokens <= 256 and c1 == c2 == 51 and bool(fuse & MOE_FUSE44)

def _moe_layer_pick(tokens, full_layer=False):
    if not _vs_wide(tokens, full_layer):
        return _SMV_PARENT_PICK(tokens, full_layer)
    return _VS_LAYOUT_PICK(tokens, full_layer)

def _smv_run(data, state, mode):
    config = data['config']
    if not _vs_wide(config['tokens'], not bool(config['window'])) or state['moe']['fast'] != 1:
        mode = -1
    return _VS_LAYOUT_RUN(data, state, mode)

def kernel_fn(data, state):
    return _smv_run(data, state, 1)

# Production keeps only the two selected modules. Append this immediately
# after the selected verify stack, before any later prepare() extensions.
def prepare(weights):
    state = _HP_PARENT_PREPARE(weights)
    m = state['moe']
    nf = _nf_build(1)
    print('[cxhnf1] ' + nf.init_all(), flush=True)
    m['nf_mods'] = {1: _PWMod(nf, m)}
    m['hp_mod'] = m['nf_mods'][1]
    smv = load_inline(name='cx_layer_p105_selected_wide_stage_major_v1_1',
                      cpp_sources=MOE_CPP_SRC, cuda_sources=_smv_source(1),
                      functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
                      extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
    print('[cxsmv1] ' + smv.init_all(), flush=True)
    m['smv_mods'] = {1: _PWMod(smv, m)}
    return state

def _HS_NF_RUN(data, state, mode):
    assert mode in (-1, 6)
    # Native and wide-layout calls do not need a conservative handoff module.
    if mode < 0:
        return _hp_run(data, state, -1)
    m = dict(state['moe'], hp_mod=state['moe']['nf_mods'][1])
    return _hp_run(data, dict(state, moe=m), 3)

# ---- cc-mega 013: PSUM8, the <= 8-token unpooler slice's split-K sum moved into the second boundary (append on P105) ----
# At 2..8 tokens the unpooler slice ([1024, 4096] BF16, PWS pre-wait pgemv, cs 2) ends with the same cluster split-K
# epilogue as the 9..32 W1Z unpooler did (each rank's in-CTA FP32 partial over its warps, DSMEM stores to the owner,
# a cluster barrier, the owner's sum 0..CS-1 from 0.f, RNE to BF16). PSUM8: each CTA stores that same FP32 partial to a
# per-call torch.empty [CS][T][1024] and exits; the (sliced) cluster boundary sums the CS partials of its branch columns
# in rank order from 0.f with the same RNE. Same products, same FP32 sums and order, one rounding: bit-identical.
# The PSUM boundary is generalised to a [CS][T][br_cols] buffer (br_cols 8192 for P105's 9..32 unpooler, 1024 here).
PSUM8_ON = 1
PSUM8_LO, PSUM8_HI = 2, 8
_PSUM_BND_NEW = r'''        float b[4] = {0.f, 0.f, 0.f, 0.f};
        if (c0 < br_cols) {
            float4 ps4[PCS];
#pragma unroll
            for (int v = 0; v < PCS; ++v)
                ps4[v] = *reinterpret_cast<const float4*>(psum + ((size_t)v * psum_t + row) * br_cols + c0);
            float sx = 0.f, sy = 0.f, sz = 0.f, sw = 0.f;
#pragma unroll
            for (int v = 0; v < PCS; ++v) { sx += ps4[v].x; sy += ps4[v].y; sz += ps4[v].z; sw += ps4[v].w; }
            b[0] = bf(to_bf(sx)); b[1] = bf(to_bf(sy)); b[2] = bf(to_bf(sz)); b[3] = bf(to_bf(sw));
        }
'''
_PSUM_BND.clear()
_PSUM8_RED = "        for (int v = 0; v < WK; ++v) sum += red[((v * RW + rr) * 16 + ro) * TOK + tok];\n"
_PSUM8_STORE = ("#if PSUM\n        reinterpret_cast<float*>(out)[((size_t)rank * M + tok) * N + rb0 * 16 + row] = sum;\n"
                "        continue;\n#endif\n")
_PSUM8_TAILX = ("#if CS > 1\n    asm volatile(\"barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;\" ::: \"memory\");\n"
                "#else\n    __syncthreads();\n#endif\n    for (int idx = threadIdx.x; idx < PR * mt; idx += NW * 32) {\n")
_PSUM8_KERNELS = {}


def _psum8_kernel(t_tiles, nw, rw, cs, u, kc):
    key = (t_tiles, nw, rw, cs, u, kc)
    if key not in _PSUM8_KERNELS:
        src = _PSRC_PW
        for old, new in ((_PSUM8_RED, _PSUM8_RED + _PSUM8_STORE), (_PSUM8_TAILX, "#if PSUM\n    return;\n#endif\n" + _PSUM8_TAILX)):
            assert src.count(old) == 1, ("psum8 anchor", old[:60], src.count(old))
            src = src.replace(old, new)
        src = "#define PSUM 1\n" + src
        for name, val in zip(("T_TILES", "NW", "RW", "CS", "U", "KC", "HAS_LO", "OUT_FP32"), key + (0, 0)):
            src = src.replace("{" + name + "}", str(int(val)))
        kern = _PDLKernel(cupy.RawKernel(src, "pgemv", options=("--std=c++17",)))
        smem = max(_psmem(t_tiles, nw, rw, cs, kc), PWS_SMEM)
        if smem > 48 * 1024:
            kern.max_dynamic_shared_size_bytes = smem
        _PSUM8_KERNELS[key] = kern
    return _PSUM8_KERNELS[key]


def _psum8_slice(x, state):
    m, k = x.shape
    g = state.get("g16")
    n = UNPOOL_SLICE
    if g is None or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    p = _pws_cfg(g, m, n, k)
    if p is None or p["cs"] < 2:
        return None
    w = g["p"]["unpooler_slice"]
    t_tiles, kc = (m + 7) // 8, k // p["cs"]
    kern = _psum8_kernel(t_tiles, p["nw"], p["rw"], p["cs"], p["u"], kc)
    ws = torch.empty((p["cs"], m, n), dtype=torch.float32, device=x.device)
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kern(((n // (16 * p["rw"])) * p["cs"],), (p["nw"] * 32,), (np.uint64(x.data_ptr()), np.uint64(w.data_ptr()), np.uint64(w.data_ptr()),
                                                                     np.uint64(ws.data_ptr()), np.int32(m), np.int32(n), np.int32(k)),
             shared_mem=max(_psmem(t_tiles, p["nw"], p["rw"], p["cs"], kc), PWS_SMEM))
    return ws


_PSUM8_PARENT_LINEAR = _linear


def _linear(x, w, name, state, cnt="gemm_cnt"):
    if PSUM8_ON and name == "unpooler_slice" and PSUM8_LO <= x.shape[0] <= PSUM8_HI and x.dim() == 2:
        ws = _psum8_slice(x, state)
        if ws is not None:
            return ws
    return _PSUM8_PARENT_LINEAR(x, w, name, state, cnt)


_PSUM8_PARENT_BOUNDARY = _boundary


def _boundary(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols, has_gpost, write_f32, state, zss=None, zst=1):
    if br.dtype == torch.float32 and br.dim() == 3 and br_cols != HIDDEN:  # PSUM8 partials [CS][T][br_cols]
        tokens = stream.shape[0]
        assert br.shape[1] == tokens and br.shape[2] == br_cols and zss is None
        assert tokens <= CLUSTER_BOUNDARY_MAX_TOKENS and state.get("boundary") is not None
        kern = _psum_boundary_kernel(int(br.shape[0]))
        with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            kern((tokens * 8,), (256,), (np.uint64(stream.data_ptr()), np.uint64(br.data_ptr()), np.int32(br_cols),
                                         np.uint64(gate.data_ptr()), np.uint64(gpost.data_ptr()), np.int32(has_gpost),
                                         np.uint64(wnext.data_ptr()), np.uint64(out_stream.data_ptr()),
                                         np.uint64(out_h.data_ptr()), np.uint64(out_h32.data_ptr()), np.int32(write_f32),
                                         np.float32(1.0 / RESIDUAL_TEMPERATURE), np.uint64(0), np.int32(zst),
                                         np.int32(BND_FUSE), np.uint64(br.data_ptr()), np.int32(tokens)))
        return
    return _PSUM8_PARENT_BOUNDARY(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols, has_gpost, write_f32, state, zss, zst)


_PSUM8_PARENT_PREPARE = prepare


def prepare(weights):
    state = _PSUM8_PARENT_PREPARE(weights)
    g = state.get("g16")
    if g is not None and state.get("boundary") is not None:
        for m in range(PSUM8_LO, PSUM8_HI + 1):
            p = _pws_cfg(g, m, UNPOOL_SLICE, D_EXPERT)
            if p is not None and p["cs"] >= 2:
                _psum8_kernel((m + 7) // 8, p["nw"], p["rw"], p["cs"], p["u"], D_EXPERT // p["cs"]).compile()
                _psum_boundary_kernel(p["cs"])
    return state


# ---- cc-layer 291: prepare() gets 300 s on a cold node and each MoE module costs ~61 s of nvcc, so the stack's
# three MoE modules build concurrently; the unchanged prepare chain then loads each one from the extension cache
# (same names, sources and flags, so nothing compiles twice; a build that failed here fails there with its error) ----
import threading as _pb_threading

_PB_PARENT_PREPARE = prepare


def _pb_smv():
    return load_inline(name='cx_layer_p105_selected_wide_stage_major_v1_1', cpp_sources=MOE_CPP_SRC,
                       cuda_sources=_smv_source(1), functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
                       extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)


def _pb_try(build):
    try:
        build()
    except Exception:
        pass


def prepare(weights):
    threads = [_pb_threading.Thread(target=_pb_try, args=(b,)) for b in (_build, lambda: _nf_build(1), _pb_smv)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return _PB_PARENT_PREPARE(weights)

# cc-moe 210 HINT: gemm_kernel's mbarrier waits park on a suspend-time hint, per warp role (fuse bits 52-54).
_HINT_EDITS = [('  int krot;\n', '  int krot;\n  int hintm;\n', 1), ('DEV void mbar_wait(uint64_t* bar, uint32_t parity) {\n', 'DEV void mbar_wait0(uint64_t* bar, uint32_t parity) {\n', 1), ('DEV void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {\n', 'DEV void mbar_wait_hint(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAITH_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\\n @!p bra WAITH_%=;\\n }\\n"\n      :: "r"(smem_u32(bar)), "r"(parity), "r"(1000000u) : "memory");\n}\nconstexpr bool hintw = false;\n#define mbar_wait(b, ph) (hintw ? mbar_wait_hint((b), (ph)) : mbar_wait0((b), (ph)))\nDEV void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {\n', 1), ('  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n', '  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const bool hintw = (p.hintm >> (warp < NCW ? 2 : (warp == NCW ? 1 : 0))) & 1;\n', 1), ('  p1.krot = (int)((fuse >> 45) & 3);\n', '  p1.krot = (int)((fuse >> 45) & 3);\n  p1.hintm = (int)((fuse >> 52) & 7);\n', 2)]
for _o, _n, _c in _HINT_EDITS:
  assert MOE_CUDA_SRC.count(_o) == _c, (_o[:60], MOE_CUDA_SRC.count(_o))
  MOE_CUDA_SRC = MOE_CUDA_SRC.replace(_o, _n)
def _build():
  return load_inline(name="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16_v2e_pw219_hk2_pnf16_krotv_smi_hint", cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC, functions=["init_all", "forward", "route", "experts", "experts_pnf"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)
HINT_MODE = 7
HINT_TOKENS = (2, 64)
_HINT_PARENT_PICK = _moe_layer_pick
def _moe_layer_pick(tokens, full_layer=False):
  c1, c2, g1, g2, fuse = _HINT_PARENT_PICK(tokens, full_layer)
  if HINT_MODE and HINT_TOKENS[0] <= tokens <= HINT_TOKENS[1] and fuse >= 0:
    fuse |= HINT_MODE << 52
  return c1, c2, g1, g2, fuse

# cc-moe 211 OCC3: the fused kernels' smem item tables sized for <= 64 local experts (the layer has 32), so cfg 17
# (BT 16, 2 slots of 2 units) fits 3 blocks per SM. OCC_MODE 1: full layers at 9..64 tokens run cfg 17 at 3 blocks
# per SM (sliding layers and 2..8 tokens measured slower).
_OCC_EDITS = [('  int off[MAXE + 1];\n  int iend[MAXE];\n  int iend2[MAXE];\n', '  int off[(FU ? 64 : MAXE) + 1];\n  int iend[FU ? 64 : MAXE];\n  int iend2[FU ? 64 : MAXE];\n', 1), ('  int iendB[FU ? MAXE : 1];', '  int iendB[FU ? 64 : 1];', 1), ('    if (cfg == 44) Launcher<3, 8, 2, 32, 2, 1, true, true, true>::run(p, gm, st);\n', '    TORCH_CHECK(p.nexp <= 64, "the fused kernels keep <= 64 local experts in smem");\n    if (cfg == 44) Launcher<3, 8, 2, 32, 2, 1, true, true, true>::run(p, gm, st);\n', 1), ('TORCH_CHECK(!p.xss || (mode == 3 && (cfg == 15 || cfg == 16) && p.fastsf && ', 'TORCH_CHECK(!p.xss || (mode == 3 && (cfg == 15 || cfg == 16 || cfg == 17) && p.fastsf && ', 1)]
for _o, _n, _c in _OCC_EDITS:
  assert MOE_CUDA_SRC.count(_o) == _c, (_o[:60], MOE_CUDA_SRC.count(_o))
  MOE_CUDA_SRC = MOE_CUDA_SRC.replace(_o, _n)
def _build():
  return load_inline(name="mk_moe_w4a16_v68_nsh_dh_a2f_split_l_f44_x9w_bnw_s5_pnfm2_mu029_pn256_mkq_srot_fte8_fdiv38_bt16_v2e_pw219_hk2_pnf16_krotv_smi_hint_occ3", cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC, functions=["init_all", "forward", "route", "experts", "experts_pnf"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)
def _pnfm_ok(tokens, state, lane, direct1, full_layer):
  hi = PNFM_MAX_TOKENS if PNFM16 else 8
  if not (PRE_NORM_FUSEM and lane and not direct1 and (2 if PNFM8 else PNFM_MIN_TOKENS) <= tokens <= hi and tokens <= POOL_PRIORITY_MIN_TOKENS and tokens <= CLUSTER_BOUNDARY_MAX_TOKENS and tokens * TOP_K <= PNF_MAXP_HOST and state.get("boundary") is not None and not ROUTER_FIRST):
    return False
  c1, c2, _, _, fuse = _moe_layer_pick(tokens, full_layer)
  cfgs = (15, 16, 17) if PNFM16 else (15, 17)
  return bool(state["moe"]["fast"] and tokens > 1 and (fuse & 2) and (fuse & 128) and (fuse & 16384) and c1 in cfgs and c2 == c1 and not (fuse & 4) and not (fuse & 64))
OCC_MODE = 1
OCC_TOKENS = (9, 64)
_OCC_PARENT_PICK = _moe_layer_pick
def _moe_layer_pick(tokens, full_layer=False):
  c1, c2, g1, g2, fuse = _OCC_PARENT_PICK(tokens, full_layer)
  if OCC_MODE and full_layer and OCC_TOKENS[0] <= tokens <= OCC_TOKENS[1] and c1 in (15, 16) and c2 == c1 and fuse >= 0:
    c1 = c2 = 17
    g1 = g2 = 3 if OCC_MODE == 1 else 2
  return c1, c2, g1, g2, fuse

# ---- cx-moe T19 (cc-layer 293): CTA publication in the selected cfg50 verify gate/up ([4986], tail 90297184) ----
# CTA publication port: override only the selected verify source and builder.
def _nf_source(kind):
    assert kind in (0, 1)
    src = _NF_READY_SOURCE()
    assert src.count(_NF_OLD) == 1
    if kind:
        src = src.replace(_NF_OLD, _NF_NEW)
        old = '          } else {\n            if (!p.hpub) __threadfence();\n            __syncwarp();\n            if (lane == 0) {\n              if (p.hpub) {\n                unsigned prior;\n                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\\n"\n                    : "=r"(prior) : "l"(p.gdone + cur.e), "r"((unsigned)(RPW * cur.nt)) : "memory");\n              } else atomicAdd(p.gdone + cur.e, RPW * cur.nt);\n            }\n          }\n'
        new = '          } else if (p.hpub) {\n            // C14/C15: all storing consumers arrive before one GPU release.\n            asm volatile("bar.sync 1, %0;\\n" :: "r"(NCW * 32) : "memory");\n            if (warp == 0 && lane == 0) {\n              unsigned prior;\n              asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;\\n"\n                  : "=r"(prior) : "l"(p.gdone + cur.e), "r"((unsigned)(NW * cur.nt)) : "memory");\n            }\n          } else {\n            __threadfence();\n            __syncwarp();\n            if (lane == 0) atomicAdd(p.gdone + cur.e, RPW * cur.nt);\n          }\n'
        assert src.count(old) == 1
        src = src.replace(old, new)
    name = 'cxhct' + str(kind)
    return src.replace('namespace cxhr {', 'namespace ' + name + ' {').replace('cxhr::', name + '::')

def _nf_build(kind):
    return load_inline(
        name='cx_layer_p292_verify_cta_v1_' + str(kind),
        cpp_sources=MOE_CPP_SRC, cuda_sources=_nf_source(kind),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

# Split cfg50 handoff for sliding verify at 129..256 tokens. The choice is
# shape-only; both paths retain the reviewed modules and full routing semantics.
SPL_ON = 1
_SPL_PARENT_ADMIT = _hs_admit
_SPL_PARENT_WIDE = _vs_wide

def _spl_on(tokens, full_layer=False):
    if not (SPL_ON and not full_layer and 128 < tokens <= 256):
        return False
    c1, c2, _, _, fuse = _HP_PARENT_PICK(tokens, full_layer)
    return c1 == c2 == 51 and fuse >= 0 and bool(fuse & MOE_FUSE44)

def _hs_admit(tokens, full_layer=False):
    return _SPL_PARENT_ADMIT(tokens, full_layer) or _spl_on(tokens, full_layer)

def _vs_wide(tokens, full_layer=False):
    return _SPL_PARENT_WIDE(tokens, full_layer) and not _spl_on(tokens, full_layer)

# ---- cc-layer 295: OCCS, cfg 17 at 3 blocks/SM on 17..32-token sliding decode (cc-moe 219s sweeps) ----
# Sliding decode at OCCS_TOKENS runs the fused BT-16 MoE as cfg 17 at 3 blocks per SM instead of cfg 16, as OCC3F
# already does on full layers at 9..64 tokens (same base module and smem tables). Shape-only branch.
OCCS_ON = 1
OCCS_TOKENS = (17, 32)
_OCCS_PARENT_PICK = _moe_layer_pick

def _moe_layer_pick(tokens, full_layer=False):
  c1, c2, g1, g2, fuse = _OCCS_PARENT_PICK(tokens, full_layer)
  if OCCS_ON and not full_layer and OCCS_TOKENS[0] <= tokens <= OCCS_TOKENS[1] and c1 == 16 and c2 == 16 and fuse >= 0:
    c1 = c2 = 17
    g1 = g2 = 3
  return c1, c2, g1, g2, fuse


# Experiment 133: full-attention O9..32, equivalent PFL4, FP32 GEMM.
@triton.jit
def _p133_ot(X, W, O, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, WS0: tl.constexpr, WS1: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, TRANS: tl.constexpr, FLIP: tl.constexpr, STAGES: tl.constexpr, PFL: tl.constexpr):
    if PFL:
        li = tl.arange(0, BN * PFL)
        pa = (W + li.to(tl.int64) * WS0 + tl.program_id(0) * BN * WS1).to(tl.int64)
        tl.inline_asm_elementwise('prefetch.global.L2 [$1]; mov.u32 $0, 0;', '=r,l', [pa], dtype=tl.int32, is_pure=False, pack=1)
    _tec.gdc_wait()
    _tec.gdc_launch_dependents()
    om = tl.program_id(1) * BM + tl.arange(0, BM)
    on = tl.program_id(0) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    if FLIP:
        acc = tl.zeros((BN, BM), tl.float32)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
    for kb in tl.range(0, tl.cdiv(K, BK), num_stages=STAGES):
        ok = kb * BK + rk
        x = tl.load(X + om[:, None] * K + ok[None, :], (om < M)[:, None] & (ok < K)[None, :], other=0.0)
        if TRANS:
            wt = tl.load(W + ok[:, None] * WS0 + on[None, :] * WS1, (ok < K)[:, None] & (on < N)[None, :], other=0.0)
            w = tl.trans(wt)
        else:
            w = tl.load(W + on[:, None] * WS0 + ok[None, :] * WS1, (on < N)[:, None] & (ok < K)[None, :], other=0.0)
        if FLIP:
            acc = tl.dot(w, tl.trans(x), acc)
        else:
            acc = tl.dot(x, tl.trans(w), acc)
    if FLIP:
        result = tl.trans(acc)
    else:
        result = acc
    tl.store(O + om[:, None] * N + on[None, :], result, (om < M)[:, None] & (on < N)[None, :])

_P133_PREPARE = prepare

_P133_LINEAR = _linear

def prepare(weights):
    state=_P133_PREPARE(weights)
    w=state['dense']['o']
    wt=w.t().contiguous()
    if not torch.equal(wt.t().contiguous().view(torch.int16),w.view(torch.int16)):
        raise RuntimeError('p133 exact transpose')
    state['p133_ot']=wt
    return state

def _p133_run(x,state,pfl):
    wt=state.get('p133_ot')
    if wt is None or x.dtype!=torch.bfloat16 or x.dim()!=2 or not x.is_contiguous():return None
    m,k=x.shape
    if not 9<=m<=32 or wt.dtype!=torch.bfloat16 or wt.dim()!=2 or not wt.is_contiguous():return None
    if wt.shape[0]!=k:return None
    n=wt.shape[1]
    # At each output tile, transposed rows 0..255 cover the same first 256 K
    # columns of its 64 output rows as _osk_gemm's PFL4. Masks remain in GEMM.
    if n%64 or k%128 or k<256:return None
    bm=16 if m<=16 else 32
    out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
    _p133_ot[(n//64,triton.cdiv(m,bm))](x,wt,out,m,n,k,*wt.stride(),bm,64,128,
                True,True,4,pfl,num_warps=4,num_stages=4,launch_pdl=PDL)
    return out

def _linear(x,w,name,state,cnt='gemm_cnt'):
    if name=='o' and 9<=x.shape[0]<=32 and not _ORS_SLIDING[0]:
        out=_p133_run(x,state,4)
        if out is not None:return out
    return _P133_LINEAR(x,w,name,state,cnt)



# ==== cc-mega 019 RTW: the 2..8-token FP32 router GEMV in 128-thread CTAs (exact) ==============================
# At 2..8 tokens router_gemv_f32 (grid 8 x 32 CTAs of 256 threads, 80 regs) runs beside the one-wave 8-token pooler
# (2 CTAs/SM). Two pooler + two router CTAs fill an SM's 64K registers exactly, so any other resident CTA pushes
# router CTAs into later waves (P113 v1s timeline #7400: route_sel167, released by each router CTA right after its
# PDL wait, launches only at 29.2 us, 8 us after h is ready; the route chain ends 1.2 / 1.3 us after the pooler at
# v1s / v1f). Here the same math runs in 128-thread CTAs: each warp still owns 4 router rows x one 256-wide K slice,
# so every partial sum, its order and its ws slot are bit-identical; only the grouping of warps into CTAs changes
# (16 rows per CTA, grid 16 x 32). Sweep #7402 (cc-mega-019s): v1s -1.2..-1.7 us, v1f -0.65..-0.8, d1s untouched.
# The one-token fused router (its last CTA routes with 256 threads) keeps 256-thread CTAs.
RTW_NT = 128
_RTW_KERNELS = {}


def _rtw_kernel(tt):
  k = _RTW_KERNELS.get(tt)
  if k is None:
    src = (_ROUTER_SRC.replace("{TT}", str(tt)).replace("{PREW}", str(ROUTER_PREW)).replace("{FUSE}", "0"))
    old = "const int row0 = blockIdx.x * 32 + warp * 4;"
    assert src.count(old) == 1, "rtw anchor"
    src = src.replace(old, "const int row0 = blockIdx.x * ((int)blockDim.x / 8) + warp * 4;")
    if not ROUTER_PREW:
      src = _pdl_src(src)
    k = _RTW_KERNELS[tt] = _PDLKernel(cupy.RawKernel(src, "router_gemv_f32", options=("--std=c++17",)))
    k.compile()
  return k


_RTW_PARENT_GEMV = _router_gemv_cuda


def _router_gemv_cuda(x, tokens, state, ws):
  if RTW_NT == 256 or not 2 <= tokens <= ROUTER_FP32_MAX_TOKENS:
    return _RTW_PARENT_GEMV(x, tokens, state, ws)
  tt = 2 if tokens == 2 else 4 if tokens <= 4 else 8
  with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
    _rtw_kernel(tt)((N_EXPERTS // (RTW_NT // 8), HIDDEN // 256), (RTW_NT,),
                    (np.uint64(x.data_ptr()), np.uint64(state["router"].data_ptr()), np.uint64(ws.data_ptr()),
                     np.int32(tokens)))


_RTW_PARENT_PREPARE = prepare


def prepare(weights):
  state = _RTW_PARENT_PREPARE(weights)
  for tt in (2, 4, 8):
    _rtw_kernel(tt)
  return state

# cx-layer T70: stable FP32 sigmoid pair in the existing large-token row boundary.
# exp(-abs(g)) avoids overflow and subtractive cancellation. Same gate formula,
# loads, norm reductions, stored types, PDL operations and launch geometry.
CXL26_MODE = 1
_CXL26_PARENT_BOUNDARY = _boundary

@triton.jit
def _cxl26_boundary_clone (stream_ptr ,br_ptr ,gate_ptr ,gpost_ptr ,wnext_ptr ,out_stream_ptr ,out_bf16_ptr ,out_f32_ptr ,BR_COLS :tl .constexpr ,HAS_GPOST :tl .constexpr ,WRITE_F32 :tl .constexpr ,TEMP :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,8192 )
  if BR_COLS ==8192 :
    br =tl .load (br_ptr +t *BR_COLS +cols ).to (tl .float32 )
  else :
    br =tl .load (br_ptr +t *BR_COLS +cols ,mask =cols <BR_COLS ,other =0.0 ).to (tl .float32 )
  s =tl .load (stream_ptr +t *8192 +cols )
  g =tl .load (gate_ptr +cols ).to (tl .float32 )/TEMP 
  wn =1.0 +tl .load (wnext_ptr +cols ).to (tl .float32 )
  if HAS_GPOST :
    br =br *(1.0 +tl .load (gpost_ptr +cols ).to (tl .float32 ))
  r1 =tl .rsqrt (tl .sum (br *br ,0 )/8192.0 +1e-8 )
  beta =tl .sigmoid (g )
  alpha =tl .sqrt (tl .maximum (tl .sigmoid (-g )*(1.0 +beta ),1e-3 ))
  s2 =alpha *s +beta *(br *r1 )
  tl .store (out_stream_ptr +t *8192 +cols ,s2 )
  r2 =tl .rsqrt (tl .sum (s2 *s2 ,0 )/8192.0 +1e-5 )
  hcur =s2 *r2 *wn 
  tl .store (out_bf16_ptr +t *8192 +cols ,hcur .to (tl .bfloat16 ))
  if WRITE_F32 :
    tl .store (out_f32_ptr +t *8192 +cols ,hcur )

@triton.jit
def _cxl26_boundary_stable (stream_ptr ,br_ptr ,gate_ptr ,gpost_ptr ,wnext_ptr ,out_stream_ptr ,out_bf16_ptr ,out_f32_ptr ,BR_COLS :tl .constexpr ,HAS_GPOST :tl .constexpr ,WRITE_F32 :tl .constexpr ,TEMP :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,8192 )
  if BR_COLS ==8192 :
    br =tl .load (br_ptr +t *BR_COLS +cols ).to (tl .float32 )
  else :
    br =tl .load (br_ptr +t *BR_COLS +cols ,mask =cols <BR_COLS ,other =0.0 ).to (tl .float32 )
  s =tl .load (stream_ptr +t *8192 +cols )
  g =tl .load (gate_ptr +cols ).to (tl .float32 )/TEMP 
  wn =1.0 +tl .load (wnext_ptr +cols ).to (tl .float32 )
  if HAS_GPOST :
    br =br *(1.0 +tl .load (gpost_ptr +cols ).to (tl .float32 ))
  r1 =tl .rsqrt (tl .sum (br *br ,0 )/8192.0 +1e-8 )
  e = tl.exp(-tl.abs(g))
  inv = 1.0 / (1.0 + e)
  small = e * inv
  beta = tl.where(g >= 0.0, inv, small)
  minus = tl.where(g >= 0.0, small, inv)
  alpha = tl.sqrt(tl.maximum(minus * (1.0 + beta), 1e-3))
  s2 =alpha *s +beta *(br *r1 )
  tl .store (out_stream_ptr +t *8192 +cols ,s2 )
  r2 =tl .rsqrt (tl .sum (s2 *s2 ,0 )/8192.0 +1e-5 )
  hcur =s2 *r2 *wn 
  tl .store (out_bf16_ptr +t *8192 +cols ,hcur .to (tl .bfloat16 ))
  if WRITE_F32 :
    tl .store (out_f32_ptr +t *8192 +cols ,hcur )


def _boundary(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols,
              has_gpost, write_f32, state, zss=None, zst=1):
    tokens = stream.shape[0]
    if CXL26_MODE < 0 or tokens <= CLUSTER_BOUNDARY_MAX_TOKENS:
        return _CXL26_PARENT_BOUNDARY(stream, br, gate, gpost, wnext, out_stream,
                                     out_h, out_h32, br_cols, has_gpost, write_f32,
                                     state, zss, zst)
    assert zss is None, "zss: only the cluster boundary zeroes it"
    kern = _cxl26_boundary_stable if CXL26_MODE else _cxl26_boundary_clone
    kern[(tokens,)](stream, br, gate, gpost, wnext, out_stream, out_h, out_h32,
                   BR_COLS=br_cols, HAS_GPOST=bool(has_gpost), WRITE_F32=bool(write_f32),
                   TEMP=RESIDUAL_TEMPERATURE, num_warps=16, launch_pdl=PDL)

# T79: bind only the four verified policy fields, behind a complete host guard.
# Expert counts, routing, geometry, precision and C2/C14/C15 remain dynamic.
_LVC_PARENT_SOURCE = _nf_source

def _nf_source(kind):
    src = _LVC_PARENT_SOURCE(kind)
    if kind == 0:
        return src
    def replace(old, new, count=1):
        nonlocal src
        assert src.count(old) == count, (old[:80], src.count(old), count)
        src = src.replace(old, new)
    decl = 'template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F = false, bool FDIV = false>'
    replace(decl, decl[:-1] + ', int VFLAGS = 0>', 2)
    args = 'MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV'
    replace('gemm_kernel<' + args + '>', 'gemm_kernel<' + args + ', VFLAGS>', 3)
    occ = 'template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F, bool FDIV> int Launcher<' + args + '>::occ = 0;'
    replace(occ, occ.replace('bool FDIV>', 'bool FDIV, int VFLAGS>').replace(args + '>', args + ', VFLAGS>'))
    start = src.index('__global__ void __launch_bounds__')
    end = src.index('template <int NSUM>', start)
    body = src[start:end]
    fields = [('p.fuse_final', 'vc_flags'), ('p.sorted', 'vc_sorted'),
              ('p.l2h', 'vc_l2h'), ('p.wpair', 'vc_wpair')]
    for old, new in fields:
        assert body.count(old) > 0
        body = body.replace(old, new)
    anchor = '  constexpr bool FUSED = MODE == 3;\n'
    constants = '''  static_assert(VFLAGS == 0 || VFLAGS == 0x10800000 || VFLAGS == 0x18a28000, "verify policy");
  const int vc_flags = VFLAGS ? VFLAGS : p.fuse_final;
  const int vc_sorted = VFLAGS ? 1 : p.sorted;
  const int vc_l2h = VFLAGS ? 1 : p.l2h;
  const int vc_wpair = VFLAGS ? 1 : p.wpair;
'''
    assert body.count(anchor) == 1
    body = body.replace(anchor, anchor + constants)
    src = src[:start] + body + src[end:]
    dispatch = 'static void dispatch(int mode, int cfg, const GemmParams& p, int gm, cudaStream_t st) {\n'
    guard = '''static bool vc_admit(int mode, int cfg, const GemmParams& p) {
  return (mode == 1 || mode == 2) && cfg == 50 && p.dyn && p.fastsf == 1 &&
         p.M > 64 && p.M <= 256 && p.sorted == 1 && p.l2h == 1 && p.wpair == 1;
}

'''
    replace(dispatch, guard + dispatch)
    old = '''  if (p.dyn && cfg == 50) {   
    if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);
    else Launcher<2, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);
'''
    new = '''  if (p.dyn && cfg == 50) {   
    if (vc_admit(mode, cfg, p) && p.fuse_final == 0x10800000) {
      if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, true, true, true, true, 0x10800000>::run(p, gm, st);
      else Launcher<2, 8, 2, 32, 2, 1, true, true, true, true, 0x10800000>::run(p, gm, st);
    } else if (vc_admit(mode, cfg, p) && p.fuse_final == 0x18a28000) {
      if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, true, true, true, true, 0x18a28000>::run(p, gm, st);
      else Launcher<2, 8, 2, 32, 2, 1, true, true, true, true, 0x18a28000>::run(p, gm, st);
    } else if (mode == 1) Launcher<1, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);
    else Launcher<2, 8, 2, 32, 2, 1, true, true, true, true>::run(p, gm, st);
'''
    replace(old, new)
    old = '  return s;\n}\n'
    info = ''
    for flag in ('0x10800000', '0x18a28000'):
        for mode in (1, 2):
            info += '  s += "vc ' + flag + ' " + Launcher<' + str(mode) + ', 8, 2, 32, 2, 1, true, true, true, true, ' + flag + '>::info();\n'
    replace(old, info + old)
    return src.replace('namespace cxhct1 {', 'namespace cxlvc1 {').replace('cxhct1::', 'cxlvc1::')

def _nf_build(kind):
    return load_inline(
        name='cx_layer_verify_policy_const_v1_' + str(kind),
        cpp_sources=MOE_CPP_SRC, cuda_sources=_nf_source(kind),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

# T157: bind five fixed policies only for the 2..8-token fused MoE.
# The complete C++ admission guard retains the dynamic implementation for
# every other policy. Arithmetic, routing, synchronization and formats stay.
import re as _cxl_b5_re


def _cxl_b5_source():
    src = MOE_CUDA_SRC

    def replace(old, new, count=1):
        nonlocal src
        assert src.count(old) == count, (old[:80], src.count(old), count)
        src = src.replace(old, new)

    decl = 'template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F = false, bool FDIV = false>'
    replace(decl, decl[:-1] + ', int DFLAGS = 0>', 2)
    args = 'MODE, NW, RPW, BT, NS, SU, FAST, DYN, ACC2F, FDIV'
    replace('gemm_kernel<' + args + '>', 'gemm_kernel<' + args + ', DFLAGS>', 3)
    occ = 'template <int MODE, int NW, int RPW, int BT, int NS, int SU, int FAST, bool DYN, bool ACC2F, bool FDIV> int Launcher<' + args + '>::occ = 0;'
    replace(occ, occ.replace('bool FDIV>', 'bool FDIV, int DFLAGS>').replace(args + '>', args + ', DFLAGS>'))
    start = src.index(decl[:-1] + ', int DFLAGS = 0>\n__global__ void __launch_bounds__')
    end = src.index('template <int NSUM>', start)
    body = src[start:end]
    assert body.count('gemm_kernel(GemmParams p)') == 1 and body.count('__global__') == 1
    anchor = '  constexpr bool FUSED = MODE == 3;\n'
    assert body.count(anchor) == 1
    head, tail = body.split(anchor)
    for field, name in (('sorted', 'vd_sorted'), ('l2h', 'vd_l2h'),
                        ('wpair', 'vd_wpair'), ('krot', 'vd_krot'), ('hintm', 'vd_hintm')):
        pattern = r'(?<![\w.])p\.' + field + r'\b'
        assert not _cxl_b5_re.search(pattern, head), field
        tail, count = _cxl_b5_re.subn(pattern, name, tail)
        assert count > 0, field
    constants = (
        '  static_assert(DFLAGS == 0 || (DFLAGS == 1 && FUSED && FAST == 2), "decode policy");\n'
        '  const int vd_sorted = DFLAGS ? 0 : p.sorted;\n'
        '  const int vd_l2h = DFLAGS ? 0 : p.l2h;\n'
        '  const int vd_wpair = DFLAGS ? 0 : p.wpair;\n'
        '  const int vd_krot = DFLAGS ? 1 : p.krot;\n'
        '  const int vd_hintm = DFLAGS ? 7 : p.hintm;\n')
    src = src[:start] + head + anchor + constants + tail + src[end:]
    guard = (
        'static bool vd_admit(const GemmParams& p) {\n'
        '  return p.fastsf == 2 && p.M >= 2 && p.M <= 8 && p.sorted == 0 && p.l2h == 0 && p.wpair == 0 && p.krot == 1 && p.hintm == 7;\n'
        '}\n\n')
    dispatch = 'static void dispatch(int mode, int cfg, const GemmParams& p, int gm, cudaStream_t st) {\n'
    replace(dispatch, guard + dispatch)
    launcher = 'Launcher<3, 4, 1, 8, 2, 4, 2, true>'
    bound = launcher[:-1] + ', false, false, 1>'
    replace(launcher + '::run(p, gm, st);',
            '{ if (vd_admit(p)) ' + bound + '::run(p, gm, st); else ' + launcher + '::run(p, gm, st); }')
    replace('  return s;\n}\n', '  s += "vd " + ' + bound + '::info();\n  return s;\n}\n')
    replace('namespace mk {', 'namespace cxlb5small {')
    return src.replace('mk::', 'cxlb5small::')


def _cxl_b5_build():
    return load_inline(
        name='cx_layer_small_b5_v1', cpp_sources=MOE_CPP_SRC,
        cuda_sources=_cxl_b5_source(),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)


_CXL_B5_PARENT_PREPARE = prepare
_CXL_B5_PARENT_KERNEL = kernel_fn


def prepare(weights):
    built = {}

    def build():
        try:
            built['module'] = _cxl_b5_build()
        except Exception as error:
            built['error'] = error

    worker = _pb_threading.Thread(target=build)
    worker.start()
    try:
        state = _CXL_B5_PARENT_PREPARE(weights)
    finally:
        worker.join()
    if 'error' in built:
        raise built['error']
    module = built['module']
    module.init_all()
    state['moe']['cxl_b5_mod'] = _PWMod(module, state['moe'])
    return state


def kernel_fn(data, state):
    if 2 <= data['config']['tokens'] <= 8:
        module = state['moe'].get('cxl_b5_mod')
        if module is not None:
            moe = dict(state['moe'], mod=module)
            return _CXL_B5_PARENT_KERNEL(data, dict(state, moe=moe))
    return _CXL_B5_PARENT_KERNEL(data, state)

# T165: V13E weight-row permutation and paired BF16 stores.
_P237_MODE = 2
_P237_CACHE = {}
_P237_PARENT_PREPARE = prepare
_P237_PARENT_KERNEL = kernel_fn
_P237_PARENT_V13U = _v13u
_P237_PICK = dict(cs=1, ns=8, epi=8, kw=2, wave=128)


def _p237_source(mode):
    assert mode in (1, 2)
    src = _V13E_SRC
    signature = '\nv13('
    assert src.count(signature) == 1
    src = src.replace(signature, '\np237_v13(')
    if mode == 1:
        return src
    oldrow = 'const int r = row0 + warp * 16 + gq;'
    newrow = 'const int r = row0 + warp * 16 + 2 * gq;'
    oldstore = '''                        o[(u64)tok * N] = bf16_rn(acc[4 * j + e]);
                        o[(u64)tok * N + 8] = bf16_rn(acc[4 * j + 2 + e]);'''
    newstore = '''                        const u32 pair = (u32)bf16_rn(acc[4 * j + e])
                                       | ((u32)bf16_rn(acc[4 * j + 2 + e]) << 16);
                        *reinterpret_cast<u32*>(o + (u64)tok * N) = pair;'''
    assert src.count(oldrow) == 2 and src.count(oldstore) == 1
    # First row site belongs to direct EPI8. The later EPI10 site stays native.
    src = src.replace(oldrow, newrow, 1).replace(oldstore, newstore)
    inverse = src.replace(newrow, oldrow, 1).replace(newstore, oldstore)
    assert inverse.replace('\np237_v13(', signature) == _V13E_SRC
    return src


def _p237_kernel(tokn, cs, ns, epi, kw, wave, trig, mode):
    assert mode in (1, 2) and cs == 1 and epi == 8 and kw == 2
    key = (tokn, cs, ns, epi, kw, wave, trig, mode)
    found = _P237_CACHE.get(key)
    if found is None:
        src = _p237_source(mode).replace('{WGMMA}', _w1z_wgmma_src(tokn))
        for name, val in zip(('TOKN', 'CS', 'NS', 'EPI', 'KW', 'WAVE', 'ETRIG'), key[:-1]):
            src = src.replace('{' + name + '}', str(int(val)))
        src = src.replace('{PW}', '0')
        mod = cupy.RawModule(code=src, options=('-std=c++17', '-arch=sm_90a'))
        k = mod.get_function('p237_v13')
        k.max_dynamic_shared_size_bytes = _v13_smem(tokn, ns)
        fn = k.kernel if isinstance(k, cupy.RawKernel) else k
        found = (k, int(fn.ptr))
        _P237_CACHE[key] = found
    return found


def _p237_pack(w, wave):
    if (w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_cuda or
            not w.is_contiguous() or w.shape[0] % 64 or w.shape[1] % 64 or w.shape[1] < 256):
        return None
    n, k = w.shape
    if wave < 0 or (wave and (n // 64) % wave):
        return None
    rows = torch.arange(n, device=w.device)
    perm = (rows // 16) * 16 + 2 * (rows % 8) + (rows % 16) // 8
    inverse = (rows // 16) * 16 + (rows % 16) // 2 + (rows & 1) * 8
    reordered = w[perm].contiguous()
    if not torch.equal(reordered[inverse].view(torch.int16), w.view(torch.int16)):
        raise RuntimeError('p237 BF16 row permutation inverse failed')
    blk = _v13_pack(reordered)
    if blk is None or not _v13_exact(blk, reordered):
        return None
    if wave:
        blk = _v13_wave(blk, n, k, 1, wave)
        if blk is None:
            return None
    return (blk, n, k)


def _p237_run(x, ent, p, mode):
    if (mode not in (1, 2) or ent is None or p['cs'] != 1 or p['epi'] != 8 or p['kw'] != 2 or
            x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 16):
        return None
    blk, n, k = ent
    m = x.shape[0]
    if (x.shape[1] != k or not 65 <= m <= 128 or n % 64 or k % 64 or k < 256 or
            blk.dtype != torch.uint8 or blk.device != x.device or not blk.is_contiguous() or
            blk.data_ptr() % 16 or blk.numel() != (n // 64) * (k // 64) * _V13_WB or
            p['wave'] < 0 or (p['wave'] and (n // 64) % p['wave'])):
        return None
    tokn = (m + V13_R - 1) // V13_R * V13_R
    if _v13_smem(tokn, p['ns']) > 227 * 1024:
        return None
    kern = _p237_kernel(tokn, p['cs'], p['ns'], p['epi'], p['kw'], p['wave'], V13E_TRIG, mode)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    tbuf, ax = _tmap_x(x.data_ptr(), k, m, k * 2, 64, tokn)
    op, zp = ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(blk.data_ptr())
    mm, nn, kk = ctypes.c_int32(m), ctypes.c_int32(n), ctypes.c_int32(k)
    params = (ctypes.c_void_p * 7)(ax, ctypes.addressof(op), ctypes.addressof(mm),
        ctypes.addressof(nn), ctypes.addressof(kk), ctypes.addressof(op), ctypes.addressof(zp))
    _w1z_launch(kern, (n // 64) * p['cs'], 128 * p['kw'] + 32, _v13_smem(tokn, p['ns']), params)
    del tbuf
    return out


def prepare(weights):
    state = _P237_PARENT_PREPARE(weights)
    state['p237'] = None
    ent = state.get('v13u')
    if ent is not None and V13U_P == _P237_PICK:
        w = state['dense']['unpooler']
        packed = _p237_pack(w, V13U_P['wave'])
        if packed is not None:
            state['p237'] = (ent, w, packed)
            for mode in (2,):
                _p237_kernel(128, 1, 8, 8, 2, 128, V13E_TRIG, mode)
    return state


def _v13u(x, state):
    saved = state.get('p237')
    mode = _P237_MODE
    if (mode in (1, 2) and saved is not None and V13U_P == _P237_PICK and
            V13E_ON and PDL and _W1Z_EX and V13U_PW == 0 and V13_R == 8 and
            saved[0] is state.get('v13u') and saved[1] is state['dense']['unpooler']):
        ent = saved[0] if mode == 1 else saved[2]
        out = _p237_run(x, ent, V13U_P, mode)
        if out is not None:
            return out
    return _P237_PARENT_V13U(x, state)



def kernel_fn(data, state):
    try:
        return _P237_PARENT_KERNEL(data, state)
    finally:
        _ORS_SLIDING[0] = False

# T171: keep row-half down work only for experts with at most eight tokens.
# The native whole-item path covers every other expert without changing formats.
_H8171_PARENT_SOURCE = _nf_source
_H8171_EDITS = (
    ('c16 += (T >= 1 && T <= 16) ? 1 : 0;',
     'c16 += (T >= 1 && T <= 8) ? 1 : 0;'),
    ('        if (ng <= 1) stage_half(std::integral_constant<int, 1>{}, spc);\n'
     '        else stage_half(std::integral_constant<int, 2>{}, spc);\n',
     '        stage_half(std::integral_constant<int, 1>{}, spc);\n'),
)


def _nf_source(kind):
    src = _H8171_PARENT_SOURCE(kind)
    if kind == 0:
        return src
    for old, new in _H8171_EDITS:
        assert src.count(old) == 1
        src = src.replace(old, new)
    return src.replace('namespace cxlvc1 {', 'namespace cxh8171 {').replace('cxlvc1::', 'cxh8171::')


def _nf_build(kind):
    return load_inline(
        name='cx_layer_verify_h8171_v1_' + str(kind),
        cpp_sources=MOE_CPP_SRC, cuda_sources=_nf_source(kind),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

# T195/C7: retain the exact native FP32 signed exponential as weight data.
# The 65..128 row class fits one boundary CTA per SM on H200. Larger row
# classes retain the parent because this kernel's final-boundary register
# allocation cannot sustain the parent's two resident 512-thread CTAs.
_CXL79_PARENT_PREPARE = prepare
_CXL79_PARENT_BOUNDARY = _boundary

@triton.jit
def _cxl79_packed_exp (stream_ptr ,br_ptr ,gate_ptr ,gpost_ptr ,wnext_ptr ,out_stream_ptr ,out_bf16_ptr ,out_f32_ptr ,BR_COLS :tl .constexpr ,HAS_GPOST :tl .constexpr ,WRITE_F32 :tl .constexpr ,TEMP :tl .constexpr ):
  _tec .gdc_wait ()
  _tec .gdc_launch_dependents ()
  t =tl .program_id (0 )
  cols =tl .arange (0 ,8192 )
  if BR_COLS ==8192 :
    br =tl .load (br_ptr +t *BR_COLS +cols ).to (tl .float32 )
  else :
    br =tl .load (br_ptr +t *BR_COLS +cols ,mask =cols <BR_COLS ,other =0.0 ).to (tl .float32 )
  s =tl .load (stream_ptr +t *8192 +cols )
  signed_e = tl.load(gate_ptr + cols)
  nonnegative = (signed_e.to(tl.int32, bitcast=True) & -2147483648) == 0
  wn =1.0 +tl .load (wnext_ptr +cols ).to (tl .float32 )
  if HAS_GPOST :
    br =br *(1.0 +tl .load (gpost_ptr +cols ).to (tl .float32 ))
  r1 =tl .rsqrt (tl .sum (br *br ,0 )/8192.0 +1e-8 )
  e = tl.abs(signed_e)
  inv = 1.0 / (1.0 + e)
  small = e * inv
  beta = tl.where(nonnegative, inv, small)
  minus = tl.where(nonnegative, small, inv)
  alpha = tl.sqrt(tl.maximum(minus * (1.0 + beta), 1e-3))
  s2 = tl.fma(beta, br * r1, alpha * s)
  tl .store (out_stream_ptr +t *8192 +cols ,s2 )
  r2 =tl .rsqrt (tl .sum (s2 *s2 ,0 )/8192.0 +1e-5 )
  hcur =s2 *r2 *wn 
  tl .store (out_bf16_ptr +t *8192 +cols ,hcur .to (tl .bfloat16 ))
  if WRITE_F32 :
    tl .store (out_f32_ptr +t *8192 +cols ,hcur )

@triton.jit
def _cxl79_prepare_exp(gate_ptr, packed_ptr, N:tl.constexpr, TEMP:tl.constexpr, BLOCK:tl.constexpr):
  cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
  g = tl.load(gate_ptr + cols, mask=cols < N, other=0.0).to(tl.float32) / TEMP
  e = tl.exp(-tl.abs(g))
  sign = tl.where(g >= 0.0, 0, -2147483648)
  packed = (e.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
  tl.store(packed_ptr + cols, packed, mask=cols < N)

def prepare(weights):
    state = _CXL79_PARENT_PREPARE(weights)
    gates = {}
    for name in ('attn_residual_gate', 'ffn_residual_gate'):
        gate = state['vec'][name]
        if gate.dtype != torch.bfloat16 or not gate.is_contiguous() or gate.numel() != 8192:
            continue
        packed = torch.empty_like(gate, dtype=torch.float32)
        _cxl79_prepare_exp[(triton.cdiv(gate.numel(), 256),)](
            gate, packed, N=gate.numel(), TEMP=RESIDUAL_TEMPERATURE, BLOCK=256)
        gates[gate.data_ptr()] = packed
    state['_cxl79_gates'] = gates
    return state

def _boundary(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols,
              has_gpost, write_f32, state, zss=None, zst=1):
    tokens = stream.shape[0]
    packed = state.get('_cxl79_gates', {}).get(gate.data_ptr())
    if (tokens <= CLUSTER_BOUNDARY_MAX_TOKENS or tokens > 128 or packed is None
            or stream.shape[1] != 8192 or zss is not None):
        return _CXL79_PARENT_BOUNDARY(stream, br, gate, gpost, wnext, out_stream,
                                     out_h, out_h32, br_cols, has_gpost, write_f32,
                                     state, zss, zst)
    _cxl79_packed_exp[(tokens,)](
        stream, br, packed, gpost, wnext, out_stream, out_h, out_h32,
        BR_COLS=br_cols, HAS_GPOST=bool(has_gpost), WRITE_F32=bool(write_f32),
        TEMP=RESIDUAL_TEMPERATURE, num_warps=16, launch_pdl=PDL)

# T218: adapted WGS MoE portions from vjeux/okc-2026,
# commit f35a41ee, distributed under Apache-2.0. Full license follows.
# Changes: isolated WGS build, per-call scratch initialization, padding writes,
# async-proxy fence, native operand scale, and P136 host integration.
#                                  Apache License
#                            Version 2.0, January 2004
#                         http://www.apache.org/licenses/
# 
#    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
# 
#    1. Definitions.
# 
#       "License" shall mean the terms and conditions for use, reproduction,
#       and distribution as defined by Sections 1 through 9 of this document.
# 
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
# 
#       "Legal Entity" shall mean the union of the acting entity and all
#       other entities that control, are controlled by, or are under common
#       control with that entity. For the purposes of this definition,
#       "control" means (i) the power, direct or indirect, to cause the
#       direction or management of such entity, whether by contract or
#       otherwise, or (ii) ownership of fifty percent (50%) or more of the
#       outstanding shares, or (iii) beneficial ownership of such entity.
# 
#       "You" (or "Your") shall mean an individual or Legal Entity
#       exercising permissions granted by this License.
# 
#       "Source" form shall mean the preferred form for making modifications,
#       including but not limited to software source code, documentation
#       source, and configuration files.
# 
#       "Object" form shall mean any form resulting from mechanical
#       transformation or translation of a Source form, including but
#       not limited to compiled object code, generated documentation,
#       and conversions to other media types.
# 
#       "Work" shall mean the work of authorship, whether in Source or
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       (an example is provided in the Appendix below).
# 
#       "Derivative Works" shall mean any work, whether in Source or Object
#       form, that is based on (or derived from) the Work and for which the
#       editorial revisions, annotations, elaborations, or other modifications
#       represent, as a whole, an original work of authorship. For the purposes
#       of this License, Derivative Works shall not include works that remain
#       separable from, or merely link (or bind by name) to the interfaces of,
#       the Work and Derivative Works thereof.
# 
#       "Contribution" shall mean any work of authorship, including
#       the original version of the Work and any modifications or additions
#       to that Work or Derivative Works thereof, that is intentionally
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       or by an individual or Legal Entity authorized to submit on behalf of
#       the copyright owner. For the purposes of this definition, "submitted"
#       means any form of electronic, verbal, or written communication sent
#       to the Licensor or its representatives, including but not limited to
#       communication on electronic mailing lists, source code control systems,
#       and issue tracking systems that are managed by, or on behalf of, the
#       Licensor for the purpose of discussing and improving the Work, but
#       excluding communication that is conspicuously marked or otherwise
#       designated in writing by the copyright owner as "Not a Contribution."
# 
#       "Contributor" shall mean Licensor and any individual or Legal Entity
#       on behalf of whom a Contribution has been received by Licensor and
#       subsequently incorporated within the Work.
# 
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#       Work and such Derivative Works in Source or Object form.
# 
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       (except as stated in this section) patent license to make, have made,
#       use, offer to sell, sell, import, and otherwise transfer the Work,
#       where such license applies only to those patent claims licensable
#       by such Contributor that are necessarily infringed by their
#       Contribution(s) alone or by combination of their Contribution(s)
#       with the Work to which such Contribution(s) was submitted. If You
#       institute patent litigation against any entity (including a
#       cross-claim or counterclaim in a lawsuit) alleging that the Work
#       or a Contribution incorporated within the Work constitutes direct
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#       as of the date such litigation is filed.
# 
#    4. Redistribution. You may reproduce and distribute copies of the
#       Work or Derivative Works thereof in any medium, with or without
#       modifications, and in Source or Object form, provided that You
#       meet the following conditions:
# 
#       (a) You must give any other recipients of the Work or
#           Derivative Works a copy of this License; and
# 
#       (b) You must cause any modified files to carry prominent notices
#           stating that You changed the files; and
# 
#       (c) You must retain, in the Source form of any Derivative Works
#           that You distribute, all copyright, patent, trademark, and
#           attribution notices from the Source form of the Work,
#           excluding those notices that do not pertain to any part of
#           the Derivative Works; and
# 
#       (d) If the Work includes a "NOTICE" text file as part of its
#           distribution, then any Derivative Works that You distribute must
#           include a readable copy of the attribution notices contained
#           within such NOTICE file, excluding those notices that do not
#           pertain to any part of the Derivative Works, in at least one
#           of the following places: within a NOTICE text file distributed
#           as part of the Derivative Works; within the Source form or
#           documentation, if provided along with the Derivative Works; or,
#           within a display generated by the Derivative Works, if and
#           wherever such third-party notices normally appear. The contents
#           of the NOTICE file are for informational purposes only and
#           do not modify the License. You may add Your own attribution
#           notices within Derivative Works that You distribute, alongside
#           or as an addendum to the NOTICE text from the Work, provided
#           that such additional attribution notices cannot be construed
#           as modifying the License.
# 
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       for use, reproduction, or distribution of Your modifications, or
#       for any such Derivative Works as a whole, provided Your use,
#       reproduction, and distribution of the Work otherwise complies with
#       the conditions stated in this License.
# 
#    5. Submission of Contributions. Unless You explicitly state otherwise,
#       any Contribution intentionally submitted for inclusion in the Work
#       by You to the Licensor shall be under the terms and conditions of
#       this License, without any additional terms or conditions.
#       Notwithstanding the above, nothing herein shall supersede or modify
#       the terms of any separate license agreement you may have executed
#       with Licensor regarding such Contributions.
# 
#    6. Trademarks. This License does not grant permission to use the trade
#       names, trademarks, service marks, or product names of the Licensor,
#       except as required for reasonable and customary use in describing the
#       origin of the Work and reproducing the content of the NOTICE file.
# 
#    7. Disclaimer of Warranty. Unless required by applicable law or
#       agreed to in writing, Licensor provides the Work (and each
#       Contributor provides its Contributions) on an "AS IS" BASIS,
#       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#       implied, including, without limitation, any warranties or conditions
#       of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#       PARTICULAR PURPOSE. You are solely responsible for determining the
#       appropriateness of using or redistributing the Work and assume any
#       risks associated with Your exercise of permissions under this License.
# 
#    8. Limitation of Liability. In no event and under no legal theory,
#       whether in tort (including negligence), contract, or otherwise,
#       unless required by applicable law (such as deliberate and grossly
#       negligent acts) or agreed to in writing, shall any Contributor be
#       liable to You for damages, including any direct, indirect, special,
#       incidental, or consequential damages of any character arising as a
#       result of this License or out of the use or inability to use the
#       Work (including but not limited to damages for loss of goodwill,
#       work stoppage, computer failure or malfunction, or any and all
#       other commercial damages or losses), even if such Contributor
#       has been advised of the possibility of such damages.
# 
#    9. Accepting Warranty or Additional Liability. While redistributing
#       the Work or Derivative Works thereof, You may choose to offer,
#       and charge a fee for, acceptance of support, warranty, indemnity,
#       or other liability obligations and/or rights consistent with this
#       License. However, in accepting such obligations, You may act only
#       on Your own behalf and on Your sole responsibility, not on behalf
#       of any other Contributor, and only if You agree to indemnify,
#       defend, and hold each Contributor harmless for any liability
#       incurred by, or claims asserted against, such Contributor by reason
#       of your accepting any such warranty or additional liability.
# 
#    END OF TERMS AND CONDITIONS
# 
#    APPENDIX: How to apply the Apache License to your work.
# 
#       To apply the Apache License to your work, attach the following
#       boilerplate notice, with the fields enclosed by brackets "[]"
#       replaced with your own identifying information. (Don't include
#       the brackets!)  The text should be enclosed in the appropriate
#       comment syntax for the file format. We also recommend that a
#       file or class name and description of purpose be included on the
#       same "printed page" as the copyright notice for easier
#       identification within third-party archives.
# 
#    Copyright [yyyy] [name of copyright owner]
# 
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
# 
#        http://www.apache.org/licenses/LICENSE-2.0
# 
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

# KPERM3 portions Copyright 2026 alygg77, commit 6cae49a639ee,
# from alygg77/okc-muse-spark-kernels, Apache-2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# SC6 portions Copyright 2026 team keell0renz (Bohdan Agarkov), commit
# 890809cee421500b00126d084e81b338ef9181ab, Apache-2.0.
# Both build on vjeux/okc-2026 f35a41e (Apache-2.0), credited above.
# Changes: only exact weight/activation layout and lossless scale encoding;
# retain T218 precision, per-call scratch, padding, joins and schedule.

# WPR range scan: cc-mega adaptation of the credited keell0renz source.
_WGS218_SOURCE = '#ifndef CXWGS_KZ\n#define CXWGS_KZ 0\n#endif\n#define CXWGS_DQ8 1\n#ifndef CXWGS_KPERM\n#define CXWGS_KPERM 1\n#endif\n#ifndef CXWGS_SC6\n#define CXWGS_SC6 1\n#endif\nstatic_assert(!CXWGS_SC6 || CXWGS_KPERM, "SC6 requires the KPERM3 scale layout");\n\n// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.\n#include <cuda_bf16.h>\n#include <type_traits>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#define OKC_DEBUG 0\n#define OKC_USE_TMA 1\n#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores\n#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0\'s barrier inits\n#define OKC_WGSFINSS 1  // WGS: the final pass forms each route\'s sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_FINCOL\n#define OKC_FINCOL 1\n#endif\n#define OKC_WGMIN 9\n#define OKC_XPRE 1\n#define FAST1_ARCH 1\n#ifndef OKC_FAST1\n#define OKC_FAST1 3\n#endif\n#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)\n#ifndef OKC_CPFF\n#define OKC_CPFF 1\n#endif\n#ifndef OKC_FCOSTBB\n#define OKC_FCOSTBB OKC_FCOSTB\n#endif\n#define OKC_FCOSTSB OKC_FCOST\n#define OKC_DYN 1\n#ifndef OKC_DYNK\n#define OKC_DYNK 4\n#endif\n#define OKC_TDYN 0\n#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)\n#define OKC_FT_T 64\n#ifndef OKC_SPLIT\n#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)\n#endif\n#ifndef OKC_TINY\n#define OKC_TINY 0\n#endif\n#ifndef OKC_NW\n#define OKC_NW 8\n#endif\n#ifndef OKC_EARLYN\n#define OKC_EARLYN 1\n#endif\n#define OKC_BIGM 64\n#define OKC_XPF 0\n#ifndef OKC_CPF\n#define OKC_CPF 1\n#endif\n#define OKC_FATSTATIC 1\n#define OKC_FCOST 40\n#ifndef OKC_FCOSTB\n#define OKC_FCOSTB 40\n#endif\n#ifndef OKC_WS\n#define OKC_WS 0  // tiny build: one extra helper warp issues the ring\'s TMA copies and runs every skinny epilogue\n#endif\n#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped\n#ifndef OKC_WGS\n#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp\n#endif\n#define SILU_DIV(a, b) __fdividef((a), (b))\n#ifndef OKC_UWARP\n#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers\n#endif\n#if OKC_UWARP\n#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)\n#else\n#define WARP_IDX(t) ((t) >> 5)\n#endif\n#ifndef OKC_PRMTSC\n#define OKC_PRMTSC 0\n#endif\n#ifndef OKC_FINPF\n#define OKC_FINPF 0   // skinny builds: final item\'s topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)\n#endif\n#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp\n#define OKC_NOLOAD 0\n\nnamespace cxwgs218 {\n\n#ifndef OKC_L2H\n#define OKC_L2H 1\n#endif\n#if OKC_L2H\n// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in\n// the same call (evict last). Hints only: the math and the memory traffic\'s results are unchanged.\n#define L2H_SUFFIX ".L2::cache_hint"\n#define L2H_OPERAND ", %4"\n#define L2H_ARG , "l"(0x12F0000000000000ull)\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {\n  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");\n}\n__device__ __forceinline__ void st_keep_f32(float* a, float v) {\n  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");\n}\n#else\n#define L2H_SUFFIX ""\n#define L2H_OPERAND ""\n#define L2H_ARG\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }\n__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }\n#endif\n\nconstexpr int HD = 4096, ID = 4096;\nconstexpr int NW = OKC_NW, NT = NW * 32;\nconstexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)\nconstexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n#if OKC_WS || OKC_WGS\n// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)\n#define CTA_SYNC() asm volatile("bar.sync 1, %0;\\n" ::"n"(NT) : "memory")\n#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")\n#else\n#define CTA_SYNC() __syncthreads()\n#endif\nconstexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)\n#define OKC_SKT 8\nconstexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)\nconstexpr int RED_W = OKC_SKT > 8 ? 8 : 4;\nstatic_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");\nconstexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)\nconstexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks\nconstexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;\nconstexpr int RB_A_LOG = 9, RB_B_LOG = 8;\nstatic_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");\nconstexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A\n// dynamic tail: the last pool units of a phase\'s skinny work are claimed at run time (OKC_DYNK per CTA)\n__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }\nstatic_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");\nstatic_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)\nconstexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;\nconstexpr int XP_SK = HD + 8;   // skinny x row pitch (bf16)\nconstexpr int KS = 256;         // fat: K per x stage (4 chunks)\nconstexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)\nconstexpr int NST = 3;          // fat x stages\nconstexpr float TWO62 = 128.0f;  // port: native /128 decoded operand scale\n\nstruct Params {\n  const uint4* wA; const uint4* sA; const float* gsA;\n  const uint4* wB; const uint4* sB; const float* gsB;\n  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here\n  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)\n  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)\n  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)\n  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]\n  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]\n  int* xready;                           // WGS: per job, rows of xA written\n  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n#if CXWGS_KZ\n  float* fixb;                           // kept: split-unit partials, counts, doneAs (all zero between calls)\n#endif\n  uint32_t zero;  // always 0 (opaque to the compiler)\n  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;\n  int M, lo, nloc;\n  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit\n  int* doneA;      // [JMAX]\n  __nv_bfloat16* inter;  // [EMAX, ID]\n  float* ybuf;     // [EMAX, HD]\n  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1\n  float* ss1;      // [EMAX]\n  __nv_bfloat16* out;\n  unsigned long long* dbg;\n};\n\nstruct Smem {\n  uint32_t lut[256];\n#if !OKC_WGS\n  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums\n#else\n  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)\n#endif\n#if OKC_WS\n  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free\n  int wsr[4];                          // WS: this CTA\'s phase A and phase B unit ranges\n#endif\n#if OKC_WGS\n  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty\n  int wglast[4];      // WGS: this warpgroup completed a split unit\n  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job\n  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job\n  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)\n  uint32_t wtot;      // WGS: phase-A total cost\n  uint32_t wtotB;     // WGS: phase-B total cost\n#else\n  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)\n#endif\n#if OKC_WGS\n  int wgr[4];         // WGS: this CTA\'s phase A and phase B unit ranges\n#endif\n  int seq, fseq, preissued, preissuedB;\n  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue\'s job -> expert map)\n  void* xbuf_ptr;\n  int cnt[64], off[64];\n  int wc[NW][32];\n  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];\n  int njF, njS, unit;\n  int gen;          // the grid barrier\'s generation at launch start (+1 per launch): picks this launch\'s ss copy\n  float* ssp;       // this launch\'s ss copy\n  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)\n  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)\n  int unit_next, unit_next2;\n  signed char eid[EMAX];\n  short ent[EMAX];   // sorted entries (token*8+slot) by expert\n  short pos[EMAX];   // entry -> pair position, -1 if not local\n};\n\n// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide\n// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up\n__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {\n  const int p = a * c;\n  int q = __float2int_rz((float)p * rG);\n  if (q * G > p) --q;\n  else if ((q + 1) * G <= p) ++q;\n  return q;\n}\n__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)\n__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,\n                                         uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {\n  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);\n  int sz = valid ? 16 : 0;\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" ::"r"(s), "l"(gmem), "r"(sz));\n}\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\\n" ::); }\ntemplate <int N>\n__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\\n" ::"n"(N)); }\n#define DBG(k) do {} while (0)\nextern __shared__ __align__(16) unsigned char smem_raw[];\n__device__ __forceinline__ float* ss_cur();  // this launch\'s ss copy (defined after Smem users)\n__device__ __forceinline__ int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p));\n  return v;\n}\n\n// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).\n// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,\n// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.\n__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  constexpr uint32_t M = 0x81C081C0u;\n  r0 = q & M;\n#if CXWGS_DQ8\n  {  // P136 dequant_s2: r1 = rotl 10, r2 = rotl 13 (written as rotl 10 << 3: bits 0..2 are not in M), r3 = carry-free gather\n    const uint32_t v = __funnelshift_l(q, q, 10);\n    r1 = v & M;\n    r2 = (v << 3) & M;\n    r3 = ((q & 0x001B001Bu) * 0x1084u) & M;\n    return;\n  }\n#endif\n  r1 = __funnelshift_r(q, q, 6) & M;\n  r2 = __funnelshift_r(q, q, 10) & M;\n  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:\n  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)\n  r1 = (q * 16u) & M;\n  r2 = __funnelshift_l(q, q, 10) & M;\n  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);\n  return;\n  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe\n  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates\n  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);\n}\n\n\n// ---------------------------------------------------------------- routing prologue (every CTA, identical result)\n__device__ void early_issue(const Params& p, Smem& S);\n__device__ void route(const Params& p, Smem& S) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const int E = p.M * 8;\n  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;\n  const int i0 = warp * CH, i1 = min(E, i0 + CH);\n  constexpr int ROUNDS = (EMAX + NT - 1) / NT;\n  int ids[ROUNDS], ranks[ROUNDS];\n  S.wc[warp][lane] = 0;\n  // Every warp owns exactly the same contiguous input range as native route.\n  // Keep its inputs in registers; the two histogram/entry passes reuse them.\n#pragma unroll\n  for (int k = 0; k < ROUNDS; ++k) {\n    const int i = i0 + 32 * k + lane;\n    const int raw = i < i1 ? __ldg(p.topk_ids + i) - p.lo : -1;\n    ids[k] = raw >= 0 && raw < p.nloc ? raw : -1;\n  }\n  __syncwarp();  // the whole warp\'s histogram has been initialized\n#pragma unroll\n  for (int k = 0; k < ROUNDS; ++k) {\n    if (i0 + 32 * k < i1) {  // warp-uniform; inactive groups have no entries\n      const int e = ids[k];\n      const unsigned peers = __match_any_sync(0xffffffffu, e);\n      // The old count is the number of this expert\'s entries in earlier groups.\n      // All readers finish before the group\'s leader updates that count.\n      const int prior = e >= 0 ? S.wc[warp][e] : 0;\n      ranks[k] = prior + __popc(peers & ((1u << lane) - 1u));\n      __syncwarp();\n      if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] = prior + __popc(peers);\n      __syncwarp();\n    }\n  }\n  CTA_SYNC();  // publish all warp counts to the unchanged expert-prefix warp\n  if (warp == 0) {\n    int c[NW];\n    int tot = 0;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }\n    int incl = tot;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }\n    int off = incl - tot;\n    S.cnt[lane] = tot;\n    S.off[lane] = off;\n    int o2 = off;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }\n    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each\n#if OKC_SPLIT\n    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");\n    const int nfj = 0;\n    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights\n#else\n    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;\n    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;\n#endif\n    int fi = nfj, si = nsj;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);\n      if (lane >= d) { fi += v1; si += v2; }\n    }\n    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);\n    int fj = fi - nfj, sj = nfTot + si - nsj;\n    for (int q = 0; q < nfj; ++q) {\n      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);\n    }\n#if OKC_SPLIT\n    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }\n#else\n    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }\n#endif\n    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }\n    __syncwarp();\n#if !OKC_WGS  // (the WGS build has no fat queue)\n    // fat queue order: largest n-tile count first (LPT), stable by job index\n    int pos = 0;\n    for (int key = FT_T / 8; key >= 1; --key) {\n      for (int f0 = 0; f0 < nfTot; f0 += 32) {\n        const int f = f0 + lane;\n        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;\n        const unsigned bal = __ballot_sync(0xffffffffu, m);\n        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;\n        pos += __popc(bal);\n      }\n    }\n#endif\n  }\n  CTA_SYNC();\n  early_issue(p, S);\n#pragma unroll\n  for (int k = 0; k < ROUNDS; ++k) {\n    const int i = i0 + 32 * k + lane;\n    const int e = ids[k];\n    if (e >= 0) {\n      const int q = S.wc[warp][e] + ranks[k];\n      S.ent[q] = (short)i;\n      S.pos[i] = (short)q;\n    } else if (i < i1) {\n      S.pos[i] = -1;\n    }\n  }\n  CTA_SYNC();  // every entry and position is final before any gather reads it\n}\n\n\n\n// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)\n// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile\n__device__ __forceinline__ float probe_q(float v) {\n  return v;\n}\n__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    if (tk < ntok) {\n      float gt = r[h] * gsc, up = r[2 + h] * gsc;\n      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));\n    }\n  }\n}\n// returns per-token partial sum of squares (2 values) for this lane\'s two tokens\n__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,\n                                      float* sq) {\n  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;\n    sq[h] = v0 * v0 + v1 * v1;\n    if (tk < ntok) {\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);\n    }\n  }\n}\n__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);\n  }\n  if (g == 0) {\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);\n  }\n}\n\n// ---------------------------------------------------------------- the persistent kernel\n\n\n// ---------------------------------------------------------------- skinny path: shared-memory weight ring\n// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.\n// Units of the CTA\'s range stream through OKC_NS smem slots (TMA bulk copies on sm_90, cp.async elsewhere).\n// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.\nconstexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;\n\n\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n#if OKC_PRMTSC\n// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the\n// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes\n// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.\n#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)\n// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the\n// ALU pipe, which the FP4 decode saturates\n#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)\n#endif\n__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(count));\n}\n__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"\n      ::"r"(smem_u32(bar)), "r"(parity) : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n  const size_t blk = (size_t)S.jE[j] * rbs + rb;\n  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,\n                                            uint4 (&x)[2 * NCH]) {\n  const int g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], st = S.jS[j];\n  {\n    const int r = g;\n    if (r < cnt) {\n      const __nv_bfloat16* row;\n      if (PB) row = p.inter + (size_t)(st + r) * ID;\n      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);\n#pragma unroll\n      for (int c = 0; c < NCH; ++c) {\n        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);\n        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);\n      }\n    } else {\n#pragma unroll\n      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);\n    }\n  }\n}\n\nconstexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16\ntemplate <bool PB>\n__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,\n                                             __nv_bfloat16* x1s) {\n  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4\n  const int cnt = S.jC[j], st = S.jS[j];\n  for (int i = lane; i < 8 * 64; i += 32) {\n    const int r = i >> 6, c = i & 63;\n    uint4 v = make_uint4(0, 0, 0, 0);\n    if (8 + r < cnt) {\n      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;\n      v = PB ? __ldcg(src) : __ldg(src);\n    }\n    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;\n  }\n  __syncwarp();\n}\n\n#if SKDYN\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows\n  const int rsh = PB ? RB_B_LOG : RB_A_LOG;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight\n  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;\n  bool exh = poolBase >= nSall;\n  int* pctr = p.ctr + (PB ? 1 : 0);\n  auto take = [&]() -> int {\n    if (snext < v1) return snext++;\n    if (exh) return -1;\n    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);\n    const int v = poolBase + cl;\n    if (v >= nSall) { exh = true; pend = -2; return -1; }\n    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill\n    if (!PB) {\n      const int jj = njF + (v >> rsh);\n      S.dync[jj] += 1;\n      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);\n    }\n    return v;\n  };\n  auto refill = [&](int sl) {\n    const int v = take();\n    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }\n    else if (cpf && preB < nB) {\n      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);\n      S.uslot[sl] = BFLAG | (v0B + preB);\n      ++preB;\n    } else {\n      S.uslot[sl] = -1;\n    }\n  };\n  if (tid == 0)\n    for (int i = pre; i < OKC_NS; ++i) {\n      const int sl = (seq0 + i) % OKC_NS;\n      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) {\n    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);\n    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);\n    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n  }\n  int nproc = 0;\n  for (int i = 0;; ++i) {\n    int v;\n    if (i < nU) {\n      v = v0 + i;  // static units: no slot lookup\n    } else {\n      v = S.uslot[(seq0 + i) % OKC_NS];\n      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B\'s prefetched units follow)\n      v &= ~BFLAG;\n    }\n    const int j = njF + (v >> rsh), rb = v & (rbs - 1);\n    float nwn0 = 0.f, nwn1 = 0.f;\n    int vn = -1;\n    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];\n    if (PB && tid < 128 && vn >= 0) {\n      const int rbq = (vn & ~BFLAG) & (rbs - 1);\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n#if OKC_NW == 16\n    // a warp covers half of an 8-warp K slice: its 4 chunks\' scale bytes are 8 of the slice lane\'s 16\n    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);\n    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);\n#else\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n#endif\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (tid == 0) {\n      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n    ++nproc;\n  }\n  seq = seq0 + nproc;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      if (nU > 0) {\n        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);\n        for (int jj = jf; jj <= jl; ++jj) {\n          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n          atomicAdd(p.doneA + jj, b - a);\n        }\n      }\n      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units\n        const int k = S.dync[jj];\n        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#else\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  if (nU <= 0) return;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  for (int i = pre; i < OKC_NS; ++i) {\n    const int sl = (seq0 + i) % OKC_NS;\n    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }\n  }\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    float nwn0 = 0.f, nwn1 = 0.f;\n    if (PB && tid < 128 && i + 1 < nU) {\n      const int rbq = (v + 1) % rbs;\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) {\n#pragma unroll\n      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i + OKC_NS - nU < nB) {\n      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);\n      ++preB;\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n  }\n  seq = seq0 + nU;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;\n      for (int jj = jf; jj <= jl; ++jj) {\n        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n        atomicAdd(p.doneA + jj, b - a);\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#endif\n\n// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens\n// ---------------------------------------------------------------- fat unit through the smem ring\n// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x\n// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile\n// for the stage is staged by cp.async into two buffers that live in slots 3..4.\nconstexpr int NSF = OKC_NSF;\ntemplate <bool PB>\n__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {\n  const int nub = PB ? UB_B : UB_A;\n  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;\n  if (threadIdx.x == 0) {\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n  }\n}\n\n// ---------------------------------------------------------------- fat units: one continuous stream per CTA\n// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps\n// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit\'s weights).\n// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem\n__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);\n}\n__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N>\n__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory"); }\ntemplate <int NTT> struct WG;\ntemplate <> struct WG<1> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<2> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<3> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<4> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<5> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<6> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<7> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<8> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\n\n// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from\n// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {\n  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads\n  // k block cc at byte offset 32 st\n  const int g = lane >> 2;\n  const uint32_t xb = smem_u32(xs);\n  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired\n  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const int sb = cc & 1;\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);\n    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact\n      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2\n      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)\n      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);\n      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);\n#define FMG0(r) bmul2((r), sg0)\n#define FMG80(r) bmul2((r), sg80)\n#define FMG1(r) bmul2((r), sg1)\n#define FMG81(r) bmul2((r), sg81)\n      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;\n      dq4((&w0.x)[st], r0, r1, r2, r3);\n      dq4((&w1.x)[st], q0, q1, q2, q3);\n      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);\n      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);\n      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);\n      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);\n#undef FMG0\n#undef FMG80\n#undef FMG1\n#undef FMG81\n    }\n    wg_fence();\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);\n      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);\n      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);\n    }\n    wg_commit();\n    if (cc >= 1) {\n      wg_wait<1>();  // the previous chunk\'s group retired: its register set may be rewritten\n#pragma unroll\n      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];\n    }\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];\n  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f\n}\n\n// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {\n  const int g = lane >> 2, t = lane & 3;\n  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);\n#if OKC_NW == 8\n  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);\n#endif\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n#if OKC_NW == 8\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n#endif\n#if OKC_PRMTSC\n    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);\n#if OKC_NW == 8\n    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);\n#endif\n#else\n    const int sh = (cc & 1) * 16;\n    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;\n    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;\n    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];\n    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];\n#endif\n    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;\n#pragma unroll\n    for (int sp = 0; sp < 2; ++sp) {\n      uint32_t a0[2][4], a1[2][4];\n      (void)a1;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int s2 = 2 * sp + h;\n        uint32_t r0, r1, r2, r3;\n        dq4((&w0.x)[s2], r0, r1, r2, r3);\n        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);\n#if OKC_NW == 8\n        dq4((&w1.x)[s2], r0, r1, r2, r3);\n        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);\n#endif\n      }\n#pragma unroll\n      for (int nt = 0; nt < NTT; ++nt) {\n        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);\n        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);\n#endif\n        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);\n#endif\n      }\n    }\n  }\n}\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const int g = lane >> 2, t = lane & 3;\n  int* ctr = p.ctr + (PB ? 1 : 0);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n  uint64_t* fb = S.bars + 5;\n  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);\n  constexpr int NKS = HD / KS;  // 16\n  int u = blockIdx.x;\n  (void)ctr;\n  if (u >= nF) return;\n  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)\n  (void)ubs;\n  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };\n  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete\n    if (PB) {\n      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }\n      CTA_SYNC();\n    }\n  };\n  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };\n  auto stage_x = [&](int j, int ks, int xsl) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int ntl = (cnt + 7) >> 3;\n    const int nrow = ntl * 8;\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n    const int per = nrow * (KS / 8);\n    if (is_nat(j)) {\n      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)\n      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);\n      for (int i = tid; i < per; i += NT) {\n        const int r = i >> 5, ch = i & 31;\n        const bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;\n        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);\n      }\n    } else {\n      for (int i = tid; i < per; i += NT) {\n        int r = i / (KS / 8), c = i - r * (KS / 8);\n        bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;\n        cp_async16(xs + r * XP_FT + c * 8, src, v);\n      }\n    }\n    cp_commit();\n  };\n  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)\n  const __nv_bfloat16* xsrc[8];\n  uint32_t xdst[8];\n  uint32_t xval = 0;\n  int xn = 0;\n  auto prep_x = [&](int j) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);\n    xval = 0;\n    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      const int i = tid + k * NT;\n      const int r = i >> 5, c = i & 31;\n      const bool v = i < per && r < cnt;\n      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;\n      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;\n      xdst[k] = r * XP_FT + c * 8;\n      if (v) xval |= 1u << k;\n    }\n  };\n  auto stage_xp = [&](int ks, int xsl) {\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n#pragma unroll\n    for (int k = 0; k < 8; ++k)\n      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);\n    cp_commit();\n  };\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  int f = S.fseq;  // ring position of the current unit\'s k-stage 0\n  int xq = 0;      // x stage parity counter\n  int j, ub;\n  job_of(u, j, ub);\n#pragma unroll\n  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));\n  wait_A(j);\n  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);\n  while (true) {\n    const int un = u + gridDim.x;\n    int jn = 0, ubn = 0;\n    if (un < nF) job_of(un, jn, ubn);\n    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];\n    const int ntile = (cnt + 7) >> 3;\n    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)\n    const bool nat = is_nat(j);\n    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;\n    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];\n#pragma unroll\n    for (int i = 0; i < FT_T / 8; ++i)\n#pragma unroll\n      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }\n    for (int ks = 0; ks < NKS; ++ks) {\n      if (OKC_XPRE) {\n        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }\n        else cp_commit();\n      } else {\n        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }\n        else cp_commit();\n      }\n      cp_wait<1>();\n      const int q = f + ks, sl = q % NSF;\n      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));\n      if (nat) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // cp.async x writes -> wgmma reads\n      CTA_SYNC();  // x stage visible to every warp\n      const unsigned char* slot = ring + sl * UNIT_BYTES;\n      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);\n      if (nat) {\n        switch (ntc) {\n          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n        }\n      } else {\n        switch (ntc) {\n          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;\n          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;\n        }\n      }\n      CTA_SYNC();  // slot sl and the x stage consumed\n      ++xq;\n      // refill: the stage NSF ahead, in this unit or the next one\n      const int kn = ks + NSF;\n      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);\n      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));\n    }\n    // epilogue of unit u (registers -> global)\n    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;\n    if (!PB) {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);\n#if OKC_NW == 8\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);\n#endif\n        }\n      __threadfence();\n      CTA_SYNC();\n      if (tid == 0) atomicAdd(p.doneA + j, 1);\n    } else {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          float sq0[2], sq1[2];\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);\n#if OKC_NW == 8\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);\n          sq0[0] += sq1[0]; sq0[1] += sq1[1];\n#else\n          (void)sq1;\n#endif\n          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);\n        }\n    }\n    f += NKS;\n    if (un >= nF) break;\n    u = un; j = jn; ub = ubn;\n  }\n  cp_wait<0>();\n  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  if (tid == 0) S.fseq = f;\n  CTA_SYNC();\n}\n\ntemplate <bool PB>\n__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  fat_stream<PB, false>(p, S, xbuf, nF, ubs);\n}\n\n\n\n// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)\n__device__ void early_issue(const Params& p, Smem& S) {\n#if FAST1_ON || OKC_WGS\n  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring\n#endif\n  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region\n    if (threadIdx.x == 0) S.preissued = 0;\n    return;\n  }\n  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);\n  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in\n  // skinny_ring issues the rest after routing, so every CTA\'s first unit is served ahead of the second ones\n  const int n = min(OKC_EARLYN, v1 - v0);\n  if (threadIdx.x == NT - 32) {\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }\n    S.preissued = n > 0 ? n : 0;\n  }\n}\n\n// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost\n#if OKC_WS\n// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)\n// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper\n// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit\'s\n// epilogue, so no CTA-wide barrier sits in the per-unit loop.\n// the last WSBLK units keep their partial buffers until the compute warps\' own epilogues: WSBLK > WSNR deadlocks the\n// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)\nstatic_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");\n#define OKC_WSRF 0\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);\ntemplate <bool PB>\n__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  const int seq0 = seq;\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  float lgs = 0.f;                             // the last phase-B unit\'s epilogue constants (warp 0)\n  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs;\n    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {\n      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);\n      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);\n      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);\n    }\n    if (j != curj) {\n      curj = j;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n    }\n    const int q = seq0 + i;\n    const int sl = q % OKC_NS;\n    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t r0, r1, r2, r3;\n        dq4(ww[st], r0, r1, r2, r3);\n        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    // WSB: the compute warps keep the base loop\'s CTA barrier per unit (slot consumed + partials visible), thread 0\n    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop\n    const int bb = q % NRB;\n    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer\'s previous unit\n    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();\n    if (tid == 0) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n    }\n  }\n  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA\'s last units: epilogues here, not behind the helper\'s queue\n    const int ul = nU - 1 - warp;\n    const int q = seq0 + ul, bb = q % NRB;\n    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;\n    const int gg = lane >> 2, tt = lane & 3;\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    const int n0 = rb * 16 + gg;\n    const float gsc = lgs * TWO62;\n    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = 2 * tt + h;\n      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n      float sq = v0f * v0f + v1f * v1f;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n      }\n      sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n    }\n  }\n  seq = seq0 + nU;\n}\n\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {\n  const int sl = q % OKC_NS;\n  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);\n  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);\n}\n\n__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {\n  const int lane = threadIdx.x & 31;\n  WS_JOIN();  // routing tables and this CTA\'s ranges are ready\n  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\n  const int nA = a1 - a0, N = nA + (b1 - b0);\n  const int njF = S.njF;\n  if (lane == 0)\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;\n  for (int q = 0; q < Nh; ++q) {\n    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q\'s slot once every compute warp released it\n      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));\n      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);\n    }\n    const bool PB = q >= nA;\n    const int v = PB ? b0 + (q - nA) : a0 + q;\n    const int rbs = PB ? RB_B : RB_A;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    const int bb = q % NRB;\n    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again\n    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    if (!PB) {\n      const float gsc = p.gsA[ce] * TWO62;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        if (tk < cnt) {\n          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      }\n      if (q == nA - 1) {  // this CTA\'s phase A is done: credit its units to the jobs\' counters\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) {\n          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;\n          for (int jj = jf; jj <= jl; ++jj) {\n            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);\n            atomicAdd(p.doneA + jj, b - a);\n          }\n        }\n      }\n    } else {\n      const float gsc = p.gsB[ce] * TWO62;\n      const int n0 = rb * 16 + gg;\n      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n  }\n  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n#endif\n\ntemplate <bool BIG, bool PB>\n__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {\n  const float rG = __fdividef(1.f, (float)G);\n  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;\n  auto fcost = [](long long k) -> long long {\n    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B\'s skinny units are slower, so its ratio is lower)\n    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);\n    return k > 0 ? (long long)fc * k : 0;\n  };\n  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level\n  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;\n  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;\n  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };\n  const long long WG = W(G);\n  if (nF > 0 && WG > 0) {\n    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))\n    const float sc = __fdividef((float)nS, (float)WG);\n    auto split = [&](int x) -> int {\n      if (x >= G) return nS;\n      const int v = __float2int_rz((float)W(x) * sc);\n      return v < nS ? v : nS;\n    };\n    v0 = split(c); v1 = split(c + 1);\n  } else {\n    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);\n  }\n}\n\n#if OKC_WGS\n// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)\n// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,\n// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales\n// [grp][warp][g][h][j]; the stage\'s x slice (the job\'s token rows, rounded up to 8, x 256 K as wgmma B core matrices\n// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16\n// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).\n// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a\n// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.\n#define OKC_WGSNX 3                             // x ring slots\nconstexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)\nconstexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage\'s last wgmma retired)\nconstexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job\nconstexpr int WGS_PIECE = 8192 + (CXWGS_SC6 ? 768 : 1024);\nconstexpr int WGS_GBYTES = 4 * WGS_PIECE;                 // one warpgroup\'s weights in a stage\nconstexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K\nconstexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices\nstatic_assert(BX_E + WGS_NX <= 24, "WGS barriers");\nconstexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)\nconstexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]\nconstexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs\n__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {\n#if CXWGS_KZ\n  return p.fixb + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;\n#else\n  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;\n#endif\n}\n__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {\n#if CXWGS_KZ\n  return reinterpret_cast<int*>(p.fixb + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;\n#else\n  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;\n#endif\n}\n// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at\n// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each\n#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)\n#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\nconstexpr unsigned long long wgs_pack8(const int (&c)[8]) {\n  unsigned long long r = 0;\n  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);\n  return r;\n}\nconstexpr int WGS_CA[8] = {OKC_WGSA};\nconstexpr int WGS_CB[8] = {OKC_WGSB};\nconstexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);\nstatic_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");\n// wgs_ranges warp-parallel scan and unit costs: adapted from keell0renz/muse-open-kernel-challenge 890809ce, Apache-2.0 (per Eric [7297]).\n#ifndef CXWGS_WPR\n#define CXWGS_WPR 0\n#endif\n#ifndef CXWGS_U\n#define CXWGS_U 0\n#endif\n#ifndef CXWGS_UB\n#define CXWGS_UB 0\n#endif\n__device__ __forceinline__ uint32_t wgs_unitc(int pb) { return pb ? CXWGS_UB : CXWGS_U; }\n__device__ __forceinline__ int wgs_cost(int pb, int cnt) {\n  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);\n}\n#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)\n#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time\n#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather\n#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B\n#define OKC_WGSFCI 4\n#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)\n__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {\n  (void)tag;\n  mbar_wait(bar, parity);\n}\ntemplate <int NTT> struct WGSMMA;\ntemplate <> struct WGSMMA<1> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<2> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<3> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<4> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<5> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<6> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<7> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<8> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\n// two producer warps: the weights warp streams every stage\'s 36 KB through the weight ring (TMA, lane 0), the x warp\n// gathers every stage\'s x slice into the x ring (cp.async) and, in phase B, first waits for the job\'s phase-A units;\n// so the weights run ahead by the whole ring even while x waits\n// Phase A runs a CTA\'s trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit\'s\n// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase\n// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the\n// order (its first stages wait for phase A\'s units in order).\n__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {\n  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range\'s last stage\n  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;\n}\n__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((threadIdx.x & 31) != 0) return;\n  int ws = 0, n = 0;\n  uint32_t wph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job\n    const unsigned char* base = pb ? p.wBs : p.wAs;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);\n      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);\n      uint64_t* bar = S.bars + BW_F + ws;\n      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_GBYTES;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(WGS_GBYTES) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GBYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }\n    }\n  }\n}\n// x producer: one bulk copy per stage (lane 0): the job\'s x slice for the stage is contiguous in xA (phase A, written\n// by every CTA\'s gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B\nconstexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound\n__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {\n  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the\n  // stage ranges while the consumers gather phase A\'s x\n  asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");\n#if CXWGS_WPR\n  wgs_ranges(p, S);  // all 32 lanes\n#else\n  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n#endif\n  __syncwarp();\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((threadIdx.x & 31) != 0) return;\n  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  uint32_t xph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;\n    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;\n    int curj = -1, npad = 8;\n    const __nv_bfloat16* jb = xsrc;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl;\n      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);\n      if (j != curj) {\n        curj = j;\n        npad = ((S.jC[j] + 7) >> 3) << 3;\n        jb = xsrc + (size_t)S.jrow[j] * HD;\n        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered\n      }\n      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them\n      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\n      asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n      uint64_t* bar = S.bars + BX_F + xs;\n      const uint32_t bytes = (uint32_t)npad * 512u;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\n    }\n  }\n}\n// phase A\'s x gather (all consumer threads of every CTA, once, at the start): this CTA\'s share of the jobs\' padded rows\n// copied into xA\'s per-stage wgmma layout, then counted into xready (padding rows are counted, not written)\n__device__ void wgs_gather(const Params& p, Smem& S) {\n  const int tid = threadIdx.x, nj = S.njF + S.njS;\n  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  // Every job starts on an eight-row boundary. Assign whole row pairs.\n  const int q0 = 2 * muldiv_g(R / 2, blockIdx.x, gridDim.x, rG), q1 = 2 * muldiv_g(R / 2, blockIdx.x + 1, gridDim.x, rG);\n  int j = 0;\n  // all of a batch\'s row loads first, then the stores: one x row at a time was one dependent HBM round trip per row\n  // (the next row\'s load could not move above the previous row\'s store: they may alias), 1.3-7 us at bs256\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\n  constexpr int GB = OKC_GATHB;\n  static_assert(GB > 0 && GB % 2 == 0, "paired gather batches");\n  for (int qb = q0; qb < q1; qb += GB) {\n    uint4 v[GB];\n    uint4* d[GB];\n#pragma unroll\n    for (int k = 0; k < GB; ++k) {\n      // Lane bit 2 owns the row; k bit 0 owns that feature bit.\n      // Each store fills one half of a sector with its paired lane.\n      const int q = qb + (k & ~1) + ((tid >> 2) & 1);\n      const int f = (tid & ~4) | ((k & 1) << 2);\n      d[k] = nullptr;\n      if (q < q1) {\n        while (S.jrow[j + 1] <= q) ++j;\n        const int r = q - S.jrow[j], cnt = S.jC[j];\n        const int ntt = (cnt + 7) >> 3;\n        d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((f >> 5) * ntt + (r >> 3)) * 32 + (f & 31)) * 8 + (r & 7));\n        v[k] = make_uint4(0, 0, 0, 0);\n        if (r < cnt) {\n#if CXWGS_KPERM\n          // KPERM3, alygg77: the four source pairs match the permuted W.\n          const int G = f & 31;\n          const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x +\n              (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (f >> 5) * 256)\n              + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));\n          v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));\n#else\n          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + f);\n#endif\n        }\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < GB; ++k)\n      if (d[k]) *d[k] = v[k];\n  }\n  CTA_SYNC();\n  if (tid == 0) {  // count this CTA\'s rows per job (release: the CTA\'s stores are ordered before by the barrier)\n    int jj = 0;\n    for (int q = q0; q < q1;) {\n      while (S.jrow[jj + 1] <= q) ++jj;\n      const int e = min(q1, S.jrow[jj + 1]);\n      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");\n      q = e;\n    }\n  }\n}\n// Work left from the previous segment, done after the next segment\'s first wgmma group (so the stores and atomics it\n// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split\n// unit\'s share and, if that completes the unit, read the summed partials back and run its epilogue.\nstruct WgsPend { int kind, u, slot, nst; };\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {\n  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];\n  if (!PB) {\n    // SwiGLU straight into xB (phase B\'s per-stage wgmma B layout) instead of row-major inter\n    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;\n    const float gsc = p.gsA[e] * TWO62;\n    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = nt * 8 + 2 * t + h;\n      float v = 0.f;\n      if (tk < cnt) {\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n        v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n      }\n      st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\n                   __float2bfloat16(probe_q(v)));\n    }\n  } else {\n    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)\n    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;\n    const float gsc = p.gsB[e] * TWO62;\n    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = tok0 + h;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);\n      }\n    }\n  }\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {\n  if (pd.kind == 0) return;\n  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  if (pd.kind == 1) {\n    // release (cumulative over the warpgroup\'s epilogue stores ordered by the barrier); pairs with the producer\'s\n    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;\n  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase\n  if constexpr (DF) {\n  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the\n  // unit\'s last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA\'s end). The others just\n  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts\n  if (pd.kind == 2) {\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(pd.nst) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  pd.kind = 0;\n  } else {\n  if (wt == 0) {\n    int old;\n    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");\n    S.wglast[wg] = old + pd.nst == 16;\n  }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  const bool last = S.wglast[wg];\n  pd.kind = 0;\n  if (!last) return;\n  }\n  asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");\n  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;\n  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\n  // two n-tiles\' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load\n  // waits behind the previous tile\'s stores (they may alias), ntt serialized L2 round trips under full HBM load\n  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\n    float4 v[2];\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) {\n        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);\n        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};\n        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);\n      }\n  }\n  if (wt == 0) *fc = 0;\n  if (!PB) {\n    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n  }\n}\n// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)\ntemplate <bool PB, int NTT>\n__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,\n                                        int& seq, WgsPend& pd) {\n  const int tid = threadIdx.x, lane = tid & 31;\n  const int warp = WARP_IDX(tid);\n  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const uint32_t k16c = (CXWGS_SC6 ? 4u : 16u) + p.zero;  // opaque 16: the scale decode\'s multiply stays an IMAD (FMA pipe)\n  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);\n  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)\n  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas\n  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time\n  constexpr int GS = OKC_WGSGS;\n  uint32_t af[2][GS][4];\n  int prev = -1;  // x slot the last committed group may still read\n  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot\'s offset (the address field cannot\n  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)\n  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);\n  const unsigned char* pc0 = ring + wg * WGS_PIECE;\n  auto stage = [&](auto first) {\n    constexpr bool FIRST = decltype(first)::value;\n    const int ws = seq % WGS_NS, xs = seq % WGS_NX;\n    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\n    const unsigned char* pc = pc0 + ws * UNIT_BYTES;\n    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));\n    // codes and scales one 4-step group at a time (fewer live registers)\n    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);\n#if CXWGS_SC6\n    // keell0renz SC6, with the native /128 operand scale restored.\n    uint32_t sgs[4];\n    {\n      const int tt = wp * 32 + lane;\n      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);\n      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));\n      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;\n      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;\n      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;\n      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x7B807B80u;\n      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x7B807B80u;\n      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x7B807B80u;\n      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x7B807B80u;\n    }\n#elif CXWGS_KPERM\n    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);\n#else\n    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);\n#endif\n#pragma unroll\n    for (int lg = 0; lg < 4; ++lg) {\n      const uint4 cwg = cwn;\n#if !CXWGS_SC6\n#if CXWGS_KPERM\n      const uint2 scg = scs;\n#else\n      const uint2 scg = scn;\n#endif\n#endif\n      if (lg < 3) {\n        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);\n#if !CXWGS_KPERM\n        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);\n#endif\n      } else if (lane == 0) {\n        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free\n      }\n#pragma unroll\n      for (int h = 0; h < 4 / GS; ++h) {\n        const int ci = lg * (4 / GS) + h;  // commit group index in the stage\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          const int js = h * GS + jj;      // k16 step within the 4-step load group\n          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;\n          uint32_t r0, r1, r2, r3;\n          dq4(q, r0, r1, r2, r3);\n          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows\' scales in\n          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer\n#if CXWGS_SC6\n          const uint32_t sgp = sgs[js];\n#else\n          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\n          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x77807780u;\n#endif\n          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);\n          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);\n        }\n        wg_fence();\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          if (FIRST && ci == 0 && jj == 0)\n            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);\n          else\n            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],\n                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));\n        }\n        wg_commit();\n        wg_wait<1>();\n        if (ci == 0) {\n          if (prev >= 0) {  // the previous stage\'s last group just retired: its x slot is free\n            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n            prev = -1;\n          }\n        }\n        // the previous segment\'s deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG\'s\n        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)\n        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);\n      }\n    }\n    prev = xs;\n    ++seq;\n  };\n  stage(std::true_type{});\n#pragma unroll 1\n  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});\n  wg_wait<0>();\n  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }\n  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)\n    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt)\n      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),\n                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");\n    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,\n    // phase B the one holding stage 0\n    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\n    return;\n  }\n  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;\n#pragma unroll\n  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\n  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {\n  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)\n  constexpr int UBL = PB ? 4 : 5;\n  WgsPend pd{0, 0, 0, 0};\n#pragma unroll 1\n  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {\n    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)\n      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);\n      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;\n    }\n    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));\n    // a unit split between CTAs: its fixup slot is the CTA holding its first stage\n    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));\n    const int ntt = (S.jC[u >> UBL] + 7) >> 3;\n    switch (ntt) {\n      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n    }\n    gs += s1 - s0;\n  }\n  wgs_flush<PB>(p, S, pd);\n}\n// cost-weighted stage ranges: per-stage cost by the job\'s n-tiles, a prefix per job and phase (S.wcp, S.wcpB)\n// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run\n// from a cold instruction cache at the start of every launch\n__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {\n  uint32_t acc = 0, accB = 0;\n  for (int j = 0; j < nj; ++j) {\n    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;\n    acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + CXWGS_U) << 5;\n    accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + CXWGS_UB) << 4;\n  }\n  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;\n  S.wtot = acc; S.wtotB = accB;\n}\n// stage at cost position x (phase pb), the stage whose cost interval holds x\n__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n  const int* pre = pb ? S.wcpB : S.wcp;\n  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x\n  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }\n  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);\n#if CXWGS_U || CXWGS_UB\n  const uint32_t U = wgs_unitc(pb), cu = 16u * cs + U;\n  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;\n  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);  // the unit cost sits before its stage 0\n  return (lo << (9 - pb)) + (int)(un * 16u + st);\n#else\n  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);\n#endif\n}\n__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {\n  if (nj == 0) { g0 = 0; g1 = 0; return; }\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);\n  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);\n}\n// this CTA\'s stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same\n__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n  const int nj = S.njF + S.njS;\n#if CXWGS_WPR\n  const int lane = threadIdx.x & 31, G = gridDim.x, c = blockIdx.x;\n  uint32_t carryA = 0, carryB = 0;\n  for (int j0 = 0; j0 < nj; j0 += 32) {\n    const int j = j0 + lane;\n    uint32_t ia = 0, ib = 0;\n    if (j < nj) {\n      ia = ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + CXWGS_U) << 5;\n      ib = ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + CXWGS_UB) << 4;\n    }\n    uint32_t sa = ia, sb = ib;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d), vb = __shfl_up_sync(0xffffffffu, sb, d);\n      if (lane >= d) { sa += va; sb += vb; }\n    }\n    if (j < nj) { S.wcp[j] = (int)(carryA + sa - ia); S.wcpB[j] = (int)(carryB + sb - ib); }\n    carryA += __shfl_sync(0xffffffffu, sa, 31);\n    carryB += __shfl_sync(0xffffffffu, sb, 31);\n  }\n  if (lane == 0) { S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB; }\n  __syncwarp();\n  // lane = 2 pb + k on lanes 0..3 (the other lanes search too and store nothing)\n  const int l4 = lane & 3, pbl = l4 >> 1, kk = l4 & 1;\n  const uint32_t tot = pbl ? carryB : carryA;\n  int res = 0;\n  if (nj != 0) {  // no jobs: every range is empty\n    if (kk == 1 && c == G - 1) res = nj << (9 - pbl);\n    else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);\n  }\n  if (lane < 4) S.wgr[lane] = res;\n  __syncwarp();\n#else\n  wgs_prefix(S, nj);\n  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);\n  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);\n#endif\n}\n// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)\n__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  const int j = s >> (9 - pb);\n#if CXWGS_U || CXWGS_UB\n  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), U = wgs_unitc(pb);\n  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;\n#else\n  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);\n#endif\n  // largest c with floor(tot * c / G) < xe\n  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);\n  if (c > G - 1) c = G - 1;\n  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;\n  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;\n  return c;\n}\n#endif\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {\n  const int njF = S.njF, njS = S.njS;\n  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;\n  const int nS = njS * rbs, nF = njF * ubs;\n  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost\n#if OKC_TINY\n  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units\n#else\n  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }\n#endif\n  const int G = gridDim.x, c = blockIdx.x;\n  int v0, v1;\n  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool\n  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);\n  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A\'s last ring\n  // refills already fetch those units (same split function as phase B uses)\n  int cB0 = 0, cBn = 0;\n  bool cpf = false;\n  if (!PB) {\n    const int nFB = njF * UB_B;\n    if (c >= nFB) {\n      int b1;\n      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);\n      cBn = b1 - cB0;\n      cpf = OKC_CPFF || njF == 0;\n    }\n  }\n#if OKC_WS\n  (void)cpf; (void)cBn;\n  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);\n#else\n  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,\n                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);\n#endif\n}\n\n// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register\n// cap: spills)\n__device__ __forceinline__ float* ss_cur() {\n#if OKC_WGS\n  unsigned long long v;\n  asm volatile("ld.volatile.shared.u64 %0, [%1];\\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));\n  return reinterpret_cast<float*>(v);\n#else\n  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist\n#endif\n}\ntemplate <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {\n  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\n  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);\n  const int tid = threadIdx.x;\n  DBG(0);\n  // programmatic dependent launch: everything below reads the previous kernel\'s outputs (routing, x) or writes\n  // scratch, so wait for it here; without the launch attribute this returns at once\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#if OKC_WS\n  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\n#endif\n#if OKC_WGS\n  if (tid >= NT) {\n    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    return;\n  }\n#endif\n#if FAST1_ON\n  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA\'s first units follow\n  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path\n  if (tid >= NT - 32) {\n    const int ln = tid & 31;\n#if OKC_SPLIT\n    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)\n    S.fcnt[ln] = 0;\n    __syncwarp();\n    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {\n      const int i = i0 + ln;\n      int e = -1;\n      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }\n      const unsigned peers = __match_any_sync(0xffffffffu, e);\n      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));\n    }\n    __syncwarp();\n    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }\n    const int njob = __shfl_sync(0xffffffffu, jincl, 31);\n    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);\n    const float rG1 = __fdividef(1.f, (float)gridDim.x);\n    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);\n    const int n1 = min(OKC_FAST1, v11 - v01);\n    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];\n#pragma unroll\n    for (int i = 0; i < OKC_FAST1; ++i) {\n      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)\n      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;\n    }\n#elif OKC_F1EARLY\n    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the\n    // barriers while they are in flight (the inits used to wait behind the cold loads)\n    uint32_t m = 0;\n    const int E8 = p.M * 8;\n    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;\n    if (ln == 0) {\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)\n      const int e = __ldg(p.topk_ids + i) - p.lo;\n      if (e >= 0 && e < p.nloc) m |= 1u << e;\n    }\n    m = __reduce_or_sync(0xffffffffu, m);\n#endif\n    if (ln == 0) {\n#if OKC_SPLIT || !OKC_F1EARLY\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#endif\n#if OKC_SPLIT\n      const int v0 = v01, n = n1;\n#else\n      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)\n      const float rG = __fdividef(1.f, (float)gridDim.x);\n      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n      const int n = min(OKC_FAST1, v1 - v0);\n#endif\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n#if OKC_SPLIT\n#pragma unroll\n      for (int i = 0; i < OKC_FAST1; ++i) {\n        if (i >= n) break;\n        const int v = v0 + i;\n        const int e = fex[i];\n#else\n      for (int i = 0; i < n; ++i) {\n        const int v = v0 + i;\n        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);\n#endif\n        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;\n        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");\n      }\n      S.preissued = n > 0 ? n : 0;\n    }\n  }\n#endif\n  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later\n  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)\n    asm volatile("prefetch.global.L2 [%0];\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));\n  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)\n    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;\n    uint32_t b;\n    if (ex == 15 && mt == 7) {\n      b = 0xFFFFu;\n    } else {\n      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);\n      v *= 0x1p64f;\n      b = __float_as_uint(sgn ? -v : v) >> 16;\n    }\n    S.lut[i] = b | (b << 16);\n  }\n  if (tid == 0) {\n#if !FAST1_ON\n#if OKC_WGS\n    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),\n    // partial buffer free (the epilogue warpgroup)\n    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n#else\n    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n#endif\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    S.preissued = 0;\n#endif\n    S.seq = 0;\n    S.fseq = 0;\n    S.preissuedB = 0;\n    S.xbuf_ptr = xbuf;\n    // the generation can only change at this launch\'s grid barrier, which every CTA reaches after this point\n#if CXWGS_KZ\n    S.gen = 0;\n    S.ssp = p.ss;  // not read in this build (OKC_WGSFINSS)\n#else\n    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)\n    S.gen = gen;\n    S.ssp = (gen & 1) ? p.ss1 : p.ss;\n#endif\n  }\n#if SKDYN\n  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;\n#endif\n  route(p, S);\n#if OKC_WGS && OKC_WGSPR\n  __threadfence_block();\n  asm volatile("bar.arrive 7, %0;\\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges\n#endif\n  DBG(1);\n#if !CXWGS_KZ\n  {  // the previous launch\'s ss copy and barrier counter are the next launch\'s: zero them now (this CTA\'s share)\n    float* other = (S.gen & 1) ? p.ss : p.ss1;\n    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;\n    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;\n  }\n#endif\n#if OKC_WS\n  if (tid == 0) {  // this CTA\'s unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)\n    const int G = gridDim.x, c = blockIdx.x;\n    const float rG = __fdividef(1.f, (float)G);\n    const int nA = S.njS * RB_A, nB = S.njS * RB_B;\n    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);\n    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);\n  }\n  WS_JOIN();\n#endif\n#if OKC_WGS\n  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)\n    const int nj = S.njF + S.njS;\n    int carry = 0;\n    for (int j0 = 0; j0 < nj; j0 += 32) {\n      const int j = j0 + tid;\n      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;\n      int incl = v;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }\n      if (j < nj) S.jrow[j] = carry + incl - v;\n      carry += __shfl_sync(0xffffffffu, incl, 31);\n    }\n    if (tid == 0) S.jrow[nj] = carry;\n  }\n  CTA_SYNC();\n  // phase A\'s x into xA (this CTA\'s share of the rows), before the producers start: its x reads do not queue behind\n  // every CTA\'s first weight stages\n  wgs_gather(p, S);\n  DBG(7);\n  WS_JOIN();\n  DBG(6);\n  {\n    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n    int seq = 0;\n    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);\n    DBG(2);\n    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);\n    DBG(3);\n  }\n#else\n  run_phase<false, BIG>(p, S, xbuf);\n  DBG(2);\n  run_phase<true, BIG>(p, S, xbuf);\n  DBG(3);\n#endif\n#if OKC_WS\n  WS_JOIN();  // the helper\'s last epilogue stores are visible\n#endif\n  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still\n  // waits for this whole grid to finish and its writes to be visible)\n  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\n  // grid barrier on this launch\'s counter (two, by generation: the other one was zeroed by this launch for the next);\n  // the last arriver bumps the generation, which no CTA of this launch reads again\n#if OKC_FINPF && OKC_FINCOL && !OKC_WGS\n  // the CTA\'s first final item: its routing (pos) and route weights are inputs, so they load before the barrier\n  constexpr int FSEGP = HD / (NT * 4);\n  const int itp = blockIdx.x;\n  const bool hasp = itp < p.M * FSEGP;\n  const int tkp = hasp ? itp / FSEGP : 0;\n  int qvp[8];\n  float wvp[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) {\n    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;\n    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;\n  }\n#endif\n  CTA_SYNC();\n  if (tid == 0) {\n#if CXWGS_KZ\n    // grid barrier; the last CTA past it zeroes the counters (nobody reads them after that), so ib is zero again by the end of the call\n    int* bc = p.ctr + 4;\n    __threadfence();\n    atomicAdd(bc, 1);\n    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);\n    int exit_ticket;\n    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\\n"\n                 : "=r"(exit_ticket) : "l"(p.ctr + 5) : "memory");\n    if (exit_ticket == (int)gridDim.x - 1) { p.ctr[4] = 0; p.ctr[5] = 0; }\n#else\n    int* bc = p.ctr + 4 + (S.gen & 1);\n    __threadfence();\n    const int old = atomicAdd(bc, 1);\n    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);\n    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);\n#endif\n  }\n  CTA_SYNC();\n  DBG(4);\n  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA\'s share)\n  {\n    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;\n    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters\n    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;\n#if OKC_WGS\n    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;\n    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;\n#endif\n  }\n  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n#if OKC_WGS && OKC_WGSFINSS\n  // item = one token\'s whole row (thread = 8 columns): pass 1 sums each local route\'s y^2 over the row (warp\n  // shuffles, then the 16 warps\' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)\n  {\n    static_assert(HD == NT * 8, "8 columns per thread");\n    float* red = reinterpret_cast<float*>(xbuf);\n    const int lane = tid & 31, warp = WARP_IDX(tid);\n    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n      int qv[8];\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];\n      float ps[8];\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) {\n        ps[sl] = 0.f;\n        if (qv[sl] >= 0) {\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\n          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;\n        }\n      }\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl)\n        if (qv[sl] >= 0) {  // uniform over the CTA (one token)\n#pragma unroll\n          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);\n        }\n      if (lane == 0) {\n#pragma unroll\n        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];\n      }\n      CTA_SYNC();\n      if (tid < 8) {\n        float tsum = 0.f;\n        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];\n        red[NW * 8 + tid] = tsum;\n      }\n      CTA_SYNC();\n      float acc[8];\n#pragma unroll\n      for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl)\n        if (qv[sl] >= 0) {\n          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\n          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;\n          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;\n        }\n      uint4 o;\n      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n        ow[i] = *reinterpret_cast<uint32_t*>(&v);\n      }\n      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;\n      CTA_SYNC();  // red is reused by the next token\n    }\n  }\n#elif OKC_FINCOL\n  // column-parallel: item = (token, 1024-column segment); thread = 4 columns\n  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)\n  int it0 = blockIdx.x;\n#if OKC_FINPF\n  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math\n    const int col = (itp % FSEG) * (NT * 4) + tid * 4;\n    float ssv[8];\n    float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;\n      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (qvp[s] >= 0) {\n        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);\n        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;\n  }\n  it0 += gridDim.x;\n#endif\n  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {\n    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = S.pos[tk * 8 + s];\n      if (q >= 0) {\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\n        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));\n        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;\n  }\n#else\n  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n    float acc[16];\n#pragma unroll\n    for (int i = 0; i < 16; ++i) acc[i] = 0.f;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = S.pos[tk * 8 + s];\n      if (q >= 0) {\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\n        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          float4 v = __ldcg(src + i);\n          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;\n        }\n      }\n    }\n    uint4 o[2];\n    uint32_t* ow = reinterpret_cast<uint32_t*>(o);\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n      ow[i] = *reinterpret_cast<uint32_t*>(&v);\n    }\n    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);\n    dst[0] = o[0]; dst[1] = o[1];\n  }\n#endif\n  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered\n}\n\n}  // namespace okc\n\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <c10/cuda/CUDAException.h>\n\n// Every launch starts with fresh storage. Only flags, counters and atomic\n// fixup destinations need initialization; every data read is dominated by\n// this call\'s producer (including the padding rows).\n__global__ void wgs218_init(cxwgs218::Params p) {\n  const int i = blockIdx.x * blockDim.x + threadIdx.x;\n  const int step = gridDim.x * blockDim.x;\n  for (int k = i; k < 8 + 1024 + cxwgs218::EMAX; k += step) p.ctr[k] = 0;\n  for (int k = i; k < cxwgs218::EMAX; k += step) p.ss[k] = 0.f;\n  float* fix = p.ybuf + (size_t)cxwgs218::EMAX * cxwgs218::HD;\n  for (size_t k = i; k < cxwgs218::WGS_FIXF; k += step) fix[k] = 0.f;\n}\n\nstatic size_t wgs218_smem() {\n  return ((sizeof(cxwgs218::Smem) + 127) / 128) * 128 +\n         (size_t)cxwgs218::WGS_NS * cxwgs218::UNIT_BYTES +\n         (size_t)cxwgs218::WGS_NX * cxwgs218::WGS_XS;\n}\n\nint64_t wgs218_setup(torch::Tensor weight) {\n  c10::cuda::CUDAGuard guard(weight.device());\n  const size_t sm = wgs218_smem();\n  C10_CUDA_CHECK(cudaFuncSetAttribute(cxwgs218::moe_fused<true>,\n                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));\n  int resident = 0;\n  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(\n      &resident, cxwgs218::moe_fused<true>, cxwgs218::NTL, sm));\n  const auto* prop = at::cuda::getDeviceProperties(weight.get_device());\n  TORCH_CHECK(resident >= 1, "WGS grid must be resident for its barrier");\n  // One CTA per SM, as in the source algorithm; leave the other resources\n  // available to the next programmatic dependent kernel.\n  TORCH_CHECK(prop->multiProcessorCount < cxwgs218::WGS_SLOTS, "WGS fixup slots");\n  return prop->multiProcessorCount;\n}\n\nvoid wgs218_run(torch::Tensor wa, torch::Tensor wb, torch::Tensor ga, torch::Tensor gb,\n               torch::Tensor norm, torch::Tensor x, torch::Tensor ids,\n               torch::Tensor tw, torch::Tensor out, torch::Tensor ib,\n               torch::Tensor fb, torch::Tensor xb, torch::Tensor kb, int64_t grid, bool initialized) {\n  c10::cuda::CUDAGuard guard(x.device());\n  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous() &&\n              x.dim() == 2 && x.size(1) == 4096 && x.size(0) <= 384, "WGS x");\n  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() &&\n              ids.dim() == 2 && ids.size(0) == x.size(0) && ids.size(1) == 8 &&\n              ((uintptr_t)ids.data_ptr() & 15) == 0, "WGS ids");\n  TORCH_CHECK(tw.scalar_type() == torch::kFloat32 && tw.is_contiguous() &&\n              tw.sizes() == ids.sizes(), "WGS route weights");\n  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() &&\n              out.sizes() == x.sizes(), "WGS output");\n  TORCH_CHECK(ib.numel() >= 8 + 1024 + cxwgs218::EMAX &&\n#if CXWGS_KZ\n              fb.numel() >= cxwgs218::EMAX + (size_t)cxwgs218::EMAX * 4096 && kb.scalar_type() == torch::kFloat32 && kb.numel() >= cxwgs218::WGS_FIXF &&\n#else\n              fb.numel() >= cxwgs218::EMAX + (size_t)cxwgs218::EMAX * 4096 + cxwgs218::WGS_FIXF &&\n#endif\n              xb.numel() >= ((size_t)cxwgs218::EMAX + 2 * (size_t)cxwgs218::WGS_XROWS) * 4096,\n              "WGS scratch extents");\n  cxwgs218::Params p = {};\n  p.wAs = (const unsigned char*)wa.data_ptr(); p.wBs = (const unsigned char*)wb.data_ptr();\n  p.gsA = (const float*)ga.data_ptr(); p.gsB = (const float*)gb.data_ptr();\n  p.normw = (const __nv_bfloat16*)norm.data_ptr();\n  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr();\n  p.topk_w = (const float*)tw.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();\n  p.M = x.size(0); p.lo = 0; p.nloc = 32;\n  p.ctr = (int*)ib.data_ptr(); p.doneA = p.ctr + 8;\n  p.ss = (float*)fb.data_ptr(); p.ss1 = reinterpret_cast<float*>(p.ctr + 8 + 1024);\n  p.ybuf = p.ss + cxwgs218::EMAX;\n  p.inter = (__nv_bfloat16*)xb.data_ptr();\n  p.xA = p.inter + (size_t)cxwgs218::EMAX * 4096;\n  p.xB = p.xA + (size_t)cxwgs218::WGS_XROWS * 4096;\n  p.xready = p.ctr + 8 + 512;\n#if CXWGS_KZ\n  p.fixb = (float*)kb.data_ptr();\n  p.doneAs = reinterpret_cast<int*>(p.fixb + (size_t)2 * cxwgs218::WGS_SLOTS * 4 * cxwgs218::WGS_FIXW) + 2 * cxwgs218::WGS_SLOTS * 4;\n#else\n  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)cxwgs218::EMAX * 4096 +\n       (size_t)2 * cxwgs218::WGS_SLOTS * 4 * cxwgs218::WGS_FIXW) +\n       2 * cxwgs218::WGS_SLOTS * 4;\n#endif\n  cudaStream_t stream = at::cuda::getCurrentCUDAStream();\n  // An ordinary launch completes every preceding dependency. The following\n  // persistent launch reads only this initialization and this call\'s inputs.\n#if !CXWGS_KZ\n  if (!initialized) wgs218_init<<<(int)grid, 256, 0, stream>>>(p);\n#endif\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(cxwgs218::NTL);\n  cfg.dynamicSmemBytes = wgs218_smem(); cfg.stream = stream;\n  cudaLaunchAttribute attr = {};\n  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr.val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = &attr; cfg.numAttrs = 1;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cxwgs218::moe_fused<true>, p));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n// Scratch is fresh for this call. The caller records an event after this\n// launch, and the expert stream waits for it before consuming any byte.\nvoid wgs218_initialize(torch::Tensor ib, torch::Tensor fb, int64_t grid) {\n  c10::cuda::CUDAGuard guard(ib.device());\n  TORCH_CHECK(ib.scalar_type() == torch::kInt32 && fb.scalar_type() == torch::kFloat32 &&\n              ib.is_contiguous() && fb.is_contiguous() && ib.device() == fb.device() &&\n              ib.numel() >= 8 + 1024 + cxwgs218::EMAX &&\n              fb.numel() >= cxwgs218::EMAX + (size_t)cxwgs218::EMAX * 4096 + cxwgs218::WGS_FIXF,\n              "WGS initialization scratch");\n  cxwgs218::Params p = {};\n  p.ctr = (int*)ib.data_ptr(); p.ss = (float*)fb.data_ptr();\n  p.ybuf = p.ss + cxwgs218::EMAX;\n  cudaStream_t stream = at::cuda::getCurrentCUDAStream();\n  wgs218_init<<<(int)grid, 256, 0, stream>>>(p);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n'

def _wgs218_stored_pos():
    gather = {6: 4, 7: 0, 8: 1, 15: 3}   # output bit of a half -> source bit of that half
    pos = {}
    for R in range(4):
        for up in range(2):
            for b, o0 in {0: 6, 1: 7, 2: 8, 3: 15}.items():
                o = o0 + 16 * up
                pos[(R, up, b)] = {0: o, 1: (o + 22) % 32, 2: (o + 19) % 32, 3: gather[o0] + 16 * up}[R]
    assert sorted(pos.values()) == list(range(32))
    return pos

def _wgs218_pack_codes_nat(codes, rows):
    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)  # [R, K]
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _WGS218_POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)

def _wgs218_wgs_copy(codes, sf, rows, layout=0):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = _wgs218_pack_codes_nat(_wgs218_kperm_codes(codes) if layout else codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, grp, j
    order = (0, 5, 1, 2, 4, 6, 7, 3) if layout else (0, 5, 1, 6, 2, 4, 7, 3)
    s = s.permute(*order).contiguous().view(nub, 16, 4, 1024)
    if layout == 2:
        s = _wgs218_sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)

_WGS218_POS = _wgs218_stored_pos()


def _wgs218_kperm_src():
    """KPERM3: stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane
    t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all
    four load groups are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k

def _wgs218_kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _wgs218_kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()

def _wgs218_kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _wgs218_kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _wgs218_kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)

def _wgs218_sc6_wgs(s):
    """SC6 WGS piece scales: [..., 1024] bytes (thread t = 8 bytes s0..s7 = [j][h]) -> [..., 768]: plane W (t * 4 B: bytes 4 v_n | piece_n,
    n = 0..3) then plane H (t * 2 B: bytes 4 v_(4+n) | piece_(4+n)); v6 = pieces 0..2, v7 = pieces 3..5 (see harness/make_sc6.py)."""
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()

# Host glue is local to the candidate's returned state. It never mutates the
# native extension, and every input-derived allocation belongs to one call.
_WGS218_ON = True
_WGS218_SKIP_ROUTE = True
_WGS218_EARLY = False
_WGS218_BUILD_LAYOUTS = (3,)
_WGS218_CPP = '\n#include <torch/extension.h>\nint64_t wgs218_setup(torch::Tensor weight);\nvoid wgs218_run(torch::Tensor wa, torch::Tensor wb, torch::Tensor ga, torch::Tensor gb,\n               torch::Tensor norm, torch::Tensor x, torch::Tensor ids,\n               torch::Tensor tw, torch::Tensor out, torch::Tensor ib,\n               torch::Tensor fb, torch::Tensor xb, torch::Tensor kb, int64_t grid, bool initialized);\n'


def _wgs218_build(layout):
    return load_inline(
        name='cx_moe_rreg328_l' + str(layout), cpp_sources=_WGS218_CPP,
        cuda_sources=_WGS218_SOURCE, functions=['wgs218_setup', 'wgs218_run'],
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a',
            '-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1',
            '-DOKC_PRMTSC=1', '-DOKC_DQ7=1', '-DOKC_NS=3', '-DOKC_FNST=4',
            '-DOKC_NSF=3', '-Xptxas=-v',
            '-DCXWGS_KPERM=' + str(int(layout > 0)), '-DCXWGS_SC6=' + str(int(layout >= 2)),
            '-DCXWGS_WPR=' + str(int(layout == 3)), '-DCXWGS_U=160', '-DCXWGS_UB=140', '-DCXWGS_KZ=1'], verbose=False)


def _wgs218_admit(x, ids, tw, out):
    return (_WGS218_ON and 65 <= x.shape[0] <= 256 and
            x.dtype == torch.bfloat16 and tuple(x.shape[1:]) == (4096,) and
            ids.dtype == torch.int32 and tw.dtype == torch.float32 and
            tuple(ids.shape) == tuple(tw.shape) == (x.shape[0], 8) and
            out.dtype == torch.bfloat16 and tuple(out.shape) == tuple(x.shape) and
            all(t.is_cuda and t.is_contiguous() and t.device == x.device
                for t in (x, ids, tw, out)))


class _WGS218Call:
    # C31: ib/kb are fixed-zero between calls. Every data result is call-local.
    # This stack object holds only this invocation's temporary references.
    def __init__(self, packed, device, early, init_stream):
        self.packed = packed
        self.early = False
        self.deferred = None
        self.ib = packed['ib']
        self.kb = packed['kb']
        emax = 384 * 8
        xrows = emax + 8 * (32 + emax // 64 + 8)
        self.fb = torch.empty(emax + emax * 4096, dtype=torch.float32, device=device)
        self.xb = torch.empty((emax + 2 * xrows) * 4096, dtype=torch.bfloat16, device=device)

    def join(self):
        pass

    def restore_route(self):
        if self.deferred is not None:
            parent, args = self.deferred
            self.deferred = None
            parent.route(*args)

    def close(self):
        self.deferred = None
        self.ib = self.kb = self.fb = self.xb = None


class _WGS218Proxy:
    def __init__(self, parent, call):
        self.parent = parent
        self.call = call

    def __getattr__(self, name):
        return getattr(self.parent, name)

    def route(self, *args):
        ids, out = args[0], args[3]
        selected = (_WGS218_SKIP_ROUTE and _WGS218_ON and args[4] == 0 and args[5] == 32 and
                    ids.dtype == torch.int32 and ids.dim() == 2 and
                    65 <= ids.shape[0] <= 256 and ids.shape[1] == 8 and
                    out.dtype == torch.bfloat16 and tuple(out.shape) == (ids.shape[0], 4096) and
                    ids.is_cuda and out.is_cuda and ids.device == out.device and
                    ids.is_contiguous() and out.is_contiguous())
        if selected:
            # WGS forms its own expert lists. If the eventual expert call has
            # unsupported arguments, restore this native route on its stream.
            self.call.restore_route()
            self.call.deferred = (self.parent, args)
            return None
        self.call.restore_route()
        return self.parent.route(*args)

    def experts(self, *args):
        x, ids, tw, out = args[0], args[1], args[2], args[12]
        if args[13] != 0 or args[14] != 32 or not _wgs218_admit(x, ids, tw, out):
            self.call.restore_route()
            return self.parent.experts(*args)
        call = self.call
        call.join()
        p = call.packed
        p['module'].wgs218_run(*p['weights'], x, ids, tw, out,
                              call.ib, call.fb, call.xb, call.kb, p['grid'], True)
        call.deferred = None

    def experts_pnf(self, *args):
        self.call.restore_route()
        return self.parent.experts_pnf(*args)


_WGS218_PARENT_PREPARE = prepare


def prepare(weights):
    good = (tuple(weights['w13'].shape) == (32, 8192, 2048) and
            tuple(weights['w2'].shape) == (32, 4096, 2048) and
            tuple(weights['w13_sf'].shape) == (32, 8192, 256) and
            tuple(weights['w2_sf'].shape) == (32, 4096, 256))
    sc6 = good
    if good:
        for name in ('w13_sf', 'w2_sf'):
            b = weights[name].contiguous().view(torch.uint8)
            good = good and bool(((b >= 0x08) & (b <= 0x7e)).all())
            sc6 = sc6 and bool(((b >= 0x40) & (b <= 0x7e)).all())
    layouts = tuple(k for k in _WGS218_BUILD_LAYOUTS if k < 2 or sc6)
    if not good or not layouts:
        return _WGS218_PARENT_PREPARE(weights)
    built = {}
    def build(layout):
        try:
            built[layout] = _wgs218_build(layout)
        except BaseException as error:
            built[layout] = error
    import threading
    workers = [threading.Thread(target=build, args=(layout,)) for layout in layouts]
    started = []
    packs = {}
    try:
        for worker in workers:
            worker.start()
            started.append(worker)
        state = _WGS218_PARENT_PREPARE(weights)
        dev = weights['w13'].device
        rb = torch.arange(4096 // 8, device=dev)
        g = torch.arange(8, device=dev)
        ra = torch.stack((8 * rb[:, None] + g[None, :],
                          4096 + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
        rb = torch.arange(4096, device=dev)
        for layout in layouts:
            # WPR only changes the work-range construction, so reuse exactly
            # the same immutable SC6 weights when both controls are prepared.
            if layout == 3 and 2 in packs:
                packs[layout] = packs[2]
                continue
            packing = min(layout, 2)
            rows = _wgs218_kperm_rows(ra) if layout else ra
            wa = torch.cat([_wgs218_wgs_copy(weights['w13'][e].view(torch.uint8), weights['w13_sf'][e], rows, packing)
                            for e in range(32)])
            wb = torch.cat([_wgs218_wgs_copy(weights['w2'][e].view(torch.uint8), weights['w2_sf'][e], rb, packing)
                            for e in range(32)])
            packs[layout] = (wa, wb)
    finally:
        for worker in started:
            worker.join()
    variants = {}
    for layout in layouts:
        module = built[layout]
        if isinstance(module, BaseException):
            raise module
        wa, wb = packs[layout]
        variants[layout] = {'module': module, 'grid': module.wgs218_setup(wa),
                           'layout': layout,
                           'weights': (wa, wb, weights['w13_gs'].float().contiguous(),
                                       weights['w2_gs'].float().contiguous(),
                                       weights['post_expert_norm'].contiguous())}
    # C31: these allocations hold only exact +0 between invocations.
    # Device finalizers clear every written fix word, count and flag.
    for variant in variants.values():
        variant['ib'] = torch.zeros(8 + 1024 + 384 * 8, dtype=torch.int32, device=dev)
        variant['kb'] = torch.zeros(2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16,
                                    dtype=torch.float32, device=dev)
    state['wgs218_variants'] = variants
    state['wgs218'] = variants[max(layouts)]
    return state


_WGS218_PARENT_KERNEL = kernel_fn


def kernel_fn(data, state):
    tokens = data['config']['tokens']
    if not (_WGS218_ON and 65 <= tokens <= 256 and 'wgs218' in state):
        return _WGS218_PARENT_KERNEL(data, state)
    call = _WGS218Call(state['wgs218'], data['attn_input'].device,
                       _WGS218_EARLY, state['side_stream'])
    try:
        m = dict(state['moe'])
        for key in ('mod', 'hp_mod'):
            if key in m:
                m[key] = _WGS218Proxy(m[key], call)
        for key in ('nf_mods', 'smv_mods'):
            if key in m:
                m[key] = {k: _WGS218Proxy(v, call) for k, v in m[key].items()}
        return _WGS218_PARENT_KERNEL(data, dict(state, moe=m))
    finally:
        call.close()

# T218 selection: exact KPERM3 + SC6 + WPR device stack; ordinary late scratch
# initialization. The early-initialization arm lost in the fresh-input comparison.

# Independent host step: defer unused native route while keeping ordinary
# late scratch initialization. Native fallback restoration is unchanged.

# WGS FP4 DQ8: reuse the exact P136 bit layout and eight-operation decode.
# Native-route deferral and late call-local initialization are unchanged.

# C31 reset scratch: cc-attn KZ source delta, with a C15 acq_rel exit ticket.
# All activations, results and input-dependent partials are cleared or call-local.


# ---------------------------------------------------------------------------------------------------------------
# cc-layer 316 WAVE: weight planes stored stage-major, so at each step the CTAs of one K rank read one contiguous
# run instead of 12-16 KB pieces a whole row block apart. Same bytes and values, same math and summation order;
# only the address of each weight stage moves.
#
# W1ZWAVE: the w1z planes (qkv_gate, pooler, unpooler) behind the 9..64-token projections (w1z, px and their PNFM,
# PWW, PWWX, PWWF, QPD and PSUM variants). Stage (rb, s), KG = 2 k-tiles of 6 KB, moves from rb * nkt + s to
# s * (N / 64) + rb. Kernels built for 8 tokens keep the row-block-major address and read a kept row-block-major
# copy: at 2..8 tokens the stage-major planes measured slower on the sliding layer (v1s +1.1 us, #7732).
W1ZWAVE = True
_WV_FORMS = (("wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + j) * KG * 6144",
              "wpk + (TOKN < 16 ? (u64)(row0 / 64 + q) * nkt + kt0 + j\n"
              "                  : (u64)(kt0 + j) * (N / 64) + row0 / 64 + q) * KG * 6144"),
             ("wpk + ((u64)(row0 / 64 + q) * nkt + kt0 + i) * KG * 6144",
              "wpk + (TOKN < 16 ? (u64)(row0 / 64 + q) * nkt + kt0 + i\n"
              "                  : (u64)(kt0 + i) * (N / 64) + row0 / 64 + q) * KG * 6144"))


def _wv_src(src):
    for old, new in _WV_FORMS:
        src = src.replace(old, new)
    return src


def _wv_unsrc(src):
    for old, new in _WV_FORMS:
        src = src.replace(new, old)
    return src


if W1ZWAVE:
    assert W1Z_KG == 2
    assert not (_W1ZKERNELS or _PX_KERNELS or _W1ZN_KERNELS or _PXN_KERNELS or _PWW_KERNELS or _PWWX_KERNELS
                or _PWWF_KERNELS or _PSUM_KERNELS or _QPD_KERNELS)
    for _wv_name, _wv_count in (("_W1ZSRC", 1), ("_W1ZSRC_N", 1), ("_PXSRC", 2), ("_PWW_ISSUE", 1),
                                ("_PWWX_ISSUE", 1), ("_PWWX_W", 1), ("_PWWF_ISSUE", 2)):
        _wv_text = globals()[_wv_name]
        assert sum(_wv_text.count(old) for old, _ in _WV_FORMS) == _wv_count, _wv_name
        _wv_text = _wv_src(_wv_text)
        assert _wv_text.count("* nkt + kt0") == _wv_count, _wv_name
        globals()[_wv_name] = _wv_text
    del _wv_name, _wv_count, _wv_text

    _WV_QPD_PARENT = _qpd_source

    def _qpd_source(src, family, mode):
        # the parent's anchors are written against the row-block-major address
        return _wv_src(_WV_QPD_PARENT(_wv_unsrc(src), family, mode))

    _WV_PREPARE_PARENT = _w1z_prepare

    def _w1z_prepare(dense):
        g = _WV_PREPARE_PARENT(dense)
        moved = {}
        for e in g.values():
            wz = e["wz"]
            if id(wz) not in moved:
                nrb, nkt = e["n"] // 64, e["k"] // (64 * W1Z_KG)
                assert wz.is_contiguous() and wz.numel() == nrb * nkt * W1Z_KG * 6144
                moved[id(wz)] = (wz, wz.view(nrb, nkt, W1Z_KG * 6144).transpose(0, 1).contiguous())
            e["wz8"], e["wz"] = moved[id(wz)]
        return g

    def _wv8(g, m):
        return dict(g, wz=g["wz8"]) if m <= 8 and "wz8" in g else g

    _WV_W1Z_PARENT = _w1z

    def _w1z(x, name, g, m, n, k):
        return _WV_W1Z_PARENT(x, name, _wv8(g, m), m, n, k)

    _WV_PNFM_PARENT = _w1z_pnfm

    def _w1z_pnfm(x, g, m, n, k, p, nw_vec, xss, xst):
        return _WV_PNFM_PARENT(x, _wv8(g, m), m, n, k, p, nw_vec, xss, xst)

# ORSWAVE: the sliding layer's o planes (oresident at 1..64 tokens). Stage i (KG = 2 k-tiles, 16 KB) of 64-row
# group rg moves from (rg * NK + i * KG) * 8 KB to (i * (N / 64) + rg) * KG * 8 KB.
ORSWAVE = True
_OW_FORM = ("w+((u64)(blockIdx.x*NWG+wg)*NK+i*KG)*8192", "w+((u64)i*(N/64)+blockIdx.x*NWG+wg)*KG*8192")
if ORSWAVE:
    assert _ORS_CFG["kg"] == 2 and not _ORS_KERNELS and _ORS_SRC.count(_OW_FORM[0]) == 2
    _ORS_SRC = _ORS_SRC.replace(*_OW_FORM)
    _OW_PARENT_PREPARE = prepare

    def prepare(weights):
        state = _OW_PARENT_PREPARE(weights)
        w = state.get("ors_w")
        if w is not None:
            n, k = state["dense"]["o"].shape
            kg = _ORS_CFG["kg"]
            assert w.is_contiguous() and w.numel() == n * k and n % 64 == 0 and k % (64 * kg) == 0
            state["ors_w"] = w.view(n // 64, k // (64 * kg), kg * 4096).transpose(0, 1).contiguous()
        return state


# T196: fixed public cuBLASLt72x64 algorithm, FP32 accumulation and no K split.
# Independently written source. Public profile supplied an algorithm idea only;
# no unlicensed entrant code is reused. NVIDIA cuBLASLt documentation specifies
# compute32F intermediates >=32 bits and SPLITK_NUM1 has no split reduction.
_P250_PREPARE = prepare
_P250_MODULE = None
_P250_CPP = '// Independent wrapper around NVIDIA\'s public cuBLASLt API.\n// Idea-only performance lead: ruwwww/open-kernel-challenge, commit\n// c035bf9d5a7d2445d8c8ee5ce49e63b8bb36f49d, profile c512f73af0454fa2,\n// identifies a 72x64 QKV tile. No source from that unlicensed repo is reused.\n// API metadata below selects that algorithm with explicit FP32 computation,\n// no split-K reduction, and one final BF16 conversion.\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <cublasLt.h>\n#include <map>\n#include <memory>\n#include <vector>\n\nnamespace {\nvoid check(cublasStatus_t status, const char* what) {\n  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, what, ": cuBLASLt status ", int(status));\n}\n\nstruct Handle {\n  cublasLtHandle_t value{};\n  Handle() { check(cublasLtCreate(&value), "create"); }\n  ~Handle() { if (value) cublasLtDestroy(value); }\n};\n\ncublasLtHandle_t handle(int device) {\n  // Handles carry no tensor pointers, partial results, or per-call data.\n  thread_local std::map<int, std::unique_ptr<Handle>> handles;\n  auto& value = handles[device];\n  if (!value) value = std::make_unique<Handle>();\n  return value->value;\n}\n\nstruct Descriptors {\n  cublasLtMatmulDesc_t operation{};\n  cublasLtMatrixLayout_t a{}, b{}, c{};\n  ~Descriptors() {\n    if (c) cublasLtMatrixLayoutDestroy(c);\n    if (b) cublasLtMatrixLayoutDestroy(b);\n    if (a) cublasLtMatrixLayoutDestroy(a);\n    if (operation) cublasLtMatmulDescDestroy(operation);\n  }\n};\n\nuint32_t get(cublasLtMatmulAlgo_t const& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {\n  uint32_t result = 0;\n  size_t written = 0;\n  size_t size = (attr == CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID ||\n                 attr == CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID) ? sizeof(uint16_t) : sizeof(uint32_t);\n  check(cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &result, size, &written), "algo get");\n  TORCH_CHECK(written == size, "algorithm attribute size");\n  return result;\n}\n\nvoid set(cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr, uint32_t value) {\n  // NVIDIA documents the two shape IDs as uint16_t, unlike the other fields.\n  size_t size = (attr == CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID ||\n                 attr == CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID) ? sizeof(uint16_t) : sizeof(uint32_t);\n  auto status = cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &value, size);\n  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "algo set attribute ", int(attr),\n              " value ", value, ": status ", int(status));\n  TORCH_CHECK(get(algo, attr) == value, "algorithm attribute not retained");\n}\n\nstruct Plan {\n  Descriptors desc;\n  cublasLtMatmulAlgo_t algo{};\n  cublasLtMatmulHeuristicResult_t checked{};\n  cublasLtHandle_t lt{};\n  uint64_t numerical_flags = 0;\n  Plan(int device, int64_t m, int64_t n, int64_t k, bool fp32_output) {\n    lt = handle(device);\n    cudaDataType_t output_type = fp32_output ? CUDA_R_32F : CUDA_R_16BF;\n    check(cublasLtMatmulDescCreate(&desc.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F), "FP32 compute");\n    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;\n    check(cublasLtMatmulDescSetAttribute(desc.operation, CUBLASLT_MATMUL_DESC_TRANSA,\n                                       &ta, sizeof(ta)), "transpose A");\n    check(cublasLtMatmulDescSetAttribute(desc.operation, CUBLASLT_MATMUL_DESC_TRANSB,\n                                       &tb, sizeof(tb)), "transpose B");\n    // Column-major W^T[k,n], X^T[k,m], Y^T[n,m]: physical Y is contiguous[m,n].\n    check(cublasLtMatrixLayoutCreate(&desc.a, CUDA_R_16BF, k, n, k), "weight layout");\n    check(cublasLtMatrixLayoutCreate(&desc.b, CUDA_R_16BF, k, m, k), "input layout");\n    check(cublasLtMatrixLayoutCreate(&desc.c, output_type, n, m, n), "output layout");\n    check(cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,\n        CUDA_R_16BF, CUDA_R_16BF, output_type, output_type, 66, &algo), "algorithm init");\n    set(algo, CUBLASLT_ALGO_CONFIG_TILE_ID, 124);  // CUDA13 metadata: 72x64\n    set(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1);\n    set(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_REDUCTION_SCHEME_NONE);\n    set(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 0);\n    set(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 0);\n    set(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, 35);\n    set(algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, 0);\n    set(algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, 2);\n    size_t written = 0;\n    check(cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,\n            &numerical_flags, sizeof(numerical_flags), &written), "numerical flags");\n    TORCH_CHECK(written == sizeof(numerical_flags), "numerical flag size");\n    TORCH_CHECK((numerical_flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) ==\n                CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F, "inner dot product must accumulate FP32");\n    check(cublasLtMatmulAlgoCheck(lt, desc.operation, desc.a, desc.b, desc.c, desc.c,\n                                 &algo, &checked), "algorithm check");\n    check(checked.state, "algorithm validity");\n    TORCH_CHECK(get(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) == 1 &&\n                get(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME) == CUBLASLT_REDUCTION_SCHEME_NONE,\n                "FP32 reduction contract");\n  }\n};\n}\n\nat::Tensor lt72(at::Tensor x, at::Tensor w, bool fp32_output) {\n  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "CUDA device");\n  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "BF16 operands");\n  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "matrix dimensions");\n  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "contiguous operands");\n  TORCH_CHECK(w.size(0) % 8 == 0 && w.size(1) % 8 == 0, "aligned dimensions");\n  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&\n              reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "aligned pointers");\n  c10::cuda::CUDAGuard guard(x.device());\n  Plan p(x.get_device(), x.size(0), w.size(0), w.size(1), fp32_output);\n  auto out = at::empty({x.size(0), w.size(0)}, x.options().dtype(fp32_output ? at::kFloat : at::kBFloat16));\n  // The workspace is owned by this call; none of its bytes are kept in state.\n  auto workspace = at::empty({int64_t(p.checked.workspaceSize)}, x.options().dtype(at::kByte));\n  float alpha = 1.f, beta = 0.f;\n  check(cublasLtMatmul(p.lt, p.desc.operation, &alpha, w.data_ptr(), p.desc.a,\n      x.data_ptr(), p.desc.b, &beta, out.data_ptr(), p.desc.c, out.data_ptr(), p.desc.c,\n      &p.algo, workspace.data_ptr(), workspace.numel(), at::cuda::getCurrentCUDAStream()), "matmul");\n  return fp32_output ? out.to(at::kBFloat16) : out;\n}\n\nstd::vector<int64_t> metadata(int device, int64_t m, int64_t n, int64_t k, bool fp32_output) {\n  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));\n  Plan p(device,m,n,k,fp32_output);\n  return {int64_t(cublasLtGetVersion()), int64_t(p.checked.workspaceSize),\n          get(p.algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM), get(p.algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME),\n          int64_t(p.numerical_flags)};\n}\n'

def _p250_build():
    global _P250_MODULE
    if _P250_MODULE is None:
        import hashlib
        from torch.utils.cpp_extension import load_inline
        tag = hashlib.sha256(_P250_CPP.encode()).hexdigest()[:12]
        _P250_MODULE = load_inline('cxp250_fixed_' + tag, cpp_sources=_P250_CPP,
            functions=['lt72', 'metadata'], with_cuda=True,
            extra_cflags=['-O3', '-DNDEBUG', '-std=c++20'],
            extra_ldflags=['-l:libcublasLt.so.13'], verbose=False)
    return _P250_MODULE

def prepare(weights):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        compiled = pool.submit(_p250_build)
        state = _P250_PREPARE(weights)
        try:
            state['p250_module'] = compiled.result()
        except Exception:
            state['p250_module'] = None
    return state

def _p250_try(x, w, state):
    module = state.get('p250_module')
    if (module is None or x.ndim != 2 or w.ndim != 2 or
            not 129 <= x.shape[0] <= 256 or x.shape[1] != w.shape[1] or
            x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or
            not x.is_cuda or w.device != x.device or
            not x.is_contiguous() or not w.is_contiguous() or
            w.shape[0] % 8 or w.shape[1] % 8 or
            x.data_ptr() % 16 or w.data_ptr() % 16):
        return None
    # Only descriptor/algorithm metadata is queried. No operand values, timing,
    # tensors or workspace enter a cache. Unsupported library/shape uses parent.
    try:
        module.metadata(x.device.index, x.shape[0], w.shape[0], w.shape[1], False)
    except RuntimeError:
        return None
    return module.lt72(x, w, False)


_P250_LINEAR = _linear
def _linear(x, w, name, state, cnt='gemm_cnt'):
    if name == 'qkv_gate' and w is state['dense']['qkv_gate']:
        out = _p250_try(x, w, state)
        if out is not None:
            return out
    return _P250_LINEAR(x, w, name, state, cnt)


# ---------------------------------------------------------------------------------------------------------------
# cc-mega FSS: the WGS MoE's final pass at 65..256 tokens reads each route's y once. It read every row twice (once for the route's sum of
# squares, once for the weighted sum) and every thread loaded the route's topk weight and ran its own rsqrt. Now y stays in registers between
# the two steps and one thread per route computes r = w * rsqrt(ss / HD + eps) and hands it over through the CTA's shared memory. Same
# expressions in the same order on the same FP32 values, so the output bits don't change; nothing is kept past the token.
def _fss_rep(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)

_WGS218_SOURCE = _fss_rep(_WGS218_SOURCE, '''      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x''', '''      float ps[8];
      float4 ya[8], yb[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ya[sl] = a; yb[sl] = b;
          ps[sl] = a.x * a.x''')
_WGS218_SOURCE = _fss_rep(_WGS218_SOURCE, '''        red[NW * 8 + tid] = tsum;
''', '''        red[NW * 8 + tid] = S.pos[tk * 8 + tid] >= 0 ? p.topk_w[tk * 8 + tid] * rsqrtf(tsum * (1.f / HD) + 1e-8f) : 0.f;  // this route's r
''')
_WGS218_SOURCE = _fss_rep(_WGS218_SOURCE, '''          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          acc[0] += r * a.x;''', '''          const float r = red[NW * 8 + sl];
          const float4 a = ya[sl], b = yb[sl];
          acc[0] += r * a.x;''')


# ---------------------------------------------------------------------------------------------------------------
# cc-mega FSK, WGS MoE 65..256 tokens: the final pass (weighted sum of each token's routes with the post-expert norm) runs as its own small kernel instead of
# inside the MoE grid. Each MoE CTA exits at the end of phase B; griddepcontrol.wait in the new kernel replaces the atomic grid barrier and its exit ticket, and the
# unpooler's CTAs can land beside it instead of waiting for the MoE's register file and 231 KB of shared memory. Same expressions on the same FP32 values, y read once, r
# computed by one thread per route (FSS). The per-launch flags are zeroed in the new kernel, inside the call, on the only path there is (C1, C31). The MoE leaves each
# token's route positions in this call's own scratch (fb, the unused ss region) for it.
def _fsk_rep(s, old, new, count=1):
    assert s.count(old) == count, (old[:80], s.count(old), count)
    return s.replace(old, new)

_FSK_KERNEL = r'''
// the final pass: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]; item = one token's whole row (thread = 8 columns)
__global__ void __launch_bounds__(NT, 1) wgs_final(Params p) {
  __shared__ float red[(NW + 1) * 8];
  __shared__ int qs[8];
  static_assert(HD == NT * 8, "8 columns per thread");
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // the next kernel may land now; it waits for this grid before it reads anything
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // the whole MoE grid is done and its stores are visible
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
  }
  const short* posg = reinterpret_cast<const short*>(p.ss);
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float wv = 0.f;
    if (tid < 8) {
      const int q = posg[tk * 8 + tid];
      qs[tid] = q;
      if (q >= 0) wv = p.topk_w[tk * 8 + tid];
    }
    CTA_SYNC();
    int qv[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) qv[sl] = qs[sl];
    float ps[8];
    float4 ya[8], yb[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      ps[sl] = 0.f;
      if (qv[sl] >= 0) {
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
        ya[sl] = a; yb[sl] = b;
        ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
      }
    }
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
      }
    if (lane == 0) {
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
    }
    CTA_SYNC();
    if (tid < 8) {
      float tsum = 0.f;
      for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
      red[NW * 8 + tid] = qs[tid] >= 0 ? wv * rsqrtf(tsum * (1.f / HD) + 1e-8f) : 0.f;  // this route's r
    }
    CTA_SYNC();
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {
        const float r = red[NW * 8 + sl];
        const float4 a = ya[sl], b = yb[sl];
        acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
        acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
      }
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
    CTA_SYNC();  // red and qs are reused by the next token
  }
}

}  // namespace okc
'''
def _fsk_patch(src):
    s = src
    # the MoE kernel: export this CTA's tokens' route positions into this call's scratch, right after routing
    s = _fsk_rep(s, '''  route(p, S);
#if OKC_WGS && OKC_WGSPR
''', '''  route(p, S);
  {  // for wgs_final (this CTA's tokens' 8 route positions; p.ss is call-local and otherwise unused here)
    const int tkp = blockIdx.x + (tid >> 3) * gridDim.x;
    if (tkp < p.M) reinterpret_cast<short*>(p.ss)[tkp * 8 + (tid & 7)] = S.pos[tkp * 8 + (tid & 7)];
  }
#if OKC_WGS && OKC_WGSPR
''')
    a = s.index('  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still\n')
    b = s.index('  DBG(5);  // nothing to reset at exit')
    s = s[:a] + '  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\n' + s[b:]
    s = _fsk_rep(s, '}  // namespace okc\n', _FSK_KERNEL[1:])
    s = _fsk_rep(s, '''  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cxwgs218::moe_fused<true>, p));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
''', '''  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cxwgs218::moe_fused<true>, p));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  cudaLaunchConfig_t cfg2 = {};
  cfg2.gridDim = dim3((unsigned)grid); cfg2.blockDim = dim3(cxwgs218::NT); cfg2.stream = stream;
  cfg2.attrs = &attr; cfg2.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, cxwgs218::wgs_final, p));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
''')
    return s

_WGS218_SOURCE = _fsk_patch(_WGS218_SOURCE)

# ---- BS8 (cc-attn): boundary reductions read by one thread, not by all 256. Same sums in the same order, same counted
# st.async pushes and mbarriers (T272); only who loads the totals changes. Exact: all other threads load the two results. ----
_BS8_OLD = (
    "__device__ __forceinline__ float4 cluster_sum4(float4* slot, float4 v, unsigned long long* bar) {\n",
    "            q = block_sum4(q, red4);\n            if (!sliced) q = cluster_sum4(slot4, q, b272_bars + 2);\n            const float r1 = rsqrtf(q.x / 8192.f + 1e-8f);\n",
    "            const float ss2_raw = q.y + r1 * (2.f * q.z + r1 * q.w);\n            ss2 = isnan(ss2_raw) ? ss2_raw : fmaxf(ss2_raw, 0.f);\n",
    "    const float ss2_all = ss2_whole ? ss2 : cluster_sum(slot2, ss2, b272_bars + 1);\n",
    "    __shared__ float4 red4[8], slot4[8];\n",
)
_BS8_NEW = (
    r'''// BS8: threads 0..7 hold the block total (they push it); thread 0 alone reads the cluster's slots.
__device__ __forceinline__ float4 block_sum4_few(float4 v, float4* red) {
    for (int o = 16; o > 0; o >>= 1) {
        v.x += __shfl_xor_sync(0xffffffff, v.x, o);
        v.y += __shfl_xor_sync(0xffffffff, v.y, o);
        v.z += __shfl_xor_sync(0xffffffff, v.z, o);
        v.w += __shfl_xor_sync(0xffffffff, v.w, o);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    if (threadIdx.x < 8) {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float4 t = red[w];
            s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;
        }
    }
    return s;
}
__device__ __forceinline__ void cluster_push4(float4* slot, float4 v, unsigned long long* bar) {
    u32 rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if (threadIdx.x < 8) {
        u32 local = (u32)__cvta_generic_to_shared(&slot[rank]);
        u32 remote, remote_bar;
        const u32 local_bar = (u32)__cvta_generic_to_shared(bar);
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"((u32)threadIdx.x));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_bar) : "r"(local_bar), "r"((u32)threadIdx.x));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
    }
}
__device__ __forceinline__ float cluster_sum_one(float* slot, float v, unsigned long long* bar, float* res) {
    u32 rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if (threadIdx.x < 8) {
        u32 local = (u32)__cvta_generic_to_shared(&slot[rank]);
        u32 remote, remote_bar;
        const u32 local_bar = (u32)__cvta_generic_to_shared(bar);
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"((u32)threadIdx.x));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_bar) : "r"(local_bar), "r"((u32)threadIdx.x));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                     :: "r"(remote), "f"(v), "r"(remote_bar) : "memory");
    }
    if (threadIdx.x == 0) {
        b272_wait(bar);
        float s = 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r) s += slot[r];
        *res = s;
    }
    __syncthreads();
    return *res;
}
__device__ __forceinline__ float4 cluster_sum4(float4* slot, float4 v, unsigned long long* bar) {
''',
    '''            const float4 qt = block_sum4_few(q, red4);
            if (!sliced) cluster_push4(slot4, qt, b272_bars + 2);
            if (threadIdx.x == 0) {
                float4 qa = qt;
                if (!sliced) {
                    b272_wait(b272_bars + 2);
                    qa = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float4 t = slot4[r];
                        qa.x += t.x; qa.y += t.y; qa.z += t.z; qa.w += t.w;
                    }
                }
                const float rt = rsqrtf(qa.x / 8192.f + 1e-8f);
                const float st = qa.y + rt * (2.f * qa.z + rt * qa.w);
                bs8_res = make_float2(rt, isnan(st) ? st : fmaxf(st, 0.f));
            }
            __syncthreads();
            const float2 rr = bs8_res;
            const float r1 = rr.x;
''',
    "            ss2 = rr.y;\n",
    "    const float ss2_all = ss2_whole ? ss2 : cluster_sum_one(slot2, ss2, b272_bars + 1, &bs8_one);\n",
    "    __shared__ float4 red4[8], slot4[8];\n    __shared__ float2 bs8_res;\n    __shared__ float bs8_one;\n",
)
_BS8_BASE_SRC = _BOUNDARY_SRC
_BS8_SRC = _BOUNDARY_SRC
for _bs8_o, _bs8_n in zip(_BS8_OLD, _BS8_NEW):
    assert _BS8_SRC.count(_bs8_o) == 1, _bs8_o[:60]
    _BS8_SRC = _BS8_SRC.replace(_bs8_o, _bs8_n)

# ==== cc-attn D32X: three exact changes to the attention -> o -> boundary chain, all same values, same order ====
# UG: oresident's W descriptor is uniform at NWG 1 (constexpr wg), so no per-stage R2UR + ALU in the wgmma loop.
# XT: at 9..64 tokens o loads x by one TMA per 64-k tile (zero-filled rows past M, as w1z/px already do) instead of a 16 B
#     cp.async per thread; at those shapes x is 33-65 KB per CTA. 1..8 tokens keep the thread loads (they lose there).
# BS8: at 17+ tokens (2 boundary CTAs per SM) one thread reads a boundary reduction and the rest load the two results.
_D32X_MIN_XT, _D32X_MIN_BS = 16, 17


def _d32x_rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:70])
    return s.replace(old, new)


_ORS_SRC = _d32x_rep(_ORS_SRC, "        int wg = warp >> 2;\n#pragma unroll\n        for (int j=0; j<TOKN/2; ++j) acc[j]=0.f;",
                     "#if NWG == 1\n        constexpr int wg = 0;\n#else\n        int wg = warp >> 2;\n#endif\n#pragma unroll\n        for (int j=0; j<TOKN/2; ++j) acc[j]=0.f;")
_ORS_SRC = _d32x_rep(_ORS_SRC, "{WGMMA}\n", """{WGMMA}
#define XT (TOKN >= 16)
#if XT
struct alignas(64) TMap { u64 opaque[16]; };
__device__ __forceinline__ void tma2d(void* dst, const TMap* map, int c0, int c1, u64* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(sm32(dst)), "l"((u64)map), "r"(c0), "r"(c1), "r"(sm32(bar)) : "memory");
}
#endif
""")
_ORS_SRC = _d32x_rep(_ORS_SRC, "oresident(const u16* __restrict__ x, const unsigned char* __restrict__ w,",
                     "oresident(\n#if XT\n          const __grid_constant__ TMap tmx,\n#endif\n          const u16* __restrict__ x, const unsigned char* __restrict__ w,")
_ORS_SRC = _d32x_rep(_ORS_SRC, "    u64* empty = full + NS;\n", "    u64* empty = full + NS;\n#if XT\n    u64* xbar = empty + NS;\n#endif\n")
_ORS_SRC = _d32x_rep(_ORS_SRC, '''        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");''',
                     '''#if XT
        mbar_init(xbar, 1);
#endif
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");''')
_ORS_SRC = _d32x_rep(_ORS_SRC, "    for (int q = tid; q < XB / 16; q += (PREFILL ? NWG*128 : NT)) {", """#if XT
    if (tid == 0) {
        mbar_expect_tx(xbar, XB);
#pragma unroll
        for (int kt = 0; kt < NK; ++kt) tma2d(xs + kt * TOKN * 128, &tmx, kt * 64, 0, xbar);
    }
    mbar_wait(xbar, 0);
#else
    for (int q = tid; q < XB / 16; q += (PREFILL ? NWG*128 : NT)) {""")
_ORS_SRC = _d32x_rep(_ORS_SRC, '''    asm volatile("cp.async.commit_group;\\n cp.async.wait_group 0;" ::: "memory");''',
                     '''    asm volatile("cp.async.commit_group;\\n cp.async.wait_group 0;" ::: "memory");
#endif''')
_D32X_PARENT_ORS_SMEM = _ors_smem


def _ors_smem(tokn, k, p):
    return _D32X_PARENT_ORS_SMEM(tokn, k, p) + (16 if tokn >= _D32X_MIN_XT else 0)


def _d32x_ors_params(x, wp, out, m, n, tokn, k):
    ptrs = [ctypes.c_uint64(v) for v in (x.data_ptr(), wp.data_ptr(), out.data_ptr())]
    ints = [ctypes.c_int32(v) for v in (m, n)]
    keep = [ptrs, ints]
    if tokn >= _D32X_MIN_XT:
        tbuf, taddr = _tmap_x(x.data_ptr(), k, m, k * 2, 64, tokn)
        keep.append(tbuf)
        return (ctypes.c_void_p * 6)(taddr, *[ctypes.addressof(v) for v in ptrs + ints]), keep
    return (ctypes.c_void_p * 5)(*[ctypes.addressof(v) for v in ptrs + ints]), keep


def _ors(x, state, m, n, k, mode):
    wp = state.get("ors_w")
    p = _ORS_CFG
    if (wp is None or mode != 3 or not _ors_ok(p, m, n, k) or x.shape[1] != k or not x.is_contiguous() or x.data_ptr() % 16 or wp.numel() != n * k):
        return None
    tokn = (m + 7) // 8 * 8
    kern = _ors_kernel(tokn, k, p, 1)
    smem = _ors_smem(tokn, k, p)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    params, keep = _d32x_ors_params(x, wp, out, m, n, tokn, k)
    _w1z_launch(kern, n // (64 * p["nwg"]), 128 * p["nwg"] + 32, smem, params)
    del keep
    return out


def _ors8(x, state, m, n, k, p):
    wp = state.get("ors_w")
    if (wp is None or not _ors_ok(p, m, n, k) or x.shape[1] != k or not x.is_contiguous() or x.data_ptr() % 16 or wp.numel() != n * k):
        return None
    tokn = (m + 7) // 8 * 8
    kern = _ors_kernel(tokn, k, p, 1)
    smem = _ors_smem(tokn, k, p)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    params, keep = _d32x_ors_params(x, wp, out, m, n, tokn, k)
    _w1z_launch(kern, n // (64 * p["nwg"]), 128 * p["nwg"] + 32, smem, params)
    del keep
    return out


_D32X_BASE_BOUNDARY_SRC = _BOUNDARY_SRC
_D32X_PSUM_BASE, _D32X_PSUM_BS = _PSUM_BND, {}
_D32X_PARENT_PREPARE = prepare


def prepare(weights):
    state = _D32X_PARENT_PREPARE(weights)
    k = _PDLKernel(cupy.RawKernel(_BS8_SRC, "boundary", options=("--std=c++17",)))
    k.compile()
    state["_d32x_bs8"] = k
    # the same PSUM boundaries the parent's prepare compiled, built from the BS8 source
    global _BOUNDARY_SRC, _PSUM_BND
    saved = _BOUNDARY_SRC, _PSUM_BND
    _BOUNDARY_SRC, _PSUM_BND = _BS8_SRC, _D32X_PSUM_BS
    try:
        for cs in sorted(saved[1]):
            _psum_boundary_kernel(cs)
    finally:
        _BOUNDARY_SRC, _PSUM_BND = saved
    return state


_D32X_PARENT_BOUNDARY = _boundary


def _boundary(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols, has_gpost, write_f32, state, zss=None, zst=1):
    global _BOUNDARY_SRC, _PSUM_BND
    tokens = stream.shape[0]
    if not (_D32X_MIN_BS <= tokens <= CLUSTER_BOUNDARY_MAX_TOKENS and "_d32x_bs8" in state):
        return _D32X_PARENT_BOUNDARY(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols, has_gpost, write_f32, state, zss, zst)
    saved = state["boundary"], _BOUNDARY_SRC, _PSUM_BND
    state["boundary"], _BOUNDARY_SRC, _PSUM_BND = state["_d32x_bs8"], _BS8_SRC, _D32X_PSUM_BS
    try:
        return _D32X_PARENT_BOUNDARY(stream, br, gate, gpost, wnext, out_stream, out_h, out_h32, br_cols, has_gpost, write_f32, state, zss, zst)
    finally:
        state["boundary"], _BOUNDARY_SRC, _PSUM_BND = saved



# cx-proj T309: adjacent-column pairs in the NORMW pooler epilogue.
# Original BF16 weights, FP32 split-K order and high-bit-first norm tree.
# Only output ownership/load-store width changes; all synchronization stays.
_P295_NWV_OLD = '    // the norm weight of the column this lane stores in the epilogue (prow = lane % PRW), loaded before the\n    // K loop so its DRAM latency is not in the tail\n    unsigned short nwv;\n    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(nwv) : "l"(nw + row0 + rank * PRW + (lane % PRW)));\n'
_P295_NWV_NEW = '    // Two adjacent original BF16 norm weights, for this lane\'s paired output columns.\n    // The pair stays packed in one register across the unchanged K loop.\n    u32 nwv;\n    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(nwv) : "l"(nw + row0 + rank * PRW + 2 * (lane % (PRW / 2))));\n'
_P295_LOOP = '#if NORMW\n    static_assert(PRW >= 2 && PRW <= 32 && 32 % PRW == 0 && NT % 32 == 0 && TS % 2 == 0,\n                  "NORMW pairs: aligned adjacent columns and whole-warp token segments");\n    for (int b0 = warp * 64; b0 < PRW * mt; b0 += 2 * NT) {\n        const int idx = b0 + 2 * lane;\n        const bool live = idx < PRW * mt;\n        const int prow = idx % PRW, tok = live ? idx / PRW : 0;\n        float sum0 = 0.f, sum1 = 0.f;\n#pragma unroll\n        for (int v = 0; v < CS; ++v) {\n            const float2 part = *reinterpret_cast<const float2*>(red + ((u64)v * TOKN + tok) * TS + prow);\n            sum0 += part.x;\n            sum1 += part.y;\n        }\n        u32 pb;\n        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pb) : "f"(sum1), "f"(sum0));\n        const float pv0 = __uint_as_float(pb << 16);\n        const float pv1 = __uint_as_float(pb & 0xffff0000u);\n        const float y0 = pv0 * (1.f + __uint_as_float(nwv << 16));\n        const float y1 = pv1 * (1.f + __uint_as_float(nwv & 0xffff0000u));\n        u32 yb;\n        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(yb) : "f"(y1), "f"(y0));\n        if (live) *reinterpret_cast<u32*>(reinterpret_cast<u16*>(outp) + (u64)tok * N + row0 + rank * PRW + prow) = yb;\n        float sq0 = live ? __fmul_rn(pv0, pv0) : 0.f;\n        float sq1 = live ? __fmul_rn(pv1, pv1) : 0.f;\n#pragma unroll\n        for (int o = PRW / 4; o > 0; o >>= 1) {\n            sq0 += __shfl_xor_sync(0xffffffffu, sq0, o);\n            sq1 += __shfl_xor_sync(0xffffffffu, sq1, o);\n        }\n        // Preserve the parent\'s high-bit-first XOR tree: combine adjacent columns LAST.\n        const float sq = sq0 + sq1;\n        if (live && prow == 0) atomicAdd(xss + (u64)tok * xst, sq);\n    }\n#else\n'

def _p295_source(src):
    for old, new in ((_NORMW_LOOP, _P295_LOOP), (_P295_NWV_OLD, _P295_NWV_NEW)):
        assert src.count(old) == 1
        src = src.replace(old, new)
    return src

_P295_W1ZN_SRC = _p295_source(_W1ZSRC_N)
_P295_NATIVE_W1ZN = _w1zn_kernel
_P295_NATIVE_PXN = _pxn_kernel
_P295_KERNELS = {}

def _w1zn_kernel(tokn, cs, ns, ecap, occ, sb):
    if not (8 <= tokn <= 32 and cs in (2, 4, 8)):
        return _P295_NATIVE_W1ZN(tokn, cs, ns, ecap, occ, sb)
    key = (tokn, cs, ns, ecap, occ, W1Z_KG, sb, ZD, W1Z_EXG if tokn <= W1Z_EXG_MAX_M else 0)
    kernel = _P295_KERNELS.get(('w1z',) + key)
    if kernel is None:
        src = _P295_W1ZN_SRC.replace("{WGMMA}", _w1z_wgmma_src(tokn))
        for name, value in zip(("TOKN", "CS", "NS", "ECAP", "OCC", "KG", "SB", "ZD", "EXG"), key):
            src = src.replace("{" + name + "}", str(int(value)))
        mod = cupy.RawModule(code=_pdl_src(src), options=("-std=c++17", "-arch=sm_90a"))
        fn = mod.get_function("w1zgemm")
        fn.max_dynamic_shared_size_bytes = _w1z_smem(tokn, cs, ns, ecap, W1Z_KG, sb)
        raw = fn.kernel if isinstance(fn, cupy.RawKernel) else fn
        _P295_KERNELS[('w1z',) + key] = kernel = (fn, int(raw.ptr))
    return kernel

def _pxn_kernel(tokn, p):
    if not (8 <= tokn <= 32 and p['cs'] in (2, 4, 8)):
        return _P295_NATIVE_PXN(tokn, p)
    key = (tokn,) + tuple(p[t] for t in ('cs', 'xp', 'nx', 'nw', 'ecap', 'occ', 'sb', 'pitch')) + (ZD,)
    kernel = _P295_KERNELS.get(('px',) + key)
    if kernel is None:
        src = _normw_src(_px_source(p['sb'], p['pitch']), 'const float* __restrict__ exc_val, int M, int N, int K, int KX')
        src = _p295_source(src).replace('{WGMMA}', _w1z_wgmma_src(tokn))
        values = dict(TOKN=tokn, NWG=1, CS=p['cs'], XP=p['xp'], NSX=p['nx'], NSW=p['nw'], KG=2,
                      ECAP=p['ecap'], OCC=p['occ'], IP=0, OUT_FP32=0, REDG=0, ROT=0, WL=1, XB=tokn,
                      XCP=0, ZC=1, SAFE_RS=1, ZD=ZD)
        for name, value in values.items():
            src = src.replace('{' + name + '}', str(int(value)))
        mod = cupy.RawModule(code=_pdl_src(src), options=('-std=c++17', '-arch=sm_90a'))
        fn = mod.get_function('pxgemm')
        fn.max_dynamic_shared_size_bytes = _px_smem(tokn, p)
        raw = fn.kernel if isinstance(fn, cupy.RawKernel) else fn
        _P295_KERNELS[('px',) + key] = kernel = (fn, int(raw.ptr))
    return kernel

# cc-attn U256: unpooler on baseline's exact cuBLAS call at 241..256 tokens (#8109: v32s -1.93, v32f -4.02 us in-process).
UPD_CUB = ((129, 160), (241, 256))

# cc-attn WBH mode 2, selected by full-layer job8127; C39 permits hints on our loads.
_WBH_C = ('asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n'
          '                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)) : "memory");')
assert _V13E_SRC.count(_WBH_C) == 1
_V13E_SRC = _V13E_SRC.replace(_WBH_C,
          'asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"\n'
          '                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)), "l"(0x12F0000000000000ull) : "memory");')

# ---- WBH2 (cc-attn): the up-to-64-token weight streams (w1z / px / pww family, o) read their weights with the same
# evict-first L2 hint as the WGS MoE (CUTLASS CacheHintSm90), so a weight line used once is the victim for the next weight
# line, not a dirty intermediate (C39). #8152, us against two parent copies: d16s -1.54/-1.27, d16f -1.06/-.79, d32s
# -2.23/-2.01, d32f -.59/-1.40. A hint only: same bytes loaded, same values, same math. ----
_WBH2_MODE = 3  # bit 0: w1z / px family, bit 1: ors
_WBH2_OLD = ('asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n'
             '                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)) : "memory");')
_WBH2_NEW = ('asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"\n'
             '                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)), "l"(0x12F0000000000000ull) : "memory");')
for _wbh2_name, _wbh2_bit in (("_W1ZSRC", 1), ("_W1ZSRC_N", 1), ("_P295_W1ZN_SRC", 1), ("_PXSRC", 1), ("_ORS_HELPERS", 2)):
    if _WBH2_MODE & _wbh2_bit:
        assert globals()[_wbh2_name].count(_WBH2_OLD) == 1, _wbh2_name
        globals()[_wbh2_name] = globals()[_wbh2_name].replace(_WBH2_OLD, _WBH2_NEW)
del _wbh2_name, _wbh2_bit

# ---- cc-moe MFH: evict-first L2 hint on the 2..8-token fused MoE's expert weights ----
# At 2..8 tokens no local expert holds more than one BT-8 token block, so the b5 module's fused producer reads each
# weight byte once: it now loads the weights evict-first and the activations evict-last, the policy its BT-32
# instances already use with p.l2h. With the pooler and o weights also evict-first (WBH2), the call's dirty lines stay
# in L2 instead of being written back inside the MoE stream (C39). #8182, us against two parent copies: v1s -1.63,
# v1f -1.24 on top of WBH2 (-0.21 / -0.51 without it). A hint only: same bytes loaded, same values, same math.
_MFH_OLD = ('    const bool l2h = BT == 32 && vd_l2h != 0;\n'
            '    uint64_t pol_first = 0, pol_last = 0;\n'
            '    if constexpr (BT == 32) { pol_first = l2_evict_first(); pol_last = l2_evict_last(); }\n')
_MFH_NEW = ('    const bool l2h = (BT == 32 && vd_l2h != 0) || BT == 8;\n'
            '    uint64_t pol_first = 0, pol_last = 0;\n'
            '    if constexpr (BT == 32 || BT == 8) { pol_first = l2_evict_first(); pol_last = l2_evict_last(); }\n')
_MFH_PARENT_B5_SOURCE = _cxl_b5_source


def _cxl_b5_source():
    src = _MFH_PARENT_B5_SOURCE()
    assert src.count(_MFH_OLD) == 1, "mfh anchor"
    return src.replace(_MFH_OLD, _MFH_NEW)


def _cxl_b5_build():
    return load_inline(
        name='cx_layer_small_b5_v1_mfh', cpp_sources=MOE_CPP_SRC,
        cuda_sources=_cxl_b5_source(),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

# ---- VPK (cc-mega, cx-proj T135's packed W): the fused pooler + router at 65..128 tokens reads W from a copy packed in
# prepare(), the same BF16 bytes as [row tile][k tile] blocks already in the 128-byte swizzle the 2D TMA would apply
# (cx-proj's _vg1_pack), so each stage is one contiguous bulk copy instead of a 2D tile of rows 16 KB apart. Same values,
# same math, same FP32 partials; every other shape, and any geometry this can't run, takes the parent. ----
_VPK_H = 'extern "C" __global__ void __launch_bounds__(NT, 1)\nvgt(const __grid_constant__ TMap tmw, const __grid_constant__ TMap tmx, int M, int N, int K, float* __restrict__ outp, int xrows)\n{'
_VPK_P = '        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmw) : "memory");\n'
_VPK_A = "                tma2d(wring + i * WT, &tmw, (kt0 + i) * BK, n0, &full[i]);\n"
_VPK_B = "                    tma2d(wring + st * WT, &tmw, kc, n0, &full[st]);\n"
assert all(_VGT_SRC.count(s) == 1 for s in (_VPK_H, _VPK_P, _VPK_A, _VPK_B))
_VPK_SRC = _VGT_SRC.replace(_VPK_H, (
    '__device__ __forceinline__ void bulk_load(void* dst, const void* src, u32 bytes, u64* bar) {\n'
    '    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n'
    '                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)) : "memory");\n'
    '}\n'
    '#define VPK_OFF(kt) (((u64)(rest / CS) * nkt + (kt)) * WT)\n'
    'extern "C" __global__ void __launch_bounds__(NT, 1)\n'
    'vpk(const __grid_constant__ TMap tmx, int M, int N, int K, float* __restrict__ outp, int xrows, const unsigned char* __restrict__ wpk)\n{'))
_VPK_SRC = _VPK_SRC.replace(_VPK_P, "")
_VPK_SRC = _VPK_SRC.replace(_VPK_A, "                bulk_load(wring + i * WT, wpk + VPK_OFF(kt0 + i), WT, &full[i]);\n")
_VPK_SRC = _VPK_SRC.replace(_VPK_B, "                    bulk_load(wring + st * WT, wpk + VPK_OFF(kt0 + i), WT, &full[st]);\n")
_VPK_KERNELS = {}
def _vpk_kernel(wr, cs, ns):
    key = (wr, cs, ns)
    k = _VPK_KERNELS.get(key)
    if k is None:
        src = _VPK_SRC.replace("{WGMMA}", _vg1_wgmma_src(wr))
        for name, val in zip(("TOKN", "NWG", "CS", "NS", "TRIG"), (wr, 2, cs, ns, 0)):
            src = src.replace("{" + name + "}", str(int(val)))
        mod = cupy.RawModule(code=src, options=("-std=c++17", "-arch=sm_90a"))
        k = mod.get_function("vpk")
        k.max_dynamic_shared_size_bytes = _vgt_smem(wr, ns)
        fn = k.kernel if isinstance(k, cupy.RawKernel) else k
        _VPK_KERNELS[key] = k = (k, int(fn.ptr))
    return k
def _vpk(x, wpk, m, n, k, cs, p):
    wr, ns = p
    kern = _vpk_kernel(wr, cs, ns)
    out = torch.empty((cs, m, n), dtype=torch.float32, device=x.device)
    xr = (m + 7) // 8 * 8
    tx, ax = _tmap_x(x.data_ptr(), k, m, k * 2, 64, xr)
    op, pk = ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(wpk.data_ptr())
    mm, nn, kk, xx = ctypes.c_int32(m), ctypes.c_int32(n), ctypes.c_int32(k), ctypes.c_int32(xr)
    params = (ctypes.c_void_p * 7)(ax, ctypes.addressof(mm), ctypes.addressof(nn), ctypes.addressof(kk), ctypes.addressof(op), ctypes.addressof(xx), ctypes.addressof(pk))
    _w1z_launch(kern, (n // wr) * cs, 2 * 128 + 32, _vgt_smem(wr, ns), params)
    del tx
    return out[0]
_VPK_PARENT_PR_FUSE = _pr_fuse
def _pr_fuse(x, state, tokens, nps, kk):
    ent = state.get("vpk")
    if ent is not None and 64 < tokens <= 128:
        wpk, p = ent
        n, k = state["pool_router"].shape
        if (x.dtype == torch.bfloat16 and x.is_contiguous() and tuple(x.shape) == (tokens, k) and x.data_ptr() % 16 == 0
                and k % (64 * nps) == 0 and k // 64 >= 2 * nps and _vgt_smem(*p) <= 227 * 1024):
            return _vpk(x, wpk, tokens, n, k, nps, p)
    return _VPK_PARENT_PR_FUSE(x, state, tokens, nps, kk)
_VPK_PARENT_PREPARE = prepare
def prepare(weights):
    state = _VPK_PARENT_PREPARE(weights)
    w = state.get("pool_router")
    p = next((p for lo, hi, p in PRF_PICKS if lo <= 128 <= hi), None)
    if (p is not None and isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_contiguous()
            and w.shape[0] % p[0] == 0 and w.shape[1] % 64 == 0):
        n, k = w.shape
        rows = p[0]
        t = w.view(n // rows, rows, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
        r = torch.arange(rows, device=w.device).view(1, 1, rows, 1, 1)
        c = torch.arange(8, device=w.device).view(1, 1, 1, 8, 1)
        idx = (c ^ (r & 7)).expand(n // rows, k // 64, rows, 8, 8)
        state["vpk"] = (torch.gather(t, 3, idx).contiguous().view(-1), p)
        kv = _vpk_kernel(p[0], PR_KSPLIT, p[1])[0]
        print(f"[vpk] wr {p[0]} ns {p[1]} regs {getattr(kv, 'num_regs', '?')} local {getattr(kv, 'local_size_bytes', '?')}", flush=True)
    return state

# C43 contingency: exact cc-mega NSH helper changes; no GPU or submission yet.
_NSH_A = 'asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");'
_NSH_B = 'asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");'
assert _WGS218_SOURCE.count(_NSH_A) == 1 and _WGS218_SOURCE.count(_NSH_B) == 1
_WGS218_SOURCE = _WGS218_SOURCE.replace(_NSH_A, '*a = v;').replace(_NSH_B, '*a = v;')

# cc-attn O tile selected by layer pairs8271/8274; existing dispatch and cuBLAS ranges retained.
OPD_CFG[256] = (128, 128, 64, 6, 8)



# cc-moe MFHW: MFH's evict-first weight loads at 2..8 tokens, with the activation and inter rows read by plain TMA
# loads (no hint), so no line this call touches is left evict-last (C43). Launcher<...>::occ is a template static (a GNU
# unique symbol, shared by every module in the process), so this build takes a namespace of its own.
_MFHW_AT = '    const bool l2h = (BT == 32 && vd_l2h != 0) || BT == 8;\n'
_MFHW_OLD = '          if (l2h) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);\n'
_MFHW_NEW = '          if (l2h && BT == 32) tma_load_h(&sm.x[slot][lane][0], xsrc + kq * SU * BK, SU * BK * 2, bar, pol_last);\n'
_MFHW_POL_OLD = '    if constexpr (BT == 32 || BT == 8) { pol_first = l2_evict_first(); pol_last = l2_evict_last(); }\n'
_MFHW_POL_NEW = ('    if constexpr (BT == 32 || BT == 8) { pol_first = l2_evict_first(); '
                 'if constexpr (BT == 32) pol_last = l2_evict_last(); }\n')
_MFHW_PARENT_B5_SOURCE = _cxl_b5_source


def _cxl_b5_source():
    src = _MFHW_PARENT_B5_SOURCE()
    assert src.count(_MFHW_AT) == 1 and src.count(_MFHW_POL_OLD) == 1, "mfhw anchors"
    i = src.index(_MFHW_OLD, src.index(_MFHW_AT))
    src = src[:i] + _MFHW_NEW + src[i + len(_MFHW_OLD):]
    src = src.replace(_MFHW_POL_OLD, _MFHW_POL_NEW)
    return src.replace('cxlb5small', 'cxlb5smallw')


def _cxl_b5_build():
    return load_inline(
        name='cx_layer_small_b5_v1_mfhw', cpp_sources=MOE_CPP_SRC,
        cuda_sources=_cxl_b5_source(),
        functions=['init_all', 'forward', 'route', 'experts', 'experts_pnf'],
        extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)

# ---- cc-mega C3: on clean C2, three small exact steps, each with its owner's guards: T328 (cx-moe, cx-layer T331 source review, the
# route prologue's register pass, near-tie -.13/-.39/-1.08/-1.05 us at v16s/v16f/v32s/v32f #8103), RPK (cc-moe, router weights in CTA order at
# 2..8 tokens) and VG1P (cc-mega, qkv W packed per stage at 65..128 tokens, as VPK). Same values, same math, same precision. ----
# ==== cc-moe RPK: the 2..8-token FP32 router GEMV reads its weights in CTA order (exact) ===========================
# Beside the 8-token pooler, RTW's router_gemv_f32 streams the 8.4 MB FP32 router at ~0.5 TB/s: each warp reads four
# 1 KB pieces of rows 32 KB apart. prepare() keeps a copy of the router as [K slice][16-row group][row][half][128],
# the order the CTAs read it, so each 128-thread CTA streams one contiguous 16 KB block and CTAs in launch order
# (blockIdx.x fastest) read consecutive blocks. Each warp still owns the same 4 rows x 256-wide K slice with the same
# per-lane float4s, FMA order and ws slot, so every partial is bit-identical to RTW's. In-process vs two P174 copies
# (#8101, #8110; 3 placements x 60 reps): v1s -0.28 / -1.51 us, v1f -1.14 / -0.59 us; the router ends ~2 us earlier.
RPK_ON = 1
_RPK_LD = ("        wv[r][0] = ld_stream4(w + (size_t)(row0 + r) * KDIM + k0);\n"
           "        wv[r][1] = ld_stream4(w + (size_t)(row0 + r) * KDIM + k0 + 128);\n")
_RPK_LD_NEW = ("        const size_t rpk = (((size_t)blockIdx.y * gridDim.x + blockIdx.x) * (blockDim.x / 8) + warp * 4 + r) * 256"
               " + 4 * lane;\n"
               "        wv[r][0] = ld_stream4(w + rpk);\n"
               "        wv[r][1] = ld_stream4(w + rpk + 128);\n")
_RPK_ROW = "const int row0 = blockIdx.x * 32 + warp * 4;"
assert _ROUTER_SRC.count(_RPK_LD) == 1 and _ROUTER_SRC.count(_RPK_ROW) == 1
_RPK_KERNELS = {}


def _rpk_kernel(tt):
  k = _RPK_KERNELS.get(tt)
  if k is None:
    src = _ROUTER_SRC.replace("{TT}", str(tt)).replace("{PREW}", str(ROUTER_PREW)).replace("{FUSE}", "0")
    src = src.replace(_RPK_ROW, "const int row0 = blockIdx.x * ((int)blockDim.x / 8) + warp * 4;").replace(_RPK_LD, _RPK_LD_NEW)
    if not ROUTER_PREW:
      src = _pdl_src(src)
    k = _RPK_KERNELS[tt] = _PDLKernel(cupy.RawKernel(src, "router_gemv_f32", options=("--std=c++17",)))
    k.compile()
  return k


def _rpk_pack(router):
  rpc = RTW_NT // 8
  return router.view(N_EXPERTS // rpc, rpc, HIDDEN // 256, 2, 128).permute(2, 0, 1, 3, 4).contiguous()


_RPK_PARENT_GEMV = _router_gemv_cuda


def _router_gemv_cuda(x, tokens, state, ws):
  w = state.get("router_rpk")
  if not RPK_ON or w is None or RTW_NT == 256 or not 2 <= tokens <= ROUTER_FP32_MAX_TOKENS:
    return _RPK_PARENT_GEMV(x, tokens, state, ws)
  tt = 2 if tokens == 2 else 4 if tokens <= 4 else 8
  with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
    _rpk_kernel(tt)((N_EXPERTS // (RTW_NT // 8), HIDDEN // 256), (RTW_NT,),
                    (np.uint64(x.data_ptr()), np.uint64(w.data_ptr()), np.uint64(ws.data_ptr()), np.int32(tokens)))


_RPK_PARENT_PREPARE = prepare


def prepare(weights):
  state = _RPK_PARENT_PREPARE(weights)
  if RPK_ON and RTW_NT != 256:
    state["router_rpk"] = _rpk_pack(state["router"])
    for tt in (2, 4, 8):
      _rpk_kernel(tt)
  return state

# ---- VG1P (cc-mega): the qkv GEMM at 65..128 tokens reads W from a copy packed per stage in prepare(), like VPK. ----
_VG1P_SIG = "vg1(const __grid_constant__ TMap tmw, const __grid_constant__ TMap tmx, void* __restrict__ dst,"
_VG1P_B = "                tma2d(wring + st * WT, &tmw, kc, row0, &full[st]);\n"
_VG1P_P = '        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmw) : "memory");\n'
_VG1P_E = 'extern "C" __global__ void __cluster_dims__(CS, 1, 1) __launch_bounds__(NT, 1)\n'
assert all(_VG1_SRC.count(s) == 1 for s in (_VG1P_SIG, _VG1P_B, _VG1P_P, _VG1P_E))
_VG1P_BULK = ('__device__ __forceinline__ void bulk_load(void* dst, const void* src, u32 bytes, u64* bar) {\n'
              '    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n'
              '                 :: "r"(sm32(dst)), "l"(src), "r"(bytes), "r"(sm32(bar)) : "memory");\n'
              '}\n')
_VG1P_SRC = _VG1_SRC.replace(_VG1P_E, _VG1P_BULK + _VG1P_E).replace(_VG1P_SIG, _VG1P_SIG.replace("vg1(", "vg1p(const unsigned char* __restrict__ wpk, "))
_VG1P_SRC = _VG1P_SRC.replace(_VG1P_P, "").replace(_VG1P_B, "                bulk_load(wring + st * WT, wpk + ((u64)(rest / CS) * nkt + kt0 + i) * WT, WT, &full[st]);\n")
_VG1P_KERNELS = {}
def _vg1p_kernel(tokn, nwg, cs, ns, trig):
    key = (tokn, nwg, cs, ns, trig)
    k = _VG1P_KERNELS.get(key)
    if k is None:
        src = _VG1P_SRC.replace("{WGMMA}", _vg1_wgmma_src(tokn))
        for name, val in zip(("TOKN", "NWG", "CS", "NS", "TRIG"), key):
            src = src.replace("{" + name + "}", str(int(val)))
        mod = cupy.RawModule(code=src, options=("-std=c++17", "-arch=sm_90a"))
        k = mod.get_function("vg1p")
        k.max_dynamic_shared_size_bytes = _vg1_smem(tokn, ns, nwg)
        fn = k.kernel if isinstance(k, cupy.RawKernel) else k
        _VG1P_KERNELS[key] = k = (k, int(fn.ptr))
    return k
_VG1P_PARENT_VG1 = _vg1
def _vg1(x, w, name, m, n, k):
    p = next((p for lo, hi, p in VG1.get(name, ()) if lo <= m <= hi), None)
    wpk = getattr(w, "_vg1p_pack", None) if name == "qkv_gate" else None  # kept on the state's own weight tensor (C7)
    if (wpk is None or p is None or p["nwg"] != 1 or not _vg1_ok(p, m, n, k) or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16
            or not x.is_contiguous() or not w.is_contiguous() or tuple(x.shape) != (m, k) or tuple(w.shape) != (n, k) or x.data_ptr() % 16):
        return _VG1P_PARENT_VG1(x, w, name, m, n, k)
    nwg, cs, ns, trig = p["nwg"], p["cs"], p["ns"], p["trig"]
    tokn = (m + VG1_R - 1) // VG1_R * VG1_R
    kern = _vg1p_kernel(tokn, nwg, cs, ns, trig)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    ws = torch.empty(cs * tokn * n, dtype=torch.float32, device=x.device)
    tw, aw = _tmap_x(w.data_ptr(), k, n, k * 2, 64, 64 * nwg)
    tx, ax = _tmap_x(x.data_ptr(), k, m, k * 2, 64, tokn)
    pk, wsp, op = ctypes.c_uint64(wpk.data_ptr()), ctypes.c_uint64(ws.data_ptr()), ctypes.c_uint64(out.data_ptr())
    mm, nn, kk = ctypes.c_int32(m), ctypes.c_int32(n), ctypes.c_int32(k)
    params = (ctypes.c_void_p * 8)(ctypes.addressof(pk), aw, ax, ctypes.addressof(wsp), ctypes.addressof(mm), ctypes.addressof(nn), ctypes.addressof(kk), ctypes.addressof(op))
    rc = _LIBCUDA.cuLaunchKernel(ctypes.c_void_p(kern[1]), (n // (64 * nwg)) * cs, 1, 1, nwg * 128 + 32, 1, 1, _vg1_smem(tokn, ns, nwg), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), params, None)
    if rc != 0:
        raise RuntimeError(f"vg1p cuLaunchKernel failed: {rc}")
    del tw, tx
    return out
_VG1P_PARENT_PREPARE = prepare
def prepare(weights):
    state = _VG1P_PARENT_PREPARE(weights)
    w = state["dense"].get("qkv_gate")
    rows = 64
    if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_contiguous() and w.shape[0] % rows == 0 and w.shape[1] % 64 == 0:
        n, k = w.shape
        t = w.view(n // rows, rows, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
        r = torch.arange(rows, device=w.device).view(1, 1, rows, 1, 1)
        c = torch.arange(8, device=w.device).view(1, 1, 1, 8, 1)
        idx = (c ^ (r & 7)).expand(n // rows, k // 64, rows, 8, 8)
        w._vg1p_pack = torch.gather(t, 3, idx).contiguous().view(-1)
    return state
