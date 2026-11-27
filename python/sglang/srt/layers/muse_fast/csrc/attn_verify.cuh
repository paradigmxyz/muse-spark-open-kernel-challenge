




typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define DEV __device__ __forceinline__
#define INF __int_as_float(0x7f800000)
#define L 8
#define G 8
#define D 64
#define QKVW 2304
#define BN 64
#define KH 4096
#define VH (BN * 64 + 64)
#define VTB (72 * 64)
#ifndef NEWW
#define NEWW 1
#endif
#ifndef PG
#define PG 0
#endif
#ifndef TEAMS
#define TEAMS 0
#endif
#ifndef NEWWL
#define NEWWL NEWW
#endif
static_assert(PG >= 0 && PG <= 6, "pages divide the 64-token tile: a row keeps its page offset in every tile");

struct Params {
    const u16* qkv;
    const int* csl;
    const long long* wloc;
    const long long* pos;
    const int* pt;
    unsigned char* kc;
    unsigned char* vc;
    const float* cs;
    float* po;
    float* plse;
    u16* out;
    long long pts;
};

DEV u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

DEV int ldr(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEV long long ldr64(const long long* p) {
    long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p)); return v;
}
DEV int prefix(const Params& P, int b) { return max(ldr(P.csl + b) - L, 0); }

DEV int pt_slot(int e, int tok) { return PG ? (int)(((u32)e << PG) | (tok & ((1 << PG) - 1))) : e; }
DEV int win_lo(int seq) { return WIN > 0 ? max(seq - WIN + 1, 0) : 0; }
DEV void cp_async16(u32 dst, const void* src, bool pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(pred ? 16 : 0));
}
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;"); }
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void wg_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id)); }
DEV void mbar_init(u64* b, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
DEV void mbar_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEV void mbar_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV void mbar_wait(u64* b, u32 par) {
    asm volatile("{\n.reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(par) : "memory");
}
DEV void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(b)) : "memory");
}
DEV void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;"); }
DEV void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 104;"); }


DEV float bf(u32 x) { return __uint_as_float(x << 16); }
DEV float bfr(float x) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x)); return __uint_as_float((u32)r << 16); }
DEV u16 e4x2(float lo, float hi) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DEV u32 e4x4(float a, float b, float c, float d) { return (u32)e4x2(a, b) | ((u32)e4x2(c, d) << 16); }
DEV u32 e4h2(u32 x) { u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((u16)x)); return r; }
DEV u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float h2sum(u32 x) {
    float a, b;
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.f32.f16 %0, l;\ncvt.f32.f16 %1, h;\n}" : "=f"(a), "=f"(b) : "r"(x));
    return a + b;
}
DEV u32 f2h2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
DEV float shx(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }


DEV u64 desc_enc(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
DEV u64 desc_sw128(u32 a) { return desc_enc(a) | (desc_enc(16) << 16) | (desc_enc(1024) << 32) | (1ull << 62); }
DEV u64 desc_sw64(u32 a) { return desc_enc(a) | (desc_enc(16) << 16) | (desc_enc(512) << 32) | (2ull << 62); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
#define F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define F16(i) F4(i), F4(i + 4), F4(i + 8), F4(i + 12)
#define RA "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3])
#define WGP "{\n.reg .pred p;\nsetp.ne.b32 p, %"
#define WGI "\nwgmma.mma_async.sync.aligned."
#define D8 "{%0,%1,%2,%3,%4,%5,%6,%7"
#define D16 D8 ",%8,%9,%10,%11,%12,%13,%14,%15"
#define D32 D16 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"

DEV void wg_qk32(float (&d)[16], const u32 (&a)[4], u64 b, int sc) {
    asm volatile(WGP "21, 0;" WGI "m64n32k32.f32.e4m3.e4m3 " D16 "}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}"
                 : F16(0) : RA, "l"(b), "r"(sc));
}

DEV void wg_qk64(float (&d)[32], u64 a, u64 b, int sc) {
    asm volatile(WGP "34, 0;" WGI "m64n64k32.f32.e4m3.e4m3 " D32 "}, %32, %33, p, 1, 1;\n}"
                 : F16(0), F16(16) : "l"(a), "l"(b), "r"(sc));
}
DEV void wg_qk16(float (&d)[8], u64 a, u64 b, int sc) {
    asm volatile(WGP "10, 0;" WGI "m64n16k32.f32.e4m3.e4m3 " D8 "}, %8, %9, p, 1, 1;\n}"
                 : F4(0), F4(4) : "l"(a), "l"(b), "r"(sc));
}

template <int N> DEV void wg_pv16(float (&d)[N], const u32 (&a)[4], u64 b) {
    asm volatile(WGP "37, 0;" WGI "m64n64k16.f32.f16.f16 " D32 "}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}"
                 : F16(0), F16(16) : RA, "l"(b), "n"(1));
}

DEV void wg_pv72(float (&d)[36], const u32 (&a)[4], u64 b) {
    asm volatile(WGP "41, 0;" WGI "m64n72k32.f32.e4m3.e4m3 " D32 ",%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}"
                 : F16(0), F16(16), F4(32) : RA, "l"(b), "n"(1));
}


DEV float sq2(float a, float b) { return __fmaf_rn(a, a, __fmul_rn(b, b)); }
DEV float sq4(const float* x) { return __fadd_rn(sq2(x[0], x[1]), sq2(x[2], x[3])); }
DEV float rstd(float s) {
    float v, r;
    asm("div.full.f32 %0, %1, 0f42800000;" : "=f"(v) : "f"(s));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__fadd_rn(v, 1e-5f)));
    return r;
}


DEV float qsum(const float* x) {
#if TRV
    float s = __fadd_rn(__fadd_rn(sq4(x), sq4(x + 8)), __fadd_rn(sq4(x + 4), sq4(x + 12)));
    s = __fadd_rn(s, shx(s, 2));
    return __fadd_rn(s, shx(s, 1));
#else
    float a = __fadd_rn(__fadd_rn(sq2(x[0], x[1]), sq2(x[8], x[9])), __fadd_rn(sq2(x[4], x[5]), sq2(x[12], x[13])));
    float b = __fadd_rn(__fadd_rn(sq2(x[2], x[3]), sq2(x[10], x[11])), __fadd_rn(sq2(x[6], x[7]), sq2(x[14], x[15])));
    a = __fadd_rn(a, shx(a, 2)); b = __fadd_rn(b, shx(b, 2));
    a = __fadd_rn(a, shx(a, 1)); b = __fadd_rn(b, shx(b, 1));
    return __fadd_rn(a, b);
#endif
}

DEV float ksum(const float* x) {
#if TRV
    float a = sq4(x), b = sq4(x + 4);
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) { a = __fadd_rn(a, shx(a, m)); b = __fadd_rn(b, shx(b, m)); }
    return __fadd_rn(a, b);
#else
    float c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        c[j] = sq2(x[2 * j], x[2 * j + 1]);
#pragma unroll
        for (int m = 4; m > 0; m >>= 1) c[j] = __fadd_rn(c[j], shx(c[j], m));
    }
    return __fadd_rn(__fadd_rn(c[0], c[2]), __fadd_rn(c[1], c[3]));
#endif
}

DEV void nrm4(float* x, float rs, int d, const float* c) {
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
        const float a = bfr(__fmul_rn(rs, x[e])), ap = bfr(__fmul_rn(rs, x[e + 1]));
#if ROPE
        const float cs = c[(d + e) >> 1], sn = c[32 + ((d + e) >> 1)];
        x[e] = bfr(__fmaf_rn(a, cs, -__fmul_rn(ap, sn)));
        x[e + 1] = bfr(__fmaf_rn(ap, cs, __fmul_rn(a, sn)));
#else
        x[e] = a; x[e + 1] = ap;
#endif
    }
}
DEV const float* rope_row(const Params& P, int t) {
#if ROPE
    return P.cs + (size_t)ldr64(P.pos + t) * D;
#else
    return nullptr;
#endif
}
DEV void unpack8(uint4 w, float* x) {
    const u32 v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) { x[2 * e] = bf(v[e] & 0xffff); x[2 * e + 1] = bf(v[e] >> 16); }
}


DEV void q_frag(const Params& P, int b, int kvh, int r0, u32 (&qa)[2][4]) {
    const int cq = (threadIdx.x & 3) * 4;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = r0 + 8 * rr, t = b * L + r / G;
        const u16* src = P.qkv + (size_t)t * QKVW + (kvh * G + r % G) * D + cq;
        float x[16];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint2 w = *reinterpret_cast<const uint2*>(src + 16 * m);
            x[4 * m] = bf(w.x & 0xffff); x[4 * m + 1] = bf(w.x >> 16); x[4 * m + 2] = bf(w.y & 0xffff); x[4 * m + 3] = bf(w.y >> 16);
        }
        const float rs = rstd(qsum(x));
        const float* c = rope_row(P, t);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            nrm4(x + 4 * m, rs, 16 * m + cq, c);
            qa[m >> 1][(m & 1) * 2 + rr] = e4x4(x[4 * m], x[4 * m + 1], x[4 * m + 2], x[4 * m + 3]);
        }
    }
}
DEV u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
DEV u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

DEV void q_store(u32 qs, const u32 (&qa)[2][4], int r0) {
    const int cq = (threadIdx.x & 3) * 4;
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int kb = 16 * m + cq;
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(qs + ksw_off(r0 + 8 * rr, kb >> 4) + (kb & 15)), "r"(qa[m >> 1][(m & 1) * 2 + rr]) : "memory");
        }
}



template <int NZ, bool VRAW> DEV void new_kv(const Params& P, int b, int kvh, int t, unsigned char* kn, unsigned char* vn) {
    if (t < 8 * L) {
        const int i = t >> 3, d0 = (t & 7) * 8, tk = b * L + i;
        const u16* src = P.qkv + (size_t)tk * QKVW + 1024 + kvh * D + d0;
        float kx[8], vx[8];
        unpack8(*reinterpret_cast<const uint4*>(src), kx);
        unpack8(*reinterpret_cast<const uint4*>(src + 128), vx);
        const float rs = rstd(ksum(kx));
        const float* c = rope_row(P, tk);
        nrm4(kx, rs, d0, c);
        nrm4(kx + 4, rs, d0 + 4, c);
        const uint2 k8 = make_uint2(e4x4(kx[0], kx[1], kx[2], kx[3]), e4x4(kx[4], kx[5], kx[6], kx[7]));
        const uint2 v8 = make_uint2(e4x4(vx[0], vx[1], vx[2], vx[3]), e4x4(vx[4], vx[5], vx[6], vx[7]));
        const long long row = ldr64(P.wloc + tk);
        *reinterpret_cast<uint2*>(P.kc + row * 128 + kvh * D + d0) = k8;
        *reinterpret_cast<uint2*>(P.vc + row * 128 + kvh * D + d0) = v8;
        *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = k8;
        if (VRAW) *reinterpret_cast<uint2*>(vn + i * 64 + d0) = v8;
        else *reinterpret_cast<uint4*>(vn + v16_off(i, d0 >> 3)) = make_uint4(e4h2(v8.x), e4h2(v8.x >> 16), e4h2(v8.y), e4h2(v8.y >> 16));
    }
    for (int idx = t; idx < (NZ - L) * 8; idx += 128) {
        const int i = L + idx / 8, d0 = (idx % 8) * 8;
        *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
        if (VRAW) *reinterpret_cast<uint2*>(vn + i * 64 + d0) = make_uint2(0, 0);
        else *reinterpret_cast<uint4*>(vn + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
    }
}


struct Soft { float m[2]; float l[2]; };
DEV void row_max(const float (&s)[32], float& mx0, float& mx1) {
    mx0 = mx1 = -INF;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, shx(mx0, 1)); mx0 = fmaxf(mx0, shx(mx0, 2));
    mx1 = fmaxf(mx1, shx(mx1, 1)); mx1 = fmaxf(mx1, shx(mx1, 2));
}
template <int N> DEV void scale_o(float (&o)[N], float a0, float a1) {
#pragma unroll
    for (int j = 0; j < N / 4; ++j) { o[j * 4] *= a0; o[j * 4 + 1] *= a0; o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1; }
}

template <int N> DEV void softmax_tile(float (&s)[32], Soft& st, float (&o)[N], float f, u32 (&pa)[4][4], float psh) {
    float mx0, mx1;
    row_max(s, mx0, mx1);
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = mn0 == -INF ? 0.f : mn0, mu1 = mn1 == -INF ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= psh; mu1 -= psh;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        pa[j >> 1][(j & 1) * 2] = f2h2(ex2(fmaf(s[j * 4], f, -mu0)), ex2(fmaf(s[j * 4 + 1], f, -mu0)));
        pa[j >> 1][(j & 1) * 2 + 1] = f2h2(ex2(fmaf(s[j * 4 + 2], f, -mu1)), ex2(fmaf(s[j * 4 + 3], f, -mu1)));
    }
    const u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    const u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + h2sum(h0);
    st.l[1] = st.l[1] * a1 + h2sum(h1);
    if (!__all_sync(0xffffffffu, (a0 == 1.f) & (a1 == 1.f))) scale_o(o, a0, a1);
}


DEV void softexp8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p)[2][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    if (!__all_sync(0xffffffffu, (mn0 == st.m[0]) & (mn1 == st.m[1]))) {
        const float a0 = ex2(st.m[0] - mn0), a1 = ex2(st.m[1] - mn1);
        scale_o(o, a0, a1);
        st.l[0] *= a0; st.l[1] *= a1;
        st.m[0] = mn0; st.m[1] = mn1;
    }
    const float mu0 = (st.m[0] == -INF ? 0.f : st.m[0]) - 8.f, mu1 = (st.m[1] == -INF ? 0.f : st.m[1]) - 8.f;
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            const float m = (r & 1) ? mu1 : mu0;
            p[k][r] = e4x4(ex2(fmaf(s[j * 4 + e], f, -m)), ex2(fmaf(s[j * 4 + e + 1], f, -m)),
                           ex2(fmaf(s[j * 4 + 4 + e], f, -m)), ex2(fmaf(s[j * 4 + 5 + e], f, -m)));
        }
}

DEV void tile_mask(float (&s)[32], int tb, int sw, int end, int seq, int j0, int j1) {
    const int cc = (threadIdx.x & 3) * 2, w0 = seq + j0 - WIN + 1, w1 = seq + j1 - WIN + 1;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int tok = tb + ((8 * j + cc + e) ^ sw);
            if (tok >= end || (WIN > 0 && tok < w0)) s[j * 4 + e] = -INF;
            if (tok >= end || (WIN > 0 && tok < w1)) s[j * 4 + 2 + e] = -INF;
        }
}

DEV void new_mask(const float (&s16)[8], float (&s)[32], int j0, int j1) {
    const int cc = (threadIdx.x & 3) * 2;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 8 * j + cc + e;
            s[j * 4 + e] = (j < 2 && col <= j0) ? s16[(j & 1) * 4 + e] : -INF;
            s[j * 4 + 2 + e] = (j < 2 && col <= j1) ? s16[(j & 1) * 4 + 2 + e] : -INF;
        }
}
DEV void ldsm_x4_t(u32 (&r)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
DEV void stsm_x4(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

DEV void vconv(u32 src, u32 dst, u32 rs2, u32 selA) {
    const u32 selB = selA ^ 0x1111u;
    u32 x[4], y[4];
    ldsm_x4_t(x, src);
    ldsm_x4_t(y, src + rs2);
    stsm_x4(dst, prmt(x[0], x[1], selA), prmt(x[0], x[1], selB), prmt(x[2], x[3], selA), prmt(x[2], x[3], selB));
    stsm_x4(dst ^ 32, prmt(y[0], y[1], selA), prmt(y[0], y[1], selB), prmt(y[2], y[3], selA), prmt(y[2], y[3], selB));
}

DEV u32 vt_dst_off(int warp, int lane) {
    const int lm = lane >> 3, lr = lane & 7, vd = 16 * warp + 2 * lr + ((lm & 1) ? (lr < 4) : (lr >= 4));
    return vd * 64 + (((lm >> 1) ^ ((vd >> 1) & 3)) << 4);
}
DEV u32 vt_sel(int lane) { return (lane >> 2) < 4 ? 0x6420u : 0x7531u; }
DEV void vt_ones(unsigned char* vt, int t) {
    if (t < 32) *reinterpret_cast<uint4*>(vt + 64 * 64 + t * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
}


DEV void store_part(const Params& P, size_t slot, int r0, const float (&o)[36], const Soft& st, float l0, float l1) {
    const int cc = (threadIdx.x & 3) * 2;
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    float* p0 = P.po + (slot * 64 + r0) * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<float2*>(p0 + 8 * j + cc) = make_float2(o[j * 4] * i0, o[j * 4 + 1] * i0);
        *reinterpret_cast<float2*>(p0 + 8 * D + 8 * j + cc) = make_float2(o[j * 4 + 2] * i1, o[j * 4 + 3] * i1);
    }
    if ((threadIdx.x & 3) == 0) {
        P.plse[slot * 64 + r0] = st.m[0] + (__log2f(l0 > 0.f ? l0 : 1.f) - 8.f);
        P.plse[slot * 64 + r0 + 8] = st.m[1] + (__log2f(l1 > 0.f ? l1 : 1.f) - 8.f);
    }
}



DEV int unit_scan(const Params& P, int& ex, int& nl) {
    const int lane = threadIdx.x & 31;
    nl = 0;
#if TEAMS
    const int s = lane < B ? prefix(P, lane) : 0, nw = __reduce_max_sync(0xffffffffu, s) >= 32768 ? NEWWL : NEWW;
    if (lane < B) nl = ((s - (win_lo(s) & ~63) + 63) & ~63) + nw;
#else
    if (lane < B) { const int s = prefix(P, lane); nl = s - win_lo(s) + NEWW; }
#endif
    int x = nl;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    ex = x - nl;
    return __shfl_sync(0xffffffffu, x, 31);
}
DEV void unit_at(int g, int ex, int nl, int& u, int& us) {
    const unsigned m = __ballot_sync(0xffffffffu, nl > 0 && g >= ex && g < ex + nl);
    u = m ? __ffs(m) - 1 : B;
    us = __shfl_sync(0xffffffffu, ex, m ? u : 0);
}



extern "C" __global__ void __launch_bounds__(128) vmerge(Params P) {
    __shared__ float4 red[8][16];
    __shared__ float smx[8], sden[8];
    const int k = threadIdx.x, grp = k >> 4, sg = grp % SGN, row = blockIdx.x * (8 / SGN) + grp / SGN;
    const int t = row >> 4, h = row & 15, b = t >> 3, dq = (k & 15) * 4;
    int sb, nsl, mp = 128, rin = (h >> 3) * 64 + (t & 7) * 8 + (h & 7);
#if MODE == 2
    int ex, nl;
    const int tot = unit_scan(P, ex, nl), us = __shfl_sync(0xffffffffu, ex, b), n = __shfl_sync(0xffffffffu, nl, b);
#if TEAMS
    const int per = TEAMS * (((tot + NCTA - 1) / NCTA + 63) & ~63), first = us / per;
#else
    const int per = (tot + NCTA - 1) / NCTA, first = us / per;
#endif
    sb = b + first; nsl = (us + n - 1) / per - first + 1;
#else
    const int seq = prefix(P, b), n = seq - win_lo(seq), per = max((n + S - 1) / S, 1);
#if MODE == 0
    sb = t * (S + 1); nsl = (n + per - 1) / per + 1; mp = 16; rin = h;
#else
    sb = b * S; nsl = max((n + per - 1) / per, 1);
#endif
#endif
    uint2 gw = make_uint2(0, 0);
    if (sg == 0) gw = *reinterpret_cast<const uint2*>(P.qkv + (size_t)t * QKVW + 1280 + h * D + dq);
    pdl_wait();
    pdl_trigger();
    const float* lse = P.plse + (size_t)sb * mp + rin;
    const float* po = P.po + ((size_t)sb * mp + rin) * D + dq;
    float m = -INF, den = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s0 = sg; s0 < nsl; s0 += SGN * MU) {
        float l[MU];
        float4 x[MU];
#pragma unroll
        for (int i = 0; i < MU; ++i) {
            const int s = s0 + SGN * i;
            l[i] = s < nsl ? lse[(size_t)s * mp] : -INF;
            x[i] = s < nsl ? *reinterpret_cast<const float4*>(po + (size_t)s * mp * D) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        float mn = m;
#pragma unroll
        for (int i = 0; i < MU; ++i) mn = fmaxf(mn, l[i]);
        const float c = m == -INF ? 0.f : ex2(m - mn);
        a.x *= c; a.y *= c; a.z *= c; a.w *= c; den *= c;
#pragma unroll
        for (int i = 0; i < MU; ++i) {
            const float w = l[i] == -INF ? 0.f : ex2(l[i] - mn);
            a.x += w * x[i].x; a.y += w * x[i].y; a.z += w * x[i].z; a.w += w * x[i].w;
            den += w;
        }
        m = mn;
    }
    red[grp][k & 15] = a;
    if ((k & 15) == 0) { sden[grp] = den; smx[grp] = m; }
    __syncthreads();
    if (sg != 0) return;
    float mx = smx[grp];
#pragma unroll
    for (int i = 1; i < SGN; ++i) mx = fmaxf(mx, smx[grp + i]);
    a = make_float4(0.f, 0.f, 0.f, 0.f);
    den = 0.f;
#pragma unroll
    for (int i = 0; i < SGN; ++i) {
        const float4 x = red[grp + i][k & 15];
        const float c = smx[grp + i] == -INF ? 0.f : ex2(smx[grp + i] - mx);
        a.x += c * x.x; a.y += c * x.y; a.z += c * x.z; a.w += c * x.w;
        den += c * sden[grp + i];
    }
    const float inv = den > 0.f ? 1.f / den : 0.f;
    float y[4] = {bfr(a.x * inv), bfr(a.y * inv), bfr(a.z * inv), bfr(a.w * inv)};
    float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(SGN == 1 ? 0xffffffffu : 0xffffu, ss, o);
    const float rs = rsqrtf(ss / D + 1e-5f);
    const float g4[4] = {bf(gw.x & 0xffff), bf(gw.x >> 16), bf(gw.y & 0xffff), bf(gw.y >> 16)};
    u16 r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = y[i] * rs * __fdividef(1.f, 1.f + __expf(-g4[i]));
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r[i]) : "f"(v));
    }
    *reinterpret_cast<uint2*>(P.out + (size_t)t * 1024 + h * D + dq) = make_uint2(r[0] | ((u32)r[1] << 16), r[2] | ((u32)r[3] << 16));
}
