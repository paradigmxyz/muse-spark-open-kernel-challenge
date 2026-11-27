



struct SegE { int k0; int u; int start; int end; };
struct CSmem {
    u64 full[2];
    u64 empty[2];
    u64 ptfull[4];
    int nseg, ntot;
    alignas(16) SegE seg[B + 1];
    alignas(16) int ptb[4][2 * BN];
    alignas(1024) unsigned char k[4][2 * KH];
    alignas(1024) unsigned char v[4][2 * KH];
    alignas(1024) unsigned char q[2][64 * 64];
    alignas(1024) unsigned char vt[2][2][VTB];
};
DEV void pp_sync(int wg) { asm volatile("bar.sync %0, 256;" :: "r"(4 + wg) : "memory"); }
DEV void pp_arrive(int wg) { asm volatile("bar.arrive %0, 256;" :: "r"(5 - wg) : "memory"); }
DEV u32 opq(u32 x) { asm volatile("mov.b32 %0, %0;" : "+r"(x)); return x; }

extern "C" __global__ void __launch_bounds__(256, 2) wide_c2(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    static_assert(sizeof(CSmem) + 1024 <= SMEM, "smem");
    CSmem& sm = *reinterpret_cast<CSmem*>(smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023));
    const int tid = threadIdx.x, c = blockIdx.x;
    int ex, nl, u0, us0;
    const int total = unit_scan(P, ex, nl), per = (total + NCTA - 1) / NCTA, g0 = c * per, g1 = min(g0 + per, total);
    if (g0 >= g1) return;
    unit_at(g0, ex, nl, u0, us0);
    if (tid == 0) {
        for (int i = 0; i < 2; ++i) { mbar_init(&sm.full[i], 128); mbar_init(&sm.empty[i], 256); }
        for (int i = 0; i < 4; ++i) mbar_init(&sm.ptfull[i], 128);
        mbar_fence();
        int k = 0, ns = 0, u = u0, ustart = us0;
        for (int g = g0; g < g1; ++u, ++ns) {
            const int seq = prefix(P, u), lo = win_lo(seq), n = seq - lo + NEWW, seg_end = min(g1, ustart + n);
            const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);
            const int nt = end > start ? (end - start + BN - 1) / BN : 0;
            sm.seg[ns].k0 = k;
            sm.seg[ns].u = u | (seg_end == ustart + n ? (int)0x80000000 : 0);
            sm.seg[ns].start = start;
            sm.seg[ns].end = end;
            k += (nt + 1) & ~1;
            g = seg_end;
            ustart += n;
        }
        sm.seg[ns].k0 = k;
        sm.nseg = ns;
        sm.ntot = k;
    }
    __syncthreads();
    const int nseg = sm.nseg, NP = sm.ntot >> 1;
    const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), t = tid & 127, lr = t >> 3, lch = t & 7;
    int lhint = 0, phint = 0;
    const u32 ldst = lr * 128 + ((lch ^ (lr & 7)) << 4);
    auto stage_pair = [&](int q) {
        while (sm.seg[phint + 1].k0 <= 2 * q) ++phint;
        const int tok = sm.seg[phint].start + (2 * q - sm.seg[phint].k0) * BN + t;
        if (tok < sm.seg[phint].end) {
            const int* src = P.pt + (sm.seg[phint].u & 0x7fffffff) * P.pts + (tok >> PG);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(smem_u32(&sm.ptb[q & 3][t])), "l"(src));
            cp_arrive_noinc(&sm.ptfull[q & 3]);
        } else {
            sm.ptb[q & 3][t] = -1;
            mbar_arrive(&sm.ptfull[q & 3]);
        }
    };
    auto issue = [&](int q) {
        mbar_wait(&sm.ptfull[q & 3], (q >> 2) & 1);
        const int stg = q & 1;
        if (q >= 2) mbar_wait(&sm.empty[stg], ((q >> 1) - 1) & 1);
        const int* pb = sm.ptb[q & 3] + lr;
        const u32 kdst = smem_u32(sm.k[2 * stg]) + ldst, vdst = smem_u32(sm.v[2 * stg]) + ldst;
#if PG
        while (sm.seg[lhint + 1].k0 <= 2 * q) ++lhint;
        const int tb = sm.seg[lhint].start + lr;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const u32 rows[2] = {(u32)pb[16 * rr], (u32)pb[64 + 16 * rr]};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const size_t off = (size_t)(u32)pt_slot(rows[h], tb + 16 * rr) * 128 + lch * 16;
                cp_async16(kdst + 8192 * h + 2048 * rr, P.kc + off, rows[h] != 0xffffffffu);
                cp_async16(vdst + 8192 * h + 2048 * rr, P.vc + off, rows[h] != 0xffffffffu);
            }
        }
#else
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            u32 rows[4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) rows[rr] = (u32)pb[64 * h + 16 * rr];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const size_t off = (size_t)rows[rr] * 128 + lch * 16;
                cp_async16(kdst + 8192 * h + 2048 * rr, P.kc + off, rows[rr] != 0xffffffffu);
                cp_async16(vdst + 8192 * h + 2048 * rr, P.vc + off, rows[rr] != 0xffffffffu);
            }
        }
#endif
        cp_arrive_noinc(&sm.full[stg]);
    };
    if (wg == 0) {
        for (int q = 0; q < min(4, NP); ++q) stage_pair(q);
    } else {
        for (int q = 0; q < min(2, NP); ++q) issue(q);
    }
    if (wg == 1) pp_arrive(1);
    const int warp = t >> 5, lane = t & 31;
    const float f = QSC;
    const int r0 = warp * 16 + (lane >> 2), j0 = r0 / G, j1 = j0 + 1;
    const u32 kd_lo0 = (((smem_u32(sm.k[0]) + wg * 64) & 0x3FFFF) >> 4) | (1u << 16);
    const u64 kk_hi = (u64)((1024u >> 4) | (1u << 30)) << 32;
    const u64 qd = desc_sw64(smem_u32(sm.q[wg])), vtd = desc_sw64(smem_u32(sm.vt[wg][0]));
    const u32 vt_src0 = smem_u32(sm.v[0]) + opq(lane * 128 + (((4 * wg + warp) ^ (lane & 7)) << 4));
    const u32 vt_dst0 = smem_u32(sm.vt[wg][0]) + opq(vt_dst_off(warp, lane)), selA = opq(vt_sel(lane));
    vt_ones(sm.vt[wg][0], t);
    vt_ones(sm.vt[wg][1], t);
    pdl_wait();
    pdl_trigger();
    int gp = 0;
    for (int si = 0; si < nseg; ++si) {
        const int nt = sm.seg[si + 1].k0 - sm.seg[si].k0, u = sm.seg[si].u & 0x7fffffff;
        const bool ends_unit = sm.seg[si].u < 0;
        const int start = sm.seg[si].start, end = sm.seg[si].end, seq = prefix(P, u), lo = win_lo(seq);
        {
            u32 qa[2][4];
            q_frag(P, u, wg, r0, qa);
            q_store(smem_u32(sm.q[wg]), qa, r0);
            fence_async();
        }
        float o[36];
#pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        Soft st;
        st.m[0] = st.m[1] = -INF;
        st.l[0] = st.l[1] = 0.f;
        if (ends_unit) {
            unsigned char* vn16 = sm.vt[wg][0];
            unsigned char* kn = vn16 + 2048;
            new_kv<16, false>(P, u, wg, t, kn, vn16);
            fence_async();
            wg_bar(1 + wg);
            float s16[8], s[32];
            wg_fence();
            wg_qk16(s16, qd, desc_sw64(smem_u32(kn)), 0);
            wg_qk16(s16, qd + 2, desc_sw64(smem_u32(kn) + 32), 1);
            wg_commit();
            wg_wait<0>();
            new_mask(s16, s, j0, j1);
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa, 8.f);
            wg_fence();
            wg_pv16(o, pa[0], desc_sw128(smem_u32(vn16)));
            wg_commit();
            wg_wait<0>();
            wg_bar(1 + wg);
        }
        for (int ip = 0; ip < (nt >> 1); ++ip, ++gp) {
            const int sl = gp & 1;
            if (ip == 0) {
                mbar_wait(&sm.full[sl], (gp >> 1) & 1);
                fence_async();
                pp_sync(wg);
            }
            float sa[32], sb[32];
            const u64 kdA = kk_hi | (kd_lo0 + sl * ((4 * KH) >> 4)), kdB = kdA + ((2 * KH) >> 4);
            wg_fence();
            wg_qk64(sa, qd, kdA, 0);
            wg_qk64(sa, qd + 2, kdA + 2, 1);
            wg_qk64(sb, qd, kdB, 0);
            wg_qk64(sb, qd + 2, kdB + 2, 1);
            wg_commit();
            wg_wait<0>();
            pp_arrive(wg);
            const int tbA = start + 2 * ip * BN, tbB = tbA + BN;
            if (tbA + BN > end || (WIN > 0 && tbA < lo + L)) tile_mask(sa, tbA, 0, end, seq, j0, j1);
            if (tbB + BN > end || (WIN > 0 && tbB < lo + L)) tile_mask(sb, tbB, 0, end, seq, j0, j1);
            float mx0, mx1, my0, my1;
            vconv(vt_src0 + 2 * sl * (2 * KH), vt_dst0, 32 * 128, selA);
            row_max(sa, mx0, mx1);
            row_max(sb, my0, my1);
            vconv(vt_src0 + (2 * sl + 1) * (2 * KH), vt_dst0 + VTB, 32 * 128, selA);
            mbar_arrive(&sm.empty[sl]);
            if (wg == 0) {
                if (gp + 4 < NP) stage_pair(gp + 4);
            } else if (gp + 2 < NP) {
                issue(gp + 2);
            }
            u32 pa[2][2][4];
            mx0 = fmaxf(mx0, my0);
            mx1 = fmaxf(mx1, my1);
            softexp8(sa, st, o, f, pa[0], mx0, mx1);
            softexp8(sb, st, o, f, pa[1], mx0, mx1);
            fence_async();
            pp_sync(wg);
            wg_fence();
            wg_pv72(o, pa[0][0], vtd);
            wg_pv72(o, pa[0][1], vtd + 2);
            wg_pv72(o, pa[1][0], vtd + (VTB >> 4));
            wg_pv72(o, pa[1][1], vtd + (VTB >> 4) + 2);
            wg_commit();
            if (ip + 1 < (nt >> 1)) {
                mbar_wait(&sm.full[sl ^ 1], ((gp + 1) >> 1) & 1);
                fence_async();
            }
            wg_wait<0>();
        }
        if (nt > 0) pp_arrive(wg);
        float l0 = st.l[0] + shx(st.l[0], 1), l1 = st.l[1] + shx(st.l[1], 1);
        l0 += shx(l0, 2);
        l1 += shx(l1, 2);
        store_part(P, (size_t)(u + c) * 2 + wg, r0, o, st, l0 + o[32], l1 + o[34]);
    }
    cp_wait<0>();
    if (wg == 0) pp_sync(0);
}
