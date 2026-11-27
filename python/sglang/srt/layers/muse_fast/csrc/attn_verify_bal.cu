



struct Smem {
    u64 full[NST];
    u64 empty[NST];
    alignas(1024) unsigned char k[NST][2 * KH];
    alignas(128) unsigned char v[NST][2 * VH];
    alignas(1024) unsigned char q[2][64 * 64];
    alignas(1024) unsigned char vt[2][2][VTB];
};
DEV void pp_sync(int wg) { asm volatile("bar.sync %0, 256;" :: "r"(4 + wg) : "memory"); }
DEV void pp_arrive(int wg) { asm volatile("bar.arrive %0, 256;" :: "r"(5 - wg) : "memory"); }

extern "C" __global__ void __launch_bounds__(384, 2) wide_bal(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    static_assert(sizeof(Smem) + 1024 <= SMEM, "smem");
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023));
    const int tid = threadIdx.x, c = blockIdx.x;
    int ex, nl, u0, us0;
    const int total = unit_scan(P, ex, nl), per = (total + NCTA - 1) / NCTA, g0 = c * per, g1 = min(g0 + per, total);
    if (g0 >= g1) return;
    unit_at(g0, ex, nl, u0, us0);
    if (tid == 0) {
        for (int i = 0; i < NST; ++i) { mbar_init(&sm.full[i], 128); mbar_init(&sm.empty[i], 256); }
        mbar_fence();
    }
    __syncthreads();
    if (tid >= 256) {
        setmaxnreg_dec();


        const int pw = (tid - 256) >> 5, l = tid & 31, rsub = l >> 3, ch = l & 7, hsw = ch >> 2, myrow = 16 * pw + (l & 15);
        int it = 0, u = u0, ustart = us0;
        for (int g = g0; g < g1; ++u) {
            const int seq = prefix(P, u), lo = win_lo(seq), n = seq - lo + NEWW, seg_end = min(g1, ustart + n);
            const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);
            const int nt = end > start ? (end - start + BN - 1) / BN : 0;
            const int* ptr = P.pt + u * P.pts;
            auto ptl = [&](int tok) { return tok < end ? ldr(ptr + (tok >> PG)) : 0; };
            int q0 = ptl(start + myrow), q1 = ptl(start + BN + myrow);
            for (int i = 0; i < nt; ++i, ++it) {
                const int stg = it % NST;
                if (it >= NST) mbar_wait(&sm.empty[stg], ((it / NST) - 1) & 1);
                const int pcur = pt_slot(q0, start + myrow);
                q0 = q1;
                q1 = ptl(start + (i + 2) * BN + myrow);
                const u32 kdst = smem_u32(sm.k[stg]) + hsw * KH, vdst = smem_u32(sm.v[stg]) + hsw * VH;
                const int lim = end - (start + i * BN);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int tk = 16 * pw + 4 * r + rsub;
                    const size_t off = (size_t)(unsigned)__shfl_sync(0xffffffffu, pcur, 4 * r + rsub) * 128 + ch * 16;
                    cp_async16(kdst + ksw_off(tk ^ hsw, ch & 3), P.kc + off, tk < lim);
                    cp_async16(vdst + tk * 64 + (((ch & 3) ^ ((tk >> 1) & 3)) << 4), P.vc + off, tk < lim);
                }
                cp_arrive_noinc(&sm.full[stg]);
            }
            g = seg_end;
            ustart += n;
        }
        cp_wait<0>();
        return;
    }
    setmaxnreg_inc();
    const int wg = tid >> 7, t = tid & 127, warp = t >> 5, lane = t & 31;
    if (wg == 1) pp_arrive(1);
    const float f = QSC;
    const int r0 = warp * 16 + (lane >> 2), j0 = r0 / G, j1 = j0 + 1;
    const u32 kd_lo0 = (((smem_u32(sm.k[0]) + wg * KH) & 0x3FFFF) >> 4) | (1u << 16);
    const u64 kd_hi = (u64)((512u >> 4) | (2u << 30)) << 32;
    const u64 qd = desc_sw64(smem_u32(sm.q[wg])), vtd = desc_sw64(smem_u32(sm.vt[wg][0]));
    const int vrow = lane ^ wg;
    const u32 vt_src0 = smem_u32(sm.v[0]) + wg * VH + vrow * 64 + ((warp ^ ((vrow >> 1) & 3)) << 4);
    const u32 vt_dst0 = smem_u32(sm.vt[wg][0]) + vt_dst_off(warp, lane), selA = vt_sel(lane);
    vt_ones(sm.vt[wg][0], t);
    vt_ones(sm.vt[wg][1], t);
    pdl_wait();
    pdl_trigger();
    int it = 0, u = u0, ustart = us0;
    for (int g = g0; g < g1; ++u) {
        const int seq = prefix(P, u), lo = win_lo(seq), n = seq - lo + NEWW, seg_end = min(g1, ustart + n);
        const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);
        const int nt = end > start ? (end - start + BN - 1) / BN : 0;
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
        if (seg_end == ustart + n) {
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

        for (int i = 0; i < nt; ++i, ++it) {
            const int stg = it % NST;
            float s[32];
            if (i == 0) {
                mbar_wait(&sm.full[stg], (it / NST) & 1);
                fence_async();
                pp_sync(wg);
            }
            const u64 kd = kd_hi | (kd_lo0 + stg * ((2 * KH) >> 4));
            wg_fence();
            wg_qk64(s, qd, kd, 0);
            wg_qk64(s, qd + 2, kd + 2, 1);
            wg_commit();
            wg_wait<0>();
            pp_arrive(wg);
            const int tb = start + i * BN;
            if (tb + BN > end || (WIN > 0 && tb < lo + L)) tile_mask(s, tb, wg, end, seq, j0, j1);
            float mx0, mx1;
            row_max(s, mx0, mx1);
            u32 pa[2][4];
            softexp8(s, st, o, f, pa, mx0, mx1);
            vconv(vt_src0 + stg * (2 * VH), vt_dst0 + (i & 1) * VTB, 32 * 64, selA);
            mbar_arrive(&sm.empty[stg]);
            fence_async();
            wg_bar(1 + wg);
            pp_sync(wg);
            wg_fence();
            const u32 vb = (i & 1) * (VTB >> 4);
            wg_pv72(o, pa[0], vtd + vb);
            wg_pv72(o, pa[1], vtd + vb + 2);
            wg_commit();
            if (i + 1 < nt) {
                mbar_wait(&sm.full[(it + 1) % NST], ((it + 1) / NST) & 1);
                fence_async();
            }
            wg_wait<0>();
        }
        if (nt > 0) pp_arrive(wg);
        float l0 = st.l[0] + shx(st.l[0], 1), l1 = st.l[1] + shx(st.l[1], 1);
        l0 += shx(l0, 2);
        l1 += shx(l1, 2);
        store_part(P, (size_t)(u + c) * 2 + wg, r0, o, st, l0 + o[32], l1 + o[34]);
        g = seg_end;
        ustart += n;
    }
    if (wg == 0) pp_sync(0);
}
