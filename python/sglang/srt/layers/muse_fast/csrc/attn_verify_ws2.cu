



struct WGSmem {
    alignas(1024) unsigned char q[64 * 64];
    alignas(1024) unsigned char vt[VTB];
};
struct WSSmem {
    u64 full[NST];
    u64 empty[NST];
    alignas(1024) unsigned char k[NST][2 * KH];
    alignas(128) unsigned char v[NST][2 * VH];
    alignas(1024) WGSmem wg[2];
};
DEV void wpp_sync(int wg) { asm volatile("bar.sync %0, 256;" :: "r"(8 + wg) : "memory"); }
DEV void wpp_arrive(int wg) { asm volatile("bar.arrive %0, 256;" :: "r"(9 - wg) : "memory"); }

extern "C" __global__ void __launch_bounds__(384, 2) wide_ws2(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    static_assert(sizeof(WSSmem) + 1024 <= SMEM, "smem");
    WSSmem& sm = *reinterpret_cast<WSSmem*>(smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023));
    const int tid = threadIdx.x, c = blockIdx.x, b = c / S, sl = c % S;
    const int seq = prefix(P, b), lo = win_lo(seq), per = max((seq - lo + S - 1) / S, 1);
    const int start = lo + sl * per, end = min(start + per, seq);
    if (!(start < end || sl == 0)) return;
    const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
    if (tid == 0) {
        for (int i = 0; i < NST; ++i) { mbar_init(&sm.full[i], 128); mbar_init(&sm.empty[i], 256); }
        mbar_fence();
    }
    __syncthreads();
    if (tid >= 256) {
        setmaxnreg_dec();


        const int pw = (tid - 256) >> 5, l = tid & 31, rsub = l >> 3, ch = l & 7, hsw = ch >> 2;
        const int tok0 = start + 16 * pw + (l & 15);
#if PG
        const int* ptr = P.pt + b * P.pts + (tok0 >> PG);
        auto ptl = [&](int it) { return tok0 + it * BN < end ? ldr(ptr + it * (BN >> PG)) : 0; };
#else
        const int* ptr = P.pt + b * P.pts + start + 16 * pw + (l & 15);
        auto ptl = [&](int it) { return start + it * BN + 16 * pw + (l & 15) < end ? ldr(ptr + it * BN) : 0; };
#endif
        int q0 = ptl(0), q1 = ptl(1);
        for (int it = 0; it < ntiles; ++it) {
            const int stg = it % NST;
            if (it >= NST) mbar_wait(&sm.empty[stg], ((it / NST) - 1) & 1);
            const int pcur = pt_slot(q0, tok0);
            q0 = q1;
            q1 = ptl(it + 2);
            const u32 kdst = smem_u32(sm.k[stg]) + hsw * KH, vdst = smem_u32(sm.v[stg]) + hsw * VH;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tk = 16 * pw + 4 * i + rsub;
                const size_t off = (size_t)(unsigned)__shfl_sync(0xffffffffu, pcur, 4 * i + rsub) * 128 + ch * 16;
                const bool ok = start + it * BN + tk < end;
                cp_async16(kdst + ksw_off(tk ^ hsw, ch & 3), P.kc + off, ok);
                cp_async16(vdst + tk * 64 + (((ch & 3) ^ ((tk >> 1) & 3)) << 4), P.vc + off, ok);
            }
            cp_arrive_noinc(&sm.full[stg]);
        }
        cp_wait<0>();
        return;
    }
    setmaxnreg_inc();
    const int wg = tid >> 7, t = tid & 127, warp = t >> 5, lane = t & 31;
    if (wg == 1) wpp_arrive(1);
    WGSmem& W = sm.wg[wg];
    const float f = QSC;
    const int r0 = warp * 16 + (lane >> 2), j0 = r0 / G, j1 = j0 + 1;
    pdl_wait();
    pdl_trigger();
    {
        u32 qa[2][4];
        q_frag(P, b, wg, r0, qa);
        q_store(smem_u32(W.q), qa, r0);
        vt_ones(W.vt, t);
        fence_async();
        wg_bar(1 + wg);
    }
    const u64 qd = desc_sw64(smem_u32(W.q));
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    Soft st;
    st.m[0] = st.m[1] = -INF;
    st.l[0] = st.l[1] = 0.f;
    if (sl == 0) {
        unsigned char* vn16 = W.vt;
        unsigned char* kn = vn16 + 2048;
        new_kv<16, false>(P, b, wg, t, kn, vn16);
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
    const u32 kd_lo0 = (((smem_u32(sm.k[0]) + wg * KH) & 0x3FFFF) >> 4) | (1u << 16);
    const u64 kd_hi = (u64)((512u >> 4) | (2u << 30)) << 32;
    const u64 vtd = desc_sw64(smem_u32(W.vt));
    const int vrow = lane ^ wg;
    const u32 vt_src0 = smem_u32(sm.v[0]) + wg * VH + vrow * 64 + ((warp ^ ((vrow >> 1) & 3)) << 4);
    const u32 vt_dst0 = smem_u32(W.vt) + vt_dst_off(warp, lane), selA = vt_sel(lane);
    if (ntiles > 0) wpp_sync(wg);
    for (int it = 0; it < ntiles; ++it) {
        const int stg = it % NST;
        mbar_wait(&sm.full[stg], (it / NST) & 1);
        fence_async();
        float s[32];
        const u64 kd = kd_hi | (kd_lo0 + stg * ((2 * KH) >> 4));
        wg_fence();
        wg_qk64(s, qd, kd, 0);
        wg_qk64(s, qd + 2, kd + 2, 1);
        wg_commit();
        vconv(vt_src0 + stg * (2 * VH), vt_dst0, 32 * 64, selA);
        wg_wait<0>();
        wpp_arrive(wg);
        mbar_arrive(&sm.empty[stg]);
        const int tb = start + it * BN;
        if (tb + BN > end || tb < lo + L) tile_mask(s, tb, wg, end, seq, j0, j1);
        float mx0, mx1;
        row_max(s, mx0, mx1);
        u32 p8[2][4];
        softexp8(s, st, o, f, p8, mx0, mx1);
        fence_async();
        wg_bar(1 + wg);
        wpp_sync(wg);
        wg_fence();
        wg_pv72(o, p8[0], vtd);
        wg_pv72(o, p8[1], vtd + 2);
        wg_commit();
        wg_wait<0>();
    }
    if (ntiles > 0) wpp_arrive(wg);
    if (wg == 0) wpp_sync(0);
    float l0 = st.l[0] + shx(st.l[0], 1), l1 = st.l[1] + shx(st.l[1], 1);
    l0 += shx(l0, 2);
    l1 += shx(l1, 2);
    store_part(P, (size_t)c * 2 + wg, r0, o, st, l0 + o[32], l1 + o[34]);
}
