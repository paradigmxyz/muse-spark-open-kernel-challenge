


extern "C" __global__ void __launch_bounds__(128) wide_os(Params P) {
    __shared__ __align__(1024) unsigned char kn[2048];
    __shared__ __align__(128) unsigned char vt[2048];
    __shared__ __align__(1024) unsigned char vn16[4096];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int c = blockIdx.x >> 1, kvh = blockIdx.x & 1, b = c / (S + 1), sl = c % (S + 1);
    const int seq = prefix(P, b), lo = win_lo(seq), per = max((seq - lo + S - 1) / S, 1);
    const int start = lo + max(sl - 1, 0) * per, end = min(start + per, seq);
    if (sl > 0 && start >= end) return;
    if (sl > 0) {
        const int row = t >> 2, ch = t & 3, tok = start + row;
        const int e = tok < end ? ldr(P.pt + b * P.pts + (tok >> PG)) : 0;
        const size_t off = (size_t)pt_slot(e, tok) * 128 + kvh * D + ch * 16;
        cp_async16(smem_u32(kn) + ksw_off(row, ch), P.kc + off, tok < end);
        cp_async16(smem_u32(vt) + row * 64 + ch * 16, P.vc + off, tok < end);
        cp_commit();
    }
    pdl_wait();
    pdl_trigger();
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8, cc = (lane & 3) * 2;
    u32 qa[2][4];
    q_frag(P, b, kvh, r0, qa);
    if (sl == 0) new_kv<32, true>(P, b, kvh, t, kn, vt);
    cp_wait<0>();
    fence_async();
    __syncthreads();
    float s[16];
    wg_fence();
    wg_qk32(s, qa[0], desc_sw64(smem_u32(kn)), 0);
    wg_qk32(s, qa[1], desc_sw64(smem_u32(kn) + 32), 1);
    wg_commit();
    {
        const uint4 raw = *reinterpret_cast<const uint4*>(vt + (t >> 2) * 64 + (t & 3) * 16);
        *reinterpret_cast<uint4*>(vn16 + v16_off(t >> 2, (t & 3) * 2)) = make_uint4(e4h2(raw.x), e4h2(raw.x >> 16), e4h2(raw.y), e4h2(raw.y >> 16));
        *reinterpret_cast<uint4*>(vn16 + v16_off(t >> 2, (t & 3) * 2 + 1)) = make_uint4(e4h2(raw.z), e4h2(raw.z >> 16), e4h2(raw.w), e4h2(raw.w >> 16));
    }
    wg_wait<0>();
    const int j0 = r0 / G, j1 = r1 / G;
    float mx0 = -INF, mx1 = -INF;
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 8 * q + cc + e, tok = start + col;
            if (!(sl == 0 ? col <= j0 : (tok < end && (WIN == 0 || tok >= seq + j0 - WIN + 1)))) s[q * 4 + e] = -INF;
            if (!(sl == 0 ? col <= j1 : (tok < end && (WIN == 0 || tok >= seq + j1 - WIN + 1)))) s[q * 4 + 2 + e] = -INF;
            mx0 = fmaxf(mx0, s[q * 4 + e]); mx1 = fmaxf(mx1, s[q * 4 + 2 + e]);
        }
    mx0 = fmaxf(mx0, shx(mx0, 1)); mx0 = fmaxf(mx0, shx(mx0, 2));
    mx1 = fmaxf(mx1, shx(mx1, 1)); mx1 = fmaxf(mx1, shx(mx1, 2));
    const float f = QSC, m0 = mx0 == -INF ? 0.f : mx0 * f, m1 = mx1 == -INF ? 0.f : mx1 * f;
    u32 pa[2][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        pa[q >> 1][(q & 1) * 2] = f2h2(ex2(fmaf(s[q * 4], f, -m0)), ex2(fmaf(s[q * 4 + 1], f, -m0)));
        pa[q >> 1][(q & 1) * 2 + 1] = f2h2(ex2(fmaf(s[q * 4 + 2], f, -m1)), ex2(fmaf(s[q * 4 + 3], f, -m1)));
    }
    float l0 = h2sum(hadd2(pa[0][0], pa[0][2])) + h2sum(hadd2(pa[1][0], pa[1][2]));
    float l1 = h2sum(hadd2(pa[0][1], pa[0][3])) + h2sum(hadd2(pa[1][1], pa[1][3]));
    fence_async();
    __syncthreads();
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) wg_pv16(o, pa[kk], desc_sw128(smem_u32(vn16) + kk * 2048));
    wg_commit();
    wg_wait<0>();
    l0 += shx(l0, 1); l0 += shx(l0, 2);
    l1 += shx(l1, 1); l1 += shx(l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const size_t q0 = ((size_t)(b * L + j0) * (S + 1) + sl) * 16 + kvh * 8 + r0 % 8;
    const size_t q1 = ((size_t)(b * L + j1) * (S + 1) + sl) * 16 + kvh * 8 + r1 % 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<float2*>(P.po + q0 * D + 8 * j + cc) = make_float2(o[j * 4] * i0, o[j * 4 + 1] * i0);
        *reinterpret_cast<float2*>(P.po + q1 * D + 8 * j + cc) = make_float2(o[j * 4 + 2] * i1, o[j * 4 + 3] * i1);
    }
    if ((lane & 3) == 0) {
        P.plse[q0] = mx0 * f + log2f(l0 > 0.f ? l0 : 1.f);
        P.plse[q1] = mx1 * f + log2f(l1 > 0.f ? l1 : 1.f);
    }
}
