# Shared complete CUDA functions and headers; assembled source bytes are unchanged.
# Shared multi-line text blocks (exact copies of lines that were repeated in the strings below).
_dd_blk000 = '''return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
__shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
'''
_dd_blk001 = '''const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
: make_uint4(0, 0, 0, 0);
float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float lsum = 0.f;
sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}
'''
_dd_blk002 = '''const int t0 = start + i * TILE;
const int lo = max(t0, seq), hi = min(t0 + TILE, end);
if (lo < hi) {
for (int e = tid; e < (hi - lo) * 8; e += NT) {
const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
if constexpr (!PTR)
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
if (L == 8) fence_proxy_async();
}
return lo < hi;
'''
_dd_blk003 = '''asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
'''
_dd_blk004 = '''}
} else {
u16* y = (u16*)outp;
const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);
#pragma unroll
for (int j = 0; j < NT; ++j) {
#pragma unroll
for (int qq = 0; qq < 2; ++qq) {
const int ti = tg + 8 * j + 2 * t + qq;
const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);
float p;
if (tri) {
const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
} else {
p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
}
p += __shfl_xor_sync(0xffffffffu, p, 4);
p += __shfl_xor_sync(0xffffffffu, p, 8);
p += __shfl_xor_sync(0xffffffffu, p, 16);
if (ti < cnt) {
const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
y[r] = (u16)yb0;
y[r + 8] = (u16)yb1;
if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p;
}
}
}
}
}
'''
_dd_blk005 = '''at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
lc.numAttrs = 2;
}
if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
if (query == 4) return (int)sm;
if (query == 1) {
int v = 0;
cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
cudaGetLastError();
return e == cudaSuccess ? v : -11;
'''
_dd_blk006 = '''auto stage_weights = [&](int slot, int si) {
if constexpr (CP > 0) {
if (si < KU) {
#pragma unroll
for (int j=0; j<RT; ++j)
#pragma unroll
for (int l=0; l<NL; ++l) {
const uint32_t dst=cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
};
'''
_dd_blk007 = '''uint32_t d;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
return d;
}
'''
_dd_blk008 = '''const int local_n=rest%(MTT/S), tile=rest/(MTT/S);
emit_full((tile*MTT+local_n*S+rank)*32+ln,v);
};
m32x_q_cl_wait();
if constexpr(RED==5) {
#pragma unroll
for(int j=0;j<RT;j++)
#pragma unroll
for(int n=0;n<MT;n++) {
const int token_tile=tg*MT+n, dst_rank=token_tile%S;
const int idx=((wr*RT+j)*(MTT/S)+token_tile/S)*32+lane;
float4* dst=recv+(rank*WK+wk)*OWN+idx;
const float4 v=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
if(rank==dst_rank) *dst=v;
else m32x_q_st_async4(m32x_q_mapa(m32x_q_smem_u32(dst),dst_rank),v,m32x_q_mapa(bar,dst_rank));
}
} else {
float4* part=recv+S*OWN;
#pragma unroll
for(int j=0;j<RT;j++)
#pragma unroll
for(int n=0;n<MT;n++)
part[wk*NI+((wr*RT+j)*MTT+tg*MT+n)*32+lane]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
            __syncthreads();
m32x_q_reduce(part,NI,WK,NI,tid,nt,[&](int idx,float4 v) {
'''
_dd_blk009 = '''#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
'''
_dd_blk010 = '''if (warp < 4) f16_issue_a(f16a.wf, smem + F16_AOFF, tid, f16_bx);
#pragma unroll
for (int q=0; q<CP; ++q) stage_weights(q,q);
if constexpr (cpssm_lpp_on<CN, CK>::v) {
if constexpr (cpssm_lpp_on<CN, CK>::pf > 0) {
if (lane < cpssm_lpp_on<CN, CK>::pf && CP + lane < KU) cpssm_lpp_pfl2(wp + (size_t)(CP + lane) * sstride + (size_t)gw * (RT * NL * 32), (uint32_t)(RT * NL * 512));
}
cpssm_lpp_wait();
}
if (tid == 0) F16_STAMP(f16_bx, 1);
if (warp < 4) {
asm volatile("cp.async.wait_group %0;" :: "n"(CP) : "memory");
asm volatile("bar.sync 1, 128;" ::: "memory");
f16_router_mma(x, smem + F16_AOFF, f16a.part, warp, lane, f16_bx);
asm volatile("bar.sync 1, 128;" ::: "memory");
asm volatile("bar.arrive 2, 256;" ::: "memory");
if (tid == 0) f16_red_rel(f16a.cnt);
if (tid == 0) F16_STAMP(f16_bx, 2);
}
'''
_dd_blk011 = '''static int v = -1;
if (v < 0) {
int dev = 0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
}
return v;
'''
_dd_blk012 = '''const int npass_total = s_info[n_act].cp;
int KS1 = 1, KS2 = 1;
#if KS_ALL
{
const int T1 = npass_total * 512, T2 = npass_total * 256;
KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
}
#endif
'''
_dd_blk013 = '''    const char* packet=(const char*)(p1?tmw1:tmw2)+(tile>>2)*8*17920;
    for(int group=0;group<PF_GROUPS&&group<8;++group) {
      const uint4* wb=(const uint4*)(packet+group*17920+(tile&3)*4096);
      const uint4* sb=(const uint4*)(packet+group*17920+16384+(tile&3)*384);
#pragma unroll
      for(int k=0;k<4;++k)pdl_prefetch(wb+k*64+lane*2);
      if(lane<12)pdl_prefetch(sb+lane*2);
    }
'''
_dd_blk014 = '''};
qkv16_cl_wait();
if constexpr(RED==5) {
#pragma unroll
for(int j=0;j<RT;j++)
#pragma unroll
for(int n=0;n<MT;n++) {
const int global_idx=((wr*RT+j)*MTT+tg*MT+n)*32+lane;
const int dst_rank=global_idx/OWN, idx=global_idx%OWN;
float4* dst=recv+(rank*WK+wk)*OWN+idx;
const float4 v=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
if(rank==dst_rank) *dst=v;
else qkv16_st_async4(qkv16_mapa(qkv16_smem_u32(dst),dst_rank),v,qkv16_mapa(bar,dst_rank));
}
} else {
float4* part=recv+S*OWN;
#pragma unroll
for(int j=0;j<RT;j++)
#pragma unroll
for(int n=0;n<MT;n++)
part[wk*NI+((wr*RT+j)*MTT+tg*MT+n)*32+lane]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
__syncthreads();
qkv16_reduce(part,NI,WK,NI,tid,nt,[&](int idx,float4 v) {
'''
_dd_blk015 = '''}
if(kb+8<ncw)scales0=scales1;
}
ST1F_TS(5);
if(t==0){const int wh=(cur==tlA)?0:1;partial[(warp*2+wh)*16+g]=c[0];partial[(warp*2+wh)*16+g+8]=c[2];}
__syncthreads();
if(warp<nt) {
const int tl=warp,fw=(64*tl)/ncw,lw=(64*tl+63)/ncw;
float sa=0.f,sb=0.f;
for(int ww=fw;ww<=lw;++ww) {
const int wh=((ww*ncw)>>6)==tl?0:1;
const float pa=partial[(ww*2+wh)*16+g],pb=partial[(ww*2+wh)*16+g+8];
if(ww==fw){sa=pa;sb=pb;}else{sa=__fadd_rn(sa,pa);sb=__fadd_rn(sb,pb);}
}
const float scale=st_bf2f(st_f2bf(gse))*256.f;
const u32 y0=st_f2bf(__fmul_rn(st_bf2f(st_f2bf(sa)),scale));
const u32 y1=st_f2bf(__fmul_rn(st_bf2f(st_f2bf(sb)),scale));
if(PHASE==1) {
if(t==0)Y[(u64)slot*4096+etau*8+g]=(u16)st_f2bf(st_silu_mul(st_bf2f(y0),st_bf2f(y1)));
} else {
'''
_dd_blk016 = '''#pragma unroll
for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
} else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
}
}
if (si + ST < KU) load(s, si + ST);
'''
_dd_blk017 = '''const uint4* __restrict__ wp, const uint4* __restrict__ sp,
const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
'''
_dd_blk018 = '''uint32_t rotated;
asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
const uint32_t low_high = (C & 0x87878787u) + T0;
const uint32_t high_high = (rotated & 0x87878787u) + T0;
'''
_dd_blk019 = '''if constexpr (PUSH) {
rank = smallm2_rank();
if (rank == 0 && tid == 0) {
const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
smallm2_mbar_init(bar, 1);
smallm2_mbar_expect(bar, parts * RT * TV * 128u);
'''
_dd_blk020 = '''if (KS > 1) {
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int e = 0; e < 4; ++e) red[((warp * NT + n) * 4 + e) * 32 + lane] = res[n][e];
__syncthreads();
if (j != 0) return;
#pragma unroll
for (int k2 = 1; k2 < KS; ++k2)
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int e = 0; e < 4; ++e) res[n][e] += red[(((warp + k2) * NT + n) * 4 + e) * 32 + lane];
}
#pragma unroll
for (int n = 0; n < NT; ++n) {
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tok = 8 * n + 2 * t + h;
if (tok < m) {
out[(size_t)tok * N + 16 * strip + g] = f2bf(res[n][h]);
out[(size_t)tok * N + 16 * strip + g + 8] = f2bf(res[n][2 + h]);
}
}
}
}

'''
_dd_blk021 = '''if constexpr (XM == 2 || XM == 3 || XM == 5) {
const int ks = K / S;
for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
const int t = v / (ks / 8), c = v % (ks / 8);
const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
void* dst = sx + t * (ks + 8) + c * 8;
if constexpr (XM == 3 || XM == 5) {
'''
_dd_blk022 = '''uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
'''
_dd_blk023 = '''const float4 a = *reinterpret_cast<const float4*>(P0 + tk * PP + 4 * q);
const float4 b = *reinterpret_cast<const float4*>(P1 + tk * PP + 4 * q);
float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
'''
_dd_blk024 = '''int vr = c, vp = ps;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
if (lane >= d) { vr += tr; vp += tp_; }
}
xr = vr - c; xp = vp - ps;
if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
}
__syncthreads();
if (tid < LC_MAX) {
int offr = 0, offp = 0;
for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
xr += offr; xp += offp;
s_base[tid] = xr;
const int n = s_nact;
if (tid < n) {
ActInfo ai;
ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
'''
_dd_blk025 = '''uint64_t t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
return t;
}
'''
_dd_blk026 = '''for (int j = 0; j < NT; ++j) {
#pragma unroll
for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
'''
_dd_blk027 = '''#pragma unroll
for(int h=0;h<8;++h) {
const u32 sh=(h&1)?0u:16u;
const float w=__uint_as_float(((wl[h>>1]<<sh)&0xffff0000u));
float v0=0.f,v1=0.f;
if(a0)v0=__fmul_rn(__fmul_rn(__fmul_rn(__uint_as_float((y0[h>>1]<<sh)&0xffff0000u),w),i0),s0);
if(a1)v1=__fmul_rn(__fmul_rn(__fmul_rn(__uint_as_float((y1[h>>1]<<sh)&0xffff0000u),w),i1),s1);
const float pair=__fadd_rn(v0,v1);
res[h]=k==0?pair:__fadd_rn(res[h],pair);
}
}
st_sts4(xs+tid*4,st_f2bf2(res[0],res[1]),st_f2bf2(res[2],res[3]),st_f2bf2(res[4],res[5]),st_f2bf2(res[6],res[7]));
}
__syncthreads();
'''
_dd_blk028 = '''pdl_launch();
if (blockIdx.x != 0) {
const int stride = (gridDim.x - 1) * blockDim.x;
int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
const int k = i & 31;
int old = (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2);
for (; i < M * 2048; i += stride, old += stride) perm_x[i] = x[old];
return;
}
__shared__ int s_cnt[LC_MAX];
__shared__ int s_apos[LC_MAX];
__shared__ int s_ac[LC_MAX];
__shared__ int s_ae[LC_MAX];
__shared__ int s_base[LC_MAX];
__shared__ int s_wsum[2][8];
__shared__ int s_nact;
extern __shared__ int s_rank[];
'''
_dd_blk029 = '''    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
'''
_dd_blk030 = '''#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
'''
_dd_blk031 = '''#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
'''
_dd_blk032 = '''#pragma unroll
for (int i = 0; i < 8; ++i) {
v[h][2 * i] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw);
v[h][2 * i + 1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw);
}
}
}
#pragma unroll
for (int i = 0; i < 16; ++i) {
const float pr = __fadd_rn(v[0][i], v[1][i]);
acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
}
}
}
uint4 o[2];
u32* op = (u32*)o;
#pragma unroll
for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
'''
_dd_blk033 = '''const uint4 a = cya[s], b = cyb[s];
const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
}
}
}
} else {
#pragma unroll
for (int k = 0; k < 4; ++k) {
float v[2][16];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int s = k + 4 * h;
const int r = cr[s];
#pragma unroll
for (int i = 0; i < 16; ++i) v[h][i] = 0.f;
if (r >= 0) {
'''
_dd_blk034 = '''int4& v=w[s][j][l];
asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
}
}
'''
_dd_blk035 = '''ActInfo sent;
sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
info[LC_MAX] = sent;
}
} else if (tid == n) {
ActInfo ai;
ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
info[n] = ai;
}
if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
}
__syncthreads();
for (int i = tid; i < P; i += blockDim.x) {
int r = s_rank[i];
int p = -1;
if (r >= 0) {
'''
_dd_blk036 = '''#pragma unroll
for (int q = 0; q < Q; ++q) {
const int e = rank * E + (q * NT + t) * 4;
'''
_dd_blk037 = '''if constexpr (RO) {
if constexpr (RO_CODE) {
if (warp == 0) {
uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
for (int q = 0; q < 64; ++q)
asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
" mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
fold = a ^ b ^ c ^ d;
}
}
if constexpr (RO_STORE) {
if ((lane & 3) == 0)
'''
_dd_blk038 = '''};
if constexpr (RED == 5) {
if (t < TV) {
#pragma unroll
for (int j = 0; j < RT; ++j) {
const int idx = ((wr * RT + j) * TV + t) * 8 + g;
push(idx, rank * WK + wk, make_float4(r[j][0][0],r[j][0][1],r[j][0][2],r[j][0][3]));
}
}
} else {
float4* part = recv + S * OWN;
if (t < TV) {
#pragma unroll
for (int j = 0; j < RT; ++j)
part[wk * NI + ((wr * RT + j) * TV + t) * 8 + g] =
make_float4(r[j][0][0],r[j][0][1],r[j][0][2],r[j][0][3]);
}
__syncthreads();
'''
_dd_blk039 = '''#pragma unroll
for (int sl = 0; sl < S - 1; ++sl) {
const float4 u = *reinterpret_cast<const float4*>(rbuf + (sl * TPS + tl) * 64 + 4 * q);
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
__nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
uint2 o; o.x = *reinterpret_cast<uint32_t*>(&lo); o.y = *reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(out + (size_t)tk * n + tile * 64 + 4 * q) = o;
}
'''
_dd_blk040 = '''}
const uint4* wpc = wp + ks * CPW * 32;
constexpr int WR = (KS == 1) ? WRING : WRING2;
uint4 wr[WR];
#pragma unroll
for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);
const uint4* spc = sp + ks * NGRP * 32;
'''
_dd_blk041 = '''at[lc.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[lc.numAttrs].val.programmaticStreamSerializationAllowed = 1;
lc.attrs = at;
'''
_dd_blk042 = '''if constexpr (!(XM == 2 || XM == 3 || XM == 5)) {
dswp60_lpp_wait();
}
#pragma unroll
for (int q=1; q<CP; ++q) stage_weights(q,q);
if constexpr (FD32_RSTEP == 0) { fd32_issue_a<NTMAX>(f32a.wf, smem + xbytes + wbytes, tid); fd32_issue_x<NTMAX>(x, smem + xbytes + wbytes + 65536, tid); cp_commit(); }
if constexpr (FD32_RSTEP < 0) { fd32_issue_x<NTMAX>(x, smem + xbytes + wbytes + 65536, tid); cp_commit(); }
'''
_dd_blk043 = '''{
uint32_t pa[4][4];
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
pa[ks][0] = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
pa[ks][1] = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
pa[ks][2] = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
pa[ks][3] = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
}
'''
_dd_blk044 = '''const int policy = query / 100;
query %= 100;
if (query == 2) {
cudaFuncAttributes fa;
if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
}
if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
'''
_dd_blk045 = '''int r = -1;
if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
s_rank[i] = r;
}
__syncthreads();
for (int e = tid; e < local_count; e += blockDim.x) {
int c = s_cnt[e];
if (c > 0) {
int a = 0;
for (int f = 0; f < local_count; ++f) {
int cf = s_cnt[f];
a += (cf > c) || (cf == c && f < e);
}
s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
atomicAdd(&s_nact, 1);
}
}
__syncthreads();
'''
_dd_blk046 = '''for (int n = 0; n < MT; ++n)
part[(((size_t)warp * RT + j) * MTT + tg * MT + n) * 32 + lane] =
make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
if constexpr (RED == 0) {
'''
_dd_blk047 = '''asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
for (int j=0; j<RT; ++j)
#pragma unroll
for (int l=0; l<NL; ++l) {
'''
_dd_blk048 = '''#if F1_PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
if (tid == 0) F1_STAMP(blockIdx.x, 1);
if constexpr (F1_WPRE == 0) f1_issue_w(f1a, f1w, smem, tid, warp, lane, (int)blockIdx.x);
#if F1_RIT < 0
f1_router_phase(f1a, f1w, smem, tid, warp, lane, (int)blockIdx.x);
if (tid == 0) F1_STAMP(blockIdx.x, 2);
#else
f1_issue_x(f1a, smem, tid, warp, lane, (int)blockIdx.x);
'''
_dd_blk049 = '''}
#if F1_RIT >= 0
if (si == F1_RIT) {
f1_router_smem(f1a.part, smem, tid, warp, lane, (int)blockIdx.x);
if (tid == 0) F1_STAMP(blockIdx.x, 2);
}
#endif
#if F1_RPUB >= 0
if (si == F1_RPUB && warp == 0) {
asm volatile("bar.sync 1, 1024;" ::: "memory");
if (lane == 0) f1_red_rel(f1a.cnt);
if (tid == 0) F1_STAMP(blockIdx.x, 4);
}
#endif
if constexpr ((OPT & 64) != 0) {
'''
_dd_blk050 = '''}
  // PDL_A_COMBINE_PROLOGUE_BEGIN
float slot_w[8];
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
: "l"(tw + t * 8) : "memory");
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
: "l"(tw + t * 8 + 4) : "memory");
'''
_dd_blk051 = '''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, const F16Args& f16a) {
'''
_dd_blk052 = '''uint4 v;
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
'''
_dd_blk053 = '''const int g = lane >> 2, t = lane & 3;
const int r0 = wq * 16 + g;
#pragma unroll
for (int j = 0; j < NT / 8; ++j) {
const int tk = 8 * j + 2 * t;
P[tk * PP + r0] = acc[4 * j];
P[(tk + 1) * PP + r0] = acc[4 * j + 1];
P[tk * PP + r0 + 8] = acc[4 * j + 2];
P[(tk + 1) * PP + r0 + 8] = acc[4 * j + 3];
}
}
asm volatile("bar.sync 2, 256;" ::: "memory");
'''
_dd_blk054 = '''int* s_apos = rk_sm + LC_MAX;
int* s_ac = rk_sm + 2 * LC_MAX;
int* s_ae = rk_sm + 3 * LC_MAX;
int* s_base = rk_sm + 4 * LC_MAX;
int (*s_wsum)[8] = reinterpret_cast<int (*)[8]>(rk_sm + 5 * LC_MAX);
int& s_nact = rk_sm[5 * LC_MAX + 16];
#if NTMAX_ >= 4
int (*s_bucket)[LC_MAX] = reinterpret_cast<int (*)[LC_MAX]>(rk_sm + 5 * LC_MAX + 32);
#endif
'''
_dd_blk055 = '''#pragma unroll
for (int q = 0; q < Q; ++q) {
const int e = rank * E + (q * NT + t) * 8;
'''
_dd_blk056 = '''if (MODE == 1) {
u16* inter = (u16*)outp;
#pragma unroll
for (int j = 0; j < NT; ++j) {
#pragma unroll
for (int qq = 0; qq < 2; ++qq) {
const int ti = tg + 8 * j + 2 * t + qq;
if (ti < cnt) {
const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
'''
_dd_blk057 = '''}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
'''
_dd_blk058 = '''uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
'''
_dd_blk059 = '''      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
'''
_dd_blk060 = '''o0 = fmaf(w, __uint_as_float(x.x), o0); o1 = fmaf(w, __uint_as_float(x.y), o1); }
const float sc = vs * rcpf(den); o0 *= sc; o1 *= sc;
round_bf16_pair(o0, o1);
float s2 = o0 * o0 + o1 * o1;
#pragma unroll
for (int m = 16; m; m >>= 1) s2 += __shfl_xor_sync(~0u, s2, m);
const float rs = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
'''
_dd_blk061 = '''constexpr int NMINE = NCH / KS;
constexpr int NW = KS * SPC;
extern __shared__ float red[];                      // [NW][NT][4][32]
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int g = lane >> 2, t = lane & 3;
const int s_loc = warp / KS, j = warp % KS;
const int strip = blockIdx.x * SPC + s_loc;
'''
_dd_blk062 = '''#if ST1F_PF > 0
if(lane==0&&ncw>ST_RING) {
const int pn=(ncw-ST_RING)<ST1F_PF?(ncw-ST_RING):ST1F_PF;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wp-lane+(u0+ST_RING)*32), "r"(pn*512) : "memory");
}
#endif
uint4 nv0,nv1;
if(NRM){nv0=st_ldc(wpe+warp*512+lane*8);nv1=st_ldc(wpe+warp*512+256+lane*8);}
'''
_dd_blk063 = '''lc.blockDim = dim3(nt, 1, 1);
lc.dynamicSmemBytes = sm;
lc.stream = (cudaStream_t)stream;
if (cl) {
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = 1;
at[0].val.clusterDim.y = S;
at[0].val.clusterDim.z = 1;
lc.attrs = at;
at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
'''
_dd_blk064 = '''const int m = CM ? CM : m_arg;
const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
'''
_dd_blk065 = '''rank = (other > 0 && other - 1 < c) ? 1 : 0;
}
S.vidx = v ? -1 : (int)(smid * 2 + rank);
}
    __syncthreads();
if (S.vidx >= 0) {
vc = S.vidx;
const int64_t sp = vc >> 1, r = vc & 1;
cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
}
}
'''
_dd_blk066 = '''static EncodeTiledFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
encode = reinterpret_cast<EncodeTiledFn>(fn);
}
'''
_dd_blk067 = '''cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
cl.sync();
const int rk = (int)cl.block_rank();
const int per = (NI + S - 1) / S;
const int e1 = min(NI, (rk + 1) * per);
for (int idx = rk * per + tid; idx < e1; idx += nt) {
float4 v = *cl.map_shared_rank(csum + idx, 0);
'''
_dd_blk068 = '''}
};
auto emit_compact = [&](int idx, float4 v) {
const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = 2 * t + (c & 1);
const int row = row0 + tile * 16 + g + 8 * (c >> 1);
'''
_dd_blk069 = '''const int* __restrict__ pt, u8* kc, u8* vc, const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr,
 const float* __restrict__ inv_freq, u16* __restrict__ out, int page, int window, float qk_factor, float sm_scale,
int npg, u64* dbg)
{
extern __shared__ __align__(128) u8 smem[];
'''
_dd_blk070 = '''int S, int64_t t01, int64_t u01, int64_t stream, int query) {
switch (inst) {
@@CASES@@
default: return -99;
}
}
'''
_dd_blk071 = '''const int mi = lane >> 3;
const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int dp = 0; dp < 4; ++dp) {
uint32_t b0a, b1a, b0b, b1b;
'''
_dd_blk072 = '''const int u0=warp*ncw;
const uint4* wp=W+((u64)e*TILES+tau0)*2048+lane;
const u16* sf=S+((u64)e*TILES+tau0)*2048;
const int etau=tau0+warp;
float gse=0.f;u32 nwp=0u;
if(warp<nt) {
gse=gs[e];
if(PHASE==2)nwp=(u32)nw[etau*16+g]|((u32)nw[etau*16+g+8]<<16);
}
ST1F_TS(0);
uint4 wr[ST_RING];
'''
_dd_blk073 = '''#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
asm volatile("griddepcontrol.launch_dependents;");
#endif
'''
_dd_blk074 = '''__shared__ __align__(8) u64 c2_prefetch_barriers[2];
if(tid==0) {
u64* ctx=(u64*)(smem_all+2*STAGE_MAX+8);
ctx[6]=(u64)(u32)__cvta_generic_to_shared(c2_prefetch_barriers);
ctx[0]=(u64)tmw1;ctx[1]=(u64)tms1;ctx[2]=(u64)tmw2;ctx[3]=(u64)tms2;
ctx[4]=(u64)W1o;ctx[5]=(u64)W2o;
}
#endif
'''
_dd_blk075 = '''asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
fd32_router_mma(smem + xbytes + wbytes, smem + xbytes + wbytes + 65536, f32a.part, pw, lane);
fd32_arrive(f32a.cnt, tid);
}
if constexpr ((DIAG & 512) != 0) {
if (si + CP == KU - 1) fd32p_p98_trig();
'''
_dd_blk076 = '''          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
'''
_dd_blk077 = '''// T=1 unpooler slice with st_combine fused into its activation staging (PDL secondary of st_gemm2).
// Before the wait: weights, nw (constants) and ids/tw/local_start (router outputs, complete before st_gemm1 started:
extern "C" __global__ __launch_bounds__(512,1) void st_unpool(
'''
_dd_blk078 = '''uint32_t v;
asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
return v;
}
'''
_dd_blk079 = '''const int tile = blockIdx.x;
const int split = (S > 1) ? (int)blockIdx.y : 0;
const int k0 = (int)(((long long)split * kc_total) / S), k1 = (int)(((long long)(split + 1) * kc_total) / S);
const int nk = k1 - k0;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
'''
_dd_blk080 = '''for (int n = 0; n < MT; ++n)
#pragma unroll
for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
uint32_t fold = 0;
uint32_t nxt = 0xFFFFFFFFu;
int ep = 0;
if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll 1
for (int i = 0; i < KU; i += ST) {
'''
_dd_blk081 = '''unsigned v;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
'''
_dd_blk082 = r'''unsigned long long tw = 0;
const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
int slot = 0, r = EARLY ? 1 : 0;
for (int s = se; s < KCS; s += MS) {
const int n = (KCS - s < MS) ? KCS - s : MS;
if (s >= MS * ST) {
const unsigned long long t0 = INS ? clock64() : 0;
'''
_dd_blk083 = '''                     smem_all, tid, lane, warp, counter, s_next + par, tri);
    else
 do_item<2>(item - total1, KS2, W2, S2, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + par, tri);
'''
_dd_blk084 = '''#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
'''
_dd_blk085 = '''if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
'''
_dd_blk086 = '''cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}
if ((int64_t)sm > max_dyn) return -6;
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[3];
'''
_dd_blk087 = '''#define META_POS (8 + (LC_MAX + 1) * 8)
#define META_PASS(M) (META_POS + 2 * (M) * 8)
// Extra counters follow the unchanged small-shape pass map, only at 8<M<=64.
#define META_DONE(M) (META_PASS(M) + ((M) > 16 && (M) <= 64 ? (((M) * 8 + 31) / 32 + 32) : 0))
'''
_dd_blk088 = '''static int max_dyn = -1;
if (max_dyn < 0) {
cudaFuncAttributes fa;
cudaFuncGetAttributes(&fa, kern);
'''
_dd_blk089 = '''const uint4* xp[NT];
bool xv[NT];
#pragma unroll
for (int n = 0; n < NT; ++n) {
const int row = 8 * n + g;
xv[n] = row < m;
xp[n] = reinterpret_cast<const uint4*>(x + (size_t)(xv[n] ? row : 0) * K + 16 * t);
}
uint4 rw[DEPTH][4];
uint4 rx[DEPTH][NT][2];
'''
_dd_blk090 = '''if (RED >= 5 || rank == 0) {
if (tid == 0) qkv5_mbar_init(bar, 1);
__syncthreads();
if (tid == 0) {
const int parts = (RED == 2 || RED == 5) ? (S-1)*NW : (S-1)*WR;
qkv5_mbar_expect(bar, parts * RT * TV * 128u / (RED >= 5 ? S : 1));
qkv5_fence_init();
'''
_dd_blk091 = '''const uint4 l0 = *reinterpret_cast<const uint4*>(wst + (wq * 32 + lane) * 16);
const uint4 l1 = *reinterpret_cast<const uint4*>(wst + 2048 + (wq * 32 + lane) * 16);
const uint4 xw = *reinterpret_cast<const uint4*>(wst + 4096 + (wq * 32 + lane) * 16);
'''
_dd_blk092 = '''#if ST1F_IL
const int a=bx%n,lb=bx/n,ca=(G-a+n-1)/n;
#else
int a=0;
while(a<n-1&&((a+1)*G)/n<=bx)++a;
const int fa=(a*G)/n,ca=((a+1)*G)/n-fa,lb=bx-fa;
#endif
const int base=TILES/ca,rem=TILES-base*ca;
const int nt=base+(lb<rem?1:0);
if(nt==0)return;
'''
_dd_blk093 = '''for (int n = 0; n < MT; ++n)
#pragma unroll
for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
if constexpr (NOMMA) {
if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
}
const int RB = WR * RT * 16;
'''
_dd_blk094 = '''uint32_t d;
asm("lop3.b32 %0, %1, 0x87ff87ff, 0x40004000, 0xea;" : "=r"(d) : "r"(a));
return d;
}
'''
_dd_blk095 = '''const uint4* __restrict__ Wo, const uint4* __restrict__ So,
char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
 const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
'''
_dd_blk096 = '''const float* __restrict__ bias, int* __restrict__ ids,
float* __restrict__ tw) {
const int lane = threadIdx.x & 31;
const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
if (t >= T) return;
const float* row = pc + (size_t)t * ld + off;
'''
_dd_blk097 = '''typedef unsigned short u16;
__device__ __forceinline__ uint4 ldw(const uint4* p) {
uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
'''
_dd_blk098 = '''asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
'''
_dd_blk099 = '''constexpr int NITEM = NT * 16;
if (S > 1) {
cg::cluster_group cluster = cg::this_cluster();
for (int p = ct; p < NITEM; p += 256) {
const int tk = p >> 4, q = p & 15;
const int owner = tk / TPS;
if (owner == split) continue;
'''
_dd_blk100 = '''#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 f = __bfloat1622float2(h2[e]);
x[2 * e] = f.x;
x[2 * e + 1] = f.y;
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss = oct_sum(ss);
'''
_dd_blk101 = '''#pragma unroll
for (int q = 0; q < 4; ++q) {
if constexpr (NOMMA) {
#pragma unroll
for (int h = 0; h < NA; ++h)
fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
A[j][16 * h + 4 * q + 3];
'''
_dd_blk102 = '''const int e = G * 16 + g;
const int t0 = ntile * 8 + 2 * q;
pp[(size_t)t0 * 256 + e] = acc[0];
pp[(size_t)t0 * 256 + e + 8] = acc[2];
pp[(size_t)(t0 + 1) * 256 + e] = acc[1];
pp[(size_t)(t0 + 1) * 256 + e + 8] = acc[3];
}
'''
_dd_blk103 = '''#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
'''
_dd_blk104 = '''const int ln=idx&31,rest=idx>>5,token_tile=rest%MTT,tile=rest/MTT;
const int dst_rank=token_tile%S;
const int owned_idx=(tile*(MTT/S)+token_tile/S)*32+ln;
float4* dst=recv+rank*OWN+owned_idx;
if(rank==dst_rank) *dst=v;
'''
_dd_blk105 = '''const uint32_t xb = smem_u32(smem + s * STAGE);
wg_fence();
#pragma unroll
for (int h = 0; h < 4; ++h) {
const uint64_t desc = (uint64_t)(((xb + h * 32) & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
'''
_dd_blk106 = '''#define F1_STAMP(i, k) do { if (f1a.ts) f1a.ts[(size_t)(i) * 8 + (k)] = v18s_gtime(); } while (0)
#else
#define F1_STAMP(i, k) do { } while (0)
#endif
#define F1_POOL_CTAS 128
#define F1_RCTAS 1
#define F1_ROFF 16384
'''
_dd_blk107 = '''if (!interior) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int pj = seq + 2 * wsub + hf;
const int vlo = p.window ? max(start, pj - p.window + 1) : start;
const int vhi = min(end - 1, pj);
#pragma unroll
'''
_dd_blk108 = '''const uint32_t fb = full0 + 8 * s, st = smem_u32(smem + s * STAGE);
mbar_expect(fb, W_STAGE + X_STAGE);
bulk_g2s(st + X_STAGE, wsrc + (size_t)it * wstride, W_STAGE, fb);
tma_x(st, &xmap, (k0 + it) * 64, 0, fb);
}
}
'''
_dd_blk109 = ''' "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
'''
_dd_blk110 = '''#pragma unroll
for (int q = 0; q < 4; ++q) rw[d][q] = ldw(wp + (size_t)c * 128 + q * 32);
#pragma unroll
for (int n = 0; n < NT; ++n) { rx[d][n][0] = ldx(xp[n] + c * 8); rx[d][n][1] = ldx(xp[n] + c * 8 + 1); }
}
}
'''
_dd_blk111 = '''constexpr bool HILO = FMT >= 2;
constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
'''
_dd_blk112 = '''ns[q].x = GATE(al[q].x, sv[q].x, be[q].x, bflo(p0));
ns[q].y = GATE(al[q].y, sv[q].y, be[q].y, bfhi(p0));
ns[q].z = GATE(al[q].z, sv[q].z, be[q].z, bflo(p1));
ns[q].w = GATE(al[q].w, sv[q].w, be[q].w, bfhi(p1));
'''
_dd_blk113 = '''int* s_cnt = s_rank + 128;
int* s_apos = s_cnt + LC_MAX;
int* s_ac = s_apos + LC_MAX;
int* s_ae = s_ac + LC_MAX;
int* s_base = s_ae + LC_MAX;
int (*s_wsum)[8] = reinterpret_cast<int (*)[8]>(s_base + LC_MAX);
'''
_dd_blk114 = '''const uint4* W,const u16* S,const u16* X,float* Y,const int* ids,int M,const int* ls_ptr,int lc,const float* gs,const u16* nw,float* ss) {
stp_launch();
__shared__ u32 sx[2048];__shared__ float partial[128];
'''
_dd_blk115 = '''const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
}
 asm volatile("cp.async.commit_group;" ::: "memory");
}
};
'''
_dd_blk116 = '''    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, C2_NWARPS / KS1);   // all of the CTA\'s stores to inter[] precede this
    item = s_next[par] + (FC_ON ? qoff : 0);
    par ^= 1;
'''
_dd_blk117 = '''if constexpr (DEF) {
#pragma unroll
for (int h = 0; h < 3; ++h) {
const float4 c = *reinterpret_cast<const float4*>(corr + (h * NT + tk) * PP + 4 * q);
v.x += c.x; v.y += c.y; v.z += c.z; v.w += c.w;
}
}
'''
_dd_blk118 = '''pv[k2] = s;
}
float l = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2) l += pv[k2];
const float sc = sigm(l);
'''
_dd_blk119 = '''const u32 sb = smem_u32(smem), bar = sb + OFF_BAR;
if (t == 0) { mbar_init(bar, 1); mbar_arrive_expect(bar, RX_BYTES); fence_mbar_init(); }
cl_arrive_relaxed();
const int rank = (int)cl_rank();
TRP(0)
'''
_dd_blk120 = '''const float a0 = x[2 * e], a1 = x[2 * e + 1];
x[2 * e] = a0 * c - a1 * sn;
x[2 * e + 1] = a0 * sn + a1 * c;
}
}
'''
_dd_blk121 = '''if (MODE == 2) {
if (tid == 0) {
const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
while (ld_acquire(done + a) < target) __nanosleep(64);
}
    __syncthreads();
}
#if KS_ALL
if (KS == 1)
'''
_dd_blk122 = '''const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
'''
_dd_blk123 = '''*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
}
'''
_dd_blk124 = '''const int slot = split < owner ? split : split - 1;
float* peer = cluster.map_shared_rank(rbuf, owner);
*reinterpret_cast<float4*>(peer + (slot * TPS + (tk - owner * TPS)) * 64 + 4 * q) = v;
}
'''
_dd_blk125 = '''const u32 wl[4]={wv.x,wv.y,wv.z,wv.w};
float res[8];
#pragma unroll
for(int k=0;k<4;++k) {
const bool a0=(rows>>k)&1,a1=(rows>>(k+4))&1;
const float i0=inv[k],s0=sw[k],i1=inv[k+4],s1=sw[k+4];
'''
_dd_blk126 = '''  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
'''
_dd_blk127 = '''if constexpr(KS==1&&NT==1) {
cta_pass_tma<MODE>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
} else
#endif
{
'''
_dd_blk128 = '''const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
});
}
'''
_dd_blk129 = '''}
const int tb = split * TPS, te = min(NT, tb + TPS);
for (int p = ct; p < (te - tb) * 16; p += 256) {
const int tl = p >> 4, q = p & 15;
const int tk = tb + tl;
if (tk >= m) continue;
'''
_dd_blk130 = '''if (bl1) {
#pragma unroll
for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd1, bsrc1 + (CH * k + h) * 128);
}
cp_commit();
}
char* const wstage=sm+NTL_BMAX;
'''
_dd_blk131 = '''#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint32_t a = smem_u32(local + off_floats), r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
'''
_dd_blk132 = '''const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
'''
_dd_blk133 = '''}
#pragma unroll
for(int d=16;d;d>>=1)z=__fadd_rn(z,__shfl_down_sync(0xffffffffu,z,d));
if(lane==0) {
'''
_dd_blk134 = '''constexpr int STAGE = (X_STAGE + W_STAGE + X_ALIGN - 1) / X_ALIGN * X_ALIGN;
constexpr int TPS = (NT + S - 1) / S;
constexpr int R_BYTES = (S > 1) ? (S - 1) * TPS * 64 * 4 : 0;
'''
_dd_blk135 = '''const float inv = rsqrtf(__fadd_rn(__fmul_rn(cnorm[s], 1.f / 4096.f), 1e-8f));
const float sw = slot_w[s];
const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
'''
_dd_blk136 = '''#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
'''
_dd_blk137 = '''hlo = quad_max(hlo) * ssc;
hhi = quad_max(hhi) * ssc;
const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
'''
_dd_blk138 = '''float ls = 0.f;
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const float pv = ex2(s[nt][e] - m_new);
s[nt][e] = pv;
ls += pv;
}
'''
_dd_blk139 = '''auto stage_weights = [&](int slot, int si) {
if constexpr (CP > 0 && !NOW) {
if (si < KU) {
#pragma unroll
for (int j=0; j<RT; ++j)
#pragma unroll
for (int l=0; l<NL; ++l) {
'''
_dd_blk140 = '''#if NTMAX_ == 1
             ,const void* tmw1,const void* tms1,const void* tmw2,const void* tms2
#endif
             ) {
  const int ls_g=*ls_ptr;
 const int local_start=0;
'''
_dd_blk141 = '''const int ub=u0+kb,tl=ub>>6;
if(tl!=cur) {
if(t==0){partial[(warp*2)*16+g]=c[0];partial[(warp*2)*16+g+8]=c[2];}
c[0]=0.f;c[1]=0.f;c[2]=0.f;c[3]=0.f;
cur=tl;
}
uint4 scales1;
'''
_dd_blk142 = '''auto push = [&](int idx, int part, float4 v) {
const int owner = idx / OWN, local = idx % OWN;
float4* dst = recv + (size_t)part * OWN + local;
if (rank == owner) *dst = v;
'''
_dd_blk143 = '''}
a += __shfl_xor_sync(FULL, a, 16);
a += __shfl_xor_sync(FULL, a, 8);
a += __shfl_xor_sync(FULL, a, 4);
a += __shfl_xor_sync(FULL, a, 2);
a += __shfl_xor_sync(FULL, a, 1);
'''
_dd_blk144 = '''__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
u32 d;
asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
'''
_dd_blk145 = '''#pragma unroll
for (int n = 0; n < NT; ++n) {
const uint4 x0 = xv[n] ? rx[d][n][0] : make_uint4(0, 0, 0, 0);
const uint4 x1 = xv[n] ? rx[d][n][1] : make_uint4(0, 0, 0, 0);
'''
_dd_blk146 = '''const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
const int S = CS ? CS : gridDim.y;
const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
const int G = GX * S * NW;
'''
_dd_blk147 = '''float acc[16];
if (M >= 32) {
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int r = cr[s];
if (r >= 0) {
'''
_dd_blk148 = '''for (int k = 0; k < STAGES - 1; ++k) {
if (k < PRE && k < ntiles) issue_kv(k, false);
issue_idx(k + STAGES - 1);
if (k < PRE - 1 || k == STAGES - 2) cp_commit();
}
}
'''
_dd_blk149 = '''if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
if (N % RB) return -2;
if ((int64_t)S * WK * KU * 64 != K) return -3;
if ((ST != 3 && KU % ST) || KU < ST) return -4;
'''
_dd_blk150 = '''y[r] = (u16)yb0;
y[r + 8] = (u16)yb1;
if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p;
'''
_cuda_fd32p_launch_t = ('''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
static int fd32p_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, const FD32Args& f32a) {
auto kern = fd32p_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP>;
''' + _dd_blk044 + '''const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;
''' + _dd_blk149 + '''if (m < 1 || m > MT * TG * 8) return -5;
if (query == 0 && m != 32) return -13;
const bool cl = RED != 0;
if (!cl && S != 1) return -9;
if (cl && (S < 2 || S > 16)) return -9;
const int TV = std::min(4 * MT * TG, (m + 1) / 2);
size_t sm = 0;
if (!(DIAG & 28)) {
if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;
else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;
else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
else sm = (size_t)(S + WK) * WR * RT * TV * 128;
}
if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
if (XM == 4) sm += (size_t)WR * WK * RT * M32xFmt<FMT>::NA * 2048;
sm += (size_t)CP * NW * RT * M32xFmt<FMT>::NL * 512;
sm += 65536;
''' + _dd_blk088 + '''max_dyn = fd32p_smem_optin() - (int)fa.sharedSizeBytes;
''' + _dd_blk086 + '''lc.gridDim = dim3(N / RB + FD32_RCTAS, S, 1);
''' + _dd_blk063 + '''''' + _dd_blk005 + '''}
''' + _dd_blk041 + '''lc.numAttrs += 1;
 const cudaError_t dsw_launch_rc = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
(uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
(uint32_t)((uint64_t)u01 >> 32), f32a);
 const cudaError_t dsw_last_error = cudaGetLastError(); return dsw_launch_rc == cudaSuccess && dsw_last_error == cudaSuccess ? 0 : -8;
}''')
_cuda_fd32_route_cta = '''__device__ __noinline__ void fd32_route_cta(const FD32Args fa) {
extern __shared__ __align__(16) unsigned char fd32_dsm[];
float* s_key = reinterpret_cast<float*>(fd32_dsm + 16384); // [8][256]; route_kernel's arrays at 36 KB (10.4 KB)
float* s_sc = s_key + 2048;
int* s_flag = reinterpret_cast<int*>(fd32_dsm + 32768);
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int r = (int)blockIdx.x - FD32_POOL_CTAS;
asm volatile("griddepcontrol.wait;" ::: "memory");
if (tid == 0) fd32_spin(fa.cnt, FD32_POOL_CTAS);
__syncthreads();
{
// order; then route_rows' sc = sigm(l), key = sc + bias[e]
const int tl = tid >> 6, e4 = (tid & 63) * 4, t = 8 * r + tl;
const float* pp = fa.part + (size_t)t * 256 + e4;
float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
#pragma unroll
for (int k = 0; k < FD32_KG; ++k) {
const float4 v = __ldcg(reinterpret_cast<const float4*>(pp + (size_t)k * 32 * 256));
l0 += v.x; l1 += v.y; l2 += v.z; l3 += v.w;
}
if (fa.lg) *reinterpret_cast<float4*>(fa.lg + (size_t)t * 256 + e4) = make_float4(l0, l1, l2, l3);
const float c0 = sigm(l0), c1 = sigm(l1), c2 = sigm(l2), c3 = sigm(l3);
float* sc = s_sc + tl * 256 + e4;
float* sk = s_key + tl * 256 + e4;
sc[0] = c0; sc[1] = c1; sc[2] = c2; sc[3] = c3;
sk[0] = c0 + fa.bias[e4]; sk[1] = c1 + fa.bias[e4 + 1]; sk[2] = c2 + fa.bias[e4 + 2]; sk[3] = c3 + fa.bias[e4 + 3];
}
__syncthreads();
if (warp < 8) top8_row(s_key + warp * 256, s_sc + warp * 256, lane, fa.ids + (size_t)(8 * r + warp) * 8,
fa.tw + (size_t)(8 * r + warp) * 8);
#if FD32_SYNC
__syncthreads();
if (tid == 0) *s_flag = fd32_atom_ar(fa.cnt + 1, 1u) == FD32_RCTAS - 1;
#else
__threadfence();
__syncthreads();
if (tid == 0) {
const unsigned prev = atomicAdd(fa.cnt + 1, 1u);
__threadfence();
*s_flag = prev == FD32_RCTAS - 1;
}
#endif
__syncthreads();
if (!*s_flag) return;
fd32_route_kernel(reinterpret_cast<int*>(fd32_dsm + 36864), fa.ids, 32, fa.ls, 32, fa.meta, fa.ss, fa.gs1, fa.gs2);
if (tid == 0) { fa.cnt[0] = 0u; fa.cnt[1] = 0u; }
}'''
_cuda_ldg_stream_f4 = '''__device__ __forceinline__ float4 ldg_stream_f4(const float* p) {
float4 v;
asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
return v;
}'''
_cuda_rope_sc = '''__device__ __forceinline__ void rope_sc(float x, float& s, float& c) {
const float k = rintf(x * 0.15915494309189535f);
float r = fmaf(-k, 6.28318548202514648f, x); r = fmaf(-k, -1.7484556e-07f, r);
__sincosf(r, &s, &c); }'''
_cuda_cp_async_ca = '''__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
u32 d = (u32)__cvta_generic_to_shared(dst);
asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}'''
_cuda_round_bf16_pair = '''__device__ __forceinline__ void round_bf16_pair(float& x0, float& x1) {
u32 b; asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b) : "f"(x1), "f"(x0)); x0 = bf2f(b & 0xffff); x1 = bf2f(b >> 16); }'''
_cuda_dd_cap2_b_cpssm_smem_optin = ('''static int dd_cap2_b_cpssm_smem_optin() {
''' + _dd_blk011 + '''}''')
_cuda_sts128f = '''__device__ __forceinline__ void sts128f(u32 a, float x, float y, float z, float w) {
asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory"); }'''
_cuda_lds128 = '''__device__ __forceinline__ uint4 lds128(u32 a) {
uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; }'''
_cuda_k3q_ldp4 = '''__device__ __forceinline__ uint4 k3q_ldp4(const void* p) {
uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}'''
_cuda_m32x_q_smem_optin = ('''static int m32x_q_smem_optin() {
''' + _dd_blk011 + '''}''')
_cuda_fd32p_smem_optin = ('''static int fd32p_smem_optin() {
''' + _dd_blk011 + '''}''')
_cuda_sts128 = '''__device__ __forceinline__ void sts128(u32 a, u32 x, u32 y, u32 z, u32 w) {
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory"); }'''
_cuda_lds128s = '''__device__ __forceinline__ uint4 lds128s(u32 a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}'''
_cuda_ldg_b = '''__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
uint4 v;
asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}'''
_cuda_prmt = '''__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}'''
_cuda_smallm2_p98_trig = ('''__device__ __forceinline__ void smallm2_p98_trig() {
''' + _dd_blk073 + '''}''')
_cuda_unpack_hi = '''__device__ __forceinline__ u32 unpack_hi(u32 w) {
u32 r; asm("{.reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, hi;}" : "=r"(r) : "r"(w)); return r; }'''
_cuda_unpack_lo = '''__device__ __forceinline__ u32 unpack_lo(u32 w) {
u32 r; asm("{.reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(r) : "r"(w)); return r; }'''
_cuda_lds64 = '''__device__ __forceinline__ uint2 lds64(u32 a) {
uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }'''
_cuda_to_e4m3x2 = '''__device__ __forceinline__ u16 to_e4m3x2(float lo, float hi) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }'''
_cuda_pack_bf16 = '''__device__ __forceinline__ u32 pack_bf16(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }'''
_cuda_pack_f16 = '''__device__ __forceinline__ u32 pack_f16(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }'''
_cuda_prmt_2 = '''__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}'''
_cuda_pdl_launch = '''__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}'''
_cuda_ldg_ncf = '''__device__ __forceinline__ float ldg_ncf(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }'''
_cuda_round_bf16 = '''__device__ __forceinline__ float round_bf16(float x) { u16 b; asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x)); return bf2f(b); }'''
_cuda_ldg_nc64 = '''__device__ __forceinline__ i64 ldg_nc64(const i64* p) { i64 v; asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(p)); return v; }'''
_cuda_st_ldf = '''__device__ __forceinline__ float st_ldf(const float* p) {
float v; asm volatile("ld.global.f32 %0,[%1];" : "=f"(v) : "l"(p)); return v;
}'''
_cuda_ldg_nc = '''__device__ __forceinline__ int ldg_nc(const int* p) { int v; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }'''
_cuda_packed_types = '''typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8; typedef long long i64;
typedef unsigned long long u64;
'''
_cuda_pdl_wait = '''__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}'''
_cuda_pdl_prefetch = '''__device__ __forceinline__ void pdl_prefetch(const void* p) {
asm volatile("prefetch.global.L2 [%0];" :: "l"(p) : "memory");
}'''
_cuda_cl_arrive_relaxed = '''__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }'''
_cuda_rcpf = '''__device__ __forceinline__ float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }'''
_cuda_ex2 = '''__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }'''
_cuda_cl_rank = '''__device__ __forceinline__ u32 cl_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }'''
_cuda_device_header = '''#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
'''
_cuda_unsigned_types = '''typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
'''
_cuda_pybind_header = '''#include <pybind11/pybind11.h>
#include <stdint.h>
'''

# okc: problem=muse_decode_layer

def _cuda_variant(base, changes):
  for old, new in changes:
    assert base.count(old) == 1
    base = base.replace(old, new, 1)
  return base

def _cuda_rename(base, replacements):
  for old, new in replacements:
    base = base.replace(old, new)
  return base

def _source_qkv16_names(source):
  return source.replace('qkv16_', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_')

def _source_pool32_names(source):
  return source.replace('pool32_', 'r3_pool32_pooler_d9_cap2_a_m32x_')

def _source_qkv5_names(source):
  return source.replace('qkv5_', 'qs_literal_owner5_decode5_')

def _source_cpssm_names(source):
  return source.replace('cpssm_', 'dd_cap2_b_cpssm_')

_src_segment = ('''template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
const int start_, const int end_, const int seq_, const int n_keys_,
const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
const bool skip_init_ = false) {
#if OKC_UARGS
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
#else
#define UNI(x) (x)
#endif
const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
constexpr bool ONE = !FLAT && (MODE & 4) != 0;
const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
constexpr int NT = Cfg<L, FLAT>::NT;
constexpr int STAGES = Cfg<L, FLAT>::STAGES;
constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr bool WS = Cfg<L, FLAT>::WS;
const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
const int g = lane >> 2, tig = lane & 3;
const int split = first ? 0 : 1;
const int pairs = p.Hkv >> 1;
const int bp = b * pairs + pair;
const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
if constexpr (WS) {
constexpr int NP = Cfg<L, FLAT>::NP;
constexpr int PR = NP / 8;
constexpr int PK = TILE / PR;
if (!CONT && !skip_init_) {
if (ROLE == 2 && tid == 0) {
for (int st = 0; st < STAGES; ++st) {
mbar_init_n(&S.full[st], NP);
mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));
}
if constexpr (PTR) {
for (int k = 0; k < 2; ++k) {
mbar_init_n(&S.vtf[k], NP);
mbar_init_n(&S.vte[k], NT / 32);
}
mbar_init_n(&S.qdone, NT / 32);
}
mbar_fence_init();
}
      __syncthreads();
}
if constexpr (ROLE == 1) {
const int q = tid - NT;
if (q == 0) FPRO_STAMP(42);
const int ch = q & 7, r0 = q >> 3;
 const int* ptr = p.page_table + (ix_t)b * p.max_pages;
const int cache_end = min(end, seq);
int pg[PK];
#if OKC_PFAST
static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread\'s rows");
const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
#endif
constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
constexpr int PS = 4, PD = 3;
int pgb = 0;
if constexpr (TMAPG_ON) {
if constexpr (OKC_PGCONT) {
pgb = S.pgc;
} else {
if (q == 0) {
for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
mbar_fence_init();
}
asm volatile("bar.sync 2, %0;\\n" ::"n"(NP) : "memory");
}
}
const long long pt_total = (long long)p.B * p.max_pages;
const long long pt_lim = (pt_total + 3) & ~3LL;
auto fetch_pages = [&](int x) {
if (q == 0 && x < ntiles) {
const int slot = (pgb + x) % PS;
const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
const long long w0 = e0 & ~3LL;
const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
const int bytes = (int)(w1 - w0) * 4;
mbar_expect_tx(&S.pbar[slot], bytes);
 bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
}
};
if constexpr (TMAPG_ON) {
for (int x = 0; x < PD; ++x) fetch_pages(x);
}
auto load_pages_t = [&](int x, int* dst) {
const int slot = (pgb + x) % PS;
mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
const int fp = (start + x * TILE) >> p.lp;
const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int pos = start + x * TILE + r0 + PR * k;
dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
}
};
auto load_pages = [&](int x, int* dst) {
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int pos = start + x * TILE + r0 + PR * k;
dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
}
};
if constexpr (!TMAPG_ON) load_pages(0, pg);
if (OKC_FPRO >= 2 && q == 0) {
asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
volatile int sink = pg[0] + pg[PK - 1];
(void)sink;
FPRO_STAMP(45);
}
auto ptr_transpose = [&](int y) {
if constexpr (PTR) {
const int sty = (tb + y) % STAGES;
if (y == 0) {
mbar_wait_full(&S.qdone, 0);
for (int e = q; e < 4 * 32; e += NP)
*reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
}
mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);
const int t0 = start + y * TILE;
const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
if (nlo < nhi) {
for (int e = q; e < (nhi - nlo) * 8; e += NP) {
const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
*reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
*reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
asm volatile("bar.sync 2, %0;\\n" ::"n"(NP) : "memory");
}
if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);
const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
const int pr0 = (pvw >= 4) ? 1 : 0;
const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
for (int g2 = 0; g2 < 2; ++g2) {
const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
*reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
*reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
}
}
}
fence_proxy_async();
mbar_arrive(&S.vtf[y & 1]);
}
};
PROF_INIT
for (int x = 0; x < ntiles; ++x) {
const int st = (tb + x) % STAGES;
int pgn[PK];
if constexpr (TMAPG_ON) {
fetch_pages(x + PD);
load_pages_t(x, pg);
} else {
load_pages(x + 1, pgn);
}
PROF_MARK(2);
if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
PROF_MARK(0);
if (x == 0 && q == 0) FPRO_STAMP(46);
const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
#if OKC_PFAST
if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
for (int k = 0; k < PK; ++k) {
const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
}
} else
#endif
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int r = r0 + PR * k;
const int pos = start + x * TILE + r;
const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
if (pos < cache_end) {
#if OKC_OFF32
if (p.off32) {
const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
cp_async16(kb + so, p.k_cache + off, 16);
cp_async16(vb + so, p.v_cache + off, 16);
} else
#endif
{
const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
cp_async16(kb + so, p.k_cache + off, 16);
cp_async16(vb + so, p.v_cache + off, 16);
}
} else if (pos >= end) {
cp_async16_zero(kb + so, p.k_cache);
cp_async16_zero(vb + so, p.v_cache);
}
}
cp_async_mbar_arrive(&S.full[st]);
if (x == 0 && q == 0) FPRO_STAMP(43);
if constexpr (PTR) {
if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
}
PROF_MARK(1);
PROF_TILE;
if constexpr (TMAPG_ON) {
asm volatile("bar.sync 2, %0;\\n" ::"n"(NP) : "memory");
} else {
#pragma unroll
for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
}
}
if constexpr (PTR) {
for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
}
if constexpr (TMAPG_ON && OKC_PGCONT) {
if (q == 0) S.pgc = pgb + ntiles;
}
PROF_DUMP;
if constexpr (!CONT) {
cp_wait<0>();
        __syncthreads();
}
return true;
}
}
if constexpr (ROLE != 1) {
const int prow = tid >> 1, phalf = tid & 1;
 const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
const int part = tid & 7;
const int cchunk = tid & 7, crow0 = tid >> 3;
constexpr int RPP = NT / 8;
auto issue_kv = [&](int x, bool with_new) {
const int st = x % STAGES;
const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
bool generic = false;
#if OKC_TMA
const int nv = max(0, min(TILE, min(end, seq) - (start + x * TILE)));
if (p.tma) {
if (tid == 0) mbar_expect_tx(&S.mbar[st], nv * 2 * ROWB);
if (tid < nv) {
const int pos = start + x * TILE + tid;
const int row = (idxs[tid] << p.lp) + (pos & (p.P - 1));
tma_row(S.k + st * STAGE_BYTES + tid * ROWB, &p.tk, pair * 128, row, &S.mbar[st]);
tma_row(S.v + st * STAGE_BYTES + tid * ROWB, &p.tv, pair * 128, row, &S.mbar[st]);
}
}
#endif
#if OKC_BRFREE && !OKC_TMA
{
const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
const int t0x = start + x * TILE;
auto rows = [&](auto o32) {
''' + _dd_blk084 + '''const int pos = t0x + r;
const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
const bool cached = pos < end && pos < seq;
const bool issue = cached || pos >= end;
const bool fresh = with_new && !cached && pos < end;
const int ix = idxs[r];
const uint8_t* ks;
const uint8_t* vs;
if constexpr (decltype(o32)::value) {
const uint32_t off = ((((uint32_t)ix << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
ks = p.k_cache + off;
vs = p.v_cache + off;
} else {
const int64_t off = (((int64_t)ix << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + cchunk * 16;
ks = p.k_cache + off;
vs = p.v_cache + off;
}
if (issue) {
cp_async16(kst + so, cached ? ks : p.k_cache, cached ? 16 : 0);
cp_async16(vst + so, cached ? vs : p.v_cache, cached ? 16 : 0);
}
if (fresh) {
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + so) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + so) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
generic = true;
}
}
};
#if OKC_OFF32
if (p.off32) rows(std::true_type{});
else
#endif
rows(std::false_type{});
if (L == 8 && generic) fence_proxy_async();
return;
}
#endif
#if OKC_PFASTPR && OKC_OFF32 && !OKC_TMA
if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
''' + _dd_blk084 + '''const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
cp_async16(kst + so, p.k_cache + off, 16);
cp_async16(vst + so, p.v_cache + off, 16);
}
return;
}
#endif
''' + _dd_blk084 + '''const int pos = start + x * TILE + r;
const int sw = ((cchunk ^ (r & 7)) << 4);
uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
if (pos < end && pos < seq) {
#if OKC_TMA
if (p.tma) continue;
#endif
#if OKC_OFF32
if (p.off32) {
const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
cp_async16(smem_u32(dk), p.k_cache + off, 16);
cp_async16(smem_u32(dv), p.v_cache + off, 16);
} else
#endif
{
const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
cp_async16(smem_u32(dk), p.k_cache + off, 16);
cp_async16(smem_u32(dv), p.v_cache + off, 16);
}
} else if (pos < end) {
if (with_new) {
*reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
*reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
generic = true;
}
} else {
*reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
}
}
if (L == 8 && generic) fence_proxy_async();
};
auto issue_idx = [&](int y) {
#if OKC_BRFREE
const int pos = start + y * TILE + prow;
const bool val = pos < end && pos < seq;
if (phalf == 0 && prow < TILE && y < ntiles)
cp_async4z(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), val ? pt_row + (pos >> p.lp) : pt_row, val ? 4 : 0);
#else
if (phalf == 0 && prow < TILE && y < ntiles) {
const int pos = start + y * TILE + prow;
if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
}
#endif
};
auto ws_patch = [&](int i, int st) {
''' + _dd_blk002 + '''};
auto ws_acquire = [&](int i, int st) {
mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
''' + _dd_blk002 + '''};
#if OKC_TMA
if (p.tma && tid == 0) {
for (int st = 0; st < STAGES; ++st) mbar_init(&S.mbar[st]);
mbar_fence_init();
}
#endif
int tidL = tid, partL = part;
constexpr int QPASS = L * 16 / RPP;
const bool has_new = end > seq;
constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
(!FLAT || OKC_PV8FLAT);
constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
#if OKC_PDLKV
if (__builtin_expect(p.pdlf != 0, 0)) {
if constexpr (!WS) {
#pragma unroll
for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
}
if (tid < 8) cp_async16(smem_u32(&S.ifreq[tid * 4]), p.inv_freq + tid * 4, 16);
else if (tid == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
else if (tid == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tid == 10)
cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
else if (tid >= 16 && tid < 16 + L) {
const int jj = tid - 16;
 asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
}
cp_commit();
cp_wait<0>();
csync<WS, NT>();
DBG(1);
if constexpr (!WS) {
constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
#pragma unroll 1
''' + _dd_blk148 + '''DBG(8);
pdl_wait();
if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
#pragma unroll
for (int ps = 0; ps < QPASS; ++ps) {
const int rr = ps * RPP + (tid >> 3);
const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + (rr >> 4)) * p.ld_qkv + (16 * pair + (rr & 15)) * 64 + (tid & 7) * 8));
*reinterpret_cast<uint4*>(&S.qst()[rr * 64 + (tid & 7) * 8]) = v;
}
if (has_new) {
#pragma unroll
for (int ps = 0; ps < KPASS; ++ps) {
const int rr = ps * RPP + (tid >> 3);
if (rr < L * 4) {
const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + (tid & 7) * 8;
*reinterpret_cast<uint4*>(&S.kvst[rr * 64 + (tid & 7) * 8]) =
__ldcg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col));
}
}
}
if (split == 0 && (FLAT || !M_CL)) {
tfor<L * 16, NT>(tid, [&](int e) {
''' + _dd_blk128 + '''} else
#endif
{
if constexpr (!WS) {
#pragma unroll
for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
}
cp_commit();
if (OKC_LATETID && !WS && (MODE & 8)) {
asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
partL = tidL & 7;
}
pdl_wait();
if (tid == 0) FPRO_STAMP(44);
tfor<L * 16 * 8, NT>(tidL, [&](int e) {
const int rr = e >> 3, ch = e & 7;
const int j = rr >> 4, hh = rr & 15;
cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
});
if (has_new) {
tfor<L * 4 * 8, NT>(tidL, [&](int e) {
const int rr = e >> 3, ch = e & 7;
const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
});
}
if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)
cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
else if (tidL >= 16 && tidL < 16 + L) {
const int jj = tidL - 16;
 asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
}
cp_commit();
if (split == 0 && (FLAT || !M_CL)) {
tfor<L * 16, NT>(tidL, [&](int e) {
''' + _dd_blk128 + '''cp_wait<IDXF ? 1 : 0>();
csync<WS, NT>();
if constexpr (!FLAT && (MODE & 8) != 0) {
if (seq_real_ != seq) {
cp_wait<0>();
      __syncthreads();
return false;
}
}
DBG(1);
if constexpr (!WS) {
constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
bool one = false;
#if OKC_ONETILE && OKC_OFF32 && !OKC_TMA
if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
one = true;
const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
const int cend = min(end, seq);
''' + _dd_blk084 + '''const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
if constexpr (OKC_ONEPRED) {
const int pr = start + r;
const bool cached = !OKC_ONENEW || pr < cend;
const bool doit = cached || pr >= end;
const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
} else if (!OKC_ONENEW || start + r < cend) {
const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
cp_async16(kst + so, p.k_cache + off, 16);
cp_async16(vst + so, p.v_cache + off, 16);
} else if (start + r >= end) {
cp_async16_zero(kst + so, p.k_cache);
cp_async16_zero(vst + so, p.v_cache);
}
}
#pragma unroll
for (int k = 0; k < STAGES - 1; ++k) cp_commit();
}
#endif
if (!one) {
#if OKC_PREUNR
#pragma unroll
#else
#pragma unroll 1
#endif
''' + _dd_blk148 + '''}
DBG(8);
}
if constexpr (IDXF) {
cp_wait<STAGES - 1>();
csync<WS, NT>();
}
if (p.rope) {
tfor<L * 32, NT>(tidL, [&](int e) {
const int j = e >> 5, i = e & 31;
const float ang = (float)(seq + j) * S.ifreq[i];
float sv, cv;
#if OKC_FASTSC
const float kq = rintf(ang * 0.15915493667125702f);
float rr = fmaf(-kq, 6.25f, ang);
rr = fmaf(-kq, 0.03318530693650246f, rr);
rr = fmaf(-kq, 2.430837753308879e-10f, rr);
__sincosf(rr, &sv, &cv);
#else
sincosf(ang, &sv, &cv);
#endif
S.cs[e] = cv;
S.sn[e] = sv;
});
}
csync<WS, NT>();
DBG(9);
const float kscale = S.scl[0], vscale = S.scl[1];
const float sl2 = p.scale_log2 * kscale;
if constexpr (QDIR && OKC_QP16) {
constexpr int RP4 = NT / 4;
constexpr int QP4 = L * 16 / RP4;
const int q4 = tidL & 3;
#pragma unroll
for (int ps = 0; ps < QP4; ++ps) {
const int rr = ps * RP4 + (tidL >> 2);
const int j = rr >> 4, hh = rr & 15;
const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
float x[16];
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 fa = __bfloat1622float2(ha[e]);
const float2 fb = __bfloat1622float2(hb[e]);
x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 16; ++e) x[e] *= r;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 8; ++e) {
const int i = q4 * 8 + e;
const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
''' + _dd_blk120 + '''const int hk4 = hh >> 3, gg4 = hh & 7;
const int r4 = j * 8 + gg4, kb = q4 * 16;
*reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
}
} else
#if OKC_QROLL
#pragma unroll 1
#else
#pragma unroll
#endif
for (int ps = 0; ps < QPASS; ++ps) {
const int rr = ps * RPP + (tidL >> 3);
const int j = rr >> 4, hh = rr & 15;
const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
float x[8];
''' + _dd_blk100 + '''const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= r;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int i = partL * 4 + e;
const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
''' + _dd_blk120 + '''uint4 qw;
uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
const int hk = hh >> 3, gg = hh & 7;
if constexpr (QDIR) {
const int r = j * 8 + gg, kb = partL * 8;
*reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
continue;
}
#pragma unroll
for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
if constexpr (WS) {
*reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
} else {
uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
*reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
}
}
if constexpr (QDIR) fence_proxy_async();
DBG(10);
if (has_new) {
#pragma unroll
for (int ps = 0; ps < KPASS; ++ps) {
const int rr = ps * RPP + (tidL >> 3);
const bool live = rr < L * 4;
const int kind = rr / (2 * L);
const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
float x[8];
const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
''' + _dd_blk100 + '''float sc;
if (kind == 0) {
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= r;
if (p.rope && live) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int i = partL * 4 + e;
const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
''' + _dd_blk120 + '''sc = __fdividef(1.f, kscale);
} else {
sc = __fdividef(1.f, vscale);
}
if (live) {
uint32_t w0 = 0, w1 = 0;
#pragma unroll
for (int e = 0; e < 4; ++e) {
w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
}
uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
*reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
const int pos = seq + jj;
if (pos >= start && pos < end) {
const int64_t row = S.cloc[jj];
uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
*reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
}
}
}
}
csync<WS, NT>();
DBG(11);
if (!WS && has_new) {
for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
const int st = x % STAGES;
''' + _dd_blk084 + '''const int pos = start + x * TILE + r;
if (pos >= seq && pos < end) {
const int sw = ((cchunk ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
}
}
}
if (L == 8) fence_proxy_async();
}
if constexpr (!FLAT && OKC_FINWARM) {
if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
}
DBG(2);
constexpr int MT = 1;
constexpr int NROW = (L == 1) ? 1 : 2;
constexpr bool S2 = Cfg<L, FLAT>::S2;
constexpr bool F2 = Cfg<L, FLAT>::F2;
const int sid = (S2 || F2) ? (warp >> 3) : 0;
const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
: ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));
const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
: ((L == 1) ? (warp >> 1) : (warp & 3));
const int wgi = (S2 || F2) ? 2 * sid + hk : hk;
float o[MT][8][4];
''' + _dd_blk136 + '''for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
float m_r[NROW], l_r[NROW];
#pragma unroll
for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);
if constexpr (L == 1) {
uint32_t qa[4][2];
{
const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
}
PROF_INIT
for (int i = 0; i < ntiles; ++i) {
if constexpr (WS) {
if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
PROF_MARK(0);
if (i == 0) DBG(12);
} else {
cp_wait<STAGES - 2>();
#if OKC_TMA
if (p.tma) mbar_wait(&S.mbar[i % STAGES], (i / STAGES) & 1);
#endif
      __syncthreads();
PROF_MARK(0);
if (i == 0) DBG(12);
''' + _dd_blk085 + '''PROF_MARK(1);
}
#if OKC_NOCOMPUTE
if constexpr (WS) { __syncwarp(); if (lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]); }
continue;
#endif
const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
const int t0 = start + i * TILE;
const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
float s[4][4];
uint32_t kw[4][4];
#pragma unroll
for (int nt = 0; nt < 4; ++nt) {
const int key = 32 * wsub + 8 * nt + g;
const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
}
#pragma unroll
for (int nt = 0; nt < 4; ++nt) {
float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int h = 0; h < 2; ++h) {
mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
}
s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
}
PROF_MARK(2);
if (!interior) {
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
if (pos >= end) s[nt][e] = -INFINITY;
}
}
float mx = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
#if OKC_LAZY1
if (__any_sync(0xffffffffu, (m_r[0] == -INFINITY) || (mx > m_r[0] + 8.f))) {
const float mq = quad_max(mx);
const float nd = (m_r[0] == -INFINITY) ? mq : fmaxf(mq, m_r[0]);
if (m_r[0] != -INFINITY && nd != m_r[0]) {
const float alpha = ex2(m_r[0] - nd);
l_r[0] *= alpha;
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
}
m_r[0] = nd;
}
const float m_new = m_r[0];
if (m_new != -INFINITY) {
''' + _dd_blk138 + '''l_r[0] += ls;
#else
mx = quad_max(mx);
const float m_new = fmaxf(m_r[0], mx);
if (m_new != -INFINITY) {
const float alpha = ex2(m_r[0] - m_new);
m_r[0] = m_new;
''' + _dd_blk138 + '''if constexpr (ONE) {
l_r[0] = ls;
} else {
l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
}
#endif
#pragma unroll
for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {
uint32_t b0[8], b1[8];
load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
}
}
if constexpr (WS) {
__syncwarp();
if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
}
PROF_MARK(3);
PROF_TILE;
if (i == 0) DBG(13);
#if OKC_SEGDBG
if (p.dbg && tid == 0 && (i & 15) == 15) {
const int cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
const int n = S.dbgn;
if (n < 16) {
p.dbg[cta * DBGSTRIDE + 32 + n] = gtime();
p.dbg[cta * DBGSTRIDE + 48 + n] = (long long)b * 1000000 + start + (i + 1) * TILE;
S.dbgn = n + 1;
}
}
#endif
}
PROF_DUMP;
pdl_launch_dependents();
} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint8_t* V16 = S.kvq;
const uint32_t v16_base = smem_u32(V16) + hk * 8192;
uint32_t qa8[2][4];
if constexpr (!QDIR) {
const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
const int r0 = 16 * wsub + g, r1 = r0 + 8;
const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
}
}
if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {
#pragma unroll
for (int ks = 0; ks < 2; ++ks)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int kb = 32 * ks + 16 * hf + 4 * tig;
*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
qa8[ks][2 * hf];
*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
qa8[ks][2 * hf + 1];
}
fence_proxy_async();
}
if constexpr (PTR) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.qdone);
}
}
float cr[2] = {0.f, 0.f};
const float ssc = OKC_Q8RAW ? sl2 : 1.f;
const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
float thr[2] = {0.f, 0.f};
float lacc[4] = {0.f, 0.f, 0.f, 0.f};
bool first = true;
if constexpr (OKC_OZF) {
float* oz = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
const uint32_t ONES = 0x3C003C00u;
const int ckey = tid >> 2, cq = tid & 3;
constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
const int vr0 = (vw >= 4) ? 1 : 0;
const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
const int stj = lane & 7, stm = lane >> 3;
const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);
constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
!PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
!(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
int st_c = tb % STAGES;
uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
#if OKC_DSHFL
const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
#else
const uint64_t qdesc0 = desc_sw64(smem_u32(S.q8s) + hk * 4096);
const uint64_t kdesc0 = desc_sw128(smem_u32(S.k) + hk * 64);
#endif
const uint32_t vsrc0 = smem_u32(S.v);
uint8_t* vtb_c = S.kvq + hk * 4608;
const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
const int i_new = seq > start ? (seq - start) / TILE : 0;
uint32_t i_lo = 0, i_span = 0;
if constexpr (OKC_IRANGE) {
const int a = (lo_all - start + TILE - 1) / TILE;
const int z = hi_all - (TILE - 1) - start;
const int bz = z >= 0 ? z / TILE : -1;
i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
}
uint32_t r_lo = 0x7fffffffu, r_span = 0u;
if constexpr (OKC_RARE && WS && ADDR) {
const int hi2 = min(end - 1, seq - 1);
const int a = (lo_all - start + TILE - 1) / TILE;
const int z = hi2 - (TILE - 1) - start;
const int bz = z >= 0 ? z / TILE : -1;
r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
}
PROF_INIT
constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
if constexpr (TURN && OKC_TURN == 1) {
if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);
}
int i_cur = 0, cnt2 = 0;
if constexpr (F2) {
if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
csync<WS, NT>();
if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
wgsync(wgi);
i_cur = S.nxt[wgi][0];
}
const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);
#pragma unroll (UNR8)
for (int jj = 0; jj < nit; ++jj) {
const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);
if (F2 && i >= ntiles) break;
if constexpr (F2) {
if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
const int st0 = (tb + i) % STAGES;
mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);
const int t0n = start + i * TILE;
const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
if (nlo < nhi) {
for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
*reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
fence_proxy_async();
wgsync(wgi);
}
PROF_MARK(0);
} else if constexpr (WS) {
bool patched;
if constexpr (ADDR) {
mbar_wait_full(&S.full[st_c], ph_c);
if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
else patched = (i >= i_new) && ws_patch(i, st_c);
} else if constexpr (OKC_INEW) {
mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
} else {
patched = ws_acquire(i, (tb + i) % STAGES);
}
if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
PROF_MARK(0);
if (i == 0) DBG(12);
} else if constexpr (S2) {
cp_wait<2>();
      __syncthreads();
PROF_MARK(0);
if (jj == 0) DBG(12);
if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
issue_idx(2 * jj + 2 * STAGES - 2);
cp_commit();
if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
issue_idx(2 * jj + 2 * STAGES - 1);
cp_commit();
PROF_MARK(1);
if (i >= ntiles) continue;
} else {
if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();
#if OKC_TMA
if (p.tma) mbar_wait(&S.mbar[i % STAGES], (i / STAGES) & 1);
#endif
      __syncthreads();
PROF_MARK(0);
if (i == 0) DBG(12);
if constexpr (!OKC_QKFIRST) {
''' + _dd_blk085 + '''}
PROF_MARK(1);
}
const int st = ADDR ? st_c : (tb + i) % STAGES;
const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {
wgmma_wait<0>();
float* od = &o[0][0][0];
''' + _dd_blk030 + '''''' + _dd_blk103 + '''float s[32];
wgmma_fence();
if constexpr (PV8 && OKC_QSS && ADDR) {
#if OKC_DSHFL
const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
#else
const uint64_t kd = kdesc0 + (uint64_t)(st * (STAGE_BYTES >> 4));
if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 2, kd + 2, 1);
#endif
} else if constexpr (PV8 && OKC_QSS) {
const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
} else {
wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
}
wgmma_commit();
if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {
''' + _dd_blk085 + '''}
if constexpr (PV8 && FLAT && OKC_PVW1) {
wgmma_wait<1>();
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
float* od0 = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);
const uint32_t v16b = smem_u32(V16t) + hk * 8192;
uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
if constexpr (PV8 && !PTR) {
if (F2 ? cnt2 == 0 : jj == 0) {
const int wt = tid & 127;
*reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
make_uint2(0x38383838u, 0x38383838u);
}
}
if constexpr (PTR) {
} else if constexpr (PV8) {
const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);
if constexpr (STSM_ON) {
stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
prmt(r2, r3, vsel1));
} else {
#pragma unroll
for (int g2 = 0; g2 < 2; ++g2) {
const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
*reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
*reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
}
}
}
if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN) fence_proxy_async();
} else {
const uint8_t* V = S.v + st * STAGE_BYTES;
const bool dec = WS && OKC_WGDEC;
const int wt = tid & 127;
const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
const int hd = c >> 2, fc = (c & 3) * 2;
const int ckey = vkey;
const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
*reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
*reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
}
if (OKC_PVW) fence_proxy_async();
}
if constexpr (PTR) {
} else if (LSYNC || LSYNCN) {
} else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);
else csync<WS, NT>();
PROF_MARK(2);
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(s[e]);
if constexpr (PV8) {
''' + _dd_blk103 + '''if constexpr (WS) {
if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
}
if constexpr (PTR) {
if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
}
PROF_MARK(3);
const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
const int t0 = start + i * TILE;
const bool interior = OKC_XP_NOMASK || common_t ||
(OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
''' + _dd_blk107 + '''for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 8 * nt + 2 * tig + e;
#if OKC_XP_MASKRO
if (pos < vlo || pos > vhi) asm volatile("" ::"f"(s[4 * nt + 2 * hf + e]));
#else
if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
#endif
}
}
}
#if OKC_PROF && OKC_PROFDEP
{
float t = __shfl_sync(0xffffffffu, fmaxf(s[0], s[31]), 0);
asm volatile("" ::"f"(t) : "memory");
PROF_MARK(3);
}
#endif
constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
const bool chk = PCHK && !first;
float mlo = -INFINITY, mhi = -INFINITY;
if (!chk) {
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
}
}
#if OKC_LAZYMAX
if (!OKC_RAWTHR && !chk) {
mlo *= ssc;
mhi *= ssc;
}
#else
mlo = quad_max(mlo) * ssc;
mhi = quad_max(mhi) * ssc;
#endif
float dlo, dhi;
if (first) {
if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
dlo = (mlo == -INFINITY) ? 0.f : mlo;
dhi = (mhi == -INFINITY) ? 0.f : mhi;
cr[0] = dlo; cr[1] = dhi;
if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
first = false;
} else {
dlo = cr[0]; dhi = cr[1];
if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
: (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#if !OKC_XP_NORESC
''' + _dd_blk031 + '''#endif
cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
}
}
PROF_MARK(4);
if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);
if constexpr (TURN && OKC_TURN == 2) {
if (hk == 1 && jj == 0) bar_sync_n(6, 256);
}
#if OKC_PROF && !OKC_PROFPV8
''' + _dd_blk043 + '''#pragma unroll
for (int ks = 0; ks < 4; ++ks)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[ks][e]));
PROF_MARK(5);
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
''' + _dd_blk071 + '''ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(o[0][2 * dp], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0a, b1a);
mma_f16(o[0][2 * dp + 1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0b, b1b);
}
mma_f16(lacc, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], ONES, ONES);
}
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(o[0][t][e]));
PROF_MARK(6);
}
#else
if constexpr (PV8) {
constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
!TURN && !PTR;
if constexpr (PK2) {
auto pack2 = [&]() {
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* sv = s + 16 * kk;
pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
}
};
pack2();
if (chk) {
constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
(pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
if (__any_sync(0xffffffffu, ov != 0u)) {
float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
}
''' + _dd_blk137 + '''''' + _dd_blk031 + '''cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
pack2();
}
}
float* odk = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
if constexpr (LSYNC) {
fence_proxy_async();
wgsync(wgi);
}
wgmma_fence();
if constexpr (ADDR) {
wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
} else {
wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
}
wgmma_commit();
}
#pragma unroll
for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
const float* sv = s + 16 * kk;
#if OKC_EXH8
pa[kk][0] = ex2_e4m3x4_h(fmaf(sv[0], ssc, -dlo), fmaf(sv[1], ssc, -dlo), fmaf(sv[4], ssc, -dlo), fmaf(sv[5], ssc, -dlo));
pa[kk][1] = ex2_e4m3x4_h(fmaf(sv[2], ssc, -dhi), fmaf(sv[3], ssc, -dhi), fmaf(sv[6], ssc, -dhi), fmaf(sv[7], ssc, -dhi));
pa[kk][2] = ex2_e4m3x4_h(fmaf(sv[8], ssc, -dlo), fmaf(sv[9], ssc, -dlo), fmaf(sv[12], ssc, -dlo), fmaf(sv[13], ssc, -dlo));
pa[kk][3] = ex2_e4m3x4_h(fmaf(sv[10], ssc, -dhi), fmaf(sv[11], ssc, -dhi), fmaf(sv[14], ssc, -dhi), fmaf(sv[15], ssc, -dhi));
continue;
#endif
#if OKC_XP_NOEXP
#define ex2(x) (x)
#endif
#if OKC_EXPPOLY > 0
#define EXQ(x, q) ((q) < OKC_EXPPOLY ? ex2_poly(x) : ex2(x))
#else
#define EXQ(x, q) ex2(x)
#endif
bool rchk = chk;
#pragma unroll 1
for (;;) {
pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
if constexpr (!PCHK) break;
else {
if (!rchk) break;
{
constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
if (!__any_sync(0xffffffffu, ov != 0u)) break;
{
float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
''' + _dd_blk137 + '''if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {
wgmma_wait<0>();
float* odw = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
''' + _dd_blk031 + '''cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
rchk = false;
}
}
}
}
#undef EXQ
#if OKC_XP_NOEXP
#undef ex2
#endif
if constexpr (PVSPLIT) {
float* od = &o[0][0][0];
if constexpr (LSYNCN) {
if (kk == 0) {
fence_proxy_async();
wgsync(wgi);
}
}
if (kk == 0) {
''' + _dd_blk030 + '''}
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
wgmma_fence();
if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
wgmma_commit();
}
}
if constexpr (TURN && OKC_TURN == 1) {
if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
}
if constexpr (TURN && OKC_TURN == 2) {
if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
}
float* od = &o[0][0][0];
if constexpr (PVSPLIT) {
if constexpr (OKC_PVSPLIT == 1) {
wgmma_wait<0>();
''' + _dd_blk030 + '''''' + _dd_blk103 + '''} else {
''' + _dd_blk030 + '''#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);
wgmma_fence();
if constexpr (ADDR) {
wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
} else {
const uint32_t vtaddr = smem_u32(vtb);
wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
}
wgmma_commit();
if (OKC_PV8SYNC) {
wgmma_wait<0>();
''' + _dd_blk030 + '''}
}
} else {
#if OKC_PVW
''' + _dd_blk043 + '''float* od = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
wgmma_fence();
#pragma unroll
for (int ks = 0; ks < 4; ++ks)
wgmma_m64n64k16_f16_tb(od, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], desc_sw128(v16b + ks * 2048));
wgmma_commit();
#pragma unroll
for (int ks = 0; ks < 4; ++ks) mma_f16(lacc, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], ONES, ONES);
}
PROF_MARK(5);
#else
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
''' + _dd_blk071 + '''ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
}
mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
}
#endif
}
PROF_MARK(5);
#endif
PROF_TILE;
if (i == 0) DBG(13);
if constexpr (F2) {
i_cur = S.nxt[wgi][(cnt2 + 1) & 1];
++cnt2;
}
#if OKC_YIELD > 0
if constexpr (FLAT && WS) {
if (blockIdx.x * 2 < gridDim.x) __nanosleep(OKC_YIELD);
}
#endif
if constexpr (ADDR) {
if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
vdesc_c ^= vdesc_x;
}
}
PROF_DUMP;
pdl_launch_dependents();
if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
wgmma_wait<0>();
if constexpr (PV8) {
''' + _dd_blk103 + '''{
float* od = &o[0][0][0];
''' + _dd_blk030 + '''}
}
m_r[0] = first ? -INFINITY : cr[0];
m_r[1] = first ? -INFINITY : cr[1];
l_r[0] = 0.25f * lacc[0];
l_r[1] = 0.25f * lacc[2];
if constexpr (F2) {
csync<WS, NT>();
float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
if (sid == 1) {
xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
}
csync<WS, NT>();
if (sid == 0) {
#pragma unroll
for (int r = 0; r < 2; ++r) {
const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
m_r[r] = mm;
l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
for (int t = 0; t < 8; ++t) {
o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
}
}
}
}
#else
uint8_t* K16 = S.kvq;
uint8_t* V16 = S.kvq + 2 * 64 * 128;
const uint32_t k16_base = smem_u32(K16) + hk * 8192, v16_base = smem_u32(V16) + hk * 8192;
uint32_t qa[4][4];
{
const uint32_t qs = smem_u32((hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES);
const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
const int row = 16 * wsub + (mi & 1) * 8 + rr;
ldsm_x4(qs + row * 128 + (2 * ks + (mi >> 1)) * 16, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]);
}
}
__syncthreads();
float cr[2] = {0.f, 0.f};
float lacc[4] = {0.f, 0.f, 0.f, 0.f};
bool first = true;
const uint32_t ONES = 0x3C003C00u;
const int ckey = tid >> 2, cq = tid & 3;
for (int i = 0; i < ntiles; ++i) {
cp_wait<STAGES - 2>();
    __syncthreads();
''' + _dd_blk085 + '''{
const uint8_t* K = S.k + (i % STAGES) * STAGE_BYTES;
const uint8_t* V = S.v + (i % STAGES) * STAGE_BYTES;
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int c = 2 * cq + u;
const int hd = c >> 2, fc = (c & 3) * 2;
const int src = ckey * ROWB + ((c ^ (ckey & 7)) << 4);
const int dst0 = hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4);
const int dst1 = hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4);
const uint4 kb = lds128(K + src);
const uint4 vb = lds128(V + src);
*reinterpret_cast<uint4*>(K16 + dst0) = make_uint4(cvt2(kb.x), cvt2(kb.x >> 16), cvt2(kb.y), cvt2(kb.y >> 16));
*reinterpret_cast<uint4*>(K16 + dst1) = make_uint4(cvt2(kb.z), cvt2(kb.z >> 16), cvt2(kb.w), cvt2(kb.w >> 16));
*reinterpret_cast<uint4*>(V16 + dst0) = make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
*reinterpret_cast<uint4*>(V16 + dst1) = make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
}
}
    __syncthreads();
const int t0 = start + i * TILE;
const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
#pragma unroll 1
for (int kh = 0; kh < 2; ++kh) {
float s[4][4];
const float ilo = first ? 0.f : -cr[0], ihi = first ? 0.f : -cr[1];
#pragma unroll
for (int nn = 0; nn < 4; ++nn) {
const int nt = 4 * kh + nn;
s[nn][0] = ilo; s[nn][1] = ilo; s[nn][2] = ihi; s[nn][3] = ihi;
const int key = 8 * nt + (lane & 7);
#pragma unroll
for (int h2 = 0; h2 < 2; ++h2) {
uint32_t b0a, b1a, b0b, b1b;
ldsm_x4(k16_base + key * 128 + (((4 * h2 + (lane >> 3)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(s[nn], qa[2 * h2][0], qa[2 * h2][1], qa[2 * h2][2], qa[2 * h2][3], b0a, b1a);
mma_f16(s[nn], qa[2 * h2 + 1][0], qa[2 * h2 + 1][1], qa[2 * h2 + 1][2], qa[2 * h2 + 1][3], b0b, b1b);
}
}
''' + _dd_blk107 + '''for (int nn = 0; nn < 4; ++nn)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 32 * kh + 8 * nn + 2 * tig + e;
if (pos < vlo || pos > vhi) s[nn][2 * hf + e] = -INFINITY;
}
}
}
float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
for (int nn = 0; nn < 4; ++nn) {
mlo = fmaxf(mlo, fmaxf(s[nn][0], s[nn][1]));
mhi = fmaxf(mhi, fmaxf(s[nn][2], s[nn][3]));
}
mlo = quad_max(mlo);
mhi = quad_max(mhi);
if (first) {
const float nlo = (mlo == -INFINITY) ? 0.f : mlo, nhi = (mhi == -INFINITY) ? 0.f : mhi;
cr[0] = nlo; cr[1] = nhi;
#pragma unroll
for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= nlo; s[nn][1] -= nlo; s[nn][2] -= nhi; s[nn][3] -= nhi; }
first = false;
} else if (__any_sync(0xffffffffu, mlo > 8.f || mhi > 8.f)) {
const float dlo = fmaxf(mlo, 0.f), dhi = fmaxf(mhi, 0.f);
const float alo = ex2(-dlo), ahi = ex2(-dhi);
cr[0] += dlo; cr[1] += dhi;
''' + _dd_blk031 + '''#pragma unroll
for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= dlo; s[nn][1] -= dlo; s[nn][2] -= dhi; s[nn][3] -= dhi; }
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const int ks = 2 * kh + kk;
const uint32_t a0 = pack_h2(ex2(s[2 * kk][0]), ex2(s[2 * kk][1]));
const uint32_t a1 = pack_h2(ex2(s[2 * kk][2]), ex2(s[2 * kk][3]));
const uint32_t a2 = pack_h2(ex2(s[2 * kk + 1][0]), ex2(s[2 * kk + 1][1]));
const uint32_t a3 = pack_h2(ex2(s[2 * kk + 1][2]), ex2(s[2 * kk + 1][3]));
''' + _dd_blk071 + '''ldsm_x4_t(v16_base + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
}
mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
}
}
}
m_r[0] = first ? -INFINITY : cr[0];
m_r[1] = first ? -INFINITY : cr[1];
l_r[0] = 0.25f * lacc[0];
l_r[1] = 0.25f * lacc[2];
#endif
}
DBG(3);
bool do_red = true;
if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;
if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
cp_wait<0>();
csync<WS, NT>();
float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
if (wsub == 1) {
xs[0] = m_r[0];
xs[1] = l_r[0];
#pragma unroll
for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
}
csync<WS, NT>();
if (wsub == 0) {
const float m1 = xs[0], l1 = xs[1];
const float mm = fmaxf(m_r[0], m1);
const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
m_r[0] = mm;
l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
for (int t = 0; t < 8; ++t) {
o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
}
} else {
do_red = false;
}
}
if (M_CL) {
cp_wait<0>();
csync<WS, NT>();
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
#pragma unroll 1
for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
if (ph == 1) csync<WS, NT>();
const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
#pragma unroll
for (int r = 0; r < NROW; ++r) {
const int mt = r >> 1, hf = r & 1;
const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
const int row = j * 16 + hk * 8 + g;
const float lsum = quad_sum(l_r[r]);
if (do_red && mine) {
const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
if constexpr (L == 1) {
#pragma unroll
for (int c = 0; c < 2; ++c)
#pragma unroll
for (int t4 = 0; t4 < 8; t4 += 4)
*reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
} else {
#pragma unroll
for (int t = 0; t < 8; ++t) {
float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
*d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
}
}
if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
}
}
}
csync<WS, NT>();
cluster_finish<L>(p, S, b, pair, n_keys, chunk);
return true;
}
if (do_red) {
#pragma unroll
for (int r = 0; r < NROW; ++r) {
const int mt = r >> 1, hf = r & 1;
const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
const int hh = hk * 8 + g;
const float lsum = quad_sum(l_r[r]);
const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
if constexpr (L == 1) {
#pragma unroll
for (int c = 0; c < 2; ++c)
#pragma unroll
for (int t4 = 0; t4 < 8; t4 += 4)
red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
} else if constexpr (OKC_RED4) {
const bool odd = tig & 1;
#pragma unroll
for (int t = 0; t < 8; t += 2) {
const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
}
} else {
#pragma unroll
for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
}
if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
}
}
if (OKC_MRGDBG) DBG(7);
constexpr bool MRG2 = OKC_MERGE2;
const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
csync<WS, NT>();
if (OKC_MRGDBG) DBG(6);
if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
DBG(4);
} else if (!FLAT && M_COOP) {
const int split_idx = (int)blockIdx.x;
 int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
 ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
int R = fdiv_i(L * 16 + nact - 1, nact);
if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
int* flag = p.ws_cnt + 24576 + bp;
int sense;
if (OKC_SENSE2) sense = S.sense;
else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(sense) : "l"(flag) : "memory");
const int mine = end - start;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
if (old + mine == n_keys) {
p.ws_cnt[bp] = 0;
asm volatile("st.release.gpu.global.s32 [%0], %1;\\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(flag) : "memory");
if (v != sense) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0 && OKC_PARITY) {
const int ep = S.sense;
int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
const int mine = end - start;
int old;
if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
else old = atomicAdd(c, mine);
if (old + mine == n_keys) {
p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
p.ws_cnt[24576 + bp] = ep + 1;
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(c) : "memory");
#ifdef OKC_SPINTEST
if (v >= n_keys + 1) break;
#else
if (v >= n_keys) break;
#endif
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0) {
atomicAdd(p.ws_cnt + bp, end - start);
int v;
SPIN_T0;
for (int spin = 0;; ++spin) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
if (v >= n_keys) break;
SPIN_CHECK;
if (OKC_SPINDBG && spin > (1 << 20)) {
printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\\n", blockIdx.x,
blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
break;
}
__nanosleep(64);
}
}
csync<WS, NT>();
DBG(4);
const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
const int part = tid & 7;
#if OKC_FIN1
#pragma unroll 1
for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
#else
for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
#endif
const int rr = rbase + (tid >> 3);
const bool act = rr < r_hi;
const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
''' + _dd_blk001 + '''if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
csync<WS, NT>();
if (tid == 0) {
const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
if (old + 1 == nact) {
p.ws_cnt[bp] = 0;
p.ws_cnt[16384 + bp] = 0;
}
}
}
DBG(5);
} else {
if (tid == 0) {
const int mine = end - start;
int old;
if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
else old = atomicAdd(p.ws_cnt + bp, mine);
S.flag = (old + mine == n_keys);
}
csync<WS, NT>();
DBG(4);
if (S.flag) {
if constexpr (!MRG2) gpu_fence();
DBG(14);
if (p.nc == 1) {
fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
} else
{
const int part = tid & 7;
for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
const int j = rr >> 4, hh = rr & 15;
float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float lsum = 0.f;
const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
ss = oct_sum(ss);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
''' + _dd_blk058 + '''*reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}
}
if (tid == 0) p.ws_cnt[bp] = 0;
DBG(5);
if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
}
}
if constexpr (CONT) csync<WS, NT>();
else __syncthreads();
}
return true;
}
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
const int tid = threadIdx.x;
pdl_wait();
const int G = gridDim.x * gridDim.y * gridDim.z;
const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
int* cnt = p.ws_cnt + 30000;
if constexpr (!OKC_MERGE3) gpu_fence();
csync<WS, NT>();
constexpr bool PAR = OKC_PARITY;
if (tid == 0 && PAR) {
cp_wait<0>();
const int ep = *reinterpret_cast<const volatile int*>(sense_s);
int* ac = p.ws_cnt + 30020 + (ep & 1);
int old;
if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\\n" : "=r"(old) : "l"(ac) : "memory");
else old = atomicAdd(ac, 1);
if (old + 1 == G) {
p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
p.ws_cnt[30022] = ep + 1;
if (OKC_W0ENABLE) {
cnt[2] = 0;
cnt[3] = 0;
for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
}
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(ac) : "memory");
if (v >= G) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0 && OKC_SENSE) {
int sense;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\\n" : "=r"(old) : "l"(cnt) : "memory");
if (old + 1 == G) {
cnt[0] = 0;
asm volatile("st.release.gpu.global.s32 [%0], %1;\\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(cnt + 8) : "memory");
if (v != sense) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0) {
atomicAdd(cnt, 1);
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(cnt) : "memory");
if (v >= G) break;
SPIN_CHECK;
__nanosleep(64);
}
}
csync<WS, NT>();
const int pairs = p.Hkv >> 1;
const int rows = p.B * pairs * L * 16;
const int R = fdiv_i(rows + G - 1, G);
const int r_lo = c * R, r_hi = min(rows, r_lo + R);
const float vscale = __ldg(p.v_scale);
const int part = tid & 7;
for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
const int r = rbase + (tid >> 3);
const bool act = r < r_hi;
const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
const int j = rr >> 4, hh = rr & 15;
const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
''' + _dd_blk001 + '''if (!OKC_SENSE && !PAR) {
csync<WS, NT>();
if (tid == 0) {
const int old = atomicAdd(cnt + 1, 1);
if (old + 1 == G) {
cnt[0] = 0;
cnt[1] = 0;
cnt[2] = 0;
cnt[3] = 0;
for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
}
}
}
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
constexpr int NT = Cfg<L, FLAT>::NT;
constexpr int STAGES = Cfg<L, FLAT>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
extern __shared__ __align__(1024) uint8_t smem_raw[];
Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
const int pair = blockIdx.z;
DBG(0);
#if OKC_SMDBG
if (p.dbg && threadIdx.x == 0) {
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = smid;
}
#endif
if (!FLAT) {
const int split = blockIdx.x, b = blockIdx.y;
 const int seq_ld = __ldg(p.seq_lens + b);
constexpr bool SPEC = (MODE & 8) != 0;
int seq = SPEC ? p.max_pages - L : seq_ld;
for (;;) {
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int n_keys = seq + L - lo;
 int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
chunk = (chunk + 15) & ~15;
#if OKC_TCHUNK
if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
 const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
 else chunk = fdiv_i(ntl, p.n_splits) << 6;
}
#endif
int start = lo + split * chunk;
int end = min(seq + L, start + chunk);
const int unev_tiles = (n_keys + 63) >> 6;
 const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
if (unev) {
const int H = p.unev;
 const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
start = lo + (int)(unev_tiles * w_s / wn) * 64;
end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
}
if (start >= end) {
if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
pdl_wait();
cluster_stage_gate<L>(p, S, b, pair);
if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
cp_commit();
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
cp_wait<0>();
        __syncthreads();
cluster_finish<L>(p, S, b, pair, n_keys, chunk);
}
return;
}
if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
chunk, 0, SPEC ? seq_ld : seq))
return;
seq = seq_ld;
}
}
if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
if (p.coop && threadIdx.x == 0) {
cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
cp_commit();
}
}
const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
unsigned w0_smid = 0;
int w0_rank = 0;
if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
const int Gx = gridDim.x;
w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
gpu_fence();
atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);
}
if (w0g && threadIdx.x == 32) {
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
const int Gx = gridDim.x;
const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);
w0g_gen = (int)(og / (unsigned)Gx);
w0g_par = w0g_gen & 1;
if (og % (unsigned)Gx == (unsigned)Gx - 1) {
for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
}
w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
__threadfence();
atomicAdd(p.ws_cnt + 32001, 1);
w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
}
constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
!OKC_SWAPHALF && !OKC_DYN;
if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
if (threadIdx.x == 32) {
for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
}
mbar_fence_init();
}
}
if (threadIdx.x < 32) {
int run = 0;
int incl_l = 0, n_l = 0, seq_l = 0;
for (int b0 = 0; b0 < p.B; b0 += 32) {
const int b = b0 + (int)threadIdx.x;
int n = 0;
if (b < p.B) {
 const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
n = seq + L - lo;
seq_l = seq;
}
int incl = n;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, incl, o);
if ((int)threadIdx.x >= o) incl += t;
}
if (b < p.B) S.cum[b + 1] = run + incl;
run += __shfl_sync(0xffffffffu, incl, 31);
incl_l = incl;
n_l = n;
}
if (threadIdx.x == 0) S.cum[0] = 0;
if (fpart && p.B > 32) {
__syncwarp();
if (threadIdx.x == 0) {
constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
if (SEGKF > 0) {
auto vmapg = [&](int v) -> int {
int lo_b = 0, hi_b = p.B - 1;
while (lo_b < hi_b) {
const int mid = (lo_b + hi_b + 1) >> 1;
if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
}
return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
};
csg = vmapg(csg);
ceg = vmapg(ceg);
}
int b = 0, n = 0;
while (S.cum[b + 1] <= csg) ++b;
for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
S.seg[n][0] = b;
S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
++n;
}
S.nseg = n;
S.fcs = csg;
S.fce = ceg;
}
} else if (fpart) {
const unsigned FULL = 0xffffffffu;
const int lane_f = (int)threadIdx.x;
constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int excl = incl_l - n_l;
const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
const int cf = blockIdx.x, Gf = gridDim.x;
int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
if (SEGKF > 0) {
const int vstart = excl + lane_f * SEGKF;
const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
const int bs = 31 - __clz(ms), be = 31 - __clz(me);
const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
csf = min(csf - bs * SEGKF, is);
cef = min(cef - be * SEGKF, ie);
}
const bool in = lane_f < p.B && incl_l > csf && excl < cef;
const unsigned mi = __ballot_sync(FULL, in);
const int rank = __popc(mi & ((1u << lane_f) - 1u));
if (in && rank < MAXSEG) {
S.seg[rank][0] = lane_f;
S.seg[rank][1] = max(csf, excl) - excl;
S.seg[rank][2] = min(cef, incl_l) - excl;
}
if (lane_f == 0) {
S.nseg = min(__popc(mi), MAXSEG);
S.fcs = csf;
S.fce = cef;
}
if (OKC_PTPF && mi != 0u && csf < cef) {
const int b0 = __ffs(mi) - 1;
const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
if (cend > s0) {
const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
const long long l0 = e0 >> 5, l1 = e1 >> 5;
 if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
}
}
}
}
__syncthreads();
if (threadIdx.x == 0) FPRO_STAMP(40);
const int64_t T0 = S.cum[p.B];
constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
const int c = blockIdx.x, G = gridDim.x;
#if OKC_BALPART
const unsigned Tq = (unsigned)T / (unsigned)G, Tr = (unsigned)T - Tq * (unsigned)G;
int cs = (int)(c * Tq + min((unsigned)c, Tr)), ce = cs + (int)Tq + ((unsigned)c < Tr ? 1 : 0);
#else
const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
int cs, ce;
if constexpr (fpart) {
cs = S.fcs;
ce = S.fce;
} else {
cs = (int)((int64_t)cpart * T / G);
ce = (int)((int64_t)(cpart + 1) * T / G);
}
#endif
if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
}
int vc = c;
if (w0on) {
if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
unsigned smid = w0_smid;
int* reg = p.ws_cnt + 31000;
int* arrive = p.ws_cnt + 30002;
int* bad = p.ws_cnt + 30003;
int rank = w0_rank;
if (!OKC_W0EARLY) {
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);
if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;
gpu_fence();
atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
}
int v;
SPIN_T0;
if (OKC_W0SPREAD) {
for (int k = 0; k < 8; ++k) {
const int need = (G - k + 7) >> 3;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
if (v >= need) break;
SPIN_CHECK;
}
}
} else {
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(arrive) : "memory");
if (v >= G) break;
SPIN_CHECK;
}
}
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(bad) : "memory");
if (OKC_W0BID && !v) {
int other;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
''' + _dd_blk065 + '''if (w0g) {
if (threadIdx.x == 32) {
const unsigned smid = (unsigned)w0g_rank >> 2;
int rank = w0g_rank & 3;
int v;
const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
if ((int)((unsigned)v - need) >= 0) break;
SPIN_CHECK;
}
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
if (!v) {
int other;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
''' + _dd_blk065 + '''if (SEGK > 0 && !fpart) {
auto vmap = [&](int v) -> int {
int lo_b = 0, hi_b = p.B - 1;
while (lo_b < hi_b) {
const int mid = (lo_b + hi_b + 1) >> 1;
if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
}
return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
};
cs = vmap(cs);
ce = vmap(ce);
}
if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
if constexpr (L == 8 || OKC_FLATCOOP1C) {
if (p.coop) {
if constexpr (Cfg<L, FLAT>::WS) {
if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
} else {
flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
}
}
}
return;
}
if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
if (threadIdx.x == Cfg<L, FLAT>::NT) {
for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
S.pgc = 0;
mbar_fence_init();
}
    __syncthreads();
}
if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {
if (threadIdx.x == 0) {
for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
}
#if OKC_DYN
for (int k = 0; k < 16; ++k) {
mbar_init_n(&S.dqf[k], 1);
mbar_init_n(&S.dqe[k], Cfg<L, FLAT>::NT / 32);
}
#endif
mbar_fence_init();
}
}
if (threadIdx.x == 0 && !fpart) {
int b = 0, n = 0;
while (S.cum[b + 1] <= cs) ++b;
for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
S.seg[n][0] = b;
S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
++n;
}
S.nseg = n;
}
if (!fpart) __syncthreads();
if (threadIdx.x == 0) FPRO_STAMP(41);
const int nseg = S.nseg;
#if OKC_SEGDBG
if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 7] = nseg;
if (threadIdx.x == 0) S.dbgn = 0;
#endif
#if OKC_SEGDBG
if (p.dbg && threadIdx.x == 0) {
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 24] = smid;
p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 25] = vc;
}
#endif
auto run_segments = [&](auto role) {
constexpr int R = decltype(role)::value;
int tb = 0;
#pragma unroll 1
for (int k = 0; k < nseg; ++k) {
const int b = S.seg[k][0];
 const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int n_keys = seq + L - lo;
const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
if (s0 < s1) {
segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
OKC_CONT ? tb : 0, 0,
OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
tb += (s1 - s0 + TILE - 1) / TILE;
}
if (lead) p.dbg[dbase + 1] = gtime();
}
if constexpr (R == 1 && OKC_CONT) cp_wait<0>();
};
#if OKC_DYN
auto run_dynamic = [&](auto role) {
constexpr int R = decltype(role)::value;
constexpr int QN = 16;
const int NCH = G * OKC_DYNK;
int tb = 0, qk = 0;
if constexpr (R == 1) {
const int q = threadIdx.x - Cfg<L, FLAT>::NT;
int c = blockIdx.x;
#pragma unroll 1
for (;;) {
if (q == 0) {
int n = 0;
if (c < NCH) {
const int cs = (int)((int64_t)c * T / NCH), ce = (int)((int64_t)(c + 1) * T / NCH);
int lo_b = 0, hi_b = p.B - 1;
while (lo_b < hi_b) {
const int mid = (lo_b + hi_b) >> 1;
if (S.cum[mid + 1] <= cs) lo_b = mid + 1; else hi_b = mid;
}
for (int b = lo_b; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
S.pseg[n][0] = b;
S.pseg[n][1] = max(cs, S.cum[b]) - S.cum[b];
S.pseg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
++n;
}
}
S.pnseg = n;
S.pchunk = c;
for (int k = 0; k < n + (c < NCH ? 0 : 1); ++k) {
const int slot = qk % QN;
if (qk >= QN) mbar_wait_full(&S.dqe[slot], ((qk / QN) - 1) & 1);
if (c < NCH) {
S.dq[slot][0] = S.pseg[k][0];
S.dq[slot][1] = S.pseg[k][1];
S.dq[slot][2] = S.pseg[k][2];
S.dq[slot][3] = c;
} else {
S.dq[slot][0] = -1;
}
mbar_arrive(&S.dqf[slot]);
++qk;
}
}
asm volatile("bar.sync 2, %0;\\n" ::"n"(Cfg<L, FLAT>::NP) : "memory");
const int n = S.pnseg, cc = S.pchunk;
if (cc >= NCH) break;
#pragma unroll 1
for (int k = 0; k < n; ++k) {
const int b = S.pseg[k][0];
 const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int s0 = S.pseg[k][1] + lo, s1 = S.pseg[k][2] + lo;
if (s0 < s1) {
segment<L, FLAT, 1>(p, S, b, pair, s0 == lo, s0, s1, seq, seq + L - lo, cc - fdiv_i(cc, p.nc) * p.nc, 0, tb);
tb += (s1 - s0 + TILE - 1) / TILE;
}
}
if (q == 0) {
const int old = atomicAdd(p.ws_cnt + 30010 + pair, 1);
if (old == NCH - 1) p.ws_cnt[30010 + pair] = 0;
c = G + old;
}
asm volatile("bar.sync 2, %0;\\n" ::"n"(Cfg<L, FLAT>::NP) : "memory");
}
cp_wait<0>();
} else {
#pragma unroll 1
for (;;) {
const int slot = qk % QN;
mbar_wait_full(&S.dqf[slot], (qk / QN) & 1);
const int b = S.dq[slot][0], r0 = S.dq[slot][1], r1 = S.dq[slot][2], cc = S.dq[slot][3];
__syncwarp();
if ((threadIdx.x & 31) == 0) mbar_arrive(&S.dqe[slot]);
++qk;
if (b < 0) break;
 const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int s0 = r0 + lo, s1 = r1 + lo;
if (s0 < s1) {
segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, seq + L - lo, cc - fdiv_i(cc, p.nc) * p.nc, 0, tb);
tb += (s1 - s0 + TILE - 1) / TILE;
}
}
}
};
#endif
if constexpr (Cfg<L, FLAT>::WS) {
if (threadIdx.x >= Cfg<L, FLAT>::NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(Cfg<L, FLAT>::PREGS));
#endif
#if OKC_DYN
run_dynamic(std::integral_constant<int, 1>());
#else
run_segments(std::integral_constant<int, 1>());
#endif
} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(Cfg<L, FLAT>::CREGS));
#endif
#if OKC_DYN
run_dynamic(std::integral_constant<int, 2>());
#else
run_segments(std::integral_constant<int, 2>());
#endif
if constexpr (L == 8 || OKC_FLATCOOP1C) {
if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
}
}
} else {
run_segments(std::integral_constant<int, 0>());
if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
}
}
}
}
typedef void (*VjrKernFn)(const Params);
template <int L, int M>
VjrKernFn vjr_kpr() {
if constexpr (((((L == 1) ? (VJR_M1) : (VJR_M8)) >> M) & 1) != 0) return attn_kernel<L, false, M>;
else return nullptr;
}
template <int L>
VjrKernFn vjr_kflat() {
if constexpr (((L == 1) ? (VJR_F1) : (VJR_F8)) != 0) return attn_kernel<L, true>;
else return nullptr;
}
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
Params p = p0;
p.pdlf = pdl ? 1 : 0;
static bool init = false;
const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
const int sm = p.flat ? sm_f : sm_n;
static int occ_c = 0, occ_f = 0, nsm = 0;
static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
typedef void (*KernFn)(const Params);
static const KernFn kn[4] = {vjr_kpr<L, OKC_SM90 ? 2 : 0>(), vjr_kpr<L, 1>(), vjr_kpr<L, 2>(), vjr_kpr<L, 3>()};
static const KernFn kfl = vjr_kflat<L>();
#if OKC_ONE
static const KernFn kn1[4] = {nullptr, vjr_kpr<L, 5>(), nullptr, vjr_kpr<L, 7>()};
#endif
#if OKC_SPEC
static const KernFn ksp[4] = {nullptr, vjr_kpr<L, 9>(), nullptr, vjr_kpr<L, 11>()};
static const KernFn ksp1[4] = {nullptr, vjr_kpr<L, 13>(), nullptr, vjr_kpr<L, 15>()};
#endif
if (!init) {
for (int m = 1; m < 4; ++m)
if (kn[m]) cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
#if OKC_ONE
if (kn1[1]) cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
if (kn1[3]) cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
#endif
#if OKC_SPEC
for (int m = 1; m < 4; m += 2) {
if (ksp[m]) cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
if (ksp1[m]) cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
}
#endif
if (kfl) cudaFuncSetAttribute(kfl, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
if (clusters && kn[2]) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
if (kn[3]) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
#if OKC_ONE
if (kn1[3]) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
#endif
#if OKC_SPEC
if (ksp[3]) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
if (ksp1[3]) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
#endif
if (kfl) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, kfl, Cfg<L, true>::NTX, sm_f);
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
init = true;
}
Params q = p;
if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
(int)grid.x <= 2 * nsm) ? nsm : 0;
const bool cl = cs > 1 && clusters;
KernFn kern = p.flat ? kfl : kn[cl ? 2 : (q.coop ? 3 : 1)];
#if OKC_ONE
if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
: (long long)p.max_pages * p.P;
 if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
}
#endif
#if OKC_SPEC
if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
const bool one = kern != kn[q.coop ? 3 : 1];
kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
}
#endif
if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
int occ_k = occ_c;
KernFn plain = kn[1];
#if OKC_ONE
if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
#endif
#if OKC_SPEC
if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
#endif
#ifdef OKC_COOPGUARD_TEST
occ_k = 0;
#endif
if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
q.coop = 0;
kern = plain;
}
}
if (!p.flat && cs > 1 && !clusters) kern = kn[0];
TORCH_CHECK(kern != nullptr, "vjr: this kernel build is not compiled into the module");
if (cl || pdl) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;
cfg.stream = stream;
cudaLaunchAttribute attr[2];
int na = 0;
if (cl) {
attr[na].id = cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x = cs;
attr[na].val.clusterDim.y = 1;
attr[na].val.clusterDim.z = 1;
++na;
}
if (pdl) {
attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na].val.programmaticStreamSerializationAllowed = 1;
++na;
}
cfg.attrs = attr;
cfg.numAttrs = na;
cudaLaunchKernelEx(&cfg, kern, q);
} else {
kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
}
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode() {
''' + _dd_blk066 + '''return encode;
}
static CUtensorMap pt_map(void* base, long long n) {
CUtensorMap m;
cuuint64_t dims[1] = {(cuuint64_t)n};
cuuint64_t strides[1] = {0};
cuuint32_t box[1] = {64};
cuuint32_t es[1] = {1};
const CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_INT32, 1, base, dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (page table) failed: ", (int)r);
return m;
}
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
''' + _dd_blk066 + '''CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
cuuint32_t box[2] = {128, 1};
cuuint32_t es[2] = {1, 1};
const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return m;
}
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
 torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
 int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
int64_t tma) {
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
 p.seq_lens = seq_lens.data_ptr<int>();
 p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
 p.page_table = page_table.data_ptr<int>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.inv_freq = inv_freq.data_ptr<float>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ws_acc = ws_acc.data_ptr<float>();
p.ws_l = ws_l.data_ptr<float>();
p.ws_cnt = ws_cnt.data_ptr<int>();
p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
p.lp = 0;
while ((1 << p.lp) < P) ++p.lp;
 p.max_pages = (int)page_table.size(1);
 p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
 p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
 TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
p.cs = (int)cs; p.ncl = (int)ncl;
p.scratch = scratch.data_ptr<float>();
p.bar = bar.data_ptr<int>();
p.ld_qkv = (int)qkv.size(-1);
p.row_bytes = (int)(Hkv * 64);
TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
p.lrb = 0;
while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
 TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
 TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
 TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
p.scale_log2 = (float)scale_log2;
 dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
static int major = -1;
if (major < 0) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
}
p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
p.w0 = (int)((tma >> 2) & 4095);
if (p.w0 == 0) p.w0 = 1024;
if (p.tma) {
const long long rows = k_cache.numel() / (Hkv * 64);
p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
} else {
memset(&p.tk, 0, sizeof(p.tk));
memset(&p.tv, 0, sizeof(p.tv));
}
memset(&p.tpt, 0, sizeof(p.tpt));
const bool pdl = ((tma >> 16) & 1) && major >= 9;
if (L == 1) {
#if VJR_F1 || VJR_M1
launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
#else
TORCH_CHECK(false, "vjr: q_len 1 builds not compiled");
#endif
} else {
#if VJR_F8 || VJR_M8
launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
#else
TORCH_CHECK(false, "vjr: q_len 8 builds not compiled");
#endif
}
}
''')

_cuda_fd32_router_mma_source = ('''// router_bf16_m1_n2 (bf16_part<1, 2>) for (tile G, chunk ks, token tile nt): warp w = 4 (KL tl + kl) + nt. Same operands
// same mma order (chunks 0..7, s4 0..3) into an accumulator starting at 0.f: router_bf16's partial of chunk ks, bit for
__device__ __forceinline__ void fd32_router_mma(unsigned char* sa, unsigned char* sx, float* __restrict__ part,
int warp, int lane) {
const int c = fd32_ctaid(), kg = c & (FD32_KG - 1);
#if FD32_KL == 4
const int kl = warp >> 2, tl = 0, ntile = warp & 3;
const int G = c >> 3;
#else
const int kl = (warp >> 2) & (FD32_KL - 1), tl = (warp >> 2) >> FD32_KLS, ntile = warp & 3;
const int G = (c >> FD32_KGS) * FD32_TL + tl;
#endif
const int g = lane >> 2, q = lane & 3;
const int tok = ntile * 8 + g;
const uint4* Xs = reinterpret_cast<const uint4*>(sx) + kl * 1024 + tok * 32;
const uint4* As = reinterpret_cast<const uint4*>(sa) + (tl * FD32_KL + kl) * 1024 + lane;
float acc[4];
acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
for (int cc = 0; cc < 8; ++cc) {
const uint4 b = Xs[(4 * cc + q) ^ (tok & 7)];
uint4 a[4];
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4) a[s4] = As[cc * 128 + 32 * s4];
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4)
mma16816(acc, a[s4], (s4 & 1) ? b.z : b.x, (s4 & 1) ? b.w : b.y);
}
#if FD32_KL == 4
float4* park = reinterpret_cast<float4*>(sx) + ntile * 256 + lane;
__syncwarp();
park[kl * 1024] = make_float4(acc[0], acc[1], acc[2], acc[3]);
__syncthreads();
if (kl == 0) {
const float4 p1 = park[1024], p2 = park[2048], p3 = park[3072];
acc[0] = ((acc[0] + p1.x) + p2.x) + p3.x;
acc[1] = ((acc[1] + p1.y) + p2.y) + p3.y;
acc[2] = ((acc[2] + p1.z) + p2.z) + p3.z;
acc[3] = ((acc[3] + p1.w) + p2.w) + p3.w;
#elif FD32_KL == 2
float4* park = reinterpret_cast<float4*>(sx) + 2048 + (tl * 4 + ntile) * 64 + lane;
park[kl * 32] = make_float4(acc[0], acc[1], acc[2], acc[3]);
__syncthreads();
if (kl == 0) {
const float4 p1 = park[32];
acc[0] += p1.x; acc[1] += p1.y; acc[2] += p1.z; acc[3] += p1.w;
#else
{
#endif
float* pp = part + (size_t)kg * 32 * 256;
''' + _dd_blk102 + '''}
// Route CTA r = blockIdx.x - 128: route_rows for tokens 8r .. 8r+7; the last route CTA to finish runs route_kernel (M 32).
''')

_cuda_fd32_launch_source = '''
int fd32p_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, int64_t part, int64_t cnt, int64_t wf, int64_t bias,
int64_t ids, int64_t tw, int64_t meta, int64_t ss, int64_t ls, int64_t gs1, int64_t gs2, int64_t lg) {
FD32Args f32a;
f32a.part = reinterpret_cast<float*>(part);
f32a.lg = reinterpret_cast<float*>(lg);
f32a.cnt = reinterpret_cast<unsigned*>(cnt);
f32a.wf = reinterpret_cast<const uint4*>(wf);
f32a.bias = reinterpret_cast<const float*>(bias);
f32a.ids = reinterpret_cast<int*>(ids);
f32a.tw = reinterpret_cast<float*>(tw);
f32a.meta = reinterpret_cast<int*>(meta);
f32a.ss = reinterpret_cast<float*>(ss);
f32a.ls = reinterpret_cast<const int*>(ls);
f32a.gs1 = reinterpret_cast<const float*>(gs1);
f32a.gs2 = reinterpret_cast<const float*>(gs2);
switch (inst) {
case 0:return fd32p_launch_t<1,4,2,1,0,512,512,0,4096,8192,1,16,8,1,7,1,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query,f32a);
case 1:return fd32p_launch_t<0,4,2,1,0,512,512,0,4096,8192,1,16,8,1,7,1,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query,f32a);
 default: return -99;
}
}
'''

_src_router_bf16_m1_n2 = (_cuda_fd32_router_mma_source + _cuda_fd32_route_cta + ('''
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
__global__ void __launch_bounds__(NTMAX,(NTMAX>256)?1:2) fd32p_gemv(
const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
uint32_t U0, uint32_t U1, const FD32Args f32a) {
dswp60_lpp_trig();
if (blockIdx.x >= (unsigned)FD32_POOL_CTAS) {
fd32_route_cta(f32a);
return;
}
''' + _dd_blk064 + '''constexpr int NL = M32xFmt<FMT>::NL, NA = M32xFmt<FMT>::NA, MTT = MT * TG;
constexpr bool NOW = DIAG & 256;
constexpr bool C12 = (FMT == 1 || FMT == 3) && !NOW;
''' + _dd_blk111 + '''constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;
static_assert(!(DIAG & 512) || (CP > 0 && CKU > CP), "98k3 pool_trig32");
using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
static_assert(RED == 0 && CS == 1 && CWR == 1 && CWK == 16 && CKU == 8 && RT == 2 && MT == 4 && TG == 1 && XM == 7 && (CP == 1 || CP == 2) && CM == 0 && CN == 4096 && CK == 8192 && NTMAX == 512 && CN / (CWR * RT * 16) == FD32_POOL_CTAS && CWR * CWK * RT * MT * TG * 512 >= 65536 && FD32_RSTEP >= -1 && FD32_RSTEP < CKU && FD32_RPH >= (FD32_RSTEP < 0 ? 0 : FD32_RSTEP) && FD32_RPH < CKU, "fold32 instance");
OutT* out = reinterpret_cast<OutT*>(outp);
extern __shared__ __align__(16) unsigned char smem[];
__shared__ __align__(8) uint64_t s_bar;
const int xbytes = (XM == 2 || XM == 3 || XM == 5) ? MTT * 8 * (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;
__nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);
const int rawbytes = CP * WR * WK * RT * NL * 512;
const int wbytes = rawbytes + (XM == 4 ? CWR * CWK * RT * NA * 2048 : 0);
int4* sw = reinterpret_cast<int4*>(smem + xbytes);
if constexpr (EMPTY) {
return;
} else {
const int tid = threadIdx.x, pw = tid >> 5, warp = pw / TG, tg = pw % TG, lane = tid & 31;
const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;
''' + _dd_blk146 + '''const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
const int rt0 = (blockIdx.x * WR + wr) * RT;
const int c0 = (blockIdx.y * WK + wk) * KU;
const int TV = min(4 * MTT, (m + 1) >> 1);
const uint32_t bar = fd32p_smem_u32(&s_bar);
uint32_t rank = 0;
if constexpr (PUSH) {
rank = fd32p_rank();
if (rank == 0 && tid == 0) {
const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
fd32p_mbar_init(bar, 1);
fd32p_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
fd32p_fence_init();
}
fd32p_cl_arrive();
}
if constexpr (XM == 2 || XM == 3 || XM == 5) dswp60_lpp_wait();
''' + _dd_blk021 + '''const uint32_t sa = fd32p_smem_u32(dst);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
} else *reinterpret_cast<uint4*>(dst) = fd32p_ldx(src);
}
 if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
else __syncthreads();
}
uint32_t my_e = 0xFFFFFFFFu;
if constexpr (C12 && !RO) my_e = fd32p_lde(esc + (size_t)gw * 32 + lane);
const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
const size_t sstride = (size_t)G * (RT * NL * 32);
const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);
int4* rawring = reinterpret_cast<int4*>(smem + xbytes);
''' + _dd_blk139 + '''const uint32_t dst=fd32p_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _dd_blk115 + '''if constexpr (FD32_RSTEP < 0) { fd32_issue_a<NTMAX>(f32a.wf, smem + xbytes + wbytes, tid); cp_commit(); }
#pragma unroll
for (int q=0; q<1; ++q) stage_weights(q,q);
''' + _dd_blk042 + '''int4 w[ST][RT][NL];
uint4 xv[ST][MT][2];
auto load = [&](int slot, int s) {
''' + _dd_blk009 + '''for (int l = 0; l < NL; ++l) if constexpr (CP == 0 && !NOW) if (XM != 4 || tg == 0) w[slot][j][l] = fd32p_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
for (int n = 0; n < MT; ++n) {
const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
xv[slot][n][0] = fd32p_ldx(xp);
xv[slot][n][1] = fd32p_ldx(xp + (XM >= 9 ? 32 : 8));
}
}
};
#pragma unroll
for (int s = 0; s < ST; ++s) load(s, s);
fd32p_order_point(m, outp);
if constexpr (XM == 3 || XM == 5) {
 asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
}
float acc[NA][RT][MT][4];
#pragma unroll
for (int h = 0; h < NA; ++h)
''' + _dd_blk009 + '''''' + _dd_blk080 + '''#pragma unroll
for (int s = 0; s < ST; ++s) {
const int si = i + s;
if (ST == 3 && si >= KU) break;
if constexpr (RO) {
''' + _dd_blk009 + '''for (int l = 0; l < NL; ++l)
fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
if (si + ST < KU) load(s, si + ST);
fd32p_order_point(m, outp);
} else {
uint32_t b[MT][8];
if constexpr (!NOX && (XM == 7 || XM == 8 || XM == 11)) {
#pragma unroll
for (int n = 0; n < MT; ++n) {
const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
const uint4 z0=fd32p_ldx(xp), z1=fd32p_ldx(xp+(XM >= 9 ? 32 : 8));
b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
}
fd32p_order_point(m, outp);
}
if constexpr (CP > 0 && !NOW) {
if (si == (FD32_RSTEP < 0 ? 0 : FD32_RSTEP)) asm volatile("cp.async.wait_group %0;" :: "n"(CP) : "memory");
else asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
for (int j=0; j<RT; ++j)
#pragma unroll
for (int l=0; l<NL; ++l) {
const uint32_t src=fd32p_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _dd_blk034 + '''if constexpr (CP > 0 && !NOW) stage_weights(si%CP,si+CP);
if (FD32_RSTEP > 0 && si == FD32_RSTEP - 1) { fd32_issue_a<NTMAX>(f32a.wf, smem + xbytes + wbytes, tid); fd32_issue_x<NTMAX>(x, smem + xbytes + wbytes + 65536, tid); cp_commit(); }
uint32_t A[RT][NA * 16];
#pragma unroll
for (int j = 0; j < RT; ++j) {
if constexpr (NOW) {
#pragma unroll
for (int a=0;a<NA*16;a++) A[j][a]=0x3f803f80u;
} else if (XM != 4 || tg == 0) fd32p_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
}
#pragma unroll
for (int n = 0; n < MT; ++n) {
if constexpr (NOX) {
''' + _dd_blk016 + '''fd32p_order_point(m, outp);
if constexpr (C12) {
#pragma unroll
for (int j = 0; j < RT; ++j) {
const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
if ((nxt >> 18) == useq) {
do {
if (lane == (int)((nxt >> 13) & 31u)) fd32p_patch<NA * 16>(A[j], nxt);
++ep;
nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
} while ((nxt >> 18) == useq);
}
}
}
if constexpr (XM == 4) {
if (tg == 0) {
''' + _dd_blk009 + '''for (int q = 0; q < NA * 4; ++q)
sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =
make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);
}
            __syncthreads();
if (tg != 0) {
''' + _dd_blk009 + '''for (int q = 0; q < NA * 4; ++q) {
const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];
A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;
}
}
}
if constexpr (XM == 6 || XM == 8 || XM == 10) {
#pragma unroll
for (int q = 0; q < 4; ++q)
#pragma unroll
for (int n = 0; n < MT; ++n)
#pragma unroll
for (int j = 0; j < RT; ++j)
fd32p_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
} else if constexpr (XM == 5) {
#pragma unroll
for (int q = 0; q < 4; ++q) {
#pragma unroll
for (int np = 0; np < (MT + 1) / 2; ++np) {
const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
const uint32_t addr = fd32p_smem_u32(sx + tok * (K / S + 8) + col);
uint32_t b0,b1,b2,b3;
if constexpr (MT == 1)
asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
else
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
for (int j = 0; j < RT; ++j) {
fd32p_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
if constexpr (MT > 1) fd32p_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
}
}
}
} else {
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n) {
uint32_t bx[8];
if constexpr (XM >= 1 && XM <= 4 && !NOX) {
const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);
const __nv_bfloat16* xp;
if constexpr (XM == 2 || XM == 3 || XM == 5)
xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;
else xp = x0 + (size_t)tok * K + si * 64;
uint4 z0, z1;
if constexpr (XM == 2 || XM == 3 || XM == 5) {
z0 = *reinterpret_cast<const uint4*>(xp);
z1 = *reinterpret_cast<const uint4*>(xp + 8);
} else {
z0 = fd32p_ldx(xp); z1 = fd32p_ldx(xp + (XM >= 9 ? 32 : 8));
}
bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;
bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;
}
''' + _dd_blk101 + '''fold ^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]);
} else {
fd32p_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
if constexpr (HILO) fd32p_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
}
}
}
}
if constexpr (XM == 4) __syncthreads();
if (si == FD32_RPH) {
''' + _dd_blk075 + '''}
}
}
}
 if constexpr (CP > 0 && !NOW) asm volatile("cp.async.wait_group 0;" ::: "memory");
''' + _dd_blk037 + '''fd32p_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
} else {
if (fold == 0x9e3779b9u) fd32p_store(out, 1.f);
}
return;
} else {
float r[RT][MT][4];
''' + _dd_blk009 + '''''' + _dd_blk093 + '''const int row0 = blockIdx.x * RB;
if (NORED || (RED == 0 && WK == 1)) {
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n)
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = (tg * MT + n) * 8 + 2 * (lane & 3) + (c & 1);
const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
fd32p_store(out + (size_t)tok * N + row, r[j][n][c]);
}
return;
}
if constexpr (!NORED) {
auto emit_full = [&](int idx, float4 v) {
const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
''' + _dd_blk122 + '''if (tok < m) fd32p_store(out + (size_t)tok * N + row, vv[c]);
''' + _dd_blk068 + '''if (tok < m) fd32p_store(out + (size_t)tok * N + row, vv[c]);
}
};
if constexpr (RED == 0 || RED == 1) {
float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
const int NI = WR * RT * MTT * 32;
''' + _dd_blk009 + '''''' + _dd_blk046 + '''fd32p_reduce(part, NI, WK, NI, tid, nt, emit_full);
} else {
float4* csum = part + (size_t)NW * RT * MTT * 32;
fd32p_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
''' + _dd_blk067 + '''for (int q = 1; q < S; ++q) fd32p_add4(v, *cl.map_shared_rank(csum + idx, q));
emit_full(idx, v);
}
cl.sync();
}
} else {
const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;
const int t = lane & 3, g = lane >> 2;
float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);
if constexpr (RED == 2 || RED == 4) {
fd32p_cl_wait();
if (RED == 4 || t < TV) {
const uint32_t rbar = fd32p_mapa(bar, 0);
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n) {
const int tn = (tg * MT + n) * 4 + t;
if (RED == 4 || tn < TV) {
const int idx = RED == 4 ? ((wr * RT + j) * MTT + tg * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g;
float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
if (rank == 0) *dst = v;
else fd32p_st_async4(fd32p_mapa(fd32p_smem_u32(dst), 0), v, rbar);
}
}
}
if (rank != 0) return;
            __syncthreads();
fd32p_wait_bar(bar);
if constexpr (RED == 4) fd32p_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
else fd32p_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
} else {
float4* part = recv + (size_t)S * NIc;
if (RED == 4 || t < TV) {
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n)
if ((tg * MT + n) * 4 + t < TV)
part[(size_t)wk * NIc + ((wr * RT + j) * TV + (tg * MT + n) * 4 + t) * 8 + g] =
make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
}
            __syncthreads();
fd32p_cl_wait();
const uint32_t rbar = fd32p_mapa(bar, 0);
fd32p_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
float4* dst = recv + (size_t)rank * NIc + idx;
if (rank == 0) *dst = v;
else fd32p_st_async4(fd32p_mapa(fd32p_smem_u32(dst), 0), v, rbar);
});
if (rank != 0) return;
            __syncthreads();
fd32p_wait_bar(bar);
fd32p_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
}
}
}
}
}
}
''') + _cuda_fd32p_smem_optin + '''
''' + _cuda_fd32p_launch_t + _cuda_fd32_launch_source)

_src_pp_b2q_tt_v10_m32x__Q = _cuda_variant(_cuda_rename(_src_router_bf16_m1_n2, (('fd32p_reduce', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_reduce'), ('fd32p_mma', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mma'), ('fd32p_store', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_store'), ('fd32p_ldx', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx'), ('fd32p_order_point', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_order_point'), ('fd32p_smem_u32', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32'), ('fd32p_cl_wait', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_cl_wait'), ('fd32p_mapa', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa'), ('fd32p_wait_bar', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_wait_bar'))), (
((_cuda_fd32p_smem_optin + '''
''' + _cuda_fd32p_launch_t + _cuda_fd32_launch_source), ''),
(''';
if (rank != 0) return;
            __syncthreads();
''', ''';
if (rank != 0) return;
__syncthreads();
'''),
('''x;
if (rank == 0) *dst = v;
else fd32p_st_async4(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32(dst), 0), v, rbar);
''', '''x;
if (rank == 0) *dst = v;
else r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_st_async4(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32(dst), 0), v, rbar);
'''),
('''[3]);
}
            __syncthreads();
''', '''[3]);
}
__syncthreads();
'''),
('''n;
            __syncthreads();
''', '''n;
__syncthreads();
'''),
('''else fd32p_st_async4(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32(dst), 0), v, rbar);
''', '''else r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_st_async4(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32(dst), 0), v, rbar);
'''),
('''for (int q = 1; q < S; ++q) fd32p_add4(v, *cl.map_shared_rank(csum + idx, q));
''', '''for (int q = 1; q < S; ++q) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_add4(v, *cl.map_shared_rank(csum + idx, q));
'''),
('''
          __syncthreads();
''', '''
__syncthreads();
'''),
('''if constexpr (RED == 0 || RED == 1) {
''', _source_qkv16_names(('''if constexpr (RED >= 5) {
const int NI = WR*RT*MTT*32;
const int OWN = NI/S;
float4* recv = reinterpret_cast<float4*>(smem+xbytes+wbytes);
auto emit_owned = [&](int idx, float4 v) {
emit_full(rank*OWN+idx,v);
''' + _dd_blk014 + '''''' + _dd_blk104 + '''else qkv16_st_async4(qkv16_mapa(qkv16_smem_u32(dst),dst_rank),v,qkv16_mapa(bar,dst_rank));
});
}
__syncthreads();
qkv16_wait_bar(bar);
qkv16_reduce(recv,OWN,S*(RED==5?WK:1),OWN,tid,nt,emit_owned);
} else if constexpr (RED == 0 || RED == 1) {
'''))),
('''}
 if constexpr (CP > 0 && !NOW) asm volatile("cp.async.wait_group 0;" ::: "memory");
''', '''if constexpr (CP > 0 && !NOW) asm volatile("cp.async.wait_group 0;" ::: "memory");
'''),
(('''if (si == FD32_RPH) {
''' + _dd_blk075 + ''''''), ''),
('''            __syncthreads();
''', '''__syncthreads();
'''),
('''if (lane == (int)((nxt >> 13) & 31u)) fd32p_patch<NA * 16>(A[j], nxt);
''', '''if (lane == (int)((nxt >> 13) & 31u)) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_patch<NA * 16>(A[j], nxt);
'''),
('''1);
}
''', '''1);
}
if constexpr (CP > 0 && !NOW) stage_weights(si%CP,si+CP);
'''),
('''} else if (XM != 4 || tg == 0) fd32p_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
''', '''} else if (XM != 4 || tg == 0) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
'''),
('''if constexpr (CP > 0 && !NOW) stage_weights(si%CP,si+CP);
if (FD32_RSTEP > 0 && si == FD32_RSTEP - 1) { fd32_issue_a<NTMAX>(f32a.wf, smem + xbytes + wbytes, tid); fd32_issue_x<NTMAX>(x, smem + xbytes + wbytes + 65536, tid); cp_commit(); }
''', ''),
('''if (si == (FD32_RSTEP < 0 ? 0 : FD32_RSTEP)) asm volatile("cp.async.wait_group %0;" :: "n"(CP) : "memory");
else asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
''', '''asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
'''),
(''' asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
''', '''asm volatile("cp.async.wait_group 0;" ::: "memory");
__syncthreads();
'''),
('''for (int l = 0; l < NL; ++l) if constexpr (CP == 0 && !NOW) if (XM != 4 || tg == 0) w[slot][j][l] = fd32p_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
''', '''for (int l = 0; l < NL; ++l) if constexpr (CP == 0 && !NOW) if (XM != 4 || tg == 0) w[slot][j][l] = r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
'''),
(('''for (int q=0; q<1; ++q) stage_weights(q,q);
''' + _dd_blk042 + ''''''), '''for (int q=0; q<CP; ++q) stage_weights(q,q);
'''),
('''if constexpr (FD32_RSTEP < 0) { fd32_issue_a<NTMAX>(f32a.wf, smem + xbytes + wbytes, tid); cp_commit(); }
''', ''),
('''
 asm volatile("cp.async.commit_group;" ::: "memory");
''', '''
asm volatile("cp.async.commit_group;" ::: "memory");
'''),
('''if constexpr (C12 && !RO) my_e = fd32p_lde(esc + (size_t)gw * 32 + lane);
''', '''if constexpr (C12 && !RO) my_e = r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_lde(esc + (size_t)gw * 32 + lane);
'''),
(''' if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
''', '''if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
'''),
('''if constexpr (XM == 2 || XM == 3 || XM == 5) dswp60_lpp_wait();
''', ''),
('''fd32p_cl_arrive();
''', '''r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_cl_arrive();
'''),
('''fd32p_mbar_init(bar, 1);
fd32p_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
fd32p_fence_init();
''', _source_qkv16_names('''if constexpr(RED < 5) qkv16_mbar_init(bar, 1);
if constexpr(RED >= 5) {
qkv16_mbar_expect(bar, (S-1)*(RED==5?NW:WR)*RT*MTT*512u/S);
} else qkv16_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
qkv16_fence_init();
''')),
('''rank = fd32p_rank();
if (rank == 0 && tid == 0) {
''', _source_qkv16_names('''rank = qkv16_rank();
if constexpr(RED >= 5) {
if(tid == 0) qkv16_mbar_init(bar, 1);
__syncthreads();
}
if ((RED >= 5 || rank == 0) && tid == 0) {
''')),
('''static_assert(RED == 0 && CS == 1 && CWR == 1 && CWK == 16 && CKU == 8 && RT == 2 && MT == 4 && TG == 1 && XM == 7 && (CP == 1 || CP == 2) && CM == 0 && CN == 4096 && CK == 8192 && NTMAX == 512 && CN / (CWR * RT * 16) == FD32_POOL_CTAS && CWR * CWK * RT * MT * TG * 512 >= 65536 && FD32_RSTEP >= -1 && FD32_RSTEP < CKU && FD32_RPH >= (FD32_RSTEP < 0 ? 0 : FD32_RSTEP) && FD32_RPH < CKU, "fold32 instance");
''', ''),
('''constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;
static_assert(!(DIAG & 512) || (CP > 0 && CKU > CP), "98k3 pool_trig32");
''', '''constexpr bool PUSH = (RED >= 2 && RED <= 6) && !NORED && !RO && !EMPTY;
'''),
('''constexpr int NL = M32xFmt<FMT>::NL, NA = M32xFmt<FMT>::NA, MTT = MT * TG;
''', '''constexpr int NL = M32xQFmt<FMT>::NL, NA = M32xQFmt<FMT>::NA, MTT = MT * TG;
'''),
('''uint32_t U0, uint32_t U1, const FD32Args f32a) {
dswp60_lpp_trig();
if (blockIdx.x >= (unsigned)FD32_POOL_CTAS) {
fd32_route_cta(f32a);
return;
}
''', '''uint32_t U0, uint32_t U1) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
'''),
('''__global__ void __launch_bounds__(NTMAX,(NTMAX>256)?1:2) fd32p_gemv(
''', '''__global__ void __launch_bounds__(NTMAX,(NTMAX==128?6:3)) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_gemv(
'''),
((_cuda_fd32_router_mma_source + _cuda_fd32_route_cta + '''
'''), ''),
))

_src_dsw_q = _cuda_variant(_src_pp_b2q_tt_v10_m32x__Q, (
(''';
__syncthreads();
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_wait_bar(bar);
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_reduce''', ''';
            __syncthreads();
m32x_q_wait_bar(bar);
m32x_q_reduce'''),
('''x;
if (rank == 0) *dst = v;
else r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_st_async4(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32''', '''x;
if (rank == 0) *dst = v;
else m32x_q_st_async4(m32x_q_mapa(m32x_q_smem_u32'''),
('''
__syncthreads();
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_cl_wait();
const uint32_t rbar = r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa(bar, 0);
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_reduce''', '''
            __syncthreads();
m32x_q_cl_wait();
const uint32_t rbar = m32x_q_mapa(bar, 0);
m32x_q_reduce'''),
('e r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_reduce', 'e m32x_q_reduce'),
(' r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_reduce', ' m32x_q_reduce'),
(''';
__syncthreads();
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_wait_bar''', ''';
            __syncthreads();
m32x_q_wait_bar'''),
(''' v;
else r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_st_async4(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa(r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32''', ''' v;
else m32x_q_st_async4(m32x_q_mapa(m32x_q_smem_u32'''),
(' r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mapa', ' m32x_q_mapa'),
('''{
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_cl_wait''', '''{
m32x_q_cl_wait'''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_add4', 'm32x_q_add4'),
('''2;
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_reduce''', '''2;
m32x_q_reduce'''),
('''{
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_reduce''', '''{
m32x_q_reduce'''),
('''e] =
make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
''', '''e] =
make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          '''),
(_source_qkv16_names('''qkv16_st_async4(qkv16_mapa(qkv16_smem_u32(dst),dst_rank),v,qkv16_mapa(bar,dst_rank));
});
}
__syncthreads();
qkv16_wait_bar(bar);
qkv16_reduce'''), '''m32x_q_st_async4(m32x_q_mapa(m32x_q_smem_u32(dst),dst_rank),v,m32x_q_mapa(bar,dst_rank));
});
}
          __syncthreads();
m32x_q_wait_bar(bar);
m32x_q_reduce'''),
(_source_qkv16_names(('''emit_full(rank*OWN+idx,v);
''' + _dd_blk014 + '''const int ln=idx&31,rest=idx>>5''')), ('''const int ln=idx&31, rest=idx>>5;
''' + _dd_blk008 + '''const int ln=idx&31,rest=idx>>5''')),
('''g + 8 * (c >> 1);
if (tok < m) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_store''', '''g + 8 * (c >> 1);
if (tok < m) m32x_q_store'''),
('m) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_store', 'm) m32x_q_store'),
('''m)
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_store''', '''m)
m32x_q_store'''),
(' r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_store', ' m32x_q_store'),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_store', 'm32x_q_store'),
('''();
}
}
}
''', '''();
}
}
}
 '''),
('O) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mma', 'O) m32x_q_mma'),
('''e {
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mma''', '''e {
m32x_q_mma'''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx(xp); z1 = r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx', 'm32x_q_ldx(xp); z1 = m32x_q_ldx'),
(' r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mma', ' m32x_q_mma'),
('''{
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mma''', '''{
m32x_q_mma'''),
('dr = r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32', 'dr = m32x_q_smem_u32'),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mma', 'm32x_q_mma'),
('''+3]);
}
''', '''+3]);
}
            '''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_patch', 'm32x_q_patch'),
('''}
if (si + ST < KU) load(s, si + ST);
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_order_point''', '''}
if (si + ST < KU) load(s, si + ST);
m32x_q_order_point'''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_decode', 'm32x_q_decode'),
('c=r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32', 'c=m32x_q_smem_u32'),
('''}
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_order_point''', '''}
m32x_q_order_point'''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx(xp), z1=r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx', 'm32x_q_ldx(xp), z1=m32x_q_ldx'),
('''T);
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_order_point''', '''T);
m32x_q_order_point'''),
('''
asm volatile("cp.async.wait_group 0;" ::: "memory");
''', '''
asm volatile("cp.async.wait_group 0;" ::: "memory");
      '''),
(''');
if constexpr (XM == 3 || XM == 5) {
''', ''');
if constexpr (XM == 3 || XM == 5) {
 '''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_order_point', 'm32x_q_order_point'),
('''r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx(xp);
xv[slot][n][1] = r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx''', '''m32x_q_ldx(xp);
xv[slot][n][1] = m32x_q_ldx'''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldw', 'm32x_q_ldw'),
('''l"(src) : "memory");
}
}
''', '''l"(src) : "memory");
}
}
 '''),
('=r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32', '=m32x_q_smem_u32'),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_lde', 'm32x_q_lde'),
('''r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx(src);
}
''', '''m32x_q_ldx(src);
}
 '''),
('a = r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32', 'a = m32x_q_smem_u32'),
('''r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_fence_init();
}
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_cl_arrive''', '''m32x_q_fence_init();
}
m32x_q_cl_arrive'''),
('''MTT*512u/S);
} else r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mbar_expect''', '''(MTT/S)*512u);
} else m32x_q_mbar_expect'''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mbar_expect', 'm32x_q_mbar_expect'),
('5) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mbar_init', '5) m32x_q_mbar_init'),
('''r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mbar_init(bar, 1);
''', '''m32x_q_mbar_init(bar, 1);
        '''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_rank', 'm32x_q_rank'),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_u32', 'm32x_q_smem_u32'),
('6:3)) r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_gemv', '5:3)) m32x_q_gemv'),
))

_src_dsw_p = _cuda_variant(_src_dsw_q, (
('''           __syncthreads();
m32x_q_wait_bar(bar);
m32x_q_reduce''', '''           __syncthreads();
 r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(bar);
 r3_pool32_pooler_d9_cap2_a_m32x_reduce'''),
('''x;
if (rank == 0) *dst = v;
else m32x_q_st_async4(m32x_q_mapa(m32x_q_smem_u32''', '''x;
if (rank == 0) *dst = v;
 else r3_pool32_pooler_d9_cap2_a_m32x_st_async4(r3_pool32_pooler_d9_cap2_a_m32x_mapa(r3_pool32_pooler_d9_cap2_a_m32x_smem_u32'''),
('''
m32x_q_cl_wait();
const uint32_t rbar = m32x_q_mapa(bar, 0);
m32x_q_reduce''', '''
 r3_pool32_pooler_d9_cap2_a_m32x_cl_wait();
 const uint32_t rbar = r3_pool32_pooler_d9_cap2_a_m32x_mapa(bar, 0);
 r3_pool32_pooler_d9_cap2_a_m32x_reduce'''),
('''
else m32x_q_reduce''', '''
 else r3_pool32_pooler_d9_cap2_a_m32x_reduce'''),
('''
m32x_q_wait_bar(bar);
if constexpr (RED == 4) m32x_q_reduce''', '''
 r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(bar);
 if constexpr (RED == 4) r3_pool32_pooler_d9_cap2_a_m32x_reduce'''),
(''' v;
else m32x_q_st_async4(m32x_q_mapa(m32x_q_smem_u32''', ''' v;
 else r3_pool32_pooler_d9_cap2_a_m32x_st_async4(r3_pool32_pooler_d9_cap2_a_m32x_mapa(r3_pool32_pooler_d9_cap2_a_m32x_smem_u32'''),
('''
m32x_q_cl_wait();
if (RED == 4 || t < TV) {
const uint32_t rbar = m32x_q_mapa''', '''
 r3_pool32_pooler_d9_cap2_a_m32x_cl_wait();
if (RED == 4 || t < TV) {
 const uint32_t rbar = r3_pool32_pooler_d9_cap2_a_m32x_mapa'''),
('''
for (int q = 1; q < S; ++q) m32x_q_add4''', '''
 for (int q = 1; q < S; ++q) r3_pool32_pooler_d9_cap2_a_m32x_add4'''),
(('''+xbytes+wbytes);
auto emit_owned = [&](int idx, float4 v) {
const int ln=idx&31, rest=idx>>5;
''' + _dd_blk008 + '''''' + _dd_blk104 + '''else m32x_q_st_async4(m32x_q_mapa(m32x_q_smem_u32(dst),dst_rank),v,m32x_q_mapa(bar,dst_rank));
});
}
          __syncthreads();
m32x_q_wait_bar(bar);
m32x_q_reduce(recv,OWN,S*(RED==5?WK:1),OWN,tid,nt,emit_owned);
} else if constexpr (RED == 0 || RED == 1) {
float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
const int NI = WR * RT * MTT * 32;
''' + _dd_blk009 + '''''' + _dd_blk046 + '''m32x_q_reduce(part, NI, WK, NI, tid, nt, emit_full);
} else {
float4* csum = part + (size_t)NW * RT * MTT * 32;
m32x_q_reduce'''), (''' + xbytes + wbytes);
const int NI = WR * RT * MTT * 32;
''' + _dd_blk009 + '''''' + _dd_blk046 + ''' r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NI, WK, NI, tid, nt, emit_full);
} else {
float4* csum = part + (size_t)NW * RT * MTT * 32;
 r3_pool32_pooler_d9_cap2_a_m32x_reduce''')),
('''>= 5) {
const int NI = WR*RT*MTT*32;
const int OWN = NI/S;
float4* recv''', '''== 0 || RED == 1) {
float4* part'''),
('''g + 8 * (c >> 1);
if (tok < m) m32x_q_store''', '''g + 8 * (c >> 1);
 if (tok < m) r3_pool32_pooler_d9_cap2_a_m32x_store'''),
('''
if (tok < m) m32x_q_store''', '''
 if (tok < m) r3_pool32_pooler_d9_cap2_a_m32x_store'''),
('''m)
m32x_q_store''', '''m)
 r3_pool32_pooler_d9_cap2_a_m32x_store'''),
('''
if (fold == 0x9e3779b9u) m32x_q_store''', '''
 if (fold == 0x9e3779b9u) r3_pool32_pooler_d9_cap2_a_m32x_store'''),
('''
m32x_q_store''', '''
 r3_pool32_pooler_d9_cap2_a_m32x_store'''),
(') __syncthreads();', ''') __syncthreads();
if constexpr ((DIAG & 512) != 0) {
if (si + CP == KU - 1) r3_pool32_pooler_d9_cap2_a_m32x_p98_trig();
}'''),
('''
if constexpr (HILO) m32x_q_mma''', '''
 if constexpr (HILO) r3_pool32_pooler_d9_cap2_a_m32x_mma'''),
('''e {
m32x_q_mma''', '''e {
 r3_pool32_pooler_d9_cap2_a_m32x_mma'''),
('''
z0 = m32x_q_ldx(xp); z1 = m32x_q_ldx''', '''
 z0 = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp); z1 = r3_pool32_pooler_d9_cap2_a_m32x_ldx'''),
('''
if constexpr (MT > 1) m32x_q_mma''', '''
 if constexpr (MT > 1) r3_pool32_pooler_d9_cap2_a_m32x_mma'''),
('''{
m32x_q_mma''', '''{
 r3_pool32_pooler_d9_cap2_a_m32x_mma'''),
('''
const uint32_t addr = m32x_q_smem_u32''', '''
 const uint32_t addr = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32'''),
('''
m32x_q_mma''', '''
 r3_pool32_pooler_d9_cap2_a_m32x_mma'''),
('m32x_q_patch', 'r3_pool32_pooler_d9_cap2_a_m32x_patch'),
('''o {
''', '''o {
 '''),
(('''if constexpr (CP > 0 && !NOW) stage_weights(si%CP,si+CP);
#pragma unroll
for (int n = 0; n < MT; ++n) {
if constexpr (NOX) {
''' + _dd_blk016 + '''m32x_q_order_point(m, outp);
if constexpr (C12) {
#pragma unroll
for (int j = 0; j < RT; ++j) {
const uint32_t useq = (XM == 4 && '''), ('''#pragma unroll
for (int n = 0; n < MT; ++n) {
if constexpr (NOX) {
''' + _dd_blk016 + ''' r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
if constexpr (C12) {
#pragma unroll
for (int j = 0; j < RT; ++j) {
const uint32_t useq = (XM == 4 && ''')),
('m32x_q_decode', 'r3_pool32_pooler_d9_cap2_a_m32x_decode'),
('''=0x3f803f80u;
''', '''=0x3f803f80u;
 '''),
('''r"(src) : "memory");
}
}
''', '''r"(src) : "memory");
}
}
if constexpr (CP > 0 && !NOW) stage_weights(si%CP,si+CP);
'''),
('''
const uint32_t src=m32x_q_smem_u32''', '''
 const uint32_t src=r3_pool32_pooler_d9_cap2_a_m32x_smem_u32'''),
('''}
m32x_q_order_point''', '''}
 r3_pool32_pooler_d9_cap2_a_m32x_order_point'''),
('''
const uint4 z0=m32x_q_ldx(xp), z1=m32x_q_ldx''', '''
 const uint4 z0=r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp), z1=r3_pool32_pooler_d9_cap2_a_m32x_ldx'''),
('''T);
m32x_q_order_point''', '''T);
 r3_pool32_pooler_d9_cap2_a_m32x_order_point'''),
('''
m32x_q_order_point''', '''
 r3_pool32_pooler_d9_cap2_a_m32x_order_point'''),
('''
xv[slot][n][0] = m32x_q_ldx(xp);
xv[slot][n][1] = m32x_q_ldx''', '''
 xv[slot][n][0] = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp);
 xv[slot][n][1] = r3_pool32_pooler_d9_cap2_a_m32x_ldx'''),
('m32x_q_ldw', 'r3_pool32_pooler_d9_cap2_a_m32x_ldw'),
(('''s) {
''' + _dd_blk009 + ''''''), ('''s) {
''' + _dd_blk009 + ''' ''')),
('''
const uint32_t dst=m32x_q_smem_u32''', '''
 const uint32_t dst=r3_pool32_pooler_d9_cap2_a_m32x_smem_u32'''),
('m32x_q_lde', 'r3_pool32_pooler_d9_cap2_a_m32x_lde'),
('''e = 0xFFFFFFFFu;
''', '''e = 0xFFFFFFFFu;
 '''),
('m32x_q_ldx', 'r3_pool32_pooler_d9_cap2_a_m32x_ldx'),
('''a), "l"(src) : "memory");
''', '''a), "l"(src) : "memory");
 '''),
(('''
rank = m32x_q_rank();
if constexpr(RED >= 5) {
if(tid == 0) m32x_q_mbar_init(bar, 1);
        __syncthreads();
}
if ((RED >= 5 || rank == 0) && tid == 0) {
const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
if constexpr(RED < 5) m32x_q_mbar_init(bar, 1);
if constexpr(RED >= 5) {
m32x_q_mbar_expect(bar, (S-1)*(RED==5?NW:WR)*RT*(MTT/S)*512u);
} else m32x_q_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
m32x_q_fence_init();
}
m32x_q_cl_arrive();
}
''' + _dd_blk021 + '''const uint32_t sa = m32x_q_smem_u32'''), _source_pool32_names(('''
 rank = pool32_rank();
if (rank == 0 && tid == 0) {
const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
 pool32_mbar_init(bar, 1);
 pool32_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
 pool32_fence_init();
}
 pool32_cl_arrive();
}
''' + _dd_blk021 + ''' const uint32_t sa = pool32_smem_u32'''))),
('''
const uint32_t bar = m32x_q_smem_u32''', '''
 const uint32_t bar = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32'''),
('>= 2 && RED <= 6) && !NORED && !RO && !EMPTY', '''== 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;
static_assert(!(DIAG & 512) || (CP > 0 && CKU > CP), "98k3 pool_trig32")'''),
(('''asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
''' + _dd_blk064 + '''constexpr int NL = M32xQFmt<FMT>::NL, NA = M32xQFmt'''), '''const int m = CM ? CM : m_arg;
const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
constexpr int NL = M32xFmt<FMT>::NL, NA = M32xFmt'''),
('==128?5:3)) m32x_q_gemv', '>256)?1:2) r3_pool32_pooler_d9_cap2_a_m32x_gemv'),
))

_src_r8_rt_mt_M16TRACE_SOURCES = _cuda_variant(_src_dsw_p, (
(''' r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(bar);
 r3_pool32_pooler_d9_cap2_a_m32x_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
''', '''m16trace_59fcb5b72994_wait_bar(bar);
m16trace_59fcb5b72994_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
'''),
('''x;
if (rank == 0) *dst = v;
 else r3_pool32_pooler_d9_cap2_a_m32x_st_async4(r3_pool32_pooler_d9_cap2_a_m32x_mapa(r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst), 0), v, rbar);
''', '''x;
if (rank == 0) *dst = v;
else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);
'''),
(_source_pool32_names(''' pool32_cl_wait();
 const uint32_t rbar = pool32_mapa(bar, 0);
 pool32_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
'''), '''m16trace_59fcb5b72994_cl_wait();
const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);
m16trace_59fcb5b72994_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
'''),
(_source_pool32_names(''' pool32_wait_bar(bar);
 if constexpr (RED == 4) pool32_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
 else pool32_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
'''), '''m16trace_59fcb5b72994_wait_bar(bar);
if constexpr (RED == 4) m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
else m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
'''),
(''' else r3_pool32_pooler_d9_cap2_a_m32x_st_async4(r3_pool32_pooler_d9_cap2_a_m32x_mapa(r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst), 0), v, rbar);
''', '''else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);
'''),
(''' const uint32_t rbar = r3_pool32_pooler_d9_cap2_a_m32x_mapa(bar, 0);
''', '''const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_cl_wait();
''', '''m16trace_59fcb5b72994_cl_wait();
'''),
(''' for (int q = 1; q < S; ++q) r3_pool32_pooler_d9_cap2_a_m32x_add4(v, *cl.map_shared_rank(csum + idx, q));
''', '''for (int q = 1; q < S; ++q) m16trace_59fcb5b72994_add4(v, *cl.map_shared_rank(csum + idx, q));
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
''', '''m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NI, WK, NI, tid, nt, emit_full);
''', '''m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, emit_full);
'''),
('''g + 8 * (c >> 1);
 if (tok < m) r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, vv[c]);
''', '''g + 8 * (c >> 1);
if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);
'''),
(''' if (tok < m) r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, vv[c]);
''', '''if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, r[j][n][c]);
''', '''m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, r[j][n][c]);
'''),
(''' if (fold == 0x9e3779b9u) r3_pool32_pooler_d9_cap2_a_m32x_store(out, 1.f);
''', '''if (fold == 0x9e3779b9u) m16trace_59fcb5b72994_store(out, 1.f);
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
''', '''m16trace_59fcb5b72994_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
'''),
('''}
 if constexpr (CP > 0 && !NOW) asm volatile("cp.async.wait_group 0;" ::: "memory");
''', ''),
('''if constexpr ((DIAG & 512) != 0) {
if (si + CP == KU - 1) r3_pool32_pooler_d9_cap2_a_m32x_p98_trig();
''', ''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
 if constexpr (HILO) r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
''', '''m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
if constexpr (HILO) m16trace_59fcb5b72994_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
'''),
(''' z0 = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp); z1 = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp + (XM >= 9 ? 32 : 8));
''', '''z0 = m16trace_59fcb5b72994_ldx(xp); z1 = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
 if constexpr (MT > 1) r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
''', '''m16trace_59fcb5b72994_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
if constexpr (MT > 1) m16trace_59fcb5b72994_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
'''),
(''' const uint32_t addr = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(sx + tok * (K / S + 8) + col);
''', '''const uint32_t addr = m16trace_59fcb5b72994_smem_u32(sx + tok * (K / S + 8) + col);
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
''', '''m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
'''),
(''' if (lane == (int)((nxt >> 13) & 31u)) r3_pool32_pooler_d9_cap2_a_m32x_patch<NA * 16>(A[j], nxt);
''', '''if (lane == (int)((nxt >> 13) & 31u)) m16trace_59fcb5b72994_patch<NA * 16>(A[j], nxt);
'''),
('''}
if (si + ST < KU) load(s, si + ST);
 r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
''', '''}
m16trace_59fcb5b72994_order_point(m, outp);
'''),
('''for (int j = 0; j < RT; ++j) {
if constexpr (NOW) {
#pragma unroll
for (int a=0;a<NA*16;a++) A[j][a]=0x3f803f80u;
 } else if (XM != 4 || tg == 0) r3_pool32_pooler_d9_cap2_a_m32x_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
}
''', '''for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) m16trace_59fcb5b72994_decode<FMT>(current[j], A[j], T0, T1, U0, U1);
'''),
(('''if constexpr (CP > 0 && !NOW) {
''' + _dd_blk047 + ''' const uint32_t src=r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _dd_blk034 + '''if constexpr (CP > 0 && !NOW) stage_weights(si%CP,si+CP);
'''), ''),
('''}
 r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
''', '''}
m16trace_59fcb5b72994_order_point(m, outp);
'''),
(''' const uint4 z0=r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp), z1=r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp+(XM >= 9 ? 32 : 8));
''', '''const uint4 z0=m16trace_59fcb5b72994_ldx(xp), z1=m16trace_59fcb5b72994_ldx(xp+(XM >= 9 ? 32 : 8));
'''),
('''if constexpr (!NOX && (XM == 7 || XM == 8 || XM == 11)) {
''', '''if constexpr (XM == 7 || XM == 8 || XM == 11) {
'''),
('''p);
} else {
''', '''p);
} else {
int4 current[RT][NL];
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int z=0;z<NL;++z)current[j][z]=w[s][j][z];
if(si+ST<KU)load(s,si+ST);
'''),
('''T);
 r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
''', '''T);
m16trace_59fcb5b72994_order_point(m, outp);
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
''', '''m16trace_59fcb5b72994_order_point(m, outp);
if constexpr (XM == 1 || XM == 4 || XM == 7 || XM == 8 || XM == 11) asm volatile("griddepcontrol.wait;" ::: "memory");
'''),
(''' xv[slot][n][0] = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp);
 xv[slot][n][1] = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp + (XM >= 9 ? 32 : 8));
''', '''xv[slot][n][0] = m16trace_59fcb5b72994_ldx(xp);
xv[slot][n][1] = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));
'''),
(''' for (int l = 0; l < NL; ++l) if constexpr (CP == 0 && !NOW) if (XM != 4 || tg == 0) w[slot][j][l] = r3_pool32_pooler_d9_cap2_a_m32x_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
''', '''for (int l = 0; l < NL; ++l) if (XM != 4 || tg == 0) w[slot][j][l] = m16trace_59fcb5b72994_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
'''),
(('''int4* rawring = reinterpret_cast<int4*>(smem + xbytes);
''' + _dd_blk139 + ''' const uint32_t dst=r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _dd_blk115 + '''#pragma unroll
for (int q=0; q<CP; ++q) stage_weights(q,q);
'''), ''),
(''' if constexpr (C12 && !RO) my_e = r3_pool32_pooler_d9_cap2_a_m32x_lde(esc + (size_t)gw * 32 + lane);
''', '''if constexpr (C12 && !RO) my_e = m16trace_59fcb5b72994_lde(esc + (size_t)gw * 32 + lane);
'''),
(''' } else *reinterpret_cast<uint4*>(dst) = r3_pool32_pooler_d9_cap2_a_m32x_ldx(src);
''', '''} else *reinterpret_cast<uint4*>(dst) = m16trace_59fcb5b72994_ldx(src);
'''),
(''' const uint32_t sa = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst);
''', '''const uint32_t sa = m16trace_59fcb5b72994_smem_u32(dst);
'''),
('''e();
}
''', '''e();
}
if constexpr (!(XM == 1 || XM == 4 || XM == 7 || XM == 8 || XM == 11)) asm volatile("griddepcontrol.wait;" ::: "memory");
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_cl_arrive();
''', '''m16trace_59fcb5b72994_cl_arrive();
'''),
(''' r3_pool32_pooler_d9_cap2_a_m32x_mbar_init(bar, 1);
 r3_pool32_pooler_d9_cap2_a_m32x_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
 r3_pool32_pooler_d9_cap2_a_m32x_fence_init();
''', '''m16trace_59fcb5b72994_mbar_init(bar, 1);
m16trace_59fcb5b72994_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
m16trace_59fcb5b72994_fence_init();
'''),
(''' rank = r3_pool32_pooler_d9_cap2_a_m32x_rank();
''', '''rank = m16trace_59fcb5b72994_rank();
'''),
(''' const uint32_t bar = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(&s_bar);
''', '''const uint32_t bar = m16trace_59fcb5b72994_smem_u32(&s_bar);
'''),
('''const int rawbytes = CP * WR * WK * RT * NL * 512;
const int wbytes = rawbytes + (XM == 4 ? CWR * CWK * RT * NA * 2048 : 0);
''', '''const int wbytes = XM == 4 ? CWR * CWK * RT * NA * 2048 : 0;
'''),
('''static_assert(!(DIAG & 512) || (CP > 0 && CKU > CP), "98k3 pool_trig32");
''', ''),
('''constexpr int NL = M32xFmt<FMT>::NL, NA = M32xFmt<FMT>::NA, MTT = MT * TG;
constexpr bool NOW = DIAG & 256;
constexpr bool C12 = (FMT == 1 || FMT == 3) && !NOW;
''', '''constexpr int NL = M32Fmt<FMT>::NL, NA = M32Fmt<FMT>::NA, MTT = MT * TG;
constexpr bool C12 = FMT == 1 || FMT == 3;
'''),
('''U1) {
''', '''U1) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
'''),
('''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
__global__ void __launch_bounds__(NTMAX,(NTMAX>256)?1:2) r3_pool32_pooler_d9_cap2_a_m32x_gemv(
''', '''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
__global__ void __launch_bounds__(NTMAX) m16trace_59fcb5b72994_gemv(
'''),
))

_src_LIVE_F16_SOURCE_d658 = _source_cpssm_names(('''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) cpssm_gemv(
const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
uint32_t U0, uint32_t U1, const F16Args f16a) {
if constexpr (cpssm_lpp_on<CN, CK>::v) cpssm_lpp_trig();
if (blockIdx.x >= (unsigned)F16_POOL_CTAS) {
f16_route_cta(f16a);
return;
}
const int f16_bx = (int)blockIdx.x - 0;
unsigned long long* fa_ts = f16a.ts;
if (threadIdx.x == 0) F16_STAMP(f16_bx, 0);
''' + _dd_blk064 + '''constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
constexpr bool C12 = FMT == 1 || FMT == 3;
''' + _dd_blk111 + '''constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
static_assert(!(DIAG & 256) || (CP > 0 && CKU % ST == 0 && (CKU - 1 - CP) / ST == CKU / ST - 2), "98k3 pool_trig16");
static_assert(RED == 0 && CS == 1 && CWR > 0 && CWK > 1 && CWR * CWK * 32 == NTMAX && CWR * CWK == 8 && CP > 0 && CN / (CWR * RT * 16) == F16_POOL_CTAS && CK == 8192 && MT == 2, "fold16 instance");
constexpr int F16_AOFF = CP * CWR * CWK * RT * NL * 512;
using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
OutT* out = reinterpret_cast<OutT*>(outp);
extern __shared__ __align__(16) unsigned char smem[];
__shared__ __align__(8) uint64_t s_bar;
const int rawbytes = CP * WR * WK * RT * NL * 512;
if constexpr (EMPTY) {
return;
} else {
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
''' + _dd_blk146 + '''const int gw = (blockIdx.y * GX + f16_bx) * NW + warp;
const int rt0 = (f16_bx * WR + wr) * RT;
const int c0 = (blockIdx.y * WK + wk) * KU;
const int TV = min(4 * MT, (m + 1) >> 1);
const uint32_t bar = cpssm_smem_u32(&s_bar);
uint32_t rank = 0;
if constexpr (PUSH) {
rank = cpssm_rank();
if (rank == 0 && tid == 0) {
const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
cpssm_mbar_init(bar, 1);
cpssm_mbar_expect(bar, parts * RT * TV * 128u);
cpssm_fence_init();
}
cpssm_cl_arrive();
}
uint32_t my_e = 0xFFFFFFFFu;
if constexpr (C12 && !RO) my_e = cpssm_lde(esc + (size_t)gw * 32 + lane);
const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
const size_t sstride = (size_t)G * (RT * NL * 32);
const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
int4* rawring = reinterpret_cast<int4*>(smem);
''' + _dd_blk006 + '''''' + _dd_blk010 + '''int4 w[ST][RT][NL];
uint4 xv[ST][MT][2];
auto load = [&](int slot, int s) {
''' + _dd_blk009 + '''for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
if constexpr (!NOX && !RO) {
#pragma unroll
for (int n = 0; n < MT; ++n) {
const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
xv[slot][n][0] = cpssm_ldxd<cpssm_lpp_on<CN, CK>::v>(xp);
xv[slot][n][1] = cpssm_ldxd<cpssm_lpp_on<CN, CK>::v>(xp + 8);
}
}
};
#pragma unroll
for (int s = 0; s < ST; ++s) load(s, s);
cpssm_order_point(m, outp);
float acc[NA][RT][MT][4];
#pragma unroll
for (int h = 0; h < NA; ++h)
''' + _dd_blk009 + '''''' + _dd_blk080 + '''if constexpr ((DIAG & 256) != 0) {
if (i + ST == KU) cpssm_p98_trig();
}
#pragma unroll
for (int s = 0; s < ST; ++s) {
const int si = i + s;
if (ST == 3 && si >= KU) break;
if constexpr (RO) {
''' + _dd_blk009 + '''for (int l = 0; l < NL; ++l)
fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
if (si + ST < KU) load(s, si + ST);
cpssm_order_point(m, outp);
} else {
if constexpr (CP > 0) {
''' + _dd_blk047 + '''const uint32_t src=cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _dd_blk034 + '''uint32_t A[RT][NA * 16];
#pragma unroll
for (int j = 0; j < RT; ++j) cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
if constexpr (CP > 0) stage_weights(si%CP,si+CP);
uint32_t b[MT][8];
#pragma unroll
for (int n = 0; n < MT; ++n) {
if constexpr (NOX) {
#pragma unroll
for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
} else {
b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
}
}
if (si + ST < KU) load(s, si + ST);
cpssm_order_point(m, outp);
if constexpr (C12) {
#pragma unroll
for (int j = 0; j < RT; ++j) {
const uint32_t useq = (uint32_t)(si * RT + j);
if ((nxt >> 18) == useq) {
do {
if (lane == (int)((nxt >> 13) & 31u)) cpssm_patch<NA * 16>(A[j], nxt);
++ep;
nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
} while ((nxt >> 18) == useq);
}
}
}
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n)
''' + _dd_blk101 + '''fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
} else {
cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
if constexpr (HILO) cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
}
}
}
}
}
if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
''' + _dd_blk037 + '''cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
} else {
if (fold == 0x9e3779b9u) cpssm_store(out, 1.f);
}
return;
} else {
float r[RT][MT][4];
''' + _dd_blk009 + '''''' + _dd_blk093 + '''const int row0 = f16_bx * RB;
if (NORED || (RED == 0 && WK == 1)) {
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n)
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
}
return;
}
if constexpr (!NORED) {
auto emit_full = [&](int idx, float4 v) {
const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
''' + _dd_blk122 + '''if (tok < m) cpssm_store(out + (size_t)tok * N + row, vv[c]);
''' + _dd_blk068 + '''if (tok < m) cpssm_store(out + (size_t)tok * N + row, vv[c]);
}
};
if constexpr (RED == 0 || RED == 1) {
float4* part = reinterpret_cast<float4*>(smem + rawbytes);
if (warp >= 4) asm volatile("bar.sync 2, 256;" ::: "memory");
const int NI = WR * RT * MT * 32;
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n)
part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
__syncthreads();
if (tid == 0) F16_STAMP(f16_bx, 3);
if constexpr (RED == 0) {
cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
} else {
float4* csum = part + (size_t)NW * RT * MT * 32;
cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
''' + _dd_blk067 + '''for (int q = 1; q < S; ++q) cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
emit_full(idx, v);
}
cl.sync();
}
} else {
const int NIc = WR * RT * TV * 8;
const int t = lane & 3, g = lane >> 2;
float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
if constexpr (RED == 2) {
cpssm_cl_wait();
if (t < TV) {
const uint32_t rbar = cpssm_mapa(bar, 0);
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n) {
const int tn = n * 4 + t;
if (tn < TV) {
const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
if (rank == 0) *dst = v;
else cpssm_st_async4(cpssm_mapa(cpssm_smem_u32(dst), 0), v, rbar);
}
}
}
if (rank != 0) return;
__syncthreads();
cpssm_wait_bar(bar);
cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
} else {
float4* part = recv + (size_t)S * NIc;
if (t < TV) {
''' + _dd_blk009 + '''for (int n = 0; n < MT; ++n)
if (n * 4 + t < TV)
part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
}
__syncthreads();
cpssm_cl_wait();
const uint32_t rbar = cpssm_mapa(bar, 0);
cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
float4* dst = recv + (size_t)rank * NIc + idx;
if (rank == 0) *dst = v;
else cpssm_st_async4(cpssm_mapa(cpssm_smem_u32(dst), 0), v, rbar);
});
if (rank != 0) return;
__syncthreads();
cpssm_wait_bar(bar);
cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
}
}
}
}
}
}
'''))

_src_LIVE_F1_SOURCE_0cd1 = _cuda_variant(_cuda_rename(_src_LIVE_F16_SOURCE_d658, (('dd_cap2_b_cpssm_store', 'v18s_store'), ('dd_cap2_b_cpssm_reduce', 'v18s_reduce'), ('dd_cap2_b_cpssm_cl_wait', 'v18s_cl_wait'), ('dd_cap2_b_cpssm_mapa', 'v18s_mapa'), ('dd_cap2_b_cpssm_wait_bar', 'v18s_wait_bar'))), (
('''x;
if (rank == 0) *dst = v;
else dd_cap2_b_cpssm_st_async4(v18s_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
''', '''x;
if (rank == 0) *dst = v;
else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);
'''),
('''part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
''', '''part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =
'''),
('''else dd_cap2_b_cpssm_st_async4(v18s_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
''', '''else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);
'''),
('''const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
''', '''const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);
'''),
('''float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
''', '''float4* recv = reinterpret_cast<float4*>(smem);
'''),
('''for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
''', '''for (int q = 1; q < S; ++q) v18s_add4(v, *cl.map_shared_rank(csum + idx, q));
'''),
('''v18s_reduce(part, NI, WK, NI, tid, nt, emit_full);
''', '''v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
'''),
('''if (tid == 0) F16_STAMP(f16_bx, 3);
''', '''if (tid == 0) F1_STAMP(blockIdx.x, 3);
'''),
('''part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
''', '''if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
'''),
('''float4* part = reinterpret_cast<float4*>(smem + rawbytes);
if (warp >= 4) asm volatile("bar.sync 2, 256;" ::: "memory");
const int NI = WR * RT * MT * 32;
''', '''float4* part = reinterpret_cast<float4*>(smem);
const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
'''),
('''t = [&](int idx, float4 v) {
''', '''t = [&](int idx, float4 v) {
if constexpr (OPT & 8) { emit_full(idx, v); return; }
'''),
('''const int row0 = f16_bx * RB;
''', '''const int row0 = blockIdx.x * RB;
'''),
('''}
if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
''', ''),
('''dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
''', ('''v18s_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
if constexpr (HILO) v18s_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
}
''' + _dd_blk049 + '''if (si + ST == KU - 1) v18s_p97_trig();
''')),
('''if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
''', '''if (lane == (int)((nxt >> 13) & 31u)) v18s_patch<NA * 16>(A[j], nxt);
'''),
('''}
if (si + ST < KU) load(s, si + ST);
dd_cap2_b_cpssm_order_point(m, outp);
''', '''}
if (si + ST < KU) load(s, si + ST);
if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
'''),
('''w;
}
}
''', '''w;
}
}
uint32_t A[RT][NA * 16];
#pragma unroll
for (int j = 0; j < RT; ++j) v18s_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
'''),
('''0u;
''', '''0u;
} else if constexpr (OPT & 2) {
const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);
b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
'''),
(('''if constexpr (CP > 0) {
''' + _dd_blk047 + '''const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _dd_blk034 + '''uint32_t A[RT][NA * 16];
#pragma unroll
for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
if constexpr (CP > 0) stage_weights(si%CP,si+CP);
'''), ''),
('''T);
dd_cap2_b_cpssm_order_point(m, outp);
''', '''T);
if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
'''),
('''if constexpr ((DIAG & 256) != 0) {
if (i + ST == KU) dd_cap2_b_cpssm_p98_trig();
}
''', ''),
('''e, 0);
''', ('''e, 0);
v18s_order_point(m, outp);
''' + _dd_blk048 + '''#endif
''')),
('''dd_cap2_b_cpssm_order_point(m, outp);
''', '''float4 f1w[4];
if constexpr (F1_WPRE != 0) f1_issue_w(f1a, f1w, smem, tid, warp, lane, (int)blockIdx.x);
if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
if constexpr (OPT & 1) {
if constexpr (PUSH) {
rank = v18s_rank();
if (rank == 0 && tid == 0) {
const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
v18s_mbar_init(bar, 1);
v18s_mbar_expect(bar, parts * RT * TV * 128u);
v18s_fence_init();
}
v18s_cl_arrive();
}
if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);
}
'''),
('''xv[slot][n][0] = dd_cap2_b_cpssm_ldxd<dd_cap2_b_cpssm_lpp_on<CN, CK>::v>(xp);
xv[slot][n][1] = dd_cap2_b_cpssm_ldxd<dd_cap2_b_cpssm_lpp_on<CN, CK>::v>(xp + 8);
''', '''xv[slot][n][0] = v18s_ldx(xp);
xv[slot][n][1] = v18s_ldx(xp + 8);
'''),
('''for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
if constexpr (!NOX && !RO) {
''', '''for (int l = 0; l < NL; ++l) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
if constexpr (!NOX && !RO && !(OPT & 2)) {
'''),
(_source_cpssm_names(('''int4* rawring = reinterpret_cast<int4*>(smem);
''' + _dd_blk006 + '''''' + _dd_blk010 + '''''')), ''),
('''uint32_t my_e = 0xFFFFFFFFu;
if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);
''', '''if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);
}
'''),
('''dd_cap2_b_cpssm_cl_arrive();
''', '''v18s_cl_arrive();
'''),
('''dd_cap2_b_cpssm_mbar_init(bar, 1);
dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
dd_cap2_b_cpssm_fence_init();
''', '''v18s_mbar_init(bar, 1);
v18s_mbar_expect(bar, parts * RT * TV * 128u);
v18s_fence_init();
'''),
('''rank = dd_cap2_b_cpssm_rank();
''', '''rank = v18s_rank();
'''),
('''const int TV = min(4 * MT, (m + 1) >> 1);
const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
uint32_t rank = 0;
''', '''const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
const uint32_t bar = v18s_smem_u32(&s_bar);
uint32_t rank = 0, my_e = 0xFFFFFFFFu;
if constexpr (!(OPT & 1)) {
'''),
('''const int gw = (blockIdx.y * GX + f16_bx) * NW + warp;
const int rt0 = (f16_bx * WR + wr) * RT;
''', '''const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
const int rt0 = (blockIdx.x * WR + wr) * RT;
'''),
('''const int rawbytes = CP * WR * WK * RT * NL * 512;
''', ''),
('''static_assert(!(DIAG & 256) || (CP > 0 && CKU % ST == 0 && (CKU - 1 - CP) / ST == CKU / ST - 2), "98k3 pool_trig16");
static_assert(RED == 0 && CS == 1 && CWR > 0 && CWK > 1 && CWR * CWK * 32 == NTMAX && CWR * CWK == 8 && CP > 0 && CN / (CWR * RT * 16) == F16_POOL_CTAS && CK == 8192 && MT == 2, "fold16 instance");
constexpr int F16_AOFF = CP * CWR * CWK * RT * NL * 512;
''', '''static_assert(RED == 0 && CS == 1 && MT == 1 && RT == 1 && ST == 1 && CWR * CWK * 32 == NTMAX && NTMAX == 1024 && (OPT & 2) != 0 && CN / (CWR * RT * 16) == F1_POOL_CTAS && CK == 8192, "fold1 instance");
static_assert(!(OPT & 64) || CKU > ST, "pool_trig: OPT bit 64 needs CKU > ST");
'''),
('''constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
''', '''constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;
'''),
('''const int f16_bx = (int)blockIdx.x - 0;
unsigned long long* fa_ts = f16a.ts;
if (threadIdx.x == 0) F16_STAMP(f16_bx, 0);
''', '''#if F1_ETRIG
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
if (threadIdx.x == 0) F1_STAMP(blockIdx.x, 0);
'''),
('''uint32_t U0, uint32_t U1, const F16Args f16a) {
if constexpr (dd_cap2_b_cpssm_lpp_on<CN, CK>::v) dd_cap2_b_cpssm_lpp_trig();
if (blockIdx.x >= (unsigned)F16_POOL_CTAS) {
f16_route_cta(f16a);
''', '''uint32_t U0, uint32_t U1, const F1Args f1a) {
if (blockIdx.x >= (unsigned)F1_POOL_CTAS) {
f1_route_cta(f1a);
'''),
('''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
''', '''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) v18s_gemv(
'''),
))

_src_LIVE_NR8_FOLD_143e = _cuda_variant(_cuda_rename(_src_LIVE_F1_SOURCE_0cd1, (('v18s_store', 'smallm2_store'), ('v18s_reduce', 'smallm2_reduce'), ('v18s_ldx', 'smallm2_ldx'), ('F1_STAMP', 'F8_STAMP'), ('v18s_order_point', 'smallm2_order_point'), ('Sm3Fmt', 'Smallm2Fmt'), ('v18s_rank', 'smallm2_rank'), ('v18s_mbar_init', 'smallm2_mbar_init'), ('v18s_mbar_expect', 'smallm2_mbar_expect'), ('v18s_lde', 'smallm2_lde'), ('v18s_mma', 'smallm2_mma'), ('v18s_cl_wait', 'smallm2_cl_wait'), ('v18s_mapa', 'smallm2_mapa'), ('v18s_wait_bar', 'smallm2_wait_bar'))), (
('''x;
if (rank == 0) *dst = v;
else v18s_st_async4(smallm2_mapa(v18s_smem_u32(dst), 0), v, rbar);
''', '''x;
if (rank == 0) *dst = v;
else smallm2_st_async4(smallm2_mapa(smallm2_smem_u32(dst), 0), v, rbar);
'''),
('''else v18s_st_async4(smallm2_mapa(v18s_smem_u32(dst), 0), v, rbar);
''', '''else smallm2_st_async4(smallm2_mapa(smallm2_smem_u32(dst), 0), v, rbar);
'''),
('''for (int q = 1; q < S; ++q) v18s_add4(v, *cl.map_shared_rank(csum + idx, q));
''', '''for (int q = 1; q < S; ++q) smallm2_add4(v, *cl.map_shared_rank(csum + idx, q));
'''),
('''#endif
#if F1_RPUB >= 0
if (si == F1_RPUB && warp == 0) {
asm volatile("bar.sync 1, 1024;" ::: "memory");
if (lane == 0) f1_red_rel(f1a.cnt);
if (tid == 0) F8_STAMP(blockIdx.x, 4);
}
#endif
if constexpr ((OPT & 64) != 0) {
if (si + ST == KU - 1) v18s_p97_trig();
''', ''),
('''#if F1_RIT >= 0
if (si == F1_RIT) {
f1_router_smem(f1a.part, smem, tid, warp, lane, (int)blockIdx.x);
''', '''if constexpr ((OPT & 64) != 0) {
if (si + ST == KU - 1) smallm2_p98_trig();
}
if constexpr (F8_RIT >= 0) {
if (si == F8_RIT) {
f8_router_phase(f8a.part, f8a.cnt, smem, warp, lane);
'''),
('''if (lane == (int)((nxt >> 13) & 31u)) v18s_patch<NA * 16>(A[j], nxt);
''', '''if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
'''),
('''for (int j = 0; j < RT; ++j) v18s_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
''', '''for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
'''),
('''#else
f1_issue_x(f1a, smem, tid, warp, lane, (int)blockIdx.x);
#endif
''', '''}
'''),
('''if constexpr (F1_WPRE == 0) f1_issue_w(f1a, f1w, smem, tid, warp, lane, (int)blockIdx.x);
#if F1_RIT < 0
f1_router_phase(f1a, f1w, smem, tid, warp, lane, (int)blockIdx.x);
''', '''if constexpr (F8_WPRE == 0) f8_issue_w(f8a.w32, smem + F8_ROFF, tid, (int)blockIdx.x);
f8_issue_x(f8a.x32, smem + F8_ROFF, tid, (int)blockIdx.x);
if constexpr (F8_RIT < 0) {
f8_router_phase(f8a.part, f8a.cnt, smem, warp, lane);
'''),
('''#if F1_PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
''', '''if constexpr ((OPT & 2) != 0) smallm2_lpp_wait();
'''),
(('''1) {
''' + _dd_blk019 + '''v18s_fence_init();
}
v18s_cl_arrive();
'''), ('''1) {
''' + _dd_blk019 + '''v18s_fence_init();
}
smallm2_cl_arrive();
''')),
(('''1) {
''' + _dd_blk019 + '''v18s_fence_init();
'''), ('''1) {
''' + _dd_blk019 + '''smallm2_fence_init();
''')),
('''float4 f1w[4];
if constexpr (F1_WPRE != 0) f1_issue_w(f1a, f1w, smem, tid, warp, lane, (int)blockIdx.x);
''', '''if constexpr ((OPT & 2) != 0) {
}
'''),
('''}
}
};
''', '''}
}
};
if constexpr ((OPT & 2) == 0) {
smallm2_lpp_wait();
}
'''),
('''for (int l = 0; l < NL; ++l) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
''', '''for (int l = 0; l < NL; ++l) w[slot][j][l] = smallm2_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
'''),
('''s_cl_arrive();
}
if constexpr (C12 && !RO) my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);
}
''', '''s_cl_arrive();
}
if constexpr (C12 && !RO) my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);
}
if constexpr (F8_WPRE != 0) f8_issue_w(f8a.w32, smem + F8_ROFF, tid, (int)blockIdx.x);
'''),
('''v18s_cl_arrive();
''', '''smallm2_cl_arrive();
'''),
('''v18s_fence_init();
''', '''smallm2_fence_init();
'''),
('''const uint32_t bar = v18s_smem_u32(&s_bar);
''', '''const uint32_t bar = smallm2_smem_u32(&s_bar);
'''),
('''static_assert(RED == 0 && CS == 1 && MT == 1 && RT == 1 && ST == 1 && CWR * CWK * 32 == NTMAX && NTMAX == 1024 && (OPT & 2) != 0 && CN / (CWR * RT * 16) == F1_POOL_CTAS && CK == 8192, "fold1 instance");
static_assert(!(OPT & 64) || CKU > ST, "pool_trig: OPT bit 64 needs CKU > ST");
''', '''static_assert(!(OPT & 64) || CKU > ST, "98k3 pool_trig8");
static_assert(RED == 0 && CS == 1 && MT == 1 && CWR * CWK * 32 == NTMAX && NTMAX == 1024 && (OPT & 2) != 0 && CN / (CWR * RT * 16) == F8_POOL_CTAS && CK == 8192, "fold8 instance");
'''),
('''#if F1_ETRIG
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
''', '''unsigned long long* fa_ts = f8a.ts;
'''),
('''uint32_t U0, uint32_t U1, const F1Args f1a) {
if (blockIdx.x >= (unsigned)F1_POOL_CTAS) {
f1_route_cta(f1a);
''', '''uint32_t U0, uint32_t U1, const F8Args f8a) {
smallm2_lpp_trig();
if (blockIdx.x >= (unsigned)F8_POOL_CTAS) {
#if F8_R1
f8_route_cta1(f8a);
#else
f8_route_cta(f8a);
#endif
'''),
('''__global__ void __launch_bounds__(NTMAX) v18s_gemv(
''', '''__global__ void __launch_bounds__(NTMAX) smallm2_gemv(
'''),
))

_src_TRP = ('''extern "C" __global__ void __launch_bounds__(NTH, 1)
sbw(const u16* __restrict__ qkv, int rowstride, const int* __restrict__ seq_lens, const i64* __restrict__ cache_loc,
''' + _dd_blk069 + '''#if TRIG == 0
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
const int cl = blockIdx.x / CS, h = cl / NG, ja = TPC * (cl - h * NG);
 const int seq_ld = ldg_nc(seq_lens); 
''' + _dd_blk119 + '''#if TRACE
if (t == 0) { u32 sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); dbg[(blockIdx.x * 16 + 14) * 2] = sm_ + 1; }
#endif
const int g = lane >> 2, q = lane & 3;
const bool okw = warp < NWO;
const bool nkr = rank < 8 && rank < ja + TPC;
const bool nkw = warp == NWO && nkr;
const int nthr = nkr ? NTH : 256;
const u32 wb = sb + OFF_W + warp * WREG;
const float ks = ldg_ncf(ks_ptr), vs = ldg_ncf(vs_ptr);
const float fq = t < 256 ? ldg_ncf(inv_freq + (t & 31)) : 0.f;
i64 nloc = 0;
 if (nkw) { nloc = ldg_nc64(cache_loc + rank);
sts128(wb + TILE_V + (lane >> 2) * VRS + 16 * (lane & 3), 0u, 0u, 0u, 0u);
sts128(wb + TILE_V + (8 + (lane >> 2)) * VRS + 16 * (lane & 3), 0u, 0u, 0u, 0u);
sts128(wb + TILE_K + (8 + (lane >> 2)) * 64 + 16 * (lane & 3), 0u, 0u, 0u, 0u); }
const int sbase = 128 * rank + 16 * warp;
int seq = npg, smin = 0, ent = 0, pr = 0;
#pragma unroll 1
for (int pass = 0; pass < 2; ++pass) {
smin = max(2048 - seq, 2049 + ja - window);
ent = 0; pr = 0;
{ const int s = sbase + lane;
if (okw && lane < 16 && s >= smin) { int pq; pdiv(seq - 2048 + s, page, rcpf((float)page), pq, pr); ent = ldg_nc(pt + pq); } }
if (pass == 0) { TRP(1) if (seq_ld == npg) break; seq = seq_ld; }
}
if (okw) {
const int sl = ent * page + pr, c = lane & 3;
#pragma unroll
for (int v = 0; v < 4; ++v) {
const int ri = (lane >> 2) + 8 * (v & 1), isv = v >> 1;
const int sr = __shfl_sync(~0u, sl, ri);
if (sbase + ri >= smin) cp16(wb + (isv ? TILE_V + ri * VRS : TILE_K + ri * 64) + 16 * c, (isv ? vc : kc) + ((i64)sr * 2 + h) * 64 + 16 * c);
else if (isv) sts128(wb + TILE_V + ri * VRS + 16 * c, 0u, 0u, 0u, 0u); }
cp_commit();
}
TRP(3)
if (t < 256) { float s_, c_; rope_sc((float)(seq + (t >> 5)) * fq, s_, c_); sts64f(sb + OFF_SC + 8 * t, s_, c_); }
bar_sync(1, NTH);
#if PDLW
if (window == 0x7fffffff) asm volatile("trap;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
TRP(11)
#if TRIG == 1
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
if (!okw && !nkw) return;
constexpr int RW = NR / 8;
uint2 qr[RW / 2];
if (okw) {
#pragma unroll
for (int ps = 0; ps < RW / 2; ++ps) {
const int r = RW * warp + 2 * ps + (lane >> 4);
const u64 v = ldq64(qkv + (i64)(ja + (r >> 3)) * rowstride + (8 * h + (r & 7)) * 64 + 4 * (lane & 15));
qr[ps] = make_uint2((u32)v, (u32)(v >> 32));
} }
u32 gw = 0;
if (warp < RPO) { const int r = rank * RPO + warp;
gw = ldq32(qkv + (i64)(ja + (r >> 3)) * rowstride + 1280 + (8 * h + (r & 7)) * 64 + 2 * lane); }
u64 nka = 0, nva = 0;
if (nkw) { const u16* p = qkv + (i64)rank * rowstride + 1024 + 64 * h + 4 * (lane & 15);
nka = ldq64(p); nva = ldq64(p + 128); }
 const float scl = sm_scale * qk_factor * ks * 1.4426950408889634f;
if (okw) {
const int l16 = lane & 15;
#pragma unroll
for (int ps = 0; ps < RW / 2; ++ps) {
const int r = RW * warp + 2 * ps + (lane >> 4);
const float x0 = bf2f(qr[ps].x & 0xffff), x1 = bf2f(qr[ps].x >> 16), x2 = bf2f(qr[ps].y & 0xffff), x3 = bf2f(qr[ps].y >> 16);
#if TRACE
if (ps == 0) { float xs_ = x0 + x1 + x2 + x3; asm volatile("" :: "f"(xs_)); TRP(12) }
#endif
float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
#pragma unroll
for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(~0u, ss, m);
const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * scl;
const float4 cs = lds128f(sb + OFF_SC + ((ja + (r >> 3)) * 32 + 2 * l16) * 8);
const int mt = r >> 4, gg = r & 7, eh = (r >> 3) & 1;
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int p = 2 * l16 + u;
const float sn = u ? cs.z : cs.x, cn = u ? cs.w : cs.y;
const float xe = (u ? x2 : x0) * sc, xo = (u ? x3 : x1) * sc;
const int lp = 4 * gg + (p >> 3), kk = (p >> 1) & 3, ri = 2 * (p & 1) + eh;
*(u32*)(smem + OFF_QF + (((mt * 4 + kk) * 32 + lp) * 4 + ri) * 4) = pack_f16(xe * cn - xo * sn, xe * sn + xo * cn); } } }
if (nkw) {
const int j = rank, pc = lane & 15;
const u32 kw[2] = {(u32)nka, (u32)(nka >> 32)}, vw[2] = {(u32)nva, (u32)(nva >> 32)};
float ss = 0.f;
#pragma unroll
for (int z = 0; z < 2; ++z) { const float e = bf2f(kw[z] & 0xffff), o = bf2f(kw[z] >> 16); ss = fmaf(e, e, fmaf(o, o, ss)); }
#pragma unroll
for (int m = 1; m < 16; m *= 2) ss += __shfl_xor_sync(~0u, ss, m);
const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float4 cs = lds128f(sb + OFF_SC + (j * 32 + 2 * pc) * 8);
u32 k8 = 0, v8 = 0;
#pragma unroll
for (int z = 0; z < 2; ++z) {
const float s = z ? cs.z : cs.x, c = z ? cs.w : cs.y;
float e = bf2f(kw[z] & 0xffff) * sc, o = bf2f(kw[z] >> 16) * sc;
round_bf16_pair(e, o);
float ke = e * c - o * s, ko = e * s + o * c; round_bf16_pair(ke, ko);
k8 |= (u32)to_e4m3x2(round_bf16(ke / ks), round_bf16(ko / ks)) << (16 * z);
v8 |= (u32)to_e4m3x2(round_bf16(bf2f(vw[z] & 0xffff) / vs), round_bf16(bf2f(vw[z] >> 16) / vs)) << (16 * z); }
if (lane < 16) { *(u32*)(smem + (wb - sb) + TILE_K + 4 * pc) = k8; *(u32*)(smem + (wb - sb) + TILE_V + 4 * pc) = v8; }
if (lane < 16 && j >= ja && j < ja + TPC) {
*(u32*)(kc + (nloc * 2 + h) * 64 + 4 * pc) = k8;
*(u32*)(vc + (nloc * 2 + h) * 64 + 4 * pc) = v8; } }
TRP(13)
bar_sync(3, nthr);
u32 qa[MT][4][4];
''' + _dd_blk136 + '''for (int kk = 0; kk < 4; ++kk) { const uint4 v = lds128(sb + OFF_QF + ((mt * 4 + kk) * 32 + lane) * 16);
qa[mt][kk][0] = v.x; qa[mt][kk][1] = v.y; qa[mt][kk][2] = v.z; qa[mt][kk][3] = v.w; }
TRP(2)
if (okw) cp_wait0();
__syncwarp();
TRP(4)
const int nnt = okw ? 2 : 1;
float sv[MT][2][4];
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
for (int mt = 0; mt < MT; ++mt) { sv[mt][nt][0] = sv[mt][nt][1] = sv[mt][nt][2] = sv[mt][nt][3] = 0.f; }
if (nt < nnt) {
const uint4 kx = lds128(wb + TILE_K + (8 * nt + g) * 64 + 16 * q);
const u32 kw4[4] = {kx.x, kx.y, kx.z, kx.w};
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const u32 b0 = unpack_lo(kw4[kk]), b1 = unpack_hi(kw4[kk]);
#pragma unroll
for (int mt = 0; mt < MT; ++mt) mma_f16f(sv[mt][nt], qa[mt][kk][0], qa[mt][kk][1], qa[mt][kk][2], qa[mt][kk][3], b0, b1); } } }
float mx[MT][2];
u32 pb[MT][2][2];
''' + _dd_blk136 + '''for (int e = 0; e < 2; ++e) {
const int jr = ja + 2 * mt + e;
const int thr = max(2048 - seq, 2049 + jr - window);
float m = NEG_INF;
#pragma unroll
for (int nt = 0; nt < 2; ++nt)
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int kix = 8 * nt + 2 * q + u;
const bool vis = okw ? (sbase + kix >= thr) : (nt == 0 && kix == 0 && rank <= jr && jr - rank < window);
float& s = sv[mt][nt][2 * e + u];
s = vis ? s : NEG_INF;
m = fmaxf(m, s); }
m = fmaxf(m, __shfl_xor_sync(~0u, m, 1)); m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
mx[mt][e] = m;
const float mb = (m == NEG_INF ? 0.f : m) - 15.f;
pb[mt][e][0] = pack_f16(ex2(sv[mt][0][2 * e] - mb), ex2(sv[mt][0][2 * e + 1] - mb));
pb[mt][e][1] = okw ? pack_f16(ex2(sv[mt][1][2 * e] - mb), ex2(sv[mt][1][2 * e + 1] - mb)) : 0u; }
TRP(5)
float oa[4][2 * MT][4], la[2 * MT][4];
#pragma unroll
for (int on = 0; on < 2 * MT; ++on) {
la[on][0] = la[on][1] = la[on][2] = la[on][3] = 0.f;
#pragma unroll
for (int d = 0; d < 4; ++d) oa[d][on][0] = oa[d][on][1] = oa[d][on][2] = oa[d][on][3] = 0.f; }
{ const u32 vu = wb + TILE_V + (2 * q) * VRS + 8 * g;
const uint2 A = lds64(vu), B = lds64(vu + VRS);
uint2 C = make_uint2(0u, 0u), D = make_uint2(0u, 0u);
if (okw) { C = lds64(vu + 8 * VRS); D = lds64(vu + 9 * VRS); }
#pragma unroll
for (int hw = 0; hw < 2; ++hw) {
const u32 wa = hw ? A.y : A.x, wbb = hw ? B.y : B.x, wc = hw ? C.y : C.x, wd = hw ? D.y : D.x;
const u32 x0 = __byte_perm(wa, wbb, 0x5140), x1 = __byte_perm(wa, wbb, 0x7362);
const u32 y0 = __byte_perm(wc, wd, 0x5140), y1 = __byte_perm(wc, wd, 0x7362);
const u32 a00 = unpack_lo(x0), a01 = unpack_hi(x0), a02 = unpack_lo(y0), a03 = unpack_hi(y0);
const u32 a10 = unpack_lo(x1), a11 = unpack_hi(x1), a12 = unpack_lo(y1), a13 = unpack_hi(y1);
''' + _dd_blk136 + '''for (int e = 0; e < 2; ++e) {
mma_f16f(oa[2 * hw][2 * mt + e], a00, a01, a02, a03, pb[mt][e][0], pb[mt][e][1]);
mma_f16f(oa[2 * hw + 1][2 * mt + e], a10, a11, a12, a13, pb[mt][e][0], pb[mt][e][1]); } }
const u32 ONES = 0x3c003c00u;
''' + _dd_blk136 + '''for (int e = 0; e < 2; ++e) mma_f16f(la[2 * mt + e], ONES, ONES, ONES, ONES, pb[mt][e][0], pb[mt][e][1]); }
TRP(6)
__syncwarp();
{ const int sw = (q & 1) | ((q & 2) << 1);
#pragma unroll
for (int on = 0; on < 2 * MT; ++on) {
const int mt = on >> 1, e = on & 1;
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int row = 8 * on + 2 * q + u;
const u32 rb = wb + row * 256;
sts128f(rb + 16 * ((2 * g) ^ sw), oa[0][on][u], oa[0][on][2 + u], oa[1][on][u], oa[1][on][2 + u]);
sts128f(rb + 16 * ((2 * g + 1) ^ sw), oa[2][on][u], oa[2][on][2 + u], oa[3][on][u], oa[3][on][2 + u]);
const float mrow = __shfl_sync(~0u, mx[mt][e], 4 * (2 * q + u));
if (g == 0) sts64f(sb + OFF_ML + (warp * NR + row) * 8, mrow, la[on][u]); } } }
bar_sync(2, nthr);
TRP(7)
if (!okw) return;
const int nwp = nkr ? 9 : 8;
cl_wait();
#pragma unroll
for (int k = 0; k < NR / 16; ++k) {
const int row = (t >> 4) + 16 * k, c = t & 15;
const int swr = ((row >> 1) & 1) | (((row >> 1) & 2) << 1);
float M = NEG_INF, mw[9], lw[9];
#pragma unroll
for (int w = 0; w < 9; ++w) {
mw[w] = NEG_INF; lw[w] = 0.f;
if (w < nwp) { const uint2 ml = lds64(sb + OFF_ML + (w * NR + row) * 8); mw[w] = __uint_as_float(ml.x); lw[w] = __uint_as_float(ml.y); }
M = fmaxf(M, mw[w]); }
const float Mu = M == NEG_INF ? 0.f : M;
float L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
for (int w = 0; w < 9; ++w) {
if (w < nwp) {
const float wt = ex2(mw[w] - Mu);
const float4 o = lds128f(sb + OFF_W + w * WREG + row * 256 + 16 * (c ^ swr));
L = fmaf(wt, lw[w], L);
a0 = fmaf(wt, o.x, a0); a1 = fmaf(wt, o.y, a1); a2 = fmaf(wt, o.z, a2); a3 = fmaf(wt, o.w, a3); } }
const int own = row / RPO, lr = row - own * RPO;
const u32 rbar = cl_map(bar, own);
st_async4(cl_map(sb + OFF_RX + (rank * RPO + lr) * 256 + 16 * c, own), rbar, a0, a1, a2, a3);
if (c == 0) st_async2(cl_map(sb + OFF_RML + (rank * RPO + lr) * 8, own), rbar, M, L); }
TRP(8)
if (warp < RPO) {
while (!mbar_try(bar, 0)) { }
TRP(9)
const int lr = warp, r = rank * RPO + lr;
float mz[CS], lz[CS], mxm = NEG_INF;
#pragma unroll
for (int z = 0; z < CS; ++z) { const uint2 ml = lds64(sb + OFF_RML + (z * RPO + lr) * 8);
mz[z] = __uint_as_float(ml.x); lz[z] = __uint_as_float(ml.y); mxm = fmaxf(mxm, mz[z]); }
const float mu = mxm == NEG_INF ? 0.f : mxm;
float den = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
for (int z = 0; z < CS; ++z) { const float w = ex2(mz[z] - mu);
const uint2 x = lds64(sb + OFF_RX + (z * RPO + lr) * 256 + 8 * lane);
den = fmaf(lz[z], w, den);
''' + _dd_blk060 + '''const float sg0 = rcpf(1.f + __expf(-bf2f(gw & 0xffff))), sg1 = rcpf(1.f + __expf(-bf2f(gw >> 16)));
((u32*)out)[(ja + (r >> 3)) * 512 + (8 * h + (r & 7)) * 32 + lane] = pack_bf16(o0 * rs * sg0, o1 * rs * sg1);
TRP(10)
}
}
''')

_src_pp_dd_decodediet_CPSSM_5acb = _cuda_variant(_src_LIVE_F16_SOURCE_d658, (
(''');
if (tid == 0) F16_STAMP(f16_bx, 3''', ''),
('''if (warp >= 4) asm volatile("bar.sync 2, 256;" ::: "memory");
''', ''),
('= f16_bx', '= blockIdx.x'),
(''');
}
if (tid == 0) F16_STAMP(f16_bx, 1);
if (warp < 4) {
asm volatile("cp.async.wait_group %0;" :: "n"(CP) : "memory");
asm volatile("bar.sync 1, 128;" ::: "memory");
f16_router_mma(x, smem + F16_AOFF, f16a.part, warp, lane, f16_bx);
asm volatile("bar.sync 1, 128;" ::: "memory");
asm volatile("bar.arrive 2, 256;" ::: "memory");
if (tid == 0) f16_red_rel(f16a.cnt);
if (tid == 0) F16_STAMP(f16_bx, 2''', ''),
('''if (warp < 4) f16_issue_a(f16a.wf, smem + F16_AOFF, tid, f16_bx);
''', ''),
(' (f16_bx', ' (blockIdx.x'),
('+ f16_bx', '+ blockIdx.x'),
('''static_assert(RED == 0 && CS == 1 && CWR > 0 && CWK > 1 && CWR * CWK * 32 == NTMAX && CWR * CWK == 8 && CP > 0 && CN / (CWR * RT * 16) == F16_POOL_CTAS && CK == 8192 && MT == 2, "fold16 instance");
constexpr int F16_AOFF = CP * CWR * CWK * RT * NL * 512;
''', ''),
('''if (blockIdx.x >= (unsigned)F16_POOL_CTAS) {
f16_route_cta(f16a);
return;
}
const int f16_bx = (int)blockIdx.x - 0;
unsigned long long* fa_ts = f16a.ts;
if (threadIdx.x == 0) F16_STAMP(f16_bx, 0);
''', ''),
(', const F16Args f16a', ''),
))

_src_pp_BUNDLE_QKV_a7d1 = _cuda_variant(_cuda_rename(_src_pp_dd_decodediet_CPSSM_5acb, (('dd_cap2_b_cpssm_store', 'qs_literal_owner5_decode5_store'), ('dd_cap2_b_cpssm_reduce', 'qs_literal_owner5_decode5_reduce'), ('dd_cap2_b_cpssm_mma', 'qs_literal_owner5_decode5_mma'), ('dd_cap2_b_cpssm_cl_wait', 'qs_literal_owner5_decode5_cl_wait'), ('dd_cap2_b_cpssm_mapa', 'qs_literal_owner5_decode5_mapa'), ('dd_cap2_b_cpssm_wait_bar', 'qs_literal_owner5_decode5_wait_bar'))), (
('''x;
if (rank == 0) *dst = v;
else dd_cap2_b_cpssm_st_async4(qs_literal_owner5_decode5_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
''', '''x;
if (rank == 0) *dst = v;
else qs_literal_owner5_decode5_st_async4(qs_literal_owner5_decode5_mapa(qs_literal_owner5_decode5_smem_u32(dst), 0), v, rbar);
'''),
('''else dd_cap2_b_cpssm_st_async4(qs_literal_owner5_decode5_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
''', '''else qs_literal_owner5_decode5_st_async4(qs_literal_owner5_decode5_mapa(qs_literal_owner5_decode5_smem_u32(dst), 0), v, rbar);
'''),
('''float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
''', '''float4* recv = reinterpret_cast<float4*>(smem);
'''),
('''for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
''', '''for (int q = 1; q < S; ++q) qs_literal_owner5_decode5_add4(v, *cl.map_shared_rank(csum + idx, q));
'''),
('''if constexpr (RED == 0 || RED == 1) {
float4* part = reinterpret_cast<float4*>(smem + rawbytes);
''', _source_qkv5_names(('''if constexpr (RED == 5 || RED == 6) {
const int NI = WR * RT * TV * 8, OWN = NI / S;
float4* recv = reinterpret_cast<float4*>(smem);
const int t = lane & 3, g = lane >> 2;
qkv5_cl_wait();
''' + _dd_blk142 + '''else qkv5_st_async4(qkv5_mapa(qkv5_smem_u32(dst), owner), v, qkv5_mapa(bar, owner));
''' + _dd_blk038 + '''qkv5_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) {push(idx, rank, v);});
}
__syncthreads();
qkv5_wait_bar(bar);
qkv5_reduce(recv, OWN, S * (RED == 5 ? WK : 1), OWN, tid, nt,
[&](int idx, float4 v) {emit_compact(rank * OWN + idx, v);});
} else if constexpr (RED == 0 || RED == 1) {
float4* part = reinterpret_cast<float4*>(smem);
'''))),
('''if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
''', ''),
('''if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
''', '''if (lane == (int)((nxt >> 13) & 31u)) qs_literal_owner5_decode5_patch<NA * 16>(A[j], nxt);
'''),
('''}
if (si + ST < KU) load(s, si + ST);
dd_cap2_b_cpssm_order_point(m, outp);
''', '''}
if (si + ST < KU) load(s, si + ST);
qs_literal_owner5_decode5_order_point(m, outp);
'''),
('''for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
if constexpr (CP > 0) stage_weights(si%CP,si+CP);
''', '''for (int j = 0; j < RT; ++j) qs_literal_owner5_decode5_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
'''),
(('''if constexpr (CP > 0) {
''' + _dd_blk047 + '''const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _dd_blk034 + ''''''), ''),
('''T);
dd_cap2_b_cpssm_order_point(m, outp);
''', '''T);
qs_literal_owner5_decode5_order_point(m, outp);
'''),
('''if constexpr ((DIAG & 256) != 0) {
if (i + ST == KU) dd_cap2_b_cpssm_p98_trig();
}
''', ''),
('''dd_cap2_b_cpssm_order_point(m, outp);
''', '''qs_literal_owner5_decode5_order_point(m, outp);
'''),
('''xv[slot][n][0] = dd_cap2_b_cpssm_ldxd<dd_cap2_b_cpssm_lpp_on<CN, CK>::v>(xp);
xv[slot][n][1] = dd_cap2_b_cpssm_ldxd<dd_cap2_b_cpssm_lpp_on<CN, CK>::v>(xp + 8);
''', '''xv[slot][n][0] = qs_literal_owner5_decode5_ldx(xp);
xv[slot][n][1] = qs_literal_owner5_decode5_ldx(xp + 8);
'''),
('''for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
''', '''for (int l = 0; l < NL; ++l) w[slot][j][l] = qs_literal_owner5_decode5_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
'''),
(_source_cpssm_names(('''int4* rawring = reinterpret_cast<int4*>(smem);
''' + _dd_blk006 + '''#pragma unroll
for (int q=0; q<CP; ++q) stage_weights(q,q);
if constexpr (cpssm_lpp_on<CN, CK>::v) {
if constexpr (cpssm_lpp_on<CN, CK>::pf > 0) {
if (lane < cpssm_lpp_on<CN, CK>::pf && CP + lane < KU) cpssm_lpp_pfl2(wp + (size_t)(CP + lane) * sstride + (size_t)gw * (RT * NL * 32), (uint32_t)(RT * NL * 512));
}
cpssm_lpp_wait();
}
''')), ''),
('''if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);
''', '''if constexpr (C12 && !RO) my_e = qs_literal_owner5_decode5_lde(esc + (size_t)gw * 32 + lane);
'''),
('''dd_cap2_b_cpssm_cl_arrive();
''', '''}
qs_literal_owner5_decode5_cl_arrive();
'''),
('''rank = dd_cap2_b_cpssm_rank();
if (rank == 0 && tid == 0) {
const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
dd_cap2_b_cpssm_mbar_init(bar, 1);
dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
dd_cap2_b_cpssm_fence_init();
''', _source_qkv5_names(('''rank = qkv5_rank();
''' + _dd_blk090 + ''''''))),
('''const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
''', '''const uint32_t bar = qs_literal_owner5_decode5_smem_u32(&s_bar);
'''),
('''const int rawbytes = CP * WR * WK * RT * NL * 512;
''', ''),
('''constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
static_assert(!(DIAG & 256) || (CP > 0 && CKU % ST == 0 && (CKU - 1 - CP) / ST == CKU / ST - 2), "98k3 pool_trig16");
''', '''constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 5 || RED == 6) && !NORED && !RO && !EMPTY;
'''),
('''constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
''', '''constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
'''),
('''if constexpr (dd_cap2_b_cpssm_lpp_on<CN, CK>::v) dd_cap2_b_cpssm_lpp_trig();
''', '''asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
'''),
('''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
''', '''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) qs_literal_owner5_decode5_gemv(
'''),
))

_src_O95 = _cuda_variant(_src_LIVE_NR8_FOLD_143e, (
('''(tid == 0) F8_STAMP(blockIdx.x, 3);
if ''', ''),
(''');
}
}
if constexpr ((OPT & 64) != 0) {
if (si + ST == KU - 1) smallm2_p98_trig();
}
if constexpr (F8_RIT >= 0) {
if (si == F8_RIT) {
f8_router_phase(f8a.part, f8a.cnt, smem, warp, lane);
if (tid == 0) F8_STAMP(blockIdx.x, 2''', ''),
('''if constexpr ((OPT & 2) != 0) smallm2_lpp_wait();
if (tid == 0) F8_STAMP(blockIdx.x, 1);
if constexpr (F8_WPRE == 0) f8_issue_w(f8a.w32, smem + F8_ROFF, tid, (int)blockIdx.x);
f8_issue_x(f8a.x32, smem + F8_ROFF, tid, (int)blockIdx.x);
if constexpr (F8_RIT < 0) {
f8_router_phase(f8a.part, f8a.cnt, smem, warp, lane);
if (tid == 0) F8_STAMP(blockIdx.x, 2''', 'smallm2_o95_wait('),
('''e, 0);
''', '''e, 0);
if constexpr ((OPT & 2) != 0 && smallm2_o95_pre >= ST) {
'''),
('''load(s, s);
if constexpr ((OPT & 2) != 0) {''', '''{
if constexpr ((OPT & 2) != 0) {
if (s == smallm2_o95_pre) {
smallm2_order_point(m, outp);
smallm2_o95_wait();
}
}
load(s, s);'''),
('''{
smallm2_lpp_wait();
}''', 'smallm2_o95_wait();'),
('''if constexpr (F8_WPRE != 0) f8_issue_w(f8a.w32, smem + F8_ROFF, tid, (int)blockIdx.x);
''', ''),
('''static_assert(!(OPT & 64) || CKU > ST, "98k3 pool_trig8");
static_assert(RED == 0 && CS == 1 && MT == 1 && CWR * CWK * 32 == NTMAX && NTMAX == 1024 && (OPT & 2) != 0 && CN / (CWR * RT * 16) == F8_POOL_CTAS && CK == 8192, "fold8 instance");
''', ''),
(''', const F8Args f8a) {
smallm2_lpp_trig();
if (blockIdx.x >= (unsigned)F8_POOL_CTAS) {
#if F8_R1
f8_route_cta1(f8a);
#else
f8_route_cta(f8a);
#endif
return;
}
unsigned long long* fa_ts = f8a.ts;
if (threadIdx.x == 0) F8_STAMP(blockIdx.x, 0''', ''') {
smallm2_o95_trig('''),
('smallm2_gemv', 'o95_smallm2_gemv'),
))

_src_pp_tt_v10_sm2_SMALLM2 = _cuda_variant(_src_O95, (
('''1]);
}
''', '''1]);
}
}
if constexpr ((OPT & 64) != 0) {
if (si + ST == KU - 1) smallm2_p98_trig();
'''),
('''if constexpr ((OPT & 2) != 0 && smallm2_o95_pre >= ST) {
smallm2_order_point(m, outp);
smallm2_o95_wait();
}
''', ''),
('''for (int s = 0; s < ST; ++s) {
if constexpr ((OPT & 2) != 0) {
if (s == smallm2_o95_pre) {
smallm2_order_point(m, outp);
smallm2_o95_wait();
}
}
load(s, s);
}
''', '''for (int s = 0; s < ST; ++s) load(s, s);
'''),
('''if constexpr ((OPT & 2) == 0) smallm2_o95_wait();
''', ''),
('''Y;
''', '''Y;
static_assert(!(OPT & 64) || CKU > ST, "98k3 pool_trig8");
'''),
('''smallm2_o95_trig();
''', ''),
('''__global__ void __launch_bounds__(NTMAX) o95_smallm2_gemv(
''', '''__global__ void __launch_bounds__(NTMAX) smallm2_gemv(
'''),
))

_src_O95_ed8b = _cuda_variant(_src_LIVE_F1_SOURCE_0cd1, (
('''(tid == 0) F1_STAMP(blockIdx.x, 3);
if ''', ''),
(('''
''' + _dd_blk049 + '''if (si + ST == KU - 1) v18s_p97_trig();'''), ''),
(('''v18s_order_point(m, outp);
''' + _dd_blk048 + '''#endif'''), '''if constexpr ((OPT & 2) != 0 && v18s_o95_pre >= ST) {
v18s_order_point(m, outp);
v18s_o95_wait();
}'''),
('''load(s, s);
float4 f1w[4];
if constexpr (F1_WPRE != 0) f1_issue_w(f1a, f1w, smem, tid, warp, lane, (int)blockIdx.x);''', '''{
if constexpr ((OPT & 2) != 0) {
if (s == v18s_o95_pre) {
v18s_order_point(m, outp);
v18s_o95_wait();
}
}
load(s, s);
}'''),
('''}
}
};
''', '''}
}
};
if constexpr ((OPT & 2) == 0) v18s_o95_wait();
'''),
('''static_assert(RED == 0 && CS == 1 && MT == 1 && RT == 1 && ST == 1 && CWR * CWK * 32 == NTMAX && NTMAX == 1024 && (OPT & 2) != 0 && CN / (CWR * RT * 16) == F1_POOL_CTAS && CK == 8192, "fold1 instance");
static_assert(!(OPT & 64) || CKU > ST, "pool_trig: OPT bit 64 needs CKU > ST");
''', ''),
(''', const F1Args f1a) {
if (blockIdx.x >= (unsigned)F1_POOL_CTAS) {
f1_route_cta(f1a);
return;
}
#if F1_ETRIG
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
if (threadIdx.x == 0) F1_STAMP(blockIdx.x, 0''', ''') {
v18s_o95_trig('''),
('v18s_gemv', 'o95_v18s_gemv'),
))

_src_pp_V18S = _cuda_variant(_src_O95_ed8b, (
('''1]);
}
''', '''1]);
}
}
if constexpr ((OPT & 64) != 0) {
if (si + ST == KU - 1) v18s_p97_trig();
'''),
('''if constexpr ((OPT & 2) != 0 && v18s_o95_pre >= ST) {
v18s_order_point(m, outp);
v18s_o95_wait();
}
''', ''),
('''for (int s = 0; s < ST; ++s) {
if constexpr ((OPT & 2) != 0) {
if (s == v18s_o95_pre) {
v18s_order_point(m, outp);
v18s_o95_wait();
}
}
load(s, s);
}
''', '''for (int s = 0; s < ST; ++s) load(s, s);
'''),
('''if constexpr ((OPT & 2) == 0) v18s_o95_wait();
''', ''),
('''Y;
''', '''Y;
static_assert(!(OPT & 64) || CKU > ST, "pool_trig: OPT bit 64 needs CKU > ST");
'''),
('''v18s_o95_trig();
''', ''),
('''__global__ void __launch_bounds__(NTMAX) o95_v18s_gemv(
''', '''__global__ void __launch_bounds__(NTMAX) v18s_gemv(
'''),
))

_src_SBDHL = ('''extern "C" __global__ void __launch_bounds__(NT, 1)
sbdh_layer(const u16* __restrict__ qkv, const int* __restrict__ seq_lens, const i64* __restrict__ cache_loc,
''' + _dd_blk069 + '''const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
 const int seq_ld = ldg_nc(seq_lens); 
int seq = npg;
''' + _dd_blk119 + '''const int h = blockIdx.x / CS, qt = warp & 3, g = lane >> 2, q = lane & 3;
const uint4 fa = ldg_nc4(inv_freq + 8 * q), fb = ldg_nc4(inv_freq + 8 * q + 4);
const float ks = ldg_ncf(ks_ptr), vs = ldg_ncf(vs_ptr);
const float fl = ldg_ncf(inv_freq + lane);
 const i64 loc = ldg_nc64(cache_loc);
#if PRETOUCH
if (warp == 3) { for (int i = lane; i < npg; i += 32) { (void)ldg_nc32(kc + ((i64)i << 21)); (void)ldg_nc32(vc + ((i64)i << 21)); } }
#endif
int lo, n, cpr, rend, base, cnt;
int ent = 0, pr = 0;
for (int pass = 0; pass < 2; ++pass) {
lo = max(seq - window + 1, 0); n = seq - lo;
cpr = ((((n + 1 + CS - 1) / CS) + 31) >> 5) << 5;
rend = min(rank * cpr + cpr, n + 1); base = rank * cpr + 32 * qt;
cnt = min(max(rend - base, 0), 32);
ent = 0; pr = 0;
{ const int i = base + lane;
if (lane < cnt && i < n) { int pq; pdiv(lo + i, page, rcpf((float)page), pq, pr); ent = ldg_nc(pt + pq); } }
if (pass == 0) { if (seq_ld == npg) break; seq = seq_ld; }
}
TRP(1)
__shared__ float2 c3_rope[32];
if(warp==3){float sn,cs;rope_sc((float)seq*fl,sn,cs);c3_rope[lane]=make_float2(sn,cs);}
const u32 sK = sb + OFF_K + warp * KT_BYTES, sV = sb + OFF_V + warp * VT_BYTES;
u32 lpp_am;
{ const int sl = ent * page + pr, half = (lane >> 2) & 1, pc = lane & 3;
const u8* cb = (half ? vc : kc) + 64 * h + 16 * pc;
lpp_am = __ballot_sync(~0u, lane < cnt && base + lane < n && (i64)sl == loc);
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int kj = 4 * j + (lane >> 3);
const int sj = __shfl_sync(~0u, sl, kj);
const int wi = base + kj;
if (kj < cnt && wi < n) { if (!((lpp_am >> kj) & 1u))
cp16(half ? sV + kj * VRS + 16 * pc : sK + kj * 64 + 16 * pc, cb + (i64)sj * 128); }
else if (half && !(kj < cnt && wi == n)) sts128(sV + kj * VRS + 16 * pc, 0u, 0u, 0u, 0u); }
cp_commit(); }
TRP(3)
__syncthreads();
if (window == 0x7fffffff) asm volatile("trap;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
TRP(11)
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const uint4 qa = lpp_ldcg4(qkv + (8 * h + g) * 64 + 16 * q), qb = lpp_ldcg4(qkv + (8 * h + g) * 64 + 16 * q + 8);
const u32 kn = lpp_ldcg32(qkv + 1024 + 64 * h + 2 * lane), vn = lpp_ldcg32(qkv + 1152 + 64 * h + 2 * lane);
const u32 gw = lpp_ldcg32(qkv + 1280 + 64 * rank + 2 * lane);
u32 qf[4];
{ const u32 wv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
for (int p = 0; p < 8; ++p) { const float e = bf2f(wv[p] & 0xffff), o = bf2f(wv[p] >> 16);
if (p & 1) ss1 = fmaf(e, e, fmaf(o, o, ss1)); else ss0 = fmaf(e, e, fmaf(o, o, ss0)); }
float ss = ss0 + ss1;
ss += __shfl_xor_sync(~0u, ss, 1); ss += __shfl_xor_sync(~0u, ss, 2);
const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int p = 0; p < 8; ++p) { const float2 rt=c3_rope[8*q+p]; const float s=rt.x,c=rt.y;
const float e = bf2f(wv[p] & 0xffff) * sc, o = bf2f(wv[p] >> 16) * sc;
const u32 f = to_e4m3x2(e * c - o * s, e * s + o * c);
if (p & 1) qf[p >> 1] |= f << 16; else qf[p >> 1] = f; } }
TRP(2)
const bool lpp_own = n >= base && n < base + cnt;
if (lpp_own || lpp_am) {
const int jn = n - base;
float e = bf2f(kn & 0xffff), o = bf2f(kn >> 16);
float ss = fmaf(e, e, o * o);
#pragma unroll
for (int m = 1; m < 32; m <<= 1) ss += __shfl_xor_sync(~0u, ss, m);
const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float2 rt=c3_rope[lane];const float s=rt.x,c=rt.y;
e *= sc; o *= sc; round_bf16_pair(e, o);
float ke = e * c - o * s, ko = e * s + o * c;
round_bf16_pair(ke, ko);
const u16 kb = to_e4m3x2(round_bf16(ke / ks), round_bf16(ko / ks));
const u16 vb = to_e4m3x2(round_bf16(bf2f(vn & 0xffff) / vs), round_bf16(bf2f(vn >> 16) / vs));
if (lpp_own) {
*(u16*)(kc + (loc * 2 + h) * 64 + 2 * lane) = kb;
*(u16*)(vc + (loc * 2 + h) * 64 + 2 * lane) = vb;
sts16(sK + jn * 64 + 2 * lane, kb); sts16(sV + jn * VRS + 2 * lane, vb); }
for (u32 lpp_m = lpp_am; lpp_m; lpp_m &= lpp_m - 1u) { const int lpp_r = __ffs(lpp_m) - 1;
sts16(sK + lpp_r * 64 + 2 * lane, kb); sts16(sV + lpp_r * VRS + 2 * lane, vb); } }
float sg0 = 0.f, sg1 = 0.f;
if (warp == 0) { sg0 = rcpf(1.f + __expf(-bf2f(gw & 0xffff))); sg1 = rcpf(1.f + __expf(-bf2f(gw >> 16))); }
 const float scl = sm_scale * qk_factor * ks * 1.4426950408889634f;
cp_wait<0>(); __syncwarp();
TRP(4)
float o[4][4], ls[4], m0, m1;
#if SKEL == 1
{ const uint4 kx = lds128(sK + 16 * lane); const uint2 vx = lds64(sV + 8 * lane);
const u32 vv = kx.x ^ kx.y ^ kx.z ^ kx.w ^ vx.x ^ vx.y ^ qf[0] ^ qf[1] ^ qf[2] ^ qf[3];
#pragma unroll
for (int tt = 0; tt < 4; ++tt) { const float f = (float)((vv >> (tt * 4)) & 15);
o[tt][0] = f; o[tt][1] = f + 1.f; o[tt][2] = f + 2.f; o[tt][3] = f + 3.f; }
ls[0] = ls[1] = ls[2] = ls[3] = (float)cnt; m0 = m1 = cnt > 0 ? 0.f : NEG_INF; }
#else
#pragma unroll
for (int tt = 0; tt < 4; ++tt) o[tt][0] = o[tt][1] = o[tt][2] = o[tt][3] = 0.f;
ls[0] = ls[1] = ls[2] = ls[3] = 0.f;
{ float s[2][4];
#pragma unroll
for (int kt = 0; kt < 2; ++kt) {
const uint4 k0 = lds128(sK + (16 * kt + g) * 64 + 16 * q), k1 = lds128(sK + (16 * kt + g + 8) * 64 + 16 * q);
float c[4] = {0.f, 0.f, 0.f, 0.f};
mma_fp8(c, k0.x, k1.x, k0.y, k1.y, qf[0], qf[1]);
mma_fp8(c, k0.z, k1.z, k0.w, k1.w, qf[2], qf[3]);
const int j0 = 16 * kt + g, j1 = j0 + 8;
s[kt][0] = j0 < cnt ? c[0] * scl : NEG_INF; s[kt][1] = j0 < cnt ? c[1] * scl : NEG_INF;
s[kt][2] = j1 < cnt ? c[2] * scl : NEG_INF; s[kt][3] = j1 < cnt ? c[3] * scl : NEG_INF; }
m0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
m1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
#pragma unroll
for (int m = 4; m < 32; m <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, m)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, m)); }
TRP(5)
const float b0 = (m0 == NEG_INF ? 0.f : m0) - 15.f, b1 = (m1 == NEG_INF ? 0.f : m1) - 15.f;
const u32 ONES = 0x3c003c00u;
#pragma unroll
for (int kt = 0; kt < 2; ++kt) {
const u32 pb0 = movt(pack_f16(ex2(s[kt][0] - b0), ex2(s[kt][1] - b1)));
const u32 pb1 = movt(pack_f16(ex2(s[kt][2] - b0), ex2(s[kt][3] - b1)));
const u32 vu = sV + (16 * kt + 2 * q) * VRS + 8 * g;
const uint2 A = lds64(vu), B = lds64(vu + VRS), C = lds64(vu + 8 * VRS), D = lds64(vu + 9 * VRS);
#pragma unroll
for (int hw = 0; hw < 2; ++hw) {
const u32 wa = hw ? A.y : A.x, wb = hw ? B.y : B.x, wc = hw ? C.y : C.x, wd = hw ? D.y : D.x;
const u32 x0 = __byte_perm(wa, wb, 0x5140), x1 = __byte_perm(wa, wb, 0x7362);
const u32 y0 = __byte_perm(wc, wd, 0x5140), y1 = __byte_perm(wc, wd, 0x7362);
mma_f16f(o[2 * hw], unpack_lo(x0), unpack_hi(x0), unpack_lo(y0), unpack_hi(y0), pb0, pb1);
mma_f16f(o[2 * hw + 1], unpack_lo(x1), unpack_hi(x1), unpack_lo(y1), unpack_hi(y1), pb0, pb1); }
mma_f16f(ls, ONES, ONES, ONES, ONES, pb0, pb1); } }
#endif
TRP(6)
__syncwarp();
{ const int sw = (q & 1) | ((q & 2) << 1);
const u32 p0 = sK + (2 * q) * 256, p1 = p0 + 256;
sts128f(p0 + 16 * ((2 * g) ^ sw), o[0][0], o[0][2], o[1][0], o[1][2]);
sts128f(p0 + 16 * ((2 * g + 1) ^ sw), o[2][0], o[2][2], o[3][0], o[3][2]);
sts128f(p1 + 16 * ((2 * g) ^ sw), o[0][1], o[0][3], o[1][1], o[1][3]);
sts128f(p1 + 16 * ((2 * g + 1) ^ sw), o[2][1], o[2][3], o[3][1], o[3][3]);
if (g == 0) sts128f(sb + OFF_ML + warp * 64 + 16 * q, m0, m1, ls[0], ls[1]); }
bar_sync(1 + h, 128);
const int ii = 32 * qt + lane, hh = ii >> 4, dq = ii & 15;
float M = NEG_INF, L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
{ const int swh = ((hh >> 1) & 1) | (((hh >> 1) & 2) << 1);
float mj[4], lj[4]; uint4 vj[4];
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int wj = j;
vj[j] = lds128(sb + OFF_K + wj * KT_BYTES + hh * 256 + 16 * (dq ^ swh));
const uint4 ml = lds128(sb + OFF_ML + wj * 64 + 16 * (hh >> 1));
mj[j] = __uint_as_float((hh & 1) ? ml.y : ml.x); lj[j] = __uint_as_float((hh & 1) ? ml.w : ml.z);
M = fmaxf(M, mj[j]); }
const float Mu = M == NEG_INF ? 0.f : M;
#pragma unroll
for (int j = 0; j < 4; ++j) { const float w = ex2(mj[j] - Mu);
L = fmaf(w, lj[j], L);
a0 = fmaf(w, __uint_as_float(vj[j].x), a0); a1 = fmaf(w, __uint_as_float(vj[j].y), a1);
a2 = fmaf(w, __uint_as_float(vj[j].z), a2); a3 = fmaf(w, __uint_as_float(vj[j].w), a3); } }
cl_wait();
TRP(7)
{ const int R = 8 * h + hh;
const u32 rb = cl_map(bar, R);
st_async4(cl_map(sb + OFF_X + rank * 256 + 16 * dq, R), rb, a0, a1, a2, a3);
if (dq == 0) st_async2(cl_map(sb + OFF_XML + rank * 8, R), rb, M, L); }
TRP(8)
if (warp == 0 && (rank >> 3) == h) {
while (!mbar_try(bar, 0)) { }
TRP(9)
float mz = NEG_INF, lz = 0.f;
if (lane < CS) { const uint2 ml = lds64(sb + OFF_XML + 8 * lane); mz = __uint_as_float(ml.x); lz = __uint_as_float(ml.y); }
float mxm = mz;
#pragma unroll
for (int m = 16; m; m >>= 1) mxm = fmaxf(mxm, __shfl_xor_sync(~0u, mxm, m));
const float mu = mxm == NEG_INF ? 0.f : mxm;
const float wz = lane < CS ? ex2(mz - mu) : 0.f;
float den = lz * wz;
#pragma unroll
for (int m = 16; m; m >>= 1) den += __shfl_xor_sync(~0u, den, m);
float o0 = 0.f, o1 = 0.f;
#pragma unroll
for (int z = 0; z < CS; ++z) { const float w = __shfl_sync(~0u, wz, z);
const uint2 x = lds64(sb + OFF_X + z * 256 + 8 * lane);
''' + _dd_blk060 + '''((u32*)out)[rank * 32 + lane] = pack_bf16(o0 * rs * sg0, o1 * rs * sg1);
TRP(10)
}
}
''')

_src_pp_v18d_SM = _cuda_variant(_cuda_rename(_src_pp_BUNDLE_QKV_a7d1, (('qs_literal_owner5_decode5_store', 'v18d_native_store'), ('qs_literal_owner5_decode5_order_point', 'v18d_native_order_point'), ('qs_literal_owner5_decode5_reduce', 'v18d_native_reduce'), ('qs_literal_owner5_decode5_ldx', 'v18d_native_ldx'), ('qs_literal_owner5_decode5_mma', 'v18d_native_mma'), ('qs_literal_owner5_decode5_cl_wait', 'v18d_native_cl_wait'), ('qs_literal_owner5_decode5_mapa', 'v18d_native_mapa'), ('qs_literal_owner5_decode5_wait_bar', 'v18d_native_wait_bar'))), (
('''x;
if (rank == 0) *dst = v;
else qs_literal_owner5_decode5_st_async4(v18d_native_mapa(qs_literal_owner5_decode5_smem_u32(dst), 0), v, rbar);
''', '''x;
if (rank == 0) *dst = v;
else v18d_native_st_async4(v18d_native_mapa(v18d_native_smem_u32(dst), 0), v, rbar);
'''),
('''else qs_literal_owner5_decode5_st_async4(v18d_native_mapa(qs_literal_owner5_decode5_smem_u32(dst), 0), v, rbar);
''', '''else v18d_native_st_async4(v18d_native_mapa(v18d_native_smem_u32(dst), 0), v, rbar);
'''),
('''for (int q = 1; q < S; ++q) qs_literal_owner5_decode5_add4(v, *cl.map_shared_rank(csum + idx, q));
''', '''for (int q = 1; q < S; ++q) v18d_native_add4(v, *cl.map_shared_rank(csum + idx, q));
'''),
(('''if constexpr (RED == 5 || RED == 6) {
const int NI = WR * RT * TV * 8, OWN = NI / S;
float4* recv = reinterpret_cast<float4*>(smem);
const int t = lane & 3, g = lane >> 2;
v18d_native_cl_wait();
''' + _dd_blk142 + '''else qs_literal_owner5_decode5_st_async4(v18d_native_mapa(qs_literal_owner5_decode5_smem_u32(dst), owner), v, v18d_native_mapa(bar, owner));
''' + _dd_blk038 + '''v18d_native_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) {push(idx, rank, v);});
}
__syncthreads();
v18d_native_wait_bar(bar);
v18d_native_reduce(recv, OWN, S * (RED == 5 ? WK : 1), OWN, tid, nt,
[&](int idx, float4 v) {emit_compact(rank * OWN + idx, v);});
} else if constexpr (RED == 0 || RED == 1) {
'''), '''if constexpr (RED == 0 || RED == 1) {
'''),
('''if (lane == (int)((nxt >> 13) & 31u)) qs_literal_owner5_decode5_patch<NA * 16>(A[j], nxt);
''', '''if (lane == (int)((nxt >> 13) & 31u)) v18d_native_patch<NA * 16>(A[j], nxt);
'''),
('''for (int j = 0; j < RT; ++j) qs_literal_owner5_decode5_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
''', '''for (int j = 0; j < RT; ++j) v18d_native_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
'''),
('''for (int l = 0; l < NL; ++l) w[slot][j][l] = qs_literal_owner5_decode5_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
''', '''for (int l = 0; l < NL; ++l) w[slot][j][l] = v18d_native_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
'''),
('''if constexpr (C12 && !RO) my_e = qs_literal_owner5_decode5_lde(esc + (size_t)gw * 32 + lane);
''', '''if constexpr (C12 && !RO) my_e = v18d_native_lde(esc + (size_t)gw * 32 + lane);
'''),
('''}
qs_literal_owner5_decode5_cl_arrive();
''', '''v18d_native_cl_arrive();
'''),
(_source_qkv5_names(('''rank = qkv5_rank();
''' + _dd_blk090 + '''''')), '''rank = v18d_native_rank();
if (rank == 0 && tid == 0) {
const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
v18d_native_mbar_init(bar, 1);
v18d_native_mbar_expect(bar, parts * RT * TV * 128u);
v18d_native_fence_init();
'''),
('''const uint32_t bar = qs_literal_owner5_decode5_smem_u32(&s_bar);
''', '''const uint32_t bar = v18d_native_smem_u32(&s_bar);
'''),
('''constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 5 || RED == 6) && !NORED && !RO && !EMPTY;
''', '''constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
'''),
('''__global__ void __launch_bounds__(NTMAX) qs_literal_owner5_decode5_gemv(
''', '''__global__ void __launch_bounds__(NTMAX) v18d_native_gemv(
'''),
))

_src_dsw_g_78d3 = ('''constexpr int PP = 68;
template <int NT, int STAGES, int S, bool COMP, bool DEF>
__global__ void __launch_bounds__(384, 1)
proj_kernel(const __grid_constant__ CUtensorMap xmap, const char* __restrict__ wpack, __nv_bfloat16* __restrict__ out,
int m, int n, int kc_total, const uint2* __restrict__ side, const int* __restrict__ soff,
const __nv_bfloat16* __restrict__ xraw) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
constexpr int X_STAGE = NT * 128;
constexpr int W_STAGE = COMP ? W_COMP : W_RAW;
''' + _dd_blk134 + '''float* rbuf = reinterpret_cast<float*>(smem + STAGES * STAGE);
constexpr int C_OFF = STAGES * STAGE + R_BYTES + 16 * STAGES;
static_assert(!DEF || (COMP && NT <= 32), "DEF: compressed weights, one helper lane per token");
uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE + R_BYTES);
const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + STAGES);
''' + _dd_blk079 + '''PROF0(0);
if (tid == 0) {
for (int s = 0; s < STAGES; ++s) { mbar_init(full0 + 8 * s, 1); mbar_init(empty0 + 8 * s, 4); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp < 4) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
if (tid == 0) {
const size_t wstride = (size_t)gridDim.x * W_STAGE;
const char* wsrc = wpack + ((size_t)k0 * gridDim.x + tile) * W_STAGE;
 // LPP unpool32_pdl: weights (prepare() constants) of the first ring fill before griddepcontrol.wait,
const int npre = nk < STAGES ? nk : STAGES;
for (int it = 0; it < npre; ++it) {
const uint32_t fb = full0 + 8 * it, st = smem_u32(smem + it * STAGE);
mbar_expect(fb, W_STAGE + X_STAGE);
bulk_g2s(st + X_STAGE, wsrc + (size_t)it * wstride, W_STAGE, fb);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
for (int it = 0; it < npre; ++it) tma_x(smem_u32(smem + it * STAGE), &xmap, (k0 + it) * 64, 0, full0 + 8 * it);
for (int it = npre; it < nk; ++it) {
const int s = it % STAGES, round = it / STAGES;
if (it >= STAGES) mbar_wait(empty0 + 8 * s, (round - 1) & 1);
''' + _dd_blk108 + '''if constexpr (DEF) {
if (warp >= 1) {
 // this CTA\'s side list (entries (k | row<<16, w_np | w<<16), sorted by row then k, built and verified in
const int hw = warp - 1;
float* cw = reinterpret_cast<float*>(smem + C_OFF) + hw * NT * PP;
for (int i = lane; i < NT * PP; i += 32) cw[i] = 0.f;
__syncwarp();
const int cta = tile * S + split;
const int b0 = soff[cta], b1 = soff[cta + 1];
const int per = (b1 - b0 + 2) / 3;
const int eb = b0 + hw * per, ee = min(b1, eb + per);
const size_t K = (size_t)kc_total * 64;
if (kc_total == 0x7fffffff) asm volatile("trap;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
for (int base = eb; base < ee; base += 32) {
const int cnt = min(32, ee - base);
uint2 my = make_uint2(0u, 0u);
if (lane < cnt) my = side[base + lane];
for (int j = 0; j < cnt; j += 4) {
uint32_t e0[4], e1[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
e0[u] = __shfl_sync(0xffffffffu, my.x, (j + u) & 31);
e1[u] = __shfl_sync(0xffffffffu, my.y, (j + u) & 31);
}
if (lane < m) {
float xv[4];
#pragma unroll
for (int u = 0; u < 4; ++u)
xv[u] = (j + u < cnt) ? __bfloat162float(xraw[(size_t)lane * K + (e0[u] & 0xFFFFu)]) : 0.f;
#pragma unroll
for (int u = 0; u < 4; ++u) {
if (j + u < cnt) {
const float w = __uint_as_float(e1[u] & 0xFFFF0000u), wn = __uint_as_float(e1[u] << 16);
cw[lane * PP + (e0[u] >> 16)] += fmaf(w, xv[u], -(wn * xv[u]));
}
}
}
}
}
__syncwarp();
asm volatile("bar.arrive 3, 352;" ::: "memory");
}
}
__syncwarp();
if (S > 1) cg::this_cluster().sync();
} else {
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
float acc[NT / 2];
#pragma unroll
for (int i = 0; i < NT / 2; ++i) acc[i] = 0.f;
const int wg = (warp >> 2) - 1, wq = warp & 3;
auto load_decode = [&](int it, uint4 (&a)[4]) {
const int s = it % STAGES, round = it / STAGES;
mbar_wait(full0 + 8 * s, round & 1);
const unsigned char* wst = smem + s * STAGE + X_STAGE;
if (COMP) {
''' + _dd_blk091 + '''const uint32_t* exc = reinterpret_cast<const uint32_t*>(wst + 6144);
const uint32_t nexc = exc[0];
#ifdef OKG_NODECODE
a[0] = make_uint4(l0.x, l0.y, xw.x, nexc); a[1] = make_uint4(l0.z, l0.w, xw.y, nexc);
a[2] = make_uint4(l1.x, l1.y, xw.z, nexc); a[3] = make_uint4(l1.z, l1.w, xw.w, nexc);
#else
a[0] = decode8(l0.x, l0.y, xw.x);
a[1] = decode8(l0.z, l0.w, xw.y);
a[2] = decode8(l1.x, l1.y, xw.z);
a[3] = decode8(l1.z, l1.w, xw.w);
#ifndef OKG_NOPATCH
const uint32_t lo = wq ? ((nexc >> (8 * (wq - 1))) & 0xFFu) : 1u, hi = (nexc >> (8 * wq)) & 0xFFu;
if constexpr (!DEF) { for (uint32_t e = lo; e < hi; ++e) patch(a, exc[e], wq, lane); }
#endif
#endif
} else {
#pragma unroll
for (int h = 0; h < 4; ++h) a[h] = *reinterpret_cast<const uint4*>(wst + ((h * 4 + wq) * 32 + lane) * 16);
}
};
auto step = [&](int it, bool more, uint4 (&cur)[4], uint4 (&nxt)[4]) {
const int s = it % STAGES;
''' + _dd_blk105 + '''Mma<NT>::go(acc, cur[h], desc);
}
wg_commit();
if (more) load_decode(it + 2, nxt);
wg_wait<0>();
if (lane == 0) mbar_arrive(empty0 + 8 * s);
};
uint4 A0[4], A1[4];
if (wg < nk) load_decode(wg, A0);
for (int it = wg; it < nk; it += 4) {
step(it, it + 2 < nk, A0, A1);
if (it + 2 < nk) step(it + 2, it + 4 < nk, A1, A0);
}
PROF0(1);
asm volatile("bar.sync 2, 256;" ::: "memory");
float* P0 = reinterpret_cast<float*>(smem);
float* P1 = P0 + NT * PP;
{
float* P = wg ? P1 : P0;
''' + _dd_blk053 + '''PROF0(2);
const float* corr = reinterpret_cast<const float*>(smem + C_OFF);
if constexpr (DEF) asm volatile("bar.sync 3, 352;" ::: "memory");
const int ct = tid - 128;
''' + _dd_blk099 + '''''' + _dd_blk023 + '''''' + _dd_blk117 + '''''' + _dd_blk124 + '''PROF0(3);
cluster.sync();
PROF0(4);
''' + _dd_blk129 + '''''' + _dd_blk023 + '''''' + _dd_blk117 + '''''' + _dd_blk039 + '''PROF0(5);
}
}
''')

_src_LtPlan = '''struct LtPlan {
std::shared_ptr<LtContext> context;
cublasLtMatmulDesc_t operation = nullptr;
cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
torch::Tensor weight, bias;
int m, n, k, layout, epilogue;
std::vector<cublasLtMatmulAlgo_t> algorithms;
std::vector<size_t> workspaces;
std::set<Config> seen;
std::vector<std::vector<int64_t>> diagnostics;
int checked = 0, heuristic_count = 0, id_count = 0;
LtPlan(std::shared_ptr<LtContext> ctx, torch::Tensor w, int rows, int cols,
int inner, int variant, int epi)
: context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant), epilogue(epi) {
c10::cuda::CUDAGuard guard(w.device());
LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
int8_t fast = 0;
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
bool is_row = layout % 2;
bool is_packed = layout >= 2;
cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
if (is_row) {
LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));
LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n,
is_packed ? n : k, is_packed ? n : k));
LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, m, n, n));
cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
for (auto d : {a_layout, b_layout, d_layout})
LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
} else {
LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k,
is_packed ? k : n, is_packed ? n : k));
LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, n, m, n));
}
cublasLtEpilogue_t e = epi ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
if (epi) {
bias = torch::zeros({std::max(m, n)}, w.options());
void* ptr = bias.data_ptr();
LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));
}
}
~LtPlan() {
if (operation) cublasLtMatmulDescDestroy(operation);
if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
}
bool add(const cublasLtMatmulAlgo_t& algo) {
Config c = config_of(algo);
if (seen.count(c)) return false;
seen.insert(c);
++checked;
if (diagnostics.size() < 32) {
uint64_t flags = 0;
size_t written = 0;
int status = cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
&flags, sizeof(flags), &written);
std::vector<int64_t> row(c.begin(), c.end());
row.push_back(flags);
row.push_back(status);
diagnostics.push_back(row);
}
if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
return false;
if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
uint64_t flags = 0;
size_t written = 0;
if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
&flags, sizeof(flags), &written) != CUBLAS_STATUS_SUCCESS) return false;
if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
return false;
// Algo 66 reports INPUT_16F even for CUDA_R_16BF descriptors in cuBLASLt 13.
// The descriptors fix BF16 storage; reject TF32 and require FP32 accumulators.
if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)
return false;
cublasLtMatmulHeuristicResult_t result{};
if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout,
d_layout, d_layout, &algo, &result) != CUBLAS_STATUS_SUCCESS) return false;
if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel())) return false;
algorithms.push_back(algo);
workspaces.push_back(result.workspaceSize);
return true;
}
int restore(std::vector<int64_t> values) {
TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
cublasLtMatmulAlgo_t algo{};
if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, values[0], &algo) != CUBLAS_STATUS_SUCCESS) return -1;
for (int i = 1; i < 9; ++i) {
if (!set_config(algo, i, values[i]) && values[i] != 0) return -1;
}
if (!add(algo)) return -1;
return algorithms.size() - 1;
}
void enumerate(bool exhaustive) {
c10::cuda::CUDAGuard guard(weight.device());
cublasLtMatmulPreference_t pref;
LT_OK(cublasLtMatmulPreferenceCreate(&pref));
uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
&reduction, sizeof(reduction)));
for (size_t ws : {size_t(0), size_t(4 << 20), size_t(32 << 20), size_t(128 << 20)}) {
ws = std::min(ws, size_t(context->workspace.numel()));
LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
std::vector<cublasLtMatmulHeuristicResult_t> result(256);
int count = 0;
auto rc = cublasLtMatmulAlgoGetHeuristic(context->handle, operation, a_layout, b_layout,
d_layout, d_layout, pref, 256, result.data(), &count);
if (rc != CUBLAS_STATUS_SUCCESS) continue;
heuristic_count += count;
for (int i = 0; i < count; ++i) if (result[i].state == CUBLAS_STATUS_SUCCESS) add(result[i].algo);
}
cublasLtMatmulPreferenceDestroy(pref);
if (!exhaustive) return;
std::array<int, 256> ids{};
LT_OK(cublasLtMatmulAlgoGetIds(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids.size(), ids.data(), &id_count));
for (int i = 0; i < id_count; ++i) {
cublasLtMatmulAlgo_t a{};
if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS);
auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
for (auto tile : tiles) for (auto stage : stages) {
auto b = a;
if (!set_config(b, 1, tile) || !set_config(b, 6, stage)) continue;
add(b);
if (tiles.size() > 100) {
for (int cluster : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
auto s = b;
if (set_config(s, 8, cluster)) add(s);
}
}
}
}
}
void expand(std::vector<int> indices) {
for (int index : indices) {
auto a = algorithms.at(index);
if (cap_int(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&
(cap_int(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
for (int split : {2, 3, 4, 6, 8, 12, 16}) {
auto b = a;
if (set_config(b, 2, split) && set_config(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b);
}
}
auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
for (auto stage : stages) {
auto b = a;
if (set_config(b, 6, stage)) add(b);
}
for (int swizzle = 0; swizzle <= int(cap_int(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)); ++swizzle) {
for (int custom = 0; custom <= int(cap_int(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX)); ++custom) {
for (int cluster : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
auto b = a;
if (set_config(b, 4, swizzle) && set_config(b, 5, custom) && set_config(b, 8, cluster)) add(b);
}
}
}
}
}
std::vector<std::vector<int64_t>> metadata() const {
std::vector<std::vector<int64_t>> result;
for (size_t i = 0; i < algorithms.size(); ++i) {
Config c = config_of(algorithms[i]);
std::vector<int64_t> row(c.begin(), c.end());
row.push_back(workspaces[i]);
result.push_back(row);
}
return result;
}
int run(torch::Tensor x, torch::Tensor out, int index) {
const float alpha = 1.0f, beta = 0.0f;
const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();
const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();
return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout,
&beta, out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algorithms.at(index),
context->workspace.data_ptr(), workspaces.at(index), at::cuda::getCurrentCUDAStream(x.get_device())));
}
};
'''

_src_L8WS_d99f = ('''extern "C" __global__ void __launch_bounds__(32 * C2_NWARPS, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
int* meta, const int* __restrict__ ls_ptr, int M, const int* ids, int local_count,
const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
const float* gs1, const float* gs2, int qoff
''' + _dd_blk140 + '''const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // SW128 pattern base offset zero requires actual 1024-byte alignment.
extern __shared__ __align__(1024) char smem_all[];
int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);
ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
#if NTMAX_ == 1
''' + _dd_blk074 + '''#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
 // Only original inputs (topk_ids), prepared global scales and immutable weights. No meta/counter/workspace reads here.
 // Rebuild route_kernel\'s per-expert table exactly (same counts, order, scans, BF16-rounded scales) in shared memory;
int* f_cnt = (int*)smem_all; int* f_ac = f_cnt + LC_MAX; int* f_ae = f_ac + LC_MAX;
float* f_g1 = (float*)(f_ae + LC_MAX); float* f_g2 = f_g1 + LC_MAX; int* f_wsum = (int*)(f_g2 + LC_MAX); int* f_nact = f_wsum + 16;
const int P = M * 8;
for (int e = tid; e < LC_MAX; e += blockDim.x) {
f_cnt[e] = 0; f_ac[e] = 0; f_ae[e] = 0;
 if (e < local_count) { f_g1[e] = gs1[local_start + e]; f_g2[e] = gs2[local_start + e]; }
}
if (tid == 0) *f_nact = 0;
__syncthreads();
for (int i = tid; i < P; i += blockDim.x) { const int e = (ids[i]-ls_g)&255;
if ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }
__syncthreads();
for (int e = tid; e < local_count; e += blockDim.x) { const int c = f_cnt[e];
if (c > 0) { int a = 0; for (int f = 0; f < local_count; ++f) { const int cf = f_cnt[f]; a += (cf > c) || (cf == c && f < e); }
f_ac[a] = c; f_ae[a] = e; atomicAdd(f_nact, 1); } }
__syncthreads();
int n_act;
{ const int c = f_ac[tid], ps = (c + 31) >> 5; int vr = c, vp = ps;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
if (lane >= d) { vr += tr; vp += tp_; } }
int xr = vr - c, xp = vp - ps;
if (lane == 31) { f_wsum[warp] = vr; f_wsum[8 + warp] = vp; }
    __syncthreads();
int offr = 0, offp = 0; for (int w = 0; w < warp; ++w) { offr += f_wsum[w]; offp += f_wsum[8 + w]; }
xr += offr; xp += offp; n_act = *f_nact;
if (tid < n_act) { ActInfo ai; ai.e = f_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
ai.sc1 = bf2f(f2bf(f_g1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(f_g2[ai.e])) * 256.f; ai.pad0 = 0; ai.pad1 = 0; s_info[tid] = ai;
if (n_act == LC_MAX && tid == LC_MAX - 1) { ActInfo sent; sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps;
sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0; s_info[LC_MAX] = sent; }
} else if (tid == n_act) { ActInfo ai; ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f;
      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
const int tri = M >= 32;
''' + _dd_blk012 + '''const int total1 = npass_total * (512 / (C2_NWARPS / KS1));
const int total2 = npass_total * (256 / (C2_NWARPS / KS2));
const int total = total1 + total2;
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
if (item < qoff && item < total) {
const bool p1 = item < total1; const int KS = p1 ? KS1 : KS2; const int NTILES = p1 ? 512 : 256;
const int it = p1 ? item : item - total1; const int TPI = C2_NWARPS / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
const int ps = it / ipe, gi = it % ipe;
int lo = 0, hi = n_act - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }
const int p = ps - s_info[lo].cp; const int tau = gi * TPI + tp;
 const unsigned long long tile = (unsigned long long)(local_start + s_info[lo].e) * NTILES + tau;
const int ptok = min(32, s_info[lo].cnt - 32 * p);
const int ntcap = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
const bool rs = KS == 1 && min((ptok + 7) >> 3, ntcap) >= 2; const int CPW = 64 / KS, NGRP = CPW / 8;
#if NTMAX_ == 1
''' + _dd_blk013 + '''#else
const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
}
#endif
}
pdl_wait();
pdl_launch();
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
if ((int)blockIdx.x >= qoff) {
if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
item = s_next[0] + qoff;
}
#else
 // Only original inputs and immutable weights. No meta/counter/workspace reads here.
if (warp == 0) {
const int P = M * 8;
const int e = (ids[blockIdx.x % P]-ls_g)&255;
 if ((unsigned)(e - local_start) < (unsigned)local_count && (lane & 7) == 0) {
const int tau = (blockIdx.x / P) % 512;
const uint4* wp = W1 + ((unsigned long long)e * 512 + tau) * (64 * 32) + lane;
const uint4* sp = S1 + ((unsigned long long)e * 512 + tau) * (8 * 32) + lane;
#pragma unroll
for (int k = 0; k < 8; ++k) pdl_prefetch(wp + k * 32);
pdl_prefetch(sp);
}
}
pdl_wait();
pdl_launch();
const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
int* counter = meta + 1;
int* done = meta + META_DONE;
if (tid == 0) s_next[0] = atomicAdd(counter, 1);
 const int n_act = pdl_load_i(meta); // written by route_kernel in this call
for (int i = tid; i <= n_act; i += blockDim.x) s_info[i] = pdl_info(ginfo + i);
__syncthreads();
const int tri = M >= 32;
const int* row_tok = meta + META_POS + M * 8;
''' + _dd_blk012 + '''const int total1 = npass_total * (512 / (C2_NWARPS / KS1));
const int total2 = npass_total * (256 / (C2_NWARPS / KS2));
const int total = total1 + total2;
int item = s_next[0];
#endif
int par = 1;
while (item < total) {
int a = -1;
if (item < total1)
 a = do_item<1>(item, KS1, W1, S1, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
''' + _dd_blk083 + '''''' + _dd_blk116 + '''}
}
''')

_src_r8_rt_tt_v14_qkv_QKVBIG = '''@@MMA@@
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128) void qb_kernel(const __grid_constant__ CUtensorMap tw,
const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps) {
constexpr int KT=(PIPE&32)?2:1, LR=(2304+G-1)/G, WB=NR*128, XB=TM*128, SB=KT*(WB+XB);
constexpr int NV=NR*TM/4, OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
constexpr int RB=ST*SB+ST*16, RECV=RED==3?0:RB+16;
extern __shared__ __align__(1024) unsigned char sm[];
const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;
const int tok=blockIdx.y*TM, row=group*2304/G, rows=(group+1)*2304/G-row;
const int kb=(128/KT)*rank/S, nkb=(128/KT)*(rank+1)/S-kb, own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);
const uint32_t base=q_addr(sm), bars=base+ST*SB, empty=bars+ST*8, rb=base+RB;
uint64_t begin=0, stream_end=0;
if constexpr(PROFILE) begin=q_time();
if constexpr(LR<NR) {
for(int i=tid;i<ST*(NR-LR)*32;i+=blockDim.x) {
int stage=i/((NR-LR)*32), j=i%((NR-LR)*32);
((uint32_t*)(sm+stage*SB+LR*128))[j]=0;
}
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
}
uint64_t pw,px;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
 asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(px));
auto tma=[&](uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);
};
if constexpr(PIPE&4096)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
auto load=[&](int i) {
const int stage=i%ST;
q_expect(bars+stage*8,KT*(LR*128+XB));
if constexpr(KT==2)tma(base+stage*SB,&tw,0,(group*128+(kb+i)*KT)*NR,bars+stage*8,pw);
else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
};
if(tid==((PIPE&2)?128:0)) {
#pragma unroll
for(int i=0;i<ST;i++) {q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
if constexpr(S>1) q_init(rb,1);
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
if constexpr(S>1 && RED<4) {q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
#pragma unroll
for(int i=0;i<ST;i++) if(i<nkb)load(i);
}
__syncthreads();
if constexpr(S>1 && RED>=4) {
if(tid==((PIPE&2)?128:0)) {
q_expect(rb,(S-1)*own*16);
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
}
    __syncthreads();
}
if constexpr(S>1 && RED!=3) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
if constexpr(PIPE&2) {
if(tid>=128) {
if(tid==128) for(int i=ST;i<nkb;i++) {q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
if constexpr(S>1) {
if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
if constexpr(RED==1 || RED==3) q_sync();
}
return;
}
}
float a[(TM/64)*(NR/2)];
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
if constexpr(PIPE&64) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll 1
for(int i=0;i<nkb;i++) {
const int stage=i%ST;
q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
 if constexpr(!(PIPE&64)) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
for(int k=0;k<4*KT;k++) {
if constexpr(PIPE&8) {
uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
 @@SWAP@@
} else {
#pragma unroll
for(int h=0;h<TM/64;h++) {
uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+h*8192+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
 @@CALL@@
}
}
}
 asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
 else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);
if(done>=0 && done+ST<nkb) {
if constexpr(PIPE&2) {if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}
else if(tid==0)load(done+ST);
}
}
 asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
if constexpr(PROFILE) stream_end=q_time();
auto emit=[&](int v,float4 z) {
int t=v%128, j=(v/128)%(NR/8), h=(v/128)/(NR/8);
int rr=h*64+(t/32)*16+(t%32)/4, cc=j*8+(t%4)*2;
float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
for(int c=0;c<4;c++) {
int tr,wc;
if constexpr(PIPE&8) {tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}
else {tr=tok+rr+(c/2)*8;wc=cc+(c&1);}
if(tr<m && wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);
}
};
if constexpr(S==1) {
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/8;j++)emit((h*(NR/8)+j)*128+tid,make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]));
} else if constexpr(RED>=4) {
static_assert(NR==64 && (PIPE&8));
asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
for(int j=0;j<TM/8;j++) {
int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
if(dst!=rank) q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
}
q_wait(rb,0);
#pragma unroll
for(int j=0;j<TM/8;j++) if(j%S==rank) {
float4 sum=make_float4(0,0,0,0);
#pragma unroll
for(int r=0;r<S;r++) {
float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
*(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
}
if constexpr(RED==4) emit(j*128+tid,sum);
else {
a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
}
}
if constexpr(RED==5) {
asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
for(int j=0;j<TM/8;j++) if(j%S==rank) {
__nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
"r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
}
asm volatile("bar.sync 1,128;":::"memory");
for(int q=tid;q<(own/128)*64;q+=128) {
int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
}
}
} else {
if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/8;j++) {
int v=(h*(NR/8)+j)*128+tid,dst=v/OWN,local=v%OWN;
float4 z=make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]);
uint32_t p=base+RECV+(rank*OWN+local)*16;
if(dst==rank)*(float4*)(sm+RECV+(rank*OWN+local)*16)=z;
else q_push(q_map(p,dst),z,q_map(rb,dst));
}
if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;":::"memory");else __syncthreads();
q_wait(rb,0);
for(int t=tid;t<own;t+=128) {
float4 sum=make_float4(0,0,0,0);
#pragma unroll
for(int r=0;r<S;r++) {
float4 z=*(float4*)(sm+RECV+(r*OWN+t)*16);
sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
}
emit(rank*OWN+t,sum);
}
if constexpr(RED==1 || RED==3) q_sync();
}
if constexpr(PROFILE) if(lane==0) {
unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));
int idx=((blockIdx.y*gridDim.x+blockIdx.x)*4+tid/32)*4;
stamps[idx]=smid;stamps[idx+1]=begin;stamps[idx+2]=stream_end;stamps[idx+3]=q_time();
}
}
'''

_src_GP2P2_c1c5 = _cuda_variant(_src_L8WS_d99f, (
('''1;
}
}
''', '''1;
}
}
}
'''),
('''    if (a >= 0 && tid == 0) red_release_add(done + a, C2_NWARPS / KS1);   // all of the CTA\'s stores to inter[] precede this
    item = s_next[par] + (FC_ON ? qoff : 0);
    par ^= 1;
''', '''if (a >= 0 && tid == 0) red_release_add(done + a, used * (8 / KS1));
if ((par & 2) && used == 1) {
item = (s_next[(par & 1) ^ 1] & (P2_PAIRBIT - 1)) + 1 + (FC_ON ? qoff : 0);
par &= 1;
} else {
const int v = s_next[par & 1];
item = (v & (P2_PAIRBIT - 1)) + (FC_ON ? qoff : 0);
par = ((par & 1) ^ 1) | ((v >> 30) << 1);
'''),
((''' a = do_item<1>(item, KS1, W1, S1, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
''' + _dd_blk083 + ''''''), ''' a = do_item<1>(item, KS1, W1, S1, xp, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
smem_all, tid, lane, warp, counter, s_next + (par & 1), tri, p2f, used);
else
 do_item<2>(item - total1, KS2, W2, S2, inter, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
smem_all, tid, lane, warp, counter, s_next + (par & 1), tri, p2f, used);
'''),
('''int a = -1;
''', '''int a = -1, used = 1;
const int p2f = (item + P2_LEAD * (int)gridDim.x < total ? 4 : 0) | ((par & 2) << 2);
'''),
(('''8;
''' + _dd_blk012 + '''const int total1 = npass_total * (512 / (C2_NWARPS / KS1));
const int total2 = npass_total * (256 / (C2_NWARPS / KS2));
'''), ('''8;
''' + _dd_blk012 + '''const int total1 = npass_total * (512 / (8 / KS1));
const int total2 = npass_total * (256 / (8 / KS2));
''')),
(''');
__syncthreads();
''', ''');
__syncthreads();
for (int i = tid; i < n_act; i += blockDim.x) { const int c0 = s_info[i].cp, c1 = s_info[i + 1].cp; for (int q = c0; q < c1 && q < P2A_MAX; ++q) g_p2a[q] = (unsigned short)i; }
__syncthreads();
'''),
('''const int e = (ids[blockIdx.x % P]-ls_g)&255;
''', '''const int e = (ids[blockIdx.x % P] - ls_g) & 255;
'''),
(''');
}
#endif
''', ''');
}
'''),
(('''#if NTMAX_ == 1
''' + _dd_blk013 + '''#else
'''), ''),
('''const int ptok = min(32, s_info[lo].cnt - 32 * p);
''', '''const int ptok = min(PASS_TOK, s_info[lo].cnt - PASS_TOK * p);
'''),
('''const int it = p1 ? item : item - total1; const int TPI = C2_NWARPS / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
''', '''const int it = p1 ? item : item - total1; const int TPI = 8 / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
'''),
('''const int total1 = npass_total * (512 / (C2_NWARPS / KS1));
const int total2 = npass_total * (256 / (C2_NWARPS / KS2));
''', '''const int total1 = npass_total * (512 / (8 / KS1));
const int total2 = npass_total * (256 / (8 / KS2));
'''),
('''
  __syncthreads();
''', '''
  __syncthreads();
for (int i = tid; i < n_act; i += blockDim.x) { const int c0 = s_info[i].cp, c1 = s_info[i + 1].cp; for (int q = c0; q < c1 && q < P2A_MAX; ++q) g_p2a[q] = (unsigned short)i; }
__syncthreads();
'''),
('''{ const int c = f_ac[tid], ps = (c + 31) >> 5; int vr = c, vp = ps;
''', '''{ const int c = f_ac[tid], ps = (c + PASS_TOK - 1) >> PASS_SHIFT; int vr = c, vp = ps;
'''),
('''for (int i = tid; i < P; i += blockDim.x) { const int e = (ids[i]-ls_g)&255;
''', '''for (int i = tid; i < P; i += blockDim.x) { const int e = (ids[i] - ls_g) & 255;
'''),
('''for (int e = tid; e < LC_MAX; e += blockDim.x) {
f_cnt[e] = 0; f_ac[e] = 0; f_ae[e] = 0;
 if (e < local_count) { f_g1[e] = gs1[local_start + e]; f_g2[e] = gs2[local_start + e]; }
}
''', '''if (tid < LC_MAX) { f_cnt[tid] = 0; f_ac[tid] = 0; f_ae[tid] = 0;
 if (tid < local_count) { f_g1[tid] = gs1[local_start + tid]; f_g2[tid] = gs2[local_start + tid]; } }
'''),
(('''#if NTMAX_ == 1
''' + _dd_blk074 + ''''''), ''),
(('''const float* gs1, const float* gs2, int qoff
''' + _dd_blk140 + ''''''), '''const float* gs1, const float* gs2, int qoff, const char* xp) {
 const int ls_g = *ls_ptr; const int local_start = 0; 
'''),
('''extern "C" __global__ void __launch_bounds__(32 * C2_NWARPS, MINB_)
''', '''extern "C" __global__ void __launch_bounds__(256, MINB_)
'''),
))

_src_dsw_g_4861 = ('''constexpr int ND = 3;
template <int NT, int STAGES, int S>
__global__ void __launch_bounds__(640, 1)
proj_kernel2(const __grid_constant__ CUtensorMap xmap, const char* __restrict__ wpack, __nv_bfloat16* __restrict__ out,
int m, int n, int kc_total) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
constexpr int X_STAGE = NT * 128;
constexpr int W_STAGE = W_COMP;
''' + _dd_blk134 + '''unsigned char* dbuf = smem + STAGES * STAGE;
float* rbuf = reinterpret_cast<float*>(dbuf + ND * 8192);
uint64_t* bars = reinterpret_cast<uint64_t*>(dbuf + ND * 8192 + R_BYTES);
const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + STAGES);
const uint32_t dfull0 = smem_u32(bars + 2 * STAGES), dempty0 = smem_u32(bars + 2 * STAGES + ND);
''' + _dd_blk079 + '''if (tid == 0) {
for (int s = 0; s < STAGES; ++s) { mbar_init(full0 + 8 * s, 1); mbar_init(empty0 + 8 * s, 256); }
for (int d = 0; d < ND; ++d) { mbar_init(dfull0 + 8 * d, 128); mbar_init(dempty0 + 8 * d, 128); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
const int wgi = warp >> 2;
if (wgi == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
if (tid == 0) {
const size_t wstride = (size_t)gridDim.x * W_STAGE;
const char* wsrc = wpack + ((size_t)k0 * gridDim.x + tile) * W_STAGE;
for (int it = 0; it < nk; ++it) {
const int s = it % STAGES, round = it / STAGES;
if (it >= STAGES) MW(empty0 + 8 * s, (round - 1) & 1, 1, it);
''' + _dd_blk108 + '''__syncwarp();
if (S > 1) cg::this_cluster().sync();
} else if (wgi <= 2) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 72;" ::: "memory");
const int dw = wgi - 1, wq = warp & 3;
const uint32_t key = wq * 32 + lane;
for (int it = dw; it < nk; it += 2) {
const int s = it % STAGES, d = it % ND;
MW(full0 + 8 * s, (it / STAGES) & 1, 2, it);
if (it >= ND) MW(dempty0 + 8 * d, ((it / ND) - 1) & 1, 3, it);
const unsigned char* wst = smem + s * STAGE + X_STAGE;
''' + _dd_blk091 + '''const uint4 ex = *reinterpret_cast<const uint4*>(wst + 6144);
uint4 a[4];
a[0] = decode8(l0.x, l0.y, xw.x);
a[1] = decode8(l0.z, l0.w, xw.y);
a[2] = decode8(l1.x, l1.y, xw.z);
a[3] = decode8(l1.z, l1.w, xw.w);
const uint32_t nex = (ex.x >> 24) - 1u;
if (nex >= 1) patch(a, ex.y, key);
if (nex >= 2) patch(a, ex.z, key);
if (nex >= 3) patch(a, ex.w, key);
if (nex > 3) {
const uint32_t* exc = reinterpret_cast<const uint32_t*>(wst + 6144);
for (uint32_t e = 4; e <= nex; ++e) patch(a, exc[e], key);
}
mbar_arrive(empty0 + 8 * s);
unsigned char* dst = dbuf + d * 8192 + key * 16;
#pragma unroll
for (int kk = 0; kk < 4; ++kk) *reinterpret_cast<uint4*>(dst + kk * 2048) = a[kk];
mbar_arrive(dfull0 + 8 * d);
}
if (S > 1) cg::this_cluster().sync();
} else {
asm volatile("setmaxnreg.inc.sync.aligned.u32 136;" ::: "memory");
float acc[NT / 2];
#pragma unroll
for (int i = 0; i < NT / 2; ++i) acc[i] = 0.f;
const int mw = wgi - 3, wq = warp & 3;
for (int it = mw; it < nk; it += 2) {
const int s = it % STAGES, d = it % ND;
MW(dfull0 + 8 * d, (it / ND) & 1, 4, it);
uint4 a[4];
const unsigned char* src = dbuf + d * 8192 + (wq * 32 + lane) * 16;
#pragma unroll
for (int kk = 0; kk < 4; ++kk) a[kk] = *reinterpret_cast<const uint4*>(src + kk * 2048);
mbar_arrive(dempty0 + 8 * d);
MW(full0 + 8 * s, (it / STAGES) & 1, 5, it);
''' + _dd_blk105 + '''Mma<NT>::go(acc, a[h], desc);
}
wg_commit();
wg_wait<0>();
mbar_arrive(empty0 + 8 * s);
}
asm volatile("bar.sync 2, 256;" ::: "memory");
float* P0 = reinterpret_cast<float*>(smem);
float* P1 = P0 + NT * PP;
{
float* P = mw ? P1 : P0;
''' + _dd_blk053 + '''const int ct = tid - 384;
''' + _dd_blk099 + '''''' + _dd_blk023 + '''''' + _dd_blk124 + '''cluster.sync();
''' + _dd_blk129 + '''''' + _dd_blk023 + '''''' + _dd_blk039 + '''}
}
''')

_src_cluster_finish = '''template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
const int n_keys, const int chunk) {
constexpr int NT = Cfg<L, false>::NT;
constexpr int STAGES = Cfg<L, false>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
const int tid = threadIdx.x;
const int CS = p.cs, rank = cl_rank(p);
const int RPC = fdiv_i(L * 16, CS);
const int pairs = p.Hkv >> 1;
const int bp = b * pairs + pair;
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
float* RB = PL + 1024;
float* RL = RB + RPC * 64;
constexpr int REGION = L * 16 * 64 + 1024;
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
{
float* g = p.scratch + ((int64_t)cl_gid(p) * CS + rank) * REGION;
for (int e = tid; e < L * 16 * 64; e += NT) g[e] = PB[e];
for (int e = tid; e < L * 16; e += NT) g[L * 16 * 64 + e] = PL[e];
__threadfence();
}
#endif
if (OKC_CLDBG) DBG(7);
cl_sync(p, 1);
DBG(4);
long long dbgc0 = 0;
if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
const int row0 = rank * RPC;
#if OKC_CLR2
if constexpr (L == 1) {
const int TOT0 = RPC * 17 * CS;
const int lcs = 31 - __clz(CS);
#pragma unroll 1
for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
int TOT = TOT0;
if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));
if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {
float4 v[2];
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int k = k0 + u * NT + tid;
const int item = k >> lcs, q = k & (CS - 1);
const int rl = item / 17, slot = item - rl * 17;
v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k < TOT) {
if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
#else
else v[u].x = cl_ld1(p, PL, q, L * 16 * 64 + row0 + rl, REGION);
#endif
}
}
#pragma unroll
for (int u = 0; u < 2; ++u) {
for (int off = 1; off < CS; off <<= 1) {
v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
}
const int k = k0 + u * NT + tid;
const int item = k >> lcs, q = k & (CS - 1);
const int rl = item / 17, slot = item - rl * 17;
if (k < TOT && q == 0) {
if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
else RL[rl] = v[u].x;
}
}
}
}
} else
#endif
{
constexpr int CSMAX = 16;
#if OKC_CLR4
for (int e = tid; e < RPC * 16; e += NT) {
const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
const bool lrow = (e & 15) == 0;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float la = 0.f;
#pragma unroll 1
for (int q0 = 0; q0 < CS; q0 += 4) {
float4 v[4];
float lv[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
#else
lv[u] = lrow ? cl_ld1(p, PL, q0 + u, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
}
#pragma unroll
for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
}
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
if (lrow) RL[e >> 4] = la;
}
if (false)
#endif
for (int e = tid; e < RPC * 16; e += NT) {
const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
const bool lrow = (e & 15) == 0;
float4 v[CSMAX];
float lv[CSMAX];
#pragma unroll
for (int q = 0; q < CSMAX; ++q) {
if (q < CS) {
v[q] = cl_ld4(p, PB, q, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
#else
lv[q] = lrow ? cl_ld1(p, PL, q, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
}
}
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float la = 0.f;
#pragma unroll
for (int q = 0; q < CSMAX; ++q)
if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
if (lrow) RL[e >> 4] = la;
}
}
if (OKC_CLDBG) {
long long c1;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
}
if (OKC_CLDBG) DBG(8);
DBG(14);
cl_sync(p, 2);
cl_done(p);
DBG(6);
bool fin = true;
if (OKC_CLDBG) DBG(9);
if (p.ncl > 1) {
fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
}
if (fin) {
if (OKC_CLDBG) DBG(10);
long long dbgc2 = 0;
if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
const float vscale = S.scl[1];
for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
const int e = eb + (tid & 31);
const bool act = e < RPC * 16;
const int rl = act ? (e >> 4) : 0, c4 = e & 15;
const int row = row0 + rl;
const int j = row >> 4, hh = row & 15;
const float lsum = act ? RL[rl] : 0.f;
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint2 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float2 gt = __bfloat1622float2(g2[k]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
ow[k] = *reinterpret_cast<uint32_t*>(&r2);
}
if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
}
if (OKC_CLDBG) {
long long c3;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
}
DBG(5);
}
}
'''

_src_t1_pf = ('''__device__ __forceinline__ void t1_pf(const void* p, u32 bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
#ifndef T1PF
#define T1PF 2
#endif
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// starts only after the previous one has completed and its writes are visible.

#define META_INFO 8
''' + _dd_blk087 + '''extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
t1_trigger();
const int t = blockIdx.x;
const int tid = threadIdx.x;
const uint4 pdl_wa = ((const uint4*)(nw + tid * 16))[0], pdl_wb = ((const uint4*)(nw + tid * 16))[1];
const int* pos = meta + META_POS;
// cmb28: route rows and router weights (complete before this MoE call) before the wait, y rows right after it.
int cr[8]; float csw[8]; uint4 cya[8], cyb[8];
#pragma unroll
for (int s = 0; s < 8; ++s) { cr[s] = pos[t * 8 + s]; csw[s] = tw[t * 8 + s]; }
if (M == 0x7fffffff) cmb28_trap();   // order point: the loads above stay in front of the wait
t1_wait();
#pragma unroll
for (int s = 0; s < 8; ++s) {
cya[s] = make_uint4(0u, 0u, 0u, 0u); cyb[s] = cya[s];
if (cr[s] >= 0) { const uint4* yp = (const uint4*)(y + (long long)cr[s] * 4096 + tid * 16); cya[s] = cmb28_ldy(yp); cyb[s] = cmb28_ldy(yp + 1); }
}
__shared__ float norm_inv[8];
#if NTMAX_ >= 4
__shared__ int live_slot[8], nlive, warps_per_slot;
__shared__ float norm_partial[8];
if (M > 64) {
// Metadata and the choice of warp groups are CTA-uniform. No row is
// cached: retain the clean control\'s BF16 global reads in the slot sum.
if (tid == 0) {
int n = 0;
for (int s = 0; s < 8; ++s)
if (pos[t * 8 + s] >= 0) live_slot[n++] = s;
nlive = n;
warps_per_slot = n <= 1 ? 8 : (n <= 2 ? 4 : (n <= 4 ? 2 : 1));
}
__syncthreads();
const int lane = tid & 31, warp = tid >> 5;
const int wps = warps_per_slot;
const int shift = wps == 8 ? 3 : (wps == 4 ? 2 : (wps == 2 ? 1 : 0));
const int group = warp >> shift, wloc = warp & (wps - 1);
if (group < nlive) {
const int row = pos[t * 8 + live_slot[group]];
float sum = 0.f;
for (int v = wloc * 32 + lane; v < 512; v += wps * 32) {
const uint4 yr = cmb28_ldy((const uint4*)(y + (long long)row * 4096 + v * 8));
const uint4 wr = ldg_b((const uint4*)(nw + v * 8));
const u32 yy[4] = {yr.x, yr.y, yr.z, yr.w};
const u32 ww[4] = {wr.x, wr.y, wr.z, wr.w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float f0 = __fmul_rn(bf2f(yy[i] & 65535u), bf2f(ww[i] & 65535u));
const float f1 = __fmul_rn(bf2f(yy[i] >> 16), bf2f(ww[i] >> 16));
sum = __fadd_rn(sum, __fmaf_rn(f0, f0, __fmul_rn(f1, f1)));
}
}
#pragma unroll
for (int d = 16; d; d >>= 1)
sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, d));
if (lane == 0) norm_partial[warp] = sum;
}
__syncthreads();
if (tid < nlive) {
float sum = norm_partial[tid * wps];
for (int w = 1; w < wps; ++w)
sum = __fadd_rn(sum, norm_partial[tid * wps + w]);
norm_inv[live_slot[tid]] = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / 4096.f), 1e-8f));
}
__syncthreads();
} else
#endif
{
const int norm_slot = tid >> 5, norm_lane = tid & 31;
int norm_row = cr[0];   // cmb28: the pre-wait route row of this warp\'s slot (no load after the wait)
#pragma unroll
for (int s = 1; s < 8; ++s) if (norm_slot == s) norm_row = cr[s];
float norm_sum = 0.f;
#if NTMAX_ == 1
if (M == 1) t1_wait();
#endif
if (norm_row >= 0) {
#pragma unroll
for (int k = 0; k < 8; ++k)
norm_sum = __fadd_rn(norm_sum, load_norm_partial(ss + (long long)norm_row * 256 + norm_lane + 32 * k));
}
#pragma unroll
for (int d = 16; d; d >>= 1)
norm_sum = __fadd_rn(norm_sum, __shfl_xor_sync(0xffffffffu, norm_sum, d));
if (norm_lane == 0)
norm_inv[norm_slot] = rsqrtf(__fadd_rn(__fmul_rn(norm_sum, 1.f / 4096.f), 1e-8f));
__syncthreads();
}
float wv[16];
{
const uint4 a = pdl_wa, b = pdl_wb;
''' + _dd_blk132 + '''}
// (y the BF16 GEMM2 output, every step rounded to FP32 as the baseline does).
''' + _dd_blk147 + '''const float inv = norm_inv[s];
const float sw = csw[s];
''' + _dd_blk033 + '''const float inv = norm_inv[s];
const float sw = csw[s];
const uint4 a = cya[s], b = cyb[s];
const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
''' + _dd_blk032 + '''uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
dst[0] = o[0]; dst[1] = o[1];
}
''')

_src_ntl_pass_many = ('''template <int MODE, int NT>
__device__ __noinline__ void ntl_pass_many(
''' + _dd_blk017 + '''constexpr int KS=1;
static_assert(NT>=2&&NT<=4,"NT2..4");
c2_tma_begin<MODE>(sm,wp);
constexpr int CPW = 64 / KS;
constexpr int SUB = KS * NT * 1024;
constexpr int STAGE_BYTES = CH * SUB;
constexpr int NGRP = CPW / 4;
const int g = lane >> 2, t = lane & 3;
float acc[NT][4], acc2[NT][4];
#pragma unroll
''' + _dd_blk026 + '''}
#pragma unroll
for (int k = 0; k < NSTAGE - 1; ++k) {
if (bl0) {
#pragma unroll
for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
}
''' + _dd_blk130 + '''char* const sstage=sm+NTL_BMAX+8192;
const u64* ctx=(const u64*)(sm+NTL_WORK+8);
const u32 bar=(u32)ctx[6];
u64 wd=0,sd=0; int tile0=0;
if(threadIdx.x==0) {
wd=ctx[MODE==1?1:3];sd=ctx[MODE==1?1:3];
tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
}
const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
static_assert(CH == 4 && NSTAGE == 2 && NGRP * 4 == CPW, "ipm1 group loop assumes one 4-chunk stage per group");
const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
int claimed = 0;
for (int grp = 0; grp < NGRP; ++grp) {
if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);
const bool more = (grp + 1 < NGRP);
c2_tma_wait(bar+(grp&1)*8,(grp>>1)&1);
const char* sfp=sstage+(grp&1)*8960+tp*192+lane*2;
const u32 sx=(u32)*(const u16*)sfp|((u32)*(const u16*)(sfp+64)<<16);
const u32 sy=(u32)*(const u16*)(sfp+128);
const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
for (int c = 0; c < 4; ++c) {
if (c == 0) {
cp_wait<NSTAGE - 2>();
        __syncthreads();
if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {
const int next=grp+1,stage=next&1;
const u32 bb=bar+stage*8;
asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],8960;" :: "r"(bb) : "memory");
c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*8960),wd,tile0,next,bb);
}
if (more) {
char* dst=sm+((grp+1)&1)*STAGE_BYTES;
if (bl0) {
#pragma unroll
for (int h=0;h<CH;++h) cp_b<MODE>(dst+h*SUB+bd0,bsrc0+(CH*(grp+1)+h)*128);
}
if (bl1) {
#pragma unroll
for (int h=0;h<CH;++h) cp_b<MODE>(dst+h*SUB+bd1,bsrc1+(CH*(grp+1)+h)*128);
}
}
cp_commit();
}
const uint4 wq=lds128(wstage+(grp&1)*8960+tp*2048+c*512+lane*16);
const u32 q=c==0?sx:c==1?(sx>>12):c==2?((sx>>24)|(sy<<8)):(sy>>4);
      const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
      const u32 sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
for (int pair = 0; pair < 2; ++pair) {
u32 a0, a1, a2, a3, d0, d1, d2, d3;
decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
for (int j = 0; j < NT; ++j) {
const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
}
}
}
}
if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;
cp_wait<0>();
__syncthreads();
if(threadIdx.x==0) {
asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar+8) : "memory");
}
#pragma unroll
for (int j = 0; j < NT; ++j) {
#pragma unroll
for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
}
if (KS > 1) {
float* red = (float*)sm;
const int warp = tp * KS + ks;
if (ks > 0) {
#pragma unroll
for (int j = 0; j < NT; ++j)
#pragma unroll
for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
}
    __syncthreads();
if (ks == 0) {
#pragma unroll
for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
for (int j = 0; j < NT; ++j)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
}
}
    __syncthreads();
if (ks > 0) return;
}
''' + _dd_blk056 + '''inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
}
}
''' + _dd_blk004 + '''''')

_src_ntl_pass_one = _cuda_variant(_src_ntl_pass_many, (
('(sy>>4', '''
c==3?(sy>>4):c==4?(sy>>16):c==5?((sy>>28)|(sz<<4)):c==6?(sz>>8):(sz>>20'''),
('8960+tp*2048', '17920+tp*4096'),
('''=0;h<CH;++h) cp_b<MODE>(dst+h*SUB+bd0,bsrc0+(CH*(grp+1)+h)*128);
}
if (bl1) {
#pragma unroll
for (int h=0;h<CH;++h) cp_b<MODE>(dst+h*SUB+bd1,bsrc1+(CH*(grp+1)+h)*''', ' = 0; h < HYB_CH1; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (HYB_CH1 * (grp + 1) + h) * '),
('=sm+((grp+1)&1)*', ' = sm + ((grp + 1) & 1) * '),
('e*8960', 'e*17920'),
('''8960;" :: "r"(bb) : "memory");
c2_linear_packet''', '''17920;" :: "r"(bb) : "memory");
hyb_linear_packet1'''),
('c < 4', 'c < 8'),
('''8960+tp*192+lane*2;
const u32 sx=(u32)*(const u16*)sfp|((u32)*(const u16*)(sfp+64)<<16);
const u32 sy=(u32)*(const u16*)(sfp+128''', '''17920+tp*384+lane*4;
const u32 sx=*(const u32*)sfp,sy=*(const u32*)(sfp+128),sz=*(const u32*)(sfp+256'''),
('e 4', 'e 8'),
('CH == 4 && NSTAGE == 2 && NGRP * 4', 'HYB_CH1 == 8 && NSTAGE == 2 && NGRP * 8'),
('=ctx[MODE==1?1:3];sd=ctx[MODE==1?1:3];', '=ctx[MODE==1?0:2];sd=ctx[MODE==1?1:3];'),
(('''CH * k + h) * 128);
}
''' + _dd_blk130 + '''char* const sstage=sm+NTL_BMAX+8192'''), '''HYB_CH1 * k + h) * 128);
}
cp_commit();
}
char* const wstage=sm+HYB_BMAX1;
char* const sstage=sm+HYB_BMAX1+16384'''),
('< CH', '< HYB_CH1'),
('/ 4', '/ 8'),
(' CH', ' HYB_CH1'),
(('''MODE, int NT>
__device__ __noinline__ void ntl_pass_many(
''' + _dd_blk017 + '''constexpr int KS=1;
static_assert(NT>=2&&NT<=4,"NT2..4");
c2_tma_begin<MODE>(sm,'''), ('''MODE>
__device__ __noinline__ void ntl_pass_one(
''' + _dd_blk017 + '''constexpr int NT=1,KS=1;
hyb_tma_begin1<MODE>(sm,''')),
))

_src_cta_pass_tma = _cuda_variant(_src_ntl_pass_one, (
(('''const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
''' + _dd_blk150 + ''''''), ('''          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
''' + _dd_blk076 + '''''')),
('''for (int h = 0; h < HYB_CH1; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (HYB_CH1 * (grp + 1) + h) * 128);
''', '''for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
'''),
('''hyb_linear_packet1((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
''', '''c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
'''),
('''static_assert(HYB_CH1 == 8 && NSTAGE == 2 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
''', '''static_assert(CH == 8 && NSTAGE == 2 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
'''),
('''char* const wstage=sm+HYB_BMAX1;
char* const sstage=sm+HYB_BMAX1+16384;
const u64* ctx=(const u64*)(sm+NTL_WORK+8);
''', '''char* const wstage=sm+16384;
char* const sstage=sm+32768;
const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
'''),
('''for (int h = 0; h < HYB_CH1; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (HYB_CH1 * k + h) * 128);
''', '''for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
'''),
('''constexpr int STAGE_BYTES = HYB_CH1 * SUB;
''', '''constexpr int STAGE_BYTES = CH * SUB;
'''),
('''hyb_tma_begin1<MODE>(sm,wp);
''', ''),
('''__device__ __noinline__ void ntl_pass_one(
''', '''__device__ __noinline__ void cta_pass_tma(
'''),
))

_src_cta_pass_5793 = _cuda_variant(_src_cta_pass_tma, (
('''}
}
}
}
}
''', '''}
}
}
}
}
return nitem;
}
'''),
('''p);
}
}
}
}
''', '''p);
}
}
}
}
if (last) break;
tau += 1;
nxt = false;
++nitem;
'''),
(('''          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
''' + _dd_blk076 + ''''''), ('''const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
''' + _dd_blk150 + '''''')),
('''if (tri) {
''', '''if (tri & 1) {
'''),
('''if (ks > 0) return;
''', '''if (ks > 0) return nitem;
'''),
('''if(threadIdx.x==0) {
asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar+8) : "memory");
''', ''),
('''if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;
''', '''const bool last = !nxt;
if (last) {
if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed | (p2pair ? P2_PAIRBIT : 0);
'''),
('''w);
}
}
}
''', '''w);
}
}
}
if (refill) sq = sn;
wpc += 8 * 32;
spc += 32;
'''),
('''const uint4 wq=lds128(wstage+(grp&1)*17920+tp*4096+c*512+lane*16);
const u32 q=c==0?sx:c==1?(sx>>12):c==2?((sx>>24)|(sy<<8)):
c==3?(sy>>4):c==4?(sy>>16):c==5?((sy>>28)|(sz<<4)):c==6?(sz>>8):(sz>>20);
      const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
      const u32 sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
''', '''const uint4 wq = wr[c % WR];
if ((c + WR < 8) || refill) wr[c % WR] = ldg_stream(wpc + (c + WR) * 32);
const u32 q = sw[c >> 1];
const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
'''),
('''if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {
const int next=grp+1,stage=next&1;
const u32 bb=bar+stage*8;
asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
}
''', ''),
('''if (c == 0) {
''', '''if (c == 0 && !fk) {
'''),
('''c2_tma_wait(bar+(grp&1)*8,(grp>>1)&1);
const char* sfp=sstage+(grp&1)*17920+tp*384+lane*4;
const u32 sx=*(const u32*)sfp,sy=*(const u32*)(sfp+128),sz=*(const u32*)(sfp+256);
const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
''', '''const bool refill = more || nxt;
if (refill) sn = ldg_stream(spc + 32);
const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
const u32 so = fk ? (u32)grp * (u32)STAGE_BYTES : (u32)(grp & 1) * (u32)STAGE_BYTES;
'''),
('''if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);
''', '''if (qctr != nullptr && !nxt && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, p2pair ? 2 : 1);
uint4 sn;
'''),
('''int claimed = 0;
''', ('''int claimed = 0, nitem = 1;
#pragma unroll 1
for (;;) {
#pragma unroll
''' + _dd_blk026 + '''}
''')),
('''static_assert(CH == 8 && NSTAGE == 2 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
''', '''static_assert(CH == 8 && NSTAGE == 2 && WR <= 8 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
'''),
('''5);
}
''', ('''5);
''' + _dd_blk040 + '''uint4 sq = ldg_stream(spc);
if (fk) { cp_wait<0>(); __syncthreads(); }
''')),
('''char* const wstage=sm+16384;
char* const sstage=sm+32768;
const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
const u32 bar=(u32)ctx[6];
u64 wd=0,sd=0; int tile0=0;
if(threadIdx.x==0) {
wd=ctx[MODE==1?0:2];sd=ctx[MODE==1?1:3];
tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
''', ''),
((''';
#pragma unroll
''' + _dd_blk026 + '''}
'''), (''';
#pragma unroll
''' + _dd_blk026 + '''}
}
cp_commit();
} else {
''')),
((''';
#pragma unroll
''' + _dd_blk026 + ''''''), ''';
#pragma unroll
for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
'''),
('''4];
''', '''4];
constexpr bool fk = (NT == 1 && KS == 1);
const bool p2pair = fk && (tri & 4) != 0;
bool nxt = fk && (tri & 2) != 0;
if (fk) {
if (bl0) {
#pragma unroll 1
for (int k = 0; k < NGRP; ++k) {
'''),
('''constexpr int NT=1,KS=1;
''', ''),
('''template <int MODE>
__device__ __noinline__ void cta_pass_tma(
''', '''%RS_ASM%
template <int MODE, int NT, int KS>
__device__ __noinline__ int cta_pass(
'''),
))

_src_comp = ('''template <int Q> __device__ __forceinline__ u32 comp(const uint4& v) { return Q == 0 ? v.x : Q == 1 ? v.y : Q == 2 ? v.z : v.w; }
template <int K, int NT, int KS, int SPC, int DEPTH>
__device__ __forceinline__ void mmc_body(const uint4* __restrict__ wc, const uint4* __restrict__ wraw, const uint2* __restrict__ fm,
const u16* __restrict__ x, u16* __restrict__ out, int m, int N, float oscale) {
constexpr int NCH = K / 64;
constexpr int NWORD = (NCH + 31) / 32;
''' + _dd_blk061 + '''const uint4* wcs = wc + (size_t)strip * NCH * 96 + lane;
const uint2* fms = fm + (size_t)strip * NWORD;
''' + _dd_blk089 + '''bool rf[DEPTH];
#define IG_LOAD_W(d, c)                                                                                         \\
  {                                                                                                              \\
    const uint2 f_ = fms[(c) >> 5];                                                                              \\
    const u32 bit_ = (f_.x >> ((c) & 31)) & 1u;                                                                  \\
    rf[d] = bit_ != 0;                                                                                           \\
    if (bit_) {                                                                                                  \\
      const int slot_ = (int)f_.y + __popc(f_.x & ((1u << ((c) & 31)) - 1u));                                    \\
      _Pragma("unroll") for (int q = 0; q < 4; ++q) rw[d][q] = ldw(wraw + ((size_t)slot_ * 4 + q) * 32 + lane);  \\
    } else {                                                                                                     \\
      _Pragma("unroll") for (int p = 0; p < 3; ++p) rw[d][p] = ldw(wcs + (size_t)(c) * 96 + p * 32);            \\
    }                                                                                                            \\
  }
#define IG_LOAD_X(d,c)     _Pragma("unroll") for (int n = 0; n < NT; ++n) { rx[d][n][0] = ldx(xp[n] + (c) * 8); rx[d][n][1] = ldx(xp[n] + (c) * 8 + 1); }
#define LOAD_CHUNK(d,c) { IG_LOAD_W(d,c); IG_LOAD_X(d,c); }
#pragma unroll
for (int d = 0; d < DEPTH; ++d) {
 if (d < NMINE) { const int c = j + d * KS; IG_LOAD_W(d, c); }
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int d = 0; d < DEPTH; ++d) {
 if (d < NMINE) { const int c = j + d * KS; IG_LOAD_X(d, c); }
}
float acc[2][NT][4], accr[NT][4];
#pragma unroll
for (int n = 0; n < NT; ++n) {
#pragma unroll
for (int e = 0; e < 4; ++e) { acc[0][n][e] = 0.f; acc[1][n][e] = 0.f; accr[n][e] = 0.f; }
}
#pragma unroll
for (int i0 = 0; i0 < NMINE; i0 += DEPTH) {
#pragma unroll
for (int d = 0; d < DEPTH; ++d) {
const int i = i0 + d;
if (i < NMINE) {
if (rf[d]) {
''' + _dd_blk145 + '''mma16816(accr[n], rw[d][0].x, rw[d][0].y, rw[d][0].z, rw[d][0].w, x0.x, x0.y);
mma16816(accr[n], rw[d][1].x, rw[d][1].y, rw[d][1].z, rw[d][1].w, x0.z, x0.w);
mma16816(accr[n], rw[d][2].x, rw[d][2].y, rw[d][2].z, rw[d][2].w, x1.x, x1.y);
mma16816(accr[n], rw[d][3].x, rw[d][3].y, rw[d][3].z, rw[d][3].w, x1.z, x1.w);
}
} else {
#define QSTEP(Q, XA, XB, XC)                                                                                     \\
          {                                                                                                      \\
            u32 a0, a1, a2, a3;                                                                                  \\
            decode_comp(comp<Q>(rw[d][0]), comp<Q>(rw[d][1]), comp<Q>(rw[d][2]), a0, a1, a2, a3);               \\
            _Pragma("unroll") for (int n = 0; n < NT; ++n) {                                                     \\
              const uint4 xa = xv[n] ? rx[d][n][Q / 2] : make_uint4(0, 0, 0, 0);                                 \\
              mma16816(acc[Q & 1][n], a0, a1, a2, a3, (Q & 1) ? xa.z : xa.x, (Q & 1) ? xa.w : xa.y);            \\
            }                                                                                                    \\
          }
QSTEP(0, 0, 0, 0) QSTEP(1, 0, 0, 0) QSTEP(2, 0, 0, 0) QSTEP(3, 0, 0, 0)
}
if (i + DEPTH < NMINE) { const int c = j + (i + DEPTH) * KS; LOAD_CHUNK(d, c); }
}
}
}
float res[NT][4];
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int e = 0; e < 4; ++e) res[n][e] = (acc[0][n][e] + acc[1][n][e]) * oscale + accr[n][e];
''' + _dd_blk020 + '''''')

_src_r8_m128_tune_RL = ('''@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
''' + _dd_blk029 + '''    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  auto lpp_wl=[&](int i) {
''' + _dd_blk029 + '''  };
  auto lpp_xl=[&](int i) {
    int s=i%ST;
    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  auto lpp_l2=[&](int i) {
    if constexpr(PACK==1) asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" :: "l"(w+((long)nt*IT+i)*AB),"r"(AB) : "memory");
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) lpp_wl(i);
    #pragma unroll 1
    for(int i=ST;i<IT;i++) lpp_l2(i);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) lpp_xl(i);
  }
  if constexpr(!(PIPE&4)) __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      rl_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
''' + _dd_blk059 + '''    }
  }
  __syncthreads();
''' + _dd_blk126 + '''}

''')

_src_LIVE_ST1_SOURCE_daf4 = ('''// ---- st1 UPC v3: st_unpool_f1 as 64 CTAs x 256 threads, the strip\'s 128 KB by 8 bulk copies (TMA) into shared memory ----
#ifndef UPC_TS
#define UPC_TS(s) do { } while (0)
#endif
extern "C" __global__ __launch_bounds__(256,2) void st_unpool_c2(
const uint4* wf,const u16* Y,const float* ss,const int* ids,const int* ls_ptr,int lc,const float* tw,const u16* nw,
u16* out,int N,unsigned* f1flag) {
constexpr int NCH=64,KS=16,NMINE=4;
__shared__ __align__(16) u32 xs[2048];
__shared__ __align__(16) float red[KS*4*32];
__shared__ float inv[8],sw[8];
__shared__ __align__(8) unsigned long long upc_bar;
extern __shared__ __align__(128) unsigned char upc_dyn[];
const int lt=threadIdx.x,lw=lt>>5,lane=lt&31,g=lane>>2,t=lane&3;
const int strip=blockIdx.x;
const unsigned wsm=(unsigned)__cvta_generic_to_shared(upc_dyn);
const unsigned bar=(unsigned)__cvta_generic_to_shared(&upc_bar);
UPC_TS(0);
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int ls=*ls_ptr;
if(lt==0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#if F1_ACQ
{
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f1flag) : "memory");
if(!v) {
unsigned long long t0, t1;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
do {
__nanosleep(32);
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f1flag) : "memory");
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
if(t1-t0>2000000000ull) __trap();
} while(!v);
}
asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(f1flag+1), "r"(1u) : "memory");
}
#endif
}
__syncthreads();
UPC_TS(1);
int rows=0;
#pragma unroll
for(int s=0;s<8;++s) rows|=((unsigned)((ids[s]-ls)&255)<(unsigned)lc)?(1<<s):0;
float swv=0.f;
if(lane==0)swv=tw[lw];
const uint4 wv0=st_ldc(nw+lt*8),wv1=st_ldc(nw+(lt+256)*8);
if(lt==0) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(131072u) : "memory");
const unsigned char* src=reinterpret_cast<const unsigned char*>(wf)+(size_t)strip*NCH*2048;
#pragma unroll
for(int d=0;d<8;++d)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 16384, [%2];"
:: "r"(wsm+d*16384), "l"(src+(size_t)d*16384), "r"(bar) : "memory");
}
UPC_TS(2);
if(ls==0x7fffffff)asm volatile("trap;":::"memory");
stp_wait();
UPC_TS(3);
const int rr=((rows>>lw)&1)?lw:-1;
float sv[8];
#pragma unroll
for(int k=0;k<8;++k)sv[k]=rr>=0?st_ldf(ss+(size_t)rr*256+lane+k*32):0.f;
uint4 yv[2][8];
#pragma unroll
for(int h2=0;h2<2;++h2)
#pragma unroll
for(int s=0;s<8;++s) yv[h2][s]=((rows>>s)&1)?st_ldx(Y+(size_t)s*4096+(lt+256*h2)*8):make_uint4(0u,0u,0u,0u);
{
float z=0.f;
if(rr>=0) {
#pragma unroll
for(int k=0;k<8;++k)z=__fadd_rn(z,sv[k]);
''' + _dd_blk133 + '''sw[lw]=swv;
inv[lw]=rr>=0?rsqrtf(__fadd_rn(__fmul_rn(z,1.f/4096.f),1e-8f)):0.f;
}
}
__syncthreads();
UPC_TS(4);
#pragma unroll
for(int h2=0;h2<2;++h2) {
const int tid=lt+256*h2;
const uint4 wv=h2?wv1:wv0;
''' + _dd_blk125 + '''const u32 y0[4]={yv[h2][k].x,yv[h2][k].y,yv[h2][k].z,yv[h2][k].w},y1[4]={yv[h2][k+4].x,yv[h2][k+4].y,yv[h2][k+4].z,yv[h2][k+4].w};
''' + _dd_blk027 + '''UPC_TS(5);
{
unsigned ok=0;
while(!ok) asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\\nselp.u32 %0,1,0,p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
}
UPC_TS(6);
#pragma unroll
for(int h2=0;h2<2;++h2) {
const int j=lw+8*h2;
float acc[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
#pragma unroll
for(int i=0;i<NMINE;++i) {
const int c=j+i*KS;
uint4 rw[4];
#pragma unroll
for(int q=0;q<4;++q) {
const unsigned a=wsm+(unsigned)((c*4+q)*512+lane*16);
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(rw[q].x),"=r"(rw[q].y),"=r"(rw[q].z),"=r"(rw[q].w) : "r"(a));
}
const uint4 z4=make_uint4(0u,0u,0u,0u);
const uint4 x0=g==0?st_shared4(xs+c*32+t*8):z4;
const uint4 x1=g==0?st_shared4(xs+c*32+t*8+4):z4;
st_mma(acc[0],rw[0].x,rw[0].y,rw[0].z,rw[0].w,x0.x,x0.y);
st_mma(acc[1],rw[1].x,rw[1].y,rw[1].z,rw[1].w,x0.z,x0.w);
st_mma(acc[0],rw[2].x,rw[2].y,rw[2].z,rw[2].w,x1.x,x1.y);
st_mma(acc[1],rw[3].x,rw[3].y,rw[3].z,rw[3].w,x1.z,x1.w);
}
#pragma unroll
for(int e=0;e<4;++e)red[(j*4+e)*32+lane]=acc[0][e]+acc[1][e];
}
__syncthreads();
if(lw!=0)return;
float res[4];
#pragma unroll
for(int e=0;e<4;++e)res[e]=red[e*32+lane];
#pragma unroll
for(int k2=1;k2<KS;++k2)
#pragma unroll
for(int e=0;e<4;++e)res[e]+=red[(k2*4+e)*32+lane];
if(t==0) {
out[16*strip+g]=(u16)st_f2bf(res[0]);
out[16*strip+g+8]=(u16)st_f2bf(res[2]);
}
UPC_TS(7);
}
''')

_src_r8_m128_OL = _cuda_variant(_cuda_rename(_src_r8_m128_tune_RL, (('rl_tma', 'ol_tma'), ('rl_desc', 'ol_desc'))), (
('''        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
''', '''        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
'''),
('''      rl_wait(full+s*8,(i/ST)&1);
''', '''      ol_wait(full+s*8,(i/ST)&1);
'''),
('''      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
''', '''      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
'''),
('''  if constexpr(!(PIPE&4)) __syncthreads();
''', '''  __syncthreads();
'''),
('''  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
''', ''),
('''  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
''', '''  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
'''),
('''__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
''', '''__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
'''),
))

_src_cta_pass = _cuda_variant(_src_cta_pass_5793, (
(('''
''' + _dd_blk150 + '''}
}
}
}
if (last) break;
tau += 1;
nxt = false;
++nitem;
}
return nitem;
}
'''), ('''
''' + _dd_blk076 + '''}
}
}
}
}
''')),
(''');
if (ti < cnt) {
''', ''');
if (ti < cnt) {
          '''),
('i & 1', 'i'),
('n nitem', 'n'),
('''s();
}''', 's();'),
(' | (p2pair ? P2_PAIRBIT : 0)', ''),
('''refill) sq = sn;
wpc += 8 * 32;
spc += 32;
}
const bool last = !nxt;
if (last) {''', '''more) sq = sn;
}'''),
('+ (c', '+ (ii'),
('| refill', '| more'),
('if (c == 0 && !fk', '''const int ii = grp * 8 + c;
if (c == 0'''),
('fk ? (u32)grp * (u32)STAGE_BYTES : ', ''),
('''const bool refill = more || nxt;
if (refill) sn = ldg_stream(spc +''', 'if (more) sn = ldg_stream(spc + (grp + 1) *'),
('p2pair ? 2 : ', ''),
((''', nitem = 1;
#pragma unroll 1
for (;;) {
#pragma unroll
''' + _dd_blk026 + '''}
for (int grp = 0; grp < NGRP; ++grp) {
if (qctr != nullptr && !nxt'''), ''';
for (int grp = 0; grp < NGRP; ++grp) {
if (qctr != nullptr'''),
(('''}
cp_commit();
} else {
#pragma unroll
for (int k = 0; k < NSTAGE - 1; ++k) {
if (bl0) {
#pragma unroll
for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
}
cp_commit();
}
''' + _dd_blk040 + '''uint4 sq = ldg_stream(spc);
if (fk) { cp_wait<0>(); __syncthreads(); }'''), ('''cp_commit();
''' + _dd_blk040 + '''uint4 sq = ldg_stream(spc);''')),
('''constexpr bool fk = (NT == 1 && KS == 1);
const bool p2pair = fk && (tri & 4) != 0;
bool nxt = fk && (tri & 2) != 0;
if (fk) {
if (bl0) {
#pragma unroll 1
for (int k = 0; k < NGRP; ++k) {
#pragma unroll
for (int ''', ('''#pragma unroll
''' + _dd_blk026 + '''}
#pragma unroll
for (int k = 0; k < NSTAGE - 1; ++k) {
if (bl0) {
#pragma unroll
for (int ''')),
('_ int', '_ void'),
))

_src_r8_rt_b2o_OLAYER = _cuda_variant(_cuda_rename(_src_r8_m128_tune_RL, (('rl_tma', 'r3_o32_o_direct_a_ol_tma'), ('rl_desc', 'r3_o32_o_direct_a_ol_desc'))), (
(('''  __syncthreads();
''' + _dd_blk126 + ''''''), '''
'''),
(('''      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
''' + _dd_blk059 + ''''''), '''      #pragma unroll
      for(int h=0;h<2;h++) {
        int token=mt*T+(tid/128)*BN+col+8*j;
        if(token<m) out[(long)token*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h]);
        if(token+1<m) out[(long)(token+1)*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h+1]);
      }
'''),
('''    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
''', '''    int row=(tid%128/32)*16+(tid%32)/4;
    int col=2*(tid%4);
'''),
('''        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
''', '''        if constexpr(PIPE&2) r3_o32_o_direct_a_ol_arrive(empty+(done%ST)*8);
'''),
('''      rl_wait(full+s*8,(i/ST)&1);
''', '''      r3_o32_o_direct_a_ol_wait(full+s*8,(i/ST)&1);
'''),
('''      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
''', '''      for(int i=ST;i<IT;i++) {r3_o32_o_direct_a_ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
'''),
('''  if constexpr(!(PIPE&4)) __syncthreads();
''', '''  __syncthreads();
'''),
('''    #pragma unroll 1
    for(int i=ST;i<IT;i++) lpp_l2(i);
''', ''),
('''  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
''', ''),
('''  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
''', '''  uint32_t base=r3_o32_o_direct_a_ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
'''),
('''__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
''', '''__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void r3_o32_o_direct_a_ol_projection(
'''),
))

_src_LIVE_ST1_SOURCE_7ecd = ('''#define ST1F_IL 1
#define ST1F_PF 0
#ifndef ST1F_TS
#define ST1F_TS(s) do { } while (0)
#endif
template<int PHASE,int NRM>
__device__ __forceinline__ void st_flat(const uint4* W,const u16* S,const u16* X,u16* Y,
const int* ids,int ls,const float* gs,const u16* nw,float* ss,
u32* sx,float* partial,int n,u32 active,const u16* wpe,unsigned long long* xbar,int idl) {
constexpr int TILES=PHASE==1?512:256;
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;
const int G=(int)gridDim.x,bx=(int)blockIdx.x;
''' + _dd_blk092 + '''const int tau0=lb*base+(lb<rem?lb:rem);
u32 bits=active;
for(int j=0;j<a;++j)bits&=bits-1;
const int slot=__ffs(bits)-1,e=(__shfl_sync(0xffffffffu,idl,slot)-ls)&255;
const int ncw=nt*8;
''' + _dd_blk072 + '''uint4 scales0=st_load_scale(sf,u0,lane);
#pragma unroll
for(int r=0;r<ST_RING;++r) wr[r]=st_ldw(wp+(u0+r)*32);
''' + _dd_blk062 + '''ST1F_TS(2);
if(ls==0x7fffffff)asm volatile("trap;":::"memory");
stp_wait();
ST1F_TS(3);
bool staged=false;
u32 xph=0u;
if(NRM) {
if(!staged) {
uint4 c0,c1;
if(xbar){st1_bulk8k(sx,X,xbar,xph);xph^=1u;c0=st_shared4(sx+warp*256+lane*4);c1=st_shared4(sx+warp*256+128+lane*4);}
else{c0=st_ldx(X+warp*512+lane*8);c1=st_ldx(X+warp*512+256+lane*8);}
const u32 cv[8]={c0.x,c0.y,c0.z,c0.w,c1.x,c1.y,c1.z,c1.w};
const u32 gv[8]={nv0.x,nv0.y,nv0.z,nv0.w,nv1.x,nv1.y,nv1.z,nv1.w};
float q=0.f;
#pragma unroll
for(int i=0;i<8;++i) {
const float x0=st_bf2f(cv[i]),x1=__uint_as_float(cv[i]&0xffff0000u);
q=fmaf(x0,x0,q);q=fmaf(x1,x1,q);
}
#pragma unroll
for(int m=16;m;m>>=1)q+=__shfl_xor_sync(0xffffffffu,q,m);
if(lane==0)partial[warp]=q;
        __syncthreads();
float tt=0.f;tt+=partial[lane&7];
#pragma unroll
for(int m=4;m;m>>=1)tt+=__shfl_xor_sync(0xffffffffu,tt,m);
const float r=rsqrtf(tt*(1.0f/4096)+1e-5f);
u32 o[8];
#pragma unroll
for(int i=0;i<8;++i)
o[i]=st_f2bf2(st_bf2f(cv[i])*r*st_bf2f(gv[i]),__uint_as_float(cv[i]&0xffff0000u)*r*__uint_as_float(gv[i]&0xffff0000u));
st_sts4(sx+warp*256+lane*4,o[0],o[1],o[2],o[3]);
st_sts4(sx+warp*256+128+lane*4,o[4],o[5],o[6],o[7]);
staged=true;
}
}
if constexpr(PHASE==1) {
    __syncthreads();
} else {
st1_bulk8k(sx,X+(u64)slot*4096,xbar,xph);xph^=1u;
}
ST1F_TS(4);
float c[4]={0.f,0.f,0.f,0.f};
const int tlA=u0>>6;
int cur=tlA;
#pragma unroll 1
for(int kb=0;kb<ncw;kb+=8) {
''' + _dd_blk141 + '''if(kb+8<ncw)scales1=st_load_scale(sf,ub+8,lane);
#pragma unroll
for(int r=0;r<8;++r) {
const int kc=(ub+r)&63;
const uint4 v=wr[r%ST_RING];
const u32 sw[4]={scales0.x,scales0.y,scales0.z,scales0.w};
const u32 words[4]={v.x,v.y,v.z,v.w};
const u32 scale=st_prmt(sw[r>>1],0u,(r&1)?0x4342u:0x4140u)*16u+0x76007600u;
const uint4 b0=st_shared4(sx+kc*32+t*8),b1=st_shared4(sx+kc*32+t*8+4);
const u32 bv[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
#pragma unroll
for(int s=0;s<4;++s) {
u32 a0,a1,a2,a3;st_decode(words[s],scale,a0,a1,a2,a3);
st_mma(c,a0,a1,a2,a3,bv[2*s],bv[2*s+1]);
}
if(kb+r+ST_RING<ncw) wr[r%ST_RING]=st_ldw(wp+(ub+r+ST_RING)*32);
''' + _dd_blk015 + '''const int col=etau*16+g;
if(t==0){Y[(u64)slot*4096+col]=(u16)y0;Y[(u64)slot*4096+col+8]=(u16)y1;}
const float f0=__fmul_rn(st_bf2f(y0),st_bf2f(nwp&0xffffu));
const float f1=__fmul_rn(st_bf2f(y1),st_bf2f(nwp>>16));
float z=__fadd_rn(__fmul_rn(f0,f0),__fmul_rn(f1,f1));
#pragma unroll
for(int d=4;d<=16;d*=2)z=__fadd_rn(z,__shfl_xor_sync(0xffffffffu,z,d));
if(g==0&&t==0)ss[(u64)slot*256+etau]=z;
}
}
ST1F_TS(6);
}
''')

_src_st_grid = _cuda_variant(_src_LIVE_ST1_SOURCE_7ecd, (
('''etau]=z;
}
}
ST1F_TS(6);
}
''', '''tau]=z;
}
}
    __syncthreads();
}
}
'''),
(('''ncw) wr[r%ST_RING]=st_ldw(wp+(ub+r+ST_RING)*32);
''' + _dd_blk015 + '''const int col=etau'''), '''KC) {
wr[r%ST_RING]=st_ldw(wp+(kc+ST_RING)*32+lane);
}
}
if(kb+8<KC)scales0=scales1;
}
if(t==0) {partial[warp*16+g]=c[0];partial[warp*16+g+8]=c[2];}
    __syncthreads();
if(kpart==0) {
float a=partial[npart*KS*16+g],b=partial[npart*KS*16+g+8];
#pragma unroll
for(int k=1;k<KS;++k) {
a=__fadd_rn(a,partial[(npart*KS+k)*16+g]);
b=__fadd_rn(b,partial[(npart*KS+k)*16+g+8]);
}
const float scale=st_bf2f(st_f2bf(gse))*256.f;
const u32 y0=st_f2bf(__fmul_rn(st_bf2f(st_f2bf(a)),scale));
const u32 y1=st_f2bf(__fmul_rn(st_bf2f(st_f2bf(b)),scale));
if(PHASE==1) {
if(t==0)Y[(u64)slot*4096+tau*8+g]=(u16)st_f2bf(st_silu_mul(st_bf2f(y0),st_bf2f(y1)));
} else {
const int col=tau'''),
('st_shared4(sx+kc*32+t*8),b1=st_shared4(sx+kc*32+t*8+4', '((PHASE==1 || KS<4 || true)?st_shared4(sx+kc*32+t*8):c2db_global4((const u32*)X+(u64)slot*2048+kc*32+t*8)),b1=((PHASE==1 || KS<4 || true)?st_shared4(sx+kc*32+t*8+4):c2db_global4((const u32*)X+(u64)slot*2048+kc*32+t*8+4)'),
('(ub+r)&63', 'kpart*KC+kb+r'),
(('''ncw;kb+=8) {
''' + _dd_blk141 + '''if(kb+8<ncw)scales1=st_load_scale(sf,ub'''), '''KC;kb+=8) {
uint4 scales1;if(kb+8<KC)scales1=st_load_scale(sf,kpart*KC+kb'''),
(''';
const int tlA=u0>>6;
int cur=tlA''', ''),
('''
ST1F_TS(4)''', ''' else if constexpr(PHASE==1 || KS<4) {
const uint4* src=(const uint4*)(X+(PHASE==1?0:(u64)slot*4096));
for(int j=tid;j<512;j+=256) {
const u32 dst=(u32)__cvta_generic_to_shared(sx+j*4);
asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(dst),"l"(src+j) : "memory");
}
 asm volatile("cp.async.commit_group;cp.async.wait_group 0;" ::: "memory");
}
if constexpr(PHASE==1) __syncthreads()'''),
('''
if constexpr(PHASE==1) {
    __syncthreads();
} else''', ' else if constexpr(PHASE==2)'),
('''ST1F_TS(3);
bool staged=false;
u32 xph=0u;
''', ''),
(('''wr[r]=st_ldw(wp+(u0+r)*32);
''' + _dd_blk062 + '''ST1F_TS(2);'''), '''{
const int kc=kpart*KC+r;
wr[r]=st_ldw(wp+kc*32+lane);
}
uint4 nv0,nv1;
if(NRM&&!staged){nv0=st_ldc(wpe+warp*512+lane*8);nv1=st_ldc(wpe+warp*512+256+lane*8);}'''),
(',u0', ',kpart*KC'),
(('''ncw=nt*8;
''' + _dd_blk072 + ''''''), '''tau=group*(8/KS)+npart;
const float gse=gs[e];
u32 nwp=0u;
if(PHASE==2&&kpart==0)nwp=(u32)nw[tau*16+g]|((u32)nw[tau*16+g+8]<<16);
const u64 tile=(u64)e*TILES+tau;
const uint4* wp=W+tile*2048;
const u16* sf=S+tile*2048;
uint4 wr[ST_RING];'''),
(('''G=(int)gridDim.x,bx=(int)blockIdx.x;
''' + _dd_blk092 + '''const int tau0=lb*base+(lb<rem?lb:rem)'''), '''kpart=warp%KS,npart=warp/KS;
bool staged=false;
u32 xph=0u;
for(int work=blockIdx.x;work<n*GROUPS;work+=gridDim.x) {
const int a=work/GROUPS,group=work%GROUPS'''),
('''6;
''', '''6;
constexpr int GROUPS=TILES*KS/8, KC=64/KS;
'''),
('st_flat', 'st_grid'),
('''#define ST1F_IL 1
#define ST1F_PF 0
#ifndef ST1F_TS
#define ST1F_TS(s) do { } while (0)
#endif
template<int PHASE,int ''', 'template<int PHASE,int KS,int '),
))

_src_META_POS = ('''#define LC_MAX 256
#define NTMAX_ 4
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
''' + _dd_blk087 + '''__device__ __forceinline__ void fd32_route_kernel(int* rk_sm, const int* __restrict__ ids, int M, const int* __restrict__ ls_ptr, int local_count,
int* __restrict__ meta, float* __restrict__ ss,
const float* __restrict__ gs1, const float* __restrict__ gs2) {
int* s_cnt = rk_sm;
''' + _dd_blk054 + '''int* s_rank = rk_sm + 9 * LC_MAX + 32;   // M*8
const int tid = threadIdx.x;
const int lane = tid & 31, wid = tid >> 5;
const int local_start = *ls_ptr;
const int P = M * 8;
if (M > 8 && M <= 64 && tid < LC_MAX) meta[META_DONE(M) + tid] = 0;
int* pos = meta + META_POS;
int* row_tok = meta + META_POS + P;
ActInfo* info = (ActInfo*)(meta + META_INFO);
if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; }
if (tid == 0) s_nact = 0;
__syncthreads();
for (int i = tid; i < P; i += blockDim.x) {
int e = (__ldcg(ids + i) - local_start) & 255;
''' + _dd_blk045 + '''// exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
int c = 0, ps = 0, xr = 0, xp = 0;
if (tid < LC_MAX) {
c = s_ac[tid]; ps = (c + 31) >> 5;
''' + _dd_blk024 + '''ai.sc1 = bf2f(f2bf(gs1[2*ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[2*ai.e])) * 256.f;
ai.pad0 = ((const int*)gs1)[2*ai.e+1]; ai.pad1 = ((const int*)gs2)[2*ai.e+1];
info[tid] = ai;
if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
''' + _dd_blk035 + '''int e = (__ldcg(ids + i) - local_start) & 255;
p = s_base[s_apos[e]] + r;
row_tok[p] = i >> 3;
}
pos[i] = p;
}
#if NTMAX_ >= 4
if (M <= 64) {
// s_ac is in the deterministic descending whole-expert-count order.
// Full passes are NT=4; at most one tail falls in NT=1/2/3/4 per expert.
if (tid < LC_MAX) {
const int count = s_ac[tid], tail = count & 31;
#pragma unroll
for (int b = 0; b < 4; ++b)
s_bucket[b][tid] = (b == 3 ? count >> 5 : 0) + (tail > 0 && ((tail + 7) >> 3) == b + 1);
}
__syncthreads();
if (tid < s_nact) {
const int count = s_ac[tid], full = count >> 5, tail = count & 31;
int offset[4] = {0, 0, 0, 0};
for (int f = 0; f < s_nact; ++f) {
#pragma unroll
for (int b = 0; b < 4; ++b) {
if (f < tid) offset[b] += s_bucket[b][f];
#pragma unroll
for (int bigger = b + 1; bigger < 4; ++bigger)
offset[b] += s_bucket[bigger][f];
}
}
int* passmap = meta + META_PASS(M);
for (int p = 0; p < full; ++p) passmap[offset[3] + p] = (p << 8) | tid;
if (tail) {
const int b = (tail - 1) >> 3;
passmap[offset[b] + (b == 3 ? full : 0)] = (full << 8) | tid;
}
}
}
#endif
}
''')

_src_META_POS_cd09 = _cuda_variant(_src_META_POS, (
('''0) {
int e = (__ldcg(ids + i)''', '''0) {
int e = (ids[i]'''),
('''2*ai.e])) * 256.f;
ai.pad0 = ((const int*)gs1)[2*ai.e+1]; ai.pad1 = ((const int*)gs2)[2*ai.e+1]''', '''ai.e])) * 256.f;
ai.pad0 = 0; ai.pad1 = 0'''),
('2*', ''),
('__ldcg(ids + i)', 'ids[i]'),
(('''int* s_cnt = rk_sm;
''' + _dd_blk054 + '''int* s_rank = rk_sm + 9 * LC_MAX + 32;   // M*8'''), ('''extern __shared__ int s_rank[];   // M*8 (fold16: M = 16; the arrays below follow it)
''' + _dd_blk113 + '''int& s_nact = *(s_base + LC_MAX + 16);''')),
('fd32_route_kernel(int* rk_sm, ', 'f16_route_kernel('),
('_ 4', '_ 2'),
))

_src_k2_body = ('''template <int C, int NT, int NCV, int RA>
__device__ __forceinline__ void k2_body(const u16* __restrict__ f, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta,
const u16* __restrict__ wpost, const u16* __restrict__ wnext,
float* __restrict__ s2, u16* __restrict__ out) {
constexpr int E = HD / C, Q = E / (NT * 4), W = NT / 32;
static_assert(Q * NT * 4 == E, "slice");
constexpr bool LOCAL1 = (NCV < HD) || RA;
constexpr int RN = NCV < HD ? NCV : HD;
constexpr int RQ = LOCAL1 ? (RN + NT * 4 - 1) / (NT * 4) : 1;
__shared__ Red<C, NT> red;
__shared__ Red<1, NT> red1;
const u32 rank = C == 1 ? 0u : cl_rank();
red_init(red);
const int row = blockIdx.x / C;
const u64 rb = (u64)row * HD, fb = (u64)row * NCV;
const int t = threadIdx.x;
uint2 fv[Q], pw[Q], wn[Q];
float4 sv[Q], al[Q], be[Q];
uint2 rf[RQ], rw[RQ];
if constexpr (LOCAL1 && C > 1) {
#pragma unroll
for (int i = 0; i < RQ; ++i) {
const int k = (i * NT + t) * 4;
if (RQ * NT * 4 == RN || k < RN) rw[i] = ld_w2(wpost + k);
else rw[i] = make_uint2(0u, 0u);
}
}
''' + _dd_blk036 + '''if (NCV == HD || e < NCV) pw[q] = ld_w2(wpost + e);
else pw[q] = make_uint2(0u, 0u);
al[q] = ld_w4f(alpha + e);
be[q] = ld_w4f(beta + e);
wn[q] = ld_w2(wnext + e);
}
if constexpr (C > 1 && NCV == 1024) { if ((u64)alpha == 0x8000000000000000ull) asm volatile("trap;" ::: "memory");
}
asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr (LOCAL1 && C > 1) {
#pragma unroll
for (int i = 0; i < RQ; ++i) {
const int k = (i * NT + t) * 4;
if (RQ * NT * 4 == RN || k < RN) rf[i] = ld_dep2(f + fb + k);
else rf[i] = make_uint2(0u, 0u);
}
}
''' + _dd_blk036 + '''if (NCV == HD || e < NCV) fv[q] = ld_dep2(f + fb + e);
else fv[q] = make_uint2(0u, 0u);
sv[q] = ld_dep4f(s + rb + e);
}
float4 v[Q];
#pragma unroll
for (int q = 0; q < Q; ++q) {
const u32 p0 = f2bf2(bflo(fv[q].x) * bflo(pw[q].x), bfhi(fv[q].x) * bfhi(pw[q].x));
const u32 p1 = f2bf2(bflo(fv[q].y) * bflo(pw[q].y), bfhi(fv[q].y) * bfhi(pw[q].y));
v[q] = make_float4(bflo(p0), bfhi(p0), bflo(p1), bfhi(p1));
}
float ss = 0.f;
if constexpr (LOCAL1 && C > 1) {
#pragma unroll
for (int i = 0; i < RQ; ++i) {
const u32 p0 = f2bf2(bflo(rf[i].x) * bflo(rw[i].x), bfhi(rf[i].x) * bfhi(rw[i].x));
const u32 p1 = f2bf2(bflo(rf[i].y) * bflo(rw[i].y), bfhi(rf[i].y) * bfhi(rw[i].y));
const float x0 = bflo(p0), x1 = bfhi(p0), x2 = bflo(p1), x3 = bfhi(p1);
ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
}
} else {
#pragma unroll
for (int q = 0; q < Q; ++q) {
ss = fmaf(v[q].x, v[q].x, ss); ss = fmaf(v[q].y, v[q].y, ss);
ss = fmaf(v[q].z, v[q].z, ss); ss = fmaf(v[q].w, v[q].w, ss);
}
}
float tot1;
if constexpr (LOCAL1 || C == 1) tot1 = rsum<1, NT, false>(ss, red1, 0, 0);
else tot1 = rsum<C, NT, true>(ss, red, 0, rank);
const float r1 = rsqrtf(tot1 * (1.0f / HD) + 1e-8f);
float4 ns[Q];
float ss2 = 0.f;
''' + _dd_blk036 + '''const u32 p0 = f2bf2(v[q].x * r1, v[q].y * r1);
const u32 p1 = f2bf2(v[q].z * r1, v[q].w * r1);
''' + _dd_blk112 + '''st4f(s2 + rb + e, ns[q]);
ss2 = fmaf(ns[q].x, ns[q].x, ss2); ss2 = fmaf(ns[q].y, ns[q].y, ss2);
ss2 = fmaf(ns[q].z, ns[q].z, ss2); ss2 = fmaf(ns[q].w, ns[q].w, ss2);
}
float tot2;
if constexpr (LOCAL1 || C == 1) tot2 = rsum<C, NT, true>(ss2, red, 1, rank);
else tot2 = rsum<C, NT, false>(ss2, red, 1, rank);
const float r2 = rsqrtf(tot2 * (1.0f / HD) + 1e-5f);
''' + _dd_blk036 + '''const float o0 = ns[q].x * r2 * bflo(wn[q].x), o1 = ns[q].y * r2 * bfhi(wn[q].x);
const float o2 = ns[q].z * r2 * bflo(wn[q].y), o3 = ns[q].w * r2 * bfhi(wn[q].y);
st2u(out + rb + e, f2bf2(o0, o1), f2bf2(o2, o3));
}
}
''')

_src_cpssm_smem_optin = (_cuda_dd_cap2_b_cpssm_smem_optin + ('''
''' + _dd_blk051 + '''auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
''' + _dd_blk044 + '''const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
''' + _dd_blk149 + '''if (m < 1 || m > MT * 8) return -5;
const bool cl = RED != 0;
if (!cl && S != 1) return -9;
if (cl && (S < 2 || S > 16)) return -9;
const int TV = std::min(4 * MT, (m + 1) / 2);
size_t sm = 0;
if (!(DIAG & 28)) {
if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
else sm = (size_t)(S + WK) * WR * RT * TV * 128;
}
sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
sm += F16_ABYTES;
''' + _dd_blk088 + '''max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
''' + _dd_blk086 + '''lc.gridDim = dim3(N / RB + F16_RCTAS, S, 1);
''' + _dd_blk063 + '''''' + _dd_blk005 + '''}
if constexpr (dd_cap2_b_cpssm_lpp_on<CN, CK>::v) {
''' + _dd_blk041 + '''lc.numAttrs += 1;
}
const cudaError_t launch_rc = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
(uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
(uint32_t)((uint64_t)u01 >> 32), f16a);
const cudaError_t last_error = cudaGetLastError();
return launch_rc == cudaSuccess && last_error == cudaSuccess ? 0 : -8;
}
'''))

_src_qkv16_launch_t = _cuda_variant(_src_cpssm_smem_optin, (
(', f16a', ''),
(('''if constexpr (dd_cap2_b_cpssm_lpp_on<CN, CK>::v) {
''' + _dd_blk041 + '''lc.numAttrs += 1;
}
'''), ''),
('''3];
lc.gridDim = dim3(N / RB + F16_RCTAS''', '''2];
lc.gridDim = dim3(N / RB'''),
('= dd_cap2_b_cpssm_smem_optin', '= r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_optin'),
('''sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
sm += F16_ABYTES;
''', '''if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
if (XM == 4) sm += (size_t)WR * WK * RT * M32xQFmt<FMT>::NA * 2048;
sm += (size_t)CP * NW * RT * M32xQFmt<FMT>::NL * 512;
'''),
('''512;
else if (RED == 2) sm = (size_t)S * NW * RT * TV''', '''TG * 512;
else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV)'''),
('''512 : 0;
else if (RED == 1''', '''TG * 512 : 0;
else if (RED == 5) sm = (size_t)NW*RT*MT*TG*512;
else if (RED == 6) sm = (size_t)(1+WK)*WR*RT*MT*TG*512;
else if (RED == 1'''),
('4 * MT', '4 * MT * TG'),
('8) return -5', '''TG * 8) return -5;
if (RED>=5 && (CWR*RT*MT*TG*32)%S) return -14'''),
('= NW * ', '= NW * TG * '),
(', CS', ', CS, XM, TG'),
((_cuda_dd_cap2_b_cpssm_smem_optin + ('''
''' + _dd_blk051 + '''auto kern = dd_cap2_b_cpssm_gemv''')), _source_qkv16_names('''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
static int qkv16_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query) {
auto kern = qkv16_gemv''')),
))

_src_m32x_q_smem_optin = _cuda_variant(_src_qkv16_launch_t, (
('''
const cudaError_t last_error = cudaGetLastError();
return launch_rc == cudaSuccess && last_error''', '''
 return cudaGetLastError()'''),
('''
const cudaError_t launch_rc = ''', '''
 '''),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_optin', 'm32x_q_smem_optin'),
('CWR*RT*MT*TG*32', 'MT*TG'),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_gemv', 'm32x_q_gemv'),
('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_launch_t', 'm32x_q_launch_t'),
('tem', (_cuda_m32x_q_smem_optin + '''
tem''')),
))

_src_cpssm_smem_optin_e52b = _cuda_variant(_src_cpssm_smem_optin, (
('''(uint32_t)((uint64_t)u01 >> 32), f16a);
''', '''(uint32_t)((uint64_t)u01 >> 32));
'''),
('''lc.gridDim = dim3(N / RB + F16_RCTAS, S, 1);
''', '''lc.gridDim = dim3(N / RB, S, 1);
'''),
('''sm += F16_ABYTES;
''', ''),
('''int S, int64_t t01, int64_t u01, int64_t stream, int query, const F16Args& f16a) {
''', '''int S, int64_t t01, int64_t u01, int64_t stream, int query) {
'''),
))

_src_st_ldf = (_cuda_st_ldf + ('''
''' + _dd_blk077 + '''const uint4* wf,const u16* Y,const float* ss,const int* ids,const int* ls_ptr,int lc,const float* tw,const u16* nw,
u16* out,int N) {
constexpr int NCH=64,KS=16,NMINE=4;
__shared__ __align__(16) u32 xs[2048];
__shared__ float red[KS*4*32];
__shared__ float inv[8],sw[8];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
const int j=warp,strip=blockIdx.x;
const uint4* wp=wf+((size_t)strip*NCH)*128+lane;
uint4 rw[NMINE][4];
#pragma unroll
for(int d=0;d<NMINE;++d) {
const int c=j+d*KS;
#pragma unroll
for(int q=0;q<4;++q)rw[d][q]=st_ldw(wp+(size_t)c*128+q*32);
}
const uint4 wv=st_ldc(nw+tid*8);
const int ls=*ls_ptr;
int rows=0;
#pragma unroll
for(int s=0;s<8;++s) rows|=((unsigned)((ids[s]-ls)&255)<(unsigned)lc)?(1<<s):0;
float swv=0.f;
if(warp<8&&lane==0)swv=tw[warp];
if(ls==0x7fffffff)asm volatile("trap;":::"memory");
stp_wait();
const int rr=(warp<8&&((rows>>warp)&1))?warp:-1;
float sv[8];
#pragma unroll
for(int k=0;k<8;++k)sv[k]=rr>=0?st_ldf(ss+(size_t)rr*256+lane+k*32):0.f;
uint4 yv[8];
#pragma unroll
for(int s=0;s<8;++s) yv[s]=((rows>>s)&1)?st_ldx(Y+(size_t)s*4096+tid*8):make_uint4(0u,0u,0u,0u);
if(warp<8) {
float z=0.f;
if(rr>=0) {
#pragma unroll
for(int k=0;k<8;++k)z=__fadd_rn(z,sv[k]);
''' + _dd_blk133 + '''sw[warp]=swv;
inv[warp]=rr>=0?rsqrtf(__fadd_rn(__fmul_rn(z,1.f/4096.f),1e-8f)):0.f;
}
}
__syncthreads();
{
''' + _dd_blk125 + '''const u32 y0[4]={yv[k].x,yv[k].y,yv[k].z,yv[k].w},y1[4]={yv[k+4].x,yv[k+4].y,yv[k+4].z,yv[k+4].w};
''' + _dd_blk027 + '''float acc[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
#pragma unroll
for(int i=0;i<NMINE;++i) {
const int c=j+i*KS;
const uint4 z4=make_uint4(0u,0u,0u,0u);
const uint4 x0=g==0?st_shared4(xs+c*32+t*8):z4;
const uint4 x1=g==0?st_shared4(xs+c*32+t*8+4):z4;
st_mma(acc[0],rw[i][0].x,rw[i][0].y,rw[i][0].z,rw[i][0].w,x0.x,x0.y);
st_mma(acc[1],rw[i][1].x,rw[i][1].y,rw[i][1].z,rw[i][1].w,x0.z,x0.w);
st_mma(acc[0],rw[i][2].x,rw[i][2].y,rw[i][2].z,rw[i][2].w,x1.x,x1.y);
st_mma(acc[1],rw[i][3].x,rw[i][3].y,rw[i][3].z,rw[i][3].w,x1.z,x1.w);
}
float res[4];
#pragma unroll
for(int e=0;e<4;++e)res[e]=acc[0][e]+acc[1][e];
#pragma unroll
for(int e=0;e<4;++e)red[(warp*4+e)*32+lane]=res[e];
__syncthreads();
if(j!=0)return;
#pragma unroll
for(int k2=1;k2<KS;++k2)
#pragma unroll
for(int e=0;e<4;++e)res[e]+=red[((warp+k2)*4+e)*32+lane];
if(t==0) {
out[16*strip+g]=(u16)st_f2bf(res[0]);
out[16*strip+g+8]=(u16)st_f2bf(res[2]);
}
}
'''))

_src_pool32_launch_t = _cuda_variant(_cuda_rename(_src_m32x_q_smem_optin, (('M32xQFmt', 'M32xFmt'),)), (
('''max_dyn = m32x_q_smem_optin() - (int)fa.sharedSizeBytes;
''', ''' max_dyn = r3_pool32_pooler_d9_cap2_a_m32x_smem_optin() - (int)fa.sharedSizeBytes;
'''),
('''else if (RED == 5) sm = (size_t)NW*RT*MT*TG*512;
else if (RED == 6) sm = (size_t)(1+WK)*WR*RT*MT*TG*512;
''', ''),
('''if (RED>=5 && (MT*TG)%S) return -14;
''', ''),
('''auto kern = m32x_q_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP>;
''', ''' auto kern = r3_pool32_pooler_d9_cap2_a_m32x_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP>;
'''),
('''static int m32x_q_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
''', '''static int r3_pool32_pooler_d9_cap2_a_m32x_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
'''),
((_cuda_m32x_q_smem_optin + '''
'''), ''),
))

_src_LT8_WCMB = '''extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, float* __restrict__ ss, int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M, unsigned* f8flag, const int* ids, const int* ls_ptr) {
  // LT8 wcmb: grid M x 8; CTA (t, cb) combines columns [512 cb, 512 cb + 512) of token t, 2 per thread, with NR8Z\'s
  // per-element arithmetic and slot order (the 8-CTA version did 16 columns per thread on 8 SMs: issue-bound).
  pdl_launch();  // LPP comb_trig8
#ifndef LT8C
#define LT8C(k)
#endif
  const int t = blockIdx.x >> 3;
  const int col = ((blockIdx.x & 7) << 9) + ((int)threadIdx.x << 1);
  LT8C(0);
  float wv[2];
  {
    const u32 a = (u32)pdl_load_i((const int*)(nw + col));
    wv[0] = bf2f(a & 0xffffu); wv[1] = bf2f(a >> 16);
  }
  LT8C(1);
  pdl_wait();  // NR8Z: ids/tw are also predecessor outputs, read them after this wait
  LT8C(2);
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  // the token\'s route rows once per CTA (lanes 0..7 of warp 0, .cg as NR8Z), broadcast through shared memory: 64 CTAs x
  // 8 warps re-reading the same ids / local_start lines through L2 doubled this round trip
  __shared__ int lt8_cr[8];
  if (threadIdx.x < 8) {
    const int s = (int)threadIdx.x;
    lt8_cr[s] = ((unsigned)((pdl_load_i(ids + t * 8 + s) - pdl_load_i(ls_ptr)) & 255) < 32u) ? t * 8 + s : -1;
  }
  if (M == 0x7fffffff) cmb28l_trap();   // order point
  __syncthreads();
  int cr[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) cr[s] = lt8_cr[s];
  LT8C(5);
  float cnorm[8]; u32 cy[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    cnorm[s] = 0.f; cy[s] = 0u;
    if (cr[s] >= 0) {
      cnorm[s] = pdl_load_f(ss + cr[s]);
      cy[s] = (u32)pdl_load_i((const int*)(y + (long long)cr[s] * 4096 + col));
    }
  }
  LT8C(6);
  float acc[2];
  if (M >= 32) {
    acc[0] = 0.f; acc[1] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (cr[s] >= 0) {
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(cnorm[s], 1.f / 4096.f), 1e-8f));
        const float sw = slot_w[s];
        acc[0] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(cy[s] & 0xffffu), wv[0]), inv), sw, acc[0]);
        acc[1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(cy[s] >> 16), wv[1]), inv), sw, acc[1]);
      }
    }
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float v[2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = k + 4 * h;
        v[h][0] = 0.f; v[h][1] = 0.f;
        if (cr[s] >= 0) {
          const float inv = rsqrtf(__fadd_rn(__fmul_rn(cnorm[s], 1.f / 4096.f), 1e-8f));
          const float sw = slot_w[s];
          v[h][0] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(cy[s] & 0xffffu), wv[0]), inv), sw);
          v[h][1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(cy[s] >> 16), wv[1]), inv), sw);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float pr = __fadd_rn(v[0][i], v[1][i]);
        acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
      }
    }
  }
  LT8C(3);
  *(u32*)(out + (long long)t * 4096 + col) = f2bf(acc[0]) | (f2bf(acc[1]) << 16);
  LT8C(4);
}
'''

_src_L8WS = ('''extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
  pdl_launch();  // LPP comb_trig8
const int t = blockIdx.x;
const int tid = threadIdx.x;
  const int* pos = meta + META_POS;
float wv[16];
{
const uint4* wp = (const uint4*)(nw + tid * 16);
const uint4 a = pdl_load_u4(wp), b = pdl_load_u4(wp + 1);
''' + _dd_blk132 + '''''' + _dd_blk050 + '''int cr[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) cr[s] = pdl_load_i(pos + t * 8 + s);
if (M == 0x7fffffff) cmb28l_trap();
  pdl_wait();  // PDL_A_COMBINE_WAIT: before ss[] or y[] reads
float cnorm[8]; uint4 cya[8], cyb[8];
#pragma unroll
for (int s = 0; s < 8; ++s) {
cnorm[s] = 0.f; cya[s] = make_uint4(0u, 0u, 0u, 0u); cyb[s] = cya[s];
if (cr[s] >= 0) {
cnorm[s] = pdl_load_f(ss + cr[s]);
const uint4* yq = (const uint4*)(y + (long long)cr[s] * 4096 + tid * 16);
cya[s] = pdl_load_u4(yq); cyb[s] = pdl_load_u4(yq + 1);
}
}
''' + _dd_blk147 + '''''' + _dd_blk135 + '''''' + _dd_blk033 + '''''' + _dd_blk135 + '''const uint4 a = cya[s], b = cyb[s];
const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
''' + _dd_blk032 + '''  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
''')

_src_v18s_smem_optin = _cuda_variant(_cuda_rename(_src_cpssm_smem_optin_e52b, (('dd_cap2_b_cpssm_smem_optin', 'v18s_smem_optin'),)), (
('''(uint32_t)((uint64_t)u01 >> 32));
''', '''(uint32_t)((uint64_t)u01 >> 32), f1a);
'''),
(''' 1;
}
''', ''' 1;
#endif
'''),
('''if constexpr (dd_cap2_b_cpssm_lpp_on<CN, CK>::v) {
''', '''#if F1_PDL
'''),
('''if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
if (query == 4) return (int)sm;
''', ''),
('''at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
lc.numAttrs = 2;
''', '''lc.numAttrs = 1;
'''),
('''cudaLaunchAttribute at[3];
lc.gridDim = dim3(N / RB, S, 1);
''', '''cudaLaunchAttribute at[2];
lc.gridDim = dim3(N / RB + F1_RCTAS, S, 1);
'''),
('''1);
}
''', '''1);
}
if (sm != F1_ROFF) return -13;
if (F1_WSM || F1_XSM) sm += 65536;
if (F1_XSM) sm += 65536;
'''),
('''sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
''', ''),
('''const int TV = std::min(4 * MT, (m + 1) / 2);
''', '''const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
'''),
('''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query) {
auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
const int policy = query / 100;
query %= 100;
''', '''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int v18s_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, const F1Args& f1a) {
auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
'''),
))

_src_smallm2_smem_optin_7dba = _cuda_variant(_src_v18s_smem_optin, (
(', f1a', ', f8a'),
('F1_PDL', 'F8_PDL'),
('F1_RCTAS', 'F8_RCTAS'),
('''F1_ROFF) return -13;
if (F1_WSM || F1_XSM) sm += 65536;
if (F1_XSM) sm += 65536''', '''F8_ROFF) return -13;
sm += F8_RBYTES'''),
('= v18s_smem_optin', '= smallm2_smem_optin'),
('''F1Args& f1a) {
auto kern = v18s_gemv''', '''F8Args& f8a) {
auto kern = smallm2_gemv'''),
('v18s_launch_t', 'smallm2_launch_t'),
('v18s_smem_optin', 'smallm2_smem_optin'),
))

_src_GATE = ('''#ifndef GATE
#define GATE(al, s, be, nb) fmaf((al), (s), (be) * (nb))
#endif
template <int C, int NT, int RA, int W32>
__device__ __forceinline__ void k1_body(const u16* __restrict__ a, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta,
const u16* __restrict__ w, float* __restrict__ s1, u16* __restrict__ h,
float* __restrict__ h32) {
constexpr int E = HD / C, Q = E / (NT * 4), W = NT / 32;
static_assert(Q * NT * 4 == E, "slice");
constexpr int RQ = RA ? HD / (NT * 8) : 1;
static_assert(!RA || RQ * NT * 8 == HD, "ra");
__shared__ Red<C, NT> red;
__shared__ Red<1, NT> red1;
const u32 rank = C == 1 ? 0u : cl_rank();
red_init(red);
const int row = blockIdx.x / C;
const u64 rb = (u64)row * HD;
const int t = threadIdx.x;
uint2 av[Q], wv[Q];
float4 sv[Q], al[Q], be[Q];
uint4 ra[RQ];
''' + _dd_blk036 + '''sv[q] = ld_row4f(s + rb + e);
al[q] = ld_w4f(alpha + e);
be[q] = ld_w4f(beta + e);
wv[q] = ld_w2(w + e);
}
if constexpr (C > 1 && W32) { if ((u64)alpha == 0x8000000000000000ull) asm volatile("trap;" ::: "memory");
}
asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr (RA) {
#pragma unroll
for (int i = 0; i < RQ; ++i) ra[i] = ld_dep4(a + rb + (u64)(i * NT + t) * 8);
}
''' + _dd_blk036 + '''av[q] = ld_dep2(a + rb + e);
}
float ss = 0.f;
if constexpr (RA) {
#pragma unroll
for (int i = 0; i < RQ; ++i) {
const u32 c[4] = {ra[i].x, ra[i].y, ra[i].z, ra[i].w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float x0 = bflo(c[j]), x1 = bfhi(c[j]);
ss = fmaf(x0, x0, ss);
ss = fmaf(x1, x1, ss);
}
}
} else {
#pragma unroll
for (int q = 0; q < Q; ++q) {
const float x0 = bflo(av[q].x), x1 = bfhi(av[q].x), x2 = bflo(av[q].y), x3 = bfhi(av[q].y);
ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
}
}
float tot1;
if constexpr (RA || C == 1) tot1 = rsum<1, NT, false>(ss, red1, 0, 0);
else tot1 = rsum<C, NT, true>(ss, red, 0, rank);
const float r1 = rsqrtf(tot1 * (1.0f / HD) + 1e-8f);
float4 ns[Q];
float ss2 = 0.f;
''' + _dd_blk036 + '''const u32 p0 = f2bf2(bflo(av[q].x) * r1, bfhi(av[q].x) * r1);
const u32 p1 = f2bf2(bflo(av[q].y) * r1, bfhi(av[q].y) * r1);
''' + _dd_blk112 + '''st4f(s1 + rb + e, ns[q]);
ss2 = fmaf(ns[q].x, ns[q].x, ss2); ss2 = fmaf(ns[q].y, ns[q].y, ss2);
ss2 = fmaf(ns[q].z, ns[q].z, ss2); ss2 = fmaf(ns[q].w, ns[q].w, ss2);
}
float tot2;
if constexpr (RA || C == 1) tot2 = rsum<C, NT, true>(ss2, red, 1, rank);
else tot2 = rsum<C, NT, false>(ss2, red, 1, rank);
const float r2 = rsqrtf(tot2 * (1.0f / HD) + 1e-5f);
''' + _dd_blk036 + '''const float o0 = ns[q].x * r2 * bflo(wv[q].x), o1 = ns[q].y * r2 * bfhi(wv[q].x);
const float o2 = ns[q].z * r2 * bflo(wv[q].y), o3 = ns[q].w * r2 * bfhi(wv[q].y);
st2u(h + rb + e, f2bf2(o0, o1), f2bf2(o2, o3));
if constexpr (W32) st4f(h32 + rb + e, make_float4(o0, o1, o2, o3));
}
}
''')

_src_LIVE_ST1_SOURCE = _cuda_variant(_src_st_ldf, (
('''r;
''', '''r;
f1_route_acquire(f1flag);
'''),
('''u16* out,int N) {
''', '''u16* out,int N,unsigned* f1flag) {
'''),
((_cuda_st_ldf + ('''
''' + _dd_blk077 + '''''')), '''extern "C" __global__ __launch_bounds__(512,1) void st_unpool_f1(
'''),
))

_src_f2bf = ('''__device__ __forceinline__ u16 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
// out[t][n] = sum_k W[n][k] x[t][k], t < m <= 8*NT. wf: fragment-ordered weights [N/16][K/64][4][32] uint4.
template <int K, int NT, int KS, int SPC, int DEPTH>
__device__ __forceinline__ void mm_body(const uint4* __restrict__ wf, const u16* __restrict__ x, u16* __restrict__ out, int m, int N) {
constexpr int NCH = K / 64;
''' + _dd_blk061 + '''const uint4* wp = wf + ((size_t)strip * NCH) * 128 + lane;
''' + _dd_blk089 + '''#pragma unroll
for (int d = 0; d < DEPTH; ++d) {
if (d < NMINE) {
const int c = j + d * KS;
''' + _dd_blk110 + '''float acc[2][NT][4];
#pragma unroll
for (int a = 0; a < 2; ++a)
#pragma unroll
for (int n = 0; n < NT; ++n) { acc[a][n][0] = acc[a][n][1] = acc[a][n][2] = acc[a][n][3] = 0.f; }
#pragma unroll
for (int i0 = 0; i0 < NMINE; i0 += DEPTH) {
#pragma unroll
for (int d = 0; d < DEPTH; ++d) {
const int i = i0 + d;
if (i < NMINE) {
''' + _dd_blk145 + '''mma16816(acc[0][n], rw[d][0].x, rw[d][0].y, rw[d][0].z, rw[d][0].w, x0.x, x0.y);
mma16816(acc[1][n], rw[d][1].x, rw[d][1].y, rw[d][1].z, rw[d][1].w, x0.z, x0.w);
mma16816(acc[0][n], rw[d][2].x, rw[d][2].y, rw[d][2].z, rw[d][2].w, x1.x, x1.y);
mma16816(acc[1][n], rw[d][3].x, rw[d][3].y, rw[d][3].z, rw[d][3].w, x1.z, x1.w);
}
if (i + DEPTH < NMINE) {
const int c = j + (i + DEPTH) * KS;
''' + _dd_blk110 + '''}
}
float res[NT][4];
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int e = 0; e < 4; ++e) res[n][e] = acc[0][n][e] + acc[1][n][e];
''' + _dd_blk020 + '''''')

_src_smallm2_smem_optin = _cuda_variant(_src_v18s_smem_optin, (
(', f1a', ''),
('''#endif
''', ''),
('''#if F1_PDL
''', ''),
(' + F1_RCTAS', ''),
('''
if (sm != F1_ROFF) return -13;
if (F1_WSM || F1_XSM) sm += 65536;
if (F1_XSM) sm += 65536;''', ''),
('= v18s_smem_optin', '= smallm2_smem_optin'),
(''', const F1Args& f1a) {
auto kern = v18s_gemv''', ''') {
auto kern = o95_smallm2_gemv'''),
('v18s_launch_t', 'smallm2_launch_t'),
('v18s_smem_optin', 'smallm2_smem_optin'),
))

_src_v18s_smem_optin_6966 = _cuda_variant(_src_v18s_smem_optin, (
('''(uint32_t)((uint64_t)u01 >> 32), f1a);
''', '''(uint32_t)((uint64_t)u01 >> 32));
'''),
('''#endif
''', ''),
('''#if F1_PDL
''', ''),
('''lc.gridDim = dim3(N / RB + F1_RCTAS, S, 1);
''', '''lc.gridDim = dim3(N / RB, S, 1);
'''),
('''if (sm != F1_ROFF) return -13;
if (F1_WSM || F1_XSM) sm += 65536;
if (F1_XSM) sm += 65536;
''', ''),
('''int S, int64_t t01, int64_t u01, int64_t stream, int query, const F1Args& f1a) {
auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
''', '''int S, int64_t t01, int64_t u01, int64_t stream, int query) {
auto kern = o95_v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
'''),
))

_src_m16_launch_t = _cuda_variant(_src_pool32_launch_t, (
(('''at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
''' + _dd_blk005 + '''}'''), ('''lc.numAttrs = 1;
}
if (query == 1) {
int v = 0;
cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
cudaGetLastError();
return e == cudaSuccess ? v : -11;
}
''' + _dd_blk041 + '''lc.numAttrs = lc.numAttrs + 1;''')),
(('''M32xFmt<FMT>::NA * 2048;
sm += (size_t)CP * NW * RT * M32xFmt<FMT>::NL * 512;
''' + _dd_blk088 + ''' max_dyn = r3_pool32_pooler_d9_cap2_a_m32x_smem_optin'''), ('''M32Fmt<FMT>::NA * 2048;
''' + _dd_blk088 + '''max_dyn = m16trace_59fcb5b72994_smem_optin''')),
(''', CP>;
const int policy = query / 100;
query %= 100''', '>'),
('''
 auto kern = r3_pool32_pooler_d9_cap2_a_m32x_gemv''', '''
auto kern = m16trace_59fcb5b72994_gemv'''),
(''', int CP>
static int r3_pool32_pooler_d9_cap2_a_m32x_launch_t''', '''>
static int m16trace_59fcb5b72994_launch_t'''),
))

_src_GP2P2_638e = ('''extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, const int* __restrict__ ls_ptr, int local_count,
int* __restrict__ meta, float* __restrict__ ss,
const float* __restrict__ gs1, const float* __restrict__ gs2, const u32* __restrict__ x, u32* __restrict__ perm_x) {
''' + _dd_blk028 + '''const int tid = threadIdx.x;
const int lane = tid & 31, wid = tid >> 5;
const int P = M * 8;
 const int local_start = *ls_ptr; 
int* pos = meta + META_POS;
int* row_tok = meta + META_POS + P;
ActInfo* info = (ActInfo*)(meta + META_INFO);
if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
if (tid == 0) s_nact = 0;
__syncthreads();
for (int i = tid; i < P; i += blockDim.x) {
 int e = (ids[i] - local_start) & 255; 
''' + _dd_blk045 + '''int c = 0, ps = 0, xr = 0, xp = 0;
if (tid < LC_MAX) {
c = s_ac[tid]; ps = (c + PASS_TOK - 1) >> PASS_SHIFT;
''' + _dd_blk024 + '''ai.sc1 = bf2f(f2bf(gs1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[ai.e])) * 256.f;
ai.pad0 = 0; ai.pad1 = 0;
info[tid] = ai;
if (n == LC_MAX && tid == LC_MAX - 1) {
''' + _dd_blk035 + ''' int e = (ids[i] - local_start) & 255;
p = s_base[s_apos[e]] + r;
row_tok[p] = i >> 3;
}
pos[i] = p;
ss[i] = 0.f;
}
}
''')

_src_META_DONE_1ef8 = _cuda_variant(_src_GP2P2_638e, (
(''' int e = (ids[i] - local_start) & 255;
''', ''' int e = (F8_LDID(ids + i)-local_start)&255;
'''),
('''c = s_ac[tid]; ps = (c + PASS_TOK - 1) >> PASS_SHIFT;
''', '''c = s_ac[tid]; ps = (c + 31) >> 5;
'''),
(''' int e = (ids[i] - local_start) & 255; 
''', ''' int e = (F8_LDID(ids + i)-local_start)&255;
'''),
(''' const int local_start = *ls_ptr; 
''', ''),
(('''const float* __restrict__ gs1, const float* __restrict__ gs2, const u32* __restrict__ x, u32* __restrict__ perm_x) {
''' + _dd_blk028 + ''''''), ('''const float* __restrict__ gs1, const float* __restrict__ gs2) {
 const int local_start=*ls_ptr;
extern __shared__ __align__(16) unsigned char f8_rk_dsm[];
int* s_rank = reinterpret_cast<int*>(f8_rk_dsm + F8_RKOFF);
''' + _dd_blk113 + '''int& s_nact = *(s_base + LC_MAX + 16);
''')),
('''extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, const int* __restrict__ ls_ptr, int local_count,
''', '''#define LC_MAX 256
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)
__device__ __forceinline__ void f8_route_kernel(const int* __restrict__ ids, int M, const int* __restrict__ ls_ptr, int local_count,
'''),
))

_src_f32_router = '''template <int T, int ET, int KSPLIT, int EPT>
__device__ __forceinline__ void f32_router(const float* __restrict__ x, const float* __restrict__ W,
const float* __restrict__ bias, float* __restrict__ part,
unsigned* __restrict__ counter, int* __restrict__ ids,
float* __restrict__ tw) {
constexpr int KS = 8192 / KSPLIT;
constexpr int NEQ = ET / EPT;
constexpr int TPE = 256 / NEQ;
constexpr int KF = KS / 4;
constexpr int KPT = KF / TPE;
static_assert(KPT * TPE == KF, "kpt");
static_assert(TPE % 32 == 0, "tpe");
constexpr int WPE = TPE / 32;
constexpr int V = T * EPT;
constexpr int VP = V <= 1 ? 1 : V <= 2 ? 2 : V <= 4 ? 4 : V <= 8 ? 8 : V <= 16 ? 16 : V <= 32 ? 32 : V <= 64 ? 64 : 128;
constexpr int NGR = 256 / ET;
constexpr int NF = VP >= 32 ? VP / 32 : 1;
constexpr int DUP = VP >= 32 ? 1 : 32 / VP;
__shared__ float s_red[8 * VP];
__shared__ float s_key[T * 256];
__shared__ float s_sc[T * 256];
__shared__ int s_last;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int eg = blockIdx.x % NGR, ks = blockIdx.x / NGR;
const int eq = tid / TPE, kt = tid % TPE;
const int e0 = eg * ET + eq * EPT;
const float* wp = W + (size_t)e0 * 8192 + ks * KS + 4 * kt;
const float* xp = x + ks * KS + 4 * kt;
float4 w[EPT][KPT];
#pragma unroll
for (int e = 0; e < EPT; ++e)
#pragma unroll
for (int j = 0; j < KPT; ++j) w[e][j] = ldg_stream_f4(wp + e * 8192 + j * 4 * TPE);
float acc[VP];
#pragma unroll
for (int i = 0; i < VP; ++i) acc[i] = 0.f;
#pragma unroll
for (int j = 0; j < KPT; ++j) {
float4 xv[T];
#pragma unroll
for (int t = 0; t < T; ++t) xv[t] = __ldg(reinterpret_cast<const float4*>(xp + t * 8192 + j * 4 * TPE));
#pragma unroll
for (int t = 0; t < T; ++t)
#pragma unroll
for (int e = 0; e < EPT; ++e) {
float a = acc[t * EPT + e];
a = fmaf(w[e][j].x, xv[t].x, a);
a = fmaf(w[e][j].y, xv[t].y, a);
a = fmaf(w[e][j].z, xv[t].z, a);
a = fmaf(w[e][j].w, xv[t].w, a);
acc[t * EPT + e] = a;
}
}
RS<VP, 16>::run(acc, lane);
if ((lane & (DUP - 1)) == 0) {
const int base = rs_base<VP>(lane);
#pragma unroll
for (int i = 0; i < NF; ++i) s_red[warp * VP + base + i] = acc[i];
}
__syncthreads();
for (int i = tid; i < NEQ * V; i += 256) {
const int q = i / V, idx = i % V;
float s = 0.f;
#pragma unroll
for (int wi = 0; wi < WPE; ++wi) s += s_red[(q * WPE + wi) * VP + idx];
const int t = idx / EPT, e = idx % EPT;
part[((size_t)ks * T + t) * 256 + eg * ET + q * EPT + e] = s;
}
__threadfence();
__syncthreads();
if (tid == 0) s_last = (atomicAdd(counter, 1u) == gridDim.x - 1);
__syncthreads();
if (!s_last) return;
__threadfence();
{
const int e = tid;
const float b = bias[e];
float pv[T][KSPLIT];
#pragma unroll
for (int t = 0; t < T; ++t)
#pragma unroll
for (int k2 = 0; k2 < KSPLIT; ++k2) pv[t][k2] = __ldcg(part + ((size_t)k2 * T + t) * 256 + e);
#pragma unroll
for (int t = 0; t < T; ++t) {
float l = 0.f;
#pragma unroll
for (int k2 = 0; k2 < KSPLIT; ++k2) l += pv[t][k2];
const float sc = sigm(l);
s_sc[t * 256 + e] = sc;
s_key[t * 256 + e] = sc + b;
}
}
if (tid == 0) *counter = 0u;
__syncthreads();
if (warp < T) top8_row(s_key + warp * 256, s_sc + warp * 256, lane, ids + warp * 8, tw + warp * 8);
}
'''

_src_smallm2_smem_optin_c26c = _cuda_variant(_src_v18s_smem_optin_6966, (
('''at[lc.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[lc.numAttrs].val.programmaticStreamSerializationAllowed = 1;
lc.attrs = at;
lc.numAttrs += 1;
''', ''),
('[2', '[1'),
('= v18s_smem_optin', '= smallm2_smem_optin'),
('o95_v18s_gemv', 'smallm2_gemv'),
('v18s_launch_t', 'smallm2_launch_t'),
('v18s_smem_optin', 'smallm2_smem_optin'),
))

_src_v18s_smem_optin_53e8 = _cuda_variant(_src_v18s_smem_optin_6966, (
('''at[lc.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[lc.numAttrs].val.programmaticStreamSerializationAllowed = 1;
lc.attrs = at;
lc.numAttrs += 1;
''', ''),
('''cudaLaunchAttribute at[2];
''', '''cudaLaunchAttribute at[1];
'''),
('''auto kern = o95_v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
''', '''auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
'''),
))

_src_v18d_native_smem_optin = _cuda_variant(_src_v18s_smem_optin_53e8, (
('= v18s_smem_optin', '= v18d_native_smem_optin'),
('(OPT & 8) ? 4 * MT : ', ''),
(', OPT', ''),
('v18s_gemv', 'v18d_native_gemv'),
(''', int OPT>
static int v18s_launch_t''', '''>
static int v18d_native_launch_t'''),
('v18s_smem_optin', 'v18d_native_smem_optin'),
))

_src_F32_KERNEL = '''#define F32_KERNEL(TT) \\
extern "C" __global__ void __launch_bounds__(256, 1) router_f32_t##TT(const float* x, const float* W, const float* bias, \\
float* part, unsigned* counter, int* ids, float* tw) { \\
f32_router<TT, F32_ET, F32_KSPLIT, F32_EPT>(x, W, bias, part, counter, ids, tw); }
F32_KERNEL(1) F32_KERNEL(2) F32_KERNEL(3) F32_KERNEL(4) F32_KERNEL(5) F32_KERNEL(6) F32_KERNEL(7) F32_KERNEL(8)
template <int MPW, int NTW>
__device__ __forceinline__ void bf16_part(const uint4* __restrict__ x, int T, const uint4* __restrict__ wf,
float* __restrict__ part) {
constexpr int WM = 4 / MPW, WN = 8 / WM;
extern __shared__ uint4 smem[];
uint4* As = smem;
uint4* Xs = smem + 8 * 4 * 128;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, q = lane & 3;
const int eg = blockIdx.x & 3, ks = blockIdx.x >> 2;
const int NT = (T + 7) >> 3;
const int TP = NT * 8;
#pragma unroll
for (int gi = 0; gi < 4; ++gi) {
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int L = tid + 256 * r;
const int cl = gi * 2 + (L >> 9);
const int mt = (L >> 7) & 3;
const int u = L & 127;
cp16(As + (cl * 4 + mt) * 128 + u, wf + ((size_t)(eg * 4 + mt) * 256 + ks * 8 + cl) * 128 + u, 16);
}
for (int L = tid; L < TP * 8; L += 256) {
const int tok = L >> 3, u = gi * 8 + (L & 7);
const bool ok = tok < T;
cp16(Xs + tok * 32 + (u ^ (tok & 7)), x + (size_t)(ok ? tok : 0) * 1024 + ks * 32 + u, ok ? 16 : 0);
}
cp_commit();
}
const int wm = warp / WN, wn = warp % WN;
float acc[MPW][NTW][4];
#pragma unroll
for (int m = 0; m < MPW; ++m)
#pragma unroll
for (int i = 0; i < NTW; ++i) acc[m][i][0] = acc[m][i][1] = acc[m][i][2] = acc[m][i][3] = 0.f;
#pragma unroll
for (int gi = 0; gi < 4; ++gi) {
if (gi == 0) cp_wait<3>();
else if (gi == 1) cp_wait<2>();
else if (gi == 2) cp_wait<1>();
else cp_wait<0>();
__syncthreads();
#pragma unroll
for (int cc = 0; cc < 2; ++cc) {
const int c = gi * 2 + cc;
uint4 b[NTW];
#pragma unroll
for (int i = 0; i < NTW; ++i) {
const int tok = (wn + WN * i) * 8 + g;
b[i] = (wn + WN * i < NT) ? Xs[tok * 32 + ((4 * c + q) ^ (tok & 7))] : make_uint4(0u, 0u, 0u, 0u);
}
uint4 a[MPW][4];
#pragma unroll
for (int m = 0; m < MPW; ++m) {
const uint4* ap = As + (c * 4 + wm * MPW + m) * 128 + lane;
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4) a[m][s4] = ap[32 * s4];
}
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
for (int m = 0; m < MPW; ++m)
#pragma unroll
for (int i = 0; i < NTW; ++i)
if (wn + WN * i < NT)
mma16816(acc[m][i], a[m][s4], (s4 & 1) ? b[i].z : b[i].x, (s4 & 1) ? b[i].w : b[i].y);
}
}
float* pp = part + (size_t)ks * T * 256;
#pragma unroll
for (int m = 0; m < MPW; ++m)
#pragma unroll
for (int i = 0; i < NTW; ++i) {
const int nt = wn + WN * i;
if (nt < NT) {
const int e = eg * 64 + (wm * MPW + m) * 16 + g;
const int t0 = nt * 8 + 2 * q;
if (t0 < T) {
pp[(size_t)t0 * 256 + e] = acc[m][i][0];
pp[(size_t)t0 * 256 + e + 8] = acc[m][i][2];
}
if (t0 + 1 < T) {
pp[(size_t)(t0 + 1) * 256 + e] = acc[m][i][1];
pp[(size_t)(t0 + 1) * 256 + e + 8] = acc[m][i][3];
}
}
}
}
'''

_src_qkv5_launch_t = _cuda_variant(_src_v18d_native_smem_optin, (
('= v18d_native_smem_optin', '= qs_literal_owner5_decode5_smem_optin'),
('1) sm = (size_t)(NW + WR) * RT * ', '''5) sm = (size_t)NW * RT * TV * 128;
else if (RED == 6) sm = (size_t)(1 + WK) * WR * RT * TV * 128;
else if (RED == 1) sm = (size_t)(NW + WR) * RT * '''),
('v18d_native_gemv', 'qs_literal_owner5_decode5_gemv'),
('v18d_native_launch_t', 'qs_literal_owner5_decode5_launch_t'),
(('''static int v18d_native_smem_optin() {
''' + _dd_blk011 + '''}
'''), ''),
))

_src_GP2P2_5d62 = ('''extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
 const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
const int t = blockIdx.x / 2;
const int col_slice = blockIdx.x % 2;
const int tid = threadIdx.x;
const int col = (col_slice * 256 + tid) * 8;
  const int* pos = meta + META_POS;
float wv[8];
{
const uint4* wp = (const uint4*)(nw + col);
const uint4 a = pdl_load_u4(wp), b = make_uint4(0,0,0,0);
const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
for (int i = 0; i < 4; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
''' + _dd_blk050 + '''pdl_wait();
 // Every tensor produced by fused_kernel is first read after the PDL wait.
uint4 py[8][2];
unsigned int live = 0;
const uint4 p0 = pdl_load_u4((const uint4*)(pos + t * 8));
const uint4 p1 = pdl_load_u4((const uint4*)(pos + t * 8 + 4));
const int rows[8] = {(int)p0.x,(int)p0.y,(int)p0.z,(int)p0.w,
(int)p1.x,(int)p1.y,(int)p1.z,(int)p1.w};
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int row = rows[s];
uint4 a = make_uint4(0,0,0,0), b = a;
if (row >= 0) {
live |= 1u << s;
const uint4* yp = (const uint4*)(y + (long long)row * 4096 + col);
a = pdl_load_u4(yp);
}
py[s][0] = a; py[s][1] = b;
}
__shared__ float partial_inv[8];
const int nslot = tid >> 5, nlane = tid & 31;
const int nrow = pdl_load_i(pos + t * 8 + nslot);
float nsum = 0.f;
if (nrow >= 0) {
const float* np = ss + (long long)nrow * 256 + nlane;
#pragma unroll
for (int ni = 0; ni < 8; ++ni) nsum += pdl_load_f(np + ni * 32);
#pragma unroll
for (int nd = 16; nd; nd >>= 1) nsum += __shfl_xor_sync(0xffffffffu, nsum, nd);
}
if (nlane == 0) partial_inv[nslot] = rsqrtf(__fadd_rn(__fmul_rn(nsum, 1.f / 4096.f), 1e-8f));
__syncthreads();
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int s = 0; s < 8; ++s) {
if ((live >> s) & 1u) {
const float inv = partial_inv[s], sw = slot_w[s];
const uint4 a = py[s][0], b = py[s][1];
const u32 yr[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
}
}
}
uint4 o[2];
u32* op = (u32*)o;
#pragma unroll
for (int i = 0; i < 4; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
uint4* dst = (uint4*)(out + (long long)t * 4096 + col);
dst[0] = o[0];
}
''')

_src_L8WS_b9f5 = _cuda_variant(_src_GP2P2_638e, (
(''' int e = (ids[i] - local_start) & 255;
''', ''' int e = (ids[i]-local_start)&255;
'''),
('''c = s_ac[tid]; ps = (c + PASS_TOK - 1) >> PASS_SHIFT;
''', '''c = s_ac[tid]; ps = (c + 31) >> 5;
'''),
(''' int e = (ids[i] - local_start) & 255; 
''', ''' int e = (ids[i]-local_start)&255;
'''),
(''' const int local_start = *ls_ptr; 
''', ''),
('''if (blockIdx.x != 0) {
const int stride = (gridDim.x - 1) * blockDim.x;
int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
const int k = i & 31;
int old = (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2);
for (; i < M * 2048; i += stride, old += stride) perm_x[i] = x[old];
return;
}
''', ''),
('''const float* __restrict__ gs1, const float* __restrict__ gs2, const u32* __restrict__ x, u32* __restrict__ perm_x) {
''', '''const float* __restrict__ gs1, const float* __restrict__ gs2) {
 const int local_start=*ls_ptr;
'''),
))

_src_sum_copies = ('''template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
const bool act, float (&y)[8], float& lsum) {
if (OKC_SC1 && p.nc == 1) {
if (act) {
float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
lsum += lc;
''' + _dd_blk123 + '''return;
}
if (OKC_SC8 && p.nc == 8) {
if (act) {
float4 xa[8], xb[8];
float lc[8];
#pragma unroll
for (int c = 0; c < 8; ++c) {
const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
}
#pragma unroll
for (int c = 0; c < 8; ++c) {
y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
lsum += lc[c];
float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
}
}
return;
}
#pragma unroll 1
for (int c0 = 0; c0 < p.nc; c0 += 4) {
float4 xa[4], xb[4];
float lc[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int c = c0 + u;
xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
lc[u] = 0.f;
if (act && c < p.nc) {
const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
}
}
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int c = c0 + u;
if (act && c < p.nc) {
y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
lsum += lc[u];
float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
}
}
}
}
''')

_src_one_pass = '''template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
const char* bin, const int* row_tok, int tid, int tp, int ks,
char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
int* qctr, int* qslot, int tri, int p2f, int& used) {
const int tg0 = PASS_TOK * p;
const int p2r = (KS == 1) ? (p2f & 2) : 0;
int* const qc1 = ((p2f & 8) != 0 && p2r == 0) ? nullptr : qctr;
int* const qcr = ((p2f & 8) != 0) ? nullptr : qctr;
const int ptok = min(PASS_TOK, cnt - tg0);
constexpr int NTCAP = NTMAX_ == 4 && KS == 1 ? 8 : ((KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_);
int t0 = 0;
while (t0 < ptok) {
const int tg = tg0 + t0;
int nt = (ptok - t0 + 7) >> 3;
nt = min(nt, NTCAP);
if (!USE_NT3 && nt == 3) nt = 4;
if (nt == 1) {
used = run_pass<MODE, KS, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
(t0 + 8 * nt >= ptok) ? qc1 : nullptr, qslot, tri | p2r | (p2f & 4));
''' + ''.join(
  '} else if (nt == %d) {\nif constexpr (%s)\nrun_pass<MODE, KS, %d>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,\n(t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);\n' % (n, 'NTCAP >= 3 && USE_NT3' if n == 3 else 'NTCAP >= %d' % (3 if n == 4 else n), n)
  for n in range(2, 8)) + '''} else {
if constexpr (NTCAP >= 8)
run_pass<MODE, KS, 8>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
(t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);
}
t0 += 8 * nt;
}
}
'''

_src_cta_pass_rs = ('''// fused_kernel, including the accumulator lifetime. Keep the same epilogues.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
const uint4* __restrict__ wp, const uint4* __restrict__ sp,
const char* __restrict__ bsrc0, bool bl0, int bd0,
const char* __restrict__ bsrc1, bool bl1, int bd1,
char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
static_assert(NT == 2 || NT == 3 || NT == 4 || NT == 5 || NT == 6 || NT == 7 || NT == 8, "RS WGMMA NT2/3/4/5/6/7/8");
const int g = lane >> 2, t = lane & 3;
float acc[NT][4];
#pragma unroll
for (int j = 0; j < NT; ++j)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0, bsrc1, bl1, (u32)bd1,
(u32)__cvta_generic_to_shared(sm), qctr,
(u32)__cvta_generic_to_shared(qslot));
cp_wait<0>();
__syncthreads();
''' + _dd_blk056 + '''inter[(long long)(base + ti) * 4096 + gperm_col(8 * tau + g)] = (u16)f2bf(silu_mul(gt, up));
}
}
''' + _dd_blk004 + '''''')

_src_cta_pass_rs_0802 = _cuda_variant(_src_cta_pass_rs, (
('''
y[r] = (u16)yb0;
y[r + 8] = (u16)yb1;
if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p''', '''
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p)'''),
(''');
if (ti < cnt) {
''', ''');
if (ti < cnt) {
          '''),
('gperm_col(8 * tau + g)', '8 * tau + g'),
(', bsrc1, bl1, (u32)bd1', ''),
('== 2 || NT == 3 || NT == 4 || NT == 5 || NT == 6 || NT == 7 || NT == 8, "RS WGMMA NT2/3/4/5/6/7/8', '>= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4'),
('''const char* __restrict__ bsrc1, bool bl1, int bd1,
char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
float''', '''char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
float'''),
('//', '''#endif
//'''),
))

_src_do_item_6422 = ('''template <int MODE>
__device__ __forceinline__ int do_item(
int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bperm, const char* __restrict__ bcanon,
''' + _dd_blk095 + '''char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri, int p2f, int& used) {
constexpr int NTILES = MODE == 1 ? 512 : 256;
const int TPI = 8 / KS;
const int ipe = NTILES / TPI;
const int tp = warp / KS, ks = warp % KS;
const int ps = item / ipe;
const int gi = item % ipe;
const int a = g_p2a[ps];
const int p = ps - s_info[a].cp;
const int p2 = p2f | (((p2f & 8) != 0 && KS == 1 && gi + 1 < ipe && min(PASS_TOK, s_info[a].cnt - PASS_TOK * p) <= 8)
? 2 : 0);
const int tau = gi * TPI + ((p2 & 2) ? 2 * tp : tp);
 const int e = local_start + s_info[a].e;
const int cnt = s_info[a].cnt, base = s_info[a].base;
const char* bin = (MODE == 1 && min(PASS_TOK, cnt - PASS_TOK * p) <= 8) ? bcanon : bperm;
const unsigned long long tile = (unsigned long long)e * NTILES + tau;
const uint4* wp = Wr + tile * (64 * 32) + lane;
const uint4* sp = Sr + tile * (8 * 32) + lane;
const uint4* wpo = Wo + tile * (64 * 32) + lane;
const uint4* spo = So + tile * (8 * 32) + lane;
const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
''' + _dd_blk121 + '''one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, p2, used);
else if (KS == 2)
one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, p2, used);
else
one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, p2, used);
#else
one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, p2, used);
#endif
return a;
}
''')

_src_fin_nc1 = ('''template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
const int dry) {
const int tid = threadIdx.x;
constexpr int PASSES = L * 16 / (NT / 8);
constexpr int GP = PASSES >= 2 ? 2 : 1;
const int part = tid & 7;
#pragma unroll 1
for (int p0 = 0; p0 < PASSES; p0 += GP) {
float4 xa[GP], xb[GP];
float lc[GP];
uint4 graw[GP];
#pragma unroll
for (int u = 0; u < GP; ++u) {
const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
const int j = rr >> 4, hh = rr & 15;
const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
}
#pragma unroll
for (int u = 0; u < GP; ++u) {
const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
const int j = rr >> 4, hh = rr & 15;
float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
if (!dry) {
''' + _dd_blk123 + '''const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
ss = oct_sum(ss);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
''' + _dd_blk058 + '''if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}
}
}
''')

_src_do_item = ('''template <int MODE>
__device__ __forceinline__ int do_item(
int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bin,
''' + _dd_blk095 + '''    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
const int TPI = C2_NWARPS / KS;
const int ipe = NTILES / TPI;
const int tp = warp / KS, ks = warp % KS;
const int ps = item / ipe;
const int gi = item % ipe;
int lo = 0, hi = n_act - 1;
while (lo < hi) {
const int mid = (lo + hi + 1) >> 1;
if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
}
const int a = lo;
const int p = ps - s_info[a].cp;
const int tau = gi * TPI + tp;
 const int e = local_start + s_info[a].e;
const int cnt = s_info[a].cnt, base = s_info[a].base;
const unsigned long long tile = (unsigned long long)e * NTILES + tau;
const uint4* wp = Wr + tile * (64 * 32) + lane;
const uint4* sp = Sr + tile * (8 * 32) + (lane >> 2);
const uint4* wpo = Wo + tile * (64 * 32) + lane;
const uint4* spo = So + tile * (8 * 32) + lane;
const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
#if NTMAX_ == 1
  if(KS==1)c2_tma_begin<MODE>(smem_all,wpo);
#endif
''' + _dd_blk121 + '''one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
else if (KS == 2)
one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
else
one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#else
one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#endif
return a;
}
''')

_src_ids = ('''// warp t: top8_row of token t, ids also to shared memory; route_kernel\'s body then reads ids (and the BF16 global scales,
__device__ __noinline__ void f8_route_cta1(const F8Args fa) {
extern __shared__ __align__(16) unsigned char f8_dsm[];
int* s_ids = reinterpret_cast<int*>(f8_dsm);
float* s_gs = reinterpret_cast<float*>(f8_dsm + 256);
float* s_key = reinterpret_cast<float*>(f8_dsm + 512);
float* s_sc = s_key + 2048;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
unsigned long long* fa_ts = fa.ts;
if (tid == 0) F8_STAMP(F8_POOL_CTAS, 0);
const float bias_e = fa.bias[tid & 255];
if (tid < 64) s_gs[tid] = (tid < 32 ? fa.gs1 : fa.gs2)[tid & 31];
asm volatile("griddepcontrol.wait;" ::: "memory");
if (tid == 0) F8_STAMP(F8_POOL_CTAS, 1);
if (tid == 0) f8_spin(fa.cnt, F8_POOL_CTAS);
__syncthreads();
if (tid == 0) F8_STAMP(F8_POOL_CTAS, 2);
{
float v[2][2][8];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int i = tid + 1024 * h, t = i >> 8, e = i & 255;
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2)
#pragma unroll
for (int wi = 0; wi < 8; ++wi) v[h][k2][wi] = __ldcg(fa.part + ((size_t)(k2 * 8 + wi) * 8 + t) * 256 + e);
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int i = tid + 1024 * h;
float pv[2];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2) {
float s = 0.f;
#pragma unroll
for (int wi = 0; wi < 8; ++wi) s += v[h][k2][wi];
''' + _dd_blk118 + '''s_sc[i] = sc;
s_key[i] = sc + bias_e;
}
}
__syncthreads();
if (warp < 8) { // top8_row\'s body (ROUTER_SRC), keeping the picks for route_kernel
u32 k[8];
#pragma unroll
for (int i = 0; i < 8; ++i) k[i] = ord_key(s_key[warp * 256 + lane + 32 * i]);
const int mine = top8_keys(k, lane);
write_top8(mine, (lane < 8) ? s_sc[warp * 256 + mine] : 0.f, lane, fa.ids + (size_t)warp * 8, fa.tw + (size_t)warp * 8);
if (lane < 8) s_ids[warp * 8 + lane] = mine;
}
__syncthreads();
if (tid == 0) F8_STAMP(F8_POOL_CTAS, 3);
if (tid == 0 && fa.rflag) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(fa.rflag), "r"(1u) : "memory");
__syncthreads();
if (tid == 0) fa.cnt[0] = 0u;
if (tid == 0) F8_STAMP(F8_POOL_CTAS, 5);
}
''')

_src_launch = '''template <int NT, int STAGES, int S, bool COMP, bool DEF = false>
static void launch(torch::Tensor x, torch::Tensor wpack, torch::Tensor out, int n_tiles, int kc,
const void* side = nullptr, const void* soff = nullptr) {
const int m = x.size(0), K = x.size(1), n = out.size(1);
CUtensorMap map;
cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)m};
cuuint64_t gstr[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64, (cuuint32_t)NT};
cuuint32_t es[2] = {1, 1};
CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
constexpr int tps = (NT + S - 1) / S;
constexpr int rb = (S > 1) ? (S - 1) * tps * 64 * 4 : 0;
constexpr int wst = COMP ? okg::W_COMP : okg::W_RAW;
constexpr int stg = (NT * 128 + wst + okg::X_ALIGN - 1) / okg::X_ALIGN * okg::X_ALIGN;
constexpr int smem = STAGES * stg + rb + 2 * STAGES * 8 + (DEF ? 3 * NT * okg::PP * 4 : 0) + 1024 + 64;
auto kernel = okg::proj_kernel<NT, STAGES, S, COMP, DEF>;
static bool attr = false;
 if (!attr) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(n_tiles, S, 1);
cfg.blockDim = dim3(384, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = S; at[0].val.clusterDim.z = 1;
unsigned int nat = (S > 1) ? 1 : 0;
 at[nat].id = cudaLaunchAttributeProgrammaticStreamSerialization; // LPP unpool32_pdl
at[nat].val.programmaticStreamSerializationAllowed = 1;
++nat;
cfg.attrs = at; cfg.numAttrs = nat;
cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, map, (const char*)wpack.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, n, kc,
(const uint2*)side, (const int*)soff, (const __nv_bfloat16*)x.data_ptr());
 TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}
'''

_src_f8_route_cta = ('''// Route CTA r = blockIdx.x - 128: f32_router\'s last-CTA arithmetic for tokens 2r, 2r+1; CTA 3 then route_kernel.
__device__ __noinline__ void f8_route_cta(const F8Args fa) {
extern __shared__ __align__(16) unsigned char f8_dsm[];
float* s_key = reinterpret_cast<float*>(f8_dsm);
float* s_sc = s_key + 512;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int r = (int)blockIdx.x - F8_POOL_CTAS;
if (r == F8_RCTAS - 1 && tid < 64) { fa.meta[tid] = 0; fa.ss[tid] = 0.f; }
unsigned long long* fa_ts = fa.ts;
if (tid == 0) F8_STAMP(F8_POOL_CTAS + r, 0);
const float bias_e = fa.bias[tid & 255];
asm volatile("griddepcontrol.wait;" ::: "memory");
if (tid == 0) F8_STAMP(F8_POOL_CTAS + r, 1);
if (tid == 0) f8_spin(fa.cnt, F8_POOL_CTAS);
__syncthreads();
if (tid == 0) F8_STAMP(F8_POOL_CTAS + r, 2);
if (tid < 512) {
const int tl = tid >> 8, e = tid & 255, t = 2 * r + tl;
float v[2][8];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2)
#pragma unroll
for (int wi = 0; wi < 8; ++wi) v[k2][wi] = __ldcg(fa.part + ((size_t)(k2 * 8 + wi) * 8 + t) * 256 + e);
float pv[2];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2) {
float s = 0.f;
#pragma unroll
for (int wi = 0; wi < 8; ++wi) s += v[k2][wi];
''' + _dd_blk118 + '''s_sc[tl * 256 + e] = sc;
s_key[tl * 256 + e] = sc + bias_e;
}
__syncthreads();
if (warp < 2) top8_row(s_key + warp * 256, s_sc + warp * 256, lane, fa.ids + (size_t)(2 * r + warp) * 8,
fa.tw + (size_t)(2 * r + warp) * 8);
__syncthreads();
if (tid == 0) f8_red_rel(fa.cnt + 1);
if (tid == 0) F8_STAMP(F8_POOL_CTAS + r, 3);
if (r != F8_RCTAS - 1) return;
if (tid == 0) f8_spin(fa.cnt + 1, F8_RCTAS);
if (tid == 0 && fa.rflag) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(fa.rflag), "r"(1u) : "memory");
__syncthreads();
if (tid == 0) F8_STAMP(F8_POOL_CTAS + r, 4);
__syncthreads();
if (tid == 0) { fa.cnt[0] = 0u; fa.cnt[1] = 0u; }
if (tid == 0) F8_STAMP(F8_POOL_CTAS + r, 5);
}
''')

_src_vjr_build_d680 = '''#ifndef OKC_LAZYMAX
#define OKC_LAZYMAX 1
#endif
#ifndef OKC_QROLL
#define OKC_QROLL 0
#endif
#ifndef OKC_CLR4
#define OKC_CLR4 1
#endif
#ifndef OKC_SENSE
#define OKC_SENSE 0
#endif
#ifndef OKC_WSPLIT
#define OKC_WSPLIT 500
#endif
#ifndef OKC_F2
#define OKC_F2 0
#endif
#ifndef OKC_S2
#define OKC_S2 0
#endif
#ifndef OKC_PTR
#define OKC_PTR 0
#endif
#ifndef OKC_PTRD
#define OKC_PTRD 2
#endif
#ifndef OKC_XP_NOTR
#define OKC_XP_NOTR 0
#endif
#ifndef OKC_XP_NOFENCE
#define OKC_XP_NOFENCE 0
#endif
#ifndef OKC_XP_NOEXP
#define OKC_XP_NOEXP 0
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
#endif
#ifndef OKC_SMDBG
#define OKC_SMDBG 0
#endif
#ifndef OKC_CLDBG
#define OKC_CLDBG 0
#endif
#ifndef OKC_PROFDEP
#define OKC_PROFDEP 0
#endif
#ifndef OKC_SPINDBG
#define OKC_SPINDBG 0
#endif
template <int L, bool F>
struct Cfg {
static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);
static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;
static constexpr int NTX = NT + NP;
static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);
static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
"producer threads must cover a tile in whole passes");
};
'''

_src_route_kernel = '''// Route CTA r = blockIdx.x - 256: route_rows for tokens 2r, 2r+1; CTA 7 then route_kernel (M 16, local_count 32).
__device__ __noinline__ void f16_route_cta(const F16Args fa) {
extern __shared__ __align__(16) unsigned char f16_dsm[];
float* s_key = reinterpret_cast<float*>(f16_dsm);
float* s_sc = s_key + 512;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int r = (int)blockIdx.x - F16_RBASE;
unsigned long long* fa_ts = fa.ts;
if (tid == 0) F16_STAMP(F16_POOL_CTAS + r, 0);
const float bias_e = fa.bias[tid];
asm volatile("griddepcontrol.wait;" ::: "memory");
if (tid == 0) F16_STAMP(F16_POOL_CTAS + r, 1);
if (tid == 0) f16_spin(fa.cnt, F16_POOL_CTAS);
__syncthreads();
if (tid == 0) F16_STAMP(F16_POOL_CTAS + r, 2);
{
const int e = tid;
float v[2][32];
#pragma unroll
for (int tl = 0; tl < 2; ++tl)
#pragma unroll
for (int k = 0; k < 32; ++k) v[tl][k] = __ldcg(fa.part + ((size_t)k * 16 + 2 * r + tl) * 256 + e);
#pragma unroll
for (int tl = 0; tl < 2; ++tl) {
float l = 0.f;
#pragma unroll
for (int k = 0; k < 32; ++k) l += v[tl][k];
const float sc = sigm(l);
s_sc[tl * 256 + e] = sc;
s_key[tl * 256 + e] = sc + bias_e;
}
}
__syncthreads();
if (warp < 2) top8_row(s_key + warp * 256, s_sc + warp * 256, lane, fa.ids + (size_t)(2 * r + warp) * 8,
fa.tw + (size_t)(2 * r + warp) * 8);
#if F16_LIGHT
__syncthreads();
if (tid == 0) f16_red_rel(fa.cnt + 1);
#else
__threadfence();
__syncthreads();
if (tid == 0) atomicAdd(fa.cnt + 1, 1u);
#endif
if (tid == 0) F16_STAMP(F16_POOL_CTAS + r, 3);
if (r != F16_RCTAS - 1) return;
if (tid == 0) f16_spin(fa.cnt + 1, F16_RCTAS);
__syncthreads();
if (tid == 0) F16_STAMP(F16_POOL_CTAS + r, 4);
f16_route_kernel(fa.ids, 16, fa.ls, 32, fa.meta, fa.ss, fa.gs1, fa.gs2);
__syncthreads();
if (tid == 0) { fa.cnt[0] = 0u; fa.cnt[1] = 0u; }
if (tid == 0) F16_STAMP(F16_POOL_CTAS + r, 5);
}
'''

_src_cluster_multi = '''template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
const int row0, const int bp, float* RB, float* RL) {
constexpr int NT = Cfg<L, false>::NT;
const int tid = threadIdx.x;
bool fin = true;
const int clu = fdiv_i(blockIdx.x, CS);
const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
for (int e = tid; e < RPC * 16; e += NT) {
const int row = row0 + (e >> 4);
float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
red_v4(acc, a.x, a.y, a.z, a.w);
}
for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
__threadfence();
    __syncthreads();
if (tid == 0) {
const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
S.flag = (old == p.ncl - 1);
}
    __syncthreads();
fin = S.flag;
if (fin) {
__threadfence();
for (int e = tid; e < RPC * 16; e += NT) {
const int row = row0 + (e >> 4);
constexpr int NCM = 4;
float4 v[NCM];
#pragma unroll
for (int c = 0; c < NCM; ++c)
if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < NCM; ++c) {
if (c < p.nc) {
a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
*reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
}
for (int e = tid; e < RPC; e += NT) {
float a = 0.f;
for (int c = 0; c < p.nc; ++c) {
float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
a += __ldcg(lw);
*lw = 0.f;
}
RL[e] = a;
}
if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
}
return fin;
}
'''

_src_launch2 = _cuda_variant(_src_launch, (
(''',
(const uint2*)side, (const int*)soff, (const __nv_bfloat16*)x.data_ptr()''', ''),
('''unsigned int nat = (S > 1) ? 1 : 0;
 at[nat].id = cudaLaunchAttributeProgrammaticStreamSerialization; // LPP unpool32_pdl
at[nat].val.programmaticStreamSerializationAllowed = 1;
++nat;
cfg.attrs = at; cfg.numAttrs = nat''', 'cfg.attrs = at; cfg.numAttrs = (S > 1) ? 1 : 0'),
('t[2', 't[1'),
('384', '640'),
('''wst = COMP ? okg::W_COMP : okg::W_RAW;
constexpr int stg = (NT * 128 + wst + okg::X_ALIGN - 1) / okg::X_ALIGN * okg::X_ALIGN;
constexpr int smem = STAGES * stg + rb + 2 * STAGES * 8 + (DEF ? 3 * NT * okg::PP * 4 : 0) + 1024 + 64;
auto kernel = okg::proj_kernel<NT, STAGES, S, COMP, DEF''', '''stg = (NT * 128 + okg::W_COMP + okg::X_ALIGN - 1) / okg::X_ALIGN * okg::X_ALIGN;
constexpr int smem = STAGES * stg + okg::ND * 8192 + rb + (2 * STAGES + 2 * okg::ND) * 8 + 1024 + 64;
auto kernel = okg::proj_kernel2<NT, STAGES, S'''),
(''',
const void* side = nullptr, const void* soff = nullptr''', ''),
(''', bool COMP, bool DEF = false>
static void launch''', '''>
static void launch2'''),
))

_src_k3q_ldp4 = (_cuda_k3q_ldp4 + ('''
template <int C, int NT>
__device__ __forceinline__ void k3q_body(const u16* __restrict__ p, const u16* __restrict__ w, u16* __restrict__ x) {
constexpr int E = HE / C, Q = E / (NT * 8), W = NT / 32;
static_assert(Q * NT * 8 == E, "slice");
__shared__ Red<C, NT> red;
const u32 rank = C == 1 ? 0u : cl_rank();
red_init(red);
const int row = blockIdx.x / C;
const u64 rb = (u64)row * HE;
const int t = threadIdx.x;
uint4 pv[Q], wv[Q];
''' + _dd_blk055 + '''wv[q] = ld_w4(w + e);
}
if ((u64)w == 0x8000000000000000ull) asm volatile("trap;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
''' + _dd_blk055 + '''pv[q] = k3q_ldp4(p + rb + e);
}
float ss = 0.f;
#pragma unroll
for (int q = 0; q < Q; ++q) {
const u32 c[4] = {pv[q].x, pv[q].y, pv[q].z, pv[q].w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float x0 = bflo(c[j]), x1 = bfhi(c[j]);
ss = fmaf(x0, x0, ss);
ss = fmaf(x1, x1, ss);
}
}
const float tot = rsum<C, NT, true>(ss, red, 0, rank);
const float r = rsqrtf(tot * (1.0f / HE) + 1e-5f);
''' + _dd_blk055 + '''const u32 c[4] = {pv[q].x, pv[q].y, pv[q].z, pv[q].w};
const u32 g[4] = {wv[q].x, wv[q].y, wv[q].z, wv[q].w};
u32 o[4];
#pragma unroll
for (int j = 0; j < 4; ++j) o[j] = f2bf2(bflo(c[j]) * r * bflo(g[j]), bfhi(c[j]) * r * bfhi(g[j]));
st4u(x + rb + e, o[0], o[1], o[2], o[3]);
}
}
'''))

_src_smallm2_router_scalar = '''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
template<int M, int NT, int ST>
__global__ void smallm2_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
float* __restrict__ y, int m) {
constexpr int K=8192;
int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
float acc[M][4]={};
float4 ww[ST];
uint2 xx[ST][M];
auto ld=[&](int slot,int i) {
ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
#pragma unroll
for(int t=0;t<M;t++) {
if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
}
};
#pragma unroll
for(int s=0;s<ST;s++) ld(s,tid+s*NT);
#pragma unroll 1
for(int base=tid;base<K/4;base+=ST*NT) {
#pragma unroll
for(int s=0;s<ST;s++) {
float4 v=ww[s];
uint2 a[M];
#pragma unroll
for(int t=0;t<M;t++) a[t]=xx[s][t];
if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
#pragma unroll
for(int t=0;t<M;t++) if(t<m) {
__nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
__nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
}
}
}
__shared__ float sums[M][NT/32];
#pragma unroll
for(int t=0;t<M;t++) if(t<m) {
float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
#pragma unroll
for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
if(lane==0) sums[t][warp]=v;
}
__syncthreads();
if(warp==0) {
#pragma unroll
for(int t=0;t<M;t++) if(t<m) {
float v=lane<NT/32?sums[t][lane]:0.f;
#pragma unroll
for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
if(lane==0) y[t*256+row]=v;
}
}
}
'''

_src_v18s_router_scalar = _cuda_variant(_src_smallm2_router_scalar, (
('''__global__ void smallm2_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
''', '''__global__ void v18s_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
'''),
))

_src_f1_route_cta = ('''__device__ __noinline__ void f1_route_cta(const F1Args f1a) {
extern __shared__ __align__(16) unsigned char f1_dsm[];
float* s_key = reinterpret_cast<float*>(f1_dsm);
float* s_sc = s_key + 256;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
if (tid == 0) F1_STAMP(F1_POOL_CTAS, 0);
const float bias_e = f1a.bias[tid & 255];
asm volatile("griddepcontrol.wait;" ::: "memory");
if (tid == 0) {
F1_STAMP(F1_POOL_CTAS, 1);
const unsigned expd = f1_ld_rlx(f1a.rflag + 2);
f1_spin(f1a.rflag + 1, expd);
asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(f1a.rflag), "r"(0u) : "memory");
asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(f1a.rflag + 2), "r"(expd + f1a.ncons) : "memory");
asm volatile("fence.acq_rel.gpu;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
f1_spin(f1a.cnt, F1_POOL_CTAS);
F1_STAMP(F1_POOL_CTAS, 2);
}
__syncthreads();
if (tid < 256) {
const int e = tid;
float v[2][8];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2)
#pragma unroll
for (int wi = 0; wi < 8; ++wi) v[k2][wi] = __ldcg(f1a.part + (size_t)(k2 * 8 + wi) * 256 + e);
float pv[2];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2) {
float s = 0.f;
#pragma unroll
for (int wi = 0; wi < 8; ++wi) s += v[k2][wi];
''' + _dd_blk118 + '''s_sc[e] = sc;
s_key[e] = sc + bias_e;
}
__syncthreads();
if (warp == 0) top8_row(s_key, s_sc, lane, f1a.ids, f1a.tw);
__syncthreads();
if (tid == 0) {
asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(f1a.rflag), "r"(1u) : "memory");
f1a.cnt[0] = 0u;
F1_STAMP(F1_POOL_CTAS, 3);
}
}
''')

_src_qb_launch_t = '''template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
constexpr int KT=(PIPE&32)?2:1;
constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*16:0);
auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
static bool ready=false;
if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
 return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
'''

def _source_rs_dispatch():
  s = '\ntemplate <int MODE, int NT>\n__device__ __forceinline__ void rs_loop(float* acc, const uint4* wp, const uint4* sp,\n    const char* bs, bool bl, u32 bd, const char* bs1, bool bl1, u32 bd1,\n    u32 sm, int* qc, u32 qs) {\n'
  test = ' || '.join(f'NT == {n}' for n in range(2, 9))
  s += f'  static_assert({test}, "RS WGMMA NT2/3/4/5/6/7/8");\n'
  for mode in (1, 2):
    s += '  if constexpr (MODE == 1) {\n' if mode == 1 else '  } else {\n'
    for n in range(2, 9):
      branch = 'else ' if n == 8 else ('' if n == 2 else 'else ') + f'if constexpr (NT == {n}) '
      extra = ', bs1, bl1, bd1' if n >= 5 else ''
      s += f'    {branch}rs_loop_{mode}_{n}(acc, wp, sp, bs, bl, bd, sm, qc, qs{extra});\n'
  return s + '  }\n}\n'

_src_rs_loop = _source_rs_dispatch()

_src_LIVE_ST1_SOURCE_c72d = ('''extern "C" __global__ __launch_bounds__(256) void st_combine(
 const u16* Y,const float* ss,const int* ids,const int* ls_ptr,int lc,const float* tw,const u16* nw,u16* out,int M) {
__shared__ int row[8];
__shared__ float inv[8],sw[8];
const int ls=*ls_ptr;
const int tok=blockIdx.x/16,tid=threadIdx.x,P=M*8;
const int pfcol=(blockIdx.x%16)*256+tid;
asm volatile("prefetch.global.L2 [%0];" :: "l"(nw+pfcol) : "memory");
stp_wait();
const int slot=tid>>5,lane=tid&31;
const int rr=(unsigned)((ids[slot]-ls)&255)<(unsigned)lc?slot:-1;
float z=0.f;
if(rr>=0) {
#pragma unroll
for(int k=0;k<8;++k)z=__fadd_rn(z,ss[(u64)rr*256+lane+k*32]);
''' + _dd_blk133 + '''row[slot]=rr;sw[slot]=tw[tok*8+slot];
inv[slot]=rr>=0?rsqrtf(__fadd_rn(__fmul_rn(z,1.f/4096.f),1e-8f)):0.f;
}
__syncthreads();
#pragma unroll 1
for(int i=0;i<1;++i) {
const int col=tid+(blockIdx.x%16)*256;
const float w=st_bf2f(nw[col]);
float result=0.f;
if(false) {
#pragma unroll
for(int s=0;s<8;++s) if(row[s]>=0) {
const float f=__fmul_rn(st_bf2f(Y[(u64)row[s]*4096+col]),w);
result=__fmaf_rn(__fmul_rn(f,inv[s]),sw[s],result);
}
} else {
#pragma unroll
for(int k=0;k<4;++k) {
float v0=0.f,v1=0.f;
if(row[k]>=0) v0=__fmul_rn(__fmul_rn(__fmul_rn(st_bf2f(Y[(u64)row[k]*4096+col]),w),inv[k]),sw[k]);
if(row[k+4]>=0) v1=__fmul_rn(__fmul_rn(__fmul_rn(st_bf2f(Y[(u64)row[k+4]*4096+col]),w),inv[k+4]),sw[k+4]);
const float pair=__fadd_rn(v0,v1);
result=k==0?pair:__fadd_rn(result,pair);
}
}
out[(u64)tok*4096+col]=(u16)st_f2bf(result);
}
}
''')

_src_o32_launch_t = '''template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int r3_o32_o_direct_a_ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=r3_o32_o_direct_a_ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=r3_o32_o_direct_a_ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=r3_o32_o_direct_a_ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  cudaLaunchConfig_t lpp_lc={};cudaLaunchAttribute lpp_at[1];
  lpp_lc.gridDim=dim3(8192/R,(m+T-1)/T);lpp_lc.blockDim=dim3(128*TW+((PIPE&2)?128:0));
  lpp_lc.dynamicSmemBytes=SMEM;lpp_lc.stream=(cudaStream_t)stream;
  lpp_at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  lpp_at[0].val.programmaticStreamSerializationAllowed=1;
  lpp_lc.attrs=lpp_at;lpp_lc.numAttrs=1;
  const uint8_t* lpp_w=(const uint8_t*)w;__nv_bfloat16* lpp_o=(__nv_bfloat16*)out;int lpp_m=m;
  void* lpp_args[]={(void*)&tw,(void*)&tx,(void*)&lpp_w,(void*)&lpp_o,(void*)&lpp_m};
  cudaError_t lpp_e=cudaLaunchKernelExC(&lpp_lc,(const void*)fn,lpp_args);
  if(lpp_e!=cudaSuccess) {cudaGetLastError();return int(lpp_e);}
  return int(cudaGetLastError());
}
'''

_src_f8_router_e = '''__device__ __forceinline__ void f8_router_e(unsigned char* sr, float* __restrict__ part, int warp, int lane, int tid, int c) {
const float4* Ws = reinterpret_cast<const float4*>(sr + F8_EW) + lane * 128;
const float4* Xs = reinterpret_cast<const float4*>(sr + F8_EX);
float P[8], S[8];
#pragma unroll
for (int b3 = 0; b3 < 2; ++b3) {
float c0[8], q[8];
#pragma unroll
for (int b4 = 0; b4 < 2; ++b4) {
const int L = warp + 8 * b3 + 16 * b4;
float a[8];
#pragma unroll
for (int t = 0; t < 8; ++t) a[t] = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int kk = j * 32 + L;
const float4 wv = Ws[kk ^ lane];
#pragma unroll
for (int t = 0; t < 8; ++t) {
const float4 xv = Xs[t * 128 + kk];
float t_ = a[t];
t_ = fmaf(wv.x, xv.x, t_);
t_ = fmaf(wv.y, xv.y, t_);
t_ = fmaf(wv.z, xv.z, t_);
t_ = fmaf(wv.w, xv.w, t_);
a[t] = t_;
}
}
#pragma unroll
for (int t = 0; t < 8; ++t) {
if (b4 == 0) c0[t] = a[t];
else q[t] = c0[t] + a[t];
}
}
#pragma unroll
for (int t = 0; t < 8; ++t) {
if (b3 == 0) P[t] = q[t];
else S[t] = P[t] + q[t];
}
}
float* sp = reinterpret_cast<float*>(sr + F8_ES);
#pragma unroll
for (int t = 0; t < 8; ++t) sp[(warp * 8 + t) * 32 + lane] = S[t];
asm volatile("bar.sync 1, 256;" ::: "memory");
{
const int t = tid >> 5, e = tid & 31;
const float* v = sp + t * 32 + e;
const float s = ((v[0] + v[4 * 256]) + (v[2 * 256] + v[6 * 256])) + ((v[1 * 256] + v[5 * 256]) + (v[3 * 256] + v[7 * 256]));
const int w = c & 7, ks = (c >> 3) & 1, eq = c >> 4;
part[((size_t)(ks * 8 + w) * 8 + t) * 256 + eq * 32 + e] = s;
}
}
'''

_src_run_pass_eba5 = ('''template <int MODE, int KS, int NT>
__device__ __forceinline__ void run_pass(
const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
const char* bin, const int* row_tok, int tid, int tp, int ks,
char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
int* qctr, int* qslot, int tri) {
constexpr int CPW = 64 / KS;
constexpr int NSEG = KS * NT * 64;
const char* bs[2] = {nullptr, nullptr};
int bd[2] = {0, 0};
bool bl[2] = {false, false};
#pragma unroll
for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
const int us = tid + 256 * u;
if (us < NSEG) {
const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
const int j = jt % NT, kk = jt / NT;
int idx = tg + 8 * j + r;
idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
bl[u] = true;
}
}
if constexpr (KS == 1 && NT >= 2) {
cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
} else {
#if NTMAX_ == 1
''' + _dd_blk127 + '''cta_pass<MODE, NT, KS>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
}
}
}
''')

_src_rl_launch_t = _cuda_variant(_src_o32_launch_t, (
('''  int rc=r3_o32_o_direct_a_ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=r3_o32_o_direct_a_ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
''', '''  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
'''),
('''  auto fn=r3_o32_o_direct_a_ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
''', '''  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
'''),
('''int r3_o32_o_direct_a_ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
''', '''int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
'''),
))

_src_ol_launch_t = _cuda_variant(_src_rl_launch_t, (
('''  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
''', '''  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
'''),
('''  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
''', '''  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
'''),
('''int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
''', '''int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
'''),
))

def _source_low_one_pass(s):
  s = s.split('const int p2r', 1)[0] + 'const int ptok' + s.split('const int ptok', 1)[1]
  s = s.split('} else if (nt == 5) {', 1)[0] + '}\nt0 += 8 * nt;\n}\n}\n'
  for old, new in ((', int p2f, int& used', ''), ('PASS_TOK', '32'), ('NTMAX_ == 4 && KS == 1 ? 8 : (', ''), ('NTMAX_);', 'NTMAX_;'), ('used = ', ''), ('qc1', 'qctr'), ('qcr', 'qctr'), ('tri | p2r | (p2f & 4)', 'tri'), ('} else if (nt == 4)', '} else')):
    s = s.replace(old, new)
  return s

_src_one_pass_d83c = _source_low_one_pass(_src_one_pass)

_src_NTLHYB = '''extern "C" __global__ void __launch_bounds__(128,NTL_MINB)
ntl_fused_kernel(const uint4* W1,const uint4* S1,const char* x,char* inter,
const uint4* W2,const uint4* S2,char* y,const u16* nw,float* ss,
 int* meta,int local_start,int M,const void* packets1,const void* packets2,const void* packets4_1,const void* packets4_2) {
const int tid=threadIdx.x;
extern __shared__ __align__(1024) char sm[];
__shared__ __align__(8) u64 bars[2];
if(tid==0) {
u64* ctx=(u64*)(sm+NTL_WORK+8);
ctx[0]=(u64)packets1;ctx[1]=(u64)packets4_1;ctx[2]=(u64)packets2;ctx[3]=(u64)packets4_2;
ctx[4]=(u64)W1;ctx[5]=(u64)W2;ctx[6]=(u64)(u32)__cvta_generic_to_shared(bars);
}
pdl_wait();
pdl_launch();
int* next=(int*)(sm+NTL_WORK);
ActInfo* info=(ActInfo*)(sm+NTL_WORK+64);
const ActInfo* ginfo=(const ActInfo*)(meta+META_INFO);
const int n_act=pdl_load_i(meta);
int* counter=meta+1;
int* done=meta+META_DONE(M);
if(tid==0) next[0]=atomicAdd(counter,1);
for(int i=tid;i<=n_act;i+=128) info[i]=pdl_info(ginfo+i);
__syncthreads();
const int* row_tok=meta+META_POS+M*8;
const int total1=n_act*128,total=n_act*192;
int item=next[0],par=1;
while(item<total) {
int a=-1;
if(item<total1)
a=ntl_item<1>(item,W1,S1,x,inter,nullptr,nullptr,info,row_tok,done,sm,counter,next+par,M>=32);
else
ntl_item<2>(item-total1,W2,S2,inter,y,nw,ss,info,row_tok,done,sm,counter,next+par,M>=32);
    __syncthreads();
if(a>=0&&tid==0) red_release_add(done+a,4);
item=next[par];par^=1;
}
}
'''

_src_run_pass = _cuda_variant(_src_run_pass_eba5, (
('''}
}
}
''', '''}
return used;
}
'''),
(('''#if NTMAX_ == 1
''' + _dd_blk127 + ''''''), 'used = '),
('p, bs[0], bl[0], bd[0], ', 'p, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], '),
('''}
}''', '''}
}
int used = 1;'''),
('void', 'int'),
))

_src_k3_body = _cuda_variant(_src_k3q_ldp4, (
(('''}
if ((u64)w == 0x8000000000000000ull) asm volatile("trap;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
''' + _dd_blk055 + '''pv[q] = k3q_ldp4(p + rb + e);
'''), ''),
(('''];
''' + _dd_blk055 + ''''''), ('''];
''' + _dd_blk055 + '''pv[q] = ld_row4(p + rb + e);
''')),
('''__device__ __forceinline__ void k3q_body(const u16* __restrict__ p, const u16* __restrict__ w, u16* __restrict__ x) {
''', '''__device__ __forceinline__ void k3_body(const u16* __restrict__ p, const u16* __restrict__ w, u16* __restrict__ x) {
'''),
((_cuda_k3q_ldp4 + '''
'''), ''),
))

_src_st_work = '''template<int PHASE,int NRM=0>
__device__ __forceinline__ void st_work(const uint4* W,const u16* S,const u16* X,u16* Y,
const int* ids,int ls,int lc,const float* gs,const u16* nw,float* ss,u32* sx,float* partial,const u16* wpe=nullptr,unsigned long long* xbar=nullptr) {
const int lane=threadIdx.x&31,id=lane<8?ids[lane]:-1;
const u32 active=__ballot_sync(0xffffffffu,lane<8&&(unsigned)((id-ls)&255)<(unsigned)lc);
const int n=__popc(active);
if(PHASE==1) {
if(n<=1)st_grid<PHASE,4,NRM>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active,wpe,xbar,id);
else if(n<=ST_CUT)st_grid<PHASE,2,NRM>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active,wpe,xbar,id);
else if(((8u>>n)&1u)&&xbar&&(PHASE==1?512:256)<=8*((int)gridDim.x/n))st_flat<PHASE,NRM>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active,wpe,xbar,id);
else st_grid<PHASE,1,NRM>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active,wpe,xbar,id);
} else {
if(n<=1)st_grid<PHASE,8,NRM>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active,wpe,xbar,id);
else if(n<=ST_CUT)st_grid<PHASE,4,NRM>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active,wpe,xbar,id);
else if(((8u>>n)&1u)&&xbar&&(PHASE==1?512:256)<=8*((int)gridDim.x/n))st_flat<PHASE,NRM>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active,wpe,xbar,id);
else st_grid<PHASE,2,NRM>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active,wpe,xbar,id);
}
}
'''

_src_router_bf16_m1_n1 = ('''// router_bf16_m1_n1 (bf16_part<1, 1>) for one (tile G, chunk ks, token tile nt): warp w = (ks - 2 (c & 15)) * 2 + nt.
__device__ __forceinline__ void f16_router_mma(const void* x, const unsigned char* sa, float* __restrict__ part, int warp, int lane,
int c) {
const int G = c >> 4, kl = warp >> 1, ntile = warp & 1;
const int ks = 2 * (c & 15) + kl;
const int g = lane >> 2, q = lane & 3;
const int tok = ntile * 8 + g;
const uint4* xs = reinterpret_cast<const uint4*>(x) + (size_t)tok * 1024 + ks * 32 + q;
uint4 b[8];
#pragma unroll
for (int cc = 0; cc < 8; ++cc) b[cc] = dd_cap2_b_cpssm_ldxd<true>(xs + 4 * cc);
const uint4* As = reinterpret_cast<const uint4*>(sa) + kl * 1024 + lane;
float acc[4];
acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
for (int cc = 0; cc < 8; ++cc) {
uint4 a[4];
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4) a[s4] = As[cc * 128 + 32 * s4];
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4)
mma16816(acc, a[s4], (s4 & 1) ? b[cc].z : b[cc].x, (s4 & 1) ? b[cc].w : b[cc].y);
}
float* pp = part + (size_t)ks * 16 * 256;
''' + _dd_blk102 + '''''')

_src_ROUTER_4673 = ('''extern "C" __global__ void __launch_bounds__(256) route_rows_cat(const float* __restrict__ pc, int ld, int off, int T,
''' + _dd_blk096 + '''float hv[8], lv[8], bv[8];
#pragma unroll
for (int i = 0; i < 8; ++i) { hv[i] = row[lane + 32 * i]; lv[i] = row[256 + lane + 32 * i]; bv[i] = bias[lane + 32 * i]; }
float sc[8];
bool slow = false;
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float x = 1.f + __expf(-((hv[i] + lv[i]) * RMULT));
slow |= ((__float_as_uint(x) + 0x01800000u) & 0x7f800000u) <= 0x01ffffffu;
sc[i] = rcp_rn_fast(x);
}
if (__any_sync(FULL, slow)) {
#pragma unroll
for (int i = 0; i < 8; ++i) sc[i] = sigm(hv[i] + lv[i]);
}
u32 k[8];
#pragma unroll
for (int i = 0; i < 8; ++i) k[i] = ord_key(sc[i] + bv[i]);
const int mine = top8_keys(k, lane);
float s = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) { const float v = __shfl_sync(FULL, sc[i], mine & 31); if ((mine >> 5) == i) s = v; }
if (lane >= 8) s = 0.f;
write_top8(mine, s, lane, ids + (size_t)t * 8, tw + (size_t)t * 8);
}
''')

_src_qst = '''template <int L, bool F>
struct Smem {
uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
uint64_t mbar[8];
uint64_t pbar[4];
int pgc;
int dbgn;
int vidx;
alignas(128) int pidx[4][80];
uint64_t full[8];
uint64_t empty[8];
uint64_t vtf[2];
uint64_t vte[2];
uint64_t qdone;
int claim[2];
int nxt[4][2];
int idx[2 * Cfg<L, F>::STAGES * TILE];
#if OKC_SM90
alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
#else
uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];
#endif
__device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
__nv_bfloat16 kvst[L * 4 * 64];
__nv_bfloat16 gst[L * 4 * 64];
uint8_t kn[L * ROWB];
uint8_t vn[L * ROWB];
float cs[L * 32];
float sn[L * 32];
float ifreq[32];
float scl[4];
long long cloc[L];
int flag;
int sense;
int cum[F ? MAXB + 1 : 1];
int seg[F ? MAXSEG : 1][3];
int nseg;
int fcs, fce;
int pseg[F ? MAXSEG : 1][3];
int pnseg, pchunk;
int dq[F ? 16 : 1][4];
uint64_t dqf[F ? 16 : 1];
uint64_t dqe[F ? 16 : 1];
};
'''

_src_proj = '''#endif

void proj(torch::Tensor x, torch::Tensor wpack, torch::Tensor out, int64_t n_tiles, int64_t S, int64_t kc,
int64_t nt, int64_t stages, int64_t comp) {
#define CASE(NT_, ST_, S_, C_) \\
if (nt == NT_ && stages == ST_ && S == S_ && comp == C_) { launch<NT_, ST_, S_, (bool)C_>(x, wpack, out, n_tiles, kc); return; }
CASE(16, 14, 1, 0) CASE(16, 14, 1, 1) CASE(16, 14, 2, 0) CASE(16, 14, 2, 1)
CASE(32, 12, 1, 0) CASE(32, 12, 1, 1) CASE(32, 12, 2, 1) CASE(32, 12, 3, 0)
CASE(64, 7, 2, 0) CASE(64, 7, 3, 0)
CASE(128, 7, 3, 0) CASE(16, 14, 3, 1) CASE(32, 12, 3, 1)
#ifdef OKG_ALL
CASE(16, 14, 3, 0) CASE(16, 14, 3, 1) CASE(32, 12, 2, 0) CASE(32, 12, 3, 1) CASE(64, 7, 1, 0) CASE(64, 7, 1, 1) CASE(64, 7, 2, 1)
CASE(64, 7, 3, 1) CASE(128, 7, 1, 0) CASE(128, 7, 1, 1) CASE(128, 7, 2, 0) CASE(128, 7, 2, 1) CASE(128, 7, 3, 1)
#endif
#undef CASE
#define CASE2(NT_, ST_, S_) \\
if (nt == NT_ && stages == ST_ && S == S_ && comp == 2) { launch2<NT_, ST_, S_>(x, wpack, out, n_tiles, kc); return; }
CASE2(128, 6, 1) CASE2(128, 6, 2) CASE2(128, 6, 3) CASE2(64, 8, 1) CASE2(64, 8, 2) CASE2(64, 8, 3) CASE2(32, 10, 1) CASE2(32, 10, 2) CASE2(32, 10, 3)
#undef CASE2
TORCH_CHECK(false, "unsupported config");
}
'''

_src_desc_sw128 = ('''__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\\n.reg .pred p;\\nsetp.ne.b32 p, %37, 0;\\n"
''' + _dd_blk109 + '''"{%32, %33, %34, %35}, %36, p, 1, 1;\\n}\\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
#endif
}
''')

_src_desc_sw64 = _cuda_variant(_src_desc_sw128, (
('''
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d''', ''',
"+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc'''),
('''}, "
"{%32, %33, %34, %35}, %36, p''', ''', %32, %33, %34, %35}, "
"{%36, %37, %38, %39}, %40, 1'''),
('.m64n64k32', '.m64n72k32'),
('\\n.reg .pred p;\\nsetp.ne.b32 p, %37, 0;', ''),
('''wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint64_t desc, int scale_d''', 'wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc'),
('1024 >> 4) << 32) | ((uint64_t)1', '512 >> 4) << 32) | ((uint64_t)2'),
('desc_sw128', 'desc_sw64'),
))

_src_vjr_build_3794 = '''#ifndef OKC_XP_MASKRO
#define OKC_XP_MASKRO 0
#endif
#ifndef OKC_XP_NOMASK
#define OKC_XP_NOMASK 0
#endif
#ifndef OKC_IRANGE
#define OKC_IRANGE 0
#endif
#ifndef OKC_PATCHNI
#define OKC_PATCHNI 1
#endif
#ifndef OKC_DSHFL
#define OKC_DSHFL 1
#endif
#ifndef OKC_PARITY
#define OKC_PARITY 1
#endif
#ifndef OKC_SENSE2
#define OKC_SENSE2 0
#endif
#ifndef OKC_UNRN
#define OKC_UNRN 1
#endif
#ifndef OKC_ADDRN
#define OKC_ADDRN 1
#endif
#ifndef OKC_OFF32
#define OKC_OFF32 1
#endif
#ifndef OKC_UNR8
#define OKC_UNR8 2
#endif
#ifndef OKC_RED4
#define OKC_RED4 1
#endif
#ifndef OKC_SWAPHALF
#define OKC_SWAPHALF 0
#endif
#ifndef OKC_LATESYNC
#define OKC_LATESYNC 1
#endif
#ifndef OKC_LATESYNCN
#define OKC_LATESYNCN 1
#endif
#ifndef OKC_QKFIRST
#define OKC_QKFIRST 1
#endif
#ifndef OKC_FPART
#define OKC_FPART 1
#endif
#ifndef OKC_EARLYBAR
#define OKC_EARLYBAR 1
#endif
#ifndef OKC_PTPF
#define OKC_PTPF 1
#endif
#ifndef OKC_FPRO
#define OKC_FPRO 0
#endif
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
'''

_src_f1_router_phase = ('''__device__ __forceinline__ void f1_router_phase(const F1Args& f1a, float4 (&rw)[4], unsigned char* smem, int tid, int warp, int lane, int c) {
const float* xp = f1a.x32 + f1_k(c, warp, lane);
float4 xv[4];
#pragma unroll
for (int j = 0; j < 4; ++j) xv[j] = f1_ldx4(xp + 1024 * j);
#if F1_WSM
asm volatile("cp.async.wait_group 0;" ::: "memory");
{
const float4* srcw = reinterpret_cast<const float4*>(smem + F1_ROFF);
#pragma unroll
for (int j = 0; j < 4; ++j) rw[j] = srcw[j * 1024 + tid];
}
#endif
float a = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
a = fmaf(rw[j].x, xv[j].x, a);
a = fmaf(rw[j].y, xv[j].y, a);
a = fmaf(rw[j].z, xv[j].z, a);
a = fmaf(rw[j].w, xv[j].w, a);
''' + _dd_blk143 + '''if (lane == 0) f1a.part[(size_t)((c >> 6) * 8 + 4 * (c & 1) + (warp & 3)) * 256 + f1_e(c, warp)] = a;
if (warp != 0) {
asm volatile("bar.arrive 1, 1024;" ::: "memory");
}
#if F1_RPUB < 0
else {
asm volatile("bar.sync 1, 1024;" ::: "memory");
if (lane == 0) f1_red_rel(f1a.cnt);
}
#endif
}
''')

_src_ntl_item = '''template<int MODE>
__device__ __forceinline__ int ntl_item(
int item,const uint4* W,const uint4* S,const char* bin,char* outp,
const u16* nw,float* ss,const ActInfo* info,const int* row_tok,const int* done,
char* sm,int* counter,int* slot,int tri) {
constexpr int SH=MODE==1?7:6;
constexpr int NTILES=MODE==1?512:256;
const int a=item>>SH,gi=item&((1<<SH)-1),warp=threadIdx.x>>5,lane=threadIdx.x&31;
const int tau=gi*4+warp,e=info[a].e,cnt=info[a].cnt,base=info[a].base;
const uint4* wp=W+((u64)e*NTILES+tau)*2048+lane;
const uint4* sp=S;
const float sc=MODE==1?info[a].sc1:info[a].sc2;
if constexpr(MODE==2) {
if(threadIdx.x==0) while(ld_acquire(done+a)<512) __nanosleep(64);
    __syncthreads();
}
const int nt=(cnt+7)>>3;
if(nt==1) ntl_run<MODE,1>(wp,sp,bin,row_tok,sm,outp,nw,ss,sc,tau,cnt,base,counter,slot,tri);
else if(nt==2) ntl_run<MODE,2>(wp,sp,bin,row_tok,sm,outp,nw,ss,sc,tau,cnt,base,counter,slot,tri);
#if NTL_TMAX == 32
else if(nt==3) ntl_run<MODE,3>(wp,sp,bin,row_tok,sm,outp,nw,ss,sc,tau,cnt,base,counter,slot,tri);
else ntl_run<MODE,4>(wp,sp,bin,row_tok,sm,outp,nw,ss,sc,tau,cnt,base,counter,slot,tri);
#endif
return a;
}
'''

_src_f8_router16 = '''__device__ __forceinline__ void f8_router16(const unsigned char* sr, float* __restrict__ part, int warp, int lane, int c) {
const int rc = c >> 1, eg = rc & 31, ks = rc >> 5;
const int wl = warp & 3, eh = (warp >> 2) & 1, th = warp >> 3;
const float4* Ws = reinterpret_cast<const float4*>(sr) + wl * 32 + lane;
const float4* Xs = Ws + 4096;
float a[16];
#pragma unroll
for (int i = 0; i < 16; ++i) a[i] = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
float4 xv[4];
#pragma unroll
for (int tl = 0; tl < 4; ++tl) xv[tl] = Xs[((4 * th + tl) * 4 + j) * 128];
#pragma unroll
for (int el = 0; el < 4; ++el) {
const float4 wv = Ws[((4 * eh + el) * 4 + j) * 128];
#pragma unroll
for (int tl = 0; tl < 4; ++tl) {
float t_ = a[tl * 4 + el];
t_ = fmaf(wv.x, xv[tl].x, t_);
t_ = fmaf(wv.y, xv[tl].y, t_);
t_ = fmaf(wv.z, xv[tl].z, t_);
t_ = fmaf(wv.w, xv[tl].w, t_);
a[tl * 4 + el] = t_;
}
}
}
RS<16, 16>::run(a, lane);
if ((lane & 1) == 0) {
const int idx = rs_base<16>(lane);
const int t = 4 * th + (idx >> 2), e = eg * 8 + 4 * eh + (idx & 3);
part[((size_t)(ks * 8 + 4 * (c & 1) + wl) * 8 + t) * 256 + e] = a[0];
}
}
'''

_src_f8_router = _cuda_variant(_src_f8_router16, (
('''16>(lane);
const int t = 4 * th + (idx >> 2), e = eg * 8 + 4 * eh + (idx & 3);
part[((size_t)(ks * 8 + 4 * (c & 1) + wl) * 8 + t) * 256 + e''', '''8>(lane);
const int t = 4 * tq + (idx >> 1), e = eg * 8 + 2 * ep + (idx & 1);
part[((size_t)(ks * 8 + 4 * (c & 1) + wl) * 8 + t) * 256 + e'''),
('e & 1', 'e & 3'),
('''4 + el] = t_;
}
}
}
RS<16''', '''2 + el] = t_;
}
}
}
RS<8'''),
('l * 4', 'l * 2'),
('4 * eh', '2 * ep'),
('el < 4', 'el < 2'),
('* th', '* tq'),
('< 16', '< 8'),
('[16', '[8'),
('eh = (warp >> 2) & 1, th = warp >> 3', 'ep = (warp >> 2) & 3, tq = warp >> 4'),
('f8_router16', 'f8_router'),
))

_src_f8_router_phase = '''#if F8_RIT >= 0
__device__ __noinline__
#else
__device__ __forceinline__
#endif
void f8_router_phase(float* part, unsigned* cnt, unsigned char* smem, int warp, int lane) {
asm volatile("cp.async.wait_group 0;" ::: "memory");
#if F8_RW == 32
__syncthreads();
f8_router(smem + F8_ROFF, part, warp, lane, (int)blockIdx.x);
if (warp == 0) {
asm volatile("bar.sync 1, 1024;" ::: "memory");
if (lane == 0) f8_red_rel(cnt);
} else {
asm volatile("bar.arrive 1, 1024;" ::: "memory");
}
#elif F8_RW == 8
if (warp >= 8) {
asm volatile("bar.arrive 2, 1024;" ::: "memory");
return;
}
asm volatile("bar.sync 2, 1024;" ::: "memory");
f8_router_e(smem + F8_ROFF, part, warp, lane, (int)threadIdx.x, (int)blockIdx.x);
asm volatile("bar.sync 1, 256;" ::: "memory");
if (warp == 0 && lane == 0) f8_red_rel(cnt);
#else
if (warp >= 16) {
asm volatile("bar.arrive 2, 1024;" ::: "memory");
return;
}
asm volatile("bar.sync 2, 1024;" ::: "memory");
f8_router16(smem + F8_ROFF, part, warp, lane, (int)blockIdx.x);
asm volatile("bar.sync 1, 512;" ::: "memory");
if (warp == 0 && lane == 0) f8_red_rel(cnt);
#endif
}
'''

_src_vjr_build_540a = '''#endif
#ifndef OKC_SPEC
#define OKC_SPEC 1
#endif
#ifndef OKC_PDLLATE
#define OKC_PDLLATE 0
#endif
#ifndef OKC_QP16
#define OKC_QP16 1
#endif
#ifndef OKC_ONENEW
#define OKC_ONENEW 1
#endif
#ifndef OKC_SC8
#define OKC_SC8 1
#endif
#ifndef OKC_PINDIV
#define OKC_PINDIV 1
#endif
#ifndef OKC_ONEPRED
#define OKC_ONEPRED 1
#endif
#ifndef OKC_LATETID
#define OKC_LATETID 1
#endif
#ifndef OKC_PFASTPR
#define OKC_PFASTPR 1
#endif
#ifndef OKC_PFAST
#define OKC_PFAST 1
#endif
#ifndef OKC_PGCONT
#define OKC_PGCONT 0
#endif
#ifndef OKC_TMAPG8
#define OKC_TMAPG8 0
#endif
#ifndef OKC_ST8F
#define OKC_ST8F 4
#endif
#ifndef OKC_COOP
#define OKC_COOP 1
#endif
#ifndef OKC_PVW
#define OKC_PVW 0
#endif
#ifndef OKC_WGDEC
#define OKC_WGDEC 1
#endif
#ifndef OKC_SEGDBG
#define OKC_SEGDBG 0
#endif
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#ifndef OKC_EXH2
#define OKC_EXH2 0
#endif
#ifndef OKC_PV8
#define OKC_PV8 1
#endif
#ifndef OKC_PROF
#define OKC_PROF 0
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
#endif
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
'''

_src_load_v_frags = '''__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
uint32_t* b1) {
const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
const int k0 = kb + 2 * tig;
const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
uint32_t x;
x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
'''

_src_f8_launch = '''int f8_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, int64_t part, int64_t cnt, int64_t w32, int64_t x32,
int64_t bias, int64_t ids, int64_t tw, int64_t meta, int64_t ss, int64_t ls, int64_t gs1, int64_t gs2, int64_t ts, int64_t rflag) {
F8Args f8a;
f8a.part = reinterpret_cast<float*>(part);
f8a.rflag = reinterpret_cast<unsigned*>(rflag);
f8a.cnt = reinterpret_cast<unsigned*>(cnt);
f8a.w32 = reinterpret_cast<const float*>(w32);
f8a.x32 = reinterpret_cast<const float*>(x32);
f8a.bias = reinterpret_cast<const float*>(bias);
f8a.ids = reinterpret_cast<int*>(ids);
f8a.tw = reinterpret_cast<float*>(tw);
f8a.meta = reinterpret_cast<int*>(meta);
f8a.ss = reinterpret_cast<float*>(ss);
f8a.ls = reinterpret_cast<const int*>(ls);
f8a.gs1 = reinterpret_cast<const float*>(gs1);
f8a.gs2 = reinterpret_cast<const float*>(gs2);
f8a.ts = reinterpret_cast<unsigned long long*>(ts);
switch (inst) {
@@CASES@@
default: return -99;
}
}
'''

_src_q_tensor_map = '''using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box,bool map3) {
static QEncode encode=nullptr;
if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
if(map3) {
uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
'''

_src_qkv16_decode = _source_qkv16_names('''template <> struct M32xQFmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
IFD void qkv16_decode(const int4 (&w)[M32xQFmt<FMT>::NL], uint32_t (&A)[M32xQFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
uint32_t U0, uint32_t U1) {
if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
for (int l = 0; l < M32xQFmt<FMT>::NL; ++l) {
A[4 * l + 0] = (uint32_t)w[l].x;
A[4 * l + 1] = (uint32_t)w[l].y;
A[4 * l + 2] = (uint32_t)w[l].z;
A[4 * l + 3] = (uint32_t)w[l].w;
}
} else {
#pragma unroll
for (int h = 0; h < M32xQFmt<FMT>::NA; ++h) {
const int4* u = w + 3 * h;
const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
qkv16_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
qkv16_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
qkv16_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
qkv16_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
}
}
}
''')

_src_SBW = ('''// TRIG: 0 = griddepcontrol.launch_dependents at entry, 1 = right after the wait (att_late_trig), 2 = none.
''' + _cuda_packed_types + '''#ifndef TPC
#define TPC 2
#endif
#ifndef TRACE
#define TRACE 0
#endif
#ifndef TRIG
#define TRIG 1
#endif
#ifndef PDLW
#define PDLW 1
#endif
#define CS 16
#define NG (8 / TPC)
#define MT (TPC / 2)
#define NR (8 * TPC)
#define RPO (NR / CS)
#define NWO 8
#define NTH 288
#define VRS 80
#define TILE_K 0
#define TILE_V 1024
#define TILE_B (1024 + 16 * VRS)
#define PART_B (NR * 256)
#define WREG (PART_B > TILE_B ? PART_B : TILE_B)
#define OFF_W 0
#define OFF_ML (OFF_W + 9 * WREG)
#define OFF_SC (OFF_ML + 9 * NR * 8)
#define OFF_QF (OFF_SC + 2048)
#define OFF_RX (OFF_QF + MT * 2048)
#define OFF_RML (OFF_RX + CS * RPO * 256)
#define OFF_BAR (OFF_RML + CS * RPO * 8)
#define SMEM_BYTES (OFF_BAR + 16)
#define RX_BYTES (CS * RPO * (256 + 8))
#define NEG_INF (-__int_as_float(0x7f800000))
''')

_src_vjr_build_d5c2 = '''
#ifndef OKC_SM90
#define OKC_SM90 0
#endif
#ifndef OKC_NP
#define OKC_NP 128
#endif
#ifndef OKC_WS
#define OKC_WS 1
#endif
#ifndef OKC_WS8
#define OKC_WS8 1
#endif
#ifndef OKC_NP8
#define OKC_NP8 128
#endif
#ifndef OKC_WSMINB
#define OKC_WSMINB 2
#endif
#ifndef OKC_SETMAXNREG
#define OKC_SETMAXNREG 1
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
#ifndef OKC_PREGS
#define OKC_PREGS 0
#endif
#ifndef OKC_TMAPG
#define OKC_TMAPG 1
#endif
#ifndef OKC_XHALFPV
#define OKC_XHALFPV 0
#endif
#ifndef OKC_XNOWAIT
#define OKC_XNOWAIT 0
#endif
#ifndef OKC_FENCEAR
#define OKC_FENCEAR 0
#endif
#ifndef OKC_MRGDBG
#define OKC_MRGDBG 0
#endif
#ifndef OKC_MERGE2
#define OKC_MERGE2 1
#endif
#ifndef OKC_MERGE3
#define OKC_MERGE3 1
#endif
#ifndef OKC_IDXFIRST
#define OKC_IDXFIRST 1
#endif
#ifndef OKC_ONETILE
#define OKC_ONETILE 1
#endif
#ifndef OKC_MAGICDIV
#define OKC_MAGICDIV 1
#endif
#ifndef OKC_SC1
#define OKC_SC1 1
#endif
#ifndef OKC_ONE
#define OKC_ONE 1
#endif
#ifndef OKC_QDIRECT
#define OKC_QDIRECT 1
'''

_src_rsum = '''template <int C, int NT, bool WAIT0>
__device__ __forceinline__ float rsum(float v, Red<C, NT>& r, int k, u32 rank) {
constexpr int W = NT / 32, S = C * W;
float* slots = r.slots[k];
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
v = warp_sum(v);
if constexpr (C == 1) {
if (lane == 0) slots[warp] = v;
__syncthreads();
} else {
if constexpr (WAIT0) cl_wait();
if constexpr (RED_MB) {
if (lane < C) {
if ((u32)lane == rank) { slots[rank * W + warp] = v; mb_arrive(&r.bar[k]); }
else st_async(&slots[rank * W + warp], (u32)lane, v, &r.bar[k]);
}
mb_wait0(&r.bar[k]);
} else {
if (lane < C) st_cl(&slots[rank * W + warp], (u32)lane, v);
cl_arrive();
cl_wait();
}
}
constexpr int P = S > 16 ? 32 : (S > 8 ? 16 : (S > 4 ? 8 : (S > 2 ? 4 : (S > 1 ? 2 : 1))));
const int kk = lane & (P - 1);
float t = 0.f;
#pragma unroll
for (int i = 0; i < (S + 31) / 32; ++i)
if (i * 32 + kk < S) t += slots[i * 32 + kk];
#pragma unroll
for (int m = P / 2; m; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
return t;
}
'''

_src_qkv5_dec = _source_qkv5_names('''SMD void qkv5_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
#if DC2_DECODE == 0
qkv5_dec_old(L0, L1, C, T0, T1, a);
#elif DC2_DECODE == 1
qkv5_dec_old(L0, L1, C, 0x43424140u, 0x47464544u, a);
#pragma unroll
for (int q = 0; q < 4; ++q) a[q] = qkv5_mul(a[q], T0);
#else
#if DC2_DECODE >= 4
uint32_t hi;
asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
#else
const uint32_t hi = ((C >> 4) & 0x07070707u) | ((C << 4) & 0x80808080u);
#endif
a[0] = qkv5_prmt(L0, C, 0x5140u);
a[1] = qkv5_prmt(L0, C, 0x7362u);
a[2] = qkv5_prmt(L1, hi, 0x5140u);
a[3] = qkv5_prmt(L1, hi, 0x7362u);
#pragma unroll
for (int q = 0; q < 4; ++q) {
#if DC2_DECODE == 2 || DC2_DECODE == 4
a[q] = qkv5_mul(qkv5_mask_bias(a[q]), T0);
#else
a[q] = (a[q] & 0x87ff87ffu) + T0;
#endif
}
#endif
}
''')

_src_VT_BYTES = (_cuda_packed_types + '''#ifndef SKEL
#define SKEL 0
#endif
#ifndef TRACE
#define TRACE 0
#endif
#ifndef PRETOUCH
#define PRETOUCH 0
#endif
#define CS 16
#define NT 128
#define KT_BYTES 2048
#define VRS 80
#define VT_BYTES (32 * VRS)
#define OFF_K 0
#define OFF_V (OFF_K + 4 * KT_BYTES)
#define OFF_ML (OFF_V + 4 * VT_BYTES)
#define OFF_X (OFF_ML + 4 * 64)
#define OFF_XML (OFF_X + 16 * 256)
#define OFF_BAR (OFF_XML + 16 * 8)
#define SMEM_BYTES (OFF_BAR + 16)
#define RX_BYTES (16 * 256 + 16 * 8)
#define NEG_INF (-__int_as_float(0x7f800000))
#if TRACE
#define TRP(i) if (t == 0) { u64 c_, g_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_)); \\
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); dbg[(rank * 16 + (i)) * 2] = c_; dbg[(rank * 16 + (i)) * 2 + 1] = g_; }
#else
#define TRP(i)
#endif
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
''')

_src_vjr_build_5672 = '''#ifndef OKC_PV8FLAT
#define OKC_PV8FLAT 1
#endif
#ifndef OKC_QSS
#define OKC_QSS 1
#endif
#ifndef OKC_PV8SYNC
#define OKC_PV8SYNC 0
#endif
#ifndef OKC_Q8RAW
#define OKC_Q8RAW 1
#endif
#ifndef OKC_PROBE_O8
#define OKC_PROBE_O8 0
#endif
#ifndef OKC_P8EMU
#define OKC_P8EMU 0
#endif
#ifndef OKC_FLATCOOP1C
#define OKC_FLATCOOP1C 0
#endif
#ifndef OKC_RAWTHR
#define OKC_RAWTHR 0
#endif
#ifndef OKC_PCHK
#define OKC_PCHK 1
#endif
#ifndef OKC_TURN
#define OKC_TURN 0
#endif
#ifndef OKC_CLSM
#define OKC_CLSM 0
#endif
#ifndef OKC_PDLKV
#define OKC_PDLKV 0
#endif
#ifndef OKC_BRFREE
#define OKC_BRFREE 0
#endif
#ifndef OKC_RARE
#define OKC_RARE 1
#endif
#ifndef OKC_PREUNR
#define OKC_PREUNR 1
#endif
#ifndef OKC_FIN1
#define OKC_FIN1 0
#endif
#ifndef OKC_PCHKTEST
#define OKC_PCHKTEST 0
#endif
#ifndef OKC_UNEV
#define OKC_UNEV 0
#endif
#ifndef OKC_W0L1
#define OKC_W0L1 0
#endif
#ifndef OKC_SEGK8
#define OKC_SEGK8 600
#endif
#ifndef OKC_SEGK1
#define OKC_SEGK1 400
#endif
#ifndef OKC_W0SPREAD
#define OKC_W0SPREAD 0
'''

_src_vjr_build_5127 = '''#endif
#ifndef OKC_W0EARLY
#define OKC_W0EARLY 1
#endif
#ifndef OKC_W0FORCEBAD
#define OKC_W0FORCEBAD 0
#endif
#ifndef OKC_W0BID
#define OKC_W0BID 1
#endif
#ifndef OKC_W0ENABLE
#define OKC_W0ENABLE 0
#endif
#ifndef OKC_CLR2
#define OKC_CLR2 1
#endif
#ifndef OKC_DBGON
#define OKC_DBGON 0
#endif
#ifndef OKC_BALPART
#define OKC_BALPART 0
#endif
#ifndef OKC_CONT
#define OKC_CONT 0
#endif
#ifndef OKC_DYN
#define OKC_DYN 0
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 3
#endif
#if OKC_DYN && !OKC_CONT
#error "OKC_DYN needs OKC_CONT"
#endif
#ifndef OKC_FINWARM
#define OKC_FINWARM 0
#endif
#ifndef OKC_PVW1
#define OKC_PVW1 1
#endif
#ifndef OKC_NOXCH1
#define OKC_NOXCH1 0
#endif
#ifndef OKC_TANHSIG
#define OKC_TANHSIG 0
#endif
#ifndef OKC_PVSPLIT
#define OKC_PVSPLIT 1
#endif
#ifndef OKC_QKZ
#define OKC_QKZ 0
#endif
#ifndef OKC_XP_NORESC
#define OKC_XP_NORESC 0
#endif
#ifndef OKC_INV2
#define OKC_INV2 1
#endif
#ifndef OKC_OZF
#define OKC_OZF 1
#endif
#ifndef OKC_XP_ARRALL
#define OKC_XP_ARRALL 1
#endif
'''

_src_spin_fail = '''#ifndef OKC_COOPGUARD
#define OKC_COOPGUARD 1
#endif
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)
#ifndef OKC_PK2
#define OKC_PK2 1
#endif
#ifndef OKC_YIELD
#define OKC_YIELD 0
#endif
#ifndef OKC_ST1F
#define OKC_ST1F 3
#endif
#ifndef OKC_STN
#define OKC_STN 3
#endif
#ifndef OKC_PACK4
#define OKC_PACK4 0
#endif
#ifndef OKC_UARGS
#define OKC_UARGS 1
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#ifndef OKC_INEW
#define OKC_INEW 0
#endif
#ifndef OKC_ADDR
#define OKC_ADDR 1
#endif
#ifndef OKC_FASTSC
#define OKC_FASTSC 1
#endif
#ifndef OKC_STSM
#define OKC_STSM 0
#endif
#ifndef OKC_STSMPR
#define OKC_STSMPR 1
#endif
#ifndef OKC_TCHUNK
#define OKC_TCHUNK 1
#endif
#ifndef OKC_EXPPOLY
#define OKC_EXPPOLY 0
#endif
#ifndef OKC_EXH8
#define OKC_EXH8 0
#endif
#ifndef OKC_LAZY1
#define OKC_LAZY1 0
#endif
#ifndef OKC_NOSYNC0
#define OKC_NOSYNC0 1
#endif
'''

_src_ntl_run = '''template<int MODE,int NT>
__device__ __forceinline__ void ntl_run(
const uint4* wp,const uint4* sp,const char* bin,const int* row_tok,
char* sm,char* outp,const u16* nw,float* ss,float sc,int tau,int cnt,int base,
int* qctr,int* qslot,int tri) {
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const char* bs[2]={nullptr,nullptr};bool bl[2]={false,false};int bd[2]={0,0};
#pragma unroll
for(int u=0;u<(NT*64+127)/128;++u) {
const int seg=tid+128*u;
if(seg<NT*64) {
const int q=seg&7,r=(seg>>3)&7,j=seg>>6;
const int idx=min(8*j+r,cnt-1);
const long long row=MODE==1?(long long)pdl_load_i(row_tok+base+idx):(long long)(base+idx);
bs[u]=bin+row*8192+q*16;
bd[u]=j*1024+r*128+((q^r)<<4);bl[u]=true;
}
}
if constexpr(NT==1)
ntl_pass_one<MODE>(wp,sp,bs[0],bl[0],bd[0],bs[1],bl[1],bd[1],warp,0,sm,outp,nw,ss,sc,tau,cnt,base,0,lane,qctr,qslot,tri);
else
ntl_pass_many<MODE,NT>(wp,sp,bs[0],bl[0],bd[0],bs[1],bl[1],bd[1],warp,0,sm,outp,nw,ss,sc,tau,cnt,base,0,lane,qctr,qslot,tri);
}
'''

_src_f16_launch = _cuda_variant(_src_f8_launch, (
(''');
f8a.ts = reinterpret_cast<unsigned long long*>(ts''', ''),
('''1);
f8a''', '''1);
f16a'''),
('''ls);
f8a''', '''ls);
f16a'''),
('''ss);
f8a''', '''ss);
f16a'''),
('''a);
f8a''', '''a);
f16a'''),
('''w);
f8a''', '''w);
f16a'''),
('''ds);
f8a''', '''ds);
f16a'''),
('''s);
f8a''', '''s);
f16a'''),
('''rflag);
f8a.cnt = reinterpret_cast<unsigned*>(cnt);
f8a.w32 = reinterpret_cast<const float*>(w32);
f8a.x32 = reinterpret_cast<const float*>(x32);
f8a''', '''cnt);
f16a.wf = reinterpret_cast<const uint4*>(wf);
f16a'''),
('f8a.rflag', 'f16a.cnt'),
(''', int64_t rflag) {
F8Args f8a;
f8a''', ''') {
F16Args f16a;
f16a.ts = reinterpret_cast<unsigned long long*>(ts);
f16a'''),
('''w32, int64_t x32,
int64_t bias, ''', '''wf, int64_t bias,
'''),
('f8_launch', 'f16_launch'),
))

_src_wgmma_m64n64k16_f16_tb = _cuda_variant(_src_desc_sw64, (
(''',
"+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]''', '''
: "r"(a0), "r"(a1), "r"(a2), "r"(a3'''),
(''', %32, %33, %34, %35}, "
"{%36, %37, %38, %39}, %40''', '''}, "
"{%32, %33, %34, %35}, %36, 1'''),
('m64n72k32.f32.e4m3.e4m3', 'm64n64k16.f32.f16.f16'),
('''uint64_t desc_sw64(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, ''', '''void wgmma_m64n64k16_f16_tb(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
'''),
))

_src_pool32_decode = _cuda_variant(_src_qkv16_decode, (
('''8);
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec''', '''8);
 r3_pool32_pooler_d9_cap2_a_m32x_dec'''),
('''4);
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec''', '''4);
 r3_pool32_pooler_d9_cap2_a_m32x_dec'''),
(''');
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec''', ''');
 r3_pool32_pooler_d9_cap2_a_m32x_dec'''),
('''
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec''', '''
 r3_pool32_pooler_d9_cap2_a_m32x_dec'''),
('h < M32xQFmt', 'h < M32xFmt'),
('< M32xQFmt', '< M32xFmt'),
('''> struct M32xQFmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_decode(const int4 (&w)[M32xQFmt<FMT>::NL], uint32_t (&A)[M32xQFmt''', '''int FMT>
IFD void r3_pool32_pooler_d9_cap2_a_m32x_decode(const int4 (&w)[M32xFmt<FMT>::NL], uint32_t (&A)[M32xFmt'''),
))

_src_fd32_ctaid = '''__device__ __forceinline__ int fd32_ctaid() {
int c;
asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(c));
return c;
}
#define FD32_KLS (FD32_KL == 4 ? 2 : FD32_KL == 2 ? 1 : 0)
#define FD32_KGS (5 - FD32_KLS)
template <int NTH>
__device__ __forceinline__ void fd32_issue_a(const uint4* __restrict__ wf, unsigned char* sa, int tid) {
const int c = fd32_ctaid();
uint4* dst = reinterpret_cast<uint4*>(sa);
#if FD32_KL == 4
const uint4* src = wf + ((size_t)(c >> 3) * 256 + (c & 7) * 32) * 128;
#pragma unroll
for (int j = 0; j < 4096 / NTH; ++j) {
const int i = tid + NTH * j;
cp16(dst + i, src + i, 16);
}
#else
const uint4* src = wf + ((size_t)(c >> FD32_KGS) * FD32_TL * 256 + (c & (FD32_KG - 1)) * FD32_KL * 8) * 128;
#pragma unroll
for (int j = 0; j < 4096 / NTH; ++j) {
const int i = tid + NTH * j;
cp16(dst + i, src + (size_t)(i >> (10 + FD32_KLS)) * (256 * 128) + (i & ((1024 << FD32_KLS) - 1)), 16);
}
#endif
}
'''

_src_wgmma_m64n64k32_e4m3_ss = _cuda_variant(_src_wgmma_m64n64k16_f16_tb, (
(''': "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''', ''': "l"(da), "l"(db), "r"(scale_d));
'''),
('''"{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\\n}\\n"
''', '''"%32, %33, p, 1, 1;\\n}\\n"
'''),
('''"{\\n"
 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
''', '''"{\\n.reg .pred p;\\nsetp.ne.b32 p, %34, 0;\\n"
 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
'''),
('''__device__ __forceinline__ void wgmma_m64n64k16_f16_tb(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint64_t desc) {
''', '''__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
'''),
))

_src_wgmma_m64n64k32_e4m3_ss_z = ('''__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\\n.reg .pred p;\\nsetp.ne.b32 p, %34, 0;\\n"
''' + _dd_blk109 + '''"%32, %33, p, 1, 1;\\n}\\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
"=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
"=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
"=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
: "l"(da), "l"(db), "r"(0));
#endif
}
''')

_src_BF16_KERNEL = '''#define BF16_KERNEL(M, N) \\
extern "C" __global__ void __launch_bounds__(256, 1) router_bf16_m##M##_n##N(const uint4* x, int T, const uint4* wf, \\
float* part) { bf16_part<M, N>(x, T, wf, part); }
BF16_KERNEL(1, 1) BF16_KERNEL(1, 2) BF16_KERNEL(2, 2) BF16_KERNEL(2, 4) BF16_KERNEL(2, 8)
extern "C" __global__ void __launch_bounds__(256) route_rows(const float* __restrict__ part, int T,
const float* __restrict__ bias, int* __restrict__ ids,
float* __restrict__ tw) {
__shared__ float s_key[256], s_sc[256];
const int t = blockIdx.x, e = threadIdx.x;
float v[32];
#pragma unroll
for (int k = 0; k < 32; ++k) v[k] = part[((size_t)k * T + t) * 256 + e];
float l = 0.f;
#pragma unroll
for (int k = 0; k < 32; ++k) l += v[k];
const float sc = sigm(l);
s_sc[e] = sc;
s_key[e] = sc + bias[e];
__syncthreads();
if (e < 32) top8_row(s_key, s_sc, e, ids + (size_t)t * 8, tw + (size_t)t * 8);
}
'''

_src_ldg_stream_f4_ba10 = ('''#if F8_TS
#define F8_STAMP(i, k) do { if (fa_ts) fa_ts[(size_t)(i) * 8 + (k)] = smallm2_gtime(); } while (0)
#else
#define F8_STAMP(i, k) do { } while (0)
#endif
#define F8_POOL_CTAS 128
#if F8_R1
#define F8_RCTAS 1 // one route CTA: all 8 tokens, ids handed to route_kernel in shared memory
#define F8_LDID(p) (*(p))
#define F8_RKOFF 20480
#else
#define F8_RCTAS 4 // route CTA r: tokens 2r, 2r+1; CTA 3 runs route_kernel (ids re-read from L2)
#define F8_LDID(p) __ldcg(p)
#define F8_RKOFF 4096
#endif
#define F8_ROFF 16384
#define F8_RBYTES (F8_RW == 8 ? 90112 : 131072)
typedef unsigned int u32;
#define FULL 0xffffffffu
#define RMULT 0.1767766952966369f
''' + _cuda_ldg_stream_f4 + '''
''')

_src_qkv5_decode = _cuda_variant(_cuda_rename(_src_qkv16_decode, (('M32xQFmt', 'SmFmt'), ('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec', 'qs_literal_owner5_decode5_dec'))), (
('''IFD void qs_literal_owner5_decode5_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
''', '''SMD void qs_literal_owner5_decode5_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
'''),
('''template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };
''', ''),
))

_src_m16_decode = _cuda_variant(_cuda_rename(_src_qkv5_decode, (('SmFmt', 'M32Fmt'), ('qs_literal_owner5_decode5_dec', 'm16trace_59fcb5b72994_dec'))), (
('''SMD void m16trace_59fcb5b72994_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
''', '''M32D void m16trace_59fcb5b72994_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
'''),
))

_src_vjr_build_3588 = '''#ifndef OKC_PROF
#define OKC_PROF 0
#endif
#if OKC_PROF
#define PROF_INIT long long _pt = clock64(); long long _pa[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define PROF_MARK(k) do { const long long _t = clock64(); _pa[k] += _t - _pt; _pt = _t; } while (0)
#define PROF_TILE (_pa[7] += 1)
#define PROF_DUMP do { if (p.dbg && lane == 0) { \\
const int _w = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * (blockDim.x / 32) + warp; \\
for (int _k = 0; _k < 8; ++_k) atomicAdd(reinterpret_cast<unsigned long long*>(p.dbg + 65536 + _w * 8 + _k), \\
(unsigned long long)_pa[_k]); } } while (0)
#else
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
#endif
__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
#endif
}
'''

_src_cpssm_decode = _cuda_variant(_src_qkv5_decode, (
('''8);
qs_literal_owner5_decode5_dec''', '''8);
dd_cap2_b_cpssm_dec'''),
('''4);
qs_literal_owner5_decode5_dec''', '''4);
dd_cap2_b_cpssm_dec'''),
(''');
qs_literal_owner5_decode5_dec''', ''');
dd_cap2_b_cpssm_dec'''),
('''
qs_literal_owner5_decode5_dec''', '''
dd_cap2_b_cpssm_dec'''),
('h < SmFmt', 'h < CpsSmFmt'),
(' SmFmt', ' CpsSmFmt'),
('SMD void qs_literal_owner5_decode5_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt', 'CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt'),
))

_src_hyb_tma_begin1 = '''template<int MODE>
__device__ __forceinline__ void hyb_tma_begin1(char* sm,const uint4* wp) {
const u64* ctx=(const u64*)(sm+NTL_WORK+8);
const u32 bar=(u32)ctx[6];
if(threadIdx.x==0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar+8) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if(threadIdx.x==0) {
const u64 wd=ctx[MODE==1?0:2],sd=ctx[MODE==1?1:3];
const int tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
#pragma unroll
for(int stage=0;stage<2;++stage) {
const u32 bb=bar+stage*8;
asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
hyb_linear_packet1((u32)__cvta_generic_to_shared(sm+HYB_BMAX1+stage*17920),wd,tile0,stage,bb);
}
}
}
'''

_src_c2_tma_begin = _cuda_variant(_src_hyb_tma_begin1, (
('''hyb_linear_packet1((u32)__cvta_generic_to_shared(sm+HYB_BMAX1+stage*17920),wd,tile0,stage,bb);
''', '''c2_linear_packet((u32)__cvta_generic_to_shared(sm+16384+stage*17920),wd,tile0,stage,bb);
'''),
('''__device__ __forceinline__ void hyb_tma_begin1(char* sm,const uint4* wp) {
const u64* ctx=(const u64*)(sm+NTL_WORK+8);
''', '''__device__ __forceinline__ void c2_tma_begin(char* sm,const uint4* wp) {
const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
'''),
))

_src_c2_tma_begin_ca8c = _cuda_variant(_src_c2_tma_begin, (
('''asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
c2_linear_packet((u32)__cvta_generic_to_shared(sm+16384+stage*17920),wd,tile0,stage,bb);
''', '''asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],8960;" :: "r"(bb) : "memory");
c2_linear_packet((u32)__cvta_generic_to_shared(sm+NTL_BMAX+stage*8960),wd,tile0,stage,bb);
'''),
('''const u64 wd=ctx[MODE==1?0:2],sd=ctx[MODE==1?1:3];
''', '''const u64 wd=ctx[MODE==1?1:3],sd=ctx[MODE==1?1:3];
'''),
('''const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
''', '''const u64* ctx=(const u64*)(sm+NTL_WORK+8);
'''),
))

_src_f1_router_smem = ('''__device__ __noinline__ void f1_router_smem(float* part, const unsigned char* smem, int tid, int warp, int lane, int c) {
asm volatile("cp.async.wait_group 0;" ::: "memory");
const float4* Ws = reinterpret_cast<const float4*>(smem + F1_ROFF) + tid;
const float4* Xs = Ws + 4096;
float a = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float4 wv = Ws[j * 1024], xv = Xs[j * 1024];
a = fmaf(wv.x, xv.x, a);
a = fmaf(wv.y, xv.y, a);
a = fmaf(wv.z, xv.z, a);
a = fmaf(wv.w, xv.w, a);
''' + _dd_blk143 + '''if (lane == 0) part[(size_t)((c >> 6) * 8 + 4 * (c & 1) + (warp & 3)) * 256 + f1_e(c, warp)] = a;
if (warp != 0) asm volatile("bar.arrive 1, 1024;" ::: "memory");
}
''')

_src_f16_ld_rlx = ('''__device__ __forceinline__ unsigned f16_ld_rlx(const unsigned* p) {
''' + _dd_blk081 + '''// F16_LIGHT: relaxed polls (no L1 invalidation per poll), then one fence.sc.gpu (acquire pattern: relaxed load that
__device__ __forceinline__ void f16_spin(const unsigned* p, unsigned want) {
#if F16_LIGHT
if (f16_ld_rlx(p) != want) {
const uint64_t t0 = dd_cap2_b_cpssm_gtime();
while (f16_ld_rlx(p) != want) {
__nanosleep(32);
if (dd_cap2_b_cpssm_gtime() - t0 > 2000000000ull) __trap();
}
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
if (f16_ld_acq(p) == want) return;
const uint64_t t0 = dd_cap2_b_cpssm_gtime();
while (f16_ld_acq(p) != want) {
__nanosleep(64);
if (dd_cap2_b_cpssm_gtime() - t0 > 2000000000ull) __trap();
}
#endif
}
''')

_src_m32x_q_dec = _cuda_variant(_cuda_rename(_src_qkv5_dec, (('qs_literal_owner5_decode5_prmt', 'm32x_q_prmt'), ('qs_literal_owner5_decode5_dec_old', 'm32x_q_dec_old'))), (
('''a[q] = qs_literal_owner5_decode5_mul(qs_literal_owner5_decode5_mask_bias(a[q]), T0);
''', '''a[q] = m32x_q_mul(m32x_q_mask_bias(a[q]), T0);
'''),
('''for (int q = 0; q < 4; ++q) a[q] = qs_literal_owner5_decode5_mul(a[q], T0);
''', '''for (int q = 0; q < 4; ++q) a[q] = m32x_q_mul(a[q], T0);
'''),
('''SMD void qs_literal_owner5_decode5_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''', '''IFD void m32x_q_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
'''),
))

_src_o32_map = '''using OLEncode=decltype(&cuTensorMapEncodeTiled);
int r3_o32_o_direct_a_ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
'''

_src_smallm2_decode = _cuda_variant(_cuda_rename(_src_qkv5_decode, (('SmFmt', 'Smallm2Fmt'), ('qs_literal_owner5_decode5_dec', 'smallm2_dec'))), (
('''SMD void smallm2_decode(const int4 (&w)[Smallm2Fmt<FMT>::NL], uint32_t (&A)[Smallm2Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
''', '''SMALLM2D void smallm2_decode(const int4 (&w)[Smallm2Fmt<FMT>::NL], uint32_t (&A)[Smallm2Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
'''),
))

_src_v18d_native_decode = _cuda_variant(_src_pool32_decode, (
('''8);
 r3_pool32_pooler_d9_cap2_a_m32x_dec''', '''8);
v18d_native_dec'''),
('''4);
 r3_pool32_pooler_d9_cap2_a_m32x_dec''', '''4);
v18d_native_dec'''),
(''');
 r3_pool32_pooler_d9_cap2_a_m32x_dec''', ''');
v18d_native_dec'''),
('''
 r3_pool32_pooler_d9_cap2_a_m32x_dec''', '''
v18d_native_dec'''),
('h < M32xFmt', 'h < SmFmt'),
(' M32xFmt', ' SmFmt'),
('IFD void r3_pool32_pooler_d9_cap2_a_m32x_decode(const int4 (&w)[M32xFmt<FMT>::NL], uint32_t (&A)[M32xFmt', 'SMD void v18d_native_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt'),
))

_src_f1_launch = '''int f1_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, int64_t part, int64_t cnt, int64_t w32, int64_t x32,
int64_t bias, int64_t ids, int64_t tw, int64_t rflag, int64_t ts, int ncons) {
F1Args f1a;
f1a.ncons = (unsigned)ncons;
f1a.part = reinterpret_cast<float*>(part);
f1a.cnt = reinterpret_cast<unsigned*>(cnt);
f1a.w32 = reinterpret_cast<const float*>(w32);
f1a.x32 = reinterpret_cast<const float*>(x32);
f1a.bias = reinterpret_cast<const float*>(bias);
f1a.ids = reinterpret_cast<int*>(ids);
f1a.tw = reinterpret_cast<float*>(tw);
f1a.rflag = reinterpret_cast<unsigned*>(rflag);
f1a.ts = reinterpret_cast<unsigned long long*>(ts);
switch (inst) {
@@CASES@@
default: return -99;
}
}
'''

_src_ol_map = _cuda_variant(_src_o32_map, (
('''int r3_o32_o_direct_a_ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
''', '''int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
'''),
))

_src_rl_map = _cuda_variant(_src_ol_map, (
('''int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
''', '''int rl_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
'''),
))

_src_m32x_q_decode = _cuda_variant(_src_qkv16_decode, (
('''8);
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec''', '''8);
m32x_q_dec'''),
('''4);
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec''', '''4);
m32x_q_dec'''),
(''');
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec''', ''');
m32x_q_dec'''),
('''
r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec''', '''
m32x_q_dec'''),
('''> struct M32xQFmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_decode''', '''int FMT>
IFD void m32x_q_decode'''),
))

_src_vjr_build_2dcd = '''constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;
struct Params {
const __nv_bfloat16* qkv;
 const int* seq_lens;
 const int64_t* cache_loc;
uint8_t* k_cache;
uint8_t* v_cache;
 const int* page_table;
const float* k_scale;
const float* v_scale;
const float* inv_freq;
__nv_bfloat16* out;
float* ws_acc;
float* ws_l;
int* ws_cnt;
 int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
long long* dbg;
int cs, ncl;
float* scratch;
int* bar;
int ld_qkv, row_bytes;
float scale_log2;
int tma;
int coop;
int lp;
int lrb;
int off32;
int w0;
int resident;
unsigned ns_magic;
int unev;
int pdlf;
CUtensorMap tk, tv;
CUtensorMap tpt;
};
'''

_src_config_of = '''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <vector>
#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)
using Config = std::array<int64_t, 9>;
Config config_of(const cublasLtMatmulAlgo_t& a) {
Config c{};
for (int i = 0; i < 9; ++i) {
size_t written = 0;
if (i >= 7) {
uint16_t value = 0;
cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
&value, sizeof(value), &written);
c[i] = value;
} else {
uint32_t value = 0;
cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
&value, sizeof(value), &written);
c[i] = value;
}
}
return c;
}
'''

_src_fd32p_decode = _cuda_rename(_src_m32x_q_decode, (('M32xQFmt', 'M32xFmt'), ('m32x_q_dec', 'fd32p_dec')))

_src_v18s_decode = _cuda_variant(_cuda_rename(_src_qkv5_decode, (('SmFmt', 'Sm3Fmt'), ('qs_literal_owner5_decode5_dec', 'v18s_dec'))), (
('''SMD void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
''', '''SM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
'''),
))

_src_ws_patch_ni = ('''template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
SM& S = *Sp;
''' + _dd_blk002 + '''}
''')

_src_ord_key = '''__device__ __forceinline__ u32 ord_key(float f) {
const u32 u = __float_as_uint(f);
return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ int top8_keys(u32 (&k)[8], int lane) {
int mine = 0;
#pragma unroll
for (int r = 0; r < 8; ++r) {
const u32 m01 = max(k[0], k[1]), m23 = max(k[2], k[3]), m45 = max(k[4], k[5]), m67 = max(k[6], k[7]);
const u32 lm = max(max(m01, m23), max(m45, m67));
const u32 m = __reduce_max_sync(FULL, lm);
u32 cand = 0xffffu;
#pragma unroll
for (int i = 7; i >= 0; --i)
if (k[i] == m) cand = (u32)(lane + 32 * i);
const u32 sel = __reduce_min_sync(FULL, cand);
#pragma unroll
for (int i = 0; i < 8; ++i)
if ((u32)(lane + 32 * i) == sel) k[i] = 0u;
if (lane == r) mine = (int)sel;
}
return mine;
}
'''

_src_qkv16_dec_old = _source_qkv16_names('''IFD void qkv16_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
const uint32_t cm = C & 0x77777777u;
const uint32_t hlo = qkv16_prmt(T0, T1, cm);
const uint32_t hhi = qkv16_prmt(T0, T1, cm >> 16);
a[0] = qkv16_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
a[1] = qkv16_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
a[2] = qkv16_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
a[3] = qkv16_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
''')

_src_PYBIND11_MODULE = '''PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("version", []() { return cublasLtGetVersion(); });
pybind11::class_<LtContext, std::shared_ptr<LtContext>>(m, "Context")
.def(pybind11::init<torch::Tensor>());
pybind11::class_<LtPlan, std::shared_ptr<LtPlan>>(m, "Plan")
.def(pybind11::init<std::shared_ptr<LtContext>, torch::Tensor, int, int, int, int, int>())
.def("enumerate", &LtPlan::enumerate).def("expand", &LtPlan::expand)
.def("metadata", &LtPlan::metadata).def("restore", &LtPlan::restore).def("run", &LtPlan::run)
.def_readonly("checked", &LtPlan::checked).def_readonly("heuristic_count", &LtPlan::heuristic_count)
.def_readonly("diagnostics", &LtPlan::diagnostics)
.def_readonly("id_count", &LtPlan::id_count);
}
'''

_src_cl_gid = '''__device__ __forceinline__ int cl_gid(const Params& p) {
return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");
#else
__syncthreads();
if (threadIdx.x == 0) {
int* bar = p.bar + cl_gid(p);
__threadfence();
atomicAdd(bar, 1);
const int target = phase * p.cs;
SPIN_T0;
while (true) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(bar));
if (v >= target) break;
SPIN_CHECK;
}
__threadfence();
}
__syncthreads();
#endif
}
'''

_src_STAGE_MAX_28bd = '''#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 1
#define NSTAGE 2
#if NTMAX_ == 1
#define C2_NWARPS 4
#undef MINB_
#define MINB_ 4
#undef KS_ALL
#define KS_ALL 0
#else
#define C2_NWARPS 8
#endif
#define CH 8
#define STAGE_MAX (NTMAX_ == 1 ? 26112 : (CH * 4096))
#ifndef PF_GROUPS
#define PF_GROUPS 2
#endif
#ifndef FC_ON
#define FC_ON 1
#endif
template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}
'''

_src_cvt2h = '''__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
uint32_t d;
asm("{\\n\\t.reg .b16 t;\\n\\tmov.b32 {_, t}, %1;\\n\\tcvt.rn.f16x2.e4m3x2 %0, t;\\n\\t}" : "=r"(d) : "r"(x));
return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
uint32_t d;
asm("{\\n\\t.reg .b16 t;\\n\\tmov.b32 {t, _}, %1;\\n\\tcvt.rn.f16x2.e4m3x2 %0, t;\\n\\t}" : "=r"(d) : "r"(x));
return d;
#else
const uint32_t h = prmt(x, 0u, 0x7170);
const uint32_t bits = ((h & 0x007f007fu) << 7) | ((h & 0x00800080u) << 8);
__half2 v = *reinterpret_cast<const __half2*>(&bits);
v = __hmul2(v, __floats2half2_rn(256.f, 256.f));
return *reinterpret_cast<uint32_t*>(&v);
#endif
}
'''

_src_ROUTER = ('''extern "C" __global__ void __launch_bounds__(256) route_rows_cat_base(const float* __restrict__ pc, int ld, int off, int T,
''' + _dd_blk096 + '''u32 k[8];
#pragma unroll
for (int i = 0; i < 8; ++i) k[i] = ord_key(sigm(row[lane + 32 * i] + row[256 + lane + 32 * i]) + bias[lane + 32 * i]);
const int mine = top8_keys(k, lane);
const float s = (lane < 8) ? sigm(row[mine] + row[256 + mine]) : 0.f;
write_top8(mine, s, lane, ids + (size_t)t * 8, tw + (size_t)t * 8);
}
''')

_src_pool32_dec_old = _source_pool32_names('''IFD void pool32_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
const uint32_t cm = C & 0x77777777u;
 const uint32_t hlo = pool32_prmt(T0, T1, cm);
 const uint32_t hhi = pool32_prmt(T0, T1, cm >> 16);
 a[0] = pool32_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
 a[1] = pool32_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
 a[2] = pool32_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
 a[3] = pool32_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
''')

_src_st1_bulk8k = '''__device__ __forceinline__ void st1_bulk8k(u32* dst, const void* src, unsigned long long* b, u32 phase) {
const u32 bb=(u32)__cvta_generic_to_shared(b);
if(threadIdx.x==0) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;" :: "r"(bb) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];"
:: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src), "r"(bb) : "memory");
}
u32 ok=0;
while(!ok) asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\nselp.u32 %0,1,0,p;\\n}" : "=r"(ok) : "r"(bb), "r"(phase) : "memory");
}
'''

_src_qkv16_dec = _source_qkv16_names(('''IFD void qkv16_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''' + _dd_blk018 + '''a[0] = qkv16_prmt(L0, low_high, 0x5140u);
a[1] = qkv16_prmt(L0, low_high, 0x7362u);
a[2] = qkv16_prmt(L1, high_high, 0x5140u);
a[3] = qkv16_prmt(L1, high_high, 0x7362u);
}
'''))

_src_qkv5_dec_old = _cuda_variant(_cuda_rename(_src_qkv16_dec_old, (('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_prmt', 'qs_literal_owner5_decode5_prmt'),)), (
('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''', '''SMD void qs_literal_owner5_decode5_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
'''),
))

_src_f1_route_acquire = '''__device__ __forceinline__ void f1_route_acquire(unsigned* f) {
#if F1_ACQ
if (threadIdx.x == 0) {
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
if (!v) {
unsigned long long t0, t1;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
do {
__nanosleep(32);
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
if (t1 - t0 > 2000000000ull) __trap();
} while (!v);
}
asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(f + 1), "r"(1u) : "memory");
}
__syncthreads();
#endif
}
'''

_src_fd32_gtime = ('''__device__ __forceinline__ uint64_t fd32_gtime() {
''' + _dd_blk025 + '''__device__ __forceinline__ void fd32_spin(const unsigned* p, unsigned want) {
#if FD32_SYNC
if (fd32_ld_rlx(p) < want) {
const uint64_t t0 = fd32_gtime();
while (fd32_ld_rlx(p) < want) {
__nanosleep(32);
if (fd32_gtime() - t0 > 2000000000ull) __trap();
}
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
if (fd32_ld_acq(p) >= want) return;
const uint64_t t0 = fd32_gtime();
while (fd32_ld_acq(p) < want) {
__nanosleep(64);
if (fd32_gtime() - t0 > 2000000000ull) __trap();
}
#endif
}
''')

_src_STAGE_MAX = _cuda_variant(_src_STAGE_MAX_28bd, (
('''N 1
#endif
''', '''N 1
#endif
#ifndef P2_LEAD
#define P2_LEAD 3
#endif
#define P2_PAIRBIT (1 << 30)
'''),
('''#define STAGE_MAX (NTMAX_ == 1 ? 26112 : (CH * 4096))
''', '''#define STAGE_MAX (CH * 4096)
'''),
('''#if NTMAX_ == 1
#define C2_NWARPS 4
#undef MINB_
#define MINB_ 4
#undef KS_ALL
#define KS_ALL 0
#else
#define C2_NWARPS 8
#endif
''', ''),
))

_src_cluster_stage_gate = '''template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
constexpr int NT = Cfg<L, false>::NT;
constexpr int STAGES = Cfg<L, false>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
for (int e = threadIdx.x; e < RPC * 8; e += NT) {
const int rl = e >> 3, ch = e & 7;
const int row = row0 + rl, j = row >> 4, hh = row & 15;
cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
}
}
'''

_src_mma_fp8 = '''__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
asm volatile(
"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
mma_f16(c, cvt2(a0), cvt2(a1), cvt2(a0 >> 16), cvt2(a1 >> 16), cvt2(b0), cvt2(b0 >> 16));
mma_f16(c, cvt2(a2), cvt2(a3), cvt2(a2 >> 16), cvt2(a3 >> 16), cvt2(b1), cvt2(b1 >> 16));
#endif
}
'''

_src_cl_ld4 = ('''__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
''' + _dd_blk131 + '''float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
return v;
#else
const float* g = p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats;
return __ldcg(reinterpret_cast<const float4*>(g));
#endif
}
''')

_src_fld = '''__device__ __forceinline__ uint32_t& fld(uint4& u, int r) { return r == 0 ? u.x : r == 1 ? u.y : r == 2 ? u.z : u.w; }
__device__ __forceinline__ void patch(uint4 (&a)[4], uint32_t entry, int wq, int lane) {
const uint32_t pos = entry & 0xFFF, ex = entry >> 12, pid = pos >> 3, wi = pos & 7;
const int sh = 16 * (wi & 1);
const uint32_t clr = ~(0x7F80u << sh), val = (ex << 7) << sh;
#pragma unroll
for (int h = 0; h < 4; ++h) {
if (pid == (uint32_t)((h * 4 + wq) * 32 + lane)) {
#pragma unroll
for (int r = 0; r < 4; ++r) {
if ((int)(wi >> 1) == r) fld(a[h], r) = (fld(a[h], r) & clr) | val;
}
}
}
}
'''

_src_mbar_wait_dbg = '''#ifdef OKG_DBG
__device__ int g_dbgn = 0;
__device__ int g_dbg[64][8];
__device__ __forceinline__ void mbar_wait_dbg(uint32_t bar, uint32_t parity, int tag, int it) {
uint32_t ok = 0;
for (long long i = 0; i < 20000000ll && !ok; ++i) {
asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\nselp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
}
if (!ok) { int i = atomicAdd(&g_dbgn, 1); if (i < 64) { g_dbg[i][0] = tag; g_dbg[i][1] = it; g_dbg[i][2] = blockIdx.x; g_dbg[i][3] = threadIdx.x; g_dbg[i][4] = parity; } asm volatile("exit;"); }
}
'''

_src_m16_dec = _cuda_variant(_cuda_rename(_src_qkv16_dec_old, (('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_prmt', 'm16trace_59fcb5b72994_prmt'),)), (
('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''', '''M32D void m16trace_59fcb5b72994_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
'''),
))

_src_pool32_dec = _source_pool32_names(('''IFD void pool32_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''' + _dd_blk018 + ''' a[0] = pool32_prmt(L0, low_high, 0x5140u);
 a[1] = pool32_prmt(L0, low_high, 0x7362u);
 a[2] = pool32_prmt(L1, high_high, 0x5140u);
 a[3] = pool32_prmt(L1, high_high, 0x7362u);
}
'''))

_src_qkv5_launch = _source_qkv5_names('''int qkv5_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query) {
switch (inst) {
case 0: return qkv5_launch_t<1, 1, 1, 2, 5, 0, 256, 0, 2304, 8192, 1, 4, 8, 4>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
case 1: return qkv5_launch_t<1, 1, 1, 2, 5, 0, 256, 8, 2304, 8192, 1, 4, 8, 4>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
default: return -99;
}
}
''')

_src_qkv16_launch = _source_qkv16_names('''int qkv16_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query) {
switch (inst) {
case 0:return qkv16_launch_t<1,2,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1:return qkv16_launch_t<0,2,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
default: return -99;
}
}
''')

_src_pack_h2 = '''__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
#if OKC_P8EMU
{
uint16_t q8;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q8) : "f"(ex2(lo)), "f"(ex2(hi)));
uint32_t h;
asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(q8));
return h;
}
#endif
#if OKC_EXH2
uint32_t x = pack_h2(lo, hi), y;
asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
return y;
#else
return pack_h2(ex2(lo), ex2(hi));
#endif
}
'''

_src_F8_ES = '''#define F8_EW 0
#define F8_EX 65536
#define F8_ES (65536 + 16384)
__device__ __forceinline__ void f8_issue_we(const float* __restrict__ w32, unsigned char* sr, int tid, int c) {
const int w = c & 7, ks = (c >> 3) & 1, eq = c >> 4;
const float* src = w32 + (size_t)(eq * 32) * 8192 + ks * 4096 + 128 * w;
float4* dst = reinterpret_cast<float4*>(sr + F8_EW);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int L = tid + 1024 * i, e = L >> 7, kk = L & 127;
cp16(dst + e * 128 + (kk ^ e), src + (size_t)e * 8192 + (kk >> 5) * 1024 + 4 * (kk & 31), 16);
}
cp_commit();
}
'''

_src_csync = '''template <bool WS, int NT>
__device__ __forceinline__ void csync() {
if constexpr (WS) asm volatile("bar.sync 1, %0;\\n" ::"n"(NT) : "memory");
else __syncthreads();
}
__device__ __forceinline__ void tma_row(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n"
::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
#endif
}
'''

_src_ldg_stream_f4_625c = ('''#if F16_TS
#define F16_STAMP(i, k) do { if (fa_ts) fa_ts[(size_t)(i) * 8 + (k)] = dd_cap2_b_cpssm_gtime(); } while (0)
#else
#define F16_STAMP(i, k) do { } while (0)
#endif
#define F16_POOL_CTAS 256
#define F16_RCTAS 8
#define F16_ABYTES (32768 - 8192)
typedef unsigned int u32;
#define FULL 0xffffffffu
#define RMULT 0.1767766952966369f
''' + _cuda_ldg_stream_f4 + '''
''')

_src_pool32_launch = _source_pool32_names('''int pool32_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query) {
switch (inst) {
case 0:return pool32_launch_t<1,4,2,1,0,512,512,0,4096,8192,1,16,8,1,7,1,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1:return pool32_launch_t<0,4,2,1,0,512,512,0,4096,8192,1,16,8,1,7,1,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
 default: return -99;
}
}
''')

_src_ex2_e4m3x4_h = '''__device__ __forceinline__ uint32_t ex2_e4m3x4_h(float x0, float x1, float x2, float x3) {
uint32_t a, b, ea, eb;
asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(a) : "f"(x0), "f"(x1));
asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(b) : "f"(x2), "f"(x3));
asm("ex2.approx.f16x2 %0, %1;" : "=r"(ea) : "r"(a));
asm("ex2.approx.f16x2 %0, %1;" : "=r"(eb) : "r"(b));
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(ea));
asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(eb));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
'''

_src_e4m3x4f = '''__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
#if OKC_PACK4
uint32_t r;
asm("{\\n.reg .b16 l, h;\\n"
"cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\\n"
"cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\\n"
"mov.b32 %0, {l, h};\\n}"
: "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
return r;
#else
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
return (uint32_t)lo | ((uint32_t)hi << 16);
#endif
}
'''

_src_gtime = '''__device__ __forceinline__ long long gtime() {
long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
return t;
}
#define DBG(k) \\
if (OKC_DBGON && p.dbg && threadIdx.x == 0) \\
p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
'''

_src_fd32_issue_x = '''template <int NTH>
__device__ __forceinline__ void fd32_issue_x(const void* x, unsigned char* sx, int tid) {
const int kg = fd32_ctaid() & (FD32_KG - 1);
const uint4* src = reinterpret_cast<const uint4*>(x) + kg * FD32_KL * 32;
uint4* dst = reinterpret_cast<uint4*>(sx);
#pragma unroll
for (int j = 0; j < FD32_KL * 1024 / NTH; ++j) {
const int i = tid + NTH * j, tok = i >> (5 + FD32_KLS), v = i & ((32 << FD32_KLS) - 1), kl = v >> 5, u = v & 31;
cp16(dst + kl * 1024 + tok * 32 + (u ^ (tok & 7)), src + (size_t)tok * 1024 + v, 16);
}
}
'''

_src_ldg_stream_f4 = (('''#if F1_TS
''' + _dd_blk106 + '''typedef unsigned int u32;
#define FULL 0xffffffffu
#define RMULT 0.1767766952966369f
''') + _cuda_ldg_stream_f4 + '''
''')

_src_LIVE_ST1_SOURCE_2457 = '''extern "C" __global__ __launch_bounds__(256,2) void st_gemm1n_f1(
const uint4* W,const u16* S,const u16* X,float* Y,const int* ids,int M,const int* ls_ptr,int lc,const float* gs,const u16* nw,float* ss,const u16* wpe,unsigned* f1flag) {
stp_launch();
__shared__ __align__(16) u32 sx[2048];__shared__ float partial[256];
const int ls_v=*ls_ptr;
__shared__ __align__(8) unsigned long long st1_xbar;
st1_bar_init(&st1_xbar);
f1_route_acquire(f1flag);
st_work<1,1>(W,S,X,(u16*)Y,ids,ls_v,lc,gs,nw,ss,sx,partial,wpe,&st1_xbar);
}
'''

_src_o32_wait = '''OD void r3_o32_o_direct_a_ol_wait(uint32_t b,int ph) {

  asm volatile("{ .reg .pred ready, expired; .reg .b64 start, now, elapsed;\\n"
    "mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\\n"
    "mov.u64 start, %%globaltimer;\\n"
    "WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\\n"
    "mov.u64 now, %%globaltimer; sub.u64 elapsed,now,start;\\n"
    "setp.gt.u64 expired,elapsed,20000000; @expired trap; bra WAIT;\\n"
    "DONE: }" :: "r"(b), "r"(ph) : "memory");

}
'''

_src_m16_launch = '''int m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query) {
switch (inst) {
case 0: return m16trace_59fcb5b72994_launch_t<1,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1: return m16trace_59fcb5b72994_launch_t<0,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
 default: return -99;
}
}
'''

_src_ldx = ('''__device__ __forceinline__ uint4 ldx(const uint4* p) {
uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
''' + _dd_blk057 + '''''')

_src_cpssm_dec = ('''CPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''' + _dd_blk018 + '''a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);
a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);
a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);
a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);
}
''')

_src_get_encode = '''} // namespace okg
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
static EncodeFn fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
void* p = nullptr;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
fn = (EncodeFn)p;
}
return fn;
}
'''

_src_qkv5_prmt = ('''SMD uint32_t qs_literal_owner5_decode5_prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
SMD void qs_literal_owner5_decode5_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''' + _dd_blk098 + '''''')

_src_smallm2_dec = _cuda_variant(_cuda_rename(_src_qkv16_dec_old, (('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_prmt', 'smallm2_prmt'),)), (
('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''', '''SMALLM2D void smallm2_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
'''),
))

_src_cl_ld1 = ('''__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
''' + _dd_blk131 + '''float v;
asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
return v;
#else
return __ldcg(p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats);
#endif
}
''')

_src_lds128s_1f6a = (_cuda_lds128s + ('''
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
''' + _dd_blk144 + ''' "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
return d;
}
'''))

_src_qkv16_gtime = _source_qkv16_names(('''IFD uint64_t qkv16_gtime() {
''' + _dd_blk025 + '''IFD void qkv16_wait_bar(uint32_t bar) {
if (qkv16_mbar_try(bar)) return;
const uint64_t t0 = qkv16_gtime();
while (!qkv16_mbar_try(bar))
if (qkv16_gtime() - t0 > 20000000ull) __trap();
}
'''))

_src_LIVE_ST1_SOURCE_0f11 = '''extern "C" __global__ __launch_bounds__(256,2) void st_gemm2_f1(
const uint4* W,const u16* S,const u16* X,float* Y,const int* ids,int M,const int* ls_ptr,int lc,const float* gs,const u16* nw,float* ss,unsigned* f1flag) {
stp_launch();
__shared__ u32 sx[2048];__shared__ float partial[256];
const int ls_v=*ls_ptr;
__shared__ __align__(8) unsigned long long st1_xbar;
st1_bar_init(&st1_xbar);
f1_route_acquire(f1flag);
st_work<2>(W,S,X,(u16*)Y,ids,ls_v,lc,gs,nw,ss,sx,partial,nullptr,&st1_xbar);
}
'''

_src_m16_prmt = _cuda_variant(_src_qkv5_prmt, (
('''SMD void qs_literal_owner5_decode5_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''', '''M32D void m16trace_59fcb5b72994_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
'''),
('''SMD uint32_t qs_literal_owner5_decode5_prmt(uint32_t a, uint32_t b, uint32_t s) {
''', '''M32D uint32_t m16trace_59fcb5b72994_prmt(uint32_t a, uint32_t b, uint32_t s) {
'''),
))

_src_red_init = '''#ifndef RED_MB
#define RED_MB 1
#endif
template <int C, int NT>
struct Red {
float slots[2][C * (NT / 32)];
u64 bar[2];
};
template <int C, int NT>
__device__ __forceinline__ void red_init(Red<C, NT>& r) {
if constexpr (C > 1) {
constexpr int W = NT / 32;
if (RED_MB && threadIdx.x == 0) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
mb_init(&r.bar[k], W);
mb_expect_tx(&r.bar[k], (C - 1) * W * 4);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
cl_arrive_relaxed();
}
}
'''

_src_proj_def = '''void proj_def(torch::Tensor x, torch::Tensor wpack, torch::Tensor out, torch::Tensor side, torch::Tensor soff,
int64_t n_tiles, int64_t S, int64_t kc, int64_t nt, int64_t stages) {
#define CASED(NT_, ST_, S_) \\
if (nt == NT_ && stages == ST_ && S == S_) { launch<NT_, ST_, S_, true, true>(x, wpack, out, n_tiles, kc, side.data_ptr(), soff.data_ptr()); return; }
CASED(16, 14, 1) CASED(16, 14, 2) CASED(32, 12, 1) CASED(32, 12, 2)
#undef CASED
TORCH_CHECK(false, "unsupported deferred config");
}
'''

_src_rowk_k3 = '''// st_gemm1 with rowk_k3 (pre-expert norm) fused into its activation staging: X = pooler output p, wpe = 1+pre_expert_norm.
extern "C" __global__ __launch_bounds__(256,2) void st_gemm1n(
const uint4* W,const u16* S,const u16* X,float* Y,const int* ids,int M,const int* ls_ptr,int lc,const float* gs,const u16* nw,float* ss,const u16* wpe) {
stp_launch();
__shared__ __align__(16) u32 sx[2048];__shared__ float partial[128];
st_work<1,1>(W,S,X,(u16*)Y,ids,*ls_ptr,lc,gs,nw,ss,sx,partial,wpe);
}
'''

_src_m32x_q_dec_old = '''IFD void m32x_q_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
const uint32_t cm = C & 0x77777777u;
const uint32_t hlo = m32x_q_prmt(T0, T1, cm);
const uint32_t hhi = m32x_q_prmt(T0, T1, cm >> 16);
a[0] = m32x_q_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
a[1] = m32x_q_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
a[2] = m32x_q_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
a[3] = m32x_q_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
'''

_src_run = '''template <int N, int O>
struct RS {
static __device__ __forceinline__ void run(float* v, int lane) {
if constexpr (O == 0) {
} else if constexpr (N >= 2) {
const bool up = (lane & O) != 0;
#pragma unroll
for (int i = 0; i < N / 2; ++i) {
const float send = up ? v[i] : v[i + N / 2];
const float keep = up ? v[i + N / 2] : v[i];
v[i] = keep + __shfl_xor_sync(FULL, send, O);
}
RS<N / 2, O / 2>::run(v, lane);
} else {
v[0] += __shfl_xor_sync(FULL, v[0], O);
RS<1, O / 2>::run(v, lane);
}
}
};
'''

_src_patch = '''__device__ __forceinline__ void patch(uint4 (&a)[4], uint32_t entry, uint32_t key) {
const uint32_t pid = (entry & 0xFFF) >> 3;
if ((pid & 127u) == key) {
const uint32_t wi = entry & 7, ex = entry >> 12;
const int sh = 16 * (wi & 1);
const uint32_t clr = ~(0x7F80u << sh), val = (ex << 7) << sh;
#pragma unroll
for (int h = 0; h < 4; ++h) {
if ((int)(pid >> 7) == h) {
#pragma unroll
for (int r = 0; r < 4; ++r) {
if ((int)(wi >> 1) == r) fld(a[h], r) = (fld(a[h], r) & clr) | val;
}
}
}
}
}
'''

_src_to_e4m3 = '''__device__ __forceinline__ uint8_t to_e4m3(float x) {
return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
 uint32_t b0, uint32_t b1) {
  asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
'''

_src_v18d_native_dec = ('''SMD void v18d_native_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''' + _dd_blk018 + '''a[0] = v18d_native_prmt(L0, low_high, 0x5140u);
a[1] = v18d_native_prmt(L0, low_high, 0x7362u);
a[2] = v18d_native_prmt(L1, high_high, 0x5140u);
a[3] = v18d_native_prmt(L1, high_high, 0x7362u);
}
''')

_src_cpssm_prmt = _cuda_variant(_src_m16_prmt, (
('''M32D void m16trace_59fcb5b72994_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''', '''CPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
'''),
('''M32D uint32_t m16trace_59fcb5b72994_prmt(uint32_t a, uint32_t b, uint32_t s) {
''', '''CPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
'''),
))

_src_fd32p_dec_old = _cuda_variant(_cuda_rename(_src_qkv16_dec_old, (('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_prmt', 'fd32p_prmt'),)), (
('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''', '''IFD void fd32p_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
'''),
))

_src_ST_B_OFF = ('''#define F1_ACQ 1
''' + _cuda_unsigned_types + '''#define ST_MAX_E 256
#define ST_C_OFF 4
#define ST_B_OFF (ST_C_OFF + ST_MAX_E)
#define ST_A_OFF (ST_B_OFF + ST_MAX_E)
#define ST_R_OFF (ST_A_OFF + ST_MAX_E)
#define ST_SPLITS 1
#define ST_THREADS 128
#define ST_WARPS (ST_THREADS/32)
#define ST_RING 4
#define ST_CUT 2
#define ST_KC 64
__device__ __forceinline__ void stp_wait() {
asm volatile("griddepcontrol.wait;" ::: "memory");
}
''')

_src_f1_issue_w = '''__device__ __forceinline__ void f1_issue_w(const F1Args& f1a, float4 (&rw)[4], unsigned char* smem, int tid, int warp, int lane, int c) {
const float* wp = f1a.w32 + (size_t)f1_e(c, warp) * 8192 + f1_k(c, warp, lane);
#if F1_WSM
float4* dst = reinterpret_cast<float4*>(smem + F1_ROFF);
#pragma unroll
for (int j = 0; j < 4; ++j) cp16(dst + j * 1024 + tid, wp + 1024 * j, 16);
cp_commit();
#else
#pragma unroll
for (int j = 0; j < 4; ++j) rw[j] = ldg_stream_f4(wp + 1024 * j);
#endif
}
'''

_src_mb_arrive = '''__device__ __forceinline__ void mb_arrive(u64* bar) {
asm volatile("{\\n\\t.reg .b64 st;\\n\\tmbarrier.arrive.release.cta.shared::cta.b64 st, [%0];\\n\\t}" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mb_wait0(u64* bar) {
const u32 a = smem_u32(bar);
u32 ready = 0;
while (!ready) {
asm volatile("{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n\\t"
"selp.b32 %0, 1, 0, p;\\n\\t}" : "=r"(ready) : "r"(a) : "memory");
}
}
'''

_src_m32x_q_launch = '''int m32x_q_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query) {
switch (inst) {
case 0:return m32x_q_launch_t<1,4,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1:return m32x_q_launch_t<0,4,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
 default: return -99;
}
}
'''

_src_v18s_dec = _cuda_variant(_cuda_rename(_src_qkv16_dec_old, (('r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_prmt', 'v18s_prmt'),)), (
('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''', '''SM3D void v18s_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
'''),
))

_src_smallm2_prmt = _cuda_variant(_src_cpssm_prmt, (
('''CPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''', '''SMALLM2D void smallm2_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
'''),
('''CPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
''', '''SMALLM2D uint32_t smallm2_prmt(uint32_t a, uint32_t b, uint32_t s) {
'''),
))

_src_v18d_native_prmt = _cuda_variant(_src_smallm2_prmt, (
('''SMALLM2D void smallm2_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''', '''SMD void v18d_native_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
'''),
('''SMALLM2D uint32_t smallm2_prmt(uint32_t a, uint32_t b, uint32_t s) {
''', '''SMD uint32_t v18d_native_prmt(uint32_t a, uint32_t b, uint32_t s) {
'''),
))

_src_smallm2_router_launch = '''int smallm2_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
auto kern=smallm2_router_scalar<1,512,2>;
if(query==2) {
cudaFuncAttributes fa;
if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
}
if(m!=1) return -5;
kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
return cudaGetLastError()==cudaSuccess?0:-8;
}
'''

_src_m32x_q_prmt = _cuda_variant(_src_smallm2_prmt, (
('''SMALLM2D void smallm2_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''', '''IFD void m32x_q_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
'''),
('''SMALLM2D uint32_t smallm2_prmt(uint32_t a, uint32_t b, uint32_t s) {
''', '''IFD uint32_t m32x_q_prmt(uint32_t a, uint32_t b, uint32_t s) {
'''),
))

_src_f8_issue = '''__device__ __forceinline__ void f8_issue(const float* __restrict__ base, size_t rstride, unsigned char* dsts, int tid, int c) {
const int rc = c >> 1;
const float* src = base + (size_t)(rc >> 5) * 4096 + 512 * (c & 1);
float4* dst = reinterpret_cast<float4*>(dsts);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int L = tid + 1024 * i, pc = L >> 7, u = L & 127;
cp16(dst + L, src + (size_t)(pc >> 2) * rstride + (pc & 3) * 1024 + 4 * u, 16);
}
cp_commit();
}
'''

_src_v18s_prmt = _cuda_variant(_src_m32x_q_prmt, (
('''IFD void m32x_q_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''', '''SM3D void v18s_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
'''),
('''IFD uint32_t m32x_q_prmt(uint32_t a, uint32_t b, uint32_t s) {
''', '''SM3D uint32_t v18s_prmt(uint32_t a, uint32_t b, uint32_t s) {
'''),
))

_src_fd32p_prmt = _cuda_variant(_src_m32x_q_prmt, (
('''IFD void m32x_q_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''', '''IFD void fd32p_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
'''),
('''IFD uint32_t m32x_q_prmt(uint32_t a, uint32_t b, uint32_t s) {
''', '''IFD uint32_t fd32p_prmt(uint32_t a, uint32_t b, uint32_t s) {
'''),
))

_src_f8_issue_w = '''__device__ __forceinline__ void f8_issue_we(const float* __restrict__ w32, unsigned char* sr, int tid, int c);
__device__ __forceinline__ void f8_issue_xe(const float* __restrict__ x32, unsigned char* sr, int tid, int c);
__device__ __forceinline__ void f8_issue_w(const float* __restrict__ w32, unsigned char* sr, int tid, int c) {
#if F8_RW == 8
f8_issue_we(w32, sr, tid, c);
#else
f8_issue(w32 + (size_t)((c >> 1) & 31) * 8 * 8192, 8192, sr, tid, c);
#endif
}
'''

_src_v18s_router_launch = _cuda_variant(_src_smallm2_router_launch, (
('''int smallm2_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
auto kern=smallm2_router_scalar<1,512,2>;
''', '''int v18s_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
auto kern=v18s_router_scalar<1,512,2>;
'''),
))

_src_fd32p_dec = ('''IFD void fd32p_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
''' + _dd_blk018 + '''a[0] = fd32p_prmt(L0, low_high, 0x5140u);
a[1] = fd32p_prmt(L0, low_high, 0x7362u);
a[2] = fd32p_prmt(L1, high_high, 0x5140u);
a[3] = fd32p_prmt(L1, high_high, 0x7362u);
}
''')

_src_hmul2 = '''__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
 u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
'''

_src_hmul2_4eb2 = _cuda_variant(_src_hmul2, (
(''' u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
''', '''u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
'''),
))

_src_cp_wait = '''template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_fp8(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
'''

_src_pool32_gtime = _source_pool32_names(('''IFD uint64_t pool32_gtime() {
''' + _dd_blk025 + '''IFD void pool32_wait_bar(uint32_t bar) {
 if (pool32_mbar_try(bar)) return;
 const uint64_t t0 = pool32_gtime();
 while (!pool32_mbar_try(bar))
 if (pool32_gtime() - t0 > 20000000ull) __trap();
}
'''))

_src_decode_word = '''#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
u32 r0 = W & MSK_ALL;
u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
a0 = hmul2_lo(r0, sgp);
a1 = hmul2_hi(r1, sgp);
a2 = hmul2_lo(r2, sgp);
a3 = hmul2_hi(r3, sgp);
}
'''

_src_m32x_q_cl_arrive = ('''IFD void m32x_q_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
IFD void m32x_q_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
IFD void m32x_q_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''' + _dd_blk003 + '''''')

_src_pack_e4m3x4 = '''__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
__half2_raw a, b;
a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
return (lo & 0xffffu) | (hi << 16);
}
'''

_src_fd32p_cl_arrive = ('''IFD void fd32p_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
IFD void fd32p_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
IFD void fd32p_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''' + _dd_blk003 + '''''')

_src_v18s_cl_arrive = ('''SM3D void v18s_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SM3D void v18s_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
SM3D void v18s_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''' + _dd_blk003 + '''''')

_src_mbar_fence_init = '''__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");
#endif
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
#endif
}
'''

_src_expand_h = '''__device__ __forceinline__ uint32_t expand_h(uint32_t n) {
return ((n & 0x07070707u) + 0x36363636u) | ((n << 4) & 0x80808080u);
}
__device__ __forceinline__ uint4 decode8(uint32_t la, uint32_t lb, uint32_t x) {
const uint32_t ha = expand_h(x & 0x0F0F0F0Fu), hb = expand_h((x >> 4) & 0x0F0F0F0Fu);
uint4 a;
a.x = prmt(la, ha, 0x5140); a.y = prmt(la, ha, 0x7362);
a.z = prmt(lb, hb, 0x5140); a.w = prmt(lb, hb, 0x7362);
return a;
}
'''

_src_cp_wait0 = '''__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void mma_f16f(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
'''

_src_sigm = '''__device__ __forceinline__ float sigm(float l) { return __frcp_rn(1.f + __expf(-(l * RMULT))); }
__device__ __forceinline__ void write_top8(int mine, float s, int lane, int* ids_out, float* tw_out) {
float tot = (lane < 8) ? s : 0.f;
tot += __shfl_xor_sync(FULL, tot, 4);
tot += __shfl_xor_sync(FULL, tot, 2);
tot += __shfl_xor_sync(FULL, tot, 1);
if (lane < 8) {
ids_out[lane] = mine;
tw_out[lane] = s / (tot + 1e-15f);
}
}
'''

_src_prmt_dec3 = (_cuda_unsigned_types + '''#define LC_MAX 256
#define P2A_MAX 1024
__shared__ unsigned short g_p2a[P2A_MAX];
#if NTMAX_ == 4
#define PASS_TOK 64
#define PASS_SHIFT 6
#else
#define PASS_TOK 32
#define PASS_SHIFT 5
#endif
''' + _cuda_prmt_2 + '''
''')

_src_qkv16_ldw = '''#define DC2_DECODE 5
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define IFD __device__ __forceinline__
IFD int4 r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldw(const int4* p) {
int4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
'''

_src_oct_sum = '''__device__ __forceinline__ float oct_sum(float v) {
v += __shfl_xor_sync(0xffffffffu, v, 1);
v += __shfl_xor_sync(0xffffffffu, v, 2);
v += __shfl_xor_sync(0xffffffffu, v, 4);
return v;
}
__device__ __forceinline__ int cl_rank(const Params& p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return (int)r;
#else
return blockIdx.x % p.cs;
#endif
}
'''

_src_hmul2_lo = ('''// BF16x2 multiply by the low (high) BF16 half of b broadcast to both halves: the same mul.rn.bf16x2 on the same
// operand values as hmul2(a, {b.lo, b.lo}) (hmul2(a, {b.hi, b.hi})).
''' + _dd_blk144 + '''"mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
return d;
}
''')

_src_ldg_stream_f4_e044 = _cuda_variant(_src_ldg_stream_f4, (
(('''#if F1_TS
''' + _dd_blk106 + ''''''), '''#define FD32_POOL_CTAS 128
#define FD32_RCTAS 4
#define FD32_TL (4 / FD32_KL)
#define FD32_KG (32 / FD32_KL)
'''),
))

_src_sts128f = (_cuda_sts128f + '''
''' + _cuda_rope_sc + '''
''')

_src_TRP_c06f = '''__device__ int sbw_smem_bytes = SMEM_BYTES;
#if TRACE
#define TRP(i) if (t == 0) { u64 c_, g_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_)); \\
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); dbg[(blockIdx.x * 16 + (i)) * 2] = c_; dbg[(blockIdx.x * 16 + (i)) * 2 + 1] = g_; }
#else
#define TRP(i)
#endif
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
'''

_src_pool32_ldw = _cuda_variant(_src_qkv16_ldw, (
('''IFD int4 r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldw(const int4* p) {
''', '''IFD int4 r3_pool32_pooler_d9_cap2_a_m32x_ldw(const int4* p) {
'''),
))

_src_META_POS_df1b = ('''struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_POS (8 + (LC_MAX + 1) * 8)
#define META_PASS(M) (META_POS + 2 * (M) * 8)
#define META_DONE(M) (META_PASS(M) + ((M) > 16 ? (((M) * 8 + 31) / 32 + 32) : 0))
''' + _cuda_pdl_wait + '''
''')

_src_qkv5_gtime = _source_qkv5_names(('''SMD uint64_t qkv5_gtime() {
''' + _dd_blk025 + '''SMD void qkv5_wait_bar(uint32_t bar) {
if (qkv5_mbar_try(bar)) return;
const uint64_t t0 = qkv5_gtime();
while (!qkv5_mbar_try(bar))
if (qkv5_gtime() - t0 > 20000000ull) __trap();
}
'''))

_src_decode_comp = '''__device__ __forceinline__ void decode_comp(u32 A, u32 B, u32 C, u32& r0, u32& r1, u32& r2, u32& r3) {
const u32 MSK = 0x87FF87FFu, K7 = 0x38003800u;
r0 = (A & MSK) | K7; r1 = (B & MSK) | K7; r2 = (C & MSK) | K7;
const u32 M1 = 0x07800780u, M2 = 0x07F807F8u, M3 = 0x7FFF7FFFu;
u32 x = ((A >> 4) & M1) | ((B >> 8) & ~M1);
x = (x & M2) | ((C >> 11) & ~M2);
x = (x & M3) | ((C << 1) & ~M3);
r3 = (x & MSK) | K7;
}
'''

_src_qkv5_ldw = _cuda_variant(_src_pool32_ldw, (
('''#define IFD __device__ __forceinline__
IFD int4 r3_pool32_pooler_d9_cap2_a_m32x_ldw(const int4* p) {
''', '''#define SMD __device__ __forceinline__
SMD int4 qs_literal_owner5_decode5_ldw(const int4* p) {
'''),
))

_src_cl_wait_4023 = '''__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void st_cl(const float* local, u32 rank, float v) {
u32 a = (u32)__cvta_generic_to_shared(local), r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(r), "f"(v) : "memory");
}
'''

_src_st_ldc = '''__device__ __forceinline__ uint4 st_ldc(const void* p) {
uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ void st_sts4(u32* p, u32 a, u32 b, u32 c, u32 d) {
asm volatile("st.shared.v4.u32 [%0],{%1,%2,%3,%4};" :: "r"((u32)__cvta_generic_to_shared(p)),"r"(a),"r"(b),"r"(c),"r"(d) : "memory");
}
'''

_src_cap_list = '''std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
size_t bytes = 0;
cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
if (!bytes) return {0};
std::vector<uint32_t> values(bytes / sizeof(uint32_t));
if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, values.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS)
return {0};
return values;
}
'''

_src_qkv16_add4 = _source_qkv16_names(('''IFD void qkv16_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
IFD float4 qkv16_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + ''''''))

_src_ol_desc = '''OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
'''

_src_rl_desc = '''OD uint64_t rl_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void rl_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
'''

_src_smallm2_lpp_wait = '''__device__ __forceinline__ void smallm2_lpp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void smallm2_lpp_pfl2(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes));
#endif
}
'''

_src_ldg_nc4 = '''__device__ __forceinline__ uint4 ldg_nc4(const void* p) {
uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint4 lpp_ldcg4(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v; }
'''

_src_m16_gtime = ('''M32D uint64_t m16trace_59fcb5b72994_gtime() {
''' + _dd_blk025 + '''M32D void m16trace_59fcb5b72994_wait_bar(uint32_t bar) {
if (m16trace_59fcb5b72994_mbar_try(bar)) return;
const uint64_t t0 = m16trace_59fcb5b72994_gtime();
while (!m16trace_59fcb5b72994_mbar_try(bar))
if (m16trace_59fcb5b72994_gtime() - t0 > 20000000ull) __trap();
}
''')

_src_prmt_0dc0 = ('''#define PROF0(i) if (threadIdx.x == 128) g_prof[blockIdx.x * gridDim.y + blockIdx.y][i] = gtimer()
#else
#define PROF0(i)
#endif
constexpr int W_RAW = 8192;
constexpr int W_COMP = 6208;
constexpr int X_ALIGN = 1024;
''' + _cuda_prmt + '''
''')

_src_set_config = '''bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
if (attr >= 7) {
uint16_t v = value;
return cublasLtMatmulAlgoConfigSetAttribute(&a,
(cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}
uint32_t v = value;
return cublasLtMatmulAlgoConfigSetAttribute(&a,
(cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}
'''

_src_dswp60_lpp_wait = _cuda_variant(_src_smallm2_lpp_wait, (
('''__device__ __forceinline__ void smallm2_lpp_pfl2(const void* p, uint32_t bytes) {
''', '''__device__ __forceinline__ void dswp60_lpp_pfl2(const void* p, uint32_t bytes) {
'''),
('''__device__ __forceinline__ void smallm2_lpp_wait() {
''', '''__device__ __forceinline__ void dswp60_lpp_wait() {
'''),
))

_src_polls = '''// Relaxed polls (no L1 invalidation per poll), then one fence.acq_rel.gpu (acquire pattern).
__device__ __forceinline__ void f8_spin(const unsigned* p, unsigned want) {
if (f8_ld_rlx(p) != want) {
const uint64_t t0 = smallm2_gtime();
while (f8_ld_rlx(p) != want) {
__nanosleep(32);
if (smallm2_gtime() - t0 > 2000000000ull) __trap();
}
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
'''

_src_m32x_q_ldw = _cuda_variant(_src_pool32_ldw, (
('''IFD int4 r3_pool32_pooler_d9_cap2_a_m32x_ldw(const int4* p) {
''', '''IFD int4 m32x_q_ldw(const int4* p) {
'''),
))

_src_fd32p_ldw = _cuda_variant(_src_m32x_q_ldw, (
('''IFD int4 m32x_q_ldw(const int4* p) {
''', '''IFD int4 fd32p_ldw(const int4* p) {
'''),
))

_src_ldg_b_38b9 = (_cuda_ldg_b + '''
''' + _cuda_cp_async_ca + '''
''')

_src_tma_load_1d = '''__device__ __forceinline__ void tma_load_1d(void* dst, const CUtensorMap* map, int c0, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\\n"
::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(smem_u32(bar)) : "memory");
#endif
}
'''

_src_MW = '''#define MW(bar, par, tag, it) mbar_wait_dbg(bar, par, tag, it)
#else
#define MW(bar, par, tag, it) mbar_wait(bar, par)
#endif
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
"{\\n.reg .pred p;\\nLAB_WAIT:\\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n"
"@p bra DONE;\\nbra LAB_WAIT;\\nDONE:\\n}" ::"r"(bar), "r"(parity) : "memory");
}
'''

_src_m16_ldw = _cuda_variant(_src_fd32p_ldw, (
('''#define IFD __device__ __forceinline__
IFD int4 fd32p_ldw(const int4* p) {
''', '''#define M32D __device__ __forceinline__
M32D int4 m16trace_59fcb5b72994_ldw(const int4* p) {
'''),
('''#define DC2_DECODE 5
''', ''),
))

_src_prmt_6f9e = ('''#ifndef C2_WS_BASE1
#define C2_WS_BASE1 0
#define C2_WS_BASE2 0
#endif
#define PHASE_BASE(MODE) ((MODE)==1?C2_WS_BASE1:C2_WS_BASE2)
''' + _cuda_unsigned_types + '''#define LC_MAX 256
''' + _cuda_prmt_2 + '''
''')

_src_lds128_c818 = (_cuda_lds128 + '''
__device__ __forceinline__ float4 lds128f(u32 a) {
float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory"); return v; }
''')

_src_cpssm_ldw = _cuda_variant(_src_m16_ldw, (
('''#define M32D __device__ __forceinline__
M32D int4 m16trace_59fcb5b72994_ldw(const int4* p) {
''', '''#define CPSSD __device__ __forceinline__
CPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {
'''),
))

_src_st_decode = '''__device__ __forceinline__ void st_decode(u32 W, u32 sf, u32& a0, u32& a1, u32& a2, u32& a3) {
const u32 r0 = W & 0x81c081c0u;
const u32 r1 = __funnelshift_l(W,W,10) & 0x81c081c0u;
const u32 r2 = __funnelshift_l(W,W,13) & 0x81c081c0u;
const u32 r3 = ((W & 0x001b001bu) * 0x4108u) & 0x81c081c0u;
a0=st_mul_lo(r0,sf); a1=st_mul_hi(r1,sf);
a2=st_mul_lo(r2,sf); a3=st_mul_hi(r3,sf);
}
'''

_src_sts128 = (_cuda_sts128 + '''
''' + _cuda_sts128f + '''
''')

_src_mbar_wait = '''__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
for (int spin = 0; spin < (1 << 16); ++spin) {
uint32_t ok;
asm volatile("{\\n.reg .pred q;\\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\\nselp.u32 %0, 1, 0, q;\\n}\\n"
: "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
if (ok) break;
}
#endif
}
'''

_src_smallm2_ldw = _cuda_variant(_src_cpssm_ldw, (
('''#define CPSSD __device__ __forceinline__
CPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {
''', '''#define SMALLM2D __device__ __forceinline__
SMALLM2D int4 smallm2_ldw(const int4* p) {
'''),
))

_src_pool32_add4 = ('''IFD void r3_pool32_pooler_d9_cap2_a_m32x_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
IFD float4 r3_pool32_pooler_d9_cap2_a_m32x_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_qkv16_mapa = _source_qkv16_names(('''IFD uint32_t qkv16_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''IFD void qkv16_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
'''))

_src_v18d_native_ldw = _cuda_variant(_src_qkv5_ldw, (
('''SMD int4 qs_literal_owner5_decode5_ldw(const int4* p) {
''', '''SMD int4 v18d_native_ldw(const int4* p) {
'''),
('''#define DC2_DECODE 5
''', ''),
))

_src_pool32_p98_trig = ('''__device__ __forceinline__ void r3_pool32_pooler_d9_cap2_a_m32x_p98_trig() {
''' + _dd_blk073 + '''}
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
''')

_src_vjr_build = '''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
#ifndef VJR_F1
#define VJR_F1 1
#endif
#ifndef VJR_F8
#define VJR_F8 1
#endif
#ifndef VJR_M1
#define VJR_M1 0xAAAE
#endif
#ifndef VJR_M8
#define VJR_M8 0xAAAE
#endif
namespace {'''

_src_v18s_ldw = _cuda_variant(_src_v18d_native_ldw, (
('''#define SMD __device__ __forceinline__
SMD int4 v18d_native_ldw(const int4* p) {
''', '''#define SM3D __device__ __forceinline__
SM3D int4 v18s_ldw(const int4* p) {
'''),
))

_src_ld_w4f = '''__device__ __forceinline__ float4 ld_w4f(const void* p) {
float4 v; asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ void st4f(void* p, float4 v) {
asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
'''

_src_fd32_red_rel = '''__device__ __forceinline__ void fd32_red_rel(unsigned* p, unsigned v) {
asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned fd32_atom_ar(unsigned* p, unsigned v) {
unsigned old;
asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
return old;
}
'''

_src_qkv5_add4 = ('''SMD void qs_literal_owner5_decode5_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SMD float4 qs_literal_owner5_decode5_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_fd32_ld_acq = ('''#undef NTMAX_
__device__ __forceinline__ unsigned fd32_ld_acq(const unsigned* p) {
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ unsigned fd32_ld_rlx(const unsigned* p) {
''' + _dd_blk081 + '''''')

_src_st_prmt = '''__device__ __forceinline__ u32 st_prmt(u32 a, u32 b, u32 s) {
u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 st_mul_lo(u32 a, u32 b) {
u32 d;
 asm("{ .reg .b16 lo, hi; .reg .b32 ss; mov.b32 {lo,hi}, %2; mov.b32 ss, {lo,lo}; mul.rn.bf16x2 %0, %1, ss; }"
: "=r"(d) : "r"(a), "r"(b)); return d;
}
'''

_src_pool32_mapa = ('''IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''IFD void r3_pool32_pooler_d9_cap2_a_m32x_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
''')

_src_qkv16_reduce = _source_qkv16_names('''template <class Emit>
IFD void qkv16_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) qkv16_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
''')

_src_cpssm_lpp_trig = '''__device__ __forceinline__ void dd_cap2_b_cpssm_lpp_trig() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void dd_cap2_b_cpssm_lpp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
'''

_src_m16_add4 = ('''M32D void m16trace_59fcb5b72994_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
M32D float4 m16trace_59fcb5b72994_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_cpssm_cl_wait = ('''CPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''' + _dd_blk003 + '''''')

_src_cpssm_gtime = _source_cpssm_names(('''CPSSD uint64_t cpssm_gtime() {
''' + _dd_blk025 + '''CPSSD void cpssm_wait_bar(uint32_t bar) {
if (cpssm_mbar_try(bar)) return;
const uint64_t t0 = cpssm_gtime();
while (!cpssm_mbar_try(bar))
if (cpssm_gtime() - t0 > 20000000ull) __trap();
}
'''))

_src_silu_mul = '''__device__ __forceinline__ float silu_mul(float x, float up) {
float v;
asm("{\\n\\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\\n\\t"
"mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\\n\\t"
"ex2.approx.ftz.f32 sl_e, sl_t;\\n\\t"
"add.ftz.f32 sl_d, sl_e, 0f3F800000;\\n\\t"
"div.approx.ftz.f32 sl_s, %1, sl_d;\\n\\t"
"mul.ftz.f32 %0, sl_s, %2;\\n\\t}" : "=f"(v) : "f"(x), "f"(up));
return v;
}
'''

_src_pdl_wait_07bf = '''__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !OKC_PDLLATE
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
'''

_src_pool32_ldx = ('''IFD uint4 r3_pool32_pooler_d9_cap2_a_m32x_ldx(const void* p) {
''' + _dd_blk052 + '''IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_lde(const uint32_t* p) {
''' + _dd_blk078 + '''''')

_src_qkv16_lde = _source_qkv16_names(('''IFD uint32_t qkv16_lde(const uint32_t* p) {
''' + _dd_blk078 + '''IFD uint32_t qkv16_prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
'''))

_src_f8_issue_xe = '''__device__ __forceinline__ void f8_issue_xe(const float* __restrict__ x32, unsigned char* sr, int tid, int c) {
const int w = c & 7, ks = (c >> 3) & 1;
const int t = tid >> 7, kk = tid & 127;
cp16(reinterpret_cast<float4*>(sr + F8_EX) + t * 128 + kk, x32 + (size_t)t * 8192 + ks * 4096 + 128 * w + (kk >> 5) * 1024 + 4 * (kk & 31), 16);
cp_commit();
}
'''

_src_cp_async4 = '''__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async4z(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
'''

_src_cpssm_add4 = ('''CPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
CPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_lds128 = (_cuda_lds128 + '''
''' + _cuda_lds64 + '''
''')

_src_qkv5_mapa = ('''SMD uint32_t qs_literal_owner5_decode5_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''SMD void qs_literal_owner5_decode5_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
''')

_src_qkv16_mul = _source_qkv16_names(('''IFD uint32_t qkv16_mul(uint32_t a, uint32_t scale) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(scale));
return d;
}
IFD uint32_t qkv16_mask_bias(uint32_t a) {
''' + _dd_blk094 + ''''''))

_src_ld_w2 = '''__device__ __forceinline__ uint2 ld_w2(const void* p) {
uint2 v; asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ld_w4(const void* p) {
uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
'''

_src_mb_init = '''__device__ __forceinline__ void mb_init(u64* bar, u32 count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(u64* bar, u32 tx) {
asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(tx) : "memory");
}
'''

_src_smallm2_cl_wait = ('''SMALLM2D void smallm2_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
SMALLM2D void smallm2_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''' + _dd_blk003 + '''''')

_src_ld_dep2 = '''__device__ __forceinline__ uint2 ld_dep2(const void* p) {
uint2 v; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ld_dep4(const void* p) {
uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
'''

_src_pool32_reduce = '''template <class Emit>
IFD void r3_pool32_pooler_d9_cap2_a_m32x_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
 for (int p = 0; p < P; ++p) r3_pool32_pooler_d9_cap2_a_m32x_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_f16_issue_a = '''__device__ __forceinline__ void f16_issue_a(const uint4* __restrict__ wf, unsigned char* sa, int tid, int c) {
const uint4* src = wf + ((size_t)(c >> 4) * 256 + (size_t)(c & 15) * 16) * 128;
uint4* dst = reinterpret_cast<uint4*>(sa);
#pragma unroll
for (int i = 0; i < 16; ++i) cp16(dst + tid + 128 * i, src + tid + 128 * i, 16);
cp_commit();
}
'''

_src_smallm2_p98_trig = (_cuda_smallm2_p98_trig + '''
__device__ __forceinline__ void smallm2_lpp_trig() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
''')

_src_smallm2_o95_trig = _cuda_variant(_src_cpssm_lpp_trig, (
('''__device__ __forceinline__ void dd_cap2_b_cpssm_lpp_wait() {
''', '''__device__ __forceinline__ void smallm2_o95_wait() {
'''),
('''__device__ __forceinline__ void dd_cap2_b_cpssm_lpp_trig() {
''', '''__device__ __forceinline__ void smallm2_o95_trig() {
'''),
))

_src_m16_mapa = ('''M32D uint32_t m16trace_59fcb5b72994_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''M32D void m16trace_59fcb5b72994_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
''')

_src_qkv16_mma = ('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''' + _dd_blk098 + '''''')

_src_q_map = '''QD uint32_t q_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
'''

_src_fd32p_p98_trig = _cuda_variant(_src_smallm2_p98_trig, (
('''__device__ __forceinline__ void smallm2_lpp_trig() {
''', '''__device__ __forceinline__ void dswp60_lpp_trig() {
'''),
('''__device__ __forceinline__ void smallm2_p98_trig() {
''', '''__device__ __forceinline__ void fd32p_p98_trig() {
'''),
))

_src_ldg_b = (_cuda_ldg_b + '''
__device__ __forceinline__ float load_norm_partial(const float* p) {
float v;
asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
return v;
}
''')

_src_wgmma_fence = '''__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");
#endif
}
'''

_src_smallm2_add4 = ('''SMALLM2D void smallm2_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SMALLM2D float4 smallm2_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_qkv5_ldx = ('''SMD uint4 qs_literal_owner5_decode5_ldx(const void* p) {
''' + _dd_blk052 + '''SMD uint32_t qs_literal_owner5_decode5_lde(const uint32_t* p) {
''' + _dd_blk078 + '''''')

_src_f1_issue_x = '''__device__ __forceinline__ void f1_issue_x(const F1Args& f1a, unsigned char* smem, int tid, int warp, int lane, int c) {
const float* xp = f1a.x32 + f1_k(c, warp, lane);
float4* dst = reinterpret_cast<float4*>(smem + F1_ROFF + 65536);
#pragma unroll
for (int j = 0; j < 4; ++j) cp16(dst + j * 1024 + tid, xp + 1024 * j, 16);
cp_commit();
}
'''

_src_round_bf16 = (_cuda_round_bf16 + '''
''' + _cuda_round_bf16_pair + '''
''')

_src_qkv16_never = _source_qkv16_names('''__device__ __noinline__ void qkv16_never(void* p) { asm volatile("trap;"); }
IFD void qkv16_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) qkv16_never(p);
}
''')

_src_red_v4 = '''__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
#else
red_f32(a, x); red_f32(a + 1, y); red_f32(a + 2, z); red_f32(a + 3, w);
#endif
}
'''

_src_pdl_info = '''__device__ __forceinline__ ActInfo pdl_info(const ActInfo* p) {
const uint4 a = pdl_load_u4((const uint4*)p), b = pdl_load_u4((const uint4*)p + 1);
ActInfo v;
v.e = (int)a.x; v.cnt = (int)a.y; v.base = (int)a.z; v.cp = (int)a.w;
v.sc1 = __uint_as_float(b.x); v.sc2 = __uint_as_float(b.y);
v.pad0 = (int)b.z; v.pad1 = (int)b.w;
return v;
}
'''

_src_LIVE_NR8_FOLD = '''#define F8_TS 0
#define F8_WPRE 1
#define F8_RIT -1
#define F8_RW 16
#define F8_PDL 1
#define F8_R1 0
struct F8Args {
float* part; unsigned* cnt; const float* w32; const float* x32; const float* bias;
int* ids; float* tw; int* meta; float* ss; const int* ls; const float* gs1; const float* gs2;
unsigned long long* ts;
unsigned* rflag;
};
'''

_src_v18s_o95_trig = _cuda_variant(_src_smallm2_o95_trig, (
('''__device__ __forceinline__ void smallm2_o95_wait() {
''', '''__device__ __forceinline__ void v18s_o95_wait() {
'''),
('''__device__ __forceinline__ void smallm2_o95_trig() {
''', '''__device__ __forceinline__ void v18s_o95_trig() {
'''),
))

_src_v18d_native_add4 = ('''SMD void v18d_native_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SMD float4 v18d_native_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_bulk_load = '''__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
}
'''

_src_f16_ld_acq = '''#undef NTMAX_
__device__ __forceinline__ unsigned f16_ld_acq(const unsigned* p) {
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ void f16_red_rel(unsigned* p) {
asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(1u) : "memory");
}
'''

_src_st2u = '''__device__ __forceinline__ void st2u(void* p, u32 x, u32 y) {
asm volatile("st.global.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ void st4u(void* p, u32 x, u32 y, u32 z, u32 w) {
asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
'''

_src_v18s_cl_wait = _cuda_variant(_src_v18s_cl_arrive, (
('''SM3D void v18s_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
''', ''),
))

_src_pool32_mul = ('''IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mul(uint32_t a, uint32_t scale) {
uint32_t d;
 asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(scale));
return d;
}
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mask_bias(uint32_t a) {
''' + _dd_blk094 + '''''')

_src_st_async = '''__device__ __forceinline__ void st_async(const float* local_slot, u32 rank, float v, u64* local_bar) {
const u32 a = mapa(smem_u32(local_slot), rank), b = mapa(smem_u32(local_bar), rank);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
:: "r"(a), "r"(__float_as_uint(v)), "r"(b) : "memory");
}
'''

_src_cpssm_mbar_init = '''CPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
CPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
'''

_src_pool32_mma = _cuda_variant(_src_qkv16_mma, (
('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
''', '''IFD void r3_pool32_pooler_d9_cap2_a_m32x_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
'''),
))

_src_qkv5_reduce = '''template <class Emit>
SMD void qs_literal_owner5_decode5_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) qs_literal_owner5_decode5_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_pdl_prefetch = (_cuda_pdl_prefetch + '''
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v;
}
''')

_src_LIVE_ST1_SOURCE_02e1 = ('''extern "C" __global__ __launch_bounds__(256,2) void st_gemm1(
''' + _dd_blk114 + '''st_work<1>(W,S,X,(u16*)Y,ids,*ls_ptr,lc,gs,nw,ss,sx,partial);
}
''')

_src_LIVE_ST1_SOURCE_d9f3 = ('''extern "C" __global__ __launch_bounds__(256,2) void st_gemm2(
''' + _dd_blk114 + '''st_work<2>(W,S,X,(u16*)Y,ids,*ls_ptr,lc,gs,nw,ss,sx,partial);
}
''')

_src_ldg_nc64 = (_cuda_ldg_nc64 + '''
__device__ __forceinline__ uint4 ldq4(const void* p) {
uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v; }
''')

_src_go = '''template <> struct Mma<128> { __device__ static void go(float (&d)[64], uint4 a, uint64_t desc) { wgmma_n128(d, a, desc); } };
#ifdef OKG_PROF
__device__ unsigned long long g_prof[1024][8];
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
'''

_src_unpack_lo = (_cuda_unpack_lo + '''
''' + _cuda_unpack_hi + '''
''')

_src_m16_ldx = ('''M32D uint4 m16trace_59fcb5b72994_ldx(const void* p) {
uint4 v;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
M32D uint32_t m16trace_59fcb5b72994_lde(const uint32_t* p) {
''' + _dd_blk078 + '''''')

_src_cache_row = '''#if OKC_OFF32
typedef int ix_t;
#else
typedef int64_t ix_t;
#endif
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
#if OKC_OFF32
if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
#endif
return base + row * p.row_bytes + col_bytes;
}
'''

_src_st_f2bf2 = '''__device__ __forceinline__ u32 st_f2bf2(float lo, float hi) {
u32 d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
__device__ __forceinline__ uint4 st_ldx(const void* p) {
uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
'''

_src_cp_b = '''#define CH 4
#define NSTAGE 2
#if NTL_TMAX == 16
#define NTL_BMAX 16384
#else
#define NTL_BMAX 32768
#endif
#define NTL_WORK 52224
#define HYB_CH1 8
#define HYB_BMAX1 16384
template<int MODE> __device__ __forceinline__ void cp_b(void* dst,const void* src) {
if constexpr(MODE==1) cp_async_ca(dst,src); else cp_async_cg(dst,src);
}
'''

_src_chain = '''// T=1 chain (M == 1): PDL wait/trigger (no-ops without the launch attribute) and a TMA bulk L2 prefetch of weights.
__device__ __forceinline__ uint4 ldg_stream_v(const uint4* p) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
'''

_src_v18d_native_gtime = ('''SMD uint64_t v18d_native_gtime() {
''' + _dd_blk025 + '''SMD void v18d_native_wait_bar(uint32_t bar) {
if (v18d_native_mbar_try(bar)) return;
const uint64_t t0 = v18d_native_gtime();
while (!v18d_native_mbar_try(bar))
if (v18d_native_gtime() - t0 > 20000000ull) __trap();
}
''')

_src_META_DONE_2f3d = _cuda_variant(_src_META_POS_df1b, (
('''#define META_POS (8 + (LC_MAX + 1) * 8)
#define META_PASS(M) (META_POS + 2 * (M) * 8)
#define META_DONE(M) (META_PASS(M) + ((M) > 16 ? (((M) * 8 + 31) / 32 + 32) : 0))
''', '''#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)
'''),
))

_src_m32x_q_add4 = ('''IFD void m32x_q_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
IFD float4 m32x_q_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_mma_f16f = _cuda_variant(_src_cp_wait0, (
('''__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
''', ''),
))

_src_qkv16_mbar_expect = _source_qkv16_names('''IFD void qkv16_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
IFD void qkv16_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
''')

_src_m16_reduce = '''template <class Emit>
M32D void m16trace_59fcb5b72994_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) m16trace_59fcb5b72994_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_v18s_add4 = ('''SM3D void v18s_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SM3D float4 v18s_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_fd32p_add4 = ('''IFD void fd32p_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
IFD float4 fd32p_shfl_xor4(const float4& v, int o) {
''' + _dd_blk000 + '''''')

_src_mbar_expect = '''__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
'''

_src_cpssm_ldx = ('''CPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {
''' + _dd_blk052 + '''CPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {
''' + _dd_blk078 + '''''')

_src_smallm2_mapa = ('''SMALLM2D uint32_t smallm2_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''SMALLM2D void smallm2_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
''')

_src_smallm2_mbar_init = '''SMALLM2D void smallm2_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SMALLM2D void smallm2_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
'''

_src_qkv5_mul = ('''SMD uint32_t qs_literal_owner5_decode5_mul(uint32_t a, uint32_t scale) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(scale));
return d;
}
SMD uint32_t qs_literal_owner5_decode5_mask_bias(uint32_t a) {
''' + _dd_blk094 + '''''')

_src_v18d_native_mapa = ('''SMD uint32_t v18d_native_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''SMD void v18d_native_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
''')

_src_f1_red_rel = ('''__device__ __forceinline__ void f1_red_rel(unsigned* p) {
asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(1u) : "memory");
}
__device__ __forceinline__ unsigned f1_ld_rlx(const unsigned* p) {
''' + _dd_blk081 + '''''')

_src_f8_red_rel = ('''__device__ __forceinline__ void f8_red_rel(unsigned* p) {
asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(1u) : "memory");
}
__device__ __forceinline__ unsigned f8_ld_rlx(const unsigned* p) {
''' + _dd_blk081 + '''''')

_src_LIVE_F1_SOURCE_f33e = '''#define F1_TS 0
#define F1_WPRE 0
#define F1_WSM 0
#define F1_RPUB -1
#define F1_PDL 1
#define F1_ETRIG 0
#define F1_RIT -1
#define F1_XSM 0
struct F1Args {
float* part; unsigned* cnt; const float* w32; const float* x32; const float* bias;
int* ids; float* tw; unsigned* rflag;
unsigned ncons;
unsigned long long* ts;
};
'''

_src_stp_launch = '''__device__ __forceinline__ void stp_launch() {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ float st_bf2f(u32 b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ u32 st_f2bf(float v) {
u16 b; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(v)); return b;
}
'''

_src_cpssm_reduce = '''template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_pool32_never = _source_pool32_names('''__device__ __noinline__ void pool32_never(void* p) { asm volatile("trap;"); }
IFD void pool32_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
 if ((t & (uint32_t)m) == 0x7fffffffu) pool32_never(p);
}
''')

_src_smallm2_gtime = ('''SMALLM2D uint64_t smallm2_gtime() {
''' + _dd_blk025 + '''SMALLM2D void smallm2_wait_bar(uint32_t bar) {
if (smallm2_mbar_try(bar)) return;
const uint64_t t0 = smallm2_gtime();
while (!smallm2_mbar_try(bar))
if (smallm2_gtime() - t0 > 20000000ull) __trap();
}
''')

_src_mbar_arrive_expect = '''__device__ __forceinline__ void mbar_arrive_expect(u32 bar, u32 tx) {
asm volatile("{.reg .b64 st_; mbarrier.arrive.expect_tx.shared::cta.b64 st_, [%0], %1;}" :: "r"(bar), "r"(tx) : "memory"); }
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_top8_row = '''__device__ __forceinline__ void top8_row(const float* key, const float* sc, int lane, int* ids_out, float* tw_out) {
u32 k[8];
#pragma unroll
for (int i = 0; i < 8; ++i) k[i] = ord_key(key[lane + 32 * i]);
const int mine = top8_keys(k, lane);
write_top8(mine, (lane < 8) ? sc[mine] : 0.f, lane, ids_out, tw_out);
}
'''

_src_lds64 = (_cuda_lds64 + '''
__device__ __forceinline__ void sts64f(u32 a, float x, float y) { asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
''')

_src_smallm2_ldx = _cuda_variant(_src_cpssm_ldx, (
('''CPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {
''', '''SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
'''),
('''CPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {
''', '''SMALLM2D uint4 smallm2_ldx(const void* p) {
'''),
))

_src_ld_acquire = '''__device__ __forceinline__ int ld_acquire(const int* p) {
int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
'''

_src_st_mma = '''__device__ __forceinline__ void st_mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
'''

_src_unpack_hi = (_cuda_unpack_hi + '''
''' + _cuda_pack_f16 + '''
''')

_src_m32x_q_mapa = ('''IFD uint32_t m32x_q_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''IFD void m32x_q_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
''')

_src_v18d_native_ldx = _cuda_variant(_src_smallm2_ldx, (
('''SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
''', '''SMD uint32_t v18d_native_lde(const uint32_t* p) {
'''),
('''SMALLM2D uint4 smallm2_ldx(const void* p) {
''', '''SMD uint4 v18d_native_ldx(const void* p) {
'''),
))

_src_smallm2_ldx_ea7b = _cuda_variant(_src_smallm2_ldx, (
('''asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
''', '''asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
'''),
))

_src_movt = ('''__device__ __forceinline__ u32 movt(u32 x) { u32 y; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y; }
''' + _cuda_unpack_lo + '''
''')

_src_sts16 = ('''__device__ __forceinline__ void sts16(u32 a, u16 v) { asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"(v) : "memory"); }
''' + _cuda_sts128 + '''
''')

_src_pool32_mbar_expect = '''IFD void r3_pool32_pooler_d9_cap2_a_m32x_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_quad_max = '''__device__ __forceinline__ float quad_max(float v) {
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
return v;
}
__device__ __forceinline__ float quad_sum(float v) {
v += __shfl_xor_sync(0xffffffffu, v, 1);
v += __shfl_xor_sync(0xffffffffu, v, 2);
return v;
}
'''

_src_v18s_mbar_init = '''SM3D void v18s_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SM3D void v18s_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
'''

_src_fd32p_mapa = ('''IFD uint32_t fd32p_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''IFD void fd32p_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
''')

_src_v18s_mapa = ('''SM3D uint32_t v18s_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''SM3D void v18s_mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
''')

_src_ldg_stream_f4_0582 = _cuda_variant(_src_ldg_stream_f4_e044, (
('''#define FD32_POOL_CTAS 128
#define FD32_RCTAS 4
#define FD32_TL (4 / FD32_KL)
#define FD32_KG (32 / FD32_KL)
''', ''),
))

_src_cl_map = '''__device__ __forceinline__ u32 cl_map(u32 a, u32 rk) { u32 d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rk)); return d; }
__device__ __forceinline__ void mbar_init(u32 bar, u32 cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory"); }
'''

_src_q_wait = '''QD void q_wait(uint32_t p,int phase) {
asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD void q_sync() {asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;":::"memory");}
'''

_src_stsm_x4 = '''__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
: "memory");
#endif
}
'''

_src_pdl_load_i = '''__device__ __forceinline__ int pdl_load_i(const int* p) {
int v;
asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
float v;
asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
return v;
}
'''

_src_pack_bf16 = (_cuda_pack_bf16 + '''
''' + _cuda_to_e4m3x2 + '''
''')

_src_v18d_native_reduce = '''template <class Emit>
SMD void v18d_native_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) v18d_native_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_smem_u32 = '''__device__ __forceinline__ uint32_t smem_u32(const void* p) {
return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
'''

_src_smallm2_reduce = '''template <class Emit>
SMALLM2D void smallm2_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) smallm2_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_m32x_q_ldx = _cuda_variant(_src_smallm2_ldx, (
('''SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
''', '''IFD uint32_t m32x_q_lde(const uint32_t* p) {
'''),
('''SMALLM2D uint4 smallm2_ldx(const void* p) {
''', '''IFD uint4 m32x_q_ldx(const void* p) {
'''),
))

_src_mbar_wait_full = '''__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\\n.reg .pred q;\\nWAIT_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\\n@!q bra WAIT_%=;\\n}\\n"
::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
'''

_src_cp_async16_zero = '''__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\\n" ::"r"(id), "r"(n) : "memory"); }
'''

_src_mma16816 = '''__device__ __forceinline__ void mma16816(float* c, uint4 a, u32 b0, u32 b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
'''

_src_dbg = '''#ifdef OKG_DBG
torch::Tensor dbg() {
auto t = torch::empty({65, 8}, torch::dtype(torch::kInt32).device(torch::kCPU));
cudaDeviceSynchronize();
cudaMemcpyFromSymbol(t.data_ptr(), okg::g_dbg, 64 * 8 * 4);
int n = 0; cudaMemcpyFromSymbol(&n, okg::g_dbgn, 4);
((int*)t.data_ptr())[64 * 8] = n;
return t;
}
'''

_src_o32_tma = '''OD void r3_o32_o_direct_a_ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
'''

_src_v18s_ldx_3d03 = _cuda_variant(_src_m32x_q_ldx, (
('''IFD uint32_t m32x_q_lde(const uint32_t* p) {
''', '''SM3D uint32_t v18s_lde(const uint32_t* p) {
'''),
('''IFD uint4 m32x_q_ldx(const void* p) {
''', '''SM3D uint4 v18s_ldx(const void* p) {
'''),
))

_src_m32x_q_gtime = ('''IFD uint64_t m32x_q_gtime() {
''' + _dd_blk025 + '''IFD void m32x_q_wait_bar(uint32_t bar) {
if (m32x_q_mbar_try(bar)) return;
const uint64_t t0 = m32x_q_gtime();
while (!m32x_q_mbar_try(bar))
if (m32x_q_gtime() - t0 > 20000000ull) __trap();
}
''')

_src_qkv5_mbar_expect = '''SMD void qs_literal_owner5_decode5_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
SMD void qs_literal_owner5_decode5_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_c2_tma_copy3 = '''#if NTMAX_ == 1
__device__ __forceinline__ void c2_tma_copy3(u32 dst,const void* desc,int k,int n,u32 bar) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
"[%0], [%1, {0, %2, %3}], [%4];"
:: "r"(dst),"l"(desc),"r"(k),"r"(n),"r"(bar) : "memory");
}
'''

_src_v18s_ldx = _cuda_variant(_src_smallm2_ldx_ea7b, (
('''SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
''', '''SM3D uint32_t v18s_lde(const uint32_t* p) {
'''),
('''SMALLM2D uint4 smallm2_ldx(const void* p) {
''', '''SM3D uint4 v18s_ldx(const void* p) {
'''),
))

_src_fd32p_ldx = _cuda_variant(_src_v18s_ldx, (
('''SM3D uint32_t v18s_lde(const uint32_t* p) {
''', '''IFD uint32_t fd32p_lde(const uint32_t* p) {
'''),
('''SM3D uint4 v18s_ldx(const void* p) {
''', '''IFD uint4 fd32p_ldx(const void* p) {
'''),
))

_src_hyb_linear_packet1 = '''__device__ __forceinline__ void hyb_linear_packet1(u32 dst,u64 base,int tile,int group,u32 bar) {
const u64 src=base+((u64)(tile>>2)*8+group)*17920;
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
"[%0],[%1],17920,[%2];" :: "r"(dst),"l"(src),"r"(bar):"memory");
}
'''

_src_lpp_ldcg32 = '''__device__ __forceinline__ u32 lpp_ldcg32(const void* p) { u32 v; asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ i64 lpp_ldcg64(const void* p) { i64 v; asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
'''

_src_qkv5_never = _source_qkv5_names('''__device__ __noinline__ void qkv5_never(void* p) { asm volatile("trap;"); }
SMD void qkv5_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) qkv5_never(p);
}
''')

_src_ex2 = ('''__device__ __forceinline__ float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
''' + _cuda_prmt + '''
''')

_src_ld_row2 = (_cuda_unsigned_types + '''#define HD 8192
#define HE 4096
__device__ __forceinline__ uint2 ld_row2(const void* p) {
uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
}
''')

_src_m32x_q_reduce = '''template <class Emit>
IFD void m32x_q_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) m32x_q_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_c2_linear_packet_cb61 = _cuda_variant(_src_hyb_linear_packet1, (
('''__device__ __forceinline__ void hyb_linear_packet1(u32 dst,u64 base,int tile,int group,u32 bar) {
''', '''__device__ __forceinline__ void c2_linear_packet(u32 dst,u64 base,int tile,int group,u32 bar) {
'''),
))

_src_pack_f16 = (_cuda_pack_f16 + '''
''' + _cuda_pack_bf16 + '''
''')

_src_wg_wait = '''template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
%WGMMA%
template <int NT> struct Mma;
template <> struct Mma<16> { __device__ static void go(float (&d)[8], uint4 a, uint64_t desc) { wgmma_n16(d, a, desc); } };
'''

_src_cpssm_rank = ('''CPSSD uint32_t dd_cap2_b_cpssm_rank() {
''' + _dd_blk022 + '''CPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''''')

_src_fd32p_reduce = '''template <class Emit>
IFD void fd32p_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) fd32p_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_c2_linear_packet = '''__device__ __forceinline__ void c2_linear_packet(u32 dst,u64 base,int tile,int group,u32 bar) {
const u64 src=base+((u64)(tile>>2)*16+group)*8960;
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
"[%0],[%1],8960,[%2];" :: "r"(dst),"l"(src),"r"(bar):"memory");
}
'''

_src_v18s_reduce = '''template <class Emit>
SM3D void v18s_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) v18s_add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
'''

_src_fd32p_gtime = ('''IFD uint64_t fd32p_gtime() {
''' + _dd_blk025 + '''IFD void fd32p_wait_bar(uint32_t bar) {
if (fd32p_mbar_try(bar)) return;
const uint64_t t0 = fd32p_gtime();
while (!fd32p_mbar_try(bar))
if (fd32p_gtime() - t0 > 20000000ull) __trap();
}
''')

_src_m16_mbar_expect = '''M32D void m16trace_59fcb5b72994_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
M32D void m16trace_59fcb5b72994_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_pool32_store = '''IFD void r3_pool32_pooler_d9_cap2_a_m32x_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_store(float* p, float v) { *p = v; }
template <int FMT> struct M32xFmt;
template <> struct M32xFmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_prmt = _cuda_variant(_src_prmt_6f9e, (
('''6
''', '''6
#ifndef NTMAX_
#define NTMAX_ 4
#endif
'''),
('''#ifndef C2_WS_BASE1
#define C2_WS_BASE1 0
#define C2_WS_BASE2 0
#endif
#define PHASE_BASE(MODE) ((MODE)==1?C2_WS_BASE1:C2_WS_BASE2)
''', '''
'''),
))

_src_tma_x = '''__device__ __forceinline__ void tma_x(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
'''

_src_wgmma_wait = '''template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
'''

_src_v18s_gtime = ('''SM3D uint64_t v18s_gtime() {
''' + _dd_blk025 + '''SM3D void v18s_wait_bar(uint32_t bar) {
if (v18s_mbar_try(bar)) return;
const uint64_t t0 = v18s_gtime();
while (!v18s_mbar_try(bar))
if (v18s_gtime() - t0 > 20000000ull) __trap();
}
''')

_src_f1_spin = '''__device__ __forceinline__ void f1_spin(const unsigned* p, unsigned want) {
if (f1_ld_rlx(p) != want) {
const uint64_t t0 = v18s_gtime();
while (f1_ld_rlx(p) != want) {
__nanosleep(32);
if (v18s_gtime() - t0 > 2000000000ull) __trap();
}
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
'''

_src_cpssm_order_point = '''CPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) dd_cap2_b_cpssm_never(p);
}
CPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
'''

_src_ldq64 = '''__device__ __forceinline__ u64 ldq64(const void* p) { u64 v; asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ u32 ldq32(const void* p) { u32 v; asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
'''

_src_qkv16_patch = '''template <int NR>
IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_patch(uint32_t (&A)[NR], uint32_t e) {
const uint32_t reg = (e >> 8) & 31u;
const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
for (int r = 0; r < NR; ++r)
if (reg == (uint32_t)r) A[r] ^= xr;
}
'''

_src_m16_never = '''__device__ __noinline__ void m16trace_59fcb5b72994_never(void* p) { asm volatile("trap;"); }
M32D void m16trace_59fcb5b72994_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) m16trace_59fcb5b72994_never(p);
}
'''

_src_m32x_q_mul = ('''IFD uint32_t m32x_q_mul(uint32_t a, uint32_t scale) {
uint32_t d;
 asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(scale));
return d;
}
IFD uint32_t m32x_q_mask_bias(uint32_t a) {
''' + _dd_blk094 + '''''')

_src_smallm2_rank = ('''SMALLM2D uint32_t smallm2_rank() {
''' + _dd_blk022 + '''SMALLM2D uint32_t smallm2_mapa(uint32_t a, uint32_t rank) {
''' + _dd_blk007 + '''''')

_src_ex2_poly = '''__device__ __forceinline__ float ex2_poly(float x) {
x = fmaxf(x, -127.f);
const float j = floorf(x);
const float f = x - j;
float p = fmaf(f, 0.0790209f, 0.2249424f);
p = fmaf(f, p, 0.6960656f);
p = fmaf(f, p, 0.9999893f);
return __int_as_float(__float_as_int(p) + ((int)j << 23));
}
'''

_src_fd32p_mul = _cuda_variant(_src_m32x_q_mul, (
('''IFD uint32_t m32x_q_mask_bias(uint32_t a) {
''', '''IFD uint32_t fd32p_mask_bias(uint32_t a) {
'''),
('''IFD uint32_t m32x_q_mul(uint32_t a, uint32_t scale) {
''', '''IFD uint32_t fd32p_mul(uint32_t a, uint32_t scale) {
'''),
))

_src_smallm2_never = '''constexpr int smallm2_o95_pre = 1;
__device__ __noinline__ void smallm2_never(void* p) { asm volatile("trap;"); }
SMALLM2D void smallm2_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) smallm2_never(p);
}
'''

_src_c2_tma_copy3_4c6f = _cuda_variant(_src_c2_tma_copy3, (
('''#if NTMAX_ == 1
''', ''),
))

_src_q_tma3 = '''QD void q_tma3(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");
}
'''

_src_cpssm_ldxd = '''template <bool CG> __device__ __forceinline__ uint4 dd_cap2_b_cpssm_ldxd(const void* p) {
if constexpr (CG) {
uint4 v;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
} else {
return dd_cap2_b_cpssm_ldx(p);
}
}
'''

_src_to_e4m3x2 = (_cuda_to_e4m3x2 + '''
''' + _cuda_ex2 + '''
''')

_src_ldg_ncf = (_cuda_ldg_ncf + '''
''' + _cuda_ldg_nc64 + '''
''')

_src_qkv16_st_async4 = ('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''' + _dd_blk003 + '''''')

_src_ol_wait = '''OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
'''

_src_rl_wait = '''OD void rl_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void rl_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
'''

_src_pool32_patch = _cuda_variant(_src_qkv16_patch, (
('''IFD void r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''IFD void r3_pool32_pooler_d9_cap2_a_m32x_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_gpu_fence = '''__device__ __forceinline__ void gpu_fence() {
#if OKC_FENCEAR
asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
__threadfence();
#endif
}
__device__ __forceinline__ void red_f32(float* a, float x) {
asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
'''

_src_ldg_nc_9149 = (_cuda_ldg_nc + '''
''' + _cuda_ldg_ncf + '''
''')

_src_q_tma = '''QD void q_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
'''

_src_cp_async16_pred = '''__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
asm volatile("{\\n .reg .pred q;\\n setp.ne.b32 q, %3, 0;\\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\\n}\\n"
::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
'''

_src_st_silu_mul = '''__device__ __forceinline__ float st_silu_mul(float x, float up) {
float v;
asm("{ .reg .f32 t,e,d,s; mul.ftz.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 e,t; add.ftz.f32 d,e,0f3F800000; div.approx.ftz.f32 s,%1,d; mul.ftz.f32 %0,s,%2; }"
: "=f"(v) : "f"(x),"f"(up)); return v;
}
'''

_src_qkv5_store = '''SMD void qs_literal_owner5_decode5_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void qs_literal_owner5_decode5_store(float* p, float v) { *p = v; }
template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_pdl_wait = (_cuda_pdl_wait + '''
''' + _cuda_pdl_launch + '''
''')

_src_ldg_nc = (_cuda_ldg_nc + '''
__device__ __forceinline__ u32 ldg_nc32(const void* p) { u32 v; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
''')

_src_smallm2_mbar_expect = '''SMALLM2D void smallm2_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
SMALLM2D void smallm2_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_qkv5_patch = _cuda_variant(_src_pool32_patch, (
('''IFD void r3_pool32_pooler_d9_cap2_a_m32x_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''SMD void qs_literal_owner5_decode5_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_qkv16_mbar_try = '''IFD bool r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mbar_try(uint32_t bar) {
uint32_t ok;
asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
" selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
return ok != 0;
}
'''

_src_ld_dep4f = '''__device__ __forceinline__ float4 ld_dep4f(const void* p) {
float4 v; asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ float bflo(u32 w) { return __uint_as_float(w << 16); }
'''

_src_pool32_st_async4 = ('''IFD void r3_pool32_pooler_d9_cap2_a_m32x_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''' + _dd_blk003 + '''''')

_src_pdl_launch = (_cuda_pdl_launch + '''
''' + _cuda_pdl_prefetch + '''
''')

_src_v18d_native_mbar_expect = '''SMD void v18d_native_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
SMD void v18d_native_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_m16_store = '''M32D void m16trace_59fcb5b72994_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
M32D void m16trace_59fcb5b72994_store(float* p, float v) { *p = v; }
template <int FMT> struct M32Fmt;
template <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_v18s_rank = _cuda_variant(_src_smallm2_rank, (
('''SMALLM2D uint32_t smallm2_mapa(uint32_t a, uint32_t rank) {
''', '''SM3D uint32_t v18s_mapa(uint32_t a, uint32_t rank) {
'''),
('''SMALLM2D uint32_t smallm2_rank() {
''', '''SM3D uint32_t v18s_rank() {
'''),
))

_src_cmb28_trap = '''__device__ __noinline__ void cmb28_trap() { asm volatile("trap;"); }
__device__ __forceinline__ uint4 cmb28_ldy(const uint4* p) {
uint4 v;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v;
}
'''

_src_qkv16_smem_u32 = _source_qkv16_names(('''IFD uint32_t qkv16_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
IFD uint32_t qkv16_rank() {
''' + _dd_blk022 + ''''''))

_src_m16_patch = _cuda_variant(_src_qkv5_patch, (
('''SMD void qs_literal_owner5_decode5_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''M32D void m16trace_59fcb5b72994_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_warp_sum = ('''__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
return v;
}
''' + _cuda_cl_rank + '''
''')

_src_st1_bar_init = '''__device__ __forceinline__ void st1_bar_init(unsigned long long* b) {
if(threadIdx.x==0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((u32)__cvta_generic_to_shared(b)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
}
'''

_src_smallm2_order_point = '''SMALLM2D void smallm2_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) smallm2_never(p);
}
SMALLM2D uint32_t smallm2_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
'''

_src_META_DONE = '''struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)
__device__ __noinline__ void cmb28l_trap() { asm volatile("trap;"); }
'''

_src_LIVE_F32_SOURCE = '''#define FD32_RSTEP 1
#define FD32_SYNC 1
#define FD32_RPH 1
#define FD32_KL 4
struct FD32Args {
float* part; unsigned* cnt; const uint4* wf; const float* bias;
int* ids; float* tw; int* meta; float* ss; const int* ls; const float* gs1; const float* gs2;
float* lg;
};
'''

_src_v18s_never = '''constexpr int v18s_o95_pre = 2;
__device__ __noinline__ void v18s_never(void* p) { asm volatile("trap;"); }
SM3D void v18s_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) v18s_never(p);
}
'''

_src_smem_u32_5859 = '''
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
'''

_src_qkv5_st_async4 = ('''SMD void qs_literal_owner5_decode5_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''' + _dd_blk003 + '''''')

_src_cpssm_store = '''CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }
template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_cpssm_patch = _cuda_variant(_src_m16_patch, (
('''M32D void m16trace_59fcb5b72994_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_st_async4 = '''__device__ __forceinline__ void st_async4(u32 a, u32 bar, float x, float y, float z, float w) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2,%3,%4,%5}, [%1];"
:: "r"(a), "r"(bar), "f"(x), "f"(y), "f"(z), "f"(w) : "memory"); }
'''

_src_pool32_mbar_try = _cuda_variant(_src_qkv16_mbar_try, (
('''IFD bool r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_mbar_try(uint32_t bar) {
''', '''IFD bool r3_pool32_pooler_d9_cap2_a_m32x_mbar_try(uint32_t bar) {
'''),
))

_src_LtContext = '''struct LtContext {
cublasLtHandle_t handle = nullptr;
torch::Tensor workspace;
explicit LtContext(torch::Tensor ws) : workspace(ws) {
c10::cuda::CUDAGuard guard(ws.device());
LT_OK(cublasLtCreate(&handle));
}
~LtContext() { if (handle) cublasLtDestroy(handle); }
};
'''

_src_bulk_g2s = '''__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
'''

_src_GP2P2 = '''extern "C" __global__ void __launch_bounds__(256)
permute_x_kernel(const u32* x, u32* xp, int M) {
const int i = blockIdx.x * 256 + threadIdx.x;
const int k = i & 31;
const int old = (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2);
xp[i] = x[old];
}
'''

_src_m16_st_async4 = _cuda_variant(_src_qkv5_st_async4, (
('''SMD void qs_literal_owner5_decode5_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''', '''M32D void m16trace_59fcb5b72994_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
'''),
))

_src_m32x_q_mbar_expect = '''IFD void m32x_q_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
IFD void m32x_q_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_cpssm_p98_trig = ('''__device__ __forceinline__ void dd_cap2_b_cpssm_p98_trig() {
''' + _dd_blk073 + '''}
__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }
''')

_src_LIVE_F16_SOURCE_35df = '''#define F16_LIGHT 1
#define F16_TS 0
#define F16_RBASE 256
struct F16Args {
float* part; unsigned* cnt; const uint4* wf; const float* bias;
int* ids; float* tw; int* meta; float* ss; const int* ls; const float* gs1; const float* gs2;
unsigned long long* ts;
};
'''

_src_smallm2_patch = _cuda_variant(_src_cpssm_patch, (
('''CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''SMALLM2D void smallm2_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_fd32p_mbar_expect = '''IFD void fd32p_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
IFD void fd32p_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_smallm2_store = '''SMALLM2D void smallm2_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMALLM2D void smallm2_store(float* p, float v) { *p = v; }
template <int FMT> struct Smallm2Fmt;
template <> struct Smallm2Fmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_v18s_mbar_expect = '''SM3D void v18s_mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
SM3D void v18s_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
'''

_src_cp16_74f0 = '''__device__ __forceinline__ void cp16(u32 dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
'''

_src_qkv5_mbar_try = _cuda_variant(_src_pool32_mbar_try, (
('''IFD bool r3_pool32_pooler_d9_cap2_a_m32x_mbar_try(uint32_t bar) {
''', '''SMD bool qs_literal_owner5_decode5_mbar_try(uint32_t bar) {
'''),
))

_src_v18d_native_patch = _cuda_variant(_src_smallm2_patch, (
('''SMALLM2D void smallm2_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''SMD void v18d_native_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_red_v2 = '''__device__ __forceinline__ void red_v2(float* a, float x, float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
#else
red_f32(a, x); red_f32(a + 1, y);
#endif
}
'''

_src_ldw = ('''
typedef unsigned int u32;
''' + _dd_blk097 + '''''')

_src_smem_u32_f16b = '''__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) {
u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
'''

_src_qkv16_cl_arrive = _source_qkv16_names('''IFD void qkv16_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
IFD void qkv16_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
''')

_src_o32_arrive = '''OD void r3_o32_o_direct_a_ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t r3_o32_o_direct_a_ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
'''

_src_rcp_rn_fast = '''__device__ __forceinline__ float rcp_rn_fast(float x) {
float r;
asm("{\\n\\t.reg .f32 r0_, d_;\\n\\trcp.approx.ftz.f32 r0_, %1;\\n\\tfma.rn.f32 d_, %1, r0_, 0fBF800000;\\n\\tneg.f32 d_, d_;\\n\\t"
"fma.rn.f32 %0, r0_, d_, r0_;\\n\\t}" : "=f"(r) : "f"(x));
return r;
}
'''

_src_m16_mbar_try = _cuda_variant(_src_qkv5_mbar_try, (
('''SMD bool qs_literal_owner5_decode5_mbar_try(uint32_t bar) {
''', '''M32D bool m16trace_59fcb5b72994_mbar_try(uint32_t bar) {
'''),
))

_src_ldsm_x4_t = '''__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
'''

_src_v18d_native_never = '''__device__ __noinline__ void v18d_native_never(void* p) { asm volatile("trap;"); }
SMD void v18d_native_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) v18d_native_never(p);
}
'''

_src_pool32_smem_u32 = ('''IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_rank() {
''' + _dd_blk022 + '''''')

_src_m32x_q_patch = _cuda_variant(_src_smallm2_patch, (
('''SMALLM2D void smallm2_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''IFD void m32x_q_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_pp_b2q_tt_v10_m32x__Q_ad96 = '''template <int FMT> struct M32xQFmt;
template <> struct M32xQFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32xQFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32xQFmt<2> { static constexpr int NL = 8, NA = 2; };
'''

_src_v18s_patch = _cuda_variant(_src_smallm2_patch, (
('''SMALLM2D void smallm2_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''SM3D void v18s_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_fd32p_patch = _cuda_variant(_src_m32x_q_patch, (
('''IFD void m32x_q_patch(uint32_t (&A)[NR], uint32_t e) {
''', '''IFD void fd32p_patch(uint32_t (&A)[NR], uint32_t e) {
'''),
))

_src_smallm2_st_async4 = _cuda_variant(_src_smallm2_cl_wait, (
('''SMALLM2D void smallm2_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
''', ''),
))

_src_pp_dd_decodediet_CPSSM = '''template <int CN_, int CK_> struct dd_cap2_b_cpssm_lpp_on {
static constexpr bool P = CN_ == 4096 && CK_ == 8192, U = CN_ == 8192 && CK_ == 4096;
static constexpr bool v = P ? false : (U ? true : false);
static constexpr int pf = P ? 6 : (U ? 0 : 0);
};
'''

_src_v18s_order_point = '''SM3D void v18s_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) v18s_never(p);
}
SM3D uint32_t v18s_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
'''

_src_v18d_native_st_async4 = _cuda_variant(_src_smallm2_st_async4, (
('''SMALLM2D void smallm2_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
''', '''SMD void v18d_native_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
'''),
))

_src_cpssm_mbar_try = _cuda_variant(_src_m16_mbar_try, (
('''M32D bool m16trace_59fcb5b72994_mbar_try(uint32_t bar) {
''', '''CPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {
'''),
))

_src_mbar_try = '''__device__ __forceinline__ u32 mbar_try(u32 bar, u32 par) {
u32 ok; asm volatile("{.reg .pred p_; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p_, [%1], %2; selp.u32 %0, 1, 0, p_;}"
: "=r"(ok) : "r"(bar), "r"(par) : "memory"); return ok; }
'''

_src_lds128s = ('''// group and the per-chunk/per-tile parts are compile-time constants).
''' + _cuda_lds128s + '''
''')

_src_go_b08e = '''template <> struct Mma<32> { __device__ static void go(float (&d)[16], uint4 a, uint64_t desc) { wgmma_n32(d, a, desc); } };
template <> struct Mma<64> { __device__ static void go(float (&d)[32], uint4 a, uint64_t desc) { wgmma_n64(d, a, desc); } };
'''

_src_mbar_init = '''#ifndef OKC_TMA
#define OKC_TMA 0
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
'''

_src_smallm2_never_36f9 = _cuda_variant(_src_smallm2_never, (
('''constexpr int smallm2_o95_pre = 1;
''', ''),
))

_src_v18d_native_store = '''SMD void v18d_native_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void v18d_native_store(float* p, float v) { *p = v; }
template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_c2_tma_wait = '''__device__ __forceinline__ void c2_tma_wait(u32 bar,int parity) {
asm volatile("{ .reg .pred done;\\n"
"TMA_WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done,[%0],%1;\\n"
"@!done bra TMA_WAIT; }"
:: "r"(bar),"r"(parity) : "memory");
}
'''

_src_smallm2_mbar_try = _cuda_variant(_src_cpssm_mbar_try, (
('''CPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {
''', '''SMALLM2D bool smallm2_mbar_try(uint32_t bar) {
'''),
))

_src_ex2_cb06 = (_cuda_ex2 + '''
''' + _cuda_rcpf + '''
''')

_src_cl_rank = (_cuda_cl_rank + '''
''' + _cuda_cl_arrive_relaxed + '''
''')

_src_v18d_native_mbar_try = _cuda_variant(_src_smallm2_mbar_try, (
('''SMALLM2D bool smallm2_mbar_try(uint32_t bar) {
''', '''SMD bool v18d_native_mbar_try(uint32_t bar) {
'''),
))

_src_q_init = '''QD void q_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
'''

_src_smallm2_p98_trig_924f = (_cuda_smallm2_p98_trig + '''
__device__ __noinline__ void smallm2_never(void* p) { asm volatile("trap;"); }
''')

_src_cl_arrive_relaxed = (_cuda_cl_arrive_relaxed + '''
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
''')

_src_prof = '''#endif
#ifdef OKG_PROF
torch::Tensor prof(int64_t nctas) {
auto t = torch::empty({nctas, 8}, torch::dtype(torch::kInt64).device(torch::kCPU));
cudaDeviceSynchronize();
cudaMemcpyFromSymbol(t.data_ptr(), okg::g_prof, nctas * 8 * 8);
return t;
}
'''

_src_m32x_q_store = '''IFD void m32x_q_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
IFD void m32x_q_store(float* p, float v) { *p = v; }
template <int FMT> struct M32xQFmt;
template <> struct M32xQFmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_cpssm_launch = ('''int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
''' + _dd_blk070 + '''''')

_src_bar_arrive_n = '''__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
}
'''

_src_st_load_scale = '''__device__ __forceinline__ uint4 st_load_scale(const u16* sf,int kc,int lane) {
const u16* p=sf+(kc>>3)*256+lane*8;
uint4 v;asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));return v;
}
'''

_src_qkv5_smem_u32 = ('''SMD uint32_t qs_literal_owner5_decode5_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SMD uint32_t qs_literal_owner5_decode5_rank() {
''' + _dd_blk022 + '''''')

_src_pool32_cl_arrive = '''IFD void r3_pool32_pooler_d9_cap2_a_m32x_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
'''

_src_m32x_q_never = '''__device__ __noinline__ void m32x_q_never(void* p) { asm volatile("trap;"); }
IFD void m32x_q_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) m32x_q_never(p);
}
'''

_src_m32x_q_mbar_try = _cuda_variant(_src_smallm2_mbar_try, (
('''SMALLM2D bool smallm2_mbar_try(uint32_t bar) {
''', '''IFD bool m32x_q_mbar_try(uint32_t bar) {
'''),
))

_src_v18s_mbar_try = _cuda_variant(_src_smallm2_mbar_try, (
('''SMALLM2D bool smallm2_mbar_try(uint32_t bar) {
''', '''SM3D bool v18s_mbar_try(uint32_t bar) {
'''),
))

_src_fd32p_mbar_try = _cuda_variant(_src_m32x_q_mbar_try, (
('''IFD bool m32x_q_mbar_try(uint32_t bar) {
''', '''IFD bool fd32p_mbar_try(uint32_t bar) {
'''),
))

_src_fd32p_store = '''IFD void fd32p_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
IFD void fd32p_store(float* p, float v) { *p = v; }
template <int FMT> struct M32xFmt;
template <> struct M32xFmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_v18d_native_launch = ('''int v18d_native_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
''' + _dd_blk070 + '''''')

_src_v18s_p97_trig = ('''__device__ __forceinline__ void v18s_p97_trig() {
''' + _dd_blk073 + '''}
__device__ __noinline__ void v18s_never(void* p) { asm volatile("trap;"); }
''')

_src_hmul2_hi_83dd = '''__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
u32 d;
asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
 "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
return d;
}
'''

_src_bf2f_dd51 = '''typedef unsigned short u16;
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}
'''

_src_v18s_store = '''SM3D void v18s_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SM3D void v18s_store(float* p, float v) { *p = v; }
template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
'''

_src_fd32p_never = '''__device__ __noinline__ void fd32p_never(void* p) { asm volatile("trap;"); }
IFD void fd32p_order_point(int m, void* p) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) fd32p_never(p);
}
'''

_src_f1_e = '''__device__ __forceinline__ int f1_e(int c, int warp) { return ((c >> 1) & 31) * 8 + (warp >> 2); }
__device__ __forceinline__ int f1_k(int c, int warp, int lane) { return (c >> 6) * 4096 + 4 * (32 * (4 * (c & 1) + (warp & 3)) + lane); }
'''

_src_hmul2_hi = _cuda_variant(_src_hmul2_hi_83dd, (
(''' "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
''', '''"mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
'''),
))

_src_m16_smem_u32 = ('''M32D uint32_t m16trace_59fcb5b72994_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
M32D uint32_t m16trace_59fcb5b72994_rank() {
''' + _dd_blk022 + '''''')

_src_smallm2_launch = ('''int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
''' + _dd_blk070 + '''''')

_src_mbar_try_328c = '''__device__ __forceinline__ u32 mbar_try(u32 bar, u32 par) {
u32 ok; asm volatile("{.reg .pred p_; mbarrier.try_wait.parity.shared::cta.b64 p_, [%1], %2; selp.u32 %0, 1, 0, p_;}"
: "=r"(ok) : "r"(bar), "r"(par) : "memory"); return ok; }
'''

_src_bfhi = '''__device__ __forceinline__ float bfhi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ u32 f2bf2(float lo, float hi) {
u32 d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
'''

_src_LIVE_F16_SOURCE_fedb = '''template <int CN_, int CK_> struct dd_cap2_b_cpssm_lpp_on {
static constexpr bool P = CN_ == 4096 && CK_ == 8192, U = CN_ == 8192 && CK_ == 4096;
static constexpr bool v = P ? true : (U ? true : false);
static constexpr int pf = 0;
};
'''

_src_mbar_init_n = '''__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
#endif
}
'''

_src_cpssm_lpp_pfl2 = '''__device__ __forceinline__ void dd_cap2_b_cpssm_lpp_pfl2(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes));
#endif
}
'''

_src_cp_async_mbar_arrive = '''__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
'''

_src_v18s_launch = ('''int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
''' + _dd_blk070 + '''''')

_src_bf2f = ('''__device__ __forceinline__ float bf2f(u32 bits16) { return __uint_as_float(bits16 << 16); }
''' + _cuda_round_bf16 + '''
''')

_src_st_shared4 = '''__device__ __forceinline__ uint4 st_shared4(const u32* p) {
uint4 v;const u32 a=(u32)__cvta_generic_to_shared(p);
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(a));
return v;
}
'''

_src_cl_wait = '''__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
'''

_src_qkv5_cl_arrive = '''SMD void qs_literal_owner5_decode5_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void qs_literal_owner5_decode5_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
'''

_src_lds128_7d0f = '''__device__ __forceinline__ uint4 lds128(const void* p) {
uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
'''

_src_q_addr = (_cuda_device_header + '''#include <algorithm>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
''')

_src_cl_done = '''__device__ __forceinline__ void cl_done(const Params& p) {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
if (threadIdx.x == 0) {
int* bar = p.bar + cl_gid(p);
if (atomicAdd(bar, 1) == 3 * p.cs - 1) *bar = 0;
}
#endif
}
'''

_src_cp_commit_794c = '''__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
'''

_src_st_async2 = '''__device__ __forceinline__ void st_async2(u32 a, u32 bar, float x, float y) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%2,%3}, [%1];"
:: "r"(a), "r"(bar), "f"(x), "f"(y) : "memory"); }
'''

_src_LIVE_NR8_FOLD_e241 = '''template <> struct Smallm2Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Smallm2Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Smallm2Fmt<3> { static constexpr int NL = 6, NA = 2; };
'''

_src_cp16 = '''__device__ __forceinline__ void cp16(void* dst, const void* src, int sz) {
u32 d = (u32)__cvta_generic_to_shared(dst);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(sz) : "memory");
}
'''

_src_cpssm_fence_init = '''CPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
'''

_src_m16_cl_arrive = '''M32D void m16trace_59fcb5b72994_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
M32D void m16trace_59fcb5b72994_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
'''

_src_rope_sc = (_cuda_rope_sc + '''
''')

_src_o32_addr = ('''
''' + _cuda_device_header + '''#define OD __device__ __forceinline__
OD uint32_t r3_o32_o_direct_a_ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
''')

_src_fd32_arrive = '''__device__ __forceinline__ void fd32_arrive(unsigned* cnt, int tid) {
#if FD32_SYNC
__syncthreads();
if (tid == 0) fd32_red_rel(cnt, 1u);
#else
__threadfence();
__syncthreads();
if (tid == 0) atomicAdd(cnt, 1u);
#endif
}
'''

_src_pdiv = '''__device__ __forceinline__ void pdiv(int p, int page, float ipg, int& pq, int& pr) {
pq = __float2int_rz((float)p * ipg); pr = p - pq * page;
if (pr < 0) { --pq; pr += page; } else if (pr >= page) { ++pq; pr -= page; } }
'''

_src_gperm_col = '''#if KS_ALL || NTMAX_ != 4
#error global_permutation_requires_reuse64_ks1_ntcap8
#endif
__device__ __forceinline__ int gperm_col(int c) {
return (c & ~63) | ((c & 12) << 2) | ((c & 2) << 2) | ((c & 48) >> 3) | (c & 1);
}
'''

_src_qkv16_smem_optin = ('''static int r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_smem_optin() {
''' + _dd_blk011 + '''}
''')

_src_LIVE_F16_SOURCE = '''template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };
'''

_src_dsw_q_d032 = '''template <> struct M32xQFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32xQFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32xQFmt<3> { static constexpr int NL = 6, NA = 2; };
'''

_src_smallm2_smem_u32 = ('''SMALLM2D uint32_t smallm2_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SMALLM2D uint32_t smallm2_rank() {
''' + _dd_blk022 + '''''')

_src_fdiv_i = '''__device__ __forceinline__ int fdiv_i(int x, int d) {
const float rd = __fdividef(1.f, __int2float_rn(d));
int q = __float2int_rz(__int2float_rn(x) * rd);
const int r = x - q * d;
q += (r >= d) - (r < 0);
return q;
}
'''

_src_sigm_45b6 = '''__device__ __forceinline__ float sigm(float x) {
#if OKC_TANHSIG
float t;
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
return fmaf(0.5f, t, 0.5f);
#else
return __fdividef(1.f, 1.f + __expf(-x));
#endif
}
'''

_src_LIVE_F32_SOURCE_43e4 = '''template <> struct M32xFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32xFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32xFmt<3> { static constexpr int NL = 6, NA = 2; };
'''

_src_st_mul_hi = '''__device__ __forceinline__ u32 st_mul_hi(u32 a, u32 b) {
u32 d;
 asm("{ .reg .b16 lo, hi; .reg .b32 ss; mov.b32 {lo,hi}, %2; mov.b32 ss, {hi,hi}; mul.rn.bf16x2 %0, %1, ss; }"
: "=r"(d) : "r"(a), "r"(b)); return d;
}
'''

_src_rcpf = (_cuda_rcpf + '''
__device__ __forceinline__ float bf2f(u32 bits16) { return __uint_as_float(bits16 << 16); }
''')

_src_v18d_native_smem_u32 = ('''SMD uint32_t v18d_native_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SMD uint32_t v18d_native_rank() {
''' + _dd_blk022 + '''''')

_src_wg_fence = '''__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
'''

_src_smallm2_fence_init = '''SMALLM2D void smallm2_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMALLM2D void smallm2_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
'''

_src_LIVE_F1_SOURCE = '''template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };
'''

_src_r8_rt_mt_M16TRACE_SOURCES_144a = '''template <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };
'''

_src_mbar_arrive = '''__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
'''

_src_f8_issue_x = '''__device__ __forceinline__ void f8_issue_x(const float* __restrict__ x32, unsigned char* sr, int tid, int c) {
#if F8_RW == 8
f8_issue_xe(x32, sr, tid, c);
#else
f8_issue(x32, 8192, sr + 65536, tid, c);
#endif
}
'''

_src_pool32_smem_optin = ('''static int r3_pool32_pooler_d9_cap2_a_m32x_smem_optin() {
''' + _dd_blk011 + '''}
''')

_src_ld_row4f = '''__device__ __forceinline__ float4 ld_row4f(const void* p) {
float4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v;
}
'''

_src_cp_async_cg = '''__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
u32 d = (u32)__cvta_generic_to_shared(dst);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
'''

_src_bf2f_4c72 = _cuda_variant(_src_bf2f_dd51, (
('''typedef unsigned short u16;
''', ''),
))

_src_cp_async_ca = (_cuda_cp_async_ca + '''
''')

_src_t1_wait = '''__device__ __forceinline__ void t1_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void t1_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
'''

_src_pp_BUNDLE_QKV = '''template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };
'''

_src_lds128_e7de = '''__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
'''

_src_cap_int = '''uint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
uint32_t v = 0;
size_t written = 0;
cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &written);
return v;
}
'''

_src_q_desc = '''QD uint64_t q_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD uint64_t q_time() {uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
'''

_src_cp_commit = '''__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\\n" ::"n"(N)); }
'''

_src_ld_row4 = '''__device__ __forceinline__ uint4 ld_row4(const void* p) {
uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
'''

_src_pdl_load_u4 = _cuda_variant(_src_pdl_prefetch, (
((_cuda_pdl_prefetch + '''
'''), ''),
))

_src_IG_O = '''extern "C" __global__ void __launch_bounds__(128,1) ig_o_pdl(
 const uint4* wc,const uint4* wr,const uint2* fm,const u16* x,u16* out,int m,int N,float os) {
 mmc_body<1024,1,4,1,4>(wc,wr,fm,x,out,m,N,os);
}
'''

_src_dsw_g = '''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace cg = cooperative_groups;
namespace okg {'''

_src_qkv5_smem_optin = ('''static int qs_literal_owner5_decode5_smem_optin() {
''' + _dd_blk011 + '''}
''')

_src_tfor = '''template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
for (int e0 = 0; e0 < N; e0 += NTH) {
const int e = e0 + tid;
if ((N % NTH) == 0 || e < N) f(e);
}
}
'''

_src_rs_base = '''template <int V>
__device__ __forceinline__ int rs_base(int lane) {
int base = 0, n = V;
#pragma unroll
for (int o = 16; o > 0; o >>= 1)
if (n >= 2) {
if (lane & o) base += n / 2;
n /= 2;
}
return base;
}
'''

_src_st_ldw = '''__device__ __forceinline__ uint4 st_ldw(const uint4* p) {
uint4 v;
 asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
'''

_src_m32x_q_smem_u32 = ('''IFD uint32_t m32x_q_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
IFD uint32_t m32x_q_rank() {
''' + _dd_blk022 + '''''')

_src_ol_addr = ('''
''' + _cuda_device_header + '''#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
''')

_src_rl_addr = ('''
''' + _cuda_device_header + '''#define OD __device__ __forceinline__
OD uint32_t rl_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
''')

_src_smallm2_cl_arrive = '''SMALLM2D void smallm2_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMALLM2D void smallm2_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
'''

_src_qkv16_ldx = ('''IFD uint4 r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_ldx(const void* p) {
''' + _dd_blk052 + '''''')

_src_ldg_stream = '''__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
uint4 v;
 asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
'''

_src_fd32p_smem_u32 = ('''IFD uint32_t fd32p_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
IFD uint32_t fd32p_rank() {
''' + _dd_blk022 + '''''')

_src_v18s_smem_u32 = ('''SM3D uint32_t v18s_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SM3D uint32_t v18s_rank() {
''' + _dd_blk022 + '''''')

_src_f1_ldx4 = '''__device__ __forceinline__ float4 f1_ldx4(const float* p) {
float4 v;
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
return v;
}
'''

_src_ldg_stream_ccae = _cuda_variant(_src_ldg_stream, (
(''' asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
''', '''asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
'''),
))

_src_c2db_global4 = '''__device__ __forceinline__ uint4 c2db_global4(const u32* p) {
uint4 v;
asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory");
return v;
}
'''

_src_v18d_native_cl_arrive = '''SMD void v18d_native_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void v18d_native_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
'''

_src_m16_smem_optin = _cuda_variant(_src_qkv5_smem_optin, (
('''static int qs_literal_owner5_decode5_smem_optin() {
''', '''static int m16trace_59fcb5b72994_smem_optin() {
'''),
))

_src_qkv16_store = _source_qkv16_names('''IFD void qkv16_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
IFD void qkv16_store(float* p, float v) { *p = v; }
''')

_src_v18s_fence_init = '''SM3D void v18s_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SM3D void v18s_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
'''

_src_round_bf16_pair = (_cuda_round_bf16_pair + '''
''')

_src_pr8 = '''__device__ __forceinline__ float pr8(float x) {
#if OKC_PROBE_O8
return __half2float(__nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3), __NV_E4M3));
#else
return x;
#endif
}
'''

_src_o32_launch = '''int r3_o32_o_direct_a_ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''

_src_qb_launch = '''int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
 switch(id){@@CASES@@ default:return -99;}
}
'''

_src_ol_launch = '''int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''

_src_rl_launch = '''int rl_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''


import types as _stock_types
import torch as _stock_torch
import torch.nn.functional as _stock_F
from sgl_kernel.flash_attn import flash_attn_with_kvcache as _stock_flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types as _stock_scalar_types
from torch import nn as _stock_nn
from sglang.kernels.ops.activation.activation import silu_and_mul as _stock_silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache as _stock_store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm as _stock_moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting as _stock_FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate as _stock_FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm as _stock_FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import fused_post_expert_norm_weighted_sum as _stock_fused_post_expert_norm_weighted_sum
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm as _stock_FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size as _stock_moe_align_block_size
from sglang.srt.layers.muse_spark_layers import MuseSpark1xNormPreservingResidualConnection as _stock_MuseSpark1xNormPreservingResidualConnection, MuseSpark1xRMSNorm as _stock_MuseSpark1xRMSNorm, MuseSpark1xRMSNormWithInputScale as _stock_MuseSpark1xRMSNormWithInputScale
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace as _stock_marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin as _stock_prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as _stock__bf16_gemm_dispatch_impl



_stock_HIDDEN = 8192
_stock_RMS_EPS = 1e-05
_stock_POST_NORM_EPS = 1e-08
_stock_FP8 = _stock_torch.float8_e4m3fn
_stock_N_EXPERTS = 256
_stock_TOP_K = 8
_stock_LOCAL_EXPERTS = 32
_stock_D_EXPERT = 4096
_stock_ROUTER_FP32_MAX_TOKENS = 8
_stock_SLICED_UNPOOL_MAX_TOKENS = 8
_stock_UNPOOL_SLICE = _stock_HIDDEN // 8
_stock_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
_stock_ROPE_POSITIONS = 1 << 21
_stock_ROPE_THETA = 500000.0

def _stock__gemm(x, w):
  return _stock__bf16_gemm_dispatch_impl(x, w, None)

def _stock__param(w):
  return _stock_nn.Parameter(w.contiguous(), requires_grad=False)

def _stock__norm(cls, w, size, eps, **kw):
  norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
  if w is not None:
    norm.weight = _stock__param(w)
    norm.precompute_effective_weight()
  return norm

def _stock__residual(w):
  gate = _stock_MuseSpark1xNormPreservingResidualConnection(_stock_HIDDEN, temperature=0.3)
  gate.gate = _stock__param(w)
  gate.precompute_coefficients()
  return gate

def _stock__marlin_bank(weights):
  device = weights['w13'].device
  layer = _stock_types.SimpleNamespace(quant_config=_stock_types.SimpleNamespace(group_size=16), moe_runner_config=_stock_types.SimpleNamespace(is_gated=True), intermediate_size_per_partition=weights['w13'].shape[1] // 2, params_dtype=_stock_torch.bfloat16, w13_weight=weights['w13'].contiguous(), w2_weight=weights['w2'].contiguous(), w13_weight_scale=weights['w13_sf'].contiguous(), w2_weight_scale=weights['w2_sf'].contiguous(), w13_weight_scale_2=weights['w13_gs'].contiguous(), w2_weight_scale_2=weights['w2_gs'].contiguous())
  _stock_prepare_moe_nvfp4_layer_for_marlin(layer)
  expert_map = _stock_torch.full((_stock_N_EXPERTS,), -1, dtype=_stock_torch.int32, device=device)
  expert_map[:_stock_LOCAL_EXPERTS] = _stock_torch.arange(_stock_LOCAL_EXPERTS, dtype=_stock_torch.int32, device=device)
  return {'w13': layer.w13_weight.data, 'w13_s': layer.w13_weight_scale.data, 'w13_gs': layer.w13_weight_scale_2.data, 'w2': layer.w2_weight.data, 'w2_s': layer.w2_weight_scale.data, 'w2_gs': layer.w2_weight_scale_2.data, 'expert_map': expert_map, 'size_n': layer.intermediate_size_per_partition, 'workspace': _stock_marlin_make_workspace(device, max_blocks_per_sm=4)}

def _stock_prepare(weights):
  device = weights['qkv_gate'].device
  router = weights['router']
  hi = router.to(_stock_torch.bfloat16)
  lo = (router - hi.float()).to(_stock_torch.bfloat16)
  inv_freq = 1.0 / _stock_ROPE_THETA ** (_stock_torch.arange(0, 64, 2, dtype=_stock_torch.float, device=device) / 64)
  freqs = _stock_torch.einsum('i,j -> ij', _stock_torch.arange(_stock_ROPE_POSITIONS, dtype=_stock_torch.float, device=device), inv_freq)
  pre_ffn = _stock__norm(_stock_MuseSpark1xRMSNorm, weights['pre_ffn_norm'], _stock_HIDDEN, _stock_RMS_EPS)
  next_pre_attn = _stock__norm(_stock_MuseSpark1xRMSNorm, weights['next_pre_attn_norm'], _stock_HIDDEN, _stock_RMS_EPS)
  post_attn = _stock__norm(_stock_MuseSpark1xRMSNorm, None, _stock_HIDDEN, _stock_POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=1)
  post_ffn = _stock__norm(_stock_MuseSpark1xRMSNormWithInputScale, weights['post_ffn_norm'], _stock_HIDDEN, _stock_POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=2)
  post_expert = _stock__norm(_stock_MuseSpark1xRMSNormWithInputScale, weights['post_expert_norm'], _stock_D_EXPERT, _stock_POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=2)
  state = {'dense': {name: weights[name].contiguous() for name in ('qkv_gate', 'o', 'pooler', 'unpooler')}, 'router': router.contiguous(), 'router_hi_t': hi.t().contiguous(), 'router_lo_t': lo.t().contiguous(), 'routing': _stock_FusedMuseSparkRouting(expert_bias=weights['router_bias'].float().contiguous(), route_scale=1.0, router_output_multiplier=0.1767766952966369, router_score_division_eps=1e-15), 'cos_sin': _stock_torch.cat((freqs.cos(), freqs.sin()), dim=-1), 'qk_norm': _stock_FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=_stock_RMS_EPS), 'o_norm_gate': _stock_FusedRMSNormGate(_stock_MuseSpark1xRMSNorm(64, eps=_stock_RMS_EPS, has_weight=False), True, 64), 'attn_boundary': _stock_FusedPostNormResidualPreNorm(post_attn, _stock__residual(weights['attn_residual_gate']), pre_ffn), 'ffn_boundary': _stock_FusedPostNormResidualPreNorm(post_ffn, _stock__residual(weights['ffn_residual_gate']), next_pre_attn), 'pre_expert_norm': _stock__norm(_stock_MuseSpark1xRMSNorm, weights['pre_expert_norm'], _stock_D_EXPERT, _stock_RMS_EPS), 'post_expert_w': post_expert._get_effective_weight().detach().to(_stock_torch.bfloat16), 'bank': _stock__marlin_bank(weights), 'side_stream': _stock_torch.cuda.Stream(device), '_modules': (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert)}
  del freqs
  _stock_torch.cuda.synchronize()
  return state

def _stock__experts(x, topk_weights, topk_ids, state):
  bank = state['bank']
  num_tokens, size_k = x.shape
  size_n = bank['size_n']
  gemm1_n = 2 * size_n
  local_ids = bank['expert_map'][topk_ids].contiguous()
  topk_weights = topk_weights.to(_stock_torch.float32).contiguous()
  for block_size_m in _stock_BLOCK_SIZE_M_CANDIDATES:
    if num_tokens * _stock_TOP_K / _stock_LOCAL_EXPERTS / block_size_m < 0.9:
      break
  sorted_ids, block_experts, n_padded = _stock_moe_align_block_size(local_ids, block_size_m, _stock_N_EXPERTS)
  cache2 = _stock_torch.empty((num_tokens * _stock_TOP_K, size_n), device=x.device, dtype=x.dtype)
  cache13 = _stock_torch.empty((num_tokens * _stock_TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
  cache1 = cache13[:num_tokens * _stock_TOP_K * gemm1_n].view(-1, gemm1_n)
  cache3 = cache13[:num_tokens * _stock_TOP_K * size_k].view(-1, size_k)
  common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True, b_q_type=_stock_scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False)
  ws = bank['workspace']
  cache1 = _stock_moe_wna16_marlin_gemm(x, cache1, bank['w13'], None, bank['w13_s'], bank['w13_gs'], None, None, None, ws, sorted_ids, block_experts, n_padded, topk_weights, top_k=_stock_TOP_K, size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
  _stock_silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
  y = _stock_moe_wna16_marlin_gemm(cache2, cache3, bank['w2'], None, bank['w2_s'], bank['w2_gs'], None, None, None, ws, sorted_ids, block_experts, n_padded, topk_weights, top_k=1, size_m=num_tokens * _stock_TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, _stock_TOP_K, size_k)
  return _stock_fused_post_expert_norm_weighted_sum(y, topk_weights, norm_weight=state['post_expert_w'], eps=_stock_POST_NORM_EPS, weight_first=True, slot_expert_ids=local_ids)

def _stock_kernel_fn(data, state):
  cfg = data['config']
  batch, length, tokens = (cfg['batch'], cfg['q_len'], cfg['tokens'])
  hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
  dense = state['dense']
  qkv = _stock__gemm(data['attn_input'], dense['qkv_gate'])
  if cfg['rope_theta']:
    q, k = state['qk_norm'](qkv, data['positions'], state['cos_sin'])
  else:
    q, k = state['qk_norm'](qkv)
  v = qkv[:, hq * d + hkv * d:hq * d + 2 * hkv * d]
  gate = qkv[:, hq * d + 2 * hkv * d:]
  k_cache, v_cache = (data['k_cache'], data['v_cache'])
  scaled = cfg['kv_scale'] != 1.0
  k = k.reshape(tokens, hkv * d)
  if scaled:
    k, v = (k / data['k_scale'], v / data['v_scale'])
  _stock_store_cache(k.to(_stock_FP8).view(_stock_torch.uint8), v.to(_stock_FP8).view(_stock_torch.uint8), k_cache.view(-1, hkv * d).view(_stock_torch.uint8), v_cache.view(-1, hkv * d).view(_stock_torch.uint8), data['cache_loc'], reserved_skip_index=-1)
  window = cfg['window']
  descale = {}
  if scaled:
    descale = dict(k_descale=data['k_scale'].reshape(1, 1).expand(batch, hkv), v_descale=data['v_scale'].reshape(1, 1).expand(batch, hkv))
  out = _stock_flash_attn_with_kvcache(q=q.view(tokens, hq, d).to(_stock_FP8), k_cache=k_cache, v_cache=v_cache, page_table=data['page_table'], cache_seqlens=data['cache_seqlens'], cu_seqlens_q=data['cu_seqlens_q'], max_seqlen_q=length, softmax_scale=cfg['sm_scale'] * cfg['qk_scale_factor'], causal=True, window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data['scheduler_metadata'], **descale)
  if isinstance(out, tuple):
    out = out[0]
  o = state['o_norm_gate'](out.reshape(tokens, hq * d).to(_stock_torch.bfloat16), gate)
  attn_output = _stock__gemm(o, dense['o'])
  split_router = tokens > _stock_ROUTER_FP32_MAX_TOKENS
  ffn_input, stream, router_input = state['attn_boundary'](data['stream'], attn_output, branch_dtype=_stock_torch.bfloat16, router_dtype=None if split_router else _stock_torch.float32)
  main_stream, side_stream = (_stock_torch.cuda.current_stream(), state['side_stream'])
  side_stream.wait_stream(main_stream)
  expert_input = _stock__gemm(ffn_input, dense['pooler'])
  with _stock_torch.cuda.stream(side_stream):
    if split_router:
      logits = _stock_torch.mm(ffn_input, state['router_hi_t'], out_dtype=_stock_torch.float32)
      logits += _stock_torch.mm(ffn_input, state['router_lo_t'], out_dtype=_stock_torch.float32)
    else:
      logits = _stock_F.linear(router_input, state['router'])
    topk_weights, topk_ids = state['routing'](None, logits, _stock_TOP_K, True)
  main_stream.wait_stream(side_stream)
  if not _stock_torch.cuda.is_current_stream_capturing():
    for tensor in (topk_weights, topk_ids):
      tensor.record_stream(main_stream)
  local_ids = (topk_ids - data['local_start']) % _stock_N_EXPERTS
  expert_output = _stock__experts(state['pre_expert_norm'](expert_input), topk_weights, local_ids, state)
  if tokens <= _stock_SLICED_UNPOOL_MAX_TOKENS:
    unpooled = _stock__gemm(expert_output, dense['unpooler'][:_stock_UNPOOL_SLICE])
    ffn_output = _stock_F.pad(unpooled, (0, _stock_HIDDEN - _stock_UNPOOL_SLICE))
  else:
    ffn_output = _stock__gemm(expert_output, dense['unpooler'])
  next_attn_input, stream, _ = state['ffn_boundary'](stream, ffn_output, branch_dtype=_stock_torch.bfloat16)
  return (next_attn_input, stream, topk_ids)

import ctypes
import struct
from typing import TypedDict
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from cuda.bindings import driver as cu
import cupy
from cupy.cuda import compiler as _cupy_compiler
from cupy.cuda import function as _cupy_function
from triton.language.extra import libdevice
from triton.language.extra.cuda import libdevice
from cuda.bindings import driver as _slfcu
from cuda.bindings import nvrtc as _slfnvrtc
import ctypes as _slfctypes
import hashlib
from torch.utils.cpp_extension import load_inline
from cuda.bindings import driver as _m7_cu
from cuda.bindings import nvrtc as _m7_nvrtc
from triton.language.extra.cuda import gdc_wait as _m7_gdc_wait, gdc_launch_dependents as _m7_gdc_launch_dependents
from triton.language.extra.cuda.gdc import gdc_wait as _m7_gdc_wait, gdc_launch_dependents as _m7_gdc_launch_dependents
import threading as _r8_threading
from cuda.bindings import driver as _c2_cu
from cupy.cuda import function as _c2_cupy_function
from cuda.bindings import driver as _c43_cu
from cupy.cuda import function as _c43_cupy_function
import json as _c64_json
import threading as _o95_thr
import hashlib as _b88_h
import hashlib as _f16_hashlib
import time as _f16_time
import hashlib as _f32_hashlib, time as _f32_time
import hashlib as _f8_hashlib
import time as _f8_time
import hashlib as _f1_hashlib
import time as _f1_time
import hashlib as _atd_h
import time as _st1_time
import triton as _nbd_triton
import triton.language as _nbd_tl
import threading as _pb_thr
import time as _pb_time

BF16_CFGS = ((2, 1, 1,), (4, 1, 2,), (8, 2, 2,), (16, 2, 4,), (32, 2, 8,),)
BF16_KSPLIT = 32
BF16_SMEM_MAX = 196608
F32_CFG = {1: (8, 2, 8,), 2: (8, 2, 8,), 3: (8, 2, 8,), 4: (8, 2, 8,), 5: (8, 2, 8,), 6: (8, 2, 8,), 7: (8, 2, 8,), 8: (8, 2, 8,)}
H = 4096
HIDDEN = 8192
I = 4096
MINB = {1: 2, 2: 2, 4: 2}
N_EXPERTS = 256
POS = (((15, 8, 7, 6,), (31, 24, 23, 22,),), ((5, 30, 29, 28,), (21, 14, 13, 12,),), ((2, 27, 26, 25,), (18, 11, 10, 9,),), ((1, 0, 4, 3,), (17, 16, 20, 19,),),)
ROUTER_SRC = ''.join((_src_ldg_stream_f4_0582, _src_cp16, _src_cp_commit_794c, _src_mma16816, _src_ord_key, _src_sigm, _src_top8_row, _src_run, _src_rs_base, _src_f32_router, _src_F32_KERNEL, _src_BF16_KERNEL, _src_ROUTER, _src_rcp_rn_fast, _src_ROUTER_4673,))
ROWK_EXTRA_INSTS = ['''extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(32) rowk_k3p_c8_t32(const u16* p, const u16* w, u16* x) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); k3_body<8, 32>(p, w, x); }
''', '''extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128) rowk_k3p_c2_t128(const u16* p, const u16* w, u16* x) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); k3_body<2, 128>(p, w, x); }
''', '''extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(32) rowk_k3q_c8_t32(const u16* p, const u16* w, u16* x) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); k3q_body<8, 32>(p, w, x); }
''', '''extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128) rowk_k3q_c2_t128(const u16* p, const u16* w, u16* x) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); k3q_body<2, 128>(p, w, x); }
''', '''extern "C" __global__ void __launch_bounds__(512) rowk_k1_c1_t512_r0_w0(const u16* a, const float* s, const float* al, const float* be, const u16* w, float* s1, u16* h, float* h32) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); k1_body<1, 512, 0, 0>(a, s, al, be, w, s1, h, h32); }
''', '''extern "C" __global__ void __launch_bounds__(512) rowk_k2_c1_t512_n8192_r0(const u16* f, const float* s, const float* al, const float* be, const u16* wp, const u16* wn, float* s2, u16* o) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); k2_body<1, 512, 8192, 0>(f, s, al, be, wp, wn, s2, o); }
''']
ROWK_HEAD = ''.join((_src_ld_row2, _src_ld_row4, _src_ld_row4f, _src_ld_w2, _src_ld_w4f, _src_st2u, _src_ld_dep2, _src_ld_dep4f, _src_bfhi, _src_warp_sum, _src_cl_arrive_relaxed, _src_cl_wait_4023, _src_smem_u32_f16b, _src_mb_init, _src_mb_arrive, _src_st_async, _src_red_init, _src_rsum, _src_GATE, _src_k2_body, _src_k3_body, _src_k3q_ldp4,))
ROWK_K1_CFG = [(64, (8, 64, 0,),), (128, (2, 256, 0,),), (1073741824, (2, 256, 0,),)]
ROWK_K2_CFG = [(8, (8, 256, 0,),), (64, (8, 64, 0,),), (128, (2, 256, 0,),), (1073741824, (2, 256, 0,),)]
ROWK_K3_CFG = [(16, (8, 32,),), (128, (2, 128,),), (1073741824, (1, 512,),)]
_C35C = {'g2': None, 'fns': set()}
_C3_GP2_ACTIVE = True
_C3_GP2_PTRS = set()
_DN_POOL_T = (1, 8, 16, 32,)
_DN_QKV_T = (1, 8, 16,)
_F16_CPP = ('''
''' + _cuda_pybind_header + '''int f16_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, int64_t part, int64_t cnt, int64_t wf, int64_t bias,
int64_t ids, int64_t tw, int64_t meta, int64_t ss, int64_t ls, int64_t gs1, int64_t gs2, int64_t ts);
''')
_F16_INFO = {}
_F16_KEY = ('pooler', 'mt', 2,)
_F16_ON = True
_F1_CFG = {}
_F1_CPP = ('''
''' + _cuda_pybind_header + '''int f1_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, int64_t part, int64_t cnt, int64_t w32, int64_t x32,
int64_t bias, int64_t ids, int64_t tw, int64_t rflag, int64_t ts, int ncons);
''')
_F1_DEFAULT = {'ts': 0, 'etrig': 0, 'wpre': 0, 'wsm': 0, 'rpub': -1, 'pdl': 1, 'acq': 1, 'rit': -1, 'xsm': 0}
_F1_INFO = {}
_F1_KNOBS = ('ts', 'etrig', 'wpre', 'wsm', 'rpub', 'pdl', 'acq', 'rit', 'xsm',)
_F1_ON = True
_F32_CPP = ('''
''' + _cuda_pybind_header + '''int fd32p_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, int64_t part, int64_t cnt, int64_t wf, int64_t bias,
int64_t ids, int64_t tw, int64_t meta, int64_t ss, int64_t ls, int64_t gs1, int64_t gs2, int64_t lg);
''')
_F32_INFO = {}
_F32_ON = True
_F8_CPP = ('''
''' + _cuda_pybind_header + '''int f8_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query, int64_t part, int64_t cnt, int64_t w32, int64_t x32,
int64_t bias, int64_t ids, int64_t tw, int64_t meta, int64_t ss, int64_t ls, int64_t gs1, int64_t gs2, int64_t ts,
int64_t rflag);
''')
_F8_INFO = {}
_F8_KEY = ('pooler', 8,)
_F8_ON = True
_G2P_SMEM = 73728
_GP2P2_SRC = ''.join((_src_prmt_dec3, _src_hmul2, _src_ldg_stream, _src_ldg_b_38b9, _src_cp_commit_794c, _src_lds128_7d0f, _src_cp_async_cg, _src_lds128s_1f6a, _src_hmul2_hi_83dd, _src_ld_acquire, _src_bf2f_4c72, _src_META_DONE_2f3d, _src_pdl_launch, _src_pdl_load_u4, _src_pdl_load_i, _src_pdl_info, _src_GP2P2_638e, _src_decode_word, _src_silu_mul, _src_STAGE_MAX, _src_gperm_col, _src_GP2P2, _src_cta_pass_5793, _src_cta_pass_rs, _src_run_pass, _src_one_pass, _src_do_item_6422, _src_GP2P2_c1c5, _src_GP2P2_5d62,))
_GP2_MODS_P2 = {}
_IG_O_MODS = {}
_IG_O_SRC = ''.join((_src_ldw, _src_ldx, _src_f2bf, _src_decode_comp, _src_comp, _src_IG_O,))
_K3Q_CFGS = [(8, 32,), (2, 128,)]
_K3Q_OFF = False
_K3Q_OK = cu.CUresult.CUDA_SUCCESS
_K3Q_PDL = {}
_K3Q_POOL = {}
_K3Q_STATS = {'edges': 0, 'verified': 0, 'unexpected': 0, 'eager': 0, 'noapi': 0, 'nopool': 0, 'nomatch': 0, 'setfail': 0}
_L8WS_CUDA_SRC = ''.join((_src_prmt_6f9e, _src_hmul2, _src_ldg_stream, _src_ldg_b_38b9, _src_cp_commit_794c, _src_lds128_7d0f, _src_cp_async_cg, _src_lds128s_1f6a, _src_hmul2_hi_83dd, _src_ld_acquire, _src_bf2f_4c72, _src_META_DONE, _src_pdl_wait, _src_pdl_prefetch, _src_pdl_load_i, _src_pdl_info, _src_L8WS_b9f5, _src_decode_word, _src_silu_mul, _src_STAGE_MAX_28bd, _src_cta_pass, _src_c2_tma_copy3, _src_c2_tma_wait, _src_c2_linear_packet_cb61, _src_c2_tma_begin, _src_cta_pass_tma, _src_cta_pass_rs_0802, _src_run_pass_eba5, _src_one_pass_d83c, _src_do_item, _src_L8WS_d99f, _src_L8WS,))
_L8WS_SMEM = 54368
_LIVE_F16_SOURCE = ''.join((_src_cpssm_ldw, _src_cpssm_ldx, _src_cpssm_prmt, _src_cpssm_dec, _src_cpssm_lpp_trig, _src_cpssm_lpp_pfl2, _src_LIVE_F16_SOURCE_fedb, _src_cpssm_ldxd, _src_cpssm_p98_trig, _src_cpssm_order_point, _src_cpssm_rank, _src_cpssm_mbar_init, _src_cpssm_fence_init, _src_cpssm_cl_wait, _src_cpssm_mbar_try, _src_cpssm_gtime, _src_cpssm_add4, _src_cpssm_store, _src_LIVE_F16_SOURCE, _src_cpssm_decode, _src_cpssm_patch, _src_cpssm_reduce, _src_LIVE_F16_SOURCE_35df, _src_ldg_stream_f4_625c, _src_cp16, _src_cp_commit_794c, _src_mma16816, _src_ord_key, _src_sigm, _src_top8_row, _src_bf2f_dd51, _src_META_POS_cd09, _src_f16_ld_acq, _src_f16_ld_rlx, _src_f16_issue_a, _src_router_bf16_m1_n1, _src_route_kernel, _src_LIVE_F16_SOURCE_d658, _src_cpssm_smem_optin, _src_f16_launch,))
_LIVE_F1_SOURCE = ''.join((_src_v18s_ldw, _src_v18s_ldx, _src_v18s_prmt, _src_v18s_dec, _src_v18s_p97_trig, _src_v18s_order_point, _src_v18s_rank, _src_v18s_mbar_init, _src_v18s_fence_init, _src_v18s_cl_wait, _src_v18s_mbar_try, _src_v18s_gtime, _src_v18s_add4, _src_v18s_store, _src_LIVE_F1_SOURCE, _src_v18s_decode, _src_v18s_patch, _src_v18s_reduce, _src_LIVE_F1_SOURCE_f33e, _src_ldg_stream_f4, _src_cp16, _src_cp_commit_794c, _src_mma16816, _src_ord_key, _src_sigm, _src_top8_row, _src_run, _src_rs_base, _src_f1_red_rel, _src_f1_spin, _src_f1_ldx4, _src_f1_e, _src_f1_issue_w, _src_f1_router_phase, _src_f1_issue_x, _src_f1_router_smem, _src_f1_route_cta, _src_LIVE_F1_SOURCE_0cd1, _src_v18s_smem_optin, _src_f1_launch,))
_LIVE_F32_SOURCE = ''.join((_src_fd32p_ldw, _src_fd32p_ldx, _src_fd32p_p98_trig, _src_dswp60_lpp_wait, _src_fd32p_prmt, _src_fd32p_dec_old, _src_fd32p_mul, _src_fd32p_dec, _src_fd32p_never, _src_fd32p_smem_u32, _src_fd32p_mapa, _src_fd32p_mbar_expect, _src_fd32p_cl_arrive, _src_fd32p_mbar_try, _src_fd32p_gtime, _src_fd32p_add4, _src_fd32p_store, _src_LIVE_F32_SOURCE_43e4, _src_fd32p_decode, _src_fd32p_patch, _src_fd32p_reduce, _src_LIVE_F32_SOURCE, _src_ldg_stream_f4_e044, _src_cp16, _src_cp_commit_794c, _src_mma16816, _src_ord_key, _src_sigm, _src_top8_row, _src_bf2f_dd51, _src_META_POS, _src_fd32_ld_acq, _src_fd32_red_rel, _src_fd32_gtime, _src_fd32_arrive, _src_fd32_ctaid, _src_fd32_issue_x, _src_router_bf16_m1_n2,))
_LIVE_NR8_FOLD = ''.join((_src_smallm2_ldw, _src_smallm2_ldx_ea7b, _src_smallm2_prmt, _src_smallm2_dec, _src_smallm2_p98_trig, _src_smallm2_lpp_wait, _src_smallm2_never_36f9, _src_smallm2_smem_u32, _src_smallm2_mapa, _src_smallm2_mbar_expect, _src_smallm2_cl_arrive, _src_smallm2_st_async4, _src_smallm2_mbar_try, _src_smallm2_gtime, _src_smallm2_add4, _src_smallm2_store, _src_LIVE_NR8_FOLD_e241, _src_smallm2_decode, _src_smallm2_patch, _src_smallm2_reduce, _src_LIVE_NR8_FOLD, _src_ldg_stream_f4_ba10, _src_cp16, _src_cp_commit_794c, _src_mma16816, _src_ord_key, _src_sigm, _src_top8_row, _src_run, _src_rs_base, _src_bf2f_dd51, _src_META_DONE_1ef8, _src_f8_red_rel, _src_polls, _src_f8_issue, _src_f8_issue_w, _src_f8_issue_x, _src_f8_router, _src_f8_router16, _src_F8_ES, _src_f8_issue_xe, _src_f8_router_e, _src_f8_router_phase, _src_f8_route_cta, _src_ids, _src_LIVE_NR8_FOLD_143e, _src_smallm2_smem_optin_7dba, _src_f8_launch,))
_LIVE_ROUTE_MZ4 = ''.join((_src_prmt, _src_hmul2_4eb2, _src_ldg_stream_ccae, _src_ldg_b, _src_cp_async_ca, _src_cp_commit_794c, _src_lds128_7d0f, _src_cp_async_cg, _src_lds128s, _src_hmul2_lo, _src_hmul2_hi, _src_bf2f_4c72, _src_chain, _src_cmb28_trap, _src_t1_wait, _src_t1_pf,))
_LIVE_ROUTE_S6 = ''.join((_src_prmt, _src_hmul2_4eb2, _src_ldg_stream_ccae, _src_ldg_b, _src_cp_async_ca, _src_cp_commit_794c, _src_lds128_7d0f, _src_cp_async_cg, _src_lds128s, _src_hmul2_lo, _src_hmul2_hi, _src_bf2f_4c72, _src_chain, _src_cmb28_trap, _src_t1_wait, _src_t1_pf,))
_LIVE_ST1_SOURCE = ''.join((_src_ST_B_OFF, _src_stp_launch, _src_st_f2bf2, _src_st_ldc, _src_st_prmt, _src_st_mul_hi, _src_st_decode, _src_st_mma, _src_st_ldw, _src_st_silu_mul, _src_st_load_scale, _src_st_shared4, _src_c2db_global4, _src_st1_bar_init, _src_st1_bulk8k, _src_st_grid, _src_LIVE_ST1_SOURCE_7ecd, _src_st_work, _src_LIVE_ST1_SOURCE_02e1, _src_rowk_k3, _src_LIVE_ST1_SOURCE_d9f3, _src_LIVE_ST1_SOURCE_c72d, _src_st_ldf, _src_f1_route_acquire, _src_LIVE_ST1_SOURCE_2457, _src_LIVE_ST1_SOURCE_0f11, _src_LIVE_ST1_SOURCE, _src_LIVE_ST1_SOURCE_daf4,))
_LPP_ON = {'pool1_pdl': False, 'pool8_pdl': False, 'pool16_pdl': False, 'pool32_pdl': False, 'unpool16_pdl': True, 'unpool16_l2pf': False, 'k1_trig': False, 'o16_pdl': True, 'o16_st4': False, 'o16_l2': False, 'att_late_trig': True}
_LT8N_LOOP = ('''    lt8pre = 0;
''' + _dd_blk116 + '''''')
_LT8_ACQ = True
_LT8_ACQ_HELP = '''
// ---- LT8 acq: f8_route_acquire split in two: thread 0 polls (as before), thread 32 counts after the barrier ----
__device__ __forceinline__ void lt8_acquire_poll(unsigned* fb) {
  if (threadIdx.x == 0) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(fb) : "memory");
    if (!v) {
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      do {
        __nanosleep(32);
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(fb) : "memory");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();
      } while (!v);
    }
  }
  __syncthreads();
  if (threadIdx.x == 32 && atomicAdd(fb + 1, 1u) == F8_NCONS - 1) { fb[1] = 0u; fb[0] = 0u; fb[2] = 0u; }
}
'''
_LT8_TPRE = True
_LT8_WCMB = True
_LT8_WCMB_SRC = _src_LT8_WCMB
_MX_FC_ON = {1: 1, 2: 1, 4: 0}
_MX_FC_QTAIL = {1: 2, 2: 2, 4: 0}
_MX_POS = (((15, 8, 7, 6,), (31, 24, 23, 22,),), ((5, 30, 29, 28,), (21, 14, 13, 12,),), ((2, 27, 26, 25,), (18, 11, 10, 9,),), ((1, 0, 4, 3,), (17, 16, 20, 19,),),)
_MX_RANGES = ((2, 8,),)
_MX_ROUTE_SMEM = 98304
_MX_SMEM_CTA = 73824
_MX_SMS = {}
_NBD_ON = {'o', 'pooler', 'qkv_gate', 'unpooler'}
_NR8_A_BEGIN = '''#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
'''
_NR8_A_END = '''      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
'''
_NR8_A_NEW = '''#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // NR8: acquire FOLD8 ids first; the k3 dependency wait below still protects x. Warp 0 builds the table
  // (same counts, order, row and pass offsets, BF16-rounded scales) and the row -> pair map from topk_ids and the
  // prepared global scales; identical in every CTA. Host dispatch guarantees M <= 32 and local_count <= 32.
  if (M > 32 || local_count > 32) asm volatile("trap;");
  f8_route_acquire(f8flag, 0);  // explicit route-CTA release protects ids
  int n_act;
  if (warp == 0) {
    const unsigned FULL = 0xffffffffu;
    int ev[8];
    {
      int4 q0 = make_int4(-1, -1, -1, -1), q1 = q0;
      if (lane < M) { asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "l"(ids + lane * 8) : "memory"); asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "l"(ids + lane * 8 + 4) : "memory"); }
      ev[0] = q0.x; ev[1] = q0.y; ev[2] = q0.z; ev[3] = q0.w; ev[4] = q1.x; ev[5] = q1.y; ev[6] = q1.z; ev[7] = q1.w;
    }
    float g1 = 0.f, g2 = 0.f;
    if (lane < local_count) { g1 = __ldg(gs1 + local_start + lane); g2 = __ldg(gs2 + local_start + lane); }
    u32 tm = 0u;                         // local experts of token `lane`
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int e = ev[s] - ls_g;
      const bool ok = (unsigned)e < (unsigned)local_count;
      ev[s] = ok ? e : -1;
      tm |= ok ? (1u << (e & 31)) : 0u;
    }
    u32 em = tm;                         // 32x32 bit transpose: lane e gets the tokens of local expert e
#pragma unroll
    for (int w = 16; w >= 1; w >>= 1) {
      const u32 m = (w == 16) ? 0x0000FFFFu : (w == 8) ? 0x00FF00FFu : (w == 4) ? 0x0F0F0F0Fu : (w == 2) ? 0x33333333u : 0x55555555u;
      const u32 o = __shfl_xor_sync(FULL, em, w);
      em = (lane & w) ? ((em & ~m) | ((o >> w) & m)) : ((em & m) | ((o << w) & ~m));
    }
    const int c = __popc(em);            // tokens of expert `lane` (0 for lane >= local_count)
    // v2 rank by ballots over the count bit-planes (counts <= M <= 32; one 32-token pass per active expert). route\'s
    // order: count descending, ties by lower index; `before` = the experts ahead of this lane\'s expert.
    const u32 lt = (1u << lane) - 1u;
    u32 ck[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) ck[k] = __ballot_sync(FULL, (c >> k) & 1);
    const u32 act = __ballot_sync(FULL, c > 0);
    u32 gt = 0u, eq = 0xffffffffu;
#pragma unroll
    for (int k = 5; k >= 0; --k) {
      const u32 mk = 0u - (u32)((c >> k) & 1);   // all ones if this lane\'s count has bit k
      gt |= eq & ck[k] & ~mk;                    // equal higher bits, they have bit k and this lane not: larger count
      eq &= ~(ck[k] ^ mk);
    }
    const u32 before = gt | (eq & act & lt);   // larger count, or equal count and lower expert index
    const int a = __popc(before);            // sorted position = pass offset (one pass per expert)
    int base = 0, tot = 0;                   // row offset; total rows
#pragma unroll
    for (int k = 0; k < 6; ++k) { base += __popc(before & ck[k]) << k; tot += __popc(ck[k]) << k; }
    const int n = __popc(act);
    if (c > 0) {
      ActInfo ai; ai.e = lane; ai.cnt = c; ai.base = base; ai.cp = a;
      ai.sc1 = bf2f(f2bf(g1)) * 256.f; ai.sc2 = bf2f(f2bf(g2)) * 256.f; ai.pad0 = 0; ai.pad1 = 0;
      s_info[a] = ai;
    }
    if (lane == 0) {                     // sentinel after the last active expert: total rows and passes
      ActInfo sn; sn.e = 0; sn.cnt = 0; sn.base = tot; sn.cp = n; sn.sc1 = 0.f; sn.sc2 = 0.f; sn.pad0 = 0; sn.pad1 = 0;
      s_info[n] = sn;
      nr_n = n;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {        // row of (token lane, slot s) = base of its expert + earlier tokens of that expert
      const int e = ev[s];
      const u32 me = __shfl_sync(FULL, em, e & 31);
      const int be = __shfl_sync(FULL, base, e & 31);
      nr_rp[e >= 0 ? be + __popc(me & lt) : 256 + lane] = (unsigned short)(lane * 8 + s);   // v3: scratch row if not local
    }
  }
  __syncthreads();
  n_act = nr_n;
'''
_NR8_C_NEW = '''      const long long row = (MODE == 1) ? (long long)(nr_rp[base + idx] >> 3) : (long long)(base + idx);   // NR1
'''
_NR8_C_OLD = '''      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
'''
_NR8_DECL = '''#define META_POS (META_DONE + LC_MAX + 8)
// NR1 persistent state (int32 buffer): work-queue counter and done[a], a < 32; zero at prepare, reset by combine CTA 0
#define NR_CTR 0
#define NR_DONE 32
__shared__ unsigned short nr_rp[256 + 32];   // NR1: row -> pair index t*8+s (rows of an expert in token order); v3: +32 scratch
__shared__ int nr_n;                    // NR1: n_act
'''
_NR8_DECL_ANCHOR = '''#define META_POS (META_DONE + LC_MAX + 8)
'''
_NR8_D_NEW = '''          const int nrp = (int)nr_rp[base + ti];   // NR1: y and ss rows in pair order (t*8+s)
          const long long r = (long long)nrp * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[nrp], p);
'''
_NR8_D_OLD = ('''          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
''' + _dd_blk076 + '''''')
_NR8_E_END_NEW = '''  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
  // NR1 cross-call state (the fused grid is complete: pdl_wait above). Every thread of this CTA loaded its 8 ss
  // values before this barrier; then the CTA zeroes them (non-local slots were never written and stay zero) and
  // CTA 0 resets the queue counter and done[]. The next call\'s fused kernel is a plain launch after this grid.
  __syncthreads();
  if (tid < 8) ss[t * 8 + tid] = 0.f;
  if (t == 0 && tid >= 32 && tid < 64) meta[NR_DONE + tid - 32] = 0;
  if (t == 0 && tid == 64) meta[NR_CTR] = 0;
}
'''
_NR8_E_END_OLD = '''  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
'''
_NR8_MODS = {}
_NR8_ON = True
_NTLHYB_ENABLE = (16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,)
_NTLHYB_MODS = {}
_NTLHYB_SMS = {}
_NTLHYB_SRC = ''.join((_src_prmt_6f9e, _src_hmul2, _src_ldg_stream, _src_ldg_b_38b9, _src_cp_commit_794c, _src_lds128_7d0f, _src_cp_async_cg, _src_lds128s_1f6a, _src_hmul2_hi_83dd, _src_ld_acquire, _src_bf2f_4c72, _src_META_POS_df1b, _src_pdl_launch, _src_pdl_load_u4, _src_pdl_load_i, _src_pdl_info, _src_decode_word, _src_silu_mul, _src_cp_b, _src_c2_tma_copy3_4c6f, _src_c2_tma_wait, _src_c2_linear_packet, _src_c2_tma_begin_ca8c, _src_hyb_linear_packet1, _src_hyb_tma_begin1, _src_ntl_pass_one, _src_ntl_pass_many, _src_ntl_run, _src_ntl_item, _src_NTLHYB,))
_O95_FAIL = {}
_O95_ROUTES = {'o1': (1, 'smallm2', 'o95_sm2_o1', (1, 1, 1, 2, 0, 0, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7,), (4, 8, 2, 1,),), 'o8': (8, 'v18s', 'o95_v18s_o8', (1, 1, 1, 2, 0, 0, 256, 0, 8192, 1024, 1, 8, 2, 1, 6,), (1, 8, 2, 1,),)}
_O95_SRC = {'o1': (''.join((_src_smallm2_ldw, _src_smallm2_ldx_ea7b, _src_smallm2_prmt, _src_smallm2_dec, _src_smallm2_o95_trig, _src_smallm2_never, _src_smallm2_smem_u32, _src_smallm2_mapa, _src_smallm2_mbar_expect, _src_smallm2_cl_arrive, _src_smallm2_st_async4, _src_smallm2_mbar_try, _src_smallm2_gtime, _src_smallm2_add4, _src_smallm2_store, _src_LIVE_NR8_FOLD_e241, _src_smallm2_decode, _src_smallm2_patch, _src_smallm2_reduce, _src_O95, _src_smallm2_smem_optin, _src_smallm2_launch, _src_smallm2_router_scalar, _src_smallm2_router_launch,)), 'o95 patches pre=1 trig=1 + xca',), 'o8': (''.join((_src_v18s_ldw, _src_v18s_ldx, _src_v18s_prmt, _src_v18s_dec, _src_v18s_o95_trig, _src_v18s_never, _src_v18s_smem_u32, _src_v18s_mapa, _src_v18s_mbar_expect, _src_v18s_cl_arrive, _src_v18s_mbar_try, _src_v18s_gtime, _src_v18s_add4, _src_v18s_store, _src_LIVE_F1_SOURCE, _src_v18s_decode, _src_v18s_patch, _src_v18s_reduce, _src_O95_ed8b, _src_v18s_smem_optin_6966, _src_v18s_launch, _src_v18s_router_scalar, _src_v18s_router_launch,)), 'o95 patches pre=2 trig=1 + xca',)}
_PCL_CFG = {128: (1, [66, 134, 1, 0, 0, 2, 35, 0, 7],), 256: (0, [66, 125, 1, 0, 0, 4, 35, 0, 2],)}
_PCL_ON = [True]
_PDL27 = {}
_PDL27_K3 = ((8, 32,), (2, 128,),)
_QDM_CPP = '''#include <pybind11/pybind11.h>
int l2_demote_launch(long long p, long long n, long long stream);'''
_QDM_CU = '''
extern "C" __global__ void __launch_bounds__(128) l2_demote(const char* __restrict__ p, long long n) {
  const long long step = (long long)gridDim.x * blockDim.x * 128;
  for (long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 128; i < n; i += step)
    asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"(p + i) : "memory");
}
int l2_demote_launch(long long p, long long n, long long stream) {
  const int blocks = (int)((n / 128 + 127) / 128) < 64 ? (int)((n / 128 + 127) / 128) : 64;
  l2_demote<<<blocks > 0 ? blocks : 1, 128, 0, (cudaStream_t)stream>>>((const char*)p, n);
  return (int)cudaGetLastError();
}
'''
_QDM_FULL_ONLY = [True]
_QDM_ON = [True]
_QDM_PX_LAST = 'asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));'
_QDM_PX_NORMAL = 'asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(px));'
_QDM_SLIDING_LATE = [True]
_R8_FAIL = {}
_R8_N = {'qkv_gate': 2304, 'o': 8192, 'unpooler': 8192}
_R8_O32_CONFIGS = [(32, 128, 8, 1, 1, 1,)]
_RK50_PDL = {}
_RK_H = 8192
_RK_HE = 4096
_ROWK = {}
_RRCF = [True]
_RRCF_OK = [True]
_RT_MODS = {}
_SBDHL_MODS = {}
_SBDHL_ON = True
_SBDHL_PAD = 122880
_SBDHL_SRC = ''.join((_src_VT_BYTES, _src_ldg_nc, _src_ldg_ncf, _src_ldg_nc4, _src_lpp_ldcg32, _src_cp16_74f0, _src_cp_wait, _src_mma_f16f, _src_movt, _src_unpack_hi, _src_pack_bf16, _src_ex2_cb06, _src_bf2f, _src_round_bf16_pair, _src_cl_rank, _src_cl_wait, _src_cl_map, _src_mbar_arrive_expect, _src_mbar_try_328c, _src_st_async4, _src_st_async2, _src_lds128, _src_sts16, _src_sts128f, _src_pdiv, _src_SBDHL,))
_SBW_AUTO = {}
_SBW_DEFS = ['']
_SBW_FAIL = {}
_SBW_MODS = {}
_SBW_ON = [True]
_SBW_PAD = [122880]
_SBW_PDL = {}
_SBW_SRC = ''.join((_src_SBW, _src_TRP_c06f, _src_ldg_nc_9149, _src_ldg_nc64, _src_ldq64, _src_cp16_74f0, _src_cp_wait0, _src_unpack_lo, _src_pack_f16, _src_to_e4m3x2, _src_rcpf, _src_round_bf16, _src_cl_rank, _src_cl_wait, _src_cl_map, _src_mbar_arrive_expect, _src_mbar_try, _src_st_async4, _src_st_async2, _src_lds128_c818, _src_lds64, _src_sts128, _src_rope_sc, _src_pdiv, _src_TRP,))
_SBW_TPC = [0]
_SF60HYB_ON = [True]
_SMS = {}
_ST1_DEFAULT = (1, 1, 1, 1, 1, 0, 0, 2,)
_ST1_INFO = {}
_ST1_MODS = {}
_ST1_NAMES = ('epl', 'shfl', 'g1t', 'g2t', 'upc', 'g2p', 'bal', 'flat',)
_ST1_ON = True
_UPC_DSMEM = 131072
_UPC_GRID = 64
_VJRL_ON = True
_VJRL_ROUTES = {'q1b1', 'q1full', 'q8b1', 'q8full', 'q8slide'}
_VJRQ1S_ON = [True]
_VJR_ALLMODES = 43694
_VJR_CL = {}
_VJR_CPP = '''
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma);
'''
_VJR_F2 = 0
_VJR_FLAT1B = 0
_VJR_FLATCOOP = 1
_VJR_INV_FREQ = {}
_VJR_LOG2E = 1.4426950408889634
_VJR_MODS = {}
_VJR_NUM_SMS = {}
_VJR_PDL = 0
_VJR_PLAIN8 = 1
_VJR_S2 = 0
_VJR_TUNED = {(32, 8, True, 1,): {'n_splits': 4, 'nc': 1, 'coop': 1}, (1, 1, False, 1,): {'nc': 8, 'coop': 1, 'n_splits': 252}}
_VJR_W0_L1 = 1024
_VJR_W0_L8 = 1135
_VJR_W0_PR = 1024
_VJR_WS = {}
_dsw_D_CAP = 512
_dsw_P_CFG = (1, 16, 8, 1,)
_dsw_g_BLK_ROWS = 64
_dsw_g_CHUNK = 64
_dsw_g_CPP_SRC = '''
torch::Tensor prof(int64_t nctas);
torch::Tensor dbg();
void proj(torch::Tensor x, torch::Tensor wpack, torch::Tensor out, int64_t n_tiles, int64_t S, int64_t kc,
          int64_t nt, int64_t stages, int64_t comp);
void proj_def(torch::Tensor x, torch::Tensor wpack, torch::Tensor out, torch::Tensor side, torch::Tensor soff,
              int64_t n_tiles, int64_t S, int64_t kc, int64_t nt, int64_t stages);
'''
_dsw_g_CUDA_SRC = ''.join((_src_dsw_g, _src_smem_u32_5859, _src_mbar_expect, _src_mbar_wait_dbg, _src_MW, _src_bulk_g2s, _src_tma_x, _src_wg_fence, _src_wg_wait, _src_go_b08e, _src_go, _src_prmt_0dc0, _src_expand_h, _src_fld, _src_patch, _src_dsw_g_78d3, _src_dsw_g_4861, _src_get_encode, _src_launch, _src_launch2, _src_dbg, _src_prof, _src_proj, _src_proj_def,))
_dsw_g_NIB_POS = (0, 2, 4, 6, 1, 3, 5, 7,)
_dsw_p_CPP = ('''
''' + _cuda_pybind_header + '''int r3_pool32_pooler_d9_cap2_a_m32x_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
''')
_dsw_p_CUDA = ''.join((_src_pool32_ldw, _src_pool32_ldx, _src_pool32_p98_trig, _src_pool32_mma, _src_pool32_dec_old, _src_pool32_mul, _src_pool32_dec, _src_pool32_never, _src_pool32_smem_u32, _src_pool32_mapa, _src_pool32_mbar_expect, _src_pool32_cl_arrive, _src_pool32_st_async4, _src_pool32_mbar_try, _src_pool32_gtime, _src_pool32_add4, _src_pool32_store, _src_LIVE_F32_SOURCE_43e4, _src_pool32_decode, _src_pool32_patch, _src_pool32_reduce, _src_dsw_p, _src_pool32_smem_optin, _src_pool32_launch_t, _src_pool32_launch,))
_dsw_q_CFG = (1, 4, 8, 4,)
_dsw_q_CPP = ('''
''' + _cuda_pybind_header + '''int m32x_q_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
''')
_dsw_q_CUDA = ''.join((_src_m32x_q_ldw, _src_m32x_q_ldx, _src_m32x_q_prmt, _src_m32x_q_dec_old, _src_m32x_q_mul, _src_m32x_q_dec, _src_m32x_q_never, _src_m32x_q_smem_u32, _src_m32x_q_mapa, _src_m32x_q_mbar_expect, _src_m32x_q_cl_arrive, _src_m32x_q_mbar_try, _src_m32x_q_gtime, _src_m32x_q_add4, _src_m32x_q_store, _src_dsw_q_d032, _src_m32x_q_decode, _src_m32x_q_patch, _src_m32x_q_reduce, _src_dsw_q, _src_m32x_q_smem_optin, _src_m32x_q_launch,))
_m7_D = 64
_m7_INV = {}
_pp_BUNDLE_QKV_CUDA = ''.join((_src_qkv5_ldw, _src_qkv5_ldx, _src_qkv5_prmt, _src_qkv5_dec_old, _src_qkv5_mul, _src_qkv5_dec, _src_qkv5_never, _src_qkv5_smem_u32, _src_qkv5_mapa, _src_qkv5_mbar_expect, _src_qkv5_cl_arrive, _src_qkv5_st_async4, _src_qkv5_mbar_try, _src_qkv5_gtime, _src_qkv5_add4, _src_qkv5_store, _src_pp_BUNDLE_QKV, _src_qkv5_decode, _src_qkv5_patch, _src_qkv5_reduce, _src_pp_BUNDLE_QKV_a7d1, _src_qkv5_smem_optin, _src_qkv5_launch_t, _src_qkv5_launch,))
_pp_SM_CPP = ('''
''' + _cuda_pybind_header + '''int sm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query);
''')
_pp_SM_ESC_CAP = 32
_pp_V18S_CPP = ('''
int v18s_router_launch(long,long,long,int,long,int);
''' + _cuda_pybind_header + '''int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query);
''')
_pp_V18S_CUDA_TEMPLATE = ''.join((_src_v18s_ldw, _src_v18s_ldx_3d03, _src_v18s_prmt, _src_v18s_dec, _src_v18s_p97_trig, _src_v18s_order_point, _src_v18s_rank, _src_v18s_mbar_init, _src_v18s_fence_init, _src_v18s_cl_wait, _src_v18s_mbar_try, _src_v18s_gtime, _src_v18s_add4, _src_v18s_store, _src_LIVE_F1_SOURCE, _src_v18s_decode, _src_v18s_patch, _src_v18s_reduce, _src_pp_V18S, _src_v18s_smem_optin_53e8, _src_v18s_launch, _src_v18s_router_scalar, _src_v18s_router_launch,))
_pp_V18S_ESC_CAP = 32
_pp_V18S_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31,)
_pp_V18_SMALL = {('pooler', 1,): ((1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 70,), (2, 16, 8, 1,),), ('o', 8,): ((1, 1, 1, 2, 0, 0, 256, 0, 8192, 1024, 1, 8, 2, 1, 6,), (1, 8, 2, 1,),)}
_pp_b2p_tt_v10_m32x_M32X_ESC_CAP = 32
_q16_M32X_ESC_CAP = 32
_q16__Q_CPP = ('''
''' + _cuda_pybind_header + '''int r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query);
''')
_q16__Q_CUDA = ''.join((_src_qkv16_ldw, _src_qkv16_ldx, _src_qkv16_lde, _src_qkv16_mma, _src_qkv16_dec_old, _src_qkv16_mul, _src_qkv16_dec, _src_qkv16_never, _src_qkv16_smem_u32, _src_qkv16_mapa, _src_qkv16_mbar_expect, _src_qkv16_cl_arrive, _src_qkv16_st_async4, _src_qkv16_mbar_try, _src_qkv16_gtime, _src_qkv16_add4, _src_qkv16_store, _src_pp_b2q_tt_v10_m32x__Q_ad96, _src_qkv16_decode, _src_qkv16_patch, _src_qkv16_reduce, _src_pp_b2q_tt_v10_m32x__Q, _src_qkv16_smem_optin, _src_qkv16_launch_t, _src_qkv16_launch,))
_cps_CPS32_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
_cps_CPS32_TABLE_MT = {('qkv_gate', 4,): ((1, 4, 1, 1, 4, 0, 256, 0, 2304, 8192, 1, 4, 8, 4, 7, 1,), (1, 4, 8, 4,),), ('o', 4,): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 1024, 1, 4, 4, 1, 8, 1,), (1, 4, 4, 1,),), ('pooler', 4,): ((1, 4, 1, 1, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 7, 1,), (1, 8, 16, 1,),), ('unpooler', 4,): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 4096, 1, 4, 16, 1, 8, 1,), (1, 4, 16, 1,),), ('o', 2,): ((1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1,), (2, 4, 4, 1,),)}
_cps_CPSSM_CPP = ('''
''' + _cuda_pybind_header + '''int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query);
''')
_cps_CPSSM_CUDA_TEMPLATE = ''.join((_src_cpssm_ldw, _src_cpssm_ldx, _src_cpssm_prmt, _src_cpssm_dec, _src_cpssm_lpp_trig, _src_cpssm_lpp_pfl2, _src_pp_dd_decodediet_CPSSM, _src_cpssm_ldxd, _src_cpssm_p98_trig, _src_cpssm_order_point, _src_cpssm_rank, _src_cpssm_mbar_init, _src_cpssm_fence_init, _src_cpssm_cl_wait, _src_cpssm_mbar_try, _src_cpssm_gtime, _src_cpssm_add4, _src_cpssm_store, _src_LIVE_F16_SOURCE, _src_cpssm_decode, _src_cpssm_patch, _src_cpssm_reduce, _src_pp_dd_decodediet_CPSSM_5acb, _src_cpssm_smem_optin_e52b, _src_cpssm_launch,))
_cps_CPSSM_ESC_CAP = 32
_cps_CPSSM_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
_cps_CPSSM_TABLE_M = {('router', 1,): ((2, 1, 1, 1, 2, 0, 256,), (1, 4, 4, 8,),)}
_cps_CPSSM_TABLE_MT = {('pooler', 1,): ((1, 1, 1, 2, 0, 0, 256,), (1, 8, 16, 1,),), ('qkv_gate', 1,): ((1, 1, 1, 2, 2, 0, 256,), (1, 4, 8, 4,),), ('o', 1,): ((1, 1, 1, 2, 0, 0, 256,), (2, 4, 4, 1,),), ('o', 2,): ((1, 2, 1, 2, 0, 0, 256,), (2, 4, 4, 1,),), ('unpooler', 1,): ((0, 1, 1, 2, 2, 0, 256,), (1, 8, 4, 2,),), ('router', 1,): ((2, 1, 1, 1, 3, 0, 256,), (1, 4, 4, 8,),), ('pooler', 2,): ((1, 2, 1, 2, 0, 256, 256,), (1, 8, 16, 1,),), ('pooler', 4,): ((1, 4, 1, 1, 0, 0, 256,), (1, 8, 16, 1,),), ('qkv_gate', 2,): ((1, 2, 1, 1, 2, 0, 256,), (1, 4, 8, 4,),), ('unpooler', 2,): ((1, 2, 1, 2, 0, 0, 256,), (2, 4, 16, 1,),)}
_cps_CPS_LAYERS = ('qkv_gate', 'pooler', 'unpooler',)
_pp_tt_lt__LT_CPP = ''.join((_src_config_of, _src_set_config, _src_cap_list, _src_cap_int, _src_LtContext, _src_LtPlan, _src_PYBIND11_MODULE,))
_pp_tt_lt__LT_EXT = None
_pp_tt_lt__LT_H200_FIXED = {(256, 'o',): (2, 0, [66, 17, 1, 0, 0, 0, 35, 0, 2],), (128, 'unpooler',): (2, 0, [66, 18, 1, 0, 0, 3, 35, 0, 5],), (256, 'unpooler',): (3, 0, [66, 20, 1, 0, 0, 4, 35, 0, 2],), (128, 'qkv_gate',): (0, 0, [66, 92, 1, 0, 0, 0, 35, 0, 5],), (256, 'qkv_gate',): (0, 0, [66, 124, 1, 0, 0, 0, 35, 0, 2],), (128, 'pooler',): (2, 0, [66, 15, 1, 0, 0, 4, 35, 0, 2],), (256, 'pooler',): (3, 0, [66, 18, 1, 0, 0, 0, 35, 0, 2],)}
_pp_tt_lt__LT_H200_VERSION = 130101
_pp_tt_lt__LT_WORKSPACE_BYTES = 134217728
_pp_tt_v10_m32x_M32X_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31,)
_sm2_SMALLM2_CPP = ('''
int smallm2_router_launch(long,long,long,int,long,int);
''' + _cuda_pybind_header + '''int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query);
''')
_sm2_SMALLM2_CUDA_TEMPLATE = ''.join((_src_smallm2_ldw, _src_smallm2_ldx, _src_smallm2_prmt, _src_smallm2_dec, _src_smallm2_p98_trig_924f, _src_smallm2_order_point, _src_smallm2_rank, _src_smallm2_mbar_init, _src_smallm2_fence_init, _src_smallm2_cl_wait, _src_smallm2_mbar_try, _src_smallm2_gtime, _src_smallm2_add4, _src_smallm2_store, _src_LIVE_NR8_FOLD_e241, _src_smallm2_decode, _src_smallm2_patch, _src_smallm2_reduce, _src_pp_tt_v10_sm2_SMALLM2, _src_smallm2_smem_optin_c26c, _src_smallm2_launch, _src_smallm2_router_scalar, _src_smallm2_router_launch,))
_sm2_SMALLM2_ESC_CAP = 32
_sm2_SMALLM2_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
_sm2_SMALLM2_ROUTES = {('pooler', 8,): ((1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 70,), (2, 16, 8, 1,),)}
_sm2_SMALLM2_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31,)
_pp_v18d_SM_CPP = ('''
''' + _cuda_pybind_header + '''int v18d_native_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
int S, int64_t t01, int64_t u01, int64_t stream, int query);
''')
_pp_v18d_SM_CUDA_TEMPLATE = ''.join((_src_v18d_native_ldw, _src_v18d_native_ldx, _src_v18d_native_prmt, _src_v18d_native_dec, _src_v18d_native_never, _src_v18d_native_smem_u32, _src_v18d_native_mapa, _src_v18d_native_mbar_expect, _src_v18d_native_cl_arrive, _src_v18d_native_st_async4, _src_v18d_native_mbar_try, _src_v18d_native_gtime, _src_v18d_native_add4, _src_v18d_native_store, _src_pp_BUNDLE_QKV, _src_v18d_native_decode, _src_v18d_native_patch, _src_v18d_native_reduce, _src_pp_v18d_SM, _src_v18d_native_smem_optin, _src_v18d_native_launch,))
_pp_v18d_SM_ESC_CAP = 32
_pp_v18d_SM_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
_pp_v18d_SM_MAX_M = 32
_pp_v18d_SM_TABLE_M = {('router', 1,): ((2, 1, 1, 1, 2, 0, 256,), (1, 4, 4, 8,),)}
_pp_v18d_SM_TABLE_MT = {('pooler', 1,): ((1, 1, 1, 2, 0, 0, 256,), (1, 8, 16, 1,),), ('qkv_gate', 1,): ((1, 1, 1, 2, 2, 0, 256,), (1, 4, 8, 4,),), ('o', 1,): ((1, 1, 1, 2, 0, 0, 256,), (2, 4, 4, 1,),), ('o', 2,): ((1, 2, 1, 2, 0, 0, 256,), (2, 4, 4, 1,),), ('unpooler', 1,): ((0, 1, 1, 2, 2, 0, 256,), (1, 8, 4, 2,),), ('router', 1,): ((2, 1, 1, 1, 3, 0, 256,), (1, 4, 4, 8,),), ('pooler', 2,): ((1, 2, 1, 2, 0, 0, 256,), (1, 8, 16, 1,),), ('pooler', 4,): ((1, 4, 1, 1, 0, 0, 256,), (1, 8, 16, 1,),), ('qkv_gate', 2,): ((1, 2, 1, 1, 2, 0, 256,), (1, 4, 8, 4,),), ('unpooler', 2,): ((1, 2, 1, 2, 0, 0, 256,), (2, 4, 16, 1,),)}
_r8_M128_LT_CASES = ((128, 'unpooler',), (256, 'unpooler',), (256, 'qkv_gate',),)
_r8_M128_OL_CONFIG = (128, 128, 4, 3, 1, 1,)
_r8_m128_OL_CPP = (_cuda_pybind_header + '''int ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
''')
_r8_m128_OL_CUDA = ''.join((_src_ol_addr, _src_ol_wait, _src_ol_desc, _src_r8_m128_OL, _src_ol_map, _src_ol_launch_t, _src_ol_launch,))
_r8_m128_tune_RL_CPP = (_cuda_pybind_header + '''int rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
''')
_r8_m128_tune_RL_CUDA = ''.join((_src_rl_addr, _src_rl_wait, _src_rl_desc, _src_r8_m128_tune_RL, _src_rl_map, _src_rl_launch_t, _src_rl_launch,))
_r8_rt_b2o_OLAYER_CPP = (_cuda_pybind_header + '''int r3_o32_o_direct_a_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
''')
_r8_rt_b2o_OLAYER_CUDA = ''.join((_src_o32_addr, _src_o32_wait, _src_o32_arrive, _src_o32_tma, _src_r8_rt_b2o_OLAYER, _src_o32_map, _src_o32_launch_t, _src_o32_launch,))
_r8_rt_mt_M16TRACE_ROUTES = {'o': {'cfg': (2, 4, 4, 1,), 'inst': (1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1,), 'decode': 0, 'rows': 8192, 'k': 1024, 'variant': 'next_early'}}
_r8_rt_mt_M16TRACE_SOURCES = {'o': (('''
''' + _cuda_pybind_header + '''int m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
'''), ''.join((_src_m16_ldw, _src_m16_ldx, _src_m16_prmt, _src_m16_dec, _src_m16_never, _src_m16_smem_u32, _src_m16_mapa, _src_m16_mbar_expect, _src_m16_cl_arrive, _src_m16_st_async4, _src_m16_mbar_try, _src_m16_gtime, _src_m16_add4, _src_m16_store, _src_r8_rt_mt_M16TRACE_SOURCES_144a, _src_m16_decode, _src_m16_patch, _src_m16_reduce, _src_r8_rt_mt_M16TRACE_SOURCES, _src_m16_smem_optin, _src_m16_launch_t, _src_m16_launch,)), 'm16trace_59fcb5b72994_launch',)}
_r8_rt_mt_W0_DC2_ESC_CAP = 32
_r8_rt_mt_W0_DC2_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31,)
_r8_rt_tt_v14_qkv_ENABLED_ROUTES = {128: 0}
_r8_rt_tt_v14_qkv_EXPERIMENT_CONFIGS = [(64, 36, 128, 3, 8, 539, 5,)]
_r8_rt_tt_v14_qkv_QKVBIG_CUDA = ''.join((_src_q_addr, _src_q_init, _src_q_wait, _src_q_map, _src_q_desc, _src_q_tma, _src_q_tma3, _src_r8_rt_tt_v14_qkv_QKVBIG, _src_q_tensor_map, _src_qb_launch_t, _src_qb_launch,))

class _F16Ext:

  def __init__(self, ext, base_ext, base_inst):
    self.ext, self.base_ext, self.base_inst = (ext, base_ext, base_inst)
    self.cur = None
    self.fired = 0

  def dd_cap2_b_cpssm_launch(self, inst, wp, x, out, esc, m, n, k, wr, wk, ku, s, t01, u01, stream, query):
    c = self.cur
    if c is None or query != 0 or m != 16:
      return self.base_ext.dd_cap2_b_cpssm_launch(self.base_inst, wp, x, out, esc, m, n, k, wr, wk, ku, s, t01, u01, stream, query)
    self.cur = None
    rc = self.ext.f16_launch(0, wp, x, out, esc, m, n, k, wr, wk, ku, s, t01, u01, stream, query, *c)
    if rc == 0:
      self.fired += 1
    return rc

class _F8Ext:

  def __init__(self, ext, base_ext):
    self.ext, self.base_ext = (ext, base_ext)
    self.cur = None
    self.fired = 0

  def smallm2_launch(self, inst, wp, x, out, esc, m, n, k, wr, wk, ku, s, t01, u01, stream, query):
    c = self.cur
    if c is None or query != 0 or m != 8:
      return self.base_ext.smallm2_launch(inst, wp, x, out, esc, m, n, k, wr, wk, ku, s, t01, u01, stream, query)
    self.cur = None
    rc = self.ext.f8_launch(0, wp, x, out, esc, m, n, k, wr, wk, ku, s, t01, u01, stream, query, *c)
    if rc == 0:
      self.fired += 1
    return rc

  def smallm2_router_launch(self, *a):
    return self.base_ext.smallm2_router_launch(*a)

class _L8WSMod:

  def __init__(self, src, dev_index):
    major, minor = torch.cuda.get_device_capability(dev_index)
    if major != 9 or minor != 0:
      raise RuntimeError('moelayer: the board MoE kernel requires CUDA sm_90a')
    cubin, _ = _cupy_compiler.compile_using_nvrtc(src.replace('%RS_ASM%', _l8ws_rs_asm()), options=('--std=c++17', '--gpu-architecture=sm_90a'))
    with cupy.cuda.Device(dev_index):
      self.module = _cupy_function.Module()
      self.module.load(cubin)
      self.fns = {}
      for n in ('route_kernel', 'fused_kernel', 'combine_kernel'):
        f = self.module.get_function(n)
        smem = _L8WS_SMEM if n == 'fused_kernel' else _MX_ROUTE_SMEM if n == 'route_kernel' else 0
        if smem:
          err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
          if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f'cuFuncSetAttribute failed: {err}')
        self.fns[n] = f
      err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(cu.CUfunction(self.fns['fused_kernel'].ptr), 128, _L8WS_SMEM)
      if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'cuOccupancyMaxActiveBlocksPerMultiprocessor failed: {err}')
      self.occ = int(nb)

  def get_function(self, name):
    return self.fns[name]

class _MxMod:

  def __init__(self, src, dev_index, glu=False):
    self.smem = _MX_SMEM_CTA + (4096 if glu else 0)
    major, minor = torch.cuda.get_device_capability(dev_index)
    if major != 9 or minor != 0:
      raise RuntimeError('moelayer: the board MoE kernel requires CUDA sm_90a')
    cubin, _ = _cupy_compiler.compile_using_nvrtc(src, options=('--std=c++17', '--gpu-architecture=sm_90a'))
    with cupy.cuda.Device(dev_index):
      self.module = _cupy_function.Module()
      self.module.load(cubin)
      self.fns = {}
      for n in ('route_kernel', 'fused_kernel', 'combine_kernel') + (('glu_kernel',) if glu else ()):
        f = self.module.get_function(n)
        smem = self.smem if n == 'fused_kernel' else _MX_ROUTE_SMEM if n == 'route_kernel' else 0
        if smem:
          err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
          if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f'cuFuncSetAttribute failed: {err}')
        self.fns[n] = f
      err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(cu.CUfunction(self.fns['fused_kernel'].ptr), 256, self.smem)
      if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'cuOccupancyMaxActiveBlocksPerMultiprocessor failed: {err}')
      self.occ = int(nb)

  def get_function(self, name):
    return self.fns[name]

class _NTLHYBMod:

  def __init__(self, src, didx, smem):
    self.smem = smem
    cubin, _ = _cupy_compiler.compile_using_nvrtc(src, options=('--std=c++17', '--gpu-architecture=sm_90a'))
    with cupy.cuda.Device(didx):
      self.module = _cupy_function.Module()
      self.module.load(cubin)
      self.fn = self.module.get_function('ntl_fused_kernel')
      err, = cu.cuFuncSetAttribute(cu.CUfunction(self.fn.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
      if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError('NTL smem ' + str(err))
      err, n = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(cu.CUfunction(self.fn.ptr), 128, smem)
      if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError('NTL occupancy ' + str(err))
      self.occ = int(n)

class _RouterMod:

  def __init__(self, f32_cfg, dev_index):
    major, minor = torch.cuda.get_device_capability(dev_index)
    prefix = '#define F32_ET %d\n#define F32_KSPLIT %d\n#define F32_EPT %d\n' % f32_cfg
    cubin, _ = _cupy_compiler.compile_using_nvrtc(prefix + ROUTER_SRC, options=('--std=c++17',), arch=major * 10 + minor)
    with cupy.cuda.Device(dev_index):
      self.module = _cupy_function.Module()
      self.module.load(cubin)
      self.fns = {}
      names = ['router_f32_t%d' % t for t in range(1, 9)] + ['route_rows', 'route_rows_cat']
      names += ['router_bf16_m%d_n%d' % (m, n) for _, m, n in BF16_CFGS]
      for n in names:
        f = self.module.get_function(n)
        if n.startswith('router_bf16'):
          err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, BF16_SMEM_MAX)
          if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f'cuFuncSetAttribute failed: {err}')
        self.fns[n] = f

class _RowkMod:

  def __init__(self, src, dev_index):
    major, minor = torch.cuda.get_device_capability(dev_index)
    cubin, _ = _cupy_compiler.compile_using_nvrtc(src, options=('--std=c++17',), arch=major * 10 + minor)
    self.cubin = cubin
    with cupy.cuda.Device(dev_index):
      self.module = _cupy_function.Module()
      self.module.load(cubin)
    self.fns = {}

  def get(self, name):
    f = self.fns.get(name)
    if f is None:
      f = self.module.get_function(name)
      if '_c16_' in name:
        err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
        if err != cu.CUresult.CUDA_SUCCESS:
          raise RuntimeError(f'cuFuncSetAttribute(non-portable cluster) failed: {err}')
      self.fns[name] = f
    return f

class _St1Mod:

  def __init__(self, didx, src):
    from cuda.bindings import nvrtc
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b'upc_st.cu', 0, [], [])
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
      raise RuntimeError(f'upc nvrtcCreateProgram failed: {err}')
    opts = [b'--std=c++17', b'--gpu-architecture=sm_90a']
    try:
      err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
      if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b' ' * sz
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError('upc compilation failed:\n' + log.decode(errors='replace'))
      err, sz = nvrtc.nvrtcGetCUBINSize(prog)
      cubin = b' ' * sz
      err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
      if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f'upc nvrtcGetCUBIN failed: {err}')
    finally:
      nvrtc.nvrtcDestroyProgram(prog)
    self.cubin = cubin
    with cupy.cuda.Device(didx):
      self.module = _c43_cupy_function.Module()
      self.module.load(cubin)
      names = ['st_gemm1n_f1', 'st_gemm2_f1', 'st_unpool_f1'] + (['st_unpool_c2'] if 'st_unpool_c2' in src else [])
      self.fns = {n: self.module.get_function(n) for n in names}
      if 'st_unpool_c2' in self.fns:
        _upc_set_smem(self.fns['st_unpool_c2'])
      if 'g2p_dyn' in src:
        _upc_set_smem(self.fns['st_gemm2_f1'], _G2P_SMEM)

  def get_function(self, name):
    return self.fns[name]

def _vjrq1s_prev_attention(data, qkv_in):
  c = data['config']
  if _VJRL_ON and _vjr_route(c) in _VJRL_ROUTES and _vjr_supported(c):
    d = dict(data)
    d['qkv'] = qkv_in.reshape(c['batch'], c['q_len'], -1)
    if _vjr_fits(d):
      return _vjr_launch(d, pdl=True)
  return _VJRL_PREVIOUS_ATTN(data, qkv_in)

def _VJRL_PREVIOUS_ATTN(data, qkv_in):
  c = data['config']
  if _SBW_ON[0] and '_sbkv_launch' in globals() and (c['batch'] == 1) and (c['q_len'] == 8) and (c['num_q_heads'] == 16) and (c['num_kv_heads'] == 2) and (c['head_dim'] == 64) and (1 <= c['window'] <= 2048) and bool(c['rope_theta']):
    qkv = qkv_in.reshape(8, -1)
    if qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1 and (qkv.data_ptr() % 16 == 0) and (qkv.stride(0) % 8 == 0) and (qkv.shape[1] >= 2304):
      dev = qkv.device
      didx = dev.index if dev.index is not None else torch.cuda.current_device()
      ok = _SBW_PDL.get(didx)
      if ok is None:
        ok = _SBW_PDL[didx] = bool(_mx_pdl_capable(didx))
      f = _sbw_fn(didx) if ok else False
      if f:
        inv = _m7_inv_freq(c['rope_theta'], dev)
        out = torch.empty((8, 1024), device=dev, dtype=torch.bfloat16)
        pt, page = (data['page_table'], int(c['page_size']))
        args = (qkv, qkv.stride(0), data['seq_lens'], data['cache_loc'], pt, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], inv, out, page, int(c['window']), float(c['qk_scale_factor']), float(c['sm_scale']), int(pt.shape[1]) * page - 8, out)
        _sbkv_launch(f[1], f[3], 16, 288, f[2], torch.cuda.current_stream(dev).cuda_stream, args, True)
        return out
  return _sbw_BASE(data, qkv_in)

def _SBDHL_ATTN_BASE(data, qkv_in):
  c = data['config']
  if _VJRQ1S_ON[0] and _VJRL_ON and (c['q_len'] == 1) and c.get('window', 0) and (c['batch'] >= 16) and (_vjr_route(c) == 'q1slide') and _vjr_supported(c):
    d = dict(data)
    d['qkv'] = qkv_in.reshape(c['batch'], c['q_len'], -1)
    if _vjr_fits(d):
      return _vjr_launch(d, pdl=True)
  return _vjrq1s_prev_attention(data, qkv_in)

def attention(data, qkv_in):
  c = data['config']
  if _SBDHL_ON and c['batch'] == 1 and (c['q_len'] == 1) and (c['num_q_heads'] == 16) and (c['num_kv_heads'] == 2) and (c['head_dim'] == 64) and (1 <= c['window'] <= 2048) and c['rope_theta'] and (c['page_size'] > 0):
    qkv = qkv_in.reshape(1, -1)
    if qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1 and (qkv.data_ptr() % 16 == 0):
      dev = qkv.device
      didx = dev.index if dev.index is not None else torch.cuda.current_device()
      f = _sbdhl_fn(didx)
      if f:
        _, fn, smem, _ = f
        out = torch.empty((1, 1024), device=dev, dtype=torch.bfloat16)
        pt, page = (data['page_table'], int(c['page_size']))
        args = (qkv, data['seq_lens'], data['cache_loc'], pt, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], _m7_inv_freq(c['rope_theta'], dev), out, page, int(c['window']), float(c['qk_scale_factor']), float(c['sm_scale']), int(pt.shape[1]) * page - 1, out)
        _sbkv_launch(fn, 32, 16, 128, smem, torch.cuda.current_stream(dev).cuda_stream, args, False)
        return out
  return _SBDHL_ATTN_BASE(data, qkv_in)

def boundary_attn(a, s, alpha, beta, w, want32, s1=None, h=None, h32=None, cfg=None):
  T = a.shape[0]
  dev = a.device
  _rowk_chk(a, (T, _RK_H), torch.bfloat16)
  _rowk_chk(s, (T, _RK_H), torch.float32)
  _rowk_chk(alpha, (_RK_H,), torch.float32)
  _rowk_chk(beta, (_RK_H,), torch.float32)
  _rowk_chk(w, (_RK_H,), torch.bfloat16)
  if s1 is None:
    s1 = torch.empty((T, _RK_H), dtype=torch.float32, device=dev)
  if h is None:
    h = torch.empty((T, _RK_H), dtype=torch.bfloat16, device=dev)
  if want32 and h32 is None:
    h32 = torch.empty((T, _RK_H), dtype=torch.float32, device=dev)
  _rowk_chk(s1, (T, _RK_H), torch.float32)
  _rowk_chk(h, (T, _RK_H), torch.bfloat16)
  if want32:
    _rowk_chk(h32, (T, _RK_H), torch.float32)
  if T == 0:
    return (s1, h, h32 if want32 else None)
  C, NT, RA = cfg if cfg is not None else _rowk_pick(ROWK_K1_CFG, T)
  didx = _rowk_didx(a)
  fn = _rowk_mod(didx).get(_rowk_k1_name(C, NT, RA, 1 if want32 else 0))
  _rk50_launch(fn, T * C, NT, 0, torch.cuda.current_stream(dev).cuda_stream, (a.data_ptr(), s.data_ptr(), alpha.data_ptr(), beta.data_ptr(), w.data_ptr(), s1.data_ptr(), h.data_ptr(), h32.data_ptr() if want32 else 0), didx)
  return (s1, h, h32 if want32 else None)

def boundary_ffn(f, s1, alpha, beta, w_post, w_next, nc, s2=None, out=None, cfg=None):
  T = f.shape[0]
  dev = f.device
  assert nc in (1024, _RK_H), nc
  _rowk_chk(f, (T, nc), torch.bfloat16)
  _rowk_chk(s1, (T, _RK_H), torch.float32)
  _rowk_chk(alpha, (_RK_H,), torch.float32)
  _rowk_chk(beta, (_RK_H,), torch.float32)
  _rowk_chk(w_post, (_RK_H,), torch.bfloat16)
  _rowk_chk(w_next, (_RK_H,), torch.bfloat16)
  if s2 is None:
    s2 = torch.empty((T, _RK_H), dtype=torch.float32, device=dev)
  if out is None:
    out = torch.empty((T, _RK_H), dtype=torch.bfloat16, device=dev)
  _rowk_chk(s2, (T, _RK_H), torch.float32)
  _rowk_chk(out, (T, _RK_H), torch.bfloat16)
  if T == 0:
    return (s2, out)
  C, NT, RA = cfg if cfg is not None else _rowk_pick(ROWK_K2_CFG, T)
  didx = _rowk_didx(f)
  fn = _rowk_mod(didx).get(_rowk_k2_name(C, NT, nc, RA if nc == _RK_H else 0))
  _rk50_launch(fn, T * C, NT, 0, torch.cuda.current_stream(dev).cuda_stream, (f.data_ptr(), s1.data_ptr(), alpha.data_ptr(), beta.data_ptr(), w_post.data_ptr(), w_next.data_ptr(), s2.data_ptr(), out.data_ptr()), didx)
  return (s2, out)

def _c43_launch(fn, grid, block, smem, stream_ptr, args, pdl=False):
  if _C35C['g2'] is not None and id(fn) in _C35C['fns']:
    grid = _C35C['g2']
  return _c35c_launch_base(fn, grid, block, smem, stream_ptr, args, pdl=pdl)

def _c35c_launch_base(fn, grid, block, smem, stream_ptr, args, pdl=False):
  vals, types = ([], [])
  for a in args:
    if isinstance(a, np.integer):
      vals.append(int(a))
      types.append(ctypes.c_int)
    else:
      vals.append(int(a))
      types.append(ctypes.c_void_p)
  if pdl:
    cfg = _c43_cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
    cfg.sharedMemBytes = smem
    cfg.hStream = _c43_cu.CUstream(stream_ptr)
    attr = _c43_cu.CUlaunchAttribute()
    attr.id = _c43_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value.programmaticStreamSerializationAllowed = 1
    cfg.attrs = [attr]
    cfg.numAttrs = 1
    err, = _c43_cu.cuLaunchKernelEx(cfg, _c43_cu.CUfunction(fn.ptr), (tuple(vals), tuple(types)), 0)
  else:
    err, = _c43_cu.cuLaunchKernel(_c43_cu.CUfunction(fn.ptr), grid, 1, 1, block, 1, 1, smem, _c43_cu.CUstream(stream_ptr), (tuple(vals), tuple(types)), 0)
  if err != _c43_cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(f'CUDA kernel launch failed: {err}')

def _dsw_dense_base(layer, x, st):
  T = x.shape[0]
  out = None
  if layer == 'qkv_gate' and T in st['_pp_qkv_t']:
    out = _pp_port_run_qkv(x, 2304, st['_pp_qkv'])
  elif layer == 'pooler' and T in st['_pp_pool_t']:
    out = _pp_port_run_pooler(x, 4096, st['_pp_pooler'])
  return _dl_pp_dense_base(layer, x, st) if out is None else out

def _k3q_dense_base(layer, x, st):
  routes = st.get('_r8')
  if routes and x.ndim == 2:
    f = routes.get((layer, x.shape[0]))
    if f is not None and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous() and (x.data_ptr() % 16 == 0):
      try:
        y = f(x, _R8_N[layer])
      except (KeyError, RuntimeError):
        y = None
      if y is not None:
        return y
  return _r8_dense_base(layer, x, st)

def _nbd_previous_dense(layer, x, st):
  q = st.get('_qdm')
  if q is not None and st.get('_qdm_now') and (layer == 'qkv_gate') and (x.ndim == 2) and (x.shape[0] == 128) and (x.dtype == torch.bfloat16) and x.is_contiguous() and (x.data_ptr() % 128 == 0):
    y = _r8_rt_tt_v14_qkv_run_qkvbig(x, 'qkv_gate', 2304, q['el'])
    if y is not None:
      if st.get('_qdm_now') == 'late':
        st['_qdm_pending'] = x
        return y
      main = torch.cuda.current_stream()
      side = st['side']
      side.wait_stream(main)
      with torch.cuda.stream(side):
        rc = q['dm'].l2_demote_launch(x.data_ptr(), x.numel() * 2, side.cuda_stream)
      if rc:
        raise RuntimeError(f'l2_demote launch failed: {rc}')
      return y
  return _qdm_prev_dense(layer, x, st)

def _r8_dense_base(layer, x, st):
  out = _dsw_run(layer, x, st)
  return _dsw_dense_base(layer, x, st) if out is None else out

def _qdm_prev_dense(layer, x, st):
  out = _k3q_dense_base(layer, x, st)
  if layer == 'pooler' and x.ndim == 2 and torch.cuda.is_current_stream_capturing() and _k3q_on(x.shape[0], _rowk_didx(x)):
    sp = torch.cuda.current_stream(x.device).cuda_stream
    _K3Q_POOL.pop(sp, None)
    info = _k3q_capinfo(sp)
    if info is not None and len(info[1]) == 1:
      err, ty = cu.cuGraphNodeGetType(info[1][0])
      if err == _K3Q_OK and ty == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
        _K3Q_POOL[sp] = (info[0], int(info[1][0]))
  return out

def _dense(layer, x, st):
  T = x.shape[0]
  if layer in _NBD_ON and x.ndim == 2 and (x.dtype == torch.bfloat16) and x.is_cuda and x.is_contiguous() and (9 <= T < 16 or 17 <= T < 32):
    P = 16 if T < 16 else 32
    xp = torch.empty((P, x.shape[1]), dtype=x.dtype, device=x.device)
    _nbd_pad[_nbd_triton.cdiv(P * x.shape[1], 1024),](x, xp, T, x.shape[1], P, 1024)
    return _nbd_previous_dense(layer, xp, st)[:T]
  return _nbd_previous_dense(layer, x, st)

def _dsw_d_check_kernel(s, name, w, cp, side, soff, cols, nt, S, stages):
  n, K = w.shape
  dev = w.device
  ext = s['ext']
  if cols.numel() == 0:
    cols = torch.arange(min(K, nt), device=dev)
  sel = cols[torch.linspace(0, cols.numel() - 1, min(8 * nt, cols.numel()), device=dev).round().long()]
  for b in range(0, sel.numel(), nt):
    cb = sel[b:b + nt]
    mm = cb.numel()
    x = torch.zeros(mm, K, dtype=torch.bfloat16, device=dev)
    x[torch.arange(mm, device=dev), cb] = 1
    out = torch.empty(mm, n, dtype=torch.bfloat16, device=dev)
    ext.proj_def(x, cp, out, side, soff, n // _dsw_g_BLK_ROWS, S, K // _dsw_g_CHUNK, nt, stages)
    if not torch.equal(out.float(), w[:, cb].t().float()):
      return 'one-hot mismatch'
  g = torch.Generator(device=dev)
  g.manual_seed(2000 + nt)
  for mm in sorted({nt, max(1, nt // 2 + 1)}):
    x = torch.randn(mm, K, generator=g, device=dev).to(torch.bfloat16)
    od = torch.empty(mm, n, dtype=torch.bfloat16, device=dev)
    ob = torch.empty(mm, n, dtype=torch.bfloat16, device=dev)
    ext.proj_def(x, cp, od, side, soff, n // _dsw_g_BLK_ROWS, S, K // _dsw_g_CHUNK, nt, stages)
    ext.proj(x, cp, ob, n // _dsw_g_BLK_ROWS, S, K // _dsw_g_CHUNK, nt, stages, 1)
    d, bb = (od.float(), ob.float())
    if not bool(((d - bb).abs() <= 2.0 ** (-7) * bb.abs() + 2.0 ** (-12) * bb.abs().max()).all()):
      return 'random-x mismatch vs base kernel'
  return None

def _dsw_d_decode_np(blk):
  T, C = blk.shape[:2]
  l = blk[:, :, :4096].reshape(T, C, 2, 4, 32, 2, 8).to(torch.int32)
  xw = blk[:, :, 4096:6144].contiguous().view(torch.int32).reshape(T, C, 4, 32, 4)
  pos = torch.tensor(_dsw_g_NIB_POS, device=blk.device, dtype=torch.int32)
  l = l.permute(0, 1, 2, 5, 3, 4, 6).reshape(T, C, 4, 4, 32, 8)
  xw = xw.permute(0, 1, 4, 2, 3).unsqueeze(-1)
  nb = xw >> 4 * pos & 15
  c = (nb & 7) << 1 | l >> 7
  return nb >> 3 << 15 | c + 108 << 7 | l & 127

def _dsw_d_side(w, blk, S):
  n, K = w.shape
  kc = K // _dsw_g_CHUNK
  dev = w.device
  v = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  e = v >> 7 & 255
  esc = (e < 109) | (e > 123)
  vnp = torch.where(esc, v & 32895 | 108 << 7, v)
  T, C = (n // 64, kc)
  pnp = _dsw_g_pack(_dsw_d_u16(vnp).view(torch.bfloat16).view(n, K)).view(torch.int16).to(torch.int32) & 65535
  if not torch.equal(_dsw_d_decode_np(blk), pnp.reshape(T, C, 4, 4, 32, 8)):
    return (None, 'no-patch decode != W_np')
  rc = esc.nonzero()
  r, c = (rc[:, 0], rc[:, 1])
  ncta = T * S
  if S > 1:
    bnd = torch.tensor([s_ * kc // S for s_ in range(1, S)], dtype=torch.int64, device=dev)
    split = torch.bucketize(c // _dsw_g_CHUNK, bnd, right=True)
  else:
    split = torch.zeros_like(c)
  cta = r // 64 * S + split
  key = (cta * 64 + r % 64) * K + c
  order = torch.argsort(key)
  r, c, cta, key = (r[order], c[order], cta[order], key[order])
  E = int(r.numel())
  cnt = torch.bincount(cta, minlength=ncta)
  if E and int(cnt.max()) > _dsw_D_CAP:
    return (None, f'overflow {int(cnt.max())} > {_dsw_D_CAP}')
  wb, wn = (v[r, c], vnp[r, c])
  ent = torch.stack([_dsw_d_u16(c.to(torch.int32)), _dsw_d_u16((r % 64).to(torch.int32)), _dsw_d_u16(wn), _dsw_d_u16(wb)], 1)
  side = torch.zeros(max(1, E), 4, dtype=torch.int16, device=dev)
  side[:E] = ent
  side = side.contiguous().view(torch.int32).view(-1, 2).contiguous()
  soff = torch.zeros(ncta + 1, dtype=torch.int32, device=dev)
  soff[1:] = torch.cumsum(cnt, 0).to(torch.int32)
  s16 = side.view(torch.int16).view(-1, 4)[:E].to(torch.int32) & 65535
  ec = torch.repeat_interleave(torch.arange(ncta, device=dev), cnt) if E else torch.zeros(0, dtype=torch.int64, device=dev)
  row = ec // S * 64 + s16[:, 1]
  col = s16[:, 0].to(torch.int64)
  sp = ec % S
  lo = sp * kc // S
  hi = (sp + 1) * kc // S
  ch = col // _dsw_g_CHUNK
  flat = row * K + col
  ok = E == int(esc.sum()) and bool(((ch >= lo) & (ch < hi)).all()) and bool((s16[:, 1] < 64).all()) and bool(esc[row, col].all()) and torch.equal(s16[:, 3], v[row, col]) and torch.equal(s16[:, 2], vnp[row, col]) and (int(torch.unique(flat).numel()) == E) and (E < 2 or bool((key[1:] > key[:-1]).all()))
  if not ok:
    return (None, 'side list check failed')
  if E:
    wf = _dsw_d_u16(wb).view(torch.bfloat16).float()
    wnf = _dsw_d_u16(wn).view(torch.bfloat16).float()
    emu = (wnf + (wf - wnf)).to(torch.bfloat16).float()
    nbad = int((emu != wf).sum())
    if nbad:
      return (None, f'inexact deferred sum at {nbad} escapes (base kept)')
  return ((side, soff), (r, c))


def _dsw_g_compress(pk):
  T, C = pk.shape[:2]
  v = pk.view(torch.int16).to(torch.int32) & 65535
  sgn, e, mant = (v >> 15 & 1, v >> 7 & 255, v & 127)
  c = e - 108
  esc = (c < 1) | (c > 15)
  c = torch.where(esc, torch.zeros_like(c), c)
  lb = (c & 1) << 7 | mant
  nib = sgn << 3 | c >> 1
  flat = esc.reshape(T * C, 4096)
  cnt = flat.sum(1)
  if int(cnt.max()) > 15:
    return None
  ids = torch.arange(4096, device=pk.device).view(1, 4096)
  ent = e.reshape(T * C, 4096) << 12 | ids
  wqp = ids >> 8 & 3
  skey = torch.where(flat, wqp * 4096 + ids, torch.full_like(ids, 1 << 20))
  order = torch.argsort(skey, dim=1, stable=True)[:, :15]
  sel = torch.gather(ent, 1, order)
  valid = torch.arange(15, device=pk.device).view(1, 15) < cnt.view(-1, 1)
  exc = torch.zeros(T * C, 16, dtype=torch.int32, device=pk.device)
  cq = torch.stack([(flat & (wqp == q)).sum(1) for q in range(4)], 1)
  bq = 1 + torch.cumsum(cq, 1)
  exc[:, 0] = (bq[:, 0] | bq[:, 1] << 8 | bq[:, 2] << 16 | bq[:, 3] << 24).to(torch.int32)
  exc[:, 1:] = torch.where(valid, sel, torch.zeros_like(sel))
  l = lb.view(T, C, 2, 2, 4, 32, 8).permute(0, 1, 2, 4, 5, 3, 6).contiguous().to(torch.uint8)
  pos = torch.tensor(_dsw_g_NIB_POS, device=pk.device, dtype=torch.int32)
  xw = (nib << 4 * pos).sum(-1).to(torch.int32)
  xw = xw.permute(0, 1, 3, 4, 2).contiguous()
  out = torch.empty(T, C, 6208, dtype=torch.uint8, device=pk.device)
  out[:, :, :4096] = l.reshape(T, C, 4096)
  out[:, :, 4096:6144] = xw.reshape(T, C, 512).view(torch.uint8).reshape(T, C, 2048)
  out[:, :, 6144:] = exc.reshape(T, C, 16).view(torch.uint8).reshape(T, C, 64)
  return out

def _dsw_g_decompress(blk):
  T, C = blk.shape[:2]
  l = blk[:, :, :4096].reshape(T, C, 2, 4, 32, 2, 8).to(torch.int32)
  xw = blk[:, :, 4096:6144].contiguous().view(torch.int32).reshape(T, C, 4, 32, 4)
  pos = torch.tensor(_dsw_g_NIB_POS, device=blk.device, dtype=torch.int32)
  l = l.permute(0, 1, 2, 5, 3, 4, 6).reshape(T, C, 4, 4, 32, 8)
  xw = xw.permute(0, 1, 4, 2, 3).unsqueeze(-1)
  nb = xw >> 4 * pos & 15
  sgn, c1 = (nb >> 3, nb & 7)
  c = c1 << 1 | l >> 7
  v = sgn << 15 | c + 108 << 7 | l & 127
  exc = blk[:, :, 6144:].contiguous().view(torch.int32).reshape(T, C, 16)
  v = v.reshape(T, C, 4096)
  w0 = exc[:, :, 0]
  nb = [w0 >> 8 * q & 255 for q in range(4)]
  for j in range(1, 16):
    ent = exc[:, :, j]
    wqj = ent >> 8 & 3
    lo = torch.where(wqj == 0, torch.ones_like(ent), torch.stack(nb, 0).gather(0, (wqj - 1).clamp(min=0).long().unsqueeze(0)).squeeze(0))
    hi = torch.stack(nb, 0).gather(0, wqj.long().unsqueeze(0)).squeeze(0)
    in_warp = (lo <= j) & (j < hi)
    in_all = j <= nb[3] - 1
    if bool((in_warp != in_all).any()):
      return None
    live = in_all
    posj = (ent & 4095).to(torch.int64)
    exj = ent >> 12
    cur = torch.gather(v, 2, posj.unsqueeze(-1)).squeeze(-1)
    new = cur & ~32640 | exj << 7
    v.scatter_(2, posj.unsqueeze(-1), torch.where(live, new, cur).unsqueeze(-1))
  return v.reshape(T, C, 4, 4, 32, 8).to(torch.int16)

def _dsw_g_ext():
  source = _dsw_g_CUDA_SRC.split('\nvoid proj(', 1)[0] + '''
void proj(torch::Tensor x, torch::Tensor wpack, torch::Tensor out, int64_t n_tiles, int64_t S, int64_t kc,
          int64_t nt, int64_t stages, int64_t comp) {
  TORCH_CHECK(nt == 32 && stages == 12 && S == 1 && comp == 1, "unsupported dsw config");
  launch<32, 12, 1, true, false>(x, wpack, out, n_tiles, kc);
}
void proj_def(torch::Tensor x, torch::Tensor wpack, torch::Tensor out, torch::Tensor side, torch::Tensor soff,
              int64_t n_tiles, int64_t S, int64_t kc, int64_t nt, int64_t stages) {
  TORCH_CHECK(nt == 32 && stages == 12 && S == 1, "unsupported dsw deferred config");
  launch<32, 12, 1, true, true>(x, wpack, out, n_tiles, kc, side.data_ptr(), soff.data_ptr());
}
'''
  source = source.replace('%WGMMA%', ''.join((_dsw_g_gen_wgmma(n) for n in (16, 32, 64, 128))))
  source = source.replace('cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true;', 'TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "dsw smem attribute failed"); attr = true;')
  cpp = _dsw_g_CPP_SRC.replace('torch::Tensor prof(int64_t nctas);\n', '').replace('torch::Tensor dbg();\n', '')
  return load_inline(name='_dsw_up32_' + hashlib.sha256(source.encode()).hexdigest()[:12], cpp_sources=cpp, cuda_sources=source, functions=['proj', 'proj_def'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--expt-relaxed-constexpr'])

def _dsw_g_pack(w):
  n, k = w.shape
  v = w.contiguous().view(n // 64, 4, 2, 8, k // 64, 4, 2, 4, 2)
  return v.permute(0, 4, 5, 1, 3, 7, 6, 2, 8).contiguous().view(n // 64, k // 64, 4, 4, 32, 8)

def _dsw_harden_cuda(source):
  old = 'return cudaGetLastError() == cudaSuccess ? 0 : -8;'
  if source.count(old) != 1 or source.count('cudaLaunchKernelEx(&lc, kern,') != 1:
    raise RuntimeError('unexpected dsw donor launch source')
  source = source.replace('cudaLaunchKernelEx(&lc, kern,', 'const cudaError_t dsw_launch_rc = cudaLaunchKernelEx(&lc, kern,')
  return source.replace(old, 'const cudaError_t dsw_last_error = cudaGetLastError(); return dsw_launch_rc == cudaSuccess && dsw_last_error == cudaSuccess ? 0 : -8;')

def _dsw_p_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
  wr, wk, ku, s = cfg
  m, k = x.shape
  rc = ext.dsw_pool32_m32x_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)
  if query == 0 and rc:
    raise RuntimeError(f'dsw pooler32 launch failed: {rc}')
  return rc

def _dsw_p_prepare(w):
  source = _dsw_harden_cuda(_dsw_p_CUDA).replace('r3_pool32_pooler_d9_cap2_a_m32x', 'dsw_pool32_m32x')
  name = '_dsw_pool32_' + hashlib.sha256(source.encode()).hexdigest()[:12]
  ext = load_inline(name, _dsw_p_CPP.replace('r3_pool32_pooler_d9_cap2_a_m32x', 'dsw_pool32_m32x'), cuda_sources=source, functions=['dsw_pool32_m32x_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)
  for fmt in (1, 0):
    pk = _pp_b2p_tt_v10_m32x_m32x_pack_format(w, fmt, 0, 5)
    p = None if pk is None else _pp_b2p_tt_v10_m32x_m32x_stream(pk, 2, *_dsw_P_CFG)
    if p is None:
      continue
    p.update(ext=ext, idx=0 if fmt else 1, cfg=_dsw_P_CFG, n=4096)
    if _dsw_p_verify_onehot(ext, p['idx'], p, w, _dsw_P_CFG, 32) and _dsw_p_verify_random(ext, p['idx'], p, w, _dsw_P_CFG, [9, 16, 17, 24, 32]):
      return p
  return None

def _dsw_p_run(x, p):
  out = torch.empty((32, 4096), dtype=torch.bfloat16, device=x.device)
  rc = _dsw_p_launch_raw(p['ext'], p['idx'], p, x, out, 4096, _dsw_P_CFG)
  if rc:
    raise RuntimeError(f'dsw pooler32 launch failed: {rc}')
  return out



def _dsw_q_build():
  source = _dsw_harden_cuda(_dsw_q_CUDA).replace('m32x_q_', 'dsw_q32_')
  name = '_dsw_q32_' + hashlib.sha256(source.encode()).hexdigest()[:12]
  return load_inline(name, _dsw_q_CPP.replace('m32x_q_', 'dsw_q32_'), cuda_sources=source, functions=['dsw_q32_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)

def _dsw_q_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
  wr, wk, ku, s = cfg
  m, k = x.shape
  rc = ext.dsw_q32_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)
  if query == 0 and rc:
    raise RuntimeError(f'dsw qkv32 launch failed: {rc}')
  return rc

def _dsw_q_make_plan(ext, weights, fmt):
  pack = _pp_tt_v10_m32x_m32x_pack_format(weights, fmt, 0, 5)
  if pack is None:
    return None
  stream = _q16_m32x_stream(pack, 1, *_dsw_q_CFG)
  if stream is None:
    return None
  plan = dict(stream, ext=ext, idx=0 if fmt == 1 else 1, n=2304, cfg=_dsw_q_CFG)
  x = weights[:32]
  out = torch.empty((32, 2304), dtype=torch.bfloat16, device=weights.device)
  capacity = _dsw_q_launch_raw(ext, plan['idx'], plan, x, out, 2304, _dsw_q_CFG, 1)
  attr = _dsw_q_launch_raw(ext, plan['idx'], plan, x, out, 2304, _dsw_q_CFG, 2)
  if capacity < 144 or attr < 0 or attr % 1000:
    return None
  return plan

def _dsw_q_prepare(w):
  ext = _dsw_q_build()
  for fmt in (1, 0):
    p = _dsw_q_make_plan(ext, w, fmt)
    if p is None:
      continue
    if _dsw_q_verify_onehot(ext, p['idx'], p, w, _dsw_q_CFG, 32) and _dsw_q_verify_random(ext, p['idx'], p, w, _dsw_q_CFG, [9, 16, 17, 24, 32]):
      return p
  return None

def _dsw_q_run(x, plan):
  out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
  rc = _dsw_q_launch_raw(plan['ext'], plan['idx'], plan, x, out, 2304, _dsw_q_CFG)
  if rc:
    raise RuntimeError(f'm32x qkv launch failed: {rc}')
  return out



def _dsw_run(layer, x, st):
  if x.ndim != 2 or x.dtype != torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()) or x.data_ptr() % 16:
    return None
  ds = st.get('_dsw', {})
  key = (layer, x.shape[0])
  p = ds.get(key)
  if p is None or x.device != p['device'] or x.shape[1] != p['k']:
    return None
  with torch.cuda.device(x.device):
    if key == ('qkv_gate', 32):
      return _dsw_q_run(x, p['plan'])
    if key == ('pooler', 32):
      return _dsw_p_run(x, p['plan'])
    if key == ('unpooler', 16):
      return _cps_run_cps(x, 'unpooler', 8192, p['plan'])
    if key == ('unpooler', 32):
      return _dsw_u32_run(x, p['plan'])
  return None

def _dsw_u32_prepare(w):
  pk = _dsw_g_pack(w)
  blk = _dsw_g_compress(pk)
  if blk is None:
    return None
  dec = _dsw_g_decompress(blk)
  if dec is None or not torch.equal(dec, pk.view(torch.int16).reshape(*pk.shape[:2], 4, 4, 32, 8)):
    return None
  sd, info = _dsw_d_side(w, blk, 1)
  if sd is None:
    return None
  cp = blk.permute(1, 0, 2).contiguous()
  ext = _dsw_g_ext()
  bad = _dsw_d_check_kernel({'ext': ext}, 'unpooler', w, cp, sd[0], sd[1], torch.unique(info[1]), 32, 1, 12)
  if bad is not None:
    return None
  return {'ext': ext, 'cp': cp, 'side': sd[0], 'soff': sd[1]}

def _dsw_u32_run(x, p):
  out = torch.empty((32, 8192), dtype=torch.bfloat16, device=x.device)
  p['ext'].proj_def(x, p['cp'], out, p['side'], p['soff'], 128, 1, 64, 32, 12)
  return out

def _dsw_weight_ok(w, shape):
  return w.ndim == 2 and tuple(w.shape) == shape and (w.dtype == torch.bfloat16) and w.is_cuda and w.is_contiguous() and (w.data_ptr() % 16 == 0) and (torch.cuda.get_device_capability(w.device) == (9, 0))

def _f16_alloc(dev, T=16):
  P = T * 8
  ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
  tw = torch.empty((T, 8), dtype=torch.float32, device=dev)
  meta = torch.empty(8 + 257 * 8 + 2 * P + 256, dtype=torch.int32, device=dev)
  ss = torch.empty((P, 256), dtype=torch.float32, device=dev)
  return (ids, tw, meta, ss)

def _f16_args(f16, st, ids, tw, meta, ss, ls):
  return (f16['part'].data_ptr(), f16['cnt'].data_ptr(), st['rt']['wf'].data_ptr(), st['rt']['bias'].data_ptr(), ids.data_ptr(), tw.data_ptr(), meta.data_ptr(), ss.data_ptr(), ls.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), 0)

def _f16_build(inst, depth):
  full = inst if len(inst) == 14 else inst + (0,) * 7
  args = ', '.join(map(str, (*full, depth)))
  source = _f16_source().replace('@@CASES@@', 'case 0: return dd_cap2_b_cpssm_launch_t<%s>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query,f16a);' % args)
  name = 'f16_cps_' + _f16_hashlib.sha256(source.encode()).hexdigest()[:12]
  ext = load_inline(name, _F16_CPP, cuda_sources=source, functions=['f16_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
  return (ext, name)

def _f16_kernel_fn(data, st):
  T = data['config']['tokens']
  f16 = st.get('_f16')
  if T != 16 or not st.get('_fold16_on') or f16 is None:
    return _f16_kfn_base(data, st)
  dev = data['stream'].device
  qkv = _dense('qkv_gate', data['attn_input'], st)
  o_in = attention(data, qkv)
  a = _dense('o', o_in.reshape(T, 1024), st)
  s1, h, h32 = boundary_attn(a, data['stream'], st['alpha1'], st['beta1'], st['w_pre_ffn'], False)
  ids, tw, meta, ss = _f16_alloc(dev, T)
  wrap = f16['wrap']
  n0 = wrap.fired
  wrap.cur = _f16_args(f16, st, ids, tw, meta, ss, data['local_start'])
  try:
    p = _dense('pooler', h, st)
  finally:
    wrap.cur = None
  if wrap.fired != n0 + 1:
    _K3Q_POOL.pop(torch.cuda.current_stream(dev).cuda_stream, None)
    return _stock_kernel(data, st)
  x = pre_expert_norm(p, st['w_pre_expert'])
  f = _dense('unpooler', _moe_gemms(x, tw, meta, ss, st), st)
  s2, out = boundary_ffn(f, s1, st['alpha2'], st['beta2'], st['w_post_ffn'], st['w_next'], HIDDEN)
  return (out, s2, ids)

def _f16_setup(st, weights):
  t0 = _f16_time.time()
  dev = weights['qkv_gate'].device
  st['_fold16_on'] = False
  if not _F16_ON:
    return
  sms = None
  try:
    plans = st['_pp_pooler']['p16']['plans']
    orig_sp = plans[_F16_KEY]
    assert isinstance(orig_sp.get('inst'), tuple) and orig_sp['inst'][:2] == (1, 2), orig_sp.get('inst')
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    grid = 4096 // 16 + 8
    f16 = {'part': torch.zeros((32, 16, 256), dtype=torch.float32, device=dev), 'cnt': torch.zeros(2, dtype=torch.int32, device=dev)}
    with torch.cuda.device(dev):
      ext, name = _f16_build(orig_sp['inst'], orig_sp['depth'])
      wrap = _F16Ext(ext, orig_sp['ext'], orig_sp['inst_id'])
      fold_sp = dict(orig_sp, ext=wrap, inst_id=0)
      q = lambda qq: ext.f16_launch(0, 0, 0, 0, 0, 16, 4096, 8192, 1, 8, 16, 1, 0, 0, 0, qq, *[0] * 12)
      regs, occ, smem = (q(2), q(3), q(4))
      _F16_INFO.update(name=name, regs=regs, occ=occ, smem=smem)
      if not (occ >= 2 and grid <= occ * sms and (regs // 1000 <= 128)):
        raise RuntimeError('co-residency: regs %s occ %s sms %s grid %s' % (regs, occ, sms, grid))
      f16['wrap'] = wrap
      chk = _F16_INFO['check'] = 'not run; official validation required'
      plans[_F16_KEY] = fold_sp
      st['_f16'] = f16
      st['_fold16_on'] = True
      _LPP_ON['k3pdl_t16'] = False
      torch.cuda.synchronize(dev)
  except Exception as e:
    _F16_INFO['error'] = repr(e)[:400]
    st['_fold16_on'] = False
  _F16_INFO.update(sms=sms, grid=4096 // 16 + 8, secs=round(_f16_time.time() - t0, 1))
  print('FOLD16 %s %s' % ('on' if st['_fold16_on'] else 'OFF', _F16_INFO), flush=True)

def _f1_build(inst, kn):
  source = _f1_source(kn).replace('@@CASES@@', _f1_case(inst))
  name = 'f1_v18s_' + _f1_hashlib.sha256(source.encode()).hexdigest()[:12]
  ext = load_inline(name, _F1_CPP, cuda_sources=source, functions=['f1_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
  return (ext, name)

def _f1_case(inst):
  full = tuple(inst) + (0,) * (15 - len(inst))
  return 'case 0: return v18s_launch_t<%s>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query, f1a);' % ', '.join(map(str, full))

def _f1_kernel_fn(data, st):
  cfg = data['config']
  T = cfg['tokens']
  f1 = st.get('_f1')
  if T != 1 or not st.get('_fold1_on') or f1 is None:
    return _f1_slb_base(data, st)
  dev = data['stream'].device
  qkv = _dense('qkv_gate', data['attn_input'], st)
  o_in = attention(data, qkv)
  a = _ig_o(o_in.reshape(T, 1024), st)
  s1, h, h32 = boundary_attn(a, data['stream'], st['alpha1'], st['beta1'], st['w_pre_ffn'], True)
  ids = torch.empty((1, 8), dtype=torch.int32, device=dev)
  tw = torch.empty((1, 8), dtype=torch.float32, device=dev)
  p = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
  ok = h32 is not None and h.is_contiguous() and h32.is_contiguous() and (h.dtype == torch.bfloat16) and (tuple(h.shape) == (1, 8192)) and (h.data_ptr() % 16 == 0) and (h32.data_ptr() % 16 == 0)
  rc = _f1_launch(f1, f1['ext'], h, p, h32, ids, tw, st) if ok else -100
  if rc != 0:
    return _stock_kernel(data, st)
  else:
    f = _f1_moe(p, ids, tw, data['local_start'], st, f1)
  s2, out = boundary_ffn(f, s1, st['alpha2'], st['beta2'], st['w_post_ffn'], st['w_next'], 1024)
  return (out, s2, ids)

def _f1_knobs(over=None):
  k = dict(_F1_DEFAULT)
  k.update(_F1_CFG.get('knobs', {}))
  for a, b in (over or {}).items():
    assert a in _F1_KNOBS, a
    k[a] = int(b)
  return tuple((int(k[n]) for n in _F1_KNOBS))

def _f1_launch(f1, ext, h, out, h32, ids, tw, st, query=0, kn=None):
  plan = f1['plan']
  wr, wk, ku, s = plan['cfg']
  return ext.f1_launch(0, plan['wp'].data_ptr(), h.data_ptr(), out.data_ptr(), plan['esc'].data_ptr(), 1, 4096, 8192, wr, wk, ku, s, plan['t01'], plan['u01'], torch.cuda.current_stream(h.device).cuda_stream, query, f1['part'].data_ptr(), f1['cnt'].data_ptr(), st['rt']['w32'].data_ptr(), h32.data_ptr(), st['rt']['bias'].data_ptr(), ids.data_ptr(), tw.data_ptr(), f1['rflag'].data_ptr(), f1['ts'].data_ptr() if f1.get('ts') is not None else 0, _f1_ncons(st, kn or f1['cur']))

def _f1_moe(x, ids, tw, ls, st, f1):
  kn = st.get('_st1_kn')
  if not kn or f1['cur'][6] != 1:
    return _st1_f1_moe_base(x, ids, tw, ls, st, f1)
  dev = x.device
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  mod = _st1_module(didx, kn)
  mx = st
  inter = torch.empty((8, 4096), dtype=torch.bfloat16, device=dev)
  y = torch.empty((8, 4096), dtype=torch.bfloat16, device=dev)
  ss = torch.empty((8, 256), dtype=torch.float32, device=dev)
  out = torch.empty((1, 1024), dtype=torch.bfloat16, device=dev)
  sp = torch.cuda.current_stream(dev).cuda_stream
  i32 = np.int32
  grid = st['_c43_grid']
  g2 = st.get('_c43_grid_g2') or grid
  pdl = st['_mx']['pdl']
  fl = f1['rflag'].data_ptr()
  with torch.cuda.device(dev):
    _c43_launch(mod.get_function('st_gemm1n_f1'), grid, 256, 0, sp, (mx['w13_w'].data_ptr(), mx['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(), ids.data_ptr(), i32(1), ls.data_ptr(), i32(32), st['w13_gs'].data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), st['w_pre_expert'].data_ptr(), fl), pdl=pdl)
    _c43_launch(mod.get_function('st_gemm2_f1'), int(g2), 256, _G2P_SMEM if len(kn) > 5 and kn[5] else 0, sp, (mx['w2_w'].data_ptr(), mx['w2_s'].data_ptr(), inter.data_ptr(), y.data_ptr(), ids.data_ptr(), i32(1), ls.data_ptr(), i32(32), st['w2_gs'].data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), fl), pdl=pdl)
    uargs = (st['mmw_unpooler_slice']['frag'].data_ptr(), y.data_ptr(), ss.data_ptr(), ids.data_ptr(), ls.data_ptr(), i32(32), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(1024), fl)
    if kn[4]:
      _upc_launch(mod.get_function('st_unpool_c2'), _UPC_GRID, 256, sp, uargs, cluster=1)
    else:
      _c43_launch(mod.get_function('st_unpool_f1'), 64, 512, 0, sp, uargs, pdl=pdl)
  return out

def _f1_ncons(st, k):
  n = _st1_ncons_base(st, k)
  kn = st.get('_st1_kn')
  if n and kn and kn[4]:
    n += _UPC_GRID - 64
  return n

def _st1_ncons_base(st, k):
  if not k[6]:
    return 0
  grid = st['_c43_grid']
  return int(grid) + int(st.get('_c43_grid_g2') or grid) + 64

def _f1_setup(st, weights):
  t0 = _f1_time.time()
  st['_fold1_on'] = False
  if not _F1_ON:
    return
  dev = weights['qkv_gate'].device
  sms = None
  try:
    ps = st['_pp_pooler']['p1']
    plan = ps['plan']
    assert plan is not None and 1 in st.get('_pp_pool_t', ()), 'T=1 v18s pooler route not active'
    inst, cfg = _pp_V18_SMALL['pooler', 1]
    insts = [tuple(inst), _pp_v18s_bf16_twin(tuple(inst))]
    use = insts[plan['inst_id']]
    assert use is not None and use[0] == plan['fmt'] and (tuple(plan['cfg']) == tuple(cfg) == (2, 16, 8, 1)), (use, plan.get('fmt'), plan.get('cfg'))
    assert tuple(st['rt']['f32_cfg'][1]) == (8, 2, 8), st['rt']['f32_cfg'][1]
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    kn = _f1_knobs()
    f1 = {'part': torch.zeros((2, 8, 256), dtype=torch.float32, device=dev), 'cnt': torch.zeros(2, dtype=torch.int32, device=dev), 'rflag': torch.zeros(4, dtype=torch.int32, device=dev), 'plan': plan, 'exts': {}, 'ts': torch.zeros((129, 8), dtype=torch.int64, device=dev) if kn[0] or _F1_CFG.get('ts_buf') else None}
    want = [kn] + [_f1_knobs(v) for v in _F1_CFG.get('extra', ())]
    with torch.cuda.device(dev):
      didx = dev.index if dev.index is not None else torch.cuda.current_device()
      for i, k in enumerate(want):
        try:
          ext, name = _f1_build(use, k)
          q = lambda qq: ext.f1_launch(0, 0, 0, 0, 0, 1, 4096, 8192, 2, 16, 8, 1, 0, 0, 0, qq, *[0] * 10)
          regs, occ = (q(2), q(1))
          _F1_INFO[k] = dict(name=name, regs=regs, occ=occ)
          grid = 4096 // 32 + 1
          if not (occ >= 1 and grid <= occ * sms and (regs // 1000 <= 64)):
            raise RuntimeError('co-residency %s: regs %s occ %s sms %s grid %s' % (k, regs, occ, sms, grid))
          chk = 'not run; official validation required'
          _F1_INFO[k]['check'] = chk
          f1['exts'][k] = ext
        except Exception as e:
          if i == 0:
            raise
          _F1_INFO.setdefault('extra_errors', {})[k] = repr(e)[:300]
      f1['cur'] = kn
      f1['ext'] = f1['exts'][kn]
      st['_f1'] = f1
      st['_fold1_on'] = True
      torch.cuda.synchronize(dev)
  except Exception as e:
    _F1_INFO['error'] = repr(e)[:600]
    st['_fold1_on'] = False
  _F1_INFO.update(sms=sms, grid=4096 // 32 + 1, secs=round(_f1_time.time() - t0, 1))
  print('FOLD1 %s %s' % ('on' if st['_fold1_on'] else 'OFF', _F1_INFO), flush=True)

def _f32_alloc(dev):
  ids = torch.empty((32, 8), dtype=torch.int32, device=dev)
  tw = torch.empty((32, 8), dtype=torch.float32, device=dev)
  meta = torch.empty(2872, dtype=torch.int32, device=dev)
  ss = torch.empty((256, 256), dtype=torch.float32, device=dev)
  return (ids, tw, meta, ss)

def _f32_build():
  source = _f32_source()
  name = 'fd32_pool_' + _f32_hashlib.sha256((source + _F32_CPP).encode()).hexdigest()[:12]
  ext = load_inline(name, _F32_CPP, cuda_sources=source, functions=['fd32p_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
  return (ext, name)

def _f32_k3(p, st):
  had, old = ('k3pdl_t32' in _LPP_ON, _LPP_ON.get('k3pdl_t32'))
  _LPP_ON['k3pdl_t32'] = False
  try:
    return pre_expert_norm(p, st['w_pre_expert'])
  finally:
    if had:
      _LPP_ON['k3pdl_t32'] = old
    else:
      _LPP_ON.pop('k3pdl_t32', None)

def _f32_kernel_fn(data, st):
  T = data['config']['tokens']
  f = st.get('_f32')
  if T != 32 or not st.get('_fold32_on') or f is None:
    return _f32_kfn_base(data, st)
  dev = data['stream'].device
  qkv = _dense('qkv_gate', data['attn_input'], st)
  o_in = attention(data, qkv)
  a = _dense('o', o_in.reshape(T, 1024), st)
  s1, h, h32 = boundary_attn(a, data['stream'], st['alpha1'], st['beta1'], st['w_pre_ffn'], False)
  ls = data['local_start']
  if h.dtype == torch.bfloat16 and tuple(h.shape) == (32, 8192) and h.is_contiguous() and (h.data_ptr() % 16 == 0) and (h.device == f['part'].device) and (ls.dtype == torch.int32) and (ls.device == h.device):
    ids, tw, meta, ss = _f32_alloc(dev)
    p = torch.empty((32, 4096), dtype=torch.bfloat16, device=dev)
    rc = _f32_launch(f, h, p, ids, tw, meta, ss, ls)
    if rc:
      raise RuntimeError('fold32 launch failed: %d' % rc)
    x = _f32_k3(p, st)
  else:
    return _stock_kernel(data, st)
  f_ = _dense('unpooler', _moe_gemms(x, tw, meta, ss, st), st)
  s2, out = boundary_ffn(f_, s1, st['alpha2'], st['beta2'], st['w_post_ffn'], st['w_next'], HIDDEN)
  return (out, s2, ids)
_pcl_prev_kernel = _f32_kernel_fn

def _f32_launch(f, x, out, ids, tw, meta, ss, ls, lg=None):
  plan = f['plan']
  wr, wk, ku, s = _dsw_P_CFG
  return f['ext'].fd32p_launch(plan['idx'], plan['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), plan['esc'].data_ptr(), x.shape[0], 4096, x.shape[1], wr, wk, ku, s, plan['t01'], plan['u01'], torch.cuda.current_stream(x.device).cuda_stream, 0, *f['ptrs'], ids.data_ptr(), tw.data_ptr(), meta.data_ptr(), ss.data_ptr(), ls.data_ptr(), *f['gs'], 0 if lg is None else lg.data_ptr())

def _f32_setup(st, weights):
  t0 = _f32_time.time()
  dev = weights['qkv_gate'].device
  st['_fold32_on'] = False
  if not _F32_ON:
    return
  try:
    d = st.get('_dsw', {}).get(('pooler', 32))
    if d is None:
      raise RuntimeError('no dsw pooler32 plan')
    plan = d['plan']
    if not st.get('_s6_on'):
      raise RuntimeError('S6 MoE path off (route_kernel would not be the S6 one)')
    if (N_EXPERTS, HIDDEN, BF16_KSPLIT, tuple(_dsw_P_CFG), plan.get('idx')) not in ((256, 8192, 32, (1, 16, 8, 1), 0), (256, 8192, 32, (1, 16, 8, 1), 1)):
      raise RuntimeError('unexpected router/pooler config')
    if tuple(st['rt']['wf'].shape) != (16, 256, 2, 2, 32, 4) or not st['rt']['wf'].is_contiguous():
      raise RuntimeError('router pack layout')
    with torch.cuda.device(dev):
      ext, name = _f32_build()
      gs = (st['_s6'][0][1], st['_s6'][1][1])
      q = lambda qq: ext.fd32p_launch(plan['idx'], 0, 0, 0, 0, 32, 4096, 8192, 1, 16, 8, 1, 0, 0, 0, qq, *[0] * 12)
      regs, occ, smem = (q(2), q(3), q(4))
      sms = torch.cuda.get_device_properties(dev).multi_processor_count
      grid = 132
      _F32_INFO.update(name=name, regs=regs, occ=occ, smem=smem, sms=sms, grid=grid)
      if not (occ >= 1 and grid <= occ * sms and (0 < regs // 1000 <= 128) and (regs % 1000 <= 64)):
        raise RuntimeError('co-residency: regs %s occ %s sms %s grid %s' % (regs, occ, sms, grid))
      part = torch.zeros((32, 32, 256), dtype=torch.float32, device=dev)
      cnt = torch.zeros(2, dtype=torch.int32, device=dev)
      f = {'ext': ext, 'plan': plan, 'part': part, 'cnt': cnt, 'gs_t': gs, 'ptrs': (part.data_ptr(), cnt.data_ptr(), st['rt']['wf'].data_ptr(), st['rt']['bias'].data_ptr()), 'gs': (gs[0].data_ptr(), gs[1].data_ptr())}
      chk = 'not run; official validation required'
      gst = {}
      _F32_INFO.update(gate=chk, gate_stats=gst)
      st['_f32'] = f
      st['_fold32_on'] = True
      torch.cuda.synchronize(dev)
  except Exception as e:
    _F32_INFO['error'] = repr(e)[:400]
    st['_fold32_on'] = False
  _F32_INFO['secs'] = round(_f32_time.time() - t0, 1)
  print('FOLD32 %s (fold32b: pre-summed router partials, gated) %s' % ('on' if st['_fold32_on'] else 'OFF (unfolded u45 path)', _F32_INFO), flush=True)

def _f8_alloc(dev, T=8):
  P = T * 8
  ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
  tw = torch.empty((T, 8), dtype=torch.float32, device=dev)
  meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
  ss = torch.empty(P, dtype=torch.float32, device=dev)
  return (ids, tw, meta, ss)

def _f8_args(f8, st, h32, ids, tw, meta, ss, ls, rflag=0):
  return (f8['part'].data_ptr(), f8['cnt'].data_ptr(), st['rt']['w32'].data_ptr(), h32.data_ptr(), st['rt']['bias'].data_ptr(), ids.data_ptr(), tw.data_ptr(), meta.data_ptr(), ss.data_ptr(), ls.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), 0, rflag)

def _f8_k3(v):
  if v is None:
    _LPP_ON.pop('k3pdl_t8', None)
  else:
    _LPP_ON['k3pdl_t8'] = v

def _f8_moe_src(ncons):
  src = _L8WS_CUDA_SRC
  helper = '__device__ __forceinline__ void pdl_wait() {'
  fsig = '             ,const void* tmw1,const void* tms1,const void* tmw2,const void* tms2\n#endif\n             ) {\n  const int ls_g=*ls_ptr;\n'
  fpro = '#if FC_ON\n  // PDL_A_FUSED_PROLOGUE_BEGIN\n'
  csig = '               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {\n  pdl_launch();  // LPP comb_trig8\n'
  assert [src.count(a) for a in (helper, fsig, fpro, csig, 'f8_route_acquire')] == [1, 1, 1, 1, 0], 'fold8 k3f: l8ws anchors'
  acq = '''__device__ __forceinline__ void f8_route_acquire(unsigned* fb, int which) {
  unsigned* f = fb + which;   // [0] ids / tw ready (fused), [2] meta ready (combine); [1] consumer count
  if (threadIdx.x == 0) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
    if (!v) {
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      do {
        __nanosleep(32);
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();
      } while (!v);
    }
    if (atomicAdd(fb + 1, 1u) == F8_NCONS - 1) { fb[1] = 0u; fb[0] = 0u; fb[2] = 0u; }
  }
  __syncthreads();
}
'''
  src = src.replace(helper, acq + helper, 1)
  src = src.replace(fsig, fsig.replace('             ) {\n', '             , unsigned* f8flag) {\n'), 1)
  src = src.replace(fpro, fpro + "  f8_route_acquire(f8flag, 0);   // fold8 k3f: ids come from the fold grid's route CTAs\n", 1)
  src = src.replace(csig, csig.replace('int M) {\n', 'int M, unsigned* f8flag) {\n') + '  f8_route_acquire(f8flag, 2);   // fold8 k3f: tw / pos\n', 1)
  return '#define F8_NCONS %d\n' % ncons + src

def _c3_gp2_module_base(didx):
  m = _GP2_MODS_P2.get(didx)
  if m is None:
    src = '#define NTMAX_ 4\n#define MINB_ 2\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS 0\n' + _GP2P2_SRC.replace('%RS_ASM%', _gp2_rs_asm())
    m = _MxMod(src, didx)
    _GP2_MODS_P2[didx] = m
  return m

def _gp2_module_p2(didx):
  mod = _c3_gp2_module_base(didx)
  _C3_GP2_PTRS.add(int(mod.get_function('combine_kernel').ptr))
  return mod

def _gp2_on(M):
  return 65 <= M <= 3072

def _gp2_rs_asm(ssm=False, snt=5, soff=0, scg=False):
    """GP2's RS loop generator = rs2's _rs2_rs_asm without its x option (every option off: _gp2_rs_asm() byte for byte,
    asserted below). ssm (NT >= snt): each group's scales come from this thread's shared slot (byte soff + 8/16 tid of the
    dynamic smem) instead of a global load at the group start; its 8/16 B for group g + 1 are cp.async'd in their own
    commit group after chunk 0's decode (the slot's old value is consumed by then) and read back (ld.shared) after group
    g + 1's cp.async.wait_group. scg (4-chunk groups with ssm): the slot holds a lane's 16 B scale pair (groups 2k,
    2k + 1), copied with cp.async.cg (L2 only) after chunk 0 of each odd group; ld.shared reads half grp & 1."""
    result = []
    for nt in (2, 3, 4, 5, 6, 7, 8):
        ch = 4 if nt >= 5 else 8
        ng = 64 // ch
        nr = 4 * nt
        sb = ch * nt * 1024
        S = bool(ssm) and nt >= snt
        CG = S and scg and ch == 4
        sbytes = 16 if ch == 8 or CG else 8
        names = ('wp', 'sp', 'bs', 'bl', 'bd', 'sm', 'qc', 'qs', 'tid') + (('bs1', 'bl1', 'bd1') if nt >= 5 else ())
        inp = {name: f'%{nr + i}' for i, name in enumerate(names)}
        slot = [f'mad.lo.u32 dst, {inp["tid"]}, {sbytes}, {inp["sm"]};', f'add.u32 dst, dst, {soff};']
        p = ['{', '.reg .pred accumulate, copy, copy1, more, claim;', f'.reg .b32 wr<{4 * ch}>, aa<16>, bb<16>, sf<4>;',
             '.reg .b32 sgp, sf_late, rr0, rr1, rr2, rr3, tmp;', '.reg .b32 grp, cur, dst, off, got;', '.reg .b64 dbase;',
             '.reg .b64 wp_, sp_, bp_, bp1_, ptr_, desc;', 'setp.ne.u32 accumulate, 1, 0;', f'mov.u64 wp_, {inp["wp"]};',
             f'mov.u64 sp_, {inp["sp"]};', f'mov.u64 bp_, {inp["bs"]};', 'mov.u32 grp, 0;', 'mov.u32 got, 0;',
             f'setp.ne.u32 copy, {inp["bl"]}, 0;']
        if nt >= 5:
            p += [f'mov.u64 bp1_, {inp["bs1"]};', f'setp.ne.u32 copy1, {inp["bl1"]}, 0;']
        if ch == 8 and not S:
            p += ['ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [sp_];']
        for h in range(ch):
            p += [f'add.u32 dst, {inp["sm"]}, {h * nt * 1024};', f'add.u32 dst, dst, {inp["bd"]};',
                  f'add.u64 ptr_, bp_, {h * 128};', '@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;']
            if nt >= 5:
                p += [f'add.u32 dst, {inp["sm"]}, {h * nt * 1024};', f'add.u32 dst, dst, {inp["bd1"]};',
                      f'add.u64 ptr_, bp1_, {h * 128};', '@copy1 cp.async.%CP%.shared.global [dst], [ptr_], 16;']
        if S:
            p += slot + [f'cp.async.{"cg" if CG else "ca"}.shared.global [dst], [sp_], {sbytes};']
        p += ['cp.async.commit_group;']
        for c in range(ch):
            regs = ','.join(f'wr{4 * c + i}' for i in range(4))
            p += [f'add.u64 ptr_, wp_, {c * 512};', f'ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];']

        def sgp_of(c):
            return [f'prmt.b32 sgp, sf{c // 2}, 0, {"0x4140" if c % 2 == 0 else "0x4342"};', 'mad.lo.u32 sgp, sgp, 16, 0x76007600;']

        def decode(c, sg):
            bank, out = ('aa' if c % 2 == 0 else 'bb'), []
            for s in range(4):
                w = f'wr{4 * c + s}'
                out += [f'and.b32 rr0, {w}, 0x81c081c0;', f'shf.l.wrap.b32 rr1, {w}, {w}, 10;', 'shl.b32 rr2, rr1, 3;',
                        'and.b32 rr1, rr1, 0x81c081c0;', 'mov.b32 rr2, rr2;', 'and.b32 rr2, rr2, 0x81c081c0;',
                        f'and.b32 rr3, {w}, 0x001b001b;', 'mul.lo.u32 rr3, rr3, 0x4108;', 'and.b32 rr3, rr3, 0x81c081c0;',
                        '{ .reg .b16 lo, hi; .reg .b32 sl, sh;', f'mov.b32 {{lo,hi}}, {sg};', 'mov.b32 sl, {lo,lo};',
                        'mov.b32 sh, {hi,hi};', f'mul.rn.bf16x2 {bank}{4 * s}, rr0, sl;', f'mul.rn.bf16x2 {bank}{4 * s + 1}, rr1, sh;',
                        f'mul.rn.bf16x2 {bank}{4 * s + 2}, rr2, sl;', f'mul.rn.bf16x2 {bank}{4 * s + 3}, rr3, sh;', '}']
            return out

        def mmas(c):
            bank, outs, q = ('aa' if c % 2 == 0 else 'bb'), ','.join(f'%{i}' for i in range(nr)), []
            for s in range(4):
                ars = ','.join(f'{bank}{4 * s + i}' for i in range(4))
                q += [f'add.s64 desc, dbase, {c * nt * 1024 + s * 32 >> 4};',
                      f'wgmma.mma_async.sync.aligned.m64n{8 * nt}k16.f32.bf16.bf16 {{{outs}}}, {{{ars}}}, desc, accumulate, 1, 1, 0;']
            return q + ['wgmma.commit_group.sync.aligned;', 'wgmma.wait_group.sync.aligned 1;']

        def wnext(c):
            regs = ','.join(f'wr{4 * c + i}' for i in range(4))
            return [f'add.u64 ptr_, wp_, {(ch + c) * 512};', f'@more ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];']

        def snext():          # S: this thread's scales of group grp + 1 into its slot (CG: odd groups, the next pair)
            if CG:
                return (['shr.u32 tmp, grp, 1;', 'add.u32 tmp, tmp, 1;', 'mul.wide.u32 ptr_, tmp, 512;', 'add.u64 ptr_, sp_, ptr_;']
                        + slot + ['and.b32 tmp, grp, 1;', 'setp.ne.and.u32 claim, tmp, 0, more;',
                                  '@claim cp.async.cg.shared.global [dst], [ptr_], 16;', 'cp.async.commit_group;'])
            q = (['add.u64 ptr_, sp_, 512;'] if ch == 8 else
                 ['add.u32 tmp, grp, 1;', 'shr.u32 tmp, tmp, 1;', 'mul.wide.u32 ptr_, tmp, 512;', 'add.u64 ptr_, sp_, ptr_;',
                  'add.u32 tmp, grp, 1;', 'and.b32 tmp, tmp, 1;', 'shl.b32 tmp, tmp, 3;', 'cvt.u64.u32 desc, tmp;',
                  'add.u64 ptr_, ptr_, desc;'])
            return q + slot + [f'@more cp.async.ca.shared.global [dst], [ptr_], {sbytes};', 'cp.async.commit_group;']

        def scale_dec(c):     # scales + decode of chunk c (base: in-group / chunk-6 global loads)
            if S:
                return sgp_of(c) + decode(c, 'sgp')
            q = []
            if c == 0 and ch != 8:
                q += ['shr.u32 tmp, grp, 1;', 'mul.wide.u32 ptr_, tmp, 512;', 'add.u64 ptr_, sp_, ptr_;', 'and.b32 tmp, grp, 1;',
                      'shl.b32 tmp, tmp, 3;', 'cvt.u64.u32 desc, tmp;', 'add.u64 ptr_, ptr_, desc;',
                      'ld.global.nc.L1::no_allocate.v2.u32 {sf0,sf1}, [ptr_];']
            if not (ch == 8 and c == 7):
                q += sgp_of(c)
            if ch == 8 and c == 6:
                q += ['prmt.b32 sf_late, sf3, 0, 0x4342;', 'mad.lo.u32 sf_late, sf_late, 16, 0x76007600;',
                      'add.u64 sp_, sp_, 512;', '@more ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [sp_];']
            return q + decode(c, 'sf_late' if ch == 8 and c == 7 else 'sgp')

        def bcopies():        # B of group grp + 1 into stage (grp + 1) & 1
            q = ['xor.b32 off, grp, 1;', 'and.b32 off, off, 1;', f'mul.lo.u32 off, off, {sb};', f'add.u32 off, {inp["sm"]}, off;',
                 f'add.u32 off, off, {inp["bd"]};', 'and.pred copy, copy, more;'] + (['and.pred copy1, copy1, more;'] if nt >= 5 else [])
            for h in range(ch):
                q += [f'add.u32 dst, off, {h * nt * 1024};', f'add.u64 ptr_, bp_, {ch * 128 + h * 128};',
                      '@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;']
                if nt >= 5:
                    q += ['xor.b32 dst, grp, 1;', 'and.b32 dst, dst, 1;', f'mul.lo.u32 dst, dst, {sb};', f'add.u32 dst, {inp["sm"]}, dst;',
                          f'add.u32 dst, dst, {inp["bd1"]};', f'add.u32 dst, dst, {h * nt * 1024};',
                          f'add.u64 ptr_, bp1_, {ch * 128 + h * 128};', '@copy1 cp.async.%CP%.shared.global [dst], [ptr_], 16;']
            return q + ['cp.async.commit_group;']

        def ldhalf():         # ch 4: this group's 8 B (CG: half grp & 1 of the 16 B pair)
            if not CG:
                return ['ld.shared.v2.u32 {sf0,sf1}, [dst];']
            return ['and.b32 tmp, grp, 1;', 'mad.lo.u32 dst, tmp, 8, dst;', 'ld.shared.v2.u32 {sf0,sf1}, [dst];']

        head = ['RS_GROUP:', f'setp.lt.u32 more, grp, {ng - 1};', f'setp.eq.u32 claim, grp, {ng - 1};',
                f'setp.eq.and.u32 claim, {inp["tid"]}, 0, claim;', f'setp.ne.and.u64 claim, {inp["qc"]}, 0, claim;',
                f'@claim atom.global.add.u32 got, [{inp["qc"]}], 1;', 'and.b32 off, grp, 1;', f'mul.lo.u32 off, off, {sb};',
                f'add.u32 cur, {inp["sm"]}, off;', 'shr.u32 dst, cur, 4;', 'cvt.u64.u32 dbase, dst;',
                'or.b64 dbase, dbase, 0x4000004000010000;']
        p += head + ['cp.async.wait_group 0;'] + (slot + (['ld.shared.v4.u32 {sf0,sf1,sf2,sf3}, [dst];'] if ch == 8 else
                                                          ldhalf()) if S else [])
        p += ['bar.sync 0;', 'fence.proxy.async.shared::cta;'] + bcopies()
        for c in range(ch):
            p += scale_dec(c) + (snext() if S and c == 0 else []) + wnext(c) + ['wgmma.fence.sync.aligned;'] + mmas(c)
        p += ['wgmma.wait_group.sync.aligned 0;'] + (['add.u64 sp_, sp_, 512;'] if S and ch == 8 else [])
        p += [f'add.u64 wp_, wp_, {ch * 512};', f'add.u64 bp_, bp_, {ch * 128};', 'add.u32 grp, grp, 1;',
              *([f'add.u64 bp1_, bp1_, {ch * 128};'] if nt >= 5 else []), '@more bra RS_GROUP;',
              f'setp.ne.u64 claim, {inp["qc"]}, 0;', f'setp.eq.and.u32 claim, {inp["tid"]}, 0, claim;',
              f'@claim st.shared.u32 [{inp["qs"]}], got;', '}']
        body = '\n'.join('      "' + line + '\\n"' for line in p)
        outputs = ', '.join(f'"+&f"(acc[{i}])' for i in range(nr))
        inputs = '"l"(wp), "l"(sp), "l"(bs), "r"((u32)bl), "r"(bd), "r"(sm), "l"(qc), "r"(qs), "r"((u32)threadIdx.x)'
        if nt >= 5:
            inputs += ', "l"(bs1), "r"((u32)bl1), "r"(bd1)'
        extra_args = ', const char* bs1, bool bl1, u32 bd1' if nt >= 5 else ''
        for mode, policy in ((1, 'ca'), (2, 'cg')):
            result.append(f'\n__device__ __forceinline__ void rs_loop_{mode}_{nt}(float* acc,\n    const uint4* wp, const uint4* sp, const char* bs, bool bl, u32 bd,\n    u32 sm, int* qc, u32 qs{extra_args}) {{\n  asm volatile(\n{body.replace("%CP%", policy)}\n    : {outputs}\n    : {inputs}\n    : "memory");\n}}\n')
    result.append(_src_rs_loop)
    return '\n'.join(result)

def _o95_ig_o_base(x, st):
  T = x.shape[0]
  dev = x.device
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  fn = _ig_o_module(didx).get('ig_o_pdl')
  pk = st['mmw_o']
  out = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
  _launch(fn, 512, 128, 2048, torch.cuda.current_stream(dev).cuda_stream, (pk['wc'].data_ptr(), pk['wr'].data_ptr(), pk['fm'].data_ptr(), x.data_ptr(), out.data_ptr(), np.int32(T), np.int32(8192), np.float32(pk['oscale'])), pdl=True)
  return out

def _ig_o(x, st):
  d = st.get('_o95', {}).get(x.shape[0]) if isinstance(st, dict) else None
  if d is not None:
    y = _o95_run(x, d)
    if y is not None:
      return y
  return _o95_ig_o_base(x, st)

def _ig_o_module(didx):
  if didx not in _IG_O_MODS:
    _IG_O_MODS[didx] = _RowkMod(_IG_O_SRC, didx)
  return _IG_O_MODS[didx]

def _k3q_capinfo(sp):
  try:
    r = (getattr(cu, 'cuStreamGetCaptureInfo_v3', None) or cu.cuStreamGetCaptureInfo)(cu.CUstream(sp))
  except Exception:
    return None
  if len(r) != 7 or r[0] != _K3Q_OK or r[1] != cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
    return None
  deps = list(r[4] or ())[:int(r[6])]
  return (int(r[2]), deps) if len(deps) == int(r[6]) else None

def _k3q_check(sp, pool_i):
  try:
    node = _k3q_capinfo(sp)[1][0]
    f = getattr(cu, 'cuGraphNodeGetDependencies_v2', None) or cu.cuGraphNodeGetDependencies
    n = int(f(node, 0)[-1])
    r = f(node, n)
    got = sorted(((int(d) == pool_i, int(e.type), int(e.from_port)) for d, e in zip(list(r[1])[:n], list(r[2])[:n])))
    good = r[0] == _K3Q_OK and sum((g_[0] for g_ in got)) == 1 and all((g_[1:] == (g_[0], g_[0]) for g_ in got))
    _K3Q_STATS['verified' if good else 'unexpected'] += 1
    _K3Q_STATS['last'] = got
  except Exception as e:
    _K3Q_STATS['checkerr'] = repr(e)[:160]

def _k3q_edges(sp):
  rec = _K3Q_POOL.pop(sp, None)
  info = _k3q_capinfo(sp) if torch.cuda.is_current_stream_capturing() else 0
  why = 'eager' if info == 0 else 'noapi' if info is None else 'nopool' if rec is None or rec[0] != info[0] else 'nomatch' if [int(d) for d in info[1]].count(rec[1]) != 1 else None
  if why is None:
    D = cu.CUgraphDependencyType
    eds = []
    for d in info[1]:
      e = cu.CUgraphEdgeData()
      prog = int(d) == rec[1]
      e.type = int(D.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC if prog else D.CU_GRAPH_DEPENDENCY_TYPE_DEFAULT)
      e.from_port = int(getattr(cu, 'CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC', 1)) if prog else 0
      e.to_port = 0
      eds.append(e)
    try:
      err, = (getattr(cu, 'cuStreamUpdateCaptureDependencies_v2', None) or cu.cuStreamUpdateCaptureDependencies)(cu.CUstream(sp), info[1], eds, len(eds), int(cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES))
    except Exception:
      err = None
    why = 'edges' if err == _K3Q_OK else 'setfail'
  _K3Q_STATS[why] += 1
  return rec[1] if why == 'edges' else None

def _k3q_name(C, NT):
  return 'rowk_k3q_c%d_t%d' % (C, NT)

def _k3q_on(T, didx):
  if _K3Q_OFF or not _lpp_on('k3pdl') or (not 8 <= T <= 64) or (not _lpp_on('k3pdl_t%d' % T)):
    return False
  if didx not in _K3Q_PDL:
    _K3Q_PDL[didx] = bool(_mx_pdl_capable(didx))
  return _K3Q_PDL[didx] and _rowk_pick(ROWK_K3_CFG, T) in _K3Q_CFGS

def _l8ws_prepare_pack(st):
  compressed = []
  bases = []
  for prefix, ntiles in [('w13', 512), ('w2', 256)]:
    raw = st[prefix + '_s'].view(torch.uint8)
    lo = int(raw.min().item())
    hi = int(raw.max().item())
    if hi - lo > 63:
      st['_l8ws_on'] = False
      return st
    e = raw.shape[0]
    delta = raw.reshape(e, ntiles, 8, 32, 16).to(torch.int32) - lo
    words = torch.zeros((*delta.shape[:-1], 3), dtype=torch.int32, device=raw.device)
    for j in range(16):
      bit = j * 6
      word = bit // 32
      shift = bit % 32
      words[..., word] |= delta[..., j] << shift
      if shift > 26:
        words[..., word + 1] |= delta[..., j] >> 32 - shift
    compressed.append(words.transpose(-1, -2).contiguous().view(torch.uint8))
    bases.append(lo)
  st['_l8ws_bases'] = tuple(bases)
  st['_l8ws_on'] = True
  for k, prefix, ntiles in [(1, 'w13', 512), (2, 'w2', 256)]:
    w = st[prefix + '_w'].view(torch.uint8)
    s = compressed[k - 1]
    e = w.shape[0]
    ww = w.reshape(e, ntiles // 4, 4, 8, 4096).permute(0, 1, 3, 2, 4).reshape(e, ntiles // 4, 8, 16384)
    ss = s.reshape(e, ntiles // 4, 4, 8, 384).permute(0, 1, 3, 2, 4).reshape(e, ntiles // 4, 8, 1536)
    st['_l8ws_ws' + str(k)] = torch.cat((ww, ss), dim=-1).contiguous()
  return st

def _l8ws_rs_asm():
  result = []
  for nt in (2, 3, 4):
    nr = 4 * nt
    inp = {name: f'%{nr + i}' for i, name in enumerate(('wp', 'sp', 'bs', 'bl', 'bd', 'sm', 'qc', 'qs', 'tid'))}
    p = ['{', '.reg .pred accumulate, copy, more, claim;', '.reg .b32 wr<32>, aa<16>, bb<16>, sf<4>;', '.reg .b32 sgp, rr0, rr1, rr2, rr3, tmp;', '.reg .b32 grp, cur, dst, off, got;', '.reg .b64 wp_, sp_, bp_, ptr_, desc;', 'setp.ne.u32 accumulate, 1, 0;', f"mov.u64 wp_, {inp['wp']};", f"mov.u64 sp_, {inp['sp']};", f"mov.u64 bp_, {inp['bs']};", 'mov.u32 grp, 0;', 'mov.u32 got, 0;', f"setp.ne.u32 copy, {inp['bl']}, 0;"]
    for h in range(8):
      p += [f"add.u32 dst, {inp['sm']}, {h * nt * 1024};", f"add.u32 dst, dst, {inp['bd']};", f'add.u64 ptr_, bp_, {h * 128};', '@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;']
    p += ['cp.async.commit_group;']
    for c in range(8):
      regs = ','.join((f'wr{4 * c + i}' for i in range(4)))
      p += [f'add.u64 ptr_, wp_, {c * 512};', f'ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];']
    p += ['RS_GROUP:', 'setp.lt.u32 more, grp, 7;', 'setp.eq.u32 claim, grp, 7;', f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;", f"setp.ne.and.u64 claim, {inp['qc']}, 0, claim;", f"@claim atom.global.add.u32 got, [{inp['qc']}], 1;", 'and.b32 off, grp, 1;', f'mul.lo.u32 off, off, {8 * nt * 1024};', f"add.u32 cur, {inp['sm']}, off;", 'cp.async.wait_group 0;', 'bar.sync 0;', 'fence.proxy.async.shared::cta;', 'xor.b32 off, grp, 1;', 'and.b32 off, off, 1;', f'mul.lo.u32 off, off, {8 * nt * 1024};', f"add.u32 off, {inp['sm']}, off;", f"add.u32 off, off, {inp['bd']};", 'and.pred copy, copy, more;']
    for h in range(8):
      p += [f'add.u32 dst, off, {h * nt * 1024};', f'add.u64 ptr_, bp_, {1024 + h * 128};', '@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;']
    p += ['cp.async.commit_group;']
    for c in range(8):
      bank = 'aa' if c % 2 == 0 else 'bb'
      if c % 2 == 0:
        p += [f'add.u64 ptr_, sp_, {c // 2 * 128};', 'ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [ptr_];']
      for s in range(4):
        q = 2 * (c % 2) + s // 2
        sel = '0x4140' if s % 2 == 0 else '0x4342'
        w = f'wr{4 * c + s}'
        p += [f'prmt.b32 sgp, sf{q}, 0, {sel};', 'mad.lo.u32 sgp, sgp, 16, 0x76007600;', f'and.b32 rr0, {w}, 0x81c081c0;', f'shf.l.wrap.b32 rr1, {w}, {w}, 10;', 'shl.b32 rr2, rr1, 3;', 'and.b32 rr1, rr1, 0x81c081c0;', 'mov.b32 rr2, rr2;', 'and.b32 rr2, rr2, 0x81c081c0;', f'and.b32 rr3, {w}, 0x001b001b;', 'mul.lo.u32 rr3, rr3, 0x4108;', 'and.b32 rr3, rr3, 0x81c081c0;', '{ .reg .b16 lo, hi; .reg .b32 sl, sh;', 'mov.b32 {lo,hi}, sgp;', 'mov.b32 sl, {lo,lo};', 'mov.b32 sh, {hi,hi};', f'mul.rn.bf16x2 {bank}{4 * s}, rr0, sl;', f'mul.rn.bf16x2 {bank}{4 * s + 1}, rr1, sh;', f'mul.rn.bf16x2 {bank}{4 * s + 2}, rr2, sl;', f'mul.rn.bf16x2 {bank}{4 * s + 3}, rr3, sh;', '}']
      regs = ','.join((f'wr{4 * c + i}' for i in range(4)))
      p += [f'add.u64 ptr_, wp_, {(8 + c) * 512};', f'@more ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];', 'wgmma.fence.sync.aligned;']
      for s in range(4):
        p += [f'add.u32 dst, cur, {c * nt * 1024 + s * 32};', 'shr.u32 dst, dst, 4;', 'cvt.u64.u32 desc, dst;', 'or.b64 desc, desc, 0x4000004000010000;']
        outs = ','.join((f'%{i}' for i in range(nr)))
        ars = ','.join((f'{bank}{4 * s + i}' for i in range(4)))
        p += [f'wgmma.mma_async.sync.aligned.m64n{8 * nt}k16.f32.bf16.bf16 {{{outs}}}, {{{ars}}}, desc, accumulate, 1, 1, 0;']
      p += ['wgmma.commit_group.sync.aligned;', 'wgmma.wait_group.sync.aligned 1;']
    p += ['wgmma.wait_group.sync.aligned 0;', 'add.u64 wp_, wp_, 4096;', 'add.u64 sp_, sp_, 512;', 'add.u64 bp_, bp_, 1024;', 'add.u32 grp, grp, 1;', '@more bra RS_GROUP;', f"setp.ne.u64 claim, {inp['qc']}, 0;", f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;", f"@claim st.shared.u32 [{inp['qs']}], got;", '}']
    body = '\n'.join(('      "' + line + '\\n"' for line in p))
    outputs = ', '.join((f'"+&f"(acc[{i}])' for i in range(nr)))
    inputs = '"l"(wp), "l"(sp), "l"(bs), "r"((u32)bl), "r"(bd), "r"(sm), "l"(qc), "r"(qs), "r"((u32)threadIdx.x)'
    for mode, policy in ((1, 'ca'), (2, 'cg')):
      result.append(f"""\n__device__ __forceinline__ void rs_loop_{mode}_{nt}(float* acc,\n    const uint4* wp, const uint4* sp, const char* bs, bool bl, u32 bd,\n    u32 sm, int* qc, u32 qs) {{\n  asm volatile(\n{body.replace('%CP%', policy)}\n    : {outputs}\n    : {inputs}\n    : "memory");\n}}\n""")
  result.append('''
template <int MODE, int NT>
__device__ __forceinline__ void rs_loop(float* acc, const uint4* wp, const uint4* sp,
    const char* bs, bool bl, u32 bd, u32 sm, int* qc, u32 qs) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  if constexpr (MODE == 1) {
    if constexpr (NT == 2) rs_loop_1_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_1_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else rs_loop_1_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
  } else {
    if constexpr (NT == 2) rs_loop_2_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_2_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else rs_loop_2_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
  }
}
''')
  return '\n'.join(result)

def _launch(fn, grid, block, smem, stream_ptr, args, check=True, pdl=False):
  cfg = cu.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
  cfg.sharedMemBytes = smem
  cfg.hStream = cu.CUstream(stream_ptr)
  if pdl:
    attr = cu.CUlaunchAttribute()
    attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value.programmaticStreamSerializationAllowed = 1
    cfg.attrs = [attr]
    cfg.numAttrs = 1
  vals, types = ([], [])
  for a in args:
    if isinstance(a, np.float32):
      vals.append(float(a))
      types.append(ctypes.c_float)
    elif isinstance(a, np.uint64):
      vals.append(int(a))
      types.append(ctypes.c_uint64)
    elif isinstance(a, np.integer):
      vals.append(int(a))
      types.append(ctypes.c_int)
    else:
      vals.append(int(a))
      types.append(ctypes.c_void_p)
  err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), (tuple(vals), tuple(types)), 0)
  if err != cu.CUresult.CUDA_SUCCESS:
    if check:
      raise RuntimeError(f'cuLaunchKernelEx failed: {err}')
    return False
  return True

def _lpp_on(name):
  return _LPP_ON.get(name, True)

def _lpp_patch(src, pat, new, tag):
  n = src.count(pat)
  assert n == 1, 'LPP %s: pattern count %d' % (tag, n)
  return src.replace(pat, new, 1)

def _lt8_cgrid(src):
  return 8 if '// LT8 wcmb: grid M x 8' in src else 1

def _lt8_patch(src, tpre=None, acq=None, wcmb=None):
  tpre = _LT8_TPRE if tpre is None else tpre
  acq = _LT8_ACQ if acq is None else acq
  wcmb = _LT8_WCMB if wcmb is None else wcmb
  s = src
  if wcmb:
    k = s.index('extern "C" __global__ void __launch_bounds__(256)\ncombine_kernel(const u16* __restrict__ y, float* __restrict__ ss, int* __restrict__ meta,\n')
    assert s[k:].rstrip().endswith('dst[0] = o[0]; dst[1] = o[1];\n}'), 'LT8 wcmb: combine_kernel is not the last function'
    assert s.count('combine_kernel(') == 1
    s = s[:k] + _LT8_WCMB_SRC
  if tpre:
    s = _lt8_rep(s, '    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri) {\n  constexpr int NTILES = MODE == 1 ? 512 : 256;\n', '    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri, int lt8pre_) {\n  constexpr int NTILES = MODE == 1 ? 512 : 256;\n')
    s = _lt8_rep(s, '  if(KS==1)c2_tma_begin<MODE>(smem_all,wpo);\n', '  if(KS==1&&!lt8pre_)c2_tma_begin<MODE>(smem_all,wpo);\n')
    s = _lt8_rep(s, '  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x\n', "  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x\n  int lt8pre = 0;                  // LT8 tpre: the first item's weight ring is already started\n")
    s = _lt8_rep(s, '#if NTMAX_ == 1\n    const char* packet=(const char*)(p1?tmw1:tmw2)+(tile>>2)*8*17920;\n    for(int group=0;group<PF_GROUPS&&group<8;++group) {\n      const uint4* wb=(const uint4*)(packet+group*17920+(tile&3)*4096);\n      const uint4* sb=(const uint4*)(packet+group*17920+16384+(tile&3)*384);\n#pragma unroll\n      for(int k=0;k<4;++k)pdl_prefetch(wb+k*64+lane*2);\n      if(lane<12)pdl_prefetch(sb+lane*2);\n    }\n#else\n', ('''#if NTMAX_ == 1
    if (KS == 1) {   // LT8 tpre: weights (prepare() constants) into the item\'s TMA ring before the wait
      if (p1) c2_tma_begin<1>(smem_all, W1o + tile * (64 * 32) + lane);
      else c2_tma_begin<2>(smem_all, W2o + tile * (64 * 32) + lane);
      lt8pre = 1;
    } else {
''' + _dd_blk013 + '''    }
#else
'''))
    s = _lt8_rep(s, '                     smem_all, tid, lane, warp, counter, s_next + par, tri);\n    else\n', '                     smem_all, tid, lane, warp, counter, s_next + par, tri, lt8pre);\n    else\n')
    s = _lt8_rep(s, '                 smem_all, tid, lane, warp, counter, s_next + par, tri);\n    __syncthreads();\n', '                 smem_all, tid, lane, warp, counter, s_next + par, tri, lt8pre);\n    lt8pre = 0;\n    __syncthreads();\n')
  if acq:
    s = _lt8_rep(s, '__device__ __forceinline__ void pdl_wait() {', _LT8_ACQ_HELP + '__device__ __forceinline__ void pdl_wait() {')
    s = _lt8_rep(s, '  const int lane = tid & 31, warp = tid >> 5;\n  // SW128 pattern base offset zero requires actual 1024-byte alignment.\n', '  const int lane = tid & 31, warp = tid >> 5;\n  float lt8g1 = 0.f, lt8g2 = 0.f;   // LT8 acq: prepare() constants before the acquire\n  if (warp == 0 && lane < local_count) { lt8g1 = __ldg(gs1 + lane); lt8g2 = __ldg(gs2 + lane); }\n  // SW128 pattern base offset zero requires actual 1024-byte alignment.\n')
    s = _lt8_rep(s, '  f8_route_acquire(f8flag, 0);  // explicit route-CTA release protects ids\n', '  lt8_acquire_poll(f8flag);  // LT8 acq (f8_route_acquire split): explicit route-CTA release protects ids\n')
    s = _lt8_rep(s, '    if (lane < local_count) { g1 = __ldg(gs1 + local_start + lane); g2 = __ldg(gs2 + local_start + lane); }\n', '    if (lane < local_count) { g1 = lt8g1; g2 = lt8g2; }   // LT8 acq: loaded before the acquire\n')
  return s

def _lt8_rep(src, old, new, n=1):
  c = src.count(old)
  if c != n:
    raise RuntimeError('LT8 anchor x%d (want %d): %r' % (c, n, old[:90]))
  return src.replace(old, new)

def _lt8n_module(st, didx):
  bases = tuple(st['_l8ws_bases'])
  prefix = '#define NTMAX_ 1\n#define MINB_ 4\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS 1\n#define C2_WS_BASE1 %d\n#define C2_WS_BASE2 %d\n' % bases
  src = _lt8n_patch(_lt8_patch(_lt8_nr8_base(_MX_SMS[didx] * 4 + 8)))
  m = _L8WSMod(prefix + src, didx)
  m._lt8_cg = _lt8_cgrid(src)
  assert m.occ >= 4, ('LT8N l8ws occupancy', m.occ)
  return m

def _lt8n_patch(src):
  return _lt8_rep(src, _LT8N_LOOP, _LT8N_LOOP + '''#if NTMAX_ == 1
    if (item < total) {   // LT8N nxt: start the claimed next item\'s weight TMA ring now (after the release)
      const bool lt8n1 = item < total1;
      if ((lt8n1 ? KS1 : KS2) == 1) {
        const int lt8nt = lt8n1 ? 512 : 256, lt8ni = lt8n1 ? item : item - total1;
        const int lt8nipe = lt8nt / C2_NWARPS;   // TPI = C2_NWARPS / KS with KS = 1
        const int lt8nps = lt8ni / lt8nipe, lt8ngi = lt8ni % lt8nipe;
        int lo = 0, hi = n_act - 1;
        while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= lt8nps) lo = mid; else hi = mid - 1; }
        const unsigned long long lt8ntile = (unsigned long long)(local_start + s_info[lo].e) * lt8nt + lt8ngi * C2_NWARPS;
        if (lt8n1) c2_tma_begin<1>(smem_all, W1o + lt8ntile * (64 * 32) + lane);
        else c2_tma_begin<2>(smem_all, W2o + lt8ntile * (64 * 32) + lane);
        lt8pre = 1;
      }
    }
#endif
''')

class _m7_Fn:

  def __init__(self, ptr):
    self.ptr = ptr

def _m7_compile_cubin_nvrtc(src):
  err, prog = _m7_nvrtc.nvrtcCreateProgram(src.encode(), b'k.cu', 0, [], [])
  opts = [b'--std=c++17', b'-arch=sm_90a']
  err, = _m7_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
  if err != _m7_nvrtc.nvrtcResult.NVRTC_SUCCESS:
    _, n = _m7_nvrtc.nvrtcGetProgramLogSize(prog)
    log = b' ' * n
    _m7_nvrtc.nvrtcGetProgramLog(prog, log)
    raise RuntimeError(log.decode())
  _, n = _m7_nvrtc.nvrtcGetCUBINSize(prog)
  cubin = b' ' * n
  _m7_nvrtc.nvrtcGetCUBIN(prog, cubin)
  return cubin

def _sbkv_inv_freq_base(theta, device):
  key = (theta, str(device))
  if key not in _m7_INV:
    _m7_INV[key] = 1.0 / theta ** (torch.arange(0, _m7_D, 2, device=device).float() / _m7_D)
  return _m7_INV[key]

def _m7_inv_freq(theta, device):
  fresh = (theta, str(device)) not in _m7_INV
  inv = _sbkv_inv_freq_base(theta, device)
  if fresh:
    torch.ones(1, device=inv.device)
  return inv

def _mm_frag(w):
  N, K = w.shape
  v = w.contiguous().view(N // 16, 2, 8, K // 64, 4, 4, 2, 2)
  return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()

def _mm_pack_comp(w):
  N, K = w.shape
  S, NC = (N // 16, K // 64)
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  e8 = bits >> 7 & 255
  h = torch.bincount(e8.flatten(), minlength=256).double()
  h[0] = 0
  h[255] = 0
  cs = torch.cat([torch.zeros(1, device=h.device, dtype=h.dtype), h.cumsum(0)])
  e0 = max(range(1, 240), key=lambda s_: float(cs[s_ + 16] - cs[s_]))
  bad = (e8 < e0) | (e8 > e0 + 15) | (e8 == 0) | (e8 == 255)
  flagged = bad.view(S, 16, NC, 64).any(-1).any(1)
  b = bits.view(S, 2, 8, NC, 4, 4, 2, 2)
  sgn, ee, man = (b >> 15 & 1, b >> 7 & 255, b & 127)
  code = (ee - e0).clamp(0, 15)
  nat = sgn << 15 | code << 7 | man

  def whole(rh, hk):
    return nat[:, rh, :, :, :, :, hk, 0] | nat[:, rh, :, :, :, :, hk, 1] << 16
  c3, m3, s3 = (code[:, 1, :, :, :, :, 1, :], man[:, 1, :, :, :, :, 1, :], sgn[:, 1, :, :, :, :, 1, :])
  hole_a = c3[..., 0] << 11 | c3[..., 1] << 27
  hole_b = (m3[..., 0] >> 3 & 15) << 11 | (m3[..., 1] >> 3 & 15) << 27
  hole_c = (s3[..., 0] << 3 | m3[..., 0] & 7) << 11 | (s3[..., 1] << 3 | m3[..., 1] & 7) << 27
  words = torch.stack([whole(0, 0) | hole_a, whole(1, 0) | hole_b, whole(0, 1) | hole_c], dim=0)
  wc = words.permute(1, 3, 0, 2, 4, 5).contiguous().to(torch.int32)
  nflag = int(flagged.sum())
  wr = _mm_frag(w)[flagged].contiguous().view(torch.int32) if nflag else torch.zeros(16, dtype=torch.int32, device=w.device)
  NWORD = (NC + 31) // 32
  fl = torch.nn.functional.pad(flagged.to(torch.int64), (0, NWORD * 32 - NC)).view(S, NWORD, 32)
  maskw = (fl << torch.arange(32, device=w.device, dtype=torch.int64)).sum(-1)
  per_word = fl.sum(-1).view(-1)
  base = (per_word.cumsum(0) - per_word).view(S, NWORD)
  fm = torch.stack([maskw, base], dim=-1)
  fm = torch.where(fm >= 2 ** 31, fm - 2 ** 32, fm).to(torch.int32).contiguous()
  return {'wc': wc, 'wr': wr, 'fm': fm, 'oscale': float(2.0 ** (e0 - 112))}

def _ntlhyb_moe_base(x, tw, meta, ss, st):
  M = x.shape[0]
  if not (_gp2_on(M) and st.get('_gp2_fc', False) and st.get('_gp2_p2', False)):
    return _gp2p2_gemms_base(x, tw, meta, ss, st)
  sub = st['_gp2']
  ids, ls, routed_M = sub['cur']
  sub['cur'] = None
  assert routed_M == M
  dev = x.device
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  mod = _gp2_module_p2(didx)
  P = M * 8
  inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
  xp = torch.empty_like(x)
  y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
  out = torch.empty_like(x)
  sp = torch.cuda.current_stream(dev).cuda_stream
  i32 = np.int32
  grid = _MX_SMS[didx] * 2
  qoff = grid if mod.occ * _MX_SMS[didx] >= grid else 0
  _mx_launch(mod.get_function('route_kernel'), min(64, _MX_SMS[didx]), 1024, 4 * P, sp, (ids.data_ptr(), i32(M), ls.data_ptr(), i32(32), meta.data_ptr(), ss.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), x.data_ptr(), xp.data_ptr()))
  _mx_launch(mod.get_function('fused_kernel'), grid, 256, _MX_SMEM_CTA, sp, (sub['w13_w'].data_ptr(), sub['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(), sub['w2_w'].data_ptr(), sub['w2_s'].data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr(), ls.data_ptr(), i32(M), ids.data_ptr(), i32(32), sub['w13_w'].data_ptr(), sub['w13_s'].data_ptr(), sub['w2_w'].data_ptr(), sub['w2_s'].data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), i32(qoff), xp.data_ptr()), pdl=st['_mx']['pdl'])
  _mx_launch(mod.get_function('combine_kernel'), M, 256, 0, sp, (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M)), pdl=st['_mx']['pdl'])
  return out

def _moe_gemms(x, tw, meta, ss, st):
  if st.get('_ntlhyb_on', {}).get(x.shape[0], False):
    return _ntlhyb_gemms(x, tw, meta, ss, st)
  return _ntlhyb_moe_base(x, tw, meta, ss, st)

def _mx_launch(fn, grid, block, smem, stream_ptr, args, pdl=False):
  if _C3_GP2_ACTIVE and int(fn.ptr) in _C3_GP2_PTRS:
    grid *= 2
  return _c3_gp2_launch_base(fn, grid, block, smem, stream_ptr, args, pdl=pdl)

def _c3_gp2_launch_base(fn, grid, block, smem, stream_ptr, args, pdl=False):
  vals, types = ([], [])
  for a in args:
    if isinstance(a, np.integer):
      vals.append(int(a))
      types.append(ctypes.c_int)
    else:
      vals.append(int(a))
      types.append(ctypes.c_void_p)
  if pdl:
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
    cfg.sharedMemBytes = smem
    cfg.hStream = cu.CUstream(stream_ptr)
    attr = cu.CUlaunchAttribute()
    attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value.programmaticStreamSerializationAllowed = 1
    cfg.attrs = [attr]
    cfg.numAttrs = 1
    err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), (tuple(vals), tuple(types)), 0)
  else:
    err, = cu.cuLaunchKernel(cu.CUfunction(fn.ptr), grid, 1, 1, block, 1, 1, smem, cu.CUstream(stream_ptr), (tuple(vals), tuple(types)), 0)
  if err != cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(f'CUDA kernel launch failed: {err}')

def _mx_ntmax_for(M):
  return 1 if M <= 8 else 2 if M <= 32 else 4

def _mx_on(M):
  return any((lo <= M <= hi for lo, hi in _MX_RANGES))

def _mx_pdl_capable(didx):
  major, _ = torch.cuda.get_device_capability(didx)
  required = ('CUlaunchConfig', 'CUlaunchAttribute', 'CUlaunchAttributeID', 'cuLaunchKernelEx')
  if major < 9 or not all((hasattr(cu, name) for name in required)):
    return False
  if not hasattr(cu.CUlaunchAttributeID, 'CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION'):
    return False
  err, version = cu.cuDriverGetVersion()
  if err != cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(f'cuDriverGetVersion failed: {err}')
  return version >= 12030

def _mx_repack(w, sf, kind, lut, canonical=False):
  E, R, K2 = w.shape
  K = K2 * 2
  dev = w.device
  codes = _mx_unpack_codes(w).view(E, R, K // 16, 16)
  mag = sf & 127
  neg = sf >> 7 != 0
  codes = torch.where((mag == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
  codes = codes ^ neg.unsqueeze(-1).to(torch.uint8) * 8
  codes = codes.view(E, R, K)
  smap = lut[mag.long()]
  if kind == 'w13':
    T = R // 16
    tau = torch.arange(T, device=dev)[:, None] * 8 + torch.arange(8, device=dev)[None, :]
    rowA = tau
    rowB = tau + R // 2
  else:
    T = R // 16
    tau = torch.arange(T, device=dev)[:, None] * 16 + torch.arange(8, device=dev)[None, :]
    rowA = tau
    rowB = tau + 8
  if canonical:
    CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 2, 4, 2).permute(0, 1, 2, 3, 6, 4, 5, 7)
    CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 2, 4, 2).permute(0, 1, 2, 3, 6, 4, 5, 7)
  else:
    CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
    CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
  word = torch.zeros((E, T, 8, 64, 4, 4), dtype=torch.int32, device=dev)
  for p in range(4):
    src = CA if p % 2 == 0 else CB
    hi = p // 2
    for h in range(2):
      c = src[..., hi, h].to(torch.int32)
      for b, pos in zip((3, 2, 1, 0), _MX_POS[p][h]):
        word |= (c >> b & 1) << pos
  out_w = word.permute(0, 1, 3, 2, 4, 5).contiguous()
  SA = smap[:, rowA.reshape(-1)].view(E, T, 8, 64, 4)
  SBb = smap[:, rowB.reshape(-1)].view(E, T, 8, 64, 4)
  if canonical:
    sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 32, 2, 4, 2)
    out_s = sc.permute(0, 1, 3, 2, 4, 5, 6).contiguous()
    return (out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 32, 8, 16))
  sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 8, 8, 4, 2)
  out_s = sc.permute(0, 1, 3, 2, 5, 4, 6).contiguous()
  return (out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 8, 32, 16))


def _mx_scale_lut(device):
  lut = np.zeros(128, dtype=np.uint8)
  for b in range(128):
    if b >= 8:
      lut[b] = b + 16
    elif b == 0:
      lut[b] = 0
    else:
      v = float(b) * 2.0 ** 109
      f = struct.unpack('<I', struct.pack('<f', v))[0] >> 16
      d = f - 30208
      assert d >= 0 and d % 16 == 0 and (d // 16 < 256), (b, f)
      lut[b] = d // 16
  return torch.from_numpy(lut).to(device)

def _mx_unpack_codes(w):
  lo = w & 15
  hi = w >> 4
  return torch.stack((lo, hi), dim=-1).flatten(-2)

@_nbd_triton.jit
def _nbd_pad(X, Y, M: _nbd_tl.constexpr, K: _nbd_tl.constexpr, P: _nbd_tl.constexpr, B: _nbd_tl.constexpr):
  i = _nbd_tl.program_id(0) * B + _nbd_tl.arange(0, B)
  v = _nbd_tl.load(X + i, (i < M * K) & (i < P * K), other=0)
  _nbd_tl.store(Y + i, v, i < P * K)

def _nr8_kernel_fn(data, st):
  cfg = data['config']
  T = cfg['tokens']
  f8 = st.get('_f8')
  if T != 8 or not st.get('_nr8_on') or (not st.get('_fold8_on')) or (f8 is None):
    return _nr8_kernel_base(data, st)
  dev = data['stream'].device
  sliced = True
  qkv = _dense('qkv_gate', data['attn_input'], st)
  o_in = attention(data, qkv)
  a = _ig_o(o_in.reshape(T, 1024), st)
  s1, h, h32 = boundary_attn(a, data['stream'], st['alpha1'], st['beta1'], st['w_pre_ffn'], sliced)
  ids, tw, meta, ss = _f8_alloc(dev, T)
  nr = st['_nr8']
  wrap = nr['wrap']
  n0 = wrap.fired
  k3f = bool(f8.get('k3f'))
  wrap.cur = _f8_args(f8, st, h32, ids, tw, meta, ss, data['local_start'], f8['rflag'].data_ptr() if k3f else 0)
  k3_prev = _LPP_ON.get('k3pdl_t8', None)
  if k3f:
    _LPP_ON['k3pdl_t8'] = True
  pool_ext = st['_pp_pooler']['p8']['ext']
  st['_pp_pooler']['p8']['ext'] = wrap
  try:
    p = _dense('pooler', h, st)
  finally:
    wrap.cur = None
    st['_pp_pooler']['p8']['ext'] = pool_ext
  if wrap.fired != n0 + 1:
    _K3Q_POOL.pop(torch.cuda.current_stream(dev).cuda_stream, None)
    if k3f:
      _f8_k3(k3_prev)
    return _stock_kernel(data, st)
  else:
    st['_mx']['cur'] = (ids, data['local_start'], T)
  if k3f:
    try:
      x = pre_expert_norm(p, st['w_pre_expert'])
    finally:
      _f8_k3(k3_prev)
    moe = _nr8_l8ws_gemms(x, tw, meta, ss, st, ids, data['local_start'], nr['mod'], f8['rflag'])
  else:
    return _stock_kernel(data, st)
  f = _dense('unpooler', moe, st)
  s2, out = boundary_ffn(f, s1, st['alpha2'], st['beta2'], st['w_post_ffn'], st['w_next'], 1024)
  return (out, s2, ids)

def _nr8_l8ws_gemms(x, tw, meta, ss, st, ids, ls, mod, flag):
  cg = getattr(mod, '_lt8_cg', 1)
  if cg == 1:
    return _lt8_gemms_base(x, tw, meta, ss, st, ids, ls, mod, flag)
  M = x.shape[0]
  dev = x.device
  P = M * 8
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  mx = st['_mx']
  mx['cur'] = None
  nt = _mx_ntmax_for(M)
  inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
  y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
  out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
  x = x.contiguous()
  tw = tw.contiguous()
  sp = torch.cuda.current_stream(dev).cuda_stream
  i32 = np.int32
  grid = _MX_SMS[didx] * 4
  qoff = max(grid - _MX_FC_QTAIL[nt], 0) if _MX_FC_ON[nt] and mod.occ * _MX_SMS[didx] >= grid else 0
  with torch.cuda.device(dev):
    _mx_launch(mod.get_function('fused_kernel'), grid, 128, _L8WS_SMEM, sp, (mx['w13_w'].data_ptr(), mx['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(), mx['w2_w'].data_ptr(), mx['w2_s'].data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr(), ls.data_ptr(), i32(M), ids.data_ptr(), i32(32), st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), i32(qoff), st['_l8ws_ws1'].data_ptr(), st['_l8ws_ws1'].data_ptr(), st['_l8ws_ws2'].data_ptr(), st['_l8ws_ws2'].data_ptr(), flag.data_ptr()), pdl=mx['pdl'])
    _mx_launch(mod.get_function('combine_kernel'), M * cg, 256, 0, sp, (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M), flag.data_ptr(), ids.data_ptr(), ls.data_ptr()), pdl=mx['pdl'])
  return out

def _lt8_gemms_base(x, tw, meta, ss, st, ids, ls, mod, flag):
  M = x.shape[0]
  dev = x.device
  P = M * 8
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  mx = st['_mx']
  mx['cur'] = None
  nt = _mx_ntmax_for(M)
  inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
  y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
  out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
  x = x.contiguous()
  tw = tw.contiguous()
  sp = torch.cuda.current_stream(dev).cuda_stream
  i32 = np.int32
  grid = _MX_SMS[didx] * 4
  qoff = max(grid - _MX_FC_QTAIL[nt], 0) if _MX_FC_ON[nt] and mod.occ * _MX_SMS[didx] >= grid else 0
  with torch.cuda.device(dev):
    _mx_launch(mod.get_function('fused_kernel'), grid, 128, _L8WS_SMEM, sp, (mx['w13_w'].data_ptr(), mx['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(), mx['w2_w'].data_ptr(), mx['w2_s'].data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr(), ls.data_ptr(), i32(M), ids.data_ptr(), i32(32), st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), i32(qoff), st['_l8ws_ws1'].data_ptr(), st['_l8ws_ws1'].data_ptr(), st['_l8ws_ws2'].data_ptr(), st['_l8ws_ws2'].data_ptr(), flag.data_ptr()), pdl=mx['pdl'])
    _mx_launch(mod.get_function('combine_kernel'), M, 256, 0, sp, (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M), flag.data_ptr(), ids.data_ptr(), ls.data_ptr()), pdl=mx['pdl'])
  return out

def _nr8z_moe_base(ncons):
  src = _f8_moe_src(ncons)
  src = _nr8_rep(src, _NR8_DECL_ANCHOR, _NR8_DECL)
  a = src.index(_NR8_A_BEGIN)
  b = src.index(_NR8_A_END, a) + len(_NR8_A_END)
  assert 'f8_route_acquire(f8flag, 0)' in src[a:b]
  src = src[:a] + _NR8_A_NEW + src[b:]
  src = _nr8_rep(src, '  int* counter = meta + 1;\n  int* done = meta + META_DONE;\n  const int* row_tok = meta + META_POS + M * 8;\n', '  int* counter = meta + NR_CTR;\n  int* done = meta + NR_DONE;\n  const int* row_tok = nullptr;\n')
  src = _nr8_rep(src, _NR8_C_OLD, _NR8_C_NEW)
  src = _nr8_rep(src, _NR8_D_OLD, _NR8_D_NEW, 3)
  c = src.index('combine_kernel(')
  src = src[:c] + src[c:].replace('const float* __restrict__ ss, const int* __restrict__ meta,', 'float* __restrict__ ss, int* __restrict__ meta,', 1)
  src = _nr8_rep(src, 'int M, unsigned* f8flag) {\n', 'int M, unsigned* f8flag, const int* ids, const int* ls_ptr) {\n')
  src = _nr8_rep(src, '  const int* pos = meta + META_POS;\n', '  // NR8 pair-order rows, no route pos array\n')
  src = _nr8_rep(src, '  for (int s = 0; s < 8; ++s) cr[s] = pdl_load_i(pos + t * 8 + s);\n', '  for (int s = 0; s < 8; ++s) cr[s] = ((unsigned)((pdl_load_i(ids + t * 8 + s) - *ls_ptr) & 255) < 32u) ? t * 8 + s : -1;\n')
  src = _nr8_rep(src, _NR8_E_END_OLD, _NR8_E_END_NEW)
  return src

def _lt8_nr8_base(ncons):
  src = _nr8z_moe_base(ncons - 8)
  src = _nr8_rep(src, '  f8_route_acquire(f8flag, 2);   // fold8 k3f: tw / pos\n', '')
  src = _nr8_rep(src, '  // PDL_A_COMBINE_PROLOGUE_BEGIN\n', '  pdl_wait();  // NR8Z: ids/tw are also predecessor outputs, read them after this wait\n  // PDL_A_COMBINE_PROLOGUE_BEGIN\n')
  src = _nr8_rep(src, '  pdl_wait();  // PDL_A_COMBINE_WAIT: before ss[] or y[] reads\n', '')
  src = _nr8_rep(src, _NR8_E_END_NEW, _NR8_E_END_OLD)
  return src

def _nr8_moe_source(ncons):
  return _lt8_patch(_lt8_nr8_base(ncons))

def _nr8_rep(src, old, new, n=1):
  found = src.count(old)
  if found != n:
    raise RuntimeError('NR8 anchor x%d (want %d): %r' % (found, n, old[:90]))
  return src.replace(old, new)

def _nr8_setup(st, weights):
  st['_nr8_on'] = False
  if not _NR8_ON or not st.get('_fold8_on') or (not st['_f8'].get('k3f')):
    return
  dev = weights['qkv_gate'].device
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  f8 = st['_f8']
  plan = f8['plan']
  inst, cfg = _sm2_SMALLM2_ROUTES[_F8_KEY]
  insts = list(dict.fromkeys((tuple(inst), _sm2_smallm2_bf16_twin(tuple(inst)))))
  use = insts[plan['inst_id']]
  full = tuple(use) + (0,) * (15 - len(use))
  cases = ', '.join(map(str, full))
  source = _nr8_fold_source().replace('@@CASES@@', 'case 0: return smallm2_launch_t<%s>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query, f8a);' % cases)
  name = 'nr8_sm2_' + _f8_hashlib.sha256(source.encode()).hexdigest()[:12]
  ext = load_inline(name, _F8_CPP, cuda_sources=source, functions=['f8_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
  regs = ext.f8_launch(0, 0, 0, 0, 0, 8, 4096, 8192, 2, 16, 8, 1, 0, 0, 0, 2, *[0] * 14)
  occ = ext.f8_launch(0, 0, 0, 0, 0, 8, 4096, 8192, 2, 16, 8, 1, 0, 0, 0, 1, *[0] * 14)
  assert occ >= 1 and regs // 1000 <= 64 and (4096 // 32 + 4 <= occ * _MX_SMS[didx]), ('NR8 pooler', regs, occ)
  bases = tuple(st['_l8ws_bases'])
  key = (didx, bases)
  if key not in _NR8_MODS:
    ncons = _MX_SMS[didx] * 4 + 8
    prefix = '#define NTMAX_ 1\n#define MINB_ 4\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS 1\n'
    prefix += '#define C2_WS_BASE1 %d\n#define C2_WS_BASE2 %d\n' % bases
    _NR8_MODS[key] = _L8WSMod(prefix + _nr8_moe_source(ncons), didx)
  mod = _NR8_MODS[key]
  assert mod.occ >= 4, ('NR8 l8ws occupancy', mod.occ)
  st['_nr8'] = {'wrap': _F8Ext(ext, f8['base_ext']), 'mod': mod, 'meta': torch.zeros(64, dtype=torch.int32, device=dev), 'ss': torch.zeros(64, dtype=torch.float32, device=dev)}
  st['_nr8_on'] = True
  print('NR8 on: pooler regs=%s occ=%s l8ws_occ=%s' % (regs, occ, mod.occ), flush=True)

def _ntlhyb_gemms(x, tw, meta, ss, st):
  M = x.shape[0]
  dev = x.device
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  mod = _ntlhyb_module(M, didx, st)
  base_mod = _module(2, didx) if M == 16 else _s6_module(4, didx)
  comb = base_mod.get_function('combine_kernel')
  P = M * 8
  inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
  y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
  out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
  x = x.contiguous()
  tw = tw.contiguous()
  sp = torch.cuda.current_stream(dev).cuda_stream
  i32 = np.int32
  blocks = 4
  args = (st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(), st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr(), i32(0), i32(M), st['_l8ws_ws1'].data_ptr(), st['_l8ws_ws2'].data_ptr(), st['_ntlhyb_ws1'].data_ptr(), st['_ntlhyb_ws2'].data_ptr())
  cargs = (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M))
  _launch(mod.fn, _NTLHYB_SMS[didx] * blocks, 128, mod.smem, sp, args, pdl=True)
  _launch(comb, M, 256, 0, sp, cargs, pdl=True)
  return out

def _sf60hyb_module_base(M, didx, st):
  M = 16 if M <= 16 else 32
  bases = tuple(st['_l8ws_bases'])
  key = (M, didx, bases)
  mod = _NTLHYB_MODS.get(key)
  if mod is None:
    blocks = 4
    smem = 53344
    prefix = f'#define NTL_TMAX {M}\n#define NTL_MINB {blocks}\n#define C2_WS_BASE1 {bases[0]}\n#define C2_WS_BASE2 {bases[1]}\n'
    mod = _NTLHYBMod(prefix + _NTLHYB_SRC, didx, smem)
    _NTLHYB_MODS[key] = mod
  return mod

def _ntlhyb_module(M, didx, st):
  variant = st.get('_sf60hyb')
  tile = 16 if M <= 16 else 32
  if _SF60HYB_ON[0] and variant is not None and (M in st.get('_ntlhyb_on', {})) and (tile in variant['mods']):
    return variant['mods'][tile]
  return _sf60hyb_module_base(M, didx, st)

def _ntlhyb_pack(st):
  for k in (1, 2):
    old = st['_l8ws_ws' + str(k)]
    e, g = old.shape[:2]
    w = old[..., :16384].reshape(e, g, 8, 4, 2, 4, 512).permute(0, 1, 2, 4, 3, 5, 6).reshape(e, g, 16, 8192)
    s = old[..., 16384:].reshape(e, g, 8, 4, 3, 32, 4).permute(0, 1, 2, 3, 5, 4, 6).reshape(e, g, 8, 4, 32, 2, 3, 2)
    s = s.permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(e, g, 16, 768)
    st['_ntlhyb_ws' + str(k)] = torch.cat((w, s), dim=-1).contiguous()

def _ntlhyb_setup(st, dev):
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  st['_ntlhyb_on'] = {}
  if st.get('_l8ws_on') and all((k in st for k in ('_l8ws_ws1', '_l8ws_ws2', '_l8ws_bases'))):
    _ntlhyb_pack(st)
    for M in _NTLHYB_ENABLE:
      mod = _ntlhyb_module(M, didx, st)
      st['_ntlhyb_on'][M] = mod.occ >= 4
  _NTLHYB_SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
  return st

def _o95_build(k):
  T, p, name, inst, cfg = _O95_ROUTES[k]
  cpp, twin, _, _ = _o95_helpers(k)
  ins = list(dict.fromkeys((v for v in (tuple(inst), twin(tuple(inst))) if v)))
  cases = '\n'.join(('    case %d: return %s_launch_t<%s>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);' % (i, p, ', '.join((str(v) for v in v_ + (0,) * (15 - len(v_))))) for i, v_ in enumerate(ins)))
  ext = load_inline(name, cpp, cuda_sources=_O95_SRC[k][0].replace('@@CASES@@', cases), functions=[p + '_launch', p + '_router_launch'], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
  return (ext, ins)

def _o95_check(f, w, m, dev):
  g = torch.Generator().manual_seed(9500 + m)
  x = torch.randn((m, w.shape[1]), generator=g).to(device=dev, dtype=torch.bfloat16)
  if m > 1:
    x[m - 1].zero_()
    x[m - 1, 37 * m % w.shape[1]] = 32.0
  y = f(x)
  if y is None or tuple(y.shape) != (m, w.shape[0]) or y.dtype != torch.bfloat16 or (not bool(torch.isfinite(y).all())):
    return False
  ref = (x.double() @ w.double().t()).to(torch.bfloat16)
  e = float((y.double() - ref.double()).norm() / ref.double().norm())
  return e < 0.005 and (m == 1 or torch.equal(y[m - 1], ref[m - 1]))

def _o95_helpers(k):
  if k == 'o1':
    return (_sm2_SMALLM2_CPP, _sm2_smallm2_bf16_twin, _sm2_smallm2_plan, _sm2_smallm2_launch_raw)
  return (_pp_V18S_CPP, _pp_v18s_bf16_twin, _pp_v18s_plan, _pp_v18s_launch_raw)

def _o95_run(x, d):
  plan = d['plan']
  if x.ndim != 2 or x.dtype != torch.bfloat16 or (not x.is_contiguous()) or (x.shape[1] != 1024) or (x.device != plan['wp'].device) or x.data_ptr() % 16:
    return None
  out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
  rc = d['raw'](d['ext'], plan['inst_id'], plan, x, out, 8192, plan['cfg'])
  if rc == -8:
    raise RuntimeError('o95 %s launch failed: status %d' % (d['key'], rc))
  if rc != 0:
    _O95_FAIL[d['key'], 'rc'] = rc
    return None
  return out

def _pcl_ext():
  from torch.utils.cpp_extension import load_inline as _pcl_load_inline
  return _pcl_load_inline(name='muse_cublaslt_pcl', cpp_sources=_pcl_lt_src(_pp_tt_lt__LT_CPP), with_cuda=True, extra_cflags=['-O3', '-std=c++20'], extra_ldflags=['-l:libcublasLt.so.13'], verbose=False)

def _pcl_kernel_fn(data, st):
  cfg = data['config']
  T = cfg['tokens']
  if T <= 64 or T not in (st.get('_pcl') or {}):
    return _pcl_prev_kernel(data, st)
  if T in (128, 256) and st.get('_mb_on', False):
    return _mb_kernel_fn(data, st)
  dev = data['stream'].device
  bf = torch.bfloat16
  main = torch.cuda.current_stream()
  side = st['side']
  qkv = _dense('qkv_gate', data['attn_input'], st)
  o_in = attention(data, qkv)
  a = _dense('o', o_in.reshape(T, 1024), st)
  s1, h, h32 = boundary_attn(a, data['stream'], st['alpha1'], st['beta1'], st['w_pre_ffn'], False)
  side.wait_stream(main)
  pc = _pcl_mm(h, st, T)
  side.wait_stream(main)
  with torch.cuda.stream(side):
    ids, tw = router_route_from_cat(pc, st['rt'], T)
    meta, ss = _moe_route(ids, data['local_start'], st, T, dev)
  x = torch.empty((T, H), dtype=bf, device=dev)
  _pre_expert_norm_f32[T,](pc, pc.stride(0), st['w_pre_expert'], x, H=H, num_warps=8)
  main.wait_stream(side)
  if not torch.cuda.is_current_stream_capturing():
    for t_ in (ids, tw, meta, ss):
      t_.record_stream(main)
    for t_ in (h, h32):
      if t_ is not None:
        t_.record_stream(side)
  f = _dense('unpooler', _moe_gemms(x, tw, meta, ss, st), st)
  s2, out = boundary_ffn(f, s1, st['alpha2'], st['beta2'], st['w_post_ffn'], st['w_next'], HIDDEN)
  return (out, s2, ids)

def _pcl_lt_src(cpp):
  if isinstance(cpp, bytes):
    cpp = cpp.decode()
  reps = [('int checked = 0, heuristic_count = 0, id_count = 0;', 'int checked = 0, heuristic_count = 0, id_count = 0;\ncudaDataType_t dtd = CUDA_R_16BF;', 1), ('layout(variant), epilogue(epi) {', 'layout(variant), epilogue(epi) {\nif (epi & 2) dtd = CUDA_R_32F;', 1), ('d_layout, CUDA_R_16BF', 'd_layout, dtd', 2), ('cublasLtEpilogue_t e = epi ?', 'cublasLtEpilogue_t e = (epi & 1) ?', 1), ('if (epi) {', 'if (epi & 1) {', 1), ('CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF', 'CUDA_R_16BF, CUDA_R_16BF, dtd, dtd', 3)]
  for a, b, n in reps:
    if cpp.count(a) != n:
      raise RuntimeError(f'pcl lt patch {a!r}: {cpp.count(a)} != {n}')
    cpp = cpp.replace(a, b)
  return cpp.replace('LtContext', 'PclLtContext').replace('LtPlan', 'PclLtPlan')

def _qdm_prev_pcl_mm(h, st, T):
  pl = st.get('_pcl')
  if _PCL_ON[0] and pl and (T in pl) and (h.dtype == torch.bfloat16) and h.is_contiguous() and (h.data_ptr() % 256 == 0) and (tuple(h.shape) == (T, 8192)):
    plan, idx = pl[T]
    out = torch.empty((T, 4608), device=h.device, dtype=torch.float32)
    rc = plan.run(h, out, idx)
    if rc:
      raise RuntimeError(f'pool_cat cuBLASLt launch failed: status {rc}')
    return out
  return torch.mm(h, st['rt']['pool_cat'].t(), out_dtype=torch.float32)

def _pcl_mm(h, st, T):
  x = st.get('_qdm_pending')
  if x is not None:
    st['_qdm_pending'] = None
    main = torch.cuda.current_stream()
    side = st['side']
    side.wait_stream(main)
    with torch.cuda.stream(side):
      rc = st['_qdm']['dm'].l2_demote_launch(x.data_ptr(), x.numel() * 2, side.cuda_stream)
    if rc:
      raise RuntimeError(f'l2_demote launch failed: {rc}')
  return _qdm_prev_pcl_mm(h, st, T)

def _pcl_setup(st):
  w = st['rt']['pool_cat']
  dev = w.device
  if w.dtype != torch.bfloat16 or tuple(w.shape) != (4608, 8192) or (not w.is_contiguous()) or (torch.cuda.get_device_capability(dev) != (9, 0)):
    return {}
  ext = _pcl_ext()
  if ext.version() != _pp_tt_lt__LT_H200_VERSION:
    return {}
  ws = torch.empty(4 << 20, device=dev, dtype=torch.uint8)
  ctx = ext.Context(ws)
  gen = torch.Generator(device=dev).manual_seed(9701)
  plans = {'_keep': (ext, ws, ctx)}
  for T, (layout, cfg) in _PCL_CFG.items():
    plan = ext.Plan(ctx, w, T, 4608, 8192, layout, 2)
    idx = plan.restore(list(cfg))
    if idx < 0 or list(plan.metadata()[idx][:9]) != list(cfg):
      continue
    ok = True
    for rep in range(3):
      x = torch.randn((T, 8192), generator=gen, device=dev)
      if rep == 1:
        x[:, ::97] *= 30.0
      x = x.to(torch.bfloat16)
      ref = torch.mm(x, w.t(), out_dtype=torch.float32)
      out = torch.empty((T, 4608), device=dev, dtype=torch.float32)
      if plan.run(x, out, idx) != 0:
        ok = False
        break
      torch.cuda.synchronize(dev)
      err = float((out.double() - ref.double()).norm() / ref.double().norm())
      if not err <= 1e-06 or not bool(torch.isfinite(out).all()):
        ok = False
        break
    if ok:
      plans[T] = (plan, idx)
  torch.cuda.synchronize(dev)
  return plans

def _pdl27_on(T, didx):
  if not 8 < T <= 64:
    return False
  if didx not in _PDL27:
    _PDL27[didx] = bool(_mx_pdl_capable(didx))
  return _PDL27[didx]


def _pp_b2_prepare_qkv(weights) -> dict:
  w = weights['qkv_gate']
  ext = _q16__q_build()
  cfg = (1, 4, 8, 4)
  for fmt in (1, 0):
    pk = _q16_m32x_pack_format(w, fmt, 0, 5)
    if pk is None:
      continue
    plan = _q16_m32x_stream(pk, 1, *cfg)
    if plan is None:
      continue
    idx = 0 if fmt else 1
    plan.update(ext=ext, idx=idx, cfg=cfg, n=2304)
    x = w[:16]
    out = torch.empty((16, 2304), device=w.device, dtype=w.dtype)
    capacity = _q16__q_launch_raw(ext, idx, plan, x, out, 2304, cfg, 1)
    attr = _q16__q_launch_raw(ext, idx, plan, x, out, 2304, cfg, 2)
    if capacity < 144 or attr < 0 or attr % 1000:
      continue
    if _pp_b2q_tt_v10_m32x__q_verify_onehot(ext, idx, plan, w, cfg, 16) and _pp_b2q_tt_v10_m32x__q_verify_random(ext, idx, plan, w, cfg, [9, 15, 16]):
      return plan
  return {}






def _pp_b2p_tt_v10_m32x_m32x_stream(pk, rt, wr, wk, ku, s):
  data = pk['data']
  R, C, B = data.shape
  geo = _pp_b2p_tt_v10_m32x_m32x_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    return None
  gx, nw, G = geo
  dev = data.device
  si = torch.arange(ku, device=dev).view(ku, 1, 1)
  gw = torch.arange(G, device=dev).view(1, G, 1)
  j = torch.arange(rt, device=dev).view(1, 1, rt)
  cta, warp = (gw // nw, gw % nw)
  by, bx = (cta // gx, cta % gx)
  wri, wki = (warp % wr, warp // wr)
  tile = (bx * wr + wri) * rt + j
  chunk = (by * wk + wki) * ku + si
  idx = (tile * C + chunk).reshape(-1)
  wp = data.view(R * C, B)[idx].contiguous().view(-1)
  esc = torch.full((G, _pp_b2p_tt_v10_m32x_M32X_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _pp_b2p_tt_v10_m32x_M32X_ESC_CAP:
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _pp_b2p_tt_v10_m32x_m32x_to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _pp_b2p_tt_v10_m32x_m32x_table(base):
  return base * 16843009




def _q16__q_build():
  name = 'm32x_qkv_' + hashlib.sha256(_q16__Q_CUDA.encode()).hexdigest()[:12]
  return load_inline(name, _q16__Q_CPP, cuda_sources=_q16__Q_CUDA, functions=['r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)

def _q16__q_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
  wr, wk, ku, s = cfg
  m, k = x.shape
  return ext.r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)








def _q16_m32x_stream(pk, rt, wr, wk, ku, s):
  data = pk['data']
  R, C, B = data.shape
  geo = _q16_m32x_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    return None
  gx, nw, G = geo
  dev = data.device
  si = torch.arange(ku, device=dev).view(ku, 1, 1)
  gw = torch.arange(G, device=dev).view(1, G, 1)
  j = torch.arange(rt, device=dev).view(1, 1, rt)
  cta, warp = (gw // nw, gw % nw)
  by, bx = (cta // gx, cta % gx)
  wri, wki = (warp % wr, warp // wr)
  tile = (bx * wr + wri) * rt + j
  chunk = (by * wk + wki) * ku + si
  idx = (tile * C + chunk).reshape(-1)
  wp = data.view(R * C, B)[idx].contiguous().view(-1)
  esc = torch.full((G, _q16_M32X_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _q16_M32X_ESC_CAP:
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _q16_m32x_to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _q16_m32x_table(base):
  return base * 16843009




def _cps_cps_build(family, instances, depth):
  is32 = False
  prefix = 'dd_cap2_b_cpssm_'
  template = _cps_CPSSM_CUDA_TEMPLATE
  cpp = _cps_CPSSM_CPP
  cases = []
  for i, inst in enumerate(instances):
    full = inst if len(inst) == 14 else inst + (0,) * 7
    args = ', '.join(map(str, (*full, depth)))
    cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
  source = template.replace('@@CASES@@', '\n'.join(cases))
  name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
  return load_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def _cps_cps_launch(sp, x, out, n, policy=0, query=0):
  fn = _cps_dd_cap2_b_cpssm_launch_raw
  return fn(sp['ext'], sp['inst_id'], sp, x, out, n, sp['cfg'], query + policy * 100)



def _cps_dd_cap2_b_cps32_mt(m):
  return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0


def _cps_dd_cap2_b_cpssm_bf16_twin(inst):
  return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None





def _cps_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
  wr, wk, ku, s = cfg
  m, k = x.shape
  return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)



def _cps_dd_cap2_b_cpssm_rows(layer, m, n_full):
  return 1024 if layer == 'unpooler' and m <= 8 else n_full

def _cps_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
  data = pk['data']
  R, C, B = data.shape
  geo = _cps_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    return None
  gx, nw, G = geo
  dev = data.device
  si = torch.arange(ku, device=dev).view(ku, 1, 1)
  gw = torch.arange(G, device=dev).view(1, G, 1)
  j = torch.arange(rt, device=dev).view(1, 1, rt)
  cta, warp = (gw // nw, gw % nw)
  by, bx = (cta // gx, cta % gx)
  wri, wki = (warp % wr, warp // wr)
  tile = (bx * wr + wri) * rt + j
  chunk = (by * wk + wki) * ku + si
  idx = (tile * C + chunk).reshape(-1)
  wp = data.view(R * C, B)[idx].contiguous().view(-1)
  esc = torch.full((G, _cps_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _cps_CPSSM_ESC_CAP:
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _cps_cpstage___to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _cps_dd_cap2_b_cpssm_table(base):
  return base * 16843009




def _cps_prepare_cps(weights, depth=None, layers=_cps_CPS_LAYERS, buckets=(2, 4), include_policy=False):
  if depth is None:
    st = {'plans': {}, 'depth': 'selected', 'policy': 0}
    selected_layers = tuple((layer for layer in layers if layer in ('pooler', 'unpooler')))
    for bucket, selected_depth in ((2, 2), (4, 1)):
      if bucket in buckets and selected_layers:
        part = _cps_prepare_cps(weights, selected_depth, selected_layers, (bucket,))
        st['plans'].update(part['plans'])
    return st
  if depth not in (0, 1, 2, 3):
    raise ValueError('ring depth must be 0, 1, 2 or 3')
  st = {'plans': {}, 'depth': depth, 'policy': 0}
  for family in ('sm',):
    table = _cps_CPSSM_TABLE_MT
    entries = []
    for (layer, bucket), (inst, cfg) in table.items():
      is_policy = include_policy and family == 'sm' and (layer in _cps_CPS_LAYERS) and (bucket == 1) and (inst[4] in (2, 3))
      if layer not in weights or (not is_policy and (layer not in layers or bucket not in buckets)):
        continue
      if not is_policy and family == 'sm' and ((layer, bucket) in _cps_CPS32_TABLE_MT):
        continue
      if len(inst) == 7:
        rows = 1024 if layer == 'unpooler' and bucket == 1 else weights[layer].shape[0]
        inst = inst + (0, rows, _cps_CPSSM_LAYER_K[layer], *cfg)
      entries.append(((layer, 'mt', bucket), (inst, cfg)))
    if include_policy and family == 'sm':
      for (layer, m), (inst, cfg) in _cps_CPSSM_TABLE_M.items():
        if layer not in _cps_CPS_LAYERS or layer not in weights or inst[4] not in (2, 3):
          continue
        rows = 1024 if layer == 'unpooler' and m <= 8 else weights[layer].shape[0]
        if len(inst) == 7:
          inst = inst + (m, rows, _cps_CPSSM_LAYER_K[layer], *cfg)
        entries.append(((layer, 'm', m), (inst, cfg)))
    if not entries:
      continue
    twin = _cps_dd_cap2_b_cpssm_bf16_twin
    instances = list(dict.fromkeys((inst for _, (inst, _) in entries for inst in (inst, twin(inst)) if inst is not None)))
    ext = _cps_cps_build(family, instances, depth)
    ids = {inst: i for i, inst in enumerate(instances)}
    plan_fn = _cps_dd_cap2_b_cpssm_plan
    packs, streams = ({}, {})
    for key, (inst, cfg) in entries:
      sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, inst, cfg)
      chosen = inst
      if sp is None and twin(inst) is not None:
        chosen = twin(inst)
        sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, chosen, cfg)
      if sp is not None:
        st['plans'][key] = dict(sp, ext=ext, family=family, inst=chosen, depth=depth)
  return st

def _cps_run_cps(x, layer, n, st):
  if x.ndim != 2 or not 1 <= x.shape[0] <= 32:
    return None
  m = x.shape[0]
  sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', _cps_dd_cap2_b_cps32_mt(m)))
  if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or (x.shape[1] != _cps_CPS32_LAYER_K[layer]) or (not x.is_cuda):
    return None
  if not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device:
    return None
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  rc = _cps_cps_launch(sp, x, out, n, st.get('policy', 0))
  if rc:
    raise RuntimeError(f'cpstage launch failed: {rc}')
  return out

def _pp_port_prepare_pooler1(w):
  inst, cfg = _pp_V18_SMALL['pooler', 1]
  instances = [inst, _pp_v18s_bf16_twin(inst)]
  ext = _pp_v18s_build(instances, 'v18_pooler1_selected')
  ids = {entry: i for i, entry in enumerate(instances)}
  packs, streams = ({}, {})
  key = ('pooler', 'm', 1)
  plan = _pp_v18s_plan(ext, ids, packs, streams, w, 'pooler', key, inst, cfg)
  if plan is None:
    plan = _pp_v18s_plan(ext, ids, packs, streams, w, 'pooler', key, _pp_v18s_bf16_twin(inst), cfg)
  return {'ext': ext, 'plan': plan}

def _pp_port_prepare_qkv(weights):
  w = weights['qkv_gate']
  st = {'device': w.device}
  if w.dtype != torch.bfloat16 or tuple(w.shape) != (2304, 8192) or (not w.is_cuda) or (torch.cuda.get_device_capability(w.device) != (9, 0)):
    return st
  st['q1'] = _pp_v18d_prepare_small_m({'qkv_gate': w}, table_m={}, table_mt={('qkv_gate', 1): _pp_v18d_SM_TABLE_MT['qkv_gate', 1]}, name='v18_decoder_qkv1')
  symbol = 'qs_literal_owner5_decode5_launch'
  cpp = _pp_SM_CPP.replace('sm_launch', symbol)
  ext = load_inline('bundle_owner_' + hashlib.sha256(_pp_BUNDLE_QKV_CUDA.encode()).hexdigest()[:12], cpp, cuda_sources=_pp_BUNDLE_QKV_CUDA, functions=[symbol], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)
  pk = _pp_tt_v10_m32x_m32x_pack_format(w, 1, 0, 5)
  sp = None if pk is None else _pp_sm_stream(pk, 1, 1, 4, 8, 4)
  st['q8'] = None if sp is None else dict(sp, fn=getattr(ext, symbol))
  st['q16'] = _pp_b2_prepare_qkv(weights)
  return st

def _pp_port_run_qkv(x, n, st):
  if x.ndim != 2 or x.dtype != torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()) or x.data_ptr() % 16 or (x.device != st.get('device')) or (n != 2304) or (x.shape[1] != 8192):
    return None
  m = x.shape[0]
  if m == 1 and 'q1' in st:
    return _pp_v18d_run_small_m(x, 'qkv_gate', n, st['q1'])
  if m == 8:
    sp = st.get('q8')
    if sp is None or x.device != sp['wp'].device:
      return None
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    rc = sp['fn'](1, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, 8192, 1, 4, 8, 4, sp['t01'], sp['u01'], torch.cuda.current_stream(x.device).cuda_stream, 0)
    if rc:
      raise RuntimeError(f'bundle qkv launch failed: {rc}')
    return out
  if m == 16:
    p = st.get('q16')
    if not p or x.device != p['wp'].device:
      return None
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    rc = _q16__q_launch_raw(p['ext'], p['idx'], p, x, out, n, p['cfg'])
    if rc:
      raise RuntimeError(f'bundle2 qkv launch failed: {rc}')
    return out
  return None


def _pp_sm_stream(pk, rt, wr, wk, ku, s):
  data = pk['data']
  R, C, B = data.shape
  geo = _pp_sm_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    return None
  gx, nw, G = geo
  dev = data.device
  si = torch.arange(ku, device=dev).view(ku, 1, 1)
  gw = torch.arange(G, device=dev).view(1, G, 1)
  j = torch.arange(rt, device=dev).view(1, 1, rt)
  cta, warp = (gw // nw, gw % nw)
  by, bx = (cta // gx, cta % gx)
  wri, wki = (warp % wr, warp // wr)
  tile = (bx * wr + wri) * rt + j
  chunk = (by * wk + wki) * ku + si
  idx = (tile * C + chunk).reshape(-1)
  wp = data.view(R * C, B)[idx].contiguous().view(-1)
  esc = torch.full((G, _pp_SM_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _pp_SM_ESC_CAP:
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _pp__to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _pp_tt_lt__lt_build():
  global _pp_tt_lt__LT_EXT
  if _pp_tt_lt__LT_EXT is None:
    _pp_tt_lt__LT_EXT = load_inline(name='muse_cublaslt_v1', cpp_sources=_pp_tt_lt__LT_CPP, with_cuda=True, extra_cflags=['-O3', '-std=c++20'], extra_ldflags=['-l:libcublasLt.so.13'], verbose=False)
  return _pp_tt_lt__LT_EXT

def _pp_tt_lt__lt_plan(st: dict, layer: str, m: int, layout: int, epilogue: int):
  w = st['weights'][layer]
  n, k = w.shape
  if layout >= 2:
    if layer not in st['packed']:
      st['packed'][layer] = w.t().contiguous()
    w = st['packed'][layer]
  return st['ext'].Plan(st['context'], w, m, n, k, layout, epilogue)

def _pp_tt_lt_run_cublaslt(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
  entry = st['configs'].get((x.shape[0], layer))
  if entry is None or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
    return None
  w = st['weights'][layer]
  if x.device != w.device or w.dtype != torch.bfloat16 or tuple(w.shape) != (n, x.shape[1]) or x.data_ptr() % 256:
    return None
  out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
  rc = entry[0].run(x, out, entry[1])
  if rc:
    raise RuntimeError(f'cuBLASLt launch failed: status {rc}')
  return out


def _pp_tt_v10_m32x_m32x_c12_bytes(v, decode=0):
  r, c = v.shape[:2]
  dev = v.device
  lo = v & 255
  sign = v >> 15
  eh = v >> 8 & 127
  hist = torch.bincount(eh.flatten(), minlength=128).cpu()
  window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(window.argmax())
  d = eh - base
  inwin = (d >= 0) & (d < 8)
  d = torch.where(inwin, d, torch.zeros_like(d))
  nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
  pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else _pp_tt_v10_m32x_M32X_SIGN_POS, device=dev).long()
  code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
  code = _pp_tt_v10_m32x_m32x_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
  lo8 = lo.to(torch.uint8)
  data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
  er, ec, el, ev = (~inwin).nonzero().unbind(1)
  xor7 = eh[er, ec, el, ev] ^ base
  return (data, base, (er, ec, el, ev, xor7))

def _pp_tt_v10_m32x_m32x_c12_unpack(data, base, esc, decode=0):
  r, c = data.shape[:2]
  dev = data.device
  p = data.view(r, c, 3, 32, 16)
  lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
  code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
  nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
  pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else _pp_tt_v10_m32x_M32X_SIGN_POS, device=dev).long()
  d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
  sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
  val = (sg << 15 | base + d << 8).to(torch.int32) | lo
  er, ec, el, ev, xor7 = esc
  val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
  return val






def _sm2_prepare_smallm2(weights) -> dict:
  st = {'plans': {}}
  entries = []
  for (layer, m), (inst, cfg) in _sm2_SMALLM2_ROUTES.items():
    w = weights.get(layer)
    if w is None or w.dtype != torch.bfloat16 or (not w.is_cuda):
      continue
    if tuple(w.shape) != (inst[8], inst[9]) or torch.cuda.get_device_capability(w.device) != (9, 0):
      continue
    entries.append(((layer, 'm', m), inst, cfg))
  if not entries:
    return st
  instances = list(dict.fromkeys((v for _, inst, _ in entries for v in (inst, _sm2_smallm2_bf16_twin(inst)))))
  ext = _sm2_smallm2_build(instances, 'smallm2_final_v3')
  st['ext'] = ext
  ids = {inst: i for i, inst in enumerate(instances)}
  packs, streams = ({}, {})
  for key, inst, cfg in entries:
    layer = key[0]
    w = weights[layer]
    plan = _sm2_smallm2_plan(ext, ids, packs, streams, w, layer, key, inst, cfg)
    if plan is None:
      plan = _sm2_smallm2_plan(ext, ids, packs, streams, w, layer, key, _sm2_smallm2_bf16_twin(inst), cfg)
    if plan is not None:
      st['plans'][layer, key[2]] = plan
  return st

def _pp_tt_v10_sm2_run_smallm2(x, layer, n, st) -> torch.Tensor | None:
  if x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
    return None
  plan = st['plans'].get((layer, x.shape[0]))
  if plan is None or n != plan['rows'] or x.shape[1] != _sm2_SMALLM2_LAYER_K[layer]:
    return None
  if x.device != plan['wp'].device or x.data_ptr() % 16:
    return None
  out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
  rc = _sm2_smallm2_launch_raw(st['ext'], plan['inst_id'], plan, x, out, n, plan['cfg'])
  if rc != 0:
    raise RuntimeError(f'_pp_tt_v10_sm2_run_smallm2 execution failed: status {rc}')
  return out


def _sm2_smallm2_bf16_twin(inst):
  return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def _sm2_smallm2_build(instances, name='smallm2_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
  return load_inline(name, _sm2_SMALLM2_CPP + extra_cpp, cuda_sources=_sm2_smallm2_cuda_source(instances) + extra_cuda, functions=['smallm2_launch', 'smallm2_router_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def _sm2_smallm2_c12_bytes(v):
  r, c = v.shape[:2]
  dev = v.device
  lo = v & 255
  sign = v >> 15
  eh = v >> 8 & 127
  hist = torch.bincount(eh.flatten(), minlength=128).cpu()
  window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(window.argmax())
  d = eh - base
  inwin = (d >= 0) & (d < 8)
  d = torch.where(inwin, d, torch.zeros_like(d))
  nib = (torch.arange(8, device=dev) * 4).long()
  pos = torch.tensor(_sm2_SMALLM2_SIGN_POS, device=dev).long()
  code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
  code = _sm2_smallm2_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
  lo8 = lo.to(torch.uint8)
  data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
  er, ec, el, ev = (~inwin).nonzero().unbind(1)
  xor7 = eh[er, ec, el, ev] ^ base
  return (data, base, (er, ec, el, ev, xor7))

def _sm2_smallm2_c12_unpack(data, base, esc):
  r, c = data.shape[:2]
  dev = data.device
  p = data.view(r, c, 3, 32, 16)
  lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
  code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
  nib = (torch.arange(8, device=dev) * 4).long()
  pos = torch.tensor(_sm2_SMALLM2_SIGN_POS, device=dev).long()
  d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
  sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
  val = (sg << 15 | base + d << 8).to(torch.int32) | lo
  er, ec, el, ev, xor7 = esc
  val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
  return val

def _sm2_smallm2_cuda_source(instances):
  cases = []
  for i, inst in enumerate(instances):
    args = ', '.join((str(v) for v in inst + (0,) * (15 - len(inst))))
    cases.append(f'    case {i}: return smallm2_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
  return _sm2_SMALLM2_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))



def _sm2_smallm2_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
  if sp['fmt'] == 4:
    return ext.smallm2_router_launch(sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query)
  wr, wk, ku, s = cfg
  m, k = x.shape
  return ext.smallm2_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)



def _sm2_smallm2_rows(layer, m, n_full):
  return 1024 if layer == 'unpooler' and m <= 8 else n_full

def _sm2_smallm2_stream(pk, rt, wr, wk, ku, s):
  data = pk['data']
  R, C, B = data.shape
  geo = _sm2_smallm2_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    return None
  gx, nw, G = geo
  dev = data.device
  si = torch.arange(ku, device=dev).view(ku, 1, 1)
  gw = torch.arange(G, device=dev).view(1, G, 1)
  j = torch.arange(rt, device=dev).view(1, 1, rt)
  cta, warp = (gw // nw, gw % nw)
  by, bx = (cta // gx, cta % gx)
  wri, wki = (warp % wr, warp // wr)
  tile = (bx * wr + wri) * rt + j
  chunk = (by * wk + wki) * ku + si
  idx = (tile * C + chunk).reshape(-1)
  wp = data.view(R * C, B)[idx].contiguous().view(-1)
  esc = torch.full((G, _sm2_SMALLM2_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _sm2_SMALLM2_ESC_CAP:
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _sm2_smallm2_to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}









def _pp_v18d_prepare_small_m(weights, table_m=None, table_mt=None, name='dd_cap2_b_small_m_gemv'):
  table_m = dict(_pp_v18d_SM_TABLE_M if table_m is None else table_m)
  table_mt = dict(_pp_v18d_SM_TABLE_MT if table_mt is None else table_mt)
  entries = [((layer, 'm', m), v) for (layer, m), v in table_m.items()] + [((layer, 'mt', mt), v) for (layer, mt), v in table_mt.items()]
  specialized = []
  for key, (inst, cfg) in entries:
    if len(inst) == 7:
      layer, kind, m = key
      fixed_m = m if kind == 'm' else 0
      rows = _pp_v18d_v18d_native_rows(layer, m if fixed_m else inst[1] * 8, weights[layer].shape[0])
      inst = inst + (fixed_m, rows, _pp_v18d_SM_LAYER_K[layer], *cfg)
    specialized.append((key, (inst, cfg)))
  entries = specialized
  instances = []
  for _, (inst, _) in entries:
    instances.append(inst)
    if _pp_v18d_v18d_native_bf16_twin(inst):
      instances.append(_pp_v18d_v18d_native_bf16_twin(inst))
  instances = list(dict.fromkeys(instances))
  st = {'plans': {}}
  if not instances:
    return st
  ext = _pp_v18d_v18d_native_build(instances, name)
  st['ext'] = ext
  inst_id = {inst: i for i, inst in enumerate(instances)}
  packs, streams = ({}, {})
  for key, (inst, cfg) in sorted(entries):
    layer = key[0]
    plan = _pp_v18d_v18d_native_plan(ext, inst_id, packs, streams, weights[layer], layer, key, inst, cfg)
    if plan is None and _pp_v18d_v18d_native_bf16_twin(inst):
      plan = _pp_v18d_v18d_native_plan(ext, inst_id, packs, streams, weights[layer], layer, key, _pp_v18d_v18d_native_bf16_twin(inst), cfg)
    if plan is not None:
      st['plans'][key] = plan
  del packs
  return st

def _pp_v18d_run_small_m(x, layer, n, st):
  m = x.shape[0]
  if not 1 <= m <= _pp_v18d_SM_MAX_M:
    return None
  sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', _pp_v18d_v18d_native_mt(m)))
  if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or (x.shape[1] != _pp_v18d_SM_LAYER_K[layer]) or (not x.is_cuda):
    return None
  x = x.contiguous()
  if x.data_ptr() % 16:
    return None
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  _launch_rc = _pp_v18d_v18d_native_launch_raw(st['ext'], sp['inst_id'], sp, x, out, n, sp['cfg'])
  if _launch_rc != 0:
    raise RuntimeError(f'_pp_v18d_run_small_m execution failed: status {_launch_rc}')
  return out


def _pp_v18d_v18d_native_bf16_twin(inst):
  return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def _pp_v18d_v18d_native_build(instances, name='dd_cap2_b_small_m_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
  return load_inline(name, _pp_v18d_SM_CPP + extra_cpp, cuda_sources=_pp_v18d_v18d_native_cuda_source(instances) + extra_cuda, functions=['v18d_native_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)



def _pp_v18d_v18d_native_cuda_source(instances):
  cases = []
  for i, inst in enumerate(instances):
    args = ', '.join((str(v) for v in (inst if len(inst) > 7 else inst + (0,) * 7)))
    cases.append(f'    case {i}: return v18d_native_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
  return _pp_v18d_SM_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))



def _pp_v18d_v18d_native_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
  wr, wk, ku, s = cfg
  m, k = x.shape
  return ext.v18d_native_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

def _pp_v18d_v18d_native_mt(m):
  return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0



def _pp_v18d_v18d_native_rows(layer, m, n_full):
  return 1024 if layer == 'unpooler' and m <= 8 else n_full

def _pp_v18d_v18d_native_stream(pk, rt, wr, wk, ku, s):
  data = pk['data']
  R, C, B = data.shape
  geo = _pp_v18d_v18d_native_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    return None
  gx, nw, G = geo
  dev = data.device
  si = torch.arange(ku, device=dev).view(ku, 1, 1)
  gw = torch.arange(G, device=dev).view(1, G, 1)
  j = torch.arange(rt, device=dev).view(1, 1, rt)
  cta, warp = (gw // nw, gw % nw)
  by, bx = (cta // gx, cta % gx)
  wri, wki = (warp % wr, warp // wr)
  tile = (bx * wr + wri) * rt + j
  chunk = (by * wk + wki) * ku + si
  idx = (tile * C + chunk).reshape(-1)
  wp = data.view(R * C, B)[idx].contiguous().view(-1)
  esc = torch.full((G, _pp_v18d_SM_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _pp_v18d_SM_ESC_CAP:
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _pp_v18d__to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _pp_v18d_v18d_native_table(base):
  return base * 16843009





def _pp_v18s_bf16_twin(inst):
  return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def _pp_v18s_build(instances, name='v18s_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
  return load_inline(name, _pp_V18S_CPP + extra_cpp, cuda_sources=_pp_v18s_cuda_source(instances) + extra_cuda, functions=['v18s_launch', 'v18s_router_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def _pp_v18s_c12_bytes(v):
  r, c = v.shape[:2]
  dev = v.device
  lo = v & 255
  sign = v >> 15
  eh = v >> 8 & 127
  hist = torch.bincount(eh.flatten(), minlength=128).cpu()
  window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(window.argmax())
  d = eh - base
  inwin = (d >= 0) & (d < 8)
  d = torch.where(inwin, d, torch.zeros_like(d))
  nib = (torch.arange(8, device=dev) * 4).long()
  pos = torch.tensor(_pp_V18S_SIGN_POS, device=dev).long()
  code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
  code = _pp_v18s_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
  lo8 = lo.to(torch.uint8)
  data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
  er, ec, el, ev = (~inwin).nonzero().unbind(1)
  xor7 = eh[er, ec, el, ev] ^ base
  return (data, base, (er, ec, el, ev, xor7))

def _pp_v18s_c12_unpack(data, base, esc):
  r, c = data.shape[:2]
  dev = data.device
  p = data.view(r, c, 3, 32, 16)
  lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
  code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
  nib = (torch.arange(8, device=dev) * 4).long()
  pos = torch.tensor(_pp_V18S_SIGN_POS, device=dev).long()
  d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
  sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
  val = (sg << 15 | base + d << 8).to(torch.int32) | lo
  er, ec, el, ev, xor7 = esc
  val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
  return val

def _pp_v18s_cuda_source(instances):
  cases = []
  for i, inst in enumerate(instances):
    args = ', '.join((str(v) for v in inst + (0,) * (15 - len(inst))))
    cases.append(f'    case {i}: return v18s_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
  return _pp_V18S_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))



def _pp_v18s_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
  if sp['fmt'] == 4:
    return ext.v18s_router_launch(sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query)
  wr, wk, ku, s = cfg
  m, k = x.shape
  return ext.v18s_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)



def _pp_v18s_rows(layer, m, n_full):
  return 1024 if layer == 'unpooler' and m <= 8 else n_full

def _pp_v18s_stream(pk, rt, wr, wk, ku, s):
  data = pk['data']
  R, C, B = data.shape
  geo = _pp_v18s_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    return None
  gx, nw, G = geo
  dev = data.device
  si = torch.arange(ku, device=dev).view(ku, 1, 1)
  gw = torch.arange(G, device=dev).view(1, G, 1)
  j = torch.arange(rt, device=dev).view(1, 1, rt)
  cta, warp = (gw // nw, gw % nw)
  by, bx = (cta // gx, cta % gx)
  wri, wki = (warp % wr, warp // wr)
  tile = (bx * wr + wri) * rt + j
  chunk = (by * wk + wki) * ku + si
  idx = (tile * C + chunk).reshape(-1)
  wp = data.view(R * C, B)[idx].contiguous().view(-1)
  esc = torch.full((G, _pp_V18S_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _pp_V18S_ESC_CAP:
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _pp_v18s_to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}







def _k3q_pen_base(p, w, x=None, cfg=None):
  T = p.shape[0]
  didx = _rowk_didx(p)
  if x is not None or cfg is not None or (not _pdl27_on(T, didx)):
    return _pdl27_pen_base(p, w, x, cfg)
  _rowk_chk(p, (T, _RK_HE), torch.bfloat16)
  _rowk_chk(w, (_RK_HE,), torch.bfloat16)
  x = torch.empty((T, _RK_HE), dtype=torch.bfloat16, device=p.device)
  C, NT = _rowk_pick(ROWK_K3_CFG, T)
  assert (C, NT) in _PDL27_K3, (C, NT)
  fn = _rowk_mod(didx).get('rowk_k3p_c%d_t%d' % (C, NT))
  _rowk_launch(fn, T * C, NT, 0, torch.cuda.current_stream(p.device).cuda_stream, (p.data_ptr(), w.data_ptr(), x.data_ptr()))
  return x

def pre_expert_norm(p, w, x=None, cfg=None):
  T = p.shape[0]
  if x is not None or cfg is not None or (not _k3q_on(T, _rowk_didx(p))):
    return _k3q_pen_base(p, w, x, cfg)
  _rowk_chk(p, (T, _RK_HE), torch.bfloat16)
  _rowk_chk(w, (_RK_HE,), torch.bfloat16)
  x = torch.empty((T, _RK_HE), dtype=torch.bfloat16, device=p.device)
  C, NT = _rowk_pick(ROWK_K3_CFG, T)
  fn = _rowk_mod(_rowk_didx(p)).get(_k3q_name(C, NT))
  sp = torch.cuda.current_stream(p.device).cuda_stream
  pool_i = _k3q_edges(sp)
  _rowk_launch(fn, T * C, NT, 0, sp, (p.data_ptr(), w.data_ptr(), x.data_ptr()))
  if pool_i is not None:
    _k3q_check(sp, pool_i)
  return x

def _pdl27_pen_base(p, w, x=None, cfg=None):
  T = p.shape[0]
  _rowk_chk(p, (T, _RK_HE), torch.bfloat16)
  _rowk_chk(w, (_RK_HE,), torch.bfloat16)
  if x is None:
    x = torch.empty((T, _RK_HE), dtype=torch.bfloat16, device=p.device)
  _rowk_chk(x, (T, _RK_HE), torch.bfloat16)
  if T == 0:
    return x
  C, NT = cfg if cfg is not None else _rowk_pick(ROWK_K3_CFG, T)
  fn = _rowk_mod(_rowk_didx(p)).get(_rowk_k3_name(C, NT))
  _rowk_launch(fn, T * C, NT, 0, torch.cuda.current_stream(p.device).cuda_stream, (p.data_ptr(), w.data_ptr(), x.data_ptr()))
  return x

@triton.jit
def _pre_expert_norm_f32(p_ptr, ld, w_ptr, out_ptr, H: tl.constexpr):
  row = tl.program_id(0).to(tl.int64)
  offs = tl.arange(0, H)
  x = tl.load(p_ptr + row * ld + offs).to(tl.bfloat16).to(tl.float32)
  rstd = tl.rsqrt(tl.sum(x * x, 0) / H + 1e-05)
  tl.store(out_ptr + row * H + offs, (x * rstd * tl.load(w_ptr + offs).to(tl.float32)).to(tl.bfloat16))

def prepare_router(weights, device=None, with_pooler_cat=False):
  router = weights['router']
  dev = router.device if device is None else torch.device(device)
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  st = {'w32': router.float().contiguous(), 'wf': _rt_pack_hilo(router.float()).contiguous(), 'bias': weights['router_bias'].float().contiguous(), 'counter': torch.zeros(4, dtype=torch.int32, device=dev), 'didx': didx, 'f32_cfg': dict(F32_CFG)}
  if with_pooler_cat:
    hi = router.to(torch.bfloat16)
    lo = (router.float() - hi.float()).to(torch.bfloat16)
    st['pool_cat'] = torch.cat([weights['pooler'].to(torch.bfloat16), hi, lo], 0).contiguous()
  for cfg in set(st['f32_cfg'].values()):
    _rt_mod(cfg, didx)
  torch.cuda.synchronize()
  return st

def prepare_rowk(device):
  didx = device.index if device.index is not None else torch.cuda.current_device()
  m = _rowk_mod(didx)
  for _, (C, NT, RA) in ROWK_K1_CFG:
    m.get(_rowk_k1_name(C, NT, RA, 0))
    m.get(_rowk_k1_name(C, NT, RA, 1))
  for _, (C, NT, RA) in ROWK_K2_CFG:
    m.get(_rowk_k2_name(C, NT, 1024, 0))
    m.get(_rowk_k2_name(C, NT, _RK_H, RA))
  for _, (C, NT) in ROWK_K3_CFG:
    m.get(_rowk_k3_name(C, NT))
  return m

def _qdm_ext():
  from torch.utils.cpp_extension import load_inline as _qdm_load_inline
  return _qdm_load_inline(name='muse_l2_demote2', cpp_sources=_QDM_CPP, cuda_sources=_QDM_CU, functions=['l2_demote_launch'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def _qdm_setup(weights):
  w = weights['qkv_gate']
  if not w.is_cuda or torch.cuda.get_device_capability(w.device) != (9, 0):
    return None
  src = _r8_rt_tt_v14_qkv_QKVBIG_CUDA
  if src.count(_QDM_PX_NORMAL) != 1:
    return None
  g = globals()
  try:
    g['_r8_rt_tt_v14_qkv_QKVBIG_CUDA'] = src.replace(_QDM_PX_NORMAL, _QDM_PX_LAST)
    s_el = _r8_rt_tt_v14_qkv_prepare_qkvbig({'qkv_gate': w})
  finally:
    g['_r8_rt_tt_v14_qkv_QKVBIG_CUDA'] = src
  s_base = _r8_rt_tt_v14_qkv_prepare_qkvbig({'qkv_gate': w})
  if 128 not in s_el.get('routes', {}) or 128 not in s_base.get('routes', {}):
    return None
  dm = _qdm_ext()
  gen = torch.Generator(device=w.device).manual_seed(9601)
  for rep in range(3):
    x = torch.randn((128, 8192), generator=gen, device=w.device)
    if rep == 1:
      x[:, ::131] *= 40.0
    x = x.to(torch.bfloat16)
    a = _r8_rt_tt_v14_qkv_run_qkvbig(x, 'qkv_gate', 2304, s_el)
    b = _r8_rt_tt_v14_qkv_run_qkvbig(x, 'qkv_gate', 2304, s_base)
    if a is None or b is None:
      return None
    if dm.l2_demote_launch(x.data_ptr(), x.numel() * 2, torch.cuda.current_stream().cuda_stream):
      return None
    torch.cuda.synchronize(w.device)
    if not torch.equal(a, b):
      return None
  del s_base
  torch.cuda.synchronize(w.device)
  return {'el': s_el, 'dm': dm}

def _r8_check(f, m, w, dev):
  g = torch.Generator().manual_seed(8 * m + w.shape[0])
  x = torch.randn((m, w.shape[1]), generator=g).to(device=dev, dtype=torch.bfloat16)
  y = f(x, w.shape[0])
  if y is None or tuple(y.shape) != (m, w.shape[0]) or y.dtype != torch.bfloat16:
    return False
  ref = torch.matmul(x, w.t()).float()
  y = y.float()
  if not bool(torch.isfinite(y).all()):
    return False
  return float((y - ref).norm() / ref.norm().clamp_min(1e-30)) < 0.005

def _r8_m128_build_ol(configs):
  for cfg in configs:
    bn, bk, st, pipe, pack, hint, *groups = cfg
    tw = groups[0] if groups else 1
    if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (0, 1, 2, 3)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
      raise ValueError(f'unsupported olayer configuration: {cfg}')
  source = _r8_m128_ol_source(configs)
  name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
  return load_inline(name, _r8_m128_OL_CPP, cuda_sources=source, functions=['ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)

def _r8_m128_ol_source(configs) -> str:
  ns = sorted({c[0] for c in configs})
  functions = []
  for n in ns:
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    functions.append(f'OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
  cases = '\n'.join((f"case {i}: return ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
  calls = '\n'.join((f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns))
  return _r8_m128_OL_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)


def _r8_m128_prepare_lt(weights):
  try:
    cuda_version = torch.version.cuda
    if cuda_version is None or int(cuda_version.split('.')[0]) < 13:
      return {'configs': {}}
    w0 = weights['qkv_gate']
    if not w0.is_cuda or torch.cuda.get_device_capability(w0.device) != (9, 0):
      return {'configs': {}}
    ext = _pp_tt_lt__lt_build()
    version = ext.version()
    if version != _pp_tt_lt__LT_H200_VERSION:
      return {'configs': {}, 'version': version}
    workspace = torch.empty(_pp_tt_lt__LT_WORKSPACE_BYTES, device=w0.device, dtype=torch.uint8)
    layers = sorted({layer for _, layer in _r8_M128_LT_CASES})
    st = {'ext': ext, 'version': version, 'context': ext.Context(workspace), 'configs': {}, 'weights': {l: weights[l].contiguous() for l in layers}, 'packed': {}, 'workspace': workspace}
    for m, layer in _r8_M128_LT_CASES:
      w = st['weights'][layer]
      if w.dtype != torch.bfloat16:
        continue
      layout, epilogue, config = _pp_tt_lt__LT_H200_FIXED[m, layer]
      plan = _pp_tt_lt__lt_plan(st, layer, m, layout, epilogue)
      index = plan.restore(list(config))
      if index < 0 or plan.metadata()[index][:9] != list(config):
        continue
      x = torch.zeros((m, w.shape[1]), device=w.device, dtype=torch.bfloat16)
      out = torch.empty((m, w.shape[0]), device=w.device, dtype=torch.bfloat16)
      if plan.run(x, out, index) == 0:
        st['configs'][m, layer] = (plan, index)
    torch.cuda.synchronize(w0.device)
    return st
  except Exception:
    return {'configs': {}}

def _r8_m128_prepare_o128(weights):
  try:
    weight = weights.get('o')
    if weight is None or not weight.is_cuda or weight.dtype != torch.bfloat16 or (tuple(weight.shape) != (8192, 1024)):
      return {}
    if torch.cuda.get_device_capability(weight.device) != (9, 0):
      return {}
    st = {'ext': _r8_m128_build_ol([_r8_M128_OL_CONFIG]), 'weight': _r8_m128_pack_ol(weight.contiguous())}
    x = torch.zeros((128, 1024), device=weight.device, dtype=torch.bfloat16)
    out = torch.empty((128, 8192), device=weight.device, dtype=torch.bfloat16)
    if st['ext'].ol_launch(0, x.data_ptr(), st['weight'].data_ptr(), out.data_ptr(), 128, torch.cuda.current_stream(weight.device).cuda_stream, 0):
      return {}
    torch.cuda.synchronize(weight.device)
    return st
  except Exception:
    return {}

def _r8_m128_prepare_o256(weights):
  try:
    weight = weights.get('o')
    if weight is None or not weight.is_cuda or weight.dtype != torch.bfloat16 or (tuple(weight.shape) != (8192, 1024)):
      return {}
    if torch.cuda.get_device_capability(weight.device) != (9, 0):
      return {}
    st = {'ext': _r8_m128_tune_build_rl([(256, 64, 5, 7, 1, 1, 1)]), 'weight': _r8_m128_tune_pack_weight(weight.contiguous(), 64)}
    x = torch.zeros((256, 1024), device=weight.device, dtype=torch.bfloat16)
    out = torch.empty((256, 8192), device=weight.device, dtype=torch.bfloat16)
    if st['ext'].rl_launch(0, x.data_ptr(), st['weight'].data_ptr(), out.data_ptr(), 256, torch.cuda.current_stream(weight.device).cuda_stream, 0):
      return {}
    torch.cuda.synchronize(weight.device)
    return st
  except Exception:
    return {}

def _r8_m128_run_o128(x, layer, n, state):
  if layer != 'o' or n != 8192 or (not state) or (x.ndim != 2) or (tuple(x.shape) != (128, 1024)):
    return None
  if x.dtype != torch.bfloat16 or not x.is_cuda or (not x.is_contiguous()) or x.data_ptr() % 16 or (x.device != state['weight'].device):
    return None
  output = torch.empty((128, 8192), device=x.device, dtype=torch.bfloat16)
  rc = state['ext'].ol_launch(0, x.data_ptr(), state['weight'].data_ptr(), output.data_ptr(), 128, torch.cuda.current_stream(x.device).cuda_stream, 0)
  if rc:
    return None
  return output

def _r8_m128_run_o256(x, layer, n, state):
  if layer != 'o' or n != 8192 or (not state) or (x.ndim != 2) or (tuple(x.shape) != (256, 1024)):
    return None
  if x.dtype != torch.bfloat16 or not x.is_cuda or (not x.is_contiguous()) or x.data_ptr() % 16 or (x.device != state['weight'].device):
    return None
  output = torch.empty((256, 8192), device=x.device, dtype=torch.bfloat16)
  rc = state['ext'].rl_launch(0, x.data_ptr(), state['weight'].data_ptr(), output.data_ptr(), 256, torch.cuda.current_stream(x.device).cuda_stream, 0)
  if rc:
    return None
  return output

def _r8_m128_tune_build_rl(configs):
  for cfg in configs:
    bn, bk, st, pipe, pack, hint, *groups = cfg
    tw = groups[0] if groups else 1
    if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (2, 3, 6, 7, 14, 15)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
      raise ValueError(f'unsupported rl configuration: {cfg}')
  _r8_m128_tune_source = _r8_m128_tune_rl_source(configs)
  name = 'rl_' + hashlib.sha256(_r8_m128_tune_source.encode()).hexdigest()[:12]
  return load_inline(name, _r8_m128_tune_RL_CPP, cuda_sources=_r8_m128_tune_source, functions=['rl_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)

def _r8_m128_tune_pack_weight(w: torch.Tensor, rows: int) -> torch.Tensor:
  n, k = w.shape
  col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7) * 8
  return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(-1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()

def _r8_m128_tune_rl_source(configs) -> str:
  ns = sorted({c[0] for c in configs})
  functions = []
  for n in ns:
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    functions.append(f'OD void rl_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
  cases = '\n'.join((f"case {i}: return rl_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
  calls = '\n'.join((f'if constexpr(BN=={n}) rl_mma{n}(a,aw,ax);' for n in ns))
  return _r8_m128_tune_RL_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def _r8_routes(rt):
  cand = {}
  s = rt.get('mt')
  if s and s.get('plans', {}).get('o') is not None:
    cand['o', 16] = lambda x, n, s=s: _r8_rt_mt_run_m16trace(x, 'o', n, s)
  s = rt.get('o32')
  if s and s.get('enabled'):
    cand['o', 32] = lambda x, n, s=s: _r8_run_o32(x, n, s)
  s = rt.get('o128')
  if s:
    cand['o', 128] = lambda x, n, s=s: _r8_m128_run_o128(x, 'o', n, s)
  s = rt.get('o256')
  if s:
    cand['o', 256] = lambda x, n, s=s: _r8_m128_run_o256(x, 'o', n, s)
  s = rt.get('q128')
  if s:
    for m in s.get('routes', {}):
      cand['qkv_gate', m] = lambda x, n, s=s: _r8_rt_tt_v14_qkv_run_qkvbig(x, 'qkv_gate', n, s)
  s = rt.get('lt')
  if s:
    for m, layer in s.get('configs', {}):
      if (layer, m) not in cand:
        cand[layer, m] = lambda x, n, layer=layer, s=s: _pp_tt_lt_run_cublaslt(x, layer, n, s)
  return cand

def _r8_rt_b2o_build_olayer(configs):
  for cfg in configs:
    bn, bk, st, pipe, pack, hint, *groups = cfg
    tw = groups[0] if groups else 1
    if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (0, 1, 2, 3)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
      raise ValueError(f'unsupported olayer configuration: {cfg}')
  source = _r8_rt_b2o_olayer_source(configs)
  name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
  return load_inline(name, _r8_rt_b2o_OLAYER_CPP, cuda_sources=source, functions=['r3_o32_o_direct_a_ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)

def _r8_rt_b2o_olayer_source(configs) -> str:
  ns = sorted({c[0] for c in configs})
  functions = []
  for n in ns:
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    functions.append(f'OD void r3_o32_o_direct_a_ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
  cases = '\n'.join((f"case {i}: return r3_o32_o_direct_a_ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
  calls = '\n'.join((f'if constexpr(BN=={n}) r3_o32_o_direct_a_ol_mma{n}(a,aw,ax);' for n in ns))
  return _r8_rt_b2o_OLAYER_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)


def _r8_rt_b2o_prepare_olayer_candidates(weights, configs) -> dict:
  weight = weights['o'].contiguous()
  return {'enabled': True, 'ext': _r8_rt_b2o_build_olayer(configs), 'configs': configs, 'weight': weight, 'packed': _r8_rt_b2o_pack_olayer(weight) if any((c[4] == 1 for c in configs)) else None, 'tiled32': weight.reshape(256, 32, 16, 64).permute(0, 2, 1, 3).contiguous() if any((c[4] == 2 for c in configs)) else None}

def _r8_rt_b2o_run_olayer_candidate(x, st, index) -> torch.Tensor:
  pack = st['configs'][index][4]
  weight = st['tiled32'] if pack == 2 else st['packed'] if pack == 1 else st['weight']
  out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
  rc = st['ext'].r3_o32_o_direct_a_ol_launch(index, x.data_ptr(), weight.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, 0)
  if rc:
    raise RuntimeError(f"olayer launch failed: {rc}, config={st['configs'][index]}")
  return out

def _r8_rt_mt__launch(fn, index, plan, x, out, query=0) -> int:
  return fn(index, plan['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), plan['esc'].data_ptr(), x.shape[0], plan['rows'], plan['k'], *plan['cfg'], plan['t01'], plan['u01'], torch.cuda.current_stream().cuda_stream, query)

def _r8_rt_mt__onehot(fn, index, plan, weight) -> bool:
  x = torch.zeros((16, plan['k']), device=weight.device, dtype=torch.bfloat16)
  out = torch.empty((16, plan['rows']), device=weight.device, dtype=torch.bfloat16)
  ids = torch.arange(16, device=weight.device)
  for column in range(0, plan['k'], 16):
    x.zero_()
    x[ids, column + ids] = 1
    if _r8_rt_mt__launch(fn, index, plan, x, out):
      return False
    if not torch.equal(out, weight[:, column:column + 16].t()):
      return False
  return True

def _r8_rt_mt_prepare_m16trace(weights) -> dict:
  state = {'plans': {}}
  for layer, route in _r8_rt_mt_M16TRACE_ROUTES.items():
    weight = weights.get(layer)
    if weight is None or not weight.is_cuda or weight.dtype != torch.bfloat16:
      continue
    if weight.ndim != 2 or tuple(weight.shape) != (route['rows'], route['k']):
      continue
    if torch.cuda.get_device_capability(weight.device) != (9, 0):
      continue
    cpp, cuda, name = _r8_rt_mt_M16TRACE_SOURCES[layer]
    ext = load_inline(name, cpp, cuda_sources=cuda, functions=[name], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    fn = getattr(ext, name)
    for index, fmt in enumerate((1, 0)):
      pk = _r8_rt_mt_wp0_pack_format(weight, fmt, decode=route['decode'])
      if pk is None:
        continue
      sp = _r8_rt_mt_wp0_stream(pk, 1, *route['cfg'])
      if sp is None:
        continue
      plan = dict(sp, **route, fn=fn, index=index)
      x = torch.empty((16, route['k']), device=weight.device, dtype=torch.bfloat16)
      out = torch.empty((16, route['rows']), device=weight.device, dtype=torch.bfloat16)
      attr = _r8_rt_mt__launch(fn, index, plan, x, out, 2)
      if attr < 0 or attr % 1000:
        continue
      if not _r8_rt_mt__onehot(fn, index, plan, weight):
        continue
      state['plans'][layer] = plan
      break
  return state

def _r8_rt_mt_run_m16trace(x, layer, n, state) -> torch.Tensor | None:
  if x.ndim != 2 or x.shape[0] != 16 or (not x.is_cuda) or (x.dtype != torch.bfloat16) or (not x.is_contiguous()):
    return None
  plan = state['plans'].get(layer)
  if plan is None or n != plan['rows'] or x.shape[1] != plan['k']:
    return None
  if x.device != plan['wp'].device or x.data_ptr() % 16:
    return None
  out = torch.empty((16, n), device=x.device, dtype=torch.bfloat16)
  rc = _r8_rt_mt__launch(plan['fn'], plan['index'], plan, x, out)
  if rc:
    raise RuntimeError(f'm16trace launch failed: {rc}')
  return out


def _r8_rt_mt_wp0_c12_bytes(v, decode=0):
  r, c = v.shape[:2]
  dev = v.device
  lo = v & 255
  sign = v >> 15
  eh = v >> 8 & 127
  hist = torch.bincount(eh.flatten(), minlength=128).cpu()
  window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(window.argmax())
  d = eh - base
  inwin = (d >= 0) & (d < 8)
  d = torch.where(inwin, d, torch.zeros_like(d))
  nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
  pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else _r8_rt_mt_W0_DC2_SIGN_POS, device=dev).long()
  code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
  code = _r8_rt_mt_wp0_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
  lo8 = lo.to(torch.uint8)
  data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
  er, ec, el, ev = (~inwin).nonzero().unbind(1)
  xor7 = eh[er, ec, el, ev] ^ base
  return (data, base, (er, ec, el, ev, xor7))

def _r8_rt_mt_wp0_c12_unpack(data, base, esc, decode=0):
  r, c = data.shape[:2]
  dev = data.device
  p = data.view(r, c, 3, 32, 16)
  lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
  code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
  nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (torch.arange(8, device=dev) * 4).long()
  pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else _r8_rt_mt_W0_DC2_SIGN_POS, device=dev).long()
  d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
  sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
  val = (sg << 15 | base + d << 8).to(torch.int32) | lo
  er, ec, el, ev, xor7 = esc
  val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
  return val



def _r8_rt_mt_wp0_stream(pk, rt, wr, wk, ku, s):
  data = pk['data']
  R, C, B = data.shape
  geo = _r8_rt_mt_wp0_geometry(R, C, rt, wr, wk, ku, s)
  if geo is None:
    return None
  gx, nw, G = geo
  dev = data.device
  si = torch.arange(ku, device=dev).view(ku, 1, 1)
  gw = torch.arange(G, device=dev).view(1, G, 1)
  j = torch.arange(rt, device=dev).view(1, 1, rt)
  cta, warp = (gw // nw, gw % nw)
  by, bx = (cta // gx, cta % gx)
  wri, wki = (warp % wr, warp // wr)
  tile = (bx * wr + wri) * rt + j
  chunk = (by * wk + wki) * ku + si
  idx = (tile * C + chunk).reshape(-1)
  wp = data.view(R * C, B)[idx].contiguous().view(-1)
  esc = torch.full((G, _r8_rt_mt_W0_DC2_ESC_CAP), -1, dtype=torch.int32, device=dev)
  if pk['esc'] is not None and pk['esc'][0].numel():
    er, ec, el, ev, x7, half = pk['esc']
    bx_e, rem = (er // (wr * rt), er % (wr * rt))
    wr_e, j_e = (rem // rt, rem % rt)
    by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
    wk_e, s_e = (rem2 // ku, rem2 % ku)
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    seq = s_e * rt + j_e
    if int(seq.max()) >= (1 << 14) - 1:
      return None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > _r8_rt_mt_W0_DC2_ESC_CAP:
      return None
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = (g_e[order], seq[order])
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _r8_rt_mt_wp0_to_i32(entry)
  return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}





def _r8_rt_tt_v14_qkv_build_qkv(configs, profile=False):
  ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
  source = _r8_rt_tt_v14_qkv_QKVBIG_CUDA.replace('@@MMA@@', '\n'.join((_r8_rt_tt_v14_qkv_qbig_mma(n) for n in ns)))
  source = source.replace('@@CALL@@', ' '.join((f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns)))
  source = source.replace('@@SWAP@@', ' '.join((f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns)))
  source = source.replace('@@CASES@@', '\n'.join((f"case {i}: return qb_launch_t<{','.join(map(str, c))},{str(profile).lower()}>(w,x,out,m,stream,query,stats);" for i, c in enumerate(configs))))
  digest = hashlib.sha256(source.encode()).hexdigest()[:16]
  namespace = 'qb_' + digest
  begin = source.index('#define QD')
  args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
  source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
  cpp = (_cuda_pybind_header + '''int qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);''')
  return load_inline('qbig_' + hashlib.sha256(source.encode()).hexdigest()[:16], cpp, cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])

def _r8_rt_tt_v14_qkv_prepare_qbig_candidates(weights, configs, profile=False):
  w = weights['qkv_gate']
  return {'ext': _r8_rt_tt_v14_qkv_build_qkv(configs, profile), 'configs': list(configs), 'packed': {(g, kt): _r8_rt_tt_v14_qkv_qbig_pack(w, g, kt) for g, kt in {(c[1], 2 if c[5] & 32 else 1) for c in configs}}, 'device': w.device}

def _r8_rt_tt_v14_qkv_prepare_qkvbig(weights: dict) -> dict:
  w = weights.get('qkv_gate')
  if w is None or w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or (not w.is_cuda):
    return {'routes': {}}
  if torch.cuda.get_device_capability(w.device) != (9, 0):
    return {'routes': {}}
  if not _r8_rt_tt_v14_qkv_ENABLED_ROUTES:
    return {'routes': {}}
  state = _r8_rt_tt_v14_qkv_prepare_qbig_candidates(weights, _r8_rt_tt_v14_qkv_EXPERIMENT_CONFIGS)
  state['routes'] = dict(_r8_rt_tt_v14_qkv_ENABLED_ROUTES)
  for m, index in state['routes'].items():
    x = torch.zeros((m, 8192), device=w.device, dtype=torch.bfloat16)
    _r8_rt_tt_v14_qkv_run_qbig_candidate(x, state, index)
  torch.cuda.synchronize(w.device)
  return state

def _r8_rt_tt_v14_qkv_qbig_pack(w, groups, kt=1):
  rows = (2304 + groups - 1) // groups
  if kt == 2:
    return w.view(groups, rows, 128, 64).permute(0, 2, 1, 3).contiguous().reshape(-1, 64)
  if 2304 % groups == 0:
    return w.contiguous()
  out = torch.zeros((groups, rows, 8192), dtype=torch.bfloat16, device=w.device)
  for g in range(groups):
    lo, hi = (g * 2304 // groups, (g + 1) * 2304 // groups)
    out[g, :hi - lo].copy_(w[lo:hi])
  return out.reshape(-1, 8192)

def _r8_rt_tt_v14_qkv_run_qbig_candidate(x, st, index, stats=None, query=0):
  out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
  cfg = st['configs'][index]
  rc = st['ext'].qb_launch(index, st['packed'][cfg[1], 2 if cfg[5] & 32 else 1].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query, stats.data_ptr() if stats is not None else 0)
  if query:
    return rc
  if rc:
    raise RuntimeError(f'qkv launch {cfg} failed: {rc}')
  return out

def _r8_rt_tt_v14_qkv_run_qkvbig(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
  if layer != 'qkv_gate' or n != 2304 or x.ndim != 2 or (x.shape[1] != 8192):
    return None
  index = st.get('routes', {}).get(x.shape[0])
  if index is None or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
    return None
  if x.device != st['device'] or x.data_ptr() % 16:
    return None
  return _r8_rt_tt_v14_qkv_run_qbig_candidate(x, st, index)

def _r8_run_o32(x, n, s):
  if n != 8192 or x.shape[0] != 32 or x.shape[1] != 1024 or (x.device != s['weight'].device):
    return None
  return _r8_rt_b2o_run_olayer_candidate(x, s, 0)

def _repack(w, sf, kind, lut):
  E, R, K2 = w.shape
  K = K2 * 2
  dev = w.device
  codes = _unpack_codes(w).view(E, R, K // 16, 16)
  mag = sf & 127
  neg = sf >> 7 != 0
  codes = torch.where((mag == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
  codes = codes ^ neg.unsqueeze(-1).to(torch.uint8) * 8
  codes = codes.view(E, R, K)
  smap = lut[mag.long()]
  if kind == 'w13':
    T = R // 16
    tau = torch.arange(T, device=dev)[:, None] * 8 + torch.arange(8, device=dev)[None, :]
    rowA = tau
    rowB = tau + R // 2
  else:
    T = R // 16
    tau = torch.arange(T, device=dev)[:, None] * 16 + torch.arange(8, device=dev)[None, :]
    rowA = tau
    rowB = tau + 8
  CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
  CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
  word = torch.zeros((E, T, 8, 64, 4, 4), dtype=torch.int32, device=dev)
  for p in range(4):
    src = CA if p % 2 == 0 else CB
    hi = p // 2
    for h in range(2):
      c = src[..., hi, h].to(torch.int32)
      for b, pos in zip((3, 2, 1, 0), POS[p][h]):
        word |= (c >> b & 1) << pos
  out_w = word.permute(0, 1, 3, 2, 4, 5).contiguous()
  SA = smap[:, rowA.reshape(-1)].view(E, T, 8, 64, 4)
  SBb = smap[:, rowB.reshape(-1)].view(E, T, 8, 64, 4)
  sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 8, 8, 4, 2)
  out_s = sc.permute(0, 1, 3, 2, 5, 4, 6).contiguous()
  return (out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 8, 32, 16))

def _residual_coefficients(gate):
  w = gate.float() / 0.3
  beta = torch.sigmoid(w)
  alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=0.001))
  return (alpha.contiguous(), beta.contiguous())

def _rk50_launch(fn, grid, block, smem, stream_ptr, args, didx):
  ok = _RK50_PDL.get(didx)
  if ok is None:
    ok = _RK50_PDL[didx] = bool(_mx_pdl_capable(didx))
  if not ok:
    return _rowk_launch(fn, grid, block, smem, stream_ptr, args)
  cfg = cu.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
  cfg.sharedMemBytes = smem
  cfg.hStream = cu.CUstream(stream_ptr)
  attr = cu.CUlaunchAttribute()
  attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  attr.value.programmaticStreamSerializationAllowed = 1
  cfg.attrs = [attr]
  cfg.numAttrs = 1
  vals = tuple((int(a) for a in args))
  types = tuple((ctypes.c_void_p for _ in args))
  err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), (vals, types), 0)
  if err != cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(f'cuLaunchKernelEx(rowk pdl) failed: {err}')

def _rk50_trig(line, body):
  return _lpp_patch(line, ') { %s<' % body, ') { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); %s<' % body, 'rowk_trig_' + body)

def router_route_from_cat(pc, st, T, off=4096):
  dev = pc.device
  ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
  tw = torch.empty((T, 8), dtype=torch.float32, device=dev)
  mod = _rt_mod(st['f32_cfg'][1], st['didx'])
  fn = _rrcf_fn(mod, 'route_rows_cat' if _RRCF[0] and _RRCF_OK[0] else 'route_rows_cat_base')
  _rt_launch(fn, (T + 7) // 8, 256, 0, torch.cuda.current_stream().cuda_stream, (pc.data_ptr(), np.int32(pc.stride(0)), np.int32(off), np.int32(T), st['bias'].data_ptr(), ids.data_ptr(), tw.data_ptr()))
  return (ids, tw)

def _rowk_chk(t, shape, dtype):
  assert t.is_cuda and t.dtype == dtype and (tuple(t.shape) == tuple(shape)) and t.is_contiguous(), (tuple(t.shape), t.dtype, shape, dtype)

def _rowk_cl(C):
  return '__cluster_dims__(%d, 1, 1) ' % C if C > 1 else ''

def _rowk_didx(t):
  return t.device.index if t.device.index is not None else torch.cuda.current_device()

def _rk50_i1(C, NT, RA, W32):
  return 'extern "C" __global__ void %s__launch_bounds__(%d) %s(const u16* a, const float* s, const float* al, const float* be, const u16* w, float* s1, u16* h, float* h32) { k1_body<%d, %d, %d, %d>(a, s, al, be, w, s1, h, h32); }\n' % (_rowk_cl(C), NT, _rowk_k1_name(C, NT, RA, W32), C, NT, RA, W32)

def _rowk_inst_k1(C, NT, RA, W32):
  return _rk50_trig(_rk50_i1(C, NT, RA, W32), 'k1_body')

def _rk50_i2(C, NT, NCV, RA):
  return 'extern "C" __global__ void %s__launch_bounds__(%d) %s(const u16* f, const float* s, const float* al, const float* be, const u16* wp, const u16* wn, float* s2, u16* o) { k2_body<%d, %d, %d, %d>(f, s, al, be, wp, wn, s2, o); }\n' % (_rowk_cl(C), NT, _rowk_k2_name(C, NT, NCV, RA), C, NT, NCV, RA)

def _rowk_inst_k2(C, NT, NCV, RA):
  return _rk50_trig(_rk50_i2(C, NT, NCV, RA), 'k2_body')

def _rk50_i3(C, NT):
  return 'extern "C" __global__ void %s__launch_bounds__(%d) %s(const u16* p, const u16* w, u16* x) { k3_body<%d, %d>(p, w, x); }\n' % (_rowk_cl(C), NT, _rowk_k3_name(C, NT), C, NT)

def _rowk_inst_k3(C, NT):
  return _rk50_trig(_rk50_i3(C, NT), 'k3_body')

def _rowk_insts(extra=()):
  seen, out = (set(), [])

  def add(line):
    if line not in seen:
      seen.add(line)
      out.append(line)
  for _, (C, NT, RA) in ROWK_K1_CFG:
    for w32 in (0, 1):
      add(_rowk_inst_k1(C, NT, RA, w32))
  for _, (C, NT, RA) in ROWK_K2_CFG:
    add(_rowk_inst_k2(C, NT, 1024, 0))
    add(_rowk_inst_k2(C, NT, _RK_H, RA))
  for _, (C, NT) in ROWK_K3_CFG:
    add(_rowk_inst_k3(C, NT))
  for line in extra:
    add(line)
  return out

def _rowk_k1_name(C, NT, RA, W32):
  return 'rowk_k1_c%d_t%d_r%d_w%d' % (C, NT, RA, W32)

def _rowk_k2_name(C, NT, NCV, RA):
  return 'rowk_k2_c%d_t%d_n%d_r%d' % (C, NT, NCV, RA)

def _rowk_k3_name(C, NT):
  return 'rowk_k3_c%d_t%d' % (C, NT)

def _rowk_launch(fn, grid, block, smem, stream_ptr, args):
  cfg = cu.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
  cfg.sharedMemBytes = smem
  cfg.hStream = cu.CUstream(stream_ptr)
  vals = tuple((int(a) for a in args))
  types = tuple((ctypes.c_void_p for _ in args))
  err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), (vals, types), 0)
  if err != cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(f'cuLaunchKernelEx failed: {err}')

def _rowk_mod(didx):
  m = _ROWK.get(didx)
  if m is None:
    m = _RowkMod(ROWK_HEAD + ''.join(_rowk_insts(ROWK_EXTRA_INSTS)), didx)
    _ROWK[didx] = m
  return m

def _rowk_pick(table, T):
  for tmax, cfg in table:
    if T <= tmax:
      return cfg
  return table[-1][1]

def _rrcf_fn(mod, name):
  fn = mod.fns.get(name)
  if fn is None:
    fn = mod.fns[name] = mod.module.get_function(name)
  return fn

def _rt_launch(fn, grid, block, smem, stream_ptr, args, check=True):
  cfg = cu.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
  cfg.sharedMemBytes = smem
  cfg.hStream = cu.CUstream(stream_ptr)
  vals, types = ([], [])
  for a in args:
    if isinstance(a, np.uint64):
      vals.append(int(a))
      types.append(ctypes.c_uint64)
    elif isinstance(a, np.integer):
      vals.append(int(a))
      types.append(ctypes.c_int)
    else:
      vals.append(int(a))
      types.append(ctypes.c_void_p)
  err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), (tuple(vals), tuple(types)), 0)
  if err != cu.CUresult.CUDA_SUCCESS:
    if check:
      raise RuntimeError(f'cuLaunchKernelEx failed: {err}')
    return False
  return True

def _rt_mod(f32_cfg, dev_index):
  key = (dev_index, tuple(f32_cfg))
  m = _RT_MODS.get(key)
  if m is None:
    m = _RouterMod(tuple(f32_cfg), dev_index)
    _RT_MODS[key] = m
  return m

def _rt_pack_hilo(router):
  hi = router.to(torch.bfloat16)
  lo = (router.float() - hi.float()).to(torch.bfloat16)
  planes = []
  for p in (hi, lo):
    v = p.contiguous().view(16, 2, 8, 256, 4, 2, 2, 2)
    planes.append(v.permute(0, 3, 5, 2, 4, 6, 1, 7))
  st = torch.stack(planes, dim=2)
  return st.contiguous().view(torch.int32).view(16, 256, 2, 2, 32, 4)

def _s6_pack(s, gs):
  e = s.shape[0]
  si = s.reshape(e, -1, 8, 32, 16).to(torch.int32)
  lo = si.reshape(e, -1).amin(1)
  hi = si.reshape(e, -1).amax(1)
  if bool((hi - lo > 63).any()):
    return None
  delta = si - lo[:, None, None, None, None]
  words = torch.zeros((*si.shape[:-1], 3), dtype=torch.int32, device=s.device)
  for j in range(16):
    bit = j * 6
    w = bit // 32
    b = bit % 32
    words[..., w] |= delta[..., j] << b
    if b > 26:
      words[..., w + 1] |= delta[..., j] >> 32 - b
  packed = words.transpose(-1, -2).contiguous()
  gb = torch.empty((e, 2), dtype=torch.float32, device=s.device)
  gb[:, 0] = gs
  gb.view(torch.int32)[:, 1] = lo
  return (packed, gb)

def _sbdhl_fn(didx):
  key = (didx, _SBDHL_PAD)
  if key in _SBDHL_MODS:
    return _SBDHL_MODS[key]
  err, mod = _m7_cu.cuModuleLoadData(_m7_compile_cubin_nvrtc(_SBDHL_SRC))
  if err != _m7_cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(err)
  err, fn = _m7_cu.cuModuleGetFunction(mod, b'sbdh_layer')
  if err != _m7_cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(err)
  smem = max(22928, _SBDHL_PAD)
  attr = _m7_cu.CUfunction_attribute
  for a, value in ((attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem), (attr.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)):
    err, = _m7_cu.cuFuncSetAttribute(fn, a, value)
    if err != _m7_cu.CUresult.CUDA_SUCCESS:
      raise RuntimeError(err)
  cfg = _m7_cu.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (32, 1, 1)
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (128, 1, 1)
  cfg.sharedMemBytes = smem
  at = _m7_cu.CUlaunchAttribute()
  at.id = _m7_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
  at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = (16, 1, 1)
  cfg.attrs, cfg.numAttrs = ([at], 1)
  err, active = _m7_cu.cuOccupancyMaxActiveClusters(fn, cfg)
  result = (mod, _m7_Fn(int(fn)), smem, int(active)) if err == _m7_cu.CUresult.CUDA_SUCCESS and int(active) >= 2 else False
  _SBDHL_MODS[key] = result
  return result

def _sbkv_launch(fn, grid, cluster, block, smem, stream_ptr, args, balance):
  vals, types = ([], [])
  for a in args:
    if isinstance(a, float):
      vals.append(a)
      types.append(ctypes.c_float)
    elif isinstance(a, int):
      vals.append(a)
      types.append(ctypes.c_int)
    else:
      vals.append(a.data_ptr())
      types.append(ctypes.c_void_p)
  cfg = _m7_cu.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
  cfg.sharedMemBytes = smem
  cfg.hStream = _m7_cu.CUstream(stream_ptr)
  at = _m7_cu.CUlaunchAttribute()
  at.id = _m7_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
  at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = (cluster, 1, 1)
  attrs = [at]
  if balance:
    hint = _m7_cu.CUlaunchAttribute()
    hint.id = _m7_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
    hint.value.clusterSchedulingPolicyPreference = _m7_cu.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
    attrs.append(hint)
  pdl = _m7_cu.CUlaunchAttribute()
  pdl.id = _m7_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  pdl.value.programmaticStreamSerializationAllowed = 1
  attrs.append(pdl)
  cfg.attrs = attrs
  cfg.numAttrs = len(attrs)
  err, = _m7_cu.cuLaunchKernelEx(cfg, _m7_cu.CUfunction(fn.ptr), (tuple(vals), tuple(types)), 0)
  if err != _m7_cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError('cuLaunchKernelEx(%s pdl) failed: %s' % ('sbv' if balance else 'sbd', err))

def _sbw_build(didx, tpc, pad, defs):
  key = (didx, tpc, pad, defs)
  f = _SBW_MODS.get(key)
  if f is not None:
    return f
  f = False
  try:
    assert tpc in (2, 4), 'sbw: TPC must be 2 or 4'
    src = '#define TPC %d\n%s\n' % (tpc, defs) + _SBW_SRC
    err, mod = _m7_cu.cuModuleLoadData(_m7_compile_cubin_nvrtc(src))
    assert err == _m7_cu.CUresult.CUDA_SUCCESS, err
    err, fn = _m7_cu.cuModuleGetFunction(mod, b'sbw')
    assert err == _m7_cu.CUresult.CUDA_SUCCESS, err
    err, dp, _ = _m7_cu.cuModuleGetGlobal(mod, b'sbw_smem_bytes')
    assert err == _m7_cu.CUresult.CUDA_SUCCESS, err
    buf = bytearray(4)
    err, = _m7_cu.cuMemcpyDtoH(buf, dp, 4)
    assert err == _m7_cu.CUresult.CUDA_SUCCESS, err
    smem = max(int.from_bytes(buf, 'little'), pad)
    A = _m7_cu.CUfunction_attribute
    for attr, val in ((A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem), (A.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)):
      err, = _m7_cu.cuFuncSetAttribute(fn, attr, val)
      assert err == _m7_cu.CUresult.CUDA_SUCCESS, err
    cfg = _m7_cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (16, 1, 1)
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (288, 1, 1)
    cfg.sharedMemBytes = smem
    at = _m7_cu.CUlaunchAttribute()
    at.id = _m7_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = (16, 1, 1)
    cfg.attrs = [at]
    cfg.numAttrs = 1
    err, n = _m7_cu.cuOccupancyMaxActiveClusters(fn, cfg)
    assert err == _m7_cu.CUresult.CUDA_SUCCESS and int(n) >= 1, ('sbw occupancy', err, n)
    f = (mod, _m7_Fn(int(fn)), smem, 2 * (8 // tpc) * 16, int(n))
  except Exception as e:
    _SBW_FAIL[key] = repr(e)[:300]
    f = False
  _SBW_MODS[key] = f
  return f

def _sbw_fn(didx):
  tpc, pad, defs = (_SBW_TPC[0], _SBW_PAD[0], _SBW_DEFS[0])
  if tpc == 0:
    f = _sbw_build(didx, 2, pad, defs)
    if not (f and f[4] >= 8):
      f = _sbw_build(didx, 4, pad, defs)
    if didx not in _SBW_AUTO:
      _SBW_AUTO[didx] = (f[3] // 32 if f else 0, f[4] if f else 0)
      print('SBW auto: TPC %d (16-CTA clusters co-resident at %d B smem: %d); fail %s' % (8 // max(_SBW_AUTO[didx][0], 1) if f else 0, pad, _SBW_AUTO[didx][1], dict(_SBW_FAIL)), flush=True)
    return f
  return _sbw_build(didx, tpc, pad, defs)

def _scale_lut(device):
  lut = np.zeros(128, dtype=np.uint8)
  for b in range(128):
    if b >= 8:
      lut[b] = b + 16
    elif b == 0:
      lut[b] = 0
    else:
      v = float(b) * 2.0 ** 109
      f = struct.unpack('<I', struct.pack('<f', v))[0] >> 16
      d = f - 30208
      assert d >= 0 and d % 16 == 0 and (d // 16 < 256), (b, f)
      lut[b] = d // 16
  return torch.from_numpy(lut).to(device)

def _sf60hyb_kind(lo, hi, b0):
  assert 0 <= b0 <= 255 and lo == b0 and (lo <= hi <= 255), ('SF60HYB bounds/base', lo, hi, b0)
  ba = (b0 - 32) // 64 * 64 + 32
  return 3 if 0 <= lo - ba and hi - ba <= 60 else 0

def _sf60hyb_source(src):
  old = '      const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;\n      const u32 sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);'
  new = '''      u32 sgp;
      constexpr int kind=(MODE==1?SF60HYB_KIND1:SF60HYB_KIND2);
      if constexpr(kind==2) {
        const u32 spread=(q&0x00000fffu)*0x4010u;
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        asm volatile("lop3.b32 %0,%1,0x03f003f0,%2,0xea;" : "=r"(sgp) : "r"(spread),"r"(bias));
      } else if constexpr(kind==3) {
        constexpr int b0=PHASE_BASE(MODE);
        constexpr int ba=((b0+32)/64)*64-32;
        constexpr u32 dd=(u32)(b0-ba);
        const u32 q12=q&0x00000fffu;
        const u32 bias=(ba*16u+0x7600u)*0x10001u;
        const u32 carrybias=dd*65u*0x4010u;
        u32 spread;
        asm volatile("mad.lo.u32 %0,%1,0x4010,%2;" : "=r"(spread) : "r"(q12),"r"(carrybias));
        asm volatile("lop3.b32 %0,%1,0x03f003f0,%2,0xea;" : "=r"(sgp) : "r"(spread),"r"(bias));
      } else if constexpr(kind==1) {
        const u32 spread=((q&0x00000fffu)*0x4010u)&0x03f003f0u;
        sgp=spread+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      } else {
        const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
        sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      }'''
  assert src.count(old) == 2, ('SF60HYB scale anchor', src.count(old))
  return src.replace(old, new)

def _st1_module(didx, kn):
  m = _ST1_MODS.get((didx, kn))
  if m is None:
    m = _ST1_MODS[didx, kn] = _St1Mod(didx, _st1_source(kn))
  return m

def _st1_setup(st):
  t0 = _st1_time.time()
  st['_st1_kn'] = None
  if not _ST1_ON:
    return
  try:
    assert st.get('_fold1_on') and st.get('_f1') is not None, 'FOLD1 off'
    assert tuple(st['_f1']['cur'])[6] == 1, 'fold1 acq knob'
    dev = st['_f1']['rflag'].device
    kn = _ST1_DEFAULT
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    _st1_module(didx, kn)
    st['_st1_kn'] = kn
    _ST1_INFO['validation'] = 'not run; official validation required'
    _ST1_INFO['default'] = dict(zip(_ST1_NAMES, kn))
  except Exception as e:
    _ST1_INFO['error'] = repr(e)[:400]
    st['_st1_kn'] = None
  _ST1_INFO['secs'] = round(_st1_time.time() - t0, 1)
  print('ST1 %s %s' % ('on' if st['_st1_kn'] else 'OFF', _ST1_INFO), flush=True)

def _unpack_codes(w):
  lo = w & 15
  hi = w >> 4
  return torch.stack((lo, hi), dim=-1).flatten(-2)

def _upc_launch(fn, grid, block, stream_ptr, args, cluster=2):
  vals, types = ([], [])
  for a in args:
    if isinstance(a, np.integer):
      vals.append(int(a))
      types.append(ctypes.c_int)
    else:
      vals.append(int(a))
      types.append(ctypes.c_void_p)
  cfg = _c43_cu.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
  cfg.sharedMemBytes = _UPC_DSMEM
  cfg.hStream = _c43_cu.CUstream(stream_ptr)
  a0 = _c43_cu.CUlaunchAttribute()
  a0.id = _c43_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  a0.value.programmaticStreamSerializationAllowed = 1
  attrs = [a0]
  if cluster > 1:
    a1 = _c43_cu.CUlaunchAttribute()
    a1.id = _c43_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = (cluster, 1, 1)
    attrs.append(a1)
  cfg.attrs = attrs
  cfg.numAttrs = len(attrs)
  err, = _c43_cu.cuLaunchKernelEx(cfg, _c43_cu.CUfunction(fn.ptr), (tuple(vals), tuple(types)), 0)
  if err != _c43_cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(f'upc launch failed: {err}')

def _upc_set_smem(fn, nbytes=None):
  err, = _c43_cu.cuFuncSetAttribute(_c43_cu.CUfunction(fn.ptr), _c43_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _UPC_DSMEM if nbytes is None else nbytes)
  if err != _c43_cu.CUresult.CUDA_SUCCESS:
    raise RuntimeError(f'upc cuFuncSetAttribute failed: {err}')

def _vjr_build(builds, extra=(), arch=None):
  from torch.utils.cpp_extension import load_inline
  f1, f8, m1, m8 = builds
  if arch is None:
    major, minor = torch.cuda.get_device_capability()
    arch = f'{major}{minor}' + ('a' if major >= 9 else '')
  tag = 'f%d%d_m%x_%x' % (f1, f8, m1, m8) + ''.join(('_' + x.replace('-D', '').replace('=', '') for x in extra))
  return load_inline(name=f'vjr_attn_v298_{tag}_{arch}', cpp_sources=_VJR_CPP, cuda_sources=''.join((_src_vjr_build, _src_vjr_build_d5c2, _src_vjr_build_540a, _src_vjr_build_5672, _src_vjr_build_5127, _src_vjr_build_3794, _src_spin_fail, _src_vjr_build_d680, _src_vjr_build_2dcd, _src_smem_u32, _src_cp_async16_pred, _src_cp_async4, _src_cp_commit, _src_mbar_init, _src_mbar_fence_init, _src_mbar_wait, _src_mbar_init_n, _src_mbar_arrive, _src_mbar_wait_full, _src_cp_async_mbar_arrive, _src_bulk_load, _src_tma_load_1d, _src_cp_async16_zero, _src_bar_arrive_n, _src_csync, _src_ex2, _src_cvt2h, _src_pack_h2, _src_pr8, _src_to_e4m3, _src_mma_fp8, _src_lds128_e7de, _src_load_v_frags, _src_gpu_fence, _src_red_v4, _src_gtime, _src_ldsm_x4_t, _src_stsm_x4, _src_vjr_build_3588, _src_wgmma_fence, _src_wgmma_wait, _src_desc_sw128, _src_wgmma_m64n64k32_e4m3_ss, _src_wgmma_m64n64k32_e4m3_ss_z, _src_desc_sw64, _src_fdiv_i, _src_ex2_e4m3x4_h, _src_sigm_45b6, _src_ex2_poly, _src_pdl_wait_07bf, _src_cache_row, _src_tfor, _src_e4m3x4f, _src_wgmma_m64n64k16_f16_tb, _src_pack_e4m3x4, _src_red_v2, _src_quad_max, _src_oct_sum, _src_cl_gid, _src_cl_done, _src_cl_ld4, _src_cl_ld1, _src_qst, _src_cluster_multi, _src_cluster_finish, _src_cluster_stage_gate, _src_sum_copies, _src_fin_nc1, _src_ws_patch_ni, _src_segment,)), functions=['run'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}', f'-DOKC_SM90={(1 if int(arch[:2]) >= 9 else 0)}', '--expt-relaxed-constexpr', f'-DVJR_F1={f1}', f'-DVJR_F8={f8}', f'-DVJR_M1={m1}', f'-DVJR_M8={m8}', *extra], verbose=False)

def _vjr_builds():
  return (1, 1, _VJR_ALLMODES, _VJR_ALLMODES)

def _vjr_cluster_bufs(n_ctas, L, device):
  key = str(device)
  need = n_ctas * (L * 16 * 64 + 1024)
  cur = _VJR_CL.get(key)
  if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
    cur = (torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device), torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device))
    _VJR_CL[key] = cur
  return cur

def _vjr_fits(data):
  cfg = data['config']
  out_elems = cfg['batch'] * cfg['q_len'] * cfg['num_q_heads'] * cfg['head_dim']
  return data['qkv'].numel() < 1 << 31 and data['page_table'].numel() < 1 << 31 and (out_elems < 1 << 31)

def _vjr_inv_freq(theta, device):
  key = (float(theta), str(device))
  t = _VJR_INV_FREQ.get(key)
  if t is None:
    if theta:
      t = 1.0 / theta ** (torch.arange(0, 64, 2, device=device).float() / 64)
    else:
      t = torch.zeros(32, device=device)
    _VJR_INV_FREQ[key] = t.float().contiguous()
  return t

def _vjr_launch(data, dbg=None, _mod=None, pdl=None, _tuned=True, **override):
  cfg = data['config']
  B, L = (cfg['batch'], cfg['q_len'])
  hq, hkv, d, P = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'], cfg['page_size'])
  qkv = data['qkv']
  device = qkv.device
  pairs = hkv // 2
  window = cfg['window']
  page_table = data['page_table']
  out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
  plan = _vjr_plan(B, pairs, L, window, page_table.shape[1], P, device)
  tuned = _VJR_TUNED.get((B, L, bool(window), pairs)) if _tuned else None
  if tuned and (not override):
    override = tuned
  if override:
    plan = dict(plan, **override)
    if 'cs' in override and override['cs'] > 1:
      plan['flat'] = 0
      if 'ncl' not in override:
        plan['ncl'] = max(1, plan['n_splits'] // override['cs'])
      plan['n_splits'] = plan['cs'] * plan['ncl']
      if 'nc' not in override:
        plan['nc'] = max(1, min(plan['ncl'], 4))
    elif 'n_splits' in override and 'nc' not in override:
      plan['nc'] = 1 if plan['flat'] else max(1, min(plan['n_splits'], 4))
  n_splits, flat, cs, ncl, nc = (plan['n_splits'], plan['flat'], plan['cs'], plan['ncl'], plan['nc'])
  if flat:
    coop = int(plan.get('coop', int(_VJR_FLATCOOP and L == 8 and (n_splits * pairs <= 2 * _vjr_num_sms(device)))))
  else:
    coop = int(plan.get('coop', 0 if cs > 1 or n_splits < 64 else int(n_splits * B * pairs <= 2 * _vjr_num_sms(device))))
  w0 = int(plan.get('w0', (_VJR_W0_L1 if L == 1 else _VJR_W0_L8) if flat and (coop or L == 1) else _VJR_W0_PR if coop and (not flat) and (B * pairs == 1) else 1024))
  use_pdl = _VJR_PDL if pdl is None else bool(pdl)
  tma = int(plan.get('tma', 0)) | coop << 1 | min(max(w0, 0), 4095) << 2 | int(use_pdl) << 16
  if flat or cs <= 1:
    cs, ncl = (0, 1)
  ws_acc, ws_l, ws_cnt = _vjr_workspace(B * pairs * nc * L * 16, device)
  n_ctas = n_splits * (1 if flat else B) * pairs
  scratch, bar = _vjr_cluster_bufs(n_ctas if cs > 1 else 1, L, device)
  scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * _VJR_LOG2E
  (_mod or _vjr_module()).run(qkv, data['seq_lens'], data['cache_loc'], data['k_cache'], data['v_cache'], page_table, data['k_scale'], data['v_scale'], _vjr_inv_freq(cfg['rope_theta'], device), out, ws_acc, ws_l, ws_cnt, B, L, hq, hkv, P, window, 1 if cfg['rope_theta'] else 0, n_splits, flat, nc, scale_log2, dbg, cs, ncl, scratch, bar, tma)
  return out

def _vjr_module(builds=None, extra=(), arch=None):
  key = (tuple(builds or _vjr_builds()), tuple(extra))
  m = _VJR_MODS.get(key)
  if m is None:
    m = _VJR_MODS[key] = _vjr_build(key[0], key[1], arch)
  return m

def _vjr_num_sms(device):
  key = str(device)
  if key not in _VJR_NUM_SMS:
    _VJR_NUM_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
  return _VJR_NUM_SMS[key]

def _vjr_plan(B, pairs, L, window, max_pages, P, device):
  sms = _vjr_num_sms(device)
  target = 2 * sms
  if not window and 1 < B <= 512:
    ft = sms if L == 8 and _VJR_F2 and (torch.cuda.get_device_capability(device)[0] >= 9) else target
    return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
  keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
  tiles = max(1, (keys_max + 63) // 64)
  reqs = B * pairs
  if L == 8 and _VJR_S2 and (torch.cuda.get_device_capability(device)[0] >= 9):
    target = sms
  if not window:
    if L == 1 and B == 1 and _VJR_FLAT1B:
      return dict(n_splits=max(1, target * 21 // 22 // pairs), flat=1, cs=0, ncl=1, nc=4)
    if L == 8:
      n = max(1, min(tiles, target * 21 // 22 // reqs))
      return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
  if L == 1 and reqs < 24:
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
  if L == 8 and reqs < 16 and _VJR_PLAIN8:
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
  if L == 8 and reqs >= 16 and _VJR_PLAIN8:
    n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
  if reqs >= 24:
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
  cs = 16
  limit = 2 * sms if L == 1 else sms
  if L == 8 and target == sms:
    limit = sms * 15 // 16
  while cs > 4 and reqs * cs > limit:
    cs //= 2
  ncl = 1
  while cs * ncl > tiles and ncl > 1:
    ncl -= 1
  while cs * ncl > tiles and cs > 4:
    cs //= 2
  if cs * ncl > tiles or cs < 4:
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)))
  return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=max(1, min(ncl, 4)))

def _vjr_route(cfg):
  B, L, window = (cfg['batch'], cfg['q_len'], cfg['window'])
  pairs = cfg['num_kv_heads'] // 2
  if L == 1:
    return 'q1slide' if window else 'q1full' if B > 1 else 'q1b1'
  if L == 8:
    if window:
      return 'q8slide' if B * pairs >= 16 else 'q8slide_small'
    return 'q8full' if B > 1 else 'q8b1'
  return None

def _vjr_supported(cfg):
  P = cfg['page_size']
  return cfg['head_dim'] == 64 and cfg['num_q_heads'] == 8 * cfg['num_kv_heads'] and (cfg['num_kv_heads'] % 2 == 0) and (cfg['q_len'] in (1, 8)) and (cfg['batch'] <= 512) and (P > 0) and (P & P - 1 == 0) and (cfg['batch'] * (cfg['num_kv_heads'] // 2) <= 4096)

def _vjr_workspace(n_rows, device):
  key = str(device)
  ws = _VJR_WS.get(key)
  if ws is None or ws[0].numel() < n_rows * 64:
    n = max(n_rows, 1 << 15)
    ws = (torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.int32, device=device))
    _VJR_WS[key] = ws
  return ws

class _CleanRouteMod:
  def __init__(self, source, didx):
    cubin, _ = _cupy_compiler.compile_using_nvrtc(source, options=('--std=c++17', '--gpu-architecture=sm_90a'))
    with cupy.cuda.Device(didx):
      self.module = _cupy_function.Module()
      self.module.load(cubin)
      self.fns = {name: self.module.get_function(name) for name in ('combine_kernel',)}

  def get_function(self, name):
    return self.fns[name]

def _clean_module(ntmax, didx):
  if ntmax != 2:
    raise ValueError('Consolidated NTL combine module expects NTMAX=2')
  key = didx, ntmax, False
  if key not in _CLEAN_ROUTE_MODS:
    source = _LIVE_ROUTE_MZ4
    prefix = '#define NTMAX_ %d\n#define MINB_ %d\n#define KS_ALL %d\n' % (ntmax, MINB[ntmax], int(ntmax == 1))
    _CLEAN_ROUTE_MODS[key] = _CleanRouteMod(prefix + source, didx)
  return _CLEAN_ROUTE_MODS[key]

def _clean_s6_module(ntmax, didx):
  key = didx, ntmax, True
  if key not in _CLEAN_ROUTE_MODS:
    prefix = '#define NTMAX_ %d\n#define MINB_ %d\n#define KS_ALL %d\n' % (ntmax, MINB[ntmax], int(ntmax == 1))
    _CLEAN_ROUTE_MODS[key] = _CleanRouteMod(prefix + _LIVE_ROUTE_S6, didx)
  return _CLEAN_ROUTE_MODS[key]



def _live_f16_source():
  return _LIVE_F16_SOURCE

def _live_f32_source():
  return _LIVE_F32_SOURCE

def _live_nr8_fold_source():
  return _LIVE_NR8_FOLD

def _clean_f8_setup(st, weights):
  st['_fold8_on'] = False
  if not _F8_ON or not st.get('_l8ws_on') or not _mx_on(8) or not st['_mx']['pdl']:
    return
  dev = weights['qkv_gate'].device
  p8 = st['_pp_pooler']['p8']
  plan = p8['plans'][_F8_KEY]
  inst, cfg = _sm2_SMALLM2_ROUTES[_F8_KEY]
  insts = list(dict.fromkeys((tuple(inst), _sm2_smallm2_bf16_twin(tuple(inst)))))
  use = insts[plan['inst_id']]
  assert use[0] == plan['fmt'] and tuple(plan['cfg']) == tuple(cfg) == (2, 16, 8, 1)
  st['_f8'] = {'part': torch.zeros((2, 8, 8, 256), dtype=torch.float32, device=dev),
        'cnt': torch.zeros(2, dtype=torch.int32, device=dev), 'plan': plan,
        'base_ext': p8['ext'], 'k3f': True,
        'rflag': torch.zeros(4, dtype=torch.int32, device=dev)}
  _F8_INFO['check'] = 'not run; official validation required'
  st['_fold8_on'] = True
  _LPP_ON['k3pdl_t8'] = False

def _live_f1_source(kn):
  if tuple(kn) != _f1_knobs():
    raise ValueError('Consolidated FOLD1 supports its validated default knobs')
  return _LIVE_F1_SOURCE

def _live_st1_source(kn, extra=''):
  if tuple(kn) != tuple(_ST1_DEFAULT) or extra:
    raise ValueError('Consolidated ST1 supports its validated default knobs')
  return _LIVE_ST1_SOURCE

def _stock_dense(layer, x, st):
  if (layer == 'unpooler' and tuple(x.shape) == (8, 4096)
      and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0
      and st.get('_mmp8') and x.device == st['unpooler_slice'].device):
    return _mmp8_run(x, st)
  name = 'unpooler_slice' if layer == 'unpooler' and x.shape[0] <= 8 else layer
  return _stock__gemm(x, st[name])

def _stock_attention(data, qkv):
  cfg = data['config']
  state = _ACTIVE_STOCK[0]
  batch, length, tokens = cfg['batch'], cfg['q_len'], cfg['tokens']
  hq, hkv, d = cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim']
  if cfg['rope_theta']:
    q, k = state['qk_norm'](qkv, data['positions'], state['cos_sin'])
  else:
    q, k = state['qk_norm'](qkv)
  v = qkv[:, hq * d + hkv * d:hq * d + 2 * hkv * d]
  gate = qkv[:, hq * d + 2 * hkv * d:]
  k_cache, v_cache = data['k_cache'], data['v_cache']
  scaled = cfg['kv_scale'] != 1.0
  k = k.reshape(tokens, hkv * d)
  if scaled:
    k, v = k / data['k_scale'], v / data['v_scale']
  _stock_store_cache(k.to(_stock_FP8).view(torch.uint8), v.to(_stock_FP8).view(torch.uint8),
           k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
           data['cache_loc'], reserved_skip_index=-1)
  descale = {}
  if scaled:
    descale = dict(k_descale=data['k_scale'].reshape(1, 1).expand(batch, hkv),
           v_descale=data['v_scale'].reshape(1, 1).expand(batch, hkv))
  window = cfg['window']
  out = _stock_flash_attn_with_kvcache(q=q.view(tokens, hq, d).to(_stock_FP8), k_cache=k_cache, v_cache=v_cache,
                    page_table=data['page_table'], cache_seqlens=data['cache_seqlens'],
                    cu_seqlens_q=data['cu_seqlens_q'], max_seqlen_q=length,
                    softmax_scale=cfg['sm_scale'] * cfg['qk_scale_factor'], causal=True,
                    window_size=(window - 1, 0) if window else (-1, -1),
                    scheduler_metadata=data['scheduler_metadata'], **descale)
  if isinstance(out, tuple):
    out = out[0]
  return state['o_norm_gate'](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)

def _stock_kernel(data, st):
  return _stock_kernel_fn(data, st['_stock'])

def _stock_moe(x, tw, meta, ss, st):
  route = st['_gp2'].get('cur') or st['_mx'].get('cur')
  if route is None:
    raise RuntimeError('Stock expert fallback needs live routing IDs')
  ids, ls, _ = route
  st['_gp2']['cur'] = st['_mx']['cur'] = None
  return _stock__experts(x, tw, (ids - ls) % 256, st['_stock'])

def _stock_f1_moe(x, ids, tw, ls, st, f1):
  state=st['_stock']
  experts=_stock__experts(state['pre_expert_norm'](x), tw, (ids-ls)%256, state)
  return _stock__gemm(experts, state['dense']['unpooler'][:1024])

def _clean_route(ids, ls, st, M, dev):
  if _gp2_on(M):
    P = M * 8
    st['_gp2']['cur'] = (ids, ls, M)
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty((P, 256), dtype=torch.float32, device=dev)
    return meta, ss
  raise ValueError('Unsupported standalone route shape; whole-layer dispatch uses stock SGLang')

def _clean_r8(st, weights):
  dev = weights['qkv_gate'].device
  rt = {}
  jobs = (('mt', _r8_rt_mt_prepare_m16trace, ({'o': weights['o']},)),
      ('o32', _r8_rt_b2o_prepare_olayer_candidates, ({'o': weights['o']}, _R8_O32_CONFIGS)),
      ('o128', _r8_m128_prepare_o128, ({'o': weights['o']},)),
      ('o256', _r8_m128_prepare_o256, ({'o': weights['o']},)),
      ('q128', _r8_rt_tt_v14_qkv_prepare_qkvbig, ({'qkv_gate': weights['qkv_gate']},)),
      ('lt', _r8_m128_prepare_lt, ({'qkv_gate': weights['qkv_gate'], 'unpooler': weights['unpooler']},)))
  for name, fn, args in jobs:
    try:
      with torch.cuda.device(dev):
        rt[name] = fn(*args)
    except Exception as error:
      _R8_FAIL[name] = repr(error)[:300]
  routes = {}
  for (layer, rows), fn in _r8_routes(rt).items():
    try:
      if _r8_check(fn, rows, weights[layer], dev):
        routes[layer, rows] = fn
    except Exception as error:
      _R8_FAIL[layer, rows] = repr(error)[:300]
  st['_r8'], st['_r8_rt'] = routes, rt

def _clean_dsw(st, weights):
  ds = st['_dsw'] = {}
  jobs = (('qkv_gate', (2304, 8192), 32, _dsw_q_prepare),
      ('pooler', (4096, 8192), 32, _dsw_p_prepare),
      ('unpooler', (8192, 4096), 32, _dsw_u32_prepare))
  for layer, shape, rows, fn in jobs:
    weight = weights[layer]
    if _dsw_weight_ok(weight, shape):
      with torch.cuda.device(weight.device):
        plan = fn(weight)
        if plan is not None:
          ds[layer, rows] = {'device': weight.device, 'k': shape[1], 'plan': plan}
  weight = weights['unpooler']
  if _dsw_weight_ok(weight, (8192, 4096)):
    with torch.cuda.device(weight.device):
      plan = _cps_prepare_cps({'unpooler': weight}, layers=('unpooler',), buckets=(2,))
      if ('unpooler', 'mt', 2) in plan['plans']:
        ds['unpooler', 16] = {'device': weight.device, 'k': 4096, 'plan': plan}

def _clean_pooler_prepare(weights):
  weight = weights['pooler']
  state = {'device': weight.device}
  if weight.dtype != torch.bfloat16 or tuple(weight.shape) != (4096, 8192) or not weight.is_cuda:
    return state
  state['p1'] = _pp_port_prepare_pooler1(weight)
  state['p8'] = _sm2_prepare_smallm2({'pooler': weight})
  state['p16'] = _cps_prepare_cps({'pooler': weight}, layers=('pooler',), buckets=(2,))

  return state

def _clean_pooler_run(x, n, state):
  if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16 or x.device != state.get('device') or n != 4096 or x.shape[1] != 8192:
    return None
  rows = x.shape[0]
  if rows == 1:
    ps = state.get('p1', {})
    plan = ps.get('plan')
    if plan is None or x.device != plan['wp'].device:
      return None
    out = torch.empty((rows, n), device=x.device, dtype=torch.bfloat16)
    rc = _pp_v18s_launch_raw(ps['ext'], plan['inst_id'], plan, x, out, n, plan['cfg'])
    if rc:
      raise RuntimeError(f'v18 selected launch failed: {rc}')
    return out
  if rows == 8 and 'p8' in state:
    return _pp_tt_v10_sm2_run_smallm2(x, 'pooler', n, state['p8'])
  if rows == 16 and 'p16' in state:
    return _cps_run_cps(x, 'pooler', n, state['p16'])
  return None

def _clean_o95(st, weights):
  w = weights['o']
  dev = w.device
  st['_o95'] = {}
  if w.dtype != torch.bfloat16 or tuple(w.shape) != (8192, 1024):
    return
  for key in _O95_SRC:
    try:
      ext, insts = _o95_build(key)
      rows, _, _, _, cfg = _O95_ROUTES[key]
      _, _, plan_fn, raw = _o95_helpers(key)
      ids = {v: i for i, v in enumerate(insts)}
      plan = None
      for inst in insts:
        plan = plan_fn(ext, ids, {}, {}, w, 'o', ('o', 'm', rows), inst, tuple(cfg))
        if plan:
          break
      if not plan or plan.get('rows') != 8192:
        raise RuntimeError('O95 plan unavailable')
      route = {'key': key, 'ext': ext, 'plan': plan, 'raw': raw, 'note': _O95_SRC[key][1]}
      if not _o95_check(lambda x: _o95_run(x, route), w, rows, dev):
        raise RuntimeError('O95 native projection selfcheck failed')
      st['_o95'][rows] = route
    except Exception as error:
      st['_fast_errors']['o95_' + key] = repr(error)[:500]
  print('O95 restored routes', sorted(st['_o95']), flush=True)

def _clean_prepare(weights):
  stock = _stock_prepare(weights)
  st = {'_stock': stock, '_fast_errors': {}, '_ready': {}, '_qdm': None, '_pcl': {}, '_sf60hyb': None,
     '_fold1_on': False, '_fold8_on': False, '_fold16_on': False, '_fold32_on': False,
     '_nr8_on': False, '_ntlhyb_on': {}, '_st1_kn': None}
  dev = weights['qkv_gate'].device
  if dev.type != 'cuda' or torch.cuda.get_device_capability(dev) != (9, 0):
    return st
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  sms = torch.cuda.get_device_properties(dev).multi_processor_count
  _SMS[didx] = _MX_SMS[didx] = _NTLHYB_SMS[didx] = sms
  _ACTIVE_STOCK[0] = stock
  try:
    for name in ('qkv_gate', 'o', 'pooler', 'unpooler'):
      st[name] = weights[name].contiguous()
    st['unpooler_slice'] = weights['unpooler'][:1024].contiguous()
    one = torch.ones((), dtype=torch.bfloat16, device=dev)
    for key, source in (('nw', 'post_expert_norm'), ('w_pre_ffn', 'pre_ffn_norm'),
              ('w_pre_expert', 'pre_expert_norm'), ('w_post_ffn', 'post_ffn_norm'),
              ('w_next', 'next_pre_attn_norm')):
      st[key] = (weights[source] + one).contiguous()
    st['alpha1'], st['beta1'] = _residual_coefficients(weights['attn_residual_gate'])
    st['alpha2'], st['beta2'] = _residual_coefficients(weights['ffn_residual_gate'])
    st['side'] = torch.cuda.Stream(dev)
    st['rt'] = prepare_router(weights, dev, with_pooler_cat=True)
    for name in ('qkv_gate', 'o', 'pooler', 'unpooler_slice', 'unpooler'):
      st['mmw_' + name] = {'frag': _mm_frag(st[name]), **_mm_pack_comp(st[name])}
    lut = _scale_lut(dev)
    mx_lut = _mx_scale_lut(dev)
    mx = st['_mx'] = {'pdl': _mx_pdl_capable(didx), 'cur': None}
    for name in ('w13', 'w2'):
      ws, scales, mx_ws, mx_scales = [], [], [], []
      for e0 in range(0, weights[name].shape[0], 8):
        cut = slice(e0, e0 + 8)
        raw_scale = weights[name + '_sf'][cut].view(torch.uint8)
        a, b = _repack(weights[name][cut], raw_scale, name, lut)
        c, d = _mx_repack(weights[name][cut], raw_scale, name, mx_lut, canonical=True)
        ws.append(a); scales.append(b); mx_ws.append(c); mx_scales.append(d)
      st[name + '_w'], st[name + '_s'] = torch.cat(ws).contiguous(), torch.cat(scales).contiguous()
      mx[name + '_w'], mx[name + '_s'] = torch.cat(mx_ws).contiguous(), torch.cat(mx_scales).contiguous()
      st[name + '_gs'] = weights[name + '_gs'].float().contiguous()

    st['_gp2'] = {'cur': None, **{name + suffix: st[name + suffix] for name in ('w13', 'w2') for suffix in ('_w', '_s')}}
    st['_gp2_fc'] = st['_gp2_p2'] = bool(mx['pdl'])
    st['_c43_grid'] = sms * 2
    st['_c43_grid_g2'] = sms * 2
    a, b = _s6_pack(st['w13_s'], st['w13_gs']), _s6_pack(st['w2_s'], st['w2_gs'])
    st['_s6'] = (a, b)
    st['_s6_on'] = a is not None and b is not None
    _l8ws_prepare_pack(st)
    st['_pp_qkv'] = _pp_port_prepare_qkv(weights)
    st['_pp_pooler'] = _dl_pp_prepare_pooler(weights)
    z = lambda rows: torch.zeros((rows, 8192), dtype=torch.bfloat16, device=dev)
    st['_pp_qkv_t'] = tuple(rows for rows in _DN_QKV_T if _pp_port_run_qkv(z(rows), 2304, st['_pp_qkv']) is not None)
    st['_pp_pool_t'] = tuple(rows for rows in _DN_POOL_T if _pp_port_run_pooler(z(rows), 4096, st['_pp_pooler']) is not None)
    _clean_dsw(st, weights)
    _clean_r8(st, weights)
    prepare_rowk(dev)
    for config in _K3Q_CFGS if _lpp_on('k3pdl') else ():
      _rowk_mod(_rowk_didx(weights['qkv_gate'])).get(_k3q_name(*config))
    _ig_o_module(didx).get('ig_o_pdl')
    _module(2, didx)
    if st['_s6_on']:
      _s6_module(4, didx)
    _gp2_module_p2(didx)
    st['_ready']['base'] = True
  except Exception as error:
    st['_fast_errors']['base'] = repr(error)[:500]
    print('Consolidated base fallback', st['_fast_errors']['base'], flush=True)
    return st
  for name, setup, args in (
      ('fold16', _f16_setup, (st, weights)), ('fold32', _f32_setup, (st, weights)),
      ('fold8', _f8_setup, (st, weights)), ('fold1', _f1_setup, (st, weights)),
      ('nr8', _nr8_setup, (st, weights)), ('st1', _st1_setup, (st,)),
      ('ntl', _ntlhyb_setup, (st, dev)), ('o95', _clean_o95, (st, weights)), ('mmp8', _mmp8_prepare, (st, weights))):
    try:
      setup(*args)
    except Exception as error:
      st['_fast_errors'][name] = repr(error)[:500]
  if st.get('_nr8_on') and st.get('_fold8_on'):
    try:
      st['_nr8']['mod'] = _lt8n_module(st, didx)
    except Exception as error:
      st['_fast_errors']['lt8n'] = repr(error)[:500]
  try:
    st['_pcl'] = _pcl_setup(st)
    _mb_prepare(st, weights)
    st['_qdm'] = _qdm_setup(weights)
  except Exception as error:
    st['_fast_errors']['large_dense'] = repr(error)[:500]
  _clean_sf60(st, weights)
  torch.cuda.synchronize(dev)
  print('Consolidated hot families', {key: st.get(key) for key in ('_fold1_on', '_fold8_on', '_fold16_on', '_fold32_on', '_nr8_on')},
     'errors', st['_fast_errors'], flush=True)
  return st

def _clean_sf60(st, weights):
  enabled = tuple(M for M in (16, 32) if st.get('_ntlhyb_on', {}).get(M, False))
  if not enabled:
    return
  dev = weights['w13'].device
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  bases = tuple(st['_l8ws_bases'])
  kinds, bounds = [], []
  for name, b0 in zip(('w13', 'w2'), bases):
    raw = st[name + '_s'].view(torch.uint8)
    lo, hi = int(raw.min().item()), int(raw.max().item())
    bounds.append((lo, hi))
    kinds.append(_sf60hyb_kind(lo, hi, b0))
  if not any(kinds):
    return
  source = _sf60hyb_source(_NTLHYB_SRC)
  mods = {}
  for M in enabled:
    prefix = (f'#define NTL_TMAX {M}\n#define NTL_MINB 4\n#define C2_WS_BASE1 {bases[0]}\n#define C2_WS_BASE2 {bases[1]}\n'
         f'#define SF60HYB_KIND1 {kinds[0]}\n#define SF60HYB_KIND2 {kinds[1]}\n')
    mod = _NTLHYBMod(prefix + source, didx, 53344)
    if mod.occ < 4:
      return
    mods[M] = mod
  st['_sf60hyb'] = {'mods': mods, 'bases': bases, 'kinds': tuple(kinds), 'bounds': tuple(bounds)}

def _clean_kernel(data, st):
  cfg = data['config']
  T = cfg['tokens']
  if not st['_ready'].get('base') or (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim']) != (16, 2, 64):
    return _stock_kernel(data, st)
  _ACTIVE_STOCK[0] = st['_stock']
  if T == 1 and st.get('_fold1_on') and st.get('_st1_kn'):
    return _f1_kernel_fn(data, st)
  if T == 8 and st.get('_nr8_on') and st.get('_fold8_on') and st['_f8'].get('k3f'):
    return _nr8_kernel_fn(data, st)
  if T == 16 and st.get('_fold16_on') and st.get('_ntlhyb_on', {}).get(T):
    return _f16_kernel_fn(data, st)
  if T == 32 and st.get('_fold32_on') and st.get('_ntlhyb_on', {}).get(T):
    return _f32_kernel_fn(data, st)
  if _gp2_on(T) and st.get('_gp2_fc') and st.get('_gp2_p2') and T in st.get('_pcl', {}):
    return _clean_large_kernel(data, st)
  return _stock_kernel(data, st)

def _clean_large_kernel(data, st):
  cfg = data['config']
  now = False
  if st.get('_qdm') is not None and _QDM_ON[0] and cfg['tokens'] == 128:
    now = 'early' if cfg.get('window', 0) == 0 or not _QDM_FULL_ONLY[0] else 'late' if _QDM_SLIDING_LATE[0] else False
  st['_qdm_now'], st['_qdm_pending'] = now, None
  try:
    output = _pcl_kernel_fn(data, st)
  finally:
    st['_qdm_now'] = False
  pending = st.get('_qdm_pending')
  st['_qdm_pending'] = None
  if pending is not None:
    rc = st['_qdm']['dm'].l2_demote_launch(pending.data_ptr(), pending.numel() * 2, torch.cuda.current_stream().cuda_stream)
    if rc:
      raise RuntimeError(f'l2_demote launch failed: {rc}')
  if now:
    torch.cuda.current_stream().wait_stream(st['side'])
  return output

_ACTIVE_STOCK = [None]
_CLEAN_ROUTE_MODS = {}

_dl_pp_dense_base = _stock_dense
_dl_pp_prepare_pooler = _clean_pooler_prepare
_f16_kfn_base = _stock_kernel
_f16_source = _live_f16_source
_f1_slb_base = _stock_kernel
_f1_source = _live_f1_source
_f32_kfn_base = _stock_kernel
_f32_source = _live_f32_source
_f8_setup = _clean_f8_setup
_gp2p2_gemms_base = _stock_moe
_module = _clean_module
_moe_route = _clean_route
_nr8_fold_source = _live_nr8_fold_source
_nr8_kernel_base = _stock_kernel
_pp_port_run_pooler = _clean_pooler_run
_s6_module = _clean_s6_module
_sbw_BASE = _stock_attention
_st1_f1_moe_base = _stock_f1_moe
_st1_source = _live_st1_source
prepare = _clean_prepare
kernel_fn = _clean_kernel

def prepare(weights):
  return _clean_prepare(weights)

def kernel_fn(data, st):
  return _clean_kernel(data, st)

def _dsw_g_gen_wgmma(n):
 nacc = n // 2
 regs = ','.join((f'%{i}' for i in range(nacc)))
 outs = ', '.join((f'"+f"(d[{i}])' for i in range(nacc)))
 return f'\n__device__ __forceinline__ void wgmma_n{n}(float (&d)[{nacc}], uint4 a, uint64_t desc) {{\n  asm volatile(\n      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n"\n      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nacc}, %{nacc + 1}, %{nacc + 2}, %{nacc + 3}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n"\n      : {outs}\n      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));\n}}\n'

def _r8_rt_tt_v14_qkv_qbig_mma(n):
 regs = ','.join((f'%{i}' for i in range(n // 2)))
 outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
 return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'

# Fixed MOEBLK2 recovery: CIL, S5, GLU4, no warm prefetch, dead-buffer discards.
import re as _mb_re
def _mb_rs_cil(s):
    s, n1 = _mb_re.subn(r'add\.u64 ptr_, wp_, (\d+);', lambda m: 'add.u64 ptr_, wp_, %d;' % (8 * int(m.group(1))), s)
    s, n2 = _mb_re.subn(r'add\.u64 wp_, wp_, (\d+);', lambda m: 'add.u64 wp_, wp_, %d;' % (8 * int(m.group(1))), s)
    if (n1, n2) != (160, 14):
        raise RuntimeError('moeblk CIL RS asm anchors %d/160 %d/14' % (n1, n2))
    return s
def _glu_fn(src, head):
    """Text of the C function starting at the unique `head`, through its matching closing brace."""
    assert src.count(head) == 1, 'glu anchor x%d: %r' % (src.count(head), head[:70])
    i = src.index(head)
    k = src.index('{', i)
    d = 0
    while True:
        c = src[k]
        if c in '"\'':
            k += 1
            while src[k] != c:
                k += 2 if src[k] == '\\' else 1
        elif src.startswith('//', k):
            k = src.index('\n', k)
        elif src.startswith('/*', k):
            k = src.index('*/', k) + 1
        elif c == '{':
            d += 1
        elif c == '}':
            d -= 1
            if d == 0:
                return src[i:k + 1]
        k += 1
_MB_CIL_SRC = _cuda_variant(_GP2P2_SRC, (
    ('#define P2_PAIRBIT (1 << 30)\n', "#define P2_PAIRBIT (1 << 30)\n\n// ---- GP2X CIL (moeblk): the module is compiled with GP2X_CIL 0 (base layout) or 1 (CTA-interleaved weights) ----\n#ifndef GP2X_CIL\n#define GP2X_CIL 0\n#endif\n#if GP2X_CIL\n#define GP2X_CS (32 * 8)            // uint4 stride between a tile's consecutive 64-k chunks (8 tiles interleaved)\n#define GP2X_SJ (32 + 7 * 256)      // scale step from a run's first tile's last group to tile tau + 8's first group\n#define GP2X_TSTEP 8                // a P2 run's second tile\n#define GP2X_WT(t) ((((t) & ~7ull) * 64 + ((t) & 7ull)) * 32)\n#if PF_GROUPS\n#error gp2x CIL: the static-item L2 prefetch assumes the plain weight layout\n#endif\n#else\n#define GP2X_CS 32\n#define GP2X_SJ 32\n#define GP2X_TSTEP 1\n#define GP2X_WT(t) ((t) * (64 * 32))\n#endif\n#ifndef GP2X_WARM\n#define GP2X_WARM 0\n#endif\n"),
    ('const uint4* wpc = wp + ks * CPW * 32;', 'const uint4* wpc = wp + ks * CPW * GP2X_CS;'),
    ('for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);', 'for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * GP2X_CS);'),
    ('if (refill) sn = ldg_stream(spc + 32);', 'if (refill) sn = ldg_stream(spc + (more ? 32 : GP2X_SJ));'),
    ('if ((c + WR < 8) || refill) wr[c % WR] = ldg_stream(wpc + (c + WR) * 32);', 'if ((c + WR < 8) || refill) wr[c % WR] = ldg_stream(wpc + (c + WR) * GP2X_CS);'),
    ('wpc += 8 * 32;', 'wpc += 8 * GP2X_CS;'),
    ('spc += 32;\n}\nconst bool last = !nxt;', 'spc += (more ? 32 : GP2X_SJ);\n  }\n  const bool last = !nxt;'),
    ('tau += 1;\nnxt = false;', 'tau += GP2X_TSTEP;\n  nxt = false;'),
    ('const int tau = gi * TPI + ((p2 & 2) ? 2 * tp : tp);', 'const int tau = gi * TPI + (((p2 & 2) && !GP2X_CIL) ? 2 * tp : tp);'),
    ('const uint4* wp = Wr + tile * (64 * 32) + lane;', 'const uint4* wp = Wr + GP2X_WT(tile) + lane;'),
    ('const uint4* wpo = Wo + tile * (64 * 32) + lane;', 'const uint4* wpo = Wo + GP2X_WT(tile) + lane;'),
))
_MB_GLU_BODY = _cuda_variant(_MB_CIL_SRC, (
    ('extern "C" __global__ void __launch_bounds__(1024)\nroute_kernel(', '\n#ifndef GLU_NW\n#define GLU_NW 8\n#endif\n#ifndef GLU_PDL\n#define GLU_PDL 0\n#endif\n#ifndef GLU_FSLEEP\n#define GLU_FSLEEP 128\n#endif\n#define GLU_TPB (8 / GLU_NW)\n#define GLU_WPT (8 / GLU_NW)\n#ifndef GLU_DSC\n#define GLU_DSC 0\n#endif\n#if GLU_DSC\n// dsc: drop a dead 128 B line from L2 without write-back (discard = weak write of an indeterminate value: only lines no\n// later kernel reads, after their last read)\n__device__ __forceinline__ void glu_discard(const void* p) {\n  asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");\n}\n#endif\n__device__ __forceinline__ unsigned long long glu_gtime() {\n  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;\n}\n// Bounded acquire-poll: a counter that never reaches its target (missing CTA, lost reset) traps after 2 s.\n__device__ __forceinline__ void glu_wait(const int* p, int want, int ns) {\n  if (ld_acquire(p) < want) {\n    const unsigned long long t0 = glu_gtime();\n    while (ld_acquire(p) < want) {\n      __nanosleep(ns);\n      if (glu_gtime() - t0 > 2000000000ull) __trap();\n    }\n  }\n}\n#define GLU_AW 1\n\n#define GLU_ASH 10\n#define GLU_ARR (1 << GLU_ASH)\n__device__ __forceinline__ int glu_ld_relaxed(const int* p) {\n  int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;\n}\n__device__ __forceinline__ void glu_red_relaxed(int* p, int v) {\n  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");\n}\n// A full warp polls the 32 expert counters cnt[32 + lane] until each carries all `want` routing-warp arrivals (+GLU_ARR\n// each) and returns the low bits = that expert\'s final row count. A warp\'s rank atomics precede its arrivals in each\n// counter\'s coherence order (program order + bar.warp.sync), so the value is its own validation: relaxed loads, no\n// acquire. Traps after 2 s (missing arrival or lost reset).\n__device__ __forceinline__ int glu_cnt_wait(const int* cnt, int lane, int want, int ns) {\n  int v = glu_ld_relaxed(cnt + 32 + lane);\n  if (!__all_sync(0xffffffffu, (v >> GLU_ASH) >= want)) {\n    const unsigned long long t0 = glu_gtime();\n    do {\n      __nanosleep(ns);\n      v = glu_ld_relaxed(cnt + 32 + lane);\n      if (glu_gtime() - t0 > 2000000000ull) __trap();\n    } while (!__all_sync(0xffffffffu, (v >> GLU_ASH) >= want));\n  }\n  return v & (GLU_ARR - 1);\n}\nextern "C" __global__ void __launch_bounds__(1024)\nroute_kernel('),
    ('const float* gs1, const float* gs2, int qoff, const char* xp) {\n', 'const float* gs1, const float* gs2, int qoff, const char* xp, int* glu_cnt) {\n'),
    ('if (tid == 0) *f_nact = 0;\n__syncthreads();\nfor (int i = tid; i < P; i += blockDim.x) { const int e = (ids[i] - ls_g) & 255;\nif ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }\n__syncthreads();', 'if (tid == 0) *f_nact = 0;\n  if (tid < 32) {   // GLU v2: the per-expert counts straight from the self-validating counters (no pre-wait ids read)\n    const int c_ = glu_cnt_wait(glu_cnt, tid, GLU_AW * ((M + 7) >> 3), GLU_FSLEEP);\n    if (tid < local_count) f_cnt[tid] = c_;\n  }\n  __syncthreads();'),
    ('const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {\n', 'const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M, int* glu_cnt\n#if GLU_DSC\n    , char* d_inter, const char* d_x, const char* d_xp\n#endif\n    ) {\n'),
    ('uint4* dst = (uint4*)(out + (long long)t * 4096 + col);\ndst[0] = o[0];\n}', "uint4* dst = (uint4*)(out + (long long)t * 4096 + col);\n  dst[0] = o[0];\n#if GLU_DSC\n  __syncthreads();   // dsc: every thread's y loads are consumed (acc loop) before any of these lines is discarded\n  {\n    const int s_ = tid >> 5, l_ = tid & 31;\n    int row = rows[0];\n#pragma unroll\n    for (int i = 1; i < 8; ++i) row = (s_ == i) ? rows[i] : row;\n    if (row >= 0) {\n      const long long o_ = (long long)row * 8192 + col_slice * 4096 + l_ * 128;\n      glu_discard((const char*)y + o_);\n      glu_discard(d_inter + o_);\n    }\n    if (tid < 64) glu_discard((tid < 32 ? d_x : d_xp) + (long long)t * 8192 + col_slice * 4096 + (tid & 31) * 128);\n  }\n#endif\n}"),
    ('slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])\n: "l"(tw + t * 8 + 4) : "memory");\npdl_wait();', 'slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])\n: "l"(tw + t * 8 + 4) : "memory");\npdl_wait();\n  if (blockIdx.x == 0 && tid < 33) glu_cnt[tid ? 31 + tid : 0] = 0;   // GLU: fused is complete, reset the per-call counters\n'),
))
_MB_TOP8_V2 = '''
// top8_keys_v2: drop-in, bit-identical replacement for top8_keys (MOEBLK2, 2026-10-31).
// Needs u32 and FULL defined by the includer. Lane r < 8 returns the r-th pick (descending key, lowest expert
// index first among equal keys); lanes >= 8 return a value in [0, 255]. Clobbers nothing (k[] is left unchanged).
//
// Fast path (one redux.sync per pick, 9 in total instead of 16):
//   m = warp max key; every element gets the exact 32-bit rank key
//     comp = (0xffffff - min(m - key, 0xffffff)) << 8 | (255 - idx)
//   which is unique and orders (key desc, idx asc) exactly for keys within 0xfffffe of m (keys further below
//   all get prefix 0). Each lane sorts its 8 comps (19-CE network), then 8 rounds: w = redux.max(head),
//   owner (head == w) pops its head. If the 8th pick has prefix >= 1 every pick is exact; otherwise
//   (the top 8 keys span more than 2^24 ordinal steps = two float binades, i.e. 8th < ~max/4 for positive
//   floats) the warp-uniform fallback recomputes with t8v2_exact (64-bit (key, idx) local sort + 2 redux/round).
template <typename T>
__device__ __forceinline__ void t8v2_ce(T& a, T& b) { const T hi = max(a, b), lo = min(a, b); a = hi; b = lo; }
template <typename T>
__device__ __forceinline__ void t8v2_sort8(T (&c)[8]) {  // descending, 19 CEs, depth 6
t8v2_ce(c[0], c[2]); t8v2_ce(c[1], c[3]); t8v2_ce(c[4], c[6]); t8v2_ce(c[5], c[7]);
t8v2_ce(c[0], c[4]); t8v2_ce(c[1], c[5]); t8v2_ce(c[2], c[6]); t8v2_ce(c[3], c[7]);
t8v2_ce(c[0], c[1]); t8v2_ce(c[2], c[3]); t8v2_ce(c[4], c[5]); t8v2_ce(c[6], c[7]);
t8v2_ce(c[2], c[4]); t8v2_ce(c[3], c[5]);
t8v2_ce(c[1], c[4]); t8v2_ce(c[3], c[6]);
t8v2_ce(c[1], c[2]); t8v2_ce(c[3], c[4]); t8v2_ce(c[5], c[6]);
}
// Exact for every input (fallback): per-lane sort of (key, 255 - idx) as u64, then 8 rounds on the head:
// redux.max of head key, redux.min of head idx among lanes holding it, owner pops.
__device__ __forceinline__ int t8v2_exact(const u32 (&k)[8], int lane) {
unsigned long long c[8];
#pragma unroll
for (int i = 0; i < 8; ++i) c[i] = ((unsigned long long)k[i] << 32) | (u32)(255 - lane - 32 * i);
t8v2_sort8(c);
int mine = 0;
#pragma unroll
for (int r = 0; r < 8; ++r) {
const u32 hk = (u32)(c[0] >> 32), hi = 255u - ((u32)c[0] & 255u);
const u32 m = __reduce_max_sync(FULL, hk);
const u32 sel = __reduce_min_sync(FULL, hk == m ? hi : 0xffffu);
if (lane == r) mine = (int)sel;
if (r < 7) {
const bool own = (hi == sel);
#pragma unroll
for (int j = 0; j < 7 - r; ++j) c[j] = own ? c[j + 1] : c[j];
}
}
return mine;
}
__device__ __forceinline__ int top8_keys_v2(u32 (&k)[8], int lane) {
const u32 m01 = max(k[0], k[1]), m23 = max(k[2], k[3]), m45 = max(k[4], k[5]), m67 = max(k[6], k[7]);
const u32 m = __reduce_max_sync(FULL, max(max(m01, m23), max(m45, m67)));
u32 c[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
const u32 t = min(m - k[i], 0xffffffu);
c[i] = t * 0xffffff00u + (~(u32)lane - 32u * (u32)i);  // == (0xffffff - t) * 256 + (255 - idx), no wrap
}
t8v2_sort8(c);
u32 w[8];
#pragma unroll
for (int r = 0; r < 8; ++r) {
w[r] = __reduce_max_sync(FULL, c[0]);
if (r < 7) {
const bool own = (c[0] == w[r]);  // comps are unique: exactly one owner
#pragma unroll
for (int j = 0; j < 7 - r; ++j) c[j] = own ? c[j + 1] : c[j];
}
}
if (w[7] < 256u) return t8v2_exact(k, lane);  // warp-uniform: 8th pick fell outside the exact window
u32 mine = w[0];
#pragma unroll
for (int r = 1; r < 8; ++r) mine = (lane == r) ? w[r] : mine;
return 255 - (int)(mine & 255u);
}
'''
_MB_GLU_KERNEL = '''
__device__ __forceinline__ float glu_divf(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float glu_rsqrtf(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float glu_bf(float v) { return bf2f(f2bf(v)); }
__device__ __forceinline__ float glu_sq4(float4 v) {   // fma(x0, x0, x1 * x1) + fma(x2, x2, x3 * x3)
  return __fadd_rn(__fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y)), __fmaf_rn(v.z, v.z, __fmul_rn(v.w, v.w)));
}
__device__ __forceinline__ u32 glu_y2(float a, float b, float rstd, u32 w) {   // bf16((rstd * x) * w), two packed
  return f2bf(__fmul_rn(__fmul_rn(rstd, a), bf2f(w & 0xffffu))) | (f2bf(__fmul_rn(__fmul_rn(rstd, b), bf2f(w >> 16))) << 16);
}
// CTAs [0, nR): routing, 8 tokens each (one warp per token); CTAs [nR, nR + nN): the norm, GLU_TPB tokens each.
// cnt[0]: routing CTAs done (fused and the routing CTAs poll it); cnt[32 + e]: rows of local expert e (ranks); combine resets.
extern "C" __global__ void __launch_bounds__(256) glu_kernel(
    const float* __restrict__ pc, int ld, int T, const float* __restrict__ bias, int* ids, float* __restrict__ tw,
    const u16* __restrict__ wn, u32* __restrict__ xo, u32* __restrict__ xpo, float* __restrict__ ss,
    const int* __restrict__ ls_ptr, int* __restrict__ meta, const float* __restrict__ gs1, const float* __restrict__ gs2,
    int* cnt
#if GLU_DSC
    , const char* hdis, int hlines
#endif
    ) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nR = (T + 7) >> 3, P = T * 8;
  __shared__ uint4 s_w[512];
  __shared__ float s_tot[GLU_TPB][8];
  if ((int)blockIdx.x >= nR) {
    // ---- norm CTA: the u81m Triton kernel's exact order (H 4096, num_warps 8, Triton 3.8 sizePerThread 8): Triton
    // thread (W, l) holds x[256 W + 8 l + 0..7] and x[2048 + 256 W + 8 l + 0..7] (x = f32(bf16(p))) and sums
    // glu_sq4 pairs as a tree, then butterflies 16..1 in its warp, then ((w0+w4)+(w2+w6))+((w1+w5)+(w3+w7));
    // rstd = rsqrt.approx.ftz(div.full(sum, 4096) + 1e-5). GLU warp wt of a token owns Triton warps W = wt*GLU_WPT + j;
    // lane L reads float4 128 m + 4 L of each half = chunk L & 1 of Triton thread 16 m + (L >> 1). xp word i of a
    // 32-word group = x word (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2), k = i & 31 (route_kernel).
    const int tl = warp / GLU_NW, wt = warp % GLU_NW;
    const int t = ((int)blockIdx.x - nR) * GLU_TPB + tl;
    const bool live = t < T;
    const uint4* wsrc = (const uint4*)wn;
    s_w[tid] = __ldg(wsrc + tid);
    s_w[tid + 256] = __ldg(wsrc + tid + 256);
#if GLU_PDL
    pdl_wait();
#endif
#if GLU_DSC
    // dsc: h, the PCL GEMM's input, is dead once the GEMM is complete (the wait above): grid-stride share of its lines
    for (int i = (int)blockIdx.x * 256 + tid; i < hlines; i += (int)gridDim.x * 256) glu_discard(hdis + (size_t)i * 128);
#endif
    pdl_launch();
    const float* prow = pc + (size_t)(live ? t : 0) * ld;
    float4 a[GLU_WPT][2][2];
#pragma unroll
    for (int j = 0; j < GLU_WPT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int m = 0; m < 2; ++m)
          a[j][h][m] = __ldg((const float4*)(prow + 2048 * h + 256 * (wt * GLU_WPT + j) + 128 * m + 4 * lane));
    float tot[GLU_WPT];
#pragma unroll
    for (int j = 0; j < GLU_WPT; ++j) {
      float v[2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
          a[j][h][m] = make_float4(glu_bf(a[j][h][m].x), glu_bf(a[j][h][m].y), glu_bf(a[j][h][m].z), glu_bf(a[j][h][m].w));
        const float ta = glu_sq4(a[j][0][m]), tb = glu_sq4(a[j][1][m]);
        v[m] = __fadd_rn(__fadd_rn(ta, __shfl_xor_sync(0xffffffffu, ta, 1)), __fadd_rn(tb, __shfl_xor_sync(0xffffffffu, tb, 1)));
      }
      float s = __fadd_rn(v[0], v[1]);
#pragma unroll
      for (int o = 16; o > 1; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
      tot[j] = s;
    }
#if GLU_DSC
    // dsc: every lane's pc loads are consumed (the shuffles above); this warp's 2 KB per Triton warp of row t are dead
    if (live && lane < 16) {
#pragma unroll
      for (int j = 0; j < GLU_WPT; ++j) glu_discard(prow + 2048 * (lane >> 3) + 256 * (wt * GLU_WPT + j) + 32 * (lane & 7));
    }
#endif
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < GLU_WPT; ++j) s_tot[tl][wt * GLU_WPT + j] = tot[j];
    }
    __syncthreads();
    const float* tt = s_tot[tl];
    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(tt[0], tt[4]), __fadd_rn(tt[2], tt[6])),
                                __fadd_rn(__fadd_rn(tt[1], tt[5]), __fadd_rn(tt[3], tt[7])));
    const float rstd = glu_rsqrtf(__fadd_rn(glu_divf(sum, 4096.f), 1e-5f));
    const int q = lane & 15;
    const int sa = (lane & 16) | ((q & 1) << 3) | ((q >> 3) << 1) | ((q >> 2) & 1), sb = sa | 4;
    const bool q1 = (q >> 1) & 1, s2 = (lane >> 2) & 1;
    u32* xr = xo + (size_t)t * 2048;
    u32* xpr = xpo + (size_t)t * 2048;
    const uint2* sw2 = (const uint2*)s_w;
#pragma unroll
    for (int j = 0; j < GLU_WPT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int wo = 1024 * h + 128 * (wt * GLU_WPT + j) + 64 * m + 2 * lane;
          const uint2 w = sw2[wo >> 1];
          const float4 xv = a[j][h][m];
          const u32 w0 = glu_y2(xv.x, xv.y, rstd, w.x), w1 = glu_y2(xv.z, xv.w, rstd, w.y);
          const u32 v1 = __shfl_sync(0xffffffffu, s2 ? w1 : w0, q1 ? sb : sa);
          const u32 v2 = __shfl_sync(0xffffffffu, s2 ? w0 : w1, q1 ? sa : sb);
          if (live) {
            *(uint2*)(xr + wo) = make_uint2(w0, w1);
            *(uint2*)(xpr + wo) = q1 ? make_uint2(v2, v1) : make_uint2(v1, v2);
          }
        }
    return;
  }
  // ---- routing CTA: route (one warp per token); lanes 0..7 take their slot's rank in its local expert (atomicAdd on
  // cnt[32 + e], atomic order like route_kernel's shared atomics); one release per CTA on cnt[0]; after every routing CTA
  // has released, each routing warp builds route_kernel's table from the 32 counts and writes pos / row_tok for its slots.
  const int t = (int)blockIdx.x * 8 + warp;
  const int ls = *ls_ptr;
  float g1 = 0.f, g2 = 0.f;
  if (blockIdx.x == 0 && warp == 0) { g1 = gs1[lane]; g2 = gs2[lane]; }
#if GLU_PDL
  if (tid < 8) asm volatile("prefetch.global.L2 [%0];" :: "l"(bias + 32 * tid));
  pdl_wait();     // no global writes before this point
#endif
#if GLU_DSC
  for (int i = (int)blockIdx.x * 256 + tid; i < hlines; i += (int)gridDim.x * 256) glu_discard(hdis + (size_t)i * 128);
#endif
  pdl_launch();   // fused_kernel (PDL) may start: it acquire-polls cnt[0] before its first ids read
  if (blockIdx.x == 0) meta[META_DONE + tid] = 0;
  int e = 0, r = -1;
  if (t < T) {
    e = (glu_route_row(pc, ld, 4096, T, bias, ids, tw, lane, t) - ls) & 255;
#if GLU_DSC
    if (lane < 16) glu_discard(pc + (size_t)t * ld + 4096 + 32 * lane);   // dsc: row t's router logits (2 KB) are consumed
#endif
    if (lane < 8 && e < 32) r = atomicAdd(cnt + 32 + e, 1) & (GLU_ARR - 1);   // rank (other warps' arrivals add GLU_ARR)
  }
  if (tid < 64 && (int)blockIdx.x * 64 + tid < P) ss[(int)blockIdx.x * 64 + tid] = 0.f;
  __syncthreads();
  if (warp == 0) glu_red_relaxed(cnt + 32 + lane, GLU_ARR);   // v4: this CTA's arrival, after all its warps' rank atomics
  if (t < T) {
    // route_kernel's table: active experts by count desc, lower index first on ties (key (c << 5) | (31 - e));
    // exclusive scans of rows / passes in that order (v2: counts from the self-validating counters, no CTA barrier)
    const int cf = glu_cnt_wait(cnt, lane, GLU_AW * nR, 32), kf = (cf << 5) | (31 - lane), pf = (cf + PASS_TOK - 1) >> PASS_SHIFT;
    int ap = 0, base = 0, cpp = 0;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      const int kk = __shfl_sync(0xffffffffu, kf, k), pk = __shfl_sync(0xffffffffu, pf, k);
      if (kk > kf) { ++ap; base += kk >> 5; cpp += pk; }
    }
    const int tr = __reduce_add_sync(0xffffffffu, cf), tp = __reduce_add_sync(0xffffffffu, pf);
    const int n = __popc(__ballot_sync(0xffffffffu, cf > 0));
    const int pb = __shfl_sync(0xffffffffu, base, e & 31);
    if (lane < 8) {
      const int p = r >= 0 ? pb + r : -1;
      meta[META_POS + t * 8 + lane] = p;
      if (p >= 0) meta[META_POS + P + p] = t;
    }
    if (t == 0) {
      int4* info = (int4*)(meta + META_INFO);
      if (cf > 0) {
        info[2 * ap] = make_int4(lane, cf, base, cpp);
        info[2 * ap + 1] = make_int4(__float_as_int(bf2f(f2bf(g1)) * 256.f), __float_as_int(bf2f(f2bf(g2)) * 256.f), 0, 0);
      }
      if (lane == 0) {
        info[2 * n] = make_int4(0, 0, tr, tp);
        info[2 * n + 1] = make_int4(0, 0, 0, 0);
        *(int4*)meta = make_int4(n, 0, 0, 0);
      }
    }
  }
}
'''
_MB_ROUTE = _cuda_variant(_glu_fn(ROUTER_SRC, 'extern "C" __global__ void __launch_bounds__(256) route_rows_cat('), (
    ('extern "C" __global__ void __launch_bounds__(256) route_rows_cat(const float* __restrict__ pc, int ld, int off, int T,\nconst float* __restrict__ bias, int* __restrict__ ids,\nfloat* __restrict__ tw) {\nconst int lane = threadIdx.x & 31;\nconst int t = blockIdx.x * 8 + (threadIdx.x >> 5);\n', '__device__ __forceinline__ int glu_route_row(const float* __restrict__ pc, int ld, int off, int T,\nconst float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ tw, int lane, int t) {\n'),
    ('if (t >= T) return;', 'if (t >= T) return 0;'),
    ('const int mine = top8_keys(k, lane);', 'const int mine = top8_keys_v2(k, lane);'),
    ('_shfl_sync(FULL, sc[i], mine & 31); if ((mine >> 5) == i) s = v; }\nif (lane >= 8) s = 0.f;\nwrite_top8(mine, s, lane, ids + (size_t)t * 8, tw + (size_t)t * 8);\n}', '_shfl_sync(FULL, sc[i], mine & 31); if ((mine >> 5) == i) s = v; }\nif (lane >= 8) s = 0.f;\nwrite_top8(mine, s, lane, ids + (size_t)t * 8, tw + (size_t)t * 8);\nreturn mine;\n}\n'),
))
_MB_ROUTER_HEADS = ('__device__ __forceinline__ u32 ord_key(float f) {', '__device__ __forceinline__ int top8_keys(u32 (&k)[8], int lane) {', '__device__ __forceinline__ float sigm(float l) {', '__device__ __forceinline__ void write_top8(int mine, float s, int lane, int* ids_out, float* tw_out) {', '__device__ __forceinline__ float rcp_rn_fast(float x) {')
_MB_GLU_SRC = _MB_GLU_BODY + '\n// ---- GLU128: router device code (ROUTER_SRC, RRCF fast route_rows_cat) and route_kernel block 0 ----\n#define FULL 0xffffffffu\n#define RMULT 0.1767766952966369f\n' + "".join(_glu_fn(ROUTER_SRC, h)+"\n" for h in _MB_ROUTER_HEADS) + _MB_TOP8_V2 + "\n" + _MB_ROUTE + _MB_GLU_KERNEL

def _mb_source():
  prefix = '#define NTMAX_ 4\n#define MINB_ 2\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS 0\n#define GP2X_CIL 1\n#define GP2X_WARM 0\n#define GLU_NW 8\n#define GLU_PDL 1\n#define GLU_FSLEEP 128\n#define GLU_DSC 1\n'
  return prefix + _MB_GLU_SRC.replace('%RS_ASM%', _mb_rs_cil(_gp2_rs_asm(ssm=True, snt=5, soff=_MX_SMEM_CTA)))

def _mb_prepare(st, weights):
  st['_mb_on'] = False
  try:
    if not (st.get('_gp2_fc') and st.get('_gp2_p2') and st.get('_pcl')):
      return
    dev = weights['w13'].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _MxMod(_mb_source(), didx, glu=True)
    if mod.occ < 2:
      raise RuntimeError('MOEBLK2 occupancy below two CTAs per SM')
    mod.key = (1, 1, 4, 0, 1)
    mod.glu = mod.get_function('glu_kernel')
    _C3_GP2_PTRS.add(int(mod.get_function('combine_kernel').ptr))
    _mb_cil_weights(st)
    st['_mb_mod'] = mod
    st['_mb_on'] = True
    print('MOEBLK2 fixed enabled', {'occ': mod.occ, 'smem': mod.smem, 'fresh_counter': True}, flush=True)
  except Exception as error:
    st['_fast_errors']['moeblk2'] = repr(error)[:500]

def _mb_cil_weights(st):
    gx = st.get('_mbcil')
    if gx is None:
        gx = {}
        for name in ('w13', 'w2'):
            w = st['_gp2'][name + '_w']                      # int32 [E, T, 64, 32, 4] (chunk, lane, 16 B per tile)
            E, T = int(w.shape[0]), int(w.shape[1])
            assert tuple(w.shape[2:]) == (64, 32, 4) and T % 8 == 0 and w.is_contiguous(), tuple(w.shape)
            gx[name] = w.view(E, T // 8, 8, 64, 32, 4).permute(0, 1, 3, 2, 4, 5).contiguous()
        st['_mbcil'] = gx
    return gx
def _mb_fc(key, mod, st, didx, sp, M, x, xp, tw, meta, ss, ls, ids, inter, y, out, cnt=None):
    """fused_kernel + combine_kernel of module `mod` (cil: the interleaved weights; cnt: the GLU counter argument; dsc:
    combine discards the dead inter / y rows and x / xp after its reads)."""
    sub = st['_gp2']
    if key[0]:
        gx = _mb_cil_weights(st)
        w13, w2 = gx['w13'], gx['w2']
    else:
        w13, w2 = sub['w13_w'], sub['w2_w']
    i32 = np.int32
    grid = _MX_SMS[didx] * 2
    qoff = grid if mod.occ * _MX_SMS[didx] >= grid else 0
    g = () if cnt is None else (cnt.data_ptr(),)
    d = (inter.data_ptr(), x.data_ptr(), xp.data_ptr()) if key[4] else ()
    _mx_launch(mod.get_function('fused_kernel'), grid, 256, mod.smem, sp, (w13.data_ptr(), sub['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(), w2.data_ptr(), sub['w2_s'].data_ptr(), y.data_ptr(), st['nw'].data_ptr(), ss.data_ptr(), meta.data_ptr(), ls.data_ptr(), i32(M), ids.data_ptr(), i32(32), w13.data_ptr(), sub['w13_s'].data_ptr(), w2.data_ptr(), sub['w2_s'].data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), i32(qoff), xp.data_ptr()) + g, pdl=st['_mx']['pdl'])
    _mx_launch(mod.get_function('combine_kernel'), M, 256, 0, sp, (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M)) + g + d, pdl=st['_mx']['pdl'])
    return out
def _glu_launch(mod, pc, T, st, ls, ids, tw, x, xp, ss, meta, cnt, sp, h=None):
    i32 = np.int32   # GLU_NW 8: grid = T / 8 routing CTAs + T norm CTAs; PDL (GLU_PDL 1); dsc: + h to discard
    d = ()
    if mod.key[4]:
        ok = h is not None and h.is_contiguous() and h.data_ptr() % 128 == 0 and (h.numel() * h.element_size()) % 128 == 0
        d = (h.data_ptr() if ok else 0, i32((h.numel() * h.element_size()) // 128 if ok else 0))
    _mx_launch(mod.glu, (T + 7) // 8 + T, 256, 0, sp,
               (pc.data_ptr(), i32(pc.stride(0)), i32(T), st['rt']['bias'].data_ptr(), ids.data_ptr(), tw.data_ptr(),
                st['w_pre_expert'].data_ptr(), x.data_ptr(), xp.data_ptr(), ss.data_ptr(), ls.data_ptr(),
                meta.data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), cnt.data_ptr()) + d, pdl=True)
def _mb_glu_moe(pc, ls, st, T, key, h=None):
    """GLU path from the pool_cat output pc: glu_kernel, fused, combine (module `key`). Returns (MoE output, ids).
    dsc modules discard pc and h (dead: the caller must not read them afterwards) and, in combine, inter / y / x / xp."""
    dev = pc.device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = st['_mb_mod']
    P = T * 8
    bf = torch.bfloat16
    ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
    tw = torch.empty((T, 8), dtype=torch.float32, device=dev)
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty((P, 256), dtype=torch.float32, device=dev)
    x = torch.empty((T, H), dtype=bf, device=dev)
    xp = torch.empty_like(x)
    inter = torch.empty((P, I), dtype=bf, device=dev)
    y = torch.empty((P, H), dtype=bf, device=dev)
    out = torch.empty_like(x)
    cnt = torch.zeros(64, dtype=torch.int32, device=dev)  # fresh per-call ownership; extra zero initialization
    sp = torch.cuda.current_stream(dev).cuda_stream
    _glu_launch(mod, pc, T, st, ls, ids, tw, x, xp, ss, meta, cnt, sp, h)
    _mb_fc(key, mod, st, didx, sp, T, x, xp, tw, meta, ss, ls, ids, inter, y, out, cnt)
    return out, ids
def _mb_kernel_fn(data, st):
    T = data['config']['tokens']
    key = (1, 1, 4, 0, 1)
    # GLU path (T = 128 / 256): _pcl_kernel_fn's body up to the pool_cat GEMM, then glu_kernel, fused and combine on the
    # main stream (no side stream), the unpooler and boundary_ffn as before
    qkv = _dense('qkv_gate', data['attn_input'], st)
    o_in = attention(data, qkv)
    a = _dense('o', o_in.reshape(T, 1024), st)
    s1, h, h32 = boundary_attn(a, data['stream'], st['alpha1'], st['beta1'], st['w_pre_ffn'], False)
    pc = _pcl_mm(h, st, T)
    out, ids = _mb_glu_moe(pc, data['local_start'], st, T, key, h)   # dsc: pc and h are dead after this
    f = _dense('unpooler', out, st)
    s2, o = boundary_ffn(f, s1, st['alpha2'], st['beta2'], st['w_post_ffn'], st['w_next'], HIDDEN)
    return (o, s2, ids)

def _dense_shared_projection_helper(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _dense_shared_verify_onehot(_call_launch_raw, ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _call_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def _dense_shared_verify_random(_call_launch_raw, ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if _call_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def _dense_shared_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _dense_shared_bf16_bytes(_call_to_i16, v):
    r, c = v.shape[:2]
    words = _call_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def _dense_shared_m32x_c12_bytes(_call_m32x_to_i32, v, decode=0):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _call_m32x_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def _dense_shared_m32x_c12_unpack(data, base, esc, decode=0):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _dense_shared_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def _dense_shared_m32x_pack_format(_call_m32x_m32x_units, _call_m32x_bf16_bytes, _call_m32x_c12_bytes, _call_m32x_c12_unpack, _call_m32x_m32x_table, w, fmt, layout=0, decode=2):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_call_m32x_m32x_units(hi), _call_m32x_m32x_units(lo)]
    else:
        mats = [_call_m32x_m32x_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([_call_m32x_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _call_m32x_c12_bytes(v, decode)
        if not torch.equal(_call_m32x_c12_unpack(data, base, esc, decode), v):
            return None
        if decode in (1, 2, 4) and (not 1 <= base <= 119):
            return None
        parts.append(data)
        if decode in (1, 2, 4):
            scale = 127 + 2 * (base - 64) << 7
            tabs.append(scale | scale << 16)
        elif decode in (3, 5):
            tabs.append(base * 16843009)
        else:
            tabs.append(_call_m32x_m32x_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _dense_shared_units(w, layout=0):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _dense_shared_verify_onehot_2(_call_launch_raw, _diagnostic_0, ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        _launch_rc = _call_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg)
        if _launch_rc != 0:
            raise RuntimeError(f'{_diagnostic_0}{_launch_rc}')
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def _dense_shared_verify_random_2(_call_launch_raw, _diagnostic_0, ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        _launch_rc = _call_launch_raw(ext, inst_id, sp, x, out, n, cfg)
        if _launch_rc != 0:
            raise RuntimeError(f'{_diagnostic_0}{_launch_rc}')
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def _dense_shared_c12_bytes(_call__to_i32, v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _call__to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def _dense_shared_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _dense_shared_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def _dense_shared_pack_format(_call_units, _call_bf16_bytes, _call_c12_bytes, _call_c12_unpack, _call_table, w, fmt):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_call_units(hi), _call_units(lo)]
    else:
        mats = [_call_units(w)]
    if fmt in (0, 2):
        data = torch.cat([_call_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _call_c12_bytes(v)
        if not torch.equal(_call_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_call_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _dense_shared_plan(_call_rows, _call_pack_format, _call_stream, _call_verify_onehot, _call_exact, _call_verify_random, ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _call_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _call_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _call_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _call_verify_onehot(ext, inst_id[inst], sp, _call_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _call_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

def _dense_shared_units_2(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _dense_shared_pack_format_2(_call_units, _call_bf16_bytes, _call_c12_bytes, _call_c12_unpack, _call_table, w, fmt, layout=0, decode=2):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_call_units(hi), _call_units(lo)]
    else:
        mats = [_call_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([_call_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _call_c12_bytes(v, decode)
        if not torch.equal(_call_c12_unpack(data, base, esc, decode), v):
            return None
        if decode in (1, 2, 4) and (not 1 <= base <= 119):
            return None
        parts.append(data)
        if decode in (1, 2, 4):
            scale = 127 + 2 * (base - 64) << 7
            tabs.append(scale | scale << 16)
        elif decode in (3, 5):
            tabs.append(base << 8 | base << 24)
        else:
            tabs.append(_call_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _dense_shared_table_2(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def _dense_shared_projection_helper_2(weight) -> torch.Tensor:
    columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()

def _source_mmp_pdl_body(source):
  # Reuse mm_body; preserve the existing PDL weight-before-wait staging.
  activation = '''#pragma unroll
for (int n = 0; n < NT; ++n) { rx[d][n][0] = ldx(xp[n] + c * 8); rx[d][n][1] = ldx(xp[n] + c * 8 + 1); }
'''
  assert source.count(activation) == 2
  source = source.replace(activation, '', 1)
  source = _cuda_variant(source, (
    ('''// out[t][n] = sum_k W[n][k] x[t][k], t < m <= 8*NT. wf: fragment-ordered weights [N/16][K/64][4][32] uint4.
''', '''__device__ __forceinline__ uint4 lpp_ldx(const uint4* p) {
uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
'''),
    ('''void mm_body(''', '''void mm_body_pdl('''),
    ('''int m, int N) {
constexpr int NCH''', '''int m, int N) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int NCH'''),
    ('''constexpr int NW = KS * SPC;
extern __shared__ float red[];                      // [NW][NT][4][32]''', '''extern __shared__ float red[];'''),
    ('''float acc[2][NT][4];''', '''#pragma unroll
for (int i = DEPTH; i < NMINE; ++i) {
const int c = j + i * KS;
if (lane < 16) asm volatile("prefetch.global.L2 [%0];" :: "l"(wp - lane + (size_t)c * 128 + lane * 8) : "memory");
}
if (m == 0x7fffffff) asm volatile("trap;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int d = 0; d < DEPTH; ++d) {
if (d < NMINE) {
const int c = j + d * KS;
#pragma unroll
for (int n = 0; n < NT; ++n) { rx[d][n][0] = lpp_ldx(xp[n] + c * 8); rx[d][n][1] = lpp_ldx(xp[n] + c * 8 + 1); }
}
}
float acc[2][NT][4];'''),
  ))
  return source.replace(' = ldx(', ' = lpp_ldx(').rstrip('\n') + '\n'

_MMP8_SRC = ('''typedef unsigned int u32;
''' + _dd_blk097 + '''__device__ __forceinline__ uint4 ldx(const uint4* p) {
uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
''' + _dd_blk057 + '''''') + _source_mmp_pdl_body(_src_f2bf) + '''extern "C" __global__ void __launch_bounds__(512, 1) mmp_pdl_4096_1_16_1_4(const uint4* wf, const u16* x, u16* out, int m, int N) { mm_body_pdl<4096,1,16,1,4>(wf, x, out, m, N); }
'''

_MMP8_MODULES = {}
def _mmp8_prepare(st, weights):
  weight = st['unpooler_slice']
  if weight.dtype != torch.bfloat16 or tuple(weight.shape) != (1024, 4096):
    return
  dev = weight.device
  didx = dev.index if dev.index is not None else torch.cuda.current_device()
  if didx not in _MMP8_MODULES:
    with cupy.cuda.Device(didx):
      cubin, _ = _cupy_compiler.compile_using_nvrtc(_MMP8_SRC, options=('--std=c++17',), arch=90)
      mod = _cupy_function.Module()
      mod.load(cubin)
      fn = mod.get_function('mmp_pdl_4096_1_16_1_4')
      err, = cu.cuFuncSetAttribute(cu.CUfunction(fn.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 8192)
      if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError('MMP8 shared memory attribute failed: %s' % err)
    _MMP8_MODULES[didx] = (fn, mod)
  st['_mmp8'] = _MMP8_MODULES[didx]
  print('MMP8 prepared', didx, flush=True)

def _mmp8_run(x, st):
  fn, _ = st['_mmp8']
  out = torch.empty((8, 1024), dtype=torch.bfloat16, device=x.device)
  stream = torch.cuda.current_stream(x.device).cuda_stream
  _launch(fn, 64, 512, 8192, stream, (st['mmw_unpooler_slice']['frag'].data_ptr(), x.data_ptr(), out.data_ptr(), np.int32(8), np.int32(1024)), pdl=True)
  return out

from functools import partial as _dense_partial
_dsw_d_u16 = _dense_shared_projection_helper
_dsw_p_verify_onehot = _dense_partial(_dense_shared_verify_onehot, _dsw_p_launch_raw)
_dsw_p_verify_random = _dense_partial(_dense_shared_verify_random, _dsw_p_launch_raw)
_dsw_q_verify_onehot = _dense_partial(_dense_shared_verify_onehot, _dsw_q_launch_raw)
_dsw_q_verify_random = _dense_partial(_dense_shared_verify_random, _dsw_q_launch_raw)
_pp__to_i32 = _dense_shared_to_i32
_pp_b2p_tt_v10_m32x_m32x_c12_unpack = _dense_shared_m32x_c12_unpack
_pp_b2p_tt_v10_m32x_m32x_geometry = _dense_shared_geometry
_pp_b2p_tt_v10_m32x_m32x_to_i16 = _dense_shared_projection_helper
_pp_b2p_tt_v10_m32x_m32x_to_i32 = _dense_shared_to_i32
_pp_b2p_tt_v10_m32x_m32x_units = _dense_shared_units
_pp_b2q_tt_v10_m32x__q_verify_onehot = _dense_partial(_dense_shared_verify_onehot_2, _q16__q_launch_raw, '_pp_b2q_tt_v10_m32x__q_verify_onehot execution failed: status ')
_pp_b2q_tt_v10_m32x__q_verify_random = _dense_partial(_dense_shared_verify_random_2, _q16__q_launch_raw, '_pp_b2q_tt_v10_m32x__q_verify_random execution failed: status ')
_q16_m32x_c12_unpack = _dense_shared_m32x_c12_unpack
_q16_m32x_geometry = _dense_shared_geometry
_q16_m32x_to_i16 = _dense_shared_projection_helper
_q16_m32x_to_i32 = _dense_shared_to_i32
_q16_m32x_units = _dense_shared_units
_cps_cpstage___to_i16 = _dense_shared_projection_helper
_cps_cpstage___to_i32 = _dense_shared_to_i32
_cps_dd_cap2_b_cpssm_c12_unpack = _dense_shared_c12_unpack
_cps_dd_cap2_b_cpssm_exact = _dense_shared_exact
_cps_dd_cap2_b_cpssm_geometry = _dense_shared_geometry
_cps_dd_cap2_b_cpssm_units = _dense_shared_units_2
_pp_dd_decodediet_dd_cap2_b_cpssm_verify_onehot = _dense_partial(_dense_shared_verify_onehot_2, _cps_dd_cap2_b_cpssm_launch_raw, '_pp_dd_decodediet_dd_cap2_b_cpssm_verify_onehot execution failed: status ')
_pp_dd_decodediet_dd_cap2_b_cpssm_verify_random = _dense_partial(_dense_shared_verify_random_2, _cps_dd_cap2_b_cpssm_launch_raw, '_pp_dd_decodediet_dd_cap2_b_cpssm_verify_random execution failed: status ')
_pp_sm_geometry = _dense_shared_geometry
_pp_tt_v10_m32x_m32x_table = _dense_shared_table_2
_pp_tt_v10_m32x_m32x_to_i16 = _dense_shared_projection_helper
_pp_tt_v10_m32x_m32x_to_i32 = _dense_shared_to_i32
_pp_tt_v10_m32x_m32x_units = _dense_shared_units
_sm2_smallm2_exact = _dense_shared_exact
_sm2_smallm2_geometry = _dense_shared_geometry
_sm2_smallm2_table = _dense_shared_table_2
_sm2_smallm2_to_i16 = _dense_shared_projection_helper
_sm2_smallm2_to_i32 = _dense_shared_to_i32
_sm2_smallm2_units = _dense_shared_units_2
_pp_tt_v10_sm2_smallm2_verify_onehot = _dense_partial(_dense_shared_verify_onehot_2, _sm2_smallm2_launch_raw, '_pp_tt_v10_sm2_smallm2_verify_onehot execution failed: status ')
_pp_tt_v10_sm2_smallm2_verify_random = _dense_partial(_dense_shared_verify_random_2, _sm2_smallm2_launch_raw, '_pp_tt_v10_sm2_smallm2_verify_random execution failed: status ')
_pp_v18d__to_i16 = _dense_shared_projection_helper
_pp_v18d__to_i32 = _dense_shared_to_i32
_pp_v18d_v18d_native_c12_unpack = _dense_shared_c12_unpack
_pp_v18d_v18d_native_exact = _dense_shared_exact
_pp_v18d_v18d_native_geometry = _dense_shared_geometry
_pp_v18d_v18d_native_units = _dense_shared_units_2
_pp_v18d_v18d_native_verify_onehot = _dense_partial(_dense_shared_verify_onehot_2, _pp_v18d_v18d_native_launch_raw, '_pp_v18d_v18d_native_verify_onehot execution failed: status ')
_pp_v18d_v18d_native_verify_random = _dense_partial(_dense_shared_verify_random_2, _pp_v18d_v18d_native_launch_raw, '_pp_v18d_v18d_native_verify_random execution failed: status ')
_pp_v18s_exact = _dense_shared_exact
_pp_v18s_geometry = _dense_shared_geometry
_pp_v18s_table = _dense_shared_table_2
_pp_v18s_to_i16 = _dense_shared_projection_helper
_pp_v18s_to_i32 = _dense_shared_to_i32
_pp_v18s_units = _dense_shared_units_2
_pp_v18s_verify_onehot = _dense_partial(_dense_shared_verify_onehot_2, _pp_v18s_launch_raw, '_pp_v18s_verify_onehot execution failed: status ')
_pp_v18s_verify_random = _dense_partial(_dense_shared_verify_random_2, _pp_v18s_launch_raw, '_pp_v18s_verify_random execution failed: status ')
_r8_m128_pack_ol = _dense_shared_projection_helper_2
_r8_rt_b2o_pack_olayer = _dense_shared_projection_helper_2
_r8_rt_mt_wp0_geometry = _dense_shared_geometry
_r8_rt_mt_wp0_table = _dense_shared_table_2
_r8_rt_mt_wp0_to_i16 = _dense_shared_projection_helper
_r8_rt_mt_wp0_to_i32 = _dense_shared_to_i32
_r8_rt_mt_wp0_units = _dense_shared_units
_pp_b2p_tt_v10_m32x_m32x_bf16_bytes = _dense_partial(_dense_shared_bf16_bytes, _pp_b2p_tt_v10_m32x_m32x_to_i16)
_pp_b2p_tt_v10_m32x_m32x_c12_bytes = _dense_partial(_dense_shared_m32x_c12_bytes, _pp_b2p_tt_v10_m32x_m32x_to_i32)
_q16_m32x_bf16_bytes = _dense_partial(_dense_shared_bf16_bytes, _q16_m32x_to_i16)
_q16_m32x_c12_bytes = _dense_partial(_dense_shared_m32x_c12_bytes, _q16_m32x_to_i32)
_cps_dd_cap2_b_cpssm_bf16_bytes = _dense_partial(_dense_shared_bf16_bytes, _cps_cpstage___to_i16)
_cps_dd_cap2_b_cpssm_c12_bytes = _dense_partial(_dense_shared_c12_bytes, _cps_cpstage___to_i32)
_pp_tt_v10_m32x_m32x_bf16_bytes = _dense_partial(_dense_shared_bf16_bytes, _pp_tt_v10_m32x_m32x_to_i16)
_sm2_smallm2_bf16_bytes = _dense_partial(_dense_shared_bf16_bytes, _sm2_smallm2_to_i16)
_pp_v18d_v18d_native_bf16_bytes = _dense_partial(_dense_shared_bf16_bytes, _pp_v18d__to_i16)
_pp_v18d_v18d_native_c12_bytes = _dense_partial(_dense_shared_c12_bytes, _pp_v18d__to_i32)
_pp_v18s_bf16_bytes = _dense_partial(_dense_shared_bf16_bytes, _pp_v18s_to_i16)
_r8_rt_mt_wp0_bf16_bytes = _dense_partial(_dense_shared_bf16_bytes, _r8_rt_mt_wp0_to_i16)
_pp_b2p_tt_v10_m32x_m32x_pack_format = _dense_partial(_dense_shared_m32x_pack_format, _pp_b2p_tt_v10_m32x_m32x_units, _pp_b2p_tt_v10_m32x_m32x_bf16_bytes, _pp_b2p_tt_v10_m32x_m32x_c12_bytes, _pp_b2p_tt_v10_m32x_m32x_c12_unpack, _pp_b2p_tt_v10_m32x_m32x_table)
_q16_m32x_pack_format = _dense_partial(_dense_shared_m32x_pack_format, _q16_m32x_units, _q16_m32x_bf16_bytes, _q16_m32x_c12_bytes, _q16_m32x_c12_unpack, _q16_m32x_table)
_cps_dd_cap2_b_cpssm_pack_format = _dense_partial(_dense_shared_pack_format, _cps_dd_cap2_b_cpssm_units, _cps_dd_cap2_b_cpssm_bf16_bytes, _cps_dd_cap2_b_cpssm_c12_bytes, _cps_dd_cap2_b_cpssm_c12_unpack, _cps_dd_cap2_b_cpssm_table)
_pp_tt_v10_m32x_m32x_pack_format = _dense_partial(_dense_shared_pack_format_2, _pp_tt_v10_m32x_m32x_units, _pp_tt_v10_m32x_m32x_bf16_bytes, _pp_tt_v10_m32x_m32x_c12_bytes, _pp_tt_v10_m32x_m32x_c12_unpack, _pp_tt_v10_m32x_m32x_table)
_sm2_smallm2_pack_format = _dense_partial(_dense_shared_pack_format, _sm2_smallm2_units, _sm2_smallm2_bf16_bytes, _sm2_smallm2_c12_bytes, _sm2_smallm2_c12_unpack, _sm2_smallm2_table)
_pp_v18d_v18d_native_pack_format = _dense_partial(_dense_shared_pack_format, _pp_v18d_v18d_native_units, _pp_v18d_v18d_native_bf16_bytes, _pp_v18d_v18d_native_c12_bytes, _pp_v18d_v18d_native_c12_unpack, _pp_v18d_v18d_native_table)
_pp_v18s_pack_format = _dense_partial(_dense_shared_pack_format, _pp_v18s_units, _pp_v18s_bf16_bytes, _pp_v18s_c12_bytes, _pp_v18s_c12_unpack, _pp_v18s_table)
_r8_rt_mt_wp0_pack_format = _dense_partial(_dense_shared_pack_format_2, _r8_rt_mt_wp0_units, _r8_rt_mt_wp0_bf16_bytes, _r8_rt_mt_wp0_c12_bytes, _r8_rt_mt_wp0_c12_unpack, _r8_rt_mt_wp0_table)
_cps_dd_cap2_b_cpssm_plan = _dense_partial(_dense_shared_plan, _cps_dd_cap2_b_cpssm_rows, _cps_dd_cap2_b_cpssm_pack_format, _cps_dd_cap2_b_cpssm_stream, _pp_dd_decodediet_dd_cap2_b_cpssm_verify_onehot, _cps_dd_cap2_b_cpssm_exact, _pp_dd_decodediet_dd_cap2_b_cpssm_verify_random)
_sm2_smallm2_plan = _dense_partial(_dense_shared_plan, _sm2_smallm2_rows, _sm2_smallm2_pack_format, _sm2_smallm2_stream, _pp_tt_v10_sm2_smallm2_verify_onehot, _sm2_smallm2_exact, _pp_tt_v10_sm2_smallm2_verify_random)
_pp_v18d_v18d_native_plan = _dense_partial(_dense_shared_plan, _pp_v18d_v18d_native_rows, _pp_v18d_v18d_native_pack_format, _pp_v18d_v18d_native_stream, _pp_v18d_v18d_native_verify_onehot, _pp_v18d_v18d_native_exact, _pp_v18d_v18d_native_verify_random)
_pp_v18s_plan = _dense_partial(_dense_shared_plan, _pp_v18s_rows, _pp_v18s_pack_format, _pp_v18s_stream, _pp_v18s_verify_onehot, _pp_v18s_exact, _pp_v18s_verify_random)

# Resource queries happen only during prepare; kernel code and dispatch are unchanged.
_resource_original_prepare = prepare
def prepare(weights):
    st = _resource_original_prepare(weights)
    mod = st.get('_mb_mod')
    if mod is not None:
        try:
            fn = cu.CUfunction(int(mod.fns['fused_kernel'].ptr))
            attrs = {}
            for name, attr in [('num_regs', cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS), ('static_shared_bytes', cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)]:
                error, value = cu.cuFuncGetAttribute(attr, fn)
                if int(error) != 0:
                    raise RuntimeError('CUDA attribute query failed')
                attrs[name] = int(value)
            attrs.update(block_threads=256, grid_blocks=2 * int(_MX_SMS[torch.cuda.current_device()]), dynamic_shared_bytes=int(mod.smem), max_active_blocks_per_sm=int(mod.occ), mb_on=bool(st.get('_mb_on')))
            print('MOE_RESOURCE_DIAGNOSTIC', attrs, flush=True)
        except Exception as error:
            print('MOE_RESOURCE_DIAGNOSTIC_ERROR', type(error).__name__, flush=True)
    return st

# QKV128 RQ from chenwainuo in keell0renz/muse-open-kernel-challenge (Apache-2.0).
# https://github.com/keell0renz/muse-open-kernel-challenge
# Copyright 2026 teamkeell0renz (Bohdan Agarkov). SPDX-License-Identifier: Apache-2.0
# Modified: fixed QKV128/KS7, existing lossless packer, decoder/QDM adapter, 2026-11-04.
def _qr128_rqpack(w):
    n, k = w.shape
    fr = w.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(n // 16, k // 64, 4, 32, 8)
    v = (fr.view(torch.int16).int() & 65535).permute(0, 1, 3, 2, 4).contiguous().view(n // 16, k // 64, 32, 32)
    data, base, ex = _pp_v18d_v18d_native_c12_bytes(v)
    if not torch.equal(_pp_v18d_v18d_native_c12_unpack(data, base, ex), v):
        return None
    er, ec, lane, ev, xr = ex
    esc = torch.stack((er, ec, ev // 8, lane, ev % 8, xr), 1)
    lay = data.view(n // 128, 8, k // 64, 1536).permute(0, 2, 1, 3).contiguous()
    return (lay, base * 16843009, esc)

def _qr128_rqunpack(lay, tab, esc, n, k):
    data = lay.permute(0, 2, 1, 3).reshape(n // 16, k // 64, 3, 32, 16)
    er, ec, q, lane, ev, xr = esc.t()
    ex = (er, ec, lane, q * 8 + ev, xr)
    v = _pp_v18d_v18d_native_c12_unpack(data, tab & 255, ex)
    v = v.view(n // 16, k // 64, 32, 4, 8).permute(0, 1, 3, 2, 4)
    return v.reshape(n // 16, k // 64, 4, 8, 4, 2, 2, 2).permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(n, k)
def _qr128_rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
    G = KS * NB * 8
    if not len(esc6):
        return (torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.int32, device=dev), 0)
    tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
    nb, wt = (tile // 8, tile % 8)
    s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
    slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
    o = torch.argsort(slot * 65536 + u)
    slot, ent = (slot[o], ent[o])
    rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
    mx = int(rank.max()) + 1
    if mx > CAPT:
        return (None, mx)
    arr = torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.long, device=dev)
    arr[slot * CAPT + rank] = ent
    return (torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx)
_QR128_CUDA=(r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
const uint8_t* W;
const uint32_t* esc;
const uint32_t* esc2;
int ecap;
__nv_bfloat16* out;
int* cnt;
unsigned long long* prof;
uint32_t* sink;
int m, N, K, KC, NB, walias, ncnt;
uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
:: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
const uint32_t r = (nx >> 8) & 15u;
const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
const uint32_t ri = r >> 1;
asm volatile(
"{\n\t.reg .pred p;\n\t"
"setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
"setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
"setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
"setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
"setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
"setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
"setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
"setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
: "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
: "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
}
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
uint32_t d;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <> __device__ __forceinline__ void rq_wgmma<128>(float (&D)[64], const uint32_t* a, uint64_t desc, int scd) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
: "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
struct RqC {
static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;
static constexpr int XBS = MS * XB, WBS = MS * WB;
static constexpr int PTW = 68;
static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0);
};
extern "C" __global__ void __launch_bounds__(384,1) adopted_qkv128_rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
constexpr int NT=128,ST=5,GS=1,PRB=0,WM=0,INS=0,FL=42999939,MS=1;
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
constexpr bool MRG = (FL & 64) != 0;
constexpr bool RLAX = (FL & 128) != 0;
constexpr bool NOE = (FL & 512) != 0;
constexpr bool FX2 = (FL & 16384) != 0;
constexpr bool WK = (FL & 32768) != 0;
constexpr bool DILP = (FL & 4096) != 0;
constexpr bool WPF = (FL & 8192) != 0;
static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");
constexpr bool RES = PRB == 8 || PRB == 10;
constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;
constexpr bool WON = PRB != 7 && !RES;
constexpr bool SELF = PRB == 5 || PRB == 6;
constexpr bool HALF = (FL & 16) != 0;
static_assert(!(FL & 65536) || (NT == 128 && GS == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 && (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571))
|| (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved M128/ST5-8/selfzero full-output variants only");
constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;
static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");
constexpr int PW = H2 ? 4 : 8;
constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);
constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");
extern __shared__ __align__(1024) uint8_t smem[];
const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
const uint32_t ptab = bars + 24 * ST + 16;
uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
const int cb = nb * 128 + 64 * hh;
const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
const unsigned long long gt0 = INS ? rq_gt() : 0;
constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,
VASM = (FL & 8388608) != 0;
constexpr bool CURP = (FL & 33554432) != 0;
const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;
uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;
uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
if (CUR && warp < NW)
E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);
uint32_t hs = E4.x >> 17;
if (tid == (EARLY ? PW * 32 : 0)) {
for (int i = 0; i < ST; i++) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
}
asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
;
}
if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
__syncthreads();
const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
uint32_t ec0 = 0xffffffffu;
;
if (warp >= PW) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
if (warp == PW && lane == 0 && WON) {
const int nbw = p.walias ? nb % p.walias : nb;
const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
uint64_t pol = 0;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
''' + _dd_blk082 + r'''rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
;
}
rq_expect(full + 8 * slot, n * WB);
rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);
if (++slot == ST) { slot = 0; r++; }
}
;
;
} else if (warp == PW + 1 && lane == 0 && XON) {
uint64_t pol = 0;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
''' + _dd_blk082 + r'''rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);
;
}
rq_expect(full + 8 * slot, n * XB);
for (int j = 0; j < n; j++) {
rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);
}
if (++slot == ST) { slot = 0; r++; }
}
;
;
} else if (ZI && warp >= PW + 2) {
const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
__nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
asm volatile("bar.sync 4, 64;\n" ::: "memory");
if (t == 0) {
asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
uint32_t c = 0;
for (int it = 0; it < (1 << 22); it++) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
if ((int)c >= KS) break;
__nanosleep(128);
}
if ((int)c < KS) asm volatile("trap;");
asm volatile("fence.proxy.async.global;\n" ::: "memory");
asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
}
;
} else ;
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
;
const int g = warp >> 2, w = warp & 3;
int ei = 0;
uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
uint32_t Tb = p.Tb;
asm volatile("" : "+r"(Tb));
const uint32_t wl = wring + warp * 1536 + lane * 16;
const uint64_t xd0 = rq_desc(xring);
float D[ND];
uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
for (int j = 0; j < GS; j++)
#pragma unroll
for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
uint4 Q[GS][3];
#pragma unroll
for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
uint32_t sink = 0;
unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { ; } while (0)
#define RQ_T1(i) do { ; } while (0)
;
const unsigned long long gtl0 = INS ? rq_gt() : 0;
unsigned long long gtw0 = 0;
const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;
auto ldr = [&](int G) {
#pragma unroll
for (int j = 0; j < GS; j++) {
const int s = GS * G + j;
if (s < KCS) {
const int slot = RES ? 0 : (s / MS) % ST;
if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);
{
const uint32_t a = wl + slot * WBS + (s % MS) * WB;
Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
}
}
}
RQ_T1(1);
{
__syncwarp();
if (lane == 0) {
#pragma unroll
for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));
}
}
RQ_T1(2);
};
auto xrel = [&](int G) {
{
__syncwarp();
if (lane == 0) {
#pragma unroll
for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) {
const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);
rq_arrive_r(b);
}
}
}
RQ_T1(7);
};
auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
;
#pragma unroll
for (int j = 0; j < GS; j++) {
if (j < ns) {
{
{
uint32_t H[8];
rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);
rq_fixp8(H, GS * G + j, E4, hs);
rq_prmtA(Q[j][0], Q[j][1], H, A[j]);
}
}
}
}
RQ_T1(3);
};
auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {
constexpr int NS = decltype(NSC)::value;
rq_facc<ND>(D);
asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
for (int j = 0; j < NS; j++) {
const int s = GS * G + j;
const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);
#pragma unroll
for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
}
asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
rq_facc<ND>(D);
;
RQ_T1(5);
};
auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
for (int j = 0; j < GS; j++) rq_fa(A[j]);
};
{
uint32_t A2[GS][16];
#pragma unroll
for (int j = 0; j < GS; j++)
#pragma unroll
for (int i = 0; i < 16; i++) A2[j][i] = 0u;
auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
{
dec(G, decltype(NSC)::value, A);
mma(G, NSC, A);
if (G + 1 < NGT) ldr(G + 1);
asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
fa(Ap);
RQ_T1(6);
if (G > 0) xrel(G - 1);
}
};
using FULLR = std::integral_constant<int, GS>;
using ONER = std::integral_constant<int, 1>;
ldr(0);
;
int G = 0;
{
round(0, FULLR{}, A0, A1, A1);
G = 1;
#pragma unroll 1
for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
;
}
asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
rq_facc<ND>(D);
fa(A0); fa(A1); fa(A2);
xrel(NGT - 1);
}
;
const unsigned long long gtl1 = INS ? rq_gt() : 0;
RQ_T0();
{
;
{
const unsigned long long ce0 = INS ? clock64() : 0;
unsigned long long ce[5] = {0, 0, 0, 0, 0};
asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
;
const uint32_t slab = xring + g * XB;
const int j = lane >> 3, rr = lane & 7;
#pragma unroll
for (int pp = 0; pp < NT / 16; pp++) {
const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
;
if (w == 0 && lane == 0) {
{
uint32_t f = 0;
for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
if (!f) asm volatile("trap;");
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
;
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
:: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
;
asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
;
}
RQ_T1(8);
;
}
}
;
#undef RQ_T0
#undef RQ_T1
#endif
}
typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
static RqEnc enc = nullptr;
if (!enc) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
enc = (RqEnc)fn;
}
if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
cuuint32_t estr[2] = {1, 1};
return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
auto k = adopted_qkv128_rq;
if (info) {
cudaFuncAttributes a;
if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
if (info == 4) {
int nb = 0;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
return nb;
}
return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
}
if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
;
if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
RqTmap tx, to;
int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
if (r) return r;
r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);
if (r) return r;
static bool once = false;
if (!once) {
if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
once = true;
}
k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
const cudaError_t e = cudaGetLastError();
return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,
int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
RqP p = {};
if (!info) {
if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
const int64_t nl = KS * W.size(0) * 8;
if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
p.ncnt = (int)cnt.numel();
if (esc2.numel() && esc2.numel() < nl * 128) return -14;
p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;
p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
p.sink = (uint32_t*)sink.data_ptr();
p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);
}
switch (v) {
case 0: return rq_go<128,5,1,0,0,0,42999939,1>(p,x,out,(int)KS,(int)info);
}
return -2;
}
''')

# ---- lane verifymoe/mine: T=128 unpooler through the RQ kernel above ----------------------------------------------------
# The RQ128 kernel takes N, K and the K-split from the tensor shapes, so the QKV adapter pieces above serve the unpooler
# ([8192, 4096], 64 row blocks x KS 2 = 128 blocks, one wave on a 132-SM H200). Weights stay lossless (12-bit planes plus
# exact escape corrections, verified bit-exact in prepare); outputs are BF16 with split-K partials held in BF16 (allowed).
# Anything unsupported or failing a gate leaves the parent cuBLASLt unpooler path untouched.
_VD_ON = [True]
_VD_KS = 2
_vd_prior_prepare = prepare
_vd_prior_dense = _dense


def _vd_call(p, x):
    y = torch.empty((128, p['n']), dtype=torch.bfloat16, device=x.device)
    rc = p['ext'].rqrun(0, p['lay'], x, y, p['esc'], p['esc2'], p['cnt'], p['ks'], p['tab'], 0, p['empty'], p['sink'], 0)
    if rc:
        raise RuntimeError('VD RQ launch status %d' % rc)
    return y


def _dense(layer, x, st):
    p = st.get('_vd_unpool')
    if (p is not None and layer == 'unpooler' and tuple(x.shape) == (128, p['k']) and x.is_cuda and x.dtype == torch.bfloat16
            and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == p['lay'].device):
        return _vd_call(p, x)
    return _vd_prior_dense(layer, x, st)


def _vd_validate(p, w):
    n, k = w.shape
    eye = torch.zeros((128, k), device=w.device, dtype=torch.bfloat16)
    rr = torch.arange(128, device=w.device)
    for start in range(0, k, 128):
        eye.zero_()
        eye[rr, start + rr] = 8
        got = _vd_call(p, eye)
        want = w[:, start:start + 128].t() * 8
        if not bool(torch.isfinite(got).all()) or not torch.equal(got, want):
            raise RuntimeError('VD one-hot mismatch at %d' % start)
        if int(p['cnt'].abs().sum()):
            raise RuntimeError('VD counters not reset')
    if not _r8_check(lambda x, n_: _vd_call(p, x), 128, w, w.device):
        raise RuntimeError('VD parent random gate failed')
    gen = torch.Generator(device=w.device).manual_seed(9729)
    for scale in (1.0, 30.0):
        x = torch.randn((128, k), generator=gen, device=w.device)
        if scale != 1:
            x[:, torch.randperm(k, generator=gen, device=w.device)[:k // 100]] *= scale
        x = x.to(torch.bfloat16)
        got = _vd_call(p, x).double()
        ref = x.double() @ w.double().t()
        err = (got - ref).norm() / ref.norm().clamp_min(1e-30)
        row = ((got - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)).max()
        if not bool(torch.isfinite(got).all()) or float(err) > 0.008 or float(row) > 0.04:
            raise RuntimeError('VD native error %g/%g' % (float(err), float(row)))
        if int(p['cnt'].abs().sum()):
            raise RuntimeError('VD counters not reset')
    torch.cuda.synchronize(w.device)


def prepare(weights):
    st = _vd_prior_prepare(weights)
    w = weights.get('unpooler')
    if (not _VD_ON[0]) or w is None or w.dtype != torch.bfloat16 or tuple(w.shape) != (8192, 4096) or (not w.is_cuda) \
            or (torch.cuda.get_device_capability(w.device) != (9, 0)):
        return st
    if torch.cuda.get_device_properties(w.device).multi_processor_count < 128:
        return st
    try:
        if not bool(torch.isfinite(w).all()):
            return st
        with torch.cuda.device(w.device):
            n, k = w.shape
            pk = _qr128_rqpack(w.contiguous())
            if pk is None:
                raise RuntimeError('nonexact pack')
            lay, tab, esc6 = pk
            if not torch.equal(_qr128_rqunpack(lay, tab, esc6, n, k), w.view(torch.int16).int() & 65535):
                raise RuntimeError('reblock mismatch')
            esc2, mx = _qr128_rqesc2(esc6, n // 128, k // 64, _VD_KS, w.device)
            if esc2 is None:
                raise RuntimeError('per-lane escape overflow %d' % mx)
            esc = torch.full((_VD_KS * (n // 128) * 8 * 32 + 32,), -1, dtype=torch.int32, device=w.device)
            retained = sum((t.numel() * t.element_size() for t in (lay, esc, esc2)))
            if retained > w.numel() * w.element_size():
                raise RuntimeError('compressed storage exceeds original BF16')
            ext = (st.get('_qr128') or {}).get('ext')
            if ext is None:
                ext = load_inline('adopt_qkv128_' + hashlib.sha256(_QR128_CUDA.encode()).hexdigest()[:16], cpp_sources='int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);', cuda_sources=_QR128_CUDA, functions=['rqrun'], extra_cuda_cflags=['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr'], verbose=False)
            p = {'ext': ext, 'lay': lay, 'tab': tab, 'esc': esc, 'esc2': esc2, 'ks': _VD_KS, 'n': n, 'k': k,
                 'cnt': torch.zeros(8 * (n // 128), dtype=torch.int32, device=w.device),
                 'empty': torch.empty(0, dtype=torch.int64, device=w.device), 'sink': torch.zeros(4, dtype=torch.int32, device=w.device)}
            _vd_validate(p, w)
            st['_vd_unpool'] = p
            # the packed planes are what the RQ unpooler streams: an L2 prefetch hook should follow them, not the cuBLASLt weight
            st['_vm_pf_override'] = (int(lay.data_ptr()), int(lay.numel() * lay.element_size()))
            print('VD unpooler RQ active retained_bytes/max_lane_esc/grid', retained, mx, (n // 128) * _VD_KS, flush=True)
    except Exception as error:
        st.pop('_vd_unpool', None)
        st.pop('_vm_pf_override', None)
        print('VD fallback', repr(error)[:240], flush=True)
    return st
