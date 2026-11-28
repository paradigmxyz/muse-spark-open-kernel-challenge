import ctypes
import logging
import math
import struct
import torch
logger = logging.getLogger(__name__)
MIN_BATCH, MAX_BATCH = 1, 128
NEW_TOKENS = 8
_STATES = {}
_SRC = r"""
typedef unsigned int u32;typedef unsigned long long u64;typedef unsigned short u16;
#define HD 64
#define NEG_INF __int_as_float(0xff800000)
__device__ __forceinline__ u32 smem_u32(const void*p){return(u32)__cvta_generic_to_shared(p);}__device__ __forceinline__ void cp16(u32 dst,const void*src,int bytes){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(bytes):"memory");}__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;\n":::"memory");}template<int N
>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");}__device__ __forceinline__ void bar_sync(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}__device__ __forceinline__ u32 e4m3x2(float lo,
float hi){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return r;}__device__ __forceinline__ u32 e4m3x4(float a,float b,float c,float d){return e4m3x2(a,b)|(e4m3x2(c,d)<<16);}__device__ __forceinline__ float bf2f(u32 h){return __uint_as_float(h<<16);}__device__ __forceinline__ u16 f2bf(float f){u16 r;asm("cvt.rn.bf16.f32 %0, %1;":"=h"(r
):"f"(f));return r;}__device__ __forceinline__ u32 prmt(u32 a,u32 b,u32 s){u32 d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(s));return d;}__device__ __forceinline__ void fence_async(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}__device__ __forceinline__ void wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}__device__
__forceinline__ void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>__device__ __forceinline__ void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}template<int N>__device__ __forceinline__ void reg_fence(float(&r)[N]){for(int i=0;i<N;++i)asm volatile("":"+f"(r[i])::"memory");}__device__ __forceinline__
u64 gdesc(u32 addr,u32 lbo,u32 sbo,u32 mode){return(u64)((addr&0x3FFFFu)>>4)|((u64)(lbo>>4)<<16)|((u64)(sbo>>4)<<32)|((u64)mode<<62);}template<int ACC>__device__ __forceinline__ void wg_n64(float(&d)[32],const u32(&a)[4],u64 desc){if constexpr(ACC)asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),
"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));else asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n""wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n":"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),
"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}template<int ACC>__device__ __forceinline__ void wg_n72(float(&d)[36],const u32(&a)[4],u64 desc){if constexpr(ACC)asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),
"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));else asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n""wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n":"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[
9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}template<int
ACC>__device__ __forceinline__ void wgh_n64(u32(&d)[16],const u32(&a)[4],u64 desc){if constexpr(ACC)asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n":"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[
6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));else asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n""wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n":"=r"(d[0
]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}__device__ __forceinline__ void ldsm4t(u32 addr,u32&a,u32&b,u32&c,u32&d){asm volatile(
"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"r"(addr):"memory");}__device__ __forceinline__ void stsm4(u32 addr,u32 a,u32 b,u32 c,u32 d){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::"r"(addr),"r"(a),"r"(b),"r"(c),"r"(d):"memory");}__device__ __forceinline__ u32 wh_cvt(float hi,float
lo){u32 d;asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(d):"f"(hi),"f"(lo));return d;}__device__ __forceinline__ u32 wh_max(u32 a,u32 b){u32 d;asm("max.f16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));return d;}__device__ __forceinline__ u32 wh_fma(u32 a,u32 b,u32 c){u32 d;asm("fma.rn.f16x2 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(c));return d;}__device__ __forceinline__ float wh_lo(u32 h
){float f;asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t0;\n}":"=f"(f):"r"(h));return f;}__device__ __forceinline__ float wh_hi(u32 h){float f;asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t1;\n}":"=f"(f):"r"(h));return f;}
#define WG_VTB 2304
struct WGS{float o[36];float m[2];};struct WGC{u64 kd;u64 vd;u32 ldsm;u32 stsm;};__device__ __forceinline__ void wg_setup(WGS&w,WGC&c,u32 rb,u32 vb,int h,int wgw,int lane){for(int i=0;i<36;++i)w.o[i]=0.f;w.m[0]=w.m[1]=NEG_INF;const int k=lane>>3,r=lane&7;c.kd=gdesc(rb+h*64,16,1024,1);c.vd=gdesc(vb,128,256,0);c.ldsm=rb+8192+(8*k+r)*128+(((h*4+wgw)^r)<<4);c.stsm=vb+(2*wgw+(k&1))*
256+(k>>1)*128+r*16;}__device__ __forceinline__ void wg_ones(unsigned char*vt,int tw,int nblk=2){for(int i=tw;i<nblk*16;i+=128){const int blk=i>>4,part=i&15;*(uint4*)(vt+blk*WG_VTB+2048+part*16)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);}}struct XNop{__device__ __forceinline__ void operator()()const{}};
#define XD_REF 1144.f
template<class PRE=XNop,class PVF=XNop>__device__ __forceinline__ void xd_tile(WGS&w,const WGC&c,const u32(&qa)[2][4],u32 st,int q,int barid,bool need_mask,const int(&lo)[2],const int(&hi)[2],float sc,PRE pre=PRE(),PVF pvf=PVF()){constexpr int NW=16;u32 sh[NW];float s[32];const u64 dk=c.kd+(st>>4);wg_fence();wg_n64<0>(*(float(*)[32])s,qa[0],dk);wg_n64<1>(*(float(*)[32])s,qa[1],
dk+2);wg_commit();{u32 x[2][4];for(int nb=0;nb<2;++nb)ldsm4t(c.ldsm+st+nb*4096,x[nb][0],x[nb][1],x[nb][2],x[nb][3]);for(int nb=0;nb<2;++nb)stsm4(c.stsm+nb*WG_VTB,prmt(x[nb][0],x[nb][1],0x6420),prmt(x[nb][0],x[nb][1],0x7531),prmt(x[nb][2],x[nb][3],0x6420),prmt(x[nb][2],x[nb][3],0x7531));}wg_wait<0>();reg_fence(s);float alpha[2];u32 pa[2][4];if(need_mask){for(int i=0;i<8;++i)for(
int rh=0;rh<2;++rh)for(int e=0;e<2;++e){const int tt=8*i+2*q+e;if(tt<lo[rh]||tt>=hi[rh])s[4*i+2*rh+e]=NEG_INF;}}for(int j=0;j<NW;++j)sh[j]=wh_cvt(s[2*j+1],s[2*j]);u32 m0[4],m1[4];for(int j=0;j<4;++j){m0[j]=wh_max(sh[4*j],sh[4*j+2]);m1[j]=wh_max(sh[4*j+1],sh[4*j+3]);}m0[0]=wh_max(wh_max(m0[0],m0[1]),wh_max(m0[2],m0[3]));m1[0]=wh_max(wh_max(m1[0],m1[1]),wh_max(m1[2],m1[3]));u32
mm=wh_max(prmt(m0[0],m1[0],0x5410),prmt(m0[0],m1[0],0x7632));mm=wh_max(mm,__shfl_xor_sync(0xffffffffu,mm,1));mm=wh_max(mm,__shfl_xor_sync(0xffffffffu,mm,2));const float mt[2]={wh_lo(mm),wh_hi(mm)};u32 bias[2];for(int rh=0;rh<2;++rh){const float mnew=fmaxf(w.m[rh],ceilf(mt[rh]*sc*8.f)*0.125f);const float ms=mnew==NEG_INF?0.f:mnew;alpha[rh]=ex2(w.m[rh]-ms);w.m[rh]=mnew;bias[rh]=
wh_cvt(XD_REF-8.f*ms,XD_REF-8.f*ms);}const u32 sc8=wh_cvt(8.f*sc,8.f*sc);u32 yb[NW];for(int j=0;j<NW;++j)yb[j]=wh_max(wh_fma(sh[j],sc8,bias[j&1]),0x64006400u);for(int nb=0;nb<2;++nb){pa[nb][0]=prmt(yb[8*nb+0],yb[8*nb+2],0x6420);pa[nb][1]=prmt(yb[8*nb+1],yb[8*nb+3],0x6420);pa[nb][2]=prmt(yb[8*nb+4],yb[8*nb+6],0x6420);pa[nb][3]=prmt(yb[8*nb+5],yb[8*nb+7],0x6420);}fence_async();
bar_sync(barid,128);float t[36];wg_fence();wg_n72<0>(t,pa[0],c.vd);wg_n72<1>(t,pa[1],c.vd+(WG_VTB>>4));wg_commit();wg_wait<0>();reg_fence(t);for(int i=0;i<36;++i)w.o[i]=fmaf(w.o[i],alpha[(i>>1)&1],t[i]);}template<int QV>__device__ __forceinline__ void xd_tile2(WGS&w,const WGC&c,const u32(&qa)[2][4],u32 st0,u32 st1,int q,int barid,bool need_mask,int hi0,int hi1,float sc){u32 sh[
32];const u64 dk0=c.kd+(st0>>4),dk1=c.kd+(st1>>4);auto vt=[&](u32 st,int blk){u32 x[2][4];for(int nb=0;nb<2;++nb)ldsm4t(c.ldsm+st+nb*4096,x[nb][0],x[nb][1],x[nb][2],x[nb][3]);for(int nb=0;nb<2;++nb)stsm4(c.stsm+(blk+nb)*WG_VTB,prmt(x[nb][0],x[nb][1],0x6420),prmt(x[nb][0],x[nb][1],0x7531),prmt(x[nb][2],x[nb][3],0x6420),prmt(x[nb][2],x[nb][3],0x7531));};{wg_fence();wgh_n64<0>(*(
u32(*)[16])&sh[0],qa[0],dk0);wgh_n64<1>(*(u32(*)[16])&sh[0],qa[1],dk0+2);wgh_n64<0>(*(u32(*)[16])&sh[16],qa[0],dk1);wgh_n64<1>(*(u32(*)[16])&sh[16],qa[1],dk1+2);wg_commit();vt(st0,0);vt(st1,2);wg_wait<0>();for(int j=0;j<32;++j)asm volatile("":"+r"(sh[j])::"memory");}u32 m0=wh_max(wh_max(sh[0],sh[2]),wh_max(sh[4],sh[6])),m1=wh_max(wh_max(sh[1],sh[3]),wh_max(sh[5],sh[7]));for(int
j=8;j<32;j+=8){m0=wh_max(m0,wh_max(wh_max(sh[j],sh[j+2]),wh_max(sh[j+4],sh[j+6])));m1=wh_max(m1,wh_max(wh_max(sh[j+1],sh[j+3]),wh_max(sh[j+5],sh[j+7])));}u32 mm=wh_max(prmt(m0,m1,0x5410),prmt(m0,m1,0x7632));mm=wh_max(mm,__shfl_xor_sync(0xffffffffu,mm,1));mm=wh_max(mm,__shfl_xor_sync(0xffffffffu,mm,2));const float mt[2]={wh_lo(mm),wh_hi(mm)};float alpha[2];u32 bias[2];for(int rh
=0;rh<2;++rh){const float mnew=fmaxf(w.m[rh],ceilf(mt[rh]*sc*8.f)*0.125f);const float ms=mnew==NEG_INF?0.f:mnew;alpha[rh]=ex2(w.m[rh]-ms);w.m[rh]=mnew;bias[rh]=wh_cvt(XD_REF-8.f*ms,XD_REF-8.f*ms);}const u32 sc8=wh_cvt(8.f*sc,8.f*sc);for(int j=0;j<32;++j)sh[j]=wh_max(wh_fma(sh[j],sc8,bias[j&1]),0x64006400u);u32 pa[4][4];for(int nb=0;nb<4;++nb){pa[nb][0]=prmt(sh[8*nb+0],sh[8*nb+2
],0x6420);pa[nb][1]=prmt(sh[8*nb+1],sh[8*nb+3],0x6420);pa[nb][2]=prmt(sh[8*nb+4],sh[8*nb+6],0x6420);pa[nb][3]=prmt(sh[8*nb+5],sh[8*nb+7],0x6420);}fence_async();bar_sync(barid,128);float t[36];wg_fence();wg_n72<0>(t,pa[0],c.vd);wg_n72<1>(t,pa[1],c.vd+(WG_VTB>>4));wg_n72<1>(t,pa[2],c.vd+(2*WG_VTB>>4));wg_n72<1>(t,pa[3],c.vd+(3*WG_VTB>>4));wg_commit();wg_wait<0>();reg_fence(t);for
(int i=0;i<36;++i)w.o[i]=fmaf(w.o[i],alpha[(i>>1)&1],t[i]);}
#define XD_DST 5
#define XD_QV 2
#define XD_NEWW 512
#ifndef XD_OVH
#define XD_OVH 1024
#endif
#define XD_KMAX 5
#define XB_VS2 XC_END
template<bool B_>struct W2B{static constexpr bool v=B_;};
#define XD_L 8
#define XD_R 128
#define XD_TT 64
#define XD_STG 16384
#define XD_PFS 8
#define XD_PTW 80
#define XD_NVB 4
#define XD_SLOT (XD_R*(HD+2))
struct XP{const u16*qkv;const long long*cache_loc;const int*seq_lens;unsigned char*k_cache;unsigned char*v_cache;const float*k_scale;const float*v_scale;const int*page_table;u16*out;float*ws;int*counters;long long B,max_pages,hkv,qkv_stride,G,ptn;float sm_scale_log2;int comb_bytes;int hq;int pad;unsigned long long*tr;double inv_g;long long nu32;int*srtws;long long srtmax;};
__device__ __forceinline__ int xd_atom_relaxed(int*p,int v){int old;asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], %2;":"=r"(old):"l"(p),"r"(v):"memory");return old;}__device__ __forceinline__ void xd_fence_acqrel(){asm volatile("fence.acq_rel.gpu;":::"memory");}__device__ __forceinline__ int xd_ld_acquire(const int*p){int v;asm volatile(
"ld.acquire.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}__device__ __forceinline__ long long xd_fdiv(long long a,long long d){return(long long)((double)a/(double)d);}__device__ __forceinline__ void xd_prefetch_l2_last(const void*a){asm volatile("prefetch.global.L2::evict_last [%0];"::"l"(a));}__device__ __forceinline__ void xd_red_relaxed(int*p,int v){asm
volatile("red.relaxed.gpu.global.add.s32 [%0], %1;"::"l"(p),"r"(v):"memory");}template<int SSZ>__device__ __forceinline__ void xc_fetch(const XP&p,int hp,int G,int cf,int sl0,int own,int o0,int n,u32 sb,int t,int nthr){for(int k=0;k<n;++k){const int o=o0+k,j=o<own?o:o+1;const unsigned char*src=(const unsigned char*)(p.ws+(((long long)hp*G+cf+j)*2+(j==0?sl0:0))*XD_SLOT);for(int
off=t;off<SSZ/16;off+=nthr)cp16(sb+k*SSZ+off*16,src+off*16,16);}cp_commit();}__device__ __forceinline__ void cp16zp(u32 dst,const void*src,bool v,unsigned long long pol){asm volatile("{\n.reg .pred q;\nsetp.eq.b32 q, %2, 0;\ncp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, q, %3;\n}\n"::"r"(dst),"l"(src),"r"((int)v),"l"(pol):"memory");}__device__ __forceinline__
unsigned long long w11_pol(){unsigned long long p_;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(p_));return p_;}__device__ __forceinline__ uint2 xd_gate(const XP&p,int hp,int b,int r,int c4){const int j=r>>4,hl=r&15;return __ldg((const uint2*)(p.qkv+((long long)b*XD_L+j)*p.qkv_stride+(long long)(p.hq+2*p.hkv)*HD+(long long)(hp*16+hl)*HD+c4*4));}
__device__ __forceinline__ float xc_tanh(float x){float y;asm("tanh.approx.f32 %0, %1;":"=f"(y):"f"(x));return y;}__device__ __forceinline__ float xc_sig(float x){return fmaf(0.5f,xc_tanh(0.5f*x),0.5f);}__device__ __forceinline__ void xc_epi16(const XP&p,int hp,int b,int r,int c4,float4 acc,float inv,uint2 gr,bool store=true){const float a0=acc.x*inv,a1=acc.y*inv,a2=acc.z*inv,
a3=acc.w*inv;float ss=a0*a0+a1*a1+a2*a2+a3*a3;for(int off=1;off<16;off<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,off);if(!store)return;const float rs=rsqrtf(ss*(1.0f/HD)+1e-5f);const float y0=a0*rs*xc_sig(bf2f(gr.x&0xffff)),y1=a1*rs*xc_sig(bf2f(gr.x>>16));const float y2=a2*rs*xc_sig(bf2f(gr.y&0xffff)),y3=a3*rs*xc_sig(bf2f(gr.y>>16));const int j=r>>4,hl=r&15;*(uint2*)(p.out+((long
long)b*XD_L+j)*(p.hq*HD)+(long long)(hp*16+hl)*HD+c4*4)=make_uint2((u32)f2bf(y0)|((u32)f2bf(y1)<<16),(u32)f2bf(y2)|((u32)f2bf(y3)<<16));}template<int DST>__device__ __forceinline__ void xd_v8f(const XP&p){constexpr int L=XD_L,R=XD_R,TT=XD_TT,STG=XD_STG,PFS=XD_PFS,PTW=XD_PTW,NVB=XD_NVB;constexpr int NEWW=XD_NEWW,OVH=XD_OVH,PD=DST,SLOT=XD_SLOT;extern __shared__ __align__(1024)
unsigned char smx[];const u32 rb=(smem_u32(smx)+1023u)&~1023u;unsigned char*ring=smx+(rb-smem_u32(smx));unsigned char*vtb=ring+2*DST*STG;int*ptq=(int*)(vtb+4*NVB*WG_VTB);unsigned char*newraw=(unsigned char*)(ptq+2*PFS*PTW);float*red8=(float*)(newraw+2048);long long*pre=(long long*)(red8+512);int*sq=(int*)(pre+257);int*misc=sq+256;
#if XB_VS2
u32*vsp=(u32*)(pre+64);
#endif
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,tig=lane&3;const int li=warp>>3,wl=warp&7,h=wl>>2,mt=wl&3;const int wg=li*2+h;const int hp=blockIdx.y,c=blockIdx.x;const int B=(int)p.B,G=(int)p.G,hq=p.hq;const int rowbytes=(int)p.hkv*HD;const int qh=hp*16+h*8+g;const u32 lring=rb+li*DST*STG;const u32 vt0=smem_u32(vtb)+wg*NVB*WG_VTB;wg_ones(vtb+wg*NVB*WG_VTB,tid&127,
NVB);fence_async();if(warp==1){const unsigned long long rbt=(unsigned long long)p.hkv*HD;unsigned long long rb_[5],re_[5];rb_[0]=(unsigned long long)p.k_cache;re_[0]=rb_[0]+(unsigned long long)(u32)p.pad*rbt;rb_[1]=(unsigned long long)p.v_cache;re_[1]=rb_[1]+(unsigned long long)(u32)p.pad*rbt;rb_[2]=(unsigned long long)p.page_table;re_[2]=rb_[2]+(unsigned long long)p.ptn*4ull;
rb_[3]=(unsigned long long)p.qkv;re_[3]=rb_[3]+(unsigned long long)p.B*XD_L*p.qkv_stride*2ull;rb_[4]=(unsigned long long)p.out;re_[4]=rb_[4]+(unsigned long long)p.B*XD_L*p.hq*HD*2ull;int i_=(int)blockIdx.x+(int)p.G*lane;unsigned long long a_=0ull;bool on_=false;for(int r_=0;r_<5;++r_){const unsigned long long lo_=rb_[r_]&~0x1fffffull;const int n_=re_[r_]>rb_[r_]?(int)((re_[r_]-
lo_+0x1fffffull)>>21):0;const bool h_=!on_&&i_>=0&&i_<n_;unsigned long long x_=lo_+((unsigned long long)(i_>0?i_:0)<<21);x_=x_<rb_[r_]?rb_[r_]:x_;a_=h_?x_:a_;on_=on_||h_;i_-=n_;}asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %1, 0;\n @q prefetch.global.L2 [%0];\n}\n"::"l"(a_),"r"((unsigned)on_));}const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);if(warp==0){long long run_
=0;for(int b0=0;b0<B;b0+=32){const int b=b0+lane;long long u=0;if(b<B){const int s=__ldg(p.seq_lens+b)-8;sq[b]=s;u=(long long)s+NEWW+OVH;}long long x=u;for(int o=1;o<32;o<<=1){const long long y=__shfl_up_sync(0xffffffffu,x,o);if(lane>=o)x+=y;}if(b<B)pre[b]=run_+x-u;run_+=__shfl_sync(0xffffffffu,x,31);}if(lane==0)pre[B]=run_;
#if XB_VS2
if(B<=32&&run_<=(long long)p.nu32){const u32 NUu=(u32)run_;const u32 c0u=((u32)c*NUu)/(u32)G,c1u=((u32)(c+1)*NUu)/(u32)G;const int j=lane;const u32 pj=j<B?(u32)pre[j]:NUu;const u32 pd=__shfl_down_sync(0xffffffffu,pj,1);const u32 pj1=j+1<B?pd:NUu;const int bbeg=c0u<c1u?__popc(__ballot_sync(0xffffffffu,j>=1&&j<B&&pj<=c0u)):B;const int seqj=j<B?sq[j]:0;const u32 mx=max(c0u,pj);
const int NUbj=seqj+NEWW;const int u0j=max((int)(mx-pj)-OVH,0);const int u1j=(int)(min(c1u,pj+(u32)(OVH+NUbj))-pj)-OVH;const int npj=max(0,min(u1j,seqj)-u0j);const bool hn=u1j==NUbj;const int fl=(hn?1:0)|(mx==pj&&hn?2:0)|(pj<=c0u?4:0)|(j+1==B||pj1>=c1u?8:0);if(j<B&&j>=bbeg&&pj<c1u)*(int4*)(vsp+8+4*j)=make_int4(u0j,u1j,npj,fl);if(lane==0)*(uint4*)vsp=make_uint4(c0u,c1u,(u32)bbeg
,1u);}else if(lane==0)vsp[3]=0u;
#endif
}
#if XC_END
if(tid==0)misc[41]=0;
#endif
__syncthreads();const long long NU=pre[B];
#if XB_VS2
const uint4 vg=*(const uint4*)vsp;const bool vfast=vg.w!=0u;
#else
constexpr bool vfast=false;const uint4 vg=make_uint4(0u,0u,0u,0u);
#endif
long long c0,c1;if(vfast){c0=(long long)vg.x;c1=(long long)vg.y;}else if(NU<=(long long)p.nu32){c0=(long long)(((u32)c*(u32)NU)/(u32)G);c1=(long long)(((u32)(c+1)*(u32)NU)/(u32)G);}else{c0=(long long)c*NU/G;c1=(long long)(c+1)*NU/G;}int b_begin=0;if(vfast)b_begin=(int)vg.z;else if(c0<c1){for(int b0=1;b0<B;b0+=32){const int bb=b0+lane;b_begin+=__popc(__ballot_sync(0xffffffffu,bb
<B&&pre[bb]<=c0));}}else b_begin=B;const int cch=lane&7,cisv=(lane>>3)&1,tsel=lane>>4;const int tq0=wl+8*tsel;const unsigned long long csrc=(unsigned long long)(cisv?p.v_cache:p.k_cache)+hp*128+cch*16;const u32 cdst0=lring+cisv*(TT*128)+tq0*128+((cch^wl)<<4);const u32 ptq_l=smem_u32(ptq+li*PFS*PTW);const unsigned long long w11p=w11_pol();
#if XC_END
#else
int partial_cnt=0,first_seg=1;
#endif
#if XC_END
constexpr int SSZ=R*HD*2+2*R*4;constexpr int NSL=(2*DST*STG-12*R*4)/SSZ;int*cntA=p.counters+hp*2048;int*cntP=p.counters+hp*2048+512;int mid_pub=-1;
#endif
const float sc=p.sm_scale_log2*ksc;for(int b=b_begin;b<B;++b){if(pre[b]>=c1)break;const long long P0=pre[b];const int seq=sq[b];const long long NUb=(long long)seq+NEWW;
#if XB_VS2
long long u0,u1;int npast;bool has_new,complete;int first_seg;bool last_part;if(vfast){const int4 q4=*(const int4*)(vsp+8+4*b);u0=q4.x;u1=q4.y;npast=q4.z;has_new=(q4.w&1)!=0;complete=(q4.w&2)!=0;first_seg=(q4.w>>2)&1;last_part=(q4.w&8)!=0;}else{first_seg=pre[b]<=c0;last_part=b+1==B||pre[b+1]>=c1;u0=max(max(c0,P0)-P0-OVH,0LL);u1=min(c1,P0+OVH+NUb)-P0-OVH;npast=(int)max(0LL,min(
u1,(long long)seq)-u0);has_new=u1==NUb;complete=max(c0,P0)==P0&&has_new;}
#else
const long long u0=max(max(c0,P0)-P0-OVH,0LL),u1=min(c1,P0+OVH+NUb)-P0-OVH;const int npast=(int)max(0LL,min(u1,(long long)seq)-u0);const bool has_new=u1==NUb;const bool complete=max(c0,P0)==P0&&has_new;
#endif
const int ntp=(npast+TT-1)/TT;const int my_n=ntp>li?(ntp-li+1)>>1:0;const long long eb=(long long)b*p.max_pages+u0;const int shift=(int)(eb&3);const int*ptA=p.page_table+(eb-shift);const long long ptlim=p.ptn-(eb-shift);const u32 ptrd0=ptq_l+(shift+tq0)*4;auto pt_issue=[&](int t){if(t<my_n&&wl==(t&7)&&lane<17){const long long off=(long long)(li+2*t)*TT+4*lane;const bool ok=off+
4<=ptlim;cp16(ptq_l+((t&(PFS-1))*PTW+4*lane)*4,ok?(const void*)(ptA+off):(const void*)p.page_table,ok?16:0);}};auto issue_kv=[&](int t,int sl){if(t<my_n){const u32 rd=ptrd0+(t&(PFS-1))*(PTW*4);int e[4];for(int k=0;k<4;++k)asm volatile("ld.shared.b32 %0, [%1];":"=r"(e[k]):"r"(rd+64*k):"memory");const u32 d=cdst0+sl*STG;const int lim=npast-(li+2*t)*TT-tq0;for(int k=0;k<4;++k)
cp16zp(d+2048*k,(const void*)(csrc+(unsigned long long)(u32)e[k]*(u32)rowbytes),16*k<lim,w11p);}};int prow[DST-2][4];for(int t=0;t<DST-2;++t)for(int k=0;k<4;++k){const int x=(li+2*t)*TT+tq0+16*k;prow[t][k]=(t<my_n&&x<npast)?__ldg(p.page_table+eb+x):0;}auto kv_prologue=[&](){
#pragma unroll
for(int t=0;t<DST-2;++t){if(t<my_n){const u32 d=cdst0+t*STG;const int lim=npast-(li+2*t)*TT-tq0;for(int k=0;k<4;++k)cp16zp(d+2048*k,(const void*)(csrc+(unsigned long long)(u32)prow[t][k]*(u32)rowbytes),16*k<lim,w11p);}if(t==0){for(int t2=0;t2<PD;++t2)pt_issue(t2);}pt_issue(t+PD);cp_commit();}};uint2 qx[2][4];for(int rh=0;rh<2;++rh){const uint2*src=(const uint2*)(p.qkv+((long
long)b*L+2*mt+rh)*p.qkv_stride+(long long)qh*HD);for(int cg=0;cg<4;++cg)qx[rh][cg]=__ldg(src+4*cg+tig);}const int ntid=tid-256*(ntp&1);const bool nown=ntid>=0&&ntid<256;const int ni=(ntid>>5)&7,nhh=(ntid>>4)&1,nq4=ntid&15;uint2 kraw=make_uint2(0,0),vraw=make_uint2(0,0);long long crow=0;if(has_new&&nown){const u16*row=p.qkv+((long long)b*L+ni)*p.qkv_stride;const int kvg=hp*2+nhh
;kraw=__ldg((const uint2*)(row+(long long)(hq+kvg)*HD+nq4*4));vraw=__ldg((const uint2*)(row+(long long)(hq+p.hkv+kvg)*HD+nq4*4));crow=__ldg(p.cache_loc+(long long)b*L+ni);}if(tid<128){const int j=tid>>4,ln=tid&15;xd_prefetch_l2_last(p.qkv+((long long)b*L+j)*p.qkv_stride+(long long)(hq+2*p.hkv)*HD+(long long)hp*16*HD+ln*64);}if(has_new){float k0=bf2f(kraw.x&0xffff),k1=bf2f(kraw.
x>>16),k2=bf2f(kraw.y&0xffff),k3=bf2f(kraw.y>>16);red8[tid]=k0*k0+k1*k1+k2*k2+k3*k3;__syncwarp();float ss=0.f;const float4*rq=(const float4*)(red8+(tid&~15));for(int i=0;i<4;++i){const float4 x=rq[i];ss+=(x.x+x.y)+(x.z+x.w);}__syncwarp();if(nown){const float rs=rsqrtf(ss*(1.0f/HD)+1e-5f);const float ik=1.0f/ksc,iv=1.0f/vsc;const u32 kq=e4m3x4(k0*rs*ik,k1*rs*ik,k2*rs*ik,k3*rs*ik
);const u32 vq=e4m3x4(bf2f(vraw.x&0xffff)*iv,bf2f(vraw.x>>16)*iv,bf2f(vraw.y&0xffff)*iv,bf2f(vraw.y>>16)*iv);const int kvg=hp*2+nhh;*(u32*)(p.k_cache+crow*rowbytes+kvg*HD+nq4*4)=kq;*(u32*)(p.v_cache+crow*rowbytes+kvg*HD+nq4*4)=vq;const int ch=nhh*4+(nq4>>2),wi=(nq4&3)*4;*(u32*)(newraw+ni*128+((ch^ni)<<4)+wi)=kq;*(u32*)(newraw+1024+ni*128+((ch^ni)<<4)+wi)=vq;}}u32 qa[2][4];for(
int rh=0;rh<2;++rh){float f[16];for(int cg=0;cg<4;++cg){const uint2 x=qx[rh][cg];f[4*cg]=bf2f(x.x&0xffff);f[4*cg+1]=bf2f(x.x>>16);f[4*cg+2]=bf2f(x.y&0xffff);f[4*cg+3]=bf2f(x.y>>16);}float ss=0.f;for(int e=0;e<16;++e)ss+=f[e]*f[e];__syncwarp();red8[tid]=ss;__syncwarp();const float4 x4=*(const float4*)(red8+(tid&~3));ss=(x4.x+x4.y)+(x4.z+x4.w);const float rs=rsqrtf(ss*(1.0f/HD)+
1e-5f);u32 w[4];for(int e=0;e<4;++e)w[e]=e4m3x4(f[4*e]*rs,f[4*e+1]*rs,f[4*e+2]*rs,f[4*e+3]*rs);qa[0][rh]=w[0];qa[0][2+rh]=w[1];qa[1][rh]=w[2];qa[1][2+rh]=w[3];}kv_prologue();
#if!XC_END
if(tid==256&&!complete){const int q=partial_cnt;const long long cfl=xd_fdiv((pre[b]+1)*G-1,NU);const int P=(int)(xd_fdiv(pre[b+1]*G-1,NU)-cfl)+1;misc[16+4*q]=P;misc[17+4*q]=(int)cfl;misc[18+4*q]=xd_fdiv(cfl*NU,G)<pre[b]?1:0;misc[19+4*q]=max(max(max(1,min(R,p.comb_bytes/(P*HD*4))),(R+P-1)/P),(R+XD_KMAX-1)/XD_KMAX);}
#endif
#if XC_END
if(tid==0&&mid_pub>=0){xd_fence_acqrel();xd_red_relaxed(cntP+mid_pub,misc[43]);}mid_pub=-1;if(tid==256&&!complete){const int cfl=(int)xd_fdiv((pre[b]+1)*G-1,NU),clast=(int)xd_fdiv(pre[b+1]*G-1,NU);const int cn=(int)xd_fdiv((long long)cfl*NU,G),cl1=(int)xd_fdiv((long long)(clast+1)*NU,G);const int P=clast-cfl+1;misc[32]=P;misc[33]=cfl;misc[34]=cn<pre[b]?1:0;misc[35]=P-(cl1>pre[b
+1]?1:0);misc[36]=P<=NSL+1?1<<(c-cfl):1;}
#endif
WGS ws;WGC wc;wg_setup(ws,wc,rb,vt0,h,mt,lane);int scur=0,siss=DST-2;const int npair=(my_n+1)>>1;auto pair_body=[&](int pp,auto mk){cp_wait<DST-4>();fence_async();bar_sync(1+li,256);for(int x=0;x<2;++x){const int t=2*pp+DST-2+x;issue_kv(t,siss);pt_issue(t+PD);cp_commit();siss=siss==DST-1?0:siss+1;}const u32 st0=(u32)((li*DST+scur)*STG);scur=scur==DST-1?0:scur+1;const bool two=2
*pp+1<my_n;const u32 st1=two?(u32)((li*DST+scur)*STG):st0;scur=scur==DST-1?0:scur+1;const int hi0=npast-(li+4*pp)*TT;const int hi1=two?hi0-2*TT:0;xd_tile2<XD_QV>(ws,wc,qa,st0,st1,tig,3+wg,decltype(mk)::v&&hi1<TT,hi0,hi1,sc);};for(int pp=0;pp<npair-1;++pp)pair_body(pp,W2B<false>());
#if XC_END
const bool endp=last_part&&!complete;int r_old=0;if(tid==256&&endp)r_old=xd_atom_relaxed(cntA+b,1);
#endif
if(npair>0){const int pp=npair-1;if(2*pp+1<my_n)cp_wait<2>();else cp_wait<0>();fence_async();bar_sync(1+li,256);const u32 st0=(u32)((li*DST+scur)*STG);scur=scur==DST-1?0:scur+1;const bool two=2*pp+1<my_n;const u32 st1=two?(u32)((li*DST+scur)*STG):st0;const int hi0=npast-(li+4*pp)*TT;const int hi1=two?hi0-2*TT:0;for(int k2=0;k2<(two?2:1);++k2){if(k2){cp_wait<0>();fence_async();
bar_sync(1+li,256);}const int hk=k2?hi1:hi0;const int lo2[2]={0,0},hi2[2]={hk,hk};xd_tile(ws,wc,qa,k2?st1:st0,tig,3+wg,hk<TT,lo2,hi2,sc);}}cp_wait<0>();if(has_new&&li==(ntp&1)){bar_sync(1+li,256);const int tl=tid&255;if(tl<128){const uint4 v=((const uint4*)newraw)[tl];*(uint4*)(ring+li*DST*STG+(tl>>6)*(TT*128)+(tl&63)*16)=v;}for(int i=tl;i<56*8;i+=256)*(uint4*)(ring+li*DST*STG+
TT*128+1024+i*16)=make_uint4(0,0,0,0);fence_async();bar_sync(1+li,256);int lo[2]={0,0},hi[2];for(int rh=0;rh<2;++rh)hi[rh]=2*mt+rh+1;xd_tile(ws,wc,qa,(u32)(li*DST*STG),tig,3+wg,true,lo,hi,sc);}__syncthreads();
#if XC_END
float4*xch=(float4*)(last_part?vtb:ring);
#else
float4*xch=(float4*)ring;
#endif
const int tt=tid&255;if(li==1){for(int k=0;k<8;++k)xch[k*256+tt]=make_float4(ws.o[4*k],ws.o[4*k+1],ws.o[4*k+2],ws.o[4*k+3]);xch[8*256+tt]=make_float4(ws.m[0],ws.m[1],ws.o[32],ws.o[34]);}
#if XC_END
if(tid==256&&endp)misc[40]=r_old;
#endif
__syncthreads();
#if XC_END
const bool fin=endp&&misc[40]==misc[35]-1;if(fin&&li==1){const int P=misc[32],cf=misc[33],sl0=misc[34],own=c-cf;if(P<=NSL+1){const int need=((1<<P)-1)&~(1<<own);if(tid==256)misc[44]=xd_ld_acquire(cntP+b)&need;bar_sync(1+li,256);for(int nw=misc[44];nw;nw&=nw-1){const int j=__ffs(nw)-1,o=j<own?j:j-1;xc_fetch<SSZ>(p,hp,G,cf,sl0,own,o,1,smem_u32(ring)+o*SSZ,tt,256);}}else if(P<=NSL
+1){}else{if(tid==256){while(xd_ld_acquire(cntP+b)<P-1)__nanosleep(20);cntA[b]=0;cntP[b]=0;}bar_sync(1+li,256);xc_fetch<SSZ>(p,hp,G,cf,sl0,own,0,min(P-1,NSL),smem_u32(ring),tt,256);}}
#endif
if(li==0){const float4 ml=xch[8*256+tt];const float m1[2]={ml.x,ml.y},l1[2]={ml.z,ml.w};float a0[2],a1[2],M[2],Ls[2];for(int rh=0;rh<2;++rh){M[rh]=fmaxf(ws.m[rh],m1[rh]);const float ms=M[rh]==NEG_INF?0.f:M[rh];a0[rh]=ex2(ws.m[rh]-ms);a1[rh]=ex2(m1[rh]-ms);Ls[rh]=ws.o[32+2*rh]*a0[rh]+l1[rh]*a1[rh];}for(int k=0;k<8;++k){const float4 x=xch[k*256+tt];ws.o[4*k]=ws.o[4*k]*a0[0]+x.x*
a1[0];ws.o[4*k+1]=ws.o[4*k+1]*a0[0]+x.y*a1[0];ws.o[4*k+2]=ws.o[4*k+2]*a0[1]+x.z*a1[1];ws.o[4*k+3]=ws.o[4*k+3]*a0[1]+x.w*a1[1];}if(complete){for(int rh=0;rh<2;++rh){const int r=(2*mt+rh)*16+h*8+g;const float inv=__fdividef(vsc,Ls[rh]);float v[16],ss=0.f;for(int m=0;m<4;++m){v[4*m]=ws.o[8*m+2*rh]*inv;v[4*m+1]=ws.o[8*m+4+2*rh]*inv;v[4*m+2]=ws.o[8*m+2*rh+1]*inv;v[4*m+3]=ws.o[8*m+4+
2*rh+1]*inv;}for(int e=0;e<16;++e)ss+=v[e]*v[e];__syncwarp();red8[tid]=ss;__syncwarp();const float4 x4=*(const float4*)(red8+(tid&~3));const float rs=rsqrtf(((x4.x+x4.y)+(x4.z+x4.w))*(1.0f/HD)+1e-5f);for(int m=0;m<4;++m){const int c4=4*m+tig;const uint2 gr=xd_gate(p,hp,b,r,c4);const float y0=__fdividef(v[4*m]*rs,1.f+__expf(-bf2f(gr.x&0xffff)));const float y1=__fdividef(v[4*m+1]
*rs,1.f+__expf(-bf2f(gr.x>>16)));const float y2=__fdividef(v[4*m+2]*rs,1.f+__expf(-bf2f(gr.y&0xffff)));const float y3=__fdividef(v[4*m+3]*rs,1.f+__expf(-bf2f(gr.y>>16)));const int j=r>>4,hl=r&15;*(uint2*)(p.out+((long long)b*L+j)*(hq*HD)+(long long)(hp*16+hl)*HD+c4*4)=make_uint2((u32)f2bf(y0)|((u32)f2bf(y1)<<16),(u32)f2bf(y2)|((u32)f2bf(y3)<<16));}}}else{const int slot=
first_seg?0:1;
#if XC_END
if(fin)bar_sync(1+li,256);unsigned char*dst=fin?vtb:(unsigned char*)(p.ws+(((long long)hp*G+c)*2+slot)*SLOT);float*dml=(float*)(dst+R*HD*2);for(int rh=0;rh<2;++rh){const int r=(2*mt+rh)*16+h*8+g;const float inv=Ls[rh]>0.f?1.f/Ls[rh]:0.f;for(int m=0;m<4;++m)*(uint2*)(dst+(r*HD+16*m+4*tig)*2)=make_uint2(wh_cvt(ws.o[8*m+4+2*rh]*inv,ws.o[8*m+2*rh]*inv),wh_cvt(ws.o[8*m+4+2*rh+1]*inv
,ws.o[8*m+2*rh+1]*inv));if(tig==0){dml[r]=M[rh];dml[R+r]=Ls[rh];}}
#else
unsigned char*dst=(unsigned char*)(p.ws+(((long long)hp*G+c)*2+slot)*SLOT);float*dml=(float*)(dst+R*HD*2);for(int rh=0;rh<2;++rh){const int r=(2*mt+rh)*16+h*8+g;const float inv=Ls[rh]>0.f?1.f/Ls[rh]:0.f;for(int m=0;m<4;++m)*(uint2*)(dst+(r*HD+16*m+4*tig)*2)=make_uint2(wh_cvt(ws.o[8*m+4+2*rh]*inv,ws.o[8*m+2*rh]*inv),wh_cvt(ws.o[8*m+4+2*rh+1]*inv,ws.o[8*m+2*rh+1]*inv));if(tig==0)
{dml[r]=M[rh];dml[R+r]=Ls[rh];}}
#endif
}}
#if XC_END
if(tid==0){if(!complete&&!last_part){mid_pub=b;misc[43]=misc[36];}misc[41]=!complete&&last_part?(fin?2:1):0;misc[42]=b;}
#endif
#if!XC_END
#if!XC_END
if(!complete){if(tid==0)misc[24+partial_cnt]=b;++partial_cnt;}
#endif
#endif
#if!XC_END
first_seg=0;
#endif
__syncthreads();}
#if XC_END
const int endrole=misc[41],endb=misc[42];if(endrole==0)return;if(endrole==1){if(tid==0){xd_fence_acqrel();xd_red_relaxed(cntP+endb,misc[36]);}return;}if(misc[32]<=NSL+1){const int P=misc[32],cf=misc[33],sl0=misc[34],own=c-cf;const int need=((1<<P)-1)&~(1<<own);float*wtab=(float*)(ring+NSL*SSZ);float*stab=wtab+(NSL+1)*R;float*linv=stab+R;const u32 sb=smem_u32(ring);const int c4=
tid&15,r0=tid>>4;uint2 gr[4];for(int it=0;it<4;++it)gr[it]=xd_gate(p,hp,endb,r0+32*it,c4);float4 acc[4];for(int it=0;it<4;++it)acc[it]=make_float4(0.f,0.f,0.f,0.f);float Mr=NEG_INF,Lr=0.f;int got=misc[44];auto smask=[&](int jm){return(jm&((1<<own)-1))|((jm>>(own+1))<<own);};int um=(1<<NSL)|smask(got);for(int rnd=0;;++rnd){cp_wait<0>();__syncthreads();if(tid<R){float Mn=Mr;for(
int u=um;u;u&=u-1){const int sl=__ffs(u)-1;Mn=fmaxf(Mn,*(const float*)((sl<NSL?ring+sl*SSZ:vtb)+R*HD*2+4*tid));}const float ms=Mn==NEG_INF?0.f:Mn;const float s_=ex2(Mr-ms);float Ln=Lr*s_;for(int u=um;u;u&=u-1){const int sl=__ffs(u)-1;const float*ml=(const float*)((sl<NSL?ring+sl*SSZ:vtb)+R*HD*2);const float w=ml[R+tid]*ex2(ml[tid]-ms);wtab[sl*R+tid]=w;Ln+=w;}stab[tid]=s_;linv[
tid]=vsc/Ln;Mr=Mn;Lr=Ln;}__syncthreads();for(int it=0;it<4;++it){const float s_=stab[r0+32*it];acc[it].x*=s_;acc[it].y*=s_;acc[it].z*=s_;acc[it].w*=s_;}for(int u=um;u;u&=u-1){const int sl=__ffs(u)-1;const unsigned char*src=(sl<NSL?ring+sl*SSZ:vtb)+(r0*HD+4*c4)*2;const float*wt=wtab+sl*R+r0;for(int it=0;it<4;++it){const float w=wt[32*it];const uint2 v=*(const uint2*)(src+32*it*
HD*2);acc[it].x+=w*wh_lo(v.x);acc[it].y+=w*wh_hi(v.x);acc[it].z+=w*wh_lo(v.y);acc[it].w+=w*wh_hi(v.y);}}if(got==need)break;um=0;do{if(tid==0){int m;while((m=xd_ld_acquire(cntP+endb)&need)==got)__nanosleep(20);misc[45]=m;}__syncthreads();const int m=misc[45];for(int nw=m&~got;nw;nw&=nw-1){const int j=__ffs(nw)-1,o=j<own?j:j-1;um|=1<<o;xc_fetch<SSZ>(p,hp,G,cf,sl0,own,o,1,sb+o*SSZ
,tid,512);}got=m;}while(false);}if(tid==0){cntA[endb]=0;cntP[endb]=0;}for(int it=0;it<4;++it)xc_epi16(p,hp,endb,r0+32*it,c4,acc[it],linv[r0+32*it],gr[it]);return;}{const int P=misc[32],cf=misc[33],sl0=misc[34],own=c-cf;float*wtab=(float*)(ring+NSL*SSZ);float*stab=wtab+(NSL+1)*R;float*lfin=stab+R;const u32 sb=smem_u32(ring);uint2 gr[4];for(int it=0;it<4;++it){const int item=it*
512+tid;gr[it]=xd_gate(p,hp,endb,item>>4,item&15);}float4 acc[4];for(int it=0;it<4;++it)acc[it]=make_float4(0.f,0.f,0.f,0.f);float Mr=NEG_INF,Lr=0.f;const int nothers=P-1;int done_=0;for(int ch=0;;++ch){const int n=min(nothers-done_,NSL);if(ch>0)xc_fetch<SSZ>(p,hp,G,cf,sl0,own,done_,n,sb,tid,512);cp_wait<0>();__syncthreads();if(tid<R){float mk[NSL+1],lk[NSL+1];for(int sl=0;sl<=
NSL;++sl){const bool u=sl<n||(ch==0&&sl==NSL);const float*ml=(const float*)((sl<NSL?ring+sl*SSZ:vtb)+R*HD*2);mk[sl]=u?ml[tid]:NEG_INF;lk[sl]=u?ml[R+tid]:0.f;}float Mn=Mr;for(int sl=0;sl<=NSL;++sl)Mn=fmaxf(Mn,mk[sl]);const float ms=Mn==NEG_INF?0.f:Mn;const float s_=ex2(Mr-ms);float Ln=Lr*s_;for(int sl=0;sl<=NSL;++sl){const float w=lk[sl]*ex2(mk[sl]-ms);wtab[sl*R+tid]=w;Ln+=w;}
stab[tid]=s_;lfin[tid]=Ln;Mr=Mn;Lr=Ln;}__syncthreads();for(int it=0;it<4;++it){const int item=it*512+tid,r=item>>4,c4=item&15;const float s_=stab[r];float4 a=acc[it];a.x*=s_;a.y*=s_;a.z*=s_;a.w*=s_;for(int sl=0;sl<=NSL;++sl){if(sl<n||(ch==0&&sl==NSL)){const float w=wtab[sl*R+r];const uint2 v=*(const uint2*)((sl<NSL?ring+sl*SSZ:vtb)+(r*HD+4*c4)*2);a.x+=w*wh_lo(v.x);a.y+=w*wh_hi(
v.x);a.z+=w*wh_lo(v.y);a.w+=w*wh_hi(v.y);}}acc[it]=a;}done_+=n;if(done_>=nothers)break;__syncthreads();}for(int it=0;it<4;++it){const int item=it*512+tid,r=item>>4,c4=item&15;xc_epi16(p,hp,endb,r,c4,acc[it],vsc/lfin[r],gr[it]);}}
#else
if(partial_cnt==0)return;int*cnt=p.counters+hp*2048;if(tid==0){xd_fence_acqrel();int old[2];for(int q=0;q<2;++q)old[q]=q<partial_cnt?xd_atom_relaxed(cnt+misc[24+q],1):0;xd_fence_acqrel();for(int q=0;q<2;++q)if(q<partial_cnt){const int P=misc[16+4*q],rpc=misc[19+4*q],K=(R+rpc-1)/rpc;misc[3*q]=old[q]>=P-K?old[q]-(P-K):-1;misc[3*q+2]=old[q]==P-1;}}__syncthreads();const int qfirst=
(partial_cnt==2&&!misc[2]&&misc[5])?1:0;for(int qi=0;qi<partial_cnt;++qi){const int q=qi^qfirst;const int ci=misc[3*q];if(ci<0)continue;const int bb=misc[24+q];const int P=misc[16+4*q],cf=misc[17+4*q],sl0=misc[18+4*q],rpc=misc[19+4*q];const int K=(R+rpc-1)/rpc;if(tid==0&&!misc[3*q+2]){while(xd_ld_acquire(cnt+bb)<P)__nanosleep(20);}__syncthreads();const int r0=ci*rpc,r1=min(R,r0
+rpc);const int items=(r1-r0)*16;for(int i0=0;i0<items;i0+=blockDim.x){const int nitem=min((int)blockDim.x,items-i0);const int it_=tid%nitem,pg=tid/nitem;const int r=r0+((i0+it_)>>4),c4=(i0+it_)&15;const uint2 gr=tid<nitem?xd_gate(p,hp,bb,r,c4):make_uint2(0,0);{float wsum=0.f,Mx=NEG_INF;float4 a4=make_float4(0.f,0.f,0.f,0.f);const bool act=tid<nitem;const int lr=lane&16;if(tid<
((nitem+31)&~31)){for(int q0=0;q0<P;q0+=16){const int pu=q0+c4;float mu=NEG_INF,lu=0.f;if(act&&pu<P){const float*wml=(const float*)((const unsigned char*)(p.ws+(((long long)hp*G+cf+pu)*2+(pu==0?sl0:0))*SLOT)+R*HD*2);mu=__ldcg(wml+r);lu=__ldcg(wml+R+r);}uint2 o16[16];for(int u=0;u<16;++u){const int pq=q0+u;o16[u]=make_uint2(0,0);if(act&&pq<P)o16[u]=__ldcg((const uint2*)((const
unsigned char*)(p.ws+(((long long)hp*G+cf+pq)*2+(pq==0?sl0:0))*SLOT)+(r*HD+c4*4)*2));}float mx=mu;for(int off=1;off<16;off<<=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,off));const float Mn=fmaxf(Mx,mx);const float ms=Mn==NEG_INF?0.f:Mn;const float sc0=ex2(Mx-ms);const float wt=lu*ex2(mu-ms);float wsl=wt;for(int off=1;off<16;off<<=1)wsl+=__shfl_xor_sync(0xffffffffu,wsl,off);
wsum=wsum*sc0+wsl;a4.x*=sc0;a4.y*=sc0;a4.z*=sc0;a4.w*=sc0;for(int u=0;u<16;++u){const float w=__shfl_sync(0xffffffffu,wt,lr+u);a4.x+=w*wh_lo(o16[u].x);a4.y+=w*wh_hi(o16[u].x);a4.z+=w*wh_lo(o16[u].y);a4.w+=w*wh_hi(o16[u].y);}Mx=Mn;}xc_epi16(p,hp,bb,r,c4,a4,act?vsc/wsum:0.f,gr,act);}__syncthreads();}}if(tid==0){if(K==1){cnt[bb]=0;}else{const int d=atomicAdd(cnt+1024+bb,1);if(d==K
-1){cnt[bb]=0;cnt[1024+bb]=0;}}}}
#endif
}extern "C" __global__ void __launch_bounds__(512,1)attn_xd_v8f(const XP p){xd_v8f<XD_DST>(p);}
"""
_SMEM = 1024 + 2 * 5 * 16384 + 4 * 4 * 2304 + 2 * 8 * 80 * 4 + 2048 + 257 * 8 + 256 * 4 + 64 * 4 + 512 * 4
_SLOT = 128 * 66
class _Build:
    def __init__(self, defines, index):
        from cuda.bindings import driver, nvrtc
        self.driver = driver
        _, prog = nvrtc.nvrtcCreateProgram(_SRC.encode(), b"muse_attn.cu", 0, [], [])
        major, minor = torch.cuda.get_device_capability(index)
        opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"-std=c++17", b"-default-device"]
        opts += [b"-D" + d.encode() for d in defines]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(err) != 0:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC (muse attention) failed: " + log.decode(errors="replace").strip("\x00 \n"))
        _, size = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * size
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        err, self.module = driver.cuModuleLoadData(cubin)
        if int(err) != 0:
            raise RuntimeError(f"cuModuleLoadData {err}")
        err, self.func = driver.cuModuleGetFunction(self.module, b"attn_xd_v8f")
        if int(err) != 0:
            raise RuntimeError(f"cuModuleGetFunction {err}")
        attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        (err,) = driver.cuFuncSetAttribute(self.func, attr, _SMEM)
        if int(err) != 0:
            raise RuntimeError(f"cuFuncSetAttribute {err}")
    def launch(self, grid, args):
        raw = ctypes.create_string_buffer(len(args) + 128)
        addr = (ctypes.addressof(raw) + 63) // 64 * 64
        ctypes.memmove(addr, args, len(args))
        argv = (ctypes.c_void_p * 1)(addr)
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        (err,) = self.driver.cuLaunchKernel(self.func, grid, 1, 1, 512, 1, 1, _SMEM, stream, ctypes.addressof(argv), 0)
        if int(err) != 0:
            raise RuntimeError(f"launch attn_xd_v8f {err}")
def prepare(device, num_q_heads, num_kv_heads, head_dim, eps):
    if device.type != "cuda" or (num_q_heads, num_kv_heads, head_dim, eps) != (16, 2, 64, 1e-5):
        return None
    index = torch.cuda.current_device() if device.index is None else device.index
    if torch.cuda.get_device_capability(index)[0] != 9:
        return None
    state = _STATES.get(index)
    if state is None:
        with torch.cuda.device(index):
            sms = torch.cuda.get_device_properties(index).multi_processor_count
            state = {"small": _Build(defines=["XC_END=0"], index=index), "large": _Build(defines=["XC_END=1", "XD_OVH=256"], index=index), "sms": sms, "ws":
             torch.empty(4 * sms * 2 * _SLOT, dtype=torch.float32, device="cuda"), "cnt": torch.zeros(4 * 2048, dtype=torch.int32, device="cuda"), "spare":
             torch.empty(64, dtype=torch.int32, device="cuda"), "one": torch.ones(1, dtype=torch.float32, device="cuda"), "logged": False,}
        _STATES[index] = state
    return state
def _covers(qkv, cache_loc, cache_seqlens, page_table, k_cache, v_cache):
    batch = cache_seqlens.shape[0]
    tokens = batch * NEW_TOKENS
    return (MIN_BATCH <= batch <= MAX_BATCH and qkv.dtype == torch.bfloat16 and qkv.shape == (tokens, 2304) and qkv.is_contiguous() and cache_loc.dtype == torch.int64
     and cache_loc.shape == (tokens,) and cache_loc.is_contiguous() and cache_seqlens.dtype == torch.int32 and cache_seqlens.is_contiguous() and page_table.dtype
     == torch.int32 and page_table.dim() == 2 and page_table.shape[0] == batch and page_table.is_contiguous() and k_cache.element_size() == 1 and k_cache.shape[1:]
     == (2, 64) and k_cache.is_contiguous() and v_cache.element_size() == 1 and v_cache.shape == k_cache.shape and v_cache.is_contiguous())
def forward(qkv, cache_loc, cache_seqlens, page_table, k_cache, v_cache, scaling, state):
    if not _covers(qkv, cache_loc, cache_seqlens, page_table, k_cache, v_cache):
        return None
    batch, width = page_table.shape
    out = torch.empty((batch * NEW_TOKENS, 1024), dtype=torch.bfloat16, device=qkv.device)
    grid = max(1, min(state["sms"], (batch * (width + 1) + 255) // 256))
    one = state["one"]
    tensors = (qkv, cache_loc, cache_seqlens, k_cache, v_cache, one, one, page_table, out, state["ws"], state["cnt"])
    args = b"".join(struct.pack("Q", t.data_ptr()) for t in tensors)
    args += struct.pack("qqqqqq", batch, width, 2, 2304, grid, page_table.numel())
    args += struct.pack("fiii", scaling * math.log2(math.e), 32768, 16, 0)
    args += struct.pack("Qdq", state["ws"].data_ptr(), 1.0 / grid, 0xFFFFFFFF // (grid + 1))
    args += struct.pack("Qq", state["spare"].data_ptr(), 0)
    state["large" if 6 * batch >= grid else "small"].launch(grid=grid, args=args)
    if not state["logged"]:
        state["logged"] = True
        logger.info("Muse verify attention: Hopper kernel in use (batch %d, table width %d)", batch, width)
    return out
