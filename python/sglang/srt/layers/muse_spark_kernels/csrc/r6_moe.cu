#ifdef R6_BF16
#define pf muse_r6c_pf
constexpr bool R6B=true;
#else
#define pf muse_r6_pf
constexpr bool R6B=false;
#endif
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cudaTypedefs.h>
#include <cooperative_groups.h>
using u8=uint8_t;using u32=uint32_t;using u64=uint64_t;using bf16=__nv_bfloat16;using torch::Tensor;
namespace pf{
#include "r6_common.cuh"
constexpr int KD=4096,NKB=64,WCH=R6B?24704:9216,TB=R6B?6176:WCH/4,NTH=384,BN=128,BNW=256,SLOT=BN*256,KSNAP=1,TWOFF=2048,MAXIT=960;
template<int MODE>struct Cfg{
static constexpr int XB=BN*128,XBW=BNW*128,STAGE=(XBW+2*TB+1023)/1024*1024,NST=R6B?(MODE==0?4:3):MODE>=1?4:5,STG=MODE==0?BNW*72*2:MODE==2?256*272:256*128*2,
SMEM=NST*STAGE+STG+2*NST*8+64+1024;};
struct GP{const u8*W;const float*gs;const bf16*X;const int*rows;const int4*pinfo;const int2*seg;float*part;int*flags;const int*kdp;bf16*out;const float*xs;
int MB;const u8*R;int nw;size_t estr;
DEV const u8*w(int e)const{return e<nw?W+(size_t)e*estr:R+(size_t)(e-nw)*estr;}};__shared__ volatile int mbx[5];
DEV void cp_async16(u32 dst,const void*src,u32 srcsz){ASM("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(dst),"l"(src),"r"(srcsz):"memory");}
DEV void cp_async16f(u32 dst,const void*src){ASM("cp.async.cg.shared.global [%0],[%1],16;"::"r"(dst),"l"(src):"memory");}
DEV void tma_2d(u32 dst,const CUtensorMap*map,int c0,int c1,u32 bar){
ASM("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
::"r"(dst),"l"((u64)map),"r"(c0),"r"(c1),"r"(bar):"memory");}
DEV void w2_tma_store(const CUtensorMap*map,u32 src,int col,int row){ASM("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%2,%3}],[%1];"
::"l"((u64)map),"r"(src),"r"(col),"r"(row):"memory");}
DEV u32 wal(const u8*w){return 0u;}
DEV u32 walb(const u8*w,u32 bytes){return bytes;}
DEV void w2_commit(){ASM("cp.async.bulk.commit_group;":::"memory");}
DEV void w2_wait_read(){ASM("cp.async.bulk.wait_group.read 0;":::"memory");}
DEV void w2_wait_all(){ASM("cp.async.bulk.wait_group 0;":::"memory");}
struct XMaps{CUtensorMap m[7];};
constexpr int NYB=9;
struct YMaps{CUtensorMap m[NYB];};
DEV void stsm4t(u32 addr,u32 r0,u32 r1,u32 r2,u32 r3){ASM("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0],{%1,%2,%3,%4};"
::"r"(addr),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}
DEV void stsm2t(u32 addr,u32 r0,u32 r1){ASM("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::"r"(addr),"r"(r0),"r"(r1):"memory");}
DEV void bar_cons(){ASM("bar.sync 1,256;":::"memory");}
DEV int cta_id(){int v;ASM("mov.u32 %0,%%ctaid.x;":"=r"(v));return v;}
DEV int4 ldnc4(const int4*p){int4 v;ASM("ld.global.nc.v4.s32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}
DEV void st_release(int*p,int v){ASM("st.release.gpu.global.b32 [%0],%1;"::"l"(p),"r"(v):"memory");}
DEV int ld_acquire_cta(volatile int*p){int v;ASM("ld.acquire.cta.shared.b32 %0,[%1];":"=r"(v):"r"(su32((const void*)p)):"memory");return v;}
DEV void st_release_cta(volatile int*p,int v){ASM("st.release.cta.shared.b32 [%0],%1;"::"r"(su32((const void*)p)),"r"(v):"memory");}
DEV void dq(u32 w,u32 pg,u32 pg8,u32*a){u32 M=0x81C081C0u,r0=w&M,r1=__funnelshift_l(w,w,10)&M,r2=__funnelshift_l(w,w,13)&M;u32 r3=((w&0x001B001Bu)*0x4108u)&M;
a[0]=hmul2(r0,pg);a[1]=hmul2(r1,pg8);a[2]=hmul2(r2,pg);a[3]=hmul2(r3,pg8);}
DEV u32 b13h(u32 d,uint2 x,u32 hd,int sh){u32 sign=(d<<4)&0x80808080u;d=(d&0x07070707u)|((x.x<<sh)>>4&0x08080808u)|((x.y<<sh)>>3&0x10101010u);
return((((d+0x7F7F7F7Fu)>>7)&0x01010101u)*(hd&127u)+d+(hd>>8&127u)*0x01010101u)|sign;}
#define R6_LOAD_WS \
uint4 wv[Q]; \
uint2 sv[Q]; \
UFOR(q,Q){ \
if constexpr(R6B){ \
wv[q].x=lds32(wb+q*TB+6144+wq*4); \
if(__builtin_expect((wv[q].x&(1u<<15))!=0u,0)){ \
const u32*plane=(const u32*)(p.w(e)+(size_t)p.MB*NKB*WCH)+(size_t)(wv[q].x>>16)*32u+lane; \
sv[q].x=__ldg(plane); \
sv[q].y=(wv[q].x&(1u<<7))?__ldg(plane+32):0u; \
}else{sv[q].x=0u;sv[q].y=0u;} \
continue; \
} \
wv[q]=lds128(wb+q*TB+lt*16); \
sv[q]=lds64(wb+q*TB+2048+(wq*8+g)*8); \
}
#define R6_DEQUANT(A) \
if constexpr(R6B){ \
uint2 l=lds64(wb+q*TB+j*1024+lt*8); \
u32 dn=lds32(wb+q*TB+4096+j*512+lt*4); \
u32 h0,h1; \
if((wv[q].x&0x80ffu)==0){ \
u32 base=(wv[q].x>>8)*0x01010101u; \
h0=base+(dn&0x07070707u)+(dn<<4&0x80808080u); \
h1=base+(dn>>4&0x07070707u)+(dn&0x80808080u); \
}else{ \
h0=b13h(dn&0x0f0f0f0fu,sv[q],wv[q].x,2*j); \
h1=b13h((dn>>4)&0x0f0f0f0fu,sv[q],wv[q].x,2*j+1); \
} \
u32*r=A; \
r[0]=__byte_perm(l.x,h0,0x5140);r[1]=__byte_perm(l.x,h0,0x7362); \
r[2]=__byte_perm(l.y,h1,0x5140);r[3]=__byte_perm(l.y,h1,0x7362); \
continue; \
} \
u32 w=j==0?wv[q].x:j==1?wv[q].y:j==2?wv[q].z:wv[q].w,sw=j<2?sv[q].x:sv[q].y; \
u32 pv=__byte_perm(sw,0,(j&1)?0x4342:0x4140)*16u+0x73007300u; \
dq(w,bc_lo(pv),bc_hi(pv),A);
constexpr DEV int size_class(int n){return n>=256?0:n>=224?1:n>=192?2:n>=144?3:n>=128?4:n>=96?5:n>=64?6:7;}
template<int MODE,int N,bool OFF>
DEV void consume_tile(const GP&p,u32 sbase,u32 bar0,int cw,int tid,int pos0,int mb,int h,int e,int ks,int ke,int&s,u32&ph,int na,const YMaps&ymap){
using C=Cfg<MODE>;
constexpr bool MS=N==16&&!R6B;
constexpr int Q=MS?4:N<=BN?2:1,OPT=128*Q;int ct=tid-128,lt=tid&127,wq=lt>>5,lane=lt&31,g=lane>>2;float acc[Q][N/2]={};float sc=__ldg(p.gs+e);if constexpr(MS){
int rr=(lane&7)+((lane>>4)<<3),ch=(lane>>3)&1;const bool half=na<=8;NO_UNROLL for(int kb=ks;kb<ke;++kb){mbar_wait(bar0+8*s,ph);
u32 xs=sbase+s*C::STAGE,wb=xs+TWOFF+cw*WCH;R6_LOAD_WS UFOR(j,4){u32 af[Q][4];UFOR(q,Q){R6_DEQUANT(af[q]);}u32 bfr[N/16][4];UFOR(g16,N/16){int r=16*g16+rr;
ldsm4(xs+(u32)(r*128+(((2*j+ch)^(r&7))<<4)),bfr[g16]);}UFOR(q,Q)UFOR(nb,N/8)if(nb==0||!half)
mma16816(&acc[q][4*nb],af[q],bfr[nb>>1][2*(nb&1)],bfr[nb>>1][2*(nb&1)+1]);}__threadfence_block();if(lane==0)mbar_arrive(bar0+8*(C::NST+s));
if(++s==C::NST){s=0;ph^=1u;}}}else{u32 a[2][Q][4];int prev=-1;NO_UNROLL for(int kb=ks;kb<ke;++kb){mbar_wait(bar0+8*s,ph);
u32 xs=sbase+s*C::STAGE,wb=(Q==1?xs+C::XBW+cw*TB:xs+C::XB+(2*cw)*TB)+wal(p.w(e)+((size_t)mb*NKB+kb)*WCH+(Q==1?h*2*TB:0));R6_LOAD_WS
const u64 d0=desc_sw<1024,1>(xs);UFOR(j,4){UFOR(q,Q){R6_DEQUANT(a[j&1][q]);}wg_fence();UFOR(q,Q)wgmma<N>(acc[q],a[j&1][q],d0+2*j);wg_commit();wg_wait<1>();
if(j==0&&prev>=0&&lane==0)mbar_arrive(bar0+8*(C::NST+prev));}prev=s;if(++s==C::NST){s=0;ph^=1u;}}wg_wait<0>();if(lane==0)mbar_arrive(bar0+8*(C::NST+prev));}
int b=cta_id();if(ks>0){float4*dst=(float4*)(p.part+(size_t)b*SLOT);UFOR(q,Q)UFOR(m,N/8)__stcg(dst+(q*(N/8)+m)*256+ct,
make_float4(acc[q][4*m],acc[q][4*m+1],acc[q][4*m+2],acc[q][4*m+3]));bar_cons();if(ct==0)st_release(p.flags+b,1);return;}if(ke<NKB){int t=p.seg[b+1].x;
NO_UNROLL for(int sp=b+1;;++sp){int2 st0=p.seg[sp],st1=p.seg[sp+1];if(st0.x!=t)break;if(!(st0.x==st1.x&&st0.y==st1.y)){
if(ct==0)while(ld_acquire(p.flags+sp)==0){}bar_cons();const float4*src=(const float4*)(p.part+(size_t)sp*SLOT);
constexpr int GM=16/Q;UNROLL for(int m0=0;m0<N/8;m0+=GM){float4 v[Q][GM];UFOR(q,Q)UFOR(mm,GM)if(m0+mm<N/8)v[q][mm]=__ldcg(src+(q*(N/8)+m0+mm)*256+ct);UFOR(q,Q)
UFOR(mm,GM)if(m0+mm<N/8)UFOR(c,4)acc[q][4*(m0+mm)+c]+=(&v[q][mm].x)[c];ASM("":::"memory");}}if(st1.x!=t)break;}}u32 stg_s=sbase+C::NST*C::STAGE;
constexpr int mi=N==32?8:7-size_class(N);if(ct==0){if constexpr(MODE==2)while(mbx[1]!=mbx[0]){}else w2_wait_read();}bar_cons();if(MODE==0){UFOR(q,Q){
int fb=32*(Q*cw+q)+8*wq;UFOR(i,(N+16)/32){u32 r[4]={};UFOR(k,4){int jj=4*i+k;
if(jj<N/8)r[k]=pack_bf2(silu_mul(acc[q][4*jj]*sc,acc[q][4*jj+2]*sc),silu_mul(acc[q][4*jj+1]*sc,acc[q][4*jj+3]*sc));}int n=8*(4*i+(lane>>3))+(lane&7);
if(4*i+4<=N/8){stsm4t(stg_s+(u32)(((fb>>6)*N+n)*128+((((fb&63)>>3)^(n&7))<<4)),r[0],r[1],r[2],r[3]);}else{int n2=(n&15)+32*i;
stsm2t(stg_s+(u32)(((fb>>6)*N+n2)*128+((((fb&63)>>3)^(n2&7))<<4)),r[0],r[1]);}}}}else{UFOR(q,Q){UFOR(hi,2){int ob=64*(Q*cw+q)+16*wq+8*hi;UFOR(i,(N+31)/32){
u32 r[4];UFOR(kk,4){int jj=4*i+kk;r[kk]=jj<N/8?pack_bf2(acc[q][4*jj+2*hi]*sc,acc[q][4*jj+2*hi+1]*sc):0u;}
int n=8*(4*i+(lane>>3))+(lane&7),row=4*i+4<=N/8?n:((n&15)+32*i);u32 addr=stg_s+(u32)(MODE==2?row*(OPT*2+16)+ob*2:
(ob>>6)*N*128+row*128+(((ob&63)^((row&7)*8))*2));if(4*i+4<=N/8)stsm4t(addr,r[0],r[1],r[2],r[3]);else stsm2t(addr,r[0],r[1]);}}}}fence_async();bar_cons();
if(ct==0){if constexpr(MODE==2){int sq=mbx[0]+1;mbx[2]=pos0;mbx[3]=256*mb+(Q==1?128*h:0);mbx[4]=N|(OPT*2<<16);st_release_cta(&mbx[0],sq);}else{
constexpr int W=MODE==0?64:128;UNROLL for(int col=0;col<Q*W;col+=64)
w2_tma_store(&ymap.m[mi],stg_s+(u32)((col/64)*N*128),2*W*mb+(Q==1?W*h:0)+col,OFF?pos0-p.kdp[19]:pos0);w2_commit();}}}
#define R6_TILE(N) consume_tile<MODE,N,OFF>(p,sbase,bar0,cw,tid,pos0,mb,h,e,ks,ke,s,ph,na,ymap);break
DEV void store_issuer(const GP&p,u32 stg_s,int lane){const int*rks=(const int*)p.xs;const u64*peer=(const u64*)p.out;for(int seen=0;;){int s0=0,p0=0,c0=0,m0=0;
if(lane==0){s0=ld_acquire_cta(&mbx[0]);p0=mbx[2];c0=mbx[3];m0=mbx[4];}int sq=SHFL(s0,0);if(sq<0)break;if(sq==seen){ASM("nanosleep.u32 400;":::"memory");
continue;}int pos0=SHFL(p0,0),col=SHFL(c0,0),mm=SHFL(m0,0);int N=mm&0xffff,OB=mm>>16;for(int r=lane;r<N;r+=32){int rk=__ldg(rks+pos0+r);if(rk>=0){
char*dst=(char*)__ldg(peer+(rk>>17))+((size_t)(rk&0x1ffff)*(KD*2)+(size_t)col*2);
ASM("cp.async.bulk.global.shared::cta.bulk_group [%0],[%1],%2;"::"l"(dst),"r"(stg_s+(u32)(r*(OB+16))),"r"(OB):"memory");}}w2_commit();w2_wait_read();seen=sq;
__syncwarp();if(lane==0)mbx[1]=sq;}w2_wait_all();}
constexpr int NC=8,NW=4;
template<int MODE,bool OFF=false>
__global__ void __launch_bounds__(NTH,1)gemm_k(const GP p,const __grid_constant__ CUtensorMap xmap256,
const __grid_constant__ XMaps hmap,const __grid_constant__ YMaps ymap){if constexpr(OFF){if(p.kdp[2]==0)return;}
constexpr bool XTMA=MODE>=1;
using C=Cfg<MODE>;extern __shared__ u8 smraw[];u8*sm=(u8*)(((uintptr_t)smraw+1023)&~(uintptr_t)1023);const u32 sbase=su32(sm),bar0=sbase+C::NST*C::STAGE+C::STG;
int tid=threadIdx.x;__shared__ int wl[MAXIT],nwl;if constexpr(MODE==0)pdl_launch();if(tid<32){if(tid==0){if constexpr(MODE==2)mbx[0]=mbx[1]=0;FOR(s,C::NST){
mbar_init(bar0+8*s,XTMA?1:129);mbar_init(bar0+8*(C::NST+s),8);}mbar_init_fence();}int G=(int)gridDim.x,b=(int)blockIdx.x;int2 a0=p.seg[b],a1=p.seg[b+1];
int K=p.kdp[0];u32 n2=(u32)p.kdp[1],NT=(u32)p.kdp[2],MB=(u32)p.MB;auto item=[&](u32 pos,int ks,int ke){u32 c2=pos*n2/NT,c2n=(pos+1)*n2/NT;int k;u32 j;
if(c2n>c2){k=NC-1;j=c2;}else{j=pos-c2;k=0;while(k<NC-2&&j>=(u32)p.kdp[3+k]){j-=(u32)p.kdp[3+k];++k;}}u32 tpp=k<NW?2*MB:k==NC-1?MB/2:MB;
u32 pi=(u32)p.kdp[3+NC+k]+j/tpp,sub=j%tpp;u32 mb=k<NW?sub>>1:k==NC-1?2*sub:sub,h=k<NW?sub&1:0;return(int)((h<<30)|(pi<<18)|(mb<<13)|((u32)ks<<7)|(u32)ke);};
u32 lmask=(1u<<tid)-1u;int n=0;for(int k0=0;k0<K;k0+=32){int k=k0+tid;u32 pos=(u32)(k*G+((k&1)?G-1-b:b));bool v=k<K&&pos<NT;u32 m=BALLOT(v);
int i=n+__popc(m&lmask);if(v&&i<MAXIT)wl[i]=item(pos,0,NKB);n+=__popc(m);}for(int t0=a0.x;t0<=a1.x;t0+=32){int t=t0+tid,ks=t==a0.x?a0.y:0,ke=t==a1.x?a1.y:NKB;
bool v=t<=a1.x&&ks<ke;u32 m=BALLOT(v);int i=n+__popc(m&lmask);if(v&&i<MAXIT)wl[i]=item((u32)t,ks,ke);n+=__popc(m);}if(n>=MAXIT)__trap();if(tid==0)nwl=n;}
__syncthreads();if constexpr(MODE>=1)pdl_wait();int wg=tid>>7;if(wg==0){ASM("setmaxnreg.dec.sync.aligned.u32 40;\n":::"memory");if(MODE==2&&(tid>>5)==1){
store_issuer(p,((su32(smraw)+1023u)&~1023u)+C::NST*C::STAGE,tid&31);return;}u32 sb_=(su32(smraw)+1023u)&~1023u;u32 b0_=sb_+C::NST*C::STAGE+C::STG;
int lt=tid,c=lt&7,r0=lt>>3;u32 dsw=(u32)((c^(r0&7))<<4);int s=0;u32 ph=0;NO_UNROLL FOR(it,nwl){int w=wl[it],h=(w>>30)&1,mb=(w>>13)&31,ks=(w>>7)&63,ke=w&127;
int4 pf=p.pinfo[(w>>18)&4095];int e=pf.x,pos0=pf.y,N=pf.z;bool wide=N>BN;const u8*wsrc=p.w(e)+(size_t)mb*(NKB*WCH)+(wide?h*2*TB:0);if(XTMA){if(lt<32){
int ku=SHFL(ks,0),keu=SHFL(ke,0);int p0u=SHFL(pos0,0)-(OFF?p.kdp[19]:0),Nu=SHFL(N,0);
int na=MODE==1?pf.w:N,bi=na<=8?0:na<=16?1:na<=32?2:na<=48?3:na<=64?4:na<=96?5:6;bool wdu=Nu>BN;const u8*wsu=(const u8*)SHFL((unsigned long long)wsrc,0);
NO_UNROLL for(int kb=ku;kb<keu;++kb){u32 xs=sb_+s*C::STAGE,fb_=b0_+8*s;const u8*wk_=wsu+(size_t)kb*WCH;int kx_=kb*64;
ASM(""::"r"(xs),"r"(fb_),"l"(wk_),"r"(kx_));mbar_wait(b0_+8*(C::NST+s),ph^1u);if(elect1()){if(Nu==16){mbar_expect_tx(fb_,2*WCH+16*128);
bulk_hint(xs+TWOFF,wk_,WCH,fb_,pol_first());bulk_hint(xs+TWOFF+WCH,(wk_+(size_t)NKB*WCH),WCH,fb_,pol_first());tma_2d(xs,&hmap.m[1],kx_,p0u,fb_);}else if(wdu){
mbar_expect_tx(fb_,walb(wk_,2*TB)+(u32)Nu*128u);bulk_g2s(xs+C::XBW,wk_-wal(wk_),walb(wk_,2*TB),fb_);if(Nu==256){tma_2d(xs,&xmap256,kx_,p0u,fb_);}else{
tma_2d(xs,&hmap.m[6],kx_,p0u,fb_);tma_2d(xs+128u*128u,&hmap.m[Nu==144?1:Nu==192?4:5],kx_,p0u+128,fb_);}}else{
mbar_expect_tx(fb_,walb(wk_,4*TB)+(R6B?bi<3?1024u<<bi:2048u*(bi+(bi>4)+(bi>5)):(u32)Nu*128u));bulk_g2s(xs+C::XB,wk_-wal(wk_),walb(wk_,4*TB),fb_);
tma_2d(xs,R6B?&hmap.m[bi]:Nu>=128?&hmap.m[6]:Nu==96?&hmap.m[5]:&hmap.m[4],kx_,p0u,fb_);}}__syncwarp();if(++s==C::NST){s=0;ph^=1u;}}}continue;}
const char*xb=(const char*)p.X+c*16;
#define R6_DH int fk=ks;if constexpr(MODE==0&&!R6B){for(;fk+1<ke;fk+=2){ \
int nx=s+1;u32 np=ph;if(nx==C::NST){nx=0;np^=1u;} \
u32 s0=sbase+s*C::STAGE,s1=sbase+nx*C::STAGE,r0b=bar0+8*s,r1b=bar0+8*nx; \
mbar_wait(bar0+8*(C::NST+s),ph^1u);mbar_wait(bar0+8*(C::NST+nx),np^1u); \
const u8*w0=wsrc+(size_t)fk*WCH;const char*sc=xb+(u32)fk*128u;
#define R6_DT cp_async_mbar_arrive(r0b);cp_async_mbar_arrive(r1b);s=nx+1;ph=np;if(s==C::NST){s=0;ph^=1u;}}}
const u32 dst0=(u32)(r0*128)+dsw;if(!wide){u32 ro[8],padm=0,usem=0;int nr=N==64?R6B&&pf.w<=16?16:pf.w<=32?32:64:N;UFOR(i,8){int r=r0+16*i;int row=0;
if(r<nr){usem|=1u<<i;row=p.rows[pos0+r];if(row<0){padm|=1u<<i;row=0;}}ro[i]=(u32)row*(u32)(KD*2);}R6_DH if(lt==0){if(N==16){u64 pf1=pol_first();
mbar_expect_tx(r0b,2*WCH);bulk_hint(s0+TWOFF,w0,WCH,r0b,pf1);bulk_hint(s0+TWOFF+WCH,w0+(size_t)NKB*WCH,WCH,r0b,pf1);
mbar_expect_tx(r1b,2*WCH);bulk_hint(s1+TWOFF,w0+WCH,WCH,r1b,pf1);bulk_hint(s1+TWOFF+WCH,w0+(size_t)(NKB+1)*WCH,WCH,r1b,pf1);}else{
mbar_expect_tx(r0b,4*TB);bulk_g2s(s0+C::XB,w0,4*TB,r0b);mbar_expect_tx(r1b,4*TB);bulk_g2s(s1+C::XB,w0+WCH,4*TB,r1b);}}UFOR(i,8)if((usem>>i)&1u){
u32 sz=((padm>>i)&1u)?0u:16u;cp_async16(s0+dst0+i*2048u,sc+ro[i],sz);cp_async16(s1+dst0+i*2048u,sc+128u+ro[i],sz);}R6_DT NO_UNROLL for(int kb=fk;kb<ke;++kb){
u32 xs=sbase+s*C::STAGE,fb_=bar0+8*s;const u8*wk_=wsrc+(size_t)kb*WCH;const char*xk_=xb+kb*128;u32 d_=xs+dst0;
ASM(""::"r"(xs),"r"(fb_),"l"(wk_),"l"(xk_),"r"(d_));mbar_wait(bar0+8*(C::NST+s),ph^1u);if(lt==0){if(N==16){mbar_expect_tx(fb_,2*WCH);
bulk_hint(xs+TWOFF,wk_,WCH,fb_,pol_first());bulk_hint(xs+TWOFF+WCH,wk_+(size_t)NKB*WCH,WCH,fb_,pol_first());}else{mbar_expect_tx(fb_,walb(wk_,4*TB));
bulk_g2s(xs+C::XB,wk_-wal(wk_),walb(wk_,4*TB),fb_);}}UFOR(i,8)if((usem>>i)&1u)cp_async16(d_+i*2048,xk_+ro[i],((padm>>i)&1u)?0u:16u);cp_async_mbar_arrive(fb_);
if(++s==C::NST){s=0;ph^=1u;}}continue;}u32 ro[16];UFOR(i,16){int r=r0+16*i,row=r<N?p.rows[pos0+r]:0;
ro[i]=(i>=8&&row<0)?ro[i>=8?i-8:0]:(u32)max(row,0)*(u32)(KD*2);}int nrt=N>>4;R6_DH if(lt==0){mbar_expect_tx(r0b,2*TB);bulk_g2s(s0+C::XBW,w0,2*TB,r0b);
mbar_expect_tx(r1b,2*TB);bulk_g2s(s1+C::XBW,w0+WCH,2*TB,r1b);}
#define R6_CP2(k) cp_async16f(s0+dst0+(k)*2048u,sc+ro[k]);cp_async16f(s1+dst0+(k)*2048u,sc+128u+ro[k])
if(nrt==16){UFOR(i,16){R6_CP2(i);}}else{UFOR(i,9){R6_CP2(i);}if(nrt>9)UNROLL for(int i=9;i<12;++i){R6_CP2(i);}
if(nrt>12)UNROLL for(int i=12;i<14;++i){R6_CP2(i);}}
#undef R6_CP2
R6_DT
#undef R6_DH
#undef R6_DT
NO_UNROLL for(int kb=fk;kb<ke;++kb){u32 xs=sbase+s*C::STAGE,fb_=bar0+8*s;const u8*wk_=wsrc+(size_t)kb*WCH;const char*xk=xb+(u32)kb*128u;u32 d=xs+dst0;
ASM(""::"r"(fb_),"l"(wk_),"l"(xk),"r"(d));mbar_wait(bar0+8*(C::NST+s),ph^1u);if(lt==0){mbar_expect_tx(fb_,walb(wk_,2*TB));
bulk_g2s(xs+C::XBW,wk_-wal(wk_),walb(wk_,2*TB),fb_);}if(nrt==16){UFOR(i,16)cp_async16f(d+i*2048,xk+ro[i]);}else{UFOR(i,9)cp_async16f(d+i*2048,xk+ro[i]);
if(nrt>9)UNROLL for(int i=9;i<12;++i)cp_async16f(d+i*2048,xk+ro[i]);if(nrt>12)UNROLL for(int i=12;i<14;++i)cp_async16f(d+i*2048,xk+ro[i]);}
cp_async_mbar_arrive(fb_);if(++s==C::NST){s=0;ph^=1u;}}}}else{ASM("setmaxnreg.inc.sync.aligned.u32 232;\n":::"memory");int cw=wg-1;int s=0;u32 ph=0;
int4 pfn=make_int4(0,0,0,0);if(nwl>0)pfn=ldnc4(p.pinfo+((wl[0]>>18)&4095));NO_UNROLL FOR(it,nwl){int w=wl[it],h=(w>>30)&1,mb=(w>>13)&31,ks=(w>>7)&63,ke=w&127;
int4 pf=pfn;if(it+1<nwl)pfn=ldnc4(p.pinfo+((wl[it+1]>>18)&4095));int e=pf.x,pos0=pf.y,N=pf.z,na=pf.w;switch((N==64?R6B&&na<=16?16:na<=32?32:64:N)>>4){
case 1:R6_TILE(16);case 2:R6_TILE(32);case 4:R6_TILE(64);case 6:R6_TILE(96);case 8:R6_TILE(128);case 9:R6_TILE(144);case 12:R6_TILE(192);case 14:R6_TILE(224);
default:R6_TILE(256);}}}if(tid==128){if constexpr(MODE==2){while(mbx[1]!=mbx[0]){}mbx[0]=-1;}else{w2_wait_all();if constexpr(MODE==1)pdl_launch();}}}
struct RouteArgs{const int*ids;const int*remap;const int*rep;const int*split;int64_t*acc;const int*pace;int64_t*load;int wmax,kp,me,np;const int*lstart;int n;
int*rows;int*rpos;int*rk;u32 S;int4*pinfo;int2*seg13;int2*seg2;int*flags;int G;int sc[2][8];int ot[2];int skw;int nloc;int cap,maxp;};
constexpr int NLMAX=64,RK_TPC=1024,RK_CTAS=256,CTMAX=512;__device__ int rk_part[RK_CTAS][256+NLMAX];
DEV int local_slot(int id,int ls,int nl){return(u32)(id-ls)<(u32)nl?id-ls:255;}
DEV int menu_size(int x){return x<=16&&!R6B?16:x<=64?64:x<=96?96:x<=128?128:x<=144?144:x<=192?192:x<=224?224:256;}
DEV long long half_excl(long long v,long long*red,long long&total){int tid=threadIdx.x,lane=tid&31,w=(tid>>5)&15,h=tid>>9;long long x=v;
UNROLL for(int o=1;o<32;o<<=1){long long y=SHFL_UP(x,o);if(lane>=o)x+=y;}__syncthreads();if(lane==31)red[h*16+w]=x;__syncthreads();
long long wt=lane<16?red[h*16+lane]:0ll;long long base=lane<w?wt:0ll,tt=wt;UNROLL for(int o=16;o>0;o>>=1){base+=SHFL_XOR(base,o);tt+=SHFL_XOR(tt,o);}total=tt;
return base+x-v;}
__global__ void __launch_bounds__(1024)route_k(const RouteArgs a){__shared__ int cnt[NLMAX],rb[NLMAX],mbase[NLMAX+1],pbase[NLMAX+1];
__shared__ int gn[3][NLMAX],gs[3][NLMAX];__shared__ int coff[8][NLMAX],ccnt[8];__shared__ int wtot[2][10];__shared__ int sl[256],sshr[256],scnt[256];
__shared__ long long red[32];__shared__ __align__(8)int wc[32][NLMAX+1],wpre[32][NLMAX+1],wsum[NLMAX];__shared__ int fs[616];
const int tid=threadIdx.x,lane=tid&31,w=tid>>5,ls=a.lstart[0],NL=a.nloc,cb=blockIdx.x,nb=gridDim.x;
int T=a.n>>3,tpc=nb>1?(T+nb-2)/(nb-1):T,t0=min(T,cb*tpc),t1=min(T,t0+tpc);bool one=t1-t0<=1024;
bool fsp=a.wmax>0&&a.rep!=nullptr,rm=a.remap!=nullptr,sp=a.split!=nullptr||fsp;
u32 W=nb>1&&a.rk&&a.S?max(1u,(u32)T/a.S):1u,wsh=(W&(W-1u))==0u?(u32)__ffs(W)-1u:32u;int tk=0,rk0=0,xi[8];u64 upk=0,wpk=0;auto load=[&](int r0){
u32 v=(u32)(r0+tid),o=wsh<32u?v&(W-1u):v%W,rl=wsh<32u?v>>wsh:v/W;tk=(int)(o*a.S+rl);rk0=a.rk&&a.S?(int)(nb>1?((o<<17)|(rl<<3)):(((v/a.S)<<17)|((v%a.S)<<3))):0;
UFOR(h,2)*PTR(int4,xi+4*h)=(int)v<t1?*PTR(const int4,a.ids+8*tk+4*h):make_int4(-1,-1,-1,-1);};if(one)load(t0);if(tid<NLMAX){cnt[tid]=0;rb[tid]=0;}if(fsp){
int*h4=&wc[0][0],*sr=fs,*rl=sr+256,*lst=rl+8,*sm_m=lst+64,*pcs=sm_m+4;float*wmat=(float*)(pcs+8);int*se=(int*)(wmat+64),*sc_s=se+64,*sab=sc_s+64;h4[tid]=0;
if(tid<8){rl[tid]=0;int pv=0;int pbank=(a.load&&a.np==16)?((int)(a.load[3]&1))*8:0;if(a.pace&&tid<(a.np>=8?8:a.np))
ASM("ld.acquire.sys.global.b32 %0,[%1];":"=r"(pv):"l"(a.pace+pbank+tid):"memory");pcs[tid]=pv;}__syncthreads();if(tid<64){int pa=pcs[tid>>3],pb=pcs[tid&7];
wmat[tid]=(pa>0&&pb>0)?__fdiv_rn((float)pa,(float)pa+(float)pb):0.f;}int*my_h=h4+((tid>>8)<<8);NO_UNROLL for(int r0=t0;r0<t1;r0+=1024){if(!one)load(r0);
UFOR(q,8){int e=xi[q];if((u32)e<256u)atomicAdd(&my_h[e],1);}}__syncthreads();if(tid<256){int c=h4[tid]+h4[256+tid]+h4[512+tid]+h4[768+tid];
if(nb>1)rk_part[cb][tid]=c;else scnt[tid]=c;}if(nb>1){cooperative_groups::this_grid().sync();int c=0;for(int b=tid&3;b<nb;b+=4)c+=__ldcg(&rk_part[b][tid>>2]);
c+=SHFL_XOR(c,1);c+=SHFL_XOR(c,2);if(!(tid&3))scnt[tid>>2]=c;}__syncthreads();if(tid<256){int c=scnt[tid];sshr[tid]=0;if(a.acc&&cb==0)a.acc[tid]+=c;
int r=a.rep[tid],o=a.remap[tid]/NL;sr[tid]=r<0?-1:(o<<3)|(r/NL);if(r<0&&c)atomicAdd(&rl[o],c+a.kp);}__syncthreads();if(tid<32){int m=0;NO_UNROLL FOR(r8,8){
int e=32*r8+lane;u32 bm=BALLOT(sr[e]>=0);int j=m+__popc(bm&((1u<<lane)-1u));if(sr[e]>=0&&j<64)lst[j]=e;m+=__popc(bm);}sm_m[0]=min(m,64);}__syncthreads();
int m=sm_m[0];if(tid<m){int e=lst[tid],ce=scnt[e];int rk=0;for(int j=0;j<m;++j){int cj=scnt[lst[j]];rk+=(cj>ce)||(cj==ce&&j<tid);}
se[rk]=e;sc_s[rk]=ce;sab[rk]=sr[e];}__syncthreads();if(tid<32){int ld=lane<8?rl[lane]:0,xo0=0,xo1=0;int pc=lane<8?pcs[lane]:0;bool paced=BALLOT(pc>0)==0xFFu;
int ce0=lane<m?sc_s[lane]:0,ce1=32+lane<m?sc_s[32+lane]:0;int ab0=lane<m?sab[lane]:0,ab1=32+lane<m?sab[32+lane]:0;
float wm0=lane<m?wmat[ab0]:0.f,wm1=32+lane<m?wmat[ab1]:0.f;auto part=[&](int v){return v?v+a.kp:0;};NO_UNROLL FOR(p,T<a.wmax?1:3){for(int t=0;t<m;++t){
bool hi=t>=32;int s=t&31,ce=SHFL(hi?ce1:ce0,s),ab=SHFL(hi?ab1:ab0,s);int xo=SHFL(hi?xo1:xo0,s),A=ab>>3,B=ab&7;float wm=SHFL(hi?wm1:wm0,s);
if(p)ld-=(lane==A?part(xo):0)+(lane==B?part(ce-xo):0);int la=SHFL(ld,A),lb=SHFL(ld,B);int xa;if(paced){int pa=SHFL(pc,A),pb=SHFL(pc,B);
xa=ce<=a.wmax?((long long)la*pa<=(long long)lb*pb?ce:0):min(ce,max(0,__float2int_rn((float)(lb+ce)-wm*(float)(la+lb+ce))));}else{bool alo=la<=lb;
int x=min(ce,alo?lb-la:la-lb),xlo=x+(ce-x+1)/2;xa=ce<=a.wmax?(alo?ce:0):alo?xlo:ce-xlo;}ld+=(lane==A?part(xa):0)+(lane==B?part(ce-xa):0);if(!hi&&lane==s)xo0=xa;
if(hi&&lane==s)xo1=xa;}}if(a.load&&lane==a.me&&cb==0)*a.load=ld;if(lane<m)sshr[se[lane]]=xo0;if(32+lane<m)sshr[se[32+lane]]=xo1;}}if(rm&&tid<256){
int r=sp?a.rep[tid]:-1,p=local_slot(a.remap[tid],ls,NL),q=r>=0?local_slot(r,ls,NL):255;sl[tid]=p|q<<8|(r>=0&&(p&q)!=255)<<16;
if(a.split!=nullptr){scnt[tid]=a.split[tid];sshr[tid]=a.split[256+tid];}}auto loc=[&](int id,int i){if(!rm)return local_slot(id,ls,NL);
if((u32)id>255u)return 255;int v=sl[id];if(v<65536)return v&255;u32 h=(u32)(i>>3)*2654435769u;
return(unsigned long long)h*(u32)scnt[id]>=((unsigned long long)(u32)sshr[id]<<32)?v>>8&255:v&255;};auto rank=[&](int r0){if(!one)load(r0);u64 m=0;upk=0;wpk=0;
int nr=0;UFOR(q,8){u32 s=(u32)loc(xi[q],8*tk);upk|=(u64)s<<(8*q);if(s<(u32)NL){m|=1ull<<s;++nr;}}if(!BALLOT(__popcll(m)!=nr)){u32 b0=0,b1=0;
for(int s=0;s<NL;++s){u32 b=BALLOT((u32)(m>>s)&1u);if(lane==s)b0=b;if(lane==s-32)b1=b;}wc[w][lane]=__popc(b0);wc[w][32+lane]=__popc(b1);u32 lm=(1u<<lane)-1u;
UFOR(q,8){u32 s=(u32)(upk>>(8*q))&255u,c0=SHFL(b0,s&31u),c1=SHFL(b1,s&31u);wpk|=(u64)(u32)__popc((s<32u?c0:c1)&lm)<<(8*q);}}else{wc[w][lane]=wc[w][32+lane]=0;
__syncwarp();for(int l=0;l<32;++l){if(lane==l)UFOR(q,8){u32 s=(u32)(upk>>(8*q))&255u;if(s<(u32)NL)wpk|=(u64)(u32)(wc[w][s]++)<<(8*q);}__syncwarp();}}
__syncthreads();UFOR(h,2){int s=w+32*h,c=wc[lane][s];int y=c;UNROLL for(int o=1;o<32;o<<=1){int z=SHFL_UP(y,o);if(lane>=o)y+=z;}wpre[lane][s]=y-c;
if(lane==31)wsum[s]=y;}__syncthreads();};__syncthreads();if(nb==1){if(tid<T)UFOR(q,8){u32 s=(u32)loc(xi[q],8*tid);upk|=(u64)s<<(8*q);
if(s<(u32)NL)atomicAdd(&cnt[s],1);}__syncthreads();}else{NO_UNROLL for(int r0=t0;r0<t1;r0+=1024){rank(r0);if(tid<NLMAX)cnt[tid]+=wsum[tid];}
if(tid<NLMAX)rk_part[cb][256+tid]=cnt[tid];cooperative_groups::this_grid().sync();int s=tid>>4;int tot=0,pre=0;for(int b=tid&15;b<nb;b+=16){
int c=__ldcg(&rk_part[b][256+s]);tot+=c;pre+=b<cb?c:0;}UNROLL for(int o=8;o>0;o>>=1){tot+=SHFL_XOR(tot,o);pre+=SHFL_XOR(pre,o);}
if((tid&15)==0){cnt[s]=tot;rb[s]=pre;}__syncthreads();}int vq[8],xq[8],vm=0,vp=0;if(tid<NLMAX){int c=cnt[tid];int nA=0,sA=0,nB=0,sB=0,nC=0,sC=0;if(c>0){
int k=0,cr=c,r1=0,r2=0;while(cr>256){++k;cr-=256;}if(k>=1&&cr<=32){--k;r1=192;r2=96;}else r1=menu_size(cr);nA=k;sA=256;nB=1;sB=r1;nC=r2?1:0;sC=r2;}
gn[0][tid]=nA;gs[0][tid]=sA;gn[1][tid]=nB;gs[1][tid]=sB;gn[2][tid]=nC;gs[2][tid]=sC;vm=nA*sA+nB*sB+nC*sC;vp=nA+nB+nC;UNROLL for(int o=1;o<32;o<<=1){
int um=SHFL_UP(vm,o),up=SHFL_UP(vp,o);if(lane>=o){vm+=um;vp+=up;}}int cA=nA?size_class(sA):-1,cB=nB?size_class(sB):-1,cC=nC?size_class(sC):-1;UFOR(q,8){
vq[q]=(cA==q?nA:0)+(cB==q?nB:0)+(cC==q?nC:0);int x=vq[q];UNROLL for(int o=1;o<32;o<<=1){int y=SHFL_UP(x,o);if(lane>=o)x+=y;}xq[q]=x;}if(lane==31){
wtot[tid>>5][0]=vm;wtot[tid>>5][1]=vp;UFOR(q,8)wtot[tid>>5][2+q]=xq[q];}}__syncthreads();if(tid<NLMAX){int w1=tid>>5;mbase[tid+1]=vm+(w1?wtot[0][0]:0);
pbase[tid+1]=vp+(w1?wtot[0][1]:0);if(tid==0){mbase[0]=0;pbase[0]=0;}int run=0;UFOR(q,8){int tot=wtot[0][2+q]+wtot[1][2+q];
coff[q][tid]=run+xq[q]+(w1?wtot[0][2+q]:0)-vq[q];if(tid==0)ccnt[q]=tot;run+=tot;}}__syncthreads();NO_UNROLL for(int r0=t0;r0<t1;r0+=1024){if(!one)rank(r0);
if(r0+tid<t1){int4 p4[2];UFOR(q,8){u32 s=(u32)(upk>>(8*q))&255u;int pos=-1;if(s<(u32)NL){
pos=mbase[s]+(nb==1?atomicAdd(&rb[s],1):rb[s]+wpre[w][s]+(int)((wpk>>(8*q))&255u));a.rows[pos]=tk;if(a.rk)a.rk[pos]=rk0|q;}(&p4[q>>2].x)[q&3]=pos;}
*PTR(int4,a.rpos+8*tk)=p4[0];*PTR(int4,a.rpos+8*tk+4)=p4[1];}if(!one){__syncthreads();if(tid<NLMAX)rb[tid]+=wsum[tid];}}if(cb<nb-1)return;
int NP=pbase[NLMAX],tot_r=mbase[NL],fstr=2*a.G+64,sstr=2*(a.G+1),rstr=a.cap>256?a.cap-256:0;auto tinfo=[&](int i,int&e,int&j,int&N){
e=0;UNROLL for(int st=NLMAX/2;st>0;st>>=1)if(pbase[e+st]<=i)e+=st;j=i-pbase[e];int nA=gn[0][e],sA=gs[0][e],nB=gn[1][e],sB=gs[1][e],sC=gs[2][e];
int g=j<nA?0:j<nA+nB?1:2;N=g==0?sA:g==1?sB:sC;return mbase[e]+(g==0?sA*j:g==1?nA*sA+sB*(j-nA):nA*sA+nB*sB);};
auto sched_p=[&](int2*s13,int2*s2,int*flp,int po,int io){int mode=tid>>9,lt=tid&511,MB=mode?16:32,ot=a.ot[mode],G=a.G;
long long*stc=PTR(long long,&wc[0][0])+mode*NC;u32*scn=PTR(u32,stc+2*NC)+mode*NC,*scc=scn+2*NC;
long long*sa=stc+6*NC+mode*G,*ct=PTR(long long,&wpre[0][0])+mode*CTMAX;if(lt==0){u32 run=0;UFOR(k,NC){u32 x=(u32)((k<NW?2*MB:k==NC-1?MB/2:MB)*ccnt[k]);
stc[k]=64ll*a.sc[mode][k]+ot;scn[k]=x;run+=x;scc[k]=run;}}if(lt<G)sa[lt]=0;__syncthreads();u32 n2=scn[NC-1],NT=scc[NC-1];float fr=NT?(float)n2/(float)NT:0.f;
auto c2of=[&](u32 i){u32 q=(u32)((float)i*fr);u32 p=i*n2;q+=(q+1)*NT<=p;return q-(q*NT>p);};auto cpre=[&](u32 i){u32 q2=min(n2,c2of(i));u32 r1=i-q2,r2=q2;
long long c=0;UFOR(k,NC-1){u32 x=min(r1,scn[k]);c+=(long long)x*stc[k];r1-=x;}return c+(long long)min(r2,n2)*stc[NC-1];};auto ccls=[&](u32 i){
u32 q2=min(n2,c2of(i)),q2n=min(n2,c2of(i+1)),j=i-q2;long long c=stc[NC-2];UNROLL for(int k=NC-3;k>=0;--k)if(j<scc[k])c=stc[k];return q2n>q2?stc[NC-1]:c;};
int waves=(int)((NT+G-1)/G);bool sk=waves<=a.skw;int K=!sk?waves:(NT>=2u*G?(int)(NT/G)-1:0);u32 KG=sk?(u32)K*G:NT;if((u32)lt<=NT-KG)ct[lt]=cpre(KG+(u32)lt);
int nj=max(1,512/G),l0=lt%G;long long A=0;if(K>0&&lt<nj*G){
#pragma unroll 4
for(int k=lt/G;k<K;k+=nj){u32 pos=(u32)(k*G+((k&1)?G-1-l0:l0));if(pos<NT)A+=ccls(pos);}atomicAdd(PTR(unsigned long long,sa+l0),(unsigned long long)A);}
__syncthreads();A=lt<G?sa[lt]:0;long long pre=ct[0],tot=ct[NT-KG],S=tot-pre,X=(tot+G-1)/G;long long d=lt<G?max(0ll,X-A):0ll;long long D;
long long P=half_excl(d,red,D);if(lt<=G){int2 res=make_int2((int)NT,0);if(lt<G&&S>0&&D>0){long long target=pre+(long long)((double)S*(double)P/(double)D);
u32 lo=KG,hi=NT;while(hi-lo>1){u32 mid=(lo+hi)>>1;if(ct[mid-KG]<=target)lo=mid;else hi=mid;}long long tcl=ccls(lo);
int kb=(int)((u32)(target-ct[lo-KG])/(u32)((tcl-ot)/64));u32 tile=lo;if(kb<KSNAP)kb=0;if(kb>64-KSNAP){++tile;kb=0;}res=make_int2((int)tile,kb);}
(mode?s2:s13)[lt]=res;}if(lt==0){int*kd=flp+2*a.G+32*mode;kd[0]=K;kd[1]=(int)n2;kd[2]=(int)NT;kd[19]=io;int pc=po;UFOR(k,NC){kd[3+k]=(int)scn[k];kd[3+NC+k]=pc;
pc+=ccnt[k];}}};if(!(rstr>0&&tot_r>a.cap)){for(int i=tid;i<NP;i+=1024){int e,j,N,pos0=tinfo(i,e,j,N),c=size_class(N),nA=gn[0][e],nB=gn[1][e],ic=0;
if(nA&&size_class(gs[0][e])==c)ic+=min(j,nA);if(nB&&size_class(gs[1][e])==c&&j>=nA)ic+=min(j-nA,nB);if(j>=nA+nB&&size_class(gs[2][e])==c)ic+=j-nA-nB;
a.pinfo[coff[c][e]+ic]=make_int4(e,pos0,N,max(0,min(N,cnt[e]-(pos0-mbase[e]))));}__syncthreads();sched_p(a.seg13,a.seg2,a.flags,0,0);for(int p=1;p<a.maxp;++p){
if(tid<sstr)(a.seg13+p*sstr)[tid]=make_int2(0,0);if(tid==0){int*fp=a.flags+p*fstr+2*a.G;fp[0]=fp[1]=fp[2]=fp[19]=fp[32]=fp[33]=fp[34]=fp[51]=0;}}
for(int q=tid;q<2*a.G;q+=1024)a.flags[q]=0;}else{__shared__ int po[8],pc;if(tid==0)pc=0;for(int p=0;p<a.maxp;++p){
int lo=p*rstr,hi=p+1==a.maxp?tot_r+1:(p+1)*rstr;if(tid<8)ccnt[tid]=0;__syncthreads();
for(int i=tid;i<NP;i+=1024){int e,j,N,pos0=tinfo(i,e,j,N);if(pos0>=lo&&pos0<hi)atomicAdd(&ccnt[size_class(N)],1);}__syncthreads();
if(tid==0){int r=0;UFOR(k,8){po[k]=r;r+=ccnt[k];}}__syncthreads();int pb=pc;for(int i=tid;i<NP;i+=1024){int e,j,N,pos0=tinfo(i,e,j,N);
if(pos0>=lo&&pos0<hi)a.pinfo[pb+atomicAdd(&po[size_class(N)],1)]=make_int4(e,pos0,N,max(0,min(N,cnt[e]-(pos0-mbase[e]))));}__syncthreads();
int*fp=a.flags+p*fstr;sched_p(a.seg13+p*sstr,a.seg2+p*sstr,fp,pb,lo);for(int q=tid;q<2*a.G;q+=1024)fp[q]=0;__syncthreads();
if(tid==0){int r=0;UFOR(k,8)r+=ccnt[k];pc=pb+r;}__syncthreads();}}for(int e=tid>>5;e<NL;e+=32){UFOR(k,2){int q=mbase[e]+cnt[e]+lane+32*k;
if(q<mbase[e+1]){a.rows[q]=-1;if(a.rk)a.rk[q]=-1;}}}}
__global__ void pace_k(int64_t*st,int*row,int stop,const u64*peers,int64_t poff,int world,int rk){__shared__ int sv[3];u64 t;
ASM("mov.u64 %0,%%globaltimer;":"=l"(t));if(!stop){if(!threadIdx.x)st[1]=(int64_t)t;return;}if(!threadIdx.x){int64_t dt=(int64_t)t-st[1];
int64_t p=st[0]>0&&dt>0?min(dt*1000/st[0],(int64_t)INT32_MAX):0;if(p)st[2]=st[2]?st[2]+(p-st[2])/32:p;sv[0]=row[0]=(int)(p?st[2]+(p-st[2])/2:st[2]);
int64_t ep=st[3]+1;st[3]=ep;sv[1]=(int)(ep&1)*world;sv[2]=(int)ep;st[0]=0;__threadfence_system();}__syncthreads();if(peers&&threadIdx.x<world){
int*pb=(int*)((char*)peers[threadIdx.x]+poff);ASM("st.release.sys.global.b32 [%0],%1;"::"l"(pb+sv[1]+rk),"r"(sv[0]):"memory");
ASM("st.release.sys.global.b32 [%0],%1;"::"l"(pb+32+rk),"r"(sv[2]):"memory");}}
DEV void bf8_to_f(const uint4 v,float*f){const u32 w[4]={v.x,v.y,v.z,v.w};UFOR(i,4){f[2*i]=bf_lo(w[i]);f[2*i+1]=bf_hi(w[i]);}}
template<int OCC,int B>
__global__ void __launch_bounds__(256,OCC)combine_p(const bf16*__restrict__ Y,const int*__restrict__ rpos,
const float*__restrict__ tw,const float*__restrict__ postw,bf16*__restrict__ out,int T,const u32*arr,const int64_t*ep,int world){__shared__ float red[2][B][8];
int tid=threadIdx.x,lane=tid&31,wp=tid>>5;if(arr){
if(tid<world){u32 tgt=(u32)ep[3];u32 v;for(;;){ASM("ld.acquire.sys.global.u32 %0,[%1];":"=r"(v):"l"(arr+tid):"memory");if((int)(v-tgt)>=0)break;ASM("nanosleep.u32 200;":::"memory");}}
__syncthreads();}float pw[16];UFOR(i,4)*(float4*)(pw+4*i)=((const float4*)(postw+(i>>1)*2048+tid*8))[i&1];
int mp=((int)blockIdx.x<T&&lane<8)?__ldg(rpos+(size_t)blockIdx.x*8+lane):-1;int buf=0;NO_UNROLL for(int t=blockIdx.x;t<T;t+=gridDim.x){u32 m=BALLOT(mp>=0);
int tn=t+gridDim.x,np=(tn<T&&lane<8)?__ldg(rpos+(size_t)tn*8+lane):-1;bf16*orow=out+(size_t)t*4096;if(m==0u){mp=np;u32 o[8];
UFOR(i,8)o[i]=pack_bf2(0.f*pw[2*i],0.f*pw[2*i+1]);*(uint4*)(orow+tid*8)=make_uint4(o[0],o[1],o[2],o[3]);
*(uint4*)(orow+2048+tid*8)=make_uint4(o[4],o[5],o[6],o[7]);continue;}float mw=lane<8?__ldg(tw+(size_t)t*8+lane):0.f;int nv=__popc(m);if(m!=0xffu){
u32 src=__fns(m,0,lane+1)&7u;mp=SHFL(mp,src);mw=SHFL(mw,src);}float acc[16]={};NO_UNROLL for(int j0=0;j0<(B==8?1:nv);j0+=B){uint4 v[B][2]={};
UFOR(j,B)if(j0+j<nv){const bf16*yr=Y+(size_t)SHFL(mp,j0+j)*4096;v[j][0]=__ldg((const uint4*)(yr+tid*8));v[j][1]=__ldg((const uint4*)(yr+2048+tid*8));}
UFOR(j,B)if(j0+j<nv){float s=0.f;const u32 w[8]={v[j][0].x,v[j][0].y,v[j][0].z,v[j][0].w,v[j][1].x,v[j][1].y,v[j][1].z,v[j][1].w};
UFOR(i,8){float a=bf_lo(w[i])*pw[2*i],b=bf_hi(w[i])*pw[2*i+1];s=fmaf(a,a,s);s=fmaf(b,b,s);}UNROLL for(int o=16;o>0;o>>=1)s+=SHFL_XOR(s,o);
if(lane==0)red[buf][j][wp]=s;}__syncthreads();UFOR(j,B)if(j0+j<nv){float ss=0.f;UFOR(w,8)ss+=red[buf][j][w];float c=SHFL(mw,j0+j)*rsqrtf(ss*(1.f/4096.f)+1e-8f);
const u32 u[8]={v[j][0].x,v[j][0].y,v[j][0].z,v[j][0].w,v[j][1].x,v[j][1].y,v[j][1].z,v[j][1].w};UFOR(i,8){acc[2*i]+=c*bf_lo(u[i]);acc[2*i+1]+=c*bf_hi(u[i]);}}
buf^=1;}mp=np;u32 o[8];UFOR(i,8)o[i]=pack_bf2(acc[2*i]*pw[2*i],acc[2*i+1]*pw[2*i+1]);*(uint4*)(orow+tid*8)=make_uint4(o[0],o[1],o[2],o[3]);
*(uint4*)(orow+2048+tid*8)=make_uint4(o[4],o[5],o[6],o[7]);}}
struct Maps{CUtensorMap x256;XMaps h;YMaps y;};
template<int MODE,bool OFF=false>
static void launch_gemm(const GP&p,const Maps&m,int grid){
static const cudaError_t init=cudaFuncSetAttribute(gemm_k<MODE,OFF>,cudaFuncAttributeMaxDynamicSharedMemorySize,Cfg<MODE>::SMEM);(void)init;
auto st=at::cuda::getCurrentCUDAStream();if(MODE>=1){
TORCH_CHECK(launch_pdl(gemm_k<MODE,OFF>,grid,NTH,Cfg<MODE>::SMEM,st,p,m.x256,m.h,m.y)==cudaSuccess,"pf_moe PDL launch");
}else{gemm_k<MODE,OFF><<<grid,NTH,Cfg<MODE>::SMEM,st>>>(p,m.x256,m.h,m.y);C10_CUDA_KERNEL_LAUNCH_CHECK();}}
static CUtensorMap make_xmap(const Tensor&t,u32 boxrows){
static PFN_cuTensorMapEncodeTiled_v12000 enc=nullptr;if(!enc){cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&enc,cudaEnableDefault,&q);
TORCH_CHECK(enc!=nullptr,"cuTensorMapEncodeTiled unavailable");
}CUtensorMap m;cuuint64_t dims[2]={(cuuint64_t)KD,(cuuint64_t)t.size(0)},strides[1]={(cuuint64_t)KD*2};cuuint32_t box[2]={64,boxrows},estr[2]={1,1};
TORCH_CHECK(enc(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,t.data_ptr(),dims,strides,box,estr,CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed");return m;}
__global__ void __launch_bounds__(256)norm_mc_store_k(const bf16*__restrict__ y,const bf16*__restrict__ nw_bf,float eps,
uint4*mc,int rows,const u64*peers,u32*my_arr,u32*cta_st,int world,int rk){__shared__ float sred[8];__shared__ u32 ep_s;__shared__ int is_last;
int tid=threadIdx.x,lane=tid&31,wp=tid>>5;float nw[16];bf8_to_f(__ldg((const uint4*)(nw_bf+tid*8)),nw);bf8_to_f(__ldg((const uint4*)(nw_bf+2048+tid*8)),nw+8);
pdl_wait();pdl_launch();for(int r=blockIdx.x;r<rows;r+=gridDim.x){const bf16*yr=y+(size_t)r*4096;float xf[16];bf8_to_f(__ldg((const uint4*)(yr+tid*8)),xf);
bf8_to_f(__ldg((const uint4*)(yr+2048+tid*8)),xf+8);float s2=0.f;UFOR(i,16)s2=fmaf(xf[i],xf[i],s2);UNROLL for(int o=16;o>0;o>>=1)s2+=SHFL_XOR(s2,o);
if(lane==0)sred[wp]=s2;__syncthreads();float ssum=0.f;UFOR(w,8)ssum+=sred[w];float inv=rsqrtf(ssum*(1.f/4096.f)+eps);u32 o[8];
UFOR(i,8)o[i]=pack_bf2(xf[2*i]*inv*nw[2*i],xf[2*i+1]*inv*nw[2*i+1]);uint4*dst=mc+(size_t)r*512;
ASM("multimem.st.weak.global.v4.f32 [%0],{%1,%2,%3,%4};"::"l"(dst+tid),"r"(o[0]),"r"(o[1]),"r"(o[2]),"r"(o[3]):"memory");
ASM("multimem.st.weak.global.v4.f32 [%0],{%1,%2,%3,%4};"::"l"(dst+256+tid),"r"(o[4]),"r"(o[5]),"r"(o[6]),"r"(o[7]):"memory");
if(r+gridDim.x<rows)__syncthreads();}if(peers!=nullptr){__syncthreads();if(tid==0){if(gridDim.x==1u){is_last=1;}else{__threadfence_system();u32 old;
ASM("atom.acq_rel.gpu.global.inc.u32 %0,[%1],%2;":"=r"(old):"l"(cta_st),"r"(gridDim.x-1u):"memory");is_last=(old==gridDim.x-1u);}
if(is_last)ep_s=cta_st[1]=cta_st[1]+1u;}__syncthreads();if(is_last&&tid<32&&lane<world){u32 ep=ep_s;
ASM("st.release.sys.global.u32 [%0],%1;"::"l"((u32*)peers[lane]+rk),"r"(ep):"memory");u32 v;
do{ASM("ld.acquire.sys.global.u32 %0,[%1];":"=r"(v):"l"(my_arr+lane):"memory");}while((int)(v-ep)<0);}}else{ASM("fence.release.sys;":::"memory");}}}
void norm_mc_store(Tensor y,Tensor nw,double eps,int64_t mc,Tensor peers,Tensor my_arr,Tensor cta_st,int64_t rk){int rows=(int)y.size(0);if(rows==0)return;
bool b=peers.numel()>0;
TORCH_CHECK(pf::launch_pdl(pf::norm_mc_store_k,std::min(rows,124),256,0,at::cuda::getCurrentCUDAStream(),
(const bf16*)y.data_ptr(),(const bf16*)nw.data_ptr(),(float)eps,(uint4*)mc,rows,b?(const u64*)peers.data_ptr():nullptr,b?(u32*)my_arr.data_ptr():nullptr,
b?(u32*)cta_st.data_ptr():nullptr,(int)peers.numel(),(int)rk)==cudaSuccess,"norm_mc_store");}
void route(Tensor ids,Tensor ls,Tensor rows,Tensor rpos,Tensor pinfo,Tensor seg,Tensor flags,int64_t G,std::vector<int64_t>cost,int64_t nloc,
Tensor remap,Tensor rep,Tensor split,Tensor rk,int64_t S,Tensor acc,int64_t wmax,int64_t kp,Tensor pace,Tensor load,int64_t me,int64_t cap,int64_t maxp){
auto opt=[](Tensor&t){return t.numel()?t.data_ptr<int>():nullptr;};
pf::RouteArgs a{.ids=ids.data_ptr<int>(),.remap=opt(remap),.rep=(split.numel()||wmax>0)?opt(rep):nullptr,
.split=opt(split),.acc=acc.numel()?acc.data_ptr<int64_t>():nullptr,.pace=opt(pace),
.load=load.numel()?load.data_ptr<int64_t>():nullptr,.wmax=(int)wmax,.kp=(int)kp,.me=(int)me,.np=(int)pace.numel(),
.lstart=ls.data_ptr<int>(),.n=(int)ids.numel(),.rows=rows.data_ptr<int>(),.rpos=rpos.data_ptr<int>(),.rk=opt(rk),.S=(u32)S,
.pinfo=(int4*)pinfo.data_ptr<int>(),.seg13=(int2*)seg.data_ptr<int>(),.seg2=(int2*)seg.data_ptr<int>()+(G+1),
.flags=flags.data_ptr<int>(),.G=(int)G,.skw=(int)cost[18],.nloc=(int)nloc,.cap=(int)cap,.maxp=(int)maxp};
TORCH_CHECK(!(((uintptr_t)a.ids |(uintptr_t)a.rpos)& 15)&&a.n%8==0&&2*G < pf::CTMAX,"route: 16-B aligned ids, rpos");
FOR(m,2){FOR(k,8)a.sc[m][k]=(int)cost[9*m+k];a.ot[m]=(int)cost[9*m+8];}
int T=a.n/8,nb=T<=pf::RK_TPC?1:std::min({(int)G,pf::RK_CTAS,(T+pf::RK_TPC-1)/pf::RK_TPC+1});auto st=at::cuda::getCurrentCUDAStream();if(nb==1){
pf::route_k<<<1,1024,0,st>>>(a);C10_CUDA_KERNEL_LAUNCH_CHECK();}else{void*args[]={&a};
C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)pf::route_k,nb,1024,args,0,st));
}}
static pf::GP mk_gp(int m,Tensor&W,Tensor&gs,Tensor&X,Tensor&ro,Tensor&pi,const int2*sg,Tensor&pa,int*fl,Tensor&out,Tensor&xs,int64_t g,Tensor&pr,Tensor&R){
bool w2=m>=1;return{(const u8*)W.data_ptr(),gs.data_ptr<float>(),(const bf16*)X.data_ptr(),ro.data_ptr<int>(),(const int4*)pi.data_ptr<int>(),
sg+(w2?g+1:0),pa.data_ptr<float>(),fl+(w2?g:0),fl+2*g+(w2?32:0),(bf16*)(m==2?pr.data_ptr():out.data_ptr()),
m==2?(const float*)xs.data_ptr():nullptr,w2?16:32,R.numel()?(const u8*)R.data_ptr():nullptr,(int)W.size(0),(size_t)W.stride(0)};}
void gemm(int64_t mode,Tensor W,Tensor gs,Tensor X,Tensor rows,Tensor pinfo,Tensor seg,Tensor part,Tensor flags,Tensor out,Tensor xs,int64_t grid,
Tensor peer,Tensor R){auto p=mk_gp(mode,W,gs,X,rows,pinfo,(const int2*)seg.data_ptr<int>(),part,flags.data_ptr<int>(),out,xs,grid,peer,R);pf::Maps m={};
const u32 yb[9]={16,64,96,128,144,192,224,256,32},hb[7]={8,16,32,48,64,96,128};FOR(i,pf::NYB)m.y.m[i]=pf::make_xmap(out,yb[i]);
if(mode>=1){m.x256=pf::make_xmap(X,pf::BNW);FOR(i,7)m.h.m[i]=pf::make_xmap(X,hb[i]);}if(mode==0)pf::launch_gemm<0>(p,m,(int)grid);
else if(mode==1)pf::launch_gemm<1>(p,m,(int)grid);else pf::launch_gemm<2>(p,m,(int)grid);}
void gemm_mp(Tensor W13,Tensor gs13,Tensor W2,Tensor gs2,Tensor X,Tensor ro,Tensor pi,
Tensor seg,Tensor pa,Tensor fl,Tensor in2,Tensor rk,int64_t g,Tensor pr,Tensor R13,Tensor R2,int64_t mp){pf::Maps m0={},m2={};
const u32 yb[9]={16,64,96,128,144,192,224,256,32},hb[7]={8,16,32,48,64,96,128};FOR(i,pf::NYB)m0.y.m[i]=pf::make_xmap(in2,yb[i]);
m2.x256=pf::make_xmap(in2,pf::BNW);FOR(i,7)m2.h.m[i]=pf::make_xmap(in2,hb[i]);auto*sb=(const int2*)seg.data_ptr<int>();int*fb=fl.data_ptr<int>();
for(int q=0;q<(int)mp;++q){auto p0=mk_gp(0,W13,gs13,X,ro,pi,sb+q*2*(g+1),pa,fb+q*(2*g+64),in2,rk,g,pr,R13);
auto p2=mk_gp(2,W2,gs2,in2,ro,pi,sb+q*2*(g+1),pa,fb+q*(2*g+64),in2,rk,g,pr,R2);
if(q){pf::launch_gemm<0,true>(p0,m0,(int)g);pf::launch_gemm<2,true>(p2,m2,(int)g);}
else{pf::launch_gemm<0,false>(p0,m0,(int)g);pf::launch_gemm<2,false>(p2,m2,(int)g);}}}
void combine(Tensor Y,Tensor rpos,Tensor tw,Tensor postw,Tensor out,c10::optional<Tensor>arr,c10::optional<Tensor>ep){int T=(int)out.size(0);if(T==0)return;
static const int nsm=at::cuda::getCurrentDeviceProperties()->multiProcessorCount;bool d8=Y.size(0)==(int64_t)T*8&&T>=1024;
const u32*a=arr&&arr->numel()?(const u32*)arr->data_ptr():nullptr;const int64_t*e=a?ep->data_ptr<int64_t>():nullptr;int w=a?(int)arr->numel():0;if(d8){
pf::combine_p<2,8><<<min(T,4*nsm),256,0,at::cuda::getCurrentCUDAStream()>>>(
(const bf16*)Y.data_ptr(),rpos.data_ptr<int>(),tw.data_ptr<float>(),postw.data_ptr<float>(),(bf16*)out.data_ptr(),T,a,e,w);}else{
pf::combine_p<3,2><<<min(T,6*nsm),256,0,at::cuda::getCurrentCUDAStream()>>>(
(const bf16*)Y.data_ptr(),rpos.data_ptr<int>(),tw.data_ptr<float>(),postw.data_ptr<float>(),(bf16*)out.data_ptr(),T,a,e,w);}C10_CUDA_KERNEL_LAUNCH_CHECK();}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
m.def("norm_mc_store",&norm_mc_store,py::arg("y"),py::arg("nw"),py::arg("eps"),py::arg("mc"),
py::arg("peers")=Tensor(),py::arg("my_arr")=Tensor(),py::arg("cta_st")=Tensor(),py::arg("rk")=0);m.def("memop",[](int64_t addr,int64_t v,bool wait){
static void*op[2];if(!op[wait]){cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint(wait?"cuStreamWaitValue32":"cuStreamWriteValue32",&op[wait],cudaEnableDefault,&q);}
using F=CUresult(*)(CUstream,CUdeviceptr,cuuint32_t,unsigned);
TORCH_CHECK(op[wait]&&((F)op[wait])(at::cuda::getCurrentCUDAStream(),(CUdeviceptr)addr,(cuuint32_t)v,0)==CUDA_SUCCESS);
});m.def("route",&route,py::arg("ids"),py::arg("ls"),py::arg("rows"),py::arg("rpos"),py::arg("pinfo"),
py::arg("seg"),py::arg("flags"),py::arg("G"),py::arg("cost"),py::arg("nloc"),py::arg("remap"),
py::arg("rep"),py::arg("split"),py::arg("rk"),py::arg("S"),py::arg("acc")=Tensor(),
py::arg("wmax")=0,py::arg("kp")=0,py::arg("pace")=Tensor(),py::arg("load")=Tensor(),py::arg("me")=0,py::arg("cap")=0,py::arg("maxp")=1);
m.def("pace",[](Tensor st,Tensor row,bool stop,Tensor peers,int64_t poff,int64_t rk){
pf::pace_k<<<1,32,0,at::cuda::getCurrentCUDAStream()>>>(st.data_ptr<int64_t>(),row.data_ptr<int>(),stop,
peers.numel()?(const u64*)peers.data_ptr():nullptr,poff,(int)peers.numel(),(int)rk);
},py::arg("st"),py::arg("row"),py::arg("stop"),py::arg("peers")=Tensor(),py::arg("poff")=0,py::arg("rk")=0);m.def("gemm",&gemm);m.def("gemm_mp",&gemm_mp);
m.def("combine",&combine,py::arg("Y"),py::arg("rpos"),py::arg("tw"),py::arg("postw"),py::arg("out"),py::arg("arr")=py::none(),py::arg("ep")=py::none());}
