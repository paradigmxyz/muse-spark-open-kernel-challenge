#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace r6v{
#include "r6_common.cuh"
constexpr int KBN=64,CHUNK=9216,UNIT=1152,WBYTES=36864,WST=3,NMAX=24,XSLOT=16384,XST=4,IR=4,IRW=8,THREADS=640,NWARP=THREADS/32,NCW=16,CWARP=3,NGT=64,XCH=24576,
MAXR=8184,OFF_X=0,OFF_W=OFF_X+XST*XSLOT,OFF_XCH=OFF_W+WST*WBYTES,OFF_TOK=OFF_XCH+XCH;
static_assert(MAXR<=XCH,"loc borrows XCH");
constexpr int OFF_CNTW=OFF_TOK+MAXR*2,OFF_SCH=OFF_CNTW+NWARP*32*4,OFF_ITEM=OFF_SCH+2048,GSM_OFF=1088,OFF_PST=OFF_ITEM+IR*IRW*4,NPST=16,
OFF_CMB=OFF_PST+NPST*32*4,CW2=34,CTOK=70,CSET=72,CBASE=72,CEPO=CBASE+2*CSET,CSLOT=66;
#define MBG_CTL (p.ctrl+CBASE+PTR(const int,sm+OFF_CMB)[65])
constexpr int OFF_BAR=OFF_CMB+(32+32+4+128+16)*4,NBAR=2*WST+2*XST+2*IR,SMEM_USED=OFF_BAR+NBAR*8,SMEM_BYTES=SMEM_USED+1024;
static_assert(SMEM_BYTES<=232448);
__host__ __device__ constexpr int kx_of(int np){return np<=8?16:(np<=16?8:(np<=32?4:(np<=64?2:1)));}
constexpr int HM=8,NWW=128;__host__ __device__ constexpr int hw_bucket(int n){return n<=64?3+max(n-9,0)/8:9+(n-49)/16;}
constexpr int REGP=64,REGC=104;
static_assert((96-REGP)*128>=(REGC-96)*512);
constexpr int WGCH=2304;
DEV u32 mbar_try_h(u32 bar,u32 parity){u32 ok;ASM("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1,[%1],%2,%3;\nselp.u32 %0,1,0,P1;\n}\n"
:"=r"(ok):"r"(bar),"r"(parity),"n"(0x989680):"memory");return ok;}
DEV void mbar_wait_h(u32 bar,u32 parity){if(!mbar_try_h(bar,parity))while(!mbar_try_h(bar,parity)){}}
__device__ __noinline__ void mbar_wait_slow_ni(u32 bar,u32 parity){while(!mbar_try_h(bar,parity)){}}
template<bool INL>DEV void mbar_wait_t(u32 bar,u32 parity){
if constexpr(INL)mbar_wait_c(bar,parity);else{if(!mbar_try_h(bar,parity))mbar_wait_slow_ni(bar,parity);}}
template<int N>DEV void ring_next(int&s,u32&ph){if(++s==N){s=0;ph^=1;}}
DEV void red_add_u32(u32*p,u32 v){ASM("red.relaxed.gpu.global.add.u32 [%0],%1;"::"l"(p),"r"(v):"memory");}
DEV int ld_cg_s32(const int*p){int v;ASM("ld.global.cg.s32 %0,[%1];":"=r"(v):"l"(p));return v;}
DEV float ld_cg_f32(const float*p){float v;ASM("ld.global.cg.f32 %0,[%1];":"=f"(v):"l"(p));return v;}
DEV uint4 ld_cg_u4(const void*p){uint4 v;ASM("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}
DEV void st_sh_f32(u32 addr,float v){ASM("st.shared.f32 [%0],%1;"::"r"(addr),"f"(v):"memory");}
DEV float ld_sh_f32(u32 addr){float v;ASM("ld.shared.f32 %0,[%1];":"=f"(v):"r"(addr):"memory");return v;}
DEV void stsm4t(u32 a,u32 r0,u32 r1,u32 r2,u32 r3){ASM("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0],{%1,%2,%3,%4};"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}
DEV constexpr bool r6v_lean(bool l=false){return l;}
template<bool FMA>
DEV u32 sc_pair(u32 w,int u,u32 smul){return __byte_perm(w,0u,u?0x4342u:0x4140u)*(FMA?smul:16u)+0x73007300u;}
template<bool FMA>
DEV u32 sc_quad(uint2 c,int lane,u32 smul){return sc_pair<FMA>(lane&2?c.y:c.x,lane&1,smul);}
DEV u32 sc_step(u32 mine,int s){return SHFL(mine,s,4);}
constexpr u32 MSK=0x81C081C0u;
DEV uint4 dq(u32 w,u32 R){u32 p0=w&MSK,p1=__funnelshift_l(w,w,10)&MSK,p2=__funnelshift_l(w,w,13)&MSK,p3=((w&0x001B001Bu)*16648u)&MSK;
return make_uint4(hmul2(p0,bc_lo(R)),hmul2(p1,bc_hi(R)),hmul2(p2,bc_lo(R)),hmul2(p3,bc_hi(R)));}
template<int N,bool FMA>
DEV void mma_k64(float(&acc0)[N/2],float(&acc1)[N/2],const uint4 q0,const uint4 q1,uint2 c0,uint2 c1,u32 xs,int lane,u32 smul){int r=lane&7,mq=lane>>3;
const u32 w0[4]={q0.x,q0.y,q0.z,q0.w},w1[4]={q1.x,q1.y,q1.z,q1.w};u32 m0=sc_quad<FMA>(c0,lane,smul),m1=sc_quad<FMA>(c1,lane,smul);UFOR(h,2){uint4 bh[N/8];
UFOR(i,N/8)ldsm4(xs+(8*i+r)*128+(((4*h+mq)^r)<<4),&bh[i].x);UFOR(u,2){int s=2*h+u;u32 R0=sc_step(m0,s),R1=sc_step(m1,s);uint4 A0=dq(w0[s],R0),A1=dq(w1[s],R1);
UFOR(i,N/8){u32 b0=u?bh[i].z:bh[i].x,b1=u?bh[i].w:bh[i].y;mma16816(acc0+4*i,&A0.x,b0,b1);mma16816(acc1+4*i,&A1.x,b0,b1);}}}}
struct Params{const u8*w13;const u8*w2;const float*gs13;const float*gs2;const bf16*xm;const int*ids;bf16*act;bf16*y;int*slot_of;u32*ctrl;
const float*tw;const float*postw;bf16*out;int T;u64 atab;const u8*plan;u32 smul;int early;const int*cnt,*offe,*toks_g,*rk;const u64*peer;};
constexpr int OFF_PXM=1536,OFF_PSL=1792;
#define R6V_CODE(G) ((u32)(G)<256u?(int)pxm[G]:255)
struct Ring{int ws,xs;u32 wph,xph;};
#define R6V_STORE_ACT \
bf16*dst=p.act+(size_t)slot0*4096+col; \
UFOR(j,N/8){ \
int tok=8*j+2*t; \
if(tok<n)dst[(size_t)tok*4096]=__float2bfloat16_rn(silu_mul(gs*a[4*j],gs*a[4*j+2])); \
if(tok+1<n)dst[(size_t)(tok+1)*4096]=__float2bfloat16_rn(silu_mul(gs*a[4*j+1],gs*a[4*j+3])); \
}
#define R6V_STORE_Y \
bf16*dst=p.y+(size_t)slot0*4096+o; \
UFOR(j,N/8){ \
int tok=8*j+2*t; \
if(tok<n){ \
dst[(size_t)tok*4096]=__float2bfloat16_rn(gs*a[4*j]); \
dst[(size_t)tok*4096+8]=__float2bfloat16_rn(gs*a[4*j+2]); \
} \
if(tok+1<n){ \
dst[(size_t)(tok+1)*4096]=__float2bfloat16_rn(gs*a[4*j+1]); \
dst[(size_t)(tok+1)*4096+8]=__float2bfloat16_rn(gs*a[4*j+3]); \
} \
}
template<int N>
DEV void epilogue(const Params&p,int phase,int mg,int slot0,int n,int cw,int wl,int lane,const float(&acc0)[N/2],const float(&acc1)[N/2],float gs){
int g=lane>>2,t=lane&3;if(phase==1){UFOR(b,2){const float*a=b?acc1:acc0;int col=(mg*4+2*cw+(wl>>1))*32+(2*(wl&1)+b)*8+g;R6V_STORE_ACT}}else{UFOR(b,2){
const float*a=b?acc1:acc0;int o=(mg*4+2*cw+(wl>>1))*64+(2*(wl&1)+b)*16+g;R6V_STORE_Y}}}
#define R6V_BARS u32 B_WF=bar,B_WE=bar+8*WST,B_XF=bar+8*(2*WST),B_XE=bar+8*(2*WST+XST);
#define R6V_GS float gs=ld_sh_f32(sbase+OFF_SCH+GSM_OFF+4*((rec[0]==1?0:32)+rec[1]));
template<int N,bool INL=true,bool RS=false>
DEV void run_item(const Params&p,const int*rec,Ring&rg,u32 sbase,u32 bar,int cwi,int lane,std::bool_constant<RS> ={}){
constexpr int KX=kx_of(N);int rl=rec[7]&15,U=8>>rl,NKG=2<<rl,KPS=4<<rl,spx=KX>>(2+rl);R6V_BARS const int uo=cwi&(U-1),kg=cwi>>(3-rl);float acc0[N/2],acc1[N/2];
UFOR(i,N/2){acc0[i]=0.f;acc1[i]=0.f;}u32 wbase=sbase+OFF_W+(u32)cwi*UNIT+lane*16;u32 xoff=(u32)(kg*(N*128)),xstep=(u32)(KPS*(N*128)),xhalf=(u32)(NKG*(N*128));
NO_UNROLL FOR(xsl,KBN/KX){u32 xb=sbase+OFF_X+rg.xs*XSLOT+xoff;NO_UNROLL FOR(j,spx){mbar_wait_t<INL>(B_WF+8*rg.ws,rg.wph);
if(j==0)mbar_wait_t<INL>(B_XF+8*rg.xs,rg.xph);u32 wb=wbase+rg.ws*WBYTES-(u32)(cwi&1)*128u;
uint4 qa0=lds128(wb),qa1=lds128(wb+512),qb0=lds128(wb+16*UNIT),qb1=lds128(wb+16*UNIT+512);u32 sc=wb+2048-16*lane-(u32)(cwi&1)*896u+8*(lane>>2);
uint2 sa0=lds64(sc),sa1=lds64(sc+64),sb0=lds64(sc+16*UNIT),sb1=lds64(sc+16*UNIT+64);mma_k64<N,INL>(acc0,acc1,qa0,qa1,sa0,sa1,xb,lane,p.smul);
mma_k64<N,INL>(acc0,acc1,qb0,qb1,sb0,sb1,xb+xhalf,lane,p.smul);if(lane==0)mbar_arrive(B_WE+8*rg.ws);ring_next<WST>(rg.ws,rg.wph);xb+=xstep;}
if(lane==0)mbar_arrive(B_XE+8*rg.xs);ring_next<XST>(rg.xs,rg.xph);}u32 xc=sbase+OFF_XCH;if(kg>0){u32 a=xc+(u32)(((kg-1)*U+uo)*N*32+lane)*4;
UFOR(f,N/2){st_sh_f32(a+f*128,acc0[f]);st_sh_f32(a+(N/2+f)*128,acc1[f]);}}named_bar(2,NCW*32);if(kg==0){NO_UNROLL for(int k=1;k<NKG;++k){
u32 a=xc+(u32)(((k-1)*U+uo)*N*32+lane)*4;UFOR(f,N/2){acc0[f]+=ld_sh_f32(a+f*128);acc1[f]+=ld_sh_f32(a+(N/2+f)*128);}}}if(kg==0){int ug=((rec[7]>>4)&15)+uo;
R6V_GS epilogue<N>(p,rec[0],rec[2],rec[3],rec[4],ug>>2,ug&3,lane,acc0,acc1,gs);}}
template<int N>
DEV void epilogue1(const Params&p,int phase,int mg,int slot0,int n,int mb,int wl,int lane,const float(&a)[N/2],float gs){int g=lane>>2,t=lane&3;if(phase==1){
int col=(mg*4+mb)*32+wl*8+g;R6V_STORE_ACT}else{int o=(mg*4+mb)*64+wl*16+g;R6V_STORE_Y}}
template<int N>
DEV void epilogue1_rs(const Params&p,u32 sbase,int ph,int mg,int s0,int na,int mb,int wl,int lane,const float(&a)[N/2],float gs){
constexpr int NS=(N+31)&~31;u32 stg=sbase+OFF_XCH;named_bar(2,NCW*32);if(ph==1){int ob=32*mb+8*wl,blk=ob>>6,c=(ob&63)>>3;
UFOR(i,NS/32){u32 r[4]={};UFOR(k,4){int j=4*i+k;if(j<N/8)r[k]=pack_bf2(silu_mul(gs*a[4*j],gs*a[4*j+2]),silu_mul(gs*a[4*j+1],gs*a[4*j+3]));}
int n=8*(4*i+(lane>>3))+(lane&7);stsm4t(stg+(u32)((blk*NS+n)*128+((c^(n&7))<<4)),r[0],r[1],r[2],r[3]);}named_bar(2,NCW*32);int ct=mb*128+wl*32+lane,c16=ct&15;
for(int r=ct>>4;r<na;r+=32)*PTR(uint4,p.act+(size_t)(s0+r)*4096u+mg*128+c16*8)=lds128(stg+(u32)(((c16>>3)*NS+r)*128+(((c16&7)^(r&7))<<4)));
named_bar(2,NCW*32);return;}UFOR(h,2){if((mb>>1)==h)UFOR(hi,2){int ob=64*(mb&1)+16*wl+8*hi,blk=ob>>6,c=(ob&63)>>3;
UFOR(i,NS/32){u32 r[4]={};UFOR(k,4){int j=4*i+k;if(j<N/8)r[k]=pack_bf2(a[4*j+2*hi]*gs,a[4*j+2*hi+1]*gs);}
int n=8*(4*i+(lane>>3))+(lane&7);stsm4t(stg+(u32)((blk*NS+n)*128+((c^(n&7))<<4)),r[0],r[1],r[2],r[3]);}}named_bar(2,NCW*32);
int ct=mb*128+wl*32+lane,c16=ct&15,co=mg*256+h*128+c16*8;for(int r=ct>>4;r<na;r+=32){int rk=__ldg(p.rk+s0+r);
if(rk>=0)*PTR(uint4,(char*)__ldg(p.peer+(rk>>16))+((size_t)(rk&0xffff)*8192u+(size_t)co*2u))=lds128(stg+(u32)(((c16>>3)*NS+r)*128+(((c16&7)^(r&7))<<4)));}
named_bar(2,NCW*32);}}
template<int N,int SG,bool RS=false>
DEV void run_wgw(const Params&p,const int*rec,Ring&rg,u32 sbase,u32 bar,int cwi,int lane,std::bool_constant<RS> ={}){
constexpr int KX=kx_of(N);R6V_BARS const int mb=cwi>>2,wl=cwi&3,g=lane>>2;float acc[N/2];UFOR(i,N/2)acc[i]=0.f;u32 wofs,sofs;
ASM("mov.u32 %0,%1;":"=r"(wofs):"r"(sbase+OFF_W+(u32)(mb*WGCH+wl*512+lane*16)));ASM("mov.u32 %0,%1;":"=r"(sofs):"r"(sbase+OFF_W+(u32)(mb*WGCH+2048+wl*64+g*8)));
u64 dx0=desc_sw<1024,1>(sbase+OFF_X);NO_UNROLL FOR(st,KBN/4){mbar_wait_c(B_WF+8*rg.ws,rg.wph);u32 wb=(u32)(rg.ws*WBYTES);UFOR(j,4){int kx=(4*st+j)&(KX-1);
if(kx==0){mbar_wait_c(B_XF+8*rg.xs,rg.xph);fence_async();}u32 wo=wb+(u32)(j*CHUNK);uint4 q=lds128(wofs+wo);
const u32 w[4]={q.x,q.y,q.z,q.w},m=sc_quad<true>(lds64(sofs+wo),lane,p.smul);u64 d=dx0+(u32)(rg.xs*(XSLOT/16)+kx*(N*8));UNROLL for(int s0=0;s0<4;s0+=SG){
uint4 A[SG];UFOR(u,SG)A[u]=dq(w[s0+u],sc_step(m,s0+u));wg_fence();UFOR(u,SG)wgmma<N>(acc,&A[u].x,d+2*(s0+u));wg_commit();wg_wait<0>();}if(kx==KX-1){
if(lane==0)mbar_arrive(B_XE+8*rg.xs);ring_next<XST>(rg.xs,rg.xph);}}if(lane==0)mbar_arrive(B_WE+8*rg.ws);ring_next<WST>(rg.ws,rg.wph);}R6V_GS
if constexpr(RS)epilogue1_rs<N>(p,sbase,rec[0],rec[2],rec[3],rec[4],mb,wl,lane,acc,gs);else epilogue1<N>(p,rec[0],rec[2],rec[3],rec[4],mb,wl,lane,acc,gs);}
template<int NP,int KX,int NR,bool ZFILL,int K=0>
DEV void gcopy(u32 d,const bf16*s,const u32(&o)[NR],const bool(&a)[NR]){if constexpr(K<KX*NR){
constexpr int kbl=K/NR,i=K%NR;
if constexpr(ZFILL)ASM("cp.async.cg.shared.global [%0+%2],[%1+%3],16,%4;"::"r"(d),"l"(s+o[i]),"n"((kbl*NP+8*i)*128),"n"(kbl*128),"r"(a[i]?16u:0u):"memory");
else if(a[i])ASM("cp.async.cg.shared.global [%0+%2],[%1+%3],16;"::"r"(d),"l"(s+o[i]),"n"((kbl*NP+8*i)*128),"n"(kbl*128):"memory");
gcopy<NP,KX,NR,ZFILL,K+1>(d,s,o,a);}}
template<int NP,bool LEAN=false,bool EXT=false>
DEV void gather_t(const Params&p,const uint16_t*toks,u32 sbase,u32 B_XF,u32 B_XE,int ph,int slot0,int n,int j0,int c,int&xs,u32&xph){
constexpr int KX=kx_of(NP),NR=NP/8;
static_assert(KX*NP*128<=XSLOT);
const bf16*rb=(ph==1?p.xm:p.act)+c*8;u32 ro[NR];bool act[NR];UFOR(i,NR){int j=j0+8*i;act[i]=j<n;int jj=act[i]?j:0;
ro[i]=(u32)(ph==1?(EXT?__ldg(p.toks_g+slot0+jj):(int)toks[slot0+jj]):slot0+jj)*4096u;}u32 sw=(u32)(j0*128+((c^j0)<<4));NO_UNROLL for(int kb0=0;kb0<KBN;kb0+=KX){
if constexpr(LEAN)mbar_wait_t<false>(B_XE+8*xs,xph^1);else mbar_wait_h(B_XE+8*xs,xph^1);gcopy<NP,KX,NR,!LEAN>(sbase+OFF_X+xs*XSLOT+sw,rb,ro,act);rb+=KX*64;
cp_async_mbar_arrive(B_XF+8*xs);ring_next<XST>(xs,xph);}}
#define R6V_ISCAN(V,SCAN) _Pragma(SCAN)for(int d=1;d<32;d<<=1){int yv=SHFL_UP(V,d);if(lane>=d)V+=yv;}
#define R6V_SLOTS(SCAN) \
int w=warp-1,CW=((NF+(NWARP-1)*32-1)/((NWARP-1)*32))*32,f0=w*CW,f1=min(NF,f0+CW); \
for(int fb=f0;fb<f1;fb+=32){ \
int f=fb+lane,e=f<f1?loc[f]:255; \
u32 peers=__match_any_sync(FULL,e); \
if(e<32&&lane==__ffs(peers)-1)cntw[w*32+e]+=__popc(peers); \
} \
named_bar(3,(NWARP-1)*32); \
if(warp==1){ \
int c=cnt[lane]; \
int x=c; \
R6V_ISCAN(x,SCAN) \
int run=x-c; \
FOR(i,NWARP-1){int v=cntw[i*32+lane];cntw[i*32+lane]=run;run+=v;} \
} \
named_bar(3,(NWARP-1)*32); \
for(int fb=f0;fb<f1;fb+=32){ \
int f=fb+lane,e=f<f1?loc[f]:255; \
u32 peers=__match_any_sync(FULL,e); \
int rank=__popc(peers&((1u<<lane)-1u)); \
int slot=-1; \
if(e<32){slot=cntw[w*32+e]+rank;toks[slot]=(uint16_t)(f>>3);} \
if(blockIdx.x==0&&f<f1)p.slot_of[f]=slot; \
__syncwarp(); \
if(e<32&&lane==__ffs(peers)-1)cntw[w*32+e]+=__popc(peers); \
__syncwarp(); \
} \
named_bar(3,(NWARP-1)*32);
#define R6V_RUN(...) __VA_ARGS__(p,rec,rg,sbi,bar,cwi,lane,std::bool_constant<RS>{});break
#define R6V_SCAN(SCAN) \
int sp=(i2<<16)|i1; \
R6V_ISCAN(sp,SCAN) \
s1=sp&0xFFFF;s2=sp>>16;
#define R6V_SPLIT(UDIV) \
uoff=(lo&((1<<rl)-1))*(8>>rl);lo>>=rl; \
if(ntl==1){mg=lo;tt=0;}else{mg=UDIV?(int)((u32)lo/(u32)ntl):lo/ntl;tt=lo-mg*ntl;}
#define R6V_NEXT(WAIT) \
int sl=it&(IR-1); \
WAIT(B_IF+8*sl,(it/IR)&1); \
const int*rec=items+sl*IRW;
#define R6V_GATHER_LOOP(WAIT,CTL,...) \
int xt=tid-32,c=xt&7,j0=xt>>3; \
int xs=0;u32 xph=0; \
for(int it=0;;++it){ \
R6V_NEXT(WAIT) \
const int ph=rec[0]; \
if(!ph)break; \
int e=rec[1],slot0=rec[3],n=rec[4],need=rec[6]; \
__syncwarp(); \
if(lane==0)mbar_arrive(B_IE+8*sl); \
if(ph==2){ \
if(xt==0){ \
const u32*cw13=CTL+2+e; \
while(ld_acquire(cw13)<(u32)need){__nanosleep(64);} \
} \
named_bar(1,NGT); \
} \
switch(rec[5]){__VA_ARGS__} \
}
#define R6V_GATHER(NP,...) gather_t<NP,r6v_lean(__VA_ARGS__),RS>(p,toks,sbase,B_XF,B_XE,ph,slot0,n,j0,c,xs,xph);break
#define R6V_CLAIM(CTL) \
int cur=(int)blockIdx.x; \
if(it){ \
if(lane==0)cur=(int)gridDim.x+(int)atomicAdd(CTL,1u); \
cur=SHFL(cur,0); \
} \
int sl=it&(IR-1);
#define R6V_ITEM(UDIV,...) \
int ph=0,e=0,mg=0,tt=0,rl=0,uoff=0; \
if(cur<tot1){ \
int r=__popc(BALLOT(s1<=cur)); \
e=SHFL(er,r); \
int lo=cur-SHFL(s1-i1,r); \
int ntl=SHFL(ntr,r); \
__VA_ARGS__ \
R6V_SPLIT(UDIV) \
ph=1; \
}else if(cur-tot1<tot2){ \
int i2c=cur-tot1,r=__popc(BALLOT(s2<=i2c)); \
e=SHFL(er,r); \
rl=SHFL(r2,r); \
int lo=i2c-SHFL(s2-i2,r); \
int ntl=SHFL(ntr,r); \
R6V_SPLIT(UDIV) \
ph=2; \
} \
int ce=SHFL(c,e),oe=SHFL(offe,e); \
int tce=SHFL(tc,e),nte=SHFL(nt,e);
#define R6V_REC(HOT,UNITS) \
if(ph){ \
int tok0=tt*tce,n=min(ce-tok0,tce); \
rec[0]=ph;rec[1]=e;rec[2]=mg;rec[3]=oe+tok0;rec[4]=n; \
rec[5]=HOT?hw_bucket(n):(n-1)>>3; \
rec[6]=256*nte;rec[7]=rl|(uoff<<4)|(UNITS?(8>>rl)<<8:0); \
}else{ \
rec[0]=0;rec[7]=0; \
}
#define R6V_WSRC \
size_t se=psl[e]; \
const u8*src=ph==1?p.w13+(se*32+mg)*KBN*CHUNK:p.w2+(se*16+mg)*KBN*CHUNK;
#define R6V_LOAD_IDS(...) \
int v[PER]; \
UFOR(i,PER){int f=tid+i*THREADS;v[i]=f<NF?ld_cg_s32(p.ids+f):0;} \
__VA_ARGS__ \
UFOR(i,PER){ \
int f=tid+i*THREADS; \
if(f<NF){ \
int e=R6V_CODE(v[i]); \
loc[f]=(u8)(e<32?e:255); \
if(e<32)atomicAdd(&cnt[e],1); \
} \
}
#define R6V_RANK(V) \
int rank; \
{ \
int mx=__reduce_max_sync(FULL,V); \
u32 eq=FULL; \
int gt=0; \
for(int bt=31-__clz(mx|1);bt>=0;--bt){ \
u32 ones=BALLOT((V>>bt)&1); \
if((V>>bt)&1)eq&=ones;else{gt+=__popc(eq&ones);eq&=~ones;} \
} \
rank=gt+__popc(eq&((1u<<lane)-1u)); \
}
#define R6V_SMEM \
extern __shared__ __align__(1024)u8 smem_raw[]; \
u8*sm=smem_raw+((1024u-(su32(smem_raw)&1023u))&1023u); \
u32 sbase=su32(sm); \
int*cnt=PTR(int,sm+OFF_SCH); \
int*order=cnt+32; \
uint16_t*toks=PTR(uint16_t,sm+OFF_TOK); \
u8*loc=sm+OFF_XCH; \
u8*pxm=sm+OFF_SCH+OFF_PXM; \
u8*psl=sm+OFF_SCH+OFF_PSL; \
float*gsm=PTR(float,sm+OFF_SCH+GSM_OFF); \
int*cntw=PTR(int,sm+OFF_CNTW); \
int*items=PTR(int,sm+OFF_ITEM); \
u32 bar=sbase+OFF_BAR; \
R6V_BARS \
const u32 B_IF=bar+8*(2*WST+2*XST),B_IE=B_IF+8*IR; \
int tid=threadIdx.x,lane=tid&31,warp=SHFL(tid>>5,0);
#define R6V_INIT \
if(tid==0){ \
FOR(i,WST){mbar_init(B_WF+8*i,1);mbar_init(B_WE+8*i,NCW);} \
FOR(i,XST){mbar_init(B_XF+8*i,NGT);mbar_init(B_XE+8*i,NCW);} \
FOR(i,IR){mbar_init(B_IF+8*i,1);mbar_init(B_IE+8*i,3+NCW);} \
mbar_init_fence(); \
} \
if(tid<32)cnt[tid]=0; \
for(int i=tid;i<NWARP*32;i+=THREADS)cntw[i]=0;
__device__ __noinline__ u32 produce_item(const u8*src,u64 polw,int rl,int uoff,u32 sbase,u32 bar,u32 ring,int st){u32 B_WF=bar,B_WE=bar+8*WST;
int ws=(int)(ring&0xff);u32 wph=ring>>8;int U=8>>rl,KPS=4<<rl,NST=KBN/KPS;for(;;){if(rl==0&&ws==0){NO_UNROLL for(;st+WST<=NST;st+=WST){UFOR(s,WST){
mbar_wait_c(B_WE+8*s,wph^1);if(elect1()){mbar_expect_tx(B_WF+8*s,WBYTES);bulk_hint(sbase+OFF_W+s*WBYTES,src+(size_t)(st+s)*WBYTES,WBYTES,B_WF+8*s,polw);}
__syncwarp();}wph^=1;}}if(st>=NST)break;mbar_wait_c(B_WE+8*ws,wph^1);if(elect1()){mbar_expect_tx(B_WF+8*ws,WBYTES);
if(rl==0)bulk_hint(sbase+OFF_W+ws*WBYTES,src+(size_t)st*WBYTES,WBYTES,B_WF+8*ws,polw);else FOR(j,KPS)
bulk_hint(sbase+OFF_W+ws*WBYTES+j*U*UNIT,src+(size_t)(st*KPS+j)*CHUNK+uoff*UNIT,U*UNIT,B_WF+8*ws,polw);}__syncwarp();ring_next<WST>(ws,wph);++st;}
return(u32)ws|(wph<<8);}
#define R6V_PRODUCE(ST0) \
__syncwarp(); \
if(ph){ \
R6V_WSRC \
const u64 polw=nte>1?pol_normal:pol; \
u32 st2=produce_item(src,polw,rl,uoff,sbase,bar,(u32)ws|(wph<<8),ST0); \
ws=(int)(st2&0xff);wph=st2>>8; \
} \
__syncwarp(); \
if(!ph)break;
template<bool RS=false>
__global__ void __launch_bounds__(THREADS,1)moe_main(const Params p){
constexpr int HM=RS?-1:r6v::HM;R6V_SMEM if constexpr(!RS)pdl_launch();R6V_INIT
if constexpr(!RS)for(int i=tid;i<XST*XSLOT/16;i+=THREADS)ASM("st.shared.v4.u32 [%0],{%1,%1,%1,%1};"::"r"(sbase+OFF_X+16u*(u32)i),"r"(0):"memory");pdl_wait();
int T=p.T,NF=T*8;float g13=0.f,g2=0.f;if constexpr(!RS){u32 epo=tid==0?(u32)ld_cg_s32(PTR(const int,p.ctrl)+CEPO):0u;
constexpr int PER=(MAXR+THREADS-1)/THREADS;
R6V_LOAD_IDS(if(tid<256)pxm[tid]=p.plan[tid];if(tid<32){int s=p.plan[256+tid];psl[tid]=(u8)s;g13=p.gs13[s];g2=p.gs2[s];}__syncthreads();)
if(tid==0){red_add_u32(p.ctrl+CEPO,blockIdx.x==0?(1u<<20)-(gridDim.x-1u):1u);PTR(int,sm+OFF_CMB)[65]=((epo>>20)&1u)?CSET:0;}__syncthreads();
if(blockIdx.x==0&&warp==NWARP-1&&lane<CSET/4)PTR(uint4,p.ctrl+CBASE+(CSET-PTR(const int,sm+OFF_CMB)[65]))[lane]=make_uint4(0,0,0,0);
}else{if(tid<32){int s=p.plan[256+tid];psl[tid]=(u8)s;g13=p.gs13[s];g2=p.gs2[s];}if(tid==0)PTR(int,sm+OFF_CMB)[65]=0;__syncthreads();}
int*pst=PTR(int,sm+OFF_PST);if(warp==0){int c,offe,nt,tc,er,ntr,i1,s1=0,s2=0,r1=0,r2=0,i2=0;
if constexpr(RS){c=p.cnt[lane];offe=p.offe[lane];}else{c=cnt[lane];int x=c;R6V_ISCAN(x,"unroll")offe=x-c;}R6V_RANK(c)order[rank]=lane;bool hot=c>HM;
nt=hot?(c+NWW-1)/NWW:(c+NMAX-1)/NMAX;tc=nt<=1?c:(c+nt-1)/nt;{int*cm=PTR(int,sm+OFF_CMB);cm[lane]=128*nt;cm[32+lane]=0;}__syncwarp();er=order[lane];
int tcr2=SHFL(tc,er);bool hotr=SHFL(c,er)>HM;{int Ea=__popc(BALLOT(c>0));if(tcr2>0&&!hotr)r2=lane>=Ea-2&&tcr2<=8?2:(lane>=Ea-4?1:0);
int u=Ea-__popc(BALLOT(r2>0));er=SHFL(er,lane<u?(lane&1?u-1-(lane>>1):lane>>1):lane);ntr=SHFL(nt,er);i1=32*ntr;{int f=i1;R6V_ISCAN(f,"unroll")
const int G=(int)gridDim.x,tot=SHFL(f,31),tail=tot%G,ce1=SHFL(c,er);r1=tot>G&&4*tail<=G&&f>tot-tail&&ce1<=HM;i1<<=r1;}i2=(16*ntr)<<r2;R6V_SCAN("unroll")}{
int*q=pst+lane;q[0]=c;q[32]=offe;q[64]=nt;q[96]=tc;q[128]=er;q[160]=ntr;q[192]=r1;q[224]=i1;q[256]=s1;q[288]=s2;q[320]=r2;q[352]=i2;}{
int tot1=SHFL(s1,31),tot2=SHFL(s2,31),cur=(int)blockIdx.x;R6V_ITEM(false,rl=SHFL(r1,r);)if(lane==0){int*rec=items;R6V_REC(ce>HM,true)mbar_arrive(B_IF);}
int pre=0;if(ph){int U=8>>rl,KPS=4<<rl,NST=KBN/KPS;pre=min(WST,NST);if(lane==0){R6V_WSRC const u64 polw=nte>1?pol_evict_normal():pol_first();FOR(st,pre){
mbar_expect_tx(B_WF+8*st,WBYTES);if(rl==0)bulk_hint(sbase+OFF_W+st*WBYTES,src+(size_t)st*WBYTES,WBYTES,B_WF+8*st,polw);else{FOR(j,KPS)
bulk_hint(sbase+OFF_W+st*WBYTES+j*U*UNIT,src+(size_t)(st*KPS+j)*CHUNK+uoff*UNIT,U*UNIT,B_WF+8*st,polw);}}}}pst[416+lane]=pre;}__syncwarp();
}else if constexpr(!RS){R6V_SLOTS("unroll")}if(warp<4){setmaxnreg_dec<REGP>();if(warp==0){const int*q=pst+lane;
int c=q[0],offe=q[32],nt=q[64],tc=q[96],er=q[128],ntr=q[160];int r1=q[192],i1=q[224],s1=q[256],s2=q[288],r2=q[320],i2=q[352];
int tot1=SHFL(s1,31),tot2=SHFL(s2,31);u64 pol=pol_first(),pol_normal=pol_evict_normal();int pre0=q[416];int ws=pre0==WST?0:pre0;u32 wph=pre0==WST?1u:0u;
gsm[lane]=g13;gsm[32+lane]=g2;__syncwarp();for(int it=0;;++it){R6V_CLAIM(MBG_CTL)R6V_ITEM(false,rl=SHFL(r1,r);)if(lane==0){int*rec=items+sl*IRW;if(it){
mbar_wait_h(B_IE+8*sl,((it/IR)&1)^1);R6V_REC(ce>HM,true)mbar_arrive(B_IF+8*sl);}}R6V_PRODUCE(it==0?pre0:0)}}else if(warp==CWARP){
if(!RS&&blockIdx.x==0&&lane==0){__threadfence();atomicAdd(MBG_CTL+CSLOT,1u);}for(int it=0;;++it){R6V_NEXT(mbar_wait_c)
const int ph=rec[0],e=rec[1],units=(rec[7]>>8)&255;__syncwarp();if(lane==0)mbar_arrive(B_IE+8*sl);if(!ph)break;while(!mbar_try_h(B_IE+8*sl,(it/IR)&1)){}
if((!RS||ph==1)&&lane==0){__threadfence();atomicAdd(MBG_CTL+(ph==1?2:CW2)+e,(u32)units);}}named_bar(5,NCW*32+32);}else{R6V_GATHER_LOOP(mbar_wait_c,MBG_CTL,
case 0:R6V_GATHER(8);case 1:case 3:R6V_GATHER(16);case 2:case 4:R6V_GATHER(24);case 5:R6V_GATHER(32);case 6:R6V_GATHER(40);case 7:R6V_GATHER(48);
case 8:R6V_GATHER(56);case 9:R6V_GATHER(64);case 10:R6V_GATHER(80);case 11:R6V_GATHER(96);case 12:R6V_GATHER(112);default:R6V_GATHER(128);)}return;}
setmaxnreg_inc<REGC>();int cwi=warp-4;Ring rg{};for(int it=0;;++it){R6V_NEXT(mbar_wait_c)if(!rec[0])break;u32 sbi;ASM("mov.u32 %0,%1;":"=r"(sbi):"r"(sbase));
switch(rec[5]){case 0:if constexpr(!RS){R6V_RUN(run_item<8>);}break;case 1:if constexpr(!RS){R6V_RUN(run_item<16>);}break;
case 2:if constexpr(!RS){R6V_RUN(run_item<24>);}break;default:switch(rec[5]){case 3:R6V_RUN(run_wgw<16,4>);case 4:R6V_RUN(run_wgw<24,4>);
case 5:R6V_RUN(run_wgw<32,4>);case 6:R6V_RUN(run_wgw<40,2>);case 7:R6V_RUN(run_wgw<48,2>);case 8:R6V_RUN(run_wgw<56,2>);case 9:R6V_RUN(run_wgw<64,4>);
case 10:R6V_RUN(run_wgw<80,2>);case 11:R6V_RUN(run_wgw<96,2>);case 12:R6V_RUN(run_wgw<112,1>);default:R6V_RUN(run_wgw<128,1>);}break;}__syncwarp();
if(lane==0)mbar_arrive(B_IE+8*sl);}{if constexpr(!RS){int*cm=PTR(int,sm+OFF_CMB);int*need2=cm;int*done=cm+32;int*tcl=cm+64;float*red=PTR(float,cm+68);
float*twv=PTR(float,cm+196);int*slv=cm+204;int ctid=tid-128,cw=ctid>>5,c0=ctid*8;float pw[8];{
float4 a=*PTR(const float4,p.postw+c0),b=*PTR(const float4,p.postw+c0+4);pw[0]=a.x;pw[1]=a.y;pw[2]=a.z;pw[3]=a.w;pw[4]=b.x;pw[5]=b.y;pw[6]=b.z;pw[7]=b.w;}
if(ctid==0){while(ld_acquire(MBG_CTL+CSLOT)==0u)__nanosleep(64);*tcl=(int)atomicAdd(MBG_CTL+CTOK,1u);}named_bar(6,NCW*32);int t=*tcl;while(t<T){
named_bar(6,NCW*32);u32 nxt=0u;if(ctid<8){float w=ld_cg_f32(p.tw+t*8+ctid);slv[ctid]=ld_cg_s32(p.slot_of+t*8+ctid);int e=R6V_CODE(ld_cg_s32(p.ids+t*8+ctid));
if(e<32&&!done[e]){const u32*cw2=MBG_CTL+CW2+e;while(ld_acquire(cw2)<(u32)need2[e])__nanosleep(128);done[e]=1;}twv[ctid]=w;}named_bar(6,NCW*32);
if(ctid==0)nxt=atomicAdd(MBG_CTL+CTOK,1u);uint4 u[8];UFOR(k,8){int sk=slv[k];u[k]=sk>=0?ld_cg_u4(p.y+(size_t)sk*4096+c0):make_uint4(0,0,0,0);}float ss[8];
UFOR(k,8){const u32 uu[4]={u[k].x,u[k].y,u[k].z,u[k].w};float a=0.f;UFOR(i,4){float v0=bf_lo(uu[i])*pw[2*i],v1=bf_hi(uu[i])*pw[2*i+1];a+=v0*v0+v1*v1;}ss[k]=a;}
UNROLL for(int dd=16;dd;dd>>=1)UFOR(k,8)ss[k]+=SHFL_XOR(ss[k],dd);if(lane<8){float v=ss[0];UNROLL for(int k=1;k<8;++k)v=lane==k?ss[k]:v;
if(ctid==0)*tcl=(int)nxt;red[cw*8+lane]=v;}named_bar(6,NCW*32);if(ctid<8){float tot=0.f;UFOR(i,NCW)tot+=red[i*8+ctid];
red[ctid]=slv[ctid]>=0?rsqrtf(tot*(1.f/4096.f)+1e-8f)*twv[ctid]:0.f;}named_bar(6,NCW*32);float acc[8]={};UFOR(k,8){float r=red[k];
const u32 uu[4]={u[k].x,u[k].y,u[k].z,u[k].w};UFOR(i,4){acc[2*i]+=bf_lo(uu[i])*pw[2*i]*r;acc[2*i+1]+=bf_hi(uu[i])*pw[2*i+1]*r;}}u32 o[4];
UFOR(i,4)o[i]=pack_bf2(acc[2*i],acc[2*i+1]);*PTR(uint4,p.out+(size_t)t*4096+c0)=make_uint4(o[0],o[1],o[2],o[3]);named_bar(6,NCW*32);t=*tcl;}}}
named_bar(5,NCW*32+32);}
__global__ void __launch_bounds__(THREADS,1)moe_main_r3(const Params p){
constexpr bool RS=false;R6V_SMEM R6V_INIT if(!p.early){pdl_wait();pdl_launch();}int T=p.T,NF=T*8;{
constexpr int PER=1;R6V_LOAD_IDS(if(tid<256)pxm[tid]=p.plan[tid];if(tid<32){int s=p.plan[256+tid];psl[tid]=(u8)s;gsm[tid]=p.gs13[s];gsm[32+tid]=p.gs2[s];}
__syncthreads();)}__syncthreads();if(warp<4)setmaxnreg_dec<REGP>();if(warp==0){int c=cnt[lane];int x=c;R6V_ISCAN(x,"unroll 1")const int offe=x-c;R6V_RANK(c)
order[rank]=lane;int nt=(c+NMAX-1)/NMAX,tc=nt<=1?c:(int)((u32)(c+nt-1)/(u32)nt);__syncwarp();int er=order[lane],ntr=SHFL(nt,er);int tcr2=SHFL(tc,er);
int i1=32*ntr;int s1,s2,r1=0,r2=0,i2;{if(tcr2>0)r2=1;int E=__popc(BALLOT(c>0));int f=i1;R6V_ISCAN(f,"unroll 1")const bool late=ntr>0&&f>(int)gridDim.x;
int am=(E>=4&&E<=11)?(int)((p.atab>>(4*((p.T<=8?0:8)+E-4)))&15ull):0;if((am&1)&&late)r1=1;int pw=(am>>1)&3;if(tcr2>0&&pw){int fin=tcr2<=8?2:1;
if(pw==1){if(!late)r2=0;}else if(pw==2){if(late)r2=fin;}else r2=late?fin:0;}i1<<=r1;i2=(16*ntr)<<r2;R6V_SCAN("unroll 1")}int tot1=SHFL(s1,31),tot2=SHFL(s2,31);
u64 pol=pol_first(),pol_normal=pol_evict_normal();int ws=0;u32 wph=0;for(int it=0;;++it){if(it==1){pdl_wait();pdl_launch();}R6V_CLAIM(p.ctrl)
R6V_ITEM(true,rl=SHFL(r1,r);)if(lane==0){mbar_wait_c(B_IE+8*sl,((it/IR)&1)^1);int*rec=items+sl*IRW;R6V_REC(false,false)mbar_arrive(B_IF+8*sl);}R6V_PRODUCE(0)}
return;}pdl_wait();pdl_launch();R6V_SLOTS("unroll 1")if(warp==CWARP){for(int it=0;;++it){R6V_NEXT(mbar_wait_c)const int ph=rec[0],e=rec[1],rl=rec[7]&15;
__syncwarp();if(lane==0)mbar_arrive(B_IE+8*sl);if(!ph)break;if(ph==1){while(!mbar_try_h(B_IE+8*sl,(it/IR)&1)){}
if(lane==0){__threadfence();atomicAdd(p.ctrl+2+e,(u32)(8>>rl));}}}named_bar(5,NCW*32+32);return;}if(warp<4){
R6V_GATHER_LOOP(mbar_wait_c,p.ctrl,case 0:R6V_GATHER(8,true);default:R6V_GATHER(16,true);)return;}setmaxnreg_inc<REGC>();int cwi=warp-4;u32 sbi=sbase;Ring rg{};
for(int it=0;;++it){R6V_NEXT(mbar_wait_c)if(!rec[0])break;switch(rec[5]){case 0:R6V_RUN(run_item<8>);default:R6V_RUN(run_item<16>);}
if(rec[0]==1)bar_arrive(4,NCW*32+32);__syncwarp();if(lane==0)mbar_arrive(B_IE+8*sl);}named_bar(5,NCW*32+32);}
__global__ void __launch_bounds__(256)moe_combine(const bf16*y,const int*ids,int T,const float*tw,
const float*__restrict__ postw,bf16*out,u32*ctrl,const u8*plan){__shared__ float red[8][8];__shared__ u8 pxm[256];pdl_launch();
int t=blockIdx.x,tid=threadIdx.x,c0=tid*16,wp=tid>>5,ln=tid&31;float pw[16];{const float4*pp=PTR(const float4,postw+c0);
UFOR(i,4){float4 v=pp[i];pw[4*i]=v.x;pw[4*i+1]=v.y;pw[4*i+2]=v.z;pw[4*i+3]=v.w;}}int sl[8];float w[8];{int NF=T*8;pxm[tid]=plan[tid];__syncthreads();
auto code=[&](int g){return(u32)g<256u?(int)pxm[g]:255;};int key[8];UFOR(k,8){int e=code(ld_cg_s32(ids+t*8+k));w[k]=ld_cg_f32(tw+t*8+k);
key[k]=e<32?(e<<12)|(t*8+k):-1;}u32 c[8]={};NO_UNROLL for(int f=tid;f<NF;f+=256){int e=code(ld_cg_s32(ids+f)),kf=e<32?(e<<12)|f:0x7fffffff;
UFOR(k,8)c[k]+=kf<key[k]?1u:0u;}UFOR(k,8)c[k]=__reduce_add_sync(FULL,c[k]);if(ln==0){UFOR(k,8)red[wp][k]=__uint_as_float(c[k]);}__syncthreads();UFOR(k,8){
u32 n=0u;UFOR(i,8)n+=__float_as_uint(red[i][k]);sl[k]=key[k]>=0?(int)n:-1;}__syncthreads();}{u32 pin=0xffffffffu;UFOR(i,16)pin&=__float_as_uint(pw[i]);
if(pin==0xffffffffu)__trap();}int nloc=0;const bf16*sp[8];float sw[8];UFOR(j,8){sp[j]=y+c0;sw[j]=0.f;}UFOR(k,8){if(sl[k]>=0){
const bf16*pk=y+(size_t)sl[k]*4096+c0;UFOR(j,8)if(j==nloc){sp[j]=pk;sw[j]=w[k];}++nloc;}}pdl_wait();uint4 u[8][2];UFOR(j,8){
if(j<nloc){u[j][0]=ld_cg_u4(sp[j]);u[j][1]=ld_cg_u4(sp[j]+8);}else u[j][0]=u[j][1]=make_uint4(0,0,0,0);}if(ctrl!=nullptr&&blockIdx.x==0&&tid<34)ctrl[tid]=0u;
float v[8][16];float ss[8]={};UFOR(g,4){if(2*g<nloc){
#define R6V_U8(j) {u[j][0].x,u[j][0].y,u[j][0].z,u[j][0].w,u[j][1].x,u[j][1].y,u[j][1].z,u[j][1].w}
const u32 ua[8]=R6V_U8(2*g),ub[8]=R6V_U8(2*g+1);float a0=0.f,a1=0.f;float*va=v[2*g],*vb=v[2*g+1];UFOR(i,8){va[2*i]=bf_lo(ua[i])*pw[2*i];
va[2*i+1]=bf_hi(ua[i])*pw[2*i+1];vb[2*i]=bf_lo(ub[i])*pw[2*i];vb[2*i+1]=bf_hi(ub[i])*pw[2*i+1];a0+=va[2*i]*va[2*i]+va[2*i+1]*va[2*i+1];
a1+=vb[2*i]*vb[2*i]+vb[2*i+1]*vb[2*i+1];}UNROLL for(int d=16;d;d>>=1){a0+=SHFL_XOR(a0,d);a1+=SHFL_XOR(a1,d);}ss[2*g]=a0;ss[2*g+1]=a1;}}if(ln<8){float vv=ss[0];
UNROLL for(int j=1;j<8;++j)vv=ln==j?ss[j]:vv;red[wp][ln]=vv;}__syncthreads();float r[8]={};UFOR(g,4){if(2*g<nloc){float t0=0.f,t1=0.f;
UFOR(i,8){t0+=red[i][2*g];t1+=red[i][2*g+1];}r[2*g]=rsqrtf(t0*(1.f/4096.f)+1e-8f)*sw[2*g];r[2*g+1]=2*g+1<nloc?rsqrtf(t1*(1.f/4096.f)+1e-8f)*sw[2*g+1]:0.f;}}
float acc[16]={};UFOR(g,4){if(2*g<nloc){UFOR(i,16){acc[i]+=v[2*g][i]*r[2*g];acc[i]+=v[2*g+1][i]*r[2*g+1];}}}u32 o[8];
UFOR(i,8)o[i]=pack_bf2(acc[2*i],acc[2*i+1]);uint4*dst=PTR(uint4,out+(size_t)t*4096+c0);dst[0]=make_uint4(o[0],o[1],o[2],o[3]);
dst[1]=make_uint4(o[4],o[5],o[6],o[7]);}
DEV int plan_cost(int c){
constexpr int X[]={1,8,16,32,64,96,128},Y[]={5850,6400,7100,8200,11500,16300,21700};int nt=(c+127)>>7;float w=0.f;
UFOR(i,6)if(c>=nt*X[i])w=nt*Y[i]+(float)(Y[i+1]-Y[i])/(X[i+1]-X[i])*(c-nt*X[i]);return __float2int_rn(w);}
__global__ void __launch_bounds__(256)plan_k(const int*ids,int nf,const int*rep,int S,int me,u8*plan,int64_t*acc){__shared__ int h[256],lf[8],nq[8],key[8];
__shared__ int2 lst[32],srt[32];__shared__ u32 own[8],taken[8],win;__shared__ u8 who[256];int tid=threadIdx.x,lane=tid&31,wp=tid>>5,g=tid>>3;int r=rep[tid];
h[tid]=0;if(nf>128)pdl_launch();pdl_wait();__syncthreads();for(int i=4*tid;i<nf;i+=1024){int4 v=*PTR(const int4,ids+i);const int u[4]={v.x,v.y,v.z,v.w};
UFOR(q,4)if((u32)u[q]<256u)atomicAdd(&h[u[q]],1);}__syncthreads();int c=h[tid],w=plan_cost(c);if(acc)acc[tid]+=c;bool q=c&&r>=0;u32 bq=BALLOT(q);
int base=__reduce_add_sync(FULL,c&&r<0?w:0),nt=__popc(BALLOT(c>0));if(lane==0){lf[wp]=base<<6|(32-nt);nq[wp]=__popc(bq);}who[tid]=(u8)wp;__syncthreads();
int k=0,j=__popc(bq&((1u<<lane)-1u));UFOR(i,8){j+=i<wp?nq[i]:0;k+=nq[i];}k=min(k,32);if(q&&j<32)lst[j]=make_int2(tid|r/S<<8|c<<11,w);__syncthreads();if(wp==0){
int2 e=lane<k?lst[lane]:make_int2(0,0);int n=e.x>>11;R6V_RANK(n)srt[rank]=e;}__syncthreads();u32 m=0;if(k){
int s=g/k%8/2+1,a=s<k&&(s==1||(s==3?k%3:k&1))?g/k&1?k-s:s:1;int L=lf[tid&7];_Pragma("unroll 2")for(int t=0,x=g%k;t<k;++t,x-=x>=k?k:0){int2 e=srt[x];
int o=(e.x&255)>>5,hr=e.x>>8&7,Fo=SHFL(L,o,8),Fh=SHFL(L,hr,8);bool th=(Fh>>6)<(Fo>>6)&&(Fh&63);if((tid&7)==(th?hr:o))L+=(e.y<<6)-th;m|=(u32)th<<x;x+=a;}L>>=6;
UNROLL for(int d=1;d<8;d*=2)L=max(L,SHFL_XOR(L,d));L=__reduce_min_sync(FULL,L<<5|g);if(lane==0)key[wp]=L;}__syncthreads();if(k){int b=key[0];
UNROLL for(int i=1;i<8;++i)b=min(b,key[i]);if(b==(b&~31|g)&&!(tid&7))win=m;}__syncthreads();if(tid<k&&win>>tid&1u)who[srt[tid].x&255]=(u8)(srt[tid].x>>8&7);
__syncthreads();bool mine=c&&who[tid]==me;u32 bo=BALLOT(mine&&wp==me),bt2=BALLOT(mine&&wp!=me);if(lane==0){own[wp]=bo;taken[wp]=bt2;}__syncthreads();
u32 freec=~own[me];int nrep=0;UFOR(i,8)nrep+=__popc(taken[i]);if(tid<32&&!(((freec>>tid)&1u)&&__popc(freec&((1u<<tid)-1u))<nrep))plan[256+tid]=(u8)tid;
int code=255;if(mine&&wp==me)code=lane;if(mine&&wp!=me){int n=__popc(taken[wp]&((1u<<lane)-1u));FOR(i,wp)n+=__popc(taken[i]);u32 f=freec;FOR(i,n)f&=f-1;
code=__ffs(f)-1;plan[256+code]=(u8)(r%S);}plan[tid]=(u8)code;if(nf<=128){__threadfence();__syncthreads();pdl_launch();}}
constexpr int SP_CTAS=32;
template<class F>DEV void sp_for(const int*ids,const u8*pxm,int T,u32 S,int tid,int cb,int nb,F fn){
u32 W=S?max(1u,(u32)T/S):1u,ws=(W&(W-1u))==0u?(u32)__ffs(W)-1u:32u;int tpc=(T+nb-1)/nb,t0=min(T,cb*tpc),t1=min(T,t0+tpc);
for(int v=t0+tid;v<t1;v+=256){u32 o=ws<32u?(u32)v&(W-1u):(u32)v%W,rl=ws<32u?(u32)v>>ws:(u32)v/W;
int tk=S?(int)(o*S+rl):v;int4 v0=*PTR(const int4,ids+8*tk),v1=*PTR(const int4,ids+8*tk+4);
const int a[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};UFOR(q,8){int e=R6V_CODE(a[q]);if(e<32)fn(e,tk,o,rl,q);}}}
__global__ void __launch_bounds__(256)sp_count_k(const int*ids,const u8*plan,int T,u32 S,int*part){
__shared__ u8 pxm[256];__shared__ int sc[32];int tid=threadIdx.x,cb=blockIdx.x,nb=gridDim.x;pdl_wait();pxm[tid]=plan[tid];if(tid<32)sc[tid]=0;__syncthreads();
sp_for(ids,pxm,T,S,tid,cb,nb,[&](int e,int,u32,u32,int){atomicAdd(&sc[e],1);});
__syncthreads();if(tid<32)part[cb*32+tid]=sc[tid];__syncthreads();if(tid==0)pdl_launch();}
__global__ void __launch_bounds__(256)sp_scatter_k(const int*ids,const u8*plan,int T,u32 S,const int*part,int*co,int*oo,int*toks,int*rk,u32*ctrl){
__shared__ u8 pxm[256];__shared__ int cur[32];int tid=threadIdx.x,lane=tid&31,cb=blockIdx.x,nb=gridDim.x;
pdl_wait();pxm[tid]=plan[tid];if(tid<32){int tot=0,pre=0;for(int b=0;b<nb;++b){int v=part[b*32+tid];tot+=v;if(b<cb)pre+=v;}
int x=tot;R6V_ISCAN(x,"unroll")cur[tid]=pre+x-tot;if(cb==0){co[tid]=tot;oo[tid]=x-tot;}}if(cb==0)ctrl[tid]=0u;__syncthreads();
sp_for(ids,pxm,T,S,tid,cb,nb,[&](int e,int tk,u32 o,u32 rl,int q){int p=atomicAdd(&cur[e],1);toks[p]=tk;rk[p]=(S?(int)((o<<16)|(rl<<3)):0)|q;});
__syncthreads();if(tid==0)pdl_launch();}}
using namespace r6v;
constexpr unsigned char kTailSplit[2][8]={{0,3,5,5,0,2,0,0},{0,5,5,5,0,4,0,0}};
constexpr u64 pack_tail_split(){u64 v=0;FOR(i,16)v|=(u64)kTailSplit[i/8][i%8]<<(4*i);return v;}
static bool g_attr=false;
void r6_verify(Tensor w13,Tensor w2,Tensor gs13,Tensor gs2,Tensor xm,Tensor ids,Tensor tw,Tensor postw,Tensor act,Tensor y,Tensor slot_of,
Tensor ctrl,Tensor out,int64_t grid,Tensor plan,int64_t early){
constexpr u64 atab=pack_tail_split();cudaStream_t stream=at::cuda::getCurrentCUDAStream();if(!g_attr){
for(auto k:{moe_main<false>,moe_main<true>,moe_main_r3})cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM_BYTES);g_attr=true;}
int T=(int)xm.size(0);const Params p{w13.data_ptr<u8>(),w2.data_ptr<u8>(),gs13.data_ptr<float>(),gs2.data_ptr<float>(),PTR(const bf16,xm.data_ptr()),
ids.data_ptr<int>(),PTR(bf16,act.data_ptr()),PTR(bf16,y.data_ptr()),slot_of.data_ptr<int>(),
PTR(u32,ctrl.data_ptr<int>()),tw.data_ptr<float>(),postw.data_ptr<float>(),PTR(bf16,out.data_ptr()),T,atab,plan.data_ptr<u8>(),16,(int)early};
TORCH_CHECK(launch_pdl(T > 16?moe_main<false>:moe_main_r3,(u32)grid,THREADS,SMEM_BYTES,stream,p)==cudaSuccess);
if(T>16)return;
TORCH_CHECK(launch_pdl(moe_combine,(u32)T,256,0,stream,p.y,p.ids,T,p.tw,p.postw,p.out,p.ctrl,p.plan)
==cudaSuccess);}
void plan(Tensor ids,Tensor rep,int64_t S,int64_t me,Tensor out){
TORCH_CHECK(launch_pdl(plan_k,1,256,0,at::cuda::getCurrentCUDAStream(),ids.data_ptr<int>(),ids.numel(),rep.data_ptr<int>(),S,me,out.data_ptr<u8>(),(int64_t*)nullptr)==cudaSuccess);}
void plan_sp(Tensor ids,Tensor rep,int64_t S,int64_t me,Tensor out,Tensor acc,Tensor ws,int64_t sr){
int T=(int)ids.size(0);if(!T)return;auto st=at::cuda::getCurrentCUDAStream();
int*b=ws.data_ptr<int>(),*cnt=b+1024,*offe=cnt+32,*toks=offe+288,*rk=toks+T*8;int nb=std::min(SP_CTAS,std::max(1,(T+127)/128));
TORCH_CHECK(launch_pdl(plan_k,1,256,0,st,ids.data_ptr<int>(),ids.numel(),rep.data_ptr<int>(),S,me,out.data_ptr<u8>(),acc.numel()?acc.data_ptr<int64_t>():nullptr)==cudaSuccess);
TORCH_CHECK(launch_pdl(sp_count_k,nb,256,0,st,ids.data_ptr<int>(),out.data_ptr<u8>(),T,(u32)sr,b)==cudaSuccess);
TORCH_CHECK(launch_pdl(sp_scatter_k,nb,256,0,st,ids.data_ptr<int>(),out.data_ptr<u8>(),T,(u32)sr,b,cnt,offe,toks,rk,PTR(u32,offe+32))==cudaSuccess);}
void run_sp(Tensor w13,Tensor w2,Tensor gs13,Tensor gs2,Tensor xm,Tensor act,Tensor ws,Tensor plan,Tensor peer,int64_t grid){
int T=(int)xm.size(0);if(!T)return;if(!g_attr){for(auto k:{moe_main<false>,moe_main<true>,moe_main_r3})cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM_BYTES);g_attr=true;}
int*cnt=ws.data_ptr<int>()+1024,*offe=cnt+32,*toks=offe+288,*rk=toks+T*8;
const Params p{.w13=w13.data_ptr<u8>(),.w2=w2.data_ptr<u8>(),.gs13=gs13.data_ptr<float>(),.gs2=gs2.data_ptr<float>(),.xm=PTR(const bf16,xm.data_ptr()),.act=PTR(bf16,act.data_ptr()),.ctrl=PTR(u32,offe+32),.T=T,.plan=plan.data_ptr<u8>(),.smul=16,.early=1,.cnt=cnt,.offe=offe,.toks_g=toks,.rk=rk,.peer=PTR(const u64,peer.data_ptr())};
TORCH_CHECK(launch_pdl(moe_main<true>,(u32)grid,THREADS,SMEM_BYTES,at::cuda::getCurrentCUDAStream(),p)==cudaSuccess);}
__global__ void __launch_bounds__(128)pre_norm_k(const bf16*__restrict__ x,const bf16*__restrict__ w,bf16*__restrict__ out,int M,float eps){
__shared__ float red[2][2];pdl_launch();int tid=threadIdx.x,t=tid&63,r=tid>>6,row=blockIdx.x*2+r;uint4 u[8],g[8];UFOR(b,8)g[b]=*PTR(const uint4,w+b*512+t*8);
pdl_wait();UFOR(b,8)u[b]=row<M?*PTR(const uint4,x+(size_t)row*4096+b*512+t*8):make_uint4(0,0,0,0);float s=0.f;UFOR(b,8){
const u32 q[4]={u[b].x,u[b].y,u[b].z,u[b].w};UFOR(i,4){s=__fmaf_rn(bf_lo(q[i]),bf_lo(q[i]),s);s=__fmaf_rn(bf_hi(q[i]),bf_hi(q[i]),s);}}
UNROLL for(int o=1;o<32;o<<=1)s+=__shfl_xor_sync(0xffffffffu,s,o);if((tid&31)==0)red[r][t>>5]=s;__syncthreads();float rs;
asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(rs):"f"(__fmaf_rn(red[r][0]+red[r][1],1.f/4096.f,eps)));if(row>=M)return;UFOR(b,8){
const u32 q[4]={u[b].x,u[b].y,u[b].z,u[b].w},gq[4]={g[b].x,g[b].y,g[b].z,g[b].w};u32 o4[4];
UFOR(i,4)o4[i]=pack_bf2(rs*bf_lo(q[i])*bf_lo(gq[i]),rs*bf_hi(q[i])*bf_hi(gq[i]));*PTR(uint4,out+(size_t)row*4096+b*512+t*8)=make_uint4(o4[0],o4[1],o4[2],o4[3]);
}}
void pre_norm(Tensor x,Tensor w,double eps,Tensor out){
TORCH_CHECK(x.size(1)==4096&&x.is_contiguous()&&out.is_contiguous());
int M=(int)x.size(0);
TORCH_CHECK(launch_pdl(pre_norm_k,(u32)((M + 1)/2),128,0,at::cuda::getCurrentCUDAStream(),PTR(const bf16,x.data_ptr()),
PTR(const bf16,w.data_ptr()),PTR(bf16,out.data_ptr()),M,(float)eps)==cudaSuccess);}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
m.def("pre_norm",&pre_norm);m.def("run",&r6_verify);m.def("plan",&plan);m.def("plan_sp",&plan_sp);m.def("run_sp",&run_sp);}
