import hashlib
import os
import torch
from torch.utils.cpp_extension import load_inline
NWG=3
BN=128
PREP_SPLIT_MIN=1024
LOG2E=1.4426950408889634
def _gen_wgmma():
	regs = lambda n:",".join(f"%{i}" for i in range(n))
	outs = lambda n,v,c:",".join(f'"{c}f"({v}[{i}])' for i in range(n))
	def rs(name,v,n,acc):
		return (f"DEV void {name}(float* {v}, const u32* a, u64 db) {{\n"
			f'  ASM("wgmma.mma_async.sync.aligned.m64n{2*n}k32.f32.e4m3.e4m3 {{{regs(n)}}}, '
			f'{{%{n},%{n + 1},%{n + 2},%{n + 3}}}, %{n + 4}, {acc}, 1, 1;\\n"\n'
			f'    : {outs(n,v,"=+"[acc])} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));\n}}\n')
	return rs("wg_pv","o",32,1)+rs("wg_qk192_0","s",96,0)+rs("wg_qk192_1","s",96,1)+rs("wg_qk128_0","s",64,0)+rs("wg_qk128_1","s",64,1)
_RUN_SIG="""void muse_prefill_attn_run(Tensor qkv, Tensor seq_lens, Tensor page_table,
  Tensor k_cache, Tensor v_cache, Tensor k_scale, Tensor v_scale,
  Tensor inv_freq, Tensor kimg, Tensor vimg,
  Tensor ws, Tensor counters, Tensor out,
  int64_t B, int64_t L, int64_t window, int64_t rope, int64_t NT, int64_t nqb,
  int64_t ns, double scale_log2, int64_t cfg_id,
  int64_t prep_sel, int64_t nh, int64_t ns2, Tensor own, int64_t own_rows, int64_t own_k0, Tensor ql, int64_t lastq)"""
_VA_SIG="""void muse_verify_attn_run(Tensor qkv, Tensor loc, Tensor seq, Tensor kc, Tensor vc, Tensor ks, Tensor vs, Tensor pt,
  Tensor ws, Tensor out, Tensor csc, int64_t nct, double scale_log2, int64_t win, int64_t pdl, int64_t tree, int64_t cp)"""
_CUDA_SRC=r"""#include <ATen/cuda/CUDAContext.h>
#include "r6_common.cuh"
namespace muse_prefill_attn{
DEV void cpm2_wait_ge(const int*f,int target){int v=ld_acquire(f);while(v<target)v=ld_acquire(f);}
DEV bool mbar_test(u32 b,u32 ph){u32 ok;
ASM("{ .reg .pred p;mbarrier.test_wait.parity.shared::cta.b64 p,[%1],%2;selp.u32 %0,1,0,p;}":"=r"(ok):"r"(b),"r"(ph):"memory");return ok!=0;}
DEV void mbar_arrive_one(u32 b){ASM("{ .reg .pred P;elect.sync _|P,0xffffffff;@P mbarrier.arrive.shared::cta.b64 _,[%0];}"::"r"(b):"memory");}
__WGMMA__
#define DEV_PTX_F32(name,op) DEV float name(float x){float r;asm(op" %0,%1;":"=f"(r):"f"(x));return r;}
DEV_PTX_F32(ex2,"ex2.approx.ftz.f32")DEV_PTX_F32(rcpa,"rcp.approx.ftz.f32")
DEV float sigm(float x){return rcpa(1.f+ex2(x*-1.4426950408889634f));}
DEV u32 pack_e4m3x4(float a,float b,float c,float d){uint16_t lo,hi;asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;":"=h"(lo):"f"(a),"f"(b));
asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;":"=h"(hi):"f"(c),"f"(d));return(u32)lo|((u32)hi<<16);}
// Keep pad*: main_k's ptxas register allocation depends on field offsets.
struct PrepP{const int*ql;const void*pad0;const int*seq_lens;const int*page_table;u8*kc;u8*vc;const void*pad1[3];u8*kimg;u8*vimg;const void*pad2;
int*counters;int ncounters;int pad3,L,pt_stride,ps,ps_shift,window,pad4,NT,pad5[2];int sel,nsub2;int wait_end;};
DEV int perm_key(int c){int hi=c>>4,tt=(c>>2)&3,i=c&3;return 16*hi+8*(i>>1)+2*tt+(i&1);}
constexpr int PKT=32;
template<int OLD,bool VL=false>
__global__ void __launch_bounds__(256,OLD?8:1)prep_t(const PrepP p){__shared__ __align__(16)u8 Ks[PKT][128];__shared__ __align__(16)u8 Vs[PKT][128];
pdl_launch();int tid=threadIdx.x;if(blockIdx.x==0&&p.sel!=1){for(int i=tid;i<p.ncounters;i+=256)p.counters[i]=0;}
constexpr int SUB=128/PKT;int nsub=(p.sel==2)?p.nsub2:p.NT*SUB,b=blockIdx.x/nsub,seq=p.seq_lens[b];
int kstart=p.window?max(0,seq-p.window+1):0,S=seq+(VL?p.ql[b]:p.L)-kstart;int sbound=(seq-kstart)/PKT,sg=seq+(VL?p.ql[b]:p.L);
int sti=(p.sel==2)?sbound+blockIdx.x%nsub:blockIdx.x%nsub;if(p.sel==1&&sti>=sbound)return;if(sti>=p.NT*SUB)return;int tt=sti/SUB,q4=sti%SUB;if(tt*128>=S)return;
int rel0=sti*PKT,pos0=kstart+rel0;{int slot[2],kk[2],c[2],isv[2];UFOR(it,2){int q=tid+256*it;kk[it]=q>>4;c[it]=q&7;isv[it]=(q>>3)&1;
int pos=pos0+kk[it],pc=min(pos,sg-1);slot[it]=(pos<sg)?__ldg(p.page_table+(size_t)b*p.pt_stride+(pc>>p.ps_shift)):0;}uint4 val[2];UFOR(it,2){
int pos=pos0+kk[it];val[it]={};if(pos<sg)val[it]=__ldg(PTR(const uint4,(isv[it]?p.vc:p.kc)+c[it]*16+(((size_t)slot[it]<<p.ps_shift)+(pos&(p.ps-1)))*128));}
UFOR(it,2)*PTR(uint4,isv[it]?&Vs[kk[it]][c[it]*16]:&Ks[kk[it]][c[it]*16])=val[it];}__syncthreads();{int h=tid>>7,kk=(tid>>2)&31,c=tid&3,r=q4*PKT+kk;
uint4 val=*PTR(const uint4,&Ks[kk][h*64+c*16]);u8*dst=p.kimg+((size_t)(b*2+h)*p.NT+tt)*16384+r*64+16*(c^((r>>1)&3));*PTR(uint4,dst)=val;}{
int h=tid>>7,d=tid&63,hf=(tid>>6)&1,cq=2*q4+hf;u32 w[4];UFOR(e4,4){u32 x=0;UFOR(e,4){int kk=perm_key(hf*16+e4*4+e);x|=(u32)Vs[kk][h*64+d]<<(8*e);}w[e4]=x;}
u8*dst=p.vimg+((size_t)(b*2+h)*p.NT+tt)*16384+d*128+16*(cq^(d&7));*PTR(uint4,dst)=make_uint4(w[0],w[1],w[2],w[3]);}if(!OLD&&p.wait_end)pdl_wait();}
struct MainP{const u8*kimg;const u8*vimg;const int*ql;const int*seq_lens;const bf16*qkv;const float*k_scale;const float*v_scale;bf16*out;float*ws;int*counters;
const float*inv_freq;int B,L,window,NT,pad1,nqb,ns,rope;int nh,ns2,lastq;int qkv_early,nitems;float scale_log2;bf16*own[8];u32 own_rinv;int own_rows,own_k0;};
constexpr int BN=128,WSROW=68;
constexpr int STAGES_=4,NWG=3,QB=NWG*8;
struct SM{
static constexpr int VST=16384,KST=16384;
static constexpr int V_OFF=0,K_OFF=8192,Q_OFF=STAGES_*16384,CS_OFF=Q_OFF,
BAR_OFF=CS_OFF+NWG*2048,FLAG_OFF=BAR_OFF+80,RQ_OFF=BAR_OFF+128,G_OFF=RQ_OFF+QB*1024,BYTES=G_OFF+NWG*9216+1024;};
struct Unit{int b,h,qb,split,u,seq,kstart,begin,n,nsu,wsb,L,r0;};
DEV bf16*out_row(const MainP&p,const int tok){if(!p.own_rows)return p.out+(size_t)tok*1024;u32 o=(u32)(((unsigned long long)(u32)tok*p.own_rinv)>>32);
return p.own[o]+(size_t)(tok-(int)o*p.own_rows)*8192+p.own_k0;}
template<bool VL,bool LAST>
DEV Unit unit_of(const MainP&p,int item){Unit U;int up;if(item<p.nh*p.ns){up=item/p.ns;U.split=item%p.ns;U.nsu=p.ns;U.wsb=up*p.ns;}else{int r=item-p.nh*p.ns;
up=p.nh+r/p.ns2;U.split=r%p.ns2;U.nsu=p.ns2;U.wsb=(p.ns>1?p.nh*p.ns:0)+(up-p.nh)*p.ns2;}int bh=up%(p.B*2),qp=p.nqb-1-up/(p.B*2);U.qb=qp;U.u=up;
U.b=bh>>1;U.h=bh&1;if constexpr(VL&&LAST){U.b=up>>1;U.h=up&1;U.L=p.ql[U.b];U.qb=(U.L-1)/QB;U.r0=0;FOR(i,U.b)U.r0+=p.ql[i];}else if constexpr(VL){int v=up>>1,n;
U.b=0,U.h=up&1,U.r0=0;while(v>=(n=((U.L=p.ql[U.b])+QB-1)/QB))v-=n,U.r0+=U.L,++U.b;U.qb=n-1-v;}U.seq=p.seq_lens[U.b];U.kstart=p.window?max(0,U.seq-p.window+1):0;
int qf=(VL?U.qb:qp)*QB,ql=min(qf+QB-1,(VL?U.L:p.L)-1);int lo=p.window?max(0,U.seq+qf-p.window+1-U.kstart):0,hi=U.seq+ql-U.kstart,t0=lo/BN;
int t1=hi/BN,nt=t1-t0+1,per=(nt+U.nsu-1)/U.nsu;U.begin=t0+U.split*per;U.n=max(0,min(U.begin+per,t1+1)-U.begin);if(p.lastq&&ql<(VL?U.L:p.L)-p.lastq)U.n=0;
return U;}
template<bool PERS>DEV int item_of(const MainP&p,const int j){if constexpr(!PERS)return j==0?(int)blockIdx.x:-1;int i=(int)blockIdx.x+j*(int)gridDim.x;
return i<p.nitems?i:-1;}
template<bool UNM=false>
DEV int fa3_exp(float*s,float*mx,float*ls,const float c,float*corr){float mt[2],ms[2],la[4];UFOR(r,2){float a[16];UFOR(j,16)a[j]=fmaxf(s[4*j+2*r],s[4*j+2*r+1]);
UFOR(j,8)a[j]=fmaxf(a[j],a[j+8]);UFOR(j,4)a[j]=fmaxf(a[j],a[j+4]);a[0]=fmaxf(fmaxf(a[0],a[2]),fmaxf(a[1],a[3]));a[0]=fmaxf(a[0],SHFL_XOR(a[0],1));
a[0]=fmaxf(a[0],SHFL_XOR(a[0],2));mt[r]=fmaxf(mx[r],a[0]);}float mo[2];UFOR(r,2){float mc=UNM?mt[r]:(mt[r]==-INFINITY?0.f:mt[r]);mo[r]=mx[r];mx[r]=mt[r];
ms[r]=UNM?fmaf(mc,c,-8.f):(mc*c-8.f);}UFOR(i,64){float x=fmaf(s[i],c,-ms[(i>>1)&1]);s[i]=ex2(x);la[(i>>1)&3]=i<8&&!(i&1)?s[i]:la[(i>>1)&3]+s[i];}
if constexpr(UNM){int mv0=__any_sync(FULL,mt[0]!=mo[0])?1:0,mv1=__any_sync(FULL,mt[1]!=mo[1])?2:0;if(mv0){corr[0]=ex2((mo[0]-mt[0])*c);ls[0]*=corr[0];}
if(mv1){corr[1]=ex2((mo[1]-mt[1])*c);ls[1]*=corr[1];}ls[0]+=la[0]+la[2];ls[1]+=la[1]+la[3];return mv0|mv1;}else{
bool moved=__any_sync(FULL,mt[0]!=mo[0]||mt[1]!=mo[1]);UFOR(r,2){float mc=mt[r]==-INFINITY?0.f:mt[r];if(moved){corr[r]=ex2((mo[r]-mc)*c);ls[r]*=corr[r];}}
ls[0]+=la[0]+la[2];ls[1]+=la[1]+la[3];return moved?3:0;}}
DEV void fa3_pack(const float*s,u32*pv){UFOR(k,16){int i=16*(k>>2)+8*((k>>1)&1)+2*(k&1);pv[k]=pack_e4m3x4(s[i],s[i+1],s[i+4],s[i+5]);}}
DEV void fa3_mask(float*s,const int k0,const int kqt,const int t4,const int window){UFOR(j,16)UFOR(r,2)UFOR(e,2){int hk=kqt+r,k=k0+8*j+2*t4+e;
if(k>hk||(window&&k<=hk-window))s[4*j+2*r+e]=-INFINITY;}}
template<int W>DEV void fa3_mask2(float*s,const int k0,const int kqt,const int t4,const int window){UFOR(r,2){int d=kqt+r-k0-2*t4,lo=d-window;UFOR(j,16)
UFOR(e,2)if(W?8*j+e<=lo:8*j+e>d)s[4*j+2*r+e]=-INFINITY;}}
DEV void quad_transpose4(u32*a,const int t){UFOR(m,2){int b=1<<m;UFOR(h,2){int q0=b==1?2*h:h,q1=q0+b;bool hi=t&b;u32 v=__shfl_xor_sync(FULL,hi?a[q0]:a[q1],b);
if(hi)a[q0]=v;else a[q1]=v;}}}
#define PFA_RESCALE(c) UFOR(i,32)o[i]*=c[(i>>1)&1];
#define PFA_RESCALE_M(m,c) do{if((m)&1){UFOR(q,8){o[4*q]*=(c)[0];o[4*q+1]*=(c)[0];}}if((m)&2){UFOR(q,8){o[4*q+2]*=(c)[1];o[4*q+3]*=(c)[1];}}}while(0)
#define PFA_ROW_INV \
float ss=0.f; \
UFOR(q,8){ \
float a=o[4*q+2*r]*vsc,c=o[4*q+2*r+1]*vsc; \
ss+=a*a+c*c; \
} \
ss+=SHFL_XOR(ss,1); \
ss+=SHFL_XOR(ss,2); \
float inv=lq[r]>0.f?rsqrtf(ss*(1.0f/64.0f)+1e-5f*lq[r]*lq[r])*vsc:0.f;
#define PFA_GATE \
float s0,s1; \
if constexpr(PERS_){s0=sg[r][2*q];s1=sg[r][2*q+1];} \
else{const bf162 g2=*PTR(const bf162,&gpre[r][q]);s0=sigm(__low2float(g2));s1=sigm(__high2float(g2));} \
const bf162 y2=__floats2bfloat162_rn(o[4*q+2*r]*inv*s0,o[4*q+2*r+1]*inv*s1);
#define PFA_SELF \
float fself=(mu[r]==-INFINITY)?0.f:ex2(mu[r]-M); \
lq[r]*=fself; \
UFOR(q,8){o[4*q+2*r]*=fself;o[4*q+2*r+1]*=fself;}
#define PFA_L (VL_?U.L:p.L)
#define PFA_TOK(qi) (VL_?(size_t)(U.r0+(qi)):(size_t)U.b*p.L+(qi))
template<int PIPE_,bool VL_=false,bool LAST=false>
__global__ void __launch_bounds__((LAST?2:NWG+1)*128,1)main_k(const MainP p){
constexpr int groups=LAST?1:NWG,ROWS=groups*64;
constexpr bool PERS_=PIPE_==2;extern __shared__ u8 smem_raw[];u8*sm=PTR(u8,(reinterpret_cast<uintptr_t>(smem_raw)+1023)&~uintptr_t(1023));
int tid=threadIdx.x,wg=SHFL(tid>>7,0);u32 bar_full=su32(sm+SM::BAR_OFF),bar_empty=bar_full+8*STAGES_,bar_q=bar_full+16*STAGES_;
volatile int*flag=PTR(volatile int,sm+SM::FLAG_OFF);if(tid==0){FOR(s,STAGES_){mbar_init(bar_full+8*s,1);mbar_init(bar_empty+8*s,groups*4);}
mbar_init(bar_q,1);mbar_init(bar_q+8,groups*4);mbar_init_fence();}for(int i=tid;PIPE_==1&&i<SM::Q_OFF/16;i+=(groups+1)*128){PTR(uint4,sm)[i]={};}fence_async();
__syncthreads();pdl_launch();if(wg==0){setmaxnreg_dec<24>();if(tid==0){
u32 sm_s=(su32(smem_raw)+1023u)&~1023u,pbar_full=sm_s+SM::BAR_OFF,pbar_empty=pbar_full+8*STAGES_;pdl_wait();int g=0;for(int jt=0;;++jt){
int item=item_of<PERS_>(p,jt);if(item<0)break;const Unit U=unit_of<VL_,LAST>(p,item);if(PERS_&&jt){if(jt>1)mbar_wait(bar_q+8,jt&1);
int q0=U.qb*QB,nq=min(QB,PFA_L-q0);mbar_expect_tx(bar_q,nq*(p.rope?1280:1024));
FOR(i,nq)bulk_g2s(sm_s+SM::RQ_OFF+i*1024,p.qkv+PFA_TOK(q0+i)*2304+U.h*512,1024,bar_q);
if(p.rope)bulk_g2s(sm_s+SM::CS_OFF,p.inv_freq+(size_t)(U.seq+q0)*64,nq*256,bar_q);}size_t bh=(size_t)(U.b*2+U.h);const u8*kb=p.kimg+bh*p.NT*16384;
const u8*vb=p.vimg+bh*p.NT*16384;int nphan=(PIPE_==1&&U.n>0)?((U.n+STAGES_-1)/STAGES_)*STAGES_+2-U.n:0;const u8*kp=kb+(size_t)U.begin*16384;
const u8*vp=vb+(size_t)U.begin*16384;for(int i=0;i<U.n+nphan;++i,++g){int st=g%STAGES_;if(PIPE_==1){
u32 fb=pbar_full+8*st,ks=sm_s+(u32)(SM::K_OFF+st*SM::KST),vs=sm_s+(u32)(SM::V_OFF+st*SM::VST);ASM(""::"r"(fb),"r"(ks),"r"(vs));
if(g>=STAGES_)mbar_wait(pbar_empty+8*st,((g/STAGES_)-1)&1);if(i>=U.n){mbar_arrive(fb);continue;}mbar_expect_tx(fb,16384);bulk_g2s(vs,vp,16384,fb);
kp+=16384;vp+=16384;continue;}if(g>=STAGES_)mbar_wait(bar_empty+8*st,((g/STAGES_)-1)&1);int t=U.begin+i;mbar_expect_tx(bar_full+8*st,16384);
bulk_g2s(su32(sm+SM::V_OFF+st*SM::VST),vb+(size_t)t*16384,16384,bar_full+8*st);}}}return;}
if constexpr(PIPE_==1&&!LAST)setmaxnreg_inc<152>();else setmaxnreg_inc<160>();if(!p.qkv_early)pdl_wait();
int w=wg-1,wt=tid&127,warp=wt>>5,lane=wt&31,g=lane>>2,t4=lane&3;float csc=p.scale_log2*p.k_scale[0];float vsc=p.v_scale[0];u32 gq=0;for(int jt=0;;++jt){
int item=item_of<PERS_>(p,jt);if(item<0)break;bool tq=PERS_&&jt;if(tq)mbar_wait(bar_q,~jt&1);const Unit U=unit_of<VL_,LAST>(p,item);
const int cw=groups==1?((PFA_L-1)%QB)/8:w,qbase=U.qb*QB+cw*8;
if(!LAST&&p.lastq&&min(U.qb*QB+QB-1,PFA_L-1)<PFA_L-p.lastq){if(jt==0&&p.qkv_early)pdl_wait();if constexpr(PERS_)named_bar(2+cw,128);if(tq)mbar_arrive_one(bar_q+8);continue;}
u32 qa[8];{int q0=U.qb*QB;u32 qv[2][4];UFOR(ii,2){int i=2*warp+ii,qi=qbase+i;uint4 qr0={},qr1={};if(qi<PFA_L){if(tq){
u32 qa_s=su32(sm+SM::RQ_OFF+(qi-q0)*1024+g*128+t4*32);qr0=lds128(qa_s);qr1=lds128(qa_s+16);}else{
const uint4*src=PTR(const uint4,p.qkv+PFA_TOK(qi)*2304+(U.h*8+g)*64+t4*16);qr0=src[0];qr1=src[1];}}float x[16];{
const u32 wv[8]={qr0.x,qr0.y,qr0.z,qr0.w,qr1.x,qr1.y,qr1.z,qr1.w};UFOR(e,8){bf162 t2=*PTR(const bf162,&wv[e]);x[2*e]=__low2float(t2);x[2*e+1]=__high2float(t2);}
}float ss=0.f;UFOR(e,16)ss+=x[e]*x[e];ss+=SHFL_XOR(ss,1);ss+=SHFL_XOR(ss,2);float inv=rsqrtf(ss*(1.0f/64.0f)+1e-5f);UFOR(e,16)x[e]*=inv;if(p.rope){
int qc=min(qbase+i,PFA_L-1);if(tq){u32 ca=su32(sm+SM::CS_OFF+(qc-q0)*256+t4*32);float cv[8],sv[8];
*PTR(uint4,&cv[0])=lds128(ca);*PTR(uint4,&cv[4])=lds128(ca+16);*PTR(uint4,&sv[0])=lds128(ca+128);*PTR(uint4,&sv[4])=lds128(ca+144);
UFOR(jj,8){float e0=x[2*jj],o0=x[2*jj+1];x[2*jj]=e0*cv[jj]-o0*sv[jj];x[2*jj+1]=e0*sv[jj]+o0*cv[jj];}}else{const float*cs=p.inv_freq+(size_t)(U.seq+qc)*64+t4*8;
UFOR(jj,8){float cn=cs[jj],sn=cs[32+jj],e0=x[2*jj],o0=x[2*jj+1];x[2*jj]=e0*cn-o0*sn;x[2*jj+1]=e0*sn+o0*cn;}}}
qv[ii][0]=pack_e4m3x4(x[0],x[1],x[2],x[3]);qv[ii][1]=pack_e4m3x4(x[4],x[5],x[6],x[7]);
qv[ii][2]=pack_e4m3x4(x[8],x[9],x[10],x[11]);qv[ii][3]=pack_e4m3x4(x[12],x[13],x[14],x[15]);quad_transpose4(qv[ii],t4);}
UFOR(k,4){qa[2*k]=qv[0][k];qa[2*k+1]=qv[1][k];}if(tq)mbar_arrive_one(bar_q+8);}if constexpr(PERS_){int row=wt>>1,hf=wt&1,qi=min(qbase+(row>>3),PFA_L-1);
const bf16*src=p.qkv+PFA_TOK(qi)*2304+1280+(U.h*8+(row&7))*64+hf*32;u32 dst=su32(sm+SM::G_OFF+cw*9216+row*144+hf*64);
UFOR(c,4)ASM("cp.async.cg.shared.global [%0],[%1],16;"::"r"(dst+16*c),"l"(src+8*c):"memory");ASM("cp.async.commit_group;":::"memory");}
if(jt==0&&p.qkv_early!=0)pdl_wait();const int kq0=U.seq+qbase-U.kstart;const int kqt=kq0+2*warp;float o[32]={};float mx[2]={-INFINITY,-INFINITY},ls[2]={};
float sb[64];u32 pb[16];u64 dk0=desc_sw<512,2>(su32(sm+SM::K_OFF));u64 dv0=desc_sw<1024,1>(su32(sm+SM::V_OFF));
int lo_max1=p.window?kq0+7-p.window+1:-2147483647;auto issue_qk=[&](float*sv,const u64 dk){wg_qk128_0(sv,qa,dk);wg_qk128_1(sv,qa+4,dk+2);wg_commit();};
auto issue_pv=[&](float*ov,const u32*pv,const u64 dv){UFOR(ks,4)wg_pv(ov,pv+4*ks,dv+2*ks);wg_commit();};if(jt==0&&w>0){long long t0=clock64();
while(clock64()-t0<(long long)cw*(PIPE_==1?640:400)){}}const int NSTEP=U.n;
constexpr int UNR=STAGES_;
constexpr u32 SMASK=STAGES_-1;u32 s_last=0u;if(NSTEP>0){int khi=SHFL(min(NSTEP,((kq0-(BN-1))>>7)+1-U.begin),0);
int klo=SHFL(p.window?-((-lo_max1)>>7)-U.begin:-(1<<30),0);mbar_wait_c(bar_full+8*(gq&SMASK),(gq/STAGES_)&1u);wg_fence();
issue_qk(sb,dk0+(u64)((gq&SMASK)*(u32)(SM::KST>>4)));wg_wait<0>();{float c0[2];const int k0=U.begin*BN;if constexpr(PERS_){
if(k0+BN-1>kq0)fa3_mask2<0>(sb,k0,kqt,t4,p.window);if(p.window&&k0<kq0+8-p.window)fa3_mask2<1>(sb,k0,kqt,t4,p.window);
}else if(k0+BN-1>kq0||(p.window&&k0<kq0+8-p.window))fa3_mask(sb,k0,kqt,t4,p.window);fa3_exp<false>(sb,mx,ls,csc,c0);fa3_pack(sb,pb);}
if(1<NSTEP)mbar_wait_c(bar_full+8*((gq+1)&SMASK),((gq+1)/STAGES_)&1u);if constexpr(PIPE_==1){int NPAD=((NSTEP+UNR-1)/UNR)*UNR;u32 parb=0u;
for(int j=0;j<NPAD;j+=UNR){u32 par=parb;UFOR(u,UNR){int k=j+u;u32 s0=u,s1=(u+1)%UNR,s2=(u+2)%UNR,ph2=par^(u32)((u+2)/UNR);wg_fence();
issue_qk(sb,dk0+(u64)(s1*(u32)(SM::KST>>4)));issue_pv(o,pb,dv0+(u64)(s0*(u32)(SM::VST>>4)));bool rdy2=mbar_test(bar_full+8*s2,ph2);float c2[2];int k1=k+1;
if(k1>=NSTEP){wg_wait<0>();mbar_arrive_one(bar_empty+8*s0);UFOR(i,16)pb[i]=0u;}else{if(k1<klo||k1>=khi){
wg_wait<1>();fa3_mask(sb,(U.begin+k1)*BN,kqt,t4,p.window);}else wg_wait<1>();int mv=fa3_exp<false>(sb,mx,ls,csc,c2);wg_wait<0>();
mbar_arrive_one(bar_empty+8*s0);fa3_pack(sb,pb);if(mv){PFA_RESCALE(c2);}}if(!rdy2)mbar_wait_c(bar_full+8*s2,ph2);}parb^=1u;}}else{int k=0;
int k_fast=max(0,min(NSTEP-2,khi-1));for(;k<NSTEP-1&&k+1<klo;++k){u32 gk=gq+k,s0=gk&SMASK,s1=(gk+1)&SMASK,s2=(gk+2)&SMASK,ph2=((gk+2)/STAGES_)&1u;wg_fence();
issue_qk(sb,dk0+(u64)(s1*(u32)(SM::KST>>4)));issue_pv(o,pb,dv0+(u64)(s0*(u32)(SM::VST>>4)));bool rdy2=(k+2<NSTEP)?mbar_test(bar_full+8*s2,ph2):true;float c2[2];
wg_wait<1>();int kk0=(U.begin+k+1)*BN;if(kk0+BN-1>kq0)fa3_mask2<0>(sb,kk0,kqt,t4,p.window);fa3_mask2<1>(sb,kk0,kqt,t4,p.window);
int mv=fa3_exp<false>(sb,mx,ls,csc,c2);wg_wait<0>();mbar_arrive_one(bar_empty+8*s0);fa3_pack(sb,pb);if(mv){PFA_RESCALE(c2);}
if(!rdy2)mbar_wait_c(bar_full+8*s2,ph2);}for(;k<k_fast;++k){u32 gk=gq+k,s0=gk&SMASK,s1=(gk+1)&SMASK,s2=(gk+2)&SMASK,ph2=((gk+2)/STAGES_)&1u;wg_fence();
issue_qk(sb,dk0+(u64)(s1*(u32)(SM::KST>>4)));issue_pv(o,pb,dv0+(u64)(s0*(u32)(SM::VST>>4)));bool rdy2=mbar_test(bar_full+8*s2,ph2);float c2[2];wg_wait<1>();
int mv=fa3_exp<true>(sb,mx,ls,csc,c2);wg_wait<0>();mbar_arrive_one(bar_empty+8*s0);fa3_pack(sb,pb);if(mv)PFA_RESCALE_M(mv,c2);
if(!rdy2)mbar_wait_c(bar_full+8*s2,ph2);}for(;k<NSTEP-1;++k){u32 gk=gq+k,s0=gk&SMASK,s1=(gk+1)&SMASK,s2=(gk+2)&SMASK,ph2=((gk+2)/STAGES_)&1u;wg_fence();
issue_qk(sb,dk0+(u64)(s1*(u32)(SM::KST>>4)));issue_pv(o,pb,dv0+(u64)(s0*(u32)(SM::VST>>4)));bool rdy2=(k+2<NSTEP)?mbar_test(bar_full+8*s2,ph2):true;float c2[2];
wg_wait<1>();int kk0=(U.begin+k+1)*BN;if(kk0+BN-1>kq0)fa3_mask2<0>(sb,kk0,kqt,t4,p.window);if(p.window&&kk0<kq0+8-p.window)fa3_mask2<1>(sb,kk0,kqt,t4,p.window);
int mv=fa3_exp<false>(sb,mx,ls,csc,c2);wg_wait<0>();mbar_arrive_one(bar_empty+8*s0);fa3_pack(sb,pb);if(mv){PFA_RESCALE(c2);}
if(!rdy2)mbar_wait_c(bar_full+8*s2,ph2);}s_last=(gq+(u32)(NSTEP-1))&SMASK;wg_fence();issue_pv(o,pb,dv0+(u64)(s_last*(u32)(SM::VST>>4)));}}u32 gpre[2][8];
float sg[2][16];if constexpr(PERS_){ASM("cp.async.wait_group 0;":::"memory");named_bar(2+cw,128);UFOR(r,2){
u32 ga=su32(sm+SM::G_OFF+cw*9216+((2*warp+r)*8+g)*144+4*t4);UFOR(q,8){u32 gp=lds32(ga+16*q);const bf162 g2=*PTR(const bf162,&gp);
sg[r][2*q]=sigm(__low2float(g2));sg[r][2*q+1]=sigm(__high2float(g2));}}}else{UFOR(r,2){int qi=min(qbase+2*warp+r,PFA_L-1);
const u32*gp=PTR(const u32,p.qkv+PFA_TOK(qi)*2304+1280+(U.h*8+g)*64+2*t4);UFOR(q,8)gpre[r][q]=__ldg(gp+4*q);}}float mu[2],lq[2];UFOR(r,2){mu[r]=mx[r]*csc;
lq[r]=ls[r]+SHFL_XOR(ls[r],1);lq[r]+=SHFL_XOR(lq[r],2);}if constexpr(PERS_){wg_wait<0>();if(NSTEP>0)mbar_arrive_one(bar_empty+8*s_last);}bool emit=true;
float*wsu=p.ws+(size_t)U.wsb*ROWS*WSROW;
constexpr bool SMG_=PIPE_==1;if(U.nsu>1&&!(SMG_&&U.split==U.nsu-1)){float*mine=wsu+(size_t)U.split*ROWS*WSROW;UFOR(r,2){
float*rowp=mine+(size_t)(w*64+16*warp+g+8*r)*WSROW;UFOR(q,8)*PTR(float2,rowp+8*q+2*t4)=make_float2(o[4*q+2*r],o[4*q+2*r+1]);
if(t4==0){rowp[64]=lq[r];rowp[65]=mu[r];}}named_bar(1,groups*128);if(wt==0&&w==0){ASM("fence.acq_rel.gpu;":::"memory");int old=atomicAdd(p.counters+U.u,1);
ASM("fence.acq_rel.gpu;":::"memory");*flag=(!SMG_&&old==U.nsu-1)?1:0;}named_bar(1,groups*128);emit=(*flag!=0);}else if(U.nsu>1){
if(wt==0&&w==0)cpm2_wait_ge(p.counters+U.u,U.nsu-1);named_bar(1,groups*128);}if(SMG_&&U.nsu==2&&emit){float msx[2],lsx[2];float2 pvx[2][8];UFOR(r,2){
int row=w*64+16*warp+g+8*r;const float*rowp=wsu+(size_t)row*WSROW;msx[r]=__ldcg(rowp+65);lsx[r]=__ldcg(rowp+64);
UFOR(q,8)pvx[r][q]=__ldcg(PTR(const float2,rowp+8*q+2*t4));}UFOR(r,2){float M=fmaxf(mu[r],msx[r]);PFA_SELF const float f=(msx[r]==-INFINITY)?0.f:ex2(msx[r]-M);
lq[r]+=lsx[r]*f;UFOR(q,8){o[4*q+2*r]+=pvx[r][q].x*f;o[4*q+2*r+1]+=pvx[r][q].y*f;}}}else if(U.nsu>1&&emit){UFOR(r,2){int row=w*64+16*warp+g+8*r;float M=mu[r];
FOR(sp,U.nsu){if(sp==U.split)continue;M=fmaxf(M,__ldcg(wsu+((size_t)sp*ROWS+row)*WSROW+65));}PFA_SELF FOR(sp,U.nsu){if(sp==U.split)continue;
const float*rowp=wsu+((size_t)sp*ROWS+row)*WSROW;float ms=__ldcg(rowp+65),f=(ms==-INFINITY)?0.f:ex2(ms-M);lq[r]+=__ldcg(rowp+64)*f;UFOR(q,8){
float2 v2=__ldcg(PTR(const float2,rowp+8*q+2*t4));o[4*q+2*r]+=v2.x*f;o[4*q+2*r+1]+=v2.y*f;}}}}if(emit){UFOR(r,2){int qi=qbase+2*warp+r;PFA_ROW_INV if(qi<PFA_L){
u32 y[8];UFOR(q,8){PFA_GATE y[q]=*PTR(const u32,&y2);}quad_transpose4(y,t4);quad_transpose4(y+4,t4);
uint4*op=PTR(uint4,out_row(p,(int)PFA_TOK(qi))+(U.h*8+g)*64)+t4;op[0]=make_uint4(y[0],y[1],y[2],y[3]);op[4]=make_uint4(y[4],y[5],y[6],y[7]);}}}
if constexpr(PERS_){gq+=U.n;named_bar(2+cw,128);}}}
template<typename K,typename P>
static void launch(K kern,dim3 grid,dim3 block,size_t smem,cudaStream_t st,const P&prm,bool pdl){cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=pdl;
const cudaLaunchConfig_t cfg={grid,block,smem,st,at,1};const cudaError_t e=cudaLaunchKernelEx(&cfg,kern,prm);
TORCH_CHECK(e==cudaSuccess,"pfa launch: ",cudaGetErrorString(e));
}
namespace va{
using u16=uint16_t;
constexpr int STAGES=3,PF=4,RING=8,MAXP=12;
constexpr int SQ=0,SKV=16384,SH=SKV+STAGES*49152,BARS=SH+36864,SIDX=BARS+64,STILE=SIDX+RING*768,SSEQ=STILE+272,SNEW=SSEQ+256,SMEM=SNEW+4096+1024;
DEV u32 swz(u32 a){return a^((a>>3)&112);}
DEV void sts32(u32 a,u32 v){ASM("st.shared.b32 [%0],%1;"::"r"(a),"r"(v):"memory");}
DEV void sts8(u32 a,u32 v){ASM("st.shared.b8 [%0],%1;"::"r"(a),"r"(v):"memory");}
DEV void sts64(u32 a,float x,float y){ASM("st.shared.v2.f32 [%0],{%1,%2};"::"r"(a),"f"(x),"f"(y):"memory");}
DEV void cp_async4(u32 dst,const void*src){ASM("cp.async.ca.shared.global.L2::128B [%0],[%1],4;"::"r"(dst),"l"(src):"memory");}
DEV void cp_async16(u32 dst,const void*src,u64 pol){ASM("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2;"::"r"(dst),"l"(src),"l"(pol):"memory");}
DEV void cp_commit(){ASM("cp.async.commit_group;":::"memory");}
template<int N>DEV void cp_wait(){ASM("cp.async.wait_group %0;"::"n"(N):"memory");}
DEV void pf_l2(const void*p){ASM("prefetch.global.L2 [%0];"::"l"(p));}DEV_PTX_F32(rsq,"rsqrt.approx.ftz.f32")
DEV float maxnan(float a,float b){float r;asm("max.NaN.f32 %0,%1,%2;":"=f"(r):"f"(a),"f"(b));return r;}
DEV float bfr(float x){return __bfloat162float(__float2bfloat16_rn(x));}
DEV u32 e4m3(float x){u16 r;asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;":"=h"(r):"f"(0.f),"f"(x));return r&0xff;}
DEV float rot(float x,float c,float y,float s){return __fmaf_rn(x,c,__fmul_rn(y,s));}
struct VaP{const u16*qkv;const int64_t*loc;const int*seq;u8*kc;u8*vc;const float*ks;const float*vs;const int*pt;
float*ws;u16*out;const float*csc;const u8*tree;int nb,pt_stride,nct;float scale_qk;int mcap,cp;};
template<bool NORM,bool ROPE>
DEV void row8(u32 dst,const uint4 w,float scale,const float*co,const float*si){float x[8];const u32 ws_[4]={w.x,w.y,w.z,w.w};
UFOR(k,4){x[2*k]=bf_lo(ws_[k]);x[2*k+1]=bf_hi(ws_[k]);}float f=scale;if(NORM||ROPE){float ss=0.f;UFOR(k,8)ss=__fmaf_rn(x[k],x[k],ss);
UFOR(k,3)ss=__fadd_rn(SHFL_XOR(ss,1<<k),ss);f=rsq(__fmaf_rn(ss,0.015625f,1e-5f));if(NORM&&!ROPE)f=scale==1.f?f:__fmul_rn(f,scale);}UFOR(i,4){if(ROPE){
float a0=bfr(__fmul_rn(x[2*i],f)),a1=bfr(__fmul_rn(x[2*i+1],f));float y0=rot(a0,co[i],-a1,si[i]),y1=rot(a1,co[i],a0,si[i]);
if(scale!=1.f){y0=__fmul_rn(y0,scale);y1=__fmul_rn(y1,scale);}sts8(dst+2*i,e4m3(bfr(y0)));sts8(dst+2*i+1,e4m3(bfr(y1)));}else{UFOR(e,2){
float y=__fmul_rn(x[2*i+e],f);sts8(dst+2*i+e,e4m3(NORM?bfr(y):y));}}}}
DEV uint4 ldq(const u16*p,bool cg){uint4 r;if(cg)ASM("ld.global.cg.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));
else ASM("ld.global.nc.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));return r;}
template<bool WIN,bool PDL,bool two>
DEV void prep(const VaP&p,u32 base,int ra,int rb,int bufa,int h,int wt,int tidc,float ks0,float vs0){
int w=tidc/32,lane=tidc%32,r4=lane/8,d8=lane%8,g=wt/8,gd=wt%8;int noff=1024+(g/8)*128+h*64+gd*8;uint4 q[2][4],n[2];UFOR(sl,2){if(sl==0||two){int rq=sl?rb:ra;
UFOR(k,4)q[sl][k]=ldq(p.qkv+(rq*8+w)*2304+(r4+4*k)*64+d8*8,PDL);n[sl]=ldq(p.qkv+(rq*8+g%8)*2304+noff,PDL);}}float cs[2][2][8];if(WIN){UFOR(sl,2){if(sl==0||two){
int rq=sl?rb:ra,sv=(int)lds32(base+SSEQ+4*rq);UFOR(i,2){int t=i?g%8:w,pos=sv+t-(p.tree?__popc(p.tree[rq*8+t]):0);const float*c=p.csc+pos*64+(i?gd:d8)*4;
UFOR(j,2){float*v=cs[sl][i]+4*j;ASM("ld.global.nc.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]):"l"(c+32*j));}}}}}
float kv_scale=__frcp_rn(g>=8?vs0:ks0);UFOR(sl,2){if(sl==0||two){int bs=sl?1-bufa:bufa;UFOR(k,4){int hq=r4+4*k;
u32 dst=swz(base+SQ+bs*8192+(w*8+hq%8)*128+(hq/8)*64+d8*8);row8<!WIN,WIN>(dst,q[sl][k],1.f,cs[sl][0],cs[sl][0]+4);}u32 nt=base+SNEW+bs*2048+g*128+h*64+gd*8;
if(g<8)row8<!WIN,WIN>(nt,n[sl],kv_scale,cs[sl][1],cs[sl][1]+4);else row8<false,false>(nt,n[sl],kv_scale,nullptr,nullptr);}}}
DEV void fa3_rows(float*s,u32*pf,float*o,float*state,float scale){UFOR(r,2){float t[24];UFOR(k,24)t[k]=maxnan(s[4*k+2*r],s[4*k+2*r+1]);
UFOR(k,12)t[k]=maxnan(t[k],t[k+12]);UFOR(k,6)t[k]=maxnan(t[k],t[k+6]);UFOR(k,3)t[k]=maxnan(t[k],t[k+3]);
float mx=fmaxf(maxnan(maxnan(t[0],t[1]),t[2]),-INFINITY);mx=fmaxf(mx,SHFL_XOR(mx,1));mx=fmaxf(mx,SHFL_XOR(mx,2));float nm=fmaxf(state[r],mx);
float mc=nm==-INFINITY?0.f:nm;float corr=ex2(__fmul_rn(scale,__fsub_rn(state[r],mc)));
UFOR(n,8){o[4*n+2*r]=__fmul_rn(o[4*n+2*r],corr);o[4*n+2*r+1]=__fmul_rn(o[4*n+2*r+1],corr);}state[r]=nm;float ms=__fmaf_rn(mc,scale,-8.f);float ls=0.f;
UFOR(e,48){int j=(e/2)*4+r*2+e%2;s[j]=ex2(__fmaf_rn(s[j],scale,-ms));ls=__fadd_rn(ls,s[j]);}
UFOR(n,12)pf[2*n+r]=pack_e4m3x4(s[8*n+2*r],s[8*n+2*r+1],s[8*n+2*r+4],s[8*n+2*r+5]);state[2+r]=__fmaf_rn(state[2+r],corr,ls);}}
DEV void flush(const VaP&p,const float*o,const float*state,int wt,int h,u32 stg,int gbase,float scale){int row0=wt/32*16+(wt%32)/4,col0=wt%4*2;UFOR(r,2){
u32 srow=stg+(row0+r*8)*272;float lr=__fadd_rn(state[2+r],SHFL_XOR(state[2+r],1));lr=__fadd_rn(lr,SHFL_XOR(lr,2));
UFOR(n,8)sts64(srow+(n*8+col0)*4,o[4*n+2*r],o[4*n+2*r+1]);if(wt%4==0)sts64(srow+256,__fmul_rn(state[r],scale),lr);}named_bar(h+1,128);UFOR(ci,9){
if(ci*128+wt<1088){*PTR(uint4,p.ws+gbase+(ci*128+wt)*4)=lds128(stg+(ci*128+wt)*16);}}}
template<bool WIN,bool PDL,int VT>
__global__ void __launch_bounds__(384,1)attn_k(const VaP p){extern __shared__ __align__(1024)u8 smem_raw[];u32 raw=su32(smem_raw),base=(raw+1023)&~1023u;
auto stile=[&](int i){return(int)lds32(base+STILE+4*i);};auto sseq=[&](int i){return(int)lds32(base+SSEQ+4*i);};
const int c=blockIdx.x,tid=threadIdx.x,nb=p.nb,nct=p.nct;int sv=0;if(tid<nb)sv=p.seq[tid];if constexpr(WIN||!PDL){int nl=nb*160;
for(int li=(c*nl)/nct+tid;li<((c+1)*nl)/nct;li+=384)pf_l2(p.qkv+(li/20)*2304+(li%20)*64);}if(tid==0){
UFOR(st,STAGES){mbar_init(base+BARS+8*st,128);mbar_init(base+BARS+8*(STAGES+st),256);}}if(tid<32){int ntl=0;
if(tid<nb){sts32(base+SSEQ+4*tid,sv);ntl=((WIN?min(sv,2047):sv)+8+191)/192;}UFOR(k,5){int o=SHFL_UP(ntl,1<<k);if(tid>=(1<<k))ntl+=o;}
sts32(base+STILE+4*(tid+1),ntl);if(tid==0)sts32(base+STILE,0);if(nb>32){int j=tid+32,sv1=j<nb?p.seq[j]:0;int ntl1=0;
if(j<nb){sts32(base+SSEQ+4*j,sv1);ntl1=((WIN?min(sv1,2047):sv1)+8+191)/192;}UFOR(k,5){int o=SHFL_UP(ntl1,1<<k);if(tid>=(1<<k))ntl1+=o;}
sts32(base+STILE+4*(j+1),SHFL(ntl,31)+ntl1);}}if(!PDL)pdl_launch();mbar_init_fence();__syncthreads();
int total=stile(nb),totv=total+VT*(nb-1),ln=tid%32,ln2=ln+32;int svl=stile(min(ln,nb)),bsl=svl+VT*max(ln-1,0);
int svl2=nb>32?stile(min(ln2,nb)):0,bsl2=svl2+VT*(ln2-1);int v0=(c*totv)/nct,v1=((c+1)*totv)/nct,ea=-1;
// VT=0 runs only when nct % nb == 0: every entry gets its own nct/nb CTAs, so a short (pad or dead) entry
// cannot shift the other entries' splits (identical to the summed split when all entries have equal tiles)
if constexpr(VT==0){int m=nct/nb,s=c%m;ea=c/m;int a=stile(ea),n=stile(ea+1)-a;v0=a+(s*n)/m;v1=a+((s+1)*n)/m;}
int r0=__popc(BALLOT(ln<nb&&bsl<=v0))-1,r1=__popc(BALLOT(ln<nb&&bsl<=v1))-1;if(nb>32){r0+=__popc(BALLOT(ln2<nb&&bsl2<=v0));r1+=__popc(BALLOT(ln2<nb&&bsl2<=v1));
}int t0=stile(r0)+max(0,v0-stile(r0)-VT*r0);int t1=c==nct-1?total:stile(r1)+max(0,v1-stile(r1)-VT*r1);int count=t1-t0;int be=-1;if(count==0&&ea>=0)be=ea;
else if(count==0){u32 bm=BALLOT(ln<nb&&svl+VT*ln<v0&&v0<stile(min(ln+1,nb))+VT*ln);if(bm)be=31-__clz(bm);if(nb>32){
u32 bm2=BALLOT(ln2<nb&&svl2+VT*ln2<v0&&v0<stile(min(ln2+1,nb))+VT*ln2);if(bm2)be=63-__clz(bm2);}}int tl=max(t0,t1-1);
int b0=__popc(BALLOT(ln<nb&&svl<=t0))-1,b1=__popc(BALLOT(ln<nb&&svl<=tl))-1;if(nb>32){b0+=__popc(BALLOT(ln2<nb&&svl2<=t0));b1+=__popc(BALLOT(ln2<nb&&svl2<=tl));
}int wg=SHFL(tid/128,0);if(wg==0){setmaxnreg_dec<40>();int pw=tid/32,lane=tid%32,ka=48*pw+lane,kb=ka+32;u64 pol=pol_first();
int pb=b0,ptb=stile(b0),ptn=stile(b0+1),pbase=b0*p.pt_stride;int plast=pbase+max(sseq(b0)-1,0),pfirst=WIN?max(sseq(b0)-2047,0):0;
int ft=p.cp?max(t0,ptb+max(sseq(b0)-8*nb-pfirst,0)/192):-1;auto entries=[&](int t,int slot){int g=t0+t;if(g>=ptn){
++pb;ptb=ptn;ptn=stile(pb+1);pbase=pb*p.pt_stride;plast=pbase+max(sseq(pb)-1,0);pfirst=WIN?max(sseq(pb)-2047,0):0;}int kbase=pbase+pfirst+(g-ptb)*192;
cp_async4(base+SIDX+4*(slot+lane),p.pt+min(kbase+ka,plast));if(lane<16)cp_async4(base+SIDX+4*(slot+32+lane),p.pt+min(kbase+kb,plast));};UFOR(t,PF){
if(t<count)entries(t,t*192+pw*48);cp_commit();}FOR(i,count){int stage=i%STAGES;cp_wait<PF-1>();__syncwarp();int ring=(i%RING)*192+pw*48;int slots[12];
UFOR(it,12)slots[it]=(int)lds32(base+SIDX+4*(ring+lane/8+4*it));if(i>=STAGES)mbar_wait_c(base+BARS+8*(STAGES+stage),(i/STAGES-1)%2);if(t0+i==ft)pdl_wait();
UFOR(it,12){int chunk=384*pw+lane+32*it;int goff=slots[it]*128+chunk%8*16;u32 kva=swz(base+SKV+stage*49152+chunk*16);cp_async16(kva,p.kc+goff,pol);
cp_async16(kva+24576,p.vc+goff,pol);}cp_async_mbar_arrive(base+BARS+8*stage);if(i+PF<count)entries(i+PF,((i+PF)%RING)*192+pw*48);cp_commit();}return;}
setmaxnreg_inc<232>();int h=wg-1,wt=tid%128,lane=wt%32,warp=wt/32;int nseg=count>0?b1-b0+1:0;if(h==0&&wt<nseg)pf_l2(p.loc+(b0+wt)*8);
float ks0=p.ks[0],vs0=p.vs[0];bool late=PDL&&WIN&&nb<=4&&nseg>0&&!p.cp;if(PDL){pdl_wait();if(!late)pdl_launch();}float o[32],st4[4],s[96];u32 fa[8],pf[24];
float scale=__fmul_rn(p.scale_qk,p.ks[0]);u32 stg=base+SH+h*18432;auto acc_init=[&](){UFOR(k,32)o[k]=0.f;st4[0]=st4[1]=-INFINITY;st4[2]=st4[3]=0.f;};
if(be>=0){acc_init();flush(p,o,st4,wt,h,stg,((c+be)*2+h)*4352,scale);}int g=t0,i0=0;bool pp=count>1;if(pp&&h==1)bar_arrive(6,256);
int row0=warp*16+lane/4,col0=(wt%4)*2;for(int sp=0;sp<=nseg;++sp){int sg=sp-1;if(sg>=0){int cb=b0+sg;int64_t locv=p.loc[cb*8+wt/16];named_bar(3,256);
if(late&&sg==0)pdl_launch();UFOR(ki,2)UFOR(e,4)fa[4*ki+e]=lds32(swz(base+SQ+(sg%2)*8192+(row0+8*(e&1))*128+h*64+ki*32+(e>>1)*16+(lane%4)*4));
int send=min(t1,stile(cb+1)),n=send-g,l0=g-stile(cb),seq=sseq(cb);int kf=WIN?max(seq-2047,0):0;
u32 un=p.tree?*reinterpret_cast<const u16*>(p.tree+cb*8+warp*2):0u;acc_init();auto tile=[&](const int j,auto mask){
constexpr bool MASK=decltype(mask)::value;int i=i0+j,st=i%STAGES,k0t=kf+(l0+j)*192;u32 kv=base+SKV+st*49152;mbar_wait_c(base+BARS+8*st,(i/STAGES)%2);
if(MASK&&k0t<seq+8&&k0t+192>seq){int jj=wt/16,c4=wt%16,key=seq+jj;if(key>=k0t&&key<k0t+192){u32 sl=base+SNEW+(sg%2)*2048+jj*128+h*64+c4*4;
u32 kw=lds32(sl),vw=lds32(sl+1024);u32 off=st*49152+(key-k0t)*128+h*64+c4*4;sts32(swz(base+SKV+off),kw);sts32(swz(base+SKV+off+24576),vw);
if(!p.cp||(p.tree&&p.tree[cb*8+jj])){int64_t dst=locv*128+h*64+c4*4;*PTR(u32,p.kc+dst)=kw;*PTR(u32,p.vc+dst)=vw;}}fence_async();named_bar(h+1,128);}wg_fence();
wg_qk192_0(s,fa,desc_sw<1024,1>(kv+h*64));wg_qk192_1(s,fa+4,desc_sw<1024,1>(kv+h*64+32));wg_commit();if(pp)named_bar(6+h,256);wg_wait<0>();
if(MASK&&k0t+192>seq+1){UFOR(r,2)UFOR(nn,24)UFOR(cc,2)if(k0t+nn*8+col0+cc>seq+(row0+8*r)/8)s[nn*4+r*2+cc]=-INFINITY;if(un){UFOR(r,2)UFOR(nn,24)UFOR(cc,2){
u32 j=k0t+nn*8+col0+cc-seq;if(j<8&&(un>>(8*r+j))&1)s[nn*4+r*2+cc]=-INFINITY;}}}if(WIN&&k0t<seq-2040){UFOR(r,2)UFOR(nn,24)UFOR(cc,2)
if(k0t+nn*8+col0+cc<seq+(row0+8*r)/8-__popc(un>>8*r&255)-2047)s[nn*4+r*2+cc]=-INFINITY;}fa3_rows(s,pf,o,st4,scale);UFOR(kp,3){UFOR(part,2){
int row=kp*64+warp*16+((lane/8)%2)*8+lane%8,col=h*64+part*32+(lane/16)*16;u32 v[4];ASM("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
:"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(swz(kv+24576+row*128+col)):"memory");int kk=kp*64+warp*16+lane%4*4,dd=part*32+lane/4*2;UFOR(quad,2){
u32 x=v[2*quad],y=v[2*quad+1];u32 at=stg+kk%128+kk/128*9216;sts32(swz(at+(dd+quad*16)*128),__byte_perm(x,y,0x6420));
sts32(swz(at+(dd+quad*16+1)*128),__byte_perm(x,y,0x7531));}}}if(pp)bar_arrive(7-h,256);mbar_arrive(base+BARS+8*(STAGES+st));fence_async();named_bar(h+1,128);
wg_fence();UFOR(ki,6)wg_pv(o,pf+4*ki,desc_sw<1024,1>(stg+ki*32%128+ki*32/128*9216));wg_commit();};int nm=WIN?0:max(0,n-2);FOR(j,nm)tile(j,std::false_type{});
for(int j=nm;j<n;++j)tile(j,std::true_type{});wg_wait<0>();if((WIN||!PDL)&&sg+1==nseg)pf_l2(p.qkv+(cb*8+wt/16)*2304+1280+(wt%16)*64);
flush(p,o,st4,wt,h,stg,((c+cb)*2+h)*4352,scale);if(sg+1<nseg)named_bar(h+1,128);i0+=n;g=send;}if(sp<nseg&&sp!=1){if(sp>=2)named_bar(3,256);
if(sp==0&&nseg>1)prep<WIN,PDL,true>(p,base,b0,b0+1,0,h,wt,tid-128,ks0,vs0);else prep<WIN,PDL,false>(p,base,b0+sp,b0+sp+1,sp%2,h,wt,tid-128,ks0,vs0);}}}
DEV void merge_part(const float*ws,float*pm,float*pw,float*pd,int c0,int cl,int b,int h,int r,int d8,int lo,int hi){UNROLL for(int sp=lo;sp<hi;++sp){
pm[sp]=-INFINITY;UFOR(k,8)pw[sp*8+k]=0.f;pd[sp]=0.f;if(c0+sp<=cl){const float*bp=ws+((c0+sp+b)*2+h)*4352+r*68;
ASM("ld.global.cg.v2.f32 {%0,%1},[%2];":"=f"(pm[sp]),"=f"(pd[sp]):"l"(bp+64));UFOR(q,2){float*w=pw+sp*8+4*q;
ASM("ld.global.cg.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(w[0]),"=f"(w[1]),"=f"(w[2]),"=f"(w[3]):"l"(bp+d8*8+4*q));}}}}
template<bool WIN,int VT,bool W>
__global__ void __launch_bounds__(32)merge_k(const VaP p){
constexpr int ND=W?2:8;pdl_launch();const int b=blockIdx.x,lane=threadIdx.x,d8=W?lane/4:lane%8,dd=d8*8+(W?lane%4*2:0);
int row=W?blockIdx.y:blockIdx.y*4+lane/8,h=row/64,r=row%64,token=r/8,head=h*8+r%8;u32 gws[ND/2];if constexpr(W){
gws[0]=*PTR(const u32,p.qkv+(b*8+token)*2304+1280+head*64+dd);}else{uint4 gw=ldq(p.qkv+(b*8+token)*2304+1280+head*64+d8*8,false);
gws[0]=gw.x;gws[1]=gw.y;gws[2]=gw.z;gws[3]=gw.w;}float sg[ND];UFOR(k,ND)
sg[k]=__frcp_rn(__fadd_rn(ex2(__fmul_rn(__uint_as_float(k%2?gws[k/2]&0xffff0000u:gws[k/2]<<16),-1.4426950408889634f)),1.f));const float vsc=p.vs[0];
int nb=p.nb,nct=p.nct;int ntl=lane<nb?((WIN?min(p.seq[lane],2047):p.seq[lane])+8+191)/192:0;int total=ntl,tb=lane<b?ntl:0,own=b<32?SHFL(ntl,b):0;if(nb>32){
int j=lane+32,ntl2=j<nb?((WIN?min(p.seq[j],2047):p.seq[j])+8+191)/192:0;total+=ntl2;if(j<b)tb+=ntl2;if(b>=32)own=SHFL(ntl2,b-32);}
UNROLL for(int k=16;k>=1;k/=2){total+=SHFL_XOR(total,k);tb+=SHFL_XOR(tb,k);}int tn=tb+own;int totv=total+VT*(nb-1),vs_=tb+VT*b,ve_=tn+VT*b;
const int cf=VT==0?b*(nct/nb):((vs_+1)*nct-1)/totv,cl=VT==0?(b+1)*(nct/nb)-1:(ve_*nct-1)/totv;extern __shared__ __align__(128)u8 msm[];
u32 sb=su32(msm),mbar=sb+p.mcap*272;if(W&&lane==0){mbar_init(mbar,1);mbar_init_fence();}for(int ps=W;ps<2;++ps){if(ps==1)pdl_wait();
float mx=-INFINITY,av[ND]={},den=0.f;for(int c0=cf;c0<=cl;c0+=MAXP){float pm[MAXP],pw[MAXP*ND],pd[MAXP];bool more=c0+6<=cl;if constexpr(W){int k=(c0-cf)%p.mcap;
if(k==0){int nbat=min(p.mcap,cl-c0+1);__syncwarp();fence_async();if(lane==0)mbar_expect_tx(mbar,nbat*272);__syncwarp();
for(int i=lane;i<nbat;i+=32)bulk_g2s(sb+i*272,p.ws+((c0+i+b)*2+h)*4352+r*68,272,mbar);mbar_wait_c(mbar,(c0-cf)/p.mcap%2);}UFOR(sp,MAXP){pm[sp]=-INFINITY;
pw[2*sp]=pw[2*sp+1]=pd[sp]=0.f;if((sp<6||more)&&c0+sp<=cl){u32 a=sb+(k+sp)*272;
ASM("ld.shared.v2.f32 {%0,%1},[%2];":"=f"(pm[sp]),"=f"(pd[sp]):"r"(a+256):"memory");
ASM("ld.shared.v2.f32 {%0,%1},[%2];":"=f"(pw[2*sp]),"=f"(pw[2*sp+1]):"r"(a+dd*4):"memory");}}}else{merge_part(p.ws,pm,pw,pd,c0,cl,b,h,r,d8,0,6);
if(more)merge_part(p.ws,pm,pw,pd,c0,cl,b,h,r,d8,6,12);}float mn=mx;UFOR(sp,6)mn=fmaxf(mn,pm[sp]);if(more){UNROLL for(int sp=6;sp<12;++sp)mn=fmaxf(mn,pm[sp]);}
float fo=mx>-INFINITY?ex2(__fsub_rn(mx,mn)):0.f;UFOR(k,ND)av[k]=__fmul_rn(av[k],fo);den=__fmul_rn(den,fo);UFOR(sp,12){if(sp<6||more){
float cc=ex2(__fsub_rn(pm[sp],mn));UFOR(k,ND)av[k]=__fmaf_rn(pw[sp*ND+k],cc,av[k]);den=__fmaf_rn(pd[sp],cc,den);}}mx=mn;}float f=__fmul_rn(vsc,rcpa(den));
UFOR(k,ND)av[k]=__fmul_rn(av[k],f);float t[ND/2];UFOR(j,ND/2)t[j]=__fmaf_rn(av[2*j],av[2*j],__fmul_rn(av[2*j+1],av[2*j+1]));
UFOR(lv,3)UFOR(j,ND/2)t[j]=__fadd_rn(t[j],SHFL_XOR(t[j],(W?16:4)>>lv));float ss;if constexpr(W){float u=__fadd_rn(t[0],SHFL_XOR(t[0],2));
ss=__fadd_rn(u,SHFL_XOR(u,1));}else{ss=__fadd_rn(__fadd_rn(t[0],t[2]),__fadd_rn(t[1],t[3]));}if(ps==1){float nrm=rsq(__fmaf_rn(ss,0.015625f,1e-5f));
u32 wv[ND/2];UFOR(k,ND/2)wv[k]=pack_bf2(__fmul_rn(sg[2*k],__fmul_rn(av[2*k],nrm)),__fmul_rn(sg[2*k+1],__fmul_rn(av[2*k+1],nrm)));
u16*o=p.out+(b*8+token)*1024+head*64+dd;if constexpr(W)*PTR(u32,o)=wv[0];else*PTR(uint4,o)=make_uint4(wv[0],wv[1],wv[2],wv[3]);}}}
template<bool WIN,bool PDL,int VT>
static void run_t(const VaP&prm,int b,cudaStream_t st){
static bool attr=false;if(!attr){cudaFuncSetAttribute(attn_k<WIN,PDL,VT>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);
cudaFuncSetAttribute(merge_k<WIN,VT,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,24576);
cudaFuncSetAttribute(merge_k<WIN,VT,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,144*272+16);attr=true;}
launch(attn_k<WIN,PDL,VT>,dim3(prm.nct),dim3(384),SMEM,st,prm,PDL);
if(prm.mcap)launch(merge_k<WIN,VT,true>,dim3(b,128),dim3(32),max(24576,prm.mcap*272+16),st,prm,true);
else launch(merge_k<WIN,VT,false>,dim3(b,32),dim3(32),24576,st,prm,true);}}}PFA_RUN_SIG{
using namespace muse_prefill_attn;cudaStream_t st=at::cuda::getCurrentCUDAStream();const int c=(int)cfg_id;const bool vl=c>1;const int units=counters.numel();
PrepP pp{.ql=ql.data_ptr<int>(),.seq_lens=seq_lens.data_ptr<int>(),.page_table=page_table.data_ptr<int>(),
.kc=PTR(u8,k_cache.data_ptr()),.vc=PTR(u8,v_cache.data_ptr()),.kimg=kimg.data_ptr<u8>(),.vimg=vimg.data_ptr<u8>(),
.counters=counters.data_ptr<int>(),.ncounters=units,.L=(int)L,.pt_stride=(int)page_table.stride(0),.ps=1,
.window=(int)window,.NT=(int)NT,.sel=(int)prep_sel,.nsub2=(int)((L+PKT-1)/PKT+4)};if(prep_sel==4){pp.sel=1;
launch(vl?&prep_t<1,true>:&prep_t<1>,dim3((int)(B*NT*(128/PKT))),dim3(256),0,st,pp,false);pp.sel=2;pp.wait_end=1;
launch(vl?&prep_t<0,true>:&prep_t<0>,dim3((int)(B*pp.nsub2)),dim3(256),0,st,pp,true);}else{
launch(vl?&prep_t<0,true>:&prep_t<0>,dim3((int)(B*NT*(128/PKT))),dim3(256),0,st,pp,false);}
MainP mp{.kimg=pp.kimg,.vimg=pp.vimg,.ql=pp.ql,.seq_lens=pp.seq_lens,.qkv=PTR(const bf16,qkv.data_ptr()),
.k_scale=k_scale.data_ptr<float>(),.v_scale=v_scale.data_ptr<float>(),.out=PTR(bf16,out.data_ptr()),.ws=ws.data_ptr<float>(),
.counters=pp.counters,.inv_freq=inv_freq.data_ptr<float>(),.B=(int)B,.L=(int)L,.window=(int)window,.NT=(int)NT,
.nqb=(int)nqb,.ns=(int)ns,.rope=(int)rope,.nh=(int)nh,.ns2=(int)ns2,.lastq=(int)lastq,.qkv_early=1,
.nitems=(int)(nh*ns+((int64_t)units-nh)*ns2),.scale_log2=(float)scale_log2,
.own_rinv=own_rows?(u32)(((1ull<<32)+own_rows-1)/own_rows):0u,.own_rows=(int)own_rows,.own_k0=(int)own_k0};
if(own_rows)FOR(i,8)mp.own[i]=PTR(bf16,own.data_ptr<int64_t>()[i]);
static int nsm=0;if(!nsm)cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,qkv.get_device());const int pgrid=window?std::min(mp.nitems,nsm):mp.nitems;
TORCH_CHECK(0<=c&&c < 4,"pfa: unknown main config ",c);
const int idx=lastq==1&&!window&&c%2==0?4+c/2:c;
static constexpr void(*MAIN_K[])(MainP)={main_k<1>,main_k<2>,main_k<1,true>,main_k<2,true>,main_k<1,false,true>,main_k<1,true,true>};
static bool attr[6]={};if(!attr[idx]){cudaFuncSetAttribute(MAIN_K[idx],cudaFuncAttributeMaxDynamicSharedMemorySize,SM::BYTES);attr[idx]=true;}
launch(MAIN_K[idx],dim3(c%2?pgrid:mp.nitems),dim3((idx>=4?2:NWG+1)*128),SM::BYTES,st,mp,true);}VA_RUN_SIG{
using namespace muse_prefill_attn::va;const int b=(int)seq.size(0);VaP prm{PTR(const u16,qkv.data_ptr()),loc.data_ptr<int64_t>(),seq.data_ptr<int>(),
PTR(u8,kc.data_ptr()),PTR(u8,vc.data_ptr()),ks.data_ptr<float>(),vs.data_ptr<float>(),
pt.data_ptr<int>(),ws.data_ptr<float>(),PTR(u16,out.data_ptr()),csc.data_ptr<float>(),
reinterpret_cast<const u8*>(tree),b,(int)pt.size(1),(int)nct,(float)scale_log2,!win&&b<=10?(b<=4?132:72):0,(int)cp};
cudaStream_t st=at::cuda::getCurrentCUDAStream();if(!win)pdl?run_t<false,true,2>(prm,b,st):run_t<false,false,2>(prm,b,st);
else if(nct%b)pdl?run_t<true,true,2>(prm,b,st):run_t<true,false,2>(prm,b,st);else pdl?run_t<true,true,0>(prm,b,st):run_t<true,false,0>(prm,b,st);}
"""
_CPP_SRC=r"""using torch::Tensor;PFA_RUN_SIG;VA_RUN_SIG;typedef std::vector<double>V;
struct PfaPlan{std::vector<int64_t>tl;int64_t B2,mxt;
static double dur(int64_t t,int64_t n,double mg){return(double)((t+n-1)/n)+2.0+(n>1?mg:0.0);}
double run(V&h,double end,int64_t q0,int64_t q1,int64_t n,double mg)const{for(int64_t q=q0;q<q1;++q){double d=dur(tl[q],n,mg);for(int64_t j=0;j<B2*n;++j){
double x=h[0]+d;size_t i=0,c;while((c=2*i+1)<132){if(c+1<132&&h[c+1]<h[c])++c;if(!(h[c]<x))break;h[i]=h[c],i=c;}h[i]=x,end=std::max(end,x);}}return end;}
int64_t splits()const{int64_t nq=tl.size(),un=nq*B2,bns=1,lim=mxt>128&&un<17?132/un:8;double best=0.0;for(int64_t ns=1;ns<=lim;++ns){
if(ns>1&&un*ns*52224>33554432)break;double mg=un*ns*52224<=25165824?5.0:15.0,w=0.0,mx=0.0;for(int64_t t:tl)w+=B2*ns*dur(t,ns,mg),mx=std::max(mx,dur(t,ns,mg));
if(ns>1&&std::max(w/132,mx)>=best-1e-9)continue;V h(132,0.0);double c=run(h,0.0,0,nq,ns,mg);if(ns==1||c<best-1e-9)best=c,bns=ns;}return bns;}
std::pair<int64_t,int64_t>tail(int64_t ns)const{int64_t nq=tl.size(),un=nq*B2,mmax=std::min<int64_t>(nq,std::max<int64_t>(1,132/B2));std::vector<V>sh[3];
V se[3];double ps=0.0;for(int64_t t:tl)ps+=(double)t;auto head=[&](int k,double hm){if(se[k].empty()){sh[k].resize(mmax+1),se[k].resize(mmax+1);V f(132,0.0);
double end=0.0;for(int64_t qi=0;qi<=nq;++qi){if(qi>=nq-mmax)sh[k][nq-qi]=f,se[k][nq-qi]=end;if(qi<nq)end=run(f,end,qi,qi+1,ns,hm);}}return k;};
auto cost=[&](int64_t m,int64_t n2,double cap){double mg=52224*((ns>1?(un-m*B2)*ns:0)+m*B2*n2)<=25165824?5.0:15.0,hm=ns>1?mg:0.0;
int k=head(hm==0.0?0:hm==5.0?1:2,hm);if(!m)return se[k][0];if(se[k][m]>=cap||B2*(ps+(nq-m)*ns*(2.0+hm)+m*n2*(2.0+mg))/132.0>=cap)return 1e29;V h=sh[k][m];
return run(h,se[k][m],nq-m,nq,n2,mg);};double base=cost(0,ns,1e30),best=base;int64_t nh=un,nb=ns;for(int64_t n2=ns+1;n2<=8;++n2)for(int64_t m=1;m<=mmax;++m){
double c=cost(m,n2,best-1e-9);if(c<best-1e-9)best=c,nh=un-m*B2,nb=n2;}return best<=0.99*base?std::make_pair(nh,nb):std::make_pair(un,ns);}};
std::tuple<int64_t,int64_t,int64_t>muse_prefill_attn_plan(int64_t B,int64_t L,int64_t cap,int64_t qb,std::vector<int64_t>tl){PfaPlan s{{},B*2,0};
int64_t ctx=std::max<int64_t>(0,cap-L);for(int64_t i=(L+qb-1)/qb-1;i>=0;--i)s.tl.push_back(std::max<int64_t>(1,(ctx+std::min(i*qb+qb,L)-1)/128+1));
if(tl.size())s.tl=tl,s.B2=2;for(int64_t t:s.tl)s.mxt=std::max(s.mxt,t);int64_t ns=s.splits();const auto[nh,ns2]=s.tail(ns);return{ns,nh,ns2};}
"""
_EXT=None
def _ext():
	global _EXT
	if _EXT is None:
		si = lambda src:src.replace("PFA_RUN_SIG",_RUN_SIG).replace("VA_RUN_SIG",_VA_SIG)
		src,cpp=si(_CUDA_SRC.replace("__WGMMA__",_gen_wgmma())),si(_CPP_SRC)
		inc=os.path.join(os.path.dirname(__file__),"csrc")
		with open(os.path.join(inc,"r6_common.cuh")) as f:
			h=hashlib.sha256((src+cpp+f.read()).encode()).hexdigest()[:12]
		_EXT=load_inline(
			name="muse_prefill_attn_"+h,cpp_sources=cpp,cuda_sources=src,functions=["muse_prefill_attn_run","muse_prefill_attn_plan",
			"muse_verify_attn_run"],
			extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
			extra_cflags=["-O3","-std=c++20"],extra_include_paths=[inc],verbose=False)
	return _EXT
_CONST= {}
def _consts(dev):
	c=_CONST.get(dev)
	if c is None: c=_CONST[dev]=torch.ones((1,),dtype=torch.float32,device=dev),torch.cuda.get_device_properties(dev).multi_processor_count
	return c
_PLANS= {}
def _plan(B,L,cols,window,var=()):
	key=B,L,cols,window,var
	p=_PLANS.get(key)
	if p is None:
		if len(_PLANS)>8192: _PLANS.clear()
		NT=-(-(min(cols,window-1+L) if window else cols)//BN)
		def tcnt(l,c,i):
			ks=max(0,c-window+1) if window else 0
			lo=max(0,c+i*24-window+1-ks) if window else 0
			return (c+min(i*24+23,l-1)-ks)//BN-lo//BN+1
		if var:
			nqb=sum((l+23)//24 for l,_ in var)
			un=2*nqb
			sim=None if window and un>=132 else (0,0,0,24,[tcnt(l,c,i) for l,c in var for i in range((l-1)//24,-1,-1)])
		else:
			nqb=-(-L//(8*NWG))
			un=B*2*nqb
			sim=None if window and un>=132 else (0,0,0,24,[tcnt(L,max(0,cols-L),i) for i in range(nqb-1,-1,-1)]*B) if window else (B,L,cols,8*NWG,[])
		ns,nh,ns2= (1,un,1) if sim is None else _ext().muse_prefill_attn_plan(*sim)
		ci= (1 if max(ns,ns2)==1 and (window or NT<48) else 0)+ (2 if var else 0)
		sl= (nh*ns if ns>1 else 0)+ ((un-nh)*ns2 if ns2>1 else 0)
		ps=4 if B*NT*4>=PREP_SPLIT_MIN and (not window or cols>L or any(p for _,p in var)) else 3
		p=_PLANS[key]=ci,NT,nqb,ns,nh,ns2,sl*NWG*64*68 if max(ns,ns2)>1 else 4,un,ps
	return p
_NO_OWN=torch.zeros((8,),dtype=torch.int64)
def extend_attention(
	qkv,prefix_lens,page_table,k_cache,v_cache,window,scaling,out,own=None,own_rows=0,own_k0=0,
	ql=None,var=(),lastq=0,cos_sin=None):
	B=prefix_lens.shape[0]
	L=max(var)[0] if var else qkv.shape[0]//B
	dev=qkv.device
	ci,NT,nqb,ns,nh,ns2,nws,nc,ps=_plan(B,L,page_table.shape[1],window,var)
	if lastq==1 and not window:
		nc=nh=2*B
		ns=ns2=min(32,(NT+7)//8)
		ci=2*bool(var)
		nws=nc*ns*64*68 if ns>1 else 4
	one,_ = _consts(dev)
	vi=torch.empty((B*2*NT*16384,),dtype=torch.uint8,device=dev)
	ki=vi[8192:]
	ws=torch.empty((nws,),dtype=torch.float32,device=dev)
	co=torch.empty((nc,),dtype=torch.int32,device=dev)
	_ext().muse_prefill_attn_run(
		qkv,prefix_lens,page_table,k_cache,v_cache,one,one,one if cos_sin is None else cos_sin,ki,vi,ws,co,out,
		B,L,window,1 if window else 0,NT,nqb,ns,scaling*LOG2E,ci,ps,nh,ns2,
		_NO_OWN if own is None else own,own_rows,own_k0,
		prefix_lens if ql is None else ql,lastq)
	return out
VERIFY_MAXB=64
def _verify_ctas(b,num_sms,sliding):
	if sliding: return num_sms//b*b if num_sms//b<=5 else min(num_sms,(13*b-1)//2 if b>8 else 11*b)
	return 2*num_sms//3 if b==1 else num_sms
def verify_attention(qkv,cache_loc,seq_lens,k_cache,v_cache,page_table,sliding,scaling,cos_sin=None,pdl=True,
	tree=None,copies=False,out=None):
	b=seq_lens.shape[0]
	dev=qkv.device
	if dev not in _CONST and torch.cuda.is_current_stream_capturing(): return None
	one,nsm=_consts(dev)
	if not 1<=b<=VERIFY_MAXB or not 64<=nsm<=160: return None
	sliding=sliding and cos_sin is not None
	nct=_verify_ctas(b,nsm,sliding)
	ws=torch.empty((nct+b,2,64,68),dtype=torch.float32,device=dev)
	if out is None:out=torch.empty((b,8,1024),dtype=torch.bfloat16,device=dev)
	pdl=pdl and (b<=16 or copies or sliding)
	_ext().muse_verify_attn_run(qkv,cache_loc,seq_lens,k_cache.view(torch.uint8),v_cache.view(torch.uint8),one,one,
		page_table,ws,out,cos_sin if sliding else one,nct,scaling*LOG2E,int(sliding),int(pdl),
		0 if tree is None else tree.data_ptr(),int(copies))
	return out
def build():
	_ext()
