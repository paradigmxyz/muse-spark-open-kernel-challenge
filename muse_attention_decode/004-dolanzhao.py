# okc: problem=muse_attention_decode
pass
import hashlib
import math
import os
import threading
from typing import TypedDict
import torch
from torch.utils.cpp_extension import load_inline
class Config(TypedDict):
 batch: int
 q_len: int
 num_q_heads: int
 num_kv_heads: int
 head_dim: int
 page_size: int
 window: int
 rope_theta: float
 qk_scale_factor: float
 sm_scale: float
 kv_scale: float
class Inputs(TypedDict):
 qkv: torch.Tensor
 positions: torch.Tensor
 cache_loc: torch.Tensor
 cache_seqlens: torch.Tensor
 cu_seqlens_q: torch.Tensor
 scheduler_metadata: torch.Tensor | None
 k_cache: torch.Tensor
 v_cache: torch.Tensor
 k_scale: torch.Tensor
 v_scale: torch.Tensor
 page_table: torch.Tensor
 seq_lens: torch.Tensor
 config: Config
CPP_SRC = r"""
#include <torch/extension.h>
void attn_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t nogate);
void prep_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor seq_lens,torch::Tensor inv_freq,
torch::Tensor q8,torch::Tensor cs,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t rope);
void epi_forward(torch::Tensor o,torch::Tensor qkv,torch::Tensor out,int64_t T,int64_t Hq,int64_t Hkv);
"""
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define NT 256
#define TILE 64
#define STAGE_BYTES (TILE * 256)
#define RMS_EPS 1e-5f
#define S1 6
#define S8 10

struct Params{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*part;
float*lse;
__nv_bfloat16*out;
int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;
float scale2;
};

__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void cp_async16(void*dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;\n" ::);}
template<int N>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;\n" :: "n"(N));}
__device__ __forceinline__ uint4 lds128(const void*p){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(smem_u32(p)));return v;
}
__device__ __forceinline__ uint2 lds64(const void*p){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "r"(smem_u32(p)));return v;
}
__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v16){
uint32_t r;unsigned short s=(unsigned short)v16;
asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r): "h"(s));return r;
}

__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
__device__ __forceinline__ void mma_fp8(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}


__device__ __forceinline__ void req_range(const Params&p,int L,int seq,int&n,int&st){
int tot=seq+L;
n=p.window?min(tot,p.window+L-1):tot;
st=tot-n;
}


__device__ __forceinline__ void prefix(const Params&p,int L,int*offs,int*sst,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
int b=b0+lane,n=0,st=0;
if(b<p.B)req_range(p,L,p.seq_lens[b],n,st);
int x=n;
#pragma unroll
for(int o=1;o<32;o<<=1){int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B){offs[b]=carry+x-n;if(sst)sst[b]=st;}
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}

__device__ __forceinline__ int chunk_of(const Params&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}

__device__ __forceinline__ int cache_row(const int*ptab,int ps,int pos){
if(ps==1)return __ldg(ptab+pos);
return __ldg(ptab+pos/ps)*ps+pos%ps;
}

template<int L,int STAGES,int MINB>
__global__ void __launch_bounds__(NT,MINB)attn_main(Params p){
constexpr int MT=(L==1)?1:2;
constexpr int KB=(L==1)?1:2;
extern __shared__ __align__(128)uint8_t smem[];
uint8_t*ring=smem;
uint8_t*q8=smem+STAGES*STAGE_BYTES;
uint8_t*nkv=q8+L*1024;
float*mlb=(float*)(nkv+L*256);
int*offs=(int*)(mlb+8*32*2);
int*sst=offs+(p.B+1);
__shared__ int s_blo;

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const int hg=blockIdx.y,w=blockIdx.x;
if(warp==0)prefix(p,L,offs,sst,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=chunk_of(p,N);
const long long g0l=(long long)w*chunk;
if(g0l>=N)return;
const int g0=(int)g0l,g1=min(N,g0+chunk);
if(tid==0){
int lo=0,hi=p.B-1;
while(lo<hi){int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
s_blo=lo;
}
__syncthreads();
const float ksc=*p.k_scale,vsc_inv=1.f/ *p.v_scale,ksc_inv=1.f/ksc;
const float scale2=p.scale2*ksc;
const int Hkv64=p.Hkv*64;


const int h=warp&1;
const int mh=(L==1)?0:((warp>>1)&1);
const int kq=(L==1)?(warp>>1):(warp>>2);
const int nks=(L==1)?4:2;

for(int b=s_blo;b<p.B&&offs[b]<g1;b++){
const int seq=p.seq_lens[b];
const int st=sst[b];
const int sg0=max(g0,offs[b])-offs[b]+st;
const int sg1=min(g1,offs[b+1])-offs[b]+st;
const int*ptab=p.page_table+(long long)b*p.max_pages;
const bool has_new=sg1>seq;


{
const int d0=(tid&15)*4;
for(int v=tid>>4;v<16*L;v+=NT/16){
const int tok=v>>4,hl=v&15;
const __nv_bfloat16*src=p.qkv+(long long)(b*L+tok)*p.rs+(hg*16+hl)*64+d0;
uint2 raw=*reinterpret_cast<const uint2*>(src);
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw.x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
float r=rsqrtf(ss*(1.f/64.f)+RMS_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
float pos=(float)(seq+tok);
float s0,c0,s1,c1;
sincosf(__fmul_rn(pos,p.inv_freq[d0>>1]),&s0,&c0);
sincosf(__fmul_rn(pos,p.inv_freq[(d0>>1)+1]),&s1,&c1);
float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>(q8+(tok*16+hl)*64+d0)=packed;
}

if(has_new){
for(int v=tid>>4;v<4*L;v+=NT/16){
const int tok=v>>2,isv=(v>>1)&1,hl=v&1;
const int kvh=hg*2+hl;
const __nv_bfloat16*src=p.qkv+(long long)(b*L+tok)*p.rs+(p.Hq+isv*p.Hkv+kvh)*64+d0;
uint2 raw=*reinterpret_cast<const uint2*>(src);
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw.x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
float r=rsqrtf(ss*(1.f/64.f)+RMS_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
float pos=(float)(seq+tok);
float s0,c0,s1,c1;
sincosf(__fmul_rn(pos,p.inv_freq[d0>>1]),&s0,&c0);
sincosf(__fmul_rn(pos,p.inv_freq[(d0>>1)+1]),&s1,&c1);
float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>(nkv+tok*256+isv*128+hl*64+d0)=packed;
const long long row=p.cache_loc[b*L+tok];
uint8_t*dst=(isv?p.vc:p.kc)+row*Hkv64+kvh*64+d0;
*reinterpret_cast<uint32_t*>(dst)=packed;
}
}
}
__syncthreads();


uint32_t qa[MT][2][4];
#pragma unroll
for(int mt=0;mt<MT;mt++){
const int M=mh*2+mt;
const int tokA=(L==1)?0:2*M,tokB=(L==1)?0:2*M+1;
uint4 ra=lds128(q8+(tokA*16+h*8+g)*64+16*t);
uint4 rb=(L==1)?make_uint4(0,0,0,0):lds128(q8+(tokB*16+h*8+g)*64+16*t);
qa[mt][0][0]=ra.x;qa[mt][0][2]=ra.y;qa[mt][0][1]=rb.x;qa[mt][0][3]=rb.y;
qa[mt][1][0]=ra.z;qa[mt][1][2]=ra.w;qa[mt][1][1]=rb.z;qa[mt][1][3]=rb.w;
}

int lo_r[MT][2],hi_r[MT][2];
#pragma unroll
for(int mt=0;mt<MT;mt++){
#pragma unroll
for(int hf=0;hf<2;hf++){
const int tok=(L==1)?0:2*(mh*2+mt)+hf;
lo_r[mt][hf]=p.window?(seq+tok-p.window+1):0;
hi_r[mt][hf]=min(seq+tok,sg1-1);
}
}
const int lo_max=p.window?(seq+L-1-p.window+1):0;
const int hi_min=min(seq,sg1-1);

float o[MT][8][4];
float mrow[MT][2],lrow[MT][2];
#pragma unroll
for(int mt=0;mt<MT;mt++){
#pragma unroll
for(int i=0;i<8;i++){o[mt][i][0]=o[mt][i][1]=o[mt][i][2]=o[mt][i][3]=0.f;}
mrow[mt][0]=mrow[mt][1]=-1e30f;lrow[mt][0]=lrow[mt][1]=0.f;
}


const int ntiles=(sg1-sg0+TILE-1)/TILE;
const int ltok=tid>>2,lq=tid&3;
auto load_row=[&](int ti)->int{
const int pos=sg0+ti*TILE+ltok;
if(ti>=ntiles||pos>=sg1||pos>=seq)return-1;
return cache_row(ptab,p.ps,pos);
};
auto issue=[&](int ti,int row){
if(ti<ntiles){
uint8_t*base=ring+(ti%STAGES)*STAGE_BYTES;
const int pos=sg0+ti*TILE+ltok;
#pragma unroll
for(int cc=0;cc<2;cc++){
const int c=lq*2+cc;
uint8_t*dk=base+ltok*128+((c^((ltok&1)<<2))<<4);
uint8_t*dv=base+TILE*128+ltok*128+((c^(((ltok>>1)&3)<<1))<<4);
if(row>=0){
const long long off=(long long)row*Hkv64+hg*128+c*16;
cp_async16(dk,p.kc+off);
cp_async16(dv,p.vc+off);
}else if(pos<sg1){
const int nt=pos-seq;
*reinterpret_cast<uint4*>(dk)=*reinterpret_cast<const uint4*>(nkv+nt*256+c*16);
*reinterpret_cast<uint4*>(dv)=*reinterpret_cast<const uint4*>(nkv+nt*256+128+c*16);
}else{
*reinterpret_cast<uint4*>(dk)=make_uint4(0,0,0,0);
*reinterpret_cast<uint4*>(dv)=make_uint4(0,0,0,0);
}
}
}
cp_commit();
};
int nrow=load_row(0);
#pragma unroll
for(int s=0;s<STAGES-1;s++){
int r=nrow;
nrow=load_row(s+1);
issue(s,r);
}
for(int ti=0;ti<ntiles;ti++){
{
int r=nrow;
nrow=load_row(ti+STAGES);
issue(ti+STAGES-1,r);
}
cp_wait<STAGES-1>();
__syncthreads();
const uint8_t*Ks=ring+(ti%STAGES)*STAGE_BYTES;
const uint8_t*Vs=Ks+TILE*128;
const int tbase=sg0+ti*TILE;
const bool need_mask=(tbase<lo_max)||(tbase+TILE-1>hi_min);
#pragma unroll
for(int kb=0;kb<KB;kb++){
const int k0=(kq*KB+kb)*16;

float s[MT][2][4];
#pragma unroll
for(int j=0;j<2;j++){
const int tok=k0+8*j+g;
uint4 kw=lds128(Ks+tok*128+(((h*4+t)^((tok&1)<<2))<<4));
#pragma unroll
for(int mt=0;mt<MT;mt++){
s[mt][j][0]=s[mt][j][1]=s[mt][j][2]=s[mt][j][3]=0.f;
mma_fp8(s[mt][j],qa[mt][0],kw.x,kw.y);
mma_fp8(s[mt][j],qa[mt][1],kw.z,kw.w);
}
}

uint32_t vb[8][2];
{
const int c=h*4+(g>>1);
const int tA=k0+2*t,tB=tA+1,tC=tA+8,tD=tA+9;
const int sw=((tA>>1)&3)<<1;
const int offb=((c^sw)<<4)+((g&1)<<3);
uint2 vA=lds64(Vs+tA*128+offb),vB=lds64(Vs+tB*128+offb);
uint2 vC=lds64(Vs+tC*128+offb),vD=lds64(Vs+tD*128+offb);
uint32_t p0=__byte_perm(vA.x,vB.x,0x5140),p1=__byte_perm(vA.x,vB.x,0x7362);
uint32_t p2=__byte_perm(vA.y,vB.y,0x5140),p3=__byte_perm(vA.y,vB.y,0x7362);
uint32_t q0=__byte_perm(vC.x,vD.x,0x5140),q1=__byte_perm(vC.x,vD.x,0x7362);
uint32_t q2=__byte_perm(vC.y,vD.y,0x5140),q3=__byte_perm(vC.y,vD.y,0x7362);
vb[0][0]=e4m3x2_to_f16x2(p0);vb[1][0]=e4m3x2_to_f16x2(p0>>16);
vb[2][0]=e4m3x2_to_f16x2(p1);vb[3][0]=e4m3x2_to_f16x2(p1>>16);
vb[4][0]=e4m3x2_to_f16x2(p2);vb[5][0]=e4m3x2_to_f16x2(p2>>16);
vb[6][0]=e4m3x2_to_f16x2(p3);vb[7][0]=e4m3x2_to_f16x2(p3>>16);
vb[0][1]=e4m3x2_to_f16x2(q0);vb[1][1]=e4m3x2_to_f16x2(q0>>16);
vb[2][1]=e4m3x2_to_f16x2(q1);vb[3][1]=e4m3x2_to_f16x2(q1>>16);
vb[4][1]=e4m3x2_to_f16x2(q2);vb[5][1]=e4m3x2_to_f16x2(q2>>16);
vb[6][1]=e4m3x2_to_f16x2(q3);vb[7][1]=e4m3x2_to_f16x2(q3>>16);
}

#pragma unroll
for(int mt=0;mt<MT;mt++){
#pragma unroll
for(int hf=0;hf<2;hf++){
float x[4];
#pragma unroll
for(int j=0;j<2;j++)
#pragma unroll
for(int e=0;e<2;e++){
float v=s[mt][j][hf*2+e]*scale2;
if(need_mask){
const int kp=tbase+k0+8*j+2*t+e;
if(kp<lo_r[mt][hf]||kp>hi_r[mt][hf])v=-INFINITY;
}
x[j*2+e]=v;
}
float mx=fmaxf(fmaxf(x[0],x[1]),fmaxf(x[2],x[3]));
mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));
mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
const float mnew=fmaxf(mrow[mt][hf],mx);
const float corr=ex2(mrow[mt][hf]-mnew);
mrow[mt][hf]=mnew;
float sum=0.f;
#pragma unroll
for(int q=0;q<4;q++){x[q]=ex2(x[q]-mnew);sum+=x[q];}
lrow[mt][hf]=lrow[mt][hf]*corr+sum;
#pragma unroll
for(int i=0;i<8;i++){o[mt][i][hf*2]*=corr;o[mt][i][hf*2+1]*=corr;}
#pragma unroll
for(int j=0;j<2;j++){s[mt][j][hf*2]=x[j*2];s[mt][j][hf*2+1]=x[j*2+1];}
}
uint32_t pa[4];
pa[0]=pack_h2(s[mt][0][0],s[mt][0][1]);
pa[1]=pack_h2(s[mt][0][2],s[mt][0][3]);
pa[2]=pack_h2(s[mt][1][0],s[mt][1][1]);
pa[3]=pack_h2(s[mt][1][2],s[mt][1][3]);
#pragma unroll
for(int i=0;i<8;i++)mma_f16(o[mt][i],pa,vb[i][0],vb[i][1]);
}
}
__syncthreads();
}
cp_wait<0>();


#pragma unroll
for(int mt=0;mt<MT;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
lrow[mt][hf]+=__shfl_xor_sync(~0u,lrow[mt][hf],1);
lrow[mt][hf]+=__shfl_xor_sync(~0u,lrow[mt][hf],2);
}
float*ob=reinterpret_cast<float*>(ring);
if(kq>0){
float*mine=ob+warp*(MT*16*64);
#pragma unroll
for(int mt=0;mt<MT;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
float*rowp=mine+(mt*16+g+hf*8)*64+16*t;
#pragma unroll
for(int i=0;i<8;i++){rowp[i]=o[mt][i][hf*2];rowp[8+i]=o[mt][i][hf*2+1];}
if(t==0){mlb[(warp*32+mt*16+g+hf*8)*2]=mrow[mt][hf];mlb[(warp*32+mt*16+g+hf*8)*2+1]=lrow[mt][hf];}
}
}
__syncthreads();
if(kq==0){
const int slot=w+b;
#pragma unroll
for(int mt=0;mt<MT;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
if(L==1&&hf==1)continue;
const int r=mt*16+g+hf*8;
float M=mrow[mt][hf];
float ms[4],ls[4];
for(int k=1;k<nks;k++){
const int ow=warp+k*((L==1)?2:4);
ms[k]=mlb[(ow*32+r)*2];ls[k]=mlb[(ow*32+r)*2+1];
M=fmaxf(M,ms[k]);
}
const float f0=ex2(mrow[mt][hf]-M);
float lt=lrow[mt][hf]*f0;
float acc[16];
#pragma unroll
for(int i=0;i<8;i++){acc[i]=o[mt][i][hf*2]*f0;acc[8+i]=o[mt][i][hf*2+1]*f0;}
for(int k=1;k<nks;k++){
const int ow=warp+k*((L==1)?2:4);
const float fk=ex2(ms[k]-M);
lt+=ls[k]*fk;
const float*rowp=ob+ow*(MT*16*64)+r*64+16*t;
#pragma unroll
for(int i=0;i<16;i++)acc[i]+=rowp[i]*fk;
}
const float inv=lt>0.f?1.f/lt:0.f;
const int tok=(L==1)?0:2*(mh*2+mt)+hf;
const int hl=h*8+g;
const long long prow=((long long)(hg*p.nslots+slot)*L+tok)*16+hl;
float4*dst=reinterpret_cast<float4*>(p.part+prow*64+16*t);
#pragma unroll
for(int i=0;i<4;i++)dst[i]=make_float4(acc[4*i]*inv,acc[4*i+1]*inv,acc[4*i+2]*inv,acc[4*i+3]*inv);
if(t==0)p.lse[prow]=lt>0.f?M+__log2f(lt):-INFINITY;
}
}
__syncthreads();
}
}


__device__ __forceinline__ void cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y): "r"(x));return y;
}
__device__ __forceinline__ void cp_async16s(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

#ifndef AD_SL
#define AD_SL 6
#endif
#ifndef AD_EARLY
#define AD_EARLY 1
#endif
#ifndef AD_L1S
#define AD_L1S 4
#endif
#ifndef AD_CWB
#define AD_CWB 4
#endif
#ifndef AD_NOCOMP
#define AD_NOCOMP 0
#endif
#ifndef AD_QK2
#define AD_QK2 1
#endif
#ifndef AD_TAU
#define AD_TAU 8.f
#endif





__global__ void __launch_bounds__(NT,2)attn_l1(Params p){
constexpr int STAGES=AD_SL;
extern __shared__ __align__(128)uint8_t smem[];
uint8_t*ring=smem;
uint8_t*q8=smem+STAGES*STAGE_BYTES;
uint8_t*nkv=q8+1024;
float*mlb=(float*)(nkv+256);
int*offs=(int*)(mlb+8*32*2);
int*sst=offs+(p.B+1);
__shared__ int s_blo;

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const int hg=blockIdx.y,w=blockIdx.x;
if(warp==0)prefix(p,1,offs,sst,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=chunk_of(p,N);
const long long g0l=(long long)w*chunk;
if(g0l>=N)return;
const int g0=(int)g0l,g1=min(N,g0+chunk);
if(tid==0){
int lo=0,hi=p.B-1;
while(lo<hi){int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
s_blo=lo;
}
__syncthreads();
const float ksc=*p.k_scale,vsc_inv=1.f/ *p.v_scale,ksc_inv=1.f/ksc;
const float sc=p.scale2*ksc;
const float thr_add=AD_TAU/sc;
const int Hkv64=p.Hkv*64;
const int h=warp&1,kq=warp>>1;


const int lsub=tid&7,lrt=tid>>3;
const uint32_t ring_u=smem_u32(ring);
const uint32_t dk=ring_u+lrt*128+((lsub^((lrt&1)<<2))<<4);
const uint32_t dv=ring_u+TILE*128+lrt*128+((lsub^(((lrt>>1)&3)<<1))<<4);
const uint8_t*kgb=p.kc+hg*128+lsub*16;
const uint8_t*vgb=p.vc+hg*128+lsub*16;

for(int b=s_blo;b<p.B&&offs[b]<g1;b++){
const int seq=p.seq_lens[b];
const int st=sst[b];
const int sg0=max(g0,offs[b])-offs[b]+st;
const int sg1=min(g1,offs[b+1])-offs[b]+st;
const int*ptab=p.page_table+(long long)b*p.max_pages;
const bool has_new=sg1>seq;


{
const int d0=(tid&15)*4;
float c0=1.f,s0=0.f,c1=1.f,s1=0.f;
if(p.rope){
const float pos=(float)seq;
sincosf(__fmul_rn(pos,p.inv_freq[d0>>1]),&s0,&c0);
sincosf(__fmul_rn(pos,p.inv_freq[(d0>>1)+1]),&s1,&c1);
}
for(int v=tid>>4;v<16+(has_new?4:0);v+=NT/16){
const bool isq=v<16;
const int isv=isq?0:((v-16)>>1),hl=isq?v:((v-16)&1);
const __nv_bfloat16*src=p.qkv+(long long)b*p.rs+
(isq?(hg*16+hl)*64:(p.Hq+isv*p.Hkv+hg*2+hl)*64)+d0;
uint2 raw=*reinterpret_cast<const uint2*>(src);
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw.x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
float r=rsqrtf(ss*(1.f/64.f)+RMS_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isq){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(isq){
*reinterpret_cast<uint32_t*>(q8+hl*64+d0)=packed;
}else{
*reinterpret_cast<uint32_t*>(nkv+isv*128+hl*64+d0)=packed;
const long long row=p.cache_loc[b];
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+row*Hkv64+(hg*2+hl)*64+d0)=packed;
}
}
}
__syncthreads();



uint32_t qf[8];
{
uint4 r=lds128(q8+(h*8+g)*64+16*t);
cvt2(r.x,qf[0],qf[1]);cvt2(r.y,qf[2],qf[3]);cvt2(r.z,qf[4],qf[5]);cvt2(r.w,qf[6],qf[7]);
}

float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
float nm0=1e30f*sc,nm1=1e30f*sc;


const int ntiles=(sg1-sg0+TILE-1)/TILE;
const int nfull=(min(sg1,seq)-sg0)/TILE;
auto load_row=[&](int ti)->int2{
const int pos=sg0+ti*TILE+lrt;
int2 r=make_int2(-1,-1);
if(ti<ntiles){
const int lim=min(sg1,seq);
if(pos<lim)r.x=cache_row(ptab,p.ps,pos);
if(pos+32<lim)r.y=cache_row(ptab,p.ps,pos+32);
}
return r;
};
uint32_t so_i=0;
auto issue=[&](int ti,int2 row){
const uint32_t so=so_i;
so_i=(so_i==(STAGES-1)*STAGE_BYTES)?0u:so_i+STAGE_BYTES;
if(ti<ntiles){
if(ti<nfull){
const size_t o0=(size_t)(uint32_t)row.x*(uint32_t)Hkv64,o1=(size_t)(uint32_t)row.y*(uint32_t)Hkv64;
cp_async16s(dk+so,kgb+o0);cp_async16s(dk+so+32*128,kgb+o1);
cp_async16s(dv+so,vgb+o0);cp_async16s(dv+so+32*128,vgb+o1);
}else{
#pragma unroll
for(int hf=0;hf<2;hf++){
const int pos=sg0+ti*TILE+lrt+32*hf;
const int r=hf?row.y:row.x;
const uint32_t sk=dk+so+hf*32*128,sv=dv+so+hf*32*128;
uint4 kx=make_uint4(0,0,0,0),vx=make_uint4(0,0,0,0);
if(r>=0){
const size_t off=(size_t)(uint32_t)r*(uint32_t)Hkv64;
cp_async16s(sk,kgb+off);cp_async16s(sv,vgb+off);
continue;
}else if(pos<sg1){
kx=*reinterpret_cast<const uint4*>(nkv+lsub*16);
vx=*reinterpret_cast<const uint4*>(nkv+128+lsub*16);
}
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(sk), "r"(kx.x), "r"(kx.y), "r"(kx.z), "r"(kx.w));
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(sv), "r"(vx.x), "r"(vx.y), "r"(vx.z), "r"(vx.w));
}
}
}
cp_commit();
};
int2 nrow=load_row(0);
#pragma unroll
for(int s=0;s<STAGES-1;s++){
int2 r=nrow;
nrow=load_row(s+1);
issue(s,r);
}
const int k0=kq*16;
const int kswz=((h*4+t)^((g&1)<<2))<<4;
const int tA=k0+2*t;
const int voff=(((h*4+(g>>1))^((t&3)<<1))<<4)+((g&1)<<3);
uint32_t so_c=0;
for(int ti=0;ti<ntiles;ti++){
cp_wait<STAGES-2>();
__syncthreads();
{
int2 r=nrow;
nrow=load_row(ti+STAGES);
issue(ti+STAGES-1,r);
}
const uint8_t*Ks=ring+so_c;
const uint8_t*Vs=Ks+TILE*128;
so_c=(so_c==(STAGES-1)*STAGE_BYTES)?0u:so_c+STAGE_BYTES;
#if AD_NOCOMP
if(ti>=0){o[0][0]+=Ks[tid];continue;}
#endif

float s[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=lds128(Ks+(k0+g)*128+kswz);
const uint4 kb=lds128(Ks+(k0+8+g)*128+kswz);
uint32_t a0[4],a1[4],a2[4],a3[4];
cvt2(ka.x,a0[0],a0[2]);cvt2(kb.x,a0[1],a0[3]);
cvt2(ka.y,a1[0],a1[2]);cvt2(kb.y,a1[1],a1[3]);
cvt2(ka.z,a2[0],a2[2]);cvt2(kb.z,a2[1],a2[3]);
cvt2(ka.w,a3[0],a3[2]);cvt2(kb.w,a3[1],a3[3]);
#if AD_QK2
float s2[4]={0.f,0.f,0.f,0.f};
mma_f16(s,a0,qf[0],qf[1]);
mma_f16(s2,a1,qf[2],qf[3]);
mma_f16(s,a2,qf[4],qf[5]);
mma_f16(s2,a3,qf[6],qf[7]);
s[0]+=s2[0];s[1]+=s2[1];s[2]+=s2[2];s[3]+=s2[3];
#else
mma_f16(s,a0,qf[0],qf[1]);
mma_f16(s,a1,qf[2],qf[3]);
mma_f16(s,a2,qf[4],qf[5]);
mma_f16(s,a3,qf[6],qf[7]);
#endif
}
const int tbase=sg0+ti*TILE;
if(tbase+TILE>sg1){
if(tbase+k0+g>=sg1){s[0]=-INFINITY;s[1]=-INFINITY;}
if(tbase+k0+8+g>=sg1){s[2]=-INFINITY;s[3]=-INFINITY;}
}

if(__any_sync(~0u,fmaxf(s[0],s[2])>m0+thr_add||fmaxf(s[1],s[3])>m1+thr_add)){
float x0=fmaxf(s[0],s[2]),x1=fmaxf(s[1],s[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float c0=ex2((m0-n0)*sc),c1=ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
l0*=c0;l1*=c1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=c0;o[i][2]*=c0;o[i][1]*=c1;o[i][3]*=c1;}
}
const float p0=ex2(fmaf(s[0],sc,nm0)),p1=ex2(fmaf(s[1],sc,nm1));
const float p2=ex2(fmaf(s[2],sc,nm0)),p3=ex2(fmaf(s[3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;

const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));

{
const uint2 vA=lds64(Vs+tA*128+voff),vB=lds64(Vs+(tA+1)*128+voff);
const uint2 vC=lds64(Vs+(tA+8)*128+voff),vD=lds64(Vs+(tA+9)*128+voff);
uint32_t a[4][4];
cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);
}
}
cp_wait<0>();


#pragma unroll
for(int sh=4;sh<32;sh<<=1){
l0+=__shfl_xor_sync(~0u,l0,sh);
l1+=__shfl_xor_sync(~0u,l1,sh);
}
__syncthreads();
float*ob=reinterpret_cast<float*>(ring);

if(kq>0){
#pragma unroll
for(int e=0;e<2;e++){
float4*rp=reinterpret_cast<float4*>(ob+(warp*8+2*t+e)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
}
if(g==0){
mlb[(warp*8+2*t)*2]=m0*sc;mlb[(warp*8+2*t)*2+1]=l0;
mlb[(warp*8+2*t+1)*2]=m1*sc;mlb[(warp*8+2*t+1)*2+1]=l1;
}
}
__syncthreads();
if(kq==0){
const int slot=w+b;
#pragma unroll
for(int e=0;e<2;e++){
const int hh=2*t+e;
const float msc=(e?m1:m0)*sc;
float M=msc,ms[4],ls[4];
#pragma unroll
for(int k=1;k<4;k++){
const int ow=warp+2*k;
ms[k]=mlb[(ow*8+hh)*2];ls[k]=mlb[(ow*8+hh)*2+1];
M=fmaxf(M,ms[k]);
}
const float f0=ex2(msc-M);
float lt=(e?l1:l0)*f0;
float acc[8];
#pragma unroll
for(int i=0;i<4;i++){acc[i]=o[i][e]*f0;acc[4+i]=o[i][2+e]*f0;}
#pragma unroll
for(int k=1;k<4;k++){
const int ow=warp+2*k;
const float fk=ex2(ms[k]-M);
lt+=ls[k]*fk;
const float4*rp=reinterpret_cast<const float4*>(ob+(ow*8+hh)*64+8*g);
const float4 u=rp[0],v=rp[1];
acc[0]+=u.x*fk;acc[1]+=u.y*fk;acc[2]+=u.z*fk;acc[3]+=u.w*fk;
acc[4]+=v.x*fk;acc[5]+=v.y*fk;acc[6]+=v.z*fk;acc[7]+=v.w*fk;
}
const float inv=lt>0.f?1.f/lt:0.f;
const long long prow=(long long)(hg*p.nslots+slot)*16+h*8+hh;
float4*dst=reinterpret_cast<float4*>(p.part+prow*64+8*g);
dst[0]=make_float4(acc[0]*inv,acc[1]*inv,acc[2]*inv,acc[3]*inv);
dst[1]=make_float4(acc[4]*inv,acc[5]*inv,acc[6]*inv,acc[7]*inv);
if(g==0)p.lse[prow]=lt>0.f?M+__log2f(lt):-INFINITY;
}
}
__syncthreads();
}
}



__global__ void __launch_bounds__(NT,2)attn_l1s(Params p){
constexpr int STAGES=AD_SL;
extern __shared__ __align__(128)uint8_t smem[];
uint8_t*ring=smem;
uint8_t*q8=smem+STAGES*STAGE_BYTES;
uint8_t*nkv=q8+1024;
float*mlb=(float*)(nkv+256);
int*offs=(int*)(mlb+8*32*2);
int*sst=offs+(p.B+1);
__shared__ int s_blo;

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const int hg=blockIdx.y,w=blockIdx.x;
if(warp==0)prefix(p,1,offs,sst,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=chunk_of(p,N);
const long long g0l=(long long)w*chunk;
if(g0l>=N)return;
const int g0=(int)g0l,g1=min(N,g0+chunk);
if(tid==0){
int lo=0,hi=p.B-1;
while(lo<hi){int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
s_blo=lo;
}
__syncthreads();
const float ksc=*p.k_scale,vsc_inv=1.f/ *p.v_scale,ksc_inv=1.f/ksc;
const float sc=p.scale2*ksc;
const float thr_add=AD_TAU/sc;
const int Hkv64=p.Hkv*64;
const int h=warp&1,kq=warp>>1;


const int lsub=tid&7,lrt=tid>>3;
const uint32_t ring_u=smem_u32(ring);
const uint32_t dk=ring_u+lrt*128+((lsub^((lrt&1)<<2))<<4);
const uint32_t dv=ring_u+TILE*128+lrt*128+((lsub^(((lrt>>1)&3)<<1))<<4);
const uint8_t*kgb=p.kc+hg*128+lsub*16;
const uint8_t*vgb=p.vc+hg*128+lsub*16;

for(int b=s_blo;b<p.B&&offs[b]<g1;b++){
const int seq=p.seq_lens[b];
const int st=sst[b];
const int sg0=max(g0,offs[b])-offs[b]+st;
const int sg1=min(g1,offs[b+1])-offs[b]+st;
const int*ptab=p.page_table+(long long)b*p.max_pages;
const bool has_new=sg1>seq;


const int qd0=(tid&15)*4,qv0=tid>>4;
const bool qtwo=has_new&&qv0<4;
const uint2 qraw0=*reinterpret_cast<const uint2*>(p.qkv+(long long)b*p.rs+(hg*16+qv0)*64+qd0);
uint2 qraw1=make_uint2(0,0);
long long qrow=0;
if(qtwo){
qraw1=*reinterpret_cast<const uint2*>(p.qkv+(long long)b*p.rs+(p.Hq+(qv0>>1)*p.Hkv+hg*2+(qv0&1))*64+qd0);
qrow=p.cache_loc[b];
}

const int ntiles=(sg1-sg0+TILE-1)/TILE;
const int nfull=(min(sg1,seq)-sg0)/TILE;
auto load_row=[&](int ti)->int2{
const int pos=sg0+ti*TILE+lrt;
int2 r=make_int2(-1,-1);
if(ti<ntiles){
const int lim=min(sg1,seq);
if(pos<lim)r.x=cache_row(ptab,p.ps,pos);
if(pos+32<lim)r.y=cache_row(ptab,p.ps,pos+32);
}
return r;
};
uint32_t so_i=0;
auto issue=[&](int ti,int2 row){
const uint32_t so=so_i;
so_i=(so_i==(STAGES-1)*STAGE_BYTES)?0u:so_i+STAGE_BYTES;
if(ti<ntiles){
if(ti<nfull){
const size_t o0=(size_t)(uint32_t)row.x*(uint32_t)Hkv64,o1=(size_t)(uint32_t)row.y*(uint32_t)Hkv64;
cp_async16s(dk+so,kgb+o0);cp_async16s(dk+so+32*128,kgb+o1);
cp_async16s(dv+so,vgb+o0);cp_async16s(dv+so+32*128,vgb+o1);
}else{
#pragma unroll
for(int hf=0;hf<2;hf++){
const int pos=sg0+ti*TILE+lrt+32*hf;
const int r=hf?row.y:row.x;
const uint32_t sk=dk+so+hf*32*128,sv=dv+so+hf*32*128;
uint4 kx=make_uint4(0,0,0,0),vx=make_uint4(0,0,0,0);
if(r>=0){
const size_t off=(size_t)(uint32_t)r*(uint32_t)Hkv64;
cp_async16s(sk,kgb+off);cp_async16s(sv,vgb+off);
continue;
}else if(pos<sg1){
kx=*reinterpret_cast<const uint4*>(nkv+lsub*16);
vx=*reinterpret_cast<const uint4*>(nkv+128+lsub*16);
}
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(sk), "r"(kx.x), "r"(kx.y), "r"(kx.z), "r"(kx.w));
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(sv), "r"(vx.x), "r"(vx.y), "r"(vx.z), "r"(vx.w));
}
}
}
cp_commit();
};

int2 nrow=load_row(0);
int s_iss=0;
for(;s_iss<STAGES-1&&s_iss<nfull;s_iss++){
int2 r=nrow;
nrow=load_row(s_iss+1);
issue(s_iss,r);
}

{
float c0=1.f,s0=0.f,c1=1.f,s1=0.f;
if(p.rope){
const float pos=(float)seq;
sincosf(__fmul_rn(pos,p.inv_freq[qd0>>1]),&s0,&c0);
sincosf(__fmul_rn(pos,p.inv_freq[(qd0>>1)+1]),&s1,&c1);
}
#pragma unroll
for(int it=0;it<2;it++){
if(it==1&&!qtwo)break;
const int v=qv0+16*it;
const bool isq=v<16;
const int isv=isq?0:((v-16)>>1),hl=isq?v:((v-16)&1);
uint2 raw=it?qraw1:qraw0;
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw.x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
float r=rsqrtf(ss*(1.f/64.f)+RMS_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isq){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(isq){
*reinterpret_cast<uint32_t*>(q8+hl*64+qd0)=packed;
}else{
*reinterpret_cast<uint32_t*>(nkv+isv*128+hl*64+qd0)=packed;
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+qrow*Hkv64+(hg*2+hl)*64+qd0)=packed;
}
}
}
__syncthreads();



uint32_t qf[8];
{
uint4 r=lds128(q8+(h*8+g)*64+16*t);
cvt2(r.x,qf[0],qf[1]);cvt2(r.y,qf[2],qf[3]);cvt2(r.z,qf[4],qf[5]);cvt2(r.w,qf[6],qf[7]);
}

float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
float nm0=1e30f*sc,nm1=1e30f*sc;

for(;s_iss<STAGES-1;s_iss++){
int2 r=nrow;
nrow=load_row(s_iss+1);
issue(s_iss,r);
}
const int k0=kq*16;
const int kswz=((h*4+t)^((g&1)<<2))<<4;
const int tA=k0+2*t;
const int voff=(((h*4+(g>>1))^((t&3)<<1))<<4)+((g&1)<<3);
uint32_t so_c=0;
for(int ti=0;ti<ntiles;ti++){
cp_wait<STAGES-2>();
__syncthreads();
{
int2 r=nrow;
nrow=load_row(ti+STAGES);
issue(ti+STAGES-1,r);
}
const uint8_t*Ks=ring+so_c;
const uint8_t*Vs=Ks+TILE*128;
so_c=(so_c==(STAGES-1)*STAGE_BYTES)?0u:so_c+STAGE_BYTES;
#if AD_NOCOMP
if(ti>=0){o[0][0]+=Ks[tid];continue;}
#endif

float s[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=lds128(Ks+(k0+g)*128+kswz);
const uint4 kb=lds128(Ks+(k0+8+g)*128+kswz);
uint32_t a0[4],a1[4],a2[4],a3[4];
cvt2(ka.x,a0[0],a0[2]);cvt2(kb.x,a0[1],a0[3]);
cvt2(ka.y,a1[0],a1[2]);cvt2(kb.y,a1[1],a1[3]);
cvt2(ka.z,a2[0],a2[2]);cvt2(kb.z,a2[1],a2[3]);
cvt2(ka.w,a3[0],a3[2]);cvt2(kb.w,a3[1],a3[3]);
#if AD_QK2
float s2[4]={0.f,0.f,0.f,0.f};
mma_f16(s,a0,qf[0],qf[1]);
mma_f16(s2,a1,qf[2],qf[3]);
mma_f16(s,a2,qf[4],qf[5]);
mma_f16(s2,a3,qf[6],qf[7]);
s[0]+=s2[0];s[1]+=s2[1];s[2]+=s2[2];s[3]+=s2[3];
#else
mma_f16(s,a0,qf[0],qf[1]);
mma_f16(s,a1,qf[2],qf[3]);
mma_f16(s,a2,qf[4],qf[5]);
mma_f16(s,a3,qf[6],qf[7]);
#endif
}
const int tbase=sg0+ti*TILE;
if(tbase+TILE>sg1){
if(tbase+k0+g>=sg1){s[0]=-INFINITY;s[1]=-INFINITY;}
if(tbase+k0+8+g>=sg1){s[2]=-INFINITY;s[3]=-INFINITY;}
}

if(__any_sync(~0u,fmaxf(s[0],s[2])>m0+thr_add||fmaxf(s[1],s[3])>m1+thr_add)){
float x0=fmaxf(s[0],s[2]),x1=fmaxf(s[1],s[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float c0=ex2((m0-n0)*sc),c1=ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
l0*=c0;l1*=c1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=c0;o[i][2]*=c0;o[i][1]*=c1;o[i][3]*=c1;}
}
const float p0=ex2(fmaf(s[0],sc,nm0)),p1=ex2(fmaf(s[1],sc,nm1));
const float p2=ex2(fmaf(s[2],sc,nm0)),p3=ex2(fmaf(s[3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;

const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));

{
const uint2 vA=lds64(Vs+tA*128+voff),vB=lds64(Vs+(tA+1)*128+voff);
const uint2 vC=lds64(Vs+(tA+8)*128+voff),vD=lds64(Vs+(tA+9)*128+voff);
uint32_t a[4][4];
cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);
}
}
cp_wait<0>();


#pragma unroll
for(int sh=4;sh<32;sh<<=1){
l0+=__shfl_xor_sync(~0u,l0,sh);
l1+=__shfl_xor_sync(~0u,l1,sh);
}
__syncthreads();
float*ob=reinterpret_cast<float*>(ring);

if(kq>0){
#pragma unroll
for(int e=0;e<2;e++){
float4*rp=reinterpret_cast<float4*>(ob+(warp*8+2*t+e)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
}
if(g==0){
mlb[(warp*8+2*t)*2]=m0*sc;mlb[(warp*8+2*t)*2+1]=l0;
mlb[(warp*8+2*t+1)*2]=m1*sc;mlb[(warp*8+2*t+1)*2+1]=l1;
}
}
__syncthreads();
if(kq==0){
const int slot=w+b;
#pragma unroll
for(int e=0;e<2;e++){
const int hh=2*t+e;
const float msc=(e?m1:m0)*sc;
float M=msc,ms[4],ls[4];
#pragma unroll
for(int k=1;k<4;k++){
const int ow=warp+2*k;
ms[k]=mlb[(ow*8+hh)*2];ls[k]=mlb[(ow*8+hh)*2+1];
M=fmaxf(M,ms[k]);
}
const float f0=ex2(msc-M);
float lt=(e?l1:l0)*f0;
float acc[8];
#pragma unroll
for(int i=0;i<4;i++){acc[i]=o[i][e]*f0;acc[4+i]=o[i][2+e]*f0;}
#pragma unroll
for(int k=1;k<4;k++){
const int ow=warp+2*k;
const float fk=ex2(ms[k]-M);
lt+=ls[k]*fk;
const float4*rp=reinterpret_cast<const float4*>(ob+(ow*8+hh)*64+8*g);
const float4 u=rp[0],v=rp[1];
acc[0]+=u.x*fk;acc[1]+=u.y*fk;acc[2]+=u.z*fk;acc[3]+=u.w*fk;
acc[4]+=v.x*fk;acc[5]+=v.y*fk;acc[6]+=v.z*fk;acc[7]+=v.w*fk;
}
const float inv=lt>0.f?1.f/lt:0.f;
const long long prow=(long long)(hg*p.nslots+slot)*16+h*8+hh;
float4*dst=reinterpret_cast<float4*>(p.part+prow*64+8*g);
dst[0]=make_float4(acc[0]*inv,acc[1]*inv,acc[2]*inv,acc[3]*inv);
dst[1]=make_float4(acc[4]*inv,acc[5]*inv,acc[6]*inv,acc[7]*inv);
if(g==0)p.lse[prow]=lt>0.f?M+__log2f(lt):-INFINITY;
}
}
__syncthreads();
}
}


template<int SG,int NG>
__global__ void __launch_bounds__(SG*16)attn_combine(Params p,int L){


constexpr int NTC=SG*16,NWC=NTC/32,CK=5;
__shared__ int offs[1025];
__shared__ float4 sm_o[NWC][16];
__shared__ float sm_l[NWC],sm_m[NWC];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,head=blockIdx.y;
const int b=tkn/L,tok=tkn%L,hg=head>>4,hl=head&15;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)prefix(p,L,offs,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=chunk_of(p,N);
const int wlo=offs[b]/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*L+tok)*16+hl;
const long long rstep=(long long)L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");


uint2 graw;
if constexpr(!NG)graw=*reinterpret_cast<const uint2*>(gsrc);
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=sgp+k*SG;
if(i<ns){
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
lv[k]=p.lse[rbase+i*rstep];
}else{
pv[k]=make_float4(0.f,0.f,0.f,0.f);
lv[k]=-INFINITY;
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;lt+=w;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?ex2(m-mn):0.f,w=ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
lt=lt*f+w;m=mn;
}
{
const float mo=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo);
const float f=m>-INFINITY?ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[tid>>5][ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?ex2(mk-M):0.f;
const float4 v=sm_o[k][ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float sc=*p.v_scale/l;
a.x*=sc;a.y*=sc;a.z*=sc;a.w*=sc;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+RMS_EPS);
if(hh==0){
float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
__nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));
s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));
}
__nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}
}
}



__global__ void __launch_bounds__(256)attn_prep(Params p,int L,uint8_t*__restrict__ q8,int*__restrict__ cs){
const int tid=threadIdx.x,tkn=blockIdx.x,b=tkn/L,tok=tkn-b*L;
const int d0=(tid&15)*4;
const int seq=p.seq_lens[b];
if(tok==0&&tid==0)cs[b]=seq+L;
const float ksc_inv=1.f/ *p.k_scale,vsc_inv=1.f/ *p.v_scale;
const int nv=p.Hq+2*p.Hkv,Hkv64=p.Hkv*64;
const long long row=p.cache_loc[tkn];
float c0=1.f,s0=0.f,c1=1.f,s1=0.f;
if(p.rope){
const float pos=(float)(seq+tok);
sincosf(__fmul_rn(pos,p.inv_freq[d0>>1]),&s0,&c0);
sincosf(__fmul_rn(pos,p.inv_freq[(d0>>1)+1]),&s1,&c1);
}
for(int v=tid>>4;v<nv;v+=16){
const __nv_bfloat16*src=p.qkv+(long long)tkn*p.rs+v*64+d0;
uint2 raw=*reinterpret_cast<const uint2*>(src);
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw.x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
const bool isv=v>=p.Hq+p.Hkv;
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
float r=rsqrtf(ss*(1.f/64.f)+RMS_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(v>=p.Hq){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
uint8_t*dst;
if(v<p.Hq)dst=q8+((long long)tkn*p.Hq+v)*64+d0;
else if(!isv)dst=p.kc+row*Hkv64+(v-p.Hq)*64+d0;
else dst=p.vc+row*Hkv64+(v-p.Hq-p.Hkv)*64+d0;
*reinterpret_cast<uint32_t*>(dst)=packed;
}
}



__global__ void __launch_bounds__(256)attn_epi(const __nv_bfloat16*o,const __nv_bfloat16*qkv,
__nv_bfloat16*out,int Hq,int rs,int goff){
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,tkn=blockIdx.x,ln=tid&15;
int head=tid>>4;
uint2 graw=make_uint2(0,0);
if(head<Hq)graw=*reinterpret_cast<const uint2*>(qkv+(long long)tkn*rs+goff+head*64+ln*4);
asm volatile("griddepcontrol.wait;" ::: "memory");
for(;head<Hq;head+=16){
if(head>=16)graw=*reinterpret_cast<const uint2*>(qkv+(long long)tkn*rs+goff+head*64+ln*4);
const long long ofs=((long long)tkn*Hq+head)*64+ln*4;
uint2 oraw=*reinterpret_cast<const uint2*>(o+ofs);
__nv_bfloat162 a01=*reinterpret_cast<__nv_bfloat162*>(&oraw.x),a23=*reinterpret_cast<__nv_bfloat162*>(&oraw.y);
float a0=__low2float(a01),a1=__high2float(a01),a2=__low2float(a23),a3=__high2float(a23);
float ss=a0*a0+a1*a1+a2*a2+a3*a3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+RMS_EPS);
__nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
__nv_bfloat162 o01=__floats2bfloat162_rn(a0*r*s0,a1*r*s1),o23=__floats2bfloat162_rn(a2*r*s2,a3*r*s3);
uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);
*reinterpret_cast<uint2*>(out+ofs)=ov;
}
}

void prep_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor seq_lens,torch::Tensor inv_freq,
torch::Tensor q8,torch::Tensor cs,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t rope){
Params p={};
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.rope=rope;p.rs=qkv.size(-1);
auto stream=at::cuda::getCurrentCUDAStream();
attn_prep<<<B*L,256,0,stream>>>(p,(int)L,reinterpret_cast<uint8_t*>(q8.data_ptr()),cs.data_ptr<int>());
}

void epi_forward(torch::Tensor o,torch::Tensor qkv,torch::Tensor out,int64_t T,int64_t Hq,int64_t Hkv){
auto stream=at::cuda::getCurrentCUDAStream();
static bool carve=false;
if(!carve){cudaFuncSetAttribute(attn_epi,cudaFuncAttributePreferredSharedMemoryCarveout,100);carve=true;}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(T);
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=1;
const int rs=(int)qkv.size(-1),goff=(int)((Hq+2*Hkv)*64),hq=(int)Hq;
cudaLaunchKernelEx(&cfg,attn_epi,reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()),
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
hq,rs,goff);
}

void attn_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t nogate){
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();
dim3 grid(G,Hkv/2);
const int extra=L*1024+L*256+8*32*2*4+(2*B+2)*4;
if(L==1){
const int smem=AD_SL*STAGE_BYTES+extra;
if(B<=AD_L1S){
cudaFuncSetAttribute(attn_l1s,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
attn_l1s<<<grid,NT,smem,stream>>>(p);
}else{
cudaFuncSetAttribute(attn_l1,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
attn_l1<<<grid,NT,smem,stream>>>(p);
}
}else{
TORCH_CHECK(L==8, "q_len must be 1 or 8");
const int smem=S8*STAGE_BYTES+extra;
cudaFuncSetAttribute(attn_main<8,S8,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
attn_main<8,S8,1><<<grid,NT,smem,stream>>>(p);
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(B*L,Hq);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=1;
int Li=(int)L;
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(attn_combine<16,0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(attn_combine<64,0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(attn_combine<16,1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(attn_combine<64,1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
if(B*L<=AD_CWB){
cfg.blockDim=dim3(1024);
if(nogate)cudaLaunchKernelEx(&cfg,attn_combine<64,1>,p,Li);
else cudaLaunchKernelEx(&cfg,attn_combine<64,0>,p,Li);
}else{
cfg.blockDim=dim3(256);
if(nogate)cudaLaunchKernelEx(&cfg,attn_combine<16,1>,p,Li);
else cudaLaunchKernelEx(&cfg,attn_combine<16,0>,p,Li);
}
}
"""
_EXT = None
def _ext():
 global _EXT
 if _EXT is None:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}.{minor}" + ("a" if major == 9 else "")
  saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
  os.environ["TORCH_CUDA_ARCH_LIST"] = arch
  try:
   flags = os.environ.get("AD_FLAGS", "").split()
   tag = hashlib.sha1((CPP_SRC + CUDA_SRC + " ".join(flags)).encode()).hexdigest()[:10]
   _EXT = load_inline(name=f"muse_attn_{major}{minor}_{tag}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
 functions=["attn_forward", "prep_forward", "epi_forward"],
 extra_cuda_cflags=["-O3", "-lineinfo"] + flags)
  finally:
   if saved is None:
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
   else:
    os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _EXT
MINCH = 64
AD_NOGATE = 0
_SCRATCH = {}
_INV_FREQ = {}
def _inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in _INV_FREQ:
  if theta:
   _INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   _INV_FREQ[key] = torch.zeros(32, device=device)
 return _INV_FREQ[key]
def _num_ctas(device, L):
 return (2 if L == 1 else 1) * torch.cuda.get_device_properties(device).multi_processor_count
def _adq8x_wgmma_src():
 pass
 out = []
 for n in (64, 128):
  nd = n // 2
  regs = ",".join(f"%{i}" for i in range(nd))
  outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
  out.append(
 f"AQ_DEV void aq_qk{n}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, int acc) {{\n"
 f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'
 f"}}\n")
 regs = ",".join(f"%{i}" for i in range(36))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(36))
 out.append(
 "AQ_DEV void aq_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 return "".join(out)
_ADQ8X_CPP = r"""
#include <torch/extension.h>
void adq8x_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,
int64_t dbg,torch::Tensor trace,int64_t nogate);
"""
_ADQ8X_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define AQ_DEV __device__ __forceinline__
#define AQ_EPS 1e-5f
#define AQ_L 8
#ifndef ADQ8X_PEN
#define ADQ8X_PEN 1024
#endif
#ifndef ADQ8X_PDL
#define ADQ8X_PDL 1
#endif
#define AQ_TRN 160
#define AQ_TRT 256

struct AQParams{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*part;
float*lse;
__nv_bfloat16*out;
int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;
int pen;
float scale2;
int dbg;
long long*trace;
};

AQ_DEV uint32_t aq_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
AQ_DEV void aq_cp16(uint32_t dst,const void*src,int n){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n): "memory");
}
AQ_DEV void aq_cp16f(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src): "memory");
}
AQ_DEV void aq_cp_arrive(uint32_t bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar): "memory");
}
AQ_DEV void aq_mbar_init(uint32_t bar,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(n): "memory");
}
AQ_DEV void aq_mbar_arrive(uint32_t bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar): "memory");
}
AQ_DEV bool aq_try_wait(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par): "memory");
return ok!=0;
}
AQ_DEV void aq_wait(uint32_t bar,int par){while(!aq_try_wait(bar,par)){}}
AQ_DEV void aq_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
AQ_DEV void aq_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
AQ_DEV void aq_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
AQ_DEV void aq_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>AQ_DEV void aq_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");}
template<int N>AQ_DEV void aq_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}
AQ_DEV void aq_pinp(uint32_t(&x)[4][4]){
#pragma unroll
for(int i=0;i<4;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("" : "+r"(x[i][j])::"memory");
}
AQ_DEV void aq_pinq(uint32_t(&x)[2][4]){
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("" : "+r"(x[i][j])::"memory");
}

AQ_DEV uint64_t aq_desc(uint32_t saddr,uint32_t lbo16){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|(64ull<<32)|(1ull<<62);
}
AQ_DEV void aq_sts128(uint32_t a,uint4 v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w): "memory");
}
AQ_DEV void aq_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v): "memory");}
AQ_DEV float aq_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
AQ_DEV uint32_t aq_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}

AQ_DEV void aq_sincos(float pos,float invf,float*sn,float*cs){
const float ang=__fmul_rn(pos,invf);
const double k=rint((double)ang*0.15915494309189535);
const float r=(float)fma(-k,6.283185307179586,(double)ang);
__sincosf(r,sn,cs);
}


#ifdef ADQ8X_NOWAIT
AQ_DEV void aq_pdl_wait(){}
#else
AQ_DEV void aq_pdl_wait(){asm volatile("griddepcontrol.wait;" ::: "memory");}
#endif
AQ_DEV long long aq_gtime(){long long g;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));return g;}

@@WGMMA@@


AQ_DEV void aq_range(const AQParams&p,int seq,int&n,int&st){
const int tot=seq+AQ_L;
n=p.window?min(tot,p.window+AQ_L-1):tot;
st=tot-n;
}



AQ_DEV void aq_prefix(const AQParams&p,int*offs,int*sst,int*sseq,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
int n=0,st=0,seq=0;
if(b<p.B){seq=p.seq_lens[b];aq_range(p,seq,n,st);}
const int nw=b<p.B?n+p.pen:0;
int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B){offs[b]=carry+x-nw;if(sst){sst[b]=st;sseq[b]=seq;}}
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}

AQ_DEV int aq_chunk(const AQParams&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}

AQ_DEV int aq_row(const int*ptab,int ps,int pos){
if(ps==1)return __ldg(ptab+pos);
return __ldg(ptab+pos/ps)*ps+pos%ps;
}


struct AQCur{int b,ti,nt,sg0,sg1,seq;};

AQ_DEV void aq_cur_set(AQCur&c,const int*offs,const int*sst,const int*sseq,int g0,int g1,int pen){
c.seq=sseq[c.b];
const int st=sst[c.b];
const int rs0=offs[c.b]+pen;
c.sg0=max(g0,rs0)-rs0+st;
c.sg1=min(g1,offs[c.b+1])-rs0+st;
c.nt=(c.sg1-c.sg0+127)/128;
}
AQ_DEV void aq_cur_adv(AQCur&c,int bend,const int*offs,const int*sst,const int*sseq,int g0,int g1,int pen){
c.ti+=1;
while(c.b<bend&&c.ti>=c.nt){
c.ti-=c.nt;
c.b++;
if(c.b<bend)aq_cur_set(c,offs,sst,sseq,g0,g1,pen);
}
}



template<int STG,int PREG,int CREG,int TR,int MODE,int PTD>
__global__ void __launch_bounds__(384,1)adq8x_main(AQParams p){
constexpr int TT=128;
constexpr int SLOT=TT*256;
constexpr int VTH=72*128;
constexpr int VTB=2*VTH;
extern __shared__ uint8_t aq_smem_raw[];

const uint32_t raw0=aq_su32(aq_smem_raw);
uint8_t*smem=aq_smem_raw+(((raw0+1023u)&~1023u)-raw0);
uint8_t*vt=smem+STG*SLOT;
uint64_t*bars=(uint64_t*)(vt+2*VTB);
int*rowbuf=(int*)(bars+2*STG);
int*offs=rowbuf+PTD*128;
int*sst=offs+(p.B+1);
int*sseq=sst+p.B;
const uint32_t ring0=aq_su32(smem),vt0=aq_su32(vt);
const uint32_t full0=aq_su32(bars),empty0=full0+8*STG;

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int hg=blockIdx.y,w=blockIdx.x;
long long*trc=p.trace+(size_t)(blockIdx.y*AQ_TRN+blockIdx.x)*8;
if(TR&&tid==0)trc[0]=aq_gtime();
if(warp==0)aq_prefix(p,offs,sst,sseq,lane);

for(int i=tid*16;i<4*8*128;i+=384*16){
const int buf=i>>10,r=i&1023;
*reinterpret_cast<uint4*>(vt+buf*VTH+64*128+r)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);
}
aq_fence_async();
if(tid==32){
for(int s=0;s<STG;s++){aq_mbar_init(full0+8*s,4*33);aq_mbar_init(empty0+8*s,8);}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
const int N=offs[p.B];
const int chunk=aq_chunk(p,N);
const long long g0l=(long long)w*chunk;
if(g0l>=N)return;
const int g0=(int)g0l,g1=min(N,g0+chunk);
int blo=0;
{
int lo=0,hi=p.B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
blo=lo;
}
int bend=blo;
while(bend<p.B&&offs[bend]+p.pen<g1)bend++;
const int Hkv64=p.Hkv*64;

if(warp<4){

asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PREG));
const int sub=lane&7,r4=lane>>3,kb0=32*warp;


const uint32_t lb0=(kb0+r4)*128+((sub^r4)<<4),lb1=(kb0+r4)*128+((sub^(r4+4))<<4);
const uint8_t*kbase=p.kc+hg*128+sub*16;
const long long vdelta=p.vc-p.kc;
AQCur c;
c.b=blo;c.ti=0;
aq_cur_set(c,offs,sst,sseq,g0,g1,p.pen);


const uint32_t rb0=aq_su32(rowbuf)+(kb0+lane)*4;
auto key_pos=[&](const AQCur&cc)->int{
const int lim=min(cc.seq,cc.sg1);
return max(0,min(cc.sg0+cc.ti*TT+kb0+lane,lim-1));
};
AQCur f=c;
auto issue_rows=[&](int ft){
if(f.b<bend){
const int pos=key_pos(f);
const int*src=p.page_table+(long long)f.b*p.max_pages+(p.ps==1?pos:pos/p.ps);
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(rb0+(ft%PTD)*512), "l"(src): "memory");
aq_cur_adv(f,bend,offs,sst,sseq,g0,g1,p.pen);
}
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
#pragma unroll 1
for(int k=0;k<PTD;k++)issue_rows(k);
float ksc_inv=0.f,vsc_inv=0.f;
long long wsum=0;
int gt=0;
while(c.b<bend){
asm volatile("cp.async.wait_group %0;\n" ::"n"(PTD-1): "memory");
int prow;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(prow): "r"(rb0+(gt%PTD)*512): "memory");
if(p.ps!=1)prow=prow*p.ps+key_pos(c)%p.ps;
const int slot=gt%STG;
long long tw0=0;
if(TR)tw0=clock64();
if(gt>=STG)aq_wait(empty0+8*slot,((gt/STG)-1)&1);
if(TR){wsum+=clock64()-tw0;if(blockIdx.x==0&&blockIdx.y==0&&lane==0&&warp==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+0]=clock64();}
const uint32_t kd=ring0+slot*SLOT,vd=kd+TT*128;
const uint32_t fb=full0+8*slot;
const int tbase=c.sg0+c.ti*TT;
const int ngather=min(c.seq,c.sg1)-tbase;
if constexpr(!(MODE&1)){
if(ngather>=TT){
#pragma unroll
for(int it=0;it<8;it++){
const int row=__shfl_sync(~0u,prow,4*it+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
const uint32_t kl=(it&1?lb1:lb0)+it*512;
aq_cp16f(kd+kl,src);
aq_cp16f(vd+(kl^((((2*warp)+(it>>2))&7)<<4)),src+vdelta);
}
}else{
const int nlo=c.seq-tbase,nhi=c.sg1-tbase;
#pragma unroll
for(int it=0;it<8;it++){
const int tok=kb0+4*it+r4;
const int row=__shfl_sync(~0u,prow,4*it+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
const int n=(tok<ngather)?16:0;
const uint32_t kl=(it&1?lb1:lb0)+it*512;
if(tok<nlo||tok>=nhi){
aq_cp16(kd+kl,src,n);
aq_cp16(vd+(kl^((((2*warp)+(it>>2))&7)<<4)),src+vdelta,n);
}
}
}
}
aq_cp_arrive(fb);
issue_rows(gt+PTD);
if(TR&&blockIdx.x==0&&blockIdx.y==0&&lane==0&&warp==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+1]=clock64();


const int wlo=tbase+kb0,whi=min(c.sg1,wlo+32);
if(whi>c.seq&&wlo<c.seq+AQ_L){
aq_pdl_wait();
const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
#pragma unroll 1
for(int half=0;half<2;half++){
uint2 raw[8];
long long crow[4];
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1,pos=c.seq+j;
raw[k]=make_uint2(0u,0u);
if(pos>=wlo&&pos<whi)
raw[k]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(c.b*AQ_L+j)*p.rs+(p.Hq+isv*p.Hkv+kvh)*64+d0);
}
#pragma unroll
for(int jj=0;jj<4;jj++)crow[jj]=p.cache_loc[c.b*AQ_L+half*4+jj];
ksc_inv=1.f/ *p.k_scale;vsc_inv=1.f/ *p.v_scale;
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1;
const int pos=c.seq+j;
if(pos<wlo||pos>=whi)continue;
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
const float fp=(float)pos;
float s0,c0,s1,c1;
aq_sincos(fp,p.inv_freq[d0>>1],&s0,&c0);
aq_sincos(fp,p.inv_freq[(d0>>1)+1],&s1,&c1);
const float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
const float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
const uint32_t packed=aq_f2_e4m3x2(x0,x1)|(aq_f2_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[k>>1]*Hkv64+kvh*64+d0)=packed;
const int tok=pos-tbase;
aq_sts32((isv?vd:kd)+tok*128+((((hl*4)+(d0>>4))^(tok&7)^(isv?((tok>>4)&7):0))<<4)+(d0&15),packed);
}
}
}
__syncwarp();
if(lane==0)aq_mbar_arrive(fb);
aq_cur_adv(c,bend,offs,sst,sseq,g0,g1,p.pen);
gt++;
}
if(TR&&lane==0&&warp==0){trc[3]=aq_gtime();trc[7]=wsum;}
}else{

asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CREG));
const int h=(warp-4)>>2,wl=(warp-4)&3;
const int g=lane>>2,t=lane&3;
const int tg=lane&7,sel=lane>>3;
const float scale2=p.scale2*(*p.k_scale);
int gt=0;
long long wsum=0;
uint32_t pa[4][4];
float s[64];
float o[36];
#pragma unroll
for(int i=0;i<64;i++)s[i]=0.f;
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;
aq_pin(s);
aq_pinp(pa);
aq_pdl_wait();
for(int b=blo;b<bend;b++){
const int seq=sseq[b],st=sst[b];
const int rs0=offs[b]+p.pen;
const int sg0=max(g0,rs0)-rs0+st;
const int sg1=min(g1,offs[b+1])-rs0+st;
const int nt=(sg1-sg0+TT-1)/TT;

uint32_t qa[2][4];
{
const int qh=hg*16+h*8+g;
#pragma unroll
for(int rr=0;rr<2;rr++){
const int tok=2*wl+rr;
const __nv_bfloat16*src=p.qkv+(long long)(b*AQ_L+tok)*p.rs+qh*64+4*t;
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const uint2 raw=*reinterpret_cast<const uint2*>(src+16*q4);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){
const int d=16*q4+4*t+2*pr;
float sn,cs;
aq_sincos(fp,p.inv_freq[d>>1],&sn,&cs);
const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];
x[4*q4+2*pr]=a0*cs-a1*sn;
x[4*q4+2*pr+1]=a0*sn+a1*cs;
}
}
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=aq_f2_e4m3x2(x[4*q4],x[4*q4+1])|(aq_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);
qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
}
}

const int tA=2*wl,tB=2*wl+1;
const int lo0=p.window?(seq+tA-p.window+1):0,lo1=p.window?(seq+tB-p.window+1):0;
const int hi0=min(seq+tA,sg1-1),hi1=min(seq+tB,sg1-1);
const int lo_max=p.window?(seq+AQ_L-p.window):0;
const int hi_min=min(seq,sg1-1);
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f;
for(int ti=0;ti<nt;ti++,gt++){
const int slot=gt%STG;
const uint32_t vtd=vt0+(gt&1)*VTB+h*VTH;
long long tw0=0;
if(TR)tw0=clock64();
aq_wait(full0+8*slot,(gt/STG)&1);
if(TR){
wsum+=clock64()-tw0;
if(gt==0&&warp==4&&lane==0)trc[1]=aq_gtime();
if(blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+2]=clock64();
}
aq_fence_async();
if constexpr(!(MODE&2)){
aq_pin(s);
aq_wg_fence();
const uint64_t kdesc=aq_desc(ring0+slot*SLOT+h*64,1);
aq_qk128(s,qa[0],kdesc,0);
aq_qk128(s,qa[1],kdesc+2,1);
aq_wg_commit();
}
if constexpr(!(MODE&4)){



const uint32_t vd=ring0+slot*SLOT+TT*128;
const int dq=sel+4*wl;
const uint32_t X=(uint32_t)(((h*4+wl)^tg)<<4);
const uint32_t rb=vd+tg*16*128+4*sel;
uint32_t ow[4][4];
#pragma unroll
for(int tt=0;tt<4;tt++){
uint32_t wv[4];
#pragma unroll
for(int q=0;q<4;q++){
const int j=2*tt+(q&1)+8*(q>>1);
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wv[q]): "r"(rb+j*128+(X^((j&7)<<4))));
}
const uint32_t a=__byte_perm(wv[0],wv[1],0x5140),bb=__byte_perm(wv[0],wv[1],0x7362);
const uint32_t cc2=__byte_perm(wv[2],wv[3],0x5140),dd=__byte_perm(wv[2],wv[3],0x7362);
ow[0][tt]=__byte_perm(a,cc2,0x5410);ow[1][tt]=__byte_perm(a,cc2,0x7632);
ow[2][tt]=__byte_perm(bb,dd,0x5410);ow[3][tt]=__byte_perm(bb,dd,0x7632);
}
#pragma unroll
for(int k=0;k<4;k++){
const int d=4*dq+k;
aq_sts128(vtd+d*128+((tg^(d&7))<<4),make_uint4(ow[k][0],ow[k][1],ow[k][2],ow[k][3]));
}
aq_fence_async();
}
aq_bar(1+h,128);
if constexpr(!(MODE&2)){
aq_wg_wait<0>();
aq_pin(s);
aq_pin(o);
aq_pinp(pa);
aq_pinq(qa);
}
__syncwarp();
if(lane==0)aq_mbar_arrive(empty0+8*slot);
if(TR&&blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+3]=clock64();
if constexpr(!(MODE&2)){

const int tbase=sg0+ti*TT;
const bool need_mask=(tbase<lo_max)||(tbase+TT-1>hi_min);
if(need_mask){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}

float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){
ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));
mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));
}
float mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]));
float mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));

const float cd0=mx0*scale2,cd1=mx1*scale2;
const float mn0=cd0>m0+0.5f?cd0:m0,mn1=cd1>m1+0.5f?cd1:m1;
const float c0=aq_ex2(m0-mn0),c1=aq_ex2(m1-mn1);
m0=mn0;m1=mn1;
const float of0=8.f-mn0,of1=8.f-mn1;
#pragma unroll
for(int ks=0;ks<4;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
pp[q]=aq_ex2(fmaf(s[4*j+e],scale2,(e<2)?of0:of1));
}
pa[ks][0]=aq_f2_e4m3x2(pp[0],pp[1])|(aq_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=aq_f2_e4m3x2(pp[2],pp[3])|(aq_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=aq_f2_e4m3x2(pp[8],pp[9])|(aq_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=aq_f2_e4m3x2(pp[10],pp[11])|(aq_f2_e4m3x2(pp[14],pp[15])<<16);
}
if(__any_sync(~0u,c0!=1.f||c1!=1.f)){
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
if(TR&&blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+4]=clock64();

aq_pin(o);
aq_pinp(pa);
aq_wg_fence();
const uint64_t vdesc=aq_desc(vtd,1);
#pragma unroll
for(int ks=0;ks<4;ks++)aq_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
aq_wg_commit();
}
}
if constexpr(!(MODE&2)){
aq_wg_wait<0>();
aq_pin(o);
aq_pinp(pa);
}

const float l0=o[32],l1=o[34];
const float inv0=l0>0.f?1.f/l0:0.f,inv1=l1>0.f?1.f/l1:0.f;
const int slotp=w+b;
const long long prA=((long long)(hg*p.nslots+slotp)*AQ_L+tA)*16+h*8+g;
const long long prB=((long long)(hg*p.nslots+slotp)*AQ_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);
*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);
}
if(t==0){
p.lse[prA]=l0>0.f?m0+__log2f(l0)-8.f:-INFINITY;
p.lse[prB]=l1>0.f?m1+__log2f(l1)-8.f:-INFINITY;
}
}
if(TR&&warp==4&&lane==0){
uint32_t sm_;asm("mov.u32 %0, %%smid;" : "=r"(sm_));
trc[2]=aq_gtime();trc[4]=sm_;trc[5]=gt;trc[6]=wsum;
}
}
}


template<int SG,int NG>
__global__ void __launch_bounds__(SG*16)adq8x_combine(AQParams p){
constexpr int NTC=SG*16,NWC=NTC/32,CK=5;
__shared__ int offs[1025];
__shared__ float4 sm_o[NWC][16];
__shared__ float sm_l[NWC],sm_m[NWC];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,head=blockIdx.y;
const int b=tkn/AQ_L,tok=tkn%AQ_L,hg=head>>4,hl=head&15;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)aq_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=aq_chunk(p,N);
const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AQ_L+tok)*16+hl;
const long long rstep=(long long)AQ_L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");
uint2 graw;
if constexpr(!NG)graw=*reinterpret_cast<const uint2*>(gsrc);
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=sgp+k*SG;
if(i<ns){
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
lv[k]=p.lse[rbase+i*rstep];
}else{
pv[k]=make_float4(0.f,0.f,0.f,0.f);
lv[k]=-INFINITY;
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?aq_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;lt+=w;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?aq_ex2(m-mn):0.f,w=aq_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
lt=lt*f+w;m=mn;
}
{
const float mo=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo);
const float f=m>-INFINITY?aq_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[tid>>5][ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?aq_ex2(mk-M):0.f;
const float4 v=sm_o[k][ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float sc=*p.v_scale/l;
a.x*=sc;a.y*=sc;a.z*=sc;a.w*=sc;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
if(hh==0){
float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
__nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));
s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));
}
__nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}
}
}


template<int NG>
__global__ void __launch_bounds__(256)adq8x_combine_t(AQParams p){
constexpr int CK=4;
asm volatile("griddepcontrol.launch_dependents;");
__shared__ int offs[1025];
const int tid=threadIdx.x,lane=tid&31,hl=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,hg=blockIdx.y,head=hg*16+hl;
const int b=tkn/AQ_L,tok=tkn%AQ_L;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)aq_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=aq_chunk(p,N);
const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AQ_L+tok)*16+hl;
const long long rstep=(long long)AQ_L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");
uint2 graw;
if constexpr(!NG)graw=*reinterpret_cast<const uint2*>(gsrc);
float lv[CK];
float4 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
if(k<ns){
lv[k]=p.lse[rbase+k*rstep];
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+k*rstep)*64+ln*4);
}else{
lv[k]=-INFINITY;
pv[k]=make_float4(0.f,0.f,0.f,0.f);
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float l=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?aq_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;l+=w;
}
for(int i=CK;i<ns;i++){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?aq_ex2(m-mn):0.f,w=aq_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
l=l*f+w;m=mn;
}
const float sc=*p.v_scale/l;
acc.x*=sc;acc.y*=sc;acc.z*=sc;acc.w*=sc;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));
s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));
}
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}

#define AQ_STG 5
#ifndef AQ_PTD
#define AQ_PTD 4
#endif
#define AQ_PREG 104
#define AQ_CREG 200
template<int STG,int PREG,int CREG,int TR,int MODE>
static void adq8x_launch(const AQParams&p,int G,cudaStream_t stream){
const int smem=1024+STG*128*256+2*2*72*128+2*STG*8+AQ_PTD*512+(3*p.B+1)*4;
static int set=0;
if(set!=smem){
cudaFuncSetAttribute(adq8x_main<STG,PREG,CREG,TR,MODE,AQ_PTD>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
set=smem;
}


cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G,p.Hkv/2);
cfg.blockDim=dim3(384);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=ADQ8X_PDL;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,adq8x_main<STG,PREG,CREG,TR,MODE,AQ_PTD>,p);
}

void adq8x_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,
int64_t dbg,torch::Tensor trace,int64_t nogate){
AQParams p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.pen=B>1?ADQ8X_PEN:0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;
p.trace=reinterpret_cast<long long*>(trace.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();
const int mode=(int)(dbg&7);
#ifdef ADQ8X_DBG
if(dbg&8){
switch(mode){
case 0:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,1,0>(p,(int)G,stream);break;
case 1:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,1,1>(p,(int)G,stream);break;
case 2:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,1,2>(p,(int)G,stream);break;
case 4:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,1,4>(p,(int)G,stream);break;
case 6:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,1,6>(p,(int)G,stream);break;
default:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,1,3>(p,(int)G,stream);break;
}
}else{
switch(mode){
case 0:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,0>(p,(int)G,stream);break;
case 1:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,1>(p,(int)G,stream);break;
case 2:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,2>(p,(int)G,stream);break;
case 4:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,4>(p,(int)G,stream);break;
case 6:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,6>(p,(int)G,stream);break;
default:adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,3>(p,(int)G,stream);break;
}
}
#else
(void)mode;
adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,0>(p,(int)G,stream);
#endif
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(adq8x_combine_t<0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adq8x_combine<64,0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adq8x_combine_t<1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adq8x_combine<64,1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
if(dbg&16)return;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(B*AQ_L,Hq);
const bool wide=B<=2;
cfg.blockDim=dim3(wide?1024:256);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
if(wide){
if(nogate)cudaLaunchKernelEx(&cfg,adq8x_combine<64,1>,p);
else cudaLaunchKernelEx(&cfg,adq8x_combine<64,0>,p);
}else{
cfg.gridDim=dim3(B*AQ_L,Hq/16);
if(nogate)cudaLaunchKernelEx(&cfg,adq8x_combine_t<1>,p);
else cudaLaunchKernelEx(&cfg,adq8x_combine_t<0>,p);
}
}
""".replace("@@WGMMA@@", _adq8x_wgmma_src())
def _adq8x_c_wgmma_src():
 pass
 out = []
 for n in (64, 128):
  nd = n // 2
  regs = ",".join(f"%{i}" for i in range(nd))
  outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
  out.append(
 f"AD8_DEV void ad8_qk{n}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, int acc) {{\n"
 f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'
 f"}}\n")
 regs = ",".join(f"%{i}" for i in range(36))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(36))
 out.append(
 "AD8_DEV void ad8_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 regs = ",".join(f"%{i}" for i in range(32))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(32))
 out.append(
 "AD8_DEV void ad8_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int acc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %37, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{regs}}}, {{%32,%33,%34,%35}}, %36, p, 1, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 return "".join(out)
_ADQ8X_C_CPP = r"""
#include <torch/extension.h>
void adq8x_c_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,
int64_t dbg,torch::Tensor trace);
"""
_ADQ8X_C_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

#define AD8_DEV __device__ __forceinline__
#define AD8_EPS 1e-5f
#define AD8_L 8
#ifndef ADQ8X_PDL
#define ADQ8X_PDL 1
#endif
#ifndef AD8_SUSP
#define AD8_SUSP 20000
#endif
#ifndef AD8_NVT
#define AD8_NVT 2
#endif
#ifndef AD8_LA
#define AD8_LA 3
#endif
#ifndef AD8_PEN
#define AD8_PEN 1024
#endif

struct AD8Params{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*part;
float*lse;
__nv_bfloat16*out;
int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;
int pen;
float scale2;
int dbg;
long long*trace;
};

AD8_DEV uint32_t ad8_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
AD8_DEV void ad8_cp16(uint32_t dst,const void*src,int n){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n): "memory");
}
AD8_DEV void ad8_cp16f(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src): "memory");
}
AD8_DEV void ad8_cp_arrive(uint32_t bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar): "memory");
}
AD8_DEV void ad8_mbar_init(uint32_t bar,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(n): "memory");
}
AD8_DEV void ad8_mbar_arrive(uint32_t bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar): "memory");
}
AD8_DEV bool ad8_try_wait(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par): "memory");
return ok!=0;
}
AD8_DEV void ad8_wait(uint32_t bar,int par){while(!ad8_try_wait(bar,par)){}}


AD8_DEV bool ad8_try_wait_h(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par), "r"(AD8_SUSP): "memory");
return ok!=0;
}
AD8_DEV void ad8_wait_h(uint32_t bar,int par){while(!ad8_try_wait_h(bar,par)){}}

AD8_DEV void ad8_wait_sleep(uint32_t bar,int par){
while(!ad8_try_wait(bar,par))__nanosleep(256);
}
#ifdef ADQ8X_NOWAIT
AD8_DEV void ad8_pdl_wait(){}
#else
AD8_DEV void ad8_pdl_wait(){asm volatile("griddepcontrol.wait;" ::: "memory");}
#endif
AD8_DEV void ad8_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
AD8_DEV void ad8_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
AD8_DEV void ad8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n): "memory");}
AD8_DEV void ad8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
AD8_DEV void ad8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>AD8_DEV void ad8_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");}
template<int N>AD8_DEV void ad8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}
template<int N>AD8_DEV void ad8_pinu(uint32_t(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+r"(x[i])::"memory");
}

AD8_DEV uint64_t ad8_desc(uint32_t saddr,uint32_t lbo16){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|(64ull<<32)|(1ull<<62);
}
AD8_DEV uint4 ad8_lds128(uint32_t a){
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));
return v;
}
AD8_DEV void ad8_sts128(uint32_t a,uint4 v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w): "memory");
}
AD8_DEV void ad8_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v): "memory");}
AD8_DEV float ad8_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}


AD8_DEV float ad8_ex2p(float x){
x=fmaxf(x,-126.f);
const float tt=x+12582912.f;
const float f=x-(tt-12582912.f);
const float pf=fmaf(fmaf(fmaf(5.5504109e-2f,f,2.4022651e-1f),f,6.9314718e-1f),f,1.f);
return __int_as_float(__float_as_int(pf)+(__float_as_int(tt)<<23));
}
AD8_DEV uint32_t ad8_e4m3x2_f16x2(uint32_t v16){
uint32_t r;unsigned short s=(unsigned short)v16;
asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r): "h"(s));return r;
}
AD8_DEV uint32_t ad8_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
AD8_DEV uint32_t ad8_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
AD8_DEV uint32_t ad8_hadd2(uint32_t a,uint32_t b){uint32_t r;asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
AD8_DEV float ad8_h2sum(uint32_t a){
__half2 h=*reinterpret_cast<__half2*>(&a);return __low2float(h)+__high2float(h);
}

AD8_DEV void ad8_sincos(float pos,float invf,float*sn,float*cs){
const float ang=__fmul_rn(pos,invf);
const double k=rint((double)ang*0.15915494309189535);
const float r=(float)fma(-k,6.283185307179586,(double)ang);
__sincosf(r,sn,cs);
}

@@WGMMA@@
#define AD8_TR(k) do { if (TR && (p.dbg & 8) && blockIdx.x == 0 && blockIdx.y == 0 && lane == 0 && gt < 24) p.trace[((warp * 24) + gt) * 8 + (k)] = clock64(); } while (0)

#define AD8_TLB (12 * 24 * 8 + 4096 + 16)
#define AD8_TL(k) do { if (TR && blockIdx.x == 0 && blockIdx.y == 0 && lane == 0) p.trace[AD8_TLB + (k)] = clock64(); } while (0)
#define AD8_GT(k) do { if (TR && lane == 0) { long long g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); p.trace[AD8_TLB + 64 + blockIdx.x * 4 + (k)] = g_; } } while (0)


AD8_DEV void ad8_range(const AD8Params&p,int seq,int&n,int&st){
const int tot=seq+AD8_L;
n=p.window?min(tot,p.window+AD8_L-1):tot;
st=tot-n;
}



AD8_DEV void ad8_prefix(const AD8Params&p,int*offs,int*sst,int*sseq,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
int n=0,st=0,seq=0;
if(b<p.B){seq=p.seq_lens[b];ad8_range(p,seq,n,st);}
const int nw=b<p.B?n+p.pen:0;
int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B){offs[b]=carry+x-nw;if(sst){sst[b]=st;sseq[b]=seq;}}
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}

AD8_DEV int ad8_chunk(const AD8Params&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}

AD8_DEV int ad8_row(const int*ptab,int ps,int pos){
if(ps==1)return __ldg(ptab+pos);
return __ldg(ptab+pos/ps)*ps+pos%ps;
}


struct AD8Cur{int b,ti,nt,sg0,sg1,seq;};

template<int TT>
AD8_DEV void ad8_cur_set(AD8Cur&c,const int*offs,const int*sst,const int*sseq,int g0,int g1,int pen){
c.seq=sseq[c.b];
const int st=sst[c.b];
const int rs0=offs[c.b]+pen;
c.sg0=max(g0,rs0)-rs0+st;
c.sg1=min(g1,offs[c.b+1])-rs0+st;
c.nt=(c.sg1-c.sg0+TT-1)/TT;
}
template<int TT>
AD8_DEV void ad8_cur_adv(AD8Cur&c,int k,int bend,const int*offs,const int*sst,const int*sseq,int g0,int g1,int pen){
c.ti+=k;
while(c.b<bend&&c.ti>=c.nt){
c.ti-=c.nt;
c.b++;
if(c.b<bend)ad8_cur_set<TT>(c,offs,sst,sseq,g0,g1,pen);
}
}

template<int STG,int NVT,int PREG,int CREG,int PN,int TR,int ROLL>
__global__ void __launch_bounds__(384,1)ad8_main(AD8Params p){
constexpr int TT=128,LA=AD8_LA;
constexpr int SLOT=TT*256;
constexpr int VTH=72*128;
constexpr int VTB=2*VTH;
extern __shared__ uint8_t ad8_smem_raw[];

uint8_t*smem=ad8_smem_raw+((1024u-(ad8_su32(ad8_smem_raw)&1023u))&1023u);
uint8_t*ring=smem;
uint8_t*vt=smem+STG*SLOT;
uint64_t*bars=(uint64_t*)(vt+NVT*VTB);
int*offs=(int*)(bars+3*STG+NVT);
int*sst=offs+(p.B+1);
int*sseq=sst+p.B;
int*rowbuf=sseq+p.B;
const uint32_t full0=ad8_su32(bars),empty0=full0+8*STG,vte0=empty0+8*STG,land0=vte0+8*NVT;

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int hg=blockIdx.y,w=blockIdx.x;
if(warp==0){AD8_TL(0);AD8_GT(0);}
if(warp==0)ad8_prefix(p,offs,sst,sseq,lane);


for(int i=tid*16;i<NVT*VTB;i+=384*16){
const uint32_t v=((i%VTH)>=64*128)?0x38383838u:0u;
*reinterpret_cast<uint4*>(vt+i)=make_uint4(v,v,v,v);
}
ad8_fence_async();
if(tid==32){
for(int s=0;s<STG;s++){ad8_mbar_init(full0+8*s,ROLL?1:4);ad8_mbar_init(empty0+8*s,ROLL?9:8);ad8_mbar_init(land0+8*s,ROLL?1:132);}
for(int s=0;s<NVT;s++)ad8_mbar_init(vte0+8*s,8);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
if(warp==4)AD8_TL(1);
const int N=offs[p.B];
const int chunk=ad8_chunk(p,N);
const long long g0l=(long long)w*chunk;
if(g0l>=N)return;
const int g0=(int)g0l,g1=min(N,g0+chunk);
int blo=0;
{
int lo=0,hi=p.B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
blo=lo;
}
int bend=blo;
while(bend<p.B&&offs[bend]+p.pen<g1)bend++;
const int Hkv64=p.Hkv*64;
const uint32_t ring0=ad8_su32(ring),vt0=ad8_su32(vt);

if(warp<4){
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PREG));
if constexpr(ROLL){

float ksc_inv=0.f,vsc_inv=0.f;
if constexpr(!ROLL){ksc_inv=1.f/ *p.k_scale;vsc_inv=1.f/ *p.v_scale;}
const int sub=lane&7,r4=lane>>3;


const uint32_t lb0=r4*128+((sub^r4)<<4),lb1=r4*128+((sub^(r4+4))<<4);
const uint8_t*kbase=p.kc+hg*128+sub*16;
const long long vdelta=p.vc-p.kc;
const int tg=lane&7,sel=lane>>3;
AD8Cur c;
c.b=blo;c.ti=0;
ad8_cur_set<TT>(c,offs,sst,sseq,g0,g1,p.pen);
ad8_cur_adv<TT>(c,warp,bend,offs,sst,sseq,g0,g1,p.pen);
int gt=warp;
int prow[TT/32];
auto load_rows=[&](const AD8Cur&cc,int(&r)[TT/32]){
const int tbase=cc.sg0+cc.ti*TT,lim=min(cc.seq,cc.sg1);
const int*ptab=p.page_table+(long long)cc.b*p.max_pages;
#pragma unroll
for(int i=0;i<TT/32;i++){
const int pos=tbase+32*i+lane;
r[i]=ROLL?ad8_row(ptab,p.ps,max(0,min(pos,lim-1))):(pos<lim?ad8_row(ptab,p.ps,pos):0);
}
};
if(c.b<bend)load_rows(c,prow);
while(c.b<bend){
AD8Cur nc=c;
ad8_cur_adv<TT>(nc,4,bend,offs,sst,sseq,g0,g1,p.pen);
int nrow[TT/32];
if(nc.b<bend)load_rows(nc,nrow);
else{
#pragma unroll
for(int i=0;i<TT/32;i++)nrow[i]=0;
}
const int slot=gt%STG,vj=gt%NVT;
if(gt>=STG)ad8_wait_sleep(empty0+8*slot,((gt/STG)-1)&1);
const uint32_t kd=ring0+slot*SLOT,vd=kd+TT*128;
if(warp==0&&gt==0)AD8_TL(2);
const int tbase=c.sg0+c.ti*TT;
const int ngather=min(c.seq,c.sg1)-tbase;
if constexpr(ROLL){

if(ngather>=TT){
#pragma unroll 1
for(int i=0;i<TT/32;i++){
const int rv=i==0?prow[0]:i==1?prow[1]:i==2?prow[2]:prow[3];
#pragma unroll
for(int q=0;q<8;q++){
const int row=__shfl_sync(~0u,rv,(q<<2)+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
const uint32_t kl=(q&1?lb1:lb0)+i*4096+q*512;
ad8_cp16f(kd+kl,src);
ad8_cp16f(vd+(kl^((((2*i)+(q>>2))&7)<<4)),src+vdelta);
}
}
}else{
const int nlo=c.seq-tbase,nhi=c.sg1-tbase;
#pragma unroll 1
for(int i=0;i<TT/32;i++){
const int rv=i==0?prow[0]:i==1?prow[1]:i==2?prow[2]:prow[3];
#pragma unroll
for(int q=0;q<8;q++){
const int it=8*i+q;
const int tok=it*4+r4;
const int row=__shfl_sync(~0u,rv,(q<<2)+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
const int n=(tok<ngather)?16:0;
const uint32_t kl=(q&1?lb1:lb0)+i*4096+q*512;
if(tok<nlo||tok>=nhi){
ad8_cp16(kd+kl,src,n);
ad8_cp16(vd+(kl^((((2*i)+(q>>2))&7)<<4)),src+vdelta,n);
}
}
}
}
}else{
if(ngather>=TT){
#pragma unroll
for(int it=0;it<TT/4;it++){
const int row=__shfl_sync(~0u,prow[it>>3],((it&7)<<2)+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
const uint32_t kl=(it&1?lb1:lb0)+it*512;
ad8_cp16f(kd+kl,src);
ad8_cp16f(vd+(kl^(((it>>2)&7)<<4)),src+vdelta);
}
}else{
const int nlo=c.seq-tbase,nhi=c.sg1-tbase;
#pragma unroll
for(int it=0;it<TT/4;it++){
const int tok=it*4+r4;
const int row=__shfl_sync(~0u,prow[it>>3],((it&7)<<2)+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
const int n=(tok<ngather)?16:0;
const uint32_t kl=(it&1?lb1:lb0)+it*512;
if(tok<nlo||tok>=nhi){
ad8_cp16(kd+kl,src,n);
ad8_cp16(vd+(kl^(((it>>2)&7)<<4)),src+vdelta,n);
}
}
}
}


if(c.sg1>c.seq&&tbase+TT>c.seq){
ad8_pdl_wait();
const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
#pragma unroll 1
for(int half=0;half<2;half++){
uint2 raw[8];
long long crow[4];
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1,pos=c.seq+j;
raw[k]=make_uint2(0u,0u);
if(pos>=tbase&&pos<tbase+TT&&pos<c.sg1)
raw[k]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(c.b*AD8_L+j)*p.rs+(p.Hq+isv*p.Hkv+kvh)*64+d0);
}
#pragma unroll
for(int jj=0;jj<4;jj++)crow[jj]=p.cache_loc[c.b*AD8_L+half*4+jj];
if constexpr(ROLL){ksc_inv=1.f/ *p.k_scale;vsc_inv=1.f/ *p.v_scale;}
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1;
const int pos=c.seq+j;
if(pos<tbase||pos>=tbase+TT||pos>=c.sg1)continue;
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AD8_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
const float fp=(float)pos;
float s0,c0,s1,c1;
ad8_sincos(fp,p.inv_freq[d0>>1],&s0,&c0);
ad8_sincos(fp,p.inv_freq[(d0>>1)+1],&s1,&c1);
const float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
const float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
const uint32_t packed=ad8_f2_e4m3x2(x0,x1)|(ad8_f2_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[k>>1]*Hkv64+kvh*64+d0)=packed;
const int tok=pos-tbase;
ad8_sts32((isv?vd:kd)+tok*128+((((hl*4)+(d0>>4))^(tok&7)^(isv?((tok>>4)&7):0))<<4)+(d0&15),packed);
}
}
}
if(warp==0&&gt==0)AD8_TL(3);
asm volatile("cp.async.wait_all;\n" ::: "memory");
__syncwarp();
if(warp==0&&gt==0)AD8_TL(4);


if(gt>=NVT)ad8_wait_sleep(vte0+8*vj,((gt/NVT)-1)&1);
const uint32_t vtd=vt0+vj*VTB;
if constexpr(ROLL){
#pragma unroll 1
for(int u=0;u<8;u++){
const int hh=u>>2,m=u&3,dq=sel+4*m;
const uint32_t X=(uint32_t)(((hh*4+m)^tg)<<4);
const uint32_t rb=vd+tg*16*128+4*sel;
uint32_t ow[4][4];
#pragma unroll
for(int tt=0;tt<4;tt++){
uint32_t wv[4];
#pragma unroll
for(int q=0;q<4;q++){
const int j=2*tt+(q&1)+8*(q>>1);
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wv[q]): "r"(rb+j*128+(X^((j&7)<<4))));
}
const uint32_t a=__byte_perm(wv[0],wv[1],0x5140),bb=__byte_perm(wv[0],wv[1],0x7362);
const uint32_t cc2=__byte_perm(wv[2],wv[3],0x5140),dd=__byte_perm(wv[2],wv[3],0x7362);
ow[0][tt]=__byte_perm(a,cc2,0x5410);ow[1][tt]=__byte_perm(a,cc2,0x7632);
ow[2][tt]=__byte_perm(bb,dd,0x5410);ow[3][tt]=__byte_perm(bb,dd,0x7632);
}
#pragma unroll
for(int k=0;k<4;k++){
const int d=4*dq+k;
ad8_sts128(vtd+hh*VTH+d*128+((tg^(d&7))<<4),make_uint4(ow[k][0],ow[k][1],ow[k][2],ow[k][3]));
}
}
}else{
#pragma unroll
for(int u=0;u<8;u++){
const int hh=u>>2,m=u&3,dq=sel+4*m;
const uint32_t X=(uint32_t)(((hh*4+m)^tg)<<4);
const uint32_t rb=vd+tg*16*128+4*sel;
uint32_t ow[4][4];
#pragma unroll
for(int tt=0;tt<4;tt++){
uint32_t wv[4];
#pragma unroll
for(int q=0;q<4;q++){
const int j=2*tt+(q&1)+8*(q>>1);
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wv[q]): "r"(rb+j*128+(X^((j&7)<<4))));
}
const uint32_t a=__byte_perm(wv[0],wv[1],0x5140),bb=__byte_perm(wv[0],wv[1],0x7362);
const uint32_t cc2=__byte_perm(wv[2],wv[3],0x5140),dd=__byte_perm(wv[2],wv[3],0x7362);
ow[0][tt]=__byte_perm(a,cc2,0x5410);ow[1][tt]=__byte_perm(a,cc2,0x7632);
ow[2][tt]=__byte_perm(bb,dd,0x5410);ow[3][tt]=__byte_perm(bb,dd,0x7632);
}
#pragma unroll
for(int k=0;k<4;k++){
const int d=4*dq+k;
ad8_sts128(vtd+hh*VTH+d*128+((tg^(d&7))<<4),make_uint4(ow[k][0],ow[k][1],ow[k][2],ow[k][3]));
}
}
}
__syncwarp();
if(warp==0&&gt==0)AD8_TL(5);
if(lane==0){ad8_mbar_arrive(empty0+8*slot);ad8_mbar_arrive(full0+8*slot);}
c=nc;
#pragma unroll
for(int i=0;i<TT/32;i++)prow[i]=nrow[i];
gt+=4;
}
}else{




const int sub=lane&7,r4=lane>>3,q0=32*warp;
const uint8_t*kbase=p.kc+hg*128+sub*16;
const long long vdelta=p.vc-p.kc;
const int tg=lane&7,sel=lane>>3;
float ksc_inv=0.f,vsc_inv=0.f;
int ntiles=0;
for(int b=blo;b<bend;b++){
const int rs0=offs[b]+p.pen;
ntiles+=(min(g1,offs[b+1])-max(g0,rs0)+TT-1)/TT;
}



const uint32_t rowl=ad8_su32(rowbuf)+(q0+lane)*4;
auto clamp_pos=[&](const AD8Cur&cc)->int{
return max(0,min(cc.sg0+cc.ti*TT+q0+lane,min(cc.seq,cc.sg1)-1));
};
auto prefetch_row=[&](const AD8Cur&cc,int k){
const int pos=clamp_pos(cc);
const int*src=p.page_table+(long long)min(cc.b,p.B-1)*p.max_pages+(p.ps==1?pos:pos/p.ps);
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(rowl+(k&3)*512), "l"(src): "memory");
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
AD8Cur gc;
gc.b=blo;gc.ti=0;


gc.nt=0;gc.sg0=0;gc.sg1=1;gc.seq=1;
if(blo<bend){ad8_cur_set<TT>(gc,offs,sst,sseq,g0,g1,p.pen);ad8_cur_adv<TT>(gc,0,bend,offs,sst,sseq,g0,g1,p.pen);}
AD8Cur pc=gc;
#pragma unroll 1
for(int k=0;k<4;k++){prefetch_row(pc,k);ad8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,g0,g1,p.pen);}
int gti=0;
for(int t=-LA;t<ntiles;t++){



if(t>=0&&gti<ntiles&&min(gc.seq,gc.sg1)-(gc.sg0+gc.ti*TT)>=q0+32){
const int slotG=gti%STG,slotT=t%STG,vj=t%NVT;
if(gti>=STG)ad8_wait_sleep(empty0+8*slotG,((gti/STG)-1)&1);
asm volatile("cp.async.wait_group 3;\n" ::: "memory");
uint32_t e;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(e): "r"(rowl+(gti&3)*512): "memory");
const int rA=p.ps==1?(int)e:(int)e*p.ps+clamp_pos(gc)%p.ps;
ad8_wait_h(land0+8*slotT,(t/STG)&1);
if(t>=NVT)ad8_wait_sleep(vte0+8*vj,((t/NVT)-1)&1);
const uint32_t kd=ring0+slotG*SLOT,vd=kd+TT*128;
uint32_t lb0,lb1,tgx;
asm volatile("mov.b32 %0, %1;" : "=r"(lb0): "r"((uint32_t)((q0+r4)*128+((sub^r4)<<4))));
asm volatile("mov.b32 %0, %1;" : "=r"(lb1): "r"((uint32_t)((q0+r4)*128+((sub^(r4+4))<<4))));
asm volatile("mov.b32 %0, %1;" : "=r"(tgx): "r"((uint32_t)tg<<4));
const uint32_t vx0=(uint32_t)(((2*warp)&7)<<4),vx1=(uint32_t)(((2*warp+1)&7)<<4);
const uint32_t kb0=kd+lb0,kb1=kd+lb1;
const uint32_t vb00=vd+(lb0^vx0),vb10=vd+(lb1^vx0),vb01=vd+(lb0^vx1),vb11=vd+(lb1^vx1);
const uint32_t vdT=ring0+slotT*SLOT+TT*128,vtd=vt0+vj*VTB;
const int hh=warp>>1;
#pragma unroll
for(int uu=0;uu<2;uu++){
const int m=2*(warp&1)+uu,dq=sel+4*m;
const uint32_t X=(uint32_t)((hh*4+m)<<4)^tgx;
const uint32_t rb=vdT+tg*16*128+4*sel;
uint32_t ow[4][4];
#pragma unroll
for(int tt=0;tt<4;tt++){
uint32_t wv[4];
#pragma unroll
for(int q=0;q<4;q++){
const int j=2*tt+(q&1)+8*(q>>1);
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wv[q]): "r"(rb+j*128+(X^((j&7)<<4))));
}
{
const int it=4*uu+tt;
const int row=__shfl_sync(~0u,rA,it*4+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
ad8_cp16f((it&1?kb1:kb0)+it*512,src);
ad8_cp16f((it&1?(it>>2?vb11:vb10):(it>>2?vb01:vb00))+it*512,src+vdelta);
}
const uint32_t a=__byte_perm(wv[0],wv[1],0x5140),bb=__byte_perm(wv[0],wv[1],0x7362);
const uint32_t cc2=__byte_perm(wv[2],wv[3],0x5140),dd=__byte_perm(wv[2],wv[3],0x7362);
ow[0][tt]=__byte_perm(a,cc2,0x5410);ow[1][tt]=__byte_perm(a,cc2,0x7632);
ow[2][tt]=__byte_perm(bb,dd,0x5410);ow[3][tt]=__byte_perm(bb,dd,0x7632);
}
#pragma unroll
for(int k=0;k<4;k++){
const int d=4*dq+k;
ad8_sts128(vtd+hh*VTH+d*128+(tgx^((d&7)<<4)),make_uint4(ow[k][0],ow[k][1],ow[k][2],ow[k][3]));
}
}
ad8_cp_arrive(land0+8*slotG);
ad8_fence_async();
__syncwarp();
if(lane==0){ad8_mbar_arrive(land0+8*slotG);ad8_mbar_arrive(full0+8*slotT);}
prefetch_row(pc,gti);
ad8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,g0,g1,p.pen);
ad8_cur_adv<TT>(gc,1,bend,offs,sst,sseq,g0,g1,p.pen);
gti++;
continue;
}
if(gti<ntiles){

const int slot=gti%STG;
if(gti>=STG)ad8_wait_sleep(empty0+8*slot,((gti/STG)-1)&1);
if(warp==0&&gti==0)AD8_TL(2);
const uint32_t kd=ring0+slot*SLOT,vd=kd+TT*128,ldl=land0+8*slot;
int rA;
{
asm volatile("cp.async.wait_group 3;\n" ::: "memory");
uint32_t e;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(e): "r"(rowl+(gti&3)*512): "memory");
rA=p.ps==1?(int)e:(int)e*p.ps+clamp_pos(gc)%p.ps;
}
const int tbase=gc.sg0+gc.ti*TT;
const int ngather=min(gc.seq,gc.sg1)-tbase;



uint32_t lb0,lb1;
asm volatile("mov.b32 %0, %1;" : "=r"(lb0): "r"((uint32_t)((q0+r4)*128+((sub^r4)<<4))));
asm volatile("mov.b32 %0, %1;" : "=r"(lb1): "r"((uint32_t)((q0+r4)*128+((sub^(r4+4))<<4))));
const uint32_t vx0=(uint32_t)(((2*warp)&7)<<4),vx1=(uint32_t)(((2*warp+1)&7)<<4);
const uint32_t kb0=kd+lb0,kb1=kd+lb1;
const uint32_t vb00=vd+(lb0^vx0),vb10=vd+(lb1^vx0),vb01=vd+(lb0^vx1),vb11=vd+(lb1^vx1);
if(ngather>=q0+32){
#pragma unroll
for(int it=0;it<8;it++){
const int row=__shfl_sync(~0u,rA,it*4+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
ad8_cp16f((it&1?kb1:kb0)+it*512,src);
ad8_cp16f((it&1?(it>>2?vb11:vb10):(it>>2?vb01:vb00))+it*512,src+vdelta);
}
}else{
const int nlo=gc.seq-tbase,nhi=gc.sg1-tbase;
#pragma unroll
for(int it=0;it<8;it++){
const int tok=q0+it*4+r4;
const int row=__shfl_sync(~0u,rA,it*4+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
if(tok<nlo||tok>=nhi){
const int n=(tok<ngather)?16:0;
ad8_cp16((it&1?kb1:kb0)+it*512,src,n);
ad8_cp16((it&1?(it>>2?vb11:vb10):(it>>2?vb01:vb00))+it*512,src+vdelta,n);
}
}
}
ad8_cp_arrive(ldl);


const int wlo=tbase+q0,whi=tbase+q0+32;
if(gc.sg1>gc.seq&&whi>gc.seq&&wlo<gc.sg1){
ad8_pdl_wait();
const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
#pragma unroll 1
for(int half=0;half<2;half++){
uint2 raw[8];
long long crow[4];
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1,pos=gc.seq+j;
raw[k]=make_uint2(0u,0u);
if(pos>=wlo&&pos<whi&&pos<gc.sg1)
raw[k]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(gc.b*AD8_L+j)*p.rs+(p.Hq+isv*p.Hkv+kvh)*64+d0);
}
#pragma unroll
for(int jj=0;jj<4;jj++)crow[jj]=p.cache_loc[gc.b*AD8_L+half*4+jj];
ksc_inv=1.f/ *p.k_scale;vsc_inv=1.f/ *p.v_scale;
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1;
const int pos=gc.seq+j;
if(pos<wlo||pos>=whi||pos>=gc.sg1)continue;
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AD8_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
const float fp=(float)pos;
float s0,c0,s1,c1;
ad8_sincos(fp,p.inv_freq[d0>>1],&s0,&c0);
ad8_sincos(fp,p.inv_freq[(d0>>1)+1],&s1,&c1);
const float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
const float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
const uint32_t packed=ad8_f2_e4m3x2(x0,x1)|(ad8_f2_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[k>>1]*Hkv64+kvh*64+d0)=packed;
const int tok=pos-tbase;
ad8_sts32((isv?vd:kd)+tok*128+((((hl*4)+(d0>>4))^(tok&7)^(isv?((tok>>4)&7):0))<<4)+(d0&15),packed);
}
}
ad8_fence_async();
}
__syncwarp();
if(warp==0&&gti==0)AD8_TL(3);
if(lane==0)ad8_mbar_arrive(ldl);
prefetch_row(pc,gti);
ad8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,g0,g1,p.pen);
ad8_cur_adv<TT>(gc,1,bend,offs,sst,sseq,g0,g1,p.pen);
gti++;
}
if(t>=0){


const int slot=t%STG,vj=t%NVT;
ad8_wait_h(land0+8*slot,(t/STG)&1);
if(warp==0&&t==0)AD8_TL(4);
if(t>=NVT)ad8_wait_sleep(vte0+8*vj,((t/NVT)-1)&1);
const uint32_t vd=ring0+slot*SLOT+TT*128,vtd=vt0+vj*VTB;
const int hh=warp>>1;

uint32_t tgx;
asm volatile("mov.b32 %0, %1;" : "=r"(tgx): "r"((uint32_t)tg<<4));
#pragma unroll
for(int uu=0;uu<2;uu++){
const int m=2*(warp&1)+uu,dq=sel+4*m;
const uint32_t X=(uint32_t)((hh*4+m)<<4)^tgx;
const uint32_t rb=vd+tg*16*128+4*sel;
uint32_t ow[4][4];
#pragma unroll
for(int tt=0;tt<4;tt++){
uint32_t wv[4];
#pragma unroll
for(int q=0;q<4;q++){
const int j=2*tt+(q&1)+8*(q>>1);
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wv[q]): "r"(rb+j*128+(X^((j&7)<<4))));
}
const uint32_t a=__byte_perm(wv[0],wv[1],0x5140),bb=__byte_perm(wv[0],wv[1],0x7362);
const uint32_t cc2=__byte_perm(wv[2],wv[3],0x5140),dd=__byte_perm(wv[2],wv[3],0x7362);
ow[0][tt]=__byte_perm(a,cc2,0x5410);ow[1][tt]=__byte_perm(a,cc2,0x7632);
ow[2][tt]=__byte_perm(bb,dd,0x5410);ow[3][tt]=__byte_perm(bb,dd,0x7632);
}
#pragma unroll
for(int k=0;k<4;k++){
const int d=4*dq+k;
ad8_sts128(vtd+hh*VTH+d*128+(tgx^((d&7)<<4)),make_uint4(ow[k][0],ow[k][1],ow[k][2],ow[k][3]));
}
}
ad8_fence_async();
__syncwarp();
if(warp==0&&t==0)AD8_TL(5);
if(lane==0)ad8_mbar_arrive(full0+8*slot);
}
}
}
}else{

asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CREG));
const int h=(warp-4)>>2,wl=(warp-4)&3;
const int g=lane>>2,t=lane&3;
const float scale2=p.scale2*(*p.k_scale);
int gt=0;
uint32_t pa[4][4];
uint64_t vdesc=ad8_desc(vt0+h*VTH,1);
if(h==1)ad8_bar_arrive(4,256);
ad8_pdl_wait();
for(int b=blo;b<bend;b++){
const int seq=sseq[b],st=sst[b];
const int rs0=offs[b]+p.pen;
const int sg0=max(g0,rs0)-rs0+st;
const int sg1=min(g1,offs[b+1])-rs0+st;
const int nt=(sg1-sg0+TT-1)/TT;

uint32_t qa[2][4];
{
const int qh=hg*16+h*8+g;
#pragma unroll
for(int rr=0;rr<2;rr++){
const int tok=2*wl+rr;
const __nv_bfloat16*src=p.qkv+(long long)(b*AD8_L+tok)*p.rs+qh*64+4*t;
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const uint2 raw=*reinterpret_cast<const uint2*>(src+16*q4);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+AD8_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){
const int d=16*q4+4*t+2*pr;
float sn,cs;
ad8_sincos(fp,p.inv_freq[d>>1],&sn,&cs);
const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];
x[4*q4+2*pr]=a0*cs-a1*sn;
x[4*q4+2*pr+1]=a0*sn+a1*cs;
}
}
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=ad8_f2_e4m3x2(x[4*q4],x[4*q4+1])|(ad8_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);
qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
}
}
if(warp==4&&b==blo)AD8_TL(6);

const int tA=2*wl,tB=2*wl+1;
const int lo0=p.window?(seq+tA-p.window+1):0,lo1=p.window?(seq+tB-p.window+1):0;
const int hi0=min(seq+tA,sg1-1),hi1=min(seq+tB,sg1-1);
const int lo_max=p.window?(seq+AD8_L-p.window):0;
const int hi_min=min(seq,sg1-1);

float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f;
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;
float s[64];
for(int ti=0;ti<nt;ti++,gt++){
const int slot=gt%STG;
AD8_TR(0);
ad8_wait_h(full0+8*slot,(gt/STG)&1);
AD8_TR(1);
if(warp==4&&gt==0)AD8_TL(7);
ad8_fence_async();

ad8_bar(4+h,256);
AD8_TR(2);
ad8_pin(o);
ad8_wg_fence();
const uint64_t kdesc=ad8_desc(ring0+slot*SLOT+h*64,1);
ad8_qk128(s,qa[0],kdesc,0);
ad8_qk128(s,qa[1],kdesc+2,1);
#pragma unroll
for(int ks=0;ks<4;ks++)ad8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
ad8_wg_commit();
AD8_TR(3);
AD8_TR(4);
ad8_wg_wait<0>();
AD8_TR(5);
ad8_pin(s);
ad8_pin(o);
ad8_bar_arrive(4+(h^1),256);
__syncwarp();
if(lane==0){
ad8_mbar_arrive(empty0+8*slot);
if(ti>0)ad8_mbar_arrive(vte0+8*((gt-1)%NVT));
}

const int tbase=sg0+ti*TT;
const bool need_mask=(tbase<lo_max)||(tbase+TT-1>hi_min);
if(need_mask){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}

float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){
ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));
mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));
}
float mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]));
float mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));

const float cd0=mx0*scale2,cd1=mx1*scale2;
const float mn0=cd0>m0+0.5f?cd0:m0,mn1=cd1>m1+0.5f?cd1:m1;
const float c0=ad8_ex2(m0-mn0),c1=ad8_ex2(m1-mn1);
m0=mn0;m1=mn1;
const float of0=8.f-mn0,of1=8.f-mn1;
#pragma unroll
for(int ks=0;ks<4;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
const float xv=fmaf(s[4*j+e],scale2,(e<2)?of0:of1);
pp[q]=((q&3)*4+(q>>2))<PN?ad8_ex2p(xv):ad8_ex2(xv);
}
pa[ks][0]=ad8_f2_e4m3x2(pp[0],pp[1])|(ad8_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=ad8_f2_e4m3x2(pp[2],pp[3])|(ad8_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=ad8_f2_e4m3x2(pp[8],pp[9])|(ad8_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=ad8_f2_e4m3x2(pp[10],pp[11])|(ad8_f2_e4m3x2(pp[14],pp[15])<<16);
}
if(__any_sync(~0u,c0!=1.f||c1!=1.f)){
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
vdesc=ad8_desc(vt0+(gt%NVT)*VTB+h*VTH,1);
AD8_TR(6);
}

ad8_bar(4+h,256);
ad8_pin(o);
ad8_wg_fence();
#pragma unroll
for(int ks=0;ks<4;ks++)ad8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
ad8_wg_commit();
if(!(h==1&&b==bend-1))ad8_bar_arrive(4+(h^1),256);
ad8_wg_wait<0>();
ad8_pin(o);
__syncwarp();
if(lane==0)ad8_mbar_arrive(vte0+8*((gt-1)%NVT));
if(warp==4&&b==bend-1)AD8_TL(8);

const float l0=o[32],l1=o[34];
const float inv0=l0>0.f?1.f/l0:0.f,inv1=l1>0.f?1.f/l1:0.f;
const int slotp=w+b;
const long long prA=((long long)(hg*p.nslots+slotp)*AD8_L+tA)*16+h*8+g;
const long long prB=((long long)(hg*p.nslots+slotp)*AD8_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);
*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);
}
if(t==0){
p.lse[prA]=l0>0.f?m0+__log2f(l0)-8.f:-INFINITY;
p.lse[prB]=l1>0.f?m1+__log2f(l1)-8.f:-INFINITY;
}
}
if(warp==4){AD8_TL(9);AD8_GT(1);if(TR&&lane==0){uint32_t sm_;asm("mov.u32 %0, %%smid;" : "=r"(sm_));p.trace[AD8_TLB+64+blockIdx.x*4+2]=sm_;p.trace[AD8_TLB+64+blockIdx.x*4+3]=gt;}}
}
}



template<int SG>
__global__ void __launch_bounds__(SG*16)ad8_combine(AD8Params p){


constexpr int NTC=SG*16,NWC=NTC/32,CK=5;
__shared__ int offs[1025];
__shared__ float4 sm_o[NWC][16];
__shared__ float sm_l[NWC],sm_m[NWC];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,head=blockIdx.y;
const int b=tkn/AD8_L,tok=tkn%AD8_L,hg=head>>4,hl=head&15;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)ad8_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=ad8_chunk(p,N);
const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AD8_L+tok)*16+hl;
const long long rstep=(long long)AD8_L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");
uint2 graw=*reinterpret_cast<const uint2*>(gsrc);
if((p.dbg&8)&&blockIdx.x==0&&blockIdx.y==0&&threadIdx.x==0){long long g_;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_));p.trace[AD8_TLB+32]=g_;}
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=sgp+k*SG;
if(i<ns){
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
lv[k]=p.lse[rbase+i*rstep];
}else{
pv[k]=make_float4(0.f,0.f,0.f,0.f);
lv[k]=-INFINITY;
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?ad8_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;lt+=w;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?ad8_ex2(m-mn):0.f,w=ad8_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
lt=lt*f+w;m=mn;
}
{
const float mo=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo);
const float f=m>-INFINITY?ad8_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[tid>>5][ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?ad8_ex2(mk-M):0.f;
const float4 v=sm_o[k][ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float sc=*p.v_scale/l;
a.x*=sc;a.y*=sc;a.z*=sc;a.w*=sc;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AD8_EPS);
if(hh==0){
__nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
__nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}
}
}



__global__ void __launch_bounds__(256)ad8_combine_t(AD8Params p){
constexpr int CK=4;
asm volatile("griddepcontrol.launch_dependents;");
__shared__ int offs[1025];
const int tid=threadIdx.x,lane=tid&31,hl=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,hg=blockIdx.y,head=hg*16+hl;
const int b=tkn/AD8_L,tok=tkn%AD8_L;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)ad8_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=ad8_chunk(p,N);
const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AD8_L+tok)*16+hl;
const long long rstep=(long long)AD8_L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");
const uint2 graw=*reinterpret_cast<const uint2*>(gsrc);
if((p.dbg&8)&&blockIdx.x==0&&blockIdx.y==0&&threadIdx.x==0){long long g_;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_));p.trace[AD8_TLB+32]=g_;}
float lv[CK];
float4 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
if(k<ns){
lv[k]=p.lse[rbase+k*rstep];
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+k*rstep)*64+ln*4);
}else{
lv[k]=-INFINITY;
pv[k]=make_float4(0.f,0.f,0.f,0.f);
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float l=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?ad8_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;l+=w;
}
for(int i=CK;i<ns;i++){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?ad8_ex2(m-mn):0.f,w=ad8_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
l=l*f+w;m=mn;
}
const float sc=*p.v_scale/l;
acc.x*=sc;acc.y*=sc;acc.z*=sc;acc.w*=sc;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AD8_EPS);
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}


__global__ void __launch_bounds__(256)ad8_combine_n(AD8Params p){
asm volatile("griddepcontrol.launch_dependents;");
__shared__ int offs[1025];
__shared__ float sw[2048];
__shared__ float sred[8];
__shared__ float4 sm_o[16][16];
__shared__ float sm_l[16];
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,head=blockIdx.y;
const int b=tkn/AD8_L,tok=tkn%AD8_L,hg=head>>4,hl=head&15;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
asm volatile("griddepcontrol.wait;" ::: "memory");
const uint2 graw=*reinterpret_cast<const uint2*>(gsrc);
if(tid<32)ad8_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=ad8_chunk(p,N);
const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AD8_L+tok)*16+hl;
const long long rstep=(long long)AD8_L*16;
float mx=-INFINITY;
for(int i=tid;i<ns;i+=256){const float v=p.lse[rbase+i*rstep];sw[i]=v;mx=fmaxf(mx,v);}
#pragma unroll
for(int o=16;o>0;o>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,o));
if(lane==0)sred[tid>>5]=mx;
__syncthreads();
float M=sred[0];
#pragma unroll
for(int k=1;k<8;k++)M=fmaxf(M,sred[k]);
__syncthreads();
for(int i=tid;i<ns;i+=256)sw[i]=ad8_ex2(sw[i]-M);
__syncthreads();
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll 4
for(int i=sgp;i<ns;i+=16){
const float wgt=sw[i];
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
acc.x+=ov.x*wgt;acc.y+=ov.y*wgt;acc.z+=ov.z*wgt;acc.w+=ov.w*wgt;lt+=wgt;
}
sm_o[sgp][ln]=acc;
if(ln==0)sm_l[sgp]=lt;
__syncthreads();
if(sgp==0){
float4 a=make_float4(0.f,0.f,0.f,0.f);
float l=0.f;
#pragma unroll
for(int k=0;k<16;k++){
const float4 v=sm_o[k][ln];
a.x+=v.x;a.y+=v.y;a.z+=v.z;a.w+=v.w;l+=sm_l[k];
}
const float sc=*p.v_scale/l;
a.x*=sc;a.y*=sc;a.z*=sc;a.w*=sc;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(0xffffu,ss,1);ss+=__shfl_xor_sync(0xffffu,ss,2);
ss+=__shfl_xor_sync(0xffffu,ss,4);ss+=__shfl_xor_sync(0xffffu,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AD8_EPS);
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}
}

template<int STG,int NVT,int PREG,int CREG,int PN,int TR,int ROLL>
static void ad8_launch(const AD8Params&p,int G,cudaStream_t stream){
const int smem=1024+STG*128*256+NVT*2*72*128+(3*STG+NVT)*8+(3*p.B+1)*4+4*128*4;
static int set=0;
if(set!=smem){
cudaFuncSetAttribute(ad8_main<STG,NVT,PREG,CREG,PN,TR,ROLL>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
set=smem;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G,p.Hkv/2);
cfg.blockDim=dim3(384);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=ADQ8X_PDL;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,ad8_main<STG,NVT,PREG,CREG,PN,TR,ROLL>,p);
}

void adq8x_c_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,
int64_t dbg,torch::Tensor trace){
AD8Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.pen=B>1?AD8_PEN:0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;
p.trace=reinterpret_cast<long long*>(trace.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();


ad8_launch<5,AD8_NVT,80,208,0,0,0>(p,(int)G,stream);
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(ad8_combine_n,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(ad8_combine_t,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(ad8_combine<64>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(B*AD8_L,Hq);
const bool wide=B<=2;
cfg.blockDim=dim3(wide?1024:256);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
if(dbg&16)return;
if(wide)cudaLaunchKernelEx(&cfg,ad8_combine<64>,p);
else{
cfg.gridDim=dim3(B*AD8_L,Hq/16);
cudaLaunchKernelEx(&cfg,ad8_combine_t,p);
}
}
""".replace("@@WGMMA@@", _adq8x_c_wgmma_src())
_ADQ8X_EXT = None
ADQ8X_FLAGS = os.environ.get("ADQ8X_FLAGS", "")
def _adq8x_ext():
 global _ADQ8X_EXT
 if _ADQ8X_EXT is None:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}.{minor}" + ("a" if major == 9 else "")
  saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
  os.environ["TORCH_CUDA_ARCH_LIST"] = arch
  try:
   tag = hashlib.sha1((_ADQ8X_CPP + _ADQ8X_C_CPP + _ADQ8X_CUDA + _ADQ8X_C_CUDA + ADQ8X_FLAGS).encode()).hexdigest()[:10]
   flags = ["-O3", "-lineinfo"] + ADQ8X_FLAGS.split()
   if os.environ.get("ADQ8X_PTXAS_V"):
    flags.append("-Xptxas=-v")
   _ADQ8X_EXT = load_inline(name=f"adq8x_attn_{major}{minor}_{tag}", cpp_sources=_ADQ8X_CPP + _ADQ8X_C_CPP,
 cuda_sources=_ADQ8X_CUDA + _ADQ8X_C_CUDA,
 functions=["adq8x_forward", "adq8x_c_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("ADQ8X_VERBOSE")))
  finally:
   if saved is None:
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
   else:
    os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _ADQ8X_EXT
ADQ8X_MINCH = 64
ADQ8X_SMALL_B = int(os.environ.get("ADQ8X_SMALL_B", "4"))
_ADQ8X_SCRATCH = {}
_ADQ8X_INV_FREQ = {}
def _adq8x_inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in _ADQ8X_INV_FREQ:
  if theta:
   _ADQ8X_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   _ADQ8X_INV_FREQ[key] = torch.zeros(32, device=device)
 return _ADQ8X_INV_FREQ[key]
def adq8x_supported(cfg):
 return (cfg["q_len"] == 8 and not cfg["window"] and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
 and cfg["batch"] <= 1000)
def adq8x_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None, variant=None, dbg=0, trace=None, nogate=0):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert L == 8 and cfg["head_dim"] == 64 and hq == 8 * hkv and hkv % 2 == 0
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 key = (str(dev), B, hq, hkv)
 sc = _ADQ8X_SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.empty((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  sc = _ADQ8X_SCRATCH[key] = (part, lse, nslots)
 part, lse, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 small = B <= ADQ8X_SMALL_B or cfg["window"]
 assert small or not nogate, "AD_NOGATE: ad8c (B > ADQ8X_SMALL_B) has no no-gate mode"
 fwd = _adq8x_ext().adq8x_forward if small else _adq8x_ext().adq8x_c_forward
 fwd(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, _adq8x_inv_freq(theta, dev), part, lse, out, B, hq, hkv, cfg["page_size"],
 cfg["window"], 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]),
 G, ADQ8X_MINCH, nslots, 0 if variant is None else variant, dbg,
 part if trace is None else trace, *((int(nogate),) if small else ()))
 return out
def _adbw8_wgmma_src():
 pass
 out = []
 for n in (64, 128):
  nd = n // 2
  regs = ",".join(f"%{i}" for i in range(nd))
  outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
  out.append(
 f"ADBW8_DEV void adbw8_qk{n}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, int acc) {{\n"
 f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'
 f"}}\n")
 regs = ",".join(f"%{i}" for i in range(36))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(36))
 out.append(
 "ADBW8_DEV void adbw8_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 regs = ",".join(f"%{i}" for i in range(32))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(32))
 out.append(
 "ADBW8_DEV void adbw8_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int acc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %37, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{regs}}}, {{%32,%33,%34,%35}}, %36, p, 1, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 return "".join(out)
_ADBW_CPP = r"""
#include <torch/extension.h>
void adbw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor cnt,torch::Tensor out,
int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t bmul,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t nogate);
void adbw_set_dbg(torch::Tensor d);
void adbw8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,
int64_t dbg,torch::Tensor trace);
"""
_ADBW_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define ADBW_NP 4
#define ADBW_NC 8
#ifndef ADBW_NH
#define ADBW_NH 4
#endif
#define ADBW_NT ((ADBW_NP + ADBW_NC + ADBW_NH) * 32)
#define ADBW_T 64
#define ADBW_SB (ADBW_T * 256)
#ifndef ADBW_S
#define ADBW_S 8
#endif
#ifndef ADBW_CAP
#define ADBW_CAP 20480
#endif
#ifndef ADBW_HMIN
#define ADBW_HMIN 2048
#endif
#ifndef ADBW_SORTMIN
#define ADBW_SORTMIN 2048
#endif
#define ADBW_MAXP 2
#ifndef ADBW_NBK
#define ADBW_NBK 16
#endif
#define ADBW_NSB (ADBW_MAXP * ADBW_NBK)
#define ADBW_TMPB (((ADBW_CAP / 4 + 8) * 16 + 127) / 128 * 128)
#define ADBW_EPS 1e-5f
#ifndef ADBW_TAU
#define ADBW_TAU 8.f
#endif
#ifndef ADBW_NOCOMP
#define ADBW_NOCOMP 0
#endif
#ifndef ADBW_FB
#define ADBW_FB 10
#endif
#ifndef ADBW_VSE
#define ADBW_VSE 1
#endif
#ifndef ADBW_GPRE
#define ADBW_GPRE 1
#endif
#ifndef ADBW_PRED
#define ADBW_PRED 0

#endif
#ifndef ADBW_PFIRST
#define ADBW_PFIRST 1
#endif
#ifndef ADBW_NTPF
#define ADBW_NTPF 1
#endif
#ifndef ADBW_QPF
#define ADBW_QPF 0
#endif
#ifndef ADBW_SBAT
#define ADBW_SBAT 1
#endif
#ifndef ADBW_EZ
#define ADBW_EZ 1
#endif
#ifndef ADBW_QEARLY
#define ADBW_QEARLY 1
#endif
#ifndef ADBW_PF
#define ADBW_PF 1
#endif
#ifndef ADBW_NOWAIT
#define ADBW_NOWAIT 0
#endif
#if ADBW_NOWAIT
#define ADBW_GDC_WAIT() do {} while (0)
#else
#define ADBW_GDC_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif

struct AdbwP{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
float*part;
float*lse;
int*cnt;
__nv_bfloat16*out;
int B,L,Hq,Hkv,ps,max_pages,rs,G,minch,nslots;
uint32_t bmul;
float scale2;
long long*dbg;
};

#define ADBW_DEV __device__ __forceinline__
#ifndef ADBW_DBG
#define ADBW_DBG 0
#endif
#if ADBW_DBG
#define ADBW_STAMP(cond, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (k)] = t_; } } while (0)
#else
#define ADBW_STAMP(cond, k) do {} while (0)
#endif
ADBW_DEV uint32_t adbw_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
ADBW_DEV void adbw_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n): "memory");}
ADBW_DEV void adbw_mbar_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b): "memory");}
ADBW_DEV bool adbw_mbar_try(uint32_t b,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(b), "r"(par): "memory");
return ok!=0;
}
ADBW_DEV void adbw_mbar_wait(uint32_t b,int par){while(!adbw_mbar_try(b,par)){}}
#if ADBW_DBG
#define ADBW_WAITACC(acc, call) do { const long long c0_ = clock64(); call; acc += clock64() - c0_; } while (0)
#else
#define ADBW_WAITACC(acc, call) call
#endif
ADBW_DEV void adbw_cp16(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src): "memory");
}
ADBW_DEV void adbw_cp16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(dst), "l"(src): "memory");
}


ADBW_DEV void adbw_cpkv(uint32_t kd,uint64_t ks,uint32_t vd,uint64_t vs,int r){
asm volatile("{\n .reg .pred q, z;\n setp.ge.s32 q, %4, -1;\n setp.lt.s32 z, %4, 0;\n"
" @q cp.async.cg.shared.global [%0], [%1], 16, z;\n"
" @q cp.async.cg.shared.global [%2], [%3], 16, z;\n}\n"
:: "r"(kd), "l"(ks), "r"(vd), "l"(vs), "r"(r): "memory");
}

ADBW_DEV void adbw_cpkv2(uint32_t kd,uint64_t ks,uint32_t vd,uint64_t vs,int r){
asm volatile("{\n .reg .pred q, z;\n setp.ge.s32 q, %4, 0;\n setp.eq.s32 z, %4, -1;\n"
" @q cp.async.cg.shared.global [%0], [%1], 16;\n"
" @q cp.async.cg.shared.global [%2], [%3], 16;\n"
" @z cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
" @z cp.async.cg.shared.global [%2], [%3], 16, 0;\n}\n"
:: "r"(kd), "l"(ks), "r"(vd), "l"(vs), "r"(r): "memory");
}

ADBW_DEV void adbw_pf2(const uint8_t*k,const uint8_t*v){
asm volatile("prefetch.global.L2 [%0];" :: "l"(k));asm volatile("prefetch.global.L2 [%0];" :: "l"(v));
}
ADBW_DEV uint64_t adbw_madw(uint32_t a,uint32_t b,uint64_t c){
uint64_t d;asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(d): "r"(a), "r"(b), "l"(c));return d;
}
ADBW_DEV void adbw_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b): "memory");}
ADBW_DEV void adbw_bar(int id,int n){asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n): "memory");}
ADBW_DEV uint4 adbw_lds128(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));return v;
}
ADBW_DEV uint2 adbw_lds64(uint32_t a){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y): "r"(a));return v;
}
ADBW_DEV void adbw_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v): "memory");}

ADBW_DEV float4 adbw_ldr4(const float*q){
float4 v;
asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w): "l"(q));
return v;
}
ADBW_DEV uint2 adbw_ldr2u(const void*q){
uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y): "l"(q));return v;
}
ADBW_DEV float adbw_ldr(const float*q){
float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v): "l"(q));return v;
}
ADBW_DEV float adbw_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
ADBW_DEV uint32_t adbw_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}

ADBW_DEV void adbw_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
ADBW_DEV void adbw_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
ADBW_DEV uint32_t adbw_movt(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y): "r"(x));return y;
}
ADBW_DEV uint32_t adbw_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
__device__ __noinline__ int adbw_row_slow(const int*ptab,int ps,int pos){
return __ldg(ptab+pos/ps)*ps+pos%ps;
}
ADBW_DEV int adbw_row(const int*ptab,int ps,int pos){
if(ps==1)return __ldg(ptab+pos);
return adbw_row_slow(ptab,ps,pos);
}

__device__ __noinline__ void adbw_ptload_slow(const int*page_table,int max_pages,int ps,uint32_t tmp_u,int nvt,
int nv0,int b1,int no0,int no1,int pa0,int pa1,int tid){
for(int v=tid;v<nvt;v+=ADBW_NT){
const int pc=v>=nv0,vv=v-(pc?nv0:0);
const int*ptab=page_table+(long long)(b1+pc)*max_pages;
int r4[4];
#pragma unroll
for(int e=0;e<4;e++){const int i=(pc?pa1:pa0)+4*vv+e;r4[e]=4*vv+e<(pc?no1:no0)?__ldg(ptab+i/ps)*ps+i%ps:0;}
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(tmp_u+16*v), "r"(r4[0]), "r"(r4[1]), "r"(r4[2]), "r"(r4[3]): "memory");
}
}

ADBW_DEV void adbw_prefix(const AdbwP&p,int*offs,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
const int n=b<p.B?p.seq_lens[b]+p.L:0;
int x=n;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B)offs[b]=carry+x-n;
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}
#ifndef ADBW_XK
#define ADBW_XK 900
#endif



ADBW_DEV void adbw_wsplit(const AdbwP&p,int N,int&X,int&C){


X=min(ADBW_XK,N/(p.G*4));
const long long W=(long long)N+(long long)X*p.B;
int c=(int)((W+p.G-1)/p.G);
c=(c+15)&~15;
C=max(p.minch,c);
}

ADBW_DEV int adbw_winv(const int*offs,int B,int X,long long x){
int lo=0,hi=B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if((long long)offs[mid]+(long long)X*mid<=x)lo=mid;else hi=mid-1;}
const long long g=x-(long long)X*lo;
return(int)min(g,(long long)offs[lo+1]);
}
ADBW_DEV int adbw_chunk(const AdbwP&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}


ADBW_DEV int adbw_find(const int*offs,int B,int x){
int lo=0,hi=B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=x)lo=mid;else hi=mid-1;}
return lo;
}

struct AdbwChunk{int b,gs,ge,kind;};
ADBW_DEV bool adbw_next(AdbwChunk&c,const int*offs,int g1,int u1,int u2){
const int gs=c.ge;
if(gs>=g1)return false;
while(offs[c.b+1]<=gs)c.b++;
int ge=min(g1,offs[c.b+1]);
if(gs<u1){ge=min(ge,u1);c.kind=0;}
else if(gs<u2){ge=min(ge,u2);c.kind=1;}
else c.kind=0;
c.gs=gs;c.ge=ge;
return true;
}

template<int NG>
__global__ void __launch_bounds__(ADBW_NT,1)adbw_l1(AdbwP p){
extern __shared__ __align__(1024)uint8_t adbw_smem[];
uint8_t*ring=adbw_smem;
int*srow=(int*)(adbw_smem+ADBW_S*ADBW_SB);
float*mrg=(float*)(srow+ADBW_CAP);
float*mlb=mrg+6*8*64;
int*hist=(int*)(mlb+8*8*2);
uint64_t*bars=(uint64_t*)(hist+2*ADBW_NSB);
int*offs=(int*)(bars+2*ADBW_S+2);

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
ADBW_STAMP(tid==0,0);
#if ADBW_DBG
if(tid==0){uint32_t sm_;asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*16+15]=sm_;}
#endif
const int hg=blockIdx.y,w=blockIdx.x;
const uint32_t full0=adbw_su32(bars),empty0=full0+8*ADBW_S,ptb=full0+16*ADBW_S;
if(warp==0)adbw_prefix(p,offs,lane);
#if ADBW_EZ
else{

uint16_t*cz=reinterpret_cast<uint16_t*>(adbw_smem+ADBW_TMPB);
#pragma unroll 8
for(int q=0;q<ADBW_NSB;q++)cz[q*ADBW_NT+tid]=0;
}
#endif
if(tid==32){
for(int s=0;s<ADBW_S;s++){adbw_mbar_init(full0+8*s,33);adbw_mbar_init(empty0+8*s,ADBW_NC);}
adbw_mbar_init(ptb,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
ADBW_STAMP(tid==0,1);
const int N=offs[p.B];
int X,C;
adbw_wsplit(p,N,X,C);
const int g0=adbw_winv(offs,p.B,X,(long long)w*C),g1=adbw_winv(offs,p.B,X,(long long)(w+1)*C);
if(g0>=g1)return;
const int blo=adbw_find(offs,p.B,g0);
int u1=g1,u2=g1;
if(g1-g0>=ADBW_SORTMIN){
u1=g0;
const int b1=adbw_find(offs,p.B,u1);
u2=min(min(g1,u1+ADBW_CAP),offs[min(p.B,b1+ADBW_MAXP)]);
}
const int Hkv64=p.Hkv*64;
const uint32_t ring_u=adbw_su32(ring);
const float ksc=*p.k_scale;
#if ADBW_VSE
const float vsc0=*p.v_scale;
#endif
const float sc=p.scale2*ksc;

uint4 qe0=make_uint4(0,0,0,0),qe1=qe0;
bool qe_ok=false;







if(u1<u2){
const int b1=blo;
int no_[2],npc_[2],pa_[2],seq_[2],lead_[2],nv_[2];
const int*vb_[2];
#pragma unroll
for(int pc=0;pc<2;pc++){
const int b=b1+pc;
const bool has=pc==0||(b<p.B&&offs[b]<u2);
const int a=has?max(u1,offs[b]):u2;
npc_[pc]=has?min(u2,offs[b+1])-a:0;
pa_[pc]=has?a-offs[b]:0;
seq_[pc]=has?offs[b+1]-offs[b]-p.L:0;
no_[pc]=max(0,min(npc_[pc],seq_[pc]-pa_[pc]));
const int*src=p.page_table+(long long)(has?b:0)*p.max_pages+pa_[pc];
lead_[pc]=p.ps==1?(int)((reinterpret_cast<uintptr_t>(src)>>2)&3):0;
vb_[pc]=src-lead_[pc];
nv_[pc]=no_[pc]>0?(no_[pc]+lead_[pc]+3)>>2:0;
}
const int nv0=nv_[0],nvt=nv0+nv_[1];
const uint32_t tmp_u=ring_u;
uint16_t*cnt=reinterpret_cast<uint16_t*>(adbw_smem+ADBW_TMPB);
#if ADBW_EZ
if(warp==0){
#pragma unroll 8
for(int q=0;q<ADBW_NSB;q++)cnt[q*ADBW_NT+tid]=0;
}
#else
#pragma unroll 8
for(int q=0;q<ADBW_NSB;q++)cnt[q*ADBW_NT+tid]=0;
#endif
const int J=(nvt+ADBW_NT-1)/ADBW_NT;

if(p.ps==1){
#pragma unroll 1
for(int gq=0;gq<4;gq++){
for(int j=(J*gq)>>2;j<(J*(gq+1))>>2;j++){
const int v=tid+j*ADBW_NT;
if(v<nvt){
const int*src=v<nv0?vb_[0]+4*v:vb_[1]+4*(v-nv0);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(tmp_u+16*v), "l"(src): "memory");
}
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
}else{
adbw_ptload_slow(p.page_table,p.max_pages,p.ps,tmp_u,nvt,nv0,b1,no_[0],no_[1],pa_[0],pa_[1],tid);
}
const uint32_t bmul=p.bmul;

auto hist4=[&](int jlo,int jhi){
for(int j=jlo;j<jhi;j++){
const int v=tid+j*ADBW_NT;
if(v>=nvt)break;
const int pc=v>=nv0,vv=v-(pc?nv0:0);
const int i0=4*vv-(pc?lead_[1]:lead_[0]),no=pc?no_[1]:no_[0];
const uint4 x=adbw_lds128(tmp_u+16*v);
const uint32_t xr[4]={x.x,x.y,x.z,x.w};
#if ADBW_SBAT

int sbv[4],cv[4];
bool ok[4];
#pragma unroll
for(int e=0;e<4;e++){
ok[e]=i0+e>=0&&i0+e<no;
sbv[e]=(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1))*ADBW_NT+tid;
cv[e]=ok[e]?cnt[sbv[e]]:0;
}
#pragma unroll
for(int e=0;e<4;e++){
int d=1;
#pragma unroll
for(int f=0;f<e;f++)d+=(ok[f]&&sbv[f]==sbv[e])?1:0;
if(ok[e])cnt[sbv[e]]=(uint16_t)(cv[e]+d);
}
#else
#pragma unroll
for(int e=0;e<4;e++){
if(i0+e>=0&&i0+e<no){
const int sb=pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1);
cnt[sb*ADBW_NT+tid]+=1;
}
}
#endif
}
};

#pragma unroll 1
for(int gq=0;gq<4;gq++){
if(gq==0)asm volatile("cp.async.wait_group 3;" ::: "memory");
else if(gq==1)asm volatile("cp.async.wait_group 2;" ::: "memory");
else if(gq==2)asm volatile("cp.async.wait_group 1;" ::: "memory");
else asm volatile("cp.async.wait_group 0;" ::: "memory");
hist4((J*gq)>>2,(J*(gq+1))>>2);
}
ADBW_STAMP(tid==0,3);
__syncthreads();
ADBW_STAMP(tid==0,4);

{
constexpr int NW=ADBW_NT/32;
for(int bk=warp;bk<ADBW_NSB;bk+=NW){
uint16_t*cb=cnt+bk*ADBW_NT+lane;
int c[NW],tot=0;
#pragma unroll
for(int q=0;q<NW;q++){c[q]=cb[q*32];tot+=c[q];}
int x=tot;
#pragma unroll
for(int o2=1;o2<32;o2<<=1){const int y=__shfl_up_sync(~0u,x,o2);if(lane>=o2)x+=y;}
int run=x-tot;
#pragma unroll
for(int q=0;q<NW;q++){cb[q*32]=(uint16_t)run;run+=c[q];}
if(lane==31)hist[bk]=x;
}
__syncthreads();
if(warp==0){
const int tot=lane<ADBW_NSB?hist[lane]:0;
int x=tot;
#pragma unroll
for(int o2=1;o2<32;o2<<=1){const int y=__shfl_up_sync(~0u,x,o2);if(lane>=o2)x+=y;}

if(lane<ADBW_NSB)hist[ADBW_NSB+lane]=x-tot+(lane>=ADBW_NBK?npc_[0]-no_[0]:0);
}
__syncthreads();
}
ADBW_STAMP(tid==0,8);
#if ADBW_QEARLY
if(warp>=ADBW_NP&&warp<ADBW_NP+ADBW_NC){

ADBW_GDC_WAIT();
const int cw_=warp-ADBW_NP;
const __nv_bfloat16*src=p.qkv+(long long)(blo*p.L)*p.rs+(hg*16+(cw_&1)*8+(lane>>2))*64+16*(lane&3);
qe0=*reinterpret_cast<const uint4*>(src);qe1=*reinterpret_cast<const uint4*>(src+8);
qe_ok=true;
}
#endif

for(int j=0;j<J;j++){
const int v=tid+j*ADBW_NT;
if(v>=nvt)break;
const int pc=v>=nv0,vv=v-(pc?nv0:0);
const int i0=4*vv-(pc?lead_[1]:lead_[0]),no=pc?no_[1]:no_[0];
const uint4 x=adbw_lds128(tmp_u+16*v);
const uint32_t xr[4]={x.x,x.y,x.z,x.w};
#if ADBW_SBAT
int sbk[4],cv[4],bs[4];
bool ok[4];
#pragma unroll
for(int e=0;e<4;e++){
ok[e]=i0+e>=0&&i0+e<no;
sbk[e]=pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1);
cv[e]=ok[e]?cnt[sbk[e]*ADBW_NT+tid]:0;
bs[e]=hist[ADBW_NSB+sbk[e]];
}
#pragma unroll
for(int e=0;e<4;e++){
int at=cv[e];
#pragma unroll
for(int f=0;f<e;f++)at+=(ok[f]&&sbk[f]==sbk[e])?1:0;
#if ADBW_PF

if(ok[e]&&sbk[e]==0)adbw_pf2(p.kc+(long long)xr[e]*Hkv64+hg*128,p.vc+(long long)xr[e]*Hkv64+hg*128);
#endif
if(ok[e]){
srow[bs[e]+at]=(int)xr[e];
cnt[sbk[e]*ADBW_NT+tid]=(uint16_t)(at+1);
}
}
#else
#pragma unroll
for(int e=0;e<4;e++){
if(i0+e>=0&&i0+e<no){
const int sb=pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1);
const int at=cnt[sb*ADBW_NT+tid];
cnt[sb*ADBW_NT+tid]=(uint16_t)(at+1);
srow[hist[ADBW_NSB+sb]+at]=(int)xr[e];
}
}
#endif
}
#pragma unroll
for(int pc=0;pc<2;pc++){
const int k0=pc?npc_[0]:0;
for(int i=no_[pc]+tid;i<npc_[pc];i+=ADBW_NT)srow[k0+i]=-2-(pa_[pc]+i-seq_[pc]);
}
__syncthreads();
ADBW_STAMP(tid==0,5);
}

auto adbw_producer=[&](){

const int sub=lane&7,tk=lane>>3;
#if ADBW_VSE
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc0;
#else
const float ksc_inv=1.f/ksc,vsc_inv=1.f/ *p.v_scale;
#endif
const uint8_t*kgb=p.kc+hg*128+sub*16;
const uint8_t*vgb=p.vc+hg*128+sub*16;
#if ADBW_PRED


const uint32_t koffl=tk*128+((sub^((tk&1)<<2))<<4);
const uint32_t voffe=ADBW_T*128+tk*128+((sub^((tk>>1)<<1))<<4);
const uint32_t voffo=ADBW_T*128+tk*128+((sub^((2+(tk>>1))<<1))<<4);
const uint64_t kgu=reinterpret_cast<uint64_t>(kgb),vgu=reinterpret_cast<uint64_t>(vgb);
#endif
AdbwChunk c;c.b=blo;c.ge=g0;
int gt=0;
long long pwait=0;
while(adbw_next(c,offs,g1,u1,u2)){
const int b=c.b,len=c.ge-c.gs,pos0=c.gs-offs[b];
const int seq=offs[b+1]-offs[b]-p.L;
const int nnew=max(0,(c.ge-offs[b])-max(pos0,seq)),nold=len-nnew;
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int*sl=srow+(c.gs-u1);
const int nt=(len+ADBW_T-1)/ADBW_T;
for(int ti=0;ti<nt;ti++,gt++){
if((gt%ADBW_NP)!=warp)continue;

int r01[2];
#pragma unroll
for(int hh=0;hh<2;hh++){
const int e=ti*ADBW_T+32*hh+lane;
int r=-1;
if(e<len){
if(c.kind==1)r=sl[e];
else if(e<nold)r=adbw_row(ptab,p.ps,pos0+e);
else r=-2-(pos0+e-seq);
}
r01[hh]=r;
}
const int slot=gt%ADBW_S;
#if ADBW_NTPF



const bool hasnew=ti*ADBW_T+ADBW_T>nold&&nnew>0;
uint2 nraw0=make_uint2(0,0),nraw1=make_uint2(0,0);
long long ncrow=0;
int ntok=0;
if(hasnew){
ADBW_GDC_WAIT();
ntok=max(ti*ADBW_T,nold)-ti*ADBW_T;
const int j=-2-__shfl_sync(~0u,(ntok>>5)?r01[1]:r01[0],ntok&31);
const int d0=(lane&15)*4,kvh=hg*2+(lane>>4);
const __nv_bfloat16*src=p.qkv+(long long)(b*p.L+j)*p.rs+(p.Hq+kvh)*64+d0;
nraw0=*reinterpret_cast<const uint2*>(src);
nraw1=*reinterpret_cast<const uint2*>(src+p.Hkv*64);
ncrow=p.cache_loc[b*p.L+j];
}
#endif
if(gt>=ADBW_S)ADBW_WAITACC(pwait,adbw_mbar_wait(empty0+8*slot,((gt/ADBW_S)-1)&1));
const uint32_t kd=ring_u+slot*ADBW_SB,vd=kd+ADBW_T*128;
#if ADBW_PRED
{
const uint32_t kb=kd+koffl,vbe=kd+voffe,vbo=kd+voffo;
#pragma unroll
for(int it=0;it<ADBW_T/4;it++){
const int r=__shfl_sync(~0u,r01[it>>3],((it&7)<<2)+tk);
const uint32_t rr=(uint32_t)max(r,0);
#if ADBW_PRED == 2
adbw_cpkv2(kb+it*512,adbw_madw(rr,(uint32_t)Hkv64,kgu),((it&1)?vbo:vbe)+it*512,
adbw_madw(rr,(uint32_t)Hkv64,vgu),r);
#else
adbw_cpkv(kb+it*512,adbw_madw(rr,(uint32_t)Hkv64,kgu),((it&1)?vbo:vbe)+it*512,
adbw_madw(rr,(uint32_t)Hkv64,vgu),r);
#endif
}
}
#else
#pragma unroll
for(int it=0;it<ADBW_T/4;it++){
const int tok=it*4+tk;
const int r=__shfl_sync(~0u,r01[it>>3],((it&7)<<2)+tk);
const uint32_t ko=kd+tok*128+((sub^((tok&1)<<2))<<4);
const uint32_t vo=vd+tok*128+((sub^(((tok>>1)&3)<<1))<<4);
if(r>=0){
const long long go=(long long)r*Hkv64;
adbw_cp16(ko,kgb+go);
adbw_cp16(vo,vgb+go);
}else if(r==-1){
adbw_cp16z(ko,p.kc);
adbw_cp16z(vo,p.vc);
}
}
#endif
adbw_cp_arrive(full0+8*slot);
#if ADBW_NTPF
if(hasnew){
const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
#pragma unroll
for(int isv=0;isv<2;isv++){
const uint2 raw=isv?nraw1:nraw0;
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS)*ksc_inv;
x0*=r;x1*=r;x2*=r;x3*=r;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
const uint32_t packed=adbw_f2_e4m3x2(x0,x1)|(adbw_f2_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+ncrow*Hkv64+kvh*64+d0)=packed;
const int ch=hl*4+(d0>>4);
const int swz=isv?(((ntok>>1)&3)<<1):((ntok&1)<<2);
adbw_sts32((isv?vd:kd)+ntok*128+((ch^swz)<<4)+(d0&15),packed);
}
}
#else
if(ti*ADBW_T+ADBW_T>nold&&nnew>0){

ADBW_GDC_WAIT();
const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
for(int e=max(ti*ADBW_T,nold);e<min(len,ti*ADBW_T+ADBW_T);e++){
const int tok=e-ti*ADBW_T;
const int j=-2-__shfl_sync(~0u,(tok>>5)?r01[1]:r01[0],tok&31);
#pragma unroll
for(int isv=0;isv<2;isv++){
const __nv_bfloat16*src=p.qkv+(long long)(b*p.L+j)*p.rs+(p.Hq+isv*p.Hkv+kvh)*64+d0;
const uint2 raw=*reinterpret_cast<const uint2*>(src);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS)*ksc_inv;
x0*=r;x1*=r;x2*=r;x3*=r;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
const uint32_t packed=adbw_f2_e4m3x2(x0,x1)|(adbw_f2_e4m3x2(x2,x3)<<16);
const long long crow=p.cache_loc[b*p.L+j];
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow*Hkv64+kvh*64+d0)=packed;
const int ch=hl*4+(d0>>4);
const int swz=isv?(((tok>>1)&3)<<1):((tok&1)<<2);
adbw_sts32((isv?vd:kd)+tok*128+((ch^swz)<<4)+(d0&15),packed);
}
}
}
#endif
__syncwarp();
if(lane==0)adbw_mbar_arrive(full0+8*slot);
ADBW_STAMP(lane==0&&gt==0,6);
}
}
ADBW_STAMP(lane==0&&warp==0,10);
if(ADBW_DBG&&lane==0&&warp==0)p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*16+11]=pwait;
};
auto adbw_consumer=[&](){

const int cw=warp-ADBW_NP,h=cw&1,kq=cw>>1;
const int g=lane>>2,t=lane&3;
uint4 qr0=qe0,qr1=qe1;
if(!qe_ok){
ADBW_GDC_WAIT();
const __nv_bfloat16*src=p.qkv+(long long)(blo*p.L)*p.rs+(hg*16+h*8+g)*64+16*t;
qr0=*reinterpret_cast<const uint4*>(src);qr1=*reinterpret_cast<const uint4*>(src+8);
}
uint32_t qf[8];
float o[4][4];
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f,nm0=0.f,nm1=0.f;
const float thr_add=ADBW_TAU/sc;
const int k0=kq*16;
const int kswz=((h*4+t)^((g&1)<<2))<<4;
const int tA=k0+2*t;
const int voff=(((h*4+(g>>1))^((t&3)<<1))<<4)+((g&1)<<3);
AdbwChunk c;c.b=blo;c.ge=g0;
int gt=0;
long long cwait=0;
while(adbw_next(c,offs,g1,u1,u2)){
const int b=c.b,len=c.ge-c.gs;
const int nt=(len+ADBW_T-1)/ADBW_T;
if(c.gs==max(g0,offs[b])){

uint4 r0=qr0,r1=qr1;
#if !ADBW_QPF
if(b!=blo){
const __nv_bfloat16*src=p.qkv+(long long)(b*p.L)*p.rs+(hg*16+h*8+g)*64+16*t;
r0=*reinterpret_cast<const uint4*>(src);r1=*reinterpret_cast<const uint4*>(src+8);
}
#endif
const uint32_t wv[8]={r0.x,r0.y,r0.z,r0.w,r1.x,r1.y,r1.z,r1.w};
float x[16];
#pragma unroll
for(int i=0;i<8;i++){
const __nv_bfloat162 v2=*reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
x[2*i]=__low2float(v2);x[2*i+1]=__high2float(v2);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS);
#pragma unroll
for(int i=0;i<4;i++){
const uint32_t pk=adbw_f2_e4m3x2(x[4*i]*r,x[4*i+1]*r)|(adbw_f2_e4m3x2(x[4*i+2]*r,x[4*i+3]*r)<<16);
adbw_cvt2(pk,qf[2*i],qf[2*i+1]);
}
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
m0=m1=-1e30f;l0=l1=0.f;nm0=nm1=1e30f*sc;
}
for(int ti=0;ti<nt;ti++,gt++){
const int slot=gt%ADBW_S;
ADBW_WAITACC(cwait,adbw_mbar_wait(full0+8*slot,(gt/ADBW_S)&1));
if(ADBW_NOCOMP){__syncwarp();if(lane==0)adbw_mbar_arrive(empty0+8*slot);continue;}
const uint32_t Ks=ring_u+slot*ADBW_SB,Vs=Ks+ADBW_T*128;

float sa[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=adbw_lds128(Ks+(k0+g)*128+kswz);
const uint4 kb=adbw_lds128(Ks+(k0+8+g)*128+kswz);
uint32_t a0[4],a1[4],a2[4],a3[4];
adbw_cvt2(ka.x,a0[0],a0[2]);adbw_cvt2(kb.x,a0[1],a0[3]);
adbw_cvt2(ka.y,a1[0],a1[2]);adbw_cvt2(kb.y,a1[1],a1[3]);
adbw_cvt2(ka.z,a2[0],a2[2]);adbw_cvt2(kb.z,a2[1],a2[3]);
adbw_cvt2(ka.w,a3[0],a3[2]);adbw_cvt2(kb.w,a3[1],a3[3]);
float s2[4]={0.f,0.f,0.f,0.f};
adbw_mma16(sa,a0,qf[0],qf[1]);
adbw_mma16(s2,a1,qf[2],qf[3]);
adbw_mma16(sa,a2,qf[4],qf[5]);
adbw_mma16(s2,a3,qf[6],qf[7]);
sa[0]+=s2[0];sa[1]+=s2[1];sa[2]+=s2[2];sa[3]+=s2[3];
}
const int nval=len-ti*ADBW_T;
if(nval<ADBW_T){
if(k0+g>=nval){sa[0]=-INFINITY;sa[1]=-INFINITY;}
if(k0+8+g>=nval){sa[2]=-INFINITY;sa[3]=-INFINITY;}
}
if(__any_sync(~0u,fmaxf(sa[0],sa[2])>m0+thr_add||fmaxf(sa[1],sa[3])>m1+thr_add)){
float x0=fmaxf(sa[0],sa[2]),x1=fmaxf(sa[1],sa[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float c0=adbw_ex2((m0-n0)*sc),c1=adbw_ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
l0*=c0;l1*=c1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=c0;o[i][2]*=c0;o[i][1]*=c1;o[i][3]*=c1;}
}
const float p0=adbw_ex2(fmaf(sa[0],sc,nm0)),p1=adbw_ex2(fmaf(sa[1],sc,nm1));
const float p2=adbw_ex2(fmaf(sa[2],sc,nm0)),p3=adbw_ex2(fmaf(sa[3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=adbw_movt(adbw_h2(p0,p1)),pb1=adbw_movt(adbw_h2(p2,p3));
{
const uint2 vA=adbw_lds64(Vs+tA*128+voff),vB=adbw_lds64(Vs+(tA+1)*128+voff);
const uint2 vC=adbw_lds64(Vs+(tA+8)*128+voff),vD=adbw_lds64(Vs+(tA+9)*128+voff);
uint32_t a[4][4];
adbw_cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
adbw_cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
adbw_cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
adbw_cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
adbw_cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
adbw_cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
adbw_cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
adbw_cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)adbw_mma16(o[mt],a[mt],pb0,pb1);
}
__syncwarp();
if(lane==0)adbw_mbar_arrive(empty0+8*slot);
ADBW_STAMP(cw==0&&lane==0&&gt==0,7);
}
if(c.ge==min(g1,offs[b+1])){
ADBW_STAMP(cw==0&&lane==0,13);
#if ADBW_QPF
if(offs[b+1]<g1){

const __nv_bfloat16*src=p.qkv+(long long)((b+1)*p.L)*p.rs+(hg*16+h*8+g)*64+16*t;
qr0=*reinterpret_cast<const uint4*>(src);qr1=*reinterpret_cast<const uint4*>(src+8);
}
#endif

float lt0=l0,lt1=l1;
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
lt0+=__shfl_xor_sync(~0u,lt0,sh);
lt1+=__shfl_xor_sync(~0u,lt1,sh);
}
if(kq>0){
#pragma unroll
for(int e=0;e<2;e++){
float4*rp=reinterpret_cast<float4*>(mrg+((cw-2)*8+2*t+e)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
}
if(g==0){
mlb[(cw*8+2*t)*2]=m0*sc;mlb[(cw*8+2*t)*2+1]=lt0;
mlb[(cw*8+2*t+1)*2]=m1*sc;mlb[(cw*8+2*t+1)*2+1]=lt1;
}
}
adbw_bar(1,ADBW_NC*32);
if(kq==0){
#pragma unroll
for(int e=0;e<2;e++){
const int hh=2*t+e;
const float msc=(e?m1:m0)*sc;
float M=msc,ms[4],ls[4];
#pragma unroll
for(int k=1;k<4;k++){
const int ow=cw+2*k;
ms[k]=mlb[(ow*8+hh)*2];ls[k]=mlb[(ow*8+hh)*2+1];
M=fmaxf(M,ms[k]);
}
const float f0=adbw_ex2(msc-M);
float lt=(e?lt1:lt0)*f0;
float acc[8];
#pragma unroll
for(int i=0;i<4;i++){acc[i]=o[i][e]*f0;acc[4+i]=o[i][2+e]*f0;}
#pragma unroll
for(int k=1;k<4;k++){
const int ow=cw+2*k;
const float fk=adbw_ex2(ms[k]-M);
lt+=ls[k]*fk;
const float4*rp=reinterpret_cast<const float4*>(mrg+((ow-2)*8+hh)*64+8*g);
const float4 u=rp[0],v=rp[1];
acc[0]+=u.x*fk;acc[1]+=u.y*fk;acc[2]+=u.z*fk;acc[3]+=u.w*fk;
acc[4]+=v.x*fk;acc[5]+=v.y*fk;acc[6]+=v.z*fk;acc[7]+=v.w*fk;
}
const float inv=lt>0.f?1.f/lt:0.f;
const long long prow=(long long)(hg*p.nslots+w+b)*16+h*8+hh;
float4*dst=reinterpret_cast<float4*>(p.part+prow*64+8*g);
dst[0]=make_float4(acc[0]*inv,acc[1]*inv,acc[2]*inv,acc[3]*inv);
dst[1]=make_float4(acc[4]*inv,acc[5]*inv,acc[6]*inv,acc[7]*inv);
if(g==0)p.lse[prow]=lt>0.f?M+__log2f(lt):-INFINITY;
}
}
adbw_bar(1,ADBW_NC*32);

const int wlo=(int)(((long long)offs[b]+(long long)X*b)/C),whi=(int)(((long long)offs[b+1]-1+(long long)X*b)/C);
const int ns=whi-wlo+1;
if(cw==0&&lane==0){
int last=1;
if(ns>1){
int old;
asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old): "l"(p.cnt+hg*p.B+b): "memory");
last=old==ns-1;
if(last)asm volatile("st.relaxed.gpu.s32 [%0], %1;" :: "l"(p.cnt+hg*p.B+b), "r"(0): "memory");
}
mlb[0]=__int_as_float(last);
}
adbw_bar(1,ADBW_NC*32);
if(__float_as_int(mlb[0])){
ADBW_STAMP(cw==0&&lane==0,14);

const int ct=cw*32+lane,hl=ct>>4,ln=ct&15;
const long long rb=(long long)(hg*p.nslots+wlo+b)*16+hl;
const __nv_bfloat16*gsrc=p.qkv+(long long)b*p.rs+(p.Hq+2*p.Hkv)*64+(hg*16+hl)*64+ln*4;
#if ADBW_GPRE

uint2 graw;
if constexpr(!NG)graw=adbw_ldr2u(gsrc);
const float vscf=adbw_ldr(p.v_scale);
#endif
float mm=-INFINITY,ll=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
for(int u0=0;u0<ns;u0+=ADBW_FB){
float ls[ADBW_FB];
float4 ov[ADBW_FB];
#pragma unroll
for(int u=0;u<ADBW_FB;u++){
const int i=min(u0+u,ns-1);
ls[u]=adbw_ldr(p.lse+rb+(long long)i*16);
ov[u]=adbw_ldr4(p.part+(rb+(long long)i*16)*64+ln*4);
}
float M=mm;
#pragma unroll
for(int u=0;u<ADBW_FB;u++)if(u0+u<ns)M=fmaxf(M,ls[u]);
if(M>-INFINITY){
const float f=mm>-INFINITY?adbw_ex2(mm-M):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;ll*=f;
#pragma unroll
for(int u=0;u<ADBW_FB;u++){
if(u0+u<ns&&ls[u]>-INFINITY){
const float wgt=adbw_ex2(ls[u]-M);
acc.x+=ov[u].x*wgt;acc.y+=ov[u].y*wgt;acc.z+=ov[u].z*wgt;acc.w+=ov[u].w*wgt;
ll+=wgt;
}
}
mm=M;
}
}
#if !ADBW_GPRE
const float vscf=*p.v_scale;
#endif
const float scv=ll>0.f?vscf/ll:0.f;
acc.x*=scv;acc.y*=scv;acc.z*=scv;acc.w*=scv;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS);
#if !ADBW_GPRE
uint2 graw;
if constexpr(!NG)graw=*reinterpret_cast<const uint2*>(gsrc);
#endif
float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));
s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));
}
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);
uint2 ov2;
ov2.x=*reinterpret_cast<const uint32_t*>(&o01);ov2.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)b*p.Hq*64+(hg*16+hl)*64+ln*4)=ov2;
ADBW_STAMP(cw==0&&lane==0,2);
}
}
}
ADBW_STAMP(cw==0&&lane==0,9);
if(ADBW_DBG&&cw==0&&lane==0)p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*16+12]=cwait;
};
#if ADBW_PFIRST
if(warp>=ADBW_NP+ADBW_NC)return;
if(warp>=ADBW_NP)adbw_consumer();else adbw_producer();
#else
if(warp<ADBW_NP)adbw_producer();else if(warp<ADBW_NP+ADBW_NC)adbw_consumer();
#endif
}


static long long*adbw_dbg_host=nullptr;
void adbw_set_dbg(torch::Tensor d){adbw_dbg_host=(long long*)d.data_ptr<int64_t>();}

static int adbw_smem_bytes(int B){
static_assert(ADBW_TMPB+ADBW_NSB*ADBW_NT*2<=ADBW_S*ADBW_SB, "tmp and the sort counters must fit in the ring");
return ADBW_S*ADBW_SB+ADBW_CAP*4+(6*8*64+8*8*2)*4+2*ADBW_NSB*4+
(2*ADBW_S+2)*8+(B+1)*4;
}

void adbw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor cnt,torch::Tensor out,
int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t bmul,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t nogate){
AdbwP p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.cnt=cnt.data_ptr<int>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.L=L;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.bmul=(uint32_t)bmul;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=adbw_dbg_host;
auto stream=at::cuda::getCurrentCUDAStream();
TORCH_CHECK(L==1, "adbw: q_len 1 only in this version");
const int smem=adbw_smem_bytes((int)B);
void(*kern)(AdbwP)=nogate?adbw_l1<1>:adbw_l1<0>;
static int set0=0,set1=0;
int&set=nogate?set1:set0;
if(set!=smem){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);set=smem;}

cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G,Hkv/2);
cfg.blockDim=dim3(ADBW_NT);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,kern,p);
}
"""
_ADBW8_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

#define ADBW8_DEV __device__ __forceinline__
#define ADBW8_EPS 1e-5f
#define ADBW8_L 8

struct Adbw8P{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*part;
float*lse;
__nv_bfloat16*out;
int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;
float scale2;
int dbg;
long long*trace;
int nrows;
};



#ifndef ADBW8_CAP
#define ADBW8_CAP 16
#endif
#define ADBW8_MAXP 4
#define ADBW8_NBK 64
#ifndef ADBW8_SORTMIN
#define ADBW8_SORTMIN 1000000000
#endif
#ifndef ADBW8_STG
#define ADBW8_STG 5
#endif
#ifndef ADBW8_PREG
#define ADBW8_PREG 96
#endif
#ifndef ADBW8_CREG
#define ADBW8_CREG 160
#endif

ADBW8_DEV uint32_t adbw8_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
ADBW8_DEV void adbw8_cp16(uint32_t dst,const void*src,int n){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n): "memory");
}
ADBW8_DEV void adbw8_cp16f(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src): "memory");
}
ADBW8_DEV void adbw8_cp_arrive(uint32_t bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar): "memory");
}
ADBW8_DEV void adbw8_mbar_init(uint32_t bar,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(n): "memory");
}
ADBW8_DEV void adbw8_mbar_arrive(uint32_t bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar): "memory");
}
ADBW8_DEV bool adbw8_try_wait(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par): "memory");
return ok!=0;
}
ADBW8_DEV void adbw8_wait(uint32_t bar,int par){while(!adbw8_try_wait(bar,par)){}}

ADBW8_DEV void adbw8_wait_sleep(uint32_t bar,int par){
while(!adbw8_try_wait(bar,par))__nanosleep(256);
}
ADBW8_DEV void adbw8_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
ADBW8_DEV void adbw8_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
ADBW8_DEV void adbw8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n): "memory");}
ADBW8_DEV void adbw8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
ADBW8_DEV void adbw8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>ADBW8_DEV void adbw8_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");}
template<int N>ADBW8_DEV void adbw8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}
template<int N>ADBW8_DEV void adbw8_pinu(uint32_t(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+r"(x[i])::"memory");
}

ADBW8_DEV uint64_t adbw8_desc(uint32_t saddr,uint32_t lbo16){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|(64ull<<32)|(1ull<<62);
}
ADBW8_DEV uint4 adbw8_lds128(uint32_t a){
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));
return v;
}
ADBW8_DEV void adbw8_sts128(uint32_t a,uint4 v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w): "memory");
}
ADBW8_DEV void adbw8_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v): "memory");}
ADBW8_DEV float adbw8_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}


ADBW8_DEV float adbw8_ex2p(float x){
x=fmaxf(x,-126.f);
const float tt=x+12582912.f;
const float f=x-(tt-12582912.f);
const float pf=fmaf(fmaf(fmaf(5.5504109e-2f,f,2.4022651e-1f),f,6.9314718e-1f),f,1.f);
return __int_as_float(__float_as_int(pf)+(__float_as_int(tt)<<23));
}
ADBW8_DEV uint32_t adbw8_e4m3x2_f16x2(uint32_t v16){
uint32_t r;unsigned short s=(unsigned short)v16;
asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r): "h"(s));return r;
}
ADBW8_DEV uint32_t adbw8_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
ADBW8_DEV uint32_t adbw8_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
ADBW8_DEV uint32_t adbw8_hadd2(uint32_t a,uint32_t b){uint32_t r;asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
ADBW8_DEV float adbw8_h2sum(uint32_t a){
__half2 h=*reinterpret_cast<__half2*>(&a);return __low2float(h)+__high2float(h);
}

ADBW8_DEV void adbw8_sincos(float pos,float invf,float*sn,float*cs){
const float ang=__fmul_rn(pos,invf);
const double k=rint((double)ang*0.15915494309189535);
const float r=(float)fma(-k,6.283185307179586,(double)ang);
__sincosf(r,sn,cs);
}

@@WGMMA@@
#define ADBW8_TR(k) do { if (TR && (p.dbg & 8) && blockIdx.x == 0 && blockIdx.y == 0 && lane == 0 && gt < 24) p.trace[((warp * 24) + gt) * 8 + (k)] = clock64(); } while (0)


ADBW8_DEV void adbw8_range(const Adbw8P&p,int seq,int&n,int&st){
const int tot=seq+ADBW8_L;
n=p.window?min(tot,p.window+ADBW8_L-1):tot;
st=tot-n;
}


ADBW8_DEV void adbw8_prefix(const Adbw8P&p,int*offs,int*sst,int*sseq,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
int n=0,st=0,seq=0;
if(b<p.B){seq=p.seq_lens[b];adbw8_range(p,seq,n,st);}
int x=n;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B){offs[b]=carry+x-n;if(sst){sst[b]=st;sseq[b]=seq;}}
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}

ADBW8_DEV int adbw8_chunk(const Adbw8P&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}

ADBW8_DEV int adbw8_row(const int*ptab,int ps,int pos){
if(ps==1)return __ldg(ptab+pos);
return __ldg(ptab+pos/ps)*ps+pos%ps;
}


struct Adbw8Cur{int b,ti,nt,sg0,sg1,seq;};

template<int TT>
ADBW8_DEV void adbw8_cur_set(Adbw8Cur&c,const int*offs,const int*sst,const int*sseq,int g0,int g1){
c.seq=sseq[c.b];
const int st=sst[c.b];
c.sg0=max(g0,offs[c.b])-offs[c.b]+st;
c.sg1=min(g1,offs[c.b+1])-offs[c.b]+st;
c.nt=(c.sg1-c.sg0+TT-1)/TT;
}
template<int TT>
ADBW8_DEV void adbw8_cur_adv(Adbw8Cur&c,int k,int bend,const int*offs,const int*sst,const int*sseq,int g0,int g1){
c.ti+=k;
while(c.b<bend&&c.ti>=c.nt){
c.ti-=c.nt;
c.b++;
if(c.b<bend)adbw8_cur_set<TT>(c,offs,sst,sseq,g0,g1);
}
}

template<int STG,int NVT,int PREG,int CREG,int PN,int TR>
#define ADBW8_NT 512
__global__ void __launch_bounds__(ADBW8_NT,1)adbw8_main(Adbw8P p){
constexpr int TT=128;
constexpr int SLOT=TT*256;
constexpr int VTH=72*128;
constexpr int VTB=2*VTH;
extern __shared__ uint8_t adbw8_smem_raw[];
uint8_t*smem=(uint8_t*)(((uintptr_t)adbw8_smem_raw+1023)&~(uintptr_t)1023);
uint8_t*ring=smem;
uint8_t*vt=smem+STG*SLOT;
uint64_t*bars=(uint64_t*)(vt+NVT*VTB);
int*offs=(int*)(bars+3*STG+NVT);
int*sst=offs+(p.B+1);
int*sseq=sst+p.B;
uint16_t*srow16=(uint16_t*)(sseq+p.B);
int*bbk=(int*)(srow16+ADBW8_CAP);
__shared__ int s_btot[ADBW8_NBK];
const uint32_t full0=adbw8_su32(bars),empty0=full0+8*STG,vte0=empty0+8*STG,land0=vte0+8*NVT;

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int hg=blockIdx.y,w=blockIdx.x;
if(warp==0)adbw8_prefix(p,offs,sst,sseq,lane);
if(tid==32){
for(int s=0;s<STG;s++){adbw8_mbar_init(full0+8*s,1);adbw8_mbar_init(empty0+8*s,9);adbw8_mbar_init(land0+8*s,4*33);}
for(int s=0;s<NVT;s++)adbw8_mbar_init(vte0+8*s,8);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
const int N=offs[p.B];
const int chunk=adbw8_chunk(p,N);
const long long g0l=(long long)w*chunk;
if(g0l>=N)return;
const int g0=(int)g0l,g1=min(N,g0+chunk);
int blo=0;
{
int lo=0,hi=p.B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
blo=lo;
}
int bend=blo;
while(bend<p.B&&offs[bend]<g1)bend++;
const int Hkv64=p.Hkv*64;
const uint32_t ring0=adbw8_su32(ring),vt0=adbw8_su32(vt);


const int nps=(g1-g0>=ADBW8_SORTMIN&&p.nrows<=(1<<22)&&p.window==0)?min(bend-blo,ADBW8_MAXP):0;
if(nps>0){
int*tmp=reinterpret_cast<int*>(smem);
uint16_t*cnt=reinterpret_cast<uint16_t*>(smem+ADBW8_CAP*4);

{
int tb=0;
for(int k=0;k<nps;k++){
const int b=blo+k,sg0=max(g0,offs[b])-offs[b],sg1=min(g1,offs[b+1])-offs[b];
const int no=max(0,min(min(sg1,sseq[b])-sg0,ADBW8_CAP-tb));
const int*ptab=p.page_table+(long long)b*p.max_pages;
if(p.ps==1){
const uint32_t dst=adbw8_su32(tmp+tb);
for(int i=tid;i<no;i+=ADBW8_NT)
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst+4*i), "l"(ptab+sg0+i): "memory");
}else{
for(int i=tid;i<no;i+=ADBW8_NT)tmp[tb+i]=adbw8_row(ptab,p.ps,sg0+i);
}
if(tid==0){bbk[k*66+64]=no;bbk[k*66+65]=tb;}
tb+=no;
}
asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;" ::: "memory");
}
__syncthreads();

for(int k=0;k<nps;k++){
const int no=bbk[k*66+64],tb=bbk[k*66+65];
#pragma unroll 8
for(int q=0;q<ADBW8_NBK;q++)cnt[q*ADBW8_NT+tid]=0;
for(int i=tid;i<no;i+=ADBW8_NT)cnt[(tmp[tb+i]>>16)*ADBW8_NT+tid]+=1;
__syncthreads();
for(int bk=warp;bk<ADBW8_NBK;bk+=ADBW8_NT/32){
uint16_t*cb=cnt+bk*ADBW8_NT+lane;
int c[ADBW8_NT/32],tot=0;
#pragma unroll
for(int q=0;q<ADBW8_NT/32;q++){c[q]=cb[q*32];tot+=c[q];}
int x=tot;
#pragma unroll
for(int o2=1;o2<32;o2<<=1){const int y=__shfl_up_sync(~0u,x,o2);if(lane>=o2)x+=y;}
int run=x-tot;
#pragma unroll
for(int q=0;q<ADBW8_NT/32;q++){cb[q*32]=(uint16_t)run;run+=c[q];}
if(lane==31)s_btot[bk]=x;
}
__syncthreads();
if(warp==0){
const int t0=s_btot[2*lane],t1=s_btot[2*lane+1];
int x=t0+t1;
#pragma unroll
for(int o2=1;o2<32;o2<<=1){const int y=__shfl_up_sync(~0u,x,o2);if(lane>=o2)x+=y;}
const int e0=x-t0-t1;
bbk[k*66+2*lane]=e0;bbk[k*66+2*lane+1]=e0+t0;
}
__syncthreads();
for(int i=tid;i<no;i+=ADBW8_NT){
const int r=tmp[tb+i],bk=r>>16;
const int at=cnt[bk*ADBW8_NT+tid];
cnt[bk*ADBW8_NT+tid]=(uint16_t)(at+1);
srow16[tb+bbk[k*66+bk]+at]=(uint16_t)(r&0xFFFF);
}
__syncthreads();
}
}


for(int i=tid*16;i<NVT*VTB;i+=ADBW8_NT*16){
const uint32_t v=((i%VTH)>=64*128)?0x38383838u:0u;
*reinterpret_cast<uint4*>(vt+i)=make_uint4(v,v,v,v);
}
adbw8_fence_async();
__syncthreads();

if(warp<4||warp>=12){
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PREG));
if(warp<4){



const float ksc_inv=1.f/ *p.k_scale,vsc_inv=1.f/ *p.v_scale;
const int sub=lane&7,r4=lane>>3;
const uint8_t*kbase=p.kc+hg*128+sub*16;
const long long vdelta=p.vc-p.kc;
const int q0=32*warp;
Adbw8Cur c;
c.b=blo;c.ti=0;
adbw8_cur_set<TT>(c,offs,sst,sseq,g0,g1);

auto load_row=[&](const Adbw8Cur&cc)->int{
const int tbase=cc.sg0+cc.ti*TT,lim=min(cc.seq,cc.sg1);
const int pos=tbase+q0+lane;
if(pos>=lim)return 0;
const int pk=cc.b-blo;
if(pk<nps){
const int*bk=bbk+pk*66;
const int e=pos-cc.sg0;
if(e<bk[64]){
int lo=0,hi=ADBW8_NBK-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(bk[mid]<=e)lo=mid;else hi=mid-1;}
return(lo<<16)|srow16[bk[65]+e];
}
}
return adbw8_row(p.page_table+(long long)cc.b*p.max_pages,p.ps,pos);
};
int prow=c.b<bend?load_row(c):0;
for(int gt=0;c.b<bend;gt++){
Adbw8Cur nc=c;
adbw8_cur_adv<TT>(nc,1,bend,offs,sst,sseq,g0,g1);
const int nrow=nc.b<bend?load_row(nc):0;
const int slot=gt%STG;
if(gt>=STG)adbw8_wait_sleep(empty0+8*slot,((gt/STG)-1)&1);
const uint32_t kd=ring0+slot*SLOT,vd=kd+TT*128;
const int tbase=c.sg0+c.ti*TT;
const int ngather=min(c.seq,c.sg1)-tbase;
const int nlo=c.seq-tbase,nhi=c.sg1-tbase;
#pragma unroll
for(int it=0;it<8;it++){
const int tok=q0+it*4+r4;
const int row=__shfl_sync(~0u,prow,it*4+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;

const uint32_t kl=tok*128+((sub^(tok&7))<<4);
if(tok<nlo||tok>=nhi){
const int n=(tok<ngather)?16:0;
adbw8_cp16(kd+kl,src,n);
adbw8_cp16(vd+(kl^(((tok>>4)&7)<<4)),src+vdelta,n);
}
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(land0+8*slot): "memory");


if(c.sg1>c.seq&&tbase+q0+32>c.seq&&tbase+q0<c.sg1){
const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
const int wlo=tbase+q0,whi=tbase+q0+32;
#pragma unroll 1
for(int half=0;half<2;half++){
uint2 raw[8];
long long crow[4];
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1,pos=c.seq+j;
raw[k]=make_uint2(0u,0u);
if(pos>=wlo&&pos<whi&&pos<c.sg1)
raw[k]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(c.b*ADBW8_L+j)*p.rs+(p.Hq+isv*p.Hkv+kvh)*64+d0);
}
#pragma unroll
for(int jj=0;jj<4;jj++)crow[jj]=p.cache_loc[c.b*ADBW8_L+half*4+jj];
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1;
const int pos=c.seq+j;
if(pos<wlo||pos>=whi||pos>=c.sg1)continue;
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW8_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
const float fp=(float)pos;
float s0,c0,s1,c1;
adbw8_sincos(fp,p.inv_freq[d0>>1],&s0,&c0);
adbw8_sincos(fp,p.inv_freq[(d0>>1)+1],&s1,&c1);
const float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
const float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
const uint32_t packed=adbw8_f2_e4m3x2(x0,x1)|(adbw8_f2_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[k>>1]*Hkv64+kvh*64+d0)=packed;
const int tok=pos-tbase;
adbw8_sts32((isv?vd:kd)+tok*128+((((hl*4)+(d0>>4))^(tok&7)^(isv?((tok>>4)&7):0))<<4)+(d0&15),packed);
}
}
}
__syncwarp();
if(lane==0)adbw8_mbar_arrive(land0+8*slot);
c=nc;
prow=nrow;
}
}else{

constexpr int NTR=4;
const int tw=warp-12;
const int tg=lane&7,sel=lane>>3;
int ntiles=0;
for(int b=blo;b<bend;b++){
const int sg0=max(g0,offs[b])-offs[b]+sst[b],sg1=min(g1,offs[b+1])-offs[b]+sst[b];
ntiles+=(sg1-sg0+TT-1)/TT;
}
for(int gt=tw;gt<ntiles;gt+=NTR){
const int slot=gt%STG,vj=gt%NVT;
const uint32_t vd=ring0+slot*SLOT+TT*128;
adbw8_wait(land0+8*slot,(gt/STG)&1);
#ifdef ADBW8_NOTRANS
if(gt>=NVT)adbw8_wait_sleep(vte0+8*vj,((gt/NVT)-1)&1);
__syncwarp();
if(lane==0){adbw8_mbar_arrive(empty0+8*slot);adbw8_mbar_arrive(full0+8*slot);}
continue;
#endif


if(gt>=NVT)adbw8_wait_sleep(vte0+8*vj,((gt/NVT)-1)&1);
const uint32_t vtd=vt0+vj*VTB;
#pragma unroll
for(int u=0;u<8;u++){
const int hh=u>>2,m=u&3,dq=sel+4*m;
const uint32_t X=(uint32_t)(((hh*4+m)^tg)<<4);
const uint32_t rb=vd+tg*16*128+4*sel;
uint32_t ow[4][4];
#pragma unroll
for(int tt=0;tt<4;tt++){
uint32_t wv[4];
#pragma unroll
for(int q=0;q<4;q++){
const int j=2*tt+(q&1)+8*(q>>1);
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wv[q]): "r"(rb+j*128+(X^((j&7)<<4))));
}
const uint32_t a=__byte_perm(wv[0],wv[1],0x5140),bb=__byte_perm(wv[0],wv[1],0x7362);
const uint32_t cc2=__byte_perm(wv[2],wv[3],0x5140),dd=__byte_perm(wv[2],wv[3],0x7362);
ow[0][tt]=__byte_perm(a,cc2,0x5410);ow[1][tt]=__byte_perm(a,cc2,0x7632);
ow[2][tt]=__byte_perm(bb,dd,0x5410);ow[3][tt]=__byte_perm(bb,dd,0x7632);
}
#pragma unroll
for(int k=0;k<4;k++){
const int d=4*dq+k;
adbw8_sts128(vtd+hh*VTH+d*128+((tg^(d&7))<<4),make_uint4(ow[k][0],ow[k][1],ow[k][2],ow[k][3]));
}
}
adbw8_fence_async();
__syncwarp();
if(lane==0){adbw8_mbar_arrive(empty0+8*slot);adbw8_mbar_arrive(full0+8*slot);}
}
}
}else{

asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CREG));
const int h=(warp-4)>>2,wl=(warp-4)&3;
const int g=lane>>2,t=lane&3;
const float scale2=p.scale2*(*p.k_scale);
int gt=0;
uint32_t pa[4][4];
uint64_t vdesc=adbw8_desc(vt0+h*VTH,1);
if(h==1)adbw8_bar_arrive(4,256);
for(int b=blo;b<bend;b++){
const int seq=sseq[b],st=sst[b];
const int sg0=max(g0,offs[b])-offs[b]+st;
const int sg1=min(g1,offs[b+1])-offs[b]+st;
const int nt=(sg1-sg0+TT-1)/TT;

uint32_t qa[2][4];
{
const int qh=hg*16+h*8+g;
#pragma unroll
for(int rr=0;rr<2;rr++){
const int tok=2*wl+rr;
const __nv_bfloat16*src=p.qkv+(long long)(b*ADBW8_L+tok)*p.rs+qh*64+4*t;
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const uint2 raw=*reinterpret_cast<const uint2*>(src+16*q4);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW8_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){
const int d=16*q4+4*t+2*pr;
float sn,cs;
adbw8_sincos(fp,p.inv_freq[d>>1],&sn,&cs);
const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];
x[4*q4+2*pr]=a0*cs-a1*sn;
x[4*q4+2*pr+1]=a0*sn+a1*cs;
}
}
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=adbw8_f2_e4m3x2(x[4*q4],x[4*q4+1])|(adbw8_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);
qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
}
}

const int tA=2*wl,tB=2*wl+1;
const int lo0=p.window?(seq+tA-p.window+1):0,lo1=p.window?(seq+tB-p.window+1):0;
const int hi0=min(seq+tA,sg1-1),hi1=min(seq+tB,sg1-1);
const int lo_max=p.window?(seq+ADBW8_L-p.window):0;
const int hi_min=min(seq,sg1-1);

float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f;
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;
float s[64];
for(int ti=0;ti<nt;ti++,gt++){
const int slot=gt%STG;
ADBW8_TR(0);
adbw8_wait(full0+8*slot,(gt/STG)&1);
ADBW8_TR(1);
adbw8_fence_async();

adbw8_bar(4+h,256);
ADBW8_TR(2);
adbw8_pin(o);
adbw8_wg_fence();
const uint64_t kdesc=adbw8_desc(ring0+slot*SLOT+h*64,1);
#ifndef ADBW8_NOCOMP
adbw8_qk128(s,qa[0],kdesc,0);
adbw8_qk128(s,qa[1],kdesc+2,1);
#pragma unroll
for(int ks=0;ks<4;ks++)adbw8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
#endif
adbw8_wg_commit();
ADBW8_TR(3);
ADBW8_TR(4);
adbw8_wg_wait<0>();
ADBW8_TR(5);
adbw8_pin(s);
adbw8_pin(o);
adbw8_bar_arrive(4+(h^1),256);
__syncwarp();
if(lane==0){
adbw8_mbar_arrive(empty0+8*slot);
if(ti>0)adbw8_mbar_arrive(vte0+8*((gt-1)%NVT));
}
#ifdef ADBW8_NOCOMP
if(ti>=0){vdesc=adbw8_desc(vt0+(gt%NVT)*VTB+h*VTH,1);continue;}
#endif

const int tbase=sg0+ti*TT;
const bool need_mask=(tbase<lo_max)||(tbase+TT-1>hi_min);
if(need_mask){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}
float mx0=-INFINITY,mx1=-INFINITY;
#pragma unroll
for(int j=0;j<16;j++){
mx0=fmaxf(mx0,fmaxf(s[4*j],s[4*j+1]));
mx1=fmaxf(mx1,fmaxf(s[4*j+2],s[4*j+3]));
}
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));

const float cd0=mx0*scale2,cd1=mx1*scale2;
const float mn0=cd0>m0+0.5f?cd0:m0,mn1=cd1>m1+0.5f?cd1:m1;
const float c0=adbw8_ex2(m0-mn0),c1=adbw8_ex2(m1-mn1);
m0=mn0;m1=mn1;
const float of0=8.f-mn0,of1=8.f-mn1;
#pragma unroll
for(int ks=0;ks<4;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
const float xv=fmaf(s[4*j+e],scale2,(e<2)?of0:of1);
pp[q]=((q&3)*4+(q>>2))<PN?adbw8_ex2p(xv):adbw8_ex2(xv);
}
pa[ks][0]=adbw8_f2_e4m3x2(pp[0],pp[1])|(adbw8_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=adbw8_f2_e4m3x2(pp[2],pp[3])|(adbw8_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=adbw8_f2_e4m3x2(pp[8],pp[9])|(adbw8_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=adbw8_f2_e4m3x2(pp[10],pp[11])|(adbw8_f2_e4m3x2(pp[14],pp[15])<<16);
}
if(__any_sync(~0u,c0!=1.f||c1!=1.f)){
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
vdesc=adbw8_desc(vt0+(gt%NVT)*VTB+h*VTH,1);
ADBW8_TR(6);
}

adbw8_bar(4+h,256);
adbw8_pin(o);
adbw8_wg_fence();
#pragma unroll
for(int ks=0;ks<4;ks++)adbw8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
adbw8_wg_commit();
if(!(h==1&&b==bend-1))adbw8_bar_arrive(4+(h^1),256);
adbw8_wg_wait<0>();
adbw8_pin(o);
__syncwarp();
if(lane==0)adbw8_mbar_arrive(vte0+8*((gt-1)%NVT));

const float l0=o[32],l1=o[34];
const float inv0=l0>0.f?1.f/l0:0.f,inv1=l1>0.f?1.f/l1:0.f;
const int slotp=w+b;
const long long prA=((long long)(hg*p.nslots+slotp)*ADBW8_L+tA)*16+h*8+g;
const long long prB=((long long)(hg*p.nslots+slotp)*ADBW8_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);
*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);
}
if(t==0){
p.lse[prA]=l0>0.f?m0+__log2f(l0)-8.f:-INFINITY;
p.lse[prB]=l1>0.f?m1+__log2f(l1)-8.f:-INFINITY;
}
}
}
}



template<int SG>
__global__ void __launch_bounds__(SG*16)adbw8_combine(Adbw8P p){


constexpr int NTC=SG*16,NWC=NTC/32,CK=5;
__shared__ int offs[1025];
__shared__ float4 sm_o[NWC][16];
__shared__ float sm_l[NWC],sm_m[NWC];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,head=blockIdx.y;
const int b=tkn/ADBW8_L,tok=tkn%ADBW8_L,hg=head>>4,hl=head&15;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
uint2 graw=*reinterpret_cast<const uint2*>(gsrc);
if(tid<32)adbw8_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=adbw8_chunk(p,N);
const int wlo=offs[b]/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*ADBW8_L+tok)*16+hl;
const long long rstep=(long long)ADBW8_L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=sgp+k*SG;
if(i<ns){
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
lv[k]=p.lse[rbase+i*rstep];
}else{
pv[k]=make_float4(0.f,0.f,0.f,0.f);
lv[k]=-INFINITY;
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?adbw8_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;lt+=w;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?adbw8_ex2(m-mn):0.f,w=adbw8_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
lt=lt*f+w;m=mn;
}
{
const float mo=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo);
const float f=m>-INFINITY?adbw8_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[tid>>5][ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?adbw8_ex2(mk-M):0.f;
const float4 v=sm_o[k][ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float sc=*p.v_scale/l;
a.x*=sc;a.y*=sc;a.z*=sc;a.w*=sc;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW8_EPS);
if(hh==0){
__nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
__nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}
}
}



__global__ void __launch_bounds__(256)adbw8_combine_t(Adbw8P p){
constexpr int CK=4;
asm volatile("griddepcontrol.launch_dependents;");
__shared__ int offs[1025];
const int tid=threadIdx.x,lane=tid&31,hl=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,hg=blockIdx.y,head=hg*16+hl;
const int b=tkn/ADBW8_L,tok=tkn%ADBW8_L;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
const uint2 graw=*reinterpret_cast<const uint2*>(gsrc);
if(tid<32)adbw8_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=adbw8_chunk(p,N);
const int wlo=offs[b]/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*ADBW8_L+tok)*16+hl;
const long long rstep=(long long)ADBW8_L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");
float lv[CK];
float4 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
if(k<ns){
lv[k]=p.lse[rbase+k*rstep];
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+k*rstep)*64+ln*4);
}else{
lv[k]=-INFINITY;
pv[k]=make_float4(0.f,0.f,0.f,0.f);
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float l=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?adbw8_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;l+=w;
}
for(int i=CK;i<ns;i++){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?adbw8_ex2(m-mn):0.f,w=adbw8_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
l=l*f+w;m=mn;
}
const float sc=*p.v_scale/l;
acc.x*=sc;acc.y*=sc;acc.z*=sc;acc.w*=sc;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW8_EPS);
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}


__global__ void __launch_bounds__(256)adbw8_combine_n(Adbw8P p){
asm volatile("griddepcontrol.launch_dependents;");
__shared__ int offs[1025];
__shared__ float sw[2048];
__shared__ float sred[8];
__shared__ float4 sm_o[16][16];
__shared__ float sm_l[16];
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,head=blockIdx.y;
const int b=tkn/ADBW8_L,tok=tkn%ADBW8_L,hg=head>>4,hl=head&15;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
const uint2 graw=*reinterpret_cast<const uint2*>(gsrc);
asm volatile("griddepcontrol.wait;" ::: "memory");
if(tid<32)adbw8_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=adbw8_chunk(p,N);
const int wlo=offs[b]/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*ADBW8_L+tok)*16+hl;
const long long rstep=(long long)ADBW8_L*16;
float mx=-INFINITY;
for(int i=tid;i<ns;i+=256){const float v=p.lse[rbase+i*rstep];sw[i]=v;mx=fmaxf(mx,v);}
#pragma unroll
for(int o=16;o>0;o>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,o));
if(lane==0)sred[tid>>5]=mx;
__syncthreads();
float M=sred[0];
#pragma unroll
for(int k=1;k<8;k++)M=fmaxf(M,sred[k]);
__syncthreads();
for(int i=tid;i<ns;i+=256)sw[i]=adbw8_ex2(sw[i]-M);
__syncthreads();
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll 4
for(int i=sgp;i<ns;i+=16){
const float wgt=sw[i];
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
acc.x+=ov.x*wgt;acc.y+=ov.y*wgt;acc.z+=ov.z*wgt;acc.w+=ov.w*wgt;lt+=wgt;
}
sm_o[sgp][ln]=acc;
if(ln==0)sm_l[sgp]=lt;
__syncthreads();
if(sgp==0){
float4 a=make_float4(0.f,0.f,0.f,0.f);
float l=0.f;
#pragma unroll
for(int k=0;k<16;k++){
const float4 v=sm_o[k][ln];
a.x+=v.x;a.y+=v.y;a.z+=v.z;a.w+=v.w;l+=sm_l[k];
}
const float sc=*p.v_scale/l;
a.x*=sc;a.y*=sc;a.z*=sc;a.w*=sc;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(0xffffu,ss,1);ss+=__shfl_xor_sync(0xffffu,ss,2);
ss+=__shfl_xor_sync(0xffffu,ss,4);ss+=__shfl_xor_sync(0xffffu,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW8_EPS);
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}
}

template<int STG,int NVT,int PREG,int CREG,int PN,int TR>
static void adbw8_launch(const Adbw8P&p,int G,cudaStream_t stream){
const int smem=1024+STG*128*256+NVT*2*72*128+(3*STG+NVT)*8+(3*p.B+1)*4+
ADBW8_CAP*2+ADBW8_MAXP*66*4+16;
static_assert(ADBW8_CAP*4+ADBW8_NBK*ADBW8_NT*2<=STG*128*256+NVT*2*72*128, "sort temp must fit");
static int set=0;
if(set!=smem){
cudaFuncSetAttribute(adbw8_main<STG,NVT,PREG,CREG,PN,TR>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
set=smem;
}
adbw8_main<STG,NVT,PREG,CREG,PN,TR><<<dim3(G,p.Hkv/2),ADBW8_NT,smem,stream>>>(p);
}


void adbw8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,
int64_t dbg,torch::Tensor trace){
Adbw8P p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;
p.trace=reinterpret_cast<long long*>(trace.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();
{const long long nr=(long long)kc.size(0)*page_size;p.nrows=nr>(1ll<<30)?(1<<30):(int)nr;}
if(dbg&8)adbw8_launch<ADBW8_STG,3,ADBW8_PREG,ADBW8_CREG,0,1>(p,(int)G,stream);
else adbw8_launch<ADBW8_STG,3,ADBW8_PREG,ADBW8_CREG,0,0>(p,(int)G,stream);
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(adbw8_combine_n,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adbw8_combine_t,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adbw8_combine<64>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(B*ADBW8_L,Hq);
const bool wide=B<=2;
cfg.blockDim=dim3(wide?1024:256);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
if(dbg&16)return;
if(wide)cudaLaunchKernelEx(&cfg,adbw8_combine<64>,p);
else{
cfg.gridDim=dim3(B*ADBW8_L,Hq/16);
cudaLaunchKernelEx(&cfg,adbw8_combine_t,p);
}
}
""".replace("@@WGMMA@@", _adbw8_wgmma_src())
_ADBW_EXT = None
_ADBW_LOCK = threading.Lock()
def _adbw_ext():
 pass
 global _ADBW_EXT
 with _ADBW_LOCK:
  if _ADBW_EXT is None:
   major, minor = torch.cuda.get_device_capability()
   arch = f"{major}.{minor}" + ("a" if major == 9 else "")
   saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
   os.environ["TORCH_CUDA_ARCH_LIST"] = arch
   try:
    flags = ["-O3", "-lineinfo"] + os.environ.get("ADBW_FLAGS", "").split()
    tag = hashlib.sha1((_ADBW_CPP + _ADBW_CUDA + _ADBW8_CUDA + " ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("ADBW_PTXAS_V"):
     flags.append("-Xptxas=-v")
    _ADBW_EXT = load_inline(name=f"adbw_{major}{minor}_{tag}", cpp_sources=_ADBW_CPP,
 cuda_sources=_ADBW_CUDA + _ADBW8_CUDA,
 functions=["adbw_forward", "adbw_set_dbg", "adbw8_forward"],
 extra_cuda_cflags=flags, verbose=bool(os.environ.get("ADBW_VERBOSE")))
   finally:
    if saved is None:
     os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
     os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _ADBW_EXT
_adbw8_ext = _adbw_ext
_ADBW_MINCH = 64
_ADBW_NBK = int(next((f.split("=")[1] for f in os.environ.get("ADBW_FLAGS", "").split() if f.startswith("-DADBW_NBK=")), 16))
_ADBW_SCRATCH = {}
def adbw_supported(cfg):
 return (cfg["window"] == 0 and cfg["q_len"] == 1 and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
 and cfg["batch"] <= 1024)
def adbw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None, nogate=0):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert adbw_supported(cfg)
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 key = (str(dev), B, L, hq, hkv)
 sc = _ADBW_SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.empty((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  cnt = torch.zeros((hkv // 2) * B, dtype=torch.int32, device=dev)
  sc = _ADBW_SCRATCH[key] = (part, lse, cnt, nslots)
 part, lse, cnt, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 ps = cfg["page_size"]
 rows = k_cache.shape[0] * ps
 bmul = min((_ADBW_NBK << 32) // max(rows, 1), (1 << 32) - 1)
 _adbw_ext().adbw_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, part, lse, cnt, out, B, L, hq, hkv, ps, bmul, float(cfg["qk_scale_factor"]),
 float(cfg["sm_scale"]), G, _ADBW_MINCH, nslots, int(nogate))
 return out
ADBW8_MINCH = 64
ADBW8_VARIANT = int(os.environ.get("ADBW8_VARIANT", "0"))
_ADBW8_SCRATCH = {}
_ADBW8_INV_FREQ = {}
def _adbw8_inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in _ADBW8_INV_FREQ:
  if theta:
   _ADBW8_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   _ADBW8_INV_FREQ[key] = torch.zeros(32, device=device)
 return _ADBW8_INV_FREQ[key]
def adbw8_supported(cfg):
 return (cfg["window"] == 0 and cfg["q_len"] == 8 and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
 and cfg["batch"] <= 160)
def adbw8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None, variant=None, dbg=0, trace=None):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert L == 8 and cfg["head_dim"] == 64 and hq == 8 * hkv and hkv % 2 == 0
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 key = (str(dev), B, hq, hkv)
 sc = _ADBW8_SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.empty((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  sc = _ADBW8_SCRATCH[key] = (part, lse, nslots)
 part, lse, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 _adbw8_ext().adbw8_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, _adbw8_inv_freq(theta, dev), part, lse, out, B, hq, hkv, cfg["page_size"],
 cfg["window"], 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]),
 G, ADBW8_MINCH, nslots, ADBW8_VARIANT if variant is None else variant, dbg,
 part if trace is None else trace)
 return out
_A1_CPP = r"""
#include <torch/extension.h>
void a1_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor gsig,torch::Tensor out,torch::Tensor dbg,
int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,
int64_t G,int64_t C,int64_t mode);
"""
_A1_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef A1_NTL
#define A1_NTL 13
#endif
#define A1_NT 512
#define A1_TB 16384
#define A1_PTS 10240
#define A1_TOFF 13824
#define A1_EPS 1e-5f
#define A1_SENT 0xffffffffu
#define A1_BNT 120
#ifndef A1_TAU
#define A1_TAU 8.f
#endif
#ifndef A1_DBG
#define A1_DBG 0
#endif
#ifndef A1_NOCOMP
#define A1_NOCOMP 0
#endif
#ifndef A1_NI
#define A1_NI 4
#endif
#ifndef A1_CARVE
#define A1_CARVE 1
#endif
#ifndef A1_NOWAIT
#define A1_NOWAIT 0
#endif
#if A1_NOWAIT
#define A1_WAIT() do {} while (0)
#else
#define A1_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif

struct A1P{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
float*part;
float*lse;
float*gsig;
__nv_bfloat16*out;
long long*dbg;
int Hq,Hkv,ps,max_pages,rs,G,C,L,ptv;
float scale2;
};

#define A1_DEV __device__ __forceinline__
#if A1_DBG
#define A1_ST(cond, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 32 + (k)] = t_; } } while (0)
#else
#define A1_ST(cond, k) do {} while (0)
#endif
#if A1_DBG
#define A1_STX(cond, i, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(i) * 32 + (k)] = t_; } } while (0)
#else
#define A1_STX(cond, i, k) do {} while (0)
#endif
A1_DEV uint32_t a1_su32(const void*q){return(uint32_t)__cvta_generic_to_shared(q);}
A1_DEV void a1_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n): "memory");}
A1_DEV bool a1_mbar_try(uint32_t b,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(b), "r"(par): "memory");
return ok!=0;
}
A1_DEV void a1_mbar_wait(uint32_t b,int par){while(!a1_mbar_try(b,par)){}}
#ifndef RX_EF
#define RX_EF 1
#endif
A1_DEV void a1_cp16(uint32_t dst,const void*src){
#if RX_EF
uint64_t pol;
asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol): "memory");
#else
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src): "memory");
#endif
}
A1_DEV void a1_cp4(uint32_t dst,const void*src){
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b): "memory");}
A1_DEV uint4 a1_lds128(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));return v;
}
A1_DEV uint2 a1_lds64(uint32_t a){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y): "r"(a));return v;
}
A1_DEV float a1_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
A1_DEV uint32_t a1_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
A1_DEV void a1_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
A1_DEV void a1_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
A1_DEV uint32_t a1_movt(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y): "r"(x));return y;
}
A1_DEV uint32_t a1_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
A1_DEV uint32_t a1_ldr32(const void*a){uint32_t v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v): "l"(a): "memory");return v;}
A1_DEV uint2 a1_ldr64(const void*a){uint2 v;asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y): "l"(a): "memory");return v;}
A1_DEV uint4 a1_ldr128(const void*a){uint4 v;asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "l"(a): "memory");return v;}
A1_DEV void a1_mbar_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b): "memory");}

A1_DEV float2 a1_e4m3x2_f2(uint32_t v){
uint32_t h;asm("{.reg .b16 l;\n cvt.u16.u32 l, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(h): "r"(v));
return __half22float2(*reinterpret_cast<__half2*>(&h));
}



__device__ __noinline__ void a1_newtok(const __nv_bfloat16*qkv,uint8_t*kc,uint8_t*vc,float*gsig,int Hq,int Hkv,
uint32_t tile0,uint32_t bar0,int jnt,int hg,int cw,int lane,
float ksc,float vsc,const long long*scrow){
const __nv_bfloat16*row=qkv;
if(cw<2){
const int hh=lane>>4,d=4*(lane&15);
const uint2 raw=*reinterpret_cast<const uint2*>(row+(Hq+cw*Hkv+hg*2+hh)*64+d);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x),x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
const float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float r;
if(cw==0){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
r=rsqrtf(ss*(1.f/64.f)+A1_EPS)/ksc;
}else{
r=1.f/vsc;
}
const uint32_t e8=a1_f2_e4m3x2(x0*r,x1*r)|(a1_f2_e4m3x2(x2*r,x3*r)<<16);
const int tj=jnt>>6,rj=jnt&63,b=hh*64+d,ch=b>>4;
const int sw=cw==0?((ch^((rj&1)<<2))<<4):8192+((ch^(((rj>>1)&3)<<1))<<4);
asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile0+tj*A1_TB+rj*128+sw+(b&15)), "r"(e8): "memory");
a1_mbar_arrive(bar0+A1_BNT);
if(lane==0)asm volatile("cp.async.wait_all;" ::: "memory");
__syncwarp();
const long long crow=scrow[cw];
*reinterpret_cast<uint32_t*>((cw==0?kc:vc)+crow*(Hkv*64)+(hg*2+hh)*64+d)=e8;
}else{
const int tt=(cw-2)*32+lane,hd=tt>>3,d=8*(tt&7);
const uint4 raw=*reinterpret_cast<const uint4*>(row+(Hq+2*Hkv+hg*16+hd)*64+d);
const uint32_t wv[4]={raw.x,raw.y,raw.z,raw.w};
float gv[8];
#pragma unroll
for(int i=0;i<4;i++){
const __nv_bfloat162 g2=*reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
gv[2*i]=__fdividef(1.f,1.f+__expf(-__low2float(g2)));
gv[2*i+1]=__fdividef(1.f,1.f+__expf(-__high2float(g2)));
}
float4*gp=reinterpret_cast<float4*>(gsig+(hg*16+hd)*64+d);
gp[0]=make_float4(gv[0],gv[1],gv[2],gv[3]);
gp[1]=make_float4(gv[4],gv[5],gv[6],gv[7]);
}
}

__global__ void __launch_bounds__(A1_NT,2)a1_main(A1P p){


constexpr int NI=A1_NI,NC=16-A1_NI,NJB=NC/2,NIT=NI*32,RPT=64*8/NIT;
extern __shared__ __align__(1024)uint8_t a1_sm[];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
A1_ST(tid==0,0);
const int hg=blockIdx.y,w=blockIdx.x;
const int Pc=p.max_pages*p.ps-p.L;
const int k0=w*p.C;
const int nk=max(0,min(p.C,Pc-k0));
const int ntb=(nk+64)>>6;
const uint32_t bar0=a1_su32(a1_sm),tile0=bar0+A1_TOFF;
const int sl=__ldg(p.seq_lens);
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
const int nv=max(0,min(nk,sl-k0));

const int wnt=min(sl/p.C,(int)gridDim.x-1);
const int jnt=w==wnt?sl-k0:-1;
const int ntl=(max(nk,jnt+1)+63)>>6;
int*spt=reinterpret_cast<int*>(a1_sm+A1_PTS);
const bool ptv=p.ps==1&&p.ptv;
if(warp<NI&&ptv){

for(int v=tid;v<(nk>>2);v+=NIT)a1_cp16(bar0+A1_PTS+16*v,p.page_table+k0+4*v);
if(tid<(nk&3))a1_cp4(bar0+A1_PTS+4*((nk&~3)+tid),p.page_table+k0+(nk&~3)+tid);
}
if(tid==0){
#pragma unroll 1
for(int t=0;t<ntb;t++)a1_mbar_init(bar0+8*t,NIT);
a1_mbar_init(bar0+A1_BNT,64);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
A1_ST(tid==0,1);
if(warp<NI){
asm volatile("cp.async.wait_all;" ::: "memory");
asm volatile("bar.sync 1, %0;" :: "r"(NIT): "memory");
const int sub=tid&7;
const int Hkv64=p.Hkv*64;
const uint8_t*kgb=p.kc+hg*128+sub*16;
const uint8_t*vgb=p.vc+hg*128+sub*16;
#pragma unroll 1
for(int t=0;t<ntl;t++){
#pragma unroll
for(int r=0;r<RPT;r++){
const int tok=(tid>>3)+r*(NIT/8);
const uint32_t ko=tile0+t*A1_TB+tok*128+((sub^((tok&1)<<2))<<4);
const uint32_t vo=ko-((sub^((tok&1)<<2))<<4)+8192+((sub^(((tok>>1)&3)<<1))<<4);
const int j=t*64+tok;
if(j<nv){
const int pos=k0+j;
const int row=ptv?spt[j]:p.ps==1?__ldg(p.page_table+pos):__ldg(p.page_table+pos/p.ps)*p.ps+pos%p.ps;
const long long go=(long long)row*Hkv64;
a1_cp16(ko,kgb+go);
a1_cp16(vo,vgb+go);
}else if(j!=jnt){
a1_cp16z(ko,p.kc);
a1_cp16z(vo,p.vc);
}
}
a1_cp_arrive(bar0+8*t);
}
A1_ST(tid==0,2);
}

const int cw=warp-NI,h=cw&1,jb=cw>>1,g=lane>>2,t4=lane&3;
float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
const float sc=p.scale2*ksc;
if(warp>=NI){
long long*scrow=reinterpret_cast<long long*>(a1_sm+A1_PTS-16);
if(jnt>=0&&cw<2&&lane==0)
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(a1_su32(scrow+cw)), "l"(p.cache_loc): "memory");
A1_WAIT();
if(jnt>=0&&cw<6)a1_newtok(p.qkv,p.kc,p.vc,p.gsig,p.Hq,p.Hkv,tile0,bar0,jnt,hg,cw,lane,ksc,vsc,scrow);
uint4 qr0,qr1;
{
const __nv_bfloat16*src=p.qkv+(hg*16+h*8+g)*64+16*t4;
qr0=*reinterpret_cast<const uint4*>(src);qr1=*reinterpret_cast<const uint4*>(src+8);
}

uint32_t qf[8];
{
const uint32_t wv[8]={qr0.x,qr0.y,qr0.z,qr0.w,qr1.x,qr1.y,qr1.z,qr1.w};
float x[16];
#pragma unroll
for(int i=0;i<8;i++){
const __nv_bfloat162 v2=*reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
x[2*i]=__low2float(v2);x[2*i+1]=__high2float(v2);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
#pragma unroll
for(int i=0;i<4;i++){
const uint32_t pk=a1_f2_e4m3x2(x[4*i]*r,x[4*i+1]*r)|(a1_f2_e4m3x2(x[4*i+2]*r,x[4*i+3]*r)<<16);
a1_cvt2(pk,qf[2*i],qf[2*i+1]);
}
}
A1_ST(tid==NIT,3);
float nm0=1e30f*sc,nm1=1e30f*sc;
const float thr_add=A1_TAU/sc;
const int kswz=((h*4+t4)^((g&1)<<2))<<4;
const int voff=(((h*4+(g>>1))^((t4&3)<<1))<<4)+((g&1)<<3);
const int nve=nv+(jnt>=0?1:0);
const int nblk=(nve+15)>>4;
for(int b=jb;b<nblk;b+=NJB){
const int t=b>>2,kb=(b&3)*16;
a1_mbar_wait(bar0+8*t,0);
if(b==(jnt>>4))a1_mbar_wait(bar0+A1_BNT,0);
A1_ST(b==jb&&lane==0&&cw==0,8);
A1_ST(b==nblk-1&&lane==0,9);
if(A1_NOCOMP)continue;
const uint32_t Ks=tile0+t*A1_TB,Vs=Ks+8192;
float sa[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=a1_lds128(Ks+(kb+g)*128+kswz);
const uint4 kc=a1_lds128(Ks+(kb+8+g)*128+kswz);
uint32_t a0[4],a1[4],a2[4],a3[4];
a1_cvt2(ka.x,a0[0],a0[2]);a1_cvt2(kc.x,a0[1],a0[3]);
a1_cvt2(ka.y,a1[0],a1[2]);a1_cvt2(kc.y,a1[1],a1[3]);
a1_cvt2(ka.z,a2[0],a2[2]);a1_cvt2(kc.z,a2[1],a2[3]);
a1_cvt2(ka.w,a3[0],a3[2]);a1_cvt2(kc.w,a3[1],a3[3]);
float s2[4]={0.f,0.f,0.f,0.f};
a1_mma16(sa,a0,qf[0],qf[1]);
a1_mma16(s2,a1,qf[2],qf[3]);
a1_mma16(sa,a2,qf[4],qf[5]);
a1_mma16(s2,a3,qf[6],qf[7]);
sa[0]+=s2[0];sa[1]+=s2[1];sa[2]+=s2[2];sa[3]+=s2[3];
}
const int nval=nve-t*64-kb;
if(nval<16){
if(g>=nval){sa[0]=-INFINITY;sa[1]=-INFINITY;}
if(8+g>=nval){sa[2]=-INFINITY;sa[3]=-INFINITY;}
}
if(__any_sync(~0u,fmaxf(sa[0],sa[2])>m0+thr_add||fmaxf(sa[1],sa[3])>m1+thr_add)){
float x0=fmaxf(sa[0],sa[2]),x1=fmaxf(sa[1],sa[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float c0=a1_ex2((m0-n0)*sc),c1=a1_ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
l0*=c0;l1*=c1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=c0;o[i][2]*=c0;o[i][1]*=c1;o[i][3]*=c1;}
}
const float p0=a1_ex2(fmaf(sa[0],sc,nm0)),p1=a1_ex2(fmaf(sa[1],sc,nm1));
const float p2=a1_ex2(fmaf(sa[2],sc,nm0)),p3=a1_ex2(fmaf(sa[3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=a1_movt(a1_h2(p0,p1)),pb1=a1_movt(a1_h2(p2,p3));
{
const int tA=kb+2*t4;
const uint2 vA=a1_lds64(Vs+tA*128+voff),vB=a1_lds64(Vs+(tA+1)*128+voff);
const uint2 vC=a1_lds64(Vs+(tA+8)*128+voff),vD=a1_lds64(Vs+(tA+9)*128+voff);
uint32_t a[4][4];
a1_cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
a1_cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
a1_cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
a1_cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
a1_cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
a1_cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
a1_cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
a1_cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)a1_mma16(o[mt],a[mt],pb0,pb1);
}
}
}

float lt0=l0,lt1=l1;
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
lt0+=__shfl_xor_sync(~0u,lt0,sh);
lt1+=__shfl_xor_sync(~0u,lt1,sh);
}
A1_ST(tid==NIT,4);
asm volatile("cp.async.wait_all;" ::: "memory");
__syncthreads();
A1_ST(tid==0,5);
float*mo=reinterpret_cast<float*>(a1_sm+A1_TOFF);
float*ml=mo+NC*8*64;
if(warp>=NI){
#pragma unroll
for(int e=0;e<2;e++){
float4*rp=reinterpret_cast<float4*>(mo+(cw*8+2*t4+e)*64+8*g);
rp[t4&1]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[(t4&1)^1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
}
if(g==0){
ml[(cw*8+2*t4)*2]=m0*sc;ml[(cw*8+2*t4)*2+1]=lt0;
ml[(cw*8+2*t4+1)*2]=m1*sc;ml[(cw*8+2*t4+1)*2+1]=lt1;
}
}
__syncthreads();
A1_ST(tid==0,7);
{
const int hh=tid>>8,qh=(tid>>5)&7,d=2*lane;
float M=-INFINITY;
#pragma unroll
for(int j=0;j<NJB;j++)M=fmaxf(M,ml[((j*2+hh)*8+qh)*2]);
float Ls=0.f,a0=0.f,a1=0.f;
#pragma unroll
for(int j=0;j<NJB;j++){
const int wi=j*2+hh;
const float f=a1_ex2(ml[(wi*8+qh)*2]-M);
Ls+=ml[(wi*8+qh)*2+1]*f;
const float2 v=*reinterpret_cast<const float2*>(mo+(wi*8+qh)*64+(d^(((qh>>1)&1)<<2)));
a0+=v.x*f;a1+=v.y*f;
}
const float inv=Ls>0.f?1.f/Ls:0.f;
const long long prow=(long long)(hg*16+hh*8+qh)*p.G+w;
*reinterpret_cast<float2*>(p.part+prow*64+d)=make_float2(a0*inv,a1*inv);
if(lane==0)p.lse[prow]=Ls>0.f?M+__log2f(Ls):-INFINITY;
}
A1_ST(tid==0,6);
}






#define A1_NP 5
#ifndef A1_DTH
#define A1_DTH 2
#endif
__global__ void __maxnreg__(56)a1_comb(A1P p){
constexpr int NW=16;
__shared__ __align__(16)float sm_a[NW][64];
__shared__ float sm_l[NW],sm_m[NW];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,hf=lane>>4;
const int hq=blockIdx.x,G=p.G;
const int dbx=G*(p.Hkv/2)+hq;
A1_STX(tid==0,dbx,0);

float*rp=p.part+((long long)hq*G+warp+16*hf)*64+4*(lane&15);
float*lse=p.lse+(long long)hq*G+warp;
float*gp=p.gsig+hq*64+2*lane;
const float vsc=__ldg(p.v_scale);
const int nr=warp<G?(G-warp+15)>>4:0;
const unsigned all=(1u<<nr)-1;
float m=-INFINITY,l=0.f;
float4 a=make_float4(0.f,0.f,0.f,0.f);
uint4 ob[A1_NP];
#pragma unroll
for(int j=0;j<A1_NP;j++)ob[j]=make_uint4(0u,0u,0u,0u);
A1_WAIT();
A1_STX(tid==0,dbx,4);
const uint32_t lb=((all>>lane)&1)?*(const uint32_t*)(lse+16*lane):0xff800000u;
#pragma unroll
for(int j=0;j<A1_NP;j++)if((all>>(2*j+hf))&1)ob[j]=*(const uint4*)(rp+j*32*64);
const uint2 gb=warp==0?*(const uint2*)gp:make_uint2(0u,0u);
#pragma unroll
for(int j=0;j<A1_NP;j++){
const bool mine=(all>>(2*j+hf))&1;
const float lsv=__uint_as_float(__shfl_sync(~0u,lb,2*j+hf));
const float ls=mine?lsv:-INFINITY;
const float mn=fmaxf(m,ls);
const float f=m==mn?1.f:a1_ex2(m-mn),wg=ls>-INFINITY?a1_ex2(ls-mn):0.f;
a.x=a.x*f+(wg!=0.f?__uint_as_float(ob[j].x)*wg:0.f);
a.y=a.y*f+(wg!=0.f?__uint_as_float(ob[j].y)*wg:0.f);
a.z=a.z*f+(wg!=0.f?__uint_as_float(ob[j].z)*wg:0.f);
a.w=a.w*f+(wg!=0.f?__uint_as_float(ob[j].w)*wg:0.f);
l=l*f+wg;
m=mn;
}
{
const float mo=__shfl_xor_sync(~0u,m,16),mn=fmaxf(m,mo);
const float f=mn>-INFINITY?a1_ex2(m-mn):0.f;
a.x*=f;a.y*=f;a.z*=f;a.w*=f;l*=f;
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
m=mn;
}
A1_STX(lane==0,dbx,8+warp);
if(lane<16)*reinterpret_cast<float4*>(&sm_a[warp][4*lane])=a;
if(lane==0){sm_m[warp]=m;sm_l[warp]=l;}
__syncthreads();
A1_STX(tid==0,dbx,2);
if(warp==0){
float M=-INFINITY;
#pragma unroll
for(int k=0;k<NW;k++)M=fmaxf(M,sm_m[k]);
float x0=0.f,x1=0.f,L=0.f;
#pragma unroll
for(int k=0;k<NW;k++){
const float f=a1_ex2(sm_m[k]-M);
const float2 v=*reinterpret_cast<const float2*>(&sm_a[k][2*lane]);
x0+=v.x*f;x1+=v.y*f;L+=sm_l[k]*f;
}
const float s=__fdividef(vsc,L);
x0*=s;x1*=s;
float ss=x0*x0+x1*x1;
#pragma unroll
for(int sh=1;sh<32;sh<<=1)ss+=__shfl_xor_sync(~0u,ss,sh);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
A1_STX(tid==0,dbx,3);
*reinterpret_cast<__nv_bfloat162*>(p.out+hq*64+2*lane)=
__floats2bfloat162_rn(x0*r*__uint_as_float(gb.x),x1*r*__uint_as_float(gb.y));
}
A1_STX(tid==0,dbx,1);
}

void a1_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor gsig,torch::Tensor out,torch::Tensor dbg,
int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,
int64_t G,int64_t C,int64_t mode){
A1P p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.gsig=gsig.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());
p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.C=C;p.L=L;
p.ptv=(reinterpret_cast<uintptr_t>(p.page_table)&15)==0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();
const int ntl=(int)((C+64)/64);
const int smem=A1_TOFF+(ntl<3?3:ntl)*A1_TB;
static int smem_set=0;
if(smem>smem_set){
cudaFuncSetAttribute(a1_main,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
smem_set=smem;
}
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(a1_comb,cudaFuncAttributePreferredSharedMemoryCarveout,100);
#if A1_CARVE
cudaFuncSetAttribute(a1_main,cudaFuncAttributePreferredSharedMemoryCarveout,100);
#endif
carve=true;
}
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)G,(unsigned)(Hkv/2));
cfg.blockDim=dim3(A1_NT);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cfg.attrs=attr;cfg.numAttrs=1;
if(!(mode&8))cudaLaunchKernelEx(&cfg,a1_main,p);
if(mode&4)return;
cfg.gridDim=dim3((unsigned)Hq);
cfg.blockDim=dim3(512);
cfg.dynamicSmemBytes=0;
cudaLaunchKernelEx(&cfg,a1_comb,p);
}
"""
_A1_EXT = None
_A1_LOCK = threading.Lock()
A1_NTL = 13
def _a1_ext():
 global _A1_EXT
 with _A1_LOCK:
  if _A1_EXT is None:
   major, minor = torch.cuda.get_device_capability()
   arch = f"{major}.{minor}" + ("a" if major == 9 else "")
   saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
   os.environ["TORCH_CUDA_ARCH_LIST"] = arch
   try:
    flags = ["-O3", "-lineinfo"] + os.environ.get("A1_FLAGS", "").split()
    tag = hashlib.sha1((_A1_CPP + _A1_CUDA + " ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("A1_PTXAS_V"):
     flags.append("-Xptxas=-v")
    _A1_EXT = load_inline(name=f"att1d_{major}{minor}_{tag}", cpp_sources=_A1_CPP, cuda_sources=_A1_CUDA,
 functions=["a1_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("A1_VERBOSE")))
   finally:
    if saved is None:
     os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
     os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _A1_EXT
_A1_SCRATCH = {}
A1_MODE = int(os.environ.get("A1_MODE", "0"))
A1_DBG = {}
def _a1_split(cfg, max_pages, G):
 pc = max_pages * cfg["page_size"] - cfg["q_len"]
 c = (pc + G - 1) // G
 return (c + 15) & ~15
def a1_supported(cfg, max_pages=None, G=132):
 if not (cfg["window"] == 0 and cfg["q_len"] == 1 and cfg["batch"] == 1 and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0):
  return False
 if G > 160:
  return False
 if max_pages is not None and _a1_split(cfg, max_pages, G) + 1 > A1_NTL * 64:
  return False
 return True
def a1_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 C = _a1_split(cfg, page_table.shape[1], G)
 assert a1_supported(cfg) and C + 1 <= A1_NTL * 64
 key = (str(dev), hq, hkv)
 sc = _A1_SCRATCH.get(key)
 if sc is None:
  part = torch.full((hq * G * 64,), -1, dtype=torch.int32, device=dev).view(torch.float32)
  lse = torch.full((hq * G,), -1, dtype=torch.int32, device=dev).view(torch.float32)
  gsig = torch.full((hq * 64,), -1, dtype=torch.int32, device=dev).view(torch.float32)
  dbg = torch.zeros(((hkv // 2) * G + hq) * 32 + 32 * 1024, dtype=torch.int64, device=dev)
  sc = _A1_SCRATCH[key] = (part, lse, gsig, dbg)
  A1_DBG[key] = dbg
 part, lse, gsig, dbg = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 _a1_ext().a1_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 part, lse, gsig, out, dbg, L, hq, hkv, cfg["page_size"], float(cfg["qk_scale_factor"]),
 float(cfg["sm_scale"]), G, C, A1_MODE)
 return out
def _at8_wgmma_src():
 out = []
 regs = ",".join(f"%{i}" for i in range(64))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(64))
 out.append(
 "AT8_DEV void at8_qk128(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int acc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %69, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {{{regs}}}, {{%64,%65,%66,%67}}, %68, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'
 "}\n")
 regs = ",".join(f"%{i}" for i in range(36))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(36))
 out.append(
 "AT8_DEV void at8_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 return "".join(out)
_AT8_CPP = r"""
#include <torch/extension.h>
void at8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t dbg,
torch::Tensor trace);
"""
_AT8_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define AT8_DEV __device__ __forceinline__
#define AT8_EPS 1e-5f
#define AT8_L 8
#ifndef AT8_PDL
#define AT8_PDL 1
#endif
#ifndef AT8_SUSP
#define AT8_SUSP 20000
#endif
#ifndef AT8_STG
#define AT8_STG 4
#endif
#ifndef AT8_NVT
#define AT8_NVT 4
#endif
#ifndef AT8_LA
#define AT8_LA 3
#endif
#ifndef AT8_PEN
#define AT8_PEN 1024
#endif





#ifndef AT8_OFF
#define AT8_OFF -3.f
#endif
#ifndef AT8_TH
#define AT8_TH 11.5f
#endif
#ifndef AT8_PREG
#define AT8_PREG 96
#endif
#ifndef AT8_TREG
#define AT8_TREG 80
#endif
#ifndef AT8F_LIN
#define AT8F_LIN 0
#endif
#ifndef AT8F_PP
#define AT8F_PP 0
#endif
#ifndef AT8_CREG
#define AT8_CREG 168
#endif

struct AT8Params{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*part;
float*lse;
__nv_bfloat16*out;
int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;
int pen;
float scale2;
int dbg;
long long*trace;
};

AT8_DEV uint32_t at8_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
AT8_DEV void at8_cp16(uint32_t dst,const void*src,int n){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n): "memory");
}
template<int DBG>AT8_DEV void at8_cp16f(uint32_t dst,const void*src){
if constexpr(DBG&1)asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(src): "memory");
else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src): "memory");
}
AT8_DEV void at8_cp_arrive(uint32_t bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar): "memory");
}
AT8_DEV void at8_mbar_init(uint32_t bar,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(n): "memory");
}
AT8_DEV void at8_mbar_arrive(uint32_t bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar): "memory");
}
AT8_DEV bool at8_try_wait(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par): "memory");
return ok!=0;
}
AT8_DEV bool at8_try_wait_h(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par), "r"(AT8_SUSP): "memory");
return ok!=0;
}
AT8_DEV void at8_wait_h(uint32_t bar,int par){while(!at8_try_wait_h(bar,par)){}}
AT8_DEV void at8_wait_sleep(uint32_t bar,int par){
while(!at8_try_wait(bar,par))__nanosleep(256);
}
#ifdef AT8_NOWAIT
AT8_DEV void at8_pdl_wait(){}
#else
AT8_DEV void at8_pdl_wait(){asm volatile("griddepcontrol.wait;" ::: "memory");}
#endif
AT8_DEV void at8_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
AT8_DEV void at8_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
AT8_DEV void at8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n): "memory");}
AT8_DEV void at8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
AT8_DEV void at8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>AT8_DEV void at8_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");}
template<int N>AT8_DEV void at8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}
AT8_DEV void at8_pinpa(uint32_t(&x)[4][4]){
#pragma unroll
for(int i=0;i<4;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("" : "+r"(x[i][j])::"memory");
}

AT8_DEV uint64_t at8_desc(uint32_t saddr){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)1<<16)|(64ull<<32)|(1ull<<62);
}
AT8_DEV void at8_ldsm_t4(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3): "r"(a): "memory");
}
AT8_DEV void at8_stsm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3): "memory");
}
AT8_DEV void at8_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v): "memory");}
AT8_DEV uint32_t at8_h2(float lo,float hi){uint32_t r;asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r): "f"(hi), "f"(lo));return r;}
AT8_DEV uint32_t at8_hmax(uint32_t a,uint32_t b){uint32_t r;asm("max.f16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
AT8_DEV uint32_t at8_hfma(uint32_t a,uint32_t b,uint32_t c){uint32_t r;asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r): "r"(a), "r"(b), "r"(c));return r;}
AT8_DEV float at8_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
AT8_DEV uint32_t at8_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}

AT8_DEV void at8_sincos(float pos,float invf,float*sn,float*cs){
const float ang=__fmul_rn(pos,invf);
const double k=rint((double)ang*0.15915494309189535);
const float r=(float)fma(-k,6.283185307179586,(double)ang);
__sincosf(r,sn,cs);
}

@@WGMMA@@

#ifdef AT8_TRACE
#define AT8_TRN 64

#define AT8_TS(k, tt) do { if (blockIdx.x == p.dbg >> 8 && blockIdx.y == 0 && lane == 0 && (tt) >= 0 && (tt) < AT8_TRN) p.trace[((warp * AT8_TRN) + (tt)) * 8 + (k)] = clock64(); } while (0)
#else
#define AT8_TS(k, tt) do {} while (0)
#endif


AT8_DEV void at8_range(const AT8Params&p,int seq,int&n,int&st){
#ifdef AT8_NC2
n=seq+AT8_L;
#else
n=seq;
#endif
st=0;
}


AT8_DEV void at8_prefix(const AT8Params&p,int*offs,int*sst,int*sseq,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
int n=0,st=0,seq=0;
if(b<p.B){seq=p.seq_lens[b];at8_range(p,seq,n,st);}
const int nw=b<p.B?n+p.pen:0;
int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B){offs[b]=carry+x-nw;if(sst){sst[b]=st;sseq[b]=seq;}}
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}

AT8_DEV int at8_chunk(const AT8Params&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}


struct AT8Cur{int b,ti,nt,sg0,sg1,seq;};

AT8_DEV int at8_lds(const int*a){int v;asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v): "r"(at8_su32(a)));return v;}
template<int TT>
AT8_DEV void at8_cur_set(AT8Cur&c,const int*offs,const int*sst,const int*sseq,const int*gsm,int pen){
const int g0=at8_lds(gsm),g1=at8_lds(gsm+1);
c.seq=sseq[c.b];
const int st=sst[c.b];
const int rs0=offs[c.b]+pen;
c.sg0=max(g0,rs0)-rs0+st;
c.sg1=min(g1,offs[c.b+1])-rs0+st;
c.nt=(c.sg1-c.sg0+TT-1)/TT;
}
template<int TT>
AT8_DEV void at8_cur_adv(AT8Cur&c,int k,int bend,const int*offs,const int*sst,const int*sseq,const int*gsm,int pen){
c.ti+=k;
while(c.b<bend&&c.ti>=c.nt){
c.ti-=c.nt;
c.b++;
if(c.b<bend)at8_cur_set<TT>(c,offs,sst,sseq,gsm,pen);
}
}

AT8_DEV int at8_count_tiles(const int*offs,int blo,int bend,int g0,int g1,int pen){
int n=0;
for(int b=blo;b<bend;b++){
const int rs0=offs[b]+pen;
n+=(min(g1,offs[b+1])-max(g0,rs0)+127)/128;
}
return n;
}

template<int STG,int NVT,int PREG,int CREG,int DBG>
__global__ void __launch_bounds__(512,1)at8_main(AT8Params p){
constexpr int TT=128;
constexpr int SLOT=TT*256;
constexpr int VTH=72*128;
constexpr int VTB=2*VTH;
extern __shared__ uint8_t at8_smem_raw[];
uint8_t*smem=at8_smem_raw+((1024u-(at8_su32(at8_smem_raw)&1023u))&1023u);
uint8_t*vt=smem+STG*SLOT;
uint64_t*bars=(uint64_t*)(vt+NVT*VTB);
int*offs=(int*)(bars+2*STG+2*NVT);
int*sst=offs+(p.B+1);
int*sseq=sst+p.B;
int*rowbuf=sseq+p.B;
float*sc2s=(float*)(rowbuf+4*128);
int*gsm=(int*)(sc2s+1);
const uint32_t land0=at8_su32(bars),empty0=land0+8*STG,vfull0=empty0+8*STG,vte0=vfull0+8*NVT;
const uint32_t ring0=at8_su32(smem),vt0=at8_su32(vt);

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int hg=blockIdx.y,w=blockIdx.x;
if(warp==0)at8_prefix(p,offs,sst,sseq,lane);

for(int i=tid*16;i<NVT*VTB;i+=512*16){
const uint32_t v=((i%VTH)>=64*128)?0x38383838u:0u;
*reinterpret_cast<uint4*>(vt+i)=make_uint4(v,v,v,v);
}
at8_fence_async();
if(tid==32){
for(int s=0;s<STG;s++){at8_mbar_init(land0+8*s,132);at8_mbar_init(empty0+8*s,12);}
for(int s=0;s<NVT;s++){at8_mbar_init(vfull0+8*s,4);at8_mbar_init(vte0+8*s,8);}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
const int N=offs[p.B];
const int chunk=at8_chunk(p,N);
if(w*chunk>=N)return;
const int g0=w*chunk,g1=min(N,g0+chunk);
if(tid==0){gsm[0]=g0;gsm[1]=g1;}
__syncthreads();
int blo=0;
{
int lo=0,hi=p.B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
blo=lo;
}
int bend=blo;
while(bend<p.B&&offs[bend]+p.pen<g1)bend++;
const int Hkv64=p.Hkv*64;

if(warp<4){
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PREG));
const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);



const int sub=lane&7,r4=lane>>3,q0=32*warp;


const uint32_t koff=hg*128+sub*16;
#define AT8_ROWL (at8_su32(rowbuf) + (q0 + lane) * 4)
auto clamp_pos=[&](const AT8Cur&cc)->int{
return max(0,min(cc.sg0+cc.ti*TT+q0+lane,min(cc.seq,cc.sg1)-1));
};
auto prefetch_row=[&](const AT8Cur&cc,int k){
const int pos=clamp_pos(cc);
const int*src=p.page_table+(long long)min(cc.b,p.B-1)*p.max_pages+(p.ps==1?pos:pos/p.ps);
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(AT8_ROWL+(k&3)*512), "l"(src): "memory");
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
AT8Cur gc;
gc.b=blo;gc.ti=0;
gc.nt=0;gc.sg0=0;gc.sg1=1;gc.seq=1;
if(blo<bend){at8_cur_set<TT>(gc,offs,sst,sseq,gsm,p.pen);at8_cur_adv<TT>(gc,0,bend,offs,sst,sseq,gsm,p.pen);}
AT8Cur pc=gc;
#pragma unroll 1
for(int k=0;k<4;k++){prefetch_row(pc,k);at8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,gsm,p.pen);}
for(int gti=0;gti<ntiles;gti++){
{

const int slot=gti%STG;
AT8_TS(0,gti);
if(gti>=STG)at8_wait_h(empty0+8*slot,((gti/STG)-1)&1);
AT8_TS(1,gti);
const uint32_t kd=ring0+slot*SLOT,ldl=land0+8*slot;
int rA;
{
asm volatile("cp.async.wait_group 3;\n" ::: "memory");
uint32_t e;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(e): "r"(AT8_ROWL+(gti&3)*512): "memory");
rA=p.ps==1?(int)e:(int)e*p.ps+clamp_pos(gc)%p.ps;
}
const int tbase=gc.sg0+gc.ti*TT;
const int ngather=gc.sg1-tbase;
uint32_t lb0,lb1;
asm volatile("mov.b32 %0, %1;" : "=r"(lb0): "r"((uint32_t)((q0+r4)*128+((sub^r4)<<4))));
asm volatile("mov.b32 %0, %1;" : "=r"(lb1): "r"((uint32_t)((q0+r4)*128+((sub^(r4+4))<<4))));
const uint32_t kb0=kd+lb0,kb1=kd+lb1;
if(ngather>=q0+32){
#pragma unroll
for(int it=0;it<8;it++){
const int row=__shfl_sync(~0u,rA,it*4+r4);
const size_t ro=(size_t)(uint32_t)row*(uint32_t)Hkv64+koff;
const uint32_t dk=(it&1?kb1:kb0)+it*512;
at8_cp16f<DBG>(dk,p.kc+ro);
at8_cp16f<DBG>(dk+TT*128,p.vc+ro);
}
}else{
#pragma unroll
for(int it=0;it<8;it++){
const int tok=q0+it*4+r4;
const int row=__shfl_sync(~0u,rA,it*4+r4);
const size_t ro=(size_t)(uint32_t)row*(uint32_t)Hkv64+koff;
{
const int n=(tok<ngather&&!(DBG&1))?16:0;
const uint32_t dk=(it&1?kb1:kb0)+it*512;
at8_cp16(dk,p.kc+ro,n);
at8_cp16(dk+TT*128,p.vc+ro,n);
}
}
}
at8_cp_arrive(ldl);
__syncwarp();
if(lane==0)at8_mbar_arrive(ldl);
AT8_TS(2,gti);
prefetch_row(pc,gti);
at8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,gsm,p.pen);
at8_cur_adv<TT>(gc,1,bend,offs,sst,sseq,gsm,p.pen);
}
}
}else if(warp>=12){



asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(AT8_TREG));
const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);
const int tw=warp-12,th=tw>>1;
const int qm=lane>>3,rr=lane&7;
const int dsel=((qm&1)==0)?(rr<4?2*rr:2*rr+1):(rr<4?2*rr+1:2*rr);
const uint32_t selA=(lane>>2)<4?0x6420u:0x7531u,selB=selA^0x1111u;
for(int gt=0;gt<ntiles;gt++){
const int slot=gt%STG,vb=gt%NVT;
at8_wait_h(land0+8*slot,(gt/STG)&1);
if(gt>=NVT)at8_wait_h(vte0+8*vb,((gt/NVT)-1)&1);
if constexpr((DBG&2)==0){
uint32_t w[2][4][4];
#pragma unroll
for(int db=0;db<2;db++){
const int wl=2*(tw&1)+db;
const uint32_t la=ring0+slot*SLOT+TT*128+lane*128+((((th*4+wl)^(lane&7)))<<4);
#pragma unroll
for(int kb=0;kb<4;kb++)at8_ldsm_t4(la+kb*4096,w[db][kb][0],w[db][kb][1],w[db][kb][2],w[db][kb][3]);
}
#pragma unroll
for(int db=0;db<2;db++){
const int wl=2*(tw&1)+db;
const uint32_t sa=vt0+vb*VTB+th*VTH+wl*2048+dsel*128+(((qm>>1)^(dsel&7))<<4);
#pragma unroll
for(int kb=0;kb<4;kb++)
at8_stsm4(sa^(kb<<5),__byte_perm(w[db][kb][0],w[db][kb][1],selA),__byte_perm(w[db][kb][0],w[db][kb][1],selB),
__byte_perm(w[db][kb][2],w[db][kb][3],selA),__byte_perm(w[db][kb][2],w[db][kb][3],selB));
}
}
at8_fence_async();
__syncwarp();
if(lane==0){at8_mbar_arrive(empty0+8*slot);at8_mbar_arrive(vfull0+8*vb);}
}
}else{

asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CREG));
const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);
const int h=(warp-4)>>2,wl=(warp-4)&3;
const int g=lane>>2,t=lane&3;
if(AT8F_PP&&h==1&&ntiles>0)at8_bar_arrive(1,256);
at8_pdl_wait();
const float scale2=p.scale2*(*p.k_scale);
const float sc2c=scale2;
if(tid==128)*sc2s=scale2;
int gt=0;
uint32_t pa[4][4];
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;
float s[64];




if constexpr((DBG&2)!=0){
{
for(int i=0;i<ntiles;i++){
at8_wait_h(vfull0+8*(i%NVT),(i/NVT)&1);
__syncwarp();
if(lane==0){at8_mbar_arrive(empty0+8*(i%STG));at8_mbar_arrive(vte0+8*(i%NVT));}
}
return;
}
}
for(int b=blo;b<bend;b++){
const int seq=sseq[b],st=sst[b];
const int rs0=offs[b]+p.pen;
const int sg0=max(at8_lds(gsm),rs0)-rs0+st;
const int sg1=min(at8_lds(gsm+1),offs[b+1])-rs0+st;
const int nt=(sg1-sg0+TT-1)/TT;
#ifdef AT8F_PF
{
const char*q0=reinterpret_cast<const char*>(p.qkv+(long long)(b*AT8_L)*p.rs);
const int nl=(AT8_L*p.rs*2)>>7;
for(int i=tid-128;i<nl;i+=256)asm volatile("prefetch.global.L2 [%0];" ::"l"(q0+((long long)i<<7)));
}
#endif

uint32_t qa[2][4];
{
const int qh=hg*16+h*8+g;
#pragma unroll
for(int rr=0;rr<2;rr++){
const int tok=2*wl+rr;
const __nv_bfloat16*src=p.qkv+(long long)(b*AT8_L+tok)*p.rs+qh*64+4*t;
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const uint2 raw=*reinterpret_cast<const uint2*>(src+16*q4);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){
const int d=16*q4+4*t+2*pr;
float sn,cs;
at8_sincos(fp,p.inv_freq[d>>1],&sn,&cs);
const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];
x[4*q4+2*pr]=a0*cs-a1*sn;
x[4*q4+2*pr+1]=a0*sn+a1*cs;
}
}
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=at8_f2_e4m3x2(x[4*q4],x[4*q4+1])|(at8_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);
qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
}
}

const int tA=2*wl,tB=2*wl+1;
const int lo0=p.window?(seq+tA-p.window+1):0,lo1=p.window?(seq+tB-p.window+1):0;
const int hi0=min(seq+tA,sg1-1),hi1=min(seq+tB,sg1-1);
const int lo_max=p.window?(seq+AT8_L-p.window):0;
const int hi_min=min(seq,sg1-1);
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f,of0=0.f,of1=0.f,mx0=0.f,mx1=0.f;




auto local_max=[&](int ti)->bool{
const int tbase=sg0+ti*TT;
if((tbase<lo_max)||(tbase+TT-1>hi_min)){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}
float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){
ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));
mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));
}
mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]))*sc2c;
mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]))*sc2c;
return __any_sync(~0u,mx0>m0+AT8_TH||mx1>m1+AT8_TH);
};
auto local_max_nomask=[&](){
float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){
ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));
mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));
}
mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]))*sc2c;
mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]))*sc2c;
};

auto bump_max=[&](float&c0,float&c1){
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float mn0=fmaxf(mx0,m0),mn1=fmaxf(mx1,m1);
c0=at8_ex2(m0-mn0);c1=at8_ex2(m1-mn1);
m0=mn0;m1=mn1;
of0=AT8_OFF-mn0;of1=AT8_OFF-mn1;
};

{
const int slot=gt%STG;
at8_wait_h(vfull0+8*(gt%NVT),(gt/NVT)&1);
at8_wg_fence();
const uint64_t kdesc=at8_desc(ring0+slot*SLOT+h*64);
at8_qk128(s,qa[0],kdesc,0);
at8_qk128(s,qa[1],kdesc+2,1);
at8_wg_commit();
at8_wg_wait<0>();
at8_pin(s);
__syncwarp();
if(lane==0)at8_mbar_arrive(empty0+8*slot);
float c0,c1;
local_max(0);
bump_max(c0,c1);
}



auto exps_lin=[&](float sc8)->uint32_t{
const float zo0=fmaf(of0,8.f,1592.f),zo1=fmaf(of1,8.f,1592.f);
uint32_t hm=0x66006600u;
#pragma unroll
for(int ks=0;ks<4;ks++){
uint32_t hh[8];
#pragma unroll
for(int pr=0;pr<8;pr++){
const int q=2*pr,j=4*ks+(q>>2),e=q&3;
const float zo=(e<2)?zo0:zo1;
uint32_t x=at8_h2(fmaf(s[4*j+e],sc8,zo),fmaf(s[4*j+e+1],sc8,zo));
x=at8_hmax(x,at8_hfma(x,0x38003800u,0x62086208u));
x=at8_hmax(x,at8_hfma(x,0x34003400u,0x64846484u));
x=at8_hmax(x,0x66006600u);
hm=at8_hmax(hm,x);
hh[pr]=x;
}
pa[ks][0]=__byte_perm(hh[0],hh[2],0x6420);
pa[ks][1]=__byte_perm(hh[1],hh[3],0x6420);
pa[ks][2]=__byte_perm(hh[4],hh[6],0x6420);
pa[ks][3]=__byte_perm(hh[5],hh[7],0x6420);
}
return hm;
};
auto exps=[&](float sc2){
#pragma unroll
for(int ks=0;ks<4;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
pp[q]=at8_ex2(fmaf(s[4*j+e],sc2,(e<2)?of0:of1));
}
pa[ks][0]=at8_f2_e4m3x2(pp[0],pp[1])|(at8_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=at8_f2_e4m3x2(pp[2],pp[3])|(at8_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=at8_f2_e4m3x2(pp[8],pp[9])|(at8_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=at8_f2_e4m3x2(pp[10],pp[11])|(at8_f2_e4m3x2(pp[14],pp[15])<<16);
}
};
for(int ti=0;ti<nt;ti++,gt++){




float sc2=sc2c;
if(AT8F_PP){
at8_bar(1+h,256);
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(sc2): "r"(at8_su32(sc2s)): "memory");
}
AT8_TS(2,gt);
const bool nx=ti+1<nt;
const int vj=gt%NVT,slotn=(gt+1)%STG;
AT8_TS(4,gt);
bool bump;
{
const int tbase=sg0+ti*TT;
if(ti>0&&((tbase<lo_max)||(tbase+TT-1>hi_min))){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}
#if AT8F_LIN
const uint32_t hm=exps_lin(8.f*sc2);
#else
exps(sc2);
#endif



uint32_t sat=0;
#pragma unroll
for(int ks=0;ks<4;ks++)
#pragma unroll
for(int r=0;r<4;r++)sat|=AT8F_LIN?0u:pa[ks][r]+0x04040404u;



if(AT8F_PP&&!(h==1&&gt==ntiles-1))at8_bar_arrive(1+(h^1)+(int)((sat&0x7f7f7f7fu)>>31),256);
#if AT8F_LIN
bump=__any_sync(~0u,((hm&0xffffu)>=0x667Cu)||((hm>>16)>=0x667Cu));
#else
bump=__any_sync(~0u,(sat&0x80808080u)!=0u);
#endif
}
AT8_TS(0,gt);
if(bump){
float c0,c1;
local_max_nomask();
bump_max(c0,c1);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
#if AT8F_LIN
exps_lin(8.f*sc2);
#else
exps(sc2);
#endif
}
AT8_TS(3,gt);


if(nx)at8_wait_h(vfull0+8*((gt+1)%NVT),((gt+1)/NVT)&1);
const uint64_t kdesc=at8_desc(nx?ring0+slotn*SLOT+h*64:vt0+vj*VTB);
const uint64_t vdesc=at8_desc(vt0+vj*VTB+h*VTH);
at8_pin(o);
at8_wg_fence();
at8_qk128(s,qa[0],kdesc,0);
at8_qk128(s,qa[1],kdesc+2,1);
#pragma unroll
for(int ks=0;ks<4;ks++)at8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
at8_wg_commit();
AT8_TS(7,gt);



at8_wg_wait<0>();
at8_pin(s);
at8_pin(o);
at8_pinpa(pa);
AT8_TS(5,gt);
__syncwarp();
if(lane==0){at8_mbar_arrive(vte0+8*vj);if(nx)at8_mbar_arrive(empty0+8*slotn);}
AT8_TS(6,gt);
}

const float l0=o[32],l1=o[34];
const float inv0=l0>0.f?1.f/l0:0.f,inv1=l1>0.f?1.f/l1:0.f;
const int slotp=w+b;
const long long prA=((long long)(hg*p.nslots+slotp)*AT8_L+tA)*16+h*8+g;
const long long prB=((long long)(hg*p.nslots+slotp)*AT8_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);
*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);
}
if(t==0){
p.lse[prA]=l0>0.f?m0+__log2f(l0)-AT8_OFF:-INFINITY;
p.lse[prB]=l1>0.f?m1+__log2f(l1)-AT8_OFF:-INFINITY;
}
}
}
}

AT8_DEV float at8_e4m3f(uint32_t byte2){
uint32_t h;asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h): "h"((unsigned short)byte2));
return __half2float(__ushort_as_half((unsigned short)(h&0xffffu)));
}




__global__ void __launch_bounds__(256)at8_combine_t(AT8Params p){
constexpr int CK=8;
asm volatile("griddepcontrol.launch_dependents;");
__shared__ int offs[1025];
__shared__ float kn[AT8_L][2][64],vn[AT8_L][2][64];
const int tid=threadIdx.x,lane=tid&31,hl=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,hg=blockIdx.y,head=hg*16+hl;
const int b=tkn/AT8_L,tok=tkn%AT8_L;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)at8_prefix(p,offs,nullptr,nullptr,lane);
const int seq=p.seq_lens[b];
__syncthreads();
const int N=offs[p.B];
const int chunk=at8_chunk(p,N);
const int r0=offs[b]+p.pen;
const int wlo=r0/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=offs[b+1]>r0?whi-wlo+1:0;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AT8_L+tok)*16+hl;
const long long rstep=(long long)AT8_L*16;
const float ksc_inv=1.f/ *p.k_scale,vsc_inv=1.f/ *p.v_scale;
const long long crow=p.cache_loc[b*AT8_L+(tid>>5)];
asm volatile("griddepcontrol.wait;" ::: "memory");

const uint2 graw=*reinterpret_cast<const uint2*>(gsrc);
const uint2 qraw=*reinterpret_cast<const uint2*>(p.qkv+(long long)tkn*p.rs+head*64+ln*4);
const int r_=tid>>4,j_=r_>>1;
const __nv_bfloat16*nsrc=p.qkv+(long long)(b*AT8_L+j_)*p.rs+(p.Hq+hg*2+(r_&1))*64+ln*4;
const uint2 kraw=*reinterpret_cast<const uint2*>(nsrc);
const uint2 vraw=*reinterpret_cast<const uint2*>(nsrc+p.Hkv*64);
float lv[CK];
float4 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const long long ri=rbase+(k<ns?k:0)*rstep;
if(ns>0){lv[k]=p.lse[ri];pv[k]=*reinterpret_cast<const float4*>(p.part+ri*64+ln*4);}
else{lv[k]=-INFINITY;pv[k]=make_float4(0.f,0.f,0.f,0.f);}
}
#pragma unroll
for(int k=0;k<CK;k++)if(k>=ns)lv[k]=-INFINITY;
{
const int r=r_,j=j_,kl=r&1,kvh=hg*2+kl;
float x[4],y[4];
{
const __nv_bfloat162 a01=*reinterpret_cast<const __nv_bfloat162*>(&kraw.x),a23=*reinterpret_cast<const __nv_bfloat162*>(&kraw.y);
const __nv_bfloat162 b01=*reinterpret_cast<const __nv_bfloat162*>(&vraw.x),b23=*reinterpret_cast<const __nv_bfloat162*>(&vraw.y);
x[0]=__low2float(a01);x[1]=__high2float(a01);x[2]=__low2float(a23);x[3]=__high2float(a23);
y[0]=__low2float(b01);y[1]=__high2float(b01);y[2]=__low2float(b23);y[3]=__high2float(b23);
}
float ss=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+x[3]*x[3];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rn=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<4;i++)x[i]*=rn;
if(p.rope){
const float fp=(float)(seq+j);
#pragma unroll
for(int pr=0;pr<2;pr++){
float sn,cs;
at8_sincos(fp,p.inv_freq[2*ln+pr],&sn,&cs);
const float a0=x[2*pr],a1=x[2*pr+1];
x[2*pr]=a0*cs-a1*sn;x[2*pr+1]=a0*sn+a1*cs;
}
}
const uint32_t kp=at8_f2_e4m3x2(x[0]*ksc_inv,x[1]*ksc_inv)|(at8_f2_e4m3x2(x[2]*ksc_inv,x[3]*ksc_inv)<<16);
const uint32_t vp=at8_f2_e4m3x2(y[0]*vsc_inv,y[1]*vsc_inv)|(at8_f2_e4m3x2(y[2]*vsc_inv,y[3]*vsc_inv)<<16);
#pragma unroll
for(int i=0;i<4;i++){kn[j][kl][4*ln+i]=at8_e4m3f(kp>>(8*i));vn[j][kl][4*ln+i]=at8_e4m3f(vp>>(8*i));}
if(j==tok){
*reinterpret_cast<uint32_t*>(p.kc+crow*(p.Hkv*64)+kvh*64+ln*4)=kp;
*reinterpret_cast<uint32_t*>(p.vc+crow*(p.Hkv*64)+kvh*64+ln*4)=vp;
}
}
float qv[4];
{
const __nv_bfloat162 a01=*reinterpret_cast<const __nv_bfloat162*>(&qraw.x),a23=*reinterpret_cast<const __nv_bfloat162*>(&qraw.y);
qv[0]=__low2float(a01);qv[1]=__high2float(a01);qv[2]=__low2float(a23);qv[3]=__high2float(a23);
float ss=qv[0]*qv[0]+qv[1]*qv[1]+qv[2]*qv[2]+qv[3]*qv[3];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rn=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<4;i++)qv[i]*=rn;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int pr=0;pr<2;pr++){
float sn,cs;
at8_sincos(fp,p.inv_freq[2*ln+pr],&sn,&cs);
const float a0=qv[2*pr],a1=qv[2*pr+1];
qv[2*pr]=a0*cs-a1*sn;qv[2*pr+1]=a0*sn+a1*cs;
}
}
const uint32_t qp=at8_f2_e4m3x2(qv[0],qv[1])|(at8_f2_e4m3x2(qv[2],qv[3])<<16);
#pragma unroll
for(int i=0;i<4;i++)qv[i]=at8_e4m3f(qp>>(8*i));
}
__syncthreads();
const float scale2=p.scale2*(*p.k_scale);
const int kl=hl>>3;
float xs[AT8_L];
float mn=-INFINITY;
#pragma unroll
for(int j=0;j<AT8_L;j++){
float d=qv[0]*kn[j][kl][4*ln]+qv[1]*kn[j][kl][4*ln+1]+qv[2]*kn[j][kl][4*ln+2]+qv[3]*kn[j][kl][4*ln+3];
d+=__shfl_xor_sync(~0u,d,1);d+=__shfl_xor_sync(~0u,d,2);
d+=__shfl_xor_sync(~0u,d,4);d+=__shfl_xor_sync(~0u,d,8);
#ifdef AT8_NC2
xs[j]=-INFINITY;
#else
xs[j]=j<=tok?d*scale2:-INFINITY;
#endif
mn=fmaxf(mn,xs[j]);
}
float ln_=0.f;
float4 on=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int j=0;j<AT8_L;j++){
const float e=xs[j]>-INFINITY?at8_ex2(xs[j]-mn):0.f;
ln_+=e;
on.x+=e*vn[j][kl][4*ln];on.y+=e*vn[j][kl][4*ln+1];on.z+=e*vn[j][kl][4*ln+2];on.w+=e*vn[j][kl][4*ln+3];
}
float m=mn;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
const float fn=mn>-INFINITY?at8_ex2(mn-m):0.f;
float4 acc=make_float4(on.x*fn,on.y*fn,on.z*fn,on.w*fn);
float l=ln_*fn;
#pragma unroll
for(int k=0;k<CK;k++){
const float wk=lv[k]>-INFINITY?at8_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*wk;acc.y+=pv[k].y*wk;acc.z+=pv[k].z*wk;acc.w+=pv[k].w*wk;l+=wk;
}
for(int i=CK;i<ns;i++){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mm=fmaxf(m,lsv);
const float f=at8_ex2(m-mm),wk=at8_ex2(lsv-mm);
acc.x=acc.x*f+ov.x*wk;acc.y=acc.y*f+ov.y*wk;acc.z=acc.z*f+ov.z*wk;acc.w=acc.w*f+ov.w*wk;
l=l*f+wk;m=mm;
}
const float sc=*p.v_scale/l;
acc.x*=sc;acc.y*=sc;acc.z*=sc;acc.w*=sc;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}

template<int STG,int NVT,int PREG,int CREG,int DBG>
static void at8_launch(const AT8Params&p,int G,cudaStream_t stream){
const int smem=1024+STG*128*256+NVT*2*72*128+(2*STG+2*NVT)*8+(3*p.B+1)*4+4*128*4+16;
static int set=0;
if(set!=smem){
cudaFuncSetAttribute(at8_main<STG,NVT,PREG,CREG,DBG>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
set=smem;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G,p.Hkv/2);
cfg.blockDim=dim3(512);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=AT8_PDL;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,at8_main<STG,NVT,PREG,CREG,DBG>,p);
}

void at8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t dbg,
torch::Tensor trace){
AT8Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.pen=AT8_PEN;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;
p.trace=reinterpret_cast<long long*>(trace.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();
#ifdef AT8_DBG
if((dbg&3)==1)at8_launch<AT8_STG,AT8_NVT,AT8_PREG,AT8_CREG,1>(p,(int)G,stream);
else if((dbg&3)==2)at8_launch<AT8_STG,AT8_NVT,AT8_PREG,AT8_CREG,2>(p,(int)G,stream);
else if((dbg&3)==3)at8_launch<AT8_STG,AT8_NVT,AT8_PREG,AT8_CREG,3>(p,(int)G,stream);
else
#endif
at8_launch<AT8_STG,AT8_NVT,AT8_PREG,AT8_CREG,0>(p,(int)G,stream);
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(at8_combine_t,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
if(dbg&16)return;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(B*AT8_L,Hq/16);
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,at8_combine_t,p);
}
""".replace("@@WGMMA@@", _at8_wgmma_src())
_AT8_EXT = None
AT8_FLAGS = os.environ.get("AT8_FLAGS", "")
def _at8_ext():
 global _AT8_EXT
 if _AT8_EXT is None:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}.{minor}" + ("a" if major == 9 else "")
  saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
  os.environ["TORCH_CUDA_ARCH_LIST"] = arch
  try:
   tag = hashlib.sha1((_AT8_CPP + _AT8_CUDA + AT8_FLAGS).encode()).hexdigest()[:10]
   flags = ["-O3", "-lineinfo"] + AT8_FLAGS.split()
   _AT8_EXT = load_inline(name=f"att8_attn_{major}{minor}_{tag}", cpp_sources=_AT8_CPP,
 cuda_sources=_AT8_CUDA, functions=["at8_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("AT8_VERBOSE")))
  finally:
   if saved is None:
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
   else:
    os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _AT8_EXT
AT8_MINCH = 64
AT8_MIN_B = int(os.environ.get("AT8_MIN_B", "5"))
_AT8_SCRATCH = {}
_AT8_INV_FREQ = {}
def _at8_inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in _AT8_INV_FREQ:
  if theta:
   _AT8_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   _AT8_INV_FREQ[key] = torch.zeros(32, device=device)
 return _AT8_INV_FREQ[key]
def att8_supported(cfg):
 return (cfg["q_len"] == 8 and not cfg["window"] and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
 and AT8_MIN_B <= cfg["batch"] <= 1000)
def att8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None, dbg=0, trace=None):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert L == 8 and cfg["head_dim"] == 64 and hq == 8 * hkv and hkv % 2 == 0
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 key = (str(dev), B, hq, hkv)
 sc = _AT8_SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.empty((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  sc = _AT8_SCRATCH[key] = (part, lse, nslots)
 part, lse, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 _at8_ext().at8_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, _at8_inv_freq(theta, dev), part, lse, out, B, hq, hkv, cfg["page_size"],
 cfg["window"], 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]),
 G, AT8_MINCH, nslots, dbg, part if trace is None else trace)
 return out
_A8_CPP = r"""
#include <torch/extension.h>
void a8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor out,torch::Tensor dbg,torch::Tensor cnt,
int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,
int64_t G,int64_t C,int64_t mode);
"""
_A8_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef A8_NTL
#define A8_NTL 12
#endif
#ifndef C1_NI
#define C1_NI 3
#endif
#define A8_NI C1_NI
#ifndef C1_F1
#define C1_F1 0
#endif
#ifndef C1_UH
#define C1_UH 1
#endif
#ifndef C1_TM
#define C1_TM 1
#endif
#ifndef C1_NOMAX
#define C1_NOMAX 0
#endif
#ifndef C1_SEQ
#define C1_SEQ 0
#endif
#ifndef A8_QW
#define A8_QW 1
#endif
#define A8_NCW (A8_QW ? 16 : 8)
#ifndef A8_TF
#define A8_TF 1
#endif
#ifndef A8_ALLI
#define A8_ALLI 0
#endif
#ifndef A8_NOTR
#define A8_NOTR 0
#endif
#ifndef A8_FLG
#define A8_FLG 0
#endif
#ifndef A8_FBACK
#define A8_FBACK 32
#endif
#ifndef A8_QM
#define A8_QM 0
#endif
#define A8_NSF (A8_QW && !A8_QM ? 2 : 1)
#ifndef A8_QSER
#define A8_QSER 1
#endif
#define A8_NT ((A8_NCW + A8_NI + C1_NTW) * 32)
#define A8_TB 17408
#define A8_PTS 1024
#define A8_SCS 4096
#define A8_MRG 8192
#define A8_QOFF 12288
#define A8_TOFF (A8_QW ? 20480 : 12288)
#ifndef C1_NTW
#define C1_NTW 1
#endif
#ifndef C1_CT
#define C1_CT 99
#endif
#ifndef C1_PE
#define C1_PE 0
#endif
#ifndef C1_MD
#define C1_MD 2.f
#endif
#ifndef C1_TH
#define C1_TH 0.5f
#endif
#define A1_EPS 1e-5f
#ifndef A8_TAU
#define A8_TAU 0.f
#endif
#ifndef A8_OFF
#define A8_OFF 8.f
#endif
#ifndef A1_DBG
#define A1_DBG 0
#endif
#ifndef A8_CPF
#define A8_CPF 0
#endif
#ifndef A8_BACKOFF
#define A8_BACKOFF 32
#endif
#ifndef A8_ABL
#define A8_ABL 0
#endif
#ifndef A8_SEQ
#define A8_SEQ 0
#endif
#ifndef A8_FUSE
#define A8_FUSE 1
#endif
#define A8_CODE_M (48u << 10)
#define A8_CODE_C (16u << 10)
#ifndef A1_NOWAIT
#define A1_NOWAIT 0
#endif
#if A1_NOWAIT
#define A1_WAIT() do {} while (0)
#else
#define A1_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif

struct A1P{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
float*part;
float*lse;
__nv_bfloat16*out;
long long*dbg;
unsigned long long code_m,code_c;
int*cnt;
int Hq,Hkv,ps,max_pages,rs,G,C,L,ptv,fuse,NS;
float scale2;
};

#define A1_DEV __device__ __forceinline__
#if A1_DBG
#define A1_ST(cond, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (k)] = t_; } } while (0)
#else
#define A1_ST(cond, k) do {} while (0)
#endif
#if A1_DBG == 1
#define A8_TR(cond, slot) do { if ((cond) && blockIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[16 * 4096 + (slot)] = t_; } } while (0)
#else
#define A8_TR(cond, slot) do {} while (0)
#endif
#if A1_DBG
#define A1_STX(cond, i, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(i) * 16 + (k)] = t_; } } while (0)
#else
#define A1_STX(cond, i, k) do {} while (0)
#endif
#ifndef A8_CKC
#define A8_CKC 0
#endif
#if A1_DBG >= 2
#define A8_CK(cond, slot, dep) do { if ((cond) && blockIdx.x == A8_CKC) { uint32_t t_ = 0; asm volatile("{ .reg .pred q; setp.ne.u32 q, %1, 0x7fc00001; @q mov.u32 %0, %%clock; }" : "+r"(t_) : "r"((uint32_t)(dep))); asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1_su32(a8_sm) + A8_SCS + 64 + 4 * (slot)), "r"(t_) : "memory"); } } while (0)
#else
#define A8_CK(cond, slot, dep) do {} while (0)
#endif
A1_DEV uint32_t a1_su32(const void*q){return(uint32_t)__cvta_generic_to_shared(q);}
extern __shared__ __align__(1024)uint8_t a8_sm[];
A1_DEV void a1_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n): "memory");}
A1_DEV bool a1_mbar_try(uint32_t b,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(b), "r"(par): "memory");
return ok!=0;
}
#ifndef A8_WH
#define A8_WH 0
#endif
A1_DEV bool a1_mbar_try_h(uint32_t b,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(b), "r"(par), "r"(20000): "memory");
return ok!=0;
}
A1_DEV void a1_mbar_wait(uint32_t b,int par){
if(A8_WH==1){while(!a1_mbar_try_h(b,par)){}}
else if(A8_WH==2){while(!a1_mbar_try(b,par))__nanosleep(64);}
else{while(!a1_mbar_try(b,par)){}}
}
#ifndef RX_EF
#define RX_EF 1
#endif
A1_DEV void a1_cp16(uint32_t dst,const void*src){
#if RX_EF
uint64_t pol;
asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol): "memory");
#else
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src): "memory");
#endif
}
A1_DEV void a1_cp4(uint32_t dst,const void*src){
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b): "memory");}
A1_DEV uint4 a1_lds128(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));return v;
}
A1_DEV uint2 a1_lds64(uint32_t a){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y): "r"(a));return v;
}
A1_DEV float a1_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}


A1_DEV float c1_pex2(float x){
x=fmaxf(x,-30.f);
const float t=x+12582912.f;
const float f=x-(t-12582912.f);
const float q=fmaf(fmaf(0.23842676f,f,0.70344489f),f,1.0004431f);
return __int_as_float(__float_as_int(q)+(__float_as_int(t)<<23));
}
A1_DEV uint32_t a1_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
A1_DEV void a1_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
A1_DEV void a1_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
A1_DEV uint32_t a1_movt(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y): "r"(x));return y;
}
A1_DEV uint32_t a1_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}

A1_DEV float2 a1_e4m3x2_f2(uint32_t v){
uint32_t h;asm("{.reg .b16 l;\n cvt.u16.u32 l, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(h): "r"(v));
return __half22float2(*reinterpret_cast<__half2*>(&h));
}

A1_DEV float4 a1_ldr4(const float*q){
float4 v;
asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w): "l"(q));
return v;
}
A1_DEV float a1_ldr(const float*q){float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v): "l"(q));return v;}


A1_DEV float4 a8_ldr4(const float*q){
float4 v;
asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w): "l"(q));
return v;
}
A1_DEV float a8_ldr(const float*q){float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v): "l"(q));return v;}

A1_DEV void a8_qk64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
A1_DEV void a8_qk64ss(float (&d)[32], uint64_t adesc, uint64_t desc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(adesc), "l"(desc), "r"(acc));
}
A1_DEV void a8_pv72(float(&d)[36],const uint32_t(&a)[4],uint64_t desc){
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
A1_DEV void a8_ldsm_t4(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3): "r"(a): "memory");
}
A1_DEV void a8_stsm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3): "memory");
}
A1_DEV void a8_bar_sync(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
A1_DEV void a8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n): "memory");}
A1_DEV void a8_bar_arrive_pa16(int id,const uint32_t(&pa)[4][4]){
asm volatile("bar.arrive %0, 256;\n" ::"r"(id), "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]),
"r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]), "r"(pa[2][0]), "r"(pa[2][1]), "r"(pa[2][2]), "r"(pa[2][3]),
"r"(pa[3][0]), "r"(pa[3][1]), "r"(pa[3][2]), "r"(pa[3][3]): "memory");
}

A1_DEV void a8_bar_arrive_pa(int id,const uint32_t(&pa)[2][4]){
asm volatile("bar.arrive %0, 256;\n" ::"r"(id), "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]),
"r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]): "memory");
}
A1_DEV void a8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
A1_DEV void a8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
A1_DEV void a8_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");}
template<int N>A1_DEV void a8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}

A1_DEV uint64_t a8_desc(uint32_t saddr){
return(uint64_t)((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);
}

A1_DEV void a8_merge_row(const A1P&p,int j,int hq,uint8_t*sm,int tid,int lane,const uint8_t*mrg){
constexpr int SG=A8_NT/16,NW=A8_NT/32,CK=(132*A8_NSF+SG-1)/SG;
float4*sm_o=reinterpret_cast<float4*>(sm);
float*sm_l=reinterpret_cast<float*>(sm+NW*16*16);
float*sm_m=sm_l+NW;
const int sgp=tid>>4,ln=tid&15;
const int hg=hq>>4,hl=hq&15,kvh=hq>>3;
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
const float sc=p.scale2*ksc;
const long long rbase=(long long)hg*p.G*128+j*16+hl;
const int ns=p.G;
A1_WAIT();
const bool nt_=sgp<=j&&sgp<8;
const uint2 graw=*reinterpret_cast<const uint2*>(mrg+ln*8);
uint2 qraw=make_uint2(0,0),kraw=qraw,vraw=qraw;
if(nt_){
qraw=*reinterpret_cast<const uint2*>(mrg+128+ln*8);
kraw=*reinterpret_cast<const uint2*>(mrg+(2+2*sgp)*128+ln*8);
vraw=*reinterpret_cast<const uint2*>(mrg+(3+2*sgp)*128+ln*8);
}
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=min(sgp+k*SG,ns-1);
pv[k]=a8_ldr4(p.part+(rbase+(long long)i*128)*64+ln*4);
lv[k]=sgp+k*SG<ns?a8_ldr(p.lse+rbase+(long long)i*128):-INFINITY;
}
float snew=-INFINITY;
float4 vnew=make_float4(0.f,0.f,0.f,0.f);
if(nt_){
float qx[4],kx[4],vx[4];
{
const __nv_bfloat162 q01=*reinterpret_cast<const __nv_bfloat162*>(&qraw.x),q23=*reinterpret_cast<const __nv_bfloat162*>(&qraw.y);
const __nv_bfloat162 k01=*reinterpret_cast<const __nv_bfloat162*>(&kraw.x),k23=*reinterpret_cast<const __nv_bfloat162*>(&kraw.y);
const __nv_bfloat162 v01=*reinterpret_cast<const __nv_bfloat162*>(&vraw.x),v23=*reinterpret_cast<const __nv_bfloat162*>(&vraw.y);
qx[0]=__low2float(q01);qx[1]=__high2float(q01);qx[2]=__low2float(q23);qx[3]=__high2float(q23);
kx[0]=__low2float(k01);kx[1]=__high2float(k01);kx[2]=__low2float(k23);kx[3]=__high2float(k23);
vx[0]=__low2float(v01);vx[1]=__high2float(v01);vx[2]=__low2float(v23);vx[3]=__high2float(v23);
}
float sq=qx[0]*qx[0]+qx[1]*qx[1]+qx[2]*qx[2]+qx[3]*qx[3];
float sk=kx[0]*kx[0]+kx[1]*kx[1]+kx[2]*kx[2]+kx[3]*kx[3];
#pragma unroll
for(int sh=1;sh<16;sh<<=1){sq+=__shfl_xor_sync(0xffffu<<(lane&16),sq,sh);sk+=__shfl_xor_sync(0xffffu<<(lane&16),sk,sh);}
const float rq=rsqrtf(sq*(1.f/64.f)+A1_EPS),rk=rsqrtf(sk*(1.f/64.f)+A1_EPS)/ksc,rv=1.f/vsc;
const uint32_t q8=a1_f2_e4m3x2(qx[0]*rq,qx[1]*rq)|(a1_f2_e4m3x2(qx[2]*rq,qx[3]*rq)<<16);
const uint32_t k8=a1_f2_e4m3x2(kx[0]*rk,kx[1]*rk)|(a1_f2_e4m3x2(kx[2]*rk,kx[3]*rk)<<16);
const uint32_t v8=a1_f2_e4m3x2(vx[0]*rv,vx[1]*rv)|(a1_f2_e4m3x2(vx[2]*rv,vx[3]*rv)<<16);
const float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
const float2 ka=a1_e4m3x2_f2(k8),kb=a1_e4m3x2_f2(k8>>16);
const float2 va=a1_e4m3x2_f2(v8),vb=a1_e4m3x2_f2(v8>>16);
float dot=qa.x*ka.x+qa.y*ka.y+qb.x*kb.x+qb.y*kb.y;
#pragma unroll
for(int sh=1;sh<16;sh<<=1)dot+=__shfl_xor_sync(0xffffu<<(lane&16),dot,sh);
snew=dot*sc;
vnew=make_float4(va.x,va.y,vb.x,vb.y);
if((hq&7)==0&&sgp==j){
const long long crow=p.cache_loc[j];
const int Hkv64=p.Hkv*64;
*reinterpret_cast<uint32_t*>(p.kc+crow*Hkv64+kvh*64+ln*4)=k8;
*reinterpret_cast<uint32_t*>(p.vc+crow*Hkv64+kvh*64+ln*4)=v8;
}
}
float m=snew;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float wgt=lv[k]>-INFINITY?a1_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*wgt;acc.y+=pv[k].y*wgt;acc.z+=pv[k].z*wgt;acc.w+=pv[k].w*wgt;lt+=wgt;
}
if(nt_){
const float wgt=a1_ex2(snew-m);
acc.x+=vnew.x*wgt;acc.y+=vnew.y*wgt;acc.z+=vnew.z*wgt;acc.w+=vnew.w*wgt;lt+=wgt;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=a8_ldr(p.lse+rbase+(long long)i*128);
if(!(lsv>-INFINITY))continue;
const float4 ov=a8_ldr4(p.part+(rbase+(long long)i*128)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?a1_ex2(m-mn):0.f,wgt=a1_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*wgt;acc.y=acc.y*f+ov.y*wgt;acc.z=acc.z*f+ov.z*wgt;acc.w=acc.w*f+ov.w*wgt;
lt=lt*f+wgt;m=mn;
}
{
const float mo2=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo2);
const float f=m>-INFINITY?a1_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[(tid>>5)*16+ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 3
for(int k=hh;k<NW;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 3
for(int k=hh;k<NW;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?a1_ex2(mk-M):0.f;
const float4 v=sm_o[k*16+ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float s=vsc/l;
a.x*=s;a.y*=s;a.z*=s;a.w*=s;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
if(hh==0){
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)j*p.Hq*64+hq*64+ln*4)=ov;
}
}
}



template<int GN>
A1_DEV void a8_issue(const A1P&p,int gt,int tb,int te,uint32_t tile0,uint32_t bar0,const int*spt,bool ptv,int k0,int nv,int hg){
constexpr int RPP=GN/8,RPT=(64+RPP-1)/RPP;
const int sub=gt&7;
const int Hkv64=p.Hkv*64;
const uint8_t*kgb=p.kc+hg*128+sub*16;
const uint8_t*vgb=p.vc+hg*128+sub*16;
#pragma unroll 1
for(int t=tb;t<te;t++){
#pragma unroll
for(int r=0;r<RPT;r++){
const int key=(gt>>3)+r*RPP;
if((64%RPP)!=0&&key>=64)continue;
const uint32_t kdst=tile0+t*A8_TB+key*128+((sub^(key&7))<<4);
const int j=t*64+key;
if(j<nv){
const int pos=k0+j;
const int row=ptv?spt[j]:p.ps==1?__ldg(p.page_table+pos):__ldg(p.page_table+pos/p.ps)*p.ps+pos%p.ps;
const long long go=(long long)row*Hkv64;
a1_cp16(kdst,kgb+go);
a1_cp16(kdst+8192,vgb+go);
}else{
a1_cp16z(kdst,p.kc);
a1_cp16z(kdst+8192,p.vc);
}
}
a1_cp_arrive(bar0+8*t);
A8_CK(gt==0&&GN==A8_NI*32,288+t,t);
}
}





A1_DEV void a8_nt_prep(const A1P&p,int j,int hq,int tid,int lane,const uint8_t*mrg,float*ntf,uint32_t mbar){
constexpr int NG=A8_NI*2;
const int sgp=tid>>4,ln=tid&15,kvh=hq>>3;
const float ksc=a8_ldr(p.k_scale),vsc=a8_ldr(p.v_scale);
const float sc=p.scale2*ksc;
long long crow=0;
if((hq&7)==0)asm volatile("ld.relaxed.gpu.global.s64 %0, [%1];" : "=l"(crow): "l"(p.cache_loc+j));
a1_mbar_wait(mbar,0);
const uint2 qraw=*reinterpret_cast<const uint2*>(mrg+128+ln*8);
float qx[4];
{
const __nv_bfloat162 q01=*reinterpret_cast<const __nv_bfloat162*>(&qraw.x),q23=*reinterpret_cast<const __nv_bfloat162*>(&qraw.y);
qx[0]=__low2float(q01);qx[1]=__high2float(q01);qx[2]=__low2float(q23);qx[3]=__high2float(q23);
}
float sq=qx[0]*qx[0]+qx[1]*qx[1]+qx[2]*qx[2]+qx[3]*qx[3];
#pragma unroll
for(int sh=1;sh<16;sh<<=1)sq+=__shfl_xor_sync(0xffffu<<(lane&16),sq,sh);
const float rq=rsqrtf(sq*(1.f/64.f)+A1_EPS);
const uint32_t q8=a1_f2_e4m3x2(qx[0]*rq,qx[1]*rq)|(a1_f2_e4m3x2(qx[2]*rq,qx[3]*rq)<<16);
const float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
for(int s=sgp;s<=j;s+=NG){
const uint2 kraw=*reinterpret_cast<const uint2*>(mrg+(2+2*s)*128+ln*8);
const uint2 vraw=*reinterpret_cast<const uint2*>(mrg+(3+2*s)*128+ln*8);
float kx[4],vx[4];
const __nv_bfloat162 k01=*reinterpret_cast<const __nv_bfloat162*>(&kraw.x),k23=*reinterpret_cast<const __nv_bfloat162*>(&kraw.y);
const __nv_bfloat162 v01=*reinterpret_cast<const __nv_bfloat162*>(&vraw.x),v23=*reinterpret_cast<const __nv_bfloat162*>(&vraw.y);
kx[0]=__low2float(k01);kx[1]=__high2float(k01);kx[2]=__low2float(k23);kx[3]=__high2float(k23);
vx[0]=__low2float(v01);vx[1]=__high2float(v01);vx[2]=__low2float(v23);vx[3]=__high2float(v23);
float sk=kx[0]*kx[0]+kx[1]*kx[1]+kx[2]*kx[2]+kx[3]*kx[3];
#pragma unroll
for(int sh=1;sh<16;sh<<=1)sk+=__shfl_xor_sync(0xffffu<<(lane&16),sk,sh);
const float rk=rsqrtf(sk*(1.f/64.f)+A1_EPS)/ksc,rv=1.f/vsc;
const uint32_t k8=a1_f2_e4m3x2(kx[0]*rk,kx[1]*rk)|(a1_f2_e4m3x2(kx[2]*rk,kx[3]*rk)<<16);
const uint32_t v8=a1_f2_e4m3x2(vx[0]*rv,vx[1]*rv)|(a1_f2_e4m3x2(vx[2]*rv,vx[3]*rv)<<16);
const float2 ka=a1_e4m3x2_f2(k8),kb=a1_e4m3x2_f2(k8>>16);
const float2 va=a1_e4m3x2_f2(v8),vb=a1_e4m3x2_f2(v8>>16);
float dot=qa.x*ka.x+qa.y*ka.y+qb.x*kb.x+qb.y*kb.y;
#pragma unroll
for(int sh=1;sh<16;sh<<=1)dot+=__shfl_xor_sync(0xffffu<<(lane&16),dot,sh);
*reinterpret_cast<float4*>(ntf+144+64*s+4*ln)=make_float4(va.x,va.y,vb.x,vb.y);
if(ln==0)ntf[s]=dot*sc;
if((hq&7)==0&&s==j){
const int Hkv64=p.Hkv*64;
*reinterpret_cast<uint32_t*>(p.kc+crow*Hkv64+kvh*64+ln*4)=k8;
*reinterpret_cast<uint32_t*>(p.vc+crow*Hkv64+kvh*64+ln*4)=v8;
}
}
if(tid<64){
const float gx=__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(mrg+2*tid));
ntf[16+tid]=1.f/(1.f+__expf(-gx));
}
if(tid==0)ntf[10]=vsc;
a8_bar_sync(3,A8_NI*32);
if(tid<16){
float m=-INFINITY;
for(int s=0;s<=j;s++)m=fmaxf(m,ntf[s]);
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
for(int s=0;s<=j;s++){
const float wgt=a1_ex2(ntf[s]-m);
const float4 v=*reinterpret_cast<const float4*>(ntf+144+64*s+4*tid);
a.x+=v.x*wgt;a.y+=v.y*wgt;a.z+=v.z*wgt;a.w+=v.w*wgt;l+=wgt;
}
*reinterpret_cast<float4*>(ntf+80+4*tid)=a;
if(tid==0){ntf[8]=m;ntf[9]=l;}
}
}



A1_DEV float4 a8_ldh4(const void*q){
uint32_t a,b;
asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(a), "=r"(b): "l"(q));
const float2 x=__half22float2(*reinterpret_cast<const __half2*>(&a)),y=__half22float2(*reinterpret_cast<const __half2*>(&b));
return make_float4(x.x,x.y,y.x,y.y);
}
A1_DEV void a8_merge2(const A1P&p,int j,int hq,uint8_t*sm,int tid,int lane,const float*ntf){
constexpr int SG=A8_NT/16,NW=A8_NT/32,CK=(132*A8_NSF+SG-1)/SG;
float4*sm_o=reinterpret_cast<float4*>(sm);
float*sm_l=reinterpret_cast<float*>(sm+NW*16*16);
float*sm_m=sm_l+NW;
const int sgp=tid>>4,ln=tid&15;
const int hg=hq>>4,h=(hq>>3)&1,g=hq&7;
const long long rbase=((long long)hg*p.NS*2+h)*64+j*8+g;
const uint8_t*pb=reinterpret_cast<const uint8_t*>(p.part);
const int ns=p.NS;
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=min(sgp+k*SG,ns-1);
pv[k]=a8_ldh4(pb+(rbase+(long long)i*128)*128+ln*8);
lv[k]=sgp+k*SG<ns?a8_ldr(p.lse+rbase+(long long)i*128):-INFINITY;
}
float m=lv[0];
#pragma unroll
for(int k=1;k<CK;k++)m=fmaxf(m,lv[k]);
A1_ST(tid==0&&__float_as_uint(m+pv[0].x+pv[CK-1].w)!=0x7fc00001u,11);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float wgt=lv[k]>-INFINITY?a1_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*wgt;acc.y+=pv[k].y*wgt;acc.z+=pv[k].z*wgt;acc.w+=pv[k].w*wgt;lt+=wgt;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=a8_ldr(p.lse+rbase+(long long)i*128);
if(!(lsv>-INFINITY))continue;
const float4 ov=a8_ldh4(pb+(rbase+(long long)i*128)*128+ln*8);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?a1_ex2(m-mn):0.f,wgt=a1_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*wgt;acc.y=acc.y*f+ov.y*wgt;acc.z=acc.z*f+ov.z*wgt;acc.w=acc.w*f+ov.w*wgt;
lt=lt*f+wgt;m=mn;
}
{
const float mo=__shfl_xor_sync(~0u,m,16),mm=fmaxf(m,mo);
const float f=m>-INFINITY?a1_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16)sm_o[(tid>>5)*16+ln]=acc;
if(lane==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
__syncthreads();
A1_ST(tid==0,12);
if(tid<32){
const float mnt=ntf[8];
float mk[NW];
float M=mnt;
#pragma unroll
for(int k=0;k<NW;k++){mk[k]=sm_m[k];M=fmaxf(M,mk[k]);}
const float fn=a1_ex2(mnt-M);
const float2 vn=*reinterpret_cast<const float2*>(ntf+80+2*lane);
float ax=vn.x*fn,ay=vn.y*fn,l=ntf[9]*fn;
const float*so=reinterpret_cast<const float*>(sm_o);
#pragma unroll
for(int k=0;k<NW;k++){
const float f=mk[k]>-INFINITY?a1_ex2(mk[k]-M):0.f;
const float2 v=*reinterpret_cast<const float2*>(so+k*64+2*lane);
ax+=v.x*f;ay+=v.y*f;l+=sm_l[k]*f;
}
const float sc=__fdividef(ntf[10],l);
ax*=sc;ay*=sc;
float ss=ax*ax+ay*ay;
#pragma unroll
for(int sh=1;sh<32;sh<<=1)ss+=__shfl_xor_sync(~0u,ss,sh);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
const float2 gs=*reinterpret_cast<const float2*>(ntf+16+2*lane);
const __nv_bfloat162 o2=__floats2bfloat162_rn(ax*r*gs.x,ay*r*gs.y);
*reinterpret_cast<__nv_bfloat162*>(p.out+(long long)j*p.Hq*64+hq*64+2*lane)=o2;
A1_ST(tid==0,13);
}
}

__global__ void __launch_bounds__(A8_NT,1)a8_main(A1P p){
constexpr int NI=A8_NI,NTH=A8_NT;
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,pw=tid>>5;
A1_ST(tid==0,0);
const int hg=blockIdx.y,w=blockIdx.x;
const int Pc=p.max_pages*p.ps-p.L;
const int k0=w*p.C;
const int nk=max(0,min(p.C,Pc-k0));
const int ntl=(nk+63)>>6;
const uint32_t bar0=a1_su32(a8_sm),tile0=bar0+A8_TOFF;
const int sl=__ldg(p.seq_lens);
const int nv=max(0,min(nk,sl-k0));
int*spt=reinterpret_cast<int*>(a8_sm+A8_PTS);
const bool ptv=p.ps==1&&p.ptv;
if(ptv){
for(int v=tid;v<(nk>>2);v+=NTH)a1_cp16(bar0+A8_PTS+16*v,p.page_table+k0+4*v);
if(tid<(nk&3))a1_cp4(bar0+A8_PTS+4*((nk&~3)+tid),p.page_table+k0+(nk&~3)+tid);
}
if(tid==0){
for(int t=0;t<ntl;t++){a1_mbar_init(bar0+8*t,A8_ALLI?(NI+A8_NCW)*32:t<C1_CT?NI*32:A8_NCW*32);a1_mbar_init(bar0+128+8*t,1);}
a1_mbar_init(bar0+256,32);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
#if A1_DBG >= 2
for(int k=tid;k<512;k+=NTH)asm volatile("st.shared.u32 [%0], 0;" :: "r"(bar0+A8_SCS+64+4*k): "memory");
#endif
asm volatile("cp.async.wait_all;" ::: "memory");
__syncthreads();
A1_ST(tid==0,1);
A8_CK(tid==0,310,tid);
static_assert(A8_NI+C1_NTW==4||(C1_NTW==0&&A8_NI==4), "issuers + transposers = physical warps 0..3 (consumer warpgroups 4..7, 8..11)");
#if A8_QW
const int cw=pw-4,h=(cw>>2)&1,par=cw>>3,wl=cw&3,g=lane>>2,t4=lane&3;
#else
const int cw=pw-4,h=cw>>2,par=0,wl=cw&3,g=lane>>2,t4=lane&3;
#endif
uint2 qraw[2][4];
const bool iscons=pw>=4;
if(iscons){
A1_WAIT();
#pragma unroll
for(int rr=0;rr<2;rr++)
#pragma unroll
for(int q4=0;q4<4;q4++)
qraw[rr][q4]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(2*wl+rr)*p.rs+(hg*16+h*8+g)*64+16*q4+4*t4);
if(cw==0&&p.fuse&&w<8*p.Hq){
const int j=w>>4,hq=w&15,kvh=hq>>3;
const int nrow=2+2*(j+1);
for(int c=lane;c<nrow*8;c+=32){
const int r=c>>3,ch=c&7;
const __nv_bfloat16*src=r==0?p.qkv+(long long)j*p.rs+(p.Hq+2*p.Hkv+hq)*64
:r==1?p.qkv+(long long)j*p.rs+hq*64
:p.qkv+(long long)((r-2)>>1)*p.rs+(p.Hq+((r&1)?p.Hkv:0)+kvh)*64;
a1_cp16(bar0+A8_MRG+r*128+ch*16,reinterpret_cast<const uint8_t*>(src)+ch*16);
}
a1_cp_arrive(bar0+256);
}
if(A8_ALLI){a8_issue<(NI+A8_NCW)*32>(p,NI*32+tid-128,0,ntl,tile0,bar0,spt,ptv,k0,nv,hg);a8_bar_arrive(3,(NI+A8_NCW)*32);A1_ST(cw==0&&lane==0,5);}
else if(C1_CT<ntl)a8_issue<A8_NCW*32>(p,tid-128,C1_CT,ntl,tile0,bar0,spt,ptv,k0,nv,hg);
}
auto transposer=[&](int tw,int tstep){




const int ntv=(nv+63)>>6;
for(int t=tw;t<ntv;t+=tstep){
const uint32_t ob=tile0+t*A8_TB+16384;
#pragma unroll
for(int i=0;i<2;i++)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(ob+(lane+32*i)*16), "r"(0x38383838u): "memory");
}
const int qm=lane>>3,rr8=lane&7;
const int dsel=((qm&1)==0)?(rr8<4?2*rr8:2*rr8+1):(rr8<4?2*rr8+1:2*rr8);
const uint32_t selA=(lane>>2)<4?0x6420u:0x7531u,selB=selA^0x1111u;
for(int t=tw;t<ntv;t+=tstep){
a1_mbar_wait(bar0+8*t,0);
A8_TR(lane==0,256+t*4+0);
A8_CK(lane==0,256+2*t,t);
const uint32_t Vs=tile0+t*A8_TB+8192;
if(!A8_NOTR){
uint32_t wv[8][2][4];
#pragma unroll
for(int c=0;c<8;c++)
#pragma unroll
for(int kb=0;kb<2;kb++)
a8_ldsm_t4(Vs+(32*kb+lane)*128+((c^(lane&7))<<4),wv[c][kb][0],wv[c][kb][1],wv[c][kb][2],wv[c][kb][3]);
__syncwarp();
#pragma unroll
for(int c=0;c<8;c++){
const int hh=c>>2,wl2=c&3;
const uint32_t sa=Vs+(wl2*16+dsel)*128+(((hh*4+(qm>>1))^(dsel&7))<<4);
#pragma unroll
for(int kb=0;kb<2;kb++)
a8_stsm4(sa^(kb<<5),__byte_perm(wv[c][kb][0],wv[c][kb][1],selA),__byte_perm(wv[c][kb][0],wv[c][kb][1],selB),
__byte_perm(wv[c][kb][2],wv[c][kb][3],selA),__byte_perm(wv[c][kb][2],wv[c][kb][3],selB));
}
}
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncwarp();
if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar0+128+8*t): "memory");
A8_TR(lane==0,256+t*4+1);
A8_CK(lane==0,257+2*t,t);
}
A1_ST(lane==0&&tw==0,7);
};
if(pw<NI){
if(A8_ALLI){a8_issue<(NI+A8_NCW)*32>(p,tid,0,ntl,tile0,bar0,spt,ptv,k0,nv,hg);a8_bar_sync(3,(NI+A8_NCW)*32);}
else a8_issue<NI*32>(p,tid,0,min(ntl,C1_CT),tile0,bar0,spt,ptv,k0,nv,hg);
A1_ST(tid==0,2);
if(p.fuse&&w<8*p.Hq){
if(!A8_ALLI)a8_bar_sync(3,NI*32);
A1_WAIT();
a8_nt_prep(p,w>>4,w&15,tid,lane,a8_sm+A8_MRG,reinterpret_cast<float*>(a8_sm+A8_PTS),bar0+256);
A1_ST(tid==0,3);
}
if(C1_NTW==0)transposer(pw,NI);
}else if(!iscons){
transposer(pw-NI,C1_NTW);
}else{





const float ksc=__ldg(p.k_scale);
const float sc=p.scale2*ksc;
uint32_t qa[2][4];
#pragma unroll
for(int rr=0;rr<2;rr++){
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const uint2 raw=qraw[rr][q4];
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=a1_f2_e4m3x2(x[4*q4]*r,x[4*q4+1]*r)|(a1_f2_e4m3x2(x[4*q4+2]*r,x[4*q4+3]*r)<<16);
qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
#if A8_QW
if(par==0){
const int r=16*wl+8*rr+g;
#pragma unroll
for(int q4=0;q4<4;q4++)
asm volatile("st.shared.u32 [%0], %1;" :: "r"(bar0+A8_QOFF+r*128+(((h*4+q4)^(r&7))<<4)+4*t4), "r"(pk[q4]): "memory");
}
#endif
}
#if A8_QW
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
a8_bar_sync(5,A8_NCW*32);
#endif
A1_ST(false,3);
A8_CK(wl==0&&lane==0,306+h,qa[0][0]);
#if A8_QW
const int ntv=(nv+63)>>6;
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
a8_pin(o);
float s[32];
#pragma unroll
for(int i=0;i<32;i++)s[i]=0.f;
a8_pin(s);
uint32_t pa[2][4];
#pragma unroll
for(int i=0;i<2;i++)pa[i][0]=pa[i][1]=pa[i][2]=pa[i][3]=0u;
float m0=-1e30f,m1=-1e30f,mx0=0.f,mx1=0.f;
const int hu=__shfl_sync(~0u,h,0);
const uint64_t qd=a8_desc(bar0+A8_QOFF+hu*64);
auto maskt=[&](int t){
const int na=nv-t*64;
if(na<64){
#pragma unroll
for(int jj=0;jj<8;jj++){
const int col=8*jj+2*t4;
if(col>=na){s[4*jj]=-INFINITY;s[4*jj+2]=-INFINITY;}
if(col+1>=na){s[4*jj+1]=-INFINITY;s[4*jj+3]=-INFINITY;}
}
}
};
auto lmax=[&](){
float r0[8],r1[8];
#pragma unroll
for(int jj=0;jj<8;jj++){r0[jj]=fmaxf(s[4*jj],s[4*jj+1]);r1[jj]=fmaxf(s[4*jj+2],s[4*jj+3]);}
#pragma unroll
for(int k=0;k<4;k++){r0[k]=fmaxf(r0[k],r0[k+4]);r1[k]=fmaxf(r1[k],r1[k+4]);}
#pragma unroll
for(int k=0;k<2;k++){r0[k]=fmaxf(r0[k],r0[k+2]);r1[k]=fmaxf(r1[k],r1[k+2]);}
mx0=fmaxf(r0[0],r0[1])*sc;mx1=fmaxf(r1[0],r1[1])*sc;
};
auto bump=[&](float&c0,float&c1){
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float mn0=mx0>m0+C1_TH?mx0+C1_MD:m0,mn1=mx1>m1+C1_TH?mx1+C1_MD:m1;
c0=a1_ex2(m0-mn0);c1=a1_ex2(m1-mn1);
m0=mn0;m1=mn1;
};
auto exps1=[&](){
const float of0=A8_OFF-m0,of1=A8_OFF-m1;
#pragma unroll
for(int ks=0;ks<2;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
const float xx=fmaf(s[4*j+e],sc,(e<2)?of0:of1);
pp[q]=A8_ABL&1?xx:a1_ex2(xx);
}
pa[ks][0]=a1_f2_e4m3x2(pp[0],pp[1])|(a1_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=a1_f2_e4m3x2(pp[2],pp[3])|(a1_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=a1_f2_e4m3x2(pp[8],pp[9])|(a1_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=a1_f2_e4m3x2(pp[10],pp[11])|(a1_f2_e4m3x2(pp[14],pp[15])<<16);
}
};
const int myn=ntv>par?(ntv-par+1)>>1:0;
if(C1_SEQ||(A8_ABL&16))for(int t=0;t<ntv;t++)a1_mbar_wait(bar0+128+8*t,0);
if(myn>0&&!(A8_ABL&16)){
a1_mbar_wait(bar0+128+8*par,0);
a8_wg_fence();
{const uint64_t ka=a8_desc(tile0+par*A8_TB+hu*64);a8_qk64ss(s,qd,ka,0);a8_qk64ss(s,qd+2,ka+2,1);}
a8_wg_commit();
a8_wg_wait0();
a8_pin(s);
maskt(par);
lmax();
{float c0,c1;bump(c0,c1);}
for(int i=0;i<myn;i++){
const int t=par+2*i;
exps1();
const bool nx=i+1<myn;
const int tn=nx?t+2:t;
if(nx)a1_mbar_wait(bar0+128+8*tn,0);
const uint64_t vd=a8_desc(tile0+t*A8_TB+8192+hu*64),kd=a8_desc(tile0+tn*A8_TB+hu*64);
#if A8_QSER
a8_pin(o);
a8_wg_fence();
a8_pv72(o,pa[0],vd);a8_pv72(o,pa[1],vd+2);
a8_wg_commit();
a8_wg_wait0();
a8_pin(o);
asm volatile("" : "+r"(pa[0][0]), "+r"(pa[0][1]), "+r"(pa[0][2]), "+r"(pa[0][3]), "+r"(pa[1][0]), "+r"(pa[1][1]), "+r"(pa[1][2]), "+r"(pa[1][3]):: "memory");
a8_wg_fence();
a8_qk64ss(s,qd,kd,0);a8_qk64ss(s,qd+2,kd+2,1);
a8_wg_commit();
a8_wg_wait0();
a8_pin(s);
#else
a8_pin(o);
a8_wg_fence();
a8_qk64ss(s,qd,kd,0);a8_qk64ss(s,qd+2,kd+2,1);
a8_pv72(o,pa[0],vd);a8_pv72(o,pa[1],vd+2);
a8_wg_commit();
a8_wg_wait0();
a8_pin(s);a8_pin(o);
asm volatile("" : "+r"(pa[0][0]), "+r"(pa[0][1]), "+r"(pa[0][2]), "+r"(pa[0][3]), "+r"(pa[1][0]), "+r"(pa[1][1]), "+r"(pa[1][2]), "+r"(pa[1][3]):: "memory");
#endif
if(nx){
maskt(tn);
lmax();
if(__any_sync(~0u,mx0>m0+C1_TH||mx1>m1+C1_TH)){
float c0,c1;
bump(c0,c1);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
}
}
}
#if A8_QM
a8_bar_sync(6,A8_NCW*32);
for(int t=0;t<min(3,ntl);t++)a1_mbar_wait(bar0+8*t,0);
{
float*X=reinterpret_cast<float*>(a8_sm+A8_TOFF);
const int xi=h*128+wl*32+lane;
if(par){
#pragma unroll
for(int k=0;k<36;k++)X[k*256+xi]=o[k];
X[36*256+xi]=m0;X[37*256+xi]=m1;
}
a8_bar_sync(6,A8_NCW*32);
if(!par){
const float ma=X[36*256+xi],mb=X[37*256+xi];
const float M0=fmaxf(m0,ma),M1=fmaxf(m1,mb);
const float s0=a1_ex2(m0-M0),t0=a1_ex2(ma-M0),s1=a1_ex2(m1-M1),t1=a1_ex2(mb-M1);
#pragma unroll
for(int j=0;j<9;j++){
o[4*j]=o[4*j]*s0+X[(4*j)*256+xi]*t0;o[4*j+1]=o[4*j+1]*s0+X[(4*j+1)*256+xi]*t0;
o[4*j+2]=o[4*j+2]*s1+X[(4*j+2)*256+xi]*t1;o[4*j+3]=o[4*j+3]*s1+X[(4*j+3)*256+xi]*t1;
}
m0=M0;m1=M1;
}
}
const int wq=w;
#else
const int wq=2*w+par;
#endif
#else
const int wq=w;
const int wt=wl*32+lane;
const int ntv=(nv+63)>>6;
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
a8_pin(o);
float s[64];
#pragma unroll
for(int i=0;i<64;i++)s[i]=0.f;
a8_pin(s);
uint32_t pa[4][4];
#pragma unroll
for(int i=0;i<4;i++)pa[i][0]=pa[i][1]=pa[i][2]=pa[i][3]=0u;
float m0=-1e30f,m1=-1e30f,of0=0.f,of1=0.f,mx0=0.f,mx1=0.f;
const int hu=C1_UH?__shfl_sync(~0u,h,0):h;


const int f1=(C1_F1&&(ntv&1)==0&&ntv>=2)?1:0;
const int np=C1_F1==2?(f1?(ntv>>1)+1:(ntv+1)>>1):C1_F1?(ntv+f1+1)>>1:(ntv+1)>>1;
auto uta=[&](int u){return C1_F1==2?((f1&&u==np-1)?ntv-1:2*u):C1_F1?(u==0?0:2*u-f1):2*u;};
auto utb=[&](int u){return C1_F1==2?((f1&&u>=np-2)?uta(u):min(2*u+1,ntv-1))
:C1_F1?((u==0&&f1)?0:min(uta(u)+1,ntv-1)):min(2*u+1,ntv-1);};
auto mask=[&](int u){
const int ta=uta(u),tb=utb(u);
const int na=nv-ta*64,nb=tb==ta?0:nv-tb*64;
if(na<64||nb<64){
#pragma unroll
for(int jj=0;jj<16;jj++){
const int col=8*(jj&7)+2*t4,nval=jj<8?na:nb;
if(col>=nval){s[4*jj]=-INFINITY;s[4*jj+2]=-INFINITY;}
if(col+1>=nval){s[4*jj+1]=-INFINITY;s[4*jj+3]=-INFINITY;}
}
}
};
auto local_max=[&](){
if(C1_TM){
float r0[16],r1[16];
#pragma unroll
for(int jj=0;jj<16;jj++){r0[jj]=fmaxf(s[4*jj],s[4*jj+1]);r1[jj]=fmaxf(s[4*jj+2],s[4*jj+3]);}
#pragma unroll
for(int k=0;k<8;k++){r0[k]=fmaxf(r0[k],r0[k+8]);r1[k]=fmaxf(r1[k],r1[k+8]);}
#pragma unroll
for(int k=0;k<4;k++){r0[k]=fmaxf(r0[k],r0[k+4]);r1[k]=fmaxf(r1[k],r1[k+4]);}
#pragma unroll
for(int k=0;k<2;k++){r0[k]=fmaxf(r0[k],r0[k+2]);r1[k]=fmaxf(r1[k],r1[k+2]);}
r0[0]=fmaxf(r0[0],r0[1]);r1[0]=fmaxf(r1[0],r1[1]);
mx0=r0[0]*sc;mx1=r1[0]*sc;
}else{
float a0=fmaxf(s[0],s[1]),a1=fmaxf(s[4],s[5]),b0=fmaxf(s[2],s[3]),b1=fmaxf(s[6],s[7]);
#pragma unroll
for(int jj=2;jj<16;jj+=2){
a0=fmaxf(a0,fmaxf(s[4*jj],s[4*jj+1]));a1=fmaxf(a1,fmaxf(s[4*jj+4],s[4*jj+5]));
b0=fmaxf(b0,fmaxf(s[4*jj+2],s[4*jj+3]));b1=fmaxf(b1,fmaxf(s[4*jj+6],s[4*jj+7]));
}
mx0=fmaxf(a0,a1)*sc;mx1=fmaxf(b0,b1)*sc;
}
};
auto bump_max=[&](float&c0,float&c1){
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float mn0=mx0>m0+C1_TH?mx0+C1_MD:m0,mn1=mx1>m1+C1_TH?mx1+C1_MD:m1;
c0=a1_ex2(m0-mn0);c1=a1_ex2(m1-mn1);
m0=mn0;m1=mn1;of0=A8_OFF-mn0;of1=A8_OFF-mn1;
};
auto exps=[&](float sc,bool single){
#pragma unroll
for(int ks=0;ks<4;ks++){
if(ks>=2&&single){pa[ks][0]=pa[ks][1]=pa[ks][2]=pa[ks][3]=0u;continue;}
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
const float xx=fmaf(s[4*j+e],sc,(e<2)?of0:of1);
pp[q]=A8_ABL&1?xx:q<C1_PE?c1_pex2(xx):a1_ex2(xx);
}
pa[ks][0]=a1_f2_e4m3x2(pp[0],pp[1])|(a1_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=a1_f2_e4m3x2(pp[2],pp[3])|(a1_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=a1_f2_e4m3x2(pp[8],pp[9])|(a1_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=a1_f2_e4m3x2(pp[10],pp[11])|(a1_f2_e4m3x2(pp[14],pp[15])<<16);
}
};
float(&sA)[32]=*reinterpret_cast<float(*)[32]>(&s[0]);
float(&sB)[32]=*reinterpret_cast<float(*)[32]>(&s[32]);
auto qk_pair=[&](int i){
const int ta=uta(i),tb=utb(i);
const uint64_t ka=a8_desc(tile0+ta*A8_TB+hu*64),kb=a8_desc(tile0+tb*A8_TB+hu*64);
a8_qk64(sA,qa[0],ka,0);a8_qk64(sA,qa[1],ka+2,1);
a8_qk64(sB,qa[0],kb,0);a8_qk64(sB,qa[1],kb+2,1);
};
if(C1_SEQ||(A8_ABL&16))for(int t=0;t<ntv;t++)a1_mbar_wait(bar0+128+8*t,0);
if(wt==0)asm volatile("st.shared.f32 [%0], %1;\n st.shared.u32 [%2], 0;\n" :: "r"(bar0+A8_SCS+4*h), "f"(sc), "r"(bar0+A8_SCS+8+4*h): "memory");
if(np>0&&!(A8_ABL&16)){
if(h==1)a8_bar_arrive(1,256);
a1_mbar_wait(bar0+128,0);
if(utb(0)!=0)a1_mbar_wait(bar0+128+8,0);
A8_CK(wl==0&&lane==0,300+h,h);
a8_wg_fence();
qk_pair(0);
a8_wg_commit();
a8_wg_wait0();
a8_pin(s);
mask(0);
local_max();
{float c0,c1;bump_max(c0,c1);}
A8_CK(wl==0&&lane==0,302+h,__float_as_uint(m0));
for(int i=0;i<np;i++){
a8_bar_sync(1+hu,256);
float sct;
uint32_t zt;
asm volatile("ld.shared.f32 %0, [%2];\n ld.shared.u32 %1, [%3];\n" : "=f"(sct), "=r"(zt): "r"(bar0+A8_SCS+4*h), "r"(bar0+A8_SCS+8+4*h): "memory");
A8_TR(wl==0&&lane==0,(h*16+i)*8+0);
A8_CK(wl==0&&lane==0,(h*16+i)*8+0,zt);
A8_CK(lane==0,448+h*32+wl*8+i,zt);
exps(sct,utb(i)==uta(i));
uint32_t dep=0;
#pragma unroll
for(int ks=0;ks<4;ks++)dep|=(pa[ks][0]|pa[ks][1])|(pa[ks][2]|pa[ks][3]);
A8_CK(wl==0&&lane==0,(h*16+i)*8+1,dep);
A8_CK(lane==0,320+h*32+wl*8+i,dep);
if(!(hu==1&&i==np-1))a8_bar_arrive_pa16(1+(hu^1)+(int)(zt&dep),pa);
A8_TR(wl==0&&lane==0,(h*16+i)*8+1);


const bool nx=i+1<np;
const int in_=nx?i+1:i;
if(nx&&!C1_SEQ){
const int na_=uta(in_),nb_=utb(in_);
a1_mbar_wait(bar0+128+8*na_,0);
if(nb_!=na_)a1_mbar_wait(bar0+128+8*nb_,0);
}
A8_TR(wl==0&&lane==0,(h*16+i)*8+2);
A8_CK(wl==0&&lane==0,(h*16+i)*8+2,(uint32_t)in_);
const int va=uta(i),vb=utb(i);
const uint64_t vda=a8_desc(tile0+va*A8_TB+8192+hu*64),vdb=a8_desc(tile0+vb*A8_TB+8192+hu*64);
a8_pin(o);
a8_wg_fence();
qk_pair(in_);
a8_pv72(o,pa[0],vda);a8_pv72(o,pa[1],vda+2);
a8_pv72(o,pa[2],vdb);a8_pv72(o,pa[3],vdb+2);
a8_wg_commit();
A8_CK(wl==0&&lane==0,(h*16+i)*8+3,(uint32_t)in_);
A8_CK(lane==0,384+h*32+wl*8+i,(uint32_t)in_);
a8_wg_wait0();
a8_pin(s);a8_pin(o);
A8_CK(wl==0&&lane==0,(h*16+i)*8+4,__float_as_uint(s[0]));
asm volatile("" : "+r"(pa[0][0]), "+r"(pa[0][1]), "+r"(pa[0][2]), "+r"(pa[0][3]), "+r"(pa[1][0]), "+r"(pa[1][1]), "+r"(pa[1][2]), "+r"(pa[1][3]):: "memory");
asm volatile("" : "+r"(pa[2][0]), "+r"(pa[2][1]), "+r"(pa[2][2]), "+r"(pa[2][3]), "+r"(pa[3][0]), "+r"(pa[3][1]), "+r"(pa[3][2]), "+r"(pa[3][3]):: "memory");
if(nx&&!C1_NOMAX){
mask(in_);
local_max();
if(__any_sync(~0u,mx0>m0+C1_TH||mx1>m1+C1_TH)){
float c0,c1;
bump_max(c0,c1);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
}
A8_TR(wl==0&&lane==0,(h*16+i)*8+3);
A8_CK(wl==0&&lane==0,(h*16+i)*8+5,__float_as_uint(o[0])^__float_as_uint(m0));
}
}
#endif
A1_ST(cw==0&&lane==0,4);
A8_CK(wl==0&&lane==0,304+h,__float_as_uint(o[0]));
if(A8_QW&&A8_QM&&par){
}else if(p.fuse){
#pragma unroll
for(int hf=0;hf<2;hf++){
const float Ls=hf?o[34]:o[32],M=hf?m1:m0;
const float inv=Ls>0.f?__frcp_rn(Ls):0.f;
const int tok=2*wl+hf;
const long long prow=((long long)(hg*p.NS+wq)*2+h)*64+tok*8+g;
uint8_t*dst=reinterpret_cast<uint8_t*>(p.part)+prow*128+((t4&1)?16+4*(t4-1):4*t4);
#pragma unroll
for(int k=0;k<4;k++){
const uint32_t pa_=a1_h2(o[8*k+2*hf]*inv,o[8*k+2*hf+1]*inv);
const uint32_t pb_=a1_h2(o[8*k+4+2*hf]*inv,o[8*k+4+2*hf+1]*inv);
const uint32_t got=__shfl_xor_sync(~0u,(t4&1)?pa_:pb_,1);
const uint2 v2=(t4&1)?make_uint2(got,pb_):make_uint2(pa_,got);
*reinterpret_cast<uint2*>(dst+32*k)=v2;
}
if(t4==0)p.lse[prow]=Ls>0.f?M+__log2f(Ls)-A8_OFF:-INFINITY;
}
}else{
#pragma unroll
for(int hf=0;hf<2;hf++){
const float Ls=hf?o[34]:o[32],M=hf?m1:m0;
const float inv=Ls>0.f?1.f/Ls:0.f;
const int tok=2*wl+hf,hl=h*8+g;
const long long prow=(long long)(hg*p.NS+wq)*128+tok*16+hl;
float*dst=p.part+prow*64+2*t4;
#pragma unroll
for(int jj=0;jj<8;jj++)
*reinterpret_cast<float2*>(dst+8*jj)=make_float2(o[4*jj+2*hf]*inv,o[4*jj+2*hf+1]*inv);
if(t4==0)p.lse[prow]=Ls>0.f?M+__log2f(Ls)-A8_OFF:-INFINITY;
}
}
if(p.fuse&&!A8_TF)asm volatile("fence.acq_rel.gpu;" ::: "memory");
A1_ST(cw==0&&lane==0,15);
}
asm volatile("cp.async.wait_all;" ::: "memory");
A1_ST(tid==0,6);
#if A1_DBG >= 2
__syncthreads();
if(blockIdx.x==A8_CKC)for(int k=tid;k<512;k+=NTH){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v): "r"(bar0+A8_SCS+64+4*k): "memory");p.dbg[16*4096+512+k]=v;}
#endif
if(!p.fuse)return;


__syncthreads();
A1_ST(tid==0,14);
#if A8_FLG
if(tid<32){
int*flg=p.cnt+64;
const int G_=gridDim.x;
int e=0;
if(lane==0){
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(e): "l"(flg+w): "memory");
e+=1;
asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(flg+w), "r"(e): "memory");
}
e=__shfl_sync(~0u,e,0);
if(w<8*p.Hq){
while(true){
bool ok=true;
for(int i=lane;i<G_;i+=32){int f;asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f): "l"(flg+i): "memory");ok&=(f-e)>=0;}
if(__all_sync(~0u,ok))break;
__nanosleep(A8_FBACK);
}
}
A1_ST(lane==0,10);
}
if(false){
unsigned long long old,c;
#else
if(tid==0){
unsigned long long old,c;
#endif
asm volatile("atom.add.release.gpu.global.u64 %0, [%1], 1;" : "=l"(old): "l"(p.cnt): "memory");
const unsigned long long G=(unsigned long long)gridDim.x*gridDim.y;
const unsigned long long tgt=old-old%G+G;
c=old+1;
while(c<tgt){
__nanosleep(A8_BACKOFF);
asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(c): "l"(p.cnt): "memory");
}
A1_ST(true,10);
}
__syncthreads();
A1_ST(tid==0,8);
if(w<8*p.Hq)a8_merge2(p,w>>4,w&15,a8_sm+A8_TOFF,tid,lane,reinterpret_cast<const float*>(a8_sm+A8_PTS));
A1_ST(tid==0,9);
}




__global__ void __launch_bounds__(512)a8_comb(A1P p){
constexpr int SG=32,NW=16,CK=A8_NSF==2?9:5;
__shared__ float4 sm_o[NW][16];
__shared__ float sm_l[NW],sm_m[NW];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int hq=blockIdx.x,j=blockIdx.y,hg=hq>>4,hl=hq&15,kvh=hq>>3;
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
const float sc=p.scale2*ksc;
const long long rbase=(long long)hg*p.NS*128+j*16+hl;
const int ns=p.NS;
A1_STX(tid==0,p.G*(p.Hkv/2)+j*p.Hq+hq,0);
A1_WAIT();
const bool nt_=sgp<=j&&sgp<8;
const __nv_bfloat16*rowj=p.qkv+(long long)j*p.rs;
const uint2 graw=*reinterpret_cast<const uint2*>(rowj+(p.Hq+2*p.Hkv)*64+hq*64+ln*4);
uint2 qraw=make_uint2(0,0),kraw=qraw,vraw=qraw;
if(nt_){
const __nv_bfloat16*rowi=p.qkv+(long long)sgp*p.rs;
qraw=*reinterpret_cast<const uint2*>(rowj+hq*64+ln*4);
kraw=*reinterpret_cast<const uint2*>(rowi+(p.Hq+kvh)*64+ln*4);
vraw=*reinterpret_cast<const uint2*>(rowi+(p.Hq+p.Hkv+kvh)*64+ln*4);
}
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=sgp+k*SG;
if(i<ns){
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+(long long)i*128)*64+ln*4);
lv[k]=p.lse[rbase+(long long)i*128];
}else{
pv[k]=make_float4(0.f,0.f,0.f,0.f);
lv[k]=-INFINITY;
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);

float snew=-INFINITY;
float4 vnew=make_float4(0.f,0.f,0.f,0.f);
if(nt_){
float qx[4],kx[4],vx[4];
{
const __nv_bfloat162 q01=*reinterpret_cast<const __nv_bfloat162*>(&qraw.x),q23=*reinterpret_cast<const __nv_bfloat162*>(&qraw.y);
const __nv_bfloat162 k01=*reinterpret_cast<const __nv_bfloat162*>(&kraw.x),k23=*reinterpret_cast<const __nv_bfloat162*>(&kraw.y);
const __nv_bfloat162 v01=*reinterpret_cast<const __nv_bfloat162*>(&vraw.x),v23=*reinterpret_cast<const __nv_bfloat162*>(&vraw.y);
qx[0]=__low2float(q01);qx[1]=__high2float(q01);qx[2]=__low2float(q23);qx[3]=__high2float(q23);
kx[0]=__low2float(k01);kx[1]=__high2float(k01);kx[2]=__low2float(k23);kx[3]=__high2float(k23);
vx[0]=__low2float(v01);vx[1]=__high2float(v01);vx[2]=__low2float(v23);vx[3]=__high2float(v23);
}
float sq=qx[0]*qx[0]+qx[1]*qx[1]+qx[2]*qx[2]+qx[3]*qx[3];
float sk=kx[0]*kx[0]+kx[1]*kx[1]+kx[2]*kx[2]+kx[3]*kx[3];
#pragma unroll
for(int sh=1;sh<16;sh<<=1){sq+=__shfl_xor_sync(0xffffu<<(lane&16),sq,sh);sk+=__shfl_xor_sync(0xffffu<<(lane&16),sk,sh);}
const float rq=rsqrtf(sq*(1.f/64.f)+A1_EPS),rk=rsqrtf(sk*(1.f/64.f)+A1_EPS)/ksc,rv=1.f/vsc;
const uint32_t q8=a1_f2_e4m3x2(qx[0]*rq,qx[1]*rq)|(a1_f2_e4m3x2(qx[2]*rq,qx[3]*rq)<<16);
const uint32_t k8=a1_f2_e4m3x2(kx[0]*rk,kx[1]*rk)|(a1_f2_e4m3x2(kx[2]*rk,kx[3]*rk)<<16);
const uint32_t v8=a1_f2_e4m3x2(vx[0]*rv,vx[1]*rv)|(a1_f2_e4m3x2(vx[2]*rv,vx[3]*rv)<<16);
const float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
const float2 ka=a1_e4m3x2_f2(k8),kb=a1_e4m3x2_f2(k8>>16);
const float2 va=a1_e4m3x2_f2(v8),vb=a1_e4m3x2_f2(v8>>16);
float dot=qa.x*ka.x+qa.y*ka.y+qb.x*kb.x+qb.y*kb.y;
#pragma unroll
for(int sh=1;sh<16;sh<<=1)dot+=__shfl_xor_sync(0xffffu<<(lane&16),dot,sh);
snew=dot*sc;
vnew=make_float4(va.x,va.y,vb.x,vb.y);
if((hq&7)==0&&sgp==j){
const long long crow=p.cache_loc[j];
const int Hkv64=p.Hkv*64;
*reinterpret_cast<uint32_t*>(p.kc+crow*Hkv64+kvh*64+ln*4)=k8;
*reinterpret_cast<uint32_t*>(p.vc+crow*Hkv64+kvh*64+ln*4)=v8;
}
}
m=fmaxf(m,snew);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float wgt=lv[k]>-INFINITY?a1_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*wgt;acc.y+=pv[k].y*wgt;acc.z+=pv[k].z*wgt;acc.w+=pv[k].w*wgt;lt+=wgt;
}
if(nt_){
const float wgt=a1_ex2(snew-m);
acc.x+=vnew.x*wgt;acc.y+=vnew.y*wgt;acc.z+=vnew.z*wgt;acc.w+=vnew.w*wgt;lt+=wgt;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=p.lse[rbase+(long long)i*128];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+(long long)i*128)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?a1_ex2(m-mn):0.f,wgt=a1_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*wgt;acc.y=acc.y*f+ov.y*wgt;acc.z=acc.z*f+ov.z*wgt;acc.w=acc.w*f+ov.w*wgt;
lt=lt*f+wgt;m=mn;
}
{
const float mo2=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo2);
const float f=m>-INFINITY?a1_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[tid>>5][ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NW;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NW;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?a1_ex2(mk-M):0.f;
const float4 v=sm_o[k][ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float s=vsc/l;
a.x*=s;a.y*=s;a.z*=s;a.w*=s;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
if(hh==0){
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)j*p.Hq*64+hq*64+ln*4)=ov;
}
}
A1_STX(tid==0,p.G*(p.Hkv/2)+j*p.Hq+hq,1);
}

static unsigned long long a1_code_va(const void*fn){
CUfunction f=nullptr;
if(cudaGetFuncBySymbol(&f,fn)!=cudaSuccess||f==nullptr){(void)cudaGetLastError();return 0;}
void*pfn=nullptr;
cudaDriverEntryPointQueryResult q;
if(cudaGetDriverEntryPointByVersion("cuFuncGetModule",&pfn,11000,cudaEnableDefault,&q)!=cudaSuccess||pfn==nullptr||
q!=cudaDriverEntryPointSuccess){(void)cudaGetLastError();return 0;}
CUmodule m=nullptr;
if(reinterpret_cast<CUresult(*)(CUmodule*,CUfunction)>(pfn)(&m,f)!=CUDA_SUCCESS||m==nullptr)return 0;
const unsigned long long*wd=reinterpret_cast<const unsigned long long*>(f);
if(wd[4]!=reinterpret_cast<unsigned long long>(m))return 0;
const unsigned long long va=wd[13];
if(va==0||(va&127ull)!=0||va<(1ull<<32)||va>=(1ull<<47))return 0;
if(va==reinterpret_cast<unsigned long long>(f)||va==reinterpret_cast<unsigned long long>(m))return 0;
cudaPointerAttributes at;
const cudaError_t e=cudaPointerGetAttributes(&at,reinterpret_cast<const void*>(va));
(void)cudaGetLastError();
if(e==cudaSuccess&&at.type!=cudaMemoryTypeUnregistered)return 0;
return va;
}


void a8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor out,torch::Tensor dbg,torch::Tensor cnt,
int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,
int64_t G,int64_t C,int64_t mode){
A1P p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());
p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.C=C;p.L=8;p.NS=G*A8_NSF;
p.cnt=cnt.data_ptr<int>();
int nsm=0;
cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,qkv.get_device());
p.fuse=(A8_FUSE&&Hkv==2&&G>=8*Hq&&G<=nsm)?1:0;
p.ptv=(reinterpret_cast<uintptr_t>(p.page_table)&15)==0;
static const unsigned long long cva_m=A8_CPF?a1_code_va(reinterpret_cast<const void*>(a8_main)):0ull;
static const unsigned long long cva_c=A8_CPF?a1_code_va(reinterpret_cast<const void*>(a8_comb)):0ull;
p.code_m=cva_m;p.code_c=cva_c;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();
const int ntl=(int)((C+63)/64);
const int smem=A8_TOFF+(ntl<3?3:ntl)*A8_TB;
static int smem_set=0;
if(smem>smem_set){
cudaFuncSetAttribute(a8_main,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
smem_set=smem;
}
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(a8_comb,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(a8_main,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)G,(unsigned)(Hkv/2));
cfg.blockDim=dim3(A8_NT);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cfg.attrs=attr;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,a8_main,p);
if((mode&4)||p.fuse)return;
cfg.gridDim=dim3((unsigned)Hq,8);
cfg.blockDim=dim3(512);
cfg.dynamicSmemBytes=0;
cudaLaunchKernelEx(&cfg,a8_comb,p);
}
"""
_A8_EXT = None
_A8_LOCK = threading.Lock()
A8_NTL = 12
def _a8_ext():
 global _A8_EXT
 with _A8_LOCK:
  if _A8_EXT is None:
   major, minor = torch.cuda.get_device_capability()
   arch = f"{major}.{minor}" + ("a" if major == 9 else "")
   saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
   os.environ["TORCH_CUDA_ARCH_LIST"] = arch
   try:
    flags = ["-O3", "-lineinfo"] + os.environ.get("A8_FLAGS", "").split()
    tag = hashlib.sha1((_A8_CPP + _A8_CUDA + " ".join(flags)).encode()).hexdigest()[:10]
    _A8_EXT = load_inline(name=f"afxa8_{major}{minor}_{tag}", cpp_sources=_A8_CPP, cuda_sources=_A8_CUDA,
 functions=["a8_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("A1_VERBOSE")))
   finally:
    if saved is None:
     os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
     os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _A8_EXT
_A8_SCRATCH = {}
A8_MODE = int(os.environ.get("A8_MODE", "0"))
A8_DBG = {}
def _a8_split(cfg, max_pages, G):
 pc = max_pages * cfg["page_size"] - cfg["q_len"]
 c = (pc + G - 1) // G
 return (c + 15) & ~15
def a8_supported(cfg, max_pages=None, G=132):
 if not (cfg["window"] == 0 and cfg["q_len"] == 8 and cfg["batch"] == 1 and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0):
  return False
 if max_pages is not None and _a8_split(cfg, max_pages, G) > A8_NTL * 64:
  return False
 return True
def a8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 C = _a8_split(cfg, page_table.shape[1], G)
 assert a8_supported(cfg) and C <= A8_NTL * 64
 key = (str(dev), hq, hkv)
 sc = _A8_SCRATCH.get(key)
 if sc is None:
  part = torch.empty((hkv // 2) * 2 * G * 128 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * 2 * G * 128, dtype=torch.float32, device=dev)
  dbg = torch.zeros(16 * 4096 + 1024, dtype=torch.int64, device=dev)
  cnt = torch.zeros(64 + 1024, dtype=torch.int32, device=dev)
  sc = _A8_SCRATCH[key] = (part, lse, dbg, cnt)
  A8_DBG[key] = dbg
 part, lse, dbg, cnt = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 _a8_ext().a8_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 part, lse, out, dbg, cnt, hq, hkv, cfg["page_size"], float(cfg["qk_scale_factor"]),
 float(cfg["sm_scale"]), G, C, A8_MODE)
 return out
ATS_CPP = r"""
#include <torch/extension.h>
void ats_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor dbg,int64_t B,int64_t L,int64_t Hq,
int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,
int64_t cid,int64_t early);
"""
ATS_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define ATS_EPS 1e-5f
#ifndef ATS_TAU
#define ATS_TAU 8.f
#endif
#ifndef ATS_DBG
#define ATS_DBG 0
#endif
#ifndef ATS_NOWAIT
#define ATS_NOWAIT 0
#endif
#ifndef ATS_CLW
#define ATS_CLW 0
#endif
#ifndef ATS_EPI16
#define ATS_EPI16 0
#endif
#ifndef ATS_NOSPEC
#define ATS_NOSPEC 0
#endif
#if ATS_NOWAIT
#define ATS_WAIT() do {} while (0)
#else
#define ATS_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif

struct AtsP{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
__nv_bfloat16*out;
long long*dbg;
int Hq,Hkv,ps_shift,window,max_pages,rs,rope;
float scale2;
};

#define ATS_DEV __device__ __forceinline__
#if ATS_DBG
#define ATS_STD(cond, k, dep) do { if (cond) { long long t_ = 0, c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) : "r"((int)(dep))); \
if ((k) == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); const int i_ = ((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 + (k); \
p.dbg[i_] = t_; p.dbg[65536 + i_] = c_; } } while (0)
#define ATS_ST(cond, k) do { if (cond) { long long t_ = 0, c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_)); \
if ((k) == 0 || (k) == 9) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); const int i_ = ((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 + (k); \
p.dbg[i_] = t_; p.dbg[65536 + i_] = c_; } } while (0)
#else
#define ATS_ST(cond, k) do {} while (0)
#define ATS_STD(cond, k, dep) do {} while (0)
#endif

#ifndef AF_ROPE
#define AF_ROPE 1
#endif
ATS_DEV void af_sc(float x,float*s,float*c){
#if AF_ROPE
const float k=rintf(x*0.15915494309189535f);
float r=fmaf(-k,6.25f,x);
r=fmaf(-k,3.318530693650246e-2f,r);
r=fmaf(-k,2.430840251310684e-10f,r);
__sincosf(r,s,c);
#else
sincosf(x,s,c);
#endif
}
ATS_DEV uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
ATS_DEV void cp_async16(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src): "memory");
}
ATS_DEV void cp_async16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(src): "memory");
}
#ifndef AF_FG
#define AF_FG 1
#endif
ATS_DEV void af_cp16p(uint32_t dst,const void*src,int on){
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p cp.async.cg.shared.global [%0], [%1], 16;\n}\n" :: "r"(dst), "l"(src), "r"(on): "memory");
}
ATS_DEV uint4 lds128(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));return v;
}
ATS_DEV uint2 lds64(uint32_t a){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "r"(a));return v;
}
ATS_DEV float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
ATS_DEV uint32_t f2_to_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
ATS_DEV void cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
ATS_DEV void mma_f16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
ATS_DEV uint32_t pack_h2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}
ATS_DEV uint32_t movm_t(uint32_t x){uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y): "r"(x));return y;}
ATS_DEV void mbar_init(uint32_t a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n): "memory");}
ATS_DEV void cp_mbar_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a): "memory");}
ATS_DEV void mbar_wait0(uint32_t a){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a): "memory");
}while(!ok);
}
ATS_DEV void mbar_wait0_cl(uint32_t a){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a): "memory");
}while(!ok);
}
ATS_DEV void mbar_arrive_tx(uint32_t a,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes): "memory");
}
ATS_DEV void st_async_v4(uint32_t a,float4 v,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
:: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mb): "memory");
}
ATS_DEV void st_async_v2(uint32_t a,float x,float y,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n" :: "r"(a), "f"(x), "f"(y), "r"(mb): "memory");
}

ATS_DEV uint2 ld_coh_u2(const void*ptr){
uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "l"(ptr): "memory");return v;
}

ATS_DEV int ld_i32(const int*ptr){int v;asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v): "l"(ptr): "memory");return v;}
ATS_DEV float ld_f32(const float*ptr){float v;asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(v): "l"(ptr): "memory");return v;}
ATS_DEV long long ld_i64(const int64_t*ptr){long long v;asm volatile("ld.global.b64 %0, [%1];\n" : "=l"(v): "l"(ptr): "memory");return v;}
ATS_DEV void cl_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");}
ATS_DEV void cl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");}
ATS_DEV uint32_t mapa(uint32_t a,int rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r): "r"(a), "r"(rank));return r;}
ATS_DEV void named_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n): "memory");}


template<int HS>ATS_DEV uint32_t koff(int key,int c){
if(HS==2)return key*128+((c^((key&1)<<2))<<4);
return key*64+(c<<4);
}
template<int HS>ATS_DEV uint32_t voff(int key,int c){
if(HS==2)return key*128+((c^(((key>>1)&3)<<1))<<4);
return(key>>1)*128+(((((key&1)<<2)|c)^(((key>>1)&1)<<2))<<4);
}

template<int HS,int C,int NQW,int NGW,int LQ>struct AtsCfg{
static constexpr int NW=NQW+NGW,NT=32*NW;
static constexpr int NMAX=2048;
static constexpr int TK=(((NMAX+C-1)/C)+15)/16*16;
static constexpr int NB=TK/16;
static constexpr int NTASK=HS*NB;
static constexpr int RB=HS*64;
static constexpr int KVO=TK*RB;
static constexpr int KVB=2*TK*RB;
static constexpr int ROWS=HS*8;
static constexpr int NRO=(ROWS+C-1)/C;
static constexpr int LPR=RB/16;
static constexpr int KPI=32/LPR;
static constexpr int GI=16/KPI;
static constexpr int NBG=(NB+NGW-1)/NGW;
static constexpr int NVQ=HS*8;
static constexpr int NVK=2*HS*LQ;
static constexpr int NPQ=(NVQ*16+32*NQW-1)/(32*NQW);
static constexpr int NPK=(NVK*16+32*NGW-1)/(32*NGW);

static constexpr int PART=0+KVB;
static constexpr int PML=PART+NW*8*64*4;
static constexpr int Q8=PML+NW*8*8;
static constexpr int OB=Q8+HS*8*64;
static constexpr int OM=OB+NRO*C*64*4;
static constexpr int SCL=OM+NRO*C*8;
static constexpr int MB=(SCL+8+7)/8*8;
static constexpr int SMEM=MB+(NB+1)*8;
static_assert(NTASK%NW==0||NTASK<NW, "tasks per warp");
static_assert(NW%HS==0, "a warp keeps one kv head");
static_assert(NRO<=NQW, "owner rows on Q warps");
};



template<int HS,int C,int E,int NQW,int NGW,int LQ>
__global__ void __launch_bounds__(32*(NQW+NGW),(LQ>1?2:1))ats_kernel(AtsP p){
using Cf=AtsCfg<HS,C,NQW,NGW,LQ>;
constexpr int NW=Cf::NW,NT=Cf::NT,NB=Cf::NB,ROWS=Cf::ROWS,NRO=Cf::NRO;
constexpr int RB=Cf::RB,KVO=Cf::KVO;
extern __shared__ __align__(128)uint8_t smem[];
const uint32_t sb=smem_u32(smem);
const uint32_t kv_u=sb,mb_u=sb+Cf::MB,omb_u=mb_u+NB*8;
float*part=reinterpret_cast<float*>(smem+Cf::PART);
float*pml=reinterpret_cast<float*>(smem+Cf::PML);
uint8_t*q8=smem+Cf::Q8;
float*obuf=reinterpret_cast<float*>(smem+Cf::OB);
float*oml=reinterpret_cast<float*>(smem+Cf::OM);
float*scl_s=reinterpret_cast<float*>(smem+Cf::SCL);

const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z/LQ,tq=blockIdx.z-b*LQ;
const int trow=b*LQ;
const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;
const int sh=p.ps_shift,psm=(1<<sh)-1;
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int Pc=(p.max_pages<<sh)-LQ;

if(E==0)ATS_WAIT();
asm volatile("griddepcontrol.launch_dependents;");
ATS_ST(tid==0,0);

int seq;
const bool isq=warp<NQW;
#ifndef AF_RK
#define AF_RK 1
#endif
constexpr bool FGC=AF_FG&&LQ==1&&C==16&&HS==1&&E==0&&NGW==4&&NQW==4;
constexpr bool RKC=FGC&&AF_RK;
bool af_fast=false;
uint2 af_raw=make_uint2(0,0);
long long af_crow=0;
float af_if1=0.f,af_if2=0.f;
float4 gsig=make_float4(0.f,0.f,0.f,0.f);


if(!isq){
const int gw=warp-NQW,gt=tid-32*NQW,d0=(gt&15)*4;
seq=ld_i32(p.seq_lens+b);

const int ns=min(Pc+tq+1,p.window),sts=Pc+tq+1-ns;
const int chs=(((ns+C-1)/C)+15)&~15;
const int c0s=min(ns,rank*chs);
int spos[Cf::NBG][Cf::GI],pv[Cf::NBG][Cf::GI];
#pragma unroll
for(int bi=0;bi<Cf::NBG;bi++){
const int blk=gw+bi*NGW;
#pragma unroll
for(int i=0;i<Cf::GI;i++){
const int j=blk*16+i*Cf::KPI+lane/Cf::LPR;
spos[bi][i]=min(max(sts+c0s+j,0),max(Pc-1,0));
pv[bi][i]=0;
#if !ATS_NOSPEC
if(blk<NB)pv[bi][i]=ld_i32(ptab+(spos[bi][i]>>sh));
#endif
}
}

uint2 kraw[Cf::NPK];
long long crow=0;
float ksc=1.f,vsc=1.f,if1=0.f,if2=0.f;
auto load_kv=[&](){
#pragma unroll
for(int i=0;i<Cf::NPK;i++){
const int u=i*(32*NGW/16)+(gt>>4),r=u%(2*HS),tok=u/(2*HS);
kraw[i]=make_uint2(0,0);
if(u<Cf::NVK&&tok<=tq){
const int col=r<HS?p.Hq+hg*HS+r:p.Hq+p.Hkv+hg*HS+(r-HS);
kraw[i]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+d0);
}
}
crow=ld_i64(p.cache_loc+trow+tq);
ksc=ld_f32(p.k_scale);vsc=ld_f32(p.v_scale);
if(p.rope){if1=ld_f32(p.inv_freq+(d0>>1));if2=ld_f32(p.inv_freq+(d0>>1)+1);}
};
if constexpr(RKC){
if(rank==15&&warp==7){
const int r=lane>>4,d0k=(lane&15)*4;
const int col=r==0?p.Hq+hg:p.Hq+p.Hkv+hg;
af_raw=ld_coh_u2(p.qkv+(long long)trow*p.rs+col*64+d0k);
af_crow=ld_i64(p.cache_loc+trow);
if(p.rope){af_if1=ld_f32(p.inv_freq+(d0k>>1));af_if2=ld_f32(p.inv_freq+(d0k>>1)+1);}
}
}else{
if(E==0)load_kv();
}
constexpr bool FG=AF_FG&&LQ==1&&C==16&&HS==1&&E==0&&NGW==4;
if constexpr(!FG){if(tid==32*NQW)for(int i=0;i<NB;i++)mbar_init(mb_u+8*i,32);}
if(tid==32*NQW){
mbar_init(omb_u,1);
if(nr>0)mbar_arrive_tx(omb_u,nr*C*(64*4+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
if constexpr(FG){
if(lane==0){mbar_init(mb_u+8*gw,32);mbar_init(mb_u+8*(gw+NGW),32);}
__syncwarp();
}else{
named_bar(1,32*NGW);
}
const int tot=seq+tq+1;
const int n=min(tot,p.window),st=tot-n;
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const int piece=lane%Cf::LPR;
const long long Hkv64=(long long)p.Hkv*64;
const uint8_t*kgb=p.kc+hg*RB+piece*16;
const uint8_t*vgb=p.vc+hg*RB+piece*16;
ATS_ST(tid==32*NQW,1);
const bool fast=FG&&seq==Pc&&ns==2048;
if(fast){
#pragma unroll
for(int bi=0;bi<Cf::NBG;bi++){
const int blk=gw+bi*NGW;
#pragma unroll
for(int i=0;i<Cf::GI;i++){
const int j=blk*16+i*Cf::KPI+lane/Cf::LPR,pos=sts+c0s+j;
const uint32_t dk=kv_u+koff<HS>(j,piece),dv=kv_u+KVO+voff<HS>(j,piece);
const long long off=(long long)((pv[bi][i]<<sh)|(pos&psm))*Hkv64;
const int on=pos<Pc;
af_cp16p(dk,kgb+off,on);
af_cp16p(dv,vgb+off,on);
}
cp_mbar_arrive(mb_u+8*blk);
}
}else{
#pragma unroll
for(int bi=0;bi<Cf::NBG;bi++){
const int blk=gw+bi*NGW;
if(blk<NB){
int row[Cf::GI];
#pragma unroll
for(int i=0;i<Cf::GI;i++){
const int j=blk*16+i*Cf::KPI+lane/Cf::LPR,pos=st+c0+j;
row[i]=pv[bi][i];
if(j<cnt&&pos<seq&&(ATS_NOSPEC||(pos>>sh)!=(spos[bi][i]>>sh)))row[i]=ld_i32(ptab+(pos>>sh));
}
if(bi==0)ATS_STD(tid==32*NQW,10,row[0]);
#pragma unroll
for(int i=0;i<Cf::GI;i++){
const int j=blk*16+i*Cf::KPI+lane/Cf::LPR,pos=st+c0+j;
const uint32_t dk=kv_u+koff<HS>(j,piece),dv=kv_u+KVO+voff<HS>(j,piece);
if(j<cnt&&pos<seq){
const long long off=(long long)((row[i]<<sh)|(pos&psm))*Hkv64;
cp_async16(dk,kgb+off);
cp_async16(dv,vgb+off);
}else if(j>=cnt){
cp_async16z(dk,p.kc);
cp_async16z(dv,p.vc);
}
}
cp_mbar_arrive(mb_u+8*blk);
}
}
}
ATS_ST(tid==32*NQW,2);
if(E==1){ATS_WAIT();load_kv();}
af_fast=fast&&RKC;
if constexpr(RKC){if(!fast)load_kv();}
if(!af_fast){
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc;
#pragma unroll
for(int i=0;i<Cf::NPK;i++){
const int u=i*(32*NGW/16)+(gt>>4),r=u%(2*HS),tok=u/(2*HS);
const int j=seq+tok-st-c0;

if(u<Cf::NVK&&tok<=tq&&j>=0&&j<cnt){
const bool isk=r<HS;
const int hl=isk?r:r-HS;
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&kraw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&kraw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float scv=isk?rsqrtf(ss*(1.f/64.f)+ATS_EPS):vsc_inv;
x0*=scv;x1*=scv;x2*=scv;x3*=scv;
if(isk&&p.rope){
const float pos=(float)(seq+tok);
float s0,c0_,s1,c1_;
af_sc(__fmul_rn(pos,if1),&s0,&c0_);
af_sc(__fmul_rn(pos,if2),&s1,&c1_);
const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;
const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(isk){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(tok==tq)
*reinterpret_cast<uint32_t*>((isk?p.kc:p.vc)+crow*(p.Hkv*64)+(hg*HS+hl)*64+d0)=packed;
const int c=hl*4+(d0>>4);
const uint32_t a=isk?koff<HS>(j,c):KVO+voff<HS>(j,c);
*reinterpret_cast<uint32_t*>(smem+a+(d0&15))=packed;
}
}
}
}


if(isq){
if(E==1)ATS_WAIT();
const int d0=(tid&15)*4;
seq=ld_i32(p.seq_lens+b);
uint2 raw[Cf::NPQ];
#pragma unroll
for(int i=0;i<Cf::NPQ;i++){
const int v=i*(32*NQW/16)+(tid>>4);
raw[i]=make_uint2(0,0);
if(v<Cf::NVQ)raw[i]=ld_coh_u2(p.qkv+(long long)(trow+tq)*p.rs+(hg*HS*8+v)*64+d0);
}
uint2 graw=make_uint2(0,0);
if(warp<nr){
const int r=warp*C+rank;
graw=ld_coh_u2(p.qkv+(long long)(trow+tq)*p.rs+(p.Hq+2*p.Hkv)*64+(hg*HS*8+r)*64+d0);
}
const float ksc=ld_f32(p.k_scale),vsc=ld_f32(p.v_scale);
float if1=0.f,if2=0.f;
if(p.rope){if1=ld_f32(p.inv_freq+(d0>>1));if2=ld_f32(p.inv_freq+(d0>>1)+1);}
ATS_ST(tid==0,3);
if(tid==0){scl_s[0]=ksc;scl_s[1]=vsc;}
#pragma unroll
for(int i=0;i<Cf::NPQ;i++){
const int v=i*(32*NQW/16)+(tid>>4);
if(v<Cf::NVQ){
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float scv=rsqrtf(ss*(1.f/64.f)+ATS_EPS);
x0*=scv;x1*=scv;x2*=scv;x3*=scv;
if(p.rope){
const float pos=(float)(seq+tq);
float s0,c0_,s1,c1_;
af_sc(__fmul_rn(pos,if1),&s0,&c0_);
af_sc(__fmul_rn(pos,if2),&s1,&c1_);
const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;
const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;
x0=y0;x1=y1;x2=y2;x3=y3;
}
*reinterpret_cast<uint32_t*>(q8+v*64+d0)=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
}
}
if(warp<nr&&lane<16){
const __nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
gsig.x=1.f/(1.f+__expf(-__low2float(g01)));gsig.y=1.f/(1.f+__expf(-__high2float(g01)));
gsig.z=1.f/(1.f+__expf(-__low2float(g23)));gsig.w=1.f/(1.f+__expf(-__high2float(g23)));
}
}
__syncthreads();
cl_arrive_relaxed();
#if ATS_CLW
cl_wait();
#endif
ATS_ST(tid==0,4);
if constexpr(RKC){
if(rank==15&&warp==7&&af_fast){
const bool isk=(lane>>4)==0;
const int d0=(lane&15)*4;
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&af_raw.x),x23=*reinterpret_cast<__nv_bfloat162*>(&af_raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float kk=scl_s[0],vv=scl_s[1];
const float scv=isk?rsqrtf(ss*(1.f/64.f)+ATS_EPS):1.f/vv;
x0*=scv;x1*=scv;x2*=scv;x3*=scv;
if(isk&&p.rope){
const float pos=(float)seq;
float s0,c0_,s1,c1_;
af_sc(__fmul_rn(pos,af_if1),&s0,&c0_);
af_sc(__fmul_rn(pos,af_if2),&s1,&c1_);
const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;
const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(isk){const float ki=1.f/kk;x0*=ki;x1*=ki;x2*=ki;x3*=ki;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>((isk?p.kc:p.vc)+af_crow*(p.Hkv*64)+hg*64+d0)=packed;
const int c=d0>>4;
const uint32_t a=isk?koff<HS>(127,c):KVO+voff<HS>(127,c);
*reinterpret_cast<uint32_t*>(smem+a+(d0&15))=packed;
__syncwarp();
}
}


const int tot=seq+tq+1;
const int n=min(tot,p.window);
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const float ksc=scl_s[0],vsc=scl_s[1];
const float sc=p.scale2*ksc;
const int h=warp%HS;
{
uint32_t qf[8];
{
const uint4 r=lds128(smem_u32(q8)+(h*8+g)*64+16*t);
cvt2(r.x,qf[0],qf[1]);cvt2(r.y,qf[2],qf[3]);cvt2(r.z,qf[4],qf[5]);cvt2(r.w,qf[6],qf[7]);
}
float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
float lc[4]={0.f,0.f,0.f,0.f};
const uint32_t ones[4]={0x3C003C00u,0x3C003C00u,0x3C003C00u,0x3C003C00u};
float nm0=1e30f*sc,nm1=1e30f*sc;
const float thr_add=ATS_TAU/sc;
const int vcp=h*4+(g>>1),vh=(g&1)<<3;
#pragma unroll
for(int bi=0;bi<(NB*HS+NW-1)/NW;bi++){
const int blk=warp/HS+bi*(NW/HS);
const int k0=blk*16;
if(blk>=NB||k0>=cnt)break;
mbar_wait0(mb_u+8*blk);
if(bi==0)ATS_ST(tid==0,5);
if(bi==0)ATS_ST(tid==NT-32,11);
float s[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=lds128(kv_u+koff<HS>(k0+g,h*4+t)),kb=lds128(kv_u+koff<HS>(k0+8+g,h*4+t));
uint32_t a[4],a2[4];
float s2[4]={0.f,0.f,0.f,0.f};
cvt2(ka.x,a[0],a[2]);cvt2(kb.x,a[1],a[3]);mma_f16(s,a,qf[0],qf[1]);
cvt2(ka.y,a2[0],a2[2]);cvt2(kb.y,a2[1],a2[3]);mma_f16(s2,a2,qf[2],qf[3]);
cvt2(ka.z,a[0],a[2]);cvt2(kb.z,a[1],a[3]);mma_f16(s,a,qf[4],qf[5]);
cvt2(ka.w,a2[0],a2[2]);cvt2(kb.w,a2[1],a2[3]);mma_f16(s2,a2,qf[6],qf[7]);
s[0]+=s2[0];s[1]+=s2[1];s[2]+=s2[2];s[3]+=s2[3];
}
if(k0+16>cnt){
if(k0+g>=cnt){s[0]=-INFINITY;s[1]=-INFINITY;}
if(k0+8+g>=cnt){s[2]=-INFINITY;s[3]=-INFINITY;}
}
if(bi==0||__any_sync(~0u,fmaxf(s[0],s[2])>m0+thr_add||fmaxf(s[1],s[3])>m1+thr_add)){
float x0=fmaxf(s[0],s[2]),x1=fmaxf(s[1],s[3]);
#pragma unroll
for(int k=4;k<32;k<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,k));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,k));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float f0=ex2((m0-n0)*sc),f1=ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
if(bi>0){
lc[0]*=f0;lc[1]*=f1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=f0;o[i][2]*=f0;o[i][1]*=f1;o[i][3]*=f1;}
}
}
const float p0=ex2(fmaf(s[0],sc,nm0)),p1=ex2(fmaf(s[1],sc,nm1));
const float p2=ex2(fmaf(s[2],sc,nm0)),p3=ex2(fmaf(s[3],sc,nm1));
const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));
mma_f16(lc,ones,pb0,pb1);
{
const int tA=k0+2*t;
const uint32_t V=kv_u+KVO;
const uint2 vA=lds64(V+voff<HS>(tA,vcp)+vh),vB=lds64(V+voff<HS>(tA+1,vcp)+vh);
const uint2 vC=lds64(V+voff<HS>(tA+8,vcp)+vh),vD=lds64(V+voff<HS>(tA+9,vcp)+vh);
uint32_t a[4][4];
cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);
}
}
l0=lc[0];l1=lc[1];
ATS_STD(tid==0,12,__float_as_int(o[3][3]));
ATS_STD(tid==NT-32,13,__float_as_int(o[3][3]));

#pragma unroll
for(int e=0;e<2;e++){
const int row=2*t+e;
float4*rp=reinterpret_cast<float4*>(part+(warp*8+row)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
if(g==0)*reinterpret_cast<float2*>(pml+(warp*8+row)*2)=make_float2((e?m1:m0)*sc,e?l1:l0);
}
}
__syncthreads();
ATS_ST(tid==0,6);


#if !ATS_CLW
cl_wait();
#endif
ATS_ST(tid==0,14);
{
constexpr int NWH=NW/HS;
const uint32_t ob_u=smem_u32(obuf),om_u=smem_u32(oml);
for(int it=tid;it<ROWS*16;it+=NT){
const int row=it>>4,dg=it&15;
const int hh=row>>3,qh=row&7;
float ms[NWH],ls[NWH],M=-1e30f;
#pragma unroll
for(int k=0;k<NWH;k++){
const float2 v=*reinterpret_cast<const float2*>(pml+((k*HS+hh)*8+qh)*2);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<NWH;k++){
const float w=ex2(ms[k]-M);
lt+=ls[k]*w;
const float4 v=*reinterpret_cast<const float4*>(part+((k*HS+hh)*8+qh)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const int own=row%C,ro=row/C;
const uint32_t rmb=mapa(omb_u,own);
st_async_v4(mapa(ob_u+((ro*C+rank)*64+dg*4)*4,own),acc,rmb);
if(dg==0)st_async_v2(mapa(om_u+(ro*C+rank)*8,own),M,lt,rmb);
}
}
ATS_ST(tid==0,7);
if(nr==0||warp>=nr)return;

mbar_wait0(omb_u);
ATS_ST(lane==0&&warp==0,8);
{
const int ro=warp,half=lane>>4,dg=lane&15;
float M=-1e30f;
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#if ATS_EPI16
float2 mls[C];
#pragma unroll
for(int s=0;s<C;s++){mls[s]=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);M=fmaxf(M,mls[s].x);}
#pragma unroll
for(int s=0;s<C;s++){
const float w=ex2(mls[s].x-M);
lt+=mls[s].y*w;
const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
#else
#pragma unroll
for(int s=half;s<C;s+=2)M=fmaxf(M,oml[(ro*C+s)*2]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
#pragma unroll
for(int s=half;s<C;s+=2){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);
const float w=ex2(ml.x-M);
lt+=ml.y*w;
const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
#endif
const float scl=vsc/lt;
acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rr=rsqrtf(ss*(1.f/64.f)+ATS_EPS);
if(half==0){
const int r=ro*C+rank;
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*rr*gsig.x,acc.y*rr*gsig.y);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*rr*gsig.z,acc.w*rr*gsig.w);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)(trow+tq)*p.Hq*64+(hg*HS*8+r)*64+dg*4)=ov;
}
}
ATS_ST(lane==0&&warp==0,9);
}











#define TG_NS 144
#define TG_KS 0
#define TG_VS (TG_KS + TG_NS * 64)
#define TG_KF (TG_VS + TG_NS * 64)
#define TG_VF (TG_KF + TG_NS * 128)
#define TG_HM (TG_VF + TG_NS * 128)
#define TG_SL (TG_HM + 4 * 528 * 4)
#define TG_SML (TG_SL + 16 * 512)
#define TG_RED (TG_SML + 16 * 16)
#define TG_LRED (TG_RED + 8 * 512)
#define TG_SCL (TG_LRED + 8 * 8)
#define TG_MB (TG_SCL + 8)
#define TG_SMEM (TG_MB + 8)
#ifndef TG_DBG
#define TG_DBG 0
#endif

ATS_DEV void tg_ldsm4(uint32_t a,uint32_t*r){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]): "r"(a));
}
ATS_DEV void tg_ldsm4t(uint32_t a,uint32_t*r){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]): "r"(a));
}
ATS_DEV void tg_sts128(uint32_t a,uint32_t x,uint32_t y,uint32_t z,uint32_t w){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w): "memory");
}
ATS_DEV void tg_sts64(uint32_t a,uint32_t x,uint32_t y){
asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(a), "r"(x), "r"(y): "memory");
}
ATS_DEV uint32_t ld_coh_u1(const void*ptr){
uint32_t v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v): "l"(ptr): "memory");return v;
}
ATS_DEV unsigned short ld_coh_h(const void*ptr){
unsigned short v;asm volatile("ld.relaxed.gpu.global.b16 %0, [%1];\n" : "=h"(v): "l"(ptr): "memory");return v;
}
ATS_DEV uint32_t tg_kf(int key,int c8){return key*128+((c8^(key&7))<<4);}


template<int NBW>
ATS_DEV void tg_compute(uint32_t sb,int b0,const uint32_t*qf,float sc,int lane,int g,int t4,
int base,int vlo,int vhi,float(&o)[4][4],float&M0,float&M1,float&l0,float&l1){
float S[NBW][4];
#pragma unroll
for(int b=0;b<NBW;b++){
const int kb=(b<4?b0+b:8)*16;
float s2[4]={0.f,0.f,0.f,0.f};
S[b][0]=S[b][1]=S[b][2]=S[b][3]=0.f;
const int row=kb+(lane&7)+((lane>>3)&1)*8;
#pragma unroll
for(int kk=0;kk<4;kk++){
uint32_t a[4];
tg_ldsm4(sb+TG_KF+tg_kf(row,2*kk+(lane>>4)),a);
mma_f16(kk&1?s2:S[b],a,qf[2*kk],qf[2*kk+1]);
}
#pragma unroll
for(int i=0;i<4;i++)S[b][i]+=s2[i];

const int p0=(b<4?base+kb:base-144+kb);
if(p0<vlo||p0+15>vhi){
const int pa=p0+g,pb=p0+8+g;
if(pa<vlo||pa>vhi){S[b][0]=-INFINITY;S[b][1]=-INFINITY;}
if(pb<vlo||pb>vhi){S[b][2]=-INFINITY;S[b][3]=-INFINITY;}
}
}
float m0=-1e30f,m1=-1e30f;
#pragma unroll
for(int b=0;b<NBW;b++){m0=fmaxf(m0,fmaxf(S[b][0],S[b][2]));m1=fmaxf(m1,fmaxf(S[b][1],S[b][3]));}
#pragma unroll
for(int s=4;s<32;s<<=1){m0=fmaxf(m0,__shfl_xor_sync(~0u,m0,s));m1=fmaxf(m1,__shfl_xor_sync(~0u,m1,s));}
const float nm0=-m0*sc,nm1=-m1*sc;
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
l0=0.f;l1=0.f;
#pragma unroll
for(int b=0;b<NBW;b++){
const int kb=(b<4?b0+b:8)*16;
const float p0=ex2(fmaf(S[b][0],sc,nm0)),p1=ex2(fmaf(S[b][1],sc,nm1));
const float p2=ex2(fmaf(S[b][2],sc,nm0)),p3=ex2(fmaf(S[b][3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));
const int row=kb+(lane&7)+((lane>>4)&1)*8;
#pragma unroll
for(int mt=0;mt<4;mt++){
uint32_t a[4];
tg_ldsm4t(sb+TG_VF+tg_kf(row,2*mt+((lane>>3)&1)),a);
mma_f16(o[mt],a,pb0,pb1);
}
}
#pragma unroll
for(int s=4;s<32;s<<=1){l0+=__shfl_xor_sync(~0u,l0,s);l1+=__shfl_xor_sync(~0u,l1,s);}
M0=m0*sc;M1=m1*sc;
}



ATS_DEV void tg_rope_sc(float pos,float f,float*s,float*c){

const float x=__fmul_rn(pos,f);
const float k=rintf(x*0.15915494309189535f);
float r=fmaf(-k,6.25f,x);
r=fmaf(-k,3.318530693650246e-2f,r);
r=fmaf(-k,2.430840251310684e-10f,r);
__sincosf(r,s,c);
}
ATS_DEV uint4 ld_coh_u4(const void*ptr){
uint4 v;asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "l"(ptr): "memory");return v;
}
ATS_DEV float4 ld_f32x4(const float*ptr){
float4 v;asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w): "l"(ptr): "memory");return v;
}
ATS_DEV void tg_sts32(uint32_t a,uint32_t x){asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(a), "r"(x): "memory");}




ATS_DEV void tg_conv_row(uint32_t sb,int slot,bool isv){
const uint32_t src=sb+(isv?TG_VS:TG_KS)+slot*64;
const uint4 w0=lds128(src),w1=lds128(src+16),w2=lds128(src+32),w3=lds128(src+48);
const uint32_t w[16]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w,w2.x,w2.y,w2.z,w2.w,w3.x,w3.y,w3.z,w3.w};
uint32_t lo[16],hi[16];
#pragma unroll
for(int j=0;j<16;j++)cvt2(w[j],lo[j],hi[j]);
if(isv){
#pragma unroll
for(int c=0;c<8;c++)tg_sts128(sb+TG_VF+tg_kf(slot,c),lo[2*c],hi[2*c],lo[2*c+1],hi[2*c+1]);
}else{
#pragma unroll
for(int kk=0;kk<4;kk++){
tg_sts128(sb+TG_KF+tg_kf(slot,2*kk),lo[kk],lo[kk+4],lo[kk+8],lo[kk+12]);
tg_sts128(sb+TG_KF+tg_kf(slot,2*kk+1),hi[kk],hi[kk+4],hi[kk+8],hi[kk+12]);
}
}
}

template<int E>
__global__ void __launch_bounds__(256,1)ats_kernel_tg(AtsP p){
extern __shared__ __align__(1024)uint8_t smem[];
const uint32_t sb=smem_u32(smem);
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t4=lane&3;
const int rank=blockIdx.x,h=blockIdx.y,tg=blockIdx.z,j0=4*tg;
const int tl=warp>>1,ks=warp&1,tok=j0+tl;
const int sh=p.ps_shift,psm=(1<<sh)-1,W=p.window;
const int*ptab=p.page_table;
const long long Hkv64=(long long)p.Hkv*64;
const int Pc=(p.max_pages<<sh)-8;

if(E==0)ATS_WAIT();
asm volatile("griddepcontrol.launch_dependents;");
ATS_ST(tid==0,0);
#if ATS_DBG
if(tid==0){uint32_t sm_;asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));p.dbg[65536+((blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x)*16+15]=sm_;}
#endif




const int seq=ld_i32(p.seq_lens);
const int key=tid&127;
const bool isv=tid>=128;
const bool xg=(rank==0)&&(warp==0);
const int xkey=128+(lane&15);
const bool xisv=lane>=16;
const int baseS=Pc+j0+4-128*(16-rank);
const int spA=min(max(baseS+key,0),max(Pc-1,0));
const int spB=min(max(baseS-144+xkey,0),max(Pc-1,0));
const int pvA=ld_i32(ptab+(spA>>sh));
const int pvB=xg?ld_i32(ptab+(spB>>sh)):0;

uint4 qa=make_uint4(0,0,0,0),qb=make_uint4(0,0,0,0);
uint2 nraw=make_uint2(0,0);
unsigned short graw[4]={0,0,0,0};
long long crow=0;
const int NN=j0+4;
const bool nk=(rank==15)&&(tid<NN*32);
const int nu=tid>>4,nd0=(tid&15)*4,ntok=nu>>1;
const bool nisk=!(nu&1);
auto load_pred=[&](){
const __nv_bfloat16*qrow=p.qkv+(long long)tok*p.rs+(h*8+g)*64+16*t4;
qa=ld_coh_u4(qrow);qb=ld_coh_u4(qrow+8);
if(nk){
const int col=nisk?p.Hq+h:p.Hq+p.Hkv+h;
nraw=ld_coh_u2(p.qkv+(long long)ntok*p.rs+col*64+nd0);
if(tg==1)crow=ld_i64(p.cache_loc+ntok);
}
if(warp==0){
const int ot=j0+(rank>>2),oh=h*8+2*(rank&3),d=16*(lane>>3)+(lane&7);
const __nv_bfloat16*grow=p.qkv+(long long)ot*p.rs+(p.Hq+2*p.Hkv)*64+oh*64+d;
graw[0]=ld_coh_h(grow);graw[1]=ld_coh_h(grow+8);graw[2]=ld_coh_h(grow+64);graw[3]=ld_coh_h(grow+72);
}
};
if(E==0)load_pred();
const float ksc=ld_f32(p.k_scale),vsc=ld_f32(p.v_scale);
float4 if0=make_float4(0.f,0.f,0.f,0.f),if1=if0;
float ifn0=0.f,ifn1=0.f;
if(p.rope){
if0=ld_f32x4(p.inv_freq+8*t4);if1=ld_f32x4(p.inv_freq+8*t4+4);
if(nk&&nisk){ifn0=ld_f32(p.inv_freq+(nd0>>1));ifn1=ld_f32(p.inv_freq+(nd0>>1)+1);}
}

if(tid==0){
mbar_init(sb+TG_MB,1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncwarp();
if(tid==0)mbar_arrive_tx(sb+TG_MB,16*(512+16));
cl_arrive_relaxed();


const int hi=seq+j0+4,lo=max(seq+j0+1-W,0);
const int base=hi-128*(16-rank);
const bool extra=(rank==0)&&(base>lo);
ATS_STD(tid==0,1,pvA+seq);



#pragma unroll
for(int x=0;x<2;x++){
if(x==1&&!xg)break;
const int pos=x?base-144+xkey:base+key,sp=x?spB:spA;
int ridx=-1;
if(pos>=lo&&pos<seq){
int row=x?pvB:pvA;
if((pos>>sh)!=(sp>>sh))row=ld_i32(ptab+(pos>>sh));
ridx=(row<<sh)|(pos&psm);
}
const int c=lane&3;
#pragma unroll
for(int i=0;i<4;i++){
const int sl=8*i+(lane>>2);
const int ri=__shfl_sync(~0u,ridx,sl);
const bool v=x?(i>=2):isv;
const int slot=x?128+(sl&15):32*(warp&3)+sl;
const uint32_t d=sb+(v?TG_VS:TG_KS)+slot*64+c*16;
const uint8_t*src0=(v?p.vc:p.kc);
if(ri>=0)cp_async16(d,src0+(long long)ri*Hkv64+h*64+c*16);
else cp_async16z(d,src0);
}
}
ATS_ST(tid==0,2);
if(E==1){ATS_WAIT();load_pred();}
if(tid==0){reinterpret_cast<float*>(smem+TG_SCL)[0]=ksc;reinterpret_cast<float*>(smem+TG_SCL)[1]=vsc;}


uint32_t qf[8];
{
const uint32_t qw[8]={qa.x,qa.y,qa.z,qa.w,qb.x,qb.y,qb.z,qb.w};
const float ifr[8]={if0.x,if0.y,if0.z,if0.w,if1.x,if1.y,if1.z,if1.w};
float x[16],ss=0.f;
#pragma unroll
for(int i=0;i<8;i++){
const __nv_bfloat162 v2=*reinterpret_cast<const __nv_bfloat162*>(&qw[i]);
x[2*i]=__low2float(v2);x[2*i+1]=__high2float(v2);
}
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float rn=rsqrtf(ss*(1.f/64.f)+ATS_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=rn;
if(p.rope){
const float pos=(float)(seq+tok);
#pragma unroll
for(int i=0;i<8;i++){
float s_,c_;
tg_rope_sc(pos,ifr[i],&s_,&c_);
const float y0=x[2*i]*c_-x[2*i+1]*s_,y1=x[2*i]*s_+x[2*i+1]*c_;
x[2*i]=y0;x[2*i+1]=y1;
}
}
#pragma unroll
for(int i=0;i<8;i++){
uint32_t lo_,hi_;
cvt2(f2_to_e4m3x2(x[2*i],x[2*i+1]),lo_,hi_);
qf[i]=lo_;
}
}
ATS_STD(tid==0,3,qf[7]);

if(nk){
const __nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&nraw.x),x23=*reinterpret_cast<__nv_bfloat162*>(&nraw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float scv=nisk?rsqrtf(ss*(1.f/64.f)+ATS_EPS):1.f/vsc;
x0*=scv;x1*=scv;x2*=scv;x3*=scv;
if(nisk&&p.rope){
const float pos=(float)(seq+ntok);
float s0,c0_,s1,c1_;
tg_rope_sc(pos,ifn0,&s0,&c0_);
tg_rope_sc(pos,ifn1,&s1,&c1_);
const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;
const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(nisk){const float ki=1.f/ksc;x0*=ki;x1*=ki;x2*=ki;x3*=ki;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(tg==1)*reinterpret_cast<uint32_t*>((nisk?p.kc:p.vc)+crow*Hkv64+h*64+nd0)=packed;
uint32_t f0,f1;
cvt2(packed,f0,f1);
const int slot=seq+ntok-base;
const int j=nd0>>2;
if(nisk){
tg_sts32(sb+TG_KF+tg_kf(slot,2*(j&3))+(j>>2)*4,f0);
tg_sts32(sb+TG_KF+tg_kf(slot,2*(j&3)+1)+(j>>2)*4,f1);
}else{
tg_sts64(sb+TG_VF+tg_kf(slot,nd0>>3)+(nd0&7)*2,f0,f1);
}
}
ATS_ST(tid==0,4);

asm volatile("cp.async.wait_all;\n" ::: "memory");
__syncwarp();
ATS_ST(tid==0,5);
{
const int pos=base+key;
if(!(pos>=seq&&pos<hi))tg_conv_row(sb,key,isv);
if(xg)tg_conv_row(sb,xkey,xisv);
}

float gs[4];
#pragma unroll
for(int i=0;i<4;i++)gs[i]=__fdividef(1.f,1.f+__expf(-__bfloat162float(__ushort_as_bfloat16(graw[i]))));
__syncthreads();
ATS_ST(tid==0,6);


const float sc=p.scale2*ksc;
const int vlo=max(seq+tok+1-W,0),vhi=seq+tok;
float o[4][4],M0,M1,l0,l1;
if(extra&&ks==0)tg_compute<5>(sb,0,qf,sc,lane,g,t4,base,vlo,vhi,o,M0,M1,l0,l1);
else tg_compute<4>(sb,4*ks,qf,sc,lane,g,t4,base,vlo,vhi,o,M0,M1,l0,l1);
ATS_STD(tid==0,7,__float_as_int(o[3][3]));
ATS_STD(tid==224,8,__float_as_int(o[3][3]));

float*hm=reinterpret_cast<float*>(smem+TG_HM)+tl*528;
if(ks==1){
#pragma unroll
for(int i=0;i<4;i++)reinterpret_cast<float4*>(hm)[i*32+lane]=make_float4(o[i][0],o[i][1],o[i][2],o[i][3]);
if(g==0)reinterpret_cast<float4*>(hm+512)[t4]=make_float4(M0,l0,M1,l1);
}
__syncthreads();
if(ks==0){
const float4 mb=reinterpret_cast<const float4*>(hm+512)[t4];
const float n0=fmaxf(M0,mb.x),n1=fmaxf(M1,mb.z);
const float fa0=ex2(M0-n0),fb0=ex2(mb.x-n0),fa1=ex2(M1-n1),fb1=ex2(mb.z-n1);
#pragma unroll
for(int i=0;i<4;i++){
const float4 v=reinterpret_cast<const float4*>(hm)[i*32+lane];
o[i][0]=o[i][0]*fa0+v.x*fb0;o[i][2]=o[i][2]*fa0+v.z*fb0;
o[i][1]=o[i][1]*fa1+v.y*fb1;o[i][3]=o[i][3]*fa1+v.w*fb1;
}
l0=l0*fa0+mb.y*fb0;l1=l1*fa1+mb.w*fb1;M0=n0;M1=n1;
}
ATS_STD(tid==0,10,__float_as_int(o[3][3]));
cl_wait();
ATS_ST(tid==0,11);
if(ks==0){
const int own=tl*4+t4;
const uint32_t mbr=mapa(sb+TG_MB,own);
const uint32_t dst=mapa(sb+TG_SL+rank*512,own);
#pragma unroll
for(int i=0;i<4;i++)st_async_v4(dst+(i*8+g)*16,make_float4(o[i][0],o[i][1],o[i][2],o[i][3]),mbr);
if(g==0)st_async_v4(mapa(sb+TG_SML+rank*16,own),make_float4(M0,l0,M1,l1),mbr);
}
ATS_ST(tid==0,12);

mbar_wait0_cl(sb+TG_MB);
ATS_ST(tid==0,13);
{
const float4*sl4=reinterpret_cast<const float4*>(smem+TG_SL);
const float4*ml4=reinterpret_cast<const float4*>(smem+TG_SML);
float N0=-1e30f,N1=-1e30f;
#pragma unroll
for(int s=0;s<16;s++){const float4 m=ml4[s];N0=fmaxf(N0,m.x);N1=fmaxf(N1,m.z);}
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float Lp0=0.f,Lp1=0.f;
#pragma unroll
for(int j=0;j<2;j++){
const int s=2*warp+j;
const float4 m=ml4[s];
const float f0=ex2(m.x-N0),f1=ex2(m.z-N1);
const float4 v=sl4[s*32+lane];
acc.x+=v.x*f0;acc.y+=v.y*f1;acc.z+=v.z*f0;acc.w+=v.w*f1;
Lp0+=m.y*f0;Lp1+=m.w*f1;
}
float4*red=reinterpret_cast<float4*>(smem+TG_RED);
if(warp>0){
red[warp*32+lane]=acc;
if(lane==0)reinterpret_cast<float2*>(smem+TG_LRED)[warp]=make_float2(Lp0,Lp1);
}
__syncthreads();
if(warp!=0)return;
ATS_ST(tid==0,14);
float L0=Lp0,L1=Lp1;
#pragma unroll
for(int w=1;w<8;w++){
const float2 l=reinterpret_cast<const float2*>(smem+TG_LRED)[w];L0+=l.x;L1+=l.y;
const float4 v=red[w*32+lane];acc.x+=v.x;acc.y+=v.y;acc.z+=v.z;acc.w+=v.w;
}
const float i0=vsc*__frcp_rn(L0),i1=vsc*__frcp_rn(L1);
acc.x*=i0;acc.z*=i0;acc.y*=i1;acc.w*=i1;
float s0=acc.x*acc.x+acc.z*acc.z,s1=acc.y*acc.y+acc.w*acc.w;
#pragma unroll
for(int s=1;s<32;s<<=1){s0+=__shfl_xor_sync(~0u,s0,s);s1+=__shfl_xor_sync(~0u,s1,s);}
const float r0=rsqrtf(s0*(1.f/64.f)+ATS_EPS),r1=rsqrtf(s1*(1.f/64.f)+ATS_EPS);
const int ot=j0+(rank>>2),oh=h*8+2*(rank&3),d=16*(lane>>3)+(lane&7);
__nv_bfloat16*ob=p.out+(long long)ot*p.Hq*64+oh*64+d;
ob[0]=__float2bfloat16(acc.x*r0*gs[0]);ob[8]=__float2bfloat16(acc.z*r0*gs[1]);
ob[64]=__float2bfloat16(acc.y*r1*gs[2]);ob[72]=__float2bfloat16(acc.w*r1*gs[3]);
ATS_ST(tid==0,9);
}
}

template<int E>
static void tg_launch(const AtsP&p,cudaStream_t stream){
auto kern=ats_kernel_tg<E>;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,TG_SMEM);
cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(16,p.Hkv,2);
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=TG_SMEM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=16;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
cudaLaunchKernelEx(&cfg,kern,p);
}

template<int HS,int C,int E,int NQW,int NGW,int LQ>
static void ats_launch(const AtsP&p,int B,cudaStream_t stream){
using Cf=AtsCfg<HS,C,NQW,NGW,LQ>;
auto kern=ats_kernel<HS,C,E,NQW,NGW,LQ>;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);
if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv/HS,B*LQ);
cfg.blockDim=dim3(Cf::NT);
cfg.dynamicSmemBytes=Cf::SMEM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
cudaLaunchKernelEx(&cfg,kern,p);
}


#define ATS_CFGS(X) X(71, 1, 16, 4, 4, 1) X(72, 1, 16, 2, 6, 1) X(76, 1, 16, 4, 4, 8) X(77, 1, 8, 4, 4, 8) X(78, 1, 16, 2, 6, 8)

void ats_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor dbg,int64_t B,int64_t L,int64_t Hq,
int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,
int64_t cid,int64_t early){
TORCH_CHECK(L==1||L==8, "ats: q_len 1 or 8");
AtsP p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());
p.Hq=(int)Hq;p.Hkv=(int)Hkv;p.window=(int)window;p.max_pages=(int)page_table.size(1);
p.rs=(int)qkv.size(-1);p.rope=(int)rope;
int sh=0;while((1<<sh)<page_size)sh++;
TORCH_CHECK((1<<sh)==page_size, "ats: page size must be a power of 2");
p.ps_shift=sh;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();
if(cid==90){
TORCH_CHECK(B==1&&L==8&&Hq==8*Hkv, "tg: B 1, q_len 8");
if(early)tg_launch<1>(p,stream);else tg_launch<0>(p,stream);
return;
}
#define ATS_CASE(id, HS, C, NQW, NGW, LQ) \
if (cid == id) { TORCH_CHECK(Hkv % HS == 0 && L == LQ, "ats: config / shape"); \
if (early) ats_launch<HS, C, 1, NQW, NGW, LQ>(p, (int)B, stream); \
else ats_launch<HS, C, 0, NQW, NGW, LQ>(p, (int)B, stream); return; }
ATS_CFGS(ATS_CASE)
TORCH_CHECK(false, "ats: unknown config");
}
"""
ATS_CFGS = {71: (1, 16, 1), 72: (1, 16, 1), 76: (1, 16, 8), 77: (1, 8, 8), 78: (1, 16, 8), 90: (1, 16, 8)}
ATS_CFG = 71
ATS_CFG8 = 90
_ATS_EXT = None
_ATS_LOCK = threading.Lock()
def _ats_ext():
 global _ATS_EXT
 with _ATS_LOCK:
  if _ATS_EXT is None:
   major, minor = torch.cuda.get_device_capability()
   arch = f"{major}.{minor}" + ("a" if major == 9 else "")
   saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
   os.environ["TORCH_CUDA_ARCH_LIST"] = arch
   try:
    flags = ["-O3", "-lineinfo"] + os.environ.get("ATS_FLAGS", "").split()
    tag = hashlib.sha1((ATS_CPP + ATS_CUDA + " ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("ATS_PTXAS_V"):
     flags.append("-Xptxas=-v")
    _ATS_EXT = load_inline(name=f"rx6tg_{major}{minor}_{tag}", cpp_sources=ATS_CPP, cuda_sources=ATS_CUDA,
 functions=["ats_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("ATS_VERBOSE")))
   finally:
    if saved is None:
     os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
     os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _ATS_EXT
_ATS_INV = {}
_ATS_DBG = {}
ATS_DBG = _ATS_DBG
def _ats_inv_freq(theta, dev):
 key = (float(theta), str(dev))
 if key not in _ATS_INV:
  if theta:
   _ATS_INV[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
  else:
   _ATS_INV[key] = torch.zeros(32, device=dev)
 return _ATS_INV[key]
def _ats_cid(L=1, B=1):
 if L == 1:
  return ATS_CFG
 return 76 if (ATS_CFG8 == 90 and B != 1) else ATS_CFG8
if os.environ.get("ATS_CFG"):
 ATS_CFG = int(os.environ["ATS_CFG"])
if os.environ.get("ATS_CFG8"):
 ATS_CFG8 = int(os.environ["ATS_CFG8"])
def _ats_early():
 env = os.environ.get("ADSW_EARLY_FORCE", "")
 if env:
  return int(env)
 e = ADSW_EARLY
 return int(70 in e) if isinstance(e, (set, frozenset, list, tuple, dict)) else int(bool(e))
def ats_supported(cfg):
 ps = cfg["page_size"]
 L = cfg["q_len"]
 return bool(cfg["window"] and 0 < cfg["window"] <= 2048 and L in (1, 8) and cfg["batch"] <= 2
 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
 and cfg["num_kv_heads"] % ATS_CFGS[_ats_cid(L)][0] == 0 and ps > 0 and (ps & (ps - 1)) == 0)
def ats_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 dev = qkv.device
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 dbg = _ATS_DBG.get(str(dev))
 if dbg is None:
  dbg = _ATS_DBG[str(dev)] = torch.zeros(2 * 65536, dtype=torch.int64, device=dev)
 theta = cfg["rope_theta"]
 _ats_ext().ats_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, _ats_inv_freq(theta, dev), out, dbg, B, L, hq, hkv, cfg["page_size"], cfg["window"],
 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), _ats_cid(L, B), _ats_early())
 return out
ADSW_CPP = r"""
#include <torch/extension.h>
void adsw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,
int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t cid,
int64_t early,torch::Tensor ws,torch::Tensor wcnt,int64_t nogate);
int64_t adsw_max_clusters(int64_t Hkv,int64_t B,int64_t cid);
torch::Tensor adsw_trace();
"""
ADSW_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda_fp8.h>

#define SW_NT 256
#ifndef SW_NPW
#define SW_NPW 2
#endif
#ifndef SW_NCW
#define SW_NCW 3
#endif
#ifndef SW_NCV
#define SW_NCV 2
#endif
#ifndef SW_NVB
#define SW_NVB 2
#endif
#define SW_WTHREADS (128 * SW_NCW + 32 * SW_NPW + 32 * SW_NCV)
#define SW_EPS 1e-5f
#ifndef SW_MBUMP
#define SW_MBUMP 4.f
#endif
#ifndef SW_TAU
#define SW_TAU 8.f
#endif

#if defined(SW_TRACE) || defined(SW_WDBG) || defined(SW_TRACE2)
__device__ unsigned long long sw_trace_buf[4096*10];
#endif
#ifdef SW_TRACE2
#define SW_T2(k) do { if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && (tid == 0 || tid == 128) && ti < 24) { \
unsigned long long _c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_c)); sw_trace_buf[((tid >> 7) * 24 + ti) * 8 + (k)] = _c; } } while (0)
#else
#define SW_T2(k) do {} while (0)
#endif
#ifdef SW_TRACE
#define SW_STAMP(k, dep) do { if (threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) : "r"((int)(dep))); \
sw_trace_buf[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x) + blockIdx.x) * 10 + (k)] = _t; } } while (0)
#else
#define SW_STAMP(k, dep) do {} while (0)
#endif
#ifdef SWD_TRACE

__device__ unsigned long long swd_buf[4096*32];
__device__ int swd_sink;
#define SWD_CTA ((((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x) + blockIdx.x) * 32)
#define SWD_ST(who, k, dep) do { if (threadIdx.x == (who)) { if ((int)(dep) == 0x7ffffff1) swd_sink = 1; unsigned long long _c; \
asm volatile("mov.u64 %0, %%clock64;" : "=l"(_c) :: "memory"); swd_buf[SWD_CTA + ((who) ? 16 : 0) + (k)] = _c; } } while (0)
#define SWD_GT(k) do { if (threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); \
swd_buf[SWD_CTA + (k)] = _t; } } while (0)
#define SWD_SM() do { if (threadIdx.x == 0) { uint32_t _s; asm volatile("mov.u32 %0, %%smid;" : "=r"(_s)); swd_buf[SWD_CTA + 30] = _s; } } while (0)
#else
#define SWD_ST(who, k, dep) do {} while (0)
#define SWD_GT(k) do {} while (0)
#define SWD_SM() do {} while (0)
#endif

struct SwP{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*ws;
unsigned int*wcnt;
__nv_bfloat16*out;
int Hq,Hkv,ps_shift,window,max_pages,rs,rope;
int early;

float scale2;
};

__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void cp_async16(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src): "memory");
}
__device__ __forceinline__ void sts128z(uint32_t a){
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" :: "r"(a), "r"(0): "memory");
}
__device__ __forceinline__ uint4 lds128(const void*p){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(smem_u32(p)));return v;
}
__device__ __forceinline__ uint2 lds64(const void*p){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "r"(smem_u32(p)));return v;
}
__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}

__device__ __forceinline__ void cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
__device__ __forceinline__ void mma_f16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y): "r"(x));return y;
}
__device__ __forceinline__ void mbar_init(uint32_t a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n): "memory");}
__device__ __forceinline__ void cp_mbar_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a): "memory");}

__device__ __forceinline__ void mbar_wait0(uint32_t a){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a): "memory");
}while(!ok);
}
__device__ __forceinline__ void mbar_wait_par(uint32_t a,uint32_t par){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a), "r"(par): "memory");
}while(!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t a){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a): "memory");}
__device__ __forceinline__ void cp_async16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(src): "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t a,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes): "memory");
}
__device__ __forceinline__ void mbar_wait0_cl(uint32_t a){
asm volatile("{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n @!P1 bra LAB_WAIT;\n}\n" :: "r"(a): "memory");
}
__device__ __forceinline__ void st_async_v4(uint32_t a,float4 v,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
:: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mb): "memory");
}
__device__ __forceinline__ void st_async_v2(uint32_t a,float x,float y,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n" :: "r"(a), "f"(x), "f"(y), "r"(mb): "memory");
}

__device__ __forceinline__ uint2 ld_coh_u2(const void*ptr){
uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "l"(ptr): "memory");return v;
}
__device__ __forceinline__ void cl_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");}
__device__ __forceinline__ void cl_arrive(){asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");}
__device__ __forceinline__ void cl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");}
__device__ __forceinline__ uint32_t mapa(uint32_t a,int rank){
uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r): "r"(a), "r"(rank));return r;
}
__device__ __forceinline__ void st_cl_v4(uint32_t a,float4 v){
asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w): "memory");
}
__device__ __forceinline__ void st_cl_v2(uint32_t a,float x,float y){
asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};\n" :: "r"(a), "f"(x), "f"(y): "memory");
}


__device__ __forceinline__ void fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
__device__ __forceinline__ void named_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n): "memory");}
__device__ __forceinline__ void sts128(uint32_t a,uint4 v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w): "memory");
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x){uint32_t y;asm("ex2.approx.f16x2 %0, %1;" : "=r"(y): "r"(x));return y;}
__device__ __forceinline__ uint32_t hadd2(uint32_t a,uint32_t b){uint32_t r;asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
__device__ __forceinline__ float h2sum(uint32_t a){__half2 h=*reinterpret_cast<__half2*>(&a);return __low2float(h)+__high2float(h);}
__device__ __forceinline__ uint32_t lds32(uint32_t a){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v): "r"(a));return v;}
__device__ __forceinline__ void wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
__device__ __forceinline__ void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>__device__ __forceinline__ void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N): "memory");}
template<int N>__device__ __forceinline__ void wg_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i]):: "memory");
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr,uint32_t lbo16,uint32_t sbo16,uint32_t swz){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|((uint64_t)sbo16<<32)|((uint64_t)swz<<62);
}
@@WGMMA@@


template<int HS,int W=0>__device__ __forceinline__ uint32_t koff(int key,int c){
if(W)return key*64+((c^((key>>1)&3))<<4);
if(HS==2)return key*128+((c^((key&1)<<2))<<4);
return key*64+(c<<4);
}
template<int HS,int W=0>__device__ __forceinline__ uint32_t voff(int key,int c){
if(W)return key*64+((c^((key>>1)&3))<<4);
if(HS==2)return key*128+((c^(((key>>1)&3)<<1))<<4);
return(key>>1)*128+(((((key&1)<<2)|c)^(((key>>1)&1)<<2))<<4);
}



template<int L,int HS>__device__ __forceinline__ void vec_of(int v,int tq,int Hq,int Hkv,int hg,int&tok,int&col){
if(v<L*HS*8){
tok=(L==1)?tq:v/(HS*8);
col=hg*HS*8+v%(HS*8);
}else{
const int u=v-L*HS*8,ti=u/(2*HS),r=u%(2*HS);
tok=(L==1&&ti>tq)?-1:ti;
col=r<HS?Hq+hg*HS+r:Hq+Hkv+hg*HS+(r-HS);
}
}




template<int L,int HS,int C,int D,int LQ=L,int W=0,int G=0,int E=0>struct SwCfg{
static_assert(!G||(!W&&L==1&&(C&(C-1))==0), "G (cluster-free merge): decode paths, C a power of 2");
static_assert(!W||(L==8&&HS==1&&W<=2), "wgmma path: q_len 8, one kv head per CTA, 64 W-key tiles");
static constexpr int MH=(L==1)?1:2;
static constexpr int KS=W?SW_NCW:8/(HS*MH);
static constexpr int KB=(!W&&L==8&&KS==2)?2:1;
static constexpr int TK=W?64*W:16*KS*KB;
static constexpr int RB=HS*64;
static constexpr int TB=TK*RB*2;
static constexpr int KVO=TK*RB;
static constexpr int ROWS=HS*8*L;
static constexpr int NRO=G?ROWS:(ROWS+C-1)/C;
static constexpr int NMAX=2048+L-1;
static constexpr int CHUNK=(((NMAX+C-1)/C)+15)/16*16;
static constexpr int NTM=(CHUNK+TK-1)/TK;
static constexpr int DD=D<NTM?D:NTM;
static constexpr bool PSEP=(L==1)&&(NTM*TB<=32768);

static constexpr int KVB=NTM*TB;
static constexpr int PARTB=KS*ROWS*64*4+KS*ROWS*8;
static constexpr int R0=((PSEP?KVB+PARTB:(KVB>PARTB?KVB:PARTB))+1023)/1024*1024;
static constexpr int VBB=W?SW_NCW*SW_NVB*TK*128:0;
static constexpr int Q8B=L*HS*8*64;
static constexpr int OBB=G?0:NRO*C*64*4;
static constexpr int OMB=G?0:NRO*C*8;
static constexpr int RSB=W?NTM*TK*4:(NTM-DD)*SW_NT*4;
static constexpr int NVM=W?2*SW_NCW*SW_NVB:0;
static constexpr int ROPEB=W?LQ*32*8:0;
static constexpr int SMEM=(W?1024:0)+R0+VBB+Q8B+ROPEB+OBB+OMB+RSB+NTM*8+8+NVM*8;
static constexpr int NV=L*HS*8+LQ*HS*2;
static constexpr int NPASS=(NV+15)/16;
static constexpr int NPE=(W||!E)?NPASS:(NV+7)/8;
static constexpr int NTH=W?SW_WTHREADS:SW_NT;
static constexpr int NOWN=(NRO*16+NTH-1)/NTH;
};

template<int L,int HS,int C,int MINB,int D,int LQ,int W,int G,int E,int NG>
__global__ void __launch_bounds__(W?SW_WTHREADS:SW_NT,MINB)adsw_kernel(SwP p){
using Cf=SwCfg<L,HS,C,D,LQ,W,G,E>;
constexpr int KS=Cf::KS,KB=Cf::KB,TK=Cf::TK,RB=Cf::RB,TB=Cf::TB,ROWS=Cf::ROWS,NRO=Cf::NRO;
constexpr int NTM=Cf::NTM,DD=Cf::DD,NV=Cf::NV,NPASS=Cf::NPASS,NOWN=Cf::NOWN,NPE=Cf::NPE,NTH=Cf::NTH;
extern __shared__ __align__(128)uint8_t smem_raw[];

uint8_t*smem=W?smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u):smem_raw;
uint8_t*kv=smem;
uint8_t*vbuf=smem+Cf::R0;
float*part=reinterpret_cast<float*>(Cf::PSEP?smem+Cf::KVB:smem);
float*pml=part+KS*ROWS*64;
uint8_t*q8=smem+Cf::R0+Cf::VBB;
float2*rtab=reinterpret_cast<float2*>(q8+Cf::Q8B);
float*obuf=reinterpret_cast<float*>(q8+Cf::Q8B+Cf::ROPEB);
float*oml=obuf+Cf::OBB/4;
int*rowsm=reinterpret_cast<int*>(oml+Cf::OMB/4);
const uint32_t mbar_u=smem_u32(rowsm+Cf::RSB/4);
const uint32_t ombar_u=mbar_u+NTM*8;
const uint32_t vfull_u=ombar_u+8,vfree_u=vfull_u+SW_NCW*SW_NVB*8;
const uint32_t kv_u=smem_u32(kv);

const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const bool prod=W&&tid>=128*SW_NCW;
const bool gath=prod&&tid<128*SW_NCW+32*SW_NPW,conv=prod&&!gath;
const bool lead=tid<SW_NT;
const int rank=blockIdx.x,hg=blockIdx.y;
const int b=(L==LQ)?blockIdx.z:blockIdx.z/LQ;
const int tq=(L==LQ)?0:blockIdx.z-b*LQ;
const int trow=b*LQ;

const int nr=G?ROWS:(rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0);


SW_STAMP(0,0);
#ifdef SW_TRACE
if(threadIdx.x==0){uint32_t sm;asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
sw_trace_buf[(((blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x)+blockIdx.x)*10+9]=sm;}
#endif
const int seq=__ldg(p.seq_lens+b);


constexpr bool early=E&&(W||DD==NTM);
const bool qgrp=W||!early||tid<SW_NT/2;
const int vsh=(!W&&early)?3:4;
const int npass=(!W&&early)?NPE:NPASS;
const int d0=(tid&15)*4;
uint2 raw[NPE];
long long crow[NPE];
uint2 graw[NOWN];


auto load_gate=[&](){
if constexpr(NG)return;
#pragma unroll
for(int j=0;j<NOWN;j++){
const int it=j*NTH+tid,ro=it>>4,r=G?ro:ro*C+rank;
graw[j]=make_uint2(0,0);
if(ro<NRO&&r<ROWS){
const int h=r/(8*L),tok=(L==1?tq:(r>>3)%L),qh=r&7;
graw[j]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+(p.Hq+2*p.Hkv)*64+(hg*HS*8+h*8+qh)*64+(it&15)*4);
}
}
};
auto load_qkv=[&](){
#pragma unroll
for(int i=0;i<NPE;i++){
const int v=(i<<vsh)+(tid>>4);
raw[i]=make_uint2(0,0);crow[i]=0;
if(i<npass&&v<NV&&lead&&qgrp){
int tok,col;
vec_of<L,HS>(v,tq,p.Hq,p.Hkv,hg,tok,col);
if(tok>=0){
raw[i]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+d0);
if(col>=p.Hq)crow[i]=__ldg(p.cache_loc+trow+tok);
}
}
}
if(!(early&&gath))load_gate();
};
if(!early){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
load_qkv();
}
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);

if(tid==0){
for(int i=0;i<NTM;i++)mbar_init(mbar_u+i*8,W?32:(early?SW_NT/2:SW_NT));
if(W){
for(int i=0;i<SW_NCW*SW_NVB;i++){mbar_init(vfull_u+i*8,32);mbar_init(vfree_u+i*8,4);}
}
}
__syncthreads();
if constexpr(W){
if(early&&!gath){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
load_qkv();
}
}


const int tot=seq+(L==LQ?L:tq+1);
const int n=min(tot,p.window+L-1);
const int st=tot-n;
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const int sg0=st+c0;
const int ntiles=(cnt+TK-1)/TK;
SW_STAMP(1,ntiles);
constexpr int TPK=SW_NT/TK,NP=HS*4/TPK;
const int ltok=tid/TPK,lq=tid%TPK;
int rows[NTM],rows2[NTM];
const int ltok2=(tid-SW_NT/2)/TPK;
if constexpr(!W){
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int psm=(1<<p.ps_shift)-1;
const bool two=early&&!qgrp;
#pragma unroll
for(int ti=0;ti<NTM;ti++){
const int j=ti*TK+ltok,pos=sg0+j;
rows[ti]=-1;
if(j<cnt&&pos<seq&&(!early||!qgrp))rows[ti]=p.ps_shift==0?__ldg(ptab+pos):((__ldg(ptab+(pos>>p.ps_shift))<<p.ps_shift)|(pos&psm));
const int j2=ti*TK+ltok2,pos2=sg0+j2;
rows2[ti]=-1;
if(two&&j2<cnt&&pos2<seq)rows2[ti]=p.ps_shift==0?__ldg(ptab+pos2):((__ldg(ptab+(pos2>>p.ps_shift))<<p.ps_shift)|(pos2&psm));
}
}

const long long Hkv64=p.Hkv*64;
auto issue_slot=[&](int ti,int row,int ltok){
const int j=ti*TK+ltok;
const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int pc=0;pc<NP;pc++){
const int c=pc*TPK+lq;
const uint32_t dk=tb+koff<HS,W>(ltok,c),dv=tb+Cf::KVO+voff<HS,W>(ltok,c);
#ifdef SW_NOGATHER
if(row>=0||j>=cnt){cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);}
#else
if(row>=0){
const long long off=(long long)row*Hkv64+hg*RB+c*16;
cp_async16(dk,p.kc+off);
cp_async16(dv,p.vc+off);
}else if(j>=cnt){
cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);
}
#endif
}
};
auto issue=[&](int ti,int row){issue_slot(ti,row,ltok);cp_mbar_arrive(mbar_u+ti*8);};
if(early){
if constexpr(!W){
if(!qgrp){
#pragma unroll
for(int ti=0;ti<DD;ti++)
if(ti<ntiles){issue_slot(ti,rows2[ti],ltok2);issue_slot(ti,rows[ti],ltok);cp_mbar_arrive(mbar_u+ti*8);}
}
}
if constexpr(!W){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
load_qkv();
}
}



constexpr int NQ=(!W&&early)?SW_NT/2:SW_NT;
float if1=0.f,if2=0.f;
if(!W&&p.rope){if1=__ldg(p.inv_freq+(d0>>1));if2=__ldg(p.inv_freq+(d0>>1)+1);}
if(W&&p.rope&&lead&&qgrp){
for(int e=tid;e<LQ*32;e+=NQ){
float sn,cs;
sincosf(__fmul_rn((float)(seq+(e>>5)),__ldg(p.inv_freq+(e&31))),&sn,&cs);
rtab[e]=make_float2(sn,cs);
}
named_bar(8,NQ);
}
if(lead){
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc;
#pragma unroll
for(int i=0;i<NPE;i++){
const int v=(i<<vsh)+(tid>>4);
if(i<npass&&v<NV&&qgrp){
int tok,col;
vec_of<L,HS>(v,tq,p.Hq,p.Hkv,hg,tok,col);
const bool isq=col<p.Hq,isv=col>=p.Hq+p.Hkv;
const int r=isq?col-hg*HS*8:(isv?col-p.Hq-p.Hkv-hg*HS:col-p.Hq-hg*HS);
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
float sc=isv?vsc_inv:rsqrtf(ss*(1.f/64.f)+SW_EPS);
x0*=sc;x1*=sc;x2*=sc;x3*=sc;
if(!isv&&p.rope){
float s0,c0_,s1,c1_;
if constexpr(W){
const float2 a0=rtab[tok*32+(d0>>1)],a1=rtab[tok*32+(d0>>1)+1];
s0=a0.x;c0_=a0.y;s1=a1.x;c1_=a1.y;
}else{
const float pos=(float)(seq+tok);
sincosf(__fmul_rn(pos,if1),&s0,&c0_);
sincosf(__fmul_rn(pos,if2),&s1,&c1_);
}
const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;
const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isq&&!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(isq){
*reinterpret_cast<uint32_t*>(q8+((L==1?0:tok)*HS*8+r)*64+d0)=packed;
}else if(tok>=0){
const int j=seq+tok-sg0;
if(j>=0&&j<cnt){
const int hl=r;
if(L==LQ||tok==tq)
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[i]*(p.Hkv*64)+(hg*HS+hl)*64+d0)=packed;
const int ti=j/TK,jj=j-ti*TK,c=hl*4+(d0>>4);
const uint32_t a=ti*TB+(isv?Cf::KVO+voff<HS,W>(jj,c):koff<HS,W>(jj,c))+(d0&15);
*reinterpret_cast<uint32_t*>(kv+a)=packed;
}
}
}
}
}


if constexpr(!W){
#pragma unroll
for(int ti=DD;ti<NTM;ti++)rowsm[(ti-DD)*SW_NT+tid]=rows[ti];
if(!early){
#pragma unroll
for(int ti=0;ti<DD;ti++)
if(ti<ntiles)issue(ti,rows[ti]);
}
}else if(gath){



const int pt=tid-128*SW_NCW,pw=pt>>5,kq4=lane>>2,pc=lane&3;
{
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int psm=(1<<p.ps_shift)-1,sm1=max(seq-1,0);
constexpr int NPT=NTM*TK/(32*SW_NPW);
static_assert(NTM*TK%(32*SW_NPW)==0, "page-table staging");
int pv[NPT];
#pragma unroll
for(int k=0;k<NPT;k++)pv[k]=__ldg(ptab+(min(sg0+pt+k*32*SW_NPW,sm1)>>p.ps_shift));
#pragma unroll
for(int k=0;k<NPT;k++){
const int j=pt+k*32*SW_NPW,pos=sg0+j;
rowsm[j]=(j<cnt&&pos<seq)?((pv[k]<<p.ps_shift)|(pos&psm)):-1;
}
named_bar(6,32*SW_NPW);
}
constexpr int PI=TK/8;
for(int ti=pw;ti<ntiles;ti+=SW_NPW){
const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int i=0;i<PI;i++){
const int jj=i*8+kq4,j=ti*TK+jj;
const int row=rowsm[j];
const uint32_t dk=tb+koff<HS,W>(jj,pc),dv=tb+Cf::KVO+voff<HS,W>(jj,pc);
if(row>=0){
const long long off=(long long)row*Hkv64+hg*RB+pc*16;
cp_async16(dk,p.kc+off);
cp_async16(dv,p.vc+off);
}else if(j>=cnt){
cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);
}
}
cp_mbar_arrive(mbar_u+ti*8);
}
if(early){
asm volatile("griddepcontrol.wait;" ::: "memory");
load_gate();
}
}
if(!G&&tid==0){
mbar_init(ombar_u,1);
if(nr>0)mbar_arrive_tx(ombar_u,nr*C*(64*4+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
SW_STAMP(2,rows[0]);
if constexpr(W){
if(!gath){fence_async();named_bar(7,128*SW_NCW+32*SW_NCV);}
}else{
__syncthreads();
}
if constexpr(!G)cl_arrive_relaxed();
SW_STAMP(3,0);

const float sc=p.scale2*ksc;

if constexpr(L==1){

const int h=warp%HS,kq=warp/HS;
uint32_t qf[8];
{
const uint4 r=lds128(q8+(h*8+g)*64+16*t);
cvt2(r.x,qf[0],qf[1]);cvt2(r.y,qf[2],qf[3]);cvt2(r.z,qf[4],qf[5]);cvt2(r.w,qf[6],qf[7]);
}
float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
float nm0=1e30f*sc,nm1=1e30f*sc;
const float thr_add=SW_TAU/sc;
const int k0=kq*16,tA=k0+2*t;
const uint32_t ka_o=koff<HS,W>(k0+g,h*4+t),kb_o=koff<HS,W>(k0+8+g,h*4+t);
const int vcp=h*4+(g>>1),vh=(g&1)<<3;
const uint32_t vA_o=Cf::KVO+voff<HS,W>(tA,vcp)+vh,vB_o=Cf::KVO+voff<HS,W>(tA+1,vcp)+vh;
const uint32_t vC_o=Cf::KVO+voff<HS,W>(tA+8,vcp)+vh,vD_o=Cf::KVO+voff<HS,W>(tA+9,vcp)+vh;
for(int ti=0;ti<ntiles;ti++){
const int kbase=ti*TK+k0;
if(kbase>=cnt)break;
mbar_wait0(mbar_u+ti*8);
if(ti==0)SW_STAMP(4,0);
const uint8_t*T=kv+ti*TB;
float s[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=lds128(T+ka_o),kb=lds128(T+kb_o);
uint32_t a[4];
cvt2(ka.x,a[0],a[2]);cvt2(kb.x,a[1],a[3]);mma_f16(s,a,qf[0],qf[1]);
cvt2(ka.y,a[0],a[2]);cvt2(kb.y,a[1],a[3]);mma_f16(s,a,qf[2],qf[3]);
cvt2(ka.z,a[0],a[2]);cvt2(kb.z,a[1],a[3]);mma_f16(s,a,qf[4],qf[5]);
cvt2(ka.w,a[0],a[2]);cvt2(kb.w,a[1],a[3]);mma_f16(s,a,qf[6],qf[7]);
}
if(kbase+16>cnt){
if(kbase+g>=cnt){s[0]=-INFINITY;s[1]=-INFINITY;}
if(kbase+8+g>=cnt){s[2]=-INFINITY;s[3]=-INFINITY;}
}
if(__any_sync(~0u,fmaxf(s[0],s[2])>m0+thr_add||fmaxf(s[1],s[3])>m1+thr_add)){
float x0=fmaxf(s[0],s[2]),x1=fmaxf(s[1],s[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float f0=ex2((m0-n0)*sc),f1=ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
l0*=f0;l1*=f1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=f0;o[i][2]*=f0;o[i][1]*=f1;o[i][3]*=f1;}
}
const float p0=ex2(fmaf(s[0],sc,nm0)),p1=ex2(fmaf(s[1],sc,nm1));
const float p2=ex2(fmaf(s[2],sc,nm0)),p3=ex2(fmaf(s[3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));
{
const uint2 vA=lds64(T+vA_o),vB=lds64(T+vB_o),vC=lds64(T+vC_o),vD=lds64(T+vD_o);
uint32_t a[4][4];
cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);
}
if(ti+DD<ntiles)issue(ti+DD,rowsm[ti*SW_NT+tid]);
}
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
l0+=__shfl_xor_sync(~0u,l0,sh);
l1+=__shfl_xor_sync(~0u,l1,sh);
}




if constexpr(!Cf::PSEP)__syncthreads();
#pragma unroll
for(int e=0;e<2;e++){
const int row=h*8+2*t+e;
float4*rp=reinterpret_cast<float4*>(part+(kq*ROWS+row)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
if(g==0)*reinterpret_cast<float2*>(pml+(kq*ROWS+row)*2)=make_float2((e?m1:m0)*sc,e?l1:l0);
}
}else if constexpr(W){
if(!prod){



constexpr int NB=8*W,KK=4*W,NS=32*W;
const int w=warp>>2,wl=warp&3,tw=tid&127;
const uint32_t qa_u=smem_u32(q8+((2*wl)*8+g)*64+4*t);
float o[32];
#pragma unroll
for(int i=0;i<32;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
const int tA=2*wl,tB=tA+1;
const int last=sg0+cnt-1;
const int lo0=seq+tA-p.window+1,lo1=seq+tB-p.window+1;
const int hi0=min(seq+tA,last),hi1=min(seq+tB,last);
const int lo_max=seq+L-p.window,hi_min=min(seq,last);
const uint32_t vring=smem_u32(vbuf);
for(int ti=w;ti<ntiles;ti+=SW_NCW){
const int kq=ti/SW_NCW,slot=w*SW_NVB+kq%SW_NVB;
SW_T2(0);
mbar_wait0(mbar_u+ti*8);


mbar_wait_par(vfull_u+slot*8,(kq/SW_NVB)&1);
SW_T2(1);
if(ti==0)SW_STAMP(4,0);
__syncwarp();
fence_async();
const uint32_t kt=kv_u+ti*TB;


uint32_t qa[2][4];
#pragma unroll
for(int ks=0;ks<2;ks++){
qa[ks][0]=lds32(qa_u+32*ks);
qa[ks][1]=lds32(qa_u+512+32*ks);
qa[ks][2]=lds32(qa_u+32*ks+16);
qa[ks][3]=lds32(qa_u+512+32*ks+16);
}
float s[NS];
wg_pin(o);
wg_fence();
if constexpr(W==1){
wg_qk64(s,qa[0],wg_desc(kt,1,32,2),0);
wg_qk64(s,qa[1],wg_desc(kt+32,1,32,2),1);
}else{
wg_qk128(s,qa[0],wg_desc(kt,1,32,2),0);
wg_qk128(s,qa[1],wg_desc(kt+32,1,32,2),1);
}
wg_commit();
SW_T2(2);
SW_T2(3);
wg_wait<0>();
wg_pin(s);
SW_T2(4);
const int tb0=sg0+ti*TK;
if(tb0<lo_max||tb0+TK-1>hi_min){
#pragma unroll
for(int j=0;j<NB;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tb0+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}



uint32_t pa[KK][4];
uint32_t hs0=0u,hs1=0u,ov=0u;
{
const float nm0=-m0,nm1=-m1;
#pragma unroll
for(int kk=0;kk<KK;kk++){
const int j0=2*kk,j1=2*kk+1;
pa[kk][0]=ex2_h2(pack_h2(fmaf(s[4*j0],sc,nm0),fmaf(s[4*j0+1],sc,nm0)));
pa[kk][1]=ex2_h2(pack_h2(fmaf(s[4*j0+2],sc,nm1),fmaf(s[4*j0+3],sc,nm1)));
pa[kk][2]=ex2_h2(pack_h2(fmaf(s[4*j1],sc,nm0),fmaf(s[4*j1+1],sc,nm0)));
pa[kk][3]=ex2_h2(pack_h2(fmaf(s[4*j1+2],sc,nm1),fmaf(s[4*j1+3],sc,nm1)));
ov|=(pa[kk][0]+0x24002400u)|(pa[kk][1]+0x24002400u)|(pa[kk][2]+0x24002400u)|(pa[kk][3]+0x24002400u);
hs0=hadd2(hs0,hadd2(pa[kk][0],pa[kk][2]));
hs1=hadd2(hs1,hadd2(pa[kk][1],pa[kk][3]));
}
}
if(__any_sync(~0u,(ov&0x80008000u)!=0u)){
float mx0=-INFINITY,mx1=-INFINITY;
#pragma unroll
for(int j=0;j<NB;j++){
mx0=fmaxf(mx0,fmaxf(s[4*j],s[4*j+1]));
mx1=fmaxf(mx1,fmaxf(s[4*j+2],s[4*j+3]));
}
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float n0=fmaxf(m0,mx0*sc+SW_MBUMP),n1=fmaxf(m1,mx1*sc+SW_MBUMP);
const float c0=ex2(m0-n0),c1=ex2(m1-n1);
m0=n0;m1=n1;l0*=c0;l1*=c1;
#pragma unroll
for(int j=0;j<8;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
hs0=0u;hs1=0u;
const float nm0=-m0,nm1=-m1;
#pragma unroll
for(int kk=0;kk<KK;kk++){
const int j0=2*kk,j1=2*kk+1;
pa[kk][0]=ex2_h2(pack_h2(fmaf(s[4*j0],sc,nm0),fmaf(s[4*j0+1],sc,nm0)));
pa[kk][1]=ex2_h2(pack_h2(fmaf(s[4*j0+2],sc,nm1),fmaf(s[4*j0+3],sc,nm1)));
pa[kk][2]=ex2_h2(pack_h2(fmaf(s[4*j1],sc,nm0),fmaf(s[4*j1+1],sc,nm0)));
pa[kk][3]=ex2_h2(pack_h2(fmaf(s[4*j1+2],sc,nm1),fmaf(s[4*j1+3],sc,nm1)));
hs0=hadd2(hs0,hadd2(pa[kk][0],pa[kk][2]));
hs1=hadd2(hs1,hadd2(pa[kk][1],pa[kk][3]));
}
}
l0+=h2sum(hs0);l1+=h2sum(hs1);
SW_T2(5);
wg_pin(o);
wg_fence();
const uint32_t vb=vring+slot*(TK*128);
#pragma unroll
for(int kk=0;kk<KK;kk++)wg_pv(o,pa[kk],wg_desc(vb+kk*2048,64,64,1));
wg_commit();
wg_wait<0>();
wg_pin(o);
__syncwarp();
if(lane==0)mbar_arrive(vfree_u+slot*8);
SW_T2(6);
}
l0+=__shfl_xor_sync(~0u,l0,1);l0+=__shfl_xor_sync(~0u,l0,2);
l1+=__shfl_xor_sync(~0u,l1,1);l1+=__shfl_xor_sync(~0u,l1,2);
named_bar(5,128*SW_NCW);
{
const int rA=16*wl+g,rB=rA+8;
float*pA=part+(w*ROWS+rA)*64+2*t;
float*pB=part+(w*ROWS+rB)*64+2*t;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(pA+8*j)=make_float2(o[4*j],o[4*j+1]);
*reinterpret_cast<float2*>(pB+8*j)=make_float2(o[4*j+2],o[4*j+3]);
}
if(t==0){
*reinterpret_cast<float2*>(pml+(w*ROWS+rA)*2)=make_float2(m0,l0);
*reinterpret_cast<float2*>(pml+(w*ROWS+rB)*2)=make_float2(m1,l1);
}
}
}else if(conv){


const int cw=(tid-128*SW_NCW-32*SW_NPW)>>5;
for(int t=cw;t<ntiles;t+=SW_NCV){
const int w=t%SW_NCW,kq=t/SW_NCW,slot=w*SW_NVB+kq%SW_NVB,n=kq/SW_NVB;
if(n>0)mbar_wait_par(vfree_u+slot*8,(n-1)&1);
mbar_wait0(mbar_u+t*8);
const uint32_t vb=smem_u32(vbuf)+slot*(TK*128);
#pragma unroll
for(int q=0;q<TK*4/32;q++){
const int pc=lane+32*q,r=pc>>2,c=pc&3;
const uint4 x=lds128(kv+t*TB+Cf::KVO+voff<HS,W>(r,c));
uint4 y0,y1;
cvt2(x.x,y0.x,y0.y);cvt2(x.y,y0.z,y0.w);cvt2(x.z,y1.x,y1.y);cvt2(x.w,y1.z,y1.w);
sts128(vb+r*128+(((2*c)^(r&7))<<4),y0);
sts128(vb+r*128+(((2*c+1)^(r&7))<<4),y1);
}
fence_async();
mbar_arrive(vfull_u+slot*8);
}
}
}else{

const int h=warp%HS,mh=(warp/HS)&1,kq=warp/(2*HS);
uint32_t qa[2][4][4];
#pragma unroll
for(int mt=0;mt<2;mt++){
const int tA=2*(mh*2+mt);
const uint4 ra=lds128(q8+(tA*HS*8+h*8+g)*64+16*t);
const uint4 rb=lds128(q8+((tA+1)*HS*8+h*8+g)*64+16*t);
cvt2(ra.x,qa[mt][0][0],qa[mt][0][2]);cvt2(rb.x,qa[mt][0][1],qa[mt][0][3]);
cvt2(ra.y,qa[mt][1][0],qa[mt][1][2]);cvt2(rb.y,qa[mt][1][1],qa[mt][1][3]);
cvt2(ra.z,qa[mt][2][0],qa[mt][2][2]);cvt2(rb.z,qa[mt][2][1],qa[mt][2][3]);
cvt2(ra.w,qa[mt][3][0],qa[mt][3][2]);cvt2(rb.w,qa[mt][3][1],qa[mt][3][3]);
}
float o[2][8][4];
float mrow[2][2],lrow[2][2];
int lo_r[2][2],hi_r[2][2];
const int last=sg0+cnt-1;
#pragma unroll
for(int mt=0;mt<2;mt++){
#pragma unroll
for(int i=0;i<8;i++)o[mt][i][0]=o[mt][i][1]=o[mt][i][2]=o[mt][i][3]=0.f;
#pragma unroll
for(int hf=0;hf<2;hf++){
const int tok=2*(mh*2+mt)+hf;
mrow[mt][hf]=-1e30f;lrow[mt][hf]=0.f;
lo_r[mt][hf]=seq+tok-p.window+1;
hi_r[mt][hf]=min(seq+tok,last);
}
}
const int lo_max=seq+L-p.window,hi_min=min(seq,last);
const int vcp=h*4+(g>>1),vh=(g&1)<<3;
for(int ti=0;ti<ntiles;ti++){
if(ti*TK+kq*KB*16<cnt){
mbar_wait0(mbar_u+ti*8);
if(ti==0)SW_STAMP(4,0);
const uint8_t*T=kv+ti*TB;
#pragma unroll
for(int kb=0;kb<KB;kb++){
const int k0=(kq*KB+kb)*16,kbase=ti*TK+k0;
if(kbase>=cnt)break;
float s[2][2][4];
#pragma unroll
for(int j=0;j<2;j++){
const uint4 kw=lds128(T+koff<HS,W>(k0+8*j+g,h*4+t));
uint32_t bk[4][2];
cvt2(kw.x,bk[0][0],bk[0][1]);cvt2(kw.y,bk[1][0],bk[1][1]);
cvt2(kw.z,bk[2][0],bk[2][1]);cvt2(kw.w,bk[3][0],bk[3][1]);
#pragma unroll
for(int mt=0;mt<2;mt++){
s[mt][j][0]=s[mt][j][1]=s[mt][j][2]=s[mt][j][3]=0.f;
#pragma unroll
for(int ks=0;ks<4;ks++)mma_f16(s[mt][j],qa[mt][ks],bk[ks][0],bk[ks][1]);
}
}
uint32_t vb[8][2];
{
const int tA=k0+2*t;
const uint8_t*V=T+Cf::KVO;
const uint2 vA=lds64(V+voff<HS,W>(tA,vcp)+vh),vB=lds64(V+voff<HS,W>(tA+1,vcp)+vh);
const uint2 vC=lds64(V+voff<HS,W>(tA+8,vcp)+vh),vD=lds64(V+voff<HS,W>(tA+9,vcp)+vh);
cvt2(__byte_perm(vA.x,vB.x,0x5140),vb[0][0],vb[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),vb[2][0],vb[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),vb[4][0],vb[5][0]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),vb[6][0],vb[7][0]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),vb[0][1],vb[1][1]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),vb[2][1],vb[3][1]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),vb[4][1],vb[5][1]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),vb[6][1],vb[7][1]);
}
const int pos0=sg0+kbase;
if((pos0<lo_max)||(pos0+15>hi_min)){
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++)
#pragma unroll
for(int j=0;j<2;j++)
#pragma unroll
for(int e=0;e<2;e++){
const int kp=pos0+8*j+2*t+e;
if(kp<lo_r[mt][hf]||kp>hi_r[mt][hf])s[mt][j][hf*2+e]=-INFINITY;
}
}

float mx[2][2];
bool grow=false;
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
float x=fmaxf(fmaxf(s[mt][0][hf*2],s[mt][0][hf*2+1]),fmaxf(s[mt][1][hf*2],s[mt][1][hf*2+1]));
x=fmaxf(x,__shfl_xor_sync(~0u,x,1));
x=fmaxf(x,__shfl_xor_sync(~0u,x,2));
mx[mt][hf]=x*sc;
grow|=mx[mt][hf]>mrow[mt][hf]+SW_TAU;
}
if(__any_sync(~0u,grow)){
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
const float mnew=fmaxf(mrow[mt][hf],mx[mt][hf]);
const float corr=ex2(mrow[mt][hf]-mnew);
mrow[mt][hf]=mnew;
lrow[mt][hf]*=corr;
#pragma unroll
for(int i=0;i<8;i++){o[mt][i][hf*2]*=corr;o[mt][i][hf*2+1]*=corr;}
}
}
#pragma unroll
for(int mt=0;mt<2;mt++){
#pragma unroll
for(int hf=0;hf<2;hf++){
const float nm=-mrow[mt][hf];
float sum=0.f;
#pragma unroll
for(int j=0;j<2;j++)
#pragma unroll
for(int e=0;e<2;e++){
const float pv=ex2(fmaf(s[mt][j][hf*2+e],sc,nm));
s[mt][j][hf*2+e]=pv;sum+=pv;
}
lrow[mt][hf]+=sum;
}
uint32_t pa[4];
pa[0]=pack_h2(s[mt][0][0],s[mt][0][1]);
pa[1]=pack_h2(s[mt][0][2],s[mt][0][3]);
pa[2]=pack_h2(s[mt][1][0],s[mt][1][1]);
pa[3]=pack_h2(s[mt][1][2],s[mt][1][3]);
#pragma unroll
for(int i=0;i<8;i++)mma_f16(o[mt][i],pa,vb[i][0],vb[i][1]);
}
}
}
if(ti+DD<ntiles)issue(ti+DD,rowsm[ti*SW_NT+tid]);
}
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
lrow[mt][hf]+=__shfl_xor_sync(~0u,lrow[mt][hf],1);
lrow[mt][hf]+=__shfl_xor_sync(~0u,lrow[mt][hf],2);
}
__syncthreads();
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
const int tok=2*(mh*2+mt)+hf,row=h*64+tok*8+g;
float4*rp=reinterpret_cast<float4*>(part+(kq*ROWS+row)*64+16*t);
rp[0]=make_float4(o[mt][0][hf*2],o[mt][1][hf*2],o[mt][2][hf*2],o[mt][3][hf*2]);
rp[1]=make_float4(o[mt][4][hf*2],o[mt][5][hf*2],o[mt][6][hf*2],o[mt][7][hf*2]);
rp[2]=make_float4(o[mt][0][hf*2+1],o[mt][1][hf*2+1],o[mt][2][hf*2+1],o[mt][3][hf*2+1]);
rp[3]=make_float4(o[mt][4][hf*2+1],o[mt][5][hf*2+1],o[mt][6][hf*2+1],o[mt][7][hf*2+1]);
if(t==0)*reinterpret_cast<float2*>(pml+(kq*ROWS+row)*2)=make_float2(mrow[mt][hf],lrow[mt][hf]);
}
}
__syncthreads();
SW_STAMP(5,0);

if constexpr(G){


__shared__ int sw_last;
const unsigned zy=blockIdx.z*gridDim.y+blockIdx.y;
float*wsb=p.ws+(size_t)zy*C*ROWS*68;
for(int it=tid;it<ROWS*16;it+=SW_NT){
const int row=it>>4,dg=it&15;
float ms[KS],ls[KS],M=-1e30f;
#pragma unroll
for(int k=0;k<KS;k++){
const float2 v=*reinterpret_cast<const float2*>(pml+(k*ROWS+row)*2);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<KS;k++){
const float w=ex2(ms[k]-M);
lt+=ls[k]*w;
const float4 v=*reinterpret_cast<const float4*>(part+(k*ROWS+row)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
float*dst=wsb+((size_t)rank*ROWS+row)*68;
*reinterpret_cast<float4*>(dst+dg*4)=acc;
if(dg==0)*reinterpret_cast<float2*>(dst+64)=make_float2(M,lt);
}
__threadfence();
__syncthreads();
if(tid==0)sw_last=((atomicAdd(p.wcnt+zy,1u)+1u)&(C-1))==0;
__syncthreads();
SW_STAMP(6,0);
if(!sw_last)return;
__threadfence();
SW_STAMP(7,0);
#pragma unroll
for(int j=0;j<NOWN;j++){
const int it=j*SW_NT+tid,row=min(it>>4,ROWS-1),dg=it&15;
const bool act=(it>>4)<ROWS;
float2 ml[C];
float M=-1e30f;
#pragma unroll
for(int s=0;s<C;s++){
const float*src=wsb+((size_t)s*ROWS+row)*68+64;
asm volatile("ld.relaxed.gpu.global.v2.f32 {%0,%1}, [%2];" : "=f"(ml[s].x), "=f"(ml[s].y): "l"(src): "memory");
M=fmaxf(M,ml[s].x);
}
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<C;s++){
const float w=ex2(ml[s].x-M);
lt+=ml[s].y*w;
float4 v;
const float*src=wsb+((size_t)s*ROWS+row)*68+dg*4;
asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w): "l"(src): "memory");
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const int r=row;
const float scl=act?vsc*__frcp_rn(lt):0.f;
acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
if(act){
const float rr=rsqrtf(ss*(1.f/64.f)+SW_EPS);
float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
const __nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw[j].x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw[j].y);
s0=__frcp_rn(1.f+__expf(-__low2float(g01)));s1=__frcp_rn(1.f+__expf(-__high2float(g01)));
s2=__frcp_rn(1.f+__expf(-__low2float(g23)));s3=__frcp_rn(1.f+__expf(-__high2float(g23)));
}
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*rr*s0,acc.y*rr*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*rr*s2,acc.w*rr*s3);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
const int h=r/(8*L),tok=(L==1?tq:(r>>3)%L),qh=r&7;
*reinterpret_cast<uint2*>(p.out+(long long)(trow+tok)*p.Hq*64+(hg*HS*8+h*8+qh)*64+dg*4)=ov;
}
}
}else{

cl_wait();
{
const uint32_t ob_u=smem_u32(obuf),om_u=smem_u32(oml);
for(int it=tid;it<ROWS*16;it+=NTH){
const int row=it>>4,dg=it&15;
float ms[KS],ls[KS],M=-1e30f;
#pragma unroll
for(int k=0;k<KS;k++){
const float2 v=*reinterpret_cast<const float2*>(pml+(k*ROWS+row)*2);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<KS;k++){
const float w=ex2(ms[k]-M);
lt+=ls[k]*w;
const float4 v=*reinterpret_cast<const float4*>(part+(k*ROWS+row)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const int own=row%C,ro=row/C;
const uint32_t rmb=mapa(ombar_u,own);
st_async_v4(mapa(ob_u+((ro*C+rank)*64+dg*4)*4,own),acc,rmb);
if(dg==0)st_async_v2(mapa(om_u+(ro*C+rank)*8,own),M,lt,rmb);
}
}
SW_STAMP(6,0);
if(nr==0)return;
mbar_wait0(ombar_u);
SW_STAMP(7,0);


#pragma unroll
for(int j=0;j<NOWN;j++){
const int it=j*NTH+tid,ro=min(it>>4,NRO-1),dg=it&15;
const int r=(it>>4)*C+rank;
const bool act=(it>>4)<NRO&&r<ROWS;
float M=-1e30f;
#pragma unroll
for(int s=0;s<C;s++)M=fmaxf(M,oml[(ro*C+s)*2]);
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<C;s++){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);
const float w=ex2(ml.x-M);
lt+=ml.y*w;
const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const float scl=act?vsc*__frcp_rn(lt):0.f;
acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
if(act){
const float rr=rsqrtf(ss*(1.f/64.f)+SW_EPS);
float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
const __nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw[j].x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw[j].y);
s0=__frcp_rn(1.f+__expf(-__low2float(g01)));s1=__frcp_rn(1.f+__expf(-__high2float(g01)));
s2=__frcp_rn(1.f+__expf(-__low2float(g23)));s3=__frcp_rn(1.f+__expf(-__high2float(g23)));
}
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*rr*s0,acc.y*rr*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*rr*s2,acc.w*rr*s3);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
const int h=r/(8*L),tok=(L==1?tq:(r>>3)%L),qh=r&7;
*reinterpret_cast<uint2*>(p.out+(long long)(trow+tok)*p.Hq*64+(hg*HS*8+h*8+qh)*64+dg*4)=ov;
}
}
}
SW_STAMP(8,0);
}















__device__ __forceinline__ void mma_e4m3(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t*r,uint32_t a){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]): "r"(a): "memory");
}
template<int C>struct SdCfg{
static constexpr int CHUNK=((2048+C-1)/C+15)/16*16;
static constexpr int NTM=(CHUNK+63)/64;
static_assert(NTM==4||NTM==5, "adsd: 4 (C = 8) or 5 (C = 7) tiles of 64 keys per CTA");
static constexpr int TB=64*256;
static constexpr int ROWS=16,NRO=(ROWS+C-1)/C;
static constexpr int KVB=NTM*TB;
static constexpr int Q8B=ROWS*64;
static constexpr int OBB=NRO*C*64*4,OMB=NRO*C*8;
static constexpr int SMEM=KVB+Q8B+OBB+OMB+2*NTM*8+8;
static_assert(NRO*16<=64, "adsd: owner rows on warps 0-1");
};

template<int C,int E,int GW,int NG>
__global__ void __launch_bounds__(SW_NT,3)adsd_kernel(SwP p){
using Cf=SdCfg<C>;
constexpr int ROWS=Cf::ROWS,NRO=Cf::NRO,TB=Cf::TB;
extern __shared__ __align__(128)uint8_t smem[];
uint8_t*kv=smem;
uint8_t*q8=smem+Cf::KVB;
float*obuf=reinterpret_cast<float*>(q8+Cf::Q8B);
float*oml=obuf+Cf::OBB/4;
const uint32_t mbar_u=smem_u32(oml+Cf::OMB/4),ombar_u=mbar_u+Cf::NTM*8;
const uint32_t vbar_u=ombar_u+8;


constexpr bool KVS=C==7;
const uint32_t kv_u=smem_u32(kv);
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;
const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z;
const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;
constexpr bool QALL=GW==8;
constexpr int NQT=QALL?SW_NT:SW_NT/2;
constexpr int NQP=(20*16+NQT-1)/NQT;
const bool gthr=GW==8||warp>=4;
const bool qthr=QALL||!gthr;
const int gw=GW==8?warp:warp-4;
constexpr int KPW=64/GW,IT=KPW/4;
constexpr int NR=(Cf::NTM*KPW+31)/32;
const int d0=(tid&15)*4;
SWD_GT(14);SWD_ST(0,0,0);SWD_ST(128,0,0);SWD_SM();

int seq=0;
float if1=0.f,if2=0.f;
auto load_meta=[&](){
seq=__ldg(p.seq_lens+b);
if(p.rope&&qthr){if1=__ldg(p.inv_freq+(d0>>1));if2=__ldg(p.inv_freq+(d0>>1)+1);}
};
if(E)load_meta();

if(tid==0){
for(int i=0;i<Cf::NTM;i++)mbar_init(mbar_u+i*8,GW*32);
if constexpr(KVS)for(int i=0;i<Cf::NTM;i++)mbar_init(vbar_u+i*8,GW*32);
mbar_init(ombar_u,1);
if(nr>0)mbar_arrive_tx(ombar_u,nr*C*(64*4+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

uint2 raw[NQP],graw=make_uint2(0,0);
long long crow=0;
auto load_qkv=[&](){
#pragma unroll
for(int i=0;i<NQP;i++){
const int v=i*(NQT/16)+(tid>>4);
raw[i]=make_uint2(0,0);
if(v<20&&qthr){
const int col=v<16?hg*16+v:(v<18?p.Hq+hg*2+(v-16):p.Hq+p.Hkv+hg*2+(v-18));
raw[i]=ld_coh_u2(p.qkv+(long long)b*p.rs+col*64+d0);
if(v>=16)crow=__ldg(p.cache_loc+b);
}
}
if(!NG&&tid<NRO*16){
const int r=(tid>>4)*C+rank;
if(r<ROWS)graw=ld_coh_u2(p.qkv+(long long)b*p.rs+(p.Hq+2*p.Hkv)*64+(hg*16+r)*64+d0);
}
};
if(!E){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
load_meta();
load_qkv();
}
SWD_ST(0,1,seq);SWD_ST(128,1,seq);
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
const int n=min(seq+1,p.window),st=seq+1-n;
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const int sg0=st+c0;


int rr[NR];
if(gthr){
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int psm=(1<<p.ps_shift)-1;
#pragma unroll
for(int k=0;k<NR;k++){
const int e=lane+32*k,j=(e/KPW)*64+gw*KPW+(e%KPW),pos=sg0+j;
rr[k]=(j<cnt&&pos<seq)?((__ldg(ptab+(pos>>p.ps_shift))<<p.ps_shift)|(pos&psm)):-1;
}
SWD_ST(128,2,rr[NR-1]);
}
__syncthreads();
auto gather=[&](){
if(!gthr)return;
const int c=lane&7;
const long long Hkv64=p.Hkv*64;
#pragma unroll
for(int ti=0;ti<Cf::NTM;ti++){
if(ti*64<cnt){
const uint32_t tb=kv_u+ti*TB;
if constexpr(KVS){
#pragma unroll
for(int kv2=0;kv2<2;kv2++){
#pragma unroll
for(int it=0;it<IT;it++){
const int kk=it*4+(lane>>3),e=ti*KPW+kk;
const int row=__shfl_sync(~0u,rr[e>>5],e&31);
const int jj=gw*KPW+kk,j=ti*64+jj;
const uint32_t dk=tb+kv2*8192+jj*128+((c^(jj&7))<<4);
uint8_t*src=kv2?p.vc:p.kc;
if(row>=0)cp_async16(dk,src+(long long)row*Hkv64+hg*128+c*16);
else if(j>=cnt)cp_async16z(dk,src);
}
cp_mbar_arrive((kv2?vbar_u:mbar_u)+ti*8);
}
}else{
#pragma unroll
for(int it=0;it<IT;it++){
const int kk=it*4+(lane>>3),e=ti*KPW+kk;
const int row=__shfl_sync(~0u,rr[e>>5],e&31);
const int jj=gw*KPW+kk,j=ti*64+jj;
const uint32_t dk=tb+jj*128+((c^(jj&7))<<4);
#ifdef SW_NOGATHER
if(row>=0||j>=cnt){cp_async16z(dk,p.kc);cp_async16z(dk+8192,p.vc);}
#else
if(row>=0){
const long long off=(long long)row*Hkv64+hg*128+c*16;
cp_async16(dk,p.kc+off);
cp_async16(dk+8192,p.vc+off);
}else if(j>=cnt){
cp_async16z(dk,p.kc);cp_async16z(dk+8192,p.vc);
}
#endif
}
cp_mbar_arrive(mbar_u+ti*8);
}
}
}
SWD_ST(128,4,0);
};


auto qwork=[&](){
if(!qthr)return;
SWD_ST(0,2,raw[0].x);
float sn0=0.f,cs0=1.f,sn1=0.f,cs1=1.f;
if(p.rope){
const float pos=(float)seq;
sincosf(__fmul_rn(pos,if1),&sn0,&cs0);
sincosf(__fmul_rn(pos,if2),&sn1,&cs1);
}
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc;
SWD_ST(0,5,__float_as_int(cs1));
#pragma unroll
for(int i=0;i<NQP;i++){
if(i==1)SWD_ST(0,7,0);
const int v=i*(NQT/16)+(tid>>4);
if(v<20){
const bool isq=v<16,isv=v>=18;
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float scl=isv?vsc_inv:rsqrtf(ss*(1.f/64.f)+SW_EPS);
x0*=scl;x1*=scl;x2*=scl;x3*=scl;
if(!isv&&p.rope){
const float y0=x0*cs0-x1*sn0,y1=x0*sn0+x1*cs0;
const float y2=x2*cs1-x3*sn1,y3=x2*sn1+x3*cs1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isq&&!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(isq){
*reinterpret_cast<uint32_t*>(q8+v*64+d0)=packed;
}else{
const int hl=isv?v-18:v-16,j=seq-sg0;
if(j>=0&&j<cnt){
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow*(p.Hkv*64)+(hg*2+hl)*64+d0)=packed;
const int ti=j>>6,jj=j&63,c=hl*4+(d0>>4);
*reinterpret_cast<uint32_t*>(kv+ti*TB+(isv?8192:0)+jj*128+((c^(jj&7))<<4)+(d0&15))=packed;
}
}
}
}
SWD_ST(0,3,0);
};

if(E){
gather();
if(qthr){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
}
load_qkv();
qwork();
}else{
qwork();
gather();
}
__syncthreads();
cl_arrive_relaxed();


const int h=warp&1,half=(warp>>1)&1,tset=warp>>2;
const float sc=p.scale2*ksc;
float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
{
uint32_t qb[2][2];
#pragma unroll
for(int ks=0;ks<2;ks++){
qb[ks][0]=lds32(smem_u32(q8+(h*8+g)*64+32*ks+4*t));
qb[ks][1]=lds32(smem_u32(q8+(h*8+g)*64+32*ks+16+4*t));
}


uint32_t qf[2][2][2];
#pragma unroll
for(int ks=0;ks<2;ks++){
cvt2(qb[ks][0],qf[ks][0][0],qf[ks][0][1]);
cvt2(qb[ks][1],qf[ks][1][0],qf[ks][1][1]);
}
const int li=lane>>3,lr=lane&7;
const int vcp=h*4+(g>>1),vh=(g&1)<<3;
#pragma unroll
for(int r=0;r<(Cf::NTM+1)/2;r++){
const int ti=tset+2*r;
if(ti>=Cf::NTM||ti*64>=cnt)break;
const uint32_t tb=kv_u+ti*TB;
mbar_wait0(mbar_u+ti*8);
if(r==0){SWD_ST(0,6,0);SWD_ST(128,6,0);}else{SWD_ST(0,9,0);SWD_ST(128,9,0);}
#ifndef SWD_NOCOMPUTE
float s[2][4];
#pragma unroll
for(int q=0;q<2;q++){
const int kb=2*half+q;
s[q][0]=s[q][1]=s[q][2]=s[q][3]=0.f;
#pragma unroll
for(int ks=0;ks<2;ks++){
const int key=kb*16+(li&1)*8+lr,c=h*4+2*ks+(li>>1);
uint32_t a[4];
ldsm_x4(a,tb+key*128+((c^lr)<<4));
uint32_t f0[4],f1[4];
cvt2(a[0],f0[0],f0[2]);cvt2(a[1],f0[1],f0[3]);
cvt2(a[2],f1[0],f1[2]);cvt2(a[3],f1[1],f1[3]);
mma_f16(s[q],f0,qf[ks][0][0],qf[ks][0][1]);
mma_f16(s[q],f1,qf[ks][1][0],qf[ks][1][1]);
}
}
if(r==0)SWD_ST(0,8,__float_as_int(s[1][3]));
if(ti*64+64>cnt){
#pragma unroll
for(int q=0;q<2;q++){
const int k0=ti*64+(2*half+q)*16+g;
if(k0>=cnt){s[q][0]=-INFINITY;s[q][1]=-INFINITY;}
if(k0+8>=cnt){s[q][2]=-INFINITY;s[q][3]=-INFINITY;}
}
}
float x0=fmaxf(fmaxf(s[0][0],s[0][2]),fmaxf(s[1][0],s[1][2]));
float x1=fmaxf(fmaxf(s[0][1],s[0][3]),fmaxf(s[1][1],s[1][3]));
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0*sc),n1=fmaxf(m1,x1*sc);
if(r>0){
const float f0=ex2(m0-n0),f1=ex2(m1-n1);
l0*=f0;l1*=f1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=f0;o[i][2]*=f0;o[i][1]*=f1;o[i][3]*=f1;}
}
m0=n0;m1=n1;
const float nm0=-n0,nm1=-n1;
#pragma unroll
for(int q=0;q<2;q++){
const int kb=2*half+q;
const float p0=ex2(fmaf(s[q][0],sc,nm0)),p1=ex2(fmaf(s[q][1],sc,nm1));
const float p2=ex2(fmaf(s[q][2],sc,nm0)),p3=ex2(fmaf(s[q][3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));
const int tA=kb*16+2*t;
if constexpr(KVS){if(q==0){mbar_wait0(vbar_u+ti*8);if(r>0)SWD_ST(128,7,0);}}
const uint8_t*V=kv+ti*TB+8192;
const uint2 vA=lds64(V+tA*128+((vcp^(tA&7))<<4)+vh);
const uint2 vB=lds64(V+(tA+1)*128+((vcp^((tA+1)&7))<<4)+vh);
const uint2 vC=lds64(V+(tA+8)*128+((vcp^(tA&7))<<4)+vh);
const uint2 vD=lds64(V+(tA+9)*128+((vcp^((tA+1)&7))<<4)+vh);
uint32_t a[4][4];
cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);
}
#endif
}
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
l0+=__shfl_xor_sync(~0u,l0,sh);
l1+=__shfl_xor_sync(~0u,l1,sh);
}
}
SWD_ST(0,10,0);SWD_ST(128,10,0);


named_bar(1+tset,128);
{
uint8_t*pr=kv+(tset+2)*TB;
const int slot=h*2+half;
#pragma unroll
for(int e=0;e<2;e++){
const int row=2*t+e;
float4*rp=reinterpret_cast<float4*>(pr+slot*2048+row*256+32*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
if(g==0)*reinterpret_cast<float2*>(pr+8192+slot*64+row*8)=make_float2(e?m1:m0,e?l1:l0);
}
}
__syncthreads();


cl_wait();
{
const uint32_t ob_u=smem_u32(obuf),om_u=smem_u32(oml);
const int row=tid>>4,dg=tid&15,hh=row>>3,qh=row&7;
float ms[4],ls[4],M=-1e30f;
#pragma unroll
for(int k=0;k<4;k++){
const float2 v=*reinterpret_cast<const float2*>(kv+((k>>1)+2)*TB+8192+(hh*2+(k&1))*64+qh*8);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<4;k++){
const float w=ex2(ms[k]-M);
lt+=ls[k]*w;
const float4 v=*reinterpret_cast<const float4*>(kv+((k>>1)+2)*TB+(hh*2+(k&1))*2048+qh*256+dg*16);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const int own=row%C,ro=row/C;
const uint32_t rmb=mapa(ombar_u,own);
st_async_v4(mapa(ob_u+((ro*C+rank)*64+dg*4)*4,own),acc,rmb);
if(dg==0)st_async_v2(mapa(om_u+(ro*C+rank)*8,own),M,lt,rmb);
}
SWD_ST(0,11,0);
if(tid>=((nr*16+31)&~31)){SWD_ST(0,13,0);SWD_GT(15);return;}
const bool oact=tid<nr*16;
float sg[4]={1.f,1.f,1.f,1.f};
if constexpr(!NG){
const __nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
sg[0]=__fdividef(1.f,1.f+__expf(-__low2float(g01)));sg[1]=__fdividef(1.f,1.f+__expf(-__high2float(g01)));
sg[2]=__fdividef(1.f,1.f+__expf(-__low2float(g23)));sg[3]=__fdividef(1.f,1.f+__expf(-__high2float(g23)));
}
mbar_wait0_cl(ombar_u);
SWD_ST(0,12,0);


{
const int ro=oact?tid>>4:0,dg=tid&15,r=ro*C+rank;
float M=-1e30f;
#pragma unroll
for(int s=0;s<C;s++)M=fmaxf(M,oml[(ro*C+s)*2]);
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<C;s++){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);
const float w=ex2(ml.x-M);
lt+=ml.y*w;
const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const float scl=__fdividef(vsc,lt);
acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rr2=rsqrtf(ss*(1.f/64.f)+SW_EPS);
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*rr2*sg[0],acc.y*rr2*sg[1]);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*rr2*sg[2],acc.w*rr2*sg[3]);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
if(oact)*reinterpret_cast<uint2*>(p.out+(long long)b*p.Hq*64+(hg*16+r)*64+dg*4)=ov;
}
SWD_ST(0,13,0);SWD_GT(15);
}

template<int C,int E,int GW,int NG=0>
static int64_t sd_launch(const SwP&p,int B,cudaStream_t stream,bool query){
using Cf=SdCfg<C>;
auto kern=adsd_kernel<C,E,GW,NG>;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);
if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv/2,B);
cfg.blockDim=dim3(SW_NT);
cfg.dynamicSmemBytes=Cf::SMEM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
if(query){
int ncl=-1;
cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);
if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}
return ncl;
}
cudaLaunchKernelEx(&cfg,kern,p);
return 0;
}

template<int L,int HS,int C,int MINB,int D,int SMIN,int LQ,int W,int G,int E,int NG=0>
static int64_t sw_launch(const SwP&p,int B,cudaStream_t stream,bool query){
using Cf=SwCfg<L,HS,C,D,LQ,W,G,E>;
auto kern=adsw_kernel<L,HS,C,MINB,D,LQ,W,G,E,NG>;
constexpr int SM=Cf::SMEM>SMIN*1024?Cf::SMEM:SMIN*1024;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SM);
if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv/HS,B*(L==LQ?1:LQ));
cfg.blockDim=dim3(W?SW_WTHREADS:SW_NT);
cfg.dynamicSmemBytes=SM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
if(G){cfg.attrs=attr+1;cfg.numAttrs=1;}
if(query&&G){
int nb=-1;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,(void*)kern,cfg.blockDim.x,SM);
return nb;
}
if(query){
int ncl=-1;
cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);
if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}
return ncl;
}
cudaLaunchKernelEx(&cfg,kern,p);
return 0;
}




struct SwP19{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
__nv_bfloat16*out;
int Hq,Hkv,ps_shift,window,max_pages,rs,rope;
float scale2;
};

template<int L,int HS,int C,int D,int LQ=L,int W=0>struct SwCfg19{
static_assert(!W||(L==8&&HS==1&&W<=2), "wgmma path: q_len 8, one kv head per CTA, 64 W-key tiles");
static constexpr int MH=(L==1)?1:2;
static constexpr int KS=W?SW_NCW:8/(HS*MH);
static constexpr int KB=(!W&&L==8&&KS==2)?2:1;
static constexpr int TK=W?64*W:16*KS*KB;
static constexpr int RB=HS*64;
static constexpr int TB=TK*RB*2;
static constexpr int KVO=TK*RB;
static constexpr int ROWS=HS*8*L;
static constexpr int NRO=(ROWS+C-1)/C;
static constexpr int NMAX=2048+L-1;
static constexpr int CHUNK=(((NMAX+C-1)/C)+15)/16*16;
static constexpr int NTM=(CHUNK+TK-1)/TK;
static constexpr int DD=D<NTM?D:NTM;
static constexpr bool PSEP=(L==1)&&(NTM*TB<=32768);

static constexpr int KVB=NTM*TB;
static constexpr int PARTB=KS*ROWS*64*4+KS*ROWS*8;
static constexpr int R0=((PSEP?KVB+PARTB:(KVB>PARTB?KVB:PARTB))+1023)/1024*1024;
static constexpr int VBB=W?SW_NCW*SW_NVB*TK*128:0;
static constexpr int Q8B=L*HS*8*64;
static constexpr int OBB=NRO*C*64*4;
static constexpr int OMB=NRO*C*8;
static constexpr int RSB=W?NTM*TK*4:(NTM-DD)*SW_NT*4;
static constexpr int NVM=W?2*SW_NCW*SW_NVB:0;
static constexpr int SMEM=(W?1024:0)+R0+VBB+Q8B+OBB+OMB+RSB+NTM*8+8+NVM*8;
static constexpr int NV=L*HS*8+LQ*HS*2;
static constexpr int NPASS=(NV+15)/16;
static constexpr int NOWN=(NRO*16+SW_NT-1)/SW_NT;
};

template<int L,int HS,int C,int MINB,int D,int LQ,int W>
__global__ void __launch_bounds__(W?SW_WTHREADS:SW_NT,MINB)adsw19_kernel(SwP19 p){
using Cf=SwCfg19<L,HS,C,D,LQ,W>;
constexpr int KS=Cf::KS,KB=Cf::KB,TK=Cf::TK,RB=Cf::RB,TB=Cf::TB,ROWS=Cf::ROWS,NRO=Cf::NRO;
constexpr int NTM=Cf::NTM,DD=Cf::DD,NV=Cf::NV,NPASS=Cf::NPASS,NOWN=Cf::NOWN;
extern __shared__ __align__(128)uint8_t smem_raw[];

uint8_t*smem=W?smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u):smem_raw;
uint8_t*kv=smem;
uint8_t*vbuf=smem+Cf::R0;
float*part=reinterpret_cast<float*>(Cf::PSEP?smem+Cf::KVB:smem);
float*pml=part+KS*ROWS*64;
uint8_t*q8=smem+Cf::R0+Cf::VBB;
float*obuf=reinterpret_cast<float*>(q8+Cf::Q8B);
float*oml=obuf+NRO*C*64;
int*rowsm=reinterpret_cast<int*>(oml+NRO*C*2);
const uint32_t mbar_u=smem_u32(rowsm+Cf::RSB/4);
const uint32_t ombar_u=mbar_u+NTM*8;
const uint32_t vfull_u=ombar_u+8,vfree_u=vfull_u+SW_NCW*SW_NVB*8;
const uint32_t kv_u=smem_u32(kv);

const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const bool prod=W&&tid>=128*SW_NCW;
const bool gath=prod&&tid<128*SW_NCW+32*SW_NPW,conv=prod&&!gath;
const bool lead=tid<SW_NT;
const int rank=blockIdx.x,hg=blockIdx.y;
const int b=(L==LQ)?blockIdx.z:blockIdx.z/LQ;
const int tq=(L==LQ)?0:blockIdx.z-b*LQ;
const int trow=b*LQ;

const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;


SW_STAMP(0,0);
const int seq=__ldg(p.seq_lens+b);
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
const int d0=(tid&15)*4;
uint2 raw[NPASS];
long long crow[NPASS];
#pragma unroll
for(int i=0;i<NPASS;i++){
const int v=i*16+(tid>>4);
raw[i]=make_uint2(0,0);crow[i]=0;
if(v<NV&&lead){
int tok,col;
vec_of<L,HS>(v,tq,p.Hq,p.Hkv,hg,tok,col);
if(tok>=0){
raw[i]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+d0);
if(col>=p.Hq)crow[i]=__ldg(p.cache_loc+trow+tok);
}
}
}
uint2 graw[NOWN];
#pragma unroll
for(int j=0;j<NOWN;j++){
const int it=j*SW_NT+tid,ro=it>>4,r=ro*C+rank;
graw[j]=make_uint2(0,0);
if(ro<NRO&&r<ROWS&&lead){
const int h=r/(8*L),tok=(L==1?tq:(r>>3)%L),qh=r&7;
graw[j]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+(p.Hq+2*p.Hkv)*64+(hg*HS*8+h*8+qh)*64+(it&15)*4);
}
}
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
float if1=0.f,if2=0.f;
if(p.rope){if1=__ldg(p.inv_freq+(d0>>1));if2=__ldg(p.inv_freq+(d0>>1)+1);}
if(tid==0){
for(int i=0;i<NTM;i++)mbar_init(mbar_u+i*8,W?32:SW_NT);
if(W){
for(int i=0;i<SW_NCW*SW_NVB;i++){mbar_init(vfull_u+i*8,32);mbar_init(vfree_u+i*8,4);}
}
}
__syncthreads();


const int tot=seq+(L==LQ?L:tq+1);
const int n=min(tot,p.window+L-1);
const int st=tot-n;
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const int sg0=st+c0;
const int ntiles=(cnt+TK-1)/TK;
SW_STAMP(1,ntiles);
constexpr int TPK=SW_NT/TK,NP=HS*4/TPK;
const int ltok=tid/TPK,lq=tid%TPK;
int rows[NTM];
if constexpr(!W){
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int psm=(1<<p.ps_shift)-1;
#pragma unroll
for(int ti=0;ti<NTM;ti++){
const int j=ti*TK+ltok,pos=sg0+j;
rows[ti]=-1;
if(j<cnt&&pos<seq)rows[ti]=p.ps_shift==0?__ldg(ptab+pos):((__ldg(ptab+(pos>>p.ps_shift))<<p.ps_shift)|(pos&psm));
}
}


if(lead){
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc;
#pragma unroll
for(int i=0;i<NPASS;i++){
const int v=i*16+(tid>>4);
if(v<NV){
int tok,col;
vec_of<L,HS>(v,tq,p.Hq,p.Hkv,hg,tok,col);
const bool isq=col<p.Hq,isv=col>=p.Hq+p.Hkv;
const int r=isq?col-hg*HS*8:(isv?col-p.Hq-p.Hkv-hg*HS:col-p.Hq-hg*HS);
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
float sc=isv?vsc_inv:rsqrtf(ss*(1.f/64.f)+SW_EPS);
x0*=sc;x1*=sc;x2*=sc;x3*=sc;
if(!isv&&p.rope){
const float pos=(float)(seq+tok);
float s0,c0_,s1,c1_;
sincosf(__fmul_rn(pos,if1),&s0,&c0_);
sincosf(__fmul_rn(pos,if2),&s1,&c1_);
const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;
const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isq&&!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(isq){
*reinterpret_cast<uint32_t*>(q8+((L==1?0:tok)*HS*8+r)*64+d0)=packed;
}else if(tok>=0){
const int j=seq+tok-sg0;
if(j>=0&&j<cnt){
const int hl=r;
if(L==LQ||tok==tq)
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[i]*(p.Hkv*64)+(hg*HS+hl)*64+d0)=packed;
const int ti=j/TK,jj=j-ti*TK,c=hl*4+(d0>>4);
const uint32_t a=ti*TB+(isv?Cf::KVO+voff<HS,W>(jj,c):koff<HS,W>(jj,c))+(d0&15);
*reinterpret_cast<uint32_t*>(kv+a)=packed;
}
}
}
}
}


const long long Hkv64=p.Hkv*64;
auto issue=[&](int ti,int row){
const int j=ti*TK+ltok;
const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int pc=0;pc<NP;pc++){
const int c=pc*TPK+lq;
const uint32_t dk=tb+koff<HS,W>(ltok,c),dv=tb+Cf::KVO+voff<HS,W>(ltok,c);
#ifdef SW_NOGATHER
if(row>=0||j>=cnt){cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);}
#else
if(row>=0){
const long long off=(long long)row*Hkv64+hg*RB+c*16;
cp_async16(dk,p.kc+off);
cp_async16(dv,p.vc+off);
}else if(j>=cnt){
cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);
}
#endif
}
cp_mbar_arrive(mbar_u+ti*8);
};
if constexpr(!W){
#pragma unroll
for(int ti=DD;ti<NTM;ti++)rowsm[(ti-DD)*SW_NT+tid]=rows[ti];
#pragma unroll
for(int ti=0;ti<DD;ti++)
if(ti<ntiles)issue(ti,rows[ti]);
}else if(gath){



const int pt=tid-128*SW_NCW,pw=pt>>5,kq4=lane>>2,pc=lane&3;
{
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int psm=(1<<p.ps_shift)-1,sm1=max(seq-1,0);
constexpr int NPT=NTM*TK/(32*SW_NPW);
static_assert(NTM*TK%(32*SW_NPW)==0, "page-table staging");
int pv[NPT];
#pragma unroll
for(int k=0;k<NPT;k++)pv[k]=__ldg(ptab+(min(sg0+pt+k*32*SW_NPW,sm1)>>p.ps_shift));
#pragma unroll
for(int k=0;k<NPT;k++){
const int j=pt+k*32*SW_NPW,pos=sg0+j;
rowsm[j]=(j<cnt&&pos<seq)?((pv[k]<<p.ps_shift)|(pos&psm)):-1;
}
named_bar(6,32*SW_NPW);
}
constexpr int PI=TK/8;
for(int ti=pw;ti<ntiles;ti+=SW_NPW){
const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int i=0;i<PI;i++){
const int jj=i*8+kq4,j=ti*TK+jj;
const int row=rowsm[j];
const uint32_t dk=tb+koff<HS,W>(jj,pc),dv=tb+Cf::KVO+voff<HS,W>(jj,pc);
if(row>=0){
const long long off=(long long)row*Hkv64+hg*RB+pc*16;
cp_async16(dk,p.kc+off);
cp_async16(dv,p.vc+off);
}else if(j>=cnt){
cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);
}
}
cp_mbar_arrive(mbar_u+ti*8);
}
}
if(tid==0){
mbar_init(ombar_u,1);
if(nr>0)mbar_arrive_tx(ombar_u,nr*C*(64*4+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
SW_STAMP(2,rows[0]);
if constexpr(W){
if(!gath){fence_async();named_bar(7,128*SW_NCW+32*SW_NCV);}
}else{
__syncthreads();
}
cl_arrive_relaxed();
SW_STAMP(3,0);

const float sc=p.scale2*ksc;

if constexpr(L==1){

const int h=warp%HS,kq=warp/HS;
uint32_t qf[8];
{
const uint4 r=lds128(q8+(h*8+g)*64+16*t);
cvt2(r.x,qf[0],qf[1]);cvt2(r.y,qf[2],qf[3]);cvt2(r.z,qf[4],qf[5]);cvt2(r.w,qf[6],qf[7]);
}
float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
float nm0=1e30f*sc,nm1=1e30f*sc;
const float thr_add=SW_TAU/sc;
const int k0=kq*16,tA=k0+2*t;
const uint32_t ka_o=koff<HS,W>(k0+g,h*4+t),kb_o=koff<HS,W>(k0+8+g,h*4+t);
const int vcp=h*4+(g>>1),vh=(g&1)<<3;
const uint32_t vA_o=Cf::KVO+voff<HS,W>(tA,vcp)+vh,vB_o=Cf::KVO+voff<HS,W>(tA+1,vcp)+vh;
const uint32_t vC_o=Cf::KVO+voff<HS,W>(tA+8,vcp)+vh,vD_o=Cf::KVO+voff<HS,W>(tA+9,vcp)+vh;
for(int ti=0;ti<ntiles;ti++){
const int kbase=ti*TK+k0;
if(kbase>=cnt)break;
mbar_wait0(mbar_u+ti*8);
if(ti==0)SW_STAMP(4,0);
const uint8_t*T=kv+ti*TB;
float s[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=lds128(T+ka_o),kb=lds128(T+kb_o);
uint32_t a[4];
cvt2(ka.x,a[0],a[2]);cvt2(kb.x,a[1],a[3]);mma_f16(s,a,qf[0],qf[1]);
cvt2(ka.y,a[0],a[2]);cvt2(kb.y,a[1],a[3]);mma_f16(s,a,qf[2],qf[3]);
cvt2(ka.z,a[0],a[2]);cvt2(kb.z,a[1],a[3]);mma_f16(s,a,qf[4],qf[5]);
cvt2(ka.w,a[0],a[2]);cvt2(kb.w,a[1],a[3]);mma_f16(s,a,qf[6],qf[7]);
}
if(kbase+16>cnt){
if(kbase+g>=cnt){s[0]=-INFINITY;s[1]=-INFINITY;}
if(kbase+8+g>=cnt){s[2]=-INFINITY;s[3]=-INFINITY;}
}
if(__any_sync(~0u,fmaxf(s[0],s[2])>m0+thr_add||fmaxf(s[1],s[3])>m1+thr_add)){
float x0=fmaxf(s[0],s[2]),x1=fmaxf(s[1],s[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float f0=ex2((m0-n0)*sc),f1=ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
l0*=f0;l1*=f1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=f0;o[i][2]*=f0;o[i][1]*=f1;o[i][3]*=f1;}
}
const float p0=ex2(fmaf(s[0],sc,nm0)),p1=ex2(fmaf(s[1],sc,nm1));
const float p2=ex2(fmaf(s[2],sc,nm0)),p3=ex2(fmaf(s[3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));
{
const uint2 vA=lds64(T+vA_o),vB=lds64(T+vB_o),vC=lds64(T+vC_o),vD=lds64(T+vD_o);
uint32_t a[4][4];
cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);
}
if(ti+DD<ntiles)issue(ti+DD,rowsm[ti*SW_NT+tid]);
}
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
l0+=__shfl_xor_sync(~0u,l0,sh);
l1+=__shfl_xor_sync(~0u,l1,sh);
}




if constexpr(!Cf::PSEP)__syncthreads();
#pragma unroll
for(int e=0;e<2;e++){
const int row=h*8+2*t+e;
float4*rp=reinterpret_cast<float4*>(part+(kq*ROWS+row)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
if(g==0)*reinterpret_cast<float2*>(pml+(kq*ROWS+row)*2)=make_float2((e?m1:m0)*sc,e?l1:l0);
}
}else if constexpr(W){
if(!prod){



constexpr int NB=8*W,KK=4*W,NS=32*W;
const int w=warp>>2,wl=warp&3,tw=tid&127;
const uint32_t qa_u=smem_u32(q8+((2*wl)*8+g)*64+4*t);
float o[32];
#pragma unroll
for(int i=0;i<32;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
const int tA=2*wl,tB=tA+1;
const int last=sg0+cnt-1;
const int lo0=seq+tA-p.window+1,lo1=seq+tB-p.window+1;
const int hi0=min(seq+tA,last),hi1=min(seq+tB,last);
const int lo_max=seq+L-p.window,hi_min=min(seq,last);
const uint32_t vring=smem_u32(vbuf);
for(int ti=w;ti<ntiles;ti+=SW_NCW){
const int kq=ti/SW_NCW,slot=w*SW_NVB+kq%SW_NVB;
SW_T2(0);
mbar_wait0(mbar_u+ti*8);


mbar_wait_par(vfull_u+slot*8,(kq/SW_NVB)&1);
SW_T2(1);
if(ti==0)SW_STAMP(4,0);
__syncwarp();
fence_async();
const uint32_t kt=kv_u+ti*TB;


uint32_t qa[2][4];
#pragma unroll
for(int ks=0;ks<2;ks++){
qa[ks][0]=lds32(qa_u+32*ks);
qa[ks][1]=lds32(qa_u+512+32*ks);
qa[ks][2]=lds32(qa_u+32*ks+16);
qa[ks][3]=lds32(qa_u+512+32*ks+16);
}
float s[NS];
wg_pin(o);
wg_fence();
if constexpr(W==1){
wg_qk64(s,qa[0],wg_desc(kt,1,32,2),0);
wg_qk64(s,qa[1],wg_desc(kt+32,1,32,2),1);
}else{
wg_qk128(s,qa[0],wg_desc(kt,1,32,2),0);
wg_qk128(s,qa[1],wg_desc(kt+32,1,32,2),1);
}
wg_commit();
SW_T2(2);
SW_T2(3);
wg_wait<0>();
wg_pin(s);
SW_T2(4);
const int tb0=sg0+ti*TK;
if(tb0<lo_max||tb0+TK-1>hi_min){
#pragma unroll
for(int j=0;j<NB;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tb0+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}



uint32_t pa[KK][4];
uint32_t hs0=0u,hs1=0u,ov=0u;
{
const float nm0=-m0,nm1=-m1;
#pragma unroll
for(int kk=0;kk<KK;kk++){
const int j0=2*kk,j1=2*kk+1;
pa[kk][0]=ex2_h2(pack_h2(fmaf(s[4*j0],sc,nm0),fmaf(s[4*j0+1],sc,nm0)));
pa[kk][1]=ex2_h2(pack_h2(fmaf(s[4*j0+2],sc,nm1),fmaf(s[4*j0+3],sc,nm1)));
pa[kk][2]=ex2_h2(pack_h2(fmaf(s[4*j1],sc,nm0),fmaf(s[4*j1+1],sc,nm0)));
pa[kk][3]=ex2_h2(pack_h2(fmaf(s[4*j1+2],sc,nm1),fmaf(s[4*j1+3],sc,nm1)));
ov|=(pa[kk][0]+0x24002400u)|(pa[kk][1]+0x24002400u)|(pa[kk][2]+0x24002400u)|(pa[kk][3]+0x24002400u);
hs0=hadd2(hs0,hadd2(pa[kk][0],pa[kk][2]));
hs1=hadd2(hs1,hadd2(pa[kk][1],pa[kk][3]));
}
}
if(__any_sync(~0u,(ov&0x80008000u)!=0u)){
float mx0=-INFINITY,mx1=-INFINITY;
#pragma unroll
for(int j=0;j<NB;j++){
mx0=fmaxf(mx0,fmaxf(s[4*j],s[4*j+1]));
mx1=fmaxf(mx1,fmaxf(s[4*j+2],s[4*j+3]));
}
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float n0=fmaxf(m0,mx0*sc),n1=fmaxf(m1,mx1*sc);
const float c0=ex2(m0-n0),c1=ex2(m1-n1);
m0=n0;m1=n1;l0*=c0;l1*=c1;
#pragma unroll
for(int j=0;j<8;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
hs0=0u;hs1=0u;
const float nm0=-m0,nm1=-m1;
#pragma unroll
for(int kk=0;kk<KK;kk++){
const int j0=2*kk,j1=2*kk+1;
pa[kk][0]=ex2_h2(pack_h2(fmaf(s[4*j0],sc,nm0),fmaf(s[4*j0+1],sc,nm0)));
pa[kk][1]=ex2_h2(pack_h2(fmaf(s[4*j0+2],sc,nm1),fmaf(s[4*j0+3],sc,nm1)));
pa[kk][2]=ex2_h2(pack_h2(fmaf(s[4*j1],sc,nm0),fmaf(s[4*j1+1],sc,nm0)));
pa[kk][3]=ex2_h2(pack_h2(fmaf(s[4*j1+2],sc,nm1),fmaf(s[4*j1+3],sc,nm1)));
hs0=hadd2(hs0,hadd2(pa[kk][0],pa[kk][2]));
hs1=hadd2(hs1,hadd2(pa[kk][1],pa[kk][3]));
}
}
l0+=h2sum(hs0);l1+=h2sum(hs1);
SW_T2(5);
wg_pin(o);
wg_fence();
const uint32_t vb=vring+slot*(TK*128);
#pragma unroll
for(int kk=0;kk<KK;kk++)wg_pv(o,pa[kk],wg_desc(vb+kk*2048,64,64,1));
wg_commit();
wg_wait<0>();
wg_pin(o);
__syncwarp();
if(lane==0)mbar_arrive(vfree_u+slot*8);
SW_T2(6);
}
l0+=__shfl_xor_sync(~0u,l0,1);l0+=__shfl_xor_sync(~0u,l0,2);
l1+=__shfl_xor_sync(~0u,l1,1);l1+=__shfl_xor_sync(~0u,l1,2);
named_bar(5,128*SW_NCW);
{
const int rA=16*wl+g,rB=rA+8;
float*pA=part+(w*ROWS+rA)*64+2*t;
float*pB=part+(w*ROWS+rB)*64+2*t;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(pA+8*j)=make_float2(o[4*j],o[4*j+1]);
*reinterpret_cast<float2*>(pB+8*j)=make_float2(o[4*j+2],o[4*j+3]);
}
if(t==0){
*reinterpret_cast<float2*>(pml+(w*ROWS+rA)*2)=make_float2(m0,l0);
*reinterpret_cast<float2*>(pml+(w*ROWS+rB)*2)=make_float2(m1,l1);
}
}
}else if(conv){


const int cw=(tid-128*SW_NCW-32*SW_NPW)>>5;
for(int t=cw;t<ntiles;t+=SW_NCV){
const int w=t%SW_NCW,kq=t/SW_NCW,slot=w*SW_NVB+kq%SW_NVB,n=kq/SW_NVB;
if(n>0)mbar_wait_par(vfree_u+slot*8,(n-1)&1);
mbar_wait0(mbar_u+t*8);
const uint32_t vb=smem_u32(vbuf)+slot*(TK*128);
#pragma unroll
for(int q=0;q<TK*4/32;q++){
const int pc=lane+32*q,r=pc>>2,c=pc&3;
const uint4 x=lds128(kv+t*TB+Cf::KVO+voff<HS,W>(r,c));
uint4 y0,y1;
cvt2(x.x,y0.x,y0.y);cvt2(x.y,y0.z,y0.w);cvt2(x.z,y1.x,y1.y);cvt2(x.w,y1.z,y1.w);
sts128(vb+r*128+(((2*c)^(r&7))<<4),y0);
sts128(vb+r*128+(((2*c+1)^(r&7))<<4),y1);
}
fence_async();
mbar_arrive(vfull_u+slot*8);
}
}
}else{

const int h=warp%HS,mh=(warp/HS)&1,kq=warp/(2*HS);
uint32_t qa[2][4][4];
#pragma unroll
for(int mt=0;mt<2;mt++){
const int tA=2*(mh*2+mt);
const uint4 ra=lds128(q8+(tA*HS*8+h*8+g)*64+16*t);
const uint4 rb=lds128(q8+((tA+1)*HS*8+h*8+g)*64+16*t);
cvt2(ra.x,qa[mt][0][0],qa[mt][0][2]);cvt2(rb.x,qa[mt][0][1],qa[mt][0][3]);
cvt2(ra.y,qa[mt][1][0],qa[mt][1][2]);cvt2(rb.y,qa[mt][1][1],qa[mt][1][3]);
cvt2(ra.z,qa[mt][2][0],qa[mt][2][2]);cvt2(rb.z,qa[mt][2][1],qa[mt][2][3]);
cvt2(ra.w,qa[mt][3][0],qa[mt][3][2]);cvt2(rb.w,qa[mt][3][1],qa[mt][3][3]);
}
float o[2][8][4];
float mrow[2][2],lrow[2][2];
int lo_r[2][2],hi_r[2][2];
const int last=sg0+cnt-1;
#pragma unroll
for(int mt=0;mt<2;mt++){
#pragma unroll
for(int i=0;i<8;i++)o[mt][i][0]=o[mt][i][1]=o[mt][i][2]=o[mt][i][3]=0.f;
#pragma unroll
for(int hf=0;hf<2;hf++){
const int tok=2*(mh*2+mt)+hf;
mrow[mt][hf]=-1e30f;lrow[mt][hf]=0.f;
lo_r[mt][hf]=seq+tok-p.window+1;
hi_r[mt][hf]=min(seq+tok,last);
}
}
const int lo_max=seq+L-p.window,hi_min=min(seq,last);
const int vcp=h*4+(g>>1),vh=(g&1)<<3;
for(int ti=0;ti<ntiles;ti++){
if(ti*TK+kq*KB*16<cnt){
mbar_wait0(mbar_u+ti*8);
if(ti==0)SW_STAMP(4,0);
const uint8_t*T=kv+ti*TB;
#pragma unroll
for(int kb=0;kb<KB;kb++){
const int k0=(kq*KB+kb)*16,kbase=ti*TK+k0;
if(kbase>=cnt)break;
float s[2][2][4];
#pragma unroll
for(int j=0;j<2;j++){
const uint4 kw=lds128(T+koff<HS,W>(k0+8*j+g,h*4+t));
uint32_t bk[4][2];
cvt2(kw.x,bk[0][0],bk[0][1]);cvt2(kw.y,bk[1][0],bk[1][1]);
cvt2(kw.z,bk[2][0],bk[2][1]);cvt2(kw.w,bk[3][0],bk[3][1]);
#pragma unroll
for(int mt=0;mt<2;mt++){
s[mt][j][0]=s[mt][j][1]=s[mt][j][2]=s[mt][j][3]=0.f;
#pragma unroll
for(int ks=0;ks<4;ks++)mma_f16(s[mt][j],qa[mt][ks],bk[ks][0],bk[ks][1]);
}
}
uint32_t vb[8][2];
{
const int tA=k0+2*t;
const uint8_t*V=T+Cf::KVO;
const uint2 vA=lds64(V+voff<HS,W>(tA,vcp)+vh),vB=lds64(V+voff<HS,W>(tA+1,vcp)+vh);
const uint2 vC=lds64(V+voff<HS,W>(tA+8,vcp)+vh),vD=lds64(V+voff<HS,W>(tA+9,vcp)+vh);
cvt2(__byte_perm(vA.x,vB.x,0x5140),vb[0][0],vb[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),vb[2][0],vb[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),vb[4][0],vb[5][0]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),vb[6][0],vb[7][0]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),vb[0][1],vb[1][1]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),vb[2][1],vb[3][1]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),vb[4][1],vb[5][1]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),vb[6][1],vb[7][1]);
}
const int pos0=sg0+kbase;
if((pos0<lo_max)||(pos0+15>hi_min)){
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++)
#pragma unroll
for(int j=0;j<2;j++)
#pragma unroll
for(int e=0;e<2;e++){
const int kp=pos0+8*j+2*t+e;
if(kp<lo_r[mt][hf]||kp>hi_r[mt][hf])s[mt][j][hf*2+e]=-INFINITY;
}
}

float mx[2][2];
bool grow=false;
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
float x=fmaxf(fmaxf(s[mt][0][hf*2],s[mt][0][hf*2+1]),fmaxf(s[mt][1][hf*2],s[mt][1][hf*2+1]));
x=fmaxf(x,__shfl_xor_sync(~0u,x,1));
x=fmaxf(x,__shfl_xor_sync(~0u,x,2));
mx[mt][hf]=x*sc;
grow|=mx[mt][hf]>mrow[mt][hf]+SW_TAU;
}
if(__any_sync(~0u,grow)){
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
const float mnew=fmaxf(mrow[mt][hf],mx[mt][hf]);
const float corr=ex2(mrow[mt][hf]-mnew);
mrow[mt][hf]=mnew;
lrow[mt][hf]*=corr;
#pragma unroll
for(int i=0;i<8;i++){o[mt][i][hf*2]*=corr;o[mt][i][hf*2+1]*=corr;}
}
}
#pragma unroll
for(int mt=0;mt<2;mt++){
#pragma unroll
for(int hf=0;hf<2;hf++){
const float nm=-mrow[mt][hf];
float sum=0.f;
#pragma unroll
for(int j=0;j<2;j++)
#pragma unroll
for(int e=0;e<2;e++){
const float pv=ex2(fmaf(s[mt][j][hf*2+e],sc,nm));
s[mt][j][hf*2+e]=pv;sum+=pv;
}
lrow[mt][hf]+=sum;
}
uint32_t pa[4];
pa[0]=pack_h2(s[mt][0][0],s[mt][0][1]);
pa[1]=pack_h2(s[mt][0][2],s[mt][0][3]);
pa[2]=pack_h2(s[mt][1][0],s[mt][1][1]);
pa[3]=pack_h2(s[mt][1][2],s[mt][1][3]);
#pragma unroll
for(int i=0;i<8;i++)mma_f16(o[mt][i],pa,vb[i][0],vb[i][1]);
}
}
}
if(ti+DD<ntiles)issue(ti+DD,rowsm[ti*SW_NT+tid]);
}
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
lrow[mt][hf]+=__shfl_xor_sync(~0u,lrow[mt][hf],1);
lrow[mt][hf]+=__shfl_xor_sync(~0u,lrow[mt][hf],2);
}
__syncthreads();
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hf=0;hf<2;hf++){
const int tok=2*(mh*2+mt)+hf,row=h*64+tok*8+g;
float4*rp=reinterpret_cast<float4*>(part+(kq*ROWS+row)*64+16*t);
rp[0]=make_float4(o[mt][0][hf*2],o[mt][1][hf*2],o[mt][2][hf*2],o[mt][3][hf*2]);
rp[1]=make_float4(o[mt][4][hf*2],o[mt][5][hf*2],o[mt][6][hf*2],o[mt][7][hf*2]);
rp[2]=make_float4(o[mt][0][hf*2+1],o[mt][1][hf*2+1],o[mt][2][hf*2+1],o[mt][3][hf*2+1]);
rp[3]=make_float4(o[mt][4][hf*2+1],o[mt][5][hf*2+1],o[mt][6][hf*2+1],o[mt][7][hf*2+1]);
if(t==0)*reinterpret_cast<float2*>(pml+(kq*ROWS+row)*2)=make_float2(mrow[mt][hf],lrow[mt][hf]);
}
}
__syncthreads();
SW_STAMP(5,0);


cl_wait();
{
const uint32_t ob_u=smem_u32(obuf),om_u=smem_u32(oml);
for(int it=tid;it<ROWS*16&&lead;it+=SW_NT){
const int row=it>>4,dg=it&15;
float ms[KS],ls[KS],M=-1e30f;
#pragma unroll
for(int k=0;k<KS;k++){
const float2 v=*reinterpret_cast<const float2*>(pml+(k*ROWS+row)*2);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<KS;k++){
const float w=ex2(ms[k]-M);
lt+=ls[k]*w;
const float4 v=*reinterpret_cast<const float4*>(part+(k*ROWS+row)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const int own=row%C,ro=row/C;
const uint32_t rmb=mapa(ombar_u,own);
st_async_v4(mapa(ob_u+((ro*C+rank)*64+dg*4)*4,own),acc,rmb);
if(dg==0)st_async_v2(mapa(om_u+(ro*C+rank)*8,own),M,lt,rmb);
}
}
SW_STAMP(6,0);
if(nr==0||!lead)return;
mbar_wait0(ombar_u);
SW_STAMP(7,0);


#pragma unroll
for(int j=0;j<NOWN;j++){
const int it=j*SW_NT+tid,ro=min(it>>4,NRO-1),dg=it&15;
const int r=(it>>4)*C+rank;
const bool act=(it>>4)<NRO&&r<ROWS;
float M=-1e30f;
#pragma unroll
for(int s=0;s<C;s++)M=fmaxf(M,oml[(ro*C+s)*2]);
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<C;s++){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);
const float w=ex2(ml.x-M);
lt+=ml.y*w;
const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const float scl=act?vsc/lt:0.f;
acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
if(act){
const float rr=rsqrtf(ss*(1.f/64.f)+SW_EPS);
const __nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw[j].x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw[j].y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*rr*s0,acc.y*rr*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*rr*s2,acc.w*rr*s3);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
const int h=r/(8*L),tok=(L==1?tq:(r>>3)%L),qh=r&7;
*reinterpret_cast<uint2*>(p.out+(long long)(trow+tok)*p.Hq*64+(hg*HS*8+h*8+qh)*64+dg*4)=ov;
}
}
SW_STAMP(8,0);
}

template<int L,int HS,int C,int MINB,int D,int SMIN,int LQ,int W>
static int64_t sw_launch19(const SwP19&p,int B,cudaStream_t stream,bool query){
using Cf=SwCfg19<L,HS,C,D,LQ,W>;
auto kern=adsw19_kernel<L,HS,C,MINB,D,LQ,W>;
constexpr int SM=Cf::SMEM>SMIN*1024?Cf::SMEM:SMIN*1024;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SM);
if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv/HS,B*(L==LQ?1:LQ));
cfg.blockDim=dim3(W?SW_WTHREADS:SW_NT);
cfg.dynamicSmemBytes=SM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
if(query){
int ncl=-1;
cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);
if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}
return ncl;
}
cudaLaunchKernelEx(&cfg,kern,p);
return 0;
}


static SwP19 sw_to19(const SwP&p){
SwP19 q;
q.qkv=p.qkv;q.cache_loc=p.cache_loc;q.kc=p.kc;q.vc=p.vc;q.k_scale=p.k_scale;q.v_scale=p.v_scale;
q.page_table=p.page_table;q.seq_lens=p.seq_lens;q.inv_freq=p.inv_freq;q.out=p.out;
q.Hq=p.Hq;q.Hkv=p.Hkv;q.ps_shift=p.ps_shift;q.window=p.window;q.max_pages=p.max_pages;q.rs=p.rs;
q.rope=p.rope;q.scale2=p.scale2;
return q;
}
template<int L,int HS,int C,int MINB,int D,int SMIN,int LQ,int W,int G,int NG=0>
static int64_t sw_launch_any(const SwP&p,int B,cudaStream_t stream,bool query){
if(p.early)return sw_launch<L,HS,C,MINB,D,SMIN,LQ,W,G,1,NG>(p,B,stream,query);
if constexpr(W||G||NG)return sw_launch<L,HS,C,MINB,D,SMIN,LQ,W,G,0,NG>(p,B,stream,query);
else return sw_launch19<L,HS,C,MINB,D,SMIN,LQ,W>(sw_to19(p),B,stream,query);
}



#define SW_NGOK(id) ((id) == 0 || (id) == 22 || (id) == 25 || (id) == 31)
template<int NGOK,int L,int HS,int C,int MINB,int D,int SMIN,int LQ,int W,int G>
static int64_t sw_case(const SwP&p,int B,cudaStream_t stream,bool query,int ng){
if constexpr(NGOK){
if(ng)return sw_launch_any<L,HS,C,MINB,D,SMIN,LQ,W,G,1>(p,B,stream,query);
}else{
TORCH_CHECK(!ng, "adsw: this config has no AD_NOGATE instantiation");
}
return sw_launch_any<L,HS,C,MINB,D,SMIN,LQ,W,G,0>(p,B,stream,query);
}








#include <cuda.h>
__device__ __forceinline__ void wg_pv8(float(&d)[36],const uint32_t(&a)[4],uint64_t db){
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t(&r)[4],uint32_t a){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]): "r"(a): "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3): "memory");
}
#ifndef ATS_MB
#define ATS_MB 4.f
#endif
#ifdef ATS_TRACE
__device__ unsigned long long ats_tr[2048*16];
#define ATS_ST(k, cond, dep) do { if (cond) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) : "r"((int)(dep))); \
ats_tr[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x) + blockIdx.x) * 16 + (k)] = _t; } } while (0)
#else
#define ATS_ST(k, cond, dep) do {} while (0)
#endif
#ifdef ATS_T2
__device__ long long ats_t2[32*8];
#define ATS_T2C(ti, k) do { if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && (tid & 127) == 0 && (ti) < 32) { \
long long _c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_c)); ats_t2[(ti) * 8 + (k)] = _c; } } while (0)
#define ATS_TT(k) do { if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0) { \
long long _c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_c)); ats_t2[30 * 8 + (k)] = _c; } } while (0)
#define ATS_T2L(ti, k) do { if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && lane == 0 && (ti) < 32) { \
long long _c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_c)); ats_t2[(ti) * 8 + (k)] = _c; } } while (0)
#else
#define ATS_T2C(ti, k) do {} while (0)
#define ATS_T2L(ti, k) do {} while (0)
#define ATS_TT(k) do {} while (0)
#endif

#ifdef A4_TRACE
__device__ long long a4_tr[1024*128];
#define A4_CTA (((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x) + blockIdx.x)
#define A4(k) do { long long _c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_c) :: "memory"); a4_tr[A4_CTA * 128 + (k)] = _c; } while (0)
#define A4D(k, dep) do { long long _c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_c) : "r"((unsigned)(dep)) : "memory"); a4_tr[A4_CTA * 128 + (k)] = _c; } while (0)
#define A4IF(cond, k) do { if (cond) A4(k); } while (0)
#else
#define A4(k) do {} while (0)
#define A4D(k, dep) do {} while (0)
#define A4IF(cond, k) do {} while (0)
#endif
#ifndef ATS_MF
#define ATS_MF 1
#endif
#ifndef ATS_MT
#define ATS_MT 8.5f
#endif
#ifndef ATS_L2H
#define ATS_L2H 1
#endif
#ifndef ATS_CPF
#define ATS_CPF 0
#endif
#ifndef ATS_KF
#define ATS_KF 1
#endif
template<int C>struct AtsCfg{
static constexpr int TK=64,TB=TK*128,KVO=TK*64,ROWS=64,KS=SW_NCW;
static constexpr int CHUNK=(((2055+C-1)/C)+15)/16*16;
static constexpr int NTM=(CHUNK+TK-1)/TK;
static constexpr int KVB=NTM*TB;
static constexpr int PSTR=72;
static constexpr int PARTB=KS*ROWS*PSTR*2+KS*ROWS*8;
static constexpr int R0=(KVB+1023)/1024*1024;
static constexpr int VTS=72*64;
static constexpr int VBB=SW_NCW*SW_NVB*VTS;
static constexpr int Q8B=ROWS*64;
static constexpr int ROPEB=8*32*8;
static constexpr int NRO=(ROWS+C-1)/C;
static constexpr int OBB=NRO*C*64*2,OMB=NRO*C*8;
static constexpr int GSB=NRO*64*2;
static constexpr int RSB=NTM*TK*4;
static constexpr int NVM=3*SW_NCW*SW_NVB;
static constexpr int SMEM=1024+R0+VBB+Q8B+ROPEB+PARTB+OBB+OMB+GSB+RSB+NTM*8+8+NVM*8;
static_assert(SMEM<=227*1024, "smem");
static constexpr int NV=64+16,NPASS=NV/16,NTH=SW_WTHREADS;
static_assert(NRO*8<=SW_NT, "owner items: one per lead thread");
};

template<int C,int E>
__global__ void __launch_bounds__(SW_WTHREADS,1)ats_kernel(SwP p,unsigned long long code,unsigned int code_slice){
using Cf=AtsCfg<C>;
constexpr int TK=Cf::TK,TB=Cf::TB,ROWS=Cf::ROWS,NRO=Cf::NRO,NTM=Cf::NTM,VTS=Cf::VTS;
constexpr int NPASS=Cf::NPASS,NTH=Cf::NTH,KS=Cf::KS,PSTR=Cf::PSTR;
extern __shared__ __align__(128)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u);
uint8_t*kv=smem;
uint8_t*vbuf=smem+Cf::R0;
__half*part=reinterpret_cast<__half*>(smem+Cf::R0+Cf::VBB+Cf::Q8B+Cf::ROPEB);
float*pml=reinterpret_cast<float*>(part+KS*ROWS*PSTR);
uint8_t*q8=smem+Cf::R0+Cf::VBB;
float2*rtab=reinterpret_cast<float2*>(q8+Cf::Q8B);
__half*obuf=reinterpret_cast<__half*>(q8+Cf::Q8B+Cf::ROPEB+Cf::PARTB);
float*oml=reinterpret_cast<float*>(q8+Cf::Q8B+Cf::ROPEB+Cf::PARTB+Cf::OBB);
__half*gsm=reinterpret_cast<__half*>(oml+Cf::OMB/4);
int*rowsm=reinterpret_cast<int*>(gsm+Cf::GSB/2);
const uint32_t mbar_u=smem_u32(rowsm+Cf::RSB/4);
const uint32_t ombar_u=mbar_u+NTM*8;
const uint32_t vfull_u=ombar_u+8,vfree_u=vfull_u+SW_NCW*SW_NVB*8,kfull_u=vfree_u+SW_NCW*SW_NVB*8;
const uint32_t kv_u=smem_u32(kv),q8_u=smem_u32(q8);

const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const bool prod=tid>=128*SW_NCW;
const bool gath=prod&&tid<128*SW_NCW+32*SW_NPW,conv=prod&&!gath;
const bool lead=tid<SW_NT;
const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z;
const int trow=b*8;
const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;

ATS_ST(0,tid==0,0);
#ifdef A4_TRACE
if(tid==0){unsigned long long _t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t));a4_tr[A4_CTA*128+127]=(long long)_t;A4(0);}
#endif


if(tid==128*SW_NCW&&code!=0ull){
const unsigned cta=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(code+(unsigned long long)cta*code_slice), "r"(code_slice): "memory");
}
const int seq=__ldg(p.seq_lens+b);
constexpr bool early=E!=0;
const int d0=(tid&15)*4;


float ifq=0.f,ksc=1.f,vsc=1.f;
auto load_consts=[&](){
if(lead)ifq=__ldg(p.inv_freq+(tid&31));
ksc=__ldg(p.k_scale);vsc=__ldg(p.v_scale);
};
uint2 raw[NPASS];
long long crow[NPASS];
uint4 graw=make_uint4(0,0,0,0);
const int gro=tid>>3,gr=gro*C+rank;
const bool gown=tid<NRO*8&&gr<ROWS;
auto load_gate=[&](){
if(gown){
const __nv_bfloat16*gp=p.qkv+(long long)(trow+(gr>>3))*p.rs+(p.Hq+2*p.Hkv)*64+(hg*8+(gr&7))*64+(tid&7)*8;
asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(graw.x), "=r"(graw.y), "=r"(graw.z), "=r"(graw.w): "l"(gp): "memory");
}
};
auto load_qkv=[&](){
#pragma unroll
for(int i=0;i<NPASS;i++){
const int v=(i<<4)+(tid>>4);
raw[i]=make_uint2(0,0);crow[i]=0;
if(lead){
int tok,col;
vec_of<8,1>(v,0,p.Hq,p.Hkv,hg,tok,col);
raw[i]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+d0);
if(col>=p.Hq)crow[i]=__ldg(p.cache_loc+trow+tok);
}
}
load_gate();
};
if(!early){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
load_qkv();
load_consts();
}
if(tid==0){
for(int i=0;i<NTM;i++)mbar_init(mbar_u+i*8,32);
for(int i=0;i<SW_NCW*SW_NVB;i++){mbar_init(vfull_u+i*8,32);mbar_init(vfree_u+i*8,4);mbar_init(kfull_u+i*8,32);}
}
__syncthreads();
if(early&&!gath){
#ifndef ATS_NEG
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
asm volatile("griddepcontrol.launch_dependents;");
load_qkv();
load_consts();
}


const int tot=seq+8;
const int n=min(tot,p.window+7);
const int st=tot-n;
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const int sg0=st+c0;
const int ntiles=(cnt+TK-1)/TK;
ATS_ST(1,tid==0,ntiles);


if(p.rope&&lead){
float sn,cs;
sincosf(__fmul_rn((float)(seq+(tid>>5)),ifq),&sn,&cs);
rtab[tid]=make_float2(sn,cs);
named_bar(8,SW_NT);
}
if(lead){
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc;
#pragma unroll
for(int i=0;i<NPASS;i++){
const int v=(i<<4)+(tid>>4);
int tok,col;
vec_of<8,1>(v,0,p.Hq,p.Hkv,hg,tok,col);
const bool isq=col<p.Hq,isv=col>=p.Hq+p.Hkv;
const int r=isq?col-hg*8:0;
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
float sc=isv?vsc_inv:rsqrtf(ss*(1.f/64.f)+SW_EPS);
x0*=sc;x1*=sc;x2*=sc;x3*=sc;
if(!isv&&p.rope){
const float2 a0=rtab[tok*32+(d0>>1)],a1=rtab[tok*32+(d0>>1)+1];
const float y0=x0*a0.y-x1*a0.x,y1=x0*a0.x+x1*a0.y;
const float y2=x2*a1.y-x3*a1.x,y3=x2*a1.x+x3*a1.y;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isq&&!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(isq){
const int m=tok*8+r;
*reinterpret_cast<uint32_t*>(q8+m*64+((((d0>>4))^((m>>1)&3))<<4)+(d0&15))=packed;
}else{
const int j=seq+tok-sg0;
if(j>=0&&j<cnt){
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[i]*(p.Hkv*64)+hg*64+d0)=packed;
const int ti=j/TK,jj=j-ti*TK,c=d0>>4;
const uint32_t a=ti*TB+(isv?Cf::KVO+voff<1,1>(jj,c):koff<1,1>(jj,c))+(d0&15);
*reinterpret_cast<uint32_t*>(kv+a)=packed;
}
}
}
}
if(gown){
uint32_t gh[4];
const uint32_t gw4[4]={graw.x,graw.y,graw.z,graw.w};
#pragma unroll
for(int k=0;k<4;k++){
const __nv_bfloat162 g2=*reinterpret_cast<const __nv_bfloat162*>(&gw4[k]);
gh[k]=pack_h2(__frcp_rn(1.f+__expf(-__low2float(g2))),__frcp_rn(1.f+__expf(-__high2float(g2))));
}
*reinterpret_cast<uint4*>(gsm+gro*64+(tid&7)*8)=make_uint4(gh[0],gh[1],gh[2],gh[3]);
}
ATS_ST(4,tid==0,0);
A4IF(tid==0,5);


const long long Hkv64=p.Hkv*64;
if(gath){
const int pt=tid-128*SW_NCW,pw=pt>>5,kq4=lane>>2,pc=lane&3;
{
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int psm=(1<<p.ps_shift)-1,sm1=max(seq-1,0);
constexpr int NPT=NTM*TK/(32*SW_NPW);
static_assert(NTM*TK%(32*SW_NPW)==0, "page-table staging");
int pv[NPT];
#pragma unroll
for(int k=0;k<NPT;k++)pv[k]=__ldg(ptab+(min(sg0+pt+k*32*SW_NPW,sm1)>>p.ps_shift));
#pragma unroll
for(int k=0;k<NPT;k++){
const int j=pt+k*32*SW_NPW,pos=sg0+j;
rowsm[j]=(j<cnt&&pos<seq)?((pv[k]<<p.ps_shift)|(pos&psm)):-1;
}
if(pt==0)A4D(1,seq);
named_bar(6,32*SW_NPW);
}
A4IF(pt==0,2);
ATS_ST(2,pt==0,0);
constexpr int PI=TK/8;
for(int ti=pw;ti<ntiles;ti+=SW_NPW){
const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int i=0;i<PI;i++){
const int jj=i*8+kq4,j=ti*TK+jj;
const int row=rowsm[j];
const uint32_t dk=tb+koff<1,1>(jj,pc),dv=tb+Cf::KVO+voff<1,1>(jj,pc);
if(row>=0){
const long long off=(long long)row*Hkv64+hg*64+pc*16;
#if ATS_L2H
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk), "l"(p.kc+off): "memory");
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dv), "l"(p.vc+off): "memory");
#else
cp_async16(dk,p.kc+off);
cp_async16(dv,p.vc+off);
#endif
}else if(j>=cnt){
cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);
}
}
cp_mbar_arrive(mbar_u+ti*8);
}
ATS_ST(3,pt==0,0);
A4IF(lane==0,3+pw);
}
if(tid==0){
mbar_init(ombar_u,1);
if(nr>0)mbar_arrive_tx(ombar_u,nr*(C-1)*(64*2+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
if(!gath){fence_async();named_bar(7,128*SW_NCW+32*SW_NCV);A4IF(tid==0,6);}
cl_arrive_relaxed();

const float sc=p.scale2*ksc;
if(!prod){

const int w=warp>>2,wl=warp&3;
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f;
#ifdef A4_TRACE
int nex=0;
#endif
const int tA=2*wl,tB=tA+1;
const int last=sg0+cnt-1;
const int lo0=seq+tA-p.window+1,lo1=seq+tB-p.window+1;
const int hi0=min(seq+tA,last),hi1=min(seq+tB,last);
const int lo_max=seq+8-p.window,hi_min=min(seq,last);
const uint32_t vring=smem_u32(vbuf);
const uint64_t dq0=wg_desc(q8_u,1,32,2),dq1=wg_desc(q8_u+32,1,32,2);
for(int ti=w;ti<ntiles;ti+=SW_NCW){
const int kq=ti/SW_NCW,slot=w*SW_NVB+kq%SW_NVB;

ATS_T2C(ti,0);
#if ATS_KF
mbar_wait_par(kfull_u+slot*8,(kq/SW_NVB)&1);
#else
mbar_wait_par(vfull_u+slot*8,(kq/SW_NVB)&1);
#endif
ATS_T2C(ti,1);
A4IF((tid&127)==0&&ti<20,56+ti);
if(ti==0)ATS_ST(6,tid==0,0);
const uint32_t kt=kv_u+ti*TB;
float s[32];
wg_pin(o);
wg_fence();
wg_qk64ss(s,dq0,wg_desc(kt,1,32,2),0);
wg_qk64ss(s,dq1,wg_desc(kt+32,1,32,2),1);
wg_commit();
wg_wait<0>();
wg_pin(s);
ATS_T2C(ti,2);
const int tb0=sg0+ti*TK;
if(tb0<lo_max||tb0+TK-1>hi_min){
#pragma unroll
for(int j=0;j<8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tb0+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}





uint32_t pa[2][4];
auto mkp=[&](float nm0,float nm1){
#pragma unroll
for(int ks=0;ks<2;ks++){
const int q=16*ks;
pa[ks][0]=f2_to_e4m3x2(ex2(fmaf(s[q+0],sc,nm0)),ex2(fmaf(s[q+1],sc,nm0)))|
(f2_to_e4m3x2(ex2(fmaf(s[q+4],sc,nm0)),ex2(fmaf(s[q+5],sc,nm0)))<<16);
pa[ks][1]=f2_to_e4m3x2(ex2(fmaf(s[q+2],sc,nm1)),ex2(fmaf(s[q+3],sc,nm1)))|
(f2_to_e4m3x2(ex2(fmaf(s[q+6],sc,nm1)),ex2(fmaf(s[q+7],sc,nm1)))<<16);
pa[ks][2]=f2_to_e4m3x2(ex2(fmaf(s[q+8],sc,nm0)),ex2(fmaf(s[q+9],sc,nm0)))|
(f2_to_e4m3x2(ex2(fmaf(s[q+12],sc,nm0)),ex2(fmaf(s[q+13],sc,nm0)))<<16);
pa[ks][3]=f2_to_e4m3x2(ex2(fmaf(s[q+10],sc,nm1)),ex2(fmaf(s[q+11],sc,nm1)))|
(f2_to_e4m3x2(ex2(fmaf(s[q+14],sc,nm1)),ex2(fmaf(s[q+15],sc,nm1)))<<16);
}
};
#if ATS_MF


float mx0=fmaxf(fmaxf(s[0],s[1]),fmaxf(s[4],s[5])),mx1=fmaxf(fmaxf(s[2],s[3]),fmaxf(s[6],s[7]));
#pragma unroll
for(int j=2;j<8;j+=2){
mx0=fmaxf(mx0,fmaxf(fmaxf(s[4*j],s[4*j+1]),fmaxf(s[4*j+4],s[4*j+5])));
mx1=fmaxf(mx1,fmaxf(fmaxf(s[4*j+2],s[4*j+3]),fmaxf(s[4*j+6],s[4*j+7])));
}
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const bool ex=__any_sync(~0u,fmaf(mx0,sc,-m0)>ATS_MT||fmaf(mx1,sc,-m1)>ATS_MT);
#ifdef A4_TRACE
nex+=ex&&kq>0;
#endif
if(ex){
const float n0=fmaxf(m0,mx0*sc-ATS_MB),n1=fmaxf(m1,mx1*sc-ATS_MB);
const float c0=ex2(m0-n0),c1=ex2(m1-n1);
m0=n0;m1=n1;
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
mkp(-m0,-m1);
#else
bool ex=kq==0;
if(!ex){
mkp(-m0,-m1);
const uint32_t sat=(pa[0][0]+0x04040404u)|(pa[0][1]+0x04040404u)|(pa[0][2]+0x04040404u)|(pa[0][3]+0x04040404u)|
(pa[1][0]+0x04040404u)|(pa[1][1]+0x04040404u)|(pa[1][2]+0x04040404u)|(pa[1][3]+0x04040404u);
ex=__any_sync(~0u,(sat&0x80808080u)!=0u);
}
#ifdef A4_TRACE
nex+=ex&&kq>0;
#endif
if(ex){
float mx0=-INFINITY,mx1=-INFINITY;
#pragma unroll
for(int j=0;j<8;j++){
mx0=fmaxf(mx0,fmaxf(s[4*j],s[4*j+1]));
mx1=fmaxf(mx1,fmaxf(s[4*j+2],s[4*j+3]));
}
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float n0=fmaxf(m0,mx0*sc-ATS_MB),n1=fmaxf(m1,mx1*sc-ATS_MB);
const float c0=ex2(m0-n0),c1=ex2(m1-n1);
m0=n0;m1=n1;
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
mkp(-m0,-m1);
}
#endif
ATS_T2C(ti,3);
A4IF((tid&127)==0&&ti<20,76+ti);
#if ATS_KF
mbar_wait_par(vfull_u+slot*8,(kq/SW_NVB)&1);
#endif
wg_pin(o);
wg_fence();
const uint32_t vt=vring+slot*VTS;
wg_pv8(o,pa[0],wg_desc(vt,1,32,2));
wg_pv8(o,pa[1],wg_desc(vt+32,1,32,2));
wg_commit();
wg_wait<0>();
wg_pin(o);
#pragma unroll
for(int ks=0;ks<2;ks++)asm volatile("" : "+r"(pa[ks][0]), "+r"(pa[ks][1]), "+r"(pa[ks][2]), "+r"(pa[ks][3]):: "memory");
ATS_T2C(ti,4);
A4IF((tid&127)==0&&ti<20,96+ti);
__syncwarp();
if(lane==0)mbar_arrive(vfree_u+slot*8);
}
if(tid==0)ATS_ST(7,true,0);
A4IF((tid&127)==0,8+w);
#ifdef A4_TRACE
if((tid&127)==0)a4_tr[A4_CTA*128+116+w]=nex+1000000000000LL;
#endif
const float l0=o[32],l1=o[34];
ATS_ST(8,tid==0,0);
ATS_TT(0);
{
const int rA=16*wl+g,rB=rA+8;
__half*pA=part+(w*ROWS+rA)*PSTR+2*t;
__half*pB=part+(w*ROWS+rB)*PSTR+2*t;
const float iA=l0>0.f?__frcp_rn(l0):0.f,iB=l1>0.f?__frcp_rn(l1):0.f;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<uint32_t*>(pA+8*j)=pack_h2(o[4*j]*iA,o[4*j+1]*iA);
*reinterpret_cast<uint32_t*>(pB+8*j)=pack_h2(o[4*j+2]*iB,o[4*j+3]*iB);
}
if(t==0){
*reinterpret_cast<float2*>(pml+(w*ROWS+rA)*2)=make_float2(m0,l0);
*reinterpret_cast<float2*>(pml+(w*ROWS+rB)*2)=make_float2(m1,l1);
}
}
A4IF((tid&127)==0,120+w);
}else if(conv){



const int cw=(tid-128*SW_NCW-32*SW_NPW)>>5,ct=tid-128*SW_NCW-32*SW_NPW;
const uint32_t vring=smem_u32(vbuf);

for(int i=ct;i<SW_NCW*SW_NVB*8*4;i+=32*SW_NCV){
const int sl=i>>5,rr=64+((i>>2)&7),ch=i&3;
sts128(vring+sl*VTS+rr*64+ch*16,make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u));
}
named_bar(4,32*SW_NCV);

const int lk=8*(lane>>3)+(lane&7),sq=lane>>3,sr=lane&7;
for(int t2=cw;t2<ntiles;t2+=SW_NCV){
const int w=t2%SW_NCW,kq=t2/SW_NCW,slot=w*SW_NVB+kq%SW_NVB,nn=kq/SW_NVB;
if(nn>0)mbar_wait_par(vfree_u+slot*8,(nn-1)&1);
ATS_T2L(t2,7);
mbar_wait0(mbar_u+t2*8);
ATS_T2L(t2,5);
A4IF(lane==0&&t2<20,16+t2);
if(t2==0)ATS_ST(5,lane==0,0);
#if ATS_KF
fence_async();
mbar_arrive(kfull_u+slot*8);
#endif
const uint32_t vsrc=kv_u+t2*TB+Cf::KVO,vt=vring+slot*VTS;


uint32_t r[8][4];
#pragma unroll
for(int u=0;u<8;u++)ldsm_x4_t(r[u],vsrc+voff<1,1>(32*(u>>2)+lk,u&3));
#pragma unroll
for(int u=0;u<8;u++){
const int c=u&3,h=u>>2;

const uint32_t e0=__byte_perm(r[u][0],r[u][1],0x6420),e1=__byte_perm(r[u][0],r[u][1],0x7531);
const uint32_t e2=__byte_perm(r[u][2],r[u][3],0x6420),e3=__byte_perm(r[u][2],r[u][3],0x7531);

const int nrow=16*c+2*sr+(sq&1),ch=2*h+(sq>>1);
stsm_x4(vt+nrow*64+((ch^((nrow>>1)&3))<<4),e0,e1,e2,e3);
}
fence_async();
ATS_T2L(t2,6);
A4IF(lane==0&&t2==ntiles-1,7);
A4IF(lane==0&&t2<20,36+t2);
mbar_arrive(vfull_u+slot*8);
}
}
__syncthreads();
ATS_ST(12,tid==0,0);
A4IF(tid==0,11);
ATS_TT(1);


cl_wait();
ATS_ST(13,tid==0,0);
A4IF(tid==0,12);
ATS_TT(2);
{
static_assert(NTH==ROWS*8, "merge: one (row, 8 dims) item per thread");
const int row=tid>>3,dg=tid&7;
float ms[KS],ls[KS],M=-1e30f;
#pragma unroll
for(int k=0;k<KS;k++){
const float2 v=*reinterpret_cast<const float2*>(pml+(k*ROWS+row)*2);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f,acc[8];
#pragma unroll
for(int e=0;e<8;e++)acc[e]=0.f;
#pragma unroll
for(int k=0;k<KS;k++){
const float w=ls[k]*ex2(ms[k]-M);
lt+=w;
const uint4 hv=*reinterpret_cast<const uint4*>(part+(k*ROWS+row)*PSTR+dg*8);
const uint32_t hw[4]={hv.x,hv.y,hv.z,hv.w};
#pragma unroll
for(int q=0;q<4;q++){
const __half2 h=*reinterpret_cast<const __half2*>(&hw[q]);
acc[2*q]+=__low2float(h)*w;acc[2*q+1]+=__high2float(h)*w;
}
}
const float il=lt>0.f?__frcp_rn(lt):0.f;
ATS_TT(3);
uint4 hv;
hv.x=pack_h2(acc[0]*il,acc[1]*il);hv.y=pack_h2(acc[2]*il,acc[3]*il);
hv.z=pack_h2(acc[4]*il,acc[5]*il);hv.w=pack_h2(acc[6]*il,acc[7]*il);
const int own=row%C,ro=row/C;
const int slot=ro*C+rank;
if(own==rank){
*reinterpret_cast<uint4*>(obuf+slot*64+dg*8)=hv;
if(dg==0)*reinterpret_cast<float2*>(oml+slot*2)=make_float2(M,lt);
}else{
const uint32_t rmb=mapa(ombar_u,own);
const uint32_t da=mapa(smem_u32(obuf+slot*64+dg*8),own);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n"
:: "r"(da), "r"(hv.x), "r"(hv.y), "r"(hv.z), "r"(hv.w), "r"(rmb): "memory");
if(dg==0)st_async_v2(mapa(smem_u32(oml+slot*2),own),M,lt,rmb);
}
}
ATS_ST(9,tid==0,0);
A4IF(tid==0,13);
ATS_TT(4);
if(nr==0)return;
__syncthreads();
mbar_wait0(ombar_u);
ATS_ST(10,tid==0,0);
A4IF(tid==0,14);
ATS_TT(5);


if(tid<NRO*8){
const int ro=tid>>3,dg=tid&7,r=ro*C+rank;
float M=-1e30f;
#pragma unroll
for(int s2=0;s2<C;s2++)M=fmaxf(M,oml[(ro*C+s2)*2]);
float lt=0.f,acc[8];
#pragma unroll
for(int e=0;e<8;e++)acc[e]=0.f;
#pragma unroll
for(int s2=0;s2<C;s2++){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s2)*2);
const float w=ml.y*ex2(ml.x-M);
lt+=w;
const uint4 hv=*reinterpret_cast<const uint4*>(obuf+(ro*C+s2)*64+dg*8);
const uint32_t hw[4]={hv.x,hv.y,hv.z,hv.w};
#pragma unroll
for(int k=0;k<4;k++){
const __half2 h=*reinterpret_cast<const __half2*>(&hw[k]);
acc[2*k]+=__low2float(h)*w;acc[2*k+1]+=__high2float(h)*w;
}
}
const float scl=vsc*__frcp_rn(lt);
float ss=0.f;
#pragma unroll
for(int e=0;e<8;e++){acc[e]*=scl;ss+=acc[e]*acc[e];}
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);
if(r<ROWS){
const float rr=rsqrtf(ss*(1.f/64.f)+SW_EPS);
const uint4 gv=*reinterpret_cast<const uint4*>(gsm+ro*64+dg*8);
const uint32_t gw4[4]={gv.x,gv.y,gv.z,gv.w};
uint32_t ov[4];
#pragma unroll
for(int k=0;k<4;k++){
const __half2 g2=*reinterpret_cast<const __half2*>(&gw4[k]);
const __nv_bfloat162 o2=__floats2bfloat162_rn(acc[2*k]*rr*__low2float(g2),acc[2*k+1]*rr*__high2float(g2));
ov[k]=*reinterpret_cast<const uint32_t*>(&o2);
}
const int tok=r>>3,qh=r&7;
*reinterpret_cast<uint4*>(p.out+(long long)(trow+tok)*p.Hq*64+(hg*8+qh)*64+dg*8)=make_uint4(ov[0],ov[1],ov[2],ov[3]);
}
}
ATS_ST(11,tid==0,0);
A4IF(tid==0,15);
ATS_TT(6);
}



static unsigned long long ats_code_va(const void*fn){
CUfunction f=nullptr;
if(cudaGetFuncBySymbol(&f,fn)!=cudaSuccess||f==nullptr){(void)cudaGetLastError();return 0;}
void*pfn=nullptr;
cudaDriverEntryPointQueryResult q;
if(cudaGetDriverEntryPointByVersion("cuFuncGetModule",&pfn,11000,cudaEnableDefault,&q)!=cudaSuccess||pfn==nullptr||
q!=cudaDriverEntryPointSuccess){(void)cudaGetLastError();return 0;}
CUmodule m=nullptr;
if(reinterpret_cast<CUresult(*)(CUmodule*,CUfunction)>(pfn)(&m,f)!=CUDA_SUCCESS||m==nullptr)return 0;
const unsigned long long*w=reinterpret_cast<const unsigned long long*>(f);
if(w[4]!=reinterpret_cast<unsigned long long>(m))return 0;
const unsigned long long va=w[13];
if(va==0||(va&127ull)!=0||va<(1ull<<32)||va>=(1ull<<47))return 0;
if(va==reinterpret_cast<unsigned long long>(f)||va==reinterpret_cast<unsigned long long>(m))return 0;
cudaPointerAttributes at;
const cudaError_t e=cudaPointerGetAttributes(&at,reinterpret_cast<const void*>(va));
(void)cudaGetLastError();
if(e==cudaSuccess&&at.type!=cudaMemoryTypeUnregistered)return 0;
return va;
}

template<int C,int E>
static int64_t ats_launch(const SwP&p,int B,cudaStream_t stream,bool query){
using Cf=AtsCfg<C>;
auto kern=ats_kernel<C,E>;
static const unsigned long long code_va=ATS_CPF?ats_code_va(reinterpret_cast<const void*>(kern)):0ull;
const int ncta=C*p.Hkv*B;
const unsigned code_slice=ncta>0?(((64u<<10)+ncta-1)/ncta+127u)/128u*128u:0u;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv,B);
cfg.blockDim=dim3(SW_WTHREADS);
cfg.dynamicSmemBytes=Cf::SMEM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
if(query){
int ncl=-1;
cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);
if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}
return ncl;
}
cudaLaunchKernelEx(&cfg,kern,p,code_va,code_slice);
return 0;
}


#define SW_CFGS(X) \
X(0, 1, 1, 16, 2, 8, 0, 1, 0, 0) X(2, 1, 2, 8, 3, 8, 0, 1, 0, 0) X(22, 1, 1, 8, 2, 8, 0, 8, 0, 0) X(25, 1, 1, 4, 2, 8, 0, 8, 0, 0) \
X(30, 8, 1, 2, 1, 32, 0, 8, 1, 0) X(31, 8, 1, 3, 1, 32, 0, 8, 1, 0)

static int64_t sw_dispatch(const SwP&p,int B,cudaStream_t stream,int64_t cid,bool query,int ng=0){

if(cid==41){
if(ng)return p.early?sd_launch<8,1,4,1>(p,B,stream,query):sd_launch<8,0,4,1>(p,B,stream,query);
return p.early?sd_launch<8,1,4>(p,B,stream,query):sd_launch<8,0,4>(p,B,stream,query);
}
TORCH_CHECK(!(ng&&cid==63), "adsw: atsd cfg 63 has no AD_NOGATE variant");
if(cid==63)return p.early?sd_launch<7,1,4>(p,B,stream,query):sd_launch<7,0,4>(p,B,stream,query);
TORCH_CHECK(!(ng&&(cid==50||cid==51)), "adsw: att8s configs 50/51 have no AD_NOGATE variant");
switch(cid){
#define SW_CASE(id, L, HS, C, MINB, D, SMIN, LQ, W, G) case id: return sw_case<SW_NGOK(id), L, HS, C, MINB, D, SMIN, LQ, W, G>(p, B, stream, query, ng);
SW_CFGS(SW_CASE)
#undef SW_CASE
case 50:return p.early?ats_launch<2,1>(p,B,stream,query):ats_launch<2,0>(p,B,stream,query);
case 51:return p.early?ats_launch<3,1>(p,B,stream,query):ats_launch<3,0>(p,B,stream,query);
}
TORCH_CHECK(false, "adsw: unknown config id");
return 0;
}

static int sw_hs(int64_t cid){
if(cid==41||cid==63)return 2;
switch(cid){
#define SW_HS(id, L, HS, C, MINB, D, SMIN, LQ, W, G) case id: return HS;
SW_CFGS(SW_HS)
#undef SW_HS
}
return 1;
}

void adsw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,
int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t cid,
int64_t early,torch::Tensor ws,torch::Tensor wcnt,int64_t nogate){
SwP p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ws=ws.data_ptr<float>();
p.wcnt=reinterpret_cast<unsigned int*>(wcnt.data_ptr<int>());
int sh=0;
while((1LL<<sh)<page_size)sh++;
TORCH_CHECK((1LL<<sh)==page_size, "adsw: page_size must be a power of 2");
TORCH_CHECK(qkv.dim()==2&&qkv.stride(1)==1, "adsw: qkv rows must be unit-stride");
TORCH_CHECK(page_table.dim()==2&&page_table.stride(1)==1, "adsw: page_table rows must be unit-stride");
TORCH_CHECK(kc.is_contiguous()&&vc.is_contiguous(), "adsw: the caches must be contiguous");
TORCH_CHECK(cache_loc.is_contiguous()&&seq_lens.is_contiguous()&&out.is_contiguous(), "adsw: contiguous cache_loc, seq_lens, out");
TORCH_CHECK(kc.size(-1)==64&&kc.size(-2)==Hkv, "adsw: cache layout [pages, page_size, Hkv, 64]");
p.Hq=Hq;p.Hkv=Hkv;p.ps_shift=sh;p.window=window;p.max_pages=page_table.stride(0);
p.rs=qkv.stride(0);p.rope=rope;p.early=early?1:0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
TORCH_CHECK(Hkv%sw_hs(cid)==0, "adsw: Hkv must be a multiple of HS");
sw_dispatch(p,(int)B,at::cuda::getCurrentCUDAStream(),cid,false,nogate?1:0);
}

torch::Tensor adsw_trace(){
#if defined(A4_TRACE)
auto t=torch::empty({1024,128},torch::dtype(torch::kInt64));
cudaMemcpyFromSymbol(t.data_ptr(),a4_tr,sizeof(long long)*1024*128);
return t;
#elif defined(ATS_T2)
auto t=torch::empty({32,8},torch::dtype(torch::kInt64));
cudaMemcpyFromSymbol(t.data_ptr(),ats_t2,sizeof(long long)*32*8);
return t;
#elif defined(ATS_TRACE)
auto t=torch::empty({2048,16},torch::dtype(torch::kInt64));
cudaMemcpyFromSymbol(t.data_ptr(),ats_tr,sizeof(unsigned long long)*2048*16);
return t;
#elif defined(SWD_TRACE)
auto t=torch::empty({4096,32},torch::dtype(torch::kInt64));
cudaMemcpyFromSymbol(t.data_ptr(),swd_buf,sizeof(unsigned long long)*4096*32);
return t;
#elif defined(SW_TRACE) || defined(SW_WDBG) || defined(SW_TRACE2)
auto t=torch::empty({4096,10},torch::dtype(torch::kInt64));
cudaMemcpyFromSymbol(t.data_ptr(),sw_trace_buf,sizeof(unsigned long long)*4096*10);
return t;
#else
return torch::empty({0},torch::dtype(torch::kInt64));
#endif
}

int64_t adsw_max_clusters(int64_t Hkv,int64_t B,int64_t cid){
SwP p={};
p.Hkv=Hkv;
return sw_dispatch(p,(int)B,at::cuda::getCurrentCUDAStream(),cid,true);
}
"""
ADSW_CFGS = {0: (1, 1, 16), 2: (1, 2, 8), 22: (8, 1, 8), 25: (8, 1, 4), 30: (8, 1, 2), 31: (8, 1, 3), 41: (1, 2, 8), 50: (8, 1, 2), 51: (8, 1, 3), 63: (1, 2, 7)}
ATS_W8 = 1
ADSW_G = set()
ADSW_Q1_CFG = 41
ADSW_Q1S_CFG = 0
ADSW_Q1B_CFG = 63
ADSW_Q1B_LO = 17
ADSW_TS_CFG = 25
ADSW_EARLY = 0
def _adsw_wgmma_src():
 pass
 regs = ",".join(f"%{i}" for i in range(32))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(32))
 out = []
 for name, ins, tail, accarg, nd in (("wg_qk64", "m64n64k32.f32.e4m3.e4m3", "p, 1, 1", '"r"(acc)', 32),
 ("wg_qk128", "m64n128k32.f32.e4m3.e4m3", "p, 1, 1", '"r"(acc)', 64),
 ("wg_pv", "m64n64k16.f32.f16.f16", "p, 1, 1, 1", '"r"(1)', 32)):
  regs = ",".join(f"%{i}" for i in range(nd))
  outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
  sig = "int /*unused*/ = 1" if name == "wg_pv" else "int acc"
  out.append(f"__device__ __forceinline__ void {name}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, {sig}) {{\n"
 f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.{ins} {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, {tail};\\n}}\\n"\n'
 f"    : {outs}\n"
 f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), {accarg});\n}}\n')
 regs = ",".join(f"%{i}" for i in range(32))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(32))
 out.append("__device__ __forceinline__ void wg_qk64ss(float (&d)[32], uint64_t da, uint64_t db, int acc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %34, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {{{regs}}}, %32, %33, p, 1, 1;\\n}}\\n"\n'
 f"    : {outs}\n"
 '    : "l"(da), "l"(db), "r"(acc));\n}\n')
 return "".join(out)
ADSW_CUDA = ADSW_CUDA.replace("@@WGMMA@@", _adsw_wgmma_src())
_ADSW_EXT = None
def _adsw_ext():
 global _ADSW_EXT
 if _ADSW_EXT is None:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}.{minor}" + ("a" if major == 9 else "")
  saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
  os.environ["TORCH_CUDA_ARCH_LIST"] = arch
  flags = os.environ.get("ADSW_FLAGS", "")
  try:
   tag = hashlib.sha1((ADSW_CPP + ADSW_CUDA + flags).encode()).hexdigest()[:10]
   _ADSW_EXT = load_inline(name=f"adsw_{major}{minor}_{tag}", cpp_sources=ADSW_CPP, cuda_sources=ADSW_CUDA,
 functions=["adsw_forward", "adsw_max_clusters", "adsw_trace"],
 extra_cuda_cflags=["-O3", "-lineinfo"] + flags.split())
  finally:
   if saved is None:
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
   else:
    os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _ADSW_EXT
_ADSW_INV_FREQ = {}
def _adsw_inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in _ADSW_INV_FREQ:
  if theta:
   _ADSW_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   _ADSW_INV_FREQ[key] = torch.zeros(32, device=device)
 return _ADSW_INV_FREQ[key]
_ADSW_WS = {}
def _adsw_ws(dev, cid, B, L, hkv):
 pass
 if cid not in ADSW_G:
  key = (str(dev), 0, 0)
  if key not in _ADSW_WS:
   _ADSW_WS[key] = (torch.zeros(1, device=dev, dtype=torch.float32), torch.zeros(1, device=dev, dtype=torch.int32))
  return _ADSW_WS[key]
 _, hs, c = ADSW_CFGS[cid]
 zy = B * (8 if L == 8 else 1) * (hkv // hs)
 key = (str(dev), zy, c * hs * 8 * 68)
 if key not in _ADSW_WS:
  _ADSW_WS[key] = (torch.empty(zy * c * hs * 8 * 68, device=dev, dtype=torch.float32),
 torch.zeros(zy, device=dev, dtype=torch.int32))
 return _ADSW_WS[key]
def _adsw_early(cid):
 env = os.environ.get("ADSW_EARLY_FORCE", "")
 if env:
  return int(env)
 e = ADSW_EARLY
 return int(cid in e) if isinstance(e, (set, frozenset, list, tuple, dict)) else int(bool(e))
def _adsw_pick(B, L):
 env = os.environ.get(f"ADSW_CFG_{L}", "") or os.environ.get("ADSW_CFG", "")
 if env:
  return int(env)
 if L == 1:
  if ADSW_Q1B_LO <= B <= 32:
   return ADSW_Q1B_CFG
  return ADSW_Q1S_CFG if B <= 2 else ADSW_Q1_CFG
 if B <= 2:
  return ADSW_TS_CFG
 if ATS_W8:
  return 51 if B <= 19 else 50
 return 31 if B <= 19 else 30
def adsw_prefer(B, L):
 pass
 return True
def adsw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None,
 nogate=0):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 W = cfg["window"]
 assert cfg["head_dim"] == 64 and hq == 8 * hkv and L in (1, 8) and 0 < W <= 2048
 dev = qkv.device
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 cid = _adsw_pick(B, L)
 if nogate and cid in (50, 51):
  cid = 31
 if nogate and cid == 63:
  cid = 41
 assert ADSW_CFGS[cid][0] == L
 _adsw_ext().adsw_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, _adsw_inv_freq(theta, dev), out, B, L, hq, hkv, cfg["page_size"], W,
 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), cid,
 _adsw_early(cid), *_adsw_ws(dev, cid, B, L, hkv), int(nogate))
 return out
_FA3 = []
_NSM = {}
def _num_sms():
 d = torch.cuda.current_device()
 if d not in _NSM:
  _NSM[d] = torch.cuda.get_device_properties(d).multi_processor_count
 return _NSM[d]
def _path(L, cfg, max_pages=None):
 pass
 mode = os.environ.get("AD_PATH", "")
 if mode:
  return mode
 if cfg["window"] and cfg["batch"] <= 2 and ats_supported(cfg):
  return "ats"
 if cfg["window"] and adsw_prefer(cfg["batch"], L):
  return "adsw"
 if L == 1 and not cfg["window"] and cfg["batch"] == 1 and a1_supported(cfg, max_pages, _num_sms()):
  return "a1"
 if L == 1 and not cfg["window"] and cfg["batch"] >= 16 and adbw_supported(cfg):
  return "adbw"
 if L == 8 and not cfg["window"] and cfg["batch"] == 1 and a8_supported(cfg, max_pages, _num_sms()):
  return "a8"
 if L == 8 and not cfg["window"] and att8_supported(cfg):
  return "att8"
 if L == 8 and not cfg["window"] and adq8x_supported(cfg):
  return "adq8x"
 if L == 8 and cfg["window"]:
  return "fa3"
 return "ours"
def _fa3_path(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out):
 pass
 if not _FA3:
  from sgl_kernel.flash_attn import flash_attn_with_kvcache
  _FA3.append(flash_attn_with_kvcache)
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 T = B * L
 dev = qkv.device
 key = ("fa3", str(dev), B, L, hq, hkv)
 sc = _SCRATCH.get(key)
 if sc is None:
  sc = _SCRATCH[key] = (torch.empty((T, hq, 64), dtype=torch.float8_e4m3fn, device=dev),
 torch.empty(B, dtype=torch.int32, device=dev),
 torch.arange(0, T + 1, L, dtype=torch.int32, device=dev),
 torch.empty((T, hq, 64), dtype=torch.bfloat16, device=dev))
 q8, cs, cu, fo = sc
 qkv2 = qkv.reshape(T, -1)
 theta = cfg["rope_theta"]
 ext = _ext()
 ext.prep_forward(qkv2, cache_loc, k_cache, v_cache, k_scale, v_scale, seq_lens, _inv_freq(theta, dev), q8, cs,
 B, L, hq, hkv, 1 if theta else 0)
 window = cfg["window"]
 kw = {}
 if os.environ.get("AD_DESC", "auto") == "always" or cfg.get("kv_scale", None) != 1.0:
  kw = dict(k_descale=k_scale.reshape(1, 1).expand(B, hkv), v_descale=v_scale.reshape(1, 1).expand(B, hkv))
 ns = int(os.environ.get("AD_NS", "0"))
 pk = os.environ.get("AD_PACK", "")
 if pk:
  kw["pack_gqa"] = pk == "1"
 if os.environ.get("AD_QB", "1") == "1":
  qarg = dict(q=q8.view(B, L, hq, 64))
 else:
  qarg = dict(q=q8, cu_seqlens_q=cu, max_seqlen_q=L)
 o = _FA3[0](k_cache=k_cache, v_cache=v_cache, page_table=page_table, cache_seqlens=cs,
 softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
 window_size=(window - 1, 0) if window else (-1, -1), num_splits=ns,
 out=fo.view(B, L, hq, 64) if "cu_seqlens_q" not in qarg else fo, **qarg, **kw)
 if isinstance(o, tuple):
  o = o[0]
 if out is None:
  out = torch.empty((T, hq * 64), dtype=torch.bfloat16, device=dev)
 ext.epi_forward(o.contiguous(), qkv2, out, T, hq, hkv)
 return out
def gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert cfg["head_dim"] == 64 and hq == 8 * hkv and hkv % 2 == 0
 T = B * L
 qkv = qkv.reshape(T, -1)
 if qkv.stride(1) != 1 or qkv.stride(0) != qkv.size(1):
  qkv = qkv.contiguous()
 if not page_table.is_contiguous():
  page_table = page_table.contiguous()
 if not cache_loc.is_contiguous():
  cache_loc = cache_loc.contiguous()
 if not seq_lens.is_contiguous():
  seq_lens = seq_lens.contiguous()
 assert k_cache.is_contiguous() and v_cache.is_contiguous(), "k_cache / v_cache must be contiguous (written in place)"
 if out is not None and not (out.is_contiguous() and out.numel() == T * hq * 64):
  res = gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg)
  out.copy_(res.view(out.shape))
  return out
 ng = 1 if (AD_NOGATE and T <= 32) else 0
 path = _path(L, cfg, page_table.shape[1])
 if path == "ats" and ng:
  path = "adsw"
 if path == "a8" and ng:
  path = "adq8x"
 if path == "a1" and ng:
  path = "ours"
 if path == "fa3":
  assert not ng, "AD_NOGATE: the FA3 fallback has no no-gate mode"
  return _fa3_path(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out)
 if path == "ats":
  return ats_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out)
 if path == "a1":
  return a1_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out)
 if path == "a8":
  return a8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out)
 if path == "att8":
  return att8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out)
 if path == "adq8x":
  return adq8x_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out, nogate=ng)
 if path == "adbw8":
  return adbw8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out)
 if path == "adbw":
  return adbw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out, nogate=ng)
 if path == "adsw":
  return adsw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out, nogate=ng)
 dev = qkv.device
 G = _num_ctas(dev, L)
 key = (str(dev), B, L, hq, hkv)
 sc = _SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.empty((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  sc = _SCRATCH[key] = (part, lse, nslots)
 part, lse, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 _ext().attn_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 _inv_freq(theta, dev), part, lse, out, B, L, hq, hkv, cfg["page_size"], cfg["window"],
 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), G, MINCH, nslots, ng)
 return out
_BUILT = []
def _build_all():
 pass
 if _BUILT:
  return
 import concurrent.futures
 fns = list(dict.fromkeys([_ext, _adsw_ext, _adbw_ext, _adq8x_ext, _a1_ext, _at8_ext, _a8_ext, _ats_ext]))
 try:
  workers = int(os.environ.get("AD_BUILD_WORKERS", "0"))
 except ValueError:
  workers = 0
 if workers <= 0:
  workers = min(5, os.cpu_count() or 1)
 major, minor = torch.cuda.get_device_capability()
 saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
 os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")
 try:
  if workers == 1:
   for fn in fns:
    fn()
  else:
   with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    for fut in [ex.submit(fn) for fn in fns]:
     fut.result()
 finally:
  if saved is None:
   os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
  else:
   os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 _BUILT.append(True)
def kernel_fn(data: Inputs) -> torch.Tensor:
 _build_all()
 cfg = data["config"]
 out = gated_attention_decode(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
 data["v_scale"], data["page_table"], data["seq_lens"], cfg)
 return out.view(cfg["batch"], cfg["q_len"], cfg["num_q_heads"] * 64)
def _r8_wgmma_src():
 out = []
 regs = ",".join(f"%{i}" for i in range(64))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(64))
 out.append(
 "R8_DEV void r8_qk128(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int acc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %69, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {{{regs}}}, {{%64,%65,%66,%67}}, %68, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'
 "}\n")
 regs = ",".join(f"%{i}" for i in range(36))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(36))
 out.append(
 "R8_DEV void r8_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 return "".join(out)
_R8_CPP = r"""
#include <torch/extension.h>
void r8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor nks,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t dbg,
torch::Tensor trace);
void r8_stamps(torch::Tensor out);
"""
_R8_MAIN = r"""
#ifndef R8_FLG
#define R8_FLG 1
#endif
#ifndef R8_QSPLIT
#define R8_QSPLIT 0
#endif
#define R8_QW (R8_QSPLIT ? 16 : 8)
__device__ int r8_ep[4];
__device__ int r8_fl[2048];
#ifdef R8_ST
__device__ long long r8_st[4096];
#define R8_STAMP(i) do { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); r8_st[i] = t_; } while (0)
#else
#define R8_STAMP(i) do {} while (0)
#endif
#if R8_QSPLIT
R8_DEV uint32_t r8_qlo(uint32_t pk,float x0,float x1,float x2,float x3){
uint32_t h01,h23;
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(h01), "=r"(h23): "r"(pk));
const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));
return r8_f2_e4m3x2(x0-f01.x,x1-f01.y)|(r8_f2_e4m3x2(x2-f23.x,x3-f23.y)<<16);
}
#endif




R8_DEV int r8_A(int W,int c,int G){return(int)(((long long)W*c+G-1)/G);}
R8_DEV void r8_trange(int wb,int ntb,int pen16,int A0,int A1,int&ti0,int&ti1){
const int a=A0-(wb+pen16+8),e=A1-(wb+pen16+8);
ti0=min(ntb,a<=0?0:(a+15)>>4);
ti1=min(ntb,e<=0?0:(e+15)>>4);
}
R8_DEV int r8_nt(int seq){return(seq+127)>>7;}


R8_DEV void r8_prefix(const R8Params&p,int*woff,int*sseq,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
const int seq=b<p.B?p.seq_lens[b]:0;
const int nw=b<p.B?p.pen16+16*r8_nt(seq):0;
int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B){woff[b]=carry+x-nw;sseq[b]=seq;}
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)woff[p.B]=carry;
}


struct R8Cur{int b,ti,ti1,seq;};
R8_DEV int r8_lds(const int*a){int v;asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v): "r"(r8_su32(a)));return v;}
R8_DEV void r8_cur_fix(R8Cur&c,int bend,const int*woff,const int*sseq,int pen16,int A0,int A1){
while(c.b<bend&&c.ti>=c.ti1){
c.b++;
if(c.b<bend){
c.seq=r8_lds(sseq+c.b);
int t0,t1;
r8_trange(r8_lds(woff+c.b),r8_nt(c.seq),pen16,A0,A1,t0,t1);
c.ti=t0;c.ti1=t1;
}
}
}

template<int STG,int NVT,int PREG,int CREG,int DBG>
#ifndef R8_MAINLB
#define R8_MAINLB __launch_bounds__(512, 1)
#endif
__global__ void R8_MAINLB r8_main(R8Params p){
constexpr int TT=128;
constexpr int SLOT=TT*256;
constexpr int VTH=72*128;
constexpr int VTB=2*VTH;
constexpr int NQS=R8_NQS;
extern __shared__ uint8_t r8_smem_raw[];
uint8_t*smem=r8_smem_raw+((1024u-(r8_su32(r8_smem_raw)&1023u))&1023u);
uint8_t*vt=smem+STG*SLOT;
uint32_t*qfr=(uint32_t*)(vt+NVT*VTB);
uint64_t*bars=(uint64_t*)(qfr+NQS*R8_QW*256);
int*woff=(int*)(bars+2*STG+2*NVT);
int*sseq=woff+(p.B+1);
int*rowbuf=sseq+p.B;
const uint32_t land0=r8_su32(bars),empty0=land0+8*STG,vfull0=empty0+8*STG,vte0=vfull0+8*NVT;
const uint32_t ring0=r8_su32(smem),vt0=r8_su32(vt);

const int fe=*(volatile int*)(r8_ep+1)+1;
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int hg=blockIdx.y,w=blockIdx.x;
if(tid==0)R8_STAMP(hg*p.G+w);
if(warp==0)r8_prefix(p,woff,sseq,lane);


for(int i=tid*16;i<NVT*2*1024;i+=512*16){
uint8_t*d=vt+(i>>11)*VTB+((i>>10)&1)*VTH+64*128+(i&1023);
*reinterpret_cast<uint4*>(d)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);
}
r8_fence_async();
if(tid==32){
for(int s=0;s<STG;s++){r8_mbar_init(land0+8*s,132);r8_mbar_init(empty0+8*s,12);}
for(int s=0;s<NVT;s++){r8_mbar_init(vfull0+8*s,4);r8_mbar_init(vte0+8*s,8);}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
const int W=woff[p.B];
const int A0=r8_A(W,w,p.G),A1=r8_A(W,w+1,p.G);
int blo=0;
{
int lo=0,hi=p.B-1;
while(lo<hi){const int mid=(lo+hi)>>1;if(woff[mid+1]>A0)hi=mid;else lo=mid+1;}
blo=lo;
}
int bend=blo;
while(bend<p.B&&woff[bend]+p.pen16+8<A1)bend++;
int ntiles=0;
for(int b=blo;b<bend;b++){
int t0,t1;
r8_trange(woff[b],r8_nt(sseq[b]),p.pen16,A0,A1,t0,t1);
ntiles+=t1-t0;
}
if(__all_sync(0xffffffffu,ntiles==0)){
#if R8_FLG
if(tid==0)asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(r8_fl+hg*p.G+w), "r"(fe): "memory");
#endif
r8_pdl_wait();
return;
}

if(__all_sync(0xffffffffu,warp<4)){
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PREG));


const int sub=lane&7,r4=lane>>3,q0=32*warp;
const uint32_t koff=hg*128+sub*16;
const int Hkv64=p.Hkv*64;
#define R8_ROWL (r8_su32(rowbuf) + (q0 + lane) * 4)
auto clamp_pos=[&](const R8Cur&cc)->int{return max(0,min(cc.ti*TT+q0+lane,cc.seq-1));};
auto prefetch_row=[&](const R8Cur&cc,int k){
const int pos=clamp_pos(cc);
const int*src=p.page_table+(long long)min(cc.b,p.B-1)*p.max_pages+(p.ps==1?pos:pos/p.ps);
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(R8_ROWL+(k&3)*512), "l"(src): "memory");
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
R8Cur gc;
gc.b=blo-1;gc.ti=0;gc.ti1=0;gc.seq=1;
r8_cur_fix(gc,bend,woff,sseq,p.pen16,A0,A1);
R8Cur pc=gc;
#pragma unroll 1
for(int k=0;k<4;k++){prefetch_row(pc,k);pc.ti++;r8_cur_fix(pc,bend,woff,sseq,p.pen16,A0,A1);}
for(int gti=0;gti<ntiles;gti++){
const int slot=gti%STG;
if(gti>=STG)r8_wait_h(empty0+8*slot,((gti/STG)-1)&1);
#ifdef R8_PACE1
if(gti==1)asm volatile("nanosleep.u32 %0;" ::"n"(R8_PACE1));
#endif
const uint32_t kd=ring0+slot*SLOT,ldl=land0+8*slot;
int rA;
{
asm volatile("cp.async.wait_group 3;\n" ::: "memory");
uint32_t e;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(e): "r"(R8_ROWL+(gti&3)*512): "memory");
rA=p.ps==1?(int)e:(int)e*p.ps+clamp_pos(gc)%p.ps;
}
const int ngather=gc.seq-gc.ti*TT;
uint32_t lb0,lb1;
asm volatile("mov.b32 %0, %1;" : "=r"(lb0): "r"((uint32_t)((q0+r4)*128+((sub^r4)<<4))));
asm volatile("mov.b32 %0, %1;" : "=r"(lb1): "r"((uint32_t)((q0+r4)*128+((sub^(r4+4))<<4))));
const uint32_t kb0=kd+lb0,kb1=kd+lb1;
if(ngather>=q0+32){
#pragma unroll
for(int it=0;it<8;it++){
const int row=__shfl_sync(~0u,rA,it*4+r4);
const size_t ro=(size_t)(uint32_t)row*(uint32_t)Hkv64+koff;
const uint32_t dk=(it&1?kb1:kb0)+it*512;
r8_cp16f<DBG>(dk,p.kc+ro);
r8_cp16f<DBG>(dk+TT*128,p.vc+ro);
}
}else{
#pragma unroll
for(int it=0;it<8;it++){
const int tok=q0+it*4+r4;
const int row=__shfl_sync(~0u,rA,it*4+r4);
const size_t ro=(size_t)(uint32_t)row*(uint32_t)Hkv64+koff;
const int n=(tok<ngather&&!(DBG&1))?16:0;
const uint32_t dk=(it&1?kb1:kb0)+it*512;
r8_cp16(dk,p.kc+ro,n);
r8_cp16(dk+TT*128,p.vc+ro,n);
}
}
r8_cp_arrive(ldl);
__syncwarp();
if(lane==0)r8_mbar_arrive(ldl);
prefetch_row(pc,gti);
pc.ti++;r8_cur_fix(pc,bend,woff,sseq,p.pen16,A0,A1);
gc.ti++;r8_cur_fix(gc,bend,woff,sseq,p.pen16,A0,A1);
}
}else if(__all_sync(0xffffffffu,warp>=12)){


asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(R8_TREG));
const int tw=warp-12,th=tw>>1;
const int qm=lane>>3,rr=lane&7;
const int dsel=((qm&1)==0)?(rr<4?2*rr:2*rr+1):(rr<4?2*rr+1:2*rr);
const uint32_t selA=(lane>>2)<4?0x6420u:0x7531u,selB=selA^0x1111u;
for(int gt=0;gt<ntiles;gt++){
const int slot=gt%STG,vb=gt%NVT;
r8_wait_h(land0+8*slot,(gt/STG)&1);
if(gt>=NVT)r8_wait_h(vte0+8*vb,((gt/NVT)-1)&1);
if constexpr((DBG&2)==0){
uint32_t wv[2][4][4];
#pragma unroll
for(int db=0;db<2;db++){
const int wl=2*(tw&1)+db;
const uint32_t la=ring0+slot*SLOT+TT*128+lane*128+((((th*4+wl)^(lane&7)))<<4);
#pragma unroll
for(int kb=0;kb<4;kb++)r8_ldsm_t4(la+kb*4096,wv[db][kb][0],wv[db][kb][1],wv[db][kb][2],wv[db][kb][3]);
}
#pragma unroll
for(int db=0;db<2;db++){
const int wl=2*(tw&1)+db;
const uint32_t sa=vt0+vb*VTB+th*VTH+wl*2048+dsel*128+(((qm>>1)^(dsel&7))<<4);
#pragma unroll
for(int kb=0;kb<4;kb++)
r8_stsm4(sa^(kb<<5),__byte_perm(wv[db][kb][0],wv[db][kb][1],selA),__byte_perm(wv[db][kb][0],wv[db][kb][1],selB),
__byte_perm(wv[db][kb][2],wv[db][kb][3],selA),__byte_perm(wv[db][kb][2],wv[db][kb][3],selB));
}
}
r8_fence_async();
__syncwarp();
if(lane==0){r8_mbar_arrive(empty0+8*slot);r8_mbar_arrive(vfull0+8*vb);}
}
}else{

asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CREG));
const int h=(int)__reduce_max_sync(0xffffffffu,(unsigned)((warp-4)>>2)),wl=(warp-4)&3;
const int blou=(int)__reduce_max_sync(0xffffffffu,(unsigned)(blo)),bendu=(int)__reduce_max_sync(0xffffffffu,(unsigned)(bend));
const int g=lane>>2,t=lane&3;
const int ct=tid-128;
r8_pdl_wait();
asm volatile("griddepcontrol.launch_dependents;");
const float scale2=p.scale2*(*p.k_scale);
const float sc2c=scale2;
int gt=0;
uint32_t pa[4][4];
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;
float s[64];
if constexpr((DBG&2)!=0){
for(int i=0;i<ntiles;i++){
r8_wait_h(vfull0+8*(i%NVT),(i/NVT)&1);
__syncwarp();
if(lane==0){r8_mbar_arrive(empty0+8*(i%STG));r8_mbar_arrive(vte0+8*(i%NVT));}
}
return;
}
int kseg=0;
for(int b=blou;b<bendu;b++){
const int seq=sseq[b];
int ti0,ti1;
r8_trange(woff[b],r8_nt(seq),p.pen16,A0,A1,ti0,ti1);
if(__all_sync(0xffffffffu,ti0>=ti1))continue;
if(kseg%NQS==0){


static_assert(NQS==1||NQS==2, "NQS");
int qb[2]={b,b};
for(int bb=b+1;NQS>1&&bb<bend;bb++){
int u0,u1;
r8_trange(woff[bb],r8_nt(sseq[bb]),p.pen16,A0,A1,u0,u1);
if(u0<u1){qb[1]=bb;break;}
}
uint2 raw[NQS][2][4];
const int qh=hg*16+h*8+g;
#pragma unroll
for(int j=0;j<NQS;j++)
#pragma unroll
for(int rr=0;rr<2;rr++){
const __nv_bfloat16*src=p.qkv+(long long)(qb[j]*R8_L+2*wl+rr)*p.rs+qh*64+4*t;
#pragma unroll
for(int q4=0;q4<4;q4++)raw[j][rr][q4]=*reinterpret_cast<const uint2*>(src+16*q4);
}
#pragma unroll
for(int j=0;j<NQS;j++){
const int seqj=sseq[qb[j]];
#pragma unroll
for(int rr=0;rr<2;rr++){
const int tok=2*wl+rr;
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw[j][rr][q4].x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw[j][rr][q4].y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+R8_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;
if(p.rope){
const float fp=(float)(seqj+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){
const int d=16*q4+4*t+2*pr;
float sn,cs;
r8_sincos(fp,p.inv_freq[d>>1],&sn,&cs);
const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];
x[4*q4+2*pr]=a0*cs-a1*sn;
x[4*q4+2*pr+1]=a0*sn+a1*cs;
}
}
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=r8_f2_e4m3x2(x[4*q4],x[4*q4+1])|(r8_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);

uint32_t*qs=qfr+j*R8_QW*256+ct;
qs[(0*4+rr)*256]=pk[0];qs[(0*4+2+rr)*256]=pk[1];
qs[(1*4+rr)*256]=pk[2];qs[(1*4+2+rr)*256]=pk[3];
#if R8_QSPLIT
{
uint32_t pl[4];
#pragma unroll
for(int q4=0;q4<4;q4++)pl[q4]=r8_qlo(pk[q4],x[4*q4],x[4*q4+1],x[4*q4+2],x[4*q4+3]);
qs[(8+rr)*256]=pl[0];qs[(8+2+rr)*256]=pl[1];
qs[(12+rr)*256]=pl[2];qs[(12+2+rr)*256]=pl[3];
}
#endif
}
}
}
uint32_t qa[2][4];
#if R8_QSPLIT
uint32_t ql[2][4];
#endif
{
const uint32_t*qs=qfr+(kseg%NQS)*R8_QW*256+ct;
#pragma unroll
for(int i=0;i<8;i++)qa[i>>2][i&3]=qs[i*256];
#if R8_QSPLIT
#pragma unroll
for(int i=0;i<8;i++)ql[i>>2][i&3]=qs[(8+i)*256];
#endif
}
kseg++;
const int sg0=ti0*TT;
const int nt=(int)__reduce_max_sync(0xffffffffu,(unsigned)(ti1-ti0));
const int hi=seq-1;
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f,of0=0.f,of1=0.f,mx0=0.f,mx1=0.f;
auto mask_tile=[&](int ti){
const int tbase=sg0+ti*TT;
if(tbase+TT-1>hi){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
if(kp>hi)s[4*j+e]=-INFINITY;
}
}
};
auto local_max_nomask=[&](){
float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){
ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));
mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));
}
mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]))*sc2c;
mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]))*sc2c;
};
auto bump_max=[&](float&c0,float&c1){
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float mn0=fmaxf(mx0,m0),mn1=fmaxf(mx1,m1);
c0=r8_ex2(m0-mn0);c1=r8_ex2(m1-mn1);
m0=mn0;m1=mn1;
of0=R8_OFF-mn0;of1=R8_OFF-mn1;
};

{
const int slot=gt%STG;
r8_wait_h(vfull0+8*(gt%NVT),(gt/NVT)&1);
r8_wg_fence();
const uint64_t kdesc=r8_desc(ring0+slot*SLOT+h*64);
r8_qk128(s,qa[0],kdesc,0);
r8_qk128(s,qa[1],kdesc+2,1);
#if R8_QSPLIT
r8_qk128(s,ql[0],kdesc,1);
r8_qk128(s,ql[1],kdesc+2,1);
#endif
r8_wg_commit();
r8_wg_wait<0>();
r8_pin(s);
__syncwarp();
if(lane==0)r8_mbar_arrive(empty0+8*slot);
float c0,c1;
mask_tile(0);
local_max_nomask();
bump_max(c0,c1);
}
auto exps=[&](float sc2){
#pragma unroll
for(int ks=0;ks<4;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
pp[q]=r8_ex2(fmaf(s[4*j+e],sc2,(e<2)?of0:of1));
}
pa[ks][0]=r8_f2_e4m3x2(pp[0],pp[1])|(r8_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=r8_f2_e4m3x2(pp[2],pp[3])|(r8_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=r8_f2_e4m3x2(pp[8],pp[9])|(r8_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=r8_f2_e4m3x2(pp[10],pp[11])|(r8_f2_e4m3x2(pp[14],pp[15])<<16);
}
};
for(int ti=0;ti<nt;ti++,gt++){
const float sc2=sc2c;
const bool nx=ti+1<nt;
const int vj=gt%NVT,slotn=(gt+1)%STG;
bool bump;
{
if(ti>0)mask_tile(ti);
exps(sc2);

uint32_t sat=0;
#pragma unroll
for(int ks=0;ks<4;ks++)
#pragma unroll
for(int r=0;r<4;r++)sat|=pa[ks][r]+0x04040404u;
bump=__any_sync(~0u,(sat&0x80808080u)!=0u);
}
if(bump){
float c0,c1;
local_max_nomask();
bump_max(c0,c1);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
exps(sc2);
}


#if R8_QSPLIT

const uint64_t vdesc=r8_desc(vt0+vj*VTB+h*VTH);
r8_pin(o);
r8_wg_fence();
#pragma unroll
for(int ks=0;ks<4;ks++)r8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
r8_wg_commit();
if(nx)r8_wait_h(vfull0+8*((gt+1)%NVT),((gt+1)/NVT)&1);
const uint64_t kdesc=r8_desc(nx?ring0+slotn*SLOT+h*64:vt0+vj*VTB);
r8_wg_fence();
r8_qk128(s,qa[0],kdesc,0);
r8_qk128(s,qa[1],kdesc+2,1);
r8_qk128(s,ql[0],kdesc,1);
r8_qk128(s,ql[1],kdesc+2,1);
r8_wg_commit();
r8_wg_wait<1>();
r8_pin(o);
r8_pinpa(pa);
__syncwarp();
if(lane==0)r8_mbar_arrive(vte0+8*vj);
r8_wg_wait<0>();
r8_pin(s);
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int jq=0;jq<4;jq++)asm volatile("" : "+r"(ql[i][jq])::"memory");
__syncwarp();
if(lane==0&&nx)r8_mbar_arrive(empty0+8*slotn);
}
#else
if(nx)r8_wait_h(vfull0+8*((gt+1)%NVT),((gt+1)/NVT)&1);
const uint64_t kdesc=r8_desc(nx?ring0+slotn*SLOT+h*64:vt0+vj*VTB);
const uint64_t vdesc=r8_desc(vt0+vj*VTB+h*VTH);
r8_pin(o);
r8_wg_fence();
r8_qk128(s,qa[0],kdesc,0);
r8_qk128(s,qa[1],kdesc+2,1);
#pragma unroll
for(int ks=0;ks<4;ks++)r8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
r8_wg_commit();
r8_wg_wait<0>();
r8_pin(s);
r8_pin(o);
r8_pinpa(pa);
__syncwarp();
if(lane==0){r8_mbar_arrive(vte0+8*vj);if(nx)r8_mbar_arrive(empty0+8*slotn);}
}
#endif

const int tA=2*wl,tB=2*wl+1;
const float l0=o[32],l1=o[34];
const float inv0=l0>0.f?1.f/l0:0.f,inv1=l1>0.f?1.f/l1:0.f;
const int slotp=w+b;
const long long prA=((long long)(hg*p.nslots+slotp)*R8_L+tA)*16+h*8+g;
const long long prB=((long long)(hg*p.nslots+slotp)*R8_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);
*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);
}
if(t==0){
p.lse[prA]=l0>0.f?m0+__log2f(l0)-R8_OFF:-INFINITY;
p.lse[prB]=l1>0.f?m1+__log2f(l1)-R8_OFF:-INFINITY;
}
}
#if R8_FLG

__threadfence();
r8_bar(5,256);
if(tid==128)asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(r8_fl+hg*p.G+w), "r"(fe): "memory");
#endif
if(tid==128)R8_STAMP(1024+hg*p.G+w);
}
}

R8_DEV float r8_e4m3f(uint32_t byte2){
uint32_t hh;asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hh): "h"((unsigned short)byte2));
return __half2float(__ushort_as_half((unsigned short)(hh&0xffffu)));
}








#ifndef R8_CK
#define R8_CK 16
#endif
#ifndef R8_CMINB
#define R8_CMINB 1
#endif
#ifndef R8_CKV
#define R8_CKV 1
#endif
__global__ void __launch_bounds__(256*R8_CKV,R8_CMINB)r8_comb(R8Params p){
constexpr int CK=R8_CK;
asm volatile("griddepcontrol.launch_dependents;");
__shared__ float kns[R8_CKV][R8_L][64],vns[R8_CKV][R8_L][64];
__shared__ int red[3][8*R8_CKV];
__shared__ int s_b0;
const int tid=threadIdx.x,lane=tid&31,wp=(tid>>5)&7,wq=tid>>5;
const int tkn=R8_CKV==2?blockIdx.x:blockIdx.x>>1,kl=R8_CKV==2?tid>>8:blockIdx.x&1,hg=blockIdx.y;
float(*kn)[64]=kns[R8_CKV==2?kl:0];
float(*vn)[64]=vns[R8_CKV==2?kl:0];
#if R8_FLG
if(tid==0){
const int b0=*(volatile int*)(r8_ep+1);
s_b0=b0;
if(atomicAdd(r8_ep+2,1)==(int)(gridDim.x*gridDim.y)-1){r8_ep[2]=0;__threadfence();*(volatile int*)(r8_ep+1)=b0+1;}
}
#endif
const int b=tkn/R8_L,tok=tkn%R8_L;
const int h16=kl*8+wp,head=hg*16+h16,kvh=hg*2+kl;

{
int sl=0,sle=0,sa=0;
for(int bb=tid;bb<p.B;bb+=256*R8_CKV){
const int wv=p.pen16+16*r8_nt(p.seq_lens[bb]);
sa+=wv;if(bb<b)sl+=wv;if(bb<=b)sle+=wv;
}
#pragma unroll
for(int o=16;o>0;o>>=1){
sl+=__shfl_xor_sync(~0u,sl,o);sle+=__shfl_xor_sync(~0u,sle,o);sa+=__shfl_xor_sync(~0u,sa,o);
}
if(lane==0){red[0][wq]=sl;red[1][wq]=sle;red[2][wq]=sa;}
}
const int seq=p.seq_lens[b];
const long long crow=p.cache_loc[b*R8_L+wp];
const __nv_bfloat16*row=p.qkv+(long long)(b*R8_L+wp)*p.rs;
const uint32_t kraw=*reinterpret_cast<const uint32_t*>(row+(p.Hq+kvh)*64+2*lane);
const uint32_t vraw=*reinterpret_cast<const uint32_t*>(row+(p.Hq+p.Hkv+kvh)*64+2*lane);
const __nv_bfloat16*trow=p.qkv+(long long)tkn*p.rs;
const uint32_t qraw=*reinterpret_cast<const uint32_t*>(trow+head*64+2*lane);
const uint32_t graw=*reinterpret_cast<const uint32_t*>(trow+(p.Hq+2*p.Hkv)*64+head*64+2*lane);
const float ksc_inv=1.f/ *p.k_scale,vsc_inv=1.f/ *p.v_scale;
const float if0=p.inv_freq[lane];
{
const __nv_bfloat162 a=*reinterpret_cast<const __nv_bfloat162*>(&kraw);
const __nv_bfloat162 c=*reinterpret_cast<const __nv_bfloat162*>(&vraw);
float x0=__low2float(a),x1=__high2float(a);
float ss=x0*x0+x1*x1;
#pragma unroll
for(int o=1;o<32;o<<=1)ss+=__shfl_xor_sync(~0u,ss,o);
const float rn=rsqrtf(ss*(1.f/64.f)+R8_EPS);
x0*=rn;x1*=rn;
if(p.rope){
float sn,cs;
r8_sincos((float)(seq+wp),if0,&sn,&cs);
const float a0=x0,a1=x1;
x0=a0*cs-a1*sn;x1=a0*sn+a1*cs;
}
const uint32_t kp=r8_f2_e4m3x2(x0*ksc_inv,x1*ksc_inv);
const uint32_t vp=r8_f2_e4m3x2(__low2float(c)*vsc_inv,__high2float(c)*vsc_inv);
kn[wp][2*lane]=r8_e4m3f(kp);kn[wp][2*lane+1]=r8_e4m3f(kp>>8);
vn[wp][2*lane]=r8_e4m3f(vp);vn[wp][2*lane+1]=r8_e4m3f(vp>>8);
if(wp==tok){
*reinterpret_cast<unsigned short*>(p.kc+crow*(p.Hkv*64)+kvh*64+2*lane)=(unsigned short)kp;
*reinterpret_cast<unsigned short*>(p.vc+crow*(p.Hkv*64)+kvh*64+2*lane)=(unsigned short)vp;
}
}
float q0,q1;
{
const __nv_bfloat162 a=*reinterpret_cast<const __nv_bfloat162*>(&qraw);
q0=__low2float(a);q1=__high2float(a);
float ss=q0*q0+q1*q1;
#pragma unroll
for(int o=1;o<32;o<<=1)ss+=__shfl_xor_sync(~0u,ss,o);
const float rn=rsqrtf(ss*(1.f/64.f)+R8_EPS);
q0*=rn;q1*=rn;
if(p.rope){
float sn,cs;
r8_sincos((float)(seq+tok),if0,&sn,&cs);
const float a0=q0,a1=q1;
q0=a0*cs-a1*sn;q1=a0*sn+a1*cs;
}
const uint32_t qp=r8_f2_e4m3x2(q0,q1);
q0=r8_e4m3f(qp);q1=r8_e4m3f(qp>>8);
}
__syncthreads();
int wb=0,wb1=0,W=0;
#pragma unroll
for(int i=0;i<8*R8_CKV;i++){wb+=red[0][i];wb1+=red[1][i];W+=red[2][i];}
const float scale2=p.scale2*(*p.k_scale);
float mn=-INFINITY,xs[R8_L];
#pragma unroll
for(int j=0;j<R8_L;j++){
float d=q0*kn[j][2*lane]+q1*kn[j][2*lane+1];
#pragma unroll
for(int o=1;o<32;o<<=1)d+=__shfl_xor_sync(~0u,d,o);
xs[j]=j<=tok?d*scale2:-INFINITY;
mn=fmaxf(mn,xs[j]);
}
float ln_=0.f,on0=0.f,on1=0.f;
#pragma unroll
for(int j=0;j<R8_L;j++){
const float e=xs[j]>-INFINITY?r8_ex2(xs[j]-mn):0.f;
ln_+=e;on0+=e*vn[j][2*lane];on1+=e*vn[j][2*lane+1];
}

const int ntb=r8_nt(seq);
int clo=0,np=0;
if(ntb>0){
clo=(int)((long long)(wb+p.pen16+8)*p.G/W);
const int chi=(int)((long long)(wb1-8)*p.G/W);
np=chi-clo+1;
}
const float gs0=1.f/(1.f+__expf(-__low2float(*reinterpret_cast<const __nv_bfloat162*>(&graw))));
const float gs1=1.f/(1.f+__expf(-__high2float(*reinterpret_cast<const __nv_bfloat162*>(&graw))));
const long long rstride=(long long)R8_L*16;
const long long rbase=((long long)(hg*p.nslots+clo+b)*R8_L+tok)*16+h16;
#if R8_FLG

if(tid<np){
const int*fp=r8_fl+hg*p.G+clo+tid;
const int need=s_b0+1;
int v;
for(;;){asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v): "l"(fp): "memory");if(v-need>=0)break;__nanosleep(32);}
}
__syncthreads();
#else
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
float m=mn,acc0=on0,acc1=on1,l=ln_;
for(int k0=0;k0<np;k0+=CK){

float lv=-INFINITY;
{
const int k=k0+lane;
if(lane<CK&&k<np){
const int c=clo+k;
int u0,u1;
r8_trange(wb,ntb,p.pen16,r8_A(W,c,p.G),r8_A(W,c+1,p.G),u0,u1);
if(u0<u1)lv=p.lse[rbase+k*rstride];
}
}
float2 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int kk=min(k0+k,np-1);
pv[k]=*reinterpret_cast<const float2*>(p.part+(rbase+kk*rstride)*64+2*lane);
}
float mx=lv;
#pragma unroll
for(int o=1;o<32;o<<=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,o));
const float mm=fmaxf(m,mx);
const float f=r8_ex2(m-mm);
const float wk=lv>-INFINITY?r8_ex2(lv-mm):0.f;
acc0*=f;acc1*=f;l*=f;m=mm;
#pragma unroll
for(int k=0;k<CK;k++){
const float wkk=__shfl_sync(~0u,wk,k);
acc0+=pv[k].x*wkk;acc1+=pv[k].y*wkk;l+=wkk;
}
}
const float sc=*p.v_scale/l;
acc0*=sc;acc1*=sc;
float ss=acc0*acc0+acc1*acc1;
#pragma unroll
for(int o=1;o<32;o<<=1)ss+=__shfl_xor_sync(~0u,ss,o);
const float r=rsqrtf(ss*(1.f/64.f)+R8_EPS);
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc0*r*gs0,acc1*r*gs1);
*reinterpret_cast<__nv_bfloat162*>(p.out+(long long)tkn*p.Hq*64+head*64+2*lane)=o01;
}







#ifndef R8_CNB
#define R8_CNB 10
#endif
R8_DEV void r8_prefix_w(const R8Params&p,int*woff,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
const int nw=b<p.B?p.pen16+16*r8_nt(p.seq_lens[b]):0;
int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B)woff[b]=carry+x-nw;
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)woff[p.B]=carry;
}
R8_DEV void r8_cpa16(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src): "memory");}
R8_DEV void r8_cpa8(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src): "memory");}
R8_DEV void r8_cpa4(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src): "memory");}

__global__ void __launch_bounds__(128,16)r8_combs(R8Params p){
constexpr int NB=R8_CNB;
asm volatile("griddepcontrol.launch_dependents;");
extern __shared__ __align__(16)uint8_t r8_cs_raw[];
uint4*rd=reinterpret_cast<uint4*>(r8_cs_raw);
float*rl=reinterpret_cast<float*>(rd+NB*128);
float*kn=rl+NB*128;
float*vn=kn+512;
int*woff=reinterpret_cast<int*>(vn+512);
const int tid=threadIdx.x,lane=tid&31,wp=tid>>5;
const int h8=tid>>4,ln=tid&15,hg=blockIdx.y;
const int NI=p.B*R8_L*2;
if(wp==0)r8_prefix_w(p,woff,lane);
__syncthreads();
const int W=woff[p.B];
float4*nks=reinterpret_cast<float4*>(p.nks)+(long long)hg*NI*2*128;
{
const float ksc_inv=1.f/ *p.k_scale,vsc_inv=1.f/ *p.v_scale;
const float scale2=p.scale2*(*p.k_scale);
for(int it=blockIdx.x;it<NI;it+=gridDim.x){
const int tkn=it>>1,kl=it&1,b=tkn>>3,tok=tkn&7,kvh=hg*2+kl;
const int seq=p.seq_lens[b];
{
const __nv_bfloat16*row=p.qkv+(long long)(b*R8_L+h8)*p.rs;
const uint2 kraw=*reinterpret_cast<const uint2*>(row+(p.Hq+kvh)*64+4*ln);
const uint2 vraw=*reinterpret_cast<const uint2*>(row+(p.Hq+p.Hkv+kvh)*64+4*ln);
float x[4],y[4];
{
const __nv_bfloat162 a01=*reinterpret_cast<const __nv_bfloat162*>(&kraw.x),a23=*reinterpret_cast<const __nv_bfloat162*>(&kraw.y);
const __nv_bfloat162 b01=*reinterpret_cast<const __nv_bfloat162*>(&vraw.x),b23=*reinterpret_cast<const __nv_bfloat162*>(&vraw.y);
x[0]=__low2float(a01);x[1]=__high2float(a01);x[2]=__low2float(a23);x[3]=__high2float(a23);
y[0]=__low2float(b01);y[1]=__high2float(b01);y[2]=__low2float(b23);y[3]=__high2float(b23);
}
float ss=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+x[3]*x[3];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rn=rsqrtf(ss*(1.f/64.f)+R8_EPS);
#pragma unroll
for(int i=0;i<4;i++)x[i]*=rn;
if(p.rope){
const float fp=(float)(seq+h8);
#pragma unroll
for(int pr=0;pr<2;pr++){
float sn,cs;
r8_sincos(fp,p.inv_freq[2*ln+pr],&sn,&cs);
const float a0=x[2*pr],a1=x[2*pr+1];
x[2*pr]=a0*cs-a1*sn;x[2*pr+1]=a0*sn+a1*cs;
}
}
const uint32_t kp=r8_f2_e4m3x2(x[0]*ksc_inv,x[1]*ksc_inv)|(r8_f2_e4m3x2(x[2]*ksc_inv,x[3]*ksc_inv)<<16);
const uint32_t vp=r8_f2_e4m3x2(y[0]*vsc_inv,y[1]*vsc_inv)|(r8_f2_e4m3x2(y[2]*vsc_inv,y[3]*vsc_inv)<<16);
#pragma unroll
for(int i=0;i<4;i++){kn[h8*64+4*ln+i]=r8_e4m3f(kp>>(8*i));vn[h8*64+4*ln+i]=r8_e4m3f(vp>>(8*i));}
if(h8==tok){
const long long crow=p.cache_loc[b*R8_L+h8];
*reinterpret_cast<uint32_t*>(p.kc+crow*(p.Hkv*64)+kvh*64+ln*4)=kp;
*reinterpret_cast<uint32_t*>(p.vc+crow*(p.Hkv*64)+kvh*64+ln*4)=vp;
}
}
float qv[4];
{
const uint2 qraw=*reinterpret_cast<const uint2*>(p.qkv+(long long)tkn*p.rs+(hg*16+kl*8+h8)*64+ln*4);
const __nv_bfloat162 a01=*reinterpret_cast<const __nv_bfloat162*>(&qraw.x),a23=*reinterpret_cast<const __nv_bfloat162*>(&qraw.y);
qv[0]=__low2float(a01);qv[1]=__high2float(a01);qv[2]=__low2float(a23);qv[3]=__high2float(a23);
float ss=qv[0]*qv[0]+qv[1]*qv[1]+qv[2]*qv[2]+qv[3]*qv[3];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rn=rsqrtf(ss*(1.f/64.f)+R8_EPS);
#pragma unroll
for(int i=0;i<4;i++)qv[i]*=rn;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int pr=0;pr<2;pr++){
float sn,cs;
r8_sincos(fp,p.inv_freq[2*ln+pr],&sn,&cs);
const float a0=qv[2*pr],a1=qv[2*pr+1];
qv[2*pr]=a0*cs-a1*sn;qv[2*pr+1]=a0*sn+a1*cs;
}
}
const uint32_t qp=r8_f2_e4m3x2(qv[0],qv[1])|(r8_f2_e4m3x2(qv[2],qv[3])<<16);
#pragma unroll
for(int i=0;i<4;i++)qv[i]=r8_e4m3f(qp>>(8*i));
}
__syncthreads();
float xs[R8_L],mn=-INFINITY;
#pragma unroll
for(int j=0;j<R8_L;j++){
float d=qv[0]*kn[j*64+4*ln]+qv[1]*kn[j*64+4*ln+1]+qv[2]*kn[j*64+4*ln+2]+qv[3]*kn[j*64+4*ln+3];
d+=__shfl_xor_sync(~0u,d,1);d+=__shfl_xor_sync(~0u,d,2);
d+=__shfl_xor_sync(~0u,d,4);d+=__shfl_xor_sync(~0u,d,8);
xs[j]=j<=tok?d*scale2:-INFINITY;
mn=fmaxf(mn,xs[j]);
}
float l_=0.f;
float4 on=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int j=0;j<R8_L;j++){
const float e=xs[j]>-INFINITY?r8_ex2(xs[j]-mn):0.f;
l_+=e;
on.x+=e*vn[j*64+4*ln];on.y+=e*vn[j*64+4*ln+1];on.z+=e*vn[j*64+4*ln+2];on.w+=e*vn[j*64+4*ln+3];
}
nks[((long long)it*2)*128+tid]=make_float4(mn,l_,0.f,0.f);
nks[((long long)it*2+1)*128+tid]=on;
__syncthreads();
}
}
asm volatile("griddepcontrol.wait;" ::: "memory");

struct Cur{int it,j,np,clo;};
auto setup=[&](Cur&c){
c.np=0;c.clo=0;
if(c.it<NI){
const int b=c.it>>4;
if(r8_nt(p.seq_lens[b])>0){
c.clo=(int)((long long)(woff[b]+p.pen16+8)*p.G/W);
c.np=(int)((long long)(woff[b+1]-8)*p.G/W)-c.clo+1;
}
}
};
auto advance=[&](Cur&c){if(++c.j>=3+c.np){c.it+=gridDim.x;c.j=0;setup(c);}};
const uint32_t rd0=r8_su32(rd)+tid*16,rl0=r8_su32(rl)+tid*4;
auto issue=[&](const Cur&c,int s){
if(c.it<NI){
const int tkn=c.it>>1,kl=c.it&1,b=tkn>>3,tok=tkn&7;
const uint32_t dd=rd0+s*2048,dl=rl0+s*512;
if(c.j<2)r8_cpa16(dd,nks+((long long)c.it*2+c.j)*128+tid);
else if(c.j==2)r8_cpa8(dd,p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+(hg*16+kl*8+h8)*64+4*ln);
else{
const int cc=c.clo+c.j-3;
int u0,u1;
r8_trange(woff[b],r8_nt(p.seq_lens[b]),p.pen16,r8_A(W,cc,p.G),r8_A(W,cc+1,p.G),u0,u1);
const long long ri=((long long)(hg*p.nslots+cc+b)*R8_L+tok)*16+kl*8+h8;
if(u0<u1){r8_cpa16(dd,p.part+ri*64+4*ln);r8_cpa4(dl,p.lse+ri);}
else asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(dl), "f"(-INFINITY): "memory");
}
}
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
Cur ic,pc;
ic.it=blockIdx.x;ic.j=0;setup(ic);
pc=ic;
#pragma unroll 1
for(int s=0;s<NB;s++){issue(ic,s);advance(ic);}
float m=0.f,l=0.f,g0=0.f,g1=0.f,g2=0.f,g3=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
const float vsc=*p.v_scale;
int s=0;
#pragma unroll 1
while(pc.it<NI){
asm volatile("cp.async.wait_group %0;\n" ::"n"(NB-1): "memory");
const uint4 d=rd[s*128+tid];
if(pc.j==0){m=__uint_as_float(d.x);l=__uint_as_float(d.y);}
else if(pc.j==1)acc=make_float4(__uint_as_float(d.x),__uint_as_float(d.y),__uint_as_float(d.z),__uint_as_float(d.w));
else if(pc.j==2){
const __nv_bfloat162 a=*reinterpret_cast<const __nv_bfloat162*>(&d.x),c=*reinterpret_cast<const __nv_bfloat162*>(&d.y);
g0=1.f/(1.f+__expf(-__low2float(a)));g1=1.f/(1.f+__expf(-__high2float(a)));
g2=1.f/(1.f+__expf(-__low2float(c)));g3=1.f/(1.f+__expf(-__high2float(c)));
}else{
const float lv=rl[s*128+tid];
if(lv>-INFINITY){
const float mm=fmaxf(m,lv),f=r8_ex2(m-mm),wk=r8_ex2(lv-mm);
acc.x=acc.x*f+__uint_as_float(d.x)*wk;acc.y=acc.y*f+__uint_as_float(d.y)*wk;
acc.z=acc.z*f+__uint_as_float(d.z)*wk;acc.w=acc.w*f+__uint_as_float(d.w)*wk;
l=l*f+wk;m=mm;
}
}
if(pc.j==2+pc.np){
const float sc=vsc/l;
float a0=acc.x*sc,a1=acc.y*sc,a2=acc.z*sc,a3=acc.w*sc;
float ss=a0*a0+a1*a1+a2*a2+a3*a3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+R8_EPS);
const int tkn=pc.it>>1,kl=pc.it&1;
const __nv_bfloat162 o01=__floats2bfloat162_rn(a0*r*g0,a1*r*g1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(a2*r*g2,a3*r*g3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+(hg*16+kl*8+h8)*64+ln*4)=ov;
}
issue(ic,s);advance(ic);
advance(pc);
s=s+1==NB?0:s+1;
}
asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
"""
_R8_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define R8_DEV __device__ __forceinline__
#define R8_EPS 1e-5f
#define R8_L 8
#if defined(R8_V2) && R8_V2
#define R8_COMBS 1
#define R8_SLIM 1
#endif
#ifndef R8_COMBS
#define R8_COMBS 0
#endif
#ifndef R8_SLIM
#define R8_SLIM 0
#endif
#if R8_SLIM
#define R8_PREG 80
#define R8_TREG 64
#define R8_NVT 2
#define R8_MAINLB __maxnreg__(120)
#endif
#ifndef R8_PDL
#define R8_PDL 1
#endif
#ifndef R8_SUSP
#define R8_SUSP 20000
#endif
#ifndef R8_STG
#define R8_STG 4
#endif
#ifndef R8_QSPLIT
#define R8_QSPLIT 0
#endif
#ifndef R8_QSN1
#define R8_QSN1 0
#endif
#ifndef R8_NQS
#if R8_QSPLIT && (R8_SLIM || R8_QSN1)
#define R8_NQS 1
#else
#define R8_NQS 2
#endif
#endif
#if R8_QSPLIT && !defined(R8_NVT)
#if R8_NQS == 1
#define R8_NVT 4
#else
#define R8_NVT 2
#endif
#endif
#ifndef R8_NVT
#define R8_NVT 4
#endif
#ifndef R8_LA
#define R8_LA 3
#endif
#ifndef R8_PEN16
#define R8_PEN16 8
#endif






#ifndef R8_OFF
#define R8_OFF -3.f
#endif
#ifndef R8_TH
#define R8_TH 11.5f
#endif
#ifndef R8_PREG
#define R8_PREG 96
#endif
#ifndef R8_TREG
#define R8_TREG 80
#endif
#ifndef R8F_LIN
#define R8F_LIN 0
#endif
#ifndef R8F_PP
#define R8F_PP 0
#endif
#ifndef R8_CREG
#define R8_CREG 168
#endif

struct R8Params{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*part;
float*lse;
float*nks;
__nv_bfloat16*out;
int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,nslots;
int pen16;
float scale2;
int dbg;
long long*trace;
};

R8_DEV uint32_t r8_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
R8_DEV void r8_cp16(uint32_t dst,const void*src,int n){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n): "memory");
}
template<int DBG>R8_DEV void r8_cp16f(uint32_t dst,const void*src){
if constexpr(DBG&1)asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(src): "memory");
else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src): "memory");
}
R8_DEV void r8_cp_arrive(uint32_t bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar): "memory");
}
R8_DEV void r8_mbar_init(uint32_t bar,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(n): "memory");
}
R8_DEV void r8_mbar_arrive(uint32_t bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar): "memory");
}
R8_DEV bool r8_try_wait(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par): "memory");
return ok!=0;
}
R8_DEV bool r8_try_wait_h(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par), "r"(R8_SUSP): "memory");
return ok!=0;
}
R8_DEV void r8_wait_h(uint32_t bar,int par){while(!r8_try_wait_h(bar,par)){}}
R8_DEV void r8_wait_sleep(uint32_t bar,int par){
while(!r8_try_wait(bar,par))__nanosleep(256);
}
#ifdef R8_NOWAIT
R8_DEV void r8_pdl_wait(){}
#else
R8_DEV void r8_pdl_wait(){asm volatile("griddepcontrol.wait;" ::: "memory");}
#endif
R8_DEV void r8_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
R8_DEV void r8_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
R8_DEV void r8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n): "memory");}
R8_DEV void r8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
R8_DEV void r8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>R8_DEV void r8_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");}
template<int N>R8_DEV void r8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}
R8_DEV void r8_pinpa(uint32_t(&x)[4][4]){
#pragma unroll
for(int i=0;i<4;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("" : "+r"(x[i][j])::"memory");
}

R8_DEV uint64_t r8_desc(uint32_t saddr){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)1<<16)|(64ull<<32)|(1ull<<62);
}
R8_DEV void r8_ldsm_t4(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3): "r"(a): "memory");
}
R8_DEV void r8_stsm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3): "memory");
}
R8_DEV void r8_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v): "memory");}
R8_DEV uint32_t r8_h2(float lo,float hi){uint32_t r;asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r): "f"(hi), "f"(lo));return r;}
R8_DEV uint32_t r8_hmax(uint32_t a,uint32_t b){uint32_t r;asm("max.f16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
R8_DEV uint32_t r8_hfma(uint32_t a,uint32_t b,uint32_t c){uint32_t r;asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r): "r"(a), "r"(b), "r"(c));return r;}
R8_DEV float r8_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
R8_DEV uint32_t r8_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}

R8_DEV void r8_sincos(float pos,float invf,float*sn,float*cs){
const float ang=__fmul_rn(pos,invf);
const double k=rint((double)ang*0.15915494309189535);
const float r=(float)fma(-k,6.283185307179586,(double)ang);
__sincosf(r,sn,cs);
}

@@WGMMA@@

#ifdef R8_TRACE
#define R8_TRN 64

#define R8_TS(k, tt) do { if (blockIdx.x == p.dbg >> 8 && blockIdx.y == 0 && lane == 0 && (tt) >= 0 && (tt) < R8_TRN) p.trace[((warp * R8_TRN) + (tt)) * 8 + (k)] = clock64(); } while (0)
#else
#define R8_TS(k, tt) do {} while (0)
#endif

@@R8MAIN@@
template<int STG,int NVT,int PREG,int CREG,int DBG>
static void r8_launch(const R8Params&p,int G,cudaStream_t stream){
const int smem=1024+STG*128*256+NVT*2*72*128+R8_NQS*R8_QW*256*4+(2*STG+2*NVT)*8+(2*p.B+1)*4+4*128*4;
static int set=0;
if(set!=smem){
cudaFuncSetAttribute(r8_main<STG,NVT,PREG,CREG,DBG>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
set=smem;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G,p.Hkv/2);
cfg.blockDim=dim3(512);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=R8_PDL;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,r8_main<STG,NVT,PREG,CREG,DBG>,p);
}

void r8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor nks,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t dbg,
torch::Tensor trace){
R8Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.nks=nks.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.nslots=nslots;
p.pen16=R8_PEN16;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;
p.trace=reinterpret_cast<long long*>(trace.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();
#ifdef R8_DBG
if((dbg&3)==1)r8_launch<R8_STG,R8_NVT,R8_PREG,R8_CREG,1>(p,(int)G,stream);
else if((dbg&3)==2)r8_launch<R8_STG,R8_NVT,R8_PREG,R8_CREG,2>(p,(int)G,stream);
else if((dbg&3)==3)r8_launch<R8_STG,R8_NVT,R8_PREG,R8_CREG,3>(p,(int)G,stream);
else
#endif
r8_launch<R8_STG,R8_NVT,R8_PREG,R8_CREG,0>(p,(int)G,stream);
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(r8_comb,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
if(dbg&16)return;
cudaLaunchConfig_t cfg={};
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
cfg.stream=stream;
#if R8_COMBS
cfg.gridDim=dim3(G,Hkv/2);
cfg.blockDim=dim3(128);
cfg.dynamicSmemBytes=((R8_CNB*128*20+4096+(B+1)*4)+15)&~15;
static bool ccv=false;
if(!ccv){cudaFuncSetAttribute(r8_combs,cudaFuncAttributePreferredSharedMemoryCarveout,100);ccv=true;}
cudaLaunchKernelEx(&cfg,r8_combs,p);
#else
cfg.gridDim=dim3(B*R8_L*2/R8_CKV,Hkv/2);
cfg.blockDim=dim3(256*R8_CKV);
cfg.dynamicSmemBytes=0;
cudaLaunchKernelEx(&cfg,r8_comb,p);
#endif
}
void r8_stamps(torch::Tensor out){
#ifdef R8_ST
cudaMemcpyFromSymbol(out.data_ptr(),r8_st,sizeof(long long)*4096);
#endif
}
""".replace("@@R8MAIN@@", _R8_MAIN).replace("@@WGMMA@@", _r8_wgmma_src())
_R8_EXT = {}
R8_FLAGS = os.environ.get("R8_FLAGS", "-DR8_FLG=0")
R8_DBGV = int(os.environ.get("R8_DBGV", "0"))
R8_QS_MINB = int(os.environ.get("R8_QS_MINB", str(10 ** 9)))
def _r8_ext(qs=False, big=False):
 if (qs, big) not in _R8_EXT:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}.{minor}" + ("a" if major == 9 else "")
  saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
  os.environ["TORCH_CUDA_ARCH_LIST"] = arch
  try:
   fl = R8_FLAGS + (" -DR8_QSPLIT=1" if qs else "") + (" -DR8_CK=8 -DR8_PEN16=32" if big else " -DR8_PACE1=600 -DR8_PEN16=24")
   tag = hashlib.sha1((_R8_CPP + _R8_CUDA + fl).encode()).hexdigest()[:10]
   flags = ["-O3", "-lineinfo"] + fl.split()
   _R8_EXT[qs, big] = load_inline(name=f"ar8_attn_{major}{minor}_{tag}", cpp_sources=_R8_CPP,
 cuda_sources=_R8_CUDA, functions=["r8_forward", "r8_stamps"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("R8_VERBOSE")))
  finally:
   if saved is None:
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
   else:
    os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return _R8_EXT[qs, big]
def _r8q_ext():
 return _r8_ext(True)
R8_MINCH = 64
R8_MIN_B = int(os.environ.get("R8_MIN_B", "5"))
_R8_SCRATCH = {}
_R8_INV_FREQ = {}
def _r8_inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in _R8_INV_FREQ:
  if theta:
   _R8_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   _R8_INV_FREQ[key] = torch.zeros(32, device=device)
 return _R8_INV_FREQ[key]
def ar8_supported(cfg):
 return (cfg["q_len"] == 8 and not cfg["window"] and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
 and R8_MIN_B <= cfg["batch"] <= 1000)
def ar8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None, dbg=0, trace=None):
 pass
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert L == 8 and cfg["head_dim"] == 64 and hq == 8 * hkv and hkv % 2 == 0
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 key = (str(dev), B, hq, hkv)
 sc = _R8_SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.zeros((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  nks = torch.empty((hkv // 2) * B * L * 2 * 2 * 128 * 4, dtype=torch.float32, device=dev)
  sc = _R8_SCRATCH[key] = (part, lse, nks, nslots)
 part, lse, nks, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 _r8_ext(B >= R8_QS_MINB, B >= 25).r8_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, _r8_inv_freq(theta, dev), part, lse, nks, out, B, hq, hkv, cfg["page_size"],
 cfg["window"], 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]),
 G, R8_MINCH, nslots, dbg or R8_DBGV, part if trace is None else trace)
 return out
# >>>>> ad: gated attention decode (the muse_attention_decod
import hashlib
import math
import os
import threading
from typing import TypedDict
import torch
from torch.utils.cpp_extension import load_inline
class ad_Config(TypedDict):
 batch: int
 q_len: int
 num_q_heads: int
 num_kv_heads: int
 head_dim: int
 page_size: int
 window: int
 rope_theta: float
 qk_scale_factor: float
 sm_scale: float
 kv_scale: float
class ad_Inputs(TypedDict):
 qkv: torch.Tensor
 positions: torch.Tensor
 cache_loc: torch.Tensor
 cache_seqlens: torch.Tensor
 cu_seqlens_q: torch.Tensor
 scheduler_metadata: torch.Tensor | None
 k_cache: torch.Tensor
 v_cache: torch.Tensor
 k_scale: torch.Tensor
 v_scale: torch.Tensor
 page_table: torch.Tensor
 seq_lens: torch.Tensor
 config: ad_Config
ad_AD_NOGATE = 0
ad_AD_QSPLIT = 0
ad_AD_QSPLIT_AT8 = 0
ad_AD_QS_ATS_L1 = 0
ad_AD_QS_ATS_L8 = 1
ad_AD_QS_SWQ1 = 1
ad_AD_QS_SWQ8 = 1
ad_AD_QS_ADBW = 1
ad_AD_QS_A8 = 1
ad_AD_QS_A1 = 1
ad_AD_QS_Q8X = 1
ad_AD_QS_MUSE = 1
def ad__adq8x_wgmma_src():
 out = []
 for n in (64, 128):
  nd = n // 2
  regs = ",".join(f"%{i}" for i in range(nd))
  outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
  out.append(
 f"AQ_DEV void aq_qk{n}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, int acc) {{\n"
 f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'
 f"}}\n")
 regs = ",".join(f"%{i}" for i in range(36))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(36))
 out.append(
 "AQ_DEV void aq_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 return "".join(out)
ad__ADQ8X_CPP = r"""
#include <torch/extension.h>
void adq8x_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,
int64_t dbg,torch::Tensor trace,int64_t nogate);
"""
ad__ADQ8X_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define AQ_DEV __device__ __forceinline__
#define AQ_EPS 1e-5f
#define AQ_L 8

#define ADQ8X_PEN 1024


#define ADQ8X_PDL 1

#ifndef ADQ8X_QSPLIT
#define ADQ8X_QSPLIT 0
#endif
#define AQ_TRN 160
#define AQ_TRT 256

struct AQParams{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*part;
float*lse;
__nv_bfloat16*out;
int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;
int pen;
float scale2;
int dbg;
long long*trace;
};

AQ_DEV uint32_t aq_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
AQ_DEV void aq_cp16(uint32_t dst,const void*src,int n){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n): "memory");
}
AQ_DEV void aq_cp16f(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src): "memory");
}
AQ_DEV void aq_cp_arrive(uint32_t bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar): "memory");
}
AQ_DEV void aq_mbar_init(uint32_t bar,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(n): "memory");
}
AQ_DEV void aq_mbar_arrive(uint32_t bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar): "memory");
}
AQ_DEV bool aq_try_wait(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par): "memory");
return ok!=0;
}
AQ_DEV void aq_wait(uint32_t bar,int par){while(!aq_try_wait(bar,par)){}}
AQ_DEV void aq_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
AQ_DEV void aq_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
AQ_DEV void aq_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
AQ_DEV void aq_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>AQ_DEV void aq_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");}
template<int N>AQ_DEV void aq_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}
AQ_DEV void aq_pinp(uint32_t(&x)[4][4]){
#pragma unroll
for(int i=0;i<4;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("" : "+r"(x[i][j])::"memory");
}
AQ_DEV void aq_pinq(uint32_t(&x)[2][4]){
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("" : "+r"(x[i][j])::"memory");
}

AQ_DEV uint64_t aq_desc(uint32_t saddr,uint32_t lbo16){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|(64ull<<32)|(1ull<<62);
}
AQ_DEV void aq_sts128(uint32_t a,uint4 v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w): "memory");
}
AQ_DEV void aq_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v): "memory");}
AQ_DEV float aq_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
AQ_DEV uint32_t aq_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
#if ADQ8X_QSPLIT

AQ_DEV uint32_t aq_qlo(uint32_t pk,float x0,float x1,float x2,float x3){
uint32_t h01,h23;
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(h01), "=r"(h23): "r"(pk));
const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));
return aq_f2_e4m3x2(x0-f01.x,x1-f01.y)|(aq_f2_e4m3x2(x2-f23.x,x3-f23.y)<<16);
}
#endif

AQ_DEV void aq_sincos(float pos,float invf,float*sn,float*cs){
const float ang=__fmul_rn(pos,invf);
const double k=rint((double)ang*0.15915494309189535);
const float r=(float)fma(-k,6.283185307179586,(double)ang);
__sincosf(r,sn,cs);
}


#ifdef ADQ8X_NOWAIT
AQ_DEV void aq_pdl_wait(){}
#else
AQ_DEV void aq_pdl_wait(){asm volatile("griddepcontrol.wait;" ::: "memory");}
#endif
AQ_DEV long long aq_gtime(){long long g;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));return g;}

@@WGMMA@@


AQ_DEV void aq_range(const AQParams&p,int seq,int&n,int&st){
const int tot=seq+AQ_L;
n=p.window?min(tot,p.window+AQ_L-1):tot;
st=tot-n;
}



AQ_DEV void aq_prefix(const AQParams&p,int*offs,int*sst,int*sseq,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
int n=0,st=0,seq=0;
if(b<p.B){seq=p.seq_lens[b];aq_range(p,seq,n,st);}
const int nw=b<p.B?n+p.pen:0;
int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B){offs[b]=carry+x-nw;if(sst){sst[b]=st;sseq[b]=seq;}}
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}

AQ_DEV int aq_chunk(const AQParams&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}

AQ_DEV int aq_row(const int*ptab,int ps,int pos){
if(ps==1)return __ldg(ptab+pos);
return __ldg(ptab+pos/ps)*ps+pos%ps;
}


struct AQCur{int b,ti,nt,sg0,sg1,seq;};

AQ_DEV void aq_cur_set(AQCur&c,const int*offs,const int*sst,const int*sseq,int g0,int g1,int pen){
c.seq=sseq[c.b];
const int st=sst[c.b];
const int rs0=offs[c.b]+pen;
c.sg0=max(g0,rs0)-rs0+st;
c.sg1=min(g1,offs[c.b+1])-rs0+st;
c.nt=(c.sg1-c.sg0+127)/128;
}
AQ_DEV void aq_cur_adv(AQCur&c,int bend,const int*offs,const int*sst,const int*sseq,int g0,int g1,int pen){
c.ti+=1;
while(c.b<bend&&c.ti>=c.nt){
c.ti-=c.nt;
c.b++;
if(c.b<bend)aq_cur_set(c,offs,sst,sseq,g0,g1,pen);
}
}



template<int STG,int PREG,int CREG,int TR,int MODE,int PTD>
__global__ void __launch_bounds__(384,1)adq8x_main(AQParams p){
constexpr int TT=128;
constexpr int SLOT=TT*256;
constexpr int VTH=72*128;
constexpr int VTB=2*VTH;
extern __shared__ uint8_t aq_smem_raw[];

const uint32_t raw0=aq_su32(aq_smem_raw);
uint8_t*smem=aq_smem_raw+(((raw0+1023u)&~1023u)-raw0);
uint8_t*vt=smem+STG*SLOT;
uint64_t*bars=(uint64_t*)(vt+2*VTB);
int*rowbuf=(int*)(bars+2*STG);
int*offs=rowbuf+PTD*128;
int*sst=offs+(p.B+1);
int*sseq=sst+p.B;
const uint32_t ring0=aq_su32(smem),vt0=aq_su32(vt);
const uint32_t full0=aq_su32(bars),empty0=full0+8*STG;

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int hg=blockIdx.y,w=blockIdx.x;
long long*trc=p.trace+(size_t)(blockIdx.y*AQ_TRN+blockIdx.x)*8;
if(TR&&tid==0)trc[0]=aq_gtime();
if(warp==0)aq_prefix(p,offs,sst,sseq,lane);

for(int i=tid*16;i<4*8*128;i+=384*16){
const int buf=i>>10,r=i&1023;
*reinterpret_cast<uint4*>(vt+buf*VTH+64*128+r)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);
}
aq_fence_async();
if(tid==32){
for(int s=0;s<STG;s++){aq_mbar_init(full0+8*s,4*33);aq_mbar_init(empty0+8*s,8);}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
const int N=offs[p.B];
const int chunk=aq_chunk(p,N);
const long long g0l=(long long)w*chunk;
if(g0l>=N)return;
const int g0=(int)g0l,g1=min(N,g0+chunk);
int blo=0;
{
int lo=0,hi=p.B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
blo=lo;
}
int bend=blo;
while(bend<p.B&&offs[bend]+p.pen<g1)bend++;
const int Hkv64=p.Hkv*64;

if(warp<4){

asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PREG));
const int sub=lane&7,r4=lane>>3,kb0=32*warp;


const uint32_t lb0=(kb0+r4)*128+((sub^r4)<<4),lb1=(kb0+r4)*128+((sub^(r4+4))<<4);
const uint8_t*kbase=p.kc+hg*128+sub*16;
const long long vdelta=p.vc-p.kc;
AQCur c;
c.b=blo;c.ti=0;
aq_cur_set(c,offs,sst,sseq,g0,g1,p.pen);


const uint32_t rb0=aq_su32(rowbuf)+(kb0+lane)*4;
auto key_pos=[&](const AQCur&cc)->int{
const int lim=min(cc.seq,cc.sg1);
return max(0,min(cc.sg0+cc.ti*TT+kb0+lane,lim-1));
};
AQCur f=c;
auto issue_rows=[&](int ft){
if(f.b<bend){
const int pos=key_pos(f);
const int*src=p.page_table+(long long)f.b*p.max_pages+(p.ps==1?pos:pos/p.ps);
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(rb0+(ft%PTD)*512), "l"(src): "memory");
aq_cur_adv(f,bend,offs,sst,sseq,g0,g1,p.pen);
}
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
#pragma unroll 1
for(int k=0;k<PTD;k++)issue_rows(k);
float ksc_inv=0.f,vsc_inv=0.f;
long long wsum=0;
int gt=0;
while(c.b<bend){
asm volatile("cp.async.wait_group %0;\n" ::"n"(PTD-1): "memory");
int prow;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(prow): "r"(rb0+(gt%PTD)*512): "memory");
if(p.ps!=1)prow=prow*p.ps+key_pos(c)%p.ps;
const int slot=gt%STG;
long long tw0=0;
if(TR)tw0=clock64();
if(gt>=STG)aq_wait(empty0+8*slot,((gt/STG)-1)&1);
if(TR){wsum+=clock64()-tw0;if(blockIdx.x==0&&blockIdx.y==0&&lane==0&&warp==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+0]=clock64();}
const uint32_t kd=ring0+slot*SLOT,vd=kd+TT*128;
const uint32_t fb=full0+8*slot;
const int tbase=c.sg0+c.ti*TT;
const int ngather=min(c.seq,c.sg1)-tbase;
if constexpr(!(MODE&1)){
if(ngather>=TT){
#pragma unroll
for(int it=0;it<8;it++){
const int row=__shfl_sync(~0u,prow,4*it+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
const uint32_t kl=(it&1?lb1:lb0)+it*512;
aq_cp16f(kd+kl,src);
aq_cp16f(vd+(kl^((((2*warp)+(it>>2))&7)<<4)),src+vdelta);
}
}else{
const int nlo=c.seq-tbase,nhi=c.sg1-tbase;
#pragma unroll
for(int it=0;it<8;it++){
const int tok=kb0+4*it+r4;
const int row=__shfl_sync(~0u,prow,4*it+r4);
const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;
const int n=(tok<ngather)?16:0;
const uint32_t kl=(it&1?lb1:lb0)+it*512;
if(tok<nlo||tok>=nhi){
aq_cp16(kd+kl,src,n);
aq_cp16(vd+(kl^((((2*warp)+(it>>2))&7)<<4)),src+vdelta,n);
}
}
}
}
aq_cp_arrive(fb);
issue_rows(gt+PTD);
if(TR&&blockIdx.x==0&&blockIdx.y==0&&lane==0&&warp==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+1]=clock64();


const int wlo=tbase+kb0,whi=min(c.sg1,wlo+32);
if(whi>c.seq&&wlo<c.seq+AQ_L){
aq_pdl_wait();
const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
#pragma unroll 1
for(int half=0;half<2;half++){
uint2 raw[8];
long long crow[4];
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1,pos=c.seq+j;
raw[k]=make_uint2(0u,0u);
if(pos>=wlo&&pos<whi)
raw[k]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(c.b*AQ_L+j)*p.rs+(p.Hq+isv*p.Hkv+kvh)*64+d0);
}
#pragma unroll
for(int jj=0;jj<4;jj++)crow[jj]=p.cache_loc[c.b*AQ_L+half*4+jj];
ksc_inv=1.f/ *p.k_scale;vsc_inv=1.f/ *p.v_scale;
#pragma unroll
for(int k=0;k<8;k++){
const int j=half*4+(k>>1),isv=k&1;
const int pos=c.seq+j;
if(pos<wlo||pos>=whi)continue;
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw[k].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
x0*=r;x1*=r;x2*=r;x3*=r;
if(p.rope){
const float fp=(float)pos;
float s0,c0,s1,c1;
aq_sincos(fp,p.inv_freq[d0>>1],&s0,&c0);
aq_sincos(fp,p.inv_freq[(d0>>1)+1],&s1,&c1);
const float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;
const float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
const uint32_t packed=aq_f2_e4m3x2(x0,x1)|(aq_f2_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[k>>1]*Hkv64+kvh*64+d0)=packed;
const int tok=pos-tbase;
aq_sts32((isv?vd:kd)+tok*128+((((hl*4)+(d0>>4))^(tok&7)^(isv?((tok>>4)&7):0))<<4)+(d0&15),packed);
}
}
}
__syncwarp();
if(lane==0)aq_mbar_arrive(fb);
aq_cur_adv(c,bend,offs,sst,sseq,g0,g1,p.pen);
gt++;
}
if(TR&&lane==0&&warp==0){trc[3]=aq_gtime();trc[7]=wsum;}
}else{

asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CREG));
const int h=(warp-4)>>2,wl=(warp-4)&3;
const int g=lane>>2,t=lane&3;
const int tg=lane&7,sel=lane>>3;
const float scale2=p.scale2*(*p.k_scale);
int gt=0;
long long wsum=0;
uint32_t pa[4][4];
float s[64];
float o[36];
#pragma unroll
for(int i=0;i<64;i++)s[i]=0.f;
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;
aq_pin(s);
aq_pinp(pa);
aq_pdl_wait();
for(int b=blo;b<bend;b++){
const int seq=sseq[b],st=sst[b];
const int rs0=offs[b]+p.pen;
const int sg0=max(g0,rs0)-rs0+st;
const int sg1=min(g1,offs[b+1])-rs0+st;
const int nt=(sg1-sg0+TT-1)/TT;

uint32_t qa[2][4];
#if ADQ8X_QSPLIT
uint32_t ql[2][4];
#endif
{
const int qh=hg*16+h*8+g;
#pragma unroll
for(int rr=0;rr<2;rr++){
const int tok=2*wl+rr;
const __nv_bfloat16*src=p.qkv+(long long)(b*AQ_L+tok)*p.rs+qh*64+4*t;
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const uint2 raw=*reinterpret_cast<const uint2*>(src+16*q4);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){
const int d=16*q4+4*t+2*pr;
float sn,cs;
aq_sincos(fp,p.inv_freq[d>>1],&sn,&cs);
const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];
x[4*q4+2*pr]=a0*cs-a1*sn;
x[4*q4+2*pr+1]=a0*sn+a1*cs;
}
}
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=aq_f2_e4m3x2(x[4*q4],x[4*q4+1])|(aq_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);
qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
#if ADQ8X_QSPLIT
{
uint32_t pl[4];
#pragma unroll
for(int q4=0;q4<4;q4++)pl[q4]=aq_qlo(pk[q4],x[4*q4],x[4*q4+1],x[4*q4+2],x[4*q4+3]);
ql[0][rr]=pl[0];ql[0][2+rr]=pl[1];ql[1][rr]=pl[2];ql[1][2+rr]=pl[3];
}
#endif
}
}

const int tA=2*wl,tB=2*wl+1;
const int lo0=p.window?(seq+tA-p.window+1):0,lo1=p.window?(seq+tB-p.window+1):0;
const int hi0=min(seq+tA,sg1-1),hi1=min(seq+tB,sg1-1);
const int lo_max=p.window?(seq+AQ_L-p.window):0;
const int hi_min=min(seq,sg1-1);
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f;
for(int ti=0;ti<nt;ti++,gt++){
const int slot=gt%STG;
const uint32_t vtd=vt0+(gt&1)*VTB+h*VTH;
long long tw0=0;
if(TR)tw0=clock64();
aq_wait(full0+8*slot,(gt/STG)&1);
if(TR){
wsum+=clock64()-tw0;
if(gt==0&&warp==4&&lane==0)trc[1]=aq_gtime();
if(blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+2]=clock64();
}
aq_fence_async();
if constexpr(!(MODE&2)){
aq_pin(s);
aq_wg_fence();
const uint64_t kdesc=aq_desc(ring0+slot*SLOT+h*64,1);
aq_qk128(s,qa[0],kdesc,0);
aq_qk128(s,qa[1],kdesc+2,1);
#if ADQ8X_QSPLIT
aq_qk128(s,ql[0],kdesc,1);
aq_qk128(s,ql[1],kdesc+2,1);
#endif
aq_wg_commit();
}
if constexpr(!(MODE&4)){



const uint32_t vd=ring0+slot*SLOT+TT*128;
const int dq=sel+4*wl;
const uint32_t X=(uint32_t)(((h*4+wl)^tg)<<4);
const uint32_t rb=vd+tg*16*128+4*sel;
uint32_t ow[4][4];
#pragma unroll
for(int tt=0;tt<4;tt++){
uint32_t wv[4];
#pragma unroll
for(int q=0;q<4;q++){
const int j=2*tt+(q&1)+8*(q>>1);
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wv[q]): "r"(rb+j*128+(X^((j&7)<<4))));
}
const uint32_t a=__byte_perm(wv[0],wv[1],0x5140),bb=__byte_perm(wv[0],wv[1],0x7362);
const uint32_t cc2=__byte_perm(wv[2],wv[3],0x5140),dd=__byte_perm(wv[2],wv[3],0x7362);
ow[0][tt]=__byte_perm(a,cc2,0x5410);ow[1][tt]=__byte_perm(a,cc2,0x7632);
ow[2][tt]=__byte_perm(bb,dd,0x5410);ow[3][tt]=__byte_perm(bb,dd,0x7632);
}
#pragma unroll
for(int k=0;k<4;k++){
const int d=4*dq+k;
aq_sts128(vtd+d*128+((tg^(d&7))<<4),make_uint4(ow[k][0],ow[k][1],ow[k][2],ow[k][3]));
}
aq_fence_async();
}
aq_bar(1+h,128);
if constexpr(!(MODE&2)){
aq_wg_wait<0>();
aq_pin(s);
aq_pin(o);
aq_pinp(pa);
aq_pinq(qa);
#if ADQ8X_QSPLIT
aq_pinq(ql);
#endif
}
__syncwarp();
if(lane==0)aq_mbar_arrive(empty0+8*slot);
if(TR&&blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+3]=clock64();
if constexpr(!(MODE&2)){

const int tbase=sg0+ti*TT;
const bool need_mask=(tbase<lo_max)||(tbase+TT-1>hi_min);
if(need_mask){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}

float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){
ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));
mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));
}
float mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]));
float mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));

const float cd0=mx0*scale2,cd1=mx1*scale2;
const float mn0=cd0>m0+0.5f?cd0:m0,mn1=cd1>m1+0.5f?cd1:m1;
const float c0=aq_ex2(m0-mn0),c1=aq_ex2(m1-mn1);
m0=mn0;m1=mn1;
const float of0=8.f-mn0,of1=8.f-mn1;
#pragma unroll
for(int ks=0;ks<4;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
pp[q]=aq_ex2(fmaf(s[4*j+e],scale2,(e<2)?of0:of1));
}
pa[ks][0]=aq_f2_e4m3x2(pp[0],pp[1])|(aq_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=aq_f2_e4m3x2(pp[2],pp[3])|(aq_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=aq_f2_e4m3x2(pp[8],pp[9])|(aq_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=aq_f2_e4m3x2(pp[10],pp[11])|(aq_f2_e4m3x2(pp[14],pp[15])<<16);
}
if(__any_sync(~0u,c0!=1.f||c1!=1.f)){
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
if(TR&&blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+4]=clock64();

aq_pin(o);
aq_pinp(pa);
aq_wg_fence();
const uint64_t vdesc=aq_desc(vtd,1);
#pragma unroll
for(int ks=0;ks<4;ks++)aq_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
aq_wg_commit();
}
}
if constexpr(!(MODE&2)){
aq_wg_wait<0>();
aq_pin(o);
aq_pinp(pa);
}

const float l0=o[32],l1=o[34];
const float inv0=l0>0.f?1.f/l0:0.f,inv1=l1>0.f?1.f/l1:0.f;
const int slotp=w+b;
const long long prA=((long long)(hg*p.nslots+slotp)*AQ_L+tA)*16+h*8+g;
const long long prB=((long long)(hg*p.nslots+slotp)*AQ_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);
*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);
}
if(t==0){
p.lse[prA]=l0>0.f?m0+__log2f(l0)-8.f:-INFINITY;
p.lse[prB]=l1>0.f?m1+__log2f(l1)-8.f:-INFINITY;
}
}
if(TR&&warp==4&&lane==0){
uint32_t sm_;asm("mov.u32 %0, %%smid;" : "=r"(sm_));
trc[2]=aq_gtime();trc[4]=sm_;trc[5]=gt;trc[6]=wsum;
}
}
}


template<int SG,int NG>
__global__ void __launch_bounds__(SG*16)adq8x_combine(AQParams p){
constexpr int NTC=SG*16,NWC=NTC/32,CK=5;
__shared__ int offs[1025];
__shared__ float4 sm_o[NWC][16];
__shared__ float sm_l[NWC],sm_m[NWC];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,head=blockIdx.y;
const int b=tkn/AQ_L,tok=tkn%AQ_L,hg=head>>4,hl=head&15;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)aq_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=aq_chunk(p,N);
const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AQ_L+tok)*16+hl;
const long long rstep=(long long)AQ_L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");
uint2 graw;
if constexpr(!NG)graw=*reinterpret_cast<const uint2*>(gsrc);
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=sgp+k*SG;
if(i<ns){
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
lv[k]=p.lse[rbase+i*rstep];
}else{
pv[k]=make_float4(0.f,0.f,0.f,0.f);
lv[k]=-INFINITY;
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?aq_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;lt+=w;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?aq_ex2(m-mn):0.f,w=aq_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
lt=lt*f+w;m=mn;
}
{
const float mo=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo);
const float f=m>-INFINITY?aq_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[tid>>5][ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?aq_ex2(mk-M):0.f;
const float4 v=sm_o[k][ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float sc=*p.v_scale/l;
a.x*=sc;a.y*=sc;a.z*=sc;a.w*=sc;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
if(hh==0){
float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
__nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));
s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));
}
__nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}
}
}


template<int NG>
__global__ void __launch_bounds__(256)adq8x_combine_t(AQParams p){
constexpr int CK=4;
asm volatile("griddepcontrol.launch_dependents;");
__shared__ int offs[1025];
const int tid=threadIdx.x,lane=tid&31,hl=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,hg=blockIdx.y,head=hg*16+hl;
const int b=tkn/AQ_L,tok=tkn%AQ_L;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)aq_prefix(p,offs,nullptr,nullptr,lane);
__syncthreads();
const int N=offs[p.B];
const int chunk=aq_chunk(p,N);
const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=whi-wlo+1;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AQ_L+tok)*16+hl;
const long long rstep=(long long)AQ_L*16;
asm volatile("griddepcontrol.wait;" ::: "memory");
uint2 graw;
if constexpr(!NG)graw=*reinterpret_cast<const uint2*>(gsrc);
float lv[CK];
float4 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
if(k<ns){
lv[k]=p.lse[rbase+k*rstep];
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+k*rstep)*64+ln*4);
}else{
lv[k]=-INFINITY;
pv[k]=make_float4(0.f,0.f,0.f,0.f);
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float l=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float w=lv[k]>-INFINITY?aq_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;l+=w;
}
for(int i=CK;i<ns;i++){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?aq_ex2(m-mn):0.f,w=aq_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;
l=l*f+w;m=mn;
}
const float sc=*p.v_scale/l;
acc.x*=sc;acc.y*=sc;acc.z*=sc;acc.w*=sc;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));
s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));
}
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}

#define AQ_STG 5

#define AQ_PTD 4

#define AQ_PREG 104
#define AQ_CREG 200
template<int STG,int PREG,int CREG,int TR,int MODE>
static void adq8x_launch(const AQParams&p,int G,cudaStream_t stream){
const int smem=1024+STG*128*256+2*2*72*128+2*STG*8+AQ_PTD*512+(3*p.B+1)*4;
static int set=0;
if(set!=smem){
cudaFuncSetAttribute(adq8x_main<STG,PREG,CREG,TR,MODE,AQ_PTD>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
set=smem;
}


cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G,p.Hkv/2);
cfg.blockDim=dim3(384);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=ADQ8X_PDL;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,adq8x_main<STG,PREG,CREG,TR,MODE,AQ_PTD>,p);
}

void adq8x_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,
int64_t dbg,torch::Tensor trace,int64_t nogate){
AQParams p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.pen=B>1?ADQ8X_PEN:0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;
p.trace=reinterpret_cast<long long*>(trace.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();
const int mode=(int)(dbg&7);





















(void)mode;
adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,0>(p,(int)G,stream);

static bool carve=false;
if(!carve){
cudaFuncSetAttribute(adq8x_combine_t<0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adq8x_combine<64,0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adq8x_combine_t<1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adq8x_combine<64,1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
if(dbg&16)return;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(B*AQ_L,Hq);
const bool wide=B<=2;
cfg.blockDim=dim3(wide?1024:256);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
if(wide){
if(nogate)cudaLaunchKernelEx(&cfg,adq8x_combine<64,1>,p);
else cudaLaunchKernelEx(&cfg,adq8x_combine<64,0>,p);
}else{
cfg.gridDim=dim3(B*AQ_L,Hq/16);
if(nogate)cudaLaunchKernelEx(&cfg,adq8x_combine_t<1>,p);
else cudaLaunchKernelEx(&cfg,adq8x_combine_t<0>,p);
}
}
""".replace("@@WGMMA@@", ad__adq8x_wgmma_src())
ad__ADQ8X_EXT = None
ad_ADQ8X_FLAGS = os.environ.get("ADQ8X_FLAGS", "")
def ad__adq8x_ext():
 global ad__ADQ8X_EXT
 if ad__ADQ8X_EXT is None:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}.{minor}" + ("a" if major == 9 else "")
  saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
  os.environ["TORCH_CUDA_ARCH_LIST"] = arch
  try:
   qsf = " -DADQ8X_QSPLIT=1" if (ad_AD_QSPLIT and ad_AD_QS_Q8X) else ""
   tag = hashlib.sha1((ad__ADQ8X_CPP + ad__ADQ8X_CUDA + ad_ADQ8X_FLAGS + qsf).encode()).hexdigest()[:10]
   flags = ["-O3", "-lineinfo"] + (ad_ADQ8X_FLAGS + qsf).split()
   if os.environ.get("ADQ8X_PTXAS_V"):
    flags.append("-Xptxas=-v")
   ad__ADQ8X_EXT = load_inline(name=f"adq8x_attn_{major}{minor}_{tag}", cpp_sources=ad__ADQ8X_CPP,
 cuda_sources=ad__ADQ8X_CUDA,
 functions=["adq8x_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("ADQ8X_VERBOSE")))
  finally:
   if saved is None:
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
   else:
    os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return ad__ADQ8X_EXT
ad_ADQ8X_MINCH = 64
ad_ADQ8X_SMALL_B = int(os.environ.get("ADQ8X_SMALL_B", "4"))
ad__ADQ8X_SCRATCH = {}
ad__ADQ8X_INV_FREQ = {}
def ad__adq8x_inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in ad__ADQ8X_INV_FREQ:
  if theta:
   ad__ADQ8X_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   ad__ADQ8X_INV_FREQ[key] = torch.zeros(32, device=device)
 return ad__ADQ8X_INV_FREQ[key]
def ad_adq8x_supported(cfg):
 return (cfg["q_len"] == 8 and not cfg["window"] and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
 and cfg["batch"] <= 1000)
def ad_adq8x_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None, variant=None, dbg=0, trace=None, nogate=0):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert L == 8 and cfg["head_dim"] == 64 and hq == 8 * hkv and hkv % 2 == 0
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 key = (str(dev), B, hq, hkv)
 sc = ad__ADQ8X_SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.empty((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  sc = ad__ADQ8X_SCRATCH[key] = (part, lse, nslots)
 part, lse, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 small = B <= ad_ADQ8X_SMALL_B or cfg["window"]
 assert small or not nogate, "AD_NOGATE: ad8c (B > ADQ8X_SMALL_B) has no no-gate mode"
 assert small, "dl-slim: ad8c removed (att8 serves q_len 8 full at B >= AT8_MIN_B)"
 fwd = ad__adq8x_ext().adq8x_forward
 fwd(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, ad__adq8x_inv_freq(theta, dev), part, lse, out, B, hq, hkv, cfg["page_size"],
 cfg["window"], 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]),
 G, ad_ADQ8X_MINCH, nslots, 0 if variant is None else variant, dbg,
 part if trace is None else trace, *((int(nogate),) if small else ()))
 return out
ad__ADBW_CPP = r"""
#include <torch/extension.h>
void adbw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor cnt,torch::Tensor out,
int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t bmul,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t nogate);
void adbw_set_dbg(torch::Tensor d);
"""
ad__ADBW_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define ADBW_NP 4
#define ADBW_NC 8

#define ADBW_NH 4

#define ADBW_NT ((ADBW_NP + ADBW_NC + ADBW_NH) * 32)
#define ADBW_T 64
#define ADBW_SB (ADBW_T * 256)

#define ADBW_S 8


#define ADBW_CAP 20480


#define ADBW_HMIN 2048


#define ADBW_SORTMIN 2048

#define ADBW_MAXP 2

#define ADBW_NBK 16

#define ADBW_NSB (ADBW_MAXP * ADBW_NBK)
#define ADBW_TMPB (((ADBW_CAP / 4 + 8) * 16 + 127) / 128 * 128)
#define ADBW_EPS 1e-5f

#define ADBW_TAU 8.f


#define ADBW_NOCOMP 0


#define ADBW_FB 10


#define ADBW_VSE 1


#define ADBW_GPRE 1


#define ADBW_PRED 0



#define ADBW_PFIRST 1


#define ADBW_NTPF 1


#define ADBW_QPF 0


#define ADBW_SBAT 1


#define ADBW_EZ 1


#define ADBW_QEARLY 1


#define ADBW_PF 1

#ifndef ADBW_QS
#define ADBW_QS 0
#endif
#ifndef ADBW_NOWAIT
#define ADBW_NOWAIT 0
#endif
#if ADBW_NOWAIT
#define ADBW_GDC_WAIT() do {} while (0)
#else
#define ADBW_GDC_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif

struct AdbwP{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
float*part;
float*lse;
int*cnt;
__nv_bfloat16*out;
int B,L,Hq,Hkv,ps,max_pages,rs,G,minch,nslots;
uint32_t bmul;
float scale2;
long long*dbg;
};

#define ADBW_DEV __device__ __forceinline__

#define ADBW_DBG 0




#define ADBW_STAMP(cond, k) do {} while (0)

ADBW_DEV uint32_t adbw_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
ADBW_DEV void adbw_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n): "memory");}
ADBW_DEV void adbw_mbar_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b): "memory");}
ADBW_DEV bool adbw_mbar_try(uint32_t b,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(b), "r"(par): "memory");
return ok!=0;
}
ADBW_DEV void adbw_mbar_wait(uint32_t b,int par){while(!adbw_mbar_try(b,par)){}}



#define ADBW_WAITACC(acc, call) call

ADBW_DEV void adbw_cp16(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src): "memory");
}
ADBW_DEV void adbw_cp16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(dst), "l"(src): "memory");
}


ADBW_DEV void adbw_cpkv(uint32_t kd,uint64_t ks,uint32_t vd,uint64_t vs,int r){
asm volatile("{\n .reg .pred q, z;\n setp.ge.s32 q, %4, -1;\n setp.lt.s32 z, %4, 0;\n"
" @q cp.async.cg.shared.global [%0], [%1], 16, z;\n"
" @q cp.async.cg.shared.global [%2], [%3], 16, z;\n}\n"
:: "r"(kd), "l"(ks), "r"(vd), "l"(vs), "r"(r): "memory");
}

ADBW_DEV void adbw_cpkv2(uint32_t kd,uint64_t ks,uint32_t vd,uint64_t vs,int r){
asm volatile("{\n .reg .pred q, z;\n setp.ge.s32 q, %4, 0;\n setp.eq.s32 z, %4, -1;\n"
" @q cp.async.cg.shared.global [%0], [%1], 16;\n"
" @q cp.async.cg.shared.global [%2], [%3], 16;\n"
" @z cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
" @z cp.async.cg.shared.global [%2], [%3], 16, 0;\n}\n"
:: "r"(kd), "l"(ks), "r"(vd), "l"(vs), "r"(r): "memory");
}

ADBW_DEV void adbw_pf2(const uint8_t*k,const uint8_t*v){
asm volatile("prefetch.global.L2 [%0];" :: "l"(k));asm volatile("prefetch.global.L2 [%0];" :: "l"(v));
}
ADBW_DEV uint64_t adbw_madw(uint32_t a,uint32_t b,uint64_t c){
uint64_t d;asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(d): "r"(a), "r"(b), "l"(c));return d;
}
ADBW_DEV void adbw_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b): "memory");}
ADBW_DEV void adbw_bar(int id,int n){asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n): "memory");}
ADBW_DEV uint4 adbw_lds128(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));return v;
}
ADBW_DEV uint2 adbw_lds64(uint32_t a){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y): "r"(a));return v;
}
ADBW_DEV void adbw_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v): "memory");}

ADBW_DEV float4 adbw_ldr4(const float*q){
float4 v;
asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w): "l"(q));
return v;
}
ADBW_DEV uint2 adbw_ldr2u(const void*q){
uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y): "l"(q));return v;
}
ADBW_DEV float adbw_ldr(const float*q){
float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v): "l"(q));return v;
}
ADBW_DEV float adbw_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
ADBW_DEV uint32_t adbw_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}

ADBW_DEV void adbw_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
ADBW_DEV void adbw_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
ADBW_DEV uint32_t adbw_movt(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y): "r"(x));return y;
}
ADBW_DEV uint32_t adbw_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
__device__ __noinline__ int adbw_row_slow(const int*ptab,int ps,int pos){
return __ldg(ptab+pos/ps)*ps+pos%ps;
}
ADBW_DEV int adbw_row(const int*ptab,int ps,int pos){
if(ps==1)return __ldg(ptab+pos);
return adbw_row_slow(ptab,ps,pos);
}

__device__ __noinline__ void adbw_ptload_slow(const int*page_table,int max_pages,int ps,uint32_t tmp_u,int nvt,
int nv0,int b1,int no0,int no1,int pa0,int pa1,int tid){
for(int v=tid;v<nvt;v+=ADBW_NT){
const int pc=v>=nv0,vv=v-(pc?nv0:0);
const int*ptab=page_table+(long long)(b1+pc)*max_pages;
int r4[4];
#pragma unroll
for(int e=0;e<4;e++){const int i=(pc?pa1:pa0)+4*vv+e;r4[e]=4*vv+e<(pc?no1:no0)?__ldg(ptab+i/ps)*ps+i%ps:0;}
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(tmp_u+16*v), "r"(r4[0]), "r"(r4[1]), "r"(r4[2]), "r"(r4[3]): "memory");
}
}

ADBW_DEV void adbw_prefix(const AdbwP&p,int*offs,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
const int n=b<p.B?p.seq_lens[b]+p.L:0;
int x=n;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B)offs[b]=carry+x-n;
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}

#define ADBW_XK 900




ADBW_DEV void adbw_wsplit(const AdbwP&p,int N,int&X,int&C){


X=min(ADBW_XK,N/(p.G*4));
const long long W=(long long)N+(long long)X*p.B;
int c=(int)((W+p.G-1)/p.G);
c=(c+15)&~15;
C=max(p.minch,c);
}

ADBW_DEV int adbw_winv(const int*offs,int B,int X,long long x){
int lo=0,hi=B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if((long long)offs[mid]+(long long)X*mid<=x)lo=mid;else hi=mid-1;}
const long long g=x-(long long)X*lo;
return(int)min(g,(long long)offs[lo+1]);
}
ADBW_DEV int adbw_chunk(const AdbwP&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}


ADBW_DEV int adbw_find(const int*offs,int B,int x){
int lo=0,hi=B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=x)lo=mid;else hi=mid-1;}
return lo;
}

struct AdbwChunk{int b,gs,ge,kind;};
ADBW_DEV bool adbw_next(AdbwChunk&c,const int*offs,int g1,int u1,int u2){
const int gs=c.ge;
if(gs>=g1)return false;
while(offs[c.b+1]<=gs)c.b++;
int ge=min(g1,offs[c.b+1]);
if(gs<u1){ge=min(ge,u1);c.kind=0;}
else if(gs<u2){ge=min(ge,u2);c.kind=1;}
else c.kind=0;
c.gs=gs;c.ge=ge;
return true;
}

template<int NG>
__global__ void __launch_bounds__(ADBW_NT,1)adbw_l1(AdbwP p){
extern __shared__ __align__(1024)uint8_t adbw_smem[];
uint8_t*ring=adbw_smem;
int*srow=(int*)(adbw_smem+ADBW_S*ADBW_SB);
float*mrg=(float*)(srow+ADBW_CAP);
float*mlb=mrg+6*8*64;
int*hist=(int*)(mlb+8*8*2);
uint64_t*bars=(uint64_t*)(hist+2*ADBW_NSB);
int*offs=(int*)(bars+2*ADBW_S+2);

asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
ADBW_STAMP(tid==0,0);



const int hg=blockIdx.y,w=blockIdx.x;
const uint32_t full0=adbw_su32(bars),empty0=full0+8*ADBW_S,ptb=full0+16*ADBW_S;
if(warp==0)adbw_prefix(p,offs,lane);

else{

uint16_t*cz=reinterpret_cast<uint16_t*>(adbw_smem+ADBW_TMPB);
#pragma unroll 8
for(int q=0;q<ADBW_NSB;q++)cz[q*ADBW_NT+((tid&255)<<1)+(tid>>8)]=0;
}

if(tid==32){
for(int s=0;s<ADBW_S;s++){adbw_mbar_init(full0+8*s,33);adbw_mbar_init(empty0+8*s,ADBW_NC);}
adbw_mbar_init(ptb,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
ADBW_STAMP(tid==0,1);
const int N=offs[p.B];
int X,C;
adbw_wsplit(p,N,X,C);
int g0,g1,blo,u1,u2;
if(p.B<=32){
const int ol=offs[lane<p.B?lane:p.B];
auto fwinv=[&](long long x)->int{
const int lo=__popc(__ballot_sync(~0u,lane<p.B&&(long long)ol+(long long)X*lane<=x))-1;
const int hs=__shfl_sync(~0u,ol,(lo+1)&31);
const long long g=x-(long long)X*lo;
return(int)min(g,(long long)(lo+1>=32?N:hs));
};
g0=fwinv((long long)w*C);g1=fwinv((long long)(w+1)*C);
if(g0>=g1)return;
blo=max(0,__popc(__ballot_sync(~0u,lane<p.B&&ol<=g0))-1);
u1=g1;u2=g1;
if(g1-g0>=ADBW_SORTMIN){
u1=g0;
const int ix=min(p.B,blo+ADBW_MAXP);
const int us=__shfl_sync(~0u,ol,ix&31);
u2=min(min(g1,u1+ADBW_CAP),ix>=32?N:us);
}
}else{
g0=adbw_winv(offs,p.B,X,(long long)w*C);g1=adbw_winv(offs,p.B,X,(long long)(w+1)*C);
if(g0>=g1)return;
blo=adbw_find(offs,p.B,g0);
u1=g1;u2=g1;
if(g1-g0>=ADBW_SORTMIN){
u1=g0;
const int b1=adbw_find(offs,p.B,u1);
u2=min(min(g1,u1+ADBW_CAP),offs[min(p.B,b1+ADBW_MAXP)]);
}
}
const int Hkv64=p.Hkv*64;
const uint32_t ring_u=adbw_su32(ring);
const float ksc=*p.k_scale;

const float vsc0=*p.v_scale;

const float sc=p.scale2*ksc;

uint4 qe0=make_uint4(0,0,0,0),qe1=qe0;
bool qe_ok=false;







if(u1<u2){
const int b1=blo;
int no_[2],npc_[2],pa_[2],seq_[2],lead_[2],nv_[2];
const int*vb_[2];
#pragma unroll
for(int pc=0;pc<2;pc++){
const int b=b1+pc;
const bool has=pc==0||(b<p.B&&offs[b]<u2);
const int a=has?max(u1,offs[b]):u2;
npc_[pc]=has?min(u2,offs[b+1])-a:0;
pa_[pc]=has?a-offs[b]:0;
seq_[pc]=has?offs[b+1]-offs[b]-p.L:0;
no_[pc]=max(0,min(npc_[pc],seq_[pc]-pa_[pc]));
const int*src=p.page_table+(long long)(has?b:0)*p.max_pages+pa_[pc];
lead_[pc]=p.ps==1?(int)((reinterpret_cast<uintptr_t>(src)>>2)&3):0;
vb_[pc]=src-lead_[pc];
nv_[pc]=no_[pc]>0?(no_[pc]+lead_[pc]+3)>>2:0;
}
const int nv0=nv_[0],nvt=nv0+nv_[1];
const uint32_t tmp_u=ring_u;
uint16_t*cnt=reinterpret_cast<uint16_t*>(adbw_smem+ADBW_TMPB);

if(warp==0){
#pragma unroll 8
for(int q=0;q<ADBW_NSB;q++)cnt[q*ADBW_NT+((tid&255)<<1)+(tid>>8)]=0;
}




const int J=(nvt+ADBW_NT-1)/ADBW_NT;

if(p.ps==1){
#pragma unroll 1
for(int gq=0;gq<4;gq++){
for(int j=(J*gq)>>2;j<(J*(gq+1))>>2;j++){
const int v=tid+j*ADBW_NT;
if(v<nvt){
const int*src=v<nv0?vb_[0]+4*v:vb_[1]+4*(v-nv0);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(tmp_u+16*v), "l"(src): "memory");
}
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
}else{
adbw_ptload_slow(p.page_table,p.max_pages,p.ps,tmp_u,nvt,nv0,b1,no_[0],no_[1],pa_[0],pa_[1],tid);
}
const uint32_t bmul=p.bmul;

const uint32_t cb0=adbw_su32(cnt)+4u*(tid&255);
const uint32_t cinc=1u<<((tid>>8)<<4);
auto hist4=[&](int jlo,int jhi){
for(int j=jlo;j<jhi;j++){
const int v=tid+j*ADBW_NT;
if(v>=nvt)break;
const int pc=v>=nv0,vv=v-(pc?nv0:0);
const int i0=4*vv-(pc?lead_[1]:lead_[0]),no=pc?no_[1]:no_[0];
const uint4 x=adbw_lds128(tmp_u+16*v);
const uint32_t xr[4]={x.x,x.y,x.z,x.w};
if(i0>=0&&i0+3<no){
#pragma unroll
for(int e=0;e<4;e++){const uint32_t a=cb0+((uint32_t)(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1))<<10);
asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(a), "r"(cinc): "memory");}
}else{
#pragma unroll
for(int e=0;e<4;e++)if(i0+e>=0&&i0+e<no){const uint32_t a=cb0+((uint32_t)(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1))<<10);
asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(a), "r"(cinc): "memory");}
}
}
};

#pragma unroll 1
for(int gq=0;gq<4;gq++){
if(gq==0)asm volatile("cp.async.wait_group 3;" ::: "memory");
else if(gq==1)asm volatile("cp.async.wait_group 2;" ::: "memory");
else if(gq==2)asm volatile("cp.async.wait_group 1;" ::: "memory");
else asm volatile("cp.async.wait_group 0;" ::: "memory");
hist4((J*gq)>>2,(J*(gq+1))>>2);
}
ADBW_STAMP(tid==0,3);
__syncthreads();
ADBW_STAMP(tid==0,4);

{
uint32_t*cw_w=reinterpret_cast<uint32_t*>(cnt);
int xs[2],ts[2];
#pragma unroll
for(int k=0;k<2;k++){const int bk=warp+16*k;int tot=0;
#pragma unroll
for(int q=0;q<8;q++){const uint32_t wv=cw_w[bk*256+lane+32*q];tot+=(wv&0xFFFF)+(wv>>16);}
int x=tot;
#pragma unroll
for(int o2=1;o2<32;o2<<=1){const int y=__shfl_up_sync(~0u,x,o2);if(lane>=o2)x+=y;}
xs[k]=x;ts[k]=tot;if(lane==31)hist[bk]=x;}
__syncthreads();
if(warp==0){
const int tot=lane<ADBW_NSB?hist[lane]:0;
int x=tot;
#pragma unroll
for(int o2=1;o2<32;o2<<=1){const int y=__shfl_up_sync(~0u,x,o2);if(lane>=o2)x+=y;}
if(lane<ADBW_NSB)hist[ADBW_NSB+lane]=x-tot+(lane>=ADBW_NBK?npc_[0]-no_[0]:0);
}
__syncthreads();
#pragma unroll
for(int k=0;k<2;k++){const int bk=warp+16*k;int run=hist[ADBW_NSB+bk]+xs[k]-ts[k];
uint32_t wv[8],lo[8];
#pragma unroll
for(int q=0;q<8;q++)wv[q]=cw_w[bk*256+lane+32*q];
#pragma unroll
for(int q=0;q<8;q++){lo[q]=run;run+=wv[q]&0xFFFF;}
#pragma unroll
for(int q=0;q<8;q++){cw_w[bk*256+lane+32*q]=lo[q]|((uint32_t)run<<16);run+=wv[q]>>16;}
}
__syncthreads();
}
ADBW_STAMP(tid==0,8);

if(warp>=ADBW_NP&&warp<ADBW_NP+ADBW_NC){

ADBW_GDC_WAIT();
const int cw_=warp-ADBW_NP;
const __nv_bfloat16*src=p.qkv+(long long)(blo*p.L)*p.rs+(hg*16+(cw_&1)*8+(lane>>2))*64+16*(lane&3);
qe0=*reinterpret_cast<const uint4*>(src);qe1=*reinterpret_cast<const uint4*>(src+8);
qe_ok=true;
}


const uint32_t csel=(tid>>8)?0x4432u:0x4410u,sr_u=adbw_su32(srow);
for(int j=0;j<J;j++){
const int v=tid+j*ADBW_NT;
if(v>=nvt)break;
const int pc=v>=nv0,vv=v-(pc?nv0:0);
const int i0=4*vv-(pc?lead_[1]:lead_[0]),no=pc?no_[1]:no_[0];
const uint4 x=adbw_lds128(tmp_u+16*v);
const uint32_t xr[4]={x.x,x.y,x.z,x.w};
if(i0>=0&&i0+3<no){
#pragma unroll
for(int e=0;e<4;e++){const int bk_=(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1));const uint32_t a=cb0+((uint32_t)bk_<<10);uint32_t old;
asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old): "r"(a), "r"(cinc): "memory");
asm volatile("st.shared.u32 [%0], %1;" :: "r"(sr_u+4u*__byte_perm(old,0,csel)), "r"(xr[e]): "memory");}
}else{
#pragma unroll
for(int e=0;e<4;e++)if(i0+e>=0&&i0+e<no){const int bk_=(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1));const uint32_t a=cb0+((uint32_t)bk_<<10);uint32_t old;
asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old): "r"(a), "r"(cinc): "memory");
asm volatile("st.shared.u32 [%0], %1;" :: "r"(sr_u+4u*__byte_perm(old,0,csel)), "r"(xr[e]): "memory");}
}
}
#pragma unroll
for(int pc=0;pc<2;pc++){
const int k0=pc?npc_[0]:0;
for(int i=no_[pc]+tid;i<npc_[pc];i+=ADBW_NT)srow[k0+i]=-2-(pa_[pc]+i-seq_[pc]);
}
__syncthreads();
ADBW_STAMP(tid==0,5);
}

auto adbw_producer=[&](){

const int sub=lane&7,tk=lane>>3;

const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc0;



const uint8_t*kgb=p.kc+hg*128+sub*16;
const uint8_t*vgb=p.vc+hg*128+sub*16;








AdbwChunk c;c.b=blo;c.ge=g0;
int gt=0;
long long pwait=0;
while(adbw_next(c,offs,g1,u1,u2)){
const int b=c.b,len=c.ge-c.gs,pos0=c.gs-offs[b];
const int seq=offs[b+1]-offs[b]-p.L;
const int nnew=max(0,(c.ge-offs[b])-max(pos0,seq)),nold=len-nnew;
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int*sl=srow+(c.gs-u1);
const int nt=(len+ADBW_T-1)/ADBW_T;
for(int ti=0;ti<nt;ti++,gt++){
if((gt%ADBW_NP)!=warp)continue;

int r01[2];
#pragma unroll
for(int hh=0;hh<2;hh++){
const int e=ti*ADBW_T+32*hh+lane;
int r=-1;
if(e<len){
if(c.kind==1)r=sl[e];
else if(e<nold)r=adbw_row(ptab,p.ps,pos0+e);
else r=-2-(pos0+e-seq);
}
r01[hh]=r;
}
const int slot=gt%ADBW_S;




const bool hasnew=ti*ADBW_T+ADBW_T>nold&&nnew>0;
uint2 nraw0=make_uint2(0,0),nraw1=make_uint2(0,0);
long long ncrow=0;
int ntok=0;
if(hasnew){
ADBW_GDC_WAIT();
ntok=max(ti*ADBW_T,nold)-ti*ADBW_T;
const int j=-2-__shfl_sync(~0u,(ntok>>5)?r01[1]:r01[0],ntok&31);
const int d0=(lane&15)*4,kvh=hg*2+(lane>>4);
const __nv_bfloat16*src=p.qkv+(long long)(b*p.L+j)*p.rs+(p.Hq+kvh)*64+d0;
nraw0=*reinterpret_cast<const uint2*>(src);
nraw1=*reinterpret_cast<const uint2*>(src+p.Hkv*64);
ncrow=p.cache_loc[b*p.L+j];
}

if(gt>=ADBW_S)ADBW_WAITACC(pwait,adbw_mbar_wait(empty0+8*slot,((gt/ADBW_S)-1)&1));
const uint32_t kd=ring_u+slot*ADBW_SB,vd=kd+ADBW_T*128;

















#pragma unroll
for(int it=0;it<ADBW_T/4;it++){
const int tok=it*4+tk;
const int r=__shfl_sync(~0u,r01[it>>3],((it&7)<<2)+tk);
const uint32_t ko=kd+tok*128+((sub^((tok&1)<<2))<<4);
const uint32_t vo=vd+tok*128+((sub^(((tok>>1)&3)<<1))<<4);
if(r>=0){
const long long go=(long long)r*Hkv64;
adbw_cp16(ko,kgb+go);
adbw_cp16(vo,vgb+go);
}else if(r==-1){
adbw_cp16z(ko,p.kc);
adbw_cp16z(vo,p.vc);
}
}

adbw_cp_arrive(full0+8*slot);

if(hasnew){
const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
#pragma unroll
for(int isv=0;isv<2;isv++){
const uint2 raw=isv?nraw1:nraw0;
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
if(!isv){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS)*ksc_inv;
x0*=r;x1*=r;x2*=r;x3*=r;
}else{
x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;
}
const uint32_t packed=adbw_f2_e4m3x2(x0,x1)|(adbw_f2_e4m3x2(x2,x3)<<16);
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+ncrow*Hkv64+kvh*64+d0)=packed;
const int ch=hl*4+(d0>>4);
const int swz=isv?(((ntok>>1)&3)<<1):((ntok&1)<<2);
adbw_sts32((isv?vd:kd)+ntok*128+((ch^swz)<<4)+(d0&15),packed);
}
}


































__syncwarp();
if(lane==0)adbw_mbar_arrive(full0+8*slot);
ADBW_STAMP(lane==0&&gt==0,6);
}
}
ADBW_STAMP(lane==0&&warp==0,10);
if(ADBW_DBG&&lane==0&&warp==0)p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*16+11]=pwait;
};
auto adbw_consumer=[&](){

const int cw=warp-ADBW_NP,h=cw&1,kq=cw>>1;
const int g=lane>>2,t=lane&3;
uint4 qr0=qe0,qr1=qe1;
if(!qe_ok){
ADBW_GDC_WAIT();
const __nv_bfloat16*src=p.qkv+(long long)(blo*p.L)*p.rs+(hg*16+h*8+g)*64+16*t;
qr0=*reinterpret_cast<const uint4*>(src);qr1=*reinterpret_cast<const uint4*>(src+8);
}
uint32_t qf[8];
float o[4][4];
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f,nm0=0.f,nm1=0.f;
const float thr_add=ADBW_TAU/sc;
const int k0=kq*16;
const int kswz=((h*4+t)^((g&1)<<2))<<4;
const int tA=k0+2*t;
const int voff=(((h*4+(g>>1))^((t&3)<<1))<<4)+((g&1)<<3);
AdbwChunk c;c.b=blo;c.ge=g0;
int gt=0;
long long cwait=0;
while(adbw_next(c,offs,g1,u1,u2)){
const int b=c.b,len=c.ge-c.gs;
const int nt=(len+ADBW_T-1)/ADBW_T;
if(c.gs==max(g0,offs[b])){

uint4 r0=qr0,r1=qr1;

if(b!=blo){
const __nv_bfloat16*src=p.qkv+(long long)(b*p.L)*p.rs+(hg*16+h*8+g)*64+16*t;
r0=*reinterpret_cast<const uint4*>(src);r1=*reinterpret_cast<const uint4*>(src+8);
}

const uint32_t wv[8]={r0.x,r0.y,r0.z,r0.w,r1.x,r1.y,r1.z,r1.w};
float x[16];
#pragma unroll
for(int i=0;i<8;i++){
const __nv_bfloat162 v2=*reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
x[2*i]=__low2float(v2);x[2*i+1]=__high2float(v2);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS);
#pragma unroll
for(int i=0;i<4;i++){
#if ADBW_QS
qf[2*i]=adbw_h2(x[4*i]*r,x[4*i+1]*r);qf[2*i+1]=adbw_h2(x[4*i+2]*r,x[4*i+3]*r);
#else
const uint32_t pk=adbw_f2_e4m3x2(x[4*i]*r,x[4*i+1]*r)|(adbw_f2_e4m3x2(x[4*i+2]*r,x[4*i+3]*r)<<16);
adbw_cvt2(pk,qf[2*i],qf[2*i+1]);
#endif
}
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
m0=m1=-1e30f;l0=l1=0.f;nm0=nm1=1e30f*sc;
}
for(int ti=0;ti<nt;ti++,gt++){
const int slot=gt%ADBW_S;
ADBW_WAITACC(cwait,adbw_mbar_wait(full0+8*slot,(gt/ADBW_S)&1));
if(ADBW_NOCOMP){__syncwarp();if(lane==0)adbw_mbar_arrive(empty0+8*slot);continue;}
const uint32_t Ks=ring_u+slot*ADBW_SB,Vs=Ks+ADBW_T*128;

float sa[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=adbw_lds128(Ks+(k0+g)*128+kswz);
const uint4 kb=adbw_lds128(Ks+(k0+8+g)*128+kswz);
uint32_t a0[4],a1[4],a2[4],a3[4];
adbw_cvt2(ka.x,a0[0],a0[2]);adbw_cvt2(kb.x,a0[1],a0[3]);
adbw_cvt2(ka.y,a1[0],a1[2]);adbw_cvt2(kb.y,a1[1],a1[3]);
adbw_cvt2(ka.z,a2[0],a2[2]);adbw_cvt2(kb.z,a2[1],a2[3]);
adbw_cvt2(ka.w,a3[0],a3[2]);adbw_cvt2(kb.w,a3[1],a3[3]);
float s2[4]={0.f,0.f,0.f,0.f};
adbw_mma16(sa,a0,qf[0],qf[1]);
adbw_mma16(s2,a1,qf[2],qf[3]);
adbw_mma16(sa,a2,qf[4],qf[5]);
adbw_mma16(s2,a3,qf[6],qf[7]);
sa[0]+=s2[0];sa[1]+=s2[1];sa[2]+=s2[2];sa[3]+=s2[3];
}
const int nval=len-ti*ADBW_T;
if(nval<ADBW_T){
if(k0+g>=nval){sa[0]=-INFINITY;sa[1]=-INFINITY;}
if(k0+8+g>=nval){sa[2]=-INFINITY;sa[3]=-INFINITY;}
}
if(__any_sync(~0u,fmaxf(sa[0],sa[2])>m0+thr_add||fmaxf(sa[1],sa[3])>m1+thr_add)){
float x0=fmaxf(sa[0],sa[2]),x1=fmaxf(sa[1],sa[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float c0=adbw_ex2((m0-n0)*sc),c1=adbw_ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
l0*=c0;l1*=c1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=c0;o[i][2]*=c0;o[i][1]*=c1;o[i][3]*=c1;}
}
const float p0=adbw_ex2(fmaf(sa[0],sc,nm0)),p1=adbw_ex2(fmaf(sa[1],sc,nm1));
const float p2=adbw_ex2(fmaf(sa[2],sc,nm0)),p3=adbw_ex2(fmaf(sa[3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=adbw_movt(adbw_h2(p0,p1)),pb1=adbw_movt(adbw_h2(p2,p3));
{
const uint2 vA=adbw_lds64(Vs+tA*128+voff),vB=adbw_lds64(Vs+(tA+1)*128+voff);
const uint2 vC=adbw_lds64(Vs+(tA+8)*128+voff),vD=adbw_lds64(Vs+(tA+9)*128+voff);
uint32_t a[4][4];
adbw_cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
adbw_cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
adbw_cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
adbw_cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
adbw_cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
adbw_cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
adbw_cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
adbw_cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)adbw_mma16(o[mt],a[mt],pb0,pb1);
}
__syncwarp();
if(lane==0)adbw_mbar_arrive(empty0+8*slot);
ADBW_STAMP(cw==0&&lane==0&&gt==0,7);
}
if(c.ge==min(g1,offs[b+1])){
ADBW_STAMP(cw==0&&lane==0,13);








float lt0=l0,lt1=l1;
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
lt0+=__shfl_xor_sync(~0u,lt0,sh);
lt1+=__shfl_xor_sync(~0u,lt1,sh);
}
if(kq>0){
#pragma unroll
for(int e=0;e<2;e++){
float4*rp=reinterpret_cast<float4*>(mrg+((cw-2)*8+2*t+e)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
}
if(g==0){
mlb[(cw*8+2*t)*2]=m0*sc;mlb[(cw*8+2*t)*2+1]=lt0;
mlb[(cw*8+2*t+1)*2]=m1*sc;mlb[(cw*8+2*t+1)*2+1]=lt1;
}
}
adbw_bar(1,ADBW_NC*32);
if(kq==0){
#pragma unroll
for(int e=0;e<2;e++){
const int hh=2*t+e;
const float msc=(e?m1:m0)*sc;
float M=msc,ms[4],ls[4];
#pragma unroll
for(int k=1;k<4;k++){
const int ow=cw+2*k;
ms[k]=mlb[(ow*8+hh)*2];ls[k]=mlb[(ow*8+hh)*2+1];
M=fmaxf(M,ms[k]);
}
const float f0=adbw_ex2(msc-M);
float lt=(e?lt1:lt0)*f0;
float acc[8];
#pragma unroll
for(int i=0;i<4;i++){acc[i]=o[i][e]*f0;acc[4+i]=o[i][2+e]*f0;}
#pragma unroll
for(int k=1;k<4;k++){
const int ow=cw+2*k;
const float fk=adbw_ex2(ms[k]-M);
lt+=ls[k]*fk;
const float4*rp=reinterpret_cast<const float4*>(mrg+((ow-2)*8+hh)*64+8*g);
const float4 u=rp[0],v=rp[1];
acc[0]+=u.x*fk;acc[1]+=u.y*fk;acc[2]+=u.z*fk;acc[3]+=u.w*fk;
acc[4]+=v.x*fk;acc[5]+=v.y*fk;acc[6]+=v.z*fk;acc[7]+=v.w*fk;
}
const float inv=lt>0.f?1.f/lt:0.f;
const long long prow=(long long)(hg*p.nslots+w+b)*16+h*8+hh;
float4*dst=reinterpret_cast<float4*>(p.part+prow*64+8*g);
dst[0]=make_float4(acc[0]*inv,acc[1]*inv,acc[2]*inv,acc[3]*inv);
dst[1]=make_float4(acc[4]*inv,acc[5]*inv,acc[6]*inv,acc[7]*inv);
if(g==0)p.lse[prow]=lt>0.f?M+__log2f(lt):-INFINITY;
}
}
adbw_bar(1,ADBW_NC*32);

const int wlo=(int)(((long long)offs[b]+(long long)X*b)/C),whi=(int)(((long long)offs[b+1]-1+(long long)X*b)/C);
const int ns=whi-wlo+1;
if(cw==0&&lane==0){
int last=1;
if(ns>1){
int old;
asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old): "l"(p.cnt+hg*p.B+b): "memory");
last=old==ns-1;
if(last)asm volatile("st.relaxed.gpu.s32 [%0], %1;" :: "l"(p.cnt+hg*p.B+b), "r"(0): "memory");
}
mlb[0]=__int_as_float(last);
}
adbw_bar(1,ADBW_NC*32);
if(__float_as_int(mlb[0])){
ADBW_STAMP(cw==0&&lane==0,14);

const int ct=cw*32+lane,hl=ct>>4,ln=ct&15;
const long long rb=(long long)(hg*p.nslots+wlo+b)*16+hl;
const __nv_bfloat16*gsrc=p.qkv+(long long)b*p.rs+(p.Hq+2*p.Hkv)*64+(hg*16+hl)*64+ln*4;


uint2 graw;
if constexpr(!NG)graw=adbw_ldr2u(gsrc);
const float vscf=adbw_ldr(p.v_scale);

float mm=-INFINITY,ll=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
for(int u0=0;u0<ns;u0+=ADBW_FB){
float ls[ADBW_FB];
float4 ov[ADBW_FB];
#pragma unroll
for(int u=0;u<ADBW_FB;u++){
const int i=min(u0+u,ns-1);
ls[u]=adbw_ldr(p.lse+rb+(long long)i*16);
ov[u]=adbw_ldr4(p.part+(rb+(long long)i*16)*64+ln*4);
}
float M=mm;
#pragma unroll
for(int u=0;u<ADBW_FB;u++)if(u0+u<ns)M=fmaxf(M,ls[u]);
if(M>-INFINITY){
const float f=mm>-INFINITY?adbw_ex2(mm-M):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;ll*=f;
#pragma unroll
for(int u=0;u<ADBW_FB;u++){
if(u0+u<ns&&ls[u]>-INFINITY){
const float wgt=adbw_ex2(ls[u]-M);
acc.x+=ov[u].x*wgt;acc.y+=ov[u].y*wgt;acc.z+=ov[u].z*wgt;acc.w+=ov[u].w*wgt;
ll+=wgt;
}
}
mm=M;
}
}



const float scv=ll>0.f?vscf/ll:0.f;
acc.x*=scv;acc.y*=scv;acc.z*=scv;acc.w*=scv;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS);




float s0=1.f,s1=1.f,s2=1.f,s3=1.f;
if constexpr(!NG){
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));
s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));
}
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);
uint2 ov2;
ov2.x=*reinterpret_cast<const uint32_t*>(&o01);ov2.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)b*p.Hq*64+(hg*16+hl)*64+ln*4)=ov2;
ADBW_STAMP(cw==0&&lane==0,2);
}
}
}
ADBW_STAMP(cw==0&&lane==0,9);
if(ADBW_DBG&&cw==0&&lane==0)p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*16+12]=cwait;
};

if(warp>=ADBW_NP+ADBW_NC)return;
if(warp>=ADBW_NP)adbw_consumer();else adbw_producer();



}


static long long*adbw_dbg_host=nullptr;
void adbw_set_dbg(torch::Tensor d){adbw_dbg_host=(long long*)d.data_ptr<int64_t>();}

static int adbw_smem_bytes(int B){
static_assert(ADBW_TMPB+ADBW_NSB*ADBW_NT*2<=ADBW_S*ADBW_SB, "tmp and the sort counters must fit in the ring");
return ADBW_S*ADBW_SB+ADBW_CAP*4+(6*8*64+8*8*2)*4+2*ADBW_NSB*4+
(2*ADBW_S+2)*8+(B+1)*4;
}

void adbw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor cnt,torch::Tensor out,
int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t bmul,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t nogate){
AdbwP p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.cnt=cnt.data_ptr<int>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.L=L;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.bmul=(uint32_t)bmul;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=adbw_dbg_host;
auto stream=at::cuda::getCurrentCUDAStream();
TORCH_CHECK(L==1, "adbw: q_len 1 only in this version");
const int smem=adbw_smem_bytes((int)B);
void(*kern)(AdbwP)=nogate?adbw_l1<1>:adbw_l1<0>;
static int set0=0,set1=0;
int&set=nogate?set1:set0;
if(set!=smem){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);set=smem;}

cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G,Hkv/2);
cfg.blockDim=dim3(ADBW_NT);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,kern,p);
}
"""
ad__ADBW_EXT = None
ad__ADBW_LOCK = threading.Lock()
def ad__adbw_ext():
 global ad__ADBW_EXT
 with ad__ADBW_LOCK:
  if ad__ADBW_EXT is None:
   major, minor = torch.cuda.get_device_capability()
   arch = f"{major}.{minor}" + ("a" if major == 9 else "")
   saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
   os.environ["TORCH_CUDA_ARCH_LIST"] = arch
   try:
    flags = ["-O3", "-lineinfo"] + os.environ.get("ADBW_FLAGS", "").split() + (["-DADBW_QS=1"] if (ad_AD_QSPLIT and ad_AD_QS_ADBW) else [])
    tag = hashlib.sha1((ad__ADBW_CPP + ad__ADBW_CUDA + " ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("ADBW_PTXAS_V"):
     flags.append("-Xptxas=-v")
    ad__ADBW_EXT = load_inline(name=f"adbw_{major}{minor}_{tag}", cpp_sources=ad__ADBW_CPP,
 cuda_sources=ad__ADBW_CUDA,
 functions=["adbw_forward", "adbw_set_dbg"],
 extra_cuda_cflags=flags, verbose=bool(os.environ.get("ADBW_VERBOSE")))
   finally:
    if saved is None:
     os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
     os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return ad__ADBW_EXT
ad__ADBW_MINCH = 64
ad__ADBW_NBK = int(next((f.split("=")[1] for f in os.environ.get("ADBW_FLAGS", "").split() if f.startswith("-DADBW_NBK=")), 16))
ad__ADBW_SCRATCH = {}
def ad_adbw_supported(cfg):
 return (cfg["window"] == 0 and cfg["q_len"] == 1 and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
 and cfg["batch"] <= 1024)
def ad_adbw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None, nogate=0):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert ad_adbw_supported(cfg)
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 key = (str(dev), B, L, hq, hkv)
 sc = ad__ADBW_SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.empty((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  cnt = torch.zeros((hkv // 2) * B, dtype=torch.int32, device=dev)
  sc = ad__ADBW_SCRATCH[key] = (part, lse, cnt, nslots)
 part, lse, cnt, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 ps = cfg["page_size"]
 rows = k_cache.shape[0] * ps
 bmul = min((ad__ADBW_NBK << 32) // max(rows, 1), (1 << 32) - 1)
 ad__adbw_ext().adbw_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, part, lse, cnt, out, B, L, hq, hkv, ps, bmul, float(cfg["qk_scale_factor"]),
 float(cfg["sm_scale"]), G, ad__ADBW_MINCH, nslots, int(nogate))
 return out
ad__A1_CPP = r"""
#include <torch/extension.h>
void a1_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor gsig,torch::Tensor out,torch::Tensor dbg,
int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,
int64_t G,int64_t C,int64_t mode);
"""
ad__A1_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>


#define A1_NTL 13

#define A1_NT 512
#define A1_TB 16384
#define A1_PTS 10240
#define A1_TOFF 13824
#define A1_EPS 1e-5f
#define A1_SENT 0xffffffffu
#define A1_BNT 120

#define A1_TAU 8.f

#ifndef A1_DBG
#define A1_DBG 0
#endif

#define A1_NOCOMP 0


#define A1_NI 4


#define A1_CARVE 1

#ifndef A1_QS
#define A1_QS 0
#endif
#ifndef A1_NOWAIT
#define A1_NOWAIT 0
#endif
#if A1_NOWAIT
#define A1_WAIT() do {} while (0)
#else
#define A1_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif

struct A1P{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
float*part;
float*lse;
float*gsig;
__nv_bfloat16*out;
long long*dbg;
int Hq,Hkv,ps,max_pages,rs,G,C,L,ptv;
float scale2;
};

#define A1_DEV __device__ __forceinline__
#if A1_DBG
#define A1_ST(cond, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 32 + (k)] = t_; } } while (0)
#else
#define A1_ST(cond, k) do {} while (0)
#endif
#if A1_DBG
#define A1_STX(cond, i, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(i) * 32 + (k)] = t_; } } while (0)
#else
#define A1_STX(cond, i, k) do {} while (0)
#endif
A1_DEV uint32_t a1_su32(const void*q){return(uint32_t)__cvta_generic_to_shared(q);}
A1_DEV void a1_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n): "memory");}
A1_DEV bool a1_mbar_try(uint32_t b,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(b), "r"(par): "memory");
return ok!=0;
}
A1_DEV void a1_mbar_wait(uint32_t b,int par){while(!a1_mbar_try(b,par)){}}

#define RX_EF 1

A1_DEV void a1_cp16(uint32_t dst,const void*src){

uint64_t pol;
asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol): "memory");



}
A1_DEV void a1_cp4(uint32_t dst,const void*src){
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b): "memory");}
A1_DEV uint4 a1_lds128(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));return v;
}
A1_DEV uint2 a1_lds64(uint32_t a){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y): "r"(a));return v;
}
A1_DEV float a1_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
A1_DEV uint32_t a1_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
A1_DEV void a1_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
A1_DEV void a1_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
A1_DEV uint32_t a1_movt(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y): "r"(x));return y;
}
A1_DEV uint32_t a1_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
A1_DEV uint32_t a1_ldr32(const void*a){uint32_t v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v): "l"(a): "memory");return v;}
A1_DEV uint2 a1_ldr64(const void*a){uint2 v;asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y): "l"(a): "memory");return v;}
A1_DEV uint4 a1_ldr128(const void*a){uint4 v;asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "l"(a): "memory");return v;}
A1_DEV void a1_mbar_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b): "memory");}

A1_DEV float2 a1_e4m3x2_f2(uint32_t v){
uint32_t h;asm("{.reg .b16 l;\n cvt.u16.u32 l, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(h): "r"(v));
return __half22float2(*reinterpret_cast<__half2*>(&h));
}



__device__ __noinline__ void a1_newtok(const __nv_bfloat16*qkv,uint8_t*kc,uint8_t*vc,float*gsig,int Hq,int Hkv,
uint32_t tile0,uint32_t bar0,int jnt,int hg,int cw,int lane,
float ksc,float vsc,const long long*scrow){
const __nv_bfloat16*row=qkv;
if(cw<2){
const int hh=lane>>4,d=4*(lane&15);
const uint2 raw=*reinterpret_cast<const uint2*>(row+(Hq+cw*Hkv+hg*2+hh)*64+d);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x),x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
const float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float r;
if(cw==0){
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
r=rsqrtf(ss*(1.f/64.f)+A1_EPS)/ksc;
}else{
r=1.f/vsc;
}
const uint32_t e8=a1_f2_e4m3x2(x0*r,x1*r)|(a1_f2_e4m3x2(x2*r,x3*r)<<16);
const int tj=jnt>>6,rj=jnt&63,b=hh*64+d,ch=b>>4;
const int sw=cw==0?((ch^((rj&1)<<2))<<4):8192+((ch^(((rj>>1)&3)<<1))<<4);
asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile0+tj*A1_TB+rj*128+sw+(b&15)), "r"(e8): "memory");
a1_mbar_arrive(bar0+A1_BNT);
if(lane==0)asm volatile("cp.async.wait_all;" ::: "memory");
__syncwarp();
const long long crow=scrow[cw];
*reinterpret_cast<uint32_t*>((cw==0?kc:vc)+crow*(Hkv*64)+(hg*2+hh)*64+d)=e8;
}else{
const int tt=(cw-2)*32+lane,hd=tt>>3,d=8*(tt&7);
const uint4 raw=*reinterpret_cast<const uint4*>(row+(Hq+2*Hkv+hg*16+hd)*64+d);
const uint32_t wv[4]={raw.x,raw.y,raw.z,raw.w};
float gv[8];
#pragma unroll
for(int i=0;i<4;i++){
const __nv_bfloat162 g2=*reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
gv[2*i]=__fdividef(1.f,1.f+__expf(-__low2float(g2)));
gv[2*i+1]=__fdividef(1.f,1.f+__expf(-__high2float(g2)));
}
float4*gp=reinterpret_cast<float4*>(gsig+(hg*16+hd)*64+d);
gp[0]=make_float4(gv[0],gv[1],gv[2],gv[3]);
gp[1]=make_float4(gv[4],gv[5],gv[6],gv[7]);
}
}

__global__ void __launch_bounds__(A1_NT,2)a1_main(A1P p){


constexpr int NI=A1_NI,NC=16-A1_NI,NJB=NC/2,NIT=NI*32,RPT=64*8/NIT;
extern __shared__ __align__(1024)uint8_t a1_sm[];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
A1_ST(tid==0,0);
const int hg=blockIdx.y,w=blockIdx.x;
const int Pc=p.max_pages*p.ps-p.L;
const int k0=w*p.C;
const int nk=max(0,min(p.C,Pc-k0));
const int ntb=(nk+64)>>6;
const uint32_t bar0=a1_su32(a1_sm),tile0=bar0+A1_TOFF;
const int sl=__ldg(p.seq_lens);
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
const int nv=max(0,min(nk,sl-k0));

const int wnt=min(sl/p.C,(int)gridDim.x-1);
const int jnt=w==wnt?sl-k0:-1;
const int ntl=(max(nk,jnt+1)+63)>>6;
int*spt=reinterpret_cast<int*>(a1_sm+A1_PTS);
const bool ptv=p.ps==1&&p.ptv;
if(warp<NI&&ptv){

for(int v=tid;v<(nk>>2);v+=NIT)a1_cp16(bar0+A1_PTS+16*v,p.page_table+k0+4*v);
if(tid<(nk&3))a1_cp4(bar0+A1_PTS+4*((nk&~3)+tid),p.page_table+k0+(nk&~3)+tid);
}
if(tid==0){
#pragma unroll 1
for(int t=0;t<ntb;t++)a1_mbar_init(bar0+8*t,NIT);
a1_mbar_init(bar0+A1_BNT,64);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
A1_ST(tid==0,1);
if(warp<NI){
asm volatile("cp.async.wait_all;" ::: "memory");
asm volatile("bar.sync 1, %0;" :: "r"(NIT): "memory");
const int sub=tid&7;
const int Hkv64=p.Hkv*64;
const uint8_t*kgb=p.kc+hg*128+sub*16;
const uint8_t*vgb=p.vc+hg*128+sub*16;
#pragma unroll 1
for(int t=0;t<ntl;t++){
#pragma unroll
for(int r=0;r<RPT;r++){
const int tok=(tid>>3)+r*(NIT/8);
const uint32_t ko=tile0+t*A1_TB+tok*128+((sub^((tok&1)<<2))<<4);
const uint32_t vo=ko-((sub^((tok&1)<<2))<<4)+8192+((sub^(((tok>>1)&3)<<1))<<4);
const int j=t*64+tok;
if(j<nv){
const int pos=k0+j;
const int row=ptv?spt[j]:p.ps==1?__ldg(p.page_table+pos):__ldg(p.page_table+pos/p.ps)*p.ps+pos%p.ps;
const long long go=(long long)row*Hkv64;
a1_cp16(ko,kgb+go);
a1_cp16(vo,vgb+go);
}else if(j!=jnt){
a1_cp16z(ko,p.kc);
a1_cp16z(vo,p.vc);
}
}
a1_cp_arrive(bar0+8*t);
}
A1_ST(tid==0,2);
}

const int cw=warp-NI,h=cw&1,jb=cw>>1,g=lane>>2,t4=lane&3;
float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
const float sc=p.scale2*ksc;
if(warp>=NI){
long long*scrow=reinterpret_cast<long long*>(a1_sm+A1_PTS-16);
if(jnt>=0&&cw<2&&lane==0)
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(a1_su32(scrow+cw)), "l"(p.cache_loc): "memory");
A1_WAIT();
if(jnt>=0&&cw<6)a1_newtok(p.qkv,p.kc,p.vc,p.gsig,p.Hq,p.Hkv,tile0,bar0,jnt,hg,cw,lane,ksc,vsc,scrow);
uint4 qr0,qr1;
{
const __nv_bfloat16*src=p.qkv+(hg*16+h*8+g)*64+16*t4;
qr0=*reinterpret_cast<const uint4*>(src);qr1=*reinterpret_cast<const uint4*>(src+8);
}

uint32_t qf[8];
{
const uint32_t wv[8]={qr0.x,qr0.y,qr0.z,qr0.w,qr1.x,qr1.y,qr1.z,qr1.w};
float x[16];
#pragma unroll
for(int i=0;i<8;i++){
const __nv_bfloat162 v2=*reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
x[2*i]=__low2float(v2);x[2*i+1]=__high2float(v2);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
#pragma unroll
for(int i=0;i<4;i++){
#if A1_QS
qf[2*i]=a1_h2(x[4*i]*r,x[4*i+1]*r);qf[2*i+1]=a1_h2(x[4*i+2]*r,x[4*i+3]*r);
#else
const uint32_t pk=a1_f2_e4m3x2(x[4*i]*r,x[4*i+1]*r)|(a1_f2_e4m3x2(x[4*i+2]*r,x[4*i+3]*r)<<16);
a1_cvt2(pk,qf[2*i],qf[2*i+1]);
#endif
}
}
A1_ST(tid==NIT,3);
float nm0=1e30f*sc,nm1=1e30f*sc;
const float thr_add=A1_TAU/sc;
const int kswz=((h*4+t4)^((g&1)<<2))<<4;
const int voff=(((h*4+(g>>1))^((t4&3)<<1))<<4)+((g&1)<<3);
const int nve=nv+(jnt>=0?1:0);
const int nblk=(nve+15)>>4;
for(int b=jb;b<nblk;b+=NJB){
const int t=b>>2,kb=(b&3)*16;
a1_mbar_wait(bar0+8*t,0);
if(b==(jnt>>4))a1_mbar_wait(bar0+A1_BNT,0);
A1_ST(b==jb&&lane==0&&cw==0,8);
A1_ST(b==nblk-1&&lane==0,9);
if(A1_NOCOMP)continue;
const uint32_t Ks=tile0+t*A1_TB,Vs=Ks+8192;
float sa[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=a1_lds128(Ks+(kb+g)*128+kswz);
const uint4 kc=a1_lds128(Ks+(kb+8+g)*128+kswz);
uint32_t a0[4],a1[4],a2[4],a3[4];
a1_cvt2(ka.x,a0[0],a0[2]);a1_cvt2(kc.x,a0[1],a0[3]);
a1_cvt2(ka.y,a1[0],a1[2]);a1_cvt2(kc.y,a1[1],a1[3]);
a1_cvt2(ka.z,a2[0],a2[2]);a1_cvt2(kc.z,a2[1],a2[3]);
a1_cvt2(ka.w,a3[0],a3[2]);a1_cvt2(kc.w,a3[1],a3[3]);
float s2[4]={0.f,0.f,0.f,0.f};
a1_mma16(sa,a0,qf[0],qf[1]);
a1_mma16(s2,a1,qf[2],qf[3]);
a1_mma16(sa,a2,qf[4],qf[5]);
a1_mma16(s2,a3,qf[6],qf[7]);
sa[0]+=s2[0];sa[1]+=s2[1];sa[2]+=s2[2];sa[3]+=s2[3];
}
const int nval=nve-t*64-kb;
if(nval<16){
if(g>=nval){sa[0]=-INFINITY;sa[1]=-INFINITY;}
if(8+g>=nval){sa[2]=-INFINITY;sa[3]=-INFINITY;}
}
if(__any_sync(~0u,fmaxf(sa[0],sa[2])>m0+thr_add||fmaxf(sa[1],sa[3])>m1+thr_add)){
float x0=fmaxf(sa[0],sa[2]),x1=fmaxf(sa[1],sa[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float c0=a1_ex2((m0-n0)*sc),c1=a1_ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
l0*=c0;l1*=c1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=c0;o[i][2]*=c0;o[i][1]*=c1;o[i][3]*=c1;}
}
const float p0=a1_ex2(fmaf(sa[0],sc,nm0)),p1=a1_ex2(fmaf(sa[1],sc,nm1));
const float p2=a1_ex2(fmaf(sa[2],sc,nm0)),p3=a1_ex2(fmaf(sa[3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=a1_movt(a1_h2(p0,p1)),pb1=a1_movt(a1_h2(p2,p3));
{
const int tA=kb+2*t4;
const uint2 vA=a1_lds64(Vs+tA*128+voff),vB=a1_lds64(Vs+(tA+1)*128+voff);
const uint2 vC=a1_lds64(Vs+(tA+8)*128+voff),vD=a1_lds64(Vs+(tA+9)*128+voff);
uint32_t a[4][4];
a1_cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
a1_cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
a1_cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
a1_cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
a1_cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
a1_cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
a1_cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
a1_cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)a1_mma16(o[mt],a[mt],pb0,pb1);
}
}
}

float lt0=l0,lt1=l1;
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
lt0+=__shfl_xor_sync(~0u,lt0,sh);
lt1+=__shfl_xor_sync(~0u,lt1,sh);
}
A1_ST(tid==NIT,4);
asm volatile("cp.async.wait_all;" ::: "memory");
__syncthreads();
A1_ST(tid==0,5);
float*mo=reinterpret_cast<float*>(a1_sm+A1_TOFF);
float*ml=mo+NC*8*64;
if(warp>=NI){
#pragma unroll
for(int e=0;e<2;e++){
float4*rp=reinterpret_cast<float4*>(mo+(cw*8+2*t4+e)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
}
if(g==0){
ml[(cw*8+2*t4)*2]=m0*sc;ml[(cw*8+2*t4)*2+1]=lt0;
ml[(cw*8+2*t4+1)*2]=m1*sc;ml[(cw*8+2*t4+1)*2+1]=lt1;
}
}
__syncthreads();
A1_ST(tid==0,7);
{
const int hh=tid>>8,qh=(tid>>5)&7,d=2*lane;
float M=-INFINITY;
#pragma unroll
for(int j=0;j<NJB;j++)M=fmaxf(M,ml[((j*2+hh)*8+qh)*2]);
float Ls=0.f,a0=0.f,a1=0.f;
#pragma unroll
for(int j=0;j<NJB;j++){
const int wi=j*2+hh;
const float f=a1_ex2(ml[(wi*8+qh)*2]-M);
Ls+=ml[(wi*8+qh)*2+1]*f;
const float2 v=*reinterpret_cast<const float2*>(mo+(wi*8+qh)*64+d);
a0+=v.x*f;a1+=v.y*f;
}
const float inv=Ls>0.f?1.f/Ls:0.f;
const long long prow=(long long)(hg*16+hh*8+qh)*p.G+w;
*reinterpret_cast<float2*>(p.part+prow*64+d)=make_float2(a0*inv,a1*inv);
if(lane==0)p.lse[prow]=Ls>0.f?M+__log2f(Ls):-INFINITY;
}
A1_ST(tid==0,6);
}






#define A1_NP 5

#define A1_DTH 2

__global__ void __maxnreg__(56)a1_comb(A1P p){
constexpr int NW=16;
__shared__ __align__(16)float sm_a[NW][64];
__shared__ float sm_l[NW],sm_m[NW];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,hf=lane>>4;
const int hq=blockIdx.x,G=p.G;
const int dbx=G*(p.Hkv/2)+hq;
A1_STX(tid==0,dbx,0);

float*rp=p.part+((long long)hq*G+warp+16*hf)*64+4*(lane&15);
float*lse=p.lse+(long long)hq*G+warp;
float*gp=p.gsig+hq*64+2*lane;
const float vsc=__ldg(p.v_scale);
const int nr=warp<G?(G-warp+15)>>4:0;
const unsigned all=(1u<<nr)-1;
float m=-INFINITY,l=0.f;
float4 a=make_float4(0.f,0.f,0.f,0.f);
uint4 ob[A1_NP];
#pragma unroll
for(int j=0;j<A1_NP;j++)ob[j]=make_uint4(0u,0u,0u,0u);
A1_WAIT();
A1_STX(tid==0,dbx,4);
const uint32_t lb=((all>>lane)&1)?*(const uint32_t*)(lse+16*lane):0xff800000u;
#pragma unroll
for(int j=0;j<A1_NP;j++)if((all>>(2*j+hf))&1)ob[j]=*(const uint4*)(rp+j*32*64);
const uint2 gb=warp==0?*(const uint2*)gp:make_uint2(0u,0u);
#pragma unroll
for(int j=0;j<A1_NP;j++){
const bool mine=(all>>(2*j+hf))&1;
const float lsv=__uint_as_float(__shfl_sync(~0u,lb,2*j+hf));
const float ls=mine?lsv:-INFINITY;
const float mn=fmaxf(m,ls);
const float f=m==mn?1.f:a1_ex2(m-mn),wg=ls>-INFINITY?a1_ex2(ls-mn):0.f;
a.x=a.x*f+(wg!=0.f?__uint_as_float(ob[j].x)*wg:0.f);
a.y=a.y*f+(wg!=0.f?__uint_as_float(ob[j].y)*wg:0.f);
a.z=a.z*f+(wg!=0.f?__uint_as_float(ob[j].z)*wg:0.f);
a.w=a.w*f+(wg!=0.f?__uint_as_float(ob[j].w)*wg:0.f);
l=l*f+wg;
m=mn;
}
{
const float mo=__shfl_xor_sync(~0u,m,16),mn=fmaxf(m,mo);
const float f=mn>-INFINITY?a1_ex2(m-mn):0.f;
a.x*=f;a.y*=f;a.z*=f;a.w*=f;l*=f;
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
m=mn;
}
A1_STX(lane==0,dbx,8+warp);
if(lane<16)*reinterpret_cast<float4*>(&sm_a[warp][4*lane])=a;
if(lane==0){sm_m[warp]=m;sm_l[warp]=l;}
__syncthreads();
A1_STX(tid==0,dbx,2);
if(warp==0){
float M=-INFINITY;
#pragma unroll
for(int k=0;k<NW;k++)M=fmaxf(M,sm_m[k]);
float x0=0.f,x1=0.f,L=0.f;
#pragma unroll
for(int k=0;k<NW;k++){
const float f=a1_ex2(sm_m[k]-M);
const float2 v=*reinterpret_cast<const float2*>(&sm_a[k][2*lane]);
x0+=v.x*f;x1+=v.y*f;L+=sm_l[k]*f;
}
const float s=__fdividef(vsc,L);
x0*=s;x1*=s;
float ss=x0*x0+x1*x1;
#pragma unroll
for(int sh=1;sh<32;sh<<=1)ss+=__shfl_xor_sync(~0u,ss,sh);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
A1_STX(tid==0,dbx,3);
*reinterpret_cast<__nv_bfloat162*>(p.out+hq*64+2*lane)=
__floats2bfloat162_rn(x0*r*__uint_as_float(gb.x),x1*r*__uint_as_float(gb.y));
}
A1_STX(tid==0,dbx,1);
}

void a1_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor gsig,torch::Tensor out,torch::Tensor dbg,
int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,
int64_t G,int64_t C,int64_t mode){
A1P p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.gsig=gsig.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());
p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.C=C;p.L=L;
p.ptv=(reinterpret_cast<uintptr_t>(p.page_table)&15)==0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();
const int ntl=(int)((C+64)/64);
const int smem=A1_TOFF+(ntl<3?3:ntl)*A1_TB;
static int smem_set=0;
if(smem>smem_set){
cudaFuncSetAttribute(a1_main,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
smem_set=smem;
}
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(a1_comb,cudaFuncAttributePreferredSharedMemoryCarveout,100);

cudaFuncSetAttribute(a1_main,cudaFuncAttributePreferredSharedMemoryCarveout,100);

carve=true;
}
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)G,(unsigned)(Hkv/2));
cfg.blockDim=dim3(A1_NT);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cfg.attrs=attr;cfg.numAttrs=1;
if(!(mode&8))cudaLaunchKernelEx(&cfg,a1_main,p);
if(mode&4)return;
cfg.gridDim=dim3((unsigned)Hq);
cfg.blockDim=dim3(512);
cfg.dynamicSmemBytes=0;
cudaLaunchKernelEx(&cfg,a1_comb,p);
}
"""
ad__A1_EXT = None
ad__A1_LOCK = threading.Lock()
ad_A1_NTL = 13
def ad__a1_ext():
 global ad__A1_EXT
 with ad__A1_LOCK:
  if ad__A1_EXT is None:
   major, minor = torch.cuda.get_device_capability()
   arch = f"{major}.{minor}" + ("a" if major == 9 else "")
   saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
   os.environ["TORCH_CUDA_ARCH_LIST"] = arch
   try:
    flags = ["-O3", "-lineinfo"] + os.environ.get("A1_FLAGS", "").split() + (["-DA1_QS=1"] if (ad_AD_QSPLIT and ad_AD_QS_A1) else [])
    tag = hashlib.sha1((ad__A1_CPP + ad__A1_CUDA + " ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("A1_PTXAS_V"):
     flags.append("-Xptxas=-v")
    ad__A1_EXT = load_inline(name=f"att1d_{major}{minor}_{tag}", cpp_sources=ad__A1_CPP, cuda_sources=ad__A1_CUDA,
 functions=["a1_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("A1_VERBOSE")))
   finally:
    if saved is None:
     os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
     os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return ad__A1_EXT
ad__A1_SCRATCH = {}
ad_A1_MODE = int(os.environ.get("A1_MODE", "0"))
ad_A1_DBG = {}
def ad__a1_split(cfg, max_pages, G):
 pc = max_pages * cfg["page_size"] - cfg["q_len"]
 c = (pc + G - 1) // G
 return (c + 15) & ~15
def ad_a1_supported(cfg, max_pages=None, G=132):
 if not (cfg["window"] == 0 and cfg["q_len"] == 1 and cfg["batch"] == 1 and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0):
  return False
 if G > 160:
  return False
 if max_pages is not None and ad__a1_split(cfg, max_pages, G) + 1 > ad_A1_NTL * 64:
  return False
 return True
def ad_a1_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 C = ad__a1_split(cfg, page_table.shape[1], G)
 assert ad_a1_supported(cfg) and C + 1 <= ad_A1_NTL * 64
 key = (str(dev), hq, hkv)
 sc = ad__A1_SCRATCH.get(key)
 if sc is None:
  part = torch.full((hq * G * 64,), -1, dtype=torch.int32, device=dev).view(torch.float32)
  lse = torch.full((hq * G,), -1, dtype=torch.int32, device=dev).view(torch.float32)
  gsig = torch.full((hq * 64,), -1, dtype=torch.int32, device=dev).view(torch.float32)
  dbg = torch.zeros(((hkv // 2) * G + hq) * 32 + 32 * 1024, dtype=torch.int64, device=dev)
  sc = ad__A1_SCRATCH[key] = (part, lse, gsig, dbg)
  ad_A1_DBG[key] = dbg
 part, lse, gsig, dbg = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 ad__a1_ext().a1_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 part, lse, gsig, out, dbg, L, hq, hkv, cfg["page_size"], float(cfg["qk_scale_factor"]),
 float(cfg["sm_scale"]), G, C, ad_A1_MODE)
 return out
def ad__at8_wgmma_src():
 out = []
 regs = ",".join(f"%{i}" for i in range(64))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(64))
 out.append(
 "AT8_DEV void at8_qk128(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int acc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %69, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {{{regs}}}, {{%64,%65,%66,%67}}, %68, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'
 "}\n")
 regs = ",".join(f"%{i}" for i in range(36))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(36))
 out.append(
 "AT8_DEV void at8_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'
 f'    : {outs}\n'
 '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
 "}\n")
 return "".join(out)
ad__AT8_CPP = r"""
#include <torch/extension.h>
void at8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t dbg,
torch::Tensor trace);
"""
ad__AT8_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define AT8_DEV __device__ __forceinline__
#define AT8_EPS 1e-5f
#define AT8_L 8

#define AT8_PDL 1


#define AT8_SUSP 20000


#define AT8_STG 4


#define AT8_NVT 4


#define AT8_LA 3


#define AT8_PEN 1024







#define AT8_OFF -3.f


#define AT8_TH 11.5f


#define AT8_PREG 96


#define AT8_TREG 80


#define AT8F_LIN 0


#define AT8F_PP 0

#ifndef AT8_QSPLIT
#define AT8_QSPLIT 0
#endif

#define AT8_CREG 168


#define AQS_PVF AT8_QSPLIT


struct AT8Params{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*part;
float*lse;
__nv_bfloat16*out;
int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;
int pen;
float scale2;
int dbg;
long long*trace;
};
__device__ int at8_ep[4];
__device__ int at8_fl[2048];

AT8_DEV uint32_t at8_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
AT8_DEV void at8_cp16(uint32_t dst,const void*src,int n){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n): "memory");
}
template<int DBG>AT8_DEV void at8_cp16f(uint32_t dst,const void*src){
if constexpr(DBG&1)asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(src): "memory");
else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src): "memory");
}
AT8_DEV void at8_cp_arrive(uint32_t bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar): "memory");
}
AT8_DEV void at8_mbar_init(uint32_t bar,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(n): "memory");
}
AT8_DEV void at8_mbar_arrive(uint32_t bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar): "memory");
}
AT8_DEV bool at8_try_wait(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par): "memory");
return ok!=0;
}
AT8_DEV bool at8_try_wait_h(uint32_t bar,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar), "r"(par), "r"(AT8_SUSP): "memory");
return ok!=0;
}
AT8_DEV void at8_wait_h(uint32_t bar,int par){while(!at8_try_wait_h(bar,par)){}}
AT8_DEV void at8_wait_sleep(uint32_t bar,int par){
while(!at8_try_wait(bar,par))__nanosleep(256);
}
#ifdef AT8_NOWAIT
AT8_DEV void at8_pdl_wait(){}
#else
AT8_DEV void at8_pdl_wait(){asm volatile("griddepcontrol.wait;" ::: "memory");}
#endif
AT8_DEV void at8_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
AT8_DEV void at8_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
AT8_DEV void at8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n): "memory");}
AT8_DEV void at8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
AT8_DEV void at8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>AT8_DEV void at8_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");}
template<int N>AT8_DEV void at8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}
AT8_DEV void at8_pinpa(uint32_t(&x)[4][4]){
#pragma unroll
for(int i=0;i<4;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("" : "+r"(x[i][j])::"memory");
}

AT8_DEV uint64_t at8_desc(uint32_t saddr){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)1<<16)|(64ull<<32)|(1ull<<62);
}
AT8_DEV void at8_ldsm_t4(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3): "r"(a): "memory");
}
AT8_DEV void at8_stsm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3): "memory");
}
AT8_DEV void at8_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v): "memory");}
AT8_DEV uint32_t at8_h2(float lo,float hi){uint32_t r;asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r): "f"(hi), "f"(lo));return r;}
AT8_DEV uint32_t at8_hmax(uint32_t a,uint32_t b){uint32_t r;asm("max.f16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
AT8_DEV uint32_t at8_hfma(uint32_t a,uint32_t b,uint32_t c){uint32_t r;asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r): "r"(a), "r"(b), "r"(c));return r;}
AT8_DEV float at8_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
AT8_DEV uint32_t at8_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
#if AT8_QSPLIT

AT8_DEV uint32_t at8_qlo(uint32_t pk,float x0,float x1,float x2,float x3){
uint32_t h01,h23;
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(h01), "=r"(h23): "r"(pk));
const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));
return at8_f2_e4m3x2(x0-f01.x,x1-f01.y)|(at8_f2_e4m3x2(x2-f23.x,x3-f23.y)<<16);
}
#endif

AT8_DEV void at8_sincos(float pos,float invf,float*sn,float*cs){
const float ang=__fmul_rn(pos,invf);
const double k=rint((double)ang*0.15915494309189535);
const float r=(float)fma(-k,6.283185307179586,(double)ang);
__sincosf(r,sn,cs);
}

@@WGMMA@@






#define AT8_TS(k, tt) do {} while (0)



AT8_DEV void at8_range(const AT8Params&p,int seq,int&n,int&st){



n=seq;

st=0;
}


AT8_DEV void at8_prefix(const AT8Params&p,int*offs,int*sst,int*sseq,int lane){
int carry=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+lane;
int n=0,st=0,seq=0;
if(b<p.B){seq=p.seq_lens[b];at8_range(p,seq,n,st);}
const int nw=b<p.B?n+p.pen:0;
int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}
if(b<p.B){offs[b]=carry+x-nw;if(sst){sst[b]=st;sseq[b]=seq;}}
carry+=__shfl_sync(~0u,x,31);
}
if(lane==0)offs[p.B]=carry;
}

AT8_DEV int at8_chunk(const AT8Params&p,int N){
int c=(N+p.G-1)/p.G;
c=(c+15)&~15;
return max(p.minch,c);
}


struct AT8Cur{int b,ti,nt,sg0,sg1,seq;};

AT8_DEV int at8_lds(const int*a){int v;asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v): "r"(at8_su32(a)));return v;}
template<int TT>
AT8_DEV void at8_cur_set(AT8Cur&c,const int*offs,const int*sst,const int*sseq,const int*gsm,int pen){
const int g0=at8_lds(gsm),g1=at8_lds(gsm+1);
c.seq=sseq[c.b];
const int st=sst[c.b];
const int rs0=offs[c.b]+pen;
c.sg0=max(g0,rs0)-rs0+st;
c.sg1=min(g1,offs[c.b+1])-rs0+st;
c.nt=(c.sg1-c.sg0+TT-1)/TT;
}
template<int TT>
AT8_DEV void at8_cur_adv(AT8Cur&c,int k,int bend,const int*offs,const int*sst,const int*sseq,const int*gsm,int pen){
c.ti+=k;
while(c.b<bend&&c.ti>=c.nt){
c.ti-=c.nt;
c.b++;
if(c.b<bend)at8_cur_set<TT>(c,offs,sst,sseq,gsm,pen);
}
}

AT8_DEV int at8_count_tiles(const int*offs,int blo,int bend,int g0,int g1,int pen){
int n=0;
for(int b=blo;b<bend;b++){
const int rs0=offs[b]+pen;
n+=(min(g1,offs[b+1])-max(g0,rs0)+127)/128;
}
return n;
}

template<int STG,int NVT,int PREG,int CREG,int DBG>
__global__ void __launch_bounds__(512,1)at8_main(AT8Params p){
constexpr int TT=128;
constexpr int SLOT=TT*256;
constexpr int VTH=72*128;
constexpr int VTB=2*VTH;
extern __shared__ uint8_t at8_smem_raw[];
uint8_t*smem=at8_smem_raw+((1024u-(at8_su32(at8_smem_raw)&1023u))&1023u);
uint8_t*vt=smem+STG*SLOT;
uint64_t*bars=(uint64_t*)(vt+NVT*VTB);
int*offs=(int*)(bars+2*STG+2*NVT);
int*sst=offs+(p.B+1);
int*sseq=sst+p.B;
int*rowbuf=sseq+p.B;
float*sc2s=(float*)(rowbuf+4*128);
int*gsm=(int*)(sc2s+1);
const uint32_t land0=at8_su32(bars),empty0=land0+8*STG,vfull0=empty0+8*STG,vte0=vfull0+8*NVT;
const uint32_t ring0=at8_su32(smem),vt0=at8_su32(vt);

const int fe=*(volatile int*)(at8_ep+1)+1;
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int hg=blockIdx.y,w=blockIdx.x;
if(warp==0)at8_prefix(p,offs,sst,sseq,lane);

for(int i=tid*16;i<NVT*VTB;i+=512*16){
const uint32_t v=((i%VTH)>=64*128)?0x38383838u:0u;
*reinterpret_cast<uint4*>(vt+i)=make_uint4(v,v,v,v);
}
at8_fence_async();
if(tid==32){
for(int s=0;s<STG;s++){at8_mbar_init(land0+8*s,132);at8_mbar_init(empty0+8*s,12);}
for(int s=0;s<NVT;s++){at8_mbar_init(vfull0+8*s,4);at8_mbar_init(vte0+8*s,8);}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
const int N=offs[p.B];
const int chunk=at8_chunk(p,N);
if(w*chunk>=N){if(tid==0){const int fe0=fe;asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(at8_fl+hg*p.G+w), "r"(fe0): "memory");}if(blockIdx.x==0&&blockIdx.y==0&&tid==0){at8_pdl_wait();asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(at8_ep): "memory");}return;}
const int g0=w*chunk,g1=min(N,g0+chunk);
if(tid==0){gsm[0]=g0;gsm[1]=g1;}
__syncthreads();
int blo=0;
{
int lo=0,hi=p.B-1;
while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}
blo=lo;
}
int bend=blo;
while(bend<p.B&&offs[bend]+p.pen<g1)bend++;
const int Hkv64=p.Hkv*64;

if(warp<4){
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PREG));
const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);



const int sub=lane&7,r4=lane>>3,q0=32*warp;


const uint32_t koff=hg*128+sub*16;
#define AT8_ROWL (at8_su32(rowbuf) + (q0 + lane) * 4)
auto clamp_pos=[&](const AT8Cur&cc)->int{
return max(0,min(cc.sg0+cc.ti*TT+q0+lane,min(cc.seq,cc.sg1)-1));
};
auto prefetch_row=[&](const AT8Cur&cc,int k){
const int pos=clamp_pos(cc);
const int*src=p.page_table+(long long)min(cc.b,p.B-1)*p.max_pages+(p.ps==1?pos:pos/p.ps);
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(AT8_ROWL+(k&3)*512), "l"(src): "memory");
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
AT8Cur gc;
gc.b=blo;gc.ti=0;
gc.nt=0;gc.sg0=0;gc.sg1=1;gc.seq=1;
if(blo<bend){at8_cur_set<TT>(gc,offs,sst,sseq,gsm,p.pen);at8_cur_adv<TT>(gc,0,bend,offs,sst,sseq,gsm,p.pen);}
AT8Cur pc=gc;
#pragma unroll 1
for(int k=0;k<4;k++){prefetch_row(pc,k);at8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,gsm,p.pen);}
for(int gti=0;gti<ntiles;gti++){
{

const int slot=gti%STG;
AT8_TS(0,gti);
if(gti>=STG)at8_wait_h(empty0+8*slot,((gti/STG)-1)&1);
AT8_TS(1,gti);
const uint32_t kd=ring0+slot*SLOT,ldl=land0+8*slot;
int rA;
{
asm volatile("cp.async.wait_group 3;\n" ::: "memory");
uint32_t e;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(e): "r"(AT8_ROWL+(gti&3)*512): "memory");
rA=p.ps==1?(int)e:(int)e*p.ps+clamp_pos(gc)%p.ps;
}
const int tbase=gc.sg0+gc.ti*TT;
const int ngather=gc.sg1-tbase;
uint32_t lb0,lb1;
asm volatile("mov.b32 %0, %1;" : "=r"(lb0): "r"((uint32_t)((q0+r4)*128+((sub^r4)<<4))));
asm volatile("mov.b32 %0, %1;" : "=r"(lb1): "r"((uint32_t)((q0+r4)*128+((sub^(r4+4))<<4))));
const uint32_t kb0=kd+lb0,kb1=kd+lb1;
if(ngather>=q0+32){
#pragma unroll
for(int it=0;it<8;it++){
const int row=__shfl_sync(~0u,rA,it*4+r4);
const size_t ro=(size_t)(uint32_t)row*(uint32_t)Hkv64+koff;
const uint32_t dk=(it&1?kb1:kb0)+it*512;
at8_cp16f<DBG>(dk,p.kc+ro);
at8_cp16f<DBG>(dk+TT*128,p.vc+ro);
}
}else{
#pragma unroll
for(int it=0;it<8;it++){
const int tok=q0+it*4+r4;
const int row=__shfl_sync(~0u,rA,it*4+r4);
const size_t ro=(size_t)(uint32_t)row*(uint32_t)Hkv64+koff;
{
const int n=(tok<ngather&&!(DBG&1))?16:0;
const uint32_t dk=(it&1?kb1:kb0)+it*512;
at8_cp16(dk,p.kc+ro,n);
at8_cp16(dk+TT*128,p.vc+ro,n);
}
}
}
at8_cp_arrive(ldl);
__syncwarp();
if(lane==0)at8_mbar_arrive(ldl);
AT8_TS(2,gti);
prefetch_row(pc,gti);
at8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,gsm,p.pen);
at8_cur_adv<TT>(gc,1,bend,offs,sst,sseq,gsm,p.pen);
}
}
}else if(warp>=12){



asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(AT8_TREG));
const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);
const int tw=warp-12,th=tw>>1;
const int qm=lane>>3,rr=lane&7;
const int dsel=((qm&1)==0)?(rr<4?2*rr:2*rr+1):(rr<4?2*rr+1:2*rr);
const uint32_t selA=(lane>>2)<4?0x6420u:0x7531u,selB=selA^0x1111u;
for(int gt=0;gt<ntiles;gt++){
const int slot=gt%STG,vb=gt%NVT;
at8_wait_h(land0+8*slot,(gt/STG)&1);
if(gt>=NVT)at8_wait_h(vte0+8*vb,((gt/NVT)-1)&1);
if constexpr((DBG&2)==0){
uint32_t w[2][4][4];
#pragma unroll
for(int db=0;db<2;db++){
const int wl=2*(tw&1)+db;
const uint32_t la=ring0+slot*SLOT+TT*128+lane*128+((((th*4+wl)^(lane&7)))<<4);
#pragma unroll
for(int kb=0;kb<4;kb++)at8_ldsm_t4(la+kb*4096,w[db][kb][0],w[db][kb][1],w[db][kb][2],w[db][kb][3]);
}
#pragma unroll
for(int db=0;db<2;db++){
const int wl=2*(tw&1)+db;
const uint32_t sa=vt0+vb*VTB+th*VTH+wl*2048+dsel*128+(((qm>>1)^(dsel&7))<<4);
#pragma unroll
for(int kb=0;kb<4;kb++)
at8_stsm4(sa^(kb<<5),__byte_perm(w[db][kb][0],w[db][kb][1],selA),__byte_perm(w[db][kb][0],w[db][kb][1],selB),
__byte_perm(w[db][kb][2],w[db][kb][3],selA),__byte_perm(w[db][kb][2],w[db][kb][3],selB));
}
}
at8_fence_async();
__syncwarp();
if(lane==0){at8_mbar_arrive(empty0+8*slot);at8_mbar_arrive(vfull0+8*vb);}
}
}else{

asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CREG));
const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);
const int h=(warp-4)>>2,wl=(warp-4)&3;
const int g=lane>>2,t=lane&3;
if(AT8F_PP&&h==1&&ntiles>0)at8_bar_arrive(1,256);
at8_pdl_wait();
if(blockIdx.x==0&&blockIdx.y==0&&tid==128)asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(at8_ep): "memory");
const float scale2=p.scale2*(*p.k_scale);
const float sc2c=scale2;
if(tid==128)*sc2s=scale2;
int gt=0;
uint32_t pa[4][4];
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;
float s[64];




if constexpr((DBG&2)!=0){
{
for(int i=0;i<ntiles;i++){
at8_wait_h(vfull0+8*(i%NVT),(i/NVT)&1);
__syncwarp();
if(lane==0){at8_mbar_arrive(empty0+8*(i%STG));at8_mbar_arrive(vte0+8*(i%NVT));}
}
return;
}
}
for(int b=blo;b<bend;b++){
const int seq=sseq[b],st=sst[b];
const int rs0=offs[b]+p.pen;
const int sg0=max(at8_lds(gsm),rs0)-rs0+st;
const int sg1=min(at8_lds(gsm+1),offs[b+1])-rs0+st;
const int nt=(sg1-sg0+TT-1)/TT;








uint32_t qa[2][4];
#if AT8_QSPLIT
uint32_t ql[2][4];
#endif
{
const int qh=hg*16+h*8+g;
#pragma unroll
for(int rr=0;rr<2;rr++){
const int tok=2*wl+rr;
const __nv_bfloat16*src=p.qkv+(long long)(b*AT8_L+tok)*p.rs+qh*64+4*t;
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const uint2 raw=*reinterpret_cast<const uint2*>(src+16*q4);
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){
const int d=16*q4+4*t+2*pr;
float sn,cs;
at8_sincos(fp,p.inv_freq[d>>1],&sn,&cs);
const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];
x[4*q4+2*pr]=a0*cs-a1*sn;
x[4*q4+2*pr+1]=a0*sn+a1*cs;
}
}
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=at8_f2_e4m3x2(x[4*q4],x[4*q4+1])|(at8_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);
qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
#if AT8_QSPLIT
{
uint32_t pl[4];
#pragma unroll
for(int q4=0;q4<4;q4++)pl[q4]=at8_qlo(pk[q4],x[4*q4],x[4*q4+1],x[4*q4+2],x[4*q4+3]);
ql[0][rr]=pl[0];ql[0][2+rr]=pl[1];ql[1][rr]=pl[2];ql[1][2+rr]=pl[3];
}
#endif
}
}

const int tA=2*wl,tB=2*wl+1;
const int lo0=p.window?(seq+tA-p.window+1):0,lo1=p.window?(seq+tB-p.window+1):0;
const int hi0=min(seq+tA,sg1-1),hi1=min(seq+tB,sg1-1);
const int lo_max=p.window?(seq+AT8_L-p.window):0;
const int hi_min=min(seq,sg1-1);
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f,of0=0.f,of1=0.f,mx0=0.f,mx1=0.f;




auto local_max=[&](int ti)->bool{
const int tbase=sg0+ti*TT;
if((tbase<lo_max)||(tbase+TT-1>hi_min)){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}
float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){
ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));
mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));
}
mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]))*sc2c;
mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]))*sc2c;
return __any_sync(~0u,mx0>m0+AT8_TH||mx1>m1+AT8_TH);
};
auto local_max_nomask=[&](){
float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){
ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));
mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));
}
mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]))*sc2c;
mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]))*sc2c;
};

auto bump_max=[&](float&c0,float&c1){
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float mn0=fmaxf(mx0,m0),mn1=fmaxf(mx1,m1);
c0=at8_ex2(m0-mn0);c1=at8_ex2(m1-mn1);
m0=mn0;m1=mn1;
of0=AT8_OFF-mn0;of1=AT8_OFF-mn1;
};

{
const int slot=gt%STG;
at8_wait_h(vfull0+8*(gt%NVT),(gt/NVT)&1);
at8_wg_fence();
const uint64_t kdesc=at8_desc(ring0+slot*SLOT+h*64);
at8_qk128(s,qa[0],kdesc,0);
at8_qk128(s,qa[1],kdesc+2,1);
#if AT8_QSPLIT
at8_qk128(s,ql[0],kdesc,1);
at8_qk128(s,ql[1],kdesc+2,1);
#endif
at8_wg_commit();
at8_wg_wait<0>();
at8_pin(s);
__syncwarp();
if(lane==0)at8_mbar_arrive(empty0+8*slot);
float c0,c1;
local_max(0);
bump_max(c0,c1);
}



auto exps_lin=[&](float sc8)->uint32_t{
const float zo0=fmaf(of0,8.f,1592.f),zo1=fmaf(of1,8.f,1592.f);
uint32_t hm=0x66006600u;
#pragma unroll
for(int ks=0;ks<4;ks++){
uint32_t hh[8];
#pragma unroll
for(int pr=0;pr<8;pr++){
const int q=2*pr,j=4*ks+(q>>2),e=q&3;
const float zo=(e<2)?zo0:zo1;
uint32_t x=at8_h2(fmaf(s[4*j+e],sc8,zo),fmaf(s[4*j+e+1],sc8,zo));
x=at8_hmax(x,at8_hfma(x,0x38003800u,0x62086208u));
x=at8_hmax(x,at8_hfma(x,0x34003400u,0x64846484u));
x=at8_hmax(x,0x66006600u);
hm=at8_hmax(hm,x);
hh[pr]=x;
}
pa[ks][0]=__byte_perm(hh[0],hh[2],0x6420);
pa[ks][1]=__byte_perm(hh[1],hh[3],0x6420);
pa[ks][2]=__byte_perm(hh[4],hh[6],0x6420);
pa[ks][3]=__byte_perm(hh[5],hh[7],0x6420);
}
return hm;
};
auto exps=[&](float sc2){
#pragma unroll
for(int ks=0;ks<4;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
pp[q]=at8_ex2(fmaf(s[4*j+e],sc2,(e<2)?of0:of1));
}
pa[ks][0]=at8_f2_e4m3x2(pp[0],pp[1])|(at8_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=at8_f2_e4m3x2(pp[2],pp[3])|(at8_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=at8_f2_e4m3x2(pp[8],pp[9])|(at8_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=at8_f2_e4m3x2(pp[10],pp[11])|(at8_f2_e4m3x2(pp[14],pp[15])<<16);
}
};
for(int ti=0;ti<nt;ti++,gt++){




float sc2=sc2c;
if(AT8F_PP){
at8_bar(1+h,256);
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(sc2): "r"(at8_su32(sc2s)): "memory");
}
AT8_TS(2,gt);
const bool nx=ti+1<nt;
const int vj=gt%NVT,slotn=(gt+1)%STG;
AT8_TS(4,gt);
bool bump;
{
const int tbase=sg0+ti*TT;
if(ti>0&&((tbase<lo_max)||(tbase+TT-1>hi_min))){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tbase+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}



exps(sc2);




uint32_t sat=0;
#pragma unroll
for(int ks=0;ks<4;ks++)
#pragma unroll
for(int r=0;r<4;r++)sat|=AT8F_LIN?0u:pa[ks][r]+0x04040404u;



if(AT8F_PP&&!(h==1&&gt==ntiles-1))at8_bar_arrive(1+(h^1)+(int)((sat&0x7f7f7f7fu)>>31),256);



bump=__any_sync(~0u,(sat&0x80808080u)!=0u);

}
AT8_TS(0,gt);
if(bump){
float c0,c1;
local_max_nomask();
bump_max(c0,c1);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}



exps(sc2);

}
AT8_TS(3,gt);


#if AQS_PVF
const uint64_t vdesc=at8_desc(vt0+vj*VTB+h*VTH);
at8_pin(o);
at8_wg_fence();
#pragma unroll
for(int ks=0;ks<4;ks++)at8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
at8_wg_commit();
if(nx)at8_wait_h(vfull0+8*((gt+1)%NVT),((gt+1)/NVT)&1);
const uint64_t kdesc=at8_desc(nx?ring0+slotn*SLOT+h*64:vt0+vj*VTB);
at8_wg_fence();
at8_qk128(s,qa[0],kdesc,0);
at8_qk128(s,qa[1],kdesc+2,1);
#if AT8_QSPLIT
at8_qk128(s,ql[0],kdesc,1);
at8_qk128(s,ql[1],kdesc+2,1);
#endif
at8_wg_commit();
#else
if(nx)at8_wait_h(vfull0+8*((gt+1)%NVT),((gt+1)/NVT)&1);
const uint64_t kdesc=at8_desc(nx?ring0+slotn*SLOT+h*64:vt0+vj*VTB);
const uint64_t vdesc=at8_desc(vt0+vj*VTB+h*VTH);
at8_pin(o);
at8_wg_fence();
at8_qk128(s,qa[0],kdesc,0);
at8_qk128(s,qa[1],kdesc+2,1);
#if AT8_QSPLIT
at8_qk128(s,ql[0],kdesc,1);
at8_qk128(s,ql[1],kdesc+2,1);
#endif
#pragma unroll
for(int ks=0;ks<4;ks++)at8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));
at8_wg_commit();
#endif
AT8_TS(7,gt);



#if AQS_PVF
at8_wg_wait<1>();
at8_pin(o);
at8_pinpa(pa);
__syncwarp();
if(lane==0)at8_mbar_arrive(vte0+8*vj);
at8_wg_wait<0>();
at8_pin(s);
#if AT8_QSPLIT
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int jq=0;jq<4;jq++)asm volatile("" : "+r"(ql[i][jq])::"memory");
#endif
__syncwarp();
if(lane==0&&nx)at8_mbar_arrive(empty0+8*slotn);
#else
at8_wg_wait<0>();
at8_pin(s);
at8_pin(o);
at8_pinpa(pa);
#if AT8_QSPLIT
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int jq=0;jq<4;jq++)asm volatile("" : "+r"(ql[i][jq])::"memory");
#endif
AT8_TS(5,gt);
__syncwarp();
if(lane==0){at8_mbar_arrive(vte0+8*vj);if(nx)at8_mbar_arrive(empty0+8*slotn);}
#endif

AT8_TS(6,gt);
}

const float l0=o[32],l1=o[34];
const float inv0=l0>0.f?1.f/l0:0.f,inv1=l1>0.f?1.f/l1:0.f;
const int slotp=w+b;
const long long prA=((long long)(hg*p.nslots+slotp)*AT8_L+tA)*16+h*8+g;
const long long prB=((long long)(hg*p.nslots+slotp)*AT8_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);
*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);
}
if(t==0){
p.lse[prA]=l0>0.f?m0+__log2f(l0)-AT8_OFF:-INFINITY;
p.lse[prB]=l1>0.f?m1+__log2f(l1)-AT8_OFF:-INFINITY;
}
}
__threadfence();
at8_bar(5,256);
if(tid==128)asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(at8_fl+hg*p.G+w), "r"(fe): "memory");
}
}

AT8_DEV float at8_e4m3f(uint32_t byte2){
uint32_t h;asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h): "h"((unsigned short)byte2));
return __half2float(__ushort_as_half((unsigned short)(h&0xffffu)));
}




__global__ void __launch_bounds__(256)at8_combine_t(AT8Params p){
constexpr int CK=8;
asm volatile("griddepcontrol.launch_dependents;");
__shared__ int offs[1025];
__shared__ float kn[AT8_L][2][64],vn[AT8_L][2][64];
const int tid=threadIdx.x,lane=tid&31,hl=tid>>4,ln=tid&15;
const int tkn=blockIdx.x,hg=blockIdx.y,head=hg*16+hl;
const int b=tkn/AT8_L,tok=tkn%AT8_L;
const __nv_bfloat16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;
if(tid<32)at8_prefix(p,offs,nullptr,nullptr,lane);
const int seq=p.seq_lens[b];
__syncthreads();
const int N=offs[p.B];
const int chunk=at8_chunk(p,N);
const int r0=offs[b]+p.pen;
const int wlo=r0/chunk,whi=(offs[b+1]-1)/chunk;
const int ns=offs[b+1]>r0?whi-wlo+1:0;
const long long rbase=((long long)(hg*p.nslots+wlo+b)*AT8_L+tok)*16+hl;
const long long rstep=(long long)AT8_L*16;
const float ksc_inv=1.f/ *p.k_scale,vsc_inv=1.f/ *p.v_scale;
const long long crow=p.cache_loc[b*AT8_L+(tid>>5)];
__shared__ int s_b0;
if(tid==0){
const int b0=*(volatile int*)(at8_ep+1);
s_b0=b0;
if(atomicAdd(at8_ep+2,1)==(int)(gridDim.x*gridDim.y)-1){at8_ep[2]=0;__threadfence();*(volatile int*)(at8_ep+1)=b0+1;}
int a;
for(;;){asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(a): "l"(at8_ep): "memory");if(a>b0)break;__nanosleep(64);}
}
__syncthreads();

const uint2 graw=*reinterpret_cast<const uint2*>(gsrc);
const uint2 qraw=*reinterpret_cast<const uint2*>(p.qkv+(long long)tkn*p.rs+head*64+ln*4);
const int r_=tid>>4,j_=r_>>1;
const __nv_bfloat16*nsrc=p.qkv+(long long)(b*AT8_L+j_)*p.rs+(p.Hq+hg*2+(r_&1))*64+ln*4;
const uint2 kraw=*reinterpret_cast<const uint2*>(nsrc);
const uint2 vraw=*reinterpret_cast<const uint2*>(nsrc+p.Hkv*64);
{
const int r=r_,j=j_,kl=r&1,kvh=hg*2+kl;
float x[4],y[4];
{
const __nv_bfloat162 a01=*reinterpret_cast<const __nv_bfloat162*>(&kraw.x),a23=*reinterpret_cast<const __nv_bfloat162*>(&kraw.y);
const __nv_bfloat162 b01=*reinterpret_cast<const __nv_bfloat162*>(&vraw.x),b23=*reinterpret_cast<const __nv_bfloat162*>(&vraw.y);
x[0]=__low2float(a01);x[1]=__high2float(a01);x[2]=__low2float(a23);x[3]=__high2float(a23);
y[0]=__low2float(b01);y[1]=__high2float(b01);y[2]=__low2float(b23);y[3]=__high2float(b23);
}
float ss=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+x[3]*x[3];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rn=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<4;i++)x[i]*=rn;
if(p.rope){
const float fp=(float)(seq+j);
#pragma unroll
for(int pr=0;pr<2;pr++){
float sn,cs;
at8_sincos(fp,p.inv_freq[2*ln+pr],&sn,&cs);
const float a0=x[2*pr],a1=x[2*pr+1];
x[2*pr]=a0*cs-a1*sn;x[2*pr+1]=a0*sn+a1*cs;
}
}
const uint32_t kp=at8_f2_e4m3x2(x[0]*ksc_inv,x[1]*ksc_inv)|(at8_f2_e4m3x2(x[2]*ksc_inv,x[3]*ksc_inv)<<16);
const uint32_t vp=at8_f2_e4m3x2(y[0]*vsc_inv,y[1]*vsc_inv)|(at8_f2_e4m3x2(y[2]*vsc_inv,y[3]*vsc_inv)<<16);
#pragma unroll
for(int i=0;i<4;i++){kn[j][kl][4*ln+i]=at8_e4m3f(kp>>(8*i));vn[j][kl][4*ln+i]=at8_e4m3f(vp>>(8*i));}
if(j==tok){
*reinterpret_cast<uint32_t*>(p.kc+crow*(p.Hkv*64)+kvh*64+ln*4)=kp;
*reinterpret_cast<uint32_t*>(p.vc+crow*(p.Hkv*64)+kvh*64+ln*4)=vp;
}
}
float qv[4];
{
const __nv_bfloat162 a01=*reinterpret_cast<const __nv_bfloat162*>(&qraw.x),a23=*reinterpret_cast<const __nv_bfloat162*>(&qraw.y);
qv[0]=__low2float(a01);qv[1]=__high2float(a01);qv[2]=__low2float(a23);qv[3]=__high2float(a23);
float ss=qv[0]*qv[0]+qv[1]*qv[1]+qv[2]*qv[2]+qv[3]*qv[3];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rn=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<4;i++)qv[i]*=rn;
if(p.rope){
const float fp=(float)(seq+tok);
#pragma unroll
for(int pr=0;pr<2;pr++){
float sn,cs;
at8_sincos(fp,p.inv_freq[2*ln+pr],&sn,&cs);
const float a0=qv[2*pr],a1=qv[2*pr+1];
qv[2*pr]=a0*cs-a1*sn;qv[2*pr+1]=a0*sn+a1*cs;
}
}
const uint32_t qp=at8_f2_e4m3x2(qv[0],qv[1])|(at8_f2_e4m3x2(qv[2],qv[3])<<16);
#if AT8_QSPLIT
const uint32_t ql8=at8_qlo(qp,qv[0],qv[1],qv[2],qv[3]);
#pragma unroll
for(int i=0;i<4;i++)qv[i]=at8_e4m3f(qp>>(8*i))+at8_e4m3f(ql8>>(8*i));
#else
#pragma unroll
for(int i=0;i<4;i++)qv[i]=at8_e4m3f(qp>>(8*i));
#endif
}
__syncthreads();
const float scale2=p.scale2*(*p.k_scale);
const int kl=hl>>3;
float xs[AT8_L];
float mn=-INFINITY;
#pragma unroll
for(int j=0;j<AT8_L;j++){
float d=qv[0]*kn[j][kl][4*ln]+qv[1]*kn[j][kl][4*ln+1]+qv[2]*kn[j][kl][4*ln+2]+qv[3]*kn[j][kl][4*ln+3];
d+=__shfl_xor_sync(~0u,d,1);d+=__shfl_xor_sync(~0u,d,2);
d+=__shfl_xor_sync(~0u,d,4);d+=__shfl_xor_sync(~0u,d,8);



xs[j]=j<=tok?d*scale2:-INFINITY;

mn=fmaxf(mn,xs[j]);
}
float ln_=0.f;
float4 on=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int j=0;j<AT8_L;j++){
const float e=xs[j]>-INFINITY?at8_ex2(xs[j]-mn):0.f;
ln_+=e;
on.x+=e*vn[j][kl][4*ln];on.y+=e*vn[j][kl][4*ln+1];on.z+=e*vn[j][kl][4*ln+2];on.w+=e*vn[j][kl][4*ln+3];
}
if(tid<ns){const int*fp=at8_fl+hg*p.G+wlo+tid;const int need=s_b0+1;int v;for(;;){asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v): "l"(fp): "memory");if(v-need>=0)break;__nanosleep(32);}}
__syncthreads();
float lv[CK];
float4 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const long long ri=rbase+(k<ns?k:0)*rstep;
if(ns>0){lv[k]=p.lse[ri];pv[k]=*reinterpret_cast<const float4*>(p.part+ri*64+ln*4);}
else{lv[k]=-INFINITY;pv[k]=make_float4(0.f,0.f,0.f,0.f);}
}
#pragma unroll
for(int k=0;k<CK;k++)if(k>=ns)lv[k]=-INFINITY;
float m=mn;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
const float fn=mn>-INFINITY?at8_ex2(mn-m):0.f;
float4 acc=make_float4(on.x*fn,on.y*fn,on.z*fn,on.w*fn);
float l=ln_*fn;
#pragma unroll
for(int k=0;k<CK;k++){
const float wk=lv[k]>-INFINITY?at8_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*wk;acc.y+=pv[k].y*wk;acc.z+=pv[k].z*wk;acc.w+=pv[k].w*wk;l+=wk;
}
for(int i=CK;i<ns;i++){
const float lsv=p.lse[rbase+i*rstep];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);
const float mm=fmaxf(m,lsv);
const float f=at8_ex2(m-mm),wk=at8_ex2(lsv-mm);
acc.x=acc.x*f+ov.x*wk;acc.y=acc.y*f+ov.y*wk;acc.z=acc.z*f+ov.z*wk;acc.w=acc.w*f+ov.w*wk;
l=l*f+wk;m=mm;
}
const float sc=*p.v_scale/l;
acc.x*=sc;acc.y*=sc;acc.z*=sc;acc.w*=sc;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);
uint2 ov;
ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;
}

template<int STG,int NVT,int PREG,int CREG,int DBG>
static void at8_launch(const AT8Params&p,int G,cudaStream_t stream){
const int smem=1024+STG*128*256+NVT*2*72*128+(2*STG+2*NVT)*8+(3*p.B+1)*4+4*128*4+16;
static int set=0;
if(set!=smem){
cudaFuncSetAttribute(at8_main<STG,NVT,PREG,CREG,DBG>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
set=smem;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G,p.Hkv/2);
cfg.blockDim=dim3(512);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=AT8_PDL;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,at8_main<STG,NVT,PREG,CREG,DBG>,p);
}

void at8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,
int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,
double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t dbg,
torch::Tensor trace){
AT8Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;
p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.minch=minch;p.nslots=nslots;
p.pen=AT8_PEN;
TORCH_CHECK(G*(Hkv/2)<=1024&&B*AT8_L<=2048, "at8 flags");
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;
p.trace=reinterpret_cast<long long*>(trace.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();






at8_launch<AT8_STG,AT8_NVT,AT8_PREG,AT8_CREG,0>(p,(int)G,stream);
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(at8_combine_t,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
if(dbg&16)return;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(B*AT8_L,Hq/16);
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,at8_combine_t,p);
}
""".replace("@@WGMMA@@", ad__at8_wgmma_src())
ad__AT8_EXT = {}
ad_AT8_QS_MINB = 17
ad_AT8_FLAGS = os.environ.get("AT8_FLAGS", "")
def ad__at8_ext(qs=False):
 if qs not in ad__AT8_EXT:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}.{minor}" + ("a" if major == 9 else "")
  saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
  os.environ["TORCH_CUDA_ARCH_LIST"] = arch
  try:
   qsf = " -DAT8_QSPLIT=1" if (ad_AD_QSPLIT and qs) else ""
   tag = hashlib.sha1((ad__AT8_CPP + ad__AT8_CUDA + ad_AT8_FLAGS + qsf).encode()).hexdigest()[:10]
   flags = ["-O3", "-lineinfo"] + (ad_AT8_FLAGS + qsf).split()
   ad__AT8_EXT[qs] = load_inline(name=f"att8_attn_{major}{minor}_{tag}", cpp_sources=ad__AT8_CPP,
 cuda_sources=ad__AT8_CUDA, functions=["at8_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("AT8_VERBOSE")))
  finally:
   if saved is None:
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
   else:
    os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return ad__AT8_EXT[qs]
def ad__at8q_ext():
 return ad__at8_ext(True)
ad_AT8_MINCH = 64
ad_AT8_MIN_B = int(os.environ.get("AT8_MIN_B", "5"))
ad__AT8_SCRATCH = {}
ad__AT8_INV_FREQ = {}
def ad__at8_inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in ad__AT8_INV_FREQ:
  if theta:
   ad__AT8_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   ad__AT8_INV_FREQ[key] = torch.zeros(32, device=device)
 return ad__AT8_INV_FREQ[key]
def ad_att8_supported(cfg):
 return (cfg["q_len"] == 8 and not cfg["window"] and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
 and ad_AT8_MIN_B <= cfg["batch"] <= 1000)
def ad_att8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None, dbg=0, trace=None):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert L == 8 and cfg["head_dim"] == 64 and hq == 8 * hkv and hkv % 2 == 0
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 key = (str(dev), B, hq, hkv)
 sc = ad__AT8_SCRATCH.get(key)
 if sc is None:
  nslots = G + B
  part = torch.empty((hkv // 2) * nslots * L * 16 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * nslots * L * 16, dtype=torch.float32, device=dev)
  sc = ad__AT8_SCRATCH[key] = (part, lse, nslots)
 part, lse, nslots = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 ad__at8_ext(B >= ad_AT8_QS_MINB).at8_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, ad__at8_inv_freq(theta, dev), part, lse, out, B, hq, hkv, cfg["page_size"],
 cfg["window"], 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]),
 G, ad_AT8_MINCH, nslots, dbg, part if trace is None else trace)
 return out
ad__A8_CPP = r"""
#include <torch/extension.h>
void a8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor out,torch::Tensor dbg,torch::Tensor cnt,
int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,
int64_t G,int64_t C,int64_t mode);
"""
ad__A8_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>


#define A8_NTL 12


#define C1_NI 3

#define A8_NI C1_NI

#define C1_SEQ 0

#define A8_NCW 8
#define A8_NT ((A8_NCW + A8_NI + C1_NTW) * 32)
#define A8_TB 17408
#define A8_PTS 1024
#define A8_SCS 4096
#define A8_MRG 8192
#define A8_TOFF 12288
#ifndef A8_QSPLIT
#define A8_QSPLIT 0
#endif

#define C1_NTW 1


#define C1_MD 2.f


#define C1_TH 0.5f

#define A1_EPS 1e-5f

#define A8_TAU 0.f


#define A8_OFF 8.f

#ifndef A1_DBG
#define A1_DBG 0
#endif

#define A8_CPF 0


#define A8_BACKOFF 128


#define A8_ABL 0


#define A8_SEQ 0


#define A8_FUSE 0

#define A8_CODE_M (48u << 10)
#define A8_CODE_C (16u << 10)
#ifndef A1_NOWAIT
#define A1_NOWAIT 0
#endif
#if A1_NOWAIT
#define A1_WAIT() do {} while (0)
#else
#define A1_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif

struct A1P{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
float*part;
float*lse;
__nv_bfloat16*out;
long long*dbg;
unsigned long long code_m,code_c;
int*cnt;
int Hq,Hkv,ps,max_pages,rs,G,C,L,ptv,fuse;
float scale2;
};

#define A1_DEV __device__ __forceinline__
#if A1_DBG
#define A1_ST(cond, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (k)] = t_; } } while (0)
#else
#define A1_ST(cond, k) do {} while (0)
#endif
#if A1_DBG
#define A8_TR(cond, slot) do { if ((cond) && blockIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[16 * 4096 + (slot)] = t_; } } while (0)
#else
#define A8_TR(cond, slot) do {} while (0)
#endif
#if A1_DBG
#define A1_STX(cond, i, k) do { if (cond) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[(i) * 16 + (k)] = t_; } } while (0)
#else
#define A1_STX(cond, i, k) do {} while (0)
#endif
#if A1_DBG >= 2
#define A8_CK(cond, slot, dep) do { if ((cond) && blockIdx.x == 0) { long long t_ = 0; asm volatile("{ .reg .pred q; setp.ne.u32 q, %1, 0x7fc00001; @q mov.u64 %0, %%clock64; }" : "+l"(t_) : "r"(dep)); p.dbg[16 * 4096 + 512 + (slot)] = t_; } } while (0)
#else
#define A8_CK(cond, slot, dep) do {} while (0)
#endif
A1_DEV uint32_t a1_su32(const void*q){return(uint32_t)__cvta_generic_to_shared(q);}
A1_DEV void a1_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n): "memory");}
A1_DEV bool a1_mbar_try(uint32_t b,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(b), "r"(par): "memory");
return ok!=0;
}

#define A8_WH 0

A1_DEV bool a1_mbar_try_h(uint32_t b,int par){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(b), "r"(par), "r"(20000): "memory");
return ok!=0;
}
A1_DEV void a1_mbar_wait(uint32_t b,int par){
if(A8_WH==1){while(!a1_mbar_try_h(b,par)){}}
else if(A8_WH==2){while(!a1_mbar_try(b,par))__nanosleep(64);}
else{while(!a1_mbar_try(b,par)){}}
}
A1_DEV void a1_cp16(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp4(uint32_t dst,const void*src){
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(dst), "l"(src): "memory");
}
A1_DEV void a1_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b): "memory");}
A1_DEV uint4 a1_lds128(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));return v;
}
A1_DEV uint2 a1_lds64(uint32_t a){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y): "r"(a));return v;
}
A1_DEV float a1_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
A1_DEV uint32_t a1_f2_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
A1_DEV void a1_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
A1_DEV void a1_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
A1_DEV uint32_t a1_movt(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y): "r"(x));return y;
}
A1_DEV uint32_t a1_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}

A1_DEV float2 a1_e4m3x2_f2(uint32_t v){
uint32_t h;asm("{.reg .b16 l;\n cvt.u16.u32 l, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(h): "r"(v));
return __half22float2(*reinterpret_cast<__half2*>(&h));
}

A1_DEV float4 a1_ldr4(const float*q){
float4 v;
asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w): "l"(q));
return v;
}
A1_DEV float a1_ldr(const float*q){float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v): "l"(q));return v;}


A1_DEV float4 a8_ldr4(const float*q){
float4 v;
asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w): "l"(q));
return v;
}
A1_DEV float a8_ldr(const float*q){float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v): "l"(q));return v;}

A1_DEV void a8_qk64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
A1_DEV void a8_pv72(float(&d)[36],const uint32_t(&a)[4],uint64_t desc){
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
A1_DEV void a8_ldsm_t4(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3): "r"(a): "memory");
}
A1_DEV void a8_stsm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3): "memory");
}
A1_DEV void a8_bar_sync(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n): "memory");}
A1_DEV void a8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n): "memory");}
A1_DEV void a8_bar_arrive_pa16(int id,const uint32_t(&pa)[4][4]){
asm volatile("bar.arrive %0, 256;\n" ::"r"(id), "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]),
"r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]), "r"(pa[2][0]), "r"(pa[2][1]), "r"(pa[2][2]), "r"(pa[2][3]),
"r"(pa[3][0]), "r"(pa[3][1]), "r"(pa[3][2]), "r"(pa[3][3]): "memory");
}

A1_DEV void a8_bar_arrive_pa(int id,const uint32_t(&pa)[2][4]){
asm volatile("bar.arrive %0, 256;\n" ::"r"(id), "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]),
"r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]): "memory");
}
A1_DEV void a8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
A1_DEV void a8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
A1_DEV void a8_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");}
template<int N>A1_DEV void a8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i])::"memory");
}

A1_DEV uint64_t a8_desc(uint32_t saddr){
return(uint64_t)((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);
}

A1_DEV void a8_merge_row(const A1P&p,int j,int hq,uint8_t*sm,int tid,int lane,const uint8_t*mrg){
constexpr int SG=A8_NT/16,NW=A8_NT/32,CK=(132+SG-1)/SG;
float4*sm_o=reinterpret_cast<float4*>(sm);
float*sm_l=reinterpret_cast<float*>(sm+NW*16*16);
float*sm_m=sm_l+NW;
const int sgp=tid>>4,ln=tid&15;
const int hg=hq>>4,hl=hq&15,kvh=hq>>3;
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
const float sc=p.scale2*ksc;
const long long rbase=(long long)hg*p.G*128+j*16+hl;
const int ns=p.G;
A1_WAIT();
const bool nt_=sgp<=j&&sgp<8;
const uint2 graw=*reinterpret_cast<const uint2*>(mrg+ln*8);
uint2 qraw=make_uint2(0,0),kraw=qraw,vraw=qraw;
if(nt_){
qraw=*reinterpret_cast<const uint2*>(mrg+128+ln*8);
kraw=*reinterpret_cast<const uint2*>(mrg+(2+2*sgp)*128+ln*8);
vraw=*reinterpret_cast<const uint2*>(mrg+(3+2*sgp)*128+ln*8);
}
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=min(sgp+k*SG,ns-1);
pv[k]=a8_ldr4(p.part+(rbase+(long long)i*128)*64+ln*4);
lv[k]=sgp+k*SG<ns?a8_ldr(p.lse+rbase+(long long)i*128):-INFINITY;
}
float snew=-INFINITY;
float4 vnew=make_float4(0.f,0.f,0.f,0.f);
if(nt_){
float qx[4],kx[4],vx[4];
{
const __nv_bfloat162 q01=*reinterpret_cast<const __nv_bfloat162*>(&qraw.x),q23=*reinterpret_cast<const __nv_bfloat162*>(&qraw.y);
const __nv_bfloat162 k01=*reinterpret_cast<const __nv_bfloat162*>(&kraw.x),k23=*reinterpret_cast<const __nv_bfloat162*>(&kraw.y);
const __nv_bfloat162 v01=*reinterpret_cast<const __nv_bfloat162*>(&vraw.x),v23=*reinterpret_cast<const __nv_bfloat162*>(&vraw.y);
qx[0]=__low2float(q01);qx[1]=__high2float(q01);qx[2]=__low2float(q23);qx[3]=__high2float(q23);
kx[0]=__low2float(k01);kx[1]=__high2float(k01);kx[2]=__low2float(k23);kx[3]=__high2float(k23);
vx[0]=__low2float(v01);vx[1]=__high2float(v01);vx[2]=__low2float(v23);vx[3]=__high2float(v23);
}
float sq=qx[0]*qx[0]+qx[1]*qx[1]+qx[2]*qx[2]+qx[3]*qx[3];
float sk=kx[0]*kx[0]+kx[1]*kx[1]+kx[2]*kx[2]+kx[3]*kx[3];
#pragma unroll
for(int sh=1;sh<16;sh<<=1){sq+=__shfl_xor_sync(0xffffu<<(lane&16),sq,sh);sk+=__shfl_xor_sync(0xffffu<<(lane&16),sk,sh);}
const float rq=rsqrtf(sq*(1.f/64.f)+A1_EPS),rk=rsqrtf(sk*(1.f/64.f)+A1_EPS)/ksc,rv=1.f/vsc;
const uint32_t q8=a1_f2_e4m3x2(qx[0]*rq,qx[1]*rq)|(a1_f2_e4m3x2(qx[2]*rq,qx[3]*rq)<<16);
const uint32_t k8=a1_f2_e4m3x2(kx[0]*rk,kx[1]*rk)|(a1_f2_e4m3x2(kx[2]*rk,kx[3]*rk)<<16);
const uint32_t v8=a1_f2_e4m3x2(vx[0]*rv,vx[1]*rv)|(a1_f2_e4m3x2(vx[2]*rv,vx[3]*rv)<<16);
#if A8_QSPLIT
float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
{
const uint32_t l8=a1_f2_e4m3x2(qx[0]*rq-qa.x,qx[1]*rq-qa.y)|(a1_f2_e4m3x2(qx[2]*rq-qb.x,qx[3]*rq-qb.y)<<16);
const float2 la=a1_e4m3x2_f2(l8),lb=a1_e4m3x2_f2(l8>>16);
qa.x+=la.x;qa.y+=la.y;qb.x+=lb.x;qb.y+=lb.y;
}
#else
const float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
#endif
const float2 ka=a1_e4m3x2_f2(k8),kb=a1_e4m3x2_f2(k8>>16);
const float2 va=a1_e4m3x2_f2(v8),vb=a1_e4m3x2_f2(v8>>16);
float dot=qa.x*ka.x+qa.y*ka.y+qb.x*kb.x+qb.y*kb.y;
#pragma unroll
for(int sh=1;sh<16;sh<<=1)dot+=__shfl_xor_sync(0xffffu<<(lane&16),dot,sh);
snew=dot*sc;
vnew=make_float4(va.x,va.y,vb.x,vb.y);
if((hq&7)==0&&sgp==j){
const long long crow=p.cache_loc[j];
const int Hkv64=p.Hkv*64;
*reinterpret_cast<uint32_t*>(p.kc+crow*Hkv64+kvh*64+ln*4)=k8;
*reinterpret_cast<uint32_t*>(p.vc+crow*Hkv64+kvh*64+ln*4)=v8;
}
}
float m=snew;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float wgt=lv[k]>-INFINITY?a1_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*wgt;acc.y+=pv[k].y*wgt;acc.z+=pv[k].z*wgt;acc.w+=pv[k].w*wgt;lt+=wgt;
}
if(nt_){
const float wgt=a1_ex2(snew-m);
acc.x+=vnew.x*wgt;acc.y+=vnew.y*wgt;acc.z+=vnew.z*wgt;acc.w+=vnew.w*wgt;lt+=wgt;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=a8_ldr(p.lse+rbase+(long long)i*128);
if(!(lsv>-INFINITY))continue;
const float4 ov=a8_ldr4(p.part+(rbase+(long long)i*128)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?a1_ex2(m-mn):0.f,wgt=a1_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*wgt;acc.y=acc.y*f+ov.y*wgt;acc.z=acc.z*f+ov.z*wgt;acc.w=acc.w*f+ov.w*wgt;
lt=lt*f+wgt;m=mn;
}
{
const float mo2=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo2);
const float f=m>-INFINITY?a1_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[(tid>>5)*16+ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 3
for(int k=hh;k<NW;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 3
for(int k=hh;k<NW;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?a1_ex2(mk-M):0.f;
const float4 v=sm_o[k*16+ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float s=vsc/l;
a.x*=s;a.y*=s;a.z*=s;a.w*=s;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
if(hh==0){
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)j*p.Hq*64+hq*64+ln*4)=ov;
}
}
}

__global__ void __launch_bounds__(A8_NT,1)a8_main(A1P p){
constexpr int NI=A8_NI,NTH=A8_NT;
extern __shared__ __align__(1024)uint8_t a8_sm[];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,pw=tid>>5;
A1_ST(tid==0,0);
const int hg=blockIdx.y,w=blockIdx.x;
const int Pc=p.max_pages*p.ps-p.L;
const int k0=w*p.C;
const int nk=max(0,min(p.C,Pc-k0));
const int ntl=(nk+63)>>6;
const uint32_t bar0=a1_su32(a8_sm),tile0=bar0+A8_TOFF;
const int sl=__ldg(p.seq_lens);
const int nv=max(0,min(nk,sl-k0));
int*spt=reinterpret_cast<int*>(a8_sm+A8_PTS);
const bool ptv=p.ps==1&&p.ptv;
if(ptv){
for(int v=tid;v<(nk>>2);v+=NTH)a1_cp16(bar0+A8_PTS+16*v,p.page_table+k0+4*v);
if(tid<(nk&3))a1_cp4(bar0+A8_PTS+4*((nk&~3)+tid),p.page_table+k0+(nk&~3)+tid);
}
if(tid==0){
for(int t=0;t<ntl;t++){a1_mbar_init(bar0+8*t,NI*32);a1_mbar_init(bar0+128+8*t,1);}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("cp.async.wait_all;" ::: "memory");
__syncthreads();
A1_ST(tid==0,1);
static_assert(A8_NI+C1_NTW==4||(C1_NTW==0&&A8_NI==4), "issuers + transposers = physical warps 0..3 (consumer warpgroups 4..7, 8..11)");
const int cw=pw-4,h=cw>>2,wl=cw&3,g=lane>>2,t4=lane&3;
uint2 qraw[2][4];
const bool iscons=pw>=4;
if(iscons){
A1_WAIT();
#pragma unroll
for(int rr=0;rr<2;rr++)
#pragma unroll
for(int q4=0;q4<4;q4++)
qraw[rr][q4]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(2*wl+rr)*p.rs+(hg*16+h*8+g)*64+16*q4+4*t4);
if(cw==0&&p.fuse&&w<8*p.Hq){
const int j=w>>4,hq=w&15,kvh=hq>>3;
const int nrow=2+2*(j+1);
for(int c=lane;c<nrow*8;c+=32){
const int r=c>>3,ch=c&7;
const __nv_bfloat16*src=r==0?p.qkv+(long long)j*p.rs+(p.Hq+2*p.Hkv+hq)*64
:r==1?p.qkv+(long long)j*p.rs+hq*64
:p.qkv+(long long)((r-2)>>1)*p.rs+(p.Hq+((r&1)?p.Hkv:0)+kvh)*64;
a1_cp16(bar0+A8_MRG+r*128+ch*16,reinterpret_cast<const uint8_t*>(src)+ch*16);
}
}
}
auto transposer=[&](int tw,int tstep){




const int ntv=(nv+63)>>6;
for(int t=tw;t<ntv;t+=tstep){
const uint32_t ob=tile0+t*A8_TB+16384;
#pragma unroll
for(int i=0;i<2;i++)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(ob+(lane+32*i)*16), "r"(0x38383838u): "memory");
}
const int qm=lane>>3,rr8=lane&7;
const int dsel=((qm&1)==0)?(rr8<4?2*rr8:2*rr8+1):(rr8<4?2*rr8+1:2*rr8);
const uint32_t selA=(lane>>2)<4?0x6420u:0x7531u,selB=selA^0x1111u;
for(int t=tw;t<ntv;t+=tstep){
a1_mbar_wait(bar0+8*t,0);
A8_TR(lane==0,256+t*4+0);
const uint32_t Vs=tile0+t*A8_TB+8192;
uint32_t wv[8][2][4];
#pragma unroll
for(int c=0;c<8;c++)
#pragma unroll
for(int kb=0;kb<2;kb++)
a8_ldsm_t4(Vs+(32*kb+lane)*128+((c^(lane&7))<<4),wv[c][kb][0],wv[c][kb][1],wv[c][kb][2],wv[c][kb][3]);
__syncwarp();
#pragma unroll
for(int c=0;c<8;c++){
const int hh=c>>2,wl2=c&3;
const uint32_t sa=Vs+(wl2*16+dsel)*128+(((hh*4+(qm>>1))^(dsel&7))<<4);
#pragma unroll
for(int kb=0;kb<2;kb++)
a8_stsm4(sa^(kb<<5),__byte_perm(wv[c][kb][0],wv[c][kb][1],selA),__byte_perm(wv[c][kb][0],wv[c][kb][1],selB),
__byte_perm(wv[c][kb][2],wv[c][kb][3],selA),__byte_perm(wv[c][kb][2],wv[c][kb][3],selB));
}
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncwarp();
if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar0+128+8*t): "memory");
A8_TR(lane==0,256+t*4+1);
}
};
if(pw<NI){
constexpr int RPT=(64+NI*4-1)/(NI*4);
const int sub=tid&7;
const int Hkv64=p.Hkv*64;
const uint8_t*kgb=p.kc+hg*128+sub*16;
const uint8_t*vgb=p.vc+hg*128+sub*16;
#pragma unroll 1
for(int t=0;t<ntl;t++){
#pragma unroll
for(int r=0;r<RPT;r++){
const int key=(tid>>3)+r*(NI*4);
if((64%(NI*4))!=0&&key>=64)continue;
const uint32_t kdst=tile0+t*A8_TB+key*128+((sub^(key&7))<<4);
const int j=t*64+key;
if(j<nv){
const int pos=k0+j;
const int row=ptv?spt[j]:p.ps==1?__ldg(p.page_table+pos):__ldg(p.page_table+pos/p.ps)*p.ps+pos%p.ps;
const long long go=(long long)row*Hkv64;
a1_cp16(kdst,kgb+go);
a1_cp16(kdst+8192,vgb+go);
}else{
a1_cp16z(kdst,p.kc);
a1_cp16z(kdst+8192,p.vc);
}
}
a1_cp_arrive(bar0+8*t);
}
A1_ST(tid==0,2);
if(C1_NTW==0)transposer(pw,NI);
}else if(!iscons){
transposer(pw-NI,C1_NTW);
}else{





const float ksc=__ldg(p.k_scale);
const float sc=p.scale2*ksc;
uint32_t qa[2][4];
#if A8_QSPLIT
uint32_t ql[2][4];
#endif
#pragma unroll
for(int rr=0;rr<2;rr++){
float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){
const uint2 raw=qraw[rr][q4];
const __nv_bfloat162 x01=*reinterpret_cast<const __nv_bfloat162*>(&raw.x);
const __nv_bfloat162 x23=*reinterpret_cast<const __nv_bfloat162*>(&raw.y);
x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);
x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)
pk[q4]=a1_f2_e4m3x2(x[4*q4]*r,x[4*q4+1]*r)|(a1_f2_e4m3x2(x[4*q4+2]*r,x[4*q4+3]*r)<<16);
qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
#if A8_QSPLIT
{
uint32_t pl[4];
#pragma unroll
for(int q4=0;q4<4;q4++){
const float2 ha=a1_e4m3x2_f2(pk[q4]),hb=a1_e4m3x2_f2(pk[q4]>>16);
pl[q4]=a1_f2_e4m3x2(x[4*q4]*r-ha.x,x[4*q4+1]*r-ha.y)|(a1_f2_e4m3x2(x[4*q4+2]*r-hb.x,x[4*q4+3]*r-hb.y)<<16);
}
ql[0][rr]=pl[0];ql[0][2+rr]=pl[1];ql[1][rr]=pl[2];ql[1][2+rr]=pl[3];
}
#endif
}
A1_ST(cw==0&&lane==0,3);
const int wt=wl*32+lane;
const int ntv=(nv+63)>>6;
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
a8_pin(o);
float s[64];
#pragma unroll
for(int i=0;i<64;i++)s[i]=0.f;
a8_pin(s);
uint32_t pa[4][4];
#pragma unroll
for(int i=0;i<4;i++)pa[i][0]=pa[i][1]=pa[i][2]=pa[i][3]=0u;
float m0=-1e30f,m1=-1e30f,of0=0.f,of1=0.f,mx0=0.f,mx1=0.f;
const int np=(ntv+1)>>1;
auto mask=[&](int i){
const int nval=nv-i*128;
if(nval<128){
#pragma unroll
for(int jj=0;jj<16;jj++){
const int col=8*jj+2*t4;
if(col>=nval){s[4*jj]=-INFINITY;s[4*jj+2]=-INFINITY;}
if(col+1>=nval){s[4*jj+1]=-INFINITY;s[4*jj+3]=-INFINITY;}
}
}
};
auto local_max=[&](){
float a0=fmaxf(s[0],s[1]),a1=fmaxf(s[4],s[5]),b0=fmaxf(s[2],s[3]),b1=fmaxf(s[6],s[7]);
#pragma unroll
for(int jj=2;jj<16;jj+=2){
a0=fmaxf(a0,fmaxf(s[4*jj],s[4*jj+1]));a1=fmaxf(a1,fmaxf(s[4*jj+4],s[4*jj+5]));
b0=fmaxf(b0,fmaxf(s[4*jj+2],s[4*jj+3]));b1=fmaxf(b1,fmaxf(s[4*jj+6],s[4*jj+7]));
}
mx0=fmaxf(a0,a1)*sc;mx1=fmaxf(b0,b1)*sc;
};
auto bump_max=[&](float&c0,float&c1){
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float mn0=mx0>m0+C1_TH?mx0+C1_MD:m0,mn1=mx1>m1+C1_TH?mx1+C1_MD:m1;
c0=a1_ex2(m0-mn0);c1=a1_ex2(m1-mn1);
m0=mn0;m1=mn1;of0=A8_OFF-mn0;of1=A8_OFF-mn1;
};
auto exps=[&](float sc){
#pragma unroll
for(int ks=0;ks<4;ks++){
float pp[16];
#pragma unroll
for(int q=0;q<16;q++){
const int j=4*ks+(q>>2),e=q&3;
pp[q]=A8_ABL&1?fmaf(s[4*j+e],sc,(e<2)?of0:of1):a1_ex2(fmaf(s[4*j+e],sc,(e<2)?of0:of1));
}
pa[ks][0]=a1_f2_e4m3x2(pp[0],pp[1])|(a1_f2_e4m3x2(pp[4],pp[5])<<16);
pa[ks][1]=a1_f2_e4m3x2(pp[2],pp[3])|(a1_f2_e4m3x2(pp[6],pp[7])<<16);
pa[ks][2]=a1_f2_e4m3x2(pp[8],pp[9])|(a1_f2_e4m3x2(pp[12],pp[13])<<16);
pa[ks][3]=a1_f2_e4m3x2(pp[10],pp[11])|(a1_f2_e4m3x2(pp[14],pp[15])<<16);
}
};
float(&sA)[32]=*reinterpret_cast<float(*)[32]>(&s[0]);
float(&sB)[32]=*reinterpret_cast<float(*)[32]>(&s[32]);
auto qk_pair=[&](int i){
const int ta=2*i,tb=min(2*i+1,ntv-1);
const uint64_t ka=a8_desc(tile0+ta*A8_TB+h*64),kb=a8_desc(tile0+tb*A8_TB+h*64);
a8_qk64(sA,qa[0],ka,0);a8_qk64(sA,qa[1],ka+2,1);
a8_qk64(sB,qa[0],kb,0);a8_qk64(sB,qa[1],kb+2,1);
#if A8_QSPLIT
a8_qk64(sA,ql[0],ka,1);a8_qk64(sA,ql[1],ka+2,1);
a8_qk64(sB,ql[0],kb,1);a8_qk64(sB,ql[1],kb+2,1);
#endif
};
if(C1_SEQ||(A8_ABL&16))for(int t=0;t<ntv;t++)a1_mbar_wait(bar0+128+8*t,0);
if(wt==0)asm volatile("st.shared.f32 [%0], %1;\n st.shared.u32 [%2], 0;\n" :: "r"(bar0+A8_SCS+4*h), "f"(sc), "r"(bar0+A8_SCS+8+4*h): "memory");
if(np>0&&!(A8_ABL&16)){
if(h==1)a8_bar_arrive(1,256);
a1_mbar_wait(bar0+128,0);
if(ntv>1)a1_mbar_wait(bar0+128+8,0);
a8_wg_fence();
qk_pair(0);
a8_wg_commit();
a8_wg_wait0();
a8_pin(s);
mask(0);
local_max();
{float c0,c1;bump_max(c0,c1);}
for(int i=0;i<np;i++){
a8_bar_sync(1+h,256);
float sct;
uint32_t zt;
asm volatile("ld.shared.f32 %0, [%2];\n ld.shared.u32 %1, [%3];\n" : "=f"(sct), "=r"(zt): "r"(bar0+A8_SCS+4*h), "r"(bar0+A8_SCS+8+4*h): "memory");
A8_TR(wl==0&&lane==0,(h*16+i)*8+0);
exps(sct);
uint32_t dep=0;
#pragma unroll
for(int ks=0;ks<4;ks++)dep|=(pa[ks][0]|pa[ks][1])|(pa[ks][2]|pa[ks][3]);
if(!(h==1&&i==np-1))a8_bar_arrive_pa16(1+(h^1)+(int)(zt&dep),pa);
A8_TR(wl==0&&lane==0,(h*16+i)*8+1);


const bool nx=i+1<np;
const int in_=nx?i+1:i;
if(nx){
a1_mbar_wait(bar0+128+8*(2*in_),0);
if(2*in_+1<ntv)a1_mbar_wait(bar0+128+8*(2*in_+1),0);
}
A8_TR(wl==0&&lane==0,(h*16+i)*8+2);
const int va=2*i,vb=min(2*i+1,ntv-1);
const uint64_t vda=a8_desc(tile0+va*A8_TB+8192+h*64),vdb=a8_desc(tile0+vb*A8_TB+8192+h*64);
a8_pin(o);
a8_wg_fence();
qk_pair(in_);
a8_pv72(o,pa[0],vda);a8_pv72(o,pa[1],vda+2);
a8_pv72(o,pa[2],vdb);a8_pv72(o,pa[3],vdb+2);
a8_wg_commit();
a8_wg_wait0();
a8_pin(s);a8_pin(o);
#if A8_QSPLIT
asm volatile("" : "+r"(ql[0][0]), "+r"(ql[0][1]), "+r"(ql[0][2]), "+r"(ql[0][3]), "+r"(ql[1][0]), "+r"(ql[1][1]), "+r"(ql[1][2]), "+r"(ql[1][3]):: "memory");
#endif
asm volatile("" : "+r"(pa[0][0]), "+r"(pa[0][1]), "+r"(pa[0][2]), "+r"(pa[0][3]), "+r"(pa[1][0]), "+r"(pa[1][1]), "+r"(pa[1][2]), "+r"(pa[1][3]):: "memory");
asm volatile("" : "+r"(pa[2][0]), "+r"(pa[2][1]), "+r"(pa[2][2]), "+r"(pa[2][3]), "+r"(pa[3][0]), "+r"(pa[3][1]), "+r"(pa[3][2]), "+r"(pa[3][3]):: "memory");
if(nx){
mask(in_);
local_max();
if(__any_sync(~0u,mx0>m0+C1_TH||mx1>m1+C1_TH)){
float c0,c1;
bump_max(c0,c1);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
}
A8_TR(wl==0&&lane==0,(h*16+i)*8+3);
}
}
A1_ST(cw==0&&lane==0,4);
#pragma unroll
for(int hf=0;hf<2;hf++){
const float Ls=hf?o[34]:o[32],M=hf?m1:m0;
const float inv=Ls>0.f?1.f/Ls:0.f;
const int tok=2*wl+hf,hl=h*8+g;
const long long prow=(long long)(hg*p.G+w)*128+tok*16+hl;
float*dst=p.part+prow*64+2*t4;
#pragma unroll
for(int jj=0;jj<8;jj++)
*reinterpret_cast<float2*>(dst+8*jj)=make_float2(o[4*jj+2*hf]*inv,o[4*jj+2*hf+1]*inv);
if(t4==0)p.lse[prow]=Ls>0.f?M+__log2f(Ls)-A8_OFF:-INFINITY;
}
}
asm volatile("cp.async.wait_all;" ::: "memory");
A1_ST(tid==0,6);
if(!p.fuse)return;

__threadfence();
__syncthreads();
if(tid==0){
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.cnt): "memory");
int c;
asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(c): "l"(p.cnt): "memory");
while(c<p.G){
__nanosleep(A8_BACKOFF);
asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(c): "l"(p.cnt): "memory");
}
}
__syncthreads();
A1_ST(tid==0,8);
if(w<8*p.Hq)a8_merge_row(p,w>>4,w&15,a8_sm+A8_TOFF,tid,lane,a8_sm+A8_MRG);
__syncthreads();
if(tid==0){
int d;
asm volatile("atom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(d): "l"(p.cnt+1): "memory");
if(d==p.G-1){p.cnt[0]=0;p.cnt[1]=0;}
}
A1_ST(tid==0,9);
}




__global__ void __launch_bounds__(512)a8_comb(A1P p){
constexpr int SG=32,NW=16,CK=5;
__shared__ float4 sm_o[NW][16];
__shared__ float sm_l[NW],sm_m[NW];
asm volatile("griddepcontrol.launch_dependents;");
const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;
const int hq=blockIdx.x,j=blockIdx.y,hg=hq>>4,hl=hq&15,kvh=hq>>3;
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
const float sc=p.scale2*ksc;
const long long rbase=(long long)hg*p.G*128+j*16+hl;
const int ns=p.G;
A1_STX(tid==0,p.G*(p.Hkv/2)+j*p.Hq+hq,0);
A1_WAIT();
const bool nt_=sgp<=j&&sgp<8;
const __nv_bfloat16*rowj=p.qkv+(long long)j*p.rs;
const uint2 graw=*reinterpret_cast<const uint2*>(rowj+(p.Hq+2*p.Hkv)*64+hq*64+ln*4);
uint2 qraw=make_uint2(0,0),kraw=qraw,vraw=qraw;
if(nt_){
const __nv_bfloat16*rowi=p.qkv+(long long)sgp*p.rs;
qraw=*reinterpret_cast<const uint2*>(rowj+hq*64+ln*4);
kraw=*reinterpret_cast<const uint2*>(rowi+(p.Hq+kvh)*64+ln*4);
vraw=*reinterpret_cast<const uint2*>(rowi+(p.Hq+p.Hkv+kvh)*64+ln*4);
}
float4 pv[CK];
float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){
const int i=sgp+k*SG;
if(i<ns){
pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+(long long)i*128)*64+ln*4);
lv[k]=p.lse[rbase+(long long)i*128];
}else{
pv[k]=make_float4(0.f,0.f,0.f,0.f);
lv[k]=-INFINITY;
}
}
float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);

float snew=-INFINITY;
float4 vnew=make_float4(0.f,0.f,0.f,0.f);
if(nt_){
float qx[4],kx[4],vx[4];
{
const __nv_bfloat162 q01=*reinterpret_cast<const __nv_bfloat162*>(&qraw.x),q23=*reinterpret_cast<const __nv_bfloat162*>(&qraw.y);
const __nv_bfloat162 k01=*reinterpret_cast<const __nv_bfloat162*>(&kraw.x),k23=*reinterpret_cast<const __nv_bfloat162*>(&kraw.y);
const __nv_bfloat162 v01=*reinterpret_cast<const __nv_bfloat162*>(&vraw.x),v23=*reinterpret_cast<const __nv_bfloat162*>(&vraw.y);
qx[0]=__low2float(q01);qx[1]=__high2float(q01);qx[2]=__low2float(q23);qx[3]=__high2float(q23);
kx[0]=__low2float(k01);kx[1]=__high2float(k01);kx[2]=__low2float(k23);kx[3]=__high2float(k23);
vx[0]=__low2float(v01);vx[1]=__high2float(v01);vx[2]=__low2float(v23);vx[3]=__high2float(v23);
}
float sq=qx[0]*qx[0]+qx[1]*qx[1]+qx[2]*qx[2]+qx[3]*qx[3];
float sk=kx[0]*kx[0]+kx[1]*kx[1]+kx[2]*kx[2]+kx[3]*kx[3];
#pragma unroll
for(int sh=1;sh<16;sh<<=1){sq+=__shfl_xor_sync(0xffffu<<(lane&16),sq,sh);sk+=__shfl_xor_sync(0xffffu<<(lane&16),sk,sh);}
const float rq=rsqrtf(sq*(1.f/64.f)+A1_EPS),rk=rsqrtf(sk*(1.f/64.f)+A1_EPS)/ksc,rv=1.f/vsc;
const uint32_t q8=a1_f2_e4m3x2(qx[0]*rq,qx[1]*rq)|(a1_f2_e4m3x2(qx[2]*rq,qx[3]*rq)<<16);
const uint32_t k8=a1_f2_e4m3x2(kx[0]*rk,kx[1]*rk)|(a1_f2_e4m3x2(kx[2]*rk,kx[3]*rk)<<16);
const uint32_t v8=a1_f2_e4m3x2(vx[0]*rv,vx[1]*rv)|(a1_f2_e4m3x2(vx[2]*rv,vx[3]*rv)<<16);
#if A8_QSPLIT
float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
{
const uint32_t l8=a1_f2_e4m3x2(qx[0]*rq-qa.x,qx[1]*rq-qa.y)|(a1_f2_e4m3x2(qx[2]*rq-qb.x,qx[3]*rq-qb.y)<<16);
const float2 la=a1_e4m3x2_f2(l8),lb=a1_e4m3x2_f2(l8>>16);
qa.x+=la.x;qa.y+=la.y;qb.x+=lb.x;qb.y+=lb.y;
}
#else
const float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
#endif
const float2 ka=a1_e4m3x2_f2(k8),kb=a1_e4m3x2_f2(k8>>16);
const float2 va=a1_e4m3x2_f2(v8),vb=a1_e4m3x2_f2(v8>>16);
float dot=qa.x*ka.x+qa.y*ka.y+qb.x*kb.x+qb.y*kb.y;
#pragma unroll
for(int sh=1;sh<16;sh<<=1)dot+=__shfl_xor_sync(0xffffu<<(lane&16),dot,sh);
snew=dot*sc;
vnew=make_float4(va.x,va.y,vb.x,vb.y);
if((hq&7)==0&&sgp==j){
const long long crow=p.cache_loc[j];
const int Hkv64=p.Hkv*64;
*reinterpret_cast<uint32_t*>(p.kc+crow*Hkv64+kvh*64+ln*4)=k8;
*reinterpret_cast<uint32_t*>(p.vc+crow*Hkv64+kvh*64+ln*4)=v8;
}
}
m=fmaxf(m,snew);
float4 acc=make_float4(0.f,0.f,0.f,0.f);
float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){
const float wgt=lv[k]>-INFINITY?a1_ex2(lv[k]-m):0.f;
acc.x+=pv[k].x*wgt;acc.y+=pv[k].y*wgt;acc.z+=pv[k].z*wgt;acc.w+=pv[k].w*wgt;lt+=wgt;
}
if(nt_){
const float wgt=a1_ex2(snew-m);
acc.x+=vnew.x*wgt;acc.y+=vnew.y*wgt;acc.z+=vnew.z*wgt;acc.w+=vnew.w*wgt;lt+=wgt;
}
for(int i=sgp+CK*SG;i<ns;i+=SG){
const float lsv=p.lse[rbase+(long long)i*128];
if(!(lsv>-INFINITY))continue;
const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+(long long)i*128)*64+ln*4);
const float mn=fmaxf(m,lsv);
const float f=m>-INFINITY?a1_ex2(m-mn):0.f,wgt=a1_ex2(lsv-mn);
acc.x=acc.x*f+ov.x*wgt;acc.y=acc.y*f+ov.y*wgt;acc.z=acc.z*f+ov.z*wgt;acc.w=acc.w*f+ov.w*wgt;
lt=lt*f+wgt;m=mn;
}
{
const float mo2=__shfl_xor_sync(~0u,m,16);
const float mm=fmaxf(m,mo2);
const float f=m>-INFINITY?a1_ex2(m-mm):0.f;
acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);
m=mm;
}
if(lane<16){
sm_o[tid>>5][ln]=acc;
if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}
}
__syncthreads();
if(tid<32){
const int hh=lane>>4;
float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NW;k+=2)M=fmaxf(M,sm_m[k]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NW;k+=2){
const float mk=sm_m[k];
const float f=mk>-INFINITY?a1_ex2(mk-M):0.f;
const float4 v=sm_o[k][ln];
a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;
}
a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);
a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);
l+=__shfl_xor_sync(~0u,l,16);
const float s=vsc/l;
a.x*=s;a.y*=s;a.z*=s;a.w*=s;
float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
if(hh==0){
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<const __nv_bfloat162*>(&graw.y);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)j*p.Hq*64+hq*64+ln*4)=ov;
}
}
A1_STX(tid==0,p.G*(p.Hkv/2)+j*p.Hq+hq,1);
}

static unsigned long long a1_code_va(const void*fn){
CUfunction f=nullptr;
if(cudaGetFuncBySymbol(&f,fn)!=cudaSuccess||f==nullptr){(void)cudaGetLastError();return 0;}
void*pfn=nullptr;
cudaDriverEntryPointQueryResult q;
if(cudaGetDriverEntryPointByVersion("cuFuncGetModule",&pfn,11000,cudaEnableDefault,&q)!=cudaSuccess||pfn==nullptr||
q!=cudaDriverEntryPointSuccess){(void)cudaGetLastError();return 0;}
CUmodule m=nullptr;
if(reinterpret_cast<CUresult(*)(CUmodule*,CUfunction)>(pfn)(&m,f)!=CUDA_SUCCESS||m==nullptr)return 0;
const unsigned long long*wd=reinterpret_cast<const unsigned long long*>(f);
if(wd[4]!=reinterpret_cast<unsigned long long>(m))return 0;
const unsigned long long va=wd[13];
if(va==0||(va&127ull)!=0||va<(1ull<<32)||va>=(1ull<<47))return 0;
if(va==reinterpret_cast<unsigned long long>(f)||va==reinterpret_cast<unsigned long long>(m))return 0;
cudaPointerAttributes at;
const cudaError_t e=cudaPointerGetAttributes(&at,reinterpret_cast<const void*>(va));
(void)cudaGetLastError();
if(e==cudaSuccess&&at.type!=cudaMemoryTypeUnregistered)return 0;
return va;
}


void a8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor part,torch::Tensor lse,torch::Tensor out,torch::Tensor dbg,torch::Tensor cnt,
int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,
int64_t G,int64_t C,int64_t mode){
A1P p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.part=part.data_ptr<float>();
p.lse=lse.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());
p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);
p.G=G;p.C=C;p.L=8;
p.cnt=cnt.data_ptr<int>();
int nsm=0;
cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,qkv.get_device());
p.fuse=(A8_FUSE&&Hkv==2&&G>=8*Hq&&G<=nsm)?1:0;
p.ptv=(reinterpret_cast<uintptr_t>(p.page_table)&15)==0;
static const unsigned long long cva_m=A8_CPF?a1_code_va(reinterpret_cast<const void*>(a8_main)):0ull;
static const unsigned long long cva_c=A8_CPF?a1_code_va(reinterpret_cast<const void*>(a8_comb)):0ull;
p.code_m=cva_m;p.code_c=cva_c;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();
const int ntl=(int)((C+63)/64);
const int smem=A8_TOFF+(ntl<3?3:ntl)*A8_TB;
static int smem_set=0;
if(smem>smem_set){
cudaFuncSetAttribute(a8_main,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
smem_set=smem;
}
static bool carve=false;
if(!carve){
cudaFuncSetAttribute(a8_comb,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(a8_main,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;
}
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)G,(unsigned)(Hkv/2));
cfg.blockDim=dim3(A8_NT);
cfg.dynamicSmemBytes=smem;
cfg.stream=stream;
cfg.attrs=attr;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,a8_main,p);
if((mode&4)||p.fuse)return;
cfg.gridDim=dim3((unsigned)Hq,8);
cfg.blockDim=dim3(512);
cfg.dynamicSmemBytes=0;
cudaLaunchKernelEx(&cfg,a8_comb,p);
}
"""
ad__A8_EXT = None
ad__A8_LOCK = threading.Lock()
ad_A8_NTL = 12
def ad__a8_ext():
 global ad__A8_EXT
 with ad__A8_LOCK:
  if ad__A8_EXT is None:
   major, minor = torch.cuda.get_device_capability()
   arch = f"{major}.{minor}" + ("a" if major == 9 else "")
   saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
   os.environ["TORCH_CUDA_ARCH_LIST"] = arch
   try:
    flags = ["-O3", "-lineinfo"] + os.environ.get("A8_FLAGS", "").split() + (["-DA8_QSPLIT=1"] if (ad_AD_QSPLIT and ad_AD_QS_A8) else [])
    tag = hashlib.sha1((ad__A8_CPP + ad__A8_CUDA + " ".join(flags)).encode()).hexdigest()[:10]
    ad__A8_EXT = load_inline(name=f"att1a8_{major}{minor}_{tag}", cpp_sources=ad__A8_CPP, cuda_sources=ad__A8_CUDA,
 functions=["a8_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("A1_VERBOSE")))
   finally:
    if saved is None:
     os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
     os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return ad__A8_EXT
ad__A8_SCRATCH = {}
ad_A8_MODE = int(os.environ.get("A8_MODE", "0"))
ad_A8_DBG = {}
def ad__a8_split(cfg, max_pages, G):
 pc = max_pages * cfg["page_size"] - cfg["q_len"]
 c = (pc + G - 1) // G
 return (c + 15) & ~15
def ad_a8_supported(cfg, max_pages=None, G=132):
 if not (cfg["window"] == 0 and cfg["q_len"] == 8 and cfg["batch"] == 1 and cfg["head_dim"] == 64
 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0):
  return False
 if max_pages is not None and ad__a8_split(cfg, max_pages, G) > ad_A8_NTL * 64:
  return False
 return True
def ad_a8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out=None):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 dev = qkv.device
 G = torch.cuda.get_device_properties(dev).multi_processor_count
 C = ad__a8_split(cfg, page_table.shape[1], G)
 assert ad_a8_supported(cfg) and C <= ad_A8_NTL * 64
 key = (str(dev), hq, hkv)
 sc = ad__A8_SCRATCH.get(key)
 if sc is None:
  part = torch.empty((hkv // 2) * G * 128 * 64, dtype=torch.float32, device=dev)
  lse = torch.empty((hkv // 2) * G * 128, dtype=torch.float32, device=dev)
  dbg = torch.zeros(16 * 4096 + 1024, dtype=torch.int64, device=dev)
  cnt = torch.zeros(2, dtype=torch.int32, device=dev)
  sc = ad__A8_SCRATCH[key] = (part, lse, dbg, cnt)
  ad_A8_DBG[key] = dbg
 part, lse, dbg, cnt = sc
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 ad__a8_ext().a8_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 part, lse, out, dbg, cnt, hq, hkv, cfg["page_size"], float(cfg["qk_scale_factor"]),
 float(cfg["sm_scale"]), G, C, ad_A8_MODE)
 return out
ad_ATS_CPP = r"""
#include <torch/extension.h>
void ats_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor dbg,int64_t B,int64_t L,int64_t Hq,
int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,
int64_t cid,int64_t early);
"""
ad_ATS_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define ATS_EPS 1e-5f

#define ATS_TAU 8.f


#define ATS_DBG 0

#ifndef ATS_NOWAIT
#define ATS_NOWAIT 0
#endif

#define ATS_CLW 0


#define ATS_EPI16 0

#ifndef ATS_QS
#define ATS_QS 0
#endif

#define ATS_NOSPEC 0

#if ATS_NOWAIT
#define ATS_WAIT() do {} while (0)
#else
#define ATS_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif

struct AtsP{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
__nv_bfloat16*out;
long long*dbg;
int Hq,Hkv,ps_shift,window,max_pages,rs,rope;
float scale2;
};

#define ATS_DEV __device__ __forceinline__








#define ATS_ST(cond, k) do {} while (0)
#define ATS_STD(cond, k, dep) do {} while (0)


ATS_DEV uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
ATS_DEV void cp_async16(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src): "memory");
}
ATS_DEV void cp_async16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(src): "memory");
}
ATS_DEV uint4 lds128(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(a));return v;
}
ATS_DEV uint2 lds64(uint32_t a){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "r"(a));return v;
}
ATS_DEV float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
ATS_DEV uint32_t f2_to_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
ATS_DEV void cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
ATS_DEV void mma_f16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
ATS_DEV uint32_t pack_h2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}
ATS_DEV uint32_t movm_t(uint32_t x){uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y): "r"(x));return y;}
ATS_DEV void mbar_init(uint32_t a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n): "memory");}
ATS_DEV void cp_mbar_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a): "memory");}
ATS_DEV void mbar_wait0(uint32_t a){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a): "memory");
}while(!ok);
}
ATS_DEV void mbar_wait0_cl(uint32_t a){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a): "memory");
}while(!ok);
}
ATS_DEV void mbar_arrive_tx(uint32_t a,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes): "memory");
}
ATS_DEV void st_async_v4(uint32_t a,float4 v,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
:: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mb): "memory");
}
ATS_DEV void st_async_v2(uint32_t a,float x,float y,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n" :: "r"(a), "f"(x), "f"(y), "r"(mb): "memory");
}

ATS_DEV uint2 ld_coh_u2(const void*ptr){
uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "l"(ptr): "memory");return v;
}

ATS_DEV int ld_i32(const int*ptr){int v;asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v): "l"(ptr): "memory");return v;}
ATS_DEV float ld_f32(const float*ptr){float v;asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(v): "l"(ptr): "memory");return v;}
ATS_DEV long long ld_i64(const int64_t*ptr){long long v;asm volatile("ld.global.b64 %0, [%1];\n" : "=l"(v): "l"(ptr): "memory");return v;}
ATS_DEV void cl_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");}
ATS_DEV void cl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");}
ATS_DEV uint32_t mapa(uint32_t a,int rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r): "r"(a), "r"(rank));return r;}
ATS_DEV void named_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n): "memory");}


template<int HS>ATS_DEV uint32_t koff(int key,int c){
if(HS==2)return key*128+((c^((key&1)<<2))<<4);
return key*64+(c<<4);
}
template<int HS>ATS_DEV uint32_t voff(int key,int c){
if(HS==2)return key*128+((c^(((key>>1)&3)<<1))<<4);
return(key>>1)*128+(((((key&1)<<2)|c)^(((key>>1)&1)<<2))<<4);
}

template<int HS,int C,int NQW,int NGW,int LQ>struct AtsCfg{
static constexpr int NW=NQW+NGW,NT=32*NW;
static constexpr int NMAX=2048;
static constexpr int TK=(((NMAX+C-1)/C)+15)/16*16;
static constexpr int NB=TK/16;
static constexpr int NTASK=HS*NB;
static constexpr int RB=HS*64;
static constexpr int KVO=TK*RB;
static constexpr int KVB=2*TK*RB;
static constexpr int ROWS=HS*8;
static constexpr int NRO=(ROWS+C-1)/C;
static constexpr int LPR=RB/16;
static constexpr int KPI=32/LPR;
static constexpr int GI=16/KPI;
static constexpr int NBG=(NB+NGW-1)/NGW;
static constexpr int NVQ=HS*8;
static constexpr int NVK=2*HS*LQ;
static constexpr int NPQ=(NVQ*16+32*NQW-1)/(32*NQW);
static constexpr int NPK=(NVK*16+32*NGW-1)/(32*NGW);

static constexpr int PART=0+KVB;
static constexpr int PML=PART+NW*8*64*4;
static constexpr int Q8=PML+NW*8*8;
static constexpr int OB=Q8+HS*8*64*(1+ATS_QS);
static constexpr int OM=OB+NRO*C*64*4;
static constexpr int SCL=OM+NRO*C*8;
static constexpr int MB=(SCL+8+7)/8*8;
static constexpr int SMEM=MB+(NB+1)*8;
static_assert(NTASK%NW==0||NTASK<NW, "tasks per warp");
static_assert(NW%HS==0, "a warp keeps one kv head");
static_assert(NRO<=NQW, "owner rows on Q warps");
};



template<int HS,int C,int E,int NQW,int NGW,int LQ>
__global__ void __launch_bounds__(32*(NQW+NGW),(LQ>1?2:1))ats_kernel(AtsP p){
using Cf=AtsCfg<HS,C,NQW,NGW,LQ>;
constexpr int NW=Cf::NW,NT=Cf::NT,NB=Cf::NB,ROWS=Cf::ROWS,NRO=Cf::NRO;
constexpr int RB=Cf::RB,KVO=Cf::KVO;
extern __shared__ __align__(128)uint8_t smem[];
const uint32_t sb=smem_u32(smem);
const uint32_t kv_u=sb,mb_u=sb+Cf::MB,omb_u=mb_u+NB*8;
float*part=reinterpret_cast<float*>(smem+Cf::PART);
float*pml=reinterpret_cast<float*>(smem+Cf::PML);
uint8_t*q8=smem+Cf::Q8;
float*obuf=reinterpret_cast<float*>(smem+Cf::OB);
float*oml=reinterpret_cast<float*>(smem+Cf::OM);
float*scl_s=reinterpret_cast<float*>(smem+Cf::SCL);

const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z/LQ,tq=blockIdx.z-b*LQ;
const int trow=b*LQ;
const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;
const int sh=p.ps_shift,psm=(1<<sh)-1;
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int Pc=(p.max_pages<<sh)-LQ;

if(E==0)ATS_WAIT();
asm volatile("griddepcontrol.launch_dependents;");
ATS_ST(tid==0,0);

int seq;
const bool isq=warp<NQW;
float4 gsig=make_float4(0.f,0.f,0.f,0.f);


if(!isq){
const int gw=warp-NQW,gt=tid-32*NQW,d0=(gt&15)*4;
seq=ld_i32(p.seq_lens+b);

const int ns=min(Pc+tq+1,p.window),sts=Pc+tq+1-ns;
const int chs=(((ns+C-1)/C)+15)&~15;
const int c0s=min(ns,rank*chs);
int spos[Cf::NBG][Cf::GI],pv[Cf::NBG][Cf::GI];
#pragma unroll
for(int bi=0;bi<Cf::NBG;bi++){
const int blk=gw+bi*NGW;
#pragma unroll
for(int i=0;i<Cf::GI;i++){
const int j=blk*16+i*Cf::KPI+lane/Cf::LPR;
spos[bi][i]=min(max(sts+c0s+j,0),max(Pc-1,0));
pv[bi][i]=0;

if(blk<NB)pv[bi][i]=ld_i32(ptab+(spos[bi][i]>>sh));

}
}

uint2 kraw[Cf::NPK];
long long crow=0;
float ksc=1.f,vsc=1.f,if1=0.f,if2=0.f;
auto load_kv=[&](){
#pragma unroll
for(int i=0;i<Cf::NPK;i++){
const int u=i*(32*NGW/16)+(gt>>4),r=u%(2*HS),tok=u/(2*HS);
kraw[i]=make_uint2(0,0);
if(u<Cf::NVK&&tok<=tq){
const int col=r<HS?p.Hq+hg*HS+r:p.Hq+p.Hkv+hg*HS+(r-HS);
kraw[i]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+d0);
}
}
crow=ld_i64(p.cache_loc+trow+tq);
ksc=ld_f32(p.k_scale);vsc=ld_f32(p.v_scale);
if(p.rope){if1=ld_f32(p.inv_freq+(d0>>1));if2=ld_f32(p.inv_freq+(d0>>1)+1);}
};
if(E==0)load_kv();
if(tid==32*NQW){
for(int i=0;i<NB;i++)mbar_init(mb_u+8*i,32);
mbar_init(omb_u,1);
if(nr>0)mbar_arrive_tx(omb_u,nr*C*(64*4+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
named_bar(1,32*NGW);
const int tot=seq+tq+1;
const int n=min(tot,p.window),st=tot-n;
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const int piece=lane%Cf::LPR;
const long long Hkv64=(long long)p.Hkv*64;
const uint8_t*kgb=p.kc+hg*RB+piece*16;
const uint8_t*vgb=p.vc+hg*RB+piece*16;
ATS_ST(tid==32*NQW,1);
#pragma unroll
for(int bi=0;bi<Cf::NBG;bi++){
const int blk=gw+bi*NGW;
if(blk<NB){
int row[Cf::GI];
#pragma unroll
for(int i=0;i<Cf::GI;i++){
const int j=blk*16+i*Cf::KPI+lane/Cf::LPR,pos=st+c0+j;
row[i]=pv[bi][i];
if(j<cnt&&pos<seq&&(ATS_NOSPEC||(pos>>sh)!=(spos[bi][i]>>sh)))row[i]=ld_i32(ptab+(pos>>sh));
}
if(bi==0)ATS_STD(tid==32*NQW,10,row[0]);
#pragma unroll
for(int i=0;i<Cf::GI;i++){
const int j=blk*16+i*Cf::KPI+lane/Cf::LPR,pos=st+c0+j;
const uint32_t dk=kv_u+koff<HS>(j,piece),dv=kv_u+KVO+voff<HS>(j,piece);
if(j<cnt&&pos<seq){
const long long off=(long long)((row[i]<<sh)|(pos&psm))*Hkv64;
cp_async16(dk,kgb+off);
cp_async16(dv,vgb+off);
}else if(j>=cnt){
cp_async16z(dk,p.kc);
cp_async16z(dv,p.vc);
}
}
cp_mbar_arrive(mb_u+8*blk);
}
}
ATS_ST(tid==32*NQW,2);
if(E==1){ATS_WAIT();load_kv();}
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc;
#pragma unroll
for(int i=0;i<Cf::NPK;i++){
const int u=i*(32*NGW/16)+(gt>>4),r=u%(2*HS),tok=u/(2*HS);
const int j=seq+tok-st-c0;

if(u<Cf::NVK&&tok<=tq&&j>=0&&j<cnt){
const bool isk=r<HS;
const int hl=isk?r:r-HS;
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&kraw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&kraw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float scv=isk?rsqrtf(ss*(1.f/64.f)+ATS_EPS):vsc_inv;
x0*=scv;x1*=scv;x2*=scv;x3*=scv;
if(isk&&p.rope){
const float pos=(float)(seq+tok);
float s0,c0_,s1,c1_;
sincosf(__fmul_rn(pos,if1),&s0,&c0_);
sincosf(__fmul_rn(pos,if2),&s1,&c1_);
const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;
const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(isk){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(tok==tq)
*reinterpret_cast<uint32_t*>((isk?p.kc:p.vc)+crow*(p.Hkv*64)+(hg*HS+hl)*64+d0)=packed;
const int c=hl*4+(d0>>4);
const uint32_t a=isk?koff<HS>(j,c):KVO+voff<HS>(j,c);
*reinterpret_cast<uint32_t*>(smem+a+(d0&15))=packed;
}
}
}


if(isq){
if(E==1)ATS_WAIT();
const int d0=(tid&15)*4;
seq=ld_i32(p.seq_lens+b);
uint2 raw[Cf::NPQ];
#pragma unroll
for(int i=0;i<Cf::NPQ;i++){
const int v=i*(32*NQW/16)+(tid>>4);
raw[i]=make_uint2(0,0);
if(v<Cf::NVQ)raw[i]=ld_coh_u2(p.qkv+(long long)(trow+tq)*p.rs+(hg*HS*8+v)*64+d0);
}
uint2 graw=make_uint2(0,0);
if(warp<nr){
const int r=warp*C+rank;
graw=ld_coh_u2(p.qkv+(long long)(trow+tq)*p.rs+(p.Hq+2*p.Hkv)*64+(hg*HS*8+r)*64+d0);
}
const float ksc=ld_f32(p.k_scale),vsc=ld_f32(p.v_scale);
float if1=0.f,if2=0.f;
if(p.rope){if1=ld_f32(p.inv_freq+(d0>>1));if2=ld_f32(p.inv_freq+(d0>>1)+1);}
ATS_ST(tid==0,3);
if(tid==0){scl_s[0]=ksc;scl_s[1]=vsc;}
#pragma unroll
for(int i=0;i<Cf::NPQ;i++){
const int v=i*(32*NQW/16)+(tid>>4);
if(v<Cf::NVQ){
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float scv=rsqrtf(ss*(1.f/64.f)+ATS_EPS);
x0*=scv;x1*=scv;x2*=scv;x3*=scv;
if(p.rope){
const float pos=(float)(seq+tq);
float s0,c0_,s1,c1_;
sincosf(__fmul_rn(pos,if1),&s0,&c0_);
sincosf(__fmul_rn(pos,if2),&s1,&c1_);
const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;
const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;
x0=y0;x1=y1;x2=y2;x3=y3;
}
#if ATS_QS
*reinterpret_cast<uint2*>(q8+v*128+2*d0)=make_uint2(pack_h2(x0,x1),pack_h2(x2,x3));
#else
*reinterpret_cast<uint32_t*>(q8+v*64+d0)=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
#endif
}
}
if(warp<nr&&lane<16){
const __nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
gsig.x=1.f/(1.f+__expf(-__low2float(g01)));gsig.y=1.f/(1.f+__expf(-__high2float(g01)));
gsig.z=1.f/(1.f+__expf(-__low2float(g23)));gsig.w=1.f/(1.f+__expf(-__high2float(g23)));
}
}
__syncthreads();
cl_arrive_relaxed();



ATS_ST(tid==0,4);


const int tot=seq+tq+1;
const int n=min(tot,p.window);
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const float ksc=scl_s[0],vsc=scl_s[1];
const float sc=p.scale2*ksc;
const int h=warp%HS;
{
uint32_t qf[8];
{
#if ATS_QS
const uint4 r=lds128(smem_u32(q8)+(h*8+g)*128+32*t),r2=lds128(smem_u32(q8)+(h*8+g)*128+32*t+16);
qf[0]=r.x;qf[1]=r.y;qf[2]=r.z;qf[3]=r.w;qf[4]=r2.x;qf[5]=r2.y;qf[6]=r2.z;qf[7]=r2.w;
#else
const uint4 r=lds128(smem_u32(q8)+(h*8+g)*64+16*t);
cvt2(r.x,qf[0],qf[1]);cvt2(r.y,qf[2],qf[3]);cvt2(r.z,qf[4],qf[5]);cvt2(r.w,qf[6],qf[7]);
#endif
}
float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
float lc[4]={0.f,0.f,0.f,0.f};
const uint32_t ones[4]={0x3C003C00u,0x3C003C00u,0x3C003C00u,0x3C003C00u};
float nm0=1e30f*sc,nm1=1e30f*sc;
const float thr_add=ATS_TAU/sc;
const int vcp=h*4+(g>>1),vh=(g&1)<<3;
#pragma unroll
for(int bi=0;bi<(NB*HS+NW-1)/NW;bi++){
const int blk=warp/HS+bi*(NW/HS);
const int k0=blk*16;
if(blk>=NB||k0>=cnt)break;
mbar_wait0(mb_u+8*blk);
if(bi==0)ATS_ST(tid==0,5);
if(bi==0)ATS_ST(tid==NT-32,11);
float s[4]={0.f,0.f,0.f,0.f};
{
const uint4 ka=lds128(kv_u+koff<HS>(k0+g,h*4+t)),kb=lds128(kv_u+koff<HS>(k0+8+g,h*4+t));
uint32_t a[4],a2[4];
float s2[4]={0.f,0.f,0.f,0.f};
cvt2(ka.x,a[0],a[2]);cvt2(kb.x,a[1],a[3]);mma_f16(s,a,qf[0],qf[1]);
cvt2(ka.y,a2[0],a2[2]);cvt2(kb.y,a2[1],a2[3]);mma_f16(s2,a2,qf[2],qf[3]);
cvt2(ka.z,a[0],a[2]);cvt2(kb.z,a[1],a[3]);mma_f16(s,a,qf[4],qf[5]);
cvt2(ka.w,a2[0],a2[2]);cvt2(kb.w,a2[1],a2[3]);mma_f16(s2,a2,qf[6],qf[7]);
s[0]+=s2[0];s[1]+=s2[1];s[2]+=s2[2];s[3]+=s2[3];
}
if(k0+16>cnt){
if(k0+g>=cnt){s[0]=-INFINITY;s[1]=-INFINITY;}
if(k0+8+g>=cnt){s[2]=-INFINITY;s[3]=-INFINITY;}
}
if(bi==0||__any_sync(~0u,fmaxf(s[0],s[2])>m0+thr_add||fmaxf(s[1],s[3])>m1+thr_add)){
float x0=fmaxf(s[0],s[2]),x1=fmaxf(s[1],s[3]);
#pragma unroll
for(int k=4;k<32;k<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,k));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,k));
}
const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);
const float f0=ex2((m0-n0)*sc),f1=ex2((m1-n1)*sc);
m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;
if(bi>0){
lc[0]*=f0;lc[1]*=f1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=f0;o[i][2]*=f0;o[i][1]*=f1;o[i][3]*=f1;}
}
}
const float p0=ex2(fmaf(s[0],sc,nm0)),p1=ex2(fmaf(s[1],sc,nm1));
const float p2=ex2(fmaf(s[2],sc,nm0)),p3=ex2(fmaf(s[3],sc,nm1));
const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));
mma_f16(lc,ones,pb0,pb1);
{
const int tA=k0+2*t;
const uint32_t V=kv_u+KVO;
const uint2 vA=lds64(V+voff<HS>(tA,vcp)+vh),vB=lds64(V+voff<HS>(tA+1,vcp)+vh);
const uint2 vC=lds64(V+voff<HS>(tA+8,vcp)+vh),vD=lds64(V+voff<HS>(tA+9,vcp)+vh);
uint32_t a[4][4];
cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);
}
}
l0=lc[0];l1=lc[1];
ATS_STD(tid==0,12,__float_as_int(o[3][3]));
ATS_STD(tid==NT-32,13,__float_as_int(o[3][3]));

#pragma unroll
for(int e=0;e<2;e++){
const int row=2*t+e;
float4*rp=reinterpret_cast<float4*>(part+(warp*8+row)*64+8*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
if(g==0)*reinterpret_cast<float2*>(pml+(warp*8+row)*2)=make_float2((e?m1:m0)*sc,e?l1:l0);
}
}
__syncthreads();
ATS_ST(tid==0,6);



cl_wait();

ATS_ST(tid==0,14);
{
constexpr int NWH=NW/HS;
const uint32_t ob_u=smem_u32(obuf),om_u=smem_u32(oml);
for(int it=tid;it<ROWS*16;it+=NT){
const int row=it>>4,dg=it&15;
const int hh=row>>3,qh=row&7;
float ms[NWH],ls[NWH],M=-1e30f;
#pragma unroll
for(int k=0;k<NWH;k++){
const float2 v=*reinterpret_cast<const float2*>(pml+((k*HS+hh)*8+qh)*2);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<NWH;k++){
const float w=ex2(ms[k]-M);
lt+=ls[k]*w;
const float4 v=*reinterpret_cast<const float4*>(part+((k*HS+hh)*8+qh)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const int own=row%C,ro=row/C;
const uint32_t rmb=mapa(omb_u,own);
st_async_v4(mapa(ob_u+((ro*C+rank)*64+dg*4)*4,own),acc,rmb);
if(dg==0)st_async_v2(mapa(om_u+(ro*C+rank)*8,own),M,lt,rmb);
}
}
ATS_ST(tid==0,7);
if(nr==0||warp>=nr)return;

mbar_wait0(omb_u);
ATS_ST(lane==0&&warp==0,8);
{
const int ro=warp,half=lane>>4,dg=lane&15;
float M=-1e30f;
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);












#pragma unroll
for(int s=half;s<C;s+=2)M=fmaxf(M,oml[(ro*C+s)*2]);
M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
#pragma unroll
for(int s=half;s<C;s+=2){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);
const float w=ex2(ml.x-M);
lt+=ml.y*w;
const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);
acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);
lt+=__shfl_xor_sync(~0u,lt,16);

const float scl=vsc/lt;
acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rr=rsqrtf(ss*(1.f/64.f)+ATS_EPS);
if(half==0){
const int r=ro*C+rank;
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*rr*gsig.x,acc.y*rr*gsig.y);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*rr*gsig.z,acc.w*rr*gsig.w);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)(trow+tq)*p.Hq*64+(hg*HS*8+r)*64+dg*4)=ov;
}
}
ATS_ST(lane==0&&warp==0,9);
}

template<int HS,int C,int E,int NQW,int NGW,int LQ>
static void ats_launch(const AtsP&p,int B,cudaStream_t stream){
using Cf=AtsCfg<HS,C,NQW,NGW,LQ>;
auto kern=ats_kernel<HS,C,E,NQW,NGW,LQ>;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);
if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv/HS,B*LQ);
cfg.blockDim=dim3(Cf::NT);
cfg.dynamicSmemBytes=Cf::SMEM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
cudaLaunchKernelEx(&cfg,kern,p);
}


#define ATS_CFGS(X) X(71, 1, 16, 4, 4, 1) X(72, 1, 16, 2, 6, 1) X(76, 1, 16, 4, 4, 8) X(77, 1, 8, 4, 4, 8) X(78, 1, 16, 2, 6, 8)

void ats_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor dbg,int64_t B,int64_t L,int64_t Hq,
int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,
int64_t cid,int64_t early){
TORCH_CHECK(L==1||L==8, "ats: q_len 1 or 8");
AtsP p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());
p.Hq=(int)Hq;p.Hkv=(int)Hkv;p.window=(int)window;p.max_pages=(int)page_table.size(1);
p.rs=(int)qkv.size(-1);p.rope=(int)rope;
int sh=0;while((1<<sh)<page_size)sh++;
TORCH_CHECK((1<<sh)==page_size, "ats: page size must be a power of 2");
p.ps_shift=sh;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();
#define ATS_CASE(id, HS, C, NQW, NGW, LQ) \
if (cid == id) { TORCH_CHECK(Hkv % HS == 0 && L == LQ, "ats: config / shape"); \
if (early) ats_launch<HS, C, 1, NQW, NGW, LQ>(p, (int)B, stream); \
else ats_launch<HS, C, 0, NQW, NGW, LQ>(p, (int)B, stream); return; }
ATS_CFGS(ATS_CASE)
TORCH_CHECK(false, "ats: unknown config");
}
"""
ad_ATS_CFGS = {71: (1, 16, 1), 72: (1, 16, 1), 76: (1, 16, 8), 77: (1, 8, 8), 78: (1, 16, 8)}
ad_ATS_CFG = 71
ad_ATS_CFG8 = 76
ad__ATS_EXT = None
ad__ATS_LOCK = threading.Lock()
ad__ATS_EXTS = {}
def ad__ats_ext(L=1):
 global ad__ATS_EXT
 qs = bool(ad_AD_QSPLIT and (ad_AD_QS_ATS_L1 if L == 1 else ad_AD_QS_ATS_L8))
 with ad__ATS_LOCK:
  ext = ad__ATS_EXTS.get(qs)
  if ext is None:
   major, minor = torch.cuda.get_device_capability()
   arch = f"{major}.{minor}" + ("a" if major == 9 else "")
   saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
   os.environ["TORCH_CUDA_ARCH_LIST"] = arch
   try:
    flags = ["-O3", "-lineinfo"] + os.environ.get("ATS_FLAGS", "").split() + (["-DATS_QS=1"] if qs else [])
    tag = hashlib.sha1((ad_ATS_CPP + ad_ATS_CUDA + " ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("ATS_PTXAS_V"):
     flags.append("-Xptxas=-v")
    ext = ad__ATS_EXT = load_inline(name=f"ats1_{major}{minor}_{tag}", cpp_sources=ad_ATS_CPP, cuda_sources=ad_ATS_CUDA,
 functions=["ats_forward"], extra_cuda_cflags=flags,
 verbose=bool(os.environ.get("ATS_VERBOSE")))
    ad__ATS_EXTS[qs] = ext
   finally:
    if saved is None:
     os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
     os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return ext
def ad__ats8_ext():
 return ad__ats_ext(8)
ad__ATS_INV = {}
ad__ATS_DBG = {}
ad_ATS_DBG = ad__ATS_DBG
def ad__ats_inv_freq(theta, dev):
 key = (float(theta), str(dev))
 if key not in ad__ATS_INV:
  if theta:
   ad__ATS_INV[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
  else:
   ad__ATS_INV[key] = torch.zeros(32, device=dev)
 return ad__ATS_INV[key]
def ad__ats_cid(L=1):
 return ad_ATS_CFG if L == 1 else ad_ATS_CFG8
if os.environ.get("ATS_CFG"):
 ad_ATS_CFG = int(os.environ["ATS_CFG"])
if os.environ.get("ATS_CFG8"):
 ad_ATS_CFG8 = int(os.environ["ATS_CFG8"])
def ad__ats_early():
 env = os.environ.get("ADSW_EARLY_FORCE", "")
 if env:
  return int(env)
 e = ad_ADSW_EARLY
 return int(70 in e) if isinstance(e, (set, frozenset, list, tuple, dict)) else int(bool(e))
def ad_ats_supported(cfg):
 ps = cfg["page_size"]
 L = cfg["q_len"]
 return bool(cfg["window"] and 0 < cfg["window"] <= 2048 and L in (1, 8) and cfg["batch"] <= 2
 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
 and cfg["num_kv_heads"] % ad_ATS_CFGS[ad__ats_cid(L)][0] == 0 and ps > 0 and (ps & (ps - 1)) == 0)
def ad_ats_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 dev = qkv.device
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 dbg = ad__ATS_DBG.get(str(dev))
 if dbg is None:
  dbg = ad__ATS_DBG[str(dev)] = torch.zeros(2 * 65536, dtype=torch.int64, device=dev)
 theta = cfg["rope_theta"]
 ad__ats_ext(L).ats_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, ad__ats_inv_freq(theta, dev), out, dbg, B, L, hq, hkv, cfg["page_size"], cfg["window"],
 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), ad__ats_cid(L), ad__ats_early())
 return out
ad_ADSW_CPP = r"""
#include <torch/extension.h>
void adsw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,
int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t cid,
int64_t early,torch::Tensor ws,torch::Tensor wcnt,int64_t nogate);
int64_t adsw_max_clusters(int64_t Hkv,int64_t B,int64_t cid);
torch::Tensor adsw_trace();
"""
ad_ADSW_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda_fp8.h>

#define SW_NT 256

#define SW_NPW 2


#define SW_NCW 3


#define SW_NCV 2


#define SW_NVB 2

#define SW_WTHREADS (128 * SW_NCW + 32 * SW_NPW + 32 * SW_NCV)
#define SW_EPS 1e-5f

#define SW_MBUMP 4.f


#define SW_TAU 8.f









#define SW_T2(k) do {} while (0)





#define SW_STAMP(k, dep) do {} while (0)












#define SWD_ST(who, k, dep) do {} while (0)
#define SWD_GT(k) do {} while (0)
#define SWD_SM() do {} while (0)


struct SwP{
const __nv_bfloat16*qkv;
const int64_t*cache_loc;
uint8_t*kc;
uint8_t*vc;
const float*k_scale;
const float*v_scale;
const int*page_table;
const int*seq_lens;
const float*inv_freq;
float*ws;
unsigned int*wcnt;
__nv_bfloat16*out;
int Hq,Hkv,ps_shift,window,max_pages,rs,rope;
int early;

float scale2;
};

__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void cp_async16(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src): "memory");
}
__device__ __forceinline__ void sts128z(uint32_t a){
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" :: "r"(a), "r"(0): "memory");
}
__device__ __forceinline__ uint4 lds128(const void*p){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "r"(smem_u32(p)));return v;
}
__device__ __forceinline__ uint2 lds64(const void*p){
uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "r"(smem_u32(p)));return v;
}
__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}

__device__ __forceinline__ void cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi): "r"(v));
}
__device__ __forceinline__ void mma_f16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x){
uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y): "r"(x));return y;
}
__device__ __forceinline__ void mbar_init(uint32_t a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n): "memory");}
__device__ __forceinline__ void cp_mbar_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a): "memory");}

__device__ __forceinline__ void mbar_wait0(uint32_t a){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a): "memory");
}while(!ok);
}
__device__ __forceinline__ void mbar_wait_par(uint32_t a,uint32_t par){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a), "r"(par): "memory");
}while(!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t a){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a): "memory");}
__device__ __forceinline__ void cp_async16z(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(src): "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t a,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes): "memory");
}
__device__ __forceinline__ void mbar_wait0_cl(uint32_t a){
asm volatile("{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n @!P1 bra LAB_WAIT;\n}\n" :: "r"(a): "memory");
}
__device__ __forceinline__ void st_async_v4(uint32_t a,float4 v,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
:: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mb): "memory");
}
__device__ __forceinline__ void st_async_v2(uint32_t a,float x,float y,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n" :: "r"(a), "f"(x), "f"(y), "r"(mb): "memory");
}

__device__ __forceinline__ uint2 ld_coh_u2(const void*ptr){
uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "l"(ptr): "memory");return v;
}
__device__ __forceinline__ void cl_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");}
__device__ __forceinline__ void cl_arrive(){asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");}
__device__ __forceinline__ void cl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");}
__device__ __forceinline__ uint32_t mapa(uint32_t a,int rank){
uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r): "r"(a), "r"(rank));return r;
}
__device__ __forceinline__ void st_cl_v4(uint32_t a,float4 v){
asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w): "memory");
}
__device__ __forceinline__ void st_cl_v2(uint32_t a,float x,float y){
asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};\n" :: "r"(a), "f"(x), "f"(y): "memory");
}


__device__ __forceinline__ void fence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
__device__ __forceinline__ void named_bar(int id,int n){asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n): "memory");}
__device__ __forceinline__ void sts128(uint32_t a,uint4 v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w): "memory");
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x){uint32_t y;asm("ex2.approx.f16x2 %0, %1;" : "=r"(y): "r"(x));return y;}
__device__ __forceinline__ uint32_t hadd2(uint32_t a,uint32_t b){uint32_t r;asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
__device__ __forceinline__ float h2sum(uint32_t a){__half2 h=*reinterpret_cast<__half2*>(&a);return __low2float(h)+__high2float(h);}
__device__ __forceinline__ uint32_t lds32(uint32_t a){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v): "r"(a));return v;}
__device__ __forceinline__ void wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
__device__ __forceinline__ void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>__device__ __forceinline__ void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N): "memory");}
template<int N>__device__ __forceinline__ void wg_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i]):: "memory");
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr,uint32_t lbo16,uint32_t sbo16,uint32_t swz){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|((uint64_t)sbo16<<32)|((uint64_t)swz<<62);
}
@@WGMMA@@


template<int HS,int W=0>__device__ __forceinline__ uint32_t koff(int key,int c){
if(W)return key*64+((c^((key>>1)&3))<<4);
if(HS==2)return key*128+((c^((key&1)<<2))<<4);
return key*64+(c<<4);
}
template<int HS,int W=0>__device__ __forceinline__ uint32_t voff(int key,int c){
if(W)return key*64+((c^((key>>1)&3))<<4);
if(HS==2)return key*128+((c^(((key>>1)&3)<<1))<<4);
return(key>>1)*128+(((((key&1)<<2)|c)^(((key>>1)&1)<<2))<<4);
}



template<int L,int HS>__device__ __forceinline__ void vec_of(int v,int tq,int Hq,int Hkv,int hg,int&tok,int&col){
if(v<L*HS*8){
tok=(L==1)?tq:v/(HS*8);
col=hg*HS*8+v%(HS*8);
}else{
const int u=v-L*HS*8,ti=u/(2*HS),r=u%(2*HS);
tok=(L==1&&ti>tq)?-1:ti;
col=r<HS?Hq+hg*HS+r:Hq+Hkv+hg*HS+(r-HS);
}
}
















__device__ __forceinline__ void mma_e4m3(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]): "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t*r,uint32_t a){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]): "r"(a): "memory");
}
#ifndef ADSD_QSPLIT
#if defined(ATS_QSPLIT) && ATS_QSPLIT
#define ADSD_QSPLIT 1
#else
#define ADSD_QSPLIT 0
#endif
#endif
static __device__ __forceinline__ float a8_ldf(const float*p){float v;asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v): "l"(p));return v;}
static __device__ __forceinline__ int a8_ldi(const int*p){int v;asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v): "l"(p));return v;}
static __device__ __forceinline__ long long a8_ldl(const int64_t*p){long long v;asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(v): "l"(p));return v;}
template<int C>struct SdCfg{
static constexpr int CHUNK=((2048+C-1)/C+15)/16*16;
static constexpr int NTM=(CHUNK+63)/64;
static_assert(NTM==4, "adsd: 4 tiles of 64 keys per CTA");
static constexpr int TB=64*256;
static constexpr int ROWS=16,NRO=(ROWS+C-1)/C;
static constexpr int KVB=NTM*TB;
#if ADSD_QSPLIT
static constexpr int Q8B=ROWS*64*2;
#else
static constexpr int Q8B=ROWS*64;
#endif
static constexpr int OBB=NRO*C*64*4,OMB=NRO*C*8;
static constexpr int SMEM=KVB+Q8B+OBB+OMB+NTM*8+8;
static_assert(NRO*16<=32, "adsd: owner rows on warp 0");
};

template<int C,int E,int GW,int NG>
__global__ void __launch_bounds__(SW_NT,3)adsd_kernel(SwP p){
using Cf=SdCfg<C>;
constexpr int ROWS=Cf::ROWS,NRO=Cf::NRO,TB=Cf::TB;
extern __shared__ __align__(128)uint8_t smem[];
uint8_t*kv=smem;
uint8_t*q8=smem+Cf::KVB;
float*obuf=reinterpret_cast<float*>(q8+Cf::Q8B);
float*oml=obuf+Cf::OBB/4;
const uint32_t mbar_u=smem_u32(oml+Cf::OMB/4),ombar_u=mbar_u+Cf::NTM*8;
const uint32_t kv_u=smem_u32(kv);
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;
const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z;
const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;
constexpr bool QALL=GW==8;
constexpr int NQT=QALL?SW_NT:SW_NT/2;
constexpr int NQP=(20*16+NQT-1)/NQT;
const bool gthr=GW==8||warp>=4;
const bool qthr=QALL||!gthr;
const int gw=GW==8?warp:warp-4;
constexpr int KPW=64/GW,IT=KPW/4;
constexpr int NR=4*KPW/32;
const int d0=(tid&15)*4;
SWD_GT(14);SWD_ST(0,0,0);SWD_ST(128,0,0);SWD_SM();

int seq=0;
float if1=0.f,if2=0.f;
auto load_meta=[&](){
seq=__ldg(p.seq_lens+b);
if(p.rope&&qthr){if1=__ldg(p.inv_freq+(d0>>1));if2=__ldg(p.inv_freq+(d0>>1)+1);}
};
if(E)load_meta();

if(tid==0){
for(int i=0;i<Cf::NTM;i++)mbar_init(mbar_u+i*8,GW*32);
mbar_init(ombar_u,1);
if(nr>0)mbar_arrive_tx(ombar_u,nr*C*(64*4+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

uint2 raw[NQP],graw=make_uint2(0,0);
long long crow=0;
auto load_qkv=[&](){
#pragma unroll
for(int i=0;i<NQP;i++){
const int v=i*(NQT/16)+(tid>>4);
raw[i]=make_uint2(0,0);
if(v<20&&qthr){
const int col=v<16?hg*16+v:(v<18?p.Hq+hg*2+(v-16):p.Hq+p.Hkv+hg*2+(v-18));
raw[i]=ld_coh_u2(p.qkv+(long long)b*p.rs+col*64+d0);
if(v>=16)crow=__ldg(p.cache_loc+b);
}
}
if(!NG&&tid<NRO*16){
const int r=(tid>>4)*C+rank;
if(r<ROWS)graw=ld_coh_u2(p.qkv+(long long)b*p.rs+(p.Hq+2*p.Hkv)*64+(hg*16+r)*64+d0);
}
};
if(!E){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
load_meta();
load_qkv();
}
SWD_ST(0,1,seq);SWD_ST(128,1,seq);
const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);
const int n=min(seq+1,p.window),st=seq+1-n;
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const int sg0=st+c0;


int rr[NR];
if(gthr){
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int psm=(1<<p.ps_shift)-1;
#pragma unroll
for(int k=0;k<NR;k++){
const int e=lane+32*k,j=(e/KPW)*64+gw*KPW+(e%KPW),pos=sg0+j;
rr[k]=(j<cnt&&pos<seq)?((__ldg(ptab+(pos>>p.ps_shift))<<p.ps_shift)|(pos&psm)):-1;
}
SWD_ST(128,2,rr[NR-1]);
}
__syncthreads();
auto gather=[&](){
if(!gthr)return;
const int c=lane&7;
const long long Hkv64=p.Hkv*64;
#pragma unroll
for(int ti=0;ti<Cf::NTM;ti++){
if(ti*64<cnt){
const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int it=0;it<IT;it++){
const int kk=it*4+(lane>>3),e=ti*KPW+kk;
const int row=__shfl_sync(~0u,rr[e>>5],e&31);
const int jj=gw*KPW+kk,j=ti*64+jj;
const uint32_t dk=tb+jj*128+((c^(jj&7))<<4);



if(row>=0){
const long long off=(long long)row*Hkv64+hg*128+c*16;
cp_async16(dk,p.kc+off);
cp_async16(dk+8192,p.vc+off);
}else if(j>=cnt){
cp_async16z(dk,p.kc);cp_async16z(dk+8192,p.vc);
}

}
cp_mbar_arrive(mbar_u+ti*8);
}
}
SWD_ST(128,4,0);
};


auto qwork=[&](){
if(!qthr)return;
SWD_ST(0,2,raw[0].x);
float sn0=0.f,cs0=1.f,sn1=0.f,cs1=1.f;
if(p.rope){
const float pos=(float)seq;
sincosf(__fmul_rn(pos,if1),&sn0,&cs0);
sincosf(__fmul_rn(pos,if2),&sn1,&cs1);
}
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc;
SWD_ST(0,5,__float_as_int(cs1));
#pragma unroll
for(int i=0;i<NQP;i++){
if(i==1)SWD_ST(0,7,0);
const int v=i*(NQT/16)+(tid>>4);
if(v<20){
const bool isq=v<16,isv=v>=18;
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float scl=isv?vsc_inv:rsqrtf(ss*(1.f/64.f)+SW_EPS);
x0*=scl;x1*=scl;x2*=scl;x3*=scl;
if(!isv&&p.rope){
const float y0=x0*cs0-x1*sn0,y1=x0*sn0+x1*cs0;
const float y2=x2*cs1-x3*sn1,y3=x2*sn1+x3*cs1;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isq&&!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
if(isq){
*reinterpret_cast<uint32_t*>(q8+v*64+d0)=packed;
#if ADSD_QSPLIT
{
uint32_t h01,h23;
cvt2(packed,h01,h23);
const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));
const uint32_t lop=f2_to_e4m3x2(x0-f01.x,x1-f01.y)|(f2_to_e4m3x2(x2-f23.x,x3-f23.y)<<16);
*reinterpret_cast<uint32_t*>(q8+ROWS*64+v*64+d0)=lop;
}
#endif
}else{
const int hl=isv?v-18:v-16,j=seq-sg0;
if(j>=0&&j<cnt){
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow*(p.Hkv*64)+(hg*2+hl)*64+d0)=packed;
const int ti=j>>6,jj=j&63,c=hl*4+(d0>>4);
*reinterpret_cast<uint32_t*>(kv+ti*TB+(isv?8192:0)+jj*128+((c^(jj&7))<<4)+(d0&15))=packed;
}
}
}
}
SWD_ST(0,3,0);
};

if(E){
gather();
if(qthr){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
}
load_qkv();
qwork();
}else{
qwork();
gather();
}
__syncthreads();
cl_arrive_relaxed();


const int h=warp&1,half=(warp>>1)&1,tset=warp>>2;
const float sc=p.scale2*ksc;
float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
{
uint32_t qb[2][2];
#pragma unroll
for(int ks=0;ks<2;ks++){
qb[ks][0]=lds32(smem_u32(q8+(h*8+g)*64+32*ks+4*t));
qb[ks][1]=lds32(smem_u32(q8+(h*8+g)*64+32*ks+16+4*t));
}
#if ADSD_QSPLIT
uint32_t ql[2][2];
#pragma unroll
for(int ks=0;ks<2;ks++){
ql[ks][0]=lds32(smem_u32(q8+ROWS*64+(h*8+g)*64+32*ks+4*t));
ql[ks][1]=lds32(smem_u32(q8+ROWS*64+(h*8+g)*64+32*ks+16+4*t));
}
#endif
const int li=lane>>3,lr=lane&7;
const int vcp=h*4+(g>>1),vh=(g&1)<<3;
#pragma unroll
for(int r=0;r<2;r++){
const int ti=tset+2*r;
if(ti*64>=cnt)break;
const uint32_t tb=kv_u+ti*TB;
mbar_wait0(mbar_u+ti*8);
if(r==0){SWD_ST(0,6,0);SWD_ST(128,6,0);}else{SWD_ST(0,9,0);SWD_ST(128,9,0);}

float s[2][4];
#pragma unroll
for(int q=0;q<2;q++){
const int kb=2*half+q;
s[q][0]=s[q][1]=s[q][2]=s[q][3]=0.f;
#pragma unroll
for(int ks=0;ks<2;ks++){
const int key=kb*16+(li&1)*8+lr,c=h*4+2*ks+(li>>1);
uint32_t a[4];
ldsm_x4(a,tb+key*128+((c^lr)<<4));
mma_e4m3(s[q],a,qb[ks][0],qb[ks][1]);
#if ADSD_QSPLIT
mma_e4m3(s[q],a,ql[ks][0],ql[ks][1]);
#endif
}
}
if(r==0)SWD_ST(0,8,__float_as_int(s[1][3]));
if(ti*64+64>cnt){
#pragma unroll
for(int q=0;q<2;q++){
const int k0=ti*64+(2*half+q)*16+g;
if(k0>=cnt){s[q][0]=-INFINITY;s[q][1]=-INFINITY;}
if(k0+8>=cnt){s[q][2]=-INFINITY;s[q][3]=-INFINITY;}
}
}
float x0=fmaxf(fmaxf(s[0][0],s[0][2]),fmaxf(s[1][0],s[1][2]));
float x1=fmaxf(fmaxf(s[0][1],s[0][3]),fmaxf(s[1][1],s[1][3]));
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));
x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));
}
const float n0=fmaxf(m0,x0*sc),n1=fmaxf(m1,x1*sc);
if(r>0){
const float f0=ex2(m0-n0),f1=ex2(m1-n1);
l0*=f0;l1*=f1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=f0;o[i][2]*=f0;o[i][1]*=f1;o[i][3]*=f1;}
}
m0=n0;m1=n1;
const float nm0=-n0,nm1=-n1;
#pragma unroll
for(int q=0;q<2;q++){
const int kb=2*half+q;
const float p0=ex2(fmaf(s[q][0],sc,nm0)),p1=ex2(fmaf(s[q][1],sc,nm1));
const float p2=ex2(fmaf(s[q][2],sc,nm0)),p3=ex2(fmaf(s[q][3],sc,nm1));
l0+=p0+p2;l1+=p1+p3;
const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));
const int tA=kb*16+2*t;
const uint8_t*V=kv+ti*TB+8192;
const uint2 vA=lds64(V+tA*128+((vcp^(tA&7))<<4)+vh);
const uint2 vB=lds64(V+(tA+1)*128+((vcp^((tA+1)&7))<<4)+vh);
const uint2 vC=lds64(V+(tA+8)*128+((vcp^(tA&7))<<4)+vh);
const uint2 vD=lds64(V+(tA+9)*128+((vcp^((tA+1)&7))<<4)+vh);
uint32_t a[4][4];
cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);
cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);
cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);
cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);
cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);
cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);
cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);
cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);
}

}
#pragma unroll
for(int sh=4;sh<32;sh<<=1){
l0+=__shfl_xor_sync(~0u,l0,sh);
l1+=__shfl_xor_sync(~0u,l1,sh);
}
}
SWD_ST(0,10,0);SWD_ST(128,10,0);


named_bar(1+tset,128);
{
uint8_t*pr=kv+(tset+2)*TB;
const int slot=h*2+half;
#pragma unroll
for(int e=0;e<2;e++){
const int row=2*t+e;
float4*rp=reinterpret_cast<float4*>(pr+slot*2048+row*256+32*g);
rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);
rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);
if(g==0)*reinterpret_cast<float2*>(pr+8192+slot*64+row*8)=make_float2(e?m1:m0,e?l1:l0);
}
}
__syncthreads();


cl_wait();
{
const uint32_t ob_u=smem_u32(obuf),om_u=smem_u32(oml);
const int row=tid>>4,dg=tid&15,hh=row>>3,qh=row&7;
float ms[4],ls[4],M=-1e30f;
#pragma unroll
for(int k=0;k<4;k++){
const float2 v=*reinterpret_cast<const float2*>(kv+((k>>1)+2)*TB+8192+(hh*2+(k&1))*64+qh*8);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<4;k++){
const float w=ex2(ms[k]-M);
lt+=ls[k]*w;
const float4 v=*reinterpret_cast<const float4*>(kv+((k>>1)+2)*TB+(hh*2+(k&1))*2048+qh*256+dg*16);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const int own=row%C,ro=row/C;
const uint32_t rmb=mapa(ombar_u,own);
st_async_v4(mapa(ob_u+((ro*C+rank)*64+dg*4)*4,own),acc,rmb);
if(dg==0)st_async_v2(mapa(om_u+(ro*C+rank)*8,own),M,lt,rmb);
}
SWD_ST(0,11,0);
if(tid>=nr*16){SWD_ST(0,13,0);SWD_GT(15);return;}
float sg[4]={1.f,1.f,1.f,1.f};
if constexpr(!NG){
const __nv_bfloat162 g01=*reinterpret_cast<__nv_bfloat162*>(&graw.x),g23=*reinterpret_cast<__nv_bfloat162*>(&graw.y);
sg[0]=__fdividef(1.f,1.f+__expf(-__low2float(g01)));sg[1]=__fdividef(1.f,1.f+__expf(-__high2float(g01)));
sg[2]=__fdividef(1.f,1.f+__expf(-__low2float(g23)));sg[3]=__fdividef(1.f,1.f+__expf(-__high2float(g23)));
}
mbar_wait0_cl(ombar_u);
SWD_ST(0,12,0);


{
const int ro=tid>>4,dg=tid&15,r=ro*C+rank;
float M=-1e30f;
#pragma unroll
for(int s=0;s<C;s++)M=fmaxf(M,oml[(ro*C+s)*2]);
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<C;s++){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);
const float w=ex2(ml.x-M);
lt+=ml.y*w;
const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);
acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;
}
const float scl=__fdividef(vsc,lt);
acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float rr2=rsqrtf(ss*(1.f/64.f)+SW_EPS);
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*rr2*sg[0],acc.y*rr2*sg[1]);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*rr2*sg[2],acc.w*rr2*sg[3]);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out+(long long)b*p.Hq*64+(hg*16+r)*64+dg*4)=ov;
}
SWD_ST(0,13,0);SWD_GT(15);
}

template<int C,int E,int GW,int NG=0>
static int64_t sd_launch(const SwP&p,int B,cudaStream_t stream,bool query){
using Cf=SdCfg<C>;
auto kern=adsd_kernel<C,E,GW,NG>;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);
if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv/2,B);
cfg.blockDim=dim3(SW_NT);
cfg.dynamicSmemBytes=Cf::SMEM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
if(query){
int ncl=-1;
cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);
if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}
return ncl;
}
cudaLaunchKernelEx(&cfg,kern,p);
return 0;
}







#include <cuda.h>
__device__ __forceinline__ void wg_pv8(float(&d)[36],const uint32_t(&a)[4],uint64_t db){
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t(&r)[4],uint32_t a){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]): "r"(a): "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3): "memory");
}

#define ATS_MB 4.f






#define ATS_ST(k, cond, dep) do {} while (0)










#define ATS_T2C(ti, k) do {} while (0)
#define ATS_T2L(ti, k) do {} while (0)
#define ATS_TT(k) do {} while (0)



#define ATS_L2H 1


#define ATS_CPF 0


#define ATS_KF 1

#ifndef ATS_QSPLIT
#define ATS_QSPLIT 0
#endif
template<int C>struct AtsCfg{
static constexpr int TK=64,TB=TK*128,KVO=TK*64,ROWS=64,KS=SW_NCW;
static constexpr int CHUNK=(((2055+C-1)/C)+15)/16*16;
static constexpr int NTM=(CHUNK+TK-1)/TK;
static constexpr int KVB=NTM*TB;
static constexpr int PSTR=72;
static constexpr int PARTB=KS*ROWS*PSTR*2+KS*ROWS*8;
static constexpr int R0=(KVB+1023)/1024*1024;
static constexpr int VTS=72*64;
static constexpr int VBB=SW_NCW*SW_NVB*VTS;
static constexpr int Q8B=ROWS*64*(1+ATS_QSPLIT);
static constexpr int ROPEB=8*32*8;
static constexpr int NRO=(ROWS+C-1)/C;
static constexpr int OBB=NRO*C*64*2,OMB=NRO*C*8;
static constexpr int GSB=NRO*64*2;
static constexpr int RSB=NTM*TK*4;
static constexpr int NVM=3*SW_NCW*SW_NVB;
static constexpr int SMEM=1024+R0+VBB+Q8B+ROPEB+PARTB+OBB+OMB+GSB+RSB+NTM*8+8+NVM*8;
static_assert(SMEM<=227*1024, "smem");
static constexpr int NV=64+16,NPASS=NV/16,NTH=SW_WTHREADS;
static_assert(NRO*8<=SW_NT, "owner items: one per lead thread");
};

template<int C,int E>
__global__ void __launch_bounds__(SW_WTHREADS,1)ats_kernel(SwP p,unsigned long long code,unsigned int code_slice){
using Cf=AtsCfg<C>;
constexpr int TK=Cf::TK,TB=Cf::TB,ROWS=Cf::ROWS,NRO=Cf::NRO,NTM=Cf::NTM,VTS=Cf::VTS;
constexpr int NPASS=Cf::NPASS,NTH=Cf::NTH,KS=Cf::KS,PSTR=Cf::PSTR;
extern __shared__ __align__(128)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u);
uint8_t*kv=smem;
uint8_t*vbuf=smem+Cf::R0;
__half*part=reinterpret_cast<__half*>(smem+Cf::R0+Cf::VBB+Cf::Q8B+Cf::ROPEB);
float*pml=reinterpret_cast<float*>(part+KS*ROWS*PSTR);
uint8_t*q8=smem+Cf::R0+Cf::VBB;
float2*rtab=reinterpret_cast<float2*>(q8+Cf::Q8B);
__half*obuf=reinterpret_cast<__half*>(q8+Cf::Q8B+Cf::ROPEB+Cf::PARTB);
float*oml=reinterpret_cast<float*>(q8+Cf::Q8B+Cf::ROPEB+Cf::PARTB+Cf::OBB);
__half*gsm=reinterpret_cast<__half*>(oml+Cf::OMB/4);
int*rowsm=reinterpret_cast<int*>(gsm+Cf::GSB/2);
const uint32_t mbar_u=smem_u32(rowsm+Cf::RSB/4);
const uint32_t ombar_u=mbar_u+NTM*8;
const uint32_t vfull_u=ombar_u+8,vfree_u=vfull_u+SW_NCW*SW_NVB*8,kfull_u=vfree_u+SW_NCW*SW_NVB*8;
const uint32_t kv_u=smem_u32(kv),q8_u=smem_u32(q8);

const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const bool prod=tid>=128*SW_NCW;
const bool gath=prod&&tid<128*SW_NCW+32*SW_NPW,conv=prod&&!gath;
const bool lead=tid<SW_NT;
const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z;
const int trow=b*8;
const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;

ATS_ST(0,tid==0,0);


if(tid==128*SW_NCW&&code!=0ull){
const unsigned cta=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(code+(unsigned long long)cta*code_slice), "r"(code_slice): "memory");
}
const int seq=a8_ldi(p.seq_lens+b);
constexpr bool early=E!=0;
const int d0=(tid&15)*4;


float ifq=0.f,ksc=1.f,vsc=1.f;
auto load_consts=[&](){
if(lead)ifq=a8_ldf(p.inv_freq+(tid&31));
ksc=a8_ldf(p.k_scale);vsc=a8_ldf(p.v_scale);
};
uint2 raw[NPASS];
long long crow[NPASS];
uint4 graw=make_uint4(0,0,0,0);
uint4 graw2=make_uint4(0,0,0,0);
const int gi=tid-SW_NT;
static_assert(NRO*8<=2*(128*SW_NCW-SW_NT), "gate items: two per worker");
auto gok=[&](int it){return tid>=SW_NT&&tid<128*SW_NCW&&it<NRO*8&&(it>>3)*C+rank<ROWS;};
auto gptr=[&](int it){const int gr=(it>>3)*C+rank;
return p.qkv+(long long)(trow+(gr>>3))*p.rs+(p.Hq+2*p.Hkv)*64+(hg*8+(gr&7))*64+(it&7)*8;};
auto load_gate=[&](){
if(gok(gi)){
asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(graw.x), "=r"(graw.y), "=r"(graw.z), "=r"(graw.w): "l"(gptr(gi)): "memory");
}
if(gok(gi+128*SW_NCW-SW_NT)){
asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(graw2.x), "=r"(graw2.y), "=r"(graw2.z), "=r"(graw2.w): "l"(gptr(gi+128*SW_NCW-SW_NT)): "memory");
}
};
auto load_qkv=[&](){
#pragma unroll
for(int i=0;i<NPASS;i++){
const int v=(i<<4)+(tid>>4);
raw[i]=make_uint2(0,0);
if(lead){
int tok,col;
vec_of<8,1>(v,0,p.Hq,p.Hkv,hg,tok,col);
raw[i]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+d0);
}
}
load_gate();
};
auto load_crow=[&](){
#pragma unroll
for(int i=0;i<NPASS;i++){
const int v=(i<<4)+(tid>>4);
crow[i]=0;
if(lead){
int tok,col;
vec_of<8,1>(v,0,p.Hq,p.Hkv,hg,tok,col);
if(col>=p.Hq)crow[i]=a8_ldl(p.cache_loc+trow+tok);
}
}
};
if(!early){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
load_crow();
load_qkv();
load_consts();
}else if(!gath){
load_crow();
load_consts();
}
if(tid==0){
for(int i=0;i<NTM;i++)mbar_init(mbar_u+i*8,32);
for(int i=0;i<SW_NCW*SW_NVB;i++){mbar_init(vfull_u+i*8,32);mbar_init(vfree_u+i*8,4);mbar_init(kfull_u+i*8,32);}
}
__syncthreads();
if(early&&!gath){
#ifndef ATS_NEG
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
load_qkv();
}


const int tot=seq+8;
const int n=min(tot,p.window+7);
const int st=tot-n;
int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;
const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;
const int sg0=st+c0;
const int ntiles=(cnt+TK-1)/TK;
ATS_ST(1,tid==0,ntiles);


if(p.rope&&lead){
float sn,cs;
sincosf(__fmul_rn((float)(seq+(tid>>5)),ifq),&sn,&cs);
rtab[tid]=make_float2(sn,cs);
named_bar(8,SW_NT);
}
if(lead){
const float ksc_inv=1.f/ksc,vsc_inv=1.f/vsc;
static_assert(NPASS==5&&SW_NT==256, "qf: 4 q passes + 1 k/v pass");
{
const int vq=tid>>4;
float xq[5][4],sq[5];
#pragma unroll
for(int i=0;i<5;i++){
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
xq[i][0]=x0;xq[i][1]=x1;xq[i][2]=x2;xq[i][3]=x3;
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
sq[i]=ss;
}
#pragma unroll
for(int i=0;i<5;i++)sq[i]+=__shfl_xor_sync(~0u,sq[i],1);
#pragma unroll
for(int i=0;i<5;i++)sq[i]+=__shfl_xor_sync(~0u,sq[i],2);
#pragma unroll
for(int i=0;i<5;i++)sq[i]+=__shfl_xor_sync(~0u,sq[i],4);
#pragma unroll
for(int i=0;i<5;i++)sq[i]+=__shfl_xor_sync(~0u,sq[i],8);
#pragma unroll
for(int i=0;i<4;i++){
const int v=(i<<4)+vq,tok=v>>3,r=v&7;
float x0=xq[i][0],x1=xq[i][1],x2=xq[i][2],x3=xq[i][3];
float sc=rsqrtf(sq[i]*(1.f/64.f)+SW_EPS);
x0*=sc;x1*=sc;x2*=sc;x3*=sc;
if(p.rope){
const float2 a0=rtab[tok*32+(d0>>1)],a1=rtab[tok*32+(d0>>1)+1];
const float y0=x0*a0.y-x1*a0.x,y1=x0*a0.x+x1*a0.y;
const float y2=x2*a1.y-x3*a1.x,y3=x2*a1.x+x3*a1.y;
x0=y0;x1=y1;x2=y2;x3=y3;
}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
const int m=tok*8+r;
*reinterpret_cast<uint32_t*>(q8+m*64+((((d0>>4))^((m>>1)&3))<<4)+(d0&15))=packed;
#if ATS_QSPLIT
{
uint32_t h01,h23;
cvt2(packed,h01,h23);
const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));
const uint32_t lop=f2_to_e4m3x2(x0-f01.x,x1-f01.y)|(f2_to_e4m3x2(x2-f23.x,x3-f23.y)<<16);
*reinterpret_cast<uint32_t*>(q8+ROWS*64+m*64+((((d0>>4))^((m>>1)&3))<<4)+(d0&15))=lop;
}
#endif
}
{
const int u=vq,tok=u>>1;
const bool isv=(u&1)!=0;
float x0=xq[4][0],x1=xq[4][1],x2=xq[4][2],x3=xq[4][3];
float sc=isv?vsc_inv:rsqrtf(sq[4]*(1.f/64.f)+SW_EPS);
x0*=sc;x1*=sc;x2*=sc;x3*=sc;
if(!isv&&p.rope){
const float2 a0=rtab[tok*32+(d0>>1)],a1=rtab[tok*32+(d0>>1)+1];
const float y0=x0*a0.y-x1*a0.x,y1=x0*a0.x+x1*a0.y;
const float y2=x2*a1.y-x3*a1.x,y3=x2*a1.x+x3*a1.y;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
const int j=seq+tok-sg0;
if(j>=0&&j<cnt){
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[4]*(p.Hkv*64)+hg*64+d0)=packed;
const int ti=j/TK,jj=j-ti*TK,c=d0>>4;
const uint32_t a=ti*TB+(isv?Cf::KVO+voff<1,1>(jj,c):koff<1,1>(jj,c))+(d0&15);
*reinterpret_cast<uint32_t*>(kv+a)=packed;
}
}
}
}
#pragma unroll
for(int h=0;h<2;h++){
const int it=gi+h*(128*SW_NCW-SW_NT);
if(gok(it)){
uint32_t gh[4];
const uint4 gq=h?graw2:graw;
const uint32_t gw4[4]={gq.x,gq.y,gq.z,gq.w};
#pragma unroll
for(int k=0;k<4;k++){
const __nv_bfloat162 g2=*reinterpret_cast<const __nv_bfloat162*>(&gw4[k]);
gh[k]=pack_h2(__frcp_rn(1.f+__expf(-__low2float(g2))),__frcp_rn(1.f+__expf(-__high2float(g2))));
}
*reinterpret_cast<uint4*>(gsm+(it>>3)*64+(it&7)*8)=make_uint4(gh[0],gh[1],gh[2],gh[3]);
}
}
ATS_ST(4,tid==0,0);


const long long Hkv64=p.Hkv*64;
if(gath){
const int pt=tid-128*SW_NCW,pw=pt>>5,kq4=lane>>2,pc=lane&3;
{
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int psm=(1<<p.ps_shift)-1,sm1=max(seq-1,0);
constexpr int NPT=NTM*TK/(32*SW_NPW);
static_assert(NTM*TK%(32*SW_NPW)==0, "page-table staging");
int pv[NPT];
#pragma unroll
for(int k=0;k<NPT;k++)pv[k]=__ldg(ptab+(min(sg0+pt+k*32*SW_NPW,sm1)>>p.ps_shift));
#pragma unroll
for(int k=0;k<NPT;k++){
const int j=pt+k*32*SW_NPW,pos=sg0+j;
rowsm[j]=(j<cnt&&pos<seq)?((pv[k]<<p.ps_shift)|(pos&psm)):-1;
}
named_bar(6,32*SW_NPW);
}
ATS_ST(2,pt==0,0);
constexpr int PI=TK/8;
for(int ti=pw;ti<ntiles;ti+=SW_NPW){
const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int i=0;i<PI;i++){
const int jj=i*8+kq4,j=ti*TK+jj;
const int row=rowsm[j];
const uint32_t dk=tb+koff<1,1>(jj,pc),dv=tb+Cf::KVO+voff<1,1>(jj,pc);
if(row>=0){
const long long off=(long long)row*Hkv64+hg*64+pc*16;

asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk), "l"(p.kc+off): "memory");
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dv), "l"(p.vc+off): "memory");




}else if(j>=cnt){
cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);
}
}
cp_mbar_arrive(mbar_u+ti*8);
}
ATS_ST(3,pt==0,0);
if(early)asm volatile("griddepcontrol.launch_dependents;");
}
if(tid==0){
mbar_init(ombar_u,1);
if(nr>0)mbar_arrive_tx(ombar_u,nr*(C-1)*(64*2+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
if(!gath){fence_async();named_bar(7,128*SW_NCW+32*SW_NCV);}
cl_arrive_relaxed();

const float sc=p.scale2*ksc;
if(!prod){

const int w=warp>>2,wl=warp&3;
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f;
const int tA=2*wl,tB=tA+1;
const int last=sg0+cnt-1;
const int lo0=seq+tA-p.window+1,lo1=seq+tB-p.window+1;
const int hi0=min(seq+tA,last),hi1=min(seq+tB,last);
const int lo_max=seq+8-p.window,hi_min=min(seq,last);
const uint32_t vring=smem_u32(vbuf);
const uint64_t dq0=wg_desc(q8_u,1,32,2),dq1=wg_desc(q8_u+32,1,32,2);
#if ATS_QSPLIT
const uint64_t dl0=wg_desc(q8_u+ROWS*64,1,32,2),dl1=wg_desc(q8_u+ROWS*64+32,1,32,2);
#endif
for(int ti=w;ti<ntiles;ti+=SW_NCW){
const int kq=ti/SW_NCW,slot=w*SW_NVB+kq%SW_NVB;

ATS_T2C(ti,0);

mbar_wait_par(kfull_u+slot*8,(kq/SW_NVB)&1);



ATS_T2C(ti,1);
if(ti==0)ATS_ST(6,tid==0,0);
const uint32_t kt=kv_u+ti*TB;
float s[32];
wg_pin(o);
wg_fence();
wg_qk64ss(s,dq0,wg_desc(kt,1,32,2),0);
wg_qk64ss(s,dq1,wg_desc(kt+32,1,32,2),1);
#if ATS_QSPLIT
wg_qk64ss(s,dl0,wg_desc(kt,1,32,2),1);
wg_qk64ss(s,dl1,wg_desc(kt+32,1,32,2),1);
#endif
wg_commit();
wg_wait<0>();
wg_pin(s);
ATS_T2C(ti,2);
const int tb0=sg0+ti*TK;
if(tb0<lo_max||tb0+TK-1>hi_min){
#pragma unroll
for(int j=0;j<8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=tb0+8*j+2*t+(e&1);
const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);
if(bad)s[4*j+e]=-INFINITY;
}
}





uint32_t pa[2][4];
auto mkp=[&](float nm0,float nm1){
#pragma unroll
for(int ks=0;ks<2;ks++){
const int q=16*ks;
pa[ks][0]=f2_to_e4m3x2(ex2(fmaf(s[q+0],sc,nm0)),ex2(fmaf(s[q+1],sc,nm0)))|
(f2_to_e4m3x2(ex2(fmaf(s[q+4],sc,nm0)),ex2(fmaf(s[q+5],sc,nm0)))<<16);
pa[ks][1]=f2_to_e4m3x2(ex2(fmaf(s[q+2],sc,nm1)),ex2(fmaf(s[q+3],sc,nm1)))|
(f2_to_e4m3x2(ex2(fmaf(s[q+6],sc,nm1)),ex2(fmaf(s[q+7],sc,nm1)))<<16);
pa[ks][2]=f2_to_e4m3x2(ex2(fmaf(s[q+8],sc,nm0)),ex2(fmaf(s[q+9],sc,nm0)))|
(f2_to_e4m3x2(ex2(fmaf(s[q+12],sc,nm0)),ex2(fmaf(s[q+13],sc,nm0)))<<16);
pa[ks][3]=f2_to_e4m3x2(ex2(fmaf(s[q+10],sc,nm1)),ex2(fmaf(s[q+11],sc,nm1)))|
(f2_to_e4m3x2(ex2(fmaf(s[q+14],sc,nm1)),ex2(fmaf(s[q+15],sc,nm1)))<<16);
}
};
float mx0=fmaxf(fmaxf(s[0],s[1]),fmaxf(s[4],s[5])),mx1=fmaxf(fmaxf(s[2],s[3]),fmaxf(s[6],s[7]));
#pragma unroll
for(int j=2;j<8;j+=2){
mx0=fmaxf(mx0,fmaxf(fmaxf(s[4*j],s[4*j+1]),fmaxf(s[4*j+4],s[4*j+5])));
mx1=fmaxf(mx1,fmaxf(fmaxf(s[4*j+2],s[4*j+3]),fmaxf(s[4*j+6],s[4*j+7])));
}
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const bool ex=__any_sync(~0u,fmaf(mx0,sc,-m0)>8.5f||fmaf(mx1,sc,-m1)>8.5f);
if(ex){
const float n0=fmaxf(m0,mx0*sc-ATS_MB),n1=fmaxf(m1,mx1*sc-ATS_MB);
const float c0=ex2(m0-n0),c1=ex2(m1-n1);
m0=n0;m1=n1;
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
mkp(-m0,-m1);
ATS_T2C(ti,3);

mbar_wait_par(vfull_u+slot*8,(kq/SW_NVB)&1);

wg_pin(o);
wg_fence();
const uint32_t vt=vring+slot*VTS;
wg_pv8(o,pa[0],wg_desc(vt,1,32,2));
wg_pv8(o,pa[1],wg_desc(vt+32,1,32,2));
wg_commit();
wg_wait<0>();
wg_pin(o);
#pragma unroll
for(int ks=0;ks<2;ks++)asm volatile("" : "+r"(pa[ks][0]), "+r"(pa[ks][1]), "+r"(pa[ks][2]), "+r"(pa[ks][3]):: "memory");
ATS_T2C(ti,4);
__syncwarp();
if(lane==0)mbar_arrive(vfree_u+slot*8);
}
if(tid==0)ATS_ST(7,true,0);
const float l0=o[32],l1=o[34];
ATS_ST(8,tid==0,0);
ATS_TT(0);
{
const int rA=16*wl+g,rB=rA+8;
__half*pA=part+(w*ROWS+rA)*PSTR+2*t;
__half*pB=part+(w*ROWS+rB)*PSTR+2*t;
const float iA=l0>0.f?__frcp_rn(l0):0.f,iB=l1>0.f?__frcp_rn(l1):0.f;
#pragma unroll
for(int j=0;j<8;j++){
*reinterpret_cast<uint32_t*>(pA+8*j)=pack_h2(o[4*j]*iA,o[4*j+1]*iA);
*reinterpret_cast<uint32_t*>(pB+8*j)=pack_h2(o[4*j+2]*iB,o[4*j+3]*iB);
}
if(t==0){
*reinterpret_cast<float2*>(pml+(w*ROWS+rA)*2)=make_float2(m0,l0);
*reinterpret_cast<float2*>(pml+(w*ROWS+rB)*2)=make_float2(m1,l1);
}
}
}else if(conv){



const int cw=(tid-128*SW_NCW-32*SW_NPW)>>5,ct=tid-128*SW_NCW-32*SW_NPW;
const uint32_t vring=smem_u32(vbuf);

for(int i=ct;i<SW_NCW*SW_NVB*8*4;i+=32*SW_NCV){
const int sl=i>>5,rr=64+((i>>2)&7),ch=i&3;
sts128(vring+sl*VTS+rr*64+ch*16,make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u));
}
named_bar(4,32*SW_NCV);

const int lk=8*(lane>>3)+(lane&7),sq=lane>>3,sr=lane&7;
for(int t2=cw;t2<ntiles;t2+=SW_NCV){
const int w=t2%SW_NCW,kq=t2/SW_NCW,slot=w*SW_NVB+kq%SW_NVB,nn=kq/SW_NVB;
if(nn>0)mbar_wait_par(vfree_u+slot*8,(nn-1)&1);
ATS_T2L(t2,7);
mbar_wait0(mbar_u+t2*8);
ATS_T2L(t2,5);
if(t2==0)ATS_ST(5,lane==0,0);

fence_async();
mbar_arrive(kfull_u+slot*8);

const uint32_t vsrc=kv_u+t2*TB+Cf::KVO,vt=vring+slot*VTS;


uint32_t r[8][4];
#pragma unroll
for(int u=0;u<8;u++)ldsm_x4_t(r[u],vsrc+voff<1,1>(32*(u>>2)+lk,u&3));
#pragma unroll
for(int u=0;u<8;u++){
const int c=u&3,h=u>>2;

const uint32_t e0=__byte_perm(r[u][0],r[u][1],0x6420),e1=__byte_perm(r[u][0],r[u][1],0x7531);
const uint32_t e2=__byte_perm(r[u][2],r[u][3],0x6420),e3=__byte_perm(r[u][2],r[u][3],0x7531);

const int nrow=16*c+2*sr+(sq&1),ch=2*h+(sq>>1);
stsm_x4(vt+nrow*64+((ch^((nrow>>1)&3))<<4),e0,e1,e2,e3);
}
fence_async();
ATS_T2L(t2,6);
mbar_arrive(vfull_u+slot*8);
}
}
__syncthreads();
ATS_ST(12,tid==0,0);
ATS_TT(1);


cl_wait();
ATS_ST(13,tid==0,0);
ATS_TT(2);
{
static_assert(NTH==ROWS*8, "merge: one (row, 8 dims) item per thread");
const int row=tid>>3,dg=tid&7;
float ms[KS],ls[KS],M=-1e30f;
#pragma unroll
for(int k=0;k<KS;k++){
const float2 v=*reinterpret_cast<const float2*>(pml+(k*ROWS+row)*2);
ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);
}
float lt=0.f,acc[8];
#pragma unroll
for(int e=0;e<8;e++)acc[e]=0.f;
#pragma unroll
for(int k=0;k<KS;k++){
const float w=ls[k]*ex2(ms[k]-M);
lt+=w;
const uint4 hv=*reinterpret_cast<const uint4*>(part+(k*ROWS+row)*PSTR+dg*8);
const uint32_t hw[4]={hv.x,hv.y,hv.z,hv.w};
#pragma unroll
for(int q=0;q<4;q++){
const __half2 h=*reinterpret_cast<const __half2*>(&hw[q]);
acc[2*q]+=__low2float(h)*w;acc[2*q+1]+=__high2float(h)*w;
}
}
const float il=lt>0.f?__frcp_rn(lt):0.f;
ATS_TT(3);
uint4 hv;
hv.x=pack_h2(acc[0]*il,acc[1]*il);hv.y=pack_h2(acc[2]*il,acc[3]*il);
hv.z=pack_h2(acc[4]*il,acc[5]*il);hv.w=pack_h2(acc[6]*il,acc[7]*il);
const int own=row%C,ro=row/C;
const int slot=ro*C+rank;
if(own==rank){
*reinterpret_cast<uint4*>(obuf+slot*64+dg*8)=hv;
if(dg==0)*reinterpret_cast<float2*>(oml+slot*2)=make_float2(M,lt);
}else{
const uint32_t rmb=mapa(ombar_u,own);
const uint32_t da=mapa(smem_u32(obuf+slot*64+dg*8),own);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n"
:: "r"(da), "r"(hv.x), "r"(hv.y), "r"(hv.z), "r"(hv.w), "r"(rmb): "memory");
if(dg==0)st_async_v2(mapa(smem_u32(oml+slot*2),own),M,lt,rmb);
}
}
ATS_ST(9,tid==0,0);
ATS_TT(4);
if(nr==0)return;
__syncthreads();
mbar_wait0(ombar_u);
ATS_ST(10,tid==0,0);
ATS_TT(5);


if(tid<NRO*8){
const int ro=tid>>3,dg=tid&7,r=ro*C+rank;
float M=-1e30f;
#pragma unroll
for(int s2=0;s2<C;s2++)M=fmaxf(M,oml[(ro*C+s2)*2]);
float lt=0.f,acc[8];
#pragma unroll
for(int e=0;e<8;e++)acc[e]=0.f;
#pragma unroll
for(int s2=0;s2<C;s2++){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s2)*2);
const float w=ml.y*ex2(ml.x-M);
lt+=w;
const uint4 hv=*reinterpret_cast<const uint4*>(obuf+(ro*C+s2)*64+dg*8);
const uint32_t hw[4]={hv.x,hv.y,hv.z,hv.w};
#pragma unroll
for(int k=0;k<4;k++){
const __half2 h=*reinterpret_cast<const __half2*>(&hw[k]);
acc[2*k]+=__low2float(h)*w;acc[2*k+1]+=__high2float(h)*w;
}
}
const float scl=vsc*__frcp_rn(lt);
float ss=0.f;
#pragma unroll
for(int e=0;e<8;e++){acc[e]*=scl;ss+=acc[e]*acc[e];}
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);
if(r<ROWS){
const float rr=rsqrtf(ss*(1.f/64.f)+SW_EPS);
const uint4 gv=*reinterpret_cast<const uint4*>(gsm+ro*64+dg*8);
const uint32_t gw4[4]={gv.x,gv.y,gv.z,gv.w};
uint32_t ov[4];
#pragma unroll
for(int k=0;k<4;k++){
const __half2 g2=*reinterpret_cast<const __half2*>(&gw4[k]);
const __nv_bfloat162 o2=__floats2bfloat162_rn(acc[2*k]*rr*__low2float(g2),acc[2*k+1]*rr*__high2float(g2));
ov[k]=*reinterpret_cast<const uint32_t*>(&o2);
}
const int tok=r>>3,qh=r&7;
*reinterpret_cast<uint4*>(p.out+(long long)(trow+tok)*p.Hq*64+(hg*8+qh)*64+dg*8)=make_uint4(ov[0],ov[1],ov[2],ov[3]);
}
}
ATS_ST(11,tid==0,0);
ATS_TT(6);
}



static unsigned long long ats_code_va(const void*fn){
CUfunction f=nullptr;
if(cudaGetFuncBySymbol(&f,fn)!=cudaSuccess||f==nullptr){(void)cudaGetLastError();return 0;}
void*pfn=nullptr;
cudaDriverEntryPointQueryResult q;
if(cudaGetDriverEntryPointByVersion("cuFuncGetModule",&pfn,11000,cudaEnableDefault,&q)!=cudaSuccess||pfn==nullptr||
q!=cudaDriverEntryPointSuccess){(void)cudaGetLastError();return 0;}
CUmodule m=nullptr;
if(reinterpret_cast<CUresult(*)(CUmodule*,CUfunction)>(pfn)(&m,f)!=CUDA_SUCCESS||m==nullptr)return 0;
const unsigned long long*w=reinterpret_cast<const unsigned long long*>(f);
if(w[4]!=reinterpret_cast<unsigned long long>(m))return 0;
const unsigned long long va=w[13];
if(va==0||(va&127ull)!=0||va<(1ull<<32)||va>=(1ull<<47))return 0;
if(va==reinterpret_cast<unsigned long long>(f)||va==reinterpret_cast<unsigned long long>(m))return 0;
cudaPointerAttributes at;
const cudaError_t e=cudaPointerGetAttributes(&at,reinterpret_cast<const void*>(va));
(void)cudaGetLastError();
if(e==cudaSuccess&&at.type!=cudaMemoryTypeUnregistered)return 0;
return va;
}

template<int C,int E>
static int64_t ats_launch(const SwP&p,int B,cudaStream_t stream,bool query){
using Cf=AtsCfg<C>;
auto kern=ats_kernel<C,E>;
static const unsigned long long code_va=ATS_CPF?ats_code_va(reinterpret_cast<const void*>(kern)):0ull;
const int ncta=C*p.Hkv*B;
const unsigned code_slice=ncta>0?(((64u<<10)+ncta-1)/ncta+127u)/128u*128u:0u;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv,B);
cfg.blockDim=dim3(SW_WTHREADS);
cfg.dynamicSmemBytes=Cf::SMEM;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=2;
if(query){
int ncl=-1;
cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);
if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}
return ncl;
}
cudaLaunchKernelEx(&cfg,kern,p,code_va,code_slice);
return 0;
}


#define SW_CFGS(X) \
X(0, 1, 1, 16, 2, 8, 0, 1, 0, 0) X(2, 1, 2, 8, 3, 8, 0, 1, 0, 0) X(22, 1, 1, 8, 2, 8, 0, 8, 0, 0) X(25, 1, 1, 4, 2, 8, 0, 8, 0, 0) \
X(30, 8, 1, 2, 1, 32, 0, 8, 1, 0) X(31, 8, 1, 3, 1, 32, 0, 8, 1, 0)

static int64_t sw_dispatch(const SwP&p,int B,cudaStream_t stream,int64_t cid,bool query,int ng=0){

if(cid==41){
if(ng)return p.early?sd_launch<8,1,4,1>(p,B,stream,query):sd_launch<8,0,4,1>(p,B,stream,query);
return p.early?sd_launch<8,1,4>(p,B,stream,query):sd_launch<8,0,4>(p,B,stream,query);
}
TORCH_CHECK(!(ng&&(cid==50||cid==51)), "adsw: att8s configs 50/51 have no AD_NOGATE variant");
switch(cid){
case 50:return p.early?ats_launch<2,1>(p,B,stream,query):ats_launch<2,0>(p,B,stream,query);
case 51:return p.early?ats_launch<3,1>(p,B,stream,query):ats_launch<3,0>(p,B,stream,query);
}
TORCH_CHECK(false, "adsw: unknown config id");
return 0;
}

static int sw_hs(int64_t cid){
if(cid==41)return 2;
switch(cid){
}
return 1;
}

void adsw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,
int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t cid,
int64_t early,torch::Tensor ws,torch::Tensor wcnt,int64_t nogate){
SwP p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ws=ws.data_ptr<float>();
p.wcnt=reinterpret_cast<unsigned int*>(wcnt.data_ptr<int>());
int sh=0;
while((1LL<<sh)<page_size)sh++;
TORCH_CHECK((1LL<<sh)==page_size, "adsw: page_size must be a power of 2");
TORCH_CHECK(qkv.dim()==2&&qkv.stride(1)==1, "adsw: qkv rows must be unit-stride");
TORCH_CHECK(page_table.dim()==2&&page_table.stride(1)==1, "adsw: page_table rows must be unit-stride");
TORCH_CHECK(kc.is_contiguous()&&vc.is_contiguous(), "adsw: the caches must be contiguous");
TORCH_CHECK(cache_loc.is_contiguous()&&seq_lens.is_contiguous()&&out.is_contiguous(), "adsw: contiguous cache_loc, seq_lens, out");
TORCH_CHECK(kc.size(-1)==64&&kc.size(-2)==Hkv, "adsw: cache layout [pages, page_size, Hkv, 64]");
p.Hq=Hq;p.Hkv=Hkv;p.ps_shift=sh;p.window=window;p.max_pages=page_table.stride(0);
p.rs=qkv.stride(0);p.rope=rope;p.early=early?1:0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
TORCH_CHECK(Hkv%sw_hs(cid)==0, "adsw: Hkv must be a multiple of HS");
sw_dispatch(p,(int)B,at::cuda::getCurrentCUDAStream(),cid,false,nogate?1:0);
}

torch::Tensor adsw_trace(){

















return torch::empty({0},torch::dtype(torch::kInt64));

}

int64_t adsw_max_clusters(int64_t Hkv,int64_t B,int64_t cid){
SwP p={};
p.Hkv=Hkv;
return sw_dispatch(p,(int)B,at::cuda::getCurrentCUDAStream(),cid,true);
}
"""
ad_ADSW_CFGS = {0: (1, 1, 16), 2: (1, 2, 8), 22: (8, 1, 8), 25: (8, 1, 4), 30: (8, 1, 2), 31: (8, 1, 3), 41: (1, 2, 8), 50: (8, 1, 2), 51: (8, 1, 3)}
ad_ATS_W8 = 1
ad_ADSW_G = set()
ad_ADSW_Q1_CFG = 41
ad_ADSW_Q1S_CFG = 0
ad_ADSW_TS_CFG = 25
ad_ADSW_EARLY = 0
def ad__adsw_wgmma_src():
 regs = ",".join(f"%{i}" for i in range(32))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(32))
 out = []
 for name, ins, tail, accarg, nd in (("wg_qk64", "m64n64k32.f32.e4m3.e4m3", "p, 1, 1", '"r"(acc)', 32),
 ("wg_qk128", "m64n128k32.f32.e4m3.e4m3", "p, 1, 1", '"r"(acc)', 64),
 ("wg_pv", "m64n64k16.f32.f16.f16", "p, 1, 1, 1", '"r"(1)', 32)):
  regs = ",".join(f"%{i}" for i in range(nd))
  outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
  sig = "int /*unused*/ = 1" if name == "wg_pv" else "int acc"
  out.append(f"__device__ __forceinline__ void {name}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, {sig}) {{\n"
 f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.{ins} {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, {tail};\\n}}\\n"\n'
 f"    : {outs}\n"
 f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), {accarg});\n}}\n')
 regs = ",".join(f"%{i}" for i in range(32))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(32))
 out.append("__device__ __forceinline__ void wg_qk64ss(float (&d)[32], uint64_t da, uint64_t db, int acc) {\n"
 '  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %34, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {{{regs}}}, %32, %33, p, 1, 1;\\n}}\\n"\n'
 f"    : {outs}\n"
 '    : "l"(da), "l"(db), "r"(acc));\n}\n')
 return "".join(out)
ad_ADSW_CUDA = ad_ADSW_CUDA.replace("@@WGMMA@@", ad__adsw_wgmma_src())
ad__ADSW_EXT = None
def ad__adsw_ext():
 global ad__ADSW_EXT
 if ad__ADSW_EXT is None:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}.{minor}" + ("a" if major == 9 else "")
  saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
  os.environ["TORCH_CUDA_ARCH_LIST"] = arch
  flags = os.environ.get("ADSW_FLAGS", "") + ((" -DATS_QSPLIT=1" if (ad_AD_QS_SWQ1 and ad_AD_QS_SWQ8) else " -DATS_QSPLIT=1 -DADSD_QSPLIT=0" if ad_AD_QS_SWQ8 else " -DADSD_QSPLIT=1" if ad_AD_QS_SWQ1 else "") if ad_AD_QSPLIT else "")
  try:
   tag = hashlib.sha1((ad_ADSW_CPP + ad_ADSW_CUDA + flags).encode()).hexdigest()[:10]
   ad__ADSW_EXT = load_inline(name=f"adsw_{major}{minor}_{tag}", cpp_sources=ad_ADSW_CPP, cuda_sources=ad_ADSW_CUDA,
 functions=["adsw_forward", "adsw_max_clusters", "adsw_trace"],
 extra_cuda_cflags=["-O3", "-lineinfo"] + flags.split())
  finally:
   if saved is None:
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
   else:
    os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 return ad__ADSW_EXT
ad__ADSW_INV_FREQ = {}
def ad__adsw_inv_freq(theta, device):
 key = (float(theta), str(device))
 if key not in ad__ADSW_INV_FREQ:
  if theta:
   ad__ADSW_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
  else:
   ad__ADSW_INV_FREQ[key] = torch.zeros(32, device=device)
 return ad__ADSW_INV_FREQ[key]
ad__ADSW_WS = {}
def ad__adsw_ws(dev, cid, B, L, hkv):
 if cid not in ad_ADSW_G:
  key = (str(dev), 0, 0)
  if key not in ad__ADSW_WS:
   ad__ADSW_WS[key] = (torch.zeros(1, device=dev, dtype=torch.float32), torch.zeros(1, device=dev, dtype=torch.int32))
  return ad__ADSW_WS[key]
 _, hs, c = ad_ADSW_CFGS[cid]
 zy = B * (8 if L == 8 else 1) * (hkv // hs)
 key = (str(dev), zy, c * hs * 8 * 68)
 if key not in ad__ADSW_WS:
  ad__ADSW_WS[key] = (torch.empty(zy * c * hs * 8 * 68, device=dev, dtype=torch.float32),
 torch.zeros(zy, device=dev, dtype=torch.int32))
 return ad__ADSW_WS[key]
def ad__adsw_early(cid):
 env = os.environ.get("ADSW_EARLY_FORCE", "")
 if env:
  return int(env)
 e = ad_ADSW_EARLY
 return int(cid in e) if isinstance(e, (set, frozenset, list, tuple, dict)) else int(bool(e))
def ad__adsw_pick(B, L):
 env = os.environ.get(f"ADSW_CFG_{L}", "") or os.environ.get("ADSW_CFG", "")
 if env:
  return int(env)
 if L == 1:
  return ad_ADSW_Q1S_CFG if B <= 2 else ad_ADSW_Q1_CFG
 if B <= 2:
  return ad_ADSW_TS_CFG
 if ad_ATS_W8:
  return 51 if B <= 19 else 50
 return 31 if B <= 19 else 30
def ad_adsw_prefer(B, L):
 return True
def ad_adsw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None,
 nogate=0):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 W = cfg["window"]
 assert cfg["head_dim"] == 64 and hq == 8 * hkv and L in (1, 8) and 0 < W <= 2048
 dev = qkv.device
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 cid = ad__adsw_pick(B, L)
 assert cid in (41, 50, 51, 63), "dl-slim --dl: only adsd (41/63) and att8s (50/51) are built; B <= 2 runs ats"
 if nogate and cid in (50, 51):
  cid = 31
 assert ad_ADSW_CFGS[cid][0] == L
 ad__adsw_ext().adsw_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table,
 seq_lens, ad__adsw_inv_freq(theta, dev), out, B, L, hq, hkv, cfg["page_size"], W,
 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), cid,
 ad__adsw_early(cid), *ad__adsw_ws(dev, cid, B, L, hkv), int(nogate))
 return out
ad__NSM = {}
def ad__num_sms():
 d = torch.cuda.current_device()
 if d not in ad__NSM:
  ad__NSM[d] = torch.cuda.get_device_properties(d).multi_processor_count
 return ad__NSM[d]
def ad__path(L, cfg, max_pages=None):
 mode = os.environ.get("AD_PATH", "")
 if mode:
  return mode
 if cfg["window"] and cfg["batch"] <= 2 and ad_ats_supported(cfg):
  return "ats"
 if cfg["window"] and ad_adsw_prefer(cfg["batch"], L):
  return "adsw"
 if L == 1 and not cfg["window"] and cfg["batch"] == 1 and ad_a1_supported(cfg, max_pages, ad__num_sms()):
  return "a1"
 if L == 1 and not cfg["window"] and ad_adbw_supported(cfg):
  return "adbw"
 if L == 8 and not cfg["window"] and cfg["batch"] == 1 and ad_a8_supported(cfg, max_pages, ad__num_sms()):
  return "a8"
 if L == 8 and not cfg["window"] and ad_att8_supported(cfg):
  return "att8"
 if L == 8 and not cfg["window"] and ad_adq8x_supported(cfg):
  return "adq8x"
 raise AssertionError("dl-slim: unsupported attention shape; use the full ad file for this shape")
def ad_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 assert cfg["head_dim"] == 64 and hq == 8 * hkv and hkv % 2 == 0
 T = B * L
 qkv = qkv.reshape(T, -1)
 if qkv.stride(1) != 1 or qkv.stride(0) != qkv.size(1):
  qkv = qkv.contiguous()
 if not page_table.is_contiguous():
  page_table = page_table.contiguous()
 if not cache_loc.is_contiguous():
  cache_loc = cache_loc.contiguous()
 if not seq_lens.is_contiguous():
  seq_lens = seq_lens.contiguous()
 assert k_cache.is_contiguous() and v_cache.is_contiguous(), "k_cache / v_cache must be contiguous (written in place)"
 if out is not None and not (out.is_contiguous() and out.numel() == T * hq * 64):
  res = ad_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg)
  out.copy_(res.view(out.shape))
  return out
 ng = 1 if (ad_AD_NOGATE and T <= 32) else 0
 assert not ng, "dl-slim --dl: AD_NOGATE is not supported (GATE_SPLIT paused)"
 path = ad__path(L, cfg, page_table.shape[1])
 if path == "ats" and ng:
  path = "adsw"
 if path == "a8" and ng:
  path = "adq8x"
 if path == "ats":
  return ad_ats_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg,
 out)
 if path == "a1":
  return ad_a1_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out)
 if path == "a8":
  return ad_a8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out)
 if path == "att8":
  return ad_att8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out)
 if path == "adq8x":
  return ad_adq8x_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out, nogate=ng)
 if path == "adbw":
  return ad_adbw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out, nogate=ng)
 if path == "adsw":
  return ad_adsw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 cfg, out, nogate=ng)
 raise AssertionError(path)
ad__BUILT = []
def ad__build_all():
 if ad__BUILT:
  return
 import concurrent.futures
 fns = list(dict.fromkeys([ad__adsw_ext, ad__adbw_ext, ad__adq8x_ext, ad__a1_ext, ad__at8_ext, ad__a8_ext, ad__ats_ext]))
 fns.append(ad__ats8_ext)
 try:
  workers = int(os.environ.get("AD_BUILD_WORKERS", "0"))
 except ValueError:
  workers = 0
 if workers <= 0:
  workers = min(5, os.cpu_count() or 1)
 major, minor = torch.cuda.get_device_capability()
 saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
 os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")
 try:
  if workers == 1:
   for fn in fns:
    fn()
  else:
   with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    for fut in [ex.submit(fn) for fn in fns]:
     fut.result()
 finally:
  if saved is None:
   os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
  else:
   os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 ad__BUILT.append(True)
def ad_kernel_fn(data: ad_Inputs) -> torch.Tensor:
 ad__build_all()
 cfg = data["config"]
 out = ad_gated_attention_decode(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
 data["v_scale"], data["page_table"], data["seq_lens"], cfg)
 return out.view(cfg["batch"], cfg["q_len"], cfg["num_q_heads"] * 64)
_H_ADSW, _H_AT8 = adsw_gated_attention_decode, att8_gated_attention_decode
def adbw_gated_attention_decode(*a, **k):
 return ad_adbw_gated_attention_decode(*a, **k)
def adsw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None, nogate=0):
 if cfg["q_len"] == 8 and 3 <= cfg["batch"] <= 19:
  return ad_adsw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out, nogate=nogate)
 return _H_ADSW(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out, nogate=nogate)
def att8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None):
 if ar8_supported(cfg) and cfg["batch"] <= 64:
  return ar8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out)
 return ad_att8_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out)
ARS_CPP = r'''
#include <torch/extension.h>
int64_t ars_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor k_cache,torch::Tensor v_cache,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor trace,int64_t B,int64_t L,int64_t Hq,
int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,
int64_t C,int64_t pdl,int64_t query);
'''
ARS_CUDA = r'''#define ARS_QRS 1
#define ARS_GT 1
#define ARS_W1 1
#define ARS_N0 1

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define ARS_EPS 1e-5f
#ifndef ARS_GT
#define ARS_GT 0
#endif
#if ARS_GT >= 2
#define APTI(sh, i) ((sh) ? (i) : (((i) & ~63) | (((i) & 7) << 3) | (((i) >> 3) & 7)))
#else
#define APTI(sh, i) (i)
#endif
#ifndef ARS_W1
#define ARS_W1 0
#endif
#ifndef ARS_WL
#define ARS_WL 0
#endif
#ifndef ARS_NSH
#define ARS_NSH 0
#endif
#ifndef ARS_XOV
#define ARS_XOV 0
#endif
#ifdef ARS_BE
#define ARS_LIKELY0(x) __builtin_expect(!!(x), 0)
#else
#define ARS_LIKELY0(x) (x)
#endif
#ifndef ARS_GW4
#define ARS_GW4 0
#endif
#ifndef ARS_MF
#define ARS_MF 1
#endif
#ifndef ARS_MT
#define ARS_MT 8.5f
#endif
#ifndef ARS_F16P
#define ARS_F16P 1
#endif
#ifndef ARS_NCW
#define ARS_NCW 3
#endif
#ifndef ARS_QRS
#define ARS_QRS 0
#endif
#ifndef ARS_N0
#define ARS_N0 0
#endif
#ifndef ARS_PP
#define ARS_PP 0
#endif
#ifndef ARS_MB
#define ARS_MB 4.f
#endif

struct ArsP{
const __nv_bfloat16*qkv;const int64_t*cache_loc;uint8_t*kc;uint8_t*vc;
const float*k_scale;const float*v_scale;const int*page_table;const int*seq_lens;const float*inv_freq;
__nv_bfloat16*out;unsigned long long*tr;
int Hq,Hkv,ps_shift,window,max_pages,rs,rope;
float scale2;
};

__device__ __forceinline__ uint32_t su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ float aex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));return y;}
__device__ __forceinline__ uint32_t ae4m3x2(float lo,float hi){
unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi), "f"(lo));return(uint32_t)r;
}
__device__ __forceinline__ void ambar_init(uint32_t a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n): "memory");}
__device__ __forceinline__ void amwait(uint32_t a){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a): "memory");
}while(!ok);
}
__device__ __forceinline__ void amwait_cl(uint32_t a){
uint32_t ok;
do{
asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok): "r"(a): "memory");
}while(!ok);
}
__device__ __forceinline__ void amarrive(uint32_t a){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a): "memory");}
__device__ __forceinline__ void amarrive_tx(uint32_t a,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes): "memory");
}
__device__ __forceinline__ void acp_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a): "memory");}
__device__ __forceinline__ void afence_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
__device__ __forceinline__ void abar(int id,int n){asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n): "memory");}
__device__ __forceinline__ void asts128(uint32_t a,uint4 v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w): "memory");
}
__device__ __forceinline__ uint2 ald_coh_u2(const void*ptr){
uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y): "l"(ptr): "memory");return v;
}
__device__ __forceinline__ uint4 ald_coh_u4(const void*ptr){
uint4 v;asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w): "l"(ptr): "memory");return v;
}
__device__ __forceinline__ void acl_arrive(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");}
__device__ __forceinline__ void acl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");}
__device__ __forceinline__ uint32_t amapa(uint32_t a,int rank){
uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r): "r"(a), "r"(rank));return r;
}
__device__ __forceinline__ void ast_async_v2(uint32_t a,float x,float y,uint32_t mb){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n" :: "r"(a), "f"(x), "f"(y), "r"(mb): "memory");
}
__device__ __forceinline__ void aldsm_x4_t(uint32_t(&r)[4],uint32_t a){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]): "r"(a): "memory");
}
__device__ __forceinline__ void astsm_x4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3): "memory");
}
__device__ __forceinline__ void awg_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
__device__ __forceinline__ void awg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>__device__ __forceinline__ void awg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N): "memory");}
template<int N>__device__ __forceinline__ void awg_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("" : "+f"(x[i]):: "memory");
}

__device__ __forceinline__ uint64_t adesc(uint32_t saddr,uint32_t lbo16,uint32_t sbo16,uint32_t swz){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|((uint64_t)sbo16<<32)|((uint64_t)swz<<62);
}

__device__ __forceinline__ uint32_t asw(int r,int c){return r*64+((c^((r>>1)&3))<<4);}
__device__ __forceinline__ unsigned long long agt(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t):: "memory");return t;}
__device__ __forceinline__ void ars_qk64(float (&d)[32], uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void ars_pv72(float(&d)[36],const uint32_t(&a)[4],uint64_t db){
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void ars_qk64rs(float (&d)[32], const uint32_t (&a)[4], uint64_t db, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}


#ifdef ARS_TRACE
__device__ __forceinline__ long long ack(){long long t;asm volatile("mov.u64 %0, %%clock64;" : "=l"(t):: "memory");return t;}
#define ATR(k) do { p.tr[cta * 64 + (k)] = ack(); } while (0)
#define ATP(k) do { if (tid == 0 && kq < 3) p.tr[cta * 64 + 32 + kq * 6 + (k)] = ack(); } while (0)
#else
#define ATR(k) do {} while (0)
#define ATP(k) do {} while (0)
#endif









template<int C,int NCW>struct A8Cfg{
static constexpr int TK=64,TSTR=8704,NTM=(32+C-1)/C+1,ROWS=64,NRO=(ROWS+C-1)/C;
static constexpr int OFF_Q=NTM*TSTR;
static constexpr int XS=(NCW-1)*38*128*4;
static constexpr bool XO=ARS_XOV&&NTM*TSTR>=XS;
static constexpr int OFF_X=XO?0:OFF_Q+4096;
static constexpr int OFF_OB=XO?OFF_Q+4096:OFF_X+XS;
static constexpr int OFF_OM=OFF_OB+NRO*C*64*4;
static constexpr int OFF_G=OFF_OM+NRO*C*8;
static constexpr int OFF_R=OFF_G+NRO*64*2;
static constexpr int OFF_PT=OFF_R+8*32*8;
static constexpr int PTN=(NTM-1)*TK+8;
static constexpr int OFF_MB=OFF_PT+PTN*4;
static constexpr int SMEM=1024+OFF_MB+(3*NTM+1)*8;
static_assert(SMEM<=227*1024, "smem");
};

template<int C,int NCW>
__global__ void __launch_bounds__(NCW*128+(ARS_GW4?192:128),1)ars8_kernel(ArsP p){
using Cf=A8Cfg<C,NCW>;
constexpr int NCT=NCW*128,NTH=NCT+(ARS_GW4?192:128),GW0=NCW*4,GWN=ARS_GW4?4:2;
constexpr int TK=Cf::TK,TSTR=Cf::TSTR,NTM=Cf::NTM,NRO=Cf::NRO;
extern __shared__ __align__(128)uint8_t smem_raw[];
uint8_t*sm=smem_raw+((1024u-(su32(smem_raw)&1023u))&1023u);
const uint32_t sb=su32(sm);
const uint32_t q_u=sb+Cf::OFF_Q;
float*xb=reinterpret_cast<float*>(sm+Cf::OFF_X);
float*obuf=reinterpret_cast<float*>(sm+Cf::OFF_OB);
float*oml=reinterpret_cast<float*>(sm+Cf::OFF_OM);
__nv_bfloat16*gsm=reinterpret_cast<__nv_bfloat16*>(sm+Cf::OFF_G);
float2*rtab=reinterpret_cast<float2*>(sm+Cf::OFF_R);
int*pts=reinterpret_cast<int*>(sm+Cf::OFF_PT);
const uint32_t landed_u=sb+Cf::OFF_MB,kready_u=landed_u+NTM*8,vready_u=kready_u+NTM*8;
const uint32_t ombar_u=vready_u+NTM*8;

const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int rank=blockIdx.x,h=blockIdx.y,b=blockIdx.z;
#ifdef ARS_TRACE
const unsigned cta=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
#endif
constexpr int L=8;
const int nr=rank<Cf::ROWS?(Cf::ROWS-rank+C-1)/C:0;
if(tid==0){
ATR(0);
#ifdef ARS_TRACE
p.tr[cta*64+31]=agt();
#endif
for(int i=0;i<NTM;i++){ambar_init(landed_u+i*8,ARS_GW4?128:32);ambar_init(kready_u+i*8,1);ambar_init(vready_u+i*8,1);}
ambar_init(ombar_u,1);
amarrive_tx(ombar_u,nr*C*(ARS_F16P?64*2+8:64*4+8));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
const int seq=__ldg(p.seq_lens+b);
const bool own_new=rank==(ARS_N0?0:C-1);

constexpr int NV=80,VPP=NCT/16,NPASS=(NV+VPP-1)/VPP;
uint2 raw[NPASS];
long long crow=0;
float ifq=0.f,vsc_ld=1.f;
uint4 gv=make_uint4(0,0,0,0);
const int trow=b*8;
if(tid<NCT){
asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for(int i=0;i<NPASS;i++){
const int v=i*VPP+(tid>>4);
int tok,col;
if(v<64){tok=v>>3;col=h*8+(v&7);}
else{const int u=v-64;tok=u&7;col=(u<8?p.Hq:p.Hq+p.Hkv)+h;}
raw[i]=make_uint2(0,0);
if(v<64||(own_new&&v<NV)){
raw[i]=ald_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+(tid&15)*4);
if(v>=64)crow=__ldg(p.cache_loc+trow+tok);
}
}
if(tid<nr*8){
const int r=(tid>>3)*C+rank;
gv=ald_coh_u4(p.qkv+(long long)(trow+(r>>3))*p.rs+(p.Hq+2*p.Hkv)*64+(h*8+(r&7))*64+(tid&7)*8);
}
ifq=p.rope?__ldg(p.inv_freq+(tid&31)):0.f;
vsc_ld=__ldg(p.v_scale);
}
__syncthreads();
acl_arrive();


const int W1=p.window-1;
const int nc=min(seq,W1),base=seq-nc;
const int NT=(nc+TK-1)/TK;
const int t0=(NT*rank)/C,t1=(NT*(rank+1))/C,nt=t1-t0;
const int k0=t0*TK,cnt=min(nc,t1*TK)-k0;
const int nitems=nt+(own_new?1:0);
const float ksc=__ldg(p.k_scale);

if(__all_sync(0xffffffffu,warp>=GW0&&warp<GW0+GWN)){

const int gt=tid-NCT,gw=warp-GW0;
const int sh=p.ps_shift,psm=(1<<sh)-1;
const int*ptab=p.page_table+(long long)b*p.max_pages;
const int pg0=(base+k0)>>sh;
const int npg=cnt>0?((base+k0+cnt-1)>>sh)-pg0+1:0;
for(int i=gt;i<npg;i+=(ARS_GW4?128:64))
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(su32(pts+APTI(sh,i))), "l"(ptab+pg0+i): "memory");
asm volatile("cp.async.wait_all;\n" ::: "memory");
abar(1,ARS_GW4?128:64);
if(tid==NCT)ATR(1);
const long long HK=(long long)p.Hkv*64;
const int kq=lane>>2,pc=lane&3;
const uint32_t hk32=(uint32_t)HK;
const unsigned long long hoff=h*64+pc*16,kb=(unsigned long long)p.kc+hoff,vb=(unsigned long long)p.vc+hoff;
(void)hk32;(void)kb;(void)vb;
#if ARS_GW4
constexpr int GIN=2;
const int GI0=gw*2;
for(int ti=0;ti<nt;ti++){
#else
constexpr int GIN=8;
constexpr int GI0=0;
for(int ti=gw;ti<nt;ti+=2){
#endif
const uint32_t tb=sb+ti*TSTR;
#ifdef ARS_GWIN
if(ti>=ARS_GWIN)amwait(landed_u+(ti-ARS_GWIN)*8);
#endif
#if ARS_GT
if((ti+1)*TK<=cnt){
#if ARS_GT >= 2
if(sh==0){
const uint4 ra=*reinterpret_cast<const uint4*>(pts+ti*TK+kq*8),rb=*reinterpret_cast<const uint4*>(pts+ti*TK+kq*8+4);
const uint32_t rw[8]={ra.x,ra.y,ra.z,ra.w,rb.x,rb.y,rb.z,rb.w};
#pragma unroll
for(int i=0;i<8;i++){
const uint32_t dk=tb+asw(i*8+kq,pc);
unsigned long long ak,av;
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ak): "r"(rw[i]), "r"(hk32), "l"(kb));
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(av): "r"(rw[i]), "r"(hk32), "l"(vb));
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk), "l"(ak): "memory");
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk+4096), "l"(av): "memory");
}
acp_arrive(landed_u+ti*8);
continue;
}
#endif
const int pos0=base+k0+ti*TK+kq;
#pragma unroll
for(int i=GI0;i<GI0+GIN;i++){
const uint32_t dk=tb+asw(i*8+kq,pc);
const int pos=pos0+i*8;
const uint32_t row=((uint32_t)pts[APTI(sh,(pos>>sh)-pg0)]<<sh)|(uint32_t)(pos&psm);
const unsigned long long off=(unsigned long long)row*hk32;
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk), "l"(kb+off): "memory");
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk+4096), "l"(vb+off): "memory");
}
acp_arrive(landed_u+ti*8);
continue;
}
#endif
#pragma unroll
for(int i=GI0;i<GI0+GIN;i++){
const int jj=i*8+kq,j=ti*TK+jj;
const uint32_t dk=tb+asw(jj,pc),dv=dk+4096;
#ifdef ARS_ZG
if(false){
#else
if(j<cnt){
#endif
const int pos=base+k0+j;
const long long row=((long long)pts[APTI(sh,(pos>>sh)-pg0)]<<sh)|(pos&psm);
const long long off=row*HK+h*64+pc*16;
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk), "l"(p.kc+off): "memory");
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dv), "l"(p.vc+off): "memory");
}else{
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dk), "l"(p.kc): "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dv), "l"(p.vc): "memory");
}
}
acp_arrive(landed_u+ti*8);
}
if(tid==NCT)ATR(56);
}else if(__all_sync(0xffffffffu,warp>=GW0+GWN)){

const int cw=warp-GW0-GWN;
const int lk=8*(lane>>3)+(lane&7),sq=lane>>3,sr=lane&7;
for(int ti=cw;ti<nt;ti+=2){
amwait(landed_u+ti*8);
if(ti==0&&lane==0)ATR(2);
if(ti==nt-1&&lane==0)ATR(8);
afence_async();
#if !ARS_W1
if(lane==0)amarrive(kready_u+ti*8);
#endif
#ifdef ARS_NOCONV
if(lane==0)amarrive(vready_u+ti*8);
continue;
#endif
const uint32_t v=sb+ti*TSTR+4096;


uint32_t r[8][4];
#pragma unroll
for(int u=0;u<8;u++)aldsm_x4_t(r[u],v+asw(32*(u>>2)+lk,u&3));
__syncwarp();
#pragma unroll
for(int u=0;u<8;u++){
const int c=u&3,hh=u>>2;

const uint32_t e0=__byte_perm(r[u][0],r[u][1],0x6420),e1=__byte_perm(r[u][0],r[u][1],0x7531);
const uint32_t e2=__byte_perm(r[u][2],r[u][3],0x6420),e3=__byte_perm(r[u][2],r[u][3],0x7531);
const int nrow=16*c+2*sr+(sq&1),ch=2*hh+(sq>>1);
astsm_x4(v+asw(nrow,ch),e0,e1,e2,e3);
}
afence_async();
if(lane==0)amarrive(vready_u+ti*8);
if(ti==nt-1&&lane==0)ATR(9);
}
}else{

const float vsc_inv=1.f/vsc_ld,ksc_inv=1.f/ksc;
const int d0=(tid&15)*4;
if(tid<nr*8)*reinterpret_cast<uint4*>(gsm+(tid>>3)*64+(tid&7)*8)=gv;
if(tid==0)ATR(52);
if(p.rope&&tid<256){
float sn,cs;
sincosf(__fmul_rn((float)(seq+(tid>>5)),ifq),&sn,&cs);
rtab[tid]=make_float2(sn,cs);
}

for(int i=tid;i<NTM*32;i+=NCT)
asts128(sb+(i>>5)*TSTR+8192+(i&31)*16,make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u));
if(own_new)
for(int i=tid;i<512;i+=NCT)asts128(sb+nt*TSTR+i*16,make_uint4(0,0,0,0));
abar(2,NCT);
if(tid==0)ATR(53);
#pragma unroll
for(int i=0;i<NPASS;i++){
const int v=i*VPP+(tid>>4);
if(v>=NV||(v>=64&&!own_new))continue;
const bool isq=v<64,isv=v>=72;
const int tok=isq?(v>>3):((v-64)&7);
__nv_bfloat162 x01=*reinterpret_cast<__nv_bfloat162*>(&raw[i].x),x23=*reinterpret_cast<__nv_bfloat162*>(&raw[i].y);
float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);
float ss=x0*x0+x1*x1+x2*x2+x3*x3;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
const float s=isv?vsc_inv:rsqrtf(ss*(1.f/64.f)+ARS_EPS);
x0*=s;x1*=s;x2*=s;x3*=s;
if(!isv&&p.rope){
const float2 a0=rtab[tok*32+(d0>>1)],a1=rtab[tok*32+(d0>>1)+1];
const float y0=x0*a0.y-x1*a0.x,y1=x0*a0.x+x1*a0.y;
const float y2=x2*a1.y-x3*a1.x,y3=x2*a1.x+x3*a1.y;
x0=y0;x1=y1;x2=y2;x3=y3;
}
if(!isq&&!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}
const uint32_t packed=ae4m3x2(x0,x1)|(ae4m3x2(x2,x3)<<16);
if(isq){
*reinterpret_cast<uint32_t*>(sm+Cf::OFF_Q+asw(v,d0>>4)+(d0&15))=packed;
}else{
*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow*(p.Hkv*64)+h*64+d0)=packed;
if(!isv){
*reinterpret_cast<uint32_t*>(sm+nt*TSTR+asw(tok,d0>>4)+(d0&15))=packed;
}else{


const int lc=4*(tok>>1)+(tok&1);
#pragma unroll
for(int e=0;e<4;e++)
sm[nt*TSTR+4096+asw(d0+e,lc>>4)+(lc&15)]=(uint8_t)(packed>>(8*e));
}
}
}
afence_async();
abar(2,NCT);
if(tid==0)ATR(3);


const int w=(int)__reduce_max_sync(0xffffffffu,(unsigned)(warp>>2)),wl=warp&3,g=lane>>2,t=lane&3;
const int nitu=(int)__reduce_max_sync(0xffffffffu,(unsigned)(nitems)),ntu=(int)__reduce_max_sync(0xffffffffu,(unsigned)(nt));
const bool ownu=__all_sync(0xffffffffu,own_new);
const float sc=p.scale2*ksc;
float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;
float m0=-1e30f,m1=-1e30f;
const int tA=2*wl,tB=tA+1;
const int loA=max(0,tA+nc-W1),loB=max(0,tB+nc-W1),lomax=max(0,L-1+nc-W1);
const uint64_t dq0=adesc(q_u,1,32,2),dq1=adesc(q_u+32,1,32,2);
#if ARS_QRS

uint32_t qa[2][4];
{
const int rA=16*wl+g,rB=rA+8;
#pragma unroll
for(int ks=0;ks<2;ks++){
qa[ks][0]=*reinterpret_cast<const uint32_t*>(sm+Cf::OFF_Q+asw(rA,2*ks)+4*t);
qa[ks][1]=*reinterpret_cast<const uint32_t*>(sm+Cf::OFF_Q+asw(rB,2*ks)+4*t);
qa[ks][2]=*reinterpret_cast<const uint32_t*>(sm+Cf::OFF_Q+asw(rA,2*ks+1)+4*t);
qa[ks][3]=*reinterpret_cast<const uint32_t*>(sm+Cf::OFF_Q+asw(rB,2*ks+1)+4*t);
}
}
#endif
#if ARS_WL
auto acwait=[&](uint32_t a){if(lane==0)amwait(a);__syncwarp();};
#else
auto acwait=[&](uint32_t a){amwait(a);};
#endif
uint32_t pa[2][4]={{0,0,0,0},{0,0,0,0}};
int kq=0;
const int n0=(nitems+1)>>1,n1=nitems>>1;
#if ARS_PP
if(w==1&&n0>0)asm volatile("bar.arrive 4, 256;\n" ::: "memory");
#endif
#ifdef ARS_URN
#pragma unroll 4
#endif
for(int it=w;it<nitu;it+=NCW,kq++){
const bool isnew=ownu&&it==0;
const int ti=ownu?(it==0?ntu:it-1):it;
const uint32_t kt=sb+ti*TSTR;
ATP(0);
#if ARS_W1
if(!isnew)acwait(vready_u+ti*8);
#else
if(!isnew)acwait(kready_u+ti*8);
#endif
ATP(1);
#ifdef ARS_NOCONS
if(!isnew)amwait(vready_u+ti*8);
continue;
#endif
float s[32];
awg_fence();
#ifdef ARS_STG
if(kq==0&&w>0){
long long t0,t1;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0):: "memory");
do{asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1):: "memory");}while(t1-t0<ARS_STG*w);
}
#endif
#if ARS_QRS
ars_qk64rs(s,qa[0],adesc(kt,1,32,2),0);
ars_qk64rs(s,qa[1],adesc(kt+32,1,32,2),1);
#else
ars_qk64(s,dq0,adesc(kt,1,32,2),0);
ars_qk64(s,dq1,adesc(kt+32,1,32,2),1);
#endif
awg_commit();
awg_wait<0>();
awg_pin(s);
ATP(2);
awg_pin(o);
#pragma unroll
for(int ks=0;ks<2;ks++)asm volatile("" : "+r"(pa[ks][0]), "+r"(pa[ks][1]), "+r"(pa[ks][2]), "+r"(pa[ks][3]):: "memory");

const int w0=k0+ti*TK;
if(ARS_LIKELY0(isnew)){
#pragma unroll
for(int j=0;j<8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=8*j+2*t+(e&1);
if(kp>((e<2)?tA:tB))s[4*j+e]=-INFINITY;
}
}else if(ARS_LIKELY0(w0<lomax||w0+TK>nc)){
#pragma unroll
for(int j=0;j<8;j++)
#pragma unroll
for(int e=0;e<4;e++){
const int kp=w0+8*j+2*t+(e&1);
if(kp>=nc||kp<((e<2)?loA:loB))s[4*j+e]=-INFINITY;
}
}
auto mkp=[&](float nm0,float nm1){
#pragma unroll
for(int ks=0;ks<2;ks++){
const int q=16*ks;
pa[ks][0]=ae4m3x2(aex2(fmaf(s[q+0],sc,nm0)),aex2(fmaf(s[q+1],sc,nm0)))|
(ae4m3x2(aex2(fmaf(s[q+4],sc,nm0)),aex2(fmaf(s[q+5],sc,nm0)))<<16);
pa[ks][1]=ae4m3x2(aex2(fmaf(s[q+2],sc,nm1)),aex2(fmaf(s[q+3],sc,nm1)))|
(ae4m3x2(aex2(fmaf(s[q+6],sc,nm1)),aex2(fmaf(s[q+7],sc,nm1)))<<16);
pa[ks][2]=ae4m3x2(aex2(fmaf(s[q+8],sc,nm0)),aex2(fmaf(s[q+9],sc,nm0)))|
(ae4m3x2(aex2(fmaf(s[q+12],sc,nm0)),aex2(fmaf(s[q+13],sc,nm0)))<<16);
pa[ks][3]=ae4m3x2(aex2(fmaf(s[q+10],sc,nm1)),aex2(fmaf(s[q+11],sc,nm1)))|
(ae4m3x2(aex2(fmaf(s[q+14],sc,nm1)),aex2(fmaf(s[q+15],sc,nm1)))<<16);
}
};
#if ARS_PP
abar(4+w,256);
#endif
#ifdef ARS_RING
if(it>=ARS_RING)abar(4+w,256);
#endif
#if ARS_MF
{
float mx0=fmaxf(fmaxf(s[0],s[1]),fmaxf(s[4],s[5])),mx1=fmaxf(fmaxf(s[2],s[3]),fmaxf(s[6],s[7]));
#pragma unroll
for(int j=2;j<8;j+=2){
mx0=fmaxf(mx0,fmaxf(fmaxf(s[4*j],s[4*j+1]),fmaxf(s[4*j+4],s[4*j+5])));
mx1=fmaxf(mx1,fmaxf(fmaxf(s[4*j+2],s[4*j+3]),fmaxf(s[4*j+6],s[4*j+7])));
}
#if !ARS_NSH
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
#endif
const bool ex=__any_sync(~0u,fmaf(mx0,sc,-m0)>ARS_MT||fmaf(mx1,sc,-m1)>ARS_MT);
#ifdef ARS_TRACE
if(ex&&kq>0&&lane==0)atomicAdd(reinterpret_cast<unsigned long long*>(p.tr+cta*64+63),1ull);
if(kq>0&&lane==0)atomicAdd(reinterpret_cast<unsigned long long*>(p.tr+cta*64+62),1ull);
#endif
if(ex){
#if ARS_NSH
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
#endif
const float n0=fmaxf(m0,mx0*sc-ARS_MB),n1=fmaxf(m1,mx1*sc-ARS_MB);
const float c0=aex2(m0-n0),c1=aex2(m1-n1);
m0=n0;m1=n1;
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
}
mkp(-m0,-m1);
}
#else
bool ex=kq==0;
if(!ex){
mkp(-m0,-m1);
const uint32_t sat=(pa[0][0]+0x04040404u)|(pa[0][1]+0x04040404u)|(pa[0][2]+0x04040404u)|(pa[0][3]+0x04040404u)|
(pa[1][0]+0x04040404u)|(pa[1][1]+0x04040404u)|(pa[1][2]+0x04040404u)|(pa[1][3]+0x04040404u);
ex=__any_sync(~0u,(sat&0x80808080u)!=0u);
}
#ifdef ARS_TRACE
if(ex&&kq>0&&lane==0)atomicAdd(reinterpret_cast<unsigned long long*>(p.tr+cta*64+63),1ull);
if(kq>0&&lane==0)atomicAdd(reinterpret_cast<unsigned long long*>(p.tr+cta*64+62),1ull);
#endif
if(ex){
float mx0=-INFINITY,mx1=-INFINITY;
#pragma unroll
for(int j=0;j<8;j++){
mx0=fmaxf(mx0,fmaxf(s[4*j],s[4*j+1]));
mx1=fmaxf(mx1,fmaxf(s[4*j+2],s[4*j+3]));
}
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));
const float n0=fmaxf(m0,mx0*sc-ARS_MB),n1=fmaxf(m1,mx1*sc-ARS_MB);
const float c0=aex2(m0-n0),c1=aex2(m1-n1);
m0=n0;m1=n1;
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
mkp(-m0,-m1);
}
#endif
#ifdef ARS_RING
if(it+ARS_RING<nitems)asm volatile("bar.arrive %0, 256;\n" :: "r"(4+(it+ARS_RING)%NCW): "memory");
#endif
#if ARS_PP
if((w==0&&n1>kq)||(w==1&&n0>kq+1))asm volatile("bar.arrive %0, 256;\n" :: "r"(5-w): "memory");
#endif
ATP(3);
#if !ARS_W1
if(!isnew)acwait(vready_u+ti*8);
#endif
ATP(4);
awg_pin(o);
awg_fence();
ars_pv72(o,pa[0],adesc(kt+4096,1,32,2));
ars_pv72(o,pa[1],adesc(kt+4096+32,1,32,2));
awg_commit();
ATP(5);
if(tid==0&&kq<16)ATR(12+kq);
if(tid==128&&kq<3)ATR(28+kq);
}
awg_wait<0>();
awg_pin(o);
#pragma unroll
for(int ks=0;ks<2;ks++)asm volatile("" : "+r"(pa[ks][0]), "+r"(pa[ks][1]), "+r"(pa[ks][2]), "+r"(pa[ks][3]):: "memory");
if(tid==0)ATR(4);

const int tq=tid&127;
if(Cf::XO)abar(7,NCT);
if(w>0){
float*x=xb+(w-1)*38*128;
#pragma unroll
for(int i=0;i<36;i++)x[i*128+tq]=o[i];
x[36*128+tq]=m0;x[37*128+tq]=m1;
}
abar(3,NCT);
if(w>0)goto push_done;
{
float M0=m0,M1=m1;
#pragma unroll
for(int k=0;k<NCW-1;k++){M0=fmaxf(M0,xb[(k*38+36)*128+tq]);M1=fmaxf(M1,xb[(k*38+37)*128+tq]);}
{
const float a0=aex2(m0-M0),a1=aex2(m1-M1);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=a0;o[4*j+1]*=a0;o[4*j+2]*=a1;o[4*j+3]*=a1;}
}
#pragma unroll
for(int k=0;k<NCW-1;k++){
const float*x=xb+k*38*128;
const float b0=aex2(x[36*128+tq]-M0),b1=aex2(x[37*128+tq]-M1);
#pragma unroll
for(int j=0;j<9;j++){
o[4*j]+=x[(4*j)*128+tq]*b0;o[4*j+1]+=x[(4*j+1)*128+tq]*b0;
o[4*j+2]+=x[(4*j+2)*128+tq]*b1;o[4*j+3]+=x[(4*j+3)*128+tq]*b1;
}
}
m0=M0;m1=M1;
if(tid==0)ATR(10);

acl_wait();
if(tid==0)ATR(54);
#pragma unroll
for(int hf=0;hf<2;hf++){
const int r=16*wl+g+8*hf,own=r%C,ro=r/C;
const uint32_t rmb=amapa(ombar_u,own);
#if ARS_F16P
const float ll=o[32+2*hf],il=ll>0.f?1.f/ll:0.f;
uint32_t hv[8];
#pragma unroll
for(int j=0;j<8;j++){
const __half2 h2=__floats2half2_rn(o[4*j+2*hf]*il,o[4*j+2*hf+1]*il);
hv[j]=*reinterpret_cast<const uint32_t*>(&h2);
}
const uint32_t ob=amapa(su32(obuf)+((ro*C+rank)*64+t*16)*2,own);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n"
:: "r"(ob), "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3]), "r"(rmb): "memory");
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n"
:: "r"(ob+16), "r"(hv[4]), "r"(hv[5]), "r"(hv[6]), "r"(hv[7]), "r"(rmb): "memory");
#else
const uint32_t ob=amapa(su32(obuf+(ro*C+rank)*64),own);
#pragma unroll
for(int j=0;j<8;j++)ast_async_v2(ob+(8*j+2*t)*4,o[4*j+2*hf],o[4*j+2*hf+1],rmb);
#endif
if(t==0)ast_async_v2(amapa(su32(oml+(ro*C+rank)*2),own),hf?m1:m0,o[32+2*hf],rmb);
}
}
if(tid==0)ATR(11);
push_done:;
}
if(warp>=GW0||tid>=128)acl_wait();
__syncthreads();
if(tid==0)ATR(5);

if(nr>0){
amwait_cl(ombar_u);
if(tid==0)ATR(6);
const float vsc=__ldg(p.v_scale);
if(tid==0)ATR(57);
constexpr int NIT=(NRO*16+NTH-1)/NTH;
#pragma unroll
for(int k=0;k<NIT;k++){
const int it=k*NTH+tid;
const bool act=it<nr*16;
const int ro=act?(it>>4):0,dg=it&15,r=ro*C+rank;
float M=-1e30f;
#pragma unroll
for(int s2=0;s2<C;s2++)M=fmaxf(M,oml[(ro*C+s2)*2]);
float lt=0.f;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s2=0;s2<C;s2++){
const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s2)*2);
#if ARS_F16P
const float wgt=ml.y*aex2(ml.x-M);
lt+=wgt;

const uint32_t*hb=reinterpret_cast<const uint32_t*>(obuf)+(ro*C+s2)*32;
const int tp=2*(dg&1),jj=dg>>1;
const uint32_t w0=hb[tp*8+jj],w1=hb[(tp+1)*8+jj];
const float2 f0=__half22float2(*reinterpret_cast<const __half2*>(&w0)),f1=__half22float2(*reinterpret_cast<const __half2*>(&w1));
acc.x+=f0.x*wgt;acc.y+=f0.y*wgt;acc.z+=f1.x*wgt;acc.w+=f1.y*wgt;
#else
const float wgt=aex2(ml.x-M);
lt+=ml.y*wgt;
const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s2)*64+dg*4);
acc.x+=v.x*wgt;acc.y+=v.y*wgt;acc.z+=v.z*wgt;acc.w+=v.w*wgt;
#endif
}
if(tid==0&&k==0)ATR(58);
const float scl=vsc/lt;
acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;
float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;
ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);
ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);
if(act){
if(tid==0&&k==0)ATR(59);
const float rr=rsqrtf(ss*(1.f/64.f)+ARS_EPS);
const __nv_bfloat162 g01=*reinterpret_cast<const __nv_bfloat162*>(gsm+ro*64+dg*4);
const __nv_bfloat162 g23=*reinterpret_cast<const __nv_bfloat162*>(gsm+ro*64+dg*4+2);
const float s0=1.f/(1.f+__expf(-__low2float(g01))),s1=1.f/(1.f+__expf(-__high2float(g01)));
const float s2=1.f/(1.f+__expf(-__low2float(g23))),s3=1.f/(1.f+__expf(-__high2float(g23)));
const __nv_bfloat162 o01=__floats2bfloat162_rn(acc.x*rr*s0,acc.y*rr*s1);
const __nv_bfloat162 o23=__floats2bfloat162_rn(acc.z*rr*s2,acc.w*rr*s3);
uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);
const int tok=r>>3,qh=r&7;
*reinterpret_cast<uint2*>(p.out+(long long)(b*L+tok)*p.Hq*64+(h*8+qh)*64+dg*4)=ov;
}
if(tid==0&&k==0)ATR(55);
}
if(tid==0)ATR(7);
}
}

template<int C>
static int64_t ars8_launch(const ArsP&p,int B,cudaStream_t stream,bool pdl,bool query){
constexpr int NCW=ARS_NCW;
using Cf=A8Cfg<C,NCW>;
auto kern=ars8_kernel<C,NCW>;
static bool init=false;
if(!init){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);
if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,p.Hkv,B);cfg.blockDim=dim3(NCW*128+(ARS_GW4?192:128));cfg.dynamicSmemBytes=Cf::SMEM;cfg.stream=stream;
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=pdl?2:1;
if(query){
int ncl=-1;
cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);
if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}
return ncl;
}
cudaLaunchKernelEx(&cfg,kern,p);
return 0;
}

int64_t ars_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor k_cache,torch::Tensor v_cache,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor trace,int64_t B,int64_t L,int64_t Hq,
int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,
int64_t C,int64_t pdl,int64_t query){
ArsP p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(k_cache.data_ptr());p.vc=reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();
p.page_table=page_table.data_ptr<int>();p.seq_lens=seq_lens.data_ptr<int>();
p.inv_freq=inv_freq.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.tr=reinterpret_cast<unsigned long long*>(trace.data_ptr());
p.Hq=Hq;p.Hkv=Hkv;p.ps_shift=__builtin_ctz((unsigned)page_size);p.window=window;
p.max_pages=page_table.size(1);p.rs=qkv.size(1);p.rope=rope;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
cudaStream_t st=at::cuda::getCurrentCUDAStream();
TORCH_CHECK(L==8, "ars: q_len 8 only (for now)");
switch(C){
case 2:return ars8_launch<2>(p,B,st,pdl,query);
case 3:return ars8_launch<3>(p,B,st,pdl,query);
case 4:return ars8_launch<4>(p,B,st,pdl,query);
case 8:return ars8_launch<8>(p,B,st,pdl,query);
case 16:return ars8_launch<16>(p,B,st,pdl,query);
}
TORCH_CHECK(false, "ars: unsupported C");
return 0;
}
'''
_ARS_EXT = None
_ARS_LOCK = threading.Lock()
_ARS_TR = {}
_ARS_C = {}
def _ars_ext():
 global _ARS_EXT
 if _ARS_EXT is None:
  with _ARS_LOCK:
   if _ARS_EXT is None:
    major, minor = torch.cuda.get_device_capability()
    flags = os.environ.get("ARS_FLAGS", "")
    tag = hashlib.sha1((ARS_CPP + ARS_CUDA + flags).encode()).hexdigest()[:12]
    _ARS_EXT = load_inline(name=f"ars_{major}{minor}_{tag}", cpp_sources=ARS_CPP, cuda_sources=ARS_CUDA,
 functions=["ars_forward"], extra_cuda_cflags=["-O3"] + flags.split(),
 verbose=False)
 return _ARS_EXT
_ARS_CAP = {16: 7, 8: 15, 4: 30, 3: 39, 2: 66}
def ars_pick_c(B, hkv):
 env = os.environ.get("ARS_C", "")
 if env:
  return int(env)
 for c in (16, 8, 4, 3, 2):
  if B * hkv * c <= 132 and B * hkv <= _ARS_CAP[c]:
   return c
 return 0
def ars_supported(cfg):
 if os.environ.get("ARS_OFF", "") == "1":
  return False
 B, L = cfg["batch"], cfg["q_len"]
 ps = cfg["page_size"]
 return bool(cfg["window"] and 0 < cfg["window"] <= 2048 and L == 8 and B >= int(os.environ.get("ARS_MINB", "2"))
 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and ps > 0
 and (ps & (ps - 1)) == 0 and ars_pick_c(B, cfg["num_kv_heads"]) > 0)
def ars_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None):
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 dev = qkv.device
 if out is None:
  out = torch.empty((B * L, hq * 64), dtype=torch.bfloat16, device=dev)
 C = ars_pick_c(B, hkv)
 tr = _ARS_TR.get(str(dev))
 if tr is None:
  tr = _ARS_TR[str(dev)] = torch.zeros(132 * 64 * 4, dtype=torch.int64, device=dev)
 theta = cfg["rope_theta"]
 _ars_ext().ars_forward(qkv.reshape(B * L, -1), cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens,
 _adsw_inv_freq(theta, dev), out, tr, B, L, hq, hkv, cfg["page_size"], cfg["window"],
 1 if theta else 0, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), C, 0, 0)
 return out
_H3_ADSW = adsw_gated_attention_decode
def adsw_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out=None, nogate=False):
 if not nogate and ars_supported(cfg) and (True):
  return ars_gated_attention_decode(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out)
 return _H3_ADSW(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, cfg, out, nogate=nogate)
_H_DONE = []
def _build_all():
 pass
 if _H_DONE:
  return
 import concurrent.futures
 fns = [_ars_ext, _ext, _adsw_ext, _adq8x_ext, _a1_ext, _a8_ext, _ats_ext, _r8_ext, lambda: _r8_ext(False, True), ad__adbw_ext, ad__adsw_ext, ad__at8_ext]
 major, minor = torch.cuda.get_device_capability()
 saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
 os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")
 try:
  with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as ex:
   for fut in [ex.submit(fn) for fn in fns]:
    fut.result()
 finally:
  if saved is None:
   os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
  else:
   os.environ["TORCH_CUDA_ARCH_LIST"] = saved
 _H_DONE.append(True)
