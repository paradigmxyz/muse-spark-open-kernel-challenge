#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include "r6_common.cuh"
namespace stream_gemm{
constexpr int S=8,BK=64,ROW=2*BK;
constexpr int SMEM_BUDGET=108*1024,SMEM_WHOLE=220*1024,SMEM_MAX=227*1024;
DEV void mbar_wait(u32 b,u32 ph){
ASM("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1,[%0],%1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n"::"r"(b),"r"(ph):"memory");}
DEV void mbar_wait_cl(u32 b){
ASM("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1,[%0],0;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n"
::"r"(b):"memory");}
DEV void tma2d(u32 dst,const void*map,int c0,int c1,u32 bar,u64 pol){
ASM("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"
::"r"(dst),"l"(map),"r"(c0),"r"(c1),"r"(bar),"l"(pol):"memory");}
DEV void tma4d(u32 dst,const void*map,int c0,int c3,u32 bar,u64 pol){
ASM("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,0,0,%3}],[%4],%5;"
::"r"(dst),"l"(map),"r"(c0),"r"(c3),"r"(bar),"l"(pol):"memory");}
DEV void st_async4(u32 a,float v0,float v1,float v2,float v3,u32 bar){
ASM("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(a),"f"(v0),"f"(v1),"f"(v2),"f"(v3),"r"(bar):"memory");}
DEV u32 mapa(u32 a,u32 r){u32 o;ASM("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(o):"r"(a),"r"(r));return o;}
struct Args{void*out;float*part;int pdl,pair,pipe1,T,cs;int N,nst,CH,SB,baroff,rcvoff;};
template<int T,int NM,bool OV,bool SPLIT>
__global__ void __launch_bounds__(160,NM*T>272?1:2)kernel(const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,const Args a){
extern __shared__ __align__(1024)u8 sm[];
constexpr int RC=64*NM,XOFF=RC*ROW,QST=T*64;u32 ring=su32(sm),full=ring+a.baroff,empty=full+8*a.nst,rbar=empty+8*a.nst,rcv=ring+a.rcvoff;
int warp=threadIdx.x>>5,lane=threadIdx.x&31;u32 s;if(a.pdl&128)pdl_launch();ASM("mov.u32 %0,%%cluster_ctarank;":"=r"(s));if(SPLIT)s=blockIdx.x%S;
int row0=blockIdx.x/a.cs*RC,tok0=blockIdx.y*T,q0=row0>>(3+a.pair);if(warp==4){if(lane==0){FOR(i,a.nst){mbar_init(full+8*i,1);mbar_init(empty+8*i,4);}
mbar_init(rbar,1);mbar_init_fence();}__syncwarp();ASM("bar.arrive 2,160;\nbarrier.cluster.arrive.relaxed.aligned;":::"memory");if(lane)return;
u64 pef=pol_first(),pnm=pol_evict_normal();int pre=a.pdl?a.nst:0;FOR(i,pre){mbar_expect_tx(full+8*i,a.SB);tma4d(ring+i*a.SB,&tw,(s*a.CH+i)*BK,q0,full+8*i,pef);}
if(a.pdl)pdl_wait();FOR(i,pre)tma2d(ring+i*a.SB+XOFF,&tx,(s*a.CH+i)*BK,tok0,full+8*i,pnm);for(int i=pre;i<a.CH;++i){int st=i%a.nst,col=(s*a.CH+i)*BK;
u32 dst=ring+st*a.SB,bar=full+8*st;if(i>=a.nst)mbar_wait(empty+8*st,((i/a.nst)&1)^1);mbar_expect_tx(bar,a.SB);tma2d(dst+XOFF,&tx,col,tok0,bar,pnm);
tma4d(dst,&tw,col,q0,bar,pef);}return;}ASM("bar.sync 2,160;\nbarrier.cluster.arrive.relaxed.aligned;":::"memory");int g=lane>>2,t=lane&3;float acc[NM][T/2]={};
auto mma_stage=[&](int st){u64 da=desc_sw<1024,1>(ring+st*a.SB),db=desc_sw<1024,1>(ring+st*a.SB+XOFF);wg_fence();UFOR(kt,BK/16)
UFOR(m,NM)wgmma<T>(acc[m],da+(u32)(m*(64*ROW/16)+kt*2),db+(u32)(kt*2));wg_commit();};if(a.nst>=a.CH){FOR(i,a.CH){mbar_wait(full+8*i,0);mma_stage(i);}
wg_wait<0>();}else{FOR(i,a.CH){int st=i%a.nst;mbar_wait(full+8*st,(i/a.nst)&1);mma_stage(st);if(SPLIT||a.pipe1){wg_wait<1>();
if(i&&lane==0)mbar_arrive(empty+8*((i-1)%a.nst));continue;}wg_wait<0>();if(lane==0)mbar_arrive(empty+8*st);}wg_wait<0>();}if(a.pdl==1||SPLIT)pdl_launch();
if(SPLIT){float4*o=PTR(float4,a.part)+((size_t)(s*gridDim.y+blockIdx.y)*(gridDim.x/S)+blockIdx.x/S)*(RC*T/4)+warp*(T/8)*32+lane;UFOR(m,NM)
UFOR(j,T/8)o[(m*4*(T/8)+j)*32]=make_float4(acc[m][4*j],acc[m][4*j+1],acc[m][4*j+2],acc[m][4*j+3]);return;}if(a.cs==1){UFOR(m,NM)
UNROLL for(int j=0;j<T/8&&tok0+8*j<a.T;++j)UFOR(e,4)((bf16*)a.out)[(size_t)(tok0+8*j+2*t+e%2)*a.N+row0+m*64+warp*16+g+e/2*8]=__float2bfloat16_rn(acc[m][4*j+e]);
return;}UFOR(m,NM)UFOR(r,T/2)ASM("":"+f"(acc[m][r])::"memory");ASM("barrier.cluster.wait.aligned;":::"memory");
if(OV)ASM("fence.proxy.async.shared::cta;\nbarrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;":::"memory");UFOR(m,NM){
int d=m*4+warp;u32 base=mapa(rcv+s*QST+lane*16,d),bar=mapa(rbar,d);
UFOR(i2,T/8)st_async4(base+i2*512,acc[m][4*i2],acc[m][4*i2+1],acc[m][4*i2+2],acc[m][4*i2+3],bar);}if(s*16>=RC)return;
if(threadIdx.x==0)mbar_expect_tx(rbar,S*QST);if(warp>=T/8)return;mbar_wait_cl(rbar);UNROLL for(int j=warp;j<T/8&&tok0+8*j<a.T;j+=4){float v[4]={};UFOR(q,S){
float4 r=*PTR(const float4,sm+(rcv-ring)+q*QST+j*512+lane*16);v[0]+=r.x,v[1]+=r.y,v[2]+=r.z,v[3]+=r.w;}size_t at=(size_t)(tok0+8*j+2*t)*a.N;if(a.pair){
float*o=(float*)a.out+at+(row0+s*16)/2+g;o[0]=v[0]+v[2];o[a.N]=v[1]+v[3];continue;}bf16*o=(bf16*)a.out+at+row0+s*16+g;o[0]=__float2bfloat16_rn(v[0]);
o[a.N]=__float2bfloat16_rn(v[1]);o[8]=__float2bfloat16_rn(v[2]);o[a.N+8]=__float2bfloat16_rn(v[3]);}}
__global__ void __launch_bounds__(256)psum(const float4*part,void*out,int slots,int T,int RC,int nrt,int M,int N,int pair){pdl_launch();
int i=blockIdx.x*256+threadIdx.x;pdl_wait();if(i>=slots)return;float v[4]={};UFOR(q,S){float4 r=part[(size_t)q*slots+i];v[0]+=r.x,v[1]+=r.y,v[2]+=r.z,v[3]+=r.w;
}int lane=i&31,g=lane>>2,f=i%(RC*T/4)>>5,tile=i/(RC*T/4);int tok=tile/nrt*T+f%(T/8)*8+(lane&3)*2,row=tile%nrt*RC+f/(T/8)*16;if(tok>=M)return;if(pair){
float*o=(float*)out+(size_t)tok*N+row/2+g;o[0]=v[0]+v[2];o[N]=v[1]+v[3];return;}bf16*o=(bf16*)out+(size_t)tok*N+row+g;o[0]=__float2bfloat16_rn(v[0]);
o[N]=__float2bfloat16_rn(v[1]);o[8]=__float2bfloat16_rn(v[2]);o[N+8]=__float2bfloat16_rn(v[3]);}
template<int T,int NM,bool OV,bool SPLIT=false>
void launch(const CUtensorMap&tw,const CUtensorMap&tx,const Args&a,dim3 grid,size_t smem){
static const int attr=cudaFuncSetAttribute(kernel<T,NM,OV,SPLIT>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM_MAX);(void)attr;cudaLaunchAttribute attrs[2];
attrs[0].id=cudaLaunchAttributeClusterDimension;attrs[0].val.clusterDim={SPLIT?1u:(unsigned)a.cs,1,1};
attrs[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attrs[1].val.programmaticStreamSerializationAllowed=1;
const cudaLaunchConfig_t cfg={grid,dim3(160,1,1),smem,at::cuda::getCurrentCUDAStream(),attrs,a.pdl?2u:1u};
TORCH_CHECK(cudaLaunchKernelEx(&cfg,kernel<T,NM,OV,SPLIT>,tw,tx,a)==cudaSuccess,"stream_gemm launch");
}
static PFN_cuTensorMapEncodeTiled_v12000 encoder(){
static const auto enc=[]{void*fn=nullptr;cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&fn,12000,cudaEnableDefault,&q);return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);}();
return enc;}CUtensorMap map(void*p,int cols,int rows,int64_t pitch,int box_rows,int h,int dim){CUtensorMap m;
const cuuint64_t dims[4]={(cuuint64_t)cols,dim==2?(cuuint64_t)rows:8,(cuuint64_t)h,(cuuint64_t)(rows/8/h)};
const cuuint64_t strides[3]={(cuuint64_t)pitch,(cuuint64_t)(rows/h*pitch),(cuuint64_t)(8*pitch)};
const cuuint32_t box[4]={BK,dim==2?(cuuint32_t)box_rows:8,(cuuint32_t)h,(cuuint32_t)(box_rows/8/h)},es[4]={1,1,1,1};
TORCH_CHECK(encoder()(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,dim,p,dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS,"stream_gemm map");return m;}}
void stream_gemm_run(Tensor x,Tensor w,Tensor out,int64_t nm,int64_t flags,int64_t tt){
using namespace stream_gemm;const int T=tt,K=x.size(1),N=w.size(0),RC=64*nm;Args a;a.out=out.data_ptr();a.pair=(flags&4)?1:0;a.T=x.size(0);a.N=N>>a.pair;
a.cs=(flags&16)?1:S;a.CH=K/a.cs/BK;a.SB=(RC+T)*ROW;bool split=flags&32;int rcvb=a.cs>1&&!split?S*T*64:0,bars=2048;bool ov=T>64||(T>=40&&(flags&2));
a.pdl=(int)(flags&129);int budget=(flags&8)?SMEM_WHOLE:SMEM_BUDGET;a.nst=std::min(a.CH,(budget-(ov?0:rcvb)-bars)/a.SB);a.pipe1=((flags&64)&&a.nst>=3)?1:0;
a.baroff=ov?(std::max(a.nst*a.SB,rcvb)+1023)&~1023:a.nst*a.SB;a.rcvoff=ov?0:a.baroff+16*a.nst+16;const size_t smem=a.baroff+bars+(ov?0:rcvb);
const CUtensorMap tw=map(w.data_ptr(),K,N,K*2,RC,1+a.pair,4),tx=map(x.data_ptr(),K,a.T,x.stride(0)*2,T,1,2);const dim3 grid(N/RC*a.cs,(a.T+T-1)/T);
const Tensor part=split?torch::empty({(int64_t)grid.x*grid.y*RC*T},x.options().dtype(torch::kFloat32)):Tensor();a.part=split?part.data_ptr<float>():nullptr;
#define SG_CASE(T,NM,OV,SP) case(SP<<12)|(T<<3)|(NM<<1)|OV:launch<T,NM,OV,SP>(tw,tx,a,grid,smem);break;
#define SG_T(T,OV) SG_CASE(T,1,OV,false)SG_CASE(T,2,OV,false)
#define SG_S(T,OV) SG_CASE(T,1,OV,true)SG_CASE(T,2,OV,true)
switch(((int)split<<12)|(T<<3)|((int)nm<<1)|(int)ov){
SG_S(16,0)SG_S(24,0)SG_S(32,0)SG_S(40,0)SG_S(48,0)SG_S(56,0)SG_S(64,0)SG_S(72,1)SG_S(80,1)SG_S(88,1)SG_S(96,1)SG_S(104,1)SG_S(112,1)SG_S(120,1)SG_S(128,1)
SG_CASE(136,2,1,true)SG_CASE(144,2,1,true)SG_T(8,0)SG_T(16,0)SG_T(24,0)SG_T(32,0)SG_T(40,0)SG_T(48,0)SG_T(56,0)SG_T(64,0)
SG_T(40,1)SG_T(48,1)SG_T(56,1)SG_T(64,1)SG_T(72,1)SG_T(80,1)SG_T(88,1)SG_T(96,1)
default:TORCH_CHECK(false,"stream_gemm shape");
}if(split){int slots=part.numel()/S/4;
TORCH_CHECK(launch_pdl(psum,dim3((slots + 255)/256),256,0,at::cuda::getCurrentCUDAStream(),(const float4*)a.part,a.out,slots,T,RC,
N/RC,a.T,a.N,a.pair)==cudaSuccess,"stream_gemm psum launch");}}
DEV float b2f(bf16 x){return __bfloat162float(x);}
DEV bf16 f2b(float x){return __float2bfloat16_rn(x);}
static cudaStream_t cst(){return at::cuda::getCurrentCUDAStream();}
#define LCK(...) TORCH_CHECK(launch_pdl(__VA_ARGS__)==cudaSuccess)
__global__ void __launch_bounds__(1024)grouped_conv(const bf16*x,const bf16*delta,const bf16*base,bf16*out,int stride,int blk,bf16*res,const bf16*w,float eps){
constexpr int H=8192;extern __shared__ float4 hs[];__shared__ float part[4];bool early=!w||gridDim.y<=48;if(early)pdl_launch();
int t=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x,c=8*i;const uint4 b[2]={*PTR(const uint4,base+c),*PTR(const uint4,base+H+c)};pdl_wait();
uint4 v[2]={*PTR(const uint4,x+(size_t)t*H+c),{}},y,r=w?*PTR(const uint4,res+(size_t)t*H+c):uint4{};if(t&(blk-1))v[1]=*PTR(const uint4,x+(size_t)(t-1)*H+c);
const bf16*pb=PTR(const bf16,b),*pv=PTR(const bf16,v),*d=delta+(size_t)t*stride+(c>>4);float d0=b2f(d[0]),d1=b2f(d[H>>4]);bf16*py=PTR(bf16,&y);float h[8];
UFOR(e,8){py[e]=f2b(__fmaf_rn(__fadd_rn(b2f(pb[e]),d0),b2f(pv[e]),__fmul_rn(__fadd_rn(b2f(pb[8+e]),d1),b2f(pv[8+e]))));
h[e]=__fadd_rn(b2f(py[e]),b2f(PTR(bf16,&r)[e]));}if(!w){*PTR(uint4,out+(size_t)t*H+c)=y;return;}hs[2*i]=make_float4(h[0],h[1],h[2],h[3]);
hs[2*i+1]=make_float4(h[4],h[5],h[6],h[7]);UFOR(e,8)py[e]=f2b(h[e]);*PTR(uint4,res+(size_t)t*H+c)=y;r=*PTR(const uint4,w+c);__syncthreads();if(i<128){
float ss=0.f;UFOR(j,16){float4 f=hs[j/2*256+2*i+j%2];ss=__fmaf_rn(f.w,f.w,__fmaf_rn(f.z,f.z,__fmaf_rn(f.y,f.y,__fmaf_rn(f.x,f.x,ss))));}
UNROLL for(int m=1;m<32;m<<=1)ss=__fadd_rn(ss,SHFL_XOR(ss,m));if(!(i&31))part[i/32]=ss;}__syncthreads();
float s=__fadd_rn(__fadd_rn(part[0],part[1]),__fadd_rn(part[2],part[3]));asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(s):"f"(__fmaf_rn(s,1.f/H,eps)));
UFOR(e,8)py[e]=f2b(__fmul_rn(__fmul_rn(h[e],s),__fadd_rn(b2f(PTR(bf16,&r)[e]),0.f)));*PTR(uint4,out+(size_t)t*H+c)=y;if(!early)pdl_launch();}
void grouped_conv_run(Tensor x,Tensor delta,Tensor base,Tensor out,int64_t blk,std::optional<Tensor>res,std::optional<Tensor>w,double eps){
const auto p=[](const std::optional<Tensor>&t){return t?PTR(bf16,t->data_ptr()):nullptr;};LCK(grouped_conv,dim3(w?1:8,x.size(0)),w?1024:128,w?32768:0,cst(),
(const bf16*)p(x),(const bf16*)p(delta),(const bf16*)p(base),p(out),(int)delta.stride(0),(int)blk,p(res),(const bf16*)p(w),(float)eps);}
DEV uint4 ld_sys(const u8*a){uint4 v;ASM("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(a):"memory");return v;}
DEV bool unset(uint4 v){return!v.x||!v.y||!v.z||!v.w;}
DEV float bf(const uint4&v,int e){return b2f(PTR(const bf16,&v)[e]);}
DEV uint4 remap(uint4 v){UFOR(e,4)if(!(&v.x)[e])(&v.x)[e]=0x8000u;return v;}
struct ArA{const bf16*x,*delta,*base,*w;bf16*res,*out;u32*cnt;int ncnt,stride,W;float eps;u64 p[11];};
__global__ void __cluster_dims__(8,1,1)__launch_bounds__(512)ar_conv_norm(const __grid_constant__ ArA a){
constexpr int H=8192;__shared__ float4 hs[H/4];__shared__ float part[4];int t=blockIdx.x,M=gridDim.x,i=threadIdx.x&127,r=a.p[0],W=a.W,CH=W?H/W:H,
c0=threadIdx.x/128*2048+8*i;pdl_launch();uint4 b0[2],b1[2],wv[2],x[2],xp[2],rr[2];float d0[2],d1[2],h[16];UFOR(k,2){int c=c0+1024*k;
b0[k]=*PTR(const uint4,a.base+c);b1[k]=*PTR(const uint4,a.base+H+c);wv[k]=*PTR(const uint4,a.w+c);}pdl_wait();u32 ph=W?a.cnt[t]&1:0;const u64 half=ph*a.p[1]*W;
const auto slot=[&](int o,int s,int c){return(u8*)a.p[3+o]+half+2*(((u64)(o*W+s)*M+t)*CH+c%CH);};
u8*const lt=W?(u8*)a.p[3+r]+half+2*((u64)W*M+t)*H:(u8*)a.p[2]+2*t*H;UFOR(k,2){int c=c0+1024*k,o=c/CH;x[k]=*PTR(const uint4,a.x+t*H+c);
rr[k]=*PTR(const uint4,a.res+t*H+c);d0[k]=b2f(a.delta[t*a.stride+c/16]);d1[k]=b2f(a.delta[t*a.stride+c/16+H/16]);uint4 v=remap(x[k]);if(W&&o!=r)
ASM("st.relaxed.sys.global.v4.b32 [%4],{%0,%1,%2,%3};"::"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"l"(slot(o,r,c)):"memory");}UFOR(k,2){int c=c0+1024*k;
if(!W||c/CH!=r)continue;uint4 v[8];float s[8];UFOR(q,8)if(q<W)v[q]=q==r?x[k]:ld_sys(slot(r,q,c));UFOR(q,8)if(q<W&&q!=r){
while(unset(v[q]))v[q]=ld_sys(slot(r,q,c));*PTR(uint4,slot(r,q,c))=uint4{};}UFOR(q,8)if(q<W)UFOR(e,8){float u=e&1?bf_hi((&v[q].x)[e/2]):bf_lo((&v[q].x)[e/2]);
s[e]=q?__fadd_rn(s[e],u):u;}uint4 o;UFOR(e,4)(&o.x)[e]=pack_bf2(s[2*e],s[2*e+1]);o=remap(o);
ASM("multimem.st.relaxed.sys.global.v4.f32 [%4],{%0,%1,%2,%3};"::"f"(__uint_as_float(o.x)),"f"(__uint_as_float(o.y)),
"f"(__uint_as_float(o.z)),"f"(__uint_as_float(o.w)),"l"(a.p[2]+(lt-(u8*)a.p[3+r])+2*c):"memory");}UFOR(k,2){int c=c0+1024*k;x[k]=ld_sys(lt+2*c);
xp[k]=t&7?ld_sys(lt-2*H+2*c):uint4{};}UFOR(k,2){int c=c0+1024*k;while(unset(x[k]))x[k]=ld_sys(lt+2*c);while(t&7&&unset(xp[k]))xp[k]=ld_sys(lt-2*H+2*c);uint4 o;
UFOR(e,8){float y=b2f(f2b(__fmaf_rn(__fadd_rn(bf(b0[k],e),d0[k]),bf(x[k],e),__fmul_rn(__fadd_rn(bf(b1[k],e),d1[k]),bf(xp[k],e)))));
h[8*k+e]=__fadd_rn(y,bf(rr[k],e));PTR(bf16,&o)[e]=f2b(h[8*k+e]);}*PTR(uint4,a.res+t*H+c)=o;hs[c/4]=make_float4(h[8*k],h[8*k+1],h[8*k+2],h[8*k+3]);
hs[c/4+1]=make_float4(h[8*k+4],h[8*k+5],h[8*k+6],h[8*k+7]);}__syncthreads();float ss=0.f;if(threadIdx.x<128){UFOR(j,16){float4 f=hs[j/2*256+2*i+j%2];
ss=__fmaf_rn(f.w,f.w,__fmaf_rn(f.z,f.z,__fmaf_rn(f.y,f.y,__fmaf_rn(f.x,f.x,ss))));}UNROLL for(int m=1;m<32;m<<=1)ss=__fadd_rn(ss,SHFL_XOR(ss,m));
if(!(i&31))part[i/32]=ss;}__syncthreads();ss=(i&31)<4?part[i&31]:0.f;UNROLL for(int m=1;m<32;m<<=1)ss=__fadd_rn(ss,SHFL_XOR(ss,m));
asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(ss):"f"(__fmaf_rn(ss,1.f/H,a.eps)));UFOR(k,2){uint4 o;
UFOR(e,8)PTR(bf16,&o)[e]=f2b(__fmul_rn(__fmul_rn(h[8*k+e],ss),__fadd_rn(bf(wv[k],e),0.f)));*PTR(uint4,a.out+t*H+c0+1024*k)=o;}
ASM("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;":::"memory");UFOR(k,2)*PTR(uint4,lt+2*(c0+1024*k))=uint4{};
if(W&&!threadIdx.x)a.cnt[t]=ph^1;if(W&&t==M-1)for(int b=M+threadIdx.x;b<a.ncnt;b+=512)a.cnt[b]=ph^1;}
void ar_conv_norm_run(Tensor x,Tensor delta,Tensor base,Tensor res,Tensor w,Tensor out,double eps,Tensor cnt,std::vector<int64_t>p){int M=x.size(0);
ArA a={PTR(bf16,x.data_ptr()),PTR(bf16,delta.data_ptr()),PTR(bf16,base.data_ptr()),PTR(bf16,w.data_ptr()),
PTR(bf16,res.data_ptr()),PTR(bf16,out.data_ptr()),PTR(u32,cnt.data_ptr()),(int)cnt.numel(),(int)delta.stride(0),(int)p.size()-3,(float)eps};
FOR(k,(int)p.size())a.p[k]=p[k];
TORCH_CHECK(M%8==0&&a.W<=8&&(!a.W||M<=a.ncnt&&(a.W+1)*M*16384<=a.p[1]*a.W),"ar_conv_norm shape");
LCK(ar_conv_norm,dim3(M),512,0,cst(),a);}bool lt_mm(Tensor x,Tensor w,Tensor out,std::vector<int64_t>c,double al){const int n=c.size(),md=n>=4?c[3]:0;
const auto b=CUDA_R_16BF,o=out.scalar_type()==at::kFloat?CUDA_R_32F:b;if(n<3||n>5||md==-1||md<-1&&o!=CUDA_R_32F)return false;
const uint64_t M=x.size(0),K=x.size(1),N=out.size(1);const auto h=at::cuda::getCurrentCUDABlasLtHandle();const bool nn=w.stride(1)!=1;
const cublasOperation_t t=nn?CUBLAS_OP_N:CUBLAS_OP_T;Tensor tp;void*wp=md?at::cuda::getCUDABlasLtWorkspace():nullptr;
size_t ws=md?at::cuda::getCUDABlasLtWorkspaceSize():0;if(md>1&&ws<8<<20){tp=torch::empty({8<<20},x.options().dtype(torch::kByte));wp=tp.data_ptr();ws=8<<20;}
const cublasLtMatmulAlgoConfigAttributes_t keys[]={CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,
CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING};
const uint32_t sk=md>1?md:(md<-1?-md:1),rd=md>1?CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE:(md<-1?CUBLASLT_REDUCTION_SCHEME_INPLACE:0);
const uint32_t v[]={(uint32_t)c[0],35,(uint32_t)c[1],sk,rd,n==5?(uint32_t)c[4]:0u};uint16_t cl=c[2];cublasLtMatmulDescOpaque_t d;
cublasLtMatrixLayoutOpaque_t lw,lx,lo;cublasLtMatmulAlgo_t a;cublasLtMatmulHeuristicResult_t r;bool e=cublasLtMatmulDescInit(&d,CUBLAS_COMPUTE_32F,CUDA_R_32F)
||cublasLtMatmulDescSetAttribute(&d,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof t)
||cublasLtMatrixLayoutInit(&lw,b,nn?N:K,nn?K:N,w.stride(nn))||cublasLtMatrixLayoutInit(&lx,b,K,M,x.stride(0))||cublasLtMatrixLayoutInit(&lo,o,N,M,out.stride(0))
||cublasLtMatmulAlgoInit(h,CUBLAS_COMPUTE_32F,CUDA_R_32F,b,b,o,o,66,&a);FOR(i,6)e=e||cublasLtMatmulAlgoConfigSetAttribute(&a,keys[i],&v[i],sizeof*v);
float one=al,zero=0;return!(e||cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,&cl,sizeof cl)
||cublasLtMatmulAlgoCheck(h,&d,&lw,&lx,&lo,&lo,&a,&r)||r.state||r.workspaceSize>(md?ws:32<<20)
||cublasLtMatmul(h,&d,&one,w.data_ptr(),&lw,x.data_ptr(),&lx,&zero,out.data_ptr(),&lo,out.data_ptr(),&lo,&a,wp,ws,cst()));}
DEV u32 okey(u32 b){return b^(b&0x8000?0xFFFF:0x8000);}
DEV u32 enc(u32 u){return(u&0x7FFF)|((u<<1)&0x7FFF0000)|0x80008000;}
DEV int tix(u32 c){c=(c&0x7FFF)^0x7FFF;return c>>5|(c&31)<<10;}
__global__ void __launch_bounds__(512,2)topk16(const uint4*x,int nv,u32*out,int start){__shared__ u32 w[16],c[1024],s[16];__shared__ int n;
int t=threadIdx.x,l=t&31;uint4 r[7];const auto key=[&](int j,int e){return okey((e<2?r[j].x:e<4?r[j].y:e<6?r[j].z:r[j].w)>>e%2*16&0xFFFF);};
const auto cp=[&](int j,int e){int i=8*(t+512*j)+e;return key(j,e)<<15|(0x7FFF^((i&1023)<<5|i>>10));};pdl_launch();if(!t)n=0;pdl_wait();x+=blockIdx.x*nv;
u32 m=0,a,p=~0u;FOR(j,7)if(t+512*j<nv){r[j]=x[t+512*j];FOR(e,8)m=max(m,key(j,e));}a=__reduce_max_sync(~0u,m);
m=__reduce_max_sync(~0u,l==__ffs(__ballot_sync(~0u,m==a))-1?0:m);if(!l)w[t/32]=m;__syncthreads();FOR(i,16)m=min(m,w[i]);
FOR(j,7)if(t+512*j<nv)FOR(e,8)if(key(j,e)>=m&&(a=atomicAdd(&n,1))<1024)c[a]=cp(j,e);__syncthreads();int k=n;
if(k<=1024)for(int j=t;j<k;j+=512){int q=0;FOR(i,k)q+=c[i]>c[j];if(q<16)s[q]=c[j];}else FOR(q,16){u32 b=0;
FOR(j,7)if(t+512*j<nv)FOR(e,8)if((a=cp(j,e))<p&&a>b)b=a;b=__reduce_max_sync(~0u,b);if(!l)w[t/32]=b;__syncthreads();FOR(i,16)b=max(b,w[i]);if(!t)s[q]=b;p=b;
__syncthreads();}__syncthreads();if(t<16){u32 v=s[t],y=v>>15;int q=t;if(gridDim.x*32>nv){q=0;FOR(j,16)q+=s[j]>>15>y||s[j]>>15==y&&tix(s[j])<tix(v);}
out+=blockIdx.x*32+q;out[0]=enc(y^(y&0x8000?0x8000:0xFFFF));out[16]=enc(tix(v)+start);}}Tensor topk16_run(Tensor x,int64_t start){
auto out=torch::empty({x.size(0),64},x.options());
LCK(topk16,dim3(x.size(0)),512,0,cst(),(const uint4*)x.data_ptr(),(int)x.size(1)/8,PTR(u32,out.data_ptr()),(int)start);return out;}
__global__ void __launch_bounds__(128)merge_topk(const int*w,int64_t*ids,float*vals,int M,float mul,float cap){__shared__ unsigned u[128],kth;
__shared__ float key[32];__shared__ int sel[32];int t=threadIdx.x;
const auto word=[&](int i,int c){int v=w[(blockIdx.x*M+i/16*16)*2+c+i%16];return(v&0x7FFF)|((v>>1)&0x3FFF8000);};pdl_launch();if(t<32)sel[t]=-1;pdl_wait();
float f=t<M?__int_as_float(word(t,0)<<16):0.f;unsigned b=__float_as_uint(f),c=f==f?b^(b>>31?~0u:1u<<31):~0u;u[t]=c;__syncthreads();int gt=0,ge=0,n=0,p=0;
FOR(j,M)gt+=u[j]>c,ge+=u[j]>=c;if(t<M&&gt<16&&ge>=16)kth=c;__syncthreads();FOR(j,M)n+=u[j]>kth,p+=j<t&&(c>kth?u[j]>kth:u[j]==kth);
if(t<M&&c>=kth&&(p+=c>kth?0:n)<16)key[p]=f,sel[p]=t;for(int size=2;size<=32;size*=2)for(int st=size/2;st;st/=2){__syncthreads();
int i=2*t-(t&(st-1)),j=i+st,s=sel[i];float k=key[i];if(t<16&&(((k!=k&&key[j]==key[j]||k>key[j])&&s>=0)||sel[j]<0)==(size<32&&(t&(size/2))!=0))
key[i]=key[j],sel[i]=sel[j],key[j]=k,sel[j]=s;}__syncthreads();
if(t<16){float v=key[t];if(mul!=1.f)v*=mul;if(cap>0.f)v=tanhf(v/cap)*cap;vals[blockIdx.x*16+t]=v,ids[blockIdx.x*16+t]=word(sel[t],16);}}
std::vector<Tensor>merge_topk_run(Tensor w,float mul,float cap){
const auto ids=torch::empty({w.size(0),16},w.options().dtype(torch::kInt64)),vals=torch::empty_like(ids,torch::kFloat);
LCK(merge_topk,dim3(w.size(0)),128,0,cst(),(const int*)w.data_ptr(),ids.data_ptr<int64_t>(),vals.data_ptr<float>(),(int)w.size(1)/4,mul,cap);return{ids,vals};}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
m.def("run",&stream_gemm_run);m.def("grouped_conv",&grouped_conv_run);m.def("ar_conv_norm",&ar_conv_norm_run);
m.def("lt_mm",&lt_mm,py::arg("x"),py::arg("w"),py::arg("out"),py::arg("c"),py::arg("al")=1.0);m.def("topk16",&topk16_run);m.def("merge_topk",&merge_topk_run);}
