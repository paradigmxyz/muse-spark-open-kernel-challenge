import logging
import torch
logger = logging.getLogger(__name__)
VERIFY_MAX_BATCH = 128
NEW_TOKENS = 8
INDEX_LIMIT = 1 << 31
WORKSPACE_ROWS = 1 << 15
LOG2E = 1.4426950408889634
_STATES = {}
_NUM_SMS = {}
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
namespace{__device__ __noinline__ void spin_fail(){__trap();}
#define SPIN_T0 unsigned _spin_n=0
#define SPIN_CHECK do{if(++_spin_n>(1u<<24))spin_fail();}while(0)
constexpr int L=8;constexpr int NT=256;constexpr int TILE=64;constexpr int STAGES=3;constexpr int ROWB=128;constexpr int STAGE_BYTES=TILE*ROWB;constexpr int IDX_SLOTS=2*STAGES;struct Params{const __nv_bfloat16*qkv;const int*seq_lens;const int64_t*positions;const int64_t*cache_loc;uint8_t*k_cache;uint8_t*v_cache;const int*page_table;const float*k_scale;const float*v_scale;const
float*cos_sin;__nv_bfloat16*out;float*ws_acc;float*ws_l;int*ws_cnt;int B,Hq,Hkv,P,max_pages,window,rope,n_splits,flat,nc;long long*dbg;int cs,ncl;int ld_qkv,row_bytes;float scale_log2;int coop;int lp;int lrb;int off32;unsigned ns_magic;int rope_rows;};__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}__device__
__forceinline__ void cp_async16(uint32_t dst,const void*src,int src_bytes){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(src_bytes));}__device__ __forceinline__ void cp_async16_pred(uint32_t dst,const void*src,int src_bytes,bool pred){asm volatile(
"{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"::"r"(dst),"l"(src),"r"(src_bytes),"r"((int)pred));}__device__ __forceinline__ void cp_async4(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"::"r"(dst),"l"(src));}__device__ __forceinline__ void cp_commit(){asm volatile(
"cp.async.commit_group;\n"::);}template<int N>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}__device__ __forceinline__ void wgsync(int wg){asm volatile("bar.sync %0, 128;\n"::"r"(3+wg):"memory");}__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}__device__
__forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(sel));return d;}__device__ __forceinline__ float pr8(float x){return x;}__device__ __forceinline__ float bf16_round(float x){return __bfloat162float(__float2bfloat16(x));}__device__ __forceinline__ float SW_ROPE(float a,float b,float c,float d){
return __fadd_rn(__fmul_rn(a,b),__fmul_rn(c,d));}__device__ __forceinline__ uint8_t to_e4m3(float x){return(uint8_t)__nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E4M3);}__device__ __forceinline__ void red_f32(float*a,float x){asm volatile("red.global.add.f32 [%0], %1;"::"l"(a),"f"(x):"memory");}__device__ __forceinline__ void red_v4(float*a,float x,float y,float z,float w){asm
volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(a),"f"(x),"f"(y),"f"(z),"f"(w):"memory");}__device__ __forceinline__ void ldsm_x4_t(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));}__device__ __forceinline__ void
stsm_x4(uint32_t addr,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::"r"(addr),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}__device__ __forceinline__ void fence_proxy_async(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}__device__ __forceinline__ void wgmma_fence(){asm volatile(
"wgmma.fence.sync.aligned;\n":::"memory");}__device__ __forceinline__ void wgmma_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>__device__ __forceinline__ void wgmma_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}__device__ __forceinline__ void reg_fence(float&r){asm volatile("":"+f"(r)::"memory");}__device__
__forceinline__ void wgmma_m64n64k32_e4m3_ss(float*d,uint64_t da,uint64_t db,int scale_d){asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n""wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, ""%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"%32, %33, p, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"
(d[30]),"+f"(d[31]):"l"(da),"l"(db),"r"(scale_d));}__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr){return(uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(512>>4)<<32)|((uint64_t)2<<62);}__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float*d,float*e,const uint32_t*a,uint64_t desc){asm volatile("{\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, ""%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, ""{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[
9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(e[0]),"+f"(e[1]),"+f"(e[2]),"+f"(e[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}__device__
__forceinline__ int fdiv_i(int x,int d){const float rd=__fdividef(1.f,__int2float_rn(d));int q=__float2int_rz(__int2float_rn(x)*rd);const int r=x-q*d;q+=(r>=d)-(r<0);return q;}__device__ __forceinline__ float sigm(float x){return __fdividef(1.f,1.f+__expf(-x));}__device__ __forceinline__ void pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}__device__ __forceinline__
void pdl_launch_dependents(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}typedef int ix_t;__device__ __forceinline__ const uint8_t*cache_row(const uint8_t*base,const Params&p,int64_t row,int col_bytes){if(p.off32)return base+(((uint32_t)row<<p.lrb)+(uint32_t)col_bytes);return base+row*p.row_bytes+col_bytes;}template<int N,int NTH,class F>__device__
__forceinline__ void tfor(int tid,F&&f){
#pragma unroll
for(int e0=0;e0<N;e0+=NTH){const int e=e0+tid;if((N%NTH)==0||e<N)f(e);}}__device__ __forceinline__ uint32_t e4m3x4f(float x0,float x1,float x2,float x3){uint16_t lo,hi;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;":"=h"(lo):"f"(x0),"f"(x1));asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;":"=h"(hi):"f"(x2),"f"(x3));return(uint32_t)lo|((uint32_t)hi<<16);}__device__ __forceinline__
float quad_max(float v){v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));return v;}__device__ __forceinline__ float quad_sum(float v){v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);return v;}__device__ __forceinline__ float oct_sum(float v){v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);v+=
__shfl_xor_sync(0xffffffffu,v,4);return v;}
#define WS_L(row)(p.ws_l+(row))
struct Smem{uint8_t k[STAGES*STAGE_BYTES];uint8_t v[STAGES*STAGE_BYTES];uint64_t mbar[8];uint64_t pbar[4];int pgc;int dbgn;int vidx;alignas(128)int pidx[4][80];uint64_t full[8];uint64_t empty[8];uint64_t vtf[2];uint64_t vte[2];uint64_t qdone;int claim[2];int nxt[4][2];int idx[2*STAGES*TILE];alignas(1024)uint8_t kvq[18432];alignas(1024)uint8_t q8s[8192];__device__
__forceinline__ __nv_bfloat16*qst(){return reinterpret_cast<__nv_bfloat16*>(kvq);}__nv_bfloat16 kvst[L*4*64];__nv_bfloat16 gst[L*4*64];uint8_t kn[L*ROWB];uint8_t vn[L*ROWB];float cs[L*32];float sn[L*32];float ifreq[32];float scl[4];long long cloc[L];int flag;int sense;int cum[1];int seg[1][3];int nseg;int fcs,fce;int pseg[1][3];int pnseg,pchunk;int dq[1][4];uint64_t dqf[1];
uint64_t dqe[1];};__device__ __forceinline__ void sum_copies(const Params&p,const int bp,const int j,const int hh,const int part,const bool act,float(&y)[8],float&lsum){if(p.nc==1){if(act){float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;const float4 xa=__ldcg(reinterpret_cast<const float4*>(acc));const float4 xb=__ldcg(reinterpret_cast<const float4*>(acc)+1);const float lc=
__ldcg(WS_L((bp*L+j)*16+hh));y[0]+=xa.x;y[1]+=xa.y;y[2]+=xa.z;y[3]+=xa.w;y[4]+=xb.x;y[5]+=xb.y;y[6]+=xb.z;y[7]+=xb.w;lsum+=lc;*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);if(part==0)*WS_L((bp*L+j)*16+hh)=0.f;}return;}if(p.nc==8){if(act){float4 xa[8],xb[8];float lc[8];
#pragma unroll
for(int c=0;c<8;++c){const float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*64+part*8;xa[c]=__ldcg(reinterpret_cast<const float4*>(acc));xb[c]=__ldcg(reinterpret_cast<const float4*>(acc)+1);lc[c]=__ldcg(WS_L(((bp*8+c)*L+j)*16+hh));}
#pragma unroll
for(int c=0;c<8;++c){y[0]+=xa[c].x;y[1]+=xa[c].y;y[2]+=xa[c].z;y[3]+=xa[c].w;y[4]+=xb[c].x;y[5]+=xb[c].y;y[6]+=xb[c].z;y[7]+=xb[c].w;lsum+=lc[c];float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*64+part*8;*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);if(part==0)*WS_L(((bp*8+c)*L+j)*16+hh)=0.f;}}return
;}
#pragma unroll 1
for(int c0=0;c0<p.nc;c0+=4){float4 xa[4],xb[4];float lc[4];
#pragma unroll
for(int u=0;u<4;++u){const int c=c0+u;xa[u]=make_float4(0.f,0.f,0.f,0.f);xb[u]=make_float4(0.f,0.f,0.f,0.f);lc[u]=0.f;if(act&&c<p.nc){const float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*64+part*8;xa[u]=__ldcg(reinterpret_cast<const float4*>(acc));xb[u]=__ldcg(reinterpret_cast<const float4*>(acc)+1);lc[u]=__ldcg(WS_L(((bp*p.nc+c)*L+j)*16+hh));}}
#pragma unroll
for(int u=0;u<4;++u){const int c=c0+u;if(act&&c<p.nc){y[0]+=xa[u].x;y[1]+=xa[u].y;y[2]+=xa[u].z;y[3]+=xa[u].w;y[4]+=xb[u].x;y[5]+=xb[u].y;y[6]+=xb[u].z;y[7]+=xb[u].w;lsum+=lc[u];float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*64+part*8;*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);if(part==0)*
WS_L(((bp*p.nc+c)*L+j)*16+hh)=0.f;}}}}__device__ __forceinline__ void fin_nc1(const Params&p,const int b,const int pair,const int bp,const float vscale,const int dry){const int tid=threadIdx.x;constexpr int PASSES=L*16/(NT/8);constexpr int GP=PASSES>=2?2:1;const int part=tid&7;
#pragma unroll 1
for(int p0=0;p0<PASSES;p0+=GP){float4 xa[GP],xb[GP];float lc[GP];uint4 graw[GP];
#pragma unroll
for(int u=0;u<GP;++u){const int rr=(p0+u)*(NT/8)+(tid>>3);const int j=rr>>4,hh=rr&15;const float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;xa[u]=__ldcg(reinterpret_cast<const float4*>(acc));xb[u]=__ldcg(reinterpret_cast<const float4*>(acc)+1);lc[u]=__ldcg(WS_L((bp*L+j)*16+hh));graw[u]=*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh
)*64+part*8);}
#pragma unroll
for(int u=0;u<GP;++u){const int rr=(p0+u)*(NT/8)+(tid>>3);const int j=rr>>4,hh=rr&15;float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;if(!dry){*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);if(part==0)*WS_L((bp*L+j)*16+hh)=0.f;}const float inv=lc[u]>0.f?__fdividef(vscale,lc[u]):0.f;float y[8]={pr8
(xa[u].x*inv),pr8(xa[u].y*inv),pr8(xa[u].z*inv),pr8(xa[u].w*inv),pr8(xb[u].x*inv),pr8(xb[u].y*inv),pr8(xb[u].z*inv),pr8(xb[u].w*inv)};float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss+=y[e]*y[e];ss=oct_sum(ss);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw[u]);uint4 ov;uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){const float2 gt=__bfloat1622float2(g2[e]);const float s0=sigm(gt.x),s1=sigm(gt.y);__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);ow[e]=*reinterpret_cast<uint32_t*>(&r2);}if(!dry)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;}}}template<int MODE>__device__ __forceinline__ bool segment(const Params&p,
Smem&S,const int b_,const int pair_,const bool first,const int start_,const int end_,const int seq_,const int n_keys_,const int copy_,const int chunk_,const int tb_=0,const int seq_real_=0,const bool skip_init_=false){
#define UNI(x)__shfl_sync(0xffffffffu,(x),0)
const int b=UNI(b_),pair=UNI(pair_),start=UNI(start_),end=UNI(end_),seq=UNI(seq_);const int n_keys=UNI(n_keys_),copy=UNI(copy_),chunk=UNI(chunk_),tb=UNI(tb_);
#undef UNI
constexpr bool ONE=(MODE&4)!=0;constexpr bool M_COOP=(MODE&3)==3;const int tid=threadIdx.x,lane=tid&31,warp=__shfl_sync(0xffffffffu,tid>>5,0);const int g=lane>>2,tig=lane&3;const int split=first?0:1;const int pairs=p.Hkv>>1;const int bp=b*pairs+pair;const int ntiles=ONE?1:(end-start+TILE-1)/TILE;const int prow=tid>>1,phalf=tid&1;const int*pt_row=p.page_table+(ix_t)b*p.max_pages
;const int part=tid&7;const int cchunk=tid&7,crow0=tid>>3;constexpr int RPP=NT/8;auto issue_kv=[&](int x,bool with_new){const int st=x%STAGES;const int*idxs=&S.idx[(x%IDX_SLOTS)*TILE];bool generic=false;if(with_new&&p.off32&&p.lp==0&&start+x*TILE+TILE<=min(end,seq)){const uint32_t kst=smem_u32(S.k+st*STAGE_BYTES),vst=smem_u32(S.v+st*STAGE_BYTES);const uint32_t col=(uint32_t)(
pair*128+cchunk*16);
#pragma unroll
for(int k=0;k<TILE/RPP;++k){const int r=crow0+RPP*k;const uint32_t so=r*ROWB+((cchunk^(r&7))<<4);const uint32_t off=((uint32_t)idxs[r]<<p.lrb)+col;cp_async16(kst+so,p.k_cache+off,16);cp_async16(vst+so,p.v_cache+off,16);}return;}
#pragma unroll
for(int k=0;k<TILE/RPP;++k){const int r=crow0+RPP*k;const int pos=start+x*TILE+r;const int sw=((cchunk^(r&7))<<4);uint8_t*dk=S.k+st*STAGE_BYTES+r*ROWB+sw;uint8_t*dv=S.v+st*STAGE_BYTES+r*ROWB+sw;if(pos<end&&pos<seq){if(p.off32){const uint32_t off=((((uint32_t)idxs[r]<<p.lp)+(uint32_t)(pos&(p.P-1)))<<p.lrb)+(uint32_t)(pair*128+cchunk*16);cp_async16(smem_u32(dk),p.k_cache+off,16);
cp_async16(smem_u32(dv),p.v_cache+off,16);}else{const int64_t row=((int64_t)idxs[r]<<p.lp)+(pos&(p.P-1));const int64_t off=row*p.row_bytes+pair*128+cchunk*16;cp_async16(smem_u32(dk),p.k_cache+off,16);cp_async16(smem_u32(dv),p.v_cache+off,16);}}else if(pos<end){if(with_new){*reinterpret_cast<uint4*>(dk)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+cchunk*16);*
reinterpret_cast<uint4*>(dv)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+cchunk*16);generic=true;}}else{*reinterpret_cast<uint4*>(dk)=make_uint4(0,0,0,0);*reinterpret_cast<uint4*>(dv)=make_uint4(0,0,0,0);}}if(L==8&&generic)fence_proxy_async();};auto issue_idx=[&](int y){if(phalf==0&&prow<TILE&&y<ntiles){const int pos=start+y*TILE+prow;if(pos<end&&pos<seq)cp_async4(
smem_u32(&S.idx[(y%IDX_SLOTS)*TILE+prow]),pt_row+(pos>>p.lp));}};int tidL=tid,partL=part;constexpr int QPASS=L*16/RPP;const bool has_new=end>seq;constexpr int KPASS=(L*4+RPP-1)/RPP;{
#pragma unroll
for(int y=0;y<STAGES-1;++y)issue_idx(y);cp_commit();if(MODE&8){asm volatile("mov.u32 %0, %%tid.x;":"=r"(tidL));partL=tidL&7;}pdl_wait();tfor<L*16*8,NT>(tidL,[&](int e){const int rr=e>>3,ch=e&7;const int j=rr>>4,hh=rr&15;cp_async16(smem_u32(&S.qst()[rr*64+ch*8]),p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(16*pair+hh)*64+ch*8,16);});if(has_new){tfor<L*4*8,NT>(tidL,[&](int e){const int rr=e>>3,
ch=e&7;const int kind=rr/(2*L),jj=(rr%(2*L))>>1,hh=rr&1;const int col=(kind==0?p.Hq:p.Hq+p.Hkv)*64+(2*pair+hh)*64+ch*8;cp_async16(smem_u32(&S.kvst[rr*64+ch*8]),p.qkv+(ix_t)(b*L+jj)*p.ld_qkv+col,16);});}if(tidL==8)cp_async4(smem_u32(&S.scl[0]),p.k_scale);else if(tidL==9)cp_async4(smem_u32(&S.scl[1]),p.v_scale);else if(M_COOP&&tidL==10)cp_async4(smem_u32(&S.sense),p.ws_cnt+24576+
bp);else if(tidL>=16&&tidL<16+L){const int jj=tidL-16;asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"::"r"(smem_u32(&S.cloc[jj])),"l"(p.cache_loc+b*L+jj));}cp_commit();if(split==0){tfor<L*16,NT>(tidL,[&](int e){const __nv_bfloat16*gp=p.qkv+(ix_t)(b*L+(e>>4))*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+(e&15))*64;asm volatile("prefetch.global.L2 [%0];"::"l"(gp));});}cp_wait<1>
();__syncthreads();if constexpr((MODE&8)!=0){if(seq_real_!=seq){cp_wait<0>();__syncthreads();return false;}}constexpr int PRE=STAGES-1;bool one=false;if(ONE&&p.off32&&p.lp==0){one=true;const uint32_t kst=smem_u32(S.k),vst=smem_u32(S.v);const uint32_t col=(uint32_t)(pair*128+cchunk*16);const int cend=min(end,seq);
#pragma unroll
for(int k=0;k<TILE/RPP;++k){const int r=crow0+RPP*k;const uint32_t so=r*ROWB+((cchunk^(r&7))<<4);const int pr=start+r;const bool cached=pr<cend;const bool doit=cached||pr>=end;const uint32_t off=((uint32_t)S.idx[r]<<p.lrb)+col;cp_async16_pred(kst+so,p.k_cache+off,cached?16:0,doit);cp_async16_pred(vst+so,p.v_cache+off,cached?16:0,doit);}
#pragma unroll
for(int k=0;k<STAGES-1;++k)cp_commit();}if(!one){
#pragma unroll
for(int k=0;k<STAGES-1;++k){if(k<PRE&&k<ntiles)issue_kv(k,false);issue_idx(k+STAGES-1);if(k<PRE-1||k==STAGES-2)cp_commit();}}}cp_wait<STAGES-1>();__syncthreads();if(p.rope){tfor<L*32,NT>(tidL,[&](int e){const int j=e>>5,i=e&31;const long long rp=__ldg(p.positions+(size_t)b*L+j);const float*cs_row=p.cos_sin+(size_t)min(max(rp,0ll),(long long)p.rope_rows-1)*64;S.cs[e]=cs_row[i];S
.sn[e]=cs_row[32+i];});}__syncthreads();const float kscale=S.scl[0],vscale=S.scl[1];const float sl2=p.scale_log2*kscale;{constexpr int RP4=NT/4;constexpr int QP4=L*16/RP4;const int q4=tidL&3;
#pragma unroll
for(int ps=0;ps<QP4;++ps){const int rr=ps*RP4+(tidL>>2);const int j=rr>>4,hh=rr&15;const uint4 qa=*reinterpret_cast<const uint4*>(&S.qst()[rr*64+q4*16]);const uint4 qb=*reinterpret_cast<const uint4*>(&S.qst()[rr*64+q4*16+8]);const __nv_bfloat162*ha=reinterpret_cast<const __nv_bfloat162*>(&qa);const __nv_bfloat162*hb=reinterpret_cast<const __nv_bfloat162*>(&qb);float x[16];
#pragma unroll
for(int e=0;e<4;++e){const float2 fa=__bfloat1622float2(ha[e]);const float2 fb=__bfloat1622float2(hb[e]);x[2*e]=fa.x;x[2*e+1]=fa.y;x[8+2*e]=fb.x;x[8+2*e+1]=fb.y;}float ss=0.f;
#pragma unroll
for(int e=0;e<16;++e)ss+=x[e]*x[e];ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<16;++e)x[e]*=r;if(p.rope){
#pragma unroll
for(int e=0;e<8;++e){const int i=q4*8+e;const float c=S.cs[j*32+i],sn=S.sn[j*32+i];const float a0=x[2*e],a1=x[2*e+1];x[2*e]=a0*c-a1*sn;x[2*e+1]=a0*sn+a1*c;}}const int hk4=hh>>3,gg4=hh&7;const int r4=j*8+gg4,kb=q4*16;*reinterpret_cast<uint4*>(S.q8s+hk4*4096+r4*64+(((kb>>4)^((r4>>1)&3))<<4))=make_uint4(e4m3x4f(x[0],x[1],x[2],x[3]),e4m3x4f(x[4],x[5],x[6],x[7]),e4m3x4f(x[8],x[9],x[
10],x[11]),e4m3x4f(x[12],x[13],x[14],x[15]));}}fence_proxy_async();if(has_new){
#pragma unroll
for(int ps=0;ps<KPASS;++ps){const int rr=ps*RPP+(tidL>>3);const bool live=rr<L*4;const int kind=rr/(2*L);const int jj=(rr%(2*L))>>1,hh=rr&1;float x[8];const uint4 kvv=live?*reinterpret_cast<const uint4*>(&S.kvst[rr*64+partL*8]):make_uint4(0,0,0,0);const __nv_bfloat162*h2=reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
for(int e=0;e<4;++e){const float2 f=__bfloat1622float2(h2[e]);x[2*e]=f.x;x[2*e+1]=f.y;}float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss+=x[e]*x[e];ss=oct_sum(ss);float sc;if(kind==0){const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<8;++e)x[e]=bf16_round(x[e]*r);if(p.rope&&live){
#pragma unroll
for(int e=0;e<4;++e){const int i=partL*4+e;const float c=S.cs[jj*32+i],sn=S.sn[jj*32+i];const float a0=x[2*e],a1=x[2*e+1];x[2*e]=bf16_round(SW_ROPE(a0,c,-a1,sn));x[2*e+1]=bf16_round(SW_ROPE(a0,sn,a1,c));}}sc=__fdividef(1.f,kscale);}else{sc=__fdividef(1.f,vscale);}if(live){uint32_t w0=0,w1=0;
#pragma unroll
for(int e=0;e<4;++e){w0|=(uint32_t)to_e4m3(x[e]*sc)<<(8*e);w1|=(uint32_t)to_e4m3(x[4+e]*sc)<<(8*e);}uint8_t*dst=(kind==0?S.kn:S.vn)+jj*ROWB+hh*64+partL*8;*reinterpret_cast<uint2*>(dst)=make_uint2(w0,w1);const int pos=seq+jj;if(pos>=start&&pos<end){const int64_t row=S.cloc[jj];uint8_t*g8=const_cast<uint8_t*>(cache_row(kind==0?p.k_cache:p.v_cache,p,row,(2*pair+hh)*64+partL*8));*
reinterpret_cast<uint2*>(g8)=make_uint2(w0,w1);}}}}__syncthreads();if(has_new){for(int x=0;x<(STAGES-1)&&x<ntiles;++x){const int st=x%STAGES;
#pragma unroll
for(int k=0;k<TILE/RPP;++k){const int r=crow0+RPP*k;const int pos=start+x*TILE+r;if(pos>=seq&&pos<end){const int sw=((cchunk^(r&7))<<4);*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+cchunk*16);*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+cchunk*16);}}}
fence_proxy_async();}constexpr int MT=1;constexpr int NROW=2;const int hk=__shfl_sync(0xffffffffu,(warp&7)>>2,0);const int wsub=__shfl_sync(0xffffffffu,warp&3,0);const int wgi=hk;float o[MT][8][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int t=0;t<8;++t)
#pragma unroll
for(int e=0;e<4;++e)o[mt][t][e]=0.f;float m_r[NROW],l_r[NROW];
#pragma unroll
for(int r=0;r<NROW;++r){m_r[r]=-INFINITY;l_r[r]=0.f;}const int lo_all=!p.window?start:max(start,seq+(L-1)-p.window+1);const int hi_all=__shfl_sync(0xffffffffu,min(end-1,seq),0);{float cr[2]={0.f,0.f};const float ssc=sl2;float thr[2]={0.f,0.f};float lacc[4]={0.f,0.f,0.f,0.f};bool first=true;float*oz=&o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(oz[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);const int ckey=tid>>2,cq=tid&3;const int vwq=warp&3,vq=lane&3,vw=lane>>2;const uint32_t vsel0=(vw>=4)?0x7531u:0x6420u,vsel1=(vw>=4)?0x6420u:0x7531u;const int vr0=(vw>=4)?1:0;const uint32_t vt_off0=128*vw+((vwq^(vw&3))<<4)+4*vq+64*vr0;const uint32_t vt_off1=128*vw+((vwq^(vw&3))<<4)+4*vq+64*(1-vr0);const int vkey_t=16*vwq+8*((lane>>3)&1)+(
lane&7);const uint32_t vld_off0=vkey_t*ROWB+(((4*hk+0+((lane>>3)>>1))^(lane&7))<<4);const int stj=lane&7,stm=lane>>3;const uint32_t vst_off=1024*(stm>>1)+128*stj+64*((stm&1)^(stj>>2))+((vwq^(stj&3))<<4);uint32_t pa[2][4]={{0u,0u,0u,0u},{0u,0u,0u,0u}};int st_c=tb%STAGES;const uint32_t qlo0=__shfl_sync(0xffffffffu,(uint32_t)((smem_u32(S.q8s)+hk*4096)>>4)|0x10000u,0);const
uint32_t klo0=__shfl_sync(0xffffffffu,(uint32_t)((smem_u32(S.k)+hk*64)>>4)|0x10000u,0);const uint64_t qdesc0=((uint64_t)((512>>4)|(2u<<30))<<32)|qlo0;const uint32_t vsrc0=smem_u32(S.v);uint8_t*vtb_c=S.kvq+hk*4608;const uintptr_t vtb_x=uintptr_t(S.kvq+hk*4608)^uintptr_t(S.kvq+(2+hk)*4608);uint64_t vdesc_c=desc_sw64(smem_u32(S.kvq+hk*4608));const uint64_t vdesc_x=vdesc_c^
desc_sw64(smem_u32(S.kvq+(2+hk)*4608));const int nit=ntiles;
#pragma unroll 1
for(int jj=0;jj<nit;++jj){const int i=jj;cp_wait<STAGES-2>();__syncthreads();const int st=st_c;float s[32];wgmma_fence();const uint32_t kl=klo0+(uint32_t)(st*(STAGE_BYTES>>4));const uint64_t kd=((uint64_t)((1024>>4)|(1u<<30))<<32)|kl;const uint64_t kd2=((uint64_t)((1024>>4)|(1u<<30))<<32)|(kl+2u);const uint64_t qd2=((uint64_t)((512>>4)|(2u<<30))<<32)|(qlo0+2u);
wgmma_m64n64k32_e4m3_ss(s,qdesc0,kd,0);wgmma_m64n64k32_e4m3_ss(s,qd2,kd2,1);wgmma_commit();if(i+STAGES-1<ntiles)issue_kv(i+STAGES-1,true);issue_idx(i+2*STAGES-2);cp_commit();uint8_t*vtb=vtb_c;if(jj==0){const int wt=tid&127;*reinterpret_cast<uint2*>(S.kvq+((0+(wt>>6))*2+hk)*4608+4096+(wt&63)*8)=make_uint2(0x38383838u,0x38383838u);}const uint32_t vsrc=vsrc0+st*STAGE_BYTES;
#pragma unroll
for(int u=0;u<2;++u){uint32_t r0,r1,r2,r3;ldsm_x4_t(vsrc+(u?(vld_off0^32u):vld_off0),r0,r1,r2,r3);stsm_x4(smem_u32(vtb)+vst_off+2048*u,prmt(r0,r1,vsel0),prmt(r0,r1,vsel1),prmt(r2,r3,vsel0),prmt(r2,r3,vsel1));}wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(s[e]);
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));const int t0=start+i*TILE;const bool interior=(t0>=lo_all)&&(t0+TILE-1<=hi_all);if(!interior){
#pragma unroll
for(int hf=0;hf<2;++hf){const int pj=seq+2*wsub+hf;const int vlo=p.window?max(start,pj-p.window+1):start;const int vhi=min(end-1,pj);
#pragma unroll
for(int nt=0;nt<8;++nt)
#pragma unroll
for(int e=0;e<2;++e){const int pos=t0+8*nt+2*tig+e;if(pos<vlo||pos>vhi)s[4*nt+2*hf+e]=-INFINITY;}}}float mlo=-INFINITY,mhi=-INFINITY;
#pragma unroll
for(int nt=0;nt<8;++nt){mlo=fmaxf(mlo,fmaxf(s[4*nt],s[4*nt+1]));mhi=fmaxf(mhi,fmaxf(s[4*nt+2],s[4*nt+3]));}mlo*=ssc;mhi*=ssc;float dlo,dhi;if(first){mlo=quad_max(mlo);mhi=quad_max(mhi);dlo=(mlo==-INFINITY)?0.f:mlo;dhi=(mhi==-INFINITY)?0.f:mhi;cr[0]=dlo;cr[1]=dhi;first=false;}else{dlo=cr[0];dhi=cr[1];if(__any_sync(0xffffffffu,(mlo>cr[0]+8.f||mhi>cr[1]+8.f))){mlo=quad_max(mlo);
mhi=quad_max(mhi);const float nlo=fmaxf(mlo,cr[0]),nhi=fmaxf(mhi,cr[1]);const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alo;o[0][t][1]*=alo;o[0][t][2]*=ahi;o[0][t][3]*=ahi;}lacc[0]*=alo;lacc[1]*=alo;lacc[2]*=ahi;lacc[3]*=ahi;cr[0]=nlo;cr[1]=nhi;dlo=nlo;dhi=nhi;}}
#pragma unroll
for(int kk=0;kk<2;++kk){const float*sv=s+16*kk;pa[kk][0]=e4m3x4f(ex2(fmaf(sv[0],ssc,-dlo)),ex2(fmaf(sv[1],ssc,-dlo)),ex2(fmaf(sv[4],ssc,-dlo)),ex2(fmaf(sv[5],ssc,-dlo)));pa[kk][1]=e4m3x4f(ex2(fmaf(sv[2],ssc,-dhi)),ex2(fmaf(sv[3],ssc,-dhi)),ex2(fmaf(sv[6],ssc,-dhi)),ex2(fmaf(sv[7],ssc,-dhi)));pa[kk][2]=e4m3x4f(ex2(fmaf(sv[8],ssc,-dlo)),ex2(fmaf(sv[9],ssc,-dlo)),ex2(fmaf(sv[12],
ssc,-dlo)),ex2(fmaf(sv[13],ssc,-dlo)));pa[kk][3]=e4m3x4f(ex2(fmaf(sv[10],ssc,-dhi)),ex2(fmaf(sv[11],ssc,-dhi)),ex2(fmaf(sv[14],ssc,-dhi)),ex2(fmaf(sv[15],ssc,-dhi)));float*od=&o[0][0][0];if(kk==0){fence_proxy_async();wgsync(wgi);}if(kk==0){
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);}
#pragma unroll
for(int e=0;e<4;++e)asm volatile("":"+r"(pa[kk][e]));wgmma_fence();wgmma_m64n72k32_e4m3(od,lacc,pa[kk],vdesc_c+2*kk);wgmma_commit();}float*od=&o[0][0][0];wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));if(++st_c==STAGES)st_c=0;vtb_c=reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c)^vtb_x);vdesc_c^=vdesc_x;}pdl_launch_dependents();wgmma_wait<0>();
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));{float*od=&o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);}m_r[0]=first?-INFINITY:cr[0];m_r[1]=first?-INFINITY:cr[1];l_r[0]=0.25f*lacc[0];l_r[1]=0.25f*lacc[2];}{
#pragma unroll
for(int r=0;r<NROW;++r){const int mt=r>>1,hf=r&1;const int j=(L==1)?0:2*(wsub+mt)+hf;const int hh=hk*8+g;const float lsum=quad_sum(l_r[r]);const float f=(m_r[r]==-INFINITY)?0.f:ex2(fminf(m_r[r],126.f));float*acc=p.ws_acc+((ix_t)((bp*p.nc+copy)*L+j)*16+hh)*64;const bool odd=tig&1;
#pragma unroll
for(int t=0;t<8;t+=2){const float a0=o[mt][t][2*hf]*f,a1=o[mt][t][2*hf+1]*f;const float b0=o[mt][t+1][2*hf]*f,b1=o[mt][t+1][2*hf+1]*f;const float s0=odd?a0:b0,s1=odd?a1:b1;const float r0=__shfl_xor_sync(0xffffffffu,s0,1),r1=__shfl_xor_sync(0xffffffffu,s1,1);red_v4(acc+8*(t+(odd?1:0))+4*(tig>>1),odd?r0:a0,odd?r1:a1,odd?b0:r0,odd?b1:r1);}if(tig==0)red_f32(p.ws_l+((bp*p.nc+copy)*L
+j)*16+hh,lsum*f);}}__syncthreads();if(M_COOP){const int split_idx=(int)blockIdx.x;int nact=fdiv_i(n_keys+chunk-1,chunk);int R=fdiv_i(L*16+nact-1,nact);asm volatile("":"+r"(nact),"+r"(R));if(tid==0){const int ep=S.sense;int*c=p.ws_cnt+((ep&1)?12288:8192)+bp;const int mine=end-start;int old;asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(old):"l"(c),"r"(mine)
:"memory");if(old+mine==n_keys){p.ws_cnt[((ep&1)?8192:12288)+bp]=0;p.ws_cnt[24576+bp]=ep+1;}else{int v;SPIN_T0;for(;;){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(c):"memory");if(v>=n_keys)break;SPIN_CHECK;__nanosleep(64);}}}__syncthreads();const int r_lo=split_idx*R,r_hi=min(L*16,r_lo+R);const int part=tid&7;for(int rbase=r_lo;rbase<r_hi;rbase+=NT/8){const
int rr=rbase+(tid>>3);const bool act=rr<r_hi;const int j=act?rr>>4:0,hh=act?rr&15:0;const uint4 graw=act?*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8):make_uint4(0,0,0,0);float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};float lsum=0.f;sum_copies(p,bp,j,hh,part,act,y,lsum);const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;
float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e){y[e]=pr8(y[e]*inv);ss+=y[e]*y[e];}ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);ss+=__shfl_xor_sync(0xffffffffu,ss,4);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);uint4 ov;uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){const float2 gt=__bfloat1622float2(g2[e]);const float s0=sigm(gt.x),s1=sigm(gt.y);__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);ow[e]=*reinterpret_cast<uint32_t*>(&r2);}if(act)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;}}else{if(tid==0){const int mine=end-start;int old;asm volatile(
"atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(old):"l"(p.ws_cnt+bp),"r"(mine):"memory");S.flag=(old+mine==n_keys);}__syncthreads();if(S.flag){if(p.nc==1){fin_nc1(p,b,pair,bp,vscale,0);}else{const int part=tid&7;for(int rr=tid>>3;rr<L*16;rr+=NT/8){const int j=rr>>4,hh=rr&15;float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};float lsum=0.f;const uint4 graw=*reinterpret_cast<
const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8);sum_copies(p,bp,j,hh,part,true,y,lsum);const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e){y[e]=pr8(y[e]*inv);ss+=y[e]*y[e];}ss=oct_sum(ss);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);uint4 ov;uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){const float2 gt=__bfloat1622float2(g2[e]);const float s0=sigm(gt.x),s1=sigm(gt.y);__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);ow[e]=*reinterpret_cast<uint32_t*>(&r2);}*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;}}if(tid==0)p.ws_cnt[bp]=0;if(p.dbg&&tid==0)p.dbg[(blockIdx.x+gridDim.x*(blockIdx.y+
gridDim.y*blockIdx.z))*16+6]=1;}}__syncthreads();return true;}template<int MODE>__global__ void __launch_bounds__(NT,2)attn_kernel(const __grid_constant__ Params p){extern __shared__ __align__(1024)uint8_t smem_raw[];Smem&S=*reinterpret_cast<Smem*>(smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u));const int pair=blockIdx.z;const int split=blockIdx.x,b=blockIdx.y;const int
seq_ld=min(max(__ldg(p.seq_lens+b)-L,0),p.max_pages-L);constexpr bool SPEC=(MODE&8)!=0;int seq=SPEC?p.max_pages-L:seq_ld;for(;;){const int lo=p.window?max(0,seq+1-p.window):0;const int n_keys=seq+L-lo;const int ntl=((n_keys+63)>>6)+p.n_splits-1;const int chunk=(p.ns_magic?(int)__umulhi((unsigned)ntl,p.ns_magic):ntl)<<6;int start=lo+split*chunk;int end=min(seq+L,start+chunk);if(
start>=end){if(SPEC&&seq!=seq_ld){seq=seq_ld;continue;}return;}if(segment<MODE>(p,S,b,pair,split==0,start,end,seq,n_keys,split-fdiv_i(split,p.nc)*p.nc,chunk,0,SPEC?seq_ld:seq))return;seq=seq_ld;}}}void launch(const Params&p,dim3 grid,cudaStream_t stream){static bool init=false;static int occ[4],nsm=0;const int sm=(int)sizeof(Smem)+1024;typedef void(*KernFn)(const Params);static
const KernFn kn[4][2]={{attn_kernel<1>,attn_kernel<3>},{attn_kernel<5>,attn_kernel<7>},{attn_kernel<9>,attn_kernel<11>},{attn_kernel<13>,attn_kernel<15>}};if(!init){for(int v=0;v<4;++v){cudaFuncSetAttribute(kn[v][0],cudaFuncAttributeMaxDynamicSharedMemorySize,sm);cudaFuncSetAttribute(kn[v][1],cudaFuncAttributeMaxDynamicSharedMemorySize,sm);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[v],kn[v][1],256,sm);}int dev;cudaGetDevice(&dev);cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);init=true;}Params q=p;const long long ctas=(long long)grid.x*grid.y*grid.z;if(q.coop&&ctas>(long long)occ[0]*nsm)q.coop=0;const long long kmax=p.window?std::min<long long>((long long)p.window+7,(long long)p.max_pages
*p.P):(long long)p.max_pages*p.P;int v=(long long)p.n_splits*64>=kmax?1:0;if(q.coop&&ctas>(long long)occ[v]*nsm)q.coop=0;kn[v][q.coop]<<<grid,256,sm,stream>>>(q);}void run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor k_cache,torch::Tensor v_cache,torch::Tensor page_table,torch::Tensor one,torch::Tensor cos_sin,torch::
Tensor out,torch::Tensor ws_acc,torch::Tensor ws_l,torch::Tensor ws_cnt,int64_t B,int64_t window,int64_t n_splits,double scale_log2){TORCH_CHECK(n_splits<=1024,"n_splits <= 1024");Params p;p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());p.seq_lens=seq_lens.data_ptr<int>();p.positions=positions.data_ptr<int64_t>();p.rope_rows=(int)cos_sin.size(0);p.cache_loc=
cache_loc.data_ptr<int64_t>();p.k_cache=reinterpret_cast<uint8_t*>(k_cache.data_ptr());p.v_cache=reinterpret_cast<uint8_t*>(v_cache.data_ptr());p.page_table=page_table.data_ptr<int>();p.k_scale=p.v_scale=one.data_ptr<float>();p.cos_sin=cos_sin.data_ptr<float>();p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());p.ws_acc=ws_acc.data_ptr<float>();p.ws_l=ws_l.data_ptr<float>()
;p.ws_cnt=ws_cnt.data_ptr<int>();p.B=(int)B;p.Hq=16;p.Hkv=2;p.P=1;p.lp=0;p.max_pages=(int)page_table.size(1);p.window=(int)window;p.rope=1;p.n_splits=(int)n_splits;p.flat=0;p.nc=1;p.ns_magic=n_splits>=2?(unsigned)(((1ull<<32)+(uint64_t)n_splits-1)/(uint64_t)n_splits):0u;p.dbg=nullptr;p.cs=0;p.ncl=1;p.ld_qkv=(int)qkv.size(-1);p.row_bytes=128;p.lrb=7;p.off32=(k_cache.numel()<(1LL
<<32)&&v_cache.numel()<(1LL<<32))?1:0;p.scale_log2=(float)scale_log2;p.coop=1;launch(p,dim3((unsigned)n_splits,(unsigned)B,1u),at::cuda::getCurrentCUDAStream());}
"""
CPP_SRC = r"""
void run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor k_cache,torch::Tensor v_cache,torch::Tensor page_table,torch::Tensor one,torch::Tensor cos_sin,torch::Tensor out,torch::Tensor ws_acc,torch::Tensor ws_l,torch::Tensor ws_cnt,int64_t B,int64_t window,int64_t n_splits,double scale_log2);
"""
def _splits(batch, window, width, device):
    if batch == 32:
        return 4
    sms = _NUM_SMS.get(device.index)
    if sms is None:
        sms = _NUM_SMS[device.index] = torch.cuda.get_device_properties(device).multi_processor_count
    tiles = max(1, (min(window + NEW_TOKENS - 1, width) + 63) // 64)
    return max(1, min(tiles, (sms if 16 <= batch < 24 else 2 * sms) // batch))
def prepare(device, num_q_heads, num_kv_heads, head_dim, eps, cos_sin, window):
    if device.type != "cuda" or (num_q_heads, num_kv_heads, head_dim, eps) != (16, 2, 64, 1e-5):
        return None
    if window < NEW_TOKENS or cos_sin is None or not cos_sin.is_cuda or cos_sin.dtype != torch.float32:
        return None
    if cos_sin.dim() != 2 or cos_sin.shape[1] != 64 or not cos_sin.is_contiguous():
        return None
    index = torch.cuda.current_device() if device.index is None else device.index
    if torch.cuda.get_device_capability(index) != (9, 0):
        return None
    shared = _STATES.get(index)
    if shared is None:
        from torch.utils.cpp_extension import load_inline
        dev = torch.device("cuda", index)
        shared = {"mod": load_inline(name="muse_attn_sw5_90a", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["run"], extra_cuda_cflags=["-O3",
         "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"], verbose=False), "ws": (torch.zeros(WORKSPACE_ROWS * 72, dtype=torch.float32,
         device=dev), torch.zeros(WORKSPACE_ROWS, dtype=torch.float32, device=dev), torch.zeros(WORKSPACE_ROWS, dtype=torch.int32, device=dev)), "one": torch.ones(1,
         dtype=torch.float32, device=dev), "logged": False,}
        _STATES[index] = shared
    return {"shared": shared, "cos_sin": cos_sin, "window": int(window)}
def _covers(qkv, cache_loc, cache_seqlens, positions, page_table, k_cache, v_cache):
    batch = cache_seqlens.shape[0]
    tokens = batch * NEW_TOKENS
    return (1 <= batch <= VERIFY_MAX_BATCH and qkv.dtype == torch.bfloat16 and qkv.shape == (tokens, 2304) and qkv.is_contiguous() and cache_loc.dtype == torch.int64
     and cache_loc.shape == (tokens,) and cache_loc.is_contiguous() and cache_seqlens.dtype == torch.int32 and cache_seqlens.dim() == 1 and cache_seqlens.is_contiguous()
     and positions.dtype == torch.int64 and positions.shape == (tokens,) and positions.is_contiguous() and page_table.dtype == torch.int32 and page_table.dim()
     == 2 and page_table.shape[0] == batch and page_table.is_contiguous() and k_cache.element_size() == 1 and k_cache.shape[1:] == (2, 64) and k_cache.is_contiguous()
     and k_cache.shape[0] < INDEX_LIMIT and page_table.numel() < INDEX_LIMIT and v_cache.element_size() == 1 and v_cache.shape == k_cache.shape and v_cache.is_contiguous())
def forward(qkv, cache_loc, cache_seqlens, positions, page_table, k_cache, v_cache, scaling, state):
    if not _covers(qkv, cache_loc, cache_seqlens, positions, page_table, k_cache, v_cache):
        return None
    batch, width = page_table.shape
    shared, window = state["shared"], state["window"]
    if state["cos_sin"].shape[0] < width:
        return None
    out = torch.empty((batch * NEW_TOKENS, 1024), dtype=torch.bfloat16, device=qkv.device)
    ws_acc, ws_l, ws_cnt = shared["ws"]
    shared["mod"].run(qkv, cache_seqlens, positions, cache_loc, k_cache, v_cache, page_table, shared["one"], state["cos_sin"], out, ws_acc, ws_l, ws_cnt, batch,
     window, _splits(batch, window, width, qkv.device), scaling * LOG2E)
    if not shared["logged"]:
        shared["logged"] = True
        logger.info("Muse verify attention (sliding): Hopper kernel in use (batch %d, table width %d, window %d)", batch, width, window)
    return out
