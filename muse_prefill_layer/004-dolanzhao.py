# okc: problem=muse_prefill_layer
pass;MOE_DL_TUNE=True;pass;import hashlib;import os;from typing import TypedDict;import torch;from torch.utils.cpp_extension import load_inline
def _zeqm(a,b):return(a==b)|(((a&0x7FFF)==0)&((b&0x7FFF)==0))
def _zeq(a,b):return tuple(a.shape)==tuple(b.shape)and bool(_zeqm(a,b).all())
def _l_try(fn,*a,**k):
 try:return fn(*a,**k)
 except Exception as e:print(f"{getattr(fn, '__name__', 'pack')}: disabled, exact fallback ({type(e).__name__}: {str(e)[:120]})",flush=True);return None
MOE_PDL=False;MOE_PDL_TRIGGER=False;_MPDL_CACHE={};_SK_MODE=_G_MODE=_D_MODE=None
def _mpdl_mode():return(bool(MOE_PDL),bool(MOE_PDL_TRIGGER))
def _mpdl_tag():e,t=_mpdl_mode();return""if not(e or t)else f"_pdl{int(e)}{int(t)}"
def _mpdl_sub(src,old,new,what,cnt=1):
 n=src.count(old)
 if n!=cnt:raise RuntimeError(f"mpdl patch {what}: anchor found {n} times")
 return src.replace(old,new)
_MPDL_LAUNCH=r'''
template<typename K,typename P>static void mpdl_launch(K kern,dim3 grid,dim3 block,size_t smem,cudaStream_t st,const P&p){cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=block;cfg.dynamicSmemBytes=smem;cfg.stream=st;cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=MPDL_ENTRY;cfg.attrs=at;cfg.numAttrs=1;const cudaError_t err=cudaLaunchKernelEx(&cfg,kern,p);TORCH_CHECK(err==cudaSuccess,"mpdl_launch: ",cudaGetErrorString(err));}
''';_MPDL_LD=r'''
__device__ __forceinline__ int mpdl_ldi(const int*p){int v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}__device__ __forceinline__ float mpdl_ldf(const float*p){float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];":"=f"(v):"l"(p):"memory");return v;}
''';_MPDL_WAIT=r'''if(MPDL_ENTRY)asm volatile("griddepcontrol.wait;\n":::"memory");if(MPDL_TRIG)asm volatile("griddepcontrol.launch_dependents;\n":::"memory");
'''
def _mpdl_patch(src,mod):
 pass;e,t=_mpdl_mode()
 if not(e or t):return src
 head=f"#define MPDL_ENTRY {int(e)}\n#define MPDL_TRIG {int(t)}\n"+_MPDL_LD;S=_mpdl_sub
 if mod=="sk":
  src=S(src,'    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p.x), "r"(p.n_slots / TOPK * H * 2) : "memory");\n',"","sk xpf");src=S(src,"  if constexpr (TINY && TPRO) {\n    const int myid = lane < p.n_slots ? __ldg(p.ids + lane) : -1;\n    float g13 = 0.f, g2 = 0.f;\n","  if constexpr (TINY && TPRO) {\n    float g13 = 0.f, g2 = 0.f;\n","sk tpro ids");src=S(src,'      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    const int el = myid - p.local_start;','      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n''  if (MPDL_ENTRY) asm volatile("griddepcontrol.wait;\\n" ::: "memory");  // mpdl\n''    if (XPF && tid == 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p.x), "r"(p.n_slots / TOPK * H * 2) : "memory");\n''    const int myid = lane < p.n_slots ? __ldg(p.ids + lane) : -1;\n    const int el = myid - p.local_start;',"sk tpro wait");src=S(src,"__ldg(p.ids + lane)","mpdl_ldi(p.ids + lane)","sk ids loads",2);src=S(src,"p.ids[i] - p.local_start","mpdl_ldi(p.ids + i) - p.local_start","sk ids loads 2",2);src=S(src,"  } else {\n  if constexpr (TINY && EARLYPF) if (warp == 3) {",'  } else {\n  if (MPDL_ENTRY) asm volatile("griddepcontrol.wait;\\n" ::: "memory");  // mpdl\n  if constexpr (TINY && EARLYPF) if (warp == 3) {',"sk else wait");src=S(src,"  NTR(0);\n  if (NS > 1) {",'  NTR(0);\n  if (MPDL_TRIG) asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");  // mpdl\n  if (NS > 1) {',"sk norm trigger");src=S(src,"}  // namespace\n\ntorch::Tensor sk_moe_forward(",_MPDL_LAUNCH+"\n}  // namespace\n\ntorch::Tensor sk_moe_forward(","sk launch helper")
  for ef,tn in(("true","true"),("true","false"),("false","false")):
   for f6 in("true","false"):k=f"splitk_kernel<{ef}, {tn}, {f6}>";src=S(src,f"      {k}<<<(int)n_ctas, THREADS, SMEM, stream>>>(p);",f"      mpdl_launch({k}, dim3((int)n_ctas), dim3(THREADS), SMEM, stream, p);",f"sk launch {k}")
 elif mod=="d":src=S(src,"  if (warp == 0 && elect_one()) {  // bel G (thread 0)\n    g_ep = *reinterpret_cast<volatile int*>(p.sync) & 1;\n""    g_sy = p.sync + SY_HDR + g_ep * SY_AREA;\n    // the tokens' rows of x to L2 now: phase-1 units copy their routes' rows from there\n""    for (int t = blockIdx.x; t < p.M; t += gridDim.x) prefetch_l2(p.x + (size_t)t * H, H * 2);\n","  if (warp == 0 && elect_one()) {  // mpdl: constant tables and the mbarriers before the wait\n","d prologue");src=S(src,"    g_fullb = fullb;\n  }\n  {\n    int ev[RQ];\n    unsigned before[RQ];\n    routing_a<FL>(p, R","    g_fullb = fullb;\n  }\n""  if (warp == 0 && elect_one()) {  // (the call parity and x: after the wait)\n""    g_ep = *reinterpret_cast<volatile int*>(p.sync) & 1;\n    g_sy = p.sync + SY_HDR + g_ep * SY_AREA;\n""    for (int t = blockIdx.x; t < p.M; t += gridDim.x) prefetch_l2(p.x + (size_t)t * H, H * 2);\n  }\n"+_MPDL_WAIT+"  {\n    int ev[RQ];\n    unsigned before[RQ];\n    routing_a<FL>(p, R","d wait");src=S(src,"template <int FL>\nvoid launch(const GParams& p) {",_MPDL_LAUNCH+"\ntemplate <int FL>\nvoid launch(const GParams& p) {","d launch helper");src=S(src,"__ldg(&p.ids[i])","mpdl_ldi(&p.ids[i])","d ids load");src=S(src,"__ldg(p.tw + t * TOPK + lane)","mpdl_ldf(p.tw + t * TOPK + lane)","d tw load");src=S(src,"  moe_dy<FL><<<sms * D_CPS, NTHREADS, SMEM_DYN, at::cuda::getCurrentCUDAStream()>>>(p);","  mpdl_launch(moe_dy<FL>, dim3(sms * D_CPS), dim3(NTHREADS), SMEM_DYN, at::cuda::getCurrentCUDAStream(), p);","d launch")
 elif mod=="g":old=("  if (tid == 0) {\n    g_ep = *reinterpret_cast<volatile int*>(p.sync) & 1;\n""    if (G_PF_W0) g_pf_gdone = 0;  // (routing_a's __syncthreads orders it before the producer's and consumers' uses)\n""    g_claim = 0;\n    g_sy = p.sync + SY_HDR + g_ep * SY_AREA;\n");src=S(src,old,"  if (tid == 0) {  // mpdl: CTA-local state, the mbarriers and the tensor maps before the wait\n""    if (G_PF_W0) g_pf_gdone = 0;  // (routing_a's __syncthreads orders it before the producer's and consumers' uses)\n""    g_claim = 0;\n""    for (int c = 0; c < NCLS; ++c) {\n"'      asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.mx[c])) : "memory");\n''      asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.mi[c])) : "memory");\n'"    }\n","g prologue");src=S(src,'    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  int r_me, r_off;\n  routing_r2(p, R','    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n'"  if (tid == 0) {  // (the call parity: this kernel's own word, before the wait)\n""    g_ep = *reinterpret_cast<volatile int*>(p.sync) & 1;\n    g_sy = p.sync + SY_HDR + g_ep * SY_AREA;\n  }\n"+_MPDL_WAIT+"  int r_me, r_off;\n  routing_r2(p, R","g wait");src=S(src,"template <int FL>\nvoid launch(const GParams& p) {",_MPDL_LAUNCH+"\ntemplate <int FL>\nvoid launch(const GParams& p) {","g launch helper");src=S(src,"__ldg(&p.ids[i])","mpdl_ldi(&p.ids[i])","g ids load");src=S(src,"twk[k] = p.tw[t * TOPK + j];","twk[k] = mpdl_ldf(p.tw + t * TOPK + j);","g tw load");src=S(src,"  moe_g<FL><<<sms, NTHREADS, SMEM_DYN, at::cuda::getCurrentCUDAStream()>>>(q);","  mpdl_launch(moe_g<FL>, dim3(sms), dim3(NTHREADS), SMEM_DYN, at::cuda::getCurrentCUDAStream(), q);","g launch")
 else:raise ValueError(mod)
 return head+src
class Weights(TypedDict):w13:torch.Tensor;w13_sf:torch.Tensor;w13_gs:torch.Tensor;w2:torch.Tensor;w2_sf:torch.Tensor;w2_gs:torch.Tensor;post_norm_w:torch.Tensor
class Config(TypedDict):bs:int;d_hidden:int;d_expert:int;n_experts:int;local_start:int;local_count:int;top_k:int;sharding:str
class Inputs(TypedDict):hidden_states:torch.Tensor;topk_ids:torch.Tensor;topk_weights:torch.Tensor;config:Config
CUDA_SRC=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
#define WG_CWG 2
#define WG_KPS 2
#define WG_NLIST 16,32,48,64
#define WG_PROD_RR 1
#define DEV_HOST_INLINE __host__ __device__ __forceinline__
namespace{constexpr int TOPK=8;constexpr int MAX_LOCAL=256;constexpr uint32_t SCALE_MASK=0x0FF00FF0u,SCALE_OR=0x70007000u;constexpr float SCALE_POST=1048576.f;DEV void mma_bf16(float(&d)[4],const uint32_t(&a)[4],uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, ""{%0,%1,%2,%3};\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}DEV void wg_fence(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("wgmma.fence.sync.aligned;\n":::"memory");
#endif
}DEV void wg_commit(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");
#endif
}template<int N>DEV void wg_wait(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");
#endif
}DEV uint64_t wg_desc(uint32_t saddr){return((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG_D8(o)"+f"(d[o]),"+f"(d[o+1]),"+f"(d[o+2]),"+f"(d[o+3]),"+f"(d[o+4]),"+f"(d[o+5]),"+f"(d[o+6]),"+f"(d[o+7])
#define WG_IN(a) "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)  // the last: scale-d, accumulate
#endif
template<int N>DEV void wgmma_rs(float(&d)[32],const uint32_t(&a)[4],uint64_t desc);template<>DEV void wgmma_rs<16>(float(&d)[32],const uint32_t(&a)[4],uint64_t desc){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
:WG_D8(0):WG_IN(a));
#endif
}template<>DEV void wgmma_rs<32>(float(&d)[32],const uint32_t(&a)[4],uint64_t desc){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
               " {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
:WG_D8(0),WG_D8(8):WG_IN(a));
#endif
}template<>DEV void wgmma_rs<48>(float(&d)[32],const uint32_t(&a)[4],uint64_t desc){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %29, 0;\n"
"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
:WG_D8(0),WG_D8(8),WG_D8(16):WG_IN(a));
#endif
}template<>DEV void wgmma_rs<64>(float(&d)[32],const uint32_t(&a)[4],uint64_t desc){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
:WG_D8(0),WG_D8(8),WG_D8(16),WG_D8(24):WG_IN(a));
#endif
}DEV void dequant_codes(uint32_t w,uint32_t(&p)[4]){constexpr uint32_t M=0x81C081C0u;p[0]=w&M;p[1]=(w<<4)&M;p[2]=__funnelshift_l(w,w,10)&M;p[3]=((w<<6)^(w>>2))&M;}DEV uint32_t scales_even(uint32_t u,uint32_t sor=SCALE_OR){return(u&SCALE_MASK)|sor;}DEV uint32_t scales_odd(uint32_t u,uint32_t sor=SCALE_OR){return(__funnelshift_l(u,u,8)&SCALE_MASK)|sor;}DEV uint32_t bmul(uint32_t a,bf162 s){bf162 r=__hmul2(*reinterpret_cast<bf162*>(&a),s);return*reinterpret_cast<uint32_t*>(&r);}DEV void scale_fragment(uint32_t(&p)[4],uint32_t s){const bf162 sp=*reinterpret_cast<bf162*>(&s);const bf162 lo=__low2bfloat162(sp),hi=__high2bfloat162(sp);p[0]=bmul(p[0],lo);p[1]=bmul(p[1],hi);p[2]=bmul(p[2],lo);p[3]=bmul(p[3],hi);}struct GemmParams{const uint4*A;const float*gs;const bf16*B;const int*route_token;const int*expert_off;const int*item_off;const int*nchunks;void*out;int rows,K,out_ld;int local_start,n_local;uint32_t zero;};DEV void cp_async16(void*smem,const void*gmem){const uint32_t s=static_cast<uint32_t>(__cvta_generic_to_shared(smem));asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(s),"l"(gmem):"memory");}DEV void cp_async8(void*smem,const void*gmem){const uint32_t s=static_cast<uint32_t>(__cvta_generic_to_shared(smem));asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"::"r"(s),"l"(gmem):"memory");}DEV void cp_async_commit(){asm volatile("cp.async.commit_group;\n":::"memory");}template<int N>DEV void cp_async_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");}constexpr int KG=64;constexpr int KSPLIT=4;constexpr int GW=KG/KSPLIT;constexpr int RB=2;constexpr int BLK=36;struct Unit{int e,rg,r0,m;};template<int NT>DEV Unit unit_at(const GemmParams&p,int u){int lo=0,hi=p.n_local;while(hi-lo>1){const int mid=(lo+hi)>>1;if(p.item_off[mid]<=u)lo=mid;else hi=mid;}Unit r;r.e=lo;const int li=u-p.item_off[lo],nc=p.nchunks[lo];r.rg=li/nc;const int c=li-r.rg*nc;r.r0=p.expert_off[lo]+c*(8*NT);r.m=min(8*NT,p.expert_off[lo+1]-r.r0);return r;}template<int NT,int AHEAD>constexpr int gemm_smem(){return KSPLIT*AHEAD*RB*32*(16+8)+2*(KSPLIT-1)*4*NT*RB*32*4;}template<int NT,int AHEAD,bool GATED,int FLAGS=0>__global__ void __launch_bounds__(128)stream_gemm(const GemmParams p){static_assert(GW%AHEAD==0&&AHEAD>=2,"a unit's groups fill the ring a whole number of times");extern __shared__ uint4 smem[];const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t4=lane&3;uint4*ring_a=smem+warp*AHEAD*RB*32+lane;uint2*ring_s=reinterpret_cast<uint2*>(smem+KSPLIT*AHEAD*RB*32)+warp*AHEAD*RB*32+lane;float*red=reinterpret_cast<float*>(smem+KSPLIT*AHEAD*RB*32*3/2)+lane;const int n_units=p.item_off[p.n_local];const int my_units=n_units>(int)blockIdx.x?(n_units-(int)blockIdx.x+(int)gridDim.x-1)/(int)gridDim.x:0;const size_t rgs=p.rows/(16*RB);auto unit_base=[&](int k){const Unit un=unit_at<NT>(p,(int)blockIdx.x+k*(int)gridDim.x);return p.A+((size_t)(p.local_start+un.e)*rgs+un.rg)*(KG*RB*BLK);};auto issue=[&](const uint4*base,int j){
#pragma unroll
for(int r=0;r<RB;++r){const uint4*src=base+((4*j+warp)*RB+r)*BLK;cp_async16(ring_a+((j%AHEAD)*RB+r)*32,src+lane);cp_async8(ring_s+((j%AHEAD)*RB+r)*32,reinterpret_cast<const uint2*>(src+32)+g);}};const uint4*base_cur=nullptr,*base_nxt=nullptr;if(my_units>0)base_cur=unit_base(0);
#pragma unroll
for(int j=0;j<AHEAD;++j){if(my_units>0)issue(base_cur,j);cp_async_commit();}uint2 b0[4][NT],b1[4][NT];
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int nt=0;nt<NT;++nt)b0[kk][nt]=b1[kk][nt]=make_uint2(0u,0u);for(int k=0;k<my_units;++k){const bool has_next=k+1<my_units;if(has_next)base_nxt=unit_base(k+1);const Unit un=unit_at<NT>(p,(int)blockIdx.x+k*(int)gridDim.x);const int ntr=(un.m+7)>>3;const uint2*Bp[NT];bool bval[NT];float acc[RB][NT][4];
#pragma unroll
for(int nt=0;nt<NT;++nt){const int n=nt*8+g;bval[nt]=!(FLAGS&1)&&n<un.m;const int row=bval[nt]?(GATED?p.route_token[un.r0+n]:un.r0+n):0;Bp[nt]=reinterpret_cast<const uint2*>(p.B+(size_t)row*p.K)+t4+16*warp;
#pragma unroll
for(int r=0;r<RB;++r)acc[r][nt][0]=acc[r][nt][1]=acc[r][nt][2]=acc[r][nt][3]=0.f;}auto load_b=[&](int j,uint2(&b)[4][NT]){
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int nt=0;nt<NT;++nt)if(bval[nt])b[kk][nt]=__ldg(Bp[nt]+64*j+4*kk);};load_b(0,b0);
#pragma unroll
for(int j=0;j<GW;++j){uint2(&b)[4][NT]=(j&1)?b1:b0;if(j+1<GW)load_b(j+1,(j&1)?b0:b1);cp_async_wait<AHEAD-1>();uint4 a[RB];uint2 sc2[RB];
#pragma unroll
for(int r=0;r<RB;++r){a[r]=ring_a[((j%AHEAD)*RB+r)*32];sc2[r]=ring_s[((j%AHEAD)*RB+r)*32];}if(j+AHEAD<GW)issue(base_cur,j+AHEAD);else if(has_next)issue(base_nxt,j+AHEAD-GW);cp_async_commit();
#pragma unroll
for(int kk=0;kk<4;++kk){uint32_t pf[RB][4];
#pragma unroll
for(int r=0;r<RB;++r){const uint32_t aw=kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w;const uint32_t sw=(kk>>1)?sc2[r].y:sc2[r].x;if(FLAGS&2){pf[r][0]=aw;pf[r][1]=aw^sw;pf[r][2]=aw+1;pf[r][3]=aw^(sw<<1);}else{dequant_codes(aw,pf[r]);scale_fragment(pf[r],(kk&1)?scales_odd(sw):scales_even(sw));}}
#pragma unroll
for(int nt=0;nt<NT;++nt){if(nt==0||nt<ntr){
#pragma unroll
for(int r=0;r<RB;++r){if(FLAGS&4){acc[r][nt][0]+=__uint_as_float(pf[r][0]^b[kk][nt].x);acc[r][nt][1]+=__uint_as_float(pf[r][1]);acc[r][nt][2]+=__uint_as_float(pf[r][2]^b[kk][nt].y);acc[r][nt][3]+=__uint_as_float(pf[r][3]);}else{mma_bf16(acc[r][nt],pf[r],b[kk][nt].x,b[kk][nt].y);}}}}}}base_cur=base_nxt;constexpr int PER=4*NT*RB;float*rk=red+(k&1)*(KSPLIT-1)*PER*32;if(warp>0){
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int i=0;i<4;++i)rk[((warp-1)*PER+(r*NT+nt)*4+i)*32]=acc[r][nt][i];}__syncthreads();if(warp>0)continue;
#pragma unroll
for(int w=0;w<KSPLIT-1;++w)
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int i=0;i<4;++i)acc[r][nt][i]+=rk[(w*PER+(r*NT+nt)*4+i)*32];const int r0=un.r0,m=un.m;const float sc=p.gs[p.local_start+un.e]*SCALE_POST;
#pragma unroll
for(int r=0;r<RB;++r){const int rb=un.rg*RB+r;
#pragma unroll
for(int nt=0;nt<NT;++nt){const int n=nt*8+2*t4;if(GATED){bf16*out=reinterpret_cast<bf16*>(p.out)+rb*8+g;if(n<m){const float gate=acc[r][nt][0]*sc;out[(size_t)(r0+n)*p.out_ld]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][2]*sc));}if(n+1<m){const float gate=acc[r][nt][1]*sc;out[(size_t)(r0+n+1)*p.out_ld]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][3]*sc));}}else{float*out=reinterpret_cast<float*>(p.out)+rb*16+g;if(n<m){out[(size_t)(r0+n)*p.out_ld]=acc[r][nt][0]*sc;out[(size_t)(r0+n)*p.out_ld+8]=acc[r][nt][2]*sc;}if(n+1<m){out[(size_t)(r0+n+1)*p.out_ld]=acc[r][nt][1]*sc;out[(size_t)(r0+n+1)*p.out_ld+8]=acc[r][nt][3]*sc;}}}}}cp_async_wait<0>();}constexpr int STEP_BYTES=KSPLIT*RB*BLK*16;__device__ int g_dbg[4];__constant__ uint32_t*g_dbgbuf;DEV uint32_t smem_u32(const void*p){return static_cast<uint32_t>(__cvta_generic_to_shared(p));}DEV void mbar_init(uint64_t*bar,int count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(smem_u32(bar)),"r"(count):"memory");}DEV void mbar_expect_tx(uint64_t*bar,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(bar)),"r"(bytes):"memory");}DEV void mbar_arrive(uint64_t*bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(smem_u32(bar)):"memory");}DEV bool mbar_try_wait(uint64_t*bar,int parity){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(smem_u32(bar)),"r"(parity):"memory");return ok!=0;}DEV void mbar_wait(uint64_t*bar,int parity){while(!mbar_try_wait(bar,parity)){}}DEV bool mbar_try_wait_hint(uint64_t*bar,int parity,uint32_t ns){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(smem_u32(bar)),"r"(parity),"r"(ns):"memory");return ok!=0;}DEV void mbar_wait_sleep(uint64_t*bar,int parity){while(!mbar_try_wait_hint(bar,parity,4000)){}}DEV void mbar_wait_data(uint64_t*bar,int parity){while(!mbar_try_wait_hint(bar,parity,1000)){}}DEV void tma_load(void*dst,const void*src,int bytes,uint64_t*bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(bar)):"memory");}DEV void tma_load_pol(void*dst,const void*src,int bytes,uint64_t*bar,uint64_t pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"::"r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(bar)),"l"(pol):"memory");}DEV void tma_load_2d(void*dst,const CUtensorMap*map,int c0,int c1,uint64_t*bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"::"r"(smem_u32(dst)),"l"(reinterpret_cast<uint64_t>(map)),"r"(c0),"r"(c1),"r"(smem_u32(bar)):"memory");}DEV void consumers_sync(){asm volatile("bar.sync 1, 128;\n":::"memory");}DEV void prefetch_l2(const void*src,int bytes){asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n"::"l"(src),"r"(bytes):"memory");}DEV void mbar_arrive_after(uint64_t*bar,uint32_t dep){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(smem_u32(bar)+dep):"memory");}template<int NT,int STAGES>constexpr int tma_smem(){return STAGES*STEP_BYTES+2*(KSPLIT-1)*4*NT*RB*32*4+2*STAGES*8;}template<int NT,int STAGES,bool GATED,int FLAGS=0>__global__ void __launch_bounds__(160)tma_gemm(const GemmParams p){extern __shared__ __align__(128)uint8_t smem8[];uint8_t*ring=smem8;float*red=reinterpret_cast<float*>(smem8+STAGES*STEP_BYTES);uint64_t*full=reinterpret_cast<uint64_t*>(red+2*(KSPLIT-1)*4*NT*RB*32);uint64_t*empty=full+STAGES;const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t4=lane&3;const int n_units=p.item_off[p.n_local];const int my_units=n_units>(int)blockIdx.x?(n_units-(int)blockIdx.x+(int)gridDim.x-1)/(int)gridDim.x:0;const size_t rgs=p.rows/(16*RB);
if(threadIdx.x==0){for(int s=0;s<STAGES;++s){mbar_init(&full[s],1);mbar_init(&empty[s],KSPLIT);}
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
__syncthreads();if(warp==KSPLIT){if(lane==0){const uint8_t*base=nullptr;for(int st=0;st<my_units*GW;++st){const int slot=st%STAGES,round=st/STAGES,j=st%GW;if(j==0){const Unit un=unit_at<NT>(p,(int)blockIdx.x+(st/GW)*(int)gridDim.x);base=reinterpret_cast<const uint8_t*>(p.A+((size_t)(p.local_start+un.e)*rgs+un.rg)*(KG*RB*BLK));}if(round>0)mbar_wait_sleep(&empty[slot],(round-1)&1);mbar_expect_tx(&full[slot],STEP_BYTES);tma_load(ring+slot*STEP_BYTES,base+(size_t)j*STEP_BYTES,STEP_BYTES,&full[slot]);}}return;}uint2 b0[4][NT],b1[4][NT];
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int nt=0;nt<NT;++nt)b0[kk][nt]=b1[kk][nt]=make_uint2(0u,0u);auto read_step=[&](int st,uint4(&a)[RB],uint2(&sc2)[RB]){const int slot=st%STAGES;mbar_wait(&full[slot],(st/STAGES)&1);const uint8_t*stage=ring+slot*STEP_BYTES+warp*RB*BLK*16;
#pragma unroll
for(int r=0;r<RB;++r){a[r]=reinterpret_cast<const uint4*>(stage+r*BLK*16)[lane];sc2[r]=reinterpret_cast<const uint2*>(stage+r*BLK*16+512)[g];}if(FLAGS&2048){const Unit uu=unit_at<NT>(p,(int)blockIdx.x+(st/GW)*(int)gridDim.x);const uint8_t*src=reinterpret_cast<const uint8_t*>(p.A+((size_t)(p.local_start+uu.e)*rgs+uu.rg)*(KG*RB*BLK))+(size_t)(st%GW)*STEP_BYTES+warp*RB*BLK*16;
#pragma unroll
for(int r=0;r<RB;++r){const uint4 ga=reinterpret_cast<const uint4*>(src+r*BLK*16)[lane];const uint2 gs2=reinterpret_cast<const uint2*>(src+r*BLK*16+512)[g];if(ga.x!=a[r].x||ga.y!=a[r].y||ga.z!=a[r].z||ga.w!=a[r].w||gs2.x!=sc2[r].x||gs2.y!=sc2[r].y)atomicAdd(reinterpret_cast<int*>(g_dbg),1);}}};auto release_step=[&](int st,const uint4(&a)[RB],const uint2(&sc2)[RB]){uint32_t dep=a[0].x^sc2[0].x;
#pragma unroll
for(int r=1;r<RB;++r)dep^=a[r].x^sc2[r].x;if(lane==0)mbar_arrive_after(&empty[st%STAGES],dep&p.zero);};const int total=my_units*GW;uint4 an[RB];uint2 sn[RB];if((FLAGS&512)&&total>0){read_step(0,an,sn);release_step(0,an,sn);}for(int k=0;k<my_units;++k){const Unit un=unit_at<NT>(p,(int)blockIdx.x+k*(int)gridDim.x);const int ntr=(un.m+7)>>3;const uint2*Bp[NT];bool bval[NT];float acc[RB][NT][4];
#pragma unroll
for(int nt=0;nt<NT;++nt){const int n=nt*8+g;bval[nt]=!(FLAGS&1)&&n<un.m;const int row=bval[nt]?(GATED?p.route_token[un.r0+n]:un.r0+n):0;Bp[nt]=reinterpret_cast<const uint2*>(p.B+(size_t)row*p.K)+t4+16*warp;
#pragma unroll
for(int r=0;r<RB;++r)acc[r][nt][0]=acc[r][nt][1]=acc[r][nt][2]=acc[r][nt][3]=0.f;}auto load_b=[&](int j,uint2(&b)[4][NT]){
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int nt=0;nt<NT;++nt)if(bval[nt])b[kk][nt]=(FLAGS&4096)?__ldcg(Bp[nt]+64*j+4*kk):__ldg(Bp[nt]+64*j+4*kk);};load_b(0,b0);
#pragma unroll
for(int j=0;j<GW;++j){uint2(&b)[4][NT]=(j&1)?b1:b0;if(j+1<GW)load_b(j+1,(j&1)?b0:b1);const int st=k*GW+j;uint4 a[RB];uint2 sc2[RB];if(FLAGS&512){
#pragma unroll
for(int r=0;r<RB;++r){a[r]=an[r];sc2[r]=sn[r];}if(st+1<total){read_step(st+1,an,sn);release_step(st+1,an,sn);}}else{read_step(st,a,sc2);release_step(st,a,sc2);}if(FLAGS&8192)g_dbgbuf[(((size_t)blockIdx.x*64+k)*GW+j)*128+warp*32+lane]=a[0].x;
#pragma unroll
for(int kk=0;kk<4;++kk){uint32_t pf[RB][4];
#pragma unroll
for(int r=0;r<RB;++r){const uint32_t aw=kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w;const uint32_t sw=(kk>>1)?sc2[r].y:sc2[r].x;if(FLAGS&2){pf[r][0]=aw;pf[r][1]=aw^sw;pf[r][2]=aw+1;pf[r][3]=aw^(sw<<1);}else{dequant_codes(aw,pf[r]);scale_fragment(pf[r],(kk&1)?scales_odd(sw):scales_even(sw));}}
#pragma unroll
for(int nt=0;nt<NT;++nt){if(nt==0||nt<ntr){
#pragma unroll
for(int r=0;r<RB;++r){if(FLAGS&4){acc[r][nt][0]+=__uint_as_float(pf[r][0]^b[kk][nt].x);acc[r][nt][1]+=__uint_as_float(pf[r][1]);acc[r][nt][2]+=__uint_as_float(pf[r][2]^b[kk][nt].y);acc[r][nt][3]+=__uint_as_float(pf[r][3]);}else{mma_bf16(acc[r][nt],pf[r],b[kk][nt].x,b[kk][nt].y);}}}}}}constexpr int PER=4*NT*RB;float*rk=red+(k&1)*(KSPLIT-1)*PER*32+lane;if(warp>0){
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int i=0;i<4;++i)rk[((warp-1)*PER+(r*NT+nt)*4+i)*32]=acc[r][nt][i];}consumers_sync();if(warp==0){
#pragma unroll
for(int w=0;w<KSPLIT-1;++w)
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int i=0;i<4;++i)acc[r][nt][i]+=rk[(w*PER+(r*NT+nt)*4+i)*32];}if(FLAGS&1024)consumers_sync();if(warp>0)continue;const int r0=un.r0,m=un.m;const float sc=p.gs[p.local_start+un.e]*SCALE_POST;
#pragma unroll
for(int r=0;r<RB;++r){const int rb=un.rg*RB+r;
#pragma unroll
for(int nt=0;nt<NT;++nt){const int n=nt*8+2*t4;if(GATED){bf16*out=reinterpret_cast<bf16*>(p.out)+rb*8+g;if(n<m){const float gate=acc[r][nt][0]*sc;out[(size_t)(r0+n)*p.out_ld]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][2]*sc));}if(n+1<m){const float gate=acc[r][nt][1]*sc;out[(size_t)(r0+n+1)*p.out_ld]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][3]*sc));}}else{float*out=reinterpret_cast<float*>(p.out)+rb*16+g;if(n<m){out[(size_t)(r0+n)*p.out_ld]=acc[r][nt][0]*sc;out[(size_t)(r0+n)*p.out_ld+8]=acc[r][nt][2]*sc;}if(n+1<m){out[(size_t)(r0+n+1)*p.out_ld]=acc[r][nt][1]*sc;out[(size_t)(r0+n+1)*p.out_ld+8]=acc[r][nt][3]*sc;}}}}}}__global__ void __launch_bounds__(1024)route_kernel(const int*ids,const float*tw,int n_slots,int local_start,int n_local,int bn,int tiles1,int tiles2,int*meta,int*route_token,float*route_w,int*slot_route){__shared__ int cnt[MAX_LOCAL],cursor[MAX_LOCAL];const int tid=threadIdx.x;for(int e=tid;e<n_local;e+=blockDim.x)cnt[e]=0;__syncthreads();for(int i=tid;i<n_slots;i+=blockDim.x){const int e=ids[i]-local_start;if(e>=0&&e<n_local)atomicAdd(&cnt[e],1);}__syncthreads();int*expert_off=meta;int*item1=meta+(n_local+1);int*item2=meta+2*(n_local+1);int*nchunks=meta+3*(n_local+1);if(tid==0){int r=0,a=0,b=0;for(int e=0;e<n_local;++e){const int nc=(cnt[e]+bn-1)/bn;expert_off[e]=r;item1[e]=a;item2[e]=b;nchunks[e]=nc;cursor[e]=r;r+=cnt[e];a+=nc*tiles1;b+=nc*tiles2;}expert_off[n_local]=r;item1[n_local]=a;item2[n_local]=b;}__syncthreads();for(int i=tid;i<n_slots;i+=blockDim.x){const int e=ids[i]-local_start;int r=-1;if(e>=0&&e<n_local){r=atomicAdd(&cursor[e],1);route_token[r]=i/TOPK;route_w[r]=tw[i];}slot_route[i]=r;}}__global__ void __launch_bounds__(256)norm_sum_kernel(const float*y,const int*slot_route,const float*route_w,const bf16*norm_w,bf16*out,int H){__shared__ float red[8];const int t=blockIdx.x,tid=threadIdx.x;constexpr int V=16;float w1[V],acc[V];
#pragma unroll
for(int i=0;i<V;++i){const int f=(i/4)*1024+tid*4+(i%4);w1[i]=1.f+__bfloat162float(norm_w[f]);acc[i]=0.f;}for(int j=0;j<TOPK;++j){const int r=slot_route[t*TOPK+j];if(r<0)continue;float z[V];float ss=0.f;
#pragma unroll
for(int i=0;i<V;i+=4){const float4 v=*reinterpret_cast<const float4*>(&y[(size_t)r*H+(i/4)*1024+tid*4]);z[i]=v.x*w1[i];z[i+1]=v.y*w1[i+1];z[i+2]=v.z*w1[i+2];z[i+3]=v.w*w1[i+3];ss+=z[i]*z[i]+z[i+1]*z[i+1]+z[i+2]*z[i+2]+z[i+3]*z[i+3];}
#pragma unroll
for(int o=16;o>0;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);if((tid&31)==0)red[tid>>5]=ss;__syncthreads();float tot=0.f;
#pragma unroll
for(int w=0;w<8;++w)tot+=red[w];__syncthreads();const float k=route_w[r]*rsqrtf(tot/H+1e-8f);
#pragma unroll
for(int i=0;i<V;++i)acc[i]+=k*z[i];}
#pragma unroll
for(int i=0;i<V;i+=4){bf162 a=__floats2bfloat162_rn(acc[i],acc[i+1]),b=__floats2bfloat162_rn(acc[i+2],acc[i+3]);uint2 v;v.x=*reinterpret_cast<uint32_t*>(&a);v.y=*reinterpret_cast<uint32_t*>(&b);*reinterpret_cast<uint2*>(&out[(size_t)t*H+(i/4)*1024+tid*4])=v;}}__global__ void unpack_kernel(const uint4*W,float scale,int rows,int K,float*out){const int idx=blockIdx.x*blockDim.x+threadIdx.x;const int n_ks=K/16;if(idx>=rows/16*n_ks*32)return;const int lane=idx&31,ks=(idx>>5)%n_ks,rb=(idx>>5)/n_ks;const int g=lane>>2,t4=lane&3;const uint4*blk=W+(((size_t)(rb/RB)*KG+ks/4)*RB+rb%RB)*BLK;const uint4 a4=blk[lane];const uint2 s2=reinterpret_cast<const uint2*>(blk+32)[g];const uint32_t aw[4]={a4.x,a4.y,a4.z,a4.w};const uint32_t sw=((ks&3)>>1)?s2.y:s2.x;uint32_t p[4];dequant_codes(aw[ks&3],p);scale_fragment(p,(ks&1)?scales_odd(sw):scales_even(sw));const int rows_of[4]={g,g+8,g,g+8},cols_of[4]={4*t4,4*t4,4*t4+2,4*t4+2};for(int i=0;i<4;++i){const bf162 v=*reinterpret_cast<bf162*>(&p[i]);const size_t o=(size_t)(rb*16+rows_of[i])*K+ks*16+cols_of[i];out[o]=__bfloat162float(v.x)*scale;out[o+1]=__bfloat162float(v.y)*scale;}}constexpr int STL_STEPS=4096,STL_CTAS=8,STL_W=16;DEV void stl_rec(int st,int i,uint32_t v){if(blockIdx.x<STL_CTAS&&st<STL_STEPS)g_dbgbuf[((size_t)blockIdx.x*STL_STEPS+st)*STL_W+i]=v;}DEV u64 gtime(){u64 t;asm volatile("mov.u64 %0, %globaltimer;":"=l"(t));return t;}DEV int ld_acquire(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");return v;}constexpr int F_LOCAL=32;constexpr int F_MAXSLOTS=4096;constexpr int F_SS=2*F_LOCAL+1;constexpr int F_SYNC_WORDS=F_SS+F_MAXSLOTS;constexpr int UNIT_BYTES=KG*RB*BLK*16;constexpr int GROUPS1=2*4096/(16*RB),GROUPS2=4096/(16*RB);struct FusedParams{const uint8_t*W13;const uint8_t*W2;const float*gs13;const float*gs2;const bf16*x;const int*ids;const float*tw;const bf16*norm_w;bf16*inter;float*z;bf16*out;int*sync;int M,local_start,n_local;uint32_t zero;uint32_t scale_or;int small_max;u64*trace;const uint8_t*W13n;const uint8_t*W2n;bf16*xr;CUtensorMap tm[2][3];bf16*xs;bf16*is;int r_alloc;};struct FRoutes{int wcnt[KSPLIT][F_LOCAL];int off[F_LOCAL+1];int nch[F_LOCAL];int it1[F_LOCAL+1];int it2[F_LOCAL+1];int bnch[F_LOCAL];int itb1[F_LOCAL+1];int itb2[F_LOCAL+1];};struct FUnit{int down,e,rg,r0,m;};template<int NT>DEV FUnit fused_unit(int u,const FRoutes&R,int n_local){FUnit r;const int u1=R.it1[n_local];r.down=u>=u1;const int*it=r.down?R.it2:R.it1;if(r.down)u-=u1;int lo=0,hi=n_local;while(hi-lo>1){const int mid=(lo+hi)>>1;if(it[mid]<=u)lo=mid;else hi=mid;}r.e=lo;const int li=u-it[lo],nc=R.nch[lo];r.rg=li/nc;r.r0=R.off[lo]+(li-r.rg*nc)*(8*NT);r.m=min(8*NT,R.off[lo+1]-r.r0);return r;}DEV void fused_count(const int*ids,int n_slots,int local_start,int n_local,FRoutes&R,uint8_t*s_e,short*slot_route){const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int4*ids4=reinterpret_cast<const int4*>(ids);
#pragma unroll 4
for(int q=tid;q<n_slots/4;q+=KSPLIT*32){const int4 v=ids4[q];const int e[4]={v.x-local_start,v.y-local_start,v.z-local_start,v.w-local_start};uint32_t packed=0;
#pragma unroll
for(int i=0;i<4;++i)packed|=(uint32_t)(e[i]>=0&&e[i]<n_local?e[i]:0xFF)<<(8*i);reinterpret_cast<uint32_t*>(s_e)[q]=packed;}R.wcnt[warp][lane]=0;consumers_sync();const int per=(((n_slots+KSPLIT-1)/KSPLIT)+31)/32*32;const int q0=warp*per,q1=min(q0+per,n_slots);for(int i0=q0;i0<q1;i0+=32){const int i=i0+lane;const int e=i<q1?s_e[i]:0xFF;const unsigned peers=__match_any_sync(0xffffffffu,e);if(e!=0xFF)slot_route[i]=(short)(R.wcnt[warp][e]+__popc(peers&((1u<<lane)-1)));__syncwarp();if(e!=0xFF&&lane==__ffs(peers)-1)R.wcnt[warp][e]+=__popc(peers);__syncwarp();}}constexpr int BIG_CHUNK=64;template<int NT>DEV void fused_offsets(int n_local,FRoutes&R,int small_max=1<<30,int tiles1b=0,int tiles2b=0){const int tid=threadIdx.x;if(tid<F_LOCAL){int c=0;
#pragma unroll
for(int w=0;w<KSPLIT;++w){const int v=R.wcnt[w][tid];R.wcnt[w][tid]=c;c+=v;}R.nch[tid]=c;}__syncthreads();if(tid<32){const int e=tid;const int cnt=e<n_local?R.nch[e]:0;const bool big=cnt>small_max;const int nc=big?0:(cnt+8*NT-1)/(8*NT);const int bc=big?(cnt+BIG_CHUNK-1)/BIG_CHUNK:0;const int own[5]={cnt,nc*GROUPS1,nc*GROUPS2,bc*tiles1b,bc*tiles2b};int v[5]={own[0],own[1],own[2],own[3],own[4]};
#pragma unroll
for(int o=1;o<32;o<<=1)
#pragma unroll
for(int k=0;k<5;++k){const int t=__shfl_up_sync(0xffffffffu,v[k],o);if(e>=o)v[k]+=t;}if(e<n_local){R.off[e]=v[0]-own[0];R.it1[e]=v[1]-own[1];R.it2[e]=v[2]-own[2];R.itb1[e]=v[3]-own[3];R.itb2[e]=v[4]-own[4];R.nch[e]=nc;R.bnch[e]=bc;}if(e==max(n_local-1,0)){const bool any=n_local>0;R.off[n_local]=any?v[0]:0;R.it1[n_local]=any?v[1]:0;R.it2[n_local]=any?v[2]:0;R.itb1[n_local]=any?v[3]:0;R.itb2[n_local]=any?v[4]:0;}}__syncthreads();}DEV void fused_list(int n_slots,FRoutes&R,const uint8_t*s_e,short*route_token,short*slot_route){const int per=(((n_slots+KSPLIT-1)/KSPLIT)+31)/32*32;for(int i=threadIdx.x;i<n_slots;i+=KSPLIT*32){const int e=s_e[i];int r=-1;if(e!=0xFF){const int w=(i>=per)+(i>=2*per)+(i>=3*per);r=R.off[e]+R.wcnt[w][e]+slot_route[i];route_token[r]=(short)(i/TOPK);}slot_route[i]=(short)r;}}DEV uint2 ld_cg(const uint2*p){uint2 r;asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];\n":"=r"(r.x),"=r"(r.y):"l"(p));return r;}DEV float4 ld_cg(const float4*p){float4 r;asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n":"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w):"l"(p));return r;}DEV float ld_cg(const float*p){float r;asm volatile("ld.global.cg.f32 %0, [%1];\n":"=f"(r):"l"(p));return r;}
DEV void wait_count(const int* p, int target) {
if((threadIdx.x&31)==0)while(ld_acquire(p)<target)__nanosleep(256);__syncwarp();}template<typename Target>DEV void norm_items(const FusedParams&p,const short*slot_route,const int*done2,const float*ss,Target target2){const int warp=threadIdx.x>>5,lane=threadIdx.x&31;if(warp==0)for(int e=lane;e<p.n_local;e+=32){const int t=target2(e);while(ld_acquire(&done2[e])<t)__nanosleep(256);}consumers_sync();for(int item=(int)blockIdx.x*KSPLIT+warp;item<p.M*8;item+=(int)gridDim.x*KSPLIT){const int t=item>>3;const float*zt=p.z+(item&7)*512+lane*4;float o[16];
#pragma unroll
for(int i=0;i<16;++i)o[i]=0.f;for(int j=0;j<TOPK;++j){const int r=slot_route[t*TOPK+j];if(r<0)continue;float4 v[4];
#pragma unroll
for(int i=0;i<4;++i)v[i]=ld_cg(reinterpret_cast<const float4*>(zt+(size_t)r*4096+128*i));const float kw=p.tw[t*TOPK+j]*rsqrtf(ld_cg(&ss[r])*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int i=0;i<4;++i){o[4*i]+=kw*v[i].x;o[4*i+1]+=kw*v[i].y;o[4*i+2]+=kw*v[i].z;o[4*i+3]+=kw*v[i].w;}}bf16*ot=p.out+(size_t)t*4096+(item&7)*512+lane*4;
#pragma unroll
for(int i=0;i<4;++i){bf162 a=__floats2bfloat162_rn(o[4*i],o[4*i+1]),b=__floats2bfloat162_rn(o[4*i+2],o[4*i+3]);uint2 w;w.x=*reinterpret_cast<uint32_t*>(&a);w.y=*reinterpret_cast<uint32_t*>(&b);*reinterpret_cast<uint2*>(ot+128*i)=w;}}}constexpr int UQ=4;constexpr int F_QUEUE=2*F_LOCAL+1+F_MAXSLOTS+2*F_LOCAL+1;constexpr int F_XR=F_QUEUE+1;template<int NT,int STAGES,int KPW=1>constexpr int fused_smem_fixed(){return STAGES*KPW*STEP_BYTES+2*KSPLIT*4*NT*RB*32*4+2*STAGES*8;}struct UnitQueue{int unit[UQ];uint64_t full[UQ],empty[UQ];int red_count[2];DEV void init(){for(int q=0;q<UQ;++q){mbar_init(&full[q],1);mbar_init(&empty[q],KSPLIT);}red_count[0]=red_count[1]=0;}DEV int publish(int k,int u,int n_units){const int q=k&(UQ-1);if(k>=UQ)mbar_wait_sleep(&empty[q],((k/UQ)-1)&1);unit[q]=u<n_units?u:-1;mbar_arrive(&full[q]);return unit[q];}DEV int put(int k,int*counter,int n_units){const int q=k&(UQ-1);if(k>=UQ)mbar_wait_sleep(&empty[q],((k/UQ)-1)&1);const int u=k==0?(int)blockIdx.x:(int)gridDim.x+atomicAdd(counter,1);unit[q]=u<n_units?u:-1;mbar_arrive(&full[q]);return unit[q];}DEV int take(int k){const int q=k&(UQ-1);mbar_wait(&full[q],(k/UQ)&1);const int u=unit[q];__syncwarp();if((threadIdx.x&31)==0)mbar_arrive(&empty[q]);return u;}};template<int A,int B>DEV bool reduce_last(float(&acc)[A][B][4],float*red,int*red_count,int k){constexpr int N=A*B*4;const int warp=threadIdx.x>>5,lane=threadIdx.x&31;float*rk=red+(k&1)*KSPLIT*N*32+lane;
#pragma unroll
for(int a=0;a<A;++a)
#pragma unroll
for(int b=0;b<B;++b)
#pragma unroll
for(int i=0;i<4;++i)rk[(warp*N+(a*B+b)*4+i)*32]=acc[a][b][i];__syncwarp();int before=0;if(lane==0){__threadfence_block();before=atomicAdd(&red_count[k&1],1);}before=__shfl_sync(0xffffffffu,before,0);if(before!=KSPLIT-1)return false;__threadfence_block();if(lane==0)red_count[k&1]=0;
#pragma unroll
for(int w=0;w<KSPLIT;++w)if(w!=warp)
#pragma unroll
for(int a=0;a<A;++a)
#pragma unroll
for(int b=0;b<B;++b)
#pragma unroll
for(int i=0;i<4;++i)acc[a][b][i]+=rk[(w*N+(a*B+b)*4+i)*32];return true;}DEV void signal_done(int*count){__syncwarp();if((threadIdx.x&31)==0){__threadfence();atomicAdd(count,1);}}template<int NT,int STAGES,int FLAGS=0,int MINB=4,int UNR=16,int KPW=1>__global__ void __launch_bounds__(160,MINB)moe_fused(const __grid_constant__ FusedParams p){constexpr int SB=KPW*STEP_BYTES,NS=GW/KPW;constexpr int PD=KPW==1?2:1;constexpr int NB=2*PD;static_assert(UNR%NB==0&&NS%UNR==0,"steps rotate through the activation buffers");extern __shared__ __align__(128)uint8_t smem8[];__shared__ FRoutes R;__shared__ UnitQueue Q;__shared__ int s_last;constexpr int PER=4*NT*RB;uint8_t*ring=smem8;float*red=reinterpret_cast<float*>(smem8+STAGES*SB);uint64_t*full=reinterpret_cast<uint64_t*>(red+2*KSPLIT*PER*32);uint64_t*empty=full+STAGES;
const int n_slots=p.M*TOPK;
short*route_token=reinterpret_cast<short*>(empty+STAGES);short*slot_route=route_token+n_slots;uint8_t*s_e=reinterpret_cast<uint8_t*>(slot_route+n_slots);int*done1=p.sync;int*done2=p.sync+F_LOCAL;float*ss=reinterpret_cast<float*>(p.sync+F_SS);const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t4=lane&3;const int G=gridDim.x;u64*tr=p.trace?p.trace+blockIdx.x*64:nullptr;if(tr&&threadIdx.x==0){tr[0]=gtime();tr[58]=clock64();}if(threadIdx.x==0){for(int s=0;s<STAGES;++s){mbar_init(&full[s],1);mbar_init(&empty[s],KSPLIT);}Q.init();
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
if(warp<KSPLIT)fused_count(p.ids,n_slots,p.local_start,p.n_local,R,s_e,slot_route);__syncthreads();fused_offsets<NT>(p.n_local,R,p.small_max);if(tr&&threadIdx.x==0)tr[1]=gtime();const int n_units=R.it1[p.n_local]+R.it2[p.n_local];if(warp==KSPLIT){if(lane==0){int st=0;for(int k=0;;++k){const int u=Q.put(k,&p.sync[F_QUEUE],n_units);if(u<0)break;const FUnit un=fused_unit<NT>(u,R,p.n_local);const uint8_t*base=un.down?p.W2+((size_t)(p.local_start+un.e)*GROUPS2+un.rg)*UNIT_BYTES:p.W13+((size_t)(p.local_start+un.e)*GROUPS1+un.rg)*UNIT_BYTES;for(int j=0;j<NS;++j,++st){const int slot=st%STAGES,round=st/STAGES;if(round>0)mbar_wait_sleep(&empty[slot],(round-1)&1);if(FLAGS&16){mbar_arrive(&full[slot]);}else{mbar_expect_tx(&full[slot],SB);tma_load(ring+slot*SB,base+(size_t)j*SB,SB,&full[slot]);}}}}__syncwarp();}else{fused_list(n_slots,R,s_e,route_token,slot_route);consumers_sync();u64 waited=0,down_mask=0;if(tr&&threadIdx.x==0)tr[2]=gtime();uint2 bb[NB][KPW][4][NT];
#pragma unroll
for(int q=0;q<NB;++q)
#pragma unroll
for(int h=0;h<KPW;++h)
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int nt=0;nt<NT;++nt)bb[q][h][kk][nt]=make_uint2(0u,0u);const uint32_t sor=p.scale_or;struct BRows{const uint2*p[NT];bool val[NT];};auto rows_of=[&](const FUnit&un){BRows br;
#pragma unroll
for(int nt=0;nt<NT;++nt){const int n=nt*8+g;br.val[nt]=n<un.m;const int row=br.val[nt]?(un.down?un.r0+n:route_token[un.r0+n]):0;br.p[nt]=reinterpret_cast<const uint2*>((un.down?p.inter:p.x)+(size_t)row*4096)+t4+16*KPW*warp;}return br;};auto load_b=[&](const BRows&br,int j,uint2(&b)[KPW][4][NT]){if(FLAGS&32)return;
#pragma unroll
for(int h=0;h<KPW;++h)
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int nt=0;nt<NT;++nt)if(br.val[nt])b[h][kk][nt]=ld_cg(br.p[nt]+16*(KSPLIT*KPW*j+h)+4*kk);};auto ready=[&](const FUnit&un){if(!un.down)return true;int ok=0;if(lane==0)ok=ld_acquire(&done1[un.e])>=R.it1[un.e+1]-R.it1[un.e];ok=__shfl_sync(0xffffffffu,ok,0);__syncwarp();return ok!=0;};int u=Q.take(0);bool primed=false;for(int k=0;u>=0;++k){const FUnit un=fused_unit<NT>(u,R,p.n_local);u64 t0=0;if(tr&&threadIdx.x==0)t0=gtime();if(un.down&&!primed)wait_count(&done1[un.e],R.it1[un.e+1]-R.it1[un.e]);if(tr&&threadIdx.x==0){const u64 t1=gtime();if(un.down){waited+=t1-t0;if(k<26)down_mask|=1ull<<k;}if(k<26)tr[4+2*k]=t1;}const int ntr=(un.m+7)>>3;const BRows br=rows_of(un);float acc[RB][NT][4];
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<NT;++nt)acc[r][nt][0]=acc[r][nt][1]=acc[r][nt][2]=acc[r][nt][3]=0.f;if(!primed)
#pragma unroll
for(int j=0;j<PD;++j)load_b(br,j,bb[j]);
#pragma unroll UNR
for(int j=0;j<NS;++j){if(j+PD<NS)load_b(br,j+PD,bb[(j+PD)%NB]);const int st=k*NS+j,slot=st%STAGES;mbar_wait_data(&full[slot],(st/STAGES)&1);const uint8_t*stage=ring+slot*SB+warp*KPW*RB*BLK*16;uint4 aa[KPW][RB];uint2 ss2[KPW][RB];
#pragma unroll
for(int h=0;h<KPW;++h)
#pragma unroll
for(int r=0;r<RB;++r){aa[h][r]=reinterpret_cast<const uint4*>(stage+(h*RB+r)*BLK*16)[lane];ss2[h][r]=reinterpret_cast<const uint2*>(stage+(h*RB+r)*BLK*16+512)[g];}{uint32_t dep=0;
#pragma unroll
for(int h=0;h<KPW;++h)
#pragma unroll
for(int r=0;r<RB;++r)dep^=aa[h][r].x^ss2[h][r].x;if(lane==0)mbar_arrive_after(&empty[slot],dep&p.zero);}
#pragma unroll
for(int h=0;h<KPW;++h){uint2(&b)[4][NT]=bb[j%NB][h];const uint4(&a)[RB]=aa[h];const uint2(&sc2)[RB]=ss2[h];
#pragma unroll
for(int kk=0;kk<4;++kk){uint32_t pf[RB][4];
#pragma unroll
for(int r=0;r<RB;++r){const uint32_t aw=kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w;const uint32_t sw=(kk>>1)?sc2[r].y:sc2[r].x;if(FLAGS&4){pf[r][0]=aw;pf[r][1]=aw^sw;pf[r][2]=aw+1;pf[r][3]=aw^(sw<<1);}else{dequant_codes(aw,pf[r]);scale_fragment(pf[r],(kk&1)?scales_odd(sw,sor):scales_even(sw,sor));}}
#pragma unroll
for(int nt=0;nt<NT;++nt)if(nt==0||nt<ntr)
#pragma unroll
for(int r=0;r<RB;++r){if(FLAGS&8){acc[r][nt][0]+=__uint_as_float(pf[r][0]^b[kk][nt].x);acc[r][nt][1]+=__uint_as_float(pf[r][1]);acc[r][nt][2]+=__uint_as_float(pf[r][2]^b[kk][nt].y);acc[r][nt][3]+=__uint_as_float(pf[r][3]);}else{mma_bf16(acc[r][nt],pf[r],b[kk][nt].x,b[kk][nt].y);}}}}}const int u_next=Q.take(k+1);primed=false;if(u_next>=0){const FUnit nx=fused_unit<NT>(u_next,R,p.n_local);if(ready(nx)){const BRows nb=rows_of(nx);
#pragma unroll
for(int j=0;j<PD;++j)load_b(nb,j,bb[j]);primed=true;}}if(reduce_last(acc,red,Q.red_count,k)){const int r0=un.r0,m=un.m;if(!un.down){const float sc=p.gs13[p.local_start+un.e]*SCALE_POST;
#pragma unroll
for(int r=0;r<RB;++r){bf16*o=p.inter+(un.rg*RB+r)*8+g;
#pragma unroll
for(int nt=0;nt<NT;++nt){const int n=nt*8+2*t4;if(n<m){const float gate=acc[r][nt][0]*sc;o[(size_t)(r0+n)*4096]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][2]*sc));}if(n+1<m){const float gate=acc[r][nt][1]*sc;o[(size_t)(r0+n+1)*4096]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][3]*sc));}}}}else{const float sc=p.gs2[p.local_start+un.e]*SCALE_POST;float sq[NT][2];
#pragma unroll
for(int nt=0;nt<NT;++nt)sq[nt][0]=sq[nt][1]=0.f;
#pragma unroll
for(int r=0;r<RB;++r){const int h=(un.rg*RB+r)*16+g;const float wl=sc*(1.f+__bfloat162float(p.norm_w[h])),wh=sc*(1.f+__bfloat162float(p.norm_w[h+8]));float*o=p.z+h;
#pragma unroll
for(int nt=0;nt<NT;++nt){const int n=nt*8+2*t4;const float z00=acc[r][nt][0]*wl,z01=acc[r][nt][1]*wl,z10=acc[r][nt][2]*wh,z11=acc[r][nt][3]*wh;if(n<m){o[(size_t)(r0+n)*4096]=z00;o[(size_t)(r0+n)*4096+8]=z10;sq[nt][0]+=z00*z00+z10*z10;}if(n+1<m){o[(size_t)(r0+n+1)*4096]=z01;o[(size_t)(r0+n+1)*4096+8]=z11;sq[nt][1]+=z01*z01+z11*z11;}}}
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int b=0;b<2;++b){float v=sq[nt][b];v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,16);const int n=nt*8+2*t4+b;if(g==0&&n<m)atomicAdd(&ss[r0+n],v);}}signal_done(un.down?&done2[un.e]:&done1[un.e]);}if(tr&&threadIdx.x==0&&k<26)tr[5+2*k]=gtime();u=u_next;}if(tr&&threadIdx.x==0){tr[3]=waited;tr[60]=down_mask;tr[61]=gtime();}norm_items(p,slot_route,done2,ss,[&](int e){return R.it2[e+1]-R.it2[e];});if(tr&&threadIdx.x==0)tr[62]=gtime();}__syncthreads();if(threadIdx.x==0){if(tr){tr[59]=clock64();tr[63]=gtime();}__threadfence();s_last=atomicAdd(&p.sync[2*F_LOCAL],1)==G-1;}__syncthreads();if(s_last){__threadfence();for(int i=threadIdx.x;i<2*F_LOCAL;i+=blockDim.x)p.sync[i]=0;for(int i=threadIdx.x;i<R.off[p.n_local];i+=blockDim.x)ss[i]=0.f;if(threadIdx.x==0){p.sync[2*F_LOCAL]=0;p.sync[F_QUEUE]=0;}}}constexpr int B_ROW=160;constexpr int F_BIG=F_SYNC_WORDS;constexpr int F_SYNC_ALL=F_BIG+2*F_LOCAL+1;template<int RBW>constexpr int big_stage(){return KSPLIT*RBW*BLK*16+BIG_CHUNK*B_ROW;}template<int RBW,int STAGES>constexpr int big_smem_fixed(){return STAGES*big_stage<RBW>()+2*STAGES*8;}struct BUnit{int down,e,tile,r0,m;};DEV BUnit big_unit(int u,const FRoutes&R,int n_local){BUnit r;const int u1=R.itb1[n_local];r.down=u>=u1;const int*it=r.down?R.itb2:R.itb1;if(r.down)u-=u1;int lo=0,hi=n_local;while(hi-lo>1){const int mid=(lo+hi)>>1;if(it[mid]<=u)lo=mid;else hi=mid;}r.e=lo;const int li=u-it[lo],bc=R.bnch[lo];r.tile=li/bc;r.r0=R.off[lo]+(li-r.tile*bc)*BIG_CHUNK;r.m=min(BIG_CHUNK,R.off[lo+1]-r.r0);return r;}template<int RBW,int STAGES,int MINB=3>__global__ void __launch_bounds__(160,MINB)moe_big(const __grid_constant__ FusedParams p){constexpr int TILE=KSPLIT*RBW*16;constexpr int GPT=TILE/(16*RB);constexpr int TILES1=2*4096/TILE,TILES2=4096/TILE;constexpr int A_BYTES=KSPLIT*RBW*BLK*16,STAGE=big_stage<RBW>();constexpr int NTB=BIG_CHUNK/8;extern __shared__ __align__(128)uint8_t smem8[];__shared__ FRoutes R;__shared__ int s_last;uint8_t*ring=smem8;uint64_t*full=reinterpret_cast<uint64_t*>(smem8+STAGES*STAGE);uint64_t*empty=full+STAGES;
const int n_slots=p.M*TOPK;
short*route_token=reinterpret_cast<short*>(empty+STAGES);short*slot_route=route_token+n_slots;uint8_t*s_e=reinterpret_cast<uint8_t*>(slot_route+n_slots);int*done1=p.sync+F_BIG;int*done2=done1+F_LOCAL;float*ss=reinterpret_cast<float*>(p.sync+F_SS);const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t4=lane&3;const int G=gridDim.x;u64*tr=p.trace?p.trace+(4096+blockIdx.x)*64:nullptr;if(tr&&threadIdx.x==0){tr[0]=gtime();tr[58]=clock64();}if(threadIdx.x==0){for(int s=0;s<STAGES;++s){mbar_init(&full[s],1);mbar_init(&empty[s],KSPLIT);}
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
if(warp<KSPLIT)fused_count(p.ids,n_slots,p.local_start,p.n_local,R,s_e,slot_route);__syncthreads();fused_offsets<1>(p.n_local,R,p.small_max,TILES1,TILES2);if(warp<KSPLIT)fused_list(n_slots,R,s_e,route_token,slot_route);__syncthreads();if(tr&&threadIdx.x==0)tr[1]=tr[2]=gtime();u64 down_mask=0;const int n_units=R.itb1[p.n_local]+R.itb2[p.n_local];const int my_units=n_units>(int)blockIdx.x?(n_units-(int)blockIdx.x+G-1)/G:0;if(warp==KSPLIT){for(int k=0;k<my_units;++k){const BUnit un=big_unit((int)blockIdx.x+k*G,R,p.n_local);if(un.down){if(lane==0){const int target=(R.itb1[un.e+1]-R.itb1[un.e])*KSPLIT;while(ld_acquire(&done1[un.e])<target)__nanosleep(128);asm volatile("fence.proxy.async.global;\n":::"memory");}__syncwarp();}const uint8_t*wsrc=un.down?p.W2+((size_t)(p.local_start+un.e)*GROUPS2+un.tile*GPT)*UNIT_BYTES:p.W13+((size_t)(p.local_start+un.e)*GROUPS1+un.tile*GPT)*UNIT_BYTES;const uint8_t*bsrc[2];
#pragma unroll
for(int h=0;h<2;++h){const int n=lane+32*h;bsrc[h]=n<un.m?(un.down?reinterpret_cast<const uint8_t*>(p.inter+(size_t)(un.r0+n)*4096):reinterpret_cast<const uint8_t*>(p.x+(size_t)route_token[un.r0+n]*4096)):nullptr;}for(int j=0;j<KG;++j){const int st=k*KG+j,slot=st%STAGES,round=st/STAGES;if(lane==0){if(round>0)mbar_wait_sleep(&empty[slot],(round-1)&1);mbar_expect_tx(&full[slot],A_BYTES+un.m*128);}__syncwarp();uint8_t*stage=ring+slot*STAGE;if(lane<GPT)tma_load(stage+lane*(RB*BLK*16),wsrc+(size_t)lane*UNIT_BYTES+(size_t)j*(RB*BLK*16),RB*BLK*16,&full[slot]);
#pragma unroll
for(int h=0;h<2;++h)if(bsrc[h])tma_load(stage+A_BYTES+(lane+32*h)*B_ROW,bsrc[h]+j*128,128,&full[slot]);}}}else{const uint32_t sor=p.scale_or;for(int k=0;k<my_units;++k){const BUnit un=big_unit((int)blockIdx.x+k*G,R,p.n_local);if(tr&&threadIdx.x==0&&k<26){tr[4+2*k]=gtime();if(un.down)down_mask|=1ull<<k;}const int ntr=(un.m+7)>>3;float acc[RBW][NTB][4];
#pragma unroll
for(int r=0;r<RBW;++r)
#pragma unroll
for(int nt=0;nt<NTB;++nt)acc[r][nt][0]=acc[r][nt][1]=acc[r][nt][2]=acc[r][nt][3]=0.f;
#pragma unroll 2
for(int j=0;j<KG;++j){const int st=k*KG+j,slot=st%STAGES;mbar_wait(&full[slot],(st/STAGES)&1);const uint8_t*stage=ring+slot*STAGE;const uint8_t*wa=stage+warp*RBW*(BLK*16);const uint8_t*bs=stage+A_BYTES+g*B_ROW+t4*8;uint4 a[RBW];uint2 sc2[RBW];
#pragma unroll
for(int r=0;r<RBW;++r){a[r]=reinterpret_cast<const uint4*>(wa+r*(BLK*16))[lane];sc2[r]=reinterpret_cast<const uint2*>(wa+r*(BLK*16)+512)[g];}
#pragma unroll
for(int kk=0;kk<4;++kk){uint32_t pf[RBW][4];
#pragma unroll
for(int r=0;r<RBW;++r){const uint32_t aw=kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w;const uint32_t sw=(kk>>1)?sc2[r].y:sc2[r].x;dequant_codes(aw,pf[r]);scale_fragment(pf[r],(kk&1)?scales_odd(sw,sor):scales_even(sw,sor));}
#pragma unroll
for(int nt=0;nt<NTB;++nt)if(nt<ntr){const uint2 b=*reinterpret_cast<const uint2*>(bs+nt*8*B_ROW+kk*32);
#pragma unroll
for(int r=0;r<RBW;++r)mma_bf16(acc[r][nt],pf[r],b.x,b.y);}}asm volatile("fence.proxy.async.shared::cta;\n":::"memory");if(lane==0)mbar_arrive(&empty[slot]);}const int r0=un.r0,m=un.m;const int rb0=(un.tile*GPT)*RB+warp*RBW;if(!un.down){const float sc=p.gs13[p.local_start+un.e]*SCALE_POST;
#pragma unroll
for(int r=0;r<RBW;++r){bf16*o=p.inter+(rb0+r)*8+g;
#pragma unroll
for(int nt=0;nt<NTB;++nt){const int n=nt*8+2*t4;if(n<m){const float gate=acc[r][nt][0]*sc;o[(size_t)(r0+n)*4096]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][2]*sc));}if(n+1<m){const float gate=acc[r][nt][1]*sc;o[(size_t)(r0+n+1)*4096]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][3]*sc));}}}}else{const float sc=p.gs2[p.local_start+un.e]*SCALE_POST;float sq[NTB][2];
#pragma unroll
for(int nt=0;nt<NTB;++nt)sq[nt][0]=sq[nt][1]=0.f;
#pragma unroll
for(int r=0;r<RBW;++r){const int h=(rb0+r)*16+g;const float wl=sc*(1.f+__bfloat162float(p.norm_w[h])),wh=sc*(1.f+__bfloat162float(p.norm_w[h+8]));float*o=p.z+h;
#pragma unroll
for(int nt=0;nt<NTB;++nt){const int n=nt*8+2*t4;const float z00=acc[r][nt][0]*wl,z01=acc[r][nt][1]*wl,z10=acc[r][nt][2]*wh,z11=acc[r][nt][3]*wh;if(n<m){o[(size_t)(r0+n)*4096]=z00;o[(size_t)(r0+n)*4096+8]=z10;sq[nt][0]+=z00*z00+z10*z10;}if(n+1<m){o[(size_t)(r0+n+1)*4096]=z01;o[(size_t)(r0+n+1)*4096+8]=z11;sq[nt][1]+=z01*z01+z11*z11;}}}
#pragma unroll
for(int nt=0;nt<NTB;++nt)
#pragma unroll
for(int b=0;b<2;++b){float v=sq[nt][b];v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,16);const int n=nt*8+2*t4+b;if(g==0&&n<m)atomicAdd(&ss[r0+n],v);}}__threadfence();__syncwarp();if(lane==0)atomicAdd(un.down?&done2[un.e]:&done1[un.e],1);if(tr&&threadIdx.x==0&&k<26)tr[5+2*k]=gtime();}if(tr&&threadIdx.x==0){tr[60]=down_mask;tr[61]=tr[62]=gtime();}}__syncthreads();if(threadIdx.x==0){if(tr){tr[59]=clock64();tr[63]=gtime();}__threadfence();s_last=atomicAdd(&p.sync[F_BIG+2*F_LOCAL],1)==G-1;}__syncthreads();if(s_last){__threadfence();for(int i=threadIdx.x;i<2*F_LOCAL;i+=blockDim.x)p.sync[F_BIG+i]=0;if(threadIdx.x==0)p.sync[F_BIG+2*F_LOCAL]=0;}}constexpr int MIX_STAGE=STEP_BYTES+BIG_CHUNK*128;constexpr int BIG_B_BYTES=BIG_CHUNK*128;constexpr int HYB_M=32;constexpr int MIX_STAGE_WG=(BIG_B_BYTES+STEP_BYTES+1023)/1024*1024;template<int STAGES,int WG=0>constexpr int mix_smem_fixed(){return(WG?1024+STAGES*MIX_STAGE_WG:STAGES*MIX_STAGE)+2*KSPLIT*4*RB*32*4+2*STAGES*8;}DEV void mbar_arrive_cnt(uint64_t*bar,uint32_t n){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(bar)),"r"(n):"memory");}DEV void cp_async_arrive(uint64_t*bar){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(smem_u32(bar)):"memory");}struct MUnit{int kind;int e,rg,r0,m;};DEV MUnit mix_unit(int u,const FRoutes&R,int n_local){MUnit r;const int*it;const int nb1=R.itb1[n_local],ns1=R.it1[n_local],nb2=R.itb2[n_local];if(u<nb1){r.kind=2;it=R.itb1;}else if(u<nb1+ns1){r.kind=0;it=R.it1;u-=nb1;}else if(u<nb1+ns1+nb2){r.kind=3;it=R.itb2;u-=nb1+ns1;}else{r.kind=1;it=R.it2;u-=nb1+ns1+nb2;}int lo=0,hi=n_local;while(hi-lo>1){const int mid=(lo+hi)>>1;if(it[mid]<=u)lo=mid;else hi=mid;}r.e=lo;const bool big=r.kind>=2;const int nc=big?R.bnch[lo]:R.nch[lo];const int chunk=big?(R.off[lo+1]-R.off[lo]+nc-1)/nc:8;const int li=u-it[lo];r.rg=li/nc;r.r0=R.off[lo]+(li-r.rg*nc)*chunk;r.m=min(chunk,R.off[lo+1]-r.r0);return r;}DEV void fence_proxy_async(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}DEV void fence_proxy_async_all(){asm volatile("fence.proxy.async;\n":::"memory");}DEV void mbar_arrive_if(uint64_t*bar,bool pred){asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"::"r"(smem_u32(bar)),"r"((uint32_t)pred):"memory");}DEV void pin(uint64_t&v){asm volatile("":"+l"(v));}DEV void pin(uint32_t(&v)[4]){asm volatile("":"+r"(v[0]),"+r"(v[1]),"+r"(v[2]),"+r"(v[3]));}DEV void pin(float(&v)[32]){
#pragma unroll
for(int i=0;i<32;i+=8)asm volatile("":"+f"(v[i]),"+f"(v[i+1]),"+f"(v[i+2]),"+f"(v[i+3]),"+f"(v[i+4]),"+f"(v[i+5]),"+f"(v[i+6]),"+f"(v[i+7])::"memory");}template<int N,int STAGES,bool TMA_B=false>DEV void big_wgmma_step(float(&acc)[RB][BIG_CHUNK/8][4],const uint8_t*ring,uint64_t*full,uint64_t*empty,int&st,uint32_t sor){const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2;float d[RB][32];
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int i=0;i<N/2;++i)d[r][i]=0.f;int prev=-1;
#pragma unroll
for(int r=0;r<RB;++r)pin(d[r]);for(int j=0;j<KG;++j,++st){const int slot=st%STAGES;mbar_wait(&full[slot],(st/STAGES)&1);if(!TMA_B)fence_proxy_async();const uint8_t*stage=ring+slot*MIX_STAGE_WG;const uint8_t*wa=stage+BIG_B_BYTES+warp*RB*(BLK*16);uint4 a[RB];uint2 sc2[RB];
#pragma unroll
for(int r=0;r<RB;++r){a[r]=reinterpret_cast<const uint4*>(wa+r*(BLK*16))[lane];sc2[r]=reinterpret_cast<const uint2*>(wa+r*(BLK*16)+512)[g];}const uint64_t desc=wg_desc(smem_u32(stage));wg_wait<0>();mbar_arrive_if(&empty[max(prev,0)],lane==0&&prev>=0);uint32_t pf[4][RB][4];
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int r=0;r<RB;++r){const uint32_t aw=kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w;const uint32_t sw=(kk>>1)?sc2[r].y:sc2[r].x;dequant_codes(aw,pf[kk][r]);scale_fragment(pf[kk][r],(kk&1)?scales_odd(sw,sor):scales_even(sw,sor));}uint64_t dk[4];
#pragma unroll
for(int kk=0;kk<4;++kk){dk[kk]=desc+2*kk;pin(dk[kk]);
#pragma unroll
for(int r=0;r<RB;++r)pin(pf[kk][r]);}wg_fence();
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int r=0;r<RB;++r)wgmma_rs<N>(d[r],pf[kk][r],dk[kk]);wg_commit();prev=slot;}wg_wait<0>();
#pragma unroll
for(int r=0;r<RB;++r)pin(d[r]);if(lane==0)mbar_arrive(&empty[prev]);
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<BIG_CHUNK/8;++nt)
#pragma unroll
for(int i=0;i<4;++i)acc[r][nt][i]=nt<N/8?d[r][4*nt+i]:0.f;}template<int N,int STAGES>__device__ __noinline__ int big_wgmma_call(float*acc,const uint8_t*ring,uint64_t*full,uint64_t*empty,int st,uint32_t sor){float a[RB][BIG_CHUNK/8][4];big_wgmma_step<N,STAGES>(a,ring,full,empty,st,sor);
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<BIG_CHUNK/8;++nt)
#pragma unroll
for(int i=0;i<4;++i)acc[(r*(BIG_CHUNK/8)+nt)*4+i]=a[r][nt][i];return st;}template<int N,int STAGES,int FLAGS=0>DEV void big_wgmma(float(&d)[RB][32],const uint8_t*ring,uint64_t*full,uint64_t*empty,int&st,uint32_t sor){const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2;uint32_t pa[2][RB][4];int prev=-1;
#pragma unroll
for(int r=0;r<RB;++r)pin(d[r]);for(int j=0;j<KG;++j,++st){const int slot=st%STAGES;if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,6,(uint32_t)clock64());mbar_wait(&full[slot],(st/STAGES)&1);if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,2,(uint32_t)clock64());if(!(FLAGS&32))fence_proxy_async();const uint8_t*stage=ring+slot*MIX_STAGE_WG;const uint8_t*wa=stage+BIG_B_BYTES+warp*RB*(BLK*16);uint4 a[RB];uint2 sc2[RB];
#pragma unroll
for(int r=0;r<RB;++r){a[r]=reinterpret_cast<const uint4*>(wa+r*(BLK*16))[lane];sc2[r]=reinterpret_cast<const uint2*>(wa+r*(BLK*16)+512)[g];}const uint64_t desc=wg_desc(smem_u32(stage));
#pragma unroll
for(int kk=0;kk<4;++kk){wg_wait<1>();if(kk==1){if(!(FLAGS&256))fence_proxy_async();mbar_arrive_if(&empty[max(prev,0)],lane==0&&prev>=0);if((FLAGS&512)&&threadIdx.x==0&&prev>=0)stl_rec(st-1,3,(uint32_t)clock64());}uint32_t(&pf)[RB][4]=pa[kk&1];
#pragma unroll
for(int r=0;r<RB;++r){const uint32_t aw=kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w;const uint32_t sw=(kk>>1)?sc2[r].y:sc2[r].x;if(FLAGS&4){pf[r][0]=aw;pf[r][1]=aw^sw;pf[r][2]=aw+1;pf[r][3]=aw^(sw<<1);}else{dequant_codes(aw,pf[r]);scale_fragment(pf[r],(kk&1)?scales_odd(sw,sor):scales_even(sw,sor));}}uint64_t dk=desc+2*kk;pin(dk);
#pragma unroll
for(int r=0;r<RB;++r)pin(pf[r]);wg_fence();
#pragma unroll
for(int r=0;r<RB;++r){if(FLAGS&8){d[r][0]+=__uint_as_float(pf[r][0]^pf[r][1]);d[r][1]+=__uint_as_float(pf[r][2]^pf[r][3]^(uint32_t)dk);}else{wgmma_rs<N>(d[r],pf[r],dk);}}wg_commit();}prev=slot;}wg_wait<0>();
#pragma unroll
for(int r=0;r<RB;++r)pin(d[r]);fence_proxy_async();if(lane==0)mbar_arrive(&empty[prev]);if((FLAGS&512)&&threadIdx.x==0)stl_rec(st-1,3,(uint32_t)clock64());}template<int NTR,int STAGES,int STAGE,int A_OFF,int B_OFF,int FLAGS>DEV void big_mma(float(&acc)[RB][BIG_CHUNK/8][4],const uint8_t*ring,uint64_t*full,uint64_t*empty,int&st,uint32_t sor){const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t4=lane&3;
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<BIG_CHUNK/8;++nt)acc[r][nt][0]=acc[r][nt][1]=acc[r][nt][2]=acc[r][nt][3]=0.f;
#pragma unroll 2
for(int j=0;j<KG;++j,++st){const int slot=st%STAGES;if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,6,(uint32_t)clock64());mbar_wait(&full[slot],(st/STAGES)&1);if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,2,(uint32_t)clock64());const uint8_t*stage=ring+slot*STAGE;const uint8_t*wa=stage+A_OFF+warp*RB*(BLK*16);const uint8_t*bs=stage+B_OFF+g*128+(t4&1)*8;uint4 a[RB];uint2 sc2[RB];
#pragma unroll
for(int r=0;r<RB;++r){a[r]=reinterpret_cast<const uint4*>(wa+r*(BLK*16))[lane];sc2[r]=reinterpret_cast<const uint2*>(wa+r*(BLK*16)+512)[g];}
#pragma unroll
for(int kk=0;kk<4;++kk){uint32_t pf[RB][4];
#pragma unroll
for(int r=0;r<RB;++r){const uint32_t aw=kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w;const uint32_t sw=(kk>>1)?sc2[r].y:sc2[r].x;if(FLAGS&4){pf[r][0]=aw;pf[r][1]=aw^sw;pf[r][2]=aw+1;pf[r][3]=aw^(sw<<1);}else{dequant_codes(aw,pf[r]);scale_fragment(pf[r],(kk&1)?scales_odd(sw,sor):scales_even(sw,sor));}}const int chunk=((2*kk+(t4>>1))^g)<<4;
#pragma unroll
for(int nt=0;nt<NTR;++nt){const uint2 b=*reinterpret_cast<const uint2*>(bs+nt*8*128+chunk);
#pragma unroll
for(int r=0;r<RB;++r){if(FLAGS&8){acc[r][nt][0]+=__uint_as_float(pf[r][0]^b.x);acc[r][nt][1]+=__uint_as_float(pf[r][1]);acc[r][nt][2]+=__uint_as_float(pf[r][2]^b.y);acc[r][nt][3]+=__uint_as_float(pf[r][3]);}else{mma_bf16(acc[r][nt],pf[r],b.x,b.y);}}}}if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,7,(uint32_t)clock64());if(!(FLAGS&1024))asm volatile("fence.proxy.async.shared::cta;\n":::"memory");if(lane==0)mbar_arrive(&empty[slot]);if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,3,(uint32_t)clock64());}}DEV void ldsm_x4(uint32_t(&d)[4],uint32_t addr){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]):"r"(addr));}template<int NTR,int STAGES,int STAGE,int A_OFF,int B_OFF,int FLAGS,int KPW=1>DEV void big_mma_nat(float(&acc)[RB][BIG_CHUNK/8][4],const uint8_t*ring,uint64_t*full,uint64_t*empty,int&st,uint32_t sor,uint32_t zero){static_assert(KPW==1||NTR<=2,"two k groups per step only for 16-row boxes");constexpr int AO=KPW==1?A_OFF:KPW*2048,BSTRIDE=KPW==1?0:2048;const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2;const uint32_t lrow=(lane&7)*128;const uint32_t lchunk[2]={(uint32_t)(((lane>>3)^(lane&7))<<4),(uint32_t)(((4+(lane>>3))^(lane&7))<<4)};
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<BIG_CHUNK/8;++nt)acc[r][nt][0]=acc[r][nt][1]=acc[r][nt][2]=acc[r][nt][3]=0.f;
#pragma unroll 2
for(int j=0;j<KG/KPW;++j,++st){const int slot=st%STAGES;if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,6,(uint32_t)clock64());mbar_wait(&full[slot],(st/STAGES)&1);if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,2,(uint32_t)clock64());const uint8_t*stage=ring+slot*STAGE;uint32_t dep=0;
#pragma unroll
for(int kp=0;kp<KPW;++kp){const uint8_t*wa=stage+AO+kp*STEP_BYTES+warp*RB*(BLK*16);const uint32_t bl=smem_u32(stage+(KPW==1?B_OFF:kp*BSTRIDE))+lrow;uint4 a[RB];uint2 sc2[RB];
#pragma unroll
for(int r=0;r<RB;++r){a[r]=reinterpret_cast<const uint4*>(wa+r*(BLK*16))[lane];sc2[r]=reinterpret_cast<const uint2*>(wa+r*(BLK*16)+512)[g];}
#pragma unroll
for(int r=0;r<RB;++r)dep^=a[r].x^sc2[r].x;
#pragma unroll
for(int q=0;q<2;++q){uint32_t pf[2][RB][4];
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int r=0;r<RB;++r){const int kk=2*q+h;const uint32_t aw=kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w;const uint32_t sw=q?sc2[r].y:sc2[r].x;dequant_codes(aw,pf[h][r]);scale_fragment(pf[h][r],h?scales_odd(sw,sor):scales_even(sw,sor));}
#pragma unroll
for(int nt=0;nt<NTR;++nt){uint32_t b[4];ldsm_x4(b,bl+nt*8*128+lchunk[q]);dep^=b[0];
#pragma unroll
for(int r=0;r<RB;++r){mma_bf16(acc[r][nt],pf[0][r],b[0],b[1]);mma_bf16(acc[r][nt],pf[1][r],b[2],b[3]);}}}}if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,7,(uint32_t)clock64());if(lane==0)mbar_arrive_after(&empty[slot],dep&zero);if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,3,(uint32_t)clock64());}}template<int STAGES,int MINB=3,int FLAGS=0,int WG=0,int PF=0>__global__ void __launch_bounds__(160,MINB)moe_mix(const __grid_constant__ FusedParams p){constexpr int NT=1,PER=4*NT*RB,NTB=BIG_CHUNK/8;constexpr int TILE=KSPLIT*RB*16,GPT=TILE/(16*RB);constexpr int TILES1=2*4096/TILE,TILES2=4096/TILE;constexpr int STAGE=WG?MIX_STAGE_WG:MIX_STAGE;constexpr int A_OFF=WG?BIG_B_BYTES:0,B_OFF=WG?0:STEP_BYTES;constexpr int SKPW=(WG>=9&&!(FLAGS&32768))?2:1;constexpr bool BK2=WG>=9&&(FLAGS&262144);extern __shared__ __align__(128)uint8_t smem8[];__shared__ FRoutes R;__shared__ UnitQueue Q;__shared__ int s_last;uint8_t*ring=WG?smem8+((1024u-(smem_u32(smem8)&1023u))&1023u):smem8;float*red=reinterpret_cast<float*>(ring+STAGES*STAGE);uint64_t*full=reinterpret_cast<uint64_t*>(red+2*KSPLIT*PER*32);uint64_t*empty=full+STAGES;
const int n_slots=p.M*TOPK;
short*route_token=reinterpret_cast<short*>(empty+STAGES);short*slot_route=route_token+n_slots;uint8_t*s_e=reinterpret_cast<uint8_t*>(slot_route+n_slots);int*done1=p.sync;int*done2=p.sync+F_LOCAL;float*ss=reinterpret_cast<float*>(p.sync+F_SS);const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t4=lane&3;const int G=gridDim.x;u64*tr=p.trace?p.trace+blockIdx.x*64:nullptr;if(tr&&threadIdx.x==0){tr[0]=gtime();tr[58]=clock64();}if(threadIdx.x==0){for(int s=0;s<STAGES;++s){mbar_init(&full[s],WG>=9&&!(FLAGS&6144)?1:1+32);mbar_init(&empty[s],KSPLIT);}Q.init();
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
if(warp<KSPLIT)fused_count(p.ids,n_slots,p.local_start,p.n_local,R,s_e,slot_route);__syncthreads();if(tr&&threadIdx.x==0)tr[1]=gtime();fused_offsets<NT>(p.n_local,R,p.small_max,TILES1,TILES2);if(warp<KSPLIT)fused_list(n_slots,R,s_e,route_token,slot_route);__syncthreads();if(tr&&threadIdx.x==0)tr[2]=gtime();const int n_units=R.itb1[p.n_local]+R.it1[p.n_local]+R.itb2[p.n_local]+R.it2[p.n_local];auto target1=[&](int e){return R.it1[e+1]-R.it1[e]+KSPLIT*(R.itb1[e+1]-R.itb1[e]);};auto target2=[&](int e){return R.it2[e+1]-R.it2[e]+KSPLIT*(R.itb2[e+1]-R.itb2[e]);};if(warp==KSPLIT){int st=0;constexpr bool EARLY_CLAIM=WG>=9&&!(FLAGS&65536);int claimed=(int)blockIdx.x;for(int k=0;;++k){int u=0;if(lane==0)u=EARLY_CLAIM?Q.publish(k,claimed,n_units):Q.put(k,&p.sync[F_QUEUE],n_units);u=__shfl_sync(0xffffffffu,u,0);if(u<0)break;const MUnit un=mix_unit(u,R,p.n_local);const bool big=un.kind>=2,down=un.kind&1;if(un.kind==3){if(lane==0){const int t=target1(un.e);while(ld_acquire(&done1[un.e])<t)__nanosleep(128);if(WG>=9)fence_proxy_async_all();}__syncwarp();}if(WG>=9&&big&&!down){if(lane==0){while(ld_acquire(&p.sync[F_XR])<G)__nanosleep(64);fence_proxy_async_all();}__syncwarp();}const bool wgu=big&&(WG==7?un.m>HYB_M:WG!=0);const uint8_t*W=down?(wgu?p.W2n:p.W2)+(size_t)(p.local_start+un.e)*GROUPS2*UNIT_BYTES:(wgu?p.W13n:p.W13)+(size_t)(p.local_start+un.e)*GROUPS1*UNIT_BYTES;const uint8_t*bbase=down?reinterpret_cast<const uint8_t*>(p.inter):reinterpret_cast<const uint8_t*>(p.x);const uint8_t*bsrc[NTB*2];int nv=0;uint32_t bdst[2]={0u,0u};const int bi=un.m<=16?0:un.m<=32?1:2;const CUtensorMap*bmap=&p.tm[down?1:0][bi];const int bbytes=(16<<bi)*128;const bool tma_b=big&&WG>=9&&!(down?(FLAGS&4096):(FLAGS&2048));if(big&&!tma_b){const int c=lane&7,r8=lane>>3;nv=un.m>r8?(un.m-r8+3)>>2:0;
#pragma unroll
for(int i=0;i<NTB*2;++i){const int n=r8+4*i;const int row=i<nv?(down?un.r0+n:route_token[un.r0+n]):0;bsrc[i]=bbase+(size_t)row*8192+c*16;}bdst[0]=B_OFF+r8*128+((c^r8)<<4);bdst[1]=B_OFF+r8*128+((c^(r8+4))<<4);}const bool bk2=BK2&&big&&un.m<=16;const int nsteps=big?(bk2?KG/2:KG):GW/SKPW;auto prefetch_step=[&](int j){if(!big){if(lane==0)prefetch_l2(W+(size_t)un.rg*UNIT_BYTES+(size_t)j*STEP_BYTES,STEP_BYTES);}else if(lane<GPT){prefetch_l2(W+(size_t)(un.rg*GPT+lane)*UNIT_BYTES+(size_t)j*(RB*BLK*16),RB*BLK*16);}};if(PF>0)for(int j=1;j<PF&&j<nsteps;++j)prefetch_step(j);for(int j=0;j<nsteps;++j,++st){const int slot=st%STAGES,round=st/STAGES;uint8_t*stage=ring+slot*STAGE;if(EARLY_CLAIM&&lane==0&&j==max(nsteps-4,0))claimed=(int)gridDim.x+atomicAdd(&p.sync[F_QUEUE],1);if(PF>0&&j+PF<nsteps)prefetch_step(j+PF);const bool no_w=big&&(FLAGS&128);if(WG>=9){if(lane==0){if(FLAGS&512)stl_rec(st,0,(uint32_t)clock64());if(round>0){if(FLAGS&131072)mbar_wait(&empty[slot],(round-1)&1);else mbar_wait_sleep(&empty[slot],(round-1)&1);}if(FLAGS&512)stl_rec(st,5,(uint32_t)clock64());mbar_expect_tx(&full[slot],bk2?2*(STEP_BYTES+2048):big?STEP_BYTES+(tma_b?bbytes:0):SKPW*STEP_BYTES);if(!big){tma_load(stage,W+(size_t)un.rg*UNIT_BYTES+(size_t)j*SKPW*STEP_BYTES,SKPW*STEP_BYTES,&full[slot]);}else if(bk2){tma_load(stage+2*2048,W+(size_t)(un.rg*KG+2*j)*STEP_BYTES,2*STEP_BYTES,&full[slot]);tma_load_2d(stage,bmap,2*j*64,un.r0,&full[slot]);tma_load_2d(stage+2048,bmap,(2*j+1)*64,un.r0,&full[slot]);}else{tma_load(stage+A_OFF,W+(size_t)(un.rg*KG+j)*STEP_BYTES,STEP_BYTES,&full[slot]);if(tma_b)tma_load_2d(stage+B_OFF,bmap,j*64,un.r0,&full[slot]);}if(FLAGS&512){stl_rec(st,1,(uint32_t)clock64());stl_rec(st,4,(uint32_t)(un.kind|(un.m<<8)|(j<<16)));}}if(FLAGS&6144){__syncwarp();if(big&&!tma_b){
#pragma unroll
for(int i=0;i<NTB*2;++i)if(i<nv)cp_async16(stage+bdst[i&1]+512*i,bsrc[i]+j*128);}cp_async_arrive(&full[slot]);}continue;}if(WG==8){if((FLAGS&512)&&lane==0)stl_rec(st,0,(uint32_t)clock64());if(round>0)mbar_wait_sleep(&empty[slot],(round-1)&1);if((FLAGS&512)&&lane==0)stl_rec(st,5,(uint32_t)clock64());if(lane==0){if(no_w)mbar_arrive(&full[slot]);else mbar_expect_tx(&full[slot],STEP_BYTES);}if((FLAGS&512)&&lane==0)stl_rec(st,8,(uint32_t)clock64());if((FLAGS&512)&&lane==0)stl_rec(st,9,(uint32_t)clock64());}else{if(lane==0){if(FLAGS&512)stl_rec(st,0,(uint32_t)clock64());if(round>0)mbar_wait_sleep(&empty[slot],(round-1)&1);if(FLAGS&512)stl_rec(st,5,(uint32_t)clock64());if(no_w)mbar_arrive(&full[slot]);else mbar_expect_tx(&full[slot],STEP_BYTES);if(FLAGS&512)stl_rec(st,8,(uint32_t)clock64());}__syncwarp();if((FLAGS&512)&&lane==0)stl_rec(st,9,(uint32_t)clock64());}if(!big){if(lane==0)tma_load(stage,W+(size_t)un.rg*UNIT_BYTES+(size_t)j*STEP_BYTES,STEP_BYTES,&full[slot]);}else{if(wgu){if(lane==0&&!no_w)tma_load(stage+A_OFF,W+(size_t)(un.rg*KG+j)*STEP_BYTES,STEP_BYTES,&full[slot]);}else if(lane<GPT&&!no_w){tma_load(stage+A_OFF+lane*(RB*BLK*16),W+(size_t)(un.rg*GPT+lane)*UNIT_BYTES+(size_t)j*(RB*BLK*16),RB*BLK*16,&full[slot]);}if((FLAGS&512)&&lane==0)stl_rec(st,10,(uint32_t)clock64());
#pragma unroll
for(int i=0;i<NTB*2;++i)if(i<nv&&!(FLAGS&64))cp_async16(stage+bdst[i&1]+512*i,bsrc[i]+j*128);}if((FLAGS&512)&&lane==0)stl_rec(st,11,(uint32_t)clock64());if(WG==8&&!big){if(lane==0)mbar_arrive_cnt(&full[slot],32);}else{cp_async_arrive(&full[slot]);}if((FLAGS&512)&&lane==0){stl_rec(st,1,(uint32_t)clock64());stl_rec(st,4,(uint32_t)(un.kind|(un.m<<8)|(j<<16)));}}}__syncwarp();}else{if(WG>=9){
const int nr=R.off[p.n_local];
for(int r=blockIdx.x;r<nr;r+=G){const uint4*src=reinterpret_cast<const uint4*>(p.x+(size_t)route_token[r]*4096);uint4*dst=reinterpret_cast<uint4*>(p.xr+(size_t)r*4096);for(int i=threadIdx.x;i<512;i+=KSPLIT*32)dst[i]=src[i];}fence_proxy_async_all();consumers_sync();if(threadIdx.x==0){__threadfence();atomicAdd(&p.sync[F_XR],1);}}const uint32_t sor=p.scale_or;u64 down_mask=0,big_mask=0,waited=0;int st=0;for(int k=0;;++k){const int u=Q.take(k);if(u<0)break;const MUnit un=mix_unit(u,R,p.n_local);if(un.kind>=2&&k<26)big_mask|=1ull<<k;const bool down=un.kind&1;u64 t0=0;if(tr&&threadIdx.x==0)t0=gtime();if(un.kind==1)wait_count(&done1[un.e],target1(un.e));if(tr&&threadIdx.x==0&&k<26){const u64 t1=gtime();if(down)down_mask|=1ull<<k;if(un.kind==1)waited+=t1-t0;tr[4+2*k]=t1;}if(un.kind<2){const int n=g;const bool bval=n<un.m;const int row=bval?(down?un.r0+n:route_token[un.r0+n]):0;const uint2*Bp=reinterpret_cast<const uint2*>((down?p.inter:p.x)+(size_t)row*4096)+t4+16*SKPW*warp;float acc[RB][4]={};constexpr int SPD=(FLAGS&16384)?3:(FLAGS&8192)?2:1,NB=SPD==1?2:4;constexpr int SSTEPS=GW/SKPW;uint2 bb[NB][SKPW][4];
#pragma unroll
for(int q=0;q<NB;++q)
#pragma unroll
for(int h=0;h<SKPW;++h)
#pragma unroll
for(int kk=0;kk<4;++kk)bb[q][h][kk]=make_uint2(0u,0u);auto load_b=[&](int j,uint2(&b)[SKPW][4]){
#pragma unroll
for(int h=0;h<SKPW;++h)
#pragma unroll
for(int kk=0;kk<4;++kk)if(bval)b[h][kk]=ld_cg(Bp+16*(KSPLIT*SKPW*j+h)+4*kk);};
#pragma unroll
for(int q=0;q<SPD;++q)load_b(q,bb[q]);
#pragma unroll NB
for(int j=0;j<SSTEPS;++j,++st){uint2(&b)[SKPW][4]=bb[j%NB];if(j+SPD<SSTEPS)load_b(j+SPD,bb[(j+SPD)%NB]);const int slot=st%STAGES;if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,6,(uint32_t)clock64());mbar_wait(&full[slot],(st/STAGES)&1);if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,2,(uint32_t)clock64());const uint8_t*stage=ring+slot*STAGE+SKPW*warp*RB*BLK*16;uint4 a[SKPW][RB];uint2 sc2[SKPW][RB];
#pragma unroll
for(int h=0;h<SKPW;++h)
#pragma unroll
for(int r=0;r<RB;++r){a[h][r]=reinterpret_cast<const uint4*>(stage+(h*RB+r)*BLK*16)[lane];sc2[h][r]=reinterpret_cast<const uint2*>(stage+(h*RB+r)*BLK*16+512)[g];}{uint32_t dep=0;
#pragma unroll
for(int h=0;h<SKPW;++h)
#pragma unroll
for(int r=0;r<RB;++r)dep^=a[h][r].x^sc2[h][r].x;if(lane==0)mbar_arrive_after(&empty[slot],dep&p.zero);if((FLAGS&512)&&threadIdx.x==0)stl_rec(st,3,(uint32_t)clock64());}
#pragma unroll
for(int h=0;h<SKPW;++h)
#pragma unroll
for(int kk=0;kk<4;++kk){uint32_t pf[RB][4];
#pragma unroll
for(int r=0;r<RB;++r){const uint32_t aw=kk==0?a[h][r].x:kk==1?a[h][r].y:kk==2?a[h][r].z:a[h][r].w;const uint32_t sw=(kk>>1)?sc2[h][r].y:sc2[h][r].x;if(FLAGS&4){pf[r][0]=aw;pf[r][1]=aw^sw;pf[r][2]=aw+1;pf[r][3]=aw^(sw<<1);}else{dequant_codes(aw,pf[r]);scale_fragment(pf[r],(kk&1)?scales_odd(sw,sor):scales_even(sw,sor));}}
#pragma unroll
for(int r=0;r<RB;++r){if(FLAGS&8){acc[r][0]+=__uint_as_float(pf[r][0]^b[h][kk].x);acc[r][1]+=__uint_as_float(pf[r][1]);acc[r][2]+=__uint_as_float(pf[r][2]^b[h][kk].y);acc[r][3]+=__uint_as_float(pf[r][3]);}else{mma_bf16(acc[r],pf[r],b[h][kk].x,b[h][kk].y);}}}}float acc3[RB][1][4];
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int i=0;i<4;++i)acc3[r][0][i]=acc[r][i];if(!reduce_last(acc3,red,Q.red_count,k)){if(tr&&threadIdx.x==0&&k<26)tr[5+2*k]=gtime();continue;}
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int i=0;i<4;++i)acc[r][i]=acc3[r][0][i];const int r0=un.r0,m=un.m,nn=2*t4;if(!down){const float sc=p.gs13[p.local_start+un.e]*SCALE_POST;
#pragma unroll
for(int r=0;r<RB;++r){bf16*o=p.inter+(un.rg*RB+r)*8+g;if(nn<m){const float gate=acc[r][0]*sc;o[(size_t)(r0+nn)*4096]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][2]*sc));}if(nn+1<m){const float gate=acc[r][1]*sc;o[(size_t)(r0+nn+1)*4096]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][3]*sc));}}}else{const float sc=p.gs2[p.local_start+un.e]*SCALE_POST;float sq0=0.f,sq1=0.f;
#pragma unroll
for(int r=0;r<RB;++r){const int h=(un.rg*RB+r)*16+g;const float wl=sc*(1.f+__bfloat162float(p.norm_w[h])),wh=sc*(1.f+__bfloat162float(p.norm_w[h+8]));float*o=p.z+h;const float z00=acc[r][0]*wl,z01=acc[r][1]*wl,z10=acc[r][2]*wh,z11=acc[r][3]*wh;if(nn<m){o[(size_t)(r0+nn)*4096]=z00;o[(size_t)(r0+nn)*4096+8]=z10;sq0+=z00*z00+z10*z10;}if(nn+1<m){o[(size_t)(r0+nn+1)*4096]=z01;o[(size_t)(r0+nn+1)*4096+8]=z11;sq1+=z01*z01+z11*z11;}}
#pragma unroll
for(int o=4;o<32;o<<=1){sq0+=__shfl_xor_sync(0xffffffffu,sq0,o);sq1+=__shfl_xor_sync(0xffffffffu,sq1,o);}if(g==0&&nn<m)atomicAdd(&ss[r0+nn],sq0);if(g==0&&nn+1<m)atomicAdd(&ss[r0+nn+1],sq1);}signal_done(down?&done2[un.e]:&done1[un.e]);}else{const int ntr=(un.m+7)>>3;float acc[RB][NTB][4];if constexpr(WG>=2&&WG<=6){if(WG==3){big_wgmma_step<64,STAGES>(acc,ring,full,empty,st,sor);}else if(WG==4){if(un.m<=32)big_wgmma_step<32,STAGES>(acc,ring,full,empty,st,sor);else big_wgmma_step<64,STAGES>(acc,ring,full,empty,st,sor);}else if(WG==5){if(un.m<=16)big_wgmma_step<16,STAGES>(acc,ring,full,empty,st,sor);else big_wgmma_step<64,STAGES>(acc,ring,full,empty,st,sor);}else if(WG==6){float*af=&acc[0][0][0];switch((un.m+15)>>4){case 1:st=big_wgmma_call<16,STAGES>(af,ring,full,empty,st,sor);break;case 2:st=big_wgmma_call<32,STAGES>(af,ring,full,empty,st,sor);break;case 3:st=big_wgmma_call<48,STAGES>(af,ring,full,empty,st,sor);break;default:st=big_wgmma_call<64,STAGES>(af,ring,full,empty,st,sor);break;}}else{switch((un.m+15)>>4){case 1:big_wgmma_step<16,STAGES>(acc,ring,full,empty,st,sor);break;case 2:big_wgmma_step<32,STAGES>(acc,ring,full,empty,st,sor);break;case 3:big_wgmma_step<48,STAGES>(acc,ring,full,empty,st,sor);break;default:big_wgmma_step<64,STAGES>(acc,ring,full,empty,st,sor);break;}}}else if constexpr(WG==1){float d[RB][32];
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int i=0;i<32;++i)d[r][i]=0.f;{switch((un.m+15)>>4){case 1:big_wgmma<16,STAGES,FLAGS>(d,ring,full,empty,st,sor);break;case 2:big_wgmma<32,STAGES,FLAGS>(d,ring,full,empty,st,sor);break;case 3:big_wgmma<48,STAGES,FLAGS>(d,ring,full,empty,st,sor);break;default:big_wgmma<64,STAGES,FLAGS>(d,ring,full,empty,st,sor);break;}}
#pragma unroll
for(int r=0;r<RB;++r)
#pragma unroll
for(int nt=0;nt<NTB;++nt)
#pragma unroll
for(int i=0;i<4;++i)acc[r][nt][i]=d[r][4*nt+i];}else if(WG==7&&un.m>HYB_M){big_wgmma_step<64,STAGES>(acc,ring,full,empty,st,sor);}else if(WG==10&&un.m>HYB_M){big_wgmma_step<64,STAGES,true>(acc,ring,full,empty,st,sor);}else if(WG==8||WG>=9){if(BK2&&un.m<=16)big_mma_nat<2,STAGES,STAGE,A_OFF,B_OFF,FLAGS,2>(acc,ring,full,empty,st,sor,p.zero);else if(ntr<=2)big_mma_nat<2,STAGES,STAGE,A_OFF,B_OFF,FLAGS>(acc,ring,full,empty,st,sor,p.zero);else if(ntr<=4)big_mma_nat<4,STAGES,STAGE,A_OFF,B_OFF,FLAGS>(acc,ring,full,empty,st,sor,p.zero);else if(ntr<=6)big_mma_nat<6,STAGES,STAGE,A_OFF,B_OFF,FLAGS>(acc,ring,full,empty,st,sor,p.zero);else big_mma_nat<8,STAGES,STAGE,A_OFF,B_OFF,FLAGS>(acc,ring,full,empty,st,sor,p.zero);}else if(ntr<=2){big_mma<2,STAGES,STAGE,A_OFF,B_OFF,FLAGS>(acc,ring,full,empty,st,sor);}else if(ntr<=4){big_mma<4,STAGES,STAGE,A_OFF,B_OFF,FLAGS>(acc,ring,full,empty,st,sor);}else if(WG==7||ntr<=6){big_mma<6,STAGES,STAGE,A_OFF,B_OFF,FLAGS>(acc,ring,full,empty,st,sor);}else{big_mma<8,STAGES,STAGE,A_OFF,B_OFF,FLAGS>(acc,ring,full,empty,st,sor);}const int r0=un.r0,m=un.m;const int rb0=(un.rg*GPT+warp)*RB;if(!down){const float sc=p.gs13[p.local_start+un.e]*SCALE_POST;
#pragma unroll
for(int r=0;r<RB;++r){bf16*o=p.inter+(rb0+r)*8+g;
#pragma unroll
for(int nt=0;nt<NTB;++nt){const int n=nt*8+2*t4;if(n<m){const float gate=acc[r][nt][0]*sc;o[(size_t)(r0+n)*4096]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][2]*sc));}if(n+1<m){const float gate=acc[r][nt][1]*sc;o[(size_t)(r0+n+1)*4096]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(acc[r][nt][3]*sc));}}}}else{const float sc=p.gs2[p.local_start+un.e]*SCALE_POST;float sq[NTB][2];
#pragma unroll
for(int nt=0;nt<NTB;++nt)sq[nt][0]=sq[nt][1]=0.f;
#pragma unroll
for(int r=0;r<RB;++r){const int h=(rb0+r)*16+g;const float wl=sc*(1.f+__bfloat162float(p.norm_w[h])),wh=sc*(1.f+__bfloat162float(p.norm_w[h+8]));float*o=p.z+h;
#pragma unroll
for(int nt=0;nt<NTB;++nt){const int n=nt*8+2*t4;const float z00=acc[r][nt][0]*wl,z01=acc[r][nt][1]*wl,z10=acc[r][nt][2]*wh,z11=acc[r][nt][3]*wh;if(n<m){o[(size_t)(r0+n)*4096]=z00;o[(size_t)(r0+n)*4096+8]=z10;sq[nt][0]+=z00*z00+z10*z10;}if(n+1<m){o[(size_t)(r0+n+1)*4096]=z01;o[(size_t)(r0+n+1)*4096+8]=z11;sq[nt][1]+=z01*z01+z11*z11;}}}
#pragma unroll
for(int nt=0;nt<NTB;++nt)
#pragma unroll
for(int b=0;b<2;++b){float v=sq[nt][b];v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,16);const int n=nt*8+2*t4+b;if(g==0&&n<m)atomicAdd(&ss[r0+n],v);}}if(WG>=9&&!down)fence_proxy_async_all();signal_done(down?&done2[un.e]:&done1[un.e]);}if(tr&&threadIdx.x==0&&k<26)tr[5+2*k]=gtime();}if(tr&&threadIdx.x==0){tr[3]=waited;tr[57]=big_mask;tr[60]=down_mask;tr[61]=gtime();}norm_items(p,slot_route,done2,ss,target2);if(tr&&threadIdx.x==0)tr[62]=gtime();}__syncthreads();if(threadIdx.x==0){if(tr){tr[59]=clock64();tr[63]=gtime();}__threadfence();s_last=atomicAdd(&p.sync[2*F_LOCAL],1)==G-1;}__syncthreads();if(s_last){__threadfence();for(int i=threadIdx.x;i<2*F_LOCAL;i+=blockDim.x)p.sync[i]=0;for(int i=threadIdx.x;i<R.off[p.n_local];i+=blockDim.x)ss[i]=0.f;if(threadIdx.x==0){p.sync[2*F_LOCAL]=0;p.sync[F_QUEUE]=0;p.sync[F_XR]=0;}}}
#ifndef WG_CWG
#define WG_CWG 4
#endif
#ifndef WG_KPS
#define WG_KPS 2
#endif
#ifndef WG_NLIST
#define WG_NLIST 32,64,96,128
#endif
constexpr int wg_nlist[]={WG_NLIST};constexpr int WG_NPATHS=sizeof(wg_nlist)/sizeof(int);constexpr int WG_ROWS=256,WG_NMAX=wg_nlist[WG_NPATHS-1];constexpr int WG_RBW=4/WG_CWG;constexpr int WG_CW=4*WG_CWG;constexpr int WG_KG_A=2*STEP_BYTES;constexpr int WG_KG_B=WG_NMAX*128;constexpr int WG_STAGE=WG_KPS*(WG_KG_A+WG_KG_B);constexpr int WG_NSTEP=KG/WG_KPS;constexpr int WG_THREADS=WG_CWG==2?384:32*(WG_CW+1);constexpr int WG_CW0=WG_CWG==2?4:0;constexpr int WG_PW=WG_CWG==2?0:WG_CW;
#ifndef WG_PROD_RR
#define WG_PROD_RR 1
#endif
constexpr int WG_PW_N=(WG_CWG==2&&WG_PROD_RR)?4:1;constexpr int WG_TILES1=2*4096/WG_ROWS,WG_TILES2=4096/WG_ROWS;constexpr int WG_GATHER=F_QUEUE+1;constexpr int WG_PROD_REGS=56,WG_CONS_REGS=224;constexpr int WG_MAX_M=456;
#ifndef WG_GB
#define WG_GB 4
#endif
#ifndef WG_MAXNREG
#define WG_MAXNREG 96
#endif
template<int R>DEV void reg_dec(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n"::"n"(R));
#endif
}template<int R>DEV void reg_inc(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n"::"n"(R));
#endif
}DEV void fence_proxy_async_global(){asm volatile("fence.proxy.async.global;\n":::"memory");}template<int N>DEV void wgmma_n(float(&d)[N/2],const uint32_t(&a)[4],uint64_t desc);
@WGMMA_N@
template<int K>DEV void pin_f(float(&v)[K]){
#pragma unroll
for(int i=0;i<K;i+=4)asm volatile("":"+f"(v[i]),"+f"(v[i+1]),"+f"(v[i+2]),"+f"(v[i+3])::"memory");}constexpr int WG_NWARPS=WG_THREADS/32;struct WRoutes{int wcnt[WG_NWARPS][F_LOCAL];int run[KSPLIT][F_LOCAL];int off[F_LOCAL+1];int cnt[F_LOCAL];int nch[F_LOCAL];int cs[F_LOCAL];int ord[F_LOCAL];int it1[F_LOCAL+1];int it2[F_LOCAL+1];int n1[F_LOCAL],n2[F_LOCAL];};struct WQueue{int unit[UQ];uint64_t full[UQ],empty[UQ];DEV void init(){for(int q=0;q<UQ;++q){mbar_init(&full[q],1);mbar_init(&empty[q],WG_CW+WG_PW_N-1);}}DEV int put(int k,int*counter,int n_units){const int q=k&(UQ-1);if(k>=UQ)mbar_wait_sleep(&empty[q],((k/UQ)-1)&1);const int u=k==0?(int)blockIdx.x:(int)gridDim.x+atomicAdd(counter,1);unit[q]=u<n_units?u:-1;mbar_arrive(&full[q]);return unit[q];}DEV int publish(int k,int u,int n_units){const int q=k&(UQ-1);if(k>=UQ)mbar_wait_sleep(&empty[q],((k/UQ)-1)&1);unit[q]=u<n_units?u:-1;mbar_arrive(&full[q]);return unit[q];}DEV int take(int k){const int q=k&(UQ-1);mbar_wait(&full[q],(k/UQ)&1);const int u=unit[q];__syncwarp();if((threadIdx.x&31)==0)mbar_arrive(&empty[q]);return u;}};struct WUnit{int down,e,tile,r0,m;};constexpr int WG_STATIC_SMEM=(int)(sizeof(WRoutes)+sizeof(WQueue))+64;constexpr int WG_STAGES_FIT=(232448-1024-(5*8*WG_MAX_M+512)-WG_STATIC_SMEM)/(WG_STAGE+16);constexpr int WG_STAGES=WG_STAGES_FIT<8?WG_STAGES_FIT:8;DEV WUnit wg_unit_at(int u,const WRoutes&R,int n_local){WUnit r;const int u1=R.it1[n_local];r.down=u>=u1;const int*it=r.down?R.it2:R.it1;if(r.down)u-=u1;int lo=0,hi=n_local;while(hi-lo>1){const int mid=(lo+hi)>>1;if(it[mid]<=u)lo=mid;else hi=mid;}const int e=R.ord[lo];r.e=e;const int li=u-it[lo],nc=R.nch[e];r.tile=li/nc;const int c=li-r.tile*nc;r.r0=R.off[e]+c*R.cs[e];r.m=min(R.cs[e],R.cnt[e]-c*R.cs[e]);return r;}
#ifndef WG_ORDER
#define WG_ORDER 0
#endif
DEV int wg_T(int cw,int r){return WG_RBW==2?(cw>>2):(cw>>3);}
DEV int wg_rr(int cw,int r){return WG_RBW==2?r:((cw>>2)&1);}template<int N,int STAGES,int FLAGS=0>DEV void wg_consume(const FusedParams&p,const WUnit&un,const uint8_t*ring,uint64_t*full,uint64_t*empty,int&st,int cw,float*ss){constexpr int RBW=WG_RBW;const int lane=threadIdx.x&31,g=lane>>2,t4=lane&3;const uint32_t sor=p.scale_or;float d[RBW][N/2];
#pragma unroll
for(int r=0;r<RBW;++r)
#pragma unroll
for(int i=0;i<N/2;++i)d[r][i]=0.f;
#pragma unroll
for(int r=0;r<RBW;++r)pin_f(d[r]);uint32_t pf[2][RBW][4];int prev=-1;const int w=cw&3;int aoff[RBW];
#pragma unroll
for(int r=0;r<RBW;++r)aoff[r]=wg_T(cw,r)*(WG_KPS*STEP_BYTES)+(w*RB+wg_rr(cw,r))*(BLK*16);for(int j=0;j<WG_NSTEP;++j,++st){const int slot=st%STAGES;if((FLAGS&512)&&cw==0&&lane==0)stl_rec(st,2,(uint32_t)clock64());mbar_wait(&full[slot],(st/STAGES)&1);if((FLAGS&512)&&(cw==0||cw==WG_CW-1)&&lane==0)stl_rec(st,cw==0?3:6,(uint32_t)clock64());const uint8_t*stage=ring+slot*WG_STAGE;uint4 a[WG_KPS][RBW];uint2 sc2[WG_KPS][RBW];
#pragma unroll
for(int q=0;q<WG_KPS;++q)
#pragma unroll
for(int r=0;r<RBW;++r){const uint8_t*wa=stage+q*STEP_BYTES+aoff[r];a[q][r]=reinterpret_cast<const uint4*>(wa)[lane];sc2[q][r]=reinterpret_cast<const uint2*>(wa+512)[g];}const uint64_t desc0=wg_desc(smem_u32(stage+WG_KPS*WG_KG_A));
#pragma unroll
for(int q=0;q<WG_KPS;++q)
#pragma unroll
for(int kk=0;kk<4;++kk){wg_wait<1>();if(q==0&&kk==1)mbar_arrive_if(&empty[max(prev,0)],lane==0&&prev>=0);if((FLAGS&512)&&q==0&&kk==1&&cw==0&&lane==0&&prev>=0)stl_rec(st-1,7,(uint32_t)clock64());uint32_t(&pq)[RBW][4]=pf[kk&1];
#pragma unroll
for(int r=0;r<RBW;++r){const uint32_t aw=kk==0?a[q][r].x:kk==1?a[q][r].y:kk==2?a[q][r].z:a[q][r].w;const uint32_t sw=(kk>>1)?sc2[q][r].y:sc2[q][r].x;if(FLAGS&4){pq[r][0]=aw;pq[r][1]=aw^sw;pq[r][2]=aw+sw;pq[r][3]=aw^(sw<<1);}else{dequant_codes(aw,pq[r]);scale_fragment(pq[r],(kk&1)?scales_odd(sw,sor):scales_even(sw,sor));}}uint64_t dk=desc0+q*(WG_KG_B>>4)+2*kk;pin(dk);
#pragma unroll
for(int r=0;r<RBW;++r)pin(pq[r]);wg_fence();
#pragma unroll
for(int r=0;r<RBW;++r){if(FLAGS&8){d[r][0]+=__uint_as_float(pq[r][0]^pq[r][1]);d[r][1]+=__uint_as_float(pq[r][2]^pq[r][3]^(uint32_t)dk);}else{wgmma_n<N>(d[r],pq[r],dk);}}wg_commit();}if((FLAGS&512)&&cw==0&&lane==0)stl_rec(st,5,(uint32_t)clock64());prev=slot;}wg_wait<0>();
#pragma unroll
for(int r=0;r<RBW;++r)pin_f(d[r]);if(lane==0)mbar_arrive(&empty[prev]);if((FLAGS&512)&&cw==0&&lane==0)stl_rec(st-1,7,(uint32_t)clock64());const int r0=un.r0,m=un.m;if(!un.down){const float sc=p.gs13[p.local_start+un.e]*SCALE_POST;
#pragma unroll
for(int r=0;r<RBW;++r){const int b=un.tile*16+wg_T(cw,r)*8+w*2+wg_rr(cw,r);bf16*o=p.is+(size_t)(b>>3)*p.r_alloc*64+g;const int sb=b&7;
#pragma unroll
for(int nt=0;nt<N/8;++nt)
#pragma unroll
for(int h=0;h<2;++h){const int n=nt*8+2*t4+h;if(n<m){const int rr=r0+n;const float gate=d[r][4*nt+h]*sc;o[(size_t)rr*64+((sb^(rr&7))<<3)]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*(d[r][4*nt+2+h]*sc));}}}}else{const float sc=p.gs2[p.local_start+un.e]*SCALE_POST;float sq[N/8][2];
#pragma unroll
for(int nt=0;nt<N/8;++nt)sq[nt][0]=sq[nt][1]=0.f;
#pragma unroll
for(int r=0;r<RBW;++r){const int h0=(un.tile*16+wg_T(cw,r)*8+w*2+wg_rr(cw,r))*16+g;const float wl=sc*(1.f+__bfloat162float(p.norm_w[h0])),wh=sc*(1.f+__bfloat162float(p.norm_w[h0+8]));float*o=p.z+h0;
#pragma unroll
for(int nt=0;nt<N/8;++nt)
#pragma unroll
for(int h=0;h<2;++h){const int n=nt*8+2*t4+h;const float zl=d[r][4*nt+h]*wl,zh=d[r][4*nt+2+h]*wh;if(n<m){o[(size_t)(r0+n)*4096]=zl;o[(size_t)(r0+n)*4096+8]=zh;sq[nt][h]+=zl*zl+zh*zh;}}}
#pragma unroll
for(int nt=0;nt<N/8;++nt)
#pragma unroll
for(int h=0;h<2;++h){float v=sq[nt][h];v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,16);const int n=nt*8+2*t4+h;if(g==0&&n<m)atomicAdd(&ss[r0+n],v);}}}template<int I,int STAGES,int FLAGS=0>DEV void wg_dispatch(int m,const FusedParams&p,const WUnit&un,const uint8_t*ring,uint64_t*full,uint64_t*empty,int&st,int cw,float*ss){if constexpr(I<WG_NPATHS){constexpr int NI=wg_nlist[I];if(I==WG_NPATHS-1||m<=NI){wg_consume<NI,STAGES,FLAGS>(p,un,ring,full,empty,st,cw,ss);return;}wg_dispatch<I+1,STAGES,FLAGS>(m,p,un,ring,full,empty,st,cw,ss);}}DEV void wg_bar_consumers(){asm volatile("bar.sync 2, %0;\n"::"n"(WG_CW*32):"memory");}template<int STAGES>constexpr int wg_smem_fixed(){return 1024+STAGES*WG_STAGE+2*STAGES*8;}DEV_HOST_INLINE int wg_smem_routes(int n_slots){return 2*(n_slots+256)+2*n_slots+n_slots;}DEV void wg_route(const FusedParams&p,WRoutes&R,uint8_t*s_e,short*route_token,short*slot_route,int n_slots){constexpr int NW=WG_NWARPS;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int4*ids4=reinterpret_cast<const int4*>(p.ids);for(int q=tid;q<n_slots/4;q+=NW*32){const int4 v=ids4[q];const int e[4]={v.x-p.local_start,v.y-p.local_start,v.z-p.local_start,v.w-p.local_start};uint32_t packed=0;
#pragma unroll
for(int i=0;i<4;++i)packed|=(uint32_t)(e[i]>=0&&e[i]<p.n_local?e[i]:0xFF)<<(8*i);reinterpret_cast<uint32_t*>(s_e)[q]=packed;}R.wcnt[warp][lane]=0;__syncthreads();const int per=((n_slots+NW-1)/NW+31)&~31;const int q0=warp*per,q1=min(q0+per,n_slots);for(int i0=q0;i0<q1;i0+=32){const int i=i0+lane;const int e=i<q1?s_e[i]:0xFF;const unsigned peers=__match_any_sync(0xffffffffu,e);const int before=e!=0xFF?R.wcnt[warp][e]:0;__syncwarp();if(i<q1)slot_route[i]=(short)(before+__popc(peers&((1u<<lane)-1)));if(e!=0xFF&&lane==__ffs(peers)-1)R.wcnt[warp][e]=before+__popc(peers);__syncwarp();}__syncthreads();if(warp==0){const int e=lane;int c=0;for(int w=0;w<NW;++w){const int v=R.wcnt[w][e];R.wcnt[w][e]=c;c+=v;}const bool valid=e<p.n_local;if(!valid)c=0;const int nch=(c+WG_NMAX-1)/WG_NMAX,rows=(c+7)&~7;int off=rows,a=nch*WG_TILES1,b=nch*WG_TILES2;
#pragma unroll
for(int d=1;d<32;d<<=1){const int t0=__shfl_up_sync(0xffffffffu,off,d),t1=__shfl_up_sync(0xffffffffu,a,d),t2=__shfl_up_sync(0xffffffffu,b,d);if(lane>=d){off+=t0;a+=t1;b+=t2;}}off-=rows;a-=nch*WG_TILES1;b-=nch*WG_TILES2;if(valid){R.cnt[e]=c;R.off[e]=off;R.nch[e]=nch;R.cs[e]=nch?((c+nch-1)/nch+7)&~7:0;R.n1[e]=nch*WG_TILES1;R.n2[e]=nch*WG_TILES2;R.ord[e]=e;R.it1[e]=a;R.it2[e]=b;for(int r=c;r<rows;++r)route_token[off+r]=-1;}if(lane==p.n_local-1){R.off[p.n_local]=off+rows;R.it1[p.n_local]=a+nch*WG_TILES1;R.it2[p.n_local]=b+nch*WG_TILES2;}}__syncthreads();for(int i=q0+lane;i<q1;i+=32){const int e=s_e[i];int r=-1;if(e!=0xFF){r=R.off[e]+R.wcnt[warp][e]+slot_route[i];route_token[r]=(short)(i/TOPK);}slot_route[i]=(short)r;}__syncthreads();}template<int STAGES,int FLAGS=0>
#if WG_CWG==2
__global__ void __launch_bounds__(WG_THREADS,1)moe_wg(const FusedParams p){
#else
__global__ void __maxnreg__(WG_MAXNREG)moe_wg(const FusedParams p){
#endif
extern __shared__ __align__(1024)uint8_t smem8[];__shared__ WRoutes R;__shared__ WQueue Q;__shared__ int s_last;uint8_t*ring=smem8+((1024u-(smem_u32(smem8)&1023u))&1023u);uint64_t*full=reinterpret_cast<uint64_t*>(ring+STAGES*WG_STAGE);uint64_t*empty=full+STAGES;
const int n_slots=p.M*TOPK;
short*route_token=reinterpret_cast<short*>(empty+STAGES);short*slot_route=route_token+(n_slots+256);uint8_t*s_e=reinterpret_cast<uint8_t*>(slot_route+n_slots);int*done1=p.sync;int*done2=p.sync+F_LOCAL;float*ss=reinterpret_cast<float*>(p.sync+F_SS);const int warp=threadIdx.x>>5,lane=threadIdx.x&31;u64*tr=(FLAGS&1024)?p.trace+8*blockIdx.x:nullptr;if((FLAGS&1024)&&threadIdx.x==0)tr[0]=gtime();if(threadIdx.x==0){for(int s=0;s<STAGES;++s){mbar_init(&full[s],1);mbar_init(&empty[s],WG_CW);}Q.init();
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
wg_route(p,R,s_e,route_token,slot_route,n_slots);const int total=R.off[p.n_local];if((FLAGS&1024)&&threadIdx.x==0)tr[1]=gtime();{constexpr int GB=WG_GB,QT=(512+WG_THREADS-1)/WG_THREADS;uint4*dst=reinterpret_cast<uint4*>(p.xs);for(int r0=blockIdx.x;r0<total;r0+=GB*gridDim.x){uint4 v[GB][QT];
#pragma unroll
for(int b=0;b<GB;++b){const int r=r0+b*(int)gridDim.x;const int tok=r<total?route_token[r]:-1;const uint4*src=reinterpret_cast<const uint4*>(p.x+(size_t)max(tok,0)*4096);
#pragma unroll
for(int h=0;h<QT;++h){const int q=threadIdx.x+h*WG_THREADS;if(tok>=0&&q<512)v[b][h]=__ldg(src+q);}}
#pragma unroll
for(int b=0;b<GB;++b){const int r=r0+b*(int)gridDim.x;const int tok=r<total?route_token[r]:-1;
#pragma unroll
for(int h=0;h<QT;++h){const int q=threadIdx.x+h*WG_THREADS;if(tok>=0&&q<512)dst[((size_t)(q>>3)*p.r_alloc+r)*8+((q&7)^(r&7))]=v[b][h];}}}}fence_proxy_async_global();__syncthreads();if(threadIdx.x==0){__threadfence();atomicAdd(&p.sync[WG_GATHER],1);if(FLAGS&1024)tr[2]=gtime();}const int n_units=(FLAGS&64)?0:R.it1[p.n_local]+R.it2[p.n_local];const bool consumer=warp>=WG_CW0&&warp<WG_CW0+WG_CW;if(!consumer){if constexpr(WG_CWG==2)reg_dec<WG_PROD_REGS>();const int pw=warp-WG_PW;if(pw>=0&&pw<WG_PW_N){int st=0;bool gathered=false;uint64_t pol_w;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol_w));constexpr bool EARLY_CLAIM=(FLAGS&2048)!=0;constexpr bool W_FIRST=!(FLAGS&4096);int claimed=(int)blockIdx.x;for(int k=0;;++k){int u=0;if(pw==0){if(lane==0)u=EARLY_CLAIM?Q.publish(k,claimed,n_units):Q.put(k,&p.sync[F_QUEUE],n_units);u=__shfl_sync(0xffffffffu,u,0);}else{u=Q.take(k);}if(u<0)break;if(lane==0){const WUnit un=wg_unit_at(u,R,p.n_local);bool ready=false;auto wait_ready=[&](){if(un.down){const int t=R.n1[un.e]*WG_CW;const u64 w0=(FLAGS&1024)?gtime():0;while(ld_acquire(&done1[un.e])<t)__nanosleep(128);if((FLAGS&1024)&&pw==0)tr[7]+=gtime()-w0;}else if(!gathered){while(ld_acquire(&p.sync[WG_GATHER])<(int)gridDim.x)__nanosleep(128);gathered=true;}fence_proxy_async_global();ready=true;};if(!W_FIRST)wait_ready();const uint8_t*W=(un.down?p.W2n+(size_t)(p.local_start+un.e)*GROUPS2*UNIT_BYTES:p.W13n+(size_t)(p.local_start+un.e)*GROUPS1*UNIT_BYTES)+(size_t)(2*un.tile)*KG*STEP_BYTES;const uint8_t*B=reinterpret_cast<const uint8_t*>(un.down?p.is:p.xs)+(size_t)un.r0*128;const int nb=((un.m+7)&~7)*128;for(int j=pw;j<WG_NSTEP;j+=WG_PW_N){const int sj=st+j;const int slot=sj%STAGES,round=sj/STAGES;uint8_t*stage=ring+slot*WG_STAGE;if(FLAGS&512)stl_rec(sj,0,(uint32_t)clock64());if(round>0)mbar_wait_sleep(&empty[slot],(round-1)&1);if(FLAGS&512)stl_rec(sj,1,(uint32_t)clock64());if(FLAGS&512)stl_rec(sj,4,(uint32_t)(un.down|(un.m<<8)|(j<<16)));constexpr int SKIPW=FLAGS&16,SKIPB=FLAGS&32;if(SKIPW&&SKIPB)mbar_arrive(&full[slot]);else mbar_expect_tx(&full[slot],WG_KPS*((SKIPW?0:WG_KG_A)+(SKIPB?0:nb)));const int kg0=j*WG_KPS;if(EARLY_CLAIM&&pw==0&&j+WG_PW_N>=WG_NSTEP-2*WG_PW_N&&j+WG_PW_N<WG_NSTEP-WG_PW_N)claimed=(int)gridDim.x+atomicAdd(&p.sync[F_QUEUE],1);if(!SKIPW){tma_load_pol(stage,W+(size_t)kg0*STEP_BYTES,WG_KPS*STEP_BYTES,&full[slot],pol_w);tma_load_pol(stage+WG_KPS*STEP_BYTES,W+(size_t)(KG+kg0)*STEP_BYTES,WG_KPS*STEP_BYTES,&full[slot],pol_w);}if(!ready)wait_ready();
#pragma unroll
for(int q=0;q<WG_KPS;++q)if(!SKIPB)tma_load(stage+WG_KPS*WG_KG_A+q*WG_KG_B,B+(size_t)(kg0+q)*p.r_alloc*128,nb,&full[slot]);}}st+=WG_NSTEP;__syncwarp();}}}else{if constexpr(WG_CWG==2)reg_inc<WG_CONS_REGS>();const int cw=warp-WG_CW0;int st=0;for(int k=0;;++k){const int u=Q.take(k);if((FLAGS&1024)&&k==0&&cw==0&&lane==0)tr[3]=gtime();if(u<0)break;const WUnit un=wg_unit_at(u,R,p.n_local);wg_dispatch<0,STAGES,FLAGS>(un.m,p,un,ring,full,empty,st,cw,ss);if(!un.down)fence_proxy_async_global();signal_done(un.down?&done2[un.e]:&done1[un.e]);}if((FLAGS&1024)&&cw==0&&lane==0)tr[4]=gtime();if(cw==0&&!(FLAGS&64))for(int e=lane;e<p.n_local;e+=32){const int t=R.n2[e]*WG_CW;while(ld_acquire(&done2[e])<t)__nanosleep(256);}wg_bar_consumers();if((FLAGS&1024)&&cw==0&&lane==0)tr[5]=gtime();for(int item=(int)blockIdx.x*WG_CW+cw;item<p.M*8;item+=(int)gridDim.x*WG_CW){const int t=item>>3;const float*zt=p.z+(item&7)*512+lane*4;float o[16];
#pragma unroll
for(int i=0;i<16;++i)o[i]=0.f;unsigned mask=0;
#pragma unroll
for(int jj=0;jj<TOPK;++jj)mask|=(slot_route[t*TOPK+jj]>=0?1u:0u)<<jj;while(mask){int rk[4];float twk[4],sk[4];float4 v[4][4];
#pragma unroll
for(int k=0;k<4;++k){const int jj=mask?__ffs(mask)-1:-1;mask&=mask-1;rk[k]=jj>=0?slot_route[t*TOPK+jj]:-1;if(rk[k]>=0){twk[k]=p.tw[t*TOPK+jj];
#pragma unroll
for(int i=0;i<4;++i)v[k][i]=ld_cg(reinterpret_cast<const float4*>(zt+(size_t)rk[k]*4096+128*i));sk[k]=ld_cg(&ss[rk[k]]);}}
#pragma unroll
for(int k=0;k<4;++k)if(rk[k]>=0){const float kw=twk[k]*rsqrtf(sk[k]*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int i=0;i<4;++i){o[4*i]+=kw*v[k][i].x;o[4*i+1]+=kw*v[k][i].y;o[4*i+2]+=kw*v[k][i].z;o[4*i+3]+=kw*v[k][i].w;}}}bf16*ot=p.out+(size_t)t*4096+(item&7)*512+lane*4;
#pragma unroll
for(int i=0;i<4;++i){bf162 a2=__floats2bfloat162_rn(o[4*i],o[4*i+1]),b2=__floats2bfloat162_rn(o[4*i+2],o[4*i+3]);uint2 wv;wv.x=*reinterpret_cast<uint32_t*>(&a2);wv.y=*reinterpret_cast<uint32_t*>(&b2);*reinterpret_cast<uint2*>(ot+128*i)=wv;}}}__syncthreads();if(threadIdx.x==0){if(FLAGS&1024)tr[6]=gtime();__threadfence();s_last=atomicAdd(&p.sync[2*F_LOCAL],1)==(int)gridDim.x-1;}__syncthreads();if(s_last){__threadfence();for(int i=threadIdx.x;i<2*F_LOCAL;i+=blockDim.x)p.sync[i]=0;for(int i=threadIdx.x;i<total;i+=blockDim.x)ss[i]=0.f;if(threadIdx.x==0){p.sync[2*F_LOCAL]=0;p.sync[F_QUEUE]=0;p.sync[WG_GATHER]=0;}}}int g_sms_override=0;int g_occ_override=0;u64*g_trace=nullptr;const uint8_t*g_W13n=nullptr;const uint8_t*g_W2n=nullptr;bool g_stash_on=false;std::vector<torch::Tensor>g_stash;template<int NT,int AHEAD,bool GATED,int FLAGS=0>
void launch_gemm(const GemmParams& p, cudaStream_t stream) {
static int occ=0;constexpr int smem=gemm_smem<NT,AHEAD>();auto kern=stream_gemm<NT,AHEAD,GATED,FLAGS>;if(occ==0){C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,kern,128,smem));}int dev=0,sms=0;C10_CUDA_CHECK(cudaGetDevice(&dev));C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));if(g_sms_override)sms=g_sms_override;const int ctas=g_occ_override?std::min(g_occ_override,occ):occ;kern<<<sms*(ctas>0?ctas:1),128,smem,stream>>>(p);C10_CUDA_KERNEL_LAUNCH_CHECK();}template<int NT,int STAGES,bool GATED,int FLAGS=0>
void launch_tma(const GemmParams& p, cudaStream_t stream) {
static int occ=0;constexpr int smem=tma_smem<NT,STAGES>();auto kern=tma_gemm<NT,STAGES,GATED,FLAGS>;if(occ==0){C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,kern,160,smem));}int dev=0,sms=0;C10_CUDA_CHECK(cudaGetDevice(&dev));C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));if(g_sms_override)sms=g_sms_override;const int ctas=g_occ_override?std::min(g_occ_override,occ):occ;kern<<<sms*(ctas>0?ctas:1),160,smem,stream>>>(p);C10_CUDA_KERNEL_LAUNCH_CHECK();}template<int NT,int AHEAD,int FLAGS=0>void run_moe(const torch::Tensor&x,const torch::Tensor&ids,const torch::Tensor&tw,const torch::Tensor&W13,const torch::Tensor&gs13,const torch::Tensor&W2,const torch::Tensor&gs2,const torch::Tensor&norm_w,int local_start,int n_local,torch::Tensor&out){const int M=x.size(0),H=x.size(1),I=4096;const int n_slots=M*TOPK;auto opts_i=x.options().dtype(torch::kInt32);auto meta=torch::empty({4*(n_local+1)+3*n_slots},opts_i);int*m=meta.data_ptr<int>();int*route_token=m+4*(n_local+1);int*slot_route=route_token+n_slots;float*route_w=reinterpret_cast<float*>(slot_route+n_slots);auto inter=torch::empty({n_slots,I},x.options());auto y=torch::empty({n_slots,H},x.options().dtype(torch::kFloat32));cudaStream_t stream=at::cuda::getCurrentCUDAStream();route_kernel<<<1,1024,0,stream>>>(ids.data_ptr<int>(),tw.data_ptr<float>(),n_slots,local_start,n_local,8*NT,2*I/(16*RB),H/(16*RB),m,route_token,route_w,slot_route);C10_CUDA_KERNEL_LAUNCH_CHECK();GemmParams p1;p1.A=reinterpret_cast<const uint4*>(W13.data_ptr());p1.gs=gs13.data_ptr<float>();p1.B=reinterpret_cast<const bf16*>(x.data_ptr());p1.route_token=route_token;p1.expert_off=m;p1.item_off=m+(n_local+1);p1.nchunks=m+3*(n_local+1);p1.out=inter.data_ptr();p1.rows=2*I;p1.K=H;p1.out_ld=I;p1.local_start=local_start;p1.n_local=n_local;p1.zero=0;if constexpr((FLAGS&256)!=0)launch_tma<NT,AHEAD,true,FLAGS&15879>(p1,stream);else launch_gemm<NT,AHEAD,true,FLAGS>(p1,stream);GemmParams p2=p1;p2.A=reinterpret_cast<const uint4*>(W2.data_ptr());p2.gs=gs2.data_ptr<float>();p2.B=reinterpret_cast<const bf16*>(inter.data_ptr());p2.route_token=nullptr;p2.item_off=m+2*(n_local+1);p2.out=y.data_ptr();p2.rows=H;p2.K=I;p2.out_ld=H;if constexpr((FLAGS&256)!=0)launch_tma<NT,AHEAD,false,FLAGS&7687>(p2,stream);else launch_gemm<NT,AHEAD,false,FLAGS>(p2,stream);norm_sum_kernel<<<M,256,0,stream>>>(y.data_ptr<float>(),slot_route,route_w,reinterpret_cast<const bf16*>(norm_w.data_ptr()),reinterpret_cast<bf16*>(out.data_ptr()),H);C10_CUDA_KERNEL_LAUNCH_CHECK();}FusedParams fused_params(const torch::Tensor&x,const torch::Tensor&ids,const torch::Tensor&tw,const torch::Tensor&W13,const torch::Tensor&gs13,const torch::Tensor&W2,const torch::Tensor&gs2,const torch::Tensor&norm_w,const torch::Tensor&sync,int local_start,int n_local,torch::Tensor&out,int small_max,bool with_xr=false){const int M=x.size(0),n_slots=M*TOPK;auto inter=torch::empty({n_slots,4096},x.options());auto z=torch::empty({n_slots,4096},x.options().dtype(torch::kFloat32));auto xr=with_xr?torch::empty({n_slots,4096},x.options()):torch::Tensor();if(g_stash_on)g_stash={inter,z};FusedParams p;p.W13=reinterpret_cast<const uint8_t*>(W13.data_ptr());p.W2=reinterpret_cast<const uint8_t*>(W2.data_ptr());p.gs13=gs13.data_ptr<float>();p.gs2=gs2.data_ptr<float>();p.x=reinterpret_cast<const bf16*>(x.data_ptr());p.ids=ids.data_ptr<int>();p.tw=tw.data_ptr<float>();p.norm_w=reinterpret_cast<const bf16*>(norm_w.data_ptr());p.inter=reinterpret_cast<bf16*>(inter.data_ptr());p.z=z.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.sync=sync.data_ptr<int>();p.M=M;p.local_start=local_start;p.n_local=n_local;p.zero=0;p.scale_or=SCALE_OR;p.small_max=small_max;p.trace=g_trace;p.W13n=g_W13n;p.W2n=g_W2n;p.xr=with_xr?reinterpret_cast<bf16*>(xr.data_ptr()):nullptr;return p;}template<typename Kern>
void launch_resident(Kern kern, int threads, int smem, int smem_max, bool& attr, const FusedParams& p) {
if(!attr){C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem_max));attr=true;}int occ=0,dev=0,sms=0;C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,kern,threads,smem));C10_CUDA_CHECK(cudaGetDevice(&dev));C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));if(g_sms_override)sms=g_sms_override;if(g_occ_override)occ=std::min(occ,g_occ_override);kern<<<sms*(occ>0?occ:1),threads,smem,at::cuda::getCurrentCUDAStream()>>>(p);C10_CUDA_KERNEL_LAUNCH_CHECK();}template<int NT,int STAGES,int FLAGS=0,int MINB=4,int UNR=16,int KPW=1>
void launch_fused(const FusedParams& p) {
static bool attr=false;launch_resident(moe_fused<NT,STAGES,FLAGS,MINB,UNR,KPW>,160,fused_smem_fixed<NT,STAGES,KPW>()+(5*p.M*TOPK+15)/16*16,fused_smem_fixed<NT,STAGES,KPW>()+5*F_MAXSLOTS,attr,p);}template<int RBW,int STAGES,int MINB=3>
void launch_big(const FusedParams& p) {
static bool attr=false;launch_resident(moe_big<RBW,STAGES,MINB>,160,big_smem_fixed<RBW,STAGES>()+(5*p.M*TOPK+15)/16*16,big_smem_fixed<RBW,STAGES>()+5*F_MAXSLOTS,attr,p);}template<int NT,int STAGES,int FLAGS=0,int MINB=4,int UNR=16,int KPW=1>void run_fused(const torch::Tensor&x,const torch::Tensor&ids,const torch::Tensor&tw,const torch::Tensor&W13,const torch::Tensor&gs13,const torch::Tensor&W2,const torch::Tensor&gs2,const torch::Tensor&norm_w,const torch::Tensor&sync,int local_start,int n_local,torch::Tensor&out){launch_fused<NT,STAGES,FLAGS,MINB,UNR,KPW>(fused_params(x,ids,tw,W13,gs13,W2,gs2,norm_w,sync,local_start,n_local,out,1<<30));}void encode_rows(CUtensorMap*map,void*base,int rows,int box_rows){static PFN_cuTensorMapEncodeTiled_v12000 encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&encode),12000,cudaEnableDefault,&q));TORCH_CHECK(q==cudaDriverEntryPointSuccess&&encode,"cuTensorMapEncodeTiled not available");}const cuuint64_t dims[2]={4096,(cuuint64_t)rows};const cuuint64_t strides[1]={4096*2};const cuuint32_t box[2]={64,(cuuint32_t)box_rows};const cuuint32_t es[2]={1,1};const CUresult r=encode(map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,base,dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed");}template<int STAGES,int MINB,int SMALL_MAX,int FLAGS=0,int WG=0,int PF=0>void run_mix(const torch::Tensor&x,const torch::Tensor&ids,const torch::Tensor&tw,const torch::Tensor&W13,const torch::Tensor&gs13,const torch::Tensor&W2,const torch::Tensor&gs2,const torch::Tensor&norm_w,const torch::Tensor&sync,int local_start,int n_local,torch::Tensor&out){FusedParams p=fused_params(x,ids,tw,W13,gs13,W2,gs2,norm_w,sync,local_start,n_local,out,SMALL_MAX,WG>=9);if(WG>=9){for(int b=0;b<3;++b){encode_rows(&p.tm[0][b],p.xr,p.M*TOPK,16<<b);encode_rows(&p.tm[1][b],p.inter,p.M*TOPK,16<<b);}}static bool attr=false;launch_resident(moe_mix<STAGES,MINB,FLAGS,WG,PF>,160,mix_smem_fixed<STAGES,WG>()+(5*p.M*TOPK+15)/16*16,mix_smem_fixed<STAGES,WG>()+5*F_MAXSLOTS,attr,p);}template<int STAGES,int FLAGS=0>void run_wg(const torch::Tensor&x,const torch::Tensor&ids,const torch::Tensor&tw,const torch::Tensor&W13,const torch::Tensor&gs13,const torch::Tensor&W2,const torch::Tensor&gs2,const torch::Tensor&norm_w,const torch::Tensor&sync,int local_start,int n_local,torch::Tensor&out){FusedParams p=fused_params(x,ids,tw,W13,gs13,W2,gs2,norm_w,sync,local_start,n_local,out,1<<30);const int M=x.size(0),n_slots=M*TOPK,r_alloc=n_slots+256;auto xs=torch::empty({(long)64*r_alloc*64},x.options());auto is=torch::empty({(long)64*r_alloc*64},x.options());auto z=torch::empty({(long)r_alloc,4096},x.options().dtype(torch::kFloat32));p.xs=reinterpret_cast<bf16*>(xs.data_ptr());p.is=reinterpret_cast<bf16*>(is.data_ptr());p.z=z.data_ptr<float>();p.r_alloc=r_alloc;static bool attr=false;launch_resident(moe_wg<STAGES,FLAGS>,WG_THREADS,wg_smem_fixed<STAGES>()+wg_smem_routes(n_slots),wg_smem_fixed<STAGES>()+wg_smem_routes(WG_MAX_M*TOPK),attr,p);}template<int RBW,int BSTAGES,int BMINB,int SMALL_MAX>void run_big_fused(const torch::Tensor&x,const torch::Tensor&ids,const torch::Tensor&tw,const torch::Tensor&W13,const torch::Tensor&gs13,const torch::Tensor&W2,const torch::Tensor&gs2,const torch::Tensor&norm_w,const torch::Tensor&sync,int local_start,int n_local,torch::Tensor&out){const FusedParams p=fused_params(x,ids,tw,W13,gs13,W2,gs2,norm_w,sync,local_start,n_local,out,SMALL_MAX);launch_big<RBW,BSTAGES,BMINB>(p);launch_fused<1,8,0,4,4>(p);}}torch::Tensor moe_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor W13,torch::Tensor gs13,torch::Tensor W2,torch::Tensor gs2,torch::Tensor norm_w,torch::Tensor sync,torch::Tensor Wn,int64_t local_start,int64_t n_local,int64_t variant){
TORCH_CHECK(x.size(1)==4096&&n_local<=MAX_LOCAL);g_W13n=Wn.numel()?reinterpret_cast<const uint8_t*>(Wn.data_ptr()):nullptr;g_W2n=Wn.numel()?g_W13n+W13.numel():nullptr;const at::cuda::CUDAGuard guard(x.device());auto out=torch::empty_like(x);const bool fused_ok=n_local<=F_LOCAL&&x.size(0)*TOPK<=F_MAXSLOTS&&sync.numel()>F_QUEUE;
#define RUN(NT,AHEAD)run_moe<NT,AHEAD>(x,ids,tw,W13,gs13,W2,gs2,norm_w,local_start,n_local,out)
if(fused_ok&&x.size(0)<=64)run_fused<1,4,0,4,2,2>(x,ids,tw,W13,gs13,W2,gs2,norm_w,sync,local_start,n_local,out);else if(fused_ok&&g_W13n&&x.size(0)<=WG_MAX_M)run_wg<WG_STAGES>(x,ids,tw,W13,gs13,W2,gs2,norm_w,sync,local_start,n_local,out);else if(fused_ok&&g_W13n)run_mix<4,3,8,0,10>(x,ids,tw,W13,gs13,W2,gs2,norm_w,sync,local_start,n_local,out);else if(fused_ok)run_mix<4,3,8>(x,ids,tw,W13,gs13,W2,gs2,norm_w,sync,local_start,n_local,out);else if(x.size(0)<=8)RUN(1,4);else RUN(2,4);
#undef RUN
return out;}void dq_bench_run(int64_t mode,int64_t warps,int64_t ctas,int64_t iters,torch::Tensor out){}void set_num_sms(int64_t n){g_sms_override=(int)n;}void set_occ(int64_t n){g_occ_override=(int)n;}void set_dbgbuf(torch::Tensor t){uint32_t*ptr=reinterpret_cast<uint32_t*>(t.data_ptr());C10_CUDA_CHECK(cudaMemcpyToSymbol(g_dbgbuf,&ptr,sizeof(ptr)));}int64_t read_dbg(){int v[4];C10_CUDA_CHECK(cudaMemcpyFromSymbol(v,g_dbg,sizeof(v)));int z[4]={0,0,0,0};C10_CUDA_CHECK(cudaMemcpyToSymbol(g_dbg,z,sizeof(z)));return(int64_t)v[0]+((int64_t)v[1]<<32);}void membench(torch::Tensor buf,int64_t region,int64_t total,int64_t ahead,int64_t ctas_per_sm,torch::Tensor out){}void stash_on(int64_t on){g_stash_on=on!=0;}std::vector<torch::Tensor>get_stash(){return g_stash;}void set_trace(torch::Tensor t){g_trace=t.numel()?reinterpret_cast<u64*>(t.data_ptr()):nullptr;}torch::Tensor unpack_expert(torch::Tensor W,double scale,int64_t rows,int64_t K){auto out=torch::empty({rows,K},W.options().dtype(torch::kFloat32));const int n=rows/16*(K/16)*32;unpack_kernel<<<(n+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const uint4*>(W.data_ptr()),(float)scale,rows,K,out.data_ptr<float>());C10_CUDA_KERNEL_LAUNCH_CHECK();return out;}
"""
def _gen_wgmma():
 pass;out=[]
 for n in range(8,129,8):h=n//2;regs=",".join("%%%d"%i for i in range(h));outs=", ".join('"+f"(d[%d])'%i for i in range(h));out.append("template <>\nDEV void wgmma_n<%d>(float (&d)[%d], const uint32_t (&a)[4], uint64_t desc) {\n""#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n"'  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %%%d, 0;\\n"\n''               "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%%%d,%%%d,%%%d,%%%d}, %%%d, p, 1, 1, 0;\\n}\\n"\n''               : %s\n''               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'"#endif\n}\n"%(n,h,h+5,n,regs,h,h+1,h+2,h+3,h+4,outs))
 return"".join(out)
CUDA_SRC=CUDA_SRC.replace("@WGMMA_N@",_gen_wgmma());CPP_SRC=r"""
#include <torch/extension.h>
torch::Tensor moe_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor W13,torch::Tensor gs13,torch::Tensor W2,torch::Tensor gs2,torch::Tensor norm_w,torch::Tensor sync,torch::Tensor Wn,int64_t local_start,int64_t n_local,int64_t variant);void set_num_sms(int64_t n);void dq_bench_run(int64_t mode,int64_t warps,int64_t ctas,int64_t iters,torch::Tensor out);void set_occ(int64_t n);int64_t read_dbg();void set_dbgbuf(torch::Tensor t);void membench(torch::Tensor buf,int64_t region,int64_t total,int64_t ahead,int64_t ctas_per_sm,torch::Tensor out);void set_trace(torch::Tensor t);void stash_on(int64_t on);std::vector<torch::Tensor>get_stash();torch::Tensor unpack_expert(torch::Tensor W,double scale,int64_t rows,int64_t K);
""";_EXT=None;VARIANT=0
def _experiments():pass;return VARIANT!=0
def _ext():
 global _EXT
 if _EXT is None:
  major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch;exp=_experiments()
  try:tag=hashlib.sha1((CPP_SRC+CUDA_SRC).encode()).hexdigest()[:10];_EXT=load_inline(name=f"moe_w4a16_{major}{minor}_{tag}"+("_x"if exp else""),cpp_sources=CPP_SRC,cuda_sources=("#define MOE_EXPERIMENTS 1\n"if exp else"#define MOE_EXPERIMENTS 0\n")+CUDA_SRC,functions=["moe_forward","unpack_expert","set_num_sms","set_trace","set_occ","membench","read_dbg","set_dbgbuf","stash_on","get_stash","dq_bench_run"],extra_cuda_cflags=["-O3","-lineinfo"])
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _EXT
_CODE_BITS=(((15,8,7,6),(31,24,23,22)),((11,4,3,2),(27,20,19,18)),((5,30,29,28),(21,14,13,12)),((9,10,1,0),(25,26,17,16)))
def _xor_encode(w):
 pass;b=lambda i:(w>>i)&1;w25=b(25);w17=b(17)^w25;w9=b(9)^w17;w1=b(1)^w9;bits={25:w25,17:w17,9:w9,1:w1,10:b(10)^b(2),0:b(0)^b(8),26:b(26)^b(18),16:b(16)^b(24)};out=w&~sum(1<<i for i in bits)
 for i,v in bits.items():out=out|(v<<i)
 return out
def _code_table(device):
 pass;table=torch.zeros(4,2,16,dtype=torch.int64)
 for pair,halves in enumerate(_CODE_BITS):
  for half,bits in enumerate(halves):
   for code in range(16):fields=((code>>3)&1,(code>>2)&1,(code>>1)&1,code&1);table[pair,half,code]=sum(f<<b for f,b in zip(fields,bits))
 return table.to(device)
def _encode_scales(sf):
 pass;v=sf.float()
 if torch.isnan(v).any():raise ValueError("NaN block scale")
 bits=v.abs().to(torch.bfloat16).view(torch.int16).to(torch.int32);exp,mant=(bits>>7)&0xFF,(bits>>4)&7;zero=v==0
 if not(((exp>=118)&(exp<=135)&((bits&0xF)==0))|zero).all():raise ValueError("block scale outside E4M3")
 code=(((exp-118).clamp(min=0)<<3)|mant).to(torch.uint8);return code,v<0,zero
LAYOUT_RB=2;SCALE_POST=2.0**20
def _repack(packed,sf,row_perm=None,natural=False):
 pass;rows,k=packed.shape[0],packed.shape[1]*2;codes=torch.stack((packed&0xF,packed>>4),dim=-1).view(rows,k//16,16);enc,neg,zero=_encode_scales(sf);codes=codes^(neg.to(torch.uint8)<<3).unsqueeze(-1);codes=torch.where(zero.unsqueeze(-1),torch.zeros_like(codes),codes);codes=codes.view(rows,k)
 if row_perm is not None:codes,enc=codes[row_perm],enc[row_perm]
 if natural:c=codes.view(rows//16,2,8,k//16,2,4,2).permute(0,1,2,3,5,4,6).long()
 else:c=codes.view(rows//16,2,8,k//16,4,2,2).long()
 pair=(torch.arange(2,device=c.device).view(1,2,1,1,1,1,1)+2*torch.arange(2,device=c.device).view(1,1,1,1,1,2,1));half=torch.arange(2,device=c.device).view(1,1,1,1,1,1,2);table=_code_table(c.device);words=_xor_encode(table[pair,half,c].sum(dim=(1,5,6)));words=words.view(rows//16,8,k//64,4,4).permute(0,2,1,4,3);words=torch.where(words>=2**31,words-2**32,words).to(torch.int32).contiguous();code_bytes=words.view(torch.uint8).view(rows//16,k//64,512);e=enc.view(rows//16,2,8,k//64,2,2).long();ge,go,he,ho=e[:,0,...,0],e[:,0,...,1],e[:,1,...,0],e[:,1,...,1];sw=(ge<<4)|(he<<20)|(ho<<12)|(go>>4)|((go&0xF)<<28);sw=sw.permute(0,2,1,3);sw=torch.where(sw>=2**31,sw-2**32,sw).to(torch.int32).contiguous();scale_bytes=sw.view(torch.uint8).view(rows//16,k//64,64);blocks=torch.cat((code_bytes,scale_bytes),dim=-1);return blocks.view(rows//(16*LAYOUT_RB),LAYOUT_RB,k//64,576).permute(0,2,1,3).contiguous()
def _gate_up_order(d_expert,device):pass;block=torch.arange(d_expert//8,device=device).view(-1,1)*8+torch.arange(8,device=device);return torch.cat((block,block+d_expert),dim=1).flatten()
def prepare(weights:Weights):
 w13,w2=weights["w13"],weights["w2"];n_exp,two_i,h_half=w13.shape;d_expert,d_hidden=two_i//2,h_half*2;order=_gate_up_order(d_expert,w13.device);blk=16*LAYOUT_RB;W13=torch.empty((n_exp,two_i//blk,d_hidden//64,LAYOUT_RB,576),dtype=torch.uint8,device=w13.device);W2=torch.empty((n_exp,d_hidden//blk,d_expert//64,LAYOUT_RB,576),dtype=torch.uint8,device=w13.device)
 for e in range(n_exp):W13[e]=_repack(w13[e],weights["w13_sf"][e],order);W2[e]=_repack(w2[e],weights["w2_sf"][e])
 Wn=torch.empty(0,dtype=torch.uint8,device=w13.device)
 if torch.cuda.get_device_capability(w13.device)[0]==9:
  Wn=torch.empty(W13.numel()+W2.numel(),dtype=torch.uint8,device=w13.device);t13,t2=W13.shape[1]//4,W2.shape[1]//4;W13n=Wn[:W13.numel()].view(n_exp,t13,W13.shape[2],4,LAYOUT_RB,576);W2n=Wn[W13.numel():].view(n_exp,t2,W2.shape[2],4,LAYOUT_RB,576)
  for e in range(n_exp):W13n[e]=_repack(w13[e],weights["w13_sf"][e],order,natural=True).view(t13,4,-1,LAYOUT_RB,576).transpose(1,2);W2n[e]=_repack(w2[e],weights["w2_sf"][e],natural=True).view(t2,4,-1,LAYOUT_RB,576).transpose(1,2)
 _ext();torch.cuda.synchronize();return{"w13":W13,"gs13":weights["w13_gs"].float().contiguous(),"w2":W2,"gs2":weights["w2_gs"].float().contiguous(),"wn":Wn,"norm_w":weights["post_norm_w"].contiguous(),"sync":torch.zeros(2+2*32*64+512*8,dtype=torch.int32,device=w13.device),}
def kernel_fn(data:Inputs,state)->torch.Tensor:cfg=data["config"];return _ext().moe_forward(data["hidden_states"].contiguous(),data["topk_ids"].to(torch.int32).contiguous(),data["topk_weights"].float().contiguous(),state["w13"],state["gs13"],state["w2"],state["gs2"],state["norm_w"],state["sync"],state["wn"],cfg["local_start"],cfg["local_count"],VARIANT)
SK_WARPS=16;CPG,CPD=2,2;CARRY=1;GAP=2;NORM_SMEM=120*1024;DRY=1;XCH_WARP=1;ZERO_EARLY=1;NS_SMALL,NS_SMALL_M,NS_MID,NS_MID_M=4,24,2,64;TPRO=1;XPF=1;EARLYPF=1;FASTF=2;USMEM=1;W2PF=0;FORCE_F8=False;TRACE=False;SK_CUDA_SRC=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdlib>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
#ifdef H_TRACE
DEV u64 gtime(){u64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}constexpr int TR_PER=96;
#define TR(slot)do{if(threadIdx.x==0)p.trace[blockIdx.x*TR_PER+(slot)]=gtime();}while(0)
#define TRV(slot,val)do{if(threadIdx.x==0)p.trace[blockIdx.x*TR_PER+(slot)]=(val);}while(0)
#define NTR(slot)do{if(threadIdx.x==0)trace[132*TR_PER+blockIdx.x*8+(slot)]=gtime();}while(0)
#else
#define TR(slot)do{}while(0)
#define TRV(slot,val)do{}while(0)
#define NTR(slot)do{}while(0)
#endif
namespace{constexpr int H=4096;constexpr int TOPK=8;constexpr int MAX_LOCAL=32;constexpr int SLICES=256;constexpr int MAX_CHUNKS=MAX_LOCAL+257*TOPK/8+1;constexpr int SK_WARPS=@SK_WARPS@;constexpr int KGW=64/SK_WARPS;constexpr int RBW=256/SK_WARPS;constexpr int DPW=RBW/8;constexpr int THREADS=SK_WARPS*32;constexpr int NORM_SMEM=@NSMEM@;constexpr int DRY=@DRY@;constexpr int XCH_WARP=@XW@;constexpr int ZERO_EARLY=@ZE@;constexpr int NS_SMALL=@NSS@,NS_SMALL_M=@NSSM@,NS_MID=@NSM@,NS_MID_M=@NSMM@;constexpr uint32_t SCALE_MASK=0x0FF00FF0u,SCALE_OR=0x70007000u;constexpr float SCALE_POST=1048576.f;DEV void mma_bf16(float(&d)[4],const uint32_t(&a)[4],uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, ""{%0,%1,%2,%3};\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}DEV void dequant_codes(uint32_t w,uint32_t(&p)[4]){constexpr uint32_t M=0x81C081C0u;p[0]=w&M;p[1]=(w<<4)&M;p[2]=__funnelshift_l(w,w,10)&M;p[3]=((w<<6)^(w>>2))&M;}DEV uint32_t scales_even(uint32_t u,uint32_t sor){return(u&SCALE_MASK)|sor;}DEV uint32_t scales_odd(uint32_t u,uint32_t sor){return(__funnelshift_l(u,u,8)&SCALE_MASK)|sor;}DEV uint32_t bmul(uint32_t a,bf162 s){bf162 r=__hmul2(*reinterpret_cast<bf162*>(&a),s);return*reinterpret_cast<uint32_t*>(&r);}DEV void scale_fragment(uint32_t(&p)[4],uint32_t s){const bf162 sp=*reinterpret_cast<bf162*>(&s);const bf162 lo=__low2bfloat162(sp),hi=__high2bfloat162(sp);p[0]=bmul(p[0],lo);p[1]=bmul(p[1],hi);p[2]=bmul(p[2],lo);p[3]=bmul(p[3],hi);}DEV void cp_async16(void*smem,const void*gmem){const uint32_t s=static_cast<uint32_t>(__cvta_generic_to_shared(smem));asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(s),"l"(gmem):"memory");}DEV void cp_async16ca(void*smem,const void*gmem){const uint32_t s=static_cast<uint32_t>(__cvta_generic_to_shared(smem));asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"::"r"(s),"l"(gmem):"memory");}DEV void cp_async8(void*smem,const void*gmem){const uint32_t s=static_cast<uint32_t>(__cvta_generic_to_shared(smem));asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"::"r"(s),"l"(gmem):"memory");}DEV void cp_async_commit(){asm volatile("cp.async.commit_group;\n":::"memory");}template<int N>DEV void cp_async_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");}struct Chunk{int e,off,m;float s13,s2;int multi;uint32_t c13,c2;};struct Params{const uint4*w13;const uint4*w2;const float*gs13;const float*gs2;const uint32_t*cst;uint32_t k4,k16,k64,k256;const bf16*x;const int*ids;float*y;int n_slots,local_start,n_local;uint32_t sor;uint32_t zero;u64*trace;};constexpr int PAIR_U4=72;constexpr int PAIR_BYTES=PAIR_U4*16;constexpr int CPG=@CPG@,CPD=@CPD@;constexpr bool CARRY=@CARRY@;constexpr int NBAR=KGW/CPG+DPW/CPD;constexpr int SLOTS=KGW+DPW;constexpr int RING_WARP_U4=SLOTS*PAIR_U4;constexpr int SMEM_RING=SK_WARPS*RING_WARP_U4*16;constexpr int SMEM_RED=2*SK_WARPS*8*32*4;constexpr int SMEM_INTER=2*8*16*2;constexpr int SMEM_X=SK_WARPS*KGW*2*32*16;constexpr int SMEM_SYNC=SMEM_RING+SMEM_RED+SMEM_INTER+SMEM_X;constexpr int SMEM=SMEM_SYNC+4*8;constexpr int CODE_U4=64;constexpr int G0_6=2*CODE_U4+24,G1_6=2*CODE_U4,W13_6=G0_6+G1_6,D_6=2*CODE_U4+12,CD_6=144;constexpr int U13_6=SK_WARPS*W13_6,U2_6=SK_WARPS*D_6,DS_6=W13_6;
static_assert(SK_WARPS==16&&CPG==2&&CPD==2, "the F6 layout assumes 4 gate/up and 2 down pairs per warp-unit");
static_assert(DS_6+CD_6<=RING_WARP_U4&&U2_6*2==U13_6&&D_6+4==CD_6,"F6 ring / unit layout");constexpr uint32_t F6M=0x03F003F0u;DEV uint32_t smem_u32(const void*p){return static_cast<uint32_t>(__cvta_generic_to_shared(p));}DEV void mbar_init(uint32_t bar,uint32_t count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(count):"memory");}DEV void mbar_wait(uint32_t bar,uint32_t parity){asm volatile("{\n"".reg .pred P1;\n""LAB_WAIT:\n""mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n""@P1 bra DONE;\n""bra LAB_WAIT;\n""DONE:\n""}\n"::"r"(bar),"r"(parity):"memory");}DEV void mbar_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(bar):"memory");}template<int BYTES>DEV void tma_bytes(uint32_t dst,const void*src,uint32_t bar,bool pred,uint64_t pol){asm volatile("{\n"".reg .pred p;\n""setp.ne.b32 p, %3, 0;\n""@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %4;\n""@p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %4, [%2], %5;\n""}\n"::"r"(dst),"l"(src),"r"(bar),"r"((int)pred),"n"(BYTES),"l"(pol):"memory");}template<int NP>DEV void tma_pair(uint32_t dst,const void*src,uint32_t bar,bool pred,uint64_t pol){asm volatile("{\n"".reg .pred p;\n""setp.ne.b32 p, %3, 0;\n""@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %4;\n""@p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %4, [%2], %5;\n""}\n"::"r"(dst),"l"(src),"r"(bar),"r"((int)pred),"n"(NP*PAIR_BYTES),"l"(pol):"memory");}
DEV int nth_bit(unsigned m,int n){
for(int i=0;i<n;++i)m&=m-1;return __ffs(m)-1;}constexpr int W2PF=@W2PF@,USMEM=@USMEM@,TPRO=@TPRO@,FASTF=@FASTF@,EARLYPF=@EARLYPF@,XPF=@XPF@;template<bool EF,bool TINY,bool F6>
__global__ void __launch_bounds__(THREADS,1)splitk_kernel(const Params p){
extern __shared__ __align__(1024)uint4 smem[];__shared__ int s_routes[257*TOPK];__shared__ Chunk s_chunks[MAX_CHUNKS];__shared__ int s_cnt[MAX_LOCAL],s_off[MAX_LOCAL+1],s_coff[MAX_LOCAL+1],s_cur[MAX_LOCAL];__shared__ __align__(8)uint64_t s_bar[SK_WARPS*NBAR];const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t4=lane&3;const uint32_t bar0=smem_u32(s_bar+warp*NBAR),sync0=smem_u32(smem)+SMEM_SYNC;TR(0);if constexpr(TINY&&XPF)if(tid==0){
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p.x), "r"(p.n_slots / TOPK * H * 2) : "memory");
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.gs13+p.local_start),"r"(128):"memory");asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.gs2+p.local_start),"r"(128):"memory");if(F6)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(reinterpret_cast<uintptr_t>(p.cst+2*p.local_start)&~(uintptr_t)15),"r"(8*MAX_LOCAL+16):"memory");}constexpr int GAP=@GAP@,VCH=SLICES+GAP;auto real_of=[&](int v){return v/VCH*SLICES+min(v%VCH,SLICES);};int u0,u1;
  if constexpr (TINY && TPRO) {
    const int myid = lane < p.n_slots ? __ldg(p.ids + lane) : -1;
    float g13 = 0.f, g2 = 0.f;
uint32_t c13v=0u,c2v=0u;if(warp==0&&lane<p.n_local){g13=__ldg(p.gs13+p.local_start+lane);g2=__ldg(p.gs2+p.local_start+lane);if(F6){c13v=__ldg(p.cst+2*(p.local_start+lane));c2v=__ldg(p.cst+2*(p.local_start+lane)+1);}}if(lane==0){
#pragma unroll
for(int s=0;s<NBAR;++s)mbar_init(bar0+8*s,1);if(warp==0){mbar_init(sync0,THREADS);mbar_init(sync0+8,THREADS);mbar_init(sync0+16,128);mbar_init(sync0+24,128);}
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    const int el = myid - p.local_start;
const bool loc=myid>=0&&el>=0&&el<p.n_local;const unsigned same=1u<<lane,lt=(1u<<lane)-1;const unsigned leaders=__ballot_sync(0xffffffffu,loc&&(same&lt)==0);const int n_virt=__popc(leaders)*VCH;const int qq=(int)blockIdx.x;const int G_=(int)gridDim.x,hi_=(n_virt+G_-1)/G_,r_=G_*hi_-n_virt;auto vstart=[&](int q){return q<=r_?q*(hi_-1):r_*(hi_-1)+(q-r_)*hi_;};const int t0=real_of(vstart(qq)),t1=real_of(vstart(qq+1));if(USMEM&&tid==0){s_cnt[0]=t0;s_cnt[1]=t1;}u0=t0;u1=t1;if(u0<u1){
const int lead0=nth_bit(leaders,(unsigned)u0/SLICES);
const int e0=__shfl_sync(0xffffffffu,el,lead0);const unsigned grp0=__shfl_sync(0xffffffffu,same,lead0);const unsigned gu0=(unsigned)(p.local_start+e0)*SLICES+(unsigned)u0%SLICES;uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));if constexpr(F6){const uint4*b13=p.w13+(gu0*SK_WARPS+warp)*W13_6;const uint32_t r0=smem_u32(smem+warp*RING_WARP_U4);tma_bytes<G0_6*16>(r0,b13,bar0,lane==0,pol);}else{const uint4*b13=p.w13+(gu0*SK_WARPS+warp)*(KGW*PAIR_U4);
#pragma unroll
for(int j=0;j<KGW;j+=CPG)tma_pair<CPG>(smem_u32(smem+warp*RING_WARP_U4)+j*PAIR_BYTES,b13+j*PAIR_U4,bar0+8*(j/CPG),lane==0,pol);}if(W2PF&&warp==0&&lane==0)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.w2+((unsigned)(p.local_start+e0)*SLICES+(unsigned)u0%SLICES)*SK_WARPS*(DPW*PAIR_U4)),"r"(SK_WARPS*DPW*PAIR_BYTES):"memory");TR(74);
const int tok=nth_bit(grp0,g<__popc(grp0)?g:0)/TOPK;
uint4*xs=reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(smem)+SMEM_RING+SMEM_RED+SMEM_INTER)+warp*KGW*2*32+lane;const uint4*xp=reinterpret_cast<const uint4*>(p.x+(size_t)tok*H)+(F6?2*t4:t4)+8*warp;
#pragma unroll
for(int j=0;j<KGW;++j)
#pragma unroll
for(int kp=0;kp<2;++kp)cp_async16ca(xs+(j*2+kp)*32,xp+8*SK_WARPS*j+(F6?kp:4*kp));cp_async_commit();if constexpr(F6){tma_bytes<G1_6*16>(smem_u32(smem+warp*RING_WARP_U4)+G0_6*16,p.w13+(gu0*SK_WARPS+warp)*W13_6+G0_6,bar0+8,lane==0,pol);}TR(75);}asm volatile("griddepcontrol.launch_dependents;\n":::"memory");if(warp==0){const int my_c=__popc(leaders&((1u<<(__ffs(same)-1))-1));const float s13=__shfl_sync(0xffffffffu,g13,loc?el:0),s2=__shfl_sync(0xffffffffu,g2,loc?el:0);const uint32_t c13=__shfl_sync(0xffffffffu,c13v,loc?el:0),c2=__shfl_sync(0xffffffffu,c2v,loc?el:0);if(loc&&(same&lt)==0)s_chunks[my_c]=Chunk{el,8*my_c,__popc(same),s13*SCALE_POST,s2*SCALE_POST,0,c13,c2};if(loc)s_routes[8*my_c+__popc(same&lt)]=lane;}__syncthreads();if(USMEM){u0=*(volatile int*)&s_cnt[0];u1=*(volatile int*)&s_cnt[1];}TR(1);
  } else {
  if constexpr (TINY && EARLYPF) if (warp == 3) {
    const int myid = lane < p.n_slots ? __ldg(p.ids + lane) : -1;
    const int el = myid - p.local_start;
const bool loc=myid>=0&&el>=0&&el<p.n_local;const unsigned same=__match_any_sync(0xffffffffu,loc?el:-1);const unsigned leaders=__ballot_sync(0xffffffffu,loc&&(same&((1u<<lane)-1))==0);const int n_virt=__popc(leaders)*VCH;const int v0=real_of(n_virt*(int)blockIdx.x/(int)gridDim.x),v1=real_of(n_virt*((int)blockIdx.x+1)/(int)gridDim.x);if(v0<v1){const int e0=__shfl_sync(0xffffffffu,el,nth_bit(leaders,(unsigned)v0/SLICES));if(lane==0){const unsigned un=(unsigned)(p.local_start+e0)*SLICES+(unsigned)v0%SLICES;constexpr unsigned PU13=F6?U13_6:SK_WARPS*KGW*PAIR_U4,PU2=F6?U2_6:SK_WARPS*DPW*PAIR_U4;asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.w13+un*PU13),"r"(PU13*16):"memory");asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.w2+un*PU2),"r"(PU2*16):"memory");if(EARLYPF>1&&v0+1<v1&&((unsigned)(v0+1)%SLICES)!=0)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.w13+(un+1)*PU13),"r"(PU13*16):"memory");}}}if(tid<MAX_LOCAL)s_cnt[tid]=0;if(lane==0){
#pragma unroll
for(int s=0;s<NBAR;++s)mbar_init(bar0+8*s,1);if(warp==0){mbar_init(sync0,THREADS);mbar_init(sync0+8,THREADS);mbar_init(sync0+16,128);mbar_init(sync0+24,128);}
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
__syncthreads();for(int i=tid;i<p.n_slots;i+=THREADS){
    const int e = p.ids[i] - p.local_start;
if(e>=0&&e<p.n_local)atomicAdd(&s_cnt[e],1);}__syncthreads();if(warp==0){const int cnt=lane<p.n_local?s_cnt[lane]:0,nch=(cnt+7)>>3;int ic=cnt,ih=nch;
#pragma unroll
for(int o=1;o<32;o<<=1){const int a=__shfl_up_sync(0xffffffffu,ic,o),b=__shfl_up_sync(0xffffffffu,ih,o);if(lane>=o){ic+=a;ih+=b;}}s_off[lane]=ic-cnt;s_cur[lane]=ic-cnt;s_coff[lane]=ih-nch;if(lane==31){s_off[32]=ic;s_coff[32]=ih;}}__syncthreads();if(warp==0){for(int base=0;base<p.n_slots;base+=32){const int i=base+lane;
      const int e = i < p.n_slots ? p.ids[i] - p.local_start : -1;
const bool loc=e>=0&&e<p.n_local;const unsigned same=__match_any_sync(0xffffffffu,loc?e:-1);const int rank=__popc(same&((1u<<lane)-1));if(loc)s_routes[s_cur[e]+rank]=i;__syncwarp();if(loc&&rank==0)s_cur[e]+=__popc(same);__syncwarp();}}else if(warp==2&&!(TINY&&EARLYPF)){constexpr int VCH9=SLICES+@GAP@;const int nch_all=s_coff[p.n_local];const int v0=nch_all*VCH9*(int)blockIdx.x/(int)gridDim.x;const int u0p=v0/VCH9*SLICES+min(v0%VCH9,SLICES);const int e0=__popc(__ballot_sync(0xffffffffu,lane<p.n_local&&s_coff[lane+1]<=u0p/SLICES));if(lane==0&&e0<p.n_local){const size_t un=(size_t)(p.local_start+e0)*SLICES+u0p%SLICES;constexpr unsigned PU13=F6?U13_6:SK_WARPS*KGW*PAIR_U4,PU2=F6?U2_6:SK_WARPS*DPW*PAIR_U4;asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.w13+un*PU13),"r"(PU13*16):"memory");asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.w2+un*PU2),"r"(PU2*16):"memory");}}else if(warp==1){for(int e=lane;e<p.n_local;e+=32)for(int c=0;c<s_coff[e+1]-s_coff[e];++c)s_chunks[s_coff[e]+c]=Chunk{e,s_off[e]+8*c,min(8,s_cnt[e]-8*c),p.gs13[p.local_start+e]*SCALE_POST,p.gs2[p.local_start+e]*SCALE_POST,s_cnt[e]>8,F6?p.cst[2*(p.local_start+e)]:0u,F6?p.cst[2*(p.local_start+e)+1]:0u};}__syncthreads();TR(1);asm volatile("griddepcontrol.launch_dependents;\n":::"memory");const int n_virt=s_coff[p.n_local]*VCH;u0=real_of(n_virt*(int)blockIdx.x/(int)gridDim.x),u1=real_of(n_virt*((int)blockIdx.x+1)/(int)gridDim.x);}TRV(94,u0);TRV(95,u1);TR(72);if(u0>=u1){TR(92);return;}const uint4*ring=smem+warp*RING_WARP_U4;const uint32_t ring0=smem_u32(ring);float*red=reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(smem)+SMEM_RING)+lane;bf16*inter=reinterpret_cast<bf16*>(reinterpret_cast<uint8_t*>(smem)+SMEM_RING+SMEM_RED);const uint32_t sor=p.sor,zero=p.zero;const bool leader=lane==0;uint64_t pol_f,pol_n;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol_f));asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pol_n));TR(73);auto pol_of=[&](int u){return EF?pol_f:(s_chunks[(unsigned)u/SLICES].multi?pol_n:pol_f);};uint4*xs=reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(smem)+SMEM_RING+SMEM_RED+SMEM_INTER)+warp*KGW*2*32+lane;auto stage_x=[&](int uu){const Chunk c=s_chunks[(unsigned)uu/SLICES];
const int tok=s_routes[c.off+(g<c.m?g:0)]/TOPK;
const uint4*xp=reinterpret_cast<const uint4*>(p.x+(size_t)tok*H)+(F6?2*t4:t4)+8*warp;
#pragma unroll
for(int j=0;j<KGW;++j)
#pragma unroll
for(int kp=0;kp<2;++kp)cp_async16ca(xs+(j*2+kp)*32,xp+8*SK_WARPS*j+(F6?kp:4*kp));cp_async_commit();};auto gu_of=[&](int u){return(unsigned)(p.local_start+s_chunks[(unsigned)u/SLICES].e)*SLICES+(unsigned)u%SLICES;};constexpr unsigned WU13=F6?W13_6:KGW*PAIR_U4;const unsigned dl2=F6?4u*(warp&1):0u;auto w13_at=[&](unsigned gu){return p.w13+(gu*SK_WARPS+warp)*WU13;};
auto w2_at=[&](unsigned gu){return F6?p.w2+((gu*SK_WARPS+warp)*D_6-dl2):p.w2+(gu*SK_WARPS+warp)*(DPW*PAIR_U4);};
if constexpr(!(TINY&&TPRO)){const uint4*b13=w13_at(gu_of(u0));if constexpr(F6){tma_bytes<G0_6*16>(ring0,b13,bar0,leader,pol_of(u0));tma_bytes<G1_6*16>(ring0+G0_6*16,b13+G0_6,bar0+8,leader,pol_of(u0));}else{
#pragma unroll
for(int j=0;j<KGW;j+=CPG)tma_pair<CPG>(ring0+j*PAIR_BYTES,b13+j*PAIR_U4,bar0+8*(j/CPG),leader,pol_of(u0));}TR(74);stage_x(u0);TR(75);}float acc2[RBW][4];
#pragma unroll
for(int i=0;i<RBW;++i)acc2[i][0]=acc2[i][1]=acc2[i][2]=acc2[i][3]=0.f;const int n_it=u1-u0;constexpr unsigned U13=SK_WARPS*WU13;static_assert(DPW*2==KGW,"a warp's w2 share is half its w13 share");auto o13_of=[&](int uu){return gu_of(uu)*U13+(unsigned)warp*WU13;};auto multi_of=[&](int uu){return EF?0u:(unsigned)(s_chunks[(unsigned)uu/SLICES].multi!=0);};unsigned o_c=o13_of(u0),o_n=u0+1<u1?o13_of(u0+1):0u;unsigned mm=multi_of(u0)|(u0+1<u1?multi_of(u0+1)<<1:0u);for(int k=0;k<=n_it;++k){const int u=u0+k;const bool has_p1=u<u1,has_p2=k>0,pre_p1=u+1<u1;
const uint4*n13=(CARRY&&!EF)?p.w13+o_n:(pre_p1?w13_at(gu_of(u+1)):p.w13);
const uint4*n2=(CARRY&&!EF)?p.w2+((o_c>>1)-dl2):(has_p1?w2_at(gu_of(u)):p.w2);
const uint64_t pol13=CARRY?((mm&2u)?pol_n:pol_f):(pre_p1?pol_of(u+1):pol_f);const uint64_t pol2=CARRY?((mm&1u)?pol_n:pol_f):(has_p1?pol_of(u):pol_f);float*rk=red+(k&1)*SK_WARPS*8*32;if(has_p1){float acc1[2][4];
#pragma unroll
for(int r=0;r<2;++r)acc1[r][0]=acc1[r][1]=acc1[r][2]=acc1[r][3]=0.f;if(k==0)TR(76);cp_async_wait<0>();if(k==0)TR(82);uint32_t prev=0;uint32_t wa=0,wb=0,wc=0;const uint32_t c13=F6?s_chunks[(unsigned)u/SLICES].c13:0u;
#pragma unroll
for(int j=0;j<KGW;++j){uint2 b[4];{const uint4 b01=xs[(2*j)*32],b23=xs[(2*j+1)*32];b[0]=make_uint2(b01.x,b01.y);b[1]=make_uint2(b01.z,b01.w);b[2]=make_uint2(b23.x,b23.y);b[3]=make_uint2(b23.z,b23.w);}if(j%CPG==0)mbar_wait(bar0+8*(j/CPG),k&1);if(k==0&&j==0)TR(83);if(k==0&&j==KGW-CPG)TR(84);uint4 a[2];uint32_t sc1[2];uint2 s2;uint32_t dep;if constexpr(F6){const int o=(j>=2?G0_6:0)+(j&1)*CODE_U4;a[0]=ring[o+lane];a[1]=ring[o+32+lane];if(j==0){const uint2 v=reinterpret_cast<const uint2*>(ring+2*CODE_U4)[lane];wa=v.x;wb=v.y;wc=reinterpret_cast<const uint32_t*>(ring+2*CODE_U4+16)[lane];}dep=wa|wc;if(j==0){sc1[0]=(wa&0x000F000Fu)*p.k16+((wb&0x00030003u)*p.k256+c13);sc1[1]=(wc&0x000F000Fu)*p.k64+((wb&0x000C000Cu)*p.k4+c13);}else{const uint32_t w=j==1?wa:j==2?wb:wc;sc1[0]=(w&F6M)|c13;sc1[1]=(__umulhi(w,1u<<26)&F6M)|c13;}}else{a[0]=ring[j*PAIR_U4+lane];a[1]=ring[j*PAIR_U4+32+lane];s2=reinterpret_cast<const uint2*>(ring+j*PAIR_U4+64)[2*g+(t4>>1)];dep=s2.x;}if(j%CPG==CPG-1){const uint32_t z=(prev|a[0].x|a[1].x|dep)&zero;if constexpr(F6){if(j/CPG==0)tma_bytes<G0_6*16>(ring0+z,n13,bar0,leader&&pre_p1,pol13);else tma_bytes<G1_6*16>(ring0+G0_6*16+z,n13+G0_6,bar0+8,leader&&pre_p1,pol13);}else{tma_pair<CPG>(ring0+(j-CPG+1)*PAIR_BYTES+z,n13+(j-CPG+1)*PAIR_U4,bar0+8*(j/CPG),leader&&pre_p1,pol13);}}prev=(j%CPG==CPG-1)?0u:prev|a[0].x;uint32_t scl[2][2];
#pragma unroll
for(int r=0;r<2;++r){if constexpr(F6){scl[r][0]=scl[r][1]=sc1[r];}else{const uint32_t sw=r?s2.y:s2.x;scl[r][0]=scales_even(sw,sor);scl[r][1]=scales_odd(sw,sor);}}
#pragma unroll
for(int kk=0;kk<4;++kk){
#pragma unroll
for(int r=0;r<2;++r){uint32_t pf[4];dequant_codes(kk==0?a[r].x:kk==1?a[r].y:kk==2?a[r].z:a[r].w,pf);scale_fragment(pf,scl[r][kk>>1]);mma_bf16(acc1[r],pf,b[kk].x,b[kk].y);}}}
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int i=0;i<4;++i)rk[((warp*2+r)*4+i)*32]=acc1[r][i];mbar_arrive(sync0+8*(k&1));}if(k==0)TR(85);if(pre_p1&&(unsigned)(u+1)%SLICES==0){__syncthreads();stage_x(u+1);}if(has_p2){const int v=u-1;mbar_wait(sync0+16+8*((k-1)&1),((k-1)>>1)&1);const uint2 bi=*reinterpret_cast<const uint2*>(inter+((k-1)&1)*128+g*16+4*t4);uint32_t prev=0;uint32_t d6[4];uint32_t sdep=0;
#pragma unroll
for(int q=0;q<DPW;++q){if(q%CPD==0)mbar_wait(bar0+8*(KGW/CPG+q/CPD),(k-1)&1);uint4 a[2];uint4 s4;uint32_t dep;if constexpr(F6){const int o=DS_6+dl2+q*CODE_U4;a[0]=ring[o+lane];a[1]=ring[o+32+lane];if(q==0){const uint32_t c2=s_chunks[(unsigned)(u-1)/SLICES].c2;const uint32_t ow=reinterpret_cast<const uint32_t*>(ring+DS_6+dl2+2*CODE_U4)[lane];const uint32_t ws=reinterpret_cast<const uint32_t*>(ring+DS_6+dl2+2*CODE_U4+8)[lane>>1];const uint32_t sr=__funnelshift_r(ws,ws,8*(lane&1));d6[0]=(ow&F6M)|c2;d6[1]=(__umulhi(ow,1u<<26)&F6M)|c2;d6[2]=((sr*p.k4)&F6M)|c2;d6[3]=(ow&0x000F000Fu)*p.k16+((sr&0x00030003u)*p.k256+c2);sdep=ow|ws;}dep=sdep;}else{a[0]=ring[(KGW+q)*PAIR_U4+lane];a[1]=ring[(KGW+q)*PAIR_U4+32+lane];s4=ring[(KGW+q)*PAIR_U4+64+g];dep=s4.x;}if(q%CPD==CPD-1){const uint32_t z=(prev|a[0].x|a[1].x|dep)&zero;if constexpr(F6)tma_bytes<CD_6*16>(ring0+DS_6*16+z,n2,bar0+8*(KGW/CPG),leader&&has_p1,pol2);else tma_pair<CPD>(ring0+(KGW+q-CPD+1)*PAIR_BYTES+z,n2+(q-CPD+1)*PAIR_U4,bar0+8*(KGW/CPG+q/CPD),leader&&has_p1,pol2);}prev=(q%CPD==CPD-1)?0u:prev|a[0].x;
#pragma unroll
for(int j=0;j<4;++j){
#pragma unroll
for(int h=0;h<2;++h){uint32_t pf[4];dequant_codes(j==0?a[h].x:j==1?a[h].y:j==2?a[h].z:a[h].w,pf);uint32_t m;if constexpr(F6){const int i=8*q+2*j+h;m=__shfl_sync(0xffffffffu,d6[i>>2],i&3,4);}else{const uint32_t sw=(j>>1)?(h?s4.w:s4.y):(h?s4.z:s4.x);m=(j&1)?scales_odd(sw,sor):scales_even(sw,sor);}scale_fragment(pf,m);mma_bf16(acc2[(2*q+h)*4+j],pf,bi.x,bi.y);}}}if(u<u1&&(unsigned)u%SLICES==0){const Chunk c=s_chunks[(unsigned)v/SLICES];const float sc=c.s2;const int n0=2*t4,n1=2*t4+1;
float*y0=n0<c.m?p.y+(size_t)s_routes[c.off+n0]*H:nullptr;
float*y1=n1<c.m?p.y+(size_t)s_routes[c.off+n1]*H:nullptr;
#pragma unroll
for(int i=0;i<RBW;++i){const int row=(warp*RBW+i)*16+g;if(y0){atomicAdd(y0+row,acc2[i][0]*sc);atomicAdd(y0+row+8,acc2[i][2]*sc);}if(y1){atomicAdd(y1+row,acc2[i][1]*sc);atomicAdd(y1+row+8,acc2[i][3]*sc);}acc2[i][0]=acc2[i][1]=acc2[i][2]=acc2[i][3]=0.f;}}}else{if constexpr(F6){tma_bytes<CD_6*16>(ring0+DS_6*16,n2,bar0+8*(KGW/CPG),leader&&has_p1,pol2);}else{
#pragma unroll
for(int q=0;q<DPW;q+=CPD)tma_pair<CPD>(ring0+(KGW+q)*PAIR_BYTES,n2+q*PAIR_U4,bar0+8*(KGW/CPG+q/CPD),leader&&has_p1,pol2);}}if(has_p1&&(warp>>2)==(k&3)){const int r=(warp>>1)&1,par=warp&1;mbar_wait(sync0+8*(k&1),(k>>1)&1);float gs[SK_WARPS],us[SK_WARPS];
#pragma unroll
for(int w=0;w<SK_WARPS;++w){gs[w]=rk[((w*2+r)*4+par)*32];us[w]=rk[((w*2+r)*4+2+par)*32];}
#pragma unroll
for(int st=1;st<SK_WARPS;st*=2)
#pragma unroll
for(int w=0;w<SK_WARPS;w+=2*st){gs[w]+=gs[w+st];us[w]+=us[w+st];}float gate=gs[0],up=us[0];const float sc=s_chunks[(unsigned)u/SLICES].s13;gate*=sc;up*=sc;inter[(k&1)*128+(2*t4+par)*16+r*8+g]=__float2bfloat16(__fdividef(gate,1.f+__expf(-gate))*up);mbar_arrive(sync0+16+8*(k&1));if(k==0)TR(86);}o_c=o_n;mm>>=1;if(CARRY&&!EF&&u+2<u1){if((unsigned)(u+2)%SLICES==0){o_n=o13_of(u+2);mm|=multi_of(u+2)<<1;}else{o_n+=U13;mm|=(mm&1u)<<1;}}if(k<70)TR(2+k);}{constexpr int R=RBW*16,TS=R+4;static_assert(SK_WARPS*TOPK*TS*4<=SMEM,"the final flush's staging must fit in the dynamic shared memory");const Chunk c=s_chunks[(unsigned)(u1-1)/SLICES];const float sc=c.s2;TR(89);if constexpr(TINY&&FASTF){if((TINY&&TPRO)||c.m==1){float*y0=p.y+(size_t)s_routes[c.off]*H+warp*R+g+8*(t4&1);const bool hi=t4&2,h8=t4&1;
#pragma unroll
for(int q=0;q<RBW/2;++q){const float a0=hi?acc2[2*q+1][0]:acc2[2*q][0],a2=hi?acc2[2*q+1][2]:acc2[2*q][2];atomicAdd(y0+(2*q+(hi?1:0))*16,(h8?a2:a0)*sc);}}else if(FASTF>1&&!(TINY&&TPRO)){static_assert(KGW*2*32*16==R*16,"a warp's x slots hold its rows x 4 routes");float4*xw=reinterpret_cast<float4*>(reinterpret_cast<uint8_t*>(smem)+SMEM_RING+SMEM_RED+SMEM_INTER)+warp*R;if(t4<2){float2*st2=reinterpret_cast<float2*>(xw)+t4;
#pragma unroll
for(int i=0;i<RBW;++i){st2[(i*16+g)*2]=make_float2(acc2[i][0],acc2[i][1]);st2[(i*16+g+8)*2]=make_float2(acc2[i][2],acc2[i][3]);}}__syncwarp();float*y0=p.y+(size_t)s_routes[c.off]*H+warp*R+lane;float*y1=p.y+(size_t)s_routes[c.off+1]*H+warp*R+lane;float*y2=p.y+(size_t)s_routes[c.off+(c.m>2?2:0)]*H+warp*R+lane;float*y3=p.y+(size_t)s_routes[c.off+(c.m>3?3:0)]*H+warp*R+lane;
#pragma unroll
for(int q=0;q<R/32;++q){const float4 v=xw[32*q+lane];atomicAdd(y0+32*q,v.x*sc);atomicAdd(y1+32*q,v.y*sc);if(c.m>2)atomicAdd(y2+32*q,v.z*sc);if(c.m>3)atomicAdd(y3+32*q,v.w*sc);}}if(c.m==1||FASTF>1){
#ifdef H_TRACE
__syncthreads();
#endif
TR(92);return;}}__syncthreads();TR(90);float*st=reinterpret_cast<float*>(smem)+warp*(TOPK*TS);const int n0=2*t4,n1=n0+1;
#pragma unroll
for(int i=0;i<RBW;++i){if(n0<c.m){st[n0*TS+i*16+g]=acc2[i][0];st[n0*TS+i*16+g+8]=acc2[i][2];}if(n1<c.m){st[n1*TS+i*16+g]=acc2[i][1];st[n1*TS+i*16+g+8]=acc2[i][3];}}__syncwarp();
    TR(91);  // (mostly the last down's MMAs finishing: the staging waits on acc2)
for(int n=0;n<c.m;++n){float*yn=p.y+(size_t)s_routes[c.off+n]*H+warp*R+lane;
#pragma unroll
for(int q=0;q<R/32;++q)atomicAdd(yn+32*q,st[n*TS+32*q+lane]*sc);}
#ifdef H_TRACE
__syncthreads();
#endif
TR(92);}}
DEV uint32_t cluster_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));return r;}
DEV void cluster_arrive(){asm volatile("barrier.cluster.arrive.release.aligned;\n":::"memory");}DEV void cluster_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n":::"memory");}
template<int NS>
__global__ void __launch_bounds__(H/8/NS)norm_kernel(const int*ids,const float*tw,float*y,const bf16*norm_w,bf16*out,int local_start,int n_local,u64*trace){constexpr int NT=H/8/NS,NW=NT/32;static_assert(NW==16||(NW>=1&&NW<=8),"warp count");__shared__ float s_red[NW][TOPK];__shared__ __align__(16)float s_recv[XCH_WARP?NS*NW:NS][TOPK];__shared__ __align__(8)uint64_t s_mbar;const int t=blockIdx.x/NS,tid=threadIdx.x,lane=tid&31;const uint32_t rank=NS>1?cluster_rank():0;const int col=(int)rank*(H/NS)+tid*8;
  NTR(0);
  if (NS > 1) {  // arm the barrier for the NS - 1 pushes before any CTA of the cluster can push (all before the wait)
if(tid==0){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"::"r"(smem_u32(&s_mbar)):"memory");asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(&s_mbar)),"r"((XCH_WARP?NS*NW:NS-1)*TOPK*4):"memory");}cluster_arrive();}float w1[8];{const uint4 raw=reinterpret_cast<const uint4*>(norm_w+col)[0];const bf16*wb=reinterpret_cast<const bf16*>(&raw);
#pragma unroll
for(int i=0;i<8;++i)w1[i]=1.f+__bfloat162float(wb[i]);}bool loc[TOPK];float wt[TOPK];
#pragma unroll
for(int k=0;k<TOPK;++k){const int e=ids[t*TOPK+k]-local_start;loc[k]=e>=0&&e<n_local;wt[k]=tw[t*TOPK+k];}if(NS>1)cluster_wait();
#pragma unroll 1
for(int pass=DRY?0:1;pass<2;++pass){const bool go=pass==1;if(go){asm volatile("griddepcontrol.wait;\n":::"memory");NTR(1);}float v[TOPK][8],ss[TOPK];
#pragma unroll
for(int k=0;k<TOPK;++k){const float4*row=reinterpret_cast<const float4*>(y+(size_t)(t*TOPK+k)*H+col);const bool ld=loc[k]&&go;const float4 a=ld?__ldcg(row):make_float4(0.f,0.f,0.f,0.f);const float4 b=ld?__ldcg(row+1):make_float4(0.f,0.f,0.f,0.f);v[k][0]=a.x;v[k][1]=a.y;v[k][2]=a.z;v[k][3]=a.w;v[k][4]=b.x;v[k][5]=b.y;v[k][6]=b.z;v[k][7]=b.w;}
#pragma unroll
for(int k=0;k<TOPK;++k){ss[k]=0.f;if(loc[k]){if(ZERO_EARLY&&go){float4*row=reinterpret_cast<float4*>(y+(size_t)(t*TOPK+k)*H+col);row[0]=row[1]=make_float4(0.f,0.f,0.f,0.f);}
#pragma unroll
for(int i=0;i<8;++i){v[k][i]*=w1[i];ss[k]+=v[k][i]*v[k][i];}}}
#ifdef H_TRACE
{float chk=0.f;
#pragma unroll
for(int k=0;k<TOPK;++k)chk+=v[k][0]+v[k][7];if(chk==12345.f)trace[0]=1;if(go)NTR(2);}
#endif
float r4[4],r2[2],r1;
#pragma unroll
for(int i=0;i<4;++i){const bool hi=lane&16;r4[i]=(hi?ss[i+4]:ss[i])+__shfl_xor_sync(0xffffffffu,hi?ss[i]:ss[i+4],16);}
#pragma unroll
for(int i=0;i<2;++i){const bool hi=lane&8;r2[i]=(hi?r4[i+2]:r4[i])+__shfl_xor_sync(0xffffffffu,hi?r4[i]:r4[i+2],8);}{const bool hi=lane&4;r1=(hi?r2[1]:r2[0])+__shfl_xor_sync(0xffffffffu,hi?r2[0]:r2[1],4);}r1+=__shfl_xor_sync(0xffffffffu,r1,2);r1+=__shfl_xor_sync(0xffffffffu,r1,1);float tot=0.f;if constexpr(NS>1&&XCH_WARP){float pk[TOPK];
#pragma unroll
for(int k=0;k<TOPK;++k)pk[k]=__shfl_sync(0xffffffffu,r1,4*k);if(go&&lane<NS){uint32_t dst,rb;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(dst):"r"(smem_u32(&s_recv[rank*NW+(tid>>5)][0])),"r"((uint32_t)lane));asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rb):"r"(smem_u32(&s_mbar)),"r"((uint32_t)lane));asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2, %3, %4, %5}, [%1];\n"::"r"(dst),"r"(rb),"f"(pk[0]),"f"(pk[1]),"f"(pk[2]),"f"(pk[3]):"memory");asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2, %3, %4, %5}, [%1];\n"::"r"(dst+16),"r"(rb),"f"(pk[4]),"f"(pk[5]),"f"(pk[6]),"f"(pk[7]):"memory");}if(go){asm volatile("{\n"".reg .pred P1;\n""LAB_WAIT:\n""mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n""@P1 bra DONE;\n""bra LAB_WAIT;\n""DONE:\n""}\n"::"r"(smem_u32(&s_mbar)):"memory");
#pragma unroll
for(int r=0;r<NS*NW;++r)tot+=s_recv[r][lane&7];}}else{if((lane&3)==0)s_red[tid>>5][(lane>>2)&7]=r1;__syncthreads();if(NW==16){
#pragma unroll
for(int i=0;i<4;++i)tot+=s_red[4*(lane>>3)+i][lane&7];tot+=__shfl_xor_sync(0xffffffffu,tot,8);tot+=__shfl_xor_sync(0xffffffffu,tot,16);}else{
#pragma unroll
for(int i=0;i<NW;++i)tot+=s_red[i][lane&7];}if(NS>1){float pk[TOPK];
#pragma unroll
for(int k=0;k<TOPK;++k)pk[k]=__shfl_sync(0xffffffffu,tot,k);if(go&&tid<32*((NS+3)/4)&&(tid>>3)<NS&&(tid>>3)!=(int)rank&&(tid&7)==0){uint32_t dst,rb;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(dst):"r"(smem_u32(&s_recv[rank][0])),"r"((uint32_t)(tid>>3)));asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rb):"r"(smem_u32(&s_mbar)),"r"((uint32_t)(tid>>3)));asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2, %3, %4, %5}, [%1];\n"::"r"(dst),"r"(rb),"f"(pk[0]),"f"(pk[1]),"f"(pk[2]),"f"(pk[3]):"memory");asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2, %3, %4, %5}, [%1];\n"::"r"(dst+16),"r"(rb),"f"(pk[4]),"f"(pk[5]),"f"(pk[6]),"f"(pk[7]):"memory");}if(go){asm volatile("{\n"".reg .pred P1;\n""LAB_WAIT:\n""mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n""@P1 bra DONE;\n""bra LAB_WAIT;\n""DONE:\n""}\n"::"r"(smem_u32(&s_mbar)):"memory");
#pragma unroll
for(int r=0;r<NS;++r)if(r!=(int)rank)tot+=s_recv[r][lane&7];}}}if(go)NTR(3);float acc[8];
#pragma unroll
for(int i=0;i<8;++i)acc[i]=0.f;
#pragma unroll
for(int k=0;k<TOPK;++k){const float tk=__shfl_sync(0xffffffffu,tot,k);if(loc[k]){const float sc=wt[k]*rsqrtf(tk/H+1e-8f);
#pragma unroll
for(int i=0;i<8;++i)acc[i]+=v[k][i]*sc;}}uint4 o;bf16*ob=reinterpret_cast<bf16*>(&o);
#pragma unroll
for(int i=0;i<8;++i)ob[i]=__float2bfloat16(acc[i]);if(go)reinterpret_cast<uint4*>(out+(size_t)t*H+col)[0]=o;if(!ZERO_EARLY&&go){
#pragma unroll
for(int k=0;k<TOPK;++k)if(loc[k]){float4*row=reinterpret_cast<float4*>(y+(size_t)(t*TOPK+k)*H+col);row[0]=row[1]=make_float4(0.f,0.f,0.f,0.f);}}if(!go)__syncthreads();}
#ifdef H_TRACE
__syncthreads();NTR(4);
#endif
}
template<int NS>
void launch_norm(cudaStream_t stream, int M, const int* ids, const float* tw, float* y, const bf16* nw,
bf16*out,int local_start,int n_local,u64*trace){constexpr int smem=NS>1?NORM_SMEM:0;static bool attr=false;if(smem&&!attr){cudaFuncSetAttribute(norm_kernel<NS>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);attr=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(M*NS);cfg.blockDim=dim3(H/8/NS);cfg.dynamicSmemBytes=smem;cfg.stream=stream;cudaLaunchAttribute at[2];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;at[1].id=cudaLaunchAttributeClusterDimension;at[1].val.clusterDim.x=NS;at[1].val.clusterDim.y=1;at[1].val.clusterDim.z=1;cfg.attrs=at;cfg.numAttrs=NS>1?2:1;cudaLaunchKernelEx(&cfg,norm_kernel<NS>,ids,tw,y,nw,out,local_start,n_local,trace);}

}  // namespace

torch::Tensor sk_moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13,
torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor norm_w,torch::Tensor scratch,torch::Tensor y,torch::Tensor cst,int64_t local_start,int64_t n_local,int64_t n_ctas,int64_t f6){const at::cuda::CUDAGuard guard(x.device());cudaStream_t stream=at::cuda::getCurrentCUDAStream();const int M=x.size(0);TORCH_CHECK(n_local<=MAX_LOCAL&&M<=257&&x.size(1)==H,"shape outside the prototype's limits");auto out=torch::empty_like(x);static bool attr=false;if(!attr){
    cudaFuncSetAttribute(splitk_kernel<true, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(splitk_kernel<true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(splitk_kernel<false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(splitk_kernel<true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(splitk_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(splitk_kernel<false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
attr=true;}Params p;p.w13=reinterpret_cast<const uint4*>(w13.data_ptr());p.w2=reinterpret_cast<const uint4*>(w2.data_ptr());p.gs13=gs13.data_ptr<float>();p.gs2=gs2.data_ptr<float>();p.cst=reinterpret_cast<const uint32_t*>(cst.data_ptr());p.k4=4;p.k16=16;p.k64=64;p.k256=256;p.x=reinterpret_cast<const bf16*>(x.data_ptr());p.ids=ids.data_ptr<int>();p.y=y.data_ptr<float>();p.n_slots=M*TOPK;p.local_start=(int)local_start;p.n_local=(int)n_local;p.sor=SCALE_OR;p.zero=0;p.trace=nullptr;
#ifdef H_TRACE
p.trace=reinterpret_cast<u64*>(scratch.data_ptr());
#endif
if(f6){if(M<=4)
      splitk_kernel<true, true, true><<<(int)n_ctas, THREADS, SMEM, stream>>>(p);
else if(M<=8)
      splitk_kernel<true, false, true><<<(int)n_ctas, THREADS, SMEM, stream>>>(p);
else
      splitk_kernel<false, false, true><<<(int)n_ctas, THREADS, SMEM, stream>>>(p);
}else{if(M<=4)
      splitk_kernel<true, true, false><<<(int)n_ctas, THREADS, SMEM, stream>>>(p);
else if(M<=8)
      splitk_kernel<true, false, false><<<(int)n_ctas, THREADS, SMEM, stream>>>(p);
else
      splitk_kernel<false, false, false><<<(int)n_ctas, THREADS, SMEM, stream>>>(p);
}static int ns_over=-2;if(ns_over==-2){const char*e=((const char*)nullptr);ns_over=e?atoi(e):-1;}const int ns=ns_over>0?ns_over:M<=NS_SMALL_M?NS_SMALL:M<=NS_MID_M?NS_MID:1;const float*twp=tw.data_ptr<float>();const bf16*nwp=reinterpret_cast<const bf16*>(norm_w.data_ptr());bf16*op=reinterpret_cast<bf16*>(out.data_ptr());if(ns==8)launch_norm<8>(stream,M,p.ids,twp,p.y,nwp,op,(int)local_start,(int)n_local,p.trace);else if(ns==4)launch_norm<4>(stream,M,p.ids,twp,p.y,nwp,op,(int)local_start,(int)n_local,p.trace);else if(ns==2)launch_norm<2>(stream,M,p.ids,twp,p.y,nwp,op,(int)local_start,(int)n_local,p.trace);else launch_norm<1>(stream,M,p.ids,twp,p.y,nwp,op,(int)local_start,(int)n_local,p.trace);return out;}
""";SK_CPP_SRC=r"""
#include <torch/extension.h>
torch::Tensor sk_moe_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor norm_w,torch::Tensor scratch,torch::Tensor y,torch::Tensor cst,int64_t local_start,int64_t n_local,int64_t n_ctas,int64_t f6);
""";_SK_EXT=None
def _src_hash():import hashlib;return hashlib.sha1(open(__file__,"rb").read()).hexdigest()[:10]
def _sk_ext():
 global _SK_EXT,_SK_MODE
 if _SK_EXT is None or _SK_MODE!=_mpdl_mode():_SK_MODE=_mpdl_mode();_SK_EXT=_MPDL_CACHE.get(("sk",)+_SK_MODE)
 if _SK_EXT is None:
  major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch
  try:_SK_EXT=load_inline(name=f"moe_w4a16_skd7aaa574sq0mdcg_{major}{minor}"+("_tr"if TRACE else"")+_mpdl_tag(),cpp_sources=SK_CPP_SRC,cuda_sources=_mpdl_patch(SK_CUDA_SRC.replace("@SK_WARPS@",str(SK_WARPS)).replace("@CPG@",str(CPG)).replace("@CARRY@","true"if CARRY else"false").replace("@CPD@",str(CPD)).replace("@GAP@",str(GAP)).replace("@W2PF@",str(W2PF)).replace("@USMEM@",str(USMEM)).replace("@TPRO@",str(TPRO)).replace("@FASTF@",str(FASTF)).replace("@EARLYPF@",str(EARLYPF)).replace("@XPF@",str(XPF)).replace("@ZE@",str(ZERO_EARLY)).replace("@XW@",str(XCH_WARP)).replace("@DRY@",str(DRY)).replace("@NSMEM@",str(NORM_SMEM)).replace("@NSS@",str(NS_SMALL)).replace("@NSSM@",str(NS_SMALL_M)).replace("@NSM@",str(NS_MID)).replace("@NSMM@",str(NS_MID_M)),"sk"),functions=["sk_moe_forward"],extra_cuda_cflags=["-O3","-lineinfo"]+(["-DH_TRACE"]if TRACE else[]))
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
  _MPDL_CACHE[("sk",)+_SK_MODE]=_SK_EXT
 return _SK_EXT
_SK_CODE_BITS=(((15,8,7,6),(31,24,23,22)),((11,4,3,2),(27,20,19,18)),((5,30,29,28),(21,14,13,12)),((9,10,1,0),(25,26,17,16)))
def _sk_code_table(device):
 table=torch.zeros(4,2,16,dtype=torch.int64)
 for pair,halves in enumerate(_SK_CODE_BITS):
  for half,bits in enumerate(halves):
   for code in range(16):fields=((code>>3)&1,(code>>2)&1,(code>>1)&1,code&1);table[pair,half,code]=sum(f<<b for f,b in zip(fields,bits))
 return table.to(device)
def _sk_encode_scales(sf):
 v=sf.float()
 if torch.isnan(v).any():raise ValueError("NaN block scale")
 bits=v.abs().to(torch.bfloat16).view(torch.int16).to(torch.int32);exp,mant=(bits>>7)&0xFF,(bits>>4)&7;zero=v==0
 if not(((exp>=118)&(exp<=135)&((bits&0xF)==0))|zero).all():raise ValueError("block scale outside E4M3")
 code=(((exp-118).clamp(min=0)<<3)|mant).to(torch.uint8);return code,v<0,zero
def _sk_code_words(packed,sf,row_perm=None):
 pass;rows,k=packed.shape[0],packed.shape[1]*2;codes=torch.stack((packed&0xF,packed>>4),dim=-1).view(rows,k//16,16);enc,neg,zero=_sk_encode_scales(sf);codes=codes^(neg.to(torch.uint8)<<3).unsqueeze(-1);codes=torch.where(zero.unsqueeze(-1),torch.zeros_like(codes),codes);codes=codes.view(rows,k)
 if row_perm is not None:codes,enc=codes[row_perm],enc[row_perm]
 c=codes.view(rows//16,2,8,k//16,4,2,2).long();pair=(torch.arange(2,device=c.device).view(1,2,1,1,1,1,1)+2*torch.arange(2,device=c.device).view(1,1,1,1,1,2,1));half=torch.arange(2,device=c.device).view(1,1,1,1,1,1,2);words=_sk_code_table(c.device)[pair,half,c].sum(dim=(1,5,6));return _sk_xor_encode(words).permute(0,2,1,3).reshape(rows//16,k//16,32),enc
def _sk_xor_encode(c):pass;b=lambda i:(c>>i)&1;w25=b(25);w17=b(17)^w25;w9=b(9)^w17;w1=b(1)^w9;w10=b(10)^b(2);w0=b(0)^b(8);w26=b(26)^b(18);w16=b(16)^b(24);keep=c&~sum(1<<i for i in(25,17,9,1,10,0,26,16));return keep|(w25<<25)|(w17<<17)|(w9<<9)|(w1<<1)|(w10<<10)|(w0<<0)|(w26<<26)|(w16<<16)
def _sk_pack_scales(ev_g,ev_h,od_g,od_h):pass;ev_g,ev_h,od_g,od_h=(v.long()for v in(ev_g,ev_h,od_g,od_h));return(ev_g<<4)|(ev_h<<20)|(od_h<<12)|(od_g>>4)|((od_g&0xF)<<28)
def _sk_i32(words):return torch.where(words>=2**31,words-2**32,words).to(torch.int32)
def _kperm(device):pass;ks=torch.arange(4).view(4,1,1,1);t4=torch.arange(4).view(1,4,1,1);pr=torch.arange(2).view(1,1,2,1);hf=torch.arange(2).view(1,1,1,2);return(32*(ks>>1)+8*t4+4*(ks&1)+2*pr+hf).flatten().to(device)
def _code_words_kperm(packed,sf,row_perm):pass;rows,k=packed.shape[0],packed.shape[1]*2;codes=torch.stack((packed&0xF,packed>>4),dim=-1).view(rows,k//16,16);enc,neg,zero=_sk_encode_scales(sf);codes=codes^(neg.to(torch.uint8)<<3).unsqueeze(-1);codes=torch.where(zero.unsqueeze(-1),torch.zeros_like(codes),codes);codes=codes.view(rows,k);codes,enc=codes[row_perm],enc[row_perm];codes=codes.view(rows,k//64,64)[:,:,_kperm(codes.device)].reshape(rows,k);c=codes.view(rows//16,2,8,k//16,4,2,2).long();pair=(torch.arange(2,device=c.device).view(1,2,1,1,1,1,1)+2*torch.arange(2,device=c.device).view(1,1,1,1,1,2,1));half=torch.arange(2,device=c.device).view(1,1,1,1,1,1,2);words=_sk_code_table(c.device)[pair,half,c].sum(dim=(1,5,6));return _sk_xor_encode(words).permute(0,2,1,3).reshape(rows//16,k//16,32),enc
def _sk_repack_w13(packed,sf,order):pass;words,enc=_code_words_kperm(packed,sf,order);nrb,nks=words.shape[0],words.shape[1];nkg=nks//4;cw=words.view(nrb,nkg,4,32).permute(0,1,3,2);e=enc.view(nrb,2,8,nkg,2,2);sw=_sk_pack_scales(e[:,0,:,:,0,:],e[:,1,:,:,0,:],e[:,0,:,:,1,:],e[:,1,:,:,1,:]);sw=sw.permute(0,2,1,3);W,J=SK_WARPS,64//SK_WARPS;cw=_sk_i32(cw).contiguous().view(nrb//2,2,J,W,128).permute(0,3,2,1,4);sw=_sk_i32(sw).contiguous().view(nrb//2,2,J,W,8,2).permute(0,3,2,4,5,1);blocks=torch.cat((cw.reshape(nrb//2,W,J,256),sw.reshape(nrb//2,W,J,32)),dim=-1);return blocks.contiguous().view(torch.uint8)
def _repack_w13_A(packed,sf,order):pass;words,enc=_sk_code_words(packed,sf,order);nrb,nks=words.shape[0],words.shape[1];cw=words.view(nrb,nks//4,4,32).permute(0,1,3,2);e=enc.view(nrb,2,8,nks//4,2,2);sw=_sk_pack_scales(e[:,0,...,0],e[:,1,...,0],e[:,0,...,1],e[:,1,...,1]);sw=sw.permute(0,2,1,3);W,J=SK_WARPS,64//SK_WARPS;cw=_sk_i32(cw).contiguous().view(nrb//2,2,J,W,128).permute(0,3,2,1,4);sw=_sk_i32(sw).contiguous().view(nrb//2,2,J,W,8,2).permute(0,3,2,4,1,5);blocks=torch.cat((cw.reshape(nrb//2,W,J,256),sw.reshape(nrb//2,W,J,32)),dim=-1);return blocks.contiguous().view(torch.uint8)
def _sk_repack_w2(packed,sf):pass;words,enc=_sk_code_words(packed,sf);nrb,nks=words.shape[0],words.shape[1];W,B=SK_WARPS,64//SK_WARPS;cw=words.view(W,B,4,nks,32).permute(3,0,1,4,2);e=enc.view(W,B,2,2,2,8,nks);sw=_sk_pack_scales(e[:,:,:,0,0],e[:,:,:,0,1],e[:,:,:,1,0],e[:,:,:,1,1]);sw=sw.permute(4,0,1,3,2);cw=_sk_i32(cw).contiguous().view(nks,W,B//2,256);sw=_sk_i32(sw).contiguous().view(nks,W,B//2,2,8,2).permute(0,1,2,4,3,5).reshape(nks,W,B//2,32);return torch.cat((cw,sw),dim=-1).contiguous().view(torch.uint8)
def _sk_gate_up_order(d_expert,device):block=torch.arange(d_expert//8,device=device).view(-1,1)*8+torch.arange(8,device=device);return torch.cat((block,block+d_expert),dim=1).flatten()
def _repack_w13_d(packed,sf,order):pass;words,enc=_code_words_kperm_d(packed,sf,order);nrb,nks=words.shape[0],words.shape[1];nkg=nks//4;W,J=SK_WARPS,64//SK_WARPS;cw=words.view(nrb,nkg,4,32).permute(0,1,3,2);e=enc.view(nrb//2,2,2,8,J,W,4);sw=_sk_pack_scales(e[:,0,0],e[:,0,1],e[:,1,0],e[:,1,1]);sw=sw.permute(0,3,2,1,4).reshape(nrb//2,W,J,32);cw=_sk_i32(cw).contiguous().view(nrb//2,2,J,W,128).permute(0,3,2,1,4);blocks=torch.cat((cw.reshape(nrb//2,W,J,256),_sk_i32(sw).contiguous()),dim=-1);return blocks.contiguous().view(torch.uint8)
def _kperm_d(device):pass;ks=torch.arange(4).view(4,1,1,1);t4=torch.arange(4).view(1,4,1,1);pr=torch.arange(2).view(1,1,2,1);hf=torch.arange(2).view(1,1,1,2);return(16*t4+4*ks+2*pr+hf).flatten().to(device)
def _code_words_kperm_d(packed,sf,row_perm):pass;rows,k=packed.shape[0],packed.shape[1]*2;codes=torch.stack((packed&0xF,packed>>4),dim=-1).view(rows,k//16,16);enc,neg,zero=_sk_encode_scales(sf);codes=codes^(neg.to(torch.uint8)<<3).unsqueeze(-1);codes=torch.where(zero.unsqueeze(-1),torch.zeros_like(codes),codes);codes=codes.view(rows,k);codes,enc=codes[row_perm],enc[row_perm];codes=codes.view(rows,k//64,64)[:,:,_kperm_d(codes.device)].reshape(rows,k);c=codes.view(rows//16,2,8,k//16,4,2,2).long();pair=(torch.arange(2,device=c.device).view(1,2,1,1,1,1,1)+2*torch.arange(2,device=c.device).view(1,1,1,1,1,2,1));half=torch.arange(2,device=c.device).view(1,1,1,1,1,1,2);words=_sk_code_table(c.device)[pair,half,c].sum(dim=(1,5,6));return _sk_xor_encode(words).permute(0,2,1,3).reshape(rows//16,k//16,32),enc
def _f6_window(sf):
 pass;enc,_,zero=_sk_encode_scales(sf);c=enc.long()[~zero]
 if c.numel()==0:return 0,0
 lo,hi=int(c.min())//8*8,int(c.max())
 if hi-lo>63:return None
 t=(-(lo//8))%8;base=lo+8*t;assert base%64==0 and hi+8*t-base<=63 and hi+8*t<=247;return t,base
def _f6_const(base):pass;c=0x7000+(base<<4);assert c&0x3FF==0 and c<0x8000;return c*0x10001
def _f6_index(sf,t,base,row_perm=None):
 pass;enc,_,zero=_sk_encode_scales(sf);idx=torch.where(zero,torch.zeros_like(enc,dtype=torch.long),enc.long()+8*t-base)
 if row_perm is not None:idx=idx[row_perm]
 assert int(idx.min())>=0 and int(idx.max())<=63,"block scales outside the F6 window";return idx
def _pat6(lo,hi):return lo|(hi<<16)
def _repack_w13_f6(packed,sf,order,t,base):pass;words,_=_code_words_kperm_d(packed,sf,order);idx=_f6_index(sf,t,base,order);nrb,nks=words.shape[0],words.shape[1];nrg,W,J=nrb//2,SK_WARPS,64//SK_WARPS;cw=words.view(nrb,nks//4,4,32).permute(0,1,3,2);cw=_sk_i32(cw).contiguous().view(nrg,2,J,W,128).permute(0,3,2,1,4).reshape(nrg,W,J,256);m=idx.view(nrg,2,2,8,J,W,4).permute(0,5,3,6,4,1,2).reshape(nrg,W,32,8,2);pt=_pat6(m[...,0],m[...,1]);A=(pt[...,0]&0x000F000F)|(pt[...,2]<<4)|(pt[...,3]<<10);B=((pt[...,0]>>4)&0x00030003)|((pt[...,1]&0x00030003)<<2)|(pt[...,4]<<4)|(pt[...,5]<<10);C=((pt[...,1]>>2)&0x000F000F)|(pt[...,6]<<4)|(pt[...,7]<<10);sblk=_sk_i32(torch.cat((torch.stack((A,B),dim=-1).reshape(nrg,W,64),C),dim=-1));out=torch.cat((cw[:,:,0],cw[:,:,1],sblk,cw[:,:,2],cw[:,:,3]),dim=-1);return out.contiguous().view(torch.uint8).view(nrg,W,4480)
def _repack_w2_f6(packed,sf,t,base):pass;words,_=_sk_code_words(packed,sf);idx=_f6_index(sf,t,base);nks,W,B=words.shape[1],SK_WARPS,64//SK_WARPS;cw=words.view(W,B,4,nks,32).permute(3,0,1,4,2);cw=_sk_i32(cw).contiguous().view(nks,W,B//2,256);m=idx.view(W,2,2,4,2,8,nks).permute(6,0,5,1,3,2,4).reshape(nks,W,8,16,2);m=m.view(nks,W,8,4,4,2).transpose(3,4);pt=_pat6(m[...,0],m[...,1]);O=(pt[...,3]&0x000F000F)|(pt[...,0]<<4)|(pt[...,1]<<10);sl=((pt[...,3]>>4)&0x00030003)|(pt[...,2]<<2);S=sl[...,0::2]|_rotl(sl[...,1::2],8);sblk=_sk_i32(torch.cat((O.reshape(nks,W,32),S.reshape(nks,W,16)),dim=-1));return torch.cat((cw[:,:,0],cw[:,:,1],sblk),dim=-1).contiguous().view(torch.uint8)
def _rotl(v,r):return((v<<r)|(v>>(32-r)))&0xFFFFFFFF if r else v
def _sk_prepare(weights:Weights):
 w13,w2=weights["w13"],weights["w2"];n_exp,two_i,h_half=w13.shape;d_expert=two_i//2;order=_sk_gate_up_order(d_expert,w13.device);win13=[None if FORCE_F8 else _f6_window(weights["w13_sf"][e])for e in range(n_exp)];win2=[None if FORCE_F8 else _f6_window(weights["w2_sf"][e])for e in range(n_exp)];bad=[0]
 for e in range(n_exp):bad.append(bad[-1]+(win13[e]is None or win2[e]is None))
 state={"bad":bad};gs13,gs2=weights["w13_gs"].float().contiguous(),weights["w2_gs"].float().contiguous()
 if bad[-1]<n_exp:
  W13f=torch.zeros((n_exp,256,SK_WARPS,4480),dtype=torch.uint8,device=w13.device);W2f=torch.zeros((n_exp,256,SK_WARPS,2240),dtype=torch.uint8,device=w13.device);cst=torch.zeros(2*n_exp,dtype=torch.int64);sc13,sc2=torch.ones(n_exp,dtype=torch.float64),torch.ones(n_exp,dtype=torch.float64)
  for e in range(n_exp):
   if win13[e]is None or win2[e]is None:continue
   (t13,b13),(t2,b2)=win13[e],win2[e];W13f[e]=_repack_w13_f6(w13[e],weights["w13_sf"][e],order,t13,b13);W2f[e]=_repack_w2_f6(w2[e],weights["w2_sf"][e],t2,b2);cst[2*e],cst[2*e+1]=_f6_const(b13),_f6_const(b2);sc13[e],sc2[e]=2.0**-t13,2.0**-t2
  state.update({"w13_6":W13f,"w2_6":W2f,"cst":torch.where(cst>=2**31,cst-2**32,cst).to(torch.int32).to(w13.device),"gs13_6":(gs13*sc13.to(gs13.device).float()).contiguous(),"gs2_6":(gs2*sc2.to(gs2.device).float()).contiguous()})
 if bad[-1]>0:
  W13=torch.empty((n_exp,256,SK_WARPS,64//SK_WARPS,1152),dtype=torch.uint8,device=w13.device);W2=torch.empty((n_exp,256,SK_WARPS,32//SK_WARPS,1152),dtype=torch.uint8,device=w13.device)
  for e in range(n_exp):W13[e]=_sk_repack_w13(w13[e],weights["w13_sf"][e],order);W2[e]=_sk_repack_w2(w2[e],weights["w2_sf"][e])
  state.update({"w13":W13,"w2":W2})
 _sk_ext();torch.cuda.synchronize();state.update({"gs13":gs13,"gs2":gs2,"cst0":torch.zeros(2*n_exp,dtype=torch.int32,device=w13.device),"norm_w":weights["post_norm_w"].contiguous(),"scratch":torch.zeros((132*96+257*8*8+64)*2 if TRACE else 257*8+4+3*512,dtype=torch.int32,device=w13.device),"y":torch.zeros((257*8,4096),dtype=torch.float32,device=w13.device),"n_ctas":torch.cuda.get_device_properties(w13.device).multi_processor_count,})
 if TRACE:state["trace"]=state["scratch"].view(torch.int64)
 return state
def _sk_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"];ls,lc=cfg["local_start"],cfg["local_count"];bad=state["bad"]
 if bad[ls+lc]==bad[ls]:w13,gs13,w2,gs2,cst,f6=state["w13_6"],state["gs13_6"],state["w2_6"],state["gs2_6"],state["cst"],1
 else:w13,gs13,w2,gs2,cst,f6=state["w13"],state["gs13"],state["w2"],state["gs2"],state["cst0"],0
 return _sk_ext().sk_moe_forward(data["hidden_states"].contiguous(),data["topk_ids"].to(torch.int32).contiguous(),data["topk_weights"].float().contiguous(),w13,gs13,w2,gs2,state["norm_w"],state["scratch"],state["y"],cst,ls,lc,state["n_ctas"],f6)
SK_MAX_M=64;_base_prepare,_base_kernel_fn,_base_ext=prepare,kernel_fn,_ext
def _ext():_sk_ext();return _base_ext()
def prepare(weights:Weights):state=_base_prepare(weights);state["sk"]=_sk_prepare(weights);return state
def kernel_fn(data:Inputs,state)->torch.Tensor:
 if data["hidden_states"].shape[0]<=SK_MAX_M and data["config"]["local_count"]<=32 and"sk"in state:return _sk_kernel_fn(data,state["sk"])
 return _base_kernel_fn(data,state)
import hashlib;import os;from typing import TypedDict;import torch;from torch.utils.cpp_extension import load_inline;G_STAGES=3;G_KG=4;G_PF=0;G_MIX=(2,16,8);G_TAIL=(44,4);G_KS2=1;G_NCW=2;G_GQ=2;G_NB=2;G_MMA_ACC=1;G_MMA_ER=False;G_CLASSES=(("m",8),("m",16),("w",32),("w",48),("w",64))
if False:G_CLASSES=(("m",8),("w",16),("w",32),("w",48),("w",64))
G_D_MODE=2;G_D_ON=G_D_MODE!=0;G_F5_ON=True;G_F5_FORCE_F8=();G_PF_G=1;G_PF_W0=1;G_IPC_PARK=1000000;G_IPC_TMA3=1;G_IPC_ACC=2;G_IPC_UNR=1;G_IPC_SPLIT=0;G_IPC_LA=4;G_IPC_PW3=0;G_IPC_TW=0
def _g_wgmma_src(ns):
 out=["template <int N> DEV void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc);","template <int N> DEV void wgmma_rsp(float* d, const uint32_t (&a)[4], uint64_t desc, uint32_t on);"]
 for n in ns:na=n//2;dregs=",".join(f"%{i}"for i in range(na));aregs=",".join(f"%{na + i}"for i in range(4));outs=", ".join(f'"+f"(d[{i}])'for i in range(na));out.append(f"template <> DEV void wgmma_rs<{n}>(float (&d)[{na}], const uint32_t (&a)[4], uint64_t desc) {{\n"f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{na + 5}, 0;\\n"\n'f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dregs}}}, {{{aregs}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"\n'f"      : {outs}\n"f'      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n}}')
 for n in ns:na=n//2;dregs=",".join(f"%{i}"for i in range(na));aregs=",".join(f"%{na + i}"for i in range(4));outs=", ".join(f'"+f"(d[{i}])'for i in range(na));out.append(f"template <> DEV void wgmma_rsp<{n}>(float* d, const uint32_t (&a)[4], uint64_t desc, uint32_t on) {{\n"f'  asm volatile("{{\\n .reg .pred p, q;\\n setp.ne.b32 p, %{na + 5}, 0;\\n setp.ne.b32 q, %{na + 6}, 0;\\n"\n'f'      "@q wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dregs}}}, {{{aregs}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"\n'f"      : {outs}\n"f'      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1), "r"(on));\n}}')
 return"\n".join(out)
G_CUDA_SRC=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
#ifndef G_TRACE
#define G_TRACE 0
#endif
#define G_TRP(p)(G_TRACE?(p).trace:(u64*)nullptr)
namespace{
constexpr int TOPK=8,H=4096,NL=32,MAXM=256,G_MAXR=MAXM*TOPK;
constexpr int CHMAX=@CHMAX@,MAXCH=NL+G_MAXR/CHMAX,MAXK=(MAXM+CHMAX-1)/CHMAX;constexpr int KS=64,T1=32,T2=16;constexpr int BLKB=576;
constexpr int WSTEP = 16 * BLKB, BMAX = CHMAX * 128;
constexpr int G_KG=@G_KG@,KST=KS/G_KG,STAGE=G_KG*(BMAX+WSTEP);constexpr int CODE5=16*512,SCD=G_KG*CODE5,WSTAGE8D=SCD+8*32*16,WSTAGE5=SCD+8*320;constexpr int WSTAGE6=SCD+8*384;static_assert(WSTAGE6%128==0,"F6-D stage");static_assert(G_KG==4&&WSTAGE5%128==0&&WSTAGE8D==G_KG*WSTEP,"layout D: 4 k-steps per stage, 128-byte copies");constexpr int G_NCW=@G_NCW@,BPW=4/G_NCW,NCT=G_NCW*128,NTHREADS=128+NCT;static_assert(@G_NCW@==2,"helper warps: one per consumer warpgroup");constexpr int S=@G_STAGES@,UQ=4,G_PF=@G_PF@,G_GQ=@G_GQ@;constexpr int G_PF_G=@PFG@,G_PF_W0=@PFW0@;static_assert(!G_PF_G||(S>=3&&8*8192<=STAGE),"G_PF_G: 8 warps x 8 KB of staging in ring slot 2");__shared__ int g_pf_gdone;constexpr int BASE_REGS=(65536/NTHREADS)/8*8,PREG=G_NCW==2?40:32,CREG=G_NCW==2?232:112;static_assert(128*PREG+NCT*CREG<=NTHREADS*BASE_REGS,"setmaxnreg budget");constexpr int UNIT_BYTES=KS*WSTEP;constexpr uint32_t SCALE_MASK=0x0FF00FF0u;constexpr float SCALE_POST=1048576.f;constexpr int SY_QUEUE=0,SY_GATHER=1,SY_DONE2=2,SY_FIN=3,SY_DONE1=16,MW=G_NCW/2,SY_SS=SY_DONE1+MAXCH*2*MW;constexpr int G_KS2=@G_KS2@,SY_KC=SY_SS+G_MAXR;constexpr int TAIL_L=@TAILL@,TKP=@TAILKP@;static_assert(KST%TKP==0,"K parts");constexpr int SY_ITEM=4,SY_D2C=SY_KC+MAXCH*T2*G_NCW;constexpr int SY_WORDS=SY_D2C+MAXCH;constexpr int SY_HDR=64,SY_AREA=(SY_WORDS+63)/64*64,SY_TOTAL=SY_HDR+2*SY_AREA;constexpr int SMEM_DYN=S*STAGE+1024;static_assert(SMEM_DYN+12*1024<=232448,"shared memory");__shared__ int*g_sy;constexpr int TRS=1024;__shared__ int g_tk;__shared__ int g_tkw[8];__shared__ int g_ep;struct GParams{CUtensorMap mx[@NCLS@];CUtensorMap mi[@NCLS@];const uint8_t*W13;const uint8_t*W2;const uint8_t*W13D;const uint8_t*W2D;const uint32_t*f5c;const int*lay;const float*gs13;const float*gs2;const bf16*x;const int*ids;const float*tw;const bf16*norm_w;bf16*xs;bf16*inter;float*z;float*zp;bf16*out;int*sync;u64*trace;int M,local_start,n_local;uint32_t sor;uint32_t zero;u64 code;const CUtensorMap*tzp;int gmode;unsigned code_slice,code_ctas;};DEV uint32_t smem_u32(const void*p){return static_cast<uint32_t>(__cvta_generic_to_shared(p));}DEV uint32_t elect_one(){uint32_t pred=0;asm volatile("{\n .reg .b32 r;\n .reg .pred p;\n elect.sync r|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(pred));return pred;}DEV void mbar_init(uint32_t bar,uint32_t n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(n):"memory");}DEV void mbar_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(bar),"r"(bytes):"memory");}DEV void mbar_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(bar):"memory");}DEV void mbar_arrive_if(uint32_t bar,bool pred){asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"::"r"(bar),"r"((uint32_t)pred):"memory");}DEV void cp_async16(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src):"memory");}DEV void cp_async4(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"::"r"(dst),"l"(src):"memory");}DEV void cp_async_mbar_arrive(uint32_t bar){asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n"::"r"(bar):"memory");}DEV bool mbar_try(uint32_t bar,uint32_t parity){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity):"memory");return ok!=0;}DEV void mbar_wait(uint32_t bar,uint32_t parity){while(!mbar_try(bar,parity)){}}constexpr uint32_t G_IPC_PARK=@IPCPARK@;constexpr int G_IPC_TMA3=@IPCTMA3@,G_IPC_TW=@IPCTW@,G_IPC_ACC=@IPCACC@,G_IPC_UNR=@IPCUNR@,G_IPC_SPLIT=@IPCSPLIT@,G_IPC_LA=@IPCLA@,G_IPC_PW3=@IPCPW3@;__shared__ int g_claim;DEV bool mbar_try_hint(uint32_t bar,uint32_t parity,uint32_t ns){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
:"=r"(ok):"r"(bar),"r"(parity),"r"(ns):"memory");return ok!=0;}DEV void mbar_wait_park(uint32_t bar,uint32_t parity){if(G_IPC_PARK==0){mbar_wait(bar,parity);}else{while(!mbar_try_hint(bar,parity,G_IPC_PARK)){}}}DEV void tma_1d(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}DEV uint64_t l2_policy(){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n":"=l"(pol));return pol;}DEV void tma_1d_hint(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar,uint64_t pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");}DEV void tma_3d(uint32_t dst,const CUtensorMap*map,int c0,int c1,int c2,uint32_t bar){asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"::"r"(dst),"l"(reinterpret_cast<uint64_t>(map)),"r"(c0),"r"(c1),"r"(c2),"r"(bar):"memory");}DEV void tma_2d(uint32_t dst,const CUtensorMap*map,int c0,int c1,uint32_t bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"::"r"(dst),"l"(reinterpret_cast<uint64_t>(map)),"r"(c0),"r"(c1),"r"(bar):"memory");}DEV int ld_acquire(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");return v;}DEV u64 ld_acquire64(const u64*p){u64 v;asm volatile("ld.acquire.gpu.global.b64 %0, [%1];\n":"=l"(v):"l"(p):"memory");return v;}DEV float4 ld_cg4(const float*p){float4 r;asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n":"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w):"l"(p));return r;}DEV float ld_cg1(const float*p){float r;asm volatile("ld.global.cg.f32 %0, [%1];\n":"=f"(r):"l"(p));return r;}DEV void prefetch_l2(const void*src,uint32_t bytes){asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n"::"l"(src),"r"(bytes):"memory");}DEV void red_add_f32(float*p,float v){asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n"::"l"(p),"f"(v):"memory");}DEV int atom_add_s32(int*p,int v){int old;asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(old):"l"(p),"r"(v):"memory");return old;}DEV float ex2_ftz(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;\n":"=f"(y):"f"(x));return y;}template<int NV>DEV void tr_step(float*x,int lane,int mask,int&off,bool&leader){if constexpr(NV%2==0){constexpr int h=NV/2;const bool hi=(lane&mask)!=0;
#pragma unroll
for(int i=0;i<h;++i){const float send=hi?x[i]:x[i+h],keep=hi?x[i+h]:x[i];x[i]=keep+__shfl_xor_sync(0xffffffffu,send,mask);}if(hi)off+=h;}else{
#pragma unroll
for(int i=0;i<NV;++i)x[i]+=__shfl_xor_sync(0xffffffffu,x[i],mask);leader=leader&&!(lane&mask);}}__host__ __device__ constexpr int tr_next(int nv){return nv%2==0?nv/2:nv;}DEV void fence_proxy_global(){asm volatile("fence.proxy.async.global;\n":::"memory");}DEV void named_bar(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}DEV void named_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n"::"r"(id),"r"(n):"memory");}struct Mbox{u64*addr;u64 val;int op;int r0,m,hb,ge,ci;};__shared__ Mbox g_mbox[2];DEV void sig_post(int c,int w,int lane,u64*addr,u64 val,int op){named_bar(10+c,160);if(w==0&&lane==0){g_mbox[c].addr=addr;g_mbox[c].val=val;g_mbox[c].op=op;}named_arrive(8+c,160);}struct GParams;DEV void tail_finish(const GParams&p,const Mbox&mb,int lane);DEV void sig_post_part(int c,int w,int lane,int*cnt,int r0,int m,int hb,int ge,int ci){named_bar(10+c,160);if(w==0&&lane==0){g_mbox[c].addr=reinterpret_cast<u64*>(cnt);g_mbox[c].op=3;g_mbox[c].r0=r0;g_mbox[c].m=m;g_mbox[c].hb=hb;g_mbox[c].ge=ge;g_mbox[c].ci=ci;}named_arrive(8+c,160);}DEV void sig_helper(int c,const GParams&p){const int lane=threadIdx.x&31;named_arrive(10+c,160);for(;;){named_bar(8+c,160);const int op=g_mbox[c].op;u64*const addr=g_mbox[c].addr;const u64 val=g_mbox[c].val;if(op==0)break;if(op==3){int old=0;if(lane==0)asm volatile("fence.acq_rel.gpu;\n atom.acquire.gpu.global.add.s32 %0, [%1], 1;\n":"=r"(old):"l"(addr):"memory");old=__shfl_sync(0xffffffffu,old,0);if(old==TKP-1){Mbox mb;mb.r0=g_mbox[c].r0;mb.m=g_mbox[c].m;mb.hb=g_mbox[c].hb;mb.ge=g_mbox[c].ge;mb.ci=g_mbox[c].ci;__syncwarp();named_arrive(10+c,160);tail_finish(p,mb,lane);continue;}}else if(lane==0){if(op==1)asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.or.b64 [%0], %1;\n"::"l"(addr),"l"(val):"memory");else asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], %1;\n"::"l"(addr),"r"((int)val):"memory");}__syncwarp();named_arrive(10+c,160);}}DEV u64 gtime(){u64 t;asm volatile("mov.u64 %0, %globaltimer;":"=l"(t));return t;}DEV void wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}DEV void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>DEV void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}DEV uint64_t wg_desc(uint32_t saddr){return((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}
@WGMMA@
DEV uint4 lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}DEV uint2 lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n":"=r"(v.x),"=r"(v.y):"r"(a));return v;}DEV uint32_t lds32(uint32_t a){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];\n":"=r"(v):"r"(a));return v;}DEV void mma_bf16(float*d,const uint32_t(&a)[4],uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}DEV void ldsm_x4(uint32_t(&r)[4],uint32_t addr){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(addr));}DEV void pin(uint64_t&v){asm volatile("":"+l"(v));}DEV void pin(uint32_t(&v)[4]){asm volatile("":"+r"(v[0]),"+r"(v[1]),"+r"(v[2]),"+r"(v[3]));}template<int NA>DEV void pinf(float(&v)[NA]){
#pragma unroll
for(int i=0;i<NA;i+=8)asm volatile("":"+f"(v[i]),"+f"(v[i+1]),"+f"(v[i+2]),"+f"(v[i+3]),"+f"(v[i+4]),"+f"(v[i+5]),"+f"(v[i+6]),"+f"(v[i+7])::"memory");}__constant__ uint32_t g_dqk[2]={16u,64u};DEV uint32_t dq_mul(uint32_t w,uint32_t k){uint32_t r;asm("mul.lo.u32 %0, %1, %2;":"=r"(r):"r"(w),"r"(k));return r;}DEV uint32_t dq_rotl10(uint32_t w){uint32_t r;asm("shf.l.wrap.b32 %0, %1, %1, 10;":"=r"(r):"r"(w));return r;}DEV uint32_t dq_shr2(uint32_t w){uint32_t r;asm("shr.u32 %0, %1, 2;":"=r"(r):"r"(w));return r;}DEV void dequant_codes(uint32_t w,uint32_t(&p)[4]){constexpr uint32_t M=0x81C081C0u;p[0]=w&M;p[1]=dq_mul(w,g_dqk[0])&M;p[2]=dq_rotl10(w)&M;p[3]=(dq_mul(w,g_dqk[1])^dq_shr2(w))&M;}DEV uint32_t scales_even(uint32_t u,uint32_t sor){return(u&SCALE_MASK)|sor;}DEV uint32_t scales_odd(uint32_t u,uint32_t sor){return(__funnelshift_l(u,u,8)&SCALE_MASK)|sor;}DEV uint32_t dom5(uint32_t w,int r,uint32_t c){const uint32_t m=r?(0x01F001F0u<<r)|(0x01F001F0u>>(32-r)):0x01F001F0u;const uint32_t x=w&m;return __funnelshift_r(x,x,r)+c;}constexpr uint32_t F6D=0x04000400u,F6M=0x03F003F0u;DEV uint32_t f6r(uint32_t w,int r,uint32_t c){return(__funnelshift_r(w,w,r)&F6M)|c;}DEV uint32_t mult6d(uint32_t o0,uint32_t o1,uint32_t o2,int m,uint32_t c){switch(m){case 0:return(o0&F6M)|c;case 1:return f6r(o0,6,c);case 2:return f6r(o1,4,c);case 3:return f6r(o1,10,c);case 4:return f6r(o2,8,c);case 5:return f6r(o2,30,c);case 6:return f6r((o0&0x000F000Fu)|(o1&~0x000F000Fu),28,c);default:return f6r((o1&0x00C000C0u)|(o2&~0x00C000C0u),2,c);}}DEV uint32_t mult5d(uint32_t o0,uint32_t o1,uint32_t wr,int m,uint32_t c){switch(m){case 0:return dom5(o0,1,c);case 1:return dom5(o0,6,c);case 2:return dom5(o0,11,c);case 3:return dom5(o1,5,c);case 4:return dom5(o1,10,c);case 5:return dom5(o1,31,c);case 6:return dom5(wr,28,c);default:return((o0&0x00100010u)|(wr&0x00E000E0u)|(o1&0x01000100u))+c;}}DEV uint32_t bmul(uint32_t a,bf162 s){bf162 r=__hmul2(*reinterpret_cast<bf162*>(&a),s);return*reinterpret_cast<uint32_t*>(&r);}DEV void scale_fragment(uint32_t(&p)[4],uint32_t s){const bf162 sp=*reinterpret_cast<bf162*>(&s);const bf162 lo=__low2bfloat162(sp),hi=__high2bfloat162(sp);p[0]=bmul(p[0],lo);p[1]=bmul(p[1],hi);p[2]=bmul(p[2],lo);p[3]=bmul(p[3],hi);}struct Rt{int cnt[NL];int off[NL+1];int nch,n1,n2,nh,ntail;int span[2];double rspan[2];unsigned char ch_gb[MAXCH],ch_gk[MAXCH];int ch_e[MAXCH],ch_r0[MAXCH],ch_m[MAXCH];short route_token[G_MAXR];short slot_route[G_MAXR];};constexpr int NCLS=@NCLS@;__host__ __device__ constexpr int cls_n(int c){return @NTERN@;}DEV int cls_of(int m){int c=0;
#pragma unroll
for(int i=0;i<NCLS-1;++i)c+=m>cls_n(i);return c;}struct UnitInfo{int phase,ci,t,e,r0,m,cls,j0,j1;int part;int lay;uint32_t f5;uint32_t cbl[2];float gsl;uint32_t nwl[2];};constexpr int D_MAXCLS=@DMAXCLS@;static_assert(D_MAXCLS==NCLS,"U_b: every unit in layout D");
#define FMT_OF(fl) (((fl) & 2048) ? 3 : ((fl) & 128) ? 1 : 2)
DEV int dperm_pair(int q){return(q&~31)|((q&7)<<2)|((q>>3)&3);}constexpr int MIX_HCLS=@MIXH@,MIX_F1=@MIXF1@,MIX_F2=@MIXF2@;static_assert(G_KS2==1,"mixed order: whole phase-2 units only");static_assert(MIX_HCLS>=1&&MIX_HCLS<=3&&CHMAX>=64,"heavy chunks must be a prefix of the chunk order");
static_assert(T1==32&&T2==16&&MAXK<=4&&(TKP&(TKP-1))==0, "decode: shifts and the small-group multiply");
DEV UnitInfo decode(const Rt&R,int u){UnitInfo x;const int ph=u>=R.n1?1:0,sh=ph?4:5;x.phase=ph;int k=ph?u-R.n1:u;x.part=-1;if(ph){const int tl=R.n2-R.ntail;if(k>=tl){const unsigned kk=(unsigned)(k-tl);k=tl+(int)(kk/TKP);x.part=(int)(kk%TKP);}}const int A=R.nh<<sh,span=R.span[ph];int q=k;if(k<span){const double rs=R.rspan[ph];const int na=__double2int_rd(fma((double)(k*A+span-1),rs,0x1p-20));const int nb=__double2int_rd(fma((double)((k+1)*A+span-1),rs,0x1p-20));q=nb>na?na:A+(k-na);}const int cq=q>>sh,b=R.ch_gb[cq],gk=R.ch_gk[cq],o=q-(b<<sh);
const int mul=gk==1?65536:gk==2?32768:gk==3?21846:16384,tt=(o*mul)>>16;
x.ci=b+(o-tt*gk);x.t=tt;x.j0=x.part>=0?x.part*(KST/TKP):0;x.j1=x.part>=0?x.j0+KST/TKP:KST;x.e=R.ch_e[x.ci];x.r0=R.ch_r0[x.ci];x.m=R.ch_m[x.ci];x.cls=cls_of(x.m);return x;}__shared__ UnitInfo g_qinfo[UQ];__shared__ __align__(16)uint32_t g_qf5[UQ][16];__shared__ float g_qgs[UQ];__shared__ __align__(16)unsigned short g_qnw[UQ][256];
constexpr int RT=NTHREADS-32,NSW=RT/32,RQ=(G_MAXR+RT-1)/RT;
static_assert(NL==32,"grt routing: one expert per lane");
static_assert(RQ==6, "grt routing: six rounds");
static_assert(D_MAXCLS>=NCLS,"grt routing: every route's chunk uses layout D (bit 14)");
DEV void routing_r2(const GParams&p,Rt&R,int*wh,int&me,int&off){
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int n_slots=p.M*TOPK,nq=(n_slots+RT-1)/RT,sw=warp-1,i0=sw*32*nq+lane;
int ev[RQ],hq[RQ],pr[RQ];if(warp>0){
#pragma unroll
for(int q=0;q<RQ;++q){
const int i=i0+32*q;
      ev[q] = (q < nq && i < n_slots) ? __ldg(&p.ids[i]) : -1;
}
asm volatile("" : "+r"(ev[0]), "+r"(ev[1]), "+r"(ev[2]), "+r"(ev[3]), "+r"(ev[4]), "+r"(ev[5]));
const unsigned lt=(1u<<lane)-1u;
int h=0;
#pragma unroll
for(int q=0;q<RQ;++q){
int e=ev[q]-p.local_start;
if(ev[q]<0||e<0||e>=p.n_local)e=-1;
ev[q]=e;
const unsigned vb=__ballot_sync(0xffffffffu,e>=0);
unsigned pm=e>=0?vb:0u,xm=vb;
#pragma unroll
for(int b=0;b<5;++b){
const unsigned bb=__ballot_sync(0xffffffffu,(e>>b)&1);
pm&=((e>>b)&1)?bb:~bb;
xm&=((lane>>b)&1)?bb:~bb;
}
hq[q]=h;pr[q]=__popc(pm&lt);h+=__popc(xm);}wh[sw*32+lane]=h;if(G_TRP(p)&&tid==32)G_TRP(p)[blockIdx.x*TRS+121]=gtime();}__syncthreads();if(G_TRP(p)&&tid==0)G_TRP(p)[blockIdx.x*TRS+122]=gtime();int tot=0,pre=0;
#pragma unroll
for(int w2=0;w2<NSW;++w2){const int c=wh[w2*32+lane];tot+=c;pre+=w2<sw?c:0;}int inc=tot;
#pragma unroll
for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(0xffffffffu,inc,o);if(lane>=o)inc+=v;}me=tot;off=inc-tot;if(warp==0){
if(lane<p.n_local){
R.off[lane]=off;R.cnt[lane]=me;}
if(lane==31)R.off[p.n_local]=inc;
return;}const int base=off+pre;
#pragma unroll
for(int q=0;q<RQ;++q){
const int i=i0+32*q,e=ev[q];const int b=__shfl_sync(0xffffffffu,base+hq[q],e&31);if(q<nq&&i<n_slots){int pos=-1;if(e>=0){pos=b+pr[q];R.route_token[pos]=(short)((i/TOPK)|0x4000);}R.slot_route[i]=(short)pos;}}}
static_assert(CHMAX == 64 && MAXK <= 4, "grt plan: chunk sizes without division");
DEV void plan_r2(const GParams&p,Rt&R,int*kr,const int me,const int off){
const int lane=threadIdx.x&31;
  const int k = (me + CHMAX - 1) >> 6;
const int cs=k<=1?me:k==2?(me+1)>>1:k==3?((me+2)*21846)>>16:(me+3)>>2;
const int ml=me-(k-1)*cs;
static_assert(MAXM<2048&&MAXK<8, "grt plan: key and chunk count in one word");
const unsigned wd=((((unsigned)me<<5)|(31u-lane))<<3)|(unsigned)k;
unsigned*sk=reinterpret_cast<unsigned*>(kr+32);sk[lane]=wd;__syncwarp();int bq[4]={0,0,0,0};
#pragma unroll
for(int j=0;j<8;++j){const uint4 v=reinterpret_cast<const uint4*>(sk)[j];
bq[0]+=v.x>wd?(int)(v.x&7u):0;
bq[1]+=v.y>wd?(int)(v.y&7u):0;
bq[2]+=v.z>wd?(int)(v.z&7u):0;
bq[3]+=v.w>wd?(int)(v.w&7u):0;
}const int base=(bq[0]+bq[1])+(bq[2]+bq[3]);const int nch=__reduce_add_sync(0xffffffffu,k);
for(int c=0;c<k;++c){
R.ch_e[base+c]=lane;R.ch_r0[base+c]=off+c*cs;R.ch_m[base+c]=c<k-1?cs:ml;R.ch_gb[base+c]=(unsigned char)base;R.ch_gk[base+c]=(unsigned char)k;}const int nheavy=__reduce_add_sync(0xffffffffu,(k>0&&cls_of(ml)>=MIX_HCLS)?k:0);
  const int f2 = (p.M > 192 ? 12 : MIX_F2), tl = TAIL_L;
if(lane==0){R.nch=nch;R.nh=nheavy;R.ntail=TKP>1?min(tl,(nch-nheavy)*T2*(16-f2)/16):0;R.n1=nch*T1;R.n2=nch*T2*G_KS2;}if(lane<2){const int ph=lane,T=ph?T2:T1,sp=nheavy*T+(nch-nheavy)*T*(ph?f2:MIX_F1)/16;R.span[ph]=sp;R.rspan[ph]=sp>0?__drcp_rn((double)sp):0.0;}__syncwarp();}template<int FL>DEV void issue_unit(const GParams&p,const UnitInfo&un,int k,uint32_t ring,uint32_t fullb,uint32_t emptyb,uint64_t wpol,int&st,bool&gathered,int par=0){if((G_IPC_SPLIT==1||G_IPC_SPLIT==2)&&un.j1-un.j0<=G_IPC_LA)*reinterpret_cast<volatile int*>(&g_claim)=k+1;
const int ge=p.local_start+un.e;
const bool dl=un.lay!=0;const uint8_t*W=un.phase?(dl?p.W2D:p.W2)+((size_t)ge*T2+un.t)*UNIT_BYTES:(dl?p.W13D:p.W13)+((size_t)ge*T1+un.t)*UNIT_BYTES;
const uint32_t wbytes=un.lay==2?(uint32_t)WSTAGE5:un.lay==3?(uint32_t)WSTAGE6:(uint32_t)(G_KG*WSTEP);
const CUtensorMap*map=un.phase?&p.mi[un.cls]:&p.mx[un.cls];int r0b=un.r0;if(!(FL&4)&&un.m<cls_n(un.cls)){map=p.tzp+((size_t)(un.phase)*G_MAXR+un.r0)*64+un.m;asm volatile("prefetch.tensormap [%0];\n"::"l"(map):"memory");r0b=0;}const uint32_t bytes=wbytes+((FL&4)?0u:(uint32_t)(G_KG*cls_n(un.cls)*128));const u64*maskw=reinterpret_cast<const u64*>(g_sy+SY_DONE1)+un.ci*MW;u64 ready=0;int rword=0;
  u64 pw = 0;
  for (int j = un.j0; j < un.j1; ++j, ++st) {
const int slot=st%S;if((G_IPC_SPLIT==1||G_IPC_SPLIT==2)&&j==un.j1-G_IPC_LA)*reinterpret_cast<volatile int*>(&g_claim)=k+1;if(G_IPC_SPLIT>=2&&(st&1)!=par)continue;if(st>=S){if(FL&64){const long long t0=clock64();mbar_wait_park(emptyb+8*slot,((st/S)-1)&1);pw+=clock64()-t0;}else{mbar_wait_park(emptyb+8*slot,((st/S)-1)&1);}}const uint32_t sb=ring+slot*STAGE;if(G_PF_W0&&st==0)while(*reinterpret_cast<volatile int*>(&g_pf_gdone)==0)__nanosleep(32);mbar_expect_tx(fullb+8*slot,bytes);tma_1d_hint(sb+G_KG*BMAX,W+(size_t)j*wbytes,wbytes,fullb+8*slot,wpol);if(!un.phase){if(!gathered){while(ld_acquire(&g_sy[SY_GATHER])<(int)gridDim.x)__nanosleep(64);fence_proxy_global();gathered=true;}}else{constexpr int NBITS=G_KG*G_NCW/2;const int b0=j*NBITS;const u64 need=(NBITS==64?~0ull:((1ull<<NBITS)-1))<<(b0&63);if(((b0>>6)!=rword)||(ready&need)!=need){rword=b0>>6;while(((ready=ld_acquire64(maskw+rword))&need)!=need)__nanosleep(64);fence_proxy_global();}}if(!(FL&4))
#pragma unroll
for(int g=0;g<(G_IPC_TMA3?1:G_KG);++g){if(G_IPC_TMA3)tma_3d(sb,map,0,r0b,G_KG*j,fullb+8*slot);else tma_2d(sb+g*BMAX,map,64*(G_KG*j+g),r0b,fullb+8*slot);}}if((FL&64)&&G_TRP(p)&&k<36)G_TRP(p)[blockIdx.x*TRS+208+k]=pw;}template<int FL>DEV void producer(const GParams&p,const Rt&R,uint32_t ring,uint32_t fullb,uint32_t emptyb,uint32_t qfull,uint32_t qempty,volatile int*qunit){const int nunits=R.n1+R.n2+R.ntail*(TKP-1);const uint64_t wpol=l2_policy();int st=0;bool gathered=false;for(int k=0;;++k){if((G_IPC_SPLIT==1||G_IPC_SPLIT==2)&&k>0)while(*reinterpret_cast<volatile int*>(&g_claim)<k)__nanosleep(128);int u=k==0?(int)blockIdx.x:(int)gridDim.x+atom_add_s32(&g_sy[SY_QUEUE],1);if(u>=nunits)u=-1;const int q=k%UQ;UnitInfo un;if(u>=0){
un=decode(R,u);
un.f5=0u;un.lay=(FL&256)?__ldg(p.lay+p.local_start+un.e):FMT_OF(FL);}if(k>=UQ)mbar_wait_park(qempty+8*q,((k/UQ)-1)&1);qunit[q]=u;if(u>=0){g_qinfo[q]=un;const int ge0=p.local_start+un.e;cp_async4(smem_u32(&g_qgs[q]),(un.phase?p.gs2:p.gs13)+ge0);if(un.lay==2){const uint4*f=reinterpret_cast<const uint4*>(p.f5c+((size_t)ge0*(T1+T2)+(un.phase?T1:0)+un.t)*16);
#pragma unroll
for(int i=0;i<4;++i)cp_async16(smem_u32(&g_qf5[q][4*i]),f+i);}if(un.phase&&un.part<0){const uint4*nw=reinterpret_cast<const uint4*>(p.norm_w+un.t*256);
#pragma unroll 4
for(int i=0;i<32;++i)cp_async16(smem_u32(&g_qnw[q][8*i]),nw+i);}cp_async_mbar_arrive(qfull+8*q);}mbar_arrive(qfull+8*q);if(u<0)break;if(G_IPC_SPLIT==0||G_IPC_SPLIT==3)issue_unit<FL>(p,un,k,ring,fullb,emptyb,wpol,st,gathered,0);}}template<int FL>DEV void issuer(const GParams&p,uint32_t ring,uint32_t fullb,uint32_t emptyb,uint32_t qfull,uint32_t qempty,volatile int*qunit,int par){const uint64_t wpol=l2_policy();int st=0;bool gathered=false;for(int k=0;;++k){const int q=k%UQ;mbar_wait_park(qfull+8*q,(k/UQ)&1);const int u=qunit[q];const UnitInfo un=g_qinfo[q];mbar_arrive(qempty+8*q);if(u<0)break;issue_unit<FL>(p,un,k,ring,fullb,emptyb,wpol,st,gathered,par);}}DEV void tail_finish(const GParams&p,const Mbox&mb,int lane){constexpr size_t ZPS=(size_t)G_MAXR*H;const int h=mb.hb+4*lane;const float sc=__ldg(p.gs2+mb.ge)*SCALE_POST;const uint2 nw=__ldg(reinterpret_cast<const uint2*>(p.norm_w+h));const bf162 n01=*reinterpret_cast<const bf162*>(&nw.x),n23=*reinterpret_cast<const bf162*>(&nw.y);const float w0=sc*(1.f+__low2float(n01)),w1=sc*(1.f+__high2float(n01)),w2=sc*(1.f+__low2float(n23)),w3=sc*(1.f+__high2float(n23));float*ss=reinterpret_cast<float*>(g_sy+SY_SS);for(int n0=0;n0<mb.m;n0+=2){float4 a[2];
#pragma unroll
for(int v=0;v<2;++v){const size_t off=(size_t)(mb.r0+n0+v)*H+h;a[v]=make_float4(0.f,0.f,0.f,0.f);if(n0+v<mb.m){
#pragma unroll
for(int q=0;q<TKP;++q){const float4 b=ld_cg4(p.zp+q*ZPS+off);a[v].x+=b.x;a[v].y+=b.y;a[v].z+=b.z;a[v].w+=b.w;}}}
#pragma unroll
for(int v=0;v<2;++v){if(n0+v>=mb.m)break;const size_t off=(size_t)(mb.r0+n0+v)*H+h;const float4 zz=make_float4(a[v].x*w0,a[v].y*w1,a[v].z*w2,a[v].w*w3);*reinterpret_cast<float4*>(p.z+off)=zz;float s=zz.x*zz.x+zz.y*zz.y+zz.z*zz.z+zz.w*zz.w;
#pragma unroll
for(int o=16;o;o>>=1)s+=__shfl_xor_sync(0xffffffffu,s,o);if(lane==0)red_add_f32(&ss[mb.r0+n0+v],s);}}__syncwarp();if(lane==0)asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], 1;\n"::"l"(g_sy+SY_D2C+mb.ci):"memory");}template<int N>DEV void unit_epilogue(const GParams&p,const UnitInfo&un,float(&d)[BPW][N/2],int c,int w,int lane);template<int N,int LAY,int FL>DEV void run_unit(const GParams&p,const UnitInfo&un,const uint8_t*ringp,uint32_t ring,uint32_t fullb,uint32_t emptyb,int&st,int c,int w,int lane,u64*wacc){constexpr int NA=N/2;static_assert(LAY>=1&&LAY<=3,"Y: layout D only");(void)ringp;(void)emptyb;float d[BPW][NA];
#pragma unroll
for(int b=0;b<BPW;++b)
#pragma unroll
for(int i=0;i<NA;++i)d[b][i]=0.f;
#pragma unroll
for(int b=0;b<BPW;++b)pinf(d[b]);static_assert(BPW==2,"layout D: two blocks per warp");const int cw=c*4+w;const uint32_t sor=p.sor;uint32_t cb[2]={sor,sor};if constexpr(LAY==2){cb[0]=un.cbl[0];cb[1]=un.cbl[1];}if constexpr(LAY==3){cb[0]=cb[1]=sor+F6D;}const uint32_t wrs=(lane&1)*8;const uint32_t o_code=G_KG*BMAX+(c*4*BPW+w)*512+lane*16;
const uint32_t o_sc=G_KG*BMAX+SCD+(LAY==1?(cw*32+lane)*16:cw*(LAY==3?384:320)+lane*8);
const uint32_t o_ws=G_KG*BMAX+SCD+(LAY==3?cw*384+256+lane*4:cw*320+256+(lane>>1)*4);constexpr int G_NB=@G_NB@;const int s0=st%S;uint32_t so=ring+s0*STAGE,fb=fullb+8*s0,ph=(st/S)&1,pe=fb;const uint32_t fend=fullb+8*S;uint32_t pf[G_NB][G_GQ][BPW][4];uint32_t o_code_r=o_code,o_sc_r=o_sc,o_ws_r=o_ws;uint32_t fullb_r=fullb,fend_r=fend;uint32_t l0_r=lane==0;uint32_t arm=0u;uint32_t wrs_r=wrs;for(int j=un.j0;j<un.j1;++j){asm volatile("":"+r"(o_code_r),"+r"(o_sc_r),"+r"(o_ws_r),"+r"(l0_r),"+r"(fullb_r),"+r"(fend_r),"+r"(wrs_r),"+r"(arm));if((FL&64)&&wacc){const long long t0=clock64();mbar_wait(fb,ph);*wacc+=clock64()-t0;}else{mbar_wait(fb,ph);}uint32_t sd[4]={0u,0u,0u,0u};if constexpr(LAY==1){const uint4 v=lds128(so+o_sc_r);sd[0]=v.x;sd[1]=v.y;sd[2]=v.z;sd[3]=v.w;}else{const uint2 v=lds64(so+o_sc_r);const uint32_t ws=lds32(so+o_ws_r);sd[0]=v.x;sd[1]=v.y;sd[2]=LAY==3?ws:__funnelshift_r(ws,ws,wrs_r);}const uint64_t d0=((uint64_t)0x40000040u<<32)|(((so&0x3FFFFu)>>4)|(1u<<16));uint4 awa[G_KG][BPW];
#pragma unroll
for(int gk=0;gk<G_KG;++gk)
#pragma unroll
for(int b=0;b<BPW;++b)awa[gk][b]=lds128(so+o_code_r+gk*CODE5+b*2048);
#pragma unroll
for(int gk=0;gk<G_KG;++gk){uint4(&aw)[BPW]=awa[gk];uint32_t ms[BPW];
#pragma unroll
for(int b=0;b<BPW;++b){if constexpr(LAY==1){const uint32_t u=sd[b*2+(gk>>1)];ms[b]=(gk&1)?scales_odd(u,sor):scales_even(u,sor);}else{ms[b]=LAY==3?mult6d(sd[0],sd[1],sd[2],2*gk+b,cb[b]):mult5d(sd[0],sd[1],sd[2],2*gk+b,cb[b]);}}
#pragma unroll
for(int kp=0;kp<4/G_GQ;++kp){const int q=gk*(4/G_GQ)+kp;uint32_t(&pq)[G_GQ][BPW][4]=pf[q%G_NB];
#pragma unroll
for(int v=0;v<G_GQ;++v){const int kk=kp*G_GQ+v;
#pragma unroll
for(int b=0;b<BPW;++b){uint32_t(&pa)[4]=pq[v][b];const uint32_t w0=kk==0?aw[b].x:kk==1?aw[b].y:kk==2?aw[b].z:aw[b].w;if(FL&1){pa[0]=w0;pa[1]=w0^1u;pa[2]=w0+3u;pa[3]=w0^5u;}else{dequant_codes(w0,pa);if(FL&32)scale_fragment(pa,sor^(uint32_t)(kk+4*gk+16*b));else scale_fragment(pa,ms[b]);}pin(pa);}}wg_fence();
#pragma unroll
for(int v=0;v<G_GQ;++v){const uint64_t dk=d0+(uint64_t)(((gk*(G_IPC_TMA3?N*128:BMAX))>>4)+2*(kp*G_GQ+v));
#pragma unroll
for(int b=0;b<BPW;++b){if(FL&2){d[b][0]+=__uint_as_float(pq[v][b][0]^pq[v][b][1]^pq[v][b][2]^pq[v][b][3]^(uint32_t)dk);}else{wgmma_rs<N>(d[b],pq[v][b],dk);}}}wg_commit();wg_wait<G_NB-1>();if(q==G_NB-2)mbar_arrive_if(pe+8*S,arm);}}pe=fb;arm=l0_r;so+=STAGE;fb+=8;if(fb==fend_r){so=ring;fb=fullb_r;ph^=1;}}st+=un.j1-un.j0;wg_wait<0>();
#pragma unroll
for(int b=0;b<BPW;++b)pinf(d[b]);if(lane==0)mbar_arrive(pe+8*S);unit_epilogue<N>(p,un,d,c,w,lane);}
// A unit's results: SwiGLU into inter (phase 1) or z = y * (1 + w) and the routes' sums of squares (phase 2),
template<int N>DEV void unit_epilogue(const GParams&p,const UnitInfo&un,float(&d)[BPW][N/2],int c,int w,int lane){const int g=lane>>2,t4=lane&3;const int ge=p.local_start+un.e,r0=un.r0,m=un.m;if(!un.phase){const float sc=un.gsl*SCALE_POST;
#pragma unroll
for(int i=0;i<BPW;++i){const float*dd=d[i];const int f=((un.t*16+c*4*BPW+i*4+w)<<3)+g;const bool odd=g&1;const int n0=2*t4+(odd?1:0);bf16*o=p.inter+(size_t)(r0+n0)*H+(un.lay?2*dperm_pair(f>>1):(f&~1));constexpr float L2E=1.4426950408889634f;
#pragma unroll
for(int nt=0;nt<N/8;++nt){const float g0=dd[4*nt]*sc,g1=dd[4*nt+1]*sc;const float v0=__fdividef(g0,1.f+ex2_ftz(-L2E*g0))*(dd[4*nt+2]*sc);const float v1=__fdividef(g1,1.f+ex2_ftz(-L2E*g1))*(dd[4*nt+3]*sc);const float rv=__shfl_xor_sync(0xffffffffu,odd?v0:v1,4);const bf162 pk=odd?__floats2bfloat162_rn(rv,v1):__floats2bfloat162_rn(v0,rv);if(nt*8+n0<m)*reinterpret_cast<bf162*>(o+(size_t)nt*8*H)=pk;}}fence_proxy_global();const int bit=un.t*G_NCW+c;sig_post(c,w,lane,reinterpret_cast<u64*>(g_sy+SY_DONE1)+un.ci*MW+(bit>>6),1ull<<(bit&63),1);}else if(N<cls_n(MIX_HCLS)&&un.part>=0){
#pragma unroll
for(int i=0;i<BPW;++i){const int h=((un.t*16+c*4*BPW+i*4+w)<<4)+g;float*zq=p.zp+(size_t)un.part*G_MAXR*H+(size_t)r0*H+h;
#pragma unroll
for(int nt=0;nt<N/8;++nt){const int n=nt*8+2*t4;if(n<m){zq[(size_t)n*H]=d[i][4*nt];zq[(size_t)n*H+8]=d[i][4*nt+2];}if(n+1<m){zq[(size_t)(n+1)*H]=d[i][4*nt+1];zq[(size_t)(n+1)*H+8]=d[i][4*nt+3];}}}sig_post_part(c,w,lane,g_sy+SY_KC+(un.ci*T2+un.t)*G_NCW+c,r0,m,un.t*256+c*128,ge,un.ci);}else{if(G_KS2>1){__shared__ int s_old[G_NCW];int*cnt=g_sy+SY_KC+(un.ci*T2+un.t)*G_NCW+c;named_bar(2+c,128);if(w==0&&lane==0)s_old[c]=atomicAdd(cnt,1);named_bar(2+c,128);const int old=s_old[c];
#pragma unroll
for(int i=0;i<BPW;++i){const int h=((un.t*16+c*4*BPW+i*4+w)<<4)+g;float*zq=p.zp+(size_t)r0*H+h;if(old==0){
#pragma unroll
for(int nt=0;nt<N/8;++nt){const int n=nt*8+2*t4;if(n<m){zq[(size_t)n*H]=d[i][4*nt];zq[(size_t)n*H+8]=d[i][4*nt+2];}if(n+1<m){zq[(size_t)(n+1)*H]=d[i][4*nt+1];zq[(size_t)(n+1)*H+8]=d[i][4*nt+3];}}}}if(old==0){__threadfence();named_bar(2+c,128);if(w==0&&lane==0)atomicAdd(cnt,1);return;}if(w==0&&lane==0)while(ld_acquire(cnt)<3)__nanosleep(32);named_bar(2+c,128);
#pragma unroll
for(int i=0;i<BPW;++i){const int h=((un.t*16+c*4*BPW+i*4+w)<<4)+g;const float*zq=p.zp+(size_t)r0*H+h;
#pragma unroll
for(int nt=0;nt<N/8;++nt){const int n=nt*8+2*t4;if(n<m){d[i][4*nt]+=ld_cg1(zq+(size_t)n*H);d[i][4*nt+2]+=ld_cg1(zq+(size_t)n*H+8);}if(n+1<m){d[i][4*nt+1]+=ld_cg1(zq+(size_t)(n+1)*H);d[i][4*nt+3]+=ld_cg1(zq+(size_t)(n+1)*H+8);}}}}const float sc=un.gsl*SCALE_POST;float*ss=reinterpret_cast<float*>(g_sy+SY_SS);float sq[N/8][2];
#pragma unroll
for(int nt=0;nt<N/8;++nt)sq[nt][0]=sq[nt][1]=0.f;
#pragma unroll
for(int i=0;i<BPW;++i){const float*dd=d[i];const int h=((un.t*16+c*4*BPW+i*4+w)<<4)+g;const float wl=sc*(1.f+__uint_as_float(un.nwl[i]<<16)),wh=sc*(1.f+__uint_as_float(un.nwl[i]&0xFFFF0000u));float*o=p.z+(size_t)r0*H+h;
#pragma unroll
for(int nt=0;nt<N/8;++nt){const int n=nt*8+2*t4;const float z00=dd[4*nt]*wl,z01=dd[4*nt+1]*wl,z10=dd[4*nt+2]*wh,z11=dd[4*nt+3]*wh;if(n<m){o[(size_t)n*H]=z00;o[(size_t)n*H+8]=z10;sq[nt][0]+=z00*z00+z10*z10;}if(n+1<m){o[(size_t)(n+1)*H]=z01;o[(size_t)(n+1)*H+8]=z11;sq[nt][1]+=z01*z01+z11*z11;}}}constexpr int V0=N/4,V1=tr_next(V0),V2=tr_next(V1),V3=tr_next(V2);float x[V0];
#pragma unroll
for(int nt=0;nt<N/8;++nt){x[2*nt]=sq[nt][0];x[2*nt+1]=sq[nt][1];}int off=0;bool leader=true;tr_step<V0>(x,lane,4,off,leader);tr_step<V1>(x,lane,8,off,leader);tr_step<V2>(x,lane,16,off,leader);
#pragma unroll
for(int i=0;i<V3;++i){const int v=off+i,n=(v>>1)*8+2*t4+(v&1);if(leader&&n<m)red_add_f32(&ss[r0+n],x[i]);}sig_post(c,w,lane,reinterpret_cast<u64*>(&g_sy[SY_D2C+un.ci]),1,2);}}template<int NT,int LAY,int FL>DEV void run_unit_mma(const GParams&p,const UnitInfo&un,const uint8_t*ringp,uint32_t ring,uint32_t fullb,uint32_t emptyb,int&st,int c,int w,int lane,u64*wacc){constexpr int N=8*NT,NA=N/2;static_assert(LAY>=1&&LAY<=3,"Y: layout D only");static_assert(BPW==2,"layout D: two blocks per warp");(void)ringp;(void)emptyb;float d[BPW][NA];float d2[BPW][G_IPC_ACC>1?NA:1];
#pragma unroll
for(int b=0;b<BPW;++b)
#pragma unroll
for(int i=0;i<NA;++i){d[b][i]=0.f;if(G_IPC_ACC>1)d2[b][i%(G_IPC_ACC>1?NA:1)]=0.f;}const int blk0=c*4*BPW+w,cw=c*4+w;const uint32_t sor=p.sor,zero=p.zero;uint32_t cb[2]={sor,sor};if constexpr(LAY==2){cb[0]=un.cbl[0];cb[1]=un.cbl[1];}if constexpr(LAY==3){cb[0]=cb[1]=sor+F6D;}const uint32_t lsw=lane&7,lq=lane>>3;const uint32_t wrs=(lane&1)*8;const uint32_t o_code=G_KG*BMAX+blk0*512+lane*16;
const uint32_t o_sc=G_KG*BMAX+SCD+(LAY==1?(cw*32+lane)*16:cw*(LAY==3?384:320)+lane*8);
const uint32_t o_ws=G_KG*BMAX+SCD+(LAY==3?cw*384+256+lane*4:cw*320+256+(lane>>1)*4);const uint32_t o_b0=lsw*128+((lq^lsw)<<4),o_b1=lsw*128+(((4+lq)^lsw)<<4);
  u64* const tst = (G_TRP(p) && c == 0 && w == 0 && lane == 0 && g_tk < 60) ? G_TRP(p) + blockIdx.x * TRS + 256 + 4 * g_tk : nullptr;
if(tst){tst[0]=clock64();tst[1]=gtime();}u64*const twp=((FL&64)&&G_TRP(p)&&lane==0&&g_tkw[c*4+w]<30)?G_TRP(p)+blockIdx.x*TRS+512+16*g_tkw[c*4+w]+2*(c*4+w):nullptr;long long tw0=0,twait=0;if(twp)tw0=clock64();const int s0=st%S;uint32_t so=ring+s0*STAGE,fb=fullb+8*s0,ph=(st/S)&1;const uint32_t fend=fullb+8*S;
#pragma unroll G_IPC_UNR
for(int j=un.j0;j<un.j1;++j){if((FL&64)&&(wacc||(G_IPC_TW&&twp))){const long long t0=clock64();mbar_wait(fb,ph);const long long dt=clock64()-t0;if(wacc)*wacc+=dt;twait+=dt;}else{mbar_wait(fb,ph);}uint32_t sd[4]={0u,0u,0u,0u};if constexpr(LAY==1){const uint4 v=lds128(so+o_sc);sd[0]=v.x;sd[1]=v.y;sd[2]=v.z;sd[3]=v.w;}else{const uint2 v=lds64(so+o_sc);const uint32_t ws=lds32(so+o_ws);sd[0]=v.x;sd[1]=v.y;sd[2]=LAY==3?ws:__funnelshift_r(ws,ws,wrs);}uint4 awa[G_KG][BPW];uint32_t bqa[G_KG][2][NT][4];
#pragma unroll
for(int gk=0;gk<G_KG;++gk){
#pragma unroll
for(int b=0;b<BPW;++b)awa[gk][b]=lds128(so+o_code+gk*CODE5+b*2048);
#pragma unroll
for(int kp=0;kp<2;++kp)
#pragma unroll
for(int nt=0;nt<NT;++nt)ldsm_x4(bqa[gk][kp][nt],so+(kp?o_b1:o_b0)+gk*(G_IPC_TMA3?N*128:BMAX)+nt*1024);}
#pragma unroll
for(int gk=0;gk<G_KG;++gk){uint32_t ms[BPW];
#pragma unroll
for(int b=0;b<BPW;++b){if constexpr(LAY==1){const uint32_t u=sd[b*2+(gk>>1)];ms[b]=(gk&1)?scales_odd(u,sor):scales_even(u,sor);}else{ms[b]=LAY==3?mult6d(sd[0],sd[1],sd[2],2*gk+b,cb[b]):mult5d(sd[0],sd[1],sd[2],2*gk+b,cb[b]);}if(FL&8)ms[b]=sor^(uint32_t)(gk+4*b);}
#pragma unroll
for(int kp=0;kp<2;++kp){const uint32_t(&bq)[NT][4]=bqa[gk][kp];
#pragma unroll
for(int v=0;v<2;++v){const int kk=2*kp+v;
#pragma unroll
for(int b=0;b<BPW;++b){uint32_t pa[4];const uint4 aw=awa[gk][b];const uint32_t w0=kk==0?aw.x:kk==1?aw.y:kk==2?aw.z:aw.w;if(FL&1){pa[0]=w0;pa[1]=w0^1u;pa[2]=w0+3u;pa[3]=w0^5u;}else{dequant_codes(w0,pa);if(!(FL&16))scale_fragment(pa,ms[b]);}
#pragma unroll
for(int nt=0;nt<NT;++nt){if(FL&2)d[b][4*nt]+=__uint_as_float(pa[0]^pa[1]^pa[2]^pa[3]^bq[nt][2*v]);else if(G_IPC_ACC>1&&(kk&1))mma_bf16(&d2[b][(4*nt)%(G_IPC_ACC>1?NA:1)],pa,bq[nt][2*v],bq[nt][2*v+1]);else mma_bf16(&d[b][4*nt],pa,bq[nt][2*v],bq[nt][2*v+1]);}}}}}(void)zero;if(lane==0)mbar_arrive(fb+8*S);so+=STAGE;fb+=8;if(fb==fend){so=ring;fb=fullb;ph^=1;}}st+=un.j1-un.j0;if(tst){tst[2]=clock64();tst[3]=gtime();}if(twp){twp[0]=G_IPC_TW?twait:tw0;twp[1]=clock64()-tw0;}if(G_IPC_ACC>1){
#pragma unroll
for(int b=0;b<BPW;++b)
#pragma unroll
for(int i=0;i<NA;++i)d[b][i]+=d2[b][i%(G_IPC_ACC>1?NA:1)];}unit_epilogue<N>(p,un,d,c,w,lane);}template<int FL>DEV void consumer(const GParams&p,const Rt&R,const uint8_t*ringp,uint32_t ring,uint32_t fullb,uint32_t emptyb,uint32_t qfull,uint32_t qempty,volatile int*qunit){const int ctid=threadIdx.x-128,cw=ctid>>5,c=cw>>2,w=cw&3,lane=threadIdx.x&31;constexpr int CPR=512/NCT;u64*tr=G_TRP(p)?G_TRP(p)+blockIdx.x*TRS:nullptr;static_assert(NCT==4*(H/64),"gather: 4 rows of 64-wide groups per pass");(void)CPR;
const int nr=R.off[p.n_local];
const int gi=ctid&63,rs=ctid>>6;if(G_PF_G){
const int hf=cw&1,rs2=cw>>1;
uint4*stg=reinterpret_cast<uint4*>(const_cast<uint8_t*>(ringp)+2*STAGE)+cw*512;
for(int rb=blockIdx.x;rb<nr;rb+=8*gridDim.x){uint4 v[2][8];int rr[2],rtk[2];
#pragma unroll
for(int k=0;k<2;++k){rr[k]=rb+(rs2+4*k)*gridDim.x;rtk[k]=rr[k]<nr?R.route_token[rr[k]]:0;if(rr[k]<nr){const uint4*src=reinterpret_cast<const uint4*>(p.x+(size_t)(rtk[k]&0x3FFF)*H)+hf*256;
#pragma unroll
for(int i=0;i<8;++i)v[k][i]=src[lane+32*i];}}
#pragma unroll
for(int k=0;k<2;++k)if(rr[k]<nr)
#pragma unroll
for(int i=0;i<8;++i)stg[k*256+lane+32*i]=v[k][i];
__syncwarp();
#pragma unroll
for(int k=0;k<2;++k){if(rr[k]<nr){
uint4*dst=reinterpret_cast<uint4*>(p.xs+(size_t)rr[k]*H)+hf*256;
const uint32_t*sw=reinterpret_cast<const uint32_t*>(stg+k*256);
const bool dlk=(rtk[k]&0x4000)!=0;
#pragma unroll
for(int i=0;i<8;++i){
const int o=lane+32*i,b=(o>>3)*32+(o&7);
dst[o]=dlk?make_uint4(sw[b],sw[b+8],sw[b+16],sw[b+24]):stg[k*256+o];
}
}}__syncwarp();}asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}for(int rb=G_PF_G?nr:(int)blockIdx.x;rb<nr;rb+=8*gridDim.x){uint4 v[2][8];bool dl[2];
#pragma unroll
for(int k=0;k<2;++k){const int r=rb+(rs+4*k)*gridDim.x;dl[k]=false;if(r<nr){const int rt=R.route_token[r];dl[k]=(rt&0x4000)!=0;const uint4*src=reinterpret_cast<const uint4*>(p.x+(size_t)(rt&0x3FFF)*H)+gi*8;
#pragma unroll
for(int i=0;i<8;++i)v[k][i]=src[i];}}
#pragma unroll
for(int k=0;k<2;++k){const int r=rb+(rs+4*k)*gridDim.x;if(r<nr){uint4*dst=reinterpret_cast<uint4*>(p.xs+(size_t)r*H)+gi*8;const uint32_t*wv=reinterpret_cast<const uint32_t*>(v[k]);if(dl[k]){
#pragma unroll
for(int i=0;i<8;++i)dst[i]=make_uint4(wv[i],wv[i+8],wv[i+16],wv[i+24]);}else{
#pragma unroll
for(int i=0;i<8;++i)dst[i]=v[k][i];}}}}if(tr&&ctid==0)tr[5]=gtime();asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n"::"n"(CREG));fence_proxy_global();named_bar(1,NCT);if(ctid==0){__threadfence();atomicAdd(&g_sy[SY_GATHER],1);if(G_PF_W0)*reinterpret_cast<volatile int*>(&g_pf_gdone)=1;if(tr)tr[1]=gtime();}int st=0;for(int k=0;;++k){const int q=k%UQ;mbar_wait(qfull+8*q,(k/UQ)&1);const int u=qunit[q];UnitInfo un=g_qinfo[q];un.cbl[0]=g_qf5[q][c*8+w];un.cbl[1]=g_qf5[q][c*8+w+4];un.gsl=g_qgs[q];un.nwl[0]=un.nwl[1]=0u;if(un.phase&&un.part<0){
#pragma unroll
for(int i=0;i<2;++i){const int hl=((c*8+i*4+w)<<4)+(lane>>2);un.nwl[i]=(uint32_t)g_qnw[q][hl]|((uint32_t)g_qnw[q][hl+8]<<16);}}__syncwarp();if(lane==0)mbar_arrive(qempty+8*q);if(u<0)break;if(tr&&ctid==0&&k<36)tr[8+3*k]=(u64)u|((u64)un.m<<16)|((u64)un.phase<<24),tr[9+3*k]=gtime();u64 wsum=0;u64*wp=(G_IPC_TW&&(FL&64)&&tr&&(ctid&127)==0&&k<36)?&wsum:nullptr;if(G_TRACE&&ctid==0)g_tk=k;if(G_TRACE&&lane==0)g_tkw[cw]=k;
switch(un.cls){
@CASES@
}if(tr&&ctid==0&&k<36)tr[10+3*k]=gtime();if(wp&&c<2)tr[128+40*c+k]=wsum;}sig_post(c,w,lane,nullptr,0,0);short*rch=const_cast<short*>(R.route_token);for(int ci=cw;ci<R.nch;ci+=NCT/32)for(int r=R.ch_r0[ci]+lane;r<R.ch_r0[ci]+R.ch_m[ci];r+=32)rch[r]=(short)ci;named_bar(1,NCT);if(tr&&ctid==0)tr[2]=gtime();const float*ss=reinterpret_cast<const float*>(g_sy+SY_SS);for(;;){int item=0;if(lane==0)item=atomicAdd(&g_sy[SY_ITEM],1);item=__shfl_sync(0xffffffffu,item,0);
if(item>=p.M*8)break;
const int t=item>>3;if(lane<TOPK){const int r=R.slot_route[t*TOPK+lane];if(r>=0){const int*cnt=g_sy+SY_D2C+rch[r];while(ld_acquire(cnt)<G_NCW*T2)__nanosleep(64);}}__syncwarp();const float*zt=p.z+(item&7)*512+lane*4;float o[16];
#pragma unroll
for(int i=0;i<16;++i)o[i]=0.f;unsigned mask=0;
#pragma unroll
for(int j=0;j<TOPK;++j)mask|=(R.slot_route[t*TOPK+j]>=0?1u:0u)<<j;while(mask){int rk[4];float twk[4],sk[4];float4 v[4][4];
#pragma unroll
for(int k=0;k<4;++k){const int j=mask?__ffs(mask)-1:-1;mask&=mask-1;rk[k]=j>=0?R.slot_route[t*TOPK+j]:-1;if(rk[k]>=0){
          twk[k] = p.tw[t * TOPK + j];
#pragma unroll
for(int i=0;i<4;++i)v[k][i]=ld_cg4(zt+(size_t)rk[k]*H+128*i);sk[k]=ld_cg1(&ss[rk[k]]);}}
#pragma unroll
for(int k=0;k<4;++k)if(rk[k]>=0){const float kw=twk[k]*rsqrtf(sk[k]*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int i=0;i<4;++i){o[4*i]+=kw*v[k][i].x;o[4*i+1]+=kw*v[k][i].y;o[4*i+2]+=kw*v[k][i].z;o[4*i+3]+=kw*v[k][i].w;}}}bf16*ot=p.out+(size_t)t*H+(item&7)*512+lane*4;
#pragma unroll
for(int i=0;i<4;++i){bf162 a=__floats2bfloat162_rn(o[4*i],o[4*i+1]),b=__floats2bfloat162_rn(o[4*i+2],o[4*i+3]);uint2 wv;wv.x=*reinterpret_cast<uint32_t*>(&a);wv.y=*reinterpret_cast<uint32_t*>(&b);*reinterpret_cast<uint2*>(ot+128*i)=wv;}}if(tr&&ctid==0)tr[3]=gtime();}DEV void wp_code_prefetch(u64 a,unsigned slice,unsigned n){if(a!=0&&blockIdx.x<n)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(a+(u64)blockIdx.x*slice),"r"(slice):"memory");}template<int FL>__global__ void __maxnreg__(BASE_REGS)moe_g(const __grid_constant__ GParams p){extern __shared__ __align__(1024)uint8_t smem_raw[];__shared__ Rt R;__shared__ __align__(8)uint64_t bars[2*S+2*UQ];__shared__ int qunit[UQ];uint8_t*ringp=smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u);const uint32_t ring=smem_u32(ringp);const uint32_t fullb=smem_u32(&bars[0]),emptyb=fullb+8*S,qfull=emptyb+8*S,qempty=qfull+8*UQ;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;if(G_TRP(p)&&tid==0)G_TRP(p)[blockIdx.x*TRS]=gtime();if(tid==NTHREADS-32)wp_code_prefetch(p.code,p.code_slice,p.code_ctas);
  if (tid == 0) {
    g_ep = *reinterpret_cast<volatile int*>(p.sync) & 1;
    if (G_PF_W0) g_pf_gdone = 0;  // (routing_a's __syncthreads orders it before the producer's and consumers' uses)
    g_claim = 0;
    g_sy = p.sync + SY_HDR + g_ep * SY_AREA;
for(int s=0;s<S;++s){mbar_init(fullb+8*s,1);mbar_init(emptyb+8*s,NCT/32);}for(int q=0;q<UQ;++q){mbar_init(qfull+8*q,1);mbar_init(qempty+8*q,NCT/32+(G_IPC_SPLIT==3?1:G_IPC_SPLIT));}
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  int r_me, r_off;
  routing_r2(p, R, reinterpret_cast<int*>(ringp), r_me, r_off);
if(G_TRP(p)&&tid==32)G_TRP(p)[blockIdx.x*TRS+4]=gtime();if(warp==0){asm volatile("bar.arrive 6, %0;\n"::"n"(NTHREADS):"memory");
plan_r2(p,R,reinterpret_cast<int*>(ringp)+2048,r_me,r_off);
}if(warp>=4){named_bar(6,NTHREADS);consumer<FL>(p,R,ringp,ring,fullb,emptyb,qfull,qempty,qunit);}else{asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n"::"n"(PREG));if(warp!=0)asm volatile("bar.arrive 6, %0;\n"::"n"(NTHREADS):"memory");if(warp==0){if(!G_IPC_PW3&&elect_one())producer<FL>(p,R,ring,fullb,emptyb,qfull,qempty,qunit);if(G_IPC_SPLIT==2&&lane==1)issuer<FL>(p,ring,fullb,emptyb,qfull,qempty,qunit,0);__syncwarp();}else if(warp<=G_NCW){sig_helper(warp-1,p);}else if(warp==G_NCW+1){int*other=p.sync+SY_HDR+(g_ep^1)*SY_AREA;for(int i=blockIdx.x*32+lane;i<SY_AREA;i+=gridDim.x*32)other[i]=0;if(blockIdx.x==0&&lane==((G_IPC_SPLIT||G_IPC_PW3)?1:0)){while(ld_acquire(g_sy+SY_GATHER)<(int)gridDim.x)__nanosleep(256);*reinterpret_cast<volatile int*>(p.sync)=g_ep^1;}if(G_IPC_SPLIT&&lane==0)issuer<FL>(p,ring,fullb,emptyb,qfull,qempty,qunit,G_IPC_SPLIT>=2?1:0);if(G_IPC_PW3&&lane==0)producer<FL>(p,R,ring,fullb,emptyb,qfull,qempty,qunit);__syncwarp();}}if(G_TRP(p)&&tid==0)G_TRP(p)[blockIdx.x*TRS+7]=gtime();}PFN_cuTensorMapEncodeTiled_v12000 g_encode=nullptr;static int cls_of_host(int m){int c=0;for(int i=0;i<NCLS-1;++i)c+=m>cls_n(i);return c;}
void encode_map(CUtensorMap* m, void* base, int rows, int box_rows) {
if(!g_encode){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&g_encode),12000,cudaEnableDefault,&q));TORCH_CHECK(g_encode!=nullptr,"no cuTensorMapEncodeTiled");}const cuuint64_t dims[3]={G_IPC_TMA3?64ull:(cuuint64_t)H,(cuuint64_t)rows,(cuuint64_t)(H/64)};const cuuint64_t strides[2]={(cuuint64_t)H*2,128ull};
  const cuuint32_t box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)G_KG};
const cuuint32_t es[3]={1,1,1};const CUresult r=g_encode(m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,G_IPC_TMA3?3:2,base,dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed: ",(int)r);}

template <int FL>
void launch(const GParams& p) {
static bool attr=false;if(!attr){C10_CUDA_CHECK(cudaFuncSetAttribute(moe_g<FL>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM_DYN));cudaFuncAttributes fa;C10_CUDA_CHECK(cudaFuncGetAttributes(&fa,moe_g<FL>));TORCH_CHECK(128*PREG+NCT*CREG<=NTHREADS*fa.numRegs,"moe_g: ",fa.numRegs," registers per thread at launch is too few for its setmaxnreg split");attr=true;}int dev=0,sms=0;C10_CUDA_CHECK(cudaGetDevice(&dev));C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));GParams q=p;q.code=0;q.code_slice=0;q.code_ctas=0;
  moe_g<FL><<<sms, NTHREADS, SMEM_DYN, at::cuda::getCurrentCUDAStream()>>>(q);
C10_CUDA_KERNEL_LAUNCH_CHECK();}}void g_tz_pool(torch::Tensor xs,torch::Tensor inter,torch::Tensor pool,int64_t variants){const int64_t per=(int64_t)G_MAXR*64;TORCH_CHECK(pool.numel()>=2*variants*per*128&&(reinterpret_cast<uintptr_t>(pool.data_ptr())&127)==0,"tz pool");std::vector<CUtensorMap>h((size_t)(2*variants*per));memset(h.data(),0,h.size()*sizeof(CUtensorMap));for(int64_t v=0;v<variants;++v)for(int t=0;t<2;++t){char*base=reinterpret_cast<char*>((t?inter:xs).data_ptr());for(int r0=0;r0<G_MAXR;++r0)for(int m=1;m<64;++m){const int c=cls_of_host(m),n=cls_n(c);if(m>=n)continue;const int rows=v?std::min(n,G_MAXR-r0):std::min(m,G_MAXR-r0);if(rows<=0)continue;encode_map(&h[(size_t)(((v*2+t)*G_MAXR+r0)*64+m)],base+(size_t)r0*H*2,rows,n);}}C10_CUDA_CHECK(cudaMemcpy(pool.data_ptr(),h.data(),h.size()*sizeof(CUtensorMap),cudaMemcpyHostToDevice));}void g_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor W13,torch::Tensor W2,torch::Tensor W13D,torch::Tensor W2D,torch::Tensor f5c,torch::Tensor lay,torch::Tensor gs13,torch::Tensor gs2,torch::Tensor norm_w,torch::Tensor xs,torch::Tensor inter,torch::Tensor z,torch::Tensor zp,torch::Tensor sync,torch::Tensor out,torch::Tensor trace,torch::Tensor tzp,int64_t local_start,int64_t n_local,int64_t flags){TORCH_CHECK(x.size(0)<=MAXM&&n_local<=NL&&x.size(1)==H&&zp.size(0)>=TKP*G_MAXR);TORCH_CHECK(sync.numel()>=SY_TOTAL&&xs.size(0)>=G_MAXR&&inter.size(0)>=G_MAXR&&z.size(0)>=G_MAXR);const at::cuda::CUDAGuard guard(x.device());GParams p;for(int c=0;c<NCLS;++c){
    encode_map(&p.mx[c], xs.data_ptr(), G_MAXR, cls_n(c));
    encode_map(&p.mi[c], inter.data_ptr(), G_MAXR, cls_n(c));
}p.W13=reinterpret_cast<const uint8_t*>(W13.data_ptr());p.W2=reinterpret_cast<const uint8_t*>(W2.data_ptr());TORCH_CHECK(f5c.numel()>=(local_start+n_local)*(T1+T2)*16,"f5c");p.W13D=reinterpret_cast<const uint8_t*>(W13D.data_ptr());p.W2D=reinterpret_cast<const uint8_t*>(W2D.data_ptr());p.f5c=reinterpret_cast<const uint32_t*>(f5c.data_ptr());TORCH_CHECK(lay.numel()>=local_start+n_local,"lay");p.lay=lay.data_ptr<int>();p.gs13=gs13.data_ptr<float>();p.gs2=gs2.data_ptr<float>();p.x=reinterpret_cast<const bf16*>(x.data_ptr());p.ids=ids.data_ptr<int>();p.tw=tw.data_ptr<float>();p.norm_w=reinterpret_cast<const bf16*>(norm_w.data_ptr());p.xs=reinterpret_cast<bf16*>(xs.data_ptr());p.inter=reinterpret_cast<bf16*>(inter.data_ptr());p.z=z.data_ptr<float>();p.zp=zp.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.sync=sync.data_ptr<int>();p.trace=trace.numel()?reinterpret_cast<u64*>(trace.data_ptr()):nullptr;TORCH_CHECK(tzp.numel()>=2*1*(int64_t)G_MAXR*64*128,"tzp");p.tzp=reinterpret_cast<const CUtensorMap*>(tzp.data_ptr());p.gmode=(int)(flags>>16);p.M=x.size(0);p.local_start=local_start;p.n_local=n_local;p.sor=0x70007000u;p.zero=0;switch(flags&0xFFFF){
#if G_EXPERIMENTS
case 1:launch<1>(p);break;case 2:launch<2>(p);break;case 3:launch<3>(p);break;case 4:launch<4>(p);break;case 5:launch<5>(p);break;case 6:launch<6>(p);break;case 7:launch<7>(p);break;case 8:launch<8>(p);break;case 16:launch<16>(p);break;case 24:launch<24>(p);break;case 32:launch<32>(p);break;case 40:launch<40>(p);break;case 64:launch<64>(p);break;case 65:launch<65>(p);break;case 67:launch<67>(p);break;
#endif
case 128:launch<128>(p);break;case 2048:launch<2048>(p);break;case 256:launch<256>(p);break;
default:launch<0>(p);break;
}}
""";G_CPP_SRC=r"""
#include <torch/extension.h>
void g_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor W13,torch::Tensor W2,torch::Tensor W13D,torch::Tensor W2D,torch::Tensor f5c,torch::Tensor lay,torch::Tensor gs13,torch::Tensor gs2,torch::Tensor norm_w,torch::Tensor xs,torch::Tensor inter,torch::Tensor z,torch::Tensor zp,torch::Tensor sync,torch::Tensor out,torch::Tensor trace,torch::Tensor tzp,int64_t local_start,int64_t n_local,int64_t flags);void g_tz_pool(torch::Tensor xs,torch::Tensor inter,torch::Tensor pool,int64_t variants);
""";_G_EXT=None;G_FLAGS=0
def _dlt2_g_classes():
 if not MOE_DL_TUNE:return G_CLASSES
 return _DLT2_GRID if _DLT2_GRID else G_CLASSES+tuple(("w",n)for n in _DLT2_WIDE)
_DLT2_SET={};_DLT2_GRID=(('m',8),('w',16),('w',32),('w',48),('w',64));_DLT2_WIDE=();_DLT2_EDITS=[('constexpr int WSTEP = 16 * BLKB, BMAX = CHMAX * 128;','constexpr int WSTEP = 16 * BLKB, BMAX = 64 * 128;  // dlt2: the 64-route box (wide classes use half stages)'),('static_assert(CHMAX == 64 && MAXK <= 4, "grt plan: chunk sizes without division");','static_assert(CHMAX >= 64 && MAXK <= 4, "grt plan: chunk sizes without division");'),('  const int k = (me + CHMAX - 1) >> 6;','  const int k = (me + CHMAX - 1) / CHMAX;  // dlt2'),('  u64 pw = 0;\n  for (int j = un.j0; j < un.j1; ++j, ++st) {\n','  u64 pw = 0;\n  if (cls_n(un.cls) > 64) {  // dlt2: a wide unit, 2 ring stages per weight stage (see run_unit_big)\n    const uint32_t cbytes = 2 * CODE5, sbytes = wbytes - (uint32_t)SCD;\n    const uint32_t hbytes = cbytes + sbytes + ((FL & 4) ? 0u : (uint32_t)(2 * cls_n(un.cls) * 128));\n    for (int jj = 2 * un.j0; jj < 2 * un.j1; ++jj, ++st) {\n      const int j = jj >> 1, hh = jj & 1;\n      const int slot = st % S;\n      if (st >= S) mbar_wait_park(emptyb + 8 * slot, ((st / S) - 1) & 1);\n      const uint32_t sb = ring + slot * STAGE;\n      if (G_PF_W0 && st == 0)\n        while (*reinterpret_cast<volatile int*>(&g_pf_gdone) == 0) __nanosleep(32);\n      mbar_expect_tx(fullb + 8 * slot, hbytes);\n      tma_1d_hint(sb + G_KG * BMAX, W + (size_t)j * wbytes + hh * cbytes, cbytes, fullb + 8 * slot, wpol);\n      tma_1d_hint(sb + G_KG * BMAX + SCD, W + (size_t)j * wbytes + SCD, sbytes, fullb + 8 * slot, wpol);\n      if (!un.phase) {\n        if (!gathered) {\n          while (ld_acquire(&g_sy[SY_GATHER]) < (int)gridDim.x) __nanosleep(64);\n          fence_proxy_global();\n          gathered = true;\n        }\n      } else if (!hh) {\n        constexpr int NBITS = G_KG * G_NCW / 2;\n        const int b0 = j * NBITS;\n        const u64 need = (NBITS == 64 ? ~0ull : ((1ull << NBITS) - 1)) << (b0 & 63);\n        if (((b0 >> 6) != rword) || (ready & need) != need) {\n          rword = b0 >> 6;\n          while (((ready = ld_acquire64(maskw + rword)) & need) != need) __nanosleep(64);\n          fence_proxy_global();\n        }\n      }\n      if (!(FL & 4)) tma_3d(sb, map, 0, r0b, G_KG * j + 2 * hh, fullb + 8 * slot);\n    }\n    return;\n  }\n  for (int j = un.j0; j < un.j1; ++j, ++st) {\n'),("// A unit's results: SwiGLU into inter (phase 1)",'\n// dlt2 (MOE_DL_TUNE): a wide unit (N > 64 routes): each ring stage holds 2 of a weight stage\'s 4 k-steps (the codes of\n// k-steps 2 h, 2 h + 1 at the codes\' start, the stage\'s whole scale block at SCD) and a {64, N, 2} activation box, so a\n// unit takes 2 (j1 - j0) ring stages. Otherwise as run_unit.\ntemplate <int N, int LAY, int FL>\nDEV void run_unit_big(const GParams& p, const UnitInfo& un, const uint8_t* ringp, uint32_t ring, uint32_t fullb, uint32_t emptyb,\n                      int& st, int c, int w, int lane, u64* wacc) {\n  constexpr int NA = N / 2, KH = 2;\n  static_assert(LAY >= 1 && LAY <= 3, "layout D only");\n  static_assert(KH * N * 128 <= G_KG * BMAX, "dlt2: a half stage\'s activations fit the stage\'s activation area");\n  (void)ringp;\n  (void)emptyb;\n  (void)wacc;\n  float d[BPW][NA];\n#pragma unroll\n  for (int b = 0; b < BPW; ++b)\n#pragma unroll\n    for (int i = 0; i < NA; ++i) d[b][i] = 0.f;\n#pragma unroll\n  for (int b = 0; b < BPW; ++b) pinf(d[b]);\n  static_assert(BPW == 2, "layout D: two blocks per warp");\n  const int cw = c * 4 + w;\n  const uint32_t sor = p.sor;\n  uint32_t cb[2] = {sor, sor};\n  if constexpr (LAY == 2) { cb[0] = un.cbl[0]; cb[1] = un.cbl[1]; }\n  if constexpr (LAY == 3) { cb[0] = cb[1] = sor + F6D; }\n  const uint32_t wrs = (lane & 1) * 8;\n  const uint32_t o_code = G_KG * BMAX + (c * 4 * BPW + w) * 512 + lane * 16;\n  const uint32_t o_sc = G_KG * BMAX + SCD + (LAY == 1 ? (cw * 32 + lane) * 16 : cw * (LAY == 3 ? 384 : 320) + lane * 8);\n  const uint32_t o_ws = G_KG * BMAX + SCD + (LAY == 3 ? cw * 384 + 256 + lane * 4 : cw * 320 + 256 + (lane >> 1) * 4);\n  constexpr int G_NB = @G_NB@;\n  const int s0 = st % S;\n  uint32_t so = ring + s0 * STAGE, fb = fullb + 8 * s0, ph = (st / S) & 1, pe = fb;\n  const uint32_t fend = fullb + 8 * S;\n  uint32_t pf[G_NB][G_GQ][BPW][4];\n  uint32_t o_code_r = o_code, o_sc_r = o_sc, o_ws_r = o_ws;\n  uint32_t fullb_r = fullb, fend_r = fend;\n  uint32_t l0_r = lane == 0;\n  uint32_t arm = 0u;\n  uint32_t wrs_r = wrs;\n  for (int jj = 2 * un.j0; jj < 2 * un.j1; ++jj) {\n    asm volatile("" : "+r"(o_code_r), "+r"(o_sc_r), "+r"(o_ws_r), "+r"(l0_r), "+r"(fullb_r), "+r"(fend_r), "+r"(wrs_r), "+r"(arm));\n    const bool hi = (jj & 1) != 0;  // this ring stage holds k-steps 2, 3 of the weight stage\n    mbar_wait(fb, ph);\n    uint32_t sd[4] = {0u, 0u, 0u, 0u};\n    if constexpr (LAY == 1) {\n      const uint4 v = lds128(so + o_sc_r);\n      sd[0] = v.x; sd[1] = v.y; sd[2] = v.z; sd[3] = v.w;\n    } else {\n      const uint2 v = lds64(so + o_sc_r);\n      const uint32_t ws = lds32(so + o_ws_r);\n      sd[0] = v.x; sd[1] = v.y; sd[2] = LAY == 3 ? ws : __funnelshift_r(ws, ws, wrs_r);\n    }\n    const uint64_t d0 = ((uint64_t)0x40000040u << 32) | (((so & 0x3FFFFu) >> 4) | (1u << 16));\n    uint4 awa[KH][BPW];\n#pragma unroll\n    for (int gk = 0; gk < KH; ++gk)\n#pragma unroll\n      for (int b = 0; b < BPW; ++b) awa[gk][b] = lds128(so + o_code_r + gk * CODE5 + b * 2048);\n#pragma unroll\n    for (int gk = 0; gk < KH; ++gk) {\n      uint4 (&aw)[BPW] = awa[gk];\n      uint32_t ms[BPW];\n#pragma unroll\n      for (int b = 0; b < BPW; ++b) {\n        if constexpr (LAY == 1) {\n          const uint32_t u = hi ? sd[b * 2 + 1] : sd[b * 2];\n          ms[b] = (gk & 1) ? scales_odd(u, sor) : scales_even(u, sor);\n        } else {\n          const uint32_t m0 = LAY == 3 ? mult6d(sd[0], sd[1], sd[2], 2 * gk + b, cb[b]) : mult5d(sd[0], sd[1], sd[2], 2 * gk + b, cb[b]);\n          const uint32_t m1 = LAY == 3 ? mult6d(sd[0], sd[1], sd[2], 2 * (gk + 2) + b, cb[b]) : mult5d(sd[0], sd[1], sd[2], 2 * (gk + 2) + b, cb[b]);\n          ms[b] = hi ? m1 : m0;\n        }\n      }\n#pragma unroll\n      for (int kp = 0; kp < 4 / G_GQ; ++kp) {\n        const int q = gk * (4 / G_GQ) + kp;\n        uint32_t (&pq)[G_GQ][BPW][4] = pf[q % G_NB];\n#pragma unroll\n        for (int v = 0; v < G_GQ; ++v) {\n          const int kk = kp * G_GQ + v;\n#pragma unroll\n          for (int b = 0; b < BPW; ++b) {\n            uint32_t (&pa)[4] = pq[v][b];\n            const uint32_t w0 = kk == 0 ? aw[b].x : kk == 1 ? aw[b].y : kk == 2 ? aw[b].z : aw[b].w;\n            dequant_codes(w0, pa);\n            scale_fragment(pa, ms[b]);\n            pin(pa);\n          }\n        }\n        wg_fence();\n#pragma unroll\n        for (int v = 0; v < G_GQ; ++v) {\n          const uint64_t dk = d0 + (uint64_t)(((gk * N * 128) >> 4) + 2 * (kp * G_GQ + v));\n#pragma unroll\n          for (int b = 0; b < BPW; ++b) wgmma_rs<N>(d[b], pq[v][b], dk);\n        }\n        wg_commit();\n        wg_wait<G_NB - 1>();\n        if (q == G_NB - 2) mbar_arrive_if(pe + 8 * S, arm);\n      }\n    }\n    pe = fb;\n    arm = l0_r;\n    so += STAGE;\n    fb += 8;\n    if (fb == fend_r) {\n      so = ring;\n      fb = fullb_r;\n      ph ^= 1;\n    }\n  }\n  st += 2 * (un.j1 - un.j0);\n  wg_wait<0>();\n#pragma unroll\n  for (int b = 0; b < BPW; ++b) pinf(d[b]);\n  if (lane == 0) mbar_arrive(pe + 8 * S);\n  unit_epilogue<N>(p, un, d, c, w, lane);\n}\n\n// A unit\'s results: SwiGLU into inter (phase 1)'),('void encode_map(CUtensorMap* m, void* base, int rows, int box_rows) {','void encode_map(CUtensorMap* m, void* base, int rows, int box_rows, int box_k = G_KG) {'),('  const cuuint32_t box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)G_KG};','  const cuuint32_t box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)box_k};'),('    encode_map(&p.mx[c], xs.data_ptr(), G_MAXR, cls_n(c));\n    encode_map(&p.mi[c], inter.data_ptr(), G_MAXR, cls_n(c));','    encode_map(&p.mx[c], xs.data_ptr(), G_MAXR, cls_n(c), cls_n(c) > 64 ? 2 : G_KG);  // dlt2\n    encode_map(&p.mi[c], inter.data_ptr(), G_MAXR, cls_n(c), cls_n(c) > 64 ? 2 : G_KG);')];_DLT2_MIX=None;_DLT2_TAIL=None;_DLT2_F2BIG=10
def _dlt2_v(name,v):return _DLT2_SET.get(name,v)if MOE_DL_TUNE else v
def _dlt2_plan():
 if not MOE_DL_TUNE:return G_MIX,G_TAIL
 return(_DLT2_MIX or G_MIX),(_DLT2_TAIL or G_TAIL)
def _dlt2_g_edits(src):
 if _DLT2_F2BIG is not None:_o="const int f2 = (p.M > 192 ? 12 : MIX_F2), tl = TAIL_L;";assert src.count(_o)==1;src=src.replace(_o,_o.replace("? 12 :",f"? {_DLT2_F2BIG} :"))
 if not _DLT2_WIDE:return src
 for old,new in _DLT2_EDITS:assert src.count(old)==1,old[:100];src=src.replace(old,new)
 for n in _DLT2_WIDE:assert src.count(f"run_unit<{n}, ")>=1;src=src.replace(f"run_unit<{n}, ",f"run_unit_big<{n}, ")
 return src.replace("@G_NB@",str(G_NB))
def _g_source():
 _GC=_dlt2_g_classes();_GM,_GT=_dlt2_plan();NS=[n for _,n in _GC];src=G_CUDA_SRC.replace("@G_STAGES@",str(_dlt2_v("G_STAGES",G_STAGES))).replace("@TAILL@",str(_GT[0])).replace("@TAILKP@",str(_GT[1])).replace("@MIXH@",str(_GM[0])).replace("@MIXF1@",str(_GM[1])).replace("@MIXF2@",str(_GM[2])).replace("@WGMMA@",_g_wgmma_src([n for k,n in _GC if k=="w"])).replace("@G_NB@",str(_dlt2_v("G_NB",G_NB))).replace("@G_PF@",str(G_PF)).replace("@G_KG@",str(G_KG)).replace("@G_GQ@",str(_dlt2_v("G_GQ",G_GQ))).replace("@CHMAX@",str(max(NS))).replace("@G_NCW@",str(G_NCW)).replace("@G_KS2@",str(G_KS2)).replace("@MMAACC@",str(G_MMA_ACC)).replace("@MMAER@","true"if G_MMA_ER else"false").replace("@PFG@",str(_dlt2_v("G_PF_G",G_PF_G))).replace("@PFW0@",str(_dlt2_v("G_PF_W0",G_PF_W0))).replace("@IPCPARK@",str(_dlt2_v("G_IPC_PARK",G_IPC_PARK))).replace("@IPCTMA3@",str(_dlt2_v("G_IPC_TMA3",G_IPC_TMA3))).replace("@IPCTW@",str(G_IPC_TW)).replace("@IPCACC@",str(_dlt2_v("G_IPC_ACC",G_IPC_ACC))).replace("@IPCUNR@",str(_dlt2_v("G_IPC_UNR",G_IPC_UNR))).replace("@IPCSPLIT@",str(G_IPC_SPLIT)).replace("@IPCLA@",str(G_IPC_LA)).replace("@IPCPW3@",str(G_IPC_PW3));args="(p, un, ringp, ring, fullb, emptyb, st, c, w, lane, wp)"
 def case(kind,n):
  if kind=="w":
   if G_D_MODE!=2:return f"run_unit<{n}, 0, FL>{args};"
   return(f"if constexpr ((FL & 256) != 0) {{ if (un.lay == 2) run_unit<{n}, 2, FL>{args}; "f"else run_unit<{n}, 1, FL>{args}; }} else run_unit<{n}, FMT_OF(FL), FL>{args};")
  if G_D_MODE==0:return f"run_unit_mma<{n // 8}, 0, FL>{args};"
  return(f"if constexpr ((FL & 256) != 0) {{ if (un.lay == 2) run_unit_mma<{n // 8}, 2, FL>{args}; "f"else run_unit_mma<{n // 8}, 1, FL>{args}; }} else run_unit_mma<{n // 8}, FMT_OF(FL), FL>{args};")
 cases="\n".join(f"      {'default' if i == len(NS) - 1 else f'case {i}'}: "+case(kind,n)+" break;"for i,(kind,n)in enumerate(_GC));nm=next((i for i,(kind,_)in enumerate(_GC)if kind!="m"),len(_GC));src=src.replace("@DMAXCLS@",str({0:0,1:nm,2:len(_GC)}[G_D_MODE]));src=src.replace("@CASES@",cases).replace("@NCLS@",str(len(NS))).replace("@NTERN@","".join(f"c == {i} ? {n} : "for i,n in enumerate(NS[:-1]))+f"{NS[-1]}");exp=G_FLAGS!=0
 if MOE_DL_TUNE:src=_dlt2_g_edits(src)
 return("#define G_EXPERIMENTS 1\n"if exp else"#define G_EXPERIMENTS 0\n")+src
def _g_ext():
 global _G_EXT,_G_MODE
 if _G_EXT is None or _G_MODE!=_mpdl_mode():_G_MODE=_mpdl_mode();_G_EXT=_MPDL_CACHE.get(("g",)+_G_MODE)
 if _G_EXT is None:
  major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch;src=_mpdl_patch(_g_source(),"g")
  try:tag=hashlib.sha1((G_CPP_SRC+src).encode()).hexdigest()[:10];_G_EXT=load_inline(name=f"mg43fbca90_moe_IPCx_{major}{minor}_{tag}",cpp_sources=G_CPP_SRC,cuda_sources=src,functions=["g_forward","g_tz_pool"],extra_cuda_cflags=["-O3","-lineinfo"])
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
  _MPDL_CACHE[("g",)+_G_MODE]=_G_EXT
 return _G_EXT
_G_CODE_BITS=(((15,8,7,6),(31,24,23,22)),((11,4,3,2),(27,20,19,18)),((5,30,29,28),(21,14,13,12)),((9,10,1,0),(25,26,17,16)))
def _g_xor_encode(w):
 pass;b=lambda i:(w>>i)&1;w25=b(25);w17=b(17)^w25;w9=b(9)^w17;w1=b(1)^w9;bits={25:w25,17:w17,9:w9,1:w1,10:b(10)^b(2),0:b(0)^b(8),26:b(26)^b(18),16:b(16)^b(24)};out=w&~sum(1<<i for i in bits)
 for i,v in bits.items():out=out|(v<<i)
 return out
def _g_code_table(device):
 table=torch.zeros(4,2,16,dtype=torch.int64)
 for pair,halves in enumerate(_G_CODE_BITS):
  for half,bits in enumerate(halves):
   for code in range(16):fields=((code>>3)&1,(code>>2)&1,(code>>1)&1,code&1);table[pair,half,code]=sum(f<<b for f,b in zip(fields,bits))
 return table.to(device)
def _g_encode_scales(sf):
 pass;v=sf.float()
 if torch.isnan(v).any():raise ValueError("NaN block scale")
 bits=v.abs().to(torch.bfloat16).view(torch.int16).to(torch.int32);exp,mant=(bits>>7)&0xFF,(bits>>4)&7;zero=v==0
 if not(((exp>=118)&(exp<=135)&((bits&0xF)==0))|zero).all():raise ValueError("block scale outside E4M3")
 code=(((exp-118).clamp(min=0)<<3)|mant).to(torch.uint8);return code,v<0,zero
def _g_codes(packed,sf,row_perm=None,kperm=None):
 pass;rows,k=packed.shape[0],packed.shape[1]*2;codes=torch.stack((packed&0xF,packed>>4),dim=-1).view(rows,k//16,16);enc,neg,zero=_g_encode_scales(sf);codes=codes^(neg.to(torch.uint8)<<3).unsqueeze(-1);codes=torch.where(zero.unsqueeze(-1),torch.zeros_like(codes),codes);codes=codes.view(rows,k)
 if row_perm is not None:codes,enc,zero=codes[row_perm],enc[row_perm],zero[row_perm]
 if kperm is not None:codes=codes[:,kperm]
 return codes,enc,zero
def _g_code_bytes(codes):pass;rows,k=codes.shape;c=codes.view(rows//16,2,8,k//16,2,4,2).permute(0,1,2,3,5,4,6).long();pair=(torch.arange(2,device=c.device).view(1,2,1,1,1,1,1)+2*torch.arange(2,device=c.device).view(1,1,1,1,1,2,1));half=torch.arange(2,device=c.device).view(1,1,1,1,1,1,2);table=_g_code_table(c.device);words=_g_xor_encode(table[pair,half,c].sum(dim=(1,5,6)));words=words.view(rows//16,8,k//64,4,4).permute(0,2,1,4,3);words=torch.where(words>=2**31,words-2**32,words).to(torch.int32).contiguous();return words.view(torch.uint8).view(rows//16,k//64,512)
def _g_repack(packed,sf,row_perm=None):pass;rows,k=packed.shape[0],packed.shape[1]*2;codes,enc,_=_g_codes(packed,sf,row_perm);code_bytes=_g_code_bytes(codes);e=enc.view(rows//16,2,8,k//64,2,2).long();ge,go,he,ho=e[:,0,...,0],e[:,0,...,1],e[:,1,...,0],e[:,1,...,1];sw=(ge<<4)|(he<<20)|(ho<<12)|(go>>4)|((go&0xF)<<28);sw=sw.permute(0,2,1,3);sw=torch.where(sw>=2**31,sw-2**32,sw).to(torch.int32).contiguous();scale_bytes=sw.view(torch.uint8).view(rows//16,k//64,64);blocks=torch.cat((code_bytes,scale_bytes),dim=-1);return blocks.view(rows//256,16,k//64,576).permute(0,2,1,3).contiguous()
_G_WSTAGE=4*16*576;_G_WSTAGE5=4*16*512+8*320;_G_WSTAGE6=4*16*512+8*384;F6_ON=True
def _g_kperm(k,device):pass;j=torch.arange(64,device=device);kk,h,t4,e=j//16,(j//8)%2,(j//2)%4,j%2;p=16*t4+4*kk+2*h+e;return(torch.arange(k//64,device=device).view(-1,1)*64+p.view(1,64)).flatten()
def _g_f5_base(sf):
 pass;enc,_,zero=_g_encode_scales(sf);c=enc.long()[~zero]
 if c.numel()==0:return 0
 lo,hi=int(c.min()),int(c.max());return lo if hi-lo<=31 else None
def _g_block_bases(sf,row_perm=None):
 pass;enc,_,zero=_g_encode_scales(sf)
 if row_perm is not None:enc,zero=enc[row_perm],zero[row_perm]
 rows=enc.shape[0];e=enc.long().view(rows//256,16,2,-1);z=zero.view(rows//256,16,2,-1);lo=torch.where(z,torch.full_like(e,255),e).amin(dim=-1);hi=torch.where(z,torch.full_like(e,-1),e).amax(dim=-1);L,H=lo.amin(dim=-1,keepdim=True),hi.amax(dim=-1,keepdim=True);lo=torch.where(hi<0,torch.zeros_like(lo),lo);lo=torch.where((H>=0)&(H-L<=31),L.expand_as(lo),lo);return lo,bool(((hi-lo)<=31).all())
def _g_f5_const(base):pass;return(0x7000+(base<<4))*0x10001
def _g_rotl(v,r):return((v<<r)|(v>>(32-r)))&0xFFFFFFFF if r else v
def _g_pack5d(lo,hi):pass;pat=(lo<<4)|(hi<<20);o0=_g_rotl(pat[...,0],1)|_g_rotl(pat[...,1],6)|_g_rotl(pat[...,2],11)|((lo[...,7]&1)<<4)|((hi[...,7]&1)<<20);o1=(_g_rotl(pat[...,3],5)|_g_rotl(pat[...,4],10)|_g_rotl(pat[...,5],31)|(((lo[...,7]>>4)&1)<<8)|(((hi[...,7]>>4)&1)<<24));wl=_g_rotl(pat[...,6],28)|(((lo[...,7]>>1)&7)<<5)|(((hi[...,7]>>1)&7)<<21);return o0,o1,wl[...,0::2]|_g_rotl(wl[...,1::2],8)
def _g_i32(w):return torch.where(w>=2**31,w-2**32,w).to(torch.int32)
def _pack6d(lo,hi):
 pass
 def rotl(v,r):return((v<<r)|(v>>(32-r)))&0xFFFFFFFF if r else v
 pat=(lo<<4)|(hi<<20);p6,p7=rotl(pat[...,6],28),rotl(pat[...,7],2);o0=pat[...,0]|rotl(pat[...,1],6)|(p6&0x000F000F);o1=rotl(pat[...,2],4)|rotl(pat[...,3],10)|(p6&0x00300030)|(p7&0x00C000C0);o2=rotl(pat[...,4],8)|rotl(pat[...,5],30)|(p7&0x0F000F00);return o0,o1,o2
def _f6_fits(sf,enc_fn):pass;enc,_,zero=enc_fn(sf);c=enc.long()[~zero];return c.numel()==0 or(int(c.min())>=96 and int(c.max())<=159)
def _f6_idx(enc,zero):idx=torch.where(zero,torch.zeros_like(enc,dtype=torch.long),enc.long()-96);assert int(idx.min())>=0 and int(idx.max())<=63,"block scales outside the F6 range";return idx
def _g_repack_d(packed,sf,row_perm=None,base=None,f6=False):
 pass;rows,k=packed.shape[0],packed.shape[1]*2;tiles=rows//256;codes,enc,zero=_g_codes(packed,sf,row_perm,_g_kperm(k,packed.device));cb=_g_code_bytes(codes).view(tiles,16,16,4,512).permute(0,2,3,1,4).reshape(tiles,16,4*16*512)
 if base is None and not f6:e=enc.long().view(tiles,2,2,4,2,8,16,2,2,4);ge,go,he,ho=e[:,:,:,:,0,:,:,:,0],e[:,:,:,:,0,:,:,:,1],e[:,:,:,:,1,:,:,:,0],e[:,:,:,:,1,:,:,:,1];sw=(ge<<4)|(he<<20)|(ho<<12)|(go>>4)|((go&0xF)<<28);sw=sw.permute(0,5,1,3,4,7,2,6).reshape(tiles,16,8*32*4);sc=_g_i32(sw).contiguous().view(torch.uint8).view(tiles,16,4096);out=torch.cat((cb,sc),dim=-1);assert out.shape[-1]==_G_WSTAGE;return out.reshape(tiles,16*_G_WSTAGE).contiguous()
 if f6:i=_f6_idx(enc,zero).view(tiles,2,2,4,2,8,16,4,4);lo=i[:,:,:,:,0].permute(0,5,1,3,4,7,6,2).reshape(tiles,16,8,32,8);hi=i[:,:,:,:,1].permute(0,5,1,3,4,7,6,2).reshape(tiles,16,8,32,8);o0,o1,o2=_pack6d(lo,hi);sw=torch.cat((torch.stack((o0,o1),dim=-1).reshape(tiles,16,8,64),o2),dim=-1).reshape(tiles,16,768);sc=_g_i32(sw).contiguous().view(torch.uint8).view(tiles,16,3072);out=torch.cat((cb,sc),dim=-1);assert out.shape[-1]==_G_WSTAGE6;full=torch.zeros((tiles,16*_G_WSTAGE),dtype=torch.uint8,device=packed.device);full[:,:16*_G_WSTAGE6]=out.reshape(tiles,16*_G_WSTAGE6);return full
 if torch.is_tensor(base):base=base.long().view(tiles,16,2,1).expand(tiles,16,2,8).reshape(rows,1)
 idx=torch.where(zero,torch.zeros_like(enc,dtype=torch.long),enc.long()-base);assert int(idx.min())>=0 and int(idx.max())<=31,"block scales outside the F5 window";i=idx.view(tiles,2,2,4,2,8,16,4,4);lo=i[:,:,:,:,0].permute(0,5,1,3,4,7,6,2).reshape(tiles,16,8,32,8);hi=i[:,:,:,:,1].permute(0,5,1,3,4,7,6,2).reshape(tiles,16,8,32,8);o0,o1,wsh=_g_pack5d(lo,hi);sw=torch.cat((torch.stack((o0,o1),dim=-1).reshape(tiles,16,8,64),wsh),dim=-1).reshape(tiles,16,640);sc=_g_i32(sw).contiguous().view(torch.uint8).view(tiles,16,2560);out=torch.cat((cb,sc),dim=-1);assert out.shape[-1]==_G_WSTAGE5;full=torch.zeros((tiles,16*_G_WSTAGE),dtype=torch.uint8,device=packed.device);full[:,:16*_G_WSTAGE5]=out.reshape(tiles,16*_G_WSTAGE5);return full
def _g_gate_up_order(d_expert,device):pass;block=torch.arange(d_expert//8,device=device).view(-1,1)*8+torch.arange(8,device=device);return torch.cat((block,block+d_expert),dim=1).flatten()
G_MAXR=256*8
def _g_sy_total():pass;maxch=32+G_MAXR//max(n for _,n in G_CLASSES);sy_ss=16+maxch*2*(G_NCW//2);sy_words=sy_ss+G_MAXR+maxch*16*G_NCW+maxch;return 64+2*((sy_words+63)//64*64)
def _f5_perm(sf13,enc_fn):
 pass;import itertools;enc,_,zero=enc_fn(sf13);two_i=enc.shape[0];n_i=two_i//2;e=enc.long();lo=torch.where(zero,torch.full_like(e,255),e).amin(dim=-1);hi=torch.where(zero,torch.full_like(e,-1),e).amax(dim=-1)
 def run(bad,G):
  perm=list(range(n_i))
  def fits(s):return all(max(h[i]for i in s)<0 or max(h[i]for i in s)-min(l[i]for i in s)<=31 for l,h in G)
  for q in sorted({int(b)//2 for b in bad.nonzero().flatten().tolist()}):
   ch=list(range(16*q,16*q+16))
   for s in itertools.combinations(ch[1:],7):
    a=[ch[0],*s];b=[c for c in ch if c not in a]
    if fits(a)and fits(b):perm[16*q:16*q+16]=a+b;break
   else:return None
  return torch.tensor(perm,dtype=torch.long,device=sf13.device)
 def need(G):return sum(((h.view(-1,8).amax(dim=-1)>=0)&(h.view(-1,8).amax(dim=-1)-l.view(-1,8).amin(dim=-1)>31)for l,h in G),torch.zeros(n_i//8,dtype=torch.long,device=lo.device))>0
 L=lambda G:[(l.cpu().tolist(),h.cpu().tolist())for l,h in G];G=[(torch.minimum(lo[:n_i],lo[n_i:]),torch.maximum(hi[:n_i],hi[n_i:]))];bad=need(G)
 if not bool(bad.any()):return None
 p=run(bad,L(G))
 if p is not None:return p
 G=[(lo[:n_i],hi[:n_i]),(lo[n_i:],hi[n_i:])];bad=need(G);return run(bad,L(G))if bool(bad.any())else None
def _f5_mats(p13,sf13,p2,sf2,order,perm):
 pass
 if perm is None:return(p13,sf13,order),(p2,sf2,None)
 n_i=perm.numel();blk=perm.view(-1,8);order_p=torch.cat((blk,blk+n_i),dim=1).flatten();rows=p2.shape[0];codes=torch.stack((p2&0xF,p2>>4),dim=-1).view(rows,-1)[:,perm];p2p=(codes[:,0::2]|(codes[:,1::2]<<4)).contiguous();grp=perm.view(-1,16)//16;assert bool((grp==grp[:,:1]).all()),"a channel permutation must keep w2's K scale blocks whole";sf2p=sf2[:,grp[:,0]].contiguous();return(p13,sf13,order_p),(p2p,sf2p,None)
def _g_prepare(weights:Weights):
 w13,w2=weights["w13"],weights["w2"];n_exp,two_i,h_half=w13.shape;d_expert,d_hidden=two_i//2,h_half*2;assert d_expert==4096 and d_hidden==4096;dev=w13.device;order=_g_gate_up_order(d_expert,dev);nat=G_D_MODE!=2;W13=torch.empty((n_exp if nat else 1,two_i//256,d_hidden//64,16,576),dtype=torch.uint8,device=dev);W2=torch.empty((n_exp if nat else 1,d_hidden//256,d_expert//64,16,576),dtype=torch.uint8,device=dev);WD13=torch.empty((n_exp,two_i//256,16*_G_WSTAGE),dtype=torch.uint8,device=dev);WD2=torch.empty((n_exp,d_hidden//256,16*_G_WSTAGE),dtype=torch.uint8,device=dev);f5c=torch.zeros((n_exp,two_i//256+d_hidden//256,16),dtype=torch.int64);fit=[];mats=[]
 for e in range(n_exp):
  m13,m2=_f5_mats(w13[e],weights["w13_sf"][e],w2[e],weights["w2_sf"][e],order,_f5_perm(weights["w13_sf"][e],_g_encode_scales)if G_F5_ON else None);mats.append((m13,m2));(b13,ok13),(b2,ok2)=_g_block_bases(m13[1],m13[2]),_g_block_bases(m2[1]);ok=G_F5_ON and ok13 and ok2 and e not in G_F5_FORCE_F8;fit.append(ok);WD13[e]=_g_repack_d(*m13,b13 if ok else None);WD2[e]=_g_repack_d(*m2,b2 if ok else None)
  if ok:b=torch.cat((b13.cpu(),b2.cpu()),dim=0);f5c[e]=(0x7000+(b[...,0]<<4))+((0x7000+(b[...,1]<<4))<<16)
 WD13_8=WD2_8=None;six=False
 if not all(fit):
  near={e for m in range(n_exp)if not fit[m]for e in range(max(0,m-31),min(n_exp,m+32))};six=F6_ON and all(_f6_fits(mats[e][0][1],_g_encode_scales)and _f6_fits(mats[e][1][1],_g_encode_scales)for e in near)
  if six or any(fit):
   WD13_8,WD2_8=WD13.clone(),WD2.clone()
   for e in sorted(near):
    if six or fit[e]:WD13_8[e]=_g_repack_d(*mats[e][0],None,f6=six);WD2_8[e]=_g_repack_d(*mats[e][1],None,f6=six)
 _g_ext();state={"w13":W13,"gs13":weights["w13_gs"].float().contiguous(),"w2":W2,"gs2":weights["w2_gs"].float().contiguous(),"wd13":WD13,"wd2":WD2,"wd13_8":WD13_8,"wd2_8":WD2_8,"six":six,"gs13_6":weights["w13_gs"].float().contiguous()*16,"gs2_6":weights["w2_gs"].float().contiguous()*16,"lay":torch.tensor([2 if f else 1 for f in fit],dtype=torch.int32,device=dev),"f5c":_g_i32(f5c).contiguous().view(-1).to(dev),"fit":[0]+list(__import__("itertools").accumulate(int(not f)for f in fit)),"norm_w":weights["post_norm_w"].contiguous(),"xs":torch.zeros((G_MAXR,4096),dtype=torch.bfloat16,device=dev),"inter":torch.zeros((G_MAXR,4096),dtype=torch.bfloat16,device=dev),"z":torch.zeros((G_MAXR,4096),dtype=torch.float32,device=dev),"zp":torch.zeros((_dlt2_plan()[1][1]*G_MAXR,4096),dtype=torch.float32,device=dev),"sync":torch.zeros(_g_sy_total(),dtype=torch.int32,device=dev),"trace":torch.empty(0,dtype=torch.int64,device=dev),};state["tzp"]=torch.empty(2*1*G_MAXR*64*128,dtype=torch.uint8,device=dev);_g_ext().g_tz_pool(state["xs"],state["inter"],state["tzp"],1);torch.cuda.synchronize();return state
def _g_launch(state,x,ids,tw,out,local_start,n_local):
 mis=state["fit"][local_start+n_local]-state["fit"][local_start];fl=0 if mis==0 else 128;wd13,wd2=(state["wd13"],state["wd2"])if mis==0 or state["wd13_8"]is None else(state["wd13_8"],state["wd2_8"]);six=mis>0 and state["six"]
 if six:fl=2048
 _g_ext().g_forward(x,ids,tw,state["w13"],state["w2"],wd13,wd2,state["f5c"],state["lay"],state["gs13_6"if six else"gs13"],state["gs2_6"if six else"gs2"],state["norm_w"],state["xs"],state["inter"],state["z"],state["zp"],state["sync"],out,state["trace"],state["tzp"],local_start,n_local,G_FLAGS|fl)
def _g_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"];x=data["hidden_states"].contiguous();ids=data["topk_ids"].to(torch.int32).contiguous();tw=data["topk_weights"].float().contiguous();m,ls,nl=x.shape[0],cfg["local_start"],cfg["local_count"];out=torch.empty_like(x)
 if m<=256 and nl<=32:_g_launch(state,x,ids,tw,out,ls,nl);return out
 acc=torch.zeros(x.shape,dtype=torch.float32,device=x.device)if nl>32 else None
 for b0 in range(0,m,256):
  b1=min(m,b0+256)
  for g0 in range(0,nl,32):
   o=torch.empty_like(x[b0:b1]);_g_launch(state,x[b0:b1],ids[b0:b1],tw[b0:b1],o,ls+g0,min(32,nl-g0))
   if acc is None:out[b0:b1]=o
   else:acc[b0:b1]+=o.float()
 if acc is not None:out.copy_(acc)
 return out
_g_base_prepare,_g_base_kernel_fn,_g_base_ext=prepare,kernel_fn,_ext
def _ext():
 import threading;err=[];major,minor=torch.cuda.get_device_capability();saved_arch=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=f"{major}.{minor}"+("a"if major==9 else"")
 def build():
  try:_g_ext()
  except BaseException as e:err.append(e)
 t=threading.Thread(target=build);t.start()
 try:return _g_base_ext()
 finally:
  t.join()
  if saved_arch is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
  else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved_arch
  if err:raise err[0]
def prepare(weights:Weights):_ext();state=_g_base_prepare(weights);state["mod_g"]=_g_prepare(weights);return state
def kernel_fn(data:Inputs,state)->torch.Tensor:
 m=data["hidden_states"].shape[0]
 if 29<=m<=256 and data["config"]["local_count"]<=32 and"mod_g"in state:return _g_kernel_fn(data,state["mod_g"])
 return _g_base_kernel_fn(data,state)
import hashlib;import os;from typing import TypedDict;import torch;from torch.utils.cpp_extension import load_inline;D_NBLK=8;D_CPS=1;D_STAGES=int((("4"if D_NBLK==8 else"3")if D_CPS==1 else"2"));D_TAIL=(64,2);D_REGS=tuple(int(v)for v in(("72,216"if D_NBLK==8 else"104,128")if D_CPS==1 else"48,96").split(","));D_NBC=0;D_XQ=1;D_EARLY=1;D_TAILRULE_MINM=9;D_ORD=0;D_EPO=int(("1"if D_CPS==1 and D_NBLK==8 else"0"));D_AFIRST=0;D_REL=0;D_PC=2;D_GS=int(("4"if D_CPS==1 else"2"));D_FS=1;D_FI=0;D_UNR=1;D_MAXNREG=0;D_CLASSES=(8,16);D_MAXM=64;D_F5_ON=True;D_F5_FORCE_F8={"all":tuple(range(256)),"half":tuple(range(0,256,2)),"one":(5,)}.get('',());D_CUDA_SRC=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
#if DZ_DECNI
#define DECODE_ATTR __device__ __noinline__
#else
#define DECODE_ATTR __device__ __forceinline__
#endif
namespace{
constexpr int TOPK=8,H=4096,NL=32,D_MAXM=@D_MAXM@,D_MAXR=D_MAXM*TOPK;
constexpr int NCLS=@NCLS@;__host__ __device__ constexpr int cls_n(int c){return @NTERN@;}constexpr int CHMAX=cls_n(NCLS-1),MAXCH=NL+D_MAXR/CHMAX;constexpr int D_NBLK=@D_NBLK@,QPT=D_NBLK/2;constexpr int KS=64,T1=(512+D_NBLK-1)/D_NBLK,T2=(256+D_NBLK-1)/D_NBLK;constexpr int R1=512-(T1-1)*D_NBLK,R2=256-(T2-1)*D_NBLK;static_assert(R1%4==0&&R2%4==0,"short tiles: whole warpgroups idle");DEV int tile_blocks(int phase,int t){return t==(phase?T2:T1)-1?(phase?R2:R1):D_NBLK;}constexpr int KG=8,KST=KS/KG;constexpr int RS=1040,RSE=RS/2,ACT=CHMAX*RS;constexpr int CODE8=D_NBLK*512,SCD=KG*CODE8,WSTAGE8D=SCD+D_NBLK*32*16,WSTAGE5=SCD+D_NBLK*320;constexpr int QREC5=WSTAGE5/QPT,QREC8=WSTAGE8D/QPT;static_assert(QREC5==8192+640&&QREC8==8192+1024&&QREC5%16==0,"quarter records");constexpr int WSTAGE6=SCD+D_NBLK*384,QREC6=WSTAGE6/QPT;static_assert(QREC6==8192+768&&QREC6%16==0,"F6-D quarter records");constexpr int STAGE=ACT+WSTAGE8D;static_assert(STAGE%128==0&&WSTAGE5%16==0,"stage alignment");constexpr int NCW=D_NBLK/4,NCT=NCW*128,NTHREADS=128+NCT;constexpr int S=@D_STAGES@,UQ=4,D_CPS=@D_CPS@;constexpr int BASE_REGS=(65536/(NTHREADS*D_CPS))/8*8,PREG=@PREG@,CREG=@CREG@;static_assert(128*PREG+NCT*CREG<=NTHREADS*BASE_REGS,"setmaxnreg budget");constexpr int UNIT_BYTES=KST*WSTAGE8D;constexpr uint32_t SCALE_MASK=0x0FF00FF0u;constexpr float SCALE_POST=1048576.f;constexpr int SY_QUEUE=0,SY_GATHER=1,SY_ITEM=4,SY_P1CNT=5,SY_DONE1=16,MW=2;constexpr int SY_SS=SY_DONE1+MAXCH*2*MW;constexpr int TAIL_L=@TAILL@,TP=@TAILP@,TW=D_NBLK/TP,NSPL=TP;constexpr int D_ORD=@D_ORD@;constexpr int D_AFIRST=@D_AFIRST@;constexpr int D_REL=@D_REL@;constexpr int D_PC=@D_PC@;constexpr int D_GS=@D_GS@;constexpr int D_UNR=@D_UNR@;constexpr int D_FS=@D_FS@;constexpr int D_FI=@D_FI@;constexpr int SYPF=@SYPF@;constexpr int D_NBC=@D_NBC@;constexpr int D_XQ=@D_XQ@;static_assert((TP==2||(TP==4&&D_NBLK==8))&&KST/TP>=2&&TW%2==0,"tail units of 4 or 2 blocks, at least 2 ring stages (the claim-ahead)");constexpr int SY_D2C=SY_SS+D_MAXR,SY_WORDS=SY_D2C+MAXCH;constexpr int D_EPO=@D_EPO@;__shared__ float g_red[D_EPO?1:(TP-1)*TW*32*4];static_assert(!D_EPO||(TW>=2&&D_NBLK==8),"epilogue warps: each takes TW / 2 blocks of a split unit (D_NBLK 8 only)");constexpr int SY_HDR=64,SY_AREA=(SY_WORDS+63)/64*64,SY_TOTAL=SY_HDR+2*SY_AREA;constexpr int RALIGN=D_CPS==1?1024:128;constexpr int SMEM_DYN=S*STAGE+RALIGN;static_assert(D_CPS==1?SMEM_DYN+12*1024<=232448:2*(SMEM_DYN+8*1024+1024)<=233472,"shared memory");__shared__ int*g_sy;__shared__ int g_ep;struct GParams{const uint8_t*W13D;const uint8_t*W2D;const uint32_t*f5c;const int*lay;const float*gs13;const float*gs2;const bf16*x;const int*ids;const float*tw;const bf16*norm_w;bf16*xs;bf16*inter;float*z;bf16*out;int*sync;u64*trace;int M,local_start,n_local;uint32_t sor;uint32_t zero;};DEV uint32_t smem_u32(const void*p){return static_cast<uint32_t>(__cvta_generic_to_shared(p));}DEV uint32_t elect_one(){uint32_t pred=0;asm volatile("{\n .reg .b32 r;\n .reg .pred p;\n elect.sync r|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(pred));return pred;}DEV int uni(int v){return __shfl_sync(0xffffffffu,v,0);}DEV uint32_t uni(uint32_t v){return __shfl_sync(0xffffffffu,v,0);}template<typename T>DEV const T*uni(const T*v){const u64 a=reinterpret_cast<u64>(v);return reinterpret_cast<const T*>(((u64)uni((uint32_t)(a>>32))<<32)|uni((uint32_t)a));}DEV void mbar_init(uint32_t bar,uint32_t n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(n):"memory");}DEV void mbar_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(bar),"r"(bytes):"memory");}DEV void mbar_expect_tx_only(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(bytes):"memory");}DEV void mbar_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(bar):"memory");}DEV void cp_async16(uint32_t dst,const void*src){
asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src):"memory");}DEV void cp_async4(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"::"r"(dst),"l"(src):"memory");}DEV void cp_async_mbar_arrive(uint32_t bar){asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n"::"r"(bar):"memory");}DEV bool mbar_try(uint32_t bar,uint32_t parity){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity):"memory");return ok!=0;}DEV void mbar_wait(uint32_t bar,uint32_t parity){while(!mbar_try(bar,parity)){}}DEV uint64_t l2_policy(){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n":"=l"(pol));return pol;}DEV void tma_1d_hint(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar,uint64_t pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");}DEV void tma_1d(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}DEV void prefetch_l2(const void*src,uint32_t bytes){asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n"::"l"(src),"r"(bytes):"memory");}DEV int ld_acquire(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");return v;}DEV u64 ld_acquire64(const u64*p){u64 v;asm volatile("ld.acquire.gpu.global.b64 %0, [%1];\n":"=l"(v):"l"(p):"memory");return v;}DEV float4 ld_cg4(const float*p){float4 r;asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n":"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w):"l"(p));return r;}DEV float ld_cg1(const float*p){float r;asm volatile("ld.global.cg.f32 %0, [%1];\n":"=f"(r):"l"(p));return r;}DEV void red_add_f32(float*p,float v){asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n"::"l"(p),"f"(v):"memory");}DEV int atom_add_s32(int*p,int v){int old;asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(old):"l"(p),"r"(v):"memory");return old;}DEV float ex2_ftz(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;\n":"=f"(y):"f"(x));return y;}template<int NV>DEV void tr_step(float*x,int lane,int mask,int&off,bool&leader){if constexpr(NV%2==0){constexpr int h=NV/2;const bool hi=(lane&mask)!=0;
#pragma unroll
for(int i=0;i<h;++i){const float send=hi?x[i]:x[i+h],keep=hi?x[i+h]:x[i];x[i]=keep+__shfl_xor_sync(0xffffffffu,send,mask);}if(hi)off+=h;}else{
#pragma unroll
for(int i=0;i<NV;++i)x[i]+=__shfl_xor_sync(0xffffffffu,x[i],mask);leader=leader&&!(lane&mask);}}__host__ __device__ constexpr int tr_next(int nv){return nv%2==0?nv/2:nv;}DEV void fence_proxy_global(){asm volatile("fence.proxy.async.global;\n":::"memory");}DEV void named_bar(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}DEV void named_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n"::"r"(id),"r"(n):"memory");}DEV u64 gtime(){u64 t;asm volatile("mov.u64 %0, %globaltimer;":"=l"(t));return t;}struct Mbox{u64*addr;u64 val;int op;};__shared__ Mbox g_mbox[3];DEV void sig_post(int c,int w,int lane,u64*addr,u64 val,int op){named_bar(11+c,160);if(w==0&&lane==0){g_mbox[c].addr=addr;g_mbox[c].val=val;g_mbox[c].op=op;}named_arrive(8+c,160);}DEV void sig_helper(int c,u64*tr){const int lane=threadIdx.x&31;named_arrive(11+c,160);for(;;){named_bar(8+c,160);const int op=g_mbox[c].op;u64*const addr=g_mbox[c].addr;const u64 val=g_mbox[c].val;if(op==0)break;if(lane==0){if(op==1)asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.or.b64 [%0], %1;\n red.relaxed.gpu.global.add.s32 [%2], 1;\n"::"l"(addr),"l"(val),"l"(g_sy+SY_P1CNT):"memory");else asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], %1;\n"::"l"(addr),"r"((int)val):"memory");if(DY_TRACE&&tr)tr[133+c]=gtime();}__syncwarp();named_arrive(11+c,160);}}DEV uint4 lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}DEV uint2 lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n":"=r"(v.x),"=r"(v.y):"r"(a));return v;}DEV uint32_t lds32(uint32_t a){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];\n":"=r"(v):"r"(a));return v;}DEV void mma_bf16(float*d,const uint32_t(&a)[4],uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}DEV void ldsm_x4(uint32_t(&r)[4],uint32_t addr){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(addr));}DEV void dequant_codes(uint32_t w,uint32_t(&p)[4]){constexpr uint32_t M=0x81C081C0u;p[0]=w&M;p[1]=(w<<4)&M;p[2]=__funnelshift_l(w,w,10)&M;p[3]=((w<<6)^(w>>2))&M;}DEV uint32_t scales_even(uint32_t u,uint32_t sor){return(u&SCALE_MASK)|sor;}DEV uint32_t scales_odd(uint32_t u,uint32_t sor){return(__funnelshift_l(u,u,8)&SCALE_MASK)|sor;}DEV uint32_t dom5(uint32_t w,int r,uint32_t c){const uint32_t m=r?(0x01F001F0u<<r)|(0x01F001F0u>>(32-r)):0x01F001F0u;const uint32_t x=w&m;return __funnelshift_r(x,x,r)+c;}constexpr uint32_t F6D=0x04000400u,F6M=0x03F003F0u;DEV uint32_t f6r(uint32_t w,int r,uint32_t c){return(__funnelshift_r(w,w,r)&F6M)|c;}DEV uint32_t mult6d(uint32_t o0,uint32_t o1,uint32_t o2,int m,uint32_t c){switch(m){case 0:return(o0&F6M)|c;case 1:return f6r(o0,6,c);case 2:return f6r(o1,4,c);case 3:return f6r(o1,10,c);case 4:return f6r(o2,8,c);case 5:return f6r(o2,30,c);case 6:return f6r((o0&0x000F000Fu)|(o1&~0x000F000Fu),28,c);default:return f6r((o1&0x00C000C0u)|(o2&~0x00C000C0u),2,c);}}DEV uint32_t mult5d(uint32_t o0,uint32_t o1,uint32_t wr,int m,uint32_t c){switch(m){case 0:return dom5(o0,1,c);case 1:return dom5(o0,6,c);case 2:return dom5(o0,11,c);case 3:return dom5(o1,5,c);case 4:return dom5(o1,10,c);case 5:return dom5(o1,31,c);case 6:return dom5(wr,28,c);default:return((o0&0x00100010u)|(wr&0x00E000E0u)|(o1&0x01000100u))+c;}}DEV uint32_t bmul(uint32_t a,bf162 s){bf162 r=__hmul2(*reinterpret_cast<bf162*>(&a),s);return*reinterpret_cast<uint32_t*>(&r);}DEV void scale_fragment(uint32_t(&p)[4],uint32_t s){const bf162 sp=*reinterpret_cast<bf162*>(&s);const bf162 lo=__low2bfloat162(sp),hi=__high2bfloat162(sp);p[0]=bmul(p[0],lo);p[1]=bmul(p[1],hi);p[2]=bmul(p[2],lo);p[3]=bmul(p[3],hi);}struct Rt{int cnt[NL];int off[NL+1];
int nch,n1,n2,ntail,nunits;unsigned char ch_gb[MAXCH],ch_gk[MAXCH];int ch_e[MAXCH],ch_r0[MAXCH],ch_m[MAXCH];short route_token[D_MAXR];short slot_route[D_MAXR];};DEV int cls_of(int m){int c=0;
#pragma unroll
for(int i=0;i<NCLS-1;++i)c+=m>cls_n(i);return c;}struct UnitInfo{int phase,ci,t,e,r0,m,cls,j0,j1;int part;int nb;int lay;uint32_t cbl;float gsl;uint32_t nwl;};
#define FMT_OF(fl) (((fl) & 2048) ? 3 : ((fl) & 128) ? 1 : 2)
#define QREC_OF(l)((l)==2?(uint32_t)QREC5:(l)==3?(uint32_t)QREC6:(uint32_t)QREC8)
DEV int dperm_pair(int q){return(q&~31)|((q&7)<<2)|((q>>3)&3);}
DECODE_ATTR UnitInfo decode(const Rt&R,int u){
UnitInfo x;x.phase=u>=R.n1;int k=x.phase?u-R.n1:u;const int T=x.phase?T2:T1;x.part=-1;if(x.phase&&k>=R.n2-R.ntail){constexpr int UT=(R2==D_NBLK?T2:T2-1)*TP+(R2==D_NBLK?0:1);const int kk=k-(R.n2-R.ntail),c=kk/UT,r=kk-c*UT;const bool whole=R2!=D_NBLK&&r==UT-1;k=R.n2-R.ntail+c*T2+(whole?T2-1:r/TP);x.part=whole?-1:r%TP;}
const int cq=x.phase?k/T2:k/T1,b=R.ch_gb[cq],gk=R.ch_gk[cq],o=k-b*T;
static_assert(4*T1<=256&&D_MAXM<=64,"decode's reciprocals");const int qt=(o*(gk==1?65536:gk==2?32768:gk==3?21846:16384))>>16;x.ci=b+(o-qt*gk);x.t=qt;x.j0=0;x.j1=x.part>=0?KST/TP:KST;x.nb=x.part>=0?TW:tile_blocks(x.phase,x.t);x.e=R.ch_e[x.ci];x.r0=R.ch_r0[x.ci];x.m=R.ch_m[x.ci];x.cls=cls_of(x.m);return x;}__shared__ UnitInfo g_qinfo[UQ];__shared__ __align__(16)uint32_t g_qf5[UQ][D_NBLK];__shared__ float g_qgs[UQ];__shared__ __align__(16)unsigned short g_qnw[UQ][16*D_NBLK];__shared__ int g_early,g_fs;__shared__ __align__(8)uint64_t g_xb[3];__shared__ u64 g_wt,g_le,g_w0;constexpr int D_EARLY=@D_EARLY@;static_assert(D_EARLY>=0&&D_EARLY<=S,"early stages");__shared__ uint32_t g_ring,g_fullb;
DECODE_ATTR UnitInfo decode(const Rt&R,int u);
template<int FL>DEV void early_issue(const GParams&p,const Rt&R){g_early=0;const int nunits=R.nunits,u=blockIdx.x;if(u>=nunits||u>=R.n1)return;
const UnitInfo un=decode(R,u);
const int lay=(FL&256)?__ldg(p.lay+p.local_start+un.e):FMT_OF(FL);
const int ge=p.local_start+un.e;
const uint8_t*W=un.phase?p.W2D+((size_t)ge*T2+un.t)*UNIT_BYTES:p.W13D+((size_t)ge*T1+un.t)*UNIT_BYTES;const uint32_t wq=QREC_OF(lay),wst=QPT*wq;const bool split=un.part>=0;const int KP=split?TP:1,b0=split?un.part*TW:0,nb=un.nb;const uint32_t wbytes=(uint32_t)(nb/2)*wq;W+=(b0/2)*wq;const uint64_t wpol=l2_policy();const int n=min(D_EARLY,un.j1-un.j0);g_fs=0;for(int j=0;j<n;++j){const uint32_t sb=g_ring+j*STAGE,fb=g_fullb+8*j;if(D_FS>1&&j==0&&!split){constexpr int QP=4/D_FS;mbar_expect_tx_only(fb,(uint32_t)QP*wq);tma_1d_hint(sb+ACT,W+(size_t)un.j0*wst,QP*wq,fb,wpol);for(int i=1;i<D_FS;++i){const uint32_t xb=smem_u32(&g_xb[i-1]);mbar_expect_tx(xb,(uint32_t)QP*wq);tma_1d_hint(sb+ACT+i*QP*wq,W+(size_t)un.j0*wst+i*QP*wq,QP*wq,xb,wpol);}g_fs=1;continue;}mbar_expect_tx_only(fb,(uint32_t)KP*wbytes);for(int ks=0;ks<KP;++ks)tma_1d_hint(sb+ACT+ks*wbytes,W+(size_t)((un.j0+j)*KP+ks)*wst,wbytes,fb,wpol);}if(DY_TRACE&&DY_TRACE&&p.trace)p.trace[blockIdx.x*256+6]=gtime();g_early=n;}constexpr int D_MRT=36;constexpr int RQ=(D_MRT*TOPK+NTHREADS-1)/NTHREADS,NGRP=RQ*(NTHREADS/32);template<int FL>
DEV void routing_a(const GParams&p,Rt&R,int*gcnt,int(&ev)[RQ],unsigned(&before)[RQ]){
constexpr int DORD=(FL&4096)?2:D_ORD;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int n_slots=p.M*TOPK;
#pragma unroll
for(int q=0;q<RQ;++q){
const int i=tid+NTHREADS*q;
    ev[q] = i < n_slots ? __ldg(&p.ids[i]) : -1;
}for(int i=tid;i<NGRP*NL;i+=NTHREADS)gcnt[i]=0;if(tid<NL)R.cnt[tid]=0;__syncthreads();if(DY_TRACE&&p.trace&&tid==0)p.trace[blockIdx.x*256+120]=gtime();
#pragma unroll
for(int q=0;q<RQ;++q){
int e=ev[q]-p.local_start;
if(ev[q]<0||e<0||e>=p.n_local)e=-1;
ev[q]=e;const unsigned peers=__match_any_sync(0xffffffffu,e);before[q]=__popc(peers&((1u<<lane)-1));if(e>=0&&before[q]==0){gcnt[e*NGRP+q*(NTHREADS/32)+warp]=__popc(peers);atomicAdd(&R.cnt[e],__popc(peers));}}__syncthreads();if(DY_TRACE&&p.trace&&tid==0)p.trace[blockIdx.x*256+121]=gtime();if(warp==0){
const int me=lane<p.n_local?R.cnt[lane]:0;
constexpr int CHM_=(FL&4096)?CHMAX:8;
const int k=(me+CHM_-1)/CHM_,cs=k?(me+k-1)/k:0,ml=me-(k-1)*cs;
int inc=me,kinc=k;
#pragma unroll
for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(0xffffffffu,inc,o),vk=__shfl_up_sync(0xffffffffu,kinc,o);if(lane>=o){inc+=v;kinc+=vk;}}int off=inc-me,base=kinc-k,nch=__shfl_sync(0xffffffffu,kinc,31);unsigned small=0u;if constexpr(DORD==1){const int cl=me>CHMAX?0:me>16/TP?1:2;const int kk=k<<(10*cl);int pinc=kk;
#pragma unroll
for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(0xffffffffu,pinc,o);if(lane>=o)pinc+=v;}const int tot=__shfl_sync(0xffffffffu,pinc,31),t0=tot&1023,t1=(tot>>10)&1023;base=(cl==0?0:cl==1?t0:t0+t1)+(((pinc-kk)>>(10*cl))&1023);small=__ballot_sync(0xffffffffu,me>0&&cl==2);}else if constexpr(DORD==2){unsigned r=__ballot_sync(0xffffffffu,me>0&&me<=16/TP),tl=0u;
#pragma unroll
for(int i=0;i<TAIL_L/T2;++i)if(r){const unsigned b=1u<<(31-__clz(r));tl|=b;r&=~b;}const int cl=(tl>>lane)&1,kk=k<<(10*cl);int pinc=kk;
#pragma unroll
for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(0xffffffffu,pinc,o);if(lane>=o)pinc+=v;}const int t0=__shfl_sync(0xffffffffu,pinc,31)&1023;base=(cl?t0:0)+(((pinc-kk)>>(10*cl))&1023);small=tl;}
if(lane<p.n_local)R.off[lane]=off;
if(lane==31)R.off[p.n_local]=inc;
#pragma unroll 1
for(int c=0;c<k;++c){
R.ch_e[base+c]=lane;R.ch_r0[base+c]=off+c*cs;R.ch_m[base+c]=c<k-1?cs:ml;R.ch_gb[base+c]=(unsigned char)base;R.ch_gk[base+c]=(unsigned char)k;}const unsigned bad=__ballot_sync(0xffffffffu,k>0&&cs>16/TP),has=__ballot_sync(0xffffffffu,me>0);const unsigned cand=DORD?small:bad?has&~((2u<<(31-__clz(bad)))-1u):has;const int nsplit=min(__popc(cand),TAIL_L/T2);if(elect_one()){R.nch=nch;R.ntail=nsplit*T2;R.n1=nch*T1;R.n2=nch*T2;R.nunits=R.n1+R.n2-R.ntail+nsplit*((R2==D_NBLK?T2:T2-1)*TP+(R2==D_NBLK?0:1));}__syncwarp();if(elect_one())early_issue<FL>(p,R);__syncwarp();}else{constexpr int GPL=(NGRP+31)/32;
#pragma unroll 1
for(int e=warp-1;e<p.n_local;e+=NTHREADS/32-1){
int c[GPL],s=0;
#pragma unroll
for(int k=0;k<GPL;++k){const int gi=lane*GPL+k;c[k]=gi<NGRP?gcnt[e*NGRP+gi]:0;s+=c[k];}int inc=s;
#pragma unroll
for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(0xffffffffu,inc,o);if(lane>=o)inc+=v;}int run=inc-s;
#pragma unroll
for(int k=0;k<GPL;++k){const int gi=lane*GPL+k;if(gi<NGRP)gcnt[e*NGRP+gi]=run;run+=c[k];}}}__syncthreads();if(DY_TRACE&&p.trace&&tid==0)p.trace[blockIdx.x*256+122]=gtime();}
DEV void routing_b(const GParams&p,Rt&R,const int*gcnt,const int(&ev)[RQ],const unsigned(&before)[RQ]){
const int tid=threadIdx.x,warp=tid>>5;
const int n_slots=p.M*TOPK;
#pragma unroll
for(int q=0;q<RQ;++q){
const int i=tid+NTHREADS*q,e=ev[q];if(i<n_slots){int pos=-1;if(e>=0){pos=R.off[e]+gcnt[e*NGRP+q*(NTHREADS/32)+warp]+before[q];R.route_token[pos]=(short)(i/TOPK);}R.slot_route[i]=(short)pos;}}}DEV void post_unit(const GParams&p,int q,int u,const UnitInfo&un,uint32_t qfull,volatile int*qunit,int k){qunit[q]=u;if(u>=0){g_qinfo[q]=un;const int ge0=p.local_start+un.e;cp_async4(smem_u32(&g_qgs[q]),(un.phase?p.gs2:p.gs13)+ge0);if(un.lay==2){const uint4*f=reinterpret_cast<const uint4*>(p.f5c+(size_t)ge0*768+(un.phase?512:0)+un.t*D_NBLK);
#pragma unroll
for(int i=0;i<D_NBLK/4;++i)cp_async16(smem_u32(&g_qf5[q][4*i]),f+i);}if(un.phase){const uint4*nw=reinterpret_cast<const uint4*>(p.norm_w+un.t*(16*D_NBLK));
#pragma unroll 4
for(int i=0;i<2*D_NBLK;++i)cp_async16(smem_u32(&g_qnw[q][8*i]),nw+i);}cp_async_mbar_arrive(qfull+8*q);}mbar_arrive(qfull+8*q);if(k==0&&DY_TRACE&&p.trace)p.trace[blockIdx.x*256+118]=gtime();}__shared__ int g_pre;template<int FL>DEV void first_issue(const GParams&p,const Rt&R,uint32_t ring,uint32_t fullb,uint32_t qfull,volatile int*qunit){g_pre=0;const int nunits=R.nunits,u=blockIdx.x;if(u>=nunits)return;
UnitInfo un=decode(R,u);
if(un.phase||un.part>=0||(FL&4))return;un.lay=(FL&256)?__ldg(p.lay+p.local_start+un.e):FMT_OF(FL);post_unit(p,0,u,un,qfull,qunit,0);
const int ge=p.local_start+un.e,early=g_early;
const uint8_t*W=p.W13D+((size_t)ge*T1+un.t)*UNIT_BYTES;const uint32_t wq=QREC_OF(un.lay),wst=QPT*wq,wbytes=(uint32_t)(un.nb/2)*wq,abytes=(uint32_t)un.m*1024u;const short*rtok=R.route_token+un.r0;const uint64_t wpol=l2_policy();const int npre=D_FI==1?min(S,un.j1-un.j0):min(D_FI-1,un.j1-un.j0);for(int j=0;j<npre;++j){const uint32_t sb=ring+j*STAGE,fb=fullb+8*j;mbar_expect_tx(fb,j<early?abytes:abytes+wbytes);for(int n=0;n<un.m;++n)tma_1d(sb+n*RS,p.x+(size_t)rtok[n]*H+(un.j0+j)*512,1024,fb);if(j>=early)tma_1d_hint(sb+ACT,W+(size_t)(un.j0+j)*wst,wbytes,fb,wpol);}g_pre=npre;}template<int FL,int PH,int KP>DEV void produce_stages(const GParams&p,const Rt&R,const UnitInfo&un,uint32_t ring,uint32_t fullb,uint32_t emptyb,uint64_t wpol,int&st,int&slot,uint32_t&epar,int early,bool direct,bool&gathered,bool&p1all,int&claimed,const uint8_t*W,uint32_t wbytes,uint32_t wst){static_assert(PH==1||KP==1,"phase-1 units are whole");const int lane=threadIdx.x&31;const int m=(un.m),r0=(un.r0),j0=(un.j0),j1=(un.j1);const uint32_t abytes=(uint32_t)m*RS;const uint32_t bytes=(uint32_t)KP*(wbytes+((FL&4)?0u:(PH||!direct)?abytes:(uint32_t)m*1024u));const uint32_t bytes_early=bytes-(uint32_t)KP*wbytes;const bf16*ap=(PH?p.inter:p.xs)+(size_t)r0*RSE+(size_t)(j0*KP)*(D_MAXR*RSE);const uint8_t*wp=W+(size_t)(j0*KP)*wst;const u64*maskw=reinterpret_cast<const u64*>(g_sy+SY_DONE1)+(un.ci)*MW;u64 ready=0;int rword=-1;int cq=0;for(int j=j0;j<j1;++j,++st,ap+=KP*(D_MAXR*RSE),wp+=KP*wst){if(j==j1-2){if(true)cq=atom_add_s32(&g_sy[SY_QUEUE],1);if(!D_NBC)claimed=(int)gridDim.x+(cq);}if(st>=S)mbar_wait(emptyb+8*slot,epar);const uint32_t sb=ring+slot*STAGE,fb=fullb+8*slot;const bool wout=st>=early;if constexpr(!PH){if(!(FL&4)&&!direct&&!gathered){while(ld_acquire(&g_sy[SY_GATHER])<(int)gridDim.x)__nanosleep(32);fence_proxy_global();gathered=true;}if(true){mbar_expect_tx(fb,wout?bytes:bytes_early);if(!(FL&4)){if(direct){const short*rtok=R.route_token+r0;for(int n=0;n<m;++n)tma_1d(sb+n*RS,p.x+(size_t)rtok[n]*H+j*512,1024,fb);}else{tma_1d(sb,ap,abytes,fb);}}if(wout)tma_1d_hint(sb+ACT,wp,wbytes,fb,wpol);}}else{if(true){mbar_expect_tx(fb,wout?bytes:bytes_early);if(wout)
#pragma unroll
for(int ks=0;ks<KP;++ks)tma_1d_hint(sb+ACT+ks*wbytes,wp+(size_t)ks*wst,wbytes,fb,wpol);}if(!p1all){constexpr int NBITS=KP*16;const int bb=j*NBITS;const u64 need=(NBITS==64?~0ull:((1ull<<NBITS)-1))<<(bb&63);if((bb>>6)!=rword||(ready&need)!=need){rword=bb>>6;int cnt;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n":"=r"(cnt):"l"(g_sy+SY_P1CNT):"memory");ready=ld_acquire64(maskw+rword);if(cnt>=128*R.nch){cnt=ld_acquire(g_sy+SY_P1CNT);p1all=true;}while(!p1all&&(ready&need)!=need){__nanosleep(64);ready=ld_acquire64(maskw+rword);}fence_proxy_global();}}if(!(FL&4)&&true)
#pragma unroll
for(int ks=0;ks<KP;++ks)tma_1d(sb+ks*((16/TP)*RS),ap+(size_t)ks*(D_MAXR*RSE),abytes,fb);}if(++slot==S){slot=0;epar^=1u;}}if(D_NBC)claimed=(int)gridDim.x+(cq);}template<int FL>DEV void producer(const GParams&p,const Rt&R,uint32_t ring,uint32_t fullb,uint32_t emptyb,uint32_t qfull,uint32_t qempty,volatile int*qunit){static_assert(D_PC==2&&!D_AFIRST&&!D_FI,"the lean producer: phase-2 polls until all of phase 1 is done, nothing else");const int nunits=(R.nunits);const uint64_t wpol=(l2_policy());ring=(ring);fullb=(fullb);emptyb=(emptyb);int st=0,slot=0;uint32_t epar=1u;int u=(int)blockIdx.x;bool gathered=false,p1all=false;const int early=(g_early),lane=threadIdx.x&31;for(int k=0;;++k){if(u>=nunits)u=-1;const int q=k%UQ;UnitInfo un;if(u>=0){
un=decode(R,u);
if(k==0&&DY_TRACE&&p.trace&&true)p.trace[blockIdx.x*256+117]=gtime();un.lay=(FL&256)?__ldg(p.lay+p.local_start+un.e):FMT_OF(FL);}if(k>=UQ)mbar_wait(qempty+8*q,((k/UQ)-1)&1);if(true)post_unit(p,q,u,un,qfull,qunit,k);if(u<0)break;
const int ge=p.local_start+un.e;
const uint8_t*W=un.phase?p.W2D+((size_t)ge*T2+un.t)*UNIT_BYTES:p.W13D+((size_t)ge*T1+un.t)*UNIT_BYTES;const uint32_t wq=QREC_OF(un.lay),wst=(QPT*wq);const bool split=un.part>=0;const int b0=split?un.part*TW:0;const uint32_t wbytes=((uint32_t)(un.nb/2)*wq);W=(W+(b0/2)*wq);const bool direct=k==0;int claimed=0;if(!un.phase)produce_stages<FL,0,1>(p,R,un,ring,fullb,emptyb,wpol,st,slot,epar,early,direct,gathered,p1all,claimed,W,wbytes,wst);else if(!split)produce_stages<FL,1,1>(p,R,un,ring,fullb,emptyb,wpol,st,slot,epar,early,direct,gathered,p1all,claimed,W,wbytes,wst);else produce_stages<FL,1,TP>(p,R,un,ring,fullb,emptyb,wpol,st,slot,epar,early,direct,gathered,p1all,claimed,W,wbytes,wst);u=claimed;}}template<int N>DEV void unit_epilogue(const GParams&p,const UnitInfo&un,float(&d)[N/2],int c,int w,int lane,int blk,bool act){const int g=lane>>2,t4=lane&3;const int ge=p.local_start+un.e,r0=un.r0,m=un.m;if(!un.phase){const float sc=un.gsl*SCALE_POST;const int f=((un.t*D_NBLK+blk)<<3)+g;const bool odd=g&1;const int n0=2*t4+(odd?1:0);bf16*o=p.inter+((size_t)(f>>9)*D_MAXR+r0+n0)*RSE+(f&510);constexpr float L2E=1.4426950408889634f;
#pragma unroll
for(int nt=0;nt<N/8;++nt){const float g0=d[4*nt]*sc,g1=d[4*nt+1]*sc;const float v0=__fdividef(g0,1.f+ex2_ftz(-L2E*g0))*(d[4*nt+2]*sc);const float v1=__fdividef(g1,1.f+ex2_ftz(-L2E*g1))*(d[4*nt+3]*sc);const float rv=__shfl_xor_sync(0xffffffffu,odd?v0:v1,4);const bf162 pk=odd?__floats2bfloat162_rn(rv,v1):__floats2bfloat162_rn(v0,rv);if(nt*8+n0<m)*reinterpret_cast<bf162*>(o+(size_t)nt*8*RSE)=pk;}fence_proxy_global();const int bit=un.t*NCW+c;sig_post(c,w,lane,reinterpret_cast<u64*>(g_sy+SY_DONE1)+un.ci*MW+(bit>>6),1ull<<(bit&63),1);}else{const int nact=min(max((un.part<0?un.nb:TW)-4*c,0),4);const bool post=nact>0;if(!act){if(post)sig_post(c,w,lane,reinterpret_cast<u64*>(&g_sy[SY_D2C+un.ci]),nact,2);return;}const float sc=un.gsl*SCALE_POST;float*ss=reinterpret_cast<float*>(g_sy+SY_SS);float sq[N/8][2];const int h=((un.t*D_NBLK+blk)<<4)+g;const float wl=sc*(1.f+__uint_as_float(un.nwl<<16)),wh=sc*(1.f+__uint_as_float(un.nwl&0xFFFF0000u));float*o=p.z+(size_t)r0*H+h;
#pragma unroll
for(int nt=0;nt<N/8;++nt){const int n=nt*8+2*t4;const float z00=d[4*nt]*wl,z01=d[4*nt+1]*wl,z10=d[4*nt+2]*wh,z11=d[4*nt+3]*wh;sq[nt][0]=sq[nt][1]=0.f;if(n<m){o[(size_t)n*H]=z00;o[(size_t)n*H+8]=z10;sq[nt][0]=z00*z00+z10*z10;}if(n+1<m){o[(size_t)(n+1)*H]=z01;o[(size_t)(n+1)*H+8]=z11;sq[nt][1]=z01*z01+z11*z11;}}constexpr int V0=N/4,V1=tr_next(V0),V2=tr_next(V1),V3=tr_next(V2);float x[V0];
#pragma unroll
for(int nt=0;nt<N/8;++nt){x[2*nt]=sq[nt][0];x[2*nt+1]=sq[nt][1];}int off=0;bool leader=true;tr_step<V0>(x,lane,4,off,leader);tr_step<V1>(x,lane,8,off,leader);tr_step<V2>(x,lane,16,off,leader);
#pragma unroll
for(int i=0;i<V3;++i){const int v=off+i,n=(v>>1)*8+2*t4+(v&1);if(leader&&n<m)red_add_f32(&ss[r0+n],x[i]);}if(post)sig_post(c,w,lane,reinterpret_cast<u64*>(&g_sy[SY_D2C+un.ci]),nact,2);}}struct AccHdr{int phase,part,ci,t,r0,m,cls,stop;float gsl;};__shared__ AccHdr g_ahdr;__shared__ __align__(16)float g_acc[D_EPO?8:1][D_EPO?8:1][D_EPO?32:1];__shared__ uint32_t g_anw[D_EPO?8:1][D_EPO?32:1];__shared__ uint32_t g_accb;template<int N,int FL>DEV void epi_unit(const GParams&p,const AccHdr&hd,int h,int lane,u64*tr){constexpr int NA=N/2;const int g=lane>>2,t4=lane&3;const bool split=hd.part>=0;const int nb=split?TW/2:4,b0=split?h*(TW/2):4*h;const int r0=hd.r0,m=hd.m;const float sc=hd.gsl*SCALE_POST;u64*addr;u64 val;if(!hd.phase){const bool odd=g&1;const int n0=2*t4+(odd?1:0);constexpr float L2E=1.4426950408889634f;
#pragma unroll 1
for(int b=0;b<nb;++b){const int blk=b0+b;float d[NA];
#pragma unroll
for(int i=0;i<NA;++i)d[i]=g_acc[blk][i][lane];const int f=((hd.t*8+blk)<<3)+g;bf16*o=p.inter+((size_t)(f>>9)*D_MAXR+r0+n0)*RSE+(f&510);
#pragma unroll
for(int nt=0;nt<N/8;++nt){const float g0=d[4*nt]*sc,g1=d[4*nt+1]*sc;const float v0=__fdividef(g0,1.f+ex2_ftz(-L2E*g0))*(d[4*nt+2]*sc);const float v1=__fdividef(g1,1.f+ex2_ftz(-L2E*g1))*(d[4*nt+3]*sc);const float rv=__shfl_xor_sync(0xffffffffu,odd?v0:v1,4);const bf162 pk=odd?__floats2bfloat162_rn(rv,v1):__floats2bfloat162_rn(v0,rv);if(nt*8+n0<m)*reinterpret_cast<bf162*>(o+(size_t)nt*8*RSE)=pk;}}__syncwarp();if(elect_one())mbar_arrive(g_accb+8);fence_proxy_global();const int bit=hd.t*NCW+h;addr=reinterpret_cast<u64*>(g_sy+SY_DONE1)+hd.ci*MW+(bit>>6);val=1ull<<(bit&63);__syncwarp();if(elect_one())asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.or.b64 [%0], %1;\n red.relaxed.gpu.global.add.s32 [%2], 1;\n"::"l"(addr),"l"(val),"l"(g_sy+SY_P1CNT):"memory");}else{float*ss=reinterpret_cast<float*>(g_sy+SY_SS);float sq[N/8][2];
#pragma unroll
for(int nt=0;nt<N/8;++nt)sq[nt][0]=sq[nt][1]=0.f;
#pragma unroll 1
for(int b=0;b<nb;++b){const int wb=b0+b,blk=split?hd.part*TW+wb:wb;float d[NA];
#pragma unroll
for(int i=0;i<NA;++i)d[i]=g_acc[wb][i][lane];if(split)
#pragma unroll
for(int kp=1;kp<TP;++kp)
#pragma unroll
for(int i=0;i<NA;++i)d[i]+=g_acc[wb+kp*TW][i][lane];const uint32_t nwl=g_anw[wb][lane];const int hh=((hd.t*8+blk)<<4)+g;const float wl=sc*(1.f+__uint_as_float(nwl<<16)),wh=sc*(1.f+__uint_as_float(nwl&0xFFFF0000u));constexpr size_t ZR=(FL&512)?0:H;float*o=p.z+(size_t)r0*ZR+hh;
#pragma unroll
for(int nt=0;nt<N/8;++nt){const int n=nt*8+2*t4;const float z00=d[4*nt]*wl,z01=d[4*nt+1]*wl,z10=d[4*nt+2]*wh,z11=d[4*nt+3]*wh;if(n<m){o[(size_t)n*ZR]=z00;o[(size_t)n*ZR+8]=z10;sq[nt][0]+=z00*z00+z10*z10;}if(n+1<m){o[(size_t)(n+1)*ZR]=z01;o[(size_t)(n+1)*ZR+8]=z11;sq[nt][1]+=z01*z01+z11*z11;}}}__syncwarp();if(elect_one())mbar_arrive(g_accb+8);constexpr int V0=N/4,V1=tr_next(V0),V2=tr_next(V1),V3=tr_next(V2);float x[V0];
#pragma unroll
for(int nt=0;nt<N/8;++nt){x[2*nt]=sq[nt][0];x[2*nt+1]=sq[nt][1];}int off=0;bool leader=true;tr_step<V0>(x,lane,4,off,leader);tr_step<V1>(x,lane,8,off,leader);tr_step<V2>(x,lane,16,off,leader);
#pragma unroll
for(int i=0;i<V3;++i){const int v=off+i,n=(v>>1)*8+2*t4+(v&1);if(leader&&n<m)red_add_f32(&ss[r0+n],x[i]);}__syncwarp();if(elect_one()){int*a2=&g_sy[SY_D2C+hd.ci];asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], %1;\n"::"l"(a2),"r"(nb):"memory");}}if(DY_TRACE&&tr&&lane==0)tr[133+h]=gtime();}template<int FL>DEV void epi_helper(const GParams&p,int h,u64*tr){const int lane=threadIdx.x&31;for(int k=0;;++k){mbar_wait(g_accb,k&1);const AccHdr hd=g_ahdr;if(hd.stop)break;if(!(FL&4096)||hd.cls==0)epi_unit<8,FL>(p,hd,h,lane,tr);else epi_unit<16,FL>(p,hd,h,lane,tr);}}template<int NT,int LAY,int FL,int G0,int NG>DEV void stage_body(float(&d)[2][4*NT],uint32_t so,uint32_t o_code,uint32_t o_b,const uint32_t(&sd)[4],uint32_t cb,uint32_t sor,uint32_t rel=0,int lane=0){
#pragma unroll
for(int h0=0;h0<NG;h0+=D_GS){constexpr int GN=NG<D_GS?NG:D_GS;uint4 awa[GN];uint4 bqa[GN][2][NT];
#pragma unroll
for(int g4=0;g4<GN;++g4){const int gk=G0+h0+g4;awa[g4]=lds128(so+o_code+gk*1024);
#pragma unroll
for(int kp=0;kp<2;++kp)
#pragma unroll
for(int nt=0;nt<NT;++nt)bqa[g4][kp][nt]=lds128(so+o_b+gk*128+kp*16+nt*8*RS);}if(D_REL&&h0+D_GS>=NG){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");if(lane==0)mbar_arrive(rel);}
#pragma unroll
for(int g4=0;g4<GN;++g4){const int gk=G0+h0+g4;uint32_t ms;if constexpr(LAY==1){const uint32_t u=sd[gk>>1];ms=(gk&1)?scales_odd(u,sor):scales_even(u,sor);}else{ms=LAY==3?mult6d(sd[0],sd[1],sd[2],gk,cb):mult5d(sd[0],sd[1],sd[2],gk,cb);}if(FL&8)ms=sor^(uint32_t)gk;
#pragma unroll
for(int kp=0;kp<2;++kp){const uint4(&bq)[NT]=bqa[g4][kp];
#pragma unroll
for(int v=0;v<2;++v){const int kk=2*kp+v;uint32_t pa[4];const uint4 aw=awa[g4];const uint32_t w0=kk==0?aw.x:kk==1?aw.y:kk==2?aw.z:aw.w;if(FL&1){pa[0]=w0;pa[1]=w0^1u;pa[2]=w0+3u;pa[3]=w0^5u;}else{dequant_codes(w0,pa);if(!(FL&16))scale_fragment(pa,ms);}
#pragma unroll
for(int nt=0;nt<NT;++nt){const uint32_t b0=v?bq[nt].z:bq[nt].x,b1=v?bq[nt].w:bq[nt].y;if(FL&2)d[v][4*nt]+=__uint_as_float(pa[0]^pa[1]^pa[2]^pa[3]^b0);else mma_bf16(&d[v][4*nt],pa,b0,b1);}}}}}}template<int NT,int LAY,int FL>DEV void run_unit_mma(const GParams&p,const UnitInfo&un,uint32_t ring,uint32_t fullb,int&st,int c,int w,int lane,int k){constexpr int N=8*NT,NA=N/2;static_assert(LAY>=1&&LAY<=3,"layout D only");float d[2][NA];
#pragma unroll
for(int b=0;b<2;++b)
#pragma unroll
for(int i=0;i<NA;++i)d[b][i]=0.f;const int cw=c*4+w;const bool split=NT==1&&un.part>=0;const int blk=split?cw%TW:cw,kpart=split?cw/TW:0;constexpr uint32_t QREC=LAY==2?QREC5:LAY==3?QREC6:QREC8;const uint32_t sor=p.sor;const uint32_t cb=LAY==2?un.cbl:LAY==3?sor+F6D:sor;const uint32_t wrs=(lane&1)*8;const uint32_t qo=ACT+(kpart*(TW/2)+(blk>>1))*QREC;const uint32_t o_code=qo+(blk&1)*512+lane*16;
const uint32_t o_sc=qo+8192+(LAY==1?(blk&1)*512+lane*16:(blk&1)*(LAY==3?384:320)+lane*8);
const uint32_t o_ws=qo+8192+(LAY==3?(blk&1)*384+256+lane*4:(blk&1)*320+256+(lane>>1)*4);const uint32_t o_b=(kpart*(16/TP)+(lane>>2))*RS+(lane&3)*32;const int s0=st%S;uint32_t so=ring+s0*STAGE,fb=fullb+8*s0,ph=(st/S)&1;const uint32_t fend=fullb+8*S;if(D_NBLK!=8&&!split&&cw>=un.nb){for(int j=un.j0;j<un.j1;++j){mbar_wait(fb,ph);if(lane==0)mbar_arrive(fb+8*S);so+=STAGE;fb+=8;if(fb==fend){so=ring;fb=fullb;ph^=1;}}st+=un.j1-un.j0;return;}
#pragma unroll D_UNR
for(int j=un.j0;j<un.j1;++j){u64 tw0=0;if(DZ_TR2&&cw==0&&lane==0)tw0=gtime();mbar_wait(fb,ph);if(D_FS>1&&st==0&&j==un.j0&&g_fs){const int part=(split?0:(cw>>1))/(4/D_FS);if(part>0)mbar_wait(smem_u32(&g_xb[part-1]),0);}if(DZ_TR2&&cw==0&&lane==0){const u64 dt=gtime()-tw0;if(j==un.j0)g_w0=dt;else g_wt+=dt;}if(st==0&&j==un.j0&&cw==0&&lane==0&&DY_TRACE&&p.trace)p.trace[blockIdx.x*256+125]=gtime();uint32_t sd[4]={0u,0u,0u,0u};if constexpr(LAY==1){const uint4 v=lds128(so+o_sc);sd[0]=v.x;sd[1]=v.y;sd[2]=v.z;sd[3]=v.w;}else{const uint2 v=lds64(so+o_sc);const uint32_t ws=lds32(so+o_ws);sd[0]=v.x;sd[1]=v.y;sd[2]=LAY==3?ws:__funnelshift_r(ws,ws,wrs);}stage_body<NT,LAY,FL,0,8>(d,so,o_code,o_b,sd,cb,sor,fb+8*S,lane);if(!D_REL){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");if(lane==0)mbar_arrive(fb+8*S);}so+=STAGE;fb+=8;if(fb==fend){so=ring;fb=fullb;ph^=1;}}st+=un.j1-un.j0;if(DY_TRACE&&cw==0&&lane==0)g_le=gtime();
#pragma unroll
for(int i=0;i<NA;++i)d[0][i]+=d[1][i];if constexpr(D_EPO){if(k>0)mbar_wait(g_accb+8,(k-1)&1);
#pragma unroll
for(int i=0;i<NA;++i)g_acc[cw][i][lane]=d[0][i];g_anw[cw][lane]=un.nwl;if(cw==0&&lane==0){AccHdr hd;hd.phase=un.phase;hd.part=un.part;hd.ci=un.ci;hd.t=un.t;hd.r0=un.r0;hd.m=un.m;hd.cls=NT-1;hd.stop=0;hd.gsl=un.gsl;g_ahdr=hd;}__syncwarp();if(lane==0)mbar_arrive(g_accb);return;}if(split){named_bar(3,NCT);if(kpart>0)
#pragma unroll
for(int i=0;i<NA;++i)g_red[(((kpart-1)*TW+blk)*NA+i)*32+lane]=d[0][i];named_bar(3,NCT);if(kpart==0)
#pragma unroll
for(int k=1;k<TP;++k)
#pragma unroll
for(int i=0;i<NA;++i)d[0][i]+=g_red[(((k-1)*TW+blk)*NA+i)*32+lane];}unit_epilogue<N>(p,un,d[0],c,w,lane,split?un.part*TW+blk:cw,kpart==0);}template<int FL>DEV void consumer(const GParams&p,const Rt&R,uint32_t ring,uint32_t fullb,uint32_t qfull,uint32_t qempty,volatile int*qunit){const int ctid=threadIdx.x-128,cw=ctid>>5,c=cw>>2,w=cw&3,lane=threadIdx.x&31;u64*tr=(DY_TRACE&&p.trace)?p.trace+blockIdx.x*256:nullptr;{
const int nr=R.off[p.n_local];
for(int r=blockIdx.x+cw*gridDim.x;r<nr;r+=(NCT/32)*gridDim.x){
const uint4*src=reinterpret_cast<const uint4*>(p.x+(size_t)R.route_token[r]*H);uint4 v[16];
#pragma unroll
for(int i=0;i<16;++i)v[i]=src[lane+32*i];uint4*dst=reinterpret_cast<uint4*>(p.xs)+(size_t)r*(RS/16);
#pragma unroll
for(int i=0;i<16;++i){const int o=lane+32*i;dst[(size_t)(o>>6)*D_MAXR*(RS/16)+(o&63)]=v[i];}}fence_proxy_global();named_arrive(7,NCT+32);}int st=0;if(DY_TRACE&&ctid==0)g_wt=0;int k=0;for(;;++k){const int q=k%UQ;mbar_wait(qfull+8*q,(k/UQ)&1);const int u=qunit[q];UnitInfo un=g_qinfo[q];const int blk=u<0?0:un.part>=0?un.part*TW+cw%TW:cw;un.cbl=g_qf5[q][blk];un.gsl=g_qgs[q];un.nwl=0u;if(u>=0&&un.phase){const int hl=(blk<<4)+(lane>>2);un.nwl=(uint32_t)g_qnw[q][hl]|((uint32_t)g_qnw[q][hl+8]<<16);}__syncwarp();if(lane==0)mbar_arrive(qempty+8*q);if(u<0)break;const u64 tinfo=(u64)u|((u64)un.m<<16)|((u64)un.phase<<24)|((u64)(un.part+1)<<28);if(tr&&ctid==0&&k<36)tr[9+3*k]=gtime();if(tr&&ctid==0&&k<22)tr[196+k]=clock64();switch((FL&4096)?un.cls:0){
@CASES@
}if(tr&&ctid==0&&k<22)tr[218+k]=clock64();if(tr&&ctid==0&&k<36){const u64 te=gtime();tr[10+3*k]=te;tr[8+3*k]=tinfo|(min(g_wt>>3,65535ull)<<32)|(min((te-g_le)>>3,65535ull)<<48);tr[160+k]=g_w0;g_wt=0;}}if constexpr(D_EPO){if(k>0)mbar_wait(g_accb+8,(k-1)&1);if(cw==0&&lane==0)g_ahdr.stop=1;__syncwarp();if(lane==0)mbar_arrive(g_accb);}else{sig_post(c,w,lane,nullptr,0,0);}short*rch=const_cast<short*>(R.route_token);for(int ci=cw;ci<R.nch;ci+=NCT/32)for(int r=R.ch_r0[ci]+lane;r<R.ch_r0[ci]+R.ch_m[ci];r+=32)rch[r]=(short)ci;named_bar(1,NCT);if(tr&&ctid==0)tr[2]=gtime();const float*ss=reinterpret_cast<const float*>(g_sy+SY_SS);for(;;){int item=0;if(elect_one())item=atomicAdd(&g_sy[SY_ITEM],1);item=__shfl_sync(0xffffffffu,item,0);
if(item>=p.M*8)break;
if(tr&&lane==0)atomicMax(tr+132,gtime());const int t=item>>3;
    const float twl = lane < TOPK ? __ldg(p.tw + t * TOPK + lane) : 0.f;
if(lane<TOPK){const int r=R.slot_route[t*TOPK+lane];if(r>=0){const int*cnt=g_sy+SY_D2C+rch[r];while(ld_acquire(cnt)<256)__nanosleep(64);}}__syncwarp();if(tr&&lane==0)atomicMax(tr+130,gtime());int seen=0;if(D_XQ&&elect_one())asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n":"=r"(seen):"l"(g_sy+SY_ITEM));const float*zt=p.z+(item&7)*512+lane*4;float o[16];
#pragma unroll
for(int i=0;i<16;++i)o[i]=0.f;unsigned mask=0;
#pragma unroll
for(int j=0;j<TOPK;++j)mask|=(R.slot_route[t*TOPK+j]>=0?1u:0u)<<j;constexpr int NRB=D_CPS==1?4:2;while(mask){int rk[NRB];float twk[NRB],sk[NRB];float4 v[NRB][4];
#pragma unroll
for(int k=0;k<NRB;++k){const int j=mask?__ffs(mask)-1:-1;mask&=mask-1;rk[k]=j>=0?R.slot_route[t*TOPK+j]:-1;twk[k]=__shfl_sync(0xffffffffu,twl,j&31);if(rk[k]>=0){
#pragma unroll
for(int i=0;i<4;++i)v[k][i]=ld_cg4(zt+(size_t)rk[k]*H+128*i);sk[k]=ld_cg1(&ss[rk[k]]);}}
#pragma unroll
for(int k=0;k<NRB;++k)if(rk[k]>=0){const float kw=twk[k]*rsqrtf(sk[k]*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int i=0;i<4;++i){o[4*i]+=kw*v[k][i].x;o[4*i+1]+=kw*v[k][i].y;o[4*i+2]+=kw*v[k][i].z;o[4*i+3]+=kw*v[k][i].w;}}}bf16*ot=p.out+(size_t)t*H+(item&7)*512+lane*4;
#pragma unroll
for(int i=0;i<4;++i){bf162 a=__floats2bfloat162_rn(o[4*i],o[4*i+1]),b=__floats2bfloat162_rn(o[4*i+2],o[4*i+3]);uint2 wv;wv.x=*reinterpret_cast<uint32_t*>(&a);wv.y=*reinterpret_cast<uint32_t*>(&b);*reinterpret_cast<uint2*>(ot+128*i)=wv;}if(tr&&lane==0)atomicMax(tr+131,gtime());
if(D_XQ&&__shfl_sync(0xffffffffu,seen,0)>=p.M*8)break;
}if(tr&&ctid==0)tr[3]=gtime();}template<int FL>
#if DZ_MAXNREG
__global__ void __maxnreg__(DZ_MAXNREG)moe_dy(const __grid_constant__ GParams p){
#else
__global__ void __launch_bounds__(NTHREADS,D_CPS)moe_dy(const __grid_constant__ GParams p){
#endif
extern __shared__ __align__(1024)uint8_t smem_raw[];__shared__ Rt R;__shared__ __align__(8)uint64_t bars[2*S+2*UQ+2];__shared__ int qunit[UQ];uint8_t*ringp=smem_raw+((RALIGN-(smem_u32(smem_raw)&(RALIGN-1)))&(RALIGN-1));const uint32_t ring=smem_u32(ringp);const uint32_t fullb=smem_u32(&bars[0]),emptyb=fullb+8*S,qfull=emptyb+8*S,qempty=qfull+8*UQ;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;if(DY_TRACE&&p.trace&&tid==0){p.trace[blockIdx.x*256]=gtime();uint32_t smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));p.trace[blockIdx.x*256+250]=smid;}
  if (warp == 0 && elect_one()) {  // bel G (thread 0)
    g_ep = *reinterpret_cast<volatile int*>(p.sync) & 1;
    g_sy = p.sync + SY_HDR + g_ep * SY_AREA;
    // the tokens' rows of x to L2 now: phase-1 units copy their routes' rows from there
    for (int t = blockIdx.x; t < p.M; t += gridDim.x) prefetch_l2(p.x + (size_t)t * H, H * 2);
    // and the units' small tables (read by the producer's cp.asyncs: behind the weight stream they would wait for it)
if(blockIdx.x<(unsigned)p.n_local)
prefetch_l2(p.f5c+(size_t)(p.local_start+blockIdx.x)*768,768*4);
if(blockIdx.x==gridDim.x-1){prefetch_l2(p.norm_w,H*2);if(SYPF)prefetch_l2(p.sync,(SY_TOTAL*4+15)/16*16);
prefetch_l2(p.gs13+(p.local_start&~3),128+16);
prefetch_l2(p.gs2+(p.local_start&~3),128+16);
}for(int s=0;s<S;++s){mbar_init(fullb+8*s,1);mbar_init(emptyb+8*s,NCT/32);}for(int q=0;q<UQ;++q){mbar_init(qfull+8*q,1);mbar_init(qempty+8*q,NCT/32);}for(int i=0;i<3;++i)mbar_init(smem_u32(&g_xb[i]),1);g_accb=qempty+8*UQ;mbar_init(g_accb,NCT/32);mbar_init(g_accb+8,NCW);asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");g_ring=ring;
    g_fullb = fullb;
  }
  {
    int ev[RQ];
    unsigned before[RQ];
    routing_a<FL>(p, R, reinterpret_cast<int*>(ringp), ev, before);
routing_b(p,R,reinterpret_cast<int*>(ringp),ev,before);}if constexpr(D_FI){__syncthreads();if(tid==0)first_issue<FL>(p,R,ring,fullb,qfull,qunit);}if(DY_TRACE&&p.trace&&tid==0)p.trace[blockIdx.x*256+4]=gtime();if(warp>=4){asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n"::"n"(CREG));if(DY_TRACE&&p.trace&&threadIdx.x==128)p.trace[blockIdx.x*256+126]=gtime();named_bar(6,NTHREADS);consumer<FL>(p,R,ring,fullb,qfull,qempty,qunit);}else{asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n"::"n"(PREG));if(DY_TRACE&&p.trace&&tid==0)p.trace[blockIdx.x*256+116]=gtime();if(warp==0)named_bar(6,NTHREADS);else asm volatile("bar.arrive 6, %0;\n"::"n"(NTHREADS):"memory");if(DY_TRACE&&p.trace&&tid==0)p.trace[blockIdx.x*256+119]=gtime();if(__builtin_expect(warp==0,1)){if(elect_one())producer<FL>(p,R,ring,fullb,emptyb,qfull,qempty,qunit);__syncwarp();}else{if(warp==3){named_bar(7,NCT+32);if(elect_one()){__threadfence();atomicAdd(&g_sy[SY_GATHER],1);}int*other=p.sync+SY_HDR+(g_ep^1)*SY_AREA;for(int i=blockIdx.x*32+lane;i<SY_AREA;i+=gridDim.x*32)other[i]=0;if(blockIdx.x==0&&elect_one()){while(ld_acquire(g_sy+SY_GATHER)<(int)gridDim.x)__nanosleep(256);*reinterpret_cast<volatile int*>(p.sync)=g_ep^1;}}if(warp<=NCW){if constexpr(D_EPO)epi_helper<FL>(p,warp-1,(DY_TRACE&&p.trace)?p.trace+blockIdx.x*256:nullptr);else sig_helper(warp-1,(DY_TRACE&&p.trace)?p.trace+blockIdx.x*256:nullptr);}}}if(DY_TRACE&&p.trace&&tid==0)p.trace[blockIdx.x*256+7]=gtime();}

template <int FL>
void launch(const GParams& p) {
static bool attr=false;if(!attr){C10_CUDA_CHECK(cudaFuncSetAttribute(moe_dy<FL>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM_DYN));cudaFuncAttributes fa;C10_CUDA_CHECK(cudaFuncGetAttributes(&fa,moe_dy<FL>));TORCH_CHECK(128*PREG+NCT*CREG<=NTHREADS*fa.numRegs,"moe_dy: ",fa.numRegs," registers per thread at launch is too few for its setmaxnreg split");int nb=0;C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,moe_dy<FL>,NTHREADS,SMEM_DYN));TORCH_CHECK(nb>=D_CPS,"moe_dy: only ",nb," CTAs per SM fit, ",D_CPS," needed (static smem ",fa.sharedSizeBytes,")");attr=true;}int dev=0,sms=0;C10_CUDA_CHECK(cudaGetDevice(&dev));C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));
  moe_dy<FL><<<sms * D_CPS, NTHREADS, SMEM_DYN, at::cuda::getCurrentCUDAStream()>>>(p);
C10_CUDA_KERNEL_LAUNCH_CHECK();}}void dy_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor W13D,torch::Tensor W2D,torch::Tensor f5c,torch::Tensor lay,torch::Tensor gs13,torch::Tensor gs2,torch::Tensor norm_w,torch::Tensor xs,torch::Tensor inter,torch::Tensor z,torch::Tensor sync,torch::Tensor out,torch::Tensor trace,int64_t local_start,int64_t n_local,int64_t flags){TORCH_CHECK(x.size(0)<=D_MRT&&n_local<=NL&&x.size(1)==H);TORCH_CHECK(sync.numel()>=SY_TOTAL&&inter.numel()>=(int64_t)KST*D_MAXR*RSE&&xs.numel()>=(int64_t)KST*D_MAXR*RSE&&z.size(0)>=D_MAXR);TORCH_CHECK(f5c.numel()>=(local_start+n_local)*768+16,"f5c");TORCH_CHECK(lay.numel()>=local_start+n_local,"lay");TORCH_CHECK((flags&4096)||x.size(0)<=8,"moe_dy: instances without the 4096 bit are for M <= 8");const at::cuda::CUDAGuard guard(x.device());GParams p;p.W13D=reinterpret_cast<const uint8_t*>(W13D.data_ptr());p.W2D=reinterpret_cast<const uint8_t*>(W2D.data_ptr());p.f5c=reinterpret_cast<const uint32_t*>(f5c.data_ptr());p.lay=lay.data_ptr<int>();p.gs13=gs13.data_ptr<float>();p.gs2=gs2.data_ptr<float>();p.x=reinterpret_cast<const bf16*>(x.data_ptr());p.ids=ids.data_ptr<int>();p.tw=tw.data_ptr<float>();p.norm_w=reinterpret_cast<const bf16*>(norm_w.data_ptr());p.inter=reinterpret_cast<bf16*>(inter.data_ptr());p.xs=reinterpret_cast<bf16*>(xs.data_ptr());p.z=z.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.sync=sync.data_ptr<int>();p.trace=trace.numel()?reinterpret_cast<u64*>(trace.data_ptr()):nullptr;p.M=x.size(0);p.local_start=local_start;p.n_local=n_local;p.sor=0x70007000u;p.zero=0;switch(flags){
#if DY_EXPERIMENTS
case 1:launch<1>(p);break;case 2:launch<2>(p);break;case 3:launch<3>(p);break;case 4:launch<4>(p);break;case 7:launch<7>(p);break;case 8:launch<8>(p);break;case 16:launch<16>(p);break;case 24:launch<24>(p);break;case 32:launch<32>(p);break;case 64:launch<64>(p);break;case 512:launch<512>(p);break;case 1024:launch<1024>(p);break;case 68:launch<68>(p);break;
#endif
case 128:launch<128>(p);break;case 2048:launch<2048>(p);break;
case 4096:launch<4096>(p);break;
case 4224:launch<4224>(p);break;case 6144:launch<6144>(p);break;
default:launch<0>(p);break;
}}
""";D_CPP_SRC=r"""
#include <torch/extension.h>
void dy_forward(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor W13D,torch::Tensor W2D,torch::Tensor f5c,torch::Tensor lay,torch::Tensor gs13,torch::Tensor gs2,torch::Tensor norm_w,torch::Tensor xs,torch::Tensor inter,torch::Tensor z,torch::Tensor sync,torch::Tensor out,torch::Tensor trace,int64_t local_start,int64_t n_local,int64_t flags);
""";_D_EXT=None;D_FLAGS=0
def _d_source():
 src=(D_CUDA_SRC.replace("@D_STAGES@",str(D_STAGES)).replace("@TAILL@",str(D_TAIL[0])).replace("@TAILP@",str(D_TAIL[1])).replace("@D_MAXM@",str(D_MAXM)).replace("@D_ORD@",str(D_ORD)).replace("@D_EPO@",str(D_EPO)).replace("@D_AFIRST@",str(D_AFIRST)).replace("@D_PC@",str(D_PC)).replace("@D_REL@",str(D_REL)).replace("@D_CPS@",str(D_CPS)).replace("@D_GS@",str(D_GS)).replace("@D_UNR@",str(D_UNR)).replace("@D_FS@",str(D_FS)).replace("@D_FI@",str(D_FI)).replace("@D_NBLK@",str(D_NBLK)).replace("@SYPF@",'1').replace("@D_XQ@",str(D_XQ)).replace("@D_NBC@",str(D_NBC)));args="(p, un, ring, fullb, st, c, w, lane, k)"
 def case(n):return(f"if constexpr ((FL & 256) != 0) {{ if (un.lay == 2) run_unit_mma<{n // 8}, 2, FL>{args}; "f"else run_unit_mma<{n // 8}, 1, FL>{args}; }} else run_unit_mma<{n // 8}, FMT_OF(FL), FL>{args};")
 cases="\n".join(f"      {'default' if i == len(D_CLASSES) - 1 else f'case {i}'}: "+case(n)+" break;"for i,n in enumerate(D_CLASSES));src=src.replace("@CASES@",cases).replace("@NCLS@",str(len(D_CLASSES))).replace("@NTERN@","".join(f"c == {i} ? {n} : "for i,n in enumerate(D_CLASSES[:-1]))+f"{D_CLASSES[-1]}");src=src.replace("@PREG@",str(D_REGS[0])).replace("@CREG@",str(D_REGS[1])).replace("@D_EARLY@",str(D_EARLY));exp=D_FLAGS!=0;return(f"#define DZ_MAXNREG {D_MAXNREG}\n#define DZ_DECNI {'0'}\n"+("#define DZ_TR2 1\n"if False else"#define DZ_TR2 0\n")+("#define DY_EXPERIMENTS 1\n"if exp else"#define DY_EXPERIMENTS 0\n")+("#define DY_TRACE 1\n"if False else"#define DY_TRACE 0\n")+src)
def _d_ext():
 global _D_EXT,_D_MODE
 if _D_EXT is None or _D_MODE!=_mpdl_mode():_D_MODE=_mpdl_mode();_D_EXT=_MPDL_CACHE.get(("d",)+_D_MODE)
 if _D_EXT is None:
  major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch;src=_mpdl_patch(_d_source(),"d")
  try:tag=hashlib.sha1((D_CPP_SRC+src).encode()).hexdigest()[:10];_D_EXT=load_inline(name=f"mde59fdca6_moe_DZ13_{major}{minor}_{tag}",cpp_sources=D_CPP_SRC,cuda_sources=src,functions=["dy_forward"],extra_cuda_cflags=["-O3","-lineinfo"])
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
  _MPDL_CACHE[("d",)+_D_MODE]=_D_EXT
 return _D_EXT
_D_CODE_BITS=(((15,8,7,6),(31,24,23,22)),((11,4,3,2),(27,20,19,18)),((5,30,29,28),(21,14,13,12)),((9,10,1,0),(25,26,17,16)))
def _d_xor_encode(w):
 pass;b=lambda i:(w>>i)&1;w25=b(25);w17=b(17)^w25;w9=b(9)^w17;w1=b(1)^w9;bits={25:w25,17:w17,9:w9,1:w1,10:b(10)^b(2),0:b(0)^b(8),26:b(26)^b(18),16:b(16)^b(24)};out=w&~sum(1<<i for i in bits)
 for i,v in bits.items():out=out|(v<<i)
 return out
def _d_code_table(device):
 table=torch.zeros(4,2,16,dtype=torch.int64)
 for pair,halves in enumerate(_D_CODE_BITS):
  for half,bits in enumerate(halves):
   for code in range(16):fields=((code>>3)&1,(code>>2)&1,(code>>1)&1,code&1);table[pair,half,code]=sum(f<<b for f,b in zip(fields,bits))
 return table.to(device)
def _d_encode_scales(sf):
 pass;v=sf.float()
 if torch.isnan(v).any():raise ValueError("NaN block scale")
 bits=v.abs().to(torch.bfloat16).view(torch.int16).to(torch.int32);exp,mant=(bits>>7)&0xFF,(bits>>4)&7;zero=v==0
 if not(((exp>=118)&(exp<=135)&((bits&0xF)==0))|zero).all():raise ValueError("block scale outside E4M3")
 code=(((exp-118).clamp(min=0)<<3)|mant).to(torch.uint8);return code,v<0,zero
def _d_codes(packed,sf,row_perm=None,kperm=None):
 pass;rows,k=packed.shape[0],packed.shape[1]*2;codes=torch.stack((packed&0xF,packed>>4),dim=-1).view(rows,k//16,16);enc,neg,zero=_d_encode_scales(sf);codes=codes^(neg.to(torch.uint8)<<3).unsqueeze(-1);codes=torch.where(zero.unsqueeze(-1),torch.zeros_like(codes),codes);codes=codes.view(rows,k)
 if row_perm is not None:codes,enc,zero=codes[row_perm],enc[row_perm],zero[row_perm]
 if kperm is not None:codes=codes[:,kperm]
 return codes,enc,zero
def _d_code_bytes(codes):pass;rows,k=codes.shape;c=codes.view(rows//16,2,8,k//16,2,4,2).permute(0,1,2,3,5,4,6).long();pair=(torch.arange(2,device=c.device).view(1,2,1,1,1,1,1)+2*torch.arange(2,device=c.device).view(1,1,1,1,1,2,1));half=torch.arange(2,device=c.device).view(1,1,1,1,1,1,2);table=_d_code_table(c.device);words=_d_xor_encode(table[pair,half,c].sum(dim=(1,5,6)));words=words.view(rows//16,8,k//64,4,4).permute(0,2,1,4,3);words=torch.where(words>=2**31,words-2**32,words).to(torch.int32).contiguous();return words.view(torch.uint8).view(rows//16,k//64,512)
_D_WSTAGE=D_NBLK*8*512+D_NBLK*32*16;_D_WSTAGE5=D_NBLK*8*512+D_NBLK*320;_D_WSTAGE6=D_NBLK*8*512+D_NBLK*384;F6_ON=True
def _d_kperm(k,device):pass;j=torch.arange(64,device=device);kk,h,t4,e=j//16,(j//8)%2,(j//2)%4,j%2;p=16*t4+4*kk+2*h+e;return(torch.arange(k//64,device=device).view(-1,1)*64+p.view(1,64)).flatten()
def _d_block_bases(sf,row_perm=None):
 pass;enc,_,zero=_d_encode_scales(sf)
 if row_perm is not None:enc,zero=enc[row_perm],zero[row_perm]
 rows=enc.shape[0];e=enc.long().view(rows//16,2,-1);z=zero.view(rows//16,2,-1);lo=torch.where(z,torch.full_like(e,255),e).amin(dim=-1);hi=torch.where(z,torch.full_like(e,-1),e).amax(dim=-1);L,H=lo.amin(dim=-1,keepdim=True),hi.amax(dim=-1,keepdim=True);lo=torch.where(hi<0,torch.zeros_like(lo),lo);lo=torch.where((H>=0)&(H-L<=31),L.expand_as(lo),lo);return lo,bool(((hi-lo)<=31).all())
def _d_rotl(v,r):return((v<<r)|(v>>(32-r)))&0xFFFFFFFF if r else v
def _d_pack5d(lo,hi):pass;pat=(lo<<4)|(hi<<20);o0=_d_rotl(pat[...,0],1)|_d_rotl(pat[...,1],6)|_d_rotl(pat[...,2],11)|((lo[...,7]&1)<<4)|((hi[...,7]&1)<<20);o1=(_d_rotl(pat[...,3],5)|_d_rotl(pat[...,4],10)|_d_rotl(pat[...,5],31)|(((lo[...,7]>>4)&1)<<8)|(((hi[...,7]>>4)&1)<<24));wl=_d_rotl(pat[...,6],28)|(((lo[...,7]>>1)&7)<<5)|(((hi[...,7]>>1)&7)<<21);return o0,o1,wl[...,0::2]|_d_rotl(wl[...,1::2],8)
def _d_i32(w):return torch.where(w>=2**31,w-2**32,w).to(torch.int32)
def _pack6d(lo,hi):
 pass
 def rotl(v,r):return((v<<r)|(v>>(32-r)))&0xFFFFFFFF if r else v
 pat=(lo<<4)|(hi<<20);p6,p7=rotl(pat[...,6],28),rotl(pat[...,7],2);o0=pat[...,0]|rotl(pat[...,1],6)|(p6&0x000F000F);o1=rotl(pat[...,2],4)|rotl(pat[...,3],10)|(p6&0x00300030)|(p7&0x00C000C0);o2=rotl(pat[...,4],8)|rotl(pat[...,5],30)|(p7&0x0F000F00);return o0,o1,o2
def _f6_fits(sf,enc_fn):pass;enc,_,zero=enc_fn(sf);c=enc.long()[~zero];return c.numel()==0 or(int(c.min())>=96 and int(c.max())<=159)
def _f6_idx(enc,zero):idx=torch.where(zero,torch.zeros_like(enc,dtype=torch.long),enc.long()-96);assert int(idx.min())>=0 and int(idx.max())<=63,"block scales outside the F6 range";return idx
def _d_repack_d128(packed,sf,row_perm=None,base=None,f6=False):
 pass;rows,k=packed.shape[0],packed.shape[1]*2;tiles=rows//128;codes,enc,zero=_d_codes(packed,sf,row_perm,_d_kperm(k,packed.device));cb=_d_code_bytes(codes).view(tiles,4,2,8,8,512).permute(0,3,1,4,2,5).reshape(tiles,8,4,8192)
 if base is None and not f6:e=enc.long().view(tiles,8,2,8,8,4,2,4);ge,go=e[:,:,0,:,:,:,0,:],e[:,:,0,:,:,:,1,:];he,ho=e[:,:,1,:,:,:,0,:],e[:,:,1,:,:,:,1,:];sw=(ge<<4)|(he<<20)|(ho<<12)|(go>>4)|((go&0xF)<<28);sw=sw.view(tiles,4,2,8,8,4,4).permute(0,4,1,2,3,6,5).reshape(tiles,8,4,2*32*4);sc=_d_i32(sw).contiguous().view(torch.uint8).view(tiles,8,4,1024);return _d_regroup(torch.cat((cb,sc),dim=-1))
 if f6:i=_f6_idx(enc,zero).view(tiles,8,2,8,8,8,4);lo=i[:,:,0].permute(0,3,1,2,5,4).reshape(tiles,8,8,32,8);hi=i[:,:,1].permute(0,3,1,2,5,4).reshape(tiles,8,8,32,8);o0,o1,o2=_pack6d(lo,hi);sw=torch.cat((torch.stack((o0,o1),dim=-1).reshape(tiles,8,8,64),o2),dim=-1).reshape(tiles,8,4,192);sc=_d_i32(sw).contiguous().view(torch.uint8).view(tiles,8,4,768);return _d_regroup(torch.cat((cb,sc),dim=-1))
 base=base.long().view(rows//16,2,1).expand(rows//16,2,8).reshape(rows,1);idx=torch.where(zero,torch.zeros_like(enc,dtype=torch.long),enc.long()-base);assert int(idx.min())>=0 and int(idx.max())<=31,"block scales outside the F5 window";i=idx.view(tiles,8,2,8,8,8,4);lo=i[:,:,0].permute(0,3,1,2,5,4).reshape(tiles,8,8,32,8);hi=i[:,:,1].permute(0,3,1,2,5,4).reshape(tiles,8,8,32,8);o0,o1,wsh=_d_pack5d(lo,hi);sw=torch.cat((torch.stack((o0,o1),dim=-1).reshape(tiles,8,8,64),wsh),dim=-1).reshape(tiles,8,4,160);sc=_d_i32(sw).contiguous().view(torch.uint8).view(tiles,8,4,640);return _d_regroup(torch.cat((cb,sc),dim=-1))
def _d_regroup(out4):
 pass;tiles,_,_,rec=out4.shape;qpt=D_NBLK//2;assert rec*qpt in(_D_WSTAGE,_D_WSTAGE5,_D_WSTAGE6);q=out4.permute(0,2,1,3).reshape(tiles*4,8,rec);tn=(q.shape[0]+qpt-1)//qpt
 if tn*qpt>q.shape[0]:q=torch.cat((q,torch.zeros((tn*qpt-q.shape[0],8,rec),dtype=q.dtype,device=q.device)),dim=0)
 t=q.view(tn,qpt,8,rec).permute(0,2,1,3).reshape(tn,8*qpt*rec)
 if rec*qpt==_D_WSTAGE:return t.contiguous()
 full=torch.zeros((tn,8*_D_WSTAGE),dtype=torch.uint8,device=out4.device);full[:,:8*qpt*rec]=t;return full
def _d_gate_up_order(d_expert,device):pass;block=torch.arange(d_expert//8,device=device).view(-1,1)*8+torch.arange(8,device=device);return torch.cat((block,block+d_expert),dim=1).flatten()
D_MAXR=D_MAXM*8
def _d_sy_total():pass;maxch=32+D_MAXR//max(D_CLASSES);mw=64*2//64;sy_ss=16+maxch*2*mw;sy_words=sy_ss+D_MAXR+maxch;return 64+2*((sy_words+63)//64*64)
def _d_prepare(weights:Weights):
 w13,w2=weights["w13"],weights["w2"];n_exp,two_i,h_half=w13.shape;d_expert,d_hidden=two_i//2,h_half*2;assert d_expert==4096 and d_hidden==4096;dev=w13.device;order=_d_gate_up_order(d_expert,dev);t1,t2=(two_i//16+D_NBLK-1)//D_NBLK,(d_hidden//16+D_NBLK-1)//D_NBLK;WD13=torch.empty((n_exp,t1,8*_D_WSTAGE),dtype=torch.uint8,device=dev);WD2=torch.empty((n_exp,t2,8*_D_WSTAGE),dtype=torch.uint8,device=dev);f5c=torch.zeros((n_exp,(two_i+d_hidden)//16),dtype=torch.int64);fit=[];mats=[]
 for e in range(n_exp):
  m13,m2=_f5_mats(w13[e],weights["w13_sf"][e],w2[e],weights["w2_sf"][e],order,_f5_perm(weights["w13_sf"][e],_d_encode_scales)if D_F5_ON else None);mats.append((m13,m2));(b13,ok13),(b2,ok2)=_d_block_bases(m13[1],m13[2]),_d_block_bases(m2[1]);ok=D_F5_ON and ok13 and ok2 and e not in D_F5_FORCE_F8;fit.append(ok);WD13[e]=_d_repack_d128(*m13,b13 if ok else None);WD2[e]=_d_repack_d128(*m2,b2 if ok else None)
  if ok:b=torch.cat((b13.cpu(),b2.cpu()),dim=0);f5c[e]=(0x7000+(b[...,0]<<4))+((0x7000+(b[...,1]<<4))<<16)
 WD13_8=WD2_8=None;six=False
 if not all(fit):
  mis_e=[e for e in range(n_exp)if not fit[e]];near=[e for e in range(n_exp)if any(abs(e-m)<=31 for m in mis_e)];six=F6_ON and all(_f6_fits(mats[e][0][1],_d_encode_scales)and _f6_fits(mats[e][1][1],_d_encode_scales)for e in near)
  if six or any(fit):
   WD13_8,WD2_8=WD13.clone(),WD2.clone()
   for e in near:
    if six or fit[e]:WD13_8[e]=_d_repack_d128(*mats[e][0],None,f6=six);WD2_8[e]=_d_repack_d128(*mats[e][1],None,f6=six)
 _d_ext();state={"wd13_8":WD13_8,"wd2_8":WD2_8,"six":six,"gs13_6":weights["w13_gs"].float().contiguous()*16,"gs2_6":weights["w2_gs"].float().contiguous()*16,"gs13":weights["w13_gs"].float().contiguous(),"gs2":weights["w2_gs"].float().contiguous(),"wd13":WD13,"wd2":WD2,"lay":torch.tensor([2 if f else 1 for f in fit],dtype=torch.int32,device=dev),"f5c":torch.cat((_d_i32(f5c).contiguous().view(-1),torch.zeros(16,dtype=torch.int32))).to(dev),"fit":[0]+list(__import__("itertools").accumulate(int(not f)for f in fit)),"norm_w":weights["post_norm_w"].contiguous(),"inter":torch.zeros((8,D_MAXR,520),dtype=torch.bfloat16,device=dev),"xs":torch.zeros((8,D_MAXR,520),dtype=torch.bfloat16,device=dev),"z":torch.zeros((D_MAXR,4096),dtype=torch.float32,device=dev),"sync":torch.zeros(_d_sy_total(),dtype=torch.int32,device=dev),"trace":torch.empty(0,dtype=torch.int64,device=dev),};torch.cuda.synchronize();return state
def _d_launch(state,x,ids,tw,out,local_start,n_local):
 mis=state["fit"][local_start+n_local]-state["fit"][local_start];w13d,w2d=state["wd13"],state["wd2"];fl=0 if mis==0 else 128;six=mis>0 and state["six"]
 if six:fl=2048;w13d,w2d=state["wd13_8"],state["wd2_8"]
 elif mis and mis<n_local:assert state["wd13_8"]is not None,"a misfit and a fitting local expert: F8C copies needed";w13d,w2d=state["wd13_8"],state["wd2_8"]
 gs13,gs2=(state["gs13_6"],state["gs2_6"])if six else(state["gs13"],state["gs2"]);_d_ext().dy_forward(x,ids,tw,w13d,w2d,state["f5c"],state["lay"],gs13,gs2,state["norm_w"],state["xs"],state["inter"],state["z"],state["sync"],out,state["trace"],local_start,n_local,D_FLAGS|fl|(4096 if x.shape[0]>=D_TAILRULE_MINM else 0))
def _d_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"];x=data["hidden_states"].contiguous();ids=data["topk_ids"].to(torch.int32).contiguous();tw=data["topk_weights"].float().contiguous();m,ls,nl=x.shape[0],cfg["local_start"],cfg["local_count"];out=torch.empty_like(x)
 if m<=36 and nl<=32:_d_launch(state,x,ids,tw,out,ls,nl);return out
 assert not _mpdl_mode()[0],"moe_dy chunk loop: parity is read before the wait";acc=torch.zeros(x.shape,dtype=torch.float32,device=x.device)if nl>32 else None
 for b0 in range(0,m,36):
  b1=min(m,b0+36)
  for g0 in range(0,nl,32):
   o=torch.empty_like(x[b0:b1]);_d_launch(state,x[b0:b1],ids[b0:b1],tw[b0:b1],o,ls+g0,min(32,nl-g0))
   if acc is None:out[b0:b1]=o
   else:acc[b0:b1]+=o.float()
 if acc is not None:out.copy_(acc)
 return out
_d_base_prepare,_d_base_kernel_fn,_d_base_ext=prepare,kernel_fn,_ext
def _ext():
 import threading;err=[];major,minor=torch.cuda.get_device_capability();saved_arch=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=f"{major}.{minor}"+("a"if major==9 else"")
 def build():
  try:_d_ext()
  except BaseException as e:err.append(e)
 t=threading.Thread(target=build);t.start()
 try:return _d_base_ext()
 finally:
  t.join()
  if saved_arch is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
  else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved_arch
  if err:raise err[0]
def prepare(weights:Weights):_ext();state=_d_base_prepare(weights);state["mod_d"]=_d_prepare(weights);return state
def kernel_fn(data:Inputs,state)->torch.Tensor:
 m=data["hidden_states"].shape[0]
 if 5<=m<=36 and data["config"]["local_count"]<=32 and"mod_d"in state:return _d_kernel_fn(data,state["mod_d"])
 return _d_base_kernel_fn(data,state)
import hashlib as _bpc_hashlib;import os as _bpc_os;import torch as _bpc_torch;from torch.utils.cpp_extension import load_inline as _bpc_load_inline;_BPC_CPP=r"""
#include <torch/extension.h>
torch::Tensor bpc_run(torch::Tensor x,torch::Tensor wp,torch::Tensor scale,torch::Tensor esc,int64_t n,int64_t k,int64_t R16,int64_t C,int64_t KB,int64_t PF,int64_t E,int64_t early,int64_t smem_cap,int64_t trig,int64_t max_st,int64_t epf);torch::Tensor bpc_trace();torch::Tensor bpc_trace2();
""";_BPC_CUDA=r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cudaTypedefs.h>
typedef __nv_bfloat16 bf16;
#define DEV __device__ __forceinline__
DEV uint32_t bpc_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV void bpc_mbar_init(uint32_t bar,int cnt){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(cnt));}DEV void bpc_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}DEV void bpc_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");}DEV bool bpc_try(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV void bpc_wait(uint32_t bar,uint32_t par){while(!bpc_try(bar,par)){}}DEV uint4 bpc_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}DEV uint32_t bpc_lds16(uint32_t a){unsigned short v;asm volatile("ld.shared.u16 %0, [%1];":"=h"(v):"r"(a));return v;}DEV void bpc_mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}DEV uint32_t bpc_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(sel));return r;}DEV uint32_t bpc_fixb(uint32_t v,uint32_t c38){uint32_t r;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(r):"r"(v),"n"(0x87878787),"r"(c38));return r;}struct BpcParams{const uint8_t*wp;const float*scale;const uint2*esc;void*out;long long cta_bytes;int m,n,R16,nst,stages,npre,early,ws,xs,ss,qrt,E,zero;int trig;int epf;};
DEV uint32_t bpc_cluster_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));return r;}
DEV bool bpc_try_cl(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}
template<int MT>
DEV void bpc_store_frag(const float(*v)[4],bf16*out,size_t row0,int m,int n,int lane){const int g8=lane>>2,q=lane&3;const size_t row=row0+g8;
#pragma unroll
for(int tt=0;tt<MT;++tt){const int tok=tt*8+2*q;if(tok<m){out[(size_t)tok*n+row]=__float2bfloat16_rn(v[tt][0]);out[(size_t)tok*n+row+8]=__float2bfloat16_rn(v[tt][2]);}if(tok+1<m){out[(size_t)(tok+1)*n+row]=__float2bfloat16_rn(v[tt][1]);out[(size_t)(tok+1)*n+row+8]=__float2bfloat16_rn(v[tt][3]);}}}
#define BPC_T(slot)
#define BPC_T2(slot){}
#define BPC_OBS 0
template<int MT,int KB,int C,int PF>
__global__ void __launch_bounds__(256,1)bpc_kernel(const __grid_constant__ CUtensorMap xmap,const BpcParams p){constexpr int XSL=MT*1024;constexpr int BLK=1536;constexpr int NA=8/MT;constexpr int CSH=C==4?2:C==2?1:0;extern __shared__ __align__(1024)uint8_t bpc_dsm[];__shared__ __align__(8)uint64_t bars[40];const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;if(p.epf>0&&tid==32*p.R16){const uint8_t*s0=p.wp+(size_t)blockIdx.x*p.cta_bytes;const int rot0=(blockIdx.x>>CSH)&(p.nst-1);
#pragma unroll 1
for(int t=0;4*t<p.epf;++t){const int qn=p.epf-4*t<4?p.epf-4*t:4;asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(s0+(size_t)((t+rot0)&(p.nst-1))*p.ws),"r"((p.ws>>2)*qn):"memory");}}const uint32_t base=(bpc_smem(bpc_dsm)+1023u)&~1023u;const uint32_t full0=bpc_smem(bars),empty0=full0+128,qb0=full0+288;const int R16=p.R16,nst=p.nst,stages=p.stages,ss=p.ss,xs=p.xs,ws=p.ws;const int rank=C>1?(int)bpc_cluster_rank():0;const int rot=(blockIdx.x>>CSH)&(nst-1);const int kc0=rank*nst*KB;const uint8_t*src=p.wp+(size_t)blockIdx.x*p.cta_bytes;const int r=warp;const int g8=lane>>2,q=lane&3;const int ROWS=16*R16,blk=blockIdx.x>>CSH;float sc0=0.f,sc1=0.f;uint2 ex=make_uint2(0u,0u);if(warp<R16){const size_t row0=(size_t)blk*ROWS+r*16+g8;sc0=__ldg(p.scale+row0);sc1=__ldg(p.scale+row0+8);if(lane<p.E)ex=__ldg(p.esc+((size_t)blockIdx.x*R16+r)*p.E+lane);}else{if(lane==0){asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");
#pragma unroll 1
for(int s=0;s<stages;++s){bpc_mbar_init(full0+8*s,1);bpc_mbar_init(empty0+8*s,32*R16);}const int qown=(R16-rank+C-1)/C;if(C>1){
#pragma unroll 1
for(int j=0;j<qown;++j)bpc_mbar_init(qb0+8*j,1);}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");if(C>1){
#pragma unroll 1
for(int j=0;j<qown;++j)bpc_expect_tx(qb0+8*j,(C-1)*MT*512);}}__syncwarp();asm volatile("bar.arrive 1, %0;"::"r"(32*(R16+1+BPC_OBS)):"memory");if(C>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");if(lane==0){uint64_t pol;if(p.m>=8)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pol));else asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));
#pragma unroll 1
for(int t=0;t<p.early;++t){bpc_expect_tx(full0+8*t,ss);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(base+t*ss+xs),"l"(src+(size_t)((t+rot)&(nst-1))*ws),"r"(ws),"r"(full0+8*t),"l"(pol):"memory");}
#ifndef BPC_NEG_NOWAIT
asm volatile("griddepcontrol.wait;":::"memory");
#endif
#pragma unroll 1
for(int t=0,s=0,ph=0;t<nst;++t){const uint32_t fb=full0+8*s;if(t>=p.npre)bpc_wait(empty0+8*s,(ph&1)^1);const int u=(t+rot)&(nst-1);if(t>=p.early)bpc_expect_tx(fb,ss);asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"::"r"(base+s*ss),"l"(&xmap),"r"(0),"r"(0),"r"(kc0+u*KB),"r"(fb):"memory");if(t>=p.early)asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(base+s*ss+xs),"l"(src+(size_t)u*ws),"r"(ws),"r"(fb),"l"(pol):"memory");if(++s==stages){s=0;++ph;}}asm volatile("griddepcontrol.launch_dependents;":::"memory");}return;}asm volatile("bar.sync 1, %0;"::"r"(32*(R16+1+BPC_OBS)):"memory");if(C>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");float acc[NA][MT][4],exs[MT][4],exw[MT][4];
#pragma unroll
for(int t=0;t<MT;++t)
#pragma unroll
for(int i=0;i<4;++i){exs[t][i]=exw[t][i]=0.f;
#pragma unroll
for(int h=0;h<NA;++h)acc[h][t][i]=0.f;}const uint32_t xl0=g8*128+(((q*2)^g8)<<4),xl1=g8*128+(((q*2+1)^g8)<<4);const uint32_t c38=0x38383838u;const uint32_t eu=(ex.x>>31)?((ex.x>>9)&127u):0xFFFFu;const bool wesc=__any_sync(0xffffffffu,eu!=0xFFFFu);{int s=0,ph=0;
#pragma unroll 1
for(int t=0;t<nst;++t){bpc_wait(full0+8*s,ph&1);const uint32_t xb=base+s*ss,wb=xb+xs+r*BLK+lane*16;uint32_t dep=0;auto ldw=[&](uint4(&w)[3],int b){const uint32_t wa=wb+b*(R16*BLK);w[0]=bpc_lds128(wa);w[1]=bpc_lds128(wa+512);w[2]=bpc_lds128(wa+1024);dep^=w[0].x^w[1].x^w[2].x;};auto ldx=[&](uint4(&x)[2][MT],int b){
#pragma unroll
for(int s2=0;s2<2;++s2)
#pragma unroll
for(int tt=0;tt<MT;++tt){x[s2][tt]=bpc_lds128(xb+b*XSL+tt*1024+(s2?xl1:xl0));dep^=x[s2][tt].x;}};const uint32_t c38m=c38;auto blk=[&](const uint4(&w)[3],const uint4(&x)[2][MT],int b2){
#pragma unroll
for(int s2=0;s2<2;++s2){const uint4 L=s2?w[1]:w[0],Hv=w[2];
#pragma unroll
for(int j=0;j<2;++j){const uint32_t H=s2?(j?Hv.w:Hv.z):(j?Hv.y:Hv.x);const uint32_t Lp0=j?L.z:L.x,Lp1=j?L.w:L.y;
#ifdef BPC_NODECODE
const uint32_t a0=Lp0,a1=Lp1,a2=H,a3=Lp0^H;
#else
const uint32_t Hf=bpc_fixb(H,c38m),H4f=bpc_fixb(__funnelshift_r(H,H,4),c38m);const uint32_t a0=bpc_prmt(Lp0,Hf,0x7150);const uint32_t a1=bpc_prmt(Lp0,H4f,0x7352);const uint32_t a2=bpc_prmt(Lp1,Hf,0x6140);const uint32_t a3=bpc_prmt(Lp1,H4f,0x6342);
#endif
#pragma unroll
for(int tt=0;tt<MT;++tt)bpc_mma(acc[((b2*2+s2)*2+j)%NA][tt],a0,a1,a2,a3,j?x[s2][tt].z:x[s2][tt].x,j?x[s2][tt].w:x[s2][tt].y);}}};auto escs=[&](){if(wesc){const uint32_t u=(uint32_t)((t+rot)&(nst-1));uint32_t em=__ballot_sync(0xffffffffu,eu==u);while(em){const int i=__ffs(em)-1;em&=em-1;const uint32_t rx=__shfl_sync(0xffffffffu,ex.x,i),ry=__shfl_sync(0xffffffffu,ex.y,i);const int c=rx&63,b=(rx>>6)&7,row=(rx>>16)&15;if((row&7)==g8){const float wv=__uint_as_float(ry);const uint32_t xa=xb+b*XSL+(2*q)*128+((((c>>3)^(2*q)))<<4)+(c&7)*2;const uint32_t xa1=xb+b*XSL+(2*q+1)*128+((((c>>3)^(2*q+1)))<<4)+(c&7)*2;const int hh=(row>>3)*2;
#pragma unroll
for(int tt=0;tt<MT;++tt){const uint32_t v0=bpc_lds16(xa+tt*1024),v1=bpc_lds16(xa1+tt*1024);dep^=v0^v1;const float f0=__uint_as_float(v0<<16),f1=__uint_as_float(v1<<16);
#pragma unroll
for(int h2=0;h2<4;h2+=2)if(h2==hh){exs[tt][h2]+=f0;exw[tt][h2]=fmaf(f0,wv,exw[tt][h2]);exs[tt][h2+1]+=f1;exw[tt][h2+1]=fmaf(f1,wv,exw[tt][h2+1]);}}}}}};
#define BPC_ARR_STAMP
{if(PF){constexpr bool PX=MT<=2;uint4 wc[3],xc[2][MT];ldw(wc,0);if(PX)ldx(xc,0);
#pragma unroll
for(int b=0;b<KB;++b){uint4 wn[3],xn[2][MT];if(b+1<KB){ldw(wn,b+1);if(PX)ldx(xn,b+1);}if(!PX)ldx(xc,b);blk(wc,xc,b);if(b+1<KB){
#pragma unroll
for(int i=0;i<3;++i)wc[i]=wn[i];if(PX){
#pragma unroll
for(int s2=0;s2<2;++s2)
#pragma unroll
for(int tt=0;tt<MT;++tt)xc[s2][tt]=xn[s2][tt];}}}}else{
#pragma unroll (MT == 1 ? BPC_UNR1 : BPC_UNR2)
for(int b=0;b<KB;++b){uint4 w[3],x[2][MT];ldw(w,b);ldx(x,b);blk(w,x,b);}}escs();bpc_arrive(empty0+8*s+(dep&p.zero));BPC_ARR_STAMP}
#undef BPC_ARR_STAMP
if(t==p.trig)asm volatile("griddepcontrol.launch_dependents;":::"memory");if(++s==stages){s=0;++ph;}}}asm volatile("griddepcontrol.launch_dependents;":::"memory");
#pragma unroll
for(int tt=0;tt<MT;++tt)
#pragma unroll
for(int i=0;i<4;++i){
#pragma unroll
for(int h=1;h<NA;++h)acc[0][tt][i]+=acc[h][tt][i];if(wesc)acc[0][tt][i]=fmaf(-0.000030517578125f,exs[tt][i],acc[0][tt][i])+exw[tt][i];}bf16*out=(bf16*)p.out;if(C>1){const uint32_t qbase=base+stages*ss;const int own=r%C,slot=r/C;asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");if(own!=rank){uint32_t rb;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rb):"r"(qb0+8*slot),"r"(own));
#pragma unroll
for(int tt=0;tt<MT;++tt){uint32_t ra;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(ra):"r"(qbase+((((rank*p.qrt+slot)*MT+tt)*32+lane)<<4)),"r"(own));asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(acc[0][tt][0]),"f"(acc[0][tt][1]),"f"(acc[0][tt][2]),"f"(acc[0][tt][3]),"r"(rb):"memory");}return;}while(!bpc_try_cl(qb0+8*slot,0)){}
#pragma unroll
for(int c=0;c<C;++c){if(c==rank)continue;
#pragma unroll
for(int tt=0;tt<MT;++tt){const float4 v=*reinterpret_cast<const float4*>(bpc_dsm+(qbase-bpc_smem(bpc_dsm))+((((c*p.qrt+slot)*MT+tt)*32+lane)<<4));acc[0][tt][0]+=v.x;acc[0][tt][1]+=v.y;acc[0][tt][2]+=v.z;acc[0][tt][3]+=v.w;}}}
#pragma unroll
for(int tt=0;tt<MT;++tt){acc[0][tt][0]*=sc0;acc[0][tt][1]*=sc0;acc[0][tt][2]*=sc1;acc[0][tt][3]*=sc1;}asm volatile("griddepcontrol.wait;":::"memory");bpc_store_frag<MT>(acc[0],out,(size_t)blk*ROWS+r*16,p.m,p.n,lane);}static PFN_cuTensorMapEncodeTiled_v12000 bpc_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&encode),12000,cudaEnableDefault,&q));TORCH_CHECK(q==cudaDriverEntryPointSuccess&&encode,"cuTensorMapEncodeTiled not available");}return encode;}static int bpc_smem_max(){static int v=0;if(!v){int dev;C10_CUDA_CHECK(cudaGetDevice(&dev));C10_CUDA_CHECK(cudaDeviceGetAttribute(&v,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev));}return v;}
template<int MT,int KB,int C,int PF>
static void bpc_launch(const CUtensorMap&map,const BpcParams&p,int grid,int threads,int smem,cudaStream_t stream){
static bool init=false;if(!init){
C10_CUDA_CHECK(cudaFuncSetAttribute(bpc_kernel<MT,KB,C,PF>,cudaFuncAttributeMaxDynamicSharedMemorySize,bpc_smem_max()-1024));
C10_CUDA_CHECK(cudaFuncSetAttribute(bpc_kernel<MT,KB,C,PF>,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared));
init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=smem;cfg.stream=stream;cudaLaunchAttribute at[2];int na=0;at[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[na].val.programmaticStreamSerializationAllowed=1;++na;if(C>1){at[na].id=cudaLaunchAttributeClusterDimension;at[na].val.clusterDim.x=C;at[na].val.clusterDim.y=1;at[na].val.clusterDim.z=1;++na;}cfg.attrs=at;cfg.numAttrs=na;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,bpc_kernel<MT,KB,C,PF>,map,p));
}



torch::Tensor bpc_run(torch::Tensor x,torch::Tensor wp,torch::Tensor scale,torch::Tensor esc,int64_t n,int64_t k,
int64_t R16,int64_t C,int64_t KB,int64_t PF,int64_t E,int64_t early,int64_t smem_cap,int64_t trig,int64_t max_st,int64_t epf){
TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.size(1)==k&&x.is_contiguous());
const int m=x.size(0);TORCH_CHECK(m>=1&&m<=32);const int mt=m<=8?1:m<=16?2:4;const int rows=16*R16;TORCH_CHECK(R16>=C&&R16<=7&&(C==1||C==2||C==4)&&n%rows==0&&k%(C*64*KB)==0);TORCH_CHECK((KB==2||KB==4||KB==8)&&(PF==0||PF==1));const int nst=k/C/(64*KB);TORCH_CHECK((nst&(nst-1))==0&&nst<=128,"stages per CTA must be a power of two <= 128");TORCH_CHECK(E>=0&&E<=32);auto out=torch::empty({m,n},x.options());CUtensorMap map;const cuuint64_t dims[3]={64,(cuuint64_t)m,(cuuint64_t)(k/64)};const cuuint64_t strides[2]={(cuuint64_t)k*2,128};const cuuint32_t box[3]={64,(cuuint32_t)(8*mt),(cuuint32_t)KB};const cuuint32_t es[3]={1,1,1};const CUresult res=bpc_encode_fn()(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,x.data_ptr(),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(res==CUDA_SUCCESS,"cuTensorMapEncodeTiled (3-D x) failed");BpcParams p;p.wp=(const uint8_t*)wp.data_ptr();p.scale=scale.data_ptr<float>();p.esc=reinterpret_cast<const uint2*>(esc.data_ptr());p.out=out.data_ptr();p.m=m;p.n=n;p.R16=R16;p.nst=nst;p.ws=R16*KB*1536;p.xs=KB*mt*1024;p.ss=p.ws+p.xs;p.qrt=(R16+C-1)/C;const int qbytes=C>1?C*p.qrt*mt*512:0;p.E=E;const int smax=smem_cap>0&&smem_cap<bpc_smem_max()?(int)smem_cap:bpc_smem_max();int st=(smax-1024-1024-qbytes)/p.ss;if(st>16)st=16;if(max_st>0&&st>max_st)st=(int)max_st;if(st>nst)st=nst;TORCH_CHECK(st>=1,"bpc: stage does not fit in shared memory");p.stages=st;p.npre=st;p.early=early<st?(int)early:st;if(p.early>nst-1)p.early=nst-1;p.cta_bytes=(long long)nst*p.ws;p.zero=0;p.trig=trig?(nst-1-st>0?nst-1-st:0):nst;p.epf=epf<0||(p.ws&63)?0:epf>4*st?4*st:(int)epf;const int smem=st*p.ss+qbytes+1024;const int grid=(n/rows)*C;cudaStream_t stream=at::cuda::getCurrentCUDAStream();
const int thr=32*(R16+1+BPC_OBS);
bool done=false;
#define BPC_L(KB_, C_, PF_) \
if(!done&&KB==KB_&&C==C_&&PF==PF_){\
if(mt==1)bpc_launch<1,KB_,C_,PF_>(map,p,grid,thr,smem,stream);\
else if(mt==2)bpc_launch<2,KB_,C_,PF_>(map,p,grid,thr,smem,stream);\
else bpc_launch<4,KB_,C_,PF_>(map,p,grid,thr,smem,stream);\
done=true;}
BPC_INSTANCES
#undef BPC_L
TORCH_CHECK(done,"bpc: no kernel instantiation for this (KB, C, PF)");return out;}torch::Tensor bpc_trace2(){return torch::Tensor();}torch::Tensor bpc_trace(){return torch::Tensor();}
""";_BPC_EXT=None;BPC_MAX_M=32;BPC_PDL_EARLY=0;BPC_SMEM_CAP={};BPC_STAGES={(2304,8192,1):3,(2304,8192,4):4,(4096,8192,2):4,(4096,8192,4):4,(8192,4096,2):4,(8192,4096,4):4,(8192,1024,4):3};BPC_TRIG=0;BPC_NODECODE=False;BPC_EPF={(2304,8192):4}
def _bpc_epf(n,k,mt):v=BPC_EPF.get((n,k),0)if isinstance(BPC_EPF,dict)else BPC_EPF;return v.get(mt,0)if isinstance(v,dict)else v
BPC_TR2=False;BPC_TRACE=False;BPC_DEFS=();BPC_MAX_ESC=32;BPC_CFG={(8192,1024):{1:("tma",4,1,4,0),2:("tma",4,1,4,0)},(2304,8192):{1:("tma",6,4,4,0),2:("tma",6,4,4,1),4:("wg",4,3,4,1)},(4096,8192):{1:("tma",4,2,8,0),2:("tma",4,2,4,1),4:("wg",4,2,4,1)},(8192,4096):{1:("tma",4,1,4,0),2:("tma",4,1,4,1),4:("tma",4,1,4,1)},(1024,4096):{1:("ldg",1,16,2)},};_BPC_C0=112;BPC_VERSION=20;BPC_UNR1=2;BPC_UNR2=2;BPC_EXTRA_INST=((2,4,1),)
def _bpc_source():cfgs=[c for d in BPC_CFG.values()for c in d.values()];inst=sorted({(c[3],c[2],c[4])for c in cfgs if c[0]=="tma"}|{c for c in BPC_EXTRA_INST if isinstance(c,tuple)and len(c)==3});linst=sorted({(c[1]*c[2],c[2])for c in cfgs if c[0]=="ldg"}|{c for c in BPC_EXTRA_INST if isinstance(c,tuple)and len(c)==2});winst=sorted({(mt,c[3],c[2],c[4],c[5]if len(c)>5 else 1)for d in BPC_CFG.values()for mt,c in d.items()if c[0]=="wg"}|{tuple(c)+(1,)*(5-len(c))for c in BPC_EXTRA_INST if isinstance(c,tuple)and len(c)in(4,5)});return(("#define BPC_NODECODE 1\n"if BPC_NODECODE else"")+("#define BPC_TRACE 1\n"if BPC_TRACE else"")+("#define BPC_TR2 1\n"if BPC_TR2 else"")+"".join(f"#define {d_} 1\n"for d_ in BPC_DEFS)+_BPC_CUDA.replace("BPC_UNR1",str(BPC_UNR1)).replace("BPC_UNR2",str(BPC_UNR2)).replace("BPCW_INSTANCES"," ".join(f"BPCW_L({a}, {b}, {c}, {e}, {f})"for a,b,c,e,f in winst)).replace("BPCL_INSTANCES"," ".join(f"BPCL_L({a}, {b})"for a,b in linst)).replace("BPC_INSTANCES"," ".join(f"BPC_L({a}, {b}, {c})"for a,b,c in inst)))
def bpc_ext():
 global _BPC_EXT
 if _BPC_EXT is None:
  major,minor=_bpc_torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major in(9,12)else"");saved=_bpc_os.environ.get("TORCH_CUDA_ARCH_LIST");_bpc_os.environ["TORCH_CUDA_ARCH_LIST"]=arch
  try:src=_bpc_source();tag=_bpc_hashlib.sha1((_BPC_CPP+src).encode()).hexdigest()[:10];_BPC_EXT=_bpc_load_inline(name=f"bpc_proj_{major}{minor}_{tag}",cpp_sources=_BPC_CPP,cuda_sources=src,functions=["bpc_run","bpc_trace","bpc_trace2"],extra_cuda_cflags=["-O3","-lineinfo"])
  finally:
   if saved is None:_bpc_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_bpc_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _BPC_EXT
_BPC_HPOS={(0,0,0):8,(0,0,1):24,(1,0,0):0,(1,0,1):16,(0,1,0):12,(0,1,1):28,(1,1,0):4,(1,1,1):20}
def _bpc_layout(t,cfg):r16,kw,c,kb=cfg;n,k=t.shape;nst=k//c//(64*kb);v=t.reshape(n//(16*r16),r16,2,8,c,nst,kb,4,2,2,2,2);return v.permute(0,4,5,1,6,8,3,7,9,10,2,11).reshape(n//(16*r16)*c,nst,r16,kb,2,8,4,2,2,2,2)
def _bpc_compress(w,cfg):
 r16,kw,c,kb=cfg;n,k=w.shape;dev=w.device;u=w.contiguous().view(_bpc_torch.int16).to(_bpc_torch.int32)&0xFFFF;s=u>>15;e=(u>>7)&0xFF;mant=u&0x7F;base=(e.amax(dim=1)-15).clamp(min=0)
 if int(base.min())-_BPC_C0<-120 or int(base.max())-_BPC_C0>120:return None
 off=e-base[:,None];esc=off<0;off=_bpc_torch.where(esc,_bpc_torch.zeros_like(off),off);s=_bpc_torch.where(esc,_bpc_torch.zeros_like(s),s);mant=_bpc_torch.where(esc,_bpc_torch.zeros_like(mant),mant);nesc=int(esc.sum());ei=esc.nonzero()
 if nesc:
  wv=w[ei[:,0],ei[:,1]].double()*_bpc_torch.pow(2.0,(_BPC_C0-base[ei[:,0]]).double());wf=wv.float()
  if not bool((wf.double()==wv).all())or not bool(_bpc_torch.isfinite(wf).all()):return None
 lbyte=((off&1)<<7)|mant;lt=_bpc_layout(lbyte,cfg);cta,nst=lt.shape[0],lt.shape[1];lt=lt.reshape(cta,nst,r16,kb,2,32,16).to(_bpc_torch.uint8);hn=_bpc_layout(off>>1,cfg).to(_bpc_torch.int64);hs=_bpc_layout(s,cfg).to(_bpc_torch.int64);hw=_bpc_torch.zeros(cta,nst,r16,kb,2,8,4,2,dtype=_bpc_torch.int64,device=dev)
 for(pp,hh,bb),pos in _BPC_HPOS.items():hw|=(hn[...,pp,hh,bb]<<pos)|(hs[...,pp,hh,bb]<<((pos+7)%32))
 hw=hw.permute(0,1,2,3,5,6,4,7).reshape(cta,nst,r16,kb,32,4);hw32=_bpc_torch.where(hw>=2**31,hw-2**32,hw).to(_bpc_torch.int32);hb=hw32.contiguous().view(_bpc_torch.uint8).reshape(cta,nst,r16,kb,512);blk=_bpc_torch.cat([lt.reshape(cta,nst,r16,kb,1024),hb],dim=-1);packed=blk.transpose(2,3).contiguous().reshape(-1);nw=r16*kw;E=0;slots=_bpc_torch.zeros(cta,nw,1,2,dtype=_bpc_torch.int32,device=dev)
 if nesc:
  row,kk=ei[:,0],ei[:,1];bblk=row//(16*r16);i=(row//16)%r16;rr=row%16;rank=kk//(k//c);kl=kk%(k//c);uu=kl//(64*kb);b=(kl//64)%kb;cc=kl%64;ctai=bblk*c+rank;warp=(b%kw)*r16+i;wid=ctai*nw+warp;cnt=_bpc_torch.bincount(wid,minlength=cta*nw);E=int(cnt.max())
  if E>BPC_MAX_ESC:return None
  E=1<<max(0,(E-1).bit_length());order=_bpc_torch.argsort(wid,stable=True);wid_s=wid[order];start=_bpc_torch.cumsum(cnt,0)-cnt;slot=_bpc_torch.arange(nesc,device=dev)-start[wid_s];rx=(cc|(b<<6)|(uu<<9)|(rr<<16)).to(_bpc_torch.int64)[order]|(1<<31);rx=_bpc_torch.where(rx>=2**31,rx-2**32,rx).to(_bpc_torch.int32);ry=wf[order].view(_bpc_torch.int32);slots=_bpc_torch.zeros(cta*nw*E,2,dtype=_bpc_torch.int32,device=dev);slots[wid_s*E+slot,0]=rx;slots[wid_s*E+slot,1]=ry;slots=slots.reshape(cta,nw,E,2)
 scale=_bpc_torch.pow(2.0,(base-_BPC_C0).double()).float();return packed,scale,slots.contiguous(),E,nesc
def _bpc_decode_ref(packed,scale,slots,E,n,k,cfg):
 r16,kw,c,kb=cfg;nst=k//c//(64*kb);cta=n//(16*r16)*c;blk=packed.reshape(cta,nst,kb,r16,1536).transpose(2,3);L=blk[...,:1024].reshape(cta,nst,r16,kb,2,32,4,4).contiguous().view(_bpc_torch.int32).squeeze(-1);L=L.to(_bpc_torch.int64)&0xFFFFFFFF;H=blk[...,1024:].reshape(cta,nst,r16,kb,32,4,4).contiguous().view(_bpc_torch.int32).squeeze(-1);H=H.to(_bpc_torch.int64)&0xFFFFFFFF;M32=0xFFFFFFFF
 def prmt(a,b,sel):
  src=[(a>>(8*i))&0xFF for i in range(4)]+[(b>>(8*i))&0xFF for i in range(4)];r=_bpc_torch.zeros_like(a)
  for pos in range(4):r|=src[(sel>>(4*pos))&7]<<(8*pos)
  return r
 out=_bpc_torch.zeros(cta,nst,r16,kb,2,32,2,4,dtype=_bpc_torch.int64,device=packed.device)
 for s2 in range(2):
  for j in range(2):
   Hf=H[...,2*s2+j];H4=((Hf>>4)|(Hf<<28))&M32;Lp0=L[...,s2,:,2*j];Lp1=L[...,s2,:,2*j+1];regs=[prmt(Lp0,Hf,0x7150),prmt(Lp0,H4,0x7352),prmt(Lp1,Hf,0x6140),prmt(Lp1,H4,0x6342)]
   for i,v in enumerate(regs):out[...,s2,:,j,i]=(v&0x87FF87FF)|0x38003800
 lanes=_bpc_torch.stack([out&0xFFFF,(out>>16)&0xFFFF],dim=-1);lanes=lanes.reshape(cta,nst,r16,kb,2,8,4,2,2,2,2);B=n//(16*r16);lanes=lanes.reshape(B,c,nst,r16,kb,2,8,4,2,2,2,2);wq=lanes.permute(0,3,10,6,1,2,4,7,5,8,9,11).reshape(n,k);ex=(wq>>7)&0xFF;sc_e=(_bpc_torch.log2(scale.double()).round().long()+_BPC_C0);true_e=ex-_BPC_C0+sc_e[:,None];rec=(wq&0x807F)|(true_e<<7)
 if E:sl=slots.reshape(cta,r16*kw,E,2).to(_bpc_torch.int64);rx=sl[...,0]&M32;idx=((rx>>31)&1).nonzero();ci,wi,ei=idx[:,0],idx[:,1],idx[:,2];x_=rx[ci,wi,ei];wf=sl[...,1][ci,wi,ei].to(_bpc_torch.int32).view(_bpc_torch.float32);cc,b,uu,rr=x_&63,(x_>>6)&7,(x_>>9)&127,(x_>>16)&15;assert bool(((wi//r16)==(b%kw)).all()),"escape slot in the wrong k-group warp";row=(ci//c)*16*r16+(wi%r16)*16+rr;kk=(ci%c)*(k//c)+uu*64*kb+b*64+cc;assert bool((wq[row,kk]==0x3800).all()),"escape slot on a non-zero code";assert len(set(zip(row.tolist(),kk.tolist())))==len(row),"duplicate escape";wv=wf.double()*_bpc_torch.pow(2.0,(sc_e[row]-_BPC_C0).double());rec[row,kk]=wv.to(_bpc_torch.bfloat16).view(_bpc_torch.int16).to(_bpc_torch.int64)&0xFFFF
 return rec
def _bpcl_codes(w):
 u=w.contiguous().view(_bpc_torch.int16).to(_bpc_torch.int32)&0xFFFF;s=u>>15;e=(u>>7)&0xFF;mant=u&0x7F;base=(e.amax(dim=1)-15).clamp(min=0)
 if int(base.min())-_BPC_C0<-120 or int(base.max())-_BPC_C0>120:return None
 off=e-base[:,None];esc=off<0;z=_bpc_torch.zeros_like(off);return _bpc_torch.where(esc,z,off),_bpc_torch.where(esc,z,s),_bpc_torch.where(esc,z,mant),base,esc
def bpc_pack(w,verify=True):
 w=w.contiguous();n,k=w.shape;d={"n":n,"k":k,"w":w,"mt":{}};cfgs=BPC_CFG.get((n,k))
 if w.dtype!=_bpc_torch.bfloat16 or cfgs is None:return d
 orig=w.view(_bpc_torch.int16).to(_bpc_torch.int64)&0xFFFF;codes=_bpcl_codes(w)
 if codes is None:return d
 packs,mts={},{}
 for mt,cfg in cfgs.items():
  if cfg[0]!="tma":return d
  else:
   key=("tma",cfg[1],1,cfg[2],cfg[3])
   if key not in packs:
    res=_bpc_compress(w,key[1:])
    if res is None:return d
    packed,scale,slots,E,nesc=res
    if verify:assert _zeq(_bpc_decode_ref(packed,scale,slots,E,n,k,key[1:]),orig),"bpc: lossless reconstruction failed"
    packs[key]={"wp":packed,"scale":scale.contiguous(),"esc":slots,"E":E,"nesc":nesc}
  mts[mt]=dict(packs[key],cfg=cfg)
 d["mt"]=mts
 if verify:
  bpc_ext();wt=w.T.contiguous().view(_bpc_torch.int16)
  for mt in d["mt"]:
   m=8*mt;ar=_bpc_torch.arange(m,device=w.device)
   for k0 in range(0,k,m):x=_bpc_torch.zeros(m,k,dtype=_bpc_torch.bfloat16,device=w.device);x[ar,k0+ar]=1.0;y=bpc_proj(x,d);assert _zeq(y.view(_bpc_torch.int16),wt[k0:k0+m]),f"bpc: kernel one-hot check failed at m={m} k0={k0}"
 return d
def bpc_proj(x,pw,n=None):
 n=pw["n"]if n is None else n;m=x.shape[0]
 if m<=BPC_MAX_M and n==pw["n"]:
  pk=pw["mt"].get(1 if m<=8 else 2 if m<=16 else 4)
  if pk is not None:
   c=pk["cfg"];mt=1 if m<=8 else 2 if m<=16 else 4
   if c[0]=="tma":return _BPC_EXT.bpc_run(x.contiguous(),pk["wp"],pk["scale"],pk["esc"],n,pw["k"],c[1],c[2],c[3],c[4],pk["E"],BPC_PDL_EARLY,BPC_SMEM_CAP.get((n,pw["k"],1 if m<=8 else 2 if m<=16 else 4),0),BPC_TRIG,BPC_STAGES.get((n,pw["k"],1 if m<=8 else 2 if m<=16 else 4),0),_bpc_epf(n,pw["k"],1 if m<=8 else 2 if m<=16 else 4))
 return x@pw["w"][:n].T
import hashlib as _bpb_hashlib;import os as _bpb_os;import torch as _bpb_torch;from torch.utils.cpp_extension import load_inline as _bpb_load_inline;_BPB_CPP=r"""
#include <torch/extension.h>
torch::Tensor bpb_run(torch::Tensor x,torch::Tensor wp,torch::Tensor ws,torch::Tensor cnt,int64_t n,int64_t k,int64_t T,int64_t RB,int64_t mode,int64_t cl,int64_t S,int64_t ks,int64_t am,torch::Tensor trace,torch::Tensor ws4,torch::Tensor c4,int64_t pdl,int64_t trig);std::vector<torch::Tensor>bpb_run_pr(torch::Tensor x,torch::Tensor wp,torch::Tensor ws,torch::Tensor cnt,int64_t n,int64_t k,int64_t S,int64_t ks,int64_t am,torch::Tensor trace,torch::Tensor ws4,torch::Tensor c4,torch::Tensor rw,torch::Tensor rws,torch::Tensor rcnt,int64_t rS,int64_t T,int64_t pdl);torch::Tensor bpb_run64(torch::Tensor x,torch::Tensor wp,int64_t n,int64_t k,int64_t T,int64_t cl,int64_t pdl,torch::Tensor trace,int64_t l2pf);std::vector<torch::Tensor>bpb_run64b2(torch::Tensor x,torch::Tensor wp,int64_t n,int64_t k,int64_t T,int64_t pdl,torch::Tensor s1,torch::Tensor g2,torch::Tensor al,torch::Tensor be,torch::Tensor g3,torch::Tensor gb,torch::Tensor trace);std::vector<torch::Tensor>bpb_run_pr5(torch::Tensor x,torch::Tensor wp,torch::Tensor ws,torch::Tensor cnt,int64_t n,int64_t k,int64_t S,int64_t ks,int64_t am,torch::Tensor trace,torch::Tensor ws5,torch::Tensor c5,torch::Tensor rw,torch::Tensor rws5,torch::Tensor rcnt5,int64_t rkd,int64_t nd,int64_t T,int64_t pdl);
"""
def _bpb_wgmma_src():
 out=[]
 for n in(64,128,256):na=n//2;dregs=", ".join(f"%{i}"for i in range(na));cons=", ".join(f'"+f"(d[{i}])'for i in range(na));out.append(f"DEV void bpb_wgmma{n}(float* d, uint64_t da, uint64_t db, uint32_t sc) {{\n"f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 2}, 0;\\n"\n'f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dregs}}}, %{na}, %{na + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'f'      : {cons}\n'f'      : "l"(da), "l"(db), "r"(sc));\n}}')
 return"\n".join(out)
_BPB_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
#define BPB_NPL 2
DEV uint32_t bpb_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV void bpb_mbar_init(uint32_t bar,int cnt){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(cnt));}DEV void bpb_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}DEV void bpb_arrive_if(uint32_t bar,uint32_t pred){asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"::"r"(bar),"r"(pred):"memory");}DEV bool bpb_try(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV void bpb_wait(uint32_t bar,uint32_t par){while(!bpb_try(bar,par)){}}DEV void bpb_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}DEV void bpb_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>DEV void bpb_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}DEV uint64_t bpb_desc(uint32_t saddr){return((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}
@WGMMA@
template<int N>DEV void bpb_mma(float*d,uint64_t da,uint64_t db,uint32_t sc);template<>DEV void bpb_mma<64>(float*d,uint64_t da,uint64_t db,uint32_t sc){bpb_wgmma64(d,da,db,sc);}template<>DEV void bpb_mma<128>(float*d,uint64_t da,uint64_t db,uint32_t sc){bpb_wgmma128(d,da,db,sc);}template<>DEV void bpb_mma<256>(float*d,uint64_t da,uint64_t db,uint32_t sc){bpb_wgmma256(d,da,db,sc);}struct BpbParams{const uint8_t*wp;float*ws;int*cnt;bf16*out;u64*trace;int m,n,nkb,S;int ntok;int cl;int np;const uint8_t*rw5;const uint8_t*rw;float*rws;int*rcnt;float*rout;int rS,rntok;float*ws4;int*c4;int pdl;int xb;int xb2;int trig;int ks,am;int nd,rkd;};DEV void bpb_r5range(const BpbParams&p,int b,int tq,int sp,int&ra,int&rb){const int U=4*p.rntok*(p.nkb-p.rkd);if(b>=p.np||sp==0){ra=rb=0;}else{const int ns=(p.np/p.S)*(p.S-1),s=tq*(p.S-1)+sp-1;ra=s*U/ns;rb=(s+1)*U/ns;}}DEV uint4 bfb_lds16(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a):"memory");return v;}DEV void bpb_sts(uint32_t a,float v){asm volatile("st.shared.f32 [%0], %1;"::"r"(a),"f"(v):"memory");}DEV float4 bpb_lds4(uint32_t a){float4 v;asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(a):"memory");return v;}DEV void bpb_bar_consumers(){asm volatile("bar.sync 1, 256;":::"memory");}DEV uint32_t bpb_pack2(float a,float b){bf162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&h);}DEV void bpb_st_out4(bf16*o,float4 v){asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(o),"r"(bpb_pack2(v.x,v.y)),"r"(bpb_pack2(v.z,v.w)):"memory");}
template<int T,int RB,int STAGES,int CL,int MODE>
__global__ void __launch_bounds__(384,1)bpb_kernel(const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap xmap2,const BpbParams p){constexpr int R=128*RB;constexpr int WB=R*128;constexpr int XB=T*128;constexpr int SB=WB+XB;constexpr int NA=T/2;constexpr int NQ=RB*NA/4;constexpr int QPS=(SB>=32768&&NQ>=8)?8:(SB>=16384&&NQ>=4)?4:2;static_assert(NQ%QPS==0,"ingest stages");constexpr int RS=R+4;static_assert(MODE!=1||CL==1,"mode 1 runs without clusters");static_assert(MODE!=3||(CL==1&&RB==1),"mode 3: no clusters, RB 1");static_assert(MODE!=4||(CL==1&&RB==1),"mode 4: no clusters, RB 1");extern __shared__ __align__(1024)uint8_t bpb_dsm[];__shared__ __align__(8)uint64_t bars[2*STAGES+1];__shared__ int s_ticket,s_nst;__shared__ __align__(8)uint64_t rbars[1];const uint32_t base=(bpb_smem(bpb_dsm)+1023u)&~1023u;const uint32_t full0=bpb_smem(bars),empty0=full0+8*STAGES;const int wg=threadIdx.x>>7;const bool rrole=(MODE==4||MODE==5)&&T>=128&&p.np>0&&(int)blockIdx.x>=p.np;const int tq=blockIdx.x/p.S,sp=blockIdx.x-tq*p.S;const int tt=tq/p.ntok,tk=tq-tt*p.ntok;const int ninst=(p.n/R)*p.ntok;const int kb0=p.nkb-p.am;int nu=sp==0?p.am:0;uint64_t pol=0;const uint8_t*src=p.wp+((size_t)tt*p.nkb+kb0)*WB;auto issue_w=[&](int i,const uint8_t*wsrc){const int st=i%STAGES;const uint32_t fb=full0+8*st;bpb_expect_tx(fb,WB+p.xb);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(base+st*SB),"l"(wsrc),"r"(WB),"r"(fb),"l"(pol):"memory");};auto issue_x=[&](int i,int kb){const int st=i%STAGES;asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(base+st*SB+WB),"l"(&xmap),"r"(kb*64),"r"(tk*T),"r"(full0+8*st):"memory");};auto issue=[&](int i){issue_x(i,kb0+i);issue_w(i,src+(size_t)i*WB);};const int npre=(rrole||sp!=0)?0:min(STAGES,nu);int npw=0;if(threadIdx.x==0){asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");if(rrole||(MODE==5&&sp!=0))asm volatile("prefetch.tensormap [%0];"::"l"(&xmap2):"memory");for(int s=0;s<STAGES;++s){bpb_mbar_init(full0+8*s,1);bpb_mbar_init(empty0+8*s,2);}bpb_mbar_init(full0+16*STAGES,1);if(MODE==5){bpb_mbar_init(bpb_smem(rbars),256);}s_nst=1<<30;asm volatile("fence.mbarrier_init.release.cluster;":::"memory");asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pol));if(p.pdl){if(MODE==5&&rrole){const int rtt=(blockIdx.x-p.np)/p.rntok;npw=min((STAGES*SB)/65536,p.rkd);for(int i=0;i<npw;++i){bpb_expect_tx(full0+8*i,BPB_NPL*WB+p.xb2);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(base+i*65536),"l"(p.rw+((size_t)rtt*p.nkb+i)*BPB_NPL*WB),"r"(BPB_NPL*WB),"r"(full0+8*i),"l"(pol):"memory");}}else if(rrole){const int rb=blockIdx.x-p.np,rq=rb/p.rS,rsp=rb-rq*p.rS,rtt=rq/p.rntok;const int rkb0=rsp*p.nkb/p.rS,rnu=(rsp+1)*p.nkb/p.rS-rkb0;npw=min((STAGES*SB)/65536,rnu);for(int i=0;i<npw;++i){bpb_expect_tx(full0+8*i,BPB_NPL*WB+p.xb2);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(base+i*65536),"l"(p.rw+((size_t)rtt*p.nkb+rkb0+i)*BPB_NPL*WB),"r"(BPB_NPL*WB),"r"(full0+8*i),"l"(pol):"memory");}}else if(sp!=0){const int ck=p.ks&255,kbs=(sp-1)*ck;npw=max(0,min(STAGES,min(p.nkb-p.am,kbs+ck)-kbs));for(int i=0;i<npw;++i)issue_w(i,p.wp+((size_t)tt*p.nkb+kbs+i)*WB);}else{npw=npre;for(int i=0;i<npre;++i)issue_w(i,src+(size_t)i*WB);}if(p.pdl!=2)asm volatile("griddepcontrol.wait;":::"memory");if(p.trig==2)asm volatile("griddepcontrol.launch_dependents;":::"memory");if(!rrole&&!((MODE==4||MODE==5)&&sp!=0)){for(int i=0;i<npre;++i)issue_x(i,kb0+i);}}else{for(int i=0;i<npre;++i)issue(i);}}__syncthreads();if(p.pdl==1&&threadIdx.x!=0)asm volatile("griddepcontrol.wait;":::"memory");if constexpr(MODE==5&&RB==1&&T==256&&CL==1){constexpr int RE=64,RNA=32,RXO=BPB_NPL*RE*128;
static_assert(RXO+128*128<=SB,"mode 5 router stage");const uint32_t rdn=bpb_smem(rbars);const int tinst=p.np/p.S;const size_t tsz=(size_t)NQ*1024;int ra=0,rb=0;bpb_r5range(p,blockIdx.x,tq,sp,ra,rb);const int nkb=p.nkb;if(wg==0){asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");if(threadIdx.x==0){int i=0;if(!rrole){if(sp!=0){const int ck=p.ks&255,lim=nkb-p.am,nst=p.S-1;int*kctr=p.c4+tq;const uint8_t*srct=p.wp+(size_t)tt*nkb*WB;int c0=sp-1,c1=c0+nst;while(c0*ck<lim){const int kbs=c0*ck,kbe=min(lim,kbs+ck);for(int kb=kbs;kb<kbe;++kb,++i){const int st=i%STAGES;if(i>=STAGES)bpb_wait(empty0+8*st,((i/STAGES)&1)^1);issue_x(i,kb);if(i>=npw)issue_w(i,srct+(size_t)kb*WB);}c0=c1;if(c1*ck<lim)c1+=nst;}s_nst=i;if(ra==rb){const int st=i%STAGES;if(i>=STAGES)bpb_wait(empty0+8*st,((i/STAGES)&1)^1);bpb_arrive_if(full0+8*st,1);}}else{for(int i2=npre;i2<nu;++i2){if(i2>=STAGES)bpb_wait(empty0+8*(i2%STAGES),((i2/STAGES)&1)^1);issue(i2);}int d;do{asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(d):"l"(p.c4+1024+tq):"memory");}while(d<p.S-1);asm volatile("fence.proxy.async.global;":::"memory");const uint8_t*srcp=reinterpret_cast<const uint8_t*>(p.ws4)+(size_t)tq*NQ*2048;for(int c=0,i2=nu;c<NQ/QPS;++c,++i2){const int st=i2%STAGES;if(i2>=STAGES)bpb_wait(empty0+8*st,((i2/STAGES)&1)^1);const uint32_t fb=full0+8*st;bpb_expect_tx(fb,(p.S-1)*QPS*2048);for(int s=0;s<p.S-1;++s)asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(base+st*SB+s*QPS*2048),"l"(srcp+((size_t)s*tinst*NQ+(size_t)c*QPS)*2048),"r"(QPS*2048),"r"(fb):"memory");}}}if(rrole){const int d=blockIdx.x-p.np,rtt=d/p.rntok,rtk=d-rtt*p.rntok;for(int i2=0;i2<p.rkd;++i2){const int st=i2%3;if(i2>=3)bpb_wait(empty0+8*st,((i2/3)&1)^1);const uint32_t fb=full0+8*st,sw=base+st*65536;asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(sw+BPB_NPL*WB),"l"(&xmap2),"r"(i2*64),"r"(rtk*128),"r"(fb):"memory");if(i2>=npw){bpb_expect_tx(fb,BPB_NPL*WB+p.xb2);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(sw),"l"(p.rw+((size_t)rtt*nkb+i2)*BPB_NPL*WB),"r"(BPB_NPL*WB),"r"(fb),"l"(pol):"memory");}}}const int nkr=nkb-p.rkd;for(int v=ra;v<rb;++v,++i){const int st=i%STAGES,ri=v/nkr,kb=p.rkd+v-ri*nkr,eb=ri/p.rntok,rtk=ri-eb*p.rntok;if(i>=STAGES)bpb_wait(empty0+8*st,((i/STAGES)&1)^1);const uint32_t fb=full0+8*st,sw=base+st*SB;bpb_expect_tx(fb,BPB_NPL*RE*128+p.xb2);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(sw),"l"(p.rw5+((size_t)eb*nkb+kb)*BPB_NPL*RE*128),"r"(BPB_NPL*RE*128),"r"(fb),"l"(pol):"memory");asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(sw+RXO),"l"(&xmap2),"r"(kb*64),"r"(rtk*128),"r"(fb):"memory");}if(p.pdl)asm volatile("griddepcontrol.launch_dependents;":::"memory");}else if(threadIdx.x==32&&!rrole&&sp!=0){bpb_wait(rdn,0);asm volatile("fence.acq_rel.gpu;":::"memory");atomicAdd(p.c4+1024+tq,1);}return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");const int g=wg-1;const int t=threadIdx.x&127,w=t>>5,l=t&31;const int ct=threadIdx.x-128;const uint32_t lead=(t==0);int i=0;if(rrole){const int n4=p.m*64,d=blockIdx.x-p.np;float4*const z=reinterpret_cast<float4*>(p.rout);for(int e=d*n4/p.nd+ct;e<(d+1)*n4/p.nd;e+=256)z[e]=make_float4(0.f,0.f,0.f,0.f);__threadfence();bpb_bar_consumers();if(ct==0)atomicAdd(p.rcnt,1);const int rtt=d/p.rntok,rtk=d-rtt*p.rntok;float run[64],ta[64],tb[64];
#pragma unroll
for(int j=0;j<64;++j)run[j]=ta[j]=tb[j]=0.f;for(int i2=0;i2<p.rkd;++i2){const int st=i2%3;bpb_wait(full0+8*st,(i2/3)&1);const uint32_t s0=base+st*65536;const uint64_t d0=bpb_desc(s0+g*8192);const uint64_t dx=bpb_desc(s0+BPB_NPL*WB);
#define BPB_R3(acc_, kk_)                                                            \
bpb_wg_fence();                                                              \
bpb_mma<128>(acc_, d0 + (kk_) * 2, dx + (kk_) * 2, 0);                       \
bpb_mma<128>(acc_, d0 + (WB >> 4) + (kk_) * 2, dx + (kk_) * 2, 1);           \
bpb_wg_commit();
BPB_R3(ta,0)bpb_wg_wait<0>();BPB_R3(tb,1)
#pragma unroll
for(int j=0;j<64;++j)run[j]=__fadd_rn(run[j],ta[j]);bpb_wg_wait<0>();BPB_R3(ta,2)
#pragma unroll
for(int j=0;j<64;++j)run[j]=__fadd_rn(run[j],tb[j]);bpb_wg_wait<0>();BPB_R3(tb,3)
#pragma unroll
for(int j=0;j<64;++j)run[j]=__fadd_rn(run[j],ta[j]);bpb_wg_wait<0>();
#pragma unroll
for(int j=0;j<64;++j)run[j]=__fadd_rn(run[j],tb[j]);
#undef BPB_R3
bpb_arrive_if(empty0+8*st,lead);}if(ct==0){int dd;do{asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(dd):"l"(p.rcnt):"memory");}while(dd<p.nd);if(atomicAdd(p.rcnt+1,1)==p.nd+tinst*(p.S-1)-1){p.rcnt[0]=0;p.rcnt[1]=0;}}bpb_bar_consumers();{const uint32_t a0=base+4*(2*(l&3)*RS+g*64+16*w+(l>>2));
#pragma unroll
for(int j=0;j<16;++j)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int e=0;e<2;++e)bpb_sts(a0+4*((8*j+e)*RS+8*h),run[4*j+2*h+e]);}bpb_bar_consumers();const int ne=max(0,min(p.m-rtk*128,128))*(R/4);float*const ob=p.rout+(size_t)rtk*128*256+rtt*R;for(int e=ct;e<ne;e+=256){const int tok=e/(R/4),rq4=e%(R/4);const float4 vv=bpb_lds4(base+4*(tok*RS+4*rq4));asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(ob+tok*256+4*rq4),"f"(vv.x),"f"(vv.y),"f"(vv.z),"f"(vv.w):"memory");}return;}else{constexpr int RQ=R/4;float acc[NA];
#pragma unroll
for(int j=0;j<NA;++j)acc[j]=0.f;const int i1=sp==0?nu:(1<<30);for(;i<i1;++i){const int st=i%STAGES;bpb_wait(full0+8*st,(i/STAGES)&1);if(i==*(volatile int*)&s_nst)break;const uint32_t sw=base+st*SB;const uint64_t da=bpb_desc(sw+g*8192);const uint64_t db=bpb_desc(sw+WB);bpb_wg_fence();
#pragma unroll
for(int kk=0;kk<4;++kk)bpb_mma<T>(acc,da+kk*2,db+kk*2,1);bpb_wg_commit();bpb_wg_wait<1>();bpb_arrive_if(empty0+8*((i+STAGES-1)%STAGES),lead&(uint32_t)(i>0));}bpb_wg_wait<0>();bpb_arrive_if(empty0+8*((i+STAGES-1)%STAGES),lead&(uint32_t)(i>0));if(sp==0){
#pragma unroll
for(int c=0;c<NQ/QPS;++c){const int i2=nu+c,st=i2%STAGES;bpb_wait(full0+8*st,(i2/STAGES)&1);const uint32_t sb=base+st*SB+ct*16;
#pragma unroll
for(int pp=0;pp<QPS/2;++pp){float*a=&acc[4*(QPS*c+2*pp)];
#pragma unroll
for(int s=0;s<3;++s){if(s<p.S-1){const uint4 u=bfb_lds16(sb+s*QPS*2048+pp*4096);const uint32_t w4[4]={u.x,u.y,u.z,u.w};
#pragma unroll
for(int e=0;e<4;++e){a[2*e]+=__uint_as_float(w4[e]<<16);a[2*e+1]+=__uint_as_float(w4[e]&0xffff0000u);}}}}asm volatile("bar.sync %0, 128;"::"r"(2+g):"memory");bpb_arrive_if(empty0+8*st,lead);}if(ct==0)p.c4[1024+tq]=0;bpb_bar_consumers();{const uint32_t a0=base+4*(2*(l&3)*RS+g*64+16*w+(l>>2));
#pragma unroll
for(int j=0;j<T/8;++j)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int e=0;e<2;++e)bpb_sts(a0+4*((8*j+e)*RS+8*h),acc[4*j+2*h+e]);}bpb_bar_consumers();const int ne=min(p.m,T)*RQ;for(int e=ct;e<ne;e+=256){const int tok=e/RQ,rq=e%RQ;bpb_st_out4(p.out+(size_t)tok*p.n+tt*R+4*rq,bpb_lds4(base+4*(tok*RS+4*rq)));}return;}static_assert(3*QPS*2048<=SB&&NQ%2==0,"bfb slots");uint8_t*const ba=reinterpret_cast<uint8_t*>(p.ws4)+((size_t)(sp-1)*tinst+tq)*NQ*2048+ct*16;
#pragma unroll
for(int pp=0;pp<NQ/2;++pp)asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"::"l"(ba+(size_t)pp*4096),"r"(bpb_pack2(acc[8*pp],acc[8*pp+1])),"r"(bpb_pack2(acc[8*pp+2],acc[8*pp+3])),"r"(bpb_pack2(acc[8*pp+4],acc[8*pp+5])),"r"(bpb_pack2(acc[8*pp+6],acc[8*pp+7])):"memory");bpb_arrive_if(rdn,1);}bool waited=false;const int nkr=nkb-p.rkd;for(int v=ra;v<rb;){const int ri=v/nkr,ve=min(rb,(ri+1)*nkr);float run[RNA],ta[4][RNA];
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=ta[0][j]=ta[1][j]=ta[2][j]=ta[3][j]=0.f;for(;v<ve;++v,++i){const int st=i%STAGES;bpb_wait(full0+8*st,(i/STAGES)&1);const uint32_t s0=base+st*SB;const uint64_t dx=bpb_desc(s0+RXO+g*8192);const uint64_t dw=bpb_desc(s0);bpb_wg_fence();
#pragma unroll
for(int pl=0;pl<BPB_NPL;++pl)
#pragma unroll
for(int kk=0;kk<4;++kk)bpb_mma<RE>(ta[kk],dx+kk*2,dw+pl*((RE*128)>>4)+kk*2,(uint32_t)(pl>0));bpb_wg_commit();bpb_wg_wait<0>();
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],ta[kk][j]);bpb_arrive_if(empty0+8*st,lead);}if(!waited){if(ct==0){int d;do{asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(d):"l"(p.rcnt):"memory");}while(d<p.nd);if(atomicAdd(p.rcnt+1,1)==p.nd+tinst*(p.S-1)-1){p.rcnt[0]=0;p.rcnt[1]=0;}}bpb_bar_consumers();waited=true;}const int eb=ri/p.rntok,rtk=ri-eb*p.rntok;const int tok0=rtk*128+g*64+16*w+(l>>2);float*const ob=p.rout+(size_t)tok0*256+eb*RE+2*(l&3);
#pragma unroll
for(int h=0;h<2;++h){if(tok0+8*h<p.m){
#pragma unroll
for(int j=0;j<RE/8;++j)asm volatile("red.global.add.v2.f32 [%0], {%1, %2};"::"l"(ob+8*h*256+8*j),"f"(run[4*j+2*h]),"f"(run[4*j+2*h+1]):"memory");}}}if(!waited){if(ct==0){int d;do{asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(d):"l"(p.rcnt):"memory");}while(d<p.nd);if(atomicAdd(p.rcnt+1,1)==p.nd+tinst*(p.S-1)-1){p.rcnt[0]=0;p.rcnt[1]=0;}}}return;}if constexpr(MODE==4&&RB==1&&T>=128){if(rrole){constexpr int RT=128,RNA=64,RSB=65536,RST=(STAGES*SB)/RSB;static_assert(RST>=2,"router ring");const int rb=blockIdx.x-p.np;const int rq=rb/p.rS,rsp=rb-rq*p.rS;const int rtt=rq/p.rntok,rtk=rq-rtt*p.rntok;const int rkb0=rsp*p.nkb/p.rS,rnu=(rsp+1)*p.nkb/p.rS-rkb0;if(wg==0){asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");if(threadIdx.x==0){auto rstage=[&](int i){const int st=i%RST;if(i>=RST)bpb_wait(empty0+8*st,((i/RST)&1)^1);const uint32_t fb=full0+8*st,sw=base+st*RSB;asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(sw+BPB_NPL*WB),"l"(&xmap2),"r"((rkb0+i)*64),"r"(rtk*RT),"r"(fb):"memory");if(i>=npw){bpb_expect_tx(fb,BPB_NPL*WB+p.xb2);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(sw),"l"(p.rw+((size_t)rtt*p.nkb+rkb0+i)*BPB_NPL*WB),"r"(BPB_NPL*WB),"r"(fb),"l"(pol):"memory");}};for(int i=0;i<rnu;++i)rstage(i);if(p.pdl)asm volatile("griddepcontrol.launch_dependents;":::"memory");}return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");const int g=wg-1;const int t=threadIdx.x&127,w=t>>5,l=t&31;const int ct=threadIdx.x-128;const uint32_t lead=(t==0);float run[RNA],ta[RNA],tb[RNA];
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=ta[j]=tb[j]=0.f;for(int i=0;i<rnu;++i){const int st=i%RST;bpb_wait(full0+8*st,(i/RST)&1);const uint32_t s0=base+st*RSB;const uint64_t d0=bpb_desc(s0+g*8192);const uint64_t dx=bpb_desc(s0+BPB_NPL*WB);
#define BPB_R3(acc_, kk_, sc_)                                                       \
bpb_wg_fence();                                                              \
bpb_mma<RT>(acc_, d0 + (kk_) * 2, dx + (kk_) * 2, 0);                        \
bpb_mma<RT>(acc_, d0 + (WB >> 4) + (kk_) * 2, dx + (kk_) * 2, 1);            \
bpb_wg_commit();
BPB_R3(ta,0,0)bpb_wg_wait<0>();BPB_R3(tb,1,0)
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],ta[j]);bpb_wg_wait<0>();BPB_R3(ta,2,0)
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],tb[j]);bpb_wg_wait<0>();BPB_R3(tb,3,0)
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],ta[j]);bpb_wg_wait<0>();
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],tb[j]);
#undef BPB_R3
bpb_arrive_if(empty0+8*st,lead);}bpb_bar_consumers();{const uint32_t a0=base+4*(2*(l&3)*RS+g*64+16*w+(l>>2));
#pragma unroll
for(int j=0;j<RT/8;++j)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int e=0;e<2;++e)bpb_sts(a0+4*((8*j+e)*RS+8*h),run[4*j+2*h+e]);}bpb_bar_consumers();constexpr int RQ=R/4;const int mt=min(p.m-rtk*RT,RT);const int ne=max(0,mt)*RQ;float*const ob=p.rout+(size_t)rtk*RT*256+rtt*R;if(ct==0)s_ticket=atomicAdd(p.rcnt+rq,1);bpb_bar_consumers();const int rid=rtt*2+rtk;const int rpar=*(volatile int*)(p.rcnt+1024+rid);float*const wsb=p.rws+(size_t)rpar*65536+(size_t)rtk*RT*256+rtt*R;const int tkt=s_ticket;if(tkt<p.rS-1){for(int e=ct;e<ne;e+=256){const int tok=e/RQ,rq4=e%RQ;const float4 v=bpb_lds4(base+4*(tok*RS+4*rq4));asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(wsb+tok*256+4*rq4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");}__threadfence();bpb_bar_consumers();if(ct==0)atomicAdd(p.rcnt+512+rq,1);float*const ws1=p.rws+(size_t)(rpar^1)*65536+(size_t)rtk*RT*256+rtt*R;const int t0=tkt*RT/(p.rS-1),t1=(tkt+1)*RT/(p.rS-1);for(int e=t0*RQ+ct;e<t1*RQ;e+=256){const int tok=e/RQ,rq4=e%RQ;asm volatile("st.global.v4.f32 [%0], {%1, %1, %1, %1};"::"l"(ws1+tok*256+4*rq4),"f"(0.f):"memory");}}else{if(ct==0){int d;do{asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(d):"l"(p.rcnt+512+rq):"memory");}while(d<p.rS-1);}bpb_bar_consumers();constexpr int NB=8;for(int e0=ct;e0<ne;e0+=256*NB){float4 u[NB];
#pragma unroll
for(int b=0;b<NB;++b){const int e=e0+256*b;if(e<ne){const int tok=e/RQ,rq4=e%RQ;asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(u[b].x),"=f"(u[b].y),"=f"(u[b].z),"=f"(u[b].w):"l"(wsb+tok*256+4*rq4));}}
#pragma unroll
for(int b=0;b<NB;++b){const int e=e0+256*b;if(e<ne){const int tok=e/RQ,rq4=e%RQ;float4 v=bpb_lds4(base+4*(tok*RS+4*rq4));v.x=__fadd_rn(v.x,u[b].x);v.y=__fadd_rn(v.y,u[b].y);v.z=__fadd_rn(v.z,u[b].z);v.w=__fadd_rn(v.w,u[b].w);asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(ob+tok*256+4*rq4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");}}}if(ct==0){p.rcnt[rq]=0;p.rcnt[512+rq]=0;p.rcnt[1024+rid]=rpar^1;}}return;}}if(wg==0){asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");if(threadIdx.x==0){{const int ck=p.ks&255,lim=p.nkb-p.am,nst=p.S-1;if(sp!=0){int*kctr=p.c4+tq;const uint8_t*srct=p.wp+(size_t)tt*p.nkb*WB;int i=0,c0=sp-1,c1=atomicAdd(kctr,1)+nst;while(c0*ck<lim){const int kbs=c0*ck,kbe=min(lim,kbs+ck);for(int kb=kbs;kb<kbe;++kb,++i){const int st=i%STAGES;if(i>=STAGES)bpb_wait(empty0+8*st,((i/STAGES)&1)^1);issue_x(i,kb);if(i>=npw)issue_w(i,srct+(size_t)kb*WB);}c0=c1;if(c1*ck<lim)c1=atomicAdd(kctr,1)+nst;}if(atomicAdd(p.c4+512+tq,1)==nst-1){p.c4[tq]=0;p.c4[512+tq]=0;}s_nst=i;const int st=i%STAGES;if(i>=STAGES)bpb_wait(empty0+8*st,((i/STAGES)&1)^1);bpb_arrive_if(full0+8*st,1);}else{for(int i=npre;i<nu;++i){if(i>=STAGES)bpb_wait(empty0+8*(i%STAGES),((i/STAGES)&1)^1);issue(i);}if(p.pdl&&p.trig==1)asm volatile("griddepcontrol.launch_dependents;":::"memory");const int par=*(volatile int*)(p.c4+1536+tq);int d;do{asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(d):"l"(p.c4+1024+tq):"memory");}while(d<nst);asm volatile("fence.proxy.async.global;":::"memory");const uint8_t*srcp=reinterpret_cast<const uint8_t*>(p.ws4+((size_t)par*ninst+tq)*NQ*1024);for(int c=0,i=nu;c<NQ/QPS;++c,++i){const int st=i%STAGES;if(i>=STAGES)bpb_wait(empty0+8*st,((i/STAGES)&1)^1);const uint32_t fb=full0+8*st;bpb_expect_tx(fb,QPS*4096);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(base+st*SB),"l"(srcp+(size_t)c*QPS*4096),"r"(QPS*4096),"r"(fb):"memory");}}}if(p.pdl&&!(p.trig==2||(p.trig==1&&sp==0)))asm volatile("griddepcontrol.launch_dependents;":::"memory");}return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");const int g=wg-1;const int t=threadIdx.x&127,w=t>>5,l=t&31;const int ct=threadIdx.x-128;const uint32_t lead=(t==0);float acc[RB][NA];
#pragma unroll
for(int rb=0;rb<RB;++rb)
#pragma unroll
for(int j=0;j<NA;++j)acc[rb][j]=0.f;auto mainloop=[&](int i0,int i1,uint32_t keep)->int{int i=i0;for(;i<i1;++i){const int st=i%STAGES;bpb_wait(full0+8*st,(i/STAGES)&1);if(i==*(volatile int*)&s_nst)break;const uint32_t sw=base+st*SB;const uint64_t da=bpb_desc(sw+g*RB*8192);const uint64_t db=bpb_desc(sw+WB);bpb_wg_fence();
#pragma unroll
for(int kk=0;kk<4;++kk)
#pragma unroll
for(int rb=0;rb<RB;++rb)bpb_mma<T>(acc[rb],da+rb*(8192>>4)+kk*2,db+kk*2,(uint32_t)(kk>0||i>i0||keep));bpb_wg_commit();bpb_wg_wait<1>();bpb_arrive_if(empty0+8*((i+STAGES-1)%STAGES),lead&(uint32_t)(i>i0));}return i;};const int mt=min(p.m-tk*T,T);bf16*const outb=p.out+(size_t)tk*T*p.n;const size_t n=p.n;{const int par=*(volatile int*)(p.c4+1536+tq);const size_t tsz=(size_t)NQ*1024;float*const buf=p.ws4+((size_t)par*ninst+tq)*tsz;if(sp!=0){mainloop(0,1<<30,1);bpb_wg_wait<0>();
#pragma unroll
for(int q=0;q<NQ;++q)asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(buf+(q*256+ct)*4),"f"(acc[0][4*q]),"f"(acc[0][4*q+1]),"f"(acc[0][4*q+2]),"f"(acc[0][4*q+3]):"memory");__threadfence();bpb_bar_consumers();if(ct==0)atomicAdd(p.c4+1024+tq,1);float*const buf1=p.ws4+((size_t)(par^1)*ninst+tq)*tsz;const int q0=(sp-1)*NQ/(p.S-1),q1=sp*NQ/(p.S-1);for(int q=q0;q<q1;++q)asm volatile("st.global.v4.f32 [%0], {%1, %1, %1, %1};"::"l"(buf1+(q*256+ct)*4),"f"(0.f):"memory");return;}mainloop(0,nu,1);bpb_wg_wait<0>();bpb_arrive_if(empty0+8*((nu+STAGES-1)%STAGES),lead&(uint32_t)(nu>0));
#pragma unroll
for(int c=0;c<NQ/QPS;++c){const int i=nu+c,st=i%STAGES;bpb_wait(full0+8*st,(i/STAGES)&1);const uint32_t sb=base+st*SB+ct*16;
#pragma unroll
for(int qq=0;qq<QPS;++qq){const float4 u=bpb_lds4(sb+qq*4096);float*a=&acc[0][4*(QPS*c+qq)];a[0]+=u.x;a[1]+=u.y;a[2]+=u.z;a[3]+=u.w;}asm volatile("bar.sync %0, 128;"::"r"(2+g):"memory");bpb_arrive_if(empty0+8*st,lead);}if(ct==0){p.c4[1024+tq]=0;p.c4[1536+tq]=par^1;}}bpb_wg_wait<0>();constexpr int J=T/8;bpb_bar_consumers();{const uint32_t a0=base+4*(2*(l&3)*RS+g*64*RB+16*w+(l>>2));
#pragma unroll
for(int rb=0;rb<RB;++rb)
#pragma unroll
for(int j=0;j<J;++j)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int e=0;e<2;++e)bpb_sts(a0+4*((8*j+e)*RS+rb*64+8*h),acc[rb][4*j+2*h+e]);}bpb_bar_consumers();constexpr int RQ=R/4;const int ne=mt*RQ;for(int e=ct;e<ne;e+=256){const int tok=e/RQ,rq=e%RQ;bpb_st_out4(outb+tok*n+tt*R+4*rq,bpb_lds4(base+4*(tok*RS+4*rq)));}}struct Bp64Params{const uint8_t*wp;bf16*out;u64*trace;int m,n,nkb,pdl,xb;int l2pf;const float*g2,*al,*be,*g3;float*so;float*gb;int hb;};
template<int T,int STAGES,int CL,int EP>
__global__ void __launch_bounds__(256,1)bpb_k64(const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap smap,const Bp64Params p){constexpr int WB=64*128;constexpr int XB=T*128;constexpr int SB=WB+XB;constexpr int NA=T/2;constexpr int RS=64+4;extern __shared__ __align__(1024)uint8_t bpb_dsm[];__shared__ __align__(8)uint64_t bars[2*STAGES+1];const uint32_t base=(bpb_smem(bpb_dsm)+1023u)&~1023u;const uint32_t full0=bpb_smem(bars),empty0=full0+8*STAGES,sbar=empty0+8*STAGES;const int tt=blockIdx.x;const uint8_t*src=p.wp+(size_t)tt*p.nkb*WB;const int nu=p.nkb;uint64_t pol=0;auto issue_w=[&](int i){const int st=i%STAGES;const uint32_t fb=full0+8*st;bpb_expect_tx(fb,WB+p.xb);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(base+st*SB),"l"(src+(size_t)i*WB),"r"(WB),"r"(fb),"l"(pol):"memory");};auto issue_x=[&](int i){const int st=i%STAGES;const uint32_t fb=full0+8*st;asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(base+st*SB+WB),"l"(&xmap),"r"(i*64),"r"(0),"r"(fb):"memory");};const int npre=min(STAGES,nu);if(threadIdx.x==0){asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");for(int s=0;s<STAGES;++s){bpb_mbar_init(full0+8*s,1);bpb_mbar_init(empty0+8*s,CL);}if(EP){bpb_mbar_init(sbar,1);asm volatile("prefetch.tensormap [%0];"::"l"(&smap):"memory");}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));if(!p.pdl){for(int i=0;i<npre;++i){issue_w(i);issue_x(i);}}else{for(int i=0;i<npre;++i)issue_w(i);for(int i=npre;i<min(nu,npre+p.l2pf);++i)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(src+(size_t)i*WB),"r"(WB):"memory");}}__shared__ __align__(16)float wsm[EP?4*64:1];if(EP&&threadIdx.x>=32&&threadIdx.x<96){const int k=(threadIdx.x-32)>>4,c=4*(threadIdx.x&15);const float*wk=k==0?p.g2:k==1?p.al:k==2?p.be:p.g3;*reinterpret_cast<float4*>(&wsm[k*64+c])=*reinterpret_cast<const float4*>(wk+tt*64+c);}__syncthreads();if(p.pdl)asm volatile("griddepcontrol.wait;":::"memory");const int wg=threadIdx.x>>7;uint32_t stg=base;if(EP){const int sa=nu%STAGES,sb2=(nu+1)%STAGES;int c=0;while(c==sa||c==sb2||c+1==sa||c+1==sb2)++c;stg=base+c*SB;}bool r0;if constexpr(EP!=0)r0=__all_sync(0xffffffffu,threadIdx.x<128);else r0=(wg==0);if(r0){if constexpr(EP!=0){if(__all_sync(0xffffffffu,threadIdx.x<32)){if(threadIdx.x==0&&p.pdl)for(int i=0;i<npre;++i)issue_x(i);__syncwarp();uint64_t polw;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(polw));int st=npre%STAGES,ph=(npre/STAGES)&1;const uint8_t*srci=src+(size_t)npre*WB;int kx=npre*64;for(int i=npre;i<nu;++i){bpb_wait(empty0+8*st,ph^1);__syncwarp();const uint32_t fb=full0+8*st,dst=base+st*SB;asm volatile("{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\n""@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n""@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%2], [%3], %4, [%0], %5;\n""@e cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%6], [%7, {%8, %9}], [%0];\n}"::"r"(fb),"r"(WB+p.xb),"r"(dst),"l"(srci),"r"(WB),"l"(polw),"r"(dst+WB),"l"(&xmap),"r"(kx),"r"(0):"memory");srci+=WB;kx+=64;if(++st==STAGES){st=0;ph^=1;}}__syncwarp();if(threadIdx.x==0){for(int i_=0;i_<0;++i_){}if(EP){bpb_expect_tx(sbar,2*p.hb*256);
#pragma unroll 1
for(int j=0;j<2;++j){const int i=nu+j;bpb_wait(empty0+8*(i%STAGES),((i/STAGES)&1)^1);asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(base+(i%STAGES)*SB),"l"(&smap),"r"(tt*64),"r"(j?p.m-p.hb:0),"r"(sbar):"memory");}}}}}else{if(threadIdx.x==0){if(p.pdl)for(int i=0;i<npre;++i)issue_x(i);for(int i=npre;i<nu;++i){bpb_wait(empty0+8*(i%STAGES),((i/STAGES)&1)^1);issue_w(i);issue_x(i);}if(EP){bpb_expect_tx(sbar,2*p.hb*256);
#pragma unroll 1
for(int j=0;j<2;++j){const int i=nu+j;bpb_wait(empty0+8*(i%STAGES),((i/STAGES)&1)^1);asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(base+(i%STAGES)*SB),"l"(&smap),"r"(tt*64),"r"(j?p.m-p.hb:0),"r"(sbar):"memory");}}if(p.pdl&&!EP)asm volatile("griddepcontrol.launch_dependents;":::"memory");}}if(!EP)return;__syncwarp();}else{const int t=threadIdx.x&127,w=t>>5,l=t&31;const uint32_t lead=(t==0);float acc[NA];
#pragma unroll
for(int j=0;j<NA;++j)acc[j]=0.f;if constexpr(EP!=0){const uint64_t dbase=bpb_desc(base);int st=0,ph=0,pv=STAGES-1;for(int i=0;i<nu;++i){bpb_wait(full0+8*st,ph);uint64_t dbs=dbase;asm volatile("":"+l"(dbs));const uint32_t ofs=(uint32_t)st*(SB>>4);const uint64_t da=dbs+ofs,db=dbs+ofs+(WB>>4);bpb_wg_fence();
#pragma unroll
for(int kk=0;kk<4;++kk)bpb_mma<T>(acc,da+kk*2,db+kk*2,1);bpb_wg_commit();bpb_wg_wait<1>();bpb_arrive_if(empty0+8*pv,lead&(uint32_t)(i>0));pv=st;if(++st==STAGES){st=0;ph^=1;}}}else{for(int i=0;i<nu;++i){const int st=i%STAGES;bpb_wait(full0+8*st,(i/STAGES)&1);const uint32_t sw=base+st*SB;const uint64_t da=bpb_desc(sw),db=bpb_desc(sw+WB);bpb_wg_fence();
#pragma unroll
for(int kk=0;kk<4;++kk)bpb_mma<T>(acc,da+kk*2,db+kk*2,1);bpb_wg_commit();bpb_wg_wait<1>();if(i>0){const uint32_t eb=empty0+8*((i+STAGES-1)%STAGES);bpb_arrive_if(eb,lead);}}}bpb_wg_wait<0>();asm volatile("bar.sync 1, 128;":::"memory");{const uint32_t a0=stg+4*(2*(l&3)*RS+16*w+(l>>2));
#pragma unroll
for(int j=0;j<T/8;++j)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int e=0;e<2;++e)bpb_sts(a0+4*((8*j+e)*RS+8*h),acc[4*j+2*h+e]);}if(!EP){asm volatile("bar.sync 1, 128;":::"memory");const int mt=min(p.m,T),ne=mt*16;bf16*const ob=p.out+tt*64;for(int e=t;e<ne;e+=128){const int tok=e>>4,q=e&15;bpb_st_out4(ob+(size_t)tok*p.n+4*q,bpb_lds4(base+4*(tok*RS+4*q)));}return;}}if constexpr(EP!=0){const int t=threadIdx.x,mt=p.m;constexpr int KT=T/64;__shared__ float2 rr[T];const int sa=nu%STAGES,sb2=(nu+1)%STAGES,lo=p.m-p.hb;auto s1a=[&](int tok)->uint32_t{return tok<p.hb?base+sa*SB+tok*256:base+sb2*SB+(tok-lo)*256;};__syncthreads();bpb_wait(sbar,0);__syncthreads();{const int g=t>>2,u=t&3,h=(g>>1)+32*(g&1),rot=g&1;
#pragma unroll 1
for(int k=0;k<KT;++k){const int tok=min(h+64*k,mt-1);const uint32_t sr=s1a(tok),ar=stg+4*tok*RS;float v[4]={0.f,0.f,0.f,0.f};
#pragma unroll 1
for(int j=0;j<4;++j){const int c=u+4*((j+rot)&3);const float4 G2=*reinterpret_cast<const float4*>(&wsm[4*c]),AL=*reinterpret_cast<const float4*>(&wsm[64+4*c]);const float4 BE=*reinterpret_cast<const float4*>(&wsm[128+4*c]);const float4 a4=bpb_lds4(ar+16*c),s4=bpb_lds4(sr+16*c);const float g2a[4]={G2.x,G2.y,G2.z,G2.w},ala[4]={AL.x,AL.y,AL.z,AL.w},bea[4]={BE.x,BE.y,BE.z,BE.w};const float ua[4]={a4.x,a4.y,a4.z,a4.w},sva[4]={s4.x,s4.y,s4.z,s4.w};
#pragma unroll
for(int i=0;i<4;++i){const float x=__bfloat162float(__float2bfloat16_rn(ua[i]))*g2a[i],A=ala[i]*sva[i],B=bea[i]*x;v[0]+=x*x;v[1]+=A*A;v[2]+=A*B;v[3]+=B*B;}}
#pragma unroll
for(int j=0;j<2;++j){const bool up=(u&2)!=0;const float snd=up?v[j]:v[j+2],kp=up?v[j+2]:v[j];v[j]=kp+__shfl_xor_sync(0xffffffffu,snd,2);}{const bool up=(u&1)!=0;const float snd=up?v[0]:v[1],kp=up?v[1]:v[0];v[0]=kp+__shfl_xor_sync(0xffffffffu,snd,1);}if(h+64*k<mt)asm volatile("red.global.add.f32 [%0], %1;"::"l"(p.gb+(size_t)tok*256+u),"f"(v[0]):"memory");}}asm volatile("fence.acq_rel.gpu;":::"memory");__syncthreads();if(t==0){unsigned*ctr=reinterpret_cast<unsigned*>(p.gb+128);asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(ctr):"memory");unsigned c;while(true){asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(c):"l"(ctr):"memory");if(c>=gridDim.x)break;__nanosleep(32);}}__syncthreads();if(t<T){float4 P;asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];":"=f"(P.x),"=f"(P.y),"=f"(P.z),"=f"(P.w):"l"(p.gb+(size_t)min(t,mt-1)*256):"memory");const float r=rsqrtf(P.x*(1.f/8192)+1e-8f);rr[t]=make_float2(r,rsqrtf((P.y+2.f*r*P.z+r*r*P.w)*(1.f/8192)+1e-5f));}__syncthreads();{const int q=t&15;const float4 G2=*reinterpret_cast<const float4*>(&wsm[4*q]),AL=*reinterpret_cast<const float4*>(&wsm[64+4*q]);const float4 BE=*reinterpret_cast<const float4*>(&wsm[128+4*q]),G3=*reinterpret_cast<const float4*>(&wsm[192+4*q]);const float g2a[4]={G2.x,G2.y,G2.z,G2.w},ala[4]={AL.x,AL.y,AL.z,AL.w},bea[4]={BE.x,BE.y,BE.z,BE.w};const float g3a[4]={G3.x,G3.y,G3.z,G3.w};float*const so=p.so+tt*64;bf16*const ob=p.out+tt*64;
#pragma unroll 2
for(int tok=t>>4;tok<mt;tok+=16){const float2 R=rr[tok];const float4 a4=bpb_lds4(stg+4*(tok*RS+4*q)),s4=bpb_lds4(s1a(tok)+16*q);const float ua[4]={a4.x,a4.y,a4.z,a4.w},sva[4]={s4.x,s4.y,s4.z,s4.w};float st[4],hv[4];
#pragma unroll
for(int i=0;i<4;++i){const float x=__bfloat162float(__float2bfloat16_rn(ua[i]))*g2a[i];st[i]=ala[i]*sva[i]+bea[i]*(x*R.x);hv[i]=st[i]*R.y*g3a[i];}*reinterpret_cast<float4*>(so+(size_t)tok*p.n+4*q)=make_float4(st[0],st[1],st[2],st[3]);bpb_st_out4(ob+(size_t)tok*p.n+4*q,make_float4(hv[0],hv[1],hv[2],hv[3]));}}}}
template<int T,int CL,int EP=0>
static void bpb_launch64(const CUtensorMap&map,const CUtensorMap&smap,const Bp64Params&p,int grid,cudaStream_t stream){
constexpr int SB=(64+T)*128;constexpr int STAGES=(200*1024)/SB;constexpr int EPI=T*68*4;constexpr int SMEM=(STAGES*SB>EPI?STAGES*SB:EPI)+1024;static_assert(SMEM<=227*1024,"smem");
auto kern=bpb_k64<T,STAGES,CL,EP>;
static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,(int)cudaSharedmemCarveoutMaxShared));init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=SMEM;cfg.stream=stream;cudaLaunchAttribute at[2];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=CL;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=at;cfg.numAttrs=p.pdl?2:1;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern,map,smap,p));}static PFN_cuTensorMapEncodeTiled_v12000 bpb_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&encode),12000,cudaEnableDefault,&q));TORCH_CHECK(q==cudaDriverEntryPointSuccess&&encode,"cuTensorMapEncodeTiled not available");}return encode;}
template<int T,int RB,int CL,int MODE>
static void bpb_launch(const CUtensorMap&map,const CUtensorMap&map2,const BpbParams&p,int grid,cudaStream_t stream){
constexpr int SB=(128*RB+T)*128;constexpr int STAGES=(200*1024)/SB;constexpr int RS=128*RB+4;constexpr int EPI=T*RS*4*(CL==2?3:2)/2;constexpr int SMEM=(STAGES*SB>EPI?STAGES*SB:EPI)+1024;static_assert(SMEM<=227*1024,"smem");
auto kern=bpb_kernel<T,RB,STAGES,CL,MODE>;
static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,(int)cudaSharedmemCarveoutMaxShared));init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(384);cfg.dynamicSmemBytes=SMEM;cfg.stream=stream;cudaLaunchAttribute at[2];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=CL;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=at;cfg.numAttrs=p.pdl?2:1;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern,map,map2,p));}static std::vector<torch::Tensor>bpb_impl(torch::Tensor x,torch::Tensor wp,torch::Tensor ws,torch::Tensor cnt,int64_t n,int64_t k,int64_t T,int64_t RB,int64_t mode,int64_t cl,int64_t S,int64_t ks,int64_t am,torch::Tensor trace,torch::Tensor ws4,torch::Tensor c4,const torch::Tensor*rw,const torch::Tensor*rws,const torch::Tensor*rcnt,int64_t rS,int64_t pdl,int64_t trig=0,const torch::Tensor*rout5=nullptr,int64_t nd=0,int64_t rkd=0){
TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.size(1)==k&&x.is_contiguous());
const int R=128*RB;TORCH_CHECK(n%R==0&&k%64==0&&n<=8192);const int m=x.size(0);const int ntok=(m+T-1)/T;TORCH_CHECK(m>=1&&m<=256&&(T==64||T==128||T==256));auto out=torch::empty({m,n},x.options());torch::Tensor rout;CUtensorMap map;const cuuint64_t dims[2]={(cuuint64_t)k,(cuuint64_t)m};const cuuint64_t strides[1]={(cuuint64_t)k*2};const int xrows=ntok==1?std::min<int>((int)T,(m+7)/8*8):(int)T;const cuuint32_t box[2]={64,(cuuint32_t)xrows};const cuuint32_t es[2]={1,1};const CUresult r=bpb_encode_fn()(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed");CUtensorMap map2=map;const int xrows2=m<=128?std::min(128,(m+7)/8*8):128;if(rw){const cuuint32_t box2[2]={64,(cuuint32_t)xrows2};const CUresult r2=bpb_encode_fn()(&map2,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box2,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r2==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed (router map)");}BpbParams p;p.xb=xrows*128;p.xb2=xrows2*128;p.wp=(const uint8_t*)wp.data_ptr();p.ws=ws.data_ptr<float>();p.cnt=cnt.data_ptr<int>();p.out=(bf16*)out.data_ptr();p.trace=trace.numel()?(u64*)trace.data_ptr():nullptr;p.ws4=nullptr;p.c4=nullptr;p.m=m;p.n=n;p.nkb=k/64;p.S=S;p.ks=ks;p.am=am;p.pdl=pdl==2?2:(pdl?1:0);p.trig=(int)trig;p.ntok=ntok;const int tiles=n/R;
TORCH_CHECK(S>=1&&S<=16&&tiles*ntok*S<=132&&tiles<=512);
TORCH_CHECK((mode==4||mode==5)&&cl==0&&S>2&&(ntok==1||!rw),"bpb: modes 4 (S > 2, cl 0) and 5 only");if(mode==4||mode==5){TORCH_CHECK(RB==1&&tiles*ntok<=512&&am>=1&&am<=p.nkb&&(S==1||(ks>=1&&am<p.nkb)));TORCH_CHECK(ws4.numel()>=(int64_t)(mode==5?3:2)*tiles*ntok*128*T&&c4.numel()>=2048,"bpb: mode 4 buffers");p.ws4=ws4.data_ptr<float>();p.c4=c4.data_ptr<int>();}p.cl=(int)cl;int grid=tiles*ntok*S;p.np=0;p.nd=0;p.rkd=0;p.rw=nullptr;p.rws=nullptr;p.rcnt=nullptr;p.rout=nullptr;p.rS=1;p.rntok=1;if(rw&&mode==5){TORCH_CHECK(T==256&&RB==1&&k==8192&&ntok==1&&cl==0&&(S==3||S==4),"bpb: mode 5 config");p.np=grid;p.rntok=(m+127)/128;const int ninst=2*p.rntok;const int U=2*ninst*p.nkb,ns=tiles*((int)S-1);TORCH_CHECK(nd==ninst&&rkd>=1&&rkd<p.nkb&&(2*ninst*(p.nkb-rkd))/ns+1<=p.nkb-rkd&&tiles<=64,"bpb: mode 5 router split");TORCH_CHECK(rw->numel()*2==(int64_t)256*8192*2*BPB_NPL&&rcnt->numel()>=4);rout=torch::empty({m,256},x.options().dtype(at::kFloat));p.nd=(int)nd;p.rkd=(int)rkd;p.rw=(const uint8_t*)rw->data_ptr();p.rcnt=rcnt->data_ptr<int>();p.rw5=(const uint8_t*)rws->data_ptr();p.rout=rout.data_ptr<float>();grid+=(int)nd;TORCH_CHECK(grid<=132,"bpb: fused grid must fit one wave (spin-waits need co-residency)");}else if(rw){TORCH_CHECK(mode==4&&(T==128||T==256)&&RB==1&&k==8192&&rS>=2&&rS<=64,"bpb: fused router config");p.np=grid;p.rS=rS;p.rntok=(m+127)/128;TORCH_CHECK(rw->numel()*2==(int64_t)256*8192*2*BPB_NPL&&rws->numel()>=2*256*256&&rcnt->numel()>=2048);rout=torch::empty({m,256},x.options().dtype(at::kFloat));p.rw=(const uint8_t*)rw->data_ptr();p.rws=rws->data_ptr<float>();p.rcnt=rcnt->data_ptr<int>();p.rout=rout.data_ptr<float>();grid+=2*p.rntok*rS;TORCH_CHECK(grid<=132,"bpb: fused grid must fit one wave (spin-waits need co-residency)");}cudaStream_t stream=at::cuda::getCurrentCUDAStream();if(mode==5){TORCH_CHECK(rw&&RB==1&&cl==0,"bpb: mode 5 is the fused path only");
bpb_launch<256,1,1,5>(map,map2,p,grid,stream);
return{out,rout};}TORCH_CHECK(mode==4&&RB==1&&cl==0,"bpb: unsupported config");if(T==128)bpb_launch<128,1,1,4>(map,map2,p,grid,stream);else if(T==256)bpb_launch<256,1,1,4>(map,map2,p,grid,stream);else TORCH_CHECK(false,"bpb: unsupported T");return{out,rout};}torch::Tensor bpb_run(torch::Tensor x,torch::Tensor wp,torch::Tensor ws,torch::Tensor cnt,int64_t n,int64_t k,int64_t T,int64_t RB,int64_t mode,int64_t cl,int64_t S,int64_t ks,int64_t am,torch::Tensor trace,torch::Tensor ws4,torch::Tensor c4,int64_t pdl,int64_t trig){return bpb_impl(x,wp,ws,cnt,n,k,T,RB,mode,cl,S,ks,am,trace,ws4,c4,nullptr,nullptr,nullptr,1,pdl,trig)[0];}std::vector<torch::Tensor>bpb_run_pr(torch::Tensor x,torch::Tensor wp,torch::Tensor ws,torch::Tensor cnt,int64_t n,int64_t k,int64_t S,int64_t ks,int64_t am,torch::Tensor trace,torch::Tensor ws4,torch::Tensor c4,torch::Tensor rw,torch::Tensor rws,torch::Tensor rcnt,int64_t rS,int64_t T,int64_t pdl){return bpb_impl(x,wp,ws,cnt,n,k,T,1,4,0,S,ks,am,trace,ws4,c4,&rw,&rws,&rcnt,rS,pdl);}std::vector<torch::Tensor>bpb_run_pr5(torch::Tensor x,torch::Tensor wp,torch::Tensor ws,torch::Tensor cnt,int64_t n,int64_t k,int64_t S,int64_t ks,int64_t am,torch::Tensor trace,torch::Tensor ws5,torch::Tensor c5,torch::Tensor rw,torch::Tensor rws5,torch::Tensor rcnt5,int64_t rkd,int64_t nd,int64_t T,int64_t pdl){return bpb_impl(x,wp,ws,cnt,n,k,T,1,5,0,S,ks,am,trace,ws5,c5,&rw,&rws5,&rcnt5,1,pdl,0,nullptr,nd,rkd);}torch::Tensor bpb_run64(torch::Tensor x,torch::Tensor wp,int64_t n,int64_t k,int64_t T,int64_t cl,int64_t pdl,torch::Tensor trace,int64_t l2pf){
TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.size(1)==k&&x.is_contiguous());
const int m=x.size(0);TORCH_CHECK(n%64==0&&k%64==0&&m>=1&&m<=T&&(T==128||T==256)&&cl==1);TORCH_CHECK(n/64<=132,"bpb64: one wave");auto out=torch::empty({m,n},x.options());CUtensorMap map;const cuuint64_t dims[2]={(cuuint64_t)k,(cuuint64_t)m};const cuuint64_t strides[1]={(cuuint64_t)k*2};const int xrows=std::min<int>((int)T,(m+7)/8*8);const cuuint32_t box[2]={64,(cuuint32_t)xrows};const cuuint32_t es[2]={1,1};const CUresult r=bpb_encode_fn()(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed");Bp64Params p;p.wp=(const uint8_t*)wp.data_ptr();p.out=(bf16*)out.data_ptr();p.trace=trace.numel()?(u64*)trace.data_ptr():nullptr;p.m=m;p.n=n;p.nkb=k/64;p.pdl=pdl?1:0;p.xb=xrows*128;p.l2pf=pdl?(int)l2pf:0;cudaStream_t stream=at::cuda::getCurrentCUDAStream();const int grid=n/64;
if(T==128)bpb_launch64<128,1>(map,map,p,grid,stream);
else bpb_launch64<256,1>(map,map,p,grid,stream);return out;}std::vector<torch::Tensor>bpb_run64b2(torch::Tensor x,torch::Tensor wp,int64_t n,int64_t k,int64_t T,int64_t pdl,torch::Tensor s1,torch::Tensor g2,torch::Tensor al,torch::Tensor be,torch::Tensor g3,torch::Tensor gb,torch::Tensor trace){
TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.size(1)==k&&x.is_contiguous());
const int m=x.size(0);TORCH_CHECK(n==8192&&k%64==0&&m>=2&&m<=T&&(T==128||T==256));TORCH_CHECK(s1.scalar_type()==at::kFloat&&s1.is_contiguous()&&s1.size(0)==m&&s1.size(1)==n);TORCH_CHECK(gb.scalar_type()==at::kFloat&&gb.is_contiguous()&&gb.numel()>=(int64_t)m*256);auto hid=torch::empty({m,n},x.options());auto s2=torch::empty({m,n},s1.options());CUtensorMap map,smap;{const cuuint64_t dims[2]={(cuuint64_t)k,(cuuint64_t)m};const cuuint64_t strides[1]={(cuuint64_t)k*2};const int xrows=std::min<int>((int)T,(m+7)/8*8);const cuuint32_t box[2]={64,(cuuint32_t)xrows};const cuuint32_t es[2]={1,1};TORCH_CHECK(bpb_encode_fn()(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS);}const int hb=(m+1)/2;{const cuuint64_t dims[2]={(cuuint64_t)n,(cuuint64_t)m};const cuuint64_t strides[1]={(cuuint64_t)n*4};const cuuint32_t box[2]={64,(cuuint32_t)hb};const cuuint32_t es[2]={1,1};TORCH_CHECK(bpb_encode_fn()(&smap,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,s1.data_ptr(),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS);}Bp64Params p;p.wp=(const uint8_t*)wp.data_ptr();p.out=(bf16*)hid.data_ptr();p.trace=trace.numel()?(u64*)trace.data_ptr():nullptr;p.m=m;p.n=n;p.nkb=k/64;p.pdl=pdl?1:0;p.xb=std::min<int>((int)T,(m+7)/8*8)*128;p.l2pf=0;p.g2=g2.data_ptr<float>();p.al=al.data_ptr<float>();p.be=be.data_ptr<float>();p.g3=g3.data_ptr<float>();p.so=s2.data_ptr<float>();p.gb=gb.data_ptr<float>();p.hb=hb;cudaStream_t stream=at::cuda::getCurrentCUDAStream();
if(T==128)bpb_launch64<128,1,1>(map,smap,p,n/64,stream);
else bpb_launch64<256,1,1>(map,smap,p,n/64,stream);
return{hid,s2};}
""".replace("@WGMMA@",_bpb_wgmma_src());_BPB_EXT=None;BPB_MIN_M=33;BPB_MAX_M=256;BPB_CFGS={(4096,8192,128):(128,4,0,4,4,42),(2304,8192,128):(128,4,0,6,2,28),};BPB_CFGS64={};BPB_L2PF=0;BPB_CFGS64_DL={(8192,4096,128):(1,),(8192,4096,256):(1,),(8192,1024,128):(1,0),(8192,1024,256):(1,0)};BPB_CFGS_DL={(2304,8192,128):(128,4,0,6,2,36,1)};BPB_TRACE=None;_BPB_EMPTY={}
def bpb_cfg(n,k,mb):return BPB_CFGS.get((n,k,mb))
def bpb_ext():
 global _BPB_EXT
 if _BPB_EXT is None:
  major,minor=_bpb_torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=_bpb_os.environ.get("TORCH_CUDA_ARCH_LIST");_bpb_os.environ["TORCH_CUDA_ARCH_LIST"]=arch;src=_BPB_CUDA
  try:tag=_bpb_hashlib.sha1((_BPB_CPP+src).encode()).hexdigest()[:10];_BPB_EXT=_bpb_load_inline(name=f"bpb_proj_{major}{minor}_{tag}",cpp_sources=_BPB_CPP,cuda_sources=src,functions=["bpb_run","bpb_run_pr","bpb_run64","bpb_run_pr5","bpb_run64b2"],extra_cuda_cflags=["-O3","-lineinfo","-Xptxas","-v"],verbose=False)
  finally:
   if saved is None:_bpb_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_bpb_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _BPB_EXT
def _bpb_pack_rows(w,R):n,k=w.shape;v=w.reshape(n//R,R,k//64,8,8).permute(0,2,1,3,4);r=_bpb_torch.arange(R,device=w.device);idx=_bpb_torch.arange(8,device=w.device)[None,:]^(r[:,None]&7);return v[:,:,r[:,None],idx,:].contiguous()
_BPB_SCRATCH={}
def _bpb_scratch(device):
 key=str(device)
 if key not in _BPB_SCRATCH:_BPB_SCRATCH[key]=(_bpb_torch.zeros(8<<20,dtype=_bpb_torch.float32,device=device),_bpb_torch.zeros(12288,dtype=_bpb_torch.int32,device=device));_BPB_EMPTY[key]=_bpb_torch.zeros(0,dtype=_bpb_torch.int64,device=device)
 return _BPB_SCRATCH[key]
def bpb_pack(w):
 bpb_ext();w=w.contiguous();n,k=w.shape;assert w.dtype==_bpb_torch.bfloat16 and n%128==0 and k%64==0 and n<=8192;d={"n":n,"k":k,"w":w,"wp":_bpb_pack_rows(w,128),"wp64":_bpb_pack_rows(w,64)};d["ws4"]={T:_bpb_torch.zeros(2*(n//128)*128*256,dtype=_bpb_torch.float32,device=w.device)for T in(64,128,256)};d["c4"]={T:_bpb_torch.zeros(2048,dtype=_bpb_torch.int32,device=w.device)for T in(64,128,256)}
 if(n,k)==(4096,8192):d["ws5"]={T:_bpb_torch.zeros(3*(n//128)*128*T,dtype=_bpb_torch.float32,device=w.device)for T in(128,256)};d["c5"]={T:_bpb_torch.zeros(2048,dtype=_bpb_torch.int32,device=w.device)for T in(128,256)}
 d["ws"],d["cnt"]=_bpb_scratch(w.device);d["empty"]=_BPB_EMPTY[str(w.device)];return d
def torch_isfinite_all(*ts):return all(bool(_bpb_torch.isfinite(t.float()).all())for t in ts)
def bpb_pack_router(w):
 bpb_ext();w=w.float().contiguous()
 if tuple(w.shape)!=(256,8192):return None
 hi=w.bfloat16();lo=(w-hi.float()).bfloat16()
 if not bool(torch_isfinite_all(hi,lo)):return None
 planes=[_bpb_pack_rows(lo.contiguous(),128),_bpb_pack_rows(hi.contiguous(),128)];rw=_bpb_torch.stack(planes,dim=2).contiguous();rw5=rw.view(2,128,2,2,64,8,8).permute(0,3,1,2,4,5,6).contiguous();return{"rw":rw,"rws":_bpb_torch.zeros(2*256*256,dtype=_bpb_torch.float32,device=w.device),"rcnt":_bpb_torch.zeros(2048,dtype=_bpb_torch.int32,device=w.device),"w":w,"rw5":rw5,"rcnt5":_bpb_torch.zeros(64,dtype=_bpb_torch.int32,device=w.device)}
BPB_PR_CFG=(3,4,56,16);BPB_PR_CFG256=(3,4,48,9);BPB_PR5={256:(4,2,40,24,4)}
def bpb_pooler_router(x,pw,pr,n=None,pdl=False):
 n=pw["n"]if n is None else n;m=x.shape[0]
 if BPB_MIN_M<=m<=256 and pr is not None and n==4096:
  T=128 if m<=128 else 256;tr=pw["empty"]if BPB_TRACE is None else BPB_TRACE;c5=BPB_PR5.get(T)
  if c5 is not None and"ws5"in pw:S,ks,am,rkd,nd=c5;out,rout=_BPB_EXT.bpb_run_pr5(x.contiguous(),pw["wp"],pw["ws"],pw["cnt"],n,pw["k"],S,ks,am,tr,pw["ws5"][T],pw["c5"][T],pr["rw"],pr["rw5"],pr["rcnt5"],rkd,nd,T,int(pdl));return out,rout
  S,ks,am,rS=BPB_PR_CFG if T==128 else BPB_PR_CFG256;out,logits=_BPB_EXT.bpb_run_pr(x.contiguous(),pw["wp"],pw["ws"],pw["cnt"],n,pw["k"],S,ks,am,tr,pw["ws4"][T],pw["c4"][T],pr["rw"],pr["rws"],pr["rcnt"],rS,T,int(pdl));return out,logits
 if pr is None:raise ValueError("bpb_pooler_router: router pack is None (split not exact); use the separate router path")
 return bpb_proj(x,pw,n),_bpb_torch.mm(x.float(),pr["w"].T)
def bpb_unpool_b2(y,pw,s1,g2,al,be,g3,gb,pdl=True):m=y.shape[0];T=128 if m<=128 else 256;tr=pw["empty"]if BPB_TRACE is None else BPB_TRACE;return tuple(_BPB_EXT.bpb_run64b2(y.contiguous(),pw["wp64"],pw["n"],pw["k"],T,int(pdl),s1,g2,al,be,g3,gb,tr))
def bpb_proj(x,pw,n=None,pdl=False,dl=False):
 n=pw["n"]if n is None else n;m=x.shape[0]
 if BPB_MIN_M<=m<=BPB_MAX_M and n%128==0:
  mb=128 if m<=128 else 256;c64=(BPB_CFGS64_DL if dl else BPB_CFGS64).get((n,pw["k"],mb))
  if c64 is not None and n//64<=132:tr=pw["empty"]if BPB_TRACE is None else BPB_TRACE;return _BPB_EXT.bpb_run64(x.contiguous(),pw["wp64"],n,pw["k"],mb,c64[0],int(pdl),tr,int(c64[1]if len(c64)>1 else BPB_L2PF))
  c=BPB_CFGS_DL.get((n,pw["k"],mb))if dl else None;c=c if c is not None else bpb_cfg(n,pw["k"],mb)
  if c is not None:T,mode,cl,S,ks,am=c[:6];trig=c[6]if len(c)>6 else 0;tr=pw["empty"]if BPB_TRACE is None else BPB_TRACE;return _BPB_EXT.bpb_run(x.contiguous(),pw["wp"],pw["ws"],pw["cnt"],n,pw["k"],T,1,mode,cl,S,ks,am,tr,pw["ws4"][T],pw["c4"][T],int(pdl),int(trig))
 return x@pw["w"][:n].T
import hashlib as _dlf_hashlib;import os as _dlf_os;import torch as _dlf_torch;from torch.utils.cpp_extension import load_inline as _dlf_load_inline;_DLF_CPP=r"""
#include <torch/extension.h>
void dlf_front_run(torch::Tensor og,torch::Tensor s,torch::Tensor ls,torch::Tensor wo,torch::Tensor wp,torch::Tensor sco,torch::Tensor scp,torch::Tensor pbo,torch::Tensor pbp,torch::Tensor al,torch::Tensor be,torch::Tensor g1,torch::Tensor gpre,torch::Tensor bias,torch::Tensor s1,torch::Tensor h,torch::Tensor xch,torch::Tensor flags,torch::Tensor ids,torch::Tensor lids,torch::Tensor tw,torch::Tensor x,int64_t pdl,torch::Tensor trace,int64_t exp,int64_t rch,int64_t rcl);void dlf_back_run(torch::Tensor y,torch::Tensor s1,torch::Tensor w,torch::Tensor sc,torch::Tensor pb,torch::Tensor g2,torch::Tensor al,torch::Tensor be,torch::Tensor g3,torch::Tensor s2,torch::Tensor out,torch::Tensor xch,torch::Tensor flags,int64_t pdl,torch::Tensor trace,int64_t exp);void dlf_probe_run(torch::Tensor w,int64_t ustride,int64_t nu,torch::Tensor pb,torch::Tensor out,int64_t mt,int64_t c0,int64_t comp,int64_t pool);
""";_DLF_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
#define DEV __device__ __forceinline__
#define F_NCTA 128
#define F_HID 8192
#define QD_S1 268435456.f
#define QD_I1 (1.f/268435456.f)
#define QD_S2 16777216.f
#define QD_I2 (1.f/16777216.f)
#define QD_LIM1 524288.f
#define QD_LIM2 32768.f
#define QD_TN1 (1.f/65536.f)
#define QD_TN2 (1.f/4096.f)
DEV void f_ce(u64&a,u64&b){const u64 x=a>b?a:b,y=a>b?b:a;a=x;b=y;}DEV void f_cep(u64&a,u64&b,float&x,float&y){const bool s=a>b;const u64 p=s?a:b,q=s?b:a;const float u=s?x:y,v=s?y:x;a=p;b=q;x=u;y=v;}DEV void f_sort8p(u64(&k)[8],float(&s)[8]){f_cep(k[0],k[1],s[0],s[1]);f_cep(k[2],k[3],s[2],s[3]);f_cep(k[4],k[5],s[4],s[5]);f_cep(k[6],k[7],s[6],s[7]);f_cep(k[0],k[2],s[0],s[2]);f_cep(k[1],k[3],s[1],s[3]);f_cep(k[4],k[6],s[4],s[6]);f_cep(k[5],k[7],s[5],s[7]);f_cep(k[1],k[2],s[1],s[2]);f_cep(k[5],k[6],s[5],s[6]);f_cep(k[0],k[4],s[0],s[4]);f_cep(k[1],k[5],s[1],s[5]);f_cep(k[2],k[6],s[2],s[6]);f_cep(k[3],k[7],s[3],s[7]);f_cep(k[2],k[4],s[2],s[4]);f_cep(k[3],k[5],s[3],s[5]);f_cep(k[1],k[2],s[1],s[2]);f_cep(k[3],k[4],s[3],s[4]);f_cep(k[5],k[6],s[5],s[6]);}DEV void f_sort8(u64(&k)[8]){f_ce(k[0],k[1]);f_ce(k[2],k[3]);f_ce(k[4],k[5]);f_ce(k[6],k[7]);f_ce(k[0],k[2]);f_ce(k[1],k[3]);f_ce(k[4],k[6]);f_ce(k[5],k[7]);f_ce(k[1],k[2]);f_ce(k[5],k[6]);f_ce(k[0],k[4]);f_ce(k[1],k[5]);f_ce(k[2],k[6]);f_ce(k[3],k[7]);f_ce(k[2],k[4]);f_ce(k[3],k[5]);f_ce(k[1],k[2]);f_ce(k[3],k[4]);f_ce(k[5],k[6]);}DEV uint32_t f_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV void f_mbar_init(uint32_t bar,int cnt){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(cnt));}DEV void f_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}DEV void f_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");}DEV bool f_try(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV void f_wait(uint32_t bar,uint32_t par){while(!f_try(bar,par)){}}DEV uint32_t f_mapa(uint32_t a,uint32_t rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(r):"r"(a),"r"(rank));return r;}DEV void f_wait_cl(uint32_t bar,uint32_t par){uint32_t ok=0;while(!ok)asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");}DEV void f_sta(uint32_t a,float v,uint32_t bar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"::"r"(a),"f"(v),"r"(bar):"memory");}DEV uint4 f_lds128(uint32_t a);DEV bool f_tst(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok!=0u;}DEV void f_rarrive_x(uint32_t a){asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];"::"r"(a):"memory");}DEV void f_rarrive(uint32_t a){asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"::"r"(a):"memory");}
DEV uint32_t f_mn2(uint32_t a,uint32_t b){uint32_t r;asm("min.u16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
DEV bool f_snbad(uint32_t dst,int bytes){uint32_t m=0xffffffffu;
#pragma unroll
for(int o=(threadIdx.x&31)*16;o<bytes;o+=512){const uint4 w=f_lds128(dst+o);m=f_mn2(m,f_mn2(f_mn2(~w.x,~w.y),f_mn2(~w.z,~w.w)));}return __any_sync(0xffffffffu,(m&0xffffu)==0u||(m>>16)==0u);}DEV uint4 f_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}DEV uint2 f_lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(a));return v;}DEV uint32_t f_lds16(uint32_t a){unsigned short v;asm volatile("ld.shared.u16 %0, [%1];":"=h"(v):"r"(a));return v;}DEV void f_mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}DEV uint32_t f_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(sel));return r;}DEV uint32_t f_fix(uint32_t v,uint32_t c38){uint32_t r;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(r):"r"(v),"n"(0x87FF87FF),"r"(c38));return r;}DEV uint32_t f_fixb(uint32_t v){uint32_t r;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(r):"r"(v),"n"(0x87878787),"r"(0x38383838u));return r;}
#ifdef DLFC_RAW
#define F_BLK 2048
__device__ __host__ constexpr bool F_COMP_(){return false;}
#define F_COMP F_COMP_()
#else
#define F_BLK 1536
__device__ __host__ constexpr bool F_COMP_(){return true;}
#define F_COMP F_COMP_()
#endif
DEV void f_bulk(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar,uint64_t pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");}DEV void f_tma3(uint32_t dst,const CUtensorMap*map,int c0,int c1,int c2,uint32_t bar){asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"::"r"(dst),"l"(map),"r"(c0),"r"(c1),"r"(c2),"r"(bar):"memory");}DEV void f_cpa16(void*dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(f_smem(dst)),"l"(src):"memory");}DEV void f_cpa_wait(){asm volatile("cp.async.wait_all;":::"memory");}DEV void f_cbar(){asm volatile("bar.sync 1, 256;":::"memory");}DEV float f_warp_sum(float v){
#pragma unroll
for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);return v;}DEV float f_ldcg(const float*p){float v;asm volatile("ld.global.cg.f32 %0, [%1];":"=f"(v):"l"(p):"memory");return v;}DEV float f_bf16r(float v){return __bfloat162float(__float2bfloat16_rn(v));}DEV float f_lo(uint32_t v){return __uint_as_float(v<<16);}DEV float f_hi(uint32_t v){return __uint_as_float(v&0xffff0000u);}DEV void f_put(u64*slot,float v,unsigned e){const u64 w=((u64)e<<32)|__float_as_uint(v);asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"::"l"(slot),"l"(w):"memory");}DEV u64 f_ld64(const u64*p){u64 v;asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");return v;}DEV unsigned f_ldacq(const unsigned*p){unsigned v;asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}DEV float f_lo32(u64 v){return __uint_as_float((unsigned)v);}DEV u64 f_now0(){u64 t;asm volatile("mov.u64 %0, %globaltimer;":"=l"(t));return t;}
#define XTR_T(k)do{}while(0)
#define XTR_P
#define XTR_A
#define XTR_N
#define XTR(k)do{}while(0)
DEV float f_gather128(const u64*row,unsigned e){const int lane=threadIdx.x&31;u64 a,b,c,d;while(true){a=f_ld64(row+lane);b=f_ld64(row+lane+32);c=f_ld64(row+lane+64);d=f_ld64(row+lane+96);const bool ok=(unsigned)(a>>32)==e&&(unsigned)(b>>32)==e&&(unsigned)(c>>32)==e&&(unsigned)(d>>32)==e;if(__all_sync(0xffffffffu,ok))break;}return f_warp_sum(((f_lo32(a)+f_lo32(b))+f_lo32(c))+f_lo32(d));}DEV u64 f_now(){u64 t;asm volatile("mov.u64 %0, %globaltimer;":"=l"(t));return t;}DEV void f_norms(const float*q,float*r_out,float*r2_out,int*fb_out){const float r=rsqrtf(q[0]*(1.f/F_HID)+1e-8f);const float pos=fmaf(r*r,q[3],q[1]);const float ss=fmaf(2.f*r,q[2],pos);*fb_out=!(ss>0.f)||pos>64.f*ss;*r_out=r;*r2_out=rsqrtf(fmaxf(ss,0.f)*(1.f/F_HID)+1e-5f);}DEV bool f_any(const int*fb,int T){int a=0;for(int t=0;t<T;++t)a|=fb[t];return a!=0;}__device__ __noinline__ void f_xch(const float*vals,int nv,u64*slots,unsigned e,float*sums,int idx,int n,bool put XTR_P){const int warp=threadIdx.x>>5,lane=threadIdx.x&31;if(put)for(int v=threadIdx.x;v<nv;v+=256)f_put(slots+v*F_NCTA+idx,vals[v],e);const int per=n>>5;const u64 ok_word=(u64)e<<32;if(lane==0){const u64*sp=slots+(nv-1)*F_NCTA;unsigned ns=32;while((unsigned)(f_ld64(sp)>>32)!=e){__nanosleep(ns);if(ns<32)ns<<=1;}if(warp==0)XTR(7);}__syncwarp();for(int v0=warp;v0<nv;v0+=64){u64 a[8][4];while(true){bool ok=true;
#pragma unroll
for(int u=0;u<8;++u){const int v=v0+8*u;
#pragma unroll
for(int j=0;j<4;++j)a[u][j]=(v<nv&&j<per)?f_ld64(slots+v*F_NCTA+lane+32*j):ok_word;}
#pragma unroll
for(int u=0;u<8;++u)
#pragma unroll
for(int j=0;j<4;++j)ok&=(unsigned)(a[u][j]>>32)==e;if(__all_sync(0xffffffffu,ok))break;__nanosleep(64);}
#pragma unroll
for(int u=0;u<8;++u){const int v=v0+8*u;const float w=f_warp_sum(((f_lo32(a[u][0])+f_lo32(a[u][1]))+f_lo32(a[u][2]))+f_lo32(a[u][3]));if(lane==0&&v<nv)sums[v]=w;}}f_cbar();}__device__ __noinline__ void s7_xch(const float*vals,int nv,u64*slots,unsigned e,float*sums,int idx,int n,bool put XTR_P){const int warp=threadIdx.x>>5,lane=threadIdx.x&31;if(put)for(int v=threadIdx.x;v<nv;v+=256)f_put(slots+v*F_NCTA+idx,vals[v],e);const int per=n>>5;const u64 ok_word=(u64)e<<32;if(lane==0){const u64*sp=slots+(nv-1)*F_NCTA;unsigned ns=32;while((unsigned)(f_ld64(sp)>>32)!=e){__nanosleep(ns);if(ns<32)ns<<=1;}if(warp==0)XTR(7);}__syncwarp();for(int v0=warp;v0<nv;v0+=64){u64 a[8][4];while(true){bool ok=true;
#pragma unroll
for(int u=0;u<8;++u){const int v=v0+8*u;
#pragma unroll
for(int j=0;j<4;++j)a[u][j]=(v<nv&&j<per)?f_ld64(slots+v*F_NCTA+lane+32*j):ok_word;}
#pragma unroll
for(int u=0;u<8;++u)
#pragma unroll
for(int j=0;j<4;++j)ok&=(unsigned)(a[u][j]>>32)==e;if(__all_sync(0xffffffffu,ok))break;__nanosleep(64);}
#pragma unroll
for(int u=0;u<8;++u){const int v=v0+8*u;const float w=f_warp_sum(((f_lo32(a[u][0])+f_lo32(a[u][1]))+f_lo32(a[u][2]))+f_lo32(a[u][3]));if(lane==0&&v<nv)sums[v]=w;}}f_cbar();}
#define FXS_OFF (F_XACC+4*264)
__device__ __noinline__ bool f_xa(const float*vals,int nv,u64*acc,unsigned e,float*sums,int idx,int n,int force){const int tid=threadIdx.x;u64*xa=acc+(e&1u)*264;const u64 cnt=(u64)n;int ov=0;float sv=0.f;if(tid<nv){const float v=vals[tid];u64 wa=1ull<<56;if(fabsf(v)<QD_LIM2&&!force&&!(n==64&&(tid&3)<2&&v!=0.f&&fabsf(v)<QD_TN2)){wa+=(1ull<<40)+(u64)__float2ll_rn(v*QD_S2);}else{wa+=(1ull<<48)+(1ull<<40);}asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"::"l"(xa+tid),"l"(wa):"memory");u64 a;while(true){a=f_ld64(xa+tid);if((a>>56)==cnt)break;__nanosleep(32);}sv=(float)((long long)(a&((1ull<<48)-1))-((long long)n<<40))*QD_I2;ov=((a>>48)&255ull)!=0ull;}uint32_t anyb;asm volatile("{\n.reg .pred p, q;\nsetp.ne.s32 q, %1, 0;\nbar.red.or.pred p, 1, 256, q;\nselp.u32 %0, 1, 0, p;\n}":"=r"(anyb):"r"(ov):"memory");if(anyb)return true;if(tid<nv)sums[tid]=sv;f_cbar();return false;}
#define S7_LIN 1
#define S7_LIN8 0
#define F_XACC (8*32*128+256)
__device__ __noinline__ void f_xch2(const float*vals,int nv,u64*slots,u64*finals,unsigned e,float*sums,int idx,int n XTR_P){const int warp=threadIdx.x>>5,lane=threadIdx.x&31;for(int v=threadIdx.x;v<nv;v+=256)f_put(slots+v*F_NCTA+idx,vals[v],e);const int per=n>>5;for(int v=idx+warp*n;v<nv;v+=8*n){const u64*row=slots+v*F_NCTA;u64 a[4];while(true){
#pragma unroll
for(int j=0;j<4;++j)a[j]=j<per?f_ld64(row+lane+32*j):((u64)e<<32);bool ok=true;
#pragma unroll
for(int j=0;j<4;++j)ok&=(unsigned)(a[j]>>32)==e;if(__all_sync(0xffffffffu,ok))break;__nanosleep(64);}const float w=f_warp_sum(((f_lo32(a[0])+f_lo32(a[1]))+f_lo32(a[2]))+f_lo32(a[3]));if(lane==0)f_put(finals+v,w,e);if(lane==0&&warp==0)XTR(4);}if(warp==0&&lane==0)XTR(7);for(int v0=warp*32;v0<nv;v0+=256){const int v=v0+lane;u64 x;while(true){x=v<nv?f_ld64(finals+v):((u64)e<<32);if(__all_sync(0xffffffffu,(unsigned)(x>>32)==e))break;__nanosleep(32);}if(v<nv)sums[v]=f_lo32(x);}f_cbar();}
#define PB_WORDS 768
struct Patch{uint32_t k,idx;uint4 m;};DEV uint32_t f_lds32(uint32_t a){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];":"=r"(v):"r"(a));return v;}DEV void f_pload(Patch&pt,uint32_t pb,uint32_t idx){pt.idx=idx;pt.k=f_lds32(pb+512+idx*4);pt.m=f_lds128(pb+1024+idx*16);}DEV void f_pstart(Patch&pt,uint32_t pb){f_pload(pt,pb,f_lds16(pb+(threadIdx.x&255)*2));}
#define F_PWAIT()do{asm volatile("cp.async.wait_group 0;":::"memory");f_cbar();}while(0)
template<int MT>
DEV void f_bld(uint4(&w)[3],uint4(&b)[2][MT],uint32_t wa,uint32_t xa0,uint32_t xa1){w[0]=f_lds128(wa);w[1]=f_lds128(wa+512);w[2]=f_lds128(wa+1024);
#pragma unroll
for(int s=0;s<2;++s)
#pragma unroll
for(int t=0;t<MT;++t)b[s][t]=f_lds128((s?xa1:xa0)+t*1024);}DEV void f_bdec(uint32_t(&a)[4][4],const uint4(&w)[3],uint32_t u,Patch&pt,uint32_t pb){const uint32_t c38=0x38003800u;const uint4 L0=w[0],L1=w[1],Hv=w[2];
#pragma unroll
for(int f=0;f<4;++f){const uint4 L=(f>>1)?L1:L0;const uint32_t H=f==0?Hv.x:f==1?Hv.y:f==2?Hv.z:Hv.w;const uint32_t Lp0=(f&1)?L.z:L.x,Lp1=(f&1)?L.w:L.y;const uint32_t Hf=f_fixb(H),H4f=f_fixb(__funnelshift_r(H,H,4));a[f][0]=f_prmt(Lp0,Hf,0x7150);a[f][1]=f_prmt(Lp0,H4f,0x7352);a[f][2]=f_prmt(Lp1,Hf,0x6140);a[f][3]=f_prmt(Lp1,H4f,0x6342);}bool hit=(pt.k>>2)==u;if(__any_sync(0xffffffffu,hit)){do{if(hit){const uint32_t f=pt.k&3;
#pragma unroll
for(int g=0;g<4;++g)if(f==g){a[g][0]^=pt.m.x;a[g][1]^=pt.m.y;a[g][2]^=pt.m.z;a[g][3]^=pt.m.w;}f_pload(pt,pb,pt.idx+1);hit=(pt.k>>2)==u;}}while(__any_sync(0xffffffffu,hit));}}
template<int MT>
DEV void f_bmma(float(&acc)[MT][4],const uint32_t(&a)[4][4],const uint4(&b)[2][MT],const uint4(&w)[3],uint32_t&dep){
#pragma unroll
for(int s=0;s<2;++s){
#pragma unroll
for(int j=0;j<2;++j){const int f=s*2+j;
#pragma unroll
for(int t=0;t<MT;++t)f_mma(acc[t],a[f][0],a[f][1],a[f][2],a[f][3],j?b[s][t].z:b[s][t].x,j?b[s][t].w:b[s][t].y);}
#pragma unroll
for(int t=0;t<MT;++t)dep^=b[s][t].x;}dep^=w[0].x^w[1].x^w[2].x;}template<int MT,bool C=F_COMP>DEV void f_block(float(&acc)[MT][4],uint32_t wa,uint32_t xa0,uint32_t xa1,uint32_t&dep,uint32_t u,Patch&pt,uint32_t pb){if constexpr(!C){
#pragma unroll
for(int s=0;s<2;++s){const uint4 a0=f_lds128(wa+(2*s)*512),a1=f_lds128(wa+(2*s+1)*512);uint4 b[MT];
#pragma unroll
for(int t=0;t<MT;++t)b[t]=f_lds128((s?xa1:xa0)+t*1024);
#pragma unroll
for(int t=0;t<MT;++t){f_mma(acc[t],a0.x,a0.y,a0.z,a0.w,b[t].x,b[t].y);f_mma(acc[t],a1.x,a1.y,a1.z,a1.w,b[t].z,b[t].w);dep^=b[t].x;}dep^=a0.x^a1.x;}}else{uint4 w[3],b[2][MT];uint32_t a[4][4];f_bld<MT>(w,b,wa,xa0,xa1);f_bdec(a,w,u,pt,pb);f_bmma<MT>(acc,a,b,w,dep);}}DEV void f_pbldw(uint4(&L)[2],uint2(&H2)[2],uint32_t wa,int s){
#pragma unroll
for(int rt=0;rt<2;++rt){L[rt]=f_lds128(wa+rt*1536+s*512);H2[rt]=f_lds64(wa+rt*1536+1024+s*8);}}DEV void f_pbdec(uint32_t(&a)[4][4],const uint4(&Lr)[2],const uint2(&H2r)[2],uint32_t u,Patch&pt,uint32_t pb,uint32_t&dep){const uint32_t c38=0x38003800u;
#pragma unroll
for(int rt=0;rt<2;++rt){const uint4 L=Lr[rt];const uint2 H2=H2r[rt];
#pragma unroll
for(int j=0;j<2;++j){const uint32_t H=j?H2.y:H2.x;const uint32_t Lp0=j?L.z:L.x,Lp1=j?L.w:L.y;const uint32_t Hf=f_fixb(H),H4f=f_fixb(__funnelshift_r(H,H,4));a[rt*2+j][0]=f_prmt(Lp0,Hf,0x7150);a[rt*2+j][1]=f_prmt(Lp0,H4f,0x7352);a[rt*2+j][2]=f_prmt(Lp1,Hf,0x6140);a[rt*2+j][3]=f_prmt(Lp1,H4f,0x6342);}dep^=L.x^H2.x;}bool hit=(pt.k>>2)==u;if(__any_sync(0xffffffffu,hit)){do{if(hit){const uint32_t f=pt.k&3;
#pragma unroll
for(int g=0;g<4;++g)if(f==g){a[g][0]^=pt.m.x;a[g][1]^=pt.m.y;a[g][2]^=pt.m.z;a[g][3]^=pt.m.w;}f_pload(pt,pb,pt.idx+1);hit=(pt.k>>2)==u;}}while(__any_sync(0xffffffffu,hit));}}DEV void f_pbdec_s(uint32_t(&a)[4][4],const uint4(&Lr)[2],const uint2(&H2r)[2],uint32_t u,Patch&pt,uint32_t pb,uint32_t&dep){while((pt.k>>2)<u)f_pload(pt,pb,pt.idx+1);f_pbdec(a,Lr,H2r,u,pt,pb,dep);}
template<int MT>
DEV void f_pbmma(float(&acc)[2][MT][4],const uint32_t(&a)[4][4],const uint4(&b)[MT],uint32_t&dep){
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int j=0;j<2;++j)
#pragma unroll
for(int t=0;t<MT;++t)f_mma(acc[rt][t],a[rt*2+j][0],a[rt*2+j][1],a[rt*2+j][2],a[rt*2+j][3],j?b[t].z:b[t].x,j?b[t].w:b[t].y);
#pragma unroll
for(int t=0;t<MT;++t)dep^=b[t].x;}DEV void f_pbdec5(uint32_t(&a)[4][4],uint32_t(&rr)[4],const uint4(&Lr)[2],const uint2(&H2r)[2],uint32_t u,Patch&pt,uint32_t pb,uint32_t&dep){
#pragma unroll
for(int rt=0;rt<2;++rt){const uint4 L=Lr[rt];const uint2 H2=H2r[rt];
#pragma unroll
for(int j=0;j<2;++j){const uint32_t H=j?H2.y:H2.x;const uint32_t Lp0=j?L.z:L.x,Lp1=j?L.w:L.y;const uint32_t Hf=f_fixb(H),H4f=f_fixb(__funnelshift_r(H,H,4));a[rt*2+j][0]=f_prmt(Lp0,Hf,0x7150);a[rt*2+j][1]=f_prmt(Lp0,H4f,0x7352);a[rt*2+j][2]=f_prmt(Lp1,Hf,0x6140);a[rt*2+j][3]=f_prmt(Lp1,H4f,0x6342);}dep^=L.x^H2.x;}bool hit=(pt.k>>3)==u;if(__any_sync(0xffffffffu,hit)){do{if(hit){const uint32_t f=pt.k&7;
#pragma unroll
for(int g=0;g<4;++g)if(f==g){a[g][0]^=pt.m.x;a[g][1]^=pt.m.y;a[g][2]^=pt.m.z;a[g][3]^=pt.m.w;}if(f==4){rr[0]^=pt.m.x;rr[1]^=pt.m.y;rr[2]^=pt.m.z;rr[3]^=pt.m.w;}f_pload(pt,pb,pt.idx+1);hit=(pt.k>>3)==u;}}while(__any_sync(0xffffffffu,hit));}}template<int MT,bool C=F_COMP>DEV void f_pblock(float(&acc)[2][MT][4],uint32_t wa,int s,uint32_t xa,uint4(&b)[MT],uint32_t&dep,uint32_t u,Patch&pt,uint32_t pb){constexpr int BLK=C?1536:2048;
#pragma unroll
for(int t=0;t<MT;++t)b[t]=f_lds128(xa+t*1024);uint32_t a[4][4];if constexpr(!C){
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int j=0;j<2;++j){const uint4 v=f_lds128(wa+rt*BLK+(2*s+j)*512);a[rt*2+j][0]=v.x;a[rt*2+j][1]=v.y;a[rt*2+j][2]=v.z;a[rt*2+j][3]=v.w;dep^=v.x;}}else{uint4 L[2];uint2 H2[2];f_pbldw(L,H2,wa,s);f_pbdec(a,L,H2,u,pt,pb,dep);}f_pbmma<MT>(acc,a,b,dep);}__device__ __forceinline__ int f_bor(int v){uint32_t r;asm volatile("{\n.reg .pred p, q;\nsetp.ne.s32 q, %1, 0;\nbar.red.or.pred p, 1, 256, q;\nselp.u32 %0, 1, 0, p;\n}":"=r"(r):"r"(v):"memory");return(int)r;}__device__ __noinline__ void f_fbfix(const float*AL,const float*SB,const float*BE,const float*AB,const float*RS,float*RS2,const int*FB,float*VALS,float*SUMS,int T,u64*slots,unsigned E,int ai,unsigned*flags){const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;for(int t=warp;t<T;t+=8){float q=0.f;
#pragma unroll
for(int c=lane;c<128;c+=32){const float v=AL[c]*SB[t*128+c]+BE[c]*(AB[t*128+c]*RS[t]);q=fmaf(v,v,q);}q=f_warp_sum(q);if(lane==0)VALS[t]=q;}f_cbar();f_xch(VALS,T,slots,E,SUMS,ai,64,true XTR_N);if(tid<T&&FB[tid])RS2[tid]=rsqrtf(fmaxf(SUMS[tid],0.f)*(1.f/F_HID)+1e-5f);if(tid==0&&ai==0)atomicAdd(flags+200,1u);f_cbar();}DEV void f_hgrp(const float*AB,const float*SB,const float*AL,const float*BE,int t,int c0,float r,float(&v)[4]){const int e0=t*128+c0;const float4 a=*reinterpret_cast<const float4*>(AB+e0),x=*reinterpret_cast<const float4*>(SB+e0);const float4 al=*reinterpret_cast<const float4*>(AL+c0),be=*reinterpret_cast<const float4*>(BE+c0);v[0]=__fmaf_rn(al.x,x.x,__fmul_rn(be.x,__fmul_rn(a.x,r)));v[1]=__fmaf_rn(al.y,x.y,__fmul_rn(be.y,__fmul_rn(a.y,r)));v[2]=__fmaf_rn(al.z,x.z,__fmul_rn(be.z,__fmul_rn(a.z,r)));v[3]=__fmaf_rn(al.w,x.w,__fmul_rn(be.w,__fmul_rn(a.w,r)));}DEV uint32_t f_pk2(float a,float b){const bf162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<const uint32_t*>(&h);}struct FrontParams{uint32_t rch;uint32_t rcl;const uint8_t*wo;const uint8_t*wp;const float*sco;const float*scp;const int*pbo;const int*pbp;const float*s;const float*al;const float*be;const float*g1;const float*gpre;const float*bias;const int*ls;float*s1;bf16*h;u64*xch;unsigned*flags;int*ids;int*lids;float*tw;bf16*x;int T;uint32_t zero;u64*trace;int exp;u64 code;uint32_t code_slice;};
#define F_TR(k)do{}while(0)
constexpr int F_OU=8*F_BLK;constexpr int F_RW=8*F_BLK;constexpr int F_WSLOT=8*F_BLK+(F_COMP?1536:2048);
template<int MT>struct FCfg;
#ifdef DLFC_RAW
template<>struct FCfg<1>{static constexpr int S=9,XR=8,H=1;};template<>struct FCfg<2>{static constexpr int S=8,XR=4,H=1;};template<>struct FCfg<4>{static constexpr int S=6,XR=8,H=1;};
#else
#define F_S1 10
#define F_S2 8
#define F_H1 1
#define F_H2 1
template<>struct FCfg<1>{static constexpr int S=F_S1,H=F_H1,XR=(F_S1+F_H1-1)/F_H1;};template<>struct FCfg<2>{static constexpr int S=F_S2,H=F_H2,XR=(F_S2+F_H2-1)/F_H2;};template<>struct FCfg<4>{static constexpr int S=8,XR=8,H=1;};
#endif
constexpr int F_RECV=4352+128;
template<int MT>constexpr int f_smem_bytes(){return 1024+FCfg<MT>::S*F_WSLOT+FCfg<MT>::XR*FCfg<MT>::H*MT*2048+MT*8192+4864+2*PB_WORDS*4+F_RECV;}
constexpr int F_THREADS=352;template<int MT,bool LN,int TC>__global__ void __launch_bounds__(F_THREADS,1)dlfc_front_kernel(const __grid_constant__ CUtensorMap omap,const __grid_constant__ CUtensorMap hmap,const FrontParams p){constexpr int S=FCfg<MT>::S,XR=FCfg<MT>::XR,HX=FCfg<MT>::H;constexpr int XU=MT*2048;constexpr int XSLOT=HX*XU;constexpr int NOU=8,NP=32,NOX=8/HX;constexpr int NOXT=NOX;constexpr int NC=(S<NOU?S:NOU)-2;constexpr bool SNL_=LN&&MT==1;constexpr int JS=2;constexpr int TT=8*MT;constexpr int KP=128/TT;constexpr int KL=256/KP;extern __shared__ __align__(1024)uint8_t dsm[];__shared__ __align__(8)uint64_t bars[2*S+3*XR+7+(SNL_?1:0)];__shared__ unsigned s_epoch;__shared__ unsigned s_lep;__shared__ volatile int s_ksafe;const uint32_t sbase=f_smem(dsm);const uint32_t base=(sbase+1023u)&~1023u;uint8_t*gbase=dsm+(base-sbase);const uint32_t wr0=base,xr0=base+S*F_WSLOT;float*AB=reinterpret_cast<float*>(gbase+S*F_WSLOT+XR*XSLOT);float*SB=AB+TT*128;float*AL=SB+TT*128;float*BE=AL+128;float*G1=BE+128;float*GP=G1+128;float*SCO=GP+32;float*SCP=SCO+128;float*RS=SCP+32;float*LR=RS+32;float*VALS=LR+256;float*SUMS=VALS+128;float*RS2=SUMS+128;int*FB=reinterpret_cast<int*>(RS2+32);int*PBO=FB+32;int*PBP=PBO+PB_WORDS;float4*RECV=reinterpret_cast<float4*>(PBP+PB_WORDS);float4*red=reinterpret_cast<float4*>(gbase+S*F_WSLOT);const uint32_t wfull=f_smem(bars),wempty=wfull+8*S,xfull=wempty+8*S,xempty=xfull+8*XR;const uint32_t eready=xempty+8*XR,bready=eready+8,pready=bready+8,qready=pready+8;const uint32_t nready=qready+8;const uint32_t oready=nready+8;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int cta=blockIdx.x,T=TC?TC:p.T;const bool isA=(cta&1)==0;const int rk=cta&1;const int ai=cta>>1;constexpr bool lin=LN;constexpr bool SNL=LN&&MT==1;u64*const xlog=p.xch+5*32*F_NCTA;if(tid<PB_WORDS/4){f_cpa16(PBO+tid*4,p.pbo+(size_t)cta*PB_WORDS+tid*4);f_cpa16(PBP+tid*4,p.pbp+(size_t)cta*PB_WORDS+tid*4);}asm volatile("cp.async.commit_group;":::"memory");if(tid==0){for(int i=0;i<S;++i){f_mbar_init(wfull+8*i,1);f_mbar_init(wempty+8*i,256);}for(int i=0;i<XR;++i){f_mbar_init(xfull+8*i,1);f_mbar_init(xempty+8*i,256);}f_mbar_init(eready,1);s_ksafe=1<<20;f_mbar_init(bready,1);f_mbar_init(pready,1);f_mbar_init(qready,1);f_mbar_init(nready,1);f_mbar_init(oready,1);for(int i=0;i<=XR;++i)f_mbar_init(oready+8+8*i,1);if constexpr(SNL_)f_mbar_init(oready+16+8*XR,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");if(isA)f_expect_tx(bready,2048*MT);f_expect_tx(pready,2*MT*32*16+2*8*MT*4);f_expect_tx(qready,128);}if(tid==32*8){if(p.code)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.code+(u64)cta*p.code_slice),"r"(p.code_slice):"memory");asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(reinterpret_cast<const char*>(p.xch)+cta*2064),"r"(2064):"memory");if(cta==0)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.flags),"r"(1024):"memory");if(cta==1)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.xch+F_XACC),"r"(4*264*8):"memory");}__syncthreads();asm volatile("barrier.cluster.arrive.relaxed;":::"memory");if(tid==0)F_TR(0);if(__all_sync(0xffffffffu,warp==8)){if(lane==0){if constexpr(MT==1)f_wait(wfull+8*(NC-1),0);uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));const uint8_t*srco=p.wo+((size_t)cta*NOU+NC)*F_OU,*srcp=p.wp+(size_t)cta*NP*F_WSLOT;uint32_t f0=wfull,d0=wr0;int st=NC%S,ph=(NC/S)&1;asm volatile("":"+l"(srco),"+l"(srcp),"+r"(f0),"+r"(d0));for(int i=NC;i<NOU;++i){const uint32_t fb=f0+8*st;if(i>=S)f_wait(fb+8*S,ph^1);f_expect_tx(fb,F_OU);f_bulk(d0+st*F_WSLOT,srco,F_OU,fb,pol);srco+=F_OU;if(++st==S){st=0;ph^=1;}}if(tid==32*8)F_TR(11);constexpr int NHX=LN?7:NP;constexpr int PK=S<4?S:4,PI0=NOU;int plu=PI0;
#define PLX_CAP(i)do{if((i)>=PI0){while((i)-plu>=PK){if(f_try(wfull+8*(plu%S),(plu/S)&1))plu++;}}}while(0)
for(int i=NOU;i<NOU+NHX;++i){const uint32_t fb=f0+8*st;if(i>=S)f_wait(fb+8*S,ph^1);PLX_CAP(i);f_expect_tx(fb,F_WSLOT);f_bulk(d0+st*F_WSLOT,srcp,F_WSLOT,fb,pol);srcp+=F_WSLOT;if(++st==S){st=0;ph^=1;}}if constexpr(LN){if(isA)f_wait((oready+8+8*XR),0);else if constexpr(SNL_)f_wait(oready+16+8*XR,0);}for(int i=NOU+NHX;i<NOU+NP;++i){const uint32_t fb=f0+8*st;if(i>=S)f_wait(fb+8*S,ph^1);PLX_CAP(i);f_expect_tx(fb,F_WSLOT);f_bulk(d0+st*F_WSLOT,srcp,F_WSLOT,fb,pol);srcp+=F_WSLOT;if(++st==S){st=0;ph^=1;}}F_TR(12);}if constexpr(!LN){if(isA&&lane==2){while(!f_try(eready,0))__nanosleep(128);const unsigned E8=s_epoch;while(!f_try((oready+8+8*XR),0))__nanosleep(128);asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(reinterpret_cast<unsigned*>(p.xch+FXS_OFF)+(E8&1u)):"memory");}}return;}if(__all_sync(0xffffffffu,warp==9)){if(lane==0){if(!((TC?0:p.exp)&32))asm volatile("griddepcontrol.wait;":::"memory");F_TR(13);const CUtensorMap*xm=&omap;uint32_t f0=xfull,d0=xr0,kc=0;int st=0,ph=0;asm volatile("":"+l"(xm),"+r"(f0),"+r"(d0),"+r"(kc));for(int k=0;k<NOX;++k){const uint32_t fb=f0+8*st;if(k>=XR)f_wait(fb+8*XR,ph^1);f_expect_tx(fb,XSLOT);f_tma3(d0+st*XSLOT,xm,0,0,kc,fb);kc+=2*HX;if(++st==XR){st=0;ph^=1;}}}__syncwarp();f_wait(eready,0);const unsigned E=s_epoch;static_assert(HX==1,"SN needs HX 1");if constexpr(!LN||SNL){if(lane==0){f_wait(oready,0);if(!SNL||isA)f_wait((oready+8+8*XR),0);const int hrow=SNL?(int)(s_lep&1u)*8:(int)(E&1u)*32;unsigned*cnt=reinterpret_cast<unsigned*>(p.xch+FXS_OFF)+(E&1u);const CUtensorMap*xm=&hmap;uint32_t f0=(oready+8),e0=xempty,d0=xr0,kc=64*rk,hr=hrow;int st=NOXT%XR,ph=(NOXT/XR)&1;asm volatile("":"+l"(xm),"+r"(f0),"+r"(e0),"+r"(d0),"+r"(kc),"+r"(hr));for(int j=0;j<NP;++j){if(j==JS){unsigned c;while(true){asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(c):"l"(cnt):"memory");if(c==64u)break;__nanosleep(64);}asm volatile("fence.proxy.async.global;":::"memory");s_ksafe=JS;}if(NOXT+j>=XR)f_wait(e0+8*st,ph^1);const uint32_t fb=f0+8*st;f_expect_tx(fb,XSLOT);f_tma3(d0+st*XSLOT,xm,0,hr,kc,fb);kc+=2;if(++st==XR){st=0;ph^=1;}}}__syncwarp();}else{bool seen=false;if(lane==0){f_wait(oready,0);unsigned fv;do{fv=f_ldacq(p.flags+32*rk);}while(fv!=E);asm volatile("fence.proxy.async.global;":::"memory");const int st0=NOXT%XR;if(NOXT>=XR)f_wait(xfull+8*st0+8*XR,((NOXT/XR)&1)^1);f_expect_tx(xfull+8*st0,XSLOT);f_tma3(xr0+st0*XSLOT,&hmap,0,0,64*rk,xfull+8*st0);}__syncwarp();int done=1;while(done<NP/HX){if(!seen)seen=f_ldacq(p.flags+32*rk+lane)==E;const unsigned m=__ballot_sync(0xffffffffu,seen);__syncwarp();const int run=((~m)?__ffs(~m)-1:32)/HX;if(run>done){if(lane==0){if(done==0)F_TR(14);if constexpr(LN){if(done==0)f_wait(oready,0);}asm volatile("fence.proxy.async.global;":::"memory");const CUtensorMap*xm=&hmap;uint32_t f0=xfull,d0=xr0,kc=64*rk+2*HX*done;int st=(NOXT+done)%XR,ph=((NOXT+done)/XR)&1;asm volatile("":"+l"(xm),"+r"(f0),"+r"(d0),"+r"(kc));for(int j=done;j<run;++j){const uint32_t fb=f0+8*st;if(NOXT+j>=XR)f_wait(fb+8*XR,ph^1);f_expect_tx(fb,XSLOT);f_tma3(d0+st*XSLOT,xm,0,0,kc,fb);kc+=2*HX;if(++st==XR){st=0;ph^=1;}}}done=run;__syncwarp();}}}if(lin){const int nv=T*4;constexpr int CH=MT==1?8:16;
#pragma unroll 1
for(int v0=0;v0<nv;v0+=CH){float w8[CH];while(true){u64 a0[CH],a1[CH];bool ok=true;
#pragma unroll
for(int v=0;v<CH;++v){const u64 ow=(u64)E<<32;a0[v]=v0+v<nv?f_ld64(p.xch+(v0+v)*F_NCTA+lane):ow;a1[v]=v0+v<nv?f_ld64(p.xch+(v0+v)*F_NCTA+lane+32):ow;}
#pragma unroll
for(int v=0;v<CH;++v){ok&=(unsigned)(a0[v]>>32)==E&&(unsigned)(a1[v]>>32)==E;w8[v]=((f_lo32(a0[v])+f_lo32(a1[v]))+0.f)+0.f;}if(__all_sync(0xffffffffu,ok))break;__nanosleep(128);}
#pragma unroll
for(int v=0;v<CH;++v){const float w=f_warp_sum(w8[v]);if(lane==0&&v0+v<nv)SUMS[v0+v]=w;}}__syncwarp();if(lane<T)f_norms(SUMS+lane*4,RS+lane,RS2+lane,FB+lane);__syncwarp();if(lane==0)f_arrive(nready);}return;}if(__all_sync(0xffffffffu,warp==10)){f_wait(eready,0);const unsigned E=s_epoch;if(cta==0&&lane==0)reinterpret_cast<unsigned*>(p.xch+FXS_OFF)[(E+1u)&1u]=0u;if(isA){uint4*hp=reinterpret_cast<uint4*>((LN?p.h-(size_t)64*F_HID:p.h)+(size_t)(((E+1u)&1u)*32)*F_HID+ai*128);
#pragma unroll 1
for(int k=lane;k<16*16;k+=32)hp[(size_t)(k>>4)*(F_HID/8)+(k&15)]=make_uint4(~0u,~0u,~0u,~0u);if constexpr(SNL){uint4*hq=reinterpret_cast<uint4*>(p.h+(size_t)(((s_lep+1u)&1u)*8)*F_HID+ai*128);
#pragma unroll 1
for(int k=lane;k<8*16;k+=32)hq[(size_t)(k>>4)*(F_HID/8)+(k&15)]=make_uint4(~0u,~0u,~0u,~0u);}}if(cta==0){u64*nx=p.xch+F_XACC+((E+1u)&1u)*264;for(int i=lane;i<264;i+=32){nx[i]=0ull;nx[2*264+i]=0ull;}}const int l=lane;float bias[8];
#pragma unroll
for(int i=0;i<8;++i)bias[i]=__ldg(p.bias+i*32+l);const int lsv=__ldg(p.ls);
#pragma unroll 1
for(int pass=0;pass<2;++pass){if constexpr(!LN||SNL){if(pass==1){const int hrow=SNL?(int)(s_lep&1u)*8:(int)(E&1u)*32;unsigned hpm=0u;{unsigned todo=SNL_?(1u<<JS)-1u:0u;if constexpr(SNL_)f_wait((oready+8)+8*(NOXT%XR),0u);while(todo){
#pragma unroll 1
for(int j=0;j<JS;++j){if(!((todo>>j)&1u))continue;const int st=(NOXT+j)%XR;const uint32_t dst=xr0+st*XSLOT,ob=(oready+8)+8*st;if(!__all_sync(0xffffffffu,f_tst(ob,(hpm>>st)&1u)))continue;hpm^=1u<<st;if(j<s_ksafe&&f_snbad(dst,XSLOT)){if(lane==0){asm volatile("fence.proxy.async.shared::cta;":::"memory");f_expect_tx(ob,XSLOT);f_tma3(dst,&hmap,0,hrow,64*rk+2*j,ob);}}else{if(lane==0){f_arrive(xfull+8*st);if constexpr(SNL_){if(j==0)f_arrive(oready+16+8*XR);}}todo&=~(1u<<j);}}}}for(int j=SNL_?JS:0;j<NP;++j){const int st=(NOXT+j)%XR;const uint32_t dst=xr0+st*XSLOT;f_wait((oready+8)+8*st,(hpm>>st)&1u);hpm^=1u<<st;while(j<s_ksafe&&f_snbad(dst,XSLOT)){__nanosleep(64);if(lane==0){asm volatile("fence.proxy.async.shared::cta;":::"memory");f_expect_tx((oready+8)+8*st,XSLOT);f_tma3(dst,&hmap,0,hrow,64*rk+2*j,(oready+8)+8*st);}f_wait((oready+8)+8*st,(hpm>>st)&1u);hpm^=1u<<st;}if(lane==0){if(j==0)F_TR(14);f_arrive(xfull+8*st);}}}}if(pass==1&&cta>=T)break;const u64*row=xlog+(pass?cta:0)*256;float z[8];while(true){bool ok=true;
#pragma unroll
for(int i=0;i<8;++i){const u64 v=f_ld64(row+i*32+l);z[i]=f_lo32(v);ok&=(unsigned)(v>>32)==E;}if(__all_sync(0xffffffffu,ok||pass==0))break;}if(pass==1&&lane==0)F_TR(22);float sc[8];unsigned ku[8];
#pragma unroll
for(int i=0;i<8;++i){sc[i]=z[i];unsigned u=__float_as_uint(sc[i]+bias[i]);ku[i]=u^((u&0x80000000u)?0xffffffffu:0x80000000u);}if(pass==1&&lane==0)F_TR(27);unsigned hk[8];int hi[8];float hs[8];{u64 kk[8];
#pragma unroll
for(int i=0;i<8;++i)kk[i]=((u64)ku[i]<<32)|(unsigned)(7-i);float ss[8];
#pragma unroll
for(int i=0;i<8;++i)ss[i]=sc[i];f_sort8p(kk,ss);
#pragma unroll
for(int i=0;i<8;++i){hk[i]=(unsigned)(kk[i]>>32);hi[i]=(7-(int)(unsigned)kk[i])*32+l;hs[i]=ss[i];}}unsigned bal[8];int rid[8];float rsc[8];
#pragma unroll
for(int r=0;r<8;++r){const unsigned m=__reduce_max_sync(0xffffffffu,hk[0]);const bool w=hk[0]==m;bal[r]=__ballot_sync(0xffffffffu,w);{const int wl=__ffs(bal[r])-1;rid[r]=__shfl_sync(0xffffffffu,hi[0],wl);rsc[r]=__shfl_sync(0xffffffffu,hs[0],wl);}if(w){
#pragma unroll
for(int i=0;i<7;++i){hk[i]=hk[i+1];hi[i]=hi[i+1];hs[i]=hs[i+1];}hk[7]=0u;}}bool tie=false;
#pragma unroll
for(int r=0;r<8;++r)tie|=__popc(bal[r])!=1;int myid=0;float myw=0.f,wsum=0.f;if(!tie){
#pragma unroll
for(int r=0;r<8;++r){wsum+=rsc[r];if(l==r){myid=rid[r];myw=rsc[r];}}}else{unsigned best=ku[7];int bi=7;
#pragma unroll
for(int i=6;i>=0;--i)if(ku[i]>=best){best=ku[i];bi=i;}
#pragma unroll 1
for(int r=0;r<8;++r){const unsigned m=__reduce_max_sync(0xffffffffu,best);const unsigned w=__reduce_min_sync(0xffffffffu,best==m?(unsigned)(bi*32+l):256u);float bsc=sc[0];
#pragma unroll
for(int i=1;i<8;++i)if(bi==i)bsc=sc[i];const float ws=__shfl_sync(0xffffffffu,bsc,w&31);wsum+=ws;if(l==r){myid=(int)w;myw=ws;}if(l==(int)(w&31)){
#pragma unroll
for(int i=0;i<8;++i)if(bi==i)ku[i]=0u;best=ku[7];bi=7;
#pragma unroll
for(int i=6;i>=0;--i)if(ku[i]>=best){best=ku[i];bi=i;}}}}if(pass==1&&lane==0)F_TR(28);if(pass==1&&l<8){p.ids[cta*8+l]=myid;p.lids[cta*8+l]=(myid-lsv+512)&255;p.tw[cta*8+l]=myw*rul_rcp(wsum+1e-15f);}}if(lane==0)F_TR(15);return;}constexpr int LK=MT==1?1:4;float lin_us[LK],lin_be[LK],lin_av[LK];const int g8=lane>>2,q=lane&3;uint32_t dep=0;float acc[MT][4];Patch pt;if(lane==0&&warp<NC){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));f_expect_tx(wfull+8*warp,F_OU);f_bulk(wr0+warp*F_WSLOT,p.wo+((size_t)cta*NOU+warp)*F_OU,F_OU,wfull+8*warp,pol);}if(isA){for(int c=tid;c<T*32;c+=256)f_cpa16(SB+c*4,p.s+(size_t)(c>>5)*F_HID+ai*128+(c&31)*4);if(tid<96){const int v=tid>>5,c=(tid&31)*4;f_cpa16((v==0?AL:v==1?BE:G1)+c,(v==0?p.al:v==1?p.be:p.g1)+ai*128+c);}}if(tid<8)f_cpa16(GP+tid*4,p.gpre+cta*32+tid*4);else if(tid<16)f_cpa16(SCP+(tid-8)*4,p.scp+cta*32+(tid-8)*4);if(warp<4&&lane<4)f_cpa16(SCO+warp*16+lane*4,p.sco+cta*64+warp*16+lane*4);if(tid==0){asm volatile("griddepcontrol.wait;":::"memory");s_epoch=*(volatile unsigned*)(p.flags+128)+1u;if constexpr(SNL)s_lep=*(volatile unsigned*)(p.flags+129)+1u;f_arrive(eready);}
#pragma unroll
for(int t=0;t<MT;++t)acc[t][0]=acc[t][1]=acc[t][2]=acc[t][3]=0.f;{const uint32_t wa=wr0+warp*F_BLK+lane*16;const uint32_t x0=g8*128+(((q*2)^g8)<<4),x1=g8*128+(((q*2+1)^g8)<<4);F_PWAIT();asm volatile("barrier.cluster.wait;":::"memory");f_pstart(pt,f_smem(PBO));
#pragma unroll 1
for(int i=0;i<NOU;++i){const int iu=i;const int ws=iu%S,k=iu/HX,xs=k%XR;f_wait(wfull+8*ws,(iu/S)&1);f_wait(xfull+8*xs,(k/XR)&1);if(i==0&&tid==0)F_TR(1);const uint32_t xb=xr0+xs*XSLOT+(i%HX)*XU+(warp>>2)*(MT*1024);f_block<MT>(acc,wa+ws*F_WSLOT,xb+x0,xb+x1,dep,iu,pt,f_smem(PBO));f_arrive(wempty+8*ws+(dep&p.zero));if(i%HX==HX-1)f_arrive(xempty+8*xs+(dep&p.zero));}}{if(tid==0)F_TR(2);f_cpa_wait();f_cbar();if(tid==0)F_TR(24);if(warp>=4){
#pragma unroll
for(int t=0;t<MT;++t)red[((warp-4)*MT+t)*32+lane]=make_float4(acc[t][0],acc[t][1],acc[t][2],acc[t][3]);}f_cbar();if(tid==0)F_TR(25);
#ifdef S7_AMP
if constexpr(LN){if((ai&31)>=8){const long long t0=clock64();while(clock64()-t0<6000){}}}
#endif
if(warp<4){const int col=warp*16+g8;const float sc0=SCO[col],sc1=SCO[col+8];float v[MT][4];
#pragma unroll
for(int t=0;t<MT;++t){const float4 u=red[(warp*MT+t)*32+lane];v[t][0]=f_bf16r((acc[t][0]+u.x)*sc0);v[t][1]=f_bf16r((acc[t][1]+u.y)*sc0);v[t][2]=f_bf16r((acc[t][2]+u.z)*sc1);v[t][3]=f_bf16r((acc[t][3]+u.w)*sc1);}if(isA){
#pragma unroll
for(int t=0;t<MT;++t){const int tok=t*8+2*q;AB[tok*128+col]=v[t][0];AB[(tok+1)*128+col]=v[t][1];AB[tok*128+col+8]=v[t][2];AB[(tok+1)*128+col+8]=v[t][3];}}else{const uint32_t ra=f_mapa(f_smem(AB+64+col),0),rb=f_mapa(bready,0);
#pragma unroll
for(int t=0;t<MT;++t){const int tok=t*8+2*q;f_sta(ra+tok*512,v[t][0],rb);f_sta(ra+(tok+1)*512,v[t][1],rb);f_sta(ra+tok*512+32,v[t][2],rb);f_sta(ra+(tok+1)*512+32,v[t][3],rb);}if(tid==0)F_TR(18);}}}{f_cbar();if(tid==0)f_arrive(oready);}if(isA){asm volatile("griddepcontrol.wait;":::"memory");f_cbar();f_wait_cl(bready,0);const unsigned E=s_epoch;if(tid==0)F_TR(17);if(lin){
#pragma unroll
for(int k=0;k<LK;++k){const int e=tid+256*k;lin_us[k]=lin_be[k]=lin_av[k]=0.f;if(e<T*128){const int t=e>>7,c=e&127;lin_us[k]=AL[c]*SB[e];lin_be[k]=BE[c];lin_av[k]=AB[e];const float gu=G1[c]*lin_us[k],gv=G1[c]*(lin_be[k]*lin_av[k]);const bf16 uh=__float2bfloat16_rn(gu),vh=__float2bfloat16_rn(gv);bf16*hb=p.h+(SNL?(size_t)((s_lep&1u)*8)*F_HID:(size_t)0)+ai*128+c;if constexpr(MT==1){const bf16 ul=__float2bfloat16_rn(gu-__bfloat162float(uh)),vl=__float2bfloat16_rn(gv-__bfloat162float(vh));hb[(size_t)t*F_HID]=uh;hb[(size_t)(2+t)*F_HID]=ul;hb[(size_t)(4+t)*F_HID]=vh;hb[(size_t)(6+t)*F_HID]=vl;}else{hb[(size_t)t*F_HID]=uh;hb[(size_t)(8+t)*F_HID]=vh;}}else if(SNL&&e<256){const int t=e>>7,c=e&127;bf16*hb=p.h+(size_t)((s_lep&1u)*8)*F_HID+ai*128+c;const bf16 z=__ushort_as_bfloat16((unsigned short)0);hb[(size_t)t*F_HID]=z;hb[(size_t)(2+t)*F_HID]=z;hb[(size_t)(4+t)*F_HID]=z;hb[(size_t)(6+t)*F_HID]=z;}}asm volatile("fence.proxy.async.global;":::"memory");f_cbar();if(tid==0){F_TR(3);F_TR(23);if constexpr(!SNL)asm volatile("st.release.gpu.global.u32 [%0], %1;"::"l"(p.flags+ai),"r"(E):"memory");else asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(reinterpret_cast<unsigned*>(p.xch+FXS_OFF)+(E&1u)):"memory");f_arrive((oready+8+8*XR));F_TR(5);}{constexpr int L=32/MT;const int t=tid/L,ch=tid%L;float q0=0.f,q1=0.f,q2=0.f,q3=0.f;if(t<T){
#pragma unroll 2
for(int c=ch;c<128;c+=L){const float a=AB[t*128+c],u=AL[c]*SB[t*128+c],v=BE[c]*a;q0=fmaf(a,a,q0);q1=fmaf(u,u,q1);q2=fmaf(u,v,q2);q3=fmaf(v,v,q3);}}
#pragma unroll
for(int o=1;o<L;o<<=1){q0+=__shfl_xor_sync(0xffffffffu,q0,o);q1+=__shfl_xor_sync(0xffffffffu,q1,o);q2+=__shfl_xor_sync(0xffffffffu,q2,o);q3+=__shfl_xor_sync(0xffffffffu,q3,o);}if(ch==0&&t<T){VALS[t*4]=q0;VALS[t*4+1]=q1;VALS[t*4+2]=q2;VALS[t*4+3]=q3;}}f_cbar();if(tid<T*4)f_put(p.xch+tid*F_NCTA+ai,VALS[tid],E);}else{{constexpr int L=32/MT;const int t=tid/L,ch=tid%L;float q0=0.f,q1=0.f,q2=0.f,q3=0.f;if(t<T){
#pragma unroll 2
for(int c=ch;c<128;c+=L){const float a=AB[t*128+c],u=AL[c]*SB[t*128+c],v=BE[c]*a;q0=fmaf(a,a,q0);q1=fmaf(u,u,q1);q2=fmaf(u,v,q2);q3=fmaf(v,v,q3);}}
#pragma unroll
for(int o=1;o<L;o<<=1){q0+=__shfl_xor_sync(0xffffffffu,q0,o);q1+=__shfl_xor_sync(0xffffffffu,q1,o);q2+=__shfl_xor_sync(0xffffffffu,q2,o);q3+=__shfl_xor_sync(0xffffffffu,q3,o);}if(ch==0&&t<T){VALS[t*4]=q0;VALS[t*4+1]=q1;VALS[t*4+2]=q2;VALS[t*4+3]=q3;}}f_cbar();bool xa_=false;if(T<=2||f_xa(VALS,T*4,p.xch+F_XACC,E,SUMS,ai,64,(TC?0:p.exp)&4096)){xa_=true;f_xch2(VALS,T*4,p.xch,p.xch+8*32*F_NCTA,E,SUMS,ai,64 XTR_N);}if(tid<T)f_norms(SUMS+tid*4,RS+tid,RS2+tid,FB+tid);if(f_bor(tid<T&&FB[tid])&&!((TC?0:p.exp)&128))if(xa_)f_fbfix(AL,SB,BE,AB,RS,RS2,FB,VALS,SUMS,T,p.xch+7*32*F_NCTA,E,ai,p.flags);else{f_xch2(VALS,T*4,p.xch,p.xch+8*32*F_NCTA,E,SUMS,ai,64 XTR_N);if(tid<T)f_norms(SUMS+tid*4,RS+tid,RS2+tid,FB+tid);f_cbar();f_fbfix(AL,SB,BE,AB,RS,RS2,FB,VALS,SUMS,T,p.xch+7*32*F_NCTA,E,ai,p.flags);}if(tid==0)F_TR(3);{const int hrow=(int)(E&1u)*32;
#pragma unroll 1
for(int g=tid;g<TT*32;g+=256){const int t=g>>5,c0=(g&31)*4;uint32_t w0=0u,w1=0u;if(t<T){float v[4];f_hgrp(AB,SB,AL,BE,t,c0,RS[t],v);const float r2=RS2[t];const float4 g0=*reinterpret_cast<const float4*>(G1+c0);w0=f_pk2(__fmul_rn(__fmul_rn(v[0],r2),g0.x),__fmul_rn(__fmul_rn(v[1],r2),g0.y));w1=f_pk2(__fmul_rn(__fmul_rn(v[2],r2),g0.z),__fmul_rn(__fmul_rn(v[3],r2),g0.w));w0&=~(__vcmpeq2(w0,0xffffffffu)&0x80008000u);w1&=~(__vcmpeq2(w1,0xffffffffu)&0x80008000u);}asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(p.h+(size_t)(hrow+t)*F_HID+ai*128+c0),"r"(w0),"r"(w1):"memory");}f_cbar();if(tid==0){F_TR(23);F_TR(5);f_arrive((oready+8+8*XR));f_rarrive_x(f_mapa((oready+8+8*XR),1));}}
#pragma unroll 1
for(int g=tid;g<T*32;g+=256){const int t=g>>5,c0=(g&31)*4;float v[4];f_hgrp(AB,SB,AL,BE,t,c0,RS[t],v);*reinterpret_cast<float4*>(p.s1+(size_t)t*F_HID+ai*128+c0)=make_float4(v[0],v[1],v[2],v[3]);}}}float pacc[2][MT][4];float racc4[MT][4];
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int t=0;t<MT;++t)pacc[rt][t][0]=pacc[rt][t][1]=pacc[rt][t][2]=pacc[rt][t][3]=0.f;
#pragma unroll
for(int t=0;t<MT;++t)racc4[t][0]=racc4[t][1]=racc4[t][2]=racc4[t][3]=0.f;{const int rp=warp>>2,kb=(warp>>1)&1,s=warp&1;const uint32_t wa=wr0+(4*kb+2*rp)*F_BLK+lane*16;const uint32_t xo=kb*(MT*1024)+g8*128+(((q*2+s)^g8)<<4);const uint32_t rwo=F_RW+((((kb*2+s)*4+(g8&3))*4+q)*2+rp)*16;const uint32_t rwl=F_RW+(warp>>1)*256+(lane&15)*16+(warp&1)*8,rwh=F_RW+1024+(warp>>2)*256+(lane&15)*16+(warp&3)*4;f_pstart(pt,f_smem(PBP));for(int j=0;j<NP;++j){const int ju=j;const int i=NOU+ju,ws=i%S,xi=NOXT+ju/HX,xs=xi%XR;f_wait(wfull+8*ws,(i/S)&1);f_wait(xfull+8*xs,(xi/XR)&1);const uint32_t wsb=wr0+ws*F_WSLOT,xsb=xr0+xs*XSLOT+(ju%HX)*XU;if(j==0&&tid==0)F_TR(6);uint4 b[MT];if constexpr(F_COMP){
#pragma unroll
for(int t=0;t<MT;++t)b[t]=f_lds128(xsb+xo+t*1024);uint4 L[2];uint2 H2[2];uint32_t a[4][4],rr[4];f_pbldw(L,H2,wa+ws*F_WSLOT,s);const uint2 rl=f_lds64(wsb+rwl);const uint32_t rh=f_lds32(wsb+rwh);{const uint32_t Hf=(rh&0x87878787u)+p.rch,H4f=(__funnelshift_r(rh,rh,4)&0x87878787u)+p.rcl;rr[0]=f_prmt(rl.x,Hf,0x7150);rr[1]=f_prmt(rl.x,H4f,0x7352);rr[2]=f_prmt(rl.y,Hf,0x6140);rr[3]=f_prmt(rl.y,H4f,0x6342);dep^=rl.x^rh;}f_pbdec5(a,rr,L,H2,ju,pt,f_smem(PBP),dep);f_pbmma<MT>(pacc,a,b,dep);
#pragma unroll
for(int t=0;t<MT;++t)f_mma(racc4[t],rr[0],rr[1],rr[2],rr[3],rp?b[t].z:b[t].x,rp?b[t].w:b[t].y);}else{f_pblock<MT>(pacc,wa+ws*F_WSLOT,s,xsb+xo,b,dep,ju,pt,f_smem(PBP));const uint4 wv=f_lds128(wsb+rwo);dep^=wv.x;
#pragma unroll
for(int t=0;t<MT;++t)f_mma(racc4[t],wv.x,wv.y,wv.z,wv.w,rp?b[t].z:b[t].x,rp?b[t].w:b[t].y);}
if(j==16&&tid==0)F_TR(7);
f_arrive(wempty+8*ws+(dep&p.zero));if(j%HX==HX-1)f_arrive(xempty+8*xs+(dep&p.zero));}}asm volatile("griddepcontrol.launch_dependents;":::"memory");if(tid==0)F_TR(8);f_cbar();
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int t=0;t<MT;++t)red[((warp*2+rt)*MT+t)*32+lane]=make_float4(pacc[rt][t][0],pacc[rt][t][1],pacc[rt][t][2],pacc[rt][t][3]);float*LRW=AB+1024;
#pragma unroll
for(int t=0;t<MT;++t){if(g8<4){LRW[(warp*4+g8)*TT+t*8+2*q]=racc4[t][0]+racc4[t][2];LRW[(warp*4+g8)*TT+t*8+2*q+1]=racc4[t][1]+racc4[t][3];}}const unsigned E=s_epoch;f_cbar();constexpr int NI=2*MT*32,NR=2*TT;const int ln=tid&31,tt=(tid>>5)%MT,rtl=(tid>>5)/MT;const int re=tid/TT,rtk=tid%TT;const int rpo=rk^1;const uint32_t rb=f_mapa(pready,rk^1);if(tid<NI){float4 v=red[(((4*rpo)*2+rtl)*MT+tt)*32+ln];
#pragma unroll
for(int w=1;w<4;++w){const float4 u=red[(((4*rpo+w)*2+rtl)*MT+tt)*32+ln];v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;}const uint32_t ra=f_mapa(f_smem(RECV+tid),rk^1);const float v0=v.x,v1=v.y,v2=v.z,v3=v.w;asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(v0),"f"(v1),"f"(v2),"f"(v3),"r"(rb):"memory");}if(tid<NR){float r=LRW[(2*rpo+re)*TT+rtk];
#pragma unroll
for(int w=1;w<8;++w)r+=LRW[(w*4+2*rpo+re)*TT+rtk];f_sta(f_mapa(f_smem(reinterpret_cast<float*>(RECV+256)+tid),rk^1),r,rb);}float4 mine=make_float4(0.f,0.f,0.f,0.f);if(tid<NI){mine=red[(((4*rk)*2+rtl)*MT+tt)*32+ln];
#pragma unroll
for(int w=1;w<4;++w){const float4 u=red[(((4*rk+w)*2+rtl)*MT+tt)*32+ln];mine.x+=u.x;mine.y+=u.y;mine.z+=u.z;mine.w+=u.w;}}float rmine=0.f;if(tid<NR){rmine=LRW[(2*rk+re)*TT+rtk];
#pragma unroll
for(int w=1;w<8;++w)rmine+=LRW[(w*4+2*rk+re)*TT+rtk];}f_wait_cl(pready,0);float*P=AB;if(lin){if(tid<NI){const float4 o=RECV[tid];const float4 v=rk==0?make_float4(mine.x+o.x,mine.y+o.y,mine.z+o.z,mine.w+o.w):make_float4(o.x+mine.x,o.y+mine.y,o.z+mine.z,o.w+mine.w);const int tok=tt*8+2*(ln&3),col=rtl*16+(ln>>2);const float sc0=SCP[col],sc1=SCP[col+8];P[tok*32+col]=v.x*sc0;P[(tok+1)*32+col]=v.y*sc0;P[tok*32+col+8]=v.z*sc1;P[(tok+1)*32+col+8]=v.w*sc1;}if(tid<NR){const float o1=reinterpret_cast<const float*>(RECV+256)[tid];LR[tid]=rk==0?rmine+o1:o1+rmine;}f_wait(nready,0);if(!((TC?0:p.exp)&128)&&f_any(FB,T)){float*QW=SUMS+64;if(isA){
#pragma unroll
for(int k=0;k<LK;++k){const int e=tid+256*k;float q=0.f;if(e<T*128){const float v=lin_us[k]+lin_be[k]*(lin_av[k]*RS[e>>7]);q=v*v;}q=f_warp_sum(q);if(lane==0&&e<T*128)QW[(e>>7)*4+(warp&3)]=q;}}f_cbar();if(isA&&tid<T)VALS[tid]=(QW[4*tid]+QW[4*tid+1])+(QW[4*tid+2]+QW[4*tid+3]);f_cbar();s7_xch(VALS,T,p.xch+7*32*F_NCTA,E,SUMS,ai,64,isA XTR_N);if(tid<T&&FB[tid])RS2[tid]=rsqrtf(fmaxf(SUMS[tid],0.f)*(1.f/F_HID)+1e-5f);if(tid==0&&cta==0)atomicAdd(p.flags+200,1u);}f_cbar();float pc=0.f,lg=0.f;const int lt=tid>>5,lc=tid&31;if(lt<T){const float r=RS[lt],r2=RS2[lt];if constexpr(MT==1)pc=f_bf16r(r2*((P[lt*32+lc]+P[(2+lt)*32+lc])+r*(P[(4+lt)*32+lc]+P[(6+lt)*32+lc])));else pc=f_bf16r(r2*(P[lt*32+lc]+r*P[(8+lt)*32+lc]));}const int re2=tid/T,rt2=tid-re2*T;if(tid<2*T){const float*L=LR+re2*TT;if constexpr(MT==1)lg=RS2[rt2]*((L[rt2]+L[2+rt2])+RS[rt2]*(L[4+rt2]+L[6+rt2]));else lg=RS2[rt2]*(L[rt2]+RS[rt2]*L[8+rt2]);}if(isA){
#pragma unroll
for(int k=0;k<LK;++k){const int e=tid+256*k;if(e<T*128)p.s1[(size_t)(e>>7)*F_HID+ai*128+(e&127)]=lin_us[k]+lin_be[k]*(lin_av[k]*RS[e>>7]);}}f_cbar();if(lt<T){P[lt*32+lc]=pc;const float qq=f_warp_sum(pc*pc);if(lane==0){VALS[64+lt]=qq;VALS[64+TT+lt]=0.f;}}if(tid<2*T){const float lz=lg;const float sz=rul_rcp(1.f+__expf(-(lz*0.1767766952966369f)));f_put(xlog+rt2*256+2*cta+re2,sz,E);}}else{if(tid<NI){const float4 o=RECV[tid];const float4 v=rk==0?make_float4(mine.x+o.x,mine.y+o.y,mine.z+o.z,mine.w+o.w):make_float4(o.x+mine.x,o.y+mine.y,o.z+mine.z,o.w+mine.w);const int tok=tt*8+2*(ln&3),col=rtl*16+(ln>>2);const float sc0=SCP[col],sc1=SCP[col+8];const float p0=f_bf16r(v.x*sc0),p1=f_bf16r(v.y*sc0),p2=f_bf16r(v.z*sc1),p3=f_bf16r(v.w*sc1);P[tok*32+col]=p0;P[(tok+1)*32+col]=p1;P[tok*32+col+8]=p2;P[(tok+1)*32+col+8]=p3;float qa=fmaf(p0,p0,p2*p2),qb=fmaf(p1,p1,p3*p3);
#pragma unroll
for(int o=4;o<32;o<<=1){qa+=__shfl_xor_sync(0xffffffffu,qa,o);qb+=__shfl_xor_sync(0xffffffffu,qb,o);}if(ln<4){VALS[64+rtl*TT+tok]=qa;VALS[64+rtl*TT+tok+1]=qb;}}if(tid<NR&&rtk<T){const float o1=reinterpret_cast<const float*>(RECV+256)[tid];const float lz=rk==0?rmine+o1:o1+rmine;const float sz=rul_rcp(1.f+__expf(-(lz*0.1767766952966369f)));f_put(xlog+rtk*256+2*cta+re,sz,E);}}f_cbar();if(tid==0)F_TR(20);{float*V2=reinterpret_cast<float*>(RECV+272);float own=0.f;float*OWN=VALS;if(T>8){if(tid<T)OWN[tid]=VALS[64+tid]+VALS[64+TT+tid];f_cbar();}if(T>8&&!f_xa(OWN,T,p.xch+F_XACC+2*264,E,SUMS,cta,128,(TC?0:p.exp)&4096)){if(tid<T)RS[tid]=rsqrtf(SUMS[tid]*(1.f/4096.f)+1e-5f);}else{if(tid<32){own=tid<T?VALS[64+tid]+VALS[64+TT+tid]:0.f;f_sta(f_mapa(f_smem(V2+tid),rk^1),own,f_mapa(qready,rk^1));}f_wait_cl(qready,0);u64*slots=p.xch+4*32*F_NCTA;if(rk==0&&tid<T)f_put(slots+tid*F_NCTA+ai,own+V2[tid],E);for(int v=warp;v<T;v+=8){const u64*row=slots+v*F_NCTA;if(lane==0){unsigned ns=32;while((unsigned)(f_ld64(row+63)>>32)!=E){__nanosleep(ns);if(ns<32)ns<<=1;}}__syncwarp();u64 a0,a1;while(true){a0=f_ld64(row+lane);a1=f_ld64(row+lane+32);if(__all_sync(0xffffffffu,(unsigned)(a0>>32)==E&&(unsigned)(a1>>32)==E))break;__nanosleep(32);}const float w=f_warp_sum(f_lo32(a0)+f_lo32(a1));if(lane==0)RS[v]=rsqrtf(w*(1.f/4096.f)+1e-5f);}}}f_cbar();if(tid==0){F_TR(9);if(cta==0)*(volatile unsigned*)(p.flags+128)=E;if constexpr(SNL){if(cta==0)*(volatile unsigned*)(p.flags+129)=s_lep;}}asm volatile("griddepcontrol.launch_dependents;":::"memory");for(int e4=tid;e4<T*8;e4+=256){const int t=e4>>3,c=(e4&7)*4;const float r=RS[t];bf162 o01=__floats2bfloat162_rn(P[t*32+c]*(r*GP[c]),P[t*32+c+1]*(r*GP[c+1]));bf162 o23=__floats2bfloat162_rn(P[t*32+c+2]*(r*GP[c+2]),P[t*32+c+3]*(r*GP[c+3]));uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.x+(size_t)t*4096+cta*32+c)=ov;}if(tid==0)F_TR(10);}static PFN_cuTensorMapEncodeTiled_v12000 f_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&encode),12000,cudaEnableDefault,&q));TORCH_CHECK(q==cudaDriverEntryPointSuccess&&encode,"cuTensorMapEncodeTiled not available");}return encode;}static CUtensorMap f_xmap(const void*ptr,int rows,int k,int box_rows,int box_kb){CUtensorMap map;const cuuint64_t dims[3]={64,(cuuint64_t)rows,(cuuint64_t)(k/64)};const cuuint64_t strides[2]={(cuuint64_t)k*2,128};const cuuint32_t box[3]={64,(cuuint32_t)box_rows,(cuuint32_t)box_kb};const cuuint32_t es[3]={1,1,1};const CUresult r=f_encode_fn()(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(ptr),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed: ",(int)r);return map;}template<int MT,bool LN=false,int TC=0>
static void f_front_launch(const CUtensorMap&om,const CUtensorMap&hm,const FrontParams&p0,bool pdl,cudaStream_t stream){
constexpr u64 cva=0ull;FrontParams p=p0;p.code=cva;p.code_slice=640;constexpr int SMEM=f_smem_bytes<MT>();static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(dlfc_front_kernel<MT,LN,TC>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));C10_CUDA_CHECK(cudaFuncSetAttribute(dlfc_front_kernel<MT,LN,TC>,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared));init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(F_NCTA);cfg.blockDim=dim3(F_THREADS);cfg.dynamicSmemBytes=SMEM;cfg.stream=stream;cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=2;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=pdl?2:1;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,dlfc_front_kernel<MT,LN,TC>,om,hm,p));}void dlf_front_run(torch::Tensor og,torch::Tensor s,torch::Tensor ls,torch::Tensor wo,torch::Tensor wp,torch::Tensor sco,torch::Tensor scp,torch::Tensor pbo,torch::Tensor pbp,torch::Tensor al,torch::Tensor be,torch::Tensor g1,torch::Tensor gpre,torch::Tensor bias,torch::Tensor s1,torch::Tensor h,torch::Tensor xch,torch::Tensor flags,torch::Tensor ids,torch::Tensor lids,torch::Tensor tw,torch::Tensor x,int64_t pdl,torch::Tensor trace,int64_t exp,int64_t rch,int64_t rcl){const int T=og.size(0);TORCH_CHECK(T>=1&&T<=32&&og.size(1)==1024&&og.is_contiguous()&&og.scalar_type()==at::kBFloat16);TORCH_CHECK(s.is_contiguous()&&s.size(0)==T&&s.size(1)==F_HID);const bool lin=S7_LIN&&(T<=2||(S7_LIN8&&T<=8))&&!((int)exp&8192);const int mt=lin?(T<=2?1:2):T<=8?1:T<=16?2:4;const int hx=mt==1?FCfg<1>::H:mt==2?FCfg<2>::H:FCfg<4>::H;const CUtensorMap om=f_xmap(og.data_ptr(),T,1024,8*mt,2*hx);const CUtensorMap hm=f_xmap((char*)h.data_ptr()+(lin?(size_t)64*F_HID*2:0),lin?(mt==1?16:8*mt):64,F_HID,8*mt,2*hx);TORCH_CHECK(h.numel()>=80LL*F_HID);FrontParams p;p.rch=(uint32_t)rch;p.rcl=(uint32_t)rcl;p.wo=(const uint8_t*)wo.data_ptr();p.wp=(const uint8_t*)wp.data_ptr();TORCH_CHECK(wo.numel()==128LL*8*F_OU&&wp.numel()==128LL*32*F_WSLOT,"dlf: packed weights of the wrong format");TORCH_CHECK(pbo.numel()==128*PB_WORDS&&pbp.numel()==128*PB_WORDS);p.sco=sco.data_ptr<float>();p.scp=scp.data_ptr<float>();p.pbo=pbo.data_ptr<int>();p.pbp=pbp.data_ptr<int>();p.s=s.data_ptr<float>();p.al=al.data_ptr<float>();p.be=be.data_ptr<float>();p.g1=g1.data_ptr<float>();p.gpre=gpre.data_ptr<float>();p.bias=bias.data_ptr<float>();p.ls=ls.data_ptr<int>();p.s1=s1.data_ptr<float>();p.h=(bf16*)h.data_ptr()+(lin?(size_t)64*F_HID:0);p.xch=(u64*)xch.data_ptr<int64_t>();p.flags=(unsigned*)flags.data_ptr<int>();p.ids=ids.data_ptr<int>();p.lids=lids.data_ptr<int>();p.tw=tw.data_ptr<float>();p.x=(bf16*)x.data_ptr();p.T=T;p.zero=0;p.exp=(int)exp;p.trace=trace.numel()>=F_NCTA*32?(u64*)trace.data_ptr<int64_t>():nullptr;cudaStream_t stream=at::cuda::getCurrentCUDAStream();if(mt==1&&lin&&T==1&&exp==0)f_front_launch<1,true,1>(om,hm,p,pdl!=0,stream);else if(mt==1&&!lin&&T==8&&exp==0)f_front_launch<1,false,8>(om,hm,p,pdl!=0,stream);
else if(mt==2&&!lin&&T==16&&exp==0)f_front_launch<2,false,16>(om,hm,p,pdl!=0,stream);
else if(mt==1&&lin)f_front_launch<1,true>(om,hm,p,pdl!=0,stream);else if(mt==1)f_front_launch<1>(om,hm,p,pdl!=0,stream);else if(mt==2&&lin)f_front_launch<2,true>(om,hm,p,pdl!=0,stream);else if(mt==2)f_front_launch<2>(om,hm,p,pdl!=0,stream);
else f_front_launch<4>(om,hm,p,pdl!=0,stream);
}struct BackParams{const uint8_t*w;const float*sc;const int*pb;const float*s1;const float*g2;const float*al;const float*be;const float*g3;float*s2;bf16*out;u64*xch;unsigned*flags;int T;uint32_t zero;u64*trace;int exp;u64 code;uint32_t code_slice;};template<bool SL>__host__ __device__ constexpr bool b_comp(){return F_COMP&&!SL;}template<bool SL>__host__ __device__ constexpr int b_unit(){return 8*(b_comp<SL>()?1536:2048);}template<int MT,bool SL>struct BCfg;template<>struct BCfg<1,true>{static constexpr int S=4,XR=4;};
#define B_KS_ 1
#define DLB_PB 1
#define DLB_W16 1
#define DLB_X2MIN 8
#define B_XACC (5*32*128+256)
#define F_TRX(k)do{}while(0)
template<int TT,int NCOL,bool X>__device__ __noinline__ void f_bk_cold(float*U,const float*P,int nv,unsigned E,int cta,int T,int col1,u64*xch,unsigned*flags,float*s2,bf16*out,int exp){const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;(void)warp;(void)lane;float*SB=U+TT*NCOL;float*AL=SB+TT*NCOL;float*BE=AL+NCOL;float*G2=BE+NCOL;float*G3=G2+NCOL;float*SCU=G3+NCOL;float*RS=SCU+NCOL;float*RS2=RS+32;float*VALS=RS2+32;float*SUMS=VALS+128;int*FB=reinterpret_cast<int*>(SUMS+128);(void)G2;(void)SCU;(void)VALS;u64*slots=xch;u64*finals=xch+5*32*F_NCTA;(void)slots;(void)finals;(void)P;(void)nv;if constexpr(X){{if(tid<nv){const float v=((P[tid]+P[TT*4+tid])+P[2*TT*4+tid])+P[3*TT*4+tid];f_put(slots+tid*F_NCTA+cta,v,E);}if(warp==0&&cta<nv){const u64*row=slots+cta*F_NCTA;u64 a0,a1,a2,a3;while(true){a0=f_ld64(row+lane);a1=f_ld64(row+lane+32);a2=f_ld64(row+lane+64);a3=f_ld64(row+lane+96);const bool ok=(unsigned)(a0>>32)==E&&(unsigned)(a1>>32)==E&&(unsigned)(a2>>32)==E&&(unsigned)(a3>>32)==E;if(__all_sync(0xffffffffu,ok))break;__nanosleep(32);}const float w=f_warp_sum(((f_lo32(a0)+f_lo32(a1))+f_lo32(a2))+f_lo32(a3));if(lane==0)f_put(finals+cta,w,E);if(lane==0)F_TRX(4);}if(warp*32<nv){if(lane==0){unsigned ns=32;while((unsigned)(f_ld64(finals+nv-1)>>32)!=E){__nanosleep(ns);if(ns<32)ns<<=1;}}__syncwarp();const int v=warp*32+lane;u64 x;while(true){x=v<nv?f_ld64(finals+v):((u64)E<<32);if(__all_sync(0xffffffffu,(unsigned)(x>>32)==E))break;__nanosleep(32);}if(v<nv)SUMS[v]=f_lo32(x);if(tid==0)F_TRX(7);}}f_cbar();if(tid<T)f_norms(SUMS+tid*4,RS+tid,RS2+tid,FB+tid);f_cbar();}if(!(exp&128)&&f_any(FB,T)){for(int t=warp;t<T;t+=8){float q=0.f;for(int j=lane;j<NCOL;j+=32){const float x=U[t*NCOL+j]*RS[t];const float v=AL[j]*SB[t*NCOL+j]+BE[j]*x;q=fmaf(v,v,q);}q=f_warp_sum(q);if(lane==0)VALS[t]=q;}f_cbar();f_xch(VALS,T,xch+4*32*F_NCTA,E,SUMS,cta,128,true XTR_N);if(tid<T&&FB[tid])RS2[tid]=rsqrtf(fmaxf(SUMS[tid],0.f)*(1.f/F_HID)+1e-5f);if(tid==0&&cta==0)atomicAdd(flags+40,1u);f_cbar();}if(tid==0){F_TRX(5);if(cta==0)*(volatile unsigned*)flags=E;}asm volatile("griddepcontrol.launch_dependents;":::"memory");for(int e4=tid;e4<T*(NCOL/4);e4+=256){const int t=e4/(NCOL/4),j=(e4-t*(NCOL/4))*4;const float4 uu=*reinterpret_cast<const float4*>(U+t*NCOL+j);const float4 sb=*reinterpret_cast<const float4*>(SB+t*NCOL+j);const float4 al=*reinterpret_cast<const float4*>(AL+j);const float4 be=*reinterpret_cast<const float4*>(BE+j);const float4 g3=*reinterpret_cast<const float4*>(G3+j);const float r=RS[t],r2=RS2[t];float4 v;v.x=al.x*sb.x+be.x*(uu.x*r);v.y=al.y*sb.y+be.y*(uu.y*r);v.z=al.z*sb.z+be.z*(uu.z*r);v.w=al.w*sb.w+be.w*(uu.w*r);*reinterpret_cast<float4*>(s2+(size_t)t*F_HID+col1+j)=v;bf162 o01=__floats2bfloat162_rn(v.x*r2*g3.x,v.y*r2*g3.y);bf162 o23=__floats2bfloat162_rn(v.z*r2*g3.z,v.w*r2*g3.w);uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);*reinterpret_cast<uint2*>(out+(size_t)t*F_HID+col1+j)=ov;}if(tid==0)F_TRX(6);return;}
#define DSC_X1 1
#define DLX3_SLX1 1
#ifdef DLFC_RAW
template<>struct BCfg<2,false>{static constexpr int S=10,XR=4;};template<>struct BCfg<4,false>{static constexpr int S=9,XR=3;};
#else
template<>struct BCfg<2,false>{static constexpr int S=12,XR=6;};template<>struct BCfg<4,false>{static constexpr int S=8,XR=5;};
#endif
template<bool SL>__host__ __device__ constexpr int b_ncw(){return(!SL&&F_COMP&&DLB_PB&&DLB_W16)?16:8;}template<bool SL>__host__ __device__ constexpr int b_threads(){return 32*(b_ncw<SL>()+2);}template<int MT,bool SL>__host__ __device__ constexpr int b_xslot(){return SL?8192:MT*4096;}template<int MT,bool SL>constexpr int b_smem_bytes(){return 1024+BCfg<MT,SL>::S*b_unit<SL>()+BCfg<MT,SL>::XR*b_xslot<MT,SL>()+8*MT*72*4*2+72*4*5+1408+(b_comp<SL>()?PB_WORDS*4:0)+((SL&&B_KS_)?4096:0);}template<int MT,bool SL,int TC>__global__ void __launch_bounds__(b_threads<SL>(),1)dlfc_back_kernel(const __grid_constant__ CUtensorMap ymap,const BackParams p){constexpr int S=BCfg<MT,SL>::S,XR=BCfg<MT,SL>::XR;constexpr int XSLOT=b_xslot<MT,SL>();constexpr bool BC=b_comp<SL>();constexpr int B_U=b_unit<SL>(),BBLK=B_U/8;constexpr bool KS=SL&&B_KS_;constexpr int NU=SL?(KS?4:8):32;constexpr int UPX=SL?1:2;constexpr int NX=NU/UPX;constexpr int TT=8*MT;constexpr int NC1=SL?16:64;constexpr int NC2=SL?56:0;constexpr int NCOL=NC1+NC2;constexpr int NCW=b_ncw<SL>(),NCT=32*NCW;extern __shared__ __align__(1024)uint8_t dsm[];__shared__ __align__(8)uint64_t bars[2*S+2*XR+2];__shared__ unsigned s_epoch;__shared__ volatile unsigned s_ygo;__shared__ int s_xo;__shared__ u64 s_xg;const uint32_t sbase=f_smem(dsm);const uint32_t base=(sbase+1023u)&~1023u;uint8_t*gbase=dsm+(base-sbase);const uint32_t wr0=base,xr0=base+S*B_U;const uint32_t xgo=f_smem(bars)+8*(2*S+2*XR),bready=xgo+8;float*U=reinterpret_cast<float*>(gbase+S*B_U+XR*XSLOT);float*SB=U+TT*NCOL;float*AL=SB+TT*NCOL;float*BE=AL+NCOL;float*G2=BE+NCOL;float*G3=G2+NCOL;float*SCU=G3+NCOL;float*RS=SCU+NCOL;float*RS2=RS+32;float*VALS=RS2+32;float*SUMS=VALS+128;int*FB=reinterpret_cast<int*>(SUMS+128);int*PB=FB+32;float*BP=reinterpret_cast<float*>(PB);float4*red=reinterpret_cast<float4*>(gbase+S*B_U);const uint32_t wfull=f_smem(bars),wempty=wfull+8*S,xfull=wempty+8*S,xempty=xfull+8*XR;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int cta=blockIdx.x,T=TC?TC:p.T;const int pexp_=TC?0:p.exp;const bool own=KS?(cta&1)==0:(!SL||cta<64);const bool gem=KS?true:own;const int pr=KS?cta>>1:cta;const int hk=KS?cta&1:0;const int col1=NC1*pr,col2=1024+56*cta;if(BC){if(gem&&tid<PB_WORDS/4)f_cpa16(PB+tid*4,p.pb+(size_t)cta*PB_WORDS+tid*4);asm volatile("cp.async.commit_group;":::"memory");}if(tid==0){for(int i=0;i<S;++i){f_mbar_init(wfull+8*i,1);f_mbar_init(wempty+8*i,256);}for(int i=0;i<XR;++i){f_mbar_init(xfull+8*i,1);f_mbar_init(xempty+8*i,NCT);}f_mbar_init(xgo,1);f_mbar_init(bready,1);s_ygo=0;s_xo=0;asm volatile("fence.mbarrier_init.release.cluster;":::"memory");if(KS&&own)f_expect_tx(bready,8*32*16);}if(tid==32*NCW){asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(reinterpret_cast<const char*>(p.xch)+cta*1296),"r"(1296):"memory");if(cta==0)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.xch+B_XACC),"r"(2*264*8):"memory");}__syncthreads();if constexpr(KS)asm volatile("barrier.cluster.arrive.relaxed;":::"memory");if(tid==0)F_TR(0);if(warp==NCW){if(lane==0&&p.code!=0)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.code+(u64)cta*p.code_slice),"r"(p.code_slice):"memory");if(lane==0&&gem){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));const uint8_t*srcu=SL?p.w+((size_t)pr*(KS?8:NU)+hk*NU)*B_U:p.w+(size_t)pr*B_U;uint32_t f0=wfull,d0=wr0,xg=xgo;int st=0,ph=0,i=0;asm volatile("":"+l"(srcu),"+r"(f0),"+r"(d0),"+r"(xg));uint32_t fb=f0,dst=d0;while(i<NU){const int n=(S-st)<(NU-i)?(S-st):(NU-i);const bool w=i>=S;const int par=ph^1;for(int e=i+n;i<e;++i){if(i==3&&(SL||s_ygo))f_wait(xg,0);if(w)f_wait(fb+8*S,par);f_expect_tx(fb,B_U);f_bulk(dst,srcu,B_U,fb,pol);srcu+=SL?B_U:128*B_U;fb+=8;dst+=B_U;}st+=n;if(st==S){st=0;ph^=1;fb=f0;dst=d0;}}F_TR(8);}return;}if(warp==NCW+1){if(lane==0&&gem){if(!(pexp_&32))asm volatile("griddepcontrol.wait;":::"memory");s_ygo=1;F_TR(9);
if constexpr(SL){if(T==1){f_expect_tx(xfull,4096);f_tma3(xr0,&ymap,0,0,hk*NX*8,xfull);f_arrive(xgo);F_TR(30);return;}}const CUtensorMap*xm=&ymap;uint32_t f0=xfull,d0=xr0,xg=xgo,kc=hk*NX*(SL?8:4);int st=0,ph=0,k=0;asm volatile("":"+l"(xm),"+r"(f0),"+r"(d0),"+r"(xg),"+r"(kc));uint32_t fb=f0,dst=d0;while(k<NX){const int n=(XR-st)<(NX-k)?(XR-st):(NX-k);const bool w=k>=XR;const int par=ph^1;for(int e=k+n;k<e;++k){if(w)f_wait(fb+8*XR,par);f_expect_tx(fb,XSLOT);f_tma3(dst,xm,0,0,kc,fb);kc+=SL?8:4;fb+=8;dst+=XSLOT;if(k==(XR<NX?XR:NX)-1)f_arrive(xg);}st+=n;if(st==XR){st=0;ph^=1;fb=f0;dst=d0;}}F_TR(30);}return;}constexpr int NQ=NCOL/4;
for(int i=tid;i<((NCW==16&&tid>=256)?0:4*NQ);i+=256){
const int v=i/NQ,j=(i-v*NQ)*4;if(j<NC1&&!own)continue;const int c=j<NC1?col1+j:col2+(j-NC1);const float*src=v==0?p.al:v==1?p.be:v==2?p.g2:p.g3;float*dst=v==0?AL:v==1?BE:v==2?G2:G3;f_cpa16(dst+j,src+c);}if(BC&&gem&&tid>=128&&tid<128+NC1/4)f_cpa16(SCU+(tid-128)*4,p.sc+col1+(tid-128)*4);if(tid==0){asm volatile("griddepcontrol.wait;":::"memory");s_epoch=*(volatile unsigned*)p.flags+1u;}if(cta==127&&tid<32){__syncwarp();u64*nx=p.xch+B_XACC+((s_epoch+1u)&1u)*264;for(int i=tid;i<264;i+=32)nx[i]=0ull;}asm volatile("griddepcontrol.wait;":::"memory");
for(int i=tid;i<((NCW==16&&tid>=256)?0:T*NQ);i+=256){
const int t=i/NQ,j=(i-t*NQ)*4;if(j<NC1&&!own)continue;const int c=j<NC1?col1+j:col2+(j-NC1);f_cpa16(SB+t*NCOL+j,p.s1+(size_t)t*F_HID+c);}const int g8=lane>>2,q=lane&3;if(gem){constexpr bool PBM=DLB_PB&&!SL&&BC;if(KS&&!own)asm volatile("barrier.cluster.wait;":::"memory");float acc[MT][4];
#pragma unroll
for(int t=0;t<MT;++t)acc[t][0]=acc[t][1]=acc[t][2]=acc[t][3]=0.f;float pacc[2][MT][4];
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int t=0;t<MT;++t)pacc[r][t][0]=pacc[r][t][1]=pacc[r][t][2]=pacc[r][t][3]=0.f;uint32_t dep=0;const uint32_t wa=wr0+warp*BBLK+lane*16;const uint32_t x0=(SL&&T==1)?(((q*2)^warp)<<4):g8*128+(((q*2)^g8)<<4),x1=(SL&&T==1)?(((q*2+1)^warp)<<4):g8*128+(((q*2+1)^g8)<<4);Patch pt;if(BC){if constexpr(NCW==16){asm volatile("cp.async.wait_group 0;":::"memory");asm volatile("bar.sync 2, %0;"::"n"(NCT):"memory");}else{F_PWAIT();}f_pstart(pt,f_smem(PB));}if constexpr(NCW==16){static_assert(UPX==2&&PBM,"W16: two units per x tile, pooler-style map");static_assert(S%2==0,"W16: even ring depth");const int gq=warp>>3,w8=warp&7;const int rp=w8>>2,kb=(w8>>1)&1,s=w8&1;const uint32_t wq=wr0+(4*kb+2*rp)*BBLK+lane*16;const uint32_t xq=xr0+(2*gq+kb)*(MT*1024)+g8*128+(((q*2+s)^g8)<<4);uint32_t ws=gq,wph=0,xs=0,xph=0;
#pragma unroll 1
for(int k=0;k<NX;++k){f_wait(wfull+8*ws,wph);f_wait(xfull+8*xs,xph);const uint32_t xb=xq+xs*XSLOT;uint4 b[MT],L[2];uint2 H[2];uint32_t a[4][4],d=0;
#pragma unroll
for(int t=0;t<MT;++t)b[t]=f_lds128(xb+t*1024);f_pbldw(L,H,wq+ws*B_U,s);f_pbdec_s(a,L,H,2*k+gq,pt,f_smem(PB),d);f_pbmma<MT>(pacc,a,b,d);f_arrive(wempty+8*ws+(d&p.zero));f_arrive(xempty+8*xs+(d&p.zero));ws+=2;if(ws>=(uint32_t)S){ws-=S;wph^=1u;}if(++xs==(uint32_t)XR){xs=0;xph^=1u;}}}else for(int i=0;i<NU;++i){const int ws=i%S,k=i/UPX,xs=k%XR;if constexpr(SL){if(i==NU-1)f_cpa_wait();}f_wait(wfull+8*ws,(i/S)&1);f_wait((SL&&T==1)?xfull:xfull+8*xs,(k/XR)&1);if(i==0&&tid==0)F_TR(1);const int sub=SL?warp:(i&1)*2+(warp>>2);const uint32_t xb=(SL&&T==1)?xr0+(i*8+sub)*128:xr0+xs*XSLOT+sub*(MT*1024);f_block<MT,BC>(acc,wa+ws*B_U,xb+x0,xb+x1,dep,i,pt,f_smem(PB));f_arrive(wempty+8*ws+(dep&p.zero));if(i%UPX==UPX-1)f_arrive(xempty+8*xs+(dep&p.zero));}if(tid==0)F_TR(2);if constexpr(!SL)f_cpa_wait();if constexpr(NCW==16){asm volatile("bar.sync 2, %0;"::"n"(NCT):"memory");
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int t=0;t<MT;++t)red[((warp*2+r)*MT+t)*32+lane]=make_float4(pacc[r][t][0],pacc[r][t][1],pacc[r][t][2],pacc[r][t][3]);asm volatile("bar.sync 2, %0;"::"n"(NCT):"memory");if(warp>=8)return;float*P=reinterpret_cast<float*>(red+16*2*MT*32);constexpr int NIT=4*MT*32/256;
#pragma unroll
for(int r=0;r<NIT;++r){const int it=tid+256*r;const int ln=it&31,t=(it>>5)%MT,rt=it/(32*MT);const int rp=rt>>1,rtl=rt&1;float4 v=red[(((4*rp)*2+rtl)*MT+t)*32+ln];
#pragma unroll
for(int kw=1;kw<8;++kw){const int wk=(kw>>2)*8+4*rp+(kw&3);const float4 u=red[((wk*2+rtl)*MT+t)*32+ln];v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;}const int tok=t*8+2*(ln&3),col=rt*16+(ln>>2);const float sc0=SCU[col],sc1=SCU[col+8];const float f0=f_bf16r(v.x*sc0)*G2[col],f1=f_bf16r(v.y*sc0)*G2[col];const float f2=f_bf16r(v.z*sc1)*G2[col+8],f3=f_bf16r(v.w*sc1)*G2[col+8];U[tok*NCOL+col]=f0;U[(tok+1)*NCOL+col]=f1;U[tok*NCOL+col+8]=f2;U[(tok+1)*NCOL+col+8]=f3;const float al0=AL[col],al1=AL[col+8],be0=BE[col],be1=BE[col+8];const float a0=al0*SB[tok*NCOL+col],a2=al1*SB[tok*NCOL+col+8];const float a1=al0*SB[(tok+1)*NCOL+col],a3=al1*SB[(tok+1)*NCOL+col+8];const float b0=be0*f0,b2=be1*f2,b1=be0*f1,b3=be1*f3;float qv[8]={fmaf(f0,f0,f2*f2),fmaf(a0,a0,a2*a2),fmaf(a0,b0,a2*b2),fmaf(b0,b0,b2*b2),fmaf(f1,f1,f3*f3),fmaf(a1,a1,a3*a3),fmaf(a1,b1,a3*b3),fmaf(b1,b1,b3*b3)};
#pragma unroll
for(int k=0;k<8;++k){qv[k]+=__shfl_xor_sync(0xffffffffu,qv[k],4);qv[k]+=__shfl_xor_sync(0xffffffffu,qv[k],8);qv[k]+=__shfl_xor_sync(0xffffffffu,qv[k],16);}if(ln<4){reinterpret_cast<float4*>(P)[rt*TT+tok]=make_float4(qv[0],qv[1],qv[2],qv[3]);reinterpret_cast<float4*>(P)[rt*TT+tok+1]=make_float4(qv[4],qv[5],qv[6],qv[7]);}}f_cbar();if(tid==0){F_TR(26);F_TR(3);}const unsigned E=s_epoch;const int nv=T*4;u64*slots=p.xch;u64*finals=p.xch+5*32*F_NCTA;bool xfb=!DSC_X1;if constexpr(DSC_X1){u64*xa=p.xch+B_XACC+(E&1u)*264;if(tid<nv){const float v=((P[tid]+P[TT*4+tid])+P[2*TT*4+tid])+P[3*TT*4+tid];u64 wa=(1ull<<56)+(1ull<<48);if(fabsf(v)<QD_LIM1&&!(pexp_&4096)&&!((tid&3)<2&&v!=0.f&&fabsf(v)<QD_TN1)){wa+=(u64)__float2ll_rn(v*QD_S1);}else{atomicAdd(&s_xo,1);}asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"::"l"(xa+tid),"l"(wa):"memory");}f_cbar();if(tid==0){asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"::"l"(xa+256),"l"((1ull<<56)+(u64)s_xo):"memory");unsigned ns=32;u64 gw;while(((gw=f_ld64(xa+256))>>56)!=128ull){__nanosleep(ns);if(ns<32)ns<<=1;}s_xg=gw;}f_cbar();const u64 g=s_xg;xfb=(g&((1ull<<56)-1))!=0ull;if(!xfb&&tid<nv){u64 a;while(true){a=f_ld64(xa+tid);if((a>>56)==128ull)break;__nanosleep(32);}SUMS[tid]=(float)((long long)(a&((1ull<<56)-1))-(128ll<<48))*QD_I1;}if(tid==0)F_TR(7);}if(xfb){f_bk_cold<TT,NCOL,true>(U,P,nv,E,cta,T,col1,p.xch,p.flags,p.s2,p.out,pexp_);return;}f_cbar();if(tid<T)f_norms(SUMS+tid*4,RS+tid,RS2+tid,FB+tid);f_cbar();if(!(pexp_&128)&&__any_sync(0xffffffffu,(int)(tid&31)<T&&FB[tid&31]!=0)){f_bk_cold<TT,NCOL,true>(U,P,nv,E,cta,T,col1,p.xch,p.flags,p.s2,p.out,pexp_);return;}if(tid==0){F_TR(5);if(cta==0)*(volatile unsigned*)p.flags=E;}asm volatile("griddepcontrol.launch_dependents;":::"memory");for(int e4=tid;e4<T*(NCOL/4);e4+=256){const int t=e4/(NCOL/4),j=(e4-t*(NCOL/4))*4;const float4 uu=*reinterpret_cast<const float4*>(U+t*NCOL+j);const float4 sb=*reinterpret_cast<const float4*>(SB+t*NCOL+j);const float4 al=*reinterpret_cast<const float4*>(AL+j);const float4 be=*reinterpret_cast<const float4*>(BE+j);const float4 g3=*reinterpret_cast<const float4*>(G3+j);const float r=RS[t],r2=RS2[t];float4 v;v.x=al.x*sb.x+be.x*(uu.x*r);v.y=al.y*sb.y+be.y*(uu.y*r);v.z=al.z*sb.z+be.z*(uu.z*r);v.w=al.w*sb.w+be.w*(uu.w*r);*reinterpret_cast<float4*>(p.s2+(size_t)t*F_HID+col1+j)=v;bf162 o01=__floats2bfloat162_rn(v.x*r2*g3.x,v.y*r2*g3.y);bf162 o23=__floats2bfloat162_rn(v.z*r2*g3.z,v.w*r2*g3.w);uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(size_t)t*F_HID+col1+j)=ov;}if(tid==0)F_TR(6);return;}else{f_cbar();}if constexpr(NCW==16){}else if constexpr(PBM){
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int t=0;t<MT;++t)red[((warp*2+r)*MT+t)*32+lane]=make_float4(pacc[r][t][0],pacc[r][t][1],pacc[r][t][2],pacc[r][t][3]);}else{if(KS&&!own){const uint32_t ra=f_mapa(f_smem(BP+(warp*32+lane)*4),0),rb=f_mapa(bready,0);asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(acc[0][0]),"f"(acc[0][1]),"f"(acc[0][2]),"f"(acc[0][3]),"r"(rb):"memory");}else{
#pragma unroll
for(int t=0;t<MT;++t)red[(warp*MT+t)*32+lane]=make_float4(acc[t][0],acc[t][1],acc[t][2],acc[t][3]);}}if constexpr(NCW!=16)f_cbar();if constexpr(KS){if(own&&warp<4&&(warp&1)<T){const float*R_=reinterpret_cast<const float*>(red);float v_=R_[lane*4+warp];
#pragma unroll
for(int kw=1;kw<8;++kw)v_+=R_[(kw*32+lane)*4+warp];f_wait_cl(bready,0);float b_=BP[lane*4+warp];
#pragma unroll
for(int kw=1;kw<8;++kw)b_+=BP[(kw*32+lane)*4+warp];const int tok=2*(lane&3)+(warp&1),col=(lane>>2)+(warp>>1)*8;U[tok*NCOL+col]=f_bf16r(v_+b_)*G2[col];}}else{constexpr int NRT=SL?1:4;constexpr int NKW=SL?8:2;for(int it=tid;it<((KS&&!own)?0:NRT*MT*32);it+=256){const int ln=it&31,t=(it>>5)%MT,rt=it/(32*MT);float4 v;if constexpr(PBM){const int rp=rt>>1,rtl=rt&1;v=red[(((4*rp)*2+rtl)*MT+t)*32+ln];
#pragma unroll
for(int kw=1;kw<(NCW==16?8:4);++kw){const int wk=(kw>>2)*8+4*rp+(kw&3);const float4 u=red[((wk*2+rtl)*MT+t)*32+ln];v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;}}else{v=red[(rt*MT+t)*32+ln];
#pragma unroll
for(int kw=1;kw<NKW;++kw){const float4 u=red[((rt+kw*NRT)*MT+t)*32+ln];v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;}}if constexpr(KS){f_wait_cl(bready,0);float4 b=reinterpret_cast<const float4*>(BP)[it];
#pragma unroll
for(int kw=1;kw<8;++kw){const float4 u=reinterpret_cast<const float4*>(BP)[kw*32+it];b.x+=u.x;b.y+=u.y;b.z+=u.z;b.w+=u.w;}v.x+=b.x;v.y+=b.y;v.z+=b.z;v.w+=b.w;}const int tok=t*8+2*(ln&3),col=rt*16+(ln>>2);const float sc0=BC?SCU[col]:1.f,sc1=BC?SCU[col+8]:1.f;const float u0=f_bf16r(v.x*sc0),u1=f_bf16r(v.y*sc0),u2=f_bf16r(v.z*sc1),u3=f_bf16r(v.w*sc1);U[tok*NCOL+col]=u0*G2[col];U[(tok+1)*NCOL+col]=u1*G2[col];U[tok*NCOL+col+8]=u2*G2[col+8];U[(tok+1)*NCOL+col+8]=u3*G2[col+8];}}}if constexpr(!SL)f_cpa_wait();float sv_[2]={},sg_[2]={};if constexpr(SL){
    // dlx4: u^2 = (al2 s1)^2 needs s1 only (landed and visible: every thread waited on its copies before the barrier
if(warp>=4){
#pragma unroll 1
for(int t=warp-4;t<T;t+=4){float q1=0.f;
#pragma unroll
for(int j=lane;j<NCOL;j+=32){if(j<NC1&&!own)continue;const float u=AL[j]*SB[t*NCOL+j];q1=fmaf(u,u,q1);}
#pragma unroll
for(int o=1;o<32;o<<=1)q1+=__shfl_xor_sync(0xffffffffu,q1,o);if(lane==0)VALS[t*4+1]=q1;}}f_cbar();if(tid==0)F_TR(26);}else{for(int e=tid;e<T*NCOL;e+=256)if(!own||(e-(e/NCOL)*NCOL)>=NC1)U[e]=0.f;f_cbar();if(tid==0)F_TR(26);}const unsigned E=s_epoch;if constexpr(SL){const int t=warp,ch=lane;float q0=0.f,q2=0.f,q3=0.f;if(t<T&&own&&ch<NC1){const float f=U[t*NCOL+ch],u=AL[ch]*SB[t*NCOL+ch],v=BE[ch]*f;q0=fmaf(f,f,q0);q2=fmaf(u,v,q2);q3=fmaf(v,v,q3);}
#pragma unroll
for(int o=1;o<16;o<<=1){q0+=__shfl_xor_sync(0xffffffffu,q0,o);q2+=__shfl_xor_sync(0xffffffffu,q2,o);q3+=__shfl_xor_sync(0xffffffffu,q3,o);}if(ch==0&&t<T){VALS[t*4]=q0;VALS[t*4+2]=q2;VALS[t*4+3]=q3;}}else{constexpr int L=32/MT;const int t=tid/L,ch=tid%L;float q0=0.f,q1=0.f,q2=0.f,q3=0.f;if(t<T){
#pragma unroll
for(int j=ch;j<NCOL;j+=L){if(j<NC1&&!own)continue;const float f=U[t*NCOL+j],u=AL[j]*SB[t*NCOL+j],v=BE[j]*f;q0=fmaf(f,f,q0);q1=fmaf(u,u,q1);q2=fmaf(u,v,q2);q3=fmaf(v,v,q3);}}
#pragma unroll
for(int o=1;o<L;o<<=1){q0+=__shfl_xor_sync(0xffffffffu,q0,o);q1+=__shfl_xor_sync(0xffffffffu,q1,o);q2+=__shfl_xor_sync(0xffffffffu,q2,o);q3+=__shfl_xor_sync(0xffffffffu,q3,o);}if(ch==0&&t<T){VALS[t*4]=q0;VALS[t*4+1]=q1;VALS[t*4+2]=q2;VALS[t*4+3]=q3;}}f_cbar();if(tid==0)F_TR(3);bool sfb=true;if constexpr(SL&&DLX3_SLX1){u64*xa=p.xch+B_XACC+(E&1u)*264;const int nv=T*4;if(tid<nv){const float v=VALS[tid];u64 wa=1ull<<56;if(fabsf(v)<(T<=4?QD_LIM2:QD_LIM1)&&!(pexp_&4096)&&!((tid&3)<2&&v!=0.f&&fabsf(v)<(T<=4?QD_TN2:QD_TN1))){if(T<=4)wa+=(1ull<<40)+(u64)__float2ll_rn(v*QD_S2);else wa+=(1ull<<48)+(u64)__float2ll_rn(v*QD_S1);}else{if(T<=4)wa+=(1ull<<48)+(1ull<<40);else{wa+=1ull<<48;atomicAdd(&s_xo,1);}}asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"::"l"(xa+tid),"l"(wa):"memory");}if(T<=4){if(warp>=1){
#pragma unroll
for(int m=0;m<2;++m){const int n=tid-32+224*m;if(n<T*NC2){const int t=n/NC2,j=NC1+(n-t*NC2);const float v=AL[j]*SB[t*NCOL+j]+BE[j]*0.f;sv_[m]=v;sg_[m]=G3[j];p.s2[(size_t)t*F_HID+col2+(j-NC1)]=v;}}}int ov_=0;if(tid<nv){u64 a;while(true){a=f_ld64(xa+tid);if((a>>56)==128ull)break;__nanosleep(32);}const float sv=(float)((long long)(a&((1ull<<48)-1))-(128ll<<40))*QD_I2;ov_=((a>>48)&255ull)!=0ull;SUMS[tid]=sv;}sfb=f_bor(ov_)!=0;}else{f_cbar();if(warp>=1){
#pragma unroll
for(int m=0;m<2;++m){const int n=tid-32+224*m;if(n<T*NC2){const int t=n/NC2,j=NC1+(n-t*NC2);const float v=AL[j]*SB[t*NCOL+j]+BE[j]*0.f;sv_[m]=v;sg_[m]=G3[j];p.s2[(size_t)t*F_HID+col2+(j-NC1)]=v;}}}if(tid==0){asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"::"l"(xa+256),"l"((1ull<<56)+(u64)s_xo):"memory");unsigned ns=32;u64 gw;while(((gw=f_ld64(xa+256))>>56)!=128ull){__nanosleep(ns);if(ns<32)ns<<=1;}s_xg=gw;}f_cbar();const u64 g=s_xg;sfb=(g&((1ull<<56)-1))!=0ull;if(!sfb&&tid<nv){u64 a;while(true){a=f_ld64(xa+tid);if((a>>56)==128ull)break;__nanosleep(32);}SUMS[tid]=(float)((long long)(a&((1ull<<56)-1))-(128ll<<48))*QD_I1;}f_cbar();}if(tid==0)F_TR(7);}if(sfb){if(T>=DLB_X2MIN)f_xch2(VALS,T*4,p.xch,p.xch+5*32*F_NCTA,E,SUMS,cta,128 XTR_A);else f_xch(VALS,T*4,p.xch,E,SUMS,cta,128,true XTR_A);}int fb_=0;if(tid<T){f_norms(SUMS+tid*4,RS+tid,RS2+tid,FB+tid);fb_=FB[tid];}if(f_bor(fb_)!=0&&!(pexp_&128)){if(!sfb){if(T>=DLB_X2MIN)f_xch2(VALS,T*4,p.xch,p.xch+5*32*F_NCTA,E,SUMS,cta,128 XTR_A);else f_xch(VALS,T*4,p.xch,E,SUMS,cta,128,true XTR_A);if(tid<T)f_norms(SUMS+tid*4,RS+tid,RS2+tid,FB+tid);f_cbar();}for(int t=warp;t<T;t+=8){float q=0.f;for(int j=lane+(own?0:NC1);j<NCOL;j+=32){const float x=j<NC1?U[t*NCOL+j]*RS[t]:0.f;const float v=AL[j]*SB[t*NCOL+j]+BE[j]*x;q=fmaf(v,v,q);}q=f_warp_sum(q);if(lane==0)VALS[t]=q;}f_cbar();f_xch(VALS,T,p.xch+4*32*F_NCTA,E,SUMS,cta,128,true XTR_N);if(tid<T&&FB[tid])RS2[tid]=rsqrtf(fmaxf(SUMS[tid],0.f)*(1.f/F_HID)+1e-5f);if(tid==0&&cta==0)atomicAdd(p.flags+40,1u);f_cbar();}if(tid==0){F_TR(5);if(cta==0)*(volatile unsigned*)p.flags=E;}asm volatile("griddepcontrol.launch_dependents;":::"memory");if constexpr(SL){if(own&&tid<T*NC1){const int t=tid/NC1,j=tid-t*NC1,e=t*NCOL+j,c=col1+j;const float x=U[e]*RS[t];const float v=AL[j]*SB[e]+BE[j]*x;p.s2[(size_t)t*F_HID+c]=v;p.out[(size_t)t*F_HID+c]=__float2bfloat16_rn(v*RS2[t]*G3[j]);}if(warp>=1){
#pragma unroll
for(int m=0;m<2;++m){const int n=tid-32+224*m;if(n<T*NC2){const int t=n/NC2;p.out[(size_t)t*F_HID+col2+(n-t*NC2)]=__float2bfloat16_rn(sv_[m]*RS2[t]*sg_[m]);}}}}else for(int e=tid;e<T*NCOL;e+=256){const int t=e/NCOL,j=e-t*NCOL;if(j<NC1&&!own)continue;const int c=j<NC1?col1+j:col2+(j-NC1);const float x=j<NC1?U[e]*RS[t]:0.f;const float v=AL[j]*SB[e]+BE[j]*x;p.s2[(size_t)t*F_HID+c]=v;p.out[(size_t)t*F_HID+c]=__float2bfloat16_rn(v*RS2[t]*G3[j]);}if(tid==0)F_TR(6);}constexpr uint32_t B_CODE_BYTES=64u<<10;template<int MT,bool SL,int TC=0>static void f_back_launch(const CUtensorMap&ym,const BackParams&p0,bool pdl,cudaStream_t stream){constexpr u64 code_va=0ull;BackParams p=p0;p.code=code_va;p.code_slice=B_CODE_BYTES/F_NCTA;constexpr int SMEM=b_smem_bytes<MT,SL>();static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(dlfc_back_kernel<MT,SL,TC>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));C10_CUDA_CHECK(cudaFuncSetAttribute(dlfc_back_kernel<MT,SL,TC>,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared));init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(F_NCTA);cfg.blockDim=dim3(b_threads<SL>());cfg.dynamicSmemBytes=SMEM;cfg.stream=stream;cudaLaunchAttribute attr[2];int na=0;if(SL&&B_KS_){attr[na].id=cudaLaunchAttributeClusterDimension;attr[na].val.clusterDim.x=2;attr[na].val.clusterDim.y=1;attr[na].val.clusterDim.z=1;++na;}if(pdl){attr[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[na].val.programmaticStreamSerializationAllowed=1;++na;}cfg.attrs=attr;cfg.numAttrs=na;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,dlfc_back_kernel<MT,SL,TC>,ym,p));}void dlf_back_run(torch::Tensor y,torch::Tensor s1,torch::Tensor w,torch::Tensor sc,torch::Tensor pb,torch::Tensor g2,torch::Tensor al,torch::Tensor be,torch::Tensor g3,torch::Tensor s2,torch::Tensor out,torch::Tensor xch,torch::Tensor flags,int64_t pdl,torch::Tensor trace,int64_t exp){const int T=y.size(0);TORCH_CHECK(T>=1&&T<=32&&y.size(1)==4096&&y.is_contiguous()&&y.scalar_type()==at::kBFloat16);TORCH_CHECK(s1.is_contiguous()&&s1.size(0)==T&&s1.size(1)==F_HID);const int mt=T<=8?1:T<=16?2:4;const CUtensorMap ym=T==1?f_xmap(y.data_ptr(),T,4096,1,32):f_xmap(y.data_ptr(),T,4096,8*mt,T<=8?8:4);BackParams p;TORCH_CHECK(w.numel()==(T<=8?64LL*8*b_unit<true>():128LL*32*b_unit<false>()),"dlf: packed unpooler of the wrong format");TORCH_CHECK(pb.numel()==(T<=8?64:128)*PB_WORDS);p.w=(const uint8_t*)w.data_ptr();p.sc=sc.data_ptr<float>();p.pb=pb.data_ptr<int>();p.s1=s1.data_ptr<float>();p.g2=g2.data_ptr<float>();p.al=al.data_ptr<float>();p.be=be.data_ptr<float>();p.g3=g3.data_ptr<float>();p.s2=s2.data_ptr<float>();p.out=(bf16*)out.data_ptr();p.xch=(u64*)xch.data_ptr<int64_t>();p.flags=(unsigned*)flags.data_ptr<int>();p.T=T;p.zero=0;p.trace=trace.numel()>=F_NCTA*32?(u64*)trace.data_ptr<int64_t>():nullptr;p.exp=(int)exp;cudaStream_t stream=at::cuda::getCurrentCUDAStream();if(mt==1&&T==1&&exp==0)f_back_launch<1,true,1>(ym,p,pdl!=0,stream);else if(mt==1&&T==8&&exp==0)f_back_launch<1,true,8>(ym,p,pdl!=0,stream);
else if(mt==2&&T==16&&exp==0)f_back_launch<2,false,16>(ym,p,pdl!=0,stream);
else if(mt==4&&T==32&&exp==0)f_back_launch<4,false,32>(ym,p,pdl!=0,stream);else if(mt==1)f_back_launch<1,true>(ym,p,pdl!=0,stream);else if(mt==2)f_back_launch<2,false>(ym,p,pdl!=0,stream);else f_back_launch<4,false>(ym,p,pdl!=0,stream);}template<int MT,bool C>__global__ void __launch_bounds__(256,1)dlfc_probe_kernel(const uint8_t*w,int ustride,int nu,const int*pbg,float*out,int c0){constexpr int BLK=C?1536:2048;extern __shared__ __align__(1024)uint8_t dsm[];const uint32_t sbase=f_smem(dsm);const uint32_t base=(sbase+1023u)&~1023u;uint8_t*g=dsm+(base-sbase);const uint32_t xs=base,wsl=base+MT*1024,pbs=wsl+8*BLK;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,cta=blockIdx.x;for(int i=tid;i<MT*256;i+=256)reinterpret_cast<uint32_t*>(g)[i]=0u;int*pb=reinterpret_cast<int*>(g+MT*1024+8*BLK);for(int i=tid;i<PB_WORDS;i+=256)pb[i]=pbg[(size_t)cta*PB_WORDS+i];__syncthreads();if(tid<8*MT&&c0+tid<64){const int c=c0+tid;reinterpret_cast<bf16*>(g)[(tid*128+(((c>>3)^(tid&7))<<4)+(c&7)*2)/2]=__float2bfloat16_rn(1.f);}__syncthreads();Patch pt;f_pstart(pt,pbs);const int g8=lane>>2,q=lane&3;const uint32_t x0=g8*128+(((q*2)^g8)<<4),x1=g8*128+(((q*2+1)^g8)<<4);for(int u=0;u<nu;++u){__syncthreads();const uint4*src=reinterpret_cast<const uint4*>(w+((size_t)cta*nu+u)*ustride);for(int i=tid;i<8*BLK/16;i+=256)reinterpret_cast<uint4*>(g+MT*1024)[i]=src[i];__syncthreads();float acc[MT][4];
#pragma unroll
for(int t=0;t<MT;++t)acc[t][0]=acc[t][1]=acc[t][2]=acc[t][3]=0.f;uint32_t dep=0;f_block<MT,C>(acc,wsl+warp*BLK+lane*16,xs+x0,xs+x1,dep,u,pt,pbs);float*o=out+(((size_t)cta*nu+u)*8+warp)*(8*MT*16);
#pragma unroll
for(int t=0;t<MT;++t){const int tok=t*8+2*q;o[tok*16+g8]=acc[t][0];o[(tok+1)*16+g8]=acc[t][1];o[tok*16+g8+8]=acc[t][2];o[(tok+1)*16+g8+8]=acc[t][3];}}}template<int MT,bool C>__global__ void __launch_bounds__(256,1)dlfc_pprobe_kernel(const uint8_t*w,int ustride,int nu,const int*pbg,float*out,int c0,int par){constexpr int BLK=C?1536:2048;extern __shared__ __align__(1024)uint8_t dsm[];const uint32_t sbase=f_smem(dsm);const uint32_t base=(sbase+1023u)&~1023u;uint8_t*g=dsm+(base-sbase);const uint32_t xs=base,wsl=base+MT*1024,pbs=wsl+8*BLK;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,cta=blockIdx.x;for(int i=tid;i<MT*256;i+=256)reinterpret_cast<uint32_t*>(g)[i]=0u;int*pb=reinterpret_cast<int*>(g+MT*1024+8*BLK);for(int i=tid;i<PB_WORDS;i+=256)pb[i]=pbg[(size_t)cta*PB_WORDS+i];__syncthreads();if(tid<8*MT&&c0+tid<64){const int c=c0+tid;reinterpret_cast<bf16*>(g)[(tid*128+(((c>>3)^(tid&7))<<4)+(c&7)*2)/2]=__float2bfloat16_rn(1.f);}__syncthreads();Patch pt;f_pstart(pt,pbs);const int g8=lane>>2,q=lane&3,rp=warp>>2,kb=(warp>>1)&1,s=warp&1;const uint32_t xo=g8*128+(((q*2+s)^g8)<<4);for(int u=par<0?0:par;u<nu;u+=par<0?1:2){__syncthreads();const uint4*src=reinterpret_cast<const uint4*>(w+((size_t)cta*nu+u)*ustride);for(int i=tid;i<8*BLK/16;i+=256)reinterpret_cast<uint4*>(g+MT*1024)[i]=src[i];__syncthreads();float acc[2][MT][4];
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int t=0;t<MT;++t)acc[rt][t][0]=acc[rt][t][1]=acc[rt][t][2]=acc[rt][t][3]=0.f;uint32_t dep=0;uint4 b[MT];if(C&&par>=0){uint4 L[2];uint2 H[2];uint32_t a[4][4];
#pragma unroll
for(int t=0;t<MT;++t)b[t]=f_lds128(xs+xo+t*1024);f_pbldw(L,H,wsl+(4*kb+2*rp)*BLK+lane*16,s);f_pbdec_s(a,L,H,u,pt,pbs,dep);f_pbmma<MT>(acc,a,b,dep);}else{f_pblock<MT,C>(acc,wsl+(4*kb+2*rp)*BLK+lane*16,s,xs+xo,b,dep,u,pt,pbs);}
#pragma unroll
for(int rt=0;rt<2;++rt){float*o=out+((((size_t)cta*nu+u)*8+warp)*2+rt)*(8*MT*16);
#pragma unroll
for(int t=0;t<MT;++t){const int tok=t*8+2*q;o[tok*16+g8]=acc[rt][t][0];o[(tok+1)*16+g8]=acc[rt][t][1];o[tok*16+g8+8]=acc[rt][t][2];o[(tok+1)*16+g8+8]=acc[rt][t][3];}}}}template<int MT,bool C>static void f_probe_launch(const torch::Tensor&w,int ustride,int nu,const torch::Tensor&pb,torch::Tensor&out,int c0){constexpr int SMEM=1024+MT*1024+8*(C?1536:2048)+PB_WORDS*4;C10_CUDA_CHECK(cudaFuncSetAttribute(dlfc_probe_kernel<MT,C>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));dlfc_probe_kernel<MT,C><<<(int)pb.size(0),256,SMEM,at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(),ustride,nu,pb.data_ptr<int>(),out.data_ptr<float>(),c0);C10_CUDA_CHECK(cudaGetLastError());}template<int MT,bool C>static void f_pprobe_launch(const torch::Tensor&w,int ustride,int nu,const torch::Tensor&pb,torch::Tensor&out,int c0,int par){constexpr int SMEM=1024+MT*1024+8*(C?1536:2048)+PB_WORDS*4;C10_CUDA_CHECK(cudaFuncSetAttribute(dlfc_pprobe_kernel<MT,C>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));dlfc_pprobe_kernel<MT,C><<<(int)pb.size(0),256,SMEM,at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(),ustride,nu,pb.data_ptr<int>(),out.data_ptr<float>(),c0,par);C10_CUDA_CHECK(cudaGetLastError());}void dlf_probe_run(torch::Tensor w,int64_t ustride,int64_t nu,torch::Tensor pb,torch::Tensor out,int64_t mt,int64_t c0,int64_t comp,int64_t pool){TORCH_CHECK(w.is_contiguous()&&pb.is_contiguous()&&out.is_contiguous()&&pb.size(1)==PB_WORDS);TORCH_CHECK(w.numel()==pb.size(0)*nu*ustride&&out.numel()==pb.size(0)*nu*8*8*mt*16*(pool?2:1));const int par=pool>=2?(int)pool-2:-1;TORCH_CHECK(ustride==8*(comp?1536:2048)&&(mt==1||mt==2||mt==4));
#define F_PL(M) (pool ? (comp ? f_pprobe_launch<M, true>(w, (int)ustride, (int)nu, pb, out, (int)c0, par) \
: f_pprobe_launch<M, false>(w, (int)ustride, (int)nu, pb, out, (int)c0, par)) \
: (comp ? f_probe_launch<M, true>(w, (int)ustride, (int)nu, pb, out, (int)c0) \
: f_probe_launch<M, false>(w, (int)ustride, (int)nu, pb, out, (int)c0)))
if(mt==1)F_PL(1);else if(mt==2)F_PL(2);else F_PL(4);
#undef F_PL
}
""";_DLF_EXT=None;_DLF_EXTS={};DLF_RAW=False;DLF_VERIFY=True;_DLF_MAX_ESC=32;_DLF_C0=112;DLF_DEFS=""
def dlf_ext(raw=False):
 global _DLF_EXT
 if raw not in _DLF_EXTS:
  major,minor=_dlf_torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=_dlf_os.environ.get("TORCH_CUDA_ARCH_LIST");_dlf_os.environ["TORCH_CUDA_ARCH_LIST"]=arch
  try:src=DLF_DEFS+("#define DLFC_RAW 1\n"if raw else"")+_DLF_CUDA;tag=_dlf_hashlib.sha1((_DLF_CPP+src).encode()).hexdigest()[:10];_DLF_EXTS[raw]=_dlf_load_inline(name=f"dlfc4{'r' if raw else ''}_{major}{minor}_{tag}x255",cpp_sources=_DLF_CPP,cuda_sources=src,functions=["dlf_front_run","dlf_back_run","dlf_probe_run"],extra_cuda_cflags=["-O3","-lineinfo","--maxrregcount=255"])
  finally:
   if saved is None:_dlf_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_dlf_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 if not raw:_DLF_EXT=_DLF_EXTS[False]
 return _DLF_EXTS[raw]
def _dlf_frag(w):lead=w.shape[:-2];n=len(lead);v=w.reshape(*lead,2,8,4,2,2,2,2);return v.permute(*range(n),n+3,n+4,n+1,n+2,n+5,n+0,n+6).contiguous()
def _dlf_cfrag(w):lead=w.shape[:-2];n=len(lead);v=w.reshape(*lead,2,8,4,2,2,2,2);return v.permute(*range(n),n+3,n+1,n+2,n+4,n+5,n+0,n+6)
def _dlf_blk_o(t):return t.reshape(128,4,16,8,2,64).permute(0,3,4,1,2,5).reshape(128,8,8,16,64)
def _dlf_blk_p(t):return t.reshape(64,4,16,2,32,2,64).permute(0,3,4,5,1,2,6).reshape(128,32,8,16,64)
def _dlf_blk_sl(t):return t.reshape(64,16,8,8,64).permute(0,2,3,1,4)
def _dlf_blk_fu(t):return t.reshape(128,4,16,32,2,64).permute(0,3,4,1,2,5).reshape(128,32,8,16,64)
_DLF_HPOS={(0,0,0):8,(0,0,1):24,(1,0,0):0,(1,0,1):16,(0,1,0):12,(0,1,1):28,(1,1,0):4,(1,1,1):20}
def _dlf_codes(w):
 u=w.contiguous().view(_dlf_torch.int16).to(_dlf_torch.int32)&0xFFFF;s=u>>15;e=(u>>7)&0xFF;mant=u&0x7F;base=(e.amax(dim=1)-15).clamp(min=0)
 if int(base.min())-_DLF_C0<-120 or int(base.max())-_DLF_C0>120:return None
 off=e-base[:,None];esc=off<0;z=_dlf_torch.zeros_like(off);return _dlf_torch.where(esc,z,off),_dlf_torch.where(esc,z,s),_dlf_torch.where(esc,z,mant),base,esc
_DLF_PBW=768
def _dlf_compress(w,blk,remap=False):
 n,k=w.shape;dev=w.device;T_=_dlf_torch;codes=_dlf_codes(w)
 if codes is None:return None
 off,s,mant,base,esc=codes;lt=_dlf_cfrag(blk(((off&1)<<7)|mant));cta,nu=lt.shape[0],lt.shape[1];L=lt.reshape(cta,nu,8,1024).to(T_.uint8);hn=_dlf_cfrag(blk(off>>1)).to(T_.int64);hs=_dlf_cfrag(blk(s)).to(T_.int64);hw=T_.zeros(cta,nu,8,2,8,4,2,dtype=T_.int64,device=dev)
 for(pp,hh,bb),pos in _DLF_HPOS.items():hw|=(hn[...,pp,hh,bb]<<pos)|(hs[...,pp,hh,bb]<<((pos+7)%32))
 hw=hw.permute(0,1,2,4,5,3,6).reshape(cta,nu,8,32,4);hw32=T_.where(hw>=2**31,hw-2**32,hw).to(T_.int32);H=hw32.contiguous().view(T_.uint8).reshape(cta,nu,8,512);packed=T_.cat([L,H],dim=-1).reshape(cta,nu,8*1536).contiguous();lin=blk(T_.arange(n*k,dtype=T_.int64,device=dev).reshape(n,k));assert bool((lin-lin[...,:1,:1]==(T_.arange(16,device=dev)[:,None]*k+T_.arange(64,device=dev))).all());pb=T_.zeros(cta,_DLF_PBW,dtype=T_.int32,device=dev);pb[:,128]=-1;ei=esc.nonzero()
 if ei.shape[0]:
  wv=w[ei[:,0],ei[:,1]].double()*T_.pow(2.0,(_DLF_C0-base[ei[:,0]]).double());wb=wv.to(T_.bfloat16)
  if not bool((wb.double()==wv).all())or not bool(((wv==0)|(wv.abs()>=2.0**-126)).all()):return None
  x16=(wb.view(T_.int16).to(T_.int64)&0xFFFF)^0x3800;inv=T_.empty(n*k,dtype=T_.int64,device=dev);inv[_dlf_cfrag(lin).reshape(-1)]=T_.arange(n*k,device=dev);fi=inv[ei[:,0]*k+ei[:,1]];dims=(cta,nu,8,2,8,4,2,2,2,2);idx=[]
  for d in reversed(dims):idx.append(fi%d);fi=fi//d
  bb,h,pp,j,q,g,s_,wq,u,c=idx;lane,f,reg=g*4+q,s_*2+j,pp*2+h
  if remap:wq,f=4*((wq%4)//2)+2*(wq//4)+s_,2*(wq%2)+j
  ent={}
  for cc,ww,ll,uu,ff,rr,b_,xv in zip(c.tolist(),wq.tolist(),lane.tolist(),u.tolist(),f.tolist(),reg.tolist(),bb.tolist(),x16.tolist()):m=ent.setdefault(cc,{}).setdefault((ww,ll),{}).setdefault(uu*4+ff,[0,0,0,0]);m[rr]^=xv<<(16*b_)
  pbc=pb.cpu()
  for cc,lanes in ent.items():
   nxt=1;offs=[0]*256
   for(ww,ll),keys in sorted(lanes.items()):
    offs[ww*32+ll]=nxt
    for key in sorted(keys)+[None]:
     if nxt>=128:return None
     m=keys[key]if key is not None else[0,0,0,0];pbc[cc,128+nxt]=key if key is not None else-1
     for r_ in range(4):v=m[r_];pbc[cc,256+nxt*4+r_]=v-2**32 if v>=2**31 else v
     nxt+=1
   o16=T_.tensor(offs,dtype=T_.int32);pbc[cc,:128]=(o16[0::2]|(o16[1::2]<<16))
  pb=pbc.to(dev)
 scale=T_.pow(2.0,(base-_DLF_C0).double()).float();return packed,scale.contiguous(),pb.contiguous(),lin
def _dlf_decode_ref(packed,scale,pb,lin,n,k,remap=False):
 T_=_dlf_torch;cta,nu=packed.shape[0],packed.shape[1];blk=packed.reshape(cta,nu,8,1536);M32=0xFFFFFFFF;L=blk[...,:1024].reshape(cta,nu,8,2,32,4,4).contiguous().view(T_.int32).squeeze(-1).to(T_.int64)&M32;H=blk[...,1024:].reshape(cta,nu,8,32,4,4).contiguous().view(T_.int32).squeeze(-1).to(T_.int64)&M32
 def prmt(a,b,sel):
  src=[(a>>(8*i))&0xFF for i in range(4)]+[(b>>(8*i))&0xFF for i in range(4)];r=T_.zeros_like(a)
  for pos in range(4):r|=src[(sel>>(4*pos))&7]<<(8*pos)
  return r
 out=T_.zeros(cta,nu,8,2,32,2,4,dtype=T_.int64,device=packed.device)
 for s2 in range(2):
  for j in range(2):
   Hf=H[...,2*s2+j];H4=((Hf>>4)|(Hf<<28))&M32;Lp0,Lp1=L[...,s2,:,2*j],L[...,s2,:,2*j+1];regs=[prmt(Lp0,Hf,0x7150),prmt(Lp0,H4,0x7352),prmt(Lp1,Hf,0x6140),prmt(Lp1,H4,0x6342)]
   for i,v in enumerate(regs):out[...,s2,:,j,i]=(v&0x87FF87FF)|0x38003800
 lanes=T_.stack([out&0xFFFF,(out>>16)&0xFFFF],dim=-1);lanes=lanes.reshape(cta,nu,8,2,8,4,2,2,2,2);patched=T_.zeros_like(lanes,dtype=T_.bool);pbc=pb.cpu().to(T_.int64)&M32
 for c in range(cta):
  offs=[(int(pbc[c,i//2])>>(16*(i&1)))&0xFFFF for i in range(256)]
  for wl in range(256):
   e=offs[wl]
   if e==0:continue
   w_,l_=wl//32,wl%32
   while int(pbc[c,128+e])!=M32:
    key=int(pbc[c,128+e]);u,f=key>>2,key&3
    for r_ in range(4):
     m=int(pbc[c,256+e*4+r_])
     for b_ in range(2):
      x=(m>>(16*b_))&0xFFFF
      if x:
       if remap:ix=(c,u,4*((w_>>1)&1)+2*(w_>>2)+(f>>1),w_&1,l_>>2,l_&3,f&1,r_>>1,r_&1,b_)
       else:ix=(c,u,w_,f>>1,l_>>2,l_&3,f&1,r_>>1,r_&1,b_)
       assert int(lanes[ix])==0x3800,"dlf: escape patch on a non-zero code";lanes[ix]^=x;patched[ix]=True
    e+=1
 wq=T_.full((n*k,),-1,dtype=T_.int64,device=packed.device);pt=T_.zeros(n*k,dtype=T_.bool,device=packed.device);li=_dlf_cfrag(lin).reshape(-1);wq[li]=lanes.reshape(-1);pt[li]=patched.reshape(-1);assert bool((wq>=0).all()),"dlf: packed blocks do not cover the matrix";wq,pt=wq.reshape(n,k),pt.reshape(n,k);b_n=T_.log2(scale.double()).round().long()+_DLF_C0;rec=(wq&0x807F)|((((wq>>7)&0xFF)-_DLF_C0+b_n[:,None])<<7)
 if bool(pt.any()):ri,ki=pt.nonzero(as_tuple=True);wv=(wq[ri,ki].to(T_.int16 if False else T_.int32).to(T_.int16).view(T_.bfloat16)).double();wv=wv*T_.pow(2.0,(b_n[ri]-_DLF_C0).double());rec[ri,ki]=wv.to(T_.bfloat16).view(T_.int16).to(T_.int64)&0xFFFF
 return rec
def _dlf_probe(pk,w,blk,raw,remap=False,pars=(None,)):
 T_=_dlf_torch;n,k=w.shape;ext=_DLF_EXT if _DLF_EXT is not None else dlf_ext(False);lin=blk(T_.arange(n*k,dtype=T_.int64,device=w.device).reshape(n,k));cta,nu=lin.shape[0],lin.shape[1];wbits=w.reshape(-1).view(T_.int16);bad=T_.zeros((),dtype=T_.int64,device=w.device)
 for mt,par in[(m,q)for m in(1,2,4)for q in pars]:
  if par is not None and(raw or mt==1):continue
  tt=8*mt;out=T_.empty(cta*nu*8*tt*16*(2 if remap else 1),dtype=T_.float32,device=w.device)
  for c0 in range(0,64,tt):
   ext.dlf_probe_run(pk["w"],pk["w"].shape[-1],nu,pk["pb"],out,mt,c0,0 if raw else 1,(1 if par is None else 2+par)if remap else 0);li=lin[...,c0:c0+tt].permute(0,1,2,4,3)
   if remap:o7=out.view(cta,nu,2,2,2,2,tt,16);sel=((T_.arange(tt,device=w.device)+c0)>>3)&1;o7=T_.where(sel.view(1,1,1,1,1,1,tt,1)==0,o7[:,:,:,:,0:1].expand_as(o7),o7[:,:,:,:,1:2].expand_as(o7));ov=o7[:,:,:,:,0].permute(0,1,3,2,4,5,6).reshape(cta,nu,8,tt,16)
   else:ov=out.view(cta,nu,8,tt,16)
   if par is not None:ov,li=ov[:,par::2],li[:,par::2]
   got=(ov.double()*pk["sc"][li//k].double()).to(T_.bfloat16).view(T_.int16);bad+=(~_zeqm(got,wbits[li])).sum()
 assert int(bad)==0,f"dlf: one-hot kernel check failed ({int(bad)} mismatches)"
def _dlf_pack_w(w,blk,raw,remap=False,pars=(None,)):
 n,k=w.shape
 if not raw:
  res=_dlf_compress(w,blk,remap)
  if res is None:return None
  packed,scale,pb,lin=res
  if DLF_VERIFY:orig=w.view(_dlf_torch.int16).to(_dlf_torch.int64)&0xFFFF;assert _zeq(_dlf_decode_ref(packed,scale,pb,lin,n,k,remap),orig),"dlf: lossless reconstruction failed"
  pk={"w":packed,"sc":scale,"pb":pb}
 else:wr=_dlf_frag(blk(w));cta=wr.shape[0];pb=_dlf_torch.zeros(cta,_DLF_PBW,dtype=_dlf_torch.int32,device=w.device);pb[:,128]=-1;pk={"w":wr.reshape(cta,wr.shape[1],-1).contiguous().view(_dlf_torch.uint8),"sc":_dlf_torch.ones(n,dtype=_dlf_torch.float32,device=w.device),"pb":pb}
 if DLF_VERIFY:_dlf_probe(pk,w,blk,raw,remap,pars)
 return pk
def _cmp_base(ex,keep):
 h=_dlf_torch.bincount(ex[keep].reshape(-1),minlength=256);w16=_dlf_torch.cumsum(h,0);best,bb=None,None
 for b in range(2,241,2):
  n=int(w16[b+15]-w16[b-1])
  if best is None or n>best:best,bb=n,b
 return bb
def _cmp_rpack(wr,pbp):
 T_=_dlf_torch;dev=wr.device;cta,nu=128,32;u=wr.reshape(cta,nu,128,8).contiguous().view(T_.int16).to(T_.int64)&0xFFFF;s,ex,mant=u>>15,(u>>7)&0xFF,u&0x7F;ish=T_.tensor([1,1,0,0,1,1,0,0],dtype=T_.bool,device=dev).view(1,1,1,8);ish=ish.expand_as(u);bh,bl=_cmp_base(ex,ish),_cmp_base(ex,~ish);base=T_.where(ish,T_.full_like(ex,bh),T_.full_like(ex,bl));off=ex-base;esc=(off<0)|(off>15);z=T_.zeros_like(off);off,sg,mt=T_.where(esc,z,off),T_.where(esc,z,s),T_.where(esc,z,mant);lb=((off&1)<<7)|mt;hc=off>>1;idx=T_.arange(128,device=dev);rp,q,g,kbs=idx&1,(idx>>1)&3,(idx>>3)&3,idx>>5;warp,lane=4*rp+(kbs>>1)*2+(kbs&1),g*4+q;lo_pos=(warp>>1)*256+lane*16+(warp&1)*8;hi_pos=(warp>>2)*256+lane*16+(warp&3)*4;L=T_.zeros(cta,nu,1024,dtype=T_.uint8,device=dev);H=T_.zeros(cta,nu,128,dtype=T_.int64,device=dev)
 for i in range(8):L[:,:,lo_pos+i]=lb[:,:,:,i].to(T_.uint8)
 POS,SB=(8,24,12,28,0,16,4,20),(15,31,19,3,7,23,11,27);hw=T_.zeros(cta,nu,128,dtype=T_.int64,device=dev)
 for i in range(8):hw|=(hc[:,:,:,i]<<POS[i])|(sg[:,:,:,i]<<SB[i])
 H[:,:,(hi_pos//4)]=hw;hb=T_.where(H>=2**31,H-2**32,H).to(T_.int32).contiguous().view(T_.uint8).reshape(cta,nu,512);ch,cl=bh//2,bl//2;pb=pbp.cpu().to(T_.int64)&0xFFFFFFFF;ei=esc.nonzero().cpu();xor=(u^T_.where(ish,T_.full_like(u,ch<<8),T_.full_like(u,cl<<8)))[esc].cpu();rt={}
 for(c,un,ix,i),xv in zip(ei.tolist(),xor.tolist()):m=rt.setdefault(c,{}).setdefault(int(warp[ix])*32+int(lane[ix]),{}).setdefault(un*8+4,[0,0,0,0]);m[i//2]^=xv<<(16*(i%2))
 out=T_.zeros(cta,768,dtype=T_.int64);out[:,128]=0xFFFFFFFF;used=0
 for c in range(cta):
  o16=T_.stack((pb[c,:128]&0xFFFF,pb[c,:128]>>16),dim=1).reshape(-1).tolist();lanes={}
  for lk,st in enumerate(o16):
   if st==0:continue
   ks=lanes.setdefault(lk,{});j=st
   while int(pb[c,128+j])!=0xFFFFFFFF:k=int(pb[c,128+j]);ks[(k>>2)*8+(k&3)]=[int(v)for v in pb[c,256+j*4:256+j*4+4]];j+=1
  for lk,ks in rt.get(c,{}).items():lanes.setdefault(lk,{}).update(ks)
  nxt=1;offs=[0]*256
  for lk in sorted(lanes):
   offs[lk]=nxt
   for key in sorted(lanes[lk])+[None]:
    if nxt>=128:return None
    out[c,128+nxt]=key if key is not None else 0xFFFFFFFF;m=lanes[lk][key]if key is not None else[0,0,0,0]
    for r_ in range(4):out[c,256+nxt*4+r_]=m[r_]
    nxt+=1
  used=max(used,nxt);ot=T_.tensor(offs,dtype=T_.int64);out[c,:128]=ot[0::2]|(ot[1::2]<<16)
 Hd=H[:,:,hi_pos//4];Ld=L[:,:,lo_pos[:,None]+T_.arange(8,device=dev)[None]].to(T_.int64);fix=lambda v,c:((v&0x87878787)+c*0x01010101)&0xFFFFFFFF;Hf,H4f=fix(Hd,ch),fix(((Hd>>4)|(Hd<<28))&0xFFFFFFFF,cl);hi_b=[(Hf>>8)&255,(Hf>>24)&255,(H4f>>8)&255,(H4f>>24)&255,Hf&255,(Hf>>16)&255,H4f&255,(H4f>>16)&255];dec=T_.stack([Ld[:,:,:,i]|(hi_b[i]<<8)for i in range(8)],dim=-1)
 for(c,un,ix,i),xv in zip(ei.tolist(),xor.tolist()):dec[c,un,ix,i]^=xv
 used_lane=(lane<16)
 if not bool((dec[:,:,used_lane]==u[:,:,used_lane]).all()):return None
 wn=T_.cat((L,hb),dim=-1).contiguous();pbn=T_.where(out>=2**31,out-2**32,out).to(T_.int32).to(dev).contiguous();return wn,pbn,ch*0x01010101,cl*0x01010101,int(ei.shape[0]),used
def dlf_pack(o,pooler,router,router_bias,al1,be1,g1,gpre):
 dev=o.device;assert o.shape==(8192,1024)and o.dtype==_dlf_torch.bfloat16;assert pooler.shape==(4096,8192)and pooler.dtype==_dlf_torch.bfloat16;assert router.shape==(256,8192);o,pooler=o.contiguous(),pooler.contiguous();po=None if DLF_RAW else _dlf_pack_w(o,_dlf_blk_o,False);pp=None if po is None else _dlf_pack_w(pooler,_dlf_blk_p,False,True);raw=pp is None
 if raw:po,pp=_dlf_pack_w(o,_dlf_blk_o,True),_dlf_pack_w(pooler,_dlf_blk_p,True,True)
 ext=dlf_ext(raw);wr=router.float().contiguous().reshape(64,2,2,2,32,2,4,2,2,4);wr=wr.permute(0,3,4,5,7,1,2,6,8,9).contiguous();wh=wr.to(_dlf_torch.bfloat16);wl=(wr-wh.float()).to(_dlf_torch.bfloat16);wr=_dlf_torch.stack([wh[...,0],wh[...,1],wl[...,0],wl[...,1],wh[...,2],wh[...,3],wl[...,2],wl[...,3]],dim=-1).contiguous();rq=None if raw else _cmp_rpack(wr,pp["pb"])
 if rq is None and not raw:raw=True;po,pp=_dlf_pack_w(o,_dlf_blk_o,True),_dlf_pack_w(pooler,_dlf_blk_p,True,True);ext=dlf_ext(True)
 wr=wr.reshape(128,32,1024).view(_dlf_torch.uint8)if rq is None else rq[0];st={"ext":ext,"raw":raw,"rch":0 if rq is None else rq[2],"rcl":0 if rq is None else rq[3],"wo":po["w"].contiguous(),"wp":_dlf_torch.cat([pp["w"],wr],dim=2).contiguous(),"sco":po["sc"],"scp":pp["sc"],"pbo":po["pb"],"pbp":pp["pb"]if rq is None else rq[1],"al1":al1.float().contiguous(),"be1":be1.float().contiguous(),"g1":g1.float().contiguous(),"gpre":gpre.float().contiguous(),"bias":router_bias.float().contiguous(),"h":_dlf_torch.full((80,8192),-1,dtype=_dlf_torch.int16,device=dev).view(_dlf_torch.bfloat16),"xch":_dlf_torch.zeros(8*32*128+256+4*264+16,dtype=_dlf_torch.int64,device=dev),"flags":_dlf_torch.zeros(256,dtype=_dlf_torch.int32,device=dev),"trace":_dlf_torch.zeros(0,dtype=_dlf_torch.int64,device=dev),};return st
def _dlf_front_call(st,og,s,ls,s1,ids,lids,tw,x,pdl,exp):st["ext"].dlf_front_run(og,s,ls,st["wo"],st["wp"],st["sco"],st["scp"],st["pbo"],st["pbp"],st["al1"],st["be1"],st["g1"],st["gpre"],st["bias"],s1,st["h"],st["xch"],st["flags"],ids,lids,tw,x,pdl,st["trace"],exp,st["rch"],st["rcl"])
def dlf_pack_back(unpooler,g2,al2,be2,g3):
 dev=unpooler.device;assert unpooler.shape==(8192,4096)and unpooler.dtype==_dlf_torch.bfloat16;w=unpooler.contiguous();wsl=w[:1024].contiguous();psl=_dlf_pack_w(wsl,_dlf_blk_sl,True);_pb="DLB_PB 0"not in DLF_DEFS;_w16=_pb and"DLB_W16 0"not in DLF_DEFS;pfu=None if DLF_RAW else _dlf_pack_w(w,_dlf_blk_fu,False,_pb,(None,0,1)if _w16 else(None,));raw=pfu is None
 if raw:pfu=_dlf_pack_w(w,_dlf_blk_fu,True)
 pfu["w"]=pfu["w"].view(128,32,-1).permute(1,0,2).contiguous().view(-1);st={"ext":dlf_ext(raw),"raw":raw,"sl":psl,"fu":pfu,"g2":g2.float().contiguous(),"al2":al2.float().contiguous(),"be2":be2.float().contiguous(),"g3":g3.float().contiguous(),"xch":_dlf_torch.zeros(5*32*128+256+2*264,dtype=_dlf_torch.int64,device=dev),"flags":_dlf_torch.zeros(64,dtype=_dlf_torch.int32,device=dev),"trace":_dlf_torch.zeros(0,dtype=_dlf_torch.int64,device=dev),};return st
def _dlf_back_call(st,y,s1,s2,hidden,pdl,exp):pk=st["sl"]if y.shape[0]<=8 else st["fu"];st["ext"].dlf_back_run(y,s1,pk["w"],pk["sc"],pk["pb"],st["g2"],st["al2"],st["be2"],st["g3"],s2,hidden,st["xch"],st["flags"],pdl,st["trace"],exp)
def dlf_back(y,s1,st):t=y.shape[0];dev=y.device;hidden=_dlf_torch.empty((t,8192),dtype=_dlf_torch.bfloat16,device=dev);s2=_dlf_torch.empty((t,8192),dtype=_dlf_torch.float32,device=dev);_dlf_back_call(st,y.contiguous(),s1.contiguous(),s2,hidden,1 if DLF_PDL else 0,DLF_EXP);return hidden,s2
DLF_PDL=True;DLF_EXP=0
def dlf_front(og,s,local_start,st):t=og.shape[0];dev=og.device;s1=_dlf_torch.empty((t,8192),dtype=_dlf_torch.float32,device=dev);ids=_dlf_torch.empty((t,8),dtype=_dlf_torch.int32,device=dev);lids=_dlf_torch.empty((t,8),dtype=_dlf_torch.int32,device=dev);tw=_dlf_torch.empty((t,8),dtype=_dlf_torch.float32,device=dev);x=_dlf_torch.empty((t,4096),dtype=_dlf_torch.bfloat16,device=dev);_dlf_front_call(st,og.contiguous(),s.contiguous(),local_start,s1,ids,lids,tw,x,1 if DLF_PDL else 0,DLF_EXP);return s1,ids,lids,tw,x
import hashlib as _d32_hashlib;import os as _d32_os;import torch as _d32_torch;from torch.utils.cpp_extension import load_inline as _d32_load_inline;_D32_CPP=r"""
#include <torch/extension.h>
void d32_front_run(torch::Tensor og,torch::Tensor s,torch::Tensor ls,torch::Tensor wo,torch::Tensor wp,torch::Tensor sco,torch::Tensor scp,torch::Tensor pbo,torch::Tensor pbp,torch::Tensor al,torch::Tensor be,torch::Tensor g1,torch::Tensor gpre,torch::Tensor bias,torch::Tensor s1,torch::Tensor h,torch::Tensor xch,torch::Tensor flags,torch::Tensor ids,torch::Tensor lids,torch::Tensor tw,torch::Tensor x,int64_t pdl,torch::Tensor trace,int64_t exp);void d32_probe_run(torch::Tensor w,int64_t ustride,int64_t nu,torch::Tensor pb,torch::Tensor out,int64_t mt,int64_t c0,int64_t comp,int64_t pool);
""";_D32_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
#define DEV __device__ __forceinline__
#define F_NCTA 128
#define F_HID 8192
#define QD_S1 268435456.f
#define QD_I1 (1.f/268435456.f)
#define QD_S2 16777216.f
#define QD_I2 (1.f/16777216.f)
#define QD_LIM1 524288.f
#define QD_LIM2 32768.f
#define QD_TN1 (1.f/65536.f)
#define QD_TN2 (1.f/4096.f)
DEV uint32_t f_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV void f_mbar_init(uint32_t bar,int cnt){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(cnt));}DEV void f_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}DEV void f_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");}DEV bool f_try(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV void f_wait(uint32_t bar,uint32_t par){while(!f_try(bar,par)){}}DEV uint32_t f_mapa(uint32_t a,uint32_t rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(r):"r"(a),"r"(rank));return r;}DEV void f_wait_cl(uint32_t bar,uint32_t par){uint32_t ok=0;while(!ok)asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");}DEV void f_sta(uint32_t a,float v,uint32_t bar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"::"r"(a),"f"(v),"r"(bar):"memory");}DEV uint4 f_lds128(uint32_t a);DEV bool f_tst(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok!=0u;}DEV void f_rarrive_x(uint32_t a){asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];"::"r"(a):"memory");}DEV void f_rarrive(uint32_t a){asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"::"r"(a):"memory");}
DEV uint32_t f_mn2(uint32_t a,uint32_t b){uint32_t r;asm("min.u16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
DEV bool f_snbad(uint32_t dst,int bytes){uint32_t m=0xffffffffu;
#pragma unroll
for(int o=(threadIdx.x&31)*16;o<bytes;o+=512){const uint4 w=f_lds128(dst+o);m=f_mn2(m,f_mn2(f_mn2(~w.x,~w.y),f_mn2(~w.z,~w.w)));}return __any_sync(0xffffffffu,(m&0xffffu)==0u||(m>>16)==0u);}DEV uint4 f_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}DEV uint2 f_lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(a));return v;}DEV uint32_t f_lds16(uint32_t a){unsigned short v;asm volatile("ld.shared.u16 %0, [%1];":"=h"(v):"r"(a));return v;}DEV void f_mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}DEV uint32_t f_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(sel));return r;}DEV uint32_t f_fix(uint32_t v,uint32_t c38){uint32_t r;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(r):"r"(v),"n"(0x87FF87FF),"r"(c38));return r;}DEV uint32_t f_fixb(uint32_t v){uint32_t r;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(r):"r"(v),"n"(0x87878787),"r"(0x38383838u));return r;}
#ifdef DLFC_RAW
#define F_BLK 2048
__device__ __host__ constexpr bool F_COMP_(){return false;}
#define F_COMP F_COMP_()
#else
#define F_BLK 1536
__device__ __host__ constexpr bool F_COMP_(){return true;}
#define F_COMP F_COMP_()
#endif
DEV void f_bulk(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar,uint64_t pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");}DEV void f_tma3(uint32_t dst,const CUtensorMap*map,int c0,int c1,int c2,uint32_t bar){asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"::"r"(dst),"l"(map),"r"(c0),"r"(c1),"r"(c2),"r"(bar):"memory");}DEV void f_cpa16(void*dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(f_smem(dst)),"l"(src):"memory");}DEV void f_cpa_wait(){asm volatile("cp.async.wait_all;":::"memory");}DEV void f_cbar(){asm volatile("bar.sync 1, 256;":::"memory");}DEV float f_warp_sum(float v){
#pragma unroll
for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);return v;}DEV float f_ldcg(const float*p){float v;asm volatile("ld.global.cg.f32 %0, [%1];":"=f"(v):"l"(p):"memory");return v;}DEV float f_bf16r(float v){return __bfloat162float(__float2bfloat16_rn(v));}DEV float f_lo(uint32_t v){return __uint_as_float(v<<16);}DEV float f_hi(uint32_t v){return __uint_as_float(v&0xffff0000u);}DEV void f_put(u64*slot,float v,unsigned e){const u64 w=((u64)e<<32)|__float_as_uint(v);asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"::"l"(slot),"l"(w):"memory");}DEV u64 f_ld64(const u64*p){u64 v;asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");return v;}DEV unsigned f_ldacq(const unsigned*p){unsigned v;asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}DEV float f_lo32(u64 v){return __uint_as_float((unsigned)v);}DEV float f_gather128(const u64*row,unsigned e){const int lane=threadIdx.x&31;u64 a,b,c,d;while(true){a=f_ld64(row+lane);b=f_ld64(row+lane+32);c=f_ld64(row+lane+64);d=f_ld64(row+lane+96);const bool ok=(unsigned)(a>>32)==e&&(unsigned)(b>>32)==e&&(unsigned)(c>>32)==e&&(unsigned)(d>>32)==e;if(__all_sync(0xffffffffu,ok))break;}return f_warp_sum(((f_lo32(a)+f_lo32(b))+f_lo32(c))+f_lo32(d));}DEV u64 f_now(){u64 t;asm volatile("mov.u64 %0, %globaltimer;":"=l"(t));return t;}DEV void f_norms(const float*q,float*r_out,float*r2_out,int*fb_out){const float r=rsqrtf(q[0]*(1.f/F_HID)+1e-8f);const float pos=fmaf(r*r,q[3],q[1]);const float ss=fmaf(2.f*r,q[2],pos);*fb_out=!(ss>0.f)||pos>64.f*ss;*r_out=r;*r2_out=rsqrtf(fmaxf(ss,0.f)*(1.f/F_HID)+1e-5f);}DEV bool f_any(const int*fb,int T){int a=0;for(int t=0;t<T;++t)a|=fb[t];return a!=0;}__device__ __noinline__ void f_xch(const float*vals,int nv,u64*slots,unsigned e,float*sums,int idx,int n,bool put=true){const int warp=threadIdx.x>>5,lane=threadIdx.x&31;if(put)for(int v=threadIdx.x;v<nv;v+=256)f_put(slots+v*F_NCTA+idx,vals[v],e);const int per=n>>5;const u64 ok_word=(u64)e<<32;if(lane==0){const u64*sp=slots+(nv-1)*F_NCTA;unsigned ns=32;while((unsigned)(f_ld64(sp)>>32)!=e){__nanosleep(ns);if(ns<32)ns<<=1;}}__syncwarp();for(int v0=warp;v0<nv;v0+=64){u64 a[8][4];while(true){bool ok=true;
#pragma unroll
for(int u=0;u<8;++u){const int v=v0+8*u;
#pragma unroll
for(int j=0;j<4;++j)a[u][j]=(v<nv&&j<per)?f_ld64(slots+v*F_NCTA+lane+32*j):ok_word;}
#pragma unroll
for(int u=0;u<8;++u)
#pragma unroll
for(int j=0;j<4;++j)ok&=(unsigned)(a[u][j]>>32)==e;if(__all_sync(0xffffffffu,ok))break;__nanosleep(64);}
#pragma unroll
for(int u=0;u<8;++u){const int v=v0+8*u;const float w=f_warp_sum(((f_lo32(a[u][0])+f_lo32(a[u][1]))+f_lo32(a[u][2]))+f_lo32(a[u][3]));if(lane==0&&v<nv)sums[v]=w;}}f_cbar();}
#define FXS_OFF (F_XACC+4*264+32*512)
__device__ __noinline__ bool f_xa(const float*vals,int nv,u64*acc,unsigned e,float*sums,int idx,int n,int force){const int tid=threadIdx.x;u64*xa=acc+(e&1u)*264;if(idx==0){u64*nx=acc+((e+1u)&1u)*264;for(int i=tid;i<264;i+=256)nx[i]=0ull;}int bad=force;if(tid<nv){const float v=vals[tid];u64 wa=(1ull<<56)+(1ull<<48);if(fabsf(v)<QD_LIM1&&!(n==64&&(tid&3)<2&&v!=0.f&&fabsf(v)<QD_TN1)){wa+=(u64)__float2ll_rn(v*QD_S1);}else{bad=1;}asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"::"l"(xa+tid),"l"(wa):"memory");}uint32_t anyb;asm volatile("{\n.reg .pred p, q;\nsetp.ne.s32 q, %1, 0;\nbar.red.or.pred p, 1, 256, q;\nselp.u32 %0, 1, 0, p;\n}":"=r"(anyb):"r"(bad):"memory");const u64 cnt=(u64)n;__shared__ u64 s_xc;if(tid==0){asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"::"l"(xa+256),"l"((1ull<<56)+anyb):"memory");unsigned ns=32;u64 g;while(((g=f_ld64(xa+256))>>56)!=cnt){__nanosleep(ns);if(ns<32)ns<<=1;}s_xc=g;}f_cbar();if((s_xc&((1ull<<56)-1))!=0ull)return true;if(tid<nv){u64 a;while(true){a=f_ld64(xa+tid);if((a>>56)==cnt)break;__nanosleep(32);}sums[tid]=(float)((long long)(a&((1ull<<56)-1))-((long long)n<<48))*QD_I1;}f_cbar();return false;}
#define F_XACC (8*32*128+256)
#define F_XL2 (F_XACC+4*264)
__device__ __noinline__ void f_xch2(const float*vals,int nv,u64*slots,u64*finals,unsigned e,float*sums,int idx,int n){const int warp=threadIdx.x>>5,lane=threadIdx.x&31;for(int v=threadIdx.x;v<nv;v+=256)f_put(slots+v*F_NCTA+idx,vals[v],e);const int per=n>>5;for(int v=idx+warp*n;v<nv;v+=8*n){const u64*row=slots+v*F_NCTA;if(lane==0){unsigned ns=32;while((unsigned)(f_ld64(row)>>32)!=e){__nanosleep(ns);if(ns<32)ns<<=1;}}__syncwarp();u64 a[4];while(true){
#pragma unroll
for(int j=0;j<4;++j)a[j]=j<per?f_ld64(row+lane+32*j):((u64)e<<32);bool ok=true;
#pragma unroll
for(int j=0;j<4;++j)ok&=(unsigned)(a[j]>>32)==e;if(__all_sync(0xffffffffu,ok))break;__nanosleep(64);}const float w=f_warp_sum(((f_lo32(a[0])+f_lo32(a[1]))+f_lo32(a[2]))+f_lo32(a[3]));if(lane==0)f_put(finals+v,w,e);}if(lane==0){unsigned ns=32;while((unsigned)(f_ld64(finals+nv-1)>>32)!=e){__nanosleep(ns);if(ns<32)ns<<=1;}}__syncwarp();for(int v0=warp*32;v0<nv;v0+=256){const int v=v0+lane;u64 x;while(true){x=v<nv?f_ld64(finals+v):((u64)e<<32);if(__all_sync(0xffffffffu,(unsigned)(x>>32)==e))break;__nanosleep(32);}if(v<nv)sums[v]=f_lo32(x);}f_cbar();}
#define PB_WORDS 768
struct Patch{uint32_t k,idx;uint4 m;};DEV uint32_t f_lds32(uint32_t a){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];":"=r"(v):"r"(a));return v;}DEV void f_pload(Patch&pt,uint32_t pb,uint32_t idx){pt.idx=idx;pt.k=f_lds32(pb+512+idx*4);pt.m=f_lds128(pb+1024+idx*16);}DEV void f_pstart(Patch&pt,uint32_t pb){f_pload(pt,pb,f_lds16(pb+(threadIdx.x&255)*2));}
#define F_PWAIT()do{asm volatile("cp.async.wait_group 0;":::"memory");f_cbar();}while(0)
template<int MT,bool C=F_COMP>DEV void f_block(float(&acc)[MT][4],uint32_t wa,uint32_t xa0,uint32_t xa1,uint32_t&dep,uint32_t u,Patch&pt,uint32_t pb){if constexpr(!C){
#pragma unroll
for(int s=0;s<2;++s){const uint4 a0=f_lds128(wa+(2*s)*512),a1=f_lds128(wa+(2*s+1)*512);uint4 b[MT];
#pragma unroll
for(int t=0;t<MT;++t)b[t]=f_lds128((s?xa1:xa0)+t*1024);
#pragma unroll
for(int t=0;t<MT;++t){f_mma(acc[t],a0.x,a0.y,a0.z,a0.w,b[t].x,b[t].y);f_mma(acc[t],a1.x,a1.y,a1.z,a1.w,b[t].z,b[t].w);dep^=b[t].x;}dep^=a0.x^a1.x;}}else{const uint32_t c38=0x38003800u;const uint4 L0=f_lds128(wa),L1=f_lds128(wa+512),Hv=f_lds128(wa+1024);uint4 b[2][MT];
#pragma unroll
for(int s=0;s<2;++s)
#pragma unroll
for(int t=0;t<MT;++t)b[s][t]=f_lds128((s?xa1:xa0)+t*1024);uint32_t a[4][4];
#pragma unroll
for(int f=0;f<4;++f){const uint4 L=(f>>1)?L1:L0;const uint32_t H=f==0?Hv.x:f==1?Hv.y:f==2?Hv.z:Hv.w;const uint32_t Lp0=(f&1)?L.z:L.x,Lp1=(f&1)?L.w:L.y;const uint32_t Hf=f_fixb(H),H4f=f_fixb(__funnelshift_r(H,H,4));a[f][0]=f_prmt(Lp0,Hf,0x7150);a[f][1]=f_prmt(Lp0,H4f,0x7352);a[f][2]=f_prmt(Lp1,Hf,0x6140);a[f][3]=f_prmt(Lp1,H4f,0x6342);}bool hit=(pt.k>>2)==u;if(__any_sync(0xffffffffu,hit)){do{if(hit){const uint32_t f=pt.k&3;
#pragma unroll
for(int g=0;g<4;++g)if(f==g){a[g][0]^=pt.m.x;a[g][1]^=pt.m.y;a[g][2]^=pt.m.z;a[g][3]^=pt.m.w;}f_pload(pt,pb,pt.idx+1);hit=(pt.k>>2)==u;}}while(__any_sync(0xffffffffu,hit));}
#pragma unroll
for(int s=0;s<2;++s){
#pragma unroll
for(int j=0;j<2;++j){const int f=s*2+j;
#pragma unroll
for(int t=0;t<MT;++t)f_mma(acc[t],a[f][0],a[f][1],a[f][2],a[f][3],j?b[s][t].z:b[s][t].x,j?b[s][t].w:b[s][t].y);}
#pragma unroll
for(int t=0;t<MT;++t)dep^=b[s][t].x;}dep^=L0.x^L1.x^Hv.x;}}template<int MT,bool C=F_COMP>DEV void f_pblock(float(&acc)[2][MT][4],uint32_t wa,int s,uint32_t xa,uint4(&b)[MT],uint32_t&dep,uint32_t u,Patch&pt,uint32_t pb){constexpr int BLK=C?1536:2048;
#pragma unroll
for(int t=0;t<MT;++t)b[t]=f_lds128(xa+t*1024);uint32_t a[4][4];if constexpr(!C){
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int j=0;j<2;++j){const uint4 v=f_lds128(wa+rt*BLK+(2*s+j)*512);a[rt*2+j][0]=v.x;a[rt*2+j][1]=v.y;a[rt*2+j][2]=v.z;a[rt*2+j][3]=v.w;dep^=v.x;}}else{const uint32_t c38=0x38003800u;
#pragma unroll
for(int rt=0;rt<2;++rt){const uint4 L=f_lds128(wa+rt*BLK+s*512);const uint2 H2=f_lds64(wa+rt*BLK+1024+s*8);
#pragma unroll
for(int j=0;j<2;++j){const uint32_t H=j?H2.y:H2.x;const uint32_t Lp0=j?L.z:L.x,Lp1=j?L.w:L.y;const uint32_t Hf=f_fixb(H),H4f=f_fixb(__funnelshift_r(H,H,4));a[rt*2+j][0]=f_prmt(Lp0,Hf,0x7150);a[rt*2+j][1]=f_prmt(Lp0,H4f,0x7352);a[rt*2+j][2]=f_prmt(Lp1,Hf,0x6140);a[rt*2+j][3]=f_prmt(Lp1,H4f,0x6342);}dep^=L.x^H2.x;}bool hit=(pt.k>>2)==u;if(__any_sync(0xffffffffu,hit)){do{if(hit){const uint32_t f=pt.k&3;
#pragma unroll
for(int g=0;g<4;++g)if(f==g){a[g][0]^=pt.m.x;a[g][1]^=pt.m.y;a[g][2]^=pt.m.z;a[g][3]^=pt.m.w;}f_pload(pt,pb,pt.idx+1);hit=(pt.k>>2)==u;}}while(__any_sync(0xffffffffu,hit));}}
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int j=0;j<2;++j)
#pragma unroll
for(int t=0;t<MT;++t)f_mma(acc[rt][t],a[rt*2+j][0],a[rt*2+j][1],a[rt*2+j][2],a[rt*2+j][3],j?b[t].z:b[t].x,j?b[t].w:b[t].y);
#pragma unroll
for(int t=0;t<MT;++t)dep^=b[t].x;}DEV void f_rsplit(float w,uint32_t&h,uint32_t&m,uint32_t&l){const uint32_t wb=__float_as_uint(w);h=wb&0xffff0000u;const float r=__fsub_rn(w,__uint_as_float(h));m=__float_as_uint(r)&0xffff0000u;l=__float_as_uint(__fsub_rn(r,__uint_as_float(m)));}DEV void f_ce(u64&a,u64&b){const u64 x=a>b?a:b,y=a>b?b:a;a=x;b=y;}DEV void f_sort8(u64(&k)[8]){f_ce(k[0],k[1]);f_ce(k[2],k[3]);f_ce(k[4],k[5]);f_ce(k[6],k[7]);f_ce(k[0],k[2]);f_ce(k[1],k[3]);f_ce(k[4],k[6]);f_ce(k[5],k[7]);f_ce(k[1],k[2]);f_ce(k[5],k[6]);f_ce(k[0],k[4]);f_ce(k[1],k[5]);f_ce(k[2],k[6]);f_ce(k[3],k[7]);f_ce(k[2],k[4]);f_ce(k[3],k[5]);f_ce(k[1],k[2]);f_ce(k[3],k[4]);f_ce(k[5],k[6]);}DEV int f_sw(int t,int c){return c^((t&3)<<3);}__device__ __forceinline__ int f_bor(int v){uint32_t r;asm volatile("{\n.reg .pred p, q;\nsetp.ne.s32 q, %1, 0;\nbar.red.or.pred p, 1, 256, q;\nselp.u32 %0, 1, 0, p;\n}":"=r"(r):"r"(v):"memory");return(int)r;}__device__ __noinline__ void f_fbfix(const float*AL,const float*SB,const float*BE,const float*AB,const float*RS,float*RS2,const int*FB,float*VALS,float*SUMS,int T,u64*slots,unsigned E,int ai,unsigned*flags){const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;for(int t=warp;t<T;t+=8){float q=0.f;
#pragma unroll
for(int c=lane;c<128;c+=32){const float v=AL[c]*SB[t*128+f_sw(t,c)]+BE[c]*(AB[t*128+f_sw(t,c)]*RS[t]);q=fmaf(v,v,q);}q=f_warp_sum(q);if(lane==0)VALS[t]=q;}f_cbar();f_xch(VALS,T,slots,E,SUMS,ai,64);if(tid<T&&FB[tid])RS2[tid]=rsqrtf(fmaxf(SUMS[tid],0.f)*(1.f/F_HID)+1e-5f);if(tid==0&&ai==0)atomicAdd(flags+200,1u);f_cbar();}DEV void f_hgrp(const float*AB,const float*SB,const float*AL,const float*BE,int t,int c0,float r,float(&v)[4]){const int e0=t*128+f_sw(t,c0);const float4 a=*reinterpret_cast<const float4*>(AB+e0),x=*reinterpret_cast<const float4*>(SB+e0);const float4 al=*reinterpret_cast<const float4*>(AL+c0),be=*reinterpret_cast<const float4*>(BE+c0);v[0]=__fmaf_rn(al.x,x.x,__fmul_rn(be.x,__fmul_rn(a.x,r)));v[1]=__fmaf_rn(al.y,x.y,__fmul_rn(be.y,__fmul_rn(a.y,r)));v[2]=__fmaf_rn(al.z,x.z,__fmul_rn(be.z,__fmul_rn(a.z,r)));v[3]=__fmaf_rn(al.w,x.w,__fmul_rn(be.w,__fmul_rn(a.w,r)));}DEV uint32_t f_pk2(float a,float b){const bf162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<const uint32_t*>(&h);}struct FrontParams{const uint8_t*wo;const uint8_t*wp;const float*sco;const float*scp;const int*pbo;const int*pbp;const float*s;const float*al;const float*be;const float*g1;const float*gpre;const float*bias;const int*ls;float*s1;bf16*h;u64*xch;unsigned*flags;int*ids;int*lids;float*tw;bf16*x;int T;uint32_t zero;u64*trace;int exp;u64 code;uint32_t code_slice;};
#define F_TR(k)do{}while(0)
constexpr int F_OU=8*F_BLK;constexpr int F_RW=8*F_BLK;constexpr int F_WSLOT=8*F_BLK+2048;
template<int MT>struct FCfg;
#ifdef DLFC_RAW
template<>struct FCfg<1>{static constexpr int S=9,XR=8;};template<>struct FCfg<2>{static constexpr int S=8,XR=4;};template<>struct FCfg<4>{static constexpr int S=6,XR=8;};
#else
template<>struct FCfg<1>{static constexpr int S=10,XR=10;};template<>struct FCfg<2>{static constexpr int S=8,XR=7;};template<>struct FCfg<4>{static constexpr int S=8,XR=8;};
#endif
constexpr int F_RECV=4352+128;
template<int MT>constexpr int f_smem_bytes(){return 1024+FCfg<MT>::S*F_WSLOT+FCfg<MT>::XR*MT*2048+MT*8192+4864+2*PB_WORDS*4+F_RECV;}
constexpr int F_THREADS=352;
template<int MT>
__global__ void __launch_bounds__(F_THREADS,1)d32c_front_kernel(const __grid_constant__ CUtensorMap omap,const __grid_constant__ CUtensorMap hmap,const FrontParams p){constexpr int S=FCfg<MT>::S,XR=FCfg<MT>::XR;constexpr int XSLOT=MT*2048;constexpr bool MB=S==XR;constexpr int NOU=8,NP=32,NOX=8;constexpr int NC=4;constexpr int TT=8*MT;constexpr int KP=128/TT;constexpr int KL=256/KP;extern __shared__ __align__(1024)uint8_t dsm[];__shared__ __align__(8)uint64_t bars[2*S+3*XR+7];__shared__ unsigned s_epoch;__shared__ volatile int s_ksafe;const uint32_t sbase=f_smem(dsm);const uint32_t base=(sbase+1023u)&~1023u;uint8_t*gbase=dsm+(base-sbase);const uint32_t wr0=base,xr0=base+S*F_WSLOT;float*AB=reinterpret_cast<float*>(gbase+S*F_WSLOT+XR*XSLOT);float*SB=AB+TT*128;float*AL=SB+TT*128;float*BE=AL+128;float*G1=BE+128;float*GP=G1+128;float*SCO=GP+32;float*SCP=SCO+128;float*RS=SCP+32;float*LR=RS+32;float*VALS=LR+256;float*SUMS=VALS+128;float*RS2=SUMS+128;int*FB=reinterpret_cast<int*>(RS2+32);int*PBO=FB+32;int*PBP=PBO+PB_WORDS;float4*RECV=reinterpret_cast<float4*>(PBP+PB_WORDS);float4*red=reinterpret_cast<float4*>(gbase+S*F_WSLOT);const uint32_t wfull=f_smem(bars),wempty=wfull+8*S,xfull=wempty+8*S,xempty=xfull+8*XR;const uint32_t eready=xempty+8*XR,bready=eready+8,pready=bready+8,qready=pready+8,rready=qready+24+8*XR;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int cta=blockIdx.x,T=p.T;const bool isA=(cta&1)==0;const int rk=cta&1;const int ai=cta>>1;u64*const xlog=p.xch+5*32*F_NCTA;if(tid<PB_WORDS/4){f_cpa16(PBO+tid*4,p.pbo+(size_t)cta*PB_WORDS+tid*4);f_cpa16(PBP+tid*4,p.pbp+(size_t)cta*PB_WORDS+tid*4);}asm volatile("cp.async.commit_group;":::"memory");if(tid==0){for(int i=0;i<S;++i){f_mbar_init(wfull+8*i,MB?2:1);f_mbar_init(wempty+8*i,256);}for(int i=0;i<XR;++i){f_mbar_init(xfull+8*i,1);f_mbar_init(xempty+8*i,256);}f_mbar_init(eready,1);s_ksafe=1<<20;f_mbar_init(bready,1);f_mbar_init(pready,1);f_mbar_init(qready,1);f_mbar_init(rready,1);for(int i=0;i<=XR+1;++i)f_mbar_init(qready+8+8*i,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");if(isA)f_expect_tx(bready,2048*MT);f_expect_tx(pready,4096);f_expect_tx(qready,128);f_expect_tx(rready,256);}if(tid==32*8){if(p.code)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.code+(u64)cta*p.code_slice),"r"(p.code_slice):"memory");asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(reinterpret_cast<const char*>(p.xch)+cta*2064),"r"(2064):"memory");if(cta==0)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.flags),"r"(1024):"memory");if(cta==1)asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.xch+F_XACC),"r"(4*264*8):"memory");asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p.xch+F_XL2+cta*128),"r"(1024):"memory");}__syncthreads();asm volatile("barrier.cluster.arrive.relaxed;":::"memory");if(tid==0)F_TR(0);if(__all_sync(0xffffffffu,warp==8)){if(lane==0){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));if constexpr(MB){
#pragma unroll
for(int i=0;i<S;++i)f_arrive(wfull+8*i);}f_wait(wfull,0);const uint8_t*srco=p.wo+((size_t)cta*NOU+NC)*F_OU,*srcp=p.wp+(size_t)cta*NP*F_WSLOT;uint32_t f0=wfull,d0=wr0;int st=NC%S,ph=(NC/S)&1;asm volatile("":"+l"(srco),"+l"(srcp),"+r"(f0),"+r"(d0));for(int i=NC;i<NOU;++i){const uint32_t fb=f0+8*st;if(i>=S)f_wait(fb+8*S,ph^1);f_expect_tx(fb,F_OU);f_bulk(d0+st*F_WSLOT,srco,F_OU,fb,pol);srco+=F_OU;if(++st==S){st=0;ph^=1;}}if(tid==32*8)F_TR(11);for(int i=NOU;i<NOU+NP;++i){const uint32_t fb=f0+8*st;if(i>=S)f_wait(fb+8*S,ph^1);f_expect_tx(fb,F_WSLOT);f_bulk(d0+st*F_WSLOT,srcp,F_WSLOT,fb,pol);srcp+=F_WSLOT;if(++st==S){st=0;ph^=1;}}F_TR(12);}if(isA&&lane==2){while(!f_try(eready,0))__nanosleep(128);const unsigned E8=s_epoch;while(!f_try((qready+16+8*XR),0))__nanosleep(128);asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(reinterpret_cast<unsigned*>(p.xch+FXS_OFF)+(E8&1u)):"memory");}return;}if(__all_sync(0xffffffffu,warp==9)){if(lane==0){if(!(p.exp&32))asm volatile("griddepcontrol.wait;":::"memory");F_TR(13);const CUtensorMap*xm=&omap;uint32_t f0=xfull,d0=xr0,kc=0;int st=0,ph=0;asm volatile("":"+l"(xm),"+r"(f0),"+r"(d0),"+r"(kc));for(int k=0;k<NOX;++k){const uint32_t fb=f0+8*st;if(k>=XR)f_wait(fb+8*XR,ph^1);f_expect_tx(fb,XSLOT);f_tma3(d0+st*XSLOT,xm,0,0,kc,fb);kc+=2;if(++st==XR){st=0;ph^=1;}}}__syncwarp();f_wait(eready,0);const unsigned E=s_epoch;if(true){if(lane==0){f_wait(qready+8,0);f_wait((qready+16+8*XR),0);const int hrow=(int)(E&1u)*32;unsigned*cnt=reinterpret_cast<unsigned*>(p.xch+FXS_OFF)+(E&1u);const CUtensorMap*xm=&hmap;uint32_t f0=(qready+16),e0=MB?wempty:xempty,d0=xr0,kc=64*rk,hr=hrow;int st=NOX%XR,ph=(NOX/XR)&1;asm volatile("":"+l"(xm),"+r"(f0),"+r"(e0),"+r"(d0),"+r"(kc),"+r"(hr));for(int j=0;j<NP;++j){if(j==2){unsigned c;while(true){asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(c):"l"(cnt):"memory");if(c==64u)break;__nanosleep(64);}asm volatile("fence.proxy.async.global;":::"memory");s_ksafe=2;}if(NOX+j>=XR)f_wait(e0+8*st,ph^1);const uint32_t fb=f0+8*st;f_expect_tx(fb,XSLOT);f_tma3(d0+st*XSLOT,xm,0,hr,kc,fb);kc+=2;if(++st==XR){st=0;ph^=1;}}}__syncwarp();}return;}if(__all_sync(0xffffffffu,warp==10)){f_wait(eready,0);const unsigned E=s_epoch;if(cta==0&&lane==0)reinterpret_cast<unsigned*>(p.xch+FXS_OFF)[(E+1u)&1u]=0u;if(isA){uint4*hp=reinterpret_cast<uint4*>(p.h+(size_t)(((E+1u)&1u)*32)*F_HID+ai*128);
#pragma unroll 1
for(int k=lane;k<32*16;k+=32)hp[(size_t)(k>>4)*(F_HID/8)+(k&15)]=make_uint4(~0u,~0u,~0u,~0u);}const int l=lane;float bias[8];
#pragma unroll
for(int i=0;i<8;++i)bias[i]=__ldg(p.bias+i*32+l);const int lsv=__ldg(p.ls);
#pragma unroll 1
for(int pass=0;pass<2;++pass){{if(pass==1){const int hrow=(int)(E&1u)*32;unsigned hpm=0u;for(int j=0;j<NP;++j){const int st=(NOX+j)%XR;const uint32_t dst=xr0+st*XSLOT;f_wait((qready+16)+8*st,(hpm>>st)&1u);hpm^=1u<<st;while(j<s_ksafe&&f_snbad(dst,XSLOT)){__nanosleep(64);if(lane==0){asm volatile("fence.proxy.async.shared::cta;":::"memory");f_expect_tx((qready+16)+8*st,XSLOT);f_tma3(dst,&hmap,0,hrow,64*rk+2*j,(qready+16)+8*st);}f_wait((qready+16)+8*st,(hpm>>st)&1u);hpm^=1u<<st;}if(lane==0){if(j==0)F_TR(14);f_arrive((MB?wfull:xfull)+8*st);}}}}if(pass==1&&cta>=T)break;const u64*row=p.xch+F_XL2+(pass?cta:0)*512;float z[8];while(true){bool ok=true;
#pragma unroll
for(int i=0;i<8;++i){const u64 v0=f_ld64(row+(i*32+l)*2);z[i]=f_lo32(v0);ok&=(unsigned)(v0>>32)==E;}if(__all_sync(0xffffffffu,ok||pass==0))break;}if(pass==1&&lane==0)F_TR(22);float sc[8];unsigned ku[8];
#pragma unroll
for(int i=0;i<8;++i){sc[i]=z[i];unsigned u=__float_as_uint(sc[i]+bias[i]);ku[i]=u^((u&0x80000000u)?0xffffffffu:0x80000000u);}if(pass==1&&lane==0)F_TR(27);u64 kk[8];
#pragma unroll
for(int i=0;i<8;++i)kk[i]=((u64)ku[i]<<32)|(unsigned)(7-i);f_sort8(kk);int myid=0;float myw=0.f,wsum=0.f;
#pragma unroll 1
for(int r=0;r<8;++r){const unsigned hk=(unsigned)(kk[0]>>32);const int bi=7-(int)(unsigned)kk[0];const unsigned m=__reduce_max_sync(0xffffffffu,hk);const unsigned bal=__ballot_sync(0xffffffffu,hk==m);int wl;if(__popc(bal)==1)wl=__ffs(bal)-1;
else wl=(int)(__reduce_min_sync(0xffffffffu,hk==m?(unsigned)(bi*32+l):256u)&31u);
float bsc=sc[0];
#pragma unroll
for(int i=1;i<8;++i)if(bi==i)bsc=sc[i];const float ws=__shfl_sync(0xffffffffu,bsc,wl);const int w=__shfl_sync(0xffffffffu,bi*32+l,wl);wsum+=ws;if(l==r){myid=w;myw=ws;}if(l==wl){
#pragma unroll
for(int i=0;i<7;++i)kk[i]=kk[i+1];kk[7]=7ull;}}if(pass==1&&lane==0)F_TR(28);if(pass==1&&l<8){p.ids[cta*8+l]=myid;p.lids[cta*8+l]=(myid-lsv+512)&255;p.tw[cta*8+l]=myw*rul_rcp(wsum+1e-15f);}}if(lane==0)F_TR(15);return;}const int g8=lane>>2,q=lane&3;uint32_t dep=0;float acc[MT][4];Patch pt;if(lane==0&&warp<NC){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));f_expect_tx(wfull+8*warp,F_OU);f_bulk(wr0+warp*F_WSLOT,p.wo+((size_t)cta*NOU+warp)*F_OU,F_OU,wfull+8*warp,pol);}if(isA){for(int c=tid;c<T*32;c+=256)f_cpa16(SB+(c>>5)*128+f_sw(c>>5,(c&31)*4),p.s+(size_t)(c>>5)*F_HID+ai*128+(c&31)*4);if(tid<96){const int v=tid>>5,c=(tid&31)*4;f_cpa16((v==0?AL:v==1?BE:G1)+c,(v==0?p.al:v==1?p.be:p.g1)+ai*128+c);}}if(tid<8)f_cpa16(GP+tid*4,p.gpre+cta*32+tid*4);else if(tid<16)f_cpa16(SCP+(tid-8)*4,p.scp+cta*32+(tid-8)*4);if(warp<4&&lane<4)f_cpa16(SCO+warp*16+lane*4,p.sco+cta*64+warp*16+lane*4);if(tid==0){asm volatile("griddepcontrol.wait;":::"memory");s_epoch=*(volatile unsigned*)(p.flags+128)+1u;f_arrive(eready);}
#pragma unroll
for(int t=0;t<MT;++t)acc[t][0]=acc[t][1]=acc[t][2]=acc[t][3]=0.f;{const uint32_t wa=wr0+warp*F_BLK+lane*16;const uint32_t x0=g8*128+(((q*2)^g8)<<4),x1=g8*128+(((q*2+1)^g8)<<4);F_PWAIT();asm volatile("barrier.cluster.wait;":::"memory");f_pstart(pt,f_smem(PBO));
#pragma unroll 1
for(int i=0;i<NOU;++i){const int ws=i%S,k=i,xs=k%XR;f_wait(wfull+8*ws,(i/S)&1);f_wait(xfull+8*xs,(k/XR)&1);if(i==0&&tid==0)F_TR(1);const uint32_t xb=xr0+xs*XSLOT+(warp>>2)*(MT*1024);f_block<MT>(acc,wa+ws*F_WSLOT,xb+x0,xb+x1,dep,i,pt,f_smem(PBO));f_arrive(wempty+8*ws+(dep&p.zero));f_arrive(xempty+8*xs+(dep&p.zero));}}{if(tid==0)F_TR(2);f_cpa_wait();f_cbar();if(tid==0)F_TR(24);if(warp>=4){
#pragma unroll
for(int t=0;t<MT;++t)red[((warp-4)*MT+t)*32+lane]=make_float4(acc[t][0],acc[t][1],acc[t][2],acc[t][3]);}f_cbar();if(tid==0)F_TR(25);if(warp<4){const int col=warp*16+g8;const float sc0=SCO[col],sc1=SCO[col+8];float v[MT][4];
#pragma unroll
for(int t=0;t<MT;++t){const float4 u=red[(warp*MT+t)*32+lane];v[t][0]=f_bf16r((acc[t][0]+u.x)*sc0);v[t][1]=f_bf16r((acc[t][1]+u.y)*sc0);v[t][2]=f_bf16r((acc[t][2]+u.z)*sc1);v[t][3]=f_bf16r((acc[t][3]+u.w)*sc1);}if(isA){
#pragma unroll
for(int t=0;t<MT;++t){const int tok=t*8+2*q;AB[tok*128+f_sw(tok,col)]=v[t][0];AB[(tok+1)*128+f_sw(tok+1,col)]=v[t][1];AB[tok*128+f_sw(tok,col+8)]=v[t][2];AB[(tok+1)*128+f_sw(tok+1,col+8)]=v[t][3];}}else{const uint32_t ra=f_mapa(f_smem(AB),0),rb=f_mapa(bready,0);
#pragma unroll
for(int t=0;t<MT;++t){const int tok=t*8+2*q;f_sta(ra+(tok*128+f_sw(tok,64+col))*4,v[t][0],rb);f_sta(ra+((tok+1)*128+f_sw(tok+1,64+col))*4,v[t][1],rb);f_sta(ra+(tok*128+f_sw(tok,72+col))*4,v[t][2],rb);f_sta(ra+((tok+1)*128+f_sw(tok+1,72+col))*4,v[t][3],rb);}if(tid==0)F_TR(18);}}}{f_cbar();if(tid==0)f_arrive(qready+8);}if(isA){asm volatile("griddepcontrol.wait;":::"memory");f_cbar();f_wait_cl(bready,0);const unsigned E=s_epoch;if(tid==0)F_TR(17);{constexpr int L=32/MT;const int t=tid/L,ch=tid%L;float q0=0.f,q1=0.f,q2=0.f,q3=0.f;if(t<T){
#pragma unroll 2
for(int c=ch;c<128;c+=L){const float a=AB[t*128+f_sw(t,c)],u=AL[c]*SB[t*128+f_sw(t,c)],v=BE[c]*a;q0=fmaf(a,a,q0);q1=fmaf(u,u,q1);q2=fmaf(u,v,q2);q3=fmaf(v,v,q3);}}
#pragma unroll
for(int o=1;o<L;o<<=1){q0+=__shfl_xor_sync(0xffffffffu,q0,o);q1+=__shfl_xor_sync(0xffffffffu,q1,o);q2+=__shfl_xor_sync(0xffffffffu,q2,o);q3+=__shfl_xor_sync(0xffffffffu,q3,o);}if(ch==0&&t<T){VALS[t*4]=q0;VALS[t*4+1]=q1;VALS[t*4+2]=q2;VALS[t*4+3]=q3;}}f_cbar();bool xa_=false;if(f_xa(VALS,T*4,p.xch+F_XACC,E,SUMS,ai,64,p.exp&4096)){xa_=true;if(T>=32)f_xch2(VALS,T*4,p.xch,p.xch+8*32*F_NCTA,E,SUMS,ai,64);else f_xch(VALS,T*4,p.xch,E,SUMS,ai,64);}if(tid<T)f_norms(SUMS+tid*4,RS+tid,RS2+tid,FB+tid);if(f_bor(tid<T&&FB[tid])&&!(p.exp&128)){if(!xa_){if(T>=32)f_xch2(VALS,T*4,p.xch,p.xch+8*32*F_NCTA,E,SUMS,ai,64);else f_xch(VALS,T*4,p.xch,E,SUMS,ai,64);if(tid<T)f_norms(SUMS+tid*4,RS+tid,RS2+tid,FB+tid);f_cbar();}f_fbfix(AL,SB,BE,AB,RS,RS2,FB,VALS,SUMS,T,p.xch+7*32*F_NCTA,E,ai,p.flags);}if(tid==0)F_TR(3);{const int hrow=(int)(E&1u)*32;
#pragma unroll 1
for(int g=tid;g<TT*32;g+=256){const int t=g>>5,c0=(g&31)*4;uint32_t w0=0u,w1=0u;if(t<T){float v[4];f_hgrp(AB,SB,AL,BE,t,c0,RS[t],v);const float r2=RS2[t];const float4 g0=*reinterpret_cast<const float4*>(G1+c0);w0=f_pk2(__fmul_rn(__fmul_rn(v[0],r2),g0.x),__fmul_rn(__fmul_rn(v[1],r2),g0.y));w1=f_pk2(__fmul_rn(__fmul_rn(v[2],r2),g0.z),__fmul_rn(__fmul_rn(v[3],r2),g0.w));w0&=~(__vcmpeq2(w0,0xffffffffu)&0x80008000u);w1&=~(__vcmpeq2(w1,0xffffffffu)&0x80008000u);}asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(p.h+(size_t)(hrow+t)*F_HID+ai*128+c0),"r"(w0),"r"(w1):"memory");}f_cbar();if(tid==0){F_TR(23);F_TR(5);f_arrive((qready+16+8*XR));f_rarrive_x(f_mapa((qready+16+8*XR),1));}}
#pragma unroll 1
for(int g=tid;g<T*32;g+=256){const int t=g>>5,c0=(g&31)*4;float v[4];f_hgrp(AB,SB,AL,BE,t,c0,RS[t],v);*reinterpret_cast<float4*>(p.s1+(size_t)t*F_HID+ai*128+c0)=make_float4(v[0],v[1],v[2],v[3]);}}float pacc[2][MT][4];float racc4[MT][4];
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int t=0;t<MT;++t)pacc[rt][t][0]=pacc[rt][t][1]=pacc[rt][t][2]=pacc[rt][t][3]=0.f;
#pragma unroll
for(int t=0;t<MT;++t)racc4[t][0]=racc4[t][1]=racc4[t][2]=racc4[t][3]=0.f;{const int rp=warp>>2,kb=(warp>>1)&1,s=warp&1;const uint32_t wa=wr0+(4*kb+2*rp)*F_BLK+lane*16;const uint32_t xo=kb*(MT*1024)+g8*128+(((q*2+s)^g8)<<4);const uint32_t rwo=F_RW+((((kb*2+s)*4+(g8&3))*4+q)*2+rp)*16;const bool rlo=g8<4;f_pstart(pt,f_smem(PBP));for(int j=0;j<NP;++j){const int i=NOU+j,ws=i%S,xi=NOX+j,xs=xi%XR;f_wait(wfull+8*ws,(i/S)&1);if constexpr(!MB)f_wait(xfull+8*xs,(xi/XR)&1);const uint32_t wsb=wr0+ws*F_WSLOT,xsb=xr0+xs*XSLOT;if(j==0&&tid==0)F_TR(6);if(j==28)asm volatile("griddepcontrol.launch_dependents;":::"memory");uint4 b[MT];f_pblock<MT>(pacc,wa+ws*F_WSLOT,s,xsb+xo,b,dep,j,pt,f_smem(PBP));{const uint4 wv=f_lds128(wsb+rwo);dep^=wv.x;uint32_t h0,m0,l0,h1,m1,l1,h2,m2,l2,h3,m3,l3;f_rsplit(__uint_as_float(wv.x),h0,m0,l0);f_rsplit(__uint_as_float(wv.y),h1,m1,l1);f_rsplit(__uint_as_float(wv.z),h2,m2,l2);f_rsplit(__uint_as_float(wv.w),h3,m3,l3);const uint32_t ra0=f_prmt(rlo?h0:m0,rlo?h1:m1,0x7632),ra2=f_prmt(rlo?h2:m2,rlo?h3:m3,0x7632);const uint32_t ra1=rlo?f_prmt(l0,l1,0x7632):0u,ra3=rlo?f_prmt(l2,l3,0x7632):0u;
#pragma unroll
for(int t=0;t<MT;++t)f_mma(racc4[t],ra0,ra1,ra2,ra3,rp?b[t].z:b[t].x,rp?b[t].w:b[t].y);}
if(j==16&&tid==0)F_TR(7);
f_arrive(wempty+8*ws+(dep&p.zero));if constexpr(!MB)f_arrive(xempty+8*xs+(dep&p.zero));}}asm volatile("griddepcontrol.launch_dependents;":::"memory");if(tid==0)F_TR(8);f_cbar();
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int t=0;t<MT;++t)red[((warp*2+rt)*MT+t)*32+lane]=make_float4(pacc[rt][t][0],pacc[rt][t][1],pacc[rt][t][2],pacc[rt][t][3]);float*LRW=AB+1024;
#pragma unroll
for(int t=0;t<MT;++t){const float m0=__shfl_xor_sync(0xffffffffu,racc4[t][0],16),m1=__shfl_xor_sync(0xffffffffu,racc4[t][1],16);if(g8<4){LRW[(warp*4+g8)*32+t*8+2*q]=(racc4[t][0]+racc4[t][2])+m0;LRW[(warp*4+g8)*32+t*8+2*q+1]=(racc4[t][1]+racc4[t][3])+m1;}}const unsigned E=s_epoch;f_cbar();float rmine=0.f;float*RH=reinterpret_cast<float*>(RECV+256);if(tid<128){const int rp=tid>>6,e=(tid>>5)&1,t=tid&31;float r=LRW[(0*4+2*rp+e)*32+t];
#pragma unroll
for(int w=1;w<8;++w)r+=LRW[(w*4+2*rp+e)*32+t];rmine=r;if(e!=rk)f_sta(f_mapa(f_smem(RH+rp*32+t),rk^1),r,f_mapa(rready,rk^1));}const int ln=tid&31,tt=(tid>>5)%MT,rtl=tid/(32*MT);const int rpo=rk^1;{float4 v=red[(((4*rpo)*2+rtl)*MT+tt)*32+ln];
#pragma unroll
for(int w=1;w<4;++w){const float4 u=red[(((4*rpo+w)*2+rtl)*MT+tt)*32+ln];v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;}const uint32_t ra=f_mapa(f_smem(RECV+tid),rk^1),rb=f_mapa(pready,rk^1);const float v0=v.x,v1=v.y,v2=v.z,v3=v.w;asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(v0),"f"(v1),"f"(v2),"f"(v3),"r"(rb):"memory");}float4 mine=red[(((4*rk)*2+rtl)*MT+tt)*32+ln];
#pragma unroll
for(int w=1;w<4;++w){const float4 u=red[(((4*rk+w)*2+rtl)*MT+tt)*32+ln];mine.x+=u.x;mine.y+=u.y;mine.z+=u.z;mine.w+=u.w;}if(tid<128&&((tid>>5)&1)==rk){const int rp=tid>>6,e=(tid>>5)&1,t=tid&31;f_wait_cl(rready,0);const float o1=RH[rp*32+t];const float lz=rk==0?rmine+o1:o1+rmine;const float zz=lz*0.1767766952966369f;const float sz=rul_rcp(1.f+__expf(-zz));if(t<T)f_put(p.xch+F_XL2+t*512+(4*ai+2*rp+e)*2,sz,E);}f_wait_cl(pready,0);float*P=AB;{const float4 o=RECV[tid];const float4 v=rk==0?make_float4(mine.x+o.x,mine.y+o.y,mine.z+o.z,mine.w+o.w):make_float4(o.x+mine.x,o.y+mine.y,o.z+mine.z,o.w+mine.w);const int tok=tt*8+2*(ln&3),col=rtl*16+(ln>>2);const float sc0=SCP[col],sc1=SCP[col+8];P[tok*32+col]=f_bf16r(v.x*sc0);P[(tok+1)*32+col]=f_bf16r(v.y*sc0);P[tok*32+col+8]=f_bf16r(v.z*sc1);P[(tok+1)*32+col+8]=f_bf16r(v.w*sc1);}f_cbar();if(tid==0)F_TR(20);{float vq[4];
#pragma unroll
for(int k=0;k<4;++k){const int t=warp+8*k;const float a0=t<T?P[t*32+lane]:0.f;vq[k]=a0*a0;}
#pragma unroll
for(int o=16;o;o>>=1){
#pragma unroll
for(int k=0;k<4;++k)vq[k]+=__shfl_xor_sync(0xffffffffu,vq[k],o);}if(lane==0){
#pragma unroll
for(int k=0;k<4;++k)if(warp+8*k<T)VALS[warp+8*k]=vq[k];}}f_cbar();if(f_xa(VALS,T,p.xch+F_XACC+2*264,E,SUMS,cta,128,p.exp&4096)){float*V2=reinterpret_cast<float*>(RECV+272);if(tid<32)f_sta(f_mapa(f_smem(V2+tid),rk^1),tid<T?VALS[tid]:0.f,f_mapa(qready,rk^1));f_wait_cl(qready,0);if(tid<T)VALS[tid]=rk==0?VALS[tid]+V2[tid]:V2[tid]+VALS[tid];f_cbar();f_xch(VALS,T,p.xch+4*32*F_NCTA,E,SUMS,ai,64,rk==0);}if(tid<T)RS[tid]=rsqrtf(SUMS[tid]*(1.f/4096.f)+1e-5f);f_cbar();if(tid==0){F_TR(9);if(cta==0)*(volatile unsigned*)(p.flags+128)=E;}asm volatile("griddepcontrol.launch_dependents;":::"memory");if(tid<T*4){const int t=tid>>2,c0=(tid&3)*8;const float r=RS[t];const float4 a0=*reinterpret_cast<const float4*>(P+t*32+c0),a1=*reinterpret_cast<const float4*>(P+t*32+c0+4);const float4 g0=*reinterpret_cast<const float4*>(GP+c0),g1=*reinterpret_cast<const float4*>(GP+c0+4);const uint32_t w0=f_pk2(__fmul_rn(a0.x,__fmul_rn(r,g0.x)),__fmul_rn(a0.y,__fmul_rn(r,g0.y)));const uint32_t w1=f_pk2(__fmul_rn(a0.z,__fmul_rn(r,g0.z)),__fmul_rn(a0.w,__fmul_rn(r,g0.w)));const uint32_t w2=f_pk2(__fmul_rn(a1.x,__fmul_rn(r,g1.x)),__fmul_rn(a1.y,__fmul_rn(r,g1.y)));const uint32_t w3=f_pk2(__fmul_rn(a1.z,__fmul_rn(r,g1.z)),__fmul_rn(a1.w,__fmul_rn(r,g1.w)));asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"::"l"(p.x+(size_t)t*4096+cta*32+c0),"r"(w0),"r"(w1),"r"(w2),"r"(w3):"memory");}if(tid==0)F_TR(10);}static PFN_cuTensorMapEncodeTiled_v12000 f_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&encode),12000,cudaEnableDefault,&q));TORCH_CHECK(q==cudaDriverEntryPointSuccess&&encode,"cuTensorMapEncodeTiled not available");}return encode;}static CUtensorMap f_xmap(const void*ptr,int rows,int k,int box_rows,int box_kb){CUtensorMap map;const cuuint64_t dims[3]={64,(cuuint64_t)rows,(cuuint64_t)(k/64)};const cuuint64_t strides[2]={(cuuint64_t)k*2,128};const cuuint32_t box[3]={64,(cuuint32_t)box_rows,(cuuint32_t)box_kb};const cuuint32_t es[3]={1,1,1};const CUresult r=f_encode_fn()(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(ptr),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed: ",(int)r);return map;}
template<int MT>
static void f_front_launch(const CUtensorMap&om,const CUtensorMap&hm,const FrontParams&p0,bool pdl,cudaStream_t stream){
constexpr u64 cva=0ull;FrontParams p=p0;p.code=cva;p.code_slice=640;constexpr int SMEM=f_smem_bytes<MT>();static bool init=false;if(!init){
C10_CUDA_CHECK(cudaFuncSetAttribute(d32c_front_kernel<MT>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));
C10_CUDA_CHECK(cudaFuncSetAttribute(d32c_front_kernel<MT>,cudaFuncAttributePreferredSharedMemoryCarveout,
cudaSharedmemCarveoutMaxShared));init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(F_NCTA);cfg.blockDim=dim3(F_THREADS);cfg.dynamicSmemBytes=SMEM;cfg.stream=stream;cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=2;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=pdl?2:1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,d32c_front_kernel<MT>,om,hm,p));
}void d32_front_run(torch::Tensor og,torch::Tensor s,torch::Tensor ls,torch::Tensor wo,torch::Tensor wp,torch::Tensor sco,torch::Tensor scp,torch::Tensor pbo,torch::Tensor pbp,torch::Tensor al,torch::Tensor be,torch::Tensor g1,torch::Tensor gpre,torch::Tensor bias,torch::Tensor s1,torch::Tensor h,torch::Tensor xch,torch::Tensor flags,torch::Tensor ids,torch::Tensor lids,torch::Tensor tw,torch::Tensor x,int64_t pdl,torch::Tensor trace,int64_t exp){const int T=og.size(0);TORCH_CHECK(T>=17&&T<=32&&og.size(1)==1024&&og.is_contiguous()&&og.scalar_type()==at::kBFloat16,"dlf32: 17 <= T <= 32 only");TORCH_CHECK(s.is_contiguous()&&s.size(0)==T&&s.size(1)==F_HID);const int mt=4;const CUtensorMap om=f_xmap(og.data_ptr(),T,1024,8*mt,2);const CUtensorMap hm=f_xmap(h.data_ptr(),64,F_HID,8*mt,2);TORCH_CHECK(h.numel()>=64LL*F_HID);FrontParams p;p.wo=(const uint8_t*)wo.data_ptr();p.wp=(const uint8_t*)wp.data_ptr();TORCH_CHECK(wo.numel()==128LL*8*F_OU&&wp.numel()==128LL*32*F_WSLOT,"dlf: packed weights of the wrong format");TORCH_CHECK(pbo.numel()==128*PB_WORDS&&pbp.numel()==128*PB_WORDS);p.sco=sco.data_ptr<float>();p.scp=scp.data_ptr<float>();p.pbo=pbo.data_ptr<int>();p.pbp=pbp.data_ptr<int>();p.s=s.data_ptr<float>();p.al=al.data_ptr<float>();p.be=be.data_ptr<float>();p.g1=g1.data_ptr<float>();p.gpre=gpre.data_ptr<float>();p.bias=bias.data_ptr<float>();p.ls=ls.data_ptr<int>();p.s1=s1.data_ptr<float>();p.h=(bf16*)h.data_ptr();p.xch=(u64*)xch.data_ptr<int64_t>();p.flags=(unsigned*)flags.data_ptr<int>();p.ids=ids.data_ptr<int>();p.lids=lids.data_ptr<int>();p.tw=tw.data_ptr<float>();p.x=(bf16*)x.data_ptr();p.T=T;p.zero=0;p.exp=(int)exp;p.trace=trace.numel()>=F_NCTA*32?(u64*)trace.data_ptr<int64_t>():nullptr;cudaStream_t stream=at::cuda::getCurrentCUDAStream();
f_front_launch<4>(om,hm,p,pdl!=0,stream);
}template<int MT,bool C>__global__ void __launch_bounds__(256,1)d32c_probe_kernel(const uint8_t*w,int ustride,int nu,const int*pbg,float*out,int c0){constexpr int BLK=C?1536:2048;extern __shared__ __align__(1024)uint8_t dsm[];const uint32_t sbase=f_smem(dsm);const uint32_t base=(sbase+1023u)&~1023u;uint8_t*g=dsm+(base-sbase);const uint32_t xs=base,wsl=base+MT*1024,pbs=wsl+8*BLK;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,cta=blockIdx.x;for(int i=tid;i<MT*256;i+=256)reinterpret_cast<uint32_t*>(g)[i]=0u;int*pb=reinterpret_cast<int*>(g+MT*1024+8*BLK);for(int i=tid;i<PB_WORDS;i+=256)pb[i]=pbg[(size_t)cta*PB_WORDS+i];__syncthreads();if(tid<8*MT&&c0+tid<64){const int c=c0+tid;reinterpret_cast<bf16*>(g)[(tid*128+(((c>>3)^(tid&7))<<4)+(c&7)*2)/2]=__float2bfloat16_rn(1.f);}__syncthreads();Patch pt;f_pstart(pt,pbs);const int g8=lane>>2,q=lane&3;const uint32_t x0=g8*128+(((q*2)^g8)<<4),x1=g8*128+(((q*2+1)^g8)<<4);for(int u=0;u<nu;++u){__syncthreads();const uint4*src=reinterpret_cast<const uint4*>(w+((size_t)cta*nu+u)*ustride);for(int i=tid;i<8*BLK/16;i+=256)reinterpret_cast<uint4*>(g+MT*1024)[i]=src[i];__syncthreads();float acc[MT][4];
#pragma unroll
for(int t=0;t<MT;++t)acc[t][0]=acc[t][1]=acc[t][2]=acc[t][3]=0.f;uint32_t dep=0;f_block<MT,C>(acc,wsl+warp*BLK+lane*16,xs+x0,xs+x1,dep,u,pt,pbs);float*o=out+(((size_t)cta*nu+u)*8+warp)*(8*MT*16);
#pragma unroll
for(int t=0;t<MT;++t){const int tok=t*8+2*q;o[tok*16+g8]=acc[t][0];o[(tok+1)*16+g8]=acc[t][1];o[tok*16+g8+8]=acc[t][2];o[(tok+1)*16+g8+8]=acc[t][3];}}}template<int MT,bool C>__global__ void __launch_bounds__(256,1)d32c_pprobe_kernel(const uint8_t*w,int ustride,int nu,const int*pbg,float*out,int c0){constexpr int BLK=C?1536:2048;extern __shared__ __align__(1024)uint8_t dsm[];const uint32_t sbase=f_smem(dsm);const uint32_t base=(sbase+1023u)&~1023u;uint8_t*g=dsm+(base-sbase);const uint32_t xs=base,wsl=base+MT*1024,pbs=wsl+8*BLK;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,cta=blockIdx.x;for(int i=tid;i<MT*256;i+=256)reinterpret_cast<uint32_t*>(g)[i]=0u;int*pb=reinterpret_cast<int*>(g+MT*1024+8*BLK);for(int i=tid;i<PB_WORDS;i+=256)pb[i]=pbg[(size_t)cta*PB_WORDS+i];__syncthreads();if(tid<8*MT&&c0+tid<64){const int c=c0+tid;reinterpret_cast<bf16*>(g)[(tid*128+(((c>>3)^(tid&7))<<4)+(c&7)*2)/2]=__float2bfloat16_rn(1.f);}__syncthreads();Patch pt;f_pstart(pt,pbs);const int g8=lane>>2,q=lane&3,rp=warp>>2,kb=(warp>>1)&1,s=warp&1;const uint32_t xo=g8*128+(((q*2+s)^g8)<<4);for(int u=0;u<nu;++u){__syncthreads();const uint4*src=reinterpret_cast<const uint4*>(w+((size_t)cta*nu+u)*ustride);for(int i=tid;i<8*BLK/16;i+=256)reinterpret_cast<uint4*>(g+MT*1024)[i]=src[i];__syncthreads();float acc[2][MT][4];
#pragma unroll
for(int rt=0;rt<2;++rt)
#pragma unroll
for(int t=0;t<MT;++t)acc[rt][t][0]=acc[rt][t][1]=acc[rt][t][2]=acc[rt][t][3]=0.f;uint32_t dep=0;uint4 b[MT];f_pblock<MT,C>(acc,wsl+(4*kb+2*rp)*BLK+lane*16,s,xs+xo,b,dep,u,pt,pbs);
#pragma unroll
for(int rt=0;rt<2;++rt){float*o=out+((((size_t)cta*nu+u)*8+warp)*2+rt)*(8*MT*16);
#pragma unroll
for(int t=0;t<MT;++t){const int tok=t*8+2*q;o[tok*16+g8]=acc[rt][t][0];o[(tok+1)*16+g8]=acc[rt][t][1];o[tok*16+g8+8]=acc[rt][t][2];o[(tok+1)*16+g8+8]=acc[rt][t][3];}}}}template<int MT,bool C>static void f_probe_launch(const torch::Tensor&w,int ustride,int nu,const torch::Tensor&pb,torch::Tensor&out,int c0){constexpr int SMEM=1024+MT*1024+8*(C?1536:2048)+PB_WORDS*4;C10_CUDA_CHECK(cudaFuncSetAttribute(d32c_probe_kernel<MT,C>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));d32c_probe_kernel<MT,C><<<(int)pb.size(0),256,SMEM,at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(),ustride,nu,pb.data_ptr<int>(),out.data_ptr<float>(),c0);C10_CUDA_CHECK(cudaGetLastError());}template<int MT,bool C>static void f_pprobe_launch(const torch::Tensor&w,int ustride,int nu,const torch::Tensor&pb,torch::Tensor&out,int c0){constexpr int SMEM=1024+MT*1024+8*(C?1536:2048)+PB_WORDS*4;C10_CUDA_CHECK(cudaFuncSetAttribute(d32c_pprobe_kernel<MT,C>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));d32c_pprobe_kernel<MT,C><<<(int)pb.size(0),256,SMEM,at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(),ustride,nu,pb.data_ptr<int>(),out.data_ptr<float>(),c0);C10_CUDA_CHECK(cudaGetLastError());}void d32_probe_run(torch::Tensor w,int64_t ustride,int64_t nu,torch::Tensor pb,torch::Tensor out,int64_t mt,int64_t c0,int64_t comp,int64_t pool){TORCH_CHECK(w.is_contiguous()&&pb.is_contiguous()&&out.is_contiguous()&&pb.size(1)==PB_WORDS);TORCH_CHECK(w.numel()==pb.size(0)*nu*ustride&&out.numel()==pb.size(0)*nu*8*8*mt*16*(pool?2:1));TORCH_CHECK(ustride==8*(comp?1536:2048)&&mt==4,"dlf32 probes: MT 4 only");if(pool){if(comp)f_pprobe_launch<4,true>(w,(int)ustride,(int)nu,pb,out,(int)c0);else f_pprobe_launch<4,false>(w,(int)ustride,(int)nu,pb,out,(int)c0);}else{if(comp)f_probe_launch<4,true>(w,(int)ustride,(int)nu,pb,out,(int)c0);else f_probe_launch<4,false>(w,(int)ustride,(int)nu,pb,out,(int)c0);}}
""";_D32_EXT=None;_D32_EXTS={};D32_RAW=False;D32_VERIFY=True;_D32_MAX_ESC=32;_D32_C0=112;D32_DEFS=""
def d32_ext(raw=False):
 global _D32_EXT
 if raw not in _D32_EXTS:
  major,minor=_d32_torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=_d32_os.environ.get("TORCH_CUDA_ARCH_LIST");_d32_os.environ["TORCH_CUDA_ARCH_LIST"]=arch
  try:src=D32_DEFS+("#define DLFC_RAW 1\n"if raw else"")+_D32_CUDA;tag=_d32_hashlib.sha1((_D32_CPP+src).encode()).hexdigest()[:10];_D32_EXTS[raw]=_d32_load_inline(name=f"dlf32c{'r' if raw else ''}_{major}{minor}_{tag}x255",cpp_sources=_D32_CPP,cuda_sources=src,functions=["d32_front_run","d32_probe_run"],extra_cuda_cflags=["-O3","-lineinfo","--maxrregcount=255"])
  finally:
   if saved is None:_d32_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_d32_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 if not raw:_D32_EXT=_D32_EXTS[False]
 return _D32_EXTS[raw]
def _d32_frag(w):lead=w.shape[:-2];n=len(lead);v=w.reshape(*lead,2,8,4,2,2,2,2);return v.permute(*range(n),n+3,n+4,n+1,n+2,n+5,n+0,n+6).contiguous()
def _d32_cfrag(w):lead=w.shape[:-2];n=len(lead);v=w.reshape(*lead,2,8,4,2,2,2,2);return v.permute(*range(n),n+3,n+1,n+2,n+4,n+5,n+0,n+6)
def _d32_blk_o(t):return t.reshape(128,4,16,8,2,64).permute(0,3,4,1,2,5).reshape(128,8,8,16,64)
def _d32_blk_p(t):return t.reshape(64,4,16,2,32,2,64).permute(0,3,4,5,1,2,6).reshape(128,32,8,16,64)
def _d32_blk_sl(t):return t.reshape(64,16,8,8,64).permute(0,2,3,1,4)
def _d32_blk_fu(t):return t.reshape(128,4,16,32,2,64).permute(0,3,4,1,2,5).reshape(128,32,8,16,64)
_D32_HPOS={(0,0,0):8,(0,0,1):24,(1,0,0):0,(1,0,1):16,(0,1,0):12,(0,1,1):28,(1,1,0):4,(1,1,1):20}
def _d32_codes(w):
 u=w.contiguous().view(_d32_torch.int16).to(_d32_torch.int32)&0xFFFF;s=u>>15;e=(u>>7)&0xFF;mant=u&0x7F;base=(e.amax(dim=1)-15).clamp(min=0)
 if int(base.min())-_D32_C0<-120 or int(base.max())-_D32_C0>120:return None
 off=e-base[:,None];esc=off<0;z=_d32_torch.zeros_like(off);return _d32_torch.where(esc,z,off),_d32_torch.where(esc,z,s),_d32_torch.where(esc,z,mant),base,esc
_D32_PBW=768
def _d32_compress(w,blk,remap=False):
 n,k=w.shape;dev=w.device;T_=_d32_torch;codes=_d32_codes(w)
 if codes is None:return None
 off,s,mant,base,esc=codes;lt=_d32_cfrag(blk(((off&1)<<7)|mant));cta,nu=lt.shape[0],lt.shape[1];L=lt.reshape(cta,nu,8,1024).to(T_.uint8);hn=_d32_cfrag(blk(off>>1)).to(T_.int64);hs=_d32_cfrag(blk(s)).to(T_.int64);hw=T_.zeros(cta,nu,8,2,8,4,2,dtype=T_.int64,device=dev)
 for(pp,hh,bb),pos in _D32_HPOS.items():hw|=(hn[...,pp,hh,bb]<<pos)|(hs[...,pp,hh,bb]<<((pos+7)%32))
 hw=hw.permute(0,1,2,4,5,3,6).reshape(cta,nu,8,32,4);hw32=T_.where(hw>=2**31,hw-2**32,hw).to(T_.int32);H=hw32.contiguous().view(T_.uint8).reshape(cta,nu,8,512);packed=T_.cat([L,H],dim=-1).reshape(cta,nu,8*1536).contiguous();lin=blk(T_.arange(n*k,dtype=T_.int64,device=dev).reshape(n,k));assert bool((lin-lin[...,:1,:1]==(T_.arange(16,device=dev)[:,None]*k+T_.arange(64,device=dev))).all());pb=T_.zeros(cta,_D32_PBW,dtype=T_.int32,device=dev);pb[:,128]=-1;ei=esc.nonzero()
 if ei.shape[0]:
  wv=w[ei[:,0],ei[:,1]].double()*T_.pow(2.0,(_D32_C0-base[ei[:,0]]).double());wb=wv.to(T_.bfloat16)
  if not bool((wb.double()==wv).all())or not bool(((wv==0)|(wv.abs()>=2.0**-126)).all()):return None
  x16=(wb.view(T_.int16).to(T_.int64)&0xFFFF)^0x3800;inv=T_.empty(n*k,dtype=T_.int64,device=dev);inv[_d32_cfrag(lin).reshape(-1)]=T_.arange(n*k,device=dev);fi=inv[ei[:,0]*k+ei[:,1]];dims=(cta,nu,8,2,8,4,2,2,2,2);idx=[]
  for d in reversed(dims):idx.append(fi%d);fi=fi//d
  bb,h,pp,j,q,g,s_,wq,u,c=idx;lane,f,reg=g*4+q,s_*2+j,pp*2+h
  if remap:wq,f=4*((wq%4)//2)+2*(wq//4)+s_,2*(wq%2)+j
  ent={}
  for cc,ww,ll,uu,ff,rr,b_,xv in zip(c.tolist(),wq.tolist(),lane.tolist(),u.tolist(),f.tolist(),reg.tolist(),bb.tolist(),x16.tolist()):m=ent.setdefault(cc,{}).setdefault((ww,ll),{}).setdefault(uu*4+ff,[0,0,0,0]);m[rr]^=xv<<(16*b_)
  pbc=pb.cpu()
  for cc,lanes in ent.items():
   nxt=1;offs=[0]*256
   for(ww,ll),keys in sorted(lanes.items()):
    offs[ww*32+ll]=nxt
    for key in sorted(keys)+[None]:
     if nxt>=128:return None
     m=keys[key]if key is not None else[0,0,0,0];pbc[cc,128+nxt]=key if key is not None else-1
     for r_ in range(4):v=m[r_];pbc[cc,256+nxt*4+r_]=v-2**32 if v>=2**31 else v
     nxt+=1
   o16=T_.tensor(offs,dtype=T_.int32);pbc[cc,:128]=(o16[0::2]|(o16[1::2]<<16))
  pb=pbc.to(dev)
 scale=T_.pow(2.0,(base-_D32_C0).double()).float();return packed,scale.contiguous(),pb.contiguous(),lin
def _d32_decode_ref(packed,scale,pb,lin,n,k,remap=False):
 T_=_d32_torch;cta,nu=packed.shape[0],packed.shape[1];blk=packed.reshape(cta,nu,8,1536);M32=0xFFFFFFFF;L=blk[...,:1024].reshape(cta,nu,8,2,32,4,4).contiguous().view(T_.int32).squeeze(-1).to(T_.int64)&M32;H=blk[...,1024:].reshape(cta,nu,8,32,4,4).contiguous().view(T_.int32).squeeze(-1).to(T_.int64)&M32
 def prmt(a,b,sel):
  src=[(a>>(8*i))&0xFF for i in range(4)]+[(b>>(8*i))&0xFF for i in range(4)];r=T_.zeros_like(a)
  for pos in range(4):r|=src[(sel>>(4*pos))&7]<<(8*pos)
  return r
 out=T_.zeros(cta,nu,8,2,32,2,4,dtype=T_.int64,device=packed.device)
 for s2 in range(2):
  for j in range(2):
   Hf=H[...,2*s2+j];H4=((Hf>>4)|(Hf<<28))&M32;Lp0,Lp1=L[...,s2,:,2*j],L[...,s2,:,2*j+1];regs=[prmt(Lp0,Hf,0x7150),prmt(Lp0,H4,0x7352),prmt(Lp1,Hf,0x6140),prmt(Lp1,H4,0x6342)]
   for i,v in enumerate(regs):out[...,s2,:,j,i]=(v&0x87FF87FF)|0x38003800
 lanes=T_.stack([out&0xFFFF,(out>>16)&0xFFFF],dim=-1);lanes=lanes.reshape(cta,nu,8,2,8,4,2,2,2,2);patched=T_.zeros_like(lanes,dtype=T_.bool);pbc=pb.cpu().to(T_.int64)&M32
 for c in range(cta):
  offs=[(int(pbc[c,i//2])>>(16*(i&1)))&0xFFFF for i in range(256)]
  for wl in range(256):
   e=offs[wl]
   if e==0:continue
   w_,l_=wl//32,wl%32
   while int(pbc[c,128+e])!=M32:
    key=int(pbc[c,128+e]);u,f=key>>2,key&3
    for r_ in range(4):
     m=int(pbc[c,256+e*4+r_])
     for b_ in range(2):
      x=(m>>(16*b_))&0xFFFF
      if x:
       if remap:ix=(c,u,4*((w_>>1)&1)+2*(w_>>2)+(f>>1),w_&1,l_>>2,l_&3,f&1,r_>>1,r_&1,b_)
       else:ix=(c,u,w_,f>>1,l_>>2,l_&3,f&1,r_>>1,r_&1,b_)
       assert int(lanes[ix])==0x3800,"dlf: escape patch on a non-zero code";lanes[ix]^=x;patched[ix]=True
    e+=1
 wq=T_.full((n*k,),-1,dtype=T_.int64,device=packed.device);pt=T_.zeros(n*k,dtype=T_.bool,device=packed.device);li=_d32_cfrag(lin).reshape(-1);wq[li]=lanes.reshape(-1);pt[li]=patched.reshape(-1);assert bool((wq>=0).all()),"dlf: packed blocks do not cover the matrix";wq,pt=wq.reshape(n,k),pt.reshape(n,k);b_n=T_.log2(scale.double()).round().long()+_D32_C0;rec=(wq&0x807F)|((((wq>>7)&0xFF)-_D32_C0+b_n[:,None])<<7)
 if bool(pt.any()):ri,ki=pt.nonzero(as_tuple=True);wv=(wq[ri,ki].to(T_.int16 if False else T_.int32).to(T_.int16).view(T_.bfloat16)).double();wv=wv*T_.pow(2.0,(b_n[ri]-_D32_C0).double());rec[ri,ki]=wv.to(T_.bfloat16).view(T_.int16).to(T_.int64)&0xFFFF
 return rec
def _d32_probe(pk,w,blk,raw,remap=False):
 T_=_d32_torch;n,k=w.shape;ext=_D32_EXT if _D32_EXT is not None else d32_ext(False);lin=blk(T_.arange(n*k,dtype=T_.int64,device=w.device).reshape(n,k));cta,nu=lin.shape[0],lin.shape[1];wbits=w.reshape(-1).view(T_.int16);bad=T_.zeros((),dtype=T_.int64,device=w.device)
 for mt in(4,):
  tt=8*mt;out=T_.empty(cta*nu*8*tt*16*(2 if remap else 1),dtype=T_.float32,device=w.device)
  for c0 in range(0,64,tt):
   ext.d32_probe_run(pk["w"],pk["w"].shape[-1],nu,pk["pb"],out,mt,c0,0 if raw else 1,1 if remap else 0);li=lin[...,c0:c0+tt].permute(0,1,2,4,3)
   if remap:o7=out.view(cta,nu,2,2,2,2,tt,16);sel=((T_.arange(tt,device=w.device)+c0)>>3)&1;o7=T_.where(sel.view(1,1,1,1,1,1,tt,1)==0,o7[:,:,:,:,0:1].expand_as(o7),o7[:,:,:,:,1:2].expand_as(o7));ov=o7[:,:,:,:,0].permute(0,1,3,2,4,5,6).reshape(cta,nu,8,tt,16)
   else:ov=out.view(cta,nu,8,tt,16)
   got=(ov.double()*pk["sc"][li//k].double()).to(T_.bfloat16).view(T_.int16);bad+=(~_zeqm(got,wbits[li])).sum()
 assert int(bad)==0,f"dlf: one-hot kernel check failed ({int(bad)} mismatches)"
def _d32_pack_w(w,blk,raw,remap=False):
 n,k=w.shape
 if not raw:
  res=_d32_compress(w,blk,remap)
  if res is None:return None
  packed,scale,pb,lin=res
  if D32_VERIFY:orig=w.view(_d32_torch.int16).to(_d32_torch.int64)&0xFFFF;assert _zeq(_d32_decode_ref(packed,scale,pb,lin,n,k,remap),orig),"dlf: lossless reconstruction failed"
  pk={"w":packed,"sc":scale,"pb":pb}
 else:wr=_d32_frag(blk(w));cta=wr.shape[0];pb=_d32_torch.zeros(cta,_D32_PBW,dtype=_d32_torch.int32,device=w.device);pb[:,128]=-1;pk={"w":wr.reshape(cta,wr.shape[1],-1).contiguous().view(_d32_torch.uint8),"sc":_d32_torch.ones(n,dtype=_d32_torch.float32,device=w.device),"pb":pb}
 if D32_VERIFY:_d32_probe(pk,w,blk,raw,remap)
 return pk
def d32_pack(o,pooler,router,router_bias,al1,be1,g1,gpre):
 dev=o.device;assert o.shape==(8192,1024)and o.dtype==_d32_torch.bfloat16;assert pooler.shape==(4096,8192)and pooler.dtype==_d32_torch.bfloat16;assert router.shape==(256,8192);o,pooler=o.contiguous(),pooler.contiguous();po=None if D32_RAW else _d32_pack_w(o,_d32_blk_o,False);pp=None if po is None else _d32_pack_w(pooler,_d32_blk_p,False,True);raw=pp is None
 if raw:po,pp=_d32_pack_w(o,_d32_blk_o,True),_d32_pack_w(pooler,_d32_blk_p,True,True)
 ext=d32_ext(raw);wr=router.float().contiguous().reshape(64,2,2,2,32,2,4,2,2,4);wr=wr.permute(0,3,4,5,7,1,2,6,8,9).contiguous();wr=wr.reshape(128,32,512).view(_d32_torch.uint8);st={"ext":ext,"raw":raw,"wo":po["w"].contiguous(),"wp":_d32_torch.cat([pp["w"],wr],dim=2).contiguous(),"sco":po["sc"],"scp":pp["sc"],"pbo":po["pb"],"pbp":pp["pb"],"al1":al1.float().contiguous(),"be1":be1.float().contiguous(),"g1":g1.float().contiguous(),"gpre":gpre.float().contiguous(),"bias":router_bias.float().contiguous(),"h":_d32_torch.full((64,8192),-1,dtype=_d32_torch.int16,device=dev).view(_d32_torch.bfloat16),"xch":_d32_torch.zeros(8*32*128+256+4*264+32*512+16,dtype=_d32_torch.int64,device=dev),"flags":_d32_torch.zeros(256,dtype=_d32_torch.int32,device=dev),"trace":_d32_torch.zeros(0,dtype=_d32_torch.int64,device=dev),};return st
def _d32_front_call(st,og,s,ls,s1,ids,lids,tw,x,pdl,exp):st["ext"].d32_front_run(og,s,ls,st["wo"],st["wp"],st["sco"],st["scp"],st["pbo"],st["pbp"],st["al1"],st["be1"],st["g1"],st["gpre"],st["bias"],s1,st["h"],st["xch"],st["flags"],ids,lids,tw,x,pdl,st["trace"],exp)
D32_PDL=True;D32_EXP=0
def d32_front(og,s,local_start,st):t=og.shape[0];dev=og.device;s1=_d32_torch.empty((t,8192),dtype=_d32_torch.float32,device=dev);ids=_d32_torch.empty((t,8),dtype=_d32_torch.int32,device=dev);lids=_d32_torch.empty((t,8),dtype=_d32_torch.int32,device=dev);tw=_d32_torch.empty((t,8),dtype=_d32_torch.float32,device=dev);x=_d32_torch.empty((t,4096),dtype=_d32_torch.bfloat16,device=dev);_d32_front_call(st,og.contiguous(),s.contiguous(),local_start,s1,ids,lids,tw,x,1 if D32_PDL else 0,D32_EXP);return s1,ids,lids,tw,x
import hashlib;import math;import os;import threading;from typing import TypedDict;import torch;from torch.utils.cpp_extension import load_inline
class ad_Config(TypedDict):batch:int;q_len:int;num_q_heads:int;num_kv_heads:int;head_dim:int;page_size:int;window:int;rope_theta:float;qk_scale_factor:float;sm_scale:float;kv_scale:float
class ad_Inputs(TypedDict):qkv:torch.Tensor;positions:torch.Tensor;cache_loc:torch.Tensor;cache_seqlens:torch.Tensor;cu_seqlens_q:torch.Tensor;scheduler_metadata:torch.Tensor|None;k_cache:torch.Tensor;v_cache:torch.Tensor;k_scale:torch.Tensor;v_scale:torch.Tensor;page_table:torch.Tensor;seq_lens:torch.Tensor;config:ad_Config
ad_AD_NOGATE=0;ad_AD_QSPLIT=1;ad_AD_QSPLIT_AT8=0;ad_AD_QS_ATS_L1=0;ad_AD_QS_ATS_L8=1;ad_AD_QS_SWQ1=1;ad_AD_QS_SWQ8=1;ad_AD_QS_ADBW=1;ad_AD_QS_A8=1;ad_AD_QS_A1=1;ad_AD_QS_Q8X=1;ad_AD_QS_MUSE=1
def ad__adq8x_wgmma_src():
 out=[]
 for n in(64,128):nd=n//2;regs=",".join(f"%{i}"for i in range(nd));outs=", ".join(f'"+f"(d[{i}])'for i in range(nd));out.append(f"AQ_DEV void aq_qk{n}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, int acc) {{\n"f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{nd + 5}, 0;\\n"\n'f'    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1;\\n}}\\n"\n'f'    : {outs}\n'f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'f"}}\n")
 regs=",".join(f"%{i}"for i in range(36));outs=", ".join(f'"+f"(d[{i}])'for i in range(36));out.append("AQ_DEV void aq_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"'  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'f'    : {outs}\n''    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'"}\n");return"".join(out)
ad__ADQ8X_CPP=r"""
#include <torch/extension.h>
void adq8x_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,int64_t dbg,torch::Tensor trace,int64_t nogate);
""";ad__ADQ8X_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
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
struct AQParams{const bf16*qkv;const int64_t*cache_loc;uint8_t*kc;uint8_t*vc;const float*k_scale;const float*v_scale;const int*page_table;const int*seq_lens;const float*inv_freq;float*part;float*lse;bf16*out;int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;int pen;float scale2;int dbg;long long*trace;};AQ_DEV uint32_t aq_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}AQ_DEV void aq_cp16(uint32_t dst,const void*src,int n){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(n):"memory");}AQ_DEV void aq_cp16f(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src):"memory");}AQ_DEV void aq_cp_arrive(uint32_t bar){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(bar):"memory");}AQ_DEV void aq_mbar_init(uint32_t bar,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(n):"memory");}AQ_DEV void aq_mbar_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(bar):"memory");}AQ_DEV bool aq_try_wait(uint32_t bar,int par){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(par):"memory");return ok!=0;}AQ_DEV void aq_wait(uint32_t bar,int par){while(!aq_try_wait(bar,par)){}}AQ_DEV void aq_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}AQ_DEV void aq_bar(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}AQ_DEV void aq_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}AQ_DEV void aq_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>AQ_DEV void aq_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}template<int N>AQ_DEV void aq_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("":"+f"(x[i])::"memory");}AQ_DEV void aq_pinp(uint32_t(&x)[4][4]){
#pragma unroll
for(int i=0;i<4;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("":"+r"(x[i][j])::"memory");}AQ_DEV void aq_pinq(uint32_t(&x)[2][4]){
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("":"+r"(x[i][j])::"memory");}AQ_DEV uint64_t aq_desc(uint32_t saddr,uint32_t lbo16){return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|(64ull<<32)|(1ull<<62);}AQ_DEV void aq_sts128(uint32_t a,uint4 v){asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"::"r"(a),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}AQ_DEV void aq_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n"::"r"(a),"r"(v):"memory");}AQ_DEV float aq_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}AQ_DEV uint32_t aq_f2_e4m3x2(float lo,float hi){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return(uint32_t)r;}
#if ADQ8X_QSPLIT
AQ_DEV uint32_t aq_qlo(uint32_t pk,float x0,float x1,float x2,float x3){uint32_t h01,h23;asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n":"=r"(h01),"=r"(h23):"r"(pk));const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));return aq_f2_e4m3x2(x0-f01.x,x1-f01.y)|(aq_f2_e4m3x2(x2-f23.x,x3-f23.y)<<16);}
#endif
AQ_DEV void aq_sincos(float pos,float invf,float*sn,float*cs){const float ang=__fmul_rn(pos,invf);const double k=rint((double)ang*0.15915494309189535);const float r=(float)fma(-k,6.283185307179586,(double)ang);__sincosf(r,sn,cs);}
#ifdef ADQ8X_NOWAIT
AQ_DEV void aq_pdl_wait(){}
#else
AQ_DEV void aq_pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
#endif
AQ_DEV long long aq_gtime(){long long g;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(g));return g;}@@WGMMA@@ AQ_DEV void aq_range(const AQParams&p,int seq,int&n,int&st){const int tot=seq+AQ_L;n=p.window?min(tot,p.window+AQ_L-1):tot;st=tot-n;}AQ_DEV void aq_prefix(const AQParams&p,int*offs,int*sst,int*sseq,int lane){int carry=0;for(int b0=0;b0<p.B;b0+=32){const int b=b0+lane;int n=0,st=0,seq=0;if(b<p.B){seq=p.seq_lens[b];aq_range(p,seq,n,st);}const int nw=b<p.B?n+p.pen:0;int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}if(b<p.B){offs[b]=carry+x-nw;if(sst){sst[b]=st;sseq[b]=seq;}}carry+=__shfl_sync(~0u,x,31);}if(lane==0)offs[p.B]=carry;}AQ_DEV int aq_chunk(const AQParams&p,int N){int c=(N+p.G-1)/p.G;c=(c+15)&~15;return max(p.minch,c);}AQ_DEV int aq_row(const int*ptab,int ps,int pos){if(ps==1)return __ldg(ptab+pos);return __ldg(ptab+pos/ps)*ps+pos%ps;}struct AQCur{int b,ti,nt,sg0,sg1,seq;};AQ_DEV void aq_cur_set(AQCur&c,const int*offs,const int*sst,const int*sseq,int g0,int g1,int pen){c.seq=sseq[c.b];const int st=sst[c.b];const int rs0=offs[c.b]+pen;c.sg0=max(g0,rs0)-rs0+st;c.sg1=min(g1,offs[c.b+1])-rs0+st;c.nt=(c.sg1-c.sg0+127)/128;}AQ_DEV void aq_cur_adv(AQCur&c,int bend,const int*offs,const int*sst,const int*sseq,int g0,int g1,int pen){c.ti+=1;while(c.b<bend&&c.ti>=c.nt){c.ti-=c.nt;c.b++;if(c.b<bend)aq_cur_set(c,offs,sst,sseq,g0,g1,pen);}}template<int STG,int PREG,int CREG,int TR,int MODE,int PTD>__global__ void __launch_bounds__(384,1)adq8x_main(AQParams p){constexpr int TT=128;constexpr int SLOT=TT*256;constexpr int VTH=72*128;constexpr int VTB=2*VTH;extern __shared__ uint8_t aq_smem_raw[];const uint32_t raw0=aq_su32(aq_smem_raw);uint8_t*smem=aq_smem_raw+(((raw0+1023u)&~1023u)-raw0);uint8_t*vt=smem+STG*SLOT;uint64_t*bars=(uint64_t*)(vt+2*VTB);int*rowbuf=(int*)(bars+2*STG);int*offs=rowbuf+PTD*128;int*sst=offs+(p.B+1);int*sseq=sst+p.B;const uint32_t ring0=aq_su32(smem),vt0=aq_su32(vt);const uint32_t full0=aq_su32(bars),empty0=full0+8*STG;asm volatile("griddepcontrol.launch_dependents;");const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int hg=blockIdx.y,w=blockIdx.x;long long*trc=p.trace+(size_t)(blockIdx.y*AQ_TRN+blockIdx.x)*8;if(TR&&tid==0)trc[0]=aq_gtime();if(warp==0)aq_prefix(p,offs,sst,sseq,lane);for(int i=tid*16;i<4*8*128;i+=384*16){const int buf=i>>10,r=i&1023;*reinterpret_cast<uint4*>(vt+buf*VTH+64*128+r)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);}aq_fence_async();if(tid==32){for(int s=0;s<STG;s++){aq_mbar_init(full0+8*s,4*33);aq_mbar_init(empty0+8*s,8);}
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
__syncthreads();const int N=offs[p.B];const int chunk=aq_chunk(p,N);const long long g0l=(long long)w*chunk;if(g0l>=N)return;const int g0=(int)g0l,g1=min(N,g0+chunk);int blo=0;{int lo=0,hi=p.B-1;while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}blo=lo;}int bend=blo;while(bend<p.B&&offs[bend]+p.pen<g1)bend++;const int Hkv64=p.Hkv*64;if(warp<4){asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n"::"n"(PREG));const int sub=lane&7,r4=lane>>3,kb0=32*warp;const uint32_t lb0=(kb0+r4)*128+((sub^r4)<<4),lb1=(kb0+r4)*128+((sub^(r4+4))<<4);const uint8_t*kbase=p.kc+hg*128+sub*16;const long long vdelta=p.vc-p.kc;AQCur c;c.b=blo;c.ti=0;aq_cur_set(c,offs,sst,sseq,g0,g1,p.pen);const uint32_t rb0=aq_su32(rowbuf)+(kb0+lane)*4;auto key_pos=[&](const AQCur&cc)->int{const int lim=min(cc.seq,cc.sg1);return max(0,min(cc.sg0+cc.ti*TT+kb0+lane,lim-1));};AQCur f=c;auto issue_rows=[&](int ft){if(f.b<bend){const int pos=key_pos(f);const int*src=p.page_table+(long long)f.b*p.max_pages+(p.ps==1?pos:pos/p.ps);asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"::"r"(rb0+(ft%PTD)*512),"l"(src):"memory");aq_cur_adv(f,bend,offs,sst,sseq,g0,g1,p.pen);}asm volatile("cp.async.commit_group;\n":::"memory");};
#pragma unroll 1
for(int k=0;k<PTD;k++)issue_rows(k);float ksc_inv=0.f,vsc_inv=0.f;long long wsum=0;int gt=0;while(c.b<bend){asm volatile("cp.async.wait_group %0;\n"::"n"(PTD-1):"memory");int prow;asm volatile("ld.shared.u32 %0, [%1];\n":"=r"(prow):"r"(rb0+(gt%PTD)*512):"memory");if(p.ps!=1)prow=prow*p.ps+key_pos(c)%p.ps;const int slot=gt%STG;long long tw0=0;if(TR)tw0=clock64();if(gt>=STG)aq_wait(empty0+8*slot,((gt/STG)-1)&1);if(TR){wsum+=clock64()-tw0;if(blockIdx.x==0&&blockIdx.y==0&&lane==0&&warp==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+0]=clock64();}const uint32_t kd=ring0+slot*SLOT,vd=kd+TT*128;const uint32_t fb=full0+8*slot;const int tbase=c.sg0+c.ti*TT;const int ngather=min(c.seq,c.sg1)-tbase;if constexpr(!(MODE&1)){if(ngather>=TT){
#pragma unroll
for(int it=0;it<8;it++){const int row=__shfl_sync(~0u,prow,4*it+r4);const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;const uint32_t kl=(it&1?lb1:lb0)+it*512;aq_cp16f(kd+kl,src);aq_cp16f(vd+(kl^((((2*warp)+(it>>2))&7)<<4)),src+vdelta);}}else{const int nlo=c.seq-tbase,nhi=c.sg1-tbase;
#pragma unroll
for(int it=0;it<8;it++){const int tok=kb0+4*it+r4;const int row=__shfl_sync(~0u,prow,4*it+r4);const uint8_t*src=kbase+(size_t)(uint32_t)row*(uint32_t)Hkv64;const int n=(tok<ngather)?16:0;const uint32_t kl=(it&1?lb1:lb0)+it*512;if(tok<nlo||tok>=nhi){aq_cp16(kd+kl,src,n);aq_cp16(vd+(kl^((((2*warp)+(it>>2))&7)<<4)),src+vdelta,n);}}}}aq_cp_arrive(fb);issue_rows(gt+PTD);if(TR&&blockIdx.x==0&&blockIdx.y==0&&lane==0&&warp==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+1]=clock64();const int wlo=tbase+kb0,whi=min(c.sg1,wlo+32);if(whi>c.seq&&wlo<c.seq+AQ_L){aq_pdl_wait();const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;
#pragma unroll 1
for(int half=0;half<2;half++){uint2 raw[8];long long crow[4];
#pragma unroll
for(int k=0;k<8;k++){const int j=half*4+(k>>1),isv=k&1,pos=c.seq+j;raw[k]=make_uint2(0u,0u);if(pos>=wlo&&pos<whi)raw[k]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(c.b*AQ_L+j)*p.rs+(p.Hq+isv*p.Hkv+kvh)*64+d0);}
#pragma unroll
for(int jj=0;jj<4;jj++)crow[jj]=p.cache_loc[c.b*AQ_L+half*4+jj];ksc_inv=1.f/ *p.k_scale;vsc_inv=1.f/ *p.v_scale;
#pragma unroll
for(int k=0;k<8;k++){const int j=half*4+(k>>1),isv=k&1;const int pos=c.seq+j;if(pos<wlo||pos>=whi)continue;const bf162 x01=*reinterpret_cast<const bf162*>(&raw[k].x);const bf162 x23=*reinterpret_cast<const bf162*>(&raw[k].y);float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);if(!isv){float ss=x0*x0+x1*x1+x2*x2+x3*x3;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);x0*=r;x1*=r;x2*=r;x3*=r;if(p.rope){const float fp=(float)pos;float s0,c0,s1,c1;aq_sincos(fp,p.inv_freq[d0>>1],&s0,&c0);aq_sincos(fp,p.inv_freq[(d0>>1)+1],&s1,&c1);const float y0=x0*c0-x1*s0,y1=x0*s0+x1*c0;const float y2=x2*c1-x3*s1,y3=x2*s1+x3*c1;x0=y0;x1=y1;x2=y2;x3=y3;}x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}else{x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;}const uint32_t packed=aq_f2_e4m3x2(x0,x1)|(aq_f2_e4m3x2(x2,x3)<<16);*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[k>>1]*Hkv64+kvh*64+d0)=packed;const int tok=pos-tbase;aq_sts32((isv?vd:kd)+tok*128+((((hl*4)+(d0>>4))^(tok&7)^(isv?((tok>>4)&7):0))<<4)+(d0&15),packed);}}}__syncwarp();if(lane==0)aq_mbar_arrive(fb);aq_cur_adv(c,bend,offs,sst,sseq,g0,g1,p.pen);gt++;}if(TR&&lane==0&&warp==0){trc[3]=aq_gtime();trc[7]=wsum;}}else{asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n"::"n"(CREG));const int h=(warp-4)>>2,wl=(warp-4)&3;const int g=lane>>2,t=lane&3;const int tg=lane&7,sel=lane>>3;const float scale2=p.scale2*(*p.k_scale);int gt=0;long long wsum=0;uint32_t pa[4][4];float s[64];float o[36];
#pragma unroll
for(int i=0;i<64;i++)s[i]=0.f;
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;aq_pin(s);aq_pinp(pa);aq_pdl_wait();for(int b=blo;b<bend;b++){const int seq=sseq[b],st=sst[b];const int rs0=offs[b]+p.pen;const int sg0=max(g0,rs0)-rs0+st;const int sg1=min(g1,offs[b+1])-rs0+st;const int nt=(sg1-sg0+TT-1)/TT;uint32_t qa[2][4];
#if ADQ8X_QSPLIT
uint32_t ql[2][4];
#endif
{const int qh=hg*16+h*8+g;
#pragma unroll
for(int rr=0;rr<2;rr++){const int tok=2*wl+rr;const bf16*src=p.qkv+(long long)(b*AQ_L+tok)*p.rs+qh*64+4*t;float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){const uint2 raw=*reinterpret_cast<const uint2*>(src+16*q4);const bf162 x01=*reinterpret_cast<const bf162*>(&raw.x);const bf162 x23=*reinterpret_cast<const bf162*>(&raw.y);x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);}float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;if(p.rope){const float fp=(float)(seq+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){const int d=16*q4+4*t+2*pr;float sn,cs;aq_sincos(fp,p.inv_freq[d>>1],&sn,&cs);const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];x[4*q4+2*pr]=a0*cs-a1*sn;x[4*q4+2*pr+1]=a0*sn+a1*cs;}}uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)pk[q4]=aq_f2_e4m3x2(x[4*q4],x[4*q4+1])|(aq_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
#if ADQ8X_QSPLIT
{uint32_t pl[4];
#pragma unroll
for(int q4=0;q4<4;q4++)pl[q4]=aq_qlo(pk[q4],x[4*q4],x[4*q4+1],x[4*q4+2],x[4*q4+3]);ql[0][rr]=pl[0];ql[0][2+rr]=pl[1];ql[1][rr]=pl[2];ql[1][2+rr]=pl[3];}
#endif
}}const int tA=2*wl,tB=2*wl+1;const int lo0=p.window?(seq+tA-p.window+1):0,lo1=p.window?(seq+tB-p.window+1):0;const int hi0=min(seq+tA,sg1-1),hi1=min(seq+tB,sg1-1);const int lo_max=p.window?(seq+AQ_L-p.window):0;const int hi_min=min(seq,sg1-1);
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;float m0=-1e30f,m1=-1e30f;for(int ti=0;ti<nt;ti++,gt++){const int slot=gt%STG;const uint32_t vtd=vt0+(gt&1)*VTB+h*VTH;long long tw0=0;if(TR)tw0=clock64();aq_wait(full0+8*slot,(gt/STG)&1);if(TR){wsum+=clock64()-tw0;if(gt==0&&warp==4&&lane==0)trc[1]=aq_gtime();if(blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+2]=clock64();}aq_fence_async();if constexpr(!(MODE&2)){aq_pin(s);aq_wg_fence();const uint64_t kdesc=aq_desc(ring0+slot*SLOT+h*64,1);
#if ADQ8X_QSPLIT
aq_qk128(s,ql[0],kdesc,0);aq_qk128(s,ql[1],kdesc+2,1);aq_qk128(s,qa[0],kdesc,1);aq_qk128(s,qa[1],kdesc+2,1);
#else
aq_qk128(s,qa[0],kdesc,0);aq_qk128(s,qa[1],kdesc+2,1);
#endif
aq_wg_commit();}if constexpr(!(MODE&4)){const uint32_t vd=ring0+slot*SLOT+TT*128;const int dq=sel+4*wl;const uint32_t X=(uint32_t)(((h*4+wl)^tg)<<4);const uint32_t rb=vd+tg*16*128+4*sel;uint32_t ow[4][4];
#pragma unroll
for(int tt=0;tt<4;tt++){uint32_t wv[4];
#pragma unroll
for(int q=0;q<4;q++){const int j=2*tt+(q&1)+8*(q>>1);asm volatile("ld.shared.u32 %0, [%1];\n":"=r"(wv[q]):"r"(rb+j*128+(X^((j&7)<<4))));}const uint32_t a=__byte_perm(wv[0],wv[1],0x5140),bb=__byte_perm(wv[0],wv[1],0x7362);const uint32_t cc2=__byte_perm(wv[2],wv[3],0x5140),dd=__byte_perm(wv[2],wv[3],0x7362);ow[0][tt]=__byte_perm(a,cc2,0x5410);ow[1][tt]=__byte_perm(a,cc2,0x7632);ow[2][tt]=__byte_perm(bb,dd,0x5410);ow[3][tt]=__byte_perm(bb,dd,0x7632);}
#pragma unroll
for(int k=0;k<4;k++){const int d=4*dq+k;aq_sts128(vtd+d*128+((tg^(d&7))<<4),make_uint4(ow[k][0],ow[k][1],ow[k][2],ow[k][3]));}aq_fence_async();}aq_bar(1+h,128);if constexpr(!(MODE&2)){aq_wg_wait<0>();aq_pin(s);aq_pin(o);aq_pinp(pa);aq_pinq(qa);
#if ADQ8X_QSPLIT
aq_pinq(ql);
#endif
}__syncwarp();if(lane==0)aq_mbar_arrive(empty0+8*slot);if(TR&&blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+3]=clock64();if constexpr(!(MODE&2)){const int tbase=sg0+ti*TT;const bool need_mask=(tbase<lo_max)||(tbase+TT-1>hi_min);if(need_mask){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){const int kp=tbase+8*j+2*t+(e&1);const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);if(bad)s[4*j+e]=-INFINITY;}}float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));}float mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]));float mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));const float cd0=mx0*scale2,cd1=mx1*scale2;const float mn0=cd0>m0+0.5f?cd0:m0,mn1=cd1>m1+0.5f?cd1:m1;const float c0=aq_ex2(m0-mn0),c1=aq_ex2(m1-mn1);m0=mn0;m1=mn1;const float of0=8.f-mn0,of1=8.f-mn1;
#pragma unroll
for(int ks=0;ks<4;ks++){float pp[16];
#pragma unroll
for(int q=0;q<16;q++){const int j=4*ks+(q>>2),e=q&3;pp[q]=aq_ex2(fmaf(s[4*j+e],scale2,(e<2)?of0:of1));}pa[ks][0]=aq_f2_e4m3x2(pp[0],pp[1])|(aq_f2_e4m3x2(pp[4],pp[5])<<16);pa[ks][1]=aq_f2_e4m3x2(pp[2],pp[3])|(aq_f2_e4m3x2(pp[6],pp[7])<<16);pa[ks][2]=aq_f2_e4m3x2(pp[8],pp[9])|(aq_f2_e4m3x2(pp[12],pp[13])<<16);pa[ks][3]=aq_f2_e4m3x2(pp[10],pp[11])|(aq_f2_e4m3x2(pp[14],pp[15])<<16);}if(__any_sync(~0u,c0!=1.f||c1!=1.f)){
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}}if(TR&&blockIdx.x==0&&blockIdx.y==0&&warp==4&&lane==0&&gt<AQ_TRT)p.trace[(size_t)AQ_TRN*8*gridDim.y+gt*8+4]=clock64();aq_pin(o);aq_pinp(pa);aq_wg_fence();const uint64_t vdesc=aq_desc(vtd,1);
#pragma unroll
for(int ks=0;ks<4;ks++)aq_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));aq_wg_commit();}}if constexpr(!(MODE&2)){aq_wg_wait<0>();aq_pin(o);aq_pinp(pa);}const float l0=o[32],l1=o[34];const float inv0=l0>0.f?1.f/l0:0.f,inv1=l1>0.f?1.f/l1:0.f;const int slotp=w+b;const long long prA=((long long)(hg*p.nslots+slotp)*AQ_L+tA)*16+h*8+g;const long long prB=((long long)(hg*p.nslots+slotp)*AQ_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);}if(t==0){p.lse[prA]=l0>0.f?m0+__log2f(l0)-8.f:-INFINITY;p.lse[prB]=l1>0.f?m1+__log2f(l1)-8.f:-INFINITY;}}if(TR&&warp==4&&lane==0){uint32_t sm_;asm("mov.u32 %0, %%smid;":"=r"(sm_));trc[2]=aq_gtime();trc[4]=sm_;trc[5]=gt;trc[6]=wsum;}}}template<int SG,int NG>__global__ void __launch_bounds__(SG*16)adq8x_combine(AQParams p){constexpr int NTC=SG*16,NWC=NTC/32,CK=5;__shared__ int offs[1025];__shared__ float4 sm_o[NWC][16];__shared__ float sm_l[NWC],sm_m[NWC];asm volatile("griddepcontrol.launch_dependents;");const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;const int tkn=blockIdx.x,head=blockIdx.y;const int b=tkn/AQ_L,tok=tkn%AQ_L,hg=head>>4,hl=head&15;const bf16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;if(tid<32)aq_prefix(p,offs,nullptr,nullptr,lane);__syncthreads();const int N=offs[p.B];const int chunk=aq_chunk(p,N);const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;const int ns=whi-wlo+1;const long long rbase=((long long)(hg*p.nslots+wlo+b)*AQ_L+tok)*16+hl;const long long rstep=(long long)AQ_L*16;asm volatile("griddepcontrol.wait;":::"memory");uint2 graw;if constexpr(!NG)graw=*reinterpret_cast<const uint2*>(gsrc);float4 pv[CK];float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){const int i=sgp+k*SG;if(i<ns){pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);lv[k]=p.lse[rbase+i*rstep];}else{pv[k]=make_float4(0.f,0.f,0.f,0.f);lv[k]=-INFINITY;}}float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);float4 acc=make_float4(0.f,0.f,0.f,0.f);float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){const float w=lv[k]>-INFINITY?aq_ex2(lv[k]-m):0.f;acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;lt+=w;}for(int i=sgp+CK*SG;i<ns;i+=SG){const float lsv=p.lse[rbase+i*rstep];if(!(lsv>-INFINITY))continue;const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);const float mn=fmaxf(m,lsv);const float f=m>-INFINITY?aq_ex2(m-mn):0.f,w=aq_ex2(lsv-mn);acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;lt=lt*f+w;m=mn;}{const float mo=__shfl_xor_sync(~0u,m,16);const float mm=fmaxf(m,mo);const float f=m>-INFINITY?aq_ex2(m-mm):0.f;acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);lt+=__shfl_xor_sync(~0u,lt,16);m=mm;}if(lane<16){sm_o[tid>>5][ln]=acc;if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}}__syncthreads();if(tid<32){const int hh=lane>>4;float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2)M=fmaxf(M,sm_m[k]);M=fmaxf(M,__shfl_xor_sync(~0u,M,16));float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NWC;k+=2){const float mk=sm_m[k];const float f=mk>-INFINITY?aq_ex2(mk-M):0.f;const float4 v=sm_o[k][ln];a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;}a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);l+=__shfl_xor_sync(~0u,l,16);const float sc=*p.v_scale/l;a.x*=sc;a.y*=sc;a.z*=sc;a.w*=sc;float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);if(hh==0){float s0=1.f,s1=1.f,s2=1.f,s3=1.f;if constexpr(!NG){bf162 g01=*reinterpret_cast<bf162*>(&graw.x),g23=*reinterpret_cast<bf162*>(&graw.y);s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));}bf162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);uint2 ov;ov.x=*reinterpret_cast<uint32_t*>(&o01);ov.y=*reinterpret_cast<uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;}}}template<int NG>__global__ void __launch_bounds__(256)adq8x_combine_t(AQParams p){constexpr int CK=4;asm volatile("griddepcontrol.launch_dependents;");__shared__ int offs[1025];const int tid=threadIdx.x,lane=tid&31,hl=tid>>4,ln=tid&15;const int tkn=blockIdx.x,hg=blockIdx.y,head=hg*16+hl;const int b=tkn/AQ_L,tok=tkn%AQ_L;const bf16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;if(tid<32)aq_prefix(p,offs,nullptr,nullptr,lane);__syncthreads();const int N=offs[p.B];const int chunk=aq_chunk(p,N);const int wlo=(offs[b]+p.pen)/chunk,whi=(offs[b+1]-1)/chunk;const int ns=whi-wlo+1;const long long rbase=((long long)(hg*p.nslots+wlo+b)*AQ_L+tok)*16+hl;const long long rstep=(long long)AQ_L*16;asm volatile("griddepcontrol.wait;":::"memory");uint2 graw;if constexpr(!NG)graw=*reinterpret_cast<const uint2*>(gsrc);float lv[CK];float4 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){if(k<ns){lv[k]=p.lse[rbase+k*rstep];pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+k*rstep)*64+ln*4);}else{lv[k]=-INFINITY;pv[k]=make_float4(0.f,0.f,0.f,0.f);}}float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);float4 acc=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll
for(int k=0;k<CK;k++){const float w=lv[k]>-INFINITY?aq_ex2(lv[k]-m):0.f;acc.x+=pv[k].x*w;acc.y+=pv[k].y*w;acc.z+=pv[k].z*w;acc.w+=pv[k].w*w;l+=w;}for(int i=CK;i<ns;i++){const float lsv=p.lse[rbase+i*rstep];if(!(lsv>-INFINITY))continue;const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);const float mn=fmaxf(m,lsv);const float f=m>-INFINITY?aq_ex2(m-mn):0.f,w=aq_ex2(lsv-mn);acc.x=acc.x*f+ov.x*w;acc.y=acc.y*f+ov.y*w;acc.z=acc.z*f+ov.z*w;acc.w=acc.w*f+ov.w*w;l=l*f+w;m=mn;}const float sc=*p.v_scale/l;acc.x*=sc;acc.y*=sc;acc.z*=sc;acc.w*=sc;float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+AQ_EPS);float s0=1.f,s1=1.f,s2=1.f,s3=1.f;if constexpr(!NG){const bf162 g01=*reinterpret_cast<const bf162*>(&graw.x);const bf162 g23=*reinterpret_cast<const bf162*>(&graw.y);s0=1.f/(1.f+__expf(-__low2float(g01)));s1=1.f/(1.f+__expf(-__high2float(g01)));s2=1.f/(1.f+__expf(-__low2float(g23)));s3=1.f/(1.f+__expf(-__high2float(g23)));}const bf162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);const bf162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;}
#define AQ_STG 5
#define AQ_PTD 4
#define AQ_PREG 104
#define AQ_CREG 200
template<int STG,int PREG,int CREG,int TR,int MODE>static void adq8x_launch(const AQParams&p,int G,cudaStream_t stream){const int smem=1024+STG*128*256+2*2*72*128+2*STG*8+AQ_PTD*512+(3*p.B+1)*4;static int set=0;if(set!=smem){cudaFuncSetAttribute(adq8x_main<STG,PREG,CREG,TR,MODE,AQ_PTD>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);set=smem;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G,p.Hkv/2);cfg.blockDim=dim3(384);cfg.dynamicSmemBytes=smem;cfg.stream=stream;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=ADQ8X_PDL;cfg.attrs=attr;cfg.numAttrs=1;cudaLaunchKernelEx(&cfg,adq8x_main<STG,PREG,CREG,TR,MODE,AQ_PTD>,p);}void adq8x_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t variant,int64_t dbg,torch::Tensor trace,int64_t nogate){AQParams p;p.qkv=reinterpret_cast<const bf16*>(qkv.data_ptr());p.cache_loc=cache_loc.data_ptr<int64_t>();p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();p.page_table=page_table.data_ptr<int>();p.seq_lens=seq_lens.data_ptr<int>();p.inv_freq=inv_freq.data_ptr<float>();p.part=part.data_ptr<float>();p.lse=lse.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);p.G=G;p.minch=minch;p.nslots=nslots;p.pen=B>1?ADQ8X_PEN:0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;p.trace=reinterpret_cast<long long*>(trace.data_ptr());auto stream=at::cuda::getCurrentCUDAStream();const int mode=(int)(dbg&7);(void)mode;adq8x_launch<AQ_STG,AQ_PREG,AQ_CREG,0,0>(p,(int)G,stream);static bool carve=false;if(!carve){
cudaFuncSetAttribute(adq8x_combine_t<0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(adq8x_combine<64,0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);cudaFuncSetAttribute(adq8x_combine_t<1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);cudaFuncSetAttribute(adq8x_combine<64,1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);carve=true;}if(dbg&16)return;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(B*AQ_L,Hq);const bool wide=B<=2;cfg.blockDim=dim3(wide?1024:256);cfg.dynamicSmemBytes=0;cfg.stream=stream;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;if(wide){if(nogate)cudaLaunchKernelEx(&cfg,adq8x_combine<64,1>,p);else cudaLaunchKernelEx(&cfg,adq8x_combine<64,0>,p);}else{cfg.gridDim=dim3(B*AQ_L,Hq/16);if(nogate)cudaLaunchKernelEx(&cfg,adq8x_combine_t<1>,p);else cudaLaunchKernelEx(&cfg,adq8x_combine_t<0>,p);}}
""".replace("@@WGMMA@@",ad__adq8x_wgmma_src());ad__ADQ8X_EXT=None;ad_ADQ8X_FLAGS=os.environ.get("ADQ8X_FLAGS","")
def ad__adq8x_ext():
 global ad__ADQ8X_EXT
 if ad__ADQ8X_EXT is None:
  major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch
  try:
   qsf=" -DADQ8X_QSPLIT=1"if(ad_AD_QSPLIT and ad_AD_QS_Q8X)else"";tag=hashlib.sha1((ad__ADQ8X_CPP+ad__ADQ8X_CUDA+ad_ADQ8X_FLAGS+qsf).encode()).hexdigest()[:10];flags=["-O3","-lineinfo"]+(ad_ADQ8X_FLAGS+qsf).split()
   if os.environ.get("ADQ8X_PTXAS_V"):flags.append("-Xptxas=-v")
   ad__ADQ8X_EXT=load_inline(name=f"adq8x_attn_{major}{minor}_{tag}",cpp_sources=ad__ADQ8X_CPP,cuda_sources=ad__ADQ8X_CUDA,functions=["adq8x_forward"],extra_cuda_cflags=flags,verbose=bool(os.environ.get("ADQ8X_VERBOSE")))
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return ad__ADQ8X_EXT
ad_ADQ8X_MINCH=64;ad_ADQ8X_SMALL_B=int(os.environ.get("ADQ8X_SMALL_B","4"));ad__ADQ8X_SCRATCH={};ad__ADQ8X_INV_FREQ={}
def ad__adq8x_inv_freq(theta,device):
 key=(float(theta),str(device))
 if key not in ad__ADQ8X_INV_FREQ:
  if theta:ad__ADQ8X_INV_FREQ[key]=(1.0/(theta**(torch.arange(0,64,2,device=device).float()/64))).contiguous()
  else:ad__ADQ8X_INV_FREQ[key]=torch.zeros(32,device=device)
 return ad__ADQ8X_INV_FREQ[key]
def ad_adq8x_supported(cfg):return(cfg["q_len"]==8 and not cfg["window"]and cfg["head_dim"]==64 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and cfg["num_kv_heads"]%2==0 and cfg["batch"]<=1000)
def ad_adq8x_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out=None,variant=None,dbg=0,trace=None,nogate=0):
 B,L=cfg["batch"],cfg["q_len"];hq,hkv=cfg["num_q_heads"],cfg["num_kv_heads"];assert L==8 and cfg["head_dim"]==64 and hq==8*hkv and hkv%2==0;dev=qkv.device;G=torch.cuda.get_device_properties(dev).multi_processor_count;key=(str(dev),B,hq,hkv);sc=ad__ADQ8X_SCRATCH.get(key)
 if sc is None:nslots=G+B;part=torch.empty((hkv//2)*nslots*L*16*64,dtype=torch.float32,device=dev);lse=torch.empty((hkv//2)*nslots*L*16,dtype=torch.float32,device=dev);sc=ad__ADQ8X_SCRATCH[key]=(part,lse,nslots)
 part,lse,nslots=sc
 if out is None:out=torch.empty((B*L,hq*64),dtype=torch.bfloat16,device=dev)
 theta=cfg["rope_theta"];small=B<=ad_ADQ8X_SMALL_B or cfg["window"];assert small or not nogate,"AD_NOGATE: ad8c (B > ADQ8X_SMALL_B) has no no-gate mode";assert small,"dl-slim: ad8c removed (att8 serves q_len 8 full at B >= AT8_MIN_B)";fwd=ad__adq8x_ext().adq8x_forward;fwd(qkv.reshape(B*L,-1),cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,ad__adq8x_inv_freq(theta,dev),part,lse,out,B,hq,hkv,cfg["page_size"],cfg["window"],1 if theta else 0,float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),G,ad_ADQ8X_MINCH,nslots,0 if variant is None else variant,dbg,part if trace is None else trace,*((int(nogate),)if small else()));return out
ad__ADBW_CPP=r"""
#include <torch/extension.h>
void adbw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor part,torch::Tensor lse,torch::Tensor cnt,torch::Tensor out,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t bmul,double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t nogate);void adbw_set_dbg(torch::Tensor d);
""";ad__ADBW_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
#define ADBW_NP 4
#define ADBW_NC 8
#define ADBW_NH 4
#define ADBW_NT ((ADBW_NP+ADBW_NC+ADBW_NH)*32)
#define ADBW_T 64
#define ADBW_SB (ADBW_T*256)
#define ADBW_S 8
#define ADBW_CAP 20480
#define ADBW_SORTMIN 2048
#define ADBW_MAXP 2
#define ADBW_NBK 16
#define ADBW_NSB (ADBW_MAXP*ADBW_NBK)
#define ADBW_TMPB (((ADBW_CAP/4+8)*16+127)/128*128)
#define ADBW_EPS 1e-5f
#define ADBW_TAU 8.f
#define ADBW_NOCOMP 0
#define ADBW_FB 10
#ifndef ADBW_QS
#define ADBW_QS 0
#endif
#ifndef ADBW_NOWAIT
#define ADBW_NOWAIT 0
#endif
#if ADBW_NOWAIT
#define ADBW_GDC_WAIT()do{}while(0)
#else
#define ADBW_GDC_WAIT()asm volatile("griddepcontrol.wait;":::"memory")
#endif
struct AdbwP{const bf16*qkv;const int64_t*cache_loc;uint8_t*kc;uint8_t*vc;const float*k_scale;const float*v_scale;const int*page_table;const int*seq_lens;float*part;float*lse;int*cnt;bf16*out;int B,L,Hq,Hkv,ps,max_pages,rs,G,minch,nslots;uint32_t bmul;float scale2;long long*dbg;};
#define ADBW_DEV __device__ __forceinline__
#define ADBW_DBG 0
#define ADBW_STAMP(cond,k)do{}while(0)
ADBW_DEV uint32_t adbw_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}ADBW_DEV void adbw_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(n):"memory");}ADBW_DEV void adbw_mbar_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}ADBW_DEV bool adbw_mbar_try(uint32_t b,int par){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(b),"r"(par):"memory");return ok!=0;}ADBW_DEV void adbw_mbar_wait(uint32_t b,int par){while(!adbw_mbar_try(b,par)){}}ADBW_DEV bool adbw_mbar_tst(uint32_t b,int par){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(b),"r"(par):"memory");return ok!=0;}
#define ADBW_WAITACC(acc,call)call
ADBW_DEV void adbw_cp16(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");}ADBW_DEV void adbw_cp16z(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;"::"r"(dst),"l"(src):"memory");}ADBW_DEV void adbw_cpkv(uint32_t kd,uint64_t ks,uint32_t vd,uint64_t vs,int r){asm volatile("{\n .reg .pred q, z;\n setp.ge.s32 q, %4, -1;\n setp.lt.s32 z, %4, 0;\n"" @q cp.async.cg.shared.global [%0], [%1], 16, z;\n"" @q cp.async.cg.shared.global [%2], [%3], 16, z;\n}\n"::"r"(kd),"l"(ks),"r"(vd),"l"(vs),"r"(r):"memory");}ADBW_DEV void adbw_cpkv2(uint32_t kd,uint64_t ks,uint32_t vd,uint64_t vs,int r){asm volatile("{\n .reg .pred q, z;\n setp.ge.s32 q, %4, 0;\n setp.eq.s32 z, %4, -1;\n"" @q cp.async.cg.shared.global [%0], [%1], 16;\n"" @q cp.async.cg.shared.global [%2], [%3], 16;\n"" @z cp.async.cg.shared.global [%0], [%1], 16, 0;\n"" @z cp.async.cg.shared.global [%2], [%3], 16, 0;\n}\n"::"r"(kd),"l"(ks),"r"(vd),"l"(vs),"r"(r):"memory");}ADBW_DEV void adbw_pf2(const uint8_t*k,const uint8_t*v){asm volatile("prefetch.global.L2 [%0];"::"l"(k));asm volatile("prefetch.global.L2 [%0];"::"l"(v));}ADBW_DEV uint64_t adbw_madw(uint32_t a,uint32_t b,uint64_t c){uint64_t d;asm("mad.wide.u32 %0, %1, %2, %3;":"=l"(d):"r"(a),"r"(b),"l"(c));return d;}ADBW_DEV void adbw_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(b):"memory");}ADBW_DEV void adbw_bar(int id,int n){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");}ADBW_DEV uint4 adbw_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}ADBW_DEV uint2 adbw_lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(a));return v;}ADBW_DEV void adbw_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;"::"r"(a),"r"(v):"memory");}ADBW_DEV float4 adbw_ldr4(const float*q){float4 v;asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(q));return v;}ADBW_DEV uint2 adbw_ldr2u(const void*q){uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"l"(q));return v;}ADBW_DEV float adbw_ldr(const float*q){float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];":"=f"(v):"l"(q));return v;}ADBW_DEV float adbw_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}ADBW_DEV uint32_t adbw_f2_e4m3x2(float lo,float hi){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return(uint32_t)r;}ADBW_DEV void adbw_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n":"=r"(lo),"=r"(hi):"r"(v));}ADBW_DEV void adbw_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}ADBW_DEV uint32_t adbw_movt(uint32_t x){uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(y):"r"(x));return y;}ADBW_DEV uint32_t adbw_h2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}__device__ __noinline__ int adbw_row_slow(const int*ptab,int ps,int pos){return __ldg(ptab+pos/ps)*ps+pos%ps;}ADBW_DEV int adbw_row(const int*ptab,int ps,int pos){if(ps==1)return __ldg(ptab+pos);return adbw_row_slow(ptab,ps,pos);}__device__ __noinline__ void adbw_ptload_slow(const int*page_table,int max_pages,int ps,uint32_t tmp_u,int nvt,int nv0,int b1,int no0,int no1,int pa0,int pa1,int tid){for(int v=tid;v<nvt;v+=ADBW_NT){const int pc=v>=nv0,vv=v-(pc?nv0:0);const int*ptab=page_table+(long long)(b1+pc)*max_pages;int r4[4];
#pragma unroll
for(int e=0;e<4;e++){const int i=(pc?pa1:pa0)+4*vv+e;r4[e]=4*vv+e<(pc?no1:no0)?__ldg(ptab+i/ps)*ps+i%ps:0;}asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"::"r"(tmp_u+16*v),"r"(r4[0]),"r"(r4[1]),"r"(r4[2]),"r"(r4[3]):"memory");}}ADBW_DEV void adbw_prefix(const AdbwP&p,int*offs,int lane,uint16_t*cz,int tid){int carry=0;for(int b0=0;b0<p.B;b0+=32){const int b=b0+lane;const int n=b<p.B?p.seq_lens[b]+p.L:0;if(b0==0){
#pragma unroll 8
for(int q=0;q<ADBW_NBK;q++)cz[q*ADBW_NT+((tid&255)<<1)+(tid>>8)]=0;}int x=n;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}if(b<p.B)offs[b]=carry+x-n;carry+=__shfl_sync(~0u,x,31);}if(lane==0)offs[p.B]=carry;}
#define ADBW_XK 900
ADBW_DEV void adbw_wsplit(const AdbwP&p,int N,int&X,int&C){X=min(ADBW_XK,(int)((uint32_t)N/(uint32_t)(p.G*4)));const uint32_t W=(uint32_t)N+(uint32_t)X*p.B;int c=(int)((W+p.G-1)/(uint32_t)p.G);c=(c+15)&~15;C=max(p.minch,c);}ADBW_DEV int adbw_winv(const int*offs,int B,int X,long long x){int lo=0,hi=B-1;while(lo<hi){const int mid=(lo+hi+1)>>1;if((long long)offs[mid]+(long long)X*mid<=x)lo=mid;else hi=mid-1;}const long long g=x-(long long)X*lo;return(int)min(g,(long long)offs[lo+1]);}ADBW_DEV int adbw_chunk(const AdbwP&p,int N){int c=(N+p.G-1)/p.G;c=(c+15)&~15;return max(p.minch,c);}ADBW_DEV int adbw_find(const int*offs,int B,int x){int lo=0,hi=B-1;while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=x)lo=mid;else hi=mid-1;}return lo;}struct AdbwChunk{int b,gs,ge,kind;};ADBW_DEV bool adbw_next(AdbwChunk&c,const int*offs,int g1,int u1,int u2){const int gs=c.ge;if(gs>=g1)return false;while(offs[c.b+1]<=gs)c.b++;int ge=min(g1,offs[c.b+1]);if(gs<u1){ge=min(ge,u1);c.kind=0;}else if(gs<u2){ge=min(ge,u2);c.kind=1;}else c.kind=0;c.gs=gs;c.ge=ge;return true;}
template<int NG,int PG>
__global__ void __launch_bounds__(ADBW_NT,1)adbw_l1(AdbwP p){extern __shared__ __align__(1024)uint8_t adbw_smem[];uint8_t*ring=adbw_smem;int*srow=(int*)(adbw_smem+ADBW_S*ADBW_SB);float*mrg=(float*)(srow+ADBW_CAP);float*mlb=mrg+6*8*64;int*hist=(int*)(mlb+8*8*2);uint64_t*bars=(uint64_t*)(hist+2*ADBW_NSB);int*offs=(int*)(bars+2*ADBW_S+2);asm volatile("griddepcontrol.launch_dependents;");const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;ADBW_STAMP(tid==0,0);const int hg=blockIdx.y,w=blockIdx.x;const uint32_t full0=adbw_su32(bars),empty0=full0+8*ADBW_S,ptb=full0+16*ADBW_S;if(__all_sync(0xffffffffu,warp==0))adbw_prefix(p,offs,lane,reinterpret_cast<uint16_t*>(adbw_smem+ADBW_TMPB),tid);else{uint16_t*cz=reinterpret_cast<uint16_t*>(adbw_smem+ADBW_TMPB);
#pragma unroll 8
for(int q=0;q<ADBW_NBK;q++)cz[q*ADBW_NT+((tid&255)<<1)+(tid>>8)]=0;}if(tid==32){for(int s=0;s<ADBW_S;s++){adbw_mbar_init(full0+8*s,33);adbw_mbar_init(empty0+8*s,ADBW_NC);}adbw_mbar_init(ptb,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncthreads();ADBW_STAMP(tid==0,1);const int N=offs[p.B];int X,C;adbw_wsplit(p,N,X,C);int g0,g1,blo,u1,u2;if(p.B<=32){const int ol=offs[lane<p.B?lane:p.B];const int xl_=ol+X*lane;auto fwinv=[&](int x)->int{const int lo=__popc(__ballot_sync(~0u,lane<p.B&&xl_<=x))-1;const int hs=__shfl_sync(~0u,ol,(lo+1)&31);return min(x-X*lo,lo+1>=32?N:hs);};g0=fwinv(w*C);g1=fwinv((w+1)*C);if(g0>=g1)return;blo=max(0,__popc(__ballot_sync(~0u,lane<p.B&&ol<=g0))-1);u1=g1;u2=g1;if(!PG&&g1-g0>=ADBW_SORTMIN){u1=g0;const int ix=min(p.B,blo+ADBW_MAXP);const int us=__shfl_sync(~0u,ol,ix&31);u2=min(min(g1,u1+ADBW_CAP),ix>=32?N:us);}}else{g0=adbw_winv(offs,p.B,X,(long long)w*C);g1=adbw_winv(offs,p.B,X,(long long)(w+1)*C);if(g0>=g1)return;blo=adbw_find(offs,p.B,g0);u1=g1;u2=g1;if(!PG&&g1-g0>=ADBW_SORTMIN){u1=g0;const int b1=adbw_find(offs,p.B,u1);u2=min(min(g1,u1+ADBW_CAP),offs[min(p.B,b1+ADBW_MAXP)]);}}const int Hkv64=p.Hkv*64;const uint32_t ring_u=adbw_su32(ring);uint4 qe0=make_uint4(0,0,0,0),qe1=qe0;bool qe_ok=false;if(u1<u2){const int b1=blo;int no_[2]={0,0},npc_[2]={0,0},pa_[2]={0,0},seq_[2]={0,0},lead_[2]={0,0},nv_[2]={0,0};const int*vb_[2]={nullptr,nullptr};
#pragma unroll
for(int pc=0;pc<2;pc++){const int b=b1+pc;if(pc==0||(b<p.B&&offs[b]<u2)){const int ob=offs[b],ob1=offs[b+1];const int a=max(u1,ob);npc_[pc]=min(u2,ob1)-a;pa_[pc]=a-ob;seq_[pc]=ob1-ob-p.L;no_[pc]=max(0,min(npc_[pc],seq_[pc]-pa_[pc]));const int*src=p.page_table+(long long)b*p.max_pages+pa_[pc];
lead_[pc]=p.ps==1?(int)((reinterpret_cast<uintptr_t>(src)>>2)&3):0;
vb_[pc]=src-lead_[pc];nv_[pc]=no_[pc]>0?(no_[pc]+lead_[pc]+3)>>2:0;}}const int nv0=nv_[0],nvt=nv0+nv_[1];const uint32_t tmp_u=ring_u;uint16_t*cnt=reinterpret_cast<uint16_t*>(adbw_smem+ADBW_TMPB);const bool two_=nvt>nv0;if(two_){
#pragma unroll 8
for(int q=ADBW_NBK;q<ADBW_NSB;q++)cnt[q*ADBW_NT+((tid&255)<<1)+(tid>>8)]=0;}const int J=(nvt+ADBW_NT-1)/ADBW_NT;if(p.ps==1&&!two_){const int*sp_=vb_[0]+4*tid;uint32_t dp_=tmp_u+16*tid;int vp_=tid;
#pragma unroll 1
for(int gq=0;gq<4;gq++){for(int j=(J*gq)>>2;j<(J*(gq+1))>>2;j++){if(vp_<nvt)asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dp_),"l"(sp_):"memory");vp_+=ADBW_NT;dp_+=16*ADBW_NT;sp_+=4*ADBW_NT;}asm volatile("cp.async.commit_group;":::"memory");}}else if(p.ps==1){
#pragma unroll 1
for(int gq=0;gq<4;gq++){for(int j=(J*gq)>>2;j<(J*(gq+1))>>2;j++){const int v=tid+j*ADBW_NT;if(v<nvt){const int*src=v<nv0?vb_[0]+4*v:vb_[1]+4*(v-nv0);asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(tmp_u+16*v),"l"(src):"memory");}}asm volatile("cp.async.commit_group;":::"memory");}}else{adbw_ptload_slow(p.page_table,p.max_pages,p.ps,tmp_u,nvt,nv0,b1,no_[0],no_[1],pa_[0],pa_[1],tid);}const uint32_t bmul=p.bmul;const uint32_t cb0=adbw_su32(cnt)+4u*(tid&255);const uint32_t cinc=1u<<((tid>>8)<<4);auto hist4=[&](int jlo,int jhi){for(int j=jlo;j<jhi;j++){const int v=tid+j*ADBW_NT;if(v>=nvt)break;const int pc=v>=nv0,vv=v-(pc?nv0:0);const int i0=4*vv-(pc?lead_[1]:lead_[0]),no=pc?no_[1]:no_[0];const uint4 x=adbw_lds128(tmp_u+16*v);const uint32_t xr[4]={x.x,x.y,x.z,x.w};if(i0>=0&&i0+3<no){
#pragma unroll
for(int e=0;e<4;e++){const uint32_t a=cb0+((uint32_t)(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1))<<10);asm volatile("red.shared.add.u32 [%0], %1;"::"r"(a),"r"(cinc):"memory");}}else{
#pragma unroll
for(int e=0;e<4;e++)if(i0+e>=0&&i0+e<no){const uint32_t a=cb0+((uint32_t)(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1))<<10);asm volatile("red.shared.add.u32 [%0], %1;"::"r"(a),"r"(cinc):"memory");}}}};
#pragma unroll 1
for(int gq=0;gq<4;gq++){if(gq==0)asm volatile("cp.async.wait_group 3;":::"memory");else if(gq==1)asm volatile("cp.async.wait_group 2;":::"memory");else if(gq==2)asm volatile("cp.async.wait_group 1;":::"memory");else asm volatile("cp.async.wait_group 0;":::"memory");hist4((J*gq)>>2,(J*(gq+1))>>2);}ADBW_STAMP(tid==0,3);__syncthreads();ADBW_STAMP(tid==0,4);{uint32_t*cw_w=reinterpret_cast<uint32_t*>(cnt);int xs[2],ts[2];
#pragma unroll
for(int k=0;k<2;k++){if(k==0||two_){const int bk=warp+16*k;int tot=0;
#pragma unroll
for(int q=0;q<8;q++){const uint32_t wv=cw_w[bk*256+lane+32*q];tot+=(wv&0xFFFF)+(wv>>16);}int x=tot;
#pragma unroll
for(int o2=1;o2<32;o2<<=1){const int y=__shfl_up_sync(~0u,x,o2);if(lane>=o2)x+=y;}xs[k]=x;ts[k]=tot;if(lane==31)hist[bk]=x;}}__syncthreads();if(__all_sync(0xffffffffu,warp==0)){const int tot=lane<(two_?ADBW_NSB:ADBW_NBK)?hist[lane]:0;int x=tot;
#pragma unroll
for(int o2=1;o2<32;o2<<=1){const int y=__shfl_up_sync(~0u,x,o2);if(lane>=o2)x+=y;}if(lane<ADBW_NSB)hist[ADBW_NSB+lane]=x-tot+(lane>=ADBW_NBK?npc_[0]-no_[0]:0);}__syncthreads();
#pragma unroll
for(int k=0;k<2;k++){if(k==0||two_){const int bk=warp+16*k;int run=hist[ADBW_NSB+bk]+xs[k]-ts[k];uint32_t wv[8],lo[8];
#pragma unroll
for(int q=0;q<8;q++)wv[q]=cw_w[bk*256+lane+32*q];
#pragma unroll
for(int q=0;q<8;q++){lo[q]=run;run+=wv[q]&0xFFFF;}
#pragma unroll
for(int q=0;q<8;q++){cw_w[bk*256+lane+32*q]=lo[q]|((uint32_t)run<<16);run+=wv[q]>>16;}}}__syncthreads();}ADBW_STAMP(tid==0,8);if(__all_sync(0xffffffffu,warp>=ADBW_NP&&warp<ADBW_NP+ADBW_NC)){ADBW_GDC_WAIT();const int cw_=warp-ADBW_NP;const bf16*src=p.qkv+(long long)(blo*p.L)*p.rs+(hg*16+(cw_&1)*8+(lane>>2))*64+16*(lane&3);qe0=*reinterpret_cast<const uint4*>(src);qe1=*reinterpret_cast<const uint4*>(src+8);qe_ok=true;}const uint32_t csel=(tid>>8)?0x4432u:0x4410u,sr_u=adbw_su32(srow);for(int j=0;j<J;j++){const int v=tid+j*ADBW_NT;if(v>=nvt)break;const int pc=v>=nv0,vv=v-(pc?nv0:0);const int i0=4*vv-(pc?lead_[1]:lead_[0]),no=pc?no_[1]:no_[0];const uint4 x=adbw_lds128(tmp_u+16*v);const uint32_t xr[4]={x.x,x.y,x.z,x.w};if(i0>=0&&i0+3<no){
#pragma unroll
for(int e=0;e<4;e++){const int bk_=(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1));const uint32_t a=cb0+((uint32_t)bk_<<10);uint32_t old;asm volatile("atom.shared.add.u32 %0, [%1], %2;":"=r"(old):"r"(a),"r"(cinc):"memory");asm volatile("st.shared.u32 [%0], %1;"::"r"(sr_u+4u*__byte_perm(old,0,csel)),"r"(xr[e]):"memory");}}else{
#pragma unroll
for(int e=0;e<4;e++)if(i0+e>=0&&i0+e<no){const int bk_=(pc*ADBW_NBK+min((int)__umulhi(xr[e],bmul),ADBW_NBK-1));const uint32_t a=cb0+((uint32_t)bk_<<10);uint32_t old;asm volatile("atom.shared.add.u32 %0, [%1], %2;":"=r"(old):"r"(a),"r"(cinc):"memory");asm volatile("st.shared.u32 [%0], %1;"::"r"(sr_u+4u*__byte_perm(old,0,csel)),"r"(xr[e]):"memory");}}}
#pragma unroll
for(int pc=0;pc<2;pc++){const int k0=pc?npc_[0]:0;for(int i=no_[pc]+tid;i<npc_[pc];i+=ADBW_NT)srow[k0+i]=-2-(pa_[pc]+i-seq_[pc]);}__syncthreads();ADBW_STAMP(tid==0,5);}auto adbw_producer=[&](){const int sub=lane&7,tk=lane>>3;const uint8_t*kgb=p.kc+hg*128+sub*16;const uint8_t*vgb=p.vc+hg*128+sub*16;AdbwChunk c;c.b=blo;c.ge=g0;int gt=0;long long pwait=0;while(adbw_next(c,offs,g1,u1,u2)){const int b=c.b,len=c.ge-c.gs,pos0=c.gs-offs[b];const int seq=offs[b+1]-offs[b]-p.L;const int nnew=max(0,(c.ge-offs[b])-max(pos0,seq)),nold=len-nnew;const int*ptab=p.page_table+(long long)b*p.max_pages;const int*sl=srow+(c.gs-u1);const int nt=(len+ADBW_T-1)/ADBW_T;for(int ti=0;ti<nt;ti++,gt++){if constexpr(PG==2){if(__all_sync(0xffffffffu,(gt&7)!=(warp<ADBW_NP?warp:warp-ADBW_NC)))continue;}else if(__all_sync(0xffffffffu,(gt%ADBW_NP)!=warp))continue;int r01[2];
#pragma unroll
for(int hh=0;hh<2;hh++){const int e=ti*ADBW_T+32*hh+lane;int r=-1;if(e<len){if(c.kind==1)r=sl[e];else if(e<nold){if constexpr(PG){const int ps_=pos0+e,sh_=__ffs(p.ps)-1;r=(__ldg(ptab+(ps_>>sh_))<<sh_)|(ps_&(p.ps-1));}else r=adbw_row(ptab,p.ps,pos0+e);}else r=-2-(pos0+e-seq);}r01[hh]=r;}const int slot=gt%ADBW_S;
        // round trip overlaps the ring wait instead of delaying this tile's full arrive.
const bool hasnew=ti*ADBW_T+ADBW_T>nold&&nnew>0;uint2 nraw0=make_uint2(0,0),nraw1=make_uint2(0,0);float ksc_=1.f,vsc_=1.f;long long ncrow=0;int ntok=0;if(__all_sync(0xffffffffu,hasnew)){ADBW_GDC_WAIT();ntok=max(ti*ADBW_T,nold)-ti*ADBW_T;const int j=-2-__shfl_sync(~0u,(ntok>>5)?r01[1]:r01[0],ntok&31);const int d0=(lane&15)*4,kvh=hg*2+(lane>>4);const bf16*src=p.qkv+(long long)(b*p.L+j)*p.rs+(p.Hq+kvh)*64+d0;nraw0=*reinterpret_cast<const uint2*>(src);nraw1=*reinterpret_cast<const uint2*>(src+p.Hkv*64);ncrow=p.cache_loc[b*p.L+j];ksc_=*p.k_scale;vsc_=*p.v_scale;}if(gt>=ADBW_S)ADBW_WAITACC(pwait,adbw_mbar_wait(empty0+8*slot,((gt/ADBW_S)-1)&1));if(gt>=6){const int u_=gt-6,s_=u_%ADBW_S,q_=(u_/ADBW_S)&1;while(!adbw_mbar_try(full0+8*s_,q_)&&!adbw_mbar_tst(empty0+8*s_,q_)){}}const uint32_t kd=ring_u+slot*ADBW_SB,vd=kd+ADBW_T*128;int nob=0;if constexpr(PG==2){nob=max(0,min(ADBW_T,nold-ti*ADBW_T));asm volatile("fence.proxy.async.shared::cta;":::"memory");if(lane==0&&nob>0)asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;"::"r"(full0+8*slot),"r"(nob*256):"memory");__syncwarp();
#pragma unroll
for(int hh=0;hh<2;hh++){const int el=32*hh+lane,P=pos0+ti*ADBW_T+el,o=P&(p.ps-1);if(el<nob&&(el==0||o==0)){const uint32_t n=128u*min(nob-el,p.ps-o);const long long go=(long long)r01[hh]*128;asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(kd+el*128),"l"(p.kc+go),"r"(n),"r"(full0+8*slot):"memory");asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(vd+el*128),"l"(p.vc+go),"r"(n),"r"(full0+8*slot):"memory");}}}if(PG!=2||nob<ADBW_T){
#pragma unroll
for(int it=0;it<ADBW_T/4;it++){const int tok=it*4+tk;const int r=__shfl_sync(~0u,r01[it>>3],((it&7)<<2)+tk);const uint32_t ko=kd+tok*128+((sub^((tok&1)<<2))<<4);const uint32_t vo=vd+tok*128+((sub^(((tok>>1)&3)<<1))<<4);if(PG!=2&&r>=0){const long long go=(long long)r*Hkv64;adbw_cp16(ko,kgb+go);adbw_cp16(vo,vgb+go);}else if(r==-1){adbw_cp16z(ko,p.kc);adbw_cp16z(vo,p.vc);}}}adbw_cp_arrive(full0+8*slot);if(hasnew){const int d0=(lane&15)*4,hl=lane>>4,kvh=hg*2+hl;const float ksc_inv=rul_rcp(ksc_),vsc_inv=rul_rcp(vsc_);
#pragma unroll
for(int isv=0;isv<2;isv++){const uint2 raw=isv?nraw1:nraw0;const bf162 x01=*reinterpret_cast<const bf162*>(&raw.x);const bf162 x23=*reinterpret_cast<const bf162*>(&raw.y);float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);if(!isv){float ss=x0*x0+x1*x1+x2*x2+x3*x3;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS)*ksc_inv;x0*=r;x1*=r;x2*=r;x3*=r;}else{x0*=vsc_inv;x1*=vsc_inv;x2*=vsc_inv;x3*=vsc_inv;}const uint32_t packed=adbw_f2_e4m3x2(x0,x1)|(adbw_f2_e4m3x2(x2,x3)<<16);*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+ncrow*Hkv64+kvh*64+d0)=packed;const int ch=hl*4+(d0>>4);const int swz=PG==2?0:isv?(((ntok>>1)&3)<<1):((ntok&1)<<2);adbw_sts32((isv?vd:kd)+ntok*128+((ch^swz)<<4)+(d0&15),packed);}}__syncwarp();if(lane==0)adbw_mbar_arrive(full0+8*slot);ADBW_STAMP(lane==0&&gt==0,6);}}ADBW_STAMP(lane==0&&warp==0,10);if(ADBW_DBG&&lane==0&&warp==0)p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*16+11]=pwait;};auto adbw_consumer=[&](){const int cw=warp-ADBW_NP,h=cw&1,kq=cw>>1;const int g=lane>>2,t=lane&3;const float sc=p.scale2*(*p.k_scale);uint4 qr0=qe0,qr1=qe1;if(!qe_ok){ADBW_GDC_WAIT();const bf16*src=p.qkv+(long long)(blo*p.L)*p.rs+(hg*16+h*8+g)*64+16*t;qr0=*reinterpret_cast<const uint4*>(src);qr1=*reinterpret_cast<const uint4*>(src+8);}uint32_t qf[8];float o[4][4];float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f,nm0=0.f,nm1=0.f;const float thr_add=ADBW_TAU*rul_rcp(sc);const int k0=kq*16;const int kswz=((h*4+t)^(PG==2?0:(g&1)<<2))<<4;const int tA=k0+2*t;const int voff=(((h*4+(g>>1))^(PG==2?0:(t&3)<<1))<<4)+((g&1)<<3);AdbwChunk c;c.b=blo;c.ge=g0;int gt=0;long long cwait=0;int qb_=blo;while(adbw_next(c,offs,g1,u1,u2)){const int b=c.b,len=c.ge-c.gs;const int nt=(len+ADBW_T-1)/ADBW_T;if(c.gs==max(g0,offs[b])){uint4 r0=qr0,r1=qr1;if(b!=qb_){const bf16*src=p.qkv+(long long)(b*p.L)*p.rs+(hg*16+h*8+g)*64+16*t;r0=*reinterpret_cast<const uint4*>(src);r1=*reinterpret_cast<const uint4*>(src+8);}const uint32_t wv[8]={r0.x,r0.y,r0.z,r0.w,r1.x,r1.y,r1.z,r1.w};float x[16];
#pragma unroll
for(int i=0;i<8;i++){const bf162 v2=*reinterpret_cast<const bf162*>(&wv[i]);x[2*i]=__low2float(v2);x[2*i+1]=__high2float(v2);}float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS);
#pragma unroll
for(int i=0;i<4;i++){
#if ADBW_QS
qf[2*i]=adbw_h2(x[4*i]*r,x[4*i+1]*r);qf[2*i+1]=adbw_h2(x[4*i+2]*r,x[4*i+3]*r);
#else
const uint32_t pk=adbw_f2_e4m3x2(x[4*i]*r,x[4*i+1]*r)|(adbw_f2_e4m3x2(x[4*i+2]*r,x[4*i+3]*r)<<16);adbw_cvt2(pk,qf[2*i],qf[2*i+1]);
#endif
}
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;m0=m1=-1e30f;l0=l1=0.f;nm0=nm1=1e30f*sc;}for(int ti=0;ti<nt;ti++,gt++){const int slot=gt%ADBW_S;ADBW_WAITACC(cwait,adbw_mbar_wait(full0+8*slot,(gt/ADBW_S)&1));if(ADBW_NOCOMP){__syncwarp();if(lane==0)adbw_mbar_arrive(empty0+8*slot);continue;}const uint32_t Ks=ring_u+slot*ADBW_SB,Vs=Ks+ADBW_T*128;float sa[4]={0.f,0.f,0.f,0.f};{const uint4 ka=adbw_lds128(Ks+(k0+g)*128+kswz);const uint4 kb=adbw_lds128(Ks+(k0+8+g)*128+kswz);uint32_t a0[4],a1[4],a2[4],a3[4];adbw_cvt2(ka.x,a0[0],a0[2]);adbw_cvt2(kb.x,a0[1],a0[3]);adbw_cvt2(ka.y,a1[0],a1[2]);adbw_cvt2(kb.y,a1[1],a1[3]);adbw_cvt2(ka.z,a2[0],a2[2]);adbw_cvt2(kb.z,a2[1],a2[3]);adbw_cvt2(ka.w,a3[0],a3[2]);adbw_cvt2(kb.w,a3[1],a3[3]);float s2[4]={0.f,0.f,0.f,0.f};adbw_mma16(sa,a0,qf[0],qf[1]);adbw_mma16(s2,a1,qf[2],qf[3]);adbw_mma16(sa,a2,qf[4],qf[5]);adbw_mma16(s2,a3,qf[6],qf[7]);sa[0]+=s2[0];sa[1]+=s2[1];sa[2]+=s2[2];sa[3]+=s2[3];}const int nval=len-ti*ADBW_T;if(nval<ADBW_T){if(k0+g>=nval){sa[0]=-INFINITY;sa[1]=-INFINITY;}if(k0+8+g>=nval){sa[2]=-INFINITY;sa[3]=-INFINITY;}}if(__any_sync(~0u,fmaxf(sa[0],sa[2])>m0+thr_add||fmaxf(sa[1],sa[3])>m1+thr_add)){float x0=fmaxf(sa[0],sa[2]),x1=fmaxf(sa[1],sa[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));}const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);const float c0=adbw_ex2((m0-n0)*sc),c1=adbw_ex2((m1-n1)*sc);m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;l0*=c0;l1*=c1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=c0;o[i][2]*=c0;o[i][1]*=c1;o[i][3]*=c1;}}const float p0=adbw_ex2(fmaf(sa[0],sc,nm0)),p1=adbw_ex2(fmaf(sa[1],sc,nm1));const float p2=adbw_ex2(fmaf(sa[2],sc,nm0)),p3=adbw_ex2(fmaf(sa[3],sc,nm1));l0+=p0+p2;l1+=p1+p3;const uint32_t pb0=adbw_movt(adbw_h2(p0,p1)),pb1=adbw_movt(adbw_h2(p2,p3));{const uint2 vA=adbw_lds64(Vs+tA*128+voff),vB=adbw_lds64(Vs+(tA+1)*128+voff);const uint2 vC=adbw_lds64(Vs+(tA+8)*128+voff),vD=adbw_lds64(Vs+(tA+9)*128+voff);uint32_t a[4][4];adbw_cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);adbw_cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);adbw_cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);adbw_cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);adbw_cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);adbw_cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);adbw_cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);adbw_cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)adbw_mma16(o[mt],a[mt],pb0,pb1);}__syncwarp();if(lane==0)adbw_mbar_arrive(empty0+8*slot);ADBW_STAMP(cw==0&&lane==0&&gt==0,7);}if(c.ge==min(g1,offs[b+1])){ADBW_STAMP(cw==0&&lane==0,13);if(c.ge<g1){const bf16*src=p.qkv+(long long)((b+1)*p.L)*p.rs+(hg*16+h*8+g)*64+16*t;qr0=*reinterpret_cast<const uint4*>(src);qr1=*reinterpret_cast<const uint4*>(src+8);qb_=b+1;}float lt0=l0,lt1=l1;
#pragma unroll
for(int sh=4;sh<32;sh<<=1){lt0+=__shfl_xor_sync(~0u,lt0,sh);lt1+=__shfl_xor_sync(~0u,lt1,sh);}if(kq>0){
#pragma unroll
for(int e=0;e<2;e++){float4*rp=reinterpret_cast<float4*>(mrg+((cw-2)*8+2*t+e)*64+8*g);rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);}if(g==0){mlb[(cw*8+2*t)*2]=m0*sc;mlb[(cw*8+2*t)*2+1]=lt0;mlb[(cw*8+2*t+1)*2]=m1*sc;mlb[(cw*8+2*t+1)*2+1]=lt1;}}adbw_bar(1,ADBW_NC*32);if(kq==0){
#pragma unroll
for(int e=0;e<2;e++){const int hh=2*t+e;const float msc=(e?m1:m0)*sc;float M=msc,ms[4],ls[4];
#pragma unroll
for(int k=1;k<4;k++){const int ow=cw+2*k;ms[k]=mlb[(ow*8+hh)*2];ls[k]=mlb[(ow*8+hh)*2+1];M=fmaxf(M,ms[k]);}const float f0=adbw_ex2(msc-M);float lt=(e?lt1:lt0)*f0;float acc[8];
#pragma unroll
for(int i=0;i<4;i++){acc[i]=o[i][e]*f0;acc[4+i]=o[i][2+e]*f0;}
#pragma unroll
for(int k=1;k<4;k++){const int ow=cw+2*k;const float fk=adbw_ex2(ms[k]-M);lt+=ls[k]*fk;const float4*rp=reinterpret_cast<const float4*>(mrg+((ow-2)*8+hh)*64+8*g);const float4 u=rp[0],v=rp[1];acc[0]+=u.x*fk;acc[1]+=u.y*fk;acc[2]+=u.z*fk;acc[3]+=u.w*fk;acc[4]+=v.x*fk;acc[5]+=v.y*fk;acc[6]+=v.z*fk;acc[7]+=v.w*fk;}const float inv=lt>0.f?rul_rcp(lt):0.f;const long long prow=(long long)(hg*p.nslots+w+b)*16+h*8+hh;float4*dst=reinterpret_cast<float4*>(p.part+prow*64+8*g);dst[0]=make_float4(acc[0]*inv,acc[1]*inv,acc[2]*inv,acc[3]*inv);dst[1]=make_float4(acc[4]*inv,acc[5]*inv,acc[6]*inv,acc[7]*inv);if(g==0)p.lse[prow]=lt>0.f?M+__log2f(lt):-INFINITY;}}adbw_bar(1,ADBW_NC*32);const int wlo=(int)(((long long)offs[b]+(long long)X*b)/C),whi=(int)(((long long)offs[b+1]-1+(long long)X*b)/C);const int ns=whi-wlo+1;if(cw==0&&lane==0){int last=1;if(ns>1){int old;asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;":"=r"(old):"l"(p.cnt+hg*p.B+b):"memory");last=old==ns-1;if(last)asm volatile("st.relaxed.gpu.s32 [%0], %1;"::"l"(p.cnt+hg*p.B+b),"r"(0):"memory");}mlb[0]=__int_as_float(last);}adbw_bar(1,ADBW_NC*32);if(__float_as_int(mlb[0])){ADBW_STAMP(cw==0&&lane==0,14);const int ct=cw*32+lane,hl=ct>>4,ln=ct&15;const long long rb=(long long)(hg*p.nslots+wlo+b)*16+hl;const bf16*gsrc=p.qkv+(long long)b*p.rs+(p.Hq+2*p.Hkv)*64+(hg*16+hl)*64+ln*4;uint2 graw;if constexpr(!NG)graw=adbw_ldr2u(gsrc);const float vscf=adbw_ldr(p.v_scale);float mm=-INFINITY,ll=0.f;float4 acc=make_float4(0.f,0.f,0.f,0.f);for(int u0=0;u0<ns;u0+=ADBW_FB){float ls[ADBW_FB];float4 ov[ADBW_FB];
#pragma unroll
for(int u=0;u<ADBW_FB;u++){const int i=min(u0+u,ns-1);ls[u]=adbw_ldr(p.lse+rb+(long long)i*16);ov[u]=adbw_ldr4(p.part+(rb+(long long)i*16)*64+ln*4);}float M=mm;
#pragma unroll
for(int u=0;u<ADBW_FB;u++)if(u0+u<ns)M=fmaxf(M,ls[u]);if(M>-INFINITY){const float f=mm>-INFINITY?adbw_ex2(mm-M):0.f;acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;ll*=f;
#pragma unroll
for(int u=0;u<ADBW_FB;u++){if(u0+u<ns&&ls[u]>-INFINITY){const float wgt=adbw_ex2(ls[u]-M);acc.x+=ov[u].x*wgt;acc.y+=ov[u].y*wgt;acc.z+=ov[u].z*wgt;acc.w+=ov[u].w*wgt;ll+=wgt;}}mm=M;}}const float scv=ll>0.f?vscf*rul_rcp(ll):0.f;acc.x*=scv;acc.y*=scv;acc.z*=scv;acc.w*=scv;float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+ADBW_EPS);float s0=1.f,s1=1.f,s2=1.f,s3=1.f;if constexpr(!NG){const bf162 g01=*reinterpret_cast<const bf162*>(&graw.x);const bf162 g23=*reinterpret_cast<const bf162*>(&graw.y);s0=rul_rcp(1.f+__expf(-__low2float(g01)));s1=rul_rcp(1.f+__expf(-__high2float(g01)));s2=rul_rcp(1.f+__expf(-__low2float(g23)));s3=rul_rcp(1.f+__expf(-__high2float(g23)));}const bf162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);const bf162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);uint2 ov2;ov2.x=*reinterpret_cast<const uint32_t*>(&o01);ov2.y=*reinterpret_cast<const uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(long long)b*p.Hq*64+(hg*16+hl)*64+ln*4)=ov2;ADBW_STAMP(cw==0&&lane==0,2);}}}ADBW_STAMP(cw==0&&lane==0,9);if(ADBW_DBG&&cw==0&&lane==0)p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*16+12]=cwait;};if(__all_sync(0xffffffffu,PG!=2&&warp>=ADBW_NP+ADBW_NC))return;if(__all_sync(0xffffffffu,warp>=ADBW_NP&&(PG!=2||warp<ADBW_NP+ADBW_NC)))adbw_consumer();else adbw_producer();}static long long*adbw_dbg_host=nullptr;void adbw_set_dbg(torch::Tensor d){adbw_dbg_host=(long long*)d.data_ptr<int64_t>();}static int adbw_smem_bytes(int B){static_assert(ADBW_TMPB+ADBW_NSB*ADBW_NT*2<=ADBW_S*ADBW_SB,"tmp and the sort counters must fit in the ring");return ADBW_S*ADBW_SB+ADBW_CAP*4+(6*8*64+8*8*2)*4+2*ADBW_NSB*4+(2*ADBW_S+2)*8+(B+1)*4;}void adbw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor part,torch::Tensor lse,torch::Tensor cnt,torch::Tensor out,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t bmul,double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t nogate){AdbwP p;p.qkv=reinterpret_cast<const bf16*>(qkv.data_ptr());p.cache_loc=cache_loc.data_ptr<int64_t>();p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();p.page_table=page_table.data_ptr<int>();p.seq_lens=seq_lens.data_ptr<int>();p.part=part.data_ptr<float>();p.lse=lse.data_ptr<float>();p.cnt=cnt.data_ptr<int>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.B=B;p.L=L;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.bmul=(uint32_t)bmul;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);p.G=G;p.minch=minch;p.nslots=nslots;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=adbw_dbg_host;auto stream=at::cuda::getCurrentCUDAStream();TORCH_CHECK(L==1,"adbw: q_len 1 only in this version");const int smem=adbw_smem_bytes((int)B);
const int pg=page_size>1&&!(page_size&(page_size-1))&&Hkv==2?(page_size>=16?2:0):0;
void(*kern)(AdbwP)=pg==2?(nogate?adbw_l1<1,2>:adbw_l1<0,2>):pg?(nogate?adbw_l1<1,1>:adbw_l1<0,1>):(nogate?adbw_l1<1,0>:adbw_l1<0,0>);
static int sets[6]={0,0,0,0,0,0};
int&set=sets[pg*2+(nogate?1:0)];
if(set!=smem){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);set=smem;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G,Hkv/2);cfg.blockDim=dim3(ADBW_NT);cfg.dynamicSmemBytes=smem;cfg.stream=stream;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;cudaLaunchKernelEx(&cfg,kern,p);}
""";ad__ADBW_EXT=None;ad__ADBW_LOCK=threading.Lock()
def ad__adbw_ext():
 global ad__ADBW_EXT
 with ad__ADBW_LOCK:
  if ad__ADBW_EXT is None:
   major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch
   try:
    flags=["-O3","-lineinfo"]+os.environ.get("ADBW_FLAGS","").split()+(["-DADBW_QS=1"]if(ad_AD_QSPLIT and ad_AD_QS_ADBW)else[]);tag=hashlib.sha1((ad__ADBW_CPP+ad__ADBW_CUDA+" ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("ADBW_PTXAS_V"):flags.append("-Xptxas=-v")
    ad__ADBW_EXT=load_inline(name=f"adbw_{major}{minor}_{tag}",cpp_sources=ad__ADBW_CPP,cuda_sources=ad__ADBW_CUDA,functions=["adbw_forward","adbw_set_dbg"],extra_cuda_cflags=flags,verbose=bool(os.environ.get("ADBW_VERBOSE")))
   finally:
    if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
    else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return ad__ADBW_EXT
ad__ADBW_MINCH=64;ad__ADBW_NBK=int(next((f.split("=")[1]for f in os.environ.get("ADBW_FLAGS","").split()if f.startswith("-DADBW_NBK=")),16));ad__ADBW_SCRATCH={}
def ad_adbw_supported(cfg):return(cfg["window"]==0 and cfg["q_len"]==1 and cfg["head_dim"]==64 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and cfg["num_kv_heads"]%2==0 and cfg["batch"]<=1024)
def ad_adbw_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out=None,nogate=0):
 B,L=cfg["batch"],cfg["q_len"];hq,hkv=cfg["num_q_heads"],cfg["num_kv_heads"];assert ad_adbw_supported(cfg);dev=qkv.device;G=torch.cuda.get_device_properties(dev).multi_processor_count;key=(str(dev),B,L,hq,hkv);sc=ad__ADBW_SCRATCH.get(key)
 if sc is None:nslots=G+B;part=torch.empty((hkv//2)*nslots*L*16*64,dtype=torch.float32,device=dev);lse=torch.empty((hkv//2)*nslots*L*16,dtype=torch.float32,device=dev);cnt=torch.zeros((hkv//2)*B,dtype=torch.int32,device=dev);sc=ad__ADBW_SCRATCH[key]=(part,lse,cnt,nslots)
 part,lse,cnt,nslots=sc
 if out is None:out=torch.empty((B*L,hq*64),dtype=torch.bfloat16,device=dev)
 ps=cfg["page_size"];rows=k_cache.shape[0]*ps;bmul=min((ad__ADBW_NBK<<32)//max(rows,1),(1<<32)-1);ad__adbw_ext().adbw_forward(qkv.reshape(B*L,-1),cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,part,lse,cnt,out,B,L,hq,hkv,ps,bmul,float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),G,ad__ADBW_MINCH,nslots,int(nogate));return out
ad__A1_CPP=r"""
#include <torch/extension.h>
void a1_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor part,torch::Tensor lse,torch::Tensor gsig,torch::Tensor out,torch::Tensor dbg,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,int64_t G,int64_t C,int64_t mode);
""";ad__A1_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
#define A1_NT 512
#define A1_TB 16384
#define A1_PTS 10240
#define A1_TOFF 13824
#define A1_EPS 1e-5f
#define A1_BNT 120
#define A1_TAU 8.f
#ifndef A1_DBG
#define A1_DBG 0
#endif
#define A1_NOCOMP 0
#define A1_NI 4
#ifndef A1_QS
#define A1_QS 0
#endif
#ifndef A1_NOWAIT
#define A1_NOWAIT 0
#endif
#if A1_NOWAIT
#define A1_WAIT()do{}while(0)
#else
#define A1_WAIT()asm volatile("griddepcontrol.wait;":::"memory")
#endif
struct A1P{const bf16*qkv;const int64_t*cache_loc;uint8_t*kc;uint8_t*vc;const float*k_scale;const float*v_scale;const int*page_table;const int*seq_lens;float*part;float*lse;float*gsig;bf16*out;long long*dbg;int Hq,Hkv,ps,max_pages,rs,G,C,L,ptv;float scale2;};
#define A1_DEV __device__ __forceinline__
#if A1_DBG
#define A1_ST(cond,k)do{if(cond){long long t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*32+(k)]=t_;}}while(0)
#else
#define A1_ST(cond,k)do{}while(0)
#endif
#if A1_DBG
#define A1_STX(cond,i,k)do{if(cond){long long t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));p.dbg[(i)*32+(k)]=t_;}}while(0)
#else
#define A1_STX(cond,i,k)do{}while(0)
#endif
A1_DEV uint32_t a1_su32(const void*q){return(uint32_t)__cvta_generic_to_shared(q);}A1_DEV void a1_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(n):"memory");}A1_DEV bool a1_mbar_try(uint32_t b,int par){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(b),"r"(par):"memory");return ok!=0;}A1_DEV void a1_mbar_wait(uint32_t b,int par){while(!a1_mbar_try(b,par)){}}A1_DEV void a1_cp16(uint32_t dst,const void*src){uint64_t pol;asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"l"(pol):"memory");}A1_DEV void a1_cp4(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"::"r"(dst),"l"(src):"memory");}A1_DEV void a1_cp16z(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;"::"r"(dst),"l"(src):"memory");}A1_DEV void a1_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(b):"memory");}A1_DEV uint4 a1_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}A1_DEV uint2 a1_lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(a));return v;}A1_DEV float a1_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}A1_DEV uint32_t a1_f2_e4m3x2(float lo,float hi){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return(uint32_t)r;}A1_DEV void a1_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n":"=r"(lo),"=r"(hi):"r"(v));}A1_DEV void a1_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}A1_DEV uint32_t a1_movt(uint32_t x){uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(y):"r"(x));return y;}A1_DEV uint32_t a1_h2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}A1_DEV uint32_t a1_ldr32(const void*a){uint32_t v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(v):"l"(a):"memory");return v;}A1_DEV uint2 a1_ldr64(const void*a){uint2 v;asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];":"=r"(v.x),"=r"(v.y):"l"(a):"memory");return v;}A1_DEV uint4 a1_ldr128(const void*a){uint4 v;asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(a):"memory");return v;}A1_DEV void a1_mbar_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}A1_DEV float2 a1_e4m3x2_f2(uint32_t v){uint32_t h;asm("{.reg .b16 l;\n cvt.u16.u32 l, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n":"=r"(h):"r"(v));return __half22float2(*reinterpret_cast<__half2*>(&h));}__device__ __noinline__ void a1_newtok(const bf16*qkv,uint8_t*kc,uint8_t*vc,float*gsig,int Hq,int Hkv,uint32_t tile0,uint32_t bar0,int jnt,int hg,int cw,int lane,float ksc,float vsc,const long long*scrow){const bf16*row=qkv;if(cw<2){const int hh=lane>>4,d=4*(lane&15);const uint2 raw=*reinterpret_cast<const uint2*>(row+(Hq+cw*Hkv+hg*2+hh)*64+d);const bf162 x01=*reinterpret_cast<const bf162*>(&raw.x),x23=*reinterpret_cast<const bf162*>(&raw.y);const float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);float r;if(cw==0){float ss=x0*x0+x1*x1+x2*x2+x3*x3;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);r=rsqrtf(ss*(1.f/64.f)+A1_EPS)*rul_rcp(ksc);}else{r=rul_rcp(vsc);}
const uint32_t e8=a1_f2_e4m3x2(x0*r,x1*r)|(a1_f2_e4m3x2(x2*r,x3*r)<<16);const int tj=jnt>>6,rj=jnt&63,b=hh*64+d,ch=b>>4;const int sw=cw==0?((ch^((rj&1)<<2))<<4):8192+((ch^(((rj>>1)&3)<<1))<<4);asm volatile("st.shared.u32 [%0], %1;"::"r"(tile0+tj*A1_TB+rj*128+sw+(b&15)),"r"(e8):"memory");a1_mbar_arrive(bar0+A1_BNT);if(lane==0)asm volatile("cp.async.wait_all;":::"memory");__syncwarp();const long long crow=scrow[cw];*reinterpret_cast<uint32_t*>((cw==0?kc:vc)+crow*(Hkv*64)+(hg*2+hh)*64+d)=e8;}else{const int tt=(cw-2)*32+lane,hd=tt>>3,d=8*(tt&7);const uint4 raw=*reinterpret_cast<const uint4*>(row+(Hq+2*Hkv+hg*16+hd)*64+d);const uint32_t wv[4]={raw.x,raw.y,raw.z,raw.w};float gv[8];
#pragma unroll
for(int i=0;i<4;i++){const bf162 g2=*reinterpret_cast<const bf162*>(&wv[i]);gv[2*i]=rul_rcp(1.f+__expf(-__low2float(g2)));gv[2*i+1]=rul_rcp(1.f+__expf(-__high2float(g2)));}float4*gp=reinterpret_cast<float4*>(gsig+(hg*16+hd)*64+d);gp[0]=make_float4(gv[0],gv[1],gv[2],gv[3]);gp[1]=make_float4(gv[4],gv[5],gv[6],gv[7]);}}
template<int PG>
__global__ void __launch_bounds__(A1_NT,2)a1_main(A1P p){
constexpr int NI=A1_NI,NC=16-A1_NI,NJB=NC/2,NIT=NI*32,RPT=64*8/NIT;extern __shared__ __align__(1024)uint8_t a1_sm[];asm volatile("griddepcontrol.launch_dependents;");const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;A1_ST(tid==0,0);const int hg=blockIdx.y,w=blockIdx.x;const int Pc=p.max_pages*p.ps-p.L;const int k0=w*p.C;const int nk=max(0,min(p.C,Pc-k0));const int ntb=(nk+64)>>6;const uint32_t bar0=a1_su32(a1_sm),tile0=bar0+A1_TOFF;const int sl=__ldg(p.seq_lens);const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);const int nv=max(0,min(nk,sl-k0));const int wnt=min(sl/p.C,(int)gridDim.x-1);const int jnt=w==wnt?sl-k0:-1;const int ntl=(max(nk,jnt+1)+63)>>6;int*spt=reinterpret_cast<int*>(a1_sm+A1_PTS);const bool ptv=p.ps==1&&p.ptv;const int sh_=PG?__ffs(p.ps)-1:0,pa0_=k0>>sh_;if constexpr(PG){if(warp<NI&&nk>0){const int np=((k0+nk-1)>>sh_)-pa0_+1;for(int v=tid;v<np;v+=NIT)a1_cp4(bar0+A1_PTS+4*v,p.page_table+pa0_+v);}}if(warp<NI&&ptv){for(int v=tid;v<(nk>>2);v+=NIT)a1_cp16(bar0+A1_PTS+16*v,p.page_table+k0+4*v);if(tid<(nk&3))a1_cp4(bar0+A1_PTS+4*((nk&~3)+tid),p.page_table+k0+(nk&~3)+tid);}if(tid==0){
#pragma unroll 1
for(int t=0;t<ntb;t++)a1_mbar_init(bar0+8*t,NIT);a1_mbar_init(bar0+A1_BNT,64);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncthreads();A1_ST(tid==0,1);if(warp<NI){asm volatile("cp.async.wait_all;":::"memory");asm volatile("bar.sync 1, %0;"::"r"(NIT):"memory");const int sub=tid&7;const int Hkv64=p.Hkv*64;const uint8_t*kgb=p.kc+hg*128+sub*16;const uint8_t*vgb=p.vc+hg*128+sub*16;
#pragma unroll 1
for(int t=0;t<ntl;t++){
#pragma unroll
for(int r=0;r<RPT;r++){const int tok=(tid>>3)+r*(NIT/8);const uint32_t ko=tile0+t*A1_TB+tok*128+((sub^((tok&1)<<2))<<4);const uint32_t vo=ko-((sub^((tok&1)<<2))<<4)+8192+((sub^(((tok>>1)&3)<<1))<<4);const int j=t*64+tok;if(j<nv){const int pos=k0+j;const int row=PG?(spt[(pos>>sh_)-pa0_]<<sh_)|(pos&(p.ps-1)):ptv?spt[j]:p.ps==1?__ldg(p.page_table+pos):__ldg(p.page_table+pos/p.ps)*p.ps+pos%p.ps;const long long go=(long long)row*Hkv64;a1_cp16(ko,kgb+go);a1_cp16(vo,vgb+go);}else if(j!=jnt){a1_cp16z(ko,p.kc);a1_cp16z(vo,p.vc);}}a1_cp_arrive(bar0+8*t);}A1_ST(tid==0,2);}const int cw=warp-NI,h=cw&1,jb=cw>>1,g=lane>>2,t4=lane&3;float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;const float sc=p.scale2*ksc;if(warp>=NI){long long*scrow=reinterpret_cast<long long*>(a1_sm+A1_PTS-16);if(jnt>=0&&cw<2&&lane==0)asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"::"r"(a1_su32(scrow+cw)),"l"(p.cache_loc):"memory");A1_WAIT();if(jnt>=0&&cw<6)a1_newtok(p.qkv,p.kc,p.vc,p.gsig,p.Hq,p.Hkv,tile0,bar0,jnt,hg,cw,lane,ksc,vsc,scrow);uint4 qr0,qr1;{const bf16*src=p.qkv+(hg*16+h*8+g)*64+16*t4;qr0=*reinterpret_cast<const uint4*>(src);qr1=*reinterpret_cast<const uint4*>(src+8);}uint32_t qf[8];{const uint32_t wv[8]={qr0.x,qr0.y,qr0.z,qr0.w,qr1.x,qr1.y,qr1.z,qr1.w};float x[16];
#pragma unroll
for(int i=0;i<8;i++){const bf162 v2=*reinterpret_cast<const bf162*>(&wv[i]);x[2*i]=__low2float(v2);x[2*i+1]=__high2float(v2);}float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);
#pragma unroll
for(int i=0;i<4;i++){
#if A1_QS
qf[2*i]=a1_h2(x[4*i]*r,x[4*i+1]*r);qf[2*i+1]=a1_h2(x[4*i+2]*r,x[4*i+3]*r);
#else
const uint32_t pk=a1_f2_e4m3x2(x[4*i]*r,x[4*i+1]*r)|(a1_f2_e4m3x2(x[4*i+2]*r,x[4*i+3]*r)<<16);a1_cvt2(pk,qf[2*i],qf[2*i+1]);
#endif
}}A1_ST(tid==NIT,3);float nm0=1e30f*sc,nm1=1e30f*sc;const float thr_add=A1_TAU*rul_rcp(sc);const int kswz=((h*4+t4)^((g&1)<<2))<<4;const int voff=(((h*4+(g>>1))^((t4&3)<<1))<<4)+((g&1)<<3);const int nve=nv+(jnt>=0?1:0);const int nblk=(nve+15)>>4;for(int b=jb;b<nblk;b+=NJB){const int t=b>>2,kb=(b&3)*16;a1_mbar_wait(bar0+8*t,0);if(b==(jnt>>4))a1_mbar_wait(bar0+A1_BNT,0);A1_ST(b==jb&&lane==0&&cw==0,8);A1_ST(b==nblk-1&&lane==0,9);if(A1_NOCOMP)continue;const uint32_t Ks=tile0+t*A1_TB,Vs=Ks+8192;float sa[4]={0.f,0.f,0.f,0.f};{const uint4 ka=a1_lds128(Ks+(kb+g)*128+kswz);const uint4 kc=a1_lds128(Ks+(kb+8+g)*128+kswz);uint32_t a0[4],a1[4],a2[4],a3[4];a1_cvt2(ka.x,a0[0],a0[2]);a1_cvt2(kc.x,a0[1],a0[3]);a1_cvt2(ka.y,a1[0],a1[2]);a1_cvt2(kc.y,a1[1],a1[3]);a1_cvt2(ka.z,a2[0],a2[2]);a1_cvt2(kc.z,a2[1],a2[3]);a1_cvt2(ka.w,a3[0],a3[2]);a1_cvt2(kc.w,a3[1],a3[3]);float s2[4]={0.f,0.f,0.f,0.f};a1_mma16(sa,a0,qf[0],qf[1]);a1_mma16(s2,a1,qf[2],qf[3]);a1_mma16(sa,a2,qf[4],qf[5]);a1_mma16(s2,a3,qf[6],qf[7]);sa[0]+=s2[0];sa[1]+=s2[1];sa[2]+=s2[2];sa[3]+=s2[3];}const int nval=nve-t*64-kb;if(nval<16){if(g>=nval){sa[0]=-INFINITY;sa[1]=-INFINITY;}if(8+g>=nval){sa[2]=-INFINITY;sa[3]=-INFINITY;}}if(__any_sync(~0u,fmaxf(sa[0],sa[2])>m0+thr_add||fmaxf(sa[1],sa[3])>m1+thr_add)){float x0=fmaxf(sa[0],sa[2]),x1=fmaxf(sa[1],sa[3]);
#pragma unroll
for(int sh=4;sh<32;sh<<=1){x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));}const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);const float c0=a1_ex2((m0-n0)*sc),c1=a1_ex2((m1-n1)*sc);m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;l0*=c0;l1*=c1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=c0;o[i][2]*=c0;o[i][1]*=c1;o[i][3]*=c1;}}const float p0=a1_ex2(fmaf(sa[0],sc,nm0)),p1=a1_ex2(fmaf(sa[1],sc,nm1));const float p2=a1_ex2(fmaf(sa[2],sc,nm0)),p3=a1_ex2(fmaf(sa[3],sc,nm1));l0+=p0+p2;l1+=p1+p3;const uint32_t pb0=a1_movt(a1_h2(p0,p1)),pb1=a1_movt(a1_h2(p2,p3));{const int tA=kb+2*t4;const uint2 vA=a1_lds64(Vs+tA*128+voff),vB=a1_lds64(Vs+(tA+1)*128+voff);const uint2 vC=a1_lds64(Vs+(tA+8)*128+voff),vD=a1_lds64(Vs+(tA+9)*128+voff);uint32_t a[4][4];a1_cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);a1_cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);a1_cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);a1_cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);a1_cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);a1_cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);a1_cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);a1_cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)a1_mma16(o[mt],a[mt],pb0,pb1);}}}float lt0=l0,lt1=l1;
#pragma unroll
for(int sh=4;sh<32;sh<<=1){lt0+=__shfl_xor_sync(~0u,lt0,sh);lt1+=__shfl_xor_sync(~0u,lt1,sh);}A1_ST(tid==NIT,4);asm volatile("cp.async.wait_all;":::"memory");__syncthreads();A1_ST(tid==0,5);float*mo=reinterpret_cast<float*>(a1_sm+A1_TOFF);float*ml=mo+NC*8*64;if(warp>=NI){
#pragma unroll
for(int e=0;e<2;e++){float4*rp=reinterpret_cast<float4*>(mo+(cw*8+2*t4+e)*64+8*g);rp[t4&1]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);rp[(t4&1)^1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);}if(g==0){ml[(cw*8+2*t4)*2]=m0*sc;ml[(cw*8+2*t4)*2+1]=lt0;ml[(cw*8+2*t4+1)*2]=m1*sc;ml[(cw*8+2*t4+1)*2+1]=lt1;}}__syncthreads();A1_ST(tid==0,7);{const int hh=tid>>8,qh=(tid>>5)&7,d=2*lane;float M=-INFINITY;
#pragma unroll
for(int j=0;j<NJB;j++)M=fmaxf(M,ml[((j*2+hh)*8+qh)*2]);float Ls=0.f,a0=0.f,a1=0.f;
#pragma unroll
for(int j=0;j<NJB;j++){const int wi=j*2+hh;const float f=a1_ex2(ml[(wi*8+qh)*2]-M);Ls+=ml[(wi*8+qh)*2+1]*f;const float2 v=*reinterpret_cast<const float2*>(mo+(wi*8+qh)*64+(d^(((qh>>1)&1)<<2)));a0+=v.x*f;a1+=v.y*f;}const float inv=Ls>0.f?rul_rcp(Ls):0.f;const long long prow=(long long)(hg*16+hh*8+qh)*p.G+w;*reinterpret_cast<float2*>(p.part+prow*64+d)=make_float2(a0*inv,a1*inv);if(lane==0)p.lse[prow]=Ls>0.f?M+__log2f(Ls):-INFINITY;}A1_ST(tid==0,6);}
#define A1_NP 5
__global__ void __maxnreg__(56)a1_comb(A1P p){
constexpr int NW=16;__shared__ __align__(16)float sm_a[NW][64];__shared__ float sm_l[NW],sm_m[NW];__shared__ __align__(8)uint64_t s_mb;asm volatile("griddepcontrol.launch_dependents;");uint32_t rank;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(rank));const int tid0=threadIdx.x,tid=tid0+(int)rank*128,lane=tid&31,warp=tid>>5,hf=lane>>4;const int hq=blockIdx.x>>2,G=p.G;if(tid==0){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"::"r"(a1_su32(&s_mb)):"memory");asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");}__syncwarp();if(tid==0){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(a1_su32(&s_mb)),"r"(NW*(16*16+8)):"memory");}asm volatile("barrier.cluster.arrive.release.aligned;\n":::"memory");const int dbx=G*(p.Hkv/2)+hq;A1_STX(tid==0,dbx,0);asm volatile("barrier.cluster.wait.acquire.aligned;\n":::"memory");float*rp=p.part+((long long)hq*G+warp+16*hf)*64+4*(lane&15);float*lse=p.lse+(long long)hq*G+warp;float*gp=p.gsig+hq*64+2*lane;const float vsc=__ldg(p.v_scale);const int nr=warp<G?(G-warp+15)>>4:0;const unsigned all=(1u<<nr)-1;float m=-INFINITY,l=0.f;float4 a=make_float4(0.f,0.f,0.f,0.f);uint4 ob[A1_NP];
#pragma unroll
for(int j=0;j<A1_NP;j++)ob[j]=make_uint4(0u,0u,0u,0u);A1_WAIT();A1_STX(tid==0,dbx,4);const uint32_t lb=((all>>lane)&1)?*(const uint32_t*)(lse+16*lane):0xff800000u;
#pragma unroll
for(int j=0;j<A1_NP;j++)if((all>>(2*j+hf))&1)ob[j]=*(const uint4*)(rp+j*32*64);const uint2 gb=warp==0?*(const uint2*)gp:make_uint2(0u,0u);
#pragma unroll
for(int j=0;j<A1_NP;j++){const bool mine=(all>>(2*j+hf))&1;const float lsv=__uint_as_float(__shfl_sync(~0u,lb,2*j+hf));const float ls=mine?lsv:-INFINITY;const float mn=fmaxf(m,ls);const float f=m==mn?1.f:a1_ex2(m-mn),wg=ls>-INFINITY?a1_ex2(ls-mn):0.f;a.x=a.x*f+(wg!=0.f?__uint_as_float(ob[j].x)*wg:0.f);a.y=a.y*f+(wg!=0.f?__uint_as_float(ob[j].y)*wg:0.f);a.z=a.z*f+(wg!=0.f?__uint_as_float(ob[j].z)*wg:0.f);a.w=a.w*f+(wg!=0.f?__uint_as_float(ob[j].w)*wg:0.f);l=l*f+wg;m=mn;}{const float mo=__shfl_xor_sync(~0u,m,16),mn=fmaxf(m,mo);const float f=mn>-INFINITY?a1_ex2(m-mn):0.f;a.x*=f;a.y*=f;a.z*=f;a.w*=f;l*=f;a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);l+=__shfl_xor_sync(~0u,l,16);m=mn;}A1_STX(lane==0,dbx,8+warp);{uint32_t rb;asm volatile("mapa.shared::cluster.u32 %0, %1, 0;":"=r"(rb):"r"(a1_su32(&s_mb)));if(lane<16){uint32_t d0;asm volatile("mapa.shared::cluster.u32 %0, %1, 0;":"=r"(d0):"r"(a1_su32(&sm_a[warp][4*lane])));asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2, %3, %4, %5}, [%1];\n"::"r"(d0),"r"(rb),"f"(a.x),"f"(a.y),"f"(a.z),"f"(a.w):"memory");}if(lane==0){uint32_t d1,d2;asm volatile("mapa.shared::cluster.u32 %0, %1, 0;":"=r"(d1):"r"(a1_su32(&sm_m[warp])));asm volatile("mapa.shared::cluster.u32 %0, %1, 0;":"=r"(d2):"r"(a1_su32(&sm_l[warp])));asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %2, [%1];\n"::"r"(d1),"r"(rb),"f"(m):"memory");asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %2, [%1];\n"::"r"(d2),"r"(rb),"f"(l):"memory");}}if(warp==0){while(!a1_mbar_try(a1_su32(&s_mb),0)){}asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}A1_STX(tid==0,dbx,2);if(warp==0){float M=-INFINITY;
#pragma unroll
for(int k=0;k<NW;k++)M=fmaxf(M,sm_m[k]);float x0=0.f,x1=0.f,L=0.f;
#pragma unroll
for(int k=0;k<NW;k++){const float f=a1_ex2(sm_m[k]-M);const float2 v=*reinterpret_cast<const float2*>(&sm_a[k][2*lane]);x0+=v.x*f;x1+=v.y*f;L+=sm_l[k]*f;}const float s=__fdividef(vsc,L);x0*=s;x1*=s;float ss=x0*x0+x1*x1;
#pragma unroll
for(int sh=1;sh<32;sh<<=1)ss+=__shfl_xor_sync(~0u,ss,sh);const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);A1_STX(tid==0,dbx,3);*reinterpret_cast<bf162*>(p.out+hq*64+2*lane)=__floats2bfloat162_rn(x0*r*__uint_as_float(gb.x),x1*r*__uint_as_float(gb.y));}A1_STX(tid==0,dbx,1);}void a1_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor part,torch::Tensor lse,torch::Tensor gsig,torch::Tensor out,torch::Tensor dbg,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,int64_t G,int64_t C,int64_t mode){A1P p;p.qkv=reinterpret_cast<const bf16*>(qkv.data_ptr());p.cache_loc=cache_loc.data_ptr<int64_t>();p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();p.page_table=page_table.data_ptr<int>();p.seq_lens=seq_lens.data_ptr<int>();p.part=part.data_ptr<float>();p.lse=lse.data_ptr<float>();p.gsig=gsig.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);p.G=G;p.C=C;p.L=L;p.ptv=(reinterpret_cast<uintptr_t>(p.page_table)&15)==0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();const int ntl=(int)((C+64)/64);const int smem=A1_TOFF+(ntl<3?3:ntl)*A1_TB;static int smem_set=0;if(smem>smem_set){
cudaFuncSetAttribute(a1_main<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);cudaFuncSetAttribute(a1_main<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
smem_set=smem;}static bool carve=false;if(!carve){cudaFuncSetAttribute(a1_comb,cudaFuncAttributePreferredSharedMemoryCarveout,100);cudaFuncSetAttribute(a1_comb,cudaFuncAttributeClusterSchedulingPolicyPreference,cudaClusterSchedulingPolicySpread);
cudaFuncSetAttribute(a1_main<0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);cudaFuncSetAttribute(a1_main<1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;}cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)G,(unsigned)(Hkv/2));cfg.blockDim=dim3(A1_NT);cfg.dynamicSmemBytes=smem;cfg.stream=stream;cfg.attrs=attr;cfg.numAttrs=1;
if(!(mode&8))cudaLaunchKernelEx(&cfg,page_size>1&&!(page_size&(page_size-1))?a1_main<1>:a1_main<0>,p);
if(mode&4)return;cfg.gridDim=dim3((unsigned)Hq*4);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=0;attr[1].id=cudaLaunchAttributeClusterDimension;attr[1].val.clusterDim.x=4;attr[1].val.clusterDim.y=1;attr[1].val.clusterDim.z=1;cfg.numAttrs=2;cudaLaunchKernelEx(&cfg,a1_comb,p);}
""";ad__A1_EXT=None;ad__A1_LOCK=threading.Lock();ad_A1_NTL=13
def ad__a1_ext():
 global ad__A1_EXT
 with ad__A1_LOCK:
  if ad__A1_EXT is None:
   major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch
   try:
    flags=["-O3","-lineinfo"]+os.environ.get("A1_FLAGS","").split()+(["-DA1_QS=1"]if(ad_AD_QSPLIT and ad_AD_QS_A1)else[]);tag=hashlib.sha1((ad__A1_CPP+ad__A1_CUDA+" ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("A1_PTXAS_V"):flags.append("-Xptxas=-v")
    ad__A1_EXT=load_inline(name=f"att1d_{major}{minor}_{tag}",cpp_sources=ad__A1_CPP,cuda_sources=ad__A1_CUDA,functions=["a1_forward"],extra_cuda_cflags=flags,verbose=bool(os.environ.get("A1_VERBOSE")))
   finally:
    if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
    else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return ad__A1_EXT
ad__A1_SCRATCH={};ad_A1_MODE=int(os.environ.get("A1_MODE","0"));ad_A1_DBG={}
def ad__a1_split(cfg,max_pages,G):pc=max_pages*cfg["page_size"]-cfg["q_len"];c=(pc+G-1)//G;return(c+15)&~15
def ad_a1_supported(cfg,max_pages=None,G=132):
 if not(cfg["window"]==0 and cfg["q_len"]==1 and cfg["batch"]==1 and cfg["head_dim"]==64 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and cfg["num_kv_heads"]%2==0):return False
 if G>160:return False
 if max_pages is not None and ad__a1_split(cfg,max_pages,G)+1>ad_A1_NTL*64:return False
 return True
def ad_a1_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out=None):
 B,L=cfg["batch"],cfg["q_len"];hq,hkv=cfg["num_q_heads"],cfg["num_kv_heads"];dev=qkv.device;G=torch.cuda.get_device_properties(dev).multi_processor_count;C=ad__a1_split(cfg,page_table.shape[1],G);assert ad_a1_supported(cfg)and C+1<=ad_A1_NTL*64;key=(str(dev),hq,hkv);sc=ad__A1_SCRATCH.get(key)
 if sc is None:part=torch.full((hq*G*64,),-1,dtype=torch.int32,device=dev).view(torch.float32);lse=torch.full((hq*G,),-1,dtype=torch.int32,device=dev).view(torch.float32);gsig=torch.full((hq*64,),-1,dtype=torch.int32,device=dev).view(torch.float32);dbg=torch.zeros(((hkv//2)*G+hq)*32+32*1024,dtype=torch.int64,device=dev);sc=ad__A1_SCRATCH[key]=(part,lse,gsig,dbg);ad_A1_DBG[key]=dbg
 part,lse,gsig,dbg=sc
 if out is None:out=torch.empty((B*L,hq*64),dtype=torch.bfloat16,device=dev)
 ad__a1_ext().a1_forward(qkv.reshape(B*L,-1),cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,part,lse,gsig,out,dbg,L,hq,hkv,cfg["page_size"],float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),G,C,ad_A1_MODE);return out
def ad__at8_wgmma_src():out=[];regs=",".join(f"%{i}"for i in range(64));outs=", ".join(f'"+f"(d[{i}])'for i in range(64));out.append("AT8_DEV void at8_qk128(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int acc) {\n"'  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %69, 0;\\n"\n'f'    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {{{regs}}}, {{%64,%65,%66,%67}}, %68, p, 1, 1;\\n}}\\n"\n'f'    : {outs}\n''    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));\n'"}\n");regs=",".join(f"%{i}"for i in range(36));outs=", ".join(f'"+f"(d[{i}])'for i in range(36));out.append("AT8_DEV void at8_pv72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {\n"'  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %41, 0;\\n"\n'f'    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{regs}}}, {{%36,%37,%38,%39}}, %40, p, 1, 1;\\n}}\\n"\n'f'    : {outs}\n''    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'"}\n");return"".join(out)
ad__AT8_CPP=r"""
#include <torch/extension.h>
void at8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t dbg,torch::Tensor trace);
""";ad__AT8_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
#define AT8_DEV __device__ __forceinline__
#define AT8_EPS 1e-5f
#define AT8_L 8
#define AT8_PDL 1
#define AT8_SUSP 20000
#define AT8_STG 4
#if AT8_QSPLIT
#define AT8_NVT 2
#else
#define AT8_NVT 4
#endif
#define AT8_PEN 1024
#define AT8_OFF 8.0f
#define AT8_TH 11.5f
#define AT8_PREG 96
#define AT8_TREG 80
#define AT8F_PP 0
#ifndef AT8_QSPLIT
#define AT8_QSPLIT 0
#endif
#define AT8_CREG 168
#define AQS_PVF 1
struct AT8Params{const bf16*qkv;const int64_t*cache_loc;uint8_t*kc;uint8_t*vc;const float*k_scale;const float*v_scale;const int*page_table;const int*seq_lens;const float*inv_freq;float*part;float*lse;bf16*out;int B,Hq,Hkv,ps,window,rope,max_pages,rs,G,minch,nslots;int pen;float scale2;int dbg;long long*trace;};__device__ int at8_ep[4];__device__ int at8_fl[2048];AT8_DEV uint32_t at8_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}AT8_DEV void at8_cp16(uint32_t dst,const void*src,int n){uint64_t pol;asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"::"r"(dst),"l"(src),"r"(n),"l"(pol):"memory");}template<int DBG>AT8_DEV void at8_cp16f(uint32_t dst,const void*src){uint64_t pol;asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));if constexpr(DBG&1)asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0, %2;\n"::"r"(dst),"l"(src),"l"(pol):"memory");else asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"l"(pol):"memory");}AT8_DEV void at8_cp_arrive(uint32_t bar){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(bar):"memory");}AT8_DEV void at8_mbar_init(uint32_t bar,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(n):"memory");}AT8_DEV void at8_mbar_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(bar):"memory");}AT8_DEV bool at8_try_wait(uint32_t bar,int par){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(par):"memory");return ok!=0;}AT8_DEV bool at8_try_wait_h(uint32_t bar,int par){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(par),"r"(AT8_SUSP):"memory");return ok!=0;}AT8_DEV void at8_wait_h(uint32_t bar,int par){while(!at8_try_wait_h(bar,par)){}}AT8_DEV void at8_wait_sleep(uint32_t bar,int par){while(!at8_try_wait(bar,par))__nanosleep(256);}
#ifdef AT8_NOWAIT
AT8_DEV void at8_pdl_wait(){}
#else
AT8_DEV void at8_pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
#endif
AT8_DEV void at8_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}AT8_DEV void at8_bar(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}AT8_DEV void at8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n"::"r"(id),"r"(n):"memory");}AT8_DEV void at8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}AT8_DEV void at8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>AT8_DEV void at8_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}template<int N>AT8_DEV void at8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("":"+f"(x[i])::"memory");}AT8_DEV void at8_pinpa(uint32_t(&x)[4][4]){
#pragma unroll
for(int i=0;i<4;i++)
#pragma unroll
for(int j=0;j<4;j++)asm volatile("":"+r"(x[i][j])::"memory");}AT8_DEV uint64_t at8_desc(uint32_t saddr){return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)1<<16)|(64ull<<32)|(1ull<<62);}AT8_DEV void at8_ldsm_t4(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a):"memory");}AT8_DEV void at8_stsm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}AT8_DEV void at8_sts32(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;\n"::"r"(a),"r"(v):"memory");}
AT8_DEV uint32_t at8_h2(float lo,float hi){uint32_t r;asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r): "f"(hi), "f"(lo));return r;}
AT8_DEV uint32_t at8_hmax(uint32_t a,uint32_t b){uint32_t r;asm("max.f16x2 %0, %1, %2;" : "=r"(r): "r"(a), "r"(b));return r;}
AT8_DEV uint32_t at8_hfma(uint32_t a,uint32_t b,uint32_t c){uint32_t r;asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r): "r"(a), "r"(b), "r"(c));return r;}
AT8_DEV float at8_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}AT8_DEV uint32_t at8_f2_e4m3x2(float lo,float hi){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return(uint32_t)r;}
#if AT8_QSPLIT
AT8_DEV uint32_t at8_qlo(uint32_t pk,float x0,float x1,float x2,float x3){uint32_t h01,h23;asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n":"=r"(h01),"=r"(h23):"r"(pk));const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));return at8_f2_e4m3x2(x0-f01.x,x1-f01.y)|(at8_f2_e4m3x2(x2-f23.x,x3-f23.y)<<16);}
#endif
AT8_DEV void at8_sincos(float pos,float invf,float*sn,float*cs){const float ang=__fmul_rn(pos,invf);const double k=rint((double)ang*0.15915494309189535);const float r=(float)fma(-k,6.283185307179586,(double)ang);__sincosf(r,sn,cs);}@@WGMMA@@
#define AT8_TS(k,tt)do{}while(0)
AT8_DEV void at8_range(const AT8Params&p,int seq,int&n,int&st){n=seq;st=0;}AT8_DEV void at8_prefix(const AT8Params&p,int*offs,int*sst,int*sseq,int lane){int carry=0;for(int b0=0;b0<p.B;b0+=32){const int b=b0+lane;int n=0,st=0,seq=0;if(b<p.B){seq=p.seq_lens[b];at8_range(p,seq,n,st);}const int nw=b<p.B?n+p.pen:0;int x=nw;
#pragma unroll
for(int o=1;o<32;o<<=1){const int y=__shfl_up_sync(~0u,x,o);if(lane>=o)x+=y;}if(b<p.B){offs[b]=carry+x-nw;if(sst){sst[b]=st;sseq[b]=seq;}}carry+=__shfl_sync(~0u,x,31);}if(lane==0)offs[p.B]=carry;}AT8_DEV int at8_chunk(const AT8Params&p,int N){int c=(N+p.G-1)/p.G;c=(c+15)&~15;return max(p.minch,c);}struct AT8Cur{int b,ti,nt,sg0,sg1,seq;};AT8_DEV int at8_lds(const int*a){int v;asm volatile("ld.shared.u32 %0, [%1];\n":"=r"(v):"r"(at8_su32(a)));return v;}template<int TT>AT8_DEV void at8_cur_set(AT8Cur&c,const int*offs,const int*sst,const int*sseq,const int*gsm,int pen){const int g0=at8_lds(gsm),g1=at8_lds(gsm+1);c.seq=sseq[c.b];const int st=sst[c.b];const int rs0=offs[c.b]+pen;c.sg0=max(g0,rs0)-rs0+st;c.sg1=min(g1,offs[c.b+1])-rs0+st;c.nt=(c.sg1-c.sg0+TT-1)/TT;}template<int TT>AT8_DEV void at8_cur_adv(AT8Cur&c,int k,int bend,const int*offs,const int*sst,const int*sseq,const int*gsm,int pen){c.ti+=k;while(c.b<bend&&c.ti>=c.nt){c.ti-=c.nt;c.b++;if(c.b<bend)at8_cur_set<TT>(c,offs,sst,sseq,gsm,pen);}}AT8_DEV int at8_count_tiles(const int*offs,int blo,int bend,int g0,int g1,int pen){int n=0;for(int b=blo;b<bend;b++){const int rs0=offs[b]+pen;n+=(min(g1,offs[b+1])-max(g0,rs0)+127)/128;}return n;}template<int STG,int NVT,int PREG,int CREG,int DBG>__global__ void __launch_bounds__(512,1)at8_main(AT8Params p){constexpr int TT=128;constexpr int SLOT=TT*256;constexpr int VTH=72*128;constexpr int VTB=2*VTH;extern __shared__ uint8_t at8_smem_raw[];uint8_t*smem=at8_smem_raw+((1024u-(at8_su32(at8_smem_raw)&1023u))&1023u);uint8_t*vt=smem+STG*SLOT;uint64_t*bars=(uint64_t*)(vt+NVT*VTB);int*offs=(int*)(bars+2*STG+2*NVT);int*sst=offs+(p.B+1);int*sseq=sst+p.B;int*rowbuf=sseq+p.B;float*sc2s=(float*)(rowbuf+4*128);int*gsm=(int*)(sc2s+1);const uint32_t land0=at8_su32(bars),empty0=land0+8*STG,vfull0=empty0+8*STG,vte0=vfull0+8*NVT;const uint32_t ring0=at8_su32(smem),vt0=at8_su32(vt);const int fe=*(volatile int*)(at8_ep+1)+1;asm volatile("griddepcontrol.launch_dependents;");const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int hg=blockIdx.y,w=blockIdx.x;if(warp==0)at8_prefix(p,offs,sst,sseq,lane);for(int i=tid*16;i<NVT*VTB;i+=512*16){const uint32_t v=((i%VTH)>=64*128)?0x38383838u:0u;*reinterpret_cast<uint4*>(vt+i)=make_uint4(v,v,v,v);}at8_fence_async();if(tid==32){for(int s=0;s<STG;s++){at8_mbar_init(land0+8*s,132);at8_mbar_init(empty0+8*s,12);}for(int s=0;s<NVT;s++){at8_mbar_init(vfull0+8*s,4);at8_mbar_init(vte0+8*s,8);}
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
__syncthreads();const int N=offs[p.B];const int chunk=at8_chunk(p,N);if(__all_sync(0xffffffffu,w*chunk>=N)){if(tid==0){const int fe0=fe;asm volatile("st.release.gpu.global.b32 [%0], %1;"::"l"(at8_fl+hg*p.G+w),"r"(fe0):"memory");}if(blockIdx.x==0&&blockIdx.y==0&&tid==0){at8_pdl_wait();asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(at8_ep):"memory");}return;}const int g0=w*chunk,g1=min(N,g0+chunk);if(tid==0){gsm[0]=g0;gsm[1]=g1;}__syncthreads();int blo=0;{int lo=0,hi=p.B-1;while(lo<hi){const int mid=(lo+hi+1)>>1;if(offs[mid]<=g0)lo=mid;else hi=mid-1;}blo=lo;}int bend=blo;while(bend<p.B&&offs[bend]+p.pen<g1)bend++;const int Hkv64=p.Hkv*64;if(__all_sync(0xffffffffu,warp<4)){asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n"::"n"(PREG));const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);const int sub=lane&7,r4=lane>>3,q0=32*warp;const uint32_t koff=hg*128+sub*16;
#define AT8_ROWL (at8_su32(rowbuf)+(q0+lane)*4)
auto clamp_pos=[&](const AT8Cur&cc)->int{return max(0,min(cc.sg0+cc.ti*TT+q0+lane,min(cc.seq,cc.sg1)-1));};auto prefetch_row=[&](const AT8Cur&cc,int k){const int pos=clamp_pos(cc);const int*src=p.page_table+(long long)min(cc.b,p.B-1)*p.max_pages+(p.ps==1?pos:pos/p.ps);asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"::"r"(AT8_ROWL+(k&3)*512),"l"(src):"memory");asm volatile("cp.async.commit_group;\n":::"memory");};AT8Cur gc;gc.b=blo;gc.ti=0;gc.nt=0;gc.sg0=0;gc.sg1=1;gc.seq=1;if(blo<bend){at8_cur_set<TT>(gc,offs,sst,sseq,gsm,p.pen);at8_cur_adv<TT>(gc,0,bend,offs,sst,sseq,gsm,p.pen);}AT8Cur pc=gc;
#pragma unroll 1
for(int k=0;k<4;k++){prefetch_row(pc,k);at8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,gsm,p.pen);}for(int gti=0;gti<ntiles;gti++){{const int slot=gti%STG;AT8_TS(0,gti);if(gti>=STG)at8_wait_h(empty0+8*slot,((gti/STG)-1)&1);
#ifdef AT8_PACE1
if(gti==1)asm volatile("nanosleep.u32 %0;"::"n"(AT8_PACE1));
#endif
AT8_TS(1,gti);const uint32_t kd=ring0+slot*SLOT,ldl=land0+8*slot;int rA;{asm volatile("cp.async.wait_group 3;\n":::"memory");uint32_t e;asm volatile("ld.shared.u32 %0, [%1];\n":"=r"(e):"r"(AT8_ROWL+(gti&3)*512):"memory");
rA=p.ps==1?(int)e:(int)e*p.ps+clamp_pos(gc)%p.ps;
}const int tbase=gc.sg0+gc.ti*TT;const int ngather=gc.sg1-tbase;uint32_t lb0,lb1;asm volatile("mov.b32 %0, %1;":"=r"(lb0):"r"((uint32_t)((q0+r4)*128+((sub^r4)<<4))));asm volatile("mov.b32 %0, %1;":"=r"(lb1):"r"((uint32_t)((q0+r4)*128+((sub^(r4+4))<<4))));const uint32_t kb0=kd+lb0,kb1=kd+lb1;if(ngather>=q0+32){
#pragma unroll
for(int it=0;it<8;it++){const int row=__shfl_sync(~0u,rA,it*4+r4);const size_t ro=(size_t)(uint32_t)row*(uint32_t)Hkv64+koff;const uint32_t dk=(it&1?kb1:kb0)+it*512;at8_cp16f<DBG>(dk,p.kc+ro);at8_cp16f<DBG>(dk+TT*128,p.vc+ro);}}else{
#pragma unroll
for(int it=0;it<8;it++){const int tok=q0+it*4+r4;const int row=__shfl_sync(~0u,rA,it*4+r4);const size_t ro=(size_t)(uint32_t)row*(uint32_t)Hkv64+koff;{const int n=(tok<ngather&&!(DBG&1))?16:0;const uint32_t dk=(it&1?kb1:kb0)+it*512;at8_cp16(dk,p.kc+ro,n);at8_cp16(dk+TT*128,p.vc+ro,n);}}}at8_cp_arrive(ldl);__syncwarp();if(lane==0)at8_mbar_arrive(ldl);AT8_TS(2,gti);prefetch_row(pc,gti);at8_cur_adv<TT>(pc,1,bend,offs,sst,sseq,gsm,p.pen);at8_cur_adv<TT>(gc,1,bend,offs,sst,sseq,gsm,p.pen);}}}else if(__all_sync(0xffffffffu,warp>=12)){asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n"::"n"(AT8_TREG));const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);const int tw=warp-12,th=tw>>1;const int qm=lane>>3,rr=lane&7;const int dsel=((qm&1)==0)?(rr<4?2*rr:2*rr+1):(rr<4?2*rr+1:2*rr);const uint32_t selA=(lane>>2)<4?0x6420u:0x7531u,selB=selA^0x1111u;for(int gt=0;gt<ntiles;gt++){const int slot=gt%STG,vb=gt%NVT;at8_wait_h(land0+8*slot,(gt/STG)&1);if(gt>=NVT)at8_wait_h(vte0+8*vb,((gt/NVT)-1)&1);if constexpr((DBG&2)==0){uint32_t w[2][4][4];
#pragma unroll
for(int db=0;db<2;db++){const int wl=2*(tw&1)+db;const uint32_t la=ring0+slot*SLOT+TT*128+lane*128+((((th*4+wl)^(lane&7)))<<4);
#pragma unroll
for(int kb=0;kb<4;kb++)at8_ldsm_t4(la+kb*4096,w[db][kb][0],w[db][kb][1],w[db][kb][2],w[db][kb][3]);}
#pragma unroll
for(int db=0;db<2;db++){const int wl=2*(tw&1)+db;const uint32_t sa=vt0+vb*VTB+th*VTH+wl*2048+dsel*128+(((qm>>1)^(dsel&7))<<4);
#pragma unroll
for(int kb=0;kb<4;kb++)at8_stsm4(sa^(kb<<5),__byte_perm(w[db][kb][0],w[db][kb][1],selA),__byte_perm(w[db][kb][0],w[db][kb][1],selB),__byte_perm(w[db][kb][2],w[db][kb][3],selA),__byte_perm(w[db][kb][2],w[db][kb][3],selB));}}at8_fence_async();__syncwarp();if(lane==0){at8_mbar_arrive(empty0+8*slot);at8_mbar_arrive(vfull0+8*vb);}}}else{asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n"::"n"(CREG));const int ntiles=at8_count_tiles(offs,blo,bend,g0,g1,p.pen);const int hx_=(int)__reduce_max_sync(0xffffffffu,(unsigned)((warp-4)>>2));const int h=hx_,wl=(warp-4)&3;const int blou=(int)__reduce_max_sync(0xffffffffu,(unsigned)blo),bendu=(int)__reduce_max_sync(0xffffffffu,(unsigned)bend);const int ntu=(int)__reduce_max_sync(0xffffffffu,(unsigned)ntiles);const int g=lane>>2,t=lane&3;if(AT8F_PP&&h==1&&ntiles>0)at8_bar_arrive(1,256);at8_pdl_wait();if(blockIdx.x==0&&blockIdx.y==0&&tid==128)asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(at8_ep):"memory");const float scale2=p.scale2*(*p.k_scale);const float sc2c=scale2;if(tid==128)*sc2s=scale2;int gt=0;uint32_t pa[4][4];
#pragma unroll
for(int kk=0;kk<4;kk++)pa[kk][0]=pa[kk][1]=pa[kk][2]=pa[kk][3]=0u;float s[64];if constexpr((DBG&2)!=0){{for(int i=0;i<ntiles;i++){at8_wait_h(vfull0+8*(i%NVT),(i/NVT)&1);__syncwarp();if(lane==0){at8_mbar_arrive(empty0+8*(i%STG));at8_mbar_arrive(vte0+8*(i%NVT));}}return;}}for(int b=blou;b<bendu;b++){const int seq=sseq[b],st=sst[b];const int rs0=offs[b]+p.pen;const int sg0=max(at8_lds(gsm),rs0)-rs0+st;const int sg1=min(at8_lds(gsm+1),offs[b+1])-rs0+st;const int nt=(int)__reduce_max_sync(0xffffffffu,(unsigned)((sg1-sg0+TT-1)/TT));uint32_t qa[2][4];
#if AT8_QSPLIT
uint32_t ql[2][4];
#endif
{const int qh=hg*16+h*8+g;
#pragma unroll
for(int rr=0;rr<2;rr++){const int tok=2*wl+rr;const bf16*src=p.qkv+(long long)(b*AT8_L+tok)*p.rs+qh*64+4*t;float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){const uint2 raw=*reinterpret_cast<const uint2*>(src+16*q4);const bf162 x01=*reinterpret_cast<const bf162*>(&raw.x);const bf162 x23=*reinterpret_cast<const bf162*>(&raw.y);x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);}float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);const float r=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<16;i++)x[i]*=r;if(p.rope){const float fp=(float)(seq+tok);
#pragma unroll
for(int q4=0;q4<4;q4++)
#pragma unroll
for(int pr=0;pr<2;pr++){const int d=16*q4+4*t+2*pr;float sn,cs;at8_sincos(fp,p.inv_freq[d>>1],&sn,&cs);const float a0=x[4*q4+2*pr],a1=x[4*q4+2*pr+1];x[4*q4+2*pr]=a0*cs-a1*sn;x[4*q4+2*pr+1]=a0*sn+a1*cs;}}uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)pk[q4]=at8_f2_e4m3x2(x[4*q4],x[4*q4+1])|(at8_f2_e4m3x2(x[4*q4+2],x[4*q4+3])<<16);qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
#if AT8_QSPLIT
{uint32_t pl[4];
#pragma unroll
for(int q4=0;q4<4;q4++)pl[q4]=at8_qlo(pk[q4],x[4*q4],x[4*q4+1],x[4*q4+2],x[4*q4+3]);ql[0][rr]=pl[0];ql[0][2+rr]=pl[1];ql[1][rr]=pl[2];ql[1][2+rr]=pl[3];}
#endif
}}const int tA=2*wl,tB=2*wl+1;const int lo0=p.window?(seq+tA-p.window+1):0,lo1=p.window?(seq+tB-p.window+1):0;const int hi0=min(seq+tA,sg1-1),hi1=min(seq+tB,sg1-1);const int lo_max=p.window?(seq+AT8_L-p.window):0;const int hi_min=min(seq,sg1-1);float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;float m0=-1e30f,m1=-1e30f,of0=0.f,of1=0.f,mx0=0.f,mx1=0.f;auto local_max=[&](int ti)->bool{const int tbase=sg0+ti*TT;if((tbase<lo_max)||(tbase+TT-1>hi_min)){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){const int kp=tbase+8*j+2*t+(e&1);const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);if(bad)s[4*j+e]=-INFINITY;}}float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));}mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]))*sc2c;mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]))*sc2c;return __any_sync(~0u,mx0>m0+AT8_TH||mx1>m1+AT8_TH);};auto local_max_nomask=[&](){float ma[4],mb[4];
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(s[16*q],s[16*q+1]);mb[q]=fmaxf(s[16*q+2],s[16*q+3]);}
#pragma unroll
for(int jj=1;jj<4;jj++)
#pragma unroll
for(int q=0;q<4;q++){ma[q]=fmaxf(ma[q],fmaxf(s[16*q+4*jj],s[16*q+4*jj+1]));mb[q]=fmaxf(mb[q],fmaxf(s[16*q+4*jj+2],s[16*q+4*jj+3]));}mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]))*sc2c;mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]))*sc2c;};auto bump_max=[&](float&c0,float&c1){mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));const float mn0=fmaxf(mx0,m0),mn1=fmaxf(mx1,m1);c0=fmaxf(at8_ex2(m0-mn0),__int_as_float(0x00800000));c1=fmaxf(at8_ex2(m1-mn1),__int_as_float(0x00800000));m0=mn0;m1=mn1;of0=AT8_OFF-mn0;of1=AT8_OFF-mn1;};{const int slot=gt%STG;at8_wait_h(vfull0+8*(gt%NVT),(gt/NVT)&1);at8_wg_fence();const uint64_t kdesc=at8_desc(ring0+slot*SLOT+h*64);
#if AT8_QSPLIT
at8_qk128(s,ql[0],kdesc,0);at8_qk128(s,ql[1],kdesc+2,1);at8_qk128(s,qa[0],kdesc,1);at8_qk128(s,qa[1],kdesc+2,1);
#else
at8_qk128(s,qa[0],kdesc,0);at8_qk128(s,qa[1],kdesc+2,1);
#endif
at8_wg_commit();at8_wg_wait<0>();at8_pin(s);__syncwarp();if(lane==0)at8_mbar_arrive(empty0+8*slot);float c0,c1;local_max(0);bump_max(c0,c1);}auto exps_lin=[&](float sc8)->uint32_t{const float zo0=fmaf(of0,8.f,1592.f),zo1=fmaf(of1,8.f,1592.f);uint32_t hm=0x66006600u;
#pragma unroll
for(int ks=0;ks<4;ks++){uint32_t hh[8];
#pragma unroll
for(int pr=0;pr<8;pr++){const int q=2*pr,j=4*ks+(q>>2),e=q&3;const float zo=(e<2)?zo0:zo1;uint32_t x=at8_h2(fmaf(s[4*j+e],sc8,zo),fmaf(s[4*j+e+1],sc8,zo));x=at8_hmax(x,at8_hfma(x,0x38003800u,0x62086208u));x=at8_hmax(x,at8_hfma(x,0x34003400u,0x64846484u));x=at8_hmax(x,0x66006600u);hm=at8_hmax(hm,x);hh[pr]=x;}pa[ks][0]=__byte_perm(hh[0],hh[2],0x6420);pa[ks][1]=__byte_perm(hh[1],hh[3],0x6420);pa[ks][2]=__byte_perm(hh[4],hh[6],0x6420);pa[ks][3]=__byte_perm(hh[5],hh[7],0x6420);}return hm;};auto exps=[&](float sc2,int k0,int k1){
#pragma unroll
for(int ks=k0;ks<k1;ks++){float pp[16];
#pragma unroll
for(int q=0;q<16;q++){const int j=4*ks+(q>>2),e=q&3;pp[q]=at8_ex2(fmaf(s[4*j+e],sc2,(e<2)?of0:of1));}pa[ks][0]=at8_f2_e4m3x2(pp[0],pp[1])|(at8_f2_e4m3x2(pp[4],pp[5])<<16);pa[ks][1]=at8_f2_e4m3x2(pp[2],pp[3])|(at8_f2_e4m3x2(pp[6],pp[7])<<16);pa[ks][2]=at8_f2_e4m3x2(pp[8],pp[9])|(at8_f2_e4m3x2(pp[12],pp[13])<<16);pa[ks][3]=at8_f2_e4m3x2(pp[10],pp[11])|(at8_f2_e4m3x2(pp[14],pp[15])<<16);}};for(int ti=0;ti<nt;ti++,gt++){float sc2=sc2c;if(AT8F_PP){at8_bar(1+h,256);asm volatile("ld.shared.f32 %0, [%1];\n":"=f"(sc2):"r"(at8_su32(sc2s)):"memory");}AT8_TS(2,gt);const bool nx=ti+1<nt;const int vj=gt%NVT,slotn=(gt+1)%STG;AT8_TS(4,gt);bool bump;{const int tbase=sg0+ti*TT;if(ti>0&&((tbase<lo_max)||(tbase+TT-1>hi_min))){
#pragma unroll
for(int j=0;j<TT/8;j++)
#pragma unroll
for(int e=0;e<4;e++){const int kp=tbase+8*j+2*t+(e&1);const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);if(bad)s[4*j+e]=-INFINITY;}}bool dn=false;if(ti>0){float ma[4],mb[4];
#pragma unroll
for(int kq=0;kq<16;kq++){const float ta=fmaxf(s[4*kq],s[4*kq+1]),tb=fmaxf(s[4*kq+2],s[4*kq+3]);ma[kq&3]=kq<4?ta:fmaxf(ma[kq&3],ta);mb[kq&3]=kq<4?tb:fmaxf(mb[kq&3],tb);}float pq[16];
#pragma unroll
for(int q=0;q<16;q++){const int j=q>>2,e=q&3;pq[q]=at8_ex2(fmaf(s[4*j+e],sc2,(e<2)?of0:of1));}mx0=fmaxf(fmaxf(ma[0],ma[1]),fmaxf(ma[2],ma[3]))*sc2c;mx1=fmaxf(fmaxf(mb[0],mb[1]),fmaxf(mb[2],mb[3]))*sc2c;if(__any_sync(~0u,mx0>m0+0.52f||mx1>m1+0.52f)){float c0,c1;bump_max(c0,c1);exps(sc2,1,4);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}
#pragma unroll
for(int q=0;q<16;q++)pq[q]*=(q&3)<2?c0:c1;pa[0][0]=at8_f2_e4m3x2(pq[0],pq[1])|(at8_f2_e4m3x2(pq[4],pq[5])<<16);pa[0][1]=at8_f2_e4m3x2(pq[2],pq[3])|(at8_f2_e4m3x2(pq[6],pq[7])<<16);pa[0][2]=at8_f2_e4m3x2(pq[8],pq[9])|(at8_f2_e4m3x2(pq[12],pq[13])<<16);pa[0][3]=at8_f2_e4m3x2(pq[10],pq[11])|(at8_f2_e4m3x2(pq[14],pq[15])<<16);dn=true;}else{pa[0][0]=at8_f2_e4m3x2(pq[0],pq[1])|(at8_f2_e4m3x2(pq[4],pq[5])<<16);pa[0][1]=at8_f2_e4m3x2(pq[2],pq[3])|(at8_f2_e4m3x2(pq[6],pq[7])<<16);pa[0][2]=at8_f2_e4m3x2(pq[8],pq[9])|(at8_f2_e4m3x2(pq[12],pq[13])<<16);pa[0][3]=at8_f2_e4m3x2(pq[10],pq[11])|(at8_f2_e4m3x2(pq[14],pq[15])<<16);}}else exps(sc2,0,1);if(!dn)exps(sc2,1,4);bump=false;}AT8_TS(0,gt);AT8_TS(3,gt);
#if AQS_PVF
const uint64_t vdesc=at8_desc(vt0+vj*VTB+h*VTH);at8_pin(o);at8_wg_fence();
#pragma unroll
for(int ks=0;ks<4;ks++)at8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));at8_wg_commit();if(nx){at8_wait_h(vfull0+8*((gt+1)%NVT),((gt+1)/NVT)&1);const uint64_t kdesc=at8_desc(ring0+slotn*SLOT+h*64);at8_wg_fence();
#if AT8_QSPLIT
at8_qk128(s,ql[0],kdesc,0);at8_qk128(s,ql[1],kdesc+2,1);at8_qk128(s,qa[0],kdesc,1);at8_qk128(s,qa[1],kdesc+2,1);
#else
at8_qk128(s,qa[0],kdesc,0);at8_qk128(s,qa[1],kdesc+2,1);
#endif
at8_wg_commit();}
#else
if(nx)at8_wait_h(vfull0+8*((gt+1)%NVT),((gt+1)/NVT)&1);const uint64_t kdesc=at8_desc(nx?ring0+slotn*SLOT+h*64:vt0+vj*VTB);const uint64_t vdesc=at8_desc(vt0+vj*VTB+h*VTH);at8_pin(o);at8_wg_fence();
#if AT8_QSPLIT
at8_qk128(s,ql[0],kdesc,0);at8_qk128(s,ql[1],kdesc+2,1);at8_qk128(s,qa[0],kdesc,1);at8_qk128(s,qa[1],kdesc+2,1);
#else
at8_qk128(s,qa[0],kdesc,0);at8_qk128(s,qa[1],kdesc+2,1);
#endif
#pragma unroll
for(int ks=0;ks<4;ks++)at8_pv72(o,pa[ks],vdesc+(uint64_t)(2*ks));at8_wg_commit();
#endif
AT8_TS(7,gt);
#if AQS_PVF
if(nx)at8_wg_wait<1>();else at8_wg_wait<0>();at8_pin(o);at8_pinpa(pa);__syncwarp();if(lane==0)at8_mbar_arrive(vte0+8*vj);at8_wg_wait<0>();at8_pin(s);
#if AT8_QSPLIT
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int jq=0;jq<4;jq++)asm volatile("":"+r"(ql[i][jq])::"memory");
#endif
__syncwarp();if(lane==0&&nx)at8_mbar_arrive(empty0+8*slotn);
#else
at8_wg_wait<0>();at8_pin(s);at8_pin(o);at8_pinpa(pa);
#if AT8_QSPLIT
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int jq=0;jq<4;jq++)asm volatile("":"+r"(ql[i][jq])::"memory");
#endif
AT8_TS(5,gt);__syncwarp();if(lane==0){at8_mbar_arrive(vte0+8*vj);if(nx)at8_mbar_arrive(empty0+8*slotn);}
#endif
AT8_TS(6,gt);}const float l0=o[32],l1=o[34];const float inv0=l0>0.f?rul_rcp(l0):0.f,inv1=l1>0.f?rul_rcp(l1):0.f;const int slotp=w+b;const long long prA=((long long)(hg*p.nslots+slotp)*AT8_L+tA)*16+h*8+g;const long long prB=((long long)(hg*p.nslots+slotp)*AT8_L+tB)*16+h*8+g;
#pragma unroll
for(int j=0;j<8;j++){*reinterpret_cast<float2*>(p.part+prA*64+8*j+2*t)=make_float2(o[4*j]*inv0,o[4*j+1]*inv0);*reinterpret_cast<float2*>(p.part+prB*64+8*j+2*t)=make_float2(o[4*j+2]*inv1,o[4*j+3]*inv1);}if(t==0){p.lse[prA]=l0>0.f?m0+__log2f(l0)-AT8_OFF:-INFINITY;p.lse[prB]=l1>0.f?m1+__log2f(l1)-AT8_OFF:-INFINITY;}}__threadfence();at8_bar(5,256);if(tid==128)asm volatile("st.release.gpu.global.b32 [%0], %1;"::"l"(at8_fl+hg*p.G+w),"r"(fe):"memory");}}AT8_DEV float at8_e4m3f(uint32_t byte2){uint32_t h;asm("cvt.rn.f16x2.e4m3x2 %0, %1;":"=r"(h):"h"((unsigned short)byte2));return __half2float(__ushort_as_half((unsigned short)(h&0xffffu)));}__global__ void __launch_bounds__(256)at8_combine_t(AT8Params p){constexpr int CK=8;asm volatile("griddepcontrol.launch_dependents;");__shared__ int offs[1025];__shared__ float kn[AT8_L][2][64],vn[AT8_L][2][64];const int tid=threadIdx.x,lane=tid&31,hl=tid>>4,ln=tid&15;const int tkn=blockIdx.x,hg=blockIdx.y,head=hg*16+hl;const int b=tkn/AT8_L,tok=tkn%AT8_L;const bf16*gsrc=p.qkv+(long long)tkn*p.rs+(p.Hq+2*p.Hkv)*64+head*64+ln*4;if(tid<32)at8_prefix(p,offs,nullptr,nullptr,lane);const int seq=p.seq_lens[b];__syncthreads();const int N=offs[p.B];const int chunk=at8_chunk(p,N);const int r0=offs[b]+p.pen;const int wlo=r0/chunk,whi=(offs[b+1]-1)/chunk;const int ns=offs[b+1]>r0?whi-wlo+1:0;const long long rbase=((long long)(hg*p.nslots+wlo+b)*AT8_L+tok)*16+hl;const long long rstep=(long long)AT8_L*16;const float ksc_inv=rul_rcp(*p.k_scale),vsc_inv=rul_rcp(*p.v_scale);const long long crow=p.cache_loc[b*AT8_L+(tid>>5)];__shared__ int s_b0;if(tid==0){const int b0=*(volatile int*)(at8_ep+1);s_b0=b0;if(atomicAdd(at8_ep+2,1)==(int)(gridDim.x*gridDim.y)-1){at8_ep[2]=0;__threadfence();*(volatile int*)(at8_ep+1)=b0+1;}int a;for(;;){asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(a):"l"(at8_ep):"memory");if(a>b0)break;__nanosleep(64);}}__syncthreads();const uint2 graw=*reinterpret_cast<const uint2*>(gsrc);const uint2 qraw=*reinterpret_cast<const uint2*>(p.qkv+(long long)tkn*p.rs+head*64+ln*4);const int r_=tid>>4,j_=r_>>1;const bf16*nsrc=p.qkv+(long long)(b*AT8_L+j_)*p.rs+(p.Hq+hg*2+(r_&1))*64+ln*4;const uint2 kraw=*reinterpret_cast<const uint2*>(nsrc);const uint2 vraw=*reinterpret_cast<const uint2*>(nsrc+p.Hkv*64);{const int r=r_,j=j_,kl=r&1,kvh=hg*2+kl;float x[4],y[4];{const bf162 a01=*reinterpret_cast<const bf162*>(&kraw.x),a23=*reinterpret_cast<const bf162*>(&kraw.y);const bf162 b01=*reinterpret_cast<const bf162*>(&vraw.x),b23=*reinterpret_cast<const bf162*>(&vraw.y);x[0]=__low2float(a01);x[1]=__high2float(a01);x[2]=__low2float(a23);x[3]=__high2float(a23);y[0]=__low2float(b01);y[1]=__high2float(b01);y[2]=__low2float(b23);y[3]=__high2float(b23);}float ss=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+x[3]*x[3];ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float rn=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<4;i++)x[i]*=rn;if(p.rope){const float fp=(float)(seq+j);
#pragma unroll
for(int pr=0;pr<2;pr++){float sn,cs;at8_sincos(fp,p.inv_freq[2*ln+pr],&sn,&cs);const float a0=x[2*pr],a1=x[2*pr+1];x[2*pr]=a0*cs-a1*sn;x[2*pr+1]=a0*sn+a1*cs;}}const uint32_t kp=at8_f2_e4m3x2(x[0]*ksc_inv,x[1]*ksc_inv)|(at8_f2_e4m3x2(x[2]*ksc_inv,x[3]*ksc_inv)<<16);const uint32_t vp=at8_f2_e4m3x2(y[0]*vsc_inv,y[1]*vsc_inv)|(at8_f2_e4m3x2(y[2]*vsc_inv,y[3]*vsc_inv)<<16);
#pragma unroll
for(int i=0;i<4;i++){kn[j][kl][4*ln+i]=at8_e4m3f(kp>>(8*i));vn[j][kl][4*ln+i]=at8_e4m3f(vp>>(8*i));}if(j==tok){*reinterpret_cast<uint32_t*>(p.kc+crow*(p.Hkv*64)+kvh*64+ln*4)=kp;*reinterpret_cast<uint32_t*>(p.vc+crow*(p.Hkv*64)+kvh*64+ln*4)=vp;}}float qv[4];{const bf162 a01=*reinterpret_cast<const bf162*>(&qraw.x),a23=*reinterpret_cast<const bf162*>(&qraw.y);qv[0]=__low2float(a01);qv[1]=__high2float(a01);qv[2]=__low2float(a23);qv[3]=__high2float(a23);float ss=qv[0]*qv[0]+qv[1]*qv[1]+qv[2]*qv[2]+qv[3]*qv[3];ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float rn=rsqrtf(ss*(1.f/64.f)+AT8_EPS);
#pragma unroll
for(int i=0;i<4;i++)qv[i]*=rn;if(p.rope){const float fp=(float)(seq+tok);
#pragma unroll
for(int pr=0;pr<2;pr++){float sn,cs;at8_sincos(fp,p.inv_freq[2*ln+pr],&sn,&cs);const float a0=qv[2*pr],a1=qv[2*pr+1];qv[2*pr]=a0*cs-a1*sn;qv[2*pr+1]=a0*sn+a1*cs;}}const uint32_t qp=at8_f2_e4m3x2(qv[0],qv[1])|(at8_f2_e4m3x2(qv[2],qv[3])<<16);
#if AT8_QSPLIT
const uint32_t ql8=at8_qlo(qp,qv[0],qv[1],qv[2],qv[3]);
#pragma unroll
for(int i=0;i<4;i++)qv[i]=at8_e4m3f(qp>>(8*i))+at8_e4m3f(ql8>>(8*i));
#else
#pragma unroll
for(int i=0;i<4;i++)qv[i]=at8_e4m3f(qp>>(8*i));
#endif
}__syncthreads();const float scale2=p.scale2*(*p.k_scale);const int kl=hl>>3;float xs[AT8_L];float mn=-INFINITY;
#pragma unroll
for(int j=0;j<AT8_L;j++){float d=qv[0]*kn[j][kl][4*ln]+qv[1]*kn[j][kl][4*ln+1]+qv[2]*kn[j][kl][4*ln+2]+qv[3]*kn[j][kl][4*ln+3];d+=__shfl_xor_sync(~0u,d,1);d+=__shfl_xor_sync(~0u,d,2);d+=__shfl_xor_sync(~0u,d,4);d+=__shfl_xor_sync(~0u,d,8);xs[j]=j<=tok?d*scale2:-INFINITY;mn=fmaxf(mn,xs[j]);}float ln_=0.f;float4 on=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int j=0;j<AT8_L;j++){const float e=xs[j]>-INFINITY?at8_ex2(xs[j]-mn):0.f;ln_+=e;on.x+=e*vn[j][kl][4*ln];on.y+=e*vn[j][kl][4*ln+1];on.z+=e*vn[j][kl][4*ln+2];on.w+=e*vn[j][kl][4*ln+3];}if(tid<ns){const int*fp=at8_fl+hg*p.G+wlo+tid;const int need=s_b0+1;int v;for(;;){asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(v):"l"(fp):"memory");if(v-need>=0)break;__nanosleep(32);}}__syncthreads();float lv[CK];float4 pv[CK];
#pragma unroll
for(int k=0;k<CK;k++){const long long ri=rbase+(k<ns?k:0)*rstep;if(ns>0){lv[k]=p.lse[ri];pv[k]=*reinterpret_cast<const float4*>(p.part+ri*64+ln*4);}else{lv[k]=-INFINITY;pv[k]=make_float4(0.f,0.f,0.f,0.f);}}
#pragma unroll
for(int k=0;k<CK;k++)if(k>=ns)lv[k]=-INFINITY;float m=mn;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);const float fn=mn>-INFINITY?at8_ex2(mn-m):0.f;float4 acc=make_float4(on.x*fn,on.y*fn,on.z*fn,on.w*fn);float l=ln_*fn;
#pragma unroll
for(int k=0;k<CK;k++){const float wk=lv[k]>-INFINITY?at8_ex2(lv[k]-m):0.f;acc.x+=pv[k].x*wk;acc.y+=pv[k].y*wk;acc.z+=pv[k].z*wk;acc.w+=pv[k].w*wk;l+=wk;}for(int i=CK;i<ns;i++){const float lsv=p.lse[rbase+i*rstep];if(!(lsv>-INFINITY))continue;const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+i*rstep)*64+ln*4);const float mm=fmaxf(m,lsv);const float f=at8_ex2(m-mm),wk=at8_ex2(lsv-mm);acc.x=acc.x*f+ov.x*wk;acc.y=acc.y*f+ov.y*wk;acc.z=acc.z*f+ov.z*wk;acc.w=acc.w*f+ov.w*wk;l=l*f+wk;m=mm;}const float sc=*p.v_scale*rul_rcp(l);acc.x*=sc;acc.y*=sc;acc.z*=sc;acc.w*=sc;float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+AT8_EPS);const bf162 g01=*reinterpret_cast<const bf162*>(&graw.x);const bf162 g23=*reinterpret_cast<const bf162*>(&graw.y);const float s0=rul_rcp(1.f+__expf(-__low2float(g01))),s1=rul_rcp(1.f+__expf(-__high2float(g01)));const float s2=rul_rcp(1.f+__expf(-__low2float(g23))),s3=rul_rcp(1.f+__expf(-__high2float(g23)));const bf162 o01=__floats2bfloat162_rn(acc.x*r*s0,acc.y*r*s1);const bf162 o23=__floats2bfloat162_rn(acc.z*r*s2,acc.w*r*s3);uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(long long)tkn*p.Hq*64+head*64+ln*4)=ov;}template<int STG,int NVT,int PREG,int CREG,int DBG>static void at8_launch(const AT8Params&p,int G,cudaStream_t stream){const int smem=1024+STG*128*256+NVT*2*72*128+(2*STG+2*NVT)*8+(3*p.B+1)*4+4*128*4+16;static int set=0;if(set!=smem){cudaFuncSetAttribute(at8_main<STG,NVT,PREG,CREG,DBG>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);set=smem;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G,p.Hkv/2);cfg.blockDim=dim3(512);cfg.dynamicSmemBytes=smem;cfg.stream=stream;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=AT8_PDL;cfg.attrs=attr;cfg.numAttrs=1;cudaLaunchKernelEx(&cfg,at8_main<STG,NVT,PREG,CREG,DBG>,p);}void at8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor inv_freq,torch::Tensor part,torch::Tensor lse,torch::Tensor out,int64_t B,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t G,int64_t minch,int64_t nslots,int64_t dbg,torch::Tensor trace){AT8Params p;p.qkv=reinterpret_cast<const bf16*>(qkv.data_ptr());p.cache_loc=cache_loc.data_ptr<int64_t>();p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();p.page_table=page_table.data_ptr<int>();p.seq_lens=seq_lens.data_ptr<int>();p.inv_freq=inv_freq.data_ptr<float>();p.part=part.data_ptr<float>();p.lse=lse.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.B=B;p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.window=window;p.rope=rope;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);p.G=G;p.minch=minch;p.nslots=nslots;p.pen=AT8_PEN;TORCH_CHECK(G*(Hkv/2)<=1024&&B*AT8_L<=2048,"at8 flags");
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
p.dbg=(int)dbg;p.trace=reinterpret_cast<long long*>(trace.data_ptr());auto stream=at::cuda::getCurrentCUDAStream();at8_launch<AT8_STG,AT8_NVT,AT8_PREG,AT8_CREG,0>(p,(int)G,stream);static bool carve=false;if(!carve){cudaFuncSetAttribute(at8_combine_t,cudaFuncAttributePreferredSharedMemoryCarveout,100);carve=true;}if(dbg&16)return;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(B*AT8_L,Hq/16);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=0;cfg.stream=stream;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;cudaLaunchKernelEx(&cfg,at8_combine_t,p);}
""".replace("@@WGMMA@@",ad__at8_wgmma_src());ad__AT8_EXT={};ad_AT8_QS_MINB=17;ad_AT8_FLAGS=os.environ.get("AT8_FLAGS","")
def ad__at8_ext(qs=False):
 if qs not in ad__AT8_EXT:
  major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch
  try:qsf=" -DAT8_QSPLIT=1"if(ad_AD_QSPLIT and qs)else" -DAT8_PACE1=600";tag=hashlib.sha1((ad__AT8_CPP+ad__AT8_CUDA+ad_AT8_FLAGS+qsf).encode()).hexdigest()[:10];flags=["-O3","-lineinfo"]+(ad_AT8_FLAGS+qsf).split();ad__AT8_EXT[qs]=load_inline(name=f"att8_attn_{major}{minor}_{tag}",cpp_sources=ad__AT8_CPP,cuda_sources=ad__AT8_CUDA,functions=["at8_forward"],extra_cuda_cflags=flags,verbose=bool(os.environ.get("AT8_VERBOSE")))
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return ad__AT8_EXT[qs]
def ad__at8q_ext():return ad__at8_ext(True)
ad_AT8_MINCH=64;ad_AT8_MIN_B=int(os.environ.get("AT8_MIN_B","5"));ad__AT8_SCRATCH={};ad__AT8_INV_FREQ={}
def ad__at8_inv_freq(theta,device):
 key=(float(theta),str(device))
 if key not in ad__AT8_INV_FREQ:
  if theta:ad__AT8_INV_FREQ[key]=(1.0/(theta**(torch.arange(0,64,2,device=device).float()/64))).contiguous()
  else:ad__AT8_INV_FREQ[key]=torch.zeros(32,device=device)
 return ad__AT8_INV_FREQ[key]
def ad_att8_supported(cfg):return(cfg["q_len"]==8 and not cfg["window"]and cfg["head_dim"]==64 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and cfg["num_kv_heads"]%2==0 and ad_AT8_MIN_B<=cfg["batch"]<=1000)
def ad_att8_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out=None,dbg=0,trace=None):
 B,L=cfg["batch"],cfg["q_len"];hq,hkv=cfg["num_q_heads"],cfg["num_kv_heads"];assert L==8 and cfg["head_dim"]==64 and hq==8*hkv and hkv%2==0;dev=qkv.device;G=torch.cuda.get_device_properties(dev).multi_processor_count;key=(str(dev),B,hq,hkv);sc=ad__AT8_SCRATCH.get(key)
 if sc is None:nslots=G+B;part=torch.empty((hkv//2)*nslots*L*16*64,dtype=torch.float32,device=dev);lse=torch.empty((hkv//2)*nslots*L*16,dtype=torch.float32,device=dev);sc=ad__AT8_SCRATCH[key]=(part,lse,nslots)
 part,lse,nslots=sc
 if out is None:out=torch.empty((B*L,hq*64),dtype=torch.bfloat16,device=dev)
 theta=cfg["rope_theta"];ad__at8_ext(B>=ad_AT8_QS_MINB).at8_forward(qkv.reshape(B*L,-1),cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,ad__at8_inv_freq(theta,dev),part,lse,out,B,hq,hkv,cfg["page_size"],cfg["window"],1 if theta else 0,float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),G,ad_AT8_MINCH,nslots,dbg,part if trace is None else trace);return out
ad__A8_CPP=r"""
#include <torch/extension.h>
void a8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor part,torch::Tensor lse,torch::Tensor out,torch::Tensor dbg,torch::Tensor cnt,int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,int64_t G,int64_t C,int64_t mode);
""";ad__A8_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
#define C1_NI 3
#define A8_NI C1_NI
#define C1_SEQ 0
#define A8_NCW 8
#define A8_NT ((A8_NCW+A8_NI+C1_NTW)*32)
#define A8_TB 17408
#define A8_PTS 1024
#define A8_SCS 4096
#define A8_MRG 8192
#define A8_TOFF 12288
#ifndef A8_QSPLIT
#define A8_QSPLIT 0
#endif
#define C1_NTW 1
#define C1_MD 0.f
#define C1_TH 0.5f
#define A1_EPS 1e-5f
#define A8_OFF 8.f
#ifndef A1_DBG
#define A1_DBG 0
#endif
#define A8_BACKOFF 128
#define A8_ABL 0
#define A8_FUSE 0
#ifndef A1_NOWAIT
#define A1_NOWAIT 0
#endif
#if A1_NOWAIT
#define A1_WAIT()do{}while(0)
#else
#define A1_WAIT()asm volatile("griddepcontrol.wait;":::"memory")
#endif
struct A1P{const bf16*qkv;const int64_t*cache_loc;uint8_t*kc;uint8_t*vc;const float*k_scale;const float*v_scale;const int*page_table;const int*seq_lens;float*part;float*lse;bf16*out;long long*dbg;u64 code_m,code_c;int*cnt;int Hq,Hkv,ps,max_pages,rs,G,C,L,ptv,fuse;float scale2;};
#define A1_DEV __device__ __forceinline__
#if A1_DBG
#define A1_ST(cond,k)do{if(cond){long long t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));p.dbg[(blockIdx.y*gridDim.x+blockIdx.x)*16+(k)]=t_;}}while(0)
#else
#define A1_ST(cond,k)do{}while(0)
#endif
#if A1_DBG
#define A8_TR(cond,slot)do{if((cond)&&blockIdx.x==0){long long t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));p.dbg[16*4096+(slot)]=t_;}}while(0)
#else
#define A8_TR(cond,slot)do{}while(0)
#endif
#if A1_DBG
#define A1_STX(cond,i,k)do{if(cond){long long t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));p.dbg[(i)*16+(k)]=t_;}}while(0)
#else
#define A1_STX(cond,i,k)do{}while(0)
#endif
#if A1_DBG>=2
#define A8_CK(cond,slot,dep)do{if((cond)&&blockIdx.x==0){long long t_=0;asm volatile("{ .reg .pred q; setp.ne.u32 q, %1, 0x7fc00001; @q mov.u64 %0, %%clock64; }":"+l"(t_):"r"(dep));p.dbg[16*4096+512+(slot)]=t_;}}while(0)
#else
#define A8_CK(cond,slot,dep)do{}while(0)
#endif
A1_DEV uint32_t a1_su32(const void*q){return(uint32_t)__cvta_generic_to_shared(q);}A1_DEV void a1_mbar_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(n):"memory");}A1_DEV bool a1_mbar_try(uint32_t b,int par){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(b),"r"(par):"memory");return ok!=0;}
#define A8_WH 0
A1_DEV bool a1_mbar_try_h(uint32_t b,int par){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(b),"r"(par),"r"(20000):"memory");return ok!=0;}A1_DEV void a1_mbar_wait(uint32_t b,int par){if(A8_WH==1){while(!a1_mbar_try_h(b,par)){}}else if(A8_WH==2){while(!a1_mbar_try(b,par))__nanosleep(64);}else{while(!a1_mbar_try(b,par)){}}}A1_DEV void a1_cp16(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");}A1_DEV void a1_cp4(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"::"r"(dst),"l"(src):"memory");}A1_DEV void a1_cp16z(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;"::"r"(dst),"l"(src):"memory");}A1_DEV void a1_cp_arrive(uint32_t b){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(b):"memory");}A1_DEV uint4 a1_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}A1_DEV uint2 a1_lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(a));return v;}A1_DEV float a1_ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}A1_DEV uint32_t a1_f2_e4m3x2(float lo,float hi){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return(uint32_t)r;}A1_DEV void a1_cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n":"=r"(lo),"=r"(hi):"r"(v));}A1_DEV void a1_mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}A1_DEV uint32_t a1_movt(uint32_t x){uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(y):"r"(x));return y;}A1_DEV uint32_t a1_h2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}A1_DEV float2 a1_e4m3x2_f2(uint32_t v){uint32_t h;asm("{.reg .b16 l;\n cvt.u16.u32 l, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n":"=r"(h):"r"(v));return __half22float2(*reinterpret_cast<__half2*>(&h));}A1_DEV float4 a1_ldr4(const float*q){float4 v;asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(q));return v;}A1_DEV float a1_ldr(const float*q){float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];":"=f"(v):"l"(q));return v;}A1_DEV float4 a8_ldr4(const float*q){float4 v;asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(q));return v;}A1_DEV float a8_ldr(const float*q){float v;asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];":"=f"(v):"l"(q));return v;}
A1_DEV void a8_qk64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}A1_DEV void a8_pv72(float(&d)[36],const uint32_t(&a)[4],uint64_t desc){
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}A1_DEV void a8_ldsm_t4(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a):"memory");}A1_DEV void a8_stsm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}A1_DEV void a8_bar_sync(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}A1_DEV void a8_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n"::"r"(id),"r"(n):"memory");}A1_DEV void a8_bar_arrive_pa16(int id,const uint32_t(&pa)[4][4]){asm volatile("bar.arrive %0, 256;\n"::"r"(id),"r"(pa[0][0]),"r"(pa[0][1]),"r"(pa[0][2]),"r"(pa[0][3]),"r"(pa[1][0]),"r"(pa[1][1]),"r"(pa[1][2]),"r"(pa[1][3]),"r"(pa[2][0]),"r"(pa[2][1]),"r"(pa[2][2]),"r"(pa[2][3]),"r"(pa[3][0]),"r"(pa[3][1]),"r"(pa[3][2]),"r"(pa[3][3]):"memory");}A1_DEV void a8_bar_arrive_pa(int id,const uint32_t(&pa)[2][4]){asm volatile("bar.arrive %0, 256;\n"::"r"(id),"r"(pa[0][0]),"r"(pa[0][1]),"r"(pa[0][2]),"r"(pa[0][3]),"r"(pa[1][0]),"r"(pa[1][1]),"r"(pa[1][2]),"r"(pa[1][3]):"memory");}A1_DEV void a8_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}A1_DEV void a8_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}A1_DEV void a8_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;\n":::"memory");}template<int N>A1_DEV void a8_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("":"+f"(x[i])::"memory");}A1_DEV uint64_t a8_desc(uint32_t saddr){return(uint64_t)((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}A1_DEV void a8_merge_row(const A1P&p,int j,int hq,uint8_t*sm,int tid,int lane,const uint8_t*mrg){constexpr int SG=A8_NT/16,NW=A8_NT/32,CK=(132+SG-1)/SG;float4*sm_o=reinterpret_cast<float4*>(sm);float*sm_l=reinterpret_cast<float*>(sm+NW*16*16);float*sm_m=sm_l+NW;const int sgp=tid>>4,ln=tid&15;const int hg=hq>>4,hl=hq&15,kvh=hq>>3;const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);const float sc=p.scale2*ksc;const long long rbase=(long long)hg*p.G*128+j*16+hl;const int ns=p.G;A1_WAIT();const bool nt_=sgp<=j&&sgp<8;const uint2 graw=*reinterpret_cast<const uint2*>(mrg+ln*8);uint2 qraw=make_uint2(0,0),kraw=qraw,vraw=qraw;if(nt_){qraw=*reinterpret_cast<const uint2*>(mrg+128+ln*8);kraw=*reinterpret_cast<const uint2*>(mrg+(2+2*sgp)*128+ln*8);vraw=*reinterpret_cast<const uint2*>(mrg+(3+2*sgp)*128+ln*8);}float4 pv[CK];float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){const int i=min(sgp+k*SG,ns-1);pv[k]=a8_ldr4(p.part+(rbase+(long long)i*128)*64+ln*4);lv[k]=sgp+k*SG<ns?a8_ldr(p.lse+rbase+(long long)i*128):-INFINITY;}float snew=-INFINITY;float4 vnew=make_float4(0.f,0.f,0.f,0.f);if(nt_){float qx[4],kx[4],vx[4];{const bf162 q01=*reinterpret_cast<const bf162*>(&qraw.x),q23=*reinterpret_cast<const bf162*>(&qraw.y);const bf162 k01=*reinterpret_cast<const bf162*>(&kraw.x),k23=*reinterpret_cast<const bf162*>(&kraw.y);const bf162 v01=*reinterpret_cast<const bf162*>(&vraw.x),v23=*reinterpret_cast<const bf162*>(&vraw.y);qx[0]=__low2float(q01);qx[1]=__high2float(q01);qx[2]=__low2float(q23);qx[3]=__high2float(q23);kx[0]=__low2float(k01);kx[1]=__high2float(k01);kx[2]=__low2float(k23);kx[3]=__high2float(k23);vx[0]=__low2float(v01);vx[1]=__high2float(v01);vx[2]=__low2float(v23);vx[3]=__high2float(v23);}float sq=qx[0]*qx[0]+qx[1]*qx[1]+qx[2]*qx[2]+qx[3]*qx[3];float sk=kx[0]*kx[0]+kx[1]*kx[1]+kx[2]*kx[2]+kx[3]*kx[3];
#pragma unroll
for(int sh=1;sh<16;sh<<=1){sq+=__shfl_xor_sync(0xffffu<<(lane&16),sq,sh);sk+=__shfl_xor_sync(0xffffu<<(lane&16),sk,sh);}const float rq=rsqrtf(sq*(1.f/64.f)+A1_EPS),rk=rsqrtf(sk*(1.f/64.f)+A1_EPS)*rul_rcp(ksc),rv=rul_rcp(vsc);const uint32_t q8=a1_f2_e4m3x2(qx[0]*rq,qx[1]*rq)|(a1_f2_e4m3x2(qx[2]*rq,qx[3]*rq)<<16);const uint32_t k8=a1_f2_e4m3x2(kx[0]*rk,kx[1]*rk)|(a1_f2_e4m3x2(kx[2]*rk,kx[3]*rk)<<16);const uint32_t v8=a1_f2_e4m3x2(vx[0]*rv,vx[1]*rv)|(a1_f2_e4m3x2(vx[2]*rv,vx[3]*rv)<<16);
#if A8_QSPLIT
float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);{const uint32_t l8=a1_f2_e4m3x2(qx[0]*rq-qa.x,qx[1]*rq-qa.y)|(a1_f2_e4m3x2(qx[2]*rq-qb.x,qx[3]*rq-qb.y)<<16);const float2 la=a1_e4m3x2_f2(l8),lb=a1_e4m3x2_f2(l8>>16);qa.x+=la.x;qa.y+=la.y;qb.x+=lb.x;qb.y+=lb.y;}
#else
const float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
#endif
const float2 ka=a1_e4m3x2_f2(k8),kb=a1_e4m3x2_f2(k8>>16);const float2 va=a1_e4m3x2_f2(v8),vb=a1_e4m3x2_f2(v8>>16);float dot=qa.x*ka.x+qa.y*ka.y+qb.x*kb.x+qb.y*kb.y;
#pragma unroll
for(int sh=1;sh<16;sh<<=1)dot+=__shfl_xor_sync(0xffffu<<(lane&16),dot,sh);snew=dot*sc;vnew=make_float4(va.x,va.y,vb.x,vb.y);if((hq&7)==0&&sgp==j){const long long crow=p.cache_loc[j];const int Hkv64=p.Hkv*64;*reinterpret_cast<uint32_t*>(p.kc+crow*Hkv64+kvh*64+ln*4)=k8;*reinterpret_cast<uint32_t*>(p.vc+crow*Hkv64+kvh*64+ln*4)=v8;}}float m=snew;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);float4 acc=make_float4(0.f,0.f,0.f,0.f);float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){const float wgt=lv[k]>-INFINITY?a1_ex2(lv[k]-m):0.f;acc.x+=pv[k].x*wgt;acc.y+=pv[k].y*wgt;acc.z+=pv[k].z*wgt;acc.w+=pv[k].w*wgt;lt+=wgt;}if(nt_){const float wgt=a1_ex2(snew-m);acc.x+=vnew.x*wgt;acc.y+=vnew.y*wgt;acc.z+=vnew.z*wgt;acc.w+=vnew.w*wgt;lt+=wgt;}for(int i=sgp+CK*SG;i<ns;i+=SG){const float lsv=a8_ldr(p.lse+rbase+(long long)i*128);if(!(lsv>-INFINITY))continue;const float4 ov=a8_ldr4(p.part+(rbase+(long long)i*128)*64+ln*4);const float mn=fmaxf(m,lsv);const float f=m>-INFINITY?a1_ex2(m-mn):0.f,wgt=a1_ex2(lsv-mn);acc.x=acc.x*f+ov.x*wgt;acc.y=acc.y*f+ov.y*wgt;acc.z=acc.z*f+ov.z*wgt;acc.w=acc.w*f+ov.w*wgt;lt=lt*f+wgt;m=mn;}{const float mo2=__shfl_xor_sync(~0u,m,16);const float mm=fmaxf(m,mo2);const float f=m>-INFINITY?a1_ex2(m-mm):0.f;acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);lt+=__shfl_xor_sync(~0u,lt,16);m=mm;}if(lane<16){sm_o[(tid>>5)*16+ln]=acc;if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}}__syncthreads();if(__all_sync(0xffffffffu,tid<32)){const int hh=lane>>4;float M=-INFINITY;
#pragma unroll 3
for(int k=hh;k<NW;k+=2)M=fmaxf(M,sm_m[k]);M=fmaxf(M,__shfl_xor_sync(~0u,M,16));float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 3
for(int k=hh;k<NW;k+=2){const float mk=sm_m[k];const float f=mk>-INFINITY?a1_ex2(mk-M):0.f;const float4 v=sm_o[k*16+ln];a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;}a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);l+=__shfl_xor_sync(~0u,l,16);const float s=vsc*rul_rcp(l);a.x*=s;a.y*=s;a.z*=s;a.w*=s;float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);if(hh==0){const bf162 g01=*reinterpret_cast<const bf162*>(&graw.x),g23=*reinterpret_cast<const bf162*>(&graw.y);const float s0=rul_rcp(1.f+__expf(-__low2float(g01))),s1=rul_rcp(1.f+__expf(-__high2float(g01)));const float s2=rul_rcp(1.f+__expf(-__low2float(g23))),s3=rul_rcp(1.f+__expf(-__high2float(g23)));const bf162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(long long)j*p.Hq*64+hq*64+ln*4)=ov;}}}
template<int PG>
__global__ void __launch_bounds__(A8_NT,1)a8_main(A1P p){
constexpr int NI=A8_NI,NTH=A8_NT;extern __shared__ __align__(1024)uint8_t a8_sm[];const int tid=threadIdx.x,lane=tid&31,pw=tid>>5;A1_ST(tid==0,0);const int hg=blockIdx.y,w=blockIdx.x;const int Pc=p.max_pages*p.ps-p.L;const int k0=w*p.C;const int nk=max(0,min(p.C,Pc-k0));const int ntl=(nk+63)>>6;const uint32_t bar0=a1_su32(a8_sm),tile0=bar0+A8_TOFF;const int sl=__ldg(p.seq_lens);const int nv=max(0,min(nk,sl-k0));int*spt=reinterpret_cast<int*>(a8_sm+A8_PTS);const bool ptv=p.ps==1&&p.ptv;const int sh_=PG?__ffs(p.ps)-1:0,pa0_=k0>>sh_;if constexpr(PG){if(nk>0){const int np=((k0+nk-1)>>sh_)-pa0_+1;for(int v=tid;v<np;v+=NTH)a1_cp4(bar0+A8_PTS+4*v,p.page_table+pa0_+v);}}if(ptv){for(int v=tid;v<(nk>>2);v+=NTH)a1_cp16(bar0+A8_PTS+16*v,p.page_table+k0+4*v);if(tid<(nk&3))a1_cp4(bar0+A8_PTS+4*((nk&~3)+tid),p.page_table+k0+(nk&~3)+tid);}if(tid==0){for(int t=0;t<ntl;t++){a1_mbar_init(bar0+8*t,NI*32);a1_mbar_init(bar0+128+8*t,1);}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}asm volatile("cp.async.wait_all;":::"memory");__syncthreads();A1_ST(tid==0,1);static_assert(A8_NI+C1_NTW==4||(C1_NTW==0&&A8_NI==4),"issuers + transposers = physical warps 0..3 (consumer warpgroups 4..7, 8..11)");const int cw=pw-4,h=(int)__reduce_max_sync(0xffffffffu,(unsigned)(cw>>2)),wl=cw&3,g=lane>>2,t4=lane&3;uint2 qraw[2][4];const bool iscons=pw>=4;if(iscons){A1_WAIT();asm volatile("griddepcontrol.launch_dependents;");
#pragma unroll
for(int rr=0;rr<2;rr++)
#pragma unroll
for(int q4=0;q4<4;q4++)qraw[rr][q4]=*reinterpret_cast<const uint2*>(p.qkv+(long long)(2*wl+rr)*p.rs+(hg*16+h*8+g)*64+16*q4+4*t4);if(cw==0&&p.fuse&&w<8*p.Hq){const int j=w>>4,hq=w&15,kvh=hq>>3;const int nrow=2+2*(j+1);for(int c=lane;c<nrow*8;c+=32){const int r=c>>3,ch=c&7;const bf16*src=r==0?p.qkv+(long long)j*p.rs+(p.Hq+2*p.Hkv+hq)*64:r==1?p.qkv+(long long)j*p.rs+hq*64:p.qkv+(long long)((r-2)>>1)*p.rs+(p.Hq+((r&1)?p.Hkv:0)+kvh)*64;a1_cp16(bar0+A8_MRG+r*128+ch*16,reinterpret_cast<const uint8_t*>(src)+ch*16);}}}auto transposer=[&](int tw,int tstep){const int ntv=(nv+63)>>6;for(int t=tw;t<ntv;t+=tstep){const uint32_t ob=tile0+t*A8_TB+16384;
#pragma unroll
for(int i=0;i<2;i++)asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};"::"r"(ob+(lane+32*i)*16),"r"(0x38383838u):"memory");}const int qm=lane>>3,rr8=lane&7;const int dsel=((qm&1)==0)?(rr8<4?2*rr8:2*rr8+1):(rr8<4?2*rr8+1:2*rr8);const uint32_t selA=(lane>>2)<4?0x6420u:0x7531u,selB=selA^0x1111u;for(int t=tw;t<ntv;t+=tstep){a1_mbar_wait(bar0+8*t,0);A8_TR(lane==0,256+t*4+0);const uint32_t Vs=tile0+t*A8_TB+8192;uint32_t wv[8][2][4];
#pragma unroll
for(int c=0;c<8;c++)
#pragma unroll
for(int kb=0;kb<2;kb++)a8_ldsm_t4(Vs+(32*kb+lane)*128+((c^(lane&7))<<4),wv[c][kb][0],wv[c][kb][1],wv[c][kb][2],wv[c][kb][3]);__syncwarp();
#pragma unroll
for(int c=0;c<8;c++){const int hh=c>>2,wl2=c&3;const uint32_t sa=Vs+(wl2*16+dsel)*128+(((hh*4+(qm>>1))^(dsel&7))<<4);
#pragma unroll
for(int kb=0;kb<2;kb++)a8_stsm4(sa^(kb<<5),__byte_perm(wv[c][kb][0],wv[c][kb][1],selA),__byte_perm(wv[c][kb][0],wv[c][kb][1],selB),__byte_perm(wv[c][kb][2],wv[c][kb][3],selA),__byte_perm(wv[c][kb][2],wv[c][kb][3],selB));}asm volatile("fence.proxy.async.shared::cta;\n":::"memory");__syncwarp();if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar0+128+8*t):"memory");A8_TR(lane==0,256+t*4+1);}};if(__all_sync(0xffffffffu,pw<NI)){constexpr int RPT=(64+NI*4-1)/(NI*4);const int sub=tid&7;const int Hkv64=p.Hkv*64;const uint8_t*kgb=p.kc+hg*128+sub*16;const uint8_t*vgb=p.vc+hg*128+sub*16;
#pragma unroll 1
for(int t=0;t<ntl;t++){
#pragma unroll
for(int r=0;r<RPT;r++){const int key=(tid>>3)+r*(NI*4);if((64%(NI*4))!=0&&key>=64)continue;const uint32_t kdst=tile0+t*A8_TB+key*128+((sub^(key&7))<<4);const int j=t*64+key;if(j<nv){const int pos=k0+j;const int row=PG?(spt[(pos>>sh_)-pa0_]<<sh_)|(pos&(p.ps-1)):ptv?spt[j]:p.ps==1?__ldg(p.page_table+pos):__ldg(p.page_table+pos/p.ps)*p.ps+pos%p.ps;const long long go=(long long)row*Hkv64;a1_cp16(kdst,kgb+go);a1_cp16(kdst+8192,vgb+go);}else{a1_cp16z(kdst,p.kc);a1_cp16z(kdst+8192,p.vc);}}a1_cp_arrive(bar0+8*t);}A1_ST(tid==0,2);if(C1_NTW==0)transposer(pw,NI);}else if(__all_sync(0xffffffffu,!iscons)){transposer(pw-NI,C1_NTW);}else{const float ksc=__ldg(p.k_scale);const float sc=p.scale2*ksc;uint32_t qa[2][4];
#if A8_QSPLIT
uint32_t ql[2][4];
#endif
#pragma unroll
for(int rr=0;rr<2;rr++){float x[16];
#pragma unroll
for(int q4=0;q4<4;q4++){const uint2 raw=qraw[rr][q4];const bf162 x01=*reinterpret_cast<const bf162*>(&raw.x);const bf162 x23=*reinterpret_cast<const bf162*>(&raw.y);x[4*q4]=__low2float(x01);x[4*q4+1]=__high2float(x01);x[4*q4+2]=__low2float(x23);x[4*q4+3]=__high2float(x23);}float ss=0.f;
#pragma unroll
for(int i=0;i<16;i++)ss+=x[i]*x[i];ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);uint32_t pk[4];
#pragma unroll
for(int q4=0;q4<4;q4++)pk[q4]=a1_f2_e4m3x2(x[4*q4]*r,x[4*q4+1]*r)|(a1_f2_e4m3x2(x[4*q4+2]*r,x[4*q4+3]*r)<<16);qa[0][rr]=pk[0];qa[0][2+rr]=pk[1];qa[1][rr]=pk[2];qa[1][2+rr]=pk[3];
#if A8_QSPLIT
{uint32_t pl[4];
#pragma unroll
for(int q4=0;q4<4;q4++){const float2 ha=a1_e4m3x2_f2(pk[q4]),hb=a1_e4m3x2_f2(pk[q4]>>16);pl[q4]=a1_f2_e4m3x2(x[4*q4]*r-ha.x,x[4*q4+1]*r-ha.y)|(a1_f2_e4m3x2(x[4*q4+2]*r-hb.x,x[4*q4+3]*r-hb.y)<<16);}ql[0][rr]=pl[0];ql[0][2+rr]=pl[1];ql[1][rr]=pl[2];ql[1][2+rr]=pl[3];}
#endif
}A1_ST(cw==0&&lane==0,3);const int wt=wl*32+lane;const int ntv=(int)__reduce_max_sync(0xffffffffu,(unsigned)((nv+63)>>6));float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;a8_pin(o);float s[64];
#pragma unroll
for(int i=0;i<64;i++)s[i]=0.f;a8_pin(s);uint32_t pa[4][4];
#pragma unroll
for(int i=0;i<4;i++)pa[i][0]=pa[i][1]=pa[i][2]=pa[i][3]=0u;float m0=-1e30f,m1=-1e30f,of0=0.f,of1=0.f,mx0=0.f,mx1=0.f;const int np=(ntv+1)>>1;auto mask=[&](int i){const int nval=nv-i*128;if(nval<128){
#pragma unroll
for(int jj=0;jj<16;jj++){const int col=8*jj+2*t4;if(col>=nval){s[4*jj]=-INFINITY;s[4*jj+2]=-INFINITY;}if(col+1>=nval){s[4*jj+1]=-INFINITY;s[4*jj+3]=-INFINITY;}}}};auto local_max=[&](){float a0=fmaxf(s[0],s[1]),a1=fmaxf(s[4],s[5]),b0=fmaxf(s[2],s[3]),b1=fmaxf(s[6],s[7]);
#pragma unroll
for(int jj=2;jj<16;jj+=2){a0=fmaxf(a0,fmaxf(s[4*jj],s[4*jj+1]));a1=fmaxf(a1,fmaxf(s[4*jj+4],s[4*jj+5]));b0=fmaxf(b0,fmaxf(s[4*jj+2],s[4*jj+3]));b1=fmaxf(b1,fmaxf(s[4*jj+6],s[4*jj+7]));}mx0=fmaxf(a0,a1)*sc;mx1=fmaxf(b0,b1)*sc;};auto bump_max=[&](float&c0,float&c1){mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));const float mn0=mx0>m0+C1_TH?mx0+C1_MD:m0,mn1=mx1>m1+C1_TH?mx1+C1_MD:m1;c0=a1_ex2(m0-mn0);c1=a1_ex2(m1-mn1);m0=mn0;m1=mn1;of0=A8_OFF-mn0;of1=A8_OFF-mn1;};auto exps=[&](float sc){
#pragma unroll
for(int ks=0;ks<4;ks++){float pp[16];
#pragma unroll
for(int q=0;q<16;q++){const int j=4*ks+(q>>2),e=q&3;pp[q]=A8_ABL&1?fmaf(s[4*j+e],sc,(e<2)?of0:of1):a1_ex2(fmaf(s[4*j+e],sc,(e<2)?of0:of1));}pa[ks][0]=a1_f2_e4m3x2(pp[0],pp[1])|(a1_f2_e4m3x2(pp[4],pp[5])<<16);pa[ks][1]=a1_f2_e4m3x2(pp[2],pp[3])|(a1_f2_e4m3x2(pp[6],pp[7])<<16);pa[ks][2]=a1_f2_e4m3x2(pp[8],pp[9])|(a1_f2_e4m3x2(pp[12],pp[13])<<16);pa[ks][3]=a1_f2_e4m3x2(pp[10],pp[11])|(a1_f2_e4m3x2(pp[14],pp[15])<<16);}};float(&sA)[32]=*reinterpret_cast<float(*)[32]>(&s[0]);float(&sB)[32]=*reinterpret_cast<float(*)[32]>(&s[32]);auto qk_pair=[&](int i){const int ta=2*i,tb=min(2*i+1,ntv-1);const uint64_t ka=a8_desc(tile0+ta*A8_TB+h*64),kb=a8_desc(tile0+tb*A8_TB+h*64);
#if A8_QSPLIT
a8_qk64(sA,ql[0],ka,0);a8_qk64(sA,ql[1],ka+2,1);a8_qk64(sB,ql[0],kb,0);a8_qk64(sB,ql[1],kb+2,1);a8_qk64(sA,qa[0],ka,1);a8_qk64(sA,qa[1],ka+2,1);a8_qk64(sB,qa[0],kb,1);a8_qk64(sB,qa[1],kb+2,1);
#else
a8_qk64(sA,qa[0],ka,0);a8_qk64(sA,qa[1],ka+2,1);a8_qk64(sB,qa[0],kb,0);a8_qk64(sB,qa[1],kb+2,1);
#endif
};if(C1_SEQ||(A8_ABL&16))for(int t=0;t<ntv;t++)a1_mbar_wait(bar0+128+8*t,0);if(wt==0)asm volatile("st.shared.f32 [%0], %1;\n st.shared.u32 [%2], 0;\n"::"r"(bar0+A8_SCS+4*h),"f"(sc),"r"(bar0+A8_SCS+8+4*h):"memory");if(np>0&&!(A8_ABL&16)){if(h==1)a8_bar_arrive(1,256);a1_mbar_wait(bar0+128,0);if(ntv>1)a1_mbar_wait(bar0+128+8,0);a8_wg_fence();qk_pair(0);a8_wg_commit();a8_wg_wait0();a8_pin(s);mask(0);local_max();{float c0,c1;bump_max(c0,c1);}for(int i=0;i<np;i++){a8_bar_sync(1+h,256);float sct;uint32_t zt;asm volatile("ld.shared.f32 %0, [%2];\n ld.shared.u32 %1, [%3];\n":"=f"(sct),"=r"(zt):"r"(bar0+A8_SCS+4*h),"r"(bar0+A8_SCS+8+4*h):"memory");A8_TR(wl==0&&lane==0,(h*16+i)*8+0);exps(sct);uint32_t dep=0;
#pragma unroll
for(int ks=0;ks<4;ks++)dep|=(pa[ks][0]|pa[ks][1])|(pa[ks][2]|pa[ks][3]);if(!(h==1&&i==np-1))a8_bar_arrive_pa16(1+(h^1)+(int)(zt&dep),pa);A8_TR(wl==0&&lane==0,(h*16+i)*8+1);const bool nx=i+1<np;const int in_=nx?i+1:i;if(nx){a1_mbar_wait(bar0+128+8*(2*in_),0);if(2*in_+1<ntv)a1_mbar_wait(bar0+128+8*(2*in_+1),0);}A8_TR(wl==0&&lane==0,(h*16+i)*8+2);const int va=2*i,vb=min(2*i+1,ntv-1);const uint64_t vda=a8_desc(tile0+va*A8_TB+8192+h*64),vdb=a8_desc(tile0+vb*A8_TB+8192+h*64);a8_pin(o);a8_wg_fence();qk_pair(in_);a8_pv72(o,pa[0],vda);a8_pv72(o,pa[1],vda+2);a8_pv72(o,pa[2],vdb);a8_pv72(o,pa[3],vdb+2);a8_wg_commit();a8_wg_wait0();a8_pin(s);a8_pin(o);
#if A8_QSPLIT
asm volatile("":"+r"(ql[0][0]),"+r"(ql[0][1]),"+r"(ql[0][2]),"+r"(ql[0][3]),"+r"(ql[1][0]),"+r"(ql[1][1]),"+r"(ql[1][2]),"+r"(ql[1][3])::"memory");
#endif
asm volatile("":"+r"(pa[0][0]),"+r"(pa[0][1]),"+r"(pa[0][2]),"+r"(pa[0][3]),"+r"(pa[1][0]),"+r"(pa[1][1]),"+r"(pa[1][2]),"+r"(pa[1][3])::"memory");asm volatile("":"+r"(pa[2][0]),"+r"(pa[2][1]),"+r"(pa[2][2]),"+r"(pa[2][3]),"+r"(pa[3][0]),"+r"(pa[3][1]),"+r"(pa[3][2]),"+r"(pa[3][3])::"memory");if(nx){mask(in_);local_max();if(__any_sync(~0u,mx0>m0+C1_TH||mx1>m1+C1_TH)){float c0,c1;bump_max(c0,c1);
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}}}A8_TR(wl==0&&lane==0,(h*16+i)*8+3);}}A1_ST(cw==0&&lane==0,4);
#pragma unroll
for(int hf=0;hf<2;hf++){const float Ls=hf?o[34]:o[32],M=hf?m1:m0;const float inv=Ls>0.f?rul_rcp(Ls):0.f;const int tok=2*wl+hf,hl=h*8+g;const long long prow=(long long)(hg*p.G+w)*128+tok*16+hl;float*dst=p.part+prow*64+2*t4;
#pragma unroll
for(int jj=0;jj<8;jj++)*reinterpret_cast<float2*>(dst+8*jj)=make_float2(o[4*jj+2*hf]*inv,o[4*jj+2*hf+1]*inv);if(t4==0)p.lse[prow]=Ls>0.f?M+__log2f(Ls)-A8_OFF:-INFINITY;}}asm volatile("cp.async.wait_all;":::"memory");A1_ST(tid==0,6);if(!p.fuse)return;__threadfence();__syncthreads();if(tid==0){asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(p.cnt):"memory");int c;asm volatile("ld.acquire.gpu.s32 %0, [%1];":"=r"(c):"l"(p.cnt):"memory");while(c<p.G){__nanosleep(A8_BACKOFF);asm volatile("ld.acquire.gpu.s32 %0, [%1];":"=r"(c):"l"(p.cnt):"memory");}}__syncthreads();A1_ST(tid==0,8);if(w<8*p.Hq)a8_merge_row(p,w>>4,w&15,a8_sm+A8_TOFF,tid,lane,a8_sm+A8_MRG);__syncthreads();if(tid==0){int d;asm volatile("atom.add.relaxed.gpu.s32 %0, [%1], 1;":"=r"(d):"l"(p.cnt+1):"memory");if(d==p.G-1){p.cnt[0]=0;p.cnt[1]=0;}}A1_ST(tid==0,9);}
__global__ void __launch_bounds__(512)a8_comb(A1P p){
constexpr int SG=32,NW=16,CK=5;__shared__ float4 sm_o[NW][16];__shared__ float sm_l[NW],sm_m[NW];asm volatile("griddepcontrol.launch_dependents;");const int tid=threadIdx.x,lane=tid&31,sgp=tid>>4,ln=tid&15;const int hq=blockIdx.x,j=blockIdx.y,hg=hq>>4,hl=hq&15,kvh=hq>>3;const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);const float sc=p.scale2*ksc;const long long rbase=(long long)hg*p.G*128+j*16+hl;const int ns=p.G;A1_STX(tid==0,p.G*(p.Hkv/2)+j*p.Hq+hq,0);const long long crow=((hq&7)==0&&sgp==j)?p.cache_loc[j]:0ll;const bool nt_=sgp<=j&&sgp<8;const bf16*rowj=p.qkv+(long long)j*p.rs;const uint2 graw=*reinterpret_cast<const uint2*>(rowj+(p.Hq+2*p.Hkv)*64+hq*64+ln*4);uint2 qraw=make_uint2(0,0),kraw=qraw,vraw=qraw;if(nt_){const bf16*rowi=p.qkv+(long long)sgp*p.rs;qraw=*reinterpret_cast<const uint2*>(rowj+hq*64+ln*4);kraw=*reinterpret_cast<const uint2*>(rowi+(p.Hq+kvh)*64+ln*4);vraw=*reinterpret_cast<const uint2*>(rowi+(p.Hq+p.Hkv+kvh)*64+ln*4);}float snew=-INFINITY;float4 vnew=make_float4(0.f,0.f,0.f,0.f);if(nt_){float qx[4],kx[4],vx[4];{const bf162 q01=*reinterpret_cast<const bf162*>(&qraw.x),q23=*reinterpret_cast<const bf162*>(&qraw.y);const bf162 k01=*reinterpret_cast<const bf162*>(&kraw.x),k23=*reinterpret_cast<const bf162*>(&kraw.y);const bf162 v01=*reinterpret_cast<const bf162*>(&vraw.x),v23=*reinterpret_cast<const bf162*>(&vraw.y);qx[0]=__low2float(q01);qx[1]=__high2float(q01);qx[2]=__low2float(q23);qx[3]=__high2float(q23);kx[0]=__low2float(k01);kx[1]=__high2float(k01);kx[2]=__low2float(k23);kx[3]=__high2float(k23);vx[0]=__low2float(v01);vx[1]=__high2float(v01);vx[2]=__low2float(v23);vx[3]=__high2float(v23);}float sq=qx[0]*qx[0]+qx[1]*qx[1]+qx[2]*qx[2]+qx[3]*qx[3];float sk=kx[0]*kx[0]+kx[1]*kx[1]+kx[2]*kx[2]+kx[3]*kx[3];
#pragma unroll
for(int sh=1;sh<16;sh<<=1){sq+=__shfl_xor_sync(0xffffu<<(lane&16),sq,sh);sk+=__shfl_xor_sync(0xffffu<<(lane&16),sk,sh);}const float rq=rsqrtf(sq*(1.f/64.f)+A1_EPS),rk=rsqrtf(sk*(1.f/64.f)+A1_EPS)*rul_rcp(ksc),rv=rul_rcp(vsc);const uint32_t q8=a1_f2_e4m3x2(qx[0]*rq,qx[1]*rq)|(a1_f2_e4m3x2(qx[2]*rq,qx[3]*rq)<<16);const uint32_t k8=a1_f2_e4m3x2(kx[0]*rk,kx[1]*rk)|(a1_f2_e4m3x2(kx[2]*rk,kx[3]*rk)<<16);const uint32_t v8=a1_f2_e4m3x2(vx[0]*rv,vx[1]*rv)|(a1_f2_e4m3x2(vx[2]*rv,vx[3]*rv)<<16);
#if A8_QSPLIT
float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);{const uint32_t l8=a1_f2_e4m3x2(qx[0]*rq-qa.x,qx[1]*rq-qa.y)|(a1_f2_e4m3x2(qx[2]*rq-qb.x,qx[3]*rq-qb.y)<<16);const float2 la=a1_e4m3x2_f2(l8),lb=a1_e4m3x2_f2(l8>>16);qa.x+=la.x;qa.y+=la.y;qb.x+=lb.x;qb.y+=lb.y;}
#else
const float2 qa=a1_e4m3x2_f2(q8),qb=a1_e4m3x2_f2(q8>>16);
#endif
const float2 ka=a1_e4m3x2_f2(k8),kb=a1_e4m3x2_f2(k8>>16);const float2 va=a1_e4m3x2_f2(v8),vb=a1_e4m3x2_f2(v8>>16);float dot=qa.x*ka.x+qa.y*ka.y+qb.x*kb.x+qb.y*kb.y;
#pragma unroll
for(int sh=1;sh<16;sh<<=1)dot+=__shfl_xor_sync(0xffffu<<(lane&16),dot,sh);snew=dot*sc;vnew=make_float4(va.x,va.y,vb.x,vb.y);if((hq&7)==0&&sgp==j){const int Hkv64=p.Hkv*64;*reinterpret_cast<uint32_t*>(p.kc+crow*Hkv64+kvh*64+ln*4)=k8;*reinterpret_cast<uint32_t*>(p.vc+crow*Hkv64+kvh*64+ln*4)=v8;}}A1_WAIT();float4 pv[CK];float lv[CK];
#pragma unroll
for(int k=0;k<CK;k++){const int i=sgp+k*SG;if(i<ns){pv[k]=*reinterpret_cast<const float4*>(p.part+(rbase+(long long)i*128)*64+ln*4);lv[k]=p.lse[rbase+(long long)i*128];}else{pv[k]=make_float4(0.f,0.f,0.f,0.f);lv[k]=-INFINITY;}}float m=-INFINITY;
#pragma unroll
for(int k=0;k<CK;k++)m=fmaxf(m,lv[k]);m=fmaxf(m,snew);float4 acc=make_float4(0.f,0.f,0.f,0.f);float lt=0.f;
#pragma unroll
for(int k=0;k<CK;k++){const float wgt=lv[k]>-INFINITY?a1_ex2(lv[k]-m):0.f;acc.x+=pv[k].x*wgt;acc.y+=pv[k].y*wgt;acc.z+=pv[k].z*wgt;acc.w+=pv[k].w*wgt;lt+=wgt;}if(nt_){const float wgt=a1_ex2(snew-m);acc.x+=vnew.x*wgt;acc.y+=vnew.y*wgt;acc.z+=vnew.z*wgt;acc.w+=vnew.w*wgt;lt+=wgt;}for(int i=sgp+CK*SG;i<ns;i+=SG){const float lsv=p.lse[rbase+(long long)i*128];if(!(lsv>-INFINITY))continue;const float4 ov=*reinterpret_cast<const float4*>(p.part+(rbase+(long long)i*128)*64+ln*4);const float mn=fmaxf(m,lsv);const float f=m>-INFINITY?a1_ex2(m-mn):0.f,wgt=a1_ex2(lsv-mn);acc.x=acc.x*f+ov.x*wgt;acc.y=acc.y*f+ov.y*wgt;acc.z=acc.z*f+ov.z*wgt;acc.w=acc.w*f+ov.w*wgt;lt=lt*f+wgt;m=mn;}{const float mo2=__shfl_xor_sync(~0u,m,16);const float mm=fmaxf(m,mo2);const float f=m>-INFINITY?a1_ex2(m-mm):0.f;acc.x*=f;acc.y*=f;acc.z*=f;acc.w*=f;lt*=f;acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);lt+=__shfl_xor_sync(~0u,lt,16);m=mm;}if(lane<16){sm_o[tid>>5][ln]=acc;if(ln==0){sm_l[tid>>5]=lt;sm_m[tid>>5]=m;}}__syncthreads();if(__all_sync(0xffffffffu,tid<32)){const int hh=lane>>4;float M=-INFINITY;
#pragma unroll 4
for(int k=hh;k<NW;k+=2)M=fmaxf(M,sm_m[k]);M=fmaxf(M,__shfl_xor_sync(~0u,M,16));float4 a=make_float4(0.f,0.f,0.f,0.f);float l=0.f;
#pragma unroll 4
for(int k=hh;k<NW;k+=2){const float mk=sm_m[k];const float f=mk>-INFINITY?a1_ex2(mk-M):0.f;const float4 v=sm_o[k][ln];a.x+=v.x*f;a.y+=v.y*f;a.z+=v.z*f;a.w+=v.w*f;l+=sm_l[k]*f;}a.x+=__shfl_xor_sync(~0u,a.x,16);a.y+=__shfl_xor_sync(~0u,a.y,16);a.z+=__shfl_xor_sync(~0u,a.z,16);a.w+=__shfl_xor_sync(~0u,a.w,16);l+=__shfl_xor_sync(~0u,l,16);const float s=vsc*rul_rcp(l);a.x*=s;a.y*=s;a.z*=s;a.w*=s;float ss=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+A1_EPS);if(hh==0){const bf162 g01=*reinterpret_cast<const bf162*>(&graw.x),g23=*reinterpret_cast<const bf162*>(&graw.y);const float s0=rul_rcp(1.f+__expf(-__low2float(g01))),s1=rul_rcp(1.f+__expf(-__high2float(g01)));const float s2=rul_rcp(1.f+__expf(-__low2float(g23))),s3=rul_rcp(1.f+__expf(-__high2float(g23)));const bf162 o01=__floats2bfloat162_rn(a.x*r*s0,a.y*r*s1),o23=__floats2bfloat162_rn(a.z*r*s2,a.w*r*s3);uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(long long)j*p.Hq*64+hq*64+ln*4)=ov;}}A1_STX(tid==0,p.G*(p.Hkv/2)+j*p.Hq+hq,1);}void a8_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor part,torch::Tensor lse,torch::Tensor out,torch::Tensor dbg,torch::Tensor cnt,int64_t Hq,int64_t Hkv,int64_t page_size,double qk_factor,double sm_scale,int64_t G,int64_t C,int64_t mode){A1P p;p.qkv=reinterpret_cast<const bf16*>(qkv.data_ptr());p.cache_loc=cache_loc.data_ptr<int64_t>();p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();p.page_table=page_table.data_ptr<int>();p.seq_lens=seq_lens.data_ptr<int>();p.part=part.data_ptr<float>();p.lse=lse.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());p.Hq=Hq;p.Hkv=Hkv;p.ps=page_size;p.max_pages=page_table.size(1);p.rs=qkv.size(-1);p.G=G;p.C=C;p.L=8;p.cnt=cnt.data_ptr<int>();int nsm=0;cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,qkv.get_device());p.fuse=(A8_FUSE&&Hkv==2&&G>=8*Hq&&G<=nsm)?1:0;p.ptv=(reinterpret_cast<uintptr_t>(p.page_table)&15)==0;constexpr u64 cva_m=0ull,cva_c=0ull;p.code_m=cva_m;p.code_c=cva_c;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();const int ntl=(int)((C+63)/64);const int smem=A8_TOFF+(ntl<3?3:ntl)*A8_TB;static int smem_set=0;if(smem>smem_set){
cudaFuncSetAttribute(a8_main<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);cudaFuncSetAttribute(a8_main<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
smem_set=smem;}static bool carve=false;if(!carve){cudaFuncSetAttribute(a8_comb,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaFuncSetAttribute(a8_main<0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);cudaFuncSetAttribute(a8_main<1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
carve=true;}cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)G,(unsigned)(Hkv/2));cfg.blockDim=dim3(A8_NT);cfg.dynamicSmemBytes=smem;cfg.stream=stream;cfg.attrs=attr;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,page_size>1&&!(page_size&(page_size-1))?a8_main<1>:a8_main<0>,p);
if((mode&4)||p.fuse)return;cfg.gridDim=dim3((unsigned)Hq,8);cfg.blockDim=dim3(512);cfg.dynamicSmemBytes=0;cudaLaunchKernelEx(&cfg,a8_comb,p);}
""";ad__A8_EXT=None;ad__A8_LOCK=threading.Lock();ad_A8_NTL=12
def ad__a8_ext():
 global ad__A8_EXT
 with ad__A8_LOCK:
  if ad__A8_EXT is None:
   major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch
   try:flags=["-O3","-lineinfo"]+os.environ.get("A8_FLAGS","").split()+(["-DA8_QSPLIT=1"]if(ad_AD_QSPLIT and ad_AD_QS_A8)else[]);tag=hashlib.sha1((ad__A8_CPP+ad__A8_CUDA+" ".join(flags)).encode()).hexdigest()[:10];ad__A8_EXT=load_inline(name=f"att1a8_{major}{minor}_{tag}",cpp_sources=ad__A8_CPP,cuda_sources=ad__A8_CUDA,functions=["a8_forward"],extra_cuda_cflags=flags,verbose=bool(os.environ.get("A1_VERBOSE")))
   finally:
    if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
    else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return ad__A8_EXT
ad__A8_SCRATCH={};ad_A8_MODE=int(os.environ.get("A8_MODE","0"));ad_A8_DBG={}
def ad__a8_split(cfg,max_pages,G):pc=max_pages*cfg["page_size"]-cfg["q_len"];c=(pc+G-1)//G;return(c+15)&~15
def ad_a8_supported(cfg,max_pages=None,G=132):
 if not(cfg["window"]==0 and cfg["q_len"]==8 and cfg["batch"]==1 and cfg["head_dim"]==64 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and cfg["num_kv_heads"]%2==0):return False
 if max_pages is not None and ad__a8_split(cfg,max_pages,G)>ad_A8_NTL*64:return False
 return True
def ad_a8_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out=None):
 B,L=cfg["batch"],cfg["q_len"];hq,hkv=cfg["num_q_heads"],cfg["num_kv_heads"];dev=qkv.device;G=torch.cuda.get_device_properties(dev).multi_processor_count;C=ad__a8_split(cfg,page_table.shape[1],G);assert ad_a8_supported(cfg)and C<=ad_A8_NTL*64;key=(str(dev),hq,hkv);sc=ad__A8_SCRATCH.get(key)
 if sc is None:part=torch.empty((hkv//2)*G*128*64,dtype=torch.float32,device=dev);lse=torch.empty((hkv//2)*G*128,dtype=torch.float32,device=dev);dbg=torch.zeros(16*4096+1024,dtype=torch.int64,device=dev);cnt=torch.zeros(2,dtype=torch.int32,device=dev);sc=ad__A8_SCRATCH[key]=(part,lse,dbg,cnt);ad_A8_DBG[key]=dbg
 part,lse,dbg,cnt=sc
 if out is None:out=torch.empty((B*L,hq*64),dtype=torch.bfloat16,device=dev)
 ad__a8_ext().a8_forward(qkv.reshape(B*L,-1),cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,part,lse,out,dbg,cnt,hq,hkv,cfg["page_size"],float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),G,C,ad_A8_MODE);return out
ad_ATS_CPP=r"""
#include <torch/extension.h>
void ats_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor inv_freq,torch::Tensor out,torch::Tensor dbg,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t cid,int64_t early);
""";ad_ATS_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
#define ATS_EPS 1e-5f
#define ATS_TAU 8.f
#ifndef ATS_NOWAIT
#define ATS_NOWAIT 0
#endif
#ifndef ATS_QS
#define ATS_QS 0
#endif
#define ATS_NOSPEC 0
#if ATS_NOWAIT
#define ATS_WAIT()do{}while(0)
#else
#define ATS_WAIT()asm volatile("griddepcontrol.wait;":::"memory")
#endif
struct AtsP{const bf16*qkv;const int64_t*cache_loc;uint8_t*kc;uint8_t*vc;const float*k_scale;const float*v_scale;const int*page_table;const int*seq_lens;const float*inv_freq;bf16*out;long long*dbg;int Hq,Hkv,ps_shift,window,max_pages,rs,rope;float scale2;};
#define ATS_DEV __device__ __forceinline__
#define ATS_ST(cond,k)do{}while(0)
#define ATS_STD(cond,k,dep)do{}while(0)
ATS_DEV uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}ATS_DEV void cp_async16(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src):"memory");}ATS_DEV void cp_async16z(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"::"r"(dst),"l"(src):"memory");}ATS_DEV uint4 lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}ATS_DEV uint2 lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n":"=r"(v.x),"=r"(v.y):"r"(a));return v;}ATS_DEV float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}ATS_DEV uint32_t f2_to_e4m3x2(float lo,float hi){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return(uint32_t)r;}ATS_DEV void cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n":"=r"(lo),"=r"(hi):"r"(v));}ATS_DEV void mma_f16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}ATS_DEV uint32_t pack_h2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}ATS_DEV uint32_t movm_t(uint32_t x){uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n":"=r"(y):"r"(x));return y;}ATS_DEV void mbar_init(uint32_t a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(a),"r"(n):"memory");}ATS_DEV void cp_mbar_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(a):"memory");}ATS_DEV void mbar_wait0(uint32_t a){uint32_t ok;do{asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n":"=r"(ok):"r"(a):"memory");}while(!ok);}ATS_DEV void mbar_wait0_cl(uint32_t a){uint32_t ok;do{asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n":"=r"(ok):"r"(a):"memory");}while(!ok);}ATS_DEV void mbar_arrive_tx(uint32_t a,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(a),"r"(bytes):"memory");}ATS_DEV void st_async_v4(uint32_t a,float4 v,uint32_t mb){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"::"r"(a),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(mb):"memory");}ATS_DEV void st_async_v2(uint32_t a,float x,float y,uint32_t mb){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n"::"r"(a),"f"(x),"f"(y),"r"(mb):"memory");}ATS_DEV uint2 ld_coh_u2(const void*ptr){uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n":"=r"(v.x),"=r"(v.y):"l"(ptr):"memory");return v;}ATS_DEV int ld_i32(const int*ptr){int v;asm volatile("ld.global.b32 %0, [%1];\n":"=r"(v):"l"(ptr):"memory");return v;}ATS_DEV float ld_f32(const float*ptr){float v;asm volatile("ld.global.f32 %0, [%1];\n":"=f"(v):"l"(ptr):"memory");return v;}ATS_DEV long long ld_i64(const int64_t*ptr){long long v;asm volatile("ld.global.b64 %0, [%1];\n":"=l"(v):"l"(ptr):"memory");return v;}ATS_DEV void cl_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");}ATS_DEV void cl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n":::"memory");}
ATS_DEV uint32_t mapa(uint32_t a,int rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r): "r"(a), "r"(rank));return r;}
ATS_DEV void named_bar(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}template<int HS>ATS_DEV uint32_t koff(int key,int c){if(HS==2)return key*128+((c^((key&1)<<2))<<4);return key*64+(c<<4);}template<int HS>ATS_DEV uint32_t voff(int key,int c){if(HS==2)return key*128+((c^(((key>>1)&3)<<1))<<4);return(key>>1)*128+(((((key&1)<<2)|c)^(((key>>1)&1)<<2))<<4);}template<int HS,int C,int NQW,int NGW,int LQ>struct AtsCfg{static constexpr int NW=NQW+NGW,NT=32*NW;static constexpr int NMAX=2048;static constexpr int TK=(((NMAX+C-1)/C)+15)/16*16;static constexpr int NB=TK/16;static constexpr int NTASK=HS*NB;static constexpr int RB=HS*64;static constexpr int KVO=TK*RB;static constexpr int KVB=2*TK*RB;static constexpr int ROWS=HS*8;static constexpr int NRO=(ROWS+C-1)/C;static constexpr int LPR=RB/16;static constexpr int KPI=32/LPR;static constexpr int GI=16/KPI;static constexpr int NBG=(NB+NGW-1)/NGW;static constexpr int NVQ=HS*8;static constexpr int NVK=2*HS*LQ;static constexpr int NPQ=(NVQ*16+32*NQW-1)/(32*NQW);static constexpr int NPK=(NVK*16+32*NGW-1)/(32*NGW);static constexpr int PART=0+KVB;static constexpr int PML=PART+NW*8*64*4;static constexpr int Q8=PML+NW*8*8;static constexpr int OB=Q8+HS*8*64*(1+ATS_QS);static constexpr int OM=OB+NRO*C*64*4;static constexpr int SCL=OM+NRO*C*8;static constexpr int MB=(SCL+8+7)/8*8;static constexpr int SMEM=MB+(NB+1)*8;static_assert(NTASK%NW==0||NTASK<NW,"tasks per warp");static_assert(NW%HS==0,"a warp keeps one kv head");static_assert(NRO<=NQW,"owner rows on Q warps");};
template<int HS,int C,int E,int NQW,int NGW,int LQ>
__global__ void __launch_bounds__(32*(NQW+NGW),(LQ>1?2:1))ats_kernel(AtsP p){using Cf=AtsCfg<HS,C,NQW,NGW,LQ>;constexpr int NW=Cf::NW,NT=Cf::NT,NB=Cf::NB,ROWS=Cf::ROWS,NRO=Cf::NRO;constexpr int RB=Cf::RB,KVO=Cf::KVO;extern __shared__ __align__(128)uint8_t smem[];const uint32_t sb=smem_u32(smem);const uint32_t kv_u=sb,mb_u=sb+Cf::MB,omb_u=mb_u+NB*8;float*part=reinterpret_cast<float*>(smem+Cf::PART);float*pml=reinterpret_cast<float*>(smem+Cf::PML);uint8_t*q8=smem+Cf::Q8;float*obuf=reinterpret_cast<float*>(smem+Cf::OB);float*oml=reinterpret_cast<float*>(smem+Cf::OM);float*scl_s=reinterpret_cast<float*>(smem+Cf::SCL);const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int g=lane>>2,t=lane&3;const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z/LQ,tq=blockIdx.z-b*LQ;const int trow=b*LQ;const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;const int sh=p.ps_shift,psm=(1<<sh)-1;const int*ptab=p.page_table+(long long)b*p.max_pages;const int Pc=(p.max_pages<<sh)-LQ;if(E==0)ATS_WAIT();asm volatile("griddepcontrol.launch_dependents;");ATS_ST(tid==0,0);int seq;const bool isq=warp<NQW;float4 gsig=make_float4(0.f,0.f,0.f,0.f);if(!isq){const int gw=warp-NQW,gt=tid-32*NQW,d0=(gt&15)*4;constexpr bool G15=LQ==1&&NGW>1;constexpr int NGM=G15?NGW-1:NGW,NBG2=(NB+NGM-1)/NGM;const bool g15=G15&&rank==C-1;seq=ld_i32(p.seq_lens+b);const int ns=min(Pc+tq+1,p.window),sts=Pc+tq+1-ns;const int chs=(((ns+C-1)/C)+15)&~15;const int c0s=min(ns,rank*chs);int spos[NBG2][Cf::GI],pv[NBG2][Cf::GI];
#pragma unroll
for(int bi=0;bi<NBG2;bi++){const int blk=g15?(gw==0?NB:(gw-1)+bi*NGM):gw+bi*NGW;
#pragma unroll
for(int i=0;i<Cf::GI;i++){const int j=blk*16+i*Cf::KPI+lane/Cf::LPR;spos[bi][i]=min(max(sts+c0s+j,0),max(Pc-1,0));pv[bi][i]=0;if(blk<NB)pv[bi][i]=ld_i32(ptab+(spos[bi][i]>>sh));}}uint2 kraw[Cf::NPK];long long crow=0;float ksc=1.f,vsc=1.f,if1=0.f,if2=0.f;auto load_kv=[&](){
#pragma unroll
for(int i=0;i<Cf::NPK;i++){const int u=i*(32*NGW/16)+(gt>>4),r=u%(2*HS),tok=u/(2*HS);kraw[i]=make_uint2(0,0);if(u<Cf::NVK&&tok<=tq){const int col=r<HS?p.Hq+hg*HS+r:p.Hq+p.Hkv+hg*HS+(r-HS);kraw[i]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+d0);}}crow=ld_i64(p.cache_loc+trow+tq);ksc=ld_f32(p.k_scale);vsc=ld_f32(p.v_scale);if(p.rope){if1=ld_f32(p.inv_freq+(d0>>1));if2=ld_f32(p.inv_freq+(d0>>1)+1);}};if(E==0)load_kv();if(tid==32*NQW){for(int i=0;i<NB;i++)mbar_init(mb_u+8*i,32);mbar_init(omb_u,1);if(nr>0)mbar_arrive_tx(omb_u,nr*C*(64*4+8));
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
named_bar(1,32*NGW);const int tot=seq+tq+1;const int n=min(tot,p.window),st=tot-n;int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;const int piece=lane%Cf::LPR;const long long Hkv64=(long long)p.Hkv*64;const uint8_t*kgb=p.kc+hg*RB+piece*16;const uint8_t*vgb=p.vc+hg*RB+piece*16;ATS_ST(tid==32*NQW,1);
#pragma unroll
for(int bi=0;bi<NBG2;bi++){const int blk=g15?(gw==0?NB:(gw-1)+bi*NGM):gw+bi*NGW;if(blk<NB){int row[Cf::GI];
#pragma unroll
for(int i=0;i<Cf::GI;i++){const int j=blk*16+i*Cf::KPI+lane/Cf::LPR,pos=st+c0+j;row[i]=pv[bi][i];if(j<cnt&&pos<seq&&(ATS_NOSPEC||(pos>>sh)!=(spos[bi][i]>>sh)))row[i]=ld_i32(ptab+(pos>>sh));}if(bi==0)ATS_STD(tid==32*NQW,10,row[0]);
#pragma unroll
for(int i=0;i<Cf::GI;i++){const int j=blk*16+i*Cf::KPI+lane/Cf::LPR,pos=st+c0+j;const uint32_t dk=kv_u+koff<HS>(j,piece),dv=kv_u+KVO+voff<HS>(j,piece);if(j<cnt&&pos<seq){const long long off=(long long)((row[i]<<sh)|(pos&psm))*Hkv64;cp_async16(dk,kgb+off);cp_async16(dv,vgb+off);}else if(j>=cnt){cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);}}cp_mbar_arrive(mb_u+8*blk);}}ATS_ST(tid==32*NQW,2);if(E==1){ATS_WAIT();const int nkv=n-1-c0;if(nkv>=0&&nkv-tq<cnt&&gw*2<Cf::NVK)load_kv();}const float ksc_inv=rul_rcp(ksc),vsc_inv=rul_rcp(vsc);
#pragma unroll
for(int i=0;i<Cf::NPK;i++){const int u=i*(32*NGW/16)+(gt>>4),r=u%(2*HS),tok=u/(2*HS);const int j=seq+tok-st-c0;if(u<Cf::NVK&&tok<=tq&&j>=0&&j<cnt){const bool isk=r<HS;const int hl=isk?r:r-HS;bf162 x01=*reinterpret_cast<bf162*>(&kraw[i].x),x23=*reinterpret_cast<bf162*>(&kraw[i].y);float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);float ss=x0*x0+x1*x1+x2*x2+x3*x3;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float scv=isk?rsqrtf(ss*(1.f/64.f)+ATS_EPS):vsc_inv;x0*=scv;x1*=scv;x2*=scv;x3*=scv;if(isk&&p.rope){const float pos=(float)(seq+tok);float s0,c0_,s1,c1_;sincosf(__fmul_rn(pos,if1),&s0,&c0_);sincosf(__fmul_rn(pos,if2),&s1,&c1_);const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;x0=y0;x1=y1;x2=y2;x3=y3;}if(isk){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);if(tok==tq)*reinterpret_cast<uint32_t*>((isk?p.kc:p.vc)+crow*(p.Hkv*64)+(hg*HS+hl)*64+d0)=packed;const int c=hl*4+(d0>>4);const uint32_t a=isk?koff<HS>(j,c):KVO+voff<HS>(j,c);*reinterpret_cast<uint32_t*>(smem+a+(d0&15))=packed;}}}if(isq){if(E==1)ATS_WAIT();const int d0=(tid&15)*4;seq=ld_i32(p.seq_lens+b);uint2 raw[Cf::NPQ];
#pragma unroll
for(int i=0;i<Cf::NPQ;i++){const int v=i*(32*NQW/16)+(tid>>4);raw[i]=make_uint2(0,0);if(v<Cf::NVQ)raw[i]=ld_coh_u2(p.qkv+(long long)(trow+tq)*p.rs+(hg*HS*8+v)*64+d0);}uint2 graw=make_uint2(0,0);if(warp<nr){const int r=warp*C+rank;graw=ld_coh_u2(p.qkv+(long long)(trow+tq)*p.rs+(p.Hq+2*p.Hkv)*64+(hg*HS*8+r)*64+d0);}const float ksc=ld_f32(p.k_scale),vsc=ld_f32(p.v_scale);float if1=0.f,if2=0.f;if(p.rope){if1=ld_f32(p.inv_freq+(d0>>1));if2=ld_f32(p.inv_freq+(d0>>1)+1);}ATS_ST(tid==0,3);if(tid==0){scl_s[0]=ksc;scl_s[1]=vsc;}
#pragma unroll
for(int i=0;i<Cf::NPQ;i++){const int v=i*(32*NQW/16)+(tid>>4);if(v<Cf::NVQ){bf162 x01=*reinterpret_cast<bf162*>(&raw[i].x),x23=*reinterpret_cast<bf162*>(&raw[i].y);float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);float ss=x0*x0+x1*x1+x2*x2+x3*x3;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float scv=rsqrtf(ss*(1.f/64.f)+ATS_EPS);x0*=scv;x1*=scv;x2*=scv;x3*=scv;if(p.rope){const float pos=(float)(seq+tq);float s0,c0_,s1,c1_;sincosf(__fmul_rn(pos,if1),&s0,&c0_);sincosf(__fmul_rn(pos,if2),&s1,&c1_);const float y0=x0*c0_-x1*s0,y1=x0*s0+x1*c0_;const float y2=x2*c1_-x3*s1,y3=x2*s1+x3*c1_;x0=y0;x1=y1;x2=y2;x3=y3;}
#if ATS_QS
*reinterpret_cast<uint2*>(q8+v*128+2*d0)=make_uint2(pack_h2(x0,x1),pack_h2(x2,x3));
#else
*reinterpret_cast<uint32_t*>(q8+v*64+d0)=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);
#endif
}}if(warp<nr&&lane<16){const bf162 g01=*reinterpret_cast<bf162*>(&graw.x),g23=*reinterpret_cast<bf162*>(&graw.y);gsig.x=rul_rcp(1.f+__expf(-__low2float(g01)));gsig.y=rul_rcp(1.f+__expf(-__high2float(g01)));gsig.z=rul_rcp(1.f+__expf(-__low2float(g23)));gsig.w=rul_rcp(1.f+__expf(-__high2float(g23)));}}__syncthreads();cl_arrive_relaxed();ATS_ST(tid==0,4);const int tot=seq+tq+1;const int n=min(tot,p.window);int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;const float ksc=scl_s[0],vsc=scl_s[1];const float sc=p.scale2*ksc;const int h=warp%HS;{uint32_t qf[8];{
#if ATS_QS
const uint4 r=lds128(smem_u32(q8)+(h*8+g)*128+32*t),r2=lds128(smem_u32(q8)+(h*8+g)*128+32*t+16);qf[0]=r.x;qf[1]=r.y;qf[2]=r.z;qf[3]=r.w;qf[4]=r2.x;qf[5]=r2.y;qf[6]=r2.z;qf[7]=r2.w;
#else
const uint4 r=lds128(smem_u32(q8)+(h*8+g)*64+16*t);cvt2(r.x,qf[0],qf[1]);cvt2(r.y,qf[2],qf[3]);cvt2(r.z,qf[4],qf[5]);cvt2(r.w,qf[6],qf[7]);
#endif
}float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;float lc[4]={0.f,0.f,0.f,0.f};const uint32_t ones[4]={0x3C003C00u,0x3C003C00u,0x3C003C00u,0x3C003C00u};float nm0=1e30f*sc,nm1=1e30f*sc;const float thr_add=ATS_TAU*rul_rcp(sc);const int vcp=h*4+(g>>1),vh=(g&1)<<3;
#pragma unroll
for(int bi=0;bi<(NB*HS+NW-1)/NW;bi++){const int blk=warp/HS+bi*(NW/HS);const int k0=blk*16;if(blk>=NB||k0>=cnt)break;mbar_wait0(mb_u+8*blk);if(bi==0)ATS_ST(tid==0,5);if(bi==0)ATS_ST(tid==NT-32,11);float s[4]={0.f,0.f,0.f,0.f};{const uint4 ka=lds128(kv_u+koff<HS>(k0+g,h*4+t)),kb=lds128(kv_u+koff<HS>(k0+8+g,h*4+t));uint32_t a[4],a2[4];float s2[4]={0.f,0.f,0.f,0.f};cvt2(ka.x,a[0],a[2]);cvt2(kb.x,a[1],a[3]);mma_f16(s,a,qf[0],qf[1]);cvt2(ka.y,a2[0],a2[2]);cvt2(kb.y,a2[1],a2[3]);mma_f16(s2,a2,qf[2],qf[3]);cvt2(ka.z,a[0],a[2]);cvt2(kb.z,a[1],a[3]);mma_f16(s,a,qf[4],qf[5]);cvt2(ka.w,a2[0],a2[2]);cvt2(kb.w,a2[1],a2[3]);mma_f16(s2,a2,qf[6],qf[7]);s[0]+=s2[0];s[1]+=s2[1];s[2]+=s2[2];s[3]+=s2[3];}if(k0+16>cnt){if(k0+g>=cnt){s[0]=-INFINITY;s[1]=-INFINITY;}if(k0+8+g>=cnt){s[2]=-INFINITY;s[3]=-INFINITY;}}if(bi==0||__any_sync(~0u,fmaxf(s[0],s[2])>m0+thr_add||fmaxf(s[1],s[3])>m1+thr_add)){float x0=fmaxf(s[0],s[2]),x1=fmaxf(s[1],s[3]);
#pragma unroll
for(int k=4;k<32;k<<=1){x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,k));x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,k));}const float n0=fmaxf(m0,x0),n1=fmaxf(m1,x1);const float f0=ex2((m0-n0)*sc),f1=ex2((m1-n1)*sc);m0=n0;m1=n1;nm0=-n0*sc;nm1=-n1*sc;if(bi>0){lc[0]*=f0;lc[1]*=f1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=f0;o[i][2]*=f0;o[i][1]*=f1;o[i][3]*=f1;}}}const float p0=ex2(fmaf(s[0],sc,nm0)),p1=ex2(fmaf(s[1],sc,nm1));const float p2=ex2(fmaf(s[2],sc,nm0)),p3=ex2(fmaf(s[3],sc,nm1));const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));mma_f16(lc,ones,pb0,pb1);{const int tA=k0+2*t;const uint32_t V=kv_u+KVO;const uint2 vA=lds64(V+voff<HS>(tA,vcp)+vh),vB=lds64(V+voff<HS>(tA+1,vcp)+vh);const uint2 vC=lds64(V+voff<HS>(tA+8,vcp)+vh),vD=lds64(V+voff<HS>(tA+9,vcp)+vh);uint32_t a[4][4];cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);}}l0=lc[0];l1=lc[1];ATS_STD(tid==0,12,__float_as_int(o[3][3]));ATS_STD(tid==NT-32,13,__float_as_int(o[3][3]));
#pragma unroll
for(int e=0;e<2;e++){const int row=2*t+e;float4*rp=reinterpret_cast<float4*>(part+(warp*8+row)*64+8*g);rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);if(g==0)*reinterpret_cast<float2*>(pml+(warp*8+row)*2)=make_float2((e?m1:m0)*sc,e?l1:l0);}}__syncthreads();ATS_ST(tid==0,6);cl_wait();ATS_ST(tid==0,14);{constexpr int NWH=NW/HS;const uint32_t ob_u=smem_u32(obuf),om_u=smem_u32(oml);for(int it=tid;it<ROWS*16;it+=NT){const int row=it>>4,dg=it&15;const int hh=row>>3,qh=row&7;float ms[NWH],ls[NWH],M=-1e30f;
#pragma unroll
for(int k=0;k<NWH;k++){const float2 v=*reinterpret_cast<const float2*>(pml+((k*HS+hh)*8+qh)*2);ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);}float lt=0.f;float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<NWH;k++){const float w=ex2(ms[k]-M);lt+=ls[k]*w;const float4 v=*reinterpret_cast<const float4*>(part+((k*HS+hh)*8+qh)*64+dg*4);acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;}const int own=row%C,ro=row/C;const uint32_t rmb=mapa(omb_u,own);st_async_v4(mapa(ob_u+((ro*C+rank)*64+dg*4)*4,own),acc,rmb);if(dg==0)st_async_v2(mapa(om_u+(ro*C+rank)*8,own),M,lt,rmb);}}ATS_ST(tid==0,7);if(nr==0||warp>=nr)return;mbar_wait0(omb_u);ATS_ST(lane==0&&warp==0,8);{const int ro=warp,half=lane>>4,dg=lane&15;float M=-1e30f;float lt=0.f;float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=half;s<C;s+=2)M=fmaxf(M,oml[(ro*C+s)*2]);M=fmaxf(M,__shfl_xor_sync(~0u,M,16));
#pragma unroll
for(int s=half;s<C;s+=2){const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);const float w=ex2(ml.x-M);lt+=ml.y*w;const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;}acc.x+=__shfl_xor_sync(~0u,acc.x,16);acc.y+=__shfl_xor_sync(~0u,acc.y,16);acc.z+=__shfl_xor_sync(~0u,acc.z,16);acc.w+=__shfl_xor_sync(~0u,acc.w,16);lt+=__shfl_xor_sync(~0u,lt,16);const float scl=vsc*rul_rcp(lt);acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float rr=rsqrtf(ss*(1.f/64.f)+ATS_EPS);if(half==0){const int r=ro*C+rank;const bf162 o01=__floats2bfloat162_rn(acc.x*rr*gsig.x,acc.y*rr*gsig.y);const bf162 o23=__floats2bfloat162_rn(acc.z*rr*gsig.z,acc.w*rr*gsig.w);uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(long long)(trow+tq)*p.Hq*64+(hg*HS*8+r)*64+dg*4)=ov;}}ATS_ST(lane==0&&warp==0,9);}
template<int HS,int C,int E,int NQW,int NGW,int LQ>
static void ats_launch(const AtsP&p,int B,cudaStream_t stream){
using Cf=AtsCfg<HS,C,NQW,NGW,LQ>;
auto kern=ats_kernel<HS,C,E,NQW,NGW,LQ>;
static bool init=false;if(!init){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(C,p.Hkv/HS,B*LQ);cfg.blockDim=dim3(Cf::NT);cfg.dynamicSmemBytes=Cf::SMEM;cfg.stream=stream;cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=2;cudaLaunchKernelEx(&cfg,kern,p);}

#define ATS_CFGS(X) X(71, 1, 16, 4, 4, 1) X(72, 1, 16, 2, 6, 1) X(76, 1, 16, 4, 4, 8) X(77, 1, 8, 4, 4, 8) X(78, 1, 16, 2, 6, 8)
void ats_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor inv_freq,torch::Tensor out,torch::Tensor dbg,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t cid,int64_t early){TORCH_CHECK(L==1||L==8,"ats: q_len 1 or 8");AtsP p;p.qkv=reinterpret_cast<const bf16*>(qkv.data_ptr());p.cache_loc=cache_loc.data_ptr<int64_t>();p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();p.page_table=page_table.data_ptr<int>();p.seq_lens=seq_lens.data_ptr<int>();p.inv_freq=inv_freq.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.dbg=reinterpret_cast<long long*>(dbg.data_ptr());p.Hq=(int)Hq;p.Hkv=(int)Hkv;p.window=(int)window;p.max_pages=(int)page_table.size(1);p.rs=(int)qkv.size(-1);p.rope=(int)rope;int sh=0;while((1<<sh)<page_size)sh++;TORCH_CHECK((1<<sh)==page_size,"ats: page size must be a power of 2");p.ps_shift=sh;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
auto stream=at::cuda::getCurrentCUDAStream();
#define ATS_CASE(id, HS, C, NQW, NGW, LQ) \
if(cid==id){TORCH_CHECK(Hkv%HS==0&&L==LQ, "ats: config / shape");\
if (early) ats_launch<HS, C, 1, NQW, NGW, LQ>(p, (int)B, stream); \
else ats_launch<HS,C,0,NQW,NGW,LQ>(p,(int)B,stream);return;}
ATS_CFGS(ATS_CASE)TORCH_CHECK(false,"ats: unknown config");}
""";ad_ATS_CFGS={71:(1,16,1),72:(1,16,1),76:(1,16,8),77:(1,8,8),78:(1,16,8)};ad_ATS_CFG=71;ad_ATS_CFG8=76;ad__ATS_EXT=None;ad__ATS_LOCK=threading.Lock();ad__ATS_EXTS={}
def ad__ats_ext(L=1):
 global ad__ATS_EXT;qs=bool(ad_AD_QSPLIT and(ad_AD_QS_ATS_L1 if L==1 else ad_AD_QS_ATS_L8))
 with ad__ATS_LOCK:
  ext=ad__ATS_EXTS.get(qs)
  if ext is None:
   major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch
   try:
    flags=["-O3","-lineinfo"]+os.environ.get("ATS_FLAGS","").split()+(["-DATS_QS=1"]if qs else[]);tag=hashlib.sha1((ad_ATS_CPP+ad_ATS_CUDA+" ".join(flags)).encode()).hexdigest()[:10]
    if os.environ.get("ATS_PTXAS_V"):flags.append("-Xptxas=-v")
    ext=ad__ATS_EXT=load_inline(name=f"ats1_{major}{minor}_{tag}",cpp_sources=ad_ATS_CPP,cuda_sources=ad_ATS_CUDA,functions=["ats_forward"],extra_cuda_cflags=flags,verbose=bool(os.environ.get("ATS_VERBOSE")));ad__ATS_EXTS[qs]=ext
   finally:
    if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
    else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return ext
def ad__ats8_ext():return ad__ats_ext(8)
ad__ATS_INV={};ad__ATS_DBG={};ad_ATS_DBG=ad__ATS_DBG
def ad__ats_inv_freq(theta,dev):
 key=(float(theta),str(dev))
 if key not in ad__ATS_INV:
  if theta:ad__ATS_INV[key]=(1.0/(theta**(torch.arange(0,64,2,device=dev).float()/64))).contiguous()
  else:ad__ATS_INV[key]=torch.zeros(32,device=dev)
 return ad__ATS_INV[key]
def ad__ats_cid(L=1):return ad_ATS_CFG if L==1 else ad_ATS_CFG8
if os.environ.get("ATS_CFG"):ad_ATS_CFG=int(os.environ["ATS_CFG"])
if os.environ.get("ATS_CFG8"):ad_ATS_CFG8=int(os.environ["ATS_CFG8"])
def ad__ats_early():e=ad_ADSW_EARLY;return int(70 in e)if isinstance(e,(set,frozenset,list,tuple,dict))else int(bool(e))
def ad_ats_supported(cfg):ps=cfg["page_size"];L=cfg["q_len"];return bool(cfg["window"]and 0<cfg["window"]<=2048 and L in(1,8)and cfg["batch"]<=2 and cfg["head_dim"]==64 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and cfg["num_kv_heads"]%ad_ATS_CFGS[ad__ats_cid(L)][0]==0 and ps>0 and(ps&(ps-1))==0)
def ad_ats_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out=None):
 B,L=cfg["batch"],cfg["q_len"];hq,hkv=cfg["num_q_heads"],cfg["num_kv_heads"];dev=qkv.device
 if out is None:out=torch.empty((B*L,hq*64),dtype=torch.bfloat16,device=dev)
 dbg=ad__ATS_DBG.get(str(dev))
 if dbg is None:dbg=ad__ATS_DBG[str(dev)]=torch.zeros(2*65536,dtype=torch.int64,device=dev)
 theta=cfg["rope_theta"];ad__ats_ext(L).ats_forward(qkv.reshape(B*L,-1),cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,ad__ats_inv_freq(theta,dev),out,dbg,B,L,hq,hkv,cfg["page_size"],cfg["window"],1 if theta else 0,float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),ad__ats_cid(L),ad__ats_early());return out
ad_ADSW_CPP=r"""
#include <torch/extension.h>
void adsw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor inv_freq,torch::Tensor out,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t cid,int64_t early,torch::Tensor ws,torch::Tensor wcnt,int64_t nogate);int64_t adsw_max_clusters(int64_t Hkv,int64_t B,int64_t cid);torch::Tensor adsw_trace();
""";ad_ADSW_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda_fp8.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
#define SW_NT 256
#define SW_NPW 2
#define SW_NCW 3
#define SW_NCV 2
#define SW_NVB 2
#define SW_WTHREADS (128*SW_NCW+32*SW_NPW+32*SW_NCV)
#define SW_EPS 1e-5f
#define SW_T2(k)do{}while(0)
#define SW_STAMP(k,dep)do{}while(0)
#define SWD_ST(who,k,dep)do{}while(0)
#define SWD_GT(k)do{}while(0)
#define SWD_SM()do{}while(0)
struct SwP{const bf16*qkv;const int64_t*cache_loc;uint8_t*kc;uint8_t*vc;const float*k_scale;const float*v_scale;const int*page_table;const int*seq_lens;const float*inv_freq;float*ws;unsigned int*wcnt;bf16*out;int Hq,Hkv,ps_shift,window,max_pages,rs,rope;int early;float scale2;};__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}__device__ __forceinline__ void cp_async16(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src):"memory");}__device__ __forceinline__ uint4 lds128(const void*p){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(smem_u32(p)));return v;}__device__ __forceinline__ uint2 lds64(const void*p){uint2 v;asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n":"=r"(v.x),"=r"(v.y):"r"(smem_u32(p)));return v;}__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo,float hi){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return(uint32_t)r;}__device__ __forceinline__ void cvt2(uint32_t v,uint32_t&lo,uint32_t&hi){asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n":"=r"(lo),"=r"(hi):"r"(v));}__device__ __forceinline__ void mma_f16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}__device__ __forceinline__ uint32_t pack_h2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}__device__ __forceinline__ uint32_t movm_t(uint32_t x){uint32_t y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n":"=r"(y):"r"(x));return y;}__device__ __forceinline__ void mbar_init(uint32_t a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(a),"r"(n):"memory");}__device__ __forceinline__ void cp_mbar_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(a):"memory");}__device__ __forceinline__ void mbar_wait0(uint32_t a){uint32_t ok;do{asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\n selp.u32 %0, 1, 0, P1;\n}\n":"=r"(ok):"r"(a):"memory");}while(!ok);}__device__ __forceinline__ void mbar_wait_par(uint32_t a,uint32_t par){uint32_t ok;do{asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n selp.u32 %0, 1, 0, P1;\n}\n":"=r"(ok):"r"(a),"r"(par):"memory");}while(!ok);}__device__ __forceinline__ void mbar_arrive(uint32_t a){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(a):"memory");}__device__ __forceinline__ void cp_async16z(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"::"r"(dst),"l"(src):"memory");}__device__ __forceinline__ void mbar_arrive_tx(uint32_t a,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(a),"r"(bytes):"memory");}__device__ __forceinline__ void mbar_wait0_cl(uint32_t a){asm volatile("{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n @!P1 bra LAB_WAIT;\n}\n"::"r"(a):"memory");}__device__ __forceinline__ void st_async_v4(uint32_t a,float4 v,uint32_t mb){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"::"r"(a),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(mb):"memory");}__device__ __forceinline__ void st_async_v2(uint32_t a,float x,float y,uint32_t mb){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n"::"r"(a),"f"(x),"f"(y),"r"(mb):"memory");}__device__ __forceinline__ uint2 ld_coh_u2(const void*ptr){
uint2 v;asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n":"=r"(v.x),"=r"(v.y):"l"(ptr):"memory");return v;}__device__ __forceinline__ void cl_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");}__device__ __forceinline__ void cl_arrive(){asm volatile("barrier.cluster.arrive.release.aligned;\n":::"memory");}__device__ __forceinline__ void cl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n":::"memory");}__device__ __forceinline__ uint32_t mapa(uint32_t a,int rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n":"=r"(r):"r"(a),"r"(rank));return r;}__device__ __forceinline__ void fence_async(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}__device__ __forceinline__ void named_bar(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}__device__ __forceinline__ void sts128(uint32_t a,uint4 v){asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"::"r"(a),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}__device__ __forceinline__ uint32_t lds32(uint32_t a){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];\n":"=r"(v):"r"(a));return v;}__device__ __forceinline__ void wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}__device__ __forceinline__ void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>__device__ __forceinline__ void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}template<int N>__device__ __forceinline__ void wg_pin(float(&x)[N]){
#pragma unroll
for(int i=0;i<N;i++)asm volatile("":"+f"(x[i])::"memory");}__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr,uint32_t lbo16,uint32_t sbo16,uint32_t swz){return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)lbo16<<16)|((uint64_t)sbo16<<32)|((uint64_t)swz<<62);}@@WGMMA@@ template<int HS,int W=0>__device__ __forceinline__ uint32_t koff(int key,int c){if(W)return key*64+((c^((key>>1)&3))<<4);if(HS==2)return key*128+((c^((key&1)<<2))<<4);return key*64+(c<<4);}template<int HS,int W=0>__device__ __forceinline__ uint32_t voff(int key,int c){if(W)return key*64+((c^((key>>1)&3))<<4);if(HS==2)return key*128+((c^(((key>>1)&3)<<1))<<4);return(key>>1)*128+(((((key&1)<<2)|c)^(((key>>1)&1)<<2))<<4);}template<int L,int HS>__device__ __forceinline__ void vec_of(int v,int tq,int Hq,int Hkv,int hg,int&tok,int&col){if(v<L*HS*8){tok=(L==1)?tq:v/(HS*8);col=hg*HS*8+v%(HS*8);}else{const int u=v-L*HS*8,ti=u/(2*HS),r=u%(2*HS);tok=(L==1&&ti>tq)?-1:ti;col=r<HS?Hq+hg*HS+r:Hq+Hkv+hg*HS+(r-HS);}}__device__ __forceinline__ void mma_e4m3(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}__device__ __forceinline__ void ldsm_x4(uint32_t*r,uint32_t a){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a):"memory");}
#ifndef ADSD_QSPLIT
#if defined(ATS_QSPLIT)&&ATS_QSPLIT
#define ADSD_QSPLIT 1
#else
#define ADSD_QSPLIT 0
#endif
#endif
static __device__ __forceinline__ float a8_ldf(const float*p){float v;asm volatile("ld.global.nc.f32 %0, [%1];":"=f"(v):"l"(p));return v;}static __device__ __forceinline__ int a8_ldi(const int*p){int v;asm volatile("ld.global.nc.b32 %0, [%1];":"=r"(v):"l"(p));return v;}static __device__ __forceinline__ long long a8_ldl(const int64_t*p){long long v;asm volatile("ld.global.nc.b64 %0, [%1];":"=l"(v):"l"(p));return v;}template<int C>struct SdCfg{static constexpr int CHUNK=((2048+C-1)/C+15)/16*16;static constexpr int NTM=(CHUNK+63)/64;static_assert(NTM==4,"adsd: 4 tiles of 64 keys per CTA");static constexpr int TB=64*256;static constexpr int ROWS=16,NRO=(ROWS+C-1)/C;static constexpr int KVB=NTM*TB;
#if ADSD_QSPLIT
static constexpr int Q8B=ROWS*64*2;
#else
static constexpr int Q8B=ROWS*64;
#endif
static constexpr int OBB=NRO*C*64*4,OMB=NRO*C*8;static constexpr int SMEM=KVB+Q8B+OBB+OMB+NTM*8+8;static_assert(NRO*16<=32,"adsd: owner rows on warp 0");};
template<int C,int E,int GW,int NG>
__global__ void __launch_bounds__(SW_NT,3)adsd_kernel(SwP p){using Cf=SdCfg<C>;constexpr int ROWS=Cf::ROWS,NRO=Cf::NRO,TB=Cf::TB;extern __shared__ __align__(128)uint8_t smem[];uint8_t*kv=smem;uint8_t*q8=smem+Cf::KVB;float*obuf=reinterpret_cast<float*>(q8+Cf::Q8B);float*oml=obuf+Cf::OBB/4;const uint32_t mbar_u=smem_u32(oml+Cf::OMB/4),ombar_u=mbar_u+Cf::NTM*8;const uint32_t kv_u=smem_u32(kv);const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z;const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;constexpr bool QALL=GW==8;constexpr int NQT=QALL?SW_NT:SW_NT/2;constexpr int NQP=(20*16+NQT-1)/NQT;const bool gthr=GW==8||warp>=4;const bool qthr=QALL||!gthr;const int gw=GW==8?warp:warp-4;constexpr int KPW=64/GW,IT=KPW/4;constexpr int NR=4*KPW/32;const int d0=(tid&15)*4;SWD_GT(14);SWD_ST(0,0,0);SWD_ST(128,0,0);SWD_SM();int seq=0;float if1=0.f,if2=0.f;auto load_meta=[&](){seq=__ldg(p.seq_lens+b);if(p.rope&&qthr){if1=__ldg(p.inv_freq+(d0>>1));if2=__ldg(p.inv_freq+(d0>>1)+1);}};if(E)load_meta();if(tid==0){for(int i=0;i<Cf::NTM;i++)mbar_init(mbar_u+i*8,GW*32);mbar_init(ombar_u,1);if(nr>0)mbar_arrive_tx(ombar_u,nr*C*(64*4+8));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
uint2 raw[NQP],graw=make_uint2(0,0);long long crow=0;auto load_qkv=[&](){
#pragma unroll
for(int i=0;i<NQP;i++){const int v=i*(NQT/16)+(tid>>4);raw[i]=make_uint2(0,0);if(v<20&&qthr){
const int col=v<16?hg*16+v:(v<18?p.Hq+hg*2+(v-16):p.Hq+p.Hkv+hg*2+(v-18));
raw[i]=ld_coh_u2(p.qkv+(long long)b*p.rs+col*64+d0);if(v>=16)crow=__ldg(p.cache_loc+b);}}if(!NG&&tid<NRO*16){const int r=(tid>>4)*C+rank;if(r<ROWS)graw=ld_coh_u2(p.qkv+(long long)b*p.rs+(p.Hq+2*p.Hkv)*64+(hg*16+r)*64+d0);}};if(!E){asm volatile("griddepcontrol.wait;":::"memory");asm volatile("griddepcontrol.launch_dependents;");load_meta();load_qkv();}SWD_ST(0,1,seq);SWD_ST(128,1,seq);const float ksc=__ldg(p.k_scale),vsc=__ldg(p.v_scale);const int n=min(seq+1,p.window),st=seq+1-n;int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;const int sg0=st+c0;int rr[NR];if(gthr){const int*ptab=p.page_table+(long long)b*p.max_pages;const int psm=(1<<p.ps_shift)-1;
#pragma unroll
for(int k=0;k<NR;k++){const int e=lane+32*k,j=(e/KPW)*64+gw*KPW+(e%KPW),pos=sg0+j;rr[k]=(j<cnt&&pos<seq)?((__ldg(ptab+(pos>>p.ps_shift))<<p.ps_shift)|(pos&psm)):-1;}SWD_ST(128,2,rr[NR-1]);}__syncthreads();auto gather=[&](){if(!gthr)return;const int c=lane&7;const long long Hkv64=p.Hkv*64;
#pragma unroll
for(int ti=0;ti<Cf::NTM;ti++){if(ti*64<cnt){const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int it=0;it<IT;it++){const int kk=it*4+(lane>>3),e=ti*KPW+kk;const int row=__shfl_sync(~0u,rr[e>>5],e&31);const int jj=gw*KPW+kk,j=ti*64+jj;const uint32_t dk=tb+jj*128+((c^(jj&7))<<4);if(row>=0){const long long off=(long long)row*Hkv64+hg*128+c*16;cp_async16(dk,p.kc+off);cp_async16(dk+8192,p.vc+off);}else if(j>=cnt){cp_async16z(dk,p.kc);cp_async16z(dk+8192,p.vc);}}cp_mbar_arrive(mbar_u+ti*8);}}SWD_ST(128,4,0);};auto qwork=[&](){if(!qthr)return;SWD_ST(0,2,raw[0].x);float sn0=0.f,cs0=1.f,sn1=0.f,cs1=1.f;if(p.rope){const float pos=(float)seq;sincosf(__fmul_rn(pos,if1),&sn0,&cs0);sincosf(__fmul_rn(pos,if2),&sn1,&cs1);}const float ksc_inv=rul_rcp(ksc),vsc_inv=rul_rcp(vsc);SWD_ST(0,5,__float_as_int(cs1));
#pragma unroll
for(int i=0;i<NQP;i++){if(i==1)SWD_ST(0,7,0);const int v=i*(NQT/16)+(tid>>4);if(v<20){const bool isq=v<16,isv=v>=18;bf162 x01=*reinterpret_cast<bf162*>(&raw[i].x),x23=*reinterpret_cast<bf162*>(&raw[i].y);float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);float ss=x0*x0+x1*x1+x2*x2+x3*x3;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float scl=isv?vsc_inv:rsqrtf(ss*(1.f/64.f)+SW_EPS);x0*=scl;x1*=scl;x2*=scl;x3*=scl;if(!isv&&p.rope){const float y0=x0*cs0-x1*sn0,y1=x0*sn0+x1*cs0;const float y2=x2*cs1-x3*sn1,y3=x2*sn1+x3*cs1;x0=y0;x1=y1;x2=y2;x3=y3;}if(!isq&&!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);if(isq){*reinterpret_cast<uint32_t*>(q8+v*64+d0)=packed;
#if ADSD_QSPLIT
{uint32_t h01,h23;cvt2(packed,h01,h23);const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));const uint32_t lop=f2_to_e4m3x2(x0-f01.x,x1-f01.y)|(f2_to_e4m3x2(x2-f23.x,x3-f23.y)<<16);*reinterpret_cast<uint32_t*>(q8+ROWS*64+v*64+d0)=lop;}
#endif
}else{const int hl=isv?v-18:v-16,j=seq-sg0;if(j>=0&&j<cnt){*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow*(p.Hkv*64)+(hg*2+hl)*64+d0)=packed;const int ti=j>>6,jj=j&63,c=hl*4+(d0>>4);*reinterpret_cast<uint32_t*>(kv+ti*TB+(isv?8192:0)+jj*128+((c^(jj&7))<<4)+(d0&15))=packed;}}}}SWD_ST(0,3,0);};if(E){gather();if(qthr){asm volatile("griddepcontrol.wait;":::"memory");asm volatile("griddepcontrol.launch_dependents;");}load_qkv();qwork();}else{qwork();gather();}__syncthreads();cl_arrive_relaxed();const int h=warp&1,half=(warp>>1)&1,tset=warp>>2;const float sc=p.scale2*ksc;float o[4][4];
#pragma unroll
for(int i=0;i<4;i++)o[i][0]=o[i][1]=o[i][2]=o[i][3]=0.f;float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;{uint32_t qb[2][2];
#pragma unroll
for(int ks=0;ks<2;ks++){qb[ks][0]=lds32(smem_u32(q8+(h*8+g)*64+32*ks+4*t));qb[ks][1]=lds32(smem_u32(q8+(h*8+g)*64+32*ks+16+4*t));}
#if ADSD_QSPLIT
uint32_t ql[2][2];
#pragma unroll
for(int ks=0;ks<2;ks++){ql[ks][0]=lds32(smem_u32(q8+ROWS*64+(h*8+g)*64+32*ks+4*t));ql[ks][1]=lds32(smem_u32(q8+ROWS*64+(h*8+g)*64+32*ks+16+4*t));}
#endif
const int li=lane>>3,lr=lane&7;const int vcp=h*4+(g>>1),vh=(g&1)<<3;
#pragma unroll
for(int r=0;r<2;r++){const int ti=tset+2*r;if(ti*64>=cnt)break;const uint32_t tb=kv_u+ti*TB;mbar_wait0(mbar_u+ti*8);if(r==0){SWD_ST(0,6,0);SWD_ST(128,6,0);}else{SWD_ST(0,9,0);SWD_ST(128,9,0);}float s[2][4];
#pragma unroll
for(int q=0;q<2;q++){const int kb=2*half+q;s[q][0]=s[q][1]=s[q][2]=s[q][3]=0.f;
#pragma unroll
for(int ks=0;ks<2;ks++){const int key=kb*16+(li&1)*8+lr,c=h*4+2*ks+(li>>1);uint32_t a[4];ldsm_x4(a,tb+key*128+((c^lr)<<4));mma_e4m3(s[q],a,qb[ks][0],qb[ks][1]);
#if ADSD_QSPLIT
mma_e4m3(s[q],a,ql[ks][0],ql[ks][1]);
#endif
}}if(r==0)SWD_ST(0,8,__float_as_int(s[1][3]));if(ti*64+64>cnt){
#pragma unroll
for(int q=0;q<2;q++){const int k0=ti*64+(2*half+q)*16+g;if(k0>=cnt){s[q][0]=-INFINITY;s[q][1]=-INFINITY;}if(k0+8>=cnt){s[q][2]=-INFINITY;s[q][3]=-INFINITY;}}}float x0=fmaxf(fmaxf(s[0][0],s[0][2]),fmaxf(s[1][0],s[1][2]));float x1=fmaxf(fmaxf(s[0][1],s[0][3]),fmaxf(s[1][1],s[1][3]));
#pragma unroll
for(int sh=4;sh<32;sh<<=1){x0=fmaxf(x0,__shfl_xor_sync(~0u,x0,sh));x1=fmaxf(x1,__shfl_xor_sync(~0u,x1,sh));}const float n0=fmaxf(m0,x0*sc),n1=fmaxf(m1,x1*sc);if(r>0){const float f0=ex2(m0-n0),f1=ex2(m1-n1);l0*=f0;l1*=f1;
#pragma unroll
for(int i=0;i<4;i++){o[i][0]*=f0;o[i][2]*=f0;o[i][1]*=f1;o[i][3]*=f1;}}m0=n0;m1=n1;const float nm0=-n0,nm1=-n1;
#pragma unroll
for(int q=0;q<2;q++){const int kb=2*half+q;const float p0=ex2(fmaf(s[q][0],sc,nm0)),p1=ex2(fmaf(s[q][1],sc,nm1));const float p2=ex2(fmaf(s[q][2],sc,nm0)),p3=ex2(fmaf(s[q][3],sc,nm1));l0+=p0+p2;l1+=p1+p3;const uint32_t pb0=movm_t(pack_h2(p0,p1)),pb1=movm_t(pack_h2(p2,p3));const int tA=kb*16+2*t;const uint8_t*V=kv+ti*TB+8192;const uint2 vA=lds64(V+tA*128+((vcp^(tA&7))<<4)+vh);const uint2 vB=lds64(V+(tA+1)*128+((vcp^((tA+1)&7))<<4)+vh);const uint2 vC=lds64(V+(tA+8)*128+((vcp^(tA&7))<<4)+vh);const uint2 vD=lds64(V+(tA+9)*128+((vcp^((tA+1)&7))<<4)+vh);uint32_t a[4][4];cvt2(__byte_perm(vA.x,vB.x,0x5140),a[0][0],a[1][0]);cvt2(__byte_perm(vA.x,vB.x,0x7362),a[2][0],a[3][0]);cvt2(__byte_perm(vA.y,vB.y,0x5140),a[0][1],a[1][1]);cvt2(__byte_perm(vA.y,vB.y,0x7362),a[2][1],a[3][1]);cvt2(__byte_perm(vC.x,vD.x,0x5140),a[0][2],a[1][2]);cvt2(__byte_perm(vC.x,vD.x,0x7362),a[2][2],a[3][2]);cvt2(__byte_perm(vC.y,vD.y,0x5140),a[0][3],a[1][3]);cvt2(__byte_perm(vC.y,vD.y,0x7362),a[2][3],a[3][3]);
#pragma unroll
for(int mt=0;mt<4;mt++)mma_f16(o[mt],a[mt],pb0,pb1);}}
#pragma unroll
for(int sh=4;sh<32;sh<<=1){l0+=__shfl_xor_sync(~0u,l0,sh);l1+=__shfl_xor_sync(~0u,l1,sh);}}SWD_ST(0,10,0);SWD_ST(128,10,0);named_bar(1+tset,128);{uint8_t*pr=kv+(tset+2)*TB;const int slot=h*2+half;
#pragma unroll
for(int e=0;e<2;e++){const int row=2*t+e;float4*rp=reinterpret_cast<float4*>(pr+slot*2048+row*256+32*g);rp[0]=make_float4(o[0][e],o[1][e],o[2][e],o[3][e]);rp[1]=make_float4(o[0][2+e],o[1][2+e],o[2][2+e],o[3][2+e]);if(g==0)*reinterpret_cast<float2*>(pr+8192+slot*64+row*8)=make_float2(e?m1:m0,e?l1:l0);}}__syncthreads();cl_wait();{const uint32_t ob_u=smem_u32(obuf),om_u=smem_u32(oml);const int row=tid>>4,dg=tid&15,hh=row>>3,qh=row&7;float ms[4],ls[4],M=-1e30f;
#pragma unroll
for(int k=0;k<4;k++){const float2 v=*reinterpret_cast<const float2*>(kv+((k>>1)+2)*TB+8192+(hh*2+(k&1))*64+qh*8);ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);}float lt=0.f;float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int k=0;k<4;k++){const float w=ex2(ms[k]-M);lt+=ls[k]*w;const float4 v=*reinterpret_cast<const float4*>(kv+((k>>1)+2)*TB+(hh*2+(k&1))*2048+qh*256+dg*16);acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;}const int own=row%C,ro=row/C;const uint32_t rmb=mapa(ombar_u,own);st_async_v4(mapa(ob_u+((ro*C+rank)*64+dg*4)*4,own),acc,rmb);if(dg==0)st_async_v2(mapa(om_u+(ro*C+rank)*8,own),M,lt,rmb);}SWD_ST(0,11,0);if(tid>=nr*16){SWD_ST(0,13,0);SWD_GT(15);return;}float sg[4]={1.f,1.f,1.f,1.f};if constexpr(!NG){const bf162 g01=*reinterpret_cast<bf162*>(&graw.x),g23=*reinterpret_cast<bf162*>(&graw.y);sg[0]=rul_rcp(1.f+__expf(-__low2float(g01)));sg[1]=rul_rcp(1.f+__expf(-__high2float(g01)));sg[2]=rul_rcp(1.f+__expf(-__low2float(g23)));sg[3]=rul_rcp(1.f+__expf(-__high2float(g23)));}mbar_wait0_cl(ombar_u);SWD_ST(0,12,0);{const int ro=tid>>4,dg=tid&15,r=ro*C+rank;float M=-1e30f;
#pragma unroll
for(int s=0;s<C;s++)M=fmaxf(M,oml[(ro*C+s)*2]);float lt=0.f;float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<C;s++){const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s)*2);const float w=ex2(ml.x-M);lt+=ml.y*w;const float4 v=*reinterpret_cast<const float4*>(obuf+(ro*C+s)*64+dg*4);acc.x+=v.x*w;acc.y+=v.y*w;acc.z+=v.z*w;acc.w+=v.w*w;}const float scl=__fdividef(vsc,lt);acc.x*=scl;acc.y*=scl;acc.z*=scl;acc.w*=scl;float ss=acc.x*acc.x+acc.y*acc.y+acc.z*acc.z+acc.w*acc.w;ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);ss+=__shfl_xor_sync(~0u,ss,8);const float rr2=rsqrtf(ss*(1.f/64.f)+SW_EPS);const bf162 o01=__floats2bfloat162_rn(acc.x*rr2*sg[0],acc.y*rr2*sg[1]);const bf162 o23=__floats2bfloat162_rn(acc.z*rr2*sg[2],acc.w*rr2*sg[3]);uint2 ov;ov.x=*reinterpret_cast<const uint32_t*>(&o01);ov.y=*reinterpret_cast<const uint32_t*>(&o23);*reinterpret_cast<uint2*>(p.out+(long long)b*p.Hq*64+(hg*16+r)*64+dg*4)=ov;}SWD_ST(0,13,0);SWD_GT(15);}
template<int C,int E,int GW,int NG=0>
static int64_t sd_launch(const SwP&p,int B,cudaStream_t stream,bool query){
using Cf=SdCfg<C>;
auto kern=adsd_kernel<C,E,GW,NG>;
static bool init=false;if(!init){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);if(C>8)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(C,p.Hkv/2,B);cfg.blockDim=dim3(SW_NT);cfg.dynamicSmemBytes=Cf::SMEM;cfg.stream=stream;cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=2;if(query){int ncl=-1;cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}return ncl;}cudaLaunchKernelEx(&cfg,kern,p);return 0;}
#include <cuda.h>
__device__ __forceinline__ void wg_pv8(float(&d)[36],const uint32_t(&a)[4],uint64_t db){
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}__device__ __forceinline__ void ldsm_x4_t(uint32_t(&r)[4],uint32_t a){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a):"memory");}__device__ __forceinline__ void stsm_x4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}
#define ATS_MB 8.f
#define ATS_ST(k,cond,dep)do{}while(0)
#define ATS_T2C(ti,k)do{}while(0)
#define ATS_T2L(ti,k)do{}while(0)
#define ATS_TT(k)do{}while(0)
#ifndef ATS_QSPLIT
#define ATS_QSPLIT 0
#endif
template<int C>struct AtsCfg{static constexpr int TK=64,TB=TK*128,KVO=TK*64,ROWS=64,KS=SW_NCW;static constexpr int CHUNK=(((2055+C-1)/C)+15)/16*16;static constexpr int NTM=(CHUNK+TK-1)/TK;static constexpr int KVB=NTM*TB;static constexpr int PSTR=72;static constexpr int PARTB=KS*ROWS*PSTR*2+KS*ROWS*8;static constexpr int R0=(KVB+1023)/1024*1024;static constexpr int VTS=72*64;static constexpr int VBB=SW_NCW*SW_NVB*VTS;static constexpr int Q8B=ROWS*64*(1+ATS_QSPLIT);static constexpr int ROPEB=8*32*8;static constexpr int NRO=(ROWS+C-1)/C;static constexpr int OBB=NRO*C*64*2,OMB=NRO*C*8;static constexpr int GSB=NRO*64*4;static constexpr int RSB=NTM*TK*4;static constexpr int NVM=3*SW_NCW*SW_NVB;static constexpr int SMEM=1024+R0+VBB+Q8B+ROPEB+PARTB+OBB+OMB+GSB+RSB+NTM*8+8+NVM*8;static_assert(SMEM<=227*1024,"smem");static constexpr int NV=64+16,NPASS=NV/16,NTH=SW_WTHREADS;static_assert(NRO*8<=SW_NT,"owner items: one per lead thread");};
template<int C,int E>
__global__ void __launch_bounds__(SW_WTHREADS,1)ats_kernel(SwP p,u64 code,unsigned int code_slice){using Cf=AtsCfg<C>;constexpr int TK=Cf::TK,TB=Cf::TB,ROWS=Cf::ROWS,NRO=Cf::NRO,NTM=Cf::NTM,VTS=Cf::VTS;constexpr int NPASS=Cf::NPASS,NTH=Cf::NTH,KS=Cf::KS,PSTR=Cf::PSTR;extern __shared__ __align__(128)uint8_t smem_raw[];uint8_t*smem=smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u);uint8_t*kv=smem;uint8_t*vbuf=smem+Cf::R0;__half*part=reinterpret_cast<__half*>(smem+Cf::R0+Cf::VBB+Cf::Q8B+Cf::ROPEB);float*pml=reinterpret_cast<float*>(part+KS*ROWS*PSTR);uint8_t*q8=smem+Cf::R0+Cf::VBB;float2*rtab=reinterpret_cast<float2*>(q8+Cf::Q8B);__half*obuf=reinterpret_cast<__half*>(q8+Cf::Q8B+Cf::ROPEB+Cf::PARTB);float*oml=reinterpret_cast<float*>(q8+Cf::Q8B+Cf::ROPEB+Cf::PARTB+Cf::OBB);float*gsm=reinterpret_cast<float*>(oml+Cf::OMB/4);int*rowsm=reinterpret_cast<int*>(gsm+Cf::GSB/4);const uint32_t mbar_u=smem_u32(rowsm+Cf::RSB/4);const uint32_t ombar_u=mbar_u+NTM*8;const uint32_t vfull_u=ombar_u+8,vfree_u=vfull_u+SW_NCW*SW_NVB*8,kfull_u=vfree_u+SW_NCW*SW_NVB*8;const uint32_t kv_u=smem_u32(kv),q8_u=smem_u32(q8);const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int g=lane>>2,t=lane&3;const bool prod=tid>=128*SW_NCW;const bool gath=prod&&tid<128*SW_NCW+32*SW_NPW,conv=prod&&!gath;const bool lead=tid<SW_NT;const int rank=blockIdx.x,hg=blockIdx.y,b=blockIdx.z;const int trow=b*8;const int nr=rank<ROWS?min(NRO,(ROWS-rank+C-1)/C):0;ATS_ST(0,tid==0,0);if(tid==128*SW_NCW&&code!=0ull){const unsigned cta=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(code+(u64)cta*code_slice),"r"(code_slice):"memory");}const int seq=a8_ldi(p.seq_lens+b);constexpr bool early=E!=0;const int d0=(tid&15)*4;float ifq=0.f,ksc=1.f,vsc=1.f;auto load_consts=[&](){if(lead)ifq=a8_ldf(p.inv_freq+(tid&31));ksc=a8_ldf(p.k_scale);vsc=a8_ldf(p.v_scale);};uint2 raw[NPASS];long long crow[NPASS];uint4 graw=make_uint4(0,0,0,0);uint4 graw2=make_uint4(0,0,0,0);const int gi=tid-SW_NT;static_assert(NRO*8<=2*(128*SW_NCW-SW_NT),"gate items: two per worker");auto gok=[&](int it){return tid>=SW_NT&&tid<128*SW_NCW&&it<NRO*8&&(it>>3)*C+rank<ROWS;};auto gptr=[&](int it){const int gr=(it>>3)*C+rank;return p.qkv+(long long)(trow+(gr>>3))*p.rs+(p.Hq+2*p.Hkv)*64+(hg*8+(gr&7))*64+(it&7)*8;};auto load_gate=[&](){if(gok(gi)){asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(graw.x),"=r"(graw.y),"=r"(graw.z),"=r"(graw.w):"l"(gptr(gi)):"memory");}if(gok(gi+128*SW_NCW-SW_NT)){asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(graw2.x),"=r"(graw2.y),"=r"(graw2.z),"=r"(graw2.w):"l"(gptr(gi+128*SW_NCW-SW_NT)):"memory");}};auto load_qkv=[&](){
#pragma unroll
for(int i=0;i<NPASS;i++){const int v=(i<<4)+(tid>>4);raw[i]=make_uint2(0,0);if(lead){int tok,col;vec_of<8,1>(v,0,p.Hq,p.Hkv,hg,tok,col);raw[i]=ld_coh_u2(p.qkv+(long long)(trow+tok)*p.rs+col*64+d0);}}load_gate();};auto load_crow=[&](){
#pragma unroll
for(int i=0;i<NPASS;i++){const int v=(i<<4)+(tid>>4);crow[i]=0;if(lead){int tok,col;vec_of<8,1>(v,0,p.Hq,p.Hkv,hg,tok,col);if(col>=p.Hq)crow[i]=a8_ldl(p.cache_loc+trow+tok);}}};if(!early){asm volatile("griddepcontrol.wait;":::"memory");asm volatile("griddepcontrol.launch_dependents;");load_crow();load_qkv();load_consts();}else if(!gath){load_crow();load_consts();}if(tid==0){for(int i=0;i<NTM;i++)mbar_init(mbar_u+i*8,32);for(int i=0;i<SW_NCW*SW_NVB;i++){mbar_init(vfull_u+i*8,32);mbar_init(vfree_u+i*8,4);mbar_init(kfull_u+i*8,32);}}__syncthreads();if(early&&!gath){
#ifndef ATS_NEG
asm volatile("griddepcontrol.wait;":::"memory");
#endif
load_qkv();}const int tot=seq+8;const int n=min(tot,p.window+7);const int st=tot-n;int chunk=(n+C-1)/C;chunk=(chunk+15)&~15;const int c0=min(n,rank*chunk),cnt=min(n,c0+chunk)-c0;const int sg0=st+c0;const int ntiles=(cnt+TK-1)/TK;ATS_ST(1,tid==0,ntiles);if(p.rope&&lead){float sn,cs;sincosf(__fmul_rn((float)(seq+(tid>>5)),ifq),&sn,&cs);rtab[tid]=make_float2(sn,cs);named_bar(8,SW_NT);}if(lead){const float ksc_inv=rul_rcp(ksc),vsc_inv=rul_rcp(vsc);static_assert(NPASS==5&&SW_NT==256,"qf: 4 q passes + 1 k/v pass");{const int vq=tid>>4;float xq[5][4],sq[5];
#pragma unroll
for(int i=0;i<5;i++){bf162 x01=*reinterpret_cast<bf162*>(&raw[i].x),x23=*reinterpret_cast<bf162*>(&raw[i].y);float x0=__low2float(x01),x1=__high2float(x01),x2=__low2float(x23),x3=__high2float(x23);xq[i][0]=x0;xq[i][1]=x1;xq[i][2]=x2;xq[i][3]=x3;float ss=x0*x0+x1*x1+x2*x2+x3*x3;sq[i]=ss;}
#pragma unroll
for(int i=0;i<5;i++)sq[i]+=__shfl_xor_sync(~0u,sq[i],1);
#pragma unroll
for(int i=0;i<5;i++)sq[i]+=__shfl_xor_sync(~0u,sq[i],2);
#pragma unroll
for(int i=0;i<5;i++)sq[i]+=__shfl_xor_sync(~0u,sq[i],4);
#pragma unroll
for(int i=0;i<5;i++)sq[i]+=__shfl_xor_sync(~0u,sq[i],8);
#pragma unroll
for(int i=0;i<4;i++){const int v=(i<<4)+vq,tok=v>>3,r=v&7;float x0=xq[i][0],x1=xq[i][1],x2=xq[i][2],x3=xq[i][3];float sc=rsqrtf(sq[i]*(1.f/64.f)+SW_EPS);x0*=sc;x1*=sc;x2*=sc;x3*=sc;if(p.rope){const float2 a0=rtab[tok*32+(d0>>1)],a1=rtab[tok*32+(d0>>1)+1];const float y0=x0*a0.y-x1*a0.x,y1=x0*a0.x+x1*a0.y;const float y2=x2*a1.y-x3*a1.x,y3=x2*a1.x+x3*a1.y;x0=y0;x1=y1;x2=y2;x3=y3;}const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);const int m=tok*8+r;*reinterpret_cast<uint32_t*>(q8+m*64+((((d0>>4))^((m>>1)&3))<<4)+(d0&15))=packed;
#if ATS_QSPLIT
{uint32_t h01,h23;cvt2(packed,h01,h23);const float2 f01=__half22float2(*reinterpret_cast<__half2*>(&h01)),f23=__half22float2(*reinterpret_cast<__half2*>(&h23));const uint32_t lop=f2_to_e4m3x2(x0-f01.x,x1-f01.y)|(f2_to_e4m3x2(x2-f23.x,x3-f23.y)<<16);*reinterpret_cast<uint32_t*>(q8+ROWS*64+m*64+((((d0>>4))^((m>>1)&3))<<4)+(d0&15))=lop;}
#endif
}{const int u=vq,tok=u>>1;const bool isv=(u&1)!=0;float x0=xq[4][0],x1=xq[4][1],x2=xq[4][2],x3=xq[4][3];float sc=isv?vsc_inv:rsqrtf(sq[4]*(1.f/64.f)+SW_EPS);x0*=sc;x1*=sc;x2*=sc;x3*=sc;if(!isv&&p.rope){const float2 a0=rtab[tok*32+(d0>>1)],a1=rtab[tok*32+(d0>>1)+1];const float y0=x0*a0.y-x1*a0.x,y1=x0*a0.x+x1*a0.y;const float y2=x2*a1.y-x3*a1.x,y3=x2*a1.x+x3*a1.y;x0=y0;x1=y1;x2=y2;x3=y3;}if(!isv){x0*=ksc_inv;x1*=ksc_inv;x2*=ksc_inv;x3*=ksc_inv;}const uint32_t packed=f2_to_e4m3x2(x0,x1)|(f2_to_e4m3x2(x2,x3)<<16);const int j=seq+tok-sg0;if(j>=0&&j<cnt){*reinterpret_cast<uint32_t*>((isv?p.vc:p.kc)+crow[4]*(p.Hkv*64)+hg*64+d0)=packed;const int ti=j/TK,jj=j-ti*TK,c=d0>>4;const uint32_t a=ti*TB+(isv?Cf::KVO+voff<1,1>(jj,c):koff<1,1>(jj,c))+(d0&15);*reinterpret_cast<uint32_t*>(kv+a)=packed;}}}}
#pragma unroll
for(int h=0;h<2;h++){const int it=gi+h*(128*SW_NCW-SW_NT);if(gok(it)){float gh[8];const uint4 gq=h?graw2:graw;const uint32_t gw4[4]={gq.x,gq.y,gq.z,gq.w};
#pragma unroll
for(int k=0;k<4;k++){const bf162 g2=*reinterpret_cast<const bf162*>(&gw4[k]);gh[2*k]=rul_rcp(1.f+__expf(-__low2float(g2)));gh[2*k+1]=rul_rcp(1.f+__expf(-__high2float(g2)));}float4*gd=reinterpret_cast<float4*>(gsm+(it>>3)*64+(it&7)*8);gd[0]=make_float4(gh[0],gh[1],gh[2],gh[3]);gd[1]=make_float4(gh[4],gh[5],gh[6],gh[7]);}}ATS_ST(4,tid==0,0);const long long Hkv64=p.Hkv*64;if(__all_sync(0xffffffffu,gath)){const int pt=tid-128*SW_NCW,pw=pt>>5,kq4=lane>>2,pc=lane&3;{const int*ptab=p.page_table+(long long)b*p.max_pages;const int psm=(1<<p.ps_shift)-1,sm1=max(seq-1,0);constexpr int NPT=NTM*TK/(32*SW_NPW);static_assert(NTM*TK%(32*SW_NPW)==0,"page-table staging");int pv[NPT];
#pragma unroll
for(int k=0;k<NPT;k++)pv[k]=__ldg(ptab+(min(sg0+pt+k*32*SW_NPW,sm1)>>p.ps_shift));
#pragma unroll
for(int k=0;k<NPT;k++){const int j=pt+k*32*SW_NPW,pos=sg0+j;rowsm[j]=(j<cnt&&pos<seq)?((pv[k]<<p.ps_shift)|(pos&psm)):-1;}named_bar(6,32*SW_NPW);}ATS_ST(2,pt==0,0);constexpr int PI=TK/8;for(int ti=pw;ti<ntiles;ti+=SW_NPW){const uint32_t tb=kv_u+ti*TB;
#pragma unroll
for(int i=0;i<PI;i++){const int jj=i*8+kq4,j=ti*TK+jj;const int row=rowsm[j];const uint32_t dk=tb+koff<1,1>(jj,pc),dv=tb+Cf::KVO+voff<1,1>(jj,pc);if(row>=0){const long long off=(long long)row*Hkv64+hg*64+pc*16;asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"::"r"(dk),"l"(p.kc+off):"memory");asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"::"r"(dv),"l"(p.vc+off):"memory");}else if(j>=cnt){cp_async16z(dk,p.kc);cp_async16z(dv,p.vc);}}cp_mbar_arrive(mbar_u+ti*8);}ATS_ST(3,pt==0,0);if(early)asm volatile("griddepcontrol.launch_dependents;");}if(tid==0){mbar_init(ombar_u,1);if(nr>0)mbar_arrive_tx(ombar_u,nr*(C-1)*(64*2+8));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
if(!gath){fence_async();named_bar(7,128*SW_NCW+32*SW_NCV);}cl_arrive_relaxed();const float sc=p.scale2*ksc;if(__all_sync(0xffffffffu,!prod)){const int w=(int)__reduce_max_sync(0xffffffffu,(unsigned)(warp>>2)),wl=warp&3;const int ntu_=(int)__reduce_max_sync(0xffffffffu,(unsigned)ntiles);float o[36];
#pragma unroll
for(int i=0;i<36;i++)o[i]=0.f;float m0=-1e30f,m1=-1e30f;const int tA=2*wl,tB=tA+1;const int last=sg0+cnt-1;const int lo0=seq+tA-p.window+1,lo1=seq+tB-p.window+1;const int hi0=min(seq+tA,last),hi1=min(seq+tB,last);const int lo_max=seq+8-p.window,hi_min=min(seq,last);const uint32_t vring=smem_u32(vbuf);const uint64_t dq0=wg_desc(q8_u,1,32,2),dq1=wg_desc(q8_u+32,1,32,2);
#if ATS_QSPLIT
const uint64_t dl0=wg_desc(q8_u+ROWS*64,1,32,2),dl1=wg_desc(q8_u+ROWS*64+32,1,32,2);
#endif
for(int ti=w;ti<ntu_;ti+=SW_NCW){const int kq=ti/SW_NCW,slot=w*SW_NVB+kq%SW_NVB;ATS_T2C(ti,0);mbar_wait_par(kfull_u+slot*8,(kq/SW_NVB)&1);ATS_T2C(ti,1);if(ti==0)ATS_ST(6,tid==0,0);const uint32_t kt=kv_u+ti*TB;float s[32];wg_pin(o);wg_fence();
#if ATS_QSPLIT
wg_qk64ss(s,dl0,wg_desc(kt,1,32,2),0);wg_qk64ss(s,dl1,wg_desc(kt+32,1,32,2),1);wg_qk64ss(s,dq0,wg_desc(kt,1,32,2),1);wg_qk64ss(s,dq1,wg_desc(kt+32,1,32,2),1);
#else
wg_qk64ss(s,dq0,wg_desc(kt,1,32,2),0);wg_qk64ss(s,dq1,wg_desc(kt+32,1,32,2),1);
#endif
wg_commit();wg_wait<0>();wg_pin(s);ATS_T2C(ti,2);const int tb0=sg0+ti*TK;if(tb0<lo_max||tb0+TK-1>hi_min){
#pragma unroll
for(int j=0;j<8;j++)
#pragma unroll
for(int e=0;e<4;e++){const int kp=tb0+8*j+2*t+(e&1);const bool bad=(e<2)?(kp<lo0||kp>hi0):(kp<lo1||kp>hi1);if(bad)s[4*j+e]=-INFINITY;}}uint32_t pa[2][4];auto mkp=[&](float nm0,float nm1){
#pragma unroll
for(int ks=0;ks<2;ks++){const int q=16*ks;pa[ks][0]=f2_to_e4m3x2(ex2(fmaf(s[q+0],sc,nm0)),ex2(fmaf(s[q+1],sc,nm0)))|(f2_to_e4m3x2(ex2(fmaf(s[q+4],sc,nm0)),ex2(fmaf(s[q+5],sc,nm0)))<<16);pa[ks][1]=f2_to_e4m3x2(ex2(fmaf(s[q+2],sc,nm1)),ex2(fmaf(s[q+3],sc,nm1)))|(f2_to_e4m3x2(ex2(fmaf(s[q+6],sc,nm1)),ex2(fmaf(s[q+7],sc,nm1)))<<16);pa[ks][2]=f2_to_e4m3x2(ex2(fmaf(s[q+8],sc,nm0)),ex2(fmaf(s[q+9],sc,nm0)))|(f2_to_e4m3x2(ex2(fmaf(s[q+12],sc,nm0)),ex2(fmaf(s[q+13],sc,nm0)))<<16);pa[ks][3]=f2_to_e4m3x2(ex2(fmaf(s[q+10],sc,nm1)),ex2(fmaf(s[q+11],sc,nm1)))|(f2_to_e4m3x2(ex2(fmaf(s[q+14],sc,nm1)),ex2(fmaf(s[q+15],sc,nm1)))<<16);}};float mx0=fmaxf(fmaxf(s[0],s[1]),fmaxf(s[4],s[5])),mx1=fmaxf(fmaxf(s[2],s[3]),fmaxf(s[6],s[7]));
#pragma unroll
for(int j=2;j<8;j+=2){mx0=fmaxf(mx0,fmaxf(fmaxf(s[4*j],s[4*j+1]),fmaxf(s[4*j+4],s[4*j+5])));mx1=fmaxf(mx1,fmaxf(fmaxf(s[4*j+2],s[4*j+3]),fmaxf(s[4*j+6],s[4*j+7])));}mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,1));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,1));mx0=fmaxf(mx0,__shfl_xor_sync(~0u,mx0,2));mx1=fmaxf(mx1,__shfl_xor_sync(~0u,mx1,2));const bool ex=__any_sync(~0u,fmaf(mx0,sc,-m0)>8.5f||fmaf(mx1,sc,-m1)>8.5f);if(ex){const float n0=fmaxf(m0,mx0*sc-ATS_MB),n1=fmaxf(m1,mx1*sc-ATS_MB);const float c0=ex2(m0-n0),c1=ex2(m1-n1);m0=n0;m1=n1;
#pragma unroll
for(int j=0;j<9;j++){o[4*j]*=c0;o[4*j+1]*=c0;o[4*j+2]*=c1;o[4*j+3]*=c1;}}mkp(-m0,-m1);ATS_T2C(ti,3);mbar_wait_par(vfull_u+slot*8,(kq/SW_NVB)&1);wg_pin(o);wg_fence();const uint32_t vt=vring+slot*VTS;wg_pv8(o,pa[0],wg_desc(vt,1,32,2));wg_pv8(o,pa[1],wg_desc(vt+32,1,32,2));wg_commit();wg_wait<0>();wg_pin(o);
#pragma unroll
for(int ks=0;ks<2;ks++)asm volatile("":"+r"(pa[ks][0]),"+r"(pa[ks][1]),"+r"(pa[ks][2]),"+r"(pa[ks][3])::"memory");ATS_T2C(ti,4);__syncwarp();if(lane==0)mbar_arrive(vfree_u+slot*8);}if(tid==0)ATS_ST(7,true,0);const float l0=o[32],l1=o[34];ATS_ST(8,tid==0,0);ATS_TT(0);{const int rA=16*wl+g,rB=rA+8;__half*pA=part+(w*ROWS+rA)*PSTR+2*t;__half*pB=part+(w*ROWS+rB)*PSTR+2*t;const float iA=l0>0.f?rul_rcp(l0)*128.f:0.f,iB=l1>0.f?rul_rcp(l1)*128.f:0.f;
#pragma unroll
for(int j=0;j<8;j++){*reinterpret_cast<uint32_t*>(pA+8*j)=pack_h2(o[4*j]*iA,o[4*j+1]*iA);*reinterpret_cast<uint32_t*>(pB+8*j)=pack_h2(o[4*j+2]*iB,o[4*j+3]*iB);}if(t==0){*reinterpret_cast<float2*>(pml+(w*ROWS+rA)*2)=make_float2(m0,l0);*reinterpret_cast<float2*>(pml+(w*ROWS+rB)*2)=make_float2(m1,l1);}}}else if(conv){const int cw=(tid-128*SW_NCW-32*SW_NPW)>>5,ct=tid-128*SW_NCW-32*SW_NPW;const uint32_t vring=smem_u32(vbuf);for(int i=ct;i<SW_NCW*SW_NVB*8*4;i+=32*SW_NCV){const int sl=i>>5,rr=64+((i>>2)&7),ch=i&3;sts128(vring+sl*VTS+rr*64+ch*16,make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u));}named_bar(4,32*SW_NCV);const int lk=8*(lane>>3)+(lane&7),sq=lane>>3,sr=lane&7;for(int t2=cw;t2<ntiles;t2+=SW_NCV){const int w=t2%SW_NCW,kq=t2/SW_NCW,slot=w*SW_NVB+kq%SW_NVB,nn=kq/SW_NVB;if(nn>0)mbar_wait_par(vfree_u+slot*8,(nn-1)&1);ATS_T2L(t2,7);mbar_wait0(mbar_u+t2*8);ATS_T2L(t2,5);if(t2==0)ATS_ST(5,lane==0,0);fence_async();mbar_arrive(kfull_u+slot*8);const uint32_t vsrc=kv_u+t2*TB+Cf::KVO,vt=vring+slot*VTS;uint32_t r[8][4];
#pragma unroll
for(int u=0;u<8;u++)ldsm_x4_t(r[u],vsrc+voff<1,1>(32*(u>>2)+lk,u&3));
#pragma unroll
for(int u=0;u<8;u++){const int c=u&3,h=u>>2;const uint32_t e0=__byte_perm(r[u][0],r[u][1],0x6420),e1=__byte_perm(r[u][0],r[u][1],0x7531);const uint32_t e2=__byte_perm(r[u][2],r[u][3],0x6420),e3=__byte_perm(r[u][2],r[u][3],0x7531);const int nrow=16*c+2*sr+(sq&1),ch=2*h+(sq>>1);stsm_x4(vt+nrow*64+((ch^((nrow>>1)&3))<<4),e0,e1,e2,e3);}fence_async();ATS_T2L(t2,6);mbar_arrive(vfull_u+slot*8);}}__syncthreads();ATS_ST(12,tid==0,0);ATS_TT(1);cl_wait();ATS_ST(13,tid==0,0);ATS_TT(2);{static_assert(NTH==ROWS*8,"merge: one (row, 8 dims) item per thread");const int row=tid>>3,dg=tid&7;float ms[KS],ls[KS],M=-1e30f;
#pragma unroll
for(int k=0;k<KS;k++){const float2 v=*reinterpret_cast<const float2*>(pml+(k*ROWS+row)*2);ms[k]=v.x;ls[k]=v.y;M=fmaxf(M,v.x);}float lt=0.f,acc[8];
#pragma unroll
for(int e=0;e<8;e++)acc[e]=0.f;
#pragma unroll
for(int k=0;k<KS;k++){const float w=ls[k]*ex2(ms[k]-M);lt+=w;const uint4 hv=*reinterpret_cast<const uint4*>(part+(k*ROWS+row)*PSTR+dg*8);const uint32_t hw[4]={hv.x,hv.y,hv.z,hv.w};
#pragma unroll
for(int q=0;q<4;q++){const __half2 h=*reinterpret_cast<const __half2*>(&hw[q]);acc[2*q]+=__low2float(h)*w;acc[2*q+1]+=__high2float(h)*w;}}const float il=lt>0.f?rul_rcp(lt):0.f;ATS_TT(3);uint4 hv;hv.x=pack_h2(acc[0]*il,acc[1]*il);hv.y=pack_h2(acc[2]*il,acc[3]*il);hv.z=pack_h2(acc[4]*il,acc[5]*il);hv.w=pack_h2(acc[6]*il,acc[7]*il);const int own=row%C,ro=row/C;const int slot=ro*C+rank;if(own==rank){*reinterpret_cast<uint4*>(obuf+slot*64+dg*8)=hv;if(dg==0)*reinterpret_cast<float2*>(oml+slot*2)=make_float2(M,lt);}else{const uint32_t rmb=mapa(ombar_u,own);const uint32_t da=mapa(smem_u32(obuf+slot*64+dg*8),own);asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n"::"r"(da),"r"(hv.x),"r"(hv.y),"r"(hv.z),"r"(hv.w),"r"(rmb):"memory");if(dg==0)st_async_v2(mapa(smem_u32(oml+slot*2),own),M,lt,rmb);}}ATS_ST(9,tid==0,0);ATS_TT(4);if(nr==0)return;__syncthreads();mbar_wait0(ombar_u);ATS_ST(10,tid==0,0);ATS_TT(5);if(tid<NRO*8){const int ro=tid>>3,dg=tid&7,r=ro*C+rank;float M=-1e30f;
#pragma unroll
for(int s2=0;s2<C;s2++)M=fmaxf(M,oml[(ro*C+s2)*2]);float lt=0.f,acc[8];
#pragma unroll
for(int e=0;e<8;e++)acc[e]=0.f;
#pragma unroll
for(int s2=0;s2<C;s2++){const float2 ml=*reinterpret_cast<const float2*>(oml+(ro*C+s2)*2);const float w=ml.y*ex2(ml.x-M);lt+=w;const uint4 hv=*reinterpret_cast<const uint4*>(obuf+(ro*C+s2)*64+dg*8);const uint32_t hw[4]={hv.x,hv.y,hv.z,hv.w};
#pragma unroll
for(int k=0;k<4;k++){const __half2 h=*reinterpret_cast<const __half2*>(&hw[k]);acc[2*k]+=__low2float(h)*w;acc[2*k+1]+=__high2float(h)*w;}}const float scl=vsc*rul_rcp(lt)*(1.f/128.f);float ss=0.f;
#pragma unroll
for(int e=0;e<8;e++){acc[e]*=scl;ss+=acc[e]*acc[e];}ss+=__shfl_xor_sync(~0u,ss,1);ss+=__shfl_xor_sync(~0u,ss,2);ss+=__shfl_xor_sync(~0u,ss,4);if(r<ROWS){const float rr=rsqrtf(ss*(1.f/64.f)+SW_EPS);const float4 ga=*reinterpret_cast<const float4*>(gsm+ro*64+dg*8),gb=*reinterpret_cast<const float4*>(gsm+ro*64+dg*8+4);const float gf[8]={ga.x,ga.y,ga.z,ga.w,gb.x,gb.y,gb.z,gb.w};uint32_t ov[4];
#pragma unroll
for(int k=0;k<4;k++){const bf162 o2=__floats2bfloat162_rn(acc[2*k]*rr*gf[2*k],acc[2*k+1]*rr*gf[2*k+1]);ov[k]=*reinterpret_cast<const uint32_t*>(&o2);}const int tok=r>>3,qh=r&7;*reinterpret_cast<uint4*>(p.out+(long long)(trow+tok)*p.Hq*64+(hg*8+qh)*64+dg*8)=make_uint4(ov[0],ov[1],ov[2],ov[3]);}}ATS_ST(11,tid==0,0);ATS_TT(6);}
template<int C,int E>
static int64_t ats_launch(const SwP&p,int B,cudaStream_t stream,bool query){
using Cf=AtsCfg<C>;
auto kern=ats_kernel<C,E>;
constexpr u64 code_va=0ull;const int ncta=C*p.Hkv*B;const unsigned code_slice=ncta>0?(((64u<<10)+ncta-1)/ncta+127u)/128u*128u:0u;static bool init=false;if(!init){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,Cf::SMEM);cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(C,p.Hkv,B);cfg.blockDim=dim3(SW_WTHREADS);cfg.dynamicSmemBytes=Cf::SMEM;cfg.stream=stream;cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=C;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=2;if(query){int ncl=-1;cudaError_t e=cudaOccupancyMaxActiveClusters(&ncl,(void*)kern,&cfg);if(e!=cudaSuccess){cudaGetLastError();return-(int64_t)e;}return ncl;}cudaLaunchKernelEx(&cfg,kern,p,code_va,code_slice);return 0;}
static int64_t sw_dispatch(const SwP&p,int B,cudaStream_t stream,int64_t cid,bool query,int ng=0){
if(cid==41){if(ng)return p.early?sd_launch<8,1,4,1>(p,B,stream,query):sd_launch<8,0,4,1>(p,B,stream,query);
return p.early?sd_launch<8,1,4>(p,B,stream,query):sd_launch<8,0,4>(p,B,stream,query);
}TORCH_CHECK(!(ng&&(cid==50||cid==51)),"adsw: att8s configs 50/51 have no AD_NOGATE variant");switch(cid){
case 50:return p.early?ats_launch<2,1>(p,B,stream,query):ats_launch<2,0>(p,B,stream,query);
case 51:return p.early?ats_launch<3,1>(p,B,stream,query):ats_launch<3,0>(p,B,stream,query);
}TORCH_CHECK(false,"adsw: unknown config id");return 0;}static int sw_hs(int64_t cid){if(cid==41)return 2;switch(cid){}return 1;}void adsw_forward(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor inv_freq,torch::Tensor out,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_size,int64_t window,int64_t rope,double qk_factor,double sm_scale,int64_t cid,int64_t early,torch::Tensor ws,torch::Tensor wcnt,int64_t nogate){SwP p;p.qkv=reinterpret_cast<const bf16*>(qkv.data_ptr());p.cache_loc=cache_loc.data_ptr<int64_t>();p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();p.page_table=page_table.data_ptr<int>();p.seq_lens=seq_lens.data_ptr<int>();p.inv_freq=inv_freq.data_ptr<float>();p.out=reinterpret_cast<bf16*>(out.data_ptr());p.ws=ws.data_ptr<float>();p.wcnt=reinterpret_cast<unsigned int*>(wcnt.data_ptr<int>());int sh=0;while((1LL<<sh)<page_size)sh++;TORCH_CHECK((1LL<<sh)==page_size,"adsw: page_size must be a power of 2");TORCH_CHECK(qkv.dim()==2&&qkv.stride(1)==1,"adsw: qkv rows must be unit-stride");TORCH_CHECK(page_table.dim()==2&&page_table.stride(1)==1,"adsw: page_table rows must be unit-stride");TORCH_CHECK(kc.is_contiguous()&&vc.is_contiguous(),"adsw: the caches must be contiguous");TORCH_CHECK(cache_loc.is_contiguous()&&seq_lens.is_contiguous()&&out.is_contiguous(),"adsw: contiguous cache_loc, seq_lens, out");TORCH_CHECK(kc.size(-1)==64&&kc.size(-2)==Hkv,"adsw: cache layout [pages, page_size, Hkv, 64]");p.Hq=Hq;p.Hkv=Hkv;p.ps_shift=sh;p.window=window;p.max_pages=page_table.stride(0);p.rs=qkv.stride(0);p.rope=rope;p.early=early?1:0;
p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);
TORCH_CHECK(Hkv%sw_hs(cid)==0,"adsw: Hkv must be a multiple of HS");sw_dispatch(p,(int)B,at::cuda::getCurrentCUDAStream(),cid,false,nogate?1:0);}torch::Tensor adsw_trace(){return torch::empty({0},torch::dtype(torch::kInt64));}int64_t adsw_max_clusters(int64_t Hkv,int64_t B,int64_t cid){SwP p={};p.Hkv=Hkv;return sw_dispatch(p,(int)B,at::cuda::getCurrentCUDAStream(),cid,true);}
""";ad_ADSW_CFGS={0:(1,1,16),2:(1,2,8),22:(8,1,8),25:(8,1,4),30:(8,1,2),31:(8,1,3),41:(1,2,8),50:(8,1,2),51:(8,1,3)};ad_ATS_W8=1;ad_ADSW_G=set();ad_ADSW_Q1_CFG=41;ad_ADSW_Q1S_CFG=0;ad_ADSW_TS_CFG=25;ad_ADSW_EARLY=0
def ad__adsw_wgmma_src():
 regs=",".join(f"%{i}"for i in range(32));outs=", ".join(f'"+f"(d[{i}])'for i in range(32));out=[]
 for name,ins,tail,accarg,nd in(("wg_qk64","m64n64k32.f32.e4m3.e4m3","p, 1, 1",'"r"(acc)',32),("wg_qk128","m64n128k32.f32.e4m3.e4m3","p, 1, 1",'"r"(acc)',64),("wg_pv","m64n64k16.f32.f16.f16","p, 1, 1, 1",'"r"(1)',32)):regs=",".join(f"%{i}"for i in range(nd));outs=", ".join(f'"+f"(d[{i}])'for i in range(nd));sig="int /*unused*/ = 1"if name=="wg_pv"else"int acc";out.append(f"__device__ __forceinline__ void {name}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, {sig}) {{\n"f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{nd + 5}, 0;\\n"\n'f'    "wgmma.mma_async.sync.aligned.{ins} {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, {tail};\\n}}\\n"\n'f"    : {outs}\n"f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), {accarg});\n}}\n')
 regs=",".join(f"%{i}"for i in range(32));outs=", ".join(f'"+f"(d[{i}])'for i in range(32));out.append("__device__ __forceinline__ void wg_qk64ss(float (&d)[32], uint64_t da, uint64_t db, int acc) {\n"'  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %34, 0;\\n"\n'f'    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {{{regs}}}, %32, %33, p, 1, 1;\\n}}\\n"\n'f"    : {outs}\n"'    : "l"(da), "l"(db), "r"(acc));\n}\n');return"".join(out)
ad_ADSW_CUDA=ad_ADSW_CUDA.replace("@@WGMMA@@",ad__adsw_wgmma_src());ad__ADSW_EXT=None
def ad__adsw_ext():
 global ad__ADSW_EXT
 if ad__ADSW_EXT is None:
  major,minor=torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=arch;flags=os.environ.get("ADSW_FLAGS","")+((" -DATS_QSPLIT=1"if(ad_AD_QS_SWQ1 and ad_AD_QS_SWQ8)else" -DATS_QSPLIT=1 -DADSD_QSPLIT=0"if ad_AD_QS_SWQ8 else" -DADSD_QSPLIT=1"if ad_AD_QS_SWQ1 else"")if ad_AD_QSPLIT else"")
  try:tag=hashlib.sha1((ad_ADSW_CPP+ad_ADSW_CUDA+flags).encode()).hexdigest()[:10];ad__ADSW_EXT=load_inline(name=f"adsw_{major}{minor}_{tag}",cpp_sources=ad_ADSW_CPP,cuda_sources=ad_ADSW_CUDA,functions=["adsw_forward","adsw_max_clusters","adsw_trace"],extra_cuda_cflags=["-O3","-lineinfo"]+flags.split())
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return ad__ADSW_EXT
ad__ADSW_INV_FREQ={}
def ad__adsw_inv_freq(theta,device):
 key=(float(theta),str(device))
 if key not in ad__ADSW_INV_FREQ:
  if theta:ad__ADSW_INV_FREQ[key]=(1.0/(theta**(torch.arange(0,64,2,device=device).float()/64))).contiguous()
  else:ad__ADSW_INV_FREQ[key]=torch.zeros(32,device=device)
 return ad__ADSW_INV_FREQ[key]
ad__ADSW_WS={}
def ad__adsw_ws(dev,cid,B,L,hkv):
 if cid not in ad_ADSW_G:
  key=(str(dev),0,0)
  if key not in ad__ADSW_WS:ad__ADSW_WS[key]=(torch.zeros(1,device=dev,dtype=torch.float32),torch.zeros(1,device=dev,dtype=torch.int32))
  return ad__ADSW_WS[key]
 _,hs,c=ad_ADSW_CFGS[cid];zy=B*(8 if L==8 else 1)*(hkv//hs);key=(str(dev),zy,c*hs*8*68)
 if key not in ad__ADSW_WS:ad__ADSW_WS[key]=(torch.empty(zy*c*hs*8*68,device=dev,dtype=torch.float32),torch.zeros(zy,device=dev,dtype=torch.int32))
 return ad__ADSW_WS[key]
def ad__adsw_early(cid):e=ad_ADSW_EARLY;return int(cid in e)if isinstance(e,(set,frozenset,list,tuple,dict))else int(bool(e))
def ad__adsw_pick(B,L):
 if L==1:return ad_ADSW_Q1S_CFG if B<=2 else ad_ADSW_Q1_CFG
 if B<=2:return ad_ADSW_TS_CFG
 if ad_ATS_W8:return 51 if B<=19 else 50
 return 31 if B<=19 else 30
def ad_adsw_prefer(B,L):return True
def ad_adsw_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out=None,nogate=0):
 B,L=cfg["batch"],cfg["q_len"];hq,hkv=cfg["num_q_heads"],cfg["num_kv_heads"];W=cfg["window"];assert cfg["head_dim"]==64 and hq==8*hkv and L in(1,8)and 0<W<=2048;dev=qkv.device
 if out is None:out=torch.empty((B*L,hq*64),dtype=torch.bfloat16,device=dev)
 theta=cfg["rope_theta"];cid=ad__adsw_pick(B,L);assert cid in(41,50,51,63),"dl-slim --dl: only adsd (41/63) and att8s (50/51) are built; B <= 2 runs ats"
 if nogate and cid in(50,51):cid=31
 assert ad_ADSW_CFGS[cid][0]==L;ad__adsw_ext().adsw_forward(qkv.reshape(B*L,-1),cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,ad__adsw_inv_freq(theta,dev),out,B,L,hq,hkv,cfg["page_size"],W,1 if theta else 0,float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),cid,ad__adsw_early(cid),*ad__adsw_ws(dev,cid,B,L,hkv),int(nogate));return out
ad__NSM={}
def ad__num_sms():
 d=torch.cuda.current_device()
 if d not in ad__NSM:ad__NSM[d]=torch.cuda.get_device_properties(d).multi_processor_count
 return ad__NSM[d]
def ad__path(L,cfg,max_pages=None):
 if cfg["window"]and cfg["batch"]<=2 and ad_ats_supported(cfg):return"ats"
 if(cfg["window"]and ad_adsw_prefer(cfg["batch"],L)and 0<cfg["window"]<=2048 and L in(1,8)and ad__adsw_pick(cfg["batch"],L)in(41,50,51,63)):return"adsw"
 if L==1 and not cfg["window"]and cfg["batch"]==1 and ad_a1_supported(cfg,max_pages,ad__num_sms()):return"a1"
 if L==1 and not cfg["window"]and ad_adbw_supported(cfg):return"adbw"
 if L==8 and not cfg["window"]and cfg["batch"]==1 and ad_a8_supported(cfg,max_pages,ad__num_sms()):return"a8"
 if L==8 and not cfg["window"]and ad_att8_supported(cfg):return"att8"
 if L==8 and not cfg["window"]and ad_adq8x_supported(cfg):return"adq8x"
 return None
def ad_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out=None):
 B,L=cfg["batch"],cfg["q_len"];hq,hkv=cfg["num_q_heads"],cfg["num_kv_heads"];assert cfg["head_dim"]==64 and hq==8*hkv and hkv%2==0;T=B*L;qkv=qkv.reshape(T,-1)
 if qkv.stride(1)!=1 or qkv.stride(0)!=qkv.size(1):qkv=qkv.contiguous()
 if not page_table.is_contiguous():page_table=page_table.contiguous()
 if not cache_loc.is_contiguous():cache_loc=cache_loc.contiguous()
 if not seq_lens.is_contiguous():seq_lens=seq_lens.contiguous()
 assert k_cache.is_contiguous()and v_cache.is_contiguous(),"k_cache / v_cache must be contiguous (written in place)"
 if out is not None and not(out.is_contiguous()and out.numel()==T*hq*64):res=ad_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg);out.copy_(res.view(out.shape));return out
 ng=1 if(ad_AD_NOGATE and T<=32)else 0;assert not ng,"dl-slim --dl: AD_NOGATE is not supported (GATE_SPLIT paused)";path=ad__path(L,cfg,page_table.shape[1])
 if path=="ats"and ng:path="adsw"
 if path=="a8"and ng:path="adq8x"
 if path=="ats":return ad_ats_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out)
 if path=="a1":return ad_a1_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out)
 if path=="a8":return ad_a8_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out)
 if path=="att8":return ad_att8_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out)
 if path=="adq8x":return ad_adq8x_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out,nogate=ng)
 if path=="adbw":return ad_adbw_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out,nogate=ng)
 if path=="adsw":return ad_adsw_gated_attention_decode(qkv,cache_loc,k_cache,v_cache,k_scale,v_scale,page_table,seq_lens,cfg,out,nogate=ng)
 raise AssertionError(path)
ad__BUILT=[]
def ad__build_all():
 if ad__BUILT:return
 import concurrent.futures;fns=list(dict.fromkeys([ad__adsw_ext,ad__adbw_ext,ad__adq8x_ext,ad__a1_ext,ad__at8_ext,ad__a8_ext,ad__ats_ext]));fns.append(ad__ats8_ext)
 try:workers=int(os.environ.get("AD_BUILD_WORKERS","0"))
 except ValueError:workers=0
 if workers<=0:workers=min(5,os.cpu_count()or 1)
 major,minor=torch.cuda.get_device_capability();saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=f"{major}.{minor}"+("a"if major==9 else"")
 try:
  if workers==1:
   for fn in fns:fn()
  else:
   with concurrent.futures.ThreadPoolExecutor(max_workers=workers)as ex:
    for fut in[ex.submit(fn)for fn in fns]:fut.result()
 finally:
  if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
  else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 ad__BUILT.append(True)
def ad_kernel_fn(data:ad_Inputs)->torch.Tensor:ad__build_all();cfg=data["config"];out=ad_gated_attention_decode(data["qkv"],data["cache_loc"],data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],data["page_table"],data["seq_lens"],cfg);return out.view(cfg["batch"],cfg["q_len"],cfg["num_q_heads"]*64)
AD_BUILDERS=[f for n,f in sorted(globals().items())if n.startswith("ad_")and n.endswith("_ext")and callable(f)and getattr(f,"__module__",None)==__name__]
def ad_build():
 for f in AD_BUILDERS:f()
def ad_attention(data,qkv,cfg):
 if ad__path(cfg["q_len"],cfg,data["page_table"].shape[1])is None:return _l_attn_fa3(data,qkv,None,cfg)
 d={k:data[k]for k in("positions","cache_loc","cache_seqlens","cu_seqlens_q","scheduler_metadata","k_cache","v_cache","k_scale","v_scale","page_table","seq_lens")};d["qkv"]=qkv.view(cfg["batch"],cfg["q_len"],qkv.shape[-1]);d["config"]=cfg;out=ad_kernel_fn(d);return out.reshape(cfg["batch"]*cfg["q_len"],-1)
DL_CUDA_SRC=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <tuple>
#include <c10/cuda/CUDAException.h>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
#define HID 8192
DEV void pdl_trigger(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}DEV void pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}static int g_pdl=0;DEV float warp_sum(float v){
#pragma unroll
for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);return v;}template<int NW>DEV float block_sum(float v,float*red){v=warp_sum(v);const int w=threadIdx.x>>5,l=threadIdx.x&31;__syncthreads();if(l==0)red[w]=v;__syncthreads();float s=0.f;
#pragma unroll
for(int i=0;i<NW;++i)s+=red[i];return s;}DEV void ld_bf16x8(const bf16*p,float*f){uint4 u=*reinterpret_cast<const uint4*>(p);const bf162*h=reinterpret_cast<const bf162*>(&u);
#pragma unroll
for(int i=0;i<4;++i){float2 t=__bfloat1622float2(h[i]);f[2*i]=t.x;f[2*i+1]=t.y;}}DEV void st_bf16x8(bf16*p,const float*f){uint4 u;bf162*h=reinterpret_cast<bf162*>(&u);
#pragma unroll
for(int i=0;i<4;++i)h[i]=__floats2bfloat162_rn(f[2*i],f[2*i+1]);*reinterpret_cast<uint4*>(p)=u;}DEV void ld_f32x8(const float*p,float*f){float4 a=*reinterpret_cast<const float4*>(p),b=*reinterpret_cast<const float4*>(p+4);f[0]=a.x;f[1]=a.y;f[2]=a.z;f[3]=a.w;f[4]=b.x;f[5]=b.y;f[6]=b.z;f[7]=b.w;}DEV void st_f32x8(float*p,const float*f){*reinterpret_cast<float4*>(p)=make_float4(f[0],f[1],f[2],f[3]);*reinterpret_cast<float4*>(p+4)=make_float4(f[4],f[5],f[6],f[7]);}
#include <cooperative_groups.h>
__device__ __forceinline__ float rul_rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}namespace cg=cooperative_groups;template<int CL,int NW>DEV float cl_sum(float v,float*red,float*part,int slot){float s=block_sum<NW>(v,red);if constexpr(CL==1){return s;}else{cg::cluster_group cl=cg::this_cluster();if(threadIdx.x==0)part[slot]=s;cl.sync();float tot=0.f;
#pragma unroll
for(int r=0;r<CL;++r)tot+=*cl.map_shared_rank(part+slot,r);return tot;}}template<int CL>DEV void cl_done(){if constexpr(CL>1)cg::this_cluster().sync();}template<int CL>__global__ void __launch_bounds__(1024/CL)boundary1_kernel(const bf16*__restrict__ a,const float*__restrict__ s,const float*__restrict__ al,const float*__restrict__ be,const float*__restrict__ g,float*__restrict__ s1,bf16*__restrict__ h,float*__restrict__ logits){constexpr int NW=32/CL;__shared__ float red[NW];__shared__ float part[2];const int t=blockIdx.y,c=(blockIdx.x*(1024/CL)+threadIdx.x)*8;pdl_trigger();float x[8],st[8],va[8],vb[8],vg[8];ld_f32x8(s+(size_t)t*HID+c,st);ld_f32x8(al+c,va);ld_f32x8(be+c,vb);ld_f32x8(g+c,vg);pdl_wait();if(blockIdx.x==0&&threadIdx.x<64)reinterpret_cast<float4*>(logits+(size_t)t*256)[threadIdx.x]=make_float4(0.f,0.f,0.f,0.f);ld_bf16x8(a+(size_t)t*HID+c,x);float ss=0.f;
#pragma unroll
for(int i=0;i<8;++i)ss+=x[i]*x[i];ss=cl_sum<CL,NW>(ss,red,part,0);const float r=rsqrtf(ss*(1.f/HID)+1e-8f);float s2=0.f;
#pragma unroll
for(int i=0;i<8;++i){st[i]=va[i]*st[i]+vb[i]*(x[i]*r);s2+=st[i]*st[i];}st_f32x8(s1+(size_t)t*HID+c,st);s2=cl_sum<CL,NW>(s2,red,part,1);const float r2=rsqrtf(s2*(1.f/HID)+1e-5f);
#pragma unroll
for(int i=0;i<8;++i)x[i]=st[i]*r2*vg[i];st_bf16x8(h+(size_t)t*HID+c,x);cl_done<CL>();}template<int CL>__global__ void __launch_bounds__(1024/CL)boundary2_kernel(const bf16*__restrict__ u,int nc,const float*__restrict__ s1,const float*__restrict__ g2,const float*__restrict__ al,const float*__restrict__ be,const float*__restrict__ g3,float*__restrict__ s2,bf16*__restrict__ out){constexpr int NW=32/CL;__shared__ float red[NW];__shared__ float part[2];const int t=blockIdx.y,c=(blockIdx.x*(1024/CL)+threadIdx.x)*8;pdl_trigger();float x[8],st[8],va[8],vb[8],wg[8],w3[8];if(c<nc)ld_f32x8(g2+c,wg);ld_f32x8(al+c,va);ld_f32x8(be+c,vb);ld_f32x8(g3+c,w3);pdl_wait();if(c<nc){ld_bf16x8(u+(size_t)t*nc+c,x);
#pragma unroll
for(int i=0;i<8;++i)x[i]*=wg[i];}else{
#pragma unroll
for(int i=0;i<8;++i)x[i]=0.f;}ld_f32x8(s1+(size_t)t*HID+c,st);float ss=0.f;
#pragma unroll
for(int i=0;i<8;++i)ss+=x[i]*x[i];ss=cl_sum<CL,NW>(ss,red,part,0);const float r=rsqrtf(ss*(1.f/HID)+1e-8f);float q=0.f;
#pragma unroll
for(int i=0;i<8;++i){st[i]=va[i]*st[i]+vb[i]*(x[i]*r);q+=st[i]*st[i];}st_f32x8(s2+(size_t)t*HID+c,st);q=cl_sum<CL,NW>(q,red,part,1);const float r2=rsqrtf(q*(1.f/HID)+1e-5f);
#pragma unroll
for(int i=0;i<8;++i)x[i]=st[i]*r2*w3[i];st_bf16x8(out+(size_t)t*HID+c,x);cl_done<CL>();}template<int NT>DEV void bsum_n(float*v,float(*red)[32]){const int w=threadIdx.x>>5,l=threadIdx.x&31;
#pragma unroll
for(int j=0;j<NT;++j)v[j]=warp_sum(v[j]);__syncthreads();if(l==0){
#pragma unroll
for(int j=0;j<NT;++j)red[j][w]=v[j];}__syncthreads();
#pragma unroll
for(int j=0;j<NT;++j){float s=0.f;
#pragma unroll
for(int i=0;i<32;++i)s+=red[j][i];v[j]=s;}}template<int NT>DEV void bred_r(float*v,float(*red)[32],float*rr,float eps){const int w=threadIdx.x>>5,l=threadIdx.x&31;
#pragma unroll
for(int j=0;j<NT;++j)v[j]=warp_sum(v[j]);if(l==0){
#pragma unroll
for(int j=0;j<NT;++j)red[j][w]=v[j];}__syncthreads();if(threadIdx.x==0){
#pragma unroll
for(int j=0;j<NT;++j){float s=0.f;
#pragma unroll
for(int i=0;i<32;++i)s+=red[j][i];rr[j]=rsqrtf(s*(1.f/HID)+eps);}}__syncthreads();
#pragma unroll
for(int j=0;j<NT;++j)v[j]=rr[j];}DEV void st_f32x8_w(float*p,const float*f,float*wb){const int l=threadIdx.x&31;st_f32x8(wb+8*l,f);__syncwarp();float4 a=reinterpret_cast<const float4*>(wb)[l],b=reinterpret_cast<const float4*>(wb)[32+l];__syncwarp();reinterpret_cast<float4*>(p-8*l)[l]=a;reinterpret_cast<float4*>(p-8*l)[32+l]=b;}template<int NT,int B2>__global__ void __launch_bounds__(1024,1)boundaryn_kernel(const bf16*__restrict__ a,const float*__restrict__ s,const float*__restrict__ g2,const float*__restrict__ al,const float*__restrict__ be,const float*__restrict__ g,float*__restrict__ so,bf16*__restrict__ h,float*__restrict__ logits,int T){__shared__ float red[2][NT][32];__shared__ float rr[2][NT];__shared__ __align__(16)float wbuf[32*256];float*wb=wbuf+256*(threadIdx.x>>5);const int t0=blockIdx.x*NT,c=threadIdx.x*8;pdl_trigger();float x[NT][8],st[NT][8],va[8],vb[8],vg[8],wg[8],ss[NT],q[NT];if(!B2){
#pragma unroll
for(int j=0;j<NT;++j)ld_f32x8(s+(size_t)min(t0+j,T-1)*HID+c,st[j]);}else{ld_f32x8(g2+c,wg);}ld_f32x8(al+c,va);ld_f32x8(be+c,vb);ld_f32x8(g+c,vg);pdl_wait();
#pragma unroll
for(int j=0;j<NT;++j){const size_t o=(size_t)min(t0+j,T-1)*HID+c;if(!B2&&threadIdx.x<64&&t0+j<T)reinterpret_cast<float4*>(logits+(size_t)(t0+j)*256)[threadIdx.x]=make_float4(0.f,0.f,0.f,0.f);ld_bf16x8(a+o,x[j]);if(B2)ld_f32x8(s+o,st[j]);}
#pragma unroll
for(int j=0;j<NT;++j){if(B2){
#pragma unroll
for(int i=0;i<8;++i)x[j][i]*=wg[i];}ss[j]=0.f;
#pragma unroll
for(int i=0;i<8;++i)ss[j]+=x[j][i]*x[j][i];}bred_r<NT>(ss,red[0],rr[0],1e-8f);
#pragma unroll
for(int j=0;j<NT;++j){const float r=ss[j];q[j]=0.f;
#pragma unroll
for(int i=0;i<8;++i){st[j][i]=va[i]*st[j][i]+vb[i]*(x[j][i]*r);q[j]+=st[j][i]*st[j][i];}if(t0+j<T)st_f32x8_w(so+(size_t)(t0+j)*HID+c,st[j],wb);}bred_r<NT>(q,red[1],rr[1],1e-5f);
#pragma unroll
for(int j=0;j<NT;++j){const float r2=q[j];
#pragma unroll
for(int i=0;i<8;++i)x[j][i]=st[j][i]*r2*vg[i];if(t0+j<T)st_bf16x8(h+(size_t)(t0+j)*HID+c,x[j]);}}template<typename K,typename... Args>
static void launch_cl(K kern, int cl, dim3 grid, int threads, Args... args) {
cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=dim3(threads);cfg.stream=at::cuda::getCurrentCUDAStream();cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=cl;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=g_pdl?2:1;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern,args...));}DEV uint32_t tb_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV void tb_wait(uint32_t bar,uint32_t ph){asm volatile("{\n.reg .pred P;\nTBW:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra TBW;\n}"::"r"(bar),"r"(ph):"memory");}template<int NT,int TA>__global__ void __launch_bounds__(1024,1)boundaryt_kernel(const bf16*__restrict__ a,const float*__restrict__ s,const float*__restrict__ al,const float*__restrict__ be,const float*__restrict__ g,float*__restrict__ so,bf16*__restrict__ h,float*__restrict__ logits,int T){extern __shared__ __align__(128)uint8_t tb_dsm[];float*ss_=reinterpret_cast<float*>(tb_dsm);bf16*as_=reinterpret_cast<bf16*>(tb_dsm+NT*HID*4);(void)as_;__shared__ __align__(8)uint64_t tbar[2];__shared__ float red[2][NT][32];__shared__ __align__(16)float wbuf[32*256];float*wb=wbuf+256*(threadIdx.x>>5);const int t0=blockIdx.x*NT,c=threadIdx.x*8;const uint32_t bs=tb_smem(&tbar[0]),ba=tb_smem(&tbar[1]);pdl_trigger();if(threadIdx.x==0){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bs):"memory");asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(ba):"memory");asm volatile("fence.mbarrier_init.release.cluster;":::"memory");asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bs),"r"(NT*HID*4):"memory");
#pragma unroll
for(int j=0;j<NT;++j)asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(tb_smem(ss_+j*HID)),"l"(s+(size_t)min(t0+j,T-1)*HID),"r"(HID*4),"r"(bs):"memory");}float x[NT][8],st[NT][8],va[8],vb[8],vg[8],ss[NT],q[NT];ld_f32x8(al+c,va);ld_f32x8(be+c,vb);ld_f32x8(g+c,vg);__syncthreads();pdl_wait();if(TA&&threadIdx.x==0){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(ba),"r"(NT*HID*2):"memory");
#pragma unroll
for(int j=0;j<NT;++j)asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(tb_smem(as_+j*HID)),"l"(a+(size_t)min(t0+j,T-1)*HID),"r"(HID*2),"r"(ba):"memory");}
#pragma unroll
for(int j=0;j<NT;++j)if(threadIdx.x<64&&t0+j<T)reinterpret_cast<float4*>(logits+(size_t)(t0+j)*256)[threadIdx.x]=make_float4(0.f,0.f,0.f,0.f);if(TA){tb_wait(ba,0);
#pragma unroll
for(int j=0;j<NT;++j)ld_bf16x8(as_+j*HID+c,x[j]);}else{
#pragma unroll
for(int j=0;j<NT;++j)ld_bf16x8(a+(size_t)min(t0+j,T-1)*HID+c,x[j]);}
#pragma unroll
for(int j=0;j<NT;++j){ss[j]=0.f;
#pragma unroll
for(int i=0;i<8;++i)ss[j]+=x[j][i]*x[j][i];}bsum_n<NT>(ss,red[0]);tb_wait(bs,0);
#pragma unroll
for(int j=0;j<NT;++j)ld_f32x8(ss_+j*HID+c,st[j]);
#pragma unroll
for(int j=0;j<NT;++j){const float r=rsqrtf(ss[j]*(1.f/HID)+1e-8f);q[j]=0.f;
#pragma unroll
for(int i=0;i<8;++i){st[j][i]=va[i]*st[j][i]+vb[i]*(x[j][i]*r);q[j]+=st[j][i]*st[j][i];}if(t0+j<T)st_f32x8_w(so+(size_t)(t0+j)*HID+c,st[j],wb);}bsum_n<NT>(q,red[1]);
#pragma unroll
for(int j=0;j<NT;++j){const float r2=rsqrtf(q[j]*(1.f/HID)+1e-5f);
#pragma unroll
for(int i=0;i<8;++i)x[j][i]=st[j][i]*r2*vg[i];if(t0+j<T)st_bf16x8(h+(size_t)(t0+j)*HID+c,x[j]);}}template<int NT,int TA>
static void launch_bt(int T,const bf16*a,const float*s,const float*al,const float*be,const float*g,float*so,
bf16*h,float*logits){auto kern=boundaryt_kernel<NT,TA>;constexpr int SM=NT*HID*(TA?6:4);static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SM));init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((T+NT-1)/NT);cfg.blockDim=dim3(1024);cfg.dynamicSmemBytes=SM;cfg.stream=at::cuda::getCurrentCUDAStream();cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=g_pdl?1:0;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern,a,s,al,be,g,so,h,logits,T));}static int g_bnd_tma=0;void dl_set_bnd_tma(int64_t on){g_bnd_tma=(int)on;}template<int B2>
static void launch_bn(int T, const bf16* a, const float* s, const float* g2, const float* al, const float* be,
const float*g,float*so,bf16*h,float*logits){if(T<=128)launch_cl(boundaryn_kernel<1,B2>,1,dim3(T),1024,a,s,g2,al,be,g,so,h,logits,T);else launch_cl(boundaryn_kernel<2,B2>,1,dim3((T+1)/2),1024,a,s,g2,al,be,g,so,h,logits,T);}template<int TMAX,int KC>__global__ void __launch_bounds__(256)router_small_kernel(const bf16*__restrict__ h,const float*__restrict__ W,float*__restrict__ logits,int T){__shared__ __align__(16)float hs[TMAX][KC];const int k0=blockIdx.y*KC;for(int i=threadIdx.x;i<TMAX*KC;i+=256){const int t=i/KC,k=i%KC;hs[t][k]=t<T?__bfloat162float(h[(size_t)t*HID+k0+k]):0.f;}__syncthreads();const int w=threadIdx.x>>5,l=threadIdx.x&31;const int e=blockIdx.x*8+w;const float*wr=W+(size_t)e*HID+k0;float acc[TMAX];
#pragma unroll
for(int t=0;t<TMAX;++t)acc[t]=0.f;
#pragma unroll
for(int j=0;j<KC/128;++j){const float4 wv=*reinterpret_cast<const float4*>(wr+j*128+4*l);
#pragma unroll
for(int t=0;t<TMAX;++t){const float4 hv=*reinterpret_cast<const float4*>(&hs[t][j*128+4*l]);acc[t]=fmaf(wv.x,hv.x,acc[t]);acc[t]=fmaf(wv.y,hv.y,acc[t]);acc[t]=fmaf(wv.z,hv.z,acc[t]);acc[t]=fmaf(wv.w,hv.w,acc[t]);}}
#pragma unroll
for(int t=0;t<TMAX;++t){const float v=warp_sum(acc[t]);if(l==0&&t<T)atomicAdd(logits+(size_t)t*256+e,v);}}template<int KC>__global__ void __launch_bounds__(256)router_big_kernel(const bf16*__restrict__ h,const float*__restrict__ W,float*__restrict__ logits,int T){__shared__ __align__(16)float As[32][64+4];__shared__ __align__(16)float Bs[32][64+4];const int e0=blockIdx.x*64,t0=blockIdx.y*64,kbase=blockIdx.z*KC;const int tx=threadIdx.x&15,ty=threadIdx.x>>4;float acc[4][4]={};for(int kk=0;kk<KC;kk+=32){for(int i=threadIdx.x;i<64*32;i+=256){const int r=i>>5,k=i&31;const int t=t0+r;As[k][r]=t<T?__bfloat162float(h[(size_t)t*HID+kbase+kk+k]):0.f;Bs[k][r]=W[(size_t)(e0+r)*HID+kbase+kk+k];}__syncthreads();
#pragma unroll
for(int k=0;k<32;++k){const float4 av=*reinterpret_cast<const float4*>(&As[k][ty*4]);const float4 bv=*reinterpret_cast<const float4*>(&Bs[k][tx*4]);const float a_[4]={av.x,av.y,av.z,av.w},b_[4]={bv.x,bv.y,bv.z,bv.w};
#pragma unroll
for(int i=0;i<4;++i)
#pragma unroll
for(int j=0;j<4;++j)acc[i][j]=fmaf(a_[i],b_[j],acc[i][j]);}__syncthreads();}
#pragma unroll
for(int i=0;i<4;++i){const int t=t0+ty*4+i;if(t<T){
#pragma unroll
for(int j=0;j<4;++j)atomicAdd(logits+(size_t)t*256+e0+tx*4+j,acc[i][j]);}}}DEV void mma16816(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}template<int MW,int KC>__global__ void __launch_bounds__(256)router_tc_kernel(const bf16*__restrict__ h,const bf16*__restrict__ W3,float*__restrict__ logits,int T){const int w=threadIdx.x>>5,l=threadIdx.x&31,g=l>>2,q=l&3;const int t0=blockIdx.y*MW*16,k0=blockIdx.x*KC;float acc[MW][4][4];
#pragma unroll
for(int m=0;m<MW;++m)
#pragma unroll
for(int n=0;n<4;++n)
#pragma unroll
for(int i=0;i<4;++i)acc[m][n][i]=0.f;const uint32_t*hw=reinterpret_cast<const uint32_t*>(h);const uint32_t*ww=reinterpret_cast<const uint32_t*>(W3);
#pragma unroll 2
for(int ks=0;ks<KC/16;++ks){const int k=k0+ks*16;uint32_t b[3][4][2];
#pragma unroll
for(int p=0;p<3;++p)
#pragma unroll
for(int n=0;n<4;++n){const size_t row=(size_t)p*256+w*32+n*8+g;b[p][n][0]=__ldg(ww+(row*HID+k+2*q)/2);b[p][n][1]=__ldg(ww+(row*HID+k+2*q+8)/2);}uint32_t a[MW][4];
#pragma unroll
for(int m=0;m<MW;++m){const int r0=t0+m*16+g,r1=r0+8;a[m][0]=r0<T?hw[((size_t)r0*HID+k+2*q)/2]:0u;a[m][1]=r1<T?hw[((size_t)r1*HID+k+2*q)/2]:0u;a[m][2]=r0<T?hw[((size_t)r0*HID+k+2*q+8)/2]:0u;a[m][3]=r1<T?hw[((size_t)r1*HID+k+2*q+8)/2]:0u;}
#pragma unroll
for(int m=0;m<MW;++m)
#pragma unroll
for(int n=0;n<4;++n){float tmp[4]={0.f,0.f,0.f,0.f};mma16816(tmp,a[m],b[2][n][0],b[2][n][1]);mma16816(tmp,a[m],b[1][n][0],b[1][n][1]);mma16816(tmp,a[m],b[0][n][0],b[0][n][1]);
#pragma unroll
for(int i=0;i<4;++i)acc[m][n][i]+=tmp[i];}}
#pragma unroll
for(int m=0;m<MW;++m){const int r0=t0+m*16+g,r1=r0+8;
#pragma unroll
for(int n=0;n<4;++n){const int e=w*32+n*8+2*q;if(r0<T)atomicAdd(reinterpret_cast<float2*>(logits+(size_t)r0*256+e),make_float2(acc[m][n][0],acc[m][n][1]));if(r1<T)atomicAdd(reinterpret_cast<float2*>(logits+(size_t)r1*256+e),make_float2(acc[m][n][2],acc[m][n][3]));}}}
#define RT_CH 64
#define RT_STAGE (3*256*RT_CH*2)
DEV uint32_t sh_addr(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV void ldsm_x4(uint32_t*r,const void*p){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(sh_addr(p)));}DEV void rt_wait(uint64_t*bar,uint32_t parity){asm volatile("{\n .reg .pred p;\n RT_WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra RT_WAIT_%=;\n}\n"::"r"(sh_addr(bar)),"r"(parity):"memory");}
DEV uint32_t prmt_hi(uint32_t a,uint32_t b){uint32_t r;asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(r): "r"(a), "r"(b));return r;}
DEV void split3_frag(const uint4&w,uint32_t*hb,uint32_t*mb,uint32_t*lb){const uint32_t wv[4]={w.x,w.y,w.z,w.w};uint32_t r[4],lo[4];
#pragma unroll
for(int i=0;i<4;++i){r[i]=__float_as_uint(__fsub_rn(__uint_as_float(wv[i]),__uint_as_float(wv[i]&0xffff0000u)));lo[i]=__float_as_uint(__fsub_rn(__uint_as_float(r[i]),__uint_as_float(r[i]&0xffff0000u)));}hb[0]=prmt_hi(wv[0],wv[1]);hb[1]=prmt_hi(wv[2],wv[3]);mb[0]=prmt_hi(r[0],r[1]);mb[1]=prmt_hi(r[2],r[3]);lb[0]=prmt_hi(lo[0],lo[1]);lb[1]=prmt_hi(lo[2],lo[3]);}template<int MT,int ACC>__global__ void __launch_bounds__(256,1)router_tc4_kernel(const bf16*__restrict__ h,const float*__restrict__ Wp,float*__restrict__ logits,int T){
constexpr int UPC=4,WS=16384,ROWS=64*MT,XS=ROWS*128,PST=68,MW=2*MT;
extern __shared__ __align__(128)uint8_t rt_sm[];uint8_t*xs=rt_sm;uint8_t*wsm=rt_sm+UPC*XS;uint64_t*bar=reinterpret_cast<uint64_t*>(wsm+UPC*WS);const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,q=lane&3;const int tile=blockIdx.x&3,kc=blockIdx.x>>2;pdl_trigger();if(tid==0){
#pragma unroll
for(int u=0;u<UPC;++u)asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(sh_addr(bar+u)));asm volatile("fence.mbarrier_init.release.cluster;":::"memory");const uint8_t*src=reinterpret_cast<const uint8_t*>(Wp)+((size_t)tile*128+kc*UPC)*WS;
#pragma unroll
for(int u=0;u<UPC;++u){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(sh_addr(bar+u)),"r"(WS):"memory");asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(sh_addr(wsm+u*WS)),"l"(src+(size_t)u*WS),"r"(WS),"r"(sh_addr(bar+u)):"memory");}}pdl_wait();
#pragma unroll
for(int u=0;u<UPC;++u){for(int i=tid;i<ROWS*8;i+=256){const int r=i>>3,c=i&7;const int rr=r<T?r:0;const bf16*src=h+(size_t)rr*HID+kc*256+u*64+c*8;asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(sh_addr(xs+u*XS+r*128+((c^(r&7))<<4))),"l"(src),"r"(r<T?16:0):"memory");}asm volatile("cp.async.commit_group;":::"memory");}const int eq=warp&3,th=warp>>2;const int hh=eq>>1,nt0=(eq&1)*2;
const int row0=th*16*MW;
float acc[MW][2][4],tmp[MW][2][4];
#pragma unroll
for(int m=0;m<MW;++m)
#pragma unroll
for(int n=0;n<2;++n)
#pragma unroll
for(int i=0;i<4;++i){acc[m][n][i]=0.f;tmp[m][n][i]=0.f;}const int lrow=lane&15,lch=lane>>4;
#pragma unroll 1
for(int u=0;u<UPC;++u){if(u==0)asm volatile("cp.async.wait_group 3;":::"memory");else if(u==1)asm volatile("cp.async.wait_group 2;":::"memory");else if(u==2)asm volatile("cp.async.wait_group 1;":::"memory");else asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();rt_wait(bar+u,0);const uint8_t*xb=xs+u*XS;const uint8_t*wb=wsm+u*WS+hh*8192+nt0*512+lane*16;
#pragma unroll
for(int ks=0;ks<4;++ks){uint32_t hb[2][2],mb[2][2],lb[2][2];
#pragma unroll
for(int n=0;n<2;++n)split3_frag(*reinterpret_cast<const uint4*>(wb+ks*2048+n*512),hb[n],mb[n],lb[n]);
#pragma unroll
for(int m=0;m<MW;++m){uint32_t a[4];
const int row=row0+m*16+lrow,ch=ks*2+lch;
ldsm_x4(a,xb+row*128+((ch^(row&7))<<4));
#pragma unroll
for(int n=0;n<2;++n){mma16816(tmp[m][n],a,lb[n][0],lb[n][1]);mma16816(tmp[m][n],a,mb[n][0],mb[n][1]);mma16816(tmp[m][n],a,hb[n][0],hb[n][1]);}}if((ks%ACC)==ACC-1){
#pragma unroll
for(int m=0;m<MW;++m)
#pragma unroll
for(int n=0;n<2;++n)
#pragma unroll
for(int i=0;i<4;++i){acc[m][n][i]+=tmp[m][n][i];tmp[m][n][i]=0.f;}}}}__syncthreads();float*P=reinterpret_cast<float*>(rt_sm);
#pragma unroll
for(int m=0;m<MW;++m)
#pragma unroll
for(int n=0;n<2;++n){
const int r=row0+m*16+g,c=hh*32+(nt0+n)*8+2*q;
*reinterpret_cast<float2*>(P+r*PST+c)=make_float2(acc[m][n][0],acc[m][n][1]);*reinterpret_cast<float2*>(P+(r+8)*PST+c)=make_float2(acc[m][n][2],acc[m][n][3]);}__syncthreads();const int n4=T*16,rot=kc*((n4+31)>>5);for(int j0=tid;j0<n4;j0+=256){int j=j0+rot;if(j>=n4)j-=n4;if(j>=n4)j%=n4;const int r=j>>4,c4=j&15;const float4 v=*reinterpret_cast<const float4*>(P+r*PST+c4*4);atomicAdd(reinterpret_cast<float4*>(logits+(size_t)r*256+tile*64+c4*4),v);}}DEV void cl_arrive(){asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");}DEV void cl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");}__global__ void __launch_bounds__(160)post5_kernel(const float*__restrict__ logits,const float*__restrict__ bias,const int*__restrict__ ls,const bf16*__restrict__ p,const float*__restrict__ gpre,int*__restrict__ ids,int*__restrict__ lids,float*__restrict__ tw,bf16*__restrict__ x){__shared__ float red[4];__shared__ float part[1];const int t=blockIdx.y,w=threadIdx.x>>5,l=threadIdx.x&31;pdl_trigger();if(w<4){const int c=(blockIdx.x*128+threadIdx.x)*8;float v[8],gg[8];ld_f32x8(gpre+c,gg);pdl_wait();ld_bf16x8(p+(size_t)t*4096+c,v);float ss=0.f;
#pragma unroll
for(int i=0;i<8;++i)ss+=v[i]*v[i];ss=warp_sum(ss);if(l==0)red[w]=ss;asm volatile("bar.sync 1, 128;":::"memory");if(threadIdx.x==0)part[0]=red[0]+red[1]+red[2]+red[3];cl_arrive();cl_wait();cg::cluster_group cl=cg::this_cluster();float tot=0.f;
#pragma unroll
for(int r=0;r<4;++r)tot+=*cl.map_shared_rank(part,r);const float rr=rsqrtf(tot*(1.f/4096.f)+1e-5f);
#pragma unroll
for(int i=0;i<8;++i)v[i]*=rr*gg[i];st_bf16x8(x+(size_t)t*4096+c,v);cl_arrive();cl_wait();}else{cl_arrive();if(blockIdx.x==0){float bsv[8];
#pragma unroll
for(int i=0;i<8;++i)bsv[i]=bias[i*32+l];const int lsv=ls[0];pdl_wait();float sc[8],bs[8];
#pragma unroll
for(int i=0;i<8;++i){const float z=logits[(size_t)t*256+i*32+l]*0.1767766952966369f;sc[i]=rul_rcp(1.f+__expf(-z));bs[i]=sc[i]+bsv[i];}float wsum=0.f,myw=0.f;int myid=0;
#pragma unroll
for(int k=0;k<8;++k){float bv=-INFINITY;int bi=0x7fffffff;
#pragma unroll
for(int i=0;i<8;++i)if(bs[i]>bv){bv=bs[i];bi=i*32+l;}
#pragma unroll
for(int o=16;o;o>>=1){const float ov=__shfl_xor_sync(0xffffffffu,bv,o);const int oi=__shfl_xor_sync(0xffffffffu,bi,o);if(ov>bv||(ov==bv&&oi<bi)){bv=ov;bi=oi;}}float sv=0.f;
#pragma unroll
for(int i=0;i<8;++i)if((bi&31)==l&&i==(bi>>5)){sv=sc[i];bs[i]=-INFINITY;}sv=__shfl_sync(0xffffffffu,sv,bi&31);wsum+=sv;if(l==k){myid=bi;myw=sv;}}if(l<8){ids[t*8+l]=myid;lids[t*8+l]=(myid-lsv+512)&255;tw[t*8+l]=myw*rul_rcp(wsum+1e-15f);}}cl_wait();cl_arrive();cl_wait();}}__device__ __forceinline__ void rt_ce(u64&a,u64&b){const u64 x=a>b?a:b,y=a>b?b:a;a=x;b=y;}__device__ __forceinline__ void rt_sort8(u64(&k)[8]){rt_ce(k[0],k[1]);rt_ce(k[2],k[3]);rt_ce(k[4],k[5]);rt_ce(k[6],k[7]);rt_ce(k[0],k[2]);rt_ce(k[1],k[3]);rt_ce(k[4],k[6]);rt_ce(k[5],k[7]);rt_ce(k[1],k[2]);rt_ce(k[5],k[6]);rt_ce(k[0],k[4]);rt_ce(k[1],k[5]);rt_ce(k[2],k[6]);rt_ce(k[3],k[7]);rt_ce(k[2],k[4]);rt_ce(k[3],k[5]);rt_ce(k[1],k[2]);rt_ce(k[3],k[4]);rt_ce(k[5],k[6]);}__global__ void __launch_bounds__(128)route_kernel(const float*__restrict__ logits,const float*__restrict__ bias,const int*__restrict__ ls,int*__restrict__ ids,int*__restrict__ lids,float*__restrict__ tw,int T){const int l=threadIdx.x&31,t=blockIdx.x*4+(threadIdx.x>>5);pdl_trigger();__shared__ float s_b[256];__shared__ int s_ls;s_b[threadIdx.x]=bias[threadIdx.x];s_b[threadIdx.x+128]=bias[threadIdx.x+128];if(threadIdx.x==0)s_ls=ls[0];__syncthreads();pdl_wait();float bsv[8];
#pragma unroll
for(int i=0;i<8;++i)bsv[i]=s_b[l*8+i];const int lsv=s_ls;if(t>=T)return;float sc[8];unsigned ku[8];{const float4*lr=reinterpret_cast<const float4*>(logits+(size_t)t*256+l*8);const float4 za=lr[0],zb=lr[1];sc[0]=za.x;sc[1]=za.y;sc[2]=za.z;sc[3]=za.w;sc[4]=zb.x;sc[5]=zb.y;sc[6]=zb.z;sc[7]=zb.w;}
#pragma unroll
for(int i=0;i<8;++i){const float z=sc[i]*0.1767766952966369f;sc[i]=rul_rcp(1.f+__expf(-z));const unsigned u=__float_as_uint(sc[i]+bsv[i]);ku[i]=u^((u&0x80000000u)?0xffffffffu:0x80000000u);}u64 kk[8];
#pragma unroll
for(int i=0;i<8;++i)kk[i]=((u64)ku[i]<<32)|(unsigned)(7-i);rt_sort8(kk);float wsum=0.f,myw=0.f;int myid=0;
#pragma unroll 1
for(int k=0;k<8;++k){const unsigned hk=(unsigned)(kk[0]>>32);const int bi=7-(int)(unsigned)kk[0];const unsigned m=__reduce_max_sync(0xffffffffu,hk);const unsigned bal=__ballot_sync(0xffffffffu,hk==m);int wl;if(__popc(bal)==1)wl=__ffs(bal)-1;else wl=(int)(__reduce_min_sync(0xffffffffu,hk==m?(unsigned)(l*8+bi):256u)>>3);float bsc=sc[0];
#pragma unroll
for(int i=1;i<8;++i)if(bi==i)bsc=sc[i];const float sv=__shfl_sync(0xffffffffu,bsc,wl);const int w=__shfl_sync(0xffffffffu,l*8+bi,wl);wsum+=sv;if(l==k){myid=w;myw=sv;}if(l==wl){
#pragma unroll
for(int i=0;i<7;++i)kk[i]=kk[i+1];kk[7]=7ull;}}if(l<8){ids[t*8+l]=myid;lids[t*8+l]=(myid-lsv+512)&255;tw[t*8+l]=myw*rul_rcp(wsum+1e-15f);}}template<int CL>__global__ void __launch_bounds__(512/CL)prenorm_kernel(const bf16*__restrict__ p,const float*__restrict__ gpre,bf16*__restrict__ x){constexpr int NW=16/CL;__shared__ float red[NW];__shared__ float part[2];const int t=blockIdx.y,c=(blockIdx.x*(512/CL)+threadIdx.x)*8;pdl_trigger();float v[8],gg[8];ld_f32x8(gpre+c,gg);pdl_wait();ld_bf16x8(p+(size_t)t*4096+c,v);float ss=0.f;
#pragma unroll
for(int i=0;i<8;++i)ss+=v[i]*v[i];ss=cl_sum<CL,NW>(ss,red,part,0);const float r=rsqrtf(ss*(1.f/4096.f)+1e-5f);
#pragma unroll
for(int i=0;i<8;++i)v[i]*=r*gg[i];st_bf16x8(x+(size_t)t*4096+c,v);cl_done<CL>();}static cudaStream_t cur(){return at::cuda::getCurrentCUDAStream();}void dl_boundary1(torch::Tensor a,torch::Tensor s,torch::Tensor al,torch::Tensor be,torch::Tensor g,torch::Tensor s1,torch::Tensor h,torch::Tensor logits){const int T=a.size(0);auto args=std::make_tuple((const bf16*)a.data_ptr(),(const float*)s.data_ptr<float>(),(const float*)al.data_ptr<float>(),(const float*)be.data_ptr<float>(),(const float*)g.data_ptr<float>(),s1.data_ptr<float>(),(bf16*)h.data_ptr(),logits.data_ptr<float>());if(T<=32)std::apply([&](auto... x){launch_cl(boundary1_kernel<8>,8,dim3(8,T),128,x...);},args);else if(T<=128?(g_bnd_tma&3):(g_bnd_tma&12)){const int md=T<=128?(g_bnd_tma&3):(g_bnd_tma>>2);if(T<=128&&md==1)launch_bt<1,0>(T,(const bf16*)a.data_ptr(),s.data_ptr<float>(),al.data_ptr<float>(),be.data_ptr<float>(),g.data_ptr<float>(),s1.data_ptr<float>(),(bf16*)h.data_ptr(),logits.data_ptr<float>());else if(T>128&&md==1)launch_bt<2,0>(T,(const bf16*)a.data_ptr(),s.data_ptr<float>(),al.data_ptr<float>(),be.data_ptr<float>(),g.data_ptr<float>(),s1.data_ptr<float>(),(bf16*)h.data_ptr(),logits.data_ptr<float>());else if(T<=128)launch_bt<1,1>(T,(const bf16*)a.data_ptr(),s.data_ptr<float>(),al.data_ptr<float>(),be.data_ptr<float>(),g.data_ptr<float>(),s1.data_ptr<float>(),(bf16*)h.data_ptr(),logits.data_ptr<float>());else launch_bt<2,1>(T,(const bf16*)a.data_ptr(),s.data_ptr<float>(),al.data_ptr<float>(),be.data_ptr<float>(),g.data_ptr<float>(),s1.data_ptr<float>(),(bf16*)h.data_ptr(),logits.data_ptr<float>());}else launch_bn<0>(T,(const bf16*)a.data_ptr(),s.data_ptr<float>(),nullptr,al.data_ptr<float>(),be.data_ptr<float>(),g.data_ptr<float>(),s1.data_ptr<float>(),(bf16*)h.data_ptr(),logits.data_ptr<float>());}void dl_boundary2(torch::Tensor u,torch::Tensor s1,torch::Tensor g2,torch::Tensor al,torch::Tensor be,torch::Tensor g3,torch::Tensor s2,torch::Tensor out){const int T=s1.size(0);auto args=std::make_tuple((const bf16*)u.data_ptr(),(int)u.size(1),(const float*)s1.data_ptr<float>(),(const float*)g2.data_ptr<float>(),(const float*)al.data_ptr<float>(),(const float*)be.data_ptr<float>(),(const float*)g3.data_ptr<float>(),s2.data_ptr<float>(),(bf16*)out.data_ptr());if(T<=32)std::apply([&](auto... x){launch_cl(boundary2_kernel<8>,8,dim3(8,T),128,x...);},args);else{TORCH_CHECK(u.size(1)==HID,"dl_boundary2: T > 32 needs the full unpool width");launch_bn<1>(T,(const bf16*)u.data_ptr(),s1.data_ptr<float>(),g2.data_ptr<float>(),al.data_ptr<float>(),be.data_ptr<float>(),g3.data_ptr<float>(),s2.data_ptr<float>(),(bf16*)out.data_ptr(),nullptr);}}void dl_router_tc(torch::Tensor h,torch::Tensor W3,torch::Tensor logits){const int T=h.size(0);const bf16*hp=(const bf16*)h.data_ptr();const bf16*wp=(const bf16*)W3.data_ptr();float*lp=logits.data_ptr<float>();const int mt16=(T+15)/16;if(mt16<=1)router_tc_kernel<1,64><<<dim3(HID/64,1),256,0,cur()>>>(hp,wp,lp,T);else if(mt16<=2)router_tc_kernel<2,64><<<dim3(HID/64,1),256,0,cur()>>>(hp,wp,lp,T);else if(mt16<=4)router_tc_kernel<4,64><<<dim3(HID/64,1),256,0,cur()>>>(hp,wp,lp,T);else{const int mt=(mt16+3)/4;int kc=128;while(kc<64*mt&&kc<1024)kc<<=1;dim3 grid(HID/kc,mt);if(kc==128)router_tc_kernel<4,128><<<grid,256,0,cur()>>>(hp,wp,lp,T);else if(kc==256)router_tc_kernel<4,256><<<grid,256,0,cur()>>>(hp,wp,lp,T);else if(kc==512)router_tc_kernel<4,512><<<grid,256,0,cur()>>>(hp,wp,lp,T);else router_tc_kernel<4,1024><<<grid,256,0,cur()>>>(hp,wp,lp,T);}}template<int MT,int ACC>static void rt4_launch(const bf16*hp,const float*wp,float*lp,int T){
const int smem=4*64*MT*128+4*16384+64;
C10_CUDA_CHECK(cudaFuncSetAttribute(router_tc4_kernel<MT,ACC>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(128);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=smem;cfg.stream=cur();cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=g_pdl?1:0;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,router_tc4_kernel<MT,ACC>,hp,wp,lp,T));}void dl_router_tc4(torch::Tensor h,torch::Tensor Wp,torch::Tensor logits,int64_t acc){const int T=h.size(0);TORCH_CHECK(T>8&&T<=256&&(acc==1||acc==2),"dl_router_tc4: 8 < T <= 256, acc 1|2");const bf16*hp=(const bf16*)h.data_ptr();const float*wp=Wp.data_ptr<float>();float*lp=logits.data_ptr<float>();
if(T<=64){if(acc==1)rt4_launch<1,1>(hp,wp,lp,T);else rt4_launch<1,2>(hp,wp,lp,T);}
else if(T<=128){if(acc==1)rt4_launch<2,1>(hp,wp,lp,T);else rt4_launch<2,2>(hp,wp,lp,T);}
else{if(acc==1)rt4_launch<4,1>(hp,wp,lp,T);else rt4_launch<4,2>(hp,wp,lp,T);}
}void dl_router(torch::Tensor h,torch::Tensor W,torch::Tensor logits){const int T=h.size(0);const bf16*hp=(const bf16*)h.data_ptr();if(T<=8){constexpr int KC=512;dim3 grid(32,HID/KC);if(T<=1)router_small_kernel<1,KC><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);else if(T<=2)router_small_kernel<2,KC><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);else if(T<=4)router_small_kernel<4,KC><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);else router_small_kernel<8,KC><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);}else{const int tt=(T+63)/64;int sp=32/tt>1?32/tt:1;while(sp&(sp-1))sp&=sp-1;int kc=8192/sp;if(kc<256)kc=256;dim3 grid(4,tt,HID/kc);switch(kc){case 256:router_big_kernel<256><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);break;case 512:router_big_kernel<512><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);break;case 1024:router_big_kernel<1024><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);break;case 2048:router_big_kernel<2048><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);break;
case 4096:router_big_kernel<4096><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);break;
default:router_big_kernel<8192><<<grid,256,0,cur()>>>(hp,W.data_ptr<float>(),logits.data_ptr<float>(),T);break;}}}void dl_set_pdl(int64_t on){g_pdl=on?1:0;}void dl_route(torch::Tensor logits,torch::Tensor bias,torch::Tensor ls,torch::Tensor ids,torch::Tensor lids,torch::Tensor tw){const int T=logits.size(0);launch_cl(route_kernel,1,dim3((T+3)/4),128,(const float*)logits.data_ptr<float>(),(const float*)bias.data_ptr<float>(),(const int*)ls.data_ptr<int>(),ids.data_ptr<int>(),lids.data_ptr<int>(),tw.data_ptr<float>(),T);}void dl_prenorm(torch::Tensor p,torch::Tensor gpre,torch::Tensor x){const int T=p.size(0);if(T>=200)launch_cl(prenorm_kernel<1>,1,dim3(1,T),512,(const bf16*)p.data_ptr(),(const float*)gpre.data_ptr<float>(),(bf16*)x.data_ptr());else launch_cl(prenorm_kernel<4>,4,dim3(4,T),128,(const bf16*)p.data_ptr(),(const float*)gpre.data_ptr<float>(),(bf16*)x.data_ptr());}void dl_set_post_big(int64_t t){(void)t;}static int g_post5=0;void dl_set_post5(int64_t on){g_post5=on?1:0;}void dl_post(torch::Tensor logits,torch::Tensor bias,torch::Tensor ls,torch::Tensor p,torch::Tensor gpre,torch::Tensor ids,torch::Tensor lids,torch::Tensor tw,torch::Tensor x){launch_cl(post5_kernel,4,dim3(4,p.size(0)),160,(const float*)logits.data_ptr<float>(),(const float*)bias.data_ptr<float>(),(const int*)ls.data_ptr<int>(),(const bf16*)p.data_ptr(),(const float*)gpre.data_ptr<float>(),ids.data_ptr<int>(),lids.data_ptr<int>(),tw.data_ptr<float>(),(bf16*)x.data_ptr());}
""";DL_CPP_SRC=r"""
#include <torch/extension.h>
void dl_boundary1(torch::Tensor a,torch::Tensor s,torch::Tensor al,torch::Tensor be,torch::Tensor g,torch::Tensor s1,torch::Tensor h,torch::Tensor logits);void dl_boundary2(torch::Tensor u,torch::Tensor s1,torch::Tensor g2,torch::Tensor al,torch::Tensor be,torch::Tensor g3,torch::Tensor s2,torch::Tensor out);void dl_router(torch::Tensor h,torch::Tensor W,torch::Tensor logits);void dl_router_tc(torch::Tensor h,torch::Tensor W3,torch::Tensor logits);void dl_router_tc4(torch::Tensor h,torch::Tensor Wp,torch::Tensor logits,int64_t acc);void dl_set_pdl(int64_t on);void dl_set_bnd_tma(int64_t on);void dl_set_post_big(int64_t t);void dl_set_post5(int64_t on);void dl_route(torch::Tensor logits,torch::Tensor bias,torch::Tensor ls,torch::Tensor ids,torch::Tensor lids,torch::Tensor tw);void dl_prenorm(torch::Tensor p,torch::Tensor gpre,torch::Tensor x);void dl_post(torch::Tensor logits,torch::Tensor bias,torch::Tensor ls,torch::Tensor p,torch::Tensor gpre,torch::Tensor ids,torch::Tensor lids,torch::Tensor tw,torch::Tensor x);
""";_DL_EXT=None
def dl_ext():
 global _DL_EXT
 if _DL_EXT is None:
  major,minor=torch.cuda.get_device_capability();saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=f"{major}.{minor}"+("a"if major==9 else"")
  try:h=hashlib.sha1((DL_CUDA_SRC+DL_CPP_SRC).encode()).hexdigest()[:10];_DL_EXT=load_inline(name=f"dl_layer_{h}",cpp_sources=DL_CPP_SRC,cuda_sources=DL_CUDA_SRC,functions=["dl_set_bnd_tma","dl_boundary1","dl_boundary2","dl_router","dl_router_tc","dl_router_tc4","dl_set_pdl","dl_set_post_big","dl_set_post5","dl_route","dl_prenorm","dl_post"],extra_cuda_cflags=["-O3","-lineinfo"],verbose=False)
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _DL_EXT
import torch.nn.functional as F;from sgl_kernel.flash_attn import flash_attn_with_kvcache;moe_prepare,moe_kernel_fn,moe_ext=prepare,kernel_fn,_ext;MOE_PDL_ON=True;MOE_PDL=MOE_PDL_ON;MOE_PDL_TRIGGER=MOE_PDL_ON;MOE_DL_TUNE_ON=True
if"MOE_DL_TUNE"in globals():MOE_DL_TUNE=MOE_DL_TUNE_ON
L_HIDDEN=8192;L_UNPOOL_SLICE=1024;L_FP8=torch.float8_e4m3fn;PF_MODE=0;PF_POOL_MB=0;PF_CTAS=132;ROUTER_FFMA_ONLY=False;AD_POLICY={(1,False):True,(1,True):True,(8,False):"adsw",(8,True):True};AD_SHAPES={};AD_MODULE_SET={"ADSW_TS_CFG":22,"ADSW_EARLY":1}
for _k,_v in AD_MODULE_SET.items():
 if"ad_"+_k in globals():globals()["ad_"+_k]=_v
BP_MAXM={"qkv":32,"o":0,"pooler":32,"unpool":8};_L_HAS_BP="bp_proj"in globals();_L_HAS_DLF="dlf_front"in globals();DLF_PDL_ON=True
if _L_HAS_DLF:DLF_PDL=DLF_PDL_ON
DLF_MAXT=16;_L_HAS_DLFB="dlf_back"in globals();DLFB_MAXT=32;_L_HAS_D32="d32_front"in globals();D32_MINT,D32_MAXT=16,32
if _L_HAS_D32:D32_PDL=DLF_PDL_ON
_L_HAS_DLG="dlg_fp"in globals();DLG_MINT,DLG_MAXT=129,256;_L_HAS_BPB="bpb_proj"in globals();_L_HAS_BPC="bpc_proj"in globals();BPC_MAXM={"qkv":32,"unpool":32};BPC_POOL32_COR=False;BPC_L16=True
if BPC_L16 and"BPC_STAGES"in globals():BPC_TRIG=1;BPC_STAGES[(2304,8192,2)]=3;BPC_STAGES[(2304,8192,4)]=5;BPC_CFG[(2304,8192)][4]=("tma",6,4,2,1)
if _L_HAS_BPC and BPC_POOL32_COR and"BPC_SMEM_CAP"in globals():BPC_CFG[(4096,8192)][4]=("tma",4,2,2,1);BPC_SMEM_CAP[(4096,8192,4)]=120<<10
_L_HAS_BPB_PR="bpb_pooler_router"in globals();BPB_PR_MINT,BPB_PR_MAXT=33,256;BPB_PR_SPLIT=True;BP_PDL_EARLY_SET=None;BP_EARLY={}
if _L_HAS_BP and BP_PDL_EARLY_SET is not None:BP_PDL_EARLY=BP_PDL_EARLY_SET
BPB_UNPOOL_PDL=(33,256);BPB_O_PDL=(*range(33,65),128);BPB_QKV_PDL=(128,);BPB_UB2=(33,256);BPB_PR_PDL=True;BPB_T={};ROUTER_SIDE_MAXT=1<<30;ROUTER_TC2=True;ROUTER_BP_MINT=65;ROUTER_TC4_ACC=1;ROUTER_TC3_MINT=9;FA3_BATCH_Q=True;DL_PDL=True;SPLIT_POST_MINT=64;POST5=True;POST_BIG_MINT=200
class Weights(TypedDict):qkv_gate:torch.Tensor;o:torch.Tensor;attn_residual_gate:torch.Tensor;pre_ffn_norm:torch.Tensor;router:torch.Tensor;router_bias:torch.Tensor;pooler:torch.Tensor;pre_expert_norm:torch.Tensor;w13:torch.Tensor;w13_sf:torch.Tensor;w13_gs:torch.Tensor;w2:torch.Tensor;w2_sf:torch.Tensor;w2_gs:torch.Tensor;post_expert_norm:torch.Tensor;unpooler:torch.Tensor;post_ffn_norm:torch.Tensor;ffn_residual_gate:torch.Tensor;next_pre_attn_norm:torch.Tensor
def _l_residual_coefficients(gate):w=gate.float()/0.3;beta=torch.sigmoid(w);alpha=torch.sqrt(torch.clamp(torch.sigmoid(-w)*(1.0+beta),min=1e-3));return alpha.contiguous(),beta.contiguous()
def _l_gain(w):return(1.0+w.float()).contiguous()
def _l_router_split3(w):
 w=w.float().contiguous();hi=w.to(torch.bfloat16);r1=w-hi.float();mid=r1.to(torch.bfloat16);r2=r1-mid.float();lo=r2.to(torch.bfloat16);exact=bool(((hi.double()+mid.double()+lo.double())==w.double()).all())
 if not exact:return None
 return torch.stack([hi,mid,lo]).contiguous()
def _l_router_pack(w3):
 if w3 is None:return None
 dev=w3.device;v=w3.view(3,256,128,8,8).permute(2,0,1,3,4);e=torch.arange(256,device=dev);src=torch.arange(8,device=dev)[None,:]^(e[:,None]&7);out=torch.gather(v,3,src.view(1,1,256,8,1).expand(128,3,256,8,8)).contiguous();return out
def _l_router_pack_f32(w):
 w=w.float().contiguous();mask=-65536;hi=(w.view(torch.int32)&mask).view(torch.float32);r=w-hi;mid=(r.view(torch.int32)&mask).view(torch.float32);lo=r-mid;ok=bool(((hi.double()+mid.double()+lo.double())==w.double()).all());ok&=bool(((lo.view(torch.int32)&0xffff)==0).all());tiny=2.0**-126
 for part in(hi,mid,lo):ok&=bool(((part==0)|(part.abs()>=tiny)).all())
 if not ok:return None
 v=w.view(4,2,4,8,128,4,2,4,2);return v.permute(0,4,1,5,2,3,7,6,8).contiguous()
def _l_proj(x,state,name):
 t=x.shape[0];pwc=state.get("bpc_"+name)
 if pwc is not None and t<=BPC_MAXM.get(name,0):return bpc_proj(x,pwc,L_UNPOOL_SLICE if(name=="unpool"and t<=8)else None)
 if name=="qkv"and t in BPB_QKV_PDL and state.get("bpb_qkv_dl")is not None:return bpb_proj(x,state["bpb_qkv_dl"],None,pdl=True,dl=True)
 if name=="o"and t in BPB_O_PDL and state.get("bpb_o_dl")is not None:return bpb_proj(x,state["bpb_o_dl"],None,pdl=True,dl=True)
 if name=="unpool"and BPB_UNPOOL_PDL[0]<=t<=BPB_UNPOOL_PDL[1]and state.get("bpb_unpool_dl")is not None:return bpb_proj(x,state["bpb_unpool_dl"],None,pdl=True,dl=True)
 pwb=state.get("bpb_"+name)
 if pwb is not None and t in BPB_T.get(name,()):return bpb_proj(x,pwb,L_UNPOOL_SLICE if(name=="unpool"and t<=8)else None)
 pw=state.get("bp_"+name)
 if pw is not None and t<=BP_MAXM[name]:return bp_proj(x,pw,L_UNPOOL_SLICE if(name=="unpool"and t<=8)else None)
 if name=="unpool":return F.linear(x,state["unpool_slice"]if t<=8 else state["unpooler"])
 return F.linear(x,state["qkv_gate"if name=="qkv"else name])
def _l_use_ad(cfg):
 if cfg["head_dim"]!=64 or cfg["num_q_heads"]!=8*cfg["num_kv_heads"]or cfg["q_len"]not in(1,8):return False
 pol=AD_SHAPES.get((bool(cfg["window"]),cfg["q_len"],cfg["batch"]),AD_POLICY.get((cfg["q_len"],not cfg["window"]),False))
 if pol=="adsw":f=globals().get("ad_adsw_prefer");return bool(f(cfg["batch"],cfg["q_len"]))if callable(f)else False
 return bool(pol)
def prepare(weights):
 build_all();device=weights["qkv_gate"].device;al1,be1=_l_residual_coefficients(weights["attn_residual_gate"]);al2,be2=_l_residual_coefficients(weights["ffn_residual_gate"]);inv_freq=1.0/(500_000.0**(torch.arange(0,64,2,device=device).float()/64));moe_state=moe_prepare({"w13":weights["w13"],"w13_sf":weights["w13_sf"],"w13_gs":weights["w13_gs"],"w2":weights["w2"],"w2_sf":weights["w2_sf"],"w2_gs":weights["w2_gs"],"post_norm_w":weights["post_expert_norm"],});state={"qkv_gate":weights["qkv_gate"].contiguous(),"o":weights["o"].contiguous(),"pooler":weights["pooler"].contiguous(),"unpooler":weights["unpooler"].contiguous(),"unpool_slice":weights["unpooler"][:L_UNPOOL_SLICE].contiguous(),"router":weights["router"].float().contiguous(),"router3":_l_router_split3(weights["router"]),"router_bias":weights["router_bias"].float().contiguous(),"al1":al1,"be1":be1,"g1":_l_gain(weights["pre_ffn_norm"]),"gpre":_l_gain(weights["pre_expert_norm"]),"g2":_l_gain(weights["post_ffn_norm"]),"al2":al2,"be2":be2,"g3":_l_gain(weights["next_pre_attn_norm"]),"inv_freq":inv_freq.contiguous(),"moe":moe_state,"side_stream":torch.cuda.Stream(device),};state["router3p"]=_l_try(_l_router_pack,state["router3"])
 if _L_HAS_BP and ROUTER_BP_MINT<=256 and hasattr(_BP_EXT,"bp_rtc"):state["bp_router"]=bp_pack(weights["router"].float().contiguous())
 if _L_HAS_BPC:
  for name,w in(("qkv","qkv_gate"),("o","o"),("pooler","pooler"),("unpool","unpooler")):
   if BPC_MAXM.get(name,0)>0:state["bpc_"+name]=_l_try(bpc_pack,weights[w])
 if _L_HAS_BPB and BPB_QKV_PDL:state["bpb_qkv_dl"]=_l_try(bpb_pack,weights["qkv_gate"])
 if _L_HAS_BPB and BPB_UNPOOL_PDL[1]>0:state["bpb_unpool_dl"]=_l_try(bpb_pack,weights["unpooler"])
 if _L_HAS_BPB and BPB_O_PDL:state["bpb_o_dl"]=_l_try(bpb_pack,weights["o"])
 if _L_HAS_BPB_PR and BPB_PR_MINT<=BPB_PR_MAXT:
  state["bpb_pr_pool"]=_l_try(bpb_pack,weights["pooler"]);state["bpb_pr"]=_l_try(bpb_pack_router,weights["router"])
  if state["bpb_pr_pool"]is None or state["bpb_pr"]is None:state["bpb_pr_pool"]=state["bpb_pr"]=None
 if _L_HAS_BPB:
  for name,w in(("qkv","qkv_gate"),("o","o"),("pooler","pooler"),("unpool","unpooler")):
   if BPB_T.get(name):state["bpb_"+name]=_l_try(bpb_pack,weights[w])
 if _L_HAS_DLFB and DLFB_MAXT>0:state["dlfb"]=_l_try(dlf_pack_back,weights["unpooler"],state["g2"],al2,be2,state["g3"])
 if _L_HAS_DLF and DLF_MAXT>0:state["dlf"]=_l_try(dlf_pack,weights["o"],weights["pooler"],weights["router"],weights["router_bias"],al1,be1,state["g1"],state["gpre"])
 if _L_HAS_DLG and DLG_MAXT>=DLG_MINT:state["dlg"]=dlg_pack_fp(weights["o"],weights["pooler"],al1,be1,state["g1"],weights["router"],weights["router_bias"],state["gpre"])
 if _L_HAS_D32 and D32_MAXT>D32_MINT:state["d32"]=_l_try(d32_pack,weights["o"],weights["pooler"],weights["router"],weights["router_bias"],al1,be1,state["g1"],state["gpre"])
 state["router_wp"]=_l_try(_l_router_pack_f32,weights["router"])
 if _L_HAS_BP:
  for name,w in(("qkv","qkv_gate"),("o","o"),("pooler","pooler"),("unpool","unpooler")):
   if BP_MAXM[name]>0:state["bp_"+name]=bp_pack(weights[w])
 torch.cuda.synchronize();return state
def _l_moe_cfg(t):return{"bs":t,"d_hidden":4096,"d_expert":4096,"n_experts":256,"local_start":0,"local_count":32,"top_k":8,"sharding":"ep8"}
def _l_attn_fa3(data,qkv,state,cfg):
 batch,length,tokens=cfg["batch"],cfg["q_len"],cfg["tokens"];hq,hkv,d=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"];dev=qkv.device;x=qkv.reshape(tokens,-1).float();q=x[:,:hq*d].reshape(tokens,hq,d);k=x[:,hq*d:(hq+hkv)*d].reshape(tokens,hkv,d);v=x[:,(hq+hkv)*d:(hq+2*hkv)*d];gate=x[:,(hq+2*hkv)*d:(2*hq+2*hkv)*d];q=q*torch.rsqrt(q.pow(2).mean(-1,keepdim=True)+1e-5);k=k*torch.rsqrt(k.pow(2).mean(-1,keepdim=True)+1e-5)
 if cfg["rope_theta"]:ang=data["positions"].reshape(-1).float()[:,None]*(1.0/(cfg["rope_theta"]**(torch.arange(0,d,2,device=dev).float()/d)));c,s=ang.cos()[:,None,:],ang.sin()[:,None,:];q=torch.stack([q[...,0::2]*c-q[...,1::2]*s,q[...,0::2]*s+q[...,1::2]*c],-1).flatten(-2);k=torch.stack([k[...,0::2]*c-k[...,1::2]*s,k[...,0::2]*s+k[...,1::2]*c],-1).flatten(-2)
 k_cache,v_cache=data["k_cache"],data["v_cache"];loc=data["cache_loc"].reshape(-1).long();k_cache.view(torch.uint8).view(-1,hkv*d)[loc]=(k.reshape(tokens,hkv*d)/data["k_scale"]).to(L_FP8).view(torch.uint8);v_cache.view(torch.uint8).view(-1,hkv*d)[loc]=(v/data["v_scale"]).to(L_FP8).view(torch.uint8);window=cfg["window"];descale={}
 if cfg["kv_scale"]!=1.0:descale=dict(k_descale=data["k_scale"].reshape(1,1).expand(batch,hkv),v_descale=data["v_scale"].reshape(1,1).expand(batch,hkv))
 out=flash_attn_with_kvcache(q=q.to(L_FP8).view(batch,length,hq,d),k_cache=k_cache,v_cache=v_cache,page_table=data["page_table"],cache_seqlens=data["cache_seqlens"],softmax_scale=cfg["sm_scale"]*cfg["qk_scale_factor"],causal=True,window_size=(window-1,0)if window else(-1,-1),scheduler_metadata=data["scheduler_metadata"],**descale)
 if isinstance(out,tuple):out=out[0]
 o=out.reshape(tokens,hq,d).float();o=o*torch.rsqrt(o.pow(2).mean(-1,keepdim=True)+1e-5);return(o.reshape(tokens,hq*d)*torch.sigmoid(gate)).to(torch.bfloat16)
def kernel_fn(data,state):
 ext=dl_ext();ext.dl_set_pdl(1 if DL_PDL else 0);ext.dl_set_post_big(POST_BIG_MINT);ext.dl_set_post5(1 if POST5 else 0);cfg=data["config"];tokens=cfg["tokens"];dev=data["stream"].device;main_stream,side=torch.cuda.current_stream(),state["side_stream"];qkv=_l_proj(data["attn_input"],state,"qkv");pf=PF_MODE==1 or(PF_MODE==2 and cfg["window"])
 if pf:
  side.wait_stream(main_stream)
  with torch.cuda.stream(side):r=state["router3"]if tokens>8 and state["router3"]is not None else state["router"];ext.dl_prefetch([state["o"],r,state["pooler"]],[-1,-1,PF_POOL_MB<<20],PF_CTAS)
 gb=None
 if _l_use_ad(cfg):og=ad_attention(data,qkv,cfg)
 else:og=_l_attn_fa3(data,qkv,state,cfg)
 if _L_HAS_D32 and D32_MINT<tokens<=D32_MAXT and state.get("d32")is not None:s1,ids,lids,tw,x=d32_front(og,data["stream"],data["local_start"],state["d32"])
 elif state.get("dlg")is not None and DLG_MINT<=tokens<=DLG_MAXT:s1,ids,lids,tw,x=dlg_fp(og,data["stream"],data["local_start"],state["dlg"])
 elif _L_HAS_DLF and tokens<=DLF_MAXT and state.get("dlf")is not None:s1,ids,lids,tw,x=dlf_front(og,data["stream"],data["local_start"],state["dlf"])
 else:s1,ids,lids,tw,x,gb=_l_front(og,data,state,ext,tokens,dev)
 y=moe_kernel_fn({"hidden_states":x,"topk_ids":lids,"topk_weights":tw,"config":{**_l_moe_cfg(tokens),"q":cfg["q_len"]}},state["moe"])
 if _L_HAS_DLFB and tokens<=DLFB_MAXT and state.get("dlfb")is not None:hidden,s2=dlf_back(y,s1,state["dlfb"]);return hidden,s2,ids
 if gb is not None and BPB_UB2[0]<=tokens<=BPB_UB2[1]and state.get("bpb_unpool_dl")is not None:hidden,s2=bpb_unpool_b2(y,state["bpb_unpool_dl"],s1,state["g2"],state["al2"],state["be2"],state["g3"],gb);return hidden,s2,ids
 u=_l_proj(y,state,"unpool");hidden=torch.empty((tokens,L_HIDDEN),dtype=torch.bfloat16,device=dev);s2=torch.empty((tokens,L_HIDDEN),dtype=torch.float32,device=dev);ext.dl_boundary2(u,s1,state["g2"],state["al2"],state["be2"],state["g3"],s2,hidden);return hidden,s2,ids
BND_TMA=2
def _l_front(og,data,state,ext,tokens,dev):
 main_stream,side=torch.cuda.current_stream(),state["side_stream"];a=_l_proj(og,state,"o");s1=torch.empty((tokens,L_HIDDEN),dtype=torch.float32,device=dev);h=_mem_h(state,tokens,dev);logits=torch.empty((tokens,256),dtype=torch.float32,device=dev);ext.dl_set_bnd_tma(int(BND_TMA));ext.dl_boundary1(a,data["stream"],state["al1"],state["be1"],state["g1"],s1,h,logits)
 if state.get("bpb_pr")is not None and BPB_PR_MINT<=tokens<=BPB_PR_MAXT:
  if BPB_PR_PDL:p,lg=bpb_pooler_router(h,state["bpb_pr_pool"],state["bpb_pr"],pdl=True)
  else:p,lg=bpb_pooler_router(h,state["bpb_pr_pool"],state["bpb_pr"])
  ids=torch.empty((tokens,8),dtype=torch.int32,device=dev);lids=torch.empty((tokens,8),dtype=torch.int32,device=dev);tw=torch.empty((tokens,8),dtype=torch.float32,device=dev);x=h.view(-1)[:tokens*4096].view(tokens,4096)
  if BPB_PR_SPLIT:
   main_s,side_s=torch.cuda.current_stream(),state["side_stream"];side_s.wait_stream(main_s)
   with torch.cuda.stream(side_s):ext.dl_route(lg,state["router_bias"],data["local_start"],ids,lids,tw)
   ext.dl_prenorm(p,state["gpre"],x);main_s.wait_stream(side_s)
  else:ext.dl_post(lg,state["router_bias"],data["local_start"],p,state["gpre"],ids,lids,tw,x)
  return s1,ids,lids,tw,x,(logits if tokens>32 else None)
 on_side=tokens<=ROUTER_SIDE_MAXT;split=on_side and tokens>=SPLIT_POST_MINT;ids=torch.empty((tokens,8),dtype=torch.int32,device=dev);lids=torch.empty((tokens,8),dtype=torch.int32,device=dev);tw=torch.empty((tokens,8),dtype=torch.float32,device=dev);x=torch.empty((tokens,4096),dtype=torch.bfloat16,device=dev)
 if on_side:side.wait_stream(main_stream)
 with torch.cuda.stream(side if on_side else main_stream):
  if state.get("bp_router")is not None and ROUTER_BP_MINT<=tokens<=256:logits=bp_proj(h,state["bp_router"])
  elif(tokens>8 and not ROUTER_FFMA_ONLY and ROUTER_TC3_MINT<=tokens and ROUTER_TC4_ACC>0 and state.get("router_wp")is not None):
   c=-(-tokens//-(-tokens//256))
   for i in range(0,tokens,c):ext.dl_router_tc4(h[i:i+c],state["router_wp"],logits[i:i+c],ROUTER_TC4_ACC)
  elif tokens>256 and not ROUTER_FFMA_ONLY and state["router3"]is not None:ext.dl_router_tc(h,state["router3"],logits)
  else:ext.dl_router(h,state["router"],logits)
  if split:ext.dl_route(logits,state["router_bias"],data["local_start"],ids,lids,tw)
 p=_l_proj(h,state,"pooler")
 if split:ext.dl_prenorm(p,state["gpre"],x);main_stream.wait_stream(side);return s1,ids,lids,tw,x,None
 if on_side:main_stream.wait_stream(side)
 ext.dl_post(logits,state["router_bias"],data["local_start"],p,state["gpre"],ids,lids,tw,x);return s1,ids,lids,tw,x,None
import hashlib as _pjr_hashlib;import os as _pjr_os;import torch as _pjr_torch;from torch.utils.cpp_extension import load_inline as _pjr_load_inline;_PJR_CPP=r"""
#include <torch/extension.h>
std::vector<torch::Tensor>pjr_run(torch::Tensor x,torch::Tensor wp,torch::Tensor scale,torch::Tensor slots,torch::Tensor flags,torch::Tensor esc,torch::Tensor eofs,int64_t n,int64_t k,int64_t S,int64_t ns,torch::Tensor rw,torch::Tensor rws,torch::Tensor rcnt,int64_t rS,int64_t pdl,int64_t trig);
"""
def _pjr_wgmma_src():dregs=", ".join(f"%{i}"for i in range(64));cons=", ".join(f'"+f"(d[{i}])'for i in range(64));return("DEV void pjr_wgmmaRS128(float* d, const uint32_t* a, uint64_t db) {\n"f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %69, 0;\\n"\n'f'      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{dregs}}}, {{%64, %65, %66, %67}}, %68, p, 1, 1, 0;\\n}}\\n"\n'f'      : {cons}\n''      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));\n}\n'"DEV void pjr_wgmmaSS128(float* d, uint64_t da, uint64_t db, uint32_t sc) {\n"f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\n"\n'f'      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{dregs}}}, %64, %65, p, 1, 1, 0, 0;\\n}}\\n"\n'f'      : {cons}\n''      : "l"(da), "l"(db), "r"(sc));\n}')
_PJR_CUDA=r"""@DEFS@
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <utility>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
template<class F,int... J>DEV void ppa_unroll(F&&f,std::integer_sequence<int,J...>){(f(std::integral_constant<int,J>{}),...);}DEV uint32_t pjr_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV void pjr_mbar_init(uint32_t bar,int cnt){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(cnt));}DEV void pjr_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}DEV bool pjr_try(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV void pjr_wait(uint32_t bar,uint32_t par){while(!pjr_try(bar,par)){}}DEV void pjr_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}DEV void pjr_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>DEV void pjr_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}DEV uint64_t pjr_desc(uint32_t saddr){return((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}
@WGMMA@
DEV void pjr_cpw(uint32_t d,const void*g,uint32_t n,uint32_t b,uint64_t pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(d),"l"(g),"r"(n),"r"(b),"l"(pol):"memory");}DEV void pjr_cpx(uint32_t d,const CUtensorMap*m,int c0,int c1,uint32_t b){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(d),"l"(m),"r"(c0),"r"(c1),"r"(b):"memory");}DEV uint4 pjr_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a):"memory");return v;}DEV float4 pjr_lds4f(uint32_t a){float4 v;asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(a):"memory");return v;}DEV void pjr_sts(uint32_t a,float v){asm volatile("st.shared.f32 [%0], %1;"::"r"(a),"f"(v):"memory");}DEV uint32_t pjr_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(sel));return r;}DEV uint32_t pjr_fixb(uint32_t v,uint32_t c38){uint32_t r;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(r):"r"(v),"n"(0x87878787),"r"(c38));return r;}DEV void pjr_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");}DEV void pjr_pin(uint32_t(&a)[4][4]){
#pragma unroll
for(int f=0;f<4;++f)asm volatile("":"+r"(a[f][0]),"+r"(a[f][1]),"+r"(a[f][2]),"+r"(a[f][3]));}DEV uint32_t pjr_pack2(float a,float b){bf162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&h);}DEV void pjr_st_out4(bf16*o,float4 v){asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(o),"r"(pjr_pack2(v.x,v.y)),"r"(pjr_pack2(v.z,v.w)):"memory");}constexpr int PJR_WB=12288;constexpr int PJR_XS=16384;constexpr int PJR_SB=PJR_XS+PJR_WB;struct PjrParams{const uint8_t*wp;const float*scale;float*slots;unsigned*flags;const uint32_t*esc;const int*eofs;bf16*out;int m,n,k,nkb,S,xb;u64*tr;int np,rS,pdl,trig;const uint8_t*rw;float*rws;int*rcnt;float*rout;};DEV int pjr_first(int o,int S){return(o*16)/S;}
#ifndef PJR_BXQ
#define PJR_BXQ 1
#endif
template<int S_,int CL_>__host__ __device__ constexpr bool pjr_bx(){return PJR_BXQ&&S_==3&&CL_==1;}DEV float2 pjr_unbf2(uint32_t v){return make_float2(__uint_as_float(v<<16),__uint_as_float(v&0xffff0000u));}template<int S_,int SP,int PPP>DEV void pjr_own_adds(float(&d)[64],uint32_t base,uint32_t rbuf,int tid){constexpr int F0=(SP*16)/S_,NCH=((SP+1)*16)/S_-F0;float4 u[S_-1][NCH];constexpr bool BX=PJR_BXQ&&S_==3&&PPP<0;
#pragma unroll
for(int pp=0;pp<S_-1;++pp)
#pragma unroll
for(int q=0;q<NCH;++q){if constexpr(BX){uint32_t w0,w1;asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];":"=r"(w0),"=r"(w1):"r"(base+(pp*NCH+q)*2048+tid*8));const float2 a01=pjr_unbf2(w0),a23=pjr_unbf2(w1);u[pp][q]=make_float4(a01.x,a01.y,a23.x,a23.y);}else{const uint32_t a=pp==PPP?rbuf+q*4096+tid*16:base+(pp*NCH+q)*4096+tid*16;asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(u[pp][q].x),"=f"(u[pp][q].y),"=f"(u[pp][q].z),"=f"(u[pp][q].w):"r"(a));}}
#pragma unroll
for(int pp=0;pp<S_-1;++pp)
#pragma unroll
for(int q=0;q<NCH;++q){d[4*(F0+q)]+=u[pp][q].x;d[4*(F0+q)+1]+=u[pp][q].y;d[4*(F0+q)+2]+=u[pp][q].z;d[4*(F0+q)+3]+=u[pp][q].w;}}template<int S_,int SP,bool PR>DEV void pjr_own_adds_p(float(&d)[64],uint32_t base,uint32_t rbuf,int tid){constexpr int O=SP^1,PPP=PR?O-(O>SP):-1;pjr_own_adds<S_,SP,PPP>(d,base,rbuf,tid);}template<int S_,bool PR>DEV void pjr_own_adds_sw(float(&d)[64],uint32_t base,uint32_t rbuf,int tid,int sp){switch(sp){
    case 0: pjr_own_adds_p<S_, 0, PR>(d, base, rbuf, tid); break;
    case 1: if constexpr (S_ > 1) pjr_own_adds_p<S_, 1 % S_, PR>(d, base, rbuf, tid); break;
    case 2: if constexpr (S_ > 2) pjr_own_adds_p<S_, 2 % S_, PR>(d, base, rbuf, tid); break;
    case 3: if constexpr (S_ > 3) pjr_own_adds_p<S_, 3 % S_, PR>(d, base, rbuf, tid); break;
    case 4: if constexpr (S_ > 4) pjr_own_adds_p<S_, 4 % S_, false>(d, base, rbuf, tid); break;
    case 5: if constexpr (S_ > 5) pjr_own_adds_p<S_, 5 % S_, false>(d, base, rbuf, tid); break;
    case 6: if constexpr (S_ > 6) pjr_own_adds_p<S_, 6 % S_, false>(d, base, rbuf, tid); break;
    default: break;
}}
template<int NS>
DEV void pjr_router(const CUtensorMap&xmap,const PjrParams&p,uint32_t base,uint32_t full0,uint32_t empty0){
constexpr int RT=128,RNA=64,RSB=65536,RST=(NS*PJR_SB)/RSB,WB=16384,NPL=2,RS=132,R=128;static_assert(RST>=2,"router ring");const int tid=threadIdx.x,warp=tid>>5;const int rb=blockIdx.x-p.np;const int rq=rb/p.rS,rsp=rb-rq*p.rS;const int rtt=rq;const int rkb0=rsp*p.nkb/p.rS,rnu=(rsp+1)*p.nkb/p.rS-rkb0;const uint8_t*const rsrc=p.rw+((size_t)rtt*p.nkb+rkb0)*NPL*WB;if(tid==256){asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");for(int s=0;s<RST;++s){pjr_mbar_init(full0+8*s,1);pjr_mbar_init(empty0+8*s,2);}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncthreads();if(warp>=8){asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n":::"memory");if(tid==256){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));const int npw=rnu<RST?rnu:RST;for(int i=0;i<npw;++i){pjr_expect_tx(full0+8*i,NPL*WB+p.xb);pjr_cpw(base+i*RSB,rsrc+(size_t)i*NPL*WB,NPL*WB,full0+8*i,pol);}if(p.pdl==1)asm volatile("griddepcontrol.wait;":::"memory");for(int i=0;i<rnu;++i){const int st=i%RST;if(i>=RST)pjr_wait(empty0+8*st,((i/RST)&1)^1);const uint32_t fb=full0+8*st,sw=base+st*RSB;pjr_cpx(sw+NPL*WB,&xmap,(rkb0+i)*64,0,fb);if(i>=npw){pjr_expect_tx(fb,NPL*WB+p.xb);pjr_cpw(sw,rsrc+(size_t)i*NPL*WB,NPL*WB,fb,pol);}}if(p.pdl)asm volatile("griddepcontrol.launch_dependents;":::"memory");}return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n":::"memory");const int g=warp>>2;const int t=tid&127,w=t>>5,l=t&31;const int ct=tid;const uint32_t lead=(t==0);float run[RNA],ta[RNA],tb[RNA];
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=ta[j]=tb[j]=0.f;for(int i=0;i<rnu;++i){const int st=i%RST;pjr_wait(full0+8*st,(i/RST)&1);const uint32_t s0=base+st*RSB;const uint64_t d0=pjr_desc(s0+g*8192);const uint64_t dx=pjr_desc(s0+NPL*WB);
#define PJR_R3(acc_, kk_)                                                       \
pjr_wg_fence();                                                             \
pjr_wgmmaSS128(acc_, d0 + (kk_) * 2, dx + (kk_) * 2, 0);                    \
pjr_wgmmaSS128(acc_, d0 + (WB >> 4) + (kk_) * 2, dx + (kk_) * 2, 1);        \
pjr_wg_commit();
PJR_R3(ta,0)pjr_wg_wait<0>();PJR_R3(tb,1)
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],ta[j]);pjr_wg_wait<0>();PJR_R3(ta,2)
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],tb[j]);pjr_wg_wait<0>();PJR_R3(tb,3)
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],ta[j]);pjr_wg_wait<0>();
#pragma unroll
for(int j=0;j<RNA;++j)run[j]=__fadd_rn(run[j],tb[j]);
#undef PJR_R3
asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"::"r"(empty0+8*st),"r"(lead):"memory");}asm volatile("bar.sync 1, 256;":::"memory");{const uint32_t a0=base+4*(2*(l&3)*RS+g*64+16*w+(l>>2));
#pragma unroll
for(int j=0;j<RT/8;++j)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int e=0;e<2;++e)pjr_sts(a0+4*((8*j+e)*RS+8*h),run[4*j+2*h+e]);}asm volatile("bar.sync 1, 256;":::"memory");constexpr int RQ=R/4;const int mt=p.m<RT?p.m:RT;const int ne=mt*RQ;float*const ob=p.rout+rtt*R;__shared__ int s_ticket;if(ct==0)s_ticket=atomicAdd(p.rcnt+rq,1);asm volatile("bar.sync 1, 256;":::"memory");const int rid=rtt*2;const int rpar=*(volatile int*)(p.rcnt+1024+rid);float*const wsb=p.rws+(size_t)rpar*65536+rtt*R;const int tkt=s_ticket;if(tkt<p.rS-1){for(int e=ct;e<ne;e+=256){const int tok=e/RQ,rq4=e%RQ;const float4 v=pjr_lds4f(base+4*(tok*RS+4*rq4));asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(wsb+tok*256+4*rq4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");}__threadfence();asm volatile("bar.sync 1, 256;":::"memory");if(ct==0)atomicAdd(p.rcnt+512+rq,1);float*const ws1=p.rws+(size_t)(rpar^1)*65536+rtt*R;const int t0=tkt*RT/(p.rS-1),t1=(tkt+1)*RT/(p.rS-1);for(int e=t0*RQ+ct;e<t1*RQ;e+=256){const int tok=e/RQ,rq4=e%RQ;asm volatile("st.global.v4.f32 [%0], {%1, %1, %1, %1};"::"l"(ws1+tok*256+4*rq4),"f"(0.f):"memory");}}else{if(ct==0){int d;do{asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(d):"l"(p.rcnt+512+rq):"memory");}while(d<p.rS-1);}asm volatile("bar.sync 1, 256;":::"memory");constexpr int NB=8;for(int e0=ct;e0<ne;e0+=256*NB){float4 u[NB];
#pragma unroll
for(int b=0;b<NB;++b){const int e=e0+256*b;if(e<ne){const int tok=e/RQ,rq4=e%RQ;asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(u[b].x),"=f"(u[b].y),"=f"(u[b].z),"=f"(u[b].w):"l"(wsb+tok*256+4*rq4));}}
#pragma unroll
for(int b=0;b<NB;++b){const int e=e0+256*b;if(e<ne){const int tok=e/RQ,rq4=e%RQ;float4 v=pjr_lds4f(base+4*(tok*RS+4*rq4));v.x=__fadd_rn(v.x,u[b].x);v.y=__fadd_rn(v.y,u[b].y);v.z=__fadd_rn(v.z,u[b].z);v.w=__fadd_rn(v.w,u[b].w);asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(ob+tok*256+4*rq4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");}}}if(ct==0){p.rcnt[rq]=0;p.rcnt[512+rq]=0;p.rcnt[1024+rid]=rpar^1;}}}
#define PPA_NTH 384
template<int NS,int CL,int SS>
__global__ void __launch_bounds__(PPA_NTH,1)pjr_kernel(const __grid_constant__ CUtensorMap xmap,const PjrParams p){constexpr int RS=132;extern __shared__ __align__(1024)uint8_t pjr_dsm[];__shared__ __align__(8)uint64_t bars[2*NS+4];const uint32_t base=(pjr_smem(pjr_dsm)+1023u)&~1023u;const uint32_t full0=pjr_smem(bars),empty0=full0+8*NS,pbar=empty0+8*NS,rdy=pbar+8;
if((int)blockIdx.x>=p.np){pjr_router<NS>(xmap,p,base,full0,empty0);return;}
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;constexpr int S=SS;const int tile=blockIdx.x/S,sp=blockIdx.x-tile*S;const int kb0=(sp*p.nkb)/S,nu=((sp+1)*p.nkb)/S-kb0;const int f0=pjr_first(sp,S),nch=pjr_first(sp+1,S)-f0,ntok=8*nch,tok0=8*f0;const uint8_t*src=p.wp+((size_t)tile*p.nkb+kb0)*PJR_WB;constexpr uint32_t ESENT4=2047u<<21;uint4 e4=make_uint4(ESENT4,ESENT4,ESENT4,ESENT4);if(tid<256)e4=__ldg(reinterpret_cast<const uint4*>(p.esc)+(size_t)blockIdx.x*256+tid);uint64_t pol=0;
#define PPA_ISSUE(i_) { pjr_expect_tx(full0 + 8 * (i_), PJR_WB + p.xb); \
pjr_cpx(base + (i_) * PJR_SB, &xmap, (kb0 + (i_)) * 64, 0, full0 + 8 * (i_)); \
pjr_cpw(base + (i_) * PJR_SB + PJR_XS, src + (size_t)(i_) * PJR_WB, PJR_WB, full0 + 8 * (i_), pol); }
if(warp==8){asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pol));if(lane==0){asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");for(int s=0;s<NS;++s)pjr_mbar_init(full0+8*s,1);for(int s=0;s<NS;++s)pjr_mbar_init(empty0+8*s,256);pjr_mbar_init(pbar,1);pjr_mbar_init(rdy,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncwarp();asm volatile("bar.arrive 2, %0;"::"n"(PPA_NTH):"memory");if(lane==0){const int n0=nu<NS?nu:NS;if(p.pdl){for(int i=0;i<n0;++i){pjr_expect_tx(full0+8*i,PJR_WB+p.xb);pjr_cpw(base+i*PJR_SB+PJR_XS,src+(size_t)i*PJR_WB,PJR_WB,full0+8*i,pol);}if(p.pdl==1)asm volatile("griddepcontrol.wait;":::"memory");for(int i=0;i<n0;++i)pjr_cpx(base+i*PJR_SB,&xmap,(kb0+i)*64,0,full0+8*i);}else{for(int i=0;i<n0;++i)PPA_ISSUE(i)}}__syncwarp();}else{asm volatile("bar.sync 2, %0;"::"n"(PPA_NTH):"memory");}if(warp>=10)return;const float4 sc4=__ldg(reinterpret_cast<const float4*>(p.scale+(size_t)tile*128)+(tid&31));if(warp==8){unsigned gen8=0;if(CL!=2)asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(gen8):"l"(p.flags+tile*8+sp));for(int i=NS;i<nu;++i){const int st=i%NS;if(i>=NS)pjr_wait(empty0+8*st,((i/NS)&1)^1);if(lane==0){pjr_expect_tx(full0+8*st,PJR_WB+p.xb);pjr_cpx(base+st*PJR_SB,&xmap,(kb0+i)*64,0,full0+8*st);pjr_cpw(base+st*PJR_SB+PJR_XS,src+(size_t)i*PJR_WB,PJR_WB,full0+8*st,pol);}__syncwarp();}if(p.trig&&lane==0)asm volatile("griddepcontrol.launch_dependents;":::"memory");asm volatile("bar.sync 4, 288;":::"memory");if constexpr(CL!=2){if(lane==0)pjr_expect_tx(pbar,(S-1)*nch*(pjr_bx<S,CL>()?2048:4096));__syncwarp();if(lane<S-1&&!(CL==3&&lane+(lane>=sp)==(sp^1))){const int o=lane+(lane>=sp);const unsigned g=gen8+8u;unsigned v;do{asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(v):"l"(p.flags+tile*8+o):"memory");}while(v!=g);asm volatile("fence.acq_rel.gpu;":::"memory");asm volatile("fence.proxy.async.global;":::"memory");const float4*sl=reinterpret_cast<const float4*>(p.slots)+(size_t)tile*(S-1)*16*256;if constexpr(pjr_bx<S,CL>()){const uint2*sl2=reinterpret_cast<const uint2*>(p.slots)+(size_t)tile*(S-1)*16*256;asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(base+lane*nch*2048),"l"(sl2+((size_t)(S-1)*f0+lane*nch)*256),"r"(nch*2048),"r"(pbar):"memory");}else asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(base+lane*nch*4096),"l"(sl+((size_t)(S-1)*f0+lane*nch)*256),"r"(nch*4096),"r"(pbar):"memory");}__syncwarp();}if(p.pdl&&!p.trig&&lane==0)asm volatile("griddepcontrol.launch_dependents;":::"memory");return;}if(warp==9){unsigned gen9=0;if(CL!=2)asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(gen9):"l"(p.flags+tile*8+sp));if constexpr(CL!=2){}return;}const int g8=lane>>2,q4=lane&3,g=warp>>2;const uint32_t c38=0x38383838u;const uint32_t wl=PJR_XS+warp*1536+lane*16;float d[64];
#pragma unroll
for(int i=0;i<64;++i){d[i]=0.f;asm volatile("":"+f"(d[i]));}uint32_t a0[4][4],a1[4][4];
#pragma unroll
for(int f=0;f<4;++f)
#pragma unroll
for(int i=0;i<4;++i)a0[f][i]=a1[f][i]=0u;constexpr uint32_t ESENT=ESENT4;uint32_t er0=e4.x,er1=e4.y,er2=e4.z,er3=e4.w;;;;constexpr int UB=(NS%2==0)?NS:2*NS;const uint64_t db0=pjr_desc(base);const uint32_t wa0=base+wl;uint32_t wa0p=wa0,c38p=c38;uint4 eL0,eL1,eHv;;auto prep_c=[&](auto SLc,uint32_t PH,int i,uint32_t(&a)[4][4],auto ELc){constexpr int SL=decltype(SLc)::value;constexpr bool EL=decltype(ELc)::value;asm volatile("":"+r"(wa0p),"+r"(c38p));if constexpr(!EL)pjr_wait(full0+8*SL,PH);const uint32_t wa=wa0p+SL*PJR_SB;uint4 L0,L1,Hv;if constexpr(EL){L0=eL0;L1=eL1;Hv=eHv;}else{L0=pjr_lds128(wa);L1=pjr_lds128(wa+512);Hv=pjr_lds128(wa+1024);}
#pragma unroll
for(int f=0;f<4;++f){const uint4 L=(f>>1)?L1:L0;const uint32_t H=f==0?Hv.x:f==1?Hv.y:f==2?Hv.z:Hv.w;const uint32_t Lp0=(f&1)?L.z:L.x,Lp1=(f&1)?L.w:L.y;const uint32_t Hf=pjr_fixb(H,c38p),H4f=pjr_fixb(__funnelshift_r(H,H,4),c38p);a[f][0]=pjr_prmt(Lp0,Hf,0x7150);a[f][1]=pjr_prmt(Lp0,H4f,0x7352);a[f][2]=pjr_prmt(Lp1,Hf,0x6140);a[f][3]=pjr_prmt(Lp1,H4f,0x6342);}while((er0>>21)==(uint32_t)i){const uint32_t hi=(er0>>20)&1,sh=hi<<4;const uint32_t val=(er0&0xFFFFu)<<sh,keep=0xFFFF0000u>>sh;
#define PJR_PC(S_) case S_: a[S_ >> 2][S_ & 3] = (a[S_ >> 2][S_ & 3] & keep) | val; break;
switch((er0>>16)&15){PJR_PC(0)PJR_PC(1)PJR_PC(2)PJR_PC(3)PJR_PC(4)PJR_PC(5)PJR_PC(6)PJR_PC(7)PJR_PC(8)PJR_PC(9)PJR_PC(10)PJR_PC(11)PJR_PC(12)PJR_PC(13)PJR_PC(14)PJR_PC(15)}
#undef PJR_PC
er0=er1;er1=er2;er2=er3;er3=ESENT;}};auto issue_c=[&](auto SLc,uint32_t(&a)[4][4]){constexpr int SL=decltype(SLc)::value;const uint64_t db=db0+(uint64_t)((SL*PJR_SB)>>4);pjr_wg_fence();
#pragma unroll
for(int f=0;f<4;++f)pjr_wgmmaRS128(d,a[f],db+2*f);pjr_wg_commit();};prep_c(std::integral_constant<int,0>{},0u,0,a0,std::false_type{});issue_c(std::integral_constant<int,0>{},a0);if(1<nu)prep_c(std::integral_constant<int,1%NS>{},(uint32_t)((1/NS)&1),1,a1,std::false_type{});
#pragma unroll 1
for(int ib=0;ib<nu;ib+=UB){const uint32_t bph=(uint32_t)((ib/NS)&1);ppa_unroll([&](auto Jc){constexpr int J=decltype(Jc)::value;const int i=ib+J;const uint32_t nph=bph^(uint32_t)(((J+1)/NS)&1);if(i>=1&&i<nu){uint32_t(&acur)[4][4]=*((J&1)?&a1:&a0);uint32_t(&aoth)[4][4]=*((J&1)?&a0:&a1);issue_c(std::integral_constant<int,J%NS>{},acur);pjr_wg_wait<1>();pjr_pin(aoth);pjr_arrive(empty0+8*((J+UB-1)%NS));if(i+1<nu)prep_c(std::integral_constant<int,(J+1)%NS>{},nph,i+1,aoth,std::false_type{});}},std::make_integer_sequence<int,UB>{});}pjr_wg_wait<0>();pjr_pin(a0);pjr_pin(a1);pjr_arrive(empty0+8*((nu-1)%NS));uint32_t stg=base+73728;asm volatile("bar.sync 1, 256;":::"memory");asm volatile("bar.arrive 4, 288;":::"memory");if constexpr(CL!=2){float4*const sl=reinterpret_cast<float4*>(p.slots)+(size_t)tile*(S-1)*16*256;
#pragma unroll
for(int j=0;j<16;++j){const int o=((j+1)*S-1)>>4;if(o!=sp&&!(CL==3&&o==(sp^1))){const int fo=pjr_first(o,S),no=pjr_first(o+1,S)-fo;const int unit=(S-1)*fo+(sp-(sp>o))*no+(j-fo);if constexpr(pjr_bx<S,CL>())asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(reinterpret_cast<uint2*>(p.slots)+(size_t)tile*(S-1)*16*256+(size_t)unit*256+tid),"r"(pjr_pack2(d[4*j],d[4*j+1])),"r"(pjr_pack2(d[4*j+2],d[4*j+3])):"memory");else asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(sl+(size_t)unit*256+tid),"f"(d[4*j]),"f"(d[4*j+1]),"f"(d[4*j+2]),"f"(d[4*j+3]):"memory");}}__threadfence();__syncwarp();if(lane==0)asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;"::"l"(p.flags+tile*8+sp):"memory");pjr_wait(pbar,0);pjr_own_adds_sw<S,CL==3>(d,base,base+NS*PJR_SB,tid,sp);}{const uint32_t a0s=stg+4*(2*q4*RS+64*g+16*(warp&3)+g8);
#pragma unroll
for(int j=0;j<16;++j)if(j>=f0&&j<f0+nch)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int e=0;e<2;++e)pjr_sts(a0s+4*((8*(j-f0)+e)*RS+8*h),d[4*j+2*h+e]);}asm volatile("bar.sync 1, 256;":::"memory");const int ntk=min(ntok,p.m-tok0);bf16*const ob=p.out+(size_t)tok0*p.n+(size_t)tile*128;const int qd=tid&31;for(int tl=tid>>5;tl<ntk;tl+=8){float4 v=pjr_lds4f(stg+4*(tl*RS+4*qd));v.x*=sc4.x;v.y*=sc4.y;v.z*=sc4.z;v.w*=sc4.w;pjr_st_out4(ob+(size_t)tl*p.n+4*qd,v);}}static PFN_cuTensorMapEncodeTiled_v12000 pjr_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&encode),12000,cudaEnableDefault,&q));TORCH_CHECK(q==cudaDriverEntryPointSuccess&&encode,"cuTensorMapEncodeTiled not available");}return encode;}
template<int NS,int CL,int SS>
static void pjr_launch(const CUtensorMap&map,const PjrParams&p,int grid,cudaStream_t stream){
constexpr int SMEM=NS*PJR_SB+(CL==3?16384:0)+1024;static_assert(SMEM<=227*1024-2048,"smem");static_assert(NS*PJR_SB>=73728+64*132*4,"staging");
auto kern=pjr_kernel<NS,CL,SS>;
static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,(int)cudaSharedmemCarveoutMaxShared));init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(PPA_NTH);cfg.dynamicSmemBytes=SMEM;cfg.stream=stream;cudaLaunchAttribute at[2];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=CL>=2?2:1;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=at;cfg.numAttrs=p.pdl?2:1;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern,map,p));}std::vector<torch::Tensor>pjr_run(torch::Tensor x,torch::Tensor wp,torch::Tensor scale,torch::Tensor slots,torch::Tensor flags,torch::Tensor esc,torch::Tensor eofs,int64_t n,int64_t k,int64_t S,int64_t ns,torch::Tensor rw,torch::Tensor rws,torch::Tensor rcnt,int64_t rS,int64_t pdl,int64_t trig){
TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.size(1)==k&&x.is_contiguous());
const int m=x.size(0);TORCH_CHECK(m>=1&&m<=128&&n%128==0&&k%64==0&&k<=8192&&S>=2&&S<=8&&(n/128)*S<=132,"pjr: shape");auto out=torch::empty({m,n},x.options());CUtensorMap map;const cuuint64_t dims[2]={(cuuint64_t)k,(cuuint64_t)m};const cuuint64_t strides[1]={(cuuint64_t)k*2};const int xrows=std::min(128,(m+7)/8*8);const cuuint32_t box[2]={64,(cuuint32_t)xrows};const cuuint32_t es[2]={1,1};const CUresult r=pjr_encode_fn()(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed");PjrParams p;p.wp=(const uint8_t*)wp.data_ptr();p.scale=scale.data_ptr<float>();p.slots=slots.data_ptr<float>();p.flags=(unsigned*)flags.data_ptr();p.esc=(const uint32_t*)esc.data_ptr();p.eofs=(const int*)eofs.data_ptr();p.out=(bf16*)out.data_ptr();p.m=m;p.n=n;p.k=k;p.nkb=k/64;p.S=S;p.xb=xrows*128;p.tr=nullptr;p.pdl=(int)pdl;p.trig=(int)trig;cudaStream_t stream=at::cuda::getCurrentCUDAStream();int grid=(n/128)*S;p.np=grid;p.rS=1;p.rw=nullptr;p.rws=nullptr;p.rcnt=nullptr;p.rout=nullptr;torch::Tensor rout;if(rw.numel()){TORCH_CHECK(k==8192&&rS>=2&&rS<=32&&rw.numel()*2==(int64_t)256*8192*2*2&&rws.numel()>=2*256*256&&rcnt.numel()>=2048,"pjr: router config");rout=torch::empty({m,256},x.options().dtype(at::kFloat));p.rS=(int)rS;p.rw=(const uint8_t*)rw.data_ptr();p.rws=rws.data_ptr<float>();p.rcnt=rcnt.data_ptr<int>();p.rout=rout.data_ptr<float>();grid+=2*(int)rS;}TORCH_CHECK(grid<=132,"pjr: the fused grid must fit one wave (spin-waits need co-residency)");
if(S==3&&ns==8)pjr_launch<8,1,3>(map,p,grid,stream);
else if(S==7&&ns==8)pjr_launch<8,1,7>(map,p,grid,stream);else TORCH_CHECK(false,"pjr: no instance");return{out,rout};}
""".replace("@WGMMA@",_pjr_wgmma_src());_PJR_EXT=None;PJR_MIN_M=33;PJR_MAX_M=128;PJR_CFGS={(4096,8192):(3,8),(2304,8192):(7,8)}
def pjr_ext():
 global _PJR_EXT
 if _PJR_EXT is None:
  major,minor=_pjr_torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=_pjr_os.environ.get("TORCH_CUDA_ARCH_LIST");_pjr_os.environ["TORCH_CUDA_ARCH_LIST"]=arch;src=_PJR_CUDA.replace("@DEFS@","\n")
  try:tag=_pjr_hashlib.sha1((_PJR_CPP+src).encode()).hexdigest()[:10];_PJR_EXT=_pjr_load_inline(name=f"pjr_proj_{major}{minor}_{tag}",cpp_sources=_PJR_CPP,cuda_sources=src,functions=["pjr_run"],extra_cuda_cflags=["-O3","-lineinfo","-Xptxas","-v"],verbose=False)
  finally:
   if saved is None:_pjr_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_pjr_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _PJR_EXT
_PJR_C0=112;PJR_VERIFY=True
def _pjr_codes(w):
 u=w.contiguous().view(_pjr_torch.int16).to(_pjr_torch.int32)&0xFFFF;s=u>>15;e=(u>>7)&0xFF;mant=u&0x7F;base=(e.amax(dim=1)-15).clamp(min=0)
 if int(base.min())-_PJR_C0<-120 or int(base.max())-_PJR_C0>120:return None
 off=e-base[:,None];esc=off<0;z=_pjr_torch.zeros_like(off);return _pjr_torch.where(esc,z,off),_pjr_torch.where(esc,z,s),_pjr_torch.where(esc,z,mant),base,esc
def _pjr_layout(t,r16):n,k=t.shape;v=t.reshape(n//(16*r16),r16,2,8,k//64,2,2,2,4,2);return v.permute(0,4,1,5,3,8,6,7,2,9)
_PJR_HPOS={(0,0,0):8,(0,0,1):24,(1,0,0):0,(1,0,1):16,(0,1,0):12,(0,1,1):28,(1,1,0):4,(1,1,1):20}
def _pjr_compress(w,codes,r16=8):
 n,k=w.shape;dev=w.device;off,s,mant,base,esc=codes;lbyte=((off&1)<<7)|mant;lt=_pjr_layout(lbyte,r16);B,U=lt.shape[0],lt.shape[1];lt=lt.reshape(B,U,r16,2,32,16).to(_pjr_torch.uint8);hn=_pjr_layout(off>>1,r16).to(_pjr_torch.int64);hs=_pjr_layout(s,r16).to(_pjr_torch.int64);hw=_pjr_torch.zeros(B,U,r16,2,8,4,2,dtype=_pjr_torch.int64,device=dev)
 for(pp,hh,bb),pos in _PJR_HPOS.items():hw|=(hn[...,pp,hh,bb]<<pos)|(hs[...,pp,hh,bb]<<((pos+7)%32))
 hw=hw.permute(0,1,2,4,5,3,6).reshape(B,U,r16,32,4);hw32=_pjr_torch.where(hw>=2**31,hw-2**32,hw).to(_pjr_torch.int32);hb=hw32.contiguous().view(_pjr_torch.uint8).reshape(B,U,r16,512);packed=_pjr_torch.cat([lt.reshape(B,U,r16,1024),hb],dim=-1).contiguous().reshape(-1);scale=_pjr_torch.pow(2.0,(base-_PJR_C0).double()).float();return packed,scale
PPA_EFX=True
def pjr_pack(w,S=None,ns=None,pair=None,verify=None):
 pjr_ext();verify=PJR_VERIFY if verify is None else verify;w=w.contiguous();n,k=w.shape
 if w.dtype!=_pjr_torch.bfloat16 or n%128 or k%64 or k>8192:return None
 cfg=PJR_CFGS.get((n,k),(None,7));S=cfg[0]if S is None else S;ns=cfg[1]if ns is None else ns
 if S is None or S<2 or S>8 or(n//128)*S>132 or ns not in(6,7,8)or(ns==6 and not(S in(3,4)and(pair is None or pair or S==3)))or S not in(2,3,4,7)or(ns==8 and pair and S==4):return None
 codes=_pjr_codes(w)
 if codes is None:return None
 packed,scale=_pjr_compress(w,codes);dev=w.device;base,esc=codes[3],codes[4];ei=esc.nonzero();row,kk=ei[:,0],ei[:,1];tiles=n//128;nkb=k//64;recs=_pjr_torch.zeros(max(1,int(ei.shape[0])),dtype=_pjr_torch.int64,device=dev);eofs=_pjr_torch.zeros(1,dtype=_pjr_torch.int64,device=dev);wvb=_pjr_torch.zeros(0,dtype=_pjr_torch.int64,device=dev)
 if ei.shape[0]:
  wv=w[row,kk].double()*_pjr_torch.pow(2.0,(_PJR_C0-base[row]).double());wb16=wv.to(_pjr_torch.bfloat16)
  if not bool((wb16.double()==wv).all())or not bool(_pjr_torch.isfinite(wb16.double()).all()):return None
  wvb=wb16.view(_pjr_torch.int16).to(_pjr_torch.int64)&0xFFFF;bounds=_pjr_torch.tensor([(i*nkb)//S for i in range(S+1)],device=dev);kb=kk//64;sp=_pjr_torch.searchsorted(bounds[1:].contiguous(),kb,right=True);st=kb-bounds[sp]
  if int(st.max())>=127:return None
  cta=(row//128)*S+sp;r=row%128;c=kk%64;th=(r//16)*32+4*(r%8)+(c%8)//2;slot=4*(c//16)+(r//8)%2+2*((c//8)%2);rec=wvb|(slot<<16)|((c%2)<<20)|(st<<21);key=(cta*256+th)*128+st;order=_pjr_torch.argsort(key);recs=rec[order]
 if PPA_EFX:
  esc4=_pjr_torch.full((tiles*S*256,4),2047<<21,dtype=_pjr_torch.int64,device=dev)
  if ei.shape[0]:
   tg=(cta*256+th)[order];first=_pjr_torch.searchsorted(tg,tg);pos=_pjr_torch.arange(tg.numel(),device=dev)-first
   if int(pos.max())>=4:return None
   esc4[tg,pos]=recs
  recs=esc4.reshape(-1)
 pair=(S==4)if pair is None else bool(pair);d={"n":n,"k":k,"w":w,"S":S,"ns":ns,"pair":int(pair),"wp":packed,"scale":scale.contiguous(),"slots":_pjr_torch.zeros(max(1,tiles*(S-1)*16*256*4),dtype=_pjr_torch.float32,device=dev),"flags":_pjr_torch.zeros(tiles*8,dtype=_pjr_torch.int32,device=dev),"esc":recs.to(_pjr_torch.int32).contiguous()if False else _pjr_torch.where(recs>=2**31,recs-2**32,recs).to(_pjr_torch.int32).contiguous(),"eofs":eofs.to(_pjr_torch.int32).contiguous(),"nesc":int(ei.shape[0]),"empty":_pjr_torch.zeros(0,dtype=_pjr_torch.int64,device=dev)}
 if verify:
  wt=w.T.contiguous().view(_pjr_torch.int16);m=128;ar=_pjr_torch.arange(m,device=dev)
  for k0 in range(0,k,m):
   x=_pjr_torch.zeros(m,k,dtype=_pjr_torch.bfloat16,device=dev);x[ar,(k0+ar)%k]=1.0;y=_pjr_run(x,d)[0]
   if not _zeq(y.view(_pjr_torch.int16),wt[(k0+ar)%k]):return None
 return d
def _pjr_run(x,pk,pr=None,rS=16,pdl=0,trig=0):e=pk["empty"];return _PJR_EXT.pjr_run(x,pk["wp"],pk["scale"],pk["slots"],pk["flags"],pk["esc"],pk["eofs"],pk["n"],pk["k"],pk["S"],pk["ns"],e if pr is None else pr["rw"],e if pr is None else pr["rws"],e if pr is None else pr["rcnt"],rS,pdl,trig)
def pjr_proj(x,pk,trig=False):
 m=x.shape[0]
 if pk is not None and PJR_MIN_M<=m<=PJR_MAX_M:return _pjr_run(x.contiguous(),pk,trig=1 if trig else 0)[0]
 return x@pk["w"].T
PJR_RS=16
def pjr_pooler_router(x,pk,pr,pdl=False):out,lg=_pjr_run(x.contiguous(),pk,pr,PJR_RS,int(pdl));return out,lg
ULX_PR=True;ULX_QKV=True;PJR_RS=16;_ulx_prev_prepare=prepare
def prepare(weights):
 st=_ulx_prev_prepare(weights);st["pjr_qkv"]=_l_try(pjr_pack,weights["qkv_gate"])if ULX_QKV else None
 if ULX_PR and st.get("bpb_pr_pool")is not None and st.get("bpb_pr")is not None:
  st["bpb_pr_pool"]["pjr"]=_l_try(pjr_pack,weights["pooler"]);q,r=st["pjr_qkv"],st["bpb_pr_pool"]["pjr"]
  if q is not None and r is not None and q["slots"].numel()>=r["slots"].numel()+524288:r["slots"]=q["slots"][:r["slots"].numel()]
 return st
_ulx_prev_bpr=bpb_pooler_router
def bpb_pooler_router(x,pw,pr,n=None,pdl=False):
 if pw.get("pjr")is not None and pr is not None and PJR_MIN_M<=x.shape[0]<=PJR_MAX_M and(n is None or n==4096):return pjr_pooler_router(x,pw["pjr"],pr,pdl)
 return _ulx_prev_bpr(x,pw,pr,n,pdl)
_ulx_prev_l_proj=_l_proj
def _l_proj(x,state,name):
 if name=="qkv"and state.get("pjr_qkv")is not None and PJR_MIN_M<=x.shape[0]<=PJR_MAX_M:return pjr_proj(x,state["pjr_qkv"],trig=True)
 return _ulx_prev_l_proj(x,state,name)
def _mem_h(st,t,dev):
 q,r=st.get("pjr_qkv"),st["bpb_pr_pool"].get("pjr")if st.get("bpb_pr_pool")else None
 if q is not None and r is not None and PJR_MIN_M<=t<=PJR_MAX_M and r["slots"].data_ptr()==q["slots"].data_ptr():n=r["slots"].numel();return q["slots"][n:n+t*4096].view(torch.bfloat16).view(t,L_HIDDEN)
 return torch.empty((t,L_HIDDEN),dtype=torch.bfloat16,device=dev)
import hashlib as _prs_ls_hashlib;import os as _prs_ls_os;import torch as _prs_ls_torch;from torch.utils.cpp_extension import load_inline as _prs_ls_load_inline;_PRS_LS_CPP=r"""
#include <torch/extension.h>
torch::Tensor prs_ls_run(torch::Tensor x,torch::Tensor wp,torch::Tensor sc,torch::Tensor esc,int64_t n,int64_t E,int64_t wa,int64_t r,int64_t t,int64_t d,int64_t pr,int64_t nw);torch::Tensor prs_ls_trace();
""";_PRS_LS_CUDA=r"""@DEFS@
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
typedef __nv_bfloat16 bf16;
#define DEV __device__ __forceinline__
DEV uint32_t prs_ls_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV uint4 prs_ls_ldg_ef(const void*p,uint64_t pol){uint4 v;asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p),"l"(pol));return v;}DEV uint2 prs_ls_ldg_ef2(const void*p,uint64_t pol){uint2 v;asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;":"=r"(v.x),"=r"(v.y):"l"(p),"l"(pol));return v;}DEV uint4 prs_ls_ldg(const void*p){uint4 v;asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}DEV uint32_t prs_ls_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(sel));return r;}DEV uint32_t prs_ls_fixb(uint32_t v,uint32_t c38){uint32_t r;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(r):"r"(v),"n"(0x87878787),"r"(c38));return r;}DEV void prs_ls_dec(uint32_t L0,uint32_t L1,uint32_t H,uint32_t c38,uint32_t(&R)[4]){const uint32_t Hf=prs_ls_fixb(H,c38),H4f=prs_ls_fixb(__funnelshift_r(H,H,4),c38);R[0]=prs_ls_prmt(L0,Hf,0x5140);R[1]=prs_ls_prmt(L0,Hf,0x7362);R[2]=prs_ls_prmt(L1,H4f,0x5140);R[3]=prs_ls_prmt(L1,H4f,0x7362);}DEV void prs_ls_mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}DEV void prs_ls_mma_h(float*c,uint32_t a0,uint32_t a2,uint32_t b0,uint32_t b1){asm volatile("{\n .reg .b32 j1, j3;\n mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,j1,%5,j3}, {%6,%7}, {%0,%1,%2,%3};\n}":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a2),"r"(b0),"r"(b1));}DEV uint32_t prs_ls_w(const uint4&v,int i){return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}DEV uint32_t prs_ls_sel8(const uint4&a,const uint4&b,int u){const uint32_t a01=(u&1)?a.y:a.x,a23=(u&1)?a.w:a.z,b01=(u&1)?b.y:b.x,b23=(u&1)?b.w:b.z;const uint32_t aa=(u&2)?a23:a01,bb=(u&2)?b23:b01;return(u&4)?bb:aa;}
#define PRS_LS_T(s){}
#define PRS_LS_TV(s,v){}
#define PRS_LS_TW(s,v){}
struct PrsLsParams{const uint8_t*wp;const float*sc;const uint2*esc;const bf16*x;bf16*out;int m,n,k,E;};template<int WA,int R,int PR>struct PrsLsGeo{static constexpr int RF=PR>0?R-1:R;static constexpr int ROWS=WA?16*RF+PR:8*RF+PR;static constexpr int NL=WA?3*RF+(PR>0?1:0):RF+RF/2;static constexpr int NH=WA?(PR>0?1:0):(RF&1);static constexpr int OP=NL*512+NH*256;static constexpr int BLK=WA?OP:OP+96*PR;static constexpr int NA=WA?4:2;};
#define PQS_XGET(i,t)const uint4 X0=Xv[i][0],X1=Xv[i][1]
template<int WA,int R,int T,int D,int PR,int NW>__global__ void __launch_bounds__(NW*32,1)prs_ls_kernel(const PrsLsParams p){using G=PrsLsGeo<WA,R,PR>;constexpr int ROWS=G::ROWS,NL=G::NL,NH=G::NH,BLK=G::BLK,NA=G::NA,RF=G::RF,OP=G::OP;static_assert(D>=1&&D<=T,"ring of D blocks (rounds of D; a last partial round when D does not divide T)");static_assert(PR==0||(WA?(PR==8&&R>=2):(PR<=5&&R>=1)),"partial tile: WA 0 PR <= 5, WA 1 PR 8");constexpr bool XL=WA!=0&&PR>0;__shared__ __align__(16)float red[NW][R][NA][32];__shared__ __align__(16)float ssc[ROWS];const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g8=lane>>2,q=lane&3;const int m=p.m;PRS_LS_T(0);asm volatile("griddepcontrol.launch_dependents;":::"memory");uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));if constexpr(ROWS%4==0){if(tid<ROWS/4)asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"::"r"(prs_ls_smem(ssc+4*tid)),"l"(p.sc+blockIdx.x*ROWS+4*tid):"memory");}else{if(tid<ROWS/2)asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"::"r"(prs_ls_smem(ssc+2*tid)),"l"(p.sc+blockIdx.x*ROWS+2*tid):"memory");}asm volatile("cp.async.commit_group;":::"memory");const int Ep=p.E>0?p.E:1;uint2 ex=__ldg(p.esc+((size_t)blockIdx.x*NW+warp)*Ep+(lane<Ep?lane:Ep-1));if(lane>=p.E)ex=make_uint2(0u,0u);const uint32_t et=(ex.x>>31)?((ex.x>>13)&63u):0xFFFFu;const uint8_t*wsrc=p.wp+((size_t)(blockIdx.x*NW+warp)*T)*BLK+lane*16;const bf16*xsrc=p.x+(size_t)(g8<m?g8:m-1)*p.k+(size_t)warp*T*64+16*q;const int dpl=(PR>0&&lane>=6*PR)?((lane&3)-lane)*16:0;uint4 Wv[D][NL>0?NL:1];uint2 Wh[D][NH>0?NH:1];uint4 Wp[D];uint4 Xv[D][2];auto loadw=[&](int i,int t){const uint8_t*a=wsrc+(size_t)t*BLK;
#pragma unroll
for(int j=0;j<NL;++j)Wv[i][j]=prs_ls_ldg_ef(a+j*512,pol);if constexpr(NH>0)Wh[i][0]=prs_ls_ldg_ef2(a+NL*512-lane*8,pol);if constexpr(PR>0&&!WA)Wp[i]=prs_ls_ldg_ef(a+OP+dpl,pol);};auto loadx=[&](int i,int t){Xv[i][0]=prs_ls_ldg(xsrc+t*64);Xv[i][1]=prs_ls_ldg(xsrc+t*64+8);};auto load=[&](int i,int t){loadw(i,t);loadx(i,t);};
#pragma unroll
for(int i=0;i<D;++i)load(i,i);PRS_LS_T(1);float acc[R][2][4];
#pragma unroll
for(int r=0;r<R;++r)
#pragma unroll
for(int h=0;h<2;++h)acc[r][h][0]=acc[r][h][1]=acc[r][h][2]=acc[r][h][3]=0.f;const uint32_t c38=0x38383838u;auto fixrec=[&](const int i0,const uint4&X0,const uint4&X1){const uint32_t rx=__shfl_sync(0xffffffffu,ex.x,i0),ry=__shfl_sync(0xffffffffu,ex.y,i0);const int kk=rx&63,rr=(rx>>6)&15,rt=(rx>>10)&7,u=(kk&15)>>1;const uint32_t xw=prs_ls_sel8(X0,X1,u);const float wv=__uint_as_float(ry),dn=-0.000030517578125f;if constexpr(WA){const uint32_t va=__shfl_sync(0xffffffffu,xw,(2*q)*4+(kk>>4));const uint32_t vb=__shfl_sync(0xffffffffu,xw,(2*q+1)*4+(kk>>4));const float fa=__uint_as_float((kk&1)?(va&0xffff0000u):(va<<16));const float fb=__uint_as_float((kk&1)?(vb&0xffff0000u):(vb<<16));const float on=g8==(rr&7)?1.f:0.f;const float da=on*fmaf(fa,wv,fa*dn),db=on*fmaf(fb,wv,fb*dn);
#pragma unroll
for(int r=0;r<R;++r)
#pragma unroll
for(int h2=0;h2<2;++h2){const float sel=(r==rt&&h2==(rr>>3))?1.f:0.f;acc[r][0][2*h2]=fmaf(sel,da,acc[r][0][2*h2]);acc[r][0][2*h2+1]=fmaf(sel,db,acc[r][0][2*h2+1]);
        }
}else{const uint32_t v=__shfl_sync(0xffffffffu,xw,g8*4+(kk>>4));const float f=__uint_as_float((kk&1)?(v&0xffff0000u):(v<<16));const float dd=(q==(rr>>1)?1.f:0.f)*fmaf(f,wv,f*dn);
#pragma unroll
for(int r=0;r<R;++r)
#pragma unroll
for(int b=0;b<2;++b)acc[r][0][b]=fmaf((r==rt&&b==(rr&1))?1.f:0.f,dd,acc[r][0][b]);
    }
};auto blk=[&](const int i,const int t,const int tn){uint32_t A[R][4][4];
#pragma unroll
for(int r=0;r<R;++r){if constexpr(WA){if(PR>0&&r==R-1){const uint4 Lv=Wv[i][3*RF];prs_ls_dec(Lv.x,Lv.y,Wh[i][0].x,c38,A[r][0]);prs_ls_dec(Lv.z,Lv.w,Wh[i][0].y,c38,A[r][1]);}else{
#pragma unroll
for(int s=0;s<4;++s){const uint4 Lv=Wv[i][3*r+(s>>1)];prs_ls_dec((s&1)?Lv.z:Lv.x,(s&1)?Lv.w:Lv.y,prs_ls_w(Wv[i][3*r+2],s),c38,A[r][s]);
            }
          }
}else{uint4 Lv;uint32_t H0,H1;if(PR>0&&r==R-1){Lv=Wp[i];const int hs=4*PR+(lane>>1);const uint32_t hx=__shfl_sync(0xffffffffu,Lv.x,hs),hy=__shfl_sync(0xffffffffu,Lv.y,hs);const uint32_t hz=__shfl_sync(0xffffffffu,Lv.z,hs),hw=__shfl_sync(0xffffffffu,Lv.w,hs);H0=(lane&1)?hz:hx;H1=(lane&1)?hw:hy;
          }
else{Lv=Wv[i][r<NL?r:0];if(r==RF-1&&(RF&1)){H0=Wh[i][0].x;H1=Wh[i][0].y;}else{const uint4 Hv=Wv[i][RF+r/2<NL?RF+r/2:0];H0=(r&1)?Hv.z:Hv.x;H1=(r&1)?Hv.w:Hv.y;}
          }
prs_ls_dec(Lv.x,Lv.y,H0,c38,A[r][0]);prs_ls_dec(Lv.z,Lv.w,H1,c38,A[r][1]);
        }
      }
if(t==0)PRS_LS_TV(5,A[0][0][0]^A[R-1][1][3]);if(t==0)PRS_LS_TW(24,A[0][0][0]^A[R-1][1][3]);PQS_XGET(i,t);if constexpr(XL){if(tn>=0)loadw(i,tn);}else{if(tn>=0)load(i,tn);}
#pragma unroll
for(int r=0;r<R;++r)
#pragma unroll
for(int s=0;s<4;++s){const uint4 Xs=s<2?X0:X1;const uint32_t x0=(s&1)?Xs.z:Xs.x,x1=(s&1)?Xs.w:Xs.y;if constexpr(WA){if(PR>0&&r==R-1)prs_ls_mma_h(acc[r][s&1],A[r][s>>1][2*(s&1)],A[r][s>>1][2*(s&1)+1],x0,x1);else prs_ls_mma(acc[r][s&1],A[r][s][0],A[r][s][2],A[r][s][1],A[r][s][3],x0,x1);}else{const uint32_t*Bg=A[r][s>>1];prs_ls_mma(acc[r][s&1],x0,0u,x1,0u,Bg[2*(s&1)],Bg[2*(s&1)+1]);
          }
        }
uint32_t em=__ballot_sync(0xffffffffu,et==(uint32_t)t);while(em){const int i0=__ffs(em)-1;em&=em-1;fixrec(i0,X0,X1);
      }
if constexpr(XL){if(tn>=0)loadx(i,tn);}};
#pragma unroll 1
for(int t0=0;t0<T;t0+=D){
#pragma unroll
for(int i=0;i<D;++i){const int t=t0+i;
      if (T % D != 0 && t >= T) break;  // last partial round
blk(i,t,t+D<T?t+D:-1);
    }
}PRS_LS_T(2);
#pragma unroll
for(int r=0;r<R;++r)
#pragma unroll
for(int j=0;j<NA;++j)red[warp][r][j][lane]=acc[r][0][j]+acc[r][1][j];PRS_LS_TW(8,__float_as_uint(acc[R-1][0][NA-1]+acc[R-1][1][NA-1]));asm volatile("cp.async.wait_group 0;":::"memory");
#ifndef PRS_LS_NEG_NOSYNC
__syncthreads();
#endif
PRS_LS_T(3);for(int j=tid;j<ROWS*m;j+=NW*32){const int tok=j/ROWS,row=j-tok*ROWS;int r,ln,el;if constexpr(WA){r=row>>4;const int rr=row&15;ln=(rr&7)*4+(tok>>1);el=2*(rr>>3)+(tok&1);}else{r=row>>3;const int rr=row&7;ln=tok*4+(rr>>1);el=rr&1;}float v=0.f;
#pragma unroll
for(int w=0;w<NW;++w)v+=red[w][r][el][ln];p.out[(size_t)tok*p.n+(size_t)blockIdx.x*ROWS+row]=__float2bfloat16_rn(v*ssc[row]);}PRS_LS_T(4);}template<int WA,int R,int T,int D,int PR,int NW>static void prs_ls_launch(const PrsLsParams&p,cudaStream_t s){const int dsm=0;prs_ls_kernel<WA,R,T,D,PR,NW><<<p.n/PrsLsGeo<WA,R,PR>::ROWS,NW*32,dsm,s>>>(p);C10_CUDA_KERNEL_LAUNCH_CHECK();}template<int WA,int R,int T,int D,int PR,int NW>static void prs_ls_launch_any(const PrsLsParams&p,cudaStream_t s){prs_ls_launch<WA,R,T,D,PR,NW>(p,s);}torch::Tensor prs_ls_run(torch::Tensor x,torch::Tensor wp,torch::Tensor sc,torch::Tensor esc,int64_t n,int64_t E,int64_t wa,int64_t r,int64_t t,int64_t d,int64_t pr,int64_t nw){
TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.is_contiguous()&&
(reinterpret_cast<uintptr_t>(x.data_ptr())&15)==0);const int m=x.size(0),k=x.size(1);TORCH_CHECK(m>=1&&m<=8&&E>=0&&E<=32&&k==nw*64*t);auto out=torch::empty({m,n},x.options());PrsLsParams p{reinterpret_cast<const uint8_t*>(wp.data_ptr()),sc.data_ptr<float>(),reinterpret_cast<const uint2*>(esc.data_ptr()),reinterpret_cast<const bf16*>(x.data_ptr()),reinterpret_cast<bf16*>(out.data_ptr()),m,(int)n,k,(int)E};cudaStream_t s=at::cuda::getCurrentCUDAStream();bool done=false;
#define PRS_LS_L(WA_, R_, T_, D_, PR_, NW_) if (!done && wa == WA_ && r == R_ && t == T_ && d == D_ && pr == PR_ && nw == NW_) { prs_ls_launch_any<WA_, R_, T_, D_, PR_, NW_>(p, s); done = true; }
PRS_LS_INSTANCES
#undef PRS_LS_L
TORCH_CHECK(done,"prs_ls: no instance for this (wa, r, t, d, pr, nw)");return out;}torch::Tensor prs_ls_trace(){return torch::empty({0},torch::dtype(torch::kInt64));}
""";_PRS_LS_EXT=None;PRS_LS_DEFS=();PRS_LS_VERIFY=True;PRS_LS_MAX_ESC=32;PRS_LS_CFG={(2304,8192):(1,2,2,8)}
def _prs_ls_cfg5(cfg,k):wa,r,d=cfg[:3];nw=cfg[4]if len(cfg)>4 else 16;return(wa,r,k//(64*nw),d,cfg[3]if len(cfg)>3 else 0,nw)
def _prs_ls_insts():s={_prs_ls_cfg5(c,k)for(n,k),c in PRS_LS_CFG.items()};return sorted(s)
def _prs_ls_source():return(_PRS_LS_CUDA.replace("@DEFS@","".join(f"#define {d_.replace('=', ' ')}\n"if"="in d_ else f"#define {d_} 1\n"for d_ in PRS_LS_DEFS)).replace("PRS_LS_INSTANCES"," ".join(f"PRS_LS_L({a}, {b}, {c}, {d}, {e}, {f})"for a,b,c,d,e,f in _prs_ls_insts())))
def prs_ls_ext():
 global _PRS_LS_EXT
 if _PRS_LS_EXT is None:
  major,minor=_prs_ls_torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major in(9,12)else"");saved=_prs_ls_os.environ.get("TORCH_CUDA_ARCH_LIST");_prs_ls_os.environ["TORCH_CUDA_ARCH_LIST"]=arch
  try:src=_prs_ls_source();tag=_prs_ls_hashlib.sha1((_PRS_LS_CPP+src).encode()).hexdigest()[:10];_PRS_LS_EXT=_prs_ls_load_inline(name=f"prs_ls_{major}{minor}_{tag}",cpp_sources=_PRS_LS_CPP,cuda_sources=src,functions=["prs_ls_run","prs_ls_trace"],extra_cuda_cflags=["-O3","-lineinfo"])
  finally:
   if saved is None:_prs_ls_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_prs_ls_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _PRS_LS_EXT
_PRS_LS_C0=112
def _prs_ls_p2(e):return((e.long()+1023)<<52).view(_prs_ls_torch.float64)
def _prs_ls_codes(t):
 u=t.contiguous().view(_prs_ls_torch.int16).to(_prs_ls_torch.int32)&0xFFFF;s=u>>15;e=(u>>7)&0xFF;mant=u&0x7F
 if bool((e==255).any()):return None
 base=(e.amax(dim=1)-15).clamp(min=1)
 if int(base.min())-_PRS_LS_C0<-120 or int(base.max())-_PRS_LS_C0>120:return None
 off=e-base[:,None];esc=(off<0)|(e==0);z=_prs_ls_torch.zeros_like(off);return _prs_ls_torch.where(esc,z,off),_prs_ls_torch.where(esc,z,s),_prs_ls_torch.where(esc,z,mant),base,esc
def _prs_ls_groups(codes,rows,cols):
 off,s,mant,_,_=codes;o=off[rows,cols].to(_prs_ls_torch.int64);sg=s[rows,cols].to(_prs_ls_torch.int64);mt=mant[rows,cols].to(_prs_ls_torch.int64);L=((o&1)<<7)|mt;H=_prs_ls_torch.zeros(rows.shape[:-1],dtype=_prs_ls_torch.int64,device=rows.device)
 for i in range(4):H|=(o[...,i]>>1)<<(8*i);H|=sg[...,i]<<(8*i+7);H|=(o[...,4+i]>>1)<<(8*i+4);H|=sg[...,4+i]<<(8*((i+1)%4)+3)
 return L,H
def _prs_ls_mirror(L,H):
 M32=0xFFFFFFFF;L0=L[...,0]|(L[...,1]<<8)|(L[...,2]<<16)|(L[...,3]<<24);L1=L[...,4]|(L[...,5]<<8)|(L[...,6]<<16)|(L[...,7]<<24)
 def prmt(a,b,sel):
  src=[(a>>(8*i))&0xFF for i in range(4)]+[(b>>(8*i))&0xFF for i in range(4)];r=_prs_ls_torch.zeros_like(a)
  for pos in range(4):r|=src[(sel>>(4*pos))&7]<<(8*pos)
  return r
 def fixb(v):return(v&0x87878787)|0x38383838
 Hf,H4f=fixb(H),fixb(((H>>4)|(H<<28))&M32);R=[prmt(L0,Hf,0x5140),prmt(L0,Hf,0x7362),prmt(L1,H4f,0x5140),prmt(L1,H4f,0x7362)];vals=[]
 for r_ in R:vals+=[r_&0xFFFF,(r_>>16)&0xFFFF]
 return _prs_ls_torch.stack(vals,dim=-1)
def _prs_ls_rows_cta(wa,R,PR):return(16 if wa else 8)*(R-(1 if PR else 0))+PR
def _prs_ls_maps(n,k,wa,R,dev,PR=0,NW=16):
 rows_cta=_prs_ls_rows_cta(wa,R,PR);T=k//(NW*64);G=4 if wa else 2;cta=_prs_ls_torch.arange(n//rows_cta,device=dev).view(-1,1,1,1,1,1,1);w=_prs_ls_torch.arange(NW,device=dev).view(1,NW,1,1,1,1,1);t=_prs_ls_torch.arange(T,device=dev).view(1,1,T,1,1,1,1);r=_prs_ls_torch.arange(R,device=dev).view(1,1,1,R,1,1,1);ln=_prs_ls_torch.arange(32,device=dev).view(1,1,1,1,32,1,1);gq=_prs_ls_torch.arange(G,device=dev).view(1,1,1,1,1,G,1);v=_prs_ls_torch.arange(8,device=dev).view(1,1,1,1,1,1,8);g8,q=ln//4,ln%4;kb=(w*T+t)*64+16*q;shape=(n//rows_cta,NW,T,R,32,G,8);rows=cta*rows_cta+16*r+g8+8*(v>>2);cols=kb+4*gq+(v&3);valid=_prs_ls_torch.ones(shape,dtype=_prs_ls_torch.bool,device=dev)
 if PR:half=(r==R-1);rows=_prs_ls_torch.where(half,cta*rows_cta+16*r+g8+0*v,rows);cols=_prs_ls_torch.where(half,kb+8*(gq&1)+v,cols);valid=valid&~(half&(gq>=2)).expand(shape)
 return rows.expand(shape).contiguous(),cols.expand(shape).contiguous(),valid
def _prs_ls_layout(w,codes,rows,cols,wa,R,PR=0):
 L,H=_prs_ls_groups(codes,rows,cols);dec=_prs_ls_mirror(L,H);orig=w.view(_prs_ls_torch.int16).to(_prs_ls_torch.int64)[rows,cols]&0xFFFF;esc=codes[4][rows,cols];base=codes[3][rows];rec=(dec&0x807F)|((((dec>>7)&0xFF)-_PRS_LS_C0+base)<<7);ok=bool(((rec==orig)|esc).all())and bool((dec[esc]==0x3800).all());C,NWp,T=rows.shape[:3];Lb=L.to(_prs_ls_torch.uint8);Hw=_prs_ls_torch.where(H>=2**31,H-2**32,H).to(_prs_ls_torch.int32).contiguous().view(_prs_ls_torch.uint8);Hw=Hw.view(*H.shape[:-1],H.shape[-1]*4);pieces=[];RF=R-1 if PR else R
 for r in range(RF):pieces.append(Lb[:,:,:,r,:,0:2,:].reshape(C,NWp,T,32,16));pieces.append(Lb[:,:,:,r,:,2:4,:].reshape(C,NWp,T,32,16));pieces.append(Hw[:,:,:,r,:,:])
 if PR:pieces.append(Lb[:,:,:,R-1,:,0:2,:].reshape(C,NWp,T,32,16))
 blk=_prs_ls_torch.stack(pieces,dim=3).reshape(C,NWp,T,-1)
 if PR:blk=_prs_ls_torch.cat([blk,Hw[:,:,:,R-1,:,0:8].reshape(C,NWp,T,256)],dim=-1)
 return blk.contiguous().reshape(-1),ok
def _prs_ls_esc(w,codes,rows,cols,wa,valid=None,PR=0):
 esc=codes[4][rows,cols]
 if valid is not None:esc=esc&valid
 idx=esc.nonzero();C=rows.shape[0];dev=rows.device;NWp=rows.shape[1];slots=_prs_ls_torch.zeros(C,NWp,1,2,dtype=_prs_ls_torch.int32,device=dev)
 if not len(idx):return slots,0
 ci,wi,ti,ri,li,gi,vi=idx.unbind(1);row=rows[ci,wi,ti,ri,li,gi,vi];col=cols[ci,wi,ti,ri,li,gi,vi];b=codes[3][row];wv=w[row,col].double()*_prs_ls_p2(_PRS_LS_C0-b);wf=wv.float()
 if not bool((wf.double()==wv).all())or not bool(_prs_ls_torch.isfinite(wf).all()):return None
 g8,q=li//4,li%4;kk=16*q+4*gi+(vi&3);rr=g8+8*(vi>>2)
 if PR:half=ri==rows.shape[3]-1;kk=_prs_ls_torch.where(half,16*q+8*gi+vi,kk);rr=_prs_ls_torch.where(half,g8,rr)
 T=rows.shape[2];rx=(kk|(rr<<6)|(ri<<10)|(ti<<13)).to(_prs_ls_torch.int64)|(1<<31);wid,NW=ci*NWp+wi,C*NWp;cnt=_prs_ls_torch.bincount(wid,minlength=NW);E=int(cnt.max())
 if E>PRS_LS_MAX_ESC:return None
 E=1<<max(0,(E-1).bit_length());order=_prs_ls_torch.argsort(wid,stable=True);wid_s=wid[order];start=_prs_ls_torch.cumsum(cnt,0)-cnt;slot=_prs_ls_torch.arange(len(wid),device=dev)-start[wid_s];rx=rx[order];rx=_prs_ls_torch.where(rx>=2**31,rx-2**32,rx).to(_prs_ls_torch.int32);slots=_prs_ls_torch.zeros(NW*E,2,dtype=_prs_ls_torch.int32,device=dev);slots[wid_s*E+slot,0]=rx;slots[wid_s*E+slot,1]=wf[order].view(_prs_ls_torch.int32);return slots.reshape(C,NW//C,E,2).contiguous(),E
def _prs_ls_unpack(wp,rows,cols,wa,R,n,k,PR=0,valid=None):
 C,NWp,T=rows.shape[:3];RF=R-1 if PR else R;NL=3*RF+(1 if PR else 0)if wa else RF+RF//2;OP=NL*512+((1 if PR else 0)if wa else(RF&1))*256;blkb=OP if wa else OP+96*PR;b=wp.view(C,NWp,T,blkb).to(_prs_ls_torch.int64);main=b[...,:NL*512].reshape(C,NWp,T,NL,32,16)
 def word(t4):return t4[...,0]|(t4[...,1]<<8)|(t4[...,2]<<16)|(t4[...,3]<<24)
 Ls,Hs=[],[]
 for r in range(R):
  if wa and PR and r==R-1:Lp=main[:,:,:,3*RF];hp=b[...,NL*512:OP].reshape(C,NWp,T,32,8);Lr=_prs_ls_torch.stack([Lp[...,0:8],Lp[...,8:16],Lp[...,0:8],Lp[...,8:16]],dim=-2);Hr=_prs_ls_torch.stack([word(hp[...,0:4]),word(hp[...,4:8]),word(hp[...,0:4]),word(hp[...,4:8])],dim=-1)
  elif wa:L01,L23,Hp=main[:,:,:,3*r],main[:,:,:,3*r+1],main[:,:,:,3*r+2];Lr=_prs_ls_torch.stack([L01[...,0:8],L01[...,8:16],L23[...,0:8],L23[...,8:16]],dim=-2);Hr=_prs_ls_torch.stack([word(Hp[...,4*s_:4*s_+4])for s_ in range(4)],dim=-1)
  Ls.append(Lr);Hs.append(Hr)
 L=_prs_ls_torch.stack(Ls,dim=3);H=_prs_ls_torch.stack(Hs,dim=3);out=_prs_ls_torch.zeros(n,k,dtype=_prs_ls_torch.int64,device=wp.device);dec=_prs_ls_mirror(L,H)
 if valid is None:out[rows,cols]=dec
 else:out[rows[valid],cols[valid]]=dec[valid]
 return out
def _prs_ls_verify(w,wp,sc,esc,E,rows,cols,wa,R,PR=0,valid=None):
 n,k=w.shape;d=_prs_ls_unpack(wp,rows,cols,wa,R,n,k,PR,valid);b=_prs_ls_torch.log2(sc.double()).round().long()+_PRS_LS_C0
 if not bool((_prs_ls_p2(b-_PRS_LS_C0).float()==sc).all()):return False
 rec=(d&0x807F)|((((d>>7)&0xFF)-_PRS_LS_C0+b[:,None])<<7);orig=w.view(_prs_ls_torch.int16).to(_prs_ls_torch.int64)&0xFFFF;hit=_prs_ls_torch.zeros(n,k,dtype=_prs_ls_torch.bool,device=w.device)
 if E:
  C=rows.shape[0];T=rows.shape[2];rows_cta=_prs_ls_rows_cta(wa,R,PR);NWp=rows.shape[1];NWC=NWp;sl=esc.reshape(C*NWC,E,2).to(_prs_ls_torch.int64);rx=sl[...,0]&0xFFFFFFFF;wi,ei=((rx>>31)&1).nonzero().unbind(1);x_=rx[wi,ei];wv=sl[...,1][wi,ei].to(_prs_ls_torch.int32).view(_prs_ls_torch.float32);ci,wj=wi//NWp,wi%NWp;tt=(x_>>13)&63;kk,rr,rt=x_&63,(x_>>6)&15,(x_>>10)&7;row=ci*rows_cta+(16 if wa else 8)*rt+rr;col=(wj*T+tt)*64+kk
  if len(row):
   if bool((tt>=T).any())or bool((rt>=R).any())or len(set(zip(row.tolist(),col.tolist())))!=len(row):return False
   if not wa and(bool((rr>=8).any())or(PR and bool(((rt==R-1)&(rr>=PR)).any()))):return False
   if wa and PR and bool(((rt==R-1)&(rr>=PR)).any()):return False
   if not bool((d[row,col]==0x3800).all()):return False
   tv=wv.double()*_prs_ls_p2(b[row]-_PRS_LS_C0)
   if not bool((tv==w[row,col].double()).all()):return False
   hit[row,col]=True
 return bool(((rec==orig)|hit).all())
def prs_ls_pack(w,cfg=None,verify=None):
 verify=PRS_LS_VERIFY if verify is None else verify
 try:
  w=w.contiguous()
  if w.dtype!=_prs_ls_torch.bfloat16 or w.dim()!=2:return None
  n,k=w.shape;cfg=PRS_LS_CFG.get((n,k))if cfg is None else cfg
  if cfg is None or k%1024:return None
  wa,R,T,D,PR,NW=_prs_ls_cfg5(cfg,k)
  if not wa:return None
  if PR and((wa and(PR!=8 or R<2))or(not wa and not 0<PR<=5)):return None
  rows_cta=_prs_ls_rows_cta(wa,R,PR)
  if NW not in(4,8,16)or k!=NW*64*T or n%rows_cta or(n//rows_cta)>132 or not 1<=D<=T or T>63 or(wa,R,T,D,PR,NW)not in _prs_ls_insts():return None
  codes=_prs_ls_codes(w)
  if codes is None:return None
  rows,cols,valid=_prs_ls_maps(n,k,wa,R,w.device,PR,NW);chk=_prs_ls_torch.zeros(n,k,dtype=_prs_ls_torch.int32,device=w.device);rv,cv=rows[valid],cols[valid];chk.index_put_((rv,cv),_prs_ls_torch.ones(rv.numel(),dtype=_prs_ls_torch.int32,device=w.device),accumulate=True)
  if not bool((chk==1).all()):return None
  del chk,rv,cv;wp,ok=_prs_ls_layout(w,codes,rows,cols,wa,R,PR)
  if not ok:return None
  e=_prs_ls_esc(w,codes,rows,cols,wa,valid,PR)
  if e is None:return None
  scale=_prs_ls_p2(codes[3]-_PRS_LS_C0).float().contiguous()
  if not _prs_ls_verify(w,wp,scale,e[0],e[1],rows,cols,wa,R,PR,valid):return None
  pk={"n":n,"k":k,"cfg":(wa,R,T,D,PR,NW),"wp":wp,"sc":scale,"esc":e[0],"E":e[1],"nesc":int(codes[4].sum())};prs_ls_ext()
  if verify:
   wt=w.T.contiguous().view(_prs_ls_torch.int16);ar=_prs_ls_torch.arange(8,device=w.device);xm=_prs_ls_torch.zeros(8,k,dtype=_prs_ls_torch.bfloat16,device=w.device)
   for k0 in range(0,k,8):
    xm.zero_();xm[ar,k0+ar]=1.0;y=prs_ls_run(xm,pk)
    if not _zeq(y.view(_prs_ls_torch.int16),wt[k0:k0+8]):return None
   _prs_ls_torch.cuda.synchronize()
  return pk
 except Exception as e_:print(f"prs_ls_pack: disabled ({type(e_).__name__}: {e_})",flush=True);return None
def prs_ls_run(x,pk):wa,R,T,D,PR,NW=pk["cfg"];return _PRS_LS_EXT.prs_ls_run(x,pk["wp"],pk["sc"],pk["esc"],pk["n"],pk["E"],wa,R,T,D,PR,NW)
PRX_LS_MAXT=8;PRX_WG={};PRW_INSTANCES=();PRS_LS_CFG={(2304,8192):(1,2,2,8)};_prx_prev_prepare=prepare
def prepare(weights):
 st=_prx_prev_prepare(weights);w=weights["qkv_gate"];st["prx_wg"]={b:prw_pack(w,c)for b,c in PRX_WG.items()}
 if PRX_WG:_PRW_CODEC_CACHE.clear()
 st["prx_ls"]=_l_try(prs_ls_pack,w)if PRX_LS_MAXT else None;return st
_prx_prev_l_proj=_l_proj
def _l_proj(x,state,name):
 if name=="qkv"and x.is_contiguous()and x.data_ptr()%16==0:
  t=x.shape[0]
  if t<=PRX_LS_MAXT and state.get("prx_ls")is not None:return prs_ls_run(x,state["prx_ls"])
  for(lo,hi),pk in state.get("prx_wg",{}).items():
   if lo<=t<=hi and pk is not None:return prw_run(x,pk)
 return _prx_prev_l_proj(x,state,name)
import threading as _pcx_threading;import hashlib as _ptmq_hashlib;import os as _ptmq_os;import torch as _ptmq_torch;from torch.utils.cpp_extension import load_inline as _ptmq_load_inline;PTMQ_DEFS=();PTMQ_MIN_M=129;PTMQ_MAX_M=256;PTMQ_VERIFY=True;_PTMQ_EXT=None
def _ptmq_wgmma_src():r=36;dregs=", ".join(f"%{i}"for i in range(r));cons=", ".join(f'"+f"(d[{i}])'for i in range(r));return("DEV void ptmq_ss72(float* d, uint64_t da, uint64_t db) {\n"f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"\n'f'      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {{{dregs}}}, %{r}, %{r + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'f'      : {cons}\n''      : "l"(da), "l"(db), "r"(1));\n}')
_PTMQ_CPP=r"""
#include <torch/extension.h>
torch::Tensor ptmq_run(torch::Tensor x,torch::Tensor w,torch::Tensor slots,torch::Tensor cnt);
""";_PTMQ_CUDA=r"""@DEFS@
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <utility>
typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
template<class F,int... J>DEV void ptmq_unroll(F&&f,std::integer_sequence<int,J...>){(f(std::integral_constant<int,J>{}),...);}DEV uint32_t ptmq_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV bool ptmq_try(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV bool ptmq_try_cl(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV void ptmq_wait(uint32_t b,uint32_t p){while(!ptmq_try(b,p)){}}DEV uint32_t ptmq_mapa(uint32_t a,uint32_t r){uint32_t o;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(o):"r"(a),"r"(r));return o;}DEV unsigned ptmq_ldacq(const unsigned*p){unsigned v;asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}DEV uint64_t ptmq_desc(uint32_t saddr){return((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}DEV float4 ptmq_ldg4(const float4*p){float4 v;asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(p));return v;}DEV float4 ptmq_lds4(uint32_t a){float4 v;asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(a));return v;}DEV uint32_t ptmq_pk2(float a,float b){bf162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&h);}DEV void ptmq_stm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}DEV void ptmq_stm2(uint32_t a,uint32_t r0,uint32_t r1){asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};"::"r"(a),"r"(r0),"r"(r1):"memory");}
@WGMMA@
struct PtmqParams{float4*slots;unsigned*cnt;bf16*y;int m;};constexpr int PTMQ_N=2304,PTMQ_NKB=8192/64,PTMQ_S=4,PTMQ_L=PTMQ_NKB/PTMQ_S,PTMQ_NS=5;constexpr int PTMQ_XB=256*128,PTMQ_WB=72*128,PTMQ_SB=(PTMQ_XB+PTMQ_WB+1023)&~1023;constexpr int PTMQ_RXB=9*128*16,PTMQ_OP=160;constexpr int PTMQ_SMEM=PTMQ_NS*PTMQ_SB+PTMQ_RXB+1024;__global__ void __launch_bounds__(384,1)ptmq_kernel(const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap wmap,const PtmqParams p){constexpr int NS=PTMQ_NS,L=PTMQ_L,S=PTMQ_S,XB=PTMQ_XB,WB=PTMQ_WB,SBA=PTMQ_SB;extern __shared__ __align__(1024)uint8_t dsm[];__shared__ __align__(8)uint64_t bars[2*NS+3];const uint32_t base=(ptmq_smem(dsm)+1023u)&~1023u,full0=ptmq_smem(bars),empty0=full0+8*NS,rxbar=full0+16*NS;const uint32_t rrbar=rxbar+8,gobar=rxbar+16,rring=base+SBA;const uint32_t rxbuf=base+NS*SBA;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,b=blockIdx.x;const int s=b%S,tile=b/S,kb0=s*L;uint32_t rank;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(rank));if(warp==8){if(lane==0){asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");asm volatile("prefetch.tensormap [%0];"::"l"(&wmap):"memory");for(int i=0;i<NS;++i){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(full0+8*i));asm volatile("mbarrier.init.shared::cta.b64 [%0], 256;"::"r"(empty0+8*i));}asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(rxbar));asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(rxbar),"n"(PTMQ_RXB):"memory");asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(rrbar));asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(rrbar),"n"(PTMQ_RXB):"memory");asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(gobar));asm volatile("fence.mbarrier_init.release.cluster;":::"memory");{uint64_t pol0;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol0));
#pragma unroll
for(int g=0;g<NS;++g){const uint32_t fb=full0+8*g,dst=base+g*SBA;const int kx=(kb0+g)*64;asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(fb),"r"(XB+WB):"memory");asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"::"r"(dst+XB),"l"(&wmap),"r"(kx),"r"(tile*72),"r"(fb),"l"(pol0):"memory");asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(dst),"l"(&xmap),"r"(kx),"r"(0),"r"(fb):"memory");}}}__syncwarp();asm volatile("bar.arrive 2, 384;":::"memory");}else{asm volatile("bar.sync 2, 384;":::"memory");}asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");if(warp>=8){asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");if(warp==8){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));for(int g=NS;g<L;++g){const int sl=g%NS;if(g>=NS)ptmq_wait(empty0+8*sl,((g/NS)&1)^1);if(lane==0){const uint32_t fb=full0+8*sl,dst=base+sl*SBA;const int kx=(kb0+g)*64;asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(fb),"r"(XB+WB):"memory");asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"::"r"(dst+XB),"l"(&wmap),"r"(kx),"r"(tile*72),"r"(fb),"l"(pol):"memory");asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(dst),"l"(&xmap),"r"(kx),"r"(0),"r"(fb):"memory");}__syncwarp();}}asm volatile("barrier.cluster.wait.aligned;":::"memory");return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");const int wg=warp>>2,wq=warp&3,t128=tid&127;unsigned cbase=0;if(lane==0)asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(cbase):"l"(p.cnt+b*32):"memory");float d[2][36];
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int i=0;i<36;++i){d[h][i]=0.f;asm volatile("":"+f"(d[h][i]));}const uint64_t dbase=ptmq_desc(base);auto issue=[&](auto SLc){constexpr int SL=decltype(SLc)::value;const uint64_t da=dbase+(uint64_t)((SL*SBA)>>4)+(uint64_t)(wg*1024),db=dbase+(uint64_t)((SL*SBA+XB)>>4);asm volatile("wgmma.fence.sync.aligned;\n":::"memory");
#pragma unroll
for(int f=0;f<4;++f)
#pragma unroll
for(int h=0;h<2;++h)ptmq_ss72(d[h],da+512*h+2*f,db+2*f);asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");};ptmq_wait(full0,0);issue(std::integral_constant<int,0>{});
#pragma unroll 1
for(int ib=0;ib<L;ib+=NS){const uint32_t bph=(uint32_t)((ib/NS)&1);ptmq_unroll([&](auto Jc){constexpr int J=decltype(Jc)::value;const int g=ib+J;if(g>=1&&g<L){ptmq_wait(full0+8*(J%NS),bph^(uint32_t)((J/NS)&1));issue(std::integral_constant<int,J%NS>{});asm volatile("wgmma.wait_group.sync.aligned 1;\n":::"memory");asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(empty0+8*((J+NS-1)%NS)):"memory");}},std::make_integer_sequence<int,NS>{});}asm volatile("wgmma.wait_group.sync.aligned 0;\n":::"memory");if(threadIdx.x==0)asm volatile("griddepcontrol.launch_dependents;":::"memory");const int pp=s>>1,rr=s&1,qq=1-pp;asm volatile("bar.sync 3, 256;":::"memory");asm volatile("barrier.cluster.wait.aligned;":::"memory");const uint32_t prank=rank^1u;if(tid==0)asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];"::"r"(ptmq_mapa(gobar,prank)):"memory");if(wg==qq){const uint32_t rrx=ptmq_mapa(rxbuf,prank),rrb=ptmq_mapa(rxbar,prank);
#pragma unroll
for(int k=0;k<9;++k){if(rr)asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(rrx+(uint32_t)((k*128+t128)*16)),"f"(d[0][4*k]),"f"(d[0][4*k+1]),"f"(d[0][4*k+2]),"f"(d[0][4*k+3]),"r"(rrb):"memory");else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(rrx+(uint32_t)((k*128+t128)*16)),"f"(d[1][4*k]),"f"(d[1][4*k+1]),"f"(d[1][4*k+2]),"f"(d[1][4*k+3]),"r"(rrb):"memory");}while(!ptmq_try_cl(rxbar,0)){}float4*ga=p.slots+((size_t)((tile*S+s)*S+(2*qq+rr))*9)*128+t128;
#pragma unroll
for(int k=0;k<9;++k){const float4 u=ptmq_lds4(rxbuf+(uint32_t)((k*128+t128)*16));float4 v;if(rr)v=make_float4(d[1][4*k]+u.x,d[1][4*k+1]+u.y,d[1][4*k+2]+u.z,d[1][4*k+3]+u.w);else v=make_float4(d[0][4*k]+u.x,d[0][4*k+1]+u.y,d[0][4*k+2]+u.z,d[0][4*k+3]+u.w);ga[k*128]=v;}__syncwarp();if(lane==0)asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(p.cnt+b*32):"memory");return;}ptmq_wait(gobar,0);{const uint32_t rring_p=ptmq_mapa(rring,prank),rrb_p=ptmq_mapa(rrbar,prank);
#pragma unroll
for(int k=0;k<9;++k){if(rr)asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(rring_p+(uint32_t)((k*128+t128)*16)),"f"(d[0][4*k]),"f"(d[0][4*k+1]),"f"(d[0][4*k+2]),"f"(d[0][4*k+3]),"r"(rrb_p):"memory");else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(rring_p+(uint32_t)((k*128+t128)*16)),"f"(d[1][4*k]),"f"(d[1][4*k+1]),"f"(d[1][4*k+2]),"f"(d[1][4*k+3]),"r"(rrb_p):"memory");}}cbase=__shfl_sync(0xffffffffu,cbase,0);float a[36];
#pragma unroll
for(int i=0;i<36;++i)a[i]=rr?d[1][i]:d[0][i];const int src=2*qq+rr;
#ifndef PTMQ_NEG_NOWAIT
if(lane==0){while((int)(ptmq_ldacq(p.cnt+(tile*S+src)*32)-(cbase+4u))<0){}}
#endif
__syncwarp();float4 u[2][9];{const float4*rb=p.slots+((size_t)((tile*S+src)*S+s)*9)*128+t128;
#pragma unroll
for(int k=0;k<9;++k)u[0][k]=ptmq_ldg4(rb+k*128);}while(!ptmq_try_cl(rrbar,0)){}
#pragma unroll
for(int k=0;k<9;++k)u[1][k]=ptmq_lds4(rring+(uint32_t)((k*128+t128)*16));
#pragma unroll
for(int q=0;q<2;++q)
#pragma unroll
for(int k=0;k<9;++k){a[4*k]+=u[q][k].x;a[4*k+1]+=u[q][k].y;a[4*k+2]+=u[q][k].z;a[4*k+3]+=u[q][k].w;}const int mq=lane>>3,mk=lane&7;const uint32_t stg=base+(uint32_t)((16*wq+8*(mq&1)+mk)*PTMQ_OP);
#pragma unroll
for(int j=0;j+1<9;j+=2)ptmq_stm4(stg+(uint32_t)((8*(j+(mq>>1)))*2),ptmq_pk2(a[4*j],a[4*j+1]),ptmq_pk2(a[4*j+2],a[4*j+3]),ptmq_pk2(a[4*j+4],a[4*j+5]),ptmq_pk2(a[4*j+6],a[4*j+7]));ptmq_stm2(stg+(uint32_t)(64*2),ptmq_pk2(a[32],a[33]),ptmq_pk2(a[34],a[35]));asm volatile("bar.sync 1, 128;":::"memory");const int t0=64*s;for(int e=t128;e<64*9;e+=128){const int t=e/9,c=e%9;if(t0+t<p.m){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(base+(uint32_t)(t*PTMQ_OP+c*16)):"memory");*reinterpret_cast<uint4*>(p.y+(size_t)(t0+t)*PTMQ_N+tile*72+8*c)=v;}}}static PFN_cuTensorMapEncodeTiled_v12000 ptmq_enc(){static PFN_cuTensorMapEncodeTiled_v12000 e=nullptr;if(!e){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&e),12000,cudaEnableDefault,&q));}return e;}static void ptmq_map(CUtensorMap*m,const void*ptr,int inner,int outer,int bi,int bo){const cuuint64_t dims[2]={(cuuint64_t)inner,(cuuint64_t)outer};const cuuint64_t strides[1]={(cuuint64_t)inner*2};const cuuint32_t box[2]={(cuuint32_t)bi,(cuuint32_t)bo};const cuuint32_t es[2]={1,1};TORCH_CHECK(ptmq_enc()(m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS,"ptmq tensor map");}torch::Tensor ptmq_run(torch::Tensor x,torch::Tensor w,torch::Tensor slots,torch::Tensor cnt){const int m=x.size(0),k=x.size(1);TORCH_CHECK(k==8192&&w.size(0)==PTMQ_N&&w.size(1)==8192&&m>=1&&m<=256,"ptmq shape");static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(ptmq_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,PTMQ_SMEM));init=true;}auto y=torch::empty({m,PTMQ_N},x.options());CUtensorMap xm,wm;ptmq_map(&xm,x.data_ptr(),k,m,64,256);ptmq_map(&wm,w.data_ptr(),k,PTMQ_N,64,72);PtmqParams p;p.slots=(float4*)slots.data_ptr();p.cnt=(unsigned*)cnt.data_ptr();p.y=(bf16*)y.data_ptr();p.m=m;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(32*PTMQ_S);cfg.blockDim=dim3(384);cfg.dynamicSmemBytes=PTMQ_SMEM;cfg.stream=at::cuda::getCurrentCUDAStream();cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=2;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;cfg.attrs=at;cfg.numAttrs=1;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,ptmq_kernel,xm,wm,p));return y;}
"""
def _ptmq_source():defs="".join(f"#define {d} 1\n"for d in PTMQ_DEFS);return _PTMQ_CUDA.replace("@DEFS@",defs).replace("@WGMMA@",_ptmq_wgmma_src())
def ptmq_ext():
 global _PTMQ_EXT
 if _PTMQ_EXT is None:
  major,minor=_ptmq_torch.cuda.get_device_capability()
  if major!=9:raise RuntimeError("ptmq needs sm_90")
  saved=_ptmq_os.environ.get("TORCH_CUDA_ARCH_LIST");_ptmq_os.environ["TORCH_CUDA_ARCH_LIST"]="9.0a"
  try:src=_ptmq_source();tag=_ptmq_hashlib.sha1((_PTMQ_CPP+src).encode()).hexdigest()[:10];_PTMQ_EXT=_ptmq_load_inline(name=f"ptmq_{tag}",cpp_sources=_PTMQ_CPP,cuda_sources=src,functions=["ptmq_run"],extra_cuda_cflags=["-O3","-lineinfo"],extra_ldflags=["-lcuda"])
  finally:
   if saved is None:_ptmq_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_ptmq_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _PTMQ_EXT
def ptmq_run(x,pk):return _PTMQ_EXT.ptmq_run(x,pk["w"],pk["slots"],pk["cnt"])
def ptmq_pack(w,verify=None):
 verify=PTMQ_VERIFY if verify is None else verify
 try:
  if w.dtype!=_ptmq_torch.bfloat16 or tuple(w.shape)!=(2304,8192)or not w.is_cuda:return None
  w=w.contiguous()
  if w.data_ptr()%16:return None
  ptmq_ext();dev=w.device;pk={"w":w,"n":2304,"slots":_ptmq_torch.zeros(32*4*4*9*128*4,dtype=_ptmq_torch.float32,device=dev),"cnt":_ptmq_torch.zeros(128*32,dtype=_ptmq_torch.int32,device=dev)}
  if verify:
   gen=_ptmq_torch.Generator(device=dev).manual_seed(1234)
   for m in(256,129,200):
    x=_ptmq_torch.randn(m,8192,generator=gen,device=dev).to(_ptmq_torch.bfloat16)
    for _ in range(2):y=ptmq_run(x,pk)
    ref=x.double()@w.double().T;err=float(((y.double()-ref).norm()/ref.norm()).item())
    if not(err<2e-3)or not bool(_ptmq_torch.isfinite(y).all()):print(f"ptmq_pack: self check failed at m {m} (rel {err:.2e}); disabled",flush=True);return None
   _ptmq_torch.cuda.synchronize()
  return pk
 except Exception as e_:print(f"ptmq_pack: disabled ({type(e_).__name__}: {e_})",flush=True);return None
import hashlib as _ptm3_hashlib;import os as _ptm3_os;import torch as _ptm3_torch;from torch.utils.cpp_extension import load_inline as _ptm3_load_inline;_PTM3_CPP=r"""
#include <torch/extension.h>
torch::Tensor ptm3_run(torch::Tensor x,torch::Tensor w,int64_t mcf,int64_t ns,int64_t ep,int64_t pf);
"""
def _ptm3_wg():dregs=", ".join(f"%{i}"for i in range(64));cons=", ".join(f'"+f"(d[{i}])'for i in range(64));return("PTM3_DEV void ptm3_ss128(float* d, uint64_t da, uint64_t db) {\n"f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\n"\n'f'      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{dregs}}}, %64, %65, p, 1, 1, 0, 0;\\n}}\\n"\n'f'      : {cons}\n''      : "l"(da), "l"(db), "r"(1));\n}')
_PTM3_CU=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <utility>
typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define PTM3_DEV __device__ __forceinline__
template<class F,int... J>PTM3_DEV void ptm3_unroll(F&&f,std::integer_sequence<int,J...>){(f(std::integral_constant<int,J>{}),...);}PTM3_DEV uint32_t ptm3_sm(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}PTM3_DEV bool ptm3_try(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}PTM3_DEV void ptm3_wait(uint32_t b,uint32_t p){while(!ptm3_try(b,p)){}}PTM3_DEV uint32_t ptm3_mapa(uint32_t a,uint32_t r){uint32_t o;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(o):"r"(a),"r"(r));return o;}PTM3_DEV uint64_t ptm3_desc(uint32_t saddr){return((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}PTM3_DEV uint32_t ptm3_pk2(float a,float b){bf162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&h);}PTM3_DEV void ptm3_stm4t(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}
@WG@
template<int MCF,int NS,int L,int EP>__global__ void __launch_bounds__(384,1)ptm3_kernel(const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap wmap,const __grid_constant__ CUtensorMap ymap,bf16*__restrict__ y,const int N,const int pf){constexpr int R=128,T=128,XB=T*128,WB=R*128,SB=XB+WB;constexpr int MC=MCF&3;constexpr bool NCB=MCF&4;
#ifndef PTM3_NEG_LOCAL
constexpr int NEMP=MC?16:8;
#else
constexpr int NEMP=8;
#endif
constexpr int PITCH=R*2+16;constexpr int NB=L/NS,TL=L%NS;static_assert(MC<=1&&SB%1024==0&&NB>=1,"layout");extern __shared__ __align__(1024)uint8_t ptm3_dsm[];__shared__ __align__(8)uint64_t bars[2*NS];const uint32_t base=(ptm3_sm(ptm3_dsm)+1023u)&~1023u,full0=ptm3_sm(bars),empty0=full0+8*NS;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,b=blockIdx.x;uint32_t rank=0;if(MC)asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(rank));const int row0=(b>>1)*128,tok0=(b&1)*128;if(warp==8){if(lane==0){asm volatile("prefetch.tensormap [%0];"::"l"(&wmap):"memory");asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");for(int i=0;i<pf;++i)asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global [%0, {%1, %2}];"::"l"(&wmap),"r"(i*64),"r"(row0+(MC?(int)rank*(R/2):0)):"memory");for(int i=0;i<NS;++i){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(full0+8*i));asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(empty0+8*i),"n"(NEMP));}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncwarp();asm volatile("bar.arrive 2, 384;":::"memory");}else{asm volatile("bar.sync 2, 384;":::"memory");}if(MC)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");if(warp>=8){asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");if(MC)asm volatile("barrier.cluster.wait.aligned;":::"memory");if(warp==8){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));for(int g=0;g<L;++g){const int sl=g%NS;if(g>=NS)ptm3_wait(empty0+8*sl,((g/NS)&1)^1);if(lane==0){const uint32_t fb=full0+8*sl,dst=base+sl*SB;const int kx=g*64;asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(fb),"r"(SB):"memory");if(MC)asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;"::"r"(dst+XB+rank*(WB/2)),"l"(&wmap),"r"(kx),"r"(row0+(int)rank*(R/2)),"r"(fb),"h"((unsigned short)3),"l"(pol):"memory");else asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(dst+XB),"l"(&wmap),"r"(kx),"r"(row0),"r"(fb):"memory");asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(dst),"l"(&xmap),"r"(kx),"r"(tok0),"r"(fb):"memory");}__syncwarp();}}if(MC&&!NCB){asm volatile("barrier.cluster.arrive.aligned;":::"memory");asm volatile("barrier.cluster.wait.aligned;":::"memory");}return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");const int wg=warp>>2,wq=warp&3;float d[64];
#pragma unroll
for(int i=0;i<64;++i){d[i]=0.f;asm volatile("":"+f"(d[i]));}if(MC)asm volatile("barrier.cluster.wait.aligned;":::"memory");const uint32_t rempty=MC?ptm3_mapa(empty0,rank^1u):0u;const uint64_t dbase=ptm3_desc(base),doffA=(uint64_t)(512*wg);auto issue=[&](auto SLc){constexpr int SL=decltype(SLc)::value;const uint64_t da=dbase+(uint64_t)((SL*SB+XB)>>4)+doffA,db=dbase+(uint64_t)((SL*SB)>>4);asm volatile("wgmma.fence.sync.aligned;\n":::"memory");
#pragma unroll
for(int f=0;f<4;++f)ptm3_ss128(d,da+2*f,db+2*f);asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");};auto rel=[&](uint32_t bar,uint32_t rem){
#ifdef PTM3_NEG_LOCAL
rem=0u;
#endif
if(MC)asm volatile("{\n.reg .pred q, r;\nsetp.eq.u32 q, %2, 0;\nsetp.ne.and.u32 r, %3, 0, q;\n@q mbarrier.arrive.shared::cta.b64 _, [%0];\n""@r mbarrier.arrive.shared::cluster.b64 _, [%1];\n}"::"r"(bar),"r"(rempty+(bar-empty0)),"r"(lane),"r"(rem):"memory");else asm volatile("{\n.reg .pred q;\nsetp.eq.u32 q, %1, 0;\n@q mbarrier.arrive.shared::cta.b64 _, [%0];\n}"::"r"(bar),"r"(lane):"memory");};ptm3_unroll([&](auto Jc){constexpr int J=decltype(Jc)::value;ptm3_wait(full0+8*J,0u);issue(std::integral_constant<int,J>{});if constexpr(J>0){asm volatile("wgmma.wait_group.sync.aligned 1;\n":::"memory");rel(empty0+8*(J-1),1u);}},std::make_integer_sequence<int,NS>{});auto step=[&](auto Jc,uint32_t par,int g){constexpr int J=decltype(Jc)::value;
#ifdef PTM3_AMP
if(J==0&&rank==1)__nanosleep(PTM3_AMP);
#endif
ptm3_wait(full0+8*J,par);issue(std::integral_constant<int,J>{});asm volatile("wgmma.wait_group.sync.aligned 1;\n":::"memory");rel(empty0+8*((J+NS-1)%NS),NCB?(uint32_t)(g<=L-NS):1u);};
#pragma unroll 1
for(int ib=1;ib<NB;++ib){const uint32_t bph=(uint32_t)(ib&1);ptm3_unroll([&](auto Jc){step(Jc,bph,ib*NS+decltype(Jc)::value);},std::make_integer_sequence<int,NS>{});}ptm3_unroll([&](auto Jc){step(Jc,(uint32_t)(NB&1),NB*NS+decltype(Jc)::value);},std::make_integer_sequence<int,TL>{});asm volatile("wgmma.wait_group.sync.aligned 0;\n":::"memory");if(threadIdx.x==0)asm volatile("griddepcontrol.launch_dependents;":::"memory");const int mq=lane>>3,mk=lane&7;asm volatile("bar.sync 1, 256;":::"memory");if constexpr(EP==0){const uint32_t stg=base+(uint32_t)((64*wg+16*wq+8*(mq&1))*2+mk*PITCH);
#pragma unroll
for(int jj=0;jj<16;jj+=2)ptm3_stm4t(stg+(uint32_t)((8*(jj+(mq>>1)))*PITCH),ptm3_pk2(d[4*jj],d[4*jj+1]),ptm3_pk2(d[4*jj+2],d[4*jj+3]),ptm3_pk2(d[4*jj+4],d[4*jj+5]),ptm3_pk2(d[4*jj+6],d[4*jj+7]));asm volatile("bar.sync 1, 256;":::"memory");
#pragma unroll 4
for(int ee=tid;ee<T*R/8;ee+=256){const int t=ee>>4,c=ee&15;uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(base+(uint32_t)(t*PITCH+c*16)):"memory");*reinterpret_cast<uint4*>(y+(size_t)(tok0+t)*N+row0+8*c)=v;}}else{const uint32_t box=base+(uint32_t)(wg*16384);
#pragma unroll
for(int jj=0;jj<16;jj+=2){const int t=8*(jj+(mq>>1))+mk;ptm3_stm4t(box+(uint32_t)(t*128+(((2*wq+(mq&1))^mk)<<4)),ptm3_pk2(d[4*jj],d[4*jj+1]),ptm3_pk2(d[4*jj+2],d[4*jj+3]),ptm3_pk2(d[4*jj+4],d[4*jj+5]),ptm3_pk2(d[4*jj+6],d[4*jj+7]));}asm volatile("fence.proxy.async.shared::cta;":::"memory");asm volatile("bar.sync 1, 256;":::"memory");if((tid&127)==0){asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"::"l"(&ymap),"r"(row0+64*wg),"r"(tok0),"r"(box):"memory");asm volatile("cp.async.bulk.commit_group;":::"memory");asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");}}if(MC&&!NCB){asm volatile("barrier.cluster.arrive.aligned;":::"memory");asm volatile("barrier.cluster.wait.aligned;":::"memory");}}static PFN_cuTensorMapEncodeTiled_v12000 ptm3_enc(){static PFN_cuTensorMapEncodeTiled_v12000 e=nullptr;if(!e){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&e),12000,cudaEnableDefault,&q));}return e;}static void ptm3_map(CUtensorMap*m,void*ptr,int inner,int outer,int bi,int bo){const cuuint64_t dims[2]={(cuuint64_t)inner,(cuuint64_t)outer};const cuuint64_t strides[1]={(cuuint64_t)inner*2};const cuuint32_t box[2]={(cuuint32_t)bi,(cuuint32_t)bo};const cuuint32_t es[2]={1,1};TORCH_CHECK(ptm3_enc()(m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,ptr,dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS);}template<int MCF,int NS,int L,int EP>static void ptm3_launch(const torch::Tensor&x,const torch::Tensor&w,torch::Tensor&y,int pf){constexpr int SMEM=NS*32768+1024;static_assert(SMEM<=227*1024&&128*(128*2+16)<=NS*32768,"smem");static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(ptm3_kernel<MCF,NS,L,EP>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));init=true;}const int k=(int)x.size(1),m=(int)x.size(0),n=(int)w.size(0);CUtensorMap xm,wm,ym;ptm3_map(&xm,x.data_ptr(),k,m,64,128);ptm3_map(&wm,w.data_ptr(),k,n,64,(MCF&3)?64:128);ptm3_map(&ym,y.data_ptr(),n,m,64,128);cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)(n/128)*2);cfg.blockDim=dim3(384);cfg.dynamicSmemBytes=SMEM;cfg.stream=at::cuda::getCurrentCUDAStream();cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=(MCF&3)?2:1;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;cfg.attrs=at;cfg.numAttrs=1;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,ptm3_kernel<MCF,NS,L,EP>,xm,wm,ym,(bf16*)y.data_ptr(),n,pf));}torch::Tensor ptm3_run(torch::Tensor x,torch::Tensor w,int64_t mcf,int64_t ns,int64_t ep,int64_t pf){TORCH_CHECK(x.dim()==2&&w.dim()==2&&x.size(0)==256&&x.size(1)==w.size(1)&&x.size(1)%64==0&&
w.size(0)%128==0&&w.size(0)/128*2<=132&&x.scalar_type()==at::kBFloat16&&
w.scalar_type()==at::kBFloat16&&x.is_contiguous()&&w.is_contiguous(), "ptm3_run: unsupported operands");
auto y=torch::empty({x.size(0),w.size(0)},x.options());const int L=(int)(x.size(1)/64);
#define PTM3_I(M_, N_, E_, L_) if (mcf == M_ && ns == N_ && ep == E_ && L == L_) { ptm3_launch<M_, N_, L_, E_>(x, w, y, (int)pf); return y; }
@INST@
#undef PTM3_I
TORCH_CHECK(false,"ptm3_run: no instance");return y;}
""";PTM3_INSTANCES=((5,6,1,16),);PTM3_ROUTES={('o',8192,1024):(5,6,1,2)};_PTM3_EXT=None;PTM3_GATE_DEFS=""
def _ptm3_source():return PTM3_GATE_DEFS+(_PTM3_CU.replace("@WG@",_ptm3_wg()).replace("@INST@","\n  ".join(f"PTM3_I({mcf}, {ns}, {ep}, {l})"for mcf,ns,ep,l in PTM3_INSTANCES)))
def ptm3_ext():
 global _PTM3_EXT
 if _PTM3_EXT is None:
  major,minor=_ptm3_torch.cuda.get_device_capability()
  if major!=9:raise RuntimeError("ptm3 needs sm_90a")
  saved=_ptm3_os.environ.get("TORCH_CUDA_ARCH_LIST");_ptm3_os.environ["TORCH_CUDA_ARCH_LIST"]=f"{major}.{minor}a"
  try:src=_ptm3_source();tag=_ptm3_hashlib.sha1((_PTM3_CPP+src).encode()).hexdigest()[:10];_PTM3_EXT=_ptm3_load_inline(name=f"ptm3_{major}{minor}_{tag}",cpp_sources=_PTM3_CPP,cuda_sources=src,functions=["ptm3_run"],extra_cuda_cflags=["-O3","-lineinfo"])
  finally:
   if saved is None:_ptm3_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_ptm3_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _PTM3_EXT
def ptm3_pack(w,cfg):
 try:
  mcf,ns,ep,pf=cfg
  if w.dtype!=_ptm3_torch.bfloat16 or w.dim()!=2 or not w.is_cuda:return None
  w=w.contiguous();n,k=w.shape
  if k%64 or n%128 or(n//128)*2>132 or(mcf,ns,ep,k//64)not in PTM3_INSTANCES:return None
  e=ptm3_ext();pk={"w":w,"n":n,"k":k,"cfg":(mcf,ns,ep,pf)};g=_ptm3_torch.Generator(device=w.device).manual_seed(1234);x=_ptm3_torch.randn(256,k,device=w.device,generator=g).to(_ptm3_torch.bfloat16);rows=_ptm3_torch.arange(0,256,8,device=w.device);cols=(rows*37+5)%k;x[rows]=0;x[rows,cols]=8.0;y=e.ptm3_run(x,w,mcf,ns,ep,pf);y2=e.ptm3_run(x,w,mcf,ns,ep,pf);ref=x.double()@w.double().T;err=((y.double()-ref).norm()/ref.norm()).item();exact=_ptm3_torch.equal(y[rows],(8.0*w[:,cols].float()).T.to(_ptm3_torch.bfloat16));same=_ptm3_torch.equal(y,y2)
  if not(err<2e-3)or not exact or not same:print(f"ptm3_pack: disabled (verify err {err:.2e}, one-hot exact {exact}, repeat identical {same})",flush=True);return None
  return pk
 except Exception as e_:print(f"ptm3_pack: disabled ({type(e_).__name__}: {e_})",flush=True);return None
def ptm3_run(x,pk):return _PTM3_EXT.ptm3_run(x,pk["w"],*pk["cfg"])
PCX_ITEMS=['po','pq'];PCX_ORDER='pr';PCX_MINT,PCX_MAXT=129,256;PCX_QMIN=256;_pcx_prev_prepare=prepare
def prepare(weights):
 st=_pcx_prev_prepare(weights)
 if"pp"in PCX_ITEMS and st.get("bpb_pr_pool")is not None:
  try:r=bpr_pack(weights["router"])
  except Exception as e:print(f"pcx bpr_pack failed ({e})",flush=True);r=None
  st["bpb_pr_pool"]["pcx"]=(pcut_pack(weights["pooler"],PCUT_ROUTES["pooler"]),r)
 if"pq"in PCX_ITEMS:st["pcx_q"]=_l_try(ptmq_pack,weights["qkv_gate"])
 if"po"in PCX_ITEMS:w=weights["o"];st["pcx_o"]=_l_try(ptm3_pack,w,PTM3_ROUTES[("o",8192,1024)])if tuple(w.shape)==(8192,1024)else None
 return st
_pcx_prev_bpr=bpb_pooler_router
def bpb_pooler_router(x,pw,pr,n=None,pdl=False):
 c=pw.get("pcx")
 if(c is not None and c[0]is not None and c[1]is not None and PCX_MINT<=x.shape[0]<=PCX_MAXT and(n is None or n==4096)and x.is_contiguous()and x.data_ptr()%16==0):
  if PCX_ORDER=="rp":lg=bpr_router(x,c[1]);return pcut_run(x,c[0]),lg
  p=pcut_run(x,c[0]);return p,bpr_router(x,c[1])
 return _pcx_prev_bpr(x,pw,pr,n,pdl)
_pcx_prev_l_proj=_l_proj
def _l_proj(x,state,name):
 t=x.shape[0]
 if PCX_MINT<=t<=PCX_MAXT and x.is_contiguous()and x.data_ptr()%16==0 and x.dtype==torch.bfloat16:
  if name=="qkv"and t>=PCX_QMIN and state.get("pcx_q")is not None:return ptmq_run(x,state["pcx_q"])
  if name=="o"and t==256 and state.get("pcx_o")is not None and x.shape[1]==1024:return ptm3_run(x,state["pcx_o"])
 return _pcx_prev_l_proj(x,state,name)
_POOL_ORDER=("moe_ext","ptmq_ext","ptm3_ext","pjr_ext","prs_ls_ext","prw_ext","bpb_ext","bpc_ext","dlf_ext","d32_ext","dl_ext","bp_ext","dlg_ext")
def build_all():
 import concurrent.futures;fns=[globals()[n]for n in _POOL_ORDER if n in globals()and callable(globals()[n])and not(n=="prw_ext"and not globals().get("PRX_WG"))and not(n=="prs_ls_ext"and not globals().get("PRX_LS_MAXT"))and not(n=="bp_ext"and not globals().get("_L_HAS_BP"))];ad=list(AD_BUILDERS);fns=fns[:1]+ad+fns[1:]
 try:workers=int(os.environ.get("DL_BUILD_WORKERS","0"))
 except ValueError:workers=0
 if workers<=0:workers=min(16,os.cpu_count()or 1)
 major,minor=torch.cuda.get_device_capability();saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]=f"{major}.{minor}"+("a"if major==9 else"");err=[];import time as _t;tt={}
 def _run(fn):
  t0=_t.time()
  try:fn()
  except Exception as e:
   if fn.__name__ not in("ptmq_ext","ptm3_ext"):raise
   print(f"pcx build failed ({type(e).__name__}: {e}); routes fall back",flush=True)
  tt[fn.__name__]=_t.time()-t0
 w0=_t.time()
 try:
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers)as ex:
   futs=[ex.submit(_run,fn)for fn in fns]
   for fu in futs:
    try:fu.result()
    except Exception as e:err.append(e)
  top=sorted(tt.items(),key=lambda x:-x[1]);print(f"dl build: cpu_count {os.cpu_count()} workers {workers} exts {len(fns)} wall {_t.time() - w0:.1f} s sum {sum(tt.values()):.0f} s",flush=True);print("dl build top: "+" ".join(f"{k}={v:.0f}"for k,v in top[:8]),flush=True)
 finally:
  if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
  else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 if err:raise err[0]
import hashlib as _pjv_hashlib;import os as _pjv_os;import torch as _pjv_torch;from torch.utils.cpp_extension import load_inline as _pjv_load_inline;_PJV_CPP=r"""
#include <torch/extension.h>
torch::Tensor pjv_run(torch::Tensor x,torch::Tensor wp,torch::Tensor scale,torch::Tensor slots,torch::Tensor flags,torch::Tensor esc,torch::Tensor eofs,int64_t n,int64_t k,int64_t S,int64_t ns,int64_t pair,torch::Tensor tr);
"""
def _pjv_wgmma_src():dregs=", ".join(f"%{i}"for i in range(64));cons=", ".join(f'"+f"(d[{i}])'for i in range(64));return("DEV void pjv_wgmmaRS128(float* d, const uint32_t* a, uint64_t db) {\n"f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %69, 0;\\n"\n'f'      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{dregs}}}, {{%64, %65, %66, %67}}, %68, p, 1, 1, 0;\\n}}\\n"\n'f'      : {cons}\n''      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));\n}')
_PJV_CUDA=r"""@DEFS@
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <utility>
typedef unsigned long long u64;typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define DEV __device__ __forceinline__
template<class F,int... J>DEV void ppa_unroll(F&&f,std::integer_sequence<int,J...>){(f(std::integral_constant<int,J>{}),...);}DEV uint32_t pjv_smem(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}DEV void pjv_mbar_init(uint32_t bar,int cnt){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(cnt));}DEV void pjv_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}DEV bool pjv_try(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV void pjv_wait(uint32_t bar,uint32_t par){while(!pjv_try(bar,par)){}}DEV bool pjv_try_cl(uint32_t bar,uint32_t par){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");return ok;}DEV void pjv_wait_cl(uint32_t bar,uint32_t par){while(!pjv_try_cl(bar,par)){}}DEV void pjv_wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}DEV void pjv_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>DEV void pjv_wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}DEV uint64_t pjv_desc(uint32_t saddr){return((saddr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}
@WGMMA@
DEV uint4 pjv_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a):"memory");return v;}DEV float4 pjv_lds4f(uint32_t a){float4 v;asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(a):"memory");return v;}DEV void pjv_sts(uint32_t a,float v){asm volatile("st.shared.f32 [%0], %1;"::"r"(a),"f"(v):"memory");}DEV uint32_t pjv_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(sel));return r;}DEV uint32_t pjv_fixb(uint32_t v,uint32_t c38){uint32_t r;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(r):"r"(v),"n"(0x87878787),"r"(c38));return r;}DEV void pjv_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");}DEV void pjv_pin(uint32_t(&a)[4][4]){
#pragma unroll
for(int f=0;f<4;++f)asm volatile("":"+r"(a[f][0]),"+r"(a[f][1]),"+r"(a[f][2]),"+r"(a[f][3]));}DEV uint32_t pjv_pack2(float a,float b){bf162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&h);}DEV void pjv_st_out4(bf16*o,float4 v){asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(o),"r"(pjv_pack2(v.x,v.y)),"r"(pjv_pack2(v.z,v.w)):"memory");}DEV uint32_t pjv_mapa(uint32_t a,uint32_t rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(r):"r"(a),"r"(rank));return r;}
#define TR(i){}
#define TRL(i){}
#define TS(i){}
#define TSV(i,v){}
constexpr int PJV_WB=12288;constexpr int PJV_XS=16384;constexpr int PJV_SB=PJV_XS+PJV_WB;constexpr int PJV_XBUF=0;struct PjvParams{const uint8_t*wp;const float*scale;float*slots;unsigned*flags;const uint32_t*esc;const int*eofs;bf16*out;int m,n,k,nkb,S,xb;u64*tr;};DEV int pjv_first(int o,int S){return(o*16)/S;}template<int S_,int SP,int PPP>DEV void pjv_own_adds(float(&d)[64],uint32_t base,uint32_t rbuf,int tid){constexpr int F0=(SP*16)/S_,NCH=((SP+1)*16)/S_-F0;float4 u[S_-1][NCH];
#pragma unroll
for(int pp=0;pp<S_-1;++pp)
#pragma unroll
for(int q=0;q<NCH;++q){const uint32_t a=pp==PPP?rbuf+q*4096+tid*16:base+(pp*NCH+q)*4096+tid*16;asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(u[pp][q].x),"=f"(u[pp][q].y),"=f"(u[pp][q].z),"=f"(u[pp][q].w):"r"(a));}
#pragma unroll
for(int pp=0;pp<S_-1;++pp)
#pragma unroll
for(int q=0;q<NCH;++q){d[4*(F0+q)]+=u[pp][q].x;d[4*(F0+q)+1]+=u[pp][q].y;d[4*(F0+q)+2]+=u[pp][q].z;d[4*(F0+q)+3]+=u[pp][q].w;}}template<int S_,int SP,bool PR>DEV void pjv_own_adds_p(float(&d)[64],uint32_t base,uint32_t rbuf,int tid){constexpr int O=SP^1,PPP=PR?O-(O>SP):-1;pjv_own_adds<S_,SP,PPP>(d,base,rbuf,tid);}
#define PTC_FS 32
#define PTC_ROT 1
DEV float4 ptc_ldg4(const float4*a){float4 v;asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(a));return v;}template<int S_,int CL_,int R_>__host__ __device__ constexpr int ptc_rd(int e,int o){return CL_==3?((o==(e^2))?0:(R_-1)):((((o-e+S_)%S_)-1)*R_)/(S_-1);}
#ifndef PJV_BXQ
#define PJV_BXQ 1
#endif
template<int S_,int CL_>__host__ __device__ constexpr bool pjv_bx(){return PJV_BXQ&&S_==7&&CL_==1;}DEV float2 pjv_unbf2(uint32_t v){return make_float2(__uint_as_float(v<<16),__uint_as_float(v&0xFFFF0000u));}template<int S_,int CL_>__host__ __device__ constexpr bool ptc_glob(int e,int o){return o!=e&&!(CL_==3&&o==(e^1));}template<int S_,int CL_,int R_>__host__ __device__ constexpr int ptc_ki(int sp,int r,int pr){int c=0;for(int x=0;x<S_;++x)if(ptc_glob<S_,CL_>(sp,x)&&(ptc_rd<S_,CL_,R_>(x,sp)<r||(ptc_rd<S_,CL_,R_>(x,sp)==r&&x<pr)))++c;return c;}template<int NCH>DEV void ptc_ep(const float*e,const PjvParams&p,int tile,int tid,uint32_t stg,float s0,float s1,int tok0){constexpr int ROWB=272;const int warp=tid>>5,lane=tid&31;const int fb=64*(warp>>2)+16*(warp&3),mi=lane>>3,rr=lane&7;ppa_unroll([&](auto Qc){constexpr int q=2*decltype(Qc)::value;constexpr int j=q;const uint32_t r0=pjv_pack2(e[4*j]*s0,e[4*j+1]*s0),r1=pjv_pack2(e[4*j+2]*s1,e[4*j+3]*s1);if constexpr(q+1<NCH){const uint32_t r2=pjv_pack2(e[4*j+4]*s0,e[4*j+5]*s0),r3=pjv_pack2(e[4*j+6]*s1,e[4*j+7]*s1);const uint32_t a=stg+(8*(q+(mi>>1))+rr)*ROWB+2*(fb+8*(mi&1));asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}else{const uint32_t a=stg+(8*q+rr)*ROWB+2*(fb+8*(mi&1));asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"::"r"(a),"r"(r0),"r"(r1):"memory");}},std::make_integer_sequence<int,(NCH+1)/2>{});if(tid==0)TS(20)asm volatile("bar.sync 1, 256;":::"memory");const int ntk=min(8*NCH,p.m-tok0);bf16*const ob=p.out+(size_t)tok0*p.n+(size_t)tile*128;
#pragma unroll
for(int it=0;it<NCH/2+1;++it){const int i=tid+256*it,tl=i>>4,c=i&15;if(tl<ntk){const uint4 v=pjv_lds128(stg+tl*ROWB+16*c);asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"::"l"(ob+(size_t)tl*p.n+8*c),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}}}template<int S_,int SP,int CL_,int R_>DEV void ptc_tail(float(&d)[64],const PjvParams&p,int tile,int tid,unsigned g0,uint32_t base,uint32_t rbuf,uint32_t pbar,float s0,float s1,uint32_t zbar){constexpr int F0=(SP*16)/S_,NCH=((SP+1)*16)/S_-F0;float4*const sl=reinterpret_cast<float4*>(p.slots)+(size_t)tile*(S_-1)*16*256;constexpr bool BX=pjv_bx<S_,CL_>();uint2*const sl2=reinterpret_cast<uint2*>(p.slots)+(size_t)tile*(S_-1)*16*256;(void)sl2;unsigned*const fl=p.flags+tile*8*PTC_FS;const int lane=tid&31;auto dsmem_push=[&](){};ppa_unroll([&](auto Rc){constexpr int r=decltype(Rc)::value;ppa_unroll([&](auto Jc){constexpr int j=decltype(Jc)::value;constexpr int o=((j+1)*S_-1)>>4;if constexpr(ptc_glob<S_,CL_>(SP,o)&&ptc_rd<S_,CL_,R_>(SP,o)==r){constexpr int fo=(o*16)/S_,no=((o+1)*16)/S_-fo;constexpr int unit=(S_-1)*fo+(SP-(SP>o))*no+(j-fo);if constexpr(BX)asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(sl2+(size_t)unit*256+tid),"r"(pjv_pack2(d[4*j],d[4*j+1])),"r"(pjv_pack2(d[4*j+2],d[4*j+3])):"memory");else asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(sl+(size_t)unit*256+tid),"f"(d[4*j]),"f"(d[4*j+1]),"f"(d[4*j+2]),"f"(d[4*j+3]):"memory");}},std::make_integer_sequence<int,16>{});if(r==0&&tid==0)TS(12)if constexpr(S_-1-(CL_==3)>0){__threadfence();__syncwarp();if(lane==0)asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;"::"l"(fl+SP*PTC_FS):"memory");}if(r==R_-1&&tid==0)TS(13)if(r==R_-1&&lane==0)TS(24+(tid>>5))},std::make_integer_sequence<int,R_>{});dsmem_push();constexpr int NP=S_-1-(CL_==3);float4 u[NP>0&&!BX?NP:1][NCH];uint2 u2[NP>0&&BX?NP:1][NCH];(void)u2;ppa_unroll([&](auto Rc){constexpr int r=decltype(Rc)::value;int mine=-1,cnt=0;ppa_unroll([&](auto Pc){constexpr int pr=decltype(Pc)::value;if constexpr(ptc_glob<S_,CL_>(SP,pr)&&ptc_rd<S_,CL_,R_>(pr,SP)==r){if(cnt==lane)mine=pr;++cnt;}},std::make_integer_sequence<int,S_>{});
#if !defined(PJV_NEG_NOFLAG)
const unsigned tgt=g0+8u*(r+1);bool ok;do{ok=true;if(mine>=0){unsigned v;asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(v):"l"(fl+mine*PTC_FS):"memory");ok=(int)(v-tgt)>=0;}}while(!__all_sync(0xffffffffu,ok));__syncwarp();
#else
(void)mine;
#endif
if(r==0&&tid==0)TS(16)ppa_unroll([&](auto Pc){constexpr int pr=decltype(Pc)::value;if constexpr(ptc_glob<S_,CL_>(SP,pr)&&ptc_rd<S_,CL_,R_>(pr,SP)==r){constexpr int pp=pr-(pr>SP);constexpr int ki=ptc_ki<S_,CL_,R_>(SP,r,pr);ppa_unroll([&](auto Qc){constexpr int q=decltype(Qc)::value;if constexpr(BX)asm volatile("ld.relaxed.gpu.global.v2.b32 {%0,%1}, [%2];":"=r"(u2[ki][q].x),"=r"(u2[ki][q].y):"l"(sl2+(size_t)((S_-1)*F0+pp*NCH+q)*256+tid));else u[ki][q]=ptc_ldg4(sl+(size_t)((S_-1)*F0+pp*NCH+q)*256+tid);},std::make_integer_sequence<int,NCH>{});}},std::make_integer_sequence<int,S_>{});},std::make_integer_sequence<int,R_>{});if constexpr(BX){
#pragma unroll
for(int i=0;i<NP;++i)
#pragma unroll
for(int q=0;q<NCH;++q)asm volatile("":"+r"(u2[i][q].x),"+r"(u2[i][q].y));}else{
#pragma unroll
for(int i=0;i<NP;++i)
#pragma unroll
for(int q=0;q<NCH;++q)asm volatile("":"+f"(u[i][q].x),"+f"(u[i][q].y),"+f"(u[i][q].z),"+f"(u[i][q].w));}if(tid==0)TS(17)
#pragma unroll
for(int i=0;i<NP;++i)
#pragma unroll
for(int q=0;q<NCH;++q){if constexpr(BX){const float2 a=pjv_unbf2(u2[i][q].x),b=pjv_unbf2(u2[i][q].y);d[4*(F0+q)]+=a.x;d[4*(F0+q)+1]+=a.y;d[4*(F0+q)+2]+=b.x;d[4*(F0+q)+3]+=b.y;}else{d[4*(F0+q)]+=u[i][q].x;d[4*(F0+q)+1]+=u[i][q].y;d[4*(F0+q)+2]+=u[i][q].z;d[4*(F0+q)+3]+=u[i][q].w;}}if(tid==0)TS(18)if(tid==0)TS(19)ptc_ep<NCH>(d+4*F0,p,tile,tid,base+73728,s0,s1,8*F0);}template<int S_,int CL_,int R_>DEV void ptc_tail_sw(float(&d)[64],const PjvParams&p,int tile,int sp,int tid,unsigned g0,uint32_t base,uint32_t rbuf,uint32_t pbar,float s0,float s1,uint32_t zbar){switch(sp){case 0:ptc_tail<S_,0,CL_,R_>(d,p,tile,tid,g0,base,rbuf,pbar,s0,s1,zbar);break;case 1:ptc_tail<S_,1,CL_,R_>(d,p,tile,tid,g0,base,rbuf,pbar,s0,s1,zbar);break;case 2:if constexpr(S_>2)ptc_tail<S_,2%S_,CL_,R_>(d,p,tile,tid,g0,base,rbuf,pbar,s0,s1,zbar);break;case 3:if constexpr(S_>3)ptc_tail<S_,3%S_,CL_,R_>(d,p,tile,tid,g0,base,rbuf,pbar,s0,s1,zbar);break;case 4:if constexpr(S_>4)ptc_tail<S_,4%S_,CL_,R_>(d,p,tile,tid,g0,base,rbuf,pbar,s0,s1,zbar);break;case 5:if constexpr(S_>5)ptc_tail<S_,5%S_,CL_,R_>(d,p,tile,tid,g0,base,rbuf,pbar,s0,s1,zbar);break;case 6:if constexpr(S_>6)ptc_tail<S_,6%S_,CL_,R_>(d,p,tile,tid,g0,base,rbuf,pbar,s0,s1,zbar);break;default:break;}}
#define PPA_NTH 320
template<int NS,int CL,int SS>
__global__ void __launch_bounds__(PPA_NTH,1)pjv_kernel(const __grid_constant__ CUtensorMap xmap,const PjvParams p){constexpr int RS=132;extern __shared__ __align__(1024)uint8_t pjv_dsm[];__shared__ __align__(8)uint64_t bars[2*NS+4];const uint32_t base=(pjv_smem(pjv_dsm)+1023u)&~1023u;const uint32_t full0=pjv_smem(bars),empty0=full0+8*NS,pbar=empty0+8*NS,rdy=pbar+8;const uint32_t zbar=rdy+16;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;constexpr int S=SS;const int tile=blockIdx.x/S,sp=blockIdx.x-tile*S;const int kb0=(sp*p.nkb)/S,nu=((sp+1)*p.nkb)/S-kb0;const int f0=pjv_first(sp,S),nch=pjv_first(sp+1,S)-f0,ntok=8*nch,tok0=8*f0;const uint8_t*src=p.wp+((size_t)tile*p.nkb+kb0)*PJV_WB;TR(0)constexpr uint32_t ESENT4=2047u<<21;uint4 e4=make_uint4(ESENT4,ESENT4,ESENT4,ESENT4);if(tid<256)e4=__ldg(reinterpret_cast<const uint4*>(p.esc)+(size_t)blockIdx.x*256+tid);uint64_t pol=0;
#define PPA_ISSUE(i_) { pjv_expect_tx(full0 + 8 * (i_), PJV_WB + p.xb); \
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" \
:: "r"(base + (i_) * PJV_SB), "l"(&xmap), "r"((kb0 + (i_)) * 64), "r"(0), "r"(full0 + 8 * (i_)) : "memory"); \
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" \
:: "r"(base + (i_) * PJV_SB + PJV_XS), "l"(src + (size_t)(i_) * PJV_WB), "r"(PJV_WB), "r"(full0 + 8 * (i_)), "l"(pol) : "memory"); }
if(warp==8){asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));if(lane==0){TS(3)asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");for(int s=0;s<NS;++s)pjv_mbar_init(full0+8*s,1);for(int s=0;s<NS;++s)pjv_mbar_init(empty0+8*s,256);pjv_mbar_init(pbar,1);pjv_mbar_init(rdy,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncwarp();asm volatile("bar.arrive 2, %0;"::"n"(PPA_NTH):"memory");if(lane==0){const int n0=nu<NS?nu:NS;for(int i=0;i<n0;++i){TS(32+i)PPA_ISSUE(i)if(i==0)TS(4)}}__syncwarp();}else{asm volatile("bar.sync 2, %0;"::"n"(PPA_NTH):"memory");}const float4 sc4=__ldg(reinterpret_cast<const float4*>(p.scale+(size_t)tile*128)+(tid&31));if constexpr(CL>=2)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");if(warp==8){unsigned gen8=0;if(CL!=2)asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(gen8):"l"(p.flags+(tile*8+sp)*PTC_FS));for(int i=NS;i<nu;++i){const int st=i%NS;if(i>=NS)pjv_wait(empty0+8*st,((i/NS)&1)^1);if(lane==0){pjv_expect_tx(full0+8*st,PJV_WB+p.xb);asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(base+st*PJV_SB),"l"(&xmap),"r"((kb0+i)*64),"r"(0),"r"(full0+8*st):"memory");asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(base+st*PJV_SB+PJV_XS),"l"(src+(size_t)i*PJV_WB),"r"(PJV_WB),"r"(full0+8*st),"l"(pol):"memory");}__syncwarp();}if(lane==0)asm volatile("griddepcontrol.launch_dependents;":::"memory");asm volatile("bar.sync 4, 288;":::"memory");return;if constexpr(CL!=2){
#ifndef PJV_NEG_NODS
if(lane==0)pjv_expect_tx(pbar,(S-1)*nch*4096);
#else
if(lane==0)pjv_expect_tx(pbar,(S-1-(CL==3))*nch*4096);
#endif
__syncwarp();if(lane<S-1&&!(CL==3&&lane+(lane>=sp)==(sp^1))){const int o=lane+(lane>=sp);const unsigned g=gen8+8u;unsigned v;
#ifndef PJV_NEG_NOFLAG
do{asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(v):"l"(p.flags+(tile*8+o)*PTC_FS):"memory");}while(v!=g);
#else
(void)g;(void)v;
#endif
asm volatile("fence.acq_rel.gpu;":::"memory");asm volatile("fence.proxy.async.global;":::"memory");const float4*sl=reinterpret_cast<const float4*>(p.slots)+(size_t)tile*(S-1)*16*256;asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(base+lane*nch*4096),"l"(sl+((size_t)(S-1)*f0+lane*nch)*256),"r"(nch*4096),"r"(pbar):"memory");}__syncwarp();if(lane==0)TRL(4)}return;}if(warp==9){unsigned gen9=0;if(CL!=2)asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(gen9):"l"(p.flags+(tile*8+sp)*PTC_FS));if constexpr(CL!=2){}return;}const int g8=lane>>2,q4=lane&3,g=warp>>2;const uint32_t c38=0x38383838u;unsigned g0=0;if constexpr(CL!=2)asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(g0):"l"(p.flags+(tile*8+sp)*PTC_FS));const float es0=__ldg(p.scale+(size_t)tile*128+64*g+16*(warp&3)+g8);const float es1=__ldg(p.scale+(size_t)tile*128+64*g+16*(warp&3)+g8+8);const uint32_t wl=PJV_XS+warp*1536+lane*16;float d[64];
#pragma unroll
for(int i=0;i<64;++i){d[i]=0.f;asm volatile("":"+f"(d[i]));}uint32_t a0[4][4],a1[4][4];
#pragma unroll
for(int f=0;f<4;++f)
#pragma unroll
for(int i=0;i<4;++i)a0[f][i]=a1[f][i]=0u;int ps=0,pph=0,is=0,rs=0,pt=0;constexpr uint32_t ESENT=ESENT4;uint32_t er0=e4.x,er1=e4.y,er2=e4.z,er3=e4.w;auto prep=[&](uint32_t(&a)[4][4]){pjv_wait(full0+8*ps,pph);const uint32_t wa=base+ps*PJV_SB+wl;const uint4 L0=pjv_lds128(wa),L1=pjv_lds128(wa+512),Hv=pjv_lds128(wa+1024);
#pragma unroll
for(int f=0;f<4;++f){const uint4 L=(f>>1)?L1:L0;const uint32_t H=f==0?Hv.x:f==1?Hv.y:f==2?Hv.z:Hv.w;const uint32_t Lp0=(f&1)?L.z:L.x,Lp1=(f&1)?L.w:L.y;const uint32_t Hf=pjv_fixb(H,c38),H4f=pjv_fixb(__funnelshift_r(H,H,4),c38);a[f][0]=pjv_prmt(Lp0,Hf,0x7150);a[f][1]=pjv_prmt(Lp0,H4f,0x7352);a[f][2]=pjv_prmt(Lp1,Hf,0x6140);a[f][3]=pjv_prmt(Lp1,H4f,0x6342);}while((er0>>21)==(uint32_t)pt){const uint32_t hi=(er0>>20)&1,sh=hi<<4;const uint32_t val=(er0&0xFFFFu)<<sh,keep=0xFFFF0000u>>sh;
#define PJV_PC(S_) case S_: a[S_ >> 2][S_ & 3] = (a[S_ >> 2][S_ & 3] & keep) | val; break;
switch((er0>>16)&15){PJV_PC(0)PJV_PC(1)PJV_PC(2)PJV_PC(3)PJV_PC(4)PJV_PC(5)PJV_PC(6)PJV_PC(7)PJV_PC(8)PJV_PC(9)PJV_PC(10)PJV_PC(11)PJV_PC(12)PJV_PC(13)PJV_PC(14)PJV_PC(15)}
#undef PJV_PC
er0=er1;er1=er2;er2=er3;er3=ESENT;}++pt;if(++ps==NS){ps=0;pph^=1;}};auto issue=[&](uint32_t(&a)[4][4]){const uint64_t db=pjv_desc(base+is*PJV_SB);pjv_wg_fence();
#pragma unroll
for(int f=0;f<4;++f)pjv_wgmmaRS128(d,a[f],db+2*f);pjv_wg_commit();if(++is==NS)is=0;};auto retire=[&](uint32_t(&a)[4][4]){pjv_pin(a);pjv_arrive(empty0+8*rs);if(++rs==NS)rs=0;};
#ifdef PJV_NEG_SLOW
if(sp&1){const u64 t0_=clock64();while(clock64()-t0_<7000ull){}}
#endif
constexpr int UB=(NS%2==0)?NS:2*NS;const uint64_t db0=pjv_desc(base);const uint32_t wa0=base+wl;uint32_t wa0p=wa0,c38p=c38;uint4 eL0,eL1,eHv;auto load_c=[&](auto SLc,uint32_t PH,int i){constexpr int SL=decltype(SLc)::value;asm volatile("":"+r"(wa0p),"+r"(c38p));pjv_wait(full0+8*SL,PH);const uint32_t wa=wa0p+SL*PJV_SB;eL0=pjv_lds128(wa);eL1=pjv_lds128(wa+512);eHv=pjv_lds128(wa+1024);};auto prep_c=[&](auto SLc,uint32_t PH,int i,uint32_t(&a)[4][4],auto ELc){constexpr int SL=decltype(SLc)::value;constexpr bool EL=decltype(ELc)::value;asm volatile("":"+r"(wa0p),"+r"(c38p));if constexpr(!EL)pjv_wait(full0+8*SL,PH);const uint32_t wa=wa0p+SL*PJV_SB;uint4 L0,L1,Hv;if constexpr(EL){L0=eL0;L1=eL1;Hv=eHv;}else{L0=pjv_lds128(wa);L1=pjv_lds128(wa+512);Hv=pjv_lds128(wa+1024);}
#pragma unroll
for(int f=0;f<4;++f){const uint4 L=(f>>1)?L1:L0;const uint32_t H=f==0?Hv.x:f==1?Hv.y:f==2?Hv.z:Hv.w;const uint32_t Lp0=(f&1)?L.z:L.x,Lp1=(f&1)?L.w:L.y;const uint32_t Hf=pjv_fixb(H,c38p),H4f=pjv_fixb(__funnelshift_r(H,H,4),c38p);a[f][0]=pjv_prmt(Lp0,Hf,0x7150);a[f][1]=pjv_prmt(Lp0,H4f,0x7352);a[f][2]=pjv_prmt(Lp1,Hf,0x6140);a[f][3]=pjv_prmt(Lp1,H4f,0x6342);}while((er0>>21)==(uint32_t)i){const uint32_t hi=(er0>>20)&1,sh=hi<<4;const uint32_t val=(er0&0xFFFFu)<<sh,keep=0xFFFF0000u>>sh;
#define PJV_PC(S_) case S_: a[S_ >> 2][S_ & 3] = (a[S_ >> 2][S_ & 3] & keep) | val; break;
switch((er0>>16)&15){PJV_PC(0)PJV_PC(1)PJV_PC(2)PJV_PC(3)PJV_PC(4)PJV_PC(5)PJV_PC(6)PJV_PC(7)PJV_PC(8)PJV_PC(9)PJV_PC(10)PJV_PC(11)PJV_PC(12)PJV_PC(13)PJV_PC(14)PJV_PC(15)}
#undef PJV_PC
er0=er1;er1=er2;er2=er3;er3=ESENT;}};auto issue_c=[&](auto SLc,uint32_t(&a)[4][4]){constexpr int SL=decltype(SLc)::value;const uint64_t db=db0+(uint64_t)((SL*PJV_SB)>>4);pjv_wg_fence();
#pragma unroll
for(int f=0;f<4;++f)pjv_wgmmaRS128(d,a[f],db+2*f);pjv_wg_commit();};prep_c(std::integral_constant<int,0>{},0u,0,a0,std::false_type{});TR(1)issue_c(std::integral_constant<int,0>{},a0);if(1<nu)prep_c(std::integral_constant<int,1%NS>{},(uint32_t)((1/NS)&1),1,a1,std::false_type{});
#pragma unroll 1
for(int ib=0;ib<nu;ib+=UB){const uint32_t bph=(uint32_t)((ib/NS)&1);ppa_unroll([&](auto Jc){constexpr int J=decltype(Jc)::value;const int i=ib+J;const uint32_t nph=bph^(uint32_t)(((J+1)/NS)&1);if(i>=1&&i<nu){uint32_t(&acur)[4][4]=*((J&1)?&a1:&a0);uint32_t(&aoth)[4][4]=*((J&1)?&a0:&a1);issue_c(std::integral_constant<int,J%NS>{},acur);pjv_wg_wait<1>();pjv_pin(aoth);pjv_arrive(empty0+8*((J+UB-1)%NS));if(i+1<nu)prep_c(std::integral_constant<int,(J+1)%NS>{},nph,i+1,aoth,std::false_type{});}},std::make_integer_sequence<int,UB>{});}pjv_wg_wait<0>();pjv_pin(a0);pjv_pin(a1);pjv_arrive(empty0+8*((nu-1)%NS));TR(10)uint32_t stg=base+73728;int npull=0;asm volatile("bar.sync 1, 256;":::"memory");asm volatile("bar.arrive 4, 288;":::"memory");TR(2)TR(11)if constexpr(CL==2){const uint32_t peer=sp^1;if(warp==0){asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");if(lane==0){pjv_expect_tx(pbar,32768);asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"::"r"(pjv_mapa(rdy,peer)):"memory");}}
#ifndef PJV_NEG_NORDY
pjv_wait_cl(rdy,0);
#endif
TR(3)const uint32_t ra=pjv_mapa(base+16*tid,peer),rb=pjv_mapa(pbar,peer);
#pragma unroll
for(int j=0;j<16;++j)if((j>>3)!=sp)asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra+4096*(j&7)),"f"(d[4*j]),"f"(d[4*j+1]),"f"(d[4*j+2]),"f"(d[4*j+3]),"r"(rb):"memory");
#ifndef PJV_NEG_NOWAIT
pjv_wait_cl(pbar,0);
#endif
TR(5)
#pragma unroll
for(int j=0;j<16;++j)if((j>>3)==sp){const float4 u=pjv_lds4f(base+4096*(j&7)+16*tid);d[4*j]+=u.x;d[4*j+1]+=u.y;d[4*j+2]+=u.z;d[4*j+3]+=u.w;}}if constexpr(CL!=2){ptc_tail_sw<S,CL,PTC_ROT>(d,p,tile,sp,tid,g0,base,base+NS*PJV_SB,pbar,es0,es1,zbar);return;}{const uint32_t a0s=stg+4*(2*q4*RS+64*g+16*(warp&3)+g8);
#pragma unroll
for(int j=0;j<16;++j)if(j>=f0&&j<f0+nch)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int e=0;e<2;++e)pjv_sts(a0s+4*((8*(j-f0)+e)*RS+8*h),d[4*j+2*h+e]);}TR(6)asm volatile("bar.sync 1, 256;":::"memory");const int ntk=min(ntok,p.m-tok0);bf16*const ob=p.out+(size_t)tok0*p.n+(size_t)tile*128;const int qd=tid&31;for(int tl=tid>>5;tl<ntk;tl+=8){float4 v=pjv_lds4f(stg+4*(tl*RS+4*qd));v.x*=sc4.x;v.y*=sc4.y;v.z*=sc4.z;v.w*=sc4.w;pjv_st_out4(ob+(size_t)tl*p.n+4*qd,v);}TR(7)}static PFN_cuTensorMapEncodeTiled_v12000 pjv_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&encode),12000,cudaEnableDefault,&q));TORCH_CHECK(q==cudaDriverEntryPointSuccess&&encode,"cuTensorMapEncodeTiled not available");}return encode;}
template<int NS,int CL,int SS>
static void pjv_launch(const CUtensorMap&map,const PjvParams&p,int grid,cudaStream_t stream){constexpr int SMEM=NS*PJV_SB+(CL==3?(SS==2?32768:16384):0)+1024;static_assert(SMEM<=227*1024-2048,"smem");static_assert(NS*PJV_SB>=73728+64*132*4,"staging");auto kern=pjv_kernel<NS,CL,SS>;static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));init=true;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(PPA_NTH);cfg.dynamicSmemBytes=SMEM;cfg.stream=stream;cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=CL>=2?2:1;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;cfg.attrs=at;cfg.numAttrs=1;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern,map,p));}torch::Tensor pjv_run(torch::Tensor x,torch::Tensor wp,torch::Tensor scale,torch::Tensor slots,torch::Tensor flags,torch::Tensor esc,torch::Tensor eofs,int64_t n,int64_t k,int64_t S,int64_t ns,int64_t pair,torch::Tensor tr){
TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.size(1)==k&&x.is_contiguous());
const int m=x.size(0);TORCH_CHECK(m>=1&&m<=128&&n%128==0&&k%64==0&&k<=8192&&S>=2&&S<=8&&(n/128)*S<=132,"pjv: shape");auto out=torch::empty({m,n},x.options());CUtensorMap map;const cuuint64_t dims[2]={(cuuint64_t)k,(cuuint64_t)m};const cuuint64_t strides[1]={(cuuint64_t)k*2};const int xrows=std::min(128,(m+7)/8*8);const cuuint32_t box[2]={64,(cuuint32_t)xrows};const cuuint32_t es[2]={1,1};const CUresult r=pjv_encode_fn()(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed");PjvParams p;p.wp=(const uint8_t*)wp.data_ptr();p.scale=scale.data_ptr<float>();p.slots=slots.data_ptr<float>();p.flags=(unsigned*)flags.data_ptr();p.esc=(const uint32_t*)esc.data_ptr();p.eofs=(const int*)eofs.data_ptr();p.out=(bf16*)out.data_ptr();p.m=m;p.n=n;p.k=k;p.nkb=k/64;p.S=S;p.xb=xrows*128;p.tr=tr.numel()?(u64*)tr.data_ptr():nullptr;cudaStream_t stream=at::cuda::getCurrentCUDAStream();const int grid=(n/128)*S;if(S==7&&ns==6&&!pair)pjv_launch<6,1,7>(map,p,grid,stream);else TORCH_CHECK(false,"pjv: no instance");return out;}
""".replace("@WGMMA@",_pjv_wgmma_src());_PJV_EXT=None;PJV_TR=None;PJV_MIN_M=33;PJV_MAX_M=128;PJV_EMAX=128;PJV_CFGS={(2304,8192):(7,6),(4096,8192):(4,6),(8192,4096):(2,6,1)};PPA_TL=False
if PPA_TL:PJV_CFGS={(4096,8192):(4,6)}
def pjv_ext():
 global _PJV_EXT
 if _PJV_EXT is None:
  major,minor=_pjv_torch.cuda.get_device_capability();arch=f"{major}.{minor}"+("a"if major==9 else"");saved=_pjv_os.environ.get("TORCH_CUDA_ARCH_LIST");_pjv_os.environ["TORCH_CUDA_ARCH_LIST"]=arch;defs=['PPA_PF','PPA_EFX','PPA_UL','PPA_UB1','PPA_PIN','PPA_RF','PTC_LP','PTC_EP','PTC_PADF','PTC_BL','PTC_NOEP2'];src="".join(f"\n#define {d_.replace('=', ' ')}"if"="in d_ else f"\n#define {d_} 1"for d_ in defs)+"\n";src=_PJV_CUDA.replace("@DEFS@",src)
  try:tag=_pjv_hashlib.sha1((_PJV_CPP+src).encode()).hexdigest()[:10];_PJV_EXT=_pjv_load_inline(name=f"pjv_proj_{major}{minor}_{tag}",cpp_sources=_PJV_CPP,cuda_sources=src,functions=["pjv_run"],extra_cuda_cflags=["-O3","-lineinfo","-Xptxas","-v"],verbose=False)
  finally:
   if saved is None:_pjv_os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:_pjv_os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _PJV_EXT
_PJV_C0=112;PJV_VERIFY=True
def _pjv_codes(w):
 u=w.contiguous().view(_pjv_torch.int16).to(_pjv_torch.int32)&0xFFFF;s=u>>15;e=(u>>7)&0xFF;mant=u&0x7F;base=(e.amax(dim=1)-15).clamp(min=0)
 if int(base.min())-_PJV_C0<-120 or int(base.max())-_PJV_C0>120:return None
 off=e-base[:,None];esc=off<0;z=_pjv_torch.zeros_like(off);return _pjv_torch.where(esc,z,off),_pjv_torch.where(esc,z,s),_pjv_torch.where(esc,z,mant),base,esc
def _pjv_layout(t,r16):n,k=t.shape;v=t.reshape(n//(16*r16),r16,2,8,k//64,2,2,2,4,2);return v.permute(0,4,1,5,3,8,6,7,2,9)
_PJV_HPOS={(0,0,0):8,(0,0,1):24,(1,0,0):0,(1,0,1):16,(0,1,0):12,(0,1,1):28,(1,1,0):4,(1,1,1):20}
def _pjv_compress(w,codes,r16=8):
 n,k=w.shape;dev=w.device;off,s,mant,base,esc=codes;lbyte=((off&1)<<7)|mant;lt=_pjv_layout(lbyte,r16);B,U=lt.shape[0],lt.shape[1];lt=lt.reshape(B,U,r16,2,32,16).to(_pjv_torch.uint8);hn=_pjv_layout(off>>1,r16).to(_pjv_torch.int64);hs=_pjv_layout(s,r16).to(_pjv_torch.int64);hw=_pjv_torch.zeros(B,U,r16,2,8,4,2,dtype=_pjv_torch.int64,device=dev)
 for(pp,hh,bb),pos in _PJV_HPOS.items():hw|=(hn[...,pp,hh,bb]<<pos)|(hs[...,pp,hh,bb]<<((pos+7)%32))
 hw=hw.permute(0,1,2,4,5,3,6).reshape(B,U,r16,32,4);hw32=_pjv_torch.where(hw>=2**31,hw-2**32,hw).to(_pjv_torch.int32);hb=hw32.contiguous().view(_pjv_torch.uint8).reshape(B,U,r16,512);packed=_pjv_torch.cat([lt.reshape(B,U,r16,1024),hb],dim=-1).contiguous().reshape(-1);scale=_pjv_torch.pow(2.0,(base-_PJV_C0).double()).float();return packed,scale
def _pjv_decode_ref(packed,scale,esc_rc,esc_w,n,k,r16=8):
 U=k//64;B=n//(16*r16);M32=0xFFFFFFFF;blk=packed.reshape(B,U,r16,1536);L=blk[...,:1024].reshape(B,U,r16,2,32,4,4).contiguous().view(_pjv_torch.int32).squeeze(-1).to(_pjv_torch.int64)&M32;H=blk[...,1024:].reshape(B,U,r16,32,4,4).contiguous().view(_pjv_torch.int32).squeeze(-1).to(_pjv_torch.int64)&M32
 def prmt(a,b,sel):
  src=[(a>>(8*i))&0xFF for i in range(4)]+[(b>>(8*i))&0xFF for i in range(4)];r=_pjv_torch.zeros_like(a)
  for pos in range(4):r|=src[(sel>>(4*pos))&7]<<(8*pos)
  return r
 out=_pjv_torch.zeros(B,U,r16,2,32,2,4,dtype=_pjv_torch.int64,device=packed.device)
 for s2 in range(2):
  for j in range(2):
   Hf=H[...,2*s2+j];H4=((Hf>>4)|(Hf<<28))&M32;Lp0,Lp1=L[...,s2,:,2*j],L[...,s2,:,2*j+1];regs=[prmt(Lp0,Hf,0x7150),prmt(Lp0,H4,0x7352),prmt(Lp1,Hf,0x6140),prmt(Lp1,H4,0x6342)]
   for i,v in enumerate(regs):out[...,s2,:,j,i]=(v&0x87FF87FF)|0x38003800
 lanes=_pjv_torch.stack([out&0xFFFF,(out>>16)&0xFFFF],dim=-1);lanes=lanes.reshape(B,U,r16,2,8,4,2,2,2,2);wq=lanes.permute(0,2,8,4,1,3,6,7,5,9).reshape(n,k);row,kk=esc_rc[:,0],esc_rc[:,1];assert bool((wq[row,kk]==0x3800).all()),"escape on a non-zero code";wq[row,kk]=esc_w;b_n=_pjv_torch.log2(scale.double()).round().long()+_PJV_C0;ex=(wq>>7)&0xFF;sh=(ex-_PJV_C0+b_n[:,None]);nz=(wq&0x7FFF)!=0;assert bool(((ex>0)|~nz).all()),"subnormal w' (not handled by the mirror)";return _pjv_torch.where(nz,(wq&0x807F)|(sh<<7),wq&0x8000)
PPA_EFX=True;PTC_PADF=True
def pjv_pack(w,S=None,ns=None,pair=None,verify=None):
 pjv_ext();verify=PJV_VERIFY if verify is None else verify;w=w.contiguous();n,k=w.shape
 if w.dtype!=_pjv_torch.bfloat16 or n%128 or k%64 or k>8192:return None
 cfg=PJV_CFGS.get((n,k),(None,7));S=cfg[0]if S is None else S;ns=cfg[1]if ns is None else ns
 if pair is None and len(cfg)>2:pair=cfg[2]
 if S is None or S<2 or S>8 or(n//128)*S>132 or ns not in(6,7,8)or(ns==6 and not(S==4 and(pair is None or pair))and not(S==7 and not pair)and not(S==2))or S not in(2,3,4,7)or(ns==8 and S==3)or(ns==8 and pair and S==4):return None
 if(S,ns,int(bool(pair)if pair is not None else S==4))not in{(2,6,1),(4,6,1),(7,6,0)}:return None
 codes=_pjv_codes(w)
 if codes is None:return None
 packed,scale=_pjv_compress(w,codes);dev=w.device;base,esc=codes[3],codes[4];ei=esc.nonzero();row,kk=ei[:,0],ei[:,1];tiles=n//128;nkb=k//64;recs=_pjv_torch.zeros(max(1,int(ei.shape[0])),dtype=_pjv_torch.int64,device=dev);eofs=_pjv_torch.zeros(tiles*S,257,dtype=_pjv_torch.int64,device=dev);wvb=_pjv_torch.zeros(0,dtype=_pjv_torch.int64,device=dev)
 if ei.shape[0]:
  wv=w[row,kk].double()*_pjv_torch.pow(2.0,(_PJV_C0-base[row]).double());wb16=wv.to(_pjv_torch.bfloat16)
  if not bool((wb16.double()==wv).all())or not bool(_pjv_torch.isfinite(wb16.double()).all()):return None
  wvb=wb16.view(_pjv_torch.int16).to(_pjv_torch.int64)&0xFFFF;bounds=_pjv_torch.tensor([(i*nkb)//S for i in range(S+1)],device=dev);kb=kk//64;sp=_pjv_torch.searchsorted(bounds[1:].contiguous(),kb,right=True);st=kb-bounds[sp]
  if int(st.max())>=127:return None
  cta=(row//128)*S+sp;r=row%128;c=kk%64;th=(r//16)*32+4*(r%8)+(c%8)//2;slot=4*(c//16)+(r//8)%2+2*((c//8)%2);rec=wvb|(slot<<16)|((c%2)<<20)|(st<<21);key=(cta*256+th)*128+st;order=_pjv_torch.argsort(key);recs=rec[order];cnt=_pjv_torch.bincount(cta*256+th,minlength=tiles*S*256).view(tiles*S,256);eofs[:,1:]=_pjv_torch.cumsum(cnt.reshape(-1),0).view(tiles*S,256);eofs[1:,0]=eofs[:-1,256];eofs[:,1:]=eofs[:,1:]
 if PPA_EFX:
  esc4=_pjv_torch.full((tiles*S*256,4),2047<<21,dtype=_pjv_torch.int64,device=dev)
  if ei.shape[0]:
   tg=(cta*256+th)[order];first=_pjv_torch.searchsorted(tg,tg);pos=_pjv_torch.arange(tg.numel(),device=dev)-first
   if int(pos.max())>=4:return None
   esc4[tg,pos]=recs
  recs=esc4.reshape(-1)
 if verify:
  orig=w.view(_pjv_torch.int16).to(_pjv_torch.int64)&0xFFFF
  try:ok=_zeq(_pjv_decode_ref(packed,scale,ei,wvb,n,k),orig)
  except AssertionError:ok=False
  if not ok:return None
 pair=(S==4)if pair is None else bool(pair);d={"n":n,"k":k,"w":w,"S":S,"ns":ns,"pair":int(pair),"wp":packed,"scale":scale.contiguous(),"slots":_pjv_torch.zeros(max(1,tiles*(S-1)*16*256*4),dtype=_pjv_torch.float32,device=dev),"flags":_pjv_torch.zeros(tiles*8*(32 if PTC_PADF else 1),dtype=_pjv_torch.int32,device=dev),"esc":recs.to(_pjv_torch.int32).contiguous()if False else _pjv_torch.where(recs>=2**31,recs-2**32,recs).to(_pjv_torch.int32).contiguous(),"eofs":eofs.to(_pjv_torch.int32).contiguous(),"nesc":int(ei.shape[0]),"empty":_pjv_torch.zeros(0,dtype=_pjv_torch.int64,device=dev)}
 if verify:
  wt=w.T.contiguous().view(_pjv_torch.int16);m=128;ar=_pjv_torch.arange(m,device=dev)
  for k0 in range(0,k,m):
   x=_pjv_torch.zeros(m,k,dtype=_pjv_torch.bfloat16,device=dev);x[ar,(k0+ar)%k]=1.0;y=_pjv_run(x,d)
   if not _zeq(y.view(_pjv_torch.int16),wt[(k0+ar)%k]):return None
 return d
def _pjv_run(x,pk):return _PJV_EXT.pjv_run(x,pk["wp"],pk["scale"],pk["slots"],pk["flags"],pk["esc"],pk["eofs"],pk["n"],pk["k"],pk["S"],pk["ns"],pk["pair"],PJV_TR if PJV_TR is not None else pk["empty"])
def pjv_proj(x,pk):
 m=x.shape[0]
 if pk is not None and PJV_MIN_M<=m<=PJV_MAX_M:return _pjv_run(x.contiguous(),pk)
 return x@pk["w"].T
PJV_CFGS={(2304,8192):(7,6)};_POOL_ORDER=_POOL_ORDER[:1]+("pjv_ext",)+tuple(n for n in _POOL_ORDER[1:]if n!="pjv_ext");_prx_prev_prepare_b=prepare
def prepare(weights):st=_prx_prev_prepare_b(weights);st["prx_pjv_qkv"]=_l_try(pjv_pack,weights["qkv_gate"]);return st
_prx_prev_l_proj_b=_l_proj
def _l_proj(x,state,name):
 if name=="qkv"and state.get("prx_pjv_qkv")is not None and PJV_MIN_M<=x.shape[0]<=PJV_MAX_M:return _pjv_run(x.contiguous(),state["prx_pjv_qkv"])
 return _prx_prev_l_proj_b(x,state,name)
DSP_MOE_G32=True;_dsp_prev_moe=moe_kernel_fn
def moe_kernel_fn(data,state):
 if DSP_MOE_G32 and data["hidden_states"].shape[0]==32 and data["config"].get("q",1)==1:return _d_base_kernel_fn(data,state)
 return _dsp_prev_moe(data,state)
HLD_G_MINT=457;_hld_prev_moe=moe_kernel_fn
def moe_kernel_fn(data,state):
 x=data["hidden_states"];m,cfg=x.shape[0],data["config"]
 if(m>=HLD_G_MINT)and cfg["local_count"]<=32 and"mod_g"in state:
  st,ls,nl=state["mod_g"],cfg["local_start"],cfg["local_count"];x=x.contiguous();ids=data["topk_ids"].to(torch.int32).contiguous();tw=data["topk_weights"].float().contiguous();out=torch.empty_like(x);c=-(-m//-(-m//256))
  for b0 in range(0,m,c):
   b1=min(m,b0+c);o=out[b0:b1]if b1==m else torch.empty_like(x[b0:b1]);_g_launch(st,x[b0:b1],ids[b0:b1],tw[b0:b1],o,ls,nl)
   if b1!=m:out[b0:b1].copy_(o)
  return out
 return _hld_prev_moe(data,state)
MWG_MB=512;_MWG_ED=(("MAXM=256,",f"MAXM={MWG_MB},"),("RQ==6","RQ>=6"),("16&&MAXK<=4&&","16&&"),("MAXK <= 4,","MAXK<=16,"),("mul=gk==1?65536:gk==2?32768:gk==3?21846:16384,tt=(o*mul)>>16","tt=o/gk"),("k==2?(me+1)>>1:k==3?((me+2)*21846)>>16:(me+3)>>2","(me+k-1)/k"),("MAXK<8","MAXK<32"),("<<3)|(unsigned)k","<<5)|(unsigned)k"),("&7u)","&31u)"))
def gb_ext():
 k=("gb",)+_mpdl_mode()
 if k not in _MPDL_CACHE:
  s=_g_source()
  for a,b in _MWG_ED:assert a in s;s=s.replace(a,b)
  s=_mpdl_patch(s,"g");_MPDL_CACHE[k]=load_inline(name="mwgb_"+hashlib.sha1((G_CPP_SRC+s).encode()).hexdigest()[:10],cpp_sources=G_CPP_SRC,cuda_sources=s,functions=["g_forward","g_tz_pool"],extra_cuda_cflags=["-O3","-lineinfo"])
 return _MPDL_CACHE[k]
_POOL_ORDER=_POOL_ORDER+("gb_ext",);_mwg_prev_prepare=prepare
def prepare(weights):
 global G_MAXR;s=_mwg_prev_prepare(weights);g=s["moe"].get("mod_g")
 if g is not None:
  r,o,z=MWG_MB*8,G_MAXR,torch.zeros;G_MAXR=r
  try:n=_g_sy_total()
  finally:G_MAXR=o
  b=dict(g,xs=z((r,4096),dtype=torch.bfloat16,device=g["xs"].device));b.update(inter=torch.zeros_like(b["xs"]),z=z((r,4096),device=b["xs"].device),zp=z((_dlt2_plan()[1][1]*r,4096),device=b["xs"].device),sync=torch.zeros_like(g["sync"][:1]).repeat(n),tzp=torch.empty(2*r*64*128,dtype=torch.uint8,device=b["xs"].device));gb_ext().g_tz_pool(b["xs"],b["inter"],b["tzp"],1);torch.cuda.synchronize();s["moe"]["mod_gb"]=b
 return s
_mwg_prev_moe=moe_kernel_fn
def moe_kernel_fn(data,state):
 global _G_EXT;x=data["hidden_states"];m,cfg=x.shape[0],data["config"];st=state.get("mod_gb")
 if m>256 and st is not None and cfg["local_count"]<=32:
  x=x.contiguous();ids=data["topk_ids"].to(torch.int32).contiguous();tw=data["topk_weights"].float().contiguous();out=torch.empty_like(x);c=MWG_MB if m<=MWG_MB+96 else-(-m//-(-m//MWG_MB));e,_G_EXT=_G_EXT,gb_ext()
  try:
   for b0 in range(0,m,c):
    b1=min(m,b0+c);o=out[b0:b1]if b1==m else torch.empty_like(x[b0:b1]);_g_launch(st,x[b0:b1],ids[b0:b1],tw[b0:b1],o,cfg["local_start"],cfg["local_count"])
    if b1!=m:out[b0:b1].copy_(o)
  finally:_G_EXT=e
  return out
 return _mwg_prev_moe(data,state)
VMO_AT8_B=(4,);_vmo_prev_att8_sup=ad_att8_supported
def ad_att8_supported(cfg):
 if cfg["batch"]in VMO_AT8_B:return(cfg["q_len"]==8 and not cfg["window"]and cfg["head_dim"]==64 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and cfg["num_kv_heads"]%2==0)
 return _vmo_prev_att8_sup(cfg)
MCQ_ON=("qkv","o","pooler","unpool");MCQ_I=((80,1,8,1,1,0),(128,1,7,0,1,0),(64,1,9,0,1,0),(72,0,12,1,1,1),(192,0,6,1,1,1),(144,0,8,1,1,1),(64,0,12,1,1,0),(72,0,12,1,1,0),(96,1,8,1,1,0));MCQ_R={'qkv':((154,175,6),(194,200,7),(240,255,3),(314,320,2),(384,448,2),(458,497,5),(513,560,0),(561,576,8),(673,704,4),(841,880,1)),'o':((65,113,2),(162,171,8))};_MCQ_CPP=r"""
#include <torch/extension.h>
torch::Tensor mcq_run(torch::Tensor x,torch::Tensor w,int64_t tn,int64_t mode,int64_t ns,int64_t early,int64_t ct,int64_t promo,int64_t xa);
""";_MCQ_CU=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <utility>
typedef __nv_bfloat16 bf16;typedef __nv_bfloat162 bf162;
#define MQD __device__ __forceinline__
template<class F,int... J>MQD void mq_unroll(F&&f,std::integer_sequence<int,J...>){(f(std::integral_constant<int,J>{}),...);}MQD uint32_t mq_sm(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}MQD void mq_wait(uint32_t bar,uint32_t par){uint32_t ok;do{asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar),"r"(par):"memory");}while(!ok);}MQD uint32_t mq_mapa(uint32_t a,uint32_t r){uint32_t o;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(o):"r"(a),"r"(r));return o;}MQD uint64_t mq_desc(uint32_t s){return((s&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}MQD uint32_t mq_pk2(float a,float b){bf162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&h);}MQD void mq_stm4t(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}MQD void mq_stm2t(uint32_t a,uint32_t r0,uint32_t r1){asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"::"r"(a),"r"(r0),"r"(r1):"memory");}template<int TN>MQD void mq_mma(float*d,uint64_t da,uint64_t db);MQD void mq_stm4(uint32_t a,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");}MQD void mq_stm2(uint32_t a,uint32_t r0,uint32_t r1){asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};"::"r"(a),"r"(r0),"r"(r1):"memory");}
@WG@
template<int TN,int MODE,int NS,int EARLY,int CT,int XA>__global__ void __launch_bounds__(384,1)mcq_kernel(const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap wmap,bf16*__restrict__ y,const int MA,const int MB,const int N,const int L,const int TT){constexpr int CC=CT%10,MCT=CT>=10?1:CT;constexpr int RW=MODE?128:64,WB=RW*128,XB=TN*128,SB=WB+XB,WPB=WB/MCT,WPR=RW/MCT;constexpr int NEMP=(MODE?8:4)*MCT,PITCH=XA?TN*2+16:RW*2+16,DR=TN/2;static_assert((!XA||CC==1)&&SB%1024==0&&WPB%1024==0&&(MODE||NS%2==0)&&TN%8==0&&TN<=256,"layout");extern __shared__ __align__(1024)uint8_t mq_dsm[];__shared__ __align__(8)uint64_t bars[2*NS];const uint32_t base=(mq_sm(mq_dsm)+1023u)&~1023u,full0=mq_sm(bars),empty0=full0+8*NS;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,b=blockIdx.x;const int TA=(int)gridDim.x/TT,ai=XA?b%TA:b/TT,bi=XA?b/TA:b%TT;const int row0=min(ai*RW,MA-RW),tok0=min(bi*TN,MB-TN);uint32_t rank=0;if(CC>1)asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(rank));if(warp==8){if(lane==0){asm volatile("prefetch.tensormap [%0];"::"l"(&wmap):"memory");asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");for(int i=0;i<NS;++i){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(full0+8*i));asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(empty0+8*i),"n"(NEMP));}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncwarp();asm volatile("bar.arrive 2, 384;":::"memory");}else{asm volatile("bar.sync 2, 384;":::"memory");}if(CC>1){asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");}if(warp>=8){asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");if(warp==8){const int wr=row0+(int)rank*WPR;
#pragma unroll 1
for(int ib=0;ib<L;ib+=NS){const uint32_t par=(uint32_t)(((ib/NS)&1)^1);mq_unroll([&](auto Sc){constexpr int SL=decltype(Sc)::value;const int g=ib+SL;if(g<L){if(g>=NS)mq_wait(empty0+8*SL,par);const uint32_t fb=full0+8*SL,dst=base+SL*SB;if constexpr(MCT==1)asm volatile("{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\n""@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n""@e cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%2], [%3, {%4, %5}], [%0];\n""@e cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%6], [%7, {%4, %8}], [%0];\n}"::"r"(fb),"n"(SB),"r"(dst),"l"(&wmap),"r"(g*64),"r"(wr),"r"(dst+WB),"l"(&xmap),"r"(tok0):"memory");else asm volatile("{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\n""@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n""@e cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%2], [%3, {%4, %5}], [%0], %9;\n""@e cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%6], [%7, {%4, %8}], [%0];\n}"::"r"(fb),"n"(SB),"r"(dst+rank*WPB),"l"(&wmap),"r"(g*64),"r"(wr),"r"(dst+WB),"l"(&xmap),"r"(tok0),"h"((unsigned short)((1<<MCT)-1)):"memory");}},std::make_integer_sequence<int,NS>{});}}if(CC>1){asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");}return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");const int wg=warp>>2,wq=warp&3,t128=tid&127;float d[DR];
#pragma unroll
for(int i=0;i<DR;++i){d[i]=0.f;asm volatile("":"+f"(d[i]));}const uint64_t dbase=mq_desc(base);auto rel=[&](uint32_t bar){if constexpr(MCT==1){asm volatile("{\n.reg .pred q;\nsetp.eq.u32 q, %1, 0;\n@q mbarrier.arrive.shared::cta.b64 _, [%0];\n}"::"r"(bar),"r"(lane):"memory");}else{if(lane<MCT)asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"::"r"(mq_mapa(bar,(uint32_t)lane)):"memory");}};auto cons=[&](auto WGc){constexpr int WG=decltype(WGc)::value;constexpr int ST=MODE?1:2;
#pragma unroll 1
for(int ib=0;ib<L;ib+=NS){const uint32_t par=(uint32_t)((ib/NS)&1);mq_unroll([&](auto Ic){constexpr int SL=(MODE?0:WG)+ST*decltype(Ic)::value;const int g=ib+SL;if(g<L){mq_wait(full0+8*SL,par);const uint64_t da=dbase+(uint64_t)((SL*SB+(MODE?WG*8192:0))>>4),db=dbase+(uint64_t)((SL*SB+WB)>>4);asm volatile("wgmma.fence.sync.aligned;\n":::"memory");
#pragma unroll
for(int f=0;f<4;++f)mq_mma<TN>(d,da+2*f,db+2*f);asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");if constexpr(EARLY){asm volatile("wgmma.wait_group.sync.aligned 0;\n":::"memory");rel(empty0+8*SL);}else{asm volatile("wgmma.wait_group.sync.aligned 1;\n":::"memory");if(g>=ST)rel(empty0+8*((SL+NS-ST)%NS));}}},std::make_integer_sequence<int,MODE?NS:NS/2>{});}};if(wg==0)cons(std::integral_constant<int,0>{});else cons(std::integral_constant<int,1>{});asm volatile("wgmma.wait_group.sync.aligned 0;\n":::"memory");if(tid==0)asm volatile("griddepcontrol.launch_dependents;":::"memory");asm volatile("bar.sync 3, 256;":::"memory");const int mq=lane>>3,mk=lane&7;uint32_t sb=base;bool st=true;if constexpr(MODE==0){if(wg==1){
#pragma unroll
for(int k=0;k<DR/4;++k)asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"::"r"(base+(uint32_t)((k*128+t128)*16)),"f"(d[4*k]),"f"(d[4*k+1]),"f"(d[4*k+2]),"f"(d[4*k+3]):"memory");asm volatile("bar.arrive 4, 256;":::"memory");st=false;}else{asm volatile("bar.sync 4, 256;":::"memory");
#pragma unroll
for(int k=0;k<DR/4;++k){float4 u;asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(u.x),"=f"(u.y),"=f"(u.z),"=f"(u.w):"r"(base+(uint32_t)((k*128+t128)*16)));d[4*k]+=u.x;d[4*k+1]+=u.y;d[4*k+2]+=u.z;d[4*k+3]+=u.w;}sb=base+(uint32_t)(TN*256);}}if(st){if constexpr(XA){const uint32_t stg=sb+(uint32_t)((64*wg+16*wq+8*(mq&1)+mk)*PITCH);
#pragma unroll
for(int jj=0;jj+1<TN/8;jj+=2)mq_stm4(stg+(uint32_t)((8*(jj+(mq>>1)))*2),mq_pk2(d[4*jj],d[4*jj+1]),mq_pk2(d[4*jj+2],d[4*jj+3]),mq_pk2(d[4*jj+4],d[4*jj+5]),mq_pk2(d[4*jj+6],d[4*jj+7]));if constexpr((TN/8)%2)mq_stm2(stg+(uint32_t)((8*(TN/8-1))*2),mq_pk2(d[4*(TN/8-1)],d[4*(TN/8-1)+1]),mq_pk2(d[4*(TN/8-1)+2],d[4*(TN/8-1)+3]));}else{const uint32_t stg=sb+(uint32_t)((64*wg+16*wq+8*(mq&1))*2+mk*PITCH);
#pragma unroll
for(int jj=0;jj+1<TN/8;jj+=2)mq_stm4t(stg+(uint32_t)((8*(jj+(mq>>1)))*PITCH),mq_pk2(d[4*jj],d[4*jj+1]),mq_pk2(d[4*jj+2],d[4*jj+3]),mq_pk2(d[4*jj+4],d[4*jj+5]),mq_pk2(d[4*jj+6],d[4*jj+7]));if constexpr((TN/8)%2)mq_stm2t(stg+(uint32_t)((8*(TN/8-1))*PITCH),mq_pk2(d[4*(TN/8-1)],d[4*(TN/8-1)+1]),mq_pk2(d[4*(TN/8-1)+2],d[4*(TN/8-1)+3]));}constexpr int NT=MODE?256:128;if constexpr(MODE)asm volatile("bar.sync 1, 256;":::"memory");else asm volatile("bar.sync 1, 128;":::"memory");const int ti=MODE?tid:t128;
#pragma unroll 4
for(int e=ti;e<TN*RW/8;e+=NT){constexpr int CW=XA?TN/8:RW/8;const int t=e/CW,c=e%CW;uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(sb+(uint32_t)(t*PITCH+c*16)):"memory");if constexpr(XA)*reinterpret_cast<uint4*>(y+(size_t)(row0+t)*N+tok0+8*c)=v;else*reinterpret_cast<uint4*>(y+(size_t)(tok0+t)*N+row0+8*c)=v;}}if(CC>1){asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");}}static PFN_cuTensorMapEncodeTiled_v12000 mq_enc(){static PFN_cuTensorMapEncodeTiled_v12000 e=nullptr;if(!e){cudaDriverEntryPointQueryResult q;C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&e),12000,cudaEnableDefault,&q));}return e;}static int mq_promo=2;static void mq_map(CUtensorMap*m,void*ptr,int inner,int outer,int bi,int bo){const cuuint64_t dims[2]={(cuuint64_t)inner,(cuuint64_t)outer};const cuuint64_t strides[1]={(cuuint64_t)inner*2};const cuuint32_t box[2]={(cuuint32_t)bi,(cuuint32_t)bo};const cuuint32_t es[2]={1,1};TORCH_CHECK(mq_enc()(m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,ptr,dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,(CUtensorMapL2promotion)mq_promo,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS,"mcq map");}template<int TN,int MODE,int NS,int EARLY,int CT,int XA>static void mq_launch(const torch::Tensor&x,const torch::Tensor&w,torch::Tensor&y){constexpr int RW=MODE?128:64,SB=RW*128+TN*128,SMEM=NS*SB+1024;static_assert(SMEM<=227*1024&&(XA?(MODE?128*(TN*2+16):TN*256+64*(TN*2+16)):(MODE?TN*(RW*2+16):TN*400))<=NS*SB,"smem");static bool init=false;if(!init){C10_CUDA_CHECK(cudaFuncSetAttribute(mcq_kernel<TN,MODE,NS,EARLY,CT,XA>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));init=true;}const int m=(int)x.size(0),k=(int)x.size(1),n=(int)w.size(0);const int ma=XA?m:n,mb=XA?n:m;TORCH_CHECK(ma>=RW&&mb>=TN&&(XA?n%TN==0:n%RW==0),"mcq: tile");constexpr int CC=CT%10,MCT=CT>=10?1:CT;int tt=(mb+TN-1)/TN;tt=(tt+CC-1)/CC*CC;const int ta=(ma+RW-1)/RW;CUtensorMap xm,wm;mq_map(&xm,XA?w.data_ptr():x.data_ptr(),k,mb,64,TN);mq_map(&wm,XA?x.data_ptr():w.data_ptr(),k,ma,64,RW/MCT);cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)(ta*tt));cfg.blockDim=dim3(384);cfg.dynamicSmemBytes=SMEM;cfg.stream=at::cuda::getCurrentCUDAStream();cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=CC;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;cfg.attrs=at;cfg.numAttrs=CC>1?1:0;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,mcq_kernel<TN,MODE,NS,EARLY,CT,XA>,xm,wm,(bf16*)y.data_ptr(),ma,mb,n,k/64,tt));}torch::Tensor mcq_run(torch::Tensor x,torch::Tensor w,int64_t tn,int64_t mode,int64_t ns,int64_t early,int64_t ct,int64_t promo,int64_t xa){TORCH_CHECK(x.dim()==2&&w.dim()==2&&x.size(1)==w.size(1)&&x.size(1)%64==0&&
x.scalar_type()==at::kBFloat16&&w.scalar_type()==at::kBFloat16&&x.is_contiguous()&&w.is_contiguous()&&
((uintptr_t)x.data_ptr())%16==0&&((uintptr_t)w.data_ptr())%16==0,"mcq_run: unsupported operands");mq_promo=(int)promo;auto y=torch::empty({x.size(0),w.size(0)},x.options());
#define MQ_I(T_,M_,N_,E_,C_,X_)if(tn==T_&&mode==M_&&ns==N_&&early==E_&&ct==C_&&xa==X_){mq_launch<T_,M_,N_,E_,C_,X_>(x,w,y);return y;}
((80, 1, 8, 1, 1, 0), (128, 1, 7, 0, 1, 0), (64, 1, 9, 0, 1, 0), (72, 0, 12, 1, 1, 1), (192, 0, 6, 1, 1, 1), (144, 0, 8, 1, 1, 1), (64, 0, 12, 1, 1, 0), (72, 0, 12, 1, 1, 0), (96, 1, 8, 1, 1, 0))
#undef MQ_I
TORCH_CHECK(false,"mcq_run: no instance");return y;}
"""
def _mcq_src():
 s=""
 for n in sorted({i[0]for i in MCQ_I}):r=n//2;s+=(f"template<>MQD void mq_mma<{n}>(float*d,uint64_t da,uint64_t db){{asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{"+",".join(f"%{i}"for i in range(r))+f"}}, %{r}, %{r + 1}, p, 1, 1, 0, 0;\\n}}\\n\":"+",".join(f'"+f"(d[{i}])'for i in range(r))+':"l"(da),"l"(db),"r"(1));}\n')
 return _MCQ_CU.replace("@WG@",s).replace("((80, 1, 8, 1, 1, 0), (128, 1, 7, 0, 1, 0), (64, 1, 9, 0, 1, 0), (72, 0, 12, 1, 1, 1), (192, 0, 6, 1, 1, 1), (144, 0, 8, 1, 1, 1), (64, 0, 12, 1, 1, 0), (72, 0, 12, 1, 1, 0), (96, 1, 8, 1, 1, 0))"," ".join("MQ_I(%d, %d, %d, %d, %d, %d)"%i for i in MCQ_I))
_MCQ=None
def mcq_ext():
 global _MCQ
 if _MCQ is None:
  saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]="9.0a"
  try:s=_mcq_src();_MCQ=load_inline(name="mcq_"+hashlib.sha1((_MCQ_CPP+s).encode()).hexdigest()[:10],cpp_sources=_MCQ_CPP,cuda_sources=s,functions=["mcq_run"],extra_cuda_cflags=["-O3","-lineinfo"],extra_ldflags=["-lcuda"])
  except Exception as e:print(f"mcq build failed ({type(e).__name__}: {e}); routes fall back",flush=True);_MCQ=False
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _MCQ
_POOL_ORDER=_POOL_ORDER[:1]+("mcq_ext",)+_POOL_ORDER[1:];_MCQ_W={"qkv":"qkv_gate","o":"o","pooler":"pooler","unpool":"unpooler"}
def mcq_run(x,w,i):return _MCQ.mcq_run(x,w,*MCQ_I[i][:5],2,MCQ_I[i][5])
_mcq_prev_prepare=prepare
def prepare(weights):
 st=_mcq_prev_prepare(weights);ok=set()
 try:
  if torch.cuda.get_device_capability()[0]==9 and mcq_ext():
   g=torch.Generator(device="cuda").manual_seed(4242)
   for nm,rs in MCQ_R.items():
    w=st[_MCQ_W[nm]]
    for lo,hi,i in rs:
     good=True
     for m in{lo,hi}:x=torch.randn(m,w.shape[1],device=w.device,generator=g).to(torch.bfloat16);rows=torch.arange(0,m,7,device=w.device);cols=(rows*37+5)%w.shape[1];x[rows]=0;x[rows,cols]=8.0;y=mcq_run(x,w,i);ref=x.double()@w[:256].double().T;err=((y[:,:256].double()-ref).norm()/ref.norm()).item();good=(good and err<4e-3 and torch.equal(y,mcq_run(x,w,i))and torch.equal(y[rows],(8.0*w[:,cols].float()).T.to(torch.bfloat16)));del x,y,ref
     if good:ok.add((nm,i))
     else:print(f"mcq: verify failed for {nm} {MCQ_I[i]} at T {lo}..{hi}; that route falls back",flush=True)
   torch.cuda.synchronize();torch.cuda.empty_cache()
 except Exception as e:print(f"mcq: disabled ({type(e).__name__}: {e})",flush=True);ok=set()
 st["mcq"]=ok;return st
_mcq_prev_l_proj=_l_proj
def _l_proj(x,state,name):
 if name in MCQ_ON and _MCQ:
  t=x.shape[0]
  for lo,hi,i in MCQ_R.get(name,()):
   if lo<=t<=hi:
    if(name,i)in state.get("mcq",())and x.dtype==torch.bfloat16:
     x=x.contiguous()
     if x.data_ptr()%16==0:return mcq_run(x,state[_MCQ_W[name]],i)
    break
 return _mcq_prev_l_proj(x,state,name)
_RPO_ED=(("ROWS=64*MT,XS=ROWS*128,PST=68,MW=2*MT;","ROWS=32*MT,XS=ROWS*128,PST=68,MW=MT;"),("const int row0=th*16*MW;","const int row0=th*16;"),("const int row=row0+m*16+lrow,ch=ks*2+lch;","const int row=row0+m*32+lrow,ch=ks*2+lch;"),("const int r=row0+m*16+g,c=hh*32","const int r=row0+m*32+g,c=hh*32"),("const int smem=4*64*MT*128+4*16384+64;","const int smem=4*32*MT*128+4*16384+64;"),("""if(T<=64){if(acc==1)rt4_launch<1,1>(hp,wp,lp,T);else rt4_launch<1,2>(hp,wp,lp,T);}
else if(T<=128){if(acc==1)rt4_launch<2,1>(hp,wp,lp,T);else rt4_launch<2,2>(hp,wp,lp,T);}
else{if(acc==1)rt4_launch<4,1>(hp,wp,lp,T);else rt4_launch<4,2>(hp,wp,lp,T);}""","""TORCH_CHECK(acc==1,"rpo");
switch((T+31)/32){case 5:rt4_launch<5,1>(hp,wp,lp,T);break;case 6:rt4_launch<6,1>(hp,wp,lp,T);break;
case 7:rt4_launch<7,1>(hp,wp,lp,T);break;case 8:rt4_launch<8,1>(hp,wp,lp,T);break;default:rt4_launch<4,1>(hp,wp,lp,T);}"""),);_RPO_EXT=None
def rpo_ext():
 global _RPO_EXT
 if _RPO_EXT is None:
  s=DL_CUDA_SRC
  for a,b in _RPO_ED:assert s.count(a)==1;s=s.replace(a,b)
  saved=os.environ.get("TORCH_CUDA_ARCH_LIST");os.environ["TORCH_CUDA_ARCH_LIST"]="9.0a"
  try:_RPO_EXT=load_inline(name="rpo_"+hashlib.sha1((DL_CPP_SRC+s).encode()).hexdigest()[:10],cpp_sources=DL_CPP_SRC,cuda_sources=s,functions=["dl_router_tc4","dl_set_pdl"],extra_cuda_cflags=["-O3","-lineinfo"],verbose=False)
  finally:
   if saved is None:os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
   else:os.environ["TORCH_CUDA_ARCH_LIST"]=saved
 return _RPO_EXT
_POOL_ORDER=_POOL_ORDER+("rpo_ext",)
class _RpoX:
 def __init__(s,e):s.e=e
 def __getattr__(s,k):return getattr(s.e,k)
 def dl_router_tc4(s,*a):r=rpo_ext();r.dl_set_pdl(1 if DL_PDL else 0);r.dl_router_tc4(*a)
_rpo_prev_front=_l_front
def _l_front(og,data,state,ext,tokens,dev):return _rpo_prev_front(og,data,state,_RpoX(ext)if tokens>256 else ext,tokens,dev)
RPO_CO=(257,384,32);_rpo_prev_proj=_l_proj
def _l_proj(x,state,name):
 if name=="pooler"and RPO_CO[0]<=x.shape[0]<=RPO_CO[1]and hasattr(torch._C,"_set_sm_carveout_experimental"):
  torch._C._set_sm_carveout_experimental(RPO_CO[2])
  try:return _rpo_prev_proj(x,state,name)
  finally:torch._C._set_sm_carveout_experimental(None)
 return _rpo_prev_proj(x,state,name)
GCF_MT=(32,128);GCF_CAP=1;GCF_TAG="";_gcf_mp0=_mpdl_patch
def _gcf_sub(s,a,b,n=1,lo=0,hi=None):hi=len(s)if hi is None else hi;seg=s[lo:hi];assert seg.count(a)==n,(a[:80],seg.count(a),n);return s[:lo]+seg.replace(a,b)+s[hi:]
def _mpdl_patch(src,mod):
 s=_gcf_mp0(src,mod)
 if mod!="g"or"MAXM=256,"not in s or not GCF_MT:return s
 S=_gcf_sub;s=S(s,"#define FMT_OF(fl) (((fl) & 2048) ? 3 : ((fl) & 128) ? 1 : 2)\n","#define FMT_OF(fl) (((fl) & 2048) ? 3 : ((fl) & 128) ? 1 : 2)\n""#define MT_OF(fl) ((((fl)>>12)&3)==1?32:(((fl)>>12)&3)==2?128:(((fl)>>12)&3)==3?256:0)\n");a=s.index("DEV void routing_r2(const GParams&p,Rt&R,int*wh,int&me,int&off){");e=s.index("DEV void plan_r2(const GParams&p,Rt&R,int*kr,const int me,const int off){");r=s[a:e];r=S(r,"DEV void routing_r2(","template<int MT>\nDEV void routing_r2(");r=S(r,"const int n_slots=p.M*TOPK,","constexpr int RQM=MT?(MT*TOPK+RT-1)/RT:RQ;\nconst int n_slots=(MT?MT:p.M)*TOPK,");r=S(r,"for(int q=0;q<RQ;++q){","for(int q=0;q<RQM;++q){",3);pin='asm volatile("" : "+r"(ev[0]), "+r"(ev[1]), "+r"(ev[2]), "+r"(ev[3]), "+r"(ev[4]), "+r"(ev[5]));';r=S(r,pin,"if constexpr(RQM==RQ){\n"+pin+"\n}else{\n#pragma unroll\nfor(int q=0;q<RQM;++q)asm volatile(\"\" : \"+r\"(ev[q]));\n}");r=S(r,"int e=ev[q]-p.local_start;\nif(ev[q]<0||e<0||e>=p.n_local)e=-1;","int e=ev[q]-(MT?0:p.local_start);\nif(ev[q]<0||e<0||e>=(MT?NL:p.n_local))e=-1;");r=S(r,"if(lane<p.n_local){","if(lane<(MT?NL:p.n_local)){");r=S(r,"R.off[p.n_local]=inc","R.off[MT?NL:p.n_local]=inc");s=s[:a]+r+s[e:];s=S(s,"DEV void plan_r2(const GParams&p,Rt&R,int*kr,const int me,const int off){","template<int MT>\nDEV void plan_r2(const GParams&p,Rt&R,int*kr,const int me,const int off){");s=S(s,"  const int f2 = (p.M > 192 ? 10 : MIX_F2), tl = TAIL_L;","  const int f2 = ((MT?MT:p.M) > 192 ? 10 : MIX_F2), tl = TAIL_L;");s=S(s,"  routing_r2(p, R, reinterpret_cast<int*>(ringp), r_me, r_off);","  routing_r2<MT_OF(FL)>(p, R, reinterpret_cast<int*>(ringp), r_me, r_off);");s=S(s,"plan_r2(p,R,reinterpret_cast<int*>(ringp)+2048,r_me,r_off);","plan_r2<MT_OF(FL)>(p,R,reinterpret_cast<int*>(ringp)+2048,r_me,r_off);");s=S(s,"const int nr=R.off[p.n_local];","const int nr=R.off[MT_OF(FL)?NL:p.n_local];");s=S(s,"if(item>=p.M*8)break;","if(item>=(MT_OF(FL)?MT_OF(FL):p.M)*8)break;")
 if GCF_CAP:
  a=s.index("switch(un.cls){");e=s.index(" break;",s.index("      default: ",a))+len(" break;");sw=s[a:e];out=[]
  for l in sw.split("\n"):
   for k in("      case 3: ","      default: "):
    if l.startswith(k):assert l.endswith(" break;"),l;l=k+"if constexpr (MT_OF(FL) == 32) "+("__builtin_unreachable();"if GCF_CAP==2 else"__trap();")+" else { "+l[len(k):-len(" break;")]+" } break;"
   out.append(l)
  s=s[:a]+"\n".join(out)+s[e:];assert s.count("__trap()"if GCF_CAP==1 else"__builtin_unreachable()")==2
 cases=[(32,4096),(128,8192),(256,12288)];ch="".join(f"if(p.M=={m})launch<{f}>(p);else "for m,f in cases if m in GCF_MT);s=S(s,"default:launch<0>(p);break;","default:if(p.local_start==0&&p.n_local==NL){"+ch+"launch<0>(p);}else launch<0>(p);break;");return s+("\n// gcf "+GCF_TAG+"\n"if GCF_TAG else"")
GCD_DT=(16,);GCD_ST=0;GCD_SKE="f";GCD_DE={8:'',16:'rp'};GCD_TAG="";_gcd_mp0=_mpdl_patch
def _gcd_sub(s,a,b,n=1,lo=0,hi=None):hi=len(s)if hi is None else hi;seg=s[lo:hi];assert seg.count(a)==n,(a[:80],seg.count(a),n);return s[:lo]+seg.replace(a,b)+s[hi:]
def _gcd_d(s):
 S=_gcd_sub;mx=lambda L:"("+"".join(f"((fl)&{b})?{m}:"for m,b in((8,8192),(16,16384))if L in GCD_DE.get(m,""))+"0)";s=S(s,"constexpr int TOPK=8,H=4096,NL=32,","#define MT_OF(fl) (((fl)&8192)?8:((fl)&16384)?16:0)\n"+"".join(f"#define MT_{L.upper()}(fl) {mx(L)}\n"for L in"rdcp")+"constexpr int TOPK=8,H=4096,NL=32,");E="".join(sorted(set("".join(GCD_DE.values()))))
 if"d"not in E:S=lambda s,a,b,n=1:s if("decode"in a or"local_start+un.e"in a or"ch_gb"in a)else _gcd_sub(s,a,b,n)
 s=S(s,"DECODE_ATTR UnitInfo decode(const Rt&R,int u){","template<int MT>\nDECODE_ATTR UnitInfo decode(const Rt&R,int u){");s=S(s,"const int cq=x.phase?k/T2:k/T1,b=R.ch_gb[cq],gk=R.ch_gk[cq],o=k-b*T;","const int cq=x.phase?k/T2:k/T1,b=MT?cq:R.ch_gb[cq],gk=MT?1:R.ch_gk[cq],o=k-b*T;");s=S(s,"DECODE_ATTR UnitInfo decode(const Rt&R,int u);","template<int MT>\nDECODE_ATTR UnitInfo decode(const Rt&R,int u);");s=S(s,"decode(R,u);","decode<MT_D(FL)>(R,u);",3);s=S(s,"p.lay+p.local_start+un.e","p.lay+(MT_D(FL)?0:p.local_start)+un.e",3);s=S(s,"const int ge=p.local_start+un.e;","const int ge=(MT_D(FL)?0:p.local_start)+un.e;",2);s=S(s,"const int ge=p.local_start+un.e,early=g_early;","const int ge=(MT_D(FL)?0:p.local_start)+un.e,early=g_early;");S=_gcd_sub;a=s.index("DEV void routing_a(const GParams&p,Rt&R,int*gcnt,int(&ev)[RQ],unsigned(&before)[RQ]){");e=s.index("DEV void routing_b(");r=s[a:e];r=S(r,"const int n_slots=p.M*TOPK;","constexpr int MT=MT_R(FL);\nconst int n_slots=(MT?MT:p.M)*TOPK;");r=S(r,"int e=ev[q]-p.local_start;\nif(ev[q]<0||e<0||e>=p.n_local)e=-1;","int e=ev[q]-(MT?0:p.local_start);\nif(ev[q]<0||e<0||e>=(MT?NL:p.n_local))e=-1;");r=S(r,"const int me=lane<p.n_local?R.cnt[lane]:0;","const int me=lane<(MT?NL:p.n_local)?R.cnt[lane]:0;");r=S(r,"const int k=(me+CHM_-1)/CHM_,cs=k?(me+k-1)/k:0,ml=me-(k-1)*cs;","static_assert(MT<=CHM_, \"TC instance: one chunk per expert\");\n""if(MT&&me>MT)__trap();\n""const int k=MT?(me>0?1:0):(me+CHM_-1)/CHM_,cs=MT?me:k?(me+k-1)/k:0,ml=MT?me:me-(k-1)*cs;");r=S(r,"if(lane<p.n_local)R.off[lane]=off;\nif(lane==31)R.off[p.n_local]=inc;","if(lane<(MT?NL:p.n_local))R.off[lane]=off;\nif(lane==31)R.off[MT?NL:p.n_local]=inc;");r=S(r,"for(int c=0;c<k;++c){","for(int c=0;c<(MT?(k>0?1:0):k);++c){");r=S(r,"for(int e=warp-1;e<p.n_local;e+=NTHREADS/32-1){","for(int e=warp-1;e<(MT?NL:p.n_local);e+=NTHREADS/32-1){")
 if"r"in E:s=s[:a]+r+s[e:]
 if"c"in E:s=S(s,"const int nr=R.off[p.n_local];\nfor(int r=blockIdx.x+cw*gridDim.x;r<nr;r+=(NCT/32)*gridDim.x){","const int nr=R.off[MT_C(FL)?NL:p.n_local];\nfor(int r=blockIdx.x+cw*gridDim.x;r<nr;r+=(NCT/32)*gridDim.x){")
 if"c"in E:s=S(s,"if(item>=p.M*8)break;","if(item>=(MT_C(FL)?MT_C(FL):p.M)*8)break;")
 if"c"in E:s=S(s,"if(D_XQ&&__shfl_sync(0xffffffffu,seen,0)>=p.M*8)break;","if(D_XQ&&__shfl_sync(0xffffffffu,seen,0)>=(MT_C(FL)?MT_C(FL):p.M)*8)break;")
 if"p"in E:s=S(s,"if(blockIdx.x<(unsigned)p.n_local)\nprefetch_l2(p.f5c+(size_t)(p.local_start+blockIdx.x)*768,768*4);","if(blockIdx.x<(unsigned)(MT_P(FL)?NL:p.n_local))\nprefetch_l2(p.f5c+(size_t)((MT_P(FL)?0:p.local_start)+blockIdx.x)*768,768*4);")
 if"p"in E:s=S(s,"prefetch_l2(p.gs13+(p.local_start&~3),128+16);\nprefetch_l2(p.gs2+(p.local_start&~3),128+16);","prefetch_l2(p.gs13+((MT_P(FL)?0:p.local_start)&~3),128+16);\nprefetch_l2(p.gs2+((MT_P(FL)?0:p.local_start)&~3),128+16);")
 if"p"in E:s=S(s,"for (int t = blockIdx.x; t < p.M; t += gridDim.x) prefetch_l2(","for (int t = blockIdx.x; t < (MT_P(FL)?MT_P(FL):p.M); t += gridDim.x) prefetch_l2(")
 tc=lambda m,f:f"if(p.local_start==0&&p.n_local==NL&&p.M=={m})launch<{f}>(p);else "
 if 16 in GCD_DT:s=S(s,"case 4096:launch<4096>(p);break;","case 4096:"+tc(16,4096|16384)+"launch<4096>(p);break;")
 if 8 in GCD_DT:s=S(s,"default:launch<0>(p);break;","default:if(flags==0){"+tc(8,8192)+"launch<0>(p);}else launch<0>(p);break;")
 return s
def _gcd_sk(s):
 S=_gcd_sub;s=S(s,"DEV int nth_bit(unsigned m,int n){","template<int B>\nDEV int nth_bit_b(unsigned m,int n){\nif(n>=B)__trap();\n#pragma unroll\nfor(int i=0;i<B-1;++i)if(i<n)m&=m-1;\nreturn __ffs(m)-1;\n}\n""DEV int nth_bit(unsigned m,int n){");s=S(s,"template<bool EF,bool TINY,bool F6>\n__global__ void __launch_bounds__(THREADS,1)splitk_kernel(const Params p){","template<bool EF,bool TINY,bool F6,int MT=0>\n__global__ void __launch_bounds__(THREADS,1)splitk_kernel(const Params p){\n""static_assert(MT==0||(TINY&&TPRO&&FASTF&&MT==1), \"TC: the TINY TPRO path at M 1\");");a=s.index("splitk_kernel(const Params p){");e=s.index("template<int NS>",a);k=s[a:e]
 for x,y in(("p.local_start","(MT?0:p.local_start)"),("p.n_local","(MT?MAX_LOCAL:p.n_local)"),("p.n_slots","(MT?MT*TOPK:p.n_slots)")):
  assert x in k
  if"f"in GCD_SKE:k=k.replace(x,y)
 if"n"in GCD_SKE:k=S(k,"const int lead0=nth_bit(leaders,(unsigned)u0/SLICES);","const int lead0=MT?nth_bit_b<MT*TOPK>(leaders,(unsigned)u0/SLICES):nth_bit(leaders,(unsigned)u0/SLICES);")
 if"t"in GCD_SKE:k=S(k,"const int tok=nth_bit(grp0,g<__popc(grp0)?g:0)/TOPK;","const int tok=MT==1?0:nth_bit(grp0,g<__popc(grp0)?g:0)/TOPK;")
 if"t"in GCD_SKE:k=S(k,"const int tok=s_routes[c.off+(g<c.m?g:0)]/TOPK;","const int tok=MT==1?0:s_routes[c.off+(g<c.m?g:0)]/TOPK;")
 if"c"in GCD_SKE:k=S(k,"float*y0=n0<c.m?p.y+(size_t)s_routes[c.off+n0]*H:nullptr;\nfloat*y1=n1<c.m?p.y+(size_t)s_routes[c.off+n1]*H:nullptr;","const int cm_=MT?1:c.m;\nfloat*y0=n0<cm_?p.y+(size_t)s_routes[c.off+n0]*H:nullptr;\nfloat*y1=n1<cm_?p.y+(size_t)s_routes[c.off+n1]*H:nullptr;")
 s=s[:a]+k+s[e:]
 for f6 in("true","false"):
  i=f"splitk_kernel<true, true, {f6}>";t=f"splitk_kernel<true, true, {f6}, 1>";s=S(s,f"    cudaFuncSetAttribute({i}, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);\n",f"    cudaFuncSetAttribute({i}, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);\n    cudaFuncSetAttribute({t}, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);\n");ml=f"      mpdl_launch({i}, dim3((int)n_ctas), dim3(THREADS), SMEM, stream, p);"
  if ml in s:s=S(s,ml,"      {if(M==1&&local_start==0&&n_local==MAX_LOCAL)"+ml.strip().replace(i,t)+"else "+ml.strip()+"}")
  else:ml=f"      {i}<<<(int)n_ctas, THREADS, SMEM, stream>>>(p);";s=S(s,ml,"      {if(M==1&&local_start==0&&n_local==MAX_LOCAL)"+ml.strip().replace(i,t)+"else "+ml.strip()+"}")
 return s
_gcd_li0=load_inline
def load_inline(*a,**k):
 n=k.get("name","")
 if n.startswith("moe_w4a16_skd7aaa574sq0mdcg_")and(GCD_ST or GCD_TAG):c=k.get("cuda_sources","");k["name"]=n+"_"+hashlib.sha1((c if isinstance(c,str)else"".join(c)).encode()).hexdigest()[:8]
 return _gcd_li0(*a,**k)
def _mpdl_patch(src,mod):
 s=_gcd_mp0(src,mod)
 if mod=="d"and GCD_DT:s=_gcd_d(s)
 elif mod=="sk"and GCD_ST:s=_gcd_sk(s)
 if mod in("d","sk")and GCD_TAG:s+="\n// gcd "+GCD_TAG+"\n"
 return s
MX2_G="rv+bc";MX2_TAG="";_mx2_mp0=_mpdl_patch
def _mx2_sub(s,a,b,n=1):assert s.count(a)==n,("mx2",a[:80],s.count(a),n);return s.replace(a,b)
def _mpdl_patch(src,mod):
 s=_mx2_mp0(src,mod)
 if mod!="g"or"MAXM=256,"not in s:return s
 S=_mx2_sub;ed=set(MX2_G.split("+"))-{""}
 if"rv"in ed:s=S(s,"constexpr int RT=NTHREADS-32,NSW=RT/32,RQ=(G_MAXR+RT-1)/RT;\n","constexpr int RT=NTHREADS-32,NSW=RT/32,RQ=(G_MAXR+RT-1)/RT;\n""DEV unsigned mx2_ballot_bit(int v,int m){unsigned r;\n""asm(\"{\\n .reg .pred p;\\n .reg .b32 t;\\n and.b32 t, %1, %2;\\n setp.ne.b32 p, t, 0;\\n vote.sync.ballot.b32 %0, p, 0xffffffff;\\n}\\n\" : \"=r\"(r) : \"r\"(v), \"r\"(m));\n""return r;}\n");s=S(s,"const unsigned lt=(1u<<lane)-1u;\nint h=0;\n","const unsigned lt=(1u<<lane)-1u;\nunsigned lm[5];\n#pragma unroll\nfor(int b=0;b<5;++b)lm[b]=((lane>>b)&1)?0u:~0u;\nint h=0;\n");s=S(s,"const unsigned vb=__ballot_sync(0xffffffffu,e>=0);\nunsigned pm=e>=0?vb:0u,xm=vb;\n#pragma unroll\nfor(int b=0;b<5;++b){\n""const unsigned bb=__ballot_sync(0xffffffffu,(e>>b)&1);\npm&=((e>>b)&1)?bb:~bb;\nxm&=((lane>>b)&1)?bb:~bb;\n}\n","unsigned xm=__ballot_sync(0xffffffffu,e>=0);\n#pragma unroll\nfor(int b=0;b<5;++b)xm&=mx2_ballot_bit(e,1<<b)^lm[b];\n""const unsigned pm=__shfl_sync(0xffffffffu,xm,e&31);\n")
 if"bc"in ed:s=S(s,"const int hf=cw&1,rs2=cw>>1;\nuint4*stg=reinterpret_cast<uint4*>(const_cast<uint8_t*>(ringp)+2*STAGE)+cw*512;\n","const int hf=cw&1,rs2=cw>>1;\nuint4*stg=reinterpret_cast<uint4*>(const_cast<uint8_t*>(ringp)+2*STAGE)+cw*512;\n""const int sm=(lane>>3)&3,sl=lane^(sm<<1);\n");s=S(s,"for(int i=0;i<8;++i)stg[k*256+lane+32*i]=v[k][i];\n","for(int i=0;i<8;++i)stg[k*256+sl+32*i]=v[k][i];\n");s=S(s,"uint4*dst=reinterpret_cast<uint4*>(p.xs+(size_t)rr[k]*H)+hf*256;\n""const uint32_t*sw=reinterpret_cast<const uint32_t*>(stg+k*256);\nconst bool dlk=(rtk[k]&0x4000)!=0;\n#pragma unroll\n""for(int i=0;i<8;++i){\nconst int o=lane+32*i,b=(o>>3)*32+(o&7);\ndst[o]=dlk?make_uint4(sw[b],sw[b+8],sw[b+16],sw[b+24]):stg[k*256+o];\n}\n","uint4*dst=reinterpret_cast<uint4*>(p.xs+(size_t)rr[k]*H)+hf*256;\n""const uint32_t*sw=reinterpret_cast<const uint32_t*>(stg+k*256)+32*(lane>>3)+(lane&7);\n#pragma unroll\n""for(int i=0;i<8;++i)\ndst[lane+32*i]=make_uint4(sw[128*i+8*sm],sw[128*i+8*(1^sm)],sw[128*i+8*(2^sm)],sw[128*i+8*(3^sm)]);\n")
 return s+("\n// mx2 "+MX2_TAG+"\n"if MX2_TAG else"")
TCX_MODE="X";import re as _tcx_re
def _tcx_sub(s,a,b,n=1):assert s.count(a)==n,("tcx",a[:90],s.count(a),n);return s.replace(a,b)
def _tcx_body(s,sig,ins_t,vals,tname="TCX"):
 assert s.count(sig)==1,("tcx sig",sig[:90],s.count(sig));a=s.index(sig)+len(sig)-1;d=0;j=a
 while True:
  c=s[j]
  if c=="{":d+=1
  elif c=="}":
   d-=1
   if d==0:break
  j+=1
 k=s[a:j]
 for f,v in vals.items():
  if isinstance(v,tuple):e="("+tname+"==1?("+v[0]+"):"+tname+"==2?("+v[1]+"):p."+f+")"
  else:e="("+tname+"?("+v+"):p."+f+")"
  k,n=_tcx_re.subn(r"\bp\."+f+r"\b(?!\s*=[^=])",lambda m_:e,k);assert n>0,("tcx field",f,sig[:60])
 s=s[:a]+k+s[j:]
 if ins_t:s=_tcx_sub(s,ins_t[0]+sig,ins_t[1]+sig)
 return s
_TCX_SW={"Hq":"16","Hkv":"2","ps_shift":"0","window":"2048","rope":"1","rs":"2304"}
def _tcx_ats(s):sig="__global__ void __launch_bounds__(32*(NQW+NGW),(LQ>1?2:1))ats_kernel(AtsP p){";s=_tcx_body(s,sig,("template<int HS,int C,int E,int NQW,int NGW,int LQ>\n","template<int HS,int C,int E,int NQW,int NGW,int LQ,int TCX=0>\n"),_TCX_SW);s=_tcx_sub(s,"template<int HS,int C,int E,int NQW,int NGW,int LQ>\nstatic void ats_launch(const AtsP&p,int B,cudaStream_t stream){","template<int HS,int C,int E,int NQW,int NGW,int LQ,int TCX=0>\nstatic void ats_launch(const AtsP&p,int B,cudaStream_t stream){");s=_tcx_sub(s,"auto kern=ats_kernel<HS,C,E,NQW,NGW,LQ>;","auto kern=ats_kernel<HS,C,E,NQW,NGW,LQ,TCX>;");s=_tcx_sub(s,"\n#define ATS_CFGS(X)","\ntemplate<int ID,int HS,int C,int NQW,int NGW,int LQ>\nstatic void ats_launch_e1(const AtsP&p,int B,cudaStream_t stream,bool tcx){\n""if constexpr(ID==71||ID==76){if(tcx){ats_launch<HS,C,1,NQW,NGW,LQ,1>(p,B,stream);return;}}\n""ats_launch<HS,C,1,NQW,NGW,LQ,0>(p,B,stream);\n}\n\n#define ATS_CFGS(X)");s=_tcx_sub(s,"if (early) ats_launch<HS, C, 1, NQW, NGW, LQ>(p, (int)B, stream); \\","if (early) ats_launch_e1<id, HS, C, NQW, NGW, LQ>(p, (int)B, stream, tcx); \\");s=_tcx_sub(s,"p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);\nauto stream=at::cuda::getCurrentCUDAStream();\n#define ATS_CASE","p.scale2=(float)(qk_factor*sm_scale*1.4426950408889634);\n""const bool tcx=p.Hq==16&&p.Hkv==2&&p.ps_shift==0&&p.window==2048&&p.rope==1&&p.rs==2304;\n""auto stream=at::cuda::getCurrentCUDAStream();\n#define ATS_CASE");return s
def _tcx_adsw(s):
 s=_tcx_body(s,"__global__ void __launch_bounds__(SW_NT,3)adsd_kernel(SwP p){",("template<int C,int E,int GW,int NG>\n","template<int C,int E,int GW,int NG,int TCX=0>\n"),_TCX_SW);s=_tcx_body(s,"__global__ void __launch_bounds__(SW_WTHREADS,1)ats_kernel(SwP p,u64 code,unsigned int code_slice){",("template<int C,int E>\n","template<int C,int E,int TCX=0>\n"),_TCX_SW);s=_tcx_sub(s,"template<int C,int E,int GW,int NG=0>\nstatic int64_t sd_launch(","template<int C,int E,int GW,int NG=0,int TCX=0>\nstatic int64_t sd_launch(");s=_tcx_sub(s,"auto kern=adsd_kernel<C,E,GW,NG>;","auto kern=adsd_kernel<C,E,GW,NG,TCX>;");s=_tcx_sub(s,"template<int C,int E>\nstatic int64_t ats_launch(const SwP&p,","template<int C,int E,int TCX=0>\nstatic int64_t ats_launch(const SwP&p,");s=_tcx_sub(s,"auto kern=ats_kernel<C,E>;","auto kern=ats_kernel<C,E,TCX>;");s=_tcx_sub(s,"static int64_t sw_dispatch(const SwP&p,int B,cudaStream_t stream,int64_t cid,bool query,int ng=0){\n","static int64_t sw_dispatch(const SwP&p,int B,cudaStream_t stream,int64_t cid,bool query,int ng=0){\n""const bool tcx=p.Hq==16&&p.Hkv==2&&p.ps_shift==0&&p.window==2048&&p.rope==1&&p.rs==2304;\n");s=_tcx_sub(s,"return p.early?sd_launch<8,1,4>(p,B,stream,query):sd_launch<8,0,4>(p,B,stream,query);","return p.early?(tcx?sd_launch<8,1,4,0,1>(p,B,stream,query):sd_launch<8,1,4>(p,B,stream,query)):sd_launch<8,0,4>(p,B,stream,query);")
 for c in("2","3"):s=_tcx_sub(s,f"return p.early?ats_launch<{c},1>(p,B,stream,query):ats_launch<{c},0>(p,B,stream,query);",f"return p.early?(tcx?ats_launch<{c},1,1>(p,B,stream,query):ats_launch<{c},1>(p,B,stream,query)):ats_launch<{c},0>(p,B,stream,query);")
 return s
def _tcx_a1(s,nm,nt,L):v={"Hq":"16","Hkv":"2","ps":"1","ptv":"1","L":str(L)};s=_tcx_body(s,f"__global__ void __launch_bounds__({nt})"+nm+"(A1P p){",("template<int PG>\n","template<int PG,int TCX=0>\n"),v);cond="Hq==16&&Hkv==2&&page_size==1&&p.ptv&&L==1";s=_tcx_sub(s,f"cudaFuncSetAttribute({nm}<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);",f"cudaFuncSetAttribute({nm}<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);cudaFuncSetAttribute({nm}<0,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);");s=_tcx_sub(s,f"cudaFuncSetAttribute({nm}<0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);",f"cudaFuncSetAttribute({nm}<0>,cudaFuncAttributePreferredSharedMemoryCarveout,100);cudaFuncSetAttribute({nm}<0,1>,cudaFuncAttributePreferredSharedMemoryCarveout,100);");s=_tcx_sub(s,f"page_size>1&&!(page_size&(page_size-1))?{nm}<1>:{nm}<0>,p);",f"page_size>1&&!(page_size&(page_size-1))?{nm}<1>:({cond})?{nm}<0,1>:{nm}<0>,p);");return s
_TCX_BPC={"m":("16","32"),"n":("2304","2304"),"R16":("6","6"),"nst":("8","16"),"stages":("3","5"),"npre":("3","5"),"early":("0","0"),"trig":("4","10"),"ws":("36864","18432"),"xs":("8192","8192"),"ss":("45056","26624"),"qrt":("2","2"),"epf":("4","4"),"cta_bytes":("294912ll","294912ll")}
def _tcx_bpc(s):
 s=_tcx_body(s,"__global__ void __launch_bounds__(256,1)bpc_kernel(const __grid_constant__ CUtensorMap xmap,const BpcParams p){",("template<int MT,int KB,int C,int PF>\n","template<int MT,int KB,int C,int PF,int TCX=0>\n"),_TCX_BPC);s=_tcx_sub(s,"template<int MT,int KB,int C,int PF>\nstatic void bpc_launch(","template<int MT,int KB,int C,int PF,int TCX=0>\nstatic void bpc_launch(");s=_tcx_sub(s,"bpc_kernel<MT,KB,C,PF>,","bpc_kernel<MT,KB,C,PF,TCX>,",3);s=_tcx_sub(s,"\n\n\ntorch::Tensor bpc_run(torch::Tensor x,","\ntemplate<int MT,int KB,int C,int PF>\nstatic void bpc_lt(const CUtensorMap&map,const BpcParams&p,int grid,int threads,int smem,cudaStream_t stream,int tcx){\n""if constexpr(MT==2&&KB==4&&C==4&&PF==1){if(tcx==1){bpc_launch<MT,KB,C,PF,1>(map,p,grid,threads,smem,stream);return;}}\n""if constexpr(MT==4&&KB==2&&C==4&&PF==1){if(tcx==2){bpc_launch<MT,KB,C,PF,2>(map,p,grid,threads,smem,stream);return;}}\n""bpc_launch<MT,KB,C,PF,0>(map,p,grid,threads,smem,stream);\n}\n\n\ntorch::Tensor bpc_run(torch::Tensor x,");ck=lambda i:"&&".join(f"p.{f}=={v[i]}"for f,v in _TCX_BPC.items());s=_tcx_sub(s,"const int thr=32*(R16+1+BPC_OBS);\nbool done=false;\n","const int thr=32*(R16+1+BPC_OBS);\nbool done=false;\n"f"const int tcx=(mt==2&&KB==4&&C==4&&PF==1&&{ck(0)})?1:(mt==4&&KB==2&&C==4&&PF==1&&{ck(1)})?2:0;\n")
 for mt in("1","2"):s=_tcx_sub(s,f"bpc_launch<{mt},KB_,C_,PF_>(map,p,grid,thr,smem,stream);",f"bpc_lt<{mt},KB_,C_,PF_>(map,p,grid,thr,smem,stream,tcx);")
 s=_tcx_sub(s,"else bpc_launch<4,KB_,C_,PF_>(map,p,grid,thr,smem,stream);","else bpc_lt<4,KB_,C_,PF_>(map,p,grid,thr,smem,stream,tcx);");return s
if TCX_MODE=="X":ad_ATS_CUDA=_tcx_ats(ad_ATS_CUDA);ad_ADSW_CUDA=_tcx_adsw(ad_ADSW_CUDA);ad__A1_CUDA=_tcx_a1(ad__A1_CUDA,"a1_main","A1_NT,2",1);_BPC_CUDA=_tcx_bpc(_BPC_CUDA)
elif TCX_MODE=="n":ad_ATS_CUDA=ad_ATS_CUDA+"\n// tcx null\n";ad_ADSW_CUDA=ad_ADSW_CUDA+"\n// tcx null\n";ad__A1_CUDA=ad__A1_CUDA+"\n// tcx null\n";_BPC_CUDA=_BPC_CUDA+"\n// tcx null\n"
TCY_MODE="B";import re as _tcy_re
def _tcy_sub(s,a,b,n=1):assert s.count(a)==n,("tcy",a[:90],s.count(a),n);return s.replace(a,b)
def _tcy_body(s,sig,ins_t,vals):
 assert s.count(sig)==1,("tcy sig",sig[:90],s.count(sig));a=s.index("{",s.index(sig)+len(sig)-1);d=0;j=a
 while True:
  c=s[j]
  if c=="{":d+=1
  elif c=="}":
   d-=1
   if d==0:break
  j+=1
 k=s[a:j]
 for f,v in vals.items():e="("+"".join(f"TCY=={i}?({x}):"for i,x in sorted(v.items()))+"p."+f+")";k,n=_tcy_re.subn(r"\bp\."+f+r"\b(?!\s*=[^=])",lambda m_:e,k);assert n>0,("tcy field",f,sig[:60])
 s=s[:a]+k+s[j:];return _tcy_sub(s,ins_t[0]+sig,ins_t[1]+sig)
_TCY_ADBW={"B":("16","32"),"L":("1","1"),"Hq":("16","16"),"Hkv":("2","2"),"ps":("1","1"),"rs":("2304","2304"),"G":("132","132"),"minch":("64","64"),"nslots":("148","164")}
def _tcy_ck(vals,t):return"&&".join(f"p.{f}=={v[t - 1]}"for f,v in vals.items())
def _tcy_adbw(s):s=_tcy_body(s,"__global__ void __launch_bounds__(ADBW_NT,1)adbw_l1(AdbwP p){",("template<int NG,int PG>\n","template<int NG,int PG,int TCY=0>\n"),{f:{1:v[0],2:v[1]}for f,v in _TCY_ADBW.items()if f not in("G","minch")});s=_tcy_sub(s,"void(*kern)(AdbwP)=pg==2?",f"const int tcy=(pg==0&&!nogate)?(({_tcy_ck(_TCY_ADBW, 1)})?1:({_tcy_ck(_TCY_ADBW, 2)})?2:0):0;\n""void(*kern)(AdbwP)=tcy==1?adbw_l1<0,0,1>:tcy==2?adbw_l1<0,0,2>:pg==2?");s=_tcy_sub(s,"int&set=sets[pg*2+(nogate?1:0)];","static int tsets[3]={0,0,0};\nint&set=tcy?tsets[tcy]:sets[pg*2+(nogate?1:0)];");return s
_TCY_K64={1:dict(m=128,n=8192,pdl=1,xb=16384,l2pf=0),2:dict(m=128,n=8192,pdl=1,xb=16384,l2pf=0,hb=64),3:dict(m=256,n=8192,pdl=1,xb=32768,l2pf=0,hb=128)};_TCY_BPB=dict(m=256,n=4096,ntok=1,np=128,rS=1,rntok=2,pdl=1,xb=32768,xb2=16384,trig=0,nd=4)
def _tcy_ck2(d):return"&&".join(f"p.{f}=={v}"for f,v in d.items())
def _tcy_bpb(s):
 fv={}
 for i,d in _TCY_K64.items():
  for f,v in d.items():fv.setdefault(f,{})[i]=v
 s=_tcy_body(s,"__global__ void __launch_bounds__(256,1)bpb_k64(const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap smap,",("template<int T,int STAGES,int CL,int EP>\n","template<int T,int STAGES,int CL,int EP,int TCY=0>\n"),fv);s=_tcy_sub(s,"template<int T,int CL,int EP=0>\nstatic void bpb_launch64(","template<int T,int CL,int EP=0,int TCY=0>\nstatic void bpb_launch64(");s=_tcy_sub(s,"auto kern=bpb_k64<T,STAGES,CL,EP>;","auto kern=bpb_k64<T,STAGES,CL,EP,TCY>;");s=_tcy_sub(s,"if(T==128)bpb_launch64<128,1>(map,map,p,grid,stream);",f"if(T==128){{if({_tcy_ck2(_TCY_K64[1])})bpb_launch64<128,1,0,1>(map,map,p,grid,stream);else bpb_launch64<128,1>(map,map,p,grid,stream);}}");s=_tcy_sub(s,"if(T==128)bpb_launch64<128,1,1>(map,smap,p,n/64,stream);\nelse bpb_launch64<256,1,1>(map,smap,p,n/64,stream);",f"if(T==128){{if({_tcy_ck2(_TCY_K64[2])})bpb_launch64<128,1,1,2>(map,smap,p,n/64,stream);else bpb_launch64<128,1,1>(map,smap,p,n/64,stream);}}\n"f"else{{if({_tcy_ck2(_TCY_K64[3])})bpb_launch64<256,1,1,3>(map,smap,p,n/64,stream);else bpb_launch64<256,1,1>(map,smap,p,n/64,stream);}}");s=_tcy_body(s,"__global__ void __launch_bounds__(384,1)bpb_kernel(const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap xmap2,const BpbParams p){",("template<int T,int RB,int STAGES,int CL,int MODE>\n","template<int T,int RB,int STAGES,int CL,int MODE,int TCY=0>\n"),{f:{1:v}for f,v in _TCY_BPB.items()});s=_tcy_sub(s,"template<int T,int RB,int CL,int MODE>\nstatic void bpb_launch(","template<int T,int RB,int CL,int MODE,int TCY=0>\nstatic void bpb_launch(");s=_tcy_sub(s,"auto kern=bpb_kernel<T,RB,STAGES,CL,MODE>;","auto kern=bpb_kernel<T,RB,STAGES,CL,MODE,TCY>;");s=_tcy_sub(s,"bpb_launch<256,1,1,5>(map,map2,p,grid,stream);",f"if({_tcy_ck2(_TCY_BPB)})bpb_launch<256,1,1,5,1>(map,map2,p,grid,stream);else bpb_launch<256,1,1,5>(map,map2,p,grid,stream);");return s
if TCY_MODE!="n":
 if"A"in TCY_MODE and"TCX"in ad__A8_CUDA:ad__A8_CUDA=_tcy_sub(ad__A8_CUDA,"(TCX?(1):p.fuse)","(TCX?(0):p.fuse)",2);ad__A8_CUDA=_tcy_sub(ad__A8_CUDA,"&&p.rs==2304&&p.fuse==1)?a8_main<0,1>","&&p.rs==2304&&p.fuse==0)?a8_main<0,1>")
 if"B"in TCY_MODE:ad__ADBW_CUDA=_tcy_adbw(ad__ADBW_CUDA)
 if"D"in TCY_MODE:_BPB_CUDA=_tcy_bpb(_BPB_CUDA)
else:ad__A8_CUDA=ad__A8_CUDA+"\n// tcy null\n";ad__ADBW_CUDA=ad__ADBW_CUDA+"\n// tcy null\n"
TCZ_MODE="DR";import re as _tz_re
def _tz_s(s,a,b,n=1):assert s.count(a)==n,("tcz",a[:80],s.count(a),n);return s.replace(a,b)
def _tz_k(s,sig,old,new,vals):
 assert s.count(sig)==1,("tcz sig",sig[:80],s.count(sig));i=s.index(sig);t=s.rindex(old,0,i);assert s[t+len(old):i].strip()=="",("tcz tpl",sig[:60]);a=s.index("{",i);d,j=0,a
 while True:
  c=s[j];d+=c=="{";d-=c=="}"
  if d==0:break
  j+=1
 k=s[a:j]
 for f,v in vals.items():k,n=_tz_re.subn(r"\bp\."+f+r"\b(?!\s*=[^=])","(TCZ?("+v+"):p."+f+")",k);assert n>0,("tcz field",f,sig[:50])
 return s[:t]+new+s[t+len(old):a]+k+s[j:]
def _tz_d32(s):s=_tz_k(s,"__global__ void __launch_bounds__(F_THREADS,1)d32c_front_kernel(","template<int MT>","template<int MT,int TCZ=0>",{"T":"32","exp":"0","code":"0ull"});i=s.index("static void f_front_launch(const CUtensorMap&om,const CUtensorMap&hm,const FrontParams&p0,bool pdl,cudaStream_t stream){");t=s.rindex("template<int MT>",0,i);s=s[:t]+"template<int MT,int TCZ=0>"+s[t+16:];s=_tz_s(s,"d32c_front_kernel<MT>","d32c_front_kernel<MT,TCZ>",3);return _tz_s(s,"f_front_launch<4>(om,hm,p,pdl!=0,stream);","if(T==32&&exp==0)f_front_launch<4,1>(om,hm,p,pdl!=0,stream);else f_front_launch<4>(om,hm,p,pdl!=0,stream);")
_TZ_R={"np":"96","rS":"16","xb":"16384","pdl":"1","m":"128"}
def _tz_pjr(s):s=_tz_k(s,"DEV void pjr_router(const CUtensorMap&xmap,const PjrParams&p,","template<int NS>","template<int NS,int TCZ>",_TZ_R);s=_tz_k(s,"__global__ void __launch_bounds__(PPA_NTH,1)pjr_kernel(","template<int NS,int CL,int SS>","template<int NS,int CL,int SS,int TCZ=0>",{"np":"96","xb":"16384","pdl":"1","trig":"0","m":"128","n":"4096"});s=_tz_s(s,"pjr_router<NS>(xmap,p,","pjr_router<NS,TCZ>(xmap,p,");i=s.index("static void pjr_launch(");t=s.rindex("template<int NS,int CL,int SS>",0,i);s=s[:t]+"template<int NS,int CL,int SS,int TCZ=0>"+s[t+30:];s=_tz_s(s,"auto kern=pjr_kernel<NS,CL,SS>;","auto kern=pjr_kernel<NS,CL,SS,TCZ>;");return _tz_s(s,"if(S==3&&ns==8)pjr_launch<8,1,3>(map,p,grid,stream);","if(S==3&&ns==8&&m==128&&n==4096&&p.rS==16&&p.pdl==1&&p.trig==0&&p.np==96&&p.xb==16384)pjr_launch<8,1,3,1>(map,p,grid,stream);\n""else if(S==3&&ns==8)pjr_launch<8,1,3>(map,p,grid,stream);")
if"D"in TCZ_MODE:_D32_CUDA=_tz_d32(_D32_CUDA)
if"R"in TCZ_MODE:_PJR_CUDA=_tz_pjr(_PJR_CUDA)
if TCZ_MODE=="n":_D32_CUDA+="\n// tcz null\n";_PJR_CUDA+="\n// tcz null\n"
