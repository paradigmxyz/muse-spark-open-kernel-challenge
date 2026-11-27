# okc: problem=muse_bf16_proj
import torch
import triton as tr
import triton.language as tl

@tr.jit
def gemm(X,W,L,P,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,S:tl.constexpr,ROUTER:tl.constexpr):
    mi=tl.program_id(0)*BM+tl.arange(0,BM)
    ni=tl.program_id(1)*BN+tl.arange(0,BN)
    sp=tl.program_id(2)
    kk=sp*tr.cdiv(K,S*BK)*BK+tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    low=tl.full((BM,BN),0,tl.float32)
    for j in range(tr.cdiv(K,S*BK)):
        k=kk+j*BK
        a=tl.load(X+mi[:,None]*K+k[None,:],(mi[:,None]<M)&(k[None,:]<K),0)
        b=tl.load(W+ni[None,:]*K+k[:,None],(ni[None,:]<N)&(k[:,None]<K),0)
        acc=tl.dot(a,b,acc)
        if ROUTER:
            b2=tl.load(L+ni[None,:]*K+k[:,None],(ni[None,:]<N)&(k[:,None]<K),0)
            low=tl.dot(a,b2,low)
    if ROUTER: acc=acc+low
    if S==1:
        tl.store(Y+mi[:,None]*N+ni[None,:],acc,(mi[:,None]<M)&(ni[None,:]<N))
    else:
        tl.store(P+sp*M*N+mi[:,None]*N+ni[None,:],acc,(mi[:,None]<M)&(ni[None,:]<N))

@tr.jit
def gemv(X,W,P,Y,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,S:tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    s=tl.program_id(1)
    k=s*BK+tl.arange(0,BK)
    a=tl.load(X+k,k<K,0).to(tl.float32)
    b=tl.load(W+n[:,None]*K+k[None,:],(n[:,None]<N)&(k[None,:]<K),0).to(tl.float32)
    v=tl.sum(b*a[None,:],1)
    if S==1: tl.store(Y+n,v,n<N)
    else: tl.store(P+s*N+n,v,n<N)

@tr.jit
def reduce(P,Y,M:tl.constexpr,N:tl.constexpr,S:tl.constexpr,BS:tl.constexpr,B:tl.constexpr):
    o=tl.program_id(0)*B+tl.arange(0,B)
    s=tl.arange(0,BS)
    v=tl.load(P+s[:,None]*M*N+o[None,:],(s[:,None]<S)&(o[None,:]<M*N),0)
    tl.store(Y+o,tl.sum(v,0),o<M*N)

def base_prepare(weights):
    state=dict(weights)
    hi=weights['router'].to(torch.bfloat16)
    state['hi']=hi.contiguous()
    state['lo']=(weights['router']-hi.float()).to(torch.bfloat16).contiguous()
    for name,w in weights.items(): state[name+'_t']=w.T.contiguous()
    state['unpooler_slice_t']=weights['unpooler'][:1024].T.contiguous()
    return state

CONFIGS={(1, 'qkv_gate'): ('mv', 1, 1, 8192, 1, 4, 1), (1, 'o'): ('mv', 1, 4, 1024, 1, 4, 1), (1, 'pooler'): ('mv', 1, 1, 2048, 4, 4, 1), (1, 'unpooler'): ('mv', 1, 1, 4096, 1, 4, 1), (1, 'router'): ('mv', 1, 4, 512, 16, 4, 1), (8, 'qkv_gate'): ('mm', 16, 64, 128, 16, 4, 2), (8, 'o'): ('torch', 0, 0, 0, 1, 0, 0), (8, 'pooler'): ('mm', 16, 64, 128, 8, 4, 2), (8, 'unpooler'): ('mm', 16, 64, 128, 16, 4, 2), (8, 'router'): ('mm', 16, 32, 256, 16, 4, 2), (16, 'qkv_gate'): ('mm', 16, 64, 128, 16, 4, 2), (16, 'o'): ('torch', 0, 0, 0, 1, 0, 0), (16, 'pooler'): ('mm', 16, 64, 128, 8, 4, 2), (16, 'unpooler'): ('torch', 0, 0, 0, 1, 0, 0), (16, 'router'): ('mm', 16, 32, 256, 16, 4, 2), (32, 'qkv_gate'): ('torch', 0, 0, 0, 1, 0, 0), (32, 'o'): ('torch', 0, 0, 0, 1, 0, 0), (32, 'pooler'): ('mm', 32, 64, 64, 8, 4, 3), (32, 'unpooler'): ('torch', 0, 0, 0, 1, 0, 0), (32, 'router'): ('mm', 32, 32, 256, 16, 4, 2), (128, 'qkv_gate'): ('torch', 0, 0, 0, 1, 0, 0), (128, 'o'): ('torch', 0, 0, 0, 1, 0, 0), (128, 'pooler'): ('torch', 0, 0, 0, 1, 0, 0), (128, 'unpooler'): ('torchT', 0, 0, 0, 1, 0, 0), (128, 'router'): ('mm', 64, 32, 64, 8, 4, 3), (256, 'qkv_gate'): ('torch', 0, 0, 0, 1, 0, 0), (256, 'o'): ('torch', 0, 0, 0, 1, 0, 0), (256, 'pooler'): ('torch', 0, 0, 0, 1, 0, 0), (256, 'unpooler'): ('torch', 0, 0, 0, 1, 0, 0), (256, 'router'): ('mm', 64, 32, 64, 8, 4, 3)}
def base_run(data,state,cfg):
    x=data['x']; c=data['config']; m,n,k=c['m'],c['n'],c['k']; router=c['layer']=='router'
    kind,bm,bn,bk,s,nw,st=cfg
    w=state['hi'] if router and kind=='mm' else state[c['layer']]
    y=torch.empty((m,n),device=x.device,dtype=torch.float32 if router else torch.bfloat16)
    p=torch.empty((s,m,n),device=x.device,dtype=torch.float32) if s>1 else y
    if kind=='mv':
        gemv[(tr.cdiv(n,bn),s)](x,w,p,y,n,k,bn,bk,s,num_warps=nw)
    elif kind=='torchT':
        wt=state['unpooler_slice_t'] if c['layer']=='unpooler' and n==1024 else state[c['layer']+'_t']
        return x@wt
    elif kind=='torch':
        return x.float()@w[:n].T if router else x@w[:n].T
    else:
        gemm[(tr.cdiv(m,bm),tr.cdiv(n,bn),s)](x,w,state['lo'],p,y,m,n,k,bm,bn,bk,s,router,num_warps=nw,num_stages=st)
    if s>1: reduce[(tr.cdiv(m*n,256),)](p,y,m,n,s,tr.next_power_of_2(s),256)
    return y

def base_kernel_fn(data,state):
    c=data['config'];m,n,k=c['m'],c['n'],c['k']
    bucket=1 if m==1 else 8 if m<=8 else 16 if m<=16 else 32 if m<=32 else 128 if m<=128 else 256
    cfg=CONFIGS.get((bucket,c['layer']))
    if cfg is None:
        cfg=('mm',16 if m<=16 else 32,64,64,8 if k>=4096 else 2,4,3)
        if m==1:cfg=('mv',1,4,1024,k//1024,4,1)
        if m>256 and c['layer']!='router':cfg=('torch',0,0,0,1,0,0)
    return base_run(data,state,cfg)

import torch
import triton as tr
import triton.language as tl

@tr.jit
def router_kernel(X,W,P,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,S:tl.constexpr,TRANS:tl.constexpr):
 m=tl.program_id(0)*BM+tl.arange(0,BM)
 n=tl.program_id(1)*BN+tl.arange(0,BN)
 s=tl.program_id(2)
 acc=tl.full((BM,BN),0,tl.float32)
 for i in range(tr.cdiv(2*K,S*BK)):
  k=s*tr.cdiv(2*K,S*BK)*BK+i*BK+tl.arange(0,BK)
  x=tl.load(X+m[:,None]*K+(k[None,:]%K),(m[:,None]<M)&(k[None,:]<2*K),0)
  if TRANS: w=tl.load(W+k[:,None]*N+n[None,:],(k[:,None]<2*K)&(n[None,:]<N),0)
  else: w=tl.load(W+n[None,:]*2*K+k[:,None],(k[:,None]<2*K)&(n[None,:]<N),0)
  acc=tl.dot(x,w,acc)
 if S==1:tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))
 else:tl.store(P+s*M*N+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

@tr.jit
def router_merge(P,Y,M:tl.constexpr,N:tl.constexpr,S:tl.constexpr,B:tl.constexpr):
 o=tl.program_id(0)*B+tl.arange(0,B);s=tl.arange(0,S)
 v=tl.load(P+s[:,None]*M*N+o[None,:],o[None,:]<M*N,0)
 tl.store(Y+o,tl.sum(v,0),o<M*N)

def router_prepare(w):
 hi=w.to(torch.bfloat16);lo=(w-hi.float()).to(torch.bfloat16);cat=torch.cat([hi,lo],dim=1).contiguous()
 return cat,cat.T.contiguous()

def router_run(x,state,cfg):
 bm,bn,bk,s,nw,st,trans=cfg;m,k=x.shape;n=state[0].shape[0]
 y=torch.empty((m,n),device=x.device,dtype=torch.float32);p=torch.empty((s,m,n),device=x.device,dtype=torch.float32) if s>1 else y
 router_kernel[(tr.cdiv(m,bm),tr.cdiv(n,bn),s)](x,state[int(trans)],p,y,m,n,k,bm,bn,bk,s,trans,num_warps=nw,num_stages=st)
 if s>1:router_merge[(tr.cdiv(m*n,128),)](p,y,m,n,s,128)
 return y

ROUTER_CONFIGS={8: (16, 32, 128, 64, 4, 2, False), 16: (16, 32, 128, 64, 4, 2, True), 32: (32, 32, 128, 64, 4, 2, True), 128: (64, 32, 128, 32, 4, 2, True)}
def prepare(weights):
    lt_module()
    state=base_prepare(weights)
    state['router_concat']=router_prepare(weights['router'])
    return state

import torch
import triton as tr
import triton.language as tl
@tr.jit
def simt_mv(X,W,P,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BK:tl.constexpr,S:tl.constexpr):
 m=tl.program_id(0)*BM+tl.arange(0,BM)
 n=tl.program_id(1);s=tl.program_id(2)
 kk=tl.arange(0,BK)
 acc=tl.full((BM,BK),0,tl.float32)
 for i in range(tr.cdiv(K,S*BK)):
  k=s*tr.cdiv(K,S*BK)*BK+i*BK+kk
  x=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),0).to(tl.float32)
  w=tl.load(W+n*K+k,k<K,0)
  acc=tl.fma(x,w[None,:],acc)
 v=tl.sum(acc,1)
 if S==1:tl.store(Y+m*N+n,v,m<M)
 else:tl.store(P+s*M*N+m*N+n,v,m<M)
@tr.jit
def simt_merge(P,Y,M:tl.constexpr,N:tl.constexpr,S:tl.constexpr):
 o=tl.program_id(0)*128+tl.arange(0,128);s=tl.arange(0,S)
 v=tl.load(P+s[:,None]*M*N+o[None,:],o[None,:]<M*N,0)
 tl.store(Y+o,tl.sum(v,0),o<M*N)
def simt_run(x,w,cfg):
 bm,bk,s,nw=cfg;m,k=x.shape;n=w.shape[0];y=torch.empty((m,n),device=x.device,dtype=torch.float32)
 p=torch.empty((s,m,n),device=x.device,dtype=torch.float32) if s>1 else y
 simt_mv[(tr.cdiv(m,bm),n,s)](x,w,p,y,m,n,k,bm,bk,s,num_warps=nw)
 if s>1:simt_merge[(tr.cdiv(m*n,128),)](p,y,m,n,s)
 return y

def previous_kernel_fn(data,state):
    c=data['config'];m=c['m']
    if c['layer']=='router':
        if m<=8:
            return simt_run(data['x'],state['router'],(1,1024,1,8) if m==1 else (4,2048,1,4))
        bucket=16 if m<=16 else 32 if m<=32 else 128 if m<=128 else 256
        if bucket in ROUTER_CONFIGS:
            return router_run(data['x'],state['router_concat'],ROUTER_CONFIGS[bucket])
    return base_kernel_fn(data,state)
# Native cuBLASLt wrapper with explicit, offline-selected algorithm configurations.
import torch
from torch.utils.cpp_extension import load_inline
LT_SOURCE=r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <vector>
struct Plan {
 cublasLtMatmulDesc_t op;
 cublasLtMatrixLayout_t a,b,c;
 cublasLtMatmulAlgo_t algo;
};
static cublasLtHandle_t handle=nullptr;
static std::map<std::vector<int>,Plan> plans;
void ck(cublasStatus_t v) { TORCH_CHECK(v==CUBLAS_STATUS_SUCCESS,"cublasLt status ",int(v)); }
Plan& plan(int m,int n,int k,std::vector<int> config) {
 if(!handle)ck(cublasLtCreate(&handle));
 auto key=config;key.insert(key.end(),{m,n,k});auto it=plans.find(key);if(it!=plans.end())return it->second;
 Plan p;ck(cublasLtMatmulDescCreate(&p.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
 cublasOperation_t t=CUBLAS_OP_T;ck(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
 ck(cublasLtMatrixLayoutCreate(&p.a,CUDA_R_16BF,k,n,k));
 ck(cublasLtMatrixLayoutCreate(&p.b,CUDA_R_16BF,k,m,k));
 ck(cublasLtMatrixLayoutCreate(&p.c,CUDA_R_16BF,n,m,n));
 auto status=cublasLtMatmulAlgoInit(handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16BF,CUDA_R_16BF,CUDA_R_16BF,CUDA_R_16BF,config[0],&p.algo);
 for(int i=1;i<=8&&status==CUBLAS_STATUS_SUCCESS;i++) {
  uint32_t value=config[i];size_t bytes=i>=7?sizeof(uint16_t):sizeof(uint32_t);
  status=cublasLtMatmulAlgoConfigSetAttribute(&p.algo,(cublasLtMatmulAlgoConfigAttributes_t)i,&value,bytes);
 }
 size_t ws=64ul*1024*1024;cublasLtMatmulHeuristicResult_t result{};
 if(status==CUBLAS_STATUS_SUCCESS)status=cublasLtMatmulAlgoCheck(handle,p.op,p.a,p.b,p.c,p.c,&p.algo,&result);
 if(status!=CUBLAS_STATUS_SUCCESS||result.state!=CUBLAS_STATUS_SUCCESS||result.workspaceSize>ws){
  cublasLtMatmulPreference_t pref;ck(cublasLtMatmulPreferenceCreate(&pref));
  ck(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)));int count=0;
  ck(cublasLtMatmulAlgoGetHeuristic(handle,p.op,p.a,p.b,p.c,p.c,pref,1,&result,&count));TORCH_CHECK(count>0,"No supported cuBLASLt algorithm");p.algo=result.algo;cublasLtMatmulPreferenceDestroy(pref);
 }
 return plans.emplace(key,std::move(p)).first->second;
}
void run(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor workspace,std::vector<int> config){
 auto &p=plan(x.size(0),y.size(1),x.size(1),config);float alpha=1.0f,beta=0.0f;
 ck(cublasLtMatmul(handle,p.op,&alpha,w.data_ptr(),p.a,x.data_ptr(),p.b,&beta,y.data_ptr(),p.c,y.data_ptr(),p.c,&p.algo,workspace.data_ptr(),workspace.numel(),at::cuda::getCurrentCUDAStream()));
}
'''
_LT_MODULE=None
def lt_module():
 global _LT_MODULE
 if _LT_MODULE is None:
  _LT_MODULE=load_inline(name='muse_bf16_lt_complete_config',cpp_sources=LT_SOURCE,functions=['run'],extra_cflags=['-O3'],extra_ldflags=['-lcublasLt'],with_cuda=True,verbose=False)
 return _LT_MODULE

def lt_run(data,state,config):
 c=data['config'];x=data['x'];y=torch.empty((c['m'],c['n']),device=x.device,dtype=torch.bfloat16)
 workspace=torch.empty(64*1024*1024,device=x.device,dtype=torch.uint8)
 lt_module().run(x,state[c['layer']],y,workspace,config)
 return y

LT_CONFIGS={(8, 'qkv_gate'): [66, 448, 4, 2, 0, 1, 35, 0, 4], (8, 'pooler'): [66, 313, 1, 0, 0, 1, 35, 0, 4], (8, 'unpooler'): [66, 393, 8, 2, 0, 1, 35, 0, 4], (16, 'pooler'): [66, 313, 1, 0, 0, 1, 35, 0, 4], (16, 'unpooler'): [66, 312, 1, 0, 0, 1, 35, 0, 3], (32, 'qkv_gate'): [66, 16, 4, 2, 0, 1, 35, 0, 4], (32, 'pooler'): [66, 13, 1, 0, 0, 1, 35, 0, 4], (32, 'unpooler'): [66, 13, 1, 0, 0, 1, 35, 0, 3], (128, 'qkv_gate'): [66, 80, 1, 0, 0, 2, 35, 0, 7], (128, 'o'): [66, 18, 1, 0, 0, 3, 35, 0, 5], (128, 'pooler'): [66, 15, 1, 0, 0, 3, 35, 0, 5], (256, 'qkv_gate'): [66, 134, 1, 0, 0, 2, 35, 0, 9], (256, 'o'): [66, 20, 1, 0, 0, 1, 35, 0, 3], (256, 'pooler'): [66, 17, 1, 0, 0, 3, 35, 0, 5]}
def kernel_fn(data,state):
    c=data['config'];m=c['m']
    bucket=1 if m==1 else 8 if m<=8 else 16 if m<=16 else 32 if m<=32 else 128 if m<=128 else 256
    cfg=LT_CONFIGS.get((bucket,c['layer'])) if m<=256 else None
    if cfg is not None:
        return lt_run(data,state,cfg)
    return previous_kernel_fn(data,state)
