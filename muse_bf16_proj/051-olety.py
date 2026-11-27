# okc: problem=muse_bf16_proj
import hashlib
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
import re as _lh_re
_LH_PARENT=load_inline
_LH_CPP_PRE_CUDA='#include <optional>\n#include <torch/csrc/utils/pybind.h>\n#include <torch/csrc/Exceptions.h>\n#include <ATen/core/Tensor.h>\n#include <c10/util/Exception.h>\n#include <c10/cuda/CUDAStream.h>\nnamespace at::cuda{using c10::cuda::getCurrentCUDAStream;}\nnamespace torch{using namespace at;using std::nullopt;using std::optional;using Dtype=at::ScalarType;constexpr auto kUInt8=at::kByte;constexpr auto kInt8=at::kChar;constexpr auto kInt16=at::kShort;constexpr auto kInt32=at::kInt;constexpr auto kInt64=at::kLong;constexpr auto kUInt16=at::kUInt16;constexpr auto kUInt32=at::kUInt32;constexpr auto kUInt64=at::kUInt64;constexpr auto kFloat16=at::kHalf;constexpr auto kFloat32=at::kFloat;constexpr auto kFloat64=at::kDouble;}'
_LH_CPP_PRE_HOST='#include <optional>\n#include <torch/csrc/utils/pybind.h>\n#include <torch/csrc/Exceptions.h>\n#include <ATen/core/Tensor.h>\n#include <c10/util/Exception.h>\nnamespace torch{using namespace at;using std::nullopt;using std::optional;using Dtype=at::ScalarType;constexpr auto kUInt8=at::kByte;constexpr auto kInt8=at::kChar;constexpr auto kInt16=at::kShort;constexpr auto kInt32=at::kInt;constexpr auto kInt64=at::kLong;constexpr auto kUInt16=at::kUInt16;constexpr auto kUInt32=at::kUInt32;constexpr auto kUInt64=at::kUInt64;constexpr auto kFloat16=at::kHalf;constexpr auto kFloat32=at::kFloat;constexpr auto kFloat64=at::kDouble;}'
_LH_CU_PRE='#include <cuda.h>\n#include <cuda_runtime.h>\n#include <optional>\n#include <ATen/core/Tensor.h>\n#include <c10/util/Exception.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/cuda/CUDAException.h>\nnamespace at::cuda{using c10::cuda::getCurrentCUDAStream;}\nnamespace torch{using namespace at;using std::nullopt;using std::optional;using Dtype=at::ScalarType;constexpr auto kUInt8=at::kByte;constexpr auto kInt8=at::kChar;constexpr auto kInt16=at::kShort;constexpr auto kInt32=at::kInt;constexpr auto kInt64=at::kLong;constexpr auto kUInt16=at::kUInt16;constexpr auto kUInt32=at::kUInt32;constexpr auto kUInt64=at::kUInt64;constexpr auto kFloat16=at::kHalf;constexpr auto kFloat32=at::kFloat;constexpr auto kFloat64=at::kDouble;}'
_LH_HEAVY=_lh_re.compile('^[ \\t]*#[ \\t]*include[ \\t]*<(?:torch/extension\\.h|torch/types\\.h|torch/all\\.h|ATen/ATen\\.h|ATen/cuda/CUDAContext\\.h)>[ \\t]*$',_lh_re.M)
_LH_TOKEN=_lh_re.compile('\\b(?:torch|at|c10)::(?:\\w+::)*\\w+')
_LH_ALLOWED=_lh_re.compile('(?:torch|at)::Tensor|at::cuda::getCurrentCUDAStream|c10::cuda::getCurrentCUDAStream|torch::wrap_pybind_function|at::k[A-Z]\\w*|torch::k[A-Z]\\w*|at::BFloat16|at::Half|at::ScalarType(?:::\\w+)?|c10::cuda::CUDAGuard|c10::cuda::CUDAStream|at::cuda::CUDAStream|c10::BFloat16|c10::Half|at::IntArrayRef|at::TensorOptions|torch::TensorOptions|torch::Dtype|at::Device|torch::Device|at::DeviceType::CUDA|at::kCUDA|c10::kCUDA|c10::DeviceIndex|c10::cuda::current_device|at::cuda::current_device')
_LH_FT=_lh_re.compile('\\btorch::(?:empty|empty_like|empty_strided|zeros|zeros_like|ones|ones_like|full|full_like|arange|from_blob|tensor|rand|randn|randint|eye|linspace)\\b')
_LH_FA=[(_lh_re.compile(r),h)for r,h in[('\\bat::empty\\b','#include <ATen/ops/empty.h>'),('\\bat::empty_like\\b','#include <ATen/ops/empty_like.h>'),('\\bat::zeros\\b','#include <ATen/ops/zeros.h>'),('\\bat::from_blob\\b','#include <ATen/ops/from_blob.h>')]]
_LH_VF='#define AT_PER_OPERATOR_HEADERS\n#include <torch/csrc/autograd/generated/variable_factories.h>'
_LH_LOG={"light":[],"kept":[],"fallback":[]}
def _lh_extras(t):
 x=[_LH_VF]if _LH_FT.search(t)else[]
 x+=[h for r,h in _LH_FA if r.search(t)]
 return "".join(v+"\n"for v in x)
def _lh_load_inline(*args,**kw):
 if len(args)>3 or kw.get("no_implicit_headers")or kw.get("sycl_sources")or kw.get("use_pch"):
  return _LH_PARENT(*args,**kw)
 a=dict(zip(("name","cpp_sources","cuda_sources"),args))
 a.update(kw)
 cpp=a.get("cpp_sources")
 cu=a.get("cuda_sources")
 cpp=[cpp]if isinstance(cpp,str)else list(cpp or[])
 cu=[cu]if isinstance(cu,str)else list(cu or[])
 if not cu or not all(isinstance(s,str)for s in cpp+cu):
  return _LH_PARENT(*args,**kw)
 bad=sorted({m for s in cpp+cu for m in _LH_TOKEN.findall(s)if not(_LH_ALLOWED.fullmatch(m)or _LH_FT.fullmatch(m)or any(r.fullmatch(m)for r,h in _LH_FA))})
 if bad:
  _LH_LOG["kept"].append((a.get("name"),bad[:3]))
  return _LH_PARENT(*args,**kw)
 a["cpp_sources"]=[(_LH_CPP_PRE_CUDA if cu or a.get("with_cuda")else _LH_CPP_PRE_HOST)+"\n"+_lh_extras("\n".join(cpp))+"#line 2"]+[_LH_HEAVY.sub("",s)for s in cpp]
 if cu:
  a["cuda_sources"]=[_LH_CU_PRE+"\n"+_lh_extras("\n".join(cu))+"#line 4"]+[_LH_HEAVY.sub("",s)for s in cu]
 a["no_implicit_headers"]=True
 try:
  r=_LH_PARENT(**a)
 except Exception as e:
  _LH_LOG["fallback"].append(a.get("name"))
  print("LH FALLBACK %s: %s"%(a.get("name"),repr(e)[-300:]),flush=True)
  return _LH_PARENT(*args,**kw)
 _LH_LOG["light"].append(a.get("name"))
 return r
load_inline=_lh_load_inline
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
import re
class CudaParts:
 def __init__(self,**units):
  self.units=units
 def source(self,names,*parts):
  prefixes=sorted(((k[:-1],v)for k,v in names.items()if k.endswith("*")),key=lambda kv:-len(kv[0]))
  def rename(m):
   tok=m.group(0)
   if tok in names:
    return names[tok]
   for k,v in prefixes:
    if tok.startswith(k):
     return v+tok[len(k):]
   return tok
  return "".join(re.sub(r"[A-Za-z_][A-Za-z_0-9]*",rename,self.units[p])if p in self.units else p for p in parts)
SMALL_M_CUDA = CudaParts(
 ldw=r'''SMD int4 smtrace_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

''',
 ldx=r'''SMD uint4 smtrace_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

''',
 lde=r'''SMD uint32_t smtrace_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

''',
 prmt=r'''SMD uint32_t smtrace_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

''',
 mma=r'''SMD void smtrace_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

''',
 dec=r'''// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SMD void smtrace_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = smtrace_prmt(T0, T1, cm);
  const uint32_t hhi = smtrace_prmt(T0, T1, cm >> 16);
  a[0] = smtrace_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = smtrace_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = smtrace_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = smtrace_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

''',
 order_point=r'''// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SMD void smtrace_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) smtrace_never(p);
}

''',
 mapa=r'''SMD uint32_t smtrace_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

''',
 mbar_init=r'''SMD void smtrace_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

''',
 mbar_expect=r'''SMD void smtrace_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

''',
 st_async4=r'''SMD void smtrace_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

''',
 mbar_try=r'''SMD bool smtrace_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

''',
 wait_bar=r'''// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
SMD void smtrace_wait_bar(uint32_t bar) {
  if (smtrace_mbar_try(bar)) return;
  const uint64_t t0 = smtrace_gtime();
  while (!smtrace_mbar_try(bar))
    if (smtrace_gtime() - t0 > 20000000ull) __trap();
}

''',
 shfl_xor4=r'''SMD float4 smtrace_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

''',
 SmFmt=r'''template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };

''',
 decode=r'''template <int FMT>
SMD void smtrace_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < SmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      smtrace_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      smtrace_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      smtrace_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      smtrace_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

''',
 patch=r'''// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SMD void smtrace_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

''',
 reduce=r'''// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SMD void smtrace_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smtrace_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

''',
 smem_optin=r'''static int smtrace_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

''',
 launch=r'''int smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
''')
OLAYER_FAMILY_CUDA = CudaParts(
 wait=r'''OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
''',
 tma=r'''OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

''',
 map=r'''int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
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
''',
 launch_t=r'''namespace {  // internal linkage: no GNU_UNIQUE static shared with another build of this module in one process
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
}  // namespace
''',
 launch=r'''int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
''')
SM_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int sm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""
SM_ESC_CAP=32
def _to_i32(v):
 return torch.where(v>=2**31,v-2**32,v).to(torch.int32)
def sm_geometry(R,C,rt,wr,wk,ku,s):
 if R%(wr*rt)or C!=s*wk*ku:
  return None
 gx=R//(wr*rt)
 return gx,wr*wk,gx*s*wr*wk
def sm_stream(pk,rt,wr,wk,ku,s):
 data=pk["data"]
 R,C,B=data.shape
 geo=sm_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None:
  return None
 gx,nw,G=geo
 dev=data.device
 si=torch.arange(ku,device=dev).view(ku,1,1)
 gw=torch.arange(G,device=dev).view(1,G,1)
 j=torch.arange(rt,device=dev).view(1,1,rt)
 cta,warp=gw//nw,gw%nw
 by,bx=cta//gx,cta%gx
 wri,wki=warp%wr,warp//wr
 tile=(bx*wr+wri)*rt+j
 chunk=(by*wk+wki)*ku+si
 idx=(tile*C+chunk).reshape(-1)
 wp=data.view(R*C,B)[idx].contiguous().view(-1)
 esc=torch.full((G,SM_ESC_CAP),-1,dtype=torch.int32,device=dev)
 if pk["esc"]is not None and pk["esc"][0].numel():
  er,ec,el,ev,x7,half=pk["esc"]
  bx_e,rem=er//(wr*rt),er%(wr*rt)
  wr_e,j_e=rem//rt,rem%rt
  by_e,rem2=ec//(wk*ku),ec%(wk*ku)
  wk_e,s_e=rem2//ku,rem2%ku
  g_e=(by_e*gx+bx_e)*nw+wk_e*wr+wr_e
  seq=s_e*rt+j_e
  if int(seq.max())>=(1<<14)-1:
   return None
  counts=torch.bincount(g_e,minlength=G)
  if int(counts.max())>SM_ESC_CAP:
   return None
  order=torch.argsort(g_e*(1<<14)+seq)
  g_s,seq_s=g_e[order],seq[order]
  rank=torch.arange(len(g_s),device=dev)-torch.searchsorted(g_s,g_s)
  reg=ev[order]//2+16*half[order]
  entry=(seq_s.long()<<18)|(el[order].long()<<13)|(reg.long()<<8)|((ev[order]%2).long()<<7)|x7[order].long()
  esc[g_s,rank]=_to_i32(entry)
 return{"wp":wp,"esc":esc,"t01":pk["t01"],"u01":pk["u01"],"fmt":pk["fmt"],"max_esc":int((esc!=-1).sum(1).max())}
def _mma(n):
 regs=', '.join(f'%{i}'for i in range(n//2))
 outs=', '.join(f'"+f"(d[{i}])'for i in range(n//2))
 return f'''__device__ __forceinline__ void rr_mma_{n}(float* d, uint64_t a, uint64_t b) {{
    asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(a), "l"(b));
}}'''
ROUTER_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void rr_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD uint32_t rr_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD void rr_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t rr_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void rr_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
@@MMA@@

template<int BN,int S,int ST,int SW,int RED,int PIPE>
__global__ __launch_bounds__((PIPE&2)?256:128) void rr_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=WB*2+XB;
  constexpr int NF=64*BN, NV=NF/4, OWN=NV/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rr_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rr_expect(b,SB);
    rr_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);
    rr_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rr_init(bars+i*8,1); if constexpr(PIPE&2) rr_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rr_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      const uint64_t dx=rr_desc(x+q*32),dh=rr_desc(w+q*32),dl=rr_desc(w+WB+q*32);
      @@CALL_H@@; @@CALL_L@@;
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
  for(int j=0;j<BN/8;j++) {
    const int v=j*128+tid, dst=v/OWN, local=v%OWN;
    const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    const uint32_t addr=recv+(rank*OWN+local)*16;
    if(dst==rank) *(float4*)(sm+(addr-base))=val;
    else rr_push(rr_map(addr,dst),val,rr_map(rb,dst));
  }
  __syncthreads();
  rr_wait(rb,0);
  for(int t=tid;t<OWN;t+=128) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int r=0;r<S;r++) rr_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
    emit(rank*OWN+t,sum);
  }
}

typedef CUresult (*RR_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rr_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box) {
  static RR_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

namespace {  // internal linkage: no GNU_UNIQUE static shared with another build of this module in one process
template<int BN,int S,int ST,int SW,int RED,int PIPE>
int rr_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*(2*NR+TM)*128+ST*8*((PIPE&2)?2:1)+48+(RED>=1?64*BN*4:0);
  auto fn=rr_kernel<BN,S,ST,SW,RED,PIPE>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rr_map_host(&tw,w,64,256*128*2,NR*2);if(e)return e;
  e=rr_map_host(&tx,x,8192,m,TM);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
}  // namespace
int rr_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){@@CASES@@ default:return -99;}
}
'''
ROUTER_CPP = '''#include <pybind11/pybind11.h>
#include <stdint.h>
int rr_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
'''
def build_router(configs):
 src=ROUTER_CUDA.replace('@@MMA@@','\n'.join(_mma(n)for n in sorted({c[0]for c in configs})))
 for tag,a,b in[('H','dh','dx'),('L','dl','dx')]:
  src=src.replace('@@CALL_'+tag+'@@',' '.join(f'if constexpr(BN=={n}) rr_mma_{n}(acc,{a},{b});'for n in sorted({c[0]for c in configs})))
 cases='\n'.join(f'case {i}: return rr_launch_t<{",".join(map(str,c))}>(w,x,out,m,stream,query);'for i,c in enumerate(configs))
 src=src.replace('@@CASES@@',cases)
 name='router_'+hashlib.sha256(src.encode()).hexdigest()[:12]
 return load_inline(name,ROUTER_CPP,cuda_sources=src,functions=['rr_launch'],
  extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
  no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
def pack_router(w,nr):
 hi=w.to(torch.bfloat16)
 lo=(w-hi.float()).to(torch.bfloat16)
 return torch.stack([p.view(256//nr,nr,128,64).permute(0,2,1,3)for p in(hi,lo)],dim=2).contiguous().view(-1,64)
ROUTER_CONFIGS=[(32,16,4,1,2,1),(32,8,4,0,2,1),(64,4,8,1,2,3)]
OLAYER_CUDA = OLAYER_FAMILY_CUDA.source({},
 r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
''',
 'wait',
 r'''OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
''',
 'tma',
 r'''template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        ol_arrive(empty+(done%ST)*8);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
''',
 'map',
 'launch_t',
 'launch')
OLAYER_CPP = '''#include <pybind11/pybind11.h>
#include <stdint.h>
int ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
'''
def olayer_source(configs)->str:
 ns=sorted({c[0]for c in configs})
 functions=[]
 for n in ns:
  regs=','.join(f'%{i}'for i in range(n//2))
  outs=','.join(f'"+f"(a[{i}])'for i in range(n//2))
  functions.append(f'''OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{
          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));
        }}''')
 cases='\n'.join(f'case {i}: return ol_launch_t<{",".join(map(str,tuple(c)+(1,) if len(c)==6 else c))}>(x,w,out,m,stream,query);'for i,c in enumerate(configs))
 calls='\n'.join(f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);'for n in ns)
 return OLAYER_CUDA.replace('@@MMA@@','\n'.join(functions)).replace('@@CASES@@',cases).replace('@@CALL@@',calls)
def build_olayer(configs):
 for cfg in configs:
  bn,bk,st,pipe,pack,hint,*groups=cfg
  tw=groups[0]if groups else 1
  if(bn<16 or bn>256 or bn%8 or bk not in(64,128,256)or st<1 or st*((64+bn*tw)*bk*2+16)>227000 or pipe not in(0,1,2,3)
   or(pipe&1 and st<2)or pack not in(0,1,2)or hint not in(0,1)or tw not in(1,2)or bn*tw>256 or(tw>1 and not pipe&2)):
   raise ValueError(f'unsupported olayer configuration: {cfg}')
 source=olayer_source(configs)
 name='olayer_'+hashlib.sha256(source.encode()).hexdigest()[:12]
 return load_inline(name,OLAYER_CPP,cuda_sources=source,functions=['ol_launch'],
  extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
  no_implicit_headers=True,with_pytorch_error_handling=False)
def pack_olayer(weight)->torch.Tensor:
 columns=torch.arange(64,device=weight.device)[None,:]^((torch.arange(64,device=weight.device)[:,None]&7)*8)
 tiled=weight.reshape(128,64,16,64).permute(0,2,1,3)
 return tiled.gather(-1,columns.expand(128,16,64,64)).contiguous()
OLAYER_NEARBY_CONFIGS={bn:(bn,128,4,3,1,1)if bn<=128 else(bn,64,min(8,227000//((64+bn)*128+16)),3,1,1)
 for bn in range(72,249,8)}
import time
tt_lt__LT_CPP = r'''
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

bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
  if (attr >= 7) {
    uint16_t v = value;
    return cublasLtMatmulAlgoConfigSetAttribute(&a,
      (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
  }
  uint32_t v = value;
  return cublasLtMatmulAlgoConfigSetAttribute(&a,
    (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}

std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> values(bytes / sizeof(uint32_t));
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, values.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS)
    return {0};
  return values;
}

uint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  uint32_t v = 0;
  size_t written = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &written);
  return v;
}

struct LtContext {
  cublasLtHandle_t handle = nullptr;
  torch::Tensor workspace;
  explicit LtContext(torch::Tensor ws) : workspace(ws) {
    c10::cuda::CUDAGuard guard(ws.device());
    LT_OK(cublasLtCreate(&handle));
  }
  ~LtContext() { if (handle) cublasLtDestroy(handle); }
};

struct LtPlan {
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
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
tt_lt__LT_WORKSPACE_BYTES=128<<20
tt_lt__LT_H200_FIXED={(256,'o'):(2,0,[66,17,1,0,0,0,35,0,2]),(128,'unpooler'):(2,0,[66,18,1,0,0,3,35,0,5]),(256,'unpooler'):(3,0,[66,20,1,0,0,4,35,0,2]),(128,'qkv_gate'):(0,0,[66,92,1,0,0,0,35,0,5]),(256,'qkv_gate'):(0,0,[66,124,1,0,0,0,35,0,2]),(128,'pooler'):(2,0,[66,15,1,0,0,4,35,0,2]),(256,'pooler'):(3,0,[66,18,1,0,0,0,35,0,2])}
tt_lt__LT_H200_VERSION=130101
tt_lt__LT_EXT=None
def tt_lt__lt_build():
 global tt_lt__LT_EXT
 if tt_lt__LT_EXT is None:
  tt_lt__LT_EXT=load_inline(name='muse_cublaslt_v1',cpp_sources=tt_lt__LT_CPP,with_cuda=True,extra_cflags=['-O3','-std=c++20'],extra_ldflags=['-l:libcublasLt.so.13'],verbose=False)
 return tt_lt__LT_EXT
tt_v10_sm2_SMALLM2_CUDA_TEMPLATE_B5P = SMALL_M_CUDA.source({'smtrace*': 'smallm2', 'SMD': 'SMALLM2D'},
 r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMALLM2D __device__ __forceinline__

''',
 'ldw',
 'ldx',
 'lde',
 'prmt',
 'mma',
 'dec',
 r'''// C11 (FMT 5) loads: the code and sign words of one unit.
SMALLM2D uint2 smallm2_ldw2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

SMALLM2D uint32_t smallm2_ldw1(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// C11: this lane's repair word R1:R0 of its next unit, popped from its queue q2:q1:q0 (LSB first): a 2-bit count n,
// then n 5-bit fields f, field f setting bit 2 f; the queue then drops 2 + 5 n bits.
SMALLM2D void smallm2_c11pop(uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& R0, uint32_t& R1) {
  const uint32_t n = q0 & 3u;
  const uint64_t r = ((uint64_t)((n + 3u) >> 2) << ((q0 >> 1) & 62u)) | ((uint64_t)((n + 2u) >> 2) << ((q0 >> 6) & 62u)) |
                     ((uint64_t)((n + 1u) >> 2) << ((q0 >> 11) & 62u));
  R0 = (uint32_t)r;
  R1 = (uint32_t)(r >> 32);
  const uint32_t s = 2u + 5u * n;
  q0 = __funnelshift_r(q0, q1, s);
  q1 = __funnelshift_r(q1, q2, s);
  q2 >>= s;
}

// C11: 8 weights of one k16 step. CM: 2-bit codes in bits 0-1 of each nibble plus the repair flag in bit 2; SL / SH:
// signs of values 0-3 / 4-7 at bits 7, 15, 23, 31. T0 / T1: this lane's tables (default exponent per code / the other).
SMALLM2D void smallm2_dec11(uint32_t L0, uint32_t L1, uint32_t CM, uint32_t SL, uint32_t SH, uint32_t T0, uint32_t T1,
                    uint32_t* a) {
  const uint32_t hl = smallm2_prmt(T0, T1, CM) | (SL & 0x80808080u);
  const uint32_t hh = smallm2_prmt(T0, T1, CM >> 16) | (SH & 0x80808080u);
  a[0] = smallm2_prmt(L0, hl, 0x5140u);
  a[1] = smallm2_prmt(L0, hl, 0x7362u);
  a[2] = smallm2_prmt(L1, hh, 0x5140u);
  a[3] = smallm2_prmt(L1, hh, 0x7362u);
}

__device__ __noinline__ void smallm2_never(void* p) { asm volatile("trap;"); }

''',
 'order_point',
 r'''SMALLM2D uint32_t smallm2_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMALLM2D uint32_t smallm2_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

''',
 'mapa',
 'mbar_init',
 'mbar_expect',
 r'''SMALLM2D void smallm2_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMALLM2D void smallm2_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMALLM2D void smallm2_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

''',
 'st_async4',
 'mbar_try',
 r'''SMALLM2D uint64_t smallm2_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

''',
 'wait_bar',
 r'''SMALLM2D void smallm2_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

''',
 'shfl_xor4',
 r'''SMALLM2D void smallm2_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMALLM2D void smallm2_store(float* p, float v) { *p = v; }

template <int FMT> struct Smallm2Fmt;
template <> struct Smallm2Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Smallm2Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Smallm2Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Smallm2Fmt<3> { static constexpr int NL = 6, NA = 2; };
template <> struct Smallm2Fmt<5> { static constexpr int NL = 3, NA = 1; };   // C11: low bytes x2, codes + signs

template <int FMT>
SMALLM2D void smallm2_decode(const int4 (&w)[Smallm2Fmt<FMT>::NL], uint32_t (&A)[Smallm2Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1, uint32_t R0 = 0u, uint32_t R1 = 0u) {
  if constexpr (FMT == 5) {
    // C11: w[0] / w[1] low bytes, w[2] = {W0, W1, S}; R1:R0 = this lane's repair word of the unit. Selector of group 0
    // (2): code bits of W0 (W1) | repair bits 4 j + 2; group 1 (3): (W >> 2) code bits | repair bits, the repair of
    // value j sitting at bit 4 j + 4 (value 7 at bit 0, brought in by the funnel shift).
    const uint32_t W0 = (uint32_t)w[2].x, W1 = (uint32_t)w[2].y, S = (uint32_t)w[2].z, t1 = T1 - T0;
    smallm2_dec11(w[0].x, w[0].y, (W0 & 0x33333333u) | (R0 & 0xCCCCCCCCu), S, S << 1, T0, t1, A + 0);
    smallm2_dec11(w[0].z, w[0].w, __funnelshift_r((W0 & 0xCCCCCCCCu) | (R0 & 0x33333333u), R0, 2), S << 2, S << 3, T0, t1,
              A + 4);
    smallm2_dec11(w[1].x, w[1].y, (W1 & 0x33333333u) | (R1 & 0xCCCCCCCCu), S << 4, S << 5, T0, t1, A + 8);
    smallm2_dec11(w[1].z, w[1].w, __funnelshift_r((W1 & 0xCCCCCCCCu) | (R1 & 0x33333333u), R1, 2), S << 6, S << 7, T0, t1,
              A + 12);
  } else if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Smallm2Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Smallm2Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      smallm2_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      smallm2_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      smallm2_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      smallm2_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

''',
 'patch',
 'reduce',
 r'''// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) smallm2_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Smallm2Fmt<FMT>::NL, NA = Smallm2Fmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3 || FMT == 5;   // FMT 5 keeps the escape queue
  constexpr bool HILO = FMT == 2 || FMT == 3;
  constexpr bool NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (OPT & 32) ? blockIdx.x * NW + warp : (blockIdx.y * GX + blockIdx.x) * NW + warp; // B5FIX F1e (S==1 via CS==1, asserted)
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (OPT & 32) ? wk * KU : (blockIdx.y * WK + wk) * KU; // B5FIX F1e
    if constexpr (OPT & 32) { static_assert(CS == 1, "B5FIX F1e needs S==1"); } // B5FIX F1e proof pin (emits nothing)
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = smallm2_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {

    if constexpr (C12 && !RO) {
      if constexpr (OPT & 512) {   // E16 form A: lane l reads slot l & 15
        my_e = smallm2_lde(esc + (((size_t)gw * 32 + lane) & ~(size_t)16));
      } else {
        my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);
      }
    }

    }

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    // C11 (FMT 5): 1408 B units; low-byte planes through int4 lanes, word planes through u32 lanes.
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(wp);
    const int4* wq5 = reinterpret_cast<const int4*>(wb + (size_t)gw * RT * 1408) + lane;
    const uint32_t* wc5 = reinterpret_cast<const uint32_t*>(wb + (size_t)gw * RT * 1408 + 1024) + lane;
    const size_t sstride5 = (size_t)G * RT * 88;   // int4 per stage; the u32 stride is 4x
    uint32_t c11_q0 = 0u, c11_q1 = 0u, c11_q2 = 0u, c11_r0 = 0u, c11_r1 = 0u;
    if constexpr (FMT == 5 && (OPT & 128)) {   // s17 Q8: a 64-bit queue per lane behind the escape slots
      const uint2 q01 = smallm2_ldw2(reinterpret_cast<const uint2*>(esc + ((OPT & 256) ? (size_t)G * 16 + 16 :
                                     (size_t)G * 32)) +
                                     (size_t)gw * 32 + lane);
      c11_q0 = q01.x;
      c11_q1 = q01.y;
    } else if constexpr (FMT == 5) {   // this lane's 96-bit repair queue, issued before the first units' loads
      const unsigned char* mb = wb + (size_t)G * KU * RT * 1408 + (size_t)gw * 384;
      const uint2 q01 = smallm2_ldw2(reinterpret_cast<const uint2*>(mb) + lane);
      c11_q0 = q01.x;
      c11_q1 = q01.y;
      c11_q2 = smallm2_ldw1(reinterpret_cast<const uint32_t*>(mb + 256) + lane);
    }
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
      if constexpr (FMT == 5) {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const int4* uq = wq5 + (size_t)s * sstride5 + j * 88;
          const uint32_t* uc = wc5 + (size_t)s * sstride5 * 4 + j * 352;
          w[slot][j][0] = smallm2_ldw(uq);
          w[slot][j][1] = smallm2_ldw(uq + 32);
          w[slot][j][2] = make_int4((int)smallm2_ldw1(uc), (int)smallm2_ldw1(uc + 32), (int)smallm2_ldw1(uc + 64), 0);
        }
      } else {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = smallm2_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);

    if constexpr (FMT == 5) {
      // C11 prologue: this lane's decode table T0 (default third bit per code, queue bits 92-95; T1 stays the image's
      // 2 T0 + 4, the lane's is T1 - T0) and unit 0's repair word. Units decode in order (RT 1, ST 1).
      static_assert(RT == 1 && ST == 1 && RED == 0 && !HILO && (DIAG & 28) == 0, "C11: RT 1, ST 1, RED 0, one matrix");
      T0 += ((((OPT & 128) ? c11_q1 : c11_q2) >> 28) * 0x00810204u) & 0x04040404u;   // Q8: default bits 60-63
      smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);
    }
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr ((C12 && !RO) && !((OPT & 32) && (OPT & 64))) nxt = __shfl_sync(0xffffffffu, my_e, 0); // B5FIX F2p: F2 seeds late at copy 0

    if constexpr (OPT & 32) {
      static_assert(KU == 8 && ST == 1 && MT == 1 && RT == 1, "B5FIX: pool8 loop tile only");
      static_assert(CS == 1 && CN == 4096 && CK == 8192 && (DIAG & 1) == 0, "B5FIX: pool8 geometry only");
      static_assert((FMT == 1 || FMT == 5) && RED == 0 && NA == 1 && !HILO, "B5FIX: pool8 C12/C11 RED0 only");
      { const int s = 0; const int si = 0; // B5FIX F1a copy 0 (ST==1: s-loop is one trip)
      /* B5FIX F1a: ST==3 break deleted (ST==1 asserted; dead). */
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        load(s, si + ST); // B5FIX F1a: unconditional prefetch to stage 1
        if constexpr ((OPT & 32) && (OPT & 64)) nxt = __shfl_sync(0xffffffffu, my_e, 0); // B5FIX F2p: late seed (F2 only)
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      } // B5FIX F1a end copy 0
      { const int s = 0; const int si = 1; // B5FIX F1a copy 1 (ST==1: s-loop is one trip)
      /* B5FIX F1a: ST==3 break deleted (ST==1 asserted; dead). */
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        load(s, si + ST); // B5FIX F1a: unconditional prefetch to stage 2
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      } // B5FIX F1a end copy 1
      { const int s = 0; const int si = 2; // B5FIX F1a copy 2 (ST==1: s-loop is one trip)
      /* B5FIX F1a: ST==3 break deleted (ST==1 asserted; dead). */
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        load(s, si + ST); // B5FIX F1a: unconditional prefetch to stage 3
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      } // B5FIX F1a end copy 2
      { const int s = 0; const int si = 3; // B5FIX F1a copy 3 (ST==1: s-loop is one trip)
      /* B5FIX F1a: ST==3 break deleted (ST==1 asserted; dead). */
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        load(s, si + ST); // B5FIX F1a: unconditional prefetch to stage 4
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      } // B5FIX F1a end copy 3
      { const int s = 0; const int si = 4; // B5FIX F1a copy 4 (ST==1: s-loop is one trip)
      /* B5FIX F1a: ST==3 break deleted (ST==1 asserted; dead). */
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        load(s, si + ST); // B5FIX F1a: unconditional prefetch to stage 5
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      } // B5FIX F1a end copy 4
      { const int s = 0; const int si = 5; // B5FIX F1a copy 5 (ST==1: s-loop is one trip)
      /* B5FIX F1a: ST==3 break deleted (ST==1 asserted; dead). */
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        load(s, si + ST); // B5FIX F1a: unconditional prefetch to stage 6
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      } // B5FIX F1a end copy 5
      { const int s = 0; const int si = 6; // B5FIX F1a copy 6 (ST==1: s-loop is one trip)
      /* B5FIX F1a: ST==3 break deleted (ST==1 asserted; dead). */
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        load(s, si + ST); // B5FIX F1a: unconditional prefetch to stage 7
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      } // B5FIX F1a end copy 6
      { const int s = 0; const int si = 7; // B5FIX F1a copy 7 (ST==1: s-loop is one trip)
      /* B5FIX F1a: ST==3 break deleted (ST==1 asserted; dead). */
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        /* B5FIX F1a: copy-7 prefetch deleted (si+ST==KU). */
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      } // B5FIX F1a end copy 7
    } else {
#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        if (si + ST < KU) load(s, si + ST);
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) smallm2_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      }
    }
    }

    float r[RT][MT][4];
    if constexpr (OPT & 32) {
      static_assert(KU == 8 && ST == 1 && MT == 1 && RT == 1, "B5FIX: pool8 loop tile only");
      static_assert(CS == 1 && CN == 4096 && CK == 8192 && (DIAG & 1) == 0, "B5FIX: pool8 geometry only");
      static_assert((FMT == 1 || FMT == 5) && RED == 0 && NA == 1 && !HILO, "B5FIX: pool8 C12/C11 RED0 only");
      (void)r; // B5FIX F1d: r unused in FIX (uses read acc); D368 decl stays unconditional.
    } else {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
    }

    const int RB = WR * RT * 16;
    const int row0 = blockIdx.x * RB;
    if constexpr (!NORED) {
      // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
      auto emit_full = [&](int idx, float4 v) {
        const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
          const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
          if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
        }
      };
      auto emit_compact = [&](int idx, float4 v) {
        const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = 2 * t + (c & 1);
          const int row = row0 + tile * 16 + g + 8 * (c >> 1);
        }
      };
      float4* part = reinterpret_cast<float4*>(smem);
      const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
          if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
          if constexpr (OPT & 32) {
            static_assert(KU == 8 && ST == 1 && MT == 1 && RT == 1, "B5FIX: pool8 loop tile only");
            static_assert(CS == 1 && CN == 4096 && CK == 8192 && (DIAG & 1) == 0, "B5FIX: pool8 geometry only");
            static_assert((FMT == 1 || FMT == 5) && RED == 0 && NA == 1 && !HILO, "B5FIX: pool8 C12/C11 RED0 only");
            // B5FIX F1f: index from tid (warp lanes tile the CTA; RT==MT==1 asserted).
            part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : (tid + (size_t)(j * MT + n) * 32)] =
                make_float4((HILO ? acc[0][j][n][0] + acc[NA - 1][j][n][0] : acc[0][j][n][0]), (HILO ? acc[0][j][n][1] + acc[NA - 1][j][n][1] : acc[0][j][n][1]), (HILO ? acc[0][j][n][2] + acc[NA - 1][j][n][2] : acc[0][j][n][2]), (HILO ? acc[0][j][n][3] + acc[NA - 1][j][n][3] : acc[0][j][n][3])); // B5FIX F1d
          } else {
          part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
              make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          }
      __syncthreads();
      smallm2_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
    }
  }
}

''',
 'smem_optin',
 r'''// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int smallm2_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = smallm2_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = smallm2_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
''')
tt_v10_sm2_SMALLM2_CPP='\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
tt_v10_sm2_SMALLM2_SIGN_POS=(3,19,7,23,11,27,15,31)
tt_v10_sm2_SMALLM2_ESC_CAP=32
def tt_v10_sm2_smallm2_cuda_source(instances,template=None):
 cases=[]
 for i,inst in enumerate(instances):
  args=', '.join((str(v)for v in inst+(0,)*(15-len(inst))))
  cases.append(f'    case {i}: return smallm2_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
 return template.replace('@@CASES@@','\n'.join(cases))
def tt_v10_sm2_smallm2_build(instances,name='smallm2_gemv',extra_cuda='',extra_cpp='',extra_funcs=(),template=None):
 return load_inline(name,tt_v10_sm2_SMALLM2_CPP+extra_cpp,cuda_sources=tt_v10_sm2_smallm2_cuda_source(instances,template)+extra_cuda,functions=['smallm2_launch',*extra_funcs],extra_cuda_cflags=['-O3','-lineinfo'],no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
def _gemv_units(w):
 n,k=w.shape
 bits=w.contiguous().view(torch.int16).to(torch.int32)&65535
 v=bits.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7)
 return v.reshape(n//16,k//64,32,32)
def _to_i16(v):
 return torch.where(v>=32768,v-65536,v).to(torch.int16)
def tt_v10_sm2_smallm2_bf16_bytes(v):
 r,c=v.shape[:2]
 words=_to_i16(v.view(r,c,32,4,8).permute(0,1,3,2,4)).contiguous()
 return words.view(torch.uint8).view(r,c,2048)
def tt_v10_sm2_smallm2_c12_bytes(v):
 r,c=v.shape[:2]
 dev=v.device
 lo=v&255
 sign=v>>15
 eh=v>>8&127
 hist=torch.bincount(eh.flatten(),minlength=128).cpu()
 window=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(window.argmax())
 d=eh-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 nib=(torch.arange(8,device=dev)*4).long()
 pos=torch.tensor(tt_v10_sm2_SMALLM2_SIGN_POS,device=dev).long()
 code=((d.view(r,c,32,4,8).long()<<nib)+(sign.view(r,c,32,4,8).long()<<pos)).sum(-1)
 code=_to_i32(code).contiguous().view(torch.uint8).view(r,c,32,16)
 lo8=lo.to(torch.uint8)
 data=torch.stack([lo8[...,:16],lo8[...,16:],code],dim=2).reshape(r,c,1536).contiguous()
 er,ec,el,ev=(~inwin).nonzero().unbind(1)
 xor7=eh[er,ec,el,ev]^base
 return(data,base,(er,ec,el,ev,xor7))
def tt_v10_sm2_smallm2_c12_unpack(data,base,esc):
 r,c=data.shape[:2]
 dev=data.device
 p=data.view(r,c,3,32,16)
 lo=torch.cat([p[:,:,0],p[:,:,1]],dim=-1).to(torch.int32)
 code=p[:,:,2].contiguous().view(torch.int32).view(r,c,32,4).long()&4294967295
 nib=(torch.arange(8,device=dev)*4).long()
 pos=torch.tensor(tt_v10_sm2_SMALLM2_SIGN_POS,device=dev).long()
 d=(code[...,None]>>nib&7).reshape(r,c,32,32)
 sg=(code[...,None]>>pos&1).reshape(r,c,32,32)
 val=(sg<<15|base+d<<8).to(torch.int32)|lo
 er,ec,el,ev,xor7=esc
 val[er,ec,el,ev]^=(xor7<<8).to(torch.int32)
 return val
def _gemv_table(base):
 t0=base|base+1<<8|base+2<<16|base+3<<24
 t1=base+4|base+5<<8|base+6<<16|base+7<<24
 v=t0|t1<<32
 return v-2**64 if v>=2**63 else v
def tt_v10_sm2_smallm2_pack_format(w,fmt):
 if fmt in(2,3):
  hi=w.to(torch.bfloat16)
  lo=(w-hi.float()).to(torch.bfloat16)
  mats=[_gemv_units(hi),_gemv_units(lo)]
 else:
  mats=[_gemv_units(w)]
 if fmt in(0,2):
  data=torch.cat([tt_v10_sm2_smallm2_bf16_bytes(v)for v in mats],dim=-1).contiguous()
  return{'data':data,'t01':0,'u01':0,'esc':None,'fmt':fmt}
 parts,tabs,escs=([],[],[])
 for h,v in enumerate(mats):
  data,base,esc=tt_v10_sm2_smallm2_c12_bytes(v)
  if not torch.equal(tt_v10_sm2_smallm2_c12_unpack(data,base,esc),v):
   return None
  parts.append(data)
  tabs.append(_gemv_table(base))
  escs.append(esc+(torch.full_like(esc[0],h),))
 esc=tuple((torch.cat([e[i]for e in escs])for i in range(6)))
 return{'data':torch.cat(parts,dim=-1).contiguous(),'t01':tabs[0],'u01':tabs[-1]if fmt==3 else 0,'esc':esc,'fmt':fmt,'n_esc':int(esc[0].numel())}
def tt_v10_sm2_smallm2_stream(pk,rt,wr,wk,ku,s):
 data=pk['data']
 R,C,B=data.shape
 geo=sm_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None:
  return None
 gx,nw,G=geo
 dev=data.device
 si=torch.arange(ku,device=dev).view(ku,1,1)
 gw=torch.arange(G,device=dev).view(1,G,1)
 j=torch.arange(rt,device=dev).view(1,1,rt)
 cta,warp=(gw//nw,gw%nw)
 by,bx=(cta//gx,cta%gx)
 wri,wki=(warp%wr,warp//wr)
 tile=(bx*wr+wri)*rt+j
 chunk=(by*wk+wki)*ku+si
 idx=(tile*C+chunk).reshape(-1)
 wp=data.view(R*C,B)[idx].contiguous().view(-1)
 esc=torch.full((G,tt_v10_sm2_SMALLM2_ESC_CAP),-1,dtype=torch.int32,device=dev)
 if pk['esc']is not None and pk['esc'][0].numel():
  er,ec,el,ev,x7,half=pk['esc']
  bx_e,rem=(er//(wr*rt),er%(wr*rt))
  wr_e,j_e=(rem//rt,rem%rt)
  by_e,rem2=(ec//(wk*ku),ec%(wk*ku))
  wk_e,s_e=(rem2//ku,rem2%ku)
  g_e=(by_e*gx+bx_e)*nw+wk_e*wr+wr_e
  seq=s_e*rt+j_e
  if int(seq.max())>=(1<<14)-1:
   return None
  counts=torch.bincount(g_e,minlength=G)
  if int(counts.max())>tt_v10_sm2_SMALLM2_ESC_CAP:
   return None
  order=torch.argsort(g_e*(1<<14)+seq)
  g_s,seq_s=(g_e[order],seq[order])
  rank=torch.arange(len(g_s),device=dev)-torch.searchsorted(g_s,g_s)
  reg=ev[order]//2+16*half[order]
  entry=seq_s.long()<<18|el[order].long()<<13|reg.long()<<8|(ev[order]%2).long()<<7|x7[order].long()
  esc[g_s,rank]=_to_i32(entry)
 return{'wp':wp,'esc':esc,'t01':pk['t01'],'u01':pk['u01'],'fmt':pk['fmt'],'max_esc':int((esc!=-1).sum(1).max())}
def tt_v10_sm2_smallm2_launch_raw(ext,inst_id,sp,x,out,n,cfg,query=0):
 wr,wk,ku,s=cfg
 m,k=x.shape
 return ext.smallm2_launch(inst_id,sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),m,n,k,wr,wk,ku,s,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream,query)
def _gemv_rows(layer,m,n_full):
 return 1024 if layer=='unpooler'and m<=8 else n_full
def _gemv_bf16_twin(inst):
 return(inst[0]-1,)+inst[1:]if inst[0]in(1,3)else None
def _gemv_verify_onehot(launch_raw,ext,inst_id,sp,exact,cfg,rows_per_launch=8):
 n,k=exact.shape
 mm=rows_per_launch
 dev=exact.device
 out_dtype=torch.float32 if exact.dtype==torch.float32 else torch.bfloat16
 got=torch.empty(k//mm,mm,n,dtype=out_dtype,device=dev)
 eye=torch.eye(k,dtype=torch.bfloat16,device=dev).view(k//mm,mm,k)
 for i in range(k//mm):
  if launch_raw(ext,inst_id,sp,eye[i],got[i],n,cfg)!=0:
   return False
 return bool(torch.equal(got.view(k,n),exact.t().to(out_dtype)))
def _gemv_verify_random(launch_raw,ext,inst_id,sp,w_rows,cfg,ms,seed=11):
 n,k=w_rows.shape
 is_router=w_rows.dtype==torch.float32
 tol=0.0001 if is_router else 0.01
 gen=torch.Generator(device=w_rows.device).manual_seed(seed)
 for m in ms:
  x=torch.randn((m,k),generator=gen,device=w_rows.device)
  x[m-1].zero_()
  x[m-1,(seed*131+m)%k]=16.0
  x=x.to(torch.bfloat16)
  ref=(x.double()@w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
  out=torch.empty((m,n),dtype=torch.float32 if is_router else torch.bfloat16,device=w_rows.device)
  if launch_raw(ext,inst_id,sp,x,out,n,cfg)!=0:
   return False
  diff=out.double()-ref
  rows=diff.norm(dim=1)/torch.maximum(ref.norm(dim=1),0.1*ref.norm(dim=1).mean())
  if not bool(torch.isfinite(out).all())or float(diff.norm()/ref.norm())>tol/4 or float(rows.max())>tol or(float(rows[m-1])>0.00025):
   return False
 return True
def _gemv_exact(w_rows,fmt):
 if fmt in(2,3):
  hi=w_rows.to(torch.bfloat16)
  return hi.float()+(w_rows-hi.float()).to(torch.bfloat16).float()
 return w_rows
def tt_v10_sm2_smallm2_plan(ext,inst_id,packs,streams,w,layer,key,inst,cfg):
 m_hi=key[2]if key[1]=='m'else 8*inst[1]
 rows=_gemv_rows(layer,m_hi,w.shape[0])
 fmt=inst[0]
 pkey=(layer,rows,fmt)
 if pkey not in packs:
  packs[pkey]=tt_v10_sm2_smallm2_pack_format(w[:rows].contiguous(),fmt)
 if packs[pkey]is None:
  return None
 skey=pkey+(inst[2],)+tuple(cfg)
 if skey not in streams:
  streams[skey]=tt_v10_sm2_smallm2_stream(packs[pkey],inst[2],*cfg)
 sp=streams[skey]
 if sp is None:
  return None
 vkey=('verified',inst)+skey
 if vkey not in streams:
  w_rows=w[:rows].contiguous()
  lo=1 if inst[1]==1 else 4*inst[1]+1
  fixed_m=inst[7]if len(inst)>7 else 0
  ms=[fixed_m]if fixed_m else sorted({lo,(lo+8*inst[1])//2,8*inst[1]})
  streams[vkey]=_gemv_verify_onehot(tt_v10_sm2_smallm2_launch_raw,ext,inst_id[inst],sp,_gemv_exact(w_rows,fmt),cfg,fixed_m or 8*inst[1])and _gemv_verify_random(tt_v10_sm2_smallm2_launch_raw,ext,inst_id[inst],sp,w_rows,cfg,ms)
 if not streams[vkey]:
  return None
 return dict(sp,inst_id=inst_id[inst],cfg=cfg,rows=rows)
tt_v10_sm2_SMALLM2_ROUTES={('pooler',8):((1,1,1,1,0,0,1024,0,4096,8192,2,16,8,1,6),(2,16,8,1))}
tt_v10_sm2_SMALLM2_B5P={('pooler',8):(1,1,1,1,0,0,1024,0,4096,8192,2,16,8,1,38)}
tt_v10_tune_RL_CUDA = OLAYER_FAMILY_CUDA.source({'ol*': 'rd24v32', 'ol_projection': 'rd24v32_early_projection'},
 r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t rd24v32_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
''',
 'wait',
 r'''OD void rd24v32_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t rd24v32_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
''',
 'tma',
 r'''template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rd24v32_early_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=rd24v32_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    rd24v32_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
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
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {rd24v32_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      rd24v32_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=rd24v32_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=rd24v32_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        rd24v32_arrive(empty+(done%ST)*8);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    if constexpr (BN == 256 && BK == 64 && ST == 5 && PIPE == 7 && PACK == 1 && HINT == 1 && TW == 1) {
      const int lane = tid & 31;
      const int channel = nt * R + (tid >> 5) * 16
                        + (lane & 4) * 2 + (lane & 3) * 2;
      const int token_pair = mt * T + (lane >> 3) * 2;
      #pragma unroll
      for (int g = 0; g < BN / 8; ++g) {
        const __nv_bfloat162 even = __floats2bfloat162_rn(a[4*g], a[4*g+2]);
        const __nv_bfloat162 odd = __floats2bfloat162_rn(a[4*g+1], a[4*g+3]);
        unsigned value_even, value_odd;
        asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
                     : "=r"(value_even) : "r"(reinterpret_cast<const unsigned&>(even)));
        asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
                     : "=r"(value_odd) : "r"(reinterpret_cast<const unsigned&>(odd)));
        const int token = token_pair + 8 * g;
        __nv_bfloat16* dst = out + (long)token * 8192 + channel;
        if (token < m)
          asm volatile("st.global.u32 [%0], %1;" :: "l"(dst), "r"(value_even) : "memory");
        if (token + 1 < m)
          asm volatile("st.global.u32 [%0], %1;" :: "l"(dst+8192), "r"(value_odd) : "memory");
      }
    } else {
      asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
      #pragma unroll
      for(int j=0;j<BN/8;j++) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
        __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
        uint32_t d=base+2*(cb*72+rb);
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
      }
    }
  }
  if constexpr (!(BN == 256 && BK == 64 && ST == 5 && PIPE == 7 && PACK == 1 && HINT == 1 && TW == 1)) {
    __syncthreads();
    for(int q=tid;q<T*(R/8);q+=TH) {
      int token=q/(R/8),row=(q%(R/8))*8;
      if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
    }
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
''',
 'map',
 'launch_t',
 'launch')
tt_v10_tune_RL_CPP='#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rd24v32_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
def tt_v10_tune_rl_source(configs)->str:
 ns=sorted({c[0]for c in configs})
 functions=[]
 for n in ns:
  regs=','.join((f'%{i}'for i in range(n//2)))
  outs=','.join((f'"+f"(a[{i}])'for i in range(n//2)))
  functions.append(f'OD void rd24v32_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
 cases='\n'.join((f"case {i}: return rd24v32_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);"for i,c in enumerate(configs)))
 calls='\n'.join((f'if constexpr(BN=={n}) rd24v32_mma{n}(a,aw,ax);'for n in ns))
 return tt_v10_tune_RL_CUDA.replace('@@MMA@@','\n'.join(functions)).replace('@@CASES@@',cases).replace('@@CALL@@',calls)
def tt_v10_tune_build_rl(configs):
 for cfg in configs:
  bn,bk,st,pipe,pack,hint,*groups=cfg
  tw=groups[0]if groups else 1
  if bn<16 or bn>256 or bn%8 or(bk not in(64,128,256))or(st<1)or(st*((64+bn*tw)*bk*2+16)>227000)or(pipe not in(2,3,6,7,14,15))or(pipe&1 and st<2)or(pack not in(0,1,2))or(hint not in(0,1))or(tw not in(1,2))or(bn*tw>256)or(tw>1 and(not pipe&2)):
   raise ValueError(f'unsupported rl configuration: {cfg}')
 tt_v10_tune_source=tt_v10_tune_rl_source(configs)
 name='rd24v32_'+hashlib.sha256(tt_v10_tune_source.encode()).hexdigest()[:12]
 return load_inline(name,tt_v10_tune_RL_CPP,cuda_sources=tt_v10_tune_source,functions=['rd24v32_launch'],extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],no_implicit_headers=True,with_pytorch_error_handling=False)
tt_v10_m32x_M32X_SIGN_POS=(3,19,7,23,11,27,15,31)
tt_v10_m32x_M32X_ESC_CAP=32
def tt_v10_m32x_m32x_units(w,layout=0):
 n,k=w.shape
 bits=w.contiguous().view(torch.int16).to(torch.int32)&65535
 if layout==13:
  v=bits.view(n//32,2,2,8,k//32,4,2,2,2).permute(0,4,3,5,1,6,7,2,8)
  return v.reshape(n//32,k//32,32,32)
 if layout==9:
  v=bits.view(n//16,2,8,k//64,2,4,2,2,2).permute(0,3,2,5,4,6,7,1,8)
 elif layout==5:
  v=bits.view(n//16,2,8,k//64,4,2,4,2).permute(0,3,2,6,4,5,1,7)
 else:
  v=bits.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7)
 return v.reshape(n//16,k//64,32,32)
def tt_v10_m32x_m32x_bf16_bytes(v):
 r,c=v.shape[:2]
 words=_to_i16(v.view(r,c,32,4,8).permute(0,1,3,2,4)).contiguous()
 return words.view(torch.uint8).view(r,c,2048)
def tt_v10_m32x_m32x_c12_bytes(v,decode=0):
 r,c=v.shape[:2]
 dev=v.device
 lo=v&255
 sign=v>>15
 eh=v>>8&127
 hist=torch.bincount(eh.flatten(),minlength=128).cpu()
 window=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(window.argmax())
 d=eh-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 nib=torch.tensor((0,8,16,24,4,12,20,28),device=dev).long()if decode>=2 else(torch.arange(8,device=dev)*4).long()
 pos=torch.tensor((7,15,23,31,11,19,27,3)if decode>=4 else(7,15,23,31,3,11,19,27)if decode>=2 else tt_v10_m32x_M32X_SIGN_POS,device=dev).long()
 code=((d.view(r,c,32,4,8).long()<<nib)+(sign.view(r,c,32,4,8).long()<<pos)).sum(-1)
 code=_to_i32(code).contiguous().view(torch.uint8).view(r,c,32,16)
 lo8=lo.to(torch.uint8)
 data=torch.stack([lo8[...,:16],lo8[...,16:],code],dim=2).reshape(r,c,1536).contiguous()
 er,ec,el,ev=(~inwin).nonzero().unbind(1)
 xor7=eh[er,ec,el,ev]^base
 return(data,base,(er,ec,el,ev,xor7))
def tt_v10_m32x_m32x_c12_unpack(data,base,esc,decode=0):
 r,c=data.shape[:2]
 dev=data.device
 p=data.view(r,c,3,32,16)
 lo=torch.cat([p[:,:,0],p[:,:,1]],dim=-1).to(torch.int32)
 code=p[:,:,2].contiguous().view(torch.int32).view(r,c,32,4).long()&4294967295
 nib=torch.tensor((0,8,16,24,4,12,20,28),device=dev).long()if decode>=2 else(torch.arange(8,device=dev)*4).long()
 pos=torch.tensor((7,15,23,31,11,19,27,3)if decode>=4 else(7,15,23,31,3,11,19,27)if decode>=2 else tt_v10_m32x_M32X_SIGN_POS,device=dev).long()
 d=(code[...,None]>>nib&7).reshape(r,c,32,32)
 sg=(code[...,None]>>pos&1).reshape(r,c,32,32)
 val=(sg<<15|base+d<<8).to(torch.int32)|lo
 er,ec,el,ev,xor7=esc
 val[er,ec,el,ev]^=(xor7<<8).to(torch.int32)
 return val
def tt_v10_m32x_m32x_pack_format(w,fmt,layout=0,decode=2):
 if fmt in(2,3):
  hi=w.to(torch.bfloat16)
  lo=(w-hi.float()).to(torch.bfloat16)
  mats=[tt_v10_m32x_m32x_units(hi),tt_v10_m32x_m32x_units(lo)]
 else:
  mats=[tt_v10_m32x_m32x_units(w,layout)]
 if fmt in(0,2):
  data=torch.cat([tt_v10_m32x_m32x_bf16_bytes(v)for v in mats],dim=-1).contiguous()
  return{'data':data,'t01':0,'u01':0,'esc':None,'fmt':fmt}
 parts,tabs,escs=([],[],[])
 for h,v in enumerate(mats):
  data,base,esc=tt_v10_m32x_m32x_c12_bytes(v,decode)
  if not torch.equal(tt_v10_m32x_m32x_c12_unpack(data,base,esc,decode),v):
   return None
  if decode in(1,2,4)and(not 1<=base<=119):
   return None
  parts.append(data)
  if decode in(1,2,4):
   scale=127+2*(base-64)<<7
   tabs.append(scale|scale<<16)
  elif decode in(3,5):
   tabs.append(base<<8|base<<24)
  else:
   tabs.append(_gemv_table(base))
  escs.append(esc+(torch.full_like(esc[0],h),))
 esc=tuple((torch.cat([e[i]for e in escs])for i in range(6)))
 return{'data':torch.cat(parts,dim=-1).contiguous(),'t01':tabs[0],'u01':tabs[-1]if fmt==3 else 0,'esc':esc,'fmt':fmt,'n_esc':int(esc[0].numel())}
def tt_v10_m32x_m32x_stream(pk,rt,wr,wk,ku,s):
 data=pk['data']
 R,C,B=data.shape
 geo=sm_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None:
  return None
 gx,nw,G=geo
 dev=data.device
 si=torch.arange(ku,device=dev).view(ku,1,1)
 gw=torch.arange(G,device=dev).view(1,G,1)
 j=torch.arange(rt,device=dev).view(1,1,rt)
 cta,warp=(gw//nw,gw%nw)
 by,bx=(cta//gx,cta%gx)
 wri,wki=(warp%wr,warp//wr)
 tile=(bx*wr+wri)*rt+j
 chunk=(by*wk+wki)*ku+si
 idx=(tile*C+chunk).reshape(-1)
 wp=data.view(R*C,B)[idx].contiguous().view(-1)
 esc=torch.full((G,tt_v10_m32x_M32X_ESC_CAP),-1,dtype=torch.int32,device=dev)
 if pk['esc']is not None and pk['esc'][0].numel():
  er,ec,el,ev,x7,half=pk['esc']
  bx_e,rem=(er//(wr*rt),er%(wr*rt))
  wr_e,j_e=(rem//rt,rem%rt)
  by_e,rem2=(ec//(wk*ku),ec%(wk*ku))
  wk_e,s_e=(rem2//ku,rem2%ku)
  g_e=(by_e*gx+bx_e)*nw+wk_e*wr+wr_e
  seq=s_e*rt+j_e
  if int(seq.max())>=(1<<14)-1:
   return None
  counts=torch.bincount(g_e,minlength=G)
  if int(counts.max())>tt_v10_m32x_M32X_ESC_CAP:
   return None
  order=torch.argsort(g_e*(1<<14)+seq)
  g_s,seq_s=(g_e[order],seq[order])
  rank=torch.arange(len(g_s),device=dev)-torch.searchsorted(g_s,g_s)
  reg=ev[order]//2+16*half[order]
  entry=seq_s.long()<<18|el[order].long()<<13|reg.long()<<8|(ev[order]%2).long()<<7|x7[order].long()
  esc[g_s,rank]=_to_i32(entry)
 return{'wp':wp,'esc':esc,'t01':pk['t01'],'u01':pk['u01'],'fmt':pk['fmt'],'max_esc':int((esc!=-1).sum(1).max())}
tt_v10_m32x__Q_CFG=(1,4,8,4)
tt_v10_m32x__Q_CUDA = SMALL_M_CUDA.source({'smtrace*': 'm32x_q', 'SMD': 'IFD', 'SmFmt': 'M32xQFmt', 'smtrace_dec': 'm32x_q_dec_old'},
 r'''#define DC2_DECODE 5

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define IFD __device__ __forceinline__

''',
 'ldw',
 'ldx',
 'lde',
 'prmt',
 'mma',
 'dec',
 r'''

IFD void m32x_q_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t h0 = (C & 0x87878787u) + T0;
  const uint32_t h1 = (rotated & 0x87878787u) + T0;
  a[0] = m32x_q_prmt(L0, h0, 0x5140u);
  a[1] = m32x_q_prmt(L0, h0, 0x7362u);
  a[2] = m32x_q_prmt(L1, h1, 0x5140u);
  a[3] = m32x_q_prmt(L1, h1, 0x7362u);
}

__device__ __noinline__ void m32x_q_never(void* p) { asm volatile("trap;"); }

''',
 'order_point',
 r'''IFD uint32_t m32x_q_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

IFD uint32_t m32x_q_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

''',
 'mapa',
 'mbar_init',
 'mbar_expect',
 r'''IFD void m32x_q_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
IFD void m32x_q_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
IFD void m32x_q_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

''',
 'st_async4',
 'mbar_try',
 r'''IFD uint64_t m32x_q_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

''',
 'wait_bar',
 r'''IFD void m32x_q_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

''',
 'shfl_xor4',
 r'''IFD void m32x_q_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
IFD void m32x_q_store(float* p, float v) { *p = v; }

''',
 'SmFmt',
 r'''template <int FMT>
IFD void m32x_q_decode(const int4 (&w)[M32xQFmt<FMT>::NL], uint32_t (&A)[M32xQFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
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
      m32x_q_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      m32x_q_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      m32x_q_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      m32x_q_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

''',
 'patch',
 'reduce',
 r'''// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
__global__ void __launch_bounds__(NTMAX,(NTMAX==128?5:3)) m32x_q_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = M32xQFmt<FMT>::NL, NA = M32xQFmt<FMT>::NA, MTT = MT * TG;
  constexpr bool NOW = DIAG & 256;
  constexpr bool C12 = (FMT == 1 || FMT == 3) && !NOW;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool PUSH = (RED >= 2 && RED <= 6) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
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
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MTT, (m + 1) >> 1);
    const uint32_t bar = m32x_q_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = m32x_q_rank();
      if constexpr(RED >= 5) {
        if(tid == 0) m32x_q_mbar_init(bar, 1);
        __syncthreads();
      }
      if ((RED >= 5 || rank == 0) && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        m32x_q_mbar_expect(bar, (S-1)*(RED==5?NW:WR)*RT*(MTT/S)*512u);
        m32x_q_fence_init();
      }
      m32x_q_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = m32x_q_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);

    int4* rawring = reinterpret_cast<int4*>(smem + xbytes);
    auto stage_weights = [&](int slot, int si) {
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0 && !NOW) if (XM != 4 || tg == 0) w[slot][j][l] = m32x_q_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    // R3: XM7 x rows ride one product half-phase ahead in bq (step 0 issues here, with the W loads).
    uint32_t bq[MT][8];
    if constexpr (XM == 7 && !NOX && !NOMMA && !RO) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K;
        const uint4 z0=m32x_q_ldx(xp), z1=m32x_q_ldx(xp+8);
        bq[n][0]=z0.x; bq[n][1]=z0.y; bq[n][2]=z0.z; bq[n][3]=z0.w;
        bq[n][4]=z1.x; bq[n][5]=z1.y; bq[n][6]=z1.z; bq[n][7]=z1.w;
      }
    }
    m32x_q_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        uint32_t b[MT][8];
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          if constexpr (NOW) {
#pragma unroll
            for (int a=0;a<NA*16;a++) A[j][a]=0x3f803f80u;
          } else if (XM != 4 || tg == 0) m32x_q_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
        }
#pragma unroll
        for (int n = 0; n < MT; ++n) {
        }
        if (si + ST < KU) load(s, si + ST);
        m32x_q_order_point(m, outp);
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) m32x_q_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        // R3: q-outer products (each accumulator still takes q = 0..3 in order: bitwise); step
        // si+1's low 16 B per row load once q = 0, 1 have read them, its high 16 B once q = 3 has.
        const bool x_next = si + 1 < KU;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              m32x_q_mma(acc[0][j][n], A[j] + 4 * q, bq[n][2 * q], bq[n][2 * q + 1]);
            }
          if (q == 1 || q == 3) {
            if (x_next) {
#pragma unroll
              for (int n = 0; n < MT; ++n) {
                const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + (si + 1) * 64
                                          + (q == 1 ? 0 : 8);
                const uint4 z = m32x_q_ldx(xp);
                bq[n][q == 1 ? 0 : 4] = z.x; bq[n][q == 1 ? 1 : 5] = z.y;
                bq[n][q == 1 ? 2 : 6] = z.z; bq[n][q == 1 ? 3 : 7] = z.w;
              }
            }
            if (q == 1) m32x_q_order_point(m, outp);
          }
        }
      }
    }

    float r[RT][MT][4];
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];

    const int RB = WR * RT * 16;
    const int row0 = blockIdx.x * RB;
    if constexpr (!NORED) {
      // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
      auto emit_full = [&](int idx, float4 v) {
        const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
          const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
          if (tok < m) m32x_q_store(out + (size_t)tok * N + row, vv[c]);
        }
      };
      auto emit_compact = [&](int idx, float4 v) {
        const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = 2 * t + (c & 1);
          const int row = row0 + tile * 16 + g + 8 * (c >> 1);
        }
      };
      const int NI = WR*RT*MTT*32;
      const int OWN = NI/S;
      float4* recv = reinterpret_cast<float4*>(smem+xbytes+wbytes);
      auto emit_owned = [&](int idx, float4 v) {
        const int ln=idx&31, rest=idx>>5;
        const int local_n=rest%(MTT/S), tile=rest/(MTT/S);
        emit_full((tile*MTT+local_n*S+rank)*32+ln,v);
      };
      m32x_q_cl_wait();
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
      __syncthreads();
      m32x_q_wait_bar(bar);
      m32x_q_reduce(recv,OWN,S*(RED==5?WK:1),OWN,tid,nt,emit_owned);
    }
  }
}

''',
 'smem_optin',
 r'''// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
static int m32x_q_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = m32x_q_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * TG * 8) return -5;
  if (RED>=5 && (MT*TG)%S) return -14;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT * TG, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;
    else if (RED == 5) sm = (size_t)NW*RT*MT*TG*512;
    else if (RED == 6) sm = (size_t)(1+WK)*WR*RT*MT*TG*512;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;
    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
  if (XM == 4) sm += (size_t)WR * WK * RT * M32xQFmt<FMT>::NA * 2048;
  sm += (size_t)CP * NW * RT * M32xQFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = m32x_q_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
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
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     ((uint32_t)t01 | ((uint32_t)t01 >> 8)), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int m32x_q_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0:return m32x_q_launch_t<1,4,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1:return m32x_q_launch_t<0,4,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}


// s10-only exact-M32 immediate-offset sibling from the pin Q source.
#define DC2_DECODE 5

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define IFD __device__ __forceinline__

IFD int4 m32x_qrg_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

IFD uint4 m32x_qrg_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

struct M32xQRGLdg4 { uint4 a, b, c, d; };

IFD M32xQRGLdg4 m32x_qrg_ldx4lo(const void* p) {
  M32xQRGLdg4 v;
  asm volatile(
  "ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%16 + 0x0];\n\t"
  "ld.global.nc.v4.u32 {%4,%5,%6,%7}, [%16 + 0x20000];\n\t"
  "ld.global.nc.v4.u32 {%8,%9,%10,%11}, [%16 + 0x40000];\n\t"
  "ld.global.nc.v4.u32 {%12,%13,%14,%15}, [%16 + 0x60000];\n\t"
      : "=r"(v.a.x), "=r"(v.a.y), "=r"(v.a.z), "=r"(v.a.w), "=r"(v.b.x), "=r"(v.b.y), "=r"(v.b.z), "=r"(v.b.w), "=r"(v.c.x), "=r"(v.c.y), "=r"(v.c.z), "=r"(v.c.w), "=r"(v.d.x), "=r"(v.d.y), "=r"(v.d.z), "=r"(v.d.w) : "l"(p));
  return v;
}

IFD M32xQRGLdg4 m32x_qrg_ldx4hi(const void* p) {
  M32xQRGLdg4 v;
  asm volatile(
  "ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%16 + 0x0];\n\t"
  "ld.global.nc.v4.u32 {%4,%5,%6,%7}, [%16 + 0x20000];\n\t"
  "ld.global.nc.v4.u32 {%8,%9,%10,%11}, [%16 + 0x40000];\n\t"
  "ld.global.nc.v4.u32 {%12,%13,%14,%15}, [%16 + 0x60000];\n\t"
      : "=r"(v.a.x), "=r"(v.a.y), "=r"(v.a.z), "=r"(v.a.w), "=r"(v.b.x), "=r"(v.b.y), "=r"(v.b.z), "=r"(v.b.w), "=r"(v.c.x), "=r"(v.c.y), "=r"(v.c.z), "=r"(v.c.w), "=r"(v.d.x), "=r"(v.d.y), "=r"(v.d.z), "=r"(v.d.w) : "l"(p));
  return v;
}


// I3: two token tiles of x per call (rows +0 and +8 of the lane's token row), and the SM id.
struct M32xQRGLdg2 { uint4 a, b; };
IFD M32xQRGLdg2 m32x_qrg_ldx2(const void* p) {
  M32xQRGLdg2 v;
  asm volatile(
  "ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%8 + 0x0];\n\t"
  "ld.global.nc.v4.u32 {%4,%5,%6,%7}, [%8 + 0x20000];\n\t"
      : "=r"(v.a.x), "=r"(v.a.y), "=r"(v.a.z), "=r"(v.a.w), "=r"(v.b.x), "=r"(v.b.y), "=r"(v.b.z), "=r"(v.b.w) : "l"(p));
  return v;
}


// I3 M16: one FP32 pair per lane to a cluster peer, completing on the peer's mbarrier.
IFD void m32x_qrg_st_async2f(uint32_t ra, float2 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "r"(rbar) : "memory");
}


IFD uint32_t m32x_qrg_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

IFD uint32_t m32x_qrg_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

IFD void m32x_qrg_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}




IFD void m32x_qrg_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t h0 = (C & 0x87878787u) + T0;
  const uint32_t h1 = (rotated & 0x87878787u) + T0;
  a[0] = m32x_qrg_prmt(L0, h0, 0x5140u);
  a[1] = m32x_qrg_prmt(L0, h0, 0x7362u);
  a[2] = m32x_qrg_prmt(L1, h1, 0x5140u);
  a[3] = m32x_qrg_prmt(L1, h1, 0x7362u);
}


// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
IFD void m32x_qrg_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
}

IFD uint32_t m32x_qrg_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

IFD uint32_t m32x_qrg_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

IFD uint32_t m32x_qrg_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

IFD void m32x_qrg_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

IFD void m32x_qrg_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

IFD void m32x_qrg_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
IFD void m32x_qrg_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
IFD void m32x_qrg_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

IFD void m32x_qrg_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

// FOLD16 packets (the s10 fallback form): two BF16x2 words per float4 partial (RN), low half = first value.
IFD void m32x_qrg_st_async2(uint32_t ra, uint32_t a, uint32_t b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
               ::"r"(ra), "r"(a), "r"(b), "r"(rbar) : "memory");
}

IFD uint32_t m32x_qrg_pack_bf16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

IFD float4 m32x_qrg_unpack4(uint2 u) {
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                     __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

IFD bool m32x_qrg_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

IFD uint64_t m32x_qrg_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
IFD void m32x_qrg_wait_bar(uint32_t bar) {
  if (m32x_qrg_mbar_try(bar)) return;
  const uint64_t t0 = m32x_qrg_gtime();
  while (!m32x_qrg_mbar_try(bar))
    if (m32x_qrg_gtime() - t0 > 20000000ull) __trap();
}

IFD void m32x_qrg_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }


IFD void m32x_qrg_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
IFD void m32x_qrg_store(float* p, float v) { *p = v; }

template <int FMT> struct M32xQRGFmt;
template <> struct M32xQRGFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32xQRGFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32xQRGFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32xQRGFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
IFD void m32x_qrg_decode(const int4 (&w)[M32xQRGFmt<FMT>::NL], uint32_t (&A)[M32xQRGFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
#pragma unroll
  for (int h = 0; h < M32xQRGFmt<FMT>::NA; ++h) {
    const int4* u = w + 3 * h;
    const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
    m32x_qrg_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
    m32x_qrg_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
    m32x_qrg_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
    m32x_qrg_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
IFD void m32x_qrg_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
IFD void m32x_qrg_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) m32x_qrg_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP, bool IX = false>
__global__ void __launch_bounds__(NTMAX,(NTMAX==128?5:3)) m32x_qrg_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = M32xQRGFmt<FMT>::NL, NA = M32xQRGFmt<FMT>::NA, MTT = MT * TG;
  static_assert(!IX || (((CM == 32 && MT == 4) || ((DIAG & 131072) && CM == 16 && MT == 2)) && FMT == 1 &&
                        TG == 1 && XM == 7 && CK == 8192 &&
                        CWR == 1 && CWK == 4 && CKU == 8 && CS == ((DIAG & 131072) ? 8 : 4)),
                "immediate x offsets are only valid for the exact s10 M32 sibling");
  constexpr bool NOW = DIAG & 256;
  constexpr bool C12 = (FMT == 1 || FMT == 3) && !NOW;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32;
  constexpr bool FOLD16 = DIAG & 4096;
  // I3: 32-row warp tiles at K-step 32, S = 8 ranks in (1,8) clusters. The decode's 16 A
  // registers hold [tile][kstep][4] (units layout 13); x is one LDG.128 per token tile and round.
  constexpr bool I3 = DIAG & 131072,
                 I3OP = DIAG & 2097152;
  constexpr int TR = I3 ? 2 : RT;
  static_assert(!I3 || (IX && RT == 1 && (MT == 4 || MT == 2) && TG == 1 && CWR == 1 && CWK == 4 && CKU == 8 && CS == 8 &&
                        RED == 5 && NTMAX == 128 && !FOLD16), "I3 is the exact-s10 RT2/K32/S8 form");
  constexpr bool PUSH = (RED >= 2 && RED <= 6) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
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
    uint32_t i3_t0 = 0;
    const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * TR * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MTT, (m + 1) >> 1);
    const uint32_t bar = m32x_qrg_smem_u32(&s_bar);
    uint32_t rank = 0;

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = m32x_qrg_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const int4* wq_run = wq; (void)wq_run;
    const __nv_bfloat16* x0 = x + (size_t)c0 * (I3 ? 32 : 64) + (lane & 3) * ((XM >= 9 || I3) ? 8 : 16);
    // IX is compiled only for CM=32: one lane-row base, then n-group immediates.
    const __nv_bfloat16* xlane_row = IX ? x0 + (size_t)(lane >> 2) * K : x0;

    int4* rawring = reinterpret_cast<int4*>(smem + xbytes);
    auto stage_weights = [&](int slot, int si) {
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0 && !NOW) if (XM != 4 || tg == 0) {
          w[slot][j][l] = m32x_qrg_ldw(wq_run + (j * NL + l) * 32);
        }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    // R3: XM7 x rows ride one product half-phase ahead in bq (step 0 issues here, with the W loads).
    uint32_t bq[MT][8];
    if constexpr (XM == 7 && !NOX && !NOMMA && !RO) {
      if constexpr (IX && I3 && MT == 2) {
        // I3 M16: token tiles 0-1 only, one LDG.128 each (rows +0 and +8 of the lane's token row).
        const M32xQRGLdg2 z = m32x_qrg_ldx2(xlane_row);
        bq[0][0] = z.a.x; bq[0][1] = z.a.y; bq[0][2] = z.a.z; bq[0][3] = z.a.w;
        bq[1][0] = z.b.x; bq[1][1] = z.b.y; bq[1][2] = z.b.z; bq[1][3] = z.b.w;
      } else if constexpr (IX) {
        const M32xQRGLdg4 lo = m32x_qrg_ldx4lo(xlane_row);
        const M32xQRGLdg4 hi = I3 ? lo : m32x_qrg_ldx4hi(xlane_row + 8);
      bq[0][0] = lo.a.x;
      bq[0][1] = lo.a.y;
      bq[0][2] = lo.a.z;
      bq[0][3] = lo.a.w;
      bq[0][4] = hi.a.x;
      bq[0][5] = hi.a.y;
      bq[0][6] = hi.a.z;
      bq[0][7] = hi.a.w;
      bq[1][0] = lo.b.x;
      bq[1][1] = lo.b.y;
      bq[1][2] = lo.b.z;
      bq[1][3] = lo.b.w;
      bq[1][4] = hi.b.x;
      bq[1][5] = hi.b.y;
      bq[1][6] = hi.b.z;
      bq[1][7] = hi.b.w;
      bq[2][0] = lo.c.x;
      bq[2][1] = lo.c.y;
      bq[2][2] = lo.c.z;
      bq[2][3] = lo.c.w;
      bq[2][4] = hi.c.x;
      bq[2][5] = hi.c.y;
      bq[2][6] = hi.c.z;
      bq[2][7] = hi.c.w;
      bq[3][0] = lo.d.x;
      bq[3][1] = lo.d.y;
      bq[3][2] = lo.d.z;
      bq[3][3] = lo.d.w;
      bq[3][4] = hi.d.x;
      bq[3][5] = hi.d.y;
      bq[3][6] = hi.d.z;
      bq[3][7] = hi.d.w;
      } else {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K;
          const uint4 z0=m32x_qrg_ldx(xp), z1=m32x_qrg_ldx(xp+8);
          bq[n][0]=z0.x; bq[n][1]=z0.y; bq[n][2]=z0.z; bq[n][3]=z0.w;
          bq[n][4]=z1.x; bq[n][5]=z1.y; bq[n][6]=z1.z; bq[n][7]=z1.w;
        }
      }
    }
    if constexpr (PUSH && IX) {
      rank = m32x_qrg_rank();
      if constexpr(RED >= 5) {
        if(tid == 0) m32x_qrg_mbar_init(bar, 1);
        __syncthreads();
      }
      if ((RED >= 5 || rank == 0) && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        m32x_qrg_mbar_expect(bar, I3 ? (uint32_t)(S-1)*(MT == 4 ? 512u : 256u) : FOLD16 ? (uint32_t)(S-1)*RT*(MTT/S)*256u : (S-1)*(RED==5?NW:WR)*RT*(MTT/S)*512u);
        m32x_qrg_fence_init();
      }
      m32x_qrg_cl_arrive();
    }
    m32x_qrg_order_point(m, outp);

    float acc[NA][TR][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < TR; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        uint32_t b[MT][8];
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          if constexpr (NOW) {
#pragma unroll
            for (int a=0;a<NA*16;a++) A[j][a]=0x3f803f80u;
          } else if (XM != 4 || tg == 0) m32x_qrg_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
        }
#pragma unroll
        for (int n = 0; n < MT; ++n) {
        }
        if (si + ST < KU) {
          if constexpr (IX && ST == 1) wq_run += sstride;
          load(s, si + ST);
        }
        m32x_qrg_order_point(m, outp);
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) m32x_qrg_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        // Preserve the pin's q=0..3 MMA accumulation order. IX changes only x-load addressing.
        const bool x_next = si + 1 < KU;
        if constexpr (I3) {
          if constexpr (MT == 4) {
            // grouped (MT4 only): same 16 MMAs in the same per-accumulator q=0,1 order, then both x pairs
            // for round si+1 grouped after. Same 2 ldx2 loads, same MMA operands, no new traffic or sync.
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
              for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int n = 2 * nh; n < 2 * nh + 2; ++n)
#pragma unroll
                  for (int t = 0; t < 2; ++t)
                    m32x_qrg_mma(acc[0][t][n], A[0] + 8 * t + 4 * q, bq[n][2 * q], bq[n][2 * q + 1]);
              if (nh == 0) {
                m32x_qrg_order_point(I3OP ? m_arg : m, outp);
              }
            }
            if (x_next) {
              {
                const char* xp0 = reinterpret_cast<const char*>(xlane_row) + (size_t)(si + 1) * 64 + 0 * 0x40000;
                const M32xQRGLdg2 z0 = m32x_qrg_ldx2(xp0);
                bq[0][0] = z0.a.x;
                bq[0][1] = z0.a.y;
                bq[0][2] = z0.a.z;
                bq[0][3] = z0.a.w;
                bq[1][0] = z0.b.x;
                bq[1][1] = z0.b.y;
                bq[1][2] = z0.b.z;
                bq[1][3] = z0.b.w;
              }
              {
                const char* xp1 = reinterpret_cast<const char*>(xlane_row) + (size_t)(si + 1) * 64 + 1 * 0x40000;
                const M32xQRGLdg2 z1 = m32x_qrg_ldx2(xp1);
                bq[2][0] = z1.a.x;
                bq[2][1] = z1.a.y;
                bq[2][2] = z1.a.z;
                bq[2][3] = z1.a.w;
                bq[3][0] = z1.b.x;
                bq[3][1] = z1.b.y;
                bq[3][2] = z1.b.z;
                bq[3][3] = z1.b.w;
              }
            }
          } else {
            // Token tiles {0,1} then {2,3}; per accumulator the kstep order q = 0, 1 is kept. Each pair's x for
            // round si + 1 is issued as soon as its eight MMAs have read it.
#pragma unroll
            for (int nh = 0; nh < MT / 2; ++nh) {
#pragma unroll
              for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int n = 2 * nh; n < 2 * nh + 2; ++n)
#pragma unroll
                  for (int t = 0; t < 2; ++t)
                    m32x_qrg_mma(acc[0][t][n], A[0] + 8 * t + 4 * q, bq[n][2 * q], bq[n][2 * q + 1]);
              if (x_next) {
                const char* xp = reinterpret_cast<const char*>(xlane_row) + (size_t)(si + 1) * 64 + nh * 0x40000;
                const M32xQRGLdg2 z = m32x_qrg_ldx2(xp);
                bq[2 * nh][0] = z.a.x;
                bq[2 * nh][1] = z.a.y;
                bq[2 * nh][2] = z.a.z;
                bq[2 * nh][3] = z.a.w;
                bq[2 * nh + 1][0] = z.b.x;
                bq[2 * nh + 1][1] = z.b.y;
                bq[2 * nh + 1][2] = z.b.z;
                bq[2 * nh + 1][3] = z.b.w;
              }
            }
          }
        } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              m32x_qrg_mma(acc[0][j][n], A[j] + 4 * q, bq[n][2 * q], bq[n][2 * q + 1]);
            }
          if constexpr (IX) {
            if (x_next && q == 1) {
              const char* xp = reinterpret_cast<const char*>(xlane_row) + (size_t)(si + 1) * 128;
              const M32xQRGLdg4 z = m32x_qrg_ldx4lo(xp);
              bq[0][0] = z.a.x;
              bq[0][1] = z.a.y;
              bq[0][2] = z.a.z;
              bq[0][3] = z.a.w;
              bq[1][0] = z.b.x;
              bq[1][1] = z.b.y;
              bq[1][2] = z.b.z;
              bq[1][3] = z.b.w;
              bq[2][0] = z.c.x;
              bq[2][1] = z.c.y;
              bq[2][2] = z.c.z;
              bq[2][3] = z.c.w;
              bq[3][0] = z.d.x;
              bq[3][1] = z.d.y;
              bq[3][2] = z.d.z;
              bq[3][3] = z.d.w;
            }
            if (x_next && q == 3) {
              const char* xp = reinterpret_cast<const char*>(xlane_row) + (size_t)(si + 1) * 128 + 16;
              const M32xQRGLdg4 z = m32x_qrg_ldx4hi(xp);
              bq[0][4] = z.a.x;
              bq[0][5] = z.a.y;
              bq[0][6] = z.a.z;
              bq[0][7] = z.a.w;
              bq[1][4] = z.b.x;
              bq[1][5] = z.b.y;
              bq[1][6] = z.b.z;
              bq[1][7] = z.b.w;
              bq[2][4] = z.c.x;
              bq[2][5] = z.c.y;
              bq[2][6] = z.c.z;
              bq[2][7] = z.c.w;
              bq[3][4] = z.d.x;
              bq[3][5] = z.d.y;
              bq[3][6] = z.d.z;
              bq[3][7] = z.d.w;
            }
          } else if (q == 1 || q == 3) {
            if (x_next) {
#pragma unroll
              for (int n = 0; n < MT; ++n) {
                const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + (si + 1) * 64
                                          + (q == 1 ? 0 : 8);
                const uint4 z = m32x_qrg_ldx(xp);
                bq[n][q == 1 ? 0 : 4] = z.x; bq[n][q == 1 ? 1 : 5] = z.y;
                bq[n][q == 1 ? 2 : 6] = z.z; bq[n][q == 1 ? 3 : 7] = z.w;
              }
            }
          }
          if (q == 1) m32x_qrg_order_point(m, outp);
        }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_STORE) {
      } else {
      }
      return;
    } else {
      float r[TR][MT][4];
#pragma unroll
      for (int j = 0; j < TR; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];

      const int RB = WR * TR * 16;
      const int row0 = blockIdx.x * RB;
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) m32x_qrg_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
          }
        };
        if constexpr (I3 && MT == 2) {
          // I3 M16: 4 float4 slots per lane (slot = tile * 2 + token tile); owner o of the S = 8 ranks takes half
          // o & 1 (c0,c1 = row g; c2,c3 = row g + 8) of slot o >> 1. Warp w folds slot w over the WK warps in smem
          // (FP32, warp order) and sends each half as one FP32 pair per lane; the owner warp (warp == rank >> 1) sums
          // the S rank folds in rank order.
          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          float2* in2 = reinterpret_cast<float2*>(part + WK * 4 * 32);
          m32x_qrg_cl_wait();
#pragma unroll
          for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[(wk * 4 + t * MT + n) * 32 + lane] = make_float4(r[t][n][0], r[t][n][1], r[t][n][2], r[t][n][3]);
          __syncthreads();
          float4 s = part[warp * 32 + lane];
#pragma unroll
          for (int w2 = 1; w2 < WK; ++w2) m32x_qrg_add4(s, part[(w2 * 4 + warp) * 32 + lane]);
          float2 own = make_float2(0.f, 0.f);
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const uint32_t o = (uint32_t)(warp * 2 + hh);
            const float2 v2 = hh ? make_float2(s.z, s.w) : make_float2(s.x, s.y);
            if (o != rank)
              m32x_qrg_st_async2f(m32x_qrg_mapa(m32x_qrg_smem_u32(in2 + rank * 32 + lane), o), v2,
                                  m32x_qrg_mapa(bar, o));
            else
              own = v2;
          }
          if ((uint32_t)warp != (rank >> 1)) return;
          m32x_qrg_wait_bar(bar);
          float2 v = make_float2(0.f, 0.f);
#pragma unroll
          for (int src = 0; src < S; ++src) {
            const float2 u = (uint32_t)src == rank ? own : in2[src * 32 + lane];
            v.x += u.x;
            v.y += u.y;
          }
          const int slot = (int)(rank >> 1), tile = slot >> 1, n = slot & 1, hh = (int)(rank & 1u);
          const int tok = n * 8 + 2 * (lane & 3), row = row0 + tile * 16 + (lane >> 2) + 8 * hh;
          if (tok < m) m32x_qrg_store(out + (size_t)tok * N + row, v.x);
          if (tok + 1 < m) m32x_qrg_store(out + (size_t)(tok + 1) * N + row, v.y);
          return;
        } else if constexpr (I3) {
          // I3: slot = tile * MT + token tile is owned by cluster rank slot (8 slots, S = 8). Fold the WK warp
          // partials of each slot in local smem (FP32, warp order), then one FP32 packet per lane to the slot's
          // owner; the owner warp (warp == rank % 4) sums the S rank folds in rank order.
          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          float4* in32 = part + WK * 8 * 32;
          uint32_t i3_tl = 0;
          m32x_qrg_cl_wait();
#pragma unroll
          for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[(wk * 8 + t * MT + n) * 32 + lane] = make_float4(r[t][n][0], r[t][n][1], r[t][n][2], r[t][n][3]);
          __syncthreads();
          float4 own = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int slot = warp + 4 * h;
            float4 s = part[slot * 32 + lane];
#pragma unroll
            for (int w2 = 1; w2 < WK; ++w2) m32x_qrg_add4(s, part[(w2 * 8 + slot) * 32 + lane]);
            if ((uint32_t)slot != rank) {
              // I3BK: the slot fold is staged in place (this warp alone reads the slot) and lane 0 moves its 512 B
              // to the owner in one bulk copy (one DSMEM transfer instead of 32 st.async packets).
              m32x_qrg_st_async4(m32x_qrg_mapa(m32x_qrg_smem_u32(in32 + rank * 32 + lane), (uint32_t)slot), s,
                                 m32x_qrg_mapa(bar, (uint32_t)slot));
            } else {
              own = s;
            }
          }
          if ((uint32_t)warp != (rank & 3u)) return;
          m32x_qrg_wait_bar(bar);
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
          for (int src = 0; src < S; ++src) m32x_qrg_add4(v, (uint32_t)src == rank ? own : in32[src * 32 + lane]);
          emit_full((int)rank * 32 + lane, v);
          return;
        } else if constexpr (RED >= 5) {
          const int NI = WR*RT*MTT*32;
          const int OWN = NI/S;
          float4* recv = reinterpret_cast<float4*>(smem+xbytes+wbytes);
          auto emit_owned = [&](int idx, float4 v) {
            const int ln=idx&31, rest=idx>>5;
            const int local_n=rest%(MTT/S), tile=rest/(MTT/S);
            emit_full((tile*MTT+local_n*S+rank)*32+ln,v);
          };
          m32x_qrg_cl_wait();
          if constexpr (FOLD16 && RED == 5) {
            static_assert(!FOLD16 || (RT == 1 && MT == 4 && TG == 1 && CWR == 1 && CWK == 4 && CS == 4 && NTMAX == 128),
                          "FOLD16 is the exact s10 form: 4 warps x 4 token tiles, thread = (tile, lane)");
            // Fold the WK warp partials of each token tile in local smem (FP32, warp order), then one BF16x2 packet
            // per lane to the tile's owner rank. The owner warp sums the S rank folds in rank order.
            float4* part = recv;
            uint2* in16 = reinterpret_cast<uint2*>(recv + WK*MTT*32);
#pragma unroll
            for(int n=0;n<MT;n++)
              part[(wk*MTT+n)*32+lane]=make_float4(r[0][n][0],r[0][n][1],r[0][n][2],r[0][n][3]);
            __syncthreads();
            const int tile=tid>>5;
            float4 s=part[tile*32+lane];
#pragma unroll
            for(int w2=1;w2<WK;w2++) m32x_qrg_add4(s,part[(w2*MTT+tile)*32+lane]);
            if((uint32_t)tile!=rank) {
              m32x_qrg_st_async2(m32x_qrg_mapa(m32x_qrg_smem_u32(in16+rank*32+lane),tile),m32x_qrg_pack_bf16x2(s.x,s.y),
                                 m32x_qrg_pack_bf16x2(s.z,s.w),m32x_qrg_mapa(bar,tile));
              return;
            }
            m32x_qrg_wait_bar(bar);
            float4 v=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
            for(int src=0;src<S;src++) {
              const float4 far=m32x_qrg_unpack4(in16[src*32+lane]);
              m32x_qrg_add4(v,(uint32_t)src==rank?s:far);
            }
            emit_owned(lane,v);
            return;
          }
#pragma unroll
          for(int j=0;j<RT;j++)
#pragma unroll
            for(int n=0;n<MT;n++) {
              const int token_tile=tg*MT+n, dst_rank=token_tile%S;
              const int idx=((wr*RT+j)*(MTT/S)+token_tile/S)*32+lane;
              const float4 v=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
              float4* dst=recv+(rank*WK+wk)*OWN+idx;
              if(rank==dst_rank) *dst=v;
              else m32x_qrg_st_async4(m32x_qrg_mapa(m32x_qrg_smem_u32(dst),dst_rank),v,m32x_qrg_mapa(bar,dst_rank));
            }
          __syncthreads();
          m32x_qrg_wait_bar(bar);
          m32x_qrg_reduce(recv,OWN,S*(RED==5?WK:1),OWN,tid,nt,emit_owned);
        }
      }
    }
  }
}

static int m32x_qrg_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP, bool IX = false>
static int m32x_qrg_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = m32x_qrg_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP, IX>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * ((DIAG & 131072) ? 2 : RT) * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * ((DIAG & 131072) ? 32 : 64) != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * TG * 8) return -5;
  if (RED>=5 && !(DIAG & 131072) && (MT*TG)%S) return -14;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT * TG, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;
    else if (RED == 5) sm = (DIAG & 131072) ? (size_t)(NW * 2 * MT * TG + S) * 512
                                            : (size_t)NW*RT*MT*TG*512 + ((DIAG & 4096) ? 1024 : 0);
    else if (RED == 6) sm = (size_t)(1+WK)*WR*RT*MT*TG*512;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;
    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
  if (XM == 4) sm += (size_t)WR * WK * RT * M32xQRGFmt<FMT>::NA * 2048;
  sm += (size_t)CP * NW * RT * M32xQRGFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = m32x_qrg_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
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
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     ((uint32_t)t01 | ((uint32_t)t01 >> 8)), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int m32x_qrg_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 5:
      if (m == 32) return m32x_qrg_launch_t<1,4,1,1,5,4096,128,32,2304,8192,1,4,8,4,7,1,0,true>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
      return -98;
case 6:
      if (m == 32) return m32x_qrg_launch_t<1,4,1,1,5,131072,128,32,2304,8192,1,4,8,8,7,1,0,true>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
      return -98;
case 8:
      if (m == 16) return m32x_qrg_launch_t<1,2,1,1,5,131072,128,16,2304,8192,1,4,8,8,7,1,0,true>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
      return -98;
    default: return -99;
  }
}
''')
tt_v10_m32x__Q_CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int m32x_q_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);

int m32x_qrg_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU, int S, int64_t t01, int64_t u01, int64_t stream, int query);
'''
def tt_v10_m32x__q_launch_raw(ext,inst_id,sp,x,out,n,cfg,query=0):
 wr,wk,ku,s=cfg
 m,k=x.shape
 if inst_id==8:
  if m>16 or(query and m!=16):
   return-5
  native16=_L3QB_NATIVE16[0]and query==0
  xp,op=x,out
  if m!=16:
   xp=torch.zeros((16,k),dtype=x.dtype,device=x.device)
   xp[:m]=x
   op=torch.empty((16,n),dtype=out.dtype,device=out.device)
  if native16:
   rc=ext.s5_i3_launch(sp['wp'].data_ptr(),xp.data_ptr(),op.data_ptr(),sp['esc'].data_ptr(),16,n,k,wr,wk,ku,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream)
  else:
   rc=ext.m32x_qrg_launch(8,sp['wp'].data_ptr(),xp.data_ptr(),op.data_ptr(),sp['esc'].data_ptr(),16,n,k,wr,wk,ku,s,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream,query)
  if rc==0 and m!=16:
   out.copy_(op[:m])
  return rc
 if inst_id==6 and m!=32:
  if query or m>32:
   return-5
  xp=torch.zeros((32,k),dtype=x.dtype,device=x.device)
  xp[:m]=x
  op=torch.empty((32,n),dtype=out.dtype,device=out.device)
  if inst_id==6 and _L3QB_NATIVE[0]:
   rc=ext.s10_i3_launch(sp['wp'].data_ptr(),xp.data_ptr(),op.data_ptr(),sp['esc'].data_ptr(),32,n,k,wr,wk,ku,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream)
  else:
   rc=ext.m32x_qrg_launch(inst_id,sp['wp'].data_ptr(),xp.data_ptr(),op.data_ptr(),sp['esc'].data_ptr(),32,n,k,wr,wk,ku,s,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream,0)
  if rc==0:
   out.copy_(op[:m])
  return rc
 if inst_id==6 and query==0 and _L3QB_NATIVE[0]:
  return ext.s10_i3_launch(sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),m,n,k,wr,wk,ku,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream)
 if inst_id>=2:
  if m==32:
   if query==0 and(m,n,k,wr,wk,ku,s)==(32,2304,8192,1,4,8,4):
    return ext.s10_sb4_launch(sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),m,n,k,wr,wk,ku,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream)
   return ext.m32x_qrg_launch(inst_id,sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),m,n,k,wr,wk,ku,s,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream,query)
  inst_id=0
 if inst_id==0 and query==0 and(m,n,k,wr,wk,ku,s)==(32,2304,8192,1,4,8,4):
  return ext.s10_sb4_launch(sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),m,n,k,wr,wk,ku,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream)
 launch=ext.m32x_qrg_launch if inst_id==0 and m==32 else ext.m32x_q_launch
 return launch(inst_id,sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),m,n,k,wr,wk,ku,s,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream,query)
def tt_v10_m32x__q_verify_random(ext,inst_id,sp,w_rows,cfg,ms,seed=11):
 n,k=w_rows.shape
 is_router=w_rows.dtype==torch.float32
 tol=0.0001 if is_router else 0.01
 gen=torch.Generator(device=w_rows.device).manual_seed(seed)
 for m in ms:
  x=torch.randn((m,k),generator=gen,device=w_rows.device)
  x[m-1].zero_()
  x[m-1,(seed*131+m)%k]=16.0
  x=x.to(torch.bfloat16)
  ref=(x.double()@w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
  out=torch.empty((m,n),dtype=torch.float32 if is_router else torch.bfloat16,device=w_rows.device)
  if tt_v10_m32x__q_launch_raw(ext,inst_id,sp,x,out,n,cfg)!=0:
   return False
  diff=out.double()-ref
  rows=diff.norm(dim=1)/torch.maximum(ref.norm(dim=1),0.1*ref.norm(dim=1).mean())
  if not bool(torch.isfinite(out).all())or float(diff.norm()/ref.norm())>(tol if inst_id in(3,5)else tol/4)or float(rows.max())>tol or(float(rows[m-1])>0.00025):
   return False
 return True
tt_v10_m32x__Q_CUDA += r'''

// Native launches of three fixed instances of m32x_qrg_gemv with LOAD_BALANCING cluster scheduling. An init loads its
// kernel and returns 0 or the negated cudaError_t; a launch returns 0, or -8 when the launch fails.
template <class Kernel>
static int m32x_qrg_native_init(Kernel kern) {
  cudaFuncAttributes fa;
  const cudaError_t e = cudaFuncGetAttributes(&fa, kern);
  if (e != cudaSuccess) cudaGetLastError();
  return e == cudaSuccess ? 0 : -(int)e;
}

template <class Kernel>
static int m32x_qrg_native_launch(Kernel kern, int grid_x, int grid_y, int cluster_y, size_t smem, int64_t wp,
                                  int64_t x, int64_t out, int64_t esc, int m, int n, int k, int wr, int wk, int ku,
                                  int64_t t01, int64_t u01, int64_t stream) {
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = cluster_y;
  at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(grid_x, grid_y, 1);
  lc.blockDim = dim3(128, 1, 1);
  lc.dynamicSmemBytes = smem;
  lc.stream = (cudaStream_t)stream;
  lc.attrs = at;
  lc.numAttrs = 2;
  const cudaError_t e = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp),
                                           reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<void*>(out),
                                           reinterpret_cast<const uint32_t*>(esc), m, n, k, wr, wk, ku,
                                           (uint32_t)t01 | ((uint32_t)t01 >> 8), (uint32_t)((uint64_t)t01 >> 32),
                                           (uint32_t)u01, (uint32_t)((uint64_t)u01 >> 32));
  if (e != cudaSuccess) cudaGetLastError();
  return e == cudaSuccess ? 0 : -8;
}

// Exact-M32 FMT1 kernel of the (1,4,8,4) plan: grid (144, 4), (1,4) clusters, 128 threads, 9,216 B dynamic smem.
static constexpr auto s10_sb4_kernel = m32x_qrg_gemv<1,4,1,1,5,4096,128,32,2304,8192,1,4,8,4,7,1,0,true>;

int s10_sb4_init() { return m32x_qrg_native_init(s10_sb4_kernel); }

int s10_sb4_launch(int64_t wp, int64_t x, int64_t out, int64_t esc,
                   int m, int n, int k, int wr, int wk, int ku, int64_t t01,
                   int64_t u01, int64_t stream) {
  return m32x_qrg_native_launch(s10_sb4_kernel, 144, 4, 4, 9216, wp, x, out, esc, m, n, k, wr, wk, ku, t01, u01,
                                stream);
}
'''
tt_v10_m32x__Q_CPP+='\n\n#include <stdint.h>\nint s10_sb4_init();\nint s10_sb4_launch(int64_t, int64_t, int64_t, int64_t,\n                   int, int, int, int, int, int, int64_t, int64_t, int64_t);\n'
_L3QB_NATIVE=[False]
_L3QB_NATIVE16=[False]
tt_v10_m32x__Q_CUDA += r'''

// The I3 kernels of the fmt 7 plan: grid (72, 8), (1,8) clusters, 128 threads; s10 at M32 with 20,480 B dynamic
// smem, s5 at M16 with 12,288 B.
static constexpr auto s10_i3_kernel = m32x_qrg_gemv<1,4,1,1,5,131072,128,32,2304,8192,1,4,8,8,7,1,0,true>;
static constexpr auto s5_i3_kernel = m32x_qrg_gemv<1,2,1,1,5,131072,128,16,2304,8192,1,4,8,8,7,1,0,true>;

int s10_i3_init() { return m32x_qrg_native_init(s10_i3_kernel); }

int s10_i3_launch(int64_t wp, int64_t x, int64_t out, int64_t esc,
                  int m, int n, int k, int wr, int wk, int ku, int64_t t01,
                  int64_t u01, int64_t stream) {
  return m32x_qrg_native_launch(s10_i3_kernel, 72, 8, 8, 20480, wp, x, out, esc, m, n, k, wr, wk, ku, t01, u01,
                                stream);
}

int s5_i3_init() { return m32x_qrg_native_init(s5_i3_kernel); }

int s5_i3_launch(int64_t wp, int64_t x, int64_t out, int64_t esc,
                 int m, int n, int k, int wr, int wk, int ku, int64_t t01,
                 int64_t u01, int64_t stream) {
  return m32x_qrg_native_launch(s5_i3_kernel, 72, 8, 8, 12288, wp, x, out, esc, m, n, k, wr, wk, ku, t01, u01,
                                stream);
}
'''
tt_v10_m32x__Q_CPP+='\nint s10_i3_init();\nint s10_i3_launch(int64_t, int64_t, int64_t, int64_t, int, int, int, int, int, int, int64_t, int64_t, int64_t);\nint s5_i3_init();\nint s5_i3_launch(int64_t, int64_t, int64_t, int64_t, int, int, int, int, int, int, int64_t, int64_t, int64_t);\n'
def tt_v10_m32x__q_build():
 name='m32x_qkv_'+hashlib.sha256(tt_v10_m32x__Q_CUDA.encode()).hexdigest()[:12]
 ext=load_inline(name,tt_v10_m32x__Q_CPP,cuda_sources=tt_v10_m32x__Q_CUDA,functions=['m32x_q_launch','m32x_qrg_launch','s10_sb4_init','s10_sb4_launch','s10_i3_init','s10_i3_launch','s5_i3_init','s5_i3_launch'],extra_cuda_cflags=['-O3','-lineinfo','-gencode=arch=compute_90a,code=sm_90a'],no_implicit_headers=True,with_pytorch_error_handling=False)
 rc=ext.s10_sb4_init()
 if rc:
  raise RuntimeError(f's10 fallback kernel load failed: {rc}')
 rc3=ext.s10_i3_init()
 _L3QB_NATIVE[0]=rc3==0
 print('l3qb i3 native init',rc3,flush=True)
 if rc3==0:
  rc5=ext.s5_i3_init()
  _L3QB_NATIVE16[0]=rc5==0
  print('l3qb i3 m16 native init',rc5,flush=True)
 return ext
def tt_v10_m32x__q_make_plan(ext,weights,fmt):
 i3=fmt==7
 pack=tt_v10_m32x_m32x_pack_format(weights,1 if i3 else fmt,13 if i3 else 0,5)
 if pack is None:
  if i3:
   print('l3qb i3 refused: pack',flush=True)
  return None
 cfg=(1,4,8,8)if i3 else tt_v10_m32x__Q_CFG
 stream=tt_v10_m32x_m32x_stream(pack,1,*cfg)
 if stream is None:
  if i3:
   print('l3qb i3 refused: stream (escape list overflow)',flush=True)
  return None
 plan=dict(stream,ext=ext,idx=6 if i3 else(5 if fmt==1 else 1),n=2304,cfg=cfg)
 x=weights[:32]
 out=torch.empty((32,2304),dtype=torch.bfloat16,device=weights.device)
 capacity=tt_v10_m32x__q_launch_raw(ext,plan['idx'],plan,x,out,2304,cfg,1)
 attr=tt_v10_m32x__q_launch_raw(ext,plan['idx'],plan,x,out,2304,cfg,2)
 if i3:
  print('l3qb i3 plan capacity',capacity,'attr',attr,'max_esc',plan['max_esc'],flush=True)
 if capacity<(72 if i3 else 144)or attr<0 or attr%1000:
  return None
 return plan
def tt_v10_m32x_prepare_m32x(weights)->dict:
 state={'plans':{},'device':None}
 w=weights.get('qkv_gate')
 if w is None or w.dtype!=torch.bfloat16 or tuple(w.shape)!=(2304,8192)or(not w.is_cuda):
  return state
 if torch.cuda.get_device_capability(w.device)!=(9,0):
  return state
 state['device']=w.device
 ext=tt_v10_m32x__q_build()
 for fmt in(7,1,0):
  plan=tt_v10_m32x__q_make_plan(ext,w,fmt)
  if plan is None:
   continue
  ok=_gemv_verify_onehot(tt_v10_m32x__q_launch_raw,ext,plan['idx'],plan,w,plan['cfg'],32)and tt_v10_m32x__q_verify_random(ext,plan['idx'],plan,w,plan['cfg'],[9,16,17,24,32])
  if fmt==7:
   print('l3qb i3 verify',ok,flush=True)
  if ok:
   state['plans']['qkv_gate']=plan
   break
 return state
tt_v13_smtrace8_SMTRACE_CUDA_TEMPLATE = SMALL_M_CUDA.source({},
 r'''#define smtrace_gemv smtrace_gemv_s18
#define smtrace_launch_t smtrace_launch_t_s18

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMD __device__ __forceinline__

''',
 'ldw',
 'ldx',
 'lde',
 'prmt',
 'mma',
 'dec',
 r'''__device__ __noinline__ void smtrace_never(void* p) { asm volatile("trap;"); }

''',
 'order_point',
 r'''// Never true (bit 31 of %smid is 0) but ptxas cannot prove it: a branch on decoded data orders later loads.
SMD bool smtrace_never_on(uint32_t v) {
  uint32_t s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return (v & s & 0x80000000u) != 0u;
}

SMD uint32_t smtrace_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t smtrace_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

''',
 'mapa',
 'mbar_init',
 'mbar_expect',
 r'''SMD void smtrace_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void smtrace_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void smtrace_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

''',
 'st_async4',
 r'''// S18TA: a v2 st.async into the peer CTA's shared memory, completing bytes on the peer's mbarrier.
SMD void smtrace_st_async2(uint32_t ra, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               ::"r"(ra), "f"(a), "f"(b), "r"(rbar) : "memory");
}

''', 'mbar_try',
 r'''SMD uint64_t smtrace_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

''',
 'wait_bar',
 r'''SMD void smtrace_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

''',
 'shfl_xor4',
 r'''SMD void smtrace_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void smtrace_store(float* p, float v) { *p = v; }

''',
 'SmFmt',
 'decode',
 'patch',
 'reduce',
 r'''// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) smtrace_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  // S18EC: the s18 c12 instance applies its escapes as FP32 corrections (no patch walk) on an explicit load order.
  constexpr bool S18EC = PUSH && FMT == 1 && RED == 3 && MT == 1 && RT == 1 && CM == 8 && CN == 1024 &&
                         CK == 4096 && CWR == 1 && CWK == 16 && CKU == 2 && CS == 2 && DIAG == 0;
  // S18TA: the s18 c12 instance runs the crossed mid-stream exchange on the
  // T-A image (unit 0 = the peer's 8 rows, unit 1 = own 8 rows, both over the warp's 128 K)
  constexpr bool S18TA = S18EC;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = smtrace_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (S18TA) {
      rank = smtrace_rank();
      if (tid == 0) {
        smtrace_mbar_init(bar, 1);
        smtrace_fence_init();
        smtrace_mbar_expect(bar, 4096u);  // the peer's 16 warps x 32 lanes x 8 B
      }
      smtrace_cl_arrive();
    } else if constexpr (PUSH) {
      rank = smtrace_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smtrace_mbar_init(bar, 1);
        smtrace_fence_init();
      }
      if (rank == 0) {
        __syncthreads();
        if(tid==0) {
          const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);
          smtrace_mbar_expect(bar,parts*RT*TV*128u);
        }
      }
      smtrace_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;

    // S18EC: each warp's W block carries its EC list (8 int4 after the unit-0 block; unit 1's slot is padding)
    constexpr int WB = S18EC ? RT * NL * 32 + 8 : RT * NL * 32;
    const int4* wq = wp + (size_t)gw * WB + lane;
    const size_t sstride = (size_t)G * WB;
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = smtrace_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = smtrace_ldx(xp);
          xv[slot][n][1] = smtrace_ldx(xp + 8);
        }
      }
    };
    auto loadw = [&](int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[s][j][l] = smtrace_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
    };
    if constexpr (S18EC) {
      // unit 0's W, the escape list, both units' x; unit 1's W follows unit 0's first decoded word (in the loop)
      loadw(0);
      my_e = smtrace_lde(reinterpret_cast<const uint32_t*>(wp + (size_t)gw * WB + RT * NL * 32) + lane);
#pragma unroll
      for (int s = 0; s < ST; ++s)
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[s][n][0] = smtrace_ldx(xp);
          xv[s][n][1] = smtrace_ldx(xp + 8);
        }
      if (smtrace_rank() > 1u) smtrace_never(outp);
    } else {
#pragma unroll
      for (int s = 0; s < ST; ++s) load(s, s);
    }
    smtrace_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    // S18EC: entry e = words 2e (seq, lane, register, half) and 2e + 1 (w_true | w_dec << 16). The x value of an
    // escape at (lane L, register R = 4q + i, half h) sits in B register 2q + (i >> 1), half h, of lane tok * 4 + (L & 3);
    // its row is L / 4 + 8 (i & 1). The row's lanes start their accumulators at -w_dec x and keep w_true x in ecr.
    float ecr[4] = {0.f, 0.f, 0.f, 0.f};
    // T-A: unit u's chains (x unit 0 / 1) and its FP32 escape sums (row g, tokens 2t, 2t + 1)
    float ta00[4] = {0.f, 0.f, 0.f, 0.f}, ta01[4] = {0.f, 0.f, 0.f, 0.f};
    float ta10[4] = {0.f, 0.f, 0.f, 0.f}, ta11[4] = {0.f, 0.f, 0.f, 0.f};
    float te0[2] = {0.f, 0.f}, te1[2] = {0.f, 0.f};
    auto s18ec_init = [&]() {
      if constexpr (S18EC) {
        const int ne = __popc(__ballot_sync(0xffffffffu, my_e != 0xFFFFFFFFu)) >> 1;
        for (int e = 0; e < ne; ++e) {
          const uint32_t pe = __shfl_sync(0xffffffffu, my_e, 2 * e), pv = __shfl_sync(0xffffffffu, my_e, 2 * e + 1);
          const int su = (int)(pe >> 18), el = (int)((pe >> 13) & 31u), er = (int)((pe >> 8) & 31u);
          // T-A: register R's x sits in B register R & 7 of x unit R >> 3 (the MMA R >> 1 reads)
          const int e8 = S18TA ? (er & 7) : 2 * (er >> 2) + ((er & 3) >> 1);
          const int xu = S18TA ? (er >> 3) : su;
          const uint4 xq = xu ? (e8 < 4 ? xv[1][0][0] : xv[1][0][1]) : (e8 < 4 ? xv[0][0][0] : xv[0][0][1]);
          const int e4 = e8 & 3;
          const uint32_t w2 = e4 == 0 ? xq.x : e4 == 1 ? xq.y : e4 == 2 ? xq.z : xq.w;
          const float xs = __uint_as_float(((pe >> 7) & 1u) ? (w2 & 0xFFFF0000u) : (w2 << 16));
          const float x0e = __shfl_sync(0xffffffffu, xs, (2 * (lane & 3)) * 4 + (el & 3));
          const float x1e = __shfl_sync(0xffffffffu, xs, (2 * (lane & 3) + 1) * 4 + (el & 3));
          if constexpr (S18TA) {  // T-A: row L >> 2 of unit su's 8 rows (accumulator c0 / c1)
            if ((lane >> 2) == (el >> 2)) {
              const float wt = __uint_as_float(pv << 16), wd = __uint_as_float(pv & 0xFFFF0000u);
              if (su) {
                ta10[0] = fmaf(-wd, x0e, ta10[0]); ta10[1] = fmaf(-wd, x1e, ta10[1]);
                te1[0] = fmaf(wt, x0e, te1[0]); te1[1] = fmaf(wt, x1e, te1[1]);
              } else {
                ta00[0] = fmaf(-wd, x0e, ta00[0]); ta00[1] = fmaf(-wd, x1e, ta00[1]);
                te0[0] = fmaf(wt, x0e, te0[0]); te0[1] = fmaf(wt, x1e, te0[1]);
              }
            }
            continue;
          }
          const int erow = (el >> 2) + 8 * (er & 1);
        }
      }
    };

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) smtrace_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
        if constexpr (S18EC) {
          if (s == 0) {
            if (smtrace_never_on(A[0][0])) smtrace_never(outp);
#pragma unroll
            for (int u = 1; u < ST; ++u) loadw(u);
            s18ec_init();
          }
        }
        smtrace_order_point(m, outp);
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              if constexpr (!S18TA) smtrace_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
        if constexpr (S18TA) {
          // T-A: 8 MMAs of 8 rows (A rows g + 8 zero) over the warp's 128 K: MMA R >> 1 takes decoded
          // registers 2q, 2q + 1 (x unit 0, chain 0) and 8 + 2q, 9 + 2q (x unit 1, chain 1)
          uint32_t tb[2][8];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            tb[u][0] = xv[u][0][0].x; tb[u][1] = xv[u][0][0].y; tb[u][2] = xv[u][0][0].z; tb[u][3] = xv[u][0][0].w;
            tb[u][4] = xv[u][0][1].x; tb[u][5] = xv[u][0][1].y; tb[u][6] = xv[u][0][1].z; tb[u][7] = xv[u][0][1].w;
          }
          auto ta_unit = [&](float (&ch0)[4], float (&ch1)[4]) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint32_t a0[4] = {A[0][2 * q], 0u, A[0][2 * q + 1], 0u};
              const uint32_t a1[4] = {A[0][8 + 2 * q], 0u, A[0][9 + 2 * q], 0u};
              smtrace_mma(ch0, a0, tb[0][2 * q], tb[0][2 * q + 1]);
              smtrace_mma(ch1, a1, tb[1][2 * q], tb[1][2 * q + 1]);
            }
          };
          if (s == 0) {
            ta_unit(ta00, ta01);
            // the unit-0 partial (the peer's row g, tokens 2t, 2t + 1) to the peer now, under unit 1's burst;
            // the cluster wait (both barriers initialised) moves here from the end
            smtrace_cl_wait();
            const float p0 = ta00[0] + ta01[0] + te0[0], p1 = ta00[1] + ta01[1] + te0[1];
            float2* xin = reinterpret_cast<float2*>(smem + 9216);
            smtrace_st_async2(smtrace_mapa(smtrace_smem_u32(xin + warp * 32 + lane), rank ^ 1u), p0, p1,
                              smtrace_mapa(bar, rank ^ 1u));
            // never taken: a branch on the pushed value keeps the STAS ahead of unit 1's decode and MMAs
            // (ptxas sank it past them in probe v33's first build)
            if (smtrace_never_on(__float_as_uint(p0) ^ __float_as_uint(p1))) smtrace_never(outp);
          } else {
            ta_unit(ta10, ta11);
          }
        }
      }
    }

    float r[RT][MT][4];
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
    if constexpr (S18EC) {
#pragma unroll
      for (int c = 0; c < 4; ++c) r[0][0][c] += ecr[c];
    }
    if constexpr (S18TA) {  // own rows: unit 1's chains and escape sums (rows g + 8 unused)
      r[0][0][0] = ta10[0] + ta11[0] + te1[0];
      r[0][0][1] = ta10[1] + ta11[1] + te1[1];
      r[0][0][2] = 0.f;
      r[0][0][3] = 0.f;
    }

    const int RB = WR * RT * 16;
    const int row0 = blockIdx.x * RB;
    if constexpr (!NORED) {
      // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
      auto emit_full = [&](int idx, float4 v) {
        const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
          const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
        }
      };
      auto emit_compact = [&](int idx, float4 v) {
        const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = 2 * t + (c & 1);
          const int row = row0 + tile * 16 + g + 8 * (c >> 1);
          if (tok < m) smtrace_store(out + (size_t)tok * N + row, vv[c]);
        }
      };
      const int NIc = WR * RT * TV * 8;
      const int t = lane & 3, g = lane >> 2;
      float4* recv = reinterpret_cast<float4*>(smem);
      // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
      float4* part = recv + (size_t)S * NIc;
      if (t < TV) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
            if (n * 4 + t < TV)
              part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
      }
      __syncthreads();
      if constexpr (!S18TA) smtrace_cl_wait();
      if constexpr (S18TA) {
        // T-A n4: this rank's 8 rows = its 16 unit-1 partials + the peer's 16 pushed unit-0 partials,
        // 4 + 4 per quarter on warps 0-3, the quarters' sums added by warp 0
        const float2* xin = reinterpret_cast<const float2*>(smem + 9216);
        float2* red = reinterpret_cast<float2*>(smem);
        if (tid < 4 * NIc) {
          const int idx = tid & 31, qq = tid >> 5;
          float o0 = 0.f, o1 = 0.f;
#pragma unroll
          for (int p = 4 * qq; p < 4 * qq + 4; ++p) {
            const float4 v = part[(size_t)p * NIc + idx];
            o0 += v.x;
            o1 += v.y;
          }
          const int gg = idx & 7, tt = idx >> 3;
          smtrace_wait_bar(bar);
#pragma unroll
          for (int p = 4 * qq; p < 4 * qq + 4; ++p) {
            const float2 q2 = xin[p * 32 + gg * 4 + tt];
            o0 += q2.x;
            o1 += q2.y;
          }
          if (qq) red[(qq - 1) * 32 + idx] = make_float2(o0, o1);
          asm volatile("bar.sync 1, 128;" ::: "memory");
          if (qq == 0) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
              const float2 r2 = red[j * 32 + idx];
              o0 += r2.x;
              o1 += r2.y;
            }
            const int row = row0 + gg + 8 * (int)rank;
            if (2 * tt < m) smtrace_store(out + (size_t)(2 * tt) * N + row, o0);
            if (2 * tt + 1 < m) smtrace_store(out + (size_t)(2 * tt + 1) * N + row, o1);
          }
        }
      } else if (rank == 0) {
        // Keep the leader's local sum in registers until the peer's push completes.
        for (int idx = tid; idx < NIc; idx += nt) {
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int p = 0; p < WK; ++p)
            smtrace_add4(v, part[(size_t)p * NIc + idx]);
          smtrace_wait_bar(bar);
          smtrace_add4(v, recv[(size_t)NIc + idx]);
          emit_compact(idx, v);
        }
      } else {
        const uint32_t rbar = smtrace_mapa(bar, 0);
        smtrace_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
          float4* dst = recv + (size_t)NIc + idx;
          smtrace_st_async4(smtrace_mapa(smtrace_smem_u32(dst), 0), v, rbar);
        });
      }
    }
  }
}

''',
 'smem_optin',
 r'''// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
static int smtrace_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = smtrace_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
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
    // S18TA: + the peer's 16 x 32 float2 unit-0 partials at byte 9,216
    if (FMT == 1 && RED == 3 && MT == 1 && RT == 1 && CM == 8 && CN == 1024 && CK == 4096 && CWR == 1 &&
        CWK == 16 && CKU == 2 && CS == 2 && DIAG == 0)
      sm += 4096;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = smtrace_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

''',
 'launch')
tt_v13_smtrace8_SMTRACE_CPP='\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
tt_v13_smtrace8_SMTRACE_SIGN_POS=(3,19,7,23,11,27,15,31)
tt_v13_smtrace8_SMTRACE_LAYER_K={'qkv_gate':8192,'o':1024,'pooler':8192,'unpooler':4096,'router':8192}
tt_v13_smtrace8_SMTRACE_ESC_CAP=32
def tt_v13_smtrace8_smtrace_cuda_source(instances):
 cases=[]
 for i,inst in enumerate(instances):
  args=', '.join((str(v)for v in(inst if len(inst)>7 else inst+(0,)*7)))
  cases.append(f'    case {i}: return smtrace_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
 return tt_v13_smtrace8_SMTRACE_CUDA_TEMPLATE.replace('@@CASES@@','\n'.join(cases))
def tt_v13_smtrace8_smtrace_build(instances,name='small_m_gemv',extra_cuda='',extra_cpp='',extra_funcs=()):
 return load_inline(name,tt_v13_smtrace8_SMTRACE_CPP+extra_cpp,cuda_sources=tt_v13_smtrace8_smtrace_cuda_source(instances)+extra_cuda,functions=['smtrace_launch',*extra_funcs],extra_cuda_cflags=['-O3','-lineinfo'],no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
def tt_v13_smtrace8_smtrace_bf16_bytes(v):
 r,c=v.shape[:2]
 words=_to_i16(v.view(r,c,32,4,8).permute(0,1,3,2,4)).contiguous()
 return words.view(torch.uint8).view(r,c,2048)
def tt_v13_smtrace8_smtrace_c12_bytes(v):
 r,c=v.shape[:2]
 dev=v.device
 lo=v&255
 sign=v>>15
 eh=v>>8&127
 hist=torch.bincount(eh.flatten(),minlength=128).cpu()
 window=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(window.argmax())
 d=eh-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 nib=(torch.arange(8,device=dev)*4).long()
 pos=torch.tensor(tt_v13_smtrace8_SMTRACE_SIGN_POS,device=dev).long()
 code=((d.view(r,c,32,4,8).long()<<nib)+(sign.view(r,c,32,4,8).long()<<pos)).sum(-1)
 code=_to_i32(code).contiguous().view(torch.uint8).view(r,c,32,16)
 lo8=lo.to(torch.uint8)
 data=torch.stack([lo8[...,:16],lo8[...,16:],code],dim=2).reshape(r,c,1536).contiguous()
 er,ec,el,ev=(~inwin).nonzero().unbind(1)
 xor7=eh[er,ec,el,ev]^base
 return(data,base,(er,ec,el,ev,xor7))
def tt_v13_smtrace8_smtrace_c12_unpack(data,base,esc):
 r,c=data.shape[:2]
 dev=data.device
 p=data.view(r,c,3,32,16)
 lo=torch.cat([p[:,:,0],p[:,:,1]],dim=-1).to(torch.int32)
 code=p[:,:,2].contiguous().view(torch.int32).view(r,c,32,4).long()&4294967295
 nib=(torch.arange(8,device=dev)*4).long()
 pos=torch.tensor(tt_v13_smtrace8_SMTRACE_SIGN_POS,device=dev).long()
 d=(code[...,None]>>nib&7).reshape(r,c,32,32)
 sg=(code[...,None]>>pos&1).reshape(r,c,32,32)
 val=(sg<<15|base+d<<8).to(torch.int32)|lo
 er,ec,el,ev,xor7=esc
 val[er,ec,el,ev]^=(xor7<<8).to(torch.int32)
 return val
def tt_v13_smtrace8_smtrace_pack_format(w,fmt):
 if fmt in(2,3):
  hi=w.to(torch.bfloat16)
  lo=(w-hi.float()).to(torch.bfloat16)
  mats=[_gemv_units(hi),_gemv_units(lo)]
 else:
  mats=[_gemv_units(w)]
 if fmt in(0,2):
  data=torch.cat([tt_v13_smtrace8_smtrace_bf16_bytes(v)for v in mats],dim=-1).contiguous()
  return{'data':data,'t01':0,'u01':0,'esc':None,'fmt':fmt}
 parts,tabs,escs=([],[],[])
 for h,v in enumerate(mats):
  data,base,esc=tt_v13_smtrace8_smtrace_c12_bytes(v)
  if not torch.equal(tt_v13_smtrace8_smtrace_c12_unpack(data,base,esc),v):
   return None
  parts.append(data)
  tabs.append(_gemv_table(base))
  escs.append(esc+(torch.full_like(esc[0],h),))
 esc=tuple((torch.cat([e[i]for e in escs])for i in range(6)))
 return{'data':torch.cat(parts,dim=-1).contiguous(),'t01':tabs[0],'u01':tabs[-1]if fmt==3 else 0,'esc':esc,'fmt':fmt,'n_esc':int(esc[0].numel())}
def tt_v13_smtrace8_smtrace_stream(pk,rt,wr,wk,ku,s):
 data=pk['data']
 R,C,B=data.shape
 geo=sm_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None:
  return None
 gx,nw,G=geo
 dev=data.device
 si=torch.arange(ku,device=dev).view(ku,1,1)
 gw=torch.arange(G,device=dev).view(1,G,1)
 j=torch.arange(rt,device=dev).view(1,1,rt)
 cta,warp=(gw//nw,gw%nw)
 by,bx=(cta//gx,cta%gx)
 wri,wki=(warp%wr,warp//wr)
 tile=(bx*wr+wri)*rt+j
 chunk=(by*wk+wki)*ku+si
 idx=(tile*C+chunk).reshape(-1)
 wp=data.view(R*C,B)[idx].contiguous().view(-1)
 esc=torch.full((G,tt_v13_smtrace8_SMTRACE_ESC_CAP),-1,dtype=torch.int32,device=dev)
 if pk['esc']is not None and pk['esc'][0].numel():
  er,ec,el,ev,x7,half=pk['esc']
  bx_e,rem=(er//(wr*rt),er%(wr*rt))
  wr_e,j_e=(rem//rt,rem%rt)
  by_e,rem2=(ec//(wk*ku),ec%(wk*ku))
  wk_e,s_e=(rem2//ku,rem2%ku)
  g_e=(by_e*gx+bx_e)*nw+wk_e*wr+wr_e
  seq=s_e*rt+j_e
  if int(seq.max())>=(1<<14)-1:
   return None
  counts=torch.bincount(g_e,minlength=G)
  if int(counts.max())>tt_v13_smtrace8_SMTRACE_ESC_CAP:
   return None
  order=torch.argsort(g_e*(1<<14)+seq)
  g_s,seq_s=(g_e[order],seq[order])
  rank=torch.arange(len(g_s),device=dev)-torch.searchsorted(g_s,g_s)
  reg=ev[order]//2+16*half[order]
  entry=seq_s.long()<<18|el[order].long()<<13|reg.long()<<8|(ev[order]%2).long()<<7|x7[order].long()
  esc[g_s,rank]=_to_i32(entry)
 return{'wp':wp,'esc':esc,'t01':pk['t01'],'u01':pk['u01'],'fmt':pk['fmt'],'max_esc':int((esc!=-1).sum(1).max())}
def tt_v13_smtrace8_smtrace_launch_raw(ext,inst_id,sp,x,out,n,cfg,query=0):
 wr,wk,ku,s=cfg
 m,k=x.shape
 return ext.smtrace_launch(inst_id,sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),m,n,k,wr,wk,ku,s,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream,query)
tt_v13_smtrace8_SMTRACE_TABLE_M={('router',1):((2,1,1,1,2,0,256),(1,4,4,8))}
tt_v13_smtrace8_SMTRACE_TABLE_MT={('pooler',1):((1,1,1,2,0,0,256),(1,8,16,1)),('qkv_gate',1):((1,1,1,2,2,0,256),(1,4,8,4)),('o',1):((1,1,1,2,0,0,256),(2,4,4,1)),('o',2):((1,2,1,2,0,0,256),(2,4,4,1)),('unpooler',1):((0,1,1,2,2,0,256),(1,8,4,2)),('router',1):((2,1,1,1,3,0,256),(1,4,4,8))}
tt_v13_smtrace8_SMTRACE_TABLE_M.update({('router',8):tt_v13_smtrace8_SMTRACE_TABLE_MT['router',1],('qkv_gate',8):tt_v13_smtrace8_SMTRACE_TABLE_MT['qkv_gate',1],('pooler',8):tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler',1],('o',8):tt_v13_smtrace8_SMTRACE_TABLE_MT['o',1],('unpooler',1):tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler',1],('unpooler',8):tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler',1]})
tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler',2]=((1,2,1,2,0,0,256),(1,8,16,1))
tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler',4]=((1,4,1,1,0,0,256),(1,8,16,1))
tt_v13_smtrace8_SMTRACE_TABLE_MT['qkv_gate',2]=((1,2,1,1,2,0,256),(1,4,8,4))
tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler',2]=((1,2,1,2,0,0,256),(2,4,16,1))
def tt_v13_smtrace8_smtrace_plan(ext,inst_id,packs,streams,w,layer,key,inst,cfg):
 m_hi=key[2]if key[1]=='m'else 8*inst[1]
 rows=_gemv_rows(layer,m_hi,w.shape[0])
 fmt=inst[0]
 pkey=(layer,rows,fmt)
 if pkey not in packs:
  packs[pkey]=tt_v13_smtrace8_smtrace_pack_format(w[:rows].contiguous(),fmt)
 if packs[pkey]is None:
  return None
 skey=pkey+(inst[2],)+tuple(cfg)
 if skey not in streams:
  streams[skey]=tt_v13_smtrace8_smtrace_stream(packs[pkey],inst[2],*cfg)
 sp=streams[skey]
 if sp is None:
  return None
 vkey=('verified',inst)+skey
 if vkey not in streams:
  w_rows=w[:rows].contiguous()
  lo=1 if inst[1]==1 else 4*inst[1]+1
  fixed_m=inst[7]if len(inst)>7 else 0
  ms=[fixed_m]if fixed_m else sorted({lo,(lo+8*inst[1])//2,8*inst[1]})
  streams[vkey]=_gemv_verify_onehot(tt_v13_smtrace8_smtrace_launch_raw,ext,inst_id[inst],sp,_gemv_exact(w_rows,fmt),cfg,fixed_m or 8*inst[1])and _gemv_verify_random(tt_v13_smtrace8_smtrace_launch_raw,ext,inst_id[inst],sp,w_rows,cfg,ms)
 if not streams[vkey]:
  return None
 return dict(sp,inst_id=inst_id[inst],cfg=cfg,rows=rows)
_S18EC_INST=(1,1,1,2,3,0,512,8,1024,4096,1,16,2,2)
def _s18ec_list(esc,w_rows):
 e32=esc.reshape(-1,32)
 live=e32!=-1
 if e32.shape[0]!=2048 or int(live.sum(1).max())>16:
  return None
 ecl=torch.full_like(e32,-1)
 gi,li=live.nonzero(as_tuple=True)
 ev=e32[gi,li].long()&0xFFFFFFFF
 su,el,er,eh,x7=ev>>18,(ev>>13)&31,(ev>>8)&31,(ev>>7)&1,ev&127
 by,bx,wki=gi//1024,(gi//16)%64,gi%16
 row=bx*16+(el>>2)+8*(er&1)
 k=((by*16+wki)*2+su)*64+16*(el&3)+4*(er>>2)+2*((er&3)>>1)+eh
 wt=w_rows.contiguous().view(torch.int16)[row,k].long()&0xFFFF
 wv=wt|((wt^(x7<<8))<<16)
 ecl[gi,2*li]=e32[gi,li]
 ecl[gi,2*li+1]=torch.where(wv>=(1<<31),wv-(1<<32),wv).to(torch.int32)
 return ecl
def _s18ec_wblock(wp,ecl):
 if wp.numel()*wp.element_size()!=2*2048*96*16:
  return None
 out=torch.zeros((2,2048,104,4),dtype=torch.int32,device=wp.device)
 out[:,:,:96].copy_(wp.contiguous().view(-1).view(torch.int32).view(2,2048,96,4))
 out[0,:,96:].copy_(ecl.view(2048,8,4))
 return out.view(-1).view(wp.dtype)
def _s18ta_wprime(w_rows):
 if w_rows.dim()!=2 or tuple(w_rows.shape)!=(1024,4096):
  return None
 dev=w_rows.device
 def ax(n,d):
  s=[1]*8
  s[d]=n
  return torch.arange(n,device=dev).view(s)
 x,y,wk,u,g,t,r,h=ax(64,0),ax(2,1),ax(16,2),ax(2,3),ax(8,4),ax(4,5),ax(16,6),ax(2,7)
 kb=(y*16+wk)*128
 i=r&3
 drow=16*x+g+8*(i&1)
 dk=kb+u*64+16*t+4*(r>>2)+2*(i>>1)+h
 srow=16*x+8*torch.where(u==0,1-y,y)+g
 sk=kb+(r>>3)*64+16*t+4*((r>>1)&3)+2*(r&1)+h
 dst=(drow*4096+dk).reshape(-1)
 src=(srow*4096+sk).reshape(-1)
 out=torch.empty((1024,4096),dtype=w_rows.dtype,device=dev)
 out.view(-1)[dst]=w_rows.contiguous().view(-1)[src]
 return out
_s18ec_plan_base=tt_v13_smtrace8_smtrace_plan
def tt_v13_smtrace8_smtrace_plan(ext,inst_id,packs,streams,w,layer,key,inst,cfg):
 if tuple(inst[:14])!=_S18EC_INST or tuple(cfg)!=(1,16,2,2):
  return _s18ec_plan_base(ext,inst_id,packs,streams,w,layer,key,inst,cfg)
 m_hi=key[2]if key[1]=='m'else 8*inst[1]
 rows=_gemv_rows(layer,m_hi,w.shape[0])
 pkey=(layer,rows,inst[0])
 wta=_s18ta_wprime(w[:rows])
 if pkey not in packs:
  if wta is None:
   print('OKC FALLBACK s18 T-A image: a weight of another shape',flush=True)
  packs[pkey]=None if wta is None else tt_v13_smtrace8_smtrace_pack_format(wta,inst[0])
 skey=pkey+(inst[2],)+tuple(cfg)
 if packs[pkey]is not None and skey not in streams:
  sp=tt_v13_smtrace8_smtrace_stream(packs[pkey],inst[2],*cfg)
  ecl=None if sp is None or wta is None else _s18ec_list(sp['esc'],wta)
  wpw=None if ecl is None else _s18ec_wblock(sp['wp'],ecl)
  streams[skey]=None if wpw is None else dict(sp,wp=wpw,esc=ecl)
  if wpw is None:
   print('OKC FALLBACK s18 EC escape list: no stream, a warp over 16 entries or an image of another size',flush=True)
 plan=_s18ec_plan_base(ext,inst_id,packs,streams,w,layer,key,inst,cfg)
 if plan is None and streams.get(skey)is not None:
  print('OKC FALLBACK s18 EC plan failed the one-hot / random check',flush=True)
 return plan
def tt_v13_smtrace8_smtrace_prepare_core(weights,table_m=None,table_mt=None,name='small_m_gemv'):
 table_m=dict(tt_v13_smtrace8_SMTRACE_TABLE_M if table_m is None else table_m)
 table_mt=dict(tt_v13_smtrace8_SMTRACE_TABLE_MT if table_mt is None else table_mt)
 entries=[((layer,'m',m),v)for(layer,m),v in table_m.items()]+[((layer,'mt',mt),v)for(layer,mt),v in table_mt.items()]
 specialized=[]
 for key,(inst,cfg)in entries:
  if len(inst)==7:
   layer,kind,m=key
   fixed_m=m if kind=='m'else 0
   rows=_gemv_rows(layer,m if fixed_m else inst[1]*8,weights[layer].shape[0])
   inst=inst+(fixed_m,rows,tt_v13_smtrace8_SMTRACE_LAYER_K[layer],*cfg)
  specialized.append((key,(inst,cfg)))
 entries=specialized
 instances=[]
 for _,(inst,_)in entries:
  instances.append(inst)
  if _gemv_bf16_twin(inst):
   instances.append(_gemv_bf16_twin(inst))
 instances=list(dict.fromkeys(instances))
 st={'plans':{}}
 if not instances:
  return st
 ext=tt_v13_smtrace8_smtrace_build(instances,name)
 st['ext']=ext
 inst_id={inst:i for i,inst in enumerate(instances)}
 packs,streams=({},{})
 for key,(inst,cfg)in sorted(entries):
  layer=key[0]
  plan=tt_v13_smtrace8_smtrace_plan(ext,inst_id,packs,streams,weights[layer],layer,key,inst,cfg)
  if plan is None and _gemv_bf16_twin(inst):
   plan=tt_v13_smtrace8_smtrace_plan(ext,inst_id,packs,streams,weights[layer],layer,key,_gemv_bf16_twin(inst),cfg)
  if plan is not None:
   st['plans'][key]=plan
 del packs
 return st
tt_v13_smtrace8_SMTRACE_ROUTES={('unpooler',8):((1,1,1,2,3,0,512,8,1024,4096,1,16,2,2),(1,16,2,2))}
def tt_v13_smtrace8_prepare_smtrace(weights):
 usable={}
 for(layer,m),(inst,cfg)in tt_v13_smtrace8_SMTRACE_ROUTES.items():
  w=weights.get(layer)
  if w is not None and w.is_cuda and(w.dtype==torch.bfloat16)and(w.ndim==2)and(w.shape[1]==inst[9])and(w.shape[0]>=inst[8])and(torch.cuda.get_device_capability(w.device)==(9,0)):
   usable[layer]=w
 routes={key:value for key,value in tt_v13_smtrace8_SMTRACE_ROUTES.items()if key[0]in usable}
 return tt_v13_smtrace8_smtrace_prepare_core(usable,table_m=routes,table_mt={},name='smtrace_s18')
dd_decodediet_CPS32_TABLE_MT={('qkv_gate',4):((1,4,1,1,4,0,256,0,2304,8192,1,4,8,4,7,1),(1,4,8,4)),('o',4):((1,4,1,1,0,0,256,0,8192,1024,1,4,4,1,8,1),(1,4,4,1)),('pooler',4):((1,4,1,1,0,0,256,0,4096,8192,1,8,16,1,7,1),(1,8,16,1)),('unpooler',4):((1,4,1,1,0,0,256,0,8192,4096,1,4,16,1,8,1),(1,4,16,1)),('o',2):((1,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1),(2,4,4,1))}
dd_decodediet_CPSSM_CUDA_TEMPLATE = SMALL_M_CUDA.source({'smtrace*': 'dd_cap2_b_cpssm', 'SMD': 'CPSSD', 'SmFmt': 'CpsSmFmt'},
 r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define CPSSD __device__ __forceinline__

''',
 'ldw',
 'ldx',
 'lde',
 'prmt',
 'mma',
 r'''// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
CPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);
  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);
  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);
  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);
}

__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }

''',
 'order_point',
 r'''CPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

CPSSD uint32_t dd_cap2_b_cpssm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

''',
 'mapa',
 'mbar_init',
 'mbar_expect',
 r'''CPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

''',
 'st_async4',
 'mbar_try',
 r'''CPSSD uint64_t dd_cap2_b_cpssm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

''',
 'wait_bar',
 r'''CPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

''',
 'shfl_xor4',
 r'''CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }

''',
 'SmFmt',
 'decode',
 'patch',
 'reduce',
 r'''// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4* rawring = reinterpret_cast<int4*>(smem);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    dd_cap2_b_cpssm_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if constexpr (CP > 0) {
          asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
              int4& v=w[s][j][l];
              asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
            }
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
        if constexpr (CP > 0) stage_weights(si%CP,si+CP);
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
        if (si + ST < KU) load(s, si + ST);
        dd_cap2_b_cpssm_order_point(m, outp);
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      }
    }

    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_STORE) {
      } else {
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
          }
        };
        float4* part = reinterpret_cast<float4*>(smem + rawbytes);
        const int NI = WR * RT * MT * 32;
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
            part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
        __syncthreads();
        dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
      }
    }
  }
}

''',
 'smem_optin',
 r'''// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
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
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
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
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

''',
 'launch')
dd_decodediet_CPSSM_CPP='\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
dd_decodediet_CPSSM_LAYER_K={'qkv_gate':8192,'o':1024,'pooler':8192,'unpooler':4096,'router':8192}
dd_decodediet_CPSSM_ESC_CAP=32
def dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v):
 r,c=v.shape[:2]
 words=_to_i16(v.view(r,c,32,4,8).permute(0,1,3,2,4)).contiguous()
 return words.view(torch.uint8).view(r,c,2048)
def dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v):
 r,c=v.shape[:2]
 dev=v.device
 lo=v&255
 sign=v>>15
 eh=v>>8&127
 hist=torch.bincount(eh.flatten(),minlength=128).cpu()
 window=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(window.argmax())
 d=eh-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 nib=torch.tensor((0,8,16,24,4,12,20,28),device=dev).long()
 pos=torch.tensor((7,15,23,31,11,19,27,3),device=dev).long()
 code=((d.view(r,c,32,4,8).long()<<nib)+(sign.view(r,c,32,4,8).long()<<pos)).sum(-1)
 code=_to_i32(code).contiguous().view(torch.uint8).view(r,c,32,16)
 lo8=lo.to(torch.uint8)
 data=torch.stack([lo8[...,:16],lo8[...,16:],code],dim=2).reshape(r,c,1536).contiguous()
 er,ec,el,ev=(~inwin).nonzero().unbind(1)
 xor7=eh[er,ec,el,ev]^base
 return(data,base,(er,ec,el,ev,xor7))
def dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data,base,esc):
 r,c=data.shape[:2]
 dev=data.device
 p=data.view(r,c,3,32,16)
 lo=torch.cat([p[:,:,0],p[:,:,1]],dim=-1).to(torch.int32)
 code=p[:,:,2].contiguous().view(torch.int32).view(r,c,32,4).long()&4294967295
 nib=torch.tensor((0,8,16,24,4,12,20,28),device=dev).long()
 pos=torch.tensor((7,15,23,31,11,19,27,3),device=dev).long()
 d=(code[...,None]>>nib&7).reshape(r,c,32,32)
 sg=(code[...,None]>>pos&1).reshape(r,c,32,32)
 val=(sg<<15|base+d<<8).to(torch.int32)|lo
 er,ec,el,ev,xor7=esc
 val[er,ec,el,ev]^=(xor7<<8).to(torch.int32)
 return val
def dd_decodediet_dd_cap2_b_cpssm_table(base):
 return base*16843009
def dd_decodediet_dd_cap2_b_cpssm_pack_format(w,fmt):
 if fmt in(2,3):
  hi=w.to(torch.bfloat16)
  lo=(w-hi.float()).to(torch.bfloat16)
  mats=[_gemv_units(hi),_gemv_units(lo)]
 else:
  mats=[_gemv_units(w)]
 if fmt in(0,2):
  data=torch.cat([dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v)for v in mats],dim=-1).contiguous()
  return{'data':data,'t01':0,'u01':0,'esc':None,'fmt':fmt}
 parts,tabs,escs=([],[],[])
 for h,v in enumerate(mats):
  data,base,esc=dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v)
  if not torch.equal(dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data,base,esc),v):
   return None
  parts.append(data)
  tabs.append(dd_decodediet_dd_cap2_b_cpssm_table(base))
  escs.append(esc+(torch.full_like(esc[0],h),))
 esc=tuple((torch.cat([e[i]for e in escs])for i in range(6)))
 return{'data':torch.cat(parts,dim=-1).contiguous(),'t01':tabs[0],'u01':tabs[-1]if fmt==3 else 0,'esc':esc,'fmt':fmt,'n_esc':int(esc[0].numel())}
def dd_decodediet_dd_cap2_b_cpssm_stream(pk,rt,wr,wk,ku,s):
 data=pk['data']
 R,C,B=data.shape
 geo=sm_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None:
  return None
 gx,nw,G=geo
 dev=data.device
 si=torch.arange(ku,device=dev).view(ku,1,1)
 gw=torch.arange(G,device=dev).view(1,G,1)
 j=torch.arange(rt,device=dev).view(1,1,rt)
 cta,warp=(gw//nw,gw%nw)
 by,bx=(cta//gx,cta%gx)
 wri,wki=(warp%wr,warp//wr)
 tile=(bx*wr+wri)*rt+j
 chunk=(by*wk+wki)*ku+si
 idx=(tile*C+chunk).reshape(-1)
 wp=data.view(R*C,B)[idx].contiguous().view(-1)
 esc=torch.full((G,dd_decodediet_CPSSM_ESC_CAP),-1,dtype=torch.int32,device=dev)
 if pk['esc']is not None and pk['esc'][0].numel():
  er,ec,el,ev,x7,half=pk['esc']
  bx_e,rem=(er//(wr*rt),er%(wr*rt))
  wr_e,j_e=(rem//rt,rem%rt)
  by_e,rem2=(ec//(wk*ku),ec%(wk*ku))
  wk_e,s_e=(rem2//ku,rem2%ku)
  g_e=(by_e*gx+bx_e)*nw+wk_e*wr+wr_e
  seq=s_e*rt+j_e
  if int(seq.max())>=(1<<14)-1:
   return None
  counts=torch.bincount(g_e,minlength=G)
  if int(counts.max())>dd_decodediet_CPSSM_ESC_CAP:
   return None
  order=torch.argsort(g_e*(1<<14)+seq)
  g_s,seq_s=(g_e[order],seq[order])
  rank=torch.arange(len(g_s),device=dev)-torch.searchsorted(g_s,g_s)
  reg=ev[order]//2+16*half[order]
  entry=seq_s.long()<<18|el[order].long()<<13|reg.long()<<8|(ev[order]%2).long()<<7|x7[order].long()
  esc[g_s,rank]=_to_i32(entry)
 return{'wp':wp,'esc':esc,'t01':pk['t01'],'u01':pk['u01'],'fmt':pk['fmt'],'max_esc':int((esc!=-1).sum(1).max())}
def dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext,inst_id,sp,x,out,n,cfg,query=0):
 wr,wk,ku,s=cfg
 m,k=x.shape
 return ext.dd_cap2_b_cpssm_launch(inst_id,sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),m,n,k,wr,wk,ku,s,sp['t01'],sp['u01'],torch.cuda.current_stream().cuda_stream,query)
dd_decodediet_CPSSM_TABLE_M={('router',1):((2,1,1,1,2,0,256),(1,4,4,8))}
dd_decodediet_CPSSM_TABLE_MT={('pooler',1):((1,1,1,2,0,0,256),(1,8,16,1)),('qkv_gate',1):((1,1,1,2,2,0,256),(1,4,8,4)),('o',1):((1,1,1,2,0,0,256),(2,4,4,1)),('o',2):((1,2,1,2,0,0,256),(2,4,4,1)),('unpooler',1):((0,1,1,2,2,0,256),(1,8,4,2)),('router',1):((2,1,1,1,3,0,256),(1,4,4,8))}
dd_decodediet_CPSSM_TABLE_MT['pooler',2]=((1,2,1,2,0,0,256),(1,8,16,1))
dd_decodediet_CPSSM_TABLE_MT['pooler',4]=((1,4,1,1,0,0,256),(1,8,16,1))
dd_decodediet_CPSSM_TABLE_MT['qkv_gate',2]=((1,2,1,1,2,0,256),(1,4,8,4))
dd_decodediet_CPSSM_TABLE_MT['unpooler',2]=((1,2,1,2,0,0,256),(2,4,16,1))
def dd_decodediet_dd_cap2_b_cpssm_plan(ext,inst_id,packs,streams,w,layer,key,inst,cfg):
 m_hi=key[2]if key[1]=='m'else 8*inst[1]
 rows=_gemv_rows(layer,m_hi,w.shape[0])
 fmt=inst[0]
 pkey=(layer,rows,fmt)
 if pkey not in packs:
  packs[pkey]=dd_decodediet_dd_cap2_b_cpssm_pack_format(w[:rows].contiguous(),fmt)
 if packs[pkey]is None:
  return None
 skey=pkey+(inst[2],)+tuple(cfg)
 if skey not in streams:
  streams[skey]=dd_decodediet_dd_cap2_b_cpssm_stream(packs[pkey],inst[2],*cfg)
 sp=streams[skey]
 if sp is None:
  return None
 vkey=('verified',inst)+skey
 if vkey not in streams:
  w_rows=w[:rows].contiguous()
  lo=1 if inst[1]==1 else 4*inst[1]+1
  fixed_m=inst[7]if len(inst)>7 else 0
  ms=[fixed_m]if fixed_m else sorted({lo,(lo+8*inst[1])//2,8*inst[1]})
  streams[vkey]=_gemv_verify_onehot(dd_decodediet_dd_cap2_b_cpssm_launch_raw,ext,inst_id[inst],sp,_gemv_exact(w_rows,fmt),cfg,fixed_m or 8*inst[1])and _gemv_verify_random(dd_decodediet_dd_cap2_b_cpssm_launch_raw,ext,inst_id[inst],sp,w_rows,cfg,ms)
 if not streams[vkey]:
  return None
 return dict(sp,inst_id=inst_id[inst],cfg=cfg,rows=rows)
dd_decodediet_CPS_LAYERS=('qkv_gate','pooler','unpooler')
def dd_decodediet_cps_build(family,instances,depth):
 prefix='dd_cap2_b_cpssm_'
 template=dd_decodediet_CPSSM_CUDA_TEMPLATE
 cpp=dd_decodediet_CPSSM_CPP
 cases=[]
 for i,inst in enumerate(instances):
  full=inst if len(inst)==14 else inst+(0,)*7
  args=', '.join(map(str,(*full,depth)))
  cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
 source=template.replace('@@CASES@@','\n'.join(cases))
 name='cps_'+family+'_'+hashlib.sha256(source.encode()).hexdigest()[:12]
 return load_inline(name,cpp,cuda_sources=source,functions=[prefix+'launch'],extra_cuda_cflags=['-O3','-lineinfo','-Xptxas=-v','-gencode=arch=compute_90a,code=sm_90a'],no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
def dd_decodediet_prepare_cps(weights,depth=None,layers=dd_decodediet_CPS_LAYERS,buckets=(2,4),include_policy=False):
 if depth is None:
  st={'plans':{},'depth':'selected','policy':0}
  selected_layers=tuple((layer for layer in layers if layer in('pooler','unpooler')))
  for bucket,selected_depth in((2,2),(4,1)):
   if bucket in buckets and selected_layers:
    part=dd_decodediet_prepare_cps(weights,selected_depth,selected_layers,(bucket,))
    st['plans'].update(part['plans'])
  return st
 if depth not in(0,1,2,3):
  raise ValueError('ring depth must be 0, 1, 2 or 3')
 st={'plans':{},'depth':depth,'policy':0}
 for family in('sm',):
  table=dd_decodediet_CPSSM_TABLE_MT
  entries=[]
  for(layer,bucket),(inst,cfg)in table.items():
   is_policy=include_policy and family=='sm'and(layer in dd_decodediet_CPS_LAYERS)and(bucket==1)and(inst[4]in(2,3))
   if layer not in weights or(not is_policy and(layer not in layers or bucket not in buckets)):
    continue
   if not is_policy and family=='sm'and((layer,bucket)in dd_decodediet_CPS32_TABLE_MT):
    continue
   if len(inst)==7:
    rows=1024 if layer=='unpooler'and bucket==1 else weights[layer].shape[0]
    inst=inst+(0,rows,dd_decodediet_CPSSM_LAYER_K[layer],*cfg)
   entries.append(((layer,'mt',bucket),(inst,cfg)))
  if include_policy and family=='sm':
   for(layer,m),(inst,cfg)in dd_decodediet_CPSSM_TABLE_M.items():
    if layer not in dd_decodediet_CPS_LAYERS or layer not in weights or inst[4]not in(2,3):
     continue
    rows=1024 if layer=='unpooler'and m<=8 else weights[layer].shape[0]
    if len(inst)==7:
     inst=inst+(m,rows,dd_decodediet_CPSSM_LAYER_K[layer],*cfg)
    entries.append(((layer,'m',m),(inst,cfg)))
  if not entries:
   continue
  twin=_gemv_bf16_twin
  instances=list(dict.fromkeys((inst for _,(inst,_)in entries for inst in(inst,twin(inst))if inst is not None)))
  ext=dd_decodediet_cps_build(family,instances,depth)
  ids={inst:i for i,inst in enumerate(instances)}
  plan_fn=dd_decodediet_dd_cap2_b_cpssm_plan
  packs,streams=({},{})
  for key,(inst,cfg)in entries:
   sp=plan_fn(ext,ids,packs,streams,weights[key[0]],key[0],key,inst,cfg)
   chosen=inst
   if sp is None and twin(inst)is not None:
    chosen=twin(inst)
    sp=plan_fn(ext,ids,packs,streams,weights[key[0]],key[0],key,chosen,cfg)
   if sp is not None:
    st['plans'][key]=dict(sp,ext=ext,family=family,inst=chosen,depth=depth)
 return st
def dd_decodediet_cps_launch(sp,x,out,n,policy=0,query=0):
 fn=dd_decodediet_dd_cap2_b_cpssm_launch_raw
 return fn(sp['ext'],sp['inst_id'],sp,x,out,n,sp['cfg'],query+policy*100)
def dd_prepare_decodediet(weights)->dict:
 routes=dd_DECODEDIET_ROUTES
 state={'routes':frozenset(routes)}
 if not routes:
  return state
 if any((m==16 and layer in('pooler','unpooler')for layer,m in routes)):
  layers=tuple((layer for layer,m in routes if m==16 and layer in('pooler','unpooler')))
  state['cps']=dd_decodediet_prepare_cps(weights,layers=layers,buckets=(2,))
 return state
rt__CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void routertail_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }

template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void routertail_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if(tid<NI) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));
  }

  if(rank<P && tid<OWN) {
    routertail_wait(rb,0);
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }

}

namespace {  // internal linkage: no GNU_UNIQUE static shared with another build of this module in one process
template<int MT,int S,int WK>
int routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=routertail_small_kernel<MT,S,WK>;
  constexpr int bytes=(S*1/4+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
}  // namespace
int routertail_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return routertail_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return routertail_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return routertail_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}

'''
rt__CPP='#include <stdint.h>\n#include <pybind11/pybind11.h>\nint routertail_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\n'
def rt__pack(w,s=16,wk=8):
 import torch
 hi=w.to(torch.bfloat16)
 lo=(w-hi.float()).to(torch.bfloat16)
 def units(v):
  v=v.view(16,2,8,128,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(16,128,32,4,8)
  return v.permute(0,1,3,2,4)
 data=torch.cat([units(hi),units(lo)],dim=2).contiguous()
 ku=128//s//wk
 return data.view(16,s,wk,ku,8,32,8).permute(3,1,0,2,4,5,6).contiguous()
def rt_prepare_routertail_candidates(weights)->dict:
 import torch
 from torch.utils.cpp_extension import load_inline
 w=weights.get('router')
 if w is None or tuple(w.shape)!=(256,8192)or w.dtype!=torch.float32 or(not w.is_cuda):
  return{'enabled':False}
 if torch.cuda.get_device_capability(w.device)!=(9,0):
  return{'enabled':False}
 name='routertail_'+hashlib.sha256(rt__CUDA.encode()).hexdigest()[:12]
 ext=load_inline(name,rt__CPP,cuda_sources=rt__CUDA,functions=['routertail_small'],extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a'],no_implicit_headers=True,with_pytorch_error_handling=False)
 st={'enabled':True,'ext':ext,'weight':w.contiguous(),'packed':rt__pack(w)}
 for m in(8,16,17):
  x=torch.zeros((m,8192),device=w.device,dtype=torch.bfloat16)
  rt_run_routertail_candidate(x,st)
 torch.cuda.synchronize(w.device)
 return st
def rt_run_routertail_candidate(x,st):
 import torch
 if not st.get('enabled')or x.ndim!=2 or x.shape[1]!=8192 or(not 2<=len(x)<=32):
  return None
 if x.dtype!=torch.bfloat16 or not x.is_cuda or x.device!=st['weight'].device:
  return None
 if not x.is_contiguous()or x.data_ptr()%16:
  return None
 out=torch.empty((len(x),256),device=x.device,dtype=torch.float32)
 rc=st['ext'].routertail_small(st['packed'].data_ptr(),x.data_ptr(),out.data_ptr(),len(x),16,8,torch.cuda.current_stream().cuda_stream,0)
 if rc:
  raise RuntimeError(f'routertail launch failed: {rc}')
 return out
BUNDLE_QKV_CUDA = SMALL_M_CUDA.source({'smtrace*': 'qc8b', 'smtrace_dec': 'qc8b_dec_old'},
 r'''// qkv_gate m = 8 bundle (ESHR escape mode, no tie; instance 1 DIAG 131584): instance 1 (qkv m 8) runs the OPT form
// (qc8b_gemv_opt / _launch_opt_t, OPT 9 = DM decode + full unroll, __launch_bounds__(128, 5)); instance 0 (CM 0:
// the qkv m 4 nearby alias) runs qc8b_gemv and its launcher.
#define DC2_DECODE 5

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMD __device__ __forceinline__

''',
 'ldw',
 'ldx',
 'lde',
 'prmt',
 'mma',
 'dec',
 r'''

SMD void qc8b_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  a[0] = qc8b_prmt(L0, C, 0x5140u);
  a[1] = qc8b_prmt(L0, C, 0x7362u);
  a[2] = qc8b_prmt(L1, hi, 0x5140u);
  a[3] = qc8b_prmt(L1, hi, 0x7362u);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    a[q] = (a[q] & 0x87ff87ffu) + T0;
  }
}

// DM decode of one k16 step (decode 5 image): the high byte of each weight is (code byte & 0x87) + base, and no byte sum
// carries (code byte & 0x87 <= 0x87, base <= 120), so masking and biasing the code word bytewise before the PRMTs gives the
// same bits as masking and biasing the PRMT outputs. B4 = base * 0x01010101 = T0 | T0 >> 8 for T0 = base << 8 | base << 24.
SMD void qc8b_dec_dm(uint32_t L0, uint32_t L1, uint32_t C, uint32_t B4, uint32_t* a) {
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  const uint32_t cl = (C & 0x87878787u) | B4;   // base' % 8 == 0: OR = ADD, one LOP3
  const uint32_t ch = (hi & 0x87878787u) | B4;
  a[0] = qc8b_prmt(L0, cl, 0x5140u);
  a[1] = qc8b_prmt(L0, cl, 0x7362u);
  a[2] = qc8b_prmt(L1, ch, 0x5140u);
  a[3] = qc8b_prmt(L1, ch, 0x7362u);
}

__device__ __noinline__ void qc8b_never(void* p) { asm volatile("trap;"); }

''',
 'order_point',
 r'''SMD uint32_t qc8b_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t qc8b_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

''',
 'mapa',
 'mbar_init',
 'mbar_expect',
 r'''SMD void qc8b_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void qc8b_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void qc8b_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

''',
 'st_async4',
 'mbar_try',
 r'''SMD uint64_t qc8b_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

''',
 'wait_bar',
 r'''SMD void qc8b_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

''',
 'shfl_xor4',
 r'''SMD void qc8b_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void qc8b_store(float* p, float v) { *p = v; }

''',
 'SmFmt',
 r'''template <int FMT>
SMD void qc8b_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
#pragma unroll
  for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
    const int4* u = w + 3 * h;
    const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
    qc8b_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
    qc8b_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
    qc8b_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
    qc8b_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
  }
}

// OPT 1 (FMT 1 only): the DM form of the same decode, same register order.
SMD void qc8b_decode_dm(const int4 (&w)[3], uint32_t (&A)[16], uint32_t B4) {
  qc8b_dec_dm(w[0].x, w[0].y, w[2].x, B4, A + 0);
  qc8b_dec_dm(w[0].z, w[0].w, w[2].y, B4, A + 4);
  qc8b_dec_dm(w[1].x, w[1].y, w[2].z, B4, A + 8);
  qc8b_dec_dm(w[1].z, w[1].w, w[2].w, B4, A + 12);
}

''',
 'patch',
 'reduce',
 r'''// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) qc8b_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 5 || RED == 6) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = qc8b_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = qc8b_rank();
      if (RED >= 5 || rank == 0) {
        if (tid == 0) qc8b_mbar_init(bar, 1);
        __syncthreads();
        if (tid == 0) {
          const int parts = (RED == 2 || RED == 5) ? (S-1)*NW : (S-1)*WR;
          qc8b_mbar_expect(bar, parts * RT * TV * 128u / (RED >= 5 ? S : 1));
          qc8b_fence_init();
        }
      }
      qc8b_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = qc8b_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = qc8b_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = qc8b_ldx(xp);
          xv[slot][n][1] = qc8b_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    qc8b_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) qc8b_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
        if (si + ST < KU) load(s, si + ST);
        qc8b_order_point(m, outp);
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) qc8b_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              qc8b_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      }
    }

    float r[RT][MT][4];
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];

    const int RB = WR * RT * 16;
    const int row0 = blockIdx.x * RB;
    if constexpr (!NORED) {
      // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
      auto emit_full = [&](int idx, float4 v) {
        const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
          const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
        }
      };
      auto emit_compact = [&](int idx, float4 v) {
        const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = 2 * t + (c & 1);
          const int row = row0 + tile * 16 + g + 8 * (c >> 1);
          if (tok < m) qc8b_store(out + (size_t)tok * N + row, vv[c]);
        }
      };

      const int NI = WR * RT * TV * 8, OWN = NI / S;
      float4* recv = reinterpret_cast<float4*>(smem);
      const int t = lane & 3, g = lane >> 2;
      qc8b_cl_wait();
      auto push = [&](int idx, int part, float4 v) {
        const int owner = idx / OWN, local = idx % OWN;
        float4* dst = recv + (size_t)part * OWN + local;
        if (rank == owner) *dst = v;
        else qc8b_st_async4(qc8b_mapa(qc8b_smem_u32(dst), owner), v, qc8b_mapa(bar, owner));
      };
      if (t < TV) {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const int idx = ((wr * RT + j) * TV + t) * 8 + g;
          push(idx, rank * WK + wk, make_float4(r[j][0][0],r[j][0][1],r[j][0][2],r[j][0][3]));
        }
      }
      __syncthreads();
      qc8b_wait_bar(bar);
      qc8b_reduce(recv, OWN, S * (RED == 5 ? WK : 1), OWN, tid, nt,
                [&](int idx, float4 v) {emit_compact(rank * OWN + idx, v);});
    }
  }
}

''',
 'smem_optin',
 r'''// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
static int qc8b_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = qc8b_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 5) sm = (size_t)NW * RT * TV * 128;
    else if (RED == 6) sm = (size_t)(1 + WK) * WR * RT * TV * 128;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = qc8b_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}


// ESHR (DIAG 131072, with NOESC 512): ESH without shared memory. Lane (g, d) loads its warp's record
// words for slots d and d + 4 (u32: 1 << 31 | k_local << 22 | row << 18 | w_img bits; empty = 0) at kernel start, ahead
// of the first __syncthreads, tied into every decode's base (& (T0 >> 31), zero at run time) so its wait sits at unit
// 0's decode; then x[token g][k] of both slots by two 2-byte loads, tied into the last unit's decode so ptxas issues
// them inside the stream. After the K loop the warp's escapes are one virtual m16n8k16 step into its own accumulator
// (slot d = column 2d, slot d + 4 = column 2d + 8): acc += (-w_dec) B, then acc += w_img B (exact on one-hot columns).
SMD uint2 qc8b_ld64r(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

SMD uint32_t qc8b_ld16r(const __nv_bfloat16* p) {
  unsigned short v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

SMD uint32_t qc8b_eshr_a(uint32_t u, uint32_t g, uint32_t hi, uint32_t b8, bool cancel) {
  const bool mine = (u >> 31) && ((u >> 18) & 7u) == g && ((u >> 21) & 1u) == hi;
  const uint32_t wt = u & 0xFFFFu, wd = (wt & 0x80FFu) | b8;
  return mine ? (cancel ? wd ^ 0x8000u : wt) : 0u;
}

// HINTWAIT: the owner's try_wait carries a 1 ms suspend-time hint; the bounded trap reads
// globaltimer only every 64th miss.
SMD bool qc8b_mbar_try_h(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0, %2;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar), "r"(1000000u) : "memory");
  return ok != 0;
}

SMD void qc8b_wait_bar_h(uint32_t bar) {
  if (qc8b_mbar_try_h(bar)) return;
  const uint64_t t0 = qc8b_gtime();
  for (uint32_t n = 1;; ++n) {
    if (qc8b_mbar_try_h(bar)) return;
    if ((n & 63u) == 0u && qc8b_gtime() - t0 > 20000000ull) __trap();
  }
}

// The OPT form of the kernel and its launcher, used by instance 1 only (qc8b_gemv above is the code of instance 0).
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS,
          int OPT>
__global__ void __launch_bounds__(NTMAX, NTMAX == 128 ? 5 : 1) qc8b_gemv_opt(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool ESHR = DIAG & 131072;   // escapes as one HMMA step from registers (needs NOESC)
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 5 || RED == 6) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    uint2 er = make_uint2(0u, 0u);
    if constexpr (ESHR) er = qc8b_ld64r(reinterpret_cast<const uint2*>(esc) + (size_t)gw * 4 + (lane & 3));
    const uint32_t bar = qc8b_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = qc8b_rank();
      if (RED >= 5 || rank == 0) {
        if (tid == 0) qc8b_mbar_init(bar, 1);   // no CTA barrier: tid 0 inits, expects and fences before its
                                                 // own cluster arrive; no thread touches bar before the
                                                 // cluster wait that follows every arrive
        if (tid == 0) {
          const int parts = (RED == 5) ? S * NW : (RED == 2) ? (S-1)*NW : (S-1)*WR;   // RED 5: own parts by st.async too
          qc8b_mbar_expect(bar, parts * RT * TV * 128u / (RED >= 5 ? S : 1));
          qc8b_fence_init();
        }
      }
      qc8b_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = qc8b_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = qc8b_ldx(xp);
          xv[slot][n][1] = qc8b_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    qc8b_order_point(m, outp);
    const uint32_t B4 = T0 | (T0 >> 8);
    uint32_t ex0 = 0u, ex1 = 0u;
    if constexpr (ESHR) {
      const __nv_bfloat16* xg = x + (size_t)(lane >> 2) * K + (size_t)c0 * 64;
      ex0 = qc8b_ld16r(xg + ((er.x >> 22) & 511u));
      ex1 = qc8b_ld16r(xg + ((er.y >> 22) & 511u));
    }
    const uint32_t B4X = B4 ^ ((ex0 ^ ex1) & (T0 >> 31));   // OPT 1: base in every byte (decode 5 table T0 = base << 8 | base << 24)

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;

    // One iteration of the K loop: ST stages from stage i. OPT 8 unrolls all KU / ST iterations (compile-time KU),
    // so the register ring needs no copies at the back edge and every stage address is an immediate offset.
    auto kiter = [&](const int i) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          qc8b_decode_dm(w[s][j], A[j], (ESHR && si == KU - 1) ? B4X : B4);
        }
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
        if (si + ST < KU) load(s, si + ST);
        qc8b_order_point(m, outp);
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              qc8b_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      }
    };
#pragma unroll
    for (int i = 0; i < CKU; i += ST) kiter(i);
    if constexpr (ESHR) {
      const uint32_t g = (uint32_t)lane >> 2, b8 = T0 & 0xFF00u;
      uint32_t a[4];
      a[0] = qc8b_eshr_a(er.x, g, 0, b8, true); a[1] = qc8b_eshr_a(er.x, g, 1, b8, true);
      a[2] = qc8b_eshr_a(er.y, g, 0, b8, true); a[3] = qc8b_eshr_a(er.y, g, 1, b8, true);
      qc8b_mma(acc[0][0][0], a, ex0, ex1);
      a[0] = qc8b_eshr_a(er.x, g, 0, b8, false); a[1] = qc8b_eshr_a(er.x, g, 1, b8, false);
      a[2] = qc8b_eshr_a(er.y, g, 0, b8, false); a[3] = qc8b_eshr_a(er.y, g, 1, b8, false);
      qc8b_mma(acc[0][0][0], a, ex0, ex1);
    }

    float r[RT][MT][4];
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          r[j][n][c] = (HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c]) *
                       ((OPT & 1) ? __uint_as_float(U0) : 1.f);   // OPT 1: W decodes x 2^(2d), U0 = 2^-2d

    const int RB = WR * RT * 16;
    const int row0 = blockIdx.x * RB;
    if constexpr (!NORED) {
      // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
      auto emit_full = [&](int idx, float4 v) {
        const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
          const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
        }
      };
      auto emit_compact = [&](int idx, float4 v) {
        const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = 2 * t + (c & 1);
          const int row = row0 + tile * 16 + g + 8 * (c >> 1);
          if (tok < m) qc8b_store(out + (size_t)tok * N + row, vv[c]);
        }
      };

      const int NI = WR * RT * TV * 8, OWN = NI / S;
      float4* recv = reinterpret_cast<float4*>(smem);
      const int t = lane & 3, g = lane >> 2;
      qc8b_cl_wait();
      auto push = [&](int idx, int part, float4 v) {
        const int owner = idx / OWN, local = idx % OWN;
        float4* dst = recv + (size_t)part * OWN + local;
        qc8b_st_async4(qc8b_mapa(qc8b_smem_u32(dst), owner), v, qc8b_mapa(bar, owner));
      };
      if (t < TV) {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const int idx = ((wr * RT + j) * TV + t) * 8 + g;
          push(idx, rank * WK + wk, make_float4(r[j][0][0],r[j][0][1],r[j][0][2],r[j][0][3]));
        }
      }
      if (RED == 5) {
        if (warp != 0) return;   // only warp 0 reduces (tid < OWN); the own parts came by st.async
      }
      qc8b_wait_bar_h(bar);
      qc8b_reduce(recv, OWN, S * (RED == 5 ? WK : 1), OWN, tid, nt,
                [&](int idx, float4 v) {emit_compact(rank * OWN + idx, v);});
    }
  }
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS,
          int OPT>
static int qc8b_launch_opt_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = qc8b_gemv_opt<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  if (OPT & 1) {   // DM decode needs the decode 5 table: T0 = base << 8 | base << 24, base <= 120, T1 = 0
    const int64_t b = (t01 >> 8) & 0xff;
    if (t01 != ((b << 8) | (b << 24)) || b > 120 || (b & 7)) return -13;   // OR decode needs base % 8 == 0
    if (!(uint32_t)(u01 & 0xffffffff)) return -13;   // and the 2^-2d scale in U0
  }
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 5) sm = (size_t)NW * RT * TV * 128;
    else if (RED == 6) sm = (size_t)(1 + WK) * WR * RT * TV * 128;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = qc8b_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(2);
    lc.numAttrs = 2;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int qc8b_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
    case 0: return qc8b_launch_t<1, 1, 1, 2, 5, 0, 256, 0, 2304, 8192, 1, 4, 8, 4>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    case 1: return qc8b_launch_opt_t<1, 1, 1, 2, 5, 131584, 128, 8, 2304, 8192, 1, 4, 8, 4, 9>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    default: return -99;
  }
}
''')
dd_DECODEDIET_ROUTES=(('pooler',16),('unpooler',16))
b2o_OLAYER_CUDA = OLAYER_FAMILY_CUDA.source({'ol*': 'r3_o32_o_direct_a_ol'},
 r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t r3_o32_o_direct_a_ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void r3_o32_o_direct_a_ol_wait(uint32_t b,int ph) {

  asm volatile("{ .reg .pred ready, expired; .reg .b64 start, now, elapsed;\n"
    "mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\n"
    "mov.u64 start, %%globaltimer;\n"
    "WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\n"
    "mov.u64 now, %%globaltimer; sub.u64 elapsed,now,start;\n"
    "setp.gt.u64 expired,elapsed,20000000; @expired trap; bra WAIT;\n"
    "DONE: }" :: "r"(b), "r"(ph) : "memory");

}
OD uint64_t r3_o32_o_direct_a_ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
''',
 'tma',
 r'''template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void r3_o32_o_direct_a_ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2, SB=(64+T)*BK*2, IT=1024/BK;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=r3_o32_o_direct_a_ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    r3_o32_o_direct_a_ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  float a[BN/2];
  #pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
  #pragma unroll 1
  for(int i=0;i<IT;i++) {
    int s=i%ST;
    r3_o32_o_direct_a_ol_wait(full+s*8,(i/ST)&1);
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for(int kk=0;kk<BK/16;kk++) {
      uint64_t aw=r3_o32_o_direct_a_ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
      uint64_t ax=r3_o32_o_direct_a_ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
      @@CALL@@
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    int done=i-((PIPE&1)?1:0);
    if(done>=0 && done+ST<IT && tid%128==0) {
      load(done+ST);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  #pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
  int row=(tid%128/32)*16+(tid%32)/4;
  int col=2*(tid%4);
  #pragma unroll
  for(int j=0;j<BN/8;j++) {
    #pragma unroll
    for(int h=0;h<2;h++) {
      int token=mt*T+(tid/128)*BN+col+8*j;
      if(token<m) out[(long)token*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h]);
      if(token+1<m) out[(long)(token+1)*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h+1]);
    }
  }

}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
''',
 'map',
 'launch_t',
 'launch')
b2o_OLAYER_CPP='#include <pybind11/pybind11.h>\n#include <stdint.h>\nint r3_o32_o_direct_a_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
def b2o_olayer_source(configs)->str:
 ns=sorted({c[0]for c in configs})
 functions=[]
 for n in ns:
  regs=','.join((f'%{i}'for i in range(n//2)))
  outs=','.join((f'"+f"(a[{i}])'for i in range(n//2)))
  functions.append(f'OD void r3_o32_o_direct_a_ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
 cases='\n'.join((f"case {i}: return r3_o32_o_direct_a_ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);"for i,c in enumerate(configs)))
 calls='\n'.join((f'if constexpr(BN=={n}) r3_o32_o_direct_a_ol_mma{n}(a,aw,ax);'for n in ns))
 return b2o_OLAYER_CUDA.replace('@@MMA@@','\n'.join(functions)).replace('@@CASES@@',cases).replace('@@CALL@@',calls)
def b2o_build_olayer(configs):
 for cfg in configs:
  bn,bk,st,pipe,pack,hint,*groups=cfg
  tw=groups[0]if groups else 1
  if bn<16 or bn>256 or bn%8 or(bk not in(64,128,256))or(st<1)or(st*((64+bn*tw)*bk*2+16)>227000)or(pipe not in(0,1,2,3))or(pipe&1 and st<2)or(pack not in(0,1,2))or(hint not in(0,1))or(tw not in(1,2))or(bn*tw>256)or(tw>1 and(not pipe&2)):
   raise ValueError(f'unsupported olayer configuration: {cfg}')
 source=b2o_olayer_source(configs)
 name='olayer_'+hashlib.sha256(source.encode()).hexdigest()[:12]
 return load_inline(name,b2o_OLAYER_CPP,cuda_sources=source,functions=['r3_o32_o_direct_a_ol_launch'],extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],no_implicit_headers=True,with_pytorch_error_handling=False)
V18S_CUDA_TEMPLATE = SMALL_M_CUDA.source({'smtrace*': 'v18s', 'SMD': 'SM3D'},
 r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SM3D __device__ __forceinline__

''',
 'ldw',
 'ldx',
 'lde',
 'prmt',
 'mma',
 'dec',
 r'''// C11 (FMT 5) loads: the code and sign words of one unit.
SM3D uint2 v18s_ldw2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

SM3D uint32_t v18s_ldw1(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// C11: this lane's repair word R1:R0 of its next unit, popped from its queue q2:q1:q0 (LSB first): a 2-bit count n,
// then n 5-bit fields f, field f setting bit 2 f; the queue then drops 2 + 5 n bits.
SM3D void v18s_c11pop(uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& R0, uint32_t& R1) {
  const uint32_t n = q0 & 3u;
  const uint64_t r = ((uint64_t)((n + 3u) >> 2) << ((q0 >> 1) & 62u)) | ((uint64_t)((n + 2u) >> 2) << ((q0 >> 6) & 62u)) |
                     ((uint64_t)((n + 1u) >> 2) << ((q0 >> 11) & 62u));
  R0 = (uint32_t)r;
  R1 = (uint32_t)(r >> 32);
  const uint32_t s = 2u + 5u * n;
  q0 = __funnelshift_r(q0, q1, s);
  q1 = __funnelshift_r(q1, q2, s);
  q2 >>= s;
}

// C11: 8 weights of one k16 step. CM: 2-bit codes in bits 0-1 of each nibble plus the repair flag in bit 2; SL / SH:
// signs of values 0-3 / 4-7 at bits 7, 15, 23, 31. T0 / T1: this lane's tables (default exponent per code / the other).
SM3D void v18s_dec11(uint32_t L0, uint32_t L1, uint32_t CM, uint32_t SL, uint32_t SH, uint32_t T0, uint32_t T1,
                    uint32_t* a) {
  const uint32_t hl = v18s_prmt(T0, T1, CM) | (SL & 0x80808080u);
  const uint32_t hh = v18s_prmt(T0, T1, CM >> 16) | (SH & 0x80808080u);
  a[0] = v18s_prmt(L0, hl, 0x5140u);
  a[1] = v18s_prmt(L0, hl, 0x7362u);
  a[2] = v18s_prmt(L1, hh, 0x5140u);
  a[3] = v18s_prmt(L1, hh, 0x7362u);
}

__device__ __noinline__ void v18s_never(void* p) { asm volatile("trap;"); }

''',
 'order_point',
 r'''SM3D uint32_t v18s_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SM3D uint32_t v18s_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

''',
 'mapa',
 'mbar_init',
 'mbar_expect',
 r'''SM3D void v18s_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SM3D void v18s_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SM3D void v18s_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

''',
 'st_async4',
 'mbar_try',
 r'''SM3D uint64_t v18s_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a wrong result instead of a hang.
SM3D void v18s_wait_bar(uint32_t bar) {
  if (v18s_mbar_try(bar)) return;
  const uint64_t t0 = v18s_gtime();
  while (!v18s_mbar_try(bar))
    if (v18s_gtime() - t0 > 20000000ull) __trap();
}

SM3D void v18s_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

''',
 'shfl_xor4',
 r'''SM3D void v18s_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SM3D void v18s_store(float* p, float v) { *p = v; }

template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };
template <> struct Sm3Fmt<5> { static constexpr int NL = 3, NA = 1; };   // C11: low bytes x2, codes + signs

template <int FMT>
SM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1, uint32_t R0 = 0u, uint32_t R1 = 0u) {
  if constexpr (FMT == 5) {
    // C11: w[0] / w[1] low bytes, w[2] = {W0, W1, S}; R1:R0 = this lane's repair word of the unit. Selector of group 0
    // (2): code bits of W0 (W1) | repair bits 4 j + 2; group 1 (3): (W >> 2) code bits | repair bits, the repair of
    // value j sitting at bit 4 j + 4 (value 7 at bit 0, brought in by the funnel shift).
    const uint32_t W0 = (uint32_t)w[2].x, W1 = (uint32_t)w[2].y, S = (uint32_t)w[2].z, t1 = T1 - T0;
    v18s_dec11(w[0].x, w[0].y, (W0 & 0x33333333u) | (R0 & 0xCCCCCCCCu), S, S << 1, T0, t1, A + 0);
    v18s_dec11(w[0].z, w[0].w, __funnelshift_r((W0 & 0xCCCCCCCCu) | (R0 & 0x33333333u), R0, 2), S << 2, S << 3, T0, t1,
              A + 4);
    v18s_dec11(w[1].x, w[1].y, (W1 & 0x33333333u) | (R1 & 0xCCCCCCCCu), S << 4, S << 5, T0, t1, A + 8);
    v18s_dec11(w[1].z, w[1].w, __funnelshift_r((W1 & 0xCCCCCCCCu) | (R1 & 0x33333333u), R1, 2), S << 6, S << 7, T0, t1,
              A + 12);
  } else if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      v18s_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      v18s_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      v18s_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      v18s_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

''',
 'patch',
 'reduce',
 r'''// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) v18s_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3 || FMT == 5;   // FMT 5 keeps the escape queue
  constexpr bool HILO = FMT == 2 || FMT == 3;
  constexpr bool NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  // M8 consumer: the idx16 o M8 C12 instance loads unit 1's x halves with unit 0's (x stays
  // loaded at use, after the unit's W lands); every other instance, the BF16 twins included, is unchanged.
  constexpr bool XE = FMT == 1 && MT == 1 && RT == 1 && ST == 2 && RED == 0 && DIAG == 0 && CM == 0 && CN == 8192 &&
                      CK == 1024 && CWR == 1 && CWK == 8 && CKU == 2 && CS == 1 && OPT == 6;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = v18s_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {

    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);

    }

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    // C11 (FMT 5): 1408 B units; low-byte planes through int4 lanes, word planes through u32 lanes.
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(wp);
    const int4* wq5 = reinterpret_cast<const int4*>(wb + (size_t)gw * RT * 1408) + lane;
    const uint32_t* wc5 = reinterpret_cast<const uint32_t*>(wb + (size_t)gw * RT * 1408 + 1024) + lane;
    const size_t sstride5 = (size_t)G * RT * 88;   // int4 per stage; the u32 stride is 4x
    uint32_t c11_q0 = 0u, c11_q1 = 0u, c11_q2 = 0u, c11_r0 = 0u, c11_r1 = 0u;
    if constexpr (FMT == 5) {   // this lane's 96-bit repair queue, issued before the first units' loads
      const unsigned char* mb = wb + (size_t)G * KU * RT * 1408 + (size_t)gw * 384;
      const uint2 q01 = v18s_ldw2(reinterpret_cast<const uint2*>(mb) + lane);
      c11_q0 = q01.x;
      c11_q1 = q01.y;
      c11_q2 = v18s_ldw1(reinterpret_cast<const uint32_t*>(mb + 256) + lane);
    }
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
      if constexpr (FMT == 5) {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const int4* uq = wq5 + (size_t)s * sstride5 + j * 88;
          const uint32_t* uc = wc5 + (size_t)s * sstride5 * 4 + j * 352;
          w[slot][j][0] = v18s_ldw(uq);
          w[slot][j][1] = v18s_ldw(uq + 32);
          w[slot][j][2] = make_int4((int)v18s_ldw1(uc), (int)v18s_ldw1(uc + 32), (int)v18s_ldw1(uc + 64), 0);
        }
      } else {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);

    if constexpr (FMT == 5) {
      // C11 prologue: this lane's decode table T0 (default third bit per code, queue bits 92-95; T1 stays the image's
      // 2 T0 + 4, the lane's is T1 - T0) and unit 0's repair word. Units decode in order (RT 1, ST 1).
      static_assert(RT == 1 && ST == 1 && RED == 0 && !HILO && (DIAG & 28) == 0, "C11: RT 1, ST 1, RED 0, one matrix");
      T0 += ((c11_q2 >> 28) * 0x00810204u) & 0x04040404u;
      v18s_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);
    }
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        uint32_t b[MT][8];
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          if constexpr (XE) {   // unit 1's x halves load with unit 0's, into the unused xv slots
            if (s == 0) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              xv[0][n][0] = v18s_ldx(xp);
              xv[0][n][1] = v18s_ldx(xp + 8);
              xv[1][n][0] = v18s_ldx(xp + 64);
              xv[1][n][1] = v18s_ldx(xp + 72);
            }
            b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
            b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
          } else if constexpr (OPT & 2) {
            const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
            uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);
            b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
            b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
          }
        }
        uint32_t A[RT][NA * 16];
#pragma unroll
        for (int j = 0; j < RT; ++j) v18s_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1, c11_r0, c11_r1);
        if (si + ST < KU) load(s, si + ST);
        if constexpr (C12) {
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            const uint32_t useq = (uint32_t)(si * RT + j);
            if ((nxt >> 18) == useq) {
              do {
                if (lane == (int)((nxt >> 13) & 31u)) v18s_patch<NA * 16>(A[j], nxt);
                ++ep;
                nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
              } while ((nxt >> 18) == useq);
            }
          }
        }
        if constexpr (FMT == 5) v18s_c11pop(c11_q0, c11_q1, c11_q2, c11_r0, c11_r1);   // C11: the next unit's repair word
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              v18s_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
      }
    }

    float r[RT][MT][4];
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];

    const int RB = WR * RT * 16;
    const int row0 = blockIdx.x * RB;
    if constexpr (!NORED) {
      // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
      auto emit_full = [&](int idx, float4 v) {
        const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
          const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
          if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);
        }
      };
      auto emit_compact = [&](int idx, float4 v) {
        const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = 2 * t + (c & 1);
          const int row = row0 + tile * 16 + g + 8 * (c >> 1);
        }
      };
      float4* part = reinterpret_cast<float4*>(smem);
      const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
          if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
          part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
              make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
      __syncthreads();
      v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
    }
  }
}

''',
 'smem_optin',
 r'''// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int v18s_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = v18s_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
''')
V18S_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""
V18S_SIGN_POS=(3,19,7,23,11,27,15,31)
V18S_ESC_CAP=32
def v18s_cuda_source(instances):
 cases=[]
 for i,inst in enumerate(instances):
  args=", ".join(str(v)for v in(inst+(0,)*(15-len(inst))))
  cases.append(f"    case {i}: return v18s_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01,"
   " stream, query);")
 return V18S_CUDA_TEMPLATE.replace("@@CASES@@","\n".join(cases))
def v18s_build(instances,name="v18s_gemv",extra_cuda="",extra_cpp="",extra_funcs=()):
 return load_inline(name,V18S_CPP+extra_cpp,cuda_sources=v18s_cuda_source(instances)+extra_cuda,
  functions=["v18s_launch",*extra_funcs],extra_cuda_cflags=["-O3","-lineinfo"],
  no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
def v18s_units(w):
 n,k=w.shape
 bits=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 v=bits.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7)
 return v.reshape(n//16,k//64,32,32)
def v18s_bf16_bytes(v):
 r,c=v.shape[:2]
 words=_to_i16(v.view(r,c,32,4,8).permute(0,1,3,2,4)).contiguous()
 return words.view(torch.uint8).view(r,c,2048)
def v18s_c12_bytes(v):
 r,c=v.shape[:2]
 dev=v.device
 lo=v&0xFF
 sign=v>>15
 eh=(v>>8)&0x7F
 hist=torch.bincount(eh.flatten(),minlength=128).cpu()
 window=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(window.argmax())
 d=eh-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 nib=(torch.arange(8,device=dev)*4).long()
 pos=torch.tensor(V18S_SIGN_POS,device=dev).long()
 code=((d.view(r,c,32,4,8).long()<<nib)+(sign.view(r,c,32,4,8).long()<<pos)).sum(-1)
 code=_to_i32(code).contiguous().view(torch.uint8).view(r,c,32,16)
 lo8=lo.to(torch.uint8)
 data=torch.stack([lo8[...,:16],lo8[...,16:],code],dim=2).reshape(r,c,1536).contiguous()
 er,ec,el,ev=(~inwin).nonzero().unbind(1)
 xor7=eh[er,ec,el,ev]^base
 return data,base,(er,ec,el,ev,xor7)
def v18s_c12_unpack(data,base,esc):
 r,c=data.shape[:2]
 dev=data.device
 p=data.view(r,c,3,32,16)
 lo=torch.cat([p[:,:,0],p[:,:,1]],dim=-1).to(torch.int32)
 code=p[:,:,2].contiguous().view(torch.int32).view(r,c,32,4).long()&0xFFFFFFFF
 nib=(torch.arange(8,device=dev)*4).long()
 pos=torch.tensor(V18S_SIGN_POS,device=dev).long()
 d=((code[...,None]>>nib)&7).reshape(r,c,32,32)
 sg=((code[...,None]>>pos)&1).reshape(r,c,32,32)
 val=((sg<<15)|((base+d)<<8)).to(torch.int32)|lo
 er,ec,el,ev,xor7=esc
 val[er,ec,el,ev]^=(xor7<<8).to(torch.int32)
 return val
def v18s_table(base):
 t0=base|(base+1)<<8|(base+2)<<16|(base+3)<<24
 t1=(base+4)|(base+5)<<8|(base+6)<<16|(base+7)<<24
 v=t0|t1<<32
 return v-2**64 if v>=2**63 else v
def v18s_pack_format(w,fmt):
 if fmt in(2,3):
  hi=w.to(torch.bfloat16)
  lo=(w-hi.float()).to(torch.bfloat16)
  mats=[v18s_units(hi),v18s_units(lo)]
 else:
  mats=[v18s_units(w)]
 if fmt in(0,2):
  data=torch.cat([v18s_bf16_bytes(v)for v in mats],dim=-1).contiguous()
  return{"data":data,"t01":0,"u01":0,"esc":None,"fmt":fmt}
 parts,tabs,escs=[],[],[]
 for h,v in enumerate(mats):
  data,base,esc=v18s_c12_bytes(v)
  if not torch.equal(v18s_c12_unpack(data,base,esc),v):
   return None
  parts.append(data)
  tabs.append(v18s_table(base))
  escs.append(esc+(torch.full_like(esc[0],h),))
 esc=tuple(torch.cat([e[i]for e in escs])for i in range(6))
 return{"data":torch.cat(parts,dim=-1).contiguous(),"t01":tabs[0],"u01":tabs[-1]if fmt==3 else 0,
  "esc":esc,"fmt":fmt,"n_esc":int(esc[0].numel())}
def v18s_stream(pk,rt,wr,wk,ku,s):
 data=pk["data"]
 R,C,B=data.shape
 geo=sm_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None:
  return None
 gx,nw,G=geo
 dev=data.device
 si=torch.arange(ku,device=dev).view(ku,1,1)
 gw=torch.arange(G,device=dev).view(1,G,1)
 j=torch.arange(rt,device=dev).view(1,1,rt)
 cta,warp=gw//nw,gw%nw
 by,bx=cta//gx,cta%gx
 wri,wki=warp%wr,warp//wr
 tile=(bx*wr+wri)*rt+j
 chunk=(by*wk+wki)*ku+si
 idx=(tile*C+chunk).reshape(-1)
 wp=data.view(R*C,B)[idx].contiguous().view(-1)
 esc=torch.full((G,V18S_ESC_CAP),-1,dtype=torch.int32,device=dev)
 if pk["esc"]is not None and pk["esc"][0].numel():
  er,ec,el,ev,x7,half=pk["esc"]
  bx_e,rem=er//(wr*rt),er%(wr*rt)
  wr_e,j_e=rem//rt,rem%rt
  by_e,rem2=ec//(wk*ku),ec%(wk*ku)
  wk_e,s_e=rem2//ku,rem2%ku
  g_e=(by_e*gx+bx_e)*nw+wk_e*wr+wr_e
  seq=s_e*rt+j_e
  if int(seq.max())>=(1<<14)-1:
   return None
  counts=torch.bincount(g_e,minlength=G)
  if int(counts.max())>V18S_ESC_CAP:
   return None
  order=torch.argsort(g_e*(1<<14)+seq)
  g_s,seq_s=g_e[order],seq[order]
  rank=torch.arange(len(g_s),device=dev)-torch.searchsorted(g_s,g_s)
  reg=ev[order]//2+16*half[order]
  entry=(seq_s.long()<<18)|(el[order].long()<<13)|(reg.long()<<8)|((ev[order]%2).long()<<7)|x7[order].long()
  esc[g_s,rank]=_to_i32(entry)
 return{"wp":wp,"esc":esc,"t01":pk["t01"],"u01":pk["u01"],"fmt":pk["fmt"],"max_esc":int((esc!=-1).sum(1).max())}
def v18s_launch_raw(ext,inst_id,sp,x,out,n,cfg,query=0):
 wr,wk,ku,s=cfg
 m,k=x.shape
 return ext.v18s_launch(inst_id,sp["wp"].data_ptr(),x.data_ptr(),out.data_ptr(),sp["esc"].data_ptr(),m,n,k,
  wr,wk,ku,s,sp["t01"],sp["u01"],torch.cuda.current_stream().cuda_stream,query)
def v18s_rows(layer,m,n_full):
 return 1024 if layer=="unpooler"and m<=8 else n_full
def v18s_plan(ext,inst_id,packs,streams,w,layer,key,inst,cfg):
 m_hi=key[2]if key[1]=="m"else 8*inst[1]
 rows=v18s_rows(layer,m_hi,w.shape[0])
 fmt=inst[0]
 pkey=(layer,rows,fmt)
 if pkey not in packs:
  packs[pkey]=v18s_pack_format(w[:rows].contiguous(),fmt)
 if packs[pkey]is None:
  return None
 skey=pkey+(inst[2],)+tuple(cfg)
 if skey not in streams:
  streams[skey]=v18s_stream(packs[pkey],inst[2],*cfg)
 sp=streams[skey]
 if sp is None:
  return None
 vkey=("verified",inst)+skey
 if vkey not in streams:
  w_rows=w[:rows].contiguous()
  lo=1 if inst[1]==1 else 4*inst[1]+1
  fixed_m=inst[7]if len(inst)>7 else 0
  ms=[fixed_m]if fixed_m else sorted({lo,(lo+8*inst[1])//2,8*inst[1]})
  streams[vkey]=_gemv_verify_onehot(v18s_launch_raw,ext,inst_id[inst],sp,_gemv_exact(w_rows,fmt),cfg,fixed_m or 8*inst[1])and _gemv_verify_random(v18s_launch_raw,ext,inst_id[inst],sp,w_rows,cfg,ms)
 if not streams[vkey]:
  return None
 return dict(sp,inst_id=inst_id[inst],cfg=cfg,rows=rows)
V18_SMALL={('pooler',1):((1,1,1,1,0,0,1024,0,4096,8192,2,16,8,1,6),(2,16,8,1)),
 ('o',8):((1,1,1,2,0,0,256,0,8192,1024,1,8,2,1,6),(1,8,2,1)),}
import triton
import triton.language as tl
_V51_RAW_TICKET=65536
@triton.jit
def _win_gemv(X,W,Y,N:tl.constexpr,K:tl.constexpr,SX:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,):
 rows=tl.program_id(0)*BN+tl.arange(0,BN)
 rk=tl.arange(0,BK)
 acc=tl.zeros((BN,BK),tl.float32)
 for block in range(tl.cdiv(K,BK)):
  kk=block*BK+rk
  x=tl.load(X+kk*SX,kk<K,0,cache_modifier=".ca")
  w=tl.load(W+rows[:,None]*K+kk[None,:],(rows[:,None]<N)&(kk[None,:]<K),0,cache_modifier=".cg",)
  acc=tl.fma(w.to(tl.float32),x[None,:].to(tl.float32),acc)
 value=tl.sum(acc,axis=1)
 tl.store(Y+rows,value,rows<N)
@triton.jit
def _gemv(X,W,Y,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 ni=tl.program_id(0)*BN+tl.arange(0,BN)
 kk=tl.arange(0,BK)
 acc=tl.zeros((BN,BK),tl.float32)
 for start in range(K//BK):
  xv=tl.load(X+start*BK+kk).to(tl.float32)
  wv=tl.load(W+ni[:,None]*K+start*BK+kk[None,:],ni[:,None]<N,0).to(tl.float32)
  acc+=wv*xv[None,:]
 result=tl.sum(acc,axis=1)
 tl.store(Y+ni,result,ni<N)
@triton.jit
def _fused_mm(X,W,P,C,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,SXM:tl.constexpr,SXK:tl.constexpr,
 BN:tl.constexpr,BM:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr,ROUTER:tl.constexpr,):
 pid=tl.program_id(0)
 sid=tl.program_id(1)
 mt:tl.constexpr=tl.cdiv(M,BM)
 tile_n=pid//mt
 mi=(pid%mt)*BM+tl.arange(0,BM)
 steps:tl.constexpr=tl.cdiv(tl.cdiv(K,BK),SPLIT)
 kk=sid*(steps*BK)+tl.arange(0,BK)
 if ROUTER:
  wi=tile_n*(2*BN)+tl.arange(0,2*BN)
  acc=tl.zeros((2*BN,BM),tl.float32)
  for _ in range(steps):
   w=tl.load(W+wi[:,None]*K+kk[None,:],(wi[:,None]<2*N)&(kk[None,:]<K),0)
   x=tl.load(X+mi[:,None]*SXM+kk[None,:]*SXK,(mi[:,None]<M)&(kk[None,:]<K),0)
   acc=tl.dot(w,tl.trans(x),acc)
   kk+=BK
  value=tl.sum(tl.reshape(acc,(BN,2,BM)),axis=1)
 else:
  wi=tile_n*BN+tl.arange(0,BN)
  value=tl.zeros((BN,BM),tl.float32)
  for _ in range(steps):
   w=tl.load(W+wi[:,None]*K+kk[None,:],(wi[:,None]<N)&(kk[None,:]<K),0)
   x=tl.load(X+mi[:,None]*SXM+kk[None,:]*SXK,(mi[:,None]<M)&(kk[None,:]<K),0)
   value=tl.dot(w,tl.trans(x),value)
   kk+=BK
 ni=tile_n*BN+tl.arange(0,BN)
 mask=(ni[:,None]<N)&(mi[None,:]<M)
 off=mi[None,:]*N+ni[:,None]
 if SPLIT==1:
  tl.store(Y+off,value.to(Y.dtype.element_ty),mask)
 else:
  tl.store(P+sid*M*N+off,value,mask)
  tl.debug_barrier()
  ticket=tl.atomic_add(C+pid,1,sem="acq_rel",scope="gpu")
  if ticket==SPLIT-1:
   total=tl.zeros((BN,BM),tl.float32)
   for s in tl.static_range(SPLIT):
    total+=tl.load(P+s*M*N+off,mask,0.0,cache_modifier=".cg")
   tl.store(Y+off,total.to(Y.dtype.element_ty),mask)
   tl.atomic_xchg(C+pid,0,sem="relaxed",scope="gpu")
@triton.jit
def _tma_mm(w_desc,x_desc,P,C,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
 BN:tl.constexpr,BM:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr,FUSED:tl.constexpr,):
 pid=tl.program_id(0)
 sid=tl.program_id(1)
 mt:tl.constexpr=tl.cdiv(M,BM)
 tn=pid//mt
 mo=(pid%mt)*BM
 no=tn*BN
 steps:tl.constexpr=tl.cdiv(tl.cdiv(K,BK),SPLIT)
 k=sid*(steps*BK)
 acc=tl.zeros((BN,BM),tl.float32)
 for _ in range(steps):
  w=w_desc.load([no,k])
  x=x_desc.load([mo,k])
  acc=tl.dot(w,tl.trans(x),acc)
  k+=BK
 ni=no+tl.arange(0,BN)
 mi=mo+tl.arange(0,BM)
 mask=(ni[:,None]<N)&(mi[None,:]<M)
 off=mi[None,:]*N+ni[:,None]
 if SPLIT==1:
  tl.store(Y+off,acc.to(Y.dtype.element_ty),mask)
 elif FUSED:
  tl.store(P+sid*M*N+off,acc,mask)
  tl.debug_barrier()
  ticket=tl.atomic_add(C+pid,1,sem="acq_rel",scope="gpu")
  if ticket==SPLIT-1:
   total=tl.zeros((BN,BM),tl.float32)
   for s in tl.static_range(SPLIT):
    total+=tl.load(P+s*M*N+off,mask,0.0,cache_modifier=".cg")
   tl.store(Y+off,total.to(Y.dtype.element_ty),mask)
   tl.atomic_xchg(C+pid,0,sem="relaxed",scope="gpu")
 else:
  tl.store(P+sid*M*N+off,acc,mask)
@triton.jit
def _win_reduce(P,Y,MN:tl.constexpr,SPLIT:tl.constexpr,BLOCK:tl.constexpr,):
 idx=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
 s=tl.arange(0,SPLIT)
 value=tl.load(P+s[:,None]*MN+idx[None,:],idx[None,:]<MN,0)
 tl.store(Y+idx,tl.sum(value,axis=0),idx<MN)
_V51_RAW_ROUTES={("qkv_gate",1):("g",1,8192,8),("o",1):("g",8,1024,8),("pooler",1):("g",1,8192,8),
 ("unpooler",1):("e",1,1024,4),("router",1):("g",1,8192,8),("qkv_gate",8):("t",64,16,128,8,4,3),
 ("qkv_gate",16):("t",64,16,128,8,4,3),("qkv_gate",32):("t",64,32,128,8,4,3),("o",16):("tf",64,16,256,1,4,4),
 ("o",32):("tf",64,32,256,1,4,4),("pooler",8):("f",64,16,128,4,4,3),("pooler",16):("f",64,16,128,4,4,3),
 ("pooler",32):("t",64,32,128,4,4,3),("unpooler",8):("f",32,16,128,8,4,3),}
_V51_RAW_PORTS=(("unpooler",1),("router",1))
def _v51_idx(layer,m):
 return _V51_LAYERS.index(layer)+5*_V51_BATCHES.index(m)
def _v51_tf32_free():
 return(not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision()!="high")
def _v51_raw(x,weight,layer,n=None,router_split=None):
 rows=weight.shape[0]if n is None else int(n)
 w=weight if rows==weight.shape[0]else weight[:rows]
 if layer=="router":
  if x.shape[0]>8 and x.dtype==torch.bfloat16 and router_split is not None:
   hi_t,lo_t=router_split
   acc=torch.mm(x,hi_t[:,:rows],out_dtype=torch.float32)
   acc+=torch.mm(x,lo_t[:,:rows],out_dtype=torch.float32)
   return acc
  if _v51_tf32_free():
   return torch.mm(x.float(),w.t())
  return torch.mm(x.double(),w.double().t()).float()
 return _bf16_gemm_dispatch_impl(x,w,None)
def _v51_plain(x,m,k,layer):
 dtypes=(torch.bfloat16,torch.float32)if layer=="router"else(torch.bfloat16,)
 return(x.dim()==2 and x.shape[0]==m and x.shape[1]==k and x.is_cuda
  and x.dtype in dtypes and x.is_contiguous()and x.data_ptr()%16==0 and x.stride(0)%8==0)
def _v51_ticket_size(kind,cfg,m,n):
 if kind in("f","t","tf"):
  bn,bm,bk,split,warps,stages=cfg
  if split>1:
   return max(1,triton.cdiv(n,bn)*triton.cdiv(m,bm))
 return 1
def _v51_direct(layer,ws,router_split=None):
 def fn(x):
  return _v51_raw(x,ws,layer,router_split=router_split)
 return fn
def _v51_make(kind,cfg,layer,m,n,ws,ticket):
 k=ws.shape[1]
 dev=ws.device
 odt=torch.float32 if layer=="router"else torch.bfloat16
 if kind in("t","tf"):
  bn,bm,bk,split,warps,stages=cfg
  if kind=="tf"and split>1:
   raise ValueError("V51 raw: a fused TMA cell needs a ticket slice")
  from triton.tools.tensor_descriptor import TensorDescriptor
  wd=TensorDescriptor.from_tensor(ws,[bn,bk])
  fused=kind=="tf"
  grid=(triton.cdiv(n,bn)*triton.cdiv(m,bm),split)
  block=128 if m*n<16384 else 256
  reduce_grid=(triton.cdiv(m*n,block),)
  def fn(x):
   if not _v51_plain(x,m,k,layer):
    return _v51_raw(x,ws,layer)
   xd=TensorDescriptor.from_tensor(x,[bm,bk])
   out=torch.empty((m,n),device=dev,dtype=odt)
   part=torch.empty((split,m,n),device=dev,dtype=torch.float32)if split>1 else out
   _tma_mm[grid](wd,xd,part,ticket,out,m,n,k,bn,bm,bk,split,fused,num_warps=warps,num_stages=stages)
   if split>1 and not fused:
    _win_reduce[reduce_grid](part,out,m*n,split,block,num_warps=4)
   return out
  return fn
 if kind=="f":
  bn,bm,bk,split,warps,stages=cfg
  grid=(triton.cdiv(n,bn)*triton.cdiv(m,bm),split)
  def fn(x):
   if not _v51_plain(x,m,k,layer):
    return _v51_raw(x,ws,layer)
   out=torch.empty((m,n),device=dev,dtype=odt)
   part=torch.empty((split,m,n),device=dev,dtype=torch.float32)if split>1 else out
   _fused_mm[grid](x,ws,part,ticket,out,m,n,k,x.stride(0),x.stride(1),
    bn,bm,bk,split,False,num_warps=warps,num_stages=stages)
   return out
  return fn
 if kind=="g":
  bn,bk,warps=cfg
  grid=(triton.cdiv(n,bn),)
  def fn(x):
   if not _v51_plain(x,1,k,layer):
    return _v51_raw(x,ws,layer)
   out=torch.empty((1,n),device=dev,dtype=odt)
   _win_gemv[grid](x,ws,out,n,k,x.stride(1),bn,bk,num_warps=warps,num_stages=1)
   return out
  return fn
 if kind=="e":
  bn,bk,warps=cfg
  grid=(triton.cdiv(n,bn),)
  def fn(x):
   if not _v51_plain(x,1,k,layer):
    return _v51_raw(x,ws,layer)
   out=torch.empty((1,n),device=dev,dtype=odt)
   _gemv[grid](x,ws,out,n,k,bn,bk,num_warps=warps)
   return out
  return fn
 raise ValueError("V51 raw kind "+str(kind))
def _v51_raw_builder(weights,rows,onebank=False,router_split=None):
 ticket=torch.zeros(_V51_RAW_TICKET,dtype=torch.int32,device=weights["qkv_gate"].device)
 used=0
 routes={}
 for layer in _V51_LAYERS:
  w=weights[layer]
  for m in _V51_BATCHES:
   n=rows(layer,m,w)
   ws=w[:n]
   pick=_V51_RAW_ROUTES.get((layer,m))
   if pick is not None:
    need=_v51_ticket_size(pick[0],pick[1:],m,n)
    mine=ticket.narrow(0,used,need)
    used+=need
    routes[(layer,m)]=_v51_make(pick[0],pick[1:],layer,m,n,ws,mine)
   else:
    routes[(layer,m)]=_v51_direct(layer,ws,router_split if layer=="router"else None)
 if used>_V51_RAW_TICKET:
  raise ValueError("V51 raw ticket scratch overflow")
 return routes
def _v51_raw_marker(onebank=False):
 kinds={}
 for pick in _V51_RAW_ROUTES.values():
  kinds[pick[0]]=kinds.get(pick[0],0)+1
 fam=",".join("%s%d"%(kind,kinds[kind])for kind in sorted(kinds))
 ports=",".join(str(_v51_idx(layer,m))for layer,m in _V51_RAW_PORTS)
 return "V51 raw tuned=%d[%s] direct=%d ports=%s mode=%s tf32free=%d"%(
  len(_V51_RAW_ROUTES),fam,30-len(_V51_RAW_ROUTES),ports,"onebank"if onebank else "board",int(_v51_tf32_free()))
_V51_SELECTED_NOTES=[]
_V51_SEL_FATAL=("illegal memory access","device-side assert","misaligned address",
 "unspecified launch failure","cuda error: launch failure","illegal instruction","context is destroyed")
def _v51_sel_is_fatal(exc):
 text=str(exc).lower()
 return any(tok in text for tok in _V51_SEL_FATAL)
def _v51_sel_note(text):
 _V51_SELECTED_NOTES.append(str(text))
def _v51_sel_call(launch,tag,n,k):
 def call(x):
  if x.ndim!=2 or x.dtype!=torch.bfloat16 or x.shape[1]!=k:
   raise ValueError("V51 "+tag+" input contract")
  x=x.contiguous()
  if x.data_ptr()%16:
   raise ValueError("V51 "+tag+" input alignment")
  out=torch.empty((x.shape[0],n),dtype=torch.bfloat16,device=x.device)
  rc=launch(x,out)
  if rc:
   raise RuntimeError("V51 "+tag+" launch rc=%r"%(rc,))
  return out
 return call
def _v51_sel_onehot(launch,w_rows,n,rows_per_launch):
 k=int(w_rows.shape[1])
 mm=int(rows_per_launch)
 if mm<1 or k%mm:
  return False
 eye=torch.eye(k,dtype=torch.bfloat16,device=w_rows.device).view(k//mm,mm,k)
 for start in range(0,k,mm):
  out=torch.empty((mm,n),dtype=torch.bfloat16,device=w_rows.device)
  if launch(eye[start//mm],out):
   return False
  if not torch.equal(out,w_rows[:,start:start+mm].t().contiguous()):
   return False
 return True
def _v51_sel_random(launch,w_rows,n,ms,seed=11,tol=1e-2):
 k=int(w_rows.shape[1])
 gen=torch.Generator(device=w_rows.device).manual_seed(seed)
 for m in ms:
  x=torch.randn((m,k),generator=gen,device=w_rows.device)
  x[m-1].zero_()
  x[m-1,(seed*131+m)%k]=16.0
  x=x.to(torch.bfloat16)
  ref=(x.double()@w_rows.double().T).to(torch.bfloat16).double()
  out=torch.empty((m,n),dtype=torch.bfloat16,device=w_rows.device)
  if launch(x,out):
   return False
  if not bool(torch.isfinite(out).all()):
   return False
  diff=out.double()-ref
  row=diff.norm(dim=1)/torch.maximum(ref.norm(dim=1),0.1*ref.norm(dim=1).mean())
  if float(diff.norm()/ref.norm())>tol/4 or float(row.max())>tol:
   return False
  if float(row[m-1])>0.00025:
   return False
 return True
def _v51_sel_entry(tag,layer,m,launch,banks,fmt,n,k,rows,max_esc,exact):
 codec=int(fmt)==1
 return{"call":_v51_sel_call(launch,tag,int(n),int(k)),"banks":dict(banks),"format":"c12"if codec else "raw",
  "codec":bool(codec),"exact":bool(exact and codec),"name":"%s:%s%d"%(tag,layer,int(m)),"family":tag,"n":int(n),
  "k":int(k),"rows":int(rows),"max_esc":int(max_esc),}
def _v51_sel_plan_fields(tag,plan,fields):
 for field in fields:
  if field not in plan:
   raise ValueError("V51 "+tag+" plan lacks "+field)
def _v51_sel_stream_entry(tag,layer,m,launch,plan,n,k,exact):
 _v51_sel_plan_fields(tag,plan,("wp","esc","fmt","max_esc"))
 return _v51_sel_entry(tag,layer,m,launch,{"wp":plan["wp"],"esc":plan["esc"]},
  int(plan["fmt"]),int(n),int(k),int(n),plan["max_esc"],exact)
_P11_SHARED={}
import time as _p11_time
P11_UNIT_BYTES=1408
P11_META_BYTES=384
P11_UNIT_CAP=3
P11_LANE_CAP=15
P11_MARGIN=1.02
_P11_FIELD=[(32*(v>>4)+(4*(v&7)+2 if not v&8 else(4*(v&7)+4)&31))>>1 for v in range(32)]
P11_POOL1_C11=(5,)+tuple(V18_SMALL[("pooler",1)][0][1:])
P11_POOL8_C11=(5,)+tuple(tt_v10_sm2_SMALLM2_B5P[("pooler",8)][1:])
P11_Q8_SLOTS=32
P11_POOL8_Q8=P11_POOL8_C11[:14]+(P11_POOL8_C11[14]|128,)
P11_Q8_BITS=60
P11_Q8_LANE_CAP=8
P11_POOL8_E16=P11_POOL8_Q8[:14]+(P11_POOL8_Q8[14]|512,)
_P11_LOG=[]
def _p11_c11_values(sp,ku,G):
 wp=sp["wp"]
 dev=wp.device
 base=int(sp["t01"])&0xFF
 un=wp[:ku*G*P11_UNIT_BYTES].view(ku,G,P11_UNIT_BYTES)
 meta=wp[ku*G*P11_UNIT_BYTES:].view(G,P11_META_BYTES)
 lo=torch.cat([un[...,:512].reshape(ku,G,32,16),un[...,512:1024].reshape(ku,G,32,16)],3).long()
 wd=un[...,1024:].contiguous().view(torch.int32).view(ku,G,3,32).long()&0xFFFFFFFF
 sh=torch.arange(8,device=dev)*4
 w0=wd[:,:,0,:,None]>>sh
 w1=wd[:,:,1,:,None]>>sh
 c=torch.cat([w0&3,(w0>>2)&3,w1&3,(w1>>2)&3],3)
 vi=torch.arange(32,device=dev)
 sign=(wd[:,:,2,:,None]>>(8*(vi&3)+7-2*(vi>>3)-((vi>>2)&1)))&1
 qy=torch.cat([meta[:,:256].reshape(G,32,8),meta[:,256:].reshape(G,32,4)],2).long()
 qb=((qy[...,None]>>torch.arange(8,device=dev))&1).reshape(G,32,96)
 dflt=qb[...,92:96]
 vof=torch.empty(32,dtype=torch.long,device=dev)
 vof[torch.tensor(_P11_FIELD,device=dev)]=torch.arange(32,device=dev)
 bit=lambda o:qb.gather(2,o.clamp(max=95)[...,None])[...,0]
 flag=torch.zeros((ku,G,32,33),dtype=torch.long,device=dev)
 off=torch.zeros((G,32),dtype=torch.long,device=dev)
 for u in range(ku):
  n=bit(off)+2*bit(off+1)
  for k in range(P11_UNIT_CAP):
   f=sum(bit(off+2+5*k+b)<<b for b in range(5))
   flag[u].scatter_(2,torch.where(n>k,vof[f],torch.full_like(f,32))[...,None],1)
  off=off+2+5*n
 flag=flag[...,:32]
 lane=torch.arange(G*32,device=dev).view(1,G,32,1)
 dv=dflt.reshape(-1)[(lane*4+c).reshape(-1)].view(ku,G,32,32)
 val=(sign<<15)|((base+c+4*(dv^flag))<<8)|lo
 g_i,r_i=(sp["esc"]!=-1).nonzero().unbind(1)
 ent=sp["esc"][g_i,r_i].long()&0xFFFFFFFF
 val[ent>>18,g_i,(ent>>13)&31,((ent>>8)&31)*2+((ent>>7)&1)]^=(ent&127)<<8
 return val.to(torch.int32)
def _p11_c11_stream(w,rt,wr,wk,ku,s):
 u=v18s_units(w)
 R,C=u.shape[:2]
 geo=sm_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None or rt!=1:
  return None,"geometry"
 gx,nw,G=geo
 dev=u.device
 si=torch.arange(ku,device=dev).view(ku,1)
 gw=torch.arange(G,device=dev).view(1,G)
 cta,warp=gw//nw,gw%nw
 tile=(cta%gx)*wr+warp%wr
 chunk=((cta//gx)*wk+warp//wr)*ku+si
 v=u.view(R*C,32,32)[(tile*C+chunk).reshape(-1)].view(ku,G,32,32)
 del u
 eh=(v>>8)&0x7F
 hist=torch.bincount(eh.reshape(-1),minlength=128).cpu()
 base=int(torch.stack([hist[b:b+8].sum()for b in range(121)]).argmax())
 d=eh-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 c=d&3
 lane=torch.arange(G*32,device=dev).view(1,G,32,1)
 cnt=torch.bincount(torch.where(inwin,lane*8+d,torch.full_like(d,G*256,dtype=torch.long)).reshape(-1),
  minlength=G*256+1)[:G*256].view(G,32,2,4)
 dflt=(cnt[:,:,1]>cnt[:,:,0]).to(torch.int32)
 del cnt
 dv=dflt.reshape(-1)[(lane*4+c).reshape(-1)].view(ku,G,32,32)
 flag=inwin&((d>>2)!=dv)
 fl=flag.permute(1,2,0,3)
 take=fl&(torch.cumsum(fl,3,dtype=torch.int32)<=P11_UNIT_CAP)
 take&=torch.cumsum(take.reshape(G,32,ku*32),2,dtype=torch.int32).view(G,32,ku,32)<=P11_LANE_CAP
 n_u=take.sum(3,dtype=torch.int32)
 start=2*torch.arange(ku,device=dev)+5*(torch.cumsum(n_u,2)-n_u).long()
 qb=torch.zeros((G,32,96),dtype=torch.uint8,device=dev)
 for b in range(2):
  qb.scatter_(2,start+b,((n_u>>b)&1).to(torch.uint8))
 gi,li,ui,vi=take.nonzero().unbind(1)
 off=start[gi,li,ui]+2+5*(torch.cumsum(take,3,dtype=torch.int32)[gi,li,ui,vi].long()-1)
 fv=torch.tensor(_P11_FIELD,device=dev)[vi]
 for b in range(5):
  qb[gi,li,off+b]=((fv>>b)&1).to(torch.uint8)
 if int((start[...,-1]+2+5*n_u[...,-1]).max())>92:
  return None,"queue-bits"
 qb[...,92:]=dflt.to(torch.uint8)
 del fl,n_u,start,gi,li,ui,vi,off,fv
 take=take.permute(2,0,1,3)
 x7=(eh^(base+c+4*(dv^take.to(torch.int32))))&0x7F
 esc_m=~inwin|(flag&~take)
 del eh,d,dv,flag,take,inwin
 if bool((~esc_m&(x7!=0)).any()):
  return None,"encoder"
 per=int(esc_m.sum((0,2,3)).max())
 if per>V18S_ESC_CAP:
  return None,"queue%d"%per
 e_s,e_g,e_l,e_v=esc_m.nonzero().unbind(1)
 order=torch.argsort(((e_g*ku+e_s)*32+e_l)*32+e_v)
 e_s,e_g,e_l,e_v=e_s[order],e_g[order],e_l[order],e_v[order]
 rank_e=torch.arange(e_g.numel(),device=dev)-torch.searchsorted(e_g,e_g)
 ent=(e_s<<18)|(e_l<<13)|((e_v>>1)<<8)|((e_v&1)<<7)|x7[e_s,e_g,e_l,e_v].long()
 esc=torch.full((G,V18S_ESC_CAP),-1,dtype=torch.int32,device=dev)
 esc[e_g,rank_e]=ent.to(torch.int32)
 del esc_m,x7,e_s,e_g,e_l,e_v,order,rank_e,ent
 sh=torch.arange(8,device=dev)*4
 cl=c.long()
 w0=((cl[...,0:8]<<sh)|(cl[...,8:16]<<(sh+2))).sum(-1)
 w1=((cl[...,16:24]<<sh)|(cl[...,24:32]<<(sh+2))).sum(-1)
 del cl,c
 vi=torch.arange(32,device=dev)
 sg=(((v>>15)&1).long()<<(8*(vi&3)+7-2*(vi>>3)-((vi>>2)&1))).sum(-1)
 words=_to_i32(torch.stack([w0,w1,sg],2)).contiguous().view(torch.uint8).view(ku,G,384)
 lo=(v&0xFF).to(torch.uint8)
 units=torch.cat([lo[...,:16].reshape(ku,G,512),lo[...,16:].reshape(ku,G,512),words],2)
 del w0,w1,sg,words,lo
 qy=(qb.view(G,32,12,8).long()<<torch.arange(8,device=dev)).sum(3).to(torch.uint8)
 del qb
 meta=torch.cat([qy[...,:8].reshape(G,256),qy[...,8:].reshape(G,128)],1)
 t0=base*0x01010101+0x03020100
 t01=t0|(2*t0+0x04040404)<<32
 sp={"wp":torch.cat([units.reshape(-1),meta.reshape(-1)]),"esc":esc,
  "t01":t01-2**64 if t01>=2**63 else t01,"u01":0,"fmt":5,"max_esc":int((esc!=-1).sum(1).max()),"base":base}
 del units,meta
 if not torch.equal(_p11_c11_values(sp,ku,G),v):
  return None,"reconstruction"
 return sp,""
def _p11_smallm2_ext():
 inst,cfg=tt_v10_sm2_SMALLM2_ROUTES[("pooler",8)]
 instances=list(dict.fromkeys((inst,_gemv_bf16_twin(inst))))
 instances+=[tt_v10_sm2_SMALLM2_B5P[("pooler",8)],P11_POOL8_C11,P11_POOL8_Q8,P11_POOL8_E16]
 ext=tt_v10_sm2_smallm2_build(instances,"smallm2_final_v3_s17e16a",template=tt_v10_sm2_SMALLM2_CUDA_TEMPLATE_B5P)
 return ext,{v:i for i,v in enumerate(instances)},inst,cfg
def _p11_q8_meta(w,sp,rt,wr,wk,ku,s,slots,cap=None):
 u=v18s_units(w)
 R,C=u.shape[:2]
 geo=sm_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None or rt!=1:
  return None,-1,"geometry"
 gx,nw,G=geo
 dev=u.device
 si=torch.arange(ku,device=dev).view(ku,1)
 gw=torch.arange(G,device=dev).view(1,G)
 cta,warp=gw//nw,gw%nw
 tile=(cta%gx)*wr+warp%wr
 chunk=((cta//gx)*wk+warp//wr)*ku+si
 v=u.view(R*C,32,32)[(tile*C+chunk).reshape(-1)].view(ku,G,32,32)
 del u
 base=int(sp["base"])
 eh=(v>>8)&0x7F
 del v
 d=eh-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 c=d&3
 lane=torch.arange(G*32,device=dev).view(1,G,32,1)
 cnt=torch.bincount(torch.where(inwin,lane*8+d,torch.full_like(d,G*256,dtype=torch.long)).reshape(-1),
  minlength=G*256+1)[:G*256].view(G,32,2,4)
 dflt=(cnt[:,:,1]>cnt[:,:,0]).to(torch.int32)
 del cnt
 dv=dflt.reshape(-1)[(lane*4+c).reshape(-1)].view(ku,G,32,32)
 flag=inwin&((d>>2)!=dv)
 fl=flag.permute(1,2,0,3)
 take=fl&(torch.cumsum(fl,3,dtype=torch.int32)<=P11_UNIT_CAP)
 tc=torch.cumsum(take.reshape(G,32,ku*32),2,dtype=torch.int32).view(G,32,ku,32)
 take&=tc>(tc[...,-1,-1]-P11_Q8_LANE_CAP)[...,None,None]
 del tc,fl
 n_u=take.sum(3,dtype=torch.int32)
 start=2*torch.arange(ku,device=dev)+5*(torch.cumsum(n_u,2)-n_u).long()
 if int((start[...,-1]+2+5*n_u[...,-1]).max())>P11_Q8_BITS:
  return None,-1,"queue-bits"
 qb=torch.zeros((G,32,64),dtype=torch.uint8,device=dev)
 for b in range(2):
  qb.scatter_(2,start+b,((n_u>>b)&1).to(torch.uint8))
 gi,li,ui,vi=take.nonzero().unbind(1)
 off=start[gi,li,ui]+2+5*(torch.cumsum(take,3,dtype=torch.int32)[gi,li,ui,vi].long()-1)
 fv=torch.tensor(_P11_FIELD,device=dev)[vi]
 for b in range(5):
  qb[gi,li,off+b]=((fv>>b)&1).to(torch.uint8)
 qb[...,P11_Q8_BITS:]=dflt.to(torch.uint8)
 del n_u,start,gi,li,ui,vi,off,fv
 take=take.permute(2,0,1,3)
 x7=(eh^(base+c+4*(dv^take.to(torch.int32))))&0x7F
 esc_m=~inwin|(flag&~take)
 del eh,d,dv,flag,take,inwin,c
 if bool((~esc_m&(x7!=0)).any()):
  return None,-1,"encoder"
 per=int(esc_m.sum((0,2,3)).max())
 if per>(cap if cap is not None else slots if slots==32 else slots-1):
  return None,-1,"escapes%d"%per
 e_s,e_g,e_l,e_v=esc_m.nonzero().unbind(1)
 order=torch.argsort(((e_g*ku+e_s)*32+e_l)*32+e_v)
 e_s,e_g,e_l,e_v=e_s[order],e_g[order],e_l[order],e_v[order]
 rank_e=torch.arange(e_g.numel(),device=dev)-torch.searchsorted(e_g,e_g)
 ent=(e_s<<18)|(e_l<<13)|((e_v>>1)<<8)|((e_v&1)<<7)|x7[e_s,e_g,e_l,e_v].long()
 esc=torch.full((G*slots+(16 if slots==16 else 0),),-1,dtype=torch.int32,device=dev)
 esc[e_g*slots+rank_e]=_to_i32(ent)
 del esc_m,x7,e_s,e_g,e_l,e_v,order,rank_e,ent
 qy=(qb.view(G,32,8,8).long()<<torch.arange(8,device=dev)).sum(3).to(torch.uint8)
 del qb
 buf=torch.cat([esc.reshape(-1),qy.reshape(-1).view(torch.int32)]).contiguous()
 return buf,per,""
def _p11_plan17_e16(ext17,ids17,w,sp,inst,cfg):
 try:
  buf,max_esc,why=_p11_q8_meta(w,sp,inst[2],*cfg,slots=P11_Q8_SLOTS,cap=15)
  if buf is None:
   print("OKC FALLBACK s17 e16 metadata refused: %s"%why,flush=True)
   return None
  sq=dict(sp,esc=buf,max_esc=max_esc)
  pkey=("pooler",int(w.shape[0]),5)
  plan=tt_v10_sm2_smallm2_plan(ext17,ids17,{pkey:sq},{pkey+(inst[2],)+tuple(cfg):sq},w,"pooler",
   ("pooler","m",8),P11_POOL8_E16,cfg)
  if plan is None:
   print("OKC FALLBACK s17 e16 check refused",flush=True)
  else:
   print("D981 s17 e16 opt=%d max_esc=%d meta_bytes=%d"%(P11_POOL8_E16[14],max_esc,buf.numel()*4),flush=True)
  return plan
 except Exception as exc:
  if _v51_sel_is_fatal(exc):
   raise
  print("OKC FALLBACK s17 e16 refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  return None
def _p11_plan17_q8(ext17,ids17,w,sp,inst,cfg):
 try:
  buf,max_esc,why=_p11_q8_meta(w,sp,inst[2],*cfg,slots=P11_Q8_SLOTS)
  if buf is None:
   print("OKC FALLBACK s17 q8 metadata refused: %s"%why,flush=True)
   return None
  sq=dict(sp,esc=buf,max_esc=max_esc)
  pkey=("pooler",int(w.shape[0]),5)
  plan=tt_v10_sm2_smallm2_plan(ext17,ids17,{pkey:sq},{pkey+(inst[2],)+tuple(cfg):sq},w,"pooler",
   ("pooler","m",8),P11_POOL8_Q8,cfg)
  if plan is None:
   print("OKC FALLBACK s17 q8 check refused",flush=True)
  else:
   print("P11 s17 q8 slots=%d max_esc=%d meta_bytes=%d"%(P11_Q8_SLOTS,max_esc,buf.numel()*4),flush=True)
  return plan
 except Exception as exc:
  if _v51_sel_is_fatal(exc):
   raise
  print("OKC FALLBACK s17 q8 refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  return None
def _p11_plan17(ext17,ids17,w,sp,inst,cfg):
 fmt=int(sp["fmt"])
 pkey=("pooler",int(w.shape[0]),fmt)
 packs,streams={pkey:sp},{pkey+(inst[2],)+tuple(cfg):sp}
 if fmt==5:
  plan=_p11_plan17_e16(ext17,ids17,w,sp,inst,cfg)
  if plan is not None:
   return plan
  plan=_p11_plan17_q8(ext17,ids17,w,sp,inst,cfg)
  if plan is not None:
   return plan
  chain=(P11_POOL8_C11,)
 else:
  chain=(tt_v10_sm2_SMALLM2_B5P[("pooler",8)],inst,_gemv_bf16_twin(inst))
 for cand in chain:
  plan=tt_v10_sm2_smallm2_plan(ext17,ids17,packs,streams,w,"pooler",("pooler","m",8),cand,cfg)
  if plan is not None:
   return plan
 return None
def _p11_ab(ext,plan2,id2,ext17,plan17,id17,sp12,w,cfg):
 n,k=int(w.shape[0]),int(w.shape[1])
 p2=dict(sp12,inst_id=id2,cfg=cfg,rows=n)
 p17=dict(sp12,inst_id=id17,cfg=cfg,rows=n)
 arms=((2,1,lambda x,o:v18s_launch_raw(ext,plan2["inst_id"],plan2,x,o,n,cfg),
  lambda x,o:v18s_launch_raw(ext,id2,p2,x,o,n,cfg)),
  (17,8,lambda x,o:tt_v10_sm2_smallm2_launch_raw(ext17,plan17["inst_id"],plan17,x,o,n,cfg),
  lambda x,o:tt_v10_sm2_smallm2_launch_raw(ext17,id17,p17,x,o,n,cfg)),)
 eviction=torch.zeros(128*1024*1024//4,dtype=torch.int32,device=w.device)
 flush_out=torch.empty((),dtype=torch.int64,device=w.device)
 out={}
 for idx,m,c11,c12 in arms:
  out[idx]=_v51_ab(_v51_sel_call(c11,"p11_c11",n,k),_v51_sel_call(c12,"p11_c12",n,k),w,m,eviction,flush_out)
 del eviction,flush_out
 return out
def _p11_pool_shared(ext,ids,packs,streams,w,inst,cfg):
 clock=_p11_time.perf_counter
 sec,ratios,why={},{},""
 t=clock()
 rows=int(w.shape[0])
 ext17=ids17=inst17=cfg17=None
 if(w.dtype==torch.bfloat16 and w.is_cuda and tuple(w.shape)==(inst[8],inst[9])
  and torch.cuda.get_device_capability(w.device)==(9,0)):
  ext17,ids17,inst17,cfg17=_p11_smallm2_ext()
 sec["b5p_module"]=clock()-t
 sp11=plan2=plan17=sp12=None
 if ext17 is None or tuple(cfg17)!=tuple(cfg)or inst17[2]!=inst[2]:
  why="no-b5p-module"
 else:
  t=clock()
  sp11,why=_p11_c11_stream(w,inst[2],*cfg)
  torch.cuda.synchronize()
  sec["encode_parse"]=clock()-t
  if sp11 is not None:
   t=clock()
   pkey5=("pooler",rows,5)
   plan2=v18s_plan(ext,ids,{pkey5:sp11},{pkey5+(inst[2],)+tuple(cfg):sp11},w,"pooler",
    ("pooler","m",1),P11_POOL1_C11,cfg)
   sec["check_s2"]=clock()-t
   if plan2 is None:
    why="s2-check"
   else:
    t=clock()
    plan17=_p11_plan17(ext17,ids17,w,sp11,inst17,cfg)
    sec["check_s17"]=clock()-t
    if plan17 is None:
     why="s17-check"
 if plan2 is not None and plan17 is not None:
  t=clock()
  pk=v18s_pack_format(w,int(inst[0]))
  sp12=None if pk is None else v18s_stream(pk,inst[2],*cfg)
  del pk
  torch.cuda.synchronize()
  sec["pack_c12"]=clock()-t
  if sp12 is not None:
   t=clock()
   ratios=_p11_ab(ext,plan2,ids[inst],ext17,plan17,ids17[tt_v10_sm2_SMALLM2_B5P[("pooler",8)]],sp12,w,cfg)
   sec["ab"]=clock()-t
   if max(r[0]for r in ratios.values())>P11_MARGIN:
    why="ab"
    plan2=plan17=None
   else:
    sp12=None
 pkey=("pooler",rows,int(inst[0]))
 skey=pkey+(inst[2],)+tuple(cfg)
 if plan2 is None or plan17 is None:
  t=clock()
  sp11=plan2=plan17=None
  if sp12 is not None:
   packs[pkey],streams[skey]=sp12,sp12
  plan2=v18s_plan(ext,ids,packs,streams,w,"pooler",("pooler","m",1),inst,cfg)
  sp12=streams.get(skey)if packs.get(pkey)is not None else None
  if ext17 is not None and sp12 is not None:
   plan17=_p11_plan17(ext17,ids17,w,sp12,inst17,cfg)
  sec["fallback_c12"]=clock()-t
 if ext17 is not None:
  _P11_SHARED["pooler"]={"plan17":plan17,"ext17":ext17}
 elif sp12 is not None:
  _P11_SHARED["pooler"]={"pkey":pkey,"skey":skey,"sp":sp12}
 fmt=int((plan2 or plan17 or{"fmt":-1})["fmt"])
 image="c11"if fmt==5 else "c12"if fmt==1 else "none"
 rec={"image":image,"why":why or "-","sec":sec,"ab":{idx:(r[0],r[1],r[2])for idx,r in ratios.items()},
  "bytes":int((plan2 or plan17)["wp"].numel())if(plan2 or plan17)is not None else 0,
  "max_esc":int((plan2 or plan17)["max_esc"])if(plan2 or plan17)is not None else-1}
 _P11_LOG.append(rec)
 _v51_sel_note("p11:%s:%s"%(image,rec["why"]))
 print("P11 pooler image=%s why=%s bytes=%d max_esc=%d ab=%s sec=%s total=%.3fs"%(
  image,rec["why"],rec["bytes"],rec["max_esc"],
  ",".join("s%d:%.4f(%.3f/%.3f)"%((idx,)+tuple(r))for idx,r in sorted(rec["ab"].items()))or "-",
  ",".join("%s:%.3f"%kv for kv in sec.items()),sum(sec.values())),flush=True)
 return plan2
def _v51_sel_cells_v18s(weights):
 _P11_SHARED.clear()
 instances=[]
 for key,(inst,cfg)in sorted(V18_SMALL.items()):
  instances.append(inst)
  twin=_gemv_bf16_twin(inst)
  if twin is not None:
   instances.append(twin)
 instances.append(P11_POOL1_C11)
 instances=list(dict.fromkeys(instances))
 ext=v18s_build(instances,"v18_small_selected_ba9aa70890fa")
 ids={inst:i for i,inst in enumerate(instances)}
 packs,streams,entries={},{},{}
 for key,(inst,cfg)in sorted(V18_SMALL.items()):
  layer,m=key
  try:
   if key==("pooler",1):
    plan=_p11_pool_shared(ext,ids,packs,streams,weights[layer],inst,cfg)
   else:
    plan=v18s_plan(ext,ids,packs,streams,weights[layer],layer,(layer,"m",m),inst,cfg)
   if plan is None:
    _v51_sel_note("v18s:%s%d:plan-refused"%(layer,m))
    continue
   n,k=int(plan["rows"]),int(weights[layer].shape[1])
   def launch(x,out_t,plan=plan,n=n):
    return v18s_launch_raw(ext,plan["inst_id"],plan,x,out_t,n,plan["cfg"])
   entries[layer,m]=_v51_sel_stream_entry("v18s",layer,m,launch,plan,n,k,True)
   if int(plan["fmt"])==5:
    entries[layer,m].update(codec=True,exact=True,format="c11")
  except Exception as exc:
   if _v51_sel_is_fatal(exc):
    raise
   _v51_sel_note("v18s:%s%d:%s"%(layer,m,type(exc).__name__))
 del packs
 return entries
_L3QB_QKV_STATE=[]
def _l3qb_qkv_state(w):
 for ww,st in _L3QB_QKV_STATE:
  if ww is w:
   return st
 st=tt_v10_m32x_prepare_m32x({"qkv_gate":w})
 _L3QB_QKV_STATE.append((w,st))
 return st
def _v51_sel_cells_qkv16(weights):
 w=weights["qkv_gate"]
 plan=_l3qb_qkv_state(w).get("plans",{}).get("qkv_gate")
 if plan is not None and plan.get("idx")==6:
  n,k=2304,int(w.shape[1])
  ok=(_gemv_verify_onehot(tt_v10_m32x__q_launch_raw,plan["ext"],8,plan,w,plan["cfg"],16)
   and tt_v10_m32x__q_verify_random(plan["ext"],8,plan,w,plan["cfg"],[9,16]))
  print('l3qb i3 m16 verify',ok,flush=True)
  if ok:
   def launch(x,out):
    return tt_v10_m32x__q_launch_raw(plan["ext"],8,plan,x,out,n,plan["cfg"])
   return{("qkv_gate",16):_v51_sel_stream_entry("m32x_q","qkv_gate",16,launch,plan,n,k,True)}
 return{}
def _v51_sel_cells_cpssm(weights):
 st=dd_prepare_decodediet({"pooler":weights["pooler"],"unpooler":weights["unpooler"]})
 cps=st.get("cps")or{"plans":{}}
 out={}
 for layer,m in(("pooler",16),("unpooler",16)):
  try:
   plan=cps["plans"].get((layer,"mt",2))
   if plan is None:
    _v51_sel_note("cpssm:%s%d:plan-refused"%(layer,m))
    continue
   n,k=int(plan["rows"]),int(weights[layer].shape[1])
   def launch(x,out_t,plan=plan,n=n):
    return dd_decodediet_cps_launch(plan,x,out_t,n,0)
   out[layer,m]=_v51_sel_stream_entry("cpssm",layer,m,launch,plan,n,k,True)
  except Exception as exc:
   if _v51_sel_is_fatal(exc):
    raise
   _v51_sel_note("cpssm:%s%d:%s"%(layer,m,type(exc).__name__))
 return out
def _v51_sel_cells_qkv32(weights):
 w=weights["qkv_gate"]
 st=_l3qb_qkv_state(w)
 plan=st.get("plans",{}).get("qkv_gate")
 if plan is None:
  return{}
 n,k=2304,int(w.shape[1])
 def launch(x,out):
  return tt_v10_m32x__q_launch_raw(plan["ext"],plan["idx"],plan,x,out,n,plan["cfg"])
 _V57_QKV_PLANS[32]=plan
 return{("qkv_gate",32):_v51_sel_stream_entry("m32x_q","qkv_gate",32,launch,plan,n,k,True)}
def _v51_sel_cells_qkv8(weights):
 w=weights["qkv_gate"]
 symbol="qc8b_launch"
 cpp=SM_CPP.replace("sm_launch",symbol)
 ext=load_inline("bundle_owner_"+hashlib.sha256(BUNDLE_QKV_CUDA.encode()).hexdigest()[:12],cpp,
  cuda_sources=BUNDLE_QKV_CUDA,functions=[symbol],
  extra_cuda_cflags=["-O3","-lineinfo","-gencode=arch=compute_90a,code=sm_90a"],
  no_implicit_headers=True,with_pytorch_error_handling=False)
 pk=tt_v10_m32x_m32x_pack_format(w,1,0,5)
 if pk is None:
  return{}
 sp=sm_stream(pk,1,1,4,8,4)
 if sp is None:
  return{}
 _v51_sel_plan_fields("bundle_qkv8",sp,("wp","esc","fmt","max_esc"))
 fesc=_qc8_esh_rec(w,pk)
 if fesc is None:
  _v51_sel_note("bundle_qkv8:esh-record-refused")
  return{}
 od=_qc8_ordec(sp["t01"],fesc)
 if od is None:
  _v51_sel_note("bundle_qkv8:ordec-refused")
  return{}
 t01o,u01o,fesc=od
 fn=getattr(ext,symbol)
 n,k=2304,int(w.shape[1])
 def launch(x,out):
  return fn(1,sp["wp"].data_ptr(),x.data_ptr(),out.data_ptr(),fesc.data_ptr(),x.shape[0],n,k,1,4,8,4,t01o,u01o,
   torch.cuda.current_stream().cuda_stream,0)
 _v51_sel_note("qkv8_esh_clusters:%d"%fn(1,sp["wp"].data_ptr(),0,0,fesc.data_ptr(),8,n,k,1,4,8,4,
  t01o,u01o,torch.cuda.current_stream().cuda_stream,1))
 if not _v51_sel_onehot(launch,w,n,8):
  _v51_sel_note("bundle_qkv8:onehot-refused")
  return{}
 if not _v51_sel_random(launch,w,n,(8,)):
  _v51_sel_note("bundle_qkv8:fp64-refused")
  return{}
 entry=_v51_sel_entry("bundle_qkv8","qkv_gate",8,launch,{"wp":sp["wp"],"esc":sp["esc"],"fesc":fesc},
  1,n,k,n,sp["max_esc"],True)
 def launch_any(x,out):
  return fn(0,sp["wp"].data_ptr(),x.data_ptr(),out.data_ptr(),sp["esc"].data_ptr(),
   x.shape[0],n,k,1,4,8,4,sp["t01"],sp["u01"],torch.cuda.current_stream().cuda_stream,0)
 entry["general_launch"]=launch_any
 entry["general_call"]=_v51_sel_call(launch_any,"bundle_qkv8_any",n,k)
 return{("qkv_gate",8):entry}
def _qc8_ordec(t01,fesc):
 t01=int(t01)
 base=(t01>>8)&0xFF
 d=(-base)&7
 nb=base+d
 if t01!=((base<<8)|(base<<24))or nb>120:
  return None
 u=fesc.long()&0xFFFFFFFF
 valid=(u>>31)==1
 wt=u&0xFFFF
 ex=(wt>>7)&0xFF
 if bool((valid&(ex==0)&((wt&0x7F)!=0)).any())or bool((valid&(ex+2*d>254)).any()):
  return None
 u=((u>>16)<<16)|torch.where(valid&(ex!=0),wt+((2*d)<<7),wt)
 fesc=torch.where(u>=(1<<31),u-(1<<32),u).to(torch.int32).contiguous()
 scale=int(torch.tensor([2.0**(-2*d)],dtype=torch.float32).view(torch.int32).item())&0xFFFFFFFF
 return(nb<<8)|(nb<<24),scale,fesc
def _qc8_esh_rec(w,pk):
 T=int(w.shape[0])//16
 out=torch.zeros(T*4*32,dtype=torch.int32,device=w.device)
 if pk["esc"]is None or not pk["esc"][0].numel():
  return out
 er,ec,el,ev=(t.long()for t in pk["esc"][:4])
 g,d4=el>>2,el&3
 d5,d6,rh,d7=ev>>3,(ev>>2)&1,(ev>>1)&1,ev&1
 k=ec*64+d4*16+d5*4+d6*2+d7
 row=rh*8+g
 wt=w[er*16+row,k].contiguous().view(torch.int16).long()&65535
 rank,wk,kl=k//2048,(k%2048)//512,k%512
 wid=(rank*T+er)*4+wk
 order=torch.argsort(wid*512+kl)
 wid_s=wid[order]
 slot=torch.arange(wid_s.numel(),device=w.device)-torch.searchsorted(wid_s,wid_s)
 if int(slot.max())>=8:
  return None
 u=(1<<31)|kl<<22|row<<18|wt
 out[wid_s*8+(slot&3)*2+(slot>>2)]=(u[order]-(1<<32)).to(torch.int32)
 return out
def _v51_sel_cells_pool8(weights):
 w=weights["pooler"]
 shared=_P11_SHARED.pop("pooler",None)
 if shared is None or "ext17"not in shared:
  return{}
 plan,ext=shared["plan17"],shared["ext17"]
 del shared
 if plan is None:
  return{}
 n,k=int(plan["rows"]),int(w.shape[1])
 def launch(x,out):
  return tt_v10_sm2_smallm2_launch_raw(ext,plan["inst_id"],plan,x,out,n,plan["cfg"])
 entry=_v51_sel_stream_entry("smallm2","pooler",8,launch,plan,n,k,True)
 if int(plan["fmt"])==5:
  entry.update(codec=True,exact=True,format="c11")
 return{("pooler",8):entry}
def _v51_sel_cells_unpool8(weights):
 w=weights["unpooler"]
 st=tt_v13_smtrace8_prepare_smtrace({"unpooler":w})
 plan=st["plans"].get(("unpooler","m",8))
 ext=st["ext"]
 del st
 if plan is None:
  return{}
 n,k=int(plan["rows"]),int(w.shape[1])
 def launch(x,out):
  return tt_v13_smtrace8_smtrace_launch_raw(ext,plan["inst_id"],plan,x,out,n,plan["cfg"])
 return{("unpooler",8):_v51_sel_stream_entry("smtrace8","unpooler",8,launch,plan,n,k,True)}
_XVJ_CUDA_SRC = r'''
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).
@@MBAR@@
@@BODY@@
'''
_XVJ_MBAR_HELPERS = r'''
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
#if __CUDA_ARCH__ >= 900
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
#else
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
#endif
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
#if __CUDA_ARCH__ >= 900
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
#else
  mbar_wait(bar, parity);
#endif
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
#endif

'''
_XVJ_MAP_SRC = r'''
#include <cudaTypedefs.h>
#include <cstring>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
#endif
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}

static CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

'''
_XVJ_SK2_SRC = r'''

#ifndef SK2_DELAY_ESC
#define SK2_DELAY_ESC 0
#endif
#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DELAY_HOOK(st_) do { } while (0)
#define SK2_DLY_SEED_DECL
#define SK2_DLY_SEED_SET() ((void)0)
#define SK2_DLY_PICK()
#ifndef SK2_NESC
#define SK2_NESC 3
#endif
#ifndef SK2_DIAG
#define SK2_DIAG 0
#endif
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
// XS > 0 (split ring): NSTAGE W slots and XS x slots, each slot with its own FULL / EMPTY barrier; XS = 0: NSTAGE combined
// slots (x tile + W). Escape warps: 4 (XS >= 4) or 3 on the split ring, as many as the combined ring had on these cells
template <int NSTAGE, int XS> struct sk2_nesc {
  static constexpr int v = XS > 0 ? (XS >= 4 ? 4 : 3) : (NSTAGE >= 4 ? 4 : NSTAGE);
};
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK, int XS>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? sk2_nesc<NSTAGE, XS>::v : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
#if __CUDA_ARCH__ >= 900
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  auto gtime = []() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; };
  const unsigned other_cta = CL > 1 ? 1u : gridDim.x / 2;
  const bool trace = (dgv & 32) && dbg != nullptr && (blockIdx.x == 0 || blockIdx.x == other_cta);
  unsigned long long* tr = trace ? dbg + (blockIdx.x == 0 ? 0 : 4096) : nullptr;
  const unsigned long long t_start = (dgv & 32) ? gtime() : 0ull;
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  static_assert(XS == 0 || (CL == 1 && COMP), "sk2: the split ring is for CL = 1 codec cells");
  // split ring: W slots [NSTAGE][WBY] from sbase, then x slots [XS][XBY] (1024-B aligned: WBY is a multiple of 1024);
  // barriers: W full [NSTAGE], W empty [NSTAGE], x full [XS], x empty [XS]
  constexpr int RING = XS > 0 ? NSTAGE * WBY + XS * XBY : NSTAGE * SST;
  constexpr int NBAR = NSTAGE + XS;
  const uint32_t bars = sbase + RING;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NBAR, cbar = pbar + 8, qbar = pbar + 16;
  const uint32_t xfull0 = bars + 16 * NSTAGE, xempty0 = xfull0 + 8 * XS;
  const uint32_t xring = sbase + NSTAGE * WBY;
  SK2_DLY_SEED_DECL
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? sk2_nesc<NSTAGE, XS>::v : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + RING + 16 * NBAR + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);                      // stages over all of K
  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
    // is initialized and fenced before the first copy.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    SK2_DLY_SEED_SET();
    mbar_init(full0, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      constexpr int WEMPTY = XS > 0 ? NW : NW + (COMP ? NESC : 0);   // split ring: escape warps read only x slots
      mbar_init(empty0, WEMPTY);
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, WEMPTY); }
      for (int i = 0; i < XS; ++i) {
        mbar_init(xempty0 + 8 * i, NW + NESC);
      }
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    SK2_DLY_PICK()
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      constexpr int KST = UPS * 64;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST;
        const int slot = XS > 0 ? st % XS : st % NSTAGE;
        const uint32_t ebar = (XS > 0 ? xempty0 : empty0) + 8 * slot;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).
        SK2_WAIT((XS > 0 ? xfull0 : full0) + 8 * slot, (st / (XS > 0 ? XS : NSTAGE)) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: hand the slot back
          __syncwarp();
          if (lane == 0) mbar_arrive(ebar);
          SK2_DELAY_HOOK(st);
          continue;
        }
        const unsigned char* xs = gbase + (XS > 0 ? NSTAGE * WBY + slot * XBY : slot * SST);
        // this stage's escapes: the table opens with one int2 per stage over all of K, [begin, end) of its records
        const int2 bounds = ptab_s[gs0 + st];
        for (int pe = bounds.x; pe < bounds.y; ++pe) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (lane < M) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += __uint_as_float((uint32_t)e.y) * __bfloat162float(v);
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // d709 class-2 fence
        __syncwarp();
        if (lane == 0) mbar_arrive(ebar);
        SK2_DELAY_HOOK(st);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    return;
  }

  // ---------------- consumers
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    const int xslot = XS > 0 ? st % XS : slot;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    const uint32_t xs0 = XS > 0 ? xring + xslot * XBY : s0;        // this stage's x tiles
    const uint32_t ws0 = XS > 0 ? sbase + slot * WBY : s0 + XBY;   // and this CTA's W
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = xs0 + ui * XU;
      const uint32_t wb = ws0 + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldsm_x4((PK && trow[mt] >= M) ? zrow
                      : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                  a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (uu == UPW - 1) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // d709 class-2 fence
        __syncwarp();
        if (lane == 0) { mbar_arrive(empty0 + 8 * slot); if constexpr (XS > 0) mbar_arrive(xempty0 + 8 * xslot); }
      }
      // 2) decode
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
          }
    }
  }
  if (trace && lane == 0) tr[1 + warp] = gtime();   // per consumer warp: main loop done

  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring's x tiles until it is done
  named_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  named_bar(1, NC);
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(o) = pk;
  }
#endif
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          int XS>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? sk2_nesc<NSTAGE, XS>::v : 1;
  constexpr size_t RING = XS > 0 ? (size_t)NSTAGE * WBY + (size_t)XS * XBY : (size_t)NSTAGE * SST;
  const size_t smem = 1024 + RING + 16 * (NSTAGE + XS) + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, XS>;
    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
    if constexpr (CL > 1) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[1];
      at_[0].id = cudaLaunchAttributeClusterDimension;
      at_[0].val.clusterDim.x = CL;
      at_[0].val.clusterDim.y = 1;
      at_[0].val.clusterDim.z = 1;
      lc.attrs = at_;
      lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
'''
_XVJ_CGEMV_SRC = r'''// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,
           int64_t rows, int64_t nth) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "cgemv: m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const uint32_t b4 = (uint32_t)base4;
  const int pm = (int)pmax;
  if (K == 8192 && rows == 2 && nth == 256) cgemv_kernel<2, 256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 1024 && rows == 2 && nth == 64) cgemv_kernel<2, 64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 4096 && rows == 2 && nth == 128) cgemv_kernel<2, 128, 4096><<<N / 2, 128 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 8192 && rows == 2 && nth == 512) cgemv_kernel<2, 512, 8192><<<N / 2, 512 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K, " rows=", rows, " nth=", nth);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

'''
_XVJ_RK_SRC = r'''
// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#define RK_QS 6
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
#endif
}
static PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_64B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
void rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  const int M = x.size(0);
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + ntt);
  C10_CUDA_CHECK(cudaGetLastError());
}
'''
_XVJ_CUDA_SHA256="bad51fd9f25a275327eb5d8f843222c39136d24fdf883538f1a8986ab437ce24"
_XVJ_CPP_SRC = r'''
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth);
void rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);
'''
_XVJ_EXPONENT_WINDOW=8
_XVJ_EXPONENT_VALUES=128
_XVJ_MAX_ESCAPE_DENOMINATOR=200
_XVJ_BASE4_REPLICATE=0x01010101
_XVJ_SK2_MIN_STAGES=2
_XVJ_SK2_MAX_STAGES=16
_XVJ_SK2_DEFAULT_RING_CAP_KB=200
_XVJ_SK2_RING_SMEM_BUDGET_BYTES=232_448
_XVJ_UNPOOLER_SLICE_ROWS=1024
_XVJ_SK2_CONFIGS=[('pooler32_r144','pooler',4096,32,2,2,2,2,2,1),('unpooler32_r144','unpooler',8192,64,4,2,2,2,2,1),
 ('o32h_r100','o',8192,32,2,2,2,2,2,1),]
_XVJ_SK2_PICK={('pooler',32):'pooler32_r144',('unpooler',32):'unpooler32_r144',('o',32):'o32h_r100',}
_XVJ_SK2_K={'pooler':8192,'unpooler':4096,'o':1024}
_XVJ_SK2_SPLIT={}
_XVJ_CG_CONFIGS={'unpooler':(2,128)}
_XVJ_RK_SPLITS={1:16,2:12,3:10,4:8}
def _xvj_exponent_window(e71):
 hist=torch.bincount(e71.flatten(),minlength=_XVJ_EXPONENT_VALUES)
 win=torch.stack([hist[b:b+_XVJ_EXPONENT_WINDOW].sum()for b in range(_XVJ_EXPONENT_VALUES-_XVJ_EXPONENT_WINDOW+1)])
 base=int(win.argmax())
 return base,(e71-base).clamp(0,_XVJ_EXPONENT_WINDOW-1)
def _xvj_escapes(e71,base):
 return(e71<base)|(e71>base+_XVJ_EXPONENT_WINDOW-1)
def _xvj_sk2_tokr(m):
 return 8 if m<=8 else 16 if m<=16 else 32
def _xvj_sk2_geom(cfg,tokr):
 name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
 hl=layer=="router"
 tu=2048 if hl else 768
 ups=WSK*UPW
 wby=NWR*WSK*UPW*NT*tu
 xby=ups*tokr*128
 sst=(xby+wby+1023)//1024*1024
 nst=-(-(_XVJ_SK2_K[layer]//(ups*64))//CL)
 mt=2 if tokr==32 else 1
 toks=16*mt
 cp=R+1
 nesc=4 if not hl else 1
 rp=R+((40-(R%32))%32)
 extra=(1024+16*16+32+nesc*((toks*cp+3)//4*4)*4+((CL-1)*WSK*toks*rp*4 if CL>1 else 0)+64*8+128)
 cap_kb=_XVJ_SK2_DEFAULT_RING_CAP_KB
 tail=name.rsplit("_r",1)
 if len(tail)==2 and tail[1].isdigit():
  cap_kb=int(tail[1])
 ring=min(cap_kb*1024,_XVJ_SK2_RING_SMEM_BUDGET_BYTES-extra)
 nstage=max(_XVJ_SK2_MIN_STAGES,min(_XVJ_SK2_MAX_STAGES,nst,ring//sst))
 return hl,nstage
def _xvj_sk2_src(sm90):
 if not sm90:
  return('void sk2(at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, '
   'int64_t, int64_t, int64_t, at::Tensor) { TORCH_CHECK(false, "sk2 needs sm_90"); }')
 lines=[]
 for ci,cfg in enumerate(_XVJ_SK2_CONFIGS):
  name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
  for tokr in(8,16,32):
   if _XVJ_SK2_PICK.get((layer,tokr))!=name:
    continue
   hl,nstage=_xvj_sk2_geom(cfg,tokr)
   mt=2 if tokr==32 else 1
   ot="float"if hl else "__nv_bfloat16"
   wst,xs=_XVJ_SK2_SPLIT.get(name,(nstage,0))
   lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {wst}, "
    f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}, {xs}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
 return _XVJ_SK2_SRC.replace("@@SK2_DISPATCH@@","\n  ".join(lines))
def _xvj_sk2_tileunits(w):
 n,k=w.shape
 t=w.view(n//8,8,k//64,4,2,4,2)
 return t.permute(0,2,1,5,3,4,6).reshape(n//8,k//64,32,16)
def _xvj_sk2_compress(w):
 n,k=w.shape
 tu=_xvj_sk2_tileunits(w)
 bits=tu.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hi=bits>>8
 low=bits&0xFF
 e71=hi&0x7F
 sign=hi>>7
 base,o=_xvj_exponent_window(e71)
 code=(sign<<3)|o
 esc=_xvj_escapes(e71,base)
 if int(esc.sum())>n*k//_XVJ_MAX_ESCAPE_DENOMINATOR:
  return None
 T,U=n//8,k//64
 c8=code.to(torch.uint8)
 w0=c8[...,0:4]|(c8[...,4:8]<<4)
 w1=c8[...,8:12]|(c8[...,12:16]<<4)
 codes=torch.cat([w0,w1],dim=-1)
 packed=torch.cat([low.to(torch.uint8).reshape(T,U,512),codes.reshape(T,U,256)],dim=-1).contiguous()
 idx=esc.nonzero()
 dec_bits=((((sign<<7)|(base+o))<<8)|low)[esc]
 wdec=dec_bits.to(torch.int16).view(torch.bfloat16).float()
 wtrue=tu[esc].float()
 delta=wtrue-wdec
 if not bool(((wdec+delta)==wtrue).all()):
  return None
 lane,v=idx[:,2],idx[:,3]
 rows=idx[:,0]*8+(lane>>2)
 cols=idx[:,1]*64+16*(v>>2)+8*((v>>1)&1)+2*(lane&3)+(v&1)
 wbits=(tu[esc].contiguous().view(torch.int16).to(torch.int32)&0xFFFF).contiguous()
 if not bool(torch.equal(w[rows,cols].contiguous().view(torch.int16).to(torch.int32)&0xFFFF,wbits)):
  return None
 esc_hi=(wbits>>8)&0xFF
 esc_dhi=(esc_hi&0x80)|torch.where((esc_hi&0x7F)<base,base,base+7)
 esc_dec=((esc_dhi<<8)|(wbits&0xFF)).to(torch.int16).view(torch.bfloat16).float()
 device_delta=(wbits.to(torch.int16).view(torch.bfloat16).float()-esc_dec).contiguous()
 if not bool(torch.equal(device_delta.view(torch.int32),delta.contiguous().view(torch.int32))):
  return None
 return{"packed":packed,"base4":base*_XVJ_BASE4_REPLICATE,"rows":rows,"cols":cols,"wbits":wbits,
  "delta":delta.contiguous()}
def _xvj_cg_compress(w,rows_per_cta):
 n,k=w.shape
 bits=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hi,low=bits>>8,bits&0xFF
 e71,sign=hi&0x7F,hi>>7
 base,o=_xvj_exponent_window(e71)
 code=((sign<<3)|o).to(torch.uint8)
 esc=_xvj_escapes(e71,base)
 if int(esc.sum())>n*k//_XVJ_MAX_ESCAPE_DENOMINATOR:
  return None
 g=code.view(n,k//8,8)
 C=(g[:,:,0:4]|(g[:,:,4:8]<<4)).reshape(n,k//2).contiguous()
 L=low.to(torch.uint8).contiguous()
 rows,cols=esc.nonzero(as_tuple=True)
 dec=((((sign[rows,cols]<<7)|(base+o[rows,cols]))<<8)|low[rows,cols]).to(torch.int16).view(torch.bfloat16).float()
 wtrue=w[rows,cols].float()
 delta=(wtrue-dec).contiguous()
 if not bool(((dec+delta)==wtrue).all()):
  return None
 ncta=n//rows_per_cta
 cta=rows//rows_per_cta
 counts=torch.bincount(cta,minlength=ncta)
 pmax=int(counts.max())+1 if rows.numel()else 1
 start=torch.cumsum(counts,0)-counts
 pos=torch.arange(rows.numel(),device=w.device)-start[cta]+1
 tab=torch.zeros(ncta,pmax,2,dtype=torch.int32,device=w.device)
 tab[:,0,0]=counts.to(torch.int32)
 tab[cta,pos,0]=(((rows-cta*rows_per_cta)<<16)|cols).to(torch.int32)
 tab[cta,pos,1]=bits[rows,cols].to(torch.int32)
 return{"L":L,"C":C,"tab":tab.contiguous(),"pmax":pmax,"base4":base*_XVJ_BASE4_REPLICATE}
def _xvj_sk2_stream(tub,n_cfg,R,NT,NWR,WSK,UPW):
 dev=tub.device
 U=tub.shape[1]
 ups=WSK*UPW
 ar=lambda v:torch.arange(v,device=dev)
 s=ar(U//ups).view(-1,1,1,1,1)
 c=ar(n_cfg//R).view(1,-1,1,1,1)
 w=ar(NWR*WSK).view(1,1,-1,1,1)
 uu=ar(UPW).view(1,1,1,-1,1)
 nt=ar(NT).view(1,1,1,1,-1)
 tile=c*(R//8)+(w//WSK)*NT+nt
 unit=s*ups+(w%WSK)*UPW+uu
 return tub[tile,unit].contiguous()
def _xvj_sk2_smem(cfg,tokr,pmax):
 name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
 hl,nstage=_xvj_sk2_geom(cfg,tokr)
 toks=16*(2 if tokr==32 else 1)
 xby=WSK*UPW*tokr*128
 wby=NWR*WSK*UPW*NT*(2048 if hl else 768)
 sst=(xby+wby+1023)//1024*1024
 wst,xs=_XVJ_SK2_SPLIT.get(name,(nstage,0))
 ring=wst*wby+xs*xby if xs else nstage*sst
 nesc=1 if hl else((4 if xs>=4 else 3)if xs else min(4,nstage))
 rp=R+((40-(R%32))%32)
 return(1024+ring+16*(wst+xs)+32+nesc*((toks*(R+1)+3)//4*4)*4+((CL-1)*WSK*toks*rp*4 if CL>1 else 0)+pmax*8+128)
def _xvj_sk2_table(comp,cfg):
 name,layer,n_cfg,R,NT,NWR,WSK,UPW,NACC,CL=cfg
 stage_k=WSK*UPW*64
 if _XVJ_SK2_K[layer]%stage_k:
  raise ValueError("xvj sk2 stage width")
 heads=_XVJ_SK2_K[layer]//stage_k
 dev=comp["rows"].device
 rows,cols,wbits,delta=comp["rows"],comp["cols"],comp["wbits"],comp["delta"]
 keep=rows<n_cfg
 rows,cols,wbits,delta=rows[keep],cols[keep],wbits[keep],delta[keep]
 ncta=n_cfg//R
 cta=rows//R
 counts=torch.bincount(cta,minlength=ncta)
 nrec=int(counts.max().item())if rows.numel()else 0
 pmax=heads+nrec
 pmax+=pmax%2
 if _xvj_sk2_smem(cfg,32,pmax)>_XVJ_SK2_RING_SMEM_BUDGET_BYTES:
  return None
 order=torch.argsort(cta.long()*65536+cols.long())
 cta,rows,cols,wbits,delta=cta[order],rows[order],cols[order],wbits[order],delta[order].contiguous()
 start=torch.zeros(ncta+1,dtype=torch.long,device=dev)
 start[1:]=torch.cumsum(counts,0)
 slot=torch.arange(cta.numel(),device=dev)-start[cta]+heads
 stage=cols//stage_k
 ends=torch.cumsum(torch.bincount(cta*heads+stage,minlength=ncta*heads).view(ncta,heads),1)+heads
 tab=torch.zeros(ncta,pmax,2,dtype=torch.int32,device=dev)
 escape_bits=torch.zeros(ncta,pmax,dtype=torch.int32,device=dev)
 tab[:,0,0]=heads
 tab[:,1:heads,0]=ends[:,:-1].to(torch.int32)
 tab[:,:heads,1]=ends.to(torch.int32)
 tab[cta,slot,0]=(((rows%R)<<16)|cols).to(torch.int32)
 tab[cta,slot,1]=delta.view(torch.int32)
 escape_bits[cta,slot]=wbits.to(torch.int32)
 if not(torch.equal(tab[cta,slot,0],(((rows%R)<<16)|cols).to(torch.int32))
  and torch.equal(tab[cta,slot,1],delta.view(torch.int32))and torch.equal(escape_bits[cta,slot],wbits.to(torch.int32))
  and bool(((slot>=tab[cta,stage,0])&(slot<tab[cta,stage,1])).all())
  and bool((tab[:,1:heads,0]==tab[:,:heads-1,1]).all())and torch.equal(tab[:,heads-1,1],(counts+heads).to(torch.int32))
  and int(tab[:,heads-1,1].max())<=pmax):
  raise ValueError("xvj sk2 stage directory / delta / escape bits table round trip")
 return tab.contiguous(),escape_bits.contiguous(),pmax,nrec
def _xvj_rk_splits(m,nsm=132):
 ntt=(m+63)//64
 return max(1,min(_XVJ_RK_SPLITS[ntt],nsm//(4*ntt)))
def _xvj_cuda_source():
 skinny=_XVJ_CUDA_SRC.replace("@@MBAR@@",_XVJ_MBAR_HELPERS).replace("@@BODY@@","")
 src=skinny+_XVJ_MAP_SRC+_xvj_sk2_src(True)+_XVJ_CGEMV_SRC+_XVJ_RK_SRC
 if hashlib.sha256(src.encode()).hexdigest()!=_XVJ_CUDA_SHA256:
  raise ValueError("xvj CUDA text sha256 mismatch")
 return src
_XVJ_EXT=None
_XVJ_BUILD_ERROR=None
def _xvj_build():
 global _XVJ_EXT,_XVJ_BUILD_ERROR
 if _XVJ_EXT is not None:
  return _XVJ_EXT
 if _XVJ_BUILD_ERROR is not None:
  raise RuntimeError("xvj build refused earlier: "+_XVJ_BUILD_ERROR)
 try:
  if tuple(torch.cuda.get_device_capability())!=(9,0):
   raise ValueError("xvj needs sm_90a")
  t0=_v51_time.perf_counter()
  _XVJ_EXT=load_inline(name="xvj_vjeux5f9f7c7_"+_XVJ_CUDA_SHA256[:12],
   cpp_sources="#include <torch/extension.h>\n"+_XVJ_CPP_SRC,cuda_sources=_xvj_cuda_source(),
   functions=["sk2","cgemv","rk"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],
   no_implicit_headers=True,verbose=False,)
  print("XVJ build %.1fs"%(_v51_time.perf_counter()-t0),flush=True)
 except Exception as exc:
  _XVJ_BUILD_ERROR="%s: %s"%(type(exc).__name__,str(exc)[:160])
  raise
 return _XVJ_EXT
def _xvj_entry(tag,layer,m,launch,banks,fmt,n,k,max_esc):
 entry=_v51_nc_entry(tag,layer,m,launch,banks,fmt,n,k,torch.bfloat16)
 entry.update(codec=True,exact=True,family=tag,rows=int(n),max_esc=int(max_esc))
 return entry
def _xvj_sk2_cell(ext,ci,cfg,w):
 name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
 n,k=int(w.shape[0]),int(w.shape[1])
 if(n,k)!=(n_rows,_XVJ_SK2_K[layer])or w.dtype!=torch.bfloat16:
  return None
 comp=_xvj_sk2_compress(w.contiguous())
 if comp is None:
  return None
 table=_xvj_sk2_table(comp,cfg)
 if table is None:
  return None
 tab,escape_bits,pmax,max_esc=table
 stream=_xvj_sk2_stream(comp["packed"],n_rows,R,NT,NWR,WSK,UPW)
 b4=comp["base4"]
 del comp
 dbg=torch.zeros(2,dtype=torch.int32,device=w.device)
 def launch(x,out):
  ext.sk2(stream,x,out,tab,pmax,b4,x.shape[0],n,k,ci,_xvj_sk2_tokr(x.shape[0]),0,dbg)
 if not _v51_sel_onehot(launch,w,n,32):
  return None
 return _xvj_entry("xvj_sk2_"+name,layer,32,launch,{"stream":stream,"tab":tab,"escape_bits":escape_bits},
  "vj12sk2",n,k,max_esc)
def _xvj_sel_cells_sk2(weights):
 out={}
 for ci,cfg in enumerate(_XVJ_SK2_CONFIGS):
  name,layer=cfg[0],cfg[1]
  w=weights[layer]
  if not _v51_nc_ok(w,(cfg[2],_XVJ_SK2_K[layer]),torch.bfloat16)or not _v51_nc_cap(w.device):
   _v51_sel_note("xvj_%s:device"%name)
   continue
  try:
   entry=_xvj_sk2_cell(_xvj_build(),ci,cfg,w)
  except Exception as exc:
   if _v51_sel_is_fatal(exc):
    raise
   _v51_sel_note("xvj_%s:error:%s"%(name,type(exc).__name__))
   continue
  if entry is None:
   _v51_sel_note("xvj_%s:refused"%name)
   continue
  out[(layer,32)]=entry
 return out
def _xvj_o32_base(candidates,codecs,routes,selected,weights,refused):
 key=("o",32)
 pin=candidates.pop(key,None)
 if pin is None:
  return
 try:
  n=_v51_n("o",32,weights["o"])
  _v51_validate(pin["call"],weights["o"][:n],32,"o")
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  refused.append("11:raw:%s"%type(exc).__name__)
  return
 routes[key]=pin["call"]
 selected[key]=pin
 _v51_nc_note("xvj_o32base:b2o")
 sk2=codecs.get(key)
 if sk2 is not None:
  sk2["ab_base"]=pin["call"]
  if pin.get("general_call")is not None:
   sk2["general_call"]=pin["general_call"]
def _xvj_sel_cells_cgemv(weights):
 w=weights["unpooler"]
 if not _v51_nc_ok(w,(8192,4096),torch.bfloat16)or not _v51_nc_cap(w.device):
  return{}
 ext=_xvj_build()
 n,k=_XVJ_UNPOOLER_SLICE_ROWS,int(w.shape[1])
 rows,nth=_XVJ_CG_CONFIGS["unpooler"]
 ws=w[:n]
 cg=_xvj_cg_compress(ws.contiguous(),rows)
 if cg is None:
  return{}
 plane_l,plane_c,tab,pmax,b4=cg["L"],cg["C"],cg["tab"],cg["pmax"],cg["base4"]
 del cg
 max_esc=int(tab[:,0,0].max())
 def launch(x,out):
  ext.cgemv(plane_l,plane_c,x,tab,pmax,out,b4,rows,nth)
 if not _v51_sel_onehot(launch,ws,n,1):
  return{}
 return{("unpooler",1):_xvj_entry("xvj_cg","unpooler",1,launch,{"L":plane_l,"C":plane_c,"tab":tab},
  "vj12cg",n,k,max_esc)}
def _xvj_validate_od(fn,w,m,layer,dtype=torch.bfloat16):
 samples=_v51_inputs(m,w.shape[1],w.device,dtype)
 x=samples[0].clone()
 fn(x)
 torch.cuda.synchronize()
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  captured=fn(x)
 for sample in samples:
  x.copy_(sample)
  eager=fn(x).clone()
  _v51_check(eager,sample,w,layer)
  scale=float(eager.double().norm())
  for _ in range(3):
   graph.replay()
   torch.cuda.synchronize()
   _v51_check(captured,sample,w,layer)
   if not float((captured.double()-eager.double()).norm())<=1e-6*scale:
    raise ValueError("XVJ eager/replay drift")
 del graph,captured,samples,eager,x
def _xvj_nc_cells_rk(weights):
 w=weights["router"]
 if not _v51_nc_ok(w,(256,8192),torch.float32)or not _v51_nc_cap(w.device):
  return{}
 ext=_xvj_build()
 hi=w.to(torch.bfloat16)
 lo=(w-hi.float()).to(torch.bfloat16)
 wcat=torch.cat([hi,lo],dim=1).contiguous()
 del hi,lo
 zc=torch.zeros(8,dtype=torch.int32,device=w.device)
 nsm=torch.cuda.get_device_properties(w.device).multi_processor_count
 out={}
 for m in(128,256):
  splits=_xvj_rk_splits(m,nsm)
  def launch(x,y,_splits=splits):
   ext.rk(wcat,x,y,_splits,zc)
  entry=_v51_nc_entry("xvj_rk","router",m,launch,{"wcat":wcat},"raw-bf16-hlcat",256,8192,torch.float32)
  entry.update(family="xvj_rk",validate=_xvj_validate_od)
  out[("router",m)]=entry
 return out
_V57_QKV_PLANS={}
def _v57_qkv_share(out):
 p16,p32=_V57_QKV_PLANS.pop(16,None),_V57_QKV_PLANS.pop(32,None)
 e16,e32=out.get(("qkv_gate",16)),out.get(("qkv_gate",32))
 if p16 is None or p32 is None or e16 is None or e32 is None:
  return "absent"
 old,new=(p16["wp"],p16["esc"]),(p32["wp"],p32["esc"])
 if p16["fmt"]!=p32["fmt"]or p16["max_esc"]!=p32["max_esc"]:
  return "differ-plan"
 if any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device for a,b in zip(old,new)):
  return "differ-shape"
 if e16["banks"].get("wp")is not old[0]or e16["banks"].get("esc")is not old[1]:
  return "differ-bank"
 if not all(torch.equal(a,b)for a,b in zip(old,new)):
  return "differ-bytes"
 p16["wp"],p16["esc"]=new
 e16["banks"]["wp"],e16["banks"]["esc"]=new
 return "shared:%d"%sum(a.numel()*a.element_size()for a in old)
def _v51_build_candidates(weights):
 del _V51_SELECTED_NOTES[:]
 _V57_QKV_PLANS.clear()
 out={}
 for tag,builder in _V51_SEL_BUILDERS:
  try:
   part=builder(weights)
  except Exception as exc:
   if _v51_sel_is_fatal(exc):
    raise
   _v51_sel_note("%s:error:%s"%(tag,type(exc).__name__))
   continue
  for key,entry in part.items():
   if key in out:
    raise ValueError("V51 duplicate candidate %r"%(key,))
   out[key]=entry
  _v51_sel_note("%s:%s"%(tag,"ok"if part else "refused"))
  if tag=="qkv32_m32x":
   _v51_sel_note("qkvshare:"+_v57_qkv_share(out))
 _V57_QKV_PLANS.clear()
 del _L3QB_QKV_STATE[:]
 return out
_V51_NC_FATAL=("illegal memory access","device-side assert","misaligned address",
 "unspecified launch failure","launch failure","cuda error: launch failure",
 "illegal instruction","context is destroyed")
_V51_NC_NOTES=[]
_V51_NC_B2O_CFG=(32,128,8,1,1,1)
_V51_NC_RL_CFG=(256,64,5,7,1,1,1)
_V51_NC_RT_S=16
_V51_NC_RT_WK=8
_V51_QKV128_RED=9
_V51_NC_LT_BOARD=((128,"pooler"),(256,"pooler"),(128,"unpooler"),(256,"unpooler"),(256,"qkv_gate"))
def _v51_nc_fatal(exc):
 text=str(exc).lower()
 return any(tok in text for tok in _V51_NC_FATAL)
def _v51_nc_note(text):
 _V51_NC_NOTES.append(str(text))
def _v51_nc_recover(exc,tag):
 if _v51_nc_fatal(exc):
  raise
 _v51_nc_note("%s:%s"%(tag,type(exc).__name__))
def _v51_nc_cap(device):
 return torch.cuda.get_device_capability(device)==(9,0)
def _v51_nc_ok(w,shape,dtype):
 return(w is not None and bool(w.is_cuda)and w.dtype==dtype and w.ndim==2 and tuple(w.shape)==tuple(shape))
def _v51_nc_cur_stream():
 return torch.cuda.current_stream().cuda_stream
def _v51_nc_call(launch,tag,n,k,out_dtype,m):
 def call(x):
  if x.ndim!=2 or x.dtype!=torch.bfloat16 or x.shape[1]!=k:
   raise ValueError("V51 "+tag+" input contract")
  if m is not None and x.shape[0]!=m:
   raise ValueError("V51 "+tag+" batch")
  if not x.is_contiguous():
   x=x.contiguous()
  if x.data_ptr()%16:
   raise ValueError("V51 "+tag+" input alignment")
  out=torch.empty((x.shape[0],n),dtype=out_dtype,device=x.device)
  rc=launch(x,out)
  if rc:
   raise RuntimeError("V51 "+tag+" launch rc=%r"%(rc,))
  return out
 return call
def _v51_nc_entry(tag,layer,m,launch,banks,fmt,n,k,out_dtype):
 return{"call":_v51_nc_call(launch,tag,int(n),int(k),out_dtype,int(m)),"banks":dict(banks),"format":str(fmt),
  "codec":False,"exact":False,"name":"%s:%s%d"%(tag,layer,int(m)),"n":int(n),"k":int(k),}
def _v51_nc_launch_proj(fn,bank,index=0):
 def launch(x,out):
  return fn(index,x.data_ptr(),bank.data_ptr(),out.data_ptr(),x.shape[0],_v51_nc_cur_stream(),0)
 return launch
def _v51_nc_launch_id_w(fn,bank,index=0):
 def launch(x,out):
  return fn(index,bank.data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],_v51_nc_cur_stream(),0)
 return launch
def _v51_nc_launch_rt(fn,bank):
 def launch(x,out):
  return fn(bank.data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],_V51_NC_RT_S,_V51_NC_RT_WK,_v51_nc_cur_stream(),0)
 return launch
def _v51_nc_launch_plan(plan,index):
 def launch(x,out):
  return plan.run(x,out,index)
 return launch
def _v51_nc_cells_o(weights):
 w=weights["o"]
 if not _v51_nc_ok(w,(8192,1024),torch.bfloat16)or not _v51_nc_cap(w.device):
  return{}
 bank=pack_olayer(w.contiguous())
 out={}
 try:
  fn=b2o_build_olayer([_V51_NC_B2O_CFG]).r3_o32_o_direct_a_ol_launch
  b2o_launch=_v51_nc_launch_proj(fn,bank)
  out["o",32]=_v51_nc_entry("b2o","o",32,b2o_launch,{"wswz":bank},"raw-bf16-swz",8192,1024,torch.bfloat16)
  out["o",32]["general_call"]=_v51_nc_call(b2o_launch,"b2o-general",8192,1024,torch.bfloat16,None)
 except Exception as exc:
  _v51_nc_recover(exc,"b2o")
 try:
  fn=build_olayer([OLAYER_NEARBY_CONFIGS[128]]).ol_launch
  out["o",128]=_v51_nc_entry("olayer","o",128,_v51_nc_launch_proj(fn,bank),{"wswz":bank},
   "raw-bf16-swz",8192,1024,torch.bfloat16)
 except Exception as exc:
  _v51_nc_recover(exc,"olayer")
 try:
  fn=tt_v10_tune_build_rl([_V51_NC_RL_CFG]).rd24v32_launch
  out["o",256]=_v51_nc_entry("rl","o",256,_v51_nc_launch_proj(fn,bank),{"wswz":bank},
   "raw-bf16-swz",8192,1024,torch.bfloat16)
 except Exception as exc:
  _v51_nc_recover(exc,"rl")
 return out
def _v51_nc_cells_router(weights):
 w=weights["router"]
 if not _v51_nc_ok(w,(256,8192),torch.float32)or not _v51_nc_cap(w.device):
  return{}
 w=w.contiguous()
 out={}
 try:
  st=rt_prepare_routertail_candidates(weights)
  if st.get("enabled")and st.get("packed")is not None:
   out["router",16]=_v51_nc_entry("rt","router",16,_v51_nc_launch_rt(st["ext"].routertail_small,st["packed"]),
    {"whl":st["packed"]},"raw-bf16-hl",256,8192,torch.float32)
   e8=_v51_r8_v18_donor(w,st)
   if e8 is not None:
    out["router",8]=e8
  else:
   _v51_nc_note("rt:refused")
 except Exception as exc:
  _v51_nc_recover(exc,"rt")
 try:
  bank=pack_router(w,64)
 except Exception as exc:
  _v51_nc_recover(exc,"whl")
  return out
 try:
  cfg=ROUTER_CONFIGS[0]
  if tuple(cfg)!=(32,16,4,1,2,1):
   raise ValueError("V51 rr config drift %r"%(cfg,))
  fn=build_router([cfg]).rr_launch
  rr_launch=_v51_nc_launch_id_w(fn,bank)
  out["router",32]=_v51_nc_entry("rr","router",32,rr_launch,{"whl":bank},"raw-bf16-hl",256,8192,torch.float32)
  out["router",32]["general_call"]=_v51_nc_call(rr_launch,"rr-general",256,8192,torch.float32,None)
 except Exception as exc:
  _v51_nc_recover(exc,"rr")
 out.update(_l3rf_rt_cells(w,out))
 return out
def _v51_nc_lt_state(weights,keys):
 dev=weights["qkv_gate"].device
 ext=tt_lt__lt_build()
 if tt_lt__LT_H200_VERSION is not None and int(ext.version())!=int(tt_lt__LT_H200_VERSION):
  _v51_nc_note("lt:version")
  return None
 workspace=torch.empty(tt_lt__LT_WORKSPACE_BYTES,device=dev,dtype=torch.uint8)
 context=ext.Context(workspace)
 packed,plans={},{}
 for m,layer in keys:
  try:
   descriptor=tt_lt__LT_H200_FIXED.get((m,layer))
   if descriptor is None:
    _v51_nc_note("lt:%s%d:no-descriptor"%(layer,m))
    continue
   layout,epilogue,config=descriptor
   w=weights[layer].contiguous()
   n,k=int(w.shape[0]),int(w.shape[1])
   operand=w
   if layout>=2:
    if layer not in packed:
     packed[layer]=w.t().contiguous()
    operand=packed[layer]
   elif operand.data_ptr()!=weights[layer].data_ptr():
    _v51_nc_note("lt:%s%d:operand-copy"%(layer,m))
    continue
   plan=ext.Plan(context,operand,int(m),n,k,int(layout),int(epilogue))
   index=int(plan.restore(list(config)))
   if index<0 or list(plan.metadata()[index][:9])!=list(config):
    _v51_nc_note("lt:%s%d:descriptor"%(layer,m))
    continue
   warm_x=torch.zeros((int(m),k),device=dev,dtype=torch.bfloat16)
   warm_out=torch.empty((int(m),n),device=dev,dtype=torch.bfloat16)
   if plan.run(warm_x,warm_out,index)!=0:
    _v51_nc_note("lt:%s%d:warm"%(layer,m))
    continue
   plans[(m,layer)]=(plan,index,operand,int(layout),n,k)
   del warm_x,warm_out
  except Exception as exc:
   _v51_nc_recover(exc,"lt:%s%d"%(layer,m))
 torch.cuda.synchronize(dev)
 return{"ext":ext,"context":context,"workspace":workspace,"packed":packed,"plans":plans}
def _v51_nc_cells_lt(weights,keys):
 if not _v51_nc_cap(weights["qkv_gate"].device):
  return{}
 state=_v51_nc_lt_state(weights,keys)
 if state is None or not state["plans"]:
  return{}
 out={}
 for key in keys:
  item=state["plans"].get(key)
  if item is None:
   continue
  plan,index,operand,layout,n,k=item
  m,layer=key
  raw=layout==0
  out[layer,m]=_v51_nc_entry("lt0"if raw else "lt2",layer,m,_v51_nc_launch_plan(plan,index),
   {"w":operand}if raw else{"wt":operand},"raw-bf16-w"if raw else "raw-bf16-wt",n,k,torch.bfloat16)
 return out
def _v51_nc_cells_lt_board(weights):
 return _v51_nc_cells_lt(weights,_V51_NC_LT_BOARD)
_V51_NC_BUILDERS=(("o_swz",_v51_nc_cells_o),("router",_v51_nc_cells_router),("xvj_rk",_xvj_nc_cells_rk),
 ("lt_board",_v51_nc_cells_lt_board),)
def _v51_build_noncodec(weights):
 del _V51_NC_NOTES[:]
 out={}
 for tag,builder in _V51_NC_BUILDERS:
  try:
   part=builder(weights)
  except Exception as exc:
   if _v51_nc_fatal(exc):
    raise
   _v51_nc_note("%s:error:%s"%(tag,type(exc).__name__))
   continue
  for key,entry in part.items():
   if key in out:
    raise ValueError("V51 duplicate noncodec route %r"%(key,))
   out[key]=entry
  _v51_nc_note("%s:%d"%(tag,len(part)))
 return out
_V51Q_FATAL=("illegal memory access","device-side assert","misaligned address",
 "unspecified launch failure","cuda error: launch failure","illegal instruction","context is destroyed")
_V51Q_REFUSAL=""
def _v51q_fatal(exc):
 text=str(exc).lower()
 return any(token in text for token in _V51Q_FATAL)
_V51_R8_V18_BAND=(2,8)
_V51_R8_V18_S=_V51_NC_RT_S
_V51_R8_V18_WK=_V51_NC_RT_WK
_V51_R8_V18_BYTES=8_388_608
_V51_R8_V18_ELEMS=4_194_304
def _v51_r8_v18_state_ok(w,st):
 if not isinstance(st,dict)or not st.get("enabled"):
  return False
 packed=st.get("packed")
 if packed is None or not torch.is_tensor(packed):
  return False
 if packed.dtype!=torch.bfloat16 or packed.numel()!=_V51_R8_V18_ELEMS:
  return False
 if(tuple(packed.shape)!=(1,16,16,8,8,32,8)or not packed.is_contiguous()or packed.device!=w.device):
  return False
 if packed.element_size()*packed.numel()!=_V51_R8_V18_BYTES:
  return False
 ext=st.get("ext")
 return ext is not None and hasattr(ext,"routertail_small")
def _v51_r8_v18_donor(w,st):
 if _V51_ONEBANK:
  return None
 if w is None or w.dtype!=torch.float32 or tuple(w.shape)!=(256,8192):
  return None
 if not _v51_r8_v18_state_ok(w,st):
  return None
 if(_V51_R8_V18_S,_V51_R8_V18_WK)!=(16,8):
  raise ValueError("V51 r8 image/launch geometry drift")
 launch=_v51_nc_launch_rt(st["ext"].routertail_small,st["packed"])
 return{"call":_v51_nc_call(launch,"rt:router8",256,8192,torch.float32,None),
  "banks":{"whl":st["packed"]},"format":"raw-bf16-hl","codec":False,"exact":False,"name":"rt:router8","n":256,"k":8192}
def _v51_r8_v18_adapter(donor_call,raw_call,band=_V51_R8_V18_BAND):
 lo,hi=band
 def call_or_raw(x,_donor=donor_call,_raw=raw_call):
  if(x.ndim==2 and x.dtype==torch.bfloat16 and x.shape[1]==8192 and lo<=int(x.shape[0])<=hi):
   return _donor(x)
  return _raw(x)
 return call_or_raw
def _v51_rt8_onehot(call,w,chunk=8):
 lo,hi=_V51_R8_V18_BAND
 if not lo<=chunk<=hi:
  raise ValueError("V51 rt8 gate chunk %r outside %d..%d"%(chunk,lo,hi))
 if w is None or w.dtype!=torch.float32 or tuple(w.shape)!=(256,8192):
  raise ValueError("V51 rt8 gate weight contract")
 dev=w.device
 cols=int(w.shape[1])
 x=torch.zeros((chunk,cols),dtype=torch.bfloat16,device=dev)
 sel=torch.arange(chunk,device=dev)
 rd_all=torch.empty(cols,dtype=torch.float64,device=dev)
 rr_all=torch.empty(cols,dtype=torch.float64,device=dev)
 sq_num=torch.zeros((),dtype=torch.float64,device=dev)
 sq_den=torch.zeros((),dtype=torch.float64,device=dev)
 mx_abs=torch.zeros((),dtype=torch.float64,device=dev)
 finite=torch.ones((),dtype=torch.bool,device=dev)
 for c in range(0,cols,chunk):
  k=min(chunk,cols-c)
  x.zero_()
  x[sel[:k],sel[:k]+c]=1.0
  y=call(x[:k])
  ref=w[:,c:c+k].t().to(torch.float32).double()
  if(not isinstance(y,torch.Tensor)or tuple(y.shape)!=(k,256)or y.dtype!=torch.float32):
   return{"ok":False,"why":"shape/dtype","col":c,"err":float("nan"),
    "row_ratio":float("nan"),"probe":float("nan"),"max_abs":float("nan"),
    "cols":cols,"chunk":chunk,"tol":1e-4,"row_tol":5e-4,"probe_tol":1e-3}
  yv=y.double()
  finite=finite&torch.isfinite(yv).all()
  diff=yv-ref
  rd_all[c:c+k]=diff.norm(dim=-1)
  rr_all[c:c+k]=ref.norm(dim=-1)
  sq_num=sq_num+(diff*diff).sum()
  sq_den=sq_den+(ref*ref).sum()
  mx_abs=torch.maximum(mx_abs,diff.abs().max())
 err=float(sq_num.sqrt()/sq_den.sqrt().clamp(min=1e-12))
 floor=(0.1*rr_all.mean()).clamp(min=1e-12)
 row_ratio=float((rd_all/torch.maximum(rr_all,floor)).max())
 probe=float((rd_all/rr_all.clamp(min=1e-30)).max())
 worst=int((rd_all/torch.maximum(rr_all,floor)).argmax())
 tol=1e-4
 ok=bool(finite)and err<=tol and row_ratio<=5.0*tol and probe<=1e-3
 return{"ok":ok,"cols":cols,"chunk":chunk,"worst_col":worst,"err":err,"row_ratio":row_ratio,"probe":probe,
  "max_abs":float(mx_abs),"tol":tol,"row_tol":5.0*tol,"probe_tol":1e-3}
from types import MappingProxyType as _V51Frozen
import math as _v51_math
import time as _v51_time
_V51_ONEBANK=False
_V51_LAYERS=("qkv_gate","o","pooler","unpooler","router")
_V51_BATCHES=(1,16,32,8,128,256)
_V51_CODEC_IDX=(0,1,2,3,5,6,7,8,10,11,12,13,15,16,17,18)
_V51_FROZEN_CODEC_IDX=(0,1,2,3,5,6,7,8,10,11,12,13,15,16,17,18)
_V51_FROZEN_RAW_IDX=()
_V51_ROUNDS=24
_V51_MARGIN=1.02
_V51_GATE=int(300e-6*1.98e9)
_V51_ROUTER_SMALL_M=(2,8)
_V51_ROUTER_GENERAL_M=(9,256)
_V51_UNPOOL_BAND_M=(17,31)
_V52_NEARBY_QUALIFIED=(("qkv_gate",4,"qkv_small"),("qkv_gate",24,"qkv_wide"),("o",12,"o_general"))
def _v51_n(layer,m,w):
 return 1024 if layer=="unpooler"and m<=8 else w.shape[0]
def _v51_fatal(exc):
 text=str(exc).lower()
 return any(token in text for token in("illegal memory access","device-side assert","misaligned address",
  "unspecified launch failure","cuda error: launch failure","illegal instruction","context is destroyed"))
def _v51_mid(values):
 seq=sorted(values)
 half=len(seq)//2
 return seq[half]if len(seq)%2 else 0.5*(seq[half-1]+seq[half])
def _v51_check(y,x,w,layer):
 ref=(x.double()@w.double().T).to(torch.float32 if layer=="router"else torch.bfloat16)
 if not isinstance(y,torch.Tensor)or y.shape!=ref.shape or y.dtype!=ref.dtype:
  raise ValueError("V51 shape/dtype")
 out=y.double()
 if not bool(torch.isfinite(out).all()):
  raise ValueError("V51 output nonfinite")
 r=ref.double()
 diff=out-r
 tol=1e-4 if layer=="router"else 1e-2
 err=float(diff.norm()/r.norm().clamp(min=1e-12))
 rd=diff.reshape(-1,r.shape[-1]).norm(dim=-1)
 rr=r.reshape(-1,r.shape[-1]).norm(dim=-1)
 floor=(0.1*rr.mean()).clamp(min=1e-12)
 if not _v51_math.isfinite(err)or err>tol or float((rd/torch.maximum(rr,floor)).max())>5.0*tol:
  raise ValueError("V51 FP64 compare")
 rows=((x!=0).sum(-1)==1).nonzero().flatten()
 if len(rows):
  probe=(y[rows].double()-ref[rows].double()).norm(dim=-1)
  probe/=ref[rows].double().norm(dim=-1).clamp(min=1e-30)
  if float(probe.max())>1e-3:
   raise ValueError("V51 probe compare")
def _v51_inputs(m,k,dev,dtype=torch.bfloat16):
 gen=torch.Generator(device=dev).manual_seed(91823+m)
 normal=torch.randn((m,k),device=dev,generator=gen).to(dtype)
 fresh=torch.randn((m,k),device=dev,generator=gen).to(dtype)
 outliers=torch.randn((m,k),device=dev,generator=gen)
 outliers[:,::97]*=30.0
 sparse=torch.zeros((m,k),device=dev,dtype=dtype)
 cols=(torch.arange(m,device=dev)*131+17)%k
 sparse.scatter_(1,cols[:,None],32.0)
 return(normal,fresh,outliers.to(dtype),sparse,torch.zeros_like(normal))
def _v51_validate(fn,w,m,layer,dtype=torch.bfloat16):
 samples=_v51_inputs(m,w.shape[1],w.device,dtype)
 x=samples[0].clone()
 fn(x)
 torch.cuda.synchronize()
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  captured=fn(x)
 for sample in samples:
  x.copy_(sample)
  eager=fn(x).clone()
  _v51_check(eager,sample,w,layer)
  for _ in range(3):
   graph.replay()
   torch.cuda.synchronize()
   if not torch.equal(captured,eager):
    raise ValueError("V51 eager/replay mismatch")
 del graph,captured,samples,eager,x
def _v51_ab(codec,raw,w,m,eviction,flush_out):
 x=torch.randn((m,w.shape[1]),device=w.device,dtype=torch.bfloat16,
  generator=torch.Generator(device=w.device).manual_seed(9100+m))
 fns={"raw":raw,"codec":codec}
 graphs,outputs={},{}
 for tag,fn in fns.items():
  fn(x)
  torch.cuda.synchronize()
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
   outputs[tag]=fn(x)
  graph.replay()
  torch.cuda.synchronize()
  graphs[tag]=graph
 events={tag:(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))for tag in fns}
 samples={tag:[]for tag in fns}
 names=list(fns)
 for run in range(_V51_ROUNDS):
  shift=run%len(names)
  order=names[shift:]+names[:shift]
  if(run//len(names))%2:
   order=order[::-1]
  for tag in order:
   torch.cuda._sleep(_V51_GATE)
   torch.sum(eviction,dim=0,out=flush_out)
   events[tag][0].record()
   graphs[tag].replay()
   events[tag][1].record()
  torch.cuda.synchronize()
  for tag in names:
   samples[tag].append(events[tag][0].elapsed_time(events[tag][1])*1000.0)
 if any(t<=0 or not _v51_math.isfinite(t)for seq in samples.values()for t in seq):
  raise ValueError("V51 invalid timing")
 ratio=_v51_mid([a/b for a,b in zip(samples["codec"],samples["raw"])])
 result=(ratio,_v51_mid(samples["codec"]),_v51_mid(samples["raw"]))
 graphs.clear()
 outputs.clear()
 del graph,events,x
 return result
def _v51_banks(weights,selected,router_split=None):
 banks={layer:{}for layer in _V51_LAYERS}
 for layer,w in weights.items():
  banks[layer]["raw"]=("raw-fp32"if layer=="router"else "raw-bf16",w)
 if router_split is not None:
  if _V51_ONEBANK:
   raise ValueError("V51 onebank stock split image")
  banks["router"]["stock_hi_t"]=("raw-bf16-hiT",router_split[0])
  banks["router"]["stock_lo_t"]=("raw-bf16-loT",router_split[1])
 for(layer,m),entry in selected.items():
  for name,tensor in entry["banks"].items():
   if(_V51_ONEBANK and tensor.untyped_storage().data_ptr()!=weights[layer].untyped_storage().data_ptr()):
    raise ValueError("V51 onebank non-alias weight image")
   banks[layer]["M%d.%s"%(m,name)]=(entry["format"],tensor)
 pieces=[]
 count=total=0
 for layer in _V51_LAYERS:
  seen=set()
  for name,(fmt,tensor)in banks[layer].items():
   ptr=tensor.data_ptr()
   key=(ptr,tensor.numel()*tensor.element_size())
   if key in seen:
    continue
   seen.add(key)
   count+=1
   total+=key[1]
   pieces.append("%s/%s:%s:%d:%d"%(layer,name,fmt,key[1],ptr))
 return("V51 banks mode=%s "%("onebank"if _V51_ONEBANK else "board")+";".join(pieces),count,total)
def prepare(weights):
 start=_v51_time.perf_counter()
 weights={layer:weights[layer]for layer in _V51_LAYERS}
 dev=weights["qkv_gate"].device
 if(set(_V51_FROZEN_CODEC_IDX)&set(_V51_FROZEN_RAW_IDX)
  or set(_V51_FROZEN_CODEC_IDX+_V51_FROZEN_RAW_IDX)!=set(_V51_CODEC_IDX)):
  raise ValueError("V51 frozen codec/raw partition")
 router_split=None
 if not _V51_ONEBANK:
  hi=weights["router"].to(torch.bfloat16)
  router_split=(hi.t().contiguous(),(weights["router"]-hi.float()).to(torch.bfloat16).t().contiguous())
  del hi
 raw=_v51_raw_builder(weights,_v51_n,_V51_ONEBANK,router_split=router_split)
 routes,selected,decisions,refused={},{},[],[]
 for m in _V51_BATCHES:
  for layer in _V51_LAYERS:
   key=(layer,m)
   n=_v51_n(layer,m,weights[layer])
   _v51_validate(raw[key],weights[layer][:n],m,layer)
   routes[key]=raw[key]
   if layer=="router"and m==8:
    for tap_m in(2,4,7,8):
     if tap_m!=8:
      _v51_validate(raw[key],weights[layer][:n],tap_m,layer)
     _v51_validate(raw[key],weights[layer][:n],tap_m,layer,dtype=torch.float32)
 candidates=_v51_build_noncodec(weights)
 eviction=flush_out=None
 if not _V51_ONEBANK:
  codecs=_v51_build_candidates(weights)
  _xvj_o32_base(candidates,codecs,routes,selected,weights,refused)
  if candidates.keys()&codecs.keys():
   raise ValueError("V51 duplicate noncodec/codec route")
  candidates.update(codecs)
  del codecs
  try:
   q12=_v51_q12_candidate(weights["qkv_gate"])
   if q12 is not None:
    candidates[("qkv_gate",1)]=q12
   del q12
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   candidates.pop(("qkv_gate",1),None)
  eviction=torch.zeros(128*1024*1024//4,dtype=torch.int32,device=dev)
  flush_out=torch.empty((),dtype=torch.int64,device=dev)
 kept=dropped=0
 for idx in range(30):
  layer,m=_V51_LAYERS[idx%5],_V51_BATCHES[idx//5]
  key=(layer,m)
  entry=candidates.pop(key,None)
  is_codec_cell=idx in _V51_CODEC_IDX
  if idx in _V51_FROZEN_RAW_IDX:
   if entry is not None:
    raise ValueError("V51 unexpected candidate for frozen-raw cell %d"%idx)
   dropped+=1
   decisions.append("%d:raw:%s"%(idx,"onebank"if _V51_ONEBANK else "frozen"))
   continue
  if entry is None:
   if is_codec_cell:
    dropped+=1
    decisions.append("%d:raw:%s"%(idx,"onebank"if _V51_ONEBANK else "refused"))
   continue
  try:
   if entry["codec"]and idx not in _V51_FROZEN_CODEC_IDX:
    raise ValueError("V51 codec outside frozen-codec set")
   n=_v51_n(layer,m,weights[layer])
   if idx==19:
    entry["call"]=_v51_r8_v18_adapter(entry["call"],raw[key])
    entry["name"]="rt:router8+raw"
    onehot=_v51_rt8_onehot(entry["call"],weights[layer])
    print("V51 r8onehot cols=%d err=%.9g row=%.9g probe=%.9g maxabs=%.9g"%
     (onehot["cols"],onehot["err"],onehot["row_ratio"],onehot["probe"],onehot["max_abs"]),flush=True)
    if not onehot["ok"]:
     raise ValueError("V51 router8 one-hot refusal")
    for small_m in range(2,9):
     if small_m!=8:
      entry.get("validate",_v51_validate)(entry["call"],weights[layer],small_m,layer)
     entry.get("validate",_v51_validate)(entry["call"],weights[layer],small_m,layer,dtype=torch.float32)
   entry.get("validate",_v51_validate)(entry["call"],weights[layer][:n],m,layer)
   if is_codec_cell and entry["codec"]:
    if not entry.get("exact",False):
     raise ValueError("V51 missing whole-image certificate")
    ab_base=entry.get("ab_base",raw[key])
    ratio,codec_us,raw_us=_v51_ab(entry["call"],ab_base,weights[layer][:n],m,eviction,flush_out)
    accept=ratio<=_V51_MARGIN
    decisions.append("%d:%s:%.17g:%.17g/%.17g"%(idx,"codec"if accept else "raw",ratio,codec_us,raw_us))
   else:
    accept=not is_codec_cell
    if is_codec_cell:
     decisions.append("%d:raw:pack-refused"%idx)
   if accept:
    routes[key]=entry["call"]
    selected[key]=entry
   if is_codec_cell:
    kept+=int(accept)
    dropped+=int(not accept)
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   if is_codec_cell:
    dropped+=1
    decisions.append("%d:raw:%s"%(idx,type(exc).__name__))
   else:
    if entry is not None and entry.get("family")=="l1s19o_nc":
     print("OKC FALLBACK s19 l1s19o admission refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
    if entry is not None and entry.get("family")=="l1s19o_nc16":
     print("OKC FALLBACK s9 l1s19o admission refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
    if entry is not None and entry.get("family")=="l1s19o_nc32":
     print("OKC FALLBACK s14 l1s19o admission refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
    refused.append("%d:raw:%s"%(idx,type(exc).__name__))
  finally:
   del entry
 if candidates:
  raise ValueError("V51 unconsumed candidate route")
 if kept+dropped!=len(_V51_CODEC_IDX)or len(decisions)!=len(_V51_CODEC_IDX):
  raise ValueError("V51 incomplete codec admission")
 unpool_band=None
 unpool_entry=selected.get(("unpooler",32))
 if unpool_entry is not None and unpool_entry["codec"]and unpool_entry.get("family")=="m32w":
  try:
   for band_m in(17,24,31):
    _v51_validate(unpool_entry["call"],weights["unpooler"],band_m,"unpooler")
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   refused.append("ub:%s"%type(exc).__name__)
  else:
   unpool_band=_V51_UNPOOL_BAND_M
   for band_m in range(unpool_band[0],unpool_band[1]+1):
    routes[("unpooler",band_m)]=unpool_entry["call"]
 router_general=None
 rr_entry=selected.get(("router",32))
 if rr_entry is not None and rr_entry.get("general_call")is not None:
  try:
   for general_m in(9,12,24,33,48,63,64,65,96,127,128,129,192,200,255,256):
    _v51_validate(rr_entry["general_call"],weights["router"],general_m,"router")
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   refused.append("rgen:%s"%type(exc).__name__)
  else:
   router_general=rr_entry["general_call"]
 qkv_small=qkv_wide=o_general=None
 qkv8_entry=selected.get(("qkv_gate",8))
 if qkv8_entry is not None and qkv8_entry.get("general_call")is not None:
  try:
   if not _v51_sel_onehot(qkv8_entry["general_launch"],weights["qkv_gate"],2304,4):
    raise ValueError("V52 qkv small one-hot refusal")
   for general_m in range(2,8):
    _v51_validate(qkv8_entry["general_call"],weights["qkv_gate"],general_m,"qkv_gate")
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   refused.append("qkvg8:%s"%type(exc).__name__)
  else:
   qkv_small=qkv8_entry["general_call"]
 qkv32_entry=selected.get(("qkv_gate",32))
 if qkv32_entry is not None:
  try:
   for general_m in(17,24,31):
    _v51_validate(qkv32_entry["call"],weights["qkv_gate"],general_m,"qkv_gate")
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   refused.append("qkvg32:%s"%type(exc).__name__)
  else:
   qkv_wide=qkv32_entry["call"]
 o_entry=selected.get(("o",32))
 if o_entry is not None and o_entry.get("general_call")is not None:
  try:
   for general_m in(9,12,17,24,31,33,48,63):
    _v51_validate(o_entry["general_call"],weights["o"],general_m,"o")
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   refused.append("ogen:%s"%type(exc).__name__)
  else:
   o_general=o_entry["general_call"]
 _nearby_calls={"qkv_small":qkv_small,"qkv_wide":qkv_wide,"o_general":o_general}
 for layer,alias_m,which in _V52_NEARBY_QUALIFIED:
  general_call=_nearby_calls[which]
  if general_call is not None and(layer,alias_m)not in routes:
   routes[(layer,alias_m)]=general_call
 _l3rf_m1=_l3rf_m1_route(weights["router"],routes[("router",1)])
 if _l3rf_m1 is not None:
  routes[("router",1)]=_l3rf_m1
 bank_line,bank_count,bank_bytes=_v51_banks(weights,selected,router_split)
 routes=_V51Frozen(routes)
 state={"weights":weights,"routes":routes,"selected":selected,"admission":tuple(decisions),"router_split":router_split,
  "unpooler_band":unpool_band,"router_general":router_general,"uz13_refusal":_UZ13_REFUSAL,"uz12_refusal":_UZ12_REFUSAL}
 del unpool_entry,rr_entry,qkv8_entry,qkv32_entry,o_entry
 del candidates,raw,eviction,flush_out
 torch.cuda.synchronize()
 elapsed=_v51_time.perf_counter()-start
 print(bank_line,flush=True)
 print(_v51_raw_marker(_V51_ONEBANK),flush=True)
 print("V51 noncodec "+" ".join(_V51_NC_NOTES+refused),flush=True)
 if not _V51_ONEBANK:
  print("V51 build "+" ".join(_V51_SELECTED_NOTES),flush=True)
  if _V51Q_REFUSAL:
   print("V51 Q12p raw "+_V51Q_REFUSAL,flush=True)
 print("V51 admission "+" ".join(decisions),flush=True)
 print("V51 routes "+" ".join("%d:%s"%(idx,selected.get((_V51_LAYERS[idx%5],_V51_BATCHES[idx//5]),{}).get("name","raw"))
  for idx in range(30)),flush=True)
 print("V51 prepare %.3fs"%elapsed,flush=True)
 ports="0,3,4"if("qkv_gate",1)in selected else "3,4"
 adm_tokens=[]
 for decision in decisions:
  parts=decision.split(":")
  idx=int(parts[0])
  if _V51_ONEBANK or idx in _V51_FROZEN_RAW_IDX:
   adm_tokens.append("%dR-"%idx)
   continue
  choice="C"if parts[1]=="codec"else "R!"
  try:
   detail="%.4f"%float(parts[2])
  except ValueError:
   detail="-"+parts[2][:10]
  adm_tokens.append(str(idx)+choice+detail)
 r8_raw_token="stock"
 r8_token=("v18rt-s%dw%d"%(_V51_NC_RT_S,_V51_NC_RT_WK)if("router",8)in selected else r8_raw_token)
 ub_token="17-31"if unpool_band is not None else "-"
 rg_token="9-256"if router_general is not None else "stock"
 fence_tokens=(["q12p:c"]if("qkv_gate",1)in selected else[])+(["uz13:p"]if selected.get(("unpooler",32),{}).get("family")=="uz13"else[])+(["uz12:p"]if selected.get(("pooler",32),{}).get("family")=="uz12"else[])
 fence_token=",".join(fence_tokens)or "-"
 epi20_token="r%d"%_V51_QKV128_RED if("qkv_gate",128)in selected else "raw"
 qkvg_token=",".join(token for call,token in((qkv_small,"2-8"),(qkv_wide,"17-31"))if call is not None)or "-"
 ogen_token="9-63"if o_general is not None else "-"
 nearby_token=",".join("%s:%d"%(layer,alias_m)for layer,alias_m,_which in _V52_NEARBY_QUALIFIED
  if(layer,alias_m)in routes)or "-"
 print("V51 cod=%d/%d fence=%s ports=%s mode=%s bank=%d/%d r8=%s r8raw=%s ub=%s rg=%s qkvg=%s ogen=%s nearby=%s frz=%d/%d adm=%s epi20=%s"%
  (kept,dropped,fence_token,ports,"onebank"if _V51_ONEBANK else "board",bank_count,bank_bytes,r8_token,r8_raw_token,
  ub_token,rg_token,qkvg_token,ogen_token,nearby_token,
  len(_V51_FROZEN_CODEC_IDX),len(_V51_FROZEN_RAW_IDX),",".join(adm_tokens),epi20_token),flush=True)
 return state
def kernel_fn(data,state):
 x,cfg=data["x"],data["config"]
 layer=cfg["layer"]
 w=state["weights"][layer]
 expected_n=_v51_n(layer,x.shape[0],w)
 key=(layer,x.shape[0])
 fn=state["routes"].get(key)
 if(fn is not None and cfg["n"]==expected_n and x.shape[1]==w.shape[1]
  and(x.dtype==torch.bfloat16 or(layer=="router"and x.shape[0]==8 and x.dtype==torch.float32))
  and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
  return fn(x)
 if(layer=="router"and cfg["n"]==expected_n and x.shape[1]==w.shape[1]
  and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
  if(_V51_ROUTER_SMALL_M[0]<=x.shape[0]<=_V51_ROUTER_SMALL_M[1]and x.dtype in(torch.bfloat16,torch.float32)):
   return state["routes"][("router",8)](x)
  if(_V51_ROUTER_GENERAL_M[0]<=x.shape[0]<=_V51_ROUTER_GENERAL_M[1]
   and x.dtype==torch.bfloat16 and state["router_general"]is not None):
   return state["router_general"](x)
 if layer in("unpooler","pooler"):
  return _uz13_stock_bf16(x,w[:cfg["n"]],None)
 if layer!="router":
  return F.linear(x,w[:cfg["n"]])
 return _v51_raw(x,w[:cfg["n"]],layer,router_split=state["router_split"])
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as _uz13_stock_bf16
_UZ13_REFUSAL=None
_UZ12_REFUSAL=None
_L3RF_CUDA = r'''// L3RF: router kernels on the packed FP32 router image (BF16 hi + lo pair, FP32 accumulation)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define L3D __device__ __forceinline__
L3D uint4 l3_ldw(const uint4* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
L3D uint4 l3_ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
L3D void l3_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
L3D void l3_dec(uint32_t l0, uint32_t l1, uint32_t n, uint32_t base4, uint32_t* a) {
  const uint32_t ha = (n & 0x87878787u) + base4;
  const uint32_t hb = (__funnelshift_r(n, n, 4) & 0x87878787u) + base4;
  a[0] = __byte_perm(l0, ha, 0x5140); a[1] = __byte_perm(l0, ha, 0x7362);
  a[2] = __byte_perm(l1, hb, 0x5140); a[3] = __byte_perm(l1, hb, 0x7362);
}
L3D float l3_corr(float xv, uint32_t vals) {   // x*true - x*decoded; both products are exact in FP32
  return fmaf(xv, __uint_as_float(vals & 0xffff0000u), -(xv * __uint_as_float(vals << 16)));
}

template <bool HLC, int WARPS>
__global__ __launch_bounds__(WARPS * 32, 1) void l3rf_m1_kernel(const uint4* __restrict__ wq,
                                                                const __nv_bfloat16* __restrict__ x,
                                                                const uint2* __restrict__ esc, float* __restrict__ out,
                                                                uint32_t bh, uint32_t bl) {
  constexpr int KW = 8192 / WARPS, T = KW / 128, NN = T / 2, NS = HLC ? NN + T : 2 * T, CAP = 64;
  static_assert(T == 2 || T == 4, "2 or 4 k-steps per warp");
  const int tx = threadIdx.x, wp = tx >> 5, lane = tx & 31, g = lane >> 2, q = lane & 3, b = blockIdx.x;
  uint4 wr[NS];
  const unsigned char* cta = (const unsigned char*)wq + (size_t)b * (WARPS * NS * 512 + CAP * 8);
  const uint4* src = (const uint4*)(cta + wp * NS * 512) + lane;
#pragma unroll
  for (int s = 0; s < NS; ++s) wr[s] = l3_ldw(src + s * 32);
  const __nv_bfloat16* xs = x + wp * KW + g * (KW / 8) + q * 4 * T;
  uint32_t xw[2 * T];
#pragma unroll
  for (int h = 0; h < T / 2; ++h) {
    const uint4 xv = l3_ldx(xs + 8 * h);
    xw[4 * h] = xv.x; xw[4 * h + 1] = xv.y; xw[4 * h + 2] = xv.z; xw[4 * h + 3] = xv.w;
  }
  uint2 rec = make_uint2(0u, 0u);
  float xe = 0.f;
  if (HLC && tx < CAP) {
    rec = ((const uint2*)(cta + WARPS * NS * 512))[tx];
    xe = __bfloat162float(x[rec.x & 0x1fffu]);
  }
  float c[2][2][4] = {};
#pragma unroll
  for (int t = 0; t < T; ++t) {
    uint32_t ah[4], al[4];
    const uint4 nw = wr[t >> 1];
    l3_dec(wr[NN + t].x, wr[NN + t].y, (t & 1) ? nw.z : nw.x, bh, ah);
    l3_dec(wr[NN + t].z, wr[NN + t].w, (t & 1) ? nw.w : nw.y, bl, al);
    l3_mma(c[t & 1][0], ah, xw[2 * t], xw[2 * t + 1]);
    l3_mma(c[t & 1][1], al, xw[2 * t], xw[2 * t + 1]);
  }
  float d[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = (c[0][0][i] + c[1][0][i]) + (c[0][1][i] + c[1][1][i]);
  const bool diag = q == (g >> 1), odd = g & 1;
  float v0 = diag ? (odd ? d[1] : d[0]) : 0.f, v1 = diag ? (odd ? d[3] : d[2]) : 0.f;
  if (HLC && tx < CAP) {
    const float cv = l3_corr(xe, rec.y);
    if (rec.x & 0x2000u) v1 += cv; else v0 += cv;
  }
#pragma unroll
  for (int mk = 16; mk >= 1; mk >>= 1) {
    v0 += __shfl_xor_sync(0xffffffffu, v0, mk);
    v1 += __shfl_xor_sync(0xffffffffu, v1, mk);
  }
  __shared__ float part[WARPS][2];
  if (lane == 0) { part[wp][0] = v0; part[wp][1] = v1; }
  __syncthreads();
  if (tx < 2) {
    float s = part[0][tx];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) s += part[w][tx];
    out[b * 2 + tx] = s;
  }
}

int l3rf_m1_launch(int hlc, int64_t w, int64_t x, int64_t esc, int64_t out, int bh, int bl, int64_t stream) {
  cudaStream_t st = (cudaStream_t)stream;
  const uint4* wp = (const uint4*)w; const __nv_bfloat16* xp = (const __nv_bfloat16*)x; const uint2* ep = (const uint2*)esc;
  float* op = (float*)out;
  if (hlc != 1) return -97;
  l3rf_m1_kernel<true, 16><<<128, 512, 0, st>>>(wp, xp, ep, op, (uint32_t)bh, (uint32_t)bl);
  return (int)cudaGetLastError();
}

L3D uint32_t l3_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
L3D void l3_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b) : "memory");
}
L3D uint32_t l3_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(a), "r"(r)); return b; }
L3D void l3_add(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

template <int MT, int S, int WK>
__global__ __launch_bounds__(WK * 32 + 32, 3) void l3rf_rt_kernel(const uint4* __restrict__ wq,
                                                                const __nv_bfloat16* __restrict__ x,
                                                                const uint2* __restrict__ esc, float* __restrict__ out,
                                                                int m, uint32_t bh, uint32_t bl) {
  constexpr int NI = MT * 32, P = 4, OWN = NI / P, PARTS = S, CAP = 32, R = 6;
  static_assert(128 / S / WK == 1 && MT * 8 <= 32 && NI <= WK * 32, "one 64-k unit per warp");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rank = blockIdx.x % S, row = blockIdx.x / S * 16;
  const unsigned char* cta = (const unsigned char*)wq + (size_t)(rank * 16 + row / 16) * (WK * 6 * 512 + CAP * 8);
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv = (float4*)sm;
  float4* part = recv + PARTS * OWN;
  float4* corr = part + WK * NI;
  uint4* xs = (uint4*)(corr + R * NI);   // B fragments [warp][n][h][lane]
  const uint32_t rb = l3_smem(xs + WK * MT * 2 * 32);
  uint4 wr[6];
  uint4 xx[MT][2];
  uint2 rec = make_uint2(0u, 0u);
  if (warp < WK) {
    const uint4* src = (const uint4*)(cta + warp * 6 * 512) + lane;
#pragma unroll
    for (int s = 0; s < 6; ++s) wr[s] = l3_ldw(src + s * 32);
#pragma unroll
    for (int n = 0; n < MT; n++) {
      const __nv_bfloat16* p = x + min(n * 8 + (lane >> 2), m - 1) * 8192 + (rank * WK + warp) * 64 + (lane & 3) * 16;
#pragma unroll
      for (int h = 0; h < 2; h++) xx[n][h] = l3_ldx(p + h * 8);
    }
#pragma unroll
    for (int n = 0; n < MT; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) xs[((warp * MT + n) * 2 + h) * 32 + lane] = xx[n][h];
    asm volatile("bar.arrive 1, %0;" ::"n"(WK * 32 + 32) : "memory");
  } else {
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(rec.x), "=r"(rec.y) : "l"((const uint2*)(cta + WK * 6 * 512) + lane));
  }
  if (rank < P && tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(rb), "r"(1) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (rank < P && tid == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(rb), "r"(PARTS * OWN * 16) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp < WK) {
    float c[2][MT][4] = {};
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      uint32_t ah[4], al[4];
      const uint4 nw = wr[qq >> 1];
      l3_dec(wr[2 + qq].x, wr[2 + qq].y, (qq & 1) ? nw.z : nw.x, bh, ah);
      l3_dec(wr[2 + qq].z, wr[2 + qq].w, (qq & 1) ? nw.w : nw.y, bl, al);
#pragma unroll
      for (int n = 0; n < MT; n++) {
        const uint32_t b0 = (qq < 2) ? ((qq == 0) ? xx[n][0].x : xx[n][0].z) : ((qq == 2) ? xx[n][1].x : xx[n][1].z);
        const uint32_t b1 = (qq < 2) ? ((qq == 0) ? xx[n][0].y : xx[n][0].w) : ((qq == 2) ? xx[n][1].y : xx[n][1].w);
        l3_mma(c[0][n], ah, b0, b1);
        l3_mma(c[1][n], al, b0, b1);
      }
    }
#pragma unroll
    for (int n = 0; n < MT; n++)
      part[warp * NI + n * 32 + lane] = make_float4(c[0][n][0] + c[1][n][0], c[0][n][1] + c[1][n][1], c[0][n][2] + c[1][n][2], c[0][n][3] + c[1][n][3]);
  } else {
#pragma unroll
    for (int i = 0; i < R * MT; ++i) corr[lane + 32 * i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const bool used = rec.y != 0u;
    const int kl = rec.x & 63, wf = (rec.x >> 6) & 7, rr = (rec.x >> 9) & 15, slot = (rec.x >> 13) & 7;
    const uint32_t* xw = (const uint32_t*)xs + ((wf * MT * 2 + ((kl & 8) >> 3)) * 32 + (kl >> 4)) * 4 + ((kl & 7) >> 1);
    asm volatile("bar.sync 1, %0;" ::"n"(WK * 32 + 32) : "memory");
    float cv[MT * 8];
#pragma unroll
    for (int t = 0; t < MT * 8; ++t) {
      const uint32_t v = xw[(((t >> 3) * 2) * 32 + (t & 7) * 4) * 4];
      cv[t] = l3_corr(__uint_as_float((kl & 1) ? (v & 0xffff0000u) : (v << 16)), rec.y);
    }
    float* cf = (float*)(corr + slot * NI);
    if (used) {
#pragma unroll
      for (int t = 0; t < MT * 8; ++t) cf[((t >> 3) * 32 + (rr & 7) * 4 + ((t & 7) >> 1)) * 4 + (rr >> 3) * 2 + (t & 1)] = cv[t];
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < NI) {
    float4 sum = corr[tid];
#pragma unroll
    for (int j = 1; j < R; j++) l3_add(sum, corr[j * NI + tid]);
#pragma unroll
    for (int k = 0; k < WK; k++) l3_add(sum, part[k * NI + tid]);
    const int dst = tid / OWN, local = tid % OWN;
    l3_push(l3_map(l3_smem(recv + rank * OWN + local), dst), sum, l3_map(rb, dst));
  }
  if (rank < P && tid < OWN) {
    asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(rb), "r"(0) : "memory");
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < PARTS; k++) l3_add(sum, recv[k * OWN + tid]);
    const int v = rank * OWN + tid, ln = v % 32, tok = (v / 32) * 8 + (ln & 3) * 2, wr2 = row + (ln >> 2);
    if (tok < m) { out[tok * 256 + wr2] = sum.x; out[tok * 256 + wr2 + 8] = sum.z; }
    if (tok + 1 < m) { out[(tok + 1) * 256 + wr2] = sum.y; out[(tok + 1) * 256 + wr2 + 8] = sum.w; }
  }
}

namespace {   // internal linkage: the launcher static must not be GNU_UNIQUE-shared with another l3rf build
template <int MT>
int l3rf_rt_t(int64_t w, int64_t x, int64_t esc, int64_t out, int m, int bh, int bl, int64_t stream) {
  constexpr int S = 16, WK = 8;
  auto fn = l3rf_rt_kernel<MT, S, WK>;
  constexpr int bytes = (S / 4 + WK + 6) * MT * 512 + WK * MT * 1024 + 16;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * S); cfg.blockDim = dim3(WK * 32 + 32); cfg.dynamicSmemBytes = bytes; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at; at.id = cudaLaunchAttributeClusterDimension; at.val.clusterDim = {S, 1, 1};
  cfg.attrs = &at; cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, fn, (const uint4*)w, (const __nv_bfloat16*)x, (const uint2*)esc, (float*)out, m, (uint32_t)bh, (uint32_t)bl);
}
}  // namespace
int l3rf_rt_launch(int64_t w, int64_t x, int64_t esc, int64_t out, int m, int bh, int bl, int64_t stream) {
  if (m < 2 || m > 16) return -98;
  if (m <= 8) return l3rf_rt_t<1>(w, x, esc, out, m, bh, bl, stream);
  return l3rf_rt_t<2>(w, x, esc, out, m, bh, bl, stream);
}
'''
_L3RF_CPP=("#include <stdint.h>\n#include <pybind11/pybind11.h>\n"
 "int l3rf_m1_launch(int, int64_t, int64_t, int64_t, int64_t, int, int, int64_t);\n"
 "int l3rf_rt_launch(int64_t, int64_t, int64_t, int64_t, int, int, int, int64_t);\n")
_L3RF_M1_MODE="hlc"
_L3RF_RT_MODE="hlc"
_L3RF_EXT=None
def _l3rf_build():
 global _L3RF_EXT
 if _L3RF_EXT is None:
  _L3RF_EXT=load_inline("l3rf_"+hashlib.sha256(_L3RF_CUDA.encode()).hexdigest()[:12],_L3RF_CPP,
   cuda_sources=_L3RF_CUDA,functions=["l3rf_m1_launch","l3rf_rt_launch"],
   extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
   no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
 return _L3RF_EXT
def _l3rf_join(img,esc,ctas):
 return torch.cat([img.contiguous().view(torch.int32).view(ctas,-1),esc.contiguous().view(ctas,-1)],1).contiguous()
def _l3rf_i32(t):
 return((t.long()+2**31)%2**32-2**31).to(torch.int32)
def _l3rf_split(w):
 hi=w.to(torch.bfloat16)
 lo=(w-hi.float()).to(torch.bfloat16)
 return[p.contiguous().view(torch.int16).to(torch.int32)&0xFFFF for p in(hi,lo)]
def _l3rf_plane(f,base7):
 lb,s,e=f&0xFF,f>>15,(f>>8)&0x7F
 d=e-base7
 esc=(d<0)|(d>7)
 d=torch.where(esc,torch.zeros_like(d),d)
 dec=(s<<15)|((d+base7)<<8)|lb
 byte=d[...,0:4]|(s[...,[7,4,5,6]]<<3)|(d[...,4:8]<<4)|(s[...,0:4]<<7)
 sh=torch.tensor([0,8,16,24],device=f.device,dtype=torch.int64)
 return(_l3rf_i32((lb[...,0:4].long()<<sh).sum(-1)),_l3rf_i32((lb[...,4:8].long()<<sh).sum(-1)),
  _l3rf_i32((byte.long()<<sh).sum(-1)),esc,dec)
def _l3rf_emulate(l0,l1,n,base7):
 b4,n,l0,l1=base7*0x01010101,n.long()&0xFFFFFFFF,l0.long()&0xFFFFFFFF,l1.long()&0xFFFFFFFF
 ha=((n&0x87878787)+b4)&0xFFFFFFFF
 hb=((((n>>4)|(n<<28))&0x87878787)+b4)&0xFFFFFFFF
 return torch.stack([((ha>>8*i)&0xFF)<<8|((l0>>8*i)&0xFF)for i in range(4)]
  +[((hb>>8*i)&0xFF)<<8|((l1>>8*i)&0xFF)for i in range(4)],-1)
_L3RF_ZERO_SUM=True
def _l3rf_image(fh,fl,cap,locate):
 bases=[int(torch.bincount(((f>>8)&0x7F).flatten(),minlength=128).unfold(0,8,1).sum(-1).argmax())for f in(fh,fl)]
 el=((fl>>8)&0x7F)-bases[1]
 zs=(((fh>>8)&0x7F)<bases[0])&((el<0)|(el>7))
 if not(_L3RF_ZERO_SUM and 0<=bases[0]-bases[1]<=7):
  zs=torch.zeros_like(zs)
 planes=[]
 for f,b7,ph in((fh,bases[0],bases[0]<<8),(fl,bases[1],0x8000|(bases[0]<<8))):
  g=torch.where(zs,torch.full_like(f,ph),f)
  l0,l1,n,esc,dec=_l3rf_plane(g,b7)
  if(not torch.equal(_l3rf_emulate(l0,l1,n,b7),dec)or not torch.equal(dec[~esc],g[~esc])or bool(esc[zs].any())):
   raise ValueError("l3rf certificate")
  planes.append([l0,l1,n,esc,dec,f])
 planes[0][3]=planes[0][3]|zs
 planes[0][4]=torch.where(zs,fl^0x8000,planes[0][4])
 (hl0,hl1,hn,he,hd,_),(ll0,ll1,ln,le,ld,_)=planes
 c_,w_,t_=fh.shape[0],fh.shape[1],fh.shape[2]
 slab_n=(torch.stack([hn,ln],-1).view(c_,w_,t_//2,2,32,2).permute(0,1,2,4,3,5).reshape(c_,w_,t_//2,32,4))
 img=torch.cat([slab_n,torch.stack([hl0,hl1,ll0,ll1],-1)],2).contiguous()
 cta,rx,ry=[],[],[]
 for(_,_,_,esc,dec,f)in planes:
  idx=esc.nonzero(as_tuple=True)
  cta.append(idx[0])
  rx.append(locate(*idx))
  ry.append((f[idx].long()<<16)|dec[idx].long())
 cta,rx,ry=torch.cat(cta),torch.cat(rx),torch.cat(ry)
 slots=torch.zeros((c_,cap,2),dtype=torch.int64,device=fh.device)
 top=0
 if len(cta):
  order=torch.argsort(cta,stable=True)
  cta,rx,ry=cta[order],rx[order],ry[order]
  counts=torch.bincount(cta,minlength=c_)
  top=int(counts.max())
  if top>cap:
   raise ValueError("l3rf escapes %d > cap %d in one CTA"%(top,cap))
  pos=torch.arange(len(cta),device=cta.device)-(torch.cumsum(counts,0)-counts)[cta]
  slots[cta,pos,0]=rx
  slots[cta,pos,1]=ry
 stats="base7=%d/%d esc=%d/%d cta_max=%d/%d zs=%d"%(bases[0],bases[1],int(he.sum()),int(le.sum()),top,cap,int(zs.sum()))
 return img,_l3rf_i32(slots).contiguous(),[b*0x01010101 for b in bases],stats
def _l3rf_onehot(call,w,m):
 cols=int(w.shape[1])
 x=torch.zeros((m,cols),dtype=torch.bfloat16,device=w.device)
 sel=torch.arange(m,device=w.device)
 outs=[]
 for c0 in range(0,cols,m):
  x.zero_()
  x[sel,c0+sel]=1.0
  outs.append(call(x).clone())
 got=torch.cat(outs,0)
 ref=w.t().contiguous()
 worst=float(((got.double()-ref.double()).abs()/ref.double().abs().clamp(min=1e-30)).max())
 if not worst<=1e-4:
  raise ValueError("l3rf one-hot err %.3g"%worst)
 return worst
def _l3rf_m1_route(w,base_call):
 if _L3RF_M1_MODE=="off":
  return None
 try:
  ext=_l3rf_build()
  nw,kw,nt=16,512,4
  fh,fl=[f.view(128,2,nw,8,4,nt,2,2).permute(0,2,5,3,4,6,1,7).reshape(128,nw,nt,32,8)for f in _l3rf_split(w)]
  def locate(c,wp,t,lane,v):
   return((wp*kw+(lane>>2)*(kw//8)+(lane&3)*4*nt+t*4+2*(v>>2)+(v&1))|(((v>>1)&1)<<13))
  img,esc,b4,stats=_l3rf_image(fh,fl,64,locate)
  hlc=1
  del fh,fl
  img=esc=_l3rf_join(img,esc,128)
  def call(x,_img=img,_esc=esc,_b4=tuple(b4),_hlc=hlc,_ext=ext,_base=base_call):
   if(x.ndim==2 and tuple(x.shape)==(1,8192)and x.dtype==torch.bfloat16 and x.is_cuda
    and x.device==_img.device and x.is_contiguous()and x.data_ptr()%16==0):
    out=torch.empty((1,256),dtype=torch.float32,device=x.device)
    rc=_ext.l3rf_m1_launch(_hlc,_img.data_ptr(),x.data_ptr(),_esc.data_ptr(),out.data_ptr(),
     _b4[0],_b4[1],torch.cuda.current_stream().cuda_stream)
    if rc:
     raise RuntimeError("l3rf m1 launch rc=%d"%rc)
    return out
   return _base(x)
  worst=_l3rf_onehot(call,w,1)
  _v51_validate(call,w,1,"router")
  print("L3RF m1 mode=%s warps=%d %s onehot=%.3g bytes=%d"%(_L3RF_M1_MODE,nw,stats,worst,
   img.numel()*img.element_size()),flush=True)
  return call
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  print("OKC FALLBACK s4 l3rf m1 refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  return None
def _l3rf_rt_cells(w,pin_cells):
 if _L3RF_RT_MODE=="off":
  return{}
 try:
  ext=_l3rf_build()
  fh,fl=[f.view(16,2,8,16,8,4,4,2,2).permute(0,3,4,6,2,5,7,1,8).reshape(256,8,4,32,8)for f in _l3rf_split(w)]
  def locate(c,wp,t,lane,v):
   return(((lane&3)*16+t*4+2*(v>>2)+(v&1))|(wp<<6)|(((lane>>2)+8*((v>>1)&1))<<9))
  img,esc,b4,stats=_l3rf_image(fh,fl,32,locate)
  del fh,fl
  rx,used=esc[...,0].long(),esc[...,1]!=0
  rows=(rx>>9)&15
  earlier=torch.ones((32,32),dtype=torch.bool,device=esc.device).tril(-1)
  slot=((rows[:,:,None]==rows[:,None,:])&used[:,None,:]&earlier).sum(-1)*used
  if int(slot.max())>5:
   raise ValueError("l3rf rt: more than 6 escapes share one row in a CTA")
  esc=esc.clone()
  esc[...,0]=_l3rf_i32(rx|(slot.long()<<13))
  img=img.view(16,16,8,6,32,4).permute(1,0,2,3,4,5)
  img=esc=_l3rf_join(img,esc.view(16,16,32,2).permute(1,0,2,3),256)
  def launch(x,out,_img=img,_esc=esc,_b4=tuple(b4),_ext=ext):
   return _ext.l3rf_rt_launch(_img.data_ptr(),x.data_ptr(),_esc.data_ptr(),out.data_ptr(),x.shape[0],
    _b4[0],_b4[1],_v51_nc_cur_stream())
  banks={"hlc":img}
  out,worst={},0.0
  if _L3RF_RT_MODE=="hlc":
   out[("router",16)]=_v51_nc_entry("l3rf-rt","router",16,launch,banks,"hlc24-hl",256,8192,torch.float32)
   out[("router",8)]={"call":_v51_nc_call(launch,"l3rf-rt:router8",256,8192,torch.float32,None),
    "banks":banks,"format":"hlc24-hl","codec":False,"exact":False,"name":"l3rf-rt:router8","n":256,"k":8192}
   worst=max(_l3rf_onehot(out[("router",16)]["call"],w,16),_l3rf_onehot(out[("router",8)]["call"],w,8))
  _l1s19o=_l1s19o_r8_cell(img,b4,w)
  if _l1s19o is not None:
   out[("router",8)]=_l1s19o
  _l1s19o16=_l1s19o_r16_cell(img,b4,w)
  if _l1s19o16 is not None:
   out[("router",16)]=_l1s19o16
  _l1s19o32=_l1s19o_r32_cell(img,b4,w,pin_cells.get(("router",32)))
  if _l1s19o32 is not None:
   out[("router",32)]=_l1s19o32
  print("L3RF rt mode=%s %s onehot=%.3g bytes=%d"%(_L3RF_RT_MODE,stats,worst,img.numel()*img.element_size()),flush=True)
  return out
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  print("OKC FALLBACK s9,s19 l3rf rt refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  return{}
_L1S19O_CUDA = r'''#define L1S19O_CNT_STRIDE 32
#define L1S19O_SPLIT 1
#define L1S19O_MT_SPLIT 0
#define L1S19O_X4_XV 14
// Router m 2..8 (s19) on the l3rf hlc24 image without a thread-block cluster; nc_s9_kernel is the same body at MT = 2
// for m 9..16 (s9) and nc_x4_kernel at MT = 4 for m 17..32.
// Per CTA the l3rf_rt work (16 W rows x 512 k, hi + lo mma.sync, escape warp); 256 CTAs at <= 2 per SM spread over
// every SM. Split-K: each CTA adds its 16-row x m-token tile into out with red.add.v4.f32 (order-dependent FP32 adds,
// ~1e-7 relative). out is cleared inside the kernel before any add: a sync warp per CTA; rank 0 clears the whole tile
// and counts once (release) on cnt[rb]; every other rank waits until cnt[rb] passes its own private count
// seen[blockIdx] (launches it has seen) and then advances it (monotonic, no host reset).
// The waits run while W streams; the adds wait for the CTA barrier after them.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace {
#define NCD __device__ __forceinline__
NCD uint4 nc_ldw(const uint4* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
NCD uint4 nc_ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
NCD void nc_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
NCD void nc_dec(uint32_t l0, uint32_t l1, uint32_t n, uint32_t base4, uint32_t* a) {
  const uint32_t ha = (n & 0x87878787u) + base4;
  const uint32_t hb = (__funnelshift_r(n, n, 4) & 0x87878787u) + base4;
  a[0] = __byte_perm(l0, ha, 0x5140); a[1] = __byte_perm(l0, ha, 0x7362);
  a[2] = __byte_perm(l1, hb, 0x5140); a[3] = __byte_perm(l1, hb, 0x7362);
}
NCD float nc_corr(float xv, uint32_t vals) {   // x*true - x*decoded; both products are exact in FP32
  return fmaf(xv, __uint_as_float(vals & 0xffff0000u), -(xv * __uint_as_float(vals << 16)));
}
NCD void nc_add(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
NCD int nc_ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
NCD void nc_red_release_add(int* p, int a) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(a) : "memory"); }
NCD int nc_ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
NCD void nc_wait_at_least(const int* p, int target) {   // 2 s limit: a clear that never lands is a bug, never a slow node
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (;;) {   // relaxed polls (no L1 invalidate per poll), then one acquire load of the value that passed
    const int v = nc_ld_relaxed(p);
    if (v - target >= 0) break;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (t1 - t0 > 2000000000ull) __trap();
    __nanosleep(32);
  }
  (void)nc_ld_acquire(p);
}



// The sync warp at m <= 8: rank 0 clears the row block's tile of out and counts it; every other rank waits until this
// launch's clear of the row block is visible. (nc_mt_clear_count_wait<1> is the same code, but ptxas inverts one branch
// of it, so nc_kernel keeps this form.)
NCD void nc_clear_count_wait(float* out, int* cnt, int m, int rank, int rb, int lane) {
  const int row = rb * 16;
  if (rank == 0) {
    if (lane < 4 * m) *(float4*)(out + (lane >> 2) * 256 + row + (lane & 3) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) nc_red_release_add(cnt + rb * L1S19O_CNT_STRIDE, 1);
  } else if (lane == 0) {
    int* seen = cnt + 16 * L1S19O_CNT_STRIDE + blockIdx.x;   // written only by this CTA position, read after the previous launch ended
    int s;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(s) : "l"(seen) : "memory");
    nc_wait_at_least(cnt + rb * L1S19O_CNT_STRIDE, s + 1);
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" ::"l"(seen), "r"(s + 1) : "memory");
  }
  __syncwarp();
}
// The sync warp (MT 8-token tiles): rank 0 clears the row block's tile of out and counts it; every other rank waits
// until this launch's clear of the row block is visible.
template <int MT>
NCD void nc_mt_clear_count_wait(float* out, int* cnt, int m, int rank, int rb, int lane) {
  const int row = rb * 16;
  if (rank == 0) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const int f = lane + 32 * i;
      if (f < 4 * m) *(float4*)(out + (f >> 2) * 256 + row + (f & 3) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncwarp();
    if (lane == 0) nc_red_release_add(cnt + rb * L1S19O_CNT_STRIDE, 1);
  } else if (lane == 0) {
    int* seen = cnt + 16 * L1S19O_CNT_STRIDE + blockIdx.x;   // written only by this CTA position, read after the previous launch ended
    int s;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(s) : "l"(seen) : "memory");
    nc_wait_at_least(cnt + rb * L1S19O_CNT_STRIDE, s + 1);
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" ::"l"(seen), "r"(s + 1) : "memory");
  }
  __syncwarp();
}

constexpr int NC_THREADS = 320;   // 8 MMA warps, the escape warp and the sync warp

__global__ __launch_bounds__(NC_THREADS, 2) void nc_kernel(const uint4* __restrict__ wq, const __nv_bfloat16* __restrict__ x,
                                                           float* __restrict__ out, int* __restrict__ cnt, int m,
                                                           uint32_t bh, uint32_t bl) {
  constexpr int WK = 8, S = 16, NI = 32, CAP = 32, R = 6, TS = 20;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int rank = blockIdx.x % S, rb = blockIdx.x / S;
  const int row = rb * 16;
  const unsigned char* cta = (const unsigned char*)wq + (size_t)(rank * 16 + rb) * (WK * 6 * 512 + CAP * 8);
  __shared__ __align__(16) float4 part[WK * NI];
  __shared__ __align__(16) float4 corr[R * NI];
  __shared__ __align__(16) uint4 xs[WK * 2 * 32];   // B fragments [warp][h][lane]
  __shared__ __align__(16) float tile[8 * TS];      // the CTA's sum as [token][16 rows] for 16 B adds
  uint4 wr[6];
  uint4 xx[2];
  uint2 rec = make_uint2(0u, 0u);
  if (warp < WK) {
    const uint4* src = (const uint4*)(cta + warp * 6 * 512) + lane;
#pragma unroll
    for (int s = 0; s < 6; ++s)
      if (!L1S19O_SPLIT || s == 0 || s == 2 || (L1S19O_SPLIT == 1 && s == 3)) wr[s] = nc_ldw(src + s * 32);
    const __nv_bfloat16* p = x + min(lane >> 2, m - 1) * 8192 + (rank * WK + warp) * 64 + (lane & 3) * 16;
#pragma unroll
    for (int h = 0; h < 2; h++) xx[h] = nc_ldx(p + h * 8);
#pragma unroll
    for (int h = 0; h < 2; h++) xs[(warp * 2 + h) * 32 + lane] = xx[h];
    asm volatile("bar.arrive 1, %0;" ::"n"(WK * 32 + 32) : "memory");
  } else if (warp == WK) {
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(rec.x), "=r"(rec.y) : "l"((const uint2*)(cta + WK * 6 * 512) + lane));
  } else {   // the sync warp
    nc_clear_count_wait(out, cnt, m, rank, rb, lane);
  }
  if (warp < WK) {
    float c[2][4] = {};
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      if (L1S19O_SPLIT && qq == (L1S19O_SPLIT == 1 ? 2 : 1)) {
        // never true (an mma result is never this NaN pattern); the data-dependent trap keeps ptxas from hoisting the
        // second W unit above the first unit's mma
        if (__float_as_uint(c[0][0]) == 0xffffffffu) __trap();
        const uint4* src = (const uint4*)(cta + warp * 6 * 512) + lane;
#pragma unroll
        for (int s = 1; s < 6; ++s)
          if (s == 1 || s >= 4 || (L1S19O_SPLIT == 2 && s == 3)) wr[s] = nc_ldw(src + s * 32);
      }
      uint32_t ah[4], al[4];
      const uint4 nw = wr[qq >> 1];
      nc_dec(wr[2 + qq].x, wr[2 + qq].y, (qq & 1) ? nw.z : nw.x, bh, ah);
      nc_dec(wr[2 + qq].z, wr[2 + qq].w, (qq & 1) ? nw.w : nw.y, bl, al);
      const uint32_t b0 = (qq < 2) ? ((qq == 0) ? xx[0].x : xx[0].z) : ((qq == 2) ? xx[1].x : xx[1].z);
      const uint32_t b1 = (qq < 2) ? ((qq == 0) ? xx[0].y : xx[0].w) : ((qq == 2) ? xx[1].y : xx[1].w);
      nc_mma(c[0], ah, b0, b1);
      nc_mma(c[1], al, b0, b1);
    }
    part[warp * NI + lane] = make_float4(c[0][0] + c[1][0], c[0][1] + c[1][1], c[0][2] + c[1][2], c[0][3] + c[1][3]);
  } else if (warp == WK) {
#pragma unroll
    for (int i = 0; i < R; ++i) corr[lane + 32 * i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const bool used = rec.y != 0u;
    const int kl = rec.x & 63, wf = (rec.x >> 6) & 7, rr = (rec.x >> 9) & 15, slot = (rec.x >> 13) & 7;
    const uint32_t* xw = (const uint32_t*)xs + ((wf * 2 + ((kl & 8) >> 3)) * 32 + (kl >> 4)) * 4 + ((kl & 7) >> 1);
    asm volatile("bar.sync 1, %0;" ::"n"(WK * 32 + 32) : "memory");
    float cv[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const uint32_t v = xw[((t & 7) * 4) * 4];
      cv[t] = nc_corr(__uint_as_float((kl & 1) ? (v & 0xffff0000u) : (v << 16)), rec.y);
    }
    float* cf = (float*)(corr + slot * NI);
    if (used) {
#pragma unroll
      for (int t = 0; t < 8; ++t) cf[((rr & 7) * 4 + ((t & 7) >> 1)) * 4 + (rr >> 3) * 2 + (t & 1)] = cv[t];
    }
  }
  __syncthreads();
  if (warp == 0) {
    float4 sum;
    sum = corr[lane];
#pragma unroll
    for (int j = 1; j < R; j++) nc_add(sum, corr[j * NI + lane]);
#pragma unroll
    for (int k = 0; k < WK; k++) nc_add(sum, part[k * NI + lane]);
    const int tk = (lane & 3) * 2, r = lane >> 2;   // fragment lane: rows r, r + 8; tokens tk, tk + 1
    tile[tk * TS + r] = sum.x; tile[(tk + 1) * TS + r] = sum.y;
    tile[tk * TS + r + 8] = sum.z; tile[(tk + 1) * TS + r + 8] = sum.w;
    __syncwarp();
    const int t2 = lane >> 2, q = lane & 3;
    if (t2 < m) {
      const float4 v = *(const float4*)(tile + t2 * TS + q * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   ::"l"(out + t2 * 256 + row + q * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}

// ---- MT = 2 (router m 9..16: s9) and MT = 4 (m 17..32: s14): the s19 kernel above with MT = tokens / 8 B fragments
// per k step.
// MT = 4: 64,000 B of dynamic smem (the static arrays of MT = 2 do not fit 48 KB) and one accumulator per token
// tile for hi and lo (registers: 2 CTAs per SM leave 102 per thread).



template <int XV>
constexpr int nc_x4_smem_bytes() {
  return (8 * 128 + 6 * 128) * 16 + 8 * 4 * 2 * 32 * 16 + 8 * 4 * 20 * 4 + ((XV == 6 || XV == 7) ? 8 * 6 * 32 * 16 : 0);
}

template <int XV>
__global__ __launch_bounds__(NC_THREADS, 2) void nc_x4_kernel(const uint4* __restrict__ wq, const __nv_bfloat16* __restrict__ x,
                                                           float* __restrict__ out, int* __restrict__ cnt, int m,
                                                           uint32_t bh, uint32_t bl) {
  constexpr int MT = 4, WK = 8, S = 16, NI = MT * 32, CAP = 32, R = 6, TS = 20;
  static_assert(L1S19O_CNT_STRIDE == 32, "nc_x4_kernel: counters 32 ints apart");
  constexpr bool XCO = XV == 1, FOLD = XV == 2 || XV == 7;
  constexpr bool MAP = XV == 13 || XV == 14 || XV == 15;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // XV 13 (M1): dispatch half h = blockIdx / 128 takes ranks 8 h .. 8 h + 7 of every row block (i = blockIdx % 128:
  // rb = i / 8, rank = 8 h + i % 8); XV 14 (M2): rank-major (rank = blockIdx / 16); XV 15 (M3): the pin's map. MAP
  // forms read CTA blockIdx's image row (the cell permutes the pin's rows into blockIdx order; M2's order is the pin's).
  int rank, rb;
  rank = blockIdx.x / S;
  rb = blockIdx.x % S;
  const int row = rb * 16;
  const unsigned char* cta = (const unsigned char*)wq + (size_t)(MAP ? (int)blockIdx.x : rank * 16 + rb) * (WK * 6 * 512 + CAP * 8);
  extern __shared__ __align__(16) unsigned char nc_dyn[];
  float4* const part = (float4*)nc_dyn;
  float4* const corr = (float4*)nc_dyn + WK * NI;
  uint4* const xs = (uint4*)((float4*)nc_dyn + (WK + R) * NI);
  float* const tile = (float*)(xs + WK * MT * 2 * 32);
  uint4* const ws = (uint4*)(tile + 8 * MT * TS) + warp * 6 * 32 + lane;   // WCP: this lane's 6 W units [s][lane]
  uint4 wr[6];
  uint4 xx[MT][2];
  uint2 rec = make_uint2(0u, 0u);
  if (warp < WK) {
    const uint4* src = (const uint4*)(cta + warp * 6 * 512) + lane;
#pragma unroll
    for (int s = 0; s < 6; ++s) wr[s] = nc_ldw(src + s * 32);
#pragma unroll
    for (int n = 0; n < (XV == 8 ? 2 : MT); n++) {
      const __nv_bfloat16* p = x + min(n * 8 + (lane >> 2), m - 1) * 8192 + (rank * WK + warp) * 64 + (lane & 3) * 16;
#pragma unroll
      for (int h = 0; h < 2; h++) xx[n][h] = nc_ldx(p + h * 8);
    }
    if constexpr (!XCO) {
#pragma unroll
      for (int n = 0; n < MT; n++)
#pragma unroll
        for (int h = 0; h < 2; h++) xs[((warp * MT + n) * 2 + h) * 32 + lane] = xx[n][h];
    }
    asm volatile("bar.arrive 1, %0;" ::"n"(WK * 32 + 32) : "memory");
  } else if (warp == WK) {
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(rec.x), "=r"(rec.y) : "l"((const uint2*)(cta + WK * 6 * 512) + lane));
  } else {
    nc_mt_clear_count_wait<MT>(out, cnt, m, rank, rb, lane);
  }
  if (warp < WK) {
    float c[MT][4] = {};
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      uint32_t ah[4], al[4];
      const uint4 nw = wr[qq >> 1];
      nc_dec(wr[2 + qq].x, wr[2 + qq].y, (qq & 1) ? nw.z : nw.x, bh, ah);
      nc_dec(wr[2 + qq].z, wr[2 + qq].w, (qq & 1) ? nw.w : nw.y, bl, al);
#pragma unroll
      for (int n = 0; n < MT; n++) {
        const uint32_t b0 = (qq < 2) ? ((qq == 0) ? xx[n][0].x : xx[n][0].z) : ((qq == 2) ? xx[n][1].x : xx[n][1].z);
        const uint32_t b1 = (qq < 2) ? ((qq == 0) ? xx[n][0].y : xx[n][0].w) : ((qq == 2) ? xx[n][1].y : xx[n][1].w);
        nc_mma(c[n], ah, b0, b1);
        nc_mma(c[n], al, b0, b1);
      }
    }
#pragma unroll
    for (int n = 0; n < MT; n++) part[warp * NI + n * 32 + lane] = make_float4(c[n][0], c[n][1], c[n][2], c[n][3]);
  } else if (warp == WK) {
#pragma unroll
    for (int i = 0; i < R * MT; ++i) corr[lane + 32 * i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const bool used = rec.y != 0u;
    const int kl = rec.x & 63, wf = (rec.x >> 6) & 7, rr = (rec.x >> 9) & 15, slot = (rec.x >> 13) & 7;
    const uint32_t* xw = (const uint32_t*)xs + ((wf * MT * 2 + ((kl & 8) >> 3)) * 32 + (kl >> 4)) * 4 + ((kl & 7) >> 1);
    asm volatile("bar.sync 1, %0;" ::"n"(WK * 32 + 32) : "memory");
    float cv[MT * 8];
#pragma unroll
    for (int t = 0; t < MT * 8; ++t) {
      const uint32_t v = xw[(((t >> 3) * 2) * 32 + (t & 7) * 4) * 4];
      cv[t] = nc_corr(__uint_as_float((kl & 1) ? (v & 0xffff0000u) : (v << 16)), rec.y);
    }
    float* cf = (float*)(corr + slot * NI);
    if (used) {
#pragma unroll
      for (int t = 0; t < MT * 8; ++t) cf[((t >> 3) * 32 + (rr & 7) * 4 + ((t & 7) >> 1)) * 4 + (rr >> 3) * 2 + (t & 1)] = cv[t];
    }
  }
  __syncthreads();
  if (warp < MT) {   // epilogue: warps 0..MT-1, entry e = one float4 of the [MT][32 lanes] fragment sums
    const int e = tid;
    float4 sum = corr[e];
    if constexpr (!FOLD) {
#pragma unroll
      for (int j = 1; j < R; j++) nc_add(sum, corr[j * NI + e]);
    }
#pragma unroll
    for (int k = 0; k < WK; k++) nc_add(sum, part[k * NI + e]);
    const int tk = (e >> 5) * 8 + (e & 3) * 2, r = (e & 31) >> 2;   // fragment lane: rows r, r + 8; tokens tk, tk + 1
    tile[tk * TS + r] = sum.x; tile[(tk + 1) * TS + r] = sum.y;
    tile[tk * TS + r + 8] = sum.z; tile[(tk + 1) * TS + r + 8] = sum.w;
    asm volatile("bar.sync 4, %0;" ::"n"(MT * 32) : "memory");
    const int t2 = e >> 2, q = e & 3;
    if (t2 < m) {
      const float4 v = *(const float4*)(tile + t2 * TS + q * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   ::"l"(out + t2 * 256 + row + q * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
template <int MT>
__global__ __launch_bounds__(NC_THREADS, 2) void nc_s9_kernel(const uint4* __restrict__ wq, const __nv_bfloat16* __restrict__ x,
                                                           float* __restrict__ out, int* __restrict__ cnt, int m,
                                                           uint32_t bh, uint32_t bl) {
  constexpr int WK = 8, S = 16, NI = MT * 32, CAP = 32, R = 6, TS = 20;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // s9t1: rank-major CTA map (the 16 row blocks of one K rank are adjacent in blockIdx)
  int rank = blockIdx.x / S, rb = blockIdx.x % S;
  const int row = rb * 16;
  const unsigned char* cta = (const unsigned char*)wq + (size_t)(rank * 16 + rb) * (WK * 6 * 512 + CAP * 8);
  constexpr bool DYN = MT >= 4;   // MT = 4: the same arrays carved from dynamic smem (nc_mt_smem_bytes<4>)
  constexpr int NACC = MT >= 4 ? 1 : 2;   // MT = 4: hi and lo mma into one accumulator per token tile
  __shared__ __align__(16) float4 part_s[DYN ? 1 : WK * NI];
  __shared__ __align__(16) float4 corr_s[DYN ? 1 : R * NI];
  __shared__ __align__(16) uint4 xs_s[DYN ? 1 : WK * MT * 2 * 32];   // B fragments [warp][n][h][lane]
  __shared__ __align__(16) float tile_s[DYN ? 1 : 8 * MT * TS];      // the CTA's sum as [token][16 rows] for 16 B adds
  extern __shared__ __align__(16) unsigned char nc_dyn[];
  float4* const part = DYN ? (float4*)nc_dyn : part_s;
  float4* const corr = DYN ? (float4*)nc_dyn + WK * NI : corr_s;
  uint4* const xs = DYN ? (uint4*)((float4*)nc_dyn + (WK + R) * NI) : xs_s;
  float* const tile = DYN ? (float*)(xs + WK * MT * 2 * 32) : tile_s;
  uint4 wr[6];
  uint4 xx[MT][2];
  uint2 rec = make_uint2(0u, 0u);
  if (warp < WK) {
    const uint4* src = (const uint4*)(cta + warp * 6 * 512) + lane;
#pragma unroll
    for (int s = 0; s < 6; ++s)
      if (!L1S19O_MT_SPLIT || s == 0 || s == 2 || (L1S19O_MT_SPLIT == 1 && s == 3)) wr[s] = nc_ldw(src + s * 32);
#pragma unroll
    for (int n = 0; n < MT; n++) {
      const __nv_bfloat16* p = x + min(n * 8 + (lane >> 2), m - 1) * 8192 + (rank * WK + warp) * 64 + (lane & 3) * 16;
#pragma unroll
      for (int h = 0; h < 2; h++) xx[n][h] = nc_ldx(p + h * 8);
    }
#pragma unroll
    for (int n = 0; n < MT; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) xs[((warp * MT + n) * 2 + h) * 32 + lane] = xx[n][h];
    asm volatile("bar.arrive 1, %0;" ::"n"(WK * 32 + 32) : "memory");
  } else if (warp == WK) {
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(rec.x), "=r"(rec.y) : "l"((const uint2*)(cta + WK * 6 * 512) + lane));
  } else {   // the sync warp
    nc_mt_clear_count_wait<MT>(out, cnt, m, rank, rb, lane);
  }
  if (warp < WK) {
    float c[NACC][MT][4] = {};
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      uint32_t ah[4], al[4];
      const uint4 nw = wr[qq >> 1];
      nc_dec(wr[2 + qq].x, wr[2 + qq].y, (qq & 1) ? nw.z : nw.x, bh, ah);
      nc_dec(wr[2 + qq].z, wr[2 + qq].w, (qq & 1) ? nw.w : nw.y, bl, al);
#pragma unroll
      for (int n = 0; n < MT; n++) {
        const uint32_t b0 = (qq < 2) ? ((qq == 0) ? xx[n][0].x : xx[n][0].z) : ((qq == 2) ? xx[n][1].x : xx[n][1].z);
        const uint32_t b1 = (qq < 2) ? ((qq == 0) ? xx[n][0].y : xx[n][0].w) : ((qq == 2) ? xx[n][1].y : xx[n][1].w);
        nc_mma(c[0][n], ah, b0, b1);
        nc_mma(c[NACC - 1][n], al, b0, b1);
      }
    }
#pragma unroll
    for (int n = 0; n < MT; n++)
      part[warp * NI + n * 32 + lane] = NACC == 2 ? make_float4(c[0][n][0] + c[NACC - 1][n][0], c[0][n][1] + c[NACC - 1][n][1],
                                                                c[0][n][2] + c[NACC - 1][n][2], c[0][n][3] + c[NACC - 1][n][3])
                                                  : make_float4(c[0][n][0], c[0][n][1], c[0][n][2], c[0][n][3]);
  } else if (warp == WK) {
#pragma unroll
    for (int i = 0; i < R * MT; ++i) corr[lane + 32 * i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const bool used = rec.y != 0u;
    const int kl = rec.x & 63, wf = (rec.x >> 6) & 7, rr = (rec.x >> 9) & 15, slot = (rec.x >> 13) & 7;
    const uint32_t* xw = (const uint32_t*)xs + ((wf * MT * 2 + ((kl & 8) >> 3)) * 32 + (kl >> 4)) * 4 + ((kl & 7) >> 1);
    asm volatile("bar.sync 1, %0;" ::"n"(WK * 32 + 32) : "memory");
    float cv[MT * 8];
#pragma unroll
    for (int t = 0; t < MT * 8; ++t) {
      const uint32_t v = xw[(((t >> 3) * 2) * 32 + (t & 7) * 4) * 4];
      cv[t] = nc_corr(__uint_as_float((kl & 1) ? (v & 0xffff0000u) : (v << 16)), rec.y);
    }
    float* cf = (float*)(corr + slot * NI);
    if (used) {
#pragma unroll
      for (int t = 0; t < MT * 8; ++t) cf[((t >> 3) * 32 + (rr & 7) * 4 + ((t & 7) >> 1)) * 4 + (rr >> 3) * 2 + (t & 1)] = cv[t];
    }
  }
  __syncthreads();
  if (warp < MT) {   // epilogue: warps 0..MT-1, entry e = one float4 of the [MT][32 lanes] fragment sums
    const int e = MT == 1 ? lane : tid;
    float4 sum;
    sum = corr[e];
#pragma unroll
    for (int j = 1; j < R; j++) nc_add(sum, corr[j * NI + e]);
#pragma unroll
    for (int k = 0; k < WK; k++) nc_add(sum, part[k * NI + e]);
    const int tk = (e >> 5) * 8 + (e & 3) * 2, r = (e & 31) >> 2;   // fragment lane: rows r, r + 8; tokens tk, tk + 1
    tile[tk * TS + r] = sum.x; tile[(tk + 1) * TS + r] = sum.y;
    tile[tk * TS + r + 8] = sum.z; tile[(tk + 1) * TS + r + 8] = sum.w;
    asm volatile("bar.sync 4, %0;" ::"n"(MT * 32) : "memory");
    const int t2 = e >> 2, q = e & 3;
    if (t2 < m) {
      const float4 v = *(const float4*)(tile + t2 * TS + q * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   ::"l"(out + t2 * 256 + row + q * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
}  // namespace

int l1s19o_nc_launch(int64_t w, int64_t x, int64_t out, int64_t cnt, int m, int bh, int bl, int64_t stream) {
  if (m < 2 || m > 8) return -98;
  nc_kernel<<<256, NC_THREADS, 0, (cudaStream_t)stream>>>((const uint4*)w, (const __nv_bfloat16*)x, (float*)out,
                                                          (int*)cnt, m, (uint32_t)bh, (uint32_t)bl);
  return (int)cudaGetLastError();
}


// s14: router m 17..32 on nc_x4_kernel<XV> (the launcher keeps internal linkage)
namespace {
template <int XV>
int l1s19o_x4_run(int64_t w, int64_t x, int64_t out, int64_t cnt, int m, int bh, int bl, int64_t stream) {
  if (m < 17 || m > 32) return -98;
  constexpr int bytes = nc_x4_smem_bytes<XV>();
  static bool configured = false;
  if (!configured) {
    const int rc = (int)cudaFuncSetAttribute(nc_x4_kernel<XV>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (rc) return rc;
    configured = true;
  }
  nc_x4_kernel<XV><<<256, NC_THREADS, bytes, (cudaStream_t)stream>>>((const uint4*)w, (const __nv_bfloat16*)x,
                                                                            (float*)out, (int*)cnt, m, (uint32_t)bh,
                                                                            (uint32_t)bl);
  return (int)cudaGetLastError();
}
}  // namespace
int l1s19o_nc32x_launch(int64_t w, int64_t x, int64_t out, int64_t cnt, int m, int bh, int bl, int64_t stream) {
  return l1s19o_x4_run<L1S19O_X4_XV>(w, x, out, cnt, m, bh, bl, stream);
}

// s9: router m 9..16 on nc_s9_kernel<2> (rank-major map), own counters
int l1s19o_nc16s9_launch(int64_t w, int64_t x, int64_t out, int64_t cnt, int m, int bh, int bl, int64_t stream) {
  if (m < 9 || m > 16) return -98;
  nc_s9_kernel<2><<<256, NC_THREADS, 0, (cudaStream_t)stream>>>((const uint4*)w, (const __nv_bfloat16*)x,
                                                                (float*)out, (int*)cnt, m, (uint32_t)bh, (uint32_t)bl);
  return (int)cudaGetLastError();
}
'''
_L1S19O_CPP = (r'''#include <stdint.h>
#include <pybind11/pybind11.h>
int l1s19o_nc_launch(int64_t, int64_t, int64_t, int64_t, int, int, int, int64_t);
int l1s19o_nc16s9_launch(int64_t, int64_t, int64_t, int64_t, int, int, int, int64_t);
int l1s19o_nc32x_launch(int64_t, int64_t, int64_t, int64_t, int, int, int, int64_t);
''')
_L1S19O_EXT=None
def _l1s19o_build():
 global _L1S19O_EXT
 if _L1S19O_EXT is None:
  _L1S19O_EXT=load_inline("l1s19o_"+hashlib.sha256(_L1S19O_CUDA.encode()).hexdigest()[:12],_L1S19O_CPP,
   cuda_sources=_L1S19O_CUDA,functions=["l1s19o_nc_launch","l1s19o_nc16s9_launch","l1s19o_nc32x_launch"],
   extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
   no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
 return _L1S19O_EXT
def _l1s19o_r8_cell(img,b4,w):
 try:
  ext=_l1s19o_build()
  cnt=torch.zeros(16*32+256,dtype=torch.int32,device=w.device)
  def launch(x,out,_img=img,_cnt=cnt,_b4=tuple(b4),_ext=ext):
   return _ext.l1s19o_nc_launch(_img.data_ptr(),x.data_ptr(),out.data_ptr(),_cnt.data_ptr(),x.shape[0],
    _b4[0],_b4[1],_v51_nc_cur_stream())
  call=_v51_nc_call(launch,"l1s19o-nc:router8",256,8192,torch.float32,None)
  worst=_l3rf_onehot(call,w,8)
  for m in(2,5,8):
   _xvj_validate_od(call,w,m,"router")
  torch.cuda.synchronize()
  print("L1S19O nc sync=2 onehot=%.3g cnt=%s"%(worst,cnt[:16*32:32].tolist()),flush=True)
  return{"call":call,"banks":{"hlc":img},"format":"hlc24-hl","codec":False,"exact":False,
   "name":"l1s19o-nc:router8","n":256,"k":8192,"family":"l1s19o_nc","validate":_xvj_validate_od}
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  print("OKC FALLBACK s19 l1s19o nc refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  return None
def _l1s19o_r16_cell(img,b4,w):
 try:
  ext=_l1s19o_build()
  cnt=torch.zeros(16*32+256,dtype=torch.int32,device=w.device)
  def launch(x,out,_img=img,_cnt=cnt,_b4=tuple(b4),_ext=ext):
   return _ext.l1s19o_nc16s9_launch(_img.data_ptr(),x.data_ptr(),out.data_ptr(),_cnt.data_ptr(),x.shape[0],
    _b4[0],_b4[1],_v51_nc_cur_stream())
  call=_v51_nc_call(launch,"l1s19o-nc:router16",256,8192,torch.float32,16)
  worst=_l3rf_onehot(call,w,16)
  for m in(16,):
   _xvj_validate_od(call,w,m,"router")
  torch.cuda.synchronize()
  print("L1S19O nc16s9 onehot=%.3g cnt=%s"%(worst,cnt[:16*32:32].tolist()),flush=True)
  return{"call":call,"banks":{"hlc":img},"format":"hlc24-hl","codec":False,"exact":False,
   "name":"l1s19o-nc:router16","n":256,"k":8192,"family":"l1s19o_nc16","validate":_xvj_validate_od}
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  print("OKC FALLBACK s9 l1s19o nc16 refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  return None
def _l1s19o_map_image(img,xv):
 if xv==14:
  return img
 b=torch.arange(256,device=img.device)
 if xv==13:
  rank,rb=(b>>7)*8+(b&7),(b&127)>>3
 else:
  rank,rb=b%16,b//16
 return img.view(256,-1)[rank*16+rb].contiguous()
def _l1s19o_r32_cell(img,b4,w,base):
 try:
  ext=_l1s19o_build()
  cnt=torch.zeros(16*32+256,dtype=torch.int32,device=w.device)
  mimg=_l1s19o_map_image(img,14)
  def launch(x,out,_img=mimg,_cnt=cnt,_b4=tuple(b4),_ext=ext):
   return _ext.l1s19o_nc32x_launch(_img.data_ptr(),x.data_ptr(),out.data_ptr(),_cnt.data_ptr(),x.shape[0],
    _b4[0],_b4[1],_v51_nc_cur_stream())
  call=_v51_nc_call(launch,"l1s19o-nc:router32",256,8192,torch.float32,32)
  worst=_l3rf_onehot(call,w,32)
  for m in(32,):
   _xvj_validate_od(call,w,m,"router")
  torch.cuda.synchronize()
  print("L1S19O nc32x map xv=14 onehot=%.3g cnt=%s"%(worst,cnt[:16*32:32].tolist()),flush=True)
  entry={"call":call,"banks":{"hlc":mimg},"format":"hlc24-hl","codec":False,"exact":False,
   "name":"l1s19o-nc:router32","n":256,"k":8192,"family":"l1s19o_nc32","validate":_xvj_validate_od}
  if base is not None and base.get("general_call")is not None:
   entry["general_call"]=base["general_call"]
  return entry
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  print("OKC FALLBACK s14 l1s19o nc32 refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  return None
_O1RK_MODE="rkc4"
_O1RK_MODES={"rk":0,"rkc":1,"rk4":2,"rkc4":3}
_O1RK_RANDOM_TOL=7.5e-3
_O1RK_CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int o1rk_launch(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, int64_t live, int64_t stream);
'''
_O1RK_CUDA = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define O1RK_D __device__ __forceinline__

O1RK_D int4 o1rk_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
O1RK_D uint4 o1rk_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
O1RK_D uint32_t o1rk_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
O1RK_D uint32_t o1rk_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
O1RK_D uint32_t o1rk_fma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
O1RK_D void o1rk_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t b4, uint32_t (&a)[4]) {
  const uint32_t ha = (C & 0x87878787u) + b4;
  const uint32_t hb = (__funnelshift_r(C, C, 4) & 0x87878787u) + b4;
  a[0] = o1rk_prmt(L0, ha, 0x5140u);
  a[1] = o1rk_prmt(L0, ha, 0x7362u);
  a[2] = o1rk_prmt(L1, hb, 0x5140u);
  a[3] = o1rk_prmt(L1, hb, 0x7362u);
}
O1RK_D uint32_t o1rk_chunk(uint32_t L0, uint32_t L1, uint32_t C, const uint4* xp, uint32_t b4, uint32_t c) {
  uint32_t a[4];
  o1rk_dec(L0, L1, C, b4, a);
  const uint4 xv = *xp;
  c = o1rk_fma2(a[0], xv.x, c); c = o1rk_fma2(a[1], xv.y, c);
  c = o1rk_fma2(a[2], xv.z, c); return o1rk_fma2(a[3], xv.w, c);
}
template <int NC>
O1RK_D void o1rk_unit(const int4& q0, const int4& q1, const int4& q2, const uint4* xu, uint32_t b4, uint32_t (&ch)[NC]) {
  ch[0] = o1rk_chunk(q0.x, q0.y, q2.x, xu, b4, ch[0]);
  ch[1] = o1rk_chunk(q0.z, q0.w, q2.y, xu + 16, b4, ch[1]);
  ch[2 % NC] = o1rk_chunk(q1.x, q1.y, q2.z, xu + 32, b4, ch[2 % NC]);
  ch[3 % NC] = o1rk_chunk(q1.z, q1.w, q2.w, xu + 48, b4, ch[3 % NC]);
}
O1RK_D void o1rk_order(int m) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) asm volatile("trap;");
}
O1RK_D float o1rk_fix(uint32_t e, float xk, uint32_t b4, float f) {
  const float wt = __uint_as_float((e & 0xFFFFu) << 16);
  const float wd = __uint_as_float(((e & 0x80FFu) | ((b4 & 0x7Fu) << 8)) << 16);
  return fmaf(wt, xk, fmaf(-wd, xk, f));
}

template <int OPT>
__global__ void __launch_bounds__(1024, 1) o1rk_gemv(const int4* __restrict__ img, const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                    int m_arg, uint32_t b4, uint32_t live) {
  constexpr int G = 4096;   // warps: 8192 rows / 2
  __shared__ __align__(16) uint4 xs[128];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int w = blockIdx.x * 32 + warp, i = lane & 15;
  uint4 xr = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 128) xr = o1rk_ldx(x + tid * 8);
  o1rk_order(m_arg);
  uint32_t my_e = 0xFFFFFFFFu;
  if (lane < (int)live) my_e = o1rk_lde(esc + (size_t)w * 32 + lane);
  const int4* p0 = img + (size_t)w * 96 + lane;   // image [unit][warp][plane][lane] of 16 B
  int4 a0, a1, a2;
  a2 = o1rk_ldw(p0 + 64); a0 = o1rk_ldw(p0); a1 = o1rk_ldw(p0 + 32);
  if (tid < 128) xs[tid] = xr;
  __syncthreads();
  const uint32_t first = (OPT & 1) != 0 ? (uint32_t)a2.x : (uint32_t)a0.x;
  const uint32_t z = __shfl_sync(0xffffffffu, first, lane) ^ first;
  const int4* p1 = img + (size_t)(G + w) * 96 + lane + z;
  int4 c0, c1, c2;
  c2 = o1rk_ldw(p1 + 64); c0 = o1rk_ldw(p1); c1 = o1rk_ldw(p1 + 32);
  constexpr int NC = (OPT & 2) != 0 ? 4 : 2;
  uint32_t ch[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) ch[c] = 0u;
  o1rk_unit<NC>(a0, a1, a2, xs + i, b4, ch);
  const __nv_bfloat16* xsb = reinterpret_cast<const __nv_bfloat16*>(xs);
  uint32_t hv = 0u, h0e = 0u, h1e = 0u;
  float h0x = 0.f, h1x = 0.f;
  uint32_t lv = __ballot_sync(0xffffffffu, my_e != 0xFFFFFFFFu);
  while (lv) {
    const int src = __ffs(lv) - 1;
    lv &= lv - 1u;
    const uint32_t e = __shfl_sync(0xffffffffu, my_e, src);
    if (lane == (int)((((e >> 26) & 1u) << 4) | ((e >> 19) & 15u))) {
      const float xk = __bfloat162float(xsb[(e >> 16) & 1023u]);
      if (!(hv & 1u)) { h0e = e; h0x = xk; hv |= 1u; } else { h1e = e; h1x = xk; hv |= 2u; }
    }
  }
  o1rk_unit<NC>(c0, c1, c2, xs + 64 + i, b4, ch);
  float f = 0.f;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    f += __uint_as_float(ch[c] << 16);
    f += __uint_as_float(ch[c] & 0xFFFF0000u);
  }
  if (__any_sync(0xffffffffu, hv != 0u)) {
    if (hv & 1u) f = o1rk_fix(h0e, h0x, b4, f);
    if (hv & 2u) f = o1rk_fix(h1e, h1x, b4, f);
  }
  f += __shfl_xor_sync(0xffffffffu, f, 1);
  f += __shfl_xor_sync(0xffffffffu, f, 2);
  f += __shfl_xor_sync(0xffffffffu, f, 4);
  f += __shfl_xor_sync(0xffffffffu, f, 8);
  if (i == 0) out[2 * w + (lane >> 4)] = __float2bfloat16_rn(f);
}

int o1rk_launch(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, int64_t live, int64_t stream) {
  if (m != 1) return -1;
  o1rk_gemv<@@OPT@@><<<128, 1024, 0, (cudaStream_t)stream>>>(
      (const int4*)img, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (const uint32_t*)esc, m, (uint32_t)b4,
      (uint32_t)live);
  return (int)cudaGetLastError();
}
'''
def _o1rk_source():
 return _O1RK_CUDA.replace("@@OPT@@",str(int(_O1RK_MODES[_O1RK_MODE])))
def _o1rk_build():
 src=_o1rk_source()
 name="o1rk_%s_%s"%(_O1RK_MODE,hashlib.sha1(src.encode()).hexdigest()[:10])
 return load_inline(name,_O1RK_CPP,cuda_sources=src,functions=["o1rk_launch"],
  extra_cuda_cflags=["-O3","-lineinfo"],no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
def _o1rk_pack(w):
 n,k=w.shape
 G,dev=n//2,w.device
 v=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hist=torch.bincount(((v>>8)&127).flatten(),minlength=128).cpu()
 base=int(torch.stack([hist[b:b+8].sum()for b in range(121)]).argmax())
 u=torch.arange(2,device=dev).view(2,1,1,1,1)
 g=torch.arange(G,device=dev).view(1,G,1,1,1)
 ln=torch.arange(32,device=dev).view(1,1,32,1,1)
 c=torch.arange(4,device=dev).view(1,1,1,4,1)
 j=torch.arange(8,device=dev).view(1,1,1,1,8)
 shape=(2,G,32,4,8)
 rows=(2*g+(ln>>4)).expand(shape)
 ks=(512*u+128*c+8*(ln&15)+j).expand(shape)
 V=v[rows,ks]
 del rows
 s=(V>>15)&1
 d=((V>>8)&127)-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 code=(s[...,:4]<<7)|(d[...,4:]<<4)|(s[...,4:].roll(1,dims=-1)<<3)|d[...,:4]
 lo=(V&255).to(torch.uint8).view(2,G,32,2,16).permute(0,1,3,2,4)
 img=torch.cat([lo,code.to(torch.uint8).reshape(2,G,32,16).unsqueeze(2)],dim=2).contiguous()
 cb=img[:,:,2].reshape(2,G,32,4,4).to(torch.int32)
 rot=((cb>>4)|(cb.roll(-1,dims=-1)<<4))&0xFF
 hi=torch.cat([((cb&0x87)+base),((rot&0x87)+base)],dim=-1)
 lob=img[:,:,:2].permute(0,1,3,2,4).reshape(2,G,32,4,8).to(torch.int32)
 want=torch.where(inwin,V,(V&0x80FF)|(base<<8))
 if base>120 or not torch.equal((hi<<8)|lob,want):
  raise ValueError("o1rk: the image does not decode to the weights")
 del cb,rot,hi,lob,want,s,d,code,lo
 eu,eg,el,ec,ej=(~inwin).nonzero().unbind(1)
 kk=512*eu+128*ec+8*(el&15)+ej
 wt=V[eu,eg,el,ec,ej]
 entry=wt|(kk<<16)|((el>>4)<<26)
 order=torch.argsort(eg*4096+kk*2+(el>>4))
 gs=eg[order]
 rank=torch.arange(len(gs),device=dev)-torch.searchsorted(gs,gs)
 esc=torch.full((G,32),-1,dtype=torch.int32,device=dev)
 if len(gs):
  if int(rank.max())>=32:
   raise ValueError("o1rk: an escape list overflows")
  if int(torch.bincount(eg*32+el).max())>2:
   raise ValueError("o1rk: more than 2 escapes on one lane")
  esc[gs,rank]=entry[order].to(torch.int32)
 max_esc=int((esc!=-1).sum(1).max())
 return img.view(-1),esc,base,max_esc,int(len(gs))
def _o1rk_plan(w):
 ext=_o1rk_build()
 img,esc,base,max_esc,n_esc=_o1rk_pack(w)
 b4=base*0x01010101
 plan={"wp":img,"esc":esc,"fmt":1,"max_esc":max_esc,"rows":8192}
 def launch(x,out):
  return ext.o1rk_launch(img.data_ptr(),x.data_ptr(),out.data_ptr(),esc.data_ptr(),int(x.shape[0]),b4,
   max_esc,torch.cuda.current_stream().cuda_stream)
 K=w.shape[1]
 xo=torch.zeros((1,K),dtype=torch.bfloat16,device=w.device)
 outs=torch.empty((K,w.shape[0]),dtype=torch.bfloat16,device=w.device)
 for kc in range(K):
  xo.zero_()
  xo[0,kc]=1.0
  if launch(xo,outs[kc:kc+1])!=0:
   raise ValueError("o1rk: launch failed")
 if not torch.equal(outs,w.t()):
  bad=int((outs!=w.t()).any(1).sum())
  raise ValueError("o1rk: one-hot columns not exact (%d of %d differ)"%(bad,K))
 xo.zero_()
 launch(xo,outs[:1])
 if bool(outs[:1].any()):
  raise ValueError("o1rk: zero input not zero")
 del outs
 gen=torch.Generator(device=w.device).manual_seed(4111)
 errs=[]
 for scale in(1.0,30.0):
  xr=torch.randn((1,K),generator=gen,device=w.device)
  xr[:,::53]*=scale
  xr=xr.to(torch.bfloat16)
  ref=torch.cat([xr.double()@w[r:r+1024].double().T for r in range(0,w.shape[0],1024)],dim=1)
  ref=ref.to(torch.bfloat16).double()
  out=torch.empty((1,w.shape[0]),dtype=torch.bfloat16,device=w.device)
  if launch(xr,out)!=0:
   raise ValueError("o1rk: launch failed")
  err=float((out.double()-ref).norm()/ref.norm())
  if not bool(torch.isfinite(out).all())or not err<=_O1RK_RANDOM_TOL:
   raise ValueError("o1rk: random rel L2 %.3g > %.3g"%(err,_O1RK_RANDOM_TOL))
  errs.append(err)
 note="mode=%s base=%d escapes=%d max_esc=%d random_rel_l2=%s"%(
  _O1RK_MODE,base,n_esc,max_esc,",".join("%.4g"%e for e in errs))
 return plan,launch,note
def _o1rk_cells(weights):
 w=weights["o"]
 if(tuple(w.shape)!=(8192,1024)or w.dtype!=torch.bfloat16 or not w.is_cuda
  or torch.cuda.get_device_capability(w.device)!=(9,0)):
  return{}
 try:
  plan,launch,note=_o1rk_plan(w)
  entry=_v51_sel_stream_entry("smallm2_o1","o",1,launch,plan,8192,1024,True)
  print("O1RK "+note,flush=True)
  return{("o",1):entry}
 except Exception as exc:
  print("OKC FALLBACK s1 o1rk refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  raise
# ---- M128: m = 128 qkv_gate / pooler / unpooler on a 12-bit register-A split-K wgmma kernel ----
# Each warpgroup adds its BF16 partial with a TMA reduce-add into an out the kernel zeroes itself (no memset node, no
# cluster). Every other (layer, m) cell keeps the route the sections above chose.
import hashlib as _m128_hashlib,threading as _m128_threading
M128_FAMILY_CUDA = CudaParts(
 arrive=r'''__device__ __forceinline__ void m128_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
''',
 arrive_relaxed=r'''__device__ __forceinline__ void m128_arrive_relaxed(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
''',
 expect=r'''__device__ __forceinline__ void m128_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
''',
 bulk=r'''__device__ __forceinline__ void m128_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
''',
 tile=r'''__device__ __forceinline__ void m128_tile(uint32_t dst, const M128Tmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
''',
 lds=r'''__device__ __forceinline__ uint4 m128_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
''',
 prmt=r'''__device__ __forceinline__ uint32_t m128_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
''',
 hb=r'''__device__ __forceinline__ uint32_t m128_hb(uint32_t c, uint32_t Tb) { return M128_LOP ? ((c & 0x87878787u) | Tb) : ((c & 0x87878787u) + Tb); }
''',
 hi=r'''__device__ __forceinline__ void m128_hi(const uint4& c, uint32_t Tb, uint32_t* H) {
  H[0] = m128_hb(c.x, Tb); H[1] = m128_hb(__funnelshift_r(c.x, c.x, 4), Tb);
  H[2] = m128_hb(c.y, Tb); H[3] = m128_hb(__funnelshift_r(c.y, c.y, 4), Tb);
  H[4] = m128_hb(c.z, Tb); H[5] = m128_hb(__funnelshift_r(c.z, c.z, 4), Tb);
  H[6] = m128_hb(c.w, Tb); H[7] = m128_hb(__funnelshift_r(c.w, c.w, 4), Tb);
}
''',
 unroll=r'''__device__ __forceinline__ void m128_unroll(F&& f, std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I>{}), ...); }
''',
 join=r'''__device__ __forceinline__ void m128_join(const uint4& l0, const uint4& l1, const uint32_t* H, uint32_t* A) {
  A[0] = m128_prmt(l0.x, H[0], 0x5140); A[1] = m128_prmt(l0.x, H[0], 0x7362);
  A[2] = m128_prmt(l0.y, H[1], 0x5140); A[3] = m128_prmt(l0.y, H[1], 0x7362);
  A[4] = m128_prmt(l0.z, H[2], 0x5140); A[5] = m128_prmt(l0.z, H[2], 0x7362);
  A[6] = m128_prmt(l0.w, H[3], 0x5140); A[7] = m128_prmt(l0.w, H[3], 0x7362);
  A[8] = m128_prmt(l1.x, H[4], 0x5140); A[9] = m128_prmt(l1.x, H[4], 0x7362);
  A[10] = m128_prmt(l1.y, H[5], 0x5140); A[11] = m128_prmt(l1.y, H[5], 0x7362);
  A[12] = m128_prmt(l1.z, H[6], 0x5140); A[13] = m128_prmt(l1.z, H[6], 0x7362);
  A[14] = m128_prmt(l1.w, H[7], 0x5140); A[15] = m128_prmt(l1.w, H[7], 0x7362);
}
''',
 xor=r'''__device__ __forceinline__ void m128_xor(uint32_t* H, uint32_t e) {
  const uint32_t r = (e >> 8) & 15u;
  const uint32_t xr = (e & 0x7fu) << (16 * (r & 1u) + 8 * ((e >> 7) & 1u));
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
''',
 patch=r'''__device__ __forceinline__ void m128_patch(uint32_t* H, int s, uint4& E, uint32_t& hs, uint32_t& hn) {
  // UN: hn = the warp's next escape stage (min over its lanes of hs, warp-uniform); a stage without an escape costs
  // one uniform compare and branch (no per-lane compare, no vote)
  // UNP: the patch runs converged under the uniform test (lanes without an escape here XOR 0 into H[0]): no
  // divergent branch and no reconvergence before the aligned wgmma fence
  while (hn == (uint32_t)s) {
    const bool p = hs == (uint32_t)s;
    m128_xor(H, p ? E.x : 0u);
    E.x = p ? E.y : E.x; E.y = p ? E.z : E.y; E.z = p ? E.w : E.z; E.w = p ? ~0u : E.w;
    hs = E.x >> 17;
    hn = __reduce_min_sync(0xffffffffu, hs);
  }
}
''',
 desc=r'''__device__ __forceinline__ uint64_t m128_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
''',
 keep=r'''__device__ __forceinline__ void m128_keep(float (&D)[64]) {
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
''',
 keep_2=r'''__device__ __forceinline__ void m128_keep(uint32_t (&A)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
''',
 pack=r'''__device__ __forceinline__ uint32_t m128_pack(float lo, float hi) {
  uint32_t d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
''',
 mma=r'''__device__ __forceinline__ void m128_mma(float (&D)[64], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}


''',
 kernel=r'''__global__ void __launch_bounds__(384, 1) m128_kernel(const M128P p, const __grid_constant__ M128Tmap tx, const __grid_constant__ M128Tmap to,
                                                        const __grid_constant__ M128Tmap to4) {
''',
 M128Enc=r'''typedef CUresult (*M128Enc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                            const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
''',
 map=r'''static int m128_map(M128Tmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static M128Enc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (M128Enc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
''')
_M128_TMPL = M128_FAMILY_CUDA.source({},
 r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define M128_PROBE @@PROBE@@
#define M128_EM @@EM@@  // 1: per-warp mask of the stages that carry an escape (no vote on the other stages)
// 1: escape-free loop: escapes are packed as 2^(2B-127) (offset 0, sign 0, low byte 0), so the loop has no patch at all;
// each escape's x column times (W - 2^(2B-127)) is added to the accumulators after the last wgmma (two FMAs, the
// decoded value first, so a one-hot row stays exact). Warp 11 gathers each escape's x column from global / L2 at the
// start into a shared gather area (as a 9th arriver on the x ring it gated every stage by 0.1-0.15 us); warp 10
// alone zeroes out.
#define M128_EF @@EF@@
#define M128_XGMAX 96  // escapes per CTA the gather area holds (host falls back to the pin route above it)
// stages per wgmma commit group (1: 4 wgmma per group; 2: 8, two x slots per group, so XS >= 4 and 2 x KT live slots)
#define M128_KT @@KT@@
// 1: each warpgroup's reduce-add as four 32-token boxes, the first at token chunk ks % 4 (the KS CTAs of a column block
// start on different lines instead of all adding into the same lines in the same order)
#define M128_RS @@RS@@
// 1: thread 0 issues the first ring's W and x loads right after the barrier init (before the CTA barrier); the math
// warps' escape cursor is still loaded at entry (ahead of the ring's burst: loaded after it, it waited ~2.8 us)
// but first used after the CTA barrier, so no warp waits for it before the ring is issued
#define M128_EARLY @@EARLY@@
// 1: the reduce issuer (warp 0 lane 0 of each warpgroup) acquires the zero flag and runs its fence.proxy.async.global
// before wait_group 0, under the last group's wgmmas, instead of after the slab (same acquire -> fence -> issue order)
#define M128_FE @@FE@@
// 1 (KT 1, WS == XS): the loop body is 2 x WS stages, so every ring slot, phase bit, descriptor and A buffer is a
// compile-time constant (no stage % WS, stage / WS per stage)
#define M128_UR @@UR@@
// 1: the pack holds 2^(2S) x W with S making the window base B a multiple of 8, so the hi bytes decode with one LOP3,
// (C & 0x87878787) | B, instead of an AND and an ADD; the FP32 accumulators are scaled by 2^(-2S) before the store
// (a power of two: exact)
#define M128_LOP @@LOP@@
// 1: the reduce-adds are issued by warp 10 (the zero-count poller: it already holds the gpu-scope acquire and the
// fence.proxy.async.global): the math warps write their slabs, fence, arrive on named barrier 5 and exit; warp 10
// waits on it and issues both warpgroups' reduce-adds. The out tensormaps are prefetched at entry
#define M128_WI @@WI@@
// 1: the escape cursor (loaded at entry) is first used only after stage 0's codes are in registers, so its DRAM
// latency hides under stage 0's (the compiler otherwise consumed it before the stage-0 wait: head 1.79 vs 1.54 us)
#define M128_EL @@EL@@
// 1: every math lane arrives on the W / x empty barriers (count 256 = 8 warps x 32 lanes; each lane's own LDS or
// wait_group precedes its own arrive), so a slot release needs no __syncwarp and no lane-0 predicate
#define M128_AA @@AA@@
// > 0: the producers space the first ring's issues by PACE SM clocks (stage s at s x PACE after the CTA barrier), so the
// grid's stage-0 requests reach DRAM ahead of its later stages (all issued at once, they are served interleaved and
// stage 0 lands with most of the burst: head 1.28-1.54 us against ~0.9 for stage 0 alone)
#define M128_PACE @@PACE@@

// M128: out[m, N] = x[m, K] @ W[N, K]^T at m <= 128 (qkv_gate / pooler / unpooler, m = 128).
// CTA = 128 W rows x all m tokens x K/KS on a one-wave (N/128, KS) grid, 384 threads:
//   warps 0-7   math: warpgroup g = W rows 64g..64g+63, warp = 16-row tile; per k64 stage each lane loads 48 B of
//               12-bit codes, decodes them to 16 bf16x2 A registers and issues 4 wgmma m64n128k16 (A registers,
//               B = the x tile in shared memory, 128-byte swizzle)
//   warp 8      W lane: one 12,288 B bulk copy per stage (the block's k64 chunk of codes), L2 evict_first
//   warp 9      x lane: one 2D TMA tile [128 tokens][64 k] (16 KB) per stage, L2 evict_last
//   warps 10-11 zero this CTA's 1/KS token slice of out[:, block columns], then a release count per row block
// Two rings: WS W slots (12 KB) and XS x slots (16 KB), each slot with its own full barrier (the lane's expect_tx) and
// empty barrier; a W slot is released right after its codes are in registers, an x slot once wait_group 1 retires
// its wgmmas. A W slot is refilled one DRAM latency before its use, so WS sets how many stages of W are in flight.
// Epilogue: FP32 -> BF16, stmatrix.trans into a swizzled slab over the drained x ring, one TMA reduce-add (bf16) per
// warpgroup into out, after the row block's count reached KS (every slice zeroed).
// Codec (lossless, prepared on the host): per value the low byte raw, the top-7 exponent bits as a 3-bit offset from
// the table base B, the sign; values outside B..B+7 decode with offset 0 and are patched by an XOR from the thread's
// own stage-sorted escape list (4 entries per thread).
struct alignas(64) M128Tmap { unsigned long long v[16]; };
struct M128P {
  const uint8_t* W;      // [NB][KC][8 tiles][1536]
  const uint32_t* esc;   // [KS][NB][8 warps][32 lanes][4] entries (stage << 17 | lane << 12 | reg << 8 | half << 7 | xor7)
  __nv_bfloat16* out;    // [m][N]
  const unsigned short* x;  // EF: [m][K] bf16 bits (warp 11 gathers the escapes' columns)
  int* cnt;              // [2][NB] zero / poll counts, zero between launches
  int m, N, KC, NB;
  uint32_t Tb;           // B in every byte
  float osc;             // LOP: 2^(-2S), the output scale of the scaled pack
  unsigned long long* prof;  // PROBE: globaltimer stamps [CTA][16]
  const int* ec;    // EF: [KS * NB][XGMAX] copy list per CTA, stage-sorted: stage << 8 | k within the stage (gather slot
                    // = rank), -1 padded
  const int* ea;    // EF: [KS * NB][8 warps][8 row groups][8] apply entries: gather slot | half << 7 | W's bf16 bits << 16,
                    // -1 padded (fixed strides: both lists load at entry with no dependent load)
};
__device__ __forceinline__ unsigned long long m128_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

__device__ __forceinline__ void m128_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nM128_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra M128_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
''',
 'arrive',
 r'''// relaxed arrive: the slots are only read by the consumers (LDS, wgmma retired by wait_group), so no release order
''',
 'arrive_relaxed',
 'expect',
 'bulk',
 'tile',
 'lds',
 'prmt',
 r'''// hi bytes of the 32 values of one stage: H[2i] = values 0-3 of step i, H[2i+1] = values 4-7 (code word rotated by 4)
''',
 'hb',
 'hi',
 r'''template <typename F, int... I>
''',
 'unroll',
 r'''// A register r = H[r >> 1] bytes (r & 1) * 2, +1 interleaved with the low bytes
''',
 'join',
 r'''// one escape: XOR its 7 bits into hi byte (reg & 1) * 2 + half of H[reg >> 1]; asm so the 8 selects stay a branch
// target (not if-converted into every stage)
''',
 'xor',
 r'''// the thread's escapes of stage s (warp-uniform loop: the wgmma.fence then waits for no single walker)
''',
 'patch',
 'desc',
 'keep',
 r'''template <int N>
''',
 'keep_2',
 r'''__device__ __forceinline__ unsigned long long m128_clk() { unsigned long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)); return c; }
''',
 'pack',
 'mma',
 r'''template <int WS, int XS>
struct M128C {
  static constexpr int XB = 16384, WB = 12288, XG = M128_EF ? M128_XGMAX * 256 : 0;
  static constexpr int SMEM = 1024 + XS * XB + WS * WB + XG + 16 * (WS + XS) + 16 + 8;
};

// PROBE (measurement instances, wrong output except 1): 1 globaltimer stamps per CTA: [0] entry, [1] stage 0 in (math
// warp 0), [2] last wgmma retired, [3] reduce-add read done, [4] W lane issued its last chunk, [5] zero flag published,
// [6] KCS, [7] both warpgroups retired (epilogue start), [8] slab written, [9] reduce-add issued, [10] reduce-add
// complete (writes done; PROBE 1 only waits for it), [11] / [12] clock64 beside [1] / [2] (the loop's SM clock), [13]
// clock64 beside [0] (the head in SM clocks: the globaltimer ticks in 256 ns steps here); 2 x
// loaded for the first XS stages only (W stream alone); 3 W loaded for the first WS stages only (x stream
// alone); 4 no wgmma (delivery + decode); 5 empty (returns after the barrier init); 6 no escape patch; 7 both W and x
// loaded for the first ring's worth only (decode + escape + wgmma on resident data: the consumer's own pace); 8 as 7
// with no decode after the first two groups (wgmma issue alone on resident data); 9 the full kernel plus 16 independent
// ALU adds per stage per math warp (does an issued ALU instruction cost tensor time?)
template <int WS, int XS, int PROBE>
''',
 'kernel',
 r'''#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(XS >= 2 && WS >= 2, "the epilogue slabs need two x slots");
  static_assert(XS >= 2 * M128_KT, "a group's KT x slots stay live until the next group's wait_group 1");
  static_assert(!(M128_WI && M128_FE), "WI moves the issue (and its fence) to warp 10");
  constexpr int XB = M128C<WS, XS>::XB, WB = M128C<WS, XS>::WB;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + XS * XB, xg = wring + WS * WB, bars = xg + M128C<WS, XS>::XG;
  const uint32_t wfull = bars, wempty = bars + 8 * WS, xfull = bars + 16 * WS, xempty = xfull + 8 * XS, zflag = xfull + 16 * XS;
  const uint32_t xgbar = zflag + 8;  // EF: the gather is complete (count 1)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y, KS = gridDim.y, cb = nb * 128;
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  unsigned long long* const st = PROBE == 1 ? p.prof + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 16 : nullptr;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  const uint4* const ep = (const uint4*)(p.esc + ((size_t)((ks * p.NB + nb) * 8 + warp) * 32 + lane) * 4);
  if (!M128_EF && warp < 8) E = *ep;  // 16 B per thread, issued before the producers start the W stream
  uint32_t hs = (M128_EARLY || M128_EL) ? 0u : E.x >> 17;
  uint32_t hn = (M128_EARLY || M128_EL) ? 0u : __reduce_min_sync(0xffffffffu, hs);  // UN: the warp's next escape stage
  int e4[M128_EF ? M128_XGMAX / 32 : 1];  // EF warp 11: the CTA's copy list, entry i in lane i % 32 (read by shfl)
  int4 ea0 = make_int4(-1, -1, -1, -1), ea1 = ea0;  // EF math threads: their row group's apply entries
  if (tid == 0) {
    for (int i = 0; i < WS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wfull + 8 * i), "r"(1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(M128_AA ? 256 : 8));
    }
    for (int i = 0; i < XS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xfull + 8 * i), "r"(1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(M128_AA ? 256 : 8));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid == 320) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  if (warp >= 8) {  // ---------------- producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8 && lane == 0) {
      const uint8_t* src = p.W + ((size_t)nb * p.KC + s0) * WB;
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      const long long t0 = M128_PACE ? (long long)m128_clk() : 0;
      for (int s = M128_EARLY ? WS : 0, slot = 0, r = M128_EARLY ? 1 : 0; s < KCS; s++) {  // EARLY: thread 0 issued stages 0..WS-1
        if (s >= WS) m128_wait(wempty + 8 * slot, (r & 1) ^ 1);
        else if (M128_PACE) while ((long long)m128_clk() - t0 < (long long)s * M128_PACE) {}
        m128_expect(wfull + 8 * slot, WB);
        m128_bulk(wring + slot * WB, src + (size_t)s * WB, WB, wfull + 8 * slot, pol);
        if (++slot == WS) { slot = 0; r++; }
      }
    } else if (warp == 9 && lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      const long long t0 = M128_PACE ? (long long)m128_clk() : 0;
      for (int s = M128_EARLY ? XS : 0, slot = 0, r = M128_EARLY ? 1 : 0; s < KCS; s++) {
        if (s >= XS) m128_wait(xempty + 8 * slot, (r & 1) ^ 1);
        else if (M128_PACE) while ((long long)m128_clk() - t0 < (long long)s * M128_PACE) {}
        m128_expect(xfull + 8 * slot, XB);
        m128_tile(xring + slot * XB, &tx, (s0 + s) * 64, 0, xfull + 8 * slot, pol);
        if (++slot == XS) { slot = 0; r++; }
      }
    } else if (warp >= 10) {
      const int t = tid - 320, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      constexpr int ZT = M128_EF ? 32 : 64;  // EF: warp 10 alone zeroes, so warp 11 gathers from stage 0
      if (t < ZT) {
        for (int e = t; e < (r1 - r0) * 16; e += ZT) {
          __nv_bfloat16* d = p.out + (size_t)(r0 + e / 16) * p.N + cb + (e % 16) * 8;
          asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
        }
        asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores before the async-proxy adds
        if (ZT == 64) asm volatile("bar.sync 4, 64;\n" ::: "memory");
        if (t == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + nb) : "memory");
      }
      if (t == 0) {
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {  // off the critical path; a grid that is not co-resident traps
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + nb) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        if (!M128_WI) asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        // the last of the block's KS pollers clears both counts for the next launch (the kernel boundary orders it)
        if (atomicAdd(p.cnt + p.NB + nb, 1) == KS - 1) { p.cnt[nb] = 0; p.cnt[p.NB + nb] = 0; }
      }
    }
    return;
  }
  // ---------------- math warpgroups
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = m128_desc(xring);
  float D[64];  // never zero-filled: scale-d 0 on the CTA's first k16
  constexpr int KT = M128_KT, NA = 16 * KT;
  uint32_t A0[NA], A1[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) A0[i] = A1[i] = 0u;
  uint4 Q[3 * KT];  // the next group's codes, 3 x 16 B per stage
#pragma unroll
  for (int i = 0; i < 3 * KT; i++) Q[i] = make_uint4(0, 0, 0, 0);
  // slot releases: AA every lane arrives; otherwise lane 0 after a __syncwarp
  auto rel_w = [&](uint32_t b) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // class-2 fence
    __syncwarp(); if (lane == 0) m128_arrive(b);
  };
  auto rel_x = [&](uint32_t b) {
    __syncwarp(); if (lane == 0) m128_arrive_relaxed(b);
  };
  auto load = [&](int s, uint4* q) {  // full wait, the warp's 48 B per lane of stage s, the W slot released
    const int slot = s % WS;
    m128_wait(wfull + 8 * slot, (s / WS) & 1);
    const uint32_t a = wl + slot * WB;
    q[0] = m128_lds(a); q[1] = m128_lds(a + 512); q[2] = m128_lds(a + 1024);
    rel_w(wempty + 8 * slot);
  };
  auto release_x = [&](int s) { rel_x(xempty + 8 * (s % XS)); };
  uint32_t dk[PROBE == 9 ? 16 : 1];
#pragma unroll
  for (int i = 0; i < (PROBE == 9 ? 16 : 1); i++) dk[i] = i;
  auto decode = [&](int s, const uint4* q, uint32_t* A) {
    if (PROBE == 8 && s >= 2 * KT) return;  // wgmma alone: both A buffers keep their first decode
    uint32_t H[8];
    m128_hi(q[2], Tb, H);
    if (PROBE != 6) m128_patch(H, s, E, hs, hn);
    m128_join(q[0], q[1], H, A);
  };
  // n (compile-time) stages from s as one commit group: 4n wgmma
  auto mma = [&](int s, auto nc, uint32_t* A) {
    constexpr int n = decltype(nc)::value;
#pragma unroll
    for (int j = 0; j < n; j++) m128_wait(xfull + 8 * ((s + j) % XS), ((s + j) / XS) & 1);
    m128_keep(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < n; j++) {
      const uint64_t d = xd0 + (uint64_t)((((s + j) % XS) * XB) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) m128_mma(D, A + 16 * j + 4 * q, d + 2 * q, ((s + j) | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    m128_keep(D);
  };
  // group of n stages from s: decode (into the buffer whose wgmmas retired), issue, load the next group's codes,
  // wait_group 1 (the previous group retires), release the previous group's KT x slots
  uint32_t sink = 0;
  auto group = [&](int s, auto nc, uint32_t (&A)[NA], uint32_t (&Ap)[NA]) {
    constexpr int n = decltype(nc)::value;
#pragma unroll
    for (int j = 0; j < n; j++) decode(s + j, Q + 3 * j, A + 16 * j);
    mma(s, nc, A);
#pragma unroll
    for (int j = 0; j < KT; j++)
      if (s + KT + j < KCS) load(s + KT + j, Q + 3 * j);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    m128_keep(Ap);
    if (s > 0) {
#pragma unroll
      for (int j = 0; j < KT; j++) release_x(s - KT + j);
    }
  };
  using Full = std::integral_constant<int, KT>;
  using One = std::integral_constant<int, 1>;
#pragma unroll
  for (int j = 0; j < KT; j++) load(j, Q + 3 * j);  // KCS >= 2 KT (host check)
  if (M128_EL && !M128_EF) {  // the cursor's first use, after stage 0's codes arrived
    asm volatile("" : "+r"(E.x), "+r"(E.y), "+r"(E.z), "+r"(E.w));
    hs = E.x >> 17;
    hn = __reduce_min_sync(0xffffffffu, hs);  // UN
  }
#if M128_UR
  static_assert(M128_KT == 1 && WS == XS, "UR: KT 1 and one ring size");
  // stage s = 2 WS q + i: slot i % WS, phase (i / WS) & 1, A buffer i & 1, all compile-time
  auto ustage = [&](int s, auto ic, uint32_t (&A)[NA], uint32_t (&Ap)[NA]) {
    constexpr int i = decltype(ic)::value, slot = i % WS, ph = (i / WS) & 1;
    constexpr int ns = (i + 1) % WS, nph = ((i + 1) / WS) & 1, ps = (i + WS - 1) % WS;
    decode(s, Q, A);
    m128_wait(xfull + 8 * slot, ph);
    m128_keep(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++) m128_mma(D, A + 4 * q, d + 2 * q, (s | q) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    m128_keep(D);
    if (i < 2 * WS - 1 || s + 1 < KCS) {  // inside a full round only its last stage can be the CTA's last
      m128_wait(wfull + 8 * ns, nph);
      const uint32_t a = wl + ns * WB;
      Q[0] = m128_lds(a); Q[1] = m128_lds(a + 512); Q[2] = m128_lds(a + 1024);
      rel_w(wempty + 8 * ns);
    }
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    m128_keep(Ap);
    if (i > 0 || s > 0) rel_x(xempty + 8 * ps);  // only a round's first stage can be stage 0
  };
  // full rounds without a per-stage guard (a guard lets a stage be skipped while the next runs, so the A buffers need
  // copies inside the wgmma pipeline: ptxas C7513 serialized every wgmma in that form), then the remainder as the
  // generic pair loop (runtime slots)
  int sb = 0;
#pragma unroll 1
  for (; sb + 2 * WS <= KCS; sb += 2 * WS)
    m128_unroll([&](auto ic) {
      constexpr int i = decltype(ic)::value;
      if constexpr ((i & 1) != 0) ustage(sb + i, ic, A1, A0);
      else ustage(sb + i, ic, A0, A1);
    }, std::make_integer_sequence<int, 2 * WS>{});
  int s = sb;
#pragma unroll 1
  for (; s + 1 < KCS; s += 2) { group(s, Full{}, A0, A1); group(s + 1, Full{}, A1, A0); }
  if (s < KCS) group(s, Full{}, A0, A1);
  const int sl = KCS - 1;
#else
  group(0, Full{}, A0, A1);
  int s = KT;
#pragma unroll 1
  for (; s + 2 * KT <= KCS; s += 2 * KT) { group(s, Full{}, A1, A0); group(s + KT, Full{}, A0, A1); }
  int sl = s - KT;  // the last group's first stage (its x slots are released after wait_group 0)
  if (s + KT <= KCS) {
    group(s, Full{}, A1, A0);
    sl = s; s += KT;
    if (KT > 1 && s < KCS) { group(s, One{}, A0, A1); sl = s; }
  } else if (KT > 1 && s < KCS) {
    group(s, One{}, A1, A0);
    sl = s;
  }
#endif
  if (M128_FE && w == 0 && lane == 0) {  // FE: the reduce issuer's zero-flag acquire + proxy fence under the last wgmmas
    uint32_t f = 0;
#pragma unroll 1
    for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
    if (!f) asm volatile("trap;");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  m128_keep(D);
  m128_keep(A0); m128_keep(A1);
  for (int j = sl; j < KCS; j++) release_x(j);
  if (M128_LOP) {
    const float osc = p.osc;
#pragma unroll
    for (int i = 0; i < 64; i++) D[i] *= osc;
  }
  // ---------------- epilogue: both warpgroups retired every wgmma, so the x ring is free for the slabs
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if (PROBE == 1 && tid == 0) st[7] = m128_gt();
  const uint32_t slab = xring + g * XB;
  const int j = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int pp = 0; pp < 8; pp++) {
    const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
    const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
    const uint32_t r0 = m128_pack(D[4 * i0], D[4 * i0 + 1]), r1 = m128_pack(D[4 * i0 + 2], D[4 * i0 + 3]);
    const uint32_t r2 = m128_pack(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = m128_pack(D[4 * i0 + 6], D[4 * i0 + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
  if (PROBE == 1 && tid == 0) st[8] = m128_gt();
  if (w == 0 && lane == 0) {
    if (!M128_FE) {
      uint32_t f = 0;
      for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
      if (!f) asm volatile("trap;");
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                 :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}

''',
 'M128Enc',
 r'''static_assert(sizeof(CUtensorMap) == sizeof(M128Tmap), "CUtensorMap size");
// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128-byte swizzle
''',
 'map',
 r'''template <int WS, int XS, int PROBE>
static int m128_go(M128P& p, torch::Tensor x, torch::Tensor out, int KS) {
  using C = M128C<WS, XS>;
  auto k = m128_kernel<WS, XS, PROBE>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    attr = true;
  }
  M128Tmap tx, to, to4 = {};
  int r = m128_map(&tx, x.data_ptr(), x.size(1), p.m, 128);
  if (r) return r;
  r = m128_map(&to, out.data_ptr(), p.N, p.m, 128);
  if (r) return r;
  if (M128_RS) {
    r = m128_map(&to4, out.data_ptr(), p.N, p.m, 32);
    if (r) return r;
  }
  k<<<dim3(p.NB, KS), dim3(384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to, to4);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t m128_run(torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor cnt, int64_t KS, int64_t Tb,
                 torch::Tensor prof, int64_t probe, double osc) {
  if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
  if (x.size(0) < 1 || x.size(0) > 128 || x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128) return -11;
  if (KS < 1 || KS > 64 || W.size(1) / KS < 2 * M128_KT || cnt.numel() < 2 * W.size(0)) return -12;
  M128P p = {};
  if (esc.numel() < KS * W.size(0) * 8 * 32 * 4) return -12;
  p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
  p.x = (const unsigned short*)x.data_ptr();
  p.m = (int)x.size(0); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  p.osc = (float)osc;
  if (probe) return -14;
  return m128_go<@@WS@@, @@XS@@, 0>(p, x, out, (int)KS);
}
''')
_M128_CFG={'WS':5,'XS':5,'KS':{'qkv_gate':7,'pooler':4},'probe':0,'EM':0,'EF':0,'KT':1,'RS':0,'EARLY':0,'FE':1,'UR':1,'LOP':1,'WI':0,'EL':1,'AA':0,'PACE':0,'variants':[{'WS':4,'XS':4,'PF':1}],'route':{'qkv_gate':1}}
def _m128_source(c,t):
 for key in("WS","XS","KT"):
  t=t.replace("@@%s@@"%key,str(int(c.get(key,1))))
 t=t.replace("@@PACE@@",str(int(c.get("PACE",0))))
 for key in("probe","EM","EF","RS","EARLY","FE","UR","LOP","WI","EL","AA"):
  t=t.replace("@@%s@@"%key.upper(),"1"if c.get(key)else "0")
 return t
_M128_VARS=[{k:v for k,v in _M128_CFG.items()if k!="variants"}]
_M128_VARS+=[dict(_M128_VARS[0],**ov)for ov in _M128_CFG.get("variants",[])]
# XRUN: the UR body keeps its x ring position in registers so WS != XS (the W side stays compile-time per round); applied to the RP variants only.
_M128_XRUN_EDITS=(('  static_assert(M128_KT == 1 && WS == XS, "UR: KT 1 and one ring size");\n',
 '  static_assert(M128_KT == 1, "UR: KT 1");\n  // x ring position of the next UR stage, kept in registers so WS != XS (the W side stays compile-time per round)\n  uint32_t xsl = 0u, xph = 0u, xpl = (uint32_t)(XS - 1);\n'),
 ('    m128_wait(xfull + 8 * slot, ph);\n','    m128_wait(xfull + 8 * xsl, xph);\n'),
 ('    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);\n','    const uint64_t d = xd0 + (uint64_t)((xsl * (uint32_t)XB) >> 4);\n'),
 ("    if (i > 0 || s > 0) rel_x(xempty + 8 * ps);  // only a round's first stage can be stage 0\n",
 "    if (i > 0 || s > 0) rel_x(xempty + 8 * xpl);  // only a round's first stage can be stage 0\n    xpl = xsl;\n    if (++xsl == (uint32_t)XS) { xsl = 0u; xph ^= 1u; }\n"),)
def _m128_xrun_template(t):
 for old,new in _M128_XRUN_EDITS:
  assert t.count(old)==1,("XRUN edit anchor",t.count(old),old[:80])
  t=t.replace(old,new)
 return t
_M128_SRCS=[_m128_source(c,_M128_TMPL)for c in _M128_VARS]
_M128_SK_EDITS = (
 (r'''#define M128_PACE @@PACE@@
''', r'''#define M128_PACE @@PACE@@
// SK > 0 (d401): skewed W stream. Warpgroup g owns half of every W slot (bytes [6144 g, 6144 g + 6144): its 4 row groups
// of the chunk) with its own full / empty barriers, indexed by its logical stage as before. The W lane issues, per physical
// stage p, warpgroup 0's half of chunk p (p < KCS), then warpgroup 1's half of chunk p - SK (p >= SK): same bytes, same
// 12 KB per stage, warpgroup 1 SK stages behind in K. x stays one ring released by the later reader (warpgroup 1), so
// warpgroup 0's x lookahead is XS - 1 - SK stages. Epilogue: no CTA-wide join; warpgroup 0's slab has its own 16 KB area
#define M128_SK @@SK@@
// HR 1: the two W half-rings and the split epilogue (SK 0 with HR 1: two 6 KB copies per stage, no skew)
#define M128_HR @@HR@@
// AC (HR): warpgroup 0's W chunks in flight (A(p) waits for its release of chunk p - AC); WS >= AC + SK leaves warpgroup 1's
// half-ring room for the last SK halves, so they issue right after warpgroup 0's last (no tail gated on its releases)
#define M128_AC @@AC@@
'''),
 (r'''  static constexpr int SMEM = 1024 + XS * XB + WS * WB + XG + 16 * (WS + XS) + 16 + 8;
''', r'''  static constexpr int SKB = M128_HR ? XB : 0, NWR = M128_HR ? 2 : 1;  // SK: warpgroup 0's slab area; two W half-rings
  static constexpr int SMEM = 1024 + XS * XB + WS * WB + SKB + XG + 16 * (NWR * WS + XS) + 16 + 8;
'''),
 (r'''  static_assert(!(M128_WI && M128_FE), "WI moves the issue (and its fence) to warp 10");
''', r'''  static_assert(!(M128_WI && M128_FE), "WI moves the issue (and its fence) to warp 10");
  static_assert(M128_SK >= 0 && M128_SK <= XS - 3 && M128_AC >= 1 && M128_AC <= WS && (M128_HR || !M128_SK) && (!M128_HR || (!M128_EARLY && !M128_EF && !M128_WI && !M128_PACE)),
                "SK: x lookahead XS - 1 - SK >= 2 stages; the EARLY / EF / WI / PACE producers are not skewed");
'''),
 (r'''  const uint32_t xring = sbase, wring = sbase + XS * XB, xg = wring + WS * WB, bars = xg + M128C<WS, XS>::XG;
  const uint32_t wfull = bars, wempty = bars + 8 * WS, xfull = bars + 16 * WS, xempty = xfull + 8 * XS, zflag = xfull + 16 * XS;
''', r'''  constexpr int NWR = M128C<WS, XS>::NWR;
  const uint32_t xring = sbase, wring = sbase + XS * XB, slab0 = wring + WS * WB, xg = slab0 + M128C<WS, XS>::SKB;
  const uint32_t bars = xg + M128C<WS, XS>::XG;
  const uint32_t wfull = bars, wempty = bars + 8 * NWR * WS, xfull = bars + 16 * NWR * WS, xempty = xfull + 8 * XS, zflag = xfull + 16 * XS;
'''),
 (r'''    for (int i = 0; i < WS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wfull + 8 * i), "r"(1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(M128_AA ? 256 : 8));
    }
''', r'''    for (int i = 0; i < NWR * WS; i++) {  // SK: [warpgroup][slot], each empty released by its own warpgroup's 4 warps
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wfull + 8 * i), "r"(1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"((M128_AA ? 256 : 8) / NWR));
    }
'''),
 (r'''      for (int s = M128_EARLY ? WS : 0, slot = 0, r = M128_EARLY ? 1 : 0; s < KCS; s++) {  // EARLY: thread 0 issued stages 0..WS-1
''', r'''#if M128_HR
      // physical stage p: warpgroup 0's half of chunk p, then warpgroup 1's half of chunk p - SK, each into its half-ring
      // slot (chunk % WS) once that half-slot's previous chunk was released
      constexpr uint32_t HB = WB / 2;
      for (int p = 0, ia = 0, pa = 0, ib = 0, pb = 0, qa = 0, qp = 0; p < KCS + M128_SK; p++) {
        if (p < KCS) {
          if (p >= M128_AC) {  // warpgroup 0 released chunk p - AC (AC <= WS: so also this slot's previous chunk p - WS)
            m128_wait(wempty + 8 * qa, qp & 1);
            if (++qa == WS) { qa = 0; qp++; }
          }
          m128_expect(wfull + 8 * ia, HB);
          m128_bulk(wring + ia * WB, src + (size_t)p * WB, HB, wfull + 8 * ia, pol);
          if (++ia == WS) { ia = 0; pa++; }
        }
        if (p >= M128_SK) {
          const int c = p - M128_SK;
          if (c >= WS) m128_wait(wempty + 8 * (WS + ib), (pb & 1) ^ 1);
          m128_expect(wfull + 8 * (WS + ib), HB);
          m128_bulk(wring + ib * WB + HB, src + (size_t)c * WB + HB, HB, wfull + 8 * (WS + ib), pol);
          if (++ib == WS) { ib = 0; pb++; }
        }
      }
      if (false)
#endif
      for (int s = M128_EARLY ? WS : 0, slot = 0, r = M128_EARLY ? 1 : 0; s < KCS; s++) {  // EARLY: thread 0 issued stages 0..WS-1
'''),
 (r'''  const uint32_t wl = wring + warp * 1536 + lane * 16;
''', r'''  const uint32_t wl = wring + warp * 1536 + lane * 16;
  // SK: the warpgroup's own half-ring barriers; g through REDUX (a uniform register), so the barrier operands stay
  // [UR + imm] as in the pin (a per-thread g put each W wait in a BSSY / BSYNC region plus a WARPSYNC per stage)
  const uint32_t gu = M128_HR ? __reduce_max_sync(0xffffffffu, (uint32_t)g) : 0u;
  const uint32_t wfg = wfull + 8 * WS * gu, weg = wempty + 8 * WS * gu;
'''),
 (r'''    m128_wait(wfull + 8 * slot, (s / WS) & 1);
    const uint32_t a = wl + slot * WB;
    q[0] = m128_lds(a); q[1] = m128_lds(a + 512); q[2] = m128_lds(a + 1024);
    rel_w(wempty + 8 * slot);
''', r'''    m128_wait(wfg + 8 * slot, (s / WS) & 1);
    const uint32_t a = wl + slot * WB;
    q[0] = m128_lds(a); q[1] = m128_lds(a + 512); q[2] = m128_lds(a + 1024);
    rel_w(weg + 8 * slot);
'''),
 (r'''      m128_wait(wfull + 8 * ns, nph);
      const uint32_t a = wl + ns * WB;
      Q[0] = m128_lds(a); Q[1] = m128_lds(a + 512); Q[2] = m128_lds(a + 1024);
      rel_w(wempty + 8 * ns);
''', r'''      m128_wait(wfg + 8 * ns, nph);
      const uint32_t a = wl + ns * WB;
      Q[0] = m128_lds(a); Q[1] = m128_lds(a + 512); Q[2] = m128_lds(a + 1024);
      rel_w(weg + 8 * ns);
'''),
 (r'''  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if (PROBE == 1 && tid == 0) st[7] = m128_gt();
  const uint32_t slab = xring + g * XB;
''', r'''#if M128_HR
  // warpgroup 0 writes its slab into its own area while warpgroup 1 still streams; warpgroup 1 takes x slot 1 once the
  // last chunk's x empty phase completed (warpgroup 0 arrives on it after its wait_group 0: every wgmma of it retired)
  if (g == 1) m128_wait(xempty + 8 * ((KCS - 1) % XS), ((KCS - 1) / XS) & 1);
  if (PROBE == 1 && tid == 0) st[7] = m128_gt();
  const uint32_t slab = g ? xring + XB : slab0;
#else
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if (PROBE == 1 && tid == 0) st[7] = m128_gt();
  const uint32_t slab = xring + g * XB;
#endif
'''),
 )
def _m128_sk_template(t):
 for old,new in _M128_SK_EDITS:
  assert t.count(old)==1,("SK edit anchor",t.count(old),old[:80])
  t=t.replace(old,new)
 return t
_M128_SK_SPECS=(('pooler','s22',0,{'WS':4,'XS':6,'HR':0,'AC':4,'RP':1},2),)  # s22 pooler: W ring 4, x ring 6
_M128_SK_ROUTES={}
for _sk_layer,_sk_label,_sk_base,_sk_ov,_sk_d in _M128_SK_SPECS:
 _M128_VARS.append(dict(_M128_VARS[_sk_base],**dict({"HR":1},**_sk_ov),SK=_sk_d))
 _M128_SRCS.append(_m128_source(_M128_VARS[-1],_m128_sk_template(_M128_TMPL)).replace("@@SK@@",str(int(_sk_d))).replace(
  "@@HR@@",str(int(_M128_VARS[-1]["HR"]))).replace("@@AC@@",str(int(_M128_VARS[-1].get("AC",_M128_VARS[-1]["WS"])))))
 _M128_SK_ROUTES[len(_M128_VARS)-1]=(_sk_label,int(_M128_CFG["route"].get(_sk_layer,0)))
 _M128_CFG["route"][_sk_layer]=len(_M128_VARS)-1
_M128_RP_EDITS = (
 (r'''#define M128_AC @@AC@@
''', r'''#define M128_AC @@AC@@
// RP 1: the repacked W image [NB][KS][PS][12 KB] (PS = max KCS + SK): one copy per physical stage into the shared slot
#define M128_RP 1
'''),
 (r'''SKB = M128_HR ? XB : 0, NWR = M128_HR ? 2 : 1;''', r'''SKB = (M128_HR || M128_RP) ? XB : 0, NWR = M128_HR ? 2 : 1;'''),
 (r'''(M128_HR || !M128_SK) && (!M128_HR || (''', r'''(M128_HR || M128_RP || !M128_SK) && !(M128_HR && M128_RP) && (!(M128_HR || M128_RP) || ('''),
 (r'''  int m, N, KC, NB;
''', r'''  int m, N, KC, NB, PS;  // PS (RP): physical stages per K split in the RP image
'''),
 (r'''      if (false)
#endif
      for (int s = M128_EARLY''', r'''      if (false)
#elif M128_RP
      // physical stage q: one contiguous copy of the image's stage q (warpgroup 0's half of chunk q | warpgroup 1's half of
      // chunk q - SK; only the valid half at the first / last SK stages) into slot q % WS once both warpgroups released it
      constexpr uint32_t HB = WB / 2;
      const uint8_t* const img = p.W + (size_t)(nb * KS + ks) * p.PS * WB;
      for (int q = 0, slot = 0, r = 0; q < KCS + M128_SK; q++) {
        if (q >= WS) m128_wait(wempty + 8 * slot, (r & 1) ^ 1);
        const uint32_t off = q < KCS ? 0u : HB, bytes = (q < M128_SK || q >= KCS) ? HB : WB;
        m128_expect(wfull + 8 * slot, bytes);
        m128_bulk(wring + slot * WB + off, img + (size_t)q * WB + off, bytes, wfull + 8 * slot, pol);
        if (++slot == WS) { slot = 0; r++; }
      }
      if (false)
#endif
      for (int s = M128_EARLY'''),
 (r'''  const uint32_t gu = M128_HR ? __reduce_max_sync(0xffffffffu, (uint32_t)g) : 0u;
  const uint32_t wfg = wfull + 8 * WS * gu, weg = wempty + 8 * WS * gu;
''', r'''  const uint32_t gu = (M128_HR || M128_RP) ? __reduce_max_sync(0xffffffffu, (uint32_t)g) : 0u;
  const uint32_t wfg = wfull + 8 * WS * (M128_HR ? gu : 0u), weg = wempty + 8 * WS * (M128_HR ? gu : 0u);
  const int dg = M128_RP ? M128_SK * (int)gu : 0;  // RP: warpgroup 1 reads logical stage s from physical stage s + SK
  // RP, UR round: warpgroup 1's slot of stage i + 1 is ns + SK, or ns + SK - WS after a wrap (phase flipped), a compile-time
  // case per stage: per-warpgroup bases for both cases (warpgroup 0: the pin's) and the flipped phase as two registers
  const uint32_t g1 = dg ? 1u : 0u;
  const uint32_t wfa = wfull + 8u * M128_SK * g1, wfb = wfull + (uint32_t)(8 * (M128_SK - WS)) * g1;
  const uint32_t wea = wempty + 8u * M128_SK * g1, web = wempty + (uint32_t)(8 * (M128_SK - WS)) * g1;
  const uint32_t wla = wl + (uint32_t)(M128_SK * WB) * g1, wlb = wl + (uint32_t)((M128_SK - WS) * WB) * g1;
  uint32_t f1 = g1, nf1 = g1 ^ 1u;
  asm volatile("" : "+r"(f1), "+r"(nf1));
'''),
 (r'''    const int slot = s % WS;
    m128_wait(wfg + 8 * slot, (s / WS) & 1);
''', r'''    const int sp = s + dg, slot = sp % WS;  // RP: the physical stage
    m128_wait(wfg + 8 * slot, (sp / WS) & 1);
'''),
 (r'''      m128_wait(wfg + 8 * ns, nph);
      const uint32_t a = wl + ns * WB;
      Q[0] = m128_lds(a); Q[1] = m128_lds(a + 512); Q[2] = m128_lds(a + 1024);
      rel_w(weg + 8 * ns);
''', r'''      // RP: physical stage s + 1 + dg (sb is a multiple of 2 WS): slot ns + dg or, after a wrap, ns + dg - WS with the phase
      // flipped; the wrap is a compile-time case, so the stage picks precomputed bases and adds no instruction
      constexpr bool wrap = ns + M128_SK >= WS;
      m128_wait((wrap ? wfb : wfa) + 8 * ns, wrap ? (nph ? nf1 : f1) : (uint32_t)nph);
      const uint32_t a = (wrap ? wlb : wla) + ns * WB;
      Q[0] = m128_lds(a); Q[1] = m128_lds(a + 512); Q[2] = m128_lds(a + 1024);
      rel_w((wrap ? web : wea) + 8 * ns);
'''),
 (r'''  for (int j = 0; j < KT; j++) load(j, Q + 3 * j);  // KCS >= 2 KT (host check)
''', r'''  if (dg) {  // RP: warpgroup 1 has no half in physical stages 0..SK-1: wait their phase 0 (else its first parity-1 wait on
    // those slots could pass before their copy landed), then release them for the W lane
    for (int j = 0; j < M128_SK; j++) {
      m128_wait(wfull + 8 * j, 0);
      rel_w(wempty + 8 * j);
    }
  }
  for (int j = 0; j < KT; j++) load(j, Q + 3 * j);  // KCS >= 2 KT (host check)
'''),
 (r'''#if M128_HR
  // warpgroup 0 writes its slab''', r'''#if M128_HR || M128_RP
  // warpgroup 0 writes its slab'''),
 (r'''x.size(1) != W.size(1) * 64''',
 r'''(M128_RP ? (x.size(1) % 64 != 0 || W.size(1) % KS != 0 || W.size(1) / KS < (x.size(1) / 64 + KS - 1) / KS + M128_SK) : x.size(1) != W.size(1) * 64)'''),
 (r'''W.size(1) / KS < 2 * M128_KT''', r'''(M128_RP ? x.size(1) / 64 : W.size(1)) / KS < 2 * M128_KT'''),
 (r'''p.KC = (int)W.size(1);''', r'''p.KC = (int)(M128_RP ? x.size(1) / 64 : W.size(1)); p.PS = (int)(W.size(1) / KS);'''),
 )
def _m128_rp_template(t):
 t=_m128_sk_template(t)
 for old,new in _M128_RP_EDITS:
  assert t.count(old)==1,("RP edit anchor",t.count(old),old[:80])
  t=t.replace(old,new)
 return t
def _m128_rp_image(pack,KS,D):
 NB,KC=pack.shape[0],pack.shape[1]
 s0=[k*KC//KS for k in range(KS+1)]
 PS=max(s0[k+1]-s0[k]for k in range(KS))+D
 img=torch.zeros((NB,KS,PS,8,1536),dtype=pack.dtype,device=pack.device)
 for k in range(KS):
  n=s0[k+1]-s0[k]
  img[:,k,:n,0:4]=pack[:,s0[k]:s0[k+1],0:4]
  img[:,k,D:D+n,4:8]=pack[:,s0[k]:s0[k+1],4:8]
 return img.view(NB,KS*PS,8,1536)
for _i,_c in enumerate(_M128_VARS):
 if _c.get("RP"):
  _M128_SRCS[_i]=_m128_source(_c,_m128_rp_template(_m128_xrun_template(_M128_TMPL))).replace("@@SK@@",str(int(_c["SK"]))).replace(
   "@@HR@@","0").replace("@@AC@@",str(int(_c["WS"])))
_M128_PF_EDITS=(('    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // class-2 fence\n'
 '    __syncwarp(); if (lane == 0) m128_arrive(b);\n',
 '    m128_arrive(b);  // PF: every reading lane arrives after its own LDS; the class-2 fence is the W lane\'s\n'),
 ('"r"(wempty + 8 * i), "r"(M128_AA ? 256 : 8));',
 '"r"(wempty + 8 * i), "r"(256));  // PF: one arrive per reading lane'),
 ('        if (s >= WS) m128_wait(wempty + 8 * slot, (r & 1) ^ 1);\n',
 '        if (s >= WS) m128_wait(wempty + 8 * slot, (r & 1) ^ 1);\n'
 '        if (s >= WS) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // PF: class-2 fence before the refill\n'),
 )
for _i,_c in enumerate(_M128_VARS):
 if _c.get("PF"):
  for _o,_n in _M128_PF_EDITS:
   if _M128_SRCS[_i].count(_o)!=1:
    raise ValueError("PF anchor",_i,_M128_SRCS[_i].count(_o),_o[:60])
   _M128_SRCS[_i]=_M128_SRCS[_i].replace(_o,_n)
_L3FS_RP_EDITS=(('    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // class-2 fence\n'
 '    __syncwarp(); if (lane == 0) m128_arrive(b);\n',
 '    m128_arrive(b);  // PF: every reading lane arrives after its own LDS; the class-2 fence is the W lane\'s\n'),
 ('"r"(wempty + 8 * i), "r"((M128_AA ? 256 : 8) / NWR));',
 '"r"(wempty + 8 * i), "r"(256 / NWR));  // PF: one arrive per reading lane'),
 ('        if (q >= WS) m128_wait(wempty + 8 * slot, (r & 1) ^ 1);\n',
 '        if (q >= WS) m128_wait(wempty + 8 * slot, (r & 1) ^ 1);\n'
 '        if (q >= WS) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // PF: class-2 fence before the refill\n'),
 ('  auto release_x = [&](int s) { rel_x(xempty + 8 * (s % XS)); };\n',
 '  auto load_q = [&](int s, uint4* q) {  // LA: the full wait + LDS of (logical) stage s; its release follows the commit\n'
 '    const int sp = s + dg, slot = sp % WS;  // RP: the physical stage\n'
 '    m128_wait(wfg + 8 * slot, (sp / WS) & 1);\n' '    const uint32_t a = wl + slot * WB;\n'
 '    q[0] = m128_lds(a); q[1] = m128_lds(a + 512); q[2] = m128_lds(a + 1024);\n' '  };\n'
 '  auto release_x = [&](int s) { rel_x(xempty + 8 * (s % XS)); };\n'),
 ('    for (int j = 0; j < n; j++) decode(s + j, Q + 3 * j, A + 16 * j);\n' '    mma(s, nc, A);\n' '#pragma unroll\n'
 '    for (int j = 0; j < KT; j++)\n' '      if (s + KT + j < KCS) load(s + KT + j, Q + 3 * j);\n',
 '    for (int j = 0; j < n; j++) decode(s + j, Q + 3 * j, A + 16 * j);\n' '#pragma unroll\n'
 '    for (int j = 0; j < KT; j++)\n'
 '      if (s + KT + j < KCS) load_q(s + KT + j, Q + 3 * j);  // LA: wait + LDS before the HGMMA issue\n'
 '    mma(s, nc, A);\n' '#pragma unroll\n' '    for (int j = 0; j < KT; j++)\n'
 '      if (s + KT + j < KCS) rel_w(weg + 8 * ((s + KT + j + dg) % WS));  // LA: the release after the commit\n'),
 ('    decode(s, Q, A);\n    m128_wait(xfull + 8 * xsl, xph);\n','    decode(s, Q, A);\n'
 '    const bool la_next = i < 2 * WS - 1 || s + 1 < KCS;  // inside a full round only its last stage can be the CTA\'s last\n'
 '    constexpr bool la_wrap = ns + M128_SK >= WS;\n'
 '    if (la_next) {  // LA: stage s+1\'s wait + LDS before stage s\'s HGMMA issue (Q is dead once decoded)\n'
 '      m128_wait((la_wrap ? wfb : wfa) + 8 * ns, la_wrap ? (nph ? nf1 : f1) : (uint32_t)nph);\n'
 '      const uint32_t a = (la_wrap ? wlb : wla) + ns * WB;\n'
 '      Q[0] = m128_lds(a); Q[1] = m128_lds(a + 512); Q[2] = m128_lds(a + 1024);\n' '    }\n'
 '    m128_wait(xfull + 8 * xsl, xph);\n'),
 ('      m128_wait((wrap ? wfb : wfa) + 8 * ns, wrap ? (nph ? nf1 : f1) : (uint32_t)nph);\n'
 '      const uint32_t a = (wrap ? wlb : wla) + ns * WB;\n'
 '      Q[0] = m128_lds(a); Q[1] = m128_lds(a + 512); Q[2] = m128_lds(a + 1024);\n'
 '      rel_w((wrap ? web : wea) + 8 * ns);\n',
 '      rel_w((wrap ? web : wea) + 8 * ns);  // LA: the release after the commit (it covers the landed LDS)\n'),)
for _i,_c in enumerate(_M128_VARS):
 if _c.get("RP"):
  for _o,_n in _L3FS_RP_EDITS:
   if _M128_SRCS[_i].count(_o)!=1:
    raise ValueError("M128 edit table RP anchor",_i,_M128_SRCS[_i].count(_o),_o[:60])
   _M128_SRCS[_i]=_M128_SRCS[_i].replace(_o,_n)
# I32: every M128 variant computes its K-slice bounds by 32-bit unsigned division (the 64-bit divide is a ~76-instruction CALL ahead of the W lane's
# first issue); the host refuses KC (KS + 1) >= 2^31. Exact. Applied to the variant sources, so the N32 derivation keeps its own.
_L3FS_I32_EDITS=(("  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;\n",
 "  const int s0 = (int)((unsigned)(ks * p.KC) / (unsigned)KS), KCS = (int)((unsigned)((ks + 1) * p.KC) / (unsigned)KS) - s0;  // I32\n"),
 ("  if (probe) return -14;\n","  if (W.size(1) * (KS + 1) >= (1LL << 31)) return -12;  // I32\n  if (probe) return -14;\n"),)
for _i in range(len(_M128_SRCS)):
 for _o,_n in _L3FS_I32_EDITS:
  if _M128_SRCS[_i].count(_o)!=1:
   raise ValueError("M128 edit table I32 anchor",_i,_M128_SRCS[_i].count(_o),_o[:60])
  _M128_SRCS[_i]=_M128_SRCS[_i].replace(_o,_n)
# EB 2: the BF16 end game in 2 token-slice TMA reduce boxes per warpgroup
_L3FS_EB_EDITS=(('#pragma unroll\n  for (int pp = 0; pp < 8; pp++) {\n    const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n    const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n    const uint32_t r0 = m128_pack(D[4 * i0], D[4 * i0 + 1]), r1 = m128_pack(D[4 * i0 + 2], D[4 * i0 + 3]);\n    const uint32_t r2 = m128_pack(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = m128_pack(D[4 * i0 + 6], D[4 * i0 + 7]);\n    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n  }\n  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n  if (PROBE == 1 && tid == 0) st[8] = m128_gt();\n  if (w == 0 && lane == 0) {\n    if (!M128_FE) {\n      uint32_t f = 0;\n      for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(f) : "r"(zflag) : "memory");\n      if (!f) asm volatile("trap;");\n      asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n    }\n    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                 :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");\n    asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n    asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n  }\n', '  // EB (l3-dense-floor-s20 try-16): 2 token-slice boxes per warpgroup, each issued once its rows are in the slab: the\n  // per-SM drain (~40 GB/s) starts after the first slice\'s stmatrix instead of the whole slab\'s\n#pragma unroll\n  for (int e = 0; e < 2; e++) {\n#pragma unroll\n    for (int pp = 4 * e; pp < 4 * e + 4; pp++) {\n      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n      const uint32_t r0 = m128_pack(D[4 * i0], D[4 * i0 + 1]), r1 = m128_pack(D[4 * i0 + 2], D[4 * i0 + 3]);\n      const uint32_t r2 = m128_pack(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = m128_pack(D[4 * i0 + 6], D[4 * i0 + 7]);\n      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n    }\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n    asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n    if (PROBE == 1 && tid == 0 && e == 1) st[8] = m128_gt();\n    if (w == 0 && lane == 0) {\n      if (e == 0) {\n        if (!M128_FE) {\n          uint32_t f = 0;\n          for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(f) : "r"(zflag) : "memory");\n          if (!f) asm volatile("trap;");\n          asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n        }\n      }\n      if (64 * e < p.m)\n        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                     :: "l"((unsigned long long)&to4), "r"(cb + 64 * g), "r"(64 * e), "r"(slab + (uint32_t)(64 * 128 * e)) : "memory");\n      asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n    }\n  }\n  if (w == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n'),
 ('  if (M128_RS) {\n    r = m128_map(&to4, out.data_ptr(), p.N, p.m, 32);\n    if (r) return r;\n  }\n', "  if (M128_RS) {\n    r = m128_map(&to4, out.data_ptr(), p.N, p.m, 32);\n    if (r) return r;\n  }\n  if (!M128_RS) {  // EB (try-16): the end boxes' map, {64, 64}\n    r = m128_map(&to4, out.data_ptr(), p.N, p.m, 64);\n    if (r) return r;\n  }\n"))
for _i in range(len(_M128_SRCS)):
 for _o,_n in _L3FS_EB_EDITS:
  if _M128_SRCS[_i].count(_o)!=1:
   raise ValueError("M128 edit table EB anchor",_i,_M128_SRCS[_i].count(_o),_o[:60])
  _M128_SRCS[_i]=_M128_SRCS[_i].replace(_o,_n)
# HEAD early2 (the s20-routed variant only): stage 0's barrier and loads first, then the other barriers
_L3FS_HD_V=int(_M128_CFG["route"]["qkv_gate"])
_L3FS_HD_EDITS=[('  if (tid == 0) {\n    for (int i = 0; i < WS; i++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(wfull + 8 * i), "r"(1));\n', '  if (tid == 0) {  // early2: stage 0 first (INIT-SPLIT), then the other barriers\n    asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tx) : "memory");\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(wfull), "r"(1));\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(xfull), "r"(1));\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    {\n      uint64_t pw, px;\n      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pw));\n      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(px));\n      m128_expect(wfull, WB);\n      m128_bulk(wring, p.W + ((size_t)nb * p.KC + s0) * WB, WB, wfull, pw);\n      m128_expect(xfull, XB);\n      m128_tile(xring, &tx, s0 * 64, 0, xfull, px);\n    }\n    for (int i = 0; i < WS; i++) {\n      if (i) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(wfull + 8 * i), "r"(1));\n'), ('    for (int i = 0; i < XS; i++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(xfull + 8 * i), "r"(1));\n', '    for (int i = 0; i < XS; i++) {\n      if (i) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(xfull + 8 * i), "r"(1));\n'), ('  if (tid == 320) asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tx) : "memory");\n', '  // early2: the x tensormap prefetch moved to thread 0, first\n'), ('      for (int s = M128_EARLY ? WS : 0, slot = 0, r = M128_EARLY ? 1 : 0; s < KCS; s++) {  // EARLY: thread 0 issued stages 0..WS-1\n', '      for (int s = 1, slot = 1, r = 0; s < KCS; s++) {  // HEAD: stage 0 by thread 0 or pre-landed\n'), ('      for (int s = M128_EARLY ? XS : 0, slot = 0, r = M128_EARLY ? 1 : 0; s < KCS; s++) {\n', '      for (int s = 1, slot = 1, r = 0; s < KCS; s++) {  // HEAD: stage 0 by thread 0 or pre-landed\n')]
for _o,_n in _L3FS_HD_EDITS:
 if _M128_SRCS[_L3FS_HD_V].count(_o)!=1:
  raise ValueError("M128 edit table HEAD anchor",_M128_SRCS[_L3FS_HD_V].count(_o),_o[:60])
 _M128_SRCS[_L3FS_HD_V]=_M128_SRCS[_L3FS_HD_V].replace(_o,_n)
_M128_CPP=("int64_t m128_run(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t,"
 " torch::Tensor, int64_t, double);")
_M128_EXT={}
_M128_OS=(0,8,16,24,4,12,20,28)
_M128_SS=(7,15,23,31,11,19,27,3)
def _m128_build():
 for v in range(len(_M128_SRCS)):
  try:
   _M128_EXT[v]=load_inline("m128_"+_m128_hashlib.sha256(_M128_SRCS[v].encode()).hexdigest()[:16],cpp_sources=_M128_CPP,
    cuda_sources=_M128_SRCS[v],functions=["m128_run"],
    extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a","-O3","-DNDEBUG"],verbose=False)
  except Exception as error:
   _M128_EXT[v]="build failed: %s"%(str(error).splitlines()[-1][:300]if str(error)else type(error).__name__)
def _m128_decode(data,B,esc):
 T,KC=data.shape[:2]
 dev=data.device
 w=data.view(torch.int32).view(T,KC,3,32,4).long()&0xffffffff
 L=torch.stack((w[:,:,0,:,0],w[:,:,0,:,1],w[:,:,0,:,2],w[:,:,0,:,3],w[:,:,1,:,0],
  w[:,:,1,:,1],w[:,:,1,:,2],w[:,:,1,:,3]),2).view(T,KC,4,2,32)
 C=w[:,:,2].permute(0,1,3,2)
 off=(C[...,None]>>torch.tensor(_M128_OS,device=dev))&7
 sgn=(C[...,None]>>torch.tensor(_M128_SS,device=dev))&1
 lob=(L.permute(0,1,2,4,3)[...,None]>>(8*torch.arange(4,device=dev)))&255
 val=(((B+off)|(sgn<<7))<<8)|lob.reshape(T,KC,4,32,8)
 if len(esc):
  t,c,j,l,v,x=esc.t()
  val[t,c,j,l,v]^=x<<8
 return val.int()
def _m128_pack(w,ef=False,base=None):
 N,K=w.shape
 T,KC=N//16,K//64
 fr=w.view(T,2,8,KC,4,2,4,2).permute(0,3,4,2,6,5,1,7).reshape(T,KC,4,32,8)
 b=fr.contiguous().view(torch.int16).int()&0xffff
 h7,sg=(b>>8)&127,b>>15
 B=base if base is not None else int(torch.bincount(h7.flatten(),minlength=128).unfold(0,8,1).sum(1).argmax())
 d=h7-B
 inw=(d>=0)&(d<8)
 if ef:
  sg=torch.where(inw,sg,0)
 C=((torch.where(inw,d,0).long()<<torch.tensor(_M128_OS,device=w.device))
  |(sg.long()<<torch.tensor(_M128_SS,device=w.device))).sum(-1)
 C=torch.where(C>=2**31,C-2**32,C).int()
 lo=((torch.where(inw,b,0)if ef else b)&255).to(torch.uint8)
 p0=lo[:,:,0:2].permute(0,1,3,2,4).reshape(T,KC,32,16)
 p1=lo[:,:,2:4].permute(0,1,3,2,4).reshape(T,KC,32,16)
 p2=C.permute(0,1,3,2).contiguous().view(torch.uint8).view(T,KC,32,16)
 data=torch.stack((p0,p1,p2),2).contiguous()
 ei=(~inw).nonzero()
 esc=torch.cat((ei,(h7[tuple(ei.t())]^B)[:,None].long()),1)
 if not torch.equal(_m128_decode(data,B,esc[:0]if ef else esc),torch.where(inw,b,B<<8)if ef else b):
  return None
 pack=data.reshape(N//128,8,KC,1536).permute(0,2,1,3).contiguous()
 back=_m128_decode(pack.permute(0,2,1,3).reshape(T,KC,3,32,16),B,esc[:0]if ef else esc)
 if ef:
  back=torch.where(inw,back,b)
 back=back.view(T,KC,4,8,4,2,2,2).permute(0,6,3,1,2,5,4,7).reshape(N,K)
 if not torch.equal(back,w.view(torch.int16).int()&0xffff):
  return None
 return pack,B,esc
def _m128_escapes(esc,NB,KC,KS,dev):
 G=KS*NB*8
 if not len(esc):
  return torch.full((G*32*4,),-1,dtype=torch.int32,device=dev),0
 tile,ch,q,ln,v,xr=[t.long()for t in esc.t()]
 s0=torch.arange(KS+1,device=dev,dtype=torch.long)*KC//KS
 ks=torch.searchsorted(s0,ch.contiguous(),right=True)-1
 u=ch-s0[ks]
 ent=(u<<17)|(ln<<12)|((q*4+v//2)<<8)|((v%2)<<7)|xr
 slot=((ks*NB+tile//8)*8+tile%8)*32+ln
 o=torch.argsort(slot*65536+u)
 slot,ent=slot[o],ent[o]
 rank=torch.arange(len(slot),device=dev)-torch.searchsorted(slot,slot)
 mx=int(rank.max())+1
 if mx>4:
  return None,mx
 arr=torch.full((G*32*4,),-1,dtype=torch.long,device=dev)
 arr[slot*4+rank]=torch.where(ent>=2**31,ent-2**32,ent)
 return arr.int().contiguous(),mx
def _m128_eflists(esc,w,NB,KC,KS,cap=96,gcap=8):
 dev=w.device
 nc=KS*NB
 tile,ch,q,ln,v,_=[t.long()for t in esc.t()]
 g,half=ln>>2,(v>>1)&1
 n=16*tile+8*half+g
 kl=16*q+8*(v>>2)+2*(ln&3)+(v&1)
 s0=torch.arange(KS+1,device=dev,dtype=torch.long)*KC//KS
 ks=torch.searchsorted(s0,ch.contiguous(),right=True)-1
 u,c,wg=ch-s0[ks],ks*NB+tile//8,(tile%8)*8+g
 cnt=torch.bincount(c,minlength=nc)
 mx=int(cnt.max())if len(c)else 0
 if mx>cap:
  return None,mx
 base=torch.cumsum(cnt,0)-cnt
 oc=torch.argsort((c<<20)|(u<<8)|kl)
 slot=torch.empty_like(c)
 slot[oc]=torch.arange(len(c),device=dev)-base[c[oc]]
 copy=torch.full((nc*cap,),-1,dtype=torch.long,device=dev)
 copy[c*cap+slot]=(u<<8)|kl
 key=c*64+wg
 oa=torch.argsort(key*128+slot)
 ksr=key[oa]
 rank=torch.arange(len(oa),device=dev)-torch.searchsorted(ksr,ksr)
 gmx=int(rank.max())+1 if len(oa)else 0
 if gmx>gcap:
  return None,gmx
 bits=w[n,64*ch+kl].contiguous().view(torch.int16).long()&0xffff
 apply=torch.full((nc*64*gcap,),-1,dtype=torch.long,device=dev)
 apply[ksr*gcap+rank]=(slot|(half<<7)|(bits<<16))[oa]
 out=torch.cat((copy,apply))
 return torch.where(out>=2**31,out-2**32,out).int().contiguous(),max(mx,gmx)
def _m128_run(p,x,out,prof=None,probe=0):
 return int(_M128_EXT[p["v"]].m128_run(p["pack"],x,out,p["esc"],p["cnt"],p["KS"],p["Tb"],
  p["noprof"]if prof is None else prof,probe,p["osc"]))
def _m128_check(p,w,gen,run=_m128_run):
 n,K=w.shape
 out=torch.empty((128,n),dtype=torch.bfloat16,device=w.device)
 eye=torch.eye(K,dtype=torch.bfloat16,device=w.device)*8.0
 for start in range(0,K,128):
  rc=run(p,eye[start:start+128],out)
  if rc:
   return "launch error %d"%rc
  if not torch.equal(out.float(),w[:,start:start+128].t().float()*8.0):
   return "one-hot mismatch at column %d"%start
 del eye
 worst,tol=0.0,4e-3+1e-3*p["KS"]/2
 for dist in(1.0,30.0):
  x=torch.randn((128,K),generator=gen,device=w.device)
  if dist!=1.0:
   x[:,torch.randperm(K,generator=gen,device=w.device)[:K//100]]*=dist
  x=x.to(torch.bfloat16)
  run(p,x,out)
  ref=x.double()@w.double().t()
  err=float((out.double()-ref).norm()/ref.norm())
  row=float(((out.double()-ref).norm(dim=-1)/ref.norm(dim=-1).clamp(min=1e-30)).max())
  if not(err<=tol and row<=5*tol and bool(torch.isfinite(out).all())):
   return "random rel L2 %.2e row %.2e > %.1e"%(err,row,tol)
  worst=max(worst,err)
 torch.cuda.synchronize(w.device)
 if int(p["cnt"].abs().sum()):
  return "counts not reset"
 return "ok %.2e"%worst
_m128_parent_prepare=prepare
_m128_parent_kernel=kernel_fn
def _m128_packed(w,lop,ef):
 pk=_m128_pack(w,ef)
 osc,wp=1.0,w
 if pk is not None and lop:
  S=(8-pk[1]%8)%8
  wp=(w.float()*float(2**(2*S))).to(torch.bfloat16)
  if torch.equal((wp.float()*float(2.0**(-2*S))).to(torch.bfloat16).view(torch.int16),w.view(torch.int16)):
   pk,osc=_m128_pack(wp,ef,pk[1]+S),float(2.0**(-2*S))
  else:
   pk=None
 return None if pk is None else(pk[0],pk[1],pk[2],osc,wp)
def prepare(weights):
 try:
  sm90=torch.cuda.get_device_capability()==(9,0)
 except Exception:
  sm90=False
 builder=_m128_threading.Thread(target=_m128_build,daemon=True)if sm90 else None
 if builder is not None:
  builder.start()
 state=_m128_parent_prepare(weights)
 if builder is None:
  print("M128: not an sm_90 device; pin routes kept",flush=True)
  return state
 builder.join()
 keys=("WS","XS","KT","EM","EF","RS","EARLY","FE","UR","LOP","WI","EL","AA","PACE","SK","HR","AC")
 for v,c in enumerate(_M128_VARS):
  print("M128 v%d %s%s"%(v," ".join("%s=%s"%(k,c.get(k,0))for k in keys),""if v else " (shipped)"),flush=True)
 gen=torch.Generator(device="cuda").manual_seed(12828)
 routes={}
 for layer in _M128_CFG["KS"]:
  w=weights.get(layer)
  if(w is None or w.dtype!=torch.bfloat16 or not w.is_cuda or not w.is_contiguous()or w.dim()!=2
   or w.shape[0]%128 or w.shape[1]%64):
   print("M128 %s: weight not as expected; pin route kept"%layer,flush=True)
   continue
  n,K=w.shape
  packs,plist={},[]
  for v,c in enumerate(_M128_VARS):
   ext=_M128_EXT.get(v)
   KS=int(c["KS"].get(layer,_M128_CFG["KS"][layer]))
   if ext is None or isinstance(ext,str):
    print("M128 %s v%d: %s; not routed"%(layer,v,ext if ext else "no build"),flush=True)
    plist.append(None)
    continue
   if K//64<2*int(c.get("KT",1))*KS:
    print("M128 %s v%d: K too short for KS %d"%(layer,v,KS),flush=True)
    plist.append(None)
    continue
   key=(bool(c.get("LOP")),bool(c.get("EF")))
   if key not in packs:
    packs[key]=_m128_packed(w,*key)
   if packs[key]is None:
    print("M128 %s v%d: pack not exact; not routed"%(layer,v),flush=True)
    plist.append(None)
    continue
   pack,B,esc,osc,wp=packs[key]
   if c.get("RP"):
    pack=_m128_rp_image(pack,KS,int(c["SK"]))
   if c.get("EF"):
    lists,mx=_m128_eflists(esc,wp,n//128,K//64,KS)
   else:
    lists,mx=_m128_escapes(esc,n//128,K//64,KS,w.device)
   if lists is None:
    print("M128 %s v%d: escape list overflow (max %d); not routed"%(layer,v,mx),flush=True)
    plist.append(None)
    continue
   p={"pack":pack,"Tb":B*0x01010101,"esc":lists,"KS":KS,"n":n,"K":K,"osc":osc,"v":v,
    "noprof":torch.empty(0,dtype=torch.int64,device=w.device),
    "cnt":torch.zeros(2*(n//128),dtype=torch.int32,device=w.device)}
   msg=_m128_check(p,w,gen)
   print("M128 %s v%d KS=%d B=%d escapes=%d list-max=%d check %s"%(layer,v,KS,B,len(esc),mx,msg),flush=True)
   plist.append(p if msg.startswith("ok")else None)
  del packs
  torch.cuda.empty_cache()
  rv=int(_M128_CFG.get("route",{}).get(layer,0))
  if rv in _M128_SK_ROUTES and(rv>=len(plist)or plist[rv]is None):
   label,pin_rv=_M128_SK_ROUTES[rv]
   print("OKC FALLBACK %s M128 %s SK variant v%d not routed; the pin's v%d runs"%(label,layer,rv,pin_rv),flush=True)
   _M128_CFG["route"][layer]=rv=pin_rv
  if rv<len(plist)and plist[rv]is not None:
   routes[layer]=plist
   if rv:
    print("M128 %s routed to v%d"%(layer,rv),flush=True)
 state["_m128"]=routes
 return state
def kernel_fn(data,state):
 x,cfg=data["x"],data["config"]
 plist=state.get("_m128",{}).get(cfg["layer"])if cfg["m"]==128 else None
 p=plist[int(_M128_CFG.get("route",{}).get(cfg["layer"],0))]if plist else None
 if(p is not None and cfg["n"]==p["n"]and cfg["k"]==p["K"]and x.dim()==2 and tuple(x.shape)==(128,p["K"])
  and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
  out=torch.empty((128,p["n"]),dtype=torch.bfloat16,device=x.device)
  rc=_m128_run(p,x,out)
  if rc:
   raise RuntimeError("M128 launch failed: rc %d"%rc)
  return out
 return _m128_parent_kernel(data,state)
# ---- S23O: s23 (unpooler m = 128) on the M128 12-bit register-A kernel with the CL epilogue (WL 1, TW 1, DK: the
# pair K split at run time) ----
# Each warpgroup adds its BF16 partial with a TMA reduce-add into an out the kernel zeroes itself (no memset node, no
# cluster). Every other (layer, m) cell keeps the route the sections above chose.
import hashlib as _s23o_hashlib,threading as _s23o_threading
_S23O_TMPL = M128_FAMILY_CUDA.source({'m128*': 's23o', 'M128*': 'S23O'},
 r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define S23O_PROBE @@PROBE@@
#define S23O_EM @@EM@@  // 1: per-warp mask of the stages that carry an escape (no vote on the other stages)
// 1: escape-free loop: escapes are packed as 2^(2B-127) (offset 0, sign 0, low byte 0), so the loop has no patch at all;
// each escape's x column times (W - 2^(2B-127)) is added to the accumulators after the last wgmma (two FMAs, the
// decoded value first, so a one-hot row stays exact). Warp 11 copies each escape's x column out of the x slot of its stage into a gather area while the loop runs
// (it is the 9th arrival on the x-empty barriers, from stage 0: warp 10 alone zeroes out), so the x column costs no global traffic.
#define S23O_EF @@EF@@
#define S23O_XGMAX 96  // escapes per CTA the gather area holds (host falls back to the pin route above it)
// stages per wgmma commit group (1: 4 wgmma per group; 2: 8, two x slots per group, so XS >= 4 and 2 x KT live slots)
#define S23O_KT @@KT@@
// 1: each warpgroup's reduce-add as four 32-token boxes, the first at token chunk ks % 4 (the KS CTAs of a column block
// start on different lines instead of all adding into the same lines in the same order)
#define S23O_RS @@RS@@
// 1: thread 0 issues the first ring's W and x loads right after the barrier init (before the CTA barrier); the math
// warps' escape cursor is still loaded at entry (ahead of the ring's burst: loaded after it, it waited ~2.8 us)
// but first used after the CTA barrier, so no warp waits for it before the ring is issued
#define S23O_EARLY @@EARLY@@
// 1: the reduce issuer (warp 0 lane 0 of each warpgroup) acquires the zero flag and runs its fence.proxy.async.global
// before wait_group 0, under the last group's wgmmas, instead of after the slab (same acquire -> fence -> issue order)
#define S23O_FE @@FE@@
// 1 (KT 1, WS == XS): the loop body is 2 x WS stages, so every ring slot, phase bit, descriptor and A buffer is a
// compile-time constant (no stage % WS, stage / WS per stage)
#define S23O_UR @@UR@@
// 1: the pack holds 2^(2S) x W with S making the window base B a multiple of 8, so the hi bytes decode with one LOP3,
// (C & 0x87878787) | B, instead of an AND and an ADD; the FP32 accumulators are scaled by 2^(-2S) before the store
// (a power of two: exact)
#define S23O_LOP @@LOP@@
// 1: the reduce-adds are issued by warp 10 (the zero-count poller: it already holds the gpu-scope acquire and the
// fence.proxy.async.global): the math warps write their slabs, fence, arrive on named barrier 5 and exit; warp 10
// waits on it and issues both warpgroups' reduce-adds. The out tensormaps are prefetched at entry
#define S23O_WI @@WI@@
// 1 (KS 2, m 128): the two K halves of a column block run as a (1, 2) cluster. After its last wgmma each CTA pushes the
// peer's 64-token half of its partial by st.async into the peer's receive buffer (complete_tx on the peer's receive
// barrier), adds the peer's half into its own, and stores its own 64 tokens with plain 16-byte stores: no zeroing, no
// counters, no TMA reduce-add. CLB 1: the pushed half travels as BF16 packets (16 KB per CTA, not 32 KB).
#define S23O_CL @@CL@@
#define S23O_CLB @@CLB@@
#define S23O_WL @@WL@@  // 1: the W image in stage order [stage][KS][NB] (12 KB blocks)
#define S23O_TW @@TW@@  // 1: per-warpgroup tail (own receive barrier, slab in a drained W slot)
#define S23O_DK @@DK@@
// 1: the escape cursor (loaded at entry) is first used only after stage 0's codes are in registers, so its DRAM
// latency hides under stage 0's (the compiler otherwise consumed it before the stage-0 wait: head 1.79 vs 1.54 us)
#define S23O_EL @@EL@@

// S23O: out[m, N] = x[m, K] @ W[N, K]^T at m <= 128 (qkv_gate / pooler / unpooler, m = 128).
// CTA = 128 W rows x all m tokens x K/KS on a one-wave (N/128, KS) grid, 384 threads:
//   warps 0-7   math: warpgroup g = W rows 64g..64g+63, warp = 16-row tile; per k64 stage each lane loads 48 B of
//               12-bit codes, decodes them to 16 bf16x2 A registers and issues 4 wgmma m64n128k16 (A registers,
//               B = the x tile in shared memory, 128-byte swizzle)
//   warp 8      W lane: one 12,288 B bulk copy per stage (the block's k64 chunk of codes), L2 evict_first
//   warp 9      x lane: one 2D TMA tile [128 tokens][64 k] (16 KB) per stage, L2 evict_last
//   warps 10-11 zero this CTA's 1/KS token slice of out[:, block columns], then a release count per row block
// Two rings: WS W slots (12 KB) and XS x slots (16 KB), each slot with its own full barrier (the lane's expect_tx) and
// empty barrier; a W slot is released right after its codes are in registers, an x slot once wait_group 1 retires
// its wgmmas. A W slot is refilled one DRAM latency before its use, so WS sets how many stages of W are in flight.
// Epilogue: FP32 -> BF16, stmatrix.trans into a swizzled slab over the drained x ring, one TMA reduce-add (bf16) per
// warpgroup into out, after the row block's count reached KS (every slice zeroed).
// Codec (lossless, prepared on the host): per value the low byte raw, the top-7 exponent bits as a 3-bit offset from
// the table base B, the sign; values outside B..B+7 decode with offset 0 and are patched by an XOR from the thread's
// own stage-sorted escape list (4 entries per thread).
struct alignas(64) S23OTmap { unsigned long long v[16]; };
struct S23OP {
  const uint8_t* W;      // [NB][KC][8 tiles][1536]
  const uint32_t* esc;   // [KS][NB][8 warps][32 lanes][4] entries (stage << 17 | lane << 12 | reg << 8 | half << 7 | xor7)
  __nv_bfloat16* out;    // [m][N]
  int* cnt;              // [2][NB] zero / poll counts, zero between launches
  int m, N, KC, NB;
  uint32_t Tb;           // B in every byte
  float osc;             // LOP: 2^(-2S), the output scale of the scaled pack
  unsigned long long* prof;  // PROBE: globaltimer stamps [CTA][16]
  const int* ec;    // EF: [KS * NB][XGMAX] copy list per CTA, stage-sorted: stage << 8 | k within the stage (gather slot
                    // = rank), -1 padded
  const int* ea;    // EF: [KS * NB][8 warps][8 row groups][8] apply entries: gather slot | half << 7 | W's bf16 bits << 16,
                    // -1 padded (fixed strides: both lists load at entry with no dependent load)
};

__device__ __forceinline__ void s23o_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nS23O_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra S23O_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
// CL receive: bounded (a broken pairing traps in seconds instead of holding the box), cluster-scope acquire of the
// peer's st.async bytes
__device__ __forceinline__ void s23o_wait_bounded(uint32_t b, uint32_t ph) {
  uint32_t ok = 0;
  for (int it = 0; it < (1 << 22) && !ok; it++)
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(ph) : "memory");
  if (!ok) asm volatile("trap;");
}
// DK: the pair's stage count for this rank, once rank 0 decided (local arrive on rank 0, st.async on rank 1)
__device__ __forceinline__ int s23o_dk_kcs(uint32_t bar, uint32_t w) {
  s23o_wait_bounded(bar, 0u);
  int k;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(k) : "r"(w) : "memory");
  return k;
}
''',
 'arrive',
 r'''// relaxed arrive: the slots are only read by the consumers (LDS, wgmma retired by wait_group), so no release order
''',
 'arrive_relaxed',
 'expect',
 'bulk',
 'tile',
 'lds',
 'prmt',
 r'''// hi bytes of the 32 values of one stage: H[2i] = values 0-3 of step i, H[2i+1] = values 4-7 (code word rotated by 4)
''',
 'hb',
 'hi',
 r'''template <typename F, int... I>
''',
 'unroll',
 r'''// A register r = H[r >> 1] bytes (r & 1) * 2, +1 interleaved with the low bytes
''',
 'join',
 r'''// one escape: XOR its 7 bits into hi byte (reg & 1) * 2 + half of H[reg >> 1]; asm so the 8 selects stay a branch
// target (not if-converted into every stage)
''',
 'xor',
 r'''// the thread's escapes of stage s (warp-uniform loop: the wgmma.fence then waits for no single walker)
''',
 'patch',
 'desc',
 'keep',
 r'''template <int N>
''',
 'keep_2',
 'pack',
 'mma',
 r'''template <int WS, int XS>
struct S23OC {
  static constexpr int XB = 16384, WB = 12288, XG = S23O_EF ? S23O_XGMAX * 256 : 0;
  static constexpr int RB = S23O_CL ? (S23O_CLB ? 16384 : 32768) : 0;  // CL: the peer's half, [q][256 threads][16 B]
  static constexpr int SMEM = 1024 + XS * XB + WS * WB + XG + RB + 16 * (WS + XS) + 16 + 16 + 32 * S23O_TW + 16 * S23O_DK;
};

// PROBE (measurement instances, wrong output except 1): 1 globaltimer stamps per CTA: [0] entry, [1] stage 0 in (math
// warp 0), [2] last wgmma retired, [3] reduce-add read done, [4] W lane issued its last chunk, [5] zero flag published,
// [6] KCS, [7] both warpgroups retired (epilogue start), [8] slab written, [9] reduce-add issued, [10] reduce-add
// complete (writes done; PROBE 1 only waits for it), [11] / [12] clock64 beside [1] / [2] (the loop's SM clock); 2 x
// loaded for the first XS stages only (W stream alone); 3 W loaded for the first WS stages only (x stream
// alone); 4 no wgmma (delivery + decode); 5 empty (returns after the barrier init); 6 no escape patch; 7 both W and x
// loaded for the first ring's worth only (decode + escape + wgmma on resident data: the consumer's own pace); 8 as 7
// with no decode after the first two groups (wgmma issue alone on resident data); 9 the full kernel plus 16 independent
// ALU adds per stage per math warp (does an issued ALU instruction cost tensor time?)
template <int WS, int XS, int PROBE>
''',
 'kernel',
 r'''#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(XS >= 2 && WS >= 2, "the epilogue slabs need two x slots");
  static_assert(XS >= 2 * S23O_KT, "a group's KT x slots stay live until the next group's wait_group 1");
  static_assert(!(S23O_WI && S23O_FE), "WI moves the issue (and its fence) to warp 10");
  static_assert(!(S23O_CL && (S23O_EF || S23O_WI || S23O_FE || S23O_RS)), "CL has its own epilogue (no reduce-add, no warp 10/11 work)");
  constexpr int XB = S23OC<WS, XS>::XB, WB = S23OC<WS, XS>::WB;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + XS * XB, xg = wring + WS * WB, rbuf = xg + S23OC<WS, XS>::XG;
  const uint32_t bars = rbuf + S23OC<WS, XS>::RB;
  const uint32_t wfull = bars, wempty = bars + 8 * WS, xfull = bars + 16 * WS, xempty = xfull + 8 * XS, zflag = xfull + 16 * XS;
  const uint32_t rbar = zflag + 16;  // CL: the peer's half has landed (count 1 + RB transaction bytes)
  const uint32_t kcsbar = zflag + 24, kcsw = zflag + 32, progw = zflag + 36;  // DK: split barrier, count, progress
  const uint32_t xgbar = zflag + 8;  // EF: the gather is complete (count 1)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y, KS = gridDim.y, cb = nb * 128;
  const int s0 = (int)((long long)ks * p.KC / KS);
  int KCS = S23O_DK ? p.KC / 2 - 2 : (int)((long long)(ks + 1) * p.KC / KS) - s0;  // DK: the blind part first
  unsigned long long* const st = PROBE == 1 ? p.prof + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 16 : nullptr;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  const uint4* const ep = (const uint4*)(p.esc + ((size_t)((ks * p.NB + nb) * 8 + warp) * 32 + lane) * 4);
  if (!S23O_EF && warp < 8) E = *ep;  // 16 B per thread, issued before the producers start the W stream
  uint32_t hs = (S23O_EARLY || S23O_EL) ? 0u : E.x >> 17;
  uint32_t hn = (S23O_EARLY || S23O_EL) ? 0u : __reduce_min_sync(0xffffffffu, hs);  // UN: the warp's next escape stage
  int e4[S23O_EF ? S23O_XGMAX / 32 : 1];  // EF warp 11: the CTA's copy list, entry i in lane i % 32 (read by shfl)
  int4 ea0 = make_int4(-1, -1, -1, -1), ea1 = ea0;  // EF math threads: their row group's apply entries
  if (tid == 0) {
    for (int i = 0; i < WS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wfull + 8 * i), "r"(1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(8));
    }
    for (int i = 0; i < XS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xfull + 8 * i), "r"(1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(S23O_EF ? 9 : 8));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    if (S23O_CL) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(rbar), "r"(1));
    if (S23O_TW) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(zflag + 48), "r"(1));  // TW: g 1
    if (S23O_DK) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(kcsbar), "r"(1));
      asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(progw) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (S23O_TW) s23o_expect(zflag + 48, S23OC<WS, XS>::RB / 2);  // TW: warpgroup 1's 8 KB
    if (S23O_CL) s23o_expect(rbar, S23OC<WS, XS>::RB / (S23O_TW ? 2 : 1));  // the one arrival; the peer's st.async bytes complete the phase
    if (S23O_DK && ks == 1) s23o_expect(kcsbar, 4);  // rank 1: rank 0's st.async of the count completes it
  }
  if (tid == 320) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  // CL: the one cluster barrier phase of the kernel: every thread arrives here (after the barrier inits), the math
  // threads wait just before their first push
  if (S23O_CL) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory");
  if (warp >= 8) {  // ---------------- producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8 && lane == 0) {
      const uint8_t* src = S23O_WL ? p.W + ((size_t)ks * p.NB + nb) * WB
                         : S23O_DK ? p.W + (size_t)(nb * 2 + ks) * (p.KC / 2 + 2) * WB : p.W + ((size_t)nb * p.KC + s0) * WB;
      const size_t wst = S23O_WL ? (size_t)KS * p.NB * WB : (size_t)WB;  // bytes between a CTA's stages
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      int kc = KCS;
      bool got = !S23O_DK;
      for (int s = S23O_EARLY ? WS : 0, slot = 0, r = S23O_EARLY ? 1 : 0;; s++) {  // EARLY: thread 0 issued stages 0..WS-1
        if (s >= kc) {  // DK: past the blind part, the pair's count
          if (got) break;
          kc = s23o_dk_kcs(kcsbar, kcsw); got = true;
          if (s >= kc) break;
        }
        if (s >= WS) s23o_wait(wempty + 8 * slot, (r & 1) ^ 1);
        s23o_expect(wfull + 8 * slot, WB);
        s23o_bulk(wring + slot * WB, src + (size_t)s * wst, WB, wfull + 8 * slot, pol);
        if (++slot == WS) { slot = 0; r++; }
      }
    } else if (warp == 9 && lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      int kc = KCS;
      bool got = !S23O_DK;
      for (int s = S23O_EARLY ? XS : 0, slot = 0, r = S23O_EARLY ? 1 : 0;; s++) {
        if (s >= kc) {
          if (got) break;
          kc = s23o_dk_kcs(kcsbar, kcsw); got = true;
          if (s >= kc) break;
        }
        if (s >= XS) s23o_wait(xempty + 8 * slot, (r & 1) ^ 1);
        s23o_expect(xfull + 8 * slot, XB);
        s23o_tile(xring + slot * XB, &tx, (S23O_DK ? (ks ? p.KC - 1 - s : s) : s0 + s) * 64, 0, xfull + 8 * slot, pol);
        if (++slot == XS) { slot = 0; r++; }
      }
    } else if (S23O_DK && warp == 10 && lane == 0 && ks == 0) {
      // DK: once this CTA's math warps reach stage a, rank 1's progress s1 sets k with equal stages left on both
      // ranks: k - a = (KC - k) - s1; k in [KC/2 - 2, KC/2 + 2]; the math warps never wait for this
      const int a = p.KC / 2 - 12;
      uint32_t v = 0;
      for (int it = 0; it < (1 << 24); it++) {
        asm volatile("ld.volatile.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(progw) : "memory");
        if ((int)v >= a) break;
        __nanosleep(256);
      }
      asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");  // rank 1's words are initialised
      uint32_t pw, kw, kb, s1;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(pw) : "r"(progw), "r"(1u));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(kw) : "r"(kcsw), "r"(1u));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(kb) : "r"(kcsbar), "r"(1u));
      asm volatile("ld.relaxed.cluster.shared::cluster.u32 %0, [%1];\n" : "=r"(s1) : "r"(pw) : "memory");
      int k = (p.KC + a - (int)s1 + 1) >> 1;
      k = min(max(k, p.KC / 2 - 2), p.KC / 2 + 2);
      asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(kcsw), "r"(k) : "memory");
      s23o_arrive(kcsbar);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];\n"
                   :: "r"(kw), "r"((uint32_t)(p.KC - k)), "r"(kb) : "memory");
    }
    return;
  }
  // ---------------- math warpgroups
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = s23o_desc(xring);
  float D[64];  // never zero-filled: scale-d 0 on the CTA's first k16
  constexpr int KT = S23O_KT, NA = 16 * KT;
  uint32_t A0[NA], A1[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) A0[i] = A1[i] = 0u;
  uint4 Q[3 * KT];  // the next group's codes, 3 x 16 B per stage
#pragma unroll
  for (int i = 0; i < 3 * KT; i++) Q[i] = make_uint4(0, 0, 0, 0);
  auto load = [&](int s, uint4* q) {  // full wait, the warp's 48 B per lane of stage s, the W slot released
    const int slot = s % WS;
    s23o_wait(wfull + 8 * slot, (s / WS) & 1);
    const uint32_t a = wl + slot * WB;
    q[0] = s23o_lds(a); q[1] = s23o_lds(a + 512); q[2] = s23o_lds(a + 1024);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // class-2 fence
    __syncwarp();
    if (lane == 0) s23o_arrive(wempty + 8 * slot);
  };
  auto release_x = [&](int s) {
    __syncwarp();
    if (lane == 0) s23o_arrive_relaxed(xempty + 8 * (s % XS));
  };
  uint32_t dk[PROBE == 9 ? 16 : 1];
#pragma unroll
  for (int i = 0; i < (PROBE == 9 ? 16 : 1); i++) dk[i] = i;
  auto decode = [&](int s, const uint4* q, uint32_t* A) {
    if (PROBE == 8 && s >= 2 * KT) return;  // wgmma alone: both A buffers keep their first decode
    uint32_t H[8];
    s23o_hi(q[2], Tb, H);
    if (PROBE != 6) s23o_patch(H, s, E, hs, hn);
    s23o_join(q[0], q[1], H, A);
  };
  // n (compile-time) stages from s as one commit group: 4n wgmma
  auto mma = [&](int s, auto nc, uint32_t* A) {
    constexpr int n = decltype(nc)::value;
#pragma unroll
    for (int j = 0; j < n; j++) s23o_wait(xfull + 8 * ((s + j) % XS), ((s + j) / XS) & 1);
    s23o_keep(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < n; j++) {
      const uint64_t d = xd0 + (uint64_t)((((s + j) % XS) * XB) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) s23o_mma(D, A + 16 * j + 4 * q, d + 2 * q, ((s + j) | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    s23o_keep(D);
  };
  // group of n stages from s: decode (into the buffer whose wgmmas retired), issue, load the next group's codes,
  // wait_group 1 (the previous group retires), release the previous group's KT x slots
  uint32_t sink = 0;
  auto group = [&](int s, auto nc, uint32_t (&A)[NA], uint32_t (&Ap)[NA]) {
    constexpr int n = decltype(nc)::value;
#pragma unroll
    for (int j = 0; j < n; j++) decode(s + j, Q + 3 * j, A + 16 * j);
    mma(s, nc, A);
#pragma unroll
    for (int j = 0; j < KT; j++)
      if (s + KT + j < KCS) load(s + KT + j, Q + 3 * j);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    s23o_keep(Ap);
    if (s > 0) {
#pragma unroll
      for (int j = 0; j < KT; j++) release_x(s - KT + j);
    }
  };
  using Full = std::integral_constant<int, KT>;
  using One = std::integral_constant<int, 1>;
#pragma unroll
  for (int j = 0; j < KT; j++) load(j, Q + 3 * j);  // KCS >= 2 KT (host check)
  if (S23O_EL && !S23O_EF) {  // the cursor's first use, after stage 0's codes arrived
    asm volatile("" : "+r"(E.x), "+r"(E.y), "+r"(E.z), "+r"(E.w));
    hs = E.x >> 17;
    hn = __reduce_min_sync(0xffffffffu, hs);  // UN
  }
  static_assert(S23O_KT == 1 && WS == XS, "UR: KT 1 and one ring size");
  // stage s = 2 WS q + i: slot i % WS, phase (i / WS) & 1, A buffer i & 1, all compile-time
  auto ustage = [&](int s, auto ic, uint32_t (&A)[NA], uint32_t (&Ap)[NA]) {
    constexpr int i = decltype(ic)::value, slot = i % WS, ph = (i / WS) & 1;
    constexpr int ns = (i + 1) % WS, nph = ((i + 1) / WS) & 1, ps = (i + WS - 1) % WS;
    if (S23O_DK && tid == 0) asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(progw), "r"(s));  // DK: progress
    decode(s, Q, A);
    s23o_wait(xfull + 8 * slot, ph);
    s23o_keep(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++) s23o_mma(D, A + 4 * q, d + 2 * q, (s | q) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    s23o_keep(D);
    if (s + 1 < KCS) {
      s23o_wait(wfull + 8 * ns, nph);
      const uint32_t a = wl + ns * WB;
      Q[0] = s23o_lds(a); Q[1] = s23o_lds(a + 512); Q[2] = s23o_lds(a + 1024);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // class-2 fence
      __syncwarp();
      if (lane == 0) s23o_arrive(wempty + 8 * ns);
    }
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    s23o_keep(Ap);
    if (s > 0) {
      __syncwarp();
      if (lane == 0) s23o_arrive_relaxed(xempty + 8 * ps);
    }
  };
  // full rounds without a per-stage guard (a guard lets a stage be skipped while the next runs, so the A buffers need
  // copies inside the wgmma pipeline: ptxas C7513 serialized every wgmma in that form), then the remainder as the
  // generic pair loop (runtime slots)
  int sb = 0;
#pragma unroll 1
  for (; sb + 2 * WS <= KCS; sb += 2 * WS)
    s23o_unroll([&](auto ic) {
      constexpr int i = decltype(ic)::value;
      if constexpr ((i & 1) != 0) ustage(sb + i, ic, A1, A0);
      else ustage(sb + i, ic, A0, A1);
    }, std::make_integer_sequence<int, 2 * WS>{});
  if (S23O_DK) {  // the pair's count; stage sb's codes were not loaded by the last UR stage (KCS was the blind part)
    KCS = s23o_dk_kcs(kcsbar, kcsw);
    if (sb < KCS) load(sb, Q);
  }
  int s = sb;
#pragma unroll 1
  for (; s + 1 < KCS; s += 2) { group(s, Full{}, A0, A1); group(s + 1, Full{}, A1, A0); }
  if (s < KCS) group(s, Full{}, A0, A1);
  const int sl = KCS - 1;
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  s23o_keep(D);
  s23o_keep(A0); s23o_keep(A1);
  for (int j = sl; j < KCS; j++) release_x(j);
  if (S23O_LOP) {
    const float osc = p.osc;
#pragma unroll
    for (int i = 0; i < 64; i++) D[i] *= osc;
  }
  // ---------------- CL epilogue: rank r keeps tokens 64r..64r+63 (accumulators D[32r .. 32r+31]: n8 blocks 8r..8r+7)
  // the receive buffer / barrier addresses are rebuilt here from xring (live for the slabs anyway) behind an opaque asm,
  // so no extra address stays live across the loop (that cost 2 uniform-register copies per HGMMA in the first build)
  uint32_t xr2 = xring;
  asm volatile("" : "+r"(xr2));
  const uint32_t rbuf_e = xr2 + (uint32_t)(XS * XB + WS * WB + S23OC<WS, XS>::XG);
  const uint32_t rbar_e0 = rbuf_e + (uint32_t)(S23OC<WS, XS>::RB + 16 * (WS + XS) + 16);
  const uint32_t rbar_e = S23O_TW && g ? rbar_e0 + 32u : rbar_e0;  // TW: this warpgroup's receive barrier
  static_assert(!S23O_TW || S23O_CLB, "TW pushes BF16 packets");
  uint32_t crank, rbuf_p, rbar_p;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbuf_p) : "r"(rbuf_e), "r"(crank ^ 1u));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbar_p) : "r"(rbar_e), "r"(crank ^ 1u));
  asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");  // the peer's receive barrier is initialised
  const uint32_t mt = (uint32_t)tid;  // math thread 0..255: the peer's thread mt holds the same rows and tokens
  auto cl = [&](auto oc) {
    constexpr int own = decltype(oc)::value, oth = 1 - own;
    // push: 16 B per lane per instruction at [q][thread], so each instruction writes 512 contiguous bytes per warp
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int b = 32 * oth + 8 * q;
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                   :: "r"(rbuf_p + (S23O_TW ? ((uint32_t)(4 * g + q) * 128u + (mt & 127u)) * 16u : (q * 256u + mt) * 16u)), "r"(s23o_pack(D[b], D[b + 1])), "r"(s23o_pack(D[b + 2], D[b + 3])),
                      "r"(s23o_pack(D[b + 4], D[b + 5])), "r"(s23o_pack(D[b + 6], D[b + 7])), "r"(rbar_p) : "memory");
    }
    s23o_wait_bounded(rbar_e, 0u);
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 r = s23o_lds(rbuf_e + (S23O_TW ? ((uint32_t)(4 * g + q) * 128u + (mt & 127u)) * 16u : (q * 256u + mt) * 16u));
      const int b = 32 * own + 8 * q;
      D[b] += __uint_as_float(r.x << 16); D[b + 1] += __uint_as_float(r.x & 0xffff0000u);
      D[b + 2] += __uint_as_float(r.y << 16); D[b + 3] += __uint_as_float(r.y & 0xffff0000u);
      D[b + 4] += __uint_as_float(r.z << 16); D[b + 5] += __uint_as_float(r.z & 0xffff0000u);
      D[b + 6] += __uint_as_float(r.w << 16); D[b + 7] += __uint_as_float(r.w & 0xffff0000u);
    }
    // TW: the slab in W slot (KCS + g) % WS; its last stage KCS - WS + g was read by all 8 warps once that stage's
    // wempty phase completed, and no TMA writes the slot again (addresses rebuilt from xr2, as rbuf_e)
    const int tws = (KCS + g) % WS;
    const uint32_t wring_e = xr2 + (uint32_t)(XS * XB);
    s23o_wait(wring_e + (uint32_t)(WS * WB + S23OC<WS, XS>::XG + S23OC<WS, XS>::RB + 8 * WS + 8 * tws),
              (uint32_t)(((KCS - WS + g) / WS) & 1));
    const uint32_t slab = wring_e + (uint32_t)(tws * WB);  // [64 own tokens][64 rows] bf16, 128-byte swizzle
    const int j = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int pp = 4 * own; pp < 4 * own + 4; pp++) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr - 64 * own;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = s23o_pack(D[4 * i0], D[4 * i0 + 1]), r1 = s23o_pack(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = s23o_pack(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = s23o_pack(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    const int t = tid & 127;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // 8 lanes cover one token's 128 contiguous bytes of out
      const int c = t + 128 * i, lt = c >> 3, c16 = c & 7;
      const uint4 v = s23o_lds(slab + lt * 128 + ((c16 ^ (lt & 7)) << 4));
      __nv_bfloat16* d = p.out + (size_t)(64 * own + lt) * p.N + cb + 64 * g + c16 * 8;
      asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "l"(d), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
  };
  if (crank == 0) cl(std::integral_constant<int, 0>{});
  else cl(std::integral_constant<int, 1>{});
#endif  // S23O_CL
}

''',
 'M128Enc',
 r'''static_assert(sizeof(CUtensorMap) == sizeof(S23OTmap), "CUtensorMap size");
// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128-byte swizzle
''',
 'map',
 r'''template <int WS, int XS, int PROBE>
static int s23o_go(S23OP& p, torch::Tensor x, torch::Tensor out, int KS, bool query = false) {
  using C = S23OC<WS, XS>;
  auto k = s23o_kernel<WS, XS, PROBE>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    attr = true;
  }
  S23OTmap tx, to, to4 = {};
  int r = s23o_map(&tx, x.data_ptr(), x.size(1), p.m, 128);
  if (r) return r;
  r = s23o_map(&to, out.data_ptr(), p.N, p.m, 128);
  if (r) return r;
  if (S23O_RS) {
    r = s23o_map(&to4, out.data_ptr(), p.N, p.m, 32);
    if (r) return r;
  }
  if (KS != 2 || p.m != 128) return -15;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x = 1; la[0].val.clusterDim.y = 2; la[0].val.clusterDim.z = 1;
  cfg.gridDim = dim3(p.NB, 2); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream(); cfg.attrs = la; cfg.numAttrs = 1;
  if (query) {  // co-resident (1, 2) clusters at this smem: the route needs NB of them (one wave)
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) { cudaGetLastError(); return -16; }
    return n;
  }
  const cudaError_t le = cudaLaunchKernelEx(&cfg, k, p, tx, to, to4);
  if (le != cudaSuccess) { cudaGetLastError(); return (int)le; }
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t s23o_run(torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor cnt, int64_t KS, int64_t Tb,
                 torch::Tensor prof, int64_t probe, double osc) {
  if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
  if (x.size(0) < 1 || x.size(0) > 128 || x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128) return -11;
  if (KS < 1 || KS > 64 || W.size(1) / KS < 2 * S23O_KT || cnt.numel() < 2 * W.size(0)) return -12;
  S23OP p = {};
  if (esc.numel() < KS * W.size(0) * 8 * 32 * 4) return -12;
  p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
  p.m = (int)x.size(0); p.N = (int)out.size(1); p.KC = S23O_DK ? (int)(x.size(1) / 64) : (int)W.size(1); p.NB = (int)W.size(0);
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  p.osc = (float)osc;
  // 98: the number of co-resident CTA clusters the shipped instance gets (no launch); CL needs NB
  if (probe == 98) return s23o_go<@@WS@@, @@XS@@, 0>(p, x, out, (int)KS, true);
  if (probe) return -14;
  return s23o_go<@@WS@@, @@XS@@, 0>(p, x, out, (int)KS);
}
''')
_S23O_CFG={'WS':5,'XS':5,'KS':{'unpooler':2},'probe':0,'EM':0,'EF':0,'KT':1,'RS':0,'EARLY':0,'FE':0,'UR':1,'LOP':1,'WI':0,'EL':1,'CL':1,'CLB':1,'WL':1,'TW':1,'DK':0,'variants':[]}
def _s23o_source(c,t):
 t=t.replace("@@WL@@",str(int(c.get("WL",0)))).replace("@@TW@@",str(int(c.get("TW",0))))
 for key in("WS","XS","KT"):
  t=t.replace("@@%s@@"%key,str(int(c.get(key,1))))
 for key in("probe","EM","EF","RS","EARLY","FE","UR","LOP","WI","EL","CL","CLB","DK"):
  t=t.replace("@@%s@@"%key.upper(),"1"if c.get(key)else "0")
 return t
_S23O_VARS=[{k:v for k,v in _S23O_CFG.items()if k!="variants"}]
_S23O_VARS+=[dict(_S23O_VARS[0],**ov)for ov in _S23O_CFG.get("variants",[])]
_S23O_SRCS=[_s23o_source(c,_S23O_TMPL)for c in _S23O_VARS]
# I32 on S23O (as the M128 variants above): 32-bit K-slice bounds, host check KC (KS + 1) < 2^31
_L3FS_I32_S23O_EDITS=(("  const int s0 = (int)((long long)ks * p.KC / KS);\n","  const int s0 = (int)((unsigned)(ks * p.KC) / (unsigned)KS);  // I32\n"),
 ("  int KCS = S23O_DK ? p.KC / 2 - 2 : (int)((long long)(ks + 1) * p.KC / KS) - s0;",
  "  int KCS = S23O_DK ? p.KC / 2 - 2 : (int)((unsigned)((ks + 1) * p.KC) / (unsigned)KS) - s0;  // I32;"),
 ("  // 98: the number of co-resident CTA clusters","  if ((int64_t)p.KC * (KS + 1) >= (1LL << 31)) return -12;  // I32\n  // 98: the number of co-resident CTA clusters"),)
for _i in range(len(_S23O_SRCS)):
 for _o,_n in _L3FS_I32_S23O_EDITS:
  if _S23O_SRCS[_i].count(_o)!=1:
   raise ValueError("M128 edit table I32 S23O anchor",_i,_S23O_SRCS[_i].count(_o),_o[:60])
  _S23O_SRCS[_i]=_S23O_SRCS[_i].replace(_o,_n)
# S23O HEAD early1: thread 0 issues stage 0's W chunk and x box right after the barrier init
_L3FS_S23HD_EDITS=[('    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    if (S23O_TW) s23o_expect(zflag + 48', '    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    {  // S23O early1: stage 0\'s W chunk and x box issued by thread 0 right after the barrier init\n      uint64_t pw, px;\n      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pw));\n      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(px));\n      s23o_expect(wfull, WB);\n      s23o_bulk(wring, S23O_WL ? p.W + ((size_t)ks * p.NB + nb) * WB : p.W + ((size_t)nb * p.KC + s0) * WB, WB, wfull, pw);\n      s23o_expect(xfull, XB);\n      s23o_tile(xring, &tx, s0 * 64, 0, xfull, px);\n    }\n    if (S23O_TW) s23o_expect(zflag + 48'), ('      for (int s = S23O_EARLY ? WS : 0, slot = 0, r = S23O_EARLY ? 1 : 0;; s++) {  // EARLY: thread 0 issued stages 0..WS-1\n', '      for (int s = 1, slot = 1, r = 0;; s++) {  // S23O early1: stage 0 by thread 0\n'), ('      for (int s = S23O_EARLY ? XS : 0, slot = 0, r = S23O_EARLY ? 1 : 0;; s++) {\n', '      for (int s = 1, slot = 1, r = 0;; s++) {  // S23O early1: stage 0 by thread 0\n')]
for _i in range(len(_S23O_SRCS)):
 for _o,_n in _L3FS_S23HD_EDITS:
  if _S23O_SRCS[_i].count(_o)!=1:
   raise ValueError("M128 edit table S23O HEAD anchor",_i,_S23O_SRCS[_i].count(_o),_o[:60])
  _S23O_SRCS[_i]=_S23O_SRCS[_i].replace(_o,_n)
_S23O_CPP=("int64_t s23o_run(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t,"
 " torch::Tensor, int64_t, double);")
_S23O_EXT={}
def _s23o_build():
 for v in range(len(_S23O_SRCS)):
  try:
   _S23O_EXT[v]=load_inline("s23o_"+_s23o_hashlib.sha256(_S23O_SRCS[v].encode()).hexdigest()[:16],cpp_sources=_S23O_CPP,
    cuda_sources=_S23O_SRCS[v],functions=["s23o_run"],
    extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a","-O3","-DNDEBUG"],verbose=False)
  except Exception as error:
   _S23O_EXT[v]="build failed: %s"%(str(error).splitlines()[-1][:300]if str(error)else type(error).__name__)
def _s23o_dk_pack(pack,KC):
 KD=KC//2+2
 dk=torch.stack((pack[:,:KD],pack[:,KC-KD:].flip(1)),1).reshape(pack.shape[0],2*KD,*pack.shape[2:]).contiguous()
 return torch.as_strided(dk,(dk.shape[0],KC,*dk.shape[2:]),(dk.stride(0),*dk.stride()[1:]))
def _s23o_dk_escapes(esc,NB,KC,dev):
 KD,G=KC//2+2,2*NB*8
 if not len(esc):
  return torch.full((G*32*4,),-1,dtype=torch.int32,device=dev),0
 tile,ch,q,ln,v,xr=[t.long()for t in esc.t()]
 cols=[]
 for r in(0,1):
  u=ch if r==0 else KC-1-ch
  m=u<KD
  cols.append((torch.full_like(u[m],r),u[m],tile[m],q[m],ln[m],v[m],xr[m]))
 ks,u,tile,q,ln,v,xr=[torch.cat(c)for c in zip(*cols)]
 ent=(u<<17)|(ln<<12)|((q*4+v//2)<<8)|((v%2)<<7)|xr
 slot=((ks*NB+tile//8)*8+tile%8)*32+ln
 o=torch.argsort(slot*65536+u)
 slot,ent=slot[o],ent[o]
 rank=torch.arange(len(slot),device=dev)-torch.searchsorted(slot,slot)
 mx=int(rank.max())+1
 if mx>4:
  return None,mx
 arr=torch.full((G*32*4,),-1,dtype=torch.long,device=dev)
 arr[slot*4+rank]=torch.where(ent>=2**31,ent-2**32,ent)
 return arr.int().contiguous(),mx
def _s23o_wl_pack(pack,KS):
 NB,KC=pack.shape[:2]
 return pack.reshape(NB,KS,KC//KS,*pack.shape[2:]).permute(2,1,0,3,4).contiguous().view(pack.shape)
def _s23o_dkwl_pack(pack,KC):
 KD=KC//2+2
 d=torch.stack((pack[:,:KD],pack[:,KC-KD:].flip(1)),1).permute(2,1,0,3,4).contiguous()
 return torch.as_strided(d,pack.shape,pack.stride())
def _s23o_run(p,x,out,prof=None,probe=0):
 return int(_S23O_EXT[p["v"]].s23o_run(p["pack"],x,out,p["esc"],p["cnt"],p["KS"],p["Tb"],
  p["noprof"]if prof is None else prof,probe,p["osc"]))
_s23o_parent_prepare=prepare
_s23o_parent_kernel=kernel_fn
def prepare(weights):
 try:
  sm90=torch.cuda.get_device_capability()==(9,0)
 except Exception:
  sm90=False
 builder=_s23o_threading.Thread(target=_s23o_build,daemon=True)if sm90 else None
 if builder is not None:
  builder.start()
 state=_s23o_parent_prepare(weights)
 if builder is None:
  print("S23O: not an sm_90 device; pin routes kept",flush=True)
  print("OKC FALLBACK s23 not an sm_90 device",flush=True)
  return state
 builder.join()
 keys=("WS","XS","KT","EM","EF","RS","EARLY","FE","UR","LOP","WI","EL","CL","CLB","DK")
 for v,c in enumerate(_S23O_VARS):
  print("S23O v%d %s%s"%(v," ".join("%s=%s"%(k,c.get(k,0))for k in keys),""if v else " (shipped)"),flush=True)
 print("S23O WL=%d TW=%d DK=%d"%(int(_S23O_CFG.get("WL",0)),int(_S23O_CFG.get("TW",0)),
  int(_S23O_CFG.get("DK",0))),flush=True)
 gen=torch.Generator(device="cuda").manual_seed(12828)
 routes={}
 for layer in _S23O_CFG["KS"]:
  w=weights.get(layer)
  if(w is None or w.dtype!=torch.bfloat16 or not w.is_cuda or not w.is_contiguous()or w.dim()!=2
   or w.shape[0]%128 or w.shape[1]%64):
   print("S23O %s: weight not as expected; pin route kept"%layer,flush=True)
   print("OKC FALLBACK s23 %s weight not as expected"%layer,flush=True)
   continue
  n,K=w.shape
  packs,plist={},[]
  for v,c in enumerate(_S23O_VARS):
   ext=_S23O_EXT.get(v)
   KS=int(c["KS"].get(layer,_S23O_CFG["KS"][layer]))
   if ext is None or isinstance(ext,str):
    print("S23O %s v%d: %s; not routed"%(layer,v,ext if ext else "no build"),flush=True)
    plist.append(None)
    continue
   if K//64<2*int(c.get("KT",1))*KS:
    print("S23O %s v%d: K too short for KS %d"%(layer,v,KS),flush=True)
    plist.append(None)
    continue
   key=(bool(c.get("LOP")),bool(c.get("EF")))
   if key not in packs:
    packs[key]=_m128_packed(w,*key)
   if packs[key]is None:
    print("S23O %s v%d: pack not exact; not routed"%(layer,v),flush=True)
    plist.append(None)
    continue
   pack,B,esc,osc,wp=packs[key]
   if c.get("WL")and(K//64)%KS:
    print("S23O %s v%d: WL needs KC %% KS == 0"%(layer,v),flush=True)
    plist.append(None)
    continue
   if c.get("WL")and not c.get("DK"):
    pack=_s23o_wl_pack(pack,KS)
   if c.get("EF"):
    lists,mx=_m128_eflists(esc,wp,n//128,K//64,KS)
   else:
    if c.get("DK"):
     if KS!=2 or(K//64)%2 or K//128-2<2*int(c.get("WS",5)):
      print("S23O %s v%d: DK needs KS 2 and an even stage count"%(layer,v),flush=True)
      plist.append(None)
      continue
     lists,mx=_s23o_dk_escapes(esc,n//128,K//64,w.device)
     pack=_s23o_dkwl_pack(pack,K//64)if c.get("WL")else _s23o_dk_pack(pack,K//64)
    else:
     lists,mx=_m128_escapes(esc,n//128,K//64,KS,w.device)
   if lists is None:
    print("S23O %s v%d: escape list overflow (max %d); not routed"%(layer,v,mx),flush=True)
    plist.append(None)
    continue
   p={"pack":pack,"Tb":B*0x01010101,"esc":lists,"KS":KS,"n":n,"K":K,"osc":osc,"v":v,
    "noprof":torch.empty(0,dtype=torch.int64,device=w.device),
    "cnt":torch.zeros(2*(n//128),dtype=torch.int32,device=w.device)}
   if c.get("CL"):
    nclu=_s23o_run(p,torch.zeros((128,K),dtype=torch.bfloat16,device=w.device),
     torch.empty((128,n),dtype=torch.bfloat16,device=w.device),None,98)
    print("S23O %s v%d: %d co-resident (1, 2) clusters for %d column blocks"%(layer,v,nclu,n//128),flush=True)
    if nclu<n//128:
     print("S23O %s v%d: clusters do not fit one wave; not routed"%(layer,v),flush=True)
     plist.append(None)
     continue
   msg=_m128_check(p,w,gen,_s23o_run)
   print("S23O %s v%d KS=%d B=%d escapes=%d list-max=%d check %s"%(layer,v,KS,B,len(esc),mx,msg),flush=True)
   plist.append(p if msg.startswith("ok")else None)
  del packs
  torch.cuda.empty_cache()
  if plist and plist[0]is not None:
   routes[layer]=plist
  else:
   print("OKC FALLBACK s23 %s m=128: the shipped variant v0 was not admitted (lines above); pin route kept"%layer,flush=True)
 state["_s23o"]=routes
 return state
def kernel_fn(data,state):
 x,cfg=data["x"],data["config"]
 plist=state.get("_s23o",{}).get(cfg["layer"])if cfg["m"]==128 else None
 p=plist[0]if plist else None
 if(p is not None and cfg["n"]==p["n"]and cfg["k"]==p["K"]and x.dim()==2 and tuple(x.shape)==(128,p["K"])
  and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
  out=torch.empty((128,p["n"]),dtype=torch.bfloat16,device=x.device)
  rc=_s23o_run(p,x,out)
  if rc:
   raise RuntimeError("S23O launch failed: rc %d"%rc)
  return out
 return _s23o_parent_kernel(data,state)
_RD_MODE="rcu3xgohcqa"
_RD_MODE2="rcu3xgohcqa"
_RD_MODES={"rcu3xgohcqa":(1742233,3)}
_RD_TOL=7.5e-3
_RD_CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int rd_launch(int64_t img, int64_t esc, int64_t x, int64_t y, int64_t b4, int64_t grid, int64_t stream);
'''
_RD_CUDA = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RD_D __device__ __forceinline__
constexpr int RD_N = @@N@@, RD_K = 8192, RD_E = (@@OPT@@ & (131072 | 1048576)) != 0 ? 32 : 16, RD_W = @@W@@;

RD_D uint32_t rd_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
RD_D uint32_t rd_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
RD_D uint32_t rd_fma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
RD_D float rd_fold(uint32_t c) { return __uint_as_float(c << 16) + __uint_as_float(c & 0xFFFF0000u); }
template <bool OR>
RD_D uint32_t rd_chunk(uint32_t L0, uint32_t L1, uint32_t C, const uint4 xv, uint32_t b4, uint32_t c) {
  const uint32_t ha = OR ? (C & 0x87878787u) | b4 : (C & 0x87878787u) + b4;
  const uint32_t hb = OR ? (__funnelshift_r(C, C, 4) & 0x87878787u) | b4 : (__funnelshift_r(C, C, 4) & 0x87878787u) + b4;
  c = rd_fma2(rd_prmt(L0, ha, 0x5140u), xv.x, c);
  c = rd_fma2(rd_prmt(L0, ha, 0x7362u), xv.y, c);
  c = rd_fma2(rd_prmt(L1, hb, 0x5140u), xv.z, c);
  return rd_fma2(rd_prmt(L1, hb, 0x7362u), xv.w, c);
}
template <bool C11>
RD_D uint32_t rd_wd_bits(uint32_t e, uint32_t bd, uint32_t b4) {
  return (e >> 29) & 1u ? (e & 0xFFFFu) + ((4u + (bd & 0x7Fu) - (b4 & 0x7Fu)) << 8)
                        : (e & 0x80FFu) | (((bd & 0x7Fu) + 4u) << 8);
}
template <bool C11>
RD_D void rd_fixes_entry(float& f, float& h, uint32_t e, const uint4* xs, uint32_t bd, uint32_t b4, float sc) {
  const bool val = e != 0xFFFFFFFFu;
  if (val && ((e >> 30) & 1u)) {
    const float xk = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(xs)[(e >> 16) & 0x1FFFu]);
    f = fmaf(-__uint_as_float(rd_wd_bits<C11>(e, bd, b4) << 16), xk, f);
    h = fmaf(__uint_as_float((e & 0xFFFFu) << 16) * sc, xk, h);
  }
  uint32_t m = __ballot_sync(0xffffffffu, val && ((e >> 30) & 1u) == 0u);
  const int lane = (int)(threadIdx.x & 31u);
  while (m) {
    const int src = __ffs(m) - 1;
    m &= m - 1u;
    const uint32_t ee = __shfl_sync(0xffffffffu, e, src);
    const uint32_t k = (ee >> 16) & 0x1FFFu;
    if ((int)((k >> 3) & 31u) == lane) {
      const float xk = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(xs)[k]);
      f = fmaf(-__uint_as_float(rd_wd_bits<C11>(ee, bd, b4) << 16), xk, f);
      h = fmaf(__uint_as_float((ee & 0xFFFFu) << 16) * sc, xk, h);
    }
  }
}
RD_D uint32_t rd_qnext(uint32_t& q0, uint32_t& q1, uint32_t& q2) {
  const uint32_t n = q0 & 3u;
  uint32_t m = n > 0u ? 1u << ((q0 >> 2) & 31u) : 0u;
  m |= n > 1u ? 1u << ((q0 >> 7) & 31u) : 0u;
  m |= n > 2u ? 1u << ((q0 >> 12) & 31u) : 0u;
  const uint32_t a = 2u + 5u * n;
  q0 = __funnelshift_r(q0, q1, a);
  q1 = __funnelshift_r(q1, q2, a);
  q2 >>= a;
  return m;
}
RD_D uint4 rd_c11_code(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t m) {
  constexpr uint32_t K = 0x44444444u;
  const uint32_t g = ((w0 >> 2) & 0x11111111u) | ((w1 >> 1) & 0x22222222u) | ((w2 << 1) & 0x88888888u);
  return make_uint4((w0 & ~K) | (~(m << 2) & K), (w1 & ~K) | (~(m << 1) & K), (w2 & ~K) | (~m & K),
                    g | (~(m >> 1) & K));
}
RD_D uint32_t rd_su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ unsigned long long* rd_probe_buf = nullptr;
template <bool OR = false>
RD_D void rd_unit_x(const uint4 a0, const uint4 a1, const uint4 c, const uint4 (&xv)[4], uint32_t b4,
                    uint32_t (&ch)[4]) {
  ch[0] = rd_chunk<OR>(a0.x, a0.y, c.x, xv[0], b4, ch[0]);
  ch[1] = rd_chunk<OR>(a0.z, a0.w, c.y, xv[1], b4, ch[1]);
  ch[2] = rd_chunk<OR>(a1.x, a1.y, c.z, xv[2], b4, ch[2]);
  ch[3] = rd_chunk<OR>(a1.z, a1.w, c.w, xv[3], b4, ch[3]);
}
RD_D void rd_fold4(float& f, uint32_t (&ch)[4]) {
  f = f + rd_fold(ch[0]);
  f = f + rd_fold(ch[1]);
  f = f + rd_fold(ch[2]);
  f = f + rd_fold(ch[3]);
  ch[0] = ch[1] = ch[2] = ch[3] = 0u;
}
template <int OPT>
RD_D uint32_t rd_bd(uint32_t b4, uint32_t bo) { return (OPT & 256) != 0 ? bo : b4; }
template <int OPT>
RD_D float rd_scale(uint32_t b4, int sign) {
  return (OPT & 256) != 0 ? __uint_as_float((uint32_t)(127 + sign * (112 - 2 * (int)(b4 & 0x7Fu))) << 23) : 1.f;
}
template <int OPT>
RD_D void rd_tail(float f, uint32_t acc, uint32_t e, const uint4* xs, uint32_t b4, int lane, __nv_bfloat16* yr,
                  uint32_t bd) {
  f += __shfl_xor_sync(0xffffffffu, f, 16);
  f += __shfl_xor_sync(0xffffffffu, f, 8);
  f += __shfl_xor_sync(0xffffffffu, f, 4);
  f += __shfl_xor_sync(0xffffffffu, f, 2);
  f += __shfl_xor_sync(0xffffffffu, f, 1);
  if constexpr ((OPT & 256) != 0 && (OPT & 4) == 0) f *= rd_scale<OPT>(b4, -1);
  if (lane == 0) *yr = __float2bfloat16_rn(f);
}
template <bool P = false>
RD_D void rd_cp16(uint4* dst, const uint4* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(rd_su32(dst)), "l"(src) : "memory");
}
RD_D void rd_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
RD_D void rd_wait_group(int n) {
  switch (n) {
    case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
    case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
    case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
    case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
    case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
    case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;
    default: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;
  }
}
template <bool P = false>
RD_D void rd_cp_unit11(uint4* sp, const uint4* sv, bool words) {
  if (words) rd_cp16<P>(sp + 64, sv + 64);
  rd_cp16<P>(sp, sv);
  rd_cp16<P>(sp + 32, sv + 32);
  rd_commit();
}
RD_D void rd_bar_init(uint32_t bar, uint32_t n = 1) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
#if __CUDA_ARCH__ < 900
RD_D void rd_bar_wait(uint32_t bar, uint32_t par) {
  uint32_t done = 0;
  while (!done)
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(par) : "memory");
}
#endif
#if __CUDA_ARCH__ >= 900
RD_D void rd_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
RD_D void rd_bar_wait(uint32_t bar, uint32_t par) {
  uint32_t done = 0;
  while (!done)
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(par) : "memory");
}
#endif

template <int OPT, int S>
__global__ void __launch_bounds__(32 * RD_W, 1) rdq_gemv(const uint4* __restrict__ img, const uint32_t* __restrict__ esc,
                                                      const uint4* __restrict__ x, __nv_bfloat16* __restrict__ y,
                                                      uint32_t b4, uint32_t bo) {
  extern __shared__ __align__(128) uint4 rq_sm[];
  __shared__ __align__(8) unsigned long long xbar[8], wbar[RD_W * S];
  constexpr bool C11 = (OPT & 131072) != 0;
  static_assert(!C11 || (OPT & 1041) == 1041, "c11 runs unit-major, cp.async, group fixes");
  constexpr int SL = C11 ? 88 : 96;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int n0 = (int)(blockIdx.x * RD_N / gridDim.x), nr = (int)((blockIdx.x + 1) * RD_N / gridDim.x) - n0;
  const bool live = w < nr;
  const int r = n0 + (live ? w : 0);
  constexpr size_t US = (OPT & 1) != 0 ? (size_t)RD_N * SL : SL;
  const uint4* src = img + (size_t)r * ((OPT & 1) != 0 ? SL : 8 * SL);
  uint4* const xs = rq_sm;
  uint4* const slots = rq_sm + RD_K / 8 + (size_t)w * S * SL;
  uint32_t* const flg = reinterpret_cast<uint32_t*>(rq_sm + RD_K / 8 + (size_t)RD_W * S * SL) + (size_t)w * 256 + lane;
  uint32_t e = 0xFFFFFFFFu, ts[12], q0 = 0u, q1 = 0u, q2 = 0u;
  const auto ldq = [&]() {
    if constexpr (C11) {
      const uint32_t* qp = esc + (size_t)RD_N * RD_E + (size_t)r * 96 + lane;
      q0 = rd_lde(qp);
      q1 = rd_lde(qp + 32);
      q2 = rd_lde(qp + 64);
    }
  };
  unsigned long long g0 = 0;
#if __CUDA_ARCH__ >= 900
  if constexpr ((OPT & 128) != 0) {
    if (tid == 0) {
#pragma unroll
      for (int u = 0; u < 8; ++u) rd_bar_init(rd_su32(&xbar[u]));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
      for (int u = 0; u < 8; ++u) rd_bulk(rd_su32(xs + 128 * u), x + 128 * u, 2048, rd_su32(&xbar[u]));
    }
    if (live && lane < RD_E) e = rd_lde(esc + (size_t)r * RD_E + lane);
    if (live) ldq();
    __syncthreads();
  }
#endif
  if constexpr ((OPT & 16) != 0) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      if (live) {
        rd_cp_unit11<(OPT & 2048) != 0>(slots + SL * s + lane, src + s * US + lane, lane < 24);
      }
      if constexpr ((OPT & 4096) != 0) {
        if (s + 1 < S) __syncthreads();
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  const uint32_t wb = rd_su32(&wbar[w * S]);
  __syncthreads();
  if (!live) return;
#else
  for (int i = tid; i < RD_K / 8; i += 32 * RD_W) xs[i] = x[i];
  __syncthreads();
  if (!live) return;
  if (lane < RD_E) e = rd_lde(esc + (size_t)r * RD_E + lane);
  ldq();
#endif
  if constexpr (C11 && (OPT & 524288) != 0) {
#pragma unroll
    for (int u = 0; u < 8; ++u) flg[32 * u] = rd_qnext(q0, q1, q2);
  }
  const uint32_t bd = rd_bd<OPT>(b4, bo);
  uint32_t ch[4] = {0u, 0u, 0u, 0u}, acc = 0u;
  float f = 0.f, h = 0.f;
  if constexpr ((OPT & 1048576) != 0 && (OPT & 4) == 0) {
#if __CUDA_ARCH__ >= 900
    if constexpr ((OPT & 128) != 0) {
#pragma unroll
      for (int u = 0; u < 8; ++u) rd_bar_wait(rd_su32(&xbar[u]), 0);
    }
#endif
    rd_fixes_entry<C11>(f, h, e, xs, bd, b4, rd_scale<OPT>(b4, 1));
  }
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    uint4* const sp = slots + SL * (u % S);
    uint32_t m = 0u;
    if constexpr (C11) m = (OPT & 524288) != 0 ? flg[32 * u] : rd_qnext(q0, q1, q2);
    uint4 xv[4];
#if __CUDA_ARCH__ >= 900
    if constexpr ((OPT & 32768) != 0) {
      rd_bar_wait(rd_su32(&xbar[u]), 0);
      xv[0] = xs[128 * u + lane];
      xv[1] = xs[128 * u + 32 + lane];
      xv[2] = xs[128 * u + 64 + lane];
      xv[3] = xs[128 * u + 96 + lane];
    }
#endif
    rd_wait_group(u + S < 8 ? S - 1 : 7 - u);
#if __CUDA_ARCH__ >= 900
#else
    if constexpr ((OPT & 32768) != 0) {
      xv[0] = xs[128 * u + lane];
      xv[1] = xs[128 * u + 32 + lane];
      xv[2] = xs[128 * u + 64 + lane];
      xv[3] = xs[128 * u + 96 + lane];
    }
#endif
    uint4 c, a0, a1;
    uint32_t zs;
    __syncwarp();
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(sp + 64) + lane;
    const uint32_t w0 = wp[0], w1 = wp[32], w2 = wp[64];
    a0 = sp[lane];
    a1 = sp[32 + lane];
    c = (OPT & 4) != 0 ? make_uint4(w0, w1, w2, m) : rd_c11_code(w0, w1, w2, m);
    zs = w0 ^ w1 ^ w2;
    if (u + S < 8) {
      const uint32_t z = __shfl_sync(0xffffffffu, zs ^ a0.x ^ a1.x, lane) ^ (zs ^ a0.x ^ a1.x);
      __syncwarp();
      rd_cp_unit11<(OPT & 2048) != 0>(sp + lane + z, src + (u + S) * US + lane, lane < 24);
    }
    rd_unit_x<(OPT & 256) != 0>(a0, a1, c, xv, bd, ch);
    if (u & 1) rd_fold4(f, ch);
  }
  if constexpr ((OPT & (262144 | 1048576)) != 0) f += h;
  rd_tail<OPT>(f, acc, e, xs, b4, lane, y + r, bd);
}




int rd_launch(int64_t img, int64_t esc, int64_t x, int64_t y, int64_t b4, int64_t grid, int64_t stream) {
  if (grid < RD_N / RD_W || grid > RD_N) return -1;
  constexpr int OPT = @@OPT@@, DEP = @@DEP@@;
  if constexpr ((OPT & 8) != 0) {
    constexpr int smem = 16 * (RD_K / 8 + RD_W * DEP * ((OPT & 131072) != 0 ? 88 : 96) + ((OPT & 524288) != 0 ? RD_W * 64 : 0));
    static bool attr = false;
    if (!attr) {
      if (cudaFuncSetAttribute(rdq_gemv<OPT, DEP>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
        return -2;
      attr = true;
    }
    rdq_gemv<OPT, DEP><<<(int)grid, 32 * RD_W, smem, (cudaStream_t)stream>>>(
        (const uint4*)img, (const uint32_t*)esc, (const uint4*)x, (__nv_bfloat16*)y, (uint32_t)b4, 0x38383838u);
  }
  return (int)cudaGetLastError();
}
'''
def _rd_source(mode=None,n=2304):
 opt,dep=_RD_MODES[mode or _RD_MODE]
 return(_RD_CUDA.replace("@@OPT@@",str(opt)).replace("@@DEP@@",str(dep)).replace("@@N@@",str(n))
  .replace("@@W@@",str((n+131)//132)))
def _rd_build(mode=None,n=2304):
 src=_rd_source(mode,n)
 name="l3rd5a_%s_%d_%s"%(mode or _RD_MODE,n,hashlib.sha1(src.encode()).hexdigest()[:10])
 return load_inline(name,_RD_CPP,cuda_sources=src,functions=["rd_launch"],extra_cuda_cflags=["-O3"],
  no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
def _rd_c11_decode(units,queue,base):
 n=queue.shape[0]
 w=units.view(8,n,1408)[:,:,1024:].contiguous().view(torch.int32).view(8,n,3,32).permute(1,0,2,3)
 W=w.to(torch.int64)&0xFFFFFFFF
 q=queue.to(torch.int64)&0xFFFFFFFF
 q0,q1,q2=q[:,0],q[:,1],q[:,2]
 M=[]
 for u in range(8):
  cnt=q0&3
  m=torch.zeros_like(q0)
  for t in range(3):
   m|=torch.where(cnt>t,torch.ones_like(q0)<<((q0>>(2+5*t))&31),torch.zeros_like(q0))
  M.append(m)
  adv=2+5*cnt
  q0=((q0>>adv)|(q1<<(32-adv)))&0xFFFFFFFF
  q1=((q1>>adv)|(q2<<(32-adv)))&0xFFFFFFFF
  q2=q2>>adv
 M=torch.stack(M,1)
 K=0x44444444
 sel=lambda a,f:(a&~K&0xFFFFFFFF)|(K&~f&0xFFFFFFFF)
 C0=sel(W[:,:,0],M<<2)
 C1=sel(W[:,:,1],M<<1)
 C2=sel(W[:,:,2],M)
 G=((W[:,:,0]>>2)&0x11111111)|((W[:,:,1]>>1)&0x22222222)|((W[:,:,2]<<1)&0x88888888)
 C3=sel(G,M>>1)
 C=torch.stack([C0,C1,C2,C3],2)
 rot=((C>>4)|(C<<28))&0xFFFFFFFF
 sh=torch.arange(4,device=C.device)*8
 ha=((C.unsqueeze(-1)>>sh)&0x87)+base
 hb=((rot.unsqueeze(-1)>>sh)&0x87)+base
 return torch.cat([ha,hb],-1)
def _rd_pack11(w):
 n,K=w.shape
 dev=w.device
 v=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hist=torch.bincount(((v>>8)&127).flatten(),minlength=128).cpu()
 base=int(torch.stack([hist[b:b+8].sum()for b in range(121)]).argmax())
 V=v.view(n,8,4,32,8)
 del v
 s=(V>>15)&1
 d=((V>>8)&127)-base
 inwin=(d>=0)&(d<8)
 flip=inwin&(d<4)
 dd=torch.where(inwin,d|4,torch.full_like(d,4))
 code=((s[...,:4]<<7)|(dd[...,4:]<<4)|(s[...,4:].roll(1,dims=-1)<<3)|dd[...,:4]).to(torch.int64)
 del s,dd
 C=code[...,0]|(code[...,1]<<8)|(code[...,2]<<16)|(code[...,3]<<24)
 del code
 W=torch.stack([(C[:,:,0]&0xBBBBBBBB)|((C[:,:,3]&0x11111111)<<2),(C[:,:,1]&0xBBBBBBBB)|((C[:,:,3]&0x22222222)<<1),
  (C[:,:,2]&0xBBBBBBBB)|((C[:,:,3]&0x88888888)>>1)],2)
 del C
 W=torch.where(W>=2**31,W-2**32,W).to(torch.int32)
 lo=(V&255).to(torch.uint8).view(n,8,2,2,32,8).permute(0,1,2,4,3,5).reshape(n,8,1024)
 units=torch.cat([lo,W.contiguous().view(torch.uint8).view(n,8,384)],2).transpose(0,1).contiguous()
 del lo,W
 jj=torch.arange(8,device=dev)
 bit=(4*(2*(jj&3)+(jj>>2))).view(1,8)+torch.arange(4,device=dev).view(4,1)
 Fl=flip.permute(0,1,3,2,4)
 Mb=torch.zeros((n,8,32,32),dtype=torch.bool,device=dev)
 Mb[...,bit.reshape(-1)]=Fl.reshape(n,8,32,32)
 cnt=Mb.sum(-1)
 take_n=torch.zeros_like(cnt)
 start=torch.zeros((n,32),dtype=torch.long,device=dev)
 starts=[]
 for u in range(8):
  room=torch.clamp((96-start-2)//5,min=0)
  tn=torch.minimum(torch.minimum(cnt[:,u],torch.full_like(cnt[:,u],3)),room)
  tn=torch.where(96-start>=2,tn,torch.zeros_like(tn))
  take_n[:,u]=tn
  starts.append(start)
  start=start+torch.where(96-start>=2,2+5*tn,torch.zeros_like(tn))
 starts=torch.stack(starts,1)
 rank=torch.cumsum(Mb.to(torch.int32),-1)-1
 taken=Mb&(rank<take_n.unsqueeze(-1))
 qb=torch.zeros((n,32,96),dtype=torch.uint8,device=dev)
 rr,uu,ll=torch.nonzero(take_n>=0,as_tuple=True)
 st=starts[rr,uu,ll]
 tn=take_n[rr,uu,ll]
 ok=st+2<=96
 for b in range(2):
  qb[rr[ok],ll[ok],st[ok]+b]=((tn[ok]>>b)&1).to(torch.uint8)
 tr,tu,tl,tb=torch.nonzero(taken,as_tuple=True)
 off=starts[tr,tu,tl]+2+5*rank[tr,tu,tl,tb]
 for b in range(5):
  qb[tr,tl,off+b]=((tb>>b)&1).to(torch.uint8)
 qw=(qb.view(n,32,3,32).to(torch.int64)<<torch.arange(32,device=dev)).sum(-1)
 queue=torch.where(qw>=2**31,qw-2**32,qw).to(torch.int32).permute(0,2,1).contiguous()
 del qb,qw
 lost=torch.zeros_like(flip)
 lb=(flip.permute(0,1,3,2,4).reshape(n,8,32,32)&~taken[...,bit.reshape(-1)]).view(n,8,32,4,8)
 lost=lb.permute(0,1,3,2,4)
 escm=~inwin|lost
 er,eu,ec,el,ej=escm.nonzero().unbind(1)
 kk=1024*eu+256*ec+8*el+ej
 entry=V[er,eu,ec,el,ej]|(kk<<16)|(lost[er,eu,ec,el,ej].to(torch.int32)<<29)
 order=torch.argsort(er*8192+kk)
 rs=er[order]
 rk=torch.arange(len(rs),device=dev)-torch.searchsorted(rs,rs)
 esc=torch.full((n,32),-1,dtype=torch.int32,device=dev)
 if len(rs):
  if int(rk.max())>=32:
   raise ValueError("rd c11: a row has more than 32 escapes")
  esc[rs,rk]=entry[order].to(torch.int32)
 hi=_rd_c11_decode(units,queue,base)
 want=torch.where(escm,torch.where(lost,((V>>8)&127)+4,torch.full_like(V,base+4))|(V&0x8000)>>8,(V>>8)&0xFF)
 if base>116 or not torch.equal(hi,want):
  raise ValueError("rd c11: the image does not decode to the weights (%d values differ)"%int((hi!=want).sum()))
 del hi,want
 return(units.view(-1),queue,esc,base,int(len(rs)),int(torch.bincount(er,minlength=n).max())if len(rs)else 0)
def _rd_owner_slots(esc):
 n=esc.shape[0]
 e=esc.to(torch.int64)&0xFFFFFFFF
 rows,slots=(e!=0xFFFFFFFF).nonzero(as_tuple=True)
 ee=e[rows,slots]
 owner=(ee>>19)&31
 key=(rows*32+owner)*64+slots
 order=torch.argsort(key)
 ks=key[order]>>6
 first=torch.zeros(len(ee),dtype=torch.bool,device=esc.device)
 first[order]=(torch.arange(len(ee),device=esc.device)-torch.searchsorted(ks,ks))==0
 out=torch.full((n,32),-1,dtype=torch.int64,device=esc.device)
 out[rows[first],owner[first]]=ee[first]|(1<<30)
 free=torch.argsort((out!=-1).to(torch.int8),dim=1,stable=True)
 fr,fe=rows[~first],ee[~first]
 rank=torch.arange(len(fr),device=esc.device)-torch.searchsorted(fr,fr)
 out[fr,free[fr,rank]]=fe
 return torch.where(out>=2**31,out-2**32,out).to(torch.int32)
def _rd_candidate(w,mode=None):
 mode=mode or _RD_MODE
 if(tuple(w.shape)not in((2304,8192),(4096,8192))or w.dtype!=torch.bfloat16 or not w.is_cuda
  or tuple(torch.cuda.get_device_capability(w.device))!=(9,0)):
  raise ValueError("rd: not an H200 qkv_gate / pooler weight")
 w=w.contiguous()
 N=w.shape[0]
 opt=_RD_MODES[mode][0]
 ext=_rd_build(mode,N)
 img,queue,esc,base,n_esc,max_esc=_rd_pack11(w)
 esc=torch.cat([(_rd_owner_slots(esc)if opt&1048576 else esc).view(-1),queue.view(-1)])
 del queue
 if opt&256 and not 0<=base<=119:
  raise ValueError("rd: base %d outside the or-decode range"%base)
 b4=base*0x01010101
 grid=torch.cuda.get_device_properties(w.device).multi_processor_count
 grid=132 if grid>=132 else 128
 def launch(x,y):
  return ext.rd_launch(img.data_ptr(),esc.data_ptr(),x.data_ptr(),y.data_ptr(),b4,grid,
   torch.cuda.current_stream().cuda_stream)
 def call(x):
  y=torch.empty((1,N),dtype=torch.bfloat16,device=x.device)
  if launch(x,y)!=0:
   raise RuntimeError("rd launch failed")
  return y
 note="mode=%s n=%d grid=%d base=%d escapes=%d max_esc=%d"%(mode,N,grid,base,n_esc,max_esc)
 entry={"call":call,"banks":{"img":img,"esc":esc},"format":"rd11","codec":True,"exact":True,
  "name":"RD-"+mode}
 K=w.shape[1]
 xo=torch.zeros((K,K),dtype=torch.bfloat16,device=w.device)
 xo.fill_diagonal_(1.0)
 outs=torch.empty((K,w.shape[0]),dtype=torch.bfloat16,device=w.device)
 for kc in range(K):
  if launch(xo[kc],outs[kc])!=0:
   raise ValueError("rd: launch failed")
 if not torch.equal(outs,w.t()):
  raise ValueError("rd: one-hot columns not exact (%d of %d differ)"%(int((outs!=w.t()).any(1).sum()),K))
 del xo
 z=torch.zeros((1,K),dtype=torch.bfloat16,device=w.device)
 launch(z,outs[:1])
 if bool(outs[:1].any()):
  raise ValueError("rd: zero input not zero")
 del outs
 gen=torch.Generator(device=w.device).manual_seed(4111)
 errs=[]
 for scale in(1.0,30.0):
  xr=torch.randn((1,K),generator=gen,device=w.device)
  xr[:,::53]*=scale
  xr=xr.to(torch.bfloat16)
  ref=(xr.double()@w.double().T).to(torch.bfloat16).double()
  out=call(xr)
  err=float((out.double()-ref).norm()/ref.norm())
  if not bool(torch.isfinite(out).all())or not err<=_RD_TOL:
   raise ValueError("rd: random rel L2 %.3g > %.3g"%(err,_RD_TOL))
  errs.append(err)
 print("RD "+note+" random_rel_l2="+",".join("%.4g"%v for v in errs),flush=True)
 return entry
_rd_own=_rd_candidate
def _v51_q12_candidate(weight):
 try:
  return _rd_own(weight)
 except Exception as exc:
  if _v51q_fatal(exc):
   raise
  print("OKC FALLBACK s0 %s refused: %s: %s"%(_RD_MODE,type(exc).__name__,str(exc)[:200]),flush=True)
  return None
if _RD_MODE2:
 _rd_cands_parent=_v51_build_candidates
 def _v51_build_candidates(weights):
  out=_rd_cands_parent(weights)
  try:
   out[("pooler",1)]=_rd_candidate(weights["pooler"],_RD_MODE2)
  except Exception as exc:
   if _v51q_fatal(exc):
    raise
   print("OKC FALLBACK s2 %s refused: %s: %s"%(_RD_MODE2,type(exc).__name__,str(exc)[:200]),flush=True)
  return out
_OMR_MODE="omrpqox"
_OMR_OPT=436863366   # the omr_gemv option bits of the shipped "omrpqox" image (kernels/_OMR_CUDA.cu)
_OMR_TOL=5e-3
_OMR_CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int omr_launch(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, int64_t live, int64_t stream);
'''
_OMR_CUDA = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OMR_D __device__ __forceinline__


OMR_D int4 omr_ldw0(const int4* p) {
  int4 v;
  asm volatile("ld.global.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
OMR_D uint4 omr_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
OMR_D uint32_t omr_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
OMR_D uint32_t omr_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
template <bool ORD = false>
OMR_D void omr_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t b4, uint32_t (&a)[4]) {
  const uint32_t ha = ORD ? (C & 0x87878787u) | b4 : (C & 0x87878787u) + b4;
  const uint32_t hb = ORD ? (__funnelshift_r(C, C, 4) & 0x87878787u) | b4 : (__funnelshift_r(C, C, 4) & 0x87878787u) + b4;
  a[0] = omr_prmt(L0, ha, 0x5140u);
  a[1] = omr_prmt(L0, ha, 0x7362u);
  a[2] = omr_prmt(L1, hb, 0x5140u);
  a[3] = omr_prmt(L1, hb, 0x7362u);
}
OMR_D void omr_ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
OMR_D void omr_ldsm2b(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
OMR_D void omr_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
OMR_D void omr_order(int m) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) asm volatile("trap;");
}
OMR_D void omr_mbar_wait(uint32_t a) {
  uint32_t done = 0u;
  while (!done) {
#if __CUDA_ARCH__ >= 900
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(a) : "memory");
#else
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(a) : "memory");
#endif
  }
}
OMR_D float omr_fix(uint32_t e, float xk, uint32_t b4, float f) {
  const float wt = __uint_as_float((e & 0xFFFFu) << 16);
  const float wd = __uint_as_float(((e & 0x80FFu) | ((b4 & 0x7Fu) << 8)) << 16);
  return fmaf(wt, xk, fmaf(-wd, xk, f));
}


template <int MT, int NS, int NCH, int ABL = 0>   // NCH chunks: planes 0..NCH/2-1 low bytes, NCH/2.. code words
OMR_D void omra_unit(const int4 (&q)[3 * NCH / 4], uint32_t xa, uint32_t b4, float (&acc)[MT][NS][4]) {
  uint32_t x2[4];   // ABL 268435456 at MT 1: one ldmatrix x4 per chunk pair (lanes 16-31 address the next k16 step)
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    const int4 lo = q[c >> 1];
    const int4 cw = q[NCH / 2 + (c >> 2)];
    const uint32_t C = (c & 3) == 0 ? (uint32_t)cw.x : (c & 3) == 1 ? (uint32_t)cw.y : (c & 3) == 2 ? (uint32_t)cw.z
                                                                                                       : (uint32_t)cw.w;
    uint32_t a[4], xb[4];
    omr_dec<(ABL & 33554432) != 0>((c & 1) ? (uint32_t)lo.z : (uint32_t)lo.x, (c & 1) ? (uint32_t)lo.w : (uint32_t)lo.y,
                                   C, b4, a);
    if constexpr (MT == 2) {
      omr_ldsm4(xa + 32 * c, xb);
    } else if constexpr ((ABL & 268435456) != 0) {
      if ((c & 1) == 0) omr_ldsm4(xa + 32 * c, x2);
      xb[0] = x2[2 * (c & 1)];
      xb[1] = x2[2 * (c & 1) + 1];
    } else {
      omr_ldsm2b(xa + 32 * c, xb);
    }
    omr_mma(acc[0][c % NS], a[0], a[1], a[2], a[3], xb[0], xb[1]);
    if constexpr (MT == 2) omr_mma(acc[MT - 1][c % NS], a[0], a[1], a[2], a[3], xb[2], xb[3]);
  }
}

template <int MT, int OPT>
__global__ void __launch_bounds__((OPT & 512) ? 288 : (OPT & 131072) ? 512 : 256, 1)
    omr_gemv(const int4* __restrict__ img, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
             const uint32_t* __restrict__ esc, int m_arg, uint32_t b4, uint32_t live) {
  constexpr bool QK = (OPT & 131072) != 0;   // QK (A16): 16 warps per CTA, warp = 16 rows x one 256-k quarter
  constexpr int NW = QK ? 16 : 8, NT = 32 * NW;   // compute warps and threads per CTA
  constexpr int G = 128 * NW, TOK = 8 * MT, XQ = TOK * 128 / NT, XR = 1032;   // XR: x row stride in shared memory
  constexpr bool EARLY = (OPT & 4) != 0,
                 CPX = (OPT & 8) != 0,
                 XFIRST = EARLY && (OPT & 128) != 0,
                 EWITHX = (OPT & 256) != 0,
                 XWARP = (OPT & 512) != 0,
                 SPLIT = (OPT & 1024) != 0,
                 XMBAR = (OPT & 2048) != 0,
                 ELANE = (OPT & 65536) != 0,   // A16: lane-owned escape slots (no walk)
                 NOGATE = (OPT & 1048576) != 0,   // timing: unit 1 issued with unit 0 (no wait on the first word)
                 EFIX = (OPT & 524288) != 0;   // A16: escape fixes into acc between the units (none after the
  constexpr int CL = QK ? 16 : 32;   // chunks per lane (8 values each); unit 0 takes C0 of them
  constexpr int MU = (OPT & 4194304) ? 3 : (OPT & 8388608) ? 4 : 2;   // units per lane (QK: 8 + 4 + 4 or 4 x 4 chunks)
  constexpr int C0 = MU == 4 ? 4 : !SPLIT ? CL / 2 : QK ? 12 : (OPT & 4096) ? 28 : 24;
  constexpr int NQ = 3 * C0 / 4, NR = 3 * (CL - C0) / 4;
  constexpr int LQ = 2 * NQ / 3, LR = 2 * NR / 3;
  __shared__ __align__(16) __nv_bfloat16 xs[TOK * XR];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int w = blockIdx.x * NW + warp, g = lane >> 2, t = lane & 3;
  extern __shared__ __align__(16) int4 omr_w1s[];
  __shared__ __align__(8) uint64_t wbar[NW];
  __shared__ __align__(8) uint64_t xbar;
  __shared__ __align__(8) uint64_t ubar[3];   // MU > 2: units 1 .. MU - 1 landed in shared memory
  const uint32_t wbar_a = (uint32_t)__cvta_generic_to_shared(&wbar[warp]);
  const uint32_t xbar_a = (uint32_t)__cvta_generic_to_shared(&xbar);
  uint4 xr[XQ];
  uint32_t my_e = 0xFFFFFFFFu;
  if constexpr (EWITHX)   // EWITHX: the escape entry joins x's loads (one scoreboard), before the order point
    if (lane < (int)(live & 255u)) my_e = omr_lde(esc + (size_t)w * 32 + lane);
  if constexpr (!XWARP) {
#pragma unroll
    for (int i = 0; i < XQ; ++i) {
      const int c = tid + NT * i;
      xr[i] = make_uint4(0u, 0u, 0u, 0u);
      if ((c >> 7) < m_arg) xr[i] = omr_ldx(x + (size_t)c * 8);
    }
    omr_order(m_arg);
  }
  if constexpr (!EWITHX)
    if (lane < (int)(live & 255u)) my_e = omr_lde(esc + (size_t)w * 32 + lane);
  const int4* p0 = img + (size_t)w * (NQ * 32) + lane;
  int4 q[NQ];
#pragma unroll
  for (int l = LQ; l < NQ; ++l) q[l] = omr_ldw0(p0 + 32 * l);
#pragma unroll
  for (int l = 0; l < LQ; ++l) q[l] = omr_ldw0(p0 + 32 * l);
  auto store_x = [&]() {
    if constexpr (!XWARP) {
#pragma unroll
      for (int i = 0; i < XQ; ++i) {
        const int c = tid + NT * i;
        *reinterpret_cast<uint4*>(xs + (c >> 7) * XR + (c & 127) * 8) = xr[i];
      }
    }
  };
  const uint32_t first = (uint32_t)q[LQ].x;
  uint32_t z = NOGATE ? 0u : __shfl_sync(0xffffffffu, first, lane) ^ first;
  if constexpr (XFIRST && !CPX && !XWARP && MU == 2) z ^= xr[0].x & (uint32_t)(m_arg >> 31);
  const int4* p1 = img + (size_t)G * (NQ * 32) + (size_t)w * ((MU > 2 ? 3 : NR) * 32) + lane + z;
  int4 r[NR];
  // each warp issues unit 1 on its own first word, weak loads: they stay above the barrier
#pragma unroll
  for (int l = LR; l < NR; ++l) r[l] = omr_ldw0(p1 + 32 * l);
#pragma unroll
  for (int l = 0; l < LR; ++l) r[l] = omr_ldw0(p1 + 32 * l);
  store_x();
  if constexpr (!XMBAR) __syncthreads();
  constexpr int NS = MT == 2 || (OPT & 134217728) ? 4 : 8;   // OPT 134217728: 4 accumulator sets at MT 1 too
  constexpr int KP = QK ? 4 : 2;   // k parts per row group (warps v, v + 4, ...), summed by the h = 0 warp
  __shared__ __align__(16) float4 red[KP - 1][4][MT][32];
  const int h = warp >> 2, R = blockIdx.x * 4 + (warp & 3);
  float acc[MT][NS][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[n][s][i] = 0.f;
  const uint32_t xa = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)(h * 2048 / KP + ((lane >> 3) & 1) * 16 +
                      ((lane & 7) + (MT == 2 ? 8 * (lane >> 4) : 0)) * XR * 2 +
                      (MT == 1 && (OPT & 268435456) ? (lane >> 4) * 32 : 0));
  constexpr bool WALK0 = (OPT & 67108864) != 0;   // the walk and fixes before unit 0's compute (it waits there anyway)
  if constexpr (!WALK0) omra_unit<MT, NS, 2 * LQ, OPT & 302047232>(q, xa, b4 + z, acc);
  const __nv_bfloat16* xsb = reinterpret_cast<const __nv_bfloat16*>(xs);
  uint32_t hv = 0u, he[4] = {0u, 0u, 0u, 0u};
  float hx[4][2 * MT];
  uint32_t lv = (ELANE || (OPT & 32)) ? 0u : __ballot_sync(0xffffffffu, my_e != 0xFFFFFFFFu);
  while (lv) {
    const int src = __ffs(lv) - 1;
    lv &= lv - 1u;
    const uint32_t e = __shfl_sync(0xffffffffu, my_e, src);
    if (g == (int)((e >> 26) & 7u)) {
      const int k = (int)((e >> 16) & 1023u);
      float xv[2 * MT];
#pragma unroll
      for (int n = 0; n < 2 * MT; ++n) xv[n] = __bfloat162float(xsb[(8 * (n >> 1) + 2 * t + (n & 1)) * XR + k]);
      const int s = __popc(hv);
#pragma unroll
      for (int q2 = 0; q2 < 4; ++q2)
        if (s == q2) {
          he[q2] = e;
#pragma unroll
          for (int n = 0; n < 2 * MT; ++n) hx[q2][n] = xv[n];
        }
      hv = (hv << 1) | 1u;
    }
  }
  if constexpr (EFIX && !ELANE) {   // every fix now, into slot 0: unit 1's work and the tail carry none
    if (__any_sync(0xffffffffu, hv != 0u)) {
#pragma unroll
      for (int q2 = 0; q2 < 4; ++q2)
        if (hv >> q2 & 1u) {
          const bool hi = ((he[q2] >> 29) & 1u) != 0u;   // row g + 8: components 2, 3 (static indices: acc
#pragma unroll                                                  // stays in registers)
          for (int n = 0; n < MT; ++n) {
            if (hi) {
              acc[n][0][2] = omr_fix(he[q2], hx[q2][2 * n], b4, acc[n][0][2]);
              acc[n][0][3] = omr_fix(he[q2], hx[q2][2 * n + 1], b4, acc[n][0][3]);
            } else {
              acc[n][0][0] = omr_fix(he[q2], hx[q2][2 * n], b4, acc[n][0][0]);
              acc[n][0][1] = omr_fix(he[q2], hx[q2][2 * n + 1], b4, acc[n][0][1]);
            }
          }
        }
    }
    hv = 0u;
  }
  omra_unit<MT, NS, 2 * LR, OPT & 302047232>(r, xa + 64 * LQ, b4, acc);
  float c[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float f = 0.f;
#pragma unroll
      for (int s = 0; s < NS; ++s) f += acc[n][s][i];
      c[n][i] = f;
    }
  if (!ELANE && __any_sync(0xffffffffu, hv != 0u)) {
#pragma unroll
    for (int q2 = 0; q2 < 4; ++q2)
      if (hv >> q2 & 1u) {
        const int b = (int)((he[q2] >> 29) & 1u) * 2;   // row g + 8: components 2, 3
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          if (b) {
            c[n][2] = omr_fix(he[q2], hx[q2][2 * n], b4, c[n][2]);
            c[n][3] = omr_fix(he[q2], hx[q2][2 * n + 1], b4, c[n][3]);
          } else {
            c[n][0] = omr_fix(he[q2], hx[q2][2 * n], b4, c[n][0]);
            c[n][1] = omr_fix(he[q2], hx[q2][2 * n + 1], b4, c[n][1]);
          }
        }
      }
  }
  if (h && !(OPT & 16)) {
#pragma unroll
    for (int n = 0; n < MT; ++n) red[h - 1][warp & 3][n][lane] = make_float4(c[n][0], c[n][1], c[n][2], c[n][3]);
    asm volatile("bar.arrive %0, %1;" ::"r"(1 + (warp & 3)), "n"(32 * KP) : "memory");
    return;
  }
  if (!(OPT & 16)) asm volatile("bar.sync %0, %1;" ::"r"(1 + (warp & 3)), "n"(32 * KP) : "memory");
  const int odd = g & 1, row = 16 * R + (g & ~1);
#pragma unroll
  for (int n = 0; n < MT; ++n) {
    float c0 = c[n][0], c1 = c[n][1], c2 = c[n][2], c3 = c[n][3];
    if (!(OPT & 16)) {
#pragma unroll
      for (int p = 0; p < KP - 1; ++p) {
        const float4 v = red[p][warp & 3][n][lane];
        c0 += v.x;
        c1 += v.y;
        c2 += v.z;
        c3 += v.w;
      }
    }
    if constexpr ((OPT & 33554432) != 0) {   // ORD: the image holds W x 2^(2 live[15:8]); exact power-of-2 scale back
      const float osc = __uint_as_float((127u - 2u * ((live >> 8) & 255u)) << 23);
      c0 *= osc;
      c1 *= osc;
      c2 *= osc;
      c3 *= osc;
    }
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? c0 : c1, 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? c2 : c3, 4);
    const int tok = 8 * n + 2 * t + odd;
    if (tok < m_arg) {
      __nv_bfloat16* o = out + (size_t)tok * 8192 + row;
      *reinterpret_cast<__nv_bfloat162*>(o) = odd ? __floats2bfloat162_rn(s0, c1) : __floats2bfloat162_rn(c0, s0);
      *reinterpret_cast<__nv_bfloat162*>(o + 8) = odd ? __floats2bfloat162_rn(s1, c3) : __floats2bfloat162_rn(c2, s1);
    }
  }
  return;
}

template <int MT, int OPT>
static int omr_go(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, int64_t live, int64_t stream) {
  constexpr int threads = (OPT & 512) ? 288 : (OPT & 131072) ? 512 : 256;
  constexpr int dyn = (OPT & 262144) ? ((OPT & 131072) ? 16 * 6 : 8 * 12) * 512   // unit 1 in shared memory
                    : (OPT & 4194304) ? 2 * 24576 : (OPT & 8388608) ? 3 * 24576 : 0;   // units 1 .. MU - 1
  if constexpr (dyn > 0) {
    static bool set = false;   // first call (eager, at prepare): allow the dynamic shared memory
    if (!set) {
      cudaFuncSetAttribute(omr_gemv<MT, OPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
      set = true;
    }
  }
  omr_gemv<MT, OPT><<<128, threads, dyn, (cudaStream_t)stream>>>((const int4*)img, (const __nv_bfloat16*)x,
                                                                 (__nv_bfloat16*)out, (const uint32_t*)esc, m,
                                                                 (uint32_t)b4, (uint32_t)live);
  return (int)cudaGetLastError();
}
template <int OPT>
static int omr_run(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, int64_t live, int64_t stream) {
  if (m < 1 || m > 16) return -1;
  if (m <= 8 && !(OPT & 64)) return omr_go<1, OPT>(img, x, out, esc, m, b4, live, stream);
  return omr_go<2, OPT>(img, x, out, esc, m, b4, live, stream);
}
int omr_launch(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, int64_t live, int64_t stream) {
  return omr_run<@@OPT@@>(img, x, out, esc, m, b4, live, stream);
}

'''
_OMR_STATE={}
def _omr_pack(w,a16=None,split=None):
 n,k=w.shape
 a16=_OMR_OPT&2 if a16 is None else a16
 split=_OMR_OPT if split is None else split
 qk=bool(a16 and split&131072)
 elane=bool(a16 and split&65536)
 mu=(4 if split&8388608 else 3 if split&4194304 else 0)if qk else 0
 ordc=bool(a16 and split&33554432)
 split=0 if not split&1024 else 12 if qk else 28 if split&4096 else 24
 G,dev=(2*n//8 if qk else n//8),w.device
 CU=8 if qk else 16
 NL=CU//2
 v=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hist=torch.bincount(((v>>8)&127).flatten(),minlength=128).cpu()
 base=int(torch.stack([hist[b:b+8].sum()for b in range(121)]).argmax())
 dl=0
 if ordc:
  dl=(8-base%8)%8
  if base+dl>112:
   raise ValueError("omr: OR decode needs the window base <= 112")
  ws=(w.float()*2.0**(2*dl)).to(torch.bfloat16)
  if not bool(torch.isfinite(ws).all())or not torch.equal(ws.float()*2.0**(-2*dl),w.float()):
   raise ValueError("omr: the scaled weights are not exact")
  v=ws.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
  base+=dl
 u=torch.arange(2,device=dev).view(2,1,1,1,1)
 g=torch.arange(G,device=dev).view(1,G,1,1,1)
 ln=torch.arange(32,device=dev).view(1,1,32,1,1)
 c=torch.arange(CU,device=dev).view(1,1,1,CU,1)
 j=torch.arange(8,device=dev).view(1,1,1,1,8)
 shape=(2,G,32,CU,8)
 if qk:
  rin=(ln>>2)+8*((j>>1)&1)
  rows=(16*(4*(g>>4)+(g&3))+rin).expand(shape)
  ks=(256*((g>>2)&3)+128*u+16*c+8*(j>>2)+2*(ln&3)+(j&1)).expand(shape)
 elif a16:
  rin=(ln>>2)+8*((j>>1)&1)
  rows=(16*(4*(g>>3)+(g&3))+rin).expand(shape)
  ks=(512*((g>>2)&1)+256*u+16*c+8*(j>>2)+2*(ln&3)+(j&1)).expand(shape)
 else:
  rows=(8*g+(ln>>2)).expand(shape)
  ks=(512*u+32*c+8*(j>>1)+2*(ln&3)+(j&1)).expand(shape)
 V=v[rows,ks]
 del rows
 s=(V>>15)&1
 d=((V>>8)&127)-base
 inwin=(d>=0)&(d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 code=(s[...,:4]<<7)|(d[...,4:]<<4)|(s[...,4:].roll(1,dims=-1)<<3)|d[...,:4]
 lo=(V&255).to(torch.uint8).reshape(2,G,32,NL,16).permute(0,1,3,2,4)
 cp=code.to(torch.uint8).reshape(2,G,32,CU//4,16).permute(0,1,3,2,4)
 img=torch.cat([lo,cp],dim=2).contiguous()
 cb=img[:,:,NL:].permute(0,1,3,2,4).reshape(2,G,32,CU,4).to(torch.int32)
 rot=((cb>>4)|(cb.roll(-1,dims=-1)<<4))&0xFF
 hi=torch.cat([((cb&0x87)+base),((rot&0x87)+base)],dim=-1)
 lob=img[:,:,:NL].permute(0,1,3,2,4).reshape(2,G,32,CU,8).to(torch.int32)
 want=torch.where(inwin,V,(V&0x80FF)|(base<<8))
 if base>120 or not torch.equal((hi<<8)|lob,want):
  raise ValueError("omr: the image does not decode to the weights")
 del cb,rot,hi,lob,want,s,d,code,lo,cp
 eu,eg,el,ec,ej=(~inwin).nonzero().unbind(1)
 if qk:
  kk=256*((eg>>2)&3)+128*eu+16*ec+8*(ej>>2)+2*(el&3)+(ej&1)
  rw=(el>>2)+8*((ej>>1)&1)
 elif a16:
  kk=512*((eg>>2)&1)+256*eu+16*ec+8*(ej>>2)+2*(el&3)+(ej&1)
  rw=(el>>2)+8*((ej>>1)&1)
 else:
  kk=512*eu+32*ec+8*(ej>>1)+2*(el&3)+(ej&1)
  rw=el>>2
 entry=V[eu,eg,el,ec,ej]|(kk<<16)|(rw<<26)
 order=torch.argsort(eg*8192+kk*8+rw)
 gs=eg[order]
 rank=torch.arange(len(gs),device=dev)-torch.searchsorted(gs,gs)
 esc=torch.full((G,32),-1,dtype=torch.int32,device=dev)
 if len(gs):
  if int(rank.max())>=32:
   raise ValueError("omr: an escape list overflows")
  if int(torch.bincount(eg*8+(rw&7)if a16 else eg*4+(rw>>1)).max())>4:
   raise ValueError("omr: more than 4 escapes on one lane")
  if elane:
   key=eg*8+(rw&7)
   order=torch.argsort(key*8192+kk)
   ks_=key[order]
   slot=torch.arange(len(ks_),device=dev)-torch.searchsorted(ks_,ks_)
   esc.fill_(-1)
   esc[eg[order],(rw[order]&7)*4+slot]=entry[order].to(torch.int32)
  else:
   esc[gs,rank]=entry[order].to(torch.int32)
 max_esc=32 if elane else int((esc!=-1).sum(1).max())
 if split or mu:
  loc=img[:,:,:NL].reshape(2,G,NL,32,2,8).permute(1,3,0,2,4,5).reshape(G,32,2*CU,8)
  cdc=img[:,:,NL:].reshape(2,G,CU//4,32,4,4).permute(1,3,0,2,4,5).reshape(G,32,2*CU,4)
  def planes(c0,c1):
   lo_p=loc[:,:,c0:c1].reshape(G,32,(c1-c0)//2,16).permute(0,2,1,3)
   cd_p=cdc[:,:,c0:c1].reshape(G,32,(c1-c0)//4,16).permute(0,2,1,3)
   return torch.cat([lo_p,cd_p],dim=1).contiguous().view(-1)
  bounds=(0,4,8,12,16)if mu==4 else(0,8,12,16)if mu==3 else(0,split,2*CU)
  return(torch.cat([planes(a,b)for a,b in zip(bounds,bounds[1:])]),esc,base,max_esc,int(len(gs)),max_esc|dl<<8)
 return img.view(-1),esc,base,max_esc,int(len(gs)),max_esc|dl<<8
def _omr_plan(w):
 if "plan"in _OMR_STATE:
  return _OMR_STATE["plan"]
 ext=_omr_build()
 img,esc,base,max_esc,n_esc,live=_omr_pack(w)
 b4=base*0x01010101
 plan={"wp":img,"esc":esc,"fmt":1,"max_esc":max_esc,"rows":8192}
 def launch(x,out):
  return ext.omr_launch(img.data_ptr(),x.data_ptr(),out.data_ptr(),esc.data_ptr(),int(x.shape[0]),b4,
   live,torch.cuda.current_stream().cuda_stream)
 errs=[]
 K=w.shape[1]
 for mm in(8,16):
  eye=torch.eye(K,dtype=torch.bfloat16,device=w.device).view(K//mm,mm,K)
  outs=torch.empty((K//mm,mm,w.shape[0]),dtype=torch.bfloat16,device=w.device)
  for i in range(K//mm):
   if launch(eye[i],outs[i])!=0:
    raise ValueError("omr: launch failed")
  exact=torch.equal(outs.view(K,-1),w.t())
  if not exact and _OMR_OPT&524288:
   tol=float(w.float().abs().max())*2.0**-20
   exact=bool(((outs.view(K,-1).float()-w.t().float()).abs()<=tol).all())
  if not exact:
   bad=int((outs.view(K,-1)!=w.t()).any(1).sum())
   raise ValueError("omr: m%d one-hot columns not exact (%d of %d differ)"%(mm,bad,K))
  del eye,outs
  xo=torch.zeros((mm,K),dtype=torch.bfloat16,device=w.device)
  oz=torch.empty((mm,w.shape[0]),dtype=torch.bfloat16,device=w.device)
  launch(xo,oz)
  if bool(oz.any()):
   raise ValueError("omr: zero input not zero")
  gen=torch.Generator(device=w.device).manual_seed(4111+mm)
  for scale in(1.0,30.0):
   xr=torch.randn((mm,K),generator=gen,device=w.device)
   xr[:,::53]*=scale
   xr=xr.to(torch.bfloat16)
   ref=(xr.double()@w.double().T).to(torch.bfloat16).double()
   out=torch.empty((mm,w.shape[0]),dtype=torch.bfloat16,device=w.device)
   if launch(xr,out)!=0:
    raise ValueError("omr: launch failed")
   err=float((out.double()-ref).norm()/ref.norm())
   if not bool(torch.isfinite(out).all())or not err<=_OMR_TOL:
    raise ValueError("omr: m%d random rel L2 %.3g > %.3g"%(mm,err,_OMR_TOL))
   errs.append(err)
 note="mode=%s base=%d dl=%d escapes=%d max_esc=%d random_rel_l2=%s"%(
  _OMR_MODE,base,live>>8,n_esc,max_esc,",".join("%.4g"%e for e in errs)or "skipped")
 _OMR_STATE["plan"]=(plan,launch,note)
 return _OMR_STATE["plan"]
def _omr_entry(weights,m):
 w=weights["o"]
 if(tuple(w.shape)!=(8192,1024)or w.dtype!=torch.bfloat16 or not w.is_cuda
  or torch.cuda.get_device_capability(w.device)!=(9,0)):
  return None
 try:
  plan,launch,note=_omr_plan(w)
  entry=_v51_sel_stream_entry("omr","o",m,launch,plan,8192,1024,True)
  print("OMR o%d %s"%(m,note),flush=True)
  return entry
 except Exception as exc:
  if _v51_sel_is_fatal(exc):
   raise
  _OMR_STATE["plan"]=None
  print("OKC FALLBACK s%d omr refused: %s: %s"%(16 if m==8 else 6,type(exc).__name__,str(exc)[:200]),flush=True)
  return None
def _omr_cells_o8(weights):
 part=_v51_sel_cells_v18s(weights)
 entry=_omr_entry(weights,8)
 if entry is not None:
  part[("o",8)]=entry
 return part
def _omr_cells_o16(weights):
 entry=None if _OMR_STATE.get("plan",0)is None else _omr_entry(weights,16)
 _OMR_STATE.clear()
 return{("o",16):entry}if entry is not None else{}
_V51_SEL_BUILDERS=(("v18s_pool1_o8",_omr_cells_o8),("o1_smallm2",_o1rk_cells),("qkv16_b2q",_v51_sel_cells_qkv16),
 ("pool16_unpool16_cpssm",_v51_sel_cells_cpssm),("qkv32_m32x",_v51_sel_cells_qkv32),("xvj_sk2",_xvj_sel_cells_sk2),
 ("xvj_cgemv",_xvj_sel_cells_cgemv),("qkv8_bundle",_v51_sel_cells_qkv8),("pool8_smallm2",_v51_sel_cells_pool8),
 ("unpool8_smtrace8",_v51_sel_cells_unpool8),("m16trace_o16",_omr_cells_o16),)
_s15_guard_parent_prepare=prepare
def prepare(weights):
 state=_s15_guard_parent_prepare(weights)
 entry=state.get("selected",{}).get(("qkv_gate",8))
 if entry is None or "fesc"not in entry.get("banks",{}):
  print("OKC FALLBACK s15 ESHR escape-guard admission refused",flush=True)
 return state
_OMR32_OPT=788627458
_OMR32_CUDA = r'''




OMR_D void omr32_unit0_fold(const int4 (&q)[6], uint32_t xa, uint32_t b4, float (&acc)[4][2][4]) {
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int4 lo = q[k >> 1], cw = q[4 + (k >> 2)];
    const uint32_t code = (k & 3) == 0 ? (uint32_t)cw.x : (k & 3) == 1 ? (uint32_t)cw.y :
                          (k & 3) == 2 ? (uint32_t)cw.z : (uint32_t)cw.w;
    uint32_t a[4], b0[4], b1[4];
    omr_dec<true>((k & 1) ? (uint32_t)lo.z : (uint32_t)lo.x,
                  (k & 1) ? (uint32_t)lo.w : (uint32_t)lo.y, code, b4, a);
    omr_ldsm4(xa + 32 * k, b0);
    omr_ldsm4(xa + 32 * k + 16 * 2064, b1);
    if (k == 7) {
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][0][i] += acc[n][1][i];
    }
    const int slot = k == 7 ? 0 : k % 2;
    omr_mma(acc[0][slot], a[0], a[1], a[2], a[3], b0[0], b0[1]);
    omr_mma(acc[1][slot], a[0], a[1], a[2], a[3], b0[2], b0[3]);
    omr_mma(acc[2][slot], a[0], a[1], a[2], a[3], b1[0], b1[1]);
    omr_mma(acc[3][slot], a[0], a[1], a[2], a[3], b1[2], b1[3]);
  }
}

OMR_D void omr32_late_primed(const int4 (&q)[6], uint32_t xa, uint32_t b4, float (&c)[4][1][4],
                              const uint32_t (&xlo)[8][4], const uint32_t (&xhi)[8][4]) {
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int4 lo = q[k >> 1], cw = q[4 + (k >> 2)];
    const uint32_t code = (k & 3) == 0 ? (uint32_t)cw.x : (k & 3) == 1 ? (uint32_t)cw.y :
                          (k & 3) == 2 ? (uint32_t)cw.z : (uint32_t)cw.w;
    uint32_t a[4], b0[4], b1[4];
    omr_dec<true>((k & 1) ? (uint32_t)lo.z : (uint32_t)lo.x,
                  (k & 1) ? (uint32_t)lo.w : (uint32_t)lo.y, code, b4, a);
    if (k < 8) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        b0[j] = xlo[k][j];
        b1[j] = xhi[k][j];
      }
    }
    omr_mma(c[0][0], a[0], a[1], a[2], a[3], b0[0], b0[1]);
    omr_mma(c[1][0], a[0], a[1], a[2], a[3], b0[2], b0[3]);
    omr_mma(c[2][0], a[0], a[1], a[2], a[3], b1[0], b1[1]);
    omr_mma(c[3][0], a[0], a[1], a[2], a[3], b1[2], b1[3]);
  }
}

template <int OPT>
__global__ void __launch_bounds__(512, 1)
    omr32_gemv(const int4* __restrict__ img, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
               const uint32_t* __restrict__ esc, int m_arg, uint32_t b4, uint32_t live) {
  constexpr bool FOLD = OPT == 788627458, PRIME = FOLD;
  constexpr int NS = (OPT & 2) ? 2 : 1;
  constexpr bool NOESC = (OPT & 1024) != 0,   // probe: no escape walk
                 NORED = (OPT & 2048) != 0,   // probe: no 4-way reduce (every quarter warp stores alone: wrong)
                 WALK0 = (OPT & 16384) != 0,   // escape fixes before unit 0's compute (the warp waits there anyway)
                 RSE = (OPT & 32768) != 0,   // reduce-scatter epilogue: quarter warp h reduces and stores token tile h
                 STAG = (OPT & (65536 | 131072)) != 0,   // warp w issues unit 0 w x D cycles after entry (D 48 / 160)
                 XBAR = STAG || (OPT & 262144) != 0,   // x stored and the CTA barrier before the gate
                 ESHR_END = (OPT & 1048576) != 0;   // ESHR after unit 1's compute (else where the walk sits)
  constexpr int STAG_D = (OPT & 131072) ? 160 : 48;
  static_assert(!(RSE && NORED), "RSE replaces the reduce");
  constexpr int NW = 16, NT = 512, G = 128 * NW, XQ = 32 * 128 / NT, XR = 1032, NQ = 6, NR = 6, LQ = 4, LR = 4;
  extern __shared__ __align__(16) __nv_bfloat16 omr32_xs[];   // 32 token rows x XR (dynamic: 66,048 B)
  __shared__ __align__(16) float4 red[RSE ? 4 : 3][4][4][32];
  __nv_bfloat16* const xs = omr32_xs;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int w = blockIdx.x * NW + warp, g = lane >> 2, t = lane & 3;
  uint32_t my_e = 0xFFFFFFFFu;   // the escape entry joins x's loads (one scoreboard), before the order point
  if (lane < (int)(live & 255u)) my_e = omr_lde(esc + (size_t)w * 32 + lane);
  uint4 xr[XQ];
#pragma unroll
  for (int i = 0; i < XQ; ++i) {
    const int c = tid + NT * i;
    xr[i] = make_uint4(0u, 0u, 0u, 0u);
    if ((c >> 7) < m_arg) xr[i] = omr_ldx(x + (size_t)c * 8);
  }
  omr_order(m_arg);
  if constexpr (STAG) {   // the SM's request stream warp-ordered: warp w's unit 0 lands before warp w + 1's
    const long long t0 = clock64();
    while (clock64() - t0 < (long long)(warp * STAG_D)) {
    }
  }
  const int4* p0 = img + (size_t)w * (NQ * 32) + lane;
  int4 q[NQ];
#pragma unroll
  for (int l = LQ; l < NQ; ++l) q[l] = omr_ldw0(p0 + 32 * l);
#pragma unroll
  for (int l = 0; l < LQ; ++l) q[l] = omr_ldw0(p0 + 32 * l);
  auto store_x = [&]() {
#pragma unroll
    for (int i = 0; i < XQ; ++i) {
      const int c = tid + NT * i;
      *reinterpret_cast<uint4*>(xs + (c >> 7) * XR + (c & 127) * 8) = xr[i];
    }
  };
  if constexpr (XBAR) {
    store_x();
    __syncthreads();
  }
  uint32_t first = (uint32_t)q[LQ].x;
  if constexpr (XBAR)   // a word of xs keeps the gate below the barrier (ptxas hoists the SHFL otherwise)
    first ^= reinterpret_cast<const uint32_t*>(xs)[tid] & (uint32_t)(m_arg >> 31);
  uint32_t z = __shfl_sync(0xffffffffu, first, lane) ^ first;   // 0; unit 1 issues on unit 0's first code word
  if constexpr (!XBAR) z ^= xr[0].x & (uint32_t)(m_arg >> 31);  // x-first: x's wait sits before unit 1's issue
  const int4* p1 = img + (size_t)G * (NQ * 32) + (size_t)w * (NR * 32) + lane + z;
  int4 r[NR];
#pragma unroll
  for (int l = LR; l < NR; ++l) r[l] = omr_ldw0(p1 + 32 * l);
#pragma unroll
  for (int l = 0; l < LR; ++l) r[l] = omr_ldw0(p1 + 32 * l);
  const int h = warp >> 2, R = blockIdx.x * 4 + (warp & 3);
  float acc[4][NS][4];
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[n][s][i] = 0.f;
  const uint32_t xa = (uint32_t)__cvta_generic_to_shared(xs) +
                      (uint32_t)(h * 512 + ((lane >> 3) & 1) * 16 + ((lane & 7) + 8 * (lane >> 4)) * XR * 2);
  auto walk = [&]() {   // escape fixes into acc[.][0] (row g: components 0, 1; row g + 8: 2, 3)
    uint32_t lv = NOESC ? 0u : __ballot_sync(0xffffffffu, my_e != 0xFFFFFFFFu);
    while (lv) {
      const int src = __ffs(lv) - 1;
      lv &= lv - 1u;
      const uint32_t e = __shfl_sync(0xffffffffu, my_e, src);
      if (g == (int)((e >> 26) & 7u)) {
        const int k = (int)((e >> 16) & 1023u);
        const bool hi = ((e >> 29) & 1u) != 0u;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float x0 = __bfloat162float(xs[(8 * n + 2 * t) * XR + k]);
          const float x1 = __bfloat162float(xs[(8 * n + 2 * t + 1) * XR + k]);
          acc[n][0][0] = omr_fix(e, hi ? 0.f : x0, b4, acc[n][0][0]);
          acc[n][0][1] = omr_fix(e, hi ? 0.f : x1, b4, acc[n][0][1]);
          acc[n][0][2] = omr_fix(e, hi ? x0 : 0.f, b4, acc[n][0][2]);
          acc[n][0][3] = omr_fix(e, hi ? x1 : 0.f, b4, acc[n][0][3]);
        }
      }
    }
  };
  omr32_unit0_fold(q, xa, b4 + z, acc);
  uint32_t xlo[8][4], xhi[8][4];
  if constexpr (PRIME) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      omr_ldsm4(xa + 256 + 32 * k, xlo[k]);
      omr_ldsm4(xa + 256 + 32 * k + 16 * 2064, xhi[k]);
    }
  }
  if constexpr (!WALK0 && !ESHR_END) walk();
  float late[4][1][4];
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) late[n][0][i] = acc[n][0][i];
  omr32_late_primed(r, xa + 256, b4, late, xlo, xhi);
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[n][0][i] = late[n][0][i];
  float c[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      c[n][i] = acc[n][0][i];
    }
  const float osc = __uint_as_float((127u - 2u * ((live >> 8) & 255u)) << 23);   // the image holds W x 2^(2 dl)
  if constexpr (RSE) {   // every quarter warp parks its partial, then warp h finishes token tile h
#pragma unroll
    for (int n = 0; n < 4; ++n) red[h][warp & 3][n][lane] = make_float4(c[n][0], c[n][1], c[n][2], c[n][3]);
    asm volatile("bar.sync %0, %1;" ::"r"(1 + (warp & 3)), "n"(128) : "memory");
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float4 v = red[p][warp & 3][h][lane];
      c0 += v.x;
      c1 += v.y;
      c2 += v.z;
      c3 += v.w;
    }
    c0 *= osc;
    c1 *= osc;
    c2 *= osc;
    c3 *= osc;
    const int token = 8 * h + 2 * t;
    const int channel = 16 * R + 2 * g;
    if (token + 1 < m_arg) {
      __nv_bfloat16* dst = out + (size_t)token * 8192 + channel;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c0, c2);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8192) = __floats2bfloat162_rn(c1, c3);
    } else if (token < m_arg) {
      __nv_bfloat16* dst = out + (size_t)token * 8192 + channel;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c0, c2);
    }
    return;
  }
  const int odd = g & 1, row = 16 * R + (g & ~1);
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    float c0 = c[n][0], c1 = c[n][1], c2 = c[n][2], c3 = c[n][3];
#pragma unroll
    for (int p = 0; p < (NORED ? 0 : 3); ++p) {
      const float4 v = red[p][warp & 3][n][lane];
      c0 += v.x;
      c1 += v.y;
      c2 += v.z;
      c3 += v.w;
    }
    c0 *= osc;
    c1 *= osc;
    c2 *= osc;
    c3 *= osc;
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? c0 : c1, 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? c2 : c3, 4);
    const int tok = 8 * n + 2 * t + odd;
  }
}

template <int OPT>
static int omr32_go(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, int64_t live, int64_t stream) {
  constexpr int dyn = 32 * 1032 * 2;   // x staging: 32 tokens x 1032 bf16
  static bool set = false;   // first call (eager, at prepare): allow the dynamic shared memory
  if (!set) {
    const cudaError_t e = cudaFuncSetAttribute(omr32_gemv<OPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
    if (e != cudaSuccess) return (int)e;
    set = true;
  }
  omr32_gemv<OPT><<<128, 512, dyn, (cudaStream_t)stream>>>((const int4*)img, (const __nv_bfloat16*)x,
                                                           (__nv_bfloat16*)out, (const uint32_t*)esc, m,
                                                           (uint32_t)b4, (uint32_t)live);
  return (int)cudaGetLastError();
}
int omr32_launch(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, int64_t live, int64_t stream) {
  if (m < 17 || m > 32) return -1;
  return omr32_go<@@OPT32@@>(img, x, out, esc, m, b4, live, stream);
}
'''
_OMR_CPP=_OMR_CPP+("int omr32_launch(int64_t img, int64_t x, int64_t out, int64_t esc, int m, int64_t b4, "
 "int64_t live, int64_t stream);\n")
_OMR_CUDA=_OMR_CUDA+_OMR32_CUDA.replace("@@OPT32@@",str(int(_OMR32_OPT)))
def _omr_build():
 src=_OMR_CUDA.replace("@@OPT@@",str(int(_OMR_OPT)))
 name="omr_r30f_%s_%s"%(_OMR_MODE,hashlib.sha1(src.encode()).hexdigest()[:10])
 ext=load_inline(name,_OMR_CPP,cuda_sources=src,functions=["omr_launch","omr32_launch"],
  extra_cuda_cflags=["-O3","-lineinfo"],no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
 _OMR_STATE["ext"]=ext
 return ext
_omr32_pack_parent=_omr_pack
def _omr_pack(w,a16=None,split=None):
 res=_omr32_pack_parent(w,a16,split)
 if a16 is None and split is None:
  _OMR_STATE["pack"]=res
 return res
def _omr32_pair_pack(w):
 row=torch.arange(w.shape[0],device=w.device)
 logical=(row//16)*16+2*(row%8)+(row%16)//8
 return _omr32_pack_parent(w.index_select(0,logical))
def _omr32_entry(weights):
 w=weights["o"]
 opt=int(_OMR_OPT)
 if not(opt&2 and opt&131072 and opt&33554432)or opt&(1024|65536|4194304|8388608|1):
  raise ValueError("omr32: the image mode is not A16 + QK + OR decode with two units")
 if _OMR_STATE.get("plan")is None or "ext"not in _OMR_STATE or "pack"not in _OMR_STATE:
  raise ValueError("omr32: no omr plan (the o8 cell refused)")
 ext=_OMR_STATE["ext"]
 img,esc,base,max_esc,n_esc,live=_omr32_pair_pack(w)
 b4=base*0x01010101
 plan={"wp":img,"esc":esc,"fmt":1,"max_esc":max_esc,"rows":8192}
 def launch(x,out):
  return ext.omr32_launch(img.data_ptr(),x.data_ptr(),out.data_ptr(),esc.data_ptr(),int(x.shape[0]),b4,
   live,torch.cuda.current_stream().cuda_stream)
 errs=[]
 K,mm=w.shape[1],32
 eye=torch.eye(K,dtype=torch.bfloat16,device=w.device).view(K//mm,mm,K)
 outs=torch.empty((K//mm,mm,w.shape[0]),dtype=torch.bfloat16,device=w.device)
 for i in range(K//mm):
  if launch(eye[i],outs[i])!=0:
   raise ValueError("omr32: launch failed")
 tol=float(w.float().abs().max())*2.0**-20
 if not bool(((outs.view(K,-1).float()-w.t().float()).abs()<=tol).all()):
  bad=int((outs.view(K,-1)!=w.t()).any(1).sum())
  raise ValueError("omr32: m32 one-hot columns not exact (%d of %d differ)"%(bad,K))
 del eye,outs
 xo=torch.zeros((mm,K),dtype=torch.bfloat16,device=w.device)
 oz=torch.empty((mm,w.shape[0]),dtype=torch.bfloat16,device=w.device)
 if launch(xo,oz)!=0 or bool(oz.any()):
  raise ValueError("omr32: zero input not zero")
 gen=torch.Generator(device=w.device).manual_seed(4143)
 for m_try in(32,17,25):
  for scale in(1.0,30.0):
   xr=torch.randn((m_try,K),generator=gen,device=w.device)
   xr[:,::53]*=scale
   xr=xr.to(torch.bfloat16)
   ref=(xr.double()@w.double().T).to(torch.bfloat16).double()
   out=torch.empty((m_try,w.shape[0]),dtype=torch.bfloat16,device=w.device)
   if launch(xr,out)!=0:
    raise ValueError("omr32: launch failed")
   err=float((out.double()-ref).norm()/ref.norm())
   if not bool(torch.isfinite(out).all())or not err<=_OMR_TOL:
    raise ValueError("omr32: m%d random rel L2 %.3g > %.3g"%(m_try,err,_OMR_TOL))
   errs.append(err)
 entry=_v51_sel_stream_entry("omr32","o",32,launch,plan,8192,1024,True)
 entry["ab_base"]=lambda x,f=entry["call"]:(f(x),f(x))[1]
 entry["omr32_keep_base"]=True
 print("OMR32 o32 opt=%d force=1 base=%d dl=%d escapes=%d max_esc=%d random_rel_l2=%s"%(
  _OMR32_OPT,base,live>>8,n_esc,max_esc,",".join("%.4g"%e for e in errs)or "skipped"),flush=True)
 return entry
_omr32_sk2_parent=_xvj_sel_cells_sk2
def _omr32_cells_sk2(weights):
 out=_omr32_sk2_parent(weights)
 try:
  entry=_omr32_entry(weights)
 except Exception as exc:
  if _v51_sel_is_fatal(exc):
   raise
  print("OKC FALLBACK s11 omr32 refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
  return out
 sk2=out.get(("o",32))
 if sk2 is not None:
  try:
   w=weights["o"]
   ev=torch.zeros(32*1024*1024,dtype=torch.int32,device=w.device)
   fo=torch.empty((),dtype=torch.int64,device=w.device)
   ratio,us_a,us_b=_v51_ab(entry["call"],sk2["call"],w,32,ev,fo)
   print("OMR32 AB vs %s: ratio %.4f omr32 %.3f us sk2 %.3f us"%(sk2.get("name"),ratio,us_a,us_b),flush=True)
   del ev,fo
  except Exception as exc:
   if _v51_sel_is_fatal(exc):
    raise
   print("OMR32 AB failed: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
 out[("o",32)]=entry
 return out
_V51_SEL_BUILDERS=tuple((tag,_omr32_cells_sk2 if tag=="xvj_sk2"else fn)for tag,fn in _V51_SEL_BUILDERS)
_omr32_o32_base_parent=_xvj_o32_base
def _xvj_o32_base(candidates,codecs,routes,selected,weights,refused):
 entry=codecs.get(("o",32))
 keep=entry["ab_base"]if entry is not None and entry.get("omr32_keep_base")else None
 _omr32_o32_base_parent(candidates,codecs,routes,selected,weights,refused)
 if keep is not None:
  entry["ab_base"]=keep
_omr32_prepare_parent=prepare
def prepare(weights):
 state=_omr32_prepare_parent(weights)
 entry=state.get("selected",{}).get(("o",32))if isinstance(state,dict)else None
 if entry is None or entry.get("family")!="omr32":
  print("OKC FALLBACK s11 omr32 not selected (route %s)"%(None if entry is None else entry.get("name")),flush=True)
 return state
_TRY1_SCORED_M=(1,8,16,32,128,256)
_try1_parent_prepare=prepare
_try1_parent_kernel=kernel_fn
def _try1_admit_range(state,nearby,refused,layer,scored_key,ms):
 ent=state.get("selected",{}).get(scored_key)
 if ent is None:
  refused.append("%s:scored-missing"%layer)
  return
 call=ent.get("call")
 if call is None:
  refused.append("%s:no-call"%layer)
  return
 w=state["weights"][layer]
 for m in ms:
  try:
   n=_v51_n(layer,m,w)
   ws=w if n==w.shape[0]else w[:n]
   _v51_validate(call,ws,int(m),layer)
   nearby[(layer,int(m))]=call
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   refused.append("%s%d:%s"%(layer,int(m),type(exc).__name__))
def prepare(weights):
 state=_try1_parent_prepare(weights)
 t1=_v51_time.perf_counter()
 nearby={}
 refused=[]
 try:
  if("qkv_gate",4)in state["routes"]:
   qcall=state["routes"][("qkv_gate",4)]
   for m in(2,3,4,5,6,7):
    nearby[("qkv_gate",m)]=qcall
  else:
   refused.append("qkv2-7:parent-refused")
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  refused.append("qkv2-7:%s"%type(exc).__name__)
 _try1_admit_range(state,nearby,refused,"pooler",("pooler",8),(2,3,4,5,6,7))
 _try1_admit_range(state,nearby,refused,"unpooler",("unpooler",8),(2,3,4,5,6,7))
 if("o",8)in state.get("selected",{}):
  _try1_admit_range(state,nearby,refused,"o",("o",8),(2,3,4,5,6,7))
 elif("o",16)in state.get("selected",{}):
  _try1_admit_range(state,nearby,refused,"o",("o",16),(2,3,4,5,6,7))
 else:
  refused.append("o:scored-missing")
 _try1_admit_range(state,nearby,refused,"pooler",("pooler",16),tuple(range(9,16)))
 _try1_admit_range(state,nearby,refused,"unpooler",("unpooler",16),tuple(range(9,16)))
 o_call=state.get("routes",{}).get(("o",12))
 if o_call is None:
  o_call=state.get("selected",{}).get(("o",32),{}).get("general_call")
 if o_call is None:
  refused.append("o9-63:parent-refused")
 else:
  ow=state["weights"]["o"]
  for m in[m for m in range(9,32)if m not in(12,16)]:
   try:
    _v51_validate(o_call,ow,int(m),"o")
    nearby[("o",int(m))]=o_call
   except Exception as exc:
    if _v51_fatal(exc):
     raise
    refused.append("o%d:%s"%(int(m),type(exc).__name__))
 state["nearby_try2b"]=nearby
 state["nearby_try2b_refused"]=tuple(refused)
 dt=_v51_time.perf_counter()-t1
 adm=",".join("%s:%d"%(layer,m)for layer,m in sorted(nearby))or "-"
 print("V51 nearby-try2b admitted=%s refused=%s extra_prepare=%.3fs"%(adm,",".join(refused)or "-",dt),flush=True)
 return state
def kernel_fn(data,state):
 x=data["x"]
 cfg=data["config"]
 m=int(x.shape[0])
 if m in _TRY1_SCORED_M:
  return _try1_parent_kernel(data,state)
 layer=cfg["layer"]
 if layer=="qkv_gate"and 17<=m<=31:
  w=state["weights"][layer]
  return F.linear(x,w[:cfg["n"]])
 fn=state.get("nearby_try2b",{}).get((layer,m))
 if fn is not None:
  w=state["weights"][layer]
  try:
   expected_n=_v51_n(layer,m,w)
  except Exception:
   return _try1_parent_kernel(data,state)
  if(cfg["n"]==expected_n and x.shape[1]==w.shape[1]and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
   return fn(x)
 return _try1_parent_kernel(data,state)
_NB_SCORED_M=(1,8,16,32,128,256)
_NB_LT_WORKSPACE_BYTES=32<<20
_NB_ROUNDS=12
_NB_MARGIN=0.97
_NB_GATE=int(100e-6*1.98e9)
_NB_BANDS=(("qkv_gate",33,127,{"lth":(),"m128":True,"lt256":False}),
 ("qkv_gate",129,255,{"lth":((0,3),(3,1)),"m128":False,"lt256":True}),
 ("pooler",33,127,{"lth":((3,4),(0,1)),"m128":True,"lt256":False}),
 ("pooler",129,255,{"lth":((3,4),(0,2)),"m128":False,"lt256":True}),
 ("unpooler",33,127,{"lth":((3,4),),"m128":False,"lt256":False}),
 ("unpooler",129,255,{"lth":((3,2),),"m128":False,"lt256":True}))
_nb_parent_prepare=prepare
_nb_parent_kernel=kernel_fn
def _nb_launch_of(call):
 code=getattr(call,"__code__",None)
 if code is None or not call.__closure__:
  return None
 return dict(zip(code.co_freevars,(c.cell_contents for c in call.__closure__))).get("launch")
def _nb_validate(fn,w,m,layer,bitwise):
 if bitwise:
  _v51_validate(fn,w,m,layer)
  return
 samples=_v51_inputs(m,w.shape[1],w.device)
 x=samples[0].clone()
 fn(x)
 torch.cuda.synchronize()
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  captured=fn(x)
 for sample in samples:
  x.copy_(sample)
  _v51_check(fn(x),sample,w,layer)
  for _ in range(3):
   graph.replay()
   torch.cuda.synchronize()
   _v51_check(captured,sample,w,layer)
 del graph,captured,samples,x
def _nb_time(fns,x,flush,flush_out):
 for fn in fns:
  fn(x)
 torch.cuda.synchronize()
 events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))for _ in fns]
 times=[[]for _ in fns]
 names=list(range(len(fns)))
 for run in range(_NB_ROUNDS):
  shift=run%len(names)
  order=names[shift:]+names[:shift]
  if(run//len(names))%2:
   order=order[::-1]
  for i in order:
   torch.cuda._sleep(_NB_GATE)
   torch.sum(flush,dim=0,out=flush_out)
   events[i][0].record()
   fns[i](x)
   events[i][1].record()
  torch.cuda.synchronize()
  for i in names:
   times[i].append(events[i][0].elapsed_time(events[i][1])*1000.0)
 if any(t<=0 or not _v51_math.isfinite(t)for seq in times for t in seq):
  raise ValueError("nearby invalid timing")
 return[_v51_mid([a/b for a,b in zip(times[i],times[0])])for i in names],[_v51_mid(t)for t in times]
def _nb_pad_call(route,mp,k,dev):
 zeros=torch.zeros((mp-1,k),dtype=torch.bfloat16,device=dev)
 def call(x):
  m=x.shape[0]
  return route(torch.cat((x,zeros[:mp-m]),0))[:m]
 return call
def _nb_m128_call(p):
 n=p["n"]
 def call(x):
  out=torch.empty((x.shape[0],n),dtype=torch.bfloat16,device=x.device)
  rc=_m128_run(p,x,out)
  if rc:
   raise RuntimeError("nearby m128 launch rc %d"%rc)
  return out
 return call
def _nb_lt_call(plan,index,n):
 def call(x):
  out=torch.empty((x.shape[0],n),dtype=torch.bfloat16,device=x.device)
  rc=plan.run(x,out,index)
  if rc:
   raise RuntimeError("nearby cuBLASLt run rc %d"%rc)
  return out
 return call
class _NbLt:
 def __init__(self,state,layer,context):
  self.ext,self.context=tt_lt__lt_build(),context
  self.w=state["weights"][layer]
  self.n,self.k=int(self.w.shape[0]),int(self.w.shape[1])
  self.layer,self.state,self.wt=layer,state,None
 def operand(self,layout):
  if layout==0:
   return self.w
  if self.wt is None:
   for key in((self.layer,256),(self.layer,128)):
    bank=self.state.get("selected",{}).get(key,{}).get("banks",{}).get("wt")
    if bank is not None:
     self.wt=bank
     break
   else:
    self.wt=self.w.t().contiguous()
  return self.wt
 def fixed(self,m,cell_m):
  descriptor=tt_lt__LT_H200_FIXED.get((cell_m,self.layer))
  if descriptor is None:
   return[]
  layout,epilogue,config=descriptor
  plan=self.ext.Plan(self.context,self.operand(layout),int(m),self.n,self.k,int(layout),int(epilogue))
  index=int(plan.restore(list(config)))
  if index<0 or list(plan.metadata()[index][:9])!=list(config):
   raise ValueError("nearby lt descriptor")
  return[("lt%d"%cell_m,_nb_lt_call(plan,index,self.n),True)]
 def heuristic(self,m,lth):
  out=[]
  for layout,count in lth:
   plan=self.ext.Plan(self.context,self.operand(layout),int(m),self.n,self.k,int(layout),0)
   plan.enumerate(False)
   for index in range(min(count,len(plan.metadata()))):
    out.append(("h%d.%d"%(layout,index),_nb_lt_call(plan,index,self.n),True))
  return out
def _nb_span(ms):
 ms=sorted(ms)
 out,i=[],0
 while i<len(ms):
  j=i
  while j+1<len(ms)and ms[j+1]==ms[j]+1:
   j+=1
  out.append("%d"%ms[i]if i==j else "%d-%d"%(ms[i],ms[j]))
  i=j+1
 return ",".join(out)or "-"
def prepare(weights):
 state=_nb_parent_prepare(weights)
 t0=_v51_time.perf_counter()
 routes,refused,lines,picks={},{},[],[]
 wts,sel,base=state["weights"],state.get("selected",{}),state.get("routes",{})
 dev=wts["qkv_gate"].device
 def refuse(key,exc):
  item=refused.setdefault(key,[0,"%s: %s"%(type(exc).__name__,str(exc).splitlines()[0][:120]if str(exc)else "")])
  item[0]+=1
 def admit(layer,lo,hi,tag,make,bitwise=True):
  w=wts[layer]
  good=[]
  for m in range(lo,hi+1):
   if m in _NB_SCORED_M:
    continue
   try:
    fn=make(m)
    n=_v51_n(layer,m,w)
    _nb_validate(fn,w[:n],m,layer,bitwise)
    routes[(layer,m)]=fn
    good.append(m)
   except Exception as exc:
    if _v51_fatal(exc):
     raise
    refuse("%s:%s"%(layer,tag),exc)
  lines.append("%s:%s=%s"%(layer,tag,_nb_span(good)))
 def pad(layer,mp,lo,hi):
  route=base.get((layer,mp))
  if(layer,mp)not in sel or route is None:
   refuse("%s:pad%d"%(layer,mp),ValueError("no scored cell"))
   return
  fn=_nb_pad_call(route,mp,wts[layer].shape[1],dev)
  admit(layer,lo,hi,"pad%d"%mp,lambda m,fn=fn:fn)
 pad("qkv_gate",16,9,15)
 pad("qkv_gate",32,17,31)
 pad("unpooler",8,2,7)
 for layer in("pooler","unpooler"):
  entry=sel.get((layer,32))
  launch=_nb_launch_of(entry["call"])if entry is not None and entry.get("family","").startswith("xvj_sk2")else None
  if launch is None:
   refuse("%s:sk2"%layer,ValueError("no scored cell"))
   continue
  w=wts[layer]
  fn=_v51_nc_call(launch,"nb-sk2",int(w.shape[0]),int(w.shape[1]),torch.bfloat16,None)
  admit(layer,17,31,"sk2",lambda m,fn=fn:fn)
 context=tt_lt__lt_build().Context(torch.empty(_NB_LT_WORKSPACE_BYTES,device=dev,dtype=torch.uint8))
 bands,lts=[],{}
 for layer,lo,hi,spec in _NB_BANDS:
  lt=lts.setdefault(layer,_NbLt(state,layer,context))
  gens=[]
  if spec["lth"]:
   gens.append(lambda m,lt=lt,lth=spec["lth"]:lt.heuristic(m,lth))
  if spec["lt256"]:
   gens.append(lambda m,lt=lt:lt.fixed(m,256))
  plist=state.get("_m128",{}).get(layer)
  p=plist[int(_M128_CFG.get("route",{}).get(layer,0))]if plist and spec["m128"]else None
  if p is not None:
   gens.append(lambda m,f=_nb_m128_call(p):[("m128",f,False)])
  bands.append((layer,lo,hi,gens))
 flush=torch.zeros(128*1024*1024//4,dtype=torch.int32,device=dev)
 flush_out=torch.empty((),dtype=torch.int64,device=dev)
 gen=torch.Generator(device=dev).manual_seed(4093)
 for layer,lo,hi,gens in bands:
  w=wts[layer]
  chosen=[]
  for m in range(lo,hi+1):
   if m in _NB_SCORED_M:
    continue
   n=_v51_n(layer,m,w)
   parent=(lambda x,cfg={"m":m,"n":n,"k":int(w.shape[1]),"layer":layer}:_nb_parent_kernel({"x":x,"config":cfg},state))
   calls=[]
   for g in gens:
    try:
     calls+=g(m)
    except Exception as exc:
     if _v51_fatal(exc):
      raise
     refuse("%s:gen"%layer,exc)
   if not calls:
    chosen.append((m,"stock"))
    continue
   x=torch.randn((m,int(w.shape[1])),device=dev,generator=gen).to(torch.bfloat16)
   try:
    ratios,meds=_nb_time([parent]+[c[1]for c in calls],x,flush,flush_out)
   except Exception as exc:
    if _v51_fatal(exc):
     raise
    refuse("%s:time"%layer,exc)
    chosen.append((m,"stock"))
    continue
   pick="stock"
   for r,(tag,fn,bitwise)in sorted(zip(ratios[1:],calls),key=lambda item:item[0]):
    if r>_NB_MARGIN:
     break
    try:
     _nb_validate(fn,w[:n],m,layer,bitwise)
    except Exception as exc:
     if _v51_fatal(exc):
      raise
     refuse("%s:%s"%(layer,tag),exc)
     continue
    routes[(layer,m)]=fn
    pick=tag
    break
   chosen.append((m,pick))
   if m in(lo,64,96,160,192,224,hi):
    best=min(range(1,len(meds)),key=lambda i:meds[i])
    picks.append("%s@%d:stock=%.2f,%s=%.2f"%(layer,m,meds[0],calls[best-1][0],meds[best]))
   del calls,x
  spans,i=[],0
  while i<len(chosen):
   j=i
   while j+1<len(chosen)and chosen[j+1][1]==chosen[i][1]:
    j+=1
   spans.append("%d-%d:%s"%(chosen[i][0],chosen[j][0],chosen[i][1]))
   i=j+1
  lines.append("%s[%d-%d]=%s"%(layer,lo,hi,",".join(spans)or "-"))
 del flush,flush_out
 torch.cuda.empty_cache()
 state["nb_routes"]=_V51Frozen(routes)
 state["nb_lt_context"]=context
 torch.cuda.synchronize()
 print("NB nearby routes %s refused=%s count=%d prepare=%.2fs"%
  (" ".join(lines),";".join("%s x%d (%s)"%(k,v[0],v[1])for k,v in refused.items())or "-",
  len(routes),_v51_time.perf_counter()-t0),flush=True)
 print("NB nearby lab us (stock, fastest candidate) "+" ".join(picks),flush=True)
 return state
def kernel_fn(data,state):
 x=data["x"]
 m=x.shape[0]
 if m not in _NB_SCORED_M:
  cfg=data["config"]
  layer=cfg["layer"]
  fn=state["nb_routes"].get((layer,m))
  if fn is not None:
   w=state["weights"][layer]
   if(cfg["n"]==_v51_n(layer,m,w)and x.dim()==2 and x.shape[1]==w.shape[1]
    and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
    return fn(x)
 return _nb_parent_kernel(data,state)
_V53_RK_M=(33,512)
_V53_RK_CHECK_M=(33,64,65,100,127,129,192,193,255,257,300,320,321,384,385,448,449,512)
def _v53_rk_call(state):
 entry=state.get("selected",{}).get(("router",256))
 if entry is None or entry.get("family")!="xvj_rk"or "wcat"not in entry.get("banks",{}):
  return None
 ext=_xvj_build()
 wcat=entry["banks"]["wcat"]
 zc=torch.zeros(8,dtype=torch.int32,device=wcat.device)
 nsm=torch.cuda.get_device_properties(wcat.device).multi_processor_count
 def launch(x,out):
  m=x.shape[0]
  for r0 in range(0,m,256):
   r1=min(m,r0+256)
   ext.rk(wcat,x[r0:r1],out[r0:r1],_xvj_rk_splits(r1-r0,nsm),zc)
  return 0
 return _v51_nc_call(launch,"d4rk",256,8192,torch.float32,None)
def _v53_rk_routes(state,taken,out,notes,added):
 lo,hi=_V53_RK_M
 try:
  call=_v53_rk_call(state)
  if call is None:
   raise ValueError("no rk cell")
  for m in _V53_RK_CHECK_M:
   if lo<=m<=hi:
    _xvj_validate_od(call,state["weights"]["router"],m,"router")
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  notes.append("router:%s:%s"%(type(exc).__name__,str(exc)[:60]))
  return
 count=0
 for m in range(lo,hi+1):
  if("router",m)not in taken:
   out[("router",m)]=call
   count+=1
 added.append("router:%d"%count)
_v53_parent_prepare=prepare
def prepare(weights):
 state=_v53_parent_prepare(weights)
 t0=_v51_time.perf_counter()
 out,notes,added={},[],[]
 try:
  taken=set(state["routes"])
  _v53_rk_routes(state,taken,out,notes,added)
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  out={}
  notes.append("all:%s:%s"%(type(exc).__name__,str(exc)[:120]))
 state["_v53_routes"]=_V51Frozen(out)
 torch.cuda.synchronize()
 torch.cuda.empty_cache()
 print("V53 rk routes=%d %s refused=%s routes=%.1fs"%(
  len(out),",".join(added)or "-",";".join(notes[:12])or "-",_v51_time.perf_counter()-t0),flush=True)
 return state
_v53_parent_kernel=kernel_fn
def kernel_fn(data,state):
 x,cfg=data["x"],data["config"]
 fn=state.get("_v53_routes",{}).get((cfg["layer"],x.shape[0]))if x.dim()==2 else None
 if fn is not None:
  w=state["weights"][cfg["layer"]]
  if(cfg["n"]==w.shape[0]and x.shape[1]==w.shape[1]and x.dtype==torch.bfloat16 and x.is_cuda
   and x.is_contiguous()and x.data_ptr()%16==0):
   return fn(x)
 return _v53_parent_kernel(data,state)
import hashlib as _d711_hashlib,threading as _d711_threading
_D711_MODE="WGS13"
_D711_TAG="d711s"
_D711_EXT=[None]
_D711_ERR=[None]
_D711_SPECS=(("unpooler","unpooler32_r144",8192,4096,"s13"),)
_D711_WG=("unpooler32w_r144","unpooler",8192,64,2,4,1,4,1,1)
_D711_WG_HELPERS = r'''
// d711 WG: wgmma B descriptor of a K-major, 128B-swizzled x tile (LBO 1, SBO 1024 B: 8 token rows x 128 B)
__device__ __forceinline__ uint64_t d711_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64 rows][32 tokens] += A[64 rows][16 k] (registers: the warp's 16 W rows) x B[16 k][32 tokens] (x tile in smem)
__device__ __forceinline__ void d711_wgmma(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
'''
_D711_WG_CONSUMER = r'''  // ---------------- consumers (d711 WG): warpgroups, RS wgmma m64n32k16, D[row][token] += W[row][k] x[k][token].
  // Warp w holds rows 16w..16w+15 = n8 tiles 2w, 2w+1 of the image; the m16n8k16 B fragments of those two tiles are
  // the wgmma A fragment of the warp's 16 rows (a0 = tile 2w (k 2t, 2t+1), a1 = tile 2w+1, a2 / a3 = k 2t+8, 2t+9).
  // NT 1: warp w holds tile w (rows 8w..8w+7) as A rows 16w..16w+7; A rows 16w+8.. are zero. WSK 2: warpgroup wk = warp / 4
  // takes units wk * UPW.. of each stage; the image orders warps wr * WSK + wk (wr = warp % 4)
  static_assert(NWR == 4 && (NT == 1 || NT == 2) && (WSK == 1 || WSK == 2) && TOKR == 32 && !HL && COMP && XS == 0 && CL == 1,
                "d711 wg cell");   // PK (M < 32) is instantiated, never routed
  const int g = lane >> 2, t4 = lane & 3;
  const int wr = warp & 3, wk = WSK == 1 ? 0 : warp >> 2;
  constexpr int NDA = 1;   // accumulator sets: units alternate between them (independent wgmma chains)
  float dacc[NDA][16];
#pragma unroll
  for (int c = 0; c < NDA; ++c)
#pragma unroll
    for (int i = 0; i < 16; ++i) dacc[c][i] = 0.f;
  // the stage loop once per warpgroup with its index a constant (a warp-index-derived descriptor goes through R2UR on
  // every HGMMA); WSK 1 has copy 0 only
@WG_LOOPS@'''
_D711_WG_LOOP = r'''  for (int st = 0; st < nst; ++st) {
    constexpr int wkc = @WK@;
    const int wq = wr * WSK + wkc;
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    const uint32_t ws0 = s0 + XBY;
    uint32_t b[UPW][NT][8];
    const uint64_t dbase = d711_desc(s0);   // one descriptor per stage; + (offset >> 4) is bit-identical (no carry)
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const uint32_t wb = ws0 + (wq * UPW + uu) * NT * TU;
      uint4 lw[NT];
      uint2 cw[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[uu][nt][0]);
        decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[uu][nt][4]);
      }
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 4; ++j)
        d711_wgmma(dacc[uu % NDA], b[uu][0][2 * j], NT == 2 ? b[uu][NT - 1][2 * j] : 0u, b[uu][0][2 * j + 1],
                   NT == 2 ? b[uu][NT - 1][2 * j + 1] : 0u, dbase + (uint64_t)(((wkc * UPW + uu) * XU + 32 * j) >> 4));
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    // the A registers stay untouched until the wgmmas that read them retired (ptxas does not keep them live)
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(b[uu][nt][e]));
    // the stage's slot (x read by the wgmmas, W decoded) goes back
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // class-2 fence
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
  }
'''
_D711_WG_PARTIALS = r'''#pragma unroll
  for (int c = 1; c < NDA; ++c)
#pragma unroll
    for (int i = 0; i < 16; ++i) dacc[0][i] += dacc[c][i];
  named_bar(1, NC);
  // d711 WG: dacc[4i + e] = D[16 wr + g + 8 (e >> 1)][8i + 2 t4 + (e & 1)] -> red[wk][token][row]; NT 1: rows 8 wr + g
  // (e < 2; e >= 2 are the zero rows)
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < (NT == 2 ? 4 : 2); ++e)
      red[(wk * TOKS + 8 * i + 2 * t4 + (e & 1)) * RP + (NT == 2 ? 16 * wr + 8 * (e >> 1) : 8 * wr) + g] = dacc[0][4 * i + e];
'''
def _d711_wg_add(sk2):
 head=("template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, "
  "int CL, typename OutT,\n")
 k0=sk2.find(head+"          bool PK, int XS>\n__global__")
 l0=sk2.find(head+"          int XS>\nstatic void lsk2_")
 e0=sk2.find("void sk2(at::Tensor Ws")
 if not(0<k0<l0<e0):
  raise ValueError("d711 wg kernel anchors")
 kern,launch=sk2[k0:l0],sk2[l0:e0]
 c0=kern.find("  // ---------------- consumers\n")
 c1=kern.find("  if (trace && lane == 0) tr[1 + warp] = gtime();")
 p0=kern.find("  named_bar(1, NC);\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt)")
 p1=kern.find("  named_bar(1, NC);\n  constexpr int R4 = R / 4;")
 if not(0<c0<c1<p0<p1):
  raise ValueError("d711 wg consumer anchors")
 loop=_D711_WG_LOOP
 loops=("  if constexpr (WSK == 1) {\n"+loop.replace("@WK@","0")+"  } else if (warp < 4) {\n"
  +loop.replace("@WK@","0")+"  } else {\n"+loop.replace("@WK@","WSK - 1")+"  }\n")
 consumer=_D711_WG_CONSUMER.replace("@WG_LOOPS@",loops)
 kern=kern[:c0]+consumer+kern[c1:p0]+_D711_WG_PARTIALS+kern[p1:]
 kern=kern.replace("sk2k_"+_D711_TAG,"sk2w_"+_D711_TAG)
 launch=launch.replace("lsk2_"+_D711_TAG,"lsk2w_"+_D711_TAG).replace("sk2k_"+_D711_TAG,"sk2w_"+_D711_TAG)
 if kern.count("sk2w_")!=1 or launch.count(" sk2w_")!=1 or launch.count("lsk2w_")!=1:
  raise ValueError("d711 wg rename")
 return sk2[:e0]+_D711_WG_HELPERS+kern+launch+sk2[e0:]
def _d711_src():
 sk2=_XVJ_SK2_SRC
 def rep(old,new,cnt=1):
  nonlocal sk2
  if sk2.count(old)!=cnt:
   raise ValueError("d711 anchor count %d != %d: %r"%(sk2.count(old),cnt,old[:70]))
  sk2=sk2.replace(old,new)
 rep("sk2_kernel","sk2k_"+_D711_TAG,2)
 rep("static void launch_sk2(","static void lsk2_"+_D711_TAG+"(")
 rep("  static constexpr int v = XS > 0 ? (XS >= 4 ? 4 : 3) : (NSTAGE >= 4 ? 4 : NSTAGE);",
  "  static constexpr int v = 1;   // eshw E1: one escape warp")
 sk2=_d711_wg_add(sk2)
 lines=[]
 for layer,name,_n,_k,_sid in _D711_SPECS:
  cfg=_D711_WG
  ci=_XVJ_SK2_CONFIGS.index(next(c for c in _XVJ_SK2_CONFIGS if c[0]==name))
  _nm,_layer,_nr,_r,NT,NWR,WSK,UPW,NACC,CL=cfg
  hl,nstage=_xvj_sk2_geom(cfg,32)
  wst,xs=_XVJ_SK2_SPLIT.get(name,(nstage,0))
  nacc=1 if(not hl and nstage>=4 and NT==4)else NACC
  launcher="lsk2w_"+_D711_TAG
  lines.append("if (cfg == %d && tokr == 32) { %s<2, 32, %d, %d, %d, %d, %d, true, false, %d, %d, "
   "__nv_bfloat16, %d>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }"
   %(ci,launcher,NT,NWR,WSK,UPW,wst,nacc,CL,xs))
 rep("@@SK2_DISPATCH@@","\n  ".join(lines))
 skinny=_XVJ_CUDA_SRC.replace("@@MBAR@@",_XVJ_MBAR_HELPERS).replace("@@BODY@@","")
 return skinny+_XVJ_MAP_SRC+sk2
def _d711_build():
 try:
  if tuple(torch.cuda.get_device_capability())!=(9,0):
   raise ValueError("d711 needs sm_90a")
  src=_d711_src()
  _D711_EXT[0]=load_inline(name="d711_"+_D711_TAG+"_"+_d711_hashlib.sha256(src.encode()).hexdigest()[:12],
   cpp_sources=("#include <torch/extension.h>\n"
   "void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, "
   "int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t cfg, "
   "int64_t tokr, int64_t dg, torch::Tensor dbgt);"),cuda_sources=src,functions=["sk2"],
   extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],no_implicit_headers=True,verbose=False)
 except Exception as exc:
  _D711_ERR[0]="%s: %s"%(type(exc).__name__,str(exc)[:200])
_d711_parent_prepare=prepare
_d711_parent_kernel=kernel_fn
def prepare(weights):
 try:
  sm90=torch.cuda.get_device_capability()==(9,0)
 except Exception:
  sm90=False
 builder=_d711_threading.Thread(target=_d711_build,daemon=True)if sm90 else None
 if builder is not None:
  builder.start()
 state=_d711_parent_prepare(weights)
 routes={}
 build_err=None
 if builder is None:
  build_err="not an sm_90 device"
 else:
  builder.join()
  if _D711_EXT[0]is None:
   build_err="build "+str(_D711_ERR[0])
 for layer,name,n,k,sid in _D711_SPECS:
  why=build_err
  try:
   if why is None:
    w=weights.get(layer)
    cfg=_D711_WG
    ci=_XVJ_SK2_CONFIGS.index(next(c for c in _XVJ_SK2_CONFIGS if c[0]==name))
    _nm,_cl,n_rows,R,NT,NWR,WSK,UPW,_na,_c=cfg
    if w is None or tuple(w.shape)!=(n,k)or w.dtype!=torch.bfloat16 or not w.is_cuda:
     why="%s weight shape/dtype"%layer
    else:
     comp=_xvj_sk2_compress(w.contiguous())
     table=_xvj_sk2_table(comp,cfg)if comp is not None else None
     if comp is None:
      why="compress refused"
     elif table is None:
      why="table refused"
     else:
      tab,_eb,pmax,_me=table
      stream=_xvj_sk2_stream(comp["packed"],n_rows,R,NT,NWR,WSK,UPW)
      b4=comp["base4"]
      del comp
      dbg=torch.zeros(2,dtype=torch.int32,device=w.device)
      ext=_D711_EXT[0]
      def launch(x,out,_s=stream,_t=tab,_p=pmax,_b=b4,_d=dbg,_e=ext,_ci=ci,_n=n,_k=k):
       _e.sk2(_s,x,out,_t,_p,_b,x.shape[0],_n,_k,_ci,_xvj_sk2_tokr(x.shape[0]),0,_d)
      if not _v51_sel_onehot(launch,w,n,32):
       why="%s one-hot check failed"%_D711_MODE
      else:
       routes[(layer,n,k)]=_v51_nc_call(launch,"d711",n,k,torch.bfloat16,32)
  except Exception as exc:
   if _v51_fatal(exc):
    raise
   why="%s: %s"%(type(exc).__name__,str(exc)[:160])
  if(layer,n,k)in routes:
   print("D711 %s route installed mode=%s tag=%s"%(sid,_D711_MODE,_D711_TAG),flush=True)
  else:
   print("OKC FALLBACK %s d711 %s"%(sid,why),flush=True)
 state["_d711"]=routes
 torch.cuda.synchronize()
 return state
def kernel_fn(data,state):
 routes=state.get("_d711")if isinstance(state,dict)else None
 if routes:
  x,cfg=data["x"],data["config"]
  if(cfg["m"]==32 and x.dim()==2 and x.shape[0]==32 and x.dtype==torch.bfloat16 and x.is_cuda
   and x.is_contiguous()and x.data_ptr()%16==0):
   call=routes.get((cfg["layer"],cfg["n"],cfg["k"]))
   if call is not None and x.shape[1]==cfg["k"]:
    return call(x)
 return _d711_parent_kernel(data,state)
_KP_BODY = r'''

#include <cstdio>

template<int Ranks>
struct KpShape {
  static constexpr int Rows = 32 * Ranks;
  static constexpr int Tiles = Rows / 64;
  static constexpr int Units = 8 / Ranks;
  static constexpr int Stages = 16;
  static constexpr int Slots = Ranks == 2 ? 3 : 4;
  static constexpr int EscapeWarps = Slots;
  static constexpr int Threads = 32 * (5 + EscapeWarps);
  static constexpr int XBytes = Units * 4096;
  static constexpr int WBytes = 24576;
  static constexpr int SlotBytes = XBytes + WBytes;
  static constexpr int RingBytes = Slots * SlotBytes;
  static constexpr int CorrStride = Rows + 1;
  static constexpr int SumStride = Rows + 8;
  static constexpr int CorrSize = 32 * CorrStride;
  static constexpr int FixedBytes = RingBytes + 16 * Slots + 32 + CorrSize * 4;
};

template<int Ranks>
__global__ void __launch_bounds__(KpShape<Ranks>::Threads, 1)
kp_kernel_kp19c1(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ weights,
              __nv_bfloat16* __restrict__ out, const int2* __restrict__ escape_table,
              int pmax, uint32_t base4) {
#if __CUDA_ARCH__ >= 900
  using S = KpShape<Ranks>;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rowblock = blockIdx.x, rank = blockIdx.y;
  const int first_stage = rank * S::Stages;
  const int cta_table = rowblock * Ranks + rank;
  const size_t stride = (4096 / S::Rows) * S::WBytes;
  const uint8_t* wsrc = weights + first_stage * stride + rowblock * S::WBytes;
  extern __shared__ __align__(1024) uint8_t storage[];
  const uint32_t base = uint32_t(__cvta_generic_to_shared(storage));
  const uint32_t full = base + S::RingBytes, empty = full + 8 * S::Slots;
  const uint32_t table_ready = empty + 8 * S::Slots, corr_ready = table_ready + 8;
  const uint32_t receive_ready = table_ready + 16;
  float* corr = reinterpret_cast<float*>(storage + S::RingBytes + 16 * S::Slots + 32);
  int2* tab = reinterpret_cast<int2*>(corr + S::CorrSize);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
#pragma unroll
    for (int s = 0; s < S::Slots; ++s) {
      mbar_init(full + 8*s, 1);
      mbar_init(empty + 8*s, 4 + S::EscapeWarps);
    }
    mbar_init(receive_ready, 1);
    mbar_init(table_ready, 1);
    mbar_init(corr_ready, 32 * S::EscapeWarps);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(receive_ready, 4096);
    mbar_expect_tx(full, S::SlotBytes);
    bulk_g2s(base + S::XBytes, wsrc, S::WBytes, full);
    tma_load_3d(base, &xmap, full, 0, 0, first_stage * S::Units);
    mbar_expect_tx(table_ready, pmax * 8);
    bulk_g2s(uint32_t(__cvta_generic_to_shared(tab)), escape_table + size_t(cta_table) * pmax, pmax * 8, table_ready);
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
  if (warp == 4) {
    if (lane == 0) {
#pragma unroll 1
      for (int st = 1; st < S::Stages; ++st) {
        const int slot = st % S::Slots;
        if (st >= S::Slots) mbar_wait_sleep(empty + 8*slot, ((st / S::Slots) - 1) & 1);
        const uint32_t dest = base + slot * S::SlotBytes, bar = full + 8 * slot;
        mbar_expect_tx(bar, S::SlotBytes);
        bulk_g2s(dest + S::XBytes, wsrc + st * stride, S::WBytes, bar);
        tma_load_3d(dest, &xmap, bar, 0, 0, (first_stage + st) * S::Units);
      }
    }
    return;
  }
  if (warp > 4) {
    const int ew = warp - 5;
    // Every lane owns one token. Only this warp writes these W rows.
    float* cr = corr + lane * S::CorrStride;
    for (int row = ew; row < S::Rows; row += S::EscapeWarps) cr[row] = 0.f;
    mbar_wait_sleep(table_ready, 0);
#pragma unroll 1
    for (int st = 0; st < S::Stages; ++st) {
      const int slot = st % S::Slots;
      mbar_wait_sleep(full + 8 * slot, (st / S::Slots) & 1);
      // Per-CTA escape directory indexed by local stage, then row owner.
      const int2 bounds = tab[st * S::EscapeWarps + ew];
      if (bounds.x < bounds.y) {
        const uint8_t* box = storage + slot * S::SlotBytes;
        for (int pe = bounds.x; pe < bounds.y; ++pe) {
          const int2 e = tab[pe];
          const int kl = (e.x & 65535) - (first_stage + st) * (S::Units * 64);
          const int u = kl >> 6, kc = kl & 63;
          const int offset = u * 4096 + lane * 128 + (((kc >> 3) ^ (lane & 7)) << 4) + (kc & 7) * 2;
          const auto value = *reinterpret_cast<const __nv_bfloat16*>(box + offset);
          cr[e.x >> 16] += __uint_as_float(uint32_t(e.y)) * __bfloat162float(value);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + 8*slot);
    }
    mbar_arrive(corr_ready);
    return;
  }

  float acc[S::Tiles][16] = {};
#pragma unroll 1
  for (int st = 0; st < S::Stages; ++st) {
    const int slot = st % S::Slots;
    mbar_wait(full + 8 * slot, (st / S::Slots) & 1);
    const uint32_t s0 = base + slot * S::SlotBytes;
    const uint32_t ws0 = s0 + S::XBytes;
    const uint64_t desc = d711_desc(s0);
    uint32_t b[S::Units][2 * S::Tiles][8];
#pragma unroll
    for (int u = 0; u < S::Units; ++u) {
      const uint32_t wb = ws0 + (warp * S::Units + u) * (2 * S::Tiles * 768);
      uint4 low[2 * S::Tiles];
      uint2 code[2 * S::Tiles];
#pragma unroll
      for (int n = 0; n < 2 * S::Tiles; ++n) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(low[n].x), "=r"(low[n].y), "=r"(low[n].z), "=r"(low[n].w) : "r"(wb + n * 768 + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(code[n].x), "=r"(code[n].y) : "r"(wb + n * 768 + 512 + lane * 8));
      }
#pragma unroll
      for (int n = 0; n < 2 * S::Tiles; ++n) {
        decode8(low[n].x, low[n].y, code[n].x, base4, &b[u][n][0]);
        decode8(low[n].z, low[n].w, code[n].y, base4, &b[u][n][4]);
      }
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int t = 0; t < S::Tiles; ++t) {
          d711_wgmma(acc[t], b[u][2*t][2*j], b[u][2*t+1][2*j],
                     b[u][2*t][2*j+1], b[u][2*t+1][2*j+1], desc + ((u * 4096 + 32*j) >> 4));
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int u = 0; u < S::Units; ++u)
#pragma unroll
      for (int n = 0; n < 2 * S::Tiles; ++n)
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(b[u][n][e]));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + 8 * slot);
  }
  mbar_wait(corr_ready, 0);
  named_bar(1, 128);
  float* sums = reinterpret_cast<float*>(storage);
#pragma unroll
  for (int t = 0; t < S::Tiles; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = warp * (16 * S::Tiles) + 16*t + (lane >> 2) + 8 * (e >> 1);
        const int m = 8*i + 2*(lane & 3) + (e & 1);
        sums[m * S::SumStride + r] = acc[t][4*i+e];
      }
  named_bar(1, 128);
  // The 128 consumer threads each send two float4s. The owner computes
  // its own 32 rows while the other K stripe travels to its receive area.
  const int peer = rank ^ 1;
  float4* receive = reinterpret_cast<float4*>(tab + pmax);
  const uint32_t target = uint32_t(__cvta_generic_to_shared(receive));
  uint32_t remote, remote_bar;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(target), "r"(peer));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_bar) : "r"(receive_ready), "r"(peer));
  asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
  auto partial = [&](int i, int owner) {
    const int m = i >> 3, r = 32 * owner + 4 * (i & 7);
    float4 v = *reinterpret_cast<const float4*>(sums + m * S::SumStride + r);
    const float* a = corr + m * S::CorrStride + r;
    v.x += a[0]; v.y += a[1]; v.z += a[2]; v.w += a[3];
    return v;
  };
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int i = tid + 128*t;
    const float4 v = partial(i, peer);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
                 :: "r"(remote + 16*i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
  }
  float4 own[2];
#pragma unroll
  for (int t = 0; t < 2; ++t) own[t] = partial(tid + 128*t, rank);
  asm volatile("{ .reg .pred done; wait_peer: "
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [%0], 0; "
               "@!done bra wait_peer; }" :: "r"(receive_ready) : "memory");
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int i = tid + 128*t;
    const float4 q = receive[i];
    const float4 v = own[t];
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x + q.x, v.y + q.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v.z + q.z, v.w + q.w);
    uint2 bits = make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
    const int m = i >> 3, r = 32 * rank + 4 * (i & 7);
    *reinterpret_cast<uint2*>(out + m*4096 + rowblock*S::Rows + r) = bits;
  }
#endif
}

template<int Ranks>
static void kp_launch_kp19c1(const at::Tensor& weights, const at::Tensor& x, at::Tensor& out,
                          const at::Tensor& table, int pmax, uint32_t base4) {
  using S = KpShape<Ranks>;
  auto kernel = kp_kernel_kp19c1<Ranks>;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 1;
  attr.val.clusterDim.y = Ranks;
  attr.val.clusterDim.z = 1;
  lc.attrs = &attr;
  lc.numAttrs = 1;
  lc.gridDim = dim3(4096 / S::Rows, Ranks);
  lc.blockDim = dim3(S::Threads);
  lc.dynamicSmemBytes = S::FixedBytes + size_t(pmax) * 8 + 4096;
  lc.stream = at::cuda::getCurrentCUDAStream();
  static bool initialized = false;
  if (!initialized) {
    int device, optin;
    cudaFuncAttributes fa;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - fa.sharedSizeBytes));
    int clusters = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, kernel, &lc));
    std::printf("KPAIR-kp19c1 R=%d ranks=%d slots=%d bytes=%zu cudaOccupancyMaxActiveClusters=%d required=%d\n",
                S::Rows, Ranks, S::Slots, lc.dynamicSmemBytes, clusters, 128/Ranks);
    std::fflush(stdout);
    initialized = true;
  }
  CUtensorMap xm = make_map_x3d(x.data_ptr(), 32, 8192, 32, S::Units);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kernel, xm, reinterpret_cast<const uint8_t*>(weights.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<const int2*>(table.data_ptr()),
                pmax, base4));
}

void kpair(at::Tensor weights, at::Tensor x, at::Tensor out, at::Tensor table,
           int64_t pmax, int64_t base4, int64_t ranks) {
  if (ranks == 2) kp_launch_kp19c1<2>(weights, x, out, table, pmax, base4);
  else TORCH_CHECK(false, "R64 K-pair requires two ranks");
}
'''
_KP_EXT=None
def _kp_build():
 global _KP_EXT
 if _KP_EXT is not None:
  return _KP_EXT
 helpers=_XVJ_CUDA_SRC.replace("@@MBAR@@",_XVJ_MBAR_HELPERS).replace("@@BODY@@","")
 src=helpers+_XVJ_MAP_SRC+_D711_WG_HELPERS+_KP_BODY
 _KP_EXT=load_inline(name="kp_kp19c1_"+_d711_hashlib.sha256(src.encode()).hexdigest()[:12],
  cpp_sources=("#include <torch/extension.h>\n"
  "void kpair(at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t);"),
  cuda_sources=src,functions=["kpair"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],
  no_implicit_headers=True,verbose=False)
 return _KP_EXT
def _kp_escape_table(comp,rows_per_block,ranks,stage_k):
 if(rows_per_block,ranks,stage_k)!=(64,2,256):
  raise ValueError("row-owned escape table requires R64 and two K ranks")
 rank_k,stages,owners,ctas=4096,16,3,128
 headers=stages*owners
 rows,cols=comp["rows"],comp["cols"]
 row=rows%rows_per_block
 cta=(rows//rows_per_block)*ranks+cols//rank_k
 stage=(cols%rank_k)//stage_k
 group=stage*owners+row%owners
 key=cta*headers+group
 order=torch.argsort(key*rank_k+cols%rank_k,stable=True)
 counts=torch.bincount(key,minlength=ctas*headers).reshape(ctas,headers)
 totals=counts.sum(1)
 pmax=headers+int(totals.max())
 pmax+=pmax%2
 fixed=3*(16384+24576)+16*3+32+3*32*65*4+4096+1024
 if fixed+pmax*8>_XVJ_SK2_RING_SMEM_BUDGET_BYTES:
  raise ValueError("row-owned escape table exceeds the shared memory budget")
 ends=counts.cumsum(1)+headers
 begins=ends-counts
 table=torch.zeros((ctas,pmax,2),dtype=torch.int32,device=cols.device)
 table[:,:headers,0]=begins.to(torch.int32)
 table[:,:headers,1]=ends.to(torch.int32)
 cta,group=cta[order],group[order]
 offsets=totals.cumsum(0)-totals
 slot=torch.arange(order.numel(),device=cols.device)-offsets[cta]+headers
 coord=((row[order]<<16)|cols[order]).to(torch.int32)
 bits=comp["delta"][order].contiguous().view(torch.int32)
 table[cta,slot,0]=coord
 table[cta,slot,1]=bits
 if not(torch.equal(table[cta,slot,0],coord)and torch.equal(table[cta,slot,1],bits)
  and bool(((slot>=begins[cta,group])&(slot<ends[cta,group])).all())and torch.equal(ends[:,-1],totals+headers)):
  raise ValueError("row-owned escape table did not round-trip")
 return table,pmax
def _kp_prepare_pooler(weights):
 w=weights.get("pooler")
 if(w is None or tuple(w.shape)!=(4096,8192)or w.dtype!=torch.bfloat16
  or not w.is_cuda or torch.cuda.get_device_capability(w.device)!=(9,0)):
  raise ValueError("pooler K-pair weight shape, dtype or architecture")
 comp=_xvj_sk2_compress(w.contiguous())
 if comp is None:
  raise ValueError("pooler K-pair C12 image refused")
 table,pmax=_kp_escape_table(comp,64,2,256)
 stream=_xvj_sk2_stream(comp["packed"],4096,64,2,4,1,4)
 base4=comp["base4"]
 del comp
 ext=_kp_build()
 def launch(x,out):
  ext.kpair(stream,x,out,table,pmax,base4,2)
 if not(_v51_sel_onehot(launch,w,4096,32)and _v51_sel_random(launch,w,4096,[32])):
  raise ValueError("pooler K-pair numerical admission failed")
 return _v51_nc_call(launch,"pooler K-pair",4096,8192,torch.bfloat16,32)
_kp_parent_prepare=prepare
_kp_parent_kernel=kernel_fn
def prepare(weights):
 state=_kp_parent_prepare(weights)
 try:
  state["_pooler_kpart"]=_kp_prepare_pooler(weights)
  print("pooler M32 K-partition admitted",flush=True)
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  print("OKC FALLBACK s12 K-partition "+str(exc)[:200],flush=True)
 return state
def kernel_fn(data,state):
 cfg=data["config"]
 if(cfg["layer"]=="pooler"and cfg["m"]==32 and cfg["n"]==4096 and cfg["k"]==8192 and isinstance(state,dict)):
  call=state.get("_pooler_kpart")
  if call is not None:
   x=data["x"]
   if(x.is_cuda and x.dtype==torch.bfloat16 and tuple(x.shape)==(32,8192)and x.is_contiguous()and x.data_ptr()%16==0):
    return call(x)
 return _kp_parent_kernel(data,state)
_Q256_CUDA = r'''#define Q256_PK 1
#define Q256_IL 1
#define Q256_BK 64
#define Q256_ST 4
#define Q256_XCH 4
#define Q256_RP 3
#define Q256_RPP 3
#define Q256_HN 8
#define Q256_RPT0 128
#define Q256_RPT1 64
// q256sk: s25 qkv_gate M256, out[256, 2304] (bf16) = x[256, 8192] @ w[2304, 8192]^T.
// Tile = 128 W rows x 256 tokens (swap-AB: consumer warpgroup g runs wgmma m64n256k16, A = tile W rows 64g..64g+63,
// B = all 256 tokens, both K-major with the 128-byte swizzle). 18 tiles x 128 k-blocks (BK 64) = 2304 units = 128 CTAs
// x 18 consecutive units: one CTA per SM, one wave, no unit imbalance. A CTA's units span at most 2 tiles (segments).
// XCH 4 adds each warpgroup's BF16 partial into a kernel-zeroed out with cp.reduce.async.bulk.tensor.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef Q256_ROT
#define Q256_ROT 0   // XCH 4: 1 = each contributor adds its HN parts starting at part j (spreads same-line adds)
#endif
// PP256 B1: L2 prefetch ahead of the ring and a publish-free body.
#ifndef Q256_PF
#define Q256_PF 0    // > 0: the W producer prefetches this CTA's packed W block r + PF into L2 when it issues block r
#endif
#ifndef Q256_PFX
#define Q256_PFX 0   // 1: at entry each CTA prefetches x k-block blockIdx.x (one 256 x 64 box) into L2: all of x in L2 early
#endif
#ifndef Q256_KROT
#define Q256_KROT 0  // 1 (IL 1): tile t walks its k-blocks from step offset t (mod the CTA's count), so at each step the 16
                     // 7-way tiles read 16 different x blocks (no 16-SM hot spot / synchronized first touch); W order
                     // within a tile is unchanged (its contributors still read adjacent blocks together)
#endif
#ifndef Q256_WSTEP
#define Q256_WSTEP 0 // 1 (PK, IL 1): packed W in step-major order: CTA c's block at step r sits at (r * G + c) * 16 KB,
                     // so the 128 CTAs' step-r blocks are one contiguous 2 MB run (one sequential W window per step)
#endif

namespace q256 {
namespace {

#ifndef Q256_XB
#define Q256_XB 1   // TMA ops per x stage: 1 = one 256-row box; 4 = four 64-row boxes (same 32 KB, same barrier)
#endif
#ifndef Q256_XST
#define Q256_XST 0   // > 0: x gets its own ring of Q256_XST stages and Q256_ST counts W stages only (more W in flight)
#endif
// BK 64: 128-byte rows, 128-byte swizzle; BK 32: 64-byte rows, 64-byte swizzle (a deeper ring in the same smem).
constexpr int M = 256, N = 2304, K = 8192, BK = Q256_BK, KB = K / BK, BW = 128, NT = N / BW, G = 128, UPC = NT * KB / G;
constexpr int ST = Q256_ST, WSB = BW * BK * 2, XSB = M * BK * 2, SB = WSB + XSB, KS = BK / 16;
static_assert(BK == 64 || BK == 32, "BK");
static_assert(Q256_XB == 1 || Q256_XB == 2 || Q256_XB == 4, "x boxes");
constexpr int XST = Q256_XST, RING = XST ? ST * WSB + XST * XSB : ST * SB;
constexpr int SMEM = RING + 1024 + 256;
static_assert(2 * (ST + XST) + 1 <= 32, "barrier space");
constexpr int THREADS = 384, PKT = BW * M, MAXC = 9;
static_assert(SMEM <= 232448, "smem");
static_assert(NT * KB == G * UPC && UPC <= KB, "split");
static_assert((KB - 1) / UPC + 2 <= MAXC, "contributors per tile");

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t gtime() {
  uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ void stamp(void* ws, int i) {
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// A protocol timeout traps (200 ms) instead of hanging the box.
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  uint64_t t0 = 0;
  for (uint32_t it = 0;; ++it) {
    uint32_t done;
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(a), "r"(ph) : "memory");
    if (done) return;
    if ((it & 63) == 63) {
      const uint64_t t = gtime();
      if (t0 == 0) t0 = t;
      else if (t - t0 > 200000000ull) __trap();
    }
  }
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void bar_cons() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ uint64_t pol_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;"
      :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
// 1D bulk copy of `bytes` contiguous bytes into smem, completing on `bar` (the packed W block is already swizzled).
__device__ __forceinline__ void bulk1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
// L2 prefetch of `bytes` contiguous bytes (no smem, no barrier) and of one TMA box.
__device__ __forceinline__ void pf_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pf_box(const CUtensorMap* map, int c0, int c1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"(map), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N_> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N_) : "memory");
}
// K-major tile of BK*2-byte rows written by TMA with the matching swizzle; 8-row atoms 8*BK*2 B apart.
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)((8 * BK * 2) >> 4) << 32;
  d |= (uint64_t)(BK == 64 ? 1 : 2) << 62;
  return d;
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
// Four 8x8 BF16 matrices from accumulator fragments, stored transposed: smem rows run along the fragment rows.
__device__ __forceinline__ void stsm4t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// Slab [box rows][64 BF16] in the 128-byte swizzle -> out at {column c0, row c1}: bf16 add in L2 (RED 1) or a store (0).
template <int RED>
__device__ __forceinline__ void bulk_out(const CUtensorMap* map, int c0, int c1, uint32_t src) {
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
               :: "l"(map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
__device__ __forceinline__ uint32_t ld_relaxed(const uint32_t* p) {
  uint32_t v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}

__device__ __forceinline__ void wgmma256(float* d, uint64_t da, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "l"(da), "l"(db), "r"(sd));
}
// m64n128k16 into 64 accumulators (a token half of the n256 fragment: tokens 8j.. of group j at d[4j..4j+3])
__device__ __forceinline__ void wgmma128(float* d, uint64_t da, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma96(float* d, uint64_t da, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma64(float* d, uint64_t da, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void fence_acc(float* d) {
  asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) :: "memory");
}

template <int N_> __device__ __forceinline__ void wgmma_n(float* d, uint64_t da, uint64_t db) {   // accumulate (scale-d 1)
  static_assert(N_ == 256 || N_ == 128 || N_ == 96 || N_ == 64, "wgmma_n");
  if constexpr (N_ == 128) wgmma128(d, da, db, 1); else wgmma64(d, da, db, 1);
}

// Packet slot of CTA c's segment on tile t (its segments are tiles c*UPC/KB and the next one).
// Stage s of the W ring and of the x ring (one ring of W + x stages when XST is 0).
__device__ __forceinline__ uint32_t w_at(const uint8_t* smem, int s) { return su32(smem + (XST ? s * WSB : s * SB)); }
__device__ __forceinline__ uint32_t x_at(const uint8_t* smem, int s) {
  return su32(smem + (XST ? ST * WSB + s * XSB : s * SB + WSB));
}


// A CTA's segments: (tile, first k-block, k-block step, k-block count, packet slot, index in the tile's group); <= 2.
struct Seg { int t, k0, step, nb, slot, gi; };
#ifndef Q256_OWN
#define Q256_OWN 0  // 1: the own reduce slice of a CTA's last segment stays in smem as FP32, never in a global packet
#endif
#ifndef Q256_ZP
#define Q256_ZP 1    // XCH 4 zero protocol: 1 = release publish; 2 = relaxed publish (probe); 0 = no zeroing, no wait (probe)
#endif
#ifndef Q256_EH
#define Q256_EH 1    // XCH 4: each slab leaves in two token halves; half 0's bulk op overlaps half 1's stmatrix
#endif
// Interleaved split: tile t has 8 contributors for t < 2, else 7 (2 x 8 + 16 x 7 = 128 CTAs); contributor j takes
// k-blocks j, j + n, j + 2n, ...: a tile's contributors read adjacent row pieces of the same 128 W rows together.
// Q256_IL 2 balances it: a 7-way tile's contributors stop at k-block 125 (18 each) and its last 2 k-blocks go to one
// CTA of the 8-way tiles (16 + 2 = 18), so every CTA runs exactly 18 k-blocks (IL 1: 19 for two CTAs per 7-way tile).
static_assert(NT == 18 && 2 * 8 + 16 * 7 == G && BK == 64, "interleave groups");
static_assert(Q256_WSTEP == 0 || (Q256_IL == 1 && Q256_PK == 1 && Q256_PF == 0), "step-major W: IL 1, packed, no PF");
static_assert(Q256_KROT == 0 || (Q256_IL == 1 && Q256_WSTEP == 0 && Q256_PF == 0), "KROT: IL 1, tile-major W, no PF");
__device__ __forceinline__ int il_lo(int t) { return t < 2 ? 8 * t : 16 + 7 * (t - 2); }
__device__ __forceinline__ int il_tile(int c) { return c < 16 ? c / 8 : 2 + (c - 16) / 7; }
constexpr int RH = Q256_IL == 2 ? 2 : 3;   // reduce rounds: IL 1 7-way slices hold up to 5 units = 640 positions
static_assert(Q256_XCH != 3 || Q256_IL == 1, "XCH 3 stages in the drained ring: one segment per CTA");
// XCH 4 under IL 2: a two-segment CTA stages its first partial at ring stages 2-3 while its 2-block second segment
// loads into stages 0-1 (k-blocks 16 and 17 of a 4-stage ring), and adds it by TMA while that segment runs.
static_assert(Q256_XCH != 4 || Q256_IL == 1 || (Q256_IL == 2 && ST == 4 && XST == 0), "XCH 4 split");
constexpr int SRS = BW + 8;   // XCH 3 staging tile [token][W row], rows padded to 272 B (conflict-free stmatrix)
static_assert(M * SRS * 2 <= RING && (M * N) % (8 * G) == 0, "XCH 3 staging");
constexpr int SLAB = M * 128, HN = Q256_HN;   // XCH 4: one [256 tokens][64 W rows] BF16 slab per warpgroup
static_assert(HN == 1 || HN == 2 || HN == 4 || HN == 8, "XCH 4 token parts");
static_assert(2 * SLAB <= RING && 2 * NT <= 64, "XCH 4 slabs and counters");
static_assert(Q256_RP == 0 || (Q256_RP <= 3 && Q256_XCH == 4 && Q256_IL == 1 && ST == 4 && XST == 0
                               && ((Q256_RPP == 2 && HN == 2) || (Q256_RPP == 3 && HN == 8))),
              "RP form: XCH 4 TMA adds (halves: 128-row boxes; thirds: 32-row boxes), IL 1, 4 x 48 KB ring");
__device__ __forceinline__ int segs_of(int c, Seg* sg) {
  const int t = il_tile(c), j = c - il_lo(t), n = t < 2 ? 8 : 7;
  sg[0] = Seg{t, j, n, (KB - j + n - 1) / n, c, j};
  return 1;
}

template <int MODE>
__global__ void __launch_bounds__(THREADS, 1)
q256_gemm(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
          const __grid_constant__ CUtensorMap to,
          const uint8_t* __restrict__ wpk, __nv_bfloat16* __restrict__ ws, __nv_bfloat16* __restrict__ out, int* __restrict__ ctr) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + RING);
  uint64_t* empty = full + ST;
  uint64_t* xfull = empty + ST;
  uint64_t* xempty = xfull + XST;
  uint64_t* zbar = xempty + XST;   // XCH 4: completes once every contributor of this CTA's tile has zeroed its slice
  const int wg = threadIdx.x >> 7;
  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; ++s) {
      mbar_init(su32(&full[s]), 1);
      mbar_init(su32(&empty[s]), 2);
    }
    for (int s = 0; s < XST; ++s) {
      mbar_init(su32(&xfull[s]), 1);
      mbar_init(su32(&xempty[s]), 2);
    }
    mbar_init(su32(zbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) stamp(ws, 0);
  Seg sg[2];
  const int nseg = segs_of(blockIdx.x, sg);

  if (wg == 0) {   // producer warpgroup: one thread issues the ring
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (threadIdx.x == 0 || (XST && threadIdx.x == 32)) {   // XST: warp 1 issues the x ring, warp 0 the W ring
      const bool xr = threadIdx.x == 32;
      const int ns = xr ? XST : ST;
      uint64_t* fb = xr ? xfull : full;
      uint64_t* eb = xr ? xempty : empty;
      if constexpr (MODE != 1) {
        if (!xr) asm volatile("prefetch.tensormap [%0];" :: "l"(&tw) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        if (Q256_XCH == 4 && !xr) asm volatile("prefetch.tensormap [%0];" :: "l"(&to) : "memory");
      }
      const uint64_t pw = pol_first(), px = pol_last();
      if constexpr (MODE != 1) {
        if (Q256_PFX && !xr) pf_box(&tx, (int)blockIdx.x * BK, 0);   // KB == G: the 128 CTAs cover all of x once
#if Q256_PK
        // blocks ST .. PF-1 are prefetched by no loop step (the step for block r prefetches r + PF)
        if (Q256_PF > ST && !xr)
          for (int r = ST; r < Q256_PF && r < sg[0].nb; ++r)
            pf_l2(wpk + (size_t)(sg[0].t * KB + sg[0].k0 + r * sg[0].step) * WSB, WSB);
#endif
      }
      int i = 0;
      for (int e = 0; e < nseg; ++e) {
        const Seg cs = e ? sg[1] : sg[0];   // constant indices: sg stays in registers (a runtime sg index is a stack frame)
        for (int r = 0; r < cs.nb; ++r, ++i) {
          const int kb = cs.k0 + (Q256_KROT ? (r + cs.t) % cs.nb : r) * cs.step, s = i % ns;
          if (i >= ns) mbar_wait(su32(&eb[s]), ((i / ns) - 1) & 1);
          if (!xr) {
            mbar_expect(su32(&fb[s]), XST ? WSB : SB);
            const size_t wblk = Q256_WSTEP ? (size_t)r * G + blockIdx.x : (size_t)(cs.t * KB + kb);
            bulk1d(w_at(smem, s), wpk + wblk * WSB, WSB, su32(&fb[s]), pw);
          }
          if (xr || !XST) {
#pragma unroll
            for (int qb = 0; qb < Q256_XB; ++qb)   // a 64-row sub-box keeps the SW128 phase (8 KB = 8 x 1024 B)
              tma2d(x_at(smem, s) + (uint32_t)(qb * (XSB / Q256_XB)), &tx, kb * BK, qb * (M / Q256_XB),
                    su32(&fb[s]), px);
          }
        }
      }
      if (threadIdx.x == 0) stamp(ws, 9);
    }
#if Q256_XCH == 4
    else if (MODE == 3 && Q256_ZP && threadIdx.x >= 64) {   // warps 2-3: zero this CTA's token slice of its tile's out columns
      const int t = il_tile(blockIdx.x), j = blockIdx.x - il_lo(t), zt = threadIdx.x - 64;
      const int n = t < 2 ? 8 : 7;   // the contributors that zero tile t (IL 1 and IL 2 alike)
      // IL 2: CTAs 0-15 also add k-blocks 126-127 of 7-way tile 2 + c, whose zeroes they wait for too; every tile then
      // has 8 pollers (7-way: its 7 contributors + that CTA).
      const int tx = (Q256_IL == 2 && blockIdx.x < 16) ? 2 + (int)blockIdx.x : -1;
      const int r0 = M * j / n, r1 = M * (j + 1) / n;
      mbar_wait(su32(&full[ST - 1]), 0);   // ZLATE 2: the zero warps start their zero stores once the whole first ring fill has landed
      for (int e = zt; e < (r1 - r0) * (BW / 8); e += 64)
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};"
                     :: "l"(out + (size_t)(r0 + e / (BW / 8)) * N + t * BW + (e % (BW / 8)) * 8), "r"(0) : "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");   // generic zero stores -> the async-proxy adds
      asm volatile("bar.sync 4, 64;" ::: "memory");
      if (zt == 0) {
        stamp(ws, 1);
        // Publish, then wait (under the mainloop) until all n contributors of the tile zeroed theirs; relaxed polls
        // with one acquire at the end, so no MEMBAR or L1 invalidate per poll.
        const uint32_t* zc = reinterpret_cast<const uint32_t*>(ctr + t);
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ctr + t) : "memory");
        stamp(ws, 2);
        const uint32_t* zx = reinterpret_cast<const uint32_t*>(ctr + (tx >= 0 ? tx : t));
        const uint32_t nx = tx >= 0 ? 7u : (uint32_t)n;
        uint64_t t0 = 0;
        for (uint32_t it = 0; ld_relaxed(zc) < (uint32_t)n || ld_relaxed(zx) < nx; ++it) {
          __nanosleep(128);
          if ((it & 15) == 15) {
            const uint64_t tn = gtime();
            if (t0 == 0) t0 = tn;
            else if (tn - t0 > 200000000ull) __trap();
          }
        }
        (void)ld_acquire(ctr + t);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        stamp(ws, 3);
        mbar_arrive(su32(zbar));
        const auto polled = [&](int tt, int np) {   // the tile's last poller: the next launch starts from zero
          if (atomicAdd(ctr + 32 + tt, 1) == np - 1) {
            ctr[tt] = 0;
            ctr[32 + tt] = 0;
          }
        };
        polled(t, Q256_IL == 2 ? 8 : n);
      }
    }
#endif
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int g = wg - 1, wt = threadIdx.x & 127, ct = threadIdx.x - 128;
  float acc[128];
  const auto release = [&](int b) {   // k-block b's stages are free again
    mbar_arrive(su32(&empty[b % ST]));
  };
#if Q256_RP
  // RP drain overlap (XCH 4, IL 1): the last RP k-blocks run twice at n128, tokens 0-127 first. The token-0-127 half
  // of the partial is then final: it is staged and its TMA add issued, and only then do the same RP k-blocks (still in
  // the ring) run for tokens 128-255, under the add, so only a 32 KB half per CTA drains after the last wgmma.
  // Staging must come first: with the next portion's wgmmas in flight, the STSM staging + proxy fence waited for them
  // (stamps: half 0 issued ~1.0 us after phase 1 = the whole of phase 2, no overlap).
  static_assert(Q256_RPT0 % 32 == 0 && Q256_RPT1 % 32 == 0 && Q256_RPT0 + Q256_RPT1 < M
                && 2 * (Q256_RPT0 + Q256_RPT1) * 128 <= SB, "RP3 portions: 32-token boxes, slabs 0 and 1 in one stage");
  // RP3: the last RP k-blocks run three times, for tokens [0, P0), [P0, P0 + P1) and [P0 + P1, 256) (accumulators
  // acc[0..P0/2), ...: n8 group j sits at acc[4j..4j+3]). Each portion is staged and TMA-added (32-row boxes) while
  // the next one runs, so only the last portion drains after the last wgmma.
  constexpr int P0 = Q256_RPT0, P1 = Q256_RPT1, P2 = M - P0 - P1;
  if constexpr (MODE == 3) {
    const Seg cs = sg[0];
    const int nf = cs.nb - Q256_RP;
    const int w4 = wt >> 5, l = wt & 31, m = l >> 3, ch = 2 * w4 + (m & 1);
    const auto stage_q = [&](uint32_t slab, int q, int base) {   // 16 tokens of acc[8q..8q+7] at rows tok - base
      const int tok = 16 * q + 8 * (m >> 1) + (l & 7) - base;
      stsm4t(slab + (uint32_t)(tok * 128 + ((ch ^ (l & 7)) << 4)), pack2(acc[8 * q], acc[8 * q + 1]),
             pack2(acc[8 * q + 2], acc[8 * q + 3]), pack2(acc[8 * q + 4], acc[8 * q + 5]),
             pack2(acc[8 * q + 6], acc[8 * q + 7]));
    };
    for (int r = 0; r < nf; ++r) {
      const int s = r % ST;
      mbar_wait(su32(&full[s]), (r / ST) & 1);
      const uint64_t da = make_desc(w_at(smem, s) + g * 64 * BK * 2), db = make_desc(x_at(smem, s));
      wg_fence();
      wgmma256(acc, da, db, r != 0);
#pragma unroll
      for (int k = 1; k < KS; ++k) wgmma256(acc, da + (uint64_t)(2 * k), db + (uint64_t)(2 * k), 1);
      wg_commit();
      wg_wait<1>();
      if (r > 0 && wt == 0) release(r - 1);
    }
    for (int r = nf; r < cs.nb; ++r) {   // portion 0: tokens [0, P0)
      const int s = r % ST;
      mbar_wait(su32(&full[s]), (r / ST) & 1);
      const uint64_t da = make_desc(w_at(smem, s) + g * 64 * BK * 2), db = make_desc(x_at(smem, s));
      wg_fence();
#pragma unroll
      for (int k = 0; k < KS; ++k) wgmma_n<P0>(acc, da + (uint64_t)(2 * k), db + (uint64_t)(2 * k));
      wg_commit();
      wg_wait<1>();
      if (r == nf && wt == 0) release(nf - 1);
    }
    wg_wait<0>();
    fence_acc(acc);
    if (wt == 0) stamp(ws, 4 + 6 * g);
    bar_cons();   // both warpgroups are past every read of block nb - 4's stage (slabs 0 and 1 live there)
    const uint32_t free_stage = su32(smem) + (uint32_t)((cs.nb % ST) * SB);
    const uint32_t slab0 = free_stage + (uint32_t)(g * P0 * 128), slab1 = free_stage + (uint32_t)((2 * P0 + g * P1) * 128);
#pragma unroll
    for (int q = 0; q < P0 / 16; ++q) stage_q(slab0, q, 0);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (wt == 0) {
      if (Q256_ZP) mbar_wait(su32(zbar), 0);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    asm volatile("bar.sync %0, 128;" :: "r"(2 + g) : "memory");
    if (wt == 0) {
#pragma unroll
      for (int b = 0; b < P0 / 32; ++b) bulk_out<1>(&to, cs.t * BW + 64 * g, 32 * b, slab0 + (uint32_t)(b * 32 * 128));
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      stamp(ws, 5 + 6 * g);
    }
    wg_fence();
    for (int r = nf; r < cs.nb; ++r) {   // portion 1: issued after slab 0's add, runs under it
      const int s = r % ST;
      const uint64_t da = make_desc(w_at(smem, s) + g * 64 * BK * 2), db = make_desc(x_at(smem, s) + (uint32_t)(P0 * BK * 2));
#pragma unroll
      for (int k = 0; k < KS; ++k) wgmma_n<P1>(acc + P0 / 2, da + (uint64_t)(2 * k), db + (uint64_t)(2 * k));
    }
    wg_commit();
    wg_wait<0>();
    fence_acc(acc);
#pragma unroll
    for (int q = P0 / 16; q < (P0 + P1) / 16; ++q) stage_q(slab1, q, P0);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + g) : "memory");
    if (wt == 0) {
#pragma unroll
      for (int b = 0; b < P1 / 32; ++b) bulk_out<1>(&to, cs.t * BW + 64 * g, P0 + 32 * b, slab1 + (uint32_t)(b * 32 * 128));
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
    wg_fence();
    for (int r = nf; r < cs.nb; ++r) {   // portion 2: issued after slab 1's add, runs under it
      const int s = r % ST;
      const uint64_t da = make_desc(w_at(smem, s) + g * 64 * BK * 2);
      const uint64_t db = make_desc(x_at(smem, s) + (uint32_t)((P0 + P1) * BK * 2));
#pragma unroll
      for (int k = 0; k < KS; ++k) wgmma_n<P2>(acc + (P0 + P1) / 2, da + (uint64_t)(2 * k), db + (uint64_t)(2 * k));
    }
    wg_commit();
    wg_wait<0>();
    fence_acc(acc);
    bar_cons();   // both warpgroups' portion-2 reads of the last stages are done
    const uint32_t slab2 = su32(smem) + (uint32_t)(((cs.nb - 1) % ST) * SB + g * P2 * 128);
#pragma unroll
    for (int q = (P0 + P1) / 16; q < 16; ++q) stage_q(slab2, q, P0 + P1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + g) : "memory");
    if (wt == 0) {
#pragma unroll
      for (int b = 0; b < P2 / 32; ++b) bulk_out<1>(&to, cs.t * BW + 64 * g, P0 + P1 + 32 * b, slab2 + (uint32_t)(b * 32 * 128));
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      stamp(ws, 6 + 6 * g);
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      stamp(ws, 7 + 6 * g);
    }
    return;
  }
#endif  // Q256_RP
  int it = 0, rel = 0;
  for (int e = 0; e < nseg; ++e) {
    const Seg cs = e ? sg[1] : sg[0];
    for (int r = 0; r < cs.nb; ++r, ++it) {
      const int s = it % ST, sx = XST ? it % XST : s;
      mbar_wait(su32(&full[s]), (it / ST) & 1);
    }
    while (rel < it) {
      ++rel;
    }
    fence_acc(acc);
#if Q256_XCH == 4
#endif
  }
}

// ------------------------------------------------------------------------------------------------ host
using EncodeFn = decltype(&cuTensorMapEncodeTiled);
EncodeFn g_encode = nullptr;

void init_encode() {
  if (g_encode) return;
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult status;
  C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
  TORCH_CHECK(status == cudaDriverEntryPointSuccess && fn, "cuTensorMapEncodeTiled unavailable");
  g_encode = reinterpret_cast<EncodeFn>(fn);
}

// [rows, K] BF16, K contiguous -> a 2D box of BK K elements x box_rows rows, BK*2-byte swizzle.
CUtensorMap make_map(const at::Tensor& t, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
  const cuuint64_t strides[1] = {(cuuint64_t)t.stride(0) * 2};
  const cuuint32_t box[2] = {(cuuint32_t)BK, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult rc = g_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, estr,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, BK == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)rc);
  return m;
}

// XCH 4: out [256, 2304] BF16 as boxes of 64 columns x (256 / HN) rows, 128-byte swizzle (the slab image).
CUtensorMap make_out_map(const at::Tensor& out) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)N * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)(M / HN)};
  const cuuint32_t estr[2] = {1, 1};
  CUresult rc = g_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "cuTensorMapEncodeTiled (out) failed: ", (int)rc);
  return m;
}

template <int MODE>
void launch(const CUtensorMap& tw, const CUtensorMap& tx, const CUtensorMap& to, const at::Tensor& wpk, at::Tensor& ws,
            at::Tensor& out, at::Tensor& ctr) {
  static bool once = false;
  if (!once) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(q256_gemm<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    once = true;
  }
  q256_gemm<MODE><<<G, THREADS, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      tw, tx, to, reinterpret_cast<const uint8_t*>(wpk.data_ptr()), reinterpret_cast<__nv_bfloat16*>(ws.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      ctr.data_ptr<int>());
  C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace
}  // namespace q256

void q256_run(torch::Tensor x, torch::Tensor w, torch::Tensor wpk, torch::Tensor out, torch::Tensor ws, torch::Tensor ctr,
              int64_t mode) {
  using namespace q256;
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && out.is_cuda() && ws.is_cuda() && ctr.is_cuda(), "q256: cuda tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16
              && ws.scalar_type() == at::kBFloat16 && ctr.scalar_type() == at::kInt, "q256: dtypes");
  TORCH_CHECK(x.dim() == 2 && x.size(0) == M && x.size(1) == K && x.is_contiguous(), "q256: x [256, 8192]");
  TORCH_CHECK(w.dim() == 2 && w.size(0) == N && w.size(1) == K && w.is_contiguous(), "q256: w [2304, 8192]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N && out.is_contiguous(), "q256: out [256, 2304]");
  TORCH_CHECK(ws.numel() >= (int64_t)2 * G * PKT && ctr.numel() >= 64, "q256: workspace");
  TORCH_CHECK(!Q256_PK || (wpk.is_cuda() && wpk.is_contiguous() && wpk.numel() * wpk.element_size() == (Q256_WSTEP ? (int64_t)19 * G * WSB : (int64_t)N * K * 2)
                           && ((uintptr_t)wpk.data_ptr() & 127) == 0), "q256: packed W");
  TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0
              && ((uintptr_t)out.data_ptr() & 15) == 0, "q256: alignment");
  init_encode();
  const CUtensorMap tw = make_map(w, BW), tx = make_map(x, M / Q256_XB), to = Q256_XCH == 4 ? make_out_map(out) : tx;
  switch (mode) {
    case 3: launch<3>(tw, tx, to, wpk, ws, out, ctr); break;
    default: TORCH_CHECK(false, "q256: mode");
  }
}
'''
_Q256_CPP=("#include <torch/extension.h>\nvoid q256_run(torch::Tensor x, torch::Tensor w, torch::Tensor wpk, "
 "torch::Tensor out, torch::Tensor ws, torch::Tensor ctr, int64_t mode);\n")
_Q256_MODE=3
_Q256_PK=1
_Q256_BK=64
_Q256_EXT=None
def _q256_build():
 global _Q256_EXT
 if _Q256_EXT is None:
  _Q256_EXT=load_inline("pp256_"+hashlib.sha256(_Q256_CUDA.encode()).hexdigest()[:12],_Q256_CPP,
   cuda_sources=_Q256_CUDA,functions=["q256_run"],extra_cflags=["-O3","-std=c++20"],
   extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],with_cuda=True,verbose=False)
 return _Q256_EXT
def _q256_pack(w,bk):
 nt,nk,ch=2304//128,8192//bk,bk//8
 src=w.view(nt,128,nk,bk).permute(0,2,1,3).contiguous().view(nt,nk,128,ch,8)
 r=torch.arange(128,device=w.device).view(128,1).expand(128,ch)
 c=torch.arange(ch,device=w.device).view(1,ch).expand(128,ch)
 dst=c^((r&7)if bk==64 else((r>>1)&3))
 out=torch.empty_like(src)
 out[:,:,r,dst]=src
 return out.view(-1)
def _q256_call(x,bank):
 out=torch.empty((256,2304),dtype=torch.bfloat16,device=x.device)
 bank[0].q256_run(x,bank[1],bank[4],out,bank[2],bank[3],_Q256_MODE)
 return out
_q256_parent_prepare=prepare
_q256_parent_kernel=kernel_fn
def prepare(weights):
 state=_q256_parent_prepare(weights)
 w=weights["qkv_gate"]
 try:
  if not(tuple(w.shape)==(2304,8192)and w.dtype==torch.bfloat16 and w.is_cuda and w.is_contiguous()
   and torch.cuda.get_device_capability(w.device)==(9,0)
   and torch.cuda.get_device_properties(w.device).multi_processor_count>=128):
   raise ValueError("device or weight layout")
  ext=_q256_build()
  bank=(ext,w,torch.full((256*32768,),-1,dtype=torch.int16,device=w.device).view(torch.bfloat16),
   torch.zeros((64,),dtype=torch.int32,device=w.device),_q256_pack(w,_Q256_BK)if _Q256_PK else w)
  worst=0.0
  for seed in(1,2,3):
   g=torch.Generator(device=w.device).manual_seed(seed)
   x=torch.randn((256,8192),dtype=torch.bfloat16,device=w.device,generator=g)
   out=_q256_call(x,bank)
   _q256_call(x,bank)
   torch.cuda.synchronize(w.device)
   ref=x.double()@w.double().t()
   err=float((out.double()-ref).norm()/ref.norm().clamp_min(1e-30))
   row=float(((out.double()-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-30)).max())
   if not(err<6e-3 and row<2e-2):
    raise ValueError("q256 numerics err=%.3g row=%.3g"%(err,row))
   worst=max(worst,err)
  g=torch.Generator(device=w.device).manual_seed(11)
  cols=torch.randint(0,8192,(256,),device=w.device,generator=g)
  pw2=torch.randint(-3,4,(256,),device=w.device,generator=g).double()
  x=torch.zeros((256,8192),dtype=torch.bfloat16,device=w.device)
  x[torch.arange(256,device=w.device),cols]=torch.pow(2.0,pw2).to(torch.bfloat16)
  out=_q256_call(x,bank)
  torch.cuda.synchronize(w.device)
  ref=x.double()@w.double().t()
  row=float(((out.double()-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-30)).max())
  if not row<1e-3:
   raise ValueError("q256 one-hot rows err=%.3g"%row)
  print("Q256 mode=%d admitted err=%.3g"%(_Q256_MODE,worst),flush=True)
  state["_q256"]=bank
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  print("OKC FALLBACK s25 q256 refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
 return state
def kernel_fn(data,state):
 x,cfg=data["x"],data["config"]
 bank=state.get("_q256")
 if(bank is not None and cfg["layer"]=="qkv_gate"and cfg["m"]==256 and x.ndim==2
  and tuple(x.shape)==(256,8192)and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
  and x.device==bank[1].device and x.data_ptr()%16==0):
  return _q256_call(x,bank)
 return _q256_parent_kernel(data,state)
_S24T_CUDA = r'''
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint64_t s24_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void s24_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void s24_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void s24_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void s24_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nS24W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra S24W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void s24_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void s24_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ unsigned long long s24_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void s24_red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void s24_wg(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db));
}

__global__ void s24_mark_kernel(unsigned long long* b, int i) { if (threadIdx.x == 0) b[i] = s24_gt(); }

template <int QS, int ROT, int ORD, int FL>
__global__ void __launch_bounds__(192, 1) s24_kernel(const __grid_constant__ CUtensorMap mapX,
    const unsigned char* __restrict__ wrep, float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt,
    unsigned long long* __restrict__ stp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr bool NOH = (FL & 1) != 0, NOD = (FL & 2) != 0, EMPTY = (FL & 4) != 0, AR = (FL & 8) != 0;
  constexpr bool PI = (FL & 16) != 0, RD = (FL & 32) != 0, STAMP = (FL & 64) != 0, MT2 = (FL & 128) != 0;
  constexpr bool KBI = (FL & 256) != 0, XF = (FL & 512) != 0, N1 = (FL & 1024) != 0, CD = (FL & 2048) != 0;
  constexpr bool NOPF = (FL & 4096) != 0, PFL = (FL & 8192) != 0, EARLY = (FL & 16384) != 0, HF = (FL & 32768) != 0;
  constexpr int WB = 64 * 128, ST = 3 * WB;
  extern __shared__ __align__(1024) unsigned char s24_smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  unsigned long long* sp16 = STAMP ? stp + 16 * blockIdx.x : nullptr;
  if (STAMP && tid == 0) { sp16[0] = s24_gt(); unsigned int smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); sp16[15] = smid; }
  if (EMPTY) return;
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(s24_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  if (CD) { S = 16; ntt = 2; }
  if (HF && warp == 5) {   // HF helper: clear + count from entry, never joins the CTA barrier
    if (NOH) return;
    const int n4 = M * 64;
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = (int)blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      int old;
      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(zcnt) : "memory");
      const int target = (old / (int)gridDim.x + 1) * (int)gridDim.x;
      if (STAMP) sp16[7] = s24_gt();
      unsigned long long t0 = s24_gt(), t1;
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        t1 = s24_gt();
        if (t1 - t0 > 2000000000ull) __trap();
        __nanosleep(128);
      }
      if (STAMP) sp16[8] = s24_gt();
    }
    __syncwarp();
    asm volatile("bar.sync 2, 64;" ::: "memory");   // warp 0 arrives after the mbarrier inits: zbar is initialised
    if (lane == 0) s24_mbar_arrive(zbar);
    return;
  }
  const int bx = blockIdx.x;
  int rt, tt, sp;
  if (ORD == 0) { rt = bx & 3; tt = (bx >> 2) % ntt; sp = (bx >> 2) / ntt; }
  else if (ORD == 1) { tt = bx % ntt; rt = (bx / ntt) & 3; sp = (bx / ntt) >> 2; }
  else if (ORD == 2) { rt = bx & 3; sp = (bx >> 2) % S; tt = (bx >> 2) / S; }
  else if (ORD == 3) { sp = bx % S; rt = (bx / S) & 3; tt = (bx / S) >> 2; }
  else if (ORD == 4) { tt = bx % ntt; sp = (bx / ntt) % S; rt = (bx / ntt) / S; }
  else if (ORD == 5) { const int c = (int)(__brev((unsigned)bx) >> 25); rt = c & 3; tt = (c >> 2) % ntt; sp = (c >> 2) / ntt; }
  else { sp = bx % S; tt = (bx / S) % ntt; rt = (bx / S) / ntt; }
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  if (PI) {
    if (warp == 4) {
      if (lane < QS) { s24_mbar_init(fullb + 8 * lane, 1); s24_mbar_init(emptyb + 8 * lane, 1); }
      if (lane == QS) s24_mbar_init(zbar, 1);
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      __syncwarp();
      asm volatile("bar.arrive 2, 192;" ::: "memory");
    } else {
      asm volatile("bar.sync 2, 192;" ::: "memory");
    }
  } else {
    if (tid == 0) {
      if (!NOPF && !PFL) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
      for (int i = 0; i < QS; ++i) { s24_mbar_init(fullb + 8 * i, 1); s24_mbar_init(emptyb + 8 * i, 1); }
      s24_mbar_init(zbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (PFL) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
      if (EARLY) {
        if (STAMP) sp16[1] = s24_gt();
        const int n0 = nk < QS ? nk : QS;
        for (int i = 0; i < n0; ++i) {
          const uint32_t fb = fullb + 8 * i, st = sbase + i * ST;
          const int kb = kb0 + i;
          s24_mbar_expect(fb, (uint32_t)ST);
          const size_t wch = KBI ? (size_t)(kb * 4 + rt) : (size_t)(rt * 128 + kb);
          if (XF) s24_tma2d(st + 2 * WB, &mapX, fb, kb * 64, tt * 64);
          s24_bulk(st, wrep + wch * (size_t)(2 * WB), (uint32_t)(2 * WB), fb);
          if (!XF) s24_tma2d(st + 2 * WB, &mapX, fb, kb * 64, tt * 64);
        }
      }
    }
    if (HF) {
      if (warp == 0 && !NOH) asm volatile("bar.arrive 2, 64;" ::: "memory");
      asm volatile("bar.sync 3, 160;" ::: "memory");
    } else {
      __syncthreads();
    }
  }
  if (N1 && ntt > 0) return;   // N1: the real binary, no body (run-time test the compiler cannot fold)
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    if (NOH) return;
    int target = 0;
    if (!AR && lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = bx * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      if (AR) {
        int old;
        asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(zcnt) : "memory");
        target = (old / (int)gridDim.x + 1) * (int)gridDim.x;
      } else {
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      }
      if (STAMP) sp16[7] = s24_gt();
      unsigned long long t0 = s24_gt(), t1;
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        t1 = s24_gt();
        if (t1 - t0 > 2000000000ull) __trap();
        __nanosleep(128);
      }
      if (STAMP) sp16[8] = s24_gt();
      s24_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      if (STAMP && !EARLY) sp16[1] = s24_gt();
      for (int i = EARLY ? (nk < QS ? nk : QS) : 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) s24_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        const int kb = kb0 + i;
        s24_mbar_expect(fb, (uint32_t)ST);
        const size_t wch = KBI ? (size_t)(kb * 4 + rt) : (size_t)(rt * 128 + kb);
        if (XF) s24_tma2d(st + 2 * WB, &mapX, fb, kb * 64, tt * 64);
        s24_bulk(st, wrep + wch * (size_t)(2 * WB), (uint32_t)(2 * WB), fb);
        if (!XF) s24_tma2d(st + 2 * WB, &mapX, fb, kb * 64, tt * 64);
      }
    }
    return;
  }
  // consumer warpgroup: D[64 tokens][hi 0..63 | lo 64..127]
  float d[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) d[e] = 0.f;
#pragma unroll
  for (int e = 0; e < 64; ++e) asm volatile("" : "+f"(d[e]));   // C7515 guard: no non-wgmma accumulator defs after this
  const int nloop = MT2 ? nk - 1 : nk;
  for (int i = 0; i < nloop; ++i) {
    const int s = i % QS;
    s24_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    if (STAMP && tid == 0) { if (i == 0) sp16[2] = s24_gt(); if (i == nk - 1) sp16[3] = s24_gt(); }
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + 2 * WB;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) s24_wg(d, s24_desc(b + 32 * k16), s24_desc(a + 32 * k16));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) s24_mbar_arrive(emptyb + 8 * ((i - 1) % QS));
  }
  if (MT2) {   // twin: the last stage runs half its wgmmas
    const int i = nk - 1, s = i % QS;
    s24_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    if (STAMP && tid == 0) sp16[3] = s24_gt();
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + 2 * WB;
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) s24_wg(d, s24_desc(b + 32 * k16), s24_desc(a + 32 * k16));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int e = 0; e < 64; ++e) asm volatile("" : "+f"(d[e]) :: "memory");
  if (STAMP && tid == 0) sp16[4] = s24_gt();
  if (NOD) {
    if (STAMP && tid == 0) { sp16[5] = sp16[4]; sp16[6] = s24_gt(); }
    if (d[0] == 1.234e-37f && M < 0) out[0] = d[1];   // keep the accumulators live
    return;
  }
  if (RD) {
    if (!NOH) s24_mbar_wait(zbar, 0);
    if (STAMP && tid == 0) sp16[5] = s24_gt();
    const int t = tid & 3;
    const int r0 = (tid >> 5) * 16 + ((tid & 31) >> 2);
    const int c0 = tt * 64 + r0, c1 = c0 + 8;
    float* o0 = out + (size_t)c0 * 256 + rt * 64 + 2 * (t & 2);
    float* o1 = out + (size_t)c1 * 256 + rt * 64 + 2 * (t & 2);
    const bool odd = (t & 1) != 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float a0 = d[4 * q] + d[4 * q + 32], a1 = d[4 * q + 1] + d[4 * q + 33];
      const float b0 = d[4 * q + 2] + d[4 * q + 34], b1 = d[4 * q + 3] + d[4 * q + 35];
      const float pa0 = __shfl_xor_sync(0xffffffffu, a0, 1), pa1 = __shfl_xor_sync(0xffffffffu, a1, 1);
      const float pb0 = __shfl_xor_sync(0xffffffffu, b0, 1), pb1 = __shfl_xor_sync(0xffffffffu, b1, 1);
      if ((q & 1) == (t & 1)) {
        if (c0 < M) { if (odd) s24_red4(o0 + 8 * q, pa0, pa1, a0, a1); else s24_red4(o0 + 8 * q, a0, a1, pa0, pa1); }
        if (c1 < M) { if (odd) s24_red4(o1 + 8 * q, pb0, pb1, b0, b1); else s24_red4(o1 + 8 * q, b0, b1, pb0, pb1); }
      }
    }
    if (STAMP && tid == 0) sp16[6] = s24_gt();
    return;
  }
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(s24_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int q = 0; q < 8; ++q) {   // T[token][W row] = hi + lo halves
    const int cl = q * 8 + (tid & 3) * 2;
    *reinterpret_cast<float2*>(T + rl * TP + cl) = make_float2(d[4 * q] + d[4 * q + 32], d[4 * q + 1] + d[4 * q + 33]);
    *reinterpret_cast<float2*>(T + (rl + 8) * TP + cl) = make_float2(d[4 * q + 2] + d[4 * q + 34], d[4 * q + 3] + d[4 * q + 35]);
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (!NOH) s24_mbar_wait(zbar, 0);
  if (STAMP && tid == 0) sp16[5] = s24_gt();
  // drain order ROT: 0 none | 1 ship (split sp starts 8 token rows on, sp and sp + 8 coincide) | 2 sp * 64 (16
  // distinct start rows) | 3 sp * 72 | 4 sp * 64 and odd splits walk the tile backwards
  const int off = ROT == 1 ? (sp * 128) % 1024 : (ROT == 2 || ROT == 4) ? (sp * 64) % 1024 : ROT == 3 ? (sp * 72) % 1024 : 0;
  const bool back = ROT == 4 && (sp & 1);
  for (int j = tid; j < 1024; j += 128) {
    int idx = j + off;
    if (idx >= 1024) idx -= 1024;
    if (back) idx = 1023 - idx;
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * 64 + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      s24_red4(out + (size_t)c * 256 + rt * 64 + qd * 4, v.x, v.y, v.z, v.w);
    }
  }
  if (STAMP && tid == 0) sp16[6] = s24_gt();
#endif
}

CUtensorMap s24_map(const void* ptr, uint64_t rows) {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "s24: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {8192, rows}; cuuint64_t strides[1] = {8192 * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "s24: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

template <int QS, int ROT, int ORD, int FL>
void s24_launch(at::Tensor& wrep, at::Tensor& x, at::Tensor& out, int S, int* zc, unsigned long long* stp, int smem_req) {
  const int M = x.size(0);
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm && S >= 1 && S <= 128, "s24: grid ", grid, " S ", S);
  TORCH_CHECK(ORD != 5 || grid == 128, "s24: ORD 5 needs grid 128");
  TORCH_CHECK(!(FL & 2048) || (S == 16 && ntt == 2), "s24: CD is m128 S16 only");
  TORCH_CHECK(!((FL & 16384) && (FL & 16)), "s24: EARLY and PI exclude each other");
  TORCH_CHECK(!((FL & 32768) && (FL & 16)), "s24: HF and PI exclude each other");
  TORCH_CHECK(!(FL & 64) || stp != nullptr, "s24: STAMP needs a stamp buffer");
  const CUtensorMap mx = s24_map(x.data_ptr(), M);
  const int smem_full = 1024 + QS * 3 * 64 * 128 + 8 * (2 * QS + 1) + 64;
  const int smem = smem_req > 0 ? smem_req : smem_full;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(s24_kernel<QS, ROT, ORD, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_full)); attr = true; }
  s24_kernel<QS, ROT, ORD, FL><<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(
      mx, (const unsigned char*)wrep.data_ptr(), out.data_ptr<float>(), M, S, ntt, zc, stp);
  C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace
void s24t(at::Tensor wrep, at::Tensor x, at::Tensor out, int64_t cfg, int64_t S, int64_t slot, at::Tensor zc,
         at::Tensor stp, int64_t smem) {
  TORCH_CHECK(x.size(1) == 8192 && x.size(0) >= 1 && x.size(0) <= 256 && out.size(1) == 256, "s24: shape");
  int* z = zc.data_ptr<int>() + slot;
  unsigned long long* sp = stp.numel() ? (unsigned long long*)stp.data_ptr() : nullptr;
  switch (cfg) {
    case 0: s24_launch<6, 4, 0, 59392>(wrep, x, out, (int)S, z, sp, (int)smem); break;
    default: TORCH_CHECK(false, "s24: cfg ", cfg);
  }
}
void s24tmark(at::Tensor buf, int64_t i) {
  s24_mark_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)buf.data_ptr(), (int)i);
  C10_CUDA_CHECK(cudaGetLastError());
}
'''
_S24T_CPP='void s24t(at::Tensor wrep, at::Tensor x, at::Tensor out, int64_t cfg, int64_t S, int64_t slot, at::Tensor zc, at::Tensor stp, int64_t smem);\nvoid s24tmark(at::Tensor buf, int64_t i);\n'
_S24T_S=16
_S24T_KBI=False
def _s24t_build():
 return load_inline(name="s24t_fe7fdaf01294",cpp_sources="#include <torch/extension.h>\n"+_S24T_CPP,
  cuda_sources=_S24T_CUDA,functions=["s24t"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],
  no_implicit_headers=True,verbose=False,)
def _s24t_repack(hi,lo):
 r=torch.arange(64,device=hi.device).view(64,1)
 c=torch.arange(8,device=hi.device).view(1,8)
 idx=(c^(r&7)).view(1,1,64,8,1).expand(4,128,64,8,8)
 def sw(t):
  v=t.contiguous().view(4,64,128,8,8).permute(0,2,1,3,4)
  return torch.gather(v,3,idx)
 return torch.stack([sw(hi),sw(lo)],dim=2).contiguous()
def _s24t_install(state,weights):
 w=weights["router"]
 if tuple(w.shape)!=(256,8192)or w.dtype!=torch.float32 or not w.is_cuda:
  return "shape"
 if tuple(torch.cuda.get_device_capability(w.device))!=(9,0):
  return "arch"
 ext=_s24t_build()
 hi=w.to(torch.bfloat16)
 lo=(w-hi.float()).to(torch.bfloat16)
 rep=_s24t_repack(hi,lo)
 if _S24T_KBI:
  rep=rep.permute(1,0,2,3,4,5).contiguous()
 del hi,lo
 zc=torch.zeros(32,dtype=torch.int32,device=w.device)
 nost=torch.empty(0,dtype=torch.int64,device=w.device)
 def fn(x,rep=rep,zc=zc,nost=nost):
  if(x.ndim!=2 or x.dtype!=torch.bfloat16 or x.shape[0]!=128 or x.shape[1]!=8192
   or not x.is_contiguous()or x.data_ptr()%16):
   raise ValueError("s24 input contract")
  y=torch.empty((128,256),dtype=torch.float32,device=x.device)
  ext.s24t(rep,x,y,0,_S24T_S,0,zc,nost,0)
  return y
 try:
  _xvj_validate_od(fn,w,128,"router")
 except Exception as exc:
  return "refused:%s:%s"%(type(exc).__name__,str(exc)[:80])
 routes=dict(state["routes"])
 routes[("router",128)]=fn
 state["routes"]=_V51Frozen(routes)
 state["_s24t_banks"]=(rep,zc,nost)
 return "m128:S%d:6, 4, 0, 59392"%_S24T_S
_s24t_parent_prepare=prepare
def prepare(weights):
 state=_s24t_parent_prepare(weights)
 try:
  why=_s24t_install(state,weights)
 except Exception as exc:
  why="error %s: %s"%(type(exc).__name__,str(exc)[:200])
 if why.startswith("refused")or why.startswith("error")or why in("shape","arch"):
  print("OKC FALLBACK s24 S24T route: "+why,flush=True)
 print("S24T route "+why,flush=True)
 return state
_OLTH_SPLIT=2
_OLTH_CUDA = OLAYER_FAMILY_CUDA.source({'ol*': 'olth'},
 r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
#define TH_SPLIT 2
#define TH_K1 0
OD uint32_t olth_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
""",
 'wait',
 r"""OD void olth_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t olth_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD uint32_t olth_pack(float x, float y) {
  __nv_bfloat162 h=__floats2bfloat162_rn(x,y); return *(uint32_t*)&h;
}
// A never-taken side store on the part's stored words (bit 31 of %smid is never set; ptxas cannot prove it). The
// branch ends the basic block right after the part's STGs, so ptxas cannot sink them below the next part's
// WARPGROUP.DEPBAR; the side path rejoins (no EXIT on it), so no warpgroup.wait is injected at the boundary (C7517).
// The never path is a loop with a run-time trip count: a single side store was if-converted into a predicated STG
// (no block boundary), and the next DEPBAR moved above the part's stores again.
OD void olth_after_stores(uint32_t tok,__nv_bfloat16* sink) {
  uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));
  if((sm_ & tok & 0x80000000u)!=0u) {
    #pragma unroll 1
    for(uint32_t r=0;r<(tok&0xffu);r++) asm volatile("st.global.b32 [%0], %1;" :: "l"(sink+2*r),"r"(r^tok) : "memory");
  }
}
""",
 'tma',
 r"""template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void olth_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  static_assert(BN==128 && BK==128 && TW==1 && PIPE==3 && PACK==1, "olth: the s21 instance only");
  static_assert(TH_SPLIT==1 || TH_SPLIT==2 || TH_SPLIT==4, "olth split");
  constexpr int T=BN*TW,R=64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK;
  constexpr int NP=BN/TH_SPLIT;  // tokens per part
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=olth_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    olth_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==CT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if(tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {olth_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
    return;
  }
  float a[BN/2];
  float c[TH_SPLIT][TH_SPLIT>1?NP/2:1];
  #pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
  #pragma unroll 1
  for(int i=0;i<IT-1;i++) {
    int s=i%ST;
    olth_wait(full+s*8,(i/ST)&1);
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for(int kk=0;kk<BK/16;kk++) {
      uint64_t aw=olth_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
      uint64_t ax=olth_desc(base+s*SB+AB+(kk/4)*T*128+(kk%4)*32);
      olth_mma128(a,aw,ax);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    int done=i-1;
    if(done>=0 && done+ST<IT && tid%128==0) {
      olth_arrive(empty+(done%ST)*8);
    }
  }
  {
    constexpr int i=IT-1,s=i%ST;
    olth_wait(full+s*8,(i/ST)&1);
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    // SPLIT 1: the pin's group on a (bitwise the pin). SPLIT 2 / 4: each token part accumulates the last stage into
    // its own fresh registers c[p] (first k16 with scale-d 0): a sub-range of a's m64n128 register tuple as an
    // m64n64 / m64n32 accumulator makes ptxas serialize every wgmma of the kernel (C7511, 1 DEPBAR per HGMMA).
    // TH_K1 > 0 (late split, LS21): the first TH_K1 k16 steps of the last stage stay m64n128 on a (in part A's commit
    // group); only steps TH_K1..7 run per token part. An m64n64 wgmma takes about as long as an m64n128 one (smem-port
    // bound), so the full split (TH_K1 0) ends part B's MMA ~0.30 us after part A's (probe-1 stamps: p0w 5.67, p1w
    // 5.97); with TH_K1 >= 4 part B's MMA ends inside part A's stores and its own stores follow them without a wait.
    static_assert(TH_SPLIT>1 || TH_K1==0, "olth: the late split needs token parts");
    #pragma unroll
    for(int kk=0;kk<TH_K1;kk++) {
      uint64_t aw=olth_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
      uint64_t ax=olth_desc(base+s*SB+AB+(kk/4)*T*128+(kk%4)*32);
      olth_mma128(a,aw,ax);
    }
    #pragma unroll
    for(int p=0;p<TH_SPLIT;p++) {
      #pragma unroll
      for(int kk=TH_K1;kk<BK/16;kk++) {
        uint64_t aw=olth_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=olth_desc(base+s*SB+AB+(kk/4)*T*128+p*NP*128+(kk%4)*32);
        if constexpr(TH_SPLIT==2) { if(kk==TH_K1) olth_mma64z(c[p],aw,ax); else olth_mma64(c[p],aw,ax); }
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    }
  }
  const int lane=tid&31;
  constexpr int JP=NP/8;  // 8-token chunks per part
#define OLTH_PART(P,WAITN) { \
    asm volatile("wgmma.wait_group.sync.aligned " #WAITN ";" ::: "memory"); \
    _Pragma("unroll") for(int j=(P)*JP*4;j<((P)+1)*JP*4;j++) asm volatile("" : "+f"(a[j]) :: "memory"); \
    if constexpr(TH_SPLIT>1) { \
      _Pragma("unroll") for(int j=0;j<NP/2;j++) asm volatile("" : "+f"(c[P][j]) :: "memory"); \
      _Pragma("unroll") for(int j=0;j<NP/2;j++) a[(P)*JP*4+j]+=c[P][j]; } \
    { uint32_t tok_=0; \
      const uint32_t slab_=base+(P)*SB; \
      _Pragma("unroll") for(int j=(P)*JP;j<((P)+1)*JP;j++) { \
        uint32_t d_=slab_+2*((8*(j-(P)*JP)+(lane&7))*72+16*(tid>>5)+((lane&15)>>3)*8); \
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d_),"r"(olth_pack(a[4*j],a[4*j+1])),"r"(olth_pack(a[4*j+2],a[4*j+3])) : "memory"); } \
      asm volatile("bar.sync 1,128;" ::: "memory"); \
      _Pragma("unroll") for(int r=0;r<NP*8/128;r++) { \
        const int q_=tid+128*r,tk_=q_>>3,c_=q_&7; uint32_t v0_,v1_,v2_,v3_; \
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(v0_),"=r"(v1_),"=r"(v2_),"=r"(v3_) : "r"(slab_+tk_*144+c_*16) : "memory"); \
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(out+(long)(mt*T+(P)*NP+tk_)*8192+nt*R+c_*8),"r"(v0_),"r"(v1_),"r"(v2_),"r"(v3_) : "memory"); \
        tok_^=v0_^v1_^v2_^v3_; } \
      if((P)+1<TH_SPLIT) olth_after_stores(tok_,out); } }
  // Without the block end after each part's stores, ptxas hoisted the next part's WARPGROUP.DEPBAR above them (to
  // interleave the epilogues), so no store left before the last wgmma retired. A branch whose other path exits
  // (if(m>0){next part}) made ptxas inject a warpgroup.wait before it (C7517): same result.
  OLTH_PART(0,1)
  OLTH_PART(1,0)
#undef OLTH_PART
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
""",
 'map',
 r"""namespace {  // internal linkage: the olth launcher's static is its own
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int olth_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int SMEM=ST*((64+T)*BK*2+16);
  auto fn=olth_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  if(m!=T) return -98;
  CUtensorMap tw,tx;
  int rc=olth_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=olth_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
}  // namespace
""",
 'launch')
_OLTH_CPP='#include <pybind11/pybind11.h>\n#include <stdint.h>\nint olth_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
_OLTH_CFG=(128,128,4,3,1,1,1)
def _olth_source():
 fns=[]
 for n,sd,sfx in((128,1,''),(64,1,''),(64,0,'z'),(32,1,''),(32,0,'z')):
  regs=','.join('%'+str(i)for i in range(n//2))
  outs=','.join(('"+f"(a['if sd else '"=f"(a[')+str(i)+'])'for i in range(n//2))
  fns.append('OD void olth_mma'+str(n)+sfx+'(float* a,uint64_t w,uint64_t x) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n'
   +str(n)+'k16.f32.bf16.bf16 {'+regs+'}, %'+str(n//2)+', %'+str(n//2+1)
   +', '+str(sd)+', 1, 1, 0, 0;" : '+outs+' : "l"(w),"l"(x));\n}')
 case='case 0: return olth_launch_t<%s>(x,w,out,m,stream,query);'%','.join(map(str,_OLTH_CFG))
 return _OLTH_CUDA.replace('@@MMA@@','\n'.join(fns)).replace('@@CASES@@',case)
def _olth_check(run,w,bank):
 pin=build_olayer([OLAYER_NEARBY_CONFIGS[128]]).ol_launch
 g=torch.Generator(device=w.device).manual_seed(21021)
 xs=[torch.randn(128,1024,generator=g,device=w.device).to(torch.bfloat16),
  (torch.randn(128,1024,generator=g,device=w.device)*7.0).to(torch.bfloat16)]
 oh=torch.zeros(128,1024,device=w.device,dtype=torch.bfloat16)
 oh[torch.arange(128,device=w.device),(torch.arange(128,device=w.device)*8+3)%1024]=1.0
 xs.append(oh)
 worst,rel,relp,nonfinite=0,0.0,0.0,0
 stream=torch.cuda.current_stream().cuda_stream
 for x in xs:
  mine=torch.full((128,8192),float('nan'),dtype=torch.bfloat16,device=w.device)
  ref=torch.empty((128,8192),dtype=torch.bfloat16,device=w.device)
  rc=run(x,mine)
  if rc:
   return "launch rc %d"%rc
  rc=int(pin(0,x.data_ptr(),bank.data_ptr(),ref.data_ptr(),128,stream,0))
  if rc:
   return "pin launch rc %d"%rc
  torch.cuda.synchronize()
  nonfinite+=int((~torch.isfinite(mine.float())).sum())
  worst=max(worst,int((mine.view(torch.int16)!=ref.view(torch.int16)).sum()))
  y=x.float()@w.float().t()
  rel=max(rel,float((mine.float()-y).norm()/y.norm().clamp_min(1e-30)))
  relp=max(relp,float((ref.float()-y).norm()/y.norm().clamp_min(1e-30)))
 tail=" (%d of %d elements differ from the pin) rel-L2 vs fp32 %.3e, pin %.3e"%(worst,128*8192,rel,relp)
 if nonfinite:
  return "fail %d non-finite elements"%nonfinite+tail
 if worst==0:
  return "ok bitwise"+tail
 return("ok fp32-reassociation"if rel<=relp*1.02+1e-6 else "fail error above the pin's")+tail
_olth_parent_prepare=prepare
_olth_parent_kernel=kernel_fn
def prepare(weights):
 state=_olth_parent_prepare(weights)
 try:
  w=weights.get("o")
  if w is None or tuple(w.shape)!=(8192,1024)or w.dtype!=torch.bfloat16 or not w.is_cuda:
   raise ValueError("o weight not as expected")
  src=_olth_source()
  mod=load_inline('olth_'+hashlib.sha256(src.encode()).hexdigest()[:12],_OLTH_CPP,cuda_sources=src,
   functions=['olth_launch'],
   extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
   no_implicit_headers=True,with_pytorch_error_handling=False)
  bank=pack_olayer(w.contiguous())
  regs=int(mod.olth_launch(0,0,0,0,128,0,1))
  fn=mod.olth_launch
  def run(x,out,_fn=fn,_bank=bank):
   return int(_fn(0,x.data_ptr(),_bank.data_ptr(),out.data_ptr(),128,torch.cuda.current_stream().cuda_stream,0))
  msg=_olth_check(run,w,bank)
  print("OLTH s21 split %d regs/local %d check %s"%(_OLTH_SPLIT,regs,msg),flush=True)
  if not msg.startswith("ok"):
   raise ValueError("check "+msg)
  state["_olth"]=run
  print("OLTH o m=128 routed",flush=True)
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  print("OKC FALLBACK s21 OLTH split %d not admitted: %s: %s; the pin's olayer runs"
   %(_OLTH_SPLIT,type(exc).__name__,str(exc)[:200]),flush=True)
 torch.cuda.empty_cache()
 return state
def kernel_fn(data,state):
 run=state.get("_olth")if isinstance(state,dict)else None
 if run is not None:
  x,cfg=data["x"],data["config"]
  if(cfg["layer"]=="o"and cfg["m"]==128 and cfg.get("n",8192)==8192 and x.dim()==2
   and tuple(x.shape)==(128,1024)and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
   out=torch.empty((128,8192),dtype=torch.bfloat16,device=x.device)
   rc=run(x,out)
   if rc:
    raise RuntimeError("OLTH launch failed: rc %d"%rc)
   return out
 return _olth_parent_kernel(data,state)
import concurrent.futures as _pd_futures
import os as _pd_os
import threading as _pd_threading
import time as _pd_time
_PD_PARENT=load_inline
_PD_TLS=_pd_threading.local()
_PD_GUARD=_pd_threading.Lock()
_PD_NAME_LOCKS={}
_PD_PENDING={}
_PD_ROWS=[]
_PD_T0=[None]
class _PDStop(BaseException):
 pass
def _pd_load_inline(*args,**kw):
 name=kw["name"]if "name"in kw else args[0]
 key=repr((args,sorted(kw.items())))
 pre=getattr(_PD_TLS,"pre",False)
 t=_pd_time.perf_counter()
 with _PD_GUARD:
  lock=_PD_NAME_LOCKS.setdefault(name,_pd_threading.Lock())
  if pre:
   if key in _PD_PENDING:
    raise _PDStop()
   fut=_pd_futures.Future()
   _PD_PENDING[key]=(name,fut)
  else:
   fut=_PD_PENDING.pop(key,(None,None))[1]
 if pre:
  try:
   with lock:
    fut.set_result(_PD_PARENT(*args,**kw))
  except BaseException as exc:
   fut.set_exception(exc)
  if _PD_T0[0]is not None:
   _PD_ROWS.append((name,t-_PD_T0[0],_pd_time.perf_counter()-t,_pd_threading.current_thread().name,
    "b"if fut.exception()is None else "e"))
  raise _PDStop()
 took="-"
 if fut is not None:
  try:
   mod=fut.result()
  except Exception:
   pass
  else:
   took="p"
 if took=="-":
  with lock:
   mod=_PD_PARENT(*args,**kw)
 if _PD_T0[0]is not None:
  _PD_ROWS.append((name,t-_PD_T0[0],_pd_time.perf_counter()-t,_pd_threading.current_thread().name,took))
 return mod
load_inline=_pd_load_inline
def _pd_prebuild(fn,*args):
 _PD_TLS.pre=True
 try:
  fn(*args)
 except _PDStop:
  pass
 except Exception:
  pass
 finally:
  _PD_TLS.pre=False
def _pd_jobs(weights):
 return((tt_lt__lt_build,),(_xvj_build,),(tt_v10_m32x__q_build,),(_v51_sel_cells_qkv8,weights),
  (_p11_smallm2_ext,),(_omr_build,),(_o1rk_build,),(_l1s19o_build,),(_l3rf_build,),
  (build_router,[ROUTER_CONFIGS[0]]),(build_olayer,[OLAYER_NEARBY_CONFIGS[128]]),
  (b2o_build_olayer,[_V51_NC_B2O_CFG]),(tt_v10_tune_build_rl,[_V51_NC_RL_CFG]),
  (_rd_build,_RD_MODE,2304),(_rd_build,_RD_MODE2,4096))
_pd_parent_prepare=prepare
def prepare(weights):
 try:
  sm90=torch.cuda.get_device_capability()==(9,0)
 except Exception:
  sm90=False
 if not sm90:
  return _pd_parent_prepare(weights)
 _PD_T0[0]=t0=_pd_time.perf_counter()
 try:
  cpus=len(_pd_os.sched_getaffinity(0))
 except Exception:
  cpus=_pd_os.cpu_count()or 8
 jobs=_pd_jobs(weights)
 workers=max(4,min(8,cpus//2))
 pool=_pd_futures.ThreadPoolExecutor(max_workers=workers,thread_name_prefix="pd")
 for job in jobs:
  pool.submit(_pd_prebuild,*job)
 try:
  state=_pd_parent_prepare(weights)
 finally:
  pool.shutdown(wait=True)
 with _PD_GUARD:
  left=sorted(name for name,_fut in _PD_PENDING.values())
  _PD_PENDING.clear()
 rows=sorted(_PD_ROWS,key=lambda r:r[1])
 print("PD prebuild %d jobs on %d threads (%d cpus), %d calls taken from the pool, not taken: %s; prepare %.1fs"
  %(len(jobs),workers,cpus,sum(r[4]=="p"for r in rows),",".join(sorted(set(left)))or "-",
  _pd_time.perf_counter()-t0),flush=True)
 print("PD builds "+" ".join("%s@%.1f+%.1f:%s:%s"%(n,a,w,th,p)for n,a,w,th,p in rows),flush=True)
 _PD_T0[0]=None
 return state
import threading as _n32_threading
_N32_CFG={'WS':4,'XS':4,'KS':{'qkv_gate':7},'I32':1,'SL':1,'EARLY':1}
_N32_SHAPE={"qkv_gate":"s10"}
_N32_KNOBS={"KT":1,"FE":1,"UR":1,"LOP":1,"EL":1}
_N32_EDITS = (
 ("m128_kernel", "n32_kernel", 2),
 ("int64_t m128_run(", "int64_t n32_run(", 1),
 ("void m128_keep(float (&D)[64]) {\n#pragma unroll\n  for (int i = 0; i < 64; i++)",
 "void m128_keep(float (&D)[16]) {\n#pragma unroll\n  for (int i = 0; i < 16; i++)", 1),
 ('''__device__ __forceinline__ void m128_mma(float (&D)[64], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %69, 0;\\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\\n}\\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));''',
 '''__device__ __forceinline__ void m128_mma(float (&D)[16], const uint32_t* a, uint64_t desc, int scd) {  // N32: n32
  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %21, 0;\\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\n}\\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));''', 1),
 ("static constexpr int XB = 16384,", "static constexpr int XB = 4096,  /* N32: 32 tokens x 64 k */", 1),
 ("  float D[64];", "  float D[16];", 1),
 ("    for (int i = 0; i < 64; i++) D[i] *= osc;", "    for (int i = 0; i < 16; i++) D[i] *= osc;", 1),
 ("  for (int pp = 0; pp < 8; pp++) {", "  for (int pp = 0; pp < 2; pp++) {  // N32: 32 tokens = 2 x 16", 1),
 ("m128_map(&tx, x.data_ptr(), x.size(1), p.m, 128);", "m128_map(&tx, x.data_ptr(), x.size(1), p.m, 32);", 1),
 ("m128_map(&to, out.data_ptr(), p.N, p.m, 128);", "m128_map(&to, out.data_ptr(), p.N, p.m, 32);", 1),
 ("x.size(0) > 128 ||", "x.size(0) > 32 ||", 1),
 )
_N32_I32_EDITS=(
 ("  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;\n",
 "  const int s0 = (int)((unsigned)(ks * p.KC) / (unsigned)KS), KCS = (int)((unsigned)((ks + 1) * p.KC) / (unsigned)KS) - s0;  // I32\n",1),
 ("  if (probe) return -14;\n","  if (W.size(1) * (KS + 1) >= (1LL << 31)) return -12;  // I32\n  if (probe) return -14;\n",1),
 )
_N32_SL_EDITS=(("  static constexpr int SMEM = 1024 + XS * XB + WS * WB + XG + 16 * (WS + XS) + 16 + 8;\n",
 "  static constexpr int SMEM = 1024 + XS * XB + WS * WB + XG + 16 * (WS + XS) + 16 + 8 + 2 * XB;  // SL: slabs\n",1),
 ("  const uint32_t xring = sbase, wring = sbase + XS * XB, xg = wring + WS * WB, bars = xg + M128C<WS, XS>::XG;\n",
 "  const uint32_t xring = sbase, wring = sbase + XS * XB, tsl0 = wring + WS * WB, xg = tsl0 + 2 * XB, bars = xg + M128C<WS, XS>::XG;  // SL\n",1),
 ("  asm volatile(\"bar.sync 1, 256;\\n\" ::: \"memory\");\n",
 "  // SL: no both-warpgroup barrier: this warpgroup's slab is its own (its wgmmas retired at its wait_group 0)\n",1),
 ("  const uint32_t slab = xring + g * XB;\n","  const uint32_t slab = tsl0 + g * XB;  // SL\n",1),)
_N32_EARLY_EDITS=(("#define M128_EARLY 0\n","#define M128_EARLY 1  // N32 EARLY\n",1),
 ("    asm volatile(\"fence.mbarrier_init.release.cluster;\\n\" ::: \"memory\");\n",
 "    asm volatile(\"fence.mbarrier_init.release.cluster;\\n\" ::: \"memory\");\n"
 "    {  // EARLY: the first ring before the CTA barrier\n" "      static_assert(WS == XS, \"EARLY: one ring size\");\n"
 "      uint64_t pw, px;\n"
 "      asm volatile(\"createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n\" : \"=l\"(pw));\n"
 "      asm volatile(\"createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n\" : \"=l\"(px));\n"
 "      const uint8_t* src = p.W + ((size_t)nb * p.KC + s0) * WB;\n" "#pragma unroll\n"
 "      for (int i = 0; i < WS; i++) {\n" "        m128_expect(wfull + 8 * i, WB);\n"
 "        m128_bulk(wring + i * WB, src + (size_t)i * WB, WB, wfull + 8 * i, pw);\n"
 "        m128_expect(xfull + 8 * i, XB);\n"
 "        m128_tile(xring + i * XB, &tx, (s0 + i) * 64, 0, xfull + 8 * i, px);\n" "      }\n" "    }\n",1),
 ("  if (probe) return -14;\n",
 "  if (W.size(1) / KS < 4) return -12;  // EARLY (WS 4): every slice holds the first ring (review-sl-early Q4)\n"
 "  if (probe) return -14;\n",1),)
def _n32_source(c):
 v=dict(_N32_KNOBS,WS=int(c["WS"]),XS=int(c["XS"]))
 t=_m128_source(v,_M128_TMPL)
 for old,new in _M128_PF_EDITS:
  assert t.count(old)==1,("N32 PF anchor",t.count(old),old[:60])
  t=t.replace(old,new)
 for old,new,cnt in _N32_EDITS+_N32_I32_EDITS+_N32_SL_EDITS+_N32_EARLY_EDITS:
  assert t.count(old)==cnt,("N32 anchor",t.count(old),old[:60])
  t=t.replace(old,new)
 return "// N32: the M128 body at 32 tokens, WS %d XS %d I32 SL EARLY\n"%(int(c["WS"]),int(c["XS"]))+t
_N32_SRC=_n32_source(_N32_CFG)
_N32_CPP=("int64_t n32_run(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t,"
 " torch::Tensor, int64_t, double);")
def _n32_build():
 return load_inline("n32_"+_m128_hashlib.sha256(_N32_SRC.encode()).hexdigest()[:16],cpp_sources=_N32_CPP,
  cuda_sources=_N32_SRC,functions=["n32_run"],
  extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a","-O3","-DNDEBUG"],verbose=False)
def _n32_run(p,x,out):
 return int(p["ext"].n32_run(p["pack"],x,out,p["esc"],p["cnt"],p.get("KSA",p["KS"]),p["Tb"],p["noprof"],0,p["osc"]))
def _n32_check(p,w,gen):
 n,K=w.shape
 out=torch.empty((32,n),dtype=torch.bfloat16,device=w.device)
 eye=torch.eye(K,dtype=torch.bfloat16,device=w.device)*8.0
 bad=None
 for start in range(0,K,32):
  rc=_n32_run(p,eye[start:start+32],out)
  if rc:
   return "launch error %d"%rc
  if bad is None and not torch.equal(out.float(),w[:,start:start+32].t().float()*8.0):
   bad="one-hot mismatch at column %d"%start
   if not _N32_CFG.get("CEIL"):
    break
 del eye
 worst,tol=0.0,4e-3+1e-3*p.get("KSE",p["KS"])/2
 for dist in(1.0,30.0):
  x=torch.randn((32,K),generator=gen,device=w.device)
  if dist!=1.0:
   x[:,torch.randperm(K,generator=gen,device=w.device)[:K//100]]*=dist
  x=x.to(torch.bfloat16)
  rc=_n32_run(p,x,out)
  if rc:
   return "launch error %d"%rc
  ref=x.double()@w.double().t()
  err=float((out.double()-ref).norm()/ref.norm())
  row=float(((out.double()-ref).norm(dim=-1)/ref.norm(dim=-1).clamp(min=1e-30)).max())
  if bad is None and not(err<=tol and row<=5*tol and bool(torch.isfinite(out).all())):
   bad="random rel L2 %.2e row %.2e > %.1e"%(err,row,tol)
  worst=max(worst,err)
 torch.cuda.synchronize(w.device)
 if int(p["cnt"].abs().sum()):
  return "counts not reset"
 return bad if bad else "ok %.2e"%worst
def _n32_prepare_layer(layer,w,KS,ext,gen):
 if(w is None or w.dtype!=torch.bfloat16 or not w.is_cuda or not w.is_contiguous()or w.dim()!=2
  or w.shape[0]%128 or w.shape[1]%64):
  return None,"weight not as expected"
 n,K=w.shape
 if K//64<2*KS:
  return None,"K too short for KS %d"%KS
 pk=_m128_packed(w,True,False)
 if pk is None:
  return None,"pack not exact"
 pack,B,esc,osc,_wp=pk
 lists,mx=_m128_escapes(esc,n//128,K//64,KS,w.device)
 if lists is None:
  return None,"escape list overflow (max %d)"%mx
 p={"ext":ext,"pack":pack,"Tb":B*0x01010101,"esc":lists,"KS":KS,"n":n,"K":K,"osc":osc,
  "noprof":torch.empty(0,dtype=torch.int64,device=w.device),
  "cnt":torch.zeros(2*(n//128),dtype=torch.int32,device=w.device)}
 msg=_n32_check(p,w,gen)
 print("N32 %s %s KS=%d grid=%s B=%d escapes=%d list-max=%d check %s"%(
  _N32_SHAPE.get(layer,"?"),layer,KS,"(%d,%d)"%(n//128,KS),B,len(esc),mx,msg),flush=True)
 if msg.startswith("ok"):
  return p,msg
 return None,"check "+msg
_n32_parent_prepare=prepare
_n32_parent_kernel=kernel_fn
def prepare(weights):
 try:
  sm90=torch.cuda.get_device_capability()==(9,0)
 except Exception:
  sm90=False
 if not sm90:
  return _n32_parent_prepare(weights)
 built=[]
 def build():
  try:
   built.append(_n32_build())
  except Exception as exc:
   built.append(exc)
 worker=_n32_threading.Thread(target=build,daemon=True)
 worker.start()
 try:
  state=_n32_parent_prepare(weights)
 finally:
  worker.join()
 routes={}
 ext=built[0]if built else RuntimeError("no build")
 labels=",".join(_N32_SHAPE[k]for k in _N32_CFG["KS"])
 if isinstance(ext,Exception):
  if _v51_fatal(ext):
   raise ext
  print("OKC FALLBACK %s N32 build failed: %s"%(labels,(str(ext).splitlines()or[type(ext).__name__])[-1][:240]),
   flush=True)
 else:
  gen=torch.Generator(device="cuda").manual_seed(12832)
  for layer,KS in _N32_CFG["KS"].items():
   try:
    p,why=_n32_prepare_layer(layer,weights.get(layer),int(KS),ext,gen)
   except Exception as exc:
    if _v51_fatal(exc):
     raise
    p,why=None,"%s: %s"%(type(exc).__name__,str(exc)[:200])
   if p is None:
    print("OKC FALLBACK %s N32 %s %s; the parent route runs"%(_N32_SHAPE[layer],layer,why),flush=True)
   else:
    routes[layer]=p
   torch.cuda.empty_cache()
 state["_n32"]=routes
 print("N32 routes WS=%d XS=%d I32 SL EARLY: %s"%(int(_N32_CFG["WS"]),int(_N32_CFG["XS"]),
  " ".join("%s:%s KS %d"%(_N32_SHAPE[k],k,v["KS"])for k,v in routes.items())or "none"),flush=True)
 return state
def kernel_fn(data,state):
 routes=state.get("_n32")if isinstance(state,dict)else None
 if routes:
  x,cfg=data["x"],data["config"]
  p=routes.get(cfg["layer"])if cfg["m"]==32 else None
  if(p is not None and cfg["n"]==p["n"]and cfg["k"]==p["K"]and x.dim()==2 and tuple(x.shape)==(32,p["K"])
   and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
   out=torch.empty((32,p["n"]),dtype=torch.bfloat16,device=x.device)
   rc=_n32_run(p,x,out)
   if rc:
    raise RuntimeError("N32 launch failed: rc %d"%rc)
   return out
 return _n32_parent_kernel(data,state)
_S29H_CUDA = r'''
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint64_t s24_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void s24_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void s24_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void s24_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void s24_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nS24W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra S24W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void s24_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void s24_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ unsigned long long s24_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void s24_red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void s24_wg(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db));
}

// drain: T[64 tokens][68] (hi + lo summed) -> out rows tt*64.., cols rt*64.., one red.add.v4 per float4.
// ROT: 0 none | 1 ship (split sp starts 8 token rows on) | 2 sp * 64 | 3 sp * 72 | 4 sp * 64, odd splits backwards.
template <int ROT, bool DS, bool DH>
__device__ __forceinline__ void s24_drain(const float* T, float* ob, int j0, int step, int tt, int rt, int sp, int M) {
  constexpr int TP = 68;
  const int off = ROT == 1 ? (sp * 128) % 1024 : (ROT == 2 || ROT == 4) ? (sp * 64) % 1024 : ROT == 3 ? (sp * 72) % 1024 : 0;
  const bool back = ROT == 4 && (sp & 1);
  for (int j = j0; j < (DH ? 512 : 1024); j += step) {
    int idx = j + off;
    if (idx >= 1024) idx -= 1024;
    if (back) idx = 1023 - idx;
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * 64 + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      s24_red4(ob + (size_t)c * 256 + rt * 64 + qd * 4, v.x, v.y, v.z, v.w);
    }
  }
}

__global__ void s24_mark_kernel(unsigned long long* b, int i) { if (threadIdx.x == 0) b[i] = s24_gt(); }

template <int QS, int ROT, int ORD, int FL>
__global__ void __launch_bounds__(192, 1) s24_kernel(const __grid_constant__ CUtensorMap mapX,
    const unsigned char* __restrict__ wrep, float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt,
    unsigned long long* __restrict__ stp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr bool NOH = (FL & 1) != 0;
  constexpr bool STAMP = (FL & 64) != 0, MT2 = (FL & 128) != 0;
  constexpr bool KBI = (FL & 256) != 0, XF = (FL & 512) != 0, N1 = (FL & 1024) != 0, CD = (FL & 2048) != 0;
  constexpr bool PFL = (FL & 8192) != 0, EARLY = (FL & 16384) != 0, HF = (FL & 32768) != 0;
  constexpr bool MT1 = (FL & 65536) != 0, NOT = (FL & 131072) != 0, K32 = (FL & 262144) != 0;
  constexpr bool DS = (FL & 524288) != 0, DP = (FL & 1048576) != 0, DH = (FL & 2097152) != 0;
  constexpr bool DPC = (FL & 4194304) != 0;   // DP's clear alone (16 copies cleared, shared reds)
  constexpr bool DW = (FL & 8388608) != 0;    // the producer warp joins the drain (160 threads)
  constexpr int NDR = DW ? 160 : 128;
  constexpr bool DQ = (FL & 16777216) != 0;   // twin: half the CTAs skip the drain (odd splits; with SK the short ones)
  constexpr bool SK = (FL & 33554432) != 0;   // SKEW-79: even splits 7 stages, odd splits 9 (S16, NKB 128)
  constexpr bool CD8 = (FL & 268435456) != 0;   // S = 8, ntt = 4 compile-time (m256 only)
  constexpr bool CLS = (FL & 134217728) != 0; // only the even (short) splits clear + count; the odd ones take a ticket   // DP's clear alone (16 copies cleared, shared reds)
  constexpr int KS = K32 ? 32 : 64, NKB = 8192 / KS, KW = KS / 16;   // k per stage, k-blocks per W row block, wgmmas
  constexpr int WB = 64 * 2 * KS, ST = 3 * WB;                       // bytes of hi (= lo = x) per stage
  extern __shared__ __align__(1024) unsigned char s24_smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  unsigned long long* sp16 = STAMP ? stp + 16 * blockIdx.x : nullptr;
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(s24_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  if (CD) { S = 16; ntt = 2; }
  if (CD8) { S = 8; ntt = 4; }
  const int bx = blockIdx.x;
  int rt, tt, sp;
  if (ORD == 0) { rt = bx & 3; tt = (bx >> 2) % ntt; sp = (bx >> 2) / ntt; }
  int kb0 = (sp * NKB) / S, nk = ((sp + 1) * NKB) / S - kb0;
  if (SK) { nk = (sp & 1) ? 9 : 7; kb0 = 16 * (sp >> 1) + ((sp & 1) ? 7 : 0); }   // 8 pairs x 16 k-blocks = 128
  if (HF && warp == 5) {   // HF helper: clear + count from entry, never joins the CTA barrier
    const bool clr = !CLS || !(sp & 1);                  // CLS: only the even (short) splits clear and count
    const int ncl = CLS ? (int)gridDim.x / 2 : (int)gridDim.x;
    const int icl = CLS ? rt + 4 * tt + 4 * ntt * (sp >> 1) : (int)blockIdx.x;
    const int n4 = M * 64 * ((DP || DPC) ? S : 1);   // DP twin: clear every private copy (keeps them L2-resident)
    if (clr) {
      const int per = (n4 + ncl - 1) / ncl;
      const int z0 = icl * per, z1 = min(n4, z0 + per);
      for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncwarp();
    if (lane == 0) {
      int old, target;
      if (clr) {
        asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(zcnt) : "memory");
        target = (old / ncl + 1) * ncl;
      }
      unsigned long long t0 = s24_gt(), t1;
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        t1 = s24_gt();
        if (t1 - t0 > 2000000000ull) __trap();
        __nanosleep(128);
      }
    }
    __syncwarp();
    asm volatile("bar.sync 2, 64;" ::: "memory");   // warp 0 arrives after the mbarrier inits: zbar is initialised
    if (lane == 0) s24_mbar_arrive(zbar);
    return;
  }
  if (tid == 0) {
    for (int i = 0; i < QS; ++i) { s24_mbar_init(fullb + 8 * i, 1); s24_mbar_init(emptyb + 8 * i, 1); }
    s24_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (PFL) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    if (EARLY) {
      const int n0 = nk < QS ? nk : QS;
      for (int i = 0; i < n0; ++i) {
        const uint32_t fb = fullb + 8 * i, st = sbase + i * ST;
        const int kb = kb0 + i;
        s24_mbar_expect(fb, (uint32_t)ST);
        const size_t wch = KBI ? (size_t)(kb * 4 + rt) : (size_t)(rt * NKB + kb);
        s24_bulk(st, wrep + wch * (size_t)(2 * WB), (uint32_t)(2 * WB), fb);
        if (!XF) s24_tma2d(st + 2 * WB, &mapX, fb, kb * KS, tt * 64);
      }
    }
  }
  if (HF) {
    if (warp == 0 && !NOH) asm volatile("bar.arrive 2, 64;" ::: "memory");
    asm volatile("bar.sync 3, 160;" ::: "memory");
  }
  if (N1 && ntt > 0) return;   // N1: the real binary, no body (run-time test the compiler cannot fold)
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = EARLY ? (nk < QS ? nk : QS) : 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) s24_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        const int kb = kb0 + i;
        s24_mbar_expect(fb, (uint32_t)ST);
        const size_t wch = KBI ? (size_t)(kb * 4 + rt) : (size_t)(rt * NKB + kb);
        s24_bulk(st, wrep + wch * (size_t)(2 * WB), (uint32_t)(2 * WB), fb);
        if (!XF) s24_tma2d(st + 2 * WB, &mapX, fb, kb * KS, tt * 64);
      }
    }
    return;
  }
  // consumer warpgroup: D[64 tokens][hi 0..63 | lo 64..127]
  float d[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) d[e] = 0.f;
#pragma unroll
  for (int e = 0; e < 64; ++e) asm volatile("" : "+f"(d[e]));   // C7515 guard: no non-wgmma accumulator defs after this
  const int nloop = (MT2 || MT1) ? nk - 1 : nk;
  for (int i = 0; i < nloop; ++i) {
    const int s = i % QS;
    s24_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + 2 * WB;
#pragma unroll
    for (int k16 = 0; k16 < KW; ++k16) {
      s24_wg(d, s24_desc(b + 32 * k16), s24_desc(a + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) s24_mbar_arrive(emptyb + 8 * ((i - 1) % QS));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int e = 0; e < 64; ++e) asm volatile("" : "+f"(d[e]) :: "memory");
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(s24_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int q = 0; q < 8 && !NOT; ++q) {   // T[token][W row] = hi + lo halves
    const int cl = q * 8 + (tid & 3) * 2;
    *reinterpret_cast<float2*>(T + rl * TP + cl) = make_float2(d[4 * q] + d[4 * q + 32], d[4 * q + 1] + d[4 * q + 33]);
    *reinterpret_cast<float2*>(T + (rl + 8) * TP + cl) = make_float2(d[4 * q + 2] + d[4 * q + 34], d[4 * q + 3] + d[4 * q + 35]);
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (!NOH) s24_mbar_wait(zbar, 0);
  float* const ob = out + (DP ? (size_t)sp * (size_t)M * 256 : (size_t)0);   // DP twin: a private copy per split
  if (!(DQ && (SK ? !(sp & 1) : (sp & 1)))) s24_drain<ROT, DS, DH>(T, ob, tid, NDR, tt, rt, sp, M);
#endif
}

CUtensorMap s24_map(const void* ptr, uint64_t rows, bool k32, bool p64) {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "s24: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {8192, rows}; cuuint64_t strides[1] = {8192 * 2};
  cuuint32_t box[2] = {k32 ? 32u : 64u, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, k32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B,
                  p64 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "s24: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

template <int QS, int ROT, int ORD, int FL>
void s24_launch(at::Tensor& wrep, at::Tensor& x, at::Tensor& out, int S, int* zc, unsigned long long* stp, int smem_req) {
  const int M = x.size(0);
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm && S >= 1 && S <= 128, "s24: grid ", grid, " S ", S);
  TORCH_CHECK(ORD != 5 || grid == 128, "s24: ORD 5 needs grid 128");
  TORCH_CHECK(!(FL & 2048) || (S == 16 && ntt == 2), "s24: CD is m128 S16 only");
  TORCH_CHECK(!(FL & 268435456) || (S == 8 && ntt == 4), "s24: CD8 is m256 S8 only");
  TORCH_CHECK(!((FL & 16384) && (FL & 16)), "s24: EARLY and PI exclude each other");
  TORCH_CHECK(!((FL & 32768) && (FL & 16)), "s24: HF and PI exclude each other");
  TORCH_CHECK(!(FL & 64) || stp != nullptr, "s24: STAMP needs a stamp buffer");
  TORCH_CHECK(!(FL & 262144) || !(FL & (128 | 65536 | 256)), "s24: K32 excludes MT2, MT1 and KBI");
  TORCH_CHECK(!(FL & 8388608) || !(FL & 131072), "s24: DW excludes NOT");
  const CUtensorMap mx = s24_map(x.data_ptr(), M, (FL & 262144) != 0, (FL & 536870912) != 0);
  TORCH_CHECK(!(FL & (33554432 | 134217728)) || ((FL & 2048) && ORD == 0 && !(FL & (262144 | 128 | 65536))),
              "s24: SK / CLS need CD, ORD 0, no K32 / MT");
  TORCH_CHECK(!(FL & 134217728) || (FL & 32768), "s24: CLS needs HF");
  TORCH_CHECK(!(FL & 67108864) || !(FL & (262144 | 128 | 65536 | 8388608)), "s24: ESD excludes K32, MT, DW");
  const int smem_full = 1024 + QS * 3 * 64 * 2 * ((FL & 262144) ? 32 : 64) + 8 * (2 * QS + 1) + 64
                        + ((FL & 67108864) ? 1024 + 64 * 68 * 4 : 0);
  const int smem = smem_req > 0 ? smem_req : smem_full;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(s24_kernel<QS, ROT, ORD, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_full)); attr = true; }
  s24_kernel<QS, ROT, ORD, FL><<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(
      mx, (const unsigned char*)wrep.data_ptr(), out.data_ptr<float>(), M, S, ntt, zc, stp);
  C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace
void s29h(at::Tensor wrep, at::Tensor x, at::Tensor out, int64_t cfg, int64_t S, int64_t slot, at::Tensor zc,
         at::Tensor stp, int64_t smem) {
  TORCH_CHECK(x.size(1) == 8192 && x.size(0) >= 1 && x.size(0) <= 256 && out.size(1) == 256, "s24: shape");
  int* z = zc.data_ptr<int>() + slot;
  unsigned long long* sp = stp.numel() ? (unsigned long long*)stp.data_ptr() : nullptr;
  switch (cfg) {
    case 0: s24_launch<8, 4, 0, 805363712>(wrep, x, out, (int)S, z, sp, (int)smem); break;
    default: TORCH_CHECK(false, "s24: cfg ", cfg);
  }
}
void s29hmark(at::Tensor buf, int64_t i) {
  s24_mark_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)buf.data_ptr(), (int)i);
  C10_CUDA_CHECK(cudaGetLastError());
}
'''
_S29H_CPP='void s29h(at::Tensor wrep, at::Tensor x, at::Tensor out, int64_t cfg, int64_t S, int64_t slot, at::Tensor zc, at::Tensor stp, int64_t smem);\nvoid s29hmark(at::Tensor buf, int64_t i);\n'
_S29H_S=8
def _s29h_build():
 return load_inline(name="s29h_fd9d672128b5",cpp_sources="#include <torch/extension.h>\n"+_S29H_CPP,
  cuda_sources=_S29H_CUDA,functions=["s29h"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],
  no_implicit_headers=True,verbose=False,)
def _s29h_install(state,weights):
 w=weights["router"]
 if tuple(w.shape)!=(256,8192)or w.dtype!=torch.float32 or not w.is_cuda:
  return "shape"
 if tuple(torch.cuda.get_device_capability(w.device))!=(9,0):
  return "arch"
 ext=_s29h_build()
 hi=w.to(torch.bfloat16)
 lo=(w-hi.float()).to(torch.bfloat16)
 rep=_s24t_repack(hi,lo)
 del hi,lo
 zc=torch.zeros(32,dtype=torch.int32,device=w.device)
 nost=torch.empty(0,dtype=torch.int64,device=w.device)
 def fn(x,rep=rep,zc=zc,nost=nost):
  if(x.ndim!=2 or x.dtype!=torch.bfloat16 or x.shape[0]!=256 or x.shape[1]!=8192
   or not x.is_contiguous()or x.data_ptr()%16):
   raise ValueError("s29h input contract")
  y=torch.empty((256,256),dtype=torch.float32,device=x.device)
  ext.s29h(rep,x,y,0,_S29H_S,0,zc,nost,0)
  return y
 try:
  _xvj_validate_od(fn,w,256,"router")
 except Exception as exc:
  return "refused:%s:%s"%(type(exc).__name__,str(exc)[:80])
 routes=dict(state["routes"])
 routes[("router",256)]=fn
 state["routes"]=_V51Frozen(routes)
 state["_s29h_banks"]=(rep,zc,nost)
 return "m256:S%d:8, 4, 0, 805363712"%_S29H_S
_s29h_parent_prepare=prepare
def prepare(weights):
 state=_s29h_parent_prepare(weights)
 try:
  why=_s29h_install(state,weights)
 except Exception as exc:
  why="error %s: %s"%(type(exc).__name__,str(exc)[:200])
 if why.startswith("refused")or why.startswith("error")or why in("shape","arch"):
  print("OKC FALLBACK s29 S29H route: "+why,flush=True)
 print("S29H route "+why,flush=True)
 return state
import struct as _s8lor_struct
_S8LOR_PATCHES=(('__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }\n','__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }\n\n// s8 LOR: the high byte is (C & 0x87) | T0, one LOP3 (T0 = base in every byte, base a multiple of 8)\nCPSSD void c8_dec_lor(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {\n  const uint32_t lo = (C & 0x87878787u) | T0;\n  const uint32_t hi = (__funnelshift_r(C, C, 4) & 0x87878787u) | T0;\n  a[0] = dd_cap2_b_cpssm_prmt(L0, lo, 0x5140u);\n  a[1] = dd_cap2_b_cpssm_prmt(L0, lo, 0x7362u);\n  a[2] = dd_cap2_b_cpssm_prmt(L1, hi, 0x5140u);\n  a[3] = dd_cap2_b_cpssm_prmt(L1, hi, 0x7362u);\n}\n'),('        for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);\n','        for (int j = 0; j < RT; ++j) {  // s8 LOR: plane 2 holds the code bytes of planes 0 / 1\n          c8_dec_lor(w[s][j][0].x, w[s][j][0].y, w[s][j][2].x, T0, A[j] + 0);\n          c8_dec_lor(w[s][j][0].z, w[s][j][0].w, w[s][j][2].y, T0, A[j] + 4);\n          c8_dec_lor(w[s][j][1].x, w[s][j][1].y, w[s][j][2].z, T0, A[j] + 8);\n          c8_dec_lor(w[s][j][1].z, w[s][j][1].w, w[s][j][2].w, T0, A[j] + 12);\n        }\n'),('            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);\n','            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c] * __uint_as_float(T1));  // s8 LOR: T1 = 2^-j (exact)\n'))
_S8LOR_CASES='case 0: return dd_cap2_b_cpssm_launch_t<1, 2, 1, 2, 0, 0, 256, 0, 8192, 4096, 2, 4, 16, 1, 2>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);'
_S8LOR_CPP='\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint s8lor_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK,\n                 int KU, int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
def _s8lor_source():
 t=dd_decodediet_CPSSM_CUDA_TEMPLATE
 for old,new in _S8LOR_PATCHES:
  if t.count(old)!=1:
   raise ValueError("s8lor patch %r matches %d times"%(old[:50],t.count(old)))
  t=t.replace(old,new)
 return t.replace("@@CASES@@",_S8LOR_CASES).replace("dd_cap2_b_cpssm_","s8lor_").replace("c8_dec_lor","s8lor_dec")
def _s8lor_plan(w,base0):
 base=-(-base0//8)*8
 j=2*(base-base0)
 if base>120:
  raise ValueError("s8lor base %d"%base0)
 w2=(w.float()*2.0**j).to(torch.bfloat16)
 if not torch.equal((w2.float()*2.0**-j).to(torch.bfloat16).view(torch.int16),w.contiguous().view(torch.int16)):
  raise ValueError("s8lor scale j=%d"%j)
 pk=dd_decodediet_dd_cap2_b_cpssm_pack_format(w2.contiguous(),1)
 if pk is None or(pk["t01"]&255)%8:
  raise ValueError("s8lor pack")
 sp=dd_decodediet_dd_cap2_b_cpssm_stream(pk,1,2,4,16,1)
 if sp is None:
  raise ValueError("s8lor stream")
 t1=_s8lor_struct.unpack("<I",_s8lor_struct.pack("<f",2.0**-j))[0]
 t01=(pk["t01"]&0xFFFFFFFF)|t1<<32
 return dict(sp,t01=t01-(1<<64)if t01>=1<<63 else t01)
def _s8lor_check(launch,head_launch,dev,n,k):
 eye=torch.eye(k,dtype=torch.bfloat16,device=dev).view(k//16,16,k)
 got=torch.full((k//16,16,n),float("nan"),dtype=torch.bfloat16,device=dev)
 want=torch.zeros((k//16,16,n),dtype=torch.bfloat16,device=dev)
 for i in range(k//16):
  if launch(eye[i],got[i])!=0 or head_launch(eye[i],want[i])!=0:
   return "one-hot launch rc"
 torch.cuda.synchronize()
 if not torch.equal(got,want):
  return "one-hot: %d values differ"%int((got!=want).sum())
 gen=torch.Generator(device=dev).manual_seed(808)
 for m in(9,12,16):
  x=torch.randn((m,k),generator=gen,device=dev)
  x[m-1].zero_()
  x[m-1,(m*977+5)%k]=16.0
  x=x.to(torch.bfloat16)
  a=torch.full((m,n),float("nan"),dtype=torch.bfloat16,device=dev)
  b=torch.zeros((m,n),dtype=torch.bfloat16,device=dev)
  if launch(x,a)!=0 or head_launch(x,b)!=0:
   return "random launch rc"
  torch.cuda.synchronize()
  if not torch.equal(a,b):
   return "random m%d: %d values differ"%(m,int((a!=b).sum()))
 return None
def _s8lor_cells_cpssm(weights):
 st=dd_prepare_decodediet({"pooler":weights["pooler"],"unpooler":weights["unpooler"]})
 cps=st.get("cps")or{"plans":{}}
 out={}
 for layer,m in(("pooler",16),("unpooler",16)):
  try:
   plan=cps["plans"].get((layer,"mt",2))
   if plan is None:
    _v51_sel_note("cpssm:%s%d:plan-refused"%(layer,m))
    continue
   n,k=int(plan["rows"]),int(weights[layer].shape[1])
   def launch(x,out_t,plan=plan,n=n):
    return dd_decodediet_cps_launch(plan,x,out_t,n,0)
   tag,used="cpssm",plan
   if layer=="unpooler":
    try:
     if int(plan["inst"][0])!=1 or(n,k)!=(8192,4096):
      raise ValueError("s8lor plan inst %r n=%d k=%d"%(plan["inst"],n,k))
     t0=time.perf_counter()
     lp=_s8lor_plan(weights[layer][:n],int(plan["t01"])&255)
     src=_s8lor_source()
     lext=load_inline("s8lor_"+hashlib.sha256(src.encode()).hexdigest()[:12],_S8LOR_CPP,cuda_sources=src,
      functions=["s8lor_launch"],extra_cuda_cflags=["-O3","-lineinfo","-gencode=arch=compute_90a,code=sm_90a"],
      no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
     def lor_launch(x,out_t,lp=lp,n=n):
      mm,kk=x.shape
      return lext.s8lor_launch(0,lp["wp"].data_ptr(),x.data_ptr(),out_t.data_ptr(),lp["esc"].data_ptr(),
       mm,n,kk,2,4,16,1,int(lp["t01"]),int(lp["u01"]),torch.cuda.current_stream().cuda_stream,0)
     why=_s8lor_check(lor_launch,launch,weights[layer].device,n,k)
     if why is None:
      launch,tag,used=lor_launch,"cpssms8lor",lp
      print("S8LOR s8 routed (build + check %.1fs)"%(time.perf_counter()-t0),flush=True)
     else:
      print("OKC FALLBACK s8 s8lor refused: "+why,flush=True)
    except Exception as exc:
     print("OKC FALLBACK s8 s8lor refused: %s: %s"%(type(exc).__name__,str(exc)[:200]),flush=True)
   out[layer,m]=_v51_sel_stream_entry(tag,layer,m,launch,used,n,k,True)
  except Exception as exc:
   if _v51_sel_is_fatal(exc):
    raise
   _v51_sel_note("cpssm:%s%d:%s"%(layer,m,type(exc).__name__))
 return out
_V51_SEL_BUILDERS=tuple((tag,_s8lor_cells_cpssm if tag=="pool16_unpool16_cpssm"else fn)for tag,fn in _V51_SEL_BUILDERS)
import threading as _c1_threading
_C1_VARIANT="r1t128n"
_C1_CONFIGS={"r2t128":(2,128),"r4t256":(4,256),"r8t256":(8,256),"r4t256n":(4,256),"r8t256n":(8,256),
 "r2t256n":(2,256),"r1t128n":(1,128),"r1t256n":(1,256)}
_C1_CUDA_HEAD = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
// esc_delta of the pin's _XVJ_CUDA_SRC: the exact FP32 difference between a stored BF16 weight and its 12-bit decode
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
'''
_C1_CUDA_TAIL = r'''
int c1_launch(int64_t L, int64_t C, int64_t x, int64_t etab, int64_t pmax, int64_t out, int64_t base4, int64_t stream) {
  cgemv_kernel<C1_ROWS, C1_NTH, 4096><<<1024 / C1_ROWS, C1_NTH + 32, 0, (cudaStream_t)stream>>>(
      (const uint8_t*)L, (const uint8_t*)C, (const __nv_bfloat16*)x, (const int2*)etab, (int)pmax,
      (__nv_bfloat16*)out, (uint32_t)base4);
  return (int)cudaGetLastError();
}
'''
_C1_PATCHES=(("__global__ void __launch_bounds__(NTH + 32) cgemv_kernel",
 "__global__ void __launch_bounds__(NTH + 32, 1) cgemv_kernel"),)
_C1_PATCHES_R8=(("  float acc[ROWS];\n","  __syncwarp();   // ROWS 8: ptxas keeps the 18th load above the first FFMA\n"
 "  float acc[ROWS];\n"),)
_C1_CPP=("#include <stdint.h>\n#include <pybind11/pybind11.h>\n"
 "int c1_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);\n")
_C1_EXT=[None,None]
def _c1_build():
 try:
  rows,nth=_C1_CONFIGS[_C1_VARIANT]
  body=_XVJ_CGEMV_SRC.split("\nvoid cgemv(",1)[0]
  if "cgemv_kernel"not in body:
   raise ValueError("cgemv kernel text not found")
  patches=()if _C1_VARIANT.endswith("n")else _C1_PATCHES+(_C1_PATCHES_R8 if rows==8 else())
  for old,new in patches:
   if body.count(old)!=1:
    raise ValueError("cgemv text not found: "+old[:40])
   body=body.replace(old,new)
  src="#define C1_ROWS %d\n#define C1_NTH %d\n"%(rows,nth)+_C1_CUDA_HEAD+body+_C1_CUDA_TAIL
  _C1_EXT[0]=load_inline("c1_"+hashlib.sha256(src.encode()).hexdigest()[:12],_C1_CPP,
   cuda_sources=src,functions=["c1_launch"],
   extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
   no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)
 except Exception as exc:
  _C1_EXT[1]="%s: %s"%(type(exc).__name__,str(exc)[:200])
def _c1_route(ws,variant):
 ext=_C1_EXT[0]
 rows,nth=_C1_CONFIGS[variant]
 cg=_xvj_cg_compress(ws,rows)
 if cg is None:
  raise ValueError("c1: _xvj_cg_compress refused")
 pl,pc,tab,pmax,b4=cg["L"],cg["C"],cg["tab"],int(cg["pmax"]),int(cg["base4"])
 def launch(x,out,_l=pl,_c=pc,_t=tab,_p=pmax,_b4=b4,_ext=ext):
  if(x.ndim!=2 or tuple(x.shape)!=(1,4096)or x.dtype!=torch.bfloat16 or not x.is_contiguous()
   or x.data_ptr()%16 or out.data_ptr()%16):
   return-96
  return _ext.c1_launch(_l.data_ptr(),_c.data_ptr(),x.data_ptr(),_t.data_ptr(),_p,out.data_ptr(),_b4,
   torch.cuda.current_stream().cuda_stream)
 if not _v51_sel_onehot(launch,ws,1024,1):
  raise ValueError("c1: one-hot columns not exact")
 call=_v51_nc_call(launch,"c1",1024,4096,torch.bfloat16,1)
 _v51_validate(call,ws,1,"unpooler")
 note="variant=%s rows=%d nth=%d ctas=%d pmax=%d escapes=%d"%(variant,rows,nth,1024//rows,pmax,int(tab[:,0,0].sum()))
 return call,note
_c1_parent_prepare=prepare
_c1_parent_kernel=kernel_fn
def prepare(weights):
 builder=None
 if _C1_VARIANT in _C1_CONFIGS:
  try:
   if torch.cuda.get_device_capability()==(9,0):
    builder=_c1_threading.Thread(target=_c1_build,daemon=True)
    builder.start()
  except Exception:
   builder=None
 state=_c1_parent_prepare(weights)
 if _C1_VARIANT not in _C1_CONFIGS:
  print("C1 s3 variant=%s: no route (pin cgemv kept)"%_C1_VARIANT,flush=True)
  return state
 why=None
 try:
  if builder is None:
   why="not an sm_90 device"
  else:
   builder.join()
   if _C1_EXT[0]is None:
    why="build "+str(_C1_EXT[1])
  w=weights.get("unpooler")if why is None else None
  if why is None and not _v51_nc_ok(w,(8192,4096),torch.bfloat16):
   why="unpooler weight shape/dtype"
  if why is None:
   call,note=_c1_route(w[:1024].contiguous(),_C1_VARIANT)
   state["_c1"]=call
   print("C1 s3 route installed %s"%note,flush=True)
 except Exception as exc:
  if _v51_fatal(exc):
   raise
  why="%s: %s"%(type(exc).__name__,str(exc)[:200])
 if why is not None:
  state.pop("_c1",None)
  print("OKC FALLBACK s3 c1 %s"%why,flush=True)
 torch.cuda.synchronize()
 return state
def kernel_fn(data,state):
 call=state.get("_c1")if isinstance(state,dict)else None
 if call is not None:
  x,cfg=data["x"],data["config"]
  if(cfg["layer"]=="unpooler"and cfg["m"]==1 and cfg["n"]==1024 and cfg["k"]==4096 and x.dim()==2
   and tuple(x.shape)==(1,4096)and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()and x.data_ptr()%16==0):
   return call(x)
 return _c1_parent_kernel(data,state)
# okc A/A copy den133c-t2 of 577ae47ee13b
